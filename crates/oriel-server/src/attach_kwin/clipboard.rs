//! Bidirectional clipboard and primary-selection bridge for the KWin attach backend,
//! using the Wayland `ext_data_control_v1` protocol (`ext_data_control_manager_v1`).
//!
//! - **Attached KWin → Oriel client:** observes `selection` and `primary_selection` offers,
//!   skips echoes tagged with our own `SOURCE_MARKER_PREFIX` MIME, reads inline text and
//!   `text/uri-list` file paths on a bounded worker thread, emits
//!   [`CompositorEvent::ClipboardOffer`] / [`CompositorEvent::PrimarySelectionText`], and
//!   serves lazy on-demand pastes via [`KwinClipboardBridge::read_selection`].
//! - **Oriel client → Attached KWin:** creates an `ext_data_control_source_v1` offering the
//!   client's MIME types (plus our echo marker) and answers `send` requests with inline bytes,
//!   lazy QUIC fetches via [`SelectionFetcher`], or `org.freedesktop.portal.FileTransfer` keys
//!   on the attached session's D-Bus for sandboxed Flatpak apps.

use std::collections::HashMap;
use std::io::Write;
use std::os::fd::{AsFd, AsRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use oriel_proto::selection::{
    portal_transfer_key, proxyable_mimes, ReceivedClipboard, Serve, INLINE_TEXT_MAX,
    SOURCE_MARKER_PREFIX,
};
use oriel_proto::xfer::{parse_file_uri_list, random_u64, URI_LIST_MIME};
use oriel_proto::{read_selection_fd, read_selection_fd_max, SUPPORTED_TEXT_MIMES};
use tokio::sync::mpsc;
use tracing::{debug, trace, warn};
use wayland_client::backend::ObjectId;
use wayland_client::protocol::{wl_registry, wl_seat};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle};
use wayland_protocols::ext::data_control::v1::client::{
    ext_data_control_device_v1::{self, ExtDataControlDeviceV1},
    ext_data_control_manager_v1::ExtDataControlManagerV1,
    ext_data_control_offer_v1::{self, ExtDataControlOfferV1},
    ext_data_control_source_v1::{self, ExtDataControlSourceV1},
};

use crate::compositor::{CompositorEvent, SelectionFetcher};

/// Bounded I/O deadline when eagerly reading inline text or `text/uri-list` from a KWin app.
const SELECTION_IO_TIMEOUT: Duration = Duration::from_secs(5);

enum OutboundSource {
    Clipboard {
        clip: ReceivedClipboard,
        fetch: SelectionFetcher,
    },
    PrimaryText(String),
}

struct ActiveOffer {
    offer_id: u64,
    proxy: ExtDataControlOfferV1,
}

struct State {
    seat: Option<wl_seat::WlSeat>,
    manager: Option<ExtDataControlManagerV1>,
    device: Option<ExtDataControlDeviceV1>,
    dbus_address: String,
    source_marker: String,
    event_tx: mpsc::UnboundedSender<CompositorEvent>,

    /// Offers introduced by `data_offer` before `selection` or `primary_selection` claims them.
    pending_offers: HashMap<ObjectId, Vec<String>>,
    /// Current KWin clipboard offer available for lazy [`KwinClipboardBridge::read_selection`].
    active_clipboard: Option<ActiveOffer>,
    /// Current KWin primary-selection offer proxy (destroyed on replacement).
    active_primary: Option<ExtDataControlOfferV1>,

    next_source_id: u64,
    outbound_sources: HashMap<u64, OutboundSource>,
    active_clipboard_source: Option<ExtDataControlSourceV1>,
    active_primary_source: Option<ExtDataControlSourceV1>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for State {
    fn event(
        state: &mut Self,
        reg: &wl_registry::WlRegistry,
        ev: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = ev
        {
            match interface.as_str() {
                "wl_seat" if state.seat.is_none() => {
                    state.seat = Some(reg.bind(name, version.min(7), qh, ()));
                }
                "ext_data_control_manager_v1" if state.manager.is_none() => {
                    debug!(version, "binding ext_data_control_manager_v1");
                    state.manager = Some(reg.bind(name, version.min(1), qh, ()));
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for State {
    fn event(
        _: &mut Self,
        _: &wl_seat::WlSeat,
        _: wl_seat::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ExtDataControlManagerV1, ()> for State {
    fn event(
        _: &mut Self,
        _: &ExtDataControlManagerV1,
        _: <ExtDataControlManagerV1 as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ExtDataControlOfferV1, ()> for State {
    fn event(
        state: &mut Self,
        offer: &ExtDataControlOfferV1,
        ev: ext_data_control_offer_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let ext_data_control_offer_v1::Event::Offer { mime_type } = ev {
            state
                .pending_offers
                .entry(offer.id())
                .or_default()
                .push(mime_type);
        }
    }
}

impl Dispatch<ExtDataControlDeviceV1, ()> for State {
    wayland_client::event_created_child!(State, ExtDataControlDeviceV1, [
        ext_data_control_device_v1::EVT_DATA_OFFER_OPCODE => (ExtDataControlOfferV1, ()),
    ]);

    fn event(
        state: &mut Self,
        _: &ExtDataControlDeviceV1,
        ev: ext_data_control_device_v1::Event,
        _: &(),
        conn: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match ev {
            ext_data_control_device_v1::Event::DataOffer { id } => {
                state.pending_offers.entry(id.id()).or_default();
            }
            ext_data_control_device_v1::Event::Selection { id } => {
                if let Some(prev) = state.active_clipboard.take() {
                    prev.proxy.destroy();
                }
                let Some(offer) = id else {
                    return;
                };
                let mimes = state.pending_offers.remove(&offer.id()).unwrap_or_default();
                if mimes.iter().any(|m| m == &state.source_marker) {
                    trace!("ignoring KWin clipboard echo of our own source");
                    offer.destroy();
                    return;
                }
                let proxyable = proxyable_mimes(&mimes);
                let has_uri_list = mimes.iter().any(|m| m == URI_LIST_MIME);
                let text_mime = pick_preferred_text_mime(&mimes);
                if !has_uri_list && text_mime.is_none() && proxyable.is_empty() {
                    offer.destroy();
                    return;
                }

                let offer_id = random_u64();
                let uri_fd = has_uri_list
                    .then(|| request_offer_pipe(&offer, URI_LIST_MIME))
                    .flatten();
                let text_fd = text_mime
                    .as_deref()
                    .and_then(|m| request_offer_pipe(&offer, m));
                let _ = conn.flush();

                state.active_clipboard = Some(ActiveOffer {
                    offer_id,
                    proxy: offer,
                });

                let event_tx = state.event_tx.clone();
                std::thread::spawn(move || {
                    let paths = uri_fd
                        .and_then(|fd| {
                            let (buf, complete) = read_selection_fd(fd, SELECTION_IO_TIMEOUT);
                            complete.then(|| String::from_utf8(buf).ok()).flatten()
                        })
                        .and_then(|body| parse_file_uri_list(&body));
                    let text = text_fd.and_then(|fd| {
                        let (buf, complete) =
                            read_selection_fd_max(fd, SELECTION_IO_TIMEOUT, INLINE_TEXT_MAX);
                        complete.then(|| String::from_utf8(buf).ok()).flatten()
                    });
                    let _ = event_tx.send(CompositorEvent::ClipboardOffer {
                        offer_id,
                        mimes: proxyable,
                        text,
                        paths,
                    });
                });
            }
            ext_data_control_device_v1::Event::PrimarySelection { id } => {
                if let Some(prev) = state.active_primary.take() {
                    prev.destroy();
                }
                let Some(offer) = id else {
                    return;
                };
                let mimes = state.pending_offers.remove(&offer.id()).unwrap_or_default();
                if mimes.iter().any(|m| m == &state.source_marker) {
                    trace!("ignoring KWin primary-selection echo of our own source");
                    offer.destroy();
                    return;
                }
                let Some(text_mime) = pick_preferred_text_mime(&mimes) else {
                    offer.destroy();
                    return;
                };
                let Some(read_fd) = request_offer_pipe(&offer, &text_mime) else {
                    offer.destroy();
                    return;
                };
                let _ = conn.flush();
                state.active_primary = Some(offer);

                let event_tx = state.event_tx.clone();
                std::thread::spawn(move || {
                    let (buf, _complete) = read_selection_fd(read_fd, SELECTION_IO_TIMEOUT);
                    if let Ok(text) = String::from_utf8(buf) {
                        if !text.is_empty() {
                            let _ = event_tx.send(CompositorEvent::PrimarySelectionText { text });
                        }
                    }
                });
            }
            ext_data_control_device_v1::Event::Finished => {
                warn!("KWin ext_data_control_device finished");
                state.device = None;
            }
            _ => {}
        }
    }
}

impl Dispatch<ExtDataControlSourceV1, u64> for State {
    fn event(
        state: &mut Self,
        source: &ExtDataControlSourceV1,
        ev: ext_data_control_source_v1::Event,
        source_id: &u64,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match ev {
            ext_data_control_source_v1::Event::Send { mime_type, fd } => {
                let Some(outbound) = state.outbound_sources.get(source_id) else {
                    return;
                };
                match outbound {
                    OutboundSource::PrimaryText(text) => {
                        let bytes = text.as_bytes().to_vec();
                        spawn_write_fd(fd, bytes);
                    }
                    OutboundSource::Clipboard { clip, fetch } => match clip.serve(&mime_type) {
                        Serve::Bytes(bytes) => spawn_write_fd(fd, bytes),
                        Serve::Fetch(owner_mime) => (fetch.0)(clip.offer_id, owner_mime, fd),
                        Serve::PortalFiles(paths) => {
                            let dbus_addr = state.dbus_address.clone();
                            std::thread::spawn(move || {
                                match zbus::blocking::connection::Builder::address(
                                    dbus_addr.as_str(),
                                )
                                .and_then(zbus::blocking::connection::Builder::build)
                                {
                                    Ok(bus) => match portal_transfer_key(&bus, &paths) {
                                        Ok(key) => {
                                            let mut file = std::fs::File::from(fd);
                                            let _ = file.write_all(&key);
                                        }
                                        Err(err) => {
                                            warn!(error = %err, "FileTransfer portal registration failed");
                                        }
                                    },
                                    Err(err) => {
                                        warn!(error = %err, "cannot connect to KWin D-Bus for FileTransfer portal");
                                    }
                                }
                            });
                        }
                        Serve::Nothing => {}
                    },
                }
            }
            ext_data_control_source_v1::Event::Cancelled => {
                state.outbound_sources.remove(source_id);
                if state
                    .active_clipboard_source
                    .as_ref()
                    .is_some_and(|s| s.id() == source.id())
                {
                    state.active_clipboard_source = None;
                }
                if state
                    .active_primary_source
                    .as_ref()
                    .is_some_and(|s| s.id() == source.id())
                {
                    state.active_primary_source = None;
                }
                source.destroy();
            }
            _ => {}
        }
    }
}

/// Wayland `ext_data_control_v1` client bridging the attached KWin session's clipboard and
/// primary selection with Oriel's remote client.
pub struct KwinClipboardBridge {
    conn: Connection,
    queue: EventQueue<State>,
    state: State,
}

impl KwinClipboardBridge {
    /// Connect to `socket_path` and bind `ext_data_control_manager_v1` on the first `wl_seat`.
    pub fn connect(
        socket_path: &Path,
        dbus_address: String,
        event_tx: mpsc::UnboundedSender<CompositorEvent>,
    ) -> Result<Self> {
        let stream = UnixStream::connect(socket_path).with_context(|| {
            format!(
                "failed to connect clipboard bridge to Wayland socket {}",
                socket_path.display()
            )
        })?;
        let conn = Connection::from_socket(stream)
            .context("failed to initialize Wayland clipboard connection")?;
        let mut queue = conn.new_event_queue();
        let qh = queue.handle();
        let _reg = conn.display().get_registry(&qh, ());

        let mut state = State {
            seat: None,
            manager: None,
            device: None,
            dbus_address,
            source_marker: format!(
                "{SOURCE_MARKER_PREFIX}kwin-{}-{}",
                std::process::id(),
                random_u64()
            ),
            event_tx,
            pending_offers: HashMap::new(),
            active_clipboard: None,
            active_primary: None,
            next_source_id: 1,
            outbound_sources: HashMap::new(),
            active_clipboard_source: None,
            active_primary_source: None,
        };

        queue
            .roundtrip(&mut state)
            .context("clipboard Wayland registry roundtrip failed")?;
        let Some(seat) = state.seat.clone() else {
            bail!("KWin did not advertise wl_seat for clipboard bridge");
        };
        let Some(mgr) = state.manager.clone() else {
            bail!(
                "KWin did not advertise ext_data_control_manager_v1 \
                 (clipboard sync requires KWin with ext-data-control-v1)"
            );
        };
        let device = mgr.get_data_device(&seat, &qh, ());
        state.device = Some(device);
        queue
            .roundtrip(&mut state)
            .context("clipboard get_data_device roundtrip failed")?;

        Ok(Self { conn, queue, state })
    }

    pub fn as_raw_fd(&self) -> RawFd {
        self.conn.as_fd().as_raw_fd()
    }

    pub fn dispatch_nonblocking(&mut self) -> Result<()> {
        let _ = self.conn.flush();
        self.queue
            .dispatch_pending(&mut self.state)
            .context("clipboard dispatch_pending failed")?;
        if let Some(guard) = self.conn.prepare_read() {
            match guard.read() {
                Ok(_) => {}
                Err(wayland_client::backend::WaylandError::Io(e))
                    if e.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(e) => return Err(e).context("clipboard Wayland socket read failed"),
            }
            self.queue
                .dispatch_pending(&mut self.state)
                .context("clipboard dispatch_pending after read failed")?;
        }
        Ok(())
    }

    pub fn flush(&self) {
        let _ = self.conn.flush();
    }

    /// Publish the Oriel client's clipboard to the attached KWin session.
    pub fn set_clipboard(&mut self, clip: ReceivedClipboard, fetch: SelectionFetcher) {
        let (Some(mgr), Some(dev)) = (self.state.manager.clone(), self.state.device.clone()) else {
            return;
        };
        let mimes = clip.mime_types();
        if mimes.is_empty() {
            dev.set_selection(None);
            let _ = self.conn.flush();
            return;
        }
        let source_id = self.state.next_source_id;
        self.state.next_source_id += 1;
        let qh = self.queue.handle();
        let source = mgr.create_data_source(&qh, source_id);
        for mime in &mimes {
            source.offer(mime.clone());
        }
        source.offer(self.state.source_marker.clone());
        self.state
            .outbound_sources
            .insert(source_id, OutboundSource::Clipboard { clip, fetch });
        dev.set_selection(Some(&source));
        self.state.active_clipboard_source = Some(source);
        let _ = self.conn.flush();
    }

    /// Publish the Oriel client's primary selection text to the attached KWin session.
    pub fn set_primary_selection(&mut self, text: String) {
        let (Some(mgr), Some(dev)) = (self.state.manager.clone(), self.state.device.clone()) else {
            return;
        };
        if text.is_empty() {
            dev.set_primary_selection(None);
            let _ = self.conn.flush();
            return;
        }
        let source_id = self.state.next_source_id;
        self.state.next_source_id += 1;
        let qh = self.queue.handle();
        let source = mgr.create_data_source(&qh, source_id);
        for &mime in SUPPORTED_TEXT_MIMES {
            source.offer(mime.to_owned());
        }
        source.offer(self.state.source_marker.clone());
        self.state
            .outbound_sources
            .insert(source_id, OutboundSource::PrimaryText(text));
        dev.set_primary_selection(Some(&source));
        self.state.active_primary_source = Some(source);
        let _ = self.conn.flush();
    }

    /// Fulfill a lazy [`CompositorCommand::ReadSelection`] by asking the current KWin
    /// clipboard offer to write `mime` into `fd`. Returns `true` if `offer_id` is still active.
    pub fn read_selection(&self, offer_id: u64, mime: String, fd: OwnedFd) -> bool {
        let Some(active) = self.state.active_clipboard.as_ref() else {
            return false;
        };
        if active.offer_id != offer_id {
            return false;
        }
        active.proxy.receive(mime, fd.as_fd());
        let _ = self.conn.flush();
        true
    }
}

fn request_offer_pipe(offer: &ExtDataControlOfferV1, mime: &str) -> Option<OwnedFd> {
    let (read_pipe, write_pipe) = std::io::pipe().ok()?;
    let write_fd: OwnedFd = write_pipe.into();
    offer.receive(mime.to_owned(), write_fd.as_fd());
    Some(read_pipe.into())
}

fn pick_preferred_text_mime(mime_types: &[String]) -> Option<String> {
    SUPPORTED_TEXT_MIMES
        .iter()
        .find(|&&m| mime_types.iter().any(|t| t == m))
        .map(|&m| m.to_owned())
}

fn spawn_write_fd(fd: OwnedFd, bytes: Vec<u8>) {
    std::thread::spawn(move || {
        crate::compositor::write_fd_idle(fd.as_raw_fd(), &bytes, SELECTION_IO_TIMEOUT);
    });
}
