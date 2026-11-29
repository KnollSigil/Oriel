//! KWin Wayland protocol client for window tracking, state control, and per-window
//! screencast streams (`org_kde_plasma_window_management` + `zkde_screencast_unstable_v1`).
//!
//! Also includes a small one-shot KWin script helper (`resize_window_via_kwin_script`) for
//! setting `frameGeometry`, which `org_kde_plasma_window_management` does not expose.

use std::collections::{HashMap, VecDeque};
use std::os::fd::{AsFd, AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Context, Result};
use tracing::{debug, trace, warn};
use wayland_client::protocol::wl_registry;
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle};
use wayland_protocols_plasma::plasma_window_management::client::{
    org_kde_plasma_stacking_order::OrgKdePlasmaStackingOrder,
    org_kde_plasma_window::{self, OrgKdePlasmaWindow},
    org_kde_plasma_window_management::{self, OrgKdePlasmaWindowManagement},
};
use wayland_protocols_plasma::screencast::v1::client::{
    zkde_screencast_stream_unstable_v1::{self, ZkdeScreencastStreamUnstableV1},
    zkde_screencast_unstable_v1::ZkdeScreencastUnstableV1,
};

/// `org_kde_plasma_window_management.state` bitflags.
pub const STATE_ACTIVE: u32 = 0x1;
pub const STATE_MINIMIZED: u32 = 0x2;
pub const STATE_MAXIMIZED: u32 = 0x4;
pub const STATE_FULLSCREEN: u32 = 0x8;
pub const STATE_SKIPTASKBAR: u32 = 0x1000;
pub const STATE_SKIPSWITCHER: u32 = 0x40000;

/// `zkde_screencast_unstable_v1.pointer`: hide cursor in the stream because the Oriel client
/// draws its own local pointer over the remote window.
const POINTER_HIDDEN: u32 = 1;

static RESIZE_SCRIPT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Snapshot of one KWin window tracked through `org_kde_plasma_window_management`.
#[derive(Debug, Clone)]
pub struct KwinWindowInfo {
    pub uuid: String,
    pub title: String,
    pub app_id: String,
    pub pid: u32,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub state: u32,
    pub parent_uuid: Option<String>,
    pub initial_state_done: bool,
}

impl KwinWindowInfo {
    /// Whether this window should be streamed to Oriel clients (skips desktop surfaces,
    /// panels, and tooltips while keeping normal toplevels and dialogs).
    pub fn is_streamable(&self) -> bool {
        if !self.initial_state_done {
            return false;
        }
        // Keep dialogs that have a parent even if they set skip_taskbar.
        if self.parent_uuid.is_some() {
            return true;
        }
        if (self.state & STATE_SKIPTASKBAR) != 0 && (self.state & STATE_SKIPSWITCHER) != 0 {
            return false;
        }
        // Panels and desktop wallpaper windows belong to plasmashell and set skip_taskbar.
        if (self.state & STATE_SKIPTASKBAR) != 0 && self.app_id == "org.kde.plasmashell" {
            return false;
        }
        true
    }

    pub fn is_active(&self) -> bool {
        (self.state & STATE_ACTIVE) != 0
    }
}

/// Events emitted by [`KwinWaylandClient`] to the attach coordinator.
#[derive(Debug)]
pub enum KwinWaylandEvent {
    /// A streamable window has received its initial metadata and is ready to be announced.
    WindowReady(KwinWindowInfo),
    /// Metadata or geometry of an already tracked window changed.
    WindowUpdated(KwinWindowInfo),
    /// Window closed / unmapped.
    WindowClosed { uuid: String },
    /// KWin created a PipeWire screencast node for `uuid`.
    StreamCreated { uuid: String, node_id: u32 },
    /// KWin failed or closed the PipeWire screencast stream for `uuid`.
    StreamClosed { uuid: String, error: Option<String> },
}

struct WindowEntry {
    proxy: OrgKdePlasmaWindow,
    info: KwinWindowInfo,
}

#[derive(Default)]
struct State {
    window_mgmt: Option<OrgKdePlasmaWindowManagement>,
    screencast: Option<ZkdeScreencastUnstableV1>,
    windows: HashMap<String, WindowEntry>,
    /// Map Wayland object id of `OrgKdePlasmaWindow` -> `uuid`, for resolving `parent_window`.
    proxy_to_uuid: HashMap<wayland_client::backend::ObjectId, String>,
    streams: HashMap<String, ZkdeScreencastStreamUnstableV1>,
    events: VecDeque<KwinWaylandEvent>,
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
                "org_kde_plasma_window_management" => {
                    debug!(version, "binding org_kde_plasma_window_management");
                    state.window_mgmt = Some(reg.bind(name, version.min(18), qh, ()));
                }
                "zkde_screencast_unstable_v1" => {
                    debug!(version, "binding zkde_screencast_unstable_v1");
                    state.screencast = Some(reg.bind(name, version.min(4), qh, ()));
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<OrgKdePlasmaWindowManagement, ()> for State {
    fn event(
        state: &mut Self,
        mgmt: &OrgKdePlasmaWindowManagement,
        ev: org_kde_plasma_window_management::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let org_kde_plasma_window_management::Event::WindowWithUuid { id: _, uuid } = ev {
            if state.windows.contains_key(&uuid) {
                return;
            }
            trace!(%uuid, "KWin window appeared");
            let proxy = mgmt.get_window_by_uuid(uuid.clone(), qh, uuid.clone());
            state.proxy_to_uuid.insert(proxy.id(), uuid.clone());
            state.windows.insert(
                uuid.clone(),
                WindowEntry {
                    proxy,
                    info: KwinWindowInfo {
                        uuid,
                        title: String::new(),
                        app_id: String::new(),
                        pid: 0,
                        x: 0,
                        y: 0,
                        width: 0,
                        height: 0,
                        state: 0,
                        parent_uuid: None,
                        initial_state_done: false,
                    },
                },
            );
        }
    }
}

impl Dispatch<OrgKdePlasmaStackingOrder, ()> for State {
    fn event(
        _: &mut Self,
        _: &OrgKdePlasmaStackingOrder,
        _: <OrgKdePlasmaStackingOrder as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<OrgKdePlasmaWindow, String> for State {
    fn event(
        state: &mut Self,
        proxy: &OrgKdePlasmaWindow,
        ev: org_kde_plasma_window::Event,
        uuid: &String,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match ev {
            org_kde_plasma_window::Event::TitleChanged { title } => {
                if let Some(w) = state.windows.get_mut(uuid) {
                    w.info.title = title;
                    if w.info.initial_state_done {
                        state
                            .events
                            .push_back(KwinWaylandEvent::WindowUpdated(w.info.clone()));
                    }
                }
            }
            org_kde_plasma_window::Event::AppIdChanged { app_id } => {
                if let Some(w) = state.windows.get_mut(uuid) {
                    w.info.app_id = app_id;
                    if w.info.initial_state_done {
                        state
                            .events
                            .push_back(KwinWaylandEvent::WindowUpdated(w.info.clone()));
                    }
                }
            }
            org_kde_plasma_window::Event::StateChanged { flags } => {
                if let Some(w) = state.windows.get_mut(uuid) {
                    w.info.state = flags;
                    if w.info.initial_state_done {
                        state
                            .events
                            .push_back(KwinWaylandEvent::WindowUpdated(w.info.clone()));
                    }
                }
            }
            org_kde_plasma_window::Event::Geometry {
                x,
                y,
                width,
                height,
            } => {
                if let Some(w) = state.windows.get_mut(uuid) {
                    w.info.x = x;
                    w.info.y = y;
                    w.info.width = width;
                    w.info.height = height;
                    if w.info.initial_state_done {
                        state
                            .events
                            .push_back(KwinWaylandEvent::WindowUpdated(w.info.clone()));
                    }
                }
            }
            org_kde_plasma_window::Event::PidChanged { pid } => {
                if let Some(w) = state.windows.get_mut(uuid) {
                    w.info.pid = pid;
                    if w.info.initial_state_done {
                        state
                            .events
                            .push_back(KwinWaylandEvent::WindowUpdated(w.info.clone()));
                    }
                }
            }
            org_kde_plasma_window::Event::ParentWindow { parent } => {
                let parent_uuid = parent.and_then(|p| state.proxy_to_uuid.get(&p.id()).cloned());
                if let Some(w) = state.windows.get_mut(uuid) {
                    w.info.parent_uuid = parent_uuid;
                    if w.info.initial_state_done {
                        state
                            .events
                            .push_back(KwinWaylandEvent::WindowUpdated(w.info.clone()));
                    }
                }
            }
            org_kde_plasma_window::Event::InitialState => {
                if let Some(w) = state.windows.get_mut(uuid) {
                    w.info.initial_state_done = true;
                    state
                        .events
                        .push_back(KwinWaylandEvent::WindowReady(w.info.clone()));
                }
            }
            org_kde_plasma_window::Event::Unmapped => {
                state.proxy_to_uuid.remove(&proxy.id());
                state.windows.remove(uuid);
                if let Some(stream) = state.streams.remove(uuid) {
                    stream.close();
                }
                proxy.destroy();
                state
                    .events
                    .push_back(KwinWaylandEvent::WindowClosed { uuid: uuid.clone() });
            }
            _ => {}
        }
    }
}

impl Dispatch<ZkdeScreencastUnstableV1, ()> for State {
    fn event(
        _: &mut Self,
        _: &ZkdeScreencastUnstableV1,
        _: <ZkdeScreencastUnstableV1 as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZkdeScreencastStreamUnstableV1, String> for State {
    fn event(
        state: &mut Self,
        _: &ZkdeScreencastStreamUnstableV1,
        ev: zkde_screencast_stream_unstable_v1::Event,
        uuid: &String,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match ev {
            zkde_screencast_stream_unstable_v1::Event::Created { node } => {
                debug!(%uuid, node, "KWin PipeWire window stream created");
                state.events.push_back(KwinWaylandEvent::StreamCreated {
                    uuid: uuid.clone(),
                    node_id: node,
                });
            }
            zkde_screencast_stream_unstable_v1::Event::Failed { error } => {
                warn!(%uuid, %error, "KWin PipeWire window stream failed");
                state.streams.remove(uuid);
                state.events.push_back(KwinWaylandEvent::StreamClosed {
                    uuid: uuid.clone(),
                    error: Some(error),
                });
            }
            zkde_screencast_stream_unstable_v1::Event::Closed => {
                debug!(%uuid, "KWin PipeWire window stream closed");
                state.streams.remove(uuid);
                state.events.push_back(KwinWaylandEvent::StreamClosed {
                    uuid: uuid.clone(),
                    error: None,
                });
            }
            _ => {}
        }
    }
}

/// Wayland connection to the target KWin session.
pub struct KwinWaylandClient {
    conn: Connection,
    queue: EventQueue<State>,
    state: State,
}

impl KwinWaylandClient {
    /// Connect to the KWin Wayland socket at `socket_path` and verify both
    /// `org_kde_plasma_window_management` and `zkde_screencast_unstable_v1` are offered.
    pub fn connect(socket_path: &Path) -> Result<Self> {
        let stream = UnixStream::connect(socket_path).with_context(|| {
            format!(
                "failed to connect to KWin Wayland socket {}",
                socket_path.display()
            )
        })?;
        let conn = Connection::from_socket(stream)
            .context("failed to initialize Wayland client connection")?;
        let mut queue = conn.new_event_queue();
        let qh = queue.handle();
        let _reg = conn.display().get_registry(&qh, ());
        let mut state = State::default();

        // First roundtrip binds globals; second roundtrip receives initial window list & metadata.
        queue
            .roundtrip(&mut state)
            .context("KWin Wayland registry roundtrip failed")?;
        if state.window_mgmt.is_none() {
            bail!(
                "KWin at {} did not offer org_kde_plasma_window_management \
                 (on KWin <= 6.6, install oriel-server.desktop with X-KDE-Wayland-Interfaces)",
                socket_path.display()
            );
        }
        if state.screencast.is_none() {
            bail!(
                "KWin at {} did not offer zkde_screencast_unstable_v1 \
                 (on KWin <= 6.6, install oriel-server.desktop with X-KDE-Wayland-Interfaces)",
                socket_path.display()
            );
        }
        queue
            .roundtrip(&mut state)
            .context("KWin initial window enumeration roundtrip failed")?;
        // A third roundtrip drains `initial_state` events for proxies bound in roundtrip 2.
        queue
            .roundtrip(&mut state)
            .context("KWin window initial_state roundtrip failed")?;

        Ok(Self { conn, queue, state })
    }

    pub fn as_raw_fd(&self) -> RawFd {
        self.conn.as_fd().as_raw_fd()
    }

    /// Flush outgoing requests and read/dispatch any ready Wayland events without blocking.
    pub fn dispatch_nonblocking(&mut self) -> Result<()> {
        let _ = self.conn.flush();
        self.queue
            .dispatch_pending(&mut self.state)
            .context("Wayland dispatch_pending failed")?;
        if let Some(guard) = self.conn.prepare_read() {
            match guard.read() {
                Ok(_) => {}
                Err(wayland_client::backend::WaylandError::Io(e))
                    if e.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(e) => return Err(e).context("KWin Wayland socket read failed"),
            }
            self.queue
                .dispatch_pending(&mut self.state)
                .context("Wayland dispatch_pending after read failed")?;
        }
        Ok(())
    }

    pub fn flush(&self) {
        let _ = self.conn.flush();
    }

    pub fn pop_event(&mut self) -> Option<KwinWaylandEvent> {
        self.state.events.pop_front()
    }

    /// Ask KWin to create a PipeWire screencast node for `uuid`.
    pub fn request_stream(&mut self, uuid: &str) {
        if self.state.streams.contains_key(uuid) {
            return;
        }
        let Some(sc) = self.state.screencast.as_ref() else {
            return;
        };
        let qh = self.queue.handle();
        let stream = sc.stream_window(uuid.to_owned(), POINTER_HIDDEN, &qh, uuid.to_owned());
        self.state.streams.insert(uuid.to_owned(), stream);
        let _ = self.conn.flush();
    }

    pub fn destroy_stream(&mut self, uuid: &str) {
        if let Some(stream) = self.state.streams.remove(uuid) {
            stream.close();
            let _ = self.conn.flush();
        }
    }

    /// Raise and activate window `uuid` in KWin so subsequent EIS input lands on it.
    pub fn activate_window(&mut self, uuid: &str) {
        if let Some(w) = self.state.windows.get(uuid) {
            w.proxy.set_state(STATE_ACTIVE, STATE_ACTIVE);
            let _ = self.conn.flush();
        }
    }

    /// Update maximized, fullscreen, and active flags on window `uuid`.
    pub fn set_window_states(
        &mut self,
        uuid: &str,
        maximized: bool,
        fullscreen: bool,
        activated: bool,
    ) {
        let Some(w) = self.state.windows.get(uuid) else {
            return;
        };
        let mut mask = STATE_MAXIMIZED | STATE_FULLSCREEN;
        let mut bits = 0u32;
        if maximized {
            bits |= STATE_MAXIMIZED;
        }
        if fullscreen {
            bits |= STATE_FULLSCREEN;
        }
        if activated {
            mask |= STATE_ACTIVE;
            bits |= STATE_ACTIVE;
        }
        w.proxy.set_state(mask, bits);
        let _ = self.conn.flush();
    }

    pub fn close_window(&mut self, uuid: &str) {
        if let Some(w) = self.state.windows.get(uuid) {
            w.proxy.close();
            let _ = self.conn.flush();
        }
    }
}

/// Resize KWin window `uuid` to `width`x`height` (logical frame geometry) via a one-shot
/// KWin script on `dbus_address`. Runs synchronously (call from a background thread/task).
pub fn resize_window_via_kwin_script(
    dbus_address: &str,
    uuid: &str,
    width: u32,
    height: u32,
) -> Result<()> {
    if width == 0 || height == 0 {
        return Ok(());
    }
    let seq = RESIZE_SCRIPT_SEQ.fetch_add(1, Ordering::Relaxed);
    let plugin_name = format!("oriel-resize-{}-{seq}", std::process::id());
    let script_path = std::env::temp_dir().join(format!("{plugin_name}.js"));
    let uuid_json = serde_json::to_string(uuid).context("failed to encode window uuid")?;
    let js = format!(
        "workspace.windowList().forEach(function(w) {{\n\
           if (w.internalId.toString() === {uuid_json}) {{\n\
             var g = w.frameGeometry;\n\
             w.frameGeometry = {{ x: g.x, y: g.y, width: {width}, height: {height} }};\n\
           }}\n\
         }});\n"
    );
    std::fs::write(&script_path, js).with_context(|| {
        format!(
            "failed to write temporary KWin resize script {}",
            script_path.display()
        )
    })?;

    let res = (|| -> Result<()> {
        let conn = zbus::blocking::connection::Builder::address(dbus_address)?
            .build()
            .context("failed to connect to KWin D-Bus for resize script")?;
        let script_path_str = script_path
            .to_str()
            .context("non-UTF-8 temp path for resize script")?;
        let reply = conn
            .call_method(
                Some("org.kde.KWin"),
                "/Scripting",
                Some("org.kde.kwin.Scripting"),
                "loadScript",
                &(script_path_str, plugin_name.as_str()),
            )
            .context("org.kde.kwin.Scripting.loadScript failed")?;
        let script_id: i32 = reply.body().deserialize()?;
        if script_id < 0 {
            bail!("KWin loadScript returned {script_id}");
        }
        let script_obj = format!("/Scripting/Script{script_id}");
        conn.call_method(
            Some("org.kde.KWin"),
            script_obj.as_str(),
            Some("org.kde.kwin.Script"),
            "run",
            &(),
        )
        .context("org.kde.kwin.Script.run failed")?;
        let _ = conn.call_method(
            Some("org.kde.KWin"),
            "/Scripting",
            Some("org.kde.kwin.Scripting"),
            "unloadScript",
            &(plugin_name.as_str(),),
        );
        Ok(())
    })();

    let _ = std::fs::remove_file(&script_path);
    res
}
