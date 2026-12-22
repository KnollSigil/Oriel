//! KWin attach backend (Phase 1 MVP).
//!
//! Instead of running Oriel's own headless Wayland compositor and private D-Bus session,
//! attaches directly to an existing KWin Wayland session:
//! - Window listing, metadata, geometry, activation/raise, maximize/fullscreen and close run
//!   over `org_kde_plasma_window_management` ([`wayland`]).
//! - Per-window video streams run over `zkde_screencast_unstable_v1` + PipeWire DMA-BUF ->
//!   [`crate::gpu::GpuImporter`] zero-copy VRAM (with automatic MemFd fallback)
//!   ([`pipewire_capture`]).
//! - Pointer, scroll and keyboard input run over `org.kde.KWin.EIS.RemoteDesktop` + `reis`
//!   ([`eis`]), translating window-local coordinates using `frameGeometry` and activating the
//!   target window before clicking or typing.
//! - Programmatic window resizing uses a one-shot KWin script on `org.kde.KWin /Scripting`.
//!
//! Exposes the same `(CompositorHandle, UnboundedReceiver<CompositorEvent>, oneshot::Receiver<()>)`
//! interface as [`crate::compositor::start_compositor`], so QUIC streaming, video encoding,
//! and Oriel clients work unchanged.

pub mod clipboard;
pub mod discovery;
pub mod eis;
pub mod pipewire_capture;
pub mod wayland;

use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::os::fd::BorrowedFd;
use std::os::unix::fs::FileTypeExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc as std_mpsc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use calloop::generic::Generic;
use calloop::{EventLoop, Interest, Mode, PostAction};
use oriel_proto::{FrameRect, LaunchState, WindowId, WINDOW_LAUNCH_ID_BASE};
use tokio::sync::{mpsc, oneshot};
use tracing::{debug, info, warn};

use crate::compositor::{CompositorCommand, CompositorEvent, CompositorHandle};
use crate::damage::FrameDamage;
use crate::gpu::{FramePixels, GpuMode};

use self::clipboard::KwinClipboardBridge;
use self::eis::KwinEisInput;
use self::pipewire_capture::{CapturedFrame, PipewireCapture};
use self::wayland::{
    resize_window_via_kwin_script, KwinWaylandClient, KwinWaylandEvent, KwinWindowInfo,
    STATE_FULLSCREEN, STATE_MAXIMIZED,
};

/// Connection target for attaching to an existing KWin Wayland session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KwinAttachConfig {
    /// Absolute path to the KWin Wayland socket (e.g. `/run/user/1000/wayland-0`).
    pub wayland_socket: PathBuf,
    /// D-Bus session address of the KWin session (e.g. `unix:path=/run/user/1000/bus`).
    pub dbus_address: String,
    /// Path to the PipeWire socket of the KWin session (e.g. `/run/user/1000/pipewire-0`).
    pub pipewire_socket: PathBuf,
    /// Runtime directory of the attached KWin session.
    pub runtime_dir: PathBuf,
    /// Optional initial command to launch inside the attached session.
    pub initial_command: Vec<String>,
}

impl KwinAttachConfig {
    /// Discover a KWin Wayland session in `host_runtime_dir` (or use explicit overrides).
    pub fn discover(
        host_runtime_dir: &Path,
        wayland_display: Option<&str>,
        dbus_address: Option<&str>,
        initial_command: Vec<String>,
    ) -> Result<Self> {
        let (wayland_socket, runtime_dir) =
            resolve_wayland_socket(host_runtime_dir, wayland_display)?;
        let dbus_address = match dbus_address {
            Some(addr) if !addr.trim().is_empty() => addr.to_owned(),
            _ => crate::dbus_forward::user_bus_address(&runtime_dir)
                .or_else(|| crate::dbus_forward::user_bus_address(host_runtime_dir))
                .or_else(|| std::env::var("DBUS_SESSION_BUS_ADDRESS").ok())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "no D-Bus session bus found in {} (pass --kwin-dbus-address)",
                        runtime_dir.display()
                    )
                })?,
        };
        let pipewire_socket = [
            runtime_dir.join("pipewire-0"),
            host_runtime_dir.join("pipewire-0"),
        ]
        .into_iter()
        .find(|p| is_unix_socket(p))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no PipeWire socket (pipewire-0) found in {} or {}",
                runtime_dir.display(),
                host_runtime_dir.display()
            )
        })?;

        Ok(Self {
            wayland_socket,
            dbus_address,
            pipewire_socket,
            runtime_dir,
            initial_command,
        })
    }
}

fn resolve_wayland_socket(
    host_runtime_dir: &Path,
    explicit: Option<&str>,
) -> Result<(PathBuf, PathBuf)> {
    if let Some(spec) = explicit {
        let p = PathBuf::from(spec);
        let socket = if p.is_absolute() {
            p
        } else {
            host_runtime_dir.join(p)
        };
        if !is_unix_socket(&socket) {
            bail!("Wayland socket {} does not exist", socket.display());
        }
        let rt = socket
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| host_runtime_dir.to_path_buf());
        return Ok((socket, rt));
    }

    if let Some(env_disp) = std::env::var_os("WAYLAND_DISPLAY") {
        let p = PathBuf::from(env_disp);
        let socket = if p.is_absolute() {
            p
        } else {
            host_runtime_dir.join(p)
        };
        if is_unix_socket(&socket) {
            let rt = socket
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| host_runtime_dir.to_path_buf());
            return Ok((socket, rt));
        }
    }

    for idx in 0..16 {
        let candidate = host_runtime_dir.join(format!("wayland-{idx}"));
        if is_unix_socket(&candidate) {
            return Ok((candidate, host_runtime_dir.to_path_buf()));
        }
    }

    bail!(
        "no KWin Wayland socket found in {} (set WAYLAND_DISPLAY or pass --kwin-wayland-display)",
        host_runtime_dir.display()
    )
}

fn is_unix_socket(path: &Path) -> bool {
    std::fs::metadata(path)
        .map(|m| m.file_type().is_socket())
        .unwrap_or(false)
}

struct CachedFrame {
    width: u32,
    height: u32,
    pixels: FramePixels,
}

struct AttachedWindow {
    window_id: WindowId,
    info: KwinWindowInfo,
    announced: bool,
    has_window_entry: bool,
    stream_requested: bool,
    streaming: bool,
    last_frame: Option<CachedFrame>,
}

fn kwin_window_label(window_id: WindowId, info: &KwinWindowInfo) -> String {
    if !info.title.is_empty() {
        info.title.clone()
    } else if !info.app_id.is_empty() {
        info.app_id.clone()
    } else {
        format!("Window #{window_id}")
    }
}

struct LaunchedApp {
    name: String,
    pid: u32,
    pgid: i32,
    state: LaunchState,
    claimed_window: Option<WindowId>,
}

#[derive(Default)]
struct KwinTabletToolState {
    window_id: Option<WindowId>,
    tip_down: bool,
    buttons: HashSet<u32>,
}

struct AttachState {
    config: KwinAttachConfig,
    wl: KwinWaylandClient,
    eis: KwinEisInput,
    clipboard: Option<KwinClipboardBridge>,
    capture: PipewireCapture,
    event_tx: mpsc::UnboundedSender<CompositorEvent>,
    cmd_tx_internal: calloop::channel::Sender<CompositorCommand>,
    resize_tx: std_mpsc::Sender<(String, u32, u32)>,
    next_window_id: WindowId,
    windows_by_uuid: HashMap<String, AttachedWindow>,
    uuid_by_id: HashMap<WindowId, String>,
    last_pointer_local: HashMap<WindowId, (f64, f64)>,
    tablet_tools: HashMap<u32, KwinTabletToolState>,
    launched_apps: HashMap<u64, LaunchedApp>,
    initial_launched: bool,
    should_quit: bool,
}

/// Start the KWin attach backend thread.
///
/// Returns the same `(CompositorHandle, event_rx, exited_rx)` tuple as
/// [`crate::compositor::start_compositor`], so the QUIC server drives it identically.
pub fn start_kwin_attach(
    config: KwinAttachConfig,
    gpu_mode: GpuMode,
) -> Result<(
    CompositorHandle,
    mpsc::UnboundedReceiver<CompositorEvent>,
    oneshot::Receiver<()>,
)> {
    let (cmd_tx, cmd_rx) = calloop::channel::channel::<CompositorCommand>();
    let (event_tx, event_rx) = mpsc::unbounded_channel::<CompositorEvent>();
    let (exited_tx, exited_rx) = oneshot::channel::<()>();
    let (ready_tx, ready_rx) = std_mpsc::channel::<Result<()>>();

    let socket_name: OsString = config
        .wayland_socket
        .file_name()
        .map(OsString::from)
        .unwrap_or_else(|| config.wayland_socket.as_os_str().to_os_string());
    let cmd_tx_internal = cmd_tx.clone();

    std::thread::Builder::new()
        .name("oriel-kwin-attach".into())
        .spawn(move || {
            let res = run_attach_loop(
                config,
                gpu_mode,
                cmd_rx,
                cmd_tx_internal,
                event_tx,
                ready_tx,
            );
            if let Err(err) = res {
                warn!(error = %format!("{err:#}"), "KWin attach backend exited with error");
            }
            let _ = exited_tx.send(());
        })
        .context("failed to spawn KWin attach backend thread")?;

    ready_rx
        .recv()
        .context("KWin attach backend exited during initialization")??;

    Ok((
        CompositorHandle {
            socket_name,
            cmd_tx,
        },
        event_rx,
        exited_rx,
    ))
}

fn run_attach_loop(
    config: KwinAttachConfig,
    gpu_mode: GpuMode,
    cmd_rx: calloop::channel::Channel<CompositorCommand>,
    cmd_tx_internal: calloop::channel::Sender<CompositorCommand>,
    event_tx: mpsc::UnboundedSender<CompositorEvent>,
    ready_tx: std_mpsc::Sender<Result<()>>,
) -> Result<()> {
    let wl = match KwinWaylandClient::connect(&config.wayland_socket) {
        Ok(w) => w,
        Err(err) => {
            let _ = ready_tx.send(Err(err));
            return Ok(());
        }
    };
    let eis = match KwinEisInput::connect(&config.dbus_address) {
        Ok(e) => e,
        Err(err) => {
            let _ = ready_tx.send(Err(err));
            return Ok(());
        }
    };
    let clipboard = match KwinClipboardBridge::connect(
        &config.wayland_socket,
        config.dbus_address.clone(),
        event_tx.clone(),
    ) {
        Ok(cb) => {
            info!("KWin attach clipboard bridge ready (ext_data_control_v1)");
            Some(cb)
        }
        Err(err) => {
            warn!(error = %format!("{err:#}"), "KWin attach clipboard bridge unavailable; continuing without clipboard sync");
            None
        }
    };
    let (frame_mailbox, frame_ping_source) = pipewire_capture::FrameMailbox::new()?;
    let capture = match PipewireCapture::start(
        config.pipewire_socket.clone(),
        gpu_mode,
        frame_mailbox.clone(),
    ) {
        Ok(c) => c,
        Err(err) => {
            let _ = ready_tx.send(Err(err));
            return Ok(());
        }
    };

    // Coalesced background worker for KWin script window resizes (latest-wins per UUID).
    let (resize_tx, resize_rx) = std_mpsc::channel::<(String, u32, u32)>();
    let resize_dbus = config.dbus_address.clone();
    std::thread::Builder::new()
        .name("oriel-kwin-resize".into())
        .spawn(move || run_resize_worker(resize_dbus, resize_rx))
        .context("failed to spawn KWin resize worker")?;

    let mut event_loop: EventLoop<AttachState> =
        EventLoop::try_new().context("failed to create calloop EventLoop for KWin attach")?;
    let handle = event_loop.handle();

    let wl_fd = wl.as_raw_fd();
    let eis_fd = eis.as_raw_fd();

    // SAFETY: `wl` lives inside `AttachState` for the entire lifetime of `event_loop`
    // and is never closed before the loop terminates.
    let wl_source = Generic::new(
        unsafe { BorrowedFd::borrow_raw(wl_fd) },
        Interest::READ,
        Mode::Level,
    );
    handle
        .insert_source(wl_source, |_, _, state| {
            if let Err(err) = state.wl.dispatch_nonblocking() {
                warn!(error = %err, "KWin Wayland connection closed");
                state.should_quit = true;
                return Ok(PostAction::Remove);
            }
            state.drain_wayland_events();
            Ok(PostAction::Continue)
        })
        .map_err(|e| anyhow::anyhow!("insert Wayland source failed: {e}"))?;

    // SAFETY: `eis` lives inside `AttachState` for the entire lifetime of `event_loop`.
    let eis_source = Generic::new(
        unsafe { BorrowedFd::borrow_raw(eis_fd) },
        Interest::READ,
        Mode::Level,
    );
    handle
        .insert_source(eis_source, |_, _, state| {
            state.eis.pump_events();
            Ok(PostAction::Continue)
        })
        .map_err(|e| anyhow::anyhow!("insert EIS source failed: {e}"))?;

    if let Some(cb) = clipboard.as_ref() {
        let cb_fd = cb.as_raw_fd();
        // SAFETY: `clipboard` lives inside `AttachState` for the lifetime of `event_loop`
        // unless dropped cleanly after `PostAction::Remove`.
        let cb_source = Generic::new(
            unsafe { BorrowedFd::borrow_raw(cb_fd) },
            Interest::READ,
            Mode::Level,
        );
        handle
            .insert_source(cb_source, |_, _, state| {
                if let Some(cb) = state.clipboard.as_mut() {
                    if let Err(err) = cb.dispatch_nonblocking() {
                        warn!(error = %err, "KWin clipboard Wayland connection closed");
                        state.clipboard = None;
                        return Ok(PostAction::Remove);
                    }
                }
                Ok(PostAction::Continue)
            })
            .map_err(|e| anyhow::anyhow!("insert clipboard source failed: {e}"))?;
    }

    handle
        .insert_source(cmd_rx, |ev, _, state| match ev {
            calloop::channel::Event::Msg(cmd) => state.handle_command(cmd),
            calloop::channel::Event::Closed => {
                state.should_quit = true;
            }
        })
        .map_err(|e| anyhow::anyhow!("insert command channel failed: {e}"))?;

    handle
        .insert_source(frame_ping_source, move |_, _, state| {
            for frame in frame_mailbox.drain() {
                state.handle_captured_frame(frame);
            }
        })
        .map_err(|e| anyhow::anyhow!("insert frame mailbox failed: {e}"))?;

    let mut state = AttachState {
        config,
        wl,
        eis,
        clipboard,
        capture,
        event_tx,
        cmd_tx_internal,
        resize_tx,
        next_window_id: 1,
        windows_by_uuid: HashMap::new(),
        uuid_by_id: HashMap::new(),
        last_pointer_local: HashMap::new(),
        tablet_tools: HashMap::new(),
        launched_apps: HashMap::new(),
        initial_launched: false,
        should_quit: false,
    };

    // Process windows already enumerated during the startup roundtrips.
    state.drain_wayland_events();
    info!(
        wayland = %state.config.wayland_socket.display(),
        windows = state.windows_by_uuid.len(),
        "KWin attach backend ready"
    );
    let _ = ready_tx.send(Ok(()));

    while !state.should_quit {
        event_loop
            .dispatch(Some(Duration::from_millis(250)), &mut state)
            .context("KWin attach event loop dispatch failed")?;
        state.wl.flush();
        if let Some(cb) = state.clipboard.as_ref() {
            cb.flush();
        }
    }

    state.eis.release_all();
    Ok(())
}

fn run_resize_worker(dbus_address: String, rx: std_mpsc::Receiver<(String, u32, u32)>) {
    while let Ok(first) = rx.recv() {
        let mut latest: HashMap<String, (u32, u32)> = HashMap::new();
        latest.insert(first.0, (first.1, first.2));
        while let Ok((uuid, w, h)) = rx.try_recv() {
            latest.insert(uuid, (w, h));
        }
        for (uuid, (w, h)) in latest {
            if let Err(err) = resize_window_via_kwin_script(&dbus_address, &uuid, w, h) {
                debug!(%uuid, w, h, error = %err, "KWin resize script failed");
            }
        }
    }
}

impl AttachState {
    fn drain_wayland_events(&mut self) {
        while let Some(ev) = self.wl.pop_event() {
            match ev {
                KwinWaylandEvent::WindowReady(info) => self.on_window_ready(info),
                KwinWaylandEvent::WindowUpdated(info) => self.on_window_updated(info),
                KwinWaylandEvent::WindowClosed { uuid } => self.on_window_closed(&uuid),
                KwinWaylandEvent::StreamCreated { uuid, node_id } => {
                    self.on_stream_created(&uuid, node_id)
                }
                KwinWaylandEvent::StreamClosed { uuid, error } => {
                    self.on_stream_closed(&uuid, error)
                }
            }
        }
    }

    fn on_window_ready(&mut self, info: KwinWindowInfo) {
        let uuid = info.uuid.clone();
        let streamable = info.is_streamable();
        if let Some(existing) = self.windows_by_uuid.get_mut(&uuid) {
            existing.info = info;
            if streamable && !existing.announced {
                self.announce_window(&uuid);
            }
            return;
        }
        let window_id = self.next_window_id;
        self.next_window_id += 1;
        self.uuid_by_id.insert(window_id, uuid.clone());
        self.windows_by_uuid.insert(
            uuid.clone(),
            AttachedWindow {
                window_id,
                info,
                announced: false,
                has_window_entry: false,
                stream_requested: false,
                streaming: false,
                last_frame: None,
            },
        );
        if streamable {
            self.announce_window(&uuid);
        }
    }

    fn announce_window(&mut self, uuid: &str) {
        let Some(win) = self.windows_by_uuid.get_mut(uuid) else {
            return;
        };
        if win.announced {
            return;
        }
        win.announced = true;
        let window_id = win.window_id;
        let title = win.info.title.clone();
        let app_id = win.info.app_id.clone();
        let width = win.info.width.max(1);
        let height = win.info.height.max(1);
        let pid = win.info.pid;
        let parent_uuid = win.info.parent_uuid.clone();
        let need_stream = !win.stream_requested;
        win.stream_requested = true;

        let _ = self.event_tx.send(CompositorEvent::WindowCreated {
            window_id,
            title,
            app_id,
            width,
            height,
        });
        // KWin's `stream_window` already renders KWin's server-side titlebar inside the
        // video stream, so tell Oriel clients not to add a duplicate local titlebar.
        let _ = self.event_tx.send(CompositorEvent::SetDecorationMode {
            window_id,
            server_side: false,
        });
        if let Some(p_uuid) = parent_uuid {
            if let Some(parent) = self.windows_by_uuid.get(&p_uuid) {
                if parent.announced {
                    let _ = self.event_tx.send(CompositorEvent::WindowParent {
                        window_id,
                        parent_id: Some(parent.window_id),
                        modal: false,
                    });
                }
            }
        }
        let _ = self.event_tx.send(CompositorEvent::WindowConfigured {
            window_id,
            width,
            height,
            scale_factor: 1.0,
        });

        let claimed = self.claim_launched_app_window(pid, window_id);
        if !claimed {
            if let Some(win) = self.windows_by_uuid.get_mut(uuid) {
                win.has_window_entry = true;
                let name = kwin_window_label(window_id, &win.info);
                let _ = self.event_tx.send(CompositorEvent::AppState {
                    launch_id: WINDOW_LAUNCH_ID_BASE | window_id,
                    name,
                    state: LaunchState::Running,
                });
            }
        }

        if need_stream {
            self.wl.request_stream(uuid);
        }
    }

    fn claim_launched_app_window(&mut self, pid: u32, window_id: WindowId) -> bool {
        if pid == 0 {
            return false;
        }
        for (&launch_id, app) in &mut self.launched_apps {
            if app.pid == pid && app.claimed_window.is_none() {
                app.claimed_window = Some(window_id);
                if matches!(app.state, LaunchState::Launching) {
                    app.state = LaunchState::Running;
                    let _ = self.event_tx.send(CompositorEvent::AppState {
                        launch_id,
                        name: app.name.clone(),
                        state: LaunchState::Running,
                    });
                }
                let _ = self.event_tx.send(CompositorEvent::AppWindow {
                    launch_id,
                    window_id,
                });
                return true;
            }
        }
        false
    }

    fn on_window_updated(&mut self, info: KwinWindowInfo) {
        let uuid = info.uuid.clone();
        let streamable = info.is_streamable();
        let Some(win) = self.windows_by_uuid.get_mut(&uuid) else {
            self.on_window_ready(info);
            return;
        };
        let prev_w = win.info.width;
        let prev_h = win.info.height;
        let prev_max = (win.info.state & STATE_MAXIMIZED) != 0;
        let prev_fs = (win.info.state & STATE_FULLSCREEN) != 0;
        let prev_parent = win.info.parent_uuid.clone();
        let prev_label = kwin_window_label(win.window_id, &win.info);
        let was_announced = win.announced;
        let window_id = win.window_id;
        win.info = info;

        if !was_announced {
            if streamable {
                self.announce_window(&uuid);
            }
            return;
        }

        let new_w = win.info.width;
        let new_h = win.info.height;
        let new_max = (win.info.state & STATE_MAXIMIZED) != 0;
        let new_fs = (win.info.state & STATE_FULLSCREEN) != 0;
        let new_parent = win.info.parent_uuid.clone();
        let new_label = kwin_window_label(window_id, &win.info);
        let has_window_entry = win.has_window_entry;
        let pid = win.info.pid;

        if (new_w != prev_w || new_h != prev_h) && new_w > 0 && new_h > 0 {
            let _ = self.event_tx.send(CompositorEvent::WindowConfigured {
                window_id,
                width: new_w,
                height: new_h,
                scale_factor: 1.0,
            });
        }
        if new_max != prev_max {
            let _ = self.event_tx.send(CompositorEvent::SetMaximized {
                window_id,
                maximized: new_max,
            });
        }
        if new_fs != prev_fs {
            let _ = self.event_tx.send(CompositorEvent::SetFullscreen {
                window_id,
                fullscreen: new_fs,
            });
        }
        if new_parent != prev_parent {
            let parent_id = new_parent
                .as_deref()
                .and_then(|u| self.windows_by_uuid.get(u))
                .filter(|p| p.announced)
                .map(|p| p.window_id);
            let _ = self.event_tx.send(CompositorEvent::WindowParent {
                window_id,
                parent_id,
                modal: false,
            });
        }
        if self.claim_launched_app_window(pid, window_id) {
            if has_window_entry {
                if let Some(win) = self.windows_by_uuid.get_mut(&uuid) {
                    win.has_window_entry = false;
                }
                let _ = self.event_tx.send(CompositorEvent::AppState {
                    launch_id: WINDOW_LAUNCH_ID_BASE | window_id,
                    name: new_label,
                    state: LaunchState::Exited(0),
                });
            }
        } else if has_window_entry && new_label != prev_label {
            let _ = self.event_tx.send(CompositorEvent::AppState {
                launch_id: WINDOW_LAUNCH_ID_BASE | window_id,
                name: new_label,
                state: LaunchState::Running,
            });
        }
    }

    fn any_other_tablet_tool_holds(&self, exclude_tool: u32, button: u32) -> bool {
        self.tablet_tools.iter().any(|(&tid, t)| {
            tid != exclude_tool
                && (t.buttons.contains(&button)
                    || (button == oriel_proto::TABLET_BTN_LEFT && t.tip_down))
        })
    }

    fn release_kwin_tablet_tool_with_map(
        eis: &mut KwinEisInput,
        tablet_tools: &mut HashMap<u32, KwinTabletToolState>,
        tool_id: u32,
        remove: bool,
    ) {
        let mut tool = if remove {
            let Some(t) = tablet_tools.remove(&tool_id) else {
                return;
            };
            t
        } else {
            let Some(t) = tablet_tools.get_mut(&tool_id) else {
                return;
            };
            std::mem::take(t)
        };
        let was_tip = std::mem::take(&mut tool.tip_down);
        let mut had_left = false;
        for button in tool.buttons.drain() {
            if button == oriel_proto::TABLET_BTN_LEFT {
                had_left = true;
            }
            let still_held = tablet_tools.iter().any(|(&tid, t)| {
                tid != tool_id
                    && (t.buttons.contains(&button)
                        || (button == oriel_proto::TABLET_BTN_LEFT && t.tip_down))
            });
            if !still_held {
                eis.pointer_button(button, false);
            }
        }
        if was_tip && !had_left {
            let still_held = tablet_tools.iter().any(|(&tid, t)| {
                tid != tool_id && (t.buttons.contains(&oriel_proto::TABLET_BTN_LEFT) || t.tip_down)
            });
            if !still_held {
                eis.pointer_button(oriel_proto::TABLET_BTN_LEFT, false);
            }
        }
    }

    fn on_window_closed(&mut self, uuid: &str) {
        let Some(win) = self.windows_by_uuid.remove(uuid) else {
            return;
        };
        self.uuid_by_id.remove(&win.window_id);
        self.last_pointer_local.remove(&win.window_id);
        let matching_tools: Vec<u32> = self
            .tablet_tools
            .iter()
            .filter_map(|(&tid, t)| (t.window_id == Some(win.window_id)).then_some(tid))
            .collect();
        for tid in matching_tools {
            Self::release_kwin_tablet_tool_with_map(
                &mut self.eis,
                &mut self.tablet_tools,
                tid,
                false,
            );
        }
        if win.streaming {
            self.capture.remove_stream(win.window_id);
        }
        if win.has_window_entry {
            let name = kwin_window_label(win.window_id, &win.info);
            let _ = self.event_tx.send(CompositorEvent::AppState {
                launch_id: WINDOW_LAUNCH_ID_BASE | win.window_id,
                name,
                state: LaunchState::Exited(0),
            });
        }
        if win.announced {
            let _ = self.event_tx.send(CompositorEvent::WindowClosed {
                window_id: win.window_id,
            });
        }
    }

    fn on_stream_created(&mut self, uuid: &str, node_id: u32) {
        let Some(win) = self.windows_by_uuid.get_mut(uuid) else {
            self.wl.destroy_stream(uuid);
            return;
        };
        win.streaming = true;
        self.capture.add_stream(win.window_id, node_id);
    }

    fn on_stream_closed(&mut self, uuid: &str, error: Option<String>) {
        if let Some(win) = self.windows_by_uuid.get_mut(uuid) {
            if let Some(err) = error {
                warn!(window_id = win.window_id, %uuid, error = %err, "KWin stream failed");
            }
            if win.streaming {
                self.capture.remove_stream(win.window_id);
                win.streaming = false;
            }
            win.stream_requested = false;
        }
    }

    fn handle_captured_frame(&mut self, frame: CapturedFrame) {
        let Some(uuid) = self.uuid_by_id.get(&frame.window_id).cloned() else {
            return;
        };
        let Some(win) = self.windows_by_uuid.get_mut(&uuid) else {
            return;
        };
        if !win.announced {
            return;
        }
        let rect = FrameRect {
            x: 0,
            y: 0,
            width: frame.width,
            height: frame.height,
        };
        win.last_frame = Some(CachedFrame {
            width: frame.width,
            height: frame.height,
            pixels: frame.pixels.clone(),
        });
        let _ = self.event_tx.send(CompositorEvent::FrameCommitted {
            window_id: frame.window_id,
            width: frame.width,
            height: frame.height,
            logical_width: frame.width,
            logical_height: frame.height,
            geometry: rect,
            input_bounds: rect,
            pixels: frame.pixels,
            damage: FrameDamage::Full,
        });
    }

    fn handle_command(&mut self, cmd: CompositorCommand) {
        match cmd {
            CompositorCommand::SessionReady => {
                if !self.initial_launched && !self.config.initial_command.is_empty() {
                    self.initial_launched = true;
                    let argv = self.config.initial_command.clone();
                    self.spawn_initial_command(&argv);
                }
            }
            CompositorCommand::ConfigureWindow {
                window_id,
                width,
                height,
                maximized,
                fullscreen,
                activated,
                ..
            } => {
                let Some(uuid) = self.uuid_by_id.get(&window_id).cloned() else {
                    return;
                };
                self.wl
                    .set_window_states(&uuid, maximized, fullscreen, activated);
                if !maximized && !fullscreen && width > 0 && height > 0 {
                    if let Some(win) = self.windows_by_uuid.get(&uuid) {
                        if win.info.width != width || win.info.height != height {
                            let _ = self.resize_tx.send((uuid, width, height));
                        }
                    }
                }
            }
            CompositorCommand::CloseWindow { window_id } => {
                if let Some(uuid) = self.uuid_by_id.get(&window_id).cloned() {
                    self.wl.close_window(&uuid);
                }
            }
            CompositorCommand::PointerMotion { window_id, x, y } => {
                self.last_pointer_local.insert(window_id, (x, y));
                if let Some((gx, gy)) = self.to_screen_coords(window_id, x, y) {
                    self.eis.pointer_motion_abs(gx, gy);
                }
            }
            CompositorCommand::PointerButton {
                window_id,
                button,
                pressed,
            } => {
                if pressed {
                    self.ensure_window_active(window_id);
                    if let Some(&(lx, ly)) = self.last_pointer_local.get(&window_id) {
                        if let Some((gx, gy)) = self.to_screen_coords(window_id, lx, ly) {
                            self.eis.pointer_motion_abs(gx, gy);
                        }
                    }
                }
                self.eis.pointer_button(button, pressed);
            }
            CompositorCommand::PointerAxis { window_id, dx, dy } => {
                self.ensure_window_active(window_id);
                self.eis.pointer_scroll(dx, dy);
            }
            CompositorCommand::TabletAdded { .. } | CompositorCommand::TabletRemoved { .. } => {}
            CompositorCommand::TabletToolAdded { tool_id, .. } => {
                if self.tablet_tools.contains_key(&tool_id) {
                    Self::release_kwin_tablet_tool_with_map(
                        &mut self.eis,
                        &mut self.tablet_tools,
                        tool_id,
                        true,
                    );
                }
                if self.tablet_tools.len() < oriel_proto::MAX_TABLET_TOOLS {
                    self.tablet_tools
                        .insert(tool_id, KwinTabletToolState::default());
                }
            }
            CompositorCommand::TabletToolRemoved { tool_id } => {
                Self::release_kwin_tablet_tool_with_map(
                    &mut self.eis,
                    &mut self.tablet_tools,
                    tool_id,
                    true,
                );
            }
            CompositorCommand::TabletToolFrame(frame) => {
                let Some(window_id) = self.tablet_tools.get_mut(&frame.tool_id).map(|tool| {
                    let wid = frame
                        .proximity_in
                        .map(|(_, wid)| wid)
                        .or(frame.window_id)
                        .or(tool.window_id);
                    tool.window_id = wid;
                    wid
                }) else {
                    return;
                };

                if let (Some((x, y)), Some(wid)) = (
                    frame.motion.filter(|(x, y)| x.is_finite() && y.is_finite()),
                    window_id,
                ) {
                    self.last_pointer_local.insert(wid, (x, y));
                    if let Some((gx, gy)) = self.to_screen_coords(wid, x, y) {
                        self.eis.pointer_motion_abs(gx, gy);
                    }
                }
                for tip_down in frame
                    .tip_events
                    .into_iter()
                    .take(oriel_proto::MAX_TABLET_EVENTS_PER_FRAME)
                {
                    let Some(wid) = window_id else {
                        break;
                    };
                    let Some(next_left) = self.tablet_tools.get_mut(&frame.tool_id).and_then(|t| {
                        oriel_proto::apply_tablet_emulated_tip(
                            &mut t.tip_down,
                            &t.buttons,
                            tip_down,
                        )
                    }) else {
                        break;
                    };
                    if next_left {
                        self.ensure_window_active(wid);
                        if let Some(&(lx, ly)) = self.last_pointer_local.get(&wid) {
                            if let Some((gx, gy)) = self.to_screen_coords(wid, lx, ly) {
                                self.eis.pointer_motion_abs(gx, gy);
                            }
                        }
                    }
                    if !self
                        .any_other_tablet_tool_holds(frame.tool_id, oriel_proto::TABLET_BTN_LEFT)
                    {
                        self.eis
                            .pointer_button(oriel_proto::TABLET_BTN_LEFT, next_left);
                    }
                }
                for (button, pressed) in frame
                    .buttons
                    .into_iter()
                    .take(oriel_proto::MAX_TABLET_EVENTS_PER_FRAME)
                {
                    let (Some(wid), Some(ptr_btn)) =
                        (window_id, oriel_proto::map_stylus_button_to_pointer(button))
                    else {
                        continue;
                    };
                    let Some(should_emit) = self.tablet_tools.get_mut(&frame.tool_id).map(|t| {
                        oriel_proto::apply_tablet_emulated_button(
                            t.tip_down,
                            &mut t.buttons,
                            ptr_btn,
                            pressed,
                        )
                    }) else {
                        break;
                    };
                    if !should_emit {
                        continue;
                    }
                    if pressed {
                        self.ensure_window_active(wid);
                    }
                    if !self.any_other_tablet_tool_holds(frame.tool_id, ptr_btn) {
                        self.eis.pointer_button(ptr_btn, pressed);
                    }
                }
                if let Some((degrees, clicks)) = frame.wheel {
                    let delta = if degrees.is_finite() && degrees != 0.0 {
                        Some(degrees)
                    } else if clicks != 0 {
                        Some(f64::from(clicks.saturating_mul(15)))
                    } else {
                        None
                    };
                    if let (Some(dy), Some(wid)) = (delta, window_id) {
                        self.ensure_window_active(wid);
                        self.eis.pointer_scroll(0.0, dy);
                    }
                }
                if frame.proximity_out {
                    Self::release_kwin_tablet_tool_with_map(
                        &mut self.eis,
                        &mut self.tablet_tools,
                        frame.tool_id,
                        false,
                    );
                }
            }
            CompositorCommand::KeyEvent {
                window_id,
                keycode,
                pressed,
            } => {
                if pressed {
                    self.ensure_window_active(window_id);
                }
                self.eis.key(keycode, pressed);
            }
            CompositorCommand::KeyRepeat { .. } => {
                // KWin repeats held keys itself and the EIS keyboard has no repeat event,
                // so the client's repeats are not forwarded (a release and press pair
                // would look like the key lifting).
            }
            CompositorCommand::KeyboardEnter { window_id, .. } => {
                self.ensure_window_active(window_id);
            }
            CompositorCommand::ReleaseInput => {
                self.tablet_tools.clear();
                self.eis.release_all();
            }
            CompositorCommand::LaunchApp {
                launch_id,
                name,
                exec,
            } => {
                self.launch_app(launch_id, name, exec);
            }
            CompositorCommand::TerminateApp { launch_id, force } => {
                if launch_id >= WINDOW_LAUNCH_ID_BASE {
                    let wid = launch_id & !WINDOW_LAUNCH_ID_BASE;
                    if let Some(uuid) = self.uuid_by_id.get(&wid).cloned() {
                        self.wl.close_window(&uuid);
                    }
                } else if let Some(app) = self.launched_apps.get(&launch_id) {
                    if !matches!(app.state, LaunchState::Exited(_)) && app.pgid > 0 {
                        let sig = if force { libc::SIGKILL } else { libc::SIGTERM };
                        // SAFETY: `pgid` was created with `process_group(0)` for our child.
                        unsafe {
                            libc::kill(-app.pgid, sig);
                        }
                    }
                }
            }
            CompositorCommand::AppExited { launch_id, code } => {
                if let Some(app) = self.launched_apps.get_mut(&launch_id) {
                    app.state = LaunchState::Exited(code);
                    let _ = self.event_tx.send(CompositorEvent::AppState {
                        launch_id,
                        name: app.name.clone(),
                        state: LaunchState::Exited(code),
                    });
                }
            }
            CompositorCommand::SetClipboard { clip, fetch } => {
                if let Some(cb) = self.clipboard.as_mut() {
                    cb.set_clipboard(clip, fetch);
                }
            }
            CompositorCommand::ReadSelection {
                offer_id,
                mime,
                fd,
                found,
            } => {
                let ok = self
                    .clipboard
                    .as_ref()
                    .is_some_and(|cb| cb.read_selection(offer_id, mime, fd));
                let _ = found.send(ok);
            }
            CompositorCommand::SetPrimarySelectionText { text } => {
                if let Some(cb) = self.clipboard.as_mut() {
                    cb.set_primary_selection(text);
                }
            }
            CompositorCommand::Snapshot { sync_id, reply } => {
                let events = self.snapshot_events();
                let _ = self
                    .event_tx
                    .send(CompositorEvent::SnapshotTaken { sync_id });
                let _ = reply.send(events);
            }
            CompositorCommand::SnapshotWindow { window_id, reply } => {
                let _ = reply.send(self.window_snapshot_events(window_id));
            }
            // Remaining attach items (DnD/scale/downscale/notifications): safely no-op.
            CompositorCommand::SetDisplayScale { .. }
            | CompositorCommand::SetServerDownscale { .. }
            | CompositorCommand::PointerLeave { .. }
            | CompositorCommand::KeyboardLeave { .. }
            | CompositorCommand::DragStart { .. }
            | CompositorCommand::DragMotion { .. }
            | CompositorCommand::DragLeave
            | CompositorCommand::DragDrop
            | CompositorCommand::OutgoingDragLeave
            | CompositorCommand::OutgoingDragEnd
            | CompositorCommand::NotificationClicked { .. }
            | CompositorCommand::NotificationActionDelivered { .. } => {}
        }
    }

    fn to_screen_coords(&self, window_id: WindowId, x: f64, y: f64) -> Option<(f64, f64)> {
        let uuid = self.uuid_by_id.get(&window_id)?;
        let win = self.windows_by_uuid.get(uuid)?;
        Some((win.info.x as f64 + x, win.info.y as f64 + y))
    }

    fn ensure_window_active(&mut self, window_id: WindowId) {
        let Some(uuid) = self.uuid_by_id.get(&window_id).cloned() else {
            return;
        };
        if let Some(win) = self.windows_by_uuid.get(&uuid) {
            if !win.info.is_active() {
                self.wl.activate_window(&uuid);
            }
        }
    }

    fn snapshot_events(&self) -> Vec<CompositorEvent> {
        let mut events = Vec::new();
        for (&launch_id, app) in &self.launched_apps {
            if !matches!(app.state, LaunchState::Exited(_)) {
                events.push(CompositorEvent::AppState {
                    launch_id,
                    name: app.name.clone(),
                    state: app.state,
                });
                if let Some(window_id) = app.claimed_window {
                    events.push(CompositorEvent::AppWindow {
                        launch_id,
                        window_id,
                    });
                }
            }
        }
        let mut wins: Vec<&AttachedWindow> = self
            .windows_by_uuid
            .values()
            .filter(|w| w.announced)
            .collect();
        wins.sort_by_key(|w| w.window_id);
        for win in &wins {
            if win.has_window_entry {
                events.push(CompositorEvent::AppState {
                    launch_id: WINDOW_LAUNCH_ID_BASE | win.window_id,
                    name: kwin_window_label(win.window_id, &win.info),
                    state: LaunchState::Running,
                });
            }
        }
        for win in wins {
            self.push_window_snapshot(&mut events, win);
        }
        events
    }

    fn window_snapshot_events(&self, window_id: WindowId) -> Vec<CompositorEvent> {
        let mut events = Vec::new();
        if let Some(uuid) = self.uuid_by_id.get(&window_id) {
            if let Some(win) = self.windows_by_uuid.get(uuid) {
                if win.announced {
                    self.push_window_snapshot(&mut events, win);
                }
            }
        }
        events
    }

    fn push_window_snapshot(&self, events: &mut Vec<CompositorEvent>, win: &AttachedWindow) {
        let width = win.info.width.max(1);
        let height = win.info.height.max(1);
        events.push(CompositorEvent::WindowCreated {
            window_id: win.window_id,
            title: win.info.title.clone(),
            app_id: win.info.app_id.clone(),
            width,
            height,
        });
        events.push(CompositorEvent::SetDecorationMode {
            window_id: win.window_id,
            server_side: false,
        });
        if let Some(p_uuid) = &win.info.parent_uuid {
            if let Some(parent) = self.windows_by_uuid.get(p_uuid) {
                if parent.announced {
                    events.push(CompositorEvent::WindowParent {
                        window_id: win.window_id,
                        parent_id: Some(parent.window_id),
                        modal: false,
                    });
                }
            }
        }
        events.push(CompositorEvent::WindowConfigured {
            window_id: win.window_id,
            width,
            height,
            scale_factor: 1.0,
        });
        if (win.info.state & STATE_MAXIMIZED) != 0 {
            events.push(CompositorEvent::SetMaximized {
                window_id: win.window_id,
                maximized: true,
            });
        }
        if (win.info.state & STATE_FULLSCREEN) != 0 {
            events.push(CompositorEvent::SetFullscreen {
                window_id: win.window_id,
                fullscreen: true,
            });
        }
        if let Some(frame) = &win.last_frame {
            let rect = FrameRect {
                x: 0,
                y: 0,
                width: frame.width,
                height: frame.height,
            };
            events.push(CompositorEvent::FrameCommitted {
                window_id: win.window_id,
                width: frame.width,
                height: frame.height,
                logical_width: frame.width,
                logical_height: frame.height,
                geometry: rect,
                input_bounds: rect,
                pixels: frame.pixels.clone(),
                damage: FrameDamage::Full,
            });
        }
    }

    fn apply_attached_session_env(&self, cmd: &mut Command) {
        let sock_name = self
            .config
            .wayland_socket
            .file_name()
            .unwrap_or_else(|| self.config.wayland_socket.as_os_str());
        cmd.env("XDG_RUNTIME_DIR", &self.config.runtime_dir)
            .env("WAYLAND_DISPLAY", sock_name)
            .env("DBUS_SESSION_BUS_ADDRESS", &self.config.dbus_address)
            .env("QT_QPA_PLATFORM", "wayland")
            .env("GDK_BACKEND", "wayland");
    }

    fn spawn_initial_command(&self, argv: &[String]) {
        let Some((prog, args)) = argv.split_first() else {
            return;
        };
        let mut cmd = Command::new(prog);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        self.apply_attached_session_env(&mut cmd);
        match cmd.spawn() {
            Ok(mut child) => {
                info!(program = %prog, pid = child.id(), "launched initial command in attached KWin session");
                std::thread::spawn(move || {
                    let _ = child.wait();
                });
            }
            Err(err) => {
                warn!(program = %prog, error = %err, "failed to launch initial command in attached KWin session");
            }
        }
    }

    fn launch_app(&mut self, launch_id: u64, name: Option<String>, exec: String) {
        let display_name = name.unwrap_or_else(|| exec.clone());
        let mut cmd = Command::new("sh");
        cmd.args(["-c", &exec])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0);
        self.apply_attached_session_env(&mut cmd);
        match cmd.spawn() {
            Ok(mut child) => {
                let pid = child.id();
                let pgid = pid as i32;
                self.launched_apps.insert(
                    launch_id,
                    LaunchedApp {
                        name: display_name.clone(),
                        pid,
                        pgid,
                        state: LaunchState::Launching,
                        claimed_window: None,
                    },
                );
                let _ = self.event_tx.send(CompositorEvent::AppState {
                    launch_id,
                    name: display_name,
                    state: LaunchState::Launching,
                });
                let tx = self.cmd_tx_internal.clone();
                std::thread::spawn(move || {
                    let code = child.wait().ok().and_then(|s| s.code()).unwrap_or(-1);
                    let _ = tx.send(CompositorCommand::AppExited { launch_id, code });
                });
            }
            Err(err) => {
                warn!(%exec, error = %err, "failed to launch app in attached KWin session");
                let _ = self.event_tx.send(CompositorEvent::AppState {
                    launch_id,
                    name: display_name,
                    state: LaunchState::Exited(-1),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attach_kwin::wayland::{STATE_SKIPSWITCHER, STATE_SKIPTASKBAR};

    fn sample_window(app_id: &str, state: u32, parent_uuid: Option<&str>) -> KwinWindowInfo {
        KwinWindowInfo {
            uuid: "{test-uuid}".into(),
            title: "Test".into(),
            app_id: app_id.into(),
            pid: 1234,
            x: 10,
            y: 20,
            width: 640,
            height: 480,
            state,
            parent_uuid: parent_uuid.map(str::to_owned),
            initial_state_done: true,
        }
    }

    #[test]
    fn streamable_filter_skips_panels_and_keeps_normal_windows_and_dialogs() {
        assert!(sample_window("org.kde.kwrite", 0, None).is_streamable());
        assert!(!sample_window(
            "org.kde.plasmashell",
            STATE_SKIPTASKBAR | STATE_SKIPSWITCHER,
            None
        )
        .is_streamable());
        assert!(!sample_window("org.kde.plasmashell", STATE_SKIPTASKBAR, None).is_streamable());
        // Dialogs with a parent stay streamable even when marked skip_taskbar.
        assert!(
            sample_window("org.kde.kwrite", STATE_SKIPTASKBAR, Some("{parent}")).is_streamable()
        );

        let mut incomplete = sample_window("org.kde.kwrite", 0, None);
        incomplete.initial_state_done = false;
        assert!(!incomplete.is_streamable());
    }

    #[test]
    fn pack_to_bgra_handles_stride_and_rgba_swizzle() {
        use pipewire::spa::param::video::VideoFormat as F;
        // 2x1 RGBA with stride 12 (4 bytes padding).
        let src = [10, 20, 30, 128, 40, 50, 60, 200, 0xaa, 0xbb, 0xcc, 0xdd];
        let bgra = pipewire_capture::pack_to_bgra(&src, 2, 1, 12, F::RGBA).unwrap();
        assert_eq!(bgra, [30, 20, 10, 128, 60, 50, 40, 200]);

        let bgrx = pipewire_capture::pack_to_bgra(&src, 2, 1, 12, F::BGRx).unwrap();
        assert_eq!(bgrx, [10, 20, 30, 255, 40, 50, 60, 255]);
    }

    /// End-to-end smoke test against an already-running isolated KWin session, driven via
    /// `ORIEL_TEST_KWIN_SOCKET`, `ORIEL_TEST_KWIN_DBUS`, and `ORIEL_TEST_KWIN_PW`.
    #[tokio::test]
    #[ignore]
    async fn live_nested_kwin_attach_end_to_end() {
        let sock = PathBuf::from(std::env::var("ORIEL_TEST_KWIN_SOCKET").unwrap());
        let dbus = std::env::var("ORIEL_TEST_KWIN_DBUS").unwrap();
        let pw = PathBuf::from(std::env::var("ORIEL_TEST_KWIN_PW").unwrap());
        let rt = sock.parent().unwrap().to_path_buf();

        let (handle, mut event_rx, _exited) = start_kwin_attach(
            KwinAttachConfig {
                wayland_socket: sock.clone(),
                dbus_address: dbus.clone(),
                pipewire_socket: pw,
                runtime_dir: rt,
                initial_command: Vec::new(),
            },
            GpuMode::Auto,
        )
        .expect("start_kwin_attach failed");

        // 1. Expect WindowCreated + initial FrameCommitted for KWrite.
        let mut target_wid: Option<WindowId> = None;
        let mut init_size = (0u32, 0u32);
        let mut got_gpu_frame = false;
        let mut got_frame = false;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while tokio::time::Instant::now() < deadline && !(target_wid.is_some() && got_frame) {
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            let ev = tokio::time::timeout(rem, event_rx.recv())
                .await
                .expect("timed out waiting for KWin window/frame")
                .expect("event channel closed");
            match ev {
                CompositorEvent::WindowCreated {
                    window_id,
                    title,
                    app_id,
                    width,
                    height,
                } => {
                    eprintln!("WindowCreated id={window_id} app={app_id:?} title={title:?} {width}x{height}");
                    target_wid = Some(window_id);
                    init_size = (width, height);
                }
                CompositorEvent::FrameCommitted {
                    window_id,
                    width,
                    height,
                    pixels,
                    ..
                } if Some(window_id) == target_wid => {
                    let is_gpu = matches!(pixels, FramePixels::Gpu(_));
                    eprintln!("FrameCommitted id={window_id} {width}x{height} gpu={is_gpu}");
                    got_frame = true;
                    got_gpu_frame |= is_gpu;
                    init_size = (width, height);
                }
                _ => {}
            }
        }
        let wid = target_wid.expect("no window discovered");
        assert!(got_frame, "no frame received");
        eprintln!("Initial stream OK (zero_copy_gpu={got_gpu_frame})");

        // 2. Snapshot returns the window + cached frame.
        let (snap_tx, snap_rx) = oneshot::channel();
        handle
            .cmd_tx
            .send(CompositorCommand::Snapshot {
                sync_id: 42,
                reply: snap_tx,
            })
            .unwrap();
        let snap = tokio::time::timeout(Duration::from_secs(3), snap_rx)
            .await
            .unwrap()
            .unwrap();
        assert!(snap.iter().any(
            |e| matches!(e, CompositorEvent::WindowCreated { window_id, .. } if *window_id == wid)
        ));
        assert!(snap.iter().any(
            |e| matches!(e, CompositorEvent::FrameCommitted { window_id, .. } if *window_id == wid)
        ));
        eprintln!("Snapshot OK ({} events)", snap.len());

        // 3. Resize via ConfigureWindow (always picking a different size than initial) and verify.
        let (new_w, new_h) = if init_size == (740, 340) {
            (700, 320)
        } else {
            (740, 340)
        };
        handle
            .cmd_tx
            .send(CompositorCommand::ConfigureWindow {
                window_id: wid,
                width: new_w,
                height: new_h,
                scale_factor: 1.0,
                maximized: false,
                fullscreen: false,
                activated: true,
                tiled: false,
                resizing: false,
            })
            .unwrap();
        let mut resized = false;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(6);
        while tokio::time::Instant::now() < deadline && !resized {
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            if let Ok(Some(CompositorEvent::FrameCommitted {
                window_id,
                width,
                height,
                ..
            })) = tokio::time::timeout(rem, event_rx.recv()).await
            {
                if window_id == wid && width == new_w && height == new_h {
                    eprintln!("Resized FrameCommitted {width}x{height} OK");
                    resized = true;
                }
            }
        }
        assert!(resized, "did not receive resized {new_w}x{new_h} frame");

        // 4. Bidirectional clipboard + lazy MIME fetch + primary selection over ext_data_control_v1.
        {
            use crate::compositor::SelectionFetcher;
            use oriel_proto::selection::ReceivedClipboard;
            use std::io::{Read, Write};
            use std::sync::Arc;

            let (peer_tx, mut peer_rx) = mpsc::unbounded_channel();
            let mut peer = KwinClipboardBridge::connect(&sock, dbus.clone(), peer_tx)
                .expect("peer KwinClipboardBridge::connect failed");

            // 4a. Oriel client -> KWin: inline text + lazy custom MIME.
            let fetcher = SelectionFetcher(Arc::new(|_oid, mime, fd| {
                std::thread::spawn(move || {
                    let mut f = std::fs::File::from(fd);
                    let _ = write!(f, "lazy:{mime}");
                });
            }));
            handle
                .cmd_tx
                .send(CompositorCommand::SetClipboard {
                    clip: ReceivedClipboard {
                        offer_id: 777,
                        mimes: vec!["application/x-oriel-test".into()],
                        text: Some("hello from remote".into()),
                        files: None,
                    },
                    fetch: fetcher,
                })
                .unwrap();

            let mut peer_offer = None;
            let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
            while tokio::time::Instant::now() < deadline && peer_offer.is_none() {
                peer.dispatch_nonblocking().unwrap();
                while let Ok(ev) = peer_rx.try_recv() {
                    if let CompositorEvent::ClipboardOffer {
                        offer_id,
                        text,
                        mimes,
                        ..
                    } = ev
                    {
                        if text.as_deref() == Some("hello from remote") {
                            peer_offer = Some((offer_id, mimes));
                            break;
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let (peer_offer_id, peer_mimes) =
                peer_offer.expect("KWin peer did not receive SetClipboard");
            assert!(peer_mimes.contains(&"application/x-oriel-test".to_string()));
            let (mut r_pipe, w_pipe) = std::io::pipe().unwrap();
            assert!(peer.read_selection(
                peer_offer_id,
                "application/x-oriel-test".into(),
                w_pipe.into()
            ));
            let mut lazy_buf = String::new();
            let read_handle = std::thread::spawn(move || {
                let _ = r_pipe.read_to_string(&mut lazy_buf);
                lazy_buf
            });
            // Pump peer Wayland briefly while the server answers `Send`.
            for _ in 0..20 {
                peer.dispatch_nonblocking().unwrap();
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(read_handle.join().unwrap(), "lazy:application/x-oriel-test");
            eprintln!("Clipboard client -> KWin (inline + lazy MIME) OK");

            // 4b. KWin -> Oriel client: clipboard + primary selection.
            let peer_fetcher = SelectionFetcher(Arc::new(|_oid, mime, fd| {
                std::thread::spawn(move || {
                    let mut f = std::fs::File::from(fd);
                    let _ = write!(f, "host:{mime}");
                });
            }));
            peer.set_clipboard(
                ReceivedClipboard {
                    offer_id: 888,
                    mimes: vec!["image/png".into()],
                    text: Some("hello from kwin".into()),
                    files: None,
                },
                peer_fetcher,
            );
            peer.set_primary_selection("primary from kwin".into());

            let mut got_kwin_clip = None;
            let mut got_kwin_primary = false;
            let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
            while tokio::time::Instant::now() < deadline
                && !(got_kwin_clip.is_some() && got_kwin_primary)
            {
                peer.dispatch_nonblocking().unwrap();
                while let Ok(ev) = event_rx.try_recv() {
                    match ev {
                        CompositorEvent::ClipboardOffer {
                            offer_id,
                            text,
                            mimes,
                            ..
                        } if text.as_deref() == Some("hello from kwin") => {
                            assert!(mimes.contains(&"image/png".to_string()));
                            got_kwin_clip = Some(offer_id);
                        }
                        CompositorEvent::PrimarySelectionText { text }
                            if text == "primary from kwin" =>
                        {
                            got_kwin_primary = true;
                        }
                        _ => {}
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let kwin_offer_id = got_kwin_clip.expect("attach backend missed KWin ClipboardOffer");
            assert!(
                got_kwin_primary,
                "attach backend missed KWin PrimarySelectionText"
            );

            // Verify lazy ReadSelection back from KWin peer.
            let (mut r_pipe, w_pipe) = std::io::pipe().unwrap();
            let (found_tx, found_rx) = oneshot::channel();
            handle
                .cmd_tx
                .send(CompositorCommand::ReadSelection {
                    offer_id: kwin_offer_id,
                    mime: "image/png".into(),
                    fd: w_pipe.into(),
                    found: found_tx,
                })
                .unwrap();
            assert!(found_rx.await.unwrap());
            let read_handle = std::thread::spawn(move || {
                let mut s = String::new();
                let _ = r_pipe.read_to_string(&mut s);
                s
            });
            for _ in 0..20 {
                peer.dispatch_nonblocking().unwrap();
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(read_handle.join().unwrap(), "host:image/png");
            eprintln!("Clipboard KWin -> client (inline + lazy MIME + primary) OK");
        }

        // 5. CloseWindow closes KWrite and emits WindowClosed.
        handle
            .cmd_tx
            .send(CompositorCommand::CloseWindow { window_id: wid })
            .unwrap();
        let mut closed = false;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while tokio::time::Instant::now() < deadline && !closed {
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            if let Ok(Some(CompositorEvent::WindowClosed { window_id })) =
                tokio::time::timeout(rem, event_rx.recv()).await
            {
                if window_id == wid {
                    eprintln!("WindowClosed id={window_id} OK");
                    closed = true;
                }
            }
        }
        assert!(closed, "did not receive WindowClosed after CloseWindow");
    }
}
