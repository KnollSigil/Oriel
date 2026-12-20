//! Headless Smithay Wayland compositor for Oriel.
//!
//! Runs on a dedicated `calloop` thread, accepts Wayland client connections on an
//! isolated `WAYLAND_DISPLAY` socket, tracks `xdg_toplevel` and `xdg_popup`
//! windows, extracts committed SHM and GPU (dmabuf) frames, and forwards input/configure events.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::OsString;
use std::os::unix::io::{AsRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use calloop::channel::{self, Channel, Sender as CalloopSender};
use calloop::generic::Generic;
use calloop::{EventLoop, Interest, LoopHandle, Mode, PostAction};
use oriel_proto::{
    FrameRect, LaunchState, TabletToolFrame, TabletToolType, WindowId, MAX_CURSOR_DIM,
    MAX_TABLETS, MAX_TABLET_TOOLS, SUPPORTED_TEXT_MIMES, TABLET_CAP_DISTANCE, TABLET_CAP_PRESSURE,
    TABLET_CAP_ROTATION, TABLET_CAP_SLIDER, TABLET_CAP_TILT, TABLET_CAP_WHEEL,
    WINDOW_LAUNCH_ID_BASE,
};
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::allocator::Buffer as _;
use smithay::backend::input::{
    Axis, AxisSource, ButtonState, InputTime, KeyState, TabletToolCapabilities,
    TabletToolDescriptor, TabletToolType as SmithayTabletToolType,
};
use smithay::desktop::utils::send_frames_surface_tree;
use smithay::desktop::{PopupKind, PopupManager, Space, Window};
use smithay::input::keyboard::{
    FilterResult, KeyboardHandle, KeyboardTarget, Keycode, KeysymHandle, ModifiersState, XkbConfig,
};
use oriel_proto::selection::{ReceivedClipboard, Serve};
use smithay::input::pointer::{
    AxisFrame, ButtonEvent, CursorImageStatus, CursorImageSurfaceData, GrabStartData as PointerGrabStartData,
    MotionEvent,
};
use smithay::input::{Seat, SeatHandler, SeatState};
use smithay::output::{Mode as OutputMode, Output, PhysicalProperties, Scale as OutputScale, Subpixel};
use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as DecorationMode;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration::{
    Mode as KdeDecorationMode, OrgKdeKwinServerDecoration,
};
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration_manager::Mode as KdeDefaultDecorationMode;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::reexports::wayland_server::protocol::wl_output;
use smithay::reexports::wayland_server::protocol::wl_seat;
use smithay::reexports::wayland_server::protocol::wl_shm;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::{
    backend::ObjectId, Client, Display, DisplayHandle, Resource, WEnum,
};
use smithay::utils::{IsAlive, Logical, Point, Rectangle, Serial, Transform, SERIAL_COUNTER};
use smithay::wayland::buffer::BufferHandler;
use smithay::wayland::compositor::{
    add_blocker, add_pre_commit_hook, get_parent, send_surface_state, Blocker, BlockerState,
    Cacheable, with_states, with_surface_tree_downward,
    CompositorClientState, CompositorHandler, CompositorState, RectangleKind, RegionAttributes,
    SubsurfaceCachedState, SurfaceAttributes,
    TraversalAction,
};
use smithay::wayland::cursor_shape::CursorShapeManagerState;
use smithay::wayland::drm_syncobj::{
    DrmSyncPoint, DrmSyncobjCachedState, DrmSyncobjHandler, DrmSyncobjState,
};
use smithay::wayland::dmabuf::{
    get_dmabuf, DmabufFeedbackBuilder, DmabufGlobal, DmabufHandler, DmabufState, ImportNotifier,
};
use smithay::wayland::fractional_scale::{
    self, FractionalScaleHandler, FractionalScaleManagerState,
};
use smithay::wayland::output::{OutputHandler, OutputManagerState};
use smithay::wayland::viewporter::{ViewportCachedState, ViewporterState};
use smithay::wayland::xdg_activation::{
    XdgActivationHandler, XdgActivationState, XdgActivationToken, XdgActivationTokenData,
};
use smithay::wayland::seat::WaylandFocus;
use smithay::wayland::selection::data_device::{
    request_data_device_client_selection, set_data_device_focus, set_data_device_selection,
    DataDeviceHandler, DataDeviceState, WaylandDndGrabHandler,
};
use smithay::input::dnd::{
    DnDGrab, DndAction, DndFocus, DndGrabHandler, DndTarget, GrabType, OfferData, Source,
    SourceMetadata,
};
use smithay::input::pointer::{
    GestureHoldBeginEvent, GestureHoldEndEvent, GesturePinchBeginEvent, GesturePinchEndEvent,
    GesturePinchUpdateEvent, GestureSwipeBeginEvent, GestureSwipeEndEvent,
    GestureSwipeUpdateEvent, Focus, PointerTarget, RelativeMotionEvent,
};
use smithay::wayland::selection::data_device::WlOfferData;
use smithay::xwayland::xwm::XwmOfferData;
use smithay::wayland::selection::primary_selection::{
    request_primary_client_selection, set_primary_focus, set_primary_selection,
    PrimarySelectionHandler, PrimarySelectionState,
};
use smithay::wayland::selection::{SelectionHandler, SelectionSource, SelectionTarget};
use smithay::wayland::shell::kde::decoration::{KdeDecorationHandler, KdeDecorationState};
use smithay::wayland::shell::xdg::decoration::{XdgDecorationHandler, XdgDecorationState};
use smithay::wayland::shell::xdg::{
    PopupSurface, PositionerState, SurfaceCachedState, ToplevelSurface, XdgPopupSurfaceData,
    XdgShellHandler, XdgShellState, XdgToplevelSurfaceData,
};
use smithay::wayland::shm::{with_buffer_contents, ShmHandler, ShmState};
use smithay::wayland::socket::ListeningSocketSource;
use smithay::input::tablet::tool::{
    AxisFrame as TabletAxisFrame, ButtonEvent as TabletButtonEvent, DownEvent as TabletDownEvent,
    MotionEvent as TabletMotionEvent, ProximityInEvent, ProximityOutEvent, TabletToolHandle,
    TabletToolTarget, UpEvent as TabletUpEvent,
};
use smithay::input::tablet::{Tablet, TabletDescriptor, TabletSeatHandler, TabletSeatTrait};
use smithay::wayland::tablet_manager::TabletManagerState;
use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
use smithay::wayland::shell::xdg::dialog::{ToplevelDialogHint, XdgDialogHandler, XdgDialogState};
use smithay::wayland::xwayland_shell::{XWaylandShellHandler, XWaylandShellState};
use smithay::xwayland::xwm::{
    Reorder, ResizeEdge as X11ResizeEdge, WmWindowProperty, WmWindowType, X11Window, XwmId,
};
use smithay::xwayland::{X11Surface, X11Wm, XWayland, XWaylandClientData, XWaylandEvent, XwmHandler};
use smithay::{
    delegate_dispatch2,
};
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};

use crate::damage::{surface_damage_to_frame, DamageRect, FrameDamage, SurfaceView};
use crate::downscale::{scaled_size, BoxDownscaler};
use crate::gpu::{
    BgraFrame, CompositeLayer, FramePixels, GpuImporter, GpuMode, ImportedFrame, PendingReadback,
    Readback,
};
use calloop::timer::{TimeoutAction, Timer};
use smithay::backend::egl::fence::EGLFence;
use smithay::backend::renderer::sync::Fence as _;

/// Events emitted by the headless compositor to the QUIC server loop.
#[derive(Debug, Clone)]
pub enum CompositorEvent {
    WindowCreated {
        window_id: WindowId,
        title: String,
        app_id: String,
        width: u32,
        height: u32,
    },
    /// See [`ControlMessage::WindowParent`].
    WindowParent {
        window_id: WindowId,
        parent_id: Option<WindowId>,
        modal: bool,
    },
    PopupCreated {
        window_id: WindowId,
        parent_id: WindowId,
        x: i32,
        y: i32,
        width: u32,
        height: u32,
    },
    PopupRepositioned {
        window_id: WindowId,
        x: i32,
        y: i32,
        width: u32,
        height: u32,
    },
    PopupFrame {
        window_id: WindowId,
        width: u32,
        height: u32,
        logical_width: u32,
        logical_height: u32,
        geometry: FrameRect,
        input_bounds: FrameRect,
        bgra: Vec<u8>,
    },
    StartMove {
        window_id: WindowId,
    },
    StartResize {
        window_id: WindowId,
        edge: u32,
    },
    SetMaximized {
        window_id: WindowId,
        maximized: bool,
    },
    SetMinimized {
        window_id: WindowId,
    },
    SetFullscreen {
        window_id: WindowId,
        fullscreen: bool,
    },
    ShowWindowMenu {
        window_id: WindowId,
        x: i32,
        y: i32,
    },
    SetDecorationMode {
        window_id: WindowId,
        server_side: bool,
    },
    WindowConfigured {
        window_id: WindowId,
        width: u32,
        height: u32,
        scale_factor: f64,
    },
    WindowClosed {
        window_id: WindowId,
    },
    FrameCommitted {
        window_id: WindowId,
        width: u32,
        height: u32,
        logical_width: u32,
        logical_height: u32,
        geometry: FrameRect,
        input_bounds: FrameRect,
        pixels: FramePixels,
        /// What changed since the window's previous `FrameCommitted`.
        damage: FrameDamage,
    },
    CursorUpdate {
        window_id: WindowId,
        visible: bool,
        shape_name: String,
    },
    CursorBitmap {
        window_id: WindowId,
        width: u32,
        height: u32,
        logical_width: u32,
        logical_height: u32,
        hotspot_x: i32,
        hotspot_y: i32,
        bgra: Vec<u8>,
    },
    TabletToolCursorUpdate {
        tool_id: u32,
        visible: bool,
        shape_name: String,
    },
    TabletToolCursorBitmap {
        tool_id: u32,
        width: u32,
        height: u32,
        logical_width: u32,
        logical_height: u32,
        hotspot_x: i32,
        hotspot_y: i32,
        bgra: Vec<u8>,
    },
    /// A session app's clipboard selection changed (see `oriel_proto::selection`): the
    /// types it offers, its text when small, and its files (local paths from its
    /// `text/uri-list`).
    ClipboardOffer {
        offer_id: u64,
        mimes: Vec<String>,
        text: Option<String>,
        paths: Option<Vec<PathBuf>>,
    },
    /// An app in remote window `window_id` started a drag that can leave the session (see
    /// `oriel_proto::selection::has_interchange_mime`); the client continues it on its
    /// desktop. `paths` are the files from its `text/uri-list`.
    DragOffer {
        window_id: WindowId,
        offer_id: u64,
        mimes: Vec<String>,
        paths: Option<Vec<PathBuf>>,
    },
    /// The client's drag with offer `offer_id` is over: the app it was dropped on is done
    /// with it, or it ended without a drop.
    DragFinished {
        offer_id: u64,
    },
    PrimarySelectionText {
        text: String,
    },
    AppState {
        launch_id: u64,
        name: String,
        state: LaunchState,
    },
    /// See [`ControlMessage::AppWindow`](oriel_proto::ControlMessage::AppWindow).
    AppWindow {
        launch_id: u64,
        window_id: WindowId,
    },
    /// See [`ControlMessage::ActivateWindow`](oriel_proto::ControlMessage::ActivateWindow).
    ActivateWindow {
        window_id: WindowId,
        activation_token: String,
    },
    /// Emitted at the exact point a [`CompositorCommand::Snapshot`] with this id was taken.
    /// Every event before it is already reflected in the snapshot.
    SnapshotTaken {
        sync_id: u64,
    },
}

/// Fetches type `mime` of the client's selection `offer_id` into the pipe `fd`.
#[derive(Clone)]
pub struct SelectionFetcher(pub Arc<dyn Fn(u64, String, OwnedFd) + Send + Sync>);

impl std::fmt::Debug for SelectionFetcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SelectionFetcher")
    }
}

/// Commands sent from the QUIC server loop to the headless compositor.
#[derive(Debug)]
pub enum CompositorCommand {
    /// The isolated session (D-Bus, settings portal, xdg-desktop-portal) is up, so the
    /// initial command can launch without racing the portals it reads settings from.
    SessionReady,
    ConfigureWindow {
        window_id: WindowId,
        width: u32,
        height: u32,
        scale_factor: f64,
        maximized: bool,
        fullscreen: bool,
        activated: bool,
        tiled: bool,
        resizing: bool,
    },
    SetDisplayScale {
        scale_factor: f64,
    },
    /// Whether frames an app renders above its window's display scale (an integer-scale app on
    /// a fractional-scale display) are box-downscaled to that scale before streaming.
    SetServerDownscale {
        enabled: bool,
    },
    CloseWindow {
        window_id: WindowId,
    },
    PointerMotion {
        window_id: WindowId,
        x: f64,
        y: f64,
    },
    PointerLeave {
        window_id: WindowId,
    },
    TabletAdded {
        tablet_id: u32,
        name: String,
        usb_id: Option<(u32, u32)>,
        path: Option<String>,
    },
    TabletRemoved {
        tablet_id: u32,
    },
    TabletToolAdded {
        tool_id: u32,
        tool_type: TabletToolType,
        hardware_serial: u64,
        hardware_id_wacom: u64,
        capabilities: u32,
    },
    TabletToolRemoved {
        tool_id: u32,
    },
    TabletToolFrame(TabletToolFrame),
    PointerButton {
        window_id: WindowId,
        button: u32,
        pressed: bool,
    },
    PointerAxis {
        window_id: WindowId,
        dx: f64,
        dy: f64,
    },
    KeyEvent {
        window_id: WindowId,
        keycode: u32,
        pressed: bool,
    },
    /// The client auto-repeated held key `keycode` (see `ControlMessage::KeyRepeat`).
    KeyRepeat {
        window_id: WindowId,
        keycode: u32,
    },
    KeyboardEnter {
        window_id: WindowId,
        pressed_keys: Vec<u32>,
    },
    KeyboardLeave {
        window_id: WindowId,
    },
    /// The client's clipboard changed; types not held locally are fetched with `fetch`.
    SetClipboard {
        clip: ReceivedClipboard,
        fetch: SelectionFetcher,
    },
    /// The client pastes type `mime` of the session selection `offer_id`: have its owner
    /// write it to `fd` (dropped unanswered when the offer is no longer current).
    ReadSelection {
        offer_id: u64,
        mime: String,
        fd: OwnedFd,
        /// Whether the offer is still current (otherwise `fd` is dropped unanswered).
        found: tokio::sync::oneshot::Sender<bool>,
    },
    /// A client drag entered remote window `window_id` at surface-local `x`/`y`; types not
    /// held locally are fetched with `fetch`.
    DragStart {
        window_id: WindowId,
        x: f64,
        y: f64,
        clip: ReceivedClipboard,
        fetch: SelectionFetcher,
    },
    DragMotion {
        window_id: WindowId,
        x: f64,
        y: f64,
    },
    DragLeave,
    DragDrop,
    /// The client's continuation of a session app's drag left the remote windows.
    OutgoingDragLeave,
    /// The client's continuation of a session app's drag ended outside the remote windows.
    OutgoingDragEnd,
    SetPrimarySelectionText {
        text: String,
    },
    LaunchApp {
        launch_id: u64,
        name: Option<String>,
        exec: String,
    },
    TerminateApp {
        launch_id: u64,
        force: bool,
    },
    AppExited {
        launch_id: u64,
        code: i32,
    },
    /// Reply with the events that describe the current session state (see
    /// `snapshot_events`) and emit [`CompositorEvent::SnapshotTaken`] on the event stream.
    Snapshot {
        sync_id: u64,
        reply: tokio::sync::oneshot::Sender<Vec<CompositorEvent>>,
    },
    /// Reply with the events needed to re-create and paint a single announced window
    /// (and any of its open popups) when a client reattaches it.
    SnapshotWindow {
        window_id: WindowId,
        reply: tokio::sync::oneshot::Sender<Vec<CompositorEvent>>,
    },
    /// Release every held pointer button and key and clear keyboard focus, e.g. when the
    /// client that was driving input goes away mid-press.
    ReleaseInput,
    /// The user clicked notification action `action_key` posted by process `pid`, and the
    /// client's desktop issued `local_token` for raising its window. Replies with the
    /// session token to hand the app (see [`PendingClick`]).
    NotificationClicked {
        pid: Option<u32>,
        default_action: bool,
        local_token: String,
        reply: tokio::sync::oneshot::Sender<String>,
    },
    /// The app received the click with `session_token`: start waiting for it to activate a
    /// window (see [`CLICK_FALLBACK_DELAY`]).
    NotificationActionDelivered {
        session_token: String,
    },
}

/// How long after a notification click its app may activate a window.
const CLICK_ACTIVATION_WINDOW: Duration = Duration::from_secs(10);
/// How long after a click on a notification itself reached its app we wait for the app to
/// activate a window before raising one of its windows ourselves.
const CLICK_FALLBACK_DELAY: Duration = Duration::from_secs(1);

/// A notification click whose app may raise a window with the client's token.
///
/// The app is handed `session_token` with the click (the spec's `ActivationToken`), and may
/// activate a surface with it, or with a token of its own (Electron's `win.focus()` asks for
/// a new one) while the click is pending. Either way, the client raises that window with
/// `local_token`, which its desktop issued for the click, so the desktop's focus-stealing
/// prevention still applies. If the app activates nothing after a click on the
/// notification itself, the most recently focused window of the posting process is raised
/// (as GNOME Shell does for local apps). The click stays pending after that, so a slow app
/// can still raise the window it wants.
struct PendingClick {
    session_token: XdgActivationToken,
    local_token: String,
    pid: Option<i32>,
    default_action: bool,
    /// A window was already raised for it without the app asking.
    fallback_done: bool,
    at: Instant,
}

/// Handle to interact with the running compositor thread.
#[derive(Clone)]
pub struct CompositorHandle {
    pub socket_name: OsString,
    pub cmd_tx: CalloopSender<CompositorCommand>,
}

#[derive(Default)]
struct ClientState {
    compositor_state: CompositorClientState,
}

impl smithay::reexports::wayland_server::backend::ClientData for ClientState {
    fn initialized(&self, _client_id: smithay::reexports::wayland_server::backend::ClientId) {}
    fn disconnected(
        &self,
        _client_id: smithay::reexports::wayland_server::backend::ClientId,
        _reason: smithay::reexports::wayland_server::backend::DisconnectReason,
    ) {
    }
}

/// Everything a composite of a surface tree depends on, cheap to compute without touching pixels.
/// Clients such as Firefox commit at vsync rate without attaching new buffers (to drive frame
/// callbacks), so comparing this first avoids GPU readbacks and full-window blends per commit.
#[derive(Clone, PartialEq)]
struct CompositeSignature {
    /// Per surface with a buffer, in paint order.
    surfaces: Vec<SurfaceSignature>,
    scale_bits: (u64, u64),
    geometry: FrameRect,
    input_bounds: FrameRect,
}

impl CompositeSignature {
    /// Whether both composites place the same surfaces at the same sizes and positions, so only
    /// the damage of the surfaces themselves differs between them.
    fn same_layout(&self, other: &Self) -> bool {
        self.scale_bits == other.scale_bits
            && self.surfaces.len() == other.surfaces.len()
            && self
                .surfaces
                .iter()
                .zip(&other.surfaces)
                .all(|(a, b)| a.same_placement(b))
    }

    /// Whether the window-level metadata sent along with a frame is unchanged.
    fn same_metadata(&self, other: &Self) -> bool {
        self.geometry == other.geometry && self.input_bounds == other.input_bounds
    }
}

#[derive(Clone, PartialEq)]
struct SurfaceSignature {
    id: ObjectId,
    /// Buffer generation.
    gen: u64,
    buffer_size: (u32, u32),
    logical_size: (u32, u32),
    /// Position in the tree (logical).
    pos: (i32, i32),
}

impl SurfaceSignature {
    fn same_placement(&self, other: &Self) -> bool {
        self.id == other.id
            && self.buffer_size == other.buffer_size
            && self.logical_size == other.logical_size
            && self.pos == other.pos
    }
}

/// Damage a surface's clients reported since its frame was last composited.
#[derive(Default)]
struct SurfaceDamageState {
    pending: FrameDamage,
    /// How the stored frame was derived from its buffer; damage is relative to a frame with
    /// the same view.
    view: Option<SurfaceView>,
}

#[derive(Clone)]
struct CachedFrame {
    width: u32,
    height: u32,
    logical_width: u32,
    logical_height: u32,
    /// Window rectangle inside the frame (logical); the rest is the app's drop shadow.
    geometry: FrameRect,
    /// Bounding box of the app's input region inside the frame (logical).
    input_bounds: FrameRect,
    pixels: FramePixels,
}

impl PartialEq for CachedFrame {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.logical_width == other.logical_width
            && self.logical_height == other.logical_height
            && self.geometry == other.geometry
            && self.input_bounds == other.input_bounds
            && self.pixels == other.pixels
    }
}
impl Eq for CachedFrame {}

struct TrackedWindow {
    window_id: WindowId,
    window: Window,
    last_title: String,
    last_app_id: String,
    last_width: u32,
    last_height: u32,
    scale_factor: f64,
    server_side_decoration: bool,
    announced: bool,
    has_window_entry: bool,
    /// The dialog relationship last sent to clients; see [`DialogOf`].
    dialog_of: DialogOf,
    latest_bgra: Option<CachedFrame>,
    last_sub_info: Vec<(bool, u32, u32, i32, i32)>,
    /// Inputs of the last composite; an equal signature means the composite would be identical.
    last_composite_sig: Option<CompositeSignature>,
    /// The size frames were last downscaled to, if they were (for logging changes).
    downscaled_to: Option<(u32, u32)>,
}

struct TrackedPopup {
    window_id: WindowId,
    parent_id: WindowId,
    surface: PopupSurface,
    geo: Rectangle<i32, Logical>,
    announced: bool,
    latest_bgra: Option<CachedFrame>,
    last_composite_sig: Option<CompositeSignature>,
}

struct TrackedX11Window {
    window_id: WindowId,
    surface: X11Surface,
    geo: Rectangle<i32, Logical>,
    last_title: String,
    last_app_id: String,
    last_width: u32,
    last_height: u32,
    server_side_decoration: bool,
    announced: bool,
    has_window_entry: bool,
    /// The dialog relationship last sent to clients; see [`DialogOf`].
    dialog_of: DialogOf,
    /// Whether the window asked to be modal before it was mapped; see
    /// [`crate::x11_selection::X11Display::is_modal`].
    modal_at_map: bool,
    latest_bgra: Option<CachedFrame>,
}

/// A toplevel's dialog relationship: the window it is a dialog of, and whether it is modal.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct DialogOf {
    parent_id: Option<WindowId>,
    modal: bool,
}

struct TrackedX11Popup {
    window_id: WindowId,
    parent_id: WindowId,
    surface: X11Surface,
    geo: Rectangle<i32, Logical>,
    rel_pos: (i32, i32),
    announced: bool,
    latest_bgra: Option<CachedFrame>,
}

/// Keyboard focus target supporting both native Wayland surfaces and XWayland `X11Surface`s.
/// Using `X11Surface` as a `KeyboardTarget` ensures Smithay sends `XSetInputFocus` and
/// `WM_TAKE_FOCUS` to X11 clients (required for X11 menus/popups in Chromium, GTK, etc.).
#[derive(Debug, Clone, PartialEq)]
// Short-lived values; boxing `X11Surface` would allocate on every focus change.
#[allow(clippy::large_enum_variant)]
enum KeyboardFocusTarget {
    Wayland(WlSurface),
    X11(X11Surface),
}

impl IsAlive for KeyboardFocusTarget {
    fn alive(&self) -> bool {
        match self {
            Self::Wayland(s) => s.alive(),
            Self::X11(s) => s.alive(),
        }
    }
}

impl WaylandFocus for KeyboardFocusTarget {
    fn wl_surface(&self) -> Option<std::borrow::Cow<'_, WlSurface>> {
        match self {
            Self::Wayland(s) => Some(std::borrow::Cow::Borrowed(s)),
            Self::X11(s) => s.wl_surface().map(std::borrow::Cow::Owned),
        }
    }
}

impl KeyboardTarget<AppState> for KeyboardFocusTarget {
    fn enter(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        keys: Vec<KeysymHandle<'_>>,
        serial: Serial,
    ) {
        match self {
            Self::Wayland(s) => KeyboardTarget::enter(s, seat, data, keys, serial),
            Self::X11(s) => KeyboardTarget::enter(s, seat, data, keys, serial),
        }
    }

    fn leave(&self, seat: &Seat<AppState>, data: &mut AppState, serial: Serial) {
        match self {
            Self::Wayland(s) => KeyboardTarget::leave(s, seat, data, serial),
            Self::X11(s) => KeyboardTarget::leave(s, seat, data, serial),
        }
    }

    fn key(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        key: KeysymHandle<'_>,
        state: KeyState,
        serial: Serial,
        time: InputTime,
    ) {
        match self {
            Self::Wayland(s) => KeyboardTarget::key(s, seat, data, key, state, serial, time),
            Self::X11(s) => KeyboardTarget::key(s, seat, data, key, state, serial, time),
        }
    }

    fn modifiers(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        modifiers: ModifiersState,
        serial: Serial,
    ) {
        match self {
            Self::Wayland(s) => KeyboardTarget::modifiers(s, seat, data, modifiers, serial),
            Self::X11(s) => KeyboardTarget::modifiers(s, seat, data, modifiers, serial),
        }
    }
}

/// Pointer focus target: a native Wayland surface or an XWayland window. Drags reach X11
/// windows only through `X11Surface`, whose drag target smithay's window manager turns into
/// XDND.
#[derive(Debug, Clone, PartialEq)]
// Short-lived values; boxing `X11Surface` would allocate on every pointer move.
#[allow(clippy::large_enum_variant)]
pub(crate) enum PointerFocusTarget {
    Wayland(WlSurface),
    X11(X11Surface),
}

impl PointerFocusTarget {
    fn inner(&self) -> &dyn PointerTarget<AppState> {
        match self {
            Self::Wayland(s) => s,
            Self::X11(s) => s,
        }
    }
}

impl IsAlive for PointerFocusTarget {
    fn alive(&self) -> bool {
        match self {
            Self::Wayland(s) => s.alive(),
            Self::X11(s) => s.alive(),
        }
    }
}

impl WaylandFocus for PointerFocusTarget {
    fn wl_surface(&self) -> Option<std::borrow::Cow<'_, WlSurface>> {
        match self {
            Self::Wayland(s) => Some(std::borrow::Cow::Borrowed(s)),
            Self::X11(s) => s.wl_surface().map(std::borrow::Cow::Owned),
        }
    }
}

impl PointerTarget<AppState> for PointerFocusTarget {
    fn enter(&self, seat: &Seat<AppState>, data: &mut AppState, event: &MotionEvent) {
        self.inner().enter(seat, data, event)
    }
    fn motion(&self, seat: &Seat<AppState>, data: &mut AppState, event: &MotionEvent) {
        self.inner().motion(seat, data, event)
    }
    fn relative_motion(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &RelativeMotionEvent,
    ) {
        self.inner().relative_motion(seat, data, event)
    }
    fn button(&self, seat: &Seat<AppState>, data: &mut AppState, event: &ButtonEvent) {
        self.inner().button(seat, data, event)
    }
    fn axis(&self, seat: &Seat<AppState>, data: &mut AppState, frame: AxisFrame) {
        self.inner().axis(seat, data, frame)
    }
    fn frame(&self, seat: &Seat<AppState>, data: &mut AppState) {
        self.inner().frame(seat, data)
    }
    fn gesture_swipe_begin(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GestureSwipeBeginEvent,
    ) {
        self.inner().gesture_swipe_begin(seat, data, event)
    }
    fn gesture_swipe_update(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GestureSwipeUpdateEvent,
    ) {
        self.inner().gesture_swipe_update(seat, data, event)
    }
    fn gesture_swipe_end(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GestureSwipeEndEvent,
    ) {
        self.inner().gesture_swipe_end(seat, data, event)
    }
    fn gesture_pinch_begin(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GesturePinchBeginEvent,
    ) {
        self.inner().gesture_pinch_begin(seat, data, event)
    }
    fn gesture_pinch_update(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GesturePinchUpdateEvent,
    ) {
        self.inner().gesture_pinch_update(seat, data, event)
    }
    fn gesture_pinch_end(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GesturePinchEndEvent,
    ) {
        self.inner().gesture_pinch_end(seat, data, event)
    }
    fn gesture_hold_begin(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GestureHoldBeginEvent,
    ) {
        self.inner().gesture_hold_begin(seat, data, event)
    }
    fn gesture_hold_end(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GestureHoldEndEvent,
    ) {
        self.inner().gesture_hold_end(seat, data, event)
    }
    fn leave(&self, seat: &Seat<AppState>, data: &mut AppState, serial: Serial, time: InputTime) {
        self.inner().leave(seat, data, serial, time)
    }
}

impl TabletToolTarget<AppState> for PointerFocusTarget {
    fn proximity_in(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
        tablet: &Tablet,
        serial: Serial,
    ) {
        match self {
            Self::Wayland(s) => {
                TabletToolTarget::proximity_in(s, seat, data, tool_descriptor, tablet, serial)
            }
            Self::X11(s) => {
                TabletToolTarget::proximity_in(s, seat, data, tool_descriptor, tablet, serial)
            }
        }
    }

    fn proximity_out(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
    ) {
        match self {
            Self::Wayland(s) => TabletToolTarget::proximity_out(s, seat, data, tool_descriptor),
            Self::X11(s) => TabletToolTarget::proximity_out(s, seat, data, tool_descriptor),
        }
    }

    fn down(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
        event: &TabletDownEvent,
    ) {
        match self {
            Self::Wayland(s) => TabletToolTarget::down(s, seat, data, tool_descriptor, event),
            Self::X11(s) => TabletToolTarget::down(s, seat, data, tool_descriptor, event),
        }
    }

    fn up(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
        event: &TabletUpEvent,
    ) {
        match self {
            Self::Wayland(s) => TabletToolTarget::up(s, seat, data, tool_descriptor, event),
            Self::X11(s) => TabletToolTarget::up(s, seat, data, tool_descriptor, event),
        }
    }

    fn motion(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
        event: &TabletMotionEvent,
    ) {
        match self {
            Self::Wayland(s) => TabletToolTarget::motion(s, seat, data, tool_descriptor, event),
            Self::X11(s) => TabletToolTarget::motion(s, seat, data, tool_descriptor, event),
        }
    }

    fn axis(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
        frame: TabletAxisFrame,
    ) {
        match self {
            Self::Wayland(s) => TabletToolTarget::axis(s, seat, data, tool_descriptor, frame),
            Self::X11(s) => TabletToolTarget::axis(s, seat, data, tool_descriptor, frame),
        }
    }

    fn button(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
        event: &TabletButtonEvent,
    ) {
        match self {
            Self::Wayland(s) => TabletToolTarget::button(s, seat, data, tool_descriptor, event),
            Self::X11(s) => TabletToolTarget::button(s, seat, data, tool_descriptor, event),
        }
    }

    fn frame(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
        time: InputTime,
    ) {
        match self {
            Self::Wayland(s) => TabletToolTarget::frame(s, seat, data, tool_descriptor, time),
            Self::X11(s) => TabletToolTarget::frame(s, seat, data, tool_descriptor, time),
        }
    }
}

/// A drag's offer to a [`PointerFocusTarget`].
pub(crate) enum PointerOfferData<S: Source> {
    Wayland(WlOfferData<S>),
    X11(XwmOfferData<S>),
}

impl<S: Source> OfferData for PointerOfferData<S> {
    fn disable(&self) {
        match self {
            Self::Wayland(o) => o.disable(),
            Self::X11(o) => o.disable(),
        }
    }

    fn drop(&self) {
        match self {
            Self::Wayland(o) => o.drop(),
            Self::X11(o) => o.drop(),
        }
    }

    fn validated(&self) -> bool {
        match self {
            Self::Wayland(o) => o.validated(),
            Self::X11(o) => o.validated(),
        }
    }
}

impl DndFocus<AppState> for PointerFocusTarget {
    type OfferData<S>
        = PointerOfferData<S>
    where
        S: Source;

    fn enter<S: Source>(
        &self,
        data: &mut AppState,
        dh: &DisplayHandle,
        source: Arc<S>,
        seat: &Seat<AppState>,
        location: Point<f64, Logical>,
        serial: &Serial,
    ) -> Option<PointerOfferData<S>> {
        data.note_drag_source(&source);
        if data.x11_drag_settling.is_some() && matches!(self, Self::X11(_)) {
            // Entering an X11 window would unmap smithay's XDND proxy; see
            // `AppState::settle_x11_drag`. The drag enters it once the file list is read.
            return None;
        }
        match self {
            Self::Wayland(s) => DndFocus::enter(s, data, dh, source, seat, location, serial)
                .map(PointerOfferData::Wayland),
            Self::X11(s) => DndFocus::enter(s, data, dh, source, seat, location, serial)
                .map(PointerOfferData::X11),
        }
    }

    fn motion<S: Source>(
        &self,
        data: &mut AppState,
        offer: Option<&mut PointerOfferData<S>>,
        seat: &Seat<AppState>,
        location: Point<f64, Logical>,
        time: InputTime,
    ) {
        match (self, offer) {
            (Self::Wayland(s), Some(PointerOfferData::Wayland(o))) => {
                DndFocus::motion(s, data, Some(o), seat, location, time)
            }
            (Self::Wayland(s), None) => DndFocus::motion::<S>(s, data, None, seat, location, time),
            (Self::X11(s), Some(PointerOfferData::X11(o))) => {
                DndFocus::motion(s, data, Some(o), seat, location, time)
            }
            (Self::X11(s), None) => DndFocus::motion::<S>(s, data, None, seat, location, time),
            _ => {}
        }
    }

    fn leave<S: Source>(
        &self,
        data: &mut AppState,
        offer: Option<&mut PointerOfferData<S>>,
        seat: &Seat<AppState>,
    ) {
        match (self, offer) {
            (Self::Wayland(s), Some(PointerOfferData::Wayland(o))) => {
                DndFocus::leave(s, data, Some(o), seat)
            }
            (Self::Wayland(s), None) => DndFocus::leave::<S>(s, data, None, seat),
            (Self::X11(s), Some(PointerOfferData::X11(o))) => {
                DndFocus::leave(s, data, Some(o), seat)
            }
            (Self::X11(s), None) => DndFocus::leave::<S>(s, data, None, seat),
            _ => {}
        }
    }

    fn drop<S: Source>(
        &self,
        data: &mut AppState,
        offer: Option<&mut PointerOfferData<S>>,
        seat: &Seat<AppState>,
    ) {
        match (self, offer) {
            (Self::Wayland(s), Some(PointerOfferData::Wayland(o))) => {
                DndFocus::drop(s, data, Some(o), seat)
            }
            (Self::Wayland(s), None) => DndFocus::drop::<S>(s, data, None, seat),
            (Self::X11(s), Some(PointerOfferData::X11(o))) => {
                DndFocus::drop(s, data, Some(o), seat)
            }
            (Self::X11(s), None) => DndFocus::drop::<S>(s, data, None, seat),
            _ => {}
        }
    }
}

/// Tracks which source currently owns a selection (Wayland client, X11 client, or remote host).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SelectionOwner {
    None,
    RemoteHost,
    WaylandClient,
    X11Client,
}

struct LaunchedApp {
    launch_id: u64,
    name: String,
    pgid: i32,
    state: LaunchState,
    linked_window_id: Option<WindowId>,
}

#[allow(dead_code)]
struct AppState {
    display_handle: DisplayHandle,
    loop_handle: LoopHandle<'static, Self>,
    socket_name: OsString,
    cmd_tx: CalloopSender<CompositorCommand>,
    compositor_state: CompositorState,
    shm_state: ShmState,
    dmabuf_state: DmabufState,
    /// `zwp_linux_dmabuf_v1` global, present only when a GPU is available.
    dmabuf_global: Option<DmabufGlobal>,
    /// Offscreen GPU renderer reading client dmabufs back into CPU frames.
    gpu: Option<GpuImporter>,
    /// Whether the on-demand idle GPU trim timer is currently armed.
    gpu_trim_timer_armed: bool,
    /// `wp_linux_drm_syncobj_v1` (explicit sync), when the GPU's kernel driver supports it.
    syncobj_state: Option<DrmSyncobjState>,
    /// Dmabuf readbacks for commits not yet applied, by job id.
    readback_jobs: HashMap<u64, ReadbackJob>,
    next_readback_job: u64,
    /// Readback job ids per surface, in commit order.
    surface_readbacks: HashMap<ObjectId, VecDeque<u64>>,
    xdg_shell_state: XdgShellState,
    xdg_decoration_state: XdgDecorationState,
    _xdg_dialog_state: XdgDialogState,
    kde_decoration_state: KdeDecorationState,
    seat_state: SeatState<Self>,
    data_device_state: DataDeviceState,
    primary_selection_state: PrimarySelectionState,
    cursor_shape_state: CursorShapeManagerState,
    _tablet_manager_state: TabletManagerState,
    fractional_scale_manager_state: FractionalScaleManagerState,
    viewporter_state: ViewporterState,
    output_manager_state: OutputManagerState,
    xwayland_shell_state: XWaylandShellState,
    xdg_activation_state: XdgActivationState,
    /// See [`PendingClick`].
    pending_clicks: Vec<PendingClick>,
    /// When each window was last activated (a counter), for raising an app's most recent one.
    focus_order: HashMap<WindowId, u64>,
    focus_counter: u64,
    xwm: Option<X11Wm>,
    /// The client's drag in progress over the session's apps, see `start_host_drag`.
    host_drag: Option<Arc<HostDragState>>,
    /// A session app's drag continued on the client's desktop: our id for its data and the
    /// app's source, which the client reads from (see `CompositorCommand::ReadSelection`).
    outgoing_drag: Option<OutgoingDrag>,
    /// The source of the drag in the session that `note_drag_source` last looked at (its
    /// address), so each drag is looked at once.
    seen_drag_source: Option<usize>,
    /// An X11 app's drag whose file list is being read: set once read (see
    /// `settle_x11_drag`).
    x11_drag_settling: Option<Arc<AtomicBool>>,
    /// The client's last pointer move (window, surface-local position).
    last_pointer_motion: Option<(WindowId, f64, f64)>,
    /// The embedded XWayland, for reading X11 selections `xwm` cannot convert.
    x11_display: Option<crate::x11_selection::X11Display>,
    xwayland_client: Option<Client>,
    output: Output,
    output_size: (i32, i32),
    output_scale: i32,
    display_scale: f64,
    xwayland_scale: f64,
    /// See [`CompositorCommand::SetServerDownscale`].
    downscale_hidpi: bool,
    downscaler: BoxDownscaler,
    /// Recent downscaled frames, reused once nothing else holds them.
    downscale_pool: Vec<Arc<Vec<u8>>>,
    seat: Seat<Self>,
    space: Space<Window>,
    popups: PopupManager,
    next_window_id: WindowId,
    focused_window_id: WindowId,
    last_focused_x11_window_id: Option<WindowId>,
    /// Pointer buttons a client has pressed and not yet released.
    pressed_buttons: HashSet<u32>,
    next_x11_pos: (i32, i32),
    cursor_surface: Option<WlSurface>,
    last_cursor_bitmap: Option<(u32, u32, u32, u32, i32, i32, Vec<u8>)>,
    tablets: HashMap<u32, (TabletDescriptor, Tablet)>,
    tablet_tools: HashMap<u32, ServerTabletTool>,
    clipboard_owner: SelectionOwner,
    clipboard_data: Option<HostClipboard>,
    /// Our id for the session app's current clipboard selection, as offered to the client.
    owned_clipboard_offer: Option<u64>,
    pending_clipboard: Option<ClipboardRequest>,
    primary_owner: SelectionOwner,
    primary_text: Option<String>,
    pending_primary_mime: Option<String>,
    /// The command to launch once [`Self::initial_x11_settled`] and
    /// [`Self::initial_session_ready`] (see [`AppState::maybe_launch_initial_command`]).
    pending_initial_command: Vec<String>,
    /// XWayland is ready, failed, or not used, so X11 apps find their `DISPLAY`.
    initial_x11_settled: bool,
    /// [`CompositorCommand::SessionReady`] arrived.
    initial_session_ready: bool,
    start_time: Instant,
    /// Map from `WlSurface::id()` (`ObjectId`, unique across clients) -> WindowId (for toplevels & popups).
    surface_to_window: HashMap<ObjectId, WindowId>,
    /// Cached CPU or VRAM-resident frame per `WlSurface::id()`.
    surface_buffers: HashMap<ObjectId, (u32, u32, FramePixels)>,
    /// Generation of each entry in `surface_buffers`, bumped whenever a new buffer is stored.
    surface_buffer_gens: HashMap<ObjectId, u64>,
    next_buffer_gen: u64,
    /// Damage reported per `WlSurface::id()` since its frame was last composited.
    surface_damage: HashMap<ObjectId, SurfaceDamageState>,
    /// KDE server-decoration modes set on a `WlSurface` before `xdg_surface.get_toplevel`.
    pending_kde_decorations: HashMap<ObjectId, bool>,
    windows: HashMap<WindowId, TrackedWindow>,
    popup_windows: HashMap<WindowId, TrackedPopup>,
    x11_windows: HashMap<WindowId, TrackedX11Window>,
    x11_popups: HashMap<WindowId, TrackedX11Popup>,
    x11_id_by_win: HashMap<X11Window, WindowId>,
    launched_apps: BTreeMap<u64, LaunchedApp>,
    next_server_launch_id: u64,
    event_tx: mpsc::UnboundedSender<CompositorEvent>,
}

struct ServerTabletTool {
    descriptor: TabletToolDescriptor,
    handle: TabletToolHandle<AppState>,
    in_proximity: bool,
    active_tablet_id: Option<u32>,
    current_window_id: Option<WindowId>,
    last_pos: Option<(f64, f64)>,
    emulating_pointer: bool,
    emulated_tip_down: bool,
    emulated_buttons: HashSet<u32>,
    native_tip_down: bool,
    native_buttons: HashSet<u32>,
    cursor_surface: Option<WlSurface>,
    last_cursor_bitmap: Option<(u32, u32, u32, u32, i32, i32, Vec<u8>)>,
}

fn tablet_tool_type_to_smithay(tool_type: TabletToolType) -> SmithayTabletToolType {
    match tool_type {
        // Smithay's `From<TabletToolType> for zwp_tablet_tool_v2::Type` has no Finger variant.
        TabletToolType::Pen | TabletToolType::Finger => SmithayTabletToolType::Pen,
        TabletToolType::Eraser => SmithayTabletToolType::Eraser,
        TabletToolType::Brush => SmithayTabletToolType::Brush,
        TabletToolType::Pencil => SmithayTabletToolType::Pencil,
        TabletToolType::Airbrush => SmithayTabletToolType::Airbrush,
        TabletToolType::Mouse => SmithayTabletToolType::Mouse,
        TabletToolType::Lens => SmithayTabletToolType::Lens,
    }
}

fn tablet_caps_to_smithay(caps: u32) -> TabletToolCapabilities {
    let mut out = TabletToolCapabilities::empty();
    if caps & TABLET_CAP_TILT != 0 {
        out |= TabletToolCapabilities::TILT;
    }
    if caps & TABLET_CAP_PRESSURE != 0 {
        out |= TabletToolCapabilities::PRESSURE;
    }
    if caps & TABLET_CAP_DISTANCE != 0 {
        out |= TabletToolCapabilities::DISTANCE;
    }
    if caps & TABLET_CAP_ROTATION != 0 {
        out |= TabletToolCapabilities::ROTATION;
    }
    if caps & TABLET_CAP_SLIDER != 0 {
        out |= TabletToolCapabilities::SLIDER;
    }
    if caps & TABLET_CAP_WHEEL != 0 {
        out |= TabletToolCapabilities::WHEEL;
    }
    out
}

impl AppState {
    fn alloc_window_id(&mut self) -> WindowId {
        let id = self.next_window_id;
        self.next_window_id += 1;
        id
    }

    /// Dynamically expand the headless virtual output if a window or X11 geometry
    /// exceeds its current bounds so X11 windows and menus are not clamped on 4K/ultrawide displays.
    fn ensure_virtual_output_size(&mut self, min_w: i32, min_h: i32) {
        let new_w = self.output_size.0.max(min_w);
        let new_h = self.output_size.1.max(min_h);
        if (new_w, new_h) != self.output_size {
            self.output_size = (new_w, new_h);
            self.apply_virtual_output_mode();
            debug!(
                width = new_w,
                height = new_h,
                scale = self.output_scale,
                "expanded headless virtual output"
            );
        }
    }

    fn apply_virtual_output_mode(&self) {
        let scale = self.output_scale.max(1);
        let mode = OutputMode {
            size: (self.output_size.0 * scale, self.output_size.1 * scale).into(),
            refresh: 60_000,
        };
        self.output.change_current_state(
            Some(mode),
            None,
            Some(OutputScale::Integer(scale)),
            Some((0, 0).into()),
        );
        self.output.set_preferred(mode);
    }

    fn apply_surface_tree_scale(root: &WlSurface, scale: f64) {
        let scale = sanitize_scale(scale);
        let int_scale = scale.ceil().max(1.0) as i32;
        with_surface_tree_downward(
            root,
            (),
            |surf, states, _| {
                fractional_scale::with_fractional_scale(states, |fs| {
                    fs.set_preferred_scale(scale);
                });
                send_surface_state(surf, states, int_scale, Transform::Normal);
                TraversalAction::DoChildren(())
            },
            |_, _, _| {},
            |_, _, _| true,
        );
    }

    fn window_scale_for_surface(&self, surface: &WlSurface) -> f64 {
        let mut cur = surface.clone();
        loop {
            if let Some(&wid) = self.surface_to_window.get(&cur.id()) {
                if let Some(tw) = self.windows.get(&wid) {
                    return tw.scale_factor;
                }
                if let Some(tp) = self.popup_windows.get(&wid) {
                    if let Some(parent) = self.windows.get(&tp.parent_id) {
                        return parent.scale_factor;
                    }
                }
            }
            match get_parent(&cur) {
                Some(parent) => cur = parent,
                None => break,
            }
        }
        if let Some(tw) = self.windows.get(&self.focused_window_id) {
            return tw.scale_factor;
        }
        self.display_scale
    }

    fn update_output_and_xwayland_scale(&mut self) {
        let max_scale = self
            .windows
            .values()
            .map(|w| w.scale_factor)
            .fold(self.display_scale, f64::max);
        let max_scale = sanitize_scale(max_scale);
        let new_output_scale = max_scale.ceil().max(1.0) as i32;
        if new_output_scale != self.output_scale {
            self.output_scale = new_output_scale;
            self.apply_virtual_output_mode();
            debug!(
                output_scale = new_output_scale,
                "updated virtual output integer scale"
            );
        }

        // Global XWayland HiDPI scaling: keep Smithay XWayland client_scale and Xft.dpi in sync.
        let target_x11_scale = sanitize_scale(self.display_scale);
        if (target_x11_scale - self.xwayland_scale).abs() > 0.005 {
            self.xwayland_scale = target_x11_scale;
            self.apply_xwayland_scale();
        }
    }

    fn apply_xwayland_scale(&self) {
        let scale = sanitize_scale(self.xwayland_scale);
        if let Some(client) = &self.xwayland_client {
            if let Some(data) = client.get_data::<XWaylandClientData>() {
                data.compositor_state.set_client_scale(scale);
            }
        }
        let dpi = (96.0 * scale).round() as u32;
        debug!(
            scale,
            dpi, "applying global XWayland HiDPI scale and Xft.dpi"
        );
        std::thread::spawn(move || {
            apply_xft_dpi(dpi);
        });
    }

    fn alloc_x11_position(&mut self, w: i32, h: i32) -> (i32, i32) {
        let (x, y) = self.next_x11_pos;
        let next_x = if x + 40 + w.min(800) > self.output_size.0 {
            100
        } else {
            x + 40
        };
        let next_y = if y + 40 + h.min(600) > self.output_size.1 {
            100
        } else {
            y + 40
        };
        self.next_x11_pos = (next_x, next_y);
        self.ensure_virtual_output_size(x + w + 64, y + h + 64);
        (x, y)
    }

    fn emit_cursor_surface_bitmap(&mut self, surf: &WlSurface) {
        let Some((w, h, surf_pixels)) = self.surface_buffers.get(&surf.id()) else {
            return;
        };
        if *w == 0 || *h == 0 || *w > MAX_CURSOR_DIM || *h > MAX_CURSOR_DIM {
            return;
        }
        let bgra = surf_pixels.to_cpu_bgra();
        let (logical_w, logical_h) = surface_logical_size(surf, *w, *h);
        let (hotspot_x, hotspot_y) = with_states(surf, |states| {
            states
                .data_map
                .get::<CursorImageSurfaceData>()
                .and_then(|d| d.lock().ok())
                .map(|attrs| (attrs.hotspot.x, attrs.hotspot.y))
                .unwrap_or((0, 0))
        });
        if self.last_cursor_bitmap.as_ref().is_some_and(
            |(lw, lh, llogw, llogh, lhx, lhy, lbgra)| {
                *lw == *w
                    && *lh == *h
                    && *llogw == logical_w
                    && *llogh == logical_h
                    && *lhx == hotspot_x
                    && *lhy == hotspot_y
                    && lbgra == bgra.as_ref()
            },
        ) {
            return;
        }
        let bgra_cloned = (*bgra).clone();
        self.last_cursor_bitmap = Some((
            *w,
            *h,
            logical_w,
            logical_h,
            hotspot_x,
            hotspot_y,
            bgra_cloned.clone(),
        ));
        let _ = self.event_tx.send(CompositorEvent::CursorBitmap {
            window_id: self.focused_window_id,
            width: *w,
            height: *h,
            logical_width: logical_w,
            logical_height: logical_h,
            hotspot_x,
            hotspot_y,
            bgra: bgra_cloned.clone(),
        });
        for (&tool_id, tool) in &self.tablet_tools {
            if tool.emulating_pointer && tool.current_window_id == Some(self.focused_window_id) {
                let _ = self.event_tx.send(CompositorEvent::TabletToolCursorBitmap {
                    tool_id,
                    width: *w,
                    height: *h,
                    logical_width: logical_w,
                    logical_height: logical_h,
                    hotspot_x,
                    hotspot_y,
                    bgra: bgra_cloned.clone(),
                });
            }
        }
    }

    fn emit_tablet_cursor_surface_bitmap(&mut self, tool_id: u32, surf: &WlSurface) {
        let Some((w, h, surf_pixels)) = self.surface_buffers.get(&surf.id()) else {
            return;
        };
        if *w == 0 || *h == 0 || *w > MAX_CURSOR_DIM || *h > MAX_CURSOR_DIM {
            return;
        }
        let bgra = surf_pixels.to_cpu_bgra();
        let (logical_w, logical_h) = surface_logical_size(surf, *w, *h);
        let (hotspot_x, hotspot_y) = with_states(surf, |states| {
            states
                .data_map
                .get::<CursorImageSurfaceData>()
                .and_then(|d| d.lock().ok())
                .map(|attrs| (attrs.hotspot.x, attrs.hotspot.y))
                .unwrap_or((0, 0))
        });
        let Some(tool) = self.tablet_tools.get_mut(&tool_id) else {
            return;
        };
        if tool.last_cursor_bitmap.as_ref().is_some_and(
            |(lw, lh, llogw, llogh, lhx, lhy, lbgra)| {
                *lw == *w
                    && *lh == *h
                    && *llogw == logical_w
                    && *llogh == logical_h
                    && *lhx == hotspot_x
                    && *lhy == hotspot_y
                    && lbgra == bgra.as_ref()
            },
        ) {
            return;
        }
        let bgra_cloned = (*bgra).clone();
        tool.last_cursor_bitmap = Some((
            *w,
            *h,
            logical_w,
            logical_h,
            hotspot_x,
            hotspot_y,
            bgra_cloned.clone(),
        ));
        let _ = self.event_tx.send(CompositorEvent::TabletToolCursorBitmap {
            tool_id,
            width: *w,
            height: *h,
            logical_width: logical_w,
            logical_height: logical_h,
            hotspot_x,
            hotspot_y,
            bgra: bgra_cloned,
        });
    }

    fn emit_emulated_tablet_cursor_update(&self, visible: bool, shape_name: &str) {
        for (&tool_id, tool) in &self.tablet_tools {
            if tool.emulating_pointer && tool.current_window_id == Some(self.focused_window_id) {
                let _ = self.event_tx.send(CompositorEvent::TabletToolCursorUpdate {
                    tool_id,
                    visible,
                    shape_name: shape_name.to_string(),
                });
            }
        }
    }

    /// The surface under surface-local `x`/`y` of remote window `window_id` (with its
    /// origin) and the pointer location in compositor space.
    fn pointer_target(
        &self,
        window_id: WindowId,
        x: f64,
        y: f64,
    ) -> (
        Option<(PointerFocusTarget, Point<f64, Logical>)>,
        Point<f64, Logical>,
    ) {
        let wayland = |(s, origin, loc)| (PointerFocusTarget::Wayland(s), origin, loc);
        let focus_and_loc = if let Some(tw) = self.windows.get(&window_id) {
            tw.window
                .toplevel()
                .and_then(|t| self.hit_test_tree(t.wl_surface(), (0, 0), x, y))
                .map(wayland)
        } else if let Some(tp) = self.popup_windows.get(&window_id) {
            self.hit_test_tree(tp.surface.wl_surface(), (0, 0), x, y)
                .map(wayland)
        } else if let Some(xw) = self.x11_windows.get(&window_id) {
            let ox = xw.geo.loc.x as f64;
            let oy = xw.geo.loc.y as f64;
            xw.surface.wl_surface().map(|_| {
                (
                    PointerFocusTarget::X11(xw.surface.clone()),
                    Point::<f64, Logical>::from((ox, oy)),
                    Point::<f64, Logical>::from((ox + x, oy + y)),
                )
            })
        } else if let Some(xp) = self.x11_popups.get(&window_id) {
            let ox = xp.geo.loc.x as f64;
            let oy = xp.geo.loc.y as f64;
            xp.surface.wl_surface().map(|_| {
                (
                    PointerFocusTarget::X11(xp.surface.clone()),
                    Point::<f64, Logical>::from((ox, oy)),
                    Point::<f64, Logical>::from((ox + x, oy + y)),
                )
            })
        } else {
            None
        };

        match focus_and_loc {
            Some((surf, origin, loc)) => (Some((surf, origin)), loc),
            None => (None, (x, y).into()),
        }
    }

    /// Drag the client's files over the session's apps: a compositor-side drag that the
    /// client moves and drops (`DragMotion`, `DragDrop`).
    fn start_host_drag(
        &mut self,
        window_id: WindowId,
        x: f64,
        y: f64,
        source: HostDragSource,
        serial: Serial,
        time_ms: u32,
    ) {
        self.cancel_host_drag(serial, time_ms);
        let Some(pointer) = self.seat.get_pointer() else {
            return;
        };
        if pointer.is_grabbed() {
            // A drag or other grab inside the session is in progress. Dropping the source
            // tells the client the drag is over.
            return;
        }
        let (focus, location) = self.pointer_target(window_id, x, y);
        self.host_drag = Some(source.state.clone());
        let grab = DnDGrab::new_pointer(
            &self.display_handle,
            PointerGrabStartData {
                focus: None,
                button: BTN_LEFT,
                location,
            },
            source,
            self.seat.clone(),
        );
        pointer.set_grab(self, grab, serial, Focus::Keep);
        // Enter the surface under the pointer.
        pointer.motion(
            self,
            focus,
            &MotionEvent {
                location,
                serial,
                time: InputTime::from_millis(time_ms),
            },
        );
        pointer.frame(self);
        let _ = self.display_handle.flush_clients();
    }

    /// Move the pointer off every surface, keeping its location (during a drag grab
    /// `PointerLeave` cannot tell which window the pointer is in).
    fn pointer_to_nowhere(&mut self, serial: Serial, time_ms: u32) {
        self.pointer_to_nowhere_moved(serial, time_ms, (0.0, 0.0));
    }

    /// `pointer_to_nowhere`, moving the pointer by `delta` as well.
    fn pointer_to_nowhere_moved(&mut self, serial: Serial, time_ms: u32, delta: (f64, f64)) {
        if let Some(pointer) = self.seat.get_pointer() {
            let location = pointer.current_location() + Point::from(delta);
            pointer.motion(
                self,
                None,
                &MotionEvent {
                    location,
                    serial,
                    time: InputTime::from_millis(time_ms),
                },
            );
            pointer.frame(self);
        }
    }

    /// Hold an X11 app's drag still while its file list is read (the first read of its data),
    /// and resume it after; returns the flag to set once read.
    ///
    /// Qt answers a read of its drag's data only when the read carries the time of the
    /// latest XdndPosition it sent. That changes on every pointer move, and once the drag
    /// is over Qt's own window its positions never leave the app, so no time we could use
    /// is known. Until the list is read, the drag does not enter X11 windows (which would
    /// unmap smithay's XDND proxy), so the proxy stays the app's target and smithay sees each
    /// position, and the client's pointer moves are held back, so the app sends no new one.
    fn settle_x11_drag(&mut self) -> Arc<AtomicBool> {
        let settled = Arc::new(AtomicBool::new(false));
        self.x11_drag_settling = Some(Arc::clone(&settled));
        let flag = Arc::clone(&settled);
        let deadline = Instant::now() + X11_DRAG_SETTLE_MAX;
        let inserted = self.loop_handle.insert_source(
            Timer::from_duration(X11_DRAG_SETTLE_POLL),
            move |_, _, state| {
                let current = state
                    .x11_drag_settling
                    .as_ref()
                    .is_some_and(|f| Arc::ptr_eq(f, &flag));
                if !current {
                    return TimeoutAction::Drop;
                }
                if !flag.load(Ordering::Acquire) && Instant::now() < deadline {
                    return TimeoutAction::ToDuration(X11_DRAG_SETTLE_POLL);
                }
                state.x11_drag_settling = None;
                state.resume_x11_drag();
                TimeoutAction::Drop
            },
        );
        if let Err(err) = inserted {
            warn!(error = %err, "cannot hold an X11 drag while reading its files");
            self.x11_drag_settling = None;
        }
        settled
    }

    /// Let a drag held by `settle_x11_drag` go on: enter the window under the pointer
    /// again (now through smithay's X11 handling) at the client's latest position.
    fn resume_x11_drag(&mut self) {
        let Some((window_id, x, y)) = self.last_pointer_motion else {
            return;
        };
        if self
            .outgoing_drag
            .as_ref()
            .is_some_and(|d| d.outside || d.ending)
        {
            return;
        }
        let serial = SERIAL_COUNTER.next_serial();
        let time_ms = self.start_time.elapsed().as_millis() as u32;
        self.pointer_to_nowhere(serial, time_ms);
        self.handle_command(CompositorCommand::PointerMotion { window_id, x, y });
        let _ = self.display_handle.flush_clients();
    }

    /// The client's continuation of a session app's drag left the remote windows: move the
    /// session's drag off every surface.
    ///
    /// An X11 app's drag (XDND) picks its target itself, on pointer moves: it still has the
    /// window the drag left as its target, which `end_outgoing_drag` would drop on. Leaving
    /// the app's surfaces maps smithay's XDND proxy over everything; once XWayland has
    /// mapped it, a small move makes the app pick the proxy, which refuses drops.
    fn outgoing_drag_left(&mut self, serial: Serial, time_ms: u32) {
        let Some(drag) = self.outgoing_drag.as_mut() else {
            return;
        };
        drag.outside = true;
        let offer_id = drag.offer_id;
        let x11 = matches!(drag.data, DragData::X11(_));
        self.pointer_to_nowhere(serial, time_ms);
        if !x11 {
            return;
        }
        self.after_xdnd_retarget(offer_id, |state, serial, time_ms| {
            if state.outgoing_drag.as_ref().is_some_and(|d| d.outside) {
                state.pointer_to_nowhere_moved(serial, time_ms, (1.0, 0.0));
            }
        });
    }

    /// The client's continuation of a session app's drag ended outside the remote windows:
    /// release the button over no surface, which ends the session's drag without a drop.
    ///
    /// For an X11 app, first move the pointer again (see `outgoing_drag_left`) and release
    /// only after a delay: ending the grab unmaps smithay's XDND proxy over its own X11
    /// connection, which XWayland can handle before the move, and an app that never saw
    /// the proxy as its target drops on its own window.
    fn end_outgoing_drag(&mut self, serial: Serial, time_ms: u32) {
        let Some(drag) = self.outgoing_drag.as_mut().filter(|d| !d.ending) else {
            return;
        };
        drag.ending = true;
        let offer_id = drag.offer_id;
        let x11 = matches!(drag.data, DragData::X11(_));
        let release = |state: &mut Self, serial: Serial, time_ms: u32| {
            state.pressed_buttons.remove(&BTN_LEFT);
            if let Some(pointer) = state.seat.get_pointer() {
                pointer.button(
                    state,
                    &ButtonEvent {
                        serial,
                        time: InputTime::from_millis(time_ms),
                        button: BTN_LEFT,
                        state: ButtonState::Released,
                    },
                );
                pointer.frame(state);
            }
        };
        if x11 {
            self.pointer_to_nowhere_moved(serial, time_ms, (-1.0, 0.0));
            self.after_xdnd_retarget(offer_id, release);
        } else {
            self.pointer_to_nowhere(serial, time_ms);
            release(self, serial, time_ms);
        }
    }

    /// Whether the client's pointer input must not reach the session's apps: a drag that
    /// ended outside the remote windows has yet to end in the session.
    fn outgoing_drag_ending(&self) -> bool {
        self.outgoing_drag.as_ref().is_some_and(|d| d.ending)
    }

    /// Run `step` after [`XDND_RETARGET_DELAY`], if the outgoing drag `offer_id` is still
    /// in progress then.
    fn after_xdnd_retarget(
        &mut self,
        offer_id: u64,
        step: impl FnOnce(&mut Self, Serial, u32) + 'static,
    ) {
        let step = Rc::new(Cell::new(Some(step)));
        let timed_step = Rc::clone(&step);
        let inserted = self.loop_handle.insert_source(
            Timer::from_duration(XDND_RETARGET_DELAY),
            move |_, _, state| {
                let current = state
                    .outgoing_drag
                    .as_ref()
                    .is_some_and(|d| d.offer_id == offer_id);
                if let Some(step) = timed_step.take().filter(|_| current) {
                    let time_ms = state.start_time.elapsed().as_millis() as u32;
                    step(state, SERIAL_COUNTER.next_serial(), time_ms);
                    let _ = state.display_handle.flush_clients();
                }
                TimeoutAction::Drop
            },
        );
        if let Err(err) = inserted {
            warn!(error = %err, "cannot delay ending a drag; ending it now");
            if let Some(step) = step.take() {
                let time_ms = self.start_time.elapsed().as_millis() as u32;
                step(self, SERIAL_COUNTER.next_serial(), time_ms);
            }
        }
    }

    /// Whether the client's drag over the session's apps is in progress (not yet dropped
    /// or cancelled).
    fn host_drag_active(&self) -> bool {
        self.host_drag
            .as_ref()
            .is_some_and(|d| d.active.load(Ordering::Acquire))
    }

    /// End an active host drag without dropping (it left the window).
    fn cancel_host_drag(&mut self, serial: Serial, time_ms: u32) {
        if !self.host_drag_active() {
            self.host_drag = None;
            return;
        }
        if let Some(pointer) = self.seat.get_pointer() {
            // Leave the target first, so ending the grab does not drop on it.
            let location = pointer.current_location();
            pointer.motion(
                self,
                None,
                &MotionEvent {
                    location,
                    serial,
                    time: InputTime::from_millis(time_ms),
                },
            );
            pointer.unset_grab(self, serial, InputTime::from_millis(time_ms));
            pointer.frame(self);
        }
        self.host_drag = None;
    }

    /// A drag in the session met its first target (`DndFocus::enter`): if a session app
    /// started it with data other apps understand, offer it to the client, which continues
    /// it on its desktop when it leaves the remote windows. Drags of app-internal types stay
    /// in the session. Works for Wayland and X11 (XDND) sources alike.
    fn note_drag_source<S: Source>(&mut self, source: &Arc<S>) {
        if std::any::TypeId::of::<S>() == std::any::TypeId::of::<HostDragSource>() {
            // The client's own drag.
            return;
        }
        let addr = Arc::as_ptr(source) as *const () as usize;
        if self.seen_drag_source == Some(addr) {
            return;
        }
        self.seen_drag_source = Some(addr);
        self.outgoing_drag = None;
        let mime_types = source
            .metadata()
            .map(|meta| meta.mime_types)
            .unwrap_or_default();
        if !oriel_proto::selection::has_interchange_mime(&mime_types) {
            return;
        }
        let has_uri_list = mime_types
            .iter()
            .any(|m| m == oriel_proto::xfer::URI_LIST_MIME);
        let x11 = self
            .xwm
            .as_ref()
            .is_some_and(|xwm| source.is_client_local(&xwm.id()));
        let source: Arc<dyn Source> = source.clone();
        let uri_pipe = std::io::pipe().ok().filter(|_| has_uri_list);
        let mut settled = None;
        let (data, uri_list) = if x11 {
            if has_uri_list {
                settled = Some(self.settle_x11_drag());
            }
            let (requests, queue) = std::sync::mpsc::channel();
            let x11_source = Arc::clone(&source);
            std::thread::spawn(move || serve_x11_drag(x11_source, queue));
            let uri_list = uri_pipe.map(|(read_pipe, write_pipe)| {
                let _ = requests.send((
                    oriel_proto::xfer::URI_LIST_MIME.to_string(),
                    write_pipe.into(),
                ));
                read_pipe
            });
            (DragData::X11(requests), uri_list)
        } else {
            let uri_list = uri_pipe.map(|(read_pipe, write_pipe)| {
                source.send(oriel_proto::xfer::URI_LIST_MIME, write_pipe.into());
                read_pipe
            });
            let _ = self.display_handle.flush_clients();
            (DragData::Source(source), uri_list)
        };
        let offer_id = oriel_proto::xfer::random_u64();
        self.outgoing_drag = Some(OutgoingDrag {
            offer_id,
            data,
            outside: false,
            ending: false,
        });
        let window_id = self.focused_window_id;
        let mimes = oriel_proto::selection::proxyable_mimes(&mime_types);
        let event_tx = self.event_tx.clone();
        debug!(window_id, ?mimes, "a session drag can leave the session");
        std::thread::spawn(move || {
            let started = Instant::now();
            let read_files = uri_list.is_some();
            let paths = uri_list
                .and_then(|pipe| read_selection_fd_complete(pipe.into()))
                .and_then(|body| oriel_proto::xfer::parse_file_uri_list(&body));
            let took = started.elapsed();
            if read_files && (paths.is_none() || took > Duration::from_millis(500)) {
                // The client continues the drag only while its button is held, and without
                // the files the drop gets none.
                info!(
                    x11 = settled.is_some(),
                    files = paths.as_ref().map(Vec::len),
                    took_ms = took.as_millis() as u64,
                    "reading a drag's file list failed or was slow"
                );
            }
            if let Some(settled) = settled {
                settled.store(true, Ordering::Release);
            }
            let _ = event_tx.send(CompositorEvent::DragOffer {
                window_id,
                offer_id,
                mimes,
                paths,
            });
        });
    }

    fn cleanup_xwayland_state(&mut self) {
        crate::session::clear_x11_env();
        self.xwm = None;
        self.x11_display = None;
        self.xwayland_client = None;
        if self
            .outgoing_drag
            .as_ref()
            .is_some_and(|d| matches!(d.data, DragData::X11(_)))
        {
            self.outgoing_drag = None;
        }
        let x11_wins: Vec<X11Window> = self.x11_id_by_win.keys().copied().collect();
        for win in x11_wins {
            self.remove_x11_window(win);
        }
    }

    fn close_child_wayland_popups(&mut self, root_parent_id: WindowId) {
        let mut parents = vec![root_parent_id];
        while let Some(parent_id) = parents.pop() {
            let children: Vec<WindowId> = self
                .popup_windows
                .values()
                .filter(|p| p.parent_id == parent_id)
                .map(|p| p.window_id)
                .collect();
            for popup_id in children {
                if let Some(popup) = self.popup_windows.remove(&popup_id) {
                    let surf_id = popup.surface.wl_surface().id();
                    self.surface_to_window.remove(&surf_id);
                    self.forget_surface_buffer(&surf_id);
                    self.release_tools_for_window(popup_id);
                    if popup.announced {
                        let _ = self.event_tx.send(CompositorEvent::WindowClosed {
                            window_id: popup_id,
                        });
                    }
                    parents.push(popup_id);
                }
            }
        }
    }

    fn close_child_x11_popups(&mut self, root_parent_id: WindowId) {
        let mut parents = vec![root_parent_id];
        while let Some(parent_id) = parents.pop() {
            let children: Vec<WindowId> = self
                .x11_popups
                .values()
                .filter(|p| p.parent_id == parent_id)
                .map(|p| p.window_id)
                .collect();
            for popup_id in children {
                if let Some(xpop) = self.x11_popups.remove(&popup_id) {
                    self.x11_id_by_win.retain(|_, id| *id != popup_id);
                    if let Some(wl) = xpop.surface.wl_surface() {
                        self.surface_to_window.remove(&wl.id());
                        self.forget_surface_buffer(&wl.id());
                    }
                    self.release_tools_for_window(popup_id);
                    if xpop.announced {
                        let _ = self.event_tx.send(CompositorEvent::WindowClosed {
                            window_id: popup_id,
                        });
                    }
                    parents.push(popup_id);
                }
            }
        }
    }

    /// Bounding box of the input regions of every mapped surface in the tree under
    /// `tree_root` (each surface's whole area when it set no input region), relative to the
    /// root and clipped to a `log_w` x `log_h` frame: [`FrameRect::NONE`] when no surface
    /// takes input. Subsurfaces have input regions of their own, so the root's alone would
    /// miss input on a subsurface reaching past it.
    fn tree_input_bounds(&self, tree_root: &WlSurface, log_w: u32, log_h: u32) -> FrameRect {
        let mut bounds: Option<(i32, i32, i32, i32)> = None;
        with_surface_tree_downward(
            tree_root,
            (0, 0),
            |surf, states, (ox, oy)| {
                let (nx, ny) = if surf == tree_root {
                    (*ox, *oy)
                } else {
                    let mut sub_state = states.cached_state.get::<SubsurfaceCachedState>();
                    let loc = sub_state.current().location;
                    (ox + loc.x, oy + loc.y)
                };
                if let Some((sw, sh, _)) = self.surface_buffers.get(&surf.id()) {
                    let (sub_w, sub_h) = surface_logical_size_from_states(states, *sw, *sh);
                    let mut attrs = states.cached_state.get::<SurfaceAttributes>();
                    let b =
                        input_region_bounds(attrs.current().input_region.as_ref(), sub_w, sub_h);
                    if !b.is_empty() {
                        let (x0, y0) = (nx + b.x, ny + b.y);
                        let (x1, y1) = (x0 + b.width as i32, y0 + b.height as i32);
                        bounds = Some(match bounds {
                            Some((a, b, c, d)) => (a.min(x0), b.min(y0), c.max(x1), d.max(y1)),
                            None => (x0, y0, x1, y1),
                        });
                    }
                }
                TraversalAction::DoChildren((nx, ny))
            },
            |_, _, _| {},
            |_, _, _| true,
        );
        let Some((x0, y0, x1, y1)) = bounds else {
            return FrameRect::NONE;
        };
        let (x0, y0) = (x0.max(0), y0.max(0));
        let (x1, y1) = (x1.min(log_w as i32), y1.min(log_h as i32));
        if x1 <= x0 || y1 <= y0 {
            return FrameRect::NONE;
        }
        FrameRect {
            x: x0,
            y: y0,
            width: (x1 - x0) as u32,
            height: (y1 - y0) as u32,
        }
    }

    fn hit_test_tree(
        &self,
        tree_root: &WlSurface,
        base: (i32, i32),
        x: f64,
        y: f64,
    ) -> Option<(WlSurface, Point<f64, Logical>, Point<f64, Logical>)> {
        let ix = x as i32;
        let iy = y as i32;
        let mut hit = None;
        with_surface_tree_downward(
            tree_root,
            base,
            |surf, states, (ox, oy)| {
                let (nx, ny) = if surf == tree_root {
                    (*ox, *oy)
                } else {
                    let mut sub_state = states.cached_state.get::<SubsurfaceCachedState>();
                    let loc = sub_state.current().location;
                    (ox + loc.x, oy + loc.y)
                };
                if let Some((sw, sh, _)) = self.surface_buffers.get(&surf.id()) {
                    let (log_w, log_h) = surface_logical_size_from_states(states, *sw, *sh);
                    let lx = ix - nx;
                    let ly = iy - ny;
                    if lx >= 0 && lx < log_w as i32 && ly >= 0 && ly < log_h as i32 {
                        let mut attrs = states
                            .cached_state
                            .get::<smithay::wayland::compositor::SurfaceAttributes>();
                        let accepts = match attrs.current().input_region.as_ref() {
                            None => true,
                            Some(reg) => reg.contains((lx, ly)),
                        };
                        if accepts {
                            hit = Some((
                                surf.clone(),
                                Point::<f64, Logical>::from((nx as f64, ny as f64)),
                                Point::<f64, Logical>::from((x, y)),
                            ));
                        }
                    }
                }
                TraversalAction::DoChildren((nx, ny))
            },
            |_, _, _| {},
            |_, _, _| true,
        );
        hit
    }

    /// The window `surface` belongs to, walking up subsurface parents.
    fn window_for_surface(&self, surface: &WlSurface) -> Option<WindowId> {
        let mut cur = surface.clone();
        loop {
            if let Some(&wid) = self.surface_to_window.get(&cur.id()) {
                return Some(wid);
            }
            cur = get_parent(&cur)?;
        }
    }

    fn keyboard_focus_target_for_window(
        &mut self,
        window_id: WindowId,
    ) -> Option<KeyboardFocusTarget> {
        if let Some(tracked) = self.windows.get(&window_id) {
            tracked
                .window
                .toplevel()
                .map(|t| KeyboardFocusTarget::Wayland(t.wl_surface().clone()))
        } else if let Some(popup) = self.popup_windows.get(&window_id) {
            Some(KeyboardFocusTarget::Wayland(
                popup.surface.wl_surface().clone(),
            ))
        } else if let Some(xw) = self.x11_windows.get(&window_id) {
            self.last_focused_x11_window_id = Some(window_id);
            Some(KeyboardFocusTarget::X11(xw.surface.clone()))
        } else {
            self.x11_popups
                .get(&window_id)
                .map(|xp| KeyboardFocusTarget::X11(xp.surface.clone()))
        }
    }

    /// Apply the client's size, scale and state for a window: configure an `xdg_toplevel`, or move
    /// and restack an X11 window, and rescale its surfaces when the scale changed.
    fn configure_window(
        &mut self,
        serial: Serial,
        window_id: WindowId,
        width: u32,
        height: u32,
        scale_factor: f64,
        maximized: bool,
        fullscreen: bool,
        activated: bool,
        tiled: bool,
        resizing: bool,
    ) {
        if activated {
            self.note_activated(window_id);
        }
        let scale = sanitize_scale(scale_factor);
        let mut scale_updated = false;
        let mut toplevel_surface: Option<WlSurface> = None;
        if let Some(tracked) = self.windows.get_mut(&window_id) {
            if (tracked.scale_factor - scale).abs() > 0.005 {
                tracked.scale_factor = scale;
                scale_updated = true;
            }
            if let Some(toplevel) = tracked.window.toplevel() {
                toplevel_surface = Some(toplevel.wl_surface().clone());
                debug!(
                    window_id,
                    width,
                    height,
                    scale,
                    maximized,
                    fullscreen,
                    activated,
                    tiled,
                    resizing,
                    "ConfigureWindow -> remote toplevel"
                );
                toplevel.with_pending_state(|state| {
                    state.size = Some((width as i32, height as i32).into());
                    if maximized {
                        state.states.set(xdg_toplevel::State::Maximized);
                    } else {
                        state.states.unset(xdg_toplevel::State::Maximized);
                    }
                    if fullscreen {
                        state.states.set(xdg_toplevel::State::Fullscreen);
                    } else {
                        state.states.unset(xdg_toplevel::State::Fullscreen);
                    }
                    if activated {
                        state.states.set(xdg_toplevel::State::Activated);
                    } else {
                        state.states.unset(xdg_toplevel::State::Activated);
                    }
                    if resizing {
                        state.states.set(xdg_toplevel::State::Resizing);
                    } else {
                        state.states.unset(xdg_toplevel::State::Resizing);
                    }
                    for edge in [
                        xdg_toplevel::State::TiledLeft,
                        xdg_toplevel::State::TiledRight,
                        xdg_toplevel::State::TiledTop,
                        xdg_toplevel::State::TiledBottom,
                    ] {
                        if tiled {
                            state.states.set(edge);
                        } else {
                            state.states.unset(edge);
                        }
                    }
                });
                toplevel.send_pending_configure();
            }
        } else if let Some(xwin) = self.x11_windows.get_mut(&window_id) {
            let w = width.max(1) as i32;
            let h = height.max(1) as i32;
            let mut geo = xwin.geo;
            geo.size = (w, h).into();
            let min_w = geo.loc.x + geo.size.w + 64;
            let min_h = geo.loc.y + geo.size.h + 64;
            xwin.geo = geo;
            let surf = xwin.surface.clone();
            let has_child_popup = self.x11_popups.values().any(|p| p.parent_id == window_id);
            let _ = surf.set_maximized(maximized);
            let _ = surf.set_fullscreen(fullscreen);
            if activated || !has_child_popup {
                let _ = surf.set_activated(activated);
            }
            let _ = surf.configure(geo);
            if activated && !has_child_popup {
                if let Some(xwm) = self.xwm.as_mut() {
                    let _ = xwm.raise_window(&surf);
                }
                if let Some(keyboard) = self.seat.get_keyboard() {
                    let target = KeyboardFocusTarget::X11(surf.clone());
                    if keyboard.current_focus().as_ref() != Some(&target) {
                        keyboard.set_focus(self, Some(target), serial);
                    }
                }
            }
            self.ensure_virtual_output_size(min_w, min_h);
        }
        if scale_updated {
            if let Some(root) = toplevel_surface {
                Self::apply_surface_tree_scale(&root, scale);
            }
            let child_popups: Vec<WlSurface> = self
                .popup_windows
                .values()
                .filter(|p| p.parent_id == window_id)
                .map(|p| p.surface.wl_surface().clone())
                .collect();
            for pop_surf in child_popups {
                Self::apply_surface_tree_scale(&pop_surf, scale);
            }
            if self.focused_window_id == window_id {
                if let Some(cs) = self.cursor_surface.clone() {
                    Self::apply_surface_tree_scale(&cs, scale);
                }
            }
            let tool_cursor_surfs: Vec<WlSurface> = self
                .tablet_tools
                .values()
                .filter(|t| t.current_window_id == Some(window_id))
                .filter_map(|t| t.cursor_surface.clone())
                .collect();
            for cs in tool_cursor_surfs {
                Self::apply_surface_tree_scale(&cs, scale);
            }
            self.update_output_and_xwayland_scale();
        }
    }

    fn focus_window_on_press(&mut self, window_id: WindowId, serial: Serial) {
        if let Some(keyboard) = self.seat.get_keyboard() {
            if let Some(tracked) = self.windows.get(&window_id) {
                if let Some(toplevel) = tracked.window.toplevel() {
                    let root_surface = toplevel.wl_surface().clone();
                    let target = KeyboardFocusTarget::Wayland(root_surface.clone());
                    if keyboard.current_focus().as_ref() != Some(&target) {
                        keyboard.set_focus(self, Some(target), serial);
                    }
                    for (popup, _) in PopupManager::popups_for_surface(&root_surface) {
                        let _ = PopupManager::dismiss_popup(&root_surface, &popup);
                    }
                }
            } else if let Some(xw) = self.x11_windows.get(&window_id) {
                self.last_focused_x11_window_id = Some(window_id);
                let x11_surf = xw.surface.clone();
                let has_child_popup =
                    self.x11_popups.values().any(|p| p.parent_id == window_id);
                let target = KeyboardFocusTarget::X11(x11_surf.clone());
                if keyboard.current_focus().as_ref() != Some(&target) {
                    keyboard.set_focus(self, Some(target), serial);
                }
                if !x11_surf.is_activated() {
                    let _ = x11_surf.set_activated(true);
                    if !has_child_popup {
                        if let Some(xwm) = self.xwm.as_mut() {
                            let _ = xwm.raise_window(&x11_surf);
                        }
                    }
                }
            }
        }
    }

    fn ensure_gpu_trim_timer(&mut self) {
        if self.gpu_trim_timer_armed || self.gpu.is_none() {
            return;
        }
        const GPU_IDLE_TRIM_INTERVAL: Duration = Duration::from_secs(10);
        if let Err(err) = self.loop_handle.insert_source(
            Timer::from_duration(GPU_IDLE_TRIM_INTERVAL),
            |_, _, state| {
                let Some(gpu) = state.gpu.as_mut() else {
                    state.gpu_trim_timer_armed = false;
                    return TimeoutAction::Drop;
                };
                let evicted = gpu.trim_idle(crate::gpu::GPU_IDLE_TTL);
                if evicted > 0 {
                    debug!(evicted, "trimmed idle zero-copy GPU slots");
                }
                if gpu.has_idle_caches() {
                    TimeoutAction::ToDuration(GPU_IDLE_TRIM_INTERVAL)
                } else {
                    state.gpu_trim_timer_armed = false;
                    TimeoutAction::Drop
                }
            },
        ) {
            warn!(error = %err, "failed to register GPU idle trim timer");
        } else {
            self.gpu_trim_timer_armed = true;
        }
    }

    fn any_emulated_tool_holds(&self, exclude_tool: Option<u32>, button: u32) -> bool {
        self.tablet_tools.iter().any(|(&tid, t)| {
            Some(tid) != exclude_tool
                && t.emulating_pointer
                && (t.emulated_buttons.contains(&button)
                    || (button == BTN_LEFT && t.emulated_tip_down))
        })
    }

    fn emit_raw_pointer_button(&mut self, serial: Serial, time_ms: u32, button: u32, pressed: bool) {
        if let Some(pointer) = self.seat.get_pointer() {
            let state = if pressed {
                smithay::backend::input::ButtonState::Pressed
            } else {
                smithay::backend::input::ButtonState::Released
            };
            pointer.button(
                self,
                &ButtonEvent {
                    button,
                    state,
                    serial,
                    time: InputTime::from_millis(time_ms),
                },
            );
            pointer.frame(self);
        }
    }

    /// Press or release `button` over `window_id`; a press focuses and raises the window.
    fn pointer_button(
        &mut self,
        serial: Serial,
        time_ms: u32,
        window_id: WindowId,
        button: u32,
        pressed: bool,
    ) {
        self.focused_window_id = window_id;
        if pressed {
            self.focus_window_on_press(window_id, serial);
        }
        let other_held = self.any_emulated_tool_holds(None, button);
        let emit = if pressed {
            self.pressed_buttons.insert(button) && !other_held
        } else {
            self.pressed_buttons.remove(&button) && !other_held
        };
        if emit {
            self.emit_raw_pointer_button(serial, time_ms, button, pressed);
        }
    }

    /// Start `exec` in the session and announce it as launching (or as failed). A `launch_id`
    /// of 0 gets the next server-assigned id.
    fn launch_app(&mut self, launch_id: u64, name: Option<String>, exec: String) {
        let id = if launch_id == 0 {
            let v = self.next_server_launch_id;
            self.next_server_launch_id += 1;
            v
        } else {
            launch_id
        };
        let display_name = name
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| derive_exec_display_name(&exec));
        match spawn_gui_shell(&self.socket_name, &exec, id, self.cmd_tx.clone()) {
            Ok(pgid) => {
                self.launched_apps.insert(
                    id,
                    LaunchedApp {
                        launch_id: id,
                        name: display_name.clone(),
                        pgid,
                        state: LaunchState::Launching,
                        linked_window_id: None,
                    },
                );
                let _ = self.event_tx.send(CompositorEvent::AppState {
                    launch_id: id,
                    name: display_name,
                    state: LaunchState::Launching,
                });
            }
            Err(err) => {
                error!(error = %err, exec, "failed to launch remote application");
                let _ = self.event_tx.send(CompositorEvent::AppState {
                    launch_id: id,
                    name: display_name,
                    state: LaunchState::Exited(1),
                });
            }
        }
    }

    /// Announce that a launched app exited, and give the window it opened, if any, an entry of
    /// its own.
    fn app_exited(&mut self, launch_id: u64, code: i32) {
        if let Some(app) = self.launched_apps.remove(&launch_id) {
            let _ = self.event_tx.send(CompositorEvent::AppState {
                launch_id,
                name: app.name.clone(),
                state: LaunchState::Exited(code),
            });
            if let Some(wid) = app.linked_window_id {
                if let Some(tracked) = self.windows.get_mut(&wid) {
                    if !tracked.has_window_entry {
                        tracked.has_window_entry = true;
                        let win_name = if !app.name.is_empty() {
                            app.name
                        } else if !tracked.last_title.is_empty() {
                            tracked.last_title.clone()
                        } else {
                            tracked.last_app_id.clone()
                        };
                        let _ = self.event_tx.send(CompositorEvent::AppState {
                            launch_id: WINDOW_LAUNCH_ID_BASE | wid,
                            name: win_name,
                            state: LaunchState::Running,
                        });
                    }
                } else if let Some(xwin) = self.x11_windows.get_mut(&wid) {
                    if !xwin.has_window_entry {
                        xwin.has_window_entry = true;
                        let win_name = if !app.name.is_empty() {
                            app.name
                        } else if !xwin.last_title.is_empty() {
                            xwin.last_title.clone()
                        } else {
                            xwin.last_app_id.clone()
                        };
                        let _ = self.event_tx.send(CompositorEvent::AppState {
                            launch_id: WINDOW_LAUNCH_ID_BASE | wid,
                            name: win_name,
                            state: LaunchState::Running,
                        });
                    }
                }
            }
        }
    }

    fn handle_command(&mut self, cmd: CompositorCommand) {
        let serial = SERIAL_COUNTER.next_serial();
        let time_ms = self.start_time.elapsed().as_millis() as u32;
        match cmd {
            CompositorCommand::ConfigureWindow {
                window_id,
                width,
                height,
                scale_factor,
                maximized,
                fullscreen,
                activated,
                tiled,
                resizing,
            } => self.configure_window(
                serial,
                window_id,
                width,
                height,
                scale_factor,
                maximized,
                fullscreen,
                activated,
                tiled,
                resizing,
            ),
            CompositorCommand::SessionReady => {
                self.initial_session_ready = true;
                self.maybe_launch_initial_command();
            }
            CompositorCommand::SetDisplayScale { scale_factor } => {
                let scale = sanitize_scale(scale_factor);
                if (self.display_scale - scale).abs() > 0.005 {
                    debug!(
                        old = self.display_scale,
                        new = scale,
                        "updating session display scale"
                    );
                    self.display_scale = scale;
                    self.update_output_and_xwayland_scale();
                }
            }
            CompositorCommand::SetServerDownscale { enabled } => {
                if self.downscale_hidpi != enabled {
                    info!(enabled, "server-side HiDPI frame downscaling changed");
                    self.downscale_hidpi = enabled;
                    self.recomposite_all();
                }
            }
            CompositorCommand::CloseWindow { window_id } => {
                debug!(window_id, "CloseWindow command received from client");
                if let Some(tracked) = self.windows.get(&window_id) {
                    if let Some(toplevel) = tracked.window.toplevel() {
                        toplevel.send_close();
                    }
                } else if let Some(popup) = self.popup_windows.get(&window_id) {
                    popup.surface.send_popup_done();
                } else if let Some(xwin) = self.x11_windows.get(&window_id) {
                    let _ = xwin.surface.close();
                } else if let Some(xpop) = self.x11_popups.get(&window_id) {
                    let _ = xpop.surface.close();
                }
            }
            CompositorCommand::PointerMotion { .. }
            | CompositorCommand::PointerButton { .. }
            | CompositorCommand::PointerAxis { .. }
                if self.outgoing_drag_ending() => {}
            CompositorCommand::PointerMotion { window_id, x, y }
                if self.x11_drag_settling.is_some() =>
            {
                // See `settle_x11_drag`; replayed by `resume_x11_drag`.
                self.focused_window_id = window_id;
                self.last_pointer_motion = Some((window_id, x, y));
            }
            CompositorCommand::PointerMotion { window_id, x, y } => {
                self.focused_window_id = window_id;
                self.last_pointer_motion = Some((window_id, x, y));
                if let Some(drag) = self.outgoing_drag.as_mut() {
                    // Back over a remote window.
                    drag.outside = false;
                }
                if let Some(pointer) = self.seat.get_pointer() {
                    let (focus, location) = self.pointer_target(window_id, x, y);
                    pointer.motion(
                        self,
                        focus,
                        &MotionEvent {
                            location,
                            serial,
                            time: InputTime::from_millis(time_ms),
                        },
                    );
                    pointer.frame(self);
                }
            }
            CompositorCommand::DragStart {
                window_id,
                x,
                y,
                clip,
                fetch,
            } => {
                let source = HostDragSource::new(clip, fetch, self.event_tx.clone());
                self.start_host_drag(window_id, x, y, source, serial, time_ms);
            }
            CompositorCommand::DragMotion { window_id, x, y } => {
                if self.host_drag_active() {
                    if let Some(pointer) = self.seat.get_pointer() {
                        let (focus, location) = self.pointer_target(window_id, x, y);
                        pointer.motion(
                            self,
                            focus,
                            &MotionEvent {
                                location,
                                serial,
                                time: InputTime::from_millis(time_ms),
                            },
                        );
                        pointer.frame(self);
                    }
                }
            }
            CompositorCommand::DragLeave => self.cancel_host_drag(serial, time_ms),
            CompositorCommand::OutgoingDragLeave => self.outgoing_drag_left(serial, time_ms),
            CompositorCommand::OutgoingDragEnd => self.end_outgoing_drag(serial, time_ms),
            CompositorCommand::DragDrop => {
                if self.host_drag_active() {
                    if let Some(pointer) = self.seat.get_pointer() {
                        // The drag grab drops once no button is held.
                        pointer.button(
                            self,
                            &ButtonEvent {
                                serial,
                                time: InputTime::from_millis(time_ms),
                                button: BTN_LEFT,
                                state: ButtonState::Released,
                            },
                        );
                        pointer.frame(self);
                    }
                }
            }
            CompositorCommand::PointerLeave { window_id } => {
                if let Some(pointer) = self.seat.get_pointer() {
                    // Ignore a stale leave if the pointer already entered another window.
                    let owner = pointer
                        .current_focus()
                        .and_then(|f| self.window_for_surface(&*f.wl_surface()?));
                    if owner == Some(window_id) {
                        let location = pointer.current_location();
                        pointer.motion(
                            self,
                            None,
                            &MotionEvent {
                                location,
                                serial,
                                time: InputTime::from_millis(time_ms),
                            },
                        );
                        pointer.frame(self);
                    }
                }
            }
            CompositorCommand::PointerButton {
                window_id,
                button,
                pressed,
            } => self.pointer_button(serial, time_ms, window_id, button, pressed),
            CompositorCommand::TabletAdded {
                tablet_id,
                name,
                usb_id,
                path,
            } => self.handle_tablet_added(tablet_id, name, usb_id, path),
            CompositorCommand::TabletRemoved { tablet_id } => {
                self.handle_tablet_removed(tablet_id)
            }
            CompositorCommand::TabletToolAdded {
                tool_id,
                tool_type,
                hardware_serial,
                hardware_id_wacom,
                capabilities,
            } => self.handle_tablet_tool_added(
                tool_id,
                tool_type,
                hardware_serial,
                hardware_id_wacom,
                capabilities,
            ),
            CompositorCommand::TabletToolRemoved { tool_id } => {
                self.handle_tablet_tool_removed(tool_id, serial, time_ms)
            }
            CompositorCommand::TabletToolFrame(frame) => {
                self.handle_tablet_tool_frame(frame, serial, time_ms)
            }
            CompositorCommand::PointerAxis { window_id, dx, dy } => {
                self.focused_window_id = window_id;
                if let Some(pointer) = self.seat.get_pointer() {
                    let is_wheel = dx.abs() >= 10.0 || dy.abs() >= 10.0;
                    let mut frame =
                        AxisFrame::new(InputTime::from_millis(time_ms)).source(if is_wheel {
                            AxisSource::Wheel
                        } else {
                            AxisSource::Continuous
                        });
                    if dx != 0.0 {
                        frame = frame.value(Axis::Horizontal, dx);
                        if is_wheel {
                            frame = frame.v120(Axis::Horizontal, (dx * 8.0).round() as i32);
                        }
                    }
                    if dy != 0.0 {
                        frame = frame.value(Axis::Vertical, dy);
                        if is_wheel {
                            frame = frame.v120(Axis::Vertical, (dy * 8.0).round() as i32);
                        }
                    }
                    pointer.axis(self, frame);
                    pointer.frame(self);
                }
            }
            CompositorCommand::KeyEvent {
                window_id,
                keycode,
                pressed,
            } => {
                self.focused_window_id = window_id;
                if let Some(keyboard) = self.seat.get_keyboard() {
                    if let Some(target) = self.keyboard_focus_target_for_window(window_id) {
                        if keyboard.current_focus().as_ref() != Some(&target) {
                            keyboard.set_focus(self, Some(target), serial);
                        }
                    }
                    let state = if pressed {
                        KeyState::Pressed
                    } else {
                        KeyState::Released
                    };
                    let xkb_keycode = Keycode::from(keycode.saturating_add(8));
                    // Guard against duplicate presses that would double-increment XKB modifier refcounts.
                    if pressed && keyboard.pressed_keys().contains(&xkb_keycode) {
                        return;
                    }
                    keyboard.input::<(), _>(
                        self,
                        xkb_keycode,
                        state,
                        serial,
                        InputTime::from_millis(time_ms),
                        |_, _, _| FilterResult::Forward,
                    );
                }
            }
            CompositorCommand::KeyRepeat { window_id, keycode } => {
                if let Some(keyboard) = self.seat.get_keyboard() {
                    // Only repeat into the window the key was pressed in; after a focus
                    // change the key is no longer held there.
                    let focus_matches = match (
                        keyboard.current_focus(),
                        self.keyboard_focus_target_for_window(window_id),
                    ) {
                        (Some(curr), Some(t)) => curr == t,
                        _ => false,
                    };
                    if focus_matches {
                        repeat_held_key(self, &keyboard, keycode, time_ms);
                    }
                }
            }
            CompositorCommand::KeyboardEnter {
                window_id,
                pressed_keys,
            } => {
                self.focused_window_id = window_id;
                if let Some(keyboard) = self.seat.get_keyboard() {
                    let target = self.keyboard_focus_target_for_window(window_id);
                    sync_keyboard_enter(self, &keyboard, target, &pressed_keys, serial, time_ms);
                }
            }
            CompositorCommand::KeyboardLeave { window_id } => {
                if let Some(keyboard) = self.seat.get_keyboard() {
                    let target = self.keyboard_focus_target_for_window(window_id);
                    let focus_matches = match (keyboard.current_focus(), target.as_ref()) {
                        (Some(curr), Some(t)) => curr == *t,
                        (_, None) => self.focused_window_id == window_id,
                        (None, Some(_)) => true,
                    };
                    if focus_matches {
                        clear_keyboard_focus_and_keys(self, &keyboard, serial, time_ms);
                    }
                }
            }
            CompositorCommand::SetClipboard { clip, fetch } => {
                self.set_host_clipboard(HostClipboard { clip, fetch });
            }
            CompositorCommand::ReadSelection {
                offer_id,
                mime,
                fd,
                found,
            } => {
                if self.owned_clipboard_offer == Some(offer_id) {
                    let _ = found.send(true);
                    self.request_owned_clipboard(mime, fd);
                } else if let Some(drag) = self
                    .outgoing_drag
                    .as_ref()
                    .filter(|d| d.offer_id == offer_id)
                {
                    let _ = found.send(true);
                    match &drag.data {
                        DragData::Source(source) => source.send(&mime, fd),
                        DragData::X11(requests) => {
                            let _ = requests.send((mime, fd));
                        }
                    }
                    let _ = self.display_handle.flush_clients();
                } else {
                    let _ = found.send(false);
                }
            }
            CompositorCommand::SetPrimarySelectionText { text } => {
                if self.primary_owner == SelectionOwner::RemoteHost
                    && self.primary_text.as_deref() == Some(text.as_str())
                {
                    return;
                }
                self.primary_owner = SelectionOwner::RemoteHost;
                self.primary_text = Some(text);
                let mimes = text_selection_mimes();
                set_primary_selection(&self.display_handle, &self.seat, mimes.clone(), ());
                if let Some(xwm) = self.xwm.as_mut() {
                    let _ = xwm.new_selection(SelectionTarget::Primary, Some(mimes));
                }
            }
            CompositorCommand::LaunchApp {
                launch_id,
                name,
                exec,
            } => self.launch_app(launch_id, name, exec),
            CompositorCommand::TerminateApp { launch_id, force } => {
                if launch_id >= WINDOW_LAUNCH_ID_BASE {
                    let wid = launch_id & !WINDOW_LAUNCH_ID_BASE;
                    if let Some(tracked) = self.windows.get(&wid) {
                        if let Some(toplevel) = tracked.window.toplevel() {
                            toplevel.send_close();
                        }
                    } else if let Some(xwin) = self.x11_windows.get(&wid) {
                        let _ = xwin.surface.close();
                    }
                } else if let Some(app) = self.launched_apps.get(&launch_id) {
                    if !matches!(app.state, LaunchState::Exited(_)) && app.pgid > 0 {
                        let sig = if force { libc::SIGKILL } else { libc::SIGTERM };
                        unsafe {
                            libc::kill(-app.pgid, sig);
                        }
                    }
                }
            }
            CompositorCommand::AppExited { launch_id, code } => self.app_exited(launch_id, code),
            CompositorCommand::Snapshot { sync_id, reply } => {
                // The marker goes out on the shared event stream at the exact point the
                // snapshot is taken, so the requesting connection can tell which streamed
                // events are older than the snapshot.
                let events = self.snapshot_events();
                let _ = self
                    .event_tx
                    .send(CompositorEvent::SnapshotTaken { sync_id });
                let _ = reply.send(events);
            }
            CompositorCommand::SnapshotWindow { window_id, reply } => {
                let _ = reply.send(self.window_snapshot_events(window_id));
            }
            CompositorCommand::NotificationClicked {
                pid,
                default_action,
                local_token,
                reply,
            } => {
                let token = self.begin_notification_click(pid, default_action, local_token);
                let _ = reply.send(token);
            }
            CompositorCommand::NotificationActionDelivered { session_token } => {
                self.schedule_click_fallback(session_token);
            }
            CompositorCommand::ReleaseInput => {
                self.release_all_tablets_and_tools(serial, time_ms);
                if let Some(pointer) = self.seat.get_pointer() {
                    let held: Vec<u32> = self.pressed_buttons.drain().collect();
                    for button in held {
                        pointer.button(
                            self,
                            &ButtonEvent {
                                button,
                                state: smithay::backend::input::ButtonState::Released,
                                serial,
                                time: InputTime::from_millis(time_ms),
                            },
                        );
                    }
                    pointer.frame(self);
                }
                if let Some(keyboard) = self.seat.get_keyboard() {
                    clear_keyboard_focus_and_keys(self, &keyboard, serial, time_ms);
                }
            }
        }
    }

    /// Events that re-create and paint a single announced toplevel window (Wayland or
    /// X11) and any open popups attached to it, used when a client reattaches a detached
    /// window.
    fn window_snapshot_events(&self, window_id: WindowId) -> Vec<CompositorEvent> {
        let mut events = Vec::new();
        if let Some(tracked) = self.windows.get(&window_id) {
            if tracked.announced {
                events.push(CompositorEvent::WindowCreated {
                    window_id: tracked.window_id,
                    title: tracked.last_title.clone(),
                    app_id: tracked.last_app_id.clone(),
                    width: tracked.last_width,
                    height: tracked.last_height,
                });
                events.push(CompositorEvent::SetDecorationMode {
                    window_id: tracked.window_id,
                    server_side: tracked.server_side_decoration,
                });
                if tracked.dialog_of.parent_id.is_some() || tracked.dialog_of.modal {
                    events.push(CompositorEvent::WindowParent {
                        window_id: tracked.window_id,
                        parent_id: tracked.dialog_of.parent_id,
                        modal: tracked.dialog_of.modal,
                    });
                }
                if let Some(frame) = &tracked.latest_bgra {
                    events.push(CompositorEvent::FrameCommitted {
                        window_id: tracked.window_id,
                        width: frame.width,
                        height: frame.height,
                        logical_width: frame.logical_width,
                        logical_height: frame.logical_height,
                        geometry: frame.geometry,
                        input_bounds: frame.input_bounds,
                        pixels: frame.pixels.clone(),
                        damage: FrameDamage::Full,
                    });
                }
                for popup in self.popup_windows.values() {
                    if popup.announced && popup.parent_id == window_id {
                        if let Some(frame) = &popup.latest_bgra {
                            events.push(CompositorEvent::PopupCreated {
                                window_id: popup.window_id,
                                parent_id: popup.parent_id,
                                x: popup.geo.loc.x,
                                y: popup.geo.loc.y,
                                width: frame.logical_width,
                                height: frame.logical_height,
                            });
                            events.push(CompositorEvent::PopupFrame {
                                window_id: popup.window_id,
                                width: frame.width,
                                height: frame.height,
                                logical_width: frame.logical_width,
                                logical_height: frame.logical_height,
                                geometry: frame.geometry,
                                input_bounds: frame.input_bounds,
                                bgra: (*frame.pixels.to_cpu_bgra()).clone(),
                            });
                        }
                    }
                }
            }
        } else if let Some(xwin) = self.x11_windows.get(&window_id) {
            if xwin.announced {
                events.push(CompositorEvent::WindowCreated {
                    window_id: xwin.window_id,
                    title: xwin.last_title.clone(),
                    app_id: xwin.last_app_id.clone(),
                    width: xwin.last_width,
                    height: xwin.last_height,
                });
                events.push(CompositorEvent::SetDecorationMode {
                    window_id: xwin.window_id,
                    server_side: xwin.server_side_decoration,
                });
                if xwin.dialog_of.parent_id.is_some() || xwin.dialog_of.modal {
                    events.push(CompositorEvent::WindowParent {
                        window_id: xwin.window_id,
                        parent_id: xwin.dialog_of.parent_id,
                        modal: xwin.dialog_of.modal,
                    });
                }
                if let Some(frame) = &xwin.latest_bgra {
                    events.push(CompositorEvent::FrameCommitted {
                        window_id: xwin.window_id,
                        width: frame.width,
                        height: frame.height,
                        logical_width: frame.logical_width,
                        logical_height: frame.logical_height,
                        geometry: frame.geometry,
                        input_bounds: frame.input_bounds,
                        pixels: frame.pixels.clone(),
                        damage: FrameDamage::Full,
                    });
                }
                for xpop in self.x11_popups.values() {
                    if xpop.announced && xpop.parent_id == window_id {
                        if let Some(frame) = &xpop.latest_bgra {
                            events.push(CompositorEvent::PopupCreated {
                                window_id: xpop.window_id,
                                parent_id: xpop.parent_id,
                                x: xpop.rel_pos.0,
                                y: xpop.rel_pos.1,
                                width: frame.logical_width,
                                height: frame.logical_height,
                            });
                            events.push(CompositorEvent::PopupFrame {
                                window_id: xpop.window_id,
                                width: frame.width,
                                height: frame.height,
                                logical_width: frame.logical_width,
                                logical_height: frame.logical_height,
                                geometry: frame.geometry,
                                input_bounds: frame.input_bounds,
                                bgra: (*frame.pixels.to_cpu_bgra()).clone(),
                            });
                        }
                    }
                }
            }
        }
        events
    }

    /// Events that bring a freshly connected (or resyncing) client up to date: every
    /// running app and window entry, and every announced window and popup with its
    /// decoration mode and latest frame.
    fn snapshot_events(&self) -> Vec<CompositorEvent> {
        let mut events = Vec::new();
        for app in self.launched_apps.values() {
            if !matches!(app.state, LaunchState::Exited(_)) {
                events.push(CompositorEvent::AppState {
                    launch_id: app.launch_id,
                    name: app.name.clone(),
                    state: app.state,
                });
                if let Some(window_id) = app.linked_window_id {
                    events.push(CompositorEvent::AppWindow {
                        launch_id: app.launch_id,
                        window_id,
                    });
                }
            }
        }
        for tracked in self.windows.values() {
            if tracked.announced && tracked.has_window_entry {
                let win_name = if !tracked.last_title.is_empty() {
                    tracked.last_title.clone()
                } else if !tracked.last_app_id.is_empty() {
                    tracked.last_app_id.clone()
                } else {
                    format!("Window #{}", tracked.window_id)
                };
                events.push(CompositorEvent::AppState {
                    launch_id: WINDOW_LAUNCH_ID_BASE | tracked.window_id,
                    name: win_name,
                    state: LaunchState::Running,
                });
            }
        }
        for tracked in self.windows.values() {
            if tracked.announced {
                events.push(CompositorEvent::WindowCreated {
                    window_id: tracked.window_id,
                    title: tracked.last_title.clone(),
                    app_id: tracked.last_app_id.clone(),
                    width: tracked.last_width,
                    height: tracked.last_height,
                });
                events.push(CompositorEvent::SetDecorationMode {
                    window_id: tracked.window_id,
                    server_side: tracked.server_side_decoration,
                });
                if let Some(frame) = &tracked.latest_bgra {
                    events.push(CompositorEvent::FrameCommitted {
                        window_id: tracked.window_id,
                        width: frame.width,
                        height: frame.height,
                        logical_width: frame.logical_width,
                        logical_height: frame.logical_height,
                        geometry: frame.geometry,
                        input_bounds: frame.input_bounds,
                        pixels: frame.pixels.clone(),
                        damage: FrameDamage::Full,
                    });
                }
            }
        }
        for popup in self.popup_windows.values() {
            if popup.announced {
                if let Some(frame) = &popup.latest_bgra {
                    events.push(CompositorEvent::PopupCreated {
                        window_id: popup.window_id,
                        parent_id: popup.parent_id,
                        x: popup.geo.loc.x,
                        y: popup.geo.loc.y,
                        width: frame.logical_width,
                        height: frame.logical_height,
                    });
                    events.push(CompositorEvent::PopupFrame {
                        window_id: popup.window_id,
                        width: frame.width,
                        height: frame.height,
                        logical_width: frame.logical_width,
                        logical_height: frame.logical_height,
                        geometry: frame.geometry,
                        input_bounds: frame.input_bounds,
                        bgra: (*frame.pixels.to_cpu_bgra()).clone(),
                    });
                }
            }
        }
        for xwin in self.x11_windows.values() {
            if xwin.announced {
                if xwin.has_window_entry {
                    let win_name = if !xwin.last_title.is_empty() {
                        xwin.last_title.clone()
                    } else if !xwin.last_app_id.is_empty() {
                        xwin.last_app_id.clone()
                    } else {
                        format!("X11 Window #{}", xwin.window_id)
                    };
                    events.push(CompositorEvent::AppState {
                        launch_id: WINDOW_LAUNCH_ID_BASE | xwin.window_id,
                        name: win_name,
                        state: LaunchState::Running,
                    });
                }
                events.push(CompositorEvent::WindowCreated {
                    window_id: xwin.window_id,
                    title: xwin.last_title.clone(),
                    app_id: xwin.last_app_id.clone(),
                    width: xwin.last_width,
                    height: xwin.last_height,
                });
                events.push(CompositorEvent::SetDecorationMode {
                    window_id: xwin.window_id,
                    server_side: xwin.server_side_decoration,
                });
                if let Some(frame) = &xwin.latest_bgra {
                    events.push(CompositorEvent::FrameCommitted {
                        window_id: xwin.window_id,
                        width: frame.width,
                        height: frame.height,
                        logical_width: frame.logical_width,
                        logical_height: frame.logical_height,
                        geometry: frame.geometry,
                        input_bounds: frame.input_bounds,
                        pixels: frame.pixels.clone(),
                        damage: FrameDamage::Full,
                    });
                }
            }
        }
        for xpop in self.x11_popups.values() {
            if xpop.announced {
                if let Some(frame) = &xpop.latest_bgra {
                    events.push(CompositorEvent::PopupCreated {
                        window_id: xpop.window_id,
                        parent_id: xpop.parent_id,
                        x: xpop.rel_pos.0,
                        y: xpop.rel_pos.1,
                        width: frame.logical_width,
                        height: frame.logical_height,
                    });
                    events.push(CompositorEvent::PopupFrame {
                        window_id: xpop.window_id,
                        width: frame.width,
                        height: frame.height,
                        logical_width: frame.logical_width,
                        logical_height: frame.logical_height,
                        geometry: frame.geometry,
                        input_bounds: frame.input_bounds,
                        bgra: (*frame.pixels.to_cpu_bgra()).clone(),
                    });
                }
            }
        }
        // After every window is announced, so each parent already exists on the client.
        // Plain windows too: a resyncing client may have missed the message that unlinked
        // one.
        let dialogs = self
            .windows
            .values()
            .filter(|t| t.announced)
            .map(|t| (t.window_id, t.dialog_of))
            .chain(
                self.x11_windows
                    .values()
                    .filter(|x| x.announced)
                    .map(|x| (x.window_id, x.dialog_of)),
            );
        for (window_id, dialog_of) in dialogs {
            events.push(CompositorEvent::WindowParent {
                window_id,
                parent_id: dialog_of.parent_id,
                modal: dialog_of.modal,
            });
        }
        events
    }

    /// The current dialog relationship of toplevel `window_id`, Wayland or X11.
    fn current_dialog_of(&self, window_id: WindowId) -> Option<DialogOf> {
        let dialog_of = if let Some(tracked) = self.windows.get(&window_id) {
            let toplevel = tracked.window.toplevel()?;
            let parent_id = toplevel
                .parent()
                .and_then(|p| self.surface_to_window.get(&p.id()).copied())
                .filter(|pid| self.windows.contains_key(pid));
            let modal = with_states(toplevel.wl_surface(), |states| {
                states
                    .data_map
                    .get::<XdgToplevelSurfaceData>()
                    .and_then(|d| d.lock().ok())
                    .is_some_and(|d| d.dialog_hint == ToplevelDialogHint::Modal)
            });
            DialogOf { parent_id, modal }
        } else {
            let xwin = self.x11_windows.get(&window_id)?;
            let parent_id = xwin
                .surface
                .is_transient_for()
                .and_then(|w| self.x11_id_by_win.get(&w).copied())
                .filter(|pid| self.x11_windows.contains_key(pid));
            // Smithay never records `_NET_WM_STATE_MODAL` (its `is_popup` is always
            // false), so modality is what the window asked for when it was mapped.
            DialogOf {
                parent_id,
                modal: xwin.modal_at_map,
            }
        };
        // A window can't be its own dialog.
        Some(DialogOf {
            parent_id: dialog_of.parent_id.filter(|&p| p != window_id),
            ..dialog_of
        })
    }

    /// Re-check every toplevel's dialog relationship, after a toplevel appeared or went
    /// away: dialogs of a parent that wasn't tracked yet get linked to it, and dialogs of a
    /// parent that is gone are unlinked.
    fn resync_dialogs(&mut self) {
        let ids: Vec<WindowId> = self
            .windows
            .keys()
            .chain(self.x11_windows.keys())
            .copied()
            .collect();
        for window_id in ids {
            self.sync_dialog_of(window_id);
        }
    }

    /// Tell clients about toplevel `window_id`'s dialog relationship if it changed since
    /// they last heard. Before the window is announced this does nothing; announcing calls
    /// it again.
    fn sync_dialog_of(&mut self, window_id: WindowId) {
        let Some(current) = self.current_dialog_of(window_id) else {
            return;
        };
        let (announced, last) = if let Some(t) = self.windows.get_mut(&window_id) {
            (t.announced, &mut t.dialog_of)
        } else if let Some(x) = self.x11_windows.get_mut(&window_id) {
            (x.announced, &mut x.dialog_of)
        } else {
            return;
        };
        if !announced || *last == current {
            return;
        }
        *last = current;
        debug!(window_id, ?current, "toplevel dialog relationship changed");
        let _ = self.event_tx.send(CompositorEvent::WindowParent {
            window_id,
            parent_id: current.parent_id,
            modal: current.modal,
        });
    }

    /// Launch the initial command once XWayland has settled and the session is ready.
    fn maybe_launch_initial_command(&mut self) {
        if self.initial_x11_settled
            && self.initial_session_ready
            && !self.pending_initial_command.is_empty()
        {
            let cmd = std::mem::take(&mut self.pending_initial_command);
            spawn_gui_command(&self.socket_name, &cmd);
        }
    }

    /// The buffered surfaces of the tree under `root` as `CompositeSignature::surfaces`.
    fn tree_buffer_signature(&self, root: &WlSurface) -> Vec<SurfaceSignature> {
        let mut out = Vec::new();
        with_surface_tree_downward(
            root,
            (0, 0),
            |surf, states, (ox, oy)| {
                let (nx, ny) = if surf == root {
                    (*ox, *oy)
                } else {
                    let mut sub_state = states.cached_state.get::<SubsurfaceCachedState>();
                    let loc = sub_state.current().location;
                    (ox + loc.x, oy + loc.y)
                };
                let id = surf.id();
                if let Some((sw, sh, _)) = self.surface_buffers.get(&id) {
                    let (log_w, log_h) = surface_logical_size_from_states(states, *sw, *sh);
                    let gen = self.surface_buffer_gens.get(&id).copied().unwrap_or(0);
                    out.push(SurfaceSignature {
                        id,
                        gen,
                        buffer_size: (*sw, *sh),
                        logical_size: (log_w, log_h),
                        pos: (nx, ny),
                    });
                }
                TraversalAction::DoChildren((nx, ny))
            },
            |_, _, _| {},
            |_, _, _| true,
        );
        out
    }

    /// Composite surface frames, bottom to top, onto a transparent `width`x`height` frame:
    /// on the GPU when any frame is in VRAM, otherwise on the CPU.
    fn composite_layers(
        &mut self,
        width: u32,
        height: u32,
        layers: &[CompositeLayer],
    ) -> FramePixels {
        // A tree of only CPU frames is blended where it already is.
        let any_in_vram = layers
            .iter()
            .any(|(pixels, ..)| matches!(pixels, FramePixels::Gpu(_)));
        if let Some(gpu) = self.gpu.as_mut().filter(|_| any_in_vram) {
            if let Some(handle) = gpu.composite(width, height, layers) {
                self.ensure_gpu_trim_timer();
                return FramePixels::Gpu(handle);
            }
        }

        let mut buf = vec![0u8; (width * height * 4) as usize];
        for (pixels, sw, sh, dst) in layers {
            let srgba = pixels.to_cpu_bgra();
            let (dst_w, dst_h) = (dst.size.w as u32, dst.size.h as u32);
            if dst_w == *sw && dst_h == *sh {
                blit_rgba_over(
                    &mut buf, width, height, &srgba, *sw, *sh, dst.loc.x, dst.loc.y,
                );
            } else {
                blit_rgba_over_scaled(
                    &mut buf, width, height, &srgba, *sw, *sh, dst.loc.x, dst.loc.y, dst_w, dst_h,
                );
            }
        }
        FramePixels::Cpu(Arc::new(buf))
    }

    /// Recomposite every Wayland window and popup, e.g. after a setting that changes how
    /// frames are built.
    fn recomposite_all(&mut self) {
        let windows: Vec<(WindowId, WlSurface)> = self
            .windows
            .iter()
            .filter_map(|(id, t)| Some((*id, t.window.toplevel()?.wl_surface().clone())))
            .collect();
        for (window_id, root_surface) in windows {
            self.recomposite_window(window_id, &root_surface);
        }
        let popups: Vec<WindowId> = self.popup_windows.keys().copied().collect();
        for window_id in popups {
            self.recomposite_popup(window_id);
        }
    }

    /// Box-downscale a `src_size` frame to `out` pixels, on the GPU if the frame is in VRAM.
    /// `prev` is the previous frame at `out` size and `damage` (in `out` pixels) what changed
    /// since it; on the CPU only that is filtered again.
    fn downscale_frame(
        &mut self,
        frame: &FramePixels,
        src_size: (u32, u32),
        out: (u32, u32),
        prev: Option<&FramePixels>,
        damage: &FrameDamage,
    ) -> FramePixels {
        if let (FramePixels::Gpu(handle), Some(gpu)) = (frame, self.gpu.as_mut()) {
            if let Some(scaled) = gpu.downscale(handle, out.0, out.1) {
                return FramePixels::Gpu(scaled);
            }
            debug!(
                ?src_size,
                ?out,
                "GPU downscale unavailable; downscaling on the CPU"
            );
        }
        let src = frame.to_cpu_bgra();
        let len = (out.0 * out.1 * 4) as usize;
        if src.len() < (src_size.0 * src_size.1 * 4) as usize {
            warn!(?src_size, bytes = src.len(), "frame too short to downscale");
            return FramePixels::Cpu(Arc::new(vec![0u8; len]));
        }

        // Reuse a pooled buffer nothing else holds any more.
        let free = self
            .downscale_pool
            .iter()
            .position(|b| Arc::strong_count(b) == 1 && b.len() == len);
        let mut buf = free
            .and_then(|i| Arc::try_unwrap(self.downscale_pool.swap_remove(i)).ok())
            .unwrap_or_else(|| vec![0u8; len]);

        match (prev, damage) {
            (Some(FramePixels::Cpu(prev)), FrameDamage::Rects(rects)) if prev.len() == len => {
                buf.copy_from_slice(prev);
                self.downscaler
                    .downscale_rects(&src, src_size, &mut buf, out, rects);
            }
            _ => self.downscaler.downscale(&src, src_size, &mut buf, out),
        }

        let buf = Arc::new(buf);
        self.downscale_pool.push(Arc::clone(&buf));
        if self.downscale_pool.len() > DOWNSCALE_POOL_SIZE {
            self.downscale_pool.remove(0);
        }
        FramePixels::Cpu(buf)
    }

    fn recomposite_window(&mut self, window_id: WindowId, root_surface: &WlSurface) {
        let root_id = root_surface.id();
        let Some((surf_w, surf_h, _)) = self.surface_buffers.get(&root_id) else {
            return;
        };
        let surf_w = *surf_w;
        let surf_h = *surf_h;
        let (root_log_w, root_log_h) = surface_logical_size(root_surface, surf_w, surf_h);
        let root_sx = surf_w as f64 / root_log_w as f64;
        let root_sy = surf_h as f64 / root_log_h as f64;

        let (title, app_id) = with_states(root_surface, |states| {
            let guard = states
                .data_map
                .get::<XdgToplevelSurfaceData>()
                .and_then(|d| d.lock().ok());
            match guard {
                Some(data) => (
                    data.title.clone().unwrap_or_default(),
                    data.app_id.clone().unwrap_or_default(),
                ),
                None => (String::new(), String::new()),
            }
        });

        let xdg_geo = with_states(root_surface, |states| {
            states
                .cached_state
                .get::<SurfaceCachedState>()
                .current()
                .geometry
        });
        // Stream the whole surface, drop shadow included, and tell the client where the
        // window sits inside it so its own compositor sees the same window geometry.
        let geometry = clamp_window_geometry(xdg_geo, root_log_w, root_log_h);
        let input_bounds = self.tree_input_bounds(root_surface, root_log_w, root_log_h);
        let (win_log_w, win_log_h) = (geometry.width, geometry.height);

        let mut sub_info = Vec::new();
        let mut has_subsurfaces = false;
        // Whether some subsurface renders at another scale than the root surface (Firefox:
        // an integer-scale root surface for the shadow, fractional-scale content on top).
        let mut mixed_scale = false;
        with_surface_tree_downward(
            root_surface,
            (0, 0),
            |surf, states, (ox, oy)| {
                let (nx, ny) = if surf == root_surface {
                    (*ox, *oy)
                } else {
                    let mut sub_state = states.cached_state.get::<SubsurfaceCachedState>();
                    let loc = sub_state.current().location;
                    (ox + loc.x, oy + loc.y)
                };
                if let Some((sw, sh, _)) = self.surface_buffers.get(&surf.id()) {
                    let dst_x = (nx as f64 * root_sx).round() as i32;
                    let dst_y = (ny as f64 * root_sy).round() as i32;
                    if surf != root_surface {
                        has_subsurfaces = true;
                        let (log_w, log_h) = surface_logical_size_from_states(states, *sw, *sh);
                        let sub_sx = *sw as f64 / log_w as f64;
                        let sub_sy = *sh as f64 / log_h as f64;
                        if (sub_sx - root_sx).abs() > 0.01 || (sub_sy - root_sy).abs() > 0.01 {
                            mixed_scale = true;
                        }
                    }
                    sub_info.push((surf == root_surface, *sw, *sh, dst_x, dst_y));
                }
                TraversalAction::DoChildren((nx, ny))
            },
            |_, _, _| {},
            |_, _, _| true,
        );

        // Surfaces at mixed scales are composited at the client's display scale, so each
        // is resampled at most once: the client shows the frame at that scale. Otherwise
        // the root's own scale needs no resampling at all.
        let (comp_sx, comp_sy) = if mixed_scale {
            let scale = self
                .windows
                .get(&window_id)
                .map(|w| w.scale_factor)
                .unwrap_or(self.display_scale);
            (scale, scale)
        } else {
            (root_sx, root_sy)
        };
        let (win_phys_w, win_phys_h) = if mixed_scale {
            (
                ((root_log_w as f64 * comp_sx).round() as u32).max(1),
                ((root_log_h as f64 * comp_sy).round() as u32).max(1),
            )
        } else {
            (surf_w, surf_h)
        };

        // An app rendering above its window's display scale (an integer-scale app on a
        // fractional-scale display) is downscaled to that scale here: the client would scale
        // it down anyway, after it crossed the network.
        let downscale_to = if self.downscale_hidpi && !mixed_scale {
            let display_scale = self
                .windows
                .get(&window_id)
                .map(|w| w.scale_factor)
                .unwrap_or(self.display_scale);
            downscale_target(
                (root_log_w, root_log_h),
                (surf_w, surf_h),
                root_sx.min(root_sy),
                display_scale,
            )
        } else {
            None
        };
        let (frame_w, frame_h) = downscale_to.unwrap_or((win_phys_w, win_phys_h));

        let sig = CompositeSignature {
            surfaces: self.tree_buffer_signature(root_surface),
            scale_bits: match downscale_to {
                Some((w, h)) => (
                    (f64::from(w) / f64::from(root_log_w)).to_bits(),
                    (f64::from(h) / f64::from(root_log_h)).to_bits(),
                ),
                None => (comp_sx.to_bits(), comp_sy.to_bits()),
            },
            geometry,
            input_bounds,
        };
        let Some(tracked) = self.windows.get_mut(&window_id) else {
            return;
        };
        if tracked.last_composite_sig.as_ref() == Some(&sig) {
            return;
        }
        let prev_sig = tracked.last_composite_sig.replace(sig.clone());
        let announced = tracked.announced;

        // Each buffered surface, bottom to top, with its destination rectangle.
        let mut layers: Vec<(ObjectId, CompositeLayer)> = Vec::new();
        with_surface_tree_downward(
            root_surface,
            (0, 0),
            |surf, states, (ox, oy)| {
                let (nx, ny) = if surf == root_surface {
                    (*ox, *oy)
                } else {
                    let mut sub_state = states.cached_state.get::<SubsurfaceCachedState>();
                    let loc = sub_state.current().location;
                    (ox + loc.x, oy + loc.y)
                };
                if let Some((sw, sh, spixels)) = self.surface_buffers.get(&surf.id()) {
                    let (sub_log_w, sub_log_h) = surface_logical_size_from_states(states, *sw, *sh);
                    let dst_x = (nx as f64 * comp_sx).round() as i32;
                    let dst_y = (ny as f64 * comp_sy).round() as i32;
                    let (dst_w, dst_h) = if surf == root_surface {
                        (win_phys_w, win_phys_h)
                    } else {
                        (
                            ((sub_log_w as f64 * comp_sx).round() as u32).max(1),
                            ((sub_log_h as f64 * comp_sy).round() as u32).max(1),
                        )
                    };
                    let dst =
                        Rectangle::new((dst_x, dst_y).into(), (dst_w as i32, dst_h as i32).into());
                    layers.push((surf.id(), (spixels.clone(), *sw, *sh, dst)));
                }
                TraversalAction::DoChildren((nx, ny))
            },
            |_, _, _| {},
            |_, _, _| true,
        );

        // What changed since the last composite: the surfaces' own damage when they kept their
        // places, otherwise everything.
        let same_layout = prev_sig.as_ref().is_some_and(|prev| prev.same_layout(&sig));
        let mut damage = if same_layout {
            FrameDamage::empty()
        } else {
            FrameDamage::Full
        };
        for (id, (_, sw, sh, dst)) in &layers {
            let surface_damage = self.take_surface_damage(id);
            if same_layout {
                damage.merge(surface_damage.placed(*sw, *sh, *dst));
            }
        }
        if downscale_to.is_some() && damage != FrameDamage::Full {
            let out = DamageRect::from_size((frame_w as i32, frame_h as i32).into());
            damage = damage.placed(win_phys_w, win_phys_h, out);
        }

        // The client attached new buffers without damaging anything: nothing to send.
        let metadata_unchanged = prev_sig
            .as_ref()
            .is_some_and(|prev| prev.same_metadata(&sig));
        if damage.is_empty() && announced && metadata_unchanged {
            if !has_subsurfaces && downscale_to.is_none() {
                // Drop the old buffer for the identical new one, so it can be reused.
                let pixels = self.surface_buffers.get(&root_id).unwrap().2.clone();
                if let Some(frame) = self
                    .windows
                    .get_mut(&window_id)
                    .and_then(|t| t.latest_bgra.as_mut())
                {
                    frame.pixels = pixels;
                }
            }
            return;
        }

        let composite: FramePixels = if !has_subsurfaces {
            // Zero-copy fast path for single-surface windows (both VRAM Dmabuf and SHM).
            self.surface_buffers.get(&root_id).unwrap().2.clone()
        } else {
            let layers: Vec<CompositeLayer> = layers.into_iter().map(|(_, layer)| layer).collect();
            self.composite_layers(win_phys_w, win_phys_h, &layers)
        };
        let in_vram = matches!(composite, FramePixels::Gpu(_));
        let composite = match downscale_to {
            Some(out) => {
                let prev = self
                    .windows
                    .get(&window_id)
                    .and_then(|t| t.latest_bgra.as_ref())
                    .filter(|f| (f.width, f.height) == out)
                    .map(|f| f.pixels.clone());
                self.downscale_frame(
                    &composite,
                    (win_phys_w, win_phys_h),
                    out,
                    prev.as_ref(),
                    &damage,
                )
            }
            None => composite,
        };

        let Some(tracked) = self.windows.get_mut(&window_id) else {
            return;
        };
        if tracked.downscaled_to != downscale_to {
            debug!(
                window_id,
                rendered = ?(win_phys_w, win_phys_h),
                streamed = ?(frame_w, frame_h),
                logical = ?(root_log_w, root_log_h),
                display_scale = tracked.scale_factor,
                in_vram,
                "window frame downscaling changed"
            );
            tracked.downscaled_to = downscale_to;
        }
        if sub_info != tracked.last_sub_info {
            debug!(
                window_id,
                win_phys_w,
                win_phys_h,
                win_log_w,
                win_log_h,
                ?geometry,
                ?sub_info,
                "window surface tree changed"
            );
            tracked.last_sub_info = sub_info;
        }

        let new_frame = CachedFrame {
            width: frame_w,
            height: frame_h,
            logical_width: root_log_w,
            logical_height: root_log_h,
            geometry,
            input_bounds,
            pixels: composite,
        };

        if tracked.latest_bgra.as_ref() == Some(&new_frame) {
            return;
        }

        let announcing = !tracked.announced && win_log_w > 0 && win_log_h > 0;
        if announcing {
            tracked.announced = true;
            tracked.last_width = win_log_w;
            tracked.last_height = win_log_h;
            tracked.last_title = title.clone();
            tracked.last_app_id = app_id.clone();
            let _ = self.event_tx.send(CompositorEvent::WindowCreated {
                window_id,
                title: title.clone(),
                app_id: app_id.clone(),
                width: win_log_w,
                height: win_log_h,
            });
            let _ = self.event_tx.send(CompositorEvent::SetDecorationMode {
                window_id,
                server_side: tracked.server_side_decoration,
            });
            let client_pid = root_surface
                .client()
                .and_then(|c| c.get_credentials(&self.display_handle).ok())
                .map(|creds| creds.pid);
            let claimed = claim_launch_for_window(&mut self.launched_apps, client_pid, window_id);
            if let Some((launch_id, name)) = claimed {
                let _ = self.event_tx.send(CompositorEvent::AppState {
                    launch_id,
                    name,
                    state: LaunchState::Running,
                });
                let _ = self.event_tx.send(CompositorEvent::AppWindow {
                    launch_id,
                    window_id,
                });
            } else {
                tracked.has_window_entry = true;
                let win_name = if !title.is_empty() {
                    title
                } else if !app_id.is_empty() {
                    app_id
                } else {
                    format!("Window #{window_id}")
                };
                let _ = self.event_tx.send(CompositorEvent::AppState {
                    launch_id: WINDOW_LAUNCH_ID_BASE | window_id,
                    name: win_name,
                    state: LaunchState::Running,
                });
            }
        } else if win_log_w != tracked.last_width || win_log_h != tracked.last_height {
            tracked.last_width = win_log_w;
            tracked.last_height = win_log_h;
            let _ = self.event_tx.send(CompositorEvent::WindowConfigured {
                window_id,
                width: win_log_w,
                height: win_log_h,
                scale_factor: tracked.scale_factor,
            });
        }

        tracked.latest_bgra = Some(new_frame.clone());
        let _ = self.event_tx.send(CompositorEvent::FrameCommitted {
            window_id,
            width: new_frame.width,
            height: new_frame.height,
            logical_width: new_frame.logical_width,
            logical_height: new_frame.logical_height,
            geometry: new_frame.geometry,
            input_bounds: new_frame.input_bounds,
            pixels: new_frame.pixels,
            damage,
        });
        if announcing {
            self.sync_dialog_of(window_id);
        }
    }

    fn recomposite_popup(&mut self, window_id: WindowId) {
        let Some(popup) = self.popup_windows.get(&window_id) else {
            return;
        };
        let root_surface = popup.surface.wl_surface().clone();
        let root_id = root_surface.id();
        let Some((surf_w, surf_h, _)) = self.surface_buffers.get(&root_id) else {
            return;
        };
        let surf_w = *surf_w;
        let surf_h = *surf_h;
        let (root_log_w, root_log_h) = surface_logical_size(&root_surface, surf_w, surf_h);
        let root_sx = surf_w as f64 / root_log_w as f64;
        let root_sy = surf_h as f64 / root_log_h as f64;

        let acked_geo = with_states(&root_surface, |states| {
            states
                .data_map
                .get::<XdgPopupSurfaceData>()
                .and_then(|d| d.lock().ok())
                .and_then(|attr| attr.last_acked.as_ref().map(|c| c.state.geometry))
        });

        let xdg_geo = with_states(&root_surface, |states| {
            states
                .cached_state
                .get::<SurfaceCachedState>()
                .current()
                .geometry
        });
        // Like toplevels, stream the whole popup surface (popovers draw their own shadow)
        // along with where the popup's window rectangle sits inside it.
        let geometry = clamp_window_geometry(xdg_geo, root_log_w, root_log_h);
        let input_bounds = self.tree_input_bounds(&root_surface, root_log_w, root_log_h);
        let (pop_log_w, pop_log_h) = (geometry.width, geometry.height);
        let (pop_phys_w, pop_phys_h) = (surf_w, surf_h);
        // Downscaled like its toplevel (see `recomposite_window`).
        let downscale_to = if self.downscale_hidpi {
            downscale_target(
                (root_log_w, root_log_h),
                (surf_w, surf_h),
                root_sx.min(root_sy),
                self.window_scale_for_surface(&root_surface),
            )
        } else {
            None
        };
        let (frame_w, frame_h) = downscale_to.unwrap_or((pop_phys_w, pop_phys_h));

        let sig = CompositeSignature {
            surfaces: self.tree_buffer_signature(&root_surface),
            scale_bits: match downscale_to {
                Some((w, h)) => (
                    (f64::from(w) / f64::from(root_log_w)).to_bits(),
                    (f64::from(h) / f64::from(root_log_h)).to_bits(),
                ),
                None => (root_sx.to_bits(), root_sy.to_bits()),
            },
            geometry,
            input_bounds,
        };
        if let Some(popup) = self.popup_windows.get_mut(&window_id) {
            if let Some(g) = acked_geo {
                if g.size.w > 0 && g.size.h > 0 {
                    popup.geo = g;
                }
            }
            if popup.last_composite_sig.as_ref() == Some(&sig) {
                return;
            }
            popup.last_composite_sig = Some(sig);
        }

        let mut bgra = vec![0u8; (pop_phys_w * pop_phys_h * 4) as usize];
        with_surface_tree_downward(
            &root_surface,
            (0, 0),
            |surf, states, (ox, oy)| {
                let (nx, ny) = if surf == &root_surface {
                    (*ox, *oy)
                } else {
                    let mut sub_state = states.cached_state.get::<SubsurfaceCachedState>();
                    let loc = sub_state.current().location;
                    (ox + loc.x, oy + loc.y)
                };
                if let Some((sw, sh, spixels)) = self.surface_buffers.get(&surf.id()) {
                    let sbgra = spixels.to_cpu_bgra();
                    let (sub_log_w, sub_log_h) = surface_logical_size_from_states(states, *sw, *sh);
                    let dst_x = (nx as f64 * root_sx).round() as i32;
                    let dst_y = (ny as f64 * root_sy).round() as i32;
                    let (dst_w, dst_h) = if surf == &root_surface {
                        (*sw, *sh)
                    } else {
                        (
                            ((sub_log_w as f64 * root_sx).round() as u32).max(1),
                            ((sub_log_h as f64 * root_sy).round() as u32).max(1),
                        )
                    };
                    if dst_w == *sw && dst_h == *sh {
                        blit_rgba_over(
                            &mut bgra, pop_phys_w, pop_phys_h, &sbgra, *sw, *sh, dst_x, dst_y,
                        );
                    } else {
                        blit_rgba_over_scaled(
                            &mut bgra, pop_phys_w, pop_phys_h, &sbgra, *sw, *sh, dst_x, dst_y,
                            dst_w, dst_h,
                        );
                    }
                }
                TraversalAction::DoChildren((nx, ny))
            },
            |_, _, _| {},
            |_, _, _| true,
        );

        if let Some(out) = downscale_to {
            let mut scaled = vec![0u8; (out.0 * out.1 * 4) as usize];
            self.downscaler
                .downscale(&bgra, (pop_phys_w, pop_phys_h), &mut scaled, out);
            bgra = scaled;
        }

        let Some(popup) = self.popup_windows.get_mut(&window_id) else {
            return;
        };

        let bgra_arc = Arc::new(bgra);
        let new_frame = CachedFrame {
            width: frame_w,
            height: frame_h,
            logical_width: root_log_w,
            logical_height: root_log_h,
            geometry,
            input_bounds,
            pixels: FramePixels::Cpu(Arc::clone(&bgra_arc)),
        };

        if popup.latest_bgra.as_ref() == Some(&new_frame) {
            return;
        }

        if !popup.announced {
            popup.announced = true;
            let _ = self.event_tx.send(CompositorEvent::PopupCreated {
                window_id,
                parent_id: popup.parent_id,
                x: popup.geo.loc.x,
                y: popup.geo.loc.y,
                width: pop_log_w,
                height: pop_log_h,
            });
        }

        popup.latest_bgra = Some(new_frame.clone());
        let _ = self.event_tx.send(CompositorEvent::PopupFrame {
            window_id,
            width: new_frame.width,
            height: new_frame.height,
            logical_width: new_frame.logical_width,
            logical_height: new_frame.logical_height,
            geometry: new_frame.geometry,
            input_bounds: new_frame.input_bounds,
            bgra: (*bgra_arc).clone(),
        });
    }
}

impl CompositorHandler for AppState {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor_state
    }

    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        if let Some(state) = client.get_data::<ClientState>() {
            return &state.compositor_state;
        }
        if let Some(state) = client.get_data::<XWaylandClientData>() {
            return &state.compositor_state;
        }
        panic!("unknown Wayland client data type");
    }

    fn new_surface(&mut self, surface: &WlSurface) {
        add_pre_commit_hook::<Self, _>(surface, |state, _dh, surface| {
            state.queue_buffer_readback(surface);
        });
    }

    fn commit(&mut self, surface: &WlSurface) {
        self.popups.commit(surface);

        let state = with_states(surface, |states| {
            let (buffer, damage, scale, transform) = {
                let mut attrs = states
                    .cached_state
                    .get::<smithay::wayland::compositor::SurfaceAttributes>();
                let current = attrs.current();
                let buffer = match current.buffer.take() {
                    Some(smithay::wayland::compositor::BufferAssignment::NewBuffer(buf)) => {
                        Some(buf)
                    }
                    _ => None,
                };
                // Drained on every commit: smithay appends each commit's damage to the
                // current state, which would otherwise grow for the surface's lifetime.
                let damage = std::mem::take(&mut current.damage);
                (
                    buffer,
                    damage,
                    current.buffer_scale,
                    Transform::from(current.buffer_transform),
                )
            };
            let viewport_src = states
                .cached_state
                .get::<ViewportCachedState>()
                .current()
                .src;
            let release_point = states
                .cached_state
                .get::<DrmSyncobjCachedState>()
                .current()
                .release_point
                .take();
            // Always consumed, so a job never outlives the commit it was merged into.
            let readback_job = states
                .cached_state
                .get::<ReadbackJobState>()
                .current()
                .job
                .take();
            (
                buffer,
                damage,
                scale,
                transform,
                viewport_src,
                release_point,
                readback_job,
            )
        });
        let (buffer_opt, damage, scale, transform, viewport_src, release_point, readback_job) =
            state;
        let readback_frame = readback_job.and_then(|id| self.take_readback(surface, id));

        if let Some(buffer) = buffer_opt {
            let (frame, crop): (Option<ImportedFrame>, _) = if let Ok(dmabuf) = get_dmabuf(&buffer)
            {
                // Imported/blitted before this commit was applied (see `queue_buffer_readback`).
                let crop = buffer_crop(viewport_src, dmabuf.size(), scale, transform);
                (readback_frame, crop)
            } else {
                match read_shm_buffer(&buffer) {
                    Some(frame) => {
                        let size = (frame.0 as i32, frame.1 as i32).into();
                        let crop = buffer_crop(viewport_src, size, scale, transform);
                        let (w, h, bgra) = match crop {
                            Some(rect) => crop_frame(&frame, rect),
                            None => frame,
                        };
                        (Some((w, h, FramePixels::Cpu(Arc::new(bgra)))), crop)
                    }
                    None => (None, None),
                }
            };
            match frame {
                Some(frame) => {
                    let (w, h) = (frame.0, frame.1);
                    let view = SurfaceView {
                        frame_size: (w, h),
                        logical_size: surface_logical_size(surface, w, h),
                        buffer_scale: scale,
                        transform,
                        crop,
                    };
                    self.record_surface_damage(surface, &damage, view);
                    self.store_surface_buffer(surface, frame);
                }
                // The stored frame stays behind the client's, which the next commit's
                // damage is relative to.
                None => {
                    self.surface_damage.entry(surface.id()).or_default().pending =
                        FrameDamage::Full;
                }
            }
            release_buffer(buffer, release_point);
        }

        self.surface_contents_updated(surface);
    }

    fn destroyed(&mut self, surface: &WlSurface) {
        self.forget_surface_buffer(&surface.id());
        self.pending_kde_decorations.remove(&surface.id());
        if let Some(jobs) = self.surface_readbacks.remove(&surface.id()) {
            for id in jobs {
                if let Some(mut job) = self.readback_jobs.remove(&id) {
                    if let Some(token) = job.source_token.take() {
                        self.loop_handle.remove(token);
                    }
                }
            }
        }
    }
}

/// The readback job for a commit's new dmabuf, double-buffered with the rest of the surface
/// state. smithay's commit and merge (for synchronized subsurfaces) then decide which job
/// belongs to the buffer that is finally applied.
#[derive(Debug, Default)]
struct ReadbackJobState {
    job: Option<u64>,
}

impl Cacheable for ReadbackJobState {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        Self {
            job: self.job.take(),
        }
    }

    fn merge_into(self, into: &mut Self, _dh: &DisplayHandle) {
        if self.job.is_some() {
            into.job = self.job;
        }
    }
}

/// A client dmabuf imported/blitted before the commit that attached it is applied.
struct ReadbackJob {
    /// The frame, once the GPU blit or readback succeeded.
    frame: Option<ImportedFrame>,
    /// Active calloop source token for the fence/blocker wait, so destroyed or superseded
    /// surfaces cancel pending waits instead of leaking fds and VRAM slots indefinitely.
    source_token: Option<calloop::RegistrationToken>,
}

/// State carried through the stages of one readback.
struct ReadbackContext {
    id: u64,
    dmabuf: Dmabuf,
    crop: Option<Rectangle<f64, smithay::utils::Buffer>>,
    client: Client,
    released: Arc<AtomicBool>,
}

/// Holds a surface commit until its buffer has been read back.
struct ReadbackBlocker(Arc<AtomicBool>);

impl Blocker for ReadbackBlocker {
    fn state(&self) -> BlockerState {
        if self.0.load(Ordering::Acquire) {
            BlockerState::Released
        } else {
            BlockerState::Pending
        }
    }
}

impl AppState {
    /// On `wl_surface.commit` with a new dmabuf: hold the commit, wait for the client's GPU work
    /// (explicit-sync acquire point, else the dmabuf's implicit fences), copy the buffer on the
    /// GPU, and release the commit once the copy lands. Each commit is then applied together with
    /// its own buffer contents, and the event loop never waits on the GPU.
    fn queue_buffer_readback(&mut self, surface: &WlSurface) {
        if self.gpu.is_none() {
            return;
        }
        let Some(client) = surface.client() else {
            return;
        };
        let pending = with_states(surface, |states| {
            let (buffer, scale, transform) = {
                let mut attrs = states
                    .cached_state
                    .get::<smithay::wayland::compositor::SurfaceAttributes>();
                let pending = attrs.pending();
                let Some(smithay::wayland::compositor::BufferAssignment::NewBuffer(buffer)) =
                    pending.buffer.as_ref()
                else {
                    return None;
                };
                (
                    buffer.clone(),
                    pending.buffer_scale,
                    pending.buffer_transform,
                )
            };
            let dmabuf = get_dmabuf(&buffer).ok()?.clone();
            let src = states
                .cached_state
                .get::<ViewportCachedState>()
                .pending()
                .src;
            let crop = buffer_crop(src, dmabuf.size(), scale, transform.into());
            let acquire_point = states
                .cached_state
                .get::<DrmSyncobjCachedState>()
                .pending()
                .acquire_point
                .clone();
            Some((dmabuf, crop, acquire_point))
        });
        let Some((dmabuf, crop, acquire_point)) = pending else {
            return;
        };

        self.next_readback_job += 1;
        let id = self.next_readback_job;
        with_states(surface, |states| {
            states.cached_state.get::<ReadbackJobState>().pending().job = Some(id);
        });
        self.readback_jobs.insert(
            id,
            ReadbackJob {
                frame: None,
                source_token: None,
            },
        );
        self.surface_readbacks
            .entry(surface.id())
            .or_default()
            .push_back(id);
        let released = Arc::new(AtomicBool::new(false));
        add_blocker(surface, ReadbackBlocker(released.clone()));
        let ctx = ReadbackContext {
            id,
            dmabuf: dmabuf.clone(),
            crop,
            client,
            released,
        };

        // Stage 1: wait until the client's rendering into the buffer has finished. Shared so it
        // can still run here if the wait can't be set up.
        let ctx = Rc::new(Cell::new(Some(ctx)));
        let waiting_ctx = Rc::clone(&ctx);
        let waiting = if let Some(acquire_point) = acquire_point {
            // GL doesn't wait on syncobj timelines, so reading before the acquire point signals
            // would copy a half-rendered frame. If it can't be watched, skip this frame.
            let fd = acquire_point
                .eventfd()
                .or_else(|_| acquire_point.export_sync_file().map(Arc::new));
            let inserted = match fd {
                Ok(fd) => self
                    .loop_handle
                    .insert_source(
                        Generic::new(fd, Interest::READ, Mode::OneShot),
                        move |_, _, state| {
                            if let Some(ctx) = waiting_ctx.take() {
                                if let Some(job) = state.readback_jobs.get_mut(&ctx.id) {
                                    job.source_token = None;
                                }
                                state.run_readback(ctx);
                            }
                            Ok(PostAction::Remove)
                        },
                    )
                    .map_err(|err| anyhow::anyhow!("{err}")),
                Err(err) => Err(err.into()),
            };
            match inserted {
                Ok(token) => {
                    if let Some(job) = self.readback_jobs.get_mut(&id) {
                        job.source_token = Some(token);
                    }
                }
                Err(err) => {
                    warn!(
                        error = %err,
                        "cannot wait for explicit-sync acquire point; skipping frame"
                    );
                    if let Some(ctx) = ctx.take() {
                        self.complete_readback(ctx, None);
                    }
                    return;
                }
            }
            true
        } else {
            match dmabuf.generate_blocker(Interest::READ) {
                Ok((_blocker, source)) => match self.loop_handle.insert_source(
                    source,
                    move |_, _, state| {
                        if let Some(ctx) = waiting_ctx.take() {
                            if let Some(job) = state.readback_jobs.get_mut(&ctx.id) {
                                job.source_token = None;
                            }
                            state.run_readback(ctx);
                        }
                        Ok(())
                    },
                ) {
                    Ok(token) => {
                        if let Some(job) = self.readback_jobs.get_mut(&id) {
                            job.source_token = Some(token);
                        }
                        true
                    }
                    Err(_) => false,
                },
                // The client's rendering already finished.
                Err(_) => false,
            }
        };
        if !waiting {
            if let Some(ctx) = ctx.take() {
                self.run_readback(ctx);
            }
        }
    }

    /// Stage 2: queue the GPU copy, then (stage 3) map it once its fence signals.
    fn run_readback(&mut self, ctx: ReadbackContext) {
        let readback_res = {
            let Some(gpu) = self.gpu.as_mut() else {
                self.complete_readback(ctx, None);
                return;
            };
            gpu.start_readback(&ctx.dmabuf, ctx.crop)
        };
        self.ensure_gpu_trim_timer();
        let (readback, fence) = match readback_res {
            Ok(Readback::Ready(frame)) => {
                self.complete_readback(ctx, Some(frame));
                return;
            }
            Ok(Readback::Pending { readback, fence }) => (readback, fence),
            Ok(Readback::Polled { readback, fence }) => {
                self.poll_readback(ctx, readback, fence);
                return;
            }
            Err(err) => {
                warn!(error = %format!("{err:#}"), "failed to read client dmabuf");
                self.complete_readback(ctx, None);
                return;
            }
        };

        let job_id = ctx.id;
        let job = Rc::new(Cell::new(Some((ctx, readback))));
        let fenced_job = Rc::clone(&job);
        let inserted = self.loop_handle.insert_source(
            Generic::new(fence, Interest::READ, Mode::OneShot),
            move |_, _, state| {
                if let Some((ctx, readback)) = fenced_job.take() {
                    if let Some(entry) = state.readback_jobs.get_mut(&ctx.id) {
                        entry.source_token = None;
                    }
                    state.finish_readback(ctx, readback);
                }
                Ok(PostAction::Remove)
            },
        );
        match inserted {
            Ok(token) => {
                if let Some(entry) = self.readback_jobs.get_mut(&job_id) {
                    entry.source_token = Some(token);
                }
            }
            Err(err) => {
                warn!(error = %err, "failed to watch readback fence; mapping synchronously");
                if let Some((ctx, readback)) = job.take() {
                    self.finish_readback(ctx, readback);
                }
            }
        }
    }

    /// Without an exportable fence, check it on a short timer instead of blocking the loop.
    fn poll_readback(&mut self, ctx: ReadbackContext, readback: PendingReadback, fence: EGLFence) {
        const POLL_INTERVAL: Duration = Duration::from_millis(1);
        const MAX_POLL_DURATION: Duration = Duration::from_secs(5);
        let job_id = ctx.id;
        let deadline = Instant::now() + MAX_POLL_DURATION;
        let job = Rc::new(Cell::new(Some((ctx, readback))));
        let polled_job = Rc::clone(&job);
        let inserted = self.loop_handle.insert_source(
            Timer::from_duration(POLL_INTERVAL),
            move |_, _, state| {
                if !fence.is_signaled() {
                    if Instant::now() < deadline {
                        return TimeoutAction::ToDuration(POLL_INTERVAL);
                    }
                    warn!("timed out waiting for EGL readback fence; dropping frame");
                    if let Some((ctx, _readback)) = polled_job.take() {
                        if let Some(entry) = state.readback_jobs.get_mut(&ctx.id) {
                            entry.source_token = None;
                        }
                        state.complete_readback(ctx, None);
                    }
                    return TimeoutAction::Drop;
                }
                if let Some((ctx, readback)) = polled_job.take() {
                    if let Some(entry) = state.readback_jobs.get_mut(&ctx.id) {
                        entry.source_token = None;
                    }
                    state.finish_readback(ctx, readback);
                }
                TimeoutAction::Drop
            },
        );
        match inserted {
            Ok(token) => {
                if let Some(entry) = self.readback_jobs.get_mut(&job_id) {
                    entry.source_token = Some(token);
                }
            }
            Err(err) => {
                warn!(error = %err, "failed to poll readback fence; mapping synchronously");
                if let Some((ctx, readback)) = job.take() {
                    self.finish_readback(ctx, readback);
                }
            }
        }
    }

    fn finish_readback(&mut self, ctx: ReadbackContext, readback: PendingReadback) {
        let frame = match self.gpu.as_mut().map(|gpu| gpu.finish_readback(readback)) {
            Some(Ok(frame)) => Some(frame),
            Some(Err(err)) => {
                warn!(error = %format!("{err:#}"), "failed to read client dmabuf");
                None
            }
            None => None,
        };
        self.complete_readback(ctx, frame);
    }

    /// Record the frame and let the held commit apply.
    fn complete_readback(&mut self, ctx: ReadbackContext, frame: Option<ImportedFrame>) {
        if let Some(job) = self.readback_jobs.get_mut(&ctx.id) {
            job.frame = frame;
        }
        ctx.released.store(true, Ordering::Release);
        let dh = self.display_handle.clone();
        self.client_compositor_state(&ctx.client)
            .blocker_cleared(self, &dh);
    }

    /// Take the readback for the commit being applied. Earlier jobs of the surface belong to
    /// commits that were applied or merged away, so they are dropped too.
    fn take_readback(&mut self, surface: &WlSurface, id: u64) -> Option<ImportedFrame> {
        let mut empty = false;
        if let Some(queue) = self.surface_readbacks.get_mut(&surface.id()) {
            while queue.front().is_some_and(|&queued| queued < id) {
                if let Some(stale) = queue.pop_front() {
                    if let Some(mut job) = self.readback_jobs.remove(&stale) {
                        if let Some(token) = job.source_token.take() {
                            self.loop_handle.remove(token);
                        }
                    }
                }
            }
            if queue.front() == Some(&id) {
                queue.pop_front();
            }
            empty = queue.is_empty();
        }
        if empty {
            self.surface_readbacks.remove(&surface.id());
        }
        let mut job = self.readback_jobs.remove(&id)?;
        if let Some(token) = job.source_token.take() {
            self.loop_handle.remove(token);
        }
        job.frame
    }

    /// Add one commit's damage to what `surface` has pending for its next composite. A frame
    /// derived from its buffer differently than the last one is damaged as a whole.
    fn record_surface_damage(
        &mut self,
        surface: &WlSurface,
        damage: &[smithay::wayland::compositor::Damage],
        view: SurfaceView,
    ) {
        let entry = self.surface_damage.entry(surface.id()).or_default();
        let frame_damage = if entry.view.as_ref() == Some(&view) {
            surface_damage_to_frame(damage, &view)
        } else {
            FrameDamage::Full
        };
        entry.pending.merge(frame_damage);
        entry.view = Some(view);
    }

    /// Take the damage pending for the surface `id`.
    fn take_surface_damage(&mut self, id: &ObjectId) -> FrameDamage {
        self.surface_damage
            .get_mut(id)
            .map(|state| std::mem::replace(&mut state.pending, FrameDamage::empty()))
            .unwrap_or(FrameDamage::Full)
    }

    /// Drop the stored frame of the surface `id` and everything derived from it.
    fn forget_surface_buffer(&mut self, id: &ObjectId) {
        self.surface_buffers.remove(id);
        self.surface_buffer_gens.remove(id);
        self.surface_damage.remove(id);
    }

    fn store_surface_buffer(&mut self, surface: &WlSurface, (w, h, pixels): ImportedFrame) {
        if w > 0 && h > 0 {
            self.next_buffer_gen += 1;
            self.surface_buffer_gens
                .insert(surface.id(), self.next_buffer_gen);
            self.surface_buffers.insert(surface.id(), (w, h, pixels));
        }
    }

    /// Re-emit the cursor or recomposite the window owning `surface` after its contents changed.
    fn surface_contents_updated(&mut self, surface: &WlSurface) {
        if self.cursor_surface.as_ref().is_some_and(|cs| cs == surface) {
            self.emit_cursor_surface_bitmap(surface);
        }
        let matching_tools: Vec<u32> = self
            .tablet_tools
            .iter()
            .filter(|(_, t)| t.cursor_surface.as_ref().is_some_and(|cs| cs == surface))
            .map(|(&id, _)| id)
            .collect();
        for tool_id in matching_tools {
            self.emit_tablet_cursor_surface_bitmap(tool_id, surface);
        }

        let Some(window_id) = self.window_for_surface(surface) else {
            return;
        };

        if let Some(tracked) = self.windows.get_mut(&window_id) {
            tracked.window.on_commit();
            if let Some(toplevel) = tracked.window.toplevel() {
                let root_surface = toplevel.wl_surface().clone();
                self.recomposite_window(window_id, &root_surface);
            }
        } else if self.popup_windows.contains_key(&window_id) {
            self.recomposite_popup(window_id);
        } else if self.x11_windows.contains_key(&window_id) {
            self.recomposite_x11_window(window_id, surface);
        } else if self.x11_popups.contains_key(&window_id) {
            self.recomposite_x11_popup(window_id, surface);
        }
    }
}

/// Hand a buffer back to its client, signalling its explicit-sync release point if any.
fn release_buffer(buffer: WlBuffer, release_point: Option<DrmSyncPoint>) {
    if let Some(point) = release_point {
        if let Err(err) = point.signal() {
            warn!(error = %err, "failed to signal explicit-sync release point");
        }
    }
    buffer.release();
}

/// The region of a buffer selected by a `wp_viewport` source rectangle, in buffer pixels, or
/// `None` when the whole buffer is used. Clients such as Chromium allocate padded buffers and
/// crop them this way.
fn buffer_crop(
    src: Option<Rectangle<f64, Logical>>,
    buffer_size: smithay::utils::Size<i32, smithay::utils::Buffer>,
    buffer_scale: i32,
    transform: Transform,
) -> Option<Rectangle<f64, smithay::utils::Buffer>> {
    let src = src?;
    let scale = buffer_scale.max(1);
    let surface_size = buffer_size.to_logical(scale, transform).to_f64();
    let full = Rectangle::from_size(buffer_size.to_f64());
    let rect = src
        .to_buffer(f64::from(scale), transform, &surface_size)
        .intersection(full)?;
    (rect != full).then_some(rect)
}

/// Crop a CPU frame to `rect` (buffer pixels, rounded to whole pixels).
fn crop_frame((w, h, bgra): &BgraFrame, rect: Rectangle<f64, smithay::utils::Buffer>) -> BgraFrame {
    let x = (rect.loc.x.round().max(0.0) as u32).min(*w);
    let y = (rect.loc.y.round().max(0.0) as u32).min(*h);
    let cw = (rect.size.w.round().max(1.0) as u32).min(w - x);
    let ch = (rect.size.h.round().max(1.0) as u32).min(h - y);
    let mut out = Vec::with_capacity((cw * ch * 4) as usize);
    for row in y..y + ch {
        let start = ((row * w + x) * 4) as usize;
        out.extend_from_slice(&bgra[start..start + (cw * 4) as usize]);
    }
    (cw, ch, out)
}

/// Copy a `wl_shm` buffer into tightly packed BGRA rows.
fn read_shm_buffer(buffer: &WlBuffer) -> Option<(u32, u32, Vec<u8>)> {
    with_buffer_contents(buffer, |ptr, len, spec| {
        let width = spec.width.max(0) as u32;
        let height = spec.height.max(0) as u32;
        let stride = spec.stride.max(0) as usize;
        let opaque = spec.format == wl_shm::Format::Xrgb8888;
        let mut bgra = vec![0u8; (width * height * 4) as usize];
        let src = unsafe { std::slice::from_raw_parts(ptr, len) };
        for y in 0..(height as usize) {
            let row_start = spec.offset.max(0) as usize + y * stride;
            let row_bytes = (width as usize) * 4;
            let dst_start = y * row_bytes;
            if row_start + row_bytes <= src.len() {
                bgra[dst_start..dst_start + row_bytes]
                    .copy_from_slice(&src[row_start..row_start + row_bytes]);
                if opaque {
                    for px in bgra[dst_start..dst_start + row_bytes]
                        .as_chunks_mut::<4>()
                        .0
                    {
                        px[3] = 0xFF;
                    }
                }
            }
        }
        (width, height, bgra)
    })
    .ok()
}

impl BufferHandler for AppState {
    fn buffer_destroyed(&mut self, _buffer: &WlBuffer) {}
}

impl DrmSyncobjHandler for AppState {
    fn drm_syncobj_state(&mut self) -> Option<&mut DrmSyncobjState> {
        self.syncobj_state.as_mut()
    }
}

impl DmabufHandler for AppState {
    fn dmabuf_state(&mut self) -> &mut DmabufState {
        &mut self.dmabuf_state
    }

    fn dmabuf_imported(
        &mut self,
        _global: &DmabufGlobal,
        dmabuf: Dmabuf,
        notifier: ImportNotifier,
    ) {
        if self.gpu.as_mut().is_some_and(|gpu| gpu.can_import(&dmabuf)) {
            let _ = notifier.successful::<AppState>();
        } else {
            notifier.failed();
        }
    }
}

impl ShmHandler for AppState {
    fn shm_state(&self) -> &ShmState {
        &self.shm_state
    }
}

impl XdgShellHandler for AppState {
    fn xdg_shell_state(&mut self) -> &mut XdgShellState {
        &mut self.xdg_shell_state
    }

    fn new_toplevel(&mut self, surface: ToplevelSurface) {
        let window_id = self.alloc_window_id();
        let surf_id = surface.wl_surface().id();

        surface.with_pending_state(|state| {
            state.states.set(xdg_toplevel::State::Activated);
        });
        surface.send_configure();

        let initial_scale = sanitize_scale(self.display_scale);
        let wl_surface = surface.wl_surface().clone();
        Self::apply_surface_tree_scale(&wl_surface, initial_scale);
        let window = Window::new_wayland_window(surface);
        self.space.map_element(window.clone(), (0, 0), false);
        let initial_ssd = self
            .pending_kde_decorations
            .remove(&surf_id)
            .unwrap_or(false);
        self.surface_to_window.insert(surf_id.clone(), window_id);
        self.windows.insert(
            window_id,
            TrackedWindow {
                window_id,
                window,
                last_title: String::new(),
                last_app_id: String::new(),
                last_width: 0,
                last_height: 0,
                scale_factor: initial_scale,
                server_side_decoration: initial_ssd,
                announced: false,
                has_window_entry: false,
                dialog_of: DialogOf::default(),
                latest_bgra: None,
                last_sub_info: Vec::new(),
                last_composite_sig: None,
                downscaled_to: None,
            },
        );
        self.focused_window_id = window_id;
        if let Some(keyboard) = self.seat.get_keyboard() {
            let serial = SERIAL_COUNTER.next_serial();
            keyboard.set_focus(self, Some(KeyboardFocusTarget::Wayland(wl_surface)), serial);
        }
        debug!(window_id, ?surf_id, "new xdg_toplevel registered");
    }

    fn parent_changed(&mut self, surface: ToplevelSurface) {
        if let Some(&window_id) = self.surface_to_window.get(&surface.wl_surface().id()) {
            self.sync_dialog_of(window_id);
        }
    }

    fn toplevel_destroyed(&mut self, surface: ToplevelSurface) {
        let surf_id = surface.wl_surface().id();
        self.forget_surface_buffer(&surf_id);
        self.pending_kde_decorations.remove(&surf_id);
        if let Some(window_id) = self.surface_to_window.remove(&surf_id) {
            if let Some(tracked) = self.windows.remove(&window_id) {
                self.space.unmap_elem(&tracked.window);
                if tracked.announced {
                    let _ = self
                        .event_tx
                        .send(CompositorEvent::WindowClosed { window_id });
                    if tracked.has_window_entry {
                        let _ = self.event_tx.send(CompositorEvent::AppState {
                            launch_id: WINDOW_LAUNCH_ID_BASE | window_id,
                            name: tracked.last_title,
                            state: LaunchState::Exited(0),
                        });
                    }
                }
            }
            self.close_child_wayland_popups(window_id);
            self.release_tools_for_window(window_id);
            self.resync_dialogs();
            debug!(window_id, "xdg_toplevel destroyed");
        }
    }

    fn move_request(&mut self, surface: ToplevelSurface, _seat: wl_seat::WlSeat, _serial: Serial) {
        let surf_id = surface.wl_surface().id();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            let _ = self.event_tx.send(CompositorEvent::StartMove { window_id });
        }
    }

    fn resize_request(
        &mut self,
        surface: ToplevelSurface,
        _seat: wl_seat::WlSeat,
        _serial: Serial,
        edges: xdg_toplevel::ResizeEdge,
    ) {
        let surf_id = surface.wl_surface().id();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            let _ = self.event_tx.send(CompositorEvent::StartResize {
                window_id,
                edge: edges as u32,
            });
        }
    }

    fn maximize_request(&mut self, surface: ToplevelSurface) {
        let surf_id = surface.wl_surface().id();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            debug!(window_id, "remote app requested maximize");
            let _ = self.event_tx.send(CompositorEvent::SetMaximized {
                window_id,
                maximized: true,
            });
        }
    }

    fn unmaximize_request(&mut self, surface: ToplevelSurface) {
        let surf_id = surface.wl_surface().id();
        surface.with_pending_state(|state| {
            state.states.unset(xdg_toplevel::State::Maximized);
        });
        surface.send_pending_configure();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            let _ = self.event_tx.send(CompositorEvent::SetMaximized {
                window_id,
                maximized: false,
            });
        }
    }

    fn minimize_request(&mut self, surface: ToplevelSurface) {
        let surf_id = surface.wl_surface().id();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            let _ = self
                .event_tx
                .send(CompositorEvent::SetMinimized { window_id });
        }
    }

    fn fullscreen_request(
        &mut self,
        surface: ToplevelSurface,
        _output: Option<wl_output::WlOutput>,
    ) {
        let surf_id = surface.wl_surface().id();
        surface.with_pending_state(|state| {
            state.states.set(xdg_toplevel::State::Fullscreen);
        });
        surface.send_pending_configure();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            let _ = self.event_tx.send(CompositorEvent::SetFullscreen {
                window_id,
                fullscreen: true,
            });
        }
    }

    fn unfullscreen_request(&mut self, surface: ToplevelSurface) {
        let surf_id = surface.wl_surface().id();
        surface.with_pending_state(|state| {
            state.states.unset(xdg_toplevel::State::Fullscreen);
        });
        surface.send_pending_configure();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            let _ = self.event_tx.send(CompositorEvent::SetFullscreen {
                window_id,
                fullscreen: false,
            });
        }
    }

    fn show_window_menu(
        &mut self,
        surface: ToplevelSurface,
        _seat: wl_seat::WlSeat,
        _serial: Serial,
        location: Point<i32, Logical>,
    ) {
        let surf_id = surface.wl_surface().id();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            // Frames carry the whole surface, so surface-local coordinates match the client's.
            let _ = self.event_tx.send(CompositorEvent::ShowWindowMenu {
                window_id,
                x: location.x,
                y: location.y,
            });
        }
    }

    fn new_popup(&mut self, surface: PopupSurface, positioner: PositionerState) {
        let window_id = self.alloc_window_id();
        let surf_id = surface.wl_surface().id();

        let parent_id = surface
            .get_parent_surface()
            .and_then(|p| self.surface_to_window.get(&p.id()).copied())
            .unwrap_or(1);

        let parent_scale = self
            .windows
            .get(&parent_id)
            .map(|w| w.scale_factor)
            .unwrap_or(self.display_scale);
        Self::apply_surface_tree_scale(surface.wl_surface(), parent_scale);

        let geo = positioner.get_geometry();
        surface.with_pending_state(|state| {
            state.geometry = geo;
            state.positioner = positioner;
        });
        let _ = self.popups.track_popup(PopupKind::Xdg(surface.clone()));
        let _ = surface.send_configure();
        debug!(window_id, parent_id, ?geo, "Wayland xdg_popup created");

        self.surface_to_window.insert(surf_id.clone(), window_id);
        self.popup_windows.insert(
            window_id,
            TrackedPopup {
                window_id,
                parent_id,
                surface,
                geo,
                announced: false,
                latest_bgra: None,
                last_composite_sig: None,
            },
        );
    }

    fn popup_destroyed(&mut self, surface: PopupSurface) {
        let surf_id = surface.wl_surface().id();
        self.forget_surface_buffer(&surf_id);
        if let Some(window_id) = self.surface_to_window.remove(&surf_id) {
            if let Some(popup) = self.popup_windows.remove(&window_id) {
                if popup.announced {
                    let _ = self
                        .event_tx
                        .send(CompositorEvent::WindowClosed { window_id });
                }
                self.close_child_wayland_popups(window_id);
                self.release_tools_for_window(window_id);
            }
        }
    }

    fn grab(&mut self, _surface: PopupSurface, _seat: wl_seat::WlSeat, _serial: Serial) {}

    fn reposition_request(
        &mut self,
        surface: PopupSurface,
        positioner: PositionerState,
        token: u32,
    ) {
        let geo = positioner.get_geometry();
        surface.with_pending_state(|state| {
            state.geometry = geo;
        });
        surface.send_repositioned(token);

        let surf_id = surface.wl_surface().id();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            if let Some(popup) = self.popup_windows.get_mut(&window_id) {
                popup.geo = geo;
                if popup.announced {
                    let _ = self.event_tx.send(CompositorEvent::PopupRepositioned {
                        window_id,
                        x: geo.loc.x,
                        y: geo.loc.y,
                        width: geo.size.w.max(1) as u32,
                        height: geo.size.h.max(1) as u32,
                    });
                }
            }
        }
    }
}

impl SeatHandler for AppState {
    type KeyboardFocus = KeyboardFocusTarget;
    type PointerFocus = PointerFocusTarget;
    type TouchFocus = WlSurface;

    fn seat_state(&mut self) -> &mut SeatState<Self> {
        &mut self.seat_state
    }

    fn focus_changed(&mut self, seat: &Seat<Self>, focused: Option<&KeyboardFocusTarget>) {
        let dh = &self.display_handle;
        let client = focused
            .and_then(|f| f.wl_surface())
            .and_then(|s| dh.get_client(s.id()).ok());
        set_data_device_focus(dh, seat, client.clone());
        set_primary_focus(dh, seat, client);
    }
    fn cursor_image(&mut self, _seat: &Seat<Self>, image: CursorImageStatus) {
        match image {
            CursorImageStatus::Hidden => {
                self.cursor_surface = None;
                self.last_cursor_bitmap = None;
                let _ = self.event_tx.send(CompositorEvent::CursorUpdate {
                    window_id: self.focused_window_id,
                    visible: false,
                    shape_name: String::new(),
                });
                self.emit_emulated_tablet_cursor_update(false, "");
            }
            CursorImageStatus::Named(icon) => {
                self.cursor_surface = None;
                self.last_cursor_bitmap = None;
                let shape_name = icon.name().to_string();
                let _ = self.event_tx.send(CompositorEvent::CursorUpdate {
                    window_id: self.focused_window_id,
                    visible: true,
                    shape_name: shape_name.clone(),
                });
                self.emit_emulated_tablet_cursor_update(true, &shape_name);
            }
            CursorImageStatus::Surface(surf) => {
                let scale = self
                    .windows
                    .get(&self.focused_window_id)
                    .map(|w| w.scale_factor)
                    .unwrap_or(self.display_scale);
                Self::apply_surface_tree_scale(&surf, scale);
                self.cursor_surface = Some(surf.clone());
                if self.surface_buffers.contains_key(&surf.id()) {
                    self.emit_cursor_surface_bitmap(&surf);
                } else {
                    self.last_cursor_bitmap = None;
                    let _ = self.event_tx.send(CompositorEvent::CursorUpdate {
                        window_id: self.focused_window_id,
                        visible: true,
                        shape_name: "default".to_string(),
                    });
                    self.emit_emulated_tablet_cursor_update(true, "default");
                }
            }
        }
    }
}

/// Linux evdev code of the left mouse button, which host drags are held with.
const BTN_LEFT: u32 = 0x110;

pub(crate) const SELECTION_IO_TIMEOUT: Duration = Duration::from_secs(3);

/// A session app's drag continued on the client's desktop, see `AppState::note_drag_source`.
struct OutgoingDrag {
    offer_id: u64,
    data: DragData,
    /// The client's drag is outside the remote windows (`OutgoingDragLeave`).
    outside: bool,
    /// It ended there (`OutgoingDragEnd`): the session's drag ends without a drop once the
    /// held button is released, after a delay for an X11 app (see `end_outgoing_drag`).
    /// Until then the client's pointer input must not reach the session.
    ending: bool,
}

/// Where the data of an [`OutgoingDrag`] comes from.
enum DragData {
    /// A Wayland app's drag: its source.
    Source(Arc<dyn Source>),
    /// An X11 app's drag (smithay's XDND source): reads queued for `serve_x11_drag`.
    X11(std::sync::mpsc::Sender<(String, OwnedFd)>),
}

/// How often a drag held by `AppState::settle_x11_drag` checks whether it can go on.
const X11_DRAG_SETTLE_POLL: Duration = Duration::from_millis(10);
/// The longest a drag is held by `AppState::settle_x11_drag`.
const X11_DRAG_SETTLE_MAX: Duration = Duration::from_secs(3);
/// How long an X11 app's drag is left alone before its first read, for smithay to see the
/// position the app sent for the last pointer move (see `AppState::settle_x11_drag`).
const X11_DRAG_QUIET: Duration = Duration::from_millis(50);

/// How long a read of an X11 app's drag may go without data before it is given up.
const X11_DRAG_READ_IDLE: Duration = Duration::from_secs(15);

/// Serve the reads of an X11 app's drag one at a time, until the drag is over (the queue
/// closes). Smithay's XDND source converts into one property of its proxy window, so a
/// second read in flight would take over the first one's. Smithay closes its end of the
/// pipe when the data is all written or the app refused, which starts the next read.
///
/// The reads go through smithay rather than our own X11 connection (`x11_selection`)
/// because Qt only answers a conversion stamped with the time of its latest XdndPosition,
/// which only the drag's target (smithay's proxy) sees.
fn serve_x11_drag(source: Arc<dyn Source>, queue: std::sync::mpsc::Receiver<(String, OwnedFd)>) {
    std::thread::sleep(X11_DRAG_QUIET);
    for (mime, fd) in queue {
        let Ok((read_pipe, write_pipe)) = std::io::pipe() else {
            continue;
        };
        source.send(&mime, write_pipe.into());
        relay_fd(read_pipe.into(), &fd, X11_DRAG_READ_IDLE);
    }
}

/// Copy `from` into `to` until `from` ends, or either side stalls for `idle`.
fn relay_fd(from: OwnedFd, to: &OwnedFd, idle: Duration) {
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let mut pfd = libc::pollfd {
            fd: from.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, idle.as_millis().min(i32::MAX as u128) as i32) };
        if rc < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        if rc <= 0 {
            return;
        }
        let n = unsafe { libc::read(from.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) };
        if n < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        if n <= 0 || !write_fd_idle(to.as_raw_fd(), &buf[..n as usize], idle) {
            return;
        }
    }
}

/// How long an X11 app gets to see a pointer move, and pick smithay's XDND proxy as its
/// drag's target, before the next step of ending the drag (see `end_outgoing_drag`).
const XDND_RETARGET_DELAY: Duration = Duration::from_millis(150);

/// What the client is dragging over the session's apps: the source of a compositor-side
/// drag (`AppState::start_host_drag`).
struct HostDragSource {
    clip: ReceivedClipboard,
    fetch: SelectionFetcher,
    state: Arc<HostDragState>,
}

/// The progress of a [`HostDragSource`], shared with `AppState::host_drag`.
struct HostDragState {
    offer_id: u64,
    /// Not yet dropped or cancelled. After a drop the target may still read the data.
    active: AtomicBool,
    /// The client was told the drag is over (`CompositorEvent::DragFinished`).
    finished: AtomicBool,
    event_tx: mpsc::UnboundedSender<CompositorEvent>,
}

impl HostDragState {
    /// Tell the client the drag is over (once), so it can end its local drag.
    fn finish(&self) {
        self.active.store(false, Ordering::Release);
        if !self.finished.swap(true, Ordering::AcqRel) {
            debug!(offer_id = self.offer_id, "the client's drag is over");
            let _ = self.event_tx.send(CompositorEvent::DragFinished {
                offer_id: self.offer_id,
            });
        }
    }
}

impl HostDragSource {
    fn new(
        clip: ReceivedClipboard,
        fetch: SelectionFetcher,
        event_tx: mpsc::UnboundedSender<CompositorEvent>,
    ) -> Self {
        let state = Arc::new(HostDragState {
            offer_id: clip.offer_id,
            active: AtomicBool::new(true),
            finished: AtomicBool::new(false),
            event_tx,
        });
        Self { clip, fetch, state }
    }
}

impl Drop for HostDragSource {
    /// Smithay drops the source once no target can read from it any more (a target that
    /// never finishes, for one): the drag is over then too.
    fn drop(&mut self) {
        self.state.finish();
    }
}

impl IsAlive for HostDragSource {
    fn alive(&self) -> bool {
        !self.state.finished.load(Ordering::Acquire)
    }
}

impl Source for HostDragSource {
    fn metadata(&self) -> Option<SourceMetadata> {
        let mut meta = SourceMetadata {
            mime_types: self.clip.mime_types(),
            ..Default::default()
        };
        // Never a move: the client's source would delete what was dragged once dropped.
        meta.dnd_actions.push(DndAction::Copy);
        Some(meta)
    }

    fn choose_action(&self, _action: DndAction) {}

    fn send(&self, mime_type: &str, fd: OwnedFd) {
        match self.clip.serve(mime_type) {
            Serve::Bytes(bytes) => {
                std::thread::spawn(move || write_selection_fd_timeout(fd, &bytes));
            }
            Serve::Fetch(mime) => (self.fetch.0)(self.clip.offer_id, mime, fd),
            Serve::PortalFiles(paths) => write_portal_key(paths, fd),
            Serve::Nothing => {}
        }
    }

    fn drop_performed(&self) {
        self.state.active.store(false, Ordering::Release);
    }

    fn cancel(&self) {
        self.state.finish();
    }

    fn finished(&self) {
        self.state.finish();
    }
}

/// The client's clipboard, as the session's selection.
struct HostClipboard {
    clip: ReceivedClipboard,
    fetch: SelectionFetcher,
}

impl AppState {
    /// Make the client's clipboard contents the session's clipboard selection.
    fn set_host_clipboard(&mut self, data: HostClipboard) {
        let mimes = data.clip.mime_types();
        self.clipboard_owner = SelectionOwner::RemoteHost;
        self.clipboard_data = Some(data);
        self.owned_clipboard_offer = None;
        set_data_device_selection(&self.display_handle, &self.seat, mimes.clone(), ());
        if let Some(xwm) = self.xwm.as_mut() {
            let _ = xwm.new_selection(SelectionTarget::Clipboard, Some(mimes));
        }
    }

    /// Answer a session app's paste of type `mime` from the client's clipboard: locally
    /// held data right away, anything else fetched from the client.
    fn serve_host_clipboard(&self, mime: &str, fd: OwnedFd) {
        let Some(data) = &self.clipboard_data else {
            return;
        };
        match data.clip.serve(mime) {
            Serve::Bytes(bytes) => {
                std::thread::spawn(move || write_selection_fd_timeout(fd, &bytes));
            }
            Serve::Fetch(owner_mime) => (data.fetch.0)(data.clip.offer_id, owner_mime, fd),
            Serve::PortalFiles(paths) => write_portal_key(paths, fd),
            Serve::Nothing => {}
        }
    }

    /// Have the session app owning the clipboard write type `mime` to `fd`.
    fn request_owned_clipboard(&mut self, mime: String, fd: OwnedFd) {
        match self.clipboard_owner {
            SelectionOwner::WaylandClient => {
                let _ = request_data_device_client_selection(&self.seat, mime, fd);
                let _ = self.display_handle.flush_clients();
            }
            SelectionOwner::X11Client => self.request_x11_clipboard(mime, fd),
            SelectionOwner::RemoteHost | SelectionOwner::None => {}
        }
    }

    /// Have the X11 clipboard owner write type `mime` to `fd`, over our own X connection
    /// (see `x11_selection` for why not `X11Wm::send_selection`).
    fn request_x11_clipboard(&self, mime: String, fd: OwnedFd) {
        let Some(display) = self.x11_display.clone() else {
            return;
        };
        std::thread::spawn(move || display.read_clipboard_to(&mime, &fd, usize::MAX));
    }
}

/// What to read from an app's new clipboard selection before offering it to the client:
/// its file list when it offers one, and its text (sent along when small). Every other
/// type is read only when the client pastes it.
struct ClipboardRequest {
    offer_id: u64,
    mimes: Vec<String>,
    uri_list: bool,
    text_mime: Option<String>,
}

impl ClipboardRequest {
    fn for_mimes(mime_types: &[String]) -> Option<Self> {
        let req = Self {
            offer_id: oriel_proto::xfer::random_u64(),
            mimes: oriel_proto::selection::proxyable_mimes(mime_types),
            uri_list: mime_types
                .iter()
                .any(|m| m == oriel_proto::xfer::URI_LIST_MIME),
            text_mime: pick_preferred_text_mime(mime_types),
        };
        (req.uri_list || req.text_mime.is_some() || !req.mimes.is_empty()).then_some(req)
    }

    /// Ask the owner for the file list and text through `request` (which hands it the
    /// write end of a pipe), then read them on a worker thread and emit the clipboard
    /// offer.
    fn spawn_reader(
        self,
        event_tx: mpsc::UnboundedSender<CompositorEvent>,
        mut request: impl FnMut(String, OwnedFd) -> bool,
    ) {
        let mut open = |mime: String| -> Option<OwnedFd> {
            let (read_pipe, write_pipe) = std::io::pipe().ok()?;
            request(mime, write_pipe.into()).then(|| read_pipe.into())
        };
        let uri_fd = if self.uri_list {
            open(oriel_proto::xfer::URI_LIST_MIME.to_string())
        } else {
            None
        };
        let text_fd = self.text_mime.clone().and_then(&mut open);
        let Self {
            offer_id, mimes, ..
        } = self;
        std::thread::spawn(move || {
            let body = uri_fd.and_then(read_selection_fd_complete);
            let paths = body.and_then(|body| oriel_proto::xfer::parse_file_uri_list(&body));
            let text = text_fd.and_then(|fd| {
                let (buf, complete) = oriel_proto::read_selection_fd_max(
                    fd,
                    SELECTION_IO_TIMEOUT,
                    oriel_proto::selection::INLINE_TEXT_MAX,
                );
                complete.then(|| String::from_utf8(buf).ok()).flatten()
            });
            let _ = event_tx.send(CompositorEvent::ClipboardOffer {
                offer_id,
                mimes,
                text,
                paths,
            });
        });
    }
}

fn text_selection_mimes() -> Vec<String> {
    SUPPORTED_TEXT_MIMES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

fn pick_preferred_text_mime(mime_types: &[String]) -> Option<String> {
    SUPPORTED_TEXT_MIMES
        .iter()
        .find(|&&m| mime_types.iter().any(|t| t == m))
        .map(|&m| m.to_string())
}

/// Read up to `MAX_SELECTION_BYTES` of UTF-8 text from a selection pipe with a
/// bounded `poll(2)` deadline so a misbehaving peer cannot leak threads or RAM.
/// Text cut short by the limits is still returned.
fn read_selection_fd_bounded(fd: OwnedFd) -> Option<String> {
    let (buf, _complete) = oriel_proto::read_selection_fd(fd, SELECTION_IO_TIMEOUT);
    String::from_utf8(buf).ok().filter(|s| !s.is_empty())
}

/// Like [`read_selection_fd_bounded`], but `None` unless the owner sent everything: a
/// file list cut mid-path could name a different file.
fn read_selection_fd_complete(fd: OwnedFd) -> Option<String> {
    let (buf, complete) = oriel_proto::read_selection_fd(fd, SELECTION_IO_TIMEOUT);
    complete
        .then(|| String::from_utf8(buf).ok())
        .flatten()
        .filter(|s| !s.is_empty())
}

/// Connection to the session bus for FileTransfer portal transfers, kept for the server's
/// lifetime: the portal ends a transfer when the connection that started it closes.
fn session_portal_bus() -> Result<zbus::blocking::Connection> {
    static BUS: Mutex<Option<zbus::blocking::Connection>> = Mutex::new(None);
    let mut slot = BUS.lock().unwrap();
    if let Some(bus) = slot.as_ref() {
        return Ok(bus.clone());
    }
    let addr = crate::session::session_dbus_address().context("the session has no D-Bus")?;
    let bus = zbus::blocking::connection::Builder::address(addr.as_str())?.build()?;
    *slot = Some(bus.clone());
    Ok(bus)
}

/// Answer a sandboxed session app's request for the client's files: register them with
/// the session's FileTransfer portal and write the key to `fd`, on a worker thread.
fn write_portal_key(paths: Vec<PathBuf>, fd: OwnedFd) {
    std::thread::spawn(move || {
        let key = session_portal_bus()
            .and_then(|bus| oriel_proto::selection::portal_transfer_key(&bus, &paths));
        match key {
            Ok(key) => write_selection_fd_timeout(fd, &key),
            Err(err) => {
                warn!(error = %format!("{err:#}"), "FileTransfer portal registration failed")
            }
        }
    });
}

/// Write selection bytes to `fd` with a bounded `poll(2)` deadline so a stalled
/// reader cannot pin a worker thread indefinitely.
fn write_selection_fd_timeout(fd: OwnedFd, bytes: &[u8]) {
    write_fd_idle(fd.as_raw_fd(), bytes, SELECTION_IO_TIMEOUT);
}

/// Write all of `bytes` to `raw`, giving up when the reader takes no data for `idle` (so a
/// stalled reader cannot pin a thread, while a slow one still gets everything). `false`
/// when not everything was written.
pub(crate) fn write_fd_idle(raw: std::os::fd::RawFd, bytes: &[u8], idle: Duration) -> bool {
    // Non-blocking, so a write never waits past the poll for more room than there is.
    // SAFETY: fcntl on a valid fd.
    unsafe {
        let flags = libc::fcntl(raw, libc::F_GETFL);
        if flags >= 0 {
            libc::fcntl(raw, libc::F_SETFL, flags | libc::O_NONBLOCK);
        }
    }
    let mut deadline = Instant::now() + idle;
    let mut written = 0;
    while written < bytes.len() {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return false;
        }
        let mut pfd = libc::pollfd {
            fd: raw,
            events: libc::POLLOUT,
            revents: 0,
        };
        let timeout_ms = rem.as_millis().max(1).min(i32::MAX as u128) as i32;
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return false;
        }
        if rc == 0 || (pfd.revents & (libc::POLLERR | libc::POLLHUP)) != 0 {
            return false;
        }
        let n = unsafe {
            libc::write(
                raw,
                bytes[written..].as_ptr().cast::<libc::c_void>(),
                bytes.len() - written,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error().kind();
            if err == std::io::ErrorKind::WouldBlock || err == std::io::ErrorKind::Interrupted {
                continue;
            }
            return false;
        }
        if n == 0 {
            return false;
        }
        written += n as usize;
        deadline = Instant::now() + idle;
    }
    true
}

impl SelectionHandler for AppState {
    type SelectionUserData = ();

    fn new_selection(
        &mut self,
        ty: SelectionTarget,
        source: Option<SelectionSource>,
        _seat: Seat<Self>,
    ) {
        let is_clipboard = ty == SelectionTarget::Clipboard;
        if is_clipboard {
            self.clipboard_data = None;
            self.owned_clipboard_offer = None;
            self.clipboard_owner = if source.is_some() {
                SelectionOwner::WaylandClient
            } else {
                SelectionOwner::None
            };
        } else {
            self.primary_text = None;
            self.primary_owner = if source.is_some() {
                SelectionOwner::WaylandClient
            } else {
                SelectionOwner::None
            };
        }

        if let Some(src) = source {
            let mime_types = src.mime_types();
            if let Some(xwm) = self.xwm.as_mut() {
                let _ = xwm.new_selection(ty, Some(mime_types.clone()));
            }
            // Note: Smithay invokes `SelectionHandler::new_selection` BEFORE storing the new
            // `OfferReplySource::Client(source)` into `SeatData`.
            // Defer requesting client selection until right after dispatch finishes.
            if is_clipboard {
                self.pending_clipboard = ClipboardRequest::for_mimes(&mime_types);
                self.owned_clipboard_offer = self.pending_clipboard.as_ref().map(|r| r.offer_id);
            } else if let Some(mime) = pick_preferred_text_mime(&mime_types) {
                self.pending_primary_mime = Some(mime);
            }
        } else if let Some(xwm) = self.xwm.as_mut() {
            let _ = xwm.new_selection(ty, None);
        }
    }

    fn send_selection(
        &mut self,
        ty: SelectionTarget,
        mime_type: String,
        fd: OwnedFd,
        _seat: Seat<Self>,
        _user_data: &Self::SelectionUserData,
    ) {
        let owner = match ty {
            SelectionTarget::Clipboard => self.clipboard_owner,
            SelectionTarget::Primary => self.primary_owner,
        };
        match owner {
            SelectionOwner::RemoteHost => match ty {
                SelectionTarget::Clipboard => self.serve_host_clipboard(&mime_type, fd),
                SelectionTarget::Primary => {
                    if let Some(bytes) = self.primary_text.clone().map(String::into_bytes) {
                        std::thread::spawn(move || write_selection_fd_timeout(fd, &bytes));
                    }
                }
            },
            SelectionOwner::X11Client if ty == SelectionTarget::Clipboard => {
                self.request_x11_clipboard(mime_type, fd);
            }
            SelectionOwner::X11Client => {
                if let Some(xwm) = self.xwm.as_mut() {
                    if let Err(err) = xwm.send_selection(ty, mime_type, fd) {
                        debug!(error = ?err, ?ty, "X11Wm::send_selection failed for Wayland client");
                    }
                }
            }
            SelectionOwner::WaylandClient | SelectionOwner::None => {}
        }
    }
}

impl AppState {
    fn poll_pending_selections(&mut self) {
        if let Some(req) = self.pending_clipboard.take() {
            let seat = self.seat.clone();
            req.spawn_reader(self.event_tx.clone(), |mime, fd| {
                request_data_device_client_selection(&seat, mime, fd).is_ok()
            });
            let _ = self.display_handle.flush_clients();
        }
        if let Some(mime) = self.pending_primary_mime.take() {
            if let Ok((read_pipe, write_pipe)) = std::io::pipe() {
                let write_fd: OwnedFd = write_pipe.into();
                if request_primary_client_selection(&self.seat, mime, write_fd).is_ok() {
                    let _ = self.display_handle.flush_clients();
                    let event_tx = self.event_tx.clone();
                    let read_fd: OwnedFd = read_pipe.into();
                    std::thread::spawn(move || {
                        if let Some(text) = read_selection_fd_bounded(read_fd) {
                            let _ = event_tx.send(CompositorEvent::PrimarySelectionText { text });
                        }
                    });
                }
            }
        }
    }

    fn recomposite_x11_window(&mut self, window_id: WindowId, wl_surface: &WlSurface) {
        let Some((w, h, pixels_ref)) = self.surface_buffers.get(&wl_surface.id()) else {
            return;
        };
        let (w, h) = (*w, *h);
        if w == 0 || h == 0 {
            return;
        }
        let x11_scale = sanitize_scale(self.xwayland_scale);
        let log_w = ((w as f64 / x11_scale).round() as u32).max(1);
        let log_h = ((h as f64 / x11_scale).round() as u32).max(1);
        let Some(xwin) = self.x11_windows.get_mut(&window_id) else {
            return;
        };
        let mut title = xwin.surface.title();
        let app_id = x11_app_id(&xwin.surface.class(), &xwin.surface.instance());
        if title.is_empty() {
            title = if !app_id.is_empty() {
                app_id.clone()
            } else {
                format!("X11 Window #{window_id}")
            };
        }
        let title_or_app_changed = title != xwin.last_title || app_id != xwin.last_app_id;
        let size_changed = log_w != xwin.last_width || log_h != xwin.last_height;
        let new_frame = CachedFrame {
            width: w,
            height: h,
            logical_width: log_w,
            logical_height: log_h,
            geometry: FrameRect::full(log_w, log_h),
            input_bounds: FrameRect::full(log_w, log_h),
            pixels: pixels_ref.clone(),
        };
        let frame_unchanged = xwin.announced
            && !title_or_app_changed
            && xwin.latest_bgra.as_ref() == Some(&new_frame);
        if frame_unchanged {
            return;
        }
        let same_layout = xwin.latest_bgra.as_ref().is_some_and(|prev| {
            (
                prev.width,
                prev.height,
                prev.logical_width,
                prev.logical_height,
            ) == (w, h, log_w, log_h)
        });
        let surface_damage = self.take_surface_damage(&wl_surface.id());
        let damage = if same_layout {
            surface_damage
        } else {
            FrameDamage::Full
        };
        let Some(xwin) = self.x11_windows.get_mut(&window_id) else {
            return;
        };
        // A new buffer without damage: the client's contents are unchanged.
        if damage.is_empty() && xwin.announced && !title_or_app_changed {
            xwin.latest_bgra = Some(new_frame);
            return;
        }

        xwin.last_title = title.clone();
        xwin.last_app_id = app_id.clone();
        xwin.last_width = log_w;
        xwin.last_height = log_h;
        xwin.latest_bgra = Some(new_frame.clone());

        let announcing = !xwin.announced;
        if announcing {
            xwin.announced = true;
            let ssd = xwin.server_side_decoration;
            let _ = self.event_tx.send(CompositorEvent::WindowCreated {
                window_id,
                title: title.clone(),
                app_id: app_id.clone(),
                width: log_w,
                height: log_h,
            });
            let _ = self.event_tx.send(CompositorEvent::SetDecorationMode {
                window_id,
                server_side: ssd,
            });

            // Link to the launched app that owns this window's process, or emit a standalone
            // window AppState. (The Wayland client here is Xwayland, so use the X11 pid.)
            let x11_pid = xwin.surface.pid().and_then(|p| i32::try_from(p).ok());
            let matched_launch =
                claim_launch_for_window(&mut self.launched_apps, x11_pid, window_id);
            if let Some((lid, lname)) = matched_launch {
                let _ = self.event_tx.send(CompositorEvent::AppState {
                    launch_id: lid,
                    name: lname,
                    state: LaunchState::Running,
                });
                let _ = self.event_tx.send(CompositorEvent::AppWindow {
                    launch_id: lid,
                    window_id,
                });
            } else if let Some(xwin_mut) = self.x11_windows.get_mut(&window_id) {
                xwin_mut.has_window_entry = true;
                let _ = self.event_tx.send(CompositorEvent::AppState {
                    launch_id: WINDOW_LAUNCH_ID_BASE | window_id,
                    name: title,
                    state: LaunchState::Running,
                });
            }
        } else {
            if title_or_app_changed {
                let _ = self.event_tx.send(CompositorEvent::WindowCreated {
                    window_id,
                    title,
                    app_id,
                    width: log_w,
                    height: log_h,
                });
            }
            if size_changed {
                let _ = self.event_tx.send(CompositorEvent::WindowConfigured {
                    window_id,
                    width: log_w,
                    height: log_h,
                    scale_factor: x11_scale,
                });
            }
        }

        let _ = self.event_tx.send(CompositorEvent::FrameCommitted {
            window_id,
            width: new_frame.width,
            height: new_frame.height,
            logical_width: new_frame.logical_width,
            logical_height: new_frame.logical_height,
            geometry: new_frame.geometry,
            input_bounds: new_frame.input_bounds,
            pixels: new_frame.pixels,
            damage,
        });
        if announcing {
            self.sync_dialog_of(window_id);
        }
    }

    fn recomposite_x11_popup(&mut self, window_id: WindowId, wl_surface: &WlSurface) {
        let Some((w, h, pixels_ref)) = self.surface_buffers.get(&wl_surface.id()) else {
            return;
        };
        let (w, h) = (*w, *h);
        if w == 0 || h == 0 {
            return;
        }
        let x11_scale = sanitize_scale(self.xwayland_scale);
        let log_w = ((w as f64 / x11_scale).round() as u32).max(1);
        let log_h = ((h as f64 / x11_scale).round() as u32).max(1);
        let Some(xpop) = self.x11_popups.get_mut(&window_id) else {
            return;
        };
        let new_frame = CachedFrame {
            width: w,
            height: h,
            logical_width: log_w,
            logical_height: log_h,
            geometry: FrameRect::full(log_w, log_h),
            input_bounds: FrameRect::full(log_w, log_h),
            pixels: pixels_ref.clone(),
        };
        if xpop.announced && xpop.latest_bgra.as_ref() == Some(&new_frame) {
            return;
        }
        let popup_bgra = (*new_frame.pixels.to_cpu_bgra()).clone();
        xpop.latest_bgra = Some(new_frame.clone());
        if !xpop.announced {
            xpop.announced = true;
            debug!(
                window_id,
                parent_id = xpop.parent_id,
                x = xpop.rel_pos.0,
                y = xpop.rel_pos.1,
                w,
                h,
                log_w,
                log_h,
                "emitting PopupCreated for X11 popup"
            );
            let _ = self.event_tx.send(CompositorEvent::PopupCreated {
                window_id,
                parent_id: xpop.parent_id,
                x: xpop.rel_pos.0,
                y: xpop.rel_pos.1,
                width: log_w,
                height: log_h,
            });
        }
        let _ = self.event_tx.send(CompositorEvent::PopupFrame {
            window_id,
            width: new_frame.width,
            height: new_frame.height,
            logical_width: new_frame.logical_width,
            logical_height: new_frame.logical_height,
            geometry: new_frame.geometry,
            input_bounds: new_frame.input_bounds,
            bgra: popup_bgra,
        });
    }

    fn find_x11_parent(&self, window: &X11Surface) -> Option<(WindowId, Rectangle<i32, Logical>)> {
        if let Some(transient_x11) = window.is_transient_for() {
            if let Some(&pid) = self.x11_id_by_win.get(&transient_x11) {
                if let Some(parent) = self.x11_windows.get(&pid).filter(|p| p.announced) {
                    return Some((pid, parent.geo));
                }
            }
        }
        if let Some(pid) = window.pid() {
            if let Some(focused_id) = self.last_focused_x11_window_id {
                if let Some(parent) = self.x11_windows.get(&focused_id).filter(|p| p.announced) {
                    if parent.surface.pid() == Some(pid) {
                        return Some((focused_id, parent.geo));
                    }
                }
            }
            for (&wid, parent) in &self.x11_windows {
                if parent.announced && parent.surface.pid() == Some(pid) {
                    return Some((wid, parent.geo));
                }
            }
        }
        if let Some(focused_id) = self.last_focused_x11_window_id {
            if let Some(parent) = self.x11_windows.get(&focused_id).filter(|p| p.announced) {
                return Some((focused_id, parent.geo));
            }
        }
        self.x11_windows
            .iter()
            .find(|(_, parent)| parent.announced)
            .map(|(&wid, parent)| (wid, parent.geo))
    }

    fn remove_x11_window(&mut self, x11_win: X11Window) {
        let Some(window_id) = self.x11_id_by_win.remove(&x11_win) else {
            return;
        };
        if let Some(xwin) = self.x11_windows.remove(&window_id) {
            if let Some(wl) = xwin.surface.wl_surface() {
                self.surface_to_window.remove(&wl.id());
                self.forget_surface_buffer(&wl.id());
            }
            if self.last_focused_x11_window_id == Some(window_id) {
                self.last_focused_x11_window_id = self.x11_windows.keys().next().copied();
            }
            if xwin.has_window_entry {
                let _ = self.event_tx.send(CompositorEvent::AppState {
                    launch_id: WINDOW_LAUNCH_ID_BASE | window_id,
                    name: xwin.last_title,
                    state: LaunchState::Exited(0),
                });
            }
            if xwin.announced {
                let _ = self
                    .event_tx
                    .send(CompositorEvent::WindowClosed { window_id });
            }
            self.close_child_x11_popups(window_id);
            self.release_tools_for_window(window_id);
            self.resync_dialogs();
        } else if let Some(xpop) = self.x11_popups.remove(&window_id) {
            debug!(
                window_id,
                x11_win,
                announced = xpop.announced,
                "removing X11 popup"
            );
            if let Some(wl) = xpop.surface.wl_surface() {
                self.surface_to_window.remove(&wl.id());
                self.forget_surface_buffer(&wl.id());
            }
            if xpop.announced {
                let _ = self
                    .event_tx
                    .send(CompositorEvent::WindowClosed { window_id });
            }
            self.close_child_x11_popups(window_id);
            self.release_tools_for_window(window_id);
        }
    }
}

impl PrimarySelectionHandler for AppState {
    fn primary_selection_state(&mut self) -> &mut PrimarySelectionState {
        &mut self.primary_selection_state
    }
}

impl XWaylandShellHandler for AppState {
    fn xwayland_shell_state(&mut self) -> &mut XWaylandShellState {
        &mut self.xwayland_shell_state
    }

    fn surface_associated(&mut self, _xwm: XwmId, wl_surface: WlSurface, surface: X11Surface) {
        let x11_win = surface.window_id();
        debug!(
            x11_win,
            wl_id = ?wl_surface.id(),
            tracked = self.x11_id_by_win.contains_key(&x11_win),
            "XWayland surface_associated"
        );
        if let Some(&window_id) = self.x11_id_by_win.get(&x11_win) {
            self.surface_to_window.insert(wl_surface.id(), window_id);
            if self.x11_windows.contains_key(&window_id) {
                if let Some(keyboard) = self.seat.get_keyboard() {
                    let target = KeyboardFocusTarget::X11(surface.clone());
                    if keyboard.current_focus().as_ref() != Some(&target) {
                        keyboard.set_focus(self, Some(target), SERIAL_COUNTER.next_serial());
                    }
                }
                self.recomposite_x11_window(window_id, &wl_surface);
            } else if self.x11_popups.contains_key(&window_id) {
                self.recomposite_x11_popup(window_id, &wl_surface);
            }
        }
    }
}

fn x11_app_id(class: &str, instance: &str) -> String {
    if !class.is_empty() && !instance.is_empty() && class.eq_ignore_ascii_case(instance) {
        instance.to_string()
    } else if !class.is_empty() {
        class.to_string()
    } else {
        instance.to_string()
    }
}

fn x11_resize_edge_to_xdg(edge: X11ResizeEdge) -> u32 {
    match edge {
        X11ResizeEdge::Top => xdg_toplevel::ResizeEdge::Top as u32,
        X11ResizeEdge::Bottom => xdg_toplevel::ResizeEdge::Bottom as u32,
        X11ResizeEdge::Left => xdg_toplevel::ResizeEdge::Left as u32,
        X11ResizeEdge::Right => xdg_toplevel::ResizeEdge::Right as u32,
        X11ResizeEdge::TopLeft => xdg_toplevel::ResizeEdge::TopLeft as u32,
        X11ResizeEdge::TopRight => xdg_toplevel::ResizeEdge::TopRight as u32,
        X11ResizeEdge::BottomLeft => xdg_toplevel::ResizeEdge::BottomLeft as u32,
        X11ResizeEdge::BottomRight => xdg_toplevel::ResizeEdge::BottomRight as u32,
    }
}

impl XwmHandler for AppState {
    fn xwm_state(&mut self, _xwm: XwmId) -> &mut X11Wm {
        self.xwm.as_mut().expect("X11Wm not initialized")
    }

    fn new_window(&mut self, _xwm: XwmId, _window: X11Surface) {}

    fn new_override_redirect_window(&mut self, _xwm: XwmId, _window: X11Surface) {}

    fn map_window_request(&mut self, _xwm: XwmId, window: X11Surface) {
        let x11_win = window.window_id();
        if self.x11_id_by_win.contains_key(&x11_win) {
            let _ = window.set_mapped(true);
            return;
        }
        if window.window_type() == Some(WmWindowType::Dnd) {
            // A drag icon, not shown (see `mapped_override_redirect_window`).
            let _ = window.set_mapped(true);
            return;
        }
        let mut geo = window.last_configure();
        let is_popup_type = matches!(
            window.window_type(),
            Some(
                WmWindowType::PopupMenu
                    | WmWindowType::DropdownMenu
                    | WmWindowType::Menu
                    | WmWindowType::Tooltip
                    | WmWindowType::Notification
            )
        );
        if is_popup_type {
            if let Some((parent_id, parent_geo)) = self.find_x11_parent(&window) {
                if let Err(err) = window.set_mapped(true) {
                    warn!(error = ?err, x11_win, "failed to map X11 popup window");
                    return;
                }
                if geo.size.w > 0 && geo.size.h > 0 {
                    let _ = window.configure(geo);
                }
                let window_id = self.alloc_window_id();
                let wl_opt = window.wl_surface();
                if let Some(ref wl) = wl_opt {
                    self.surface_to_window.insert(wl.id(), window_id);
                }
                self.x11_id_by_win.insert(x11_win, window_id);
                let rel_pos = (geo.loc.x - parent_geo.loc.x, geo.loc.y - parent_geo.loc.y);
                debug!(
                    window_id,
                    parent_id,
                    x11_win,
                    ?rel_pos,
                    w = geo.size.w,
                    h = geo.size.h,
                    "mapped managed X11 popup window"
                );
                self.x11_popups.insert(
                    window_id,
                    TrackedX11Popup {
                        window_id,
                        parent_id,
                        surface: window,
                        geo,
                        rel_pos,
                        announced: false,
                        latest_bgra: None,
                    },
                );
                if let Some(wl) = wl_opt {
                    self.recomposite_x11_popup(window_id, &wl);
                }
                return;
            }
        }

        if geo.size.w <= 0 {
            geo.size.w = 800;
        }
        if geo.size.h <= 0 {
            geo.size.h = 600;
        }
        let (px, py) = self.alloc_x11_position(geo.size.w, geo.size.h);
        geo.loc = (px, py).into();

        // Before the window is activated, which replaces its `_NET_WM_STATE`.
        let modal_at_map = self
            .x11_display
            .as_ref()
            .is_some_and(|d| d.is_modal(x11_win));
        if let Err(err) = window.set_mapped(true) {
            warn!(error = ?err, x11_win, "failed to map X11 window");
            return;
        }
        let _ = window.configure(geo);
        let _ = window.set_activated(true);
        if let Some(xwm) = self.xwm.as_mut() {
            let _ = xwm.raise_window(&window);
        }
        if let Some(keyboard) = self.seat.get_keyboard() {
            keyboard.set_focus(
                self,
                Some(KeyboardFocusTarget::X11(window.clone())),
                SERIAL_COUNTER.next_serial(),
            );
        }

        let window_id = self.alloc_window_id();
        // Smithay's `X11Surface::is_decorated()` returns `true` when the X11 client
        // draws its own decorations (`_MOTIF_WM_HINTS` decorations == 0), so SSD is the inverse.
        let is_csd = window.is_decorated();
        let ssd = !is_csd;
        debug!(
            window_id,
            x11_win,
            class = %window.class(),
            instance = %window.instance(),
            is_csd,
            ssd,
            "X11 map_window_request decoration mode"
        );
        let wl_opt = window.wl_surface();
        if let Some(ref wl) = wl_opt {
            self.surface_to_window.insert(wl.id(), window_id);
        }
        self.x11_id_by_win.insert(x11_win, window_id);
        self.last_focused_x11_window_id = Some(window_id);
        self.x11_windows.insert(
            window_id,
            TrackedX11Window {
                window_id,
                surface: window,
                geo,
                last_title: String::new(),
                last_app_id: String::new(),
                last_width: geo.size.w as u32,
                last_height: geo.size.h as u32,
                server_side_decoration: ssd,
                announced: false,
                has_window_entry: false,
                dialog_of: DialogOf::default(),
                modal_at_map,
                latest_bgra: None,
            },
        );
        if let Some(wl) = wl_opt {
            self.recomposite_x11_window(window_id, &wl);
        }
        // Dialogs mapped before this window can now be linked to it.
        self.resync_dialogs();
    }

    fn mapped_override_redirect_window(&mut self, _xwm: XwmId, window: X11Surface) {
        let x11_win = window.window_id();
        if self.x11_id_by_win.contains_key(&x11_win) {
            return;
        }
        if window.window_type() == Some(WmWindowType::Dnd) {
            // A drag icon that follows the pointer. Shown as a popup it would be under the
            // client's pointer and take its focus (ending the drag continued there); Wayland
            // drag icons are not shown either.
            return;
        }
        let geo = window.last_configure();
        let window_id = self.alloc_window_id();
        let wl_opt = window.wl_surface();
        if let Some(ref wl) = wl_opt {
            self.surface_to_window.insert(wl.id(), window_id);
        }
        self.x11_id_by_win.insert(x11_win, window_id);

        if let Some((parent_id, parent_geo)) = self.find_x11_parent(&window) {
            let rel_pos = (geo.loc.x - parent_geo.loc.x, geo.loc.y - parent_geo.loc.y);
            debug!(
                window_id,
                parent_id,
                x11_win,
                win_type = ?window.window_type(),
                ?geo,
                ?parent_geo,
                ?rel_pos,
                has_wl = wl_opt.is_some(),
                "mapped X11 override-redirect popup"
            );
            self.x11_popups.insert(
                window_id,
                TrackedX11Popup {
                    window_id,
                    parent_id,
                    surface: window,
                    geo,
                    rel_pos,
                    announced: false,
                    latest_bgra: None,
                },
            );
            if let Some(wl) = wl_opt {
                self.recomposite_x11_popup(window_id, &wl);
            }
        } else {
            // Orphaned override-redirect window (e.g., splash screen or dmenu) -> borderless toplevel.
            self.x11_windows.insert(
                window_id,
                TrackedX11Window {
                    window_id,
                    surface: window,
                    geo,
                    last_title: String::new(),
                    last_app_id: String::new(),
                    last_width: geo.size.w.max(1) as u32,
                    last_height: geo.size.h.max(1) as u32,
                    server_side_decoration: false,
                    announced: false,
                    has_window_entry: false,
                    dialog_of: DialogOf::default(),
                    // Override-redirect: not managed, so never modal.
                    modal_at_map: false,
                    latest_bgra: None,
                },
            );
            if let Some(wl) = wl_opt {
                self.recomposite_x11_window(window_id, &wl);
            }
            // It can be a dialog's parent too.
            self.resync_dialogs();
        }
    }

    fn unmapped_window(&mut self, _xwm: XwmId, window: X11Surface) {
        self.remove_x11_window(window.window_id());
    }

    fn destroyed_window(&mut self, _xwm: XwmId, window: X11Surface) {
        self.remove_x11_window(window.window_id());
    }

    fn configure_request(
        &mut self,
        _xwm: XwmId,
        window: X11Surface,
        x: Option<i32>,
        y: Option<i32>,
        w: Option<u32>,
        h: Option<u32>,
        _reorder: Option<Reorder>,
    ) {
        let mut geo = window.last_configure();
        if let Some(x) = x {
            geo.loc.x = x;
        }
        if let Some(y) = y {
            geo.loc.y = y;
        }
        if let Some(w) = w {
            geo.size.w = w.max(1) as i32;
        }
        if let Some(h) = h {
            geo.size.h = h.max(1) as i32;
        }
        self.ensure_virtual_output_size(geo.loc.x + geo.size.w + 64, geo.loc.y + geo.size.h + 64);
        let _ = window.configure(geo);
        if let Some(&wid) = self.x11_id_by_win.get(&window.window_id()) {
            if let Some(xwin) = self.x11_windows.get_mut(&wid) {
                xwin.geo = geo;
            }
        }
    }

    fn configure_notify(
        &mut self,
        _xwm: XwmId,
        window: X11Surface,
        geometry: Rectangle<i32, Logical>,
        _above: Option<X11Window>,
    ) {
        let Some(&wid) = self.x11_id_by_win.get(&window.window_id()) else {
            return;
        };
        if let Some(xwin) = self.x11_windows.get_mut(&wid) {
            xwin.geo = geometry;
        } else if let Some(xpop) = self.x11_popups.get(&wid) {
            let parent_id = xpop.parent_id;
            let parent_loc = self
                .x11_windows
                .get(&parent_id)
                .map(|p| p.geo.loc)
                .unwrap_or_else(|| (0, 0).into());
            let new_rel = (geometry.loc.x - parent_loc.x, geometry.loc.y - parent_loc.y);
            if let Some(xpop_mut) = self.x11_popups.get_mut(&wid) {
                let changed = xpop_mut.rel_pos != new_rel || xpop_mut.geo.size != geometry.size;
                xpop_mut.geo = geometry;
                xpop_mut.rel_pos = new_rel;
                if xpop_mut.announced && changed {
                    let _ = self.event_tx.send(CompositorEvent::PopupRepositioned {
                        window_id: wid,
                        x: new_rel.0,
                        y: new_rel.1,
                        width: geometry.size.w.max(1) as u32,
                        height: geometry.size.h.max(1) as u32,
                    });
                }
            }
        }
    }

    fn property_notify(&mut self, _xwm: XwmId, window: X11Surface, property: WmWindowProperty) {
        if property == WmWindowProperty::TransientFor {
            if let Some(&wid) = self.x11_id_by_win.get(&window.window_id()) {
                self.sync_dialog_of(wid);
            }
            return;
        }
        if !matches!(
            property,
            WmWindowProperty::Title | WmWindowProperty::Class | WmWindowProperty::MotifHints
        ) {
            return;
        }
        let Some(&wid) = self.x11_id_by_win.get(&window.window_id()) else {
            return;
        };
        let Some(xwin) = self.x11_windows.get_mut(&wid) else {
            return;
        };
        if property == WmWindowProperty::MotifHints {
            let is_csd = window.is_decorated();
            let ssd = !is_csd;
            debug!(
                window_id = wid,
                class = %window.class(),
                instance = %window.instance(),
                is_csd,
                ssd,
                prev_ssd = xwin.server_side_decoration,
                "X11 MotifHints updated"
            );
            if ssd != xwin.server_side_decoration {
                xwin.server_side_decoration = ssd;
                if xwin.announced {
                    let _ = self.event_tx.send(CompositorEvent::SetDecorationMode {
                        window_id: wid,
                        server_side: ssd,
                    });
                }
            }
            return;
        }
        let mut title = window.title();
        let app_id = x11_app_id(&window.class(), &window.instance());
        if title.is_empty() {
            title = if !app_id.is_empty() {
                app_id.clone()
            } else {
                format!("X11 Window #{wid}")
            };
        }
        if title != xwin.last_title || app_id != xwin.last_app_id {
            xwin.last_title = title.clone();
            xwin.last_app_id = app_id.clone();
            if xwin.announced {
                let _ = self.event_tx.send(CompositorEvent::WindowCreated {
                    window_id: wid,
                    title,
                    app_id,
                    width: xwin.last_width,
                    height: xwin.last_height,
                });
            }
        }
    }

    fn maximize_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(&window_id) = self.x11_id_by_win.get(&window.window_id()) {
            let _ = self.event_tx.send(CompositorEvent::SetMaximized {
                window_id,
                maximized: true,
            });
        }
    }

    fn unmaximize_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(&window_id) = self.x11_id_by_win.get(&window.window_id()) {
            let _ = self.event_tx.send(CompositorEvent::SetMaximized {
                window_id,
                maximized: false,
            });
        }
    }

    fn fullscreen_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(&window_id) = self.x11_id_by_win.get(&window.window_id()) {
            let _ = self.event_tx.send(CompositorEvent::SetFullscreen {
                window_id,
                fullscreen: true,
            });
        }
    }

    fn unfullscreen_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(&window_id) = self.x11_id_by_win.get(&window.window_id()) {
            let _ = self.event_tx.send(CompositorEvent::SetFullscreen {
                window_id,
                fullscreen: false,
            });
        }
    }

    fn minimize_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(&window_id) = self.x11_id_by_win.get(&window.window_id()) {
            let _ = self
                .event_tx
                .send(CompositorEvent::SetMinimized { window_id });
        }
    }

    fn move_request(&mut self, _xwm: XwmId, window: X11Surface, _button: u32) {
        if let Some(&window_id) = self.x11_id_by_win.get(&window.window_id()) {
            let _ = self.event_tx.send(CompositorEvent::StartMove { window_id });
        }
    }

    fn resize_request(
        &mut self,
        _xwm: XwmId,
        window: X11Surface,
        _button: u32,
        resize_edge: X11ResizeEdge,
    ) {
        if let Some(&window_id) = self.x11_id_by_win.get(&window.window_id()) {
            let _ = self.event_tx.send(CompositorEvent::StartResize {
                window_id,
                edge: x11_resize_edge_to_xdg(resize_edge),
            });
        }
    }

    fn allow_selection_access(&mut self, _xwm: XwmId, _selection: SelectionTarget) -> bool {
        true
    }

    fn send_selection(
        &mut self,
        _xwm: XwmId,
        selection: SelectionTarget,
        mime_type: String,
        fd: OwnedFd,
    ) {
        let owner = match selection {
            SelectionTarget::Clipboard => self.clipboard_owner,
            SelectionTarget::Primary => self.primary_owner,
        };
        match owner {
            SelectionOwner::RemoteHost => match selection {
                SelectionTarget::Clipboard => self.serve_host_clipboard(&mime_type, fd),
                SelectionTarget::Primary => {
                    if let Some(bytes) = self.primary_text.clone().map(String::into_bytes) {
                        std::thread::spawn(move || write_selection_fd_timeout(fd, &bytes));
                    }
                }
            },
            SelectionOwner::WaylandClient => match selection {
                SelectionTarget::Clipboard => {
                    let _ = request_data_device_client_selection(&self.seat, mime_type, fd);
                    let _ = self.display_handle.flush_clients();
                }
                SelectionTarget::Primary => {
                    let _ = request_primary_client_selection(&self.seat, mime_type, fd);
                    let _ = self.display_handle.flush_clients();
                }
            },
            SelectionOwner::X11Client | SelectionOwner::None => {}
        }
    }

    fn new_selection(&mut self, _xwm: XwmId, selection: SelectionTarget, mime_types: Vec<String>) {
        match selection {
            SelectionTarget::Clipboard => {
                self.clipboard_owner = SelectionOwner::X11Client;
                self.clipboard_data = None;
                self.owned_clipboard_offer = None;
                set_data_device_selection(&self.display_handle, &self.seat, mime_types.clone(), ());
            }
            SelectionTarget::Primary => {
                self.primary_owner = SelectionOwner::X11Client;
                self.primary_text = None;
                set_primary_selection(&self.display_handle, &self.seat, mime_types.clone(), ());
            }
        }

        if selection == SelectionTarget::Clipboard {
            if let Some(req) = ClipboardRequest::for_mimes(&mime_types) {
                self.owned_clipboard_offer = Some(req.offer_id);
                let display = self.x11_display.clone();
                req.spawn_reader(self.event_tx.clone(), |mime, fd| {
                    let Some(display) = display.clone() else {
                        return false;
                    };
                    // Text is only sent along when small: stop reading just past the
                    // limit instead of buffering huge text.
                    let max = if pick_preferred_text_mime(std::slice::from_ref(&mime)).is_some() {
                        oriel_proto::selection::INLINE_TEXT_MAX + 1
                    } else {
                        usize::MAX
                    };
                    std::thread::spawn(move || display.read_clipboard_to(&mime, &fd, max));
                    true
                });
            }
        } else if let Some(mime) = pick_preferred_text_mime(&mime_types) {
            if let Ok((read_pipe, write_pipe)) = std::io::pipe() {
                let write_fd: OwnedFd = write_pipe.into();
                if let Some(xwm) = self.xwm.as_mut() {
                    if xwm.send_selection(selection, mime, write_fd).is_ok() {
                        let event_tx = self.event_tx.clone();
                        let read_fd: OwnedFd = read_pipe.into();
                        std::thread::spawn(move || {
                            if let Some(text) = read_selection_fd_bounded(read_fd) {
                                let _ =
                                    event_tx.send(CompositorEvent::PrimarySelectionText { text });
                            }
                        });
                    }
                }
            }
        }
    }

    fn cleared_selection(&mut self, _xwm: XwmId, selection: SelectionTarget) {
        match selection {
            SelectionTarget::Clipboard => {
                if self.clipboard_owner == SelectionOwner::X11Client {
                    self.clipboard_owner = SelectionOwner::None;
                }
            }
            SelectionTarget::Primary => {
                if self.primary_owner == SelectionOwner::X11Client {
                    self.primary_owner = SelectionOwner::None;
                }
            }
        }
    }

    fn disconnected(&mut self, _xwm: XwmId) {
        warn!("X11Wm lost connection to XWayland; clearing X11 session state");
        self.cleanup_xwayland_state();
    }
}

impl DataDeviceHandler for AppState {
    fn data_device_state(&mut self) -> &mut DataDeviceState {
        &mut self.data_device_state
    }
}

impl WaylandDndGrabHandler for AppState {
    fn dnd_requested<S: Source>(
        &mut self,
        source: S,
        _icon: Option<WlSurface>,
        seat: Seat<Self>,
        serial: Serial,
        type_: GrabType,
    ) {
        match type_ {
            GrabType::Pointer => {
                let Some(pointer) = seat.get_pointer() else {
                    return source.cancel();
                };
                let Some(start_data) = pointer.grab_start_data() else {
                    return source.cancel();
                };
                let focus = start_data.focus.clone();
                let grab = DnDGrab::new_pointer(&self.display_handle, start_data, source, seat);
                pointer.set_grab(self, grab, serial, Focus::Keep);
                // Enter the drag's own surface now, rather than on the next move: a move off
                // the window right away would enter no surface, and `note_drag_source`
                // (which offers the drag to the client) runs on enter.
                let location = pointer.current_location();
                let time = InputTime::from_millis(self.start_time.elapsed().as_millis() as u32);
                pointer.motion(
                    self,
                    focus,
                    &MotionEvent {
                        location,
                        serial,
                        time,
                    },
                );
                pointer.frame(self);
            }
            GrabType::Touch => {
                let Some(touch) = seat.get_touch() else {
                    return source.cancel();
                };
                let Some(start_data) = touch.grab_start_data() else {
                    return source.cancel();
                };
                let grab = DnDGrab::new_touch(&self.display_handle, start_data, source, seat);
                touch.set_grab(self, grab, serial);
            }
        }
    }
}

impl DndGrabHandler for AppState {
    fn dropped(
        &mut self,
        _target: Option<DndTarget<'_, Self>>,
        _validated: bool,
        _seat: Seat<Self>,
        _location: Point<f64, Logical>,
    ) {
        self.end_session_drag();
    }

    fn cancelled(&mut self, _seat: Seat<Self>, _location: Point<f64, Logical>) {
        self.end_session_drag();
    }
}

impl AppState {
    /// A drag grab in the session ended (dropped or cancelled).
    fn end_session_drag(&mut self) {
        self.outgoing_drag = None;
        self.seen_drag_source = None;
        self.x11_drag_settling = None;
        if !self.host_drag_active() {
            self.host_drag = None;
        }
    }
}

impl OutputHandler for AppState {}
impl TabletSeatHandler for AppState {
    type ToolFocus = PointerFocusTarget;

    fn tablet_tool_image(&mut self, tool: &TabletToolDescriptor, image: CursorImageStatus) {
        let Some((&tool_id, _)) = self
            .tablet_tools
            .iter()
            .find(|(_, t)| &t.descriptor == tool)
        else {
            return;
        };
        match image {
            CursorImageStatus::Hidden => {
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.cursor_surface = None;
                    t.last_cursor_bitmap = None;
                }
                let _ = self.event_tx.send(CompositorEvent::TabletToolCursorUpdate {
                    tool_id,
                    visible: false,
                    shape_name: String::new(),
                });
            }
            CursorImageStatus::Named(icon) => {
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.cursor_surface = None;
                    t.last_cursor_bitmap = None;
                }
                let _ = self.event_tx.send(CompositorEvent::TabletToolCursorUpdate {
                    tool_id,
                    visible: true,
                    shape_name: icon.name().to_string(),
                });
            }
            CursorImageStatus::Surface(surf) => {
                let win_id = self
                    .tablet_tools
                    .get(&tool_id)
                    .and_then(|t| t.current_window_id)
                    .unwrap_or(self.focused_window_id);
                let scale = self
                    .windows
                    .get(&win_id)
                    .map(|w| w.scale_factor)
                    .unwrap_or(self.display_scale);
                Self::apply_surface_tree_scale(&surf, scale);
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.cursor_surface = Some(surf.clone());
                }
                if self.surface_buffers.contains_key(&surf.id()) {
                    self.emit_tablet_cursor_surface_bitmap(tool_id, &surf);
                } else {
                    if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                        t.last_cursor_bitmap = None;
                    }
                    let _ = self.event_tx.send(CompositorEvent::TabletToolCursorUpdate {
                        tool_id,
                        visible: true,
                        shape_name: "default".to_string(),
                    });
                }
            }
        }
    }
}
impl PointerConstraintsHandler for AppState {}

impl AppState {
    fn handle_tablet_added(
        &mut self,
        tablet_id: u32,
        name: String,
        usb_id: Option<(u32, u32)>,
        path: Option<String>,
    ) {
        if !self.tablets.contains_key(&tablet_id) && self.tablets.len() >= MAX_TABLETS {
            warn!(tablet_id, "ignoring tablet: max tablet count reached");
            return;
        }
        if let Some((old_desc, _)) = self.tablets.remove(&tablet_id) {
            self.seat.tablet_seat().remove_tablet(&old_desc);
        }
        // NOTE: Smithay's `WpTabletHandle::new_instance` emits `wp_tablet.id(usb_id.0, usb_id.1)`
        // and the `zwp_tablet_v2::id` protocol event takes `(vid, pid)`, so keep `(vid, pid)` order
        // here despite Smithay's doc comment on `TabletDescriptor::usb_id`.
        let name = oriel_proto::sanitize_tablet_string(name);
        let path = path
            .map(oriel_proto::sanitize_tablet_string)
            .filter(|s| !s.is_empty());
        let mut desc = TabletDescriptor {
            name,
            usb_id,
            syspath: path.map(PathBuf::from),
        };
        if self.tablets.values().any(|(d, _)| d == &desc) {
            desc.syspath = Some(PathBuf::from(format!("/oriel/tablet/{tablet_id}")));
        }
        let tablet = self
            .seat
            .tablet_seat()
            .add_wp_tablet(&self.display_handle, &desc);
        debug!(tablet_id, name = %desc.name, ?desc.usb_id, "tablet added");
        self.tablets.insert(tablet_id, (desc, tablet));
    }

    fn handle_tablet_removed(&mut self, tablet_id: u32) {
        if let Some((desc, _)) = self.tablets.remove(&tablet_id) {
            self.seat.tablet_seat().remove_tablet(&desc);
            debug!(tablet_id, "tablet removed");
        }
    }

    fn handle_tablet_tool_added(
        &mut self,
        tool_id: u32,
        tool_type: TabletToolType,
        hardware_serial: u64,
        hardware_id_wacom: u64,
        capabilities: u32,
    ) {
        if !self.tablet_tools.contains_key(&tool_id) && self.tablet_tools.len() >= MAX_TABLET_TOOLS
        {
            warn!(tool_id, "ignoring tablet tool: max tool count reached");
            return;
        }
        if self.tablet_tools.contains_key(&tool_id) {
            let serial = SERIAL_COUNTER.next_serial();
            let time_ms = self.start_time.elapsed().as_millis() as u32;
            self.handle_tablet_tool_removed(tool_id, serial, time_ms);
        }
        let mut desc = TabletToolDescriptor {
            tool_type: tablet_tool_type_to_smithay(tool_type),
            hardware_serial,
            hardware_id_wacom,
            capabilities: tablet_caps_to_smithay(capabilities),
        };
        if self.tablet_tools.values().any(|t| t.descriptor == desc) {
            let mut candidate = hardware_serial ^ ((tool_id as u64) << 32) ^ 0x5442_4c54;
            while self
                .tablet_tools
                .values()
                .any(|t| t.descriptor.hardware_serial == candidate)
            {
                candidate = candidate.wrapping_add(1);
            }
            desc.hardware_serial = candidate;
        }
        let dh = self.display_handle.clone();
        let tablet_seat = self.seat.tablet_seat();
        let handle = tablet_seat.add_wp_tool(self, &dh, &desc);
        debug!(tool_id, ?desc.tool_type, desc.hardware_serial, "tablet tool added");
        self.tablet_tools.insert(
            tool_id,
            ServerTabletTool {
                descriptor: desc,
                handle,
                in_proximity: false,
                active_tablet_id: None,
                current_window_id: None,
                last_pos: None,
                emulating_pointer: false,
                emulated_tip_down: false,
                emulated_buttons: HashSet::new(),
                native_tip_down: false,
                native_buttons: HashSet::new(),
                cursor_surface: None,
                last_cursor_bitmap: None,
            },
        );
    }

    fn release_tablet_emulation(&mut self, tool_id: u32, serial: Serial, time_ms: u32) {
        let Some(tool) = self.tablet_tools.get_mut(&tool_id) else {
            return;
        };
        if !tool.emulating_pointer {
            return;
        }
        let mut held: Vec<u32> = tool.emulated_buttons.drain().collect();
        let was_tip = std::mem::take(&mut tool.emulated_tip_down);
        if was_tip && !held.contains(&BTN_LEFT) {
            held.push(BTN_LEFT);
        }
        tool.emulating_pointer = false;
        for button in held {
            if !self.pressed_buttons.contains(&button)
                && !self.any_emulated_tool_holds(Some(tool_id), button)
            {
                self.emit_raw_pointer_button(serial, time_ms, button, false);
            }
        }
        if let Some(pointer) = self.seat.get_pointer() {
            let location = pointer.current_location();
            pointer.motion(
                self,
                None,
                &MotionEvent {
                    location,
                    serial,
                    time: InputTime::from_millis(time_ms),
                },
            );
            pointer.frame(self);
        }
    }

    fn handle_tablet_tool_removed(&mut self, tool_id: u32, serial: Serial, time_ms: u32) {
        let Some(tool) = self.tablet_tools.get(&tool_id) else {
            return;
        };
        let desc = tool.descriptor.clone();
        let handle = tool.handle.clone();
        let was_emulating = tool.emulating_pointer;
        let was_in_prox = tool.in_proximity;
        if was_emulating {
            self.release_tablet_emulation(tool_id, serial, time_ms);
        } else if was_in_prox {
            let time = InputTime::from_millis(time_ms);
            handle.proximity_out(self, &ProximityOutEvent { serial, time });
            handle.frame(self, time);
        }
        self.tablet_tools.remove(&tool_id);
        self.seat.tablet_seat().remove_tool(&desc);
        debug!(tool_id, "tablet tool removed");
    }

    fn release_tools_for_window(&mut self, window_id: WindowId) {
        let matching: Vec<u32> = self
            .tablet_tools
            .iter()
            .filter_map(|(&tid, t)| (t.current_window_id == Some(window_id)).then_some(tid))
            .collect();
        if matching.is_empty() {
            return;
        }
        let serial = SERIAL_COUNTER.next_serial();
        let time_ms = self.start_time.elapsed().as_millis() as u32;
        let time = InputTime::from_millis(time_ms);
        for tool_id in matching {
            let Some((handle, was_emulating, was_in_prox)) = self
                .tablet_tools
                .get(&tool_id)
                .map(|t| (t.handle.clone(), t.emulating_pointer, t.in_proximity))
            else {
                continue;
            };
            if was_emulating {
                self.release_tablet_emulation(tool_id, serial, time_ms);
            } else if was_in_prox {
                handle.proximity_out(self, &ProximityOutEvent { serial, time });
                handle.frame(self, time);
            }
            if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                t.in_proximity = false;
                t.native_tip_down = false;
                t.native_buttons.clear();
                t.current_window_id = None;
                t.active_tablet_id = None;
                t.last_pos = None;
            }
        }
    }

    fn release_all_tablets_and_tools(&mut self, serial: Serial, time_ms: u32) {
        let tool_ids: Vec<u32> = self.tablet_tools.keys().copied().collect();
        for tool_id in tool_ids {
            self.handle_tablet_tool_removed(tool_id, serial, time_ms);
        }
        let tablet_ids: Vec<u32> = self.tablets.keys().copied().collect();
        for tablet_id in tablet_ids {
            self.handle_tablet_removed(tablet_id);
        }
    }

    fn handle_tablet_tool_frame(
        &mut self,
        frame: TabletToolFrame,
        serial: Serial,
        time_ms: u32,
    ) {
        let tool_id = frame.tool_id;
        let Some((handle, prev_tablet_id, prev_window_id, prev_pos, mut in_proximity, mut emulating_pointer)) =
            self.tablet_tools.get(&tool_id).map(|t| {
                (
                    t.handle.clone(),
                    t.active_tablet_id,
                    t.current_window_id,
                    t.last_pos,
                    t.in_proximity,
                    t.emulating_pointer,
                )
            })
        else {
            return;
        };

        let time = InputTime::from_millis(time_ms);
        let valid_motion = frame
            .motion
            .filter(|(x, y)| x.is_finite() && y.is_finite());

        let tablet_id = frame
            .proximity_in
            .map(|(tid, _)| tid)
            .or(prev_tablet_id);
        let window_id = frame
            .proximity_in
            .map(|(_, wid)| wid)
            .or(frame.window_id)
            .or(prev_window_id);
        let pos = valid_motion.or(prev_pos);

        if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
            if let Some(tid) = tablet_id {
                t.active_tablet_id = Some(tid);
            }
            if let Some(wid) = window_id {
                t.current_window_id = Some(wid);
            }
            if let Some(p) = pos {
                t.last_pos = Some(p);
            }
        }

        let (focus, location) = match (window_id, pos) {
            (Some(wid), Some((x, y))) => self.pointer_target(wid, x, y),
            _ => (None, (0.0, 0.0).into()),
        };

        if let Some((ref target, _)) = focus {
            let is_tablet_aware = target
                .wl_surface()
                .and_then(|s| self.display_handle.get_client(s.id()).ok())
                .is_some_and(|c| handle.client_tools(&c).next().is_some());
            if emulating_pointer && is_tablet_aware {
                self.release_tablet_emulation(tool_id, serial, time.millis());
                emulating_pointer = false;
            } else if !emulating_pointer && !is_tablet_aware {
                if in_proximity {
                    handle.proximity_out(self, &ProximityOutEvent { serial, time });
                    handle.frame(self, time);
                    in_proximity = false;
                    if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                        t.in_proximity = false;
                        t.native_tip_down = false;
                        t.native_buttons.clear();
                    }
                }
                emulating_pointer = true;
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.emulating_pointer = true;
                }
            }
        }

        if emulating_pointer {
            if let Some(wid) = window_id {
                self.focused_window_id = wid;
            }
            if frame.proximity_in.is_some() || valid_motion.is_some() {
                if let Some(p) = pos {
                    if let Some(wid) = window_id {
                        self.last_pointer_motion = Some((wid, p.0, p.1));
                    }
                }
                if let Some(pointer) = self.seat.get_pointer() {
                    pointer.motion(
                        self,
                        focus,
                        &MotionEvent {
                            location,
                            serial,
                            time,
                        },
                    );
                    pointer.frame(self);
                }
            }
            for &tip_down in frame
                .tip_events
                .iter()
                .take(oriel_proto::MAX_TABLET_EVENTS_PER_FRAME)
            {
                if let Some(wid) = window_id {
                    let emit = self.tablet_tools.get_mut(&tool_id).and_then(|t| {
                        oriel_proto::apply_tablet_emulated_tip(
                            &mut t.emulated_tip_down,
                            &t.emulated_buttons,
                            tip_down,
                        )
                    });
                    if let Some(pressed) = emit {
                        if pressed {
                            self.focused_window_id = wid;
                            self.focus_window_on_press(wid, serial);
                        }
                        if !self.pressed_buttons.contains(&BTN_LEFT)
                            && !self.any_emulated_tool_holds(Some(tool_id), BTN_LEFT)
                        {
                            self.emit_raw_pointer_button(serial, time.millis(), BTN_LEFT, pressed);
                        }
                    }
                }
            }
            for &(button, pressed) in frame
                .buttons
                .iter()
                .take(oriel_proto::MAX_TABLET_EVENTS_PER_FRAME)
            {
                if let (Some(wid), Some(ptr_btn)) =
                    (window_id, oriel_proto::map_stylus_button_to_pointer(button))
                {
                    let should_emit = self.tablet_tools.get_mut(&tool_id).is_some_and(|t| {
                        oriel_proto::apply_tablet_emulated_button(
                            t.emulated_tip_down,
                            &mut t.emulated_buttons,
                            ptr_btn,
                            pressed,
                        )
                    });
                    if should_emit {
                        if pressed {
                            self.focused_window_id = wid;
                            self.focus_window_on_press(wid, serial);
                        }
                        if !self.pressed_buttons.contains(&ptr_btn)
                            && !self.any_emulated_tool_holds(Some(tool_id), ptr_btn)
                        {
                            self.emit_raw_pointer_button(serial, time.millis(), ptr_btn, pressed);
                        }
                    }
                }
            }
            if let Some((degrees, clicks)) = frame.wheel {
                let has_deg = degrees.is_finite() && degrees != 0.0;
                if has_deg || clicks != 0 {
                    if let Some(pointer) = self.seat.get_pointer() {
                        let mut axis_frame = AxisFrame::new(time).source(AxisSource::Wheel);
                        if has_deg {
                            axis_frame = axis_frame.value(Axis::Vertical, degrees);
                        }
                        if clicks != 0 {
                            axis_frame =
                                axis_frame.v120(Axis::Vertical, clicks.saturating_mul(120));
                        }
                        pointer.axis(self, axis_frame);
                        pointer.frame(self);
                    }
                }
            }
            if frame.proximity_out {
                self.release_tablet_emulation(tool_id, serial, time.millis());
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.current_window_id = None;
                    t.active_tablet_id = None;
                    t.last_pos = None;
                }
            }
            return;
        }

        if let Some(wid) = window_id {
            self.focused_window_id = wid;
        }

        let mut axis = TabletAxisFrame::new();
        let mut has_axis = false;
        if let Some(p) = frame.pressure {
            axis = axis.pressure(oriel_proto::tablet_u16_to_unit_f64(p));
            has_axis = true;
        }
        if let Some(d) = frame.distance {
            axis = axis.distance(oriel_proto::tablet_u16_to_unit_f64(d));
            has_axis = true;
        }
        if let Some((tx, ty)) = frame.tilt {
            if tx.is_finite() && ty.is_finite() {
                axis = axis.tilt(tx, ty);
                has_axis = true;
            }
        }
        if let Some(rot) = frame.rotation {
            if rot.is_finite() {
                axis = axis.rotation(rot);
                has_axis = true;
            }
        }
        if let Some(s) = frame.slider {
            axis = axis.slider(oriel_proto::tablet_i16_to_signed_unit_f64(s));
            has_axis = true;
        }
        if let Some((deg, clicks)) = frame.wheel {
            if deg.is_finite() {
                axis = axis.wheel(deg, clicks);
                has_axis = true;
            }
        }
        let mut axis_frame = has_axis.then_some(axis);

        let mut did_proximity_in = false;
        if frame.proximity_in.is_some() || (!in_proximity && focus.is_some() && !frame.proximity_out)
        {
            if in_proximity && frame.proximity_in.is_some() && prev_window_id != window_id {
                handle.proximity_out(self, &ProximityOutEvent { serial, time });
                handle.frame(self, time);
                in_proximity = false;
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.in_proximity = false;
                    t.native_tip_down = false;
                    t.native_buttons.clear();
                }
            }
            let tablet = tablet_id
                .and_then(|tid| self.tablets.get(&tid))
                .map(|(_, t)| t.clone())
                .or_else(|| {
                    self.tablets
                        .iter()
                        .min_by_key(|(&id, _)| id)
                        .map(|(_, (_, t))| t.clone())
                });
            if let Some(tablet) = tablet {
                handle.proximity_in(
                    self,
                    focus.clone(),
                    tablet,
                    &ProximityInEvent {
                        location,
                        axis: axis_frame.take(),
                        serial,
                        time,
                    },
                );
                in_proximity = true;
                did_proximity_in = true;
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.in_proximity = true;
                }
            }
        }

        if in_proximity {
            if !did_proximity_in {
                if valid_motion.is_some() {
                    handle.motion(
                        self,
                        focus,
                        &TabletMotionEvent {
                            location,
                            serial,
                            time,
                        },
                    );
                }
                if let Some(ax) = axis_frame.take() {
                    handle.axis(self, ax);
                }
            }
            for &tip_down in frame
                .tip_events
                .iter()
                .take(oriel_proto::MAX_TABLET_EVENTS_PER_FRAME)
            {
                let changed = self.tablet_tools.get_mut(&tool_id).is_some_and(|t| {
                    let diff = t.native_tip_down != tip_down;
                    t.native_tip_down = tip_down;
                    diff
                });
                if !changed {
                    continue;
                }
                if tip_down {
                    if let Some(wid) = window_id {
                        self.focus_window_on_press(wid, serial);
                    }
                    handle.down(self, &TabletDownEvent { serial, time });
                } else {
                    handle.up(self, &TabletUpEvent { serial, time });
                }
            }
            for &(button, pressed) in frame
                .buttons
                .iter()
                .take(oriel_proto::MAX_TABLET_EVENTS_PER_FRAME)
            {
                let changed = self.tablet_tools.get_mut(&tool_id).is_some_and(|t| {
                    if pressed {
                        if t.native_buttons.len() >= oriel_proto::MAX_TABLET_BUTTONS {
                            false
                        } else {
                            t.native_buttons.insert(button)
                        }
                    } else {
                        t.native_buttons.remove(&button)
                    }
                });
                if !changed {
                    continue;
                }
                if pressed {
                    if let Some(wid) = window_id {
                        self.focus_window_on_press(wid, serial);
                    }
                }
                let state = if pressed {
                    ButtonState::Pressed
                } else {
                    ButtonState::Released
                };
                handle.button(
                    self,
                    &TabletButtonEvent {
                        serial,
                        button,
                        state,
                        time,
                    },
                );
            }
            if frame.proximity_out {
                handle.proximity_out(self, &ProximityOutEvent { serial, time });
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.in_proximity = false;
                    t.native_tip_down = false;
                    t.native_buttons.clear();
                }
            }
            handle.frame(self, time);
        }
        if frame.proximity_out {
            if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                t.in_proximity = false;
                t.native_tip_down = false;
                t.native_buttons.clear();
                t.current_window_id = None;
                t.active_tablet_id = None;
                t.last_pos = None;
            }
        }
    }
}

impl AppState {
    fn update_window_decoration_mode(
        &mut self,
        surface: &WlSurface,
        server_side: bool,
        record_pending: bool,
    ) {
        let surf_id = surface.id();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            if let Some(tracked) = self.windows.get_mut(&window_id) {
                if tracked.server_side_decoration != server_side {
                    tracked.server_side_decoration = server_side;
                    if tracked.announced {
                        let _ = self.event_tx.send(CompositorEvent::SetDecorationMode {
                            window_id,
                            server_side,
                        });
                    }
                }
            }
        } else if record_pending {
            self.pending_kde_decorations.insert(surf_id, server_side);
        }
    }
}

impl XdgDecorationHandler for AppState {
    fn new_decoration(&mut self, toplevel: ToplevelSurface) {
        // Default to CSD until the client explicitly requests SSD via `request_mode`.
        // Qt/KDE apps (konsole, dolphin, kcalc, kwrite) explicitly call `set_mode(ServerSide)`,
        // whereas GTK3 apps (e.g., lxterminal) draw their own CSD header/titlebar if not told CSD.
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(DecorationMode::ClientSide);
        });
        toplevel.send_pending_configure();
    }

    fn request_mode(&mut self, toplevel: ToplevelSurface, mode: DecorationMode) {
        let server_side = mode == DecorationMode::ServerSide;
        debug!(?mode, server_side, "xdg-decoration request_mode");
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(mode);
        });
        toplevel.send_pending_configure();
        self.update_window_decoration_mode(toplevel.wl_surface(), server_side, false);
    }

    fn unset_mode(&mut self, toplevel: ToplevelSurface) {
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(DecorationMode::ClientSide);
        });
        toplevel.send_pending_configure();
        self.update_window_decoration_mode(toplevel.wl_surface(), false, false);
    }

    fn decoration_destroyed(&mut self, toplevel: ToplevelSurface) {
        // Smithay already reset the mode; the toplevel draws its own decorations again.
        self.update_window_decoration_mode(toplevel.wl_surface(), false, false);
    }
}

impl KdeDecorationHandler for AppState {
    fn kde_decoration_state(&self) -> &KdeDecorationState {
        &self.kde_decoration_state
    }

    fn new_decoration(&mut self, surface: &WlSurface, decoration: &OrgKdeKwinServerDecoration) {
        // Advertise Mode::Server by default (matching KWin) so GTK3 apps loaded with
        // `window-decorations-gtk-module` (e.g. lxterminal) drop their Adwaita CSD headerbar.
        debug!(surf_id = ?surface.id(), "kde-decoration new_decoration -> Mode::Server");
        decoration.mode(KdeDecorationMode::Server);
        self.update_window_decoration_mode(surface, true, true);
    }

    fn request_mode(
        &mut self,
        surface: &WlSurface,
        decoration: &OrgKdeKwinServerDecoration,
        mode: WEnum<KdeDecorationMode>,
    ) {
        let WEnum::Value(mode) = mode else {
            return;
        };
        debug!(surf_id = ?surface.id(), ?mode, "kde-decoration request_mode");
        decoration.mode(mode);
        self.update_window_decoration_mode(surface, mode == KdeDecorationMode::Server, true);
    }

    fn release(&mut self, _decoration: &OrgKdeKwinServerDecoration, surface: &WlSurface) {
        self.pending_kde_decorations.remove(&surface.id());
        self.update_window_decoration_mode(surface, false, false);
    }
}

impl FractionalScaleHandler for AppState {
    fn new_fractional_scale(&mut self, surface: WlSurface) {
        let scale = self.window_scale_for_surface(&surface);
        Self::apply_surface_tree_scale(&surface, scale);
    }
}

impl XdgDialogHandler for AppState {
    fn dialog_hint_changed(&mut self, toplevel: ToplevelSurface, _hint: ToplevelDialogHint) {
        if let Some(&window_id) = self.surface_to_window.get(&toplevel.wl_surface().id()) {
            self.sync_dialog_of(window_id);
        }
    }
}

impl AppState {
    fn note_activated(&mut self, window_id: WindowId) {
        self.focus_counter += 1;
        self.focus_order.insert(window_id, self.focus_counter);
        if self.focus_order.len() > 1024 {
            let (windows, x11) = (&self.windows, &self.x11_windows);
            self.focus_order
                .retain(|id, _| windows.contains_key(id) || x11.contains_key(id));
        }
    }

    /// Forget clicks and session tokens too old to activate anything.
    fn expire_activations(&mut self) {
        self.pending_clicks
            .retain(|c| c.at.elapsed() < CLICK_ACTIVATION_WINDOW);
        self.xdg_activation_state
            .retain_tokens(|_, data| data.timestamp.elapsed() < CLICK_ACTIVATION_WINDOW);
    }

    /// Record a notification click (see [`PendingClick`]) and return the session token for
    /// its app.
    fn begin_notification_click(
        &mut self,
        pid: Option<u32>,
        default_action: bool,
        local_token: String,
    ) -> String {
        self.expire_activations();
        let (token, _) = self.xdg_activation_state.create_external_token(None);
        let token = token.clone();
        self.pending_clicks.push(PendingClick {
            session_token: token.clone(),
            local_token,
            pid: pid.and_then(|p| i32::try_from(p).ok()),
            default_action,
            fallback_done: false,
            at: Instant::now(),
        });
        token.as_str().to_string()
    }

    /// The click with `session_token` reached its app: if it was on the notification itself,
    /// raise one of the app's windows unless the app activates one soon.
    fn schedule_click_fallback(&mut self, session_token: String) {
        let token = XdgActivationToken::from(session_token);
        if !self
            .pending_clicks
            .iter()
            .any(|c| c.session_token == token && c.default_action)
        {
            return;
        }
        let timer = Timer::from_duration(CLICK_FALLBACK_DELAY);
        if let Err(err) = self.loop_handle.insert_source(timer, move |_, _, app| {
            app.raise_for_unanswered_click(&token);
            TimeoutAction::Drop
        }) {
            warn!(error = %err, "failed to schedule notification click fallback");
        }
    }

    /// The click with `token` is still pending: its app raised nothing, so raise its most
    /// recently focused window.
    fn raise_for_unanswered_click(&mut self, token: &XdgActivationToken) {
        let Some(click) = self
            .pending_clicks
            .iter_mut()
            .find(|c| &c.session_token == token && !c.fallback_done)
        else {
            return;
        };
        click.fallback_done = true;
        let (pid, local_token) = (click.pid, click.local_token.clone());
        let Some(pid) = pid else {
            debug!("notification click from an unknown process; no window to raise");
            return;
        };
        match self.most_recent_window_of(pid) {
            Some(window_id) => {
                info!(
                    window_id,
                    pid, "raising the window of a clicked notification's app"
                );
                let _ = self.event_tx.send(CompositorEvent::ActivateWindow {
                    window_id,
                    activation_token: local_token,
                });
            }
            None => debug!(pid, "clicked notification's app has no window to raise"),
        }
    }

    /// The process of each announced toplevel, Wayland and X11.
    fn window_pids(&self) -> Vec<(WindowId, Option<i32>)> {
        let wayland = self.windows.values().filter(|w| w.announced).map(|w| {
            let pid = w
                .window
                .toplevel()
                .and_then(|t| t.wl_surface().client())
                .and_then(|c| c.get_credentials(&self.display_handle).ok())
                .map(|creds| creds.pid);
            (w.window_id, pid)
        });
        let x11 = self.x11_windows.values().filter(|w| w.announced).map(|w| {
            (
                w.window_id,
                w.surface.pid().and_then(|p| i32::try_from(p).ok()),
            )
        });
        wayland.chain(x11).collect()
    }

    /// The most recently focused (else newest) window of process `pid`, or failing that, of
    /// the launch `pid` belongs to (a Flatpak app's bus traffic comes from its D-Bus proxy).
    fn most_recent_window_of(&self, pid: i32) -> Option<WindowId> {
        let windows = self.window_pids();
        let rank = |id: &WindowId| (self.focus_order.get(id).copied().unwrap_or(0), *id);
        let best = |ids: Vec<WindowId>| ids.into_iter().max_by_key(rank);
        let same_pid: Vec<WindowId> = windows
            .iter()
            .filter(|(_, p)| *p == Some(pid))
            .map(|(id, _)| *id)
            .collect();
        if !same_pid.is_empty() {
            return best(same_pid);
        }
        let launch = launch_owning_process(&self.launched_apps, pid)?;
        best(
            windows
                .iter()
                .filter(|(_, p)| {
                    p.is_some_and(|p| launch_owning_process(&self.launched_apps, p) == Some(launch))
                })
                .map(|(id, _)| *id)
                .collect(),
        )
    }

    /// Whether processes `a` and `b` are one app: the same process, or the same launch.
    fn same_app(&self, a: i32, b: i32) -> bool {
        a == b
            || launch_owning_process(&self.launched_apps, a)
                .is_some_and(|l| launch_owning_process(&self.launched_apps, b) == Some(l))
    }
}

impl XdgActivationHandler for AppState {
    fn activation_state(&mut self) -> &mut XdgActivationState {
        &mut self.xdg_activation_state
    }

    fn token_created(&mut self, _token: XdgActivationToken, _data: XdgActivationTokenData) -> bool {
        // Apps' own tokens count only while a click from them is pending (see
        // `request_activation`); drop old ones so they cannot pile up.
        self.expire_activations();
        true
    }

    fn request_activation(
        &mut self,
        token: XdgActivationToken,
        token_data: XdgActivationTokenData,
        surface: WlSurface,
    ) {
        self.xdg_activation_state.remove_token(&token);
        self.expire_activations();
        let Some(window_id) = self
            .windows
            .values()
            .find(|w| {
                w.window
                    .toplevel()
                    .is_some_and(|t| t.wl_surface() == &surface)
            })
            .map(|w| w.window_id)
        else {
            debug!("activation request for a surface that is no toplevel");
            return;
        };
        let surface_pid = surface
            .client()
            .and_then(|c| c.get_credentials(&self.display_handle).ok())
            .map(|creds| creds.pid);
        // The click this token came with, else the newest pending click from the app
        // activating its own window with a token of its own.
        let pos = self
            .pending_clicks
            .iter()
            .position(|c| c.session_token == token)
            .or_else(|| {
                if token_data.timestamp.elapsed() >= CLICK_ACTIVATION_WINDOW {
                    return None;
                }
                let surface_pid = surface_pid?;
                self.pending_clicks
                    .iter()
                    .rposition(|c| c.pid.is_some_and(|p| self.same_app(p, surface_pid)))
            });
        let Some(pos) = pos else {
            debug!(
                window_id,
                "activation request with no notification click; ignored"
            );
            return;
        };
        let click = self.pending_clicks.remove(pos);
        self.xdg_activation_state.remove_token(&click.session_token);
        info!(
            window_id,
            default_action = click.default_action,
            own_token = click.session_token != token,
            after_fallback = click.fallback_done,
            "app activated a window for a notification click"
        );
        let _ = self.event_tx.send(CompositorEvent::ActivateWindow {
            window_id,
            activation_token: click.local_token,
        });
    }
}

delegate_dispatch2!(AppState);

/// Resolves once the compositor thread has stopped, however it stopped: returning (on an
/// error) or panicking, or failing to start.
/// The session cannot go on without it: its apps have lost their display.
pub type CompositorExited = tokio::sync::oneshot::Receiver<()>;

/// Start the headless Smithay Wayland compositor on a background OS thread
/// and optionally launch `command` inside the isolated session.
pub fn start_compositor(
    command: Vec<String>,
    enable_xwayland: bool,
    gpu_mode: GpuMode,
) -> Result<(
    CompositorHandle,
    mpsc::UnboundedReceiver<CompositorEvent>,
    CompositorExited,
)> {
    let (event_tx, event_rx) = mpsc::unbounded_channel();
    // Dropped when the thread ends, also by unwinding from a panic.
    let (alive_tx, exited_rx) = tokio::sync::oneshot::channel::<()>();
    let (cmd_tx, cmd_rx): (CalloopSender<CompositorCommand>, Channel<CompositorCommand>) =
        channel::channel();

    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<OsString>>(1);
    let cmd_tx_loop = cmd_tx.clone();

    std::thread::Builder::new()
        .name("oriel-comp".into())
        .spawn(move || {
            let _alive = alive_tx;
            if let Err(err) = run_compositor_loop(
                event_tx,
                cmd_rx,
                cmd_tx_loop,
                ready_tx.clone(),
                command,
                enable_xwayland,
                gpu_mode,
            ) {
                error!(error = %err, "headless compositor exited with error");
                let _ = ready_tx.send(Err(err));
            }
        })
        .context("failed to spawn compositor thread")?;

    let socket_name = ready_rx
        .recv()
        .context("compositor thread terminated before signaling ready")??;

    Ok((
        CompositorHandle {
            socket_name,
            cmd_tx,
        },
        event_rx,
        exited_rx,
    ))
}

fn spawn_xwayland_with_auth(
    dh: &DisplayHandle,
) -> Result<Option<(XWayland, Client, Option<PathBuf>)>> {
    let runtime_dir = crate::session::session_runtime_dir();
    let shim_dir = runtime_dir.as_ref().map(|d| d.join("bin"));
    let Some(real_xwayland) = crate::session::find_xwayland_binary(shim_dir.as_deref()) else {
        warn!("Xwayland binary not found in PATH; continuing in Wayland-only mode");
        return Ok(None);
    };

    let xauth_and_path = if let Some(ref rdir) = runtime_dir {
        let xauth = rdir.join("Xauthority");
        let bin_dir = crate::session::write_xwayland_auth_shim(rdir, &real_xwayland, &xauth)?;
        let mut new_path = OsString::from(&bin_dir);
        if let Some(old_path) = std::env::var_os("PATH") {
            new_path.push(":");
            new_path.push(old_path);
        }
        Some((xauth, new_path))
    } else {
        None
    };

    // Scan free X11 display slots so we can pre-generate an exact MIT-MAGIC-COOKIE-1
    // Xauthority file for the chosen display number before launching Xwayland.
    for display_num in 0..64u32 {
        let mut envs: Vec<(OsString, OsString)> = Vec::new();
        let xauth_path = if let Some((ref xauth, ref new_path)) = xauth_and_path {
            crate::session::write_xauthority_file(xauth, display_num)?;
            envs.push((OsString::from("PATH"), new_path.clone()));
            Some(xauth.clone())
        } else {
            None
        };

        match XWayland::spawn(
            dh,
            Some(display_num),
            envs,
            std::iter::empty::<OsString>(),
            false, // disable abstract Unix sockets for multi-user isolation
            Stdio::null(),
            Stdio::null(),
            |_| {},
        ) {
            Ok((xwayland, client)) => {
                // Defense-in-depth: restrict filesystem X11 socket inode to owner-only (0600).
                let sock_path = PathBuf::from(format!("/tmp/.X11-unix/X{display_num}"));
                let _ = crate::session::set_mode(&sock_path, 0o600);
                return Ok(Some((xwayland, client, xauth_path)));
            }
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::AddrInUse
                        | std::io::ErrorKind::AlreadyExists
                        | std::io::ErrorKind::PermissionDenied
                ) =>
            {
                continue;
            }
            Err(err) => {
                return Err(err).context("failed to spawn XWayland");
            }
        }
    }

    anyhow::bail!("no free X11 display slot available in range :0..:63")
}

/// Open the GPU selected by `mode` and advertise its dmabuf formats to clients.
fn init_gpu(
    dh: &DisplayHandle,
    dmabuf_state: &mut DmabufState,
    mode: &GpuMode,
) -> Result<Option<(GpuImporter, DmabufGlobal)>> {
    let Some(gpu) = GpuImporter::new(mode)? else {
        return Ok(None);
    };
    let feedback = DmabufFeedbackBuilder::new(gpu.node().dev_id(), gpu.formats())
        .build()
        .context("failed to build dmabuf feedback")?;
    let global = dmabuf_state.create_global_with_default_feedback::<AppState>(dh, &feedback);
    Ok(Some((gpu, global)))
}

fn run_compositor_loop(
    event_tx: mpsc::UnboundedSender<CompositorEvent>,
    cmd_rx: Channel<CompositorCommand>,
    cmd_tx: CalloopSender<CompositorCommand>,
    ready_tx: std::sync::mpsc::SyncSender<Result<OsString>>,
    command: Vec<String>,
    enable_xwayland: bool,
    gpu_mode: GpuMode,
) -> Result<()> {
    let mut event_loop: EventLoop<AppState> =
        EventLoop::try_new().context("failed to create calloop EventLoop")?;
    let loop_handle = event_loop.handle();
    let display: Display<AppState> = Display::new().context("failed to create Wayland Display")?;
    let dh = display.handle();

    let compositor_state = CompositorState::new::<AppState>(&dh);
    let shm_state = ShmState::new::<AppState>(&dh, vec![]);
    // Create the dmabuf global before Xwayland starts so glamor finds the render node.
    let mut dmabuf_state = DmabufState::new();
    let (gpu, dmabuf_global) = match init_gpu(&dh, &mut dmabuf_state, &gpu_mode) {
        Ok(Some((gpu, global))) => (Some(gpu), Some(global)),
        Ok(None) => {
            info!("GPU acceleration disabled; apps render in software");
            (None, None)
        }
        // The user asked for this GPU, so don't silently fall back to software.
        Err(err) if matches!(gpu_mode, GpuMode::Node(_)) => {
            return Err(err.context("the GPU given with --render-node is unusable"));
        }
        Err(err) => {
            warn!(
                error = %format!("{err:#}"),
                "GPU acceleration unavailable; apps render in software"
            );
            (None, None)
        }
    };
    let syncobj_state = gpu
        .as_ref()
        .and_then(GpuImporter::syncobj_device)
        .map(|device| DrmSyncobjState::new::<AppState>(&dh, device));
    let xdg_shell_state = XdgShellState::new::<AppState>(&dh);
    let xdg_decoration_state = XdgDecorationState::new::<AppState>(&dh);
    let xdg_dialog_state = XdgDialogState::new::<AppState>(&dh);
    let kde_decoration_state =
        KdeDecorationState::new::<AppState>(&dh, KdeDefaultDecorationMode::Server);
    let mut seat_state = SeatState::new();
    let data_device_state = DataDeviceState::new::<AppState>(&dh);
    let primary_selection_state = PrimarySelectionState::new::<AppState>(&dh);
    let cursor_shape_state = CursorShapeManagerState::new::<AppState>(&dh);
    let tablet_manager_state = TabletManagerState::new::<AppState>(&dh);
    let fractional_scale_manager_state = FractionalScaleManagerState::new::<AppState>(&dh);
    let viewporter_state = ViewporterState::new::<AppState>(&dh);
    let output_manager_state = OutputManagerState::new_with_xdg_output::<AppState>(&dh);
    let xwayland_shell_state = XWaylandShellState::new::<AppState>(&dh);
    let xdg_activation_state = XdgActivationState::new::<AppState>(&dh);

    let mut seat = seat_state.new_wl_seat(&dh, "oriel-seat");
    // A repeat rate of 0 tells apps (and Xwayland) not to repeat keys themselves: the
    // client repeats held keys at its local delay and rate and sends each repeat
    // (`CompositorCommand::KeyRepeat`), so a release delayed by the network cannot make
    // apps repeat a key that was only tapped.
    seat.add_keyboard(XkbConfig::default(), KEY_REPEAT_DELAY_MS, 0)
        .context("failed to add virtual keyboard to seat")?;
    seat.add_pointer();

    let output = Output::new(
        "ORIEL-HEADLESS-1".into(),
        PhysicalProperties {
            size: (0, 0).into(),
            subpixel: Subpixel::Unknown,
            make: "Oriel".into(),
            serial_number: String::new(),
            model: "Headless".into(),
        },
    );
    let mode = OutputMode {
        size: (1920, 1080).into(),
        refresh: 60_000,
    };
    output.change_current_state(Some(mode), None, None, Some((0, 0).into()));
    output.set_preferred(mode);
    output.create_global::<AppState>(&dh);

    let mut space = Space::default();
    space.map_output(&output, (0, 0));

    let socket_source =
        ListeningSocketSource::new_auto().context("failed to bind Wayland listening socket")?;
    let socket_name = socket_source.socket_name().to_os_string();
    info!(?socket_name, "headless Wayland compositor listening");

    let mut xwayland_spawned = false;
    let mut xwayland_client: Option<Client> = None;
    if enable_xwayland {
        match spawn_xwayland_with_auth(&dh) {
            Ok(Some((xwayland, client, xauth_path))) => {
                xwayland_spawned = true;
                xwayland_client = Some(client.clone());
                let xwm_loop_handle = loop_handle.clone();
                let xwm_dh = dh.clone();
                if let Err(err) = loop_handle.insert_source(xwayland, move |event, _, state| {
                    match event {
                        XWaylandEvent::Ready {
                            x11_socket,
                            display_number,
                        } => {
                            let disp = format!(":{display_number}");
                            let sock_path =
                                PathBuf::from(format!("/tmp/.X11-unix/X{display_number}"));
                            let _ = crate::session::set_mode(&sock_path, 0o600);
                            crate::session::set_x11_env(disp.clone(), xauth_path.clone());
                            match X11Wm::start_wm(
                                xwm_loop_handle.clone(),
                                &xwm_dh,
                                x11_socket,
                                client.clone(),
                            ) {
                                Ok(wm) => {
                                    state.xwm = Some(wm);
                                    let x11_display = crate::x11_selection::X11Display::new(
                                        display_number,
                                        xauth_path.clone(),
                                    );
                                    x11_display.prepare_props();
                                    state.x11_display = Some(x11_display);
                                    state.xwayland_scale = sanitize_scale(state.display_scale);
                                    state.apply_xwayland_scale();
                                    info!(
                                        display = %disp,
                                        xauthority = ?xauth_path,
                                        scale = state.xwayland_scale,
                                        "embedded XWayland window manager ready"
                                    );
                                }
                                Err(err) => {
                                    warn!(
                                        error = ?err,
                                        display = %disp,
                                        "failed to attach X11 window manager to XWayland"
                                    );
                                }
                            }
                            state.initial_x11_settled = true;
                            state.maybe_launch_initial_command();
                        }
                        XWaylandEvent::Error => {
                            warn!("XWayland exited unexpectedly; clearing X11 state and continuing Wayland-only");
                            state.cleanup_xwayland_state();
                            state.initial_x11_settled = true;
                            state.maybe_launch_initial_command();
                        }
                    }
                }) {
                    warn!(error = ?err, "failed to insert XWayland event source; continuing Wayland-only");
                    xwayland_spawned = false;
                }
            }
            Ok(None) => {}
            Err(err) => {
                warn!(error = %err, "failed to start XWayland; continuing in Wayland-only mode");
            }
        }
    }

    let pending_initial_command = command;

    let mut state = AppState {
        display_handle: dh.clone(),
        loop_handle: loop_handle.clone(),
        socket_name: socket_name.clone(),
        cmd_tx,
        compositor_state,
        shm_state,
        dmabuf_state,
        dmabuf_global,
        gpu,
        gpu_trim_timer_armed: false,
        syncobj_state,
        readback_jobs: HashMap::new(),
        next_readback_job: 0,
        surface_readbacks: HashMap::new(),
        xdg_shell_state,
        xdg_decoration_state,
        _xdg_dialog_state: xdg_dialog_state,
        kde_decoration_state,
        seat_state,
        data_device_state,
        primary_selection_state,
        cursor_shape_state,
        _tablet_manager_state: tablet_manager_state,
        fractional_scale_manager_state,
        viewporter_state,
        output_manager_state,
        xwayland_shell_state,
        xdg_activation_state,
        pending_clicks: Vec::new(),
        focus_order: HashMap::new(),
        focus_counter: 0,
        xwm: None,
        host_drag: None,
        outgoing_drag: None,
        seen_drag_source: None,
        x11_drag_settling: None,
        last_pointer_motion: None,
        x11_display: None,
        xwayland_client,
        output,
        output_size: (1920, 1080),
        output_scale: 1,
        display_scale: 1.0,
        xwayland_scale: 1.0,
        downscale_hidpi: true,
        downscaler: BoxDownscaler::default(),
        downscale_pool: Vec::new(),
        seat,
        space,
        popups: PopupManager::default(),
        next_window_id: 1,
        focused_window_id: 1,
        last_focused_x11_window_id: None,
        pressed_buttons: HashSet::new(),
        next_x11_pos: (100, 100),
        cursor_surface: None,
        last_cursor_bitmap: None,
        tablets: HashMap::new(),
        tablet_tools: HashMap::new(),
        clipboard_owner: SelectionOwner::None,
        clipboard_data: None,
        owned_clipboard_offer: None,
        pending_clipboard: None,
        primary_owner: SelectionOwner::None,
        primary_text: None,
        pending_primary_mime: None,
        pending_initial_command,
        initial_x11_settled: !xwayland_spawned,
        initial_session_ready: false,
        start_time: Instant::now(),
        surface_to_window: HashMap::new(),
        surface_buffers: HashMap::new(),
        surface_buffer_gens: HashMap::new(),
        next_buffer_gen: 0,
        surface_damage: HashMap::new(),
        pending_kde_decorations: HashMap::new(),
        windows: HashMap::new(),
        popup_windows: HashMap::new(),
        x11_windows: HashMap::new(),
        x11_popups: HashMap::new(),
        x11_id_by_win: HashMap::new(),
        launched_apps: BTreeMap::new(),
        next_server_launch_id: 1_000_000,
        event_tx,
    };

    event_loop
        .handle()
        .insert_source(socket_source, |client_stream, _, state| {
            if let Err(err) = state
                .display_handle
                .insert_client(client_stream, Arc::new(ClientState::default()))
            {
                warn!(error = %err, "failed to insert Wayland client");
            }
        })
        .context("failed to insert Wayland socket source")?;

    event_loop
        .handle()
        .insert_source(
            Generic::new(display, Interest::READ, Mode::Level),
            |_, display, state| {
                unsafe {
                    if let Err(err) = display.get_mut().dispatch_clients(state) {
                        warn!(error = %err, "Wayland dispatch_clients error");
                    }
                }
                state.poll_pending_selections();
                Ok(PostAction::Continue)
            },
        )
        .context("failed to insert Wayland display source")?;

    event_loop
        .handle()
        .insert_source(cmd_rx, |event, _, state| {
            if let channel::Event::Msg(cmd) = event {
                state.handle_command(cmd);
            }
        })
        .map_err(|e| anyhow::anyhow!("failed to insert compositor command channel: {e:?}"))?;

    let _ = ready_tx.send(Ok(socket_name.clone()));

    const FRAME_INTERVAL: Duration = Duration::from_nanos(16_666_667);
    // Fallback if XWayland or the session never reports ready (portal startup waits up to
    // a few seconds for its D-Bus names).
    let initial_cmd_deadline = Instant::now() + Duration::from_secs(5);
    let mut last_frame_tick = Instant::now() - FRAME_INTERVAL;

    loop {
        let timeout = FRAME_INTERVAL.saturating_sub(last_frame_tick.elapsed());
        event_loop.dispatch(timeout, &mut state)?;
        if !state.pending_initial_command.is_empty() && Instant::now() >= initial_cmd_deadline {
            warn!(
                xwayland_ready = state.initial_x11_settled,
                session_ready = state.initial_session_ready,
                "timed out waiting for XWayland/session startup; launching initial command anyway"
            );
            let cmd = std::mem::take(&mut state.pending_initial_command);
            spawn_gui_command(&state.socket_name, &cmd);
        }
        let tick_elapsed = last_frame_tick.elapsed();
        if tick_elapsed >= FRAME_INTERVAL {
            // Advance by fixed 60 Hz intervals to avoid cumulative drift/beat hitches,
            // resetting to `now` only if we fell more than one interval behind.
            last_frame_tick = if tick_elapsed >= FRAME_INTERVAL * 2 {
                Instant::now()
            } else {
                last_frame_tick + FRAME_INTERVAL
            };
            let elapsed = state.start_time.elapsed();
            for tracked in state.windows.values() {
                tracked
                    .window
                    .send_frame(&state.output, elapsed, Some(Duration::ZERO), |_, _| {
                        Some(state.output.clone())
                    });
            }
            for popup in state.popup_windows.values() {
                send_frames_surface_tree(
                    popup.surface.wl_surface(),
                    &state.output,
                    elapsed,
                    Some(Duration::ZERO),
                    |_, _| Some(state.output.clone()),
                );
            }
            for xwin in state.x11_windows.values() {
                if let Some(wl) = xwin.surface.wl_surface() {
                    send_frames_surface_tree(
                        &wl,
                        &state.output,
                        elapsed,
                        Some(Duration::ZERO),
                        |_, _| Some(state.output.clone()),
                    );
                }
            }
            for xpop in state.x11_popups.values() {
                if let Some(wl) = xpop.surface.wl_surface() {
                    send_frames_surface_tree(
                        &wl,
                        &state.output,
                        elapsed,
                        Some(Duration::ZERO),
                        |_, _| Some(state.output.clone()),
                    );
                }
            }
            if let Some(ref cs) = state.cursor_surface {
                if cs.alive() {
                    send_frames_surface_tree(
                        cs,
                        &state.output,
                        elapsed,
                        Some(Duration::ZERO),
                        |_, _| Some(state.output.clone()),
                    );
                } else {
                    let id = cs.id();
                    state.forget_surface_buffer(&id);
                    state.cursor_surface = None;
                    state.last_cursor_bitmap = None;
                }
            }
            let dead_tool_cursors: Vec<(u32, ObjectId)> = state
                .tablet_tools
                .iter()
                .filter_map(|(&tool_id, tool)| {
                    let cs = tool.cursor_surface.as_ref()?;
                    if cs.alive() {
                        send_frames_surface_tree(
                            cs,
                            &state.output,
                            elapsed,
                            Some(Duration::ZERO),
                            |_, _| Some(state.output.clone()),
                        );
                        None
                    } else {
                        Some((tool_id, cs.id()))
                    }
                })
                .collect();
            for (tool_id, id) in dead_tool_cursors {
                state.forget_surface_buffer(&id);
                if let Some(tool) = state.tablet_tools.get_mut(&tool_id) {
                    tool.cursor_surface = None;
                    tool.last_cursor_bitmap = None;
                }
            }
        }
        state.display_handle.flush_clients()?;
        state.popups.cleanup();
    }
}

fn spawn_gui_command(socket_name: &OsString, command: &[String]) {
    if let Err(err) = crate::audio::ensure_virtual_audio_devices() {
        tracing::warn!(error = %err, "failed to initialize isolated PipeWire audio session");
    }
    let command =
        crate::session::with_flatpak_run_options(command, crate::session::flatpak_run_options);
    let mut proc = Command::new(&command[0]);
    proc.args(&command[1..]);
    apply_gui_env(&mut proc, socket_name);
    match proc.spawn() {
        Ok(child) => info!(pid = child.id(), cmd = ?command, "launched target application"),
        Err(err) => error!(error = %err, cmd = ?command, "failed to launch target application"),
    }
}

fn derive_exec_display_name(exec: &str) -> String {
    let tokens: Vec<&str> = exec.split_whitespace().collect();
    if let Some(first) = tokens.first() {
        let base = std::path::Path::new(first)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(first);
        if base == "flatpak" {
            if let Some(app_id) = tokens
                .iter()
                .skip(1)
                .find(|t| !t.starts_with('-') && **t != "run")
            {
                return app_id.rsplit('.').next().unwrap_or(app_id).to_string();
            }
        }
        return base.to_string();
    }
    exec.to_string()
}

fn spawn_gui_shell(
    socket_name: &OsString,
    exec: &str,
    launch_id: u64,
    cmd_tx: CalloopSender<CompositorCommand>,
) -> Result<i32> {
    if let Err(err) = crate::audio::ensure_virtual_audio_devices() {
        tracing::warn!(error = %err, "failed to initialize isolated PipeWire audio session");
    }
    let exec =
        crate::session::shell_with_flatpak_run_options(exec, crate::session::flatpak_run_options);
    let exec = exec.as_str();
    let mut proc = Command::new("/bin/sh");
    proc.arg("-c").arg(exec);
    apply_gui_env(&mut proc, socket_name);
    unsafe {
        proc.pre_exec(|| {
            libc::setpgid(0, 0);
            Ok(())
        });
    }
    let mut child = proc.spawn()?;
    let pid = child.id() as i32;
    info!(pid, launch_id, exec, "launched remote application");
    std::thread::Builder::new()
        .name(format!("oriel-wait-{launch_id}"))
        .spawn(move || {
            let code = child.wait().ok().and_then(|s| s.code()).unwrap_or(1);
            let _ = cmd_tx.send(CompositorCommand::AppExited { launch_id, code });
        })
        .ok();
    Ok(pid)
}

/// Link a newly announced window to the launch it belongs to and mark that launch
/// `Running`. Returns the launch's id and name, or `None` if the window should get its own
/// entry.
///
/// Launches run in their own process group (`spawn_gui_shell`), so a window belongs to the
/// still-launching app whose group contains, or whose group leader is an ancestor of, the
/// window's client process. Without a client pid this only guesses when exactly one launch
/// is pending, so a launch that never opens a window can't swallow another app's window.
fn claim_launch_for_window(
    apps: &mut BTreeMap<u64, LaunchedApp>,
    client_pid: Option<i32>,
    window_id: WindowId,
) -> Option<(u64, String)> {
    let is_pending =
        |app: &LaunchedApp| app.state == LaunchState::Launching && app.linked_window_id.is_none();
    let launch_id = match client_pid.filter(|&pid| pid > 0) {
        Some(pid) => {
            let owner = launch_owning_process(apps, pid)?;
            apps.get(&owner).filter(|app| is_pending(app))?.launch_id
        }
        None => {
            let mut pending = apps.values().filter(|app| is_pending(app));
            match (pending.next(), pending.next()) {
                (Some(app), None) => app.launch_id,
                _ => return None,
            }
        }
    };
    let app = apps.get_mut(&launch_id)?;
    app.state = LaunchState::Running;
    app.linked_window_id = Some(window_id);
    Some((app.launch_id, app.name.clone()))
}

/// The launch whose process group contains `pid`, or whose group leader is an ancestor of
/// `pid` (for children that moved to a new process group).
fn launch_owning_process(apps: &BTreeMap<u64, LaunchedApp>, pid: i32) -> Option<u64> {
    let by_group = |pgid: i32| {
        apps.values()
            .find(|app| app.pgid > 0 && app.pgid == pgid)
            .map(|app| app.launch_id)
    };
    // SAFETY: getpgid only reads process state.
    let pgid = unsafe { libc::getpgid(pid) };
    if let Some(id) = (pgid > 0).then(|| by_group(pgid)).flatten() {
        return Some(id);
    }
    let mut cur = pid;
    for _ in 0..64 {
        if let Some(id) = by_group(cur) {
            return Some(id);
        }
        cur = parent_pid(cur).filter(|&ppid| ppid > 1)?;
    }
    None
}

fn parent_pid(pid: i32) -> Option<i32> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    parse_stat_ppid(&stat)
}

/// Parse the parent pid from `/proc/<pid>/stat` (`pid (comm) state ppid ...`; `comm` may
/// contain spaces and parentheses).
fn parse_stat_ppid(stat: &str) -> Option<i32> {
    let after_comm = &stat[stat.rfind(')')? + 1..];
    after_comm.split_whitespace().nth(1)?.parse().ok()
}

fn apply_gui_env(proc: &mut Command, socket_name: &OsString) {
    crate::session::apply_session_env(proc, Some(socket_name.as_os_str()));
}

fn sync_keyboard_enter<D: SeatHandler + 'static>(
    state: &mut D,
    keyboard: &KeyboardHandle<D>,
    target: Option<D::KeyboardFocus>,
    evdev_pressed_keys: &[u32],
    serial: Serial,
    time_ms: u32,
) {
    let desired_keys: HashSet<Keycode> = evdev_pressed_keys
        .iter()
        .copied()
        .map(|kc| Keycode::from(kc.saturating_add(8)))
        .collect();
    let current_keys = keyboard.pressed_keys();

    if current_keys != desired_keys {
        // Temporarily unset focus while syncing held keys so Smithay updates its
        // internal pressed_keys, forwarded_pressed_keys, and XKB modifier state
        // without emitting spurious wl_keyboard::key press/release events to any client.
        if keyboard.current_focus().is_some() {
            keyboard.set_focus(state, None, serial);
        }
        for kc in current_keys.difference(&desired_keys) {
            keyboard.input::<(), _>(
                state,
                *kc,
                KeyState::Released,
                serial,
                InputTime::from_millis(time_ms),
                |_, _, _| FilterResult::Forward,
            );
        }
        for kc in desired_keys.difference(&current_keys) {
            keyboard.input::<(), _>(
                state,
                *kc,
                KeyState::Pressed,
                serial,
                InputTime::from_millis(time_ms),
                |_, _, _| FilterResult::Forward,
            );
        }
    }

    if let Some(target) = target {
        if keyboard.current_focus().as_ref() != Some(&target) {
            keyboard.set_focus(state, Some(target), serial);
        }
    }
}

/// The repeat delay advertised to apps alongside a repeat rate of 0 (repeat disabled).
const KEY_REPEAT_DELAY_MS: i32 = 600;

/// evdev codes of keys that never auto-repeat (modifiers and locks); a repeat of one
/// would double-count it in the XKB modifier state.
const NON_REPEATING_KEYS: [u32; 11] = [29, 42, 54, 56, 58, 69, 70, 97, 100, 125, 126];

/// Deliver one client-side auto-repeat of evdev key `evdev_keycode` as another press with
/// no release in between. Apps and toolkits that repeat keys themselves on Wayland
/// synthesize presses the same way, so a key that is still held keeps looking held (no
/// spurious release) to programs that poll key state. Does nothing unless the key is held,
/// e.g. when its release already arrived. Returns whether the repeat was delivered.
fn repeat_held_key<D: SeatHandler + 'static>(
    state: &mut D,
    keyboard: &KeyboardHandle<D>,
    evdev_keycode: u32,
    time_ms: u32,
) -> bool {
    let kc = Keycode::from(evdev_keycode.saturating_add(8));
    if NON_REPEATING_KEYS.contains(&evdev_keycode) || !keyboard.pressed_keys().contains(&kc) {
        return false;
    }
    // `input` would absorb a press of a key that is already down; `input_forward` sends
    // the event to the focused client without touching the XKB state.
    keyboard.input_forward(
        state,
        kc,
        KeyState::Pressed,
        SERIAL_COUNTER.next_serial(),
        InputTime::from_millis(time_ms),
        false,
    );
    true
}

fn clear_keyboard_focus_and_keys<D: SeatHandler + 'static>(
    state: &mut D,
    keyboard: &KeyboardHandle<D>,
    serial: Serial,
    time_ms: u32,
) {
    keyboard.set_focus(state, None, serial);
    let held: Vec<Keycode> = keyboard.pressed_keys().into_iter().collect();
    for kc in held {
        keyboard.input::<(), _>(
            state,
            kc,
            KeyState::Released,
            serial,
            InputTime::from_millis(time_ms),
            |_, _, _| FilterResult::Forward,
        );
    }
}

/// The `xdg_surface` window geometry clamped to a `log_w` x `log_h` surface, or the whole
/// surface when the app set none.
fn clamp_window_geometry(
    geo: Option<Rectangle<i32, Logical>>,
    log_w: u32,
    log_h: u32,
) -> FrameRect {
    // Clip each axis to the surface: a part outside it is cut off, not shifted inside.
    let clip = |start: i32, len: i32, max: u32| -> Option<(i32, u32)> {
        let max = max.min(i32::MAX as u32) as i32;
        let lo = start.clamp(0, max);
        let hi = start.saturating_add(len).clamp(0, max);
        (hi > lo).then(|| (lo, (hi - lo) as u32))
    };
    match geo {
        Some(g) if g.size.w > 0 && g.size.h > 0 => {
            match (
                clip(g.loc.x, g.size.w, log_w),
                clip(g.loc.y, g.size.h, log_h),
            ) {
                (Some((x, width)), Some((y, height))) => FrameRect {
                    x,
                    y,
                    width,
                    height,
                },
                // Entirely outside the surface: treat the whole surface as the window.
                _ => FrameRect::full(log_w, log_h),
            }
        }
        _ => FrameRect::full(log_w, log_h),
    }
}

/// Bounding box of the added rectangles of a surface's input region, clamped to a
/// `log_w` x `log_h` surface: the whole surface when the app set no input region, and a
/// zero-size rectangle (no input, as for a click-through surface) when it set an empty one.
fn input_region_bounds(region: Option<&RegionAttributes>, log_w: u32, log_h: u32) -> FrameRect {
    let Some(region) = region else {
        return FrameRect::full(log_w, log_h);
    };
    let mut bounds: Option<(i32, i32, i32, i32)> = None;
    for (kind, r) in &region.rects {
        if !matches!(kind, RectangleKind::Add) || r.size.w <= 0 || r.size.h <= 0 {
            continue;
        }
        let x0 = r.loc.x.max(0);
        let y0 = r.loc.y.max(0);
        let x1 = r.loc.x.saturating_add(r.size.w).min(log_w as i32);
        let y1 = r.loc.y.saturating_add(r.size.h).min(log_h as i32);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        bounds = Some(match bounds {
            Some((a, b, c, d)) => (a.min(x0), b.min(y0), c.max(x1), d.max(y1)),
            None => (x0, y0, x1, y1),
        });
    }
    match bounds {
        Some((x0, y0, x1, y1)) => FrameRect {
            x: x0,
            y: y0,
            width: (x1 - x0) as u32,
            height: (y1 - y0) as u32,
        },
        None => FrameRect::NONE,
    }
}

/// Downscaled frames kept for reuse (see `AppState::downscale_frame`).
const DOWNSCALE_POOL_SIZE: usize = 4;

/// How far above its display scale a frame must be rendered before it is downscaled; absorbs
/// the rounding of fractional-scale buffer sizes.
const DOWNSCALE_TOLERANCE: f64 = 0.05;

/// The size to downscale a `phys` frame of a `logical` surface rendered at `frame_scale` to,
/// for a window shown at `display_scale`; `None` if it isn't rendered above that scale.
fn downscale_target(
    (log_w, log_h): (u32, u32),
    (phys_w, phys_h): (u32, u32),
    frame_scale: f64,
    display_scale: f64,
) -> Option<(u32, u32)> {
    if log_w == 0 || log_h == 0 || frame_scale <= display_scale + DOWNSCALE_TOLERANCE {
        return None;
    }
    let (w, h) = scaled_size(log_w, log_h, display_scale);
    (w < phys_w && h < phys_h).then_some((w, h))
}

fn sanitize_scale(scale: f64) -> f64 {
    if scale.is_finite() && scale >= 1.0 {
        scale.min(4.0)
    } else {
        1.0
    }
}

fn surface_logical_size_from_states(
    states: &smithay::wayland::compositor::SurfaceData,
    buf_w: u32,
    buf_h: u32,
) -> (u32, u32) {
    let vp_size = {
        let mut vp = states.cached_state.get::<ViewportCachedState>();
        let cur = vp.current();
        if let Some(dst) = cur.dst {
            if dst.w > 0 && dst.h > 0 {
                Some((dst.w as u32, dst.h as u32))
            } else {
                None
            }
        } else if let Some(src) = cur.src {
            if src.size.w > 0.0 && src.size.h > 0.0 {
                Some((
                    src.size.w.round().max(1.0) as u32,
                    src.size.h.round().max(1.0) as u32,
                ))
            } else {
                None
            }
        } else {
            None
        }
    };
    if let Some(size) = vp_size {
        return size;
    }
    let buf_scale = {
        let mut attrs = states
            .cached_state
            .get::<smithay::wayland::compositor::SurfaceAttributes>();
        attrs.current().buffer_scale.max(1) as u32
    };
    ((buf_w / buf_scale).max(1), (buf_h / buf_scale).max(1))
}

fn surface_logical_size(surface: &WlSurface, buf_w: u32, buf_h: u32) -> (u32, u32) {
    with_states(surface, |states| {
        surface_logical_size_from_states(states, buf_w, buf_h)
    })
}

fn apply_xft_dpi(dpi: u32) {
    let mut cmd = Command::new("xrdb");
    if !crate::session::apply_x11_env(&mut cmd) {
        return;
    }
    cmd.arg("-merge")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Ok(mut child) = cmd.spawn() {
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            let _ = writeln!(stdin, "Xft.dpi: {dpi}");
        }
        let _ = child.wait();
    }
}

fn blit_rgba_over_scaled(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    ox: i32,
    oy: i32,
    target_w: u32,
    target_h: u32,
) {
    if src_w == 0 || src_h == 0 || target_w == 0 || target_h == 0 {
        return;
    }
    let x_scale = src_w as f64 / target_w as f64;
    let y_scale = src_h as f64 / target_h as f64;
    for ty in 0..(target_h as i32) {
        let dy = ty + oy;
        if dy < 0 || dy >= dst_h as i32 {
            continue;
        }
        let sy = ((ty as f64 + 0.5) * y_scale)
            .floor()
            .clamp(0.0, (src_h - 1) as f64) as u32;
        for tx in 0..(target_w as i32) {
            let dx = tx + ox;
            if dx < 0 || dx >= dst_w as i32 {
                continue;
            }
            let sx = ((tx as f64 + 0.5) * x_scale)
                .floor()
                .clamp(0.0, (src_w - 1) as f64) as u32;
            let s_idx = ((sy * src_w + sx) * 4) as usize;
            let d_idx = ((dy as u32 * dst_w + dx as u32) * 4) as usize;
            let sa = src[s_idx + 3] as u32;
            if sa == 255 {
                dst[d_idx..d_idx + 4].copy_from_slice(&src[s_idx..s_idx + 4]);
            } else if sa > 0 {
                let inv = 255 - sa;
                dst[d_idx] = ((src[s_idx] as u32 * sa + dst[d_idx] as u32 * inv) / 255) as u8;
                dst[d_idx + 1] =
                    ((src[s_idx + 1] as u32 * sa + dst[d_idx + 1] as u32 * inv) / 255) as u8;
                dst[d_idx + 2] =
                    ((src[s_idx + 2] as u32 * sa + dst[d_idx + 2] as u32 * inv) / 255) as u8;
                dst[d_idx + 3] = (sa + (dst[d_idx + 3] as u32 * inv) / 255) as u8;
            }
        }
    }
}

fn blit_rgba_over(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    ox: i32,
    oy: i32,
) {
    for sy in 0..(src_h as i32) {
        let dy = sy + oy;
        if dy < 0 || dy >= dst_h as i32 {
            continue;
        }
        for sx in 0..(src_w as i32) {
            let dx = sx + ox;
            if dx < 0 || dx >= dst_w as i32 {
                continue;
            }
            let s_idx = ((sy as u32 * src_w + sx as u32) * 4) as usize;
            let d_idx = ((dy as u32 * dst_w + dx as u32) * 4) as usize;
            let sa = src[s_idx + 3] as u32;
            if sa == 255 {
                dst[d_idx..d_idx + 4].copy_from_slice(&src[s_idx..s_idx + 4]);
            } else if sa > 0 {
                let inv = 255 - sa;
                dst[d_idx] = ((src[s_idx] as u32 * sa + dst[d_idx] as u32 * inv) / 255) as u8;
                dst[d_idx + 1] =
                    ((src[s_idx + 1] as u32 * sa + dst[d_idx + 1] as u32 * inv) / 255) as u8;
                dst[d_idx + 2] =
                    ((src[s_idx + 2] as u32 * sa + dst[d_idx + 2] as u32 * inv) / 255) as u8;
                dst[d_idx + 3] = (sa + (dst[d_idx + 3] as u32 * inv) / 255) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pgid no process can have (above Linux's maximum pid).
    const UNRELATED_PGID: i32 = 1 << 30;

    fn rect(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, Logical> {
        Rectangle::new((x, y).into(), (w, h).into())
    }

    #[test]
    fn window_geometry_excludes_shadow_and_stays_inside_surface() {
        // libadwaita-style: 1000x700 window inside a 1060x760 surface with shadow.
        assert_eq!(
            clamp_window_geometry(Some(rect(30, 30, 1000, 700)), 1060, 760),
            FrameRect {
                x: 30,
                y: 30,
                width: 1000,
                height: 700
            }
        );
        // Geometry hanging past the surface is clipped to it.
        assert_eq!(
            clamp_window_geometry(Some(rect(-5, 10, 2000, 2000)), 800, 600),
            FrameRect {
                x: 0,
                y: 10,
                width: 800,
                height: 590
            }
        );
        // A negative offset is clipped, not shifted: only (0,0)-(50,100) is visible.
        assert_eq!(
            clamp_window_geometry(Some(rect(-50, 0, 100, 100)), 800, 600),
            FrameRect {
                x: 0,
                y: 0,
                width: 50,
                height: 100
            }
        );
        // No (or empty) geometry means the whole surface is the window.
        assert_eq!(
            clamp_window_geometry(None, 640, 480),
            FrameRect::full(640, 480)
        );
        assert_eq!(
            clamp_window_geometry(Some(rect(0, 0, 0, 10)), 640, 480),
            FrameRect::full(640, 480)
        );
    }

    #[test]
    fn input_bounds_cover_added_rects_only() {
        assert_eq!(input_region_bounds(None, 100, 80), FrameRect::full(100, 80));
        let region = RegionAttributes {
            rects: vec![
                (RectangleKind::Add, rect(18, 18, 1024, 724)),
                (RectangleKind::Subtract, rect(0, 0, 40, 40)),
                (RectangleKind::Add, rect(1040, 18, 100, 10)),
            ],
        };
        assert_eq!(
            input_region_bounds(Some(&region), 1060, 760),
            FrameRect {
                x: 18,
                y: 18,
                width: 1042,
                height: 724
            }
        );
        // An empty region (or one that only subtracts) takes no input at all.
        let empty = RegionAttributes { rects: vec![] };
        assert_eq!(input_region_bounds(Some(&empty), 100, 80), FrameRect::NONE);
        let subtract_only = RegionAttributes {
            rects: vec![(RectangleKind::Subtract, rect(0, 0, 10, 10))],
        };
        assert_eq!(
            input_region_bounds(Some(&subtract_only), 100, 80),
            FrameRect::NONE
        );
    }

    fn launch(launch_id: u64, pgid: i32) -> (u64, LaunchedApp) {
        let app = LaunchedApp {
            launch_id,
            name: format!("app {launch_id}"),
            pgid,
            state: LaunchState::Launching,
            linked_window_id: None,
        };
        (launch_id, app)
    }

    /// A `sleep` in its own process group, like `spawn_gui_shell` starts apps.
    fn spawn_group_leader() -> std::process::Child {
        use std::os::unix::process::CommandExt;
        Command::new("sleep")
            .arg("30")
            .process_group(0)
            .spawn()
            .expect("spawn sleep")
    }

    #[test]
    fn window_links_to_the_launch_owning_its_process_not_the_oldest() {
        let mut child = spawn_group_leader();
        let pid = child.id() as i32;
        // Launch 1 never opens a window; launch 2's process opens one.
        let mut apps = BTreeMap::from([launch(1, UNRELATED_PGID), launch(2, pid)]);

        let claimed = claim_launch_for_window(&mut apps, Some(pid), 7);
        assert_eq!(claimed, Some((2, "app 2".to_string())));
        assert_eq!(apps[&2].state, LaunchState::Running);
        assert_eq!(apps[&2].linked_window_id, Some(7));
        assert_eq!(apps[&1].state, LaunchState::Launching);

        // A second window from the same app gets its own entry.
        assert_eq!(claim_launch_for_window(&mut apps, Some(pid), 8), None);
        let _ = child.kill();
        let _ = child.wait();
    }

    #[test]
    fn window_from_an_unrelated_process_claims_nothing() {
        let mut apps = BTreeMap::from([launch(1, UNRELATED_PGID)]);
        let own_pid = std::process::id() as i32;
        assert_eq!(claim_launch_for_window(&mut apps, Some(own_pid), 7), None);
        assert_eq!(apps[&1].state, LaunchState::Launching);
    }

    #[test]
    fn window_from_a_descendant_process_links_to_its_launch() {
        // This test process descends from its parent; treat the parent as the launch.
        let parent = parent_pid(std::process::id() as i32).expect("parent pid");
        let mut apps = BTreeMap::from([launch(1, UNRELATED_PGID), launch(2, parent)]);
        let own_pid = std::process::id() as i32;
        assert_eq!(launch_owning_process(&apps, own_pid), Some(2));
        assert!(claim_launch_for_window(&mut apps, Some(own_pid), 7).is_some());
    }

    #[test]
    fn window_without_a_pid_only_links_when_one_launch_is_pending() {
        let mut apps = BTreeMap::from([launch(1, UNRELATED_PGID), launch(2, UNRELATED_PGID)]);
        assert_eq!(claim_launch_for_window(&mut apps, None, 7), None);
        apps.remove(&1);
        assert_eq!(
            claim_launch_for_window(&mut apps, None, 7),
            Some((2, "app 2".to_string()))
        );
    }

    #[test]
    fn parses_ppid_from_proc_stat_with_odd_comm() {
        let stat = "1234 (we (ird) name) S 42 1234 1234 0";
        assert_eq!(parse_stat_ppid(stat), Some(42));
        assert_eq!(parse_stat_ppid("garbage"), None);
    }

    #[test]
    fn pick_preferred_text_mime_prefers_utf8_over_legacy() {
        let mimes = vec![
            "STRING".to_string(),
            "text/plain".to_string(),
            "text/plain;charset=utf-8".to_string(),
        ];
        assert_eq!(
            pick_preferred_text_mime(&mimes).as_deref(),
            Some("text/plain;charset=utf-8")
        );
        assert_eq!(pick_preferred_text_mime(&["image/png".to_string()]), None);
    }

    #[test]
    fn buffer_crop_maps_viewport_source_to_buffer_pixels() {
        let size = (2226, 2459).into();
        // Chromium-style padded buffer at buffer scale 1 with a source crop.
        let src = Rectangle::new((0.0, 0.0).into(), (1826.0, 2036.0).into());
        let crop = buffer_crop(Some(src), size, 1, Transform::Normal).unwrap();
        assert_eq!(
            crop,
            Rectangle::new((0.0, 0.0).into(), (1826.0, 2036.0).into())
        );
        // Source coordinates are surface-local, so buffer scale 2 doubles them.
        let src = Rectangle::new((10.0, 20.0).into(), (500.0, 600.0).into());
        let crop = buffer_crop(Some(src), size, 2, Transform::Normal).unwrap();
        assert_eq!(
            crop,
            Rectangle::new((20.0, 40.0).into(), (1000.0, 1200.0).into())
        );
        // No source, or a source covering the whole buffer, needs no crop.
        assert_eq!(buffer_crop(None, size, 1, Transform::Normal), None);
        let whole = Rectangle::new((0.0, 0.0).into(), (2226.0, 2459.0).into());
        assert_eq!(buffer_crop(Some(whole), size, 1, Transform::Normal), None);
    }

    #[test]
    fn crop_frame_copies_selected_rows() {
        // 3x2 frame whose pixel bytes encode their index.
        let bgra: Vec<u8> = (0..6u8).flat_map(|i| [i; 4]).collect();
        let rect = Rectangle::new((1.0, 0.0).into(), (2.0, 2.0).into());
        let (w, h, out) = crop_frame(&(3, 2, bgra), rect);
        assert_eq!((w, h), (2, 2));
        let firsts: Vec<u8> = out.chunks(4).map(|p| p[0]).collect();
        assert_eq!(firsts, vec![1, 2, 4, 5]);
    }

    #[test]
    fn downscale_target_only_for_frames_above_the_display_scale() {
        // Integer-scale app on a 120% display: 2x frame streamed at 1.2x.
        assert_eq!(
            downscale_target((800, 600), (1600, 1200), 2.0, 1.2),
            Some((960, 720))
        );
        // Fractional-scale app already at 1.2x (with buffer-size rounding).
        assert_eq!(downscale_target((801, 601), (961, 721), 1.1998, 1.2), None);
        // At or below the display scale.
        assert_eq!(downscale_target((800, 600), (1600, 1200), 2.0, 2.0), None);
        assert_eq!(downscale_target((800, 600), (800, 600), 1.0, 1.5), None);
        // Within the tolerance.
        assert_eq!(downscale_target((800, 600), (1000, 750), 1.25, 1.22), None);
        // 150%: 2x -> 1.5x.
        assert_eq!(
            downscale_target((101, 51), (202, 102), 2.0, 1.5),
            Some((152, 77))
        );
        assert_eq!(downscale_target((0, 10), (0, 20), 2.0, 1.2), None);
    }

    #[test]
    fn sanitize_scale_clamps_invalid_and_out_of_range_values() {
        assert_eq!(sanitize_scale(1.5), 1.5);
        assert_eq!(sanitize_scale(0.5), 1.0);
        assert_eq!(sanitize_scale(-2.0), 1.0);
        assert_eq!(sanitize_scale(f64::NAN), 1.0);
        assert_eq!(sanitize_scale(f64::INFINITY), 1.0);
        assert_eq!(sanitize_scale(6.0), 4.0);
    }

    #[test]
    fn blit_rgba_over_scaled_upscales_1x_subsurface_into_2x_canvas() {
        // 2x1 opaque source: left pixel blue, right pixel red.
        let src = [
            255u8, 0, 0, 255, // (0,0)
            0, 0, 255, 255, // (1,0)
        ];
        let mut dst = vec![0u8; 4 * 2 * 4];
        blit_rgba_over_scaled(&mut dst, 4, 2, &src, 2, 1, 0, 0, 4, 2);
        // Columns 0,1 should be blue; columns 2,3 should be red on both rows.
        for y in 0..2 {
            for x in 0..2 {
                let idx = (y * 4 + x) * 4;
                assert_eq!(&dst[idx..idx + 4], &[255, 0, 0, 255]);
            }
            for x in 2..4 {
                let idx = (y * 4 + x) * 4;
                assert_eq!(&dst[idx..idx + 4], &[0, 0, 255, 255]);
            }
        }
    }

    #[test]
    fn x11_resize_edge_maps_to_xdg_edges() {
        assert_eq!(
            x11_resize_edge_to_xdg(X11ResizeEdge::Top),
            xdg_toplevel::ResizeEdge::Top as u32
        );
        assert_eq!(
            x11_resize_edge_to_xdg(X11ResizeEdge::BottomRight),
            xdg_toplevel::ResizeEdge::BottomRight as u32
        );
        assert_eq!(
            x11_resize_edge_to_xdg(X11ResizeEdge::TopLeft),
            xdg_toplevel::ResizeEdge::TopLeft as u32
        );
    }

    #[test]
    fn selection_fd_helpers_roundtrip_text() {
        let (read_pipe, write_pipe) = std::io::pipe().unwrap();
        let write_fd: OwnedFd = write_pipe.into();
        let read_fd: OwnedFd = read_pipe.into();
        write_selection_fd_timeout(write_fd, b"hello xwayland");
        assert_eq!(
            read_selection_fd_bounded(read_fd).as_deref(),
            Some("hello xwayland")
        );
    }

    #[test]
    fn x11_app_id_prefers_instance_when_case_variant_of_class() {
        assert_eq!(x11_app_id("XTerm", "xterm"), "xterm");
        assert_eq!(x11_app_id("firefox", "Navigator"), "firefox");
        assert_eq!(x11_app_id("", "xterm"), "xterm");
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct MockKeyboardTarget(u32);

    impl IsAlive for MockKeyboardTarget {
        fn alive(&self) -> bool {
            true
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    enum RecordedKeyboardEvent {
        Enter(u32, Vec<u32>),
        Leave(u32),
        Key(u32, u32, KeyState),
        Modifiers(u32, bool, bool, bool, bool),
    }

    struct MockSeatState {
        seat_state: SeatState<Self>,
        events: Vec<RecordedKeyboardEvent>,
    }

    impl SeatHandler for MockSeatState {
        type KeyboardFocus = MockKeyboardTarget;
        type PointerFocus = WlSurface;
        type TouchFocus = WlSurface;

        fn seat_state(&mut self) -> &mut SeatState<Self> {
            &mut self.seat_state
        }
    }

    // Needed for `WlSurface` as the pointer focus; these tests never touch a surface.
    impl PointerConstraintsHandler for MockSeatState {}
    impl CompositorHandler for MockSeatState {
        fn compositor_state(&mut self) -> &mut CompositorState {
            unimplemented!()
        }
        fn client_compositor_state<'a>(&self, _client: &'a Client) -> &'a CompositorClientState {
            unimplemented!()
        }
        fn commit(&mut self, _surface: &WlSurface) {}
    }

    impl KeyboardTarget<MockSeatState> for MockKeyboardTarget {
        fn enter(
            &self,
            _seat: &Seat<MockSeatState>,
            data: &mut MockSeatState,
            keys: Vec<KeysymHandle<'_>>,
            _serial: Serial,
        ) {
            let mut raw: Vec<u32> = keys.into_iter().map(|k| k.raw_code().raw()).collect();
            raw.sort_unstable();
            data.events.push(RecordedKeyboardEvent::Enter(self.0, raw));
        }

        fn leave(&self, _seat: &Seat<MockSeatState>, data: &mut MockSeatState, _serial: Serial) {
            data.events.push(RecordedKeyboardEvent::Leave(self.0));
        }

        fn key(
            &self,
            _seat: &Seat<MockSeatState>,
            data: &mut MockSeatState,
            key: KeysymHandle<'_>,
            state: KeyState,
            _serial: Serial,
            _time: InputTime,
        ) {
            data.events.push(RecordedKeyboardEvent::Key(
                self.0,
                key.raw_code().raw(),
                state,
            ));
        }

        fn modifiers(
            &self,
            _seat: &Seat<MockSeatState>,
            data: &mut MockSeatState,
            modifiers: ModifiersState,
            _serial: Serial,
        ) {
            data.events.push(RecordedKeyboardEvent::Modifiers(
                self.0,
                modifiers.ctrl,
                modifiers.shift,
                modifiers.alt,
                modifiers.logo,
            ));
        }
    }

    #[test]
    fn keyboard_enter_syncs_held_modifiers_without_spurious_key_presses() {
        // evdev keycodes: KEY_LEFTCTRL = 29, KEY_LEFTSHIFT = 42, KEY_LEFTALT = 56
        const KEY_LEFTCTRL: u32 = 29;
        const KEY_LEFTSHIFT: u32 = 42;
        const KEY_LEFTALT: u32 = 56;

        let mut seat_state = SeatState::new();
        let mut seat = seat_state.new_seat("seat0");
        let keyboard = seat.add_keyboard(XkbConfig::default(), 200, 25).unwrap();
        let mut state = MockSeatState {
            seat_state,
            events: Vec::new(),
        };

        // 1. Enter window 1 with Ctrl + Shift already held (including duplicate Ctrl to test dedup).
        sync_keyboard_enter(
            &mut state,
            &keyboard,
            Some(MockKeyboardTarget(1)),
            &[KEY_LEFTCTRL, KEY_LEFTSHIFT, KEY_LEFTCTRL],
            SERIAL_COUNTER.next_serial(),
            10,
        );

        let mods = keyboard.modifier_state();
        assert!(mods.ctrl && mods.shift && !mods.alt && !mods.logo);
        assert_eq!(
            state.events,
            vec![
                RecordedKeyboardEvent::Enter(1, vec![KEY_LEFTCTRL + 8, KEY_LEFTSHIFT + 8]),
                RecordedKeyboardEvent::Modifiers(1, true, true, false, false),
            ]
        );
        state.events.clear();

        // 2. Single release of Ctrl immediately clears ctrl (proving no XKB refcount drift).
        keyboard.input::<(), _>(
            &mut state,
            Keycode::from(KEY_LEFTCTRL + 8),
            KeyState::Released,
            SERIAL_COUNTER.next_serial(),
            InputTime::from_millis(20),
            |_, _, _| FilterResult::Forward,
        );
        let mods = keyboard.modifier_state();
        assert!(!mods.ctrl && mods.shift);
        state.events.clear();

        // 3. Leave window 1 while Shift is still held: no spurious key release forwarded,
        // and keyboard state is reset cleanly.
        clear_keyboard_focus_and_keys(&mut state, &keyboard, SERIAL_COUNTER.next_serial(), 30);
        assert_eq!(state.events, vec![RecordedKeyboardEvent::Leave(1)]);
        assert!(keyboard.pressed_keys().is_empty());
        assert!(!keyboard.modifier_state().shift);
        state.events.clear();

        // 4. Re-enter window 2 with Alt held (e.g., Alt+Tab): receives Enter + Modifiers(alt=true),
        // with zero spurious Key(Alt, Pressed) events.
        sync_keyboard_enter(
            &mut state,
            &keyboard,
            Some(MockKeyboardTarget(2)),
            &[KEY_LEFTALT],
            SERIAL_COUNTER.next_serial(),
            40,
        );
        assert!(keyboard.modifier_state().alt);
        assert_eq!(
            state.events,
            vec![
                RecordedKeyboardEvent::Enter(2, vec![KEY_LEFTALT + 8]),
                RecordedKeyboardEvent::Modifiers(2, false, false, true, false),
            ]
        );
    }

    #[test]
    fn client_key_repeat_is_delivered_as_press_without_release() {
        const KEY_A: u32 = 30;

        let mut seat_state = SeatState::new();
        let mut seat = seat_state.new_seat("seat0");
        let keyboard = seat
            .add_keyboard(XkbConfig::default(), KEY_REPEAT_DELAY_MS, 0)
            .unwrap();
        let mut state = MockSeatState {
            seat_state,
            events: Vec::new(),
        };
        sync_keyboard_enter(
            &mut state,
            &keyboard,
            Some(MockKeyboardTarget(1)),
            &[],
            SERIAL_COUNTER.next_serial(),
            0,
        );

        // Not held: a repeat arriving after the release is dropped.
        state.events.clear();
        assert!(!repeat_held_key(&mut state, &keyboard, KEY_A, 5));
        assert!(state.events.is_empty());

        keyboard.input::<(), _>(
            &mut state,
            Keycode::from(KEY_A + 8),
            KeyState::Pressed,
            SERIAL_COUNTER.next_serial(),
            InputTime::from_millis(10),
            |_, _, _| FilterResult::Forward,
        );
        state.events.clear();

        assert!(repeat_held_key(&mut state, &keyboard, KEY_A, 20));
        assert_eq!(
            state.events,
            vec![RecordedKeyboardEvent::Key(1, KEY_A + 8, KeyState::Pressed),]
        );
        // Modifiers never repeat.
        keyboard.input::<(), _>(
            &mut state,
            Keycode::from(42u32 + 8),
            KeyState::Pressed,
            SERIAL_COUNTER.next_serial(),
            InputTime::from_millis(25),
            |_, _, _| FilterResult::Forward,
        );
        state.events.clear();
        assert!(!repeat_held_key(&mut state, &keyboard, 42, 30));
        assert!(state.events.is_empty());
        // Still held afterwards, so the final release from the client lifts it.
        assert!(keyboard.pressed_keys().contains(&Keycode::from(KEY_A + 8)));
    }
}
