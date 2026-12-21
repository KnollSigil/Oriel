//! Shared wire protocol and stream framing for Oriel.

pub mod live_trace;
pub mod rate_limit;
pub mod resources;
pub mod selection;
pub mod smart_tile;
pub mod transfers;
pub mod xfer;
pub mod xfer_fuse;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Current protocol version, sent in the control-stream preamble.
pub const PROTOCOL_VERSION: u32 = 41;

/// Client-requested video quality ceiling and separate bandwidth caps for streaming and file
/// transfers (`0` bytes/s means unlimited).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamLimits {
    /// Upper bound for adaptive DCT quality (`22..=95`).
    pub max_video_quality: u8,
    /// Streaming bandwidth limit in bytes/s (`0` = unlimited).
    pub streaming_bps: u64,
    /// File-transfer bandwidth limit in bytes/s (`0` = unlimited).
    pub transfer_bps: u64,
}

impl Default for StreamLimits {
    fn default() -> Self {
        Self {
            max_video_quality: 90,
            streaming_bps: 0,
            transfer_bps: 0,
        }
    }
}

impl StreamLimits {
    pub fn sanitized(self) -> Self {
        Self {
            max_video_quality: self.max_video_quality.clamp(22, 95),
            streaming_bps: self.streaming_bps,
            transfer_bps: self.transfer_bps,
        }
    }
}

/// Whether `layout` is a plausible GNOME `button-layout` (e.g. `appmenu:minimize,maximize,close`,
/// or `close,minimize` with no `:` for left-side buttons only) for
/// [`ControlMessage::ButtonLayout`]. The allowed characters keep the value safe to embed in
/// GSettings keyfile and GTK `settings.ini` values (no quotes, escapes or newlines).
pub fn is_valid_button_layout(layout: &str) -> bool {
    !layout.is_empty()
        && layout.len() <= 256
        && layout
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, ':' | ',' | '-' | '_'))
}

/// Magic bytes that open the control-stream preamble (see [`write_protocol_preamble`]).
pub const PROTOCOL_MAGIC: [u8; 4] = *b"RWLD";

/// QUIC application close code the server sends when the client speaks a different
/// protocol version. The close reason carries a human-readable explanation.
pub const CLOSE_CODE_PROTOCOL_MISMATCH: u32 = 0x5257_0002;

/// QUIC application close code the server sends to a display client whose session was
/// taken over by a newer display client. Clients must not auto-reconnect on it, or two
/// clients would keep taking the session from each other.
pub const CLOSE_CODE_SUPERSEDED: u32 = 0x5257_0001;

/// An inclusive range of UDP ports the server may listen on; a single port is a range
/// of one. Written as `7443` or `7443-7462`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PortRange {
    start: u16,
    end: u16,
}

impl PortRange {
    /// `start..=end`; port 0 is not allowed, since it means "any port" to the OS.
    pub fn new(start: u16, end: u16) -> Result<Self> {
        if start == 0 {
            bail!("port 0 is not a valid port (leave the port out to use any free port)");
        }
        if start > end {
            bail!("port range {start}-{end} is empty (the first port must not exceed the last)");
        }
        Ok(Self { start, end })
    }

    pub fn start(&self) -> u16 {
        self.start
    }

    pub fn end(&self) -> u16 {
        self.end
    }

    pub fn contains(&self, port: u16) -> bool {
        (self.start..=self.end).contains(&port)
    }

    pub fn ports(&self) -> std::ops::RangeInclusive<u16> {
        self.start..=self.end
    }
}

impl std::fmt::Display for PortRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.start == self.end {
            write!(f, "{}", self.start)
        } else {
            write!(f, "{}-{}", self.start, self.end)
        }
    }
}

impl std::str::FromStr for PortRange {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let parse_port = |p: &str| -> Result<u16> {
            let p = p.trim();
            p.parse::<u16>()
                .with_context(|| format!("'{p}' is not a port number (1-65535)"))
        };
        match s.split_once('-') {
            Some((start, end)) => Self::new(parse_port(start)?, parse_port(end)?),
            None => {
                let port = parse_port(s)?;
                Self::new(port, port)
            }
        }
    }
}

impl Serialize for PortRange {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

/// Accepts the string form, or a bare port number (as saved by older clients).
impl<'de> Deserialize<'de> for PortRange {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl serde::de::Visitor<'_> for Visitor {
            type Value = PortRange;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a UDP port or a port range like \"7443-7462\"")
            }

            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<PortRange, E> {
                let port =
                    u16::try_from(v).map_err(|_| E::custom(format!("port {v} is out of range")))?;
                PortRange::new(port, port).map_err(E::custom)
            }

            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<PortRange, E> {
                let v =
                    u64::try_from(v).map_err(|_| E::custom(format!("port {v} is out of range")))?;
                self.visit_u64(v)
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<PortRange, E> {
                v.parse().map_err(E::custom)
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}

/// Maximum allowed control frame size (16 MiB) to prevent unbounded allocations.
pub const MAX_CONTROL_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Largest control frame accepted before the peer has authenticated: an
/// [`ControlMessage::AuthRequest`] is a token and a few small fields, so an unauthenticated
/// peer cannot make the server allocate [`MAX_CONTROL_FRAME_BYTES`].
pub const MAX_AUTH_FRAME_BYTES: usize = 4096;

/// Maximum allowed encoded video frame payload size (64 MiB) to accommodate 4K/5K HiDPI frames.
pub const MAX_VIDEO_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Maximum UTF-8 selection payload size (4 MiB) read from clipboard or primary selection pipes.
pub const MAX_SELECTION_BYTES: usize = 4 * 1024 * 1024;

/// Read a selection pipe until end of file, at most [`MAX_SELECTION_BYTES`], giving up at
/// `timeout` so a misbehaving owner cannot pin a thread. Returns the bytes read and whether
/// they are complete (end of file reached within the limits).
pub fn read_selection_fd(
    fd: std::os::fd::OwnedFd,
    timeout: std::time::Duration,
) -> (Vec<u8>, bool) {
    read_selection_fd_max(fd, timeout, MAX_SELECTION_BYTES)
}

/// [`read_selection_fd`] with a limit of `max` bytes.
pub fn read_selection_fd_max(
    fd: std::os::fd::OwnedFd,
    timeout: std::time::Duration,
    max: usize,
) -> (Vec<u8>, bool) {
    use std::os::fd::AsRawFd;
    let raw = fd.as_raw_fd();
    let deadline = std::time::Instant::now() + timeout;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let rem = deadline.saturating_duration_since(std::time::Instant::now());
        if rem.is_zero() {
            return (buf, false);
        }
        let mut pfd = libc::pollfd {
            fd: raw,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` is a valid pollfd for the duration of the call.
        let rc = unsafe { libc::poll(&mut pfd, 1, rem.as_millis().min(i32::MAX as u128) as i32) };
        if rc < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return (buf, false);
        }
        if rc == 0 {
            return (buf, false);
        }
        // One byte past the limit tells "exactly at the limit" from "over it".
        let max_read = chunk.len().min(max + 1 - buf.len());
        // SAFETY: `chunk` has room for `max_read` bytes.
        let n = unsafe { libc::read(raw, chunk.as_mut_ptr().cast::<libc::c_void>(), max_read) };
        if n == 0 {
            return (buf, true);
        }
        if n < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return (buf, false);
        }
        buf.extend_from_slice(&chunk[..n as usize]);
        if buf.len() > max {
            buf.truncate(max);
            return (buf, false);
        }
    }
}

/// Maximum allowed cursor bitmap width/height in pixels.
pub const MAX_CURSOR_DIM: u32 = 512;

/// Maximum number of graphics tablets tracked per session.
pub const MAX_TABLETS: usize = 32;

/// Maximum number of graphics tablet tools tracked per session.
pub const MAX_TABLET_TOOLS: usize = 64;

/// Maximum number of tip or button transitions accepted in a single [`TabletToolFrame`].
pub const MAX_TABLET_EVENTS_PER_FRAME: usize = 64;

/// Maximum number of simultaneously held native buttons tracked per tablet tool.
pub const MAX_TABLET_BUTTONS: usize = 32;

/// Linux `evdev` code for `BTN_LEFT`, shared by stylus tip contact and mapped left-click buttons.
pub const TABLET_BTN_LEFT: u32 = 0x110;

/// Apply a stylus tip transition to `(tip_down, buttons)` and return `Some(pressed)` when the
/// unified [`TABLET_BTN_LEFT`] state changes.
pub fn apply_tablet_emulated_tip(
    tip_down: &mut bool,
    buttons: &std::collections::HashSet<u32>,
    pressed: bool,
) -> Option<bool> {
    let prev = *tip_down || buttons.contains(&TABLET_BTN_LEFT);
    *tip_down = pressed;
    let next = *tip_down || buttons.contains(&TABLET_BTN_LEFT);
    (prev != next).then_some(next)
}

/// Apply a mapped pointer button transition to `(tip_down, buttons)` and return `true` when a
/// pointer button event should be emitted.
pub fn apply_tablet_emulated_button(
    tip_down: bool,
    buttons: &mut std::collections::HashSet<u32>,
    ptr_btn: u32,
    pressed: bool,
) -> bool {
    if ptr_btn == TABLET_BTN_LEFT {
        let prev = tip_down || buttons.contains(&TABLET_BTN_LEFT);
        if pressed {
            buttons.insert(TABLET_BTN_LEFT);
        } else {
            buttons.remove(&TABLET_BTN_LEFT);
        }
        let next = tip_down || buttons.contains(&TABLET_BTN_LEFT);
        prev != next
    } else if pressed {
        buttons.insert(ptr_btn)
    } else {
        buttons.remove(&ptr_btn)
    }
}

/// Maximum UTF-8 byte length accepted for tablet metadata strings (`name`, `path`).
pub const MAX_TABLET_STR_LEN: usize = 256;

/// Strip embedded NUL bytes and truncate `s` on a UTF-8 char boundary to [`MAX_TABLET_STR_LEN`].
pub fn sanitize_tablet_string(mut s: String) -> String {
    s.retain(|c| c != '\0');
    if s.len() > MAX_TABLET_STR_LEN {
        let mut end = MAX_TABLET_STR_LEN;
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        s.truncate(end);
    }
    s
}

/// Tablet tool capability bitmask matching `zwp_tablet_tool_v2::Capability`.
pub const TABLET_CAP_TILT: u32 = 1 << 0;
pub const TABLET_CAP_PRESSURE: u32 = 1 << 1;
pub const TABLET_CAP_DISTANCE: u32 = 1 << 2;
pub const TABLET_CAP_ROTATION: u32 = 1 << 3;
pub const TABLET_CAP_SLIDER: u32 = 1 << 4;
pub const TABLET_CAP_WHEEL: u32 = 1 << 5;

/// Physical tool type matching `zwp_tablet_tool_v2::Type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TabletToolType {
    Pen,
    Eraser,
    Brush,
    Pencil,
    Airbrush,
    Finger,
    Mouse,
    Lens,
}

/// Batched per-frame update for a graphics tablet tool (`zwp_tablet_tool_v2.frame`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct TabletToolFrame {
    pub tool_id: u32,
    /// `(tablet_id, window_id)` when the tool entered proximity in this frame.
    pub proximity_in: Option<(u32, WindowId)>,
    pub proximity_out: bool,
    pub window_id: Option<WindowId>,
    /// Surface-local logical coordinates `(x, y)`.
    pub motion: Option<(f64, f64)>,
    /// Ordered tip contact transitions (`true` = down, `false` = up).
    pub tip_events: Vec<bool>,
    /// Ordered barrel/tool button transitions `(evdev_button, pressed)`.
    pub buttons: Vec<(u32, bool)>,
    /// Normalized pressure in `0..=65535`.
    pub pressure: Option<u32>,
    /// Normalized hover distance in `0..=65535`.
    pub distance: Option<u32>,
    /// Tilt along `(x, y)` in degrees.
    pub tilt: Option<(f64, f64)>,
    /// Z-rotation in degrees clockwise.
    pub rotation: Option<f64>,
    /// Normalized slider position in `-65535..=65535`.
    pub slider: Option<i32>,
    /// Wheel delta `(degrees, discrete_clicks)`.
    pub wheel: Option<(f64, i32)>,
    pub time_ms: u32,
}

impl TabletToolFrame {
    /// Whether this frame contains no state changes worth transmitting.
    pub fn is_empty(&self) -> bool {
        self.proximity_in.is_none()
            && !self.proximity_out
            && self.motion.is_none()
            && self.tip_events.is_empty()
            && self.buttons.is_empty()
            && self.pressure.is_none()
            && self.distance.is_none()
            && self.tilt.is_none()
            && self.rotation.is_none()
            && self.slider.is_none()
            && self.wheel.is_none()
    }
}

/// Map a Linux evdev stylus/tablet tool button code to a fallback pointer button code.
pub fn map_stylus_button_to_pointer(button: u32) -> Option<u32> {
    match button {
        0x14b => Some(0x111),          // BTN_STYLUS -> BTN_RIGHT
        0x14c => Some(0x112),          // BTN_STYLUS2 -> BTN_MIDDLE
        0x149 => Some(0x113),          // BTN_STYLUS3 -> BTN_SIDE
        0x110..=0x117 => Some(button), // BTN_LEFT..=BTN_TASK
        _ => None,
    }
}

/// Convert a normalized `0..=65535` tablet axis value to `[0.0, 1.0]`, adding a half-step
/// offset for interior values so `(v * 65535.0) as u32` round-trips identically in Smithay.
pub fn tablet_u16_to_unit_f64(raw: u32) -> f64 {
    match raw.min(65535) {
        0 => 0.0,
        65535 => 1.0,
        v => (v as f64 + 0.5) / 65535.0,
    }
}

/// Convert a signed normalized `-65535..=65535` tablet axis value to `[-1.0, 1.0]`, adding a
/// half-step offset away from zero so `(v * 65535.0) as i32` round-trips identically in Smithay.
pub fn tablet_i16_to_signed_unit_f64(raw: i32) -> f64 {
    match raw.clamp(-65535, 65535) {
        0 => 0.0,
        65535 => 1.0,
        -65535 => -1.0,
        v if v > 0 => (v as f64 + 0.5) / 65535.0,
        v => (v as f64 - 0.5) / 65535.0,
    }
}

/// Ordered preference list of text MIME types for clipboard and primary selection sync.
pub const SUPPORTED_TEXT_MIMES: &[&str] = &[
    "text/plain;charset=utf-8",
    "text/plain;charset=UTF-8",
    "UTF8_STRING",
    "text/plain",
    "STRING",
    "TEXT",
];

/// Unique identifier for a remote Wayland window (`xdg_toplevel` or `xdg_popup`).
pub type WindowId = u64;

/// Supported video codecs negotiated between server and client.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VideoCodec {
    Lz4Delta,
    H264,
    Hevc,
    Av1,
    SmartTile,
}

/// Identifies the role of a newly opened unidirectional QUIC stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamHeader {
    Video {
        window_id: WindowId,
        codec: VideoCodec,
    },
    AudioPlayback,
    AudioPlaybackApp {
        stream_id: u32,
        app_name: String,
        media_name: String,
        icon_name: String,
        media_role: String,
    },
    AudioCapture,
}

/// High-bit tag applied to `launch_id` values representing server-managed persistent PTYs.
/// Disjoint from [`WINDOW_LAUNCH_ID_BASE`] used for GUI windows.
pub const PTY_LAUNCH_ID_BASE: u64 = 1u64 << 61;

/// High-bit tag of the `launch_id` of a window listed as a program of its own (one no
/// launch claimed): `WINDOW_LAUNCH_ID_BASE | window_id`.
pub const WINDOW_LAUNCH_ID_BASE: u64 = 1u64 << 62;

/// The window a program entry shows: its own window for a window entry
/// ([`WINDOW_LAUNCH_ID_BASE`]), else `claimed`, the window an
/// [`ControlMessage::AppWindow`] named.
pub fn program_window(launch_id: u64, claimed: Option<WindowId>) -> Option<WindowId> {
    if launch_id & WINDOW_LAUNCH_ID_BASE != 0 {
        Some(launch_id & !WINDOW_LAUNCH_ID_BASE)
    } else {
        claimed
    }
}

/// Identifies the role of a newly opened secondary bidirectional QUIC stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BidiStreamHeader {
    /// Remote PTY terminal session (zero Wayland/PipeWire required on server).
    Pty {
        /// If `Some(id)`, reattach to an existing persistent server PTY;
        /// if `None`, spawn a new persistent PTY.
        pty_id: Option<u64>,
        /// Byte offset already received by the client; on reattach the server
        /// replays any buffered output produced after this offset.
        resume_offset: u64,
        cols: u16,
        rows: u16,
        command: Option<String>,
    },
    /// List a directory inside a file offer (see [`ControlMessage::ClipboardOffer`]). The
    /// owner replies with one [`xfer::FileListReply`] frame.
    FileList {
        offer_id: u64,
        /// Root name followed by the components below it.
        path: Vec<String>,
    },
    /// Read a file inside a file offer from `offset`. The owner replies with one
    /// [`xfer::FileReadReply`] frame followed by the raw bytes up to EOF; the reader stops
    /// the stream to cancel.
    FileRead {
        offer_id: u64,
        /// Root name followed by the components below it.
        path: Vec<String>,
        offset: u64,
    },
    /// Read type `mime` of selection `offer_id` (see [`ControlMessage::ClipboardOffer`]).
    /// The owner replies with one [`selection::SelectionDataReply`] frame followed by the
    /// raw data up to EOF; the reader stops the stream to cancel.
    SelectionData { offer_id: u64, mime: String },
}

/// Framed messages exchanged over a bidirectional PTY QUIC stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PtyMessage {
    /// Sent by the server immediately upon creating or reattaching to a PTY,
    /// carrying the current byte offset so future reconnects stay exact.
    Attached {
        pty_id: u64,
        stream_offset: u64,
    },
    /// Historical buffered output replayed on reattach (already accounted for in `stream_offset`).
    Replay(Vec<u8>),
    /// Sent by the server when a reattach is rejected because another terminal is already attached.
    Busy,
    Data(Vec<u8>),
    Resize {
        cols: u16,
        rows: u16,
    },
    /// Sent by the client on intentional close (e.g., terminal tab closed via SIGHUP).
    Close,
    /// Sent by the server when the PTY stream is intentionally detached on request
    /// (`ControlMessage::DetachPty`), so the local terminal exits cleanly without
    /// auto-reattaching while the remote PTY stays alive.
    Detached,
    Exit(i32),
}

/// Metadata + optional icon bytes for a discovered remote `.desktop` application.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteAppEntry {
    pub id: String,
    pub name: String,
    pub generic_name: Option<String>,
    pub keywords: Vec<String>,
    pub exec: String,
    pub categories: Vec<String>,
    /// `Terminal=true`: the program needs a terminal, so the client runs `exec` in a
    /// remote PTY shown in a local terminal emulator instead of as a GUI launch.
    pub terminal: bool,
    pub icon_mime: Option<String>,
    pub icon_data: Vec<u8>,
    /// `icon_data` is a symbolic (monochrome) icon: clients recolour it to their
    /// foreground colour instead of drawing its stock grey.
    pub icon_symbolic: bool,
}

/// Lifecycle state of a launched remote application.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LaunchState {
    Launching,
    Running,
    Exited(i32),
}

/// Kind of session discovered on a host (`oriel-server sessions --json`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionKind {
    /// Attach to an existing KWin Wayland session (host desktop or nested KWin).
    Kwin,
    /// Start an isolated Oriel guest compositor session.
    Guest,
}

/// One session choice reported by `oriel-server sessions --json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredSession {
    /// Selector accepted by `oriel-server attach --session <id>`
    /// (e.g. `"kwin:/run/user/1000/wayland-0"` or `"guest"`).
    pub id: String,
    pub kind: SessionKind,
    /// Human-readable label shown in CLI tables and the client session picker.
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wayland_socket: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dbus_address: Option<String>,
    /// Whether an `oriel-server` daemon is currently serving this session.
    #[serde(default)]
    pub active: bool,
}

/// What an authenticated connection is used for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClientRole {
    /// Full desktop session: windows, input, clipboard and audio. The server serves one
    /// display client at a time; a newly authenticated one takes over the session and the
    /// previous one is closed with [`CLOSE_CODE_SUPERSEDED`].
    Display,
    /// Only tunnels remote PTY streams. Never takes over, or is taken over by, a display
    /// client.
    PtyOnly,
}

/// Bidirectional control-stream messages (QUIC stream 0).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ControlMessage {
    /// Client -> Server authentication and capability advertisement.
    AuthRequest {
        token: String,
        role: ClientRole,
        supported_codecs: Vec<VideoCodec>,
        enable_audio_bridge: bool,
        /// Initial effective display scale factor (>= 1.0) so the server can configure
        /// its virtual output and XWayland DPI before the first app launches.
        initial_scale: f64,
        /// When `true`, any remote GUI windows already open on the server start detached
        /// (hidden on the client until explicitly attached).
        start_detached: bool,
    },
    /// Server -> Client authentication result.
    AuthResponse {
        accepted: bool,
        reason: Option<String>,
        selected_codec: VideoCodec,
    },

    /// Server -> Client: a new `xdg_toplevel` window appeared.
    WindowCreated {
        window_id: WindowId,
        title: String,
        app_id: String,
        width: u32,
        height: u32,
    },
    /// Server -> Client: a toplevel's dialog relationship: the window it is a dialog of
    /// (`xdg_toplevel.set_parent`, X11 `WM_TRANSIENT_FOR`), `None` for an ordinary window,
    /// and whether it is modal (`xdg_dialog_v1.set_modal`, X11 `_NET_WM_STATE_MODAL`).
    /// Sent after [`ControlMessage::WindowCreated`] and whenever either changes. The parent
    /// may not be announced yet; the client applies the link once it is.
    WindowParent {
        window_id: WindowId,
        parent_id: Option<WindowId>,
        modal: bool,
    },
    /// Server -> Client: a new `xdg_popup` appeared relative to a parent window.
    PopupCreated {
        window_id: WindowId,
        parent_id: WindowId,
        x: i32,
        y: i32,
        width: u32,
        height: u32,
    },
    /// Server -> Client: an `xdg_popup` was repositioned relative to its parent.
    PopupRepositioned {
        window_id: WindowId,
        x: i32,
        y: i32,
        width: u32,
        height: u32,
    },
    /// Server -> Client: encoded BGRA (`Argb8888`) pixel buffer for an `xdg_popup`,
    /// using the session's negotiated `VideoCodec` (`SmartTile` by default).
    PopupFrame {
        window_id: WindowId,
        width: u32,
        height: u32,
        logical_width: u32,
        logical_height: u32,
        /// The popup's window rectangle inside the frame; see [`VideoFrameHeader::geometry`].
        geometry: FrameRect,
        /// See [`VideoFrameHeader::input_bounds`].
        input_bounds: FrameRect,
        is_keyframe: bool,
        bgra: Vec<u8>,
    },
    /// Server -> Client: remote app requested interactive window move (`xdg_toplevel.move`).
    StartMove { window_id: WindowId },
    /// Server -> Client: remote app requested interactive window resize (`xdg_toplevel.resize`).
    StartResize { window_id: WindowId, edge: u32 },
    /// Server -> Client: remote app requested maximize or unmaximize (`xdg_toplevel.set_maximized` / `unset_maximized`).
    SetMaximized {
        window_id: WindowId,
        maximized: bool,
    },
    /// Server -> Client: remote app requested minimize (`xdg_toplevel.set_minimized`).
    SetMinimized { window_id: WindowId },
    /// Server -> Client: remote app requested fullscreen or unfullscreen (`xdg_toplevel.set_fullscreen` / `unset_fullscreen`).
    SetFullscreen {
        window_id: WindowId,
        fullscreen: bool,
    },
    /// Server -> Client: remote app requested the compositor window menu (`xdg_toplevel.show_window_menu`).
    ShowWindowMenu { window_id: WindowId, x: i32, y: i32 },
    /// Server -> Client: remote app requested server-side or client-side decorations (`zxdg_toplevel_decoration_v1`).
    SetDecorationMode {
        window_id: WindowId,
        server_side: bool,
    },
    /// Server -> Client or Client -> Server: window size/state update.
    WindowConfigured {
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
    /// Server -> Client or Client -> Server: window closed.
    WindowClosed { window_id: WindowId },

    /// Client -> Server: pointer moved in surface-local logical coordinates.
    PointerMotion { window_id: WindowId, x: f64, y: f64 },
    /// Client -> Server: pointer button pressed or released (Linux evdev button code).
    PointerButton {
        window_id: WindowId,
        button: u32,
        pressed: bool,
    },
    /// Client -> Server: scroll wheel / touchpad axis event.
    PointerAxis {
        window_id: WindowId,
        dx: f64,
        dy: f64,
    },
    /// Client -> Server: keyboard key event (evdev keycode).
    KeyEvent {
        window_id: WindowId,
        keycode: u32,
        pressed: bool,
    },
    /// Client -> Server: held key `keycode` auto-repeated locally, at the client's
    /// repeat delay and rate. The server's apps are told not to repeat keys themselves,
    /// since network delay on the release would make them repeat a key that was only
    /// tapped; the server delivers each repeat as another press of the held key, with no release.
    KeyRepeat { window_id: WindowId, keycode: u32 },

    /// Bidirectional: the sender's clipboard changed (see [`selection`]). `mimes` are the
    /// types the receiver fetches on paste with [`BidiStreamHeader::SelectionData`];
    /// `text` is the text when small; `files` are files presented as paths, read on demand
    /// with [`BidiStreamHeader::FileList`] / [`BidiStreamHeader::FileRead`].
    ClipboardOffer {
        offer_id: u64,
        mimes: Vec<String>,
        text: Option<String>,
        files: Option<xfer::FileOffer>,
    },
    /// Client -> Server: a local drag entered remote window `window_id` at surface-local
    /// `x`/`y`. The server drags it over the window's apps until
    /// [`ControlMessage::DragLeave`] or [`ControlMessage::DragDrop`]. Its data is offered
    /// like [`ControlMessage::ClipboardOffer`]: `mimes` fetched from offer `offer_id` with
    /// [`BidiStreamHeader::SelectionData`] (until [`ControlMessage::DragFinished`]),
    /// `files` presented as paths.
    DragEnter {
        window_id: WindowId,
        x: f64,
        y: f64,
        offer_id: u64,
        mimes: Vec<String>,
        files: Option<xfer::FileOffer>,
    },
    /// Client -> Server: the drag from [`ControlMessage::DragEnter`] moved.
    DragMotion { window_id: WindowId, x: f64, y: f64 },
    /// Client -> Server: the drag left the window it entered (cancelled there).
    DragLeave,
    /// Client -> Server: the drag was dropped where it last moved to.
    DragDrop,
    /// Server -> Client: the app the drag with offer `offer_id` (from
    /// [`ControlMessage::DragEnter`]) was dropped on is done with its data, or the drag
    /// ended without a drop: the client can end the local drag.
    DragFinished { offer_id: u64 },
    /// Server -> Client: an app in remote window `window_id` started a drag that can leave
    /// the session (files, text, images). The client continues it on the local desktop;
    /// its data is offered like [`ControlMessage::ClipboardOffer`] (`mimes` fetched from
    /// offer `offer_id`). Over remote windows the client keeps sending ordinary pointer
    /// motion and the button release, which the server's drag follows.
    RemoteDragStart {
        window_id: WindowId,
        offer_id: u64,
        mimes: Vec<String>,
        files: Option<xfer::FileOffer>,
    },
    /// Client -> Server: the drag from [`ControlMessage::RemoteDragStart`] left the remote
    /// windows, so it is over no session app.
    RemoteDragLeave,
    /// Client -> Server: the drag from [`ControlMessage::RemoteDragStart`] ended outside the
    /// remote windows (dropped on a local app or cancelled); end it in the session too.
    RemoteDragEnd,
    /// Bidirectional: UTF-8 primary selection (middle-click paste) text synchronization.
    PrimarySelectionText { text: String },
    /// Server -> Client: enable/disable host microphone capture based on remote app demand.
    SetMicActive { active: bool },
    /// Server -> Client: cursor visibility or named cursor shape update.
    CursorUpdate {
        window_id: WindowId,
        visible: bool,
        shape_name: String,
    },
    /// Server -> Client: surface-based cursor bitmap (`Argb8888` BGRA bytes + logical hotspot).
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

    /// Client -> Server: request list of discovered `.desktop` applications.
    ListApps,
    /// Server -> Client: list of discovered `.desktop` applications with optional icons.
    AppList { apps: Vec<RemoteAppEntry> },
    /// Client -> Server: launch a remote GUI application inside the headless Wayland session.
    LaunchApp {
        launch_id: u64,
        name: Option<String>,
        exec: String,
    },
    /// Server -> Client: lifecycle state update for a launched remote application.
    AppState {
        launch_id: u64,
        name: String,
        state: LaunchState,
    },
    /// Server -> Client: launched program `launch_id` showed its window `window_id`. Sent
    /// after the program's [`ControlMessage::AppState`]. Windows that no launch claims are
    /// listed as programs of their own instead ([`WINDOW_LAUNCH_ID_BASE`]).
    AppWindow { launch_id: u64, window_id: WindowId },
    /// Client -> Server: hold (`paused`) or release the server's reads of file `path` of
    /// offer `offer_id`, which the client offered. Reads must be paused where they happen:
    /// a reader waiting on a sender that stopped would time out.
    PauseTransfer {
        offer_id: u64,
        path: Vec<String>,
        paused: bool,
    },
    /// Client -> Server: terminate a launched remote application (`SIGTERM`, or `SIGKILL` if `force`).
    TerminateApp { launch_id: u64, force: bool },
    /// Client -> Server: XDG `org.freedesktop.appearance` `color-scheme` preference
    /// (`0` = no preference, `1` = prefer dark, `2` = prefer light).
    ColorScheme { scheme: u32 },
    /// Client -> Server: local keyboard focus entered a remote window with the
    /// given evdev keycodes already depressed (mirrors `wl_keyboard::enter`).
    KeyboardEnter {
        window_id: WindowId,
        pressed_keys: Vec<u32>,
    },
    /// Client -> Server: local keyboard focus left a remote window
    /// (mirrors `wl_keyboard::leave`).
    KeyboardLeave { window_id: WindowId },
    /// Client -> Server: acknowledges decoding of a video frame (`pts_ns`) for
    /// end-to-end in-flight frame pacing and low-latency frame dropping.
    FrameAck { window_id: WindowId, pts_ns: u64 },
    /// Client -> Server: updates the session's active display scale factor (>= 1.0)
    /// used for virtual `wl_output` fallback and global XWayland HiDPI scaling.
    DisplayScale { scale_factor: f64 },
    /// Client -> Server: GNOME `org.gnome.desktop.wm.preferences` `button-layout`
    /// (e.g. `appmenu:minimize,maximize,close`) so remote apps draw the same
    /// titlebar buttons as local ones. `None` means the client's desktop has no
    /// preference, and the server uses its default layout.
    ButtonLayout { layout: Option<String> },
    /// Client -> Server: XDG `org.freedesktop.appearance` `accent-color` as sRGB components
    /// in `[0, 1]`. `None` means the client's desktop has no accent preference.
    AccentColor { rgb: Option<[f64; 3]> },
    /// Client -> Server: XDG `org.freedesktop.appearance` `contrast`
    /// (`0` = no preference, `1` = higher contrast).
    Contrast { contrast: u32 },
    /// Client -> Server: the local pointer left a remote window (mirrors `wl_pointer::leave`).
    PointerLeave { window_id: WindowId },
    /// Client -> Server: a graphics tablet device was added (`zwp_tablet_v2`).
    /// `usb_id` is `(vid, pid)`.
    TabletAdded {
        tablet_id: u32,
        name: String,
        usb_id: Option<(u32, u32)>,
        path: Option<String>,
    },
    /// Client -> Server: a graphics tablet device was removed (`zwp_tablet_v2.removed`).
    TabletRemoved { tablet_id: u32 },
    /// Client -> Server: a graphics tablet tool was added (`zwp_tablet_tool_v2`).
    TabletToolAdded {
        tool_id: u32,
        tool_type: TabletToolType,
        hardware_serial: u64,
        hardware_id_wacom: u64,
        capabilities: u32,
    },
    /// Client -> Server: a graphics tablet tool was removed (`zwp_tablet_tool_v2.removed`).
    TabletToolRemoved { tool_id: u32 },
    /// Client -> Server: batched per-frame event sequence for a graphics tablet tool.
    TabletToolFrame(TabletToolFrame),
    /// Server -> Client: tablet tool cursor visibility or named cursor shape update.
    TabletToolCursorUpdate {
        tool_id: u32,
        visible: bool,
        shape_name: String,
    },
    /// Server -> Client: tablet tool surface-based cursor bitmap (`Argb8888` BGRA + hotspot).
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
    /// Client -> Server: whether the server downscales frames an app renders above its
    /// window's display scale (an integer-scale app on a fractional-scale display) to that
    /// scale before streaming them. Applies to the session from then on; enabled by default.
    ServerDownscale { enabled: bool },
    /// Client -> Server: maximum video quality and separate streaming / file-transfer
    /// bandwidth caps (`0` = unlimited). Applies live to the session.
    StreamLimits(StreamLimits),
    /// Server -> Client: periodic process CPU/RAM/GPU/VRAM usage of `oriel-server`.
    ResourceUsage(resources::ResourceUsage),
    /// Server -> Client: whether a live trace reader is currently attached to `oriel-server`.
    TraceStatus { active: bool },
    /// Client -> Server: enable or disable live trace attachment to `oriel-server`.
    SetTracingAllowed { allowed: bool },
    /// Client -> Server: drop a user-triggered issue marker into active server live traces.
    MarkIssue,

    /// Server -> Client: a remote app posted (or, for an `id` already shown, updated) a
    /// desktop notification (`org.freedesktop.Notifications.Notify`). The client shows it
    /// with its own desktop's notification service.
    Notification(RemoteNotification),
    /// Server -> Client: the remote app withdrew notification `id`
    /// (`org.freedesktop.Notifications.CloseNotification`).
    CloseNotification { id: u32 },
    /// Client -> Server: notification `id` was closed locally, with the
    /// `NotificationClosed` reason code of the spec (1 expired, 2 dismissed, 3 closed by
    /// a `CloseNotification` call, 4 other).
    NotificationClosed { id: u32, reason: u32 },
    /// Client -> Server: the user invoked action `action_key` of notification `id`
    /// (`"default"` for a click on the notification itself). `activation_token` is the
    /// `xdg-activation` token the local notification service issued for the click
    /// (`ActivationToken` signal), which lets the client raise the app's window; see
    /// [`ControlMessage::ActivateWindow`].
    NotificationAction {
        id: u32,
        action_key: String,
        activation_token: Option<String>,
    },
    /// Server -> Client: raise and focus remote window `window_id` with the local
    /// `xdg-activation` token `activation_token`, which came with a
    /// [`ControlMessage::NotificationAction`].
    ActivateWindow {
        window_id: WindowId,
        activation_token: String,
    },
    /// Server -> Client: current state of the host's `org.freedesktop.secrets` service,
    /// pushed after authentication and whenever it changes. `error` carries the reason if
    /// the last [`ControlMessage::StartSecretsService`] or
    /// [`ControlMessage::StopSecretsService`] failed.
    SecretsStatus {
        state: SecretsServiceState,
        error: Option<String>,
    },
    /// Client -> Server: start a hosted secrets service on the host user bus with prompts
    /// shown inside this Oriel session, when none is already running.
    StartSecretsService,
    /// Client -> Server: lock all collections and stop the secrets service hosted by Oriel.
    /// Does nothing when the running service belongs to an external session.
    StopSecretsService,
    /// Client -> Server: detach an individual remote GUI window (close locally and stop
    /// streaming frames while keeping the window alive on the server).
    DetachWindow { window_id: WindowId },
    /// Client -> Server: reattach a previously detached remote GUI window.
    AttachWindow { window_id: WindowId },
    /// Client -> Server: detach an attached persistent remote PTY (close the local terminal
    /// cleanly while keeping the remote shell alive in detached state).
    DetachPty { pty_id: u64 },
    /// Server -> Client: reports whether remote GUI window `window_id` is currently detached.
    WindowDetached { window_id: WindowId, detached: bool },
}

/// Availability and running state of the host's `org.freedesktop.secrets` service,
/// reported in [`ControlMessage::SecretsStatus`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SecretsServiceState {
    /// Oriel cannot host a secrets service (no host user bus, or no supported secrets
    /// daemon such as `ksecretd` / `kwalletd6` is installed).
    Unavailable { reason: String },
    /// No secrets service is running on the host user bus, and the user may start one
    /// hosted by Oriel (with unlock prompts shown inside this session).
    Stopped,
    /// Oriel is starting its hosted secrets service.
    Starting,
    /// Another session (such as a local desktop login) owns `org.freedesktop.secrets` on
    /// the user bus; remote apps forward to it.
    RunningExternal,
    /// Oriel is hosting the secrets service on the user bus; prompts appear inside this
    /// session and the user may stop it on demand.
    RunningHosted,
}

/// Plain text of a notification body in the spec's markup subset (tags dropped, entities
/// decoded).
pub fn strip_notification_markup(body: &str) -> String {
    let mut text = String::with_capacity(body.len());
    let mut in_tag = false;
    for c in body.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => text.push(c),
            _ => {}
        }
    }
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

/// `text` escaped for a notification body in the spec's markup subset.
pub fn escape_notification_markup(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Most actions a [`RemoteNotification`] carries.
pub const MAX_NOTIFICATION_ACTIONS: usize = 16;
/// Largest side of a [`NotificationIcon::Rgba`] image.
pub const MAX_NOTIFICATION_ICON_DIM: u32 = 256;
/// Largest [`NotificationIcon::Encoded`] file.
pub const MAX_NOTIFICATION_ICON_BYTES: usize = 256 * 1024;

/// A remote app's desktop notification, as sent in [`ControlMessage::Notification`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteNotification {
    /// The server's notification id, which the remote app knows the notification by.
    pub id: u32,
    pub app_name: String,
    pub summary: String,
    /// Body text, which may use the spec's small markup subset (`<b>`, `<i>`, `<u>`,
    /// `<a href>`, entities).
    pub body: String,
    /// `(action key, label)` pairs, at most [`MAX_NOTIFICATION_ACTIONS`].
    pub actions: Vec<(String, String)>,
    pub icon: Option<NotificationIcon>,
    /// `urgency` hint: 0 low, 1 normal, 2 critical.
    pub urgency: u8,
    pub category: Option<String>,
    pub resident: bool,
    pub transient: bool,
    pub suppress_sound: bool,
    /// Milliseconds before the notification expires: -1 for the notification server's
    /// default, 0 for never.
    pub expire_timeout: i32,
}

/// The image shown with a [`RemoteNotification`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum NotificationIcon {
    /// Straight-alpha RGBA pixels, `width * height * 4` bytes, each side at most
    /// [`MAX_NOTIFICATION_ICON_DIM`].
    Rgba {
        width: u32,
        height: u32,
        data: Vec<u8>,
    },
    /// An image file (`image/png`, `image/jpeg` or `image/svg+xml`), at most
    /// [`MAX_NOTIFICATION_ICON_BYTES`].
    Encoded { mime: String, data: Vec<u8> },
}

impl NotificationIcon {
    /// Whether the icon is well formed and within the size limits.
    pub fn is_valid(&self) -> bool {
        match self {
            Self::Rgba {
                width,
                height,
                data,
            } => {
                (1..=MAX_NOTIFICATION_ICON_DIM).contains(width)
                    && (1..=MAX_NOTIFICATION_ICON_DIM).contains(height)
                    && data.len() == *width as usize * *height as usize * 4
            }
            Self::Encoded { mime, data } => {
                matches!(mime.as_str(), "image/png" | "image/jpeg" | "image/svg+xml")
                    && !data.is_empty()
                    && data.len() <= MAX_NOTIFICATION_ICON_BYTES
            }
        }
    }
}

/// Whether `rgb` is a valid XDG `accent-color`: three finite components in `[0, 1]`.
pub fn is_valid_accent_color(rgb: &[f64; 3]) -> bool {
    rgb.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c))
}

/// A rectangle inside a frame, in logical pixels relative to the frame's top-left corner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl FrameRect {
    /// A zero-size rectangle: for [`VideoFrameHeader::input_bounds`], a surface that takes
    /// no pointer input (a click-through surface).
    pub const NONE: Self = Self {
        x: 0,
        y: 0,
        width: 0,
        height: 0,
    };

    /// Whether the rectangle has no area.
    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// A rectangle covering a whole `width` x `height` frame.
    pub fn full(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }
}

/// Header preceding each encoded video access unit on a per-window video stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoFrameHeader {
    pub pts_ns: u64,
    pub width: u32,
    pub height: u32,
    pub logical_width: u32,
    pub logical_height: u32,
    /// The window's visible rectangle (`xdg_surface.set_window_geometry`). Apps that
    /// draw their own titlebar paint their drop shadow around it, outside this rectangle.
    pub geometry: FrameRect,
    /// Bounding box of the app's input region: the window plus whatever resize margin
    /// the app keeps in its shadow. Pointer input outside it belongs to windows below;
    /// empty ([`FrameRect::NONE`]) when the surface takes no input at all.
    pub input_bounds: FrameRect,
    pub is_keyframe: bool,
    pub payload_len: u32,
}

/// Header preceding each Opus audio packet on an audio stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioPacketHeader {
    pub pts_ns: u64,
    pub payload_len: u32,
}

/// The protocol a peer announced at the start of the control stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerProtocol {
    /// The peer sent the preamble with this protocol version.
    Version(u32),
    /// The peer did not send the preamble: it predates protocol version 9, which
    /// introduced it, and starts directly with a length-prefixed message.
    Legacy,
}

/// Write the fixed-size preamble that opens the control stream: [`PROTOCOL_MAGIC`]
/// followed by [`PROTOCOL_VERSION`] as a big-endian `u32`. Its layout never depends on
/// the message encoding, so peers can always detect a version mismatch.
pub async fn write_protocol_preamble<W: AsyncWrite + Unpin>(writer: &mut W) -> Result<()> {
    writer.write_all(&PROTOCOL_MAGIC).await?;
    writer.write_u32(PROTOCOL_VERSION).await?;
    Ok(())
}

/// Read the control-stream preamble written by [`write_protocol_preamble`].
pub async fn read_protocol_preamble<R: AsyncRead + Unpin>(reader: &mut R) -> Result<PeerProtocol> {
    let mut magic = [0u8; 4];
    reader
        .read_exact(&mut magic)
        .await
        .context("failed to read protocol preamble")?;
    if magic != PROTOCOL_MAGIC {
        return Ok(PeerProtocol::Legacy);
    }
    let version = reader
        .read_u32()
        .await
        .context("failed to read protocol version")?;
    Ok(PeerProtocol::Version(version))
}

/// Serialize and write a length-prefixed `ControlMessage` to an async writer.
pub async fn write_control_message<W: AsyncWrite + Unpin>(
    writer: &mut W,
    msg: &ControlMessage,
) -> Result<()> {
    let encoded = postcard::to_allocvec(msg).context("failed to serialize ControlMessage")?;
    if encoded.len() > MAX_CONTROL_FRAME_BYTES {
        bail!("control message exceeds max frame size: {}", encoded.len());
    }
    let len = u32::try_from(encoded.len()).context("frame length overflow")?;
    writer.write_u32(len).await?;
    writer.write_all(&encoded).await?;
    Ok(())
}

/// Read and deserialize a length-prefixed `ControlMessage` from an async reader.
pub async fn read_control_message<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<ControlMessage>> {
    read_control_message_max(reader, MAX_CONTROL_FRAME_BYTES).await
}

/// [`read_control_message`] with a frame limit of `max` bytes, for a peer that is not yet
/// trusted with [`MAX_CONTROL_FRAME_BYTES`] (see [`MAX_AUTH_FRAME_BYTES`]).
pub async fn read_control_message_max<R: AsyncRead + Unpin>(
    reader: &mut R,
    max: usize,
) -> Result<Option<ControlMessage>> {
    let len = match reader.read_u32().await {
        Ok(len) => len as usize,
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    if len > max {
        bail!("incoming control message exceeds max frame size: {len} (max {max})");
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).await?;
    let msg = postcard::from_bytes(&buf).context("failed to deserialize ControlMessage")?;
    Ok(Some(msg))
}

/// Write a `StreamHeader` at the start of a unidirectional QUIC stream.
pub async fn write_stream_header<W: AsyncWrite + Unpin>(
    writer: &mut W,
    header: &StreamHeader,
) -> Result<()> {
    let encoded = postcard::to_allocvec(header).context("failed to serialize StreamHeader")?;
    let len = u32::try_from(encoded.len()).context("stream header length overflow")?;
    writer.write_u32(len).await?;
    writer.write_all(&encoded).await?;
    Ok(())
}

/// Read a `StreamHeader` from the start of a unidirectional QUIC stream.
pub async fn read_stream_header<R: AsyncRead + Unpin>(reader: &mut R) -> Result<StreamHeader> {
    let len = reader.read_u32().await? as usize;
    if len > 4096 {
        bail!("stream header too large: {len}");
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).await?;
    postcard::from_bytes(&buf).context("failed to deserialize StreamHeader")
}

/// Write a `BidiStreamHeader` at the start of a secondary bidirectional QUIC stream.
pub async fn write_bidi_stream_header<W: AsyncWrite + Unpin>(
    writer: &mut W,
    header: &BidiStreamHeader,
) -> Result<()> {
    let encoded = postcard::to_allocvec(header).context("failed to serialize BidiStreamHeader")?;
    let len = u32::try_from(encoded.len()).context("bidi stream header length overflow")?;
    writer.write_u32(len).await?;
    writer.write_all(&encoded).await?;
    Ok(())
}

/// Read a `BidiStreamHeader` from the start of a secondary bidirectional QUIC stream.
pub async fn read_bidi_stream_header<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<BidiStreamHeader> {
    let len = reader.read_u32().await? as usize;
    if len > 16 * 1024 {
        bail!("bidi stream header too large: {len}");
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).await?;
    postcard::from_bytes(&buf).context("failed to deserialize BidiStreamHeader")
}

/// Write a length-prefixed `PtyMessage` to a PTY QUIC stream.
pub async fn write_pty_message<W: AsyncWrite + Unpin>(
    writer: &mut W,
    msg: &PtyMessage,
) -> Result<()> {
    let encoded = postcard::to_allocvec(msg).context("failed to serialize PtyMessage")?;
    if encoded.len() > MAX_CONTROL_FRAME_BYTES {
        bail!("pty message exceeds max frame size: {}", encoded.len());
    }
    let len = u32::try_from(encoded.len()).context("pty frame length overflow")?;
    writer.write_u32(len).await?;
    writer.write_all(&encoded).await?;
    Ok(())
}

/// Read a length-prefixed `PtyMessage` from a PTY QUIC stream.
pub async fn read_pty_message<R: AsyncRead + Unpin>(reader: &mut R) -> Result<Option<PtyMessage>> {
    let len = match reader.read_u32().await {
        Ok(len) => len as usize,
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    if len > MAX_CONTROL_FRAME_BYTES {
        bail!("incoming pty message exceeds max frame size: {len}");
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).await?;
    let msg = postcard::from_bytes(&buf).context("failed to deserialize PtyMessage")?;
    Ok(Some(msg))
}

/// Write a `VideoFrameHeader` followed by its encoded payload bytes.
pub async fn write_video_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    header: &VideoFrameHeader,
    payload: &[u8],
) -> Result<()> {
    let encoded_hdr =
        postcard::to_allocvec(header).context("failed to serialize VideoFrameHeader")?;
    let hdr_len = u32::try_from(encoded_hdr.len()).context("video header length overflow")?;
    writer.write_u32(hdr_len).await?;
    writer.write_all(&encoded_hdr).await?;
    writer.write_all(payload).await?;
    Ok(())
}

/// Write a `VideoFrameHeader` and payload, optionally spreading large payloads into fixed-size
/// chunks with a short pause between chunks so priority-100/datagram audio can interleave cleanly
/// during congestion. Wire format is identical to [`write_video_frame`].
pub async fn write_video_frame_paced<W: AsyncWrite + Unpin>(
    writer: &mut W,
    header: &VideoFrameHeader,
    payload: &[u8],
    pace: Option<(usize, std::time::Duration)>,
) -> Result<()> {
    let Some((chunk_bytes, gap)) = pace.filter(|&(c, _)| c > 0 && payload.len() > c) else {
        return write_video_frame(writer, header, payload).await;
    };
    let encoded_hdr =
        postcard::to_allocvec(header).context("failed to serialize VideoFrameHeader")?;
    let hdr_len = u32::try_from(encoded_hdr.len()).context("video header length overflow")?;
    writer.write_u32(hdr_len).await?;
    writer.write_all(&encoded_hdr).await?;
    let mut chunks = payload.chunks(chunk_bytes).peekable();
    while let Some(chunk) = chunks.next() {
        writer.write_all(chunk).await?;
        if chunks.peek().is_some() && !gap.is_zero() {
            tokio::time::sleep(gap).await;
        }
    }
    Ok(())
}

/// Read a `VideoFrameHeader` and its encoded payload bytes (`None` on clean EOF).
pub async fn read_video_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<(VideoFrameHeader, Vec<u8>)>> {
    let hdr_len = match reader.read_u32().await {
        Ok(len) => len as usize,
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    if hdr_len > 4096 {
        bail!("video frame header too large: {hdr_len}");
    }
    let mut hdr_buf = vec![0u8; hdr_len];
    reader.read_exact(&mut hdr_buf).await?;
    let header: VideoFrameHeader =
        postcard::from_bytes(&hdr_buf).context("failed to deserialize VideoFrameHeader")?;
    if header.payload_len as usize > MAX_VIDEO_FRAME_BYTES {
        bail!("video payload too large: {}", header.payload_len);
    }
    let mut payload = vec![0u8; header.payload_len as usize];
    reader.read_exact(&mut payload).await?;
    Ok(Some((header, payload)))
}

/// Leading magic byte identifying an unreliable QUIC audio playback datagram (2-packet FEC).
pub const AUDIO_DATAGRAM_MAGIC: u8 = 0xA2;
/// Fixed header length in bytes for [`encode_audio_datagram`] / [`decode_audio_datagram`].
pub const AUDIO_DATAGRAM_HEADER_BYTES: usize = 1 + 4 + 4 + 8 + 2 + 2 + 2;

/// Decoded unreliable QUIC audio playback datagram carrying the current Opus packet and
/// optional redundant copies of the two immediately preceding packets (`prev` = `seq - 1`,
/// `prev2` = `seq - 2`; 2-packet FEC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioDatagram<'a> {
    pub stream_id: u32,
    pub seq: u32,
    pub pts_ns: u64,
    pub cur: &'a [u8],
    pub prev: Option<&'a [u8]>,
    pub prev2: Option<&'a [u8]>,
}

/// Encode an unreliable QUIC audio playback datagram with optional 2-packet redundancy (`prev`
/// = `seq - 1`, `prev2` = `seq - 2`).
/// Returns `None` if `cur` exceeds `max_bytes`; if the MTU is tight, `prev2` is dropped first,
/// then `prev`, so the current frame is still delivered.
pub fn encode_audio_datagram(
    stream_id: u32,
    seq: u32,
    pts_ns: u64,
    cur: &[u8],
    prev: Option<&[u8]>,
    prev2: Option<&[u8]>,
    max_bytes: usize,
) -> Option<Vec<u8>> {
    let cur_len = u16::try_from(cur.len()).ok()?;
    if AUDIO_DATAGRAM_HEADER_BYTES + cur.len() > max_bytes {
        return None;
    }
    let prev = prev.filter(|p| {
        !p.is_empty()
            && u16::try_from(p.len()).is_ok()
            && AUDIO_DATAGRAM_HEADER_BYTES + cur.len() + p.len() <= max_bytes
    });
    let prev_len = prev.map_or(0u16, |p| p.len() as u16);
    let prev2 = prev.and(prev2).filter(|p2| {
        !p2.is_empty()
            && u16::try_from(p2.len()).is_ok()
            && AUDIO_DATAGRAM_HEADER_BYTES + cur.len() + prev_len as usize + p2.len() <= max_bytes
    });
    let prev2_len = prev2.map_or(0u16, |p2| p2.len() as u16);
    let total = AUDIO_DATAGRAM_HEADER_BYTES + cur.len() + prev_len as usize + prev2_len as usize;
    let mut out = Vec::with_capacity(total);
    out.push(AUDIO_DATAGRAM_MAGIC);
    out.extend_from_slice(&stream_id.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&pts_ns.to_le_bytes());
    out.extend_from_slice(&cur_len.to_le_bytes());
    out.extend_from_slice(&prev_len.to_le_bytes());
    out.extend_from_slice(&prev2_len.to_le_bytes());
    out.extend_from_slice(cur);
    if let Some(p) = prev {
        out.extend_from_slice(p);
    }
    if let Some(p2) = prev2 {
        out.extend_from_slice(p2);
    }
    Some(out)
}

/// Decode and bounds-check an unreliable QUIC audio playback datagram.
pub fn decode_audio_datagram(bytes: &[u8]) -> Option<AudioDatagram<'_>> {
    if bytes.len() < AUDIO_DATAGRAM_HEADER_BYTES || bytes[0] != AUDIO_DATAGRAM_MAGIC {
        return None;
    }
    let stream_id = u32::from_le_bytes(bytes[1..5].try_into().ok()?);
    let seq = u32::from_le_bytes(bytes[5..9].try_into().ok()?);
    let pts_ns = u64::from_le_bytes(bytes[9..17].try_into().ok()?);
    let cur_len = u16::from_le_bytes(bytes[17..19].try_into().ok()?) as usize;
    let prev_len = u16::from_le_bytes(bytes[19..21].try_into().ok()?) as usize;
    let prev2_len = u16::from_le_bytes(bytes[21..23].try_into().ok()?) as usize;
    let expected = AUDIO_DATAGRAM_HEADER_BYTES
        .checked_add(cur_len)?
        .checked_add(prev_len)?
        .checked_add(prev2_len)?;
    if bytes.len() != expected || cur_len == 0 || (prev_len == 0 && prev2_len > 0) {
        return None;
    }
    let cur_end = AUDIO_DATAGRAM_HEADER_BYTES + cur_len;
    let cur = &bytes[AUDIO_DATAGRAM_HEADER_BYTES..cur_end];
    let prev_end = cur_end + prev_len;
    let prev = if prev_len > 0 {
        Some(&bytes[cur_end..prev_end])
    } else {
        None
    };
    let prev2 = if prev2_len > 0 {
        Some(&bytes[prev_end..prev_end + prev2_len])
    } else {
        None
    };
    Some(AudioDatagram {
        stream_id,
        seq,
        pts_ns,
        cur,
        prev,
        prev2,
    })
}

/// Write an `AudioPacketHeader` followed by its Opus payload bytes.
pub async fn write_audio_packet<W: AsyncWrite + Unpin>(
    writer: &mut W,
    header: &AudioPacketHeader,
    payload: &[u8],
) -> Result<()> {
    let encoded_hdr =
        postcard::to_allocvec(header).context("failed to serialize AudioPacketHeader")?;
    let hdr_len = u32::try_from(encoded_hdr.len()).context("audio header length overflow")?;
    writer.write_u32(hdr_len).await?;
    writer.write_all(&encoded_hdr).await?;
    writer.write_all(payload).await?;
    Ok(())
}

/// Read an `AudioPacketHeader` and its Opus payload bytes (`None` on clean EOF).
pub async fn read_audio_packet<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<(AudioPacketHeader, Vec<u8>)>> {
    let hdr_len = match reader.read_u32().await {
        Ok(len) => len as usize,
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    if hdr_len > 4096 {
        bail!("audio packet header too large: {hdr_len}");
    }
    let mut hdr_buf = vec![0u8; hdr_len];
    reader.read_exact(&mut hdr_buf).await?;
    let header: AudioPacketHeader =
        postcard::from_bytes(&hdr_buf).context("failed to deserialize AudioPacketHeader")?;
    if header.payload_len as usize > MAX_CONTROL_FRAME_BYTES {
        bail!("audio payload too large: {}", header.payload_len);
    }
    let mut payload = vec![0u8; header.payload_len as usize];
    reader.read_exact(&mut payload).await?;
    Ok(Some((header, payload)))
}

/// Target UDP socket receive buffer size for QUIC endpoints (best-effort; kernel may clamp
/// to `rmem_max`/`wmem_max`). Linux's default ~212 KiB overflows on a single high-quality video
/// frame burst even when `net_rtt_ms == 0`.
pub const QUIC_UDP_BUF_BYTES: usize = 4 * 1024 * 1024;

/// Target UDP socket send buffer size for QUIC endpoints. Kept smaller than `SO_RCVBUF` so
/// video bursts cannot queue megabytes inside the kernel socket buffer *after* Quinn's
/// strict-priority scheduler and starve priority-100 Opus audio packets on congested Wi-Fi.
pub const QUIC_UDP_SNDBUF_BYTES: usize = 1024 * 1024;

/// Bind a UDP socket suitable for a QUIC endpoint and raise `SO_RCVBUF`/`SO_SNDBUF` best-effort
/// so bursty video frames do not overflow the kernel receive buffer or bloat the send queue.
pub fn bind_quic_udp_socket(addr: std::net::SocketAddr) -> std::io::Result<std::net::UdpSocket> {
    let socket = std::net::UdpSocket::bind(addr)?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let fd = socket.as_raw_fd();
        let rcv_bytes = QUIC_UDP_BUF_BYTES as libc::c_int;
        let snd_bytes = QUIC_UDP_SNDBUF_BYTES as libc::c_int;
        unsafe {
            libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_RCVBUF,
                (&rcv_bytes as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
            libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_SNDBUF,
                (&snd_bytes as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
        }
    }
    Ok(socket)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_selection_fd_reports_completeness() {
        use std::io::Write;
        use std::time::Duration;

        let (r, mut w) = std::io::pipe().unwrap();
        w.write_all(b"file:///a\n").unwrap();
        drop(w);
        assert_eq!(
            read_selection_fd(r.into(), Duration::from_secs(1)),
            (b"file:///a\n".to_vec(), true)
        );

        // The writer stalls: what arrived is returned, marked incomplete.
        let (r, mut w) = std::io::pipe().unwrap();
        w.write_all(b"file:///Docu").unwrap();
        let (buf, complete) = read_selection_fd(r.into(), Duration::from_millis(50));
        assert_eq!(buf, b"file:///Docu");
        assert!(!complete);
        drop(w);
    }

    #[test]
    fn port_ranges_parse_and_display() {
        let single: PortRange = "7443".parse().unwrap();
        assert_eq!((single.start(), single.end()), (7443, 7443));
        assert_eq!(single.to_string(), "7443");

        let range: PortRange = " 7443 - 7462 ".parse().unwrap();
        assert_eq!((range.start(), range.end()), (7443, 7462));
        assert_eq!(range.to_string(), "7443-7462");
        assert!(range.contains(7450) && !range.contains(7463) && !range.contains(7442));
        assert_eq!(range.ports().count(), 20);

        for bad in [
            "",
            "0",
            "0-10",
            "7462-7443",
            "65536",
            "a",
            "1-",
            "-5",
            "1-2-3",
        ] {
            assert!(
                bad.parse::<PortRange>().is_err(),
                "{bad:?} should not parse"
            );
        }
    }

    #[tokio::test]
    async fn protocol_preamble_roundtrip() {
        let (mut tx, mut rx) = tokio::io::duplex(64);
        write_protocol_preamble(&mut tx).await.unwrap();
        assert_eq!(
            read_protocol_preamble(&mut rx).await.unwrap(),
            PeerProtocol::Version(PROTOCOL_VERSION)
        );
    }

    #[tokio::test]
    async fn legacy_peer_is_detected_without_preamble() {
        // Pre-v9 peers open the control stream with a big-endian u32 frame length.
        let (mut tx, mut rx) = tokio::io::duplex(64);
        tx.write_u32(57).await.unwrap();
        tx.write_all(&[0u8; 8]).await.unwrap();
        assert_eq!(
            read_protocol_preamble(&mut rx).await.unwrap(),
            PeerProtocol::Legacy
        );
    }

    #[tokio::test]
    async fn control_message_roundtrip() {
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        let original = ControlMessage::WindowCreated {
            window_id: 42,
            title: "Alacritty".into(),
            app_id: "Alacritty".into(),
            width: 1280,
            height: 720,
        };

        write_control_message(&mut tx, &original).await.unwrap();
        drop(tx);

        let decoded = read_control_message(&mut rx).await.unwrap().unwrap();
        assert_eq!(original, decoded);
        assert!(read_control_message(&mut rx).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn video_stream_roundtrip() {
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        let stream_hdr = StreamHeader::Video {
            window_id: 7,
            codec: VideoCodec::H264,
        };
        write_stream_header(&mut tx, &stream_hdr).await.unwrap();

        let frame_hdr = VideoFrameHeader {
            pts_ns: 16_666_666,
            width: 1200,
            height: 900,
            logical_width: 800,
            logical_height: 600,
            geometry: FrameRect {
                x: 24,
                y: 18,
                width: 752,
                height: 558,
            },
            input_bounds: FrameRect {
                x: 12,
                y: 6,
                width: 776,
                height: 582,
            },
            is_keyframe: true,
            payload_len: 4,
        };
        write_video_frame(&mut tx, &frame_hdr, &[1, 2, 3, 4])
            .await
            .unwrap();
        drop(tx);

        assert_eq!(read_stream_header(&mut rx).await.unwrap(), stream_hdr);
        let (dec_hdr, dec_payload) = read_video_frame(&mut rx).await.unwrap().unwrap();
        assert_eq!(dec_hdr, frame_hdr);
        assert_eq!(dec_payload, vec![1, 2, 3, 4]);
        assert!(read_video_frame(&mut rx).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn audio_stream_roundtrip() {
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        let stream_hdr = StreamHeader::AudioPlayback;
        write_stream_header(&mut tx, &stream_hdr).await.unwrap();

        let pkt_hdr = AudioPacketHeader {
            pts_ns: 20_000_000,
            payload_len: 3,
        };
        write_audio_packet(&mut tx, &pkt_hdr, &[9, 8, 7])
            .await
            .unwrap();
        drop(tx);

        assert_eq!(read_stream_header(&mut rx).await.unwrap(), stream_hdr);
        let (dec_hdr, dec_payload) = read_audio_packet(&mut rx).await.unwrap().unwrap();
        assert_eq!(dec_hdr, pkt_hdr);
        assert_eq!(dec_payload, vec![9, 8, 7]);
        assert!(read_audio_packet(&mut rx).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn primary_selection_and_cursor_bitmap_roundtrip() {
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        let primary = ControlMessage::PrimarySelectionText {
            text: "middle-click paste".into(),
        };
        let cursor = ControlMessage::CursorBitmap {
            window_id: 9,
            width: 4,
            height: 4,
            logical_width: 2,
            logical_height: 2,
            hotspot_x: 1,
            hotspot_y: 1,
            bgra: [0u8, 0, 0, 255].repeat(16),
        };
        let scheme = ControlMessage::ColorScheme { scheme: 1 };
        let kbd_enter = ControlMessage::KeyboardEnter {
            window_id: 9,
            pressed_keys: vec![29, 42],
        };
        let kbd_leave = ControlMessage::KeyboardLeave { window_id: 9 };
        let key_repeat = ControlMessage::KeyRepeat {
            window_id: 9,
            keycode: 30,
        };
        let frame_ack = ControlMessage::FrameAck {
            window_id: 9,
            pts_ns: 123_456_789,
        };
        let display_scale = ControlMessage::DisplayScale { scale_factor: 1.5 };
        let button_layout = ControlMessage::ButtonLayout {
            layout: Some("appmenu:minimize,maximize,close".to_string()),
        };
        let no_button_layout = ControlMessage::ButtonLayout { layout: None };
        let accent = ControlMessage::AccentColor {
            rgb: Some([0.21, 0.52, 0.89]),
        };
        let no_accent = ControlMessage::AccentColor { rgb: None };
        let contrast = ControlMessage::Contrast { contrast: 1 };
        let downscale = ControlMessage::ServerDownscale { enabled: false };
        let stream_limits = ControlMessage::StreamLimits(StreamLimits {
            max_video_quality: 92,
            streaming_bps: 12_500_000,
            transfer_bps: 6_250_000,
        });
        let resource_usage = ControlMessage::ResourceUsage(resources::ResourceUsage {
            cpu_percent: 42.5,
            ram_bytes: 256 * 1024 * 1024,
            gpu_percent: Some(18.0),
            vram_bytes: Some(128 * 1024 * 1024),
        });
        let trace_status = ControlMessage::TraceStatus { active: true };
        let set_tracing_allowed = ControlMessage::SetTracingAllowed { allowed: true };
        let mark_issue = ControlMessage::MarkIssue;

        write_control_message(&mut tx, &primary).await.unwrap();
        write_control_message(&mut tx, &cursor).await.unwrap();
        write_control_message(&mut tx, &scheme).await.unwrap();
        write_control_message(&mut tx, &kbd_enter).await.unwrap();
        write_control_message(&mut tx, &kbd_leave).await.unwrap();
        write_control_message(&mut tx, &key_repeat).await.unwrap();
        write_control_message(&mut tx, &frame_ack).await.unwrap();
        write_control_message(&mut tx, &display_scale)
            .await
            .unwrap();
        write_control_message(&mut tx, &button_layout)
            .await
            .unwrap();
        write_control_message(&mut tx, &no_button_layout)
            .await
            .unwrap();
        for msg in [
            &accent,
            &no_accent,
            &contrast,
            &downscale,
            &stream_limits,
            &resource_usage,
            &trace_status,
            &set_tracing_allowed,
            &mark_issue,
        ] {
            write_control_message(&mut tx, msg).await.unwrap();
        }
        drop(tx);

        assert_eq!(
            read_control_message(&mut rx).await.unwrap().unwrap(),
            primary
        );
        assert_eq!(
            read_control_message(&mut rx).await.unwrap().unwrap(),
            cursor
        );
        assert_eq!(
            read_control_message(&mut rx).await.unwrap().unwrap(),
            scheme
        );
        assert_eq!(
            read_control_message(&mut rx).await.unwrap().unwrap(),
            kbd_enter
        );
        assert_eq!(
            read_control_message(&mut rx).await.unwrap().unwrap(),
            kbd_leave
        );
        assert_eq!(
            read_control_message(&mut rx).await.unwrap().unwrap(),
            key_repeat
        );
        assert_eq!(
            read_control_message(&mut rx).await.unwrap().unwrap(),
            frame_ack
        );
        assert_eq!(
            read_control_message(&mut rx).await.unwrap().unwrap(),
            display_scale
        );
        assert_eq!(
            read_control_message(&mut rx).await.unwrap().unwrap(),
            button_layout
        );
        assert_eq!(
            read_control_message(&mut rx).await.unwrap().unwrap(),
            no_button_layout
        );
        for msg in [
            accent,
            no_accent,
            contrast,
            downscale,
            stream_limits,
            resource_usage,
            trace_status,
            set_tracing_allowed,
            mark_issue,
        ] {
            assert_eq!(read_control_message(&mut rx).await.unwrap().unwrap(), msg);
        }
        assert!(read_control_message(&mut rx).await.unwrap().is_none());
    }

    #[test]
    fn is_valid_accent_color_requires_unit_range() {
        assert!(is_valid_accent_color(&[0.0, 0.5, 1.0]));
        assert!(!is_valid_accent_color(&[-1.0, -1.0, -1.0]));
        assert!(!is_valid_accent_color(&[0.2, 1.5, 0.2]));
        assert!(!is_valid_accent_color(&[f64::NAN, 0.2, 0.2]));
    }

    #[test]
    fn is_valid_button_layout_rejects_unsafe_values() {
        assert!(is_valid_button_layout("appmenu:minimize,maximize,close"));
        assert!(is_valid_button_layout("close,minimize:"));
        assert!(is_valid_button_layout(":"));
        assert!(is_valid_button_layout("close,minimize,maximize"));
        assert!(!is_valid_button_layout(""));
        assert!(!is_valid_button_layout("x:close'\n[evil]"));
        assert!(!is_valid_button_layout(&format!(
            "{}:close",
            "a".repeat(300)
        )));
    }

    #[tokio::test]
    async fn app_list_roundtrip_preserves_search_metadata() {
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        let msg = ControlMessage::AppList {
            apps: vec![
                RemoteAppEntry {
                    id: "firefox.desktop".into(),
                    name: "Firefox".into(),
                    generic_name: Some("Web Browser".into()),
                    keywords: vec!["internet".into(), "www".into()],
                    exec: "firefox".into(),
                    categories: vec!["Network".into()],
                    terminal: false,
                    icon_mime: None,
                    icon_data: Vec::new(),
                    icon_symbolic: false,
                },
                RemoteAppEntry {
                    id: "xterm.desktop".into(),
                    name: "XTerm".into(),
                    generic_name: None,
                    keywords: Vec::new(),
                    exec: "xterm".into(),
                    categories: Vec::new(),
                    terminal: true,
                    icon_mime: None,
                    icon_data: Vec::new(),
                    icon_symbolic: false,
                },
            ],
        };
        write_control_message(&mut tx, &msg).await.unwrap();
        drop(tx);
        assert_eq!(read_control_message(&mut rx).await.unwrap().unwrap(), msg);
    }

    #[tokio::test]
    async fn secrets_service_messages_roundtrip() {
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        let msgs = [
            ControlMessage::SecretsStatus {
                state: SecretsServiceState::Unavailable {
                    reason: "no host user bus".into(),
                },
                error: None,
            },
            ControlMessage::SecretsStatus {
                state: SecretsServiceState::Stopped,
                error: Some("ksecretd exited".into()),
            },
            ControlMessage::SecretsStatus {
                state: SecretsServiceState::Starting,
                error: None,
            },
            ControlMessage::SecretsStatus {
                state: SecretsServiceState::RunningExternal,
                error: None,
            },
            ControlMessage::SecretsStatus {
                state: SecretsServiceState::RunningHosted,
                error: None,
            },
            ControlMessage::StartSecretsService,
            ControlMessage::StopSecretsService,
        ];
        for msg in &msgs {
            write_control_message(&mut tx, msg).await.unwrap();
        }
        drop(tx);
        for expected in msgs {
            assert_eq!(
                read_control_message(&mut rx).await.unwrap().unwrap(),
                expected
            );
        }
        assert!(read_control_message(&mut rx).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn tablet_messages_roundtrip() {
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        let msgs = [
            ControlMessage::TabletAdded {
                tablet_id: 1,
                name: "Wacom Intuos Pro".into(),
                usb_id: Some((0x056a, 0x0357)),
                path: Some("/dev/input/event12".into()),
            },
            ControlMessage::TabletRemoved { tablet_id: 1 },
            ControlMessage::TabletToolAdded {
                tool_id: 2,
                tool_type: TabletToolType::Pen,
                hardware_serial: 0x1234_5678_9abc_def0,
                hardware_id_wacom: 0x802,
                capabilities: TABLET_CAP_TILT | TABLET_CAP_PRESSURE | TABLET_CAP_DISTANCE,
            },
            ControlMessage::TabletToolRemoved { tool_id: 2 },
            ControlMessage::TabletToolFrame(TabletToolFrame {
                tool_id: 2,
                proximity_in: Some((1, 7)),
                proximity_out: false,
                window_id: Some(7),
                motion: Some((123.5, 456.25)),
                tip_events: vec![true, false],
                buttons: vec![(0x14b, true), (0x14b, false)],
                pressure: Some(32768),
                distance: Some(1234),
                tilt: Some((-12.5, 24.0)),
                rotation: Some(90.0),
                slider: Some(-4096),
                wheel: Some((15.0, 1)),
                time_ms: 4242,
            }),
            ControlMessage::TabletToolCursorUpdate {
                tool_id: 2,
                visible: true,
                shape_name: "crosshair".into(),
            },
            ControlMessage::TabletToolCursorBitmap {
                tool_id: 2,
                width: 2,
                height: 2,
                logical_width: 2,
                logical_height: 2,
                hotspot_x: 1,
                hotspot_y: 1,
                bgra: vec![0; 16],
            },
        ];
        for msg in &msgs {
            write_control_message(&mut tx, msg).await.unwrap();
        }
        drop(tx);
        for expected in msgs {
            assert_eq!(
                read_control_message(&mut rx).await.unwrap().unwrap(),
                expected
            );
        }
        assert!(read_control_message(&mut rx).await.unwrap().is_none());
    }

    #[test]
    fn tablet_helpers_roundtrip_exactly() {
        assert_eq!(map_stylus_button_to_pointer(0x14b), Some(0x111));
        assert_eq!(map_stylus_button_to_pointer(0x14c), Some(0x112));
        assert_eq!(map_stylus_button_to_pointer(0x149), Some(0x113));
        assert_eq!(map_stylus_button_to_pointer(0x110), Some(0x110));
        assert_eq!(map_stylus_button_to_pointer(0x117), Some(0x117));
        assert_eq!(map_stylus_button_to_pointer(0x140), None);

        for v in 0u32..=65535 {
            assert_eq!((tablet_u16_to_unit_f64(v) * 65535.0) as u32, v);
        }
        assert_eq!((tablet_u16_to_unit_f64(70000) * 65535.0) as u32, 65535);

        for v in -65535i32..=65535 {
            assert_eq!((tablet_i16_to_signed_unit_f64(v) * 65535.0) as i32, v);
        }
        assert_eq!(
            (tablet_i16_to_signed_unit_f64(70000) * 65535.0) as i32,
            65535
        );
        assert_eq!(
            (tablet_i16_to_signed_unit_f64(-70000) * 65535.0) as i32,
            -65535
        );

        assert_eq!(sanitize_tablet_string("Wa\0com\0 Pro".into()), "Wacom Pro");
        let long_utf8 = "é".repeat(MAX_TABLET_STR_LEN);
        let sanitized = sanitize_tablet_string(long_utf8);
        assert!(sanitized.len() <= MAX_TABLET_STR_LEN);
        assert_eq!(sanitized.len() % 2, 0);
        assert!(std::str::from_utf8(sanitized.as_bytes()).is_ok());

        // Unified tip + BTN_LEFT state machine.
        let mut tip = false;
        let mut buttons = std::collections::HashSet::new();
        assert_eq!(
            apply_tablet_emulated_tip(&mut tip, &buttons, true),
            Some(true)
        );
        assert_eq!(apply_tablet_emulated_tip(&mut tip, &buttons, true), None);
        assert!(!apply_tablet_emulated_button(
            tip,
            &mut buttons,
            TABLET_BTN_LEFT,
            true
        ));
        assert_eq!(apply_tablet_emulated_tip(&mut tip, &buttons, false), None);
        assert!(apply_tablet_emulated_button(
            tip,
            &mut buttons,
            TABLET_BTN_LEFT,
            false
        ));
        assert!(!apply_tablet_emulated_button(
            tip,
            &mut buttons,
            TABLET_BTN_LEFT,
            false
        ));
        assert!(apply_tablet_emulated_button(tip, &mut buttons, 0x111, true));
        assert!(!apply_tablet_emulated_button(
            tip,
            &mut buttons,
            0x111,
            true
        ));
        assert!(apply_tablet_emulated_button(
            tip,
            &mut buttons,
            0x111,
            false
        ));
    }

    #[test]
    fn audio_datagram_roundtrip_redundancy_and_validation() {
        let cur = b"cur-opus-frame";
        let prev = b"prev-opus";
        let prev2 = b"prev2-op";
        let pkt =
            encode_audio_datagram(7, 42, 123_456, cur, Some(prev), Some(prev2), 1200).unwrap();
        let dec = decode_audio_datagram(&pkt).unwrap();
        assert_eq!(dec.stream_id, 7);
        assert_eq!(dec.seq, 42);
        assert_eq!(dec.pts_ns, 123_456);
        assert_eq!(dec.cur, cur);
        assert_eq!(dec.prev, Some(prev.as_slice()));
        assert_eq!(dec.prev2, Some(prev2.as_slice()));

        // Tight MTU drops `prev2` first, keeping `prev`.
        let drop_prev2 = encode_audio_datagram(
            7,
            43,
            123_457,
            cur,
            Some(prev),
            Some(prev2),
            AUDIO_DATAGRAM_HEADER_BYTES + cur.len() + prev.len(),
        )
        .unwrap();
        let dec_p2 = decode_audio_datagram(&drop_prev2).unwrap();
        assert_eq!(dec_p2.cur, cur);
        assert_eq!(dec_p2.prev, Some(prev.as_slice()));
        assert_eq!(dec_p2.prev2, None);

        // Even tighter MTU drops both `prev2` and `prev`, keeping `cur`.
        let tight = encode_audio_datagram(
            7,
            43,
            123_457,
            cur,
            Some(prev),
            Some(prev2),
            AUDIO_DATAGRAM_HEADER_BYTES + cur.len(),
        )
        .unwrap();
        let dec_tight = decode_audio_datagram(&tight).unwrap();
        assert_eq!(dec_tight.cur, cur);
        assert_eq!(dec_tight.prev, None);
        assert_eq!(dec_tight.prev2, None);

        // Smaller than header + cur returns None.
        assert!(
            encode_audio_datagram(7, 43, 0, cur, None, None, AUDIO_DATAGRAM_HEADER_BYTES).is_none()
        );

        // Reject bad magic, truncated, trailing garbage, empty cur, and prev2 without prev.
        let mut bad_magic = pkt.clone();
        bad_magic[0] = 0;
        assert!(decode_audio_datagram(&bad_magic).is_none());
        assert!(decode_audio_datagram(&pkt[..pkt.len() - 1]).is_none());
        let mut trailing = pkt.clone();
        trailing.push(0);
        assert!(decode_audio_datagram(&trailing).is_none());
        let empty_cur = encode_audio_datagram(1, 0, 0, b"", None, None, 1200).unwrap();
        assert!(decode_audio_datagram(&empty_cur).is_none());
    }
}
