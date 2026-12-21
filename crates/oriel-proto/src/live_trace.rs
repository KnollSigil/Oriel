//! On-demand live tracing stream attached over a mode-`0600` Unix socket.
//!
//! Both `oriel-server` and `oriel-client` install [`LiveTraceLayer`] alongside their normal
//! `fmt()` layer (which keeps its per-layer `EnvFilter` for stdout/log files). When no client is
//! attached, `register_callsite` returns `Interest::never()` so hot paths pay zero formatting or
//! locking cost. When an operator runs `oriel-server trace` or `oriel-client trace`, the layer
//! registers the requested [`Targets`] filter, calls `tracing::callsite::rebuild_interest_cache()`,
//! and streams matching events straight to the attached terminal without restarting the process.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tracing::field::{Field, Visit};
use tracing::subscriber::Interest;
use tracing::{Event, Metadata, Subscriber};
use tracing_subscriber::filter::Targets;
use tracing_subscriber::layer::Context as LayerContext;
use tracing_subscriber::Layer;

static PROCESS_ACTIVE_CLIENTS: AtomicUsize = AtomicUsize::new(0);
static PROCESS_ACTIVE_TX: OnceLock<tokio::sync::watch::Sender<bool>> = OnceLock::new();
static PROCESS_TRACE_ALLOWED: AtomicBool = AtomicBool::new(false);
static PROCESS_MARK_SEQ: AtomicU64 = AtomicU64::new(0);

/// Returns `true` when attaching live trace readers to this process is currently permitted.
pub fn is_allowed() -> bool {
    PROCESS_TRACE_ALLOWED.load(Ordering::Acquire)
}

/// Enable or disable live tracing for this process. Disabling detaches active readers within
/// one poll interval (`<= 200ms`) and returns callsite interest to `Interest::never()`.
pub fn set_allowed(allowed: bool) {
    PROCESS_TRACE_ALLOWED.store(allowed, Ordering::Release);
}

/// Record a user-triggered issue marker across all active live trace streams on this process.
/// Returns the new monotonic marker sequence number.
pub fn mark_issue() -> u64 {
    PROCESS_MARK_SEQ.fetch_add(1, Ordering::AcqRel) + 1
}

fn process_active_sender() -> &'static tokio::sync::watch::Sender<bool> {
    PROCESS_ACTIVE_TX.get_or_init(|| {
        let (tx, _rx) =
            tokio::sync::watch::channel(PROCESS_ACTIVE_CLIENTS.load(Ordering::Acquire) > 0);
        tx
    })
}

fn update_process_active(prev_len: usize, new_len: usize) {
    if new_len > prev_len {
        PROCESS_ACTIVE_CLIENTS.fetch_add(new_len - prev_len, Ordering::AcqRel);
    } else if prev_len > new_len {
        PROCESS_ACTIVE_CLIENTS.fetch_sub(prev_len - new_len, Ordering::AcqRel);
    }
    let active = PROCESS_ACTIVE_CLIENTS.load(Ordering::Acquire) > 0;
    if let Some(tx) = PROCESS_ACTIVE_TX.get() {
        tx.send_if_modified(|cur| {
            if *cur == active {
                false
            } else {
                *cur = active;
                true
            }
        });
    }
}

/// Returns `true` when at least one live trace reader is currently attached to this process.
pub fn is_active() -> bool {
    PROCESS_ACTIVE_CLIENTS.load(Ordering::Acquire) > 0
}

/// Subscribe to instant notifications when live trace readers attach or detach on this process.
pub fn subscribe_active() -> tokio::sync::watch::Receiver<bool> {
    process_active_sender().subscribe()
}

/// Socket filename in the host `XDG_RUNTIME_DIR` for `oriel-server trace`.
pub const SERVER_TRACE_SOCKET_NAME: &str = "oriel-server-trace.sock";
/// Socket filename in the host `XDG_RUNTIME_DIR` for `oriel-client trace`.
pub const CLIENT_TRACE_SOCKET_NAME: &str = "oriel-client-trace.sock";
/// Default filter for `oriel-server trace` when `--filter` is omitted.
pub const DEFAULT_SERVER_FILTER: &str = "oriel_server=debug";
/// Default filter for `oriel-client trace` when `--filter` is omitted.
pub const DEFAULT_CLIENT_FILTER: &str = "oriel_client=debug";

/// Bounded per-client queue so a slow reader can never stall compositor, audio, or QUIC threads.
const CLIENT_QUEUE_CAPACITY: usize = 4096;
/// Timeout waiting for the client's JSON request line.
const REQUEST_READ_TIMEOUT: Duration = Duration::from_secs(5);
/// Timeout waiting on the listener to wake up after `Drop` (self-connect wakes it immediately).
const MAX_LINE_POLL: Duration = Duration::from_millis(200);
/// Maximum trailing lines held in memory while waiting for a user-triggered mark (`--until-mark`).
const MARK_RING_LINES: usize = 4096;
/// Post-mark capture window streamed after the user clicks "Mark Issue" in `--until-mark` mode.
const MARK_POST_TAIL: Duration = Duration::from_secs(2);

/// One-line JSON request sent by `oriel-server trace` / `oriel-client trace`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TraceRequest {
    /// `tracing_subscriber::filter::Targets` directive (e.g. `"oriel_server::quic=debug"`).
    #[serde(default)]
    pub filter: Option<String>,
    /// Optional capture duration in seconds; streams until disconnect/Ctrl-C if omitted.
    #[serde(default)]
    pub duration_secs: Option<u64>,
    /// Buffer the trailing lines in memory until the user triggers [`mark_issue`], flush them
    /// along with a short post-mark tail, and then exit.
    #[serde(default)]
    pub until_mark: bool,
}

/// Resolve the default trace socket path in `XDG_RUNTIME_DIR`, falling back to `/run/user/<uid>`
/// so non-login SSH shells (e.g. `ssh steamos@frame 'oriel-client trace'`) find the live socket.
pub fn default_trace_socket_path(socket_name: &str) -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(dir).join(socket_name));
    }
    let uid = unsafe { libc::geteuid() };
    let fallback = PathBuf::from(format!("/run/user/{uid}"));
    if fallback.is_dir() {
        return Ok(fallback.join(socket_name));
    }
    anyhow::bail!(
        "XDG_RUNTIME_DIR is not set and {} does not exist",
        fallback.display()
    )
}

struct TraceClient {
    id: u64,
    targets: Targets,
    tx: mpsc::SyncSender<String>,
    dropped: Arc<AtomicUsize>,
}

struct LiveTraceState {
    next_id: AtomicU64,
    active_clients: AtomicUsize,
    clients: Mutex<Vec<TraceClient>>,
}

impl LiveTraceState {
    fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            active_clients: AtomicUsize::new(0),
            clients: Mutex::new(Vec::new()),
        }
    }

    fn any_matches(&self, metadata: &Metadata<'_>) -> bool {
        if self.active_clients.load(Ordering::Relaxed) == 0 {
            return false;
        }
        let Ok(clients) = self.clients.lock() else {
            return false;
        };
        clients
            .iter()
            .any(|c| c.targets.would_enable(metadata.target(), metadata.level()))
    }

    fn register(&self, targets: Targets) -> (u64, mpsc::Receiver<String>, Arc<AtomicUsize>) {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::sync_channel(CLIENT_QUEUE_CAPACITY);
        let dropped = Arc::new(AtomicUsize::new(0));
        {
            let mut clients = self.clients.lock().unwrap_or_else(|e| e.into_inner());
            let prev_len = clients.len();
            clients.push(TraceClient {
                id,
                targets,
                tx,
                dropped: Arc::clone(&dropped),
            });
            let new_len = clients.len();
            self.active_clients.store(new_len, Ordering::Release);
            update_process_active(prev_len, new_len);
        }
        tracing::callsite::rebuild_interest_cache();
        (id, rx, dropped)
    }

    fn unregister(&self, id: u64) {
        {
            let mut clients = self.clients.lock().unwrap_or_else(|e| e.into_inner());
            let prev_len = clients.len();
            clients.retain(|c| c.id != id);
            let new_len = clients.len();
            self.active_clients.store(new_len, Ordering::Release);
            update_process_active(prev_len, new_len);
        }
        tracing::callsite::rebuild_interest_cache();
    }

    fn emit(&self, metadata: &Metadata<'_>, event: &Event<'_>) {
        if self.active_clients.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut line: Option<String> = None;
        let mut disconnected = Vec::new();
        {
            let Ok(clients) = self.clients.lock() else {
                return;
            };
            for client in clients.iter() {
                if !client
                    .targets
                    .would_enable(metadata.target(), metadata.level())
                {
                    continue;
                }
                let formatted = line.get_or_insert_with(|| format_event(metadata, event));
                match client.tx.try_send(formatted.clone()) {
                    Ok(()) => {}
                    Err(mpsc::TrySendError::Full(_)) => {
                        client.dropped.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(mpsc::TrySendError::Disconnected(_)) => {
                        disconnected.push(client.id);
                    }
                }
            }
        }
        if !disconnected.is_empty() {
            let mut clients = self.clients.lock().unwrap_or_else(|e| e.into_inner());
            let prev_len = clients.len();
            clients.retain(|c| !disconnected.contains(&c.id));
            let new_len = clients.len();
            self.active_clients.store(new_len, Ordering::Release);
            update_process_active(prev_len, new_len);
            drop(clients);
            tracing::callsite::rebuild_interest_cache();
        }
    }
}

/// `tracing_subscriber::Layer` that stays dormant (`Interest::never()`) until a trace client
/// attaches via [`LiveTraceHandle`].
pub struct LiveTraceLayer {
    state: Arc<LiveTraceState>,
}

/// Cheaply cloneable handle passed to [`LiveTraceServer`] to attach live trace subscribers.
#[derive(Clone)]
pub struct LiveTraceHandle {
    state: Arc<LiveTraceState>,
}

/// Create a paired [`LiveTraceLayer`] and [`LiveTraceHandle`].
pub fn layer() -> (LiveTraceLayer, LiveTraceHandle) {
    let state = Arc::new(LiveTraceState::new());
    (
        LiveTraceLayer {
            state: Arc::clone(&state),
        },
        LiveTraceHandle { state },
    )
}

impl<S: Subscriber> Layer<S> for LiveTraceLayer {
    fn register_callsite(&self, metadata: &'static Metadata<'static>) -> Interest {
        if self.state.any_matches(metadata) {
            Interest::always()
        } else {
            Interest::never()
        }
    }

    fn enabled(&self, metadata: &Metadata<'_>, _ctx: LayerContext<'_, S>) -> bool {
        self.state.any_matches(metadata)
    }

    fn on_event(&self, event: &Event<'_>, _ctx: LayerContext<'_, S>) {
        self.state.emit(event.metadata(), event);
    }
}

struct ClientGuard {
    state: Arc<LiveTraceState>,
    id: u64,
}

impl Drop for ClientGuard {
    fn drop(&mut self) {
        self.state.unregister(self.id);
    }
}

impl LiveTraceHandle {
    fn subscribe(
        &self,
        targets: Targets,
    ) -> (ClientGuard, mpsc::Receiver<String>, Arc<AtomicUsize>) {
        let (id, rx, dropped) = self.state.register(targets);
        (
            ClientGuard {
                state: Arc::clone(&self.state),
                id,
            },
            rx,
            dropped,
        )
    }
}

/// Owns the live-trace Unix socket listener thread and removes its socket file on drop.
pub struct LiveTraceServer {
    sock_path: PathBuf,
    owned: bool,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl LiveTraceServer {
    /// Start listening on `sock_path` (mode `0600`). If another live process already owns the
    /// socket, logs a warning and returns a no-op guard so the existing owner stays intact.
    pub fn start(
        sock_path: PathBuf,
        handle: LiveTraceHandle,
        default_filter: &'static str,
    ) -> Result<Self> {
        if sock_path.exists() {
            if UnixStream::connect(&sock_path).is_ok() {
                tracing::debug!(
                    path = %sock_path.display(),
                    "another live process already owns the trace socket; skipping bind"
                );
                return Ok(Self {
                    sock_path,
                    owned: false,
                    stop: Arc::new(AtomicBool::new(true)),
                    thread: None,
                });
            }
            let _ = std::fs::remove_file(&sock_path);
        }

        let listener = UnixListener::bind(&sock_path)
            .with_context(|| format!("failed to bind trace socket {}", sock_path.display()))?;
        std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600))
            .with_context(|| format!("failed to chmod 0600 {}", sock_path.display()))?;

        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("oriel-live-trace".into())
            .spawn(move || accept_loop(listener, handle, default_filter, thread_stop))
            .context("failed to spawn live trace listener thread")?;

        Ok(Self {
            sock_path,
            owned: true,
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for LiveTraceServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if self.owned {
            // Wake the blocking `accept()` immediately.
            let _ = UnixStream::connect(&self.sock_path);
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        if self.owned {
            let _ = std::fs::remove_file(&self.sock_path);
        }
    }
}

fn accept_loop(
    listener: UnixListener,
    handle: LiveTraceHandle,
    default_filter: &'static str,
    stop: Arc<AtomicBool>,
) {
    for incoming in listener.incoming() {
        if stop.load(Ordering::Acquire) {
            break;
        }
        let Ok(stream) = incoming else {
            continue;
        };
        let handle = handle.clone();
        let stop = Arc::clone(&stop);
        let _ = std::thread::Builder::new()
            .name("oriel-trace-conn".into())
            .spawn(move || {
                let _ = serve_client(stream, handle, default_filter, stop);
            });
    }
}

fn serve_client(
    stream: UnixStream,
    handle: LiveTraceHandle,
    default_filter: &str,
    stop: Arc<AtomicBool>,
) -> Result<()> {
    let _ = stream.set_read_timeout(Some(REQUEST_READ_TIMEOUT));
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line)?;
    if n == 0 {
        return Ok(());
    }
    let req: TraceRequest =
        serde_json::from_str(req_line.trim()).context("invalid trace request JSON")?;
    let mut writer = stream;
    let _ = writer.set_read_timeout(None);
    let _ = writer.set_write_timeout(Some(Duration::from_secs(5)));

    if !is_allowed() {
        let _ = writeln!(
            writer,
            "error: live tracing is disabled (enable \"Allow Live Tracing\" in the Oriel client or start with --allow-trace)"
        );
        let _ = writer.flush();
        return Ok(());
    }

    let filter_str = req
        .filter
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_filter);
    let targets = match Targets::from_str(filter_str) {
        Ok(t) => t,
        Err(err) => {
            let _ = writeln!(writer, "error: invalid filter {filter_str:?}: {err}");
            let _ = writer.flush();
            return Ok(());
        }
    };

    let deadline = req
        .duration_secs
        .map(|s| Instant::now() + Duration::from_secs(s));
    let mut last_mark = PROCESS_MARK_SEQ.load(Ordering::Acquire);
    let mut post_mark_deadline: Option<Instant> = None;
    let mut ring: VecDeque<String> = if req.until_mark {
        VecDeque::with_capacity(MARK_RING_LINES.min(1024))
    } else {
        VecDeque::new()
    };
    let mut ring_dropped = 0usize;
    let (_guard, rx, dropped) = handle.subscribe(targets);

    let header = if req.until_mark {
        match req.duration_secs {
            Some(secs) => format!(
                "# armed trace (waiting for Mark Issue) filter={filter_str:?} max_duration={secs}s\n"
            ),
            None => format!("# armed trace (waiting for Mark Issue) filter={filter_str:?}\n"),
        }
    } else {
        match req.duration_secs {
            Some(secs) => format!("# attached trace filter={filter_str:?} duration={secs}s\n"),
            None => format!("# attached trace filter={filter_str:?}\n"),
        }
    };
    writer.write_all(header.as_bytes())?;
    writer.flush()?;

    loop {
        if stop.load(Ordering::Acquire) {
            break;
        }
        if !is_allowed() {
            let _ = writeln!(writer, "# detached: live tracing disabled by user");
            let _ = writer.flush();
            break;
        }
        let cur_mark = PROCESS_MARK_SEQ.load(Ordering::Acquire);
        if cur_mark != last_mark {
            last_mark = cur_mark;
            let mut ts = String::with_capacity(28);
            format_utc_timestamp(SystemTime::now(), &mut ts);
            if req.until_mark && post_mark_deadline.is_none() {
                let lost = dropped.swap(0, Ordering::Relaxed) + ring_dropped;
                if lost > 0 {
                    writeln!(
                        writer,
                        "# warning: ring trimmed/dropped {lost} older trace lines"
                    )?;
                }
                while let Some(buffered) = ring.pop_front() {
                    writer.write_all(buffered.as_bytes())?;
                }
                writeln!(writer, "# MARK: user flagged issue at {ts}")?;
                writer.flush()?;
                post_mark_deadline = Some(Instant::now() + MARK_POST_TAIL);
            } else {
                writeln!(writer, "# MARK: user flagged issue at {ts}")?;
                writer.flush()?;
            }
        }
        let eff_deadline = match (deadline, post_mark_deadline) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let wait = match eff_deadline {
            Some(dl) => {
                let Some(rem) = dl.checked_duration_since(Instant::now()) else {
                    if req.until_mark && post_mark_deadline.is_none() {
                        let _ = writeln!(writer, "# expired without mark");
                        let _ = writer.flush();
                    }
                    break;
                };
                rem.min(MAX_LINE_POLL)
            }
            None => MAX_LINE_POLL,
        };
        match rx.recv_timeout(wait) {
            Ok(line) => {
                if req.until_mark && post_mark_deadline.is_none() {
                    let lost = dropped.swap(0, Ordering::Relaxed);
                    ring_dropped = ring_dropped.saturating_add(lost);
                    if ring.len() >= MARK_RING_LINES {
                        ring.pop_front();
                        ring_dropped = ring_dropped.saturating_add(1);
                    }
                    ring.push_back(line);
                } else {
                    let lost = dropped.swap(0, Ordering::Relaxed);
                    if lost > 0 {
                        writeln!(
                            writer,
                            "# warning: dropped {lost} trace lines (reader too slow)"
                        )?;
                    }
                    writer.write_all(line.as_bytes())?;
                    writer.flush()?;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    Ok(())
}

/// Connect to a running process's live trace socket and stream formatted lines to stdout.
pub fn run_trace_client(
    sock_path: &Path,
    filter: Option<String>,
    duration_secs: Option<u64>,
    until_mark: bool,
) -> Result<()> {
    let mut stream = UnixStream::connect(sock_path).with_context(|| {
        format!(
            "failed to connect to live trace socket {} (is the process running with live tracing?)",
            sock_path.display()
        )
    })?;
    let req = TraceRequest {
        filter,
        duration_secs,
        until_mark,
    };
    let mut json = serde_json::to_string(&req)?;
    json.push('\n');
    stream.write_all(json.as_bytes())?;
    stream.flush()?;

    let reader = BufReader::new(stream);
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    for line in reader.lines() {
        let line = line.context("trace stream read failed")?;
        if let Err(err) = writeln!(out, "{line}").and_then(|()| out.flush()) {
            if err.kind() == std::io::ErrorKind::BrokenPipe {
                return Ok(());
            }
            return Err(err.into());
        }
    }
    Ok(())
}

fn format_event(metadata: &Metadata<'_>, event: &Event<'_>) -> String {
    let mut buf = String::with_capacity(192);
    format_utc_timestamp(SystemTime::now(), &mut buf);
    let _ = write!(
        buf,
        " {:>5} {}: ",
        metadata.level().as_str(),
        metadata.target()
    );
    let mut visitor = LineVisitor {
        buf: &mut buf,
        message: None,
        has_fields: false,
    };
    event.record(&mut visitor);
    if let Some(msg) = visitor.message {
        // Put message first to match `tracing_subscriber::fmt` style.
        let prefix_len = buf.find(": ").map_or(buf.len(), |i| i + 2);
        let rest = buf.split_off(prefix_len);
        buf.push_str(&msg);
        if !rest.is_empty() {
            buf.push(' ');
            buf.push_str(rest.trim_start());
        }
    }
    buf.push('\n');
    buf
}

struct LineVisitor<'a> {
    buf: &'a mut String,
    message: Option<String>,
    has_fields: bool,
}

impl LineVisitor<'_> {
    fn push_sep(&mut self) {
        if self.has_fields {
            self.buf.push(' ');
        }
        self.has_fields = true;
    }
}

impl Visit for LineVisitor<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.message = Some(format!("{value:?}"));
        } else {
            self.push_sep();
            let _ = write!(self.buf, "{}={value:?}", field.name());
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message = Some(value.to_string());
        } else {
            self.push_sep();
            let _ = write!(self.buf, "{}={value}", field.name());
        }
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.push_sep();
        let _ = write!(self.buf, "{}={value}", field.name());
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.push_sep();
        let _ = write!(self.buf, "{}={value}", field.name());
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.push_sep();
        let _ = write!(self.buf, "{}={value}", field.name());
    }
}

/// Format `time` as UTC RFC-3339 with microsecond precision (`YYYY-MM-DDTHH:MM:SS.ffffffZ`)
/// using Howard Hinnant's civil-from-days algorithm (zero extra crate dependencies).
fn format_utc_timestamp(time: SystemTime, out: &mut String) {
    let dur = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    let total_secs = dur.as_secs() as i64;
    let micros = dur.subsec_micros();
    let days = total_secs.div_euclid(86_400);
    let secs_of_day = total_secs.rem_euclid(86_400);
    let hour = secs_of_day / 3600;
    let min = (secs_of_day % 3600) / 60;
    let sec = secs_of_day % 60;
    let (year, month, day) = civil_from_days(days);
    let _ = write!(
        out,
        "{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{micros:06}Z"
    );
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = y + i64::from(m <= 2);
    (year, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tracing_subscriber::layer::SubscriberExt;

    #[test]
    fn utc_timestamp_matches_known_dates() {
        let mut s = String::new();
        format_utc_timestamp(UNIX_EPOCH, &mut s);
        assert_eq!(s, "1970-01-01T00:00:00.000000Z");

        s.clear();
        format_utc_timestamp(
            UNIX_EPOCH + Duration::new(1_700_000_000, 123_456_000),
            &mut s,
        );
        assert_eq!(s, "2023-11-14T22:13:20.123456Z");
    }

    #[test]
    fn live_trace_captures_debug_events_on_attach_and_stops_on_detach() {
        let (live_layer, handle) = layer();
        let fmt_filter =
            tracing_subscriber::filter::Targets::new().with_default(tracing::Level::ERROR);
        let subscriber = tracing_subscriber::registry()
            .with(tracing_subscriber::fmt::layer().with_filter(fmt_filter))
            .with(live_layer);

        tracing::subscriber::with_default(subscriber, || {
            tracing::debug!(value = 1, "dormant");

            let targets = Targets::from_str("oriel_proto::live_trace=debug").unwrap();
            let mut active_rx = subscribe_active();
            let (guard, rx, _dropped) = handle.subscribe(targets);
            assert!(is_active());
            assert!(*active_rx.borrow_and_update());
            tracing::debug!(value = 42, "attached probe");
            let line = rx.recv_timeout(Duration::from_secs(1)).unwrap();
            assert!(line.contains("DEBUG"), "got: {line}");
            assert!(line.contains("attached probe"), "got: {line}");
            assert!(line.contains("value=42"), "got: {line}");
            assert!(!line.contains("dormant"), "got: {line}");

            drop(guard);
            assert_eq!(handle.state.active_clients.load(Ordering::Acquire), 0);
            tracing::debug!(value = 99, "after detach");
            assert!(rx.try_recv().is_err());
        });
    }

    #[test]
    fn live_trace_server_gates_permission_and_supports_until_mark() {
        static TEST_LOCK: Mutex<()> = Mutex::new(());
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_allowed(false);

        let dir = std::env::temp_dir().join(format!("oriel-trace-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("test-trace.sock");

        let (live_layer, handle) = layer();
        let server = LiveTraceServer::start(sock.clone(), handle, DEFAULT_SERVER_FILTER).unwrap();
        let subscriber = tracing_subscriber::registry().with(live_layer);
        let _sub_guard = tracing::subscriber::set_default(subscriber);

        // Denied by default while `is_allowed() == false`.
        {
            let mut client = UnixStream::connect(&sock).unwrap();
            let req = serde_json::to_string(&TraceRequest {
                filter: Some("oriel_proto::live_trace=debug".into()),
                duration_secs: Some(2),
                until_mark: false,
            })
            .unwrap();
            writeln!(client, "{req}").unwrap();
            client.flush().unwrap();
            let mut reader = BufReader::new(client);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert!(
                line.starts_with("error: live tracing is disabled"),
                "got: {line}"
            );
        }

        // Allowed: streams normally.
        set_allowed(true);
        {
            let mut client = UnixStream::connect(&sock).unwrap();
            let req = serde_json::to_string(&TraceRequest {
                filter: Some("oriel_proto::live_trace=debug".into()),
                duration_secs: Some(2),
                until_mark: false,
            })
            .unwrap();
            writeln!(client, "{req}").unwrap();
            client.flush().unwrap();

            let mut reader = BufReader::new(client);
            let mut header = String::new();
            reader.read_line(&mut header).unwrap();
            assert!(header.starts_with("# attached trace"), "got: {header}");

            tracing::debug!(window_id = 7, "socket event");
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert!(line.contains("socket event"), "got: {line}");
            assert!(line.contains("window_id=7"), "got: {line}");
        }

        // `--until-mark`: buffers trailing events and flushes on `mark_issue()`.
        {
            let mut client = UnixStream::connect(&sock).unwrap();
            let req = serde_json::to_string(&TraceRequest {
                filter: Some("oriel_proto::live_trace=debug".into()),
                duration_secs: Some(5),
                until_mark: true,
            })
            .unwrap();
            writeln!(client, "{req}").unwrap();
            client.flush().unwrap();

            let mut reader = BufReader::new(client);
            let mut header = String::new();
            reader.read_line(&mut header).unwrap();
            assert!(header.starts_with("# armed trace"), "got: {header}");

            tracing::debug!(seq = 1, "before mark");
            std::thread::sleep(Duration::from_millis(50));
            mark_issue();

            let mut buf = String::new();
            reader.read_line(&mut buf).unwrap();
            assert!(buf.contains("before mark"), "got: {buf}");
            let mut mark_line = String::new();
            reader.read_line(&mut mark_line).unwrap();
            assert!(
                mark_line.starts_with("# MARK: user flagged issue"),
                "got: {mark_line}"
            );
            // Revoking permission detaches promptly without waiting for the 2s post-mark tail.
            set_allowed(false);
            let mut tail = String::new();
            reader.read_line(&mut tail).unwrap();
            assert!(
                tail.contains("detached: live tracing disabled"),
                "got: {tail}"
            );
        }

        drop(server);
        assert!(!sock.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
