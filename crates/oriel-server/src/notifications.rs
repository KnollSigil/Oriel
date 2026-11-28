//! `org.freedesktop.Notifications` on the isolated session bus, forwarded to the client.
//!
//! Remote apps post desktop notifications here; the display client shows them with its
//! own desktop's notification service and reports back when one closes or the user picks
//! one of its actions, which we pass on to the app as the spec's signals.
//!
//! Every call answers at once. Without a notification service, the private bus would
//! D-Bus-activate the host's, which may never come up there (Plasma's waits for
//! plasmashell), and apps that notify synchronously (Electron's libnotify calls run on its
//! UI thread) would freeze for the D-Bus timeout on each notification.
//!
//! While no client is connected, the most recent notifications wait for the next one
//! (at most [`MAX_QUEUED`], dropping those that expire meanwhile and transient ones).
//! Notifications the client was showing are reported closed when it disconnects.
//!
//! Signals go only to the connection that posted the notification, so other apps never
//! see its actions or the `xdg-activation` token that comes with a click (`ActivationToken`;
//! the compositor issues it, see `compositor::PendingClick`).

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{mpsc as std_mpsc, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use oriel_proto::{
    ControlMessage, NotificationIcon, RemoteNotification, MAX_NOTIFICATION_ACTIONS,
    MAX_NOTIFICATION_ICON_BYTES, MAX_NOTIFICATION_ICON_DIM,
};
use tokio::sync::mpsc;
use tracing::{debug, info, warn};
use zbus::zvariant::{OwnedValue, Value};

const BUS_NAME: &str = "org.freedesktop.Notifications";
const OBJECT_PATH: &str = "/org/freedesktop/Notifications";
const INTERFACE: &str = "org.freedesktop.Notifications";

/// Notifications kept for the next client while none is connected.
const MAX_QUEUED: usize = 8;
/// Longest summary, body, app name or action label forwarded, in bytes.
const MAX_TEXT_BYTES: usize = 16 * 1024;
/// Largest raw `image-data` accepted from an app, before downscaling (1024x1024 RGBA).
///
/// zbus has already parsed the hint into one `Value` per byte by the time this is checked,
/// so an app can still make the server allocate tens of bytes per pixel it sends; apps in
/// the session are the user's own, and libnotify apps send icon-sized images.
const MAX_RAW_IMAGE_BYTES: usize = 4 * 1024 * 1024;

/// `NotificationClosed` reasons (Desktop Notifications Specification 1.2).
const CLOSED_EXPIRED: u32 = 1;
const CLOSED_BY_CALL: u32 = 3;
const CLOSED_UNDEFINED: u32 = 4;

/// A signal for the remote apps, emitted off the bus executor (see [`emit`]).
#[derive(Debug, Clone, PartialEq, Eq)]
enum Signal {
    Closed {
        id: u32,
        reason: u32,
    },
    /// `token` is the `xdg-activation` token for the click (`ActivationToken`, sent first).
    Action {
        id: u32,
        key: String,
        token: Option<String>,
    },
}

struct Queued {
    note: RemoteNotification,
    /// When it expires, for notifications with an explicit timeout.
    deadline: Option<Instant>,
}

struct Client {
    generation: u64,
    tx: mpsc::UnboundedSender<ControlMessage>,
}

/// Which notifications exist and where they are: queued for the next client, or shown by
/// the current one.
#[derive(Default)]
struct Hub {
    last_id: u32,
    last_generation: u64,
    client: Option<Client>,
    queued: VecDeque<Queued>,
    /// Notifications the current client shows, with their action keys.
    shown: HashMap<u32, Vec<String>>,
    /// Who posted each live notification.
    owners: HashMap<u32, Owner>,
}

/// The bus connection that posted a notification. Its signals go to that connection only,
/// so other apps in the session never see its actions or activation tokens.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Owner {
    /// Unique bus name (`:1.42`).
    sender: Option<String>,
    pid: Option<u32>,
}

impl Hub {
    fn allocate_id(&mut self) -> u32 {
        loop {
            self.last_id = self.last_id.wrapping_add(1);
            let id = self.last_id;
            if id != 0
                && !self.shown.contains_key(&id)
                && !self.queued.iter().any(|q| q.note.id == id)
            {
                return id;
            }
        }
    }

    fn is_live(&self, id: u32) -> bool {
        self.shown.contains_key(&id) || self.queued.iter().any(|q| q.note.id == id)
    }

    /// Show `note` on the client, or queue it. Returns false when there is no client to
    /// show it on.
    fn send_to_client(&mut self, note: &RemoteNotification) -> bool {
        let Some(client) = &self.client else {
            return false;
        };
        if client
            .tx
            .send(ControlMessage::Notification(note.clone()))
            .is_err()
        {
            return false;
        }
        let keys = note.actions.iter().map(|(key, _)| key.clone()).collect();
        self.shown.insert(note.id, keys);
        true
    }

    fn drop_expired(&mut self, now: Instant, signals: &mut Vec<Signal>) {
        self.queued.retain(|q| {
            let live = q.deadline.is_none_or(|d| d > now);
            if !live {
                signals.push(Signal::Closed {
                    id: q.note.id,
                    reason: CLOSED_EXPIRED,
                });
            }
            live
        });
    }

    /// `Notify`: post `note` (its `id` is assigned here) and return its id.
    fn notify(
        &mut self,
        now: Instant,
        mut note: RemoteNotification,
        replaces_id: u32,
    ) -> (u32, Vec<Signal>) {
        let mut signals = Vec::new();
        self.drop_expired(now, &mut signals);
        // The spec: replacing an id that no longer exists posts a new notification.
        note.id = if replaces_id != 0 && self.is_live(replaces_id) {
            replaces_id
        } else {
            self.allocate_id()
        };
        let id = note.id;
        if self.send_to_client(&note) {
            return (id, signals);
        }
        // A client that went away without detaching yet shows nothing any more.
        if self.shown.remove(&id).is_some() {
            debug!(
                id,
                "client gone; queueing the update of a shown notification"
            );
        }
        if note.transient {
            // Transient notifications are not kept for later.
            self.queued.retain(|q| q.note.id != id);
            signals.push(Signal::Closed {
                id,
                reason: CLOSED_EXPIRED,
            });
            return (id, signals);
        }
        let deadline = u64::try_from(note.expire_timeout)
            .ok()
            .filter(|&ms| ms > 0)
            .map(|ms| now + Duration::from_millis(ms));
        if let Some(q) = self.queued.iter_mut().find(|q| q.note.id == id) {
            *q = Queued { note, deadline };
        } else {
            self.queued.push_back(Queued { note, deadline });
            while self.queued.len() > MAX_QUEUED {
                if let Some(old) = self.queued.pop_front() {
                    signals.push(Signal::Closed {
                        id: old.note.id,
                        reason: CLOSED_EXPIRED,
                    });
                }
            }
        }
        (id, signals)
    }

    /// `CloseNotification`.
    fn close(&mut self, id: u32) -> Vec<Signal> {
        if let Some(pos) = self.queued.iter().position(|q| q.note.id == id) {
            self.queued.remove(pos);
            return vec![Signal::Closed {
                id,
                reason: CLOSED_BY_CALL,
            }];
        }
        if self.shown.contains_key(&id) {
            // The client closes it and reports back with the reason.
            let sent = self
                .client
                .as_ref()
                .is_some_and(|c| c.tx.send(ControlMessage::CloseNotification { id }).is_ok());
            if !sent {
                self.shown.remove(&id);
                return vec![Signal::Closed {
                    id,
                    reason: CLOSED_BY_CALL,
                }];
            }
        }
        Vec::new()
    }

    /// A display client connected: it shows the queued notifications from now on.
    fn attach(
        &mut self,
        now: Instant,
        tx: mpsc::UnboundedSender<ControlMessage>,
    ) -> (u64, Vec<Signal>) {
        let mut signals = self.detach_current();
        self.last_generation += 1;
        let generation = self.last_generation;
        self.client = Some(Client { generation, tx });
        self.drop_expired(now, &mut signals);
        while let Some(Queued { mut note, deadline }) = self.queued.pop_front() {
            if let Some(deadline) = deadline {
                let left = deadline.saturating_duration_since(now).as_millis();
                note.expire_timeout = i32::try_from(left).unwrap_or(i32::MAX).max(1);
            }
            if !self.send_to_client(&note) {
                self.queued.push_front(Queued { note, deadline });
                break;
            }
        }
        (generation, signals)
    }

    /// Display client `generation` disconnected.
    fn detach(&mut self, generation: u64) -> Vec<Signal> {
        if self
            .client
            .as_ref()
            .is_some_and(|c| c.generation == generation)
        {
            self.detach_current()
        } else {
            Vec::new()
        }
    }

    fn detach_current(&mut self) -> Vec<Signal> {
        self.client = None;
        self.shown
            .drain()
            .map(|(id, _)| Signal::Closed {
                id,
                reason: CLOSED_UNDEFINED,
            })
            .collect()
    }

    /// The client closed notification `id` locally.
    fn client_closed(&mut self, generation: u64, id: u32, reason: u32) -> Vec<Signal> {
        if !self.is_current(generation) || self.shown.remove(&id).is_none() {
            return Vec::new();
        }
        let reason = if (1..=4).contains(&reason) {
            reason
        } else {
            CLOSED_UNDEFINED
        };
        vec![Signal::Closed { id, reason }]
    }

    /// Whether `key` is an action of notification `id` shown by client `generation`, and if
    /// so, the process that posted it.
    fn action_owner(&self, generation: u64, id: u32, key: &str) -> Option<Option<u32>> {
        let keys = self
            .shown
            .get(&id)
            .filter(|_| self.is_current(generation))?;
        keys.iter()
            .any(|k| k == key)
            .then(|| self.owners.get(&id).and_then(|o| o.pid))
    }

    /// The user invoked action `key` of notification `id` on the client; `token` lets the
    /// app activate a window (see [`Signal::Action`]).
    fn client_action(
        &mut self,
        generation: u64,
        id: u32,
        key: String,
        token: Option<String>,
    ) -> Vec<Signal> {
        if self.action_owner(generation, id, &key).is_none() {
            return Vec::new();
        }
        vec![Signal::Action { id, key, token }]
    }

    /// Record who posted `id`.
    fn set_owner(&mut self, id: u32, owner: Owner) {
        self.owners.insert(id, owner);
    }

    /// The connection each of `signals` goes to (`None`: broadcast), forgetting the owners of
    /// the notifications they report closed.
    fn route(&mut self, signals: Vec<Signal>) -> Vec<(Signal, Option<String>)> {
        signals
            .into_iter()
            .map(|signal| {
                let dest = match &signal {
                    Signal::Closed { id, .. } => self.owners.remove(id),
                    Signal::Action { id, .. } => self.owners.get(id).cloned(),
                }
                .and_then(|o| o.sender);
                (signal, dest)
            })
            .collect()
    }

    fn is_current(&self, generation: u64) -> bool {
        self.client
            .as_ref()
            .is_some_and(|c| c.generation == generation)
    }
}

static HUB: LazyLock<Mutex<Hub>> = LazyLock::new(Mutex::default);
static CONNECTION: OnceLock<zbus::blocking::Connection> = OnceLock::new();
static SIGNALS: OnceLock<Mutex<std_mpsc::Sender<(Signal, Option<String>)>>> = OnceLock::new();
static NOTIFY_JOBS: OnceLock<Mutex<std_mpsc::Sender<NotifyJob>>> = OnceLock::new();

fn hub() -> std::sync::MutexGuard<'static, Hub> {
    HUB.lock().unwrap_or_else(|e| e.into_inner())
}

/// Emit `signals` from the signal thread: method handlers run on the bus connection's
/// executor, which a blocking emit from inside them could stall.
fn emit(signals: Vec<Signal>) {
    if signals.is_empty() {
        return;
    }
    let routed = hub().route(signals);
    let Some(tx) = SIGNALS.get() else {
        return;
    };
    let tx = tx.lock().unwrap_or_else(|e| e.into_inner());
    for signal in routed {
        let _ = tx.send(signal);
    }
}

fn run_signal_thread(
    conn: zbus::blocking::Connection,
    rx: std_mpsc::Receiver<(Signal, Option<String>)>,
) {
    for (signal, dest) in rx {
        let dest = dest.as_deref();
        let result = match &signal {
            Signal::Closed { id, reason } => conn.emit_signal(
                dest,
                OBJECT_PATH,
                INTERFACE,
                "NotificationClosed",
                &(*id, *reason),
            ),
            Signal::Action { id, key, token } => {
                // The spec: ActivationToken comes right before the ActionInvoked it is for.
                let token_sent = match token {
                    Some(token) => conn.emit_signal(
                        dest,
                        OBJECT_PATH,
                        INTERFACE,
                        "ActivationToken",
                        &(*id, token.as_str()),
                    ),
                    None => Ok(()),
                };
                token_sent.and_then(|()| {
                    conn.emit_signal(
                        dest,
                        OBJECT_PATH,
                        INTERFACE,
                        "ActionInvoked",
                        &(*id, key.as_str()),
                    )
                })
            }
        };
        if let Err(err) = result {
            warn!(error = %err, ?signal, "failed to emit notification signal");
        }
    }
}

struct NotificationServer;

#[zbus::interface(name = "org.freedesktop.Notifications")]
impl NotificationServer {
    fn get_capabilities(&self) -> Vec<&'static str> {
        // No "body-hyperlinks": a link would open on the client, not where the app runs.
        vec!["actions", "body", "body-markup", "icon-static"]
    }

    #[allow(clippy::too_many_arguments)]
    async fn notify(
        &self,
        #[zbus(header)] header: zbus::message::Header<'_>,
        app_name: String,
        replaces_id: u32,
        app_icon: String,
        summary: String,
        body: String,
        actions: Vec<String>,
        hints: HashMap<String, OwnedValue>,
        expire_timeout: i32,
    ) -> zbus::fdo::Result<u32> {
        // Icon lookups read files and may scan the icon themes, so the worker does the rest
        // off the bus executor, in the order the calls arrived.
        let (reply, id) = tokio::sync::oneshot::channel();
        let job = NotifyJob {
            sender: header.sender().map(|s| s.to_string()),
            app_name,
            replaces_id,
            app_icon,
            summary,
            body,
            actions,
            hints,
            expire_timeout,
            reply,
        };
        let sent = NOTIFY_JOBS.get().is_some_and(|tx| {
            tx.lock()
                .unwrap_or_else(|e| e.into_inner())
                .send(job)
                .is_ok()
        });
        if !sent {
            return Err(zbus::fdo::Error::Failed(
                "notification service stopped".into(),
            ));
        }
        id.await
            .map_err(|_| zbus::fdo::Error::Failed("notification service stopped".into()))
    }

    fn close_notification(&self, id: u32) {
        let signals = hub().close(id);
        emit(signals);
    }

    fn get_server_information(&self) -> (&'static str, &'static str, &'static str, &'static str) {
        ("Oriel", "Oriel", env!("CARGO_PKG_VERSION"), "1.2")
    }
}

/// A `Notify` call for the notification worker.
struct NotifyJob {
    sender: Option<String>,
    app_name: String,
    replaces_id: u32,
    app_icon: String,
    summary: String,
    body: String,
    actions: Vec<String>,
    hints: HashMap<String, OwnedValue>,
    expire_timeout: i32,
    reply: tokio::sync::oneshot::Sender<u32>,
}

/// Post the notifications of `Notify` calls, one at a time in the order they arrived.
fn run_notify_worker(conn: zbus::blocking::Connection, rx: std_mpsc::Receiver<NotifyJob>) {
    // A connection's process never changes; most notifications come from a few apps.
    let mut pids: HashMap<String, Option<u32>> = HashMap::new();
    for job in rx {
        let pid = job.sender.as_ref().and_then(|sender| {
            if pids.len() >= 1024 {
                pids.clear();
            }
            *pids
                .entry(sender.clone())
                .or_insert_with(|| connection_pid(&conn, sender))
        });
        let note = build_notification(
            job.app_name,
            &job.app_icon,
            job.summary,
            job.body,
            &job.actions,
            &job.hints,
            job.expire_timeout,
        );
        let (id, signals) = {
            let mut hub = hub();
            let (id, signals) = hub.notify(Instant::now(), note, job.replaces_id);
            hub.set_owner(
                id,
                Owner {
                    sender: job.sender,
                    pid,
                },
            );
            (id, signals)
        };
        emit(signals);
        let _ = job.reply.send(id);
    }
}

/// The process id of bus connection `sender`.
fn connection_pid(conn: &zbus::blocking::Connection, sender: &str) -> Option<u32> {
    let name = zbus::names::BusName::try_from(sender).ok()?;
    zbus::blocking::fdo::DBusProxy::new(conn)
        .ok()?
        .get_connection_unix_process_id(name)
        .ok()
}

/// Claim `org.freedesktop.Notifications` on the isolated session bus. Must run before
/// apps start, or one could D-Bus-activate the host's notification service first.
pub fn start(dbus_address: &str) -> Result<()> {
    if CONNECTION.get().is_some() {
        return Ok(());
    }
    let conn = zbus::blocking::connection::Builder::address(dbus_address)
        .context("invalid isolated D-Bus address")?
        .name(BUS_NAME)?
        .serve_at(OBJECT_PATH, NotificationServer)?
        .build()
        .context("failed to start the Oriel notification service")?;
    let (signal_tx, signal_rx) = std_mpsc::channel();
    let (job_tx, job_rx) = std_mpsc::channel();
    if SIGNALS.set(Mutex::new(signal_tx)).is_err()
        || NOTIFY_JOBS.set(Mutex::new(job_tx)).is_err()
        || CONNECTION.set(conn.clone()).is_err()
    {
        warn!("notification service started concurrently; keeping the first one");
        return Ok(());
    }
    let worker_conn = conn.clone();
    std::thread::Builder::new()
        .name("notify-signals".into())
        .spawn(move || run_signal_thread(conn, signal_rx))
        .context("failed to spawn the notification signal thread")?;
    std::thread::Builder::new()
        .name("notify-worker".into())
        .spawn(move || run_notify_worker(worker_conn, job_rx))
        .context("failed to spawn the notification worker thread")?;
    info!(bus_name = BUS_NAME, "isolated notification service started");
    Ok(())
}

/// Forwards notifications to one display client while it is alive. Dropping it reports the
/// notifications that client was showing as closed.
pub struct ClientLink {
    generation: u64,
}

impl ClientLink {
    /// Start sending notifications (the queued ones first) to the client behind `tx`.
    pub fn attach(tx: mpsc::UnboundedSender<ControlMessage>) -> Self {
        let (generation, signals) = hub().attach(Instant::now(), tx);
        emit(signals);
        Self { generation }
    }

    /// A handle for reporting the client's closes and actions from another task.
    pub fn handle(&self) -> ClientHandle {
        ClientHandle {
            generation: self.generation,
        }
    }
}

/// Reports what the user does with one display client's notifications. Report them in the
/// order the client sent them: a click is usually followed at once by its notification
/// closing, and an action reported after that close is ignored.
#[derive(Debug, Clone, Copy)]
pub struct ClientHandle {
    generation: u64,
}

impl ClientHandle {
    /// The client closed notification `id` with spec reason `reason`.
    pub fn closed(&self, id: u32, reason: u32) {
        let signals = hub().client_closed(self.generation, id, reason);
        emit(signals);
    }

    /// Whether `action_key` is an action of notification `id`, and if so, the process id
    /// that posted it, when known.
    pub fn owner(&self, id: u32, action_key: &str) -> Option<Option<u32>> {
        hub().action_owner(self.generation, id, action_key)
    }

    /// The user invoked `action_key` of notification `id`; `activation_token` (a session
    /// `xdg-activation` token) goes to the app first, so it can raise its window.
    pub fn invoked(&self, id: u32, action_key: String, activation_token: Option<String>) {
        let signals = hub().client_action(self.generation, id, action_key, activation_token);
        emit(signals);
    }
}

impl Drop for ClientLink {
    fn drop(&mut self) {
        let signals = hub().detach(self.generation);
        emit(signals);
    }
}

fn truncate(mut text: String) -> String {
    if text.len() > MAX_TEXT_BYTES {
        let mut end = MAX_TEXT_BYTES;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
    }
    text
}

/// `body` cut to [`MAX_TEXT_BYTES`]. Cutting could split a tag or entity, which the local
/// service may then fail to parse, so a long body loses its markup instead.
fn truncate_body(body: String) -> String {
    if body.len() <= MAX_TEXT_BYTES {
        return body;
    }
    let text = truncate(oriel_proto::strip_notification_markup(&body));
    oriel_proto::escape_notification_markup(&text)
}

fn build_notification(
    app_name: String,
    app_icon: &str,
    summary: String,
    body: String,
    actions: &[String],
    hints: &HashMap<String, OwnedValue>,
    expire_timeout: i32,
) -> RemoteNotification {
    let hint = |name: &str| hints.get(name).map(|v| &**v);
    let bool_hint = |name: &str| matches!(hint(name), Some(Value::Bool(true)));
    let urgency = match hint("urgency") {
        Some(Value::U8(u)) => (*u).min(2),
        _ => 1,
    };
    let category = match hint("category") {
        Some(Value::Str(s)) => Some(truncate(s.to_string())),
        _ => None,
    };
    let actions = actions
        .as_chunks::<2>()
        .0
        .iter()
        .take(MAX_NOTIFICATION_ACTIONS)
        .map(|[key, label]| (truncate(key.clone()), truncate(label.clone())))
        .collect();
    RemoteNotification {
        id: 0,
        app_name: truncate(app_name),
        summary: truncate(summary),
        body: truncate_body(body),
        actions,
        icon: notification_icon(app_icon, hints),
        urgency,
        category,
        resident: bool_hint("resident"),
        transient: bool_hint("transient"),
        suppress_sound: bool_hint("suppress-sound"),
        expire_timeout: expire_timeout.max(-1),
    }
}

/// The notification's image, in the spec's order of precedence: the `image-data` hint
/// (`image_data` and `icon_data` in older versions), the `image-path` hint, then
/// `app_icon`. Each may be an icon name or a file (path or `file://` URI).
fn notification_icon(
    app_icon: &str,
    hints: &HashMap<String, OwnedValue>,
) -> Option<NotificationIcon> {
    for name in ["image-data", "image_data", "icon_data"] {
        if let Some(value) = hints.get(name) {
            if let Some(icon) = raw_image(value) {
                return Some(icon);
            }
        }
    }
    let image_path =
        ["image-path", "image_path"]
            .iter()
            .find_map(|name| match hints.get(*name).map(|v| &**v) {
                Some(Value::Str(s)) => Some(s.to_string()),
                _ => None,
            });
    let icon = [image_path.as_deref(), Some(app_icon)]
        .into_iter()
        .flatten()
        .find_map(icon_from_name_or_path);
    icon
}

fn icon_from_name_or_path(icon: &str) -> Option<NotificationIcon> {
    let icon = icon.trim();
    if icon.is_empty() {
        return None;
    }
    let (mime, data) = if let Some(path) = file_uri_path(icon) {
        read_image_file(&path)?
    } else if icon.starts_with('/') {
        read_image_file(Path::new(icon))?
    } else {
        crate::apps::lookup_icon(icon)?
    };
    let icon = NotificationIcon::Encoded { mime, data };
    icon.is_valid().then_some(icon)
}

/// The local path of a `file://` URI (`file:///p`, `file://localhost/p`), percent-decoded.
fn file_uri_path(uri: &str) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStringExt;

    let rest = uri.strip_prefix("file://")?;
    let rest = rest.strip_prefix("localhost").unwrap_or(rest);
    if !rest.starts_with('/') {
        return None;
    }
    let bytes = rest.as_bytes();
    let mut path = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = std::str::from_utf8(bytes.get(i + 1..i + 3)?).ok()?;
            path.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            path.push(bytes[i]);
            i += 1;
        }
    }
    Some(PathBuf::from(std::ffi::OsString::from_vec(path)))
}

/// An image file an app pointed at (`image-path`, or a path as `app_icon`), as
/// `(mime, bytes)`. Apps use avatars and cache files with any or no extension, so the type
/// comes from the content.
fn read_image_file(path: &Path) -> Option<(String, Vec<u8>)> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > MAX_NOTIFICATION_ICON_BYTES as u64 {
        return None;
    }
    let data = std::fs::read(path).ok()?;
    let mime = sniff_image(&data, path)?;
    Some((mime.to_string(), data))
}

fn sniff_image(data: &[u8], path: &Path) -> Option<&'static str> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Some("image/png");
    }
    if data.starts_with(&[0xff, 0xd8, 0xff]) {
        return Some("image/jpeg");
    }
    // Compressed SVG (`.svgz`) is gzip, which only its extension tells apart.
    if data.starts_with(&[0x1f, 0x8b]) {
        return (path.extension().and_then(|e| e.to_str()) == Some("svgz"))
            .then_some("image/svg+xml");
    }
    let head = String::from_utf8_lossy(&data[..data.len().min(1024)]);
    let head = head.trim_start_matches('\u{feff}').trim_start();
    ((head.starts_with("<?xml") || head.starts_with("<svg")) && head.contains("<svg"))
        .then_some("image/svg+xml")
}

/// Decode an `image-data` hint, `(iiibiiay)`: width, height, rowstride, has alpha, bits per
/// sample, channels, pixels. Images larger than [`MAX_NOTIFICATION_ICON_DIM`] are scaled down.
fn raw_image(value: &Value<'_>) -> Option<NotificationIcon> {
    let Value::Structure(s) = value else {
        return None;
    };
    let f = s.fields();
    let int = |i: usize| match f.get(i) {
        Some(Value::I32(v)) => usize::try_from(*v).ok(),
        _ => None,
    };
    let (width, height, rowstride) = (int(0)?, int(1)?, int(2)?);
    let has_alpha = matches!(f.get(3), Some(Value::Bool(true)));
    let (bits, channels) = (int(4)?, int(5)?);
    let data: Vec<u8> = match f.get(6) {
        Some(Value::Array(a)) if a.len() <= MAX_RAW_IMAGE_BYTES => a
            .iter()
            .map(|v| match v {
                Value::U8(b) => Some(*b),
                _ => None,
            })
            .collect::<Option<_>>()?,
        _ => return None,
    };
    if bits != 8 || channels != if has_alpha { 4 } else { 3 } || width == 0 || height == 0 {
        return None;
    }
    let row_bytes = width.checked_mul(channels)?;
    let needed = (height - 1)
        .checked_mul(rowstride)?
        .checked_add(row_bytes)?;
    if rowstride < row_bytes || data.len() < needed {
        return None;
    }
    scale_to_rgba(&data, width, height, rowstride, channels)
}

/// Box-filter `src` down so neither side exceeds [`MAX_NOTIFICATION_ICON_DIM`], into
/// tightly packed straight-alpha RGBA.
fn scale_to_rgba(
    src: &[u8],
    width: usize,
    height: usize,
    rowstride: usize,
    channels: usize,
) -> Option<NotificationIcon> {
    let max = MAX_NOTIFICATION_ICON_DIM as usize;
    let factor = width.max(height).div_ceil(max).max(1);
    let (out_w, out_h) = (width.div_ceil(factor), height.div_ceil(factor));
    let mut data = Vec::with_capacity(out_w * out_h * 4);
    for oy in 0..out_h {
        for ox in 0..out_w {
            // Sum alpha-weighted colour so transparent pixels don't darken the edges.
            let (mut r, mut g, mut b, mut a, mut n) = (0u64, 0u64, 0u64, 0u64, 0u64);
            for y in oy * factor..((oy + 1) * factor).min(height) {
                for x in ox * factor..((ox + 1) * factor).min(width) {
                    let p = &src[y * rowstride + x * channels..][..channels];
                    let alpha = if channels == 4 { u64::from(p[3]) } else { 255 };
                    r += u64::from(p[0]) * alpha;
                    g += u64::from(p[1]) * alpha;
                    b += u64::from(p[2]) * alpha;
                    a += alpha;
                    n += 1;
                }
            }
            let px = match (r.checked_div(a), g.checked_div(a), b.checked_div(a)) {
                (Some(r), Some(g), Some(b)) => [r as u8, g as u8, b as u8, (a / n) as u8],
                _ => [0, 0, 0, 0],
            };
            data.extend_from_slice(&px);
        }
    }
    let icon = NotificationIcon::Rgba {
        width: out_w as u32,
        height: out_h as u32,
        data,
    };
    icon.is_valid().then_some(icon)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(summary: &str) -> RemoteNotification {
        RemoteNotification {
            id: 0,
            app_name: "app".into(),
            summary: summary.into(),
            body: String::new(),
            actions: vec![("default".into(), "Open".into())],
            icon: None,
            urgency: 1,
            category: None,
            resident: false,
            transient: false,
            suppress_sound: false,
            expire_timeout: -1,
        }
    }

    fn sent(rx: &mut mpsc::UnboundedReceiver<ControlMessage>) -> Vec<ControlMessage> {
        std::iter::from_fn(|| rx.try_recv().ok()).collect()
    }

    #[test]
    fn notifications_wait_for_a_client_and_expire_meanwhile() {
        let mut hub = Hub::default();
        let now = Instant::now();
        let (a, _) = hub.notify(now, note("a"), 0);
        let mut timed = note("b");
        timed.expire_timeout = 1000;
        let (b, _) = hub.notify(now, timed, 0);
        let mut timed = note("c");
        timed.expire_timeout = 5000;
        let (c, _) = hub.notify(now, timed, 0);
        assert_ne!(a, b);

        let (tx, mut rx) = mpsc::unbounded_channel();
        let (_, signals) = hub.attach(now + Duration::from_secs(2), tx);
        assert_eq!(
            signals,
            vec![Signal::Closed {
                id: b,
                reason: CLOSED_EXPIRED
            }]
        );
        let ids: Vec<(u32, i32)> = sent(&mut rx)
            .into_iter()
            .map(|m| match m {
                ControlMessage::Notification(n) => (n.id, n.expire_timeout),
                other => panic!("unexpected {other:?}"),
            })
            .collect();
        assert_eq!(ids, vec![(a, -1), (c, 3000)]);
    }

    #[test]
    fn the_queue_keeps_the_newest_and_drops_transient_ones() {
        let mut hub = Hub::default();
        let now = Instant::now();
        let first = hub.notify(now, note("0"), 0).0;
        for i in 1..MAX_QUEUED {
            hub.notify(now, note(&i.to_string()), 0);
        }
        let (_, signals) = hub.notify(now, note("last"), 0);
        assert_eq!(
            signals,
            vec![Signal::Closed {
                id: first,
                reason: CLOSED_EXPIRED
            }]
        );

        let mut transient = note("t");
        transient.transient = true;
        let (t, signals) = hub.notify(now, transient, 0);
        assert_eq!(
            signals,
            vec![Signal::Closed {
                id: t,
                reason: CLOSED_EXPIRED
            }]
        );
        assert_eq!(hub.queued.len(), MAX_QUEUED);
    }

    #[test]
    fn replacing_updates_in_place_and_unknown_ids_get_a_new_one() {
        let mut hub = Hub::default();
        let now = Instant::now();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let (generation, _) = hub.attach(now, tx);
        let (id, _) = hub.notify(now, note("a"), 0);
        assert_eq!(hub.notify(now, note("a2"), id).0, id);
        assert_ne!(hub.notify(now, note("x"), 999).0, 999);
        assert_eq!(sent(&mut rx).len(), 3);

        // Closed by the client: a later replace of it is a new notification.
        assert_eq!(
            hub.client_closed(generation, id, 2),
            vec![Signal::Closed { id, reason: 2 }]
        );
        assert_ne!(hub.notify(now, note("a3"), id).0, id);
    }

    #[test]
    fn actions_and_closes_come_only_from_the_current_client() {
        let mut hub = Hub::default();
        let now = Instant::now();
        let (tx, _rx) = mpsc::unbounded_channel();
        let (old, _) = hub.attach(now, tx);
        let (id, _) = hub.notify(now, note("a"), 0);

        hub.set_owner(
            id,
            Owner {
                sender: Some(":1.7".into()),
                pid: Some(42),
            },
        );

        assert!(hub.client_action(old, id, "bogus".into(), None).is_empty());
        assert_eq!(hub.action_owner(old, id, "bogus"), None);
        assert_eq!(hub.action_owner(old, id, "default"), Some(Some(42)));
        assert_eq!(
            hub.client_action(old, id, "default".into(), Some("tok".into())),
            vec![Signal::Action {
                id,
                key: "default".into(),
                token: Some("tok".into()),
            }]
        );

        let (tx, _rx2) = mpsc::unbounded_channel();
        let (new, signals) = hub.attach(now, tx);
        // Taking over closes what the previous client showed.
        assert_eq!(
            signals,
            vec![Signal::Closed {
                id,
                reason: CLOSED_UNDEFINED
            }]
        );
        assert!(hub
            .client_action(old, id, "default".into(), None)
            .is_empty());
        assert_eq!(hub.action_owner(old, id, "default"), None);
        // Signals go to the posting connection, and closing forgets it.
        let routed = hub.route(signals);
        assert_eq!(routed[0].1.as_deref(), Some(":1.7"));
        assert!(hub.owners.is_empty());
        assert_eq!(
            hub.route(vec![Signal::Closed { id: 999, reason: 1 }])[0].1,
            None
        );
        assert!(hub.detach(old).is_empty());
        assert!(hub.client.is_some());
        assert!(hub.detach(new).is_empty());
        assert!(hub.client.is_none());
    }

    #[test]
    fn close_notification_withdraws_queued_and_shown_notifications() {
        let mut hub = Hub::default();
        let now = Instant::now();
        let (queued, _) = hub.notify(now, note("q"), 0);
        assert_eq!(
            hub.close(queued),
            vec![Signal::Closed {
                id: queued,
                reason: CLOSED_BY_CALL
            }]
        );
        assert!(hub.queued.is_empty());

        let (tx, mut rx) = mpsc::unbounded_channel();
        hub.attach(now, tx);
        let (shown, _) = hub.notify(now, note("s"), 0);
        sent(&mut rx);
        assert!(hub.close(shown).is_empty());
        assert_eq!(
            sent(&mut rx),
            vec![ControlMessage::CloseNotification { id: shown }]
        );
    }

    #[test]
    fn a_vanished_client_queues_instead_of_losing_notifications() {
        let mut hub = Hub::default();
        let now = Instant::now();
        let (tx, rx) = mpsc::unbounded_channel();
        hub.attach(now, tx);
        drop(rx);
        hub.notify(now, note("a"), 0);
        assert_eq!(hub.queued.len(), 1);
        assert!(hub.shown.is_empty());
    }

    #[test]
    fn raw_images_are_validated_and_scaled_down() {
        let image = |w: i32, h: i32, stride: i32, data: Vec<u8>| {
            Value::from(
                zbus::zvariant::StructureBuilder::new()
                    .add_field(w)
                    .add_field(h)
                    .add_field(stride)
                    .add_field(true)
                    .add_field(8i32)
                    .add_field(4i32)
                    .add_field(data)
                    .build()
                    .unwrap(),
            )
        };
        // Stride padding is dropped.
        let icon = raw_image(&image(
            2,
            1,
            12,
            vec![1, 2, 3, 255, 4, 5, 6, 255, 0, 0, 0, 0],
        ))
        .unwrap();
        assert_eq!(
            icon,
            NotificationIcon::Rgba {
                width: 2,
                height: 1,
                data: vec![1, 2, 3, 255, 4, 5, 6, 255]
            }
        );
        // Too short for its size.
        assert!(raw_image(&image(2, 2, 8, vec![0; 12])).is_none());
        // 512x256 becomes 256x128.
        let NotificationIcon::Rgba {
            width,
            height,
            data,
        } = raw_image(&image(512, 256, 2048, vec![200; 512 * 256 * 4])).unwrap()
        else {
            panic!("expected pixels");
        };
        assert_eq!((width, height), (256, 128));
        assert!(data.iter().all(|&b| b == 200));
    }

    #[test]
    fn file_uris_are_percent_decoded() {
        assert_eq!(
            file_uri_path("file:///home/u/My%20Pictures/%C3%A9.png"),
            Some(PathBuf::from("/home/u/My Pictures/\u{e9}.png"))
        );
        assert_eq!(
            file_uri_path("file://localhost/tmp/a.png"),
            Some(PathBuf::from("/tmp/a.png"))
        );
        assert_eq!(file_uri_path("file://host/tmp/a.png"), None);
        assert_eq!(file_uri_path("file:///bad%2"), None);
        assert_eq!(file_uri_path("/tmp/a.png"), None);
    }

    #[test]
    fn images_are_recognised_by_content() {
        let p = Path::new("/tmp/avatar");
        assert_eq!(sniff_image(b"\x89PNG\r\n\x1a\nrest", p), Some("image/png"));
        assert_eq!(
            sniff_image(&[0xff, 0xd8, 0xff, 0xe0], p),
            Some("image/jpeg")
        );
        assert_eq!(
            sniff_image(b"\xef\xbb\xbf <?xml version=\"1.0\"?><svg/>", p),
            Some("image/svg+xml")
        );
        assert_eq!(sniff_image(&[0x1f, 0x8b, 8], p), None);
        assert_eq!(
            sniff_image(&[0x1f, 0x8b, 8], Path::new("/i/a.svgz")),
            Some("image/svg+xml")
        );
        assert_eq!(sniff_image(b"GIF89a", p), None);
    }

    #[test]
    fn long_bodies_lose_their_markup_instead_of_being_cut_inside_it() {
        assert_eq!(truncate_body("<b>short</b>".into()), "<b>short</b>");
        let long = format!("<b>{}</b> &amp; x", "a".repeat(MAX_TEXT_BYTES));
        let cut = truncate_body(long);
        assert!(cut.len() <= MAX_TEXT_BYTES);
        assert!(cut.chars().all(|c| c == 'a'));
        let entities = format!("{}<", "&".repeat(MAX_TEXT_BYTES));
        let cut = truncate_body(entities);
        assert!(!cut.contains('<') && cut.split("&amp;").all(str::is_empty));
    }
}
