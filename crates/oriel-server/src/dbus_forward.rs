//! Per-user D-Bus services reached from the private session bus on the user's own bus.
//!
//! Some session services keep state in the home directory and must run once per user:
//! a second copy on the private bus would overwrite the first one's files. For those,
//! Oriel owns the name on the private bus and relays calls to the one copy on the user
//! bus (`$XDG_RUNTIME_DIR/bus` of the host, where the systemd user manager starts it).
//!
//! - Method calls go upstream with their file descriptors and flags; replies and errors
//!   come back to the caller.
//! - Each private-bus caller gets its own connection to the user bus, so the service sees
//!   separate callers and frees what a caller owned when it leaves; the connection closes
//!   when its caller disconnects from the private bus.
//! - The service's broadcast signals are re-emitted on the private bus. Signals it sends
//!   to one caller go to that caller.
//! - Calls from the service to its callers are refused: the services forwarded here
//!   don't make any.
//!
//! The service sees Oriel's process as every caller's process.

use std::collections::HashMap;
use std::io;
use std::num::NonZeroU32;
use std::os::fd::AsFd;
use std::path::Path;
use std::sync::{mpsc as std_mpsc, Arc, Mutex};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};
use zbus::fdo::{DBusProxy, RequestNameFlags, RequestNameReply};
use zbus::message::{Builder, Flags, Type};
use zbus::names::{OwnedUniqueName, WellKnownName};
use zbus::{Connection, MatchRule, Message, MessageStream};

/// What a forwarded service falls back to when there is no user bus to forward it to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WithoutUserBus {
    /// The private bus starts its own copy, as for any other service.
    Activate,
    /// Calls to it fail.
    Block,
}

/// A service forwarded to the user bus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForwardedService {
    pub name: &'static str,
    pub without_user_bus: WithoutUserBus,
    /// Whether a call may start the service on the user bus. Wallets must not be: one
    /// started there has no display for its prompts, or the wrong one.
    pub start_upstream: bool,
}

const fn service(
    name: &'static str,
    without_user_bus: WithoutUserBus,
    start_upstream: bool,
) -> ForwardedService {
    ForwardedService {
        name,
        without_user_bus,
        start_upstream,
    }
}

/// The services forwarded to the user bus.
///
/// - `org.freedesktop.impl.portal.PermissionStore`: portal and Flatpak permissions in
///   `~/.local/share/flatpak/db`. `xdg-desktop-portal` doesn't start without it.
/// - `org.gtk.vfs.Metadata`: GIO file metadata in `~/.local/share/gvfs-metadata`.
/// - `ca.desrt.dconf`: the one writer of `~/.config/dconf/user`. Apps read settings from
///   the file themselves; without a writer, changing them fails.
/// - The wallet: the Secret Service and its implementations, KWallet (`ksecretd`,
///   `kwalletd5`/`6`, `~/.local/share/kwalletd`) and gnome-keyring
///   (`~/.local/share/keyrings`), and the wallet backends of the Secret portal. Only
///   forwarded to a wallet already running on the user bus, normally the one a desktop
///   login unlocked; with none running, calls fail. Its prompts show on that desktop.
///
/// The document portal (`org.freedesktop.portal.Documents`) stays the session's own. It
/// tells apps apart by the caller's process, and every forwarded call comes from this
/// one, so a sandboxed app would pass for a host app and could grant itself other apps'
/// documents. Sharing its state needs no forwarding anyway: it reads the `documents`
/// table at startup and saves every change through the permission store, which is
/// forwarded. It doesn't see documents the host's portal adds or revokes until the next
/// session starts, nor the host's portal see the session's.
pub const FORWARDED_SERVICES: &[ForwardedService] = &[
    service(
        "org.freedesktop.impl.portal.PermissionStore",
        WithoutUserBus::Activate,
        true,
    ),
    service("org.gtk.vfs.Metadata", WithoutUserBus::Block, true),
    service("ca.desrt.dconf", WithoutUserBus::Block, true),
    service("org.freedesktop.secrets", WithoutUserBus::Block, false),
    service("org.kde.secretservicecompat", WithoutUserBus::Block, false),
    service("org.kde.ksecretd", WithoutUserBus::Block, false),
    service("org.kde.kwalletd5", WithoutUserBus::Block, false),
    service("org.kde.kwalletd6", WithoutUserBus::Block, false),
    service("org.gnome.keyring", WithoutUserBus::Block, false),
    service(
        "org.freedesktop.impl.portal.desktop.kwallet",
        WithoutUserBus::Block,
        false,
    ),
    service(
        "org.freedesktop.impl.portal.desktop.oo7",
        WithoutUserBus::Block,
        false,
    ),
];

/// How long [`start`] waits for the forwarders to own their names.
const START_TIMEOUT: Duration = Duration::from_secs(5);

const ERROR_FAILED: &str = "org.freedesktop.DBus.Error.Failed";
const ERROR_NO_REPLY: &str = "org.freedesktop.DBus.Error.NoReply";
const ERROR_UNKNOWN_METHOD: &str = "org.freedesktop.DBus.Error.UnknownMethod";

/// The user's own session bus: the `bus` socket in the host runtime directory, if one
/// is listening there.
pub fn user_bus_address(host_runtime_dir: &Path) -> Option<String> {
    use std::os::unix::fs::FileTypeExt;
    let path = host_runtime_dir.join("bus");
    let is_socket = std::fs::metadata(&path)
        .map(|meta| meta.file_type().is_socket())
        .unwrap_or(false);
    is_socket.then(|| format!("unix:path={}", path.display()))
}

/// Start forwarding each of `names` from the private bus at `private_address` to the
/// user bus at `user_address`, on a thread of their own. Returns the names that are now
/// forwarded; the others failed and were logged.
pub fn start(
    private_address: &str,
    user_address: &str,
    services: &[ForwardedService],
) -> Vec<&'static str> {
    let (done_tx, done_rx) = std_mpsc::channel();
    let private_address = private_address.to_owned();
    let user_address = user_address.to_owned();
    let services = services.to_vec();
    let spawned = std::thread::Builder::new()
        .name("dbus-forward".into())
        .spawn(move || {
            let runtime = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(err) => {
                    warn!(error = %err, "D-Bus forwarder runtime not started");
                    let _ = done_tx.send(Vec::new());
                    return;
                }
            };
            runtime.block_on(async move {
                let mut started = Vec::new();
                for ForwardedService {
                    name,
                    start_upstream,
                    ..
                } in services
                {
                    match forward(name, start_upstream, &private_address, &user_address).await {
                        Ok(()) => started.push(name),
                        Err(err) => warn!(
                            name,
                            error = format!("{err:#}"),
                            "D-Bus service not forwarded"
                        ),
                    }
                }
                let any = !started.is_empty();
                let _ = done_tx.send(started);
                if any {
                    std::future::pending::<()>().await;
                }
            });
        });
    if let Err(err) = spawned {
        warn!(error = %err, "D-Bus forwarder thread not started");
        return Vec::new();
    }
    match done_rx.recv_timeout(START_TIMEOUT) {
        Ok(started) => {
            if !started.is_empty() {
                info!(services = ?started, "per-user D-Bus services forwarded to the user bus");
            }
            started
        }
        Err(_) => {
            warn!("D-Bus forwarders did not start in time");
            Vec::new()
        }
    }
}

/// Own `name` on the private bus and relay it to the user bus, on the current tokio
/// runtime. Returns once the name is owned. Without `start_upstream`, calls only reach
/// a copy already running on the user bus.
pub async fn forward(
    name: &'static str,
    start_upstream: bool,
    private_address: &str,
    user_address: &str,
) -> Result<()> {
    let user_address: Arc<str> = user_address.into();
    // Check the user bus first, so a host without one keeps its fallback.
    let signals = connect(&user_address)
        .await
        .context("user bus unreachable")?;
    let rule = MatchRule::builder()
        .msg_type(Type::Signal)
        .sender(name)?
        .build();
    let upstream_signals = MessageStream::for_match_rule(rule, &signals, None)
        .await
        .context("failed to watch the service's signals")?;

    let private = connect(private_address)
        .await
        .context("private bus unreachable")?;
    let dbus = DBusProxy::new(&private).await?;
    let callers_gone = dbus.receive_name_owner_changed().await?;
    // Before owning the name, so no call arrives unseen.
    let calls = MessageStream::from(&private);
    let reply = dbus
        .request_name(
            WellKnownName::try_from(name)?,
            RequestNameFlags::DoNotQueue.into(),
        )
        .await?;
    if reply != RequestNameReply::PrimaryOwner {
        bail!("name already owned on the private bus ({reply:?})");
    }

    tokio::spawn(relay_signals(
        name,
        signals,
        upstream_signals,
        private.clone(),
    ));
    tokio::spawn(dispatch_calls(
        name,
        start_upstream,
        private,
        calls,
        callers_gone,
        user_address,
    ));
    debug!(name, "forwarding to the user bus");
    Ok(())
}

async fn connect(address: &str) -> zbus::Result<Connection> {
    zbus::connection::Builder::address(address)?.build().await
}

/// Hand each call to `name` on the private bus to its caller's relay.
async fn dispatch_calls(
    name: &'static str,
    start_upstream: bool,
    private: Connection,
    mut calls: MessageStream,
    mut callers_gone: zbus::fdo::NameOwnerChangedStream,
    user_address: Arc<str>,
) {
    let own_unique = private.unique_name().map(|n| n.to_string());
    let mut callers: HashMap<OwnedUniqueName, mpsc::UnboundedSender<Message>> = HashMap::new();
    loop {
        tokio::select! {
            msg = calls.next() => {
                let Some(msg) = msg else { break };
                let Ok(msg) = msg else { continue };
                let header = msg.header();
                if header.message_type() != Type::MethodCall {
                    continue;
                }
                let to_us = header.destination().is_some_and(|dest| {
                    dest.as_str() == name || Some(dest.as_str()) == own_unique.as_deref()
                });
                let Some(sender) = header.sender().map(|s| OwnedUniqueName::from(s.to_owned())) else {
                    continue;
                };
                if !to_us {
                    continue;
                }
                let mut msg = Some(msg);
                if let Some(tx) = callers.get(&sender) {
                    match tx.send(msg.take().unwrap()) {
                        Ok(()) => {}
                        Err(mpsc::error::SendError(back)) => msg = Some(back),
                    }
                }
                if let Some(msg) = msg {
                    let (tx, rx) = mpsc::unbounded_channel();
                    let _ = tx.send(msg);
                    tokio::spawn(relay_caller(
                        name,
                        start_upstream,
                        private.clone(),
                        sender.clone(),
                        user_address.clone(),
                        rx,
                    ));
                    callers.insert(sender, tx);
                }
            }
            change = callers_gone.next() => {
                let Some(change) = change else { break };
                let Ok(args) = change.args() else { continue };
                if args.new_owner().is_none() {
                    if let zbus::names::BusName::Unique(unique) = args.name() {
                        // Dropping the sender ends that caller's relay.
                        callers.remove(&OwnedUniqueName::from(unique.to_owned()));
                    }
                }
            }
        }
    }
    // The session is ending.
    debug!(name, "private bus connection closed; no longer forwarding");
}

/// Relay one private-bus caller's calls over its own user-bus connection until the
/// caller leaves.
async fn relay_caller(
    name: &'static str,
    start_upstream: bool,
    private: Connection,
    caller: OwnedUniqueName,
    user_address: Arc<str>,
    mut calls: mpsc::UnboundedReceiver<Message>,
) {
    let upstream = match connect(&user_address).await {
        Ok(conn) => conn,
        Err(err) => {
            warn!(name, error = %err, "user bus unreachable; failing the call");
            while let Some(call) = calls.recv().await {
                reply_error(
                    &private,
                    &call,
                    ERROR_FAILED,
                    "the user's session bus is unreachable",
                )
                .await;
            }
            return;
        }
    };
    // Before the first call goes out, so no reply arrives unseen.
    let incoming = MessageStream::from(&upstream);
    let pending: Arc<Mutex<HashMap<NonZeroU32, Message>>> = Arc::default();
    let replies = tokio::spawn(relay_from_upstream(
        name,
        upstream.clone(),
        incoming,
        private.clone(),
        caller.clone(),
        pending.clone(),
    ));

    while let Some(call) = calls.recv().await {
        let expects_reply = !call
            .primary_header()
            .flags()
            .contains(Flags::NoReplyExpected);
        let up = match upstream_call(name, start_upstream, &call) {
            Ok(up) => up,
            Err(err) => {
                debug!(name, error = %err, "call not forwardable");
                if expects_reply {
                    reply_error(
                        &private,
                        &call,
                        ERROR_FAILED,
                        "Oriel could not forward this call",
                    )
                    .await;
                }
                continue;
            }
        };
        let serial = up.primary_header().serial_num();
        if expects_reply {
            pending.lock().unwrap().insert(serial, call.clone());
        }
        if let Err(err) = upstream.send(&up).await {
            debug!(name, error = %err, "call not sent to the user bus");
            if pending.lock().unwrap().remove(&serial).is_some() {
                reply_error(
                    &private,
                    &call,
                    ERROR_FAILED,
                    "the user's session bus connection failed",
                )
                .await;
            }
        }
    }
    replies.abort();
    let _ = upstream.close().await;
    debug!(name, caller = %caller, "caller left the private bus");
}

/// Pass replies and the signals sent to this caller back to it. When the user bus
/// connection ends, fail the calls still waiting.
async fn relay_from_upstream(
    name: &'static str,
    upstream: Connection,
    mut incoming: MessageStream,
    private: Connection,
    caller: OwnedUniqueName,
    pending: Arc<Mutex<HashMap<NonZeroU32, Message>>>,
) {
    while let Some(msg) = incoming.next().await {
        let Ok(msg) = msg else { continue };
        let header = msg.header();
        match header.message_type() {
            Type::MethodReturn | Type::Error => {
                let Some(call) = header
                    .reply_serial()
                    .and_then(|serial| pending.lock().unwrap().remove(&serial))
                else {
                    continue;
                };
                let builder = if header.message_type() == Type::MethodReturn {
                    Message::method_return(&call.header())
                } else {
                    match header.error_name() {
                        Some(error) => Message::error(&call.header(), error.to_owned()),
                        None => continue,
                    }
                };
                let Ok(builder) = builder else { continue };
                send_raw(&private, builder, &msg).await;
            }
            Type::Signal => {
                // The bus's own signals (NameAcquired), and broadcasts, which
                // `relay_signals` re-emits.
                if header
                    .sender()
                    .is_some_and(|s| s.as_str() == "org.freedesktop.DBus")
                    || header.destination().is_none()
                {
                    continue;
                }
                if let Some(builder) = signal_builder(&msg) {
                    if let Ok(builder) = builder.destination(caller.clone()) {
                        send_raw(&private, builder, &msg).await;
                    }
                }
            }
            Type::MethodCall => {
                if !msg
                    .primary_header()
                    .flags()
                    .contains(Flags::NoReplyExpected)
                {
                    if let Ok(builder) = Message::error(&header, ERROR_UNKNOWN_METHOD) {
                        if let Ok(reply) = builder
                            .build(&("Oriel forwards no calls to the callers of this service",))
                        {
                            let _ = upstream.send(&reply).await;
                        }
                    }
                }
            }
        }
    }
    let waiting: Vec<Message> = pending
        .lock()
        .unwrap()
        .drain()
        .map(|(_, call)| call)
        .collect();
    for call in waiting {
        reply_error(
            &private,
            &call,
            ERROR_NO_REPLY,
            "the user's session bus connection closed",
        )
        .await;
    }
    debug!(name, caller = %caller, "user bus connection closed");
}

/// Re-emit the service's broadcast signals on the private bus.
async fn relay_signals(
    name: &'static str,
    _signals: Connection,
    mut upstream: MessageStream,
    private: Connection,
) {
    while let Some(msg) = upstream.next().await {
        let Ok(msg) = msg else { continue };
        if msg.header().destination().is_some() {
            continue;
        }
        if let Some(builder) = signal_builder(&msg) {
            send_raw(&private, builder, &msg).await;
        }
    }
    warn!(
        name,
        "user bus connection closed; the service's signals no longer reach remote apps"
    );
}

/// The call to make on the user bus for `call`.
fn upstream_call(name: &str, start_upstream: bool, call: &Message) -> Result<Message> {
    let header = call.header();
    let (Some(path), Some(member)) = (header.path(), header.member()) else {
        bail!("method call without a path or member");
    };
    let mut builder = Message::method_call(path.to_owned(), member.to_owned())?
        .destination(WellKnownName::try_from(name)?)?;
    if let Some(interface) = header.interface() {
        builder = builder.interface(interface.to_owned())?;
    }
    let mut flags = call.primary_header().flags();
    if !start_upstream {
        flags |= Flags::NoAutoStart;
    }
    for flag in [
        Flags::NoReplyExpected,
        Flags::NoAutoStart,
        Flags::AllowInteractiveAuth,
    ] {
        if flags.contains(flag) {
            builder = builder.with_flags(flag)?;
        }
    }
    with_body_of(builder, call)
}

fn signal_builder(msg: &Message) -> Option<Builder<'static>> {
    let header = msg.header();
    let (path, interface, member) = (header.path()?, header.interface()?, header.member()?);
    Message::signal(path.to_owned(), interface.to_owned(), member.to_owned()).ok()
}

/// Build `builder` with `msg`'s body, unchanged.
fn with_body_of(builder: Builder<'_>, msg: &Message) -> Result<Message> {
    let body = msg.body();
    let data = body.data();
    let fds = data
        .fds()
        .iter()
        .map(|fd| {
            fd.as_fd()
                .try_clone_to_owned()
                .map(zbus::zvariant::OwnedFd::from)
        })
        .collect::<io::Result<Vec<_>>>()
        .context("failed to duplicate a passed file descriptor")?;
    let builder = builder.endian(data.context().endian());
    // SAFETY: the bytes are a body the bus already accepted with this signature, and are
    // kept in the byte order they were written in.
    Ok(unsafe { builder.build_raw_body(&data[..], body.signature().clone(), fds) }?)
}

async fn send_raw(conn: &Connection, builder: Builder<'_>, body_of: &Message) {
    match with_body_of(builder, body_of) {
        Ok(msg) => {
            if let Err(err) = conn.send(&msg).await {
                debug!(error = %err, "forwarded message not sent");
            }
        }
        Err(err) => debug!(error = %err, "message not forwardable"),
    }
}

async fn reply_error(private: &Connection, call: &Message, error: &str, text: &str) {
    if call
        .primary_header()
        .flags()
        .contains(Flags::NoReplyExpected)
    {
        return;
    }
    let Ok(builder) = Message::error(&call.header(), error) else {
        return;
    };
    if let Ok(reply) = builder.build(&(text,)) {
        let _ = private.send(&reply).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Seek};
    use std::os::fd::OwnedFd;
    use std::path::PathBuf;
    use std::process::{Child, Command, Stdio};
    use std::time::Instant;
    use zbus::object_server::SignalEmitter;

    const SERVICE: &str = "org.oriel.ForwardTest";
    const PATH: &str = "/org/oriel/ForwardTest";
    const INTERFACE: &str = "org.oriel.ForwardTest";

    /// A throwaway bus with no service directories.
    struct TestBus {
        child: Child,
        dir: PathBuf,
        address: String,
    }

    impl TestBus {
        fn start(label: &str) -> Option<Self> {
            Self::start_with(label, |_| String::new())
        }

        /// A bus whose configuration also has `extra(dir)`, for the bus's directory.
        fn start_with(label: &str, extra: impl FnOnce(&Path) -> String) -> Option<Self> {
            use std::io::BufRead;
            use std::sync::atomic::{AtomicU32, Ordering};
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let id = format!(
                "oriel-forward-test-{}-{label}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            );
            let dir = std::env::temp_dir().join(&id);
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let config = dir.join("bus.conf");
            let extra = extra(&dir);
            // An abstract socket: temporary directories can be too deep for a socket path.
            std::fs::write(
                &config,
                format!(
                    "<!DOCTYPE busconfig PUBLIC \"-//freedesktop//DTD D-Bus Bus Configuration 1.0//EN\"\n \
                     \"http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd\">\n\
                     <busconfig><type>session</type><listen>unix:abstract={id}</listen>\
                     <auth>EXTERNAL</auth><policy context=\"default\">\
                     <allow send_destination=\"*\" eavesdrop=\"true\"/><allow eavesdrop=\"true\"/>\
                     <allow own=\"*\"/></policy>{extra}</busconfig>\n"
                ),
            )
            .unwrap();
            let mut child = match Command::new("dbus-daemon")
                .arg(format!("--config-file={}", config.display()))
                .arg("--nofork")
                .arg("--print-address=1")
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
            {
                Ok(child) => child,
                Err(_) => {
                    eprintln!("dbus-daemon not installed; skipping");
                    let _ = std::fs::remove_dir_all(&dir);
                    return None;
                }
            };
            let mut address = String::new();
            std::io::BufReader::new(child.stdout.take().unwrap())
                .read_line(&mut address)
                .unwrap();
            let address = address.trim().to_owned();
            assert!(!address.is_empty(), "test bus did not start");
            Some(Self {
                child,
                dir,
                address,
            })
        }
    }

    impl Drop for TestBus {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    struct FakeService;

    #[zbus::interface(name = "org.oriel.ForwardTest")]
    impl FakeService {
        fn echo(&self, text: String) -> String {
            text
        }

        /// The caller as the service sees it.
        fn who(&self, #[zbus(header)] header: zbus::message::Header<'_>) -> String {
            header.sender().map(|s| s.to_string()).unwrap_or_default()
        }

        fn read_fd(&self, fd: zbus::zvariant::Fd<'_>) -> String {
            let owned: OwnedFd = fd.as_fd().try_clone_to_owned().unwrap();
            let mut file = std::fs::File::from(owned);
            file.rewind().unwrap();
            let mut text = String::new();
            file.read_to_string(&mut text).unwrap();
            text
        }

        async fn broadcast(
            &self,
            text: String,
            #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
        ) -> zbus::fdo::Result<()> {
            Self::changed(&emitter, &text).await?;
            Ok(())
        }

        #[zbus(signal)]
        async fn changed(emitter: &SignalEmitter<'_>, text: &str) -> zbus::Result<()>;
    }

    /// A user bus running the fake service, and a private bus forwarding it.
    async fn setup() -> Option<(TestBus, TestBus, Connection)> {
        let user = TestBus::start("user")?;
        let private = TestBus::start("private")?;
        let service = zbus::connection::Builder::address(user.address.as_str())
            .unwrap()
            .name(SERVICE)
            .unwrap()
            .serve_at(PATH, FakeService)
            .unwrap()
            .build()
            .await
            .unwrap();
        forward(SERVICE, true, &private.address, &user.address)
            .await
            .unwrap();
        Some((user, private, service))
    }

    async fn call<B>(conn: &Connection, method: &str, body: &B) -> zbus::Result<String>
    where
        B: serde::Serialize + zbus::zvariant::DynamicType,
    {
        conn.call_method(Some(SERVICE), PATH, Some(INTERFACE), method, body)
            .await?
            .body()
            .deserialize::<String>()
    }

    #[tokio::test]
    async fn calls_replies_and_errors_reach_the_user_bus_service() {
        let Some((_user, private, _service)) = setup().await else {
            return;
        };
        let app = connect(&private.address).await.unwrap();
        assert_eq!(call(&app, "Echo", &("hello",)).await.unwrap(), "hello");

        match call(&app, "NoSuchMethod", &()).await {
            Err(zbus::Error::MethodError(name, _, _)) => {
                assert_eq!(name.as_str(), ERROR_UNKNOWN_METHOD)
            }
            other => panic!("expected UnknownMethod, got {other:?}"),
        }

        let mut file = tempfile_with("passed through");
        let fd = zbus::zvariant::Fd::from(file.as_fd());
        assert_eq!(
            call(&app, "ReadFd", &(fd,)).await.unwrap(),
            "passed through"
        );
        file.rewind().unwrap();
    }

    #[tokio::test]
    async fn each_caller_gets_its_own_user_bus_connection_until_it_leaves() {
        let Some((user, private, _service)) = setup().await else {
            return;
        };
        let first = connect(&private.address).await.unwrap();
        let second = connect(&private.address).await.unwrap();
        let first_seen = call(&first, "Who", &()).await.unwrap();
        let second_seen = call(&second, "Who", &()).await.unwrap();
        assert_ne!(first_seen, second_seen);
        assert_eq!(call(&first, "Who", &()).await.unwrap(), first_seen);

        let observer = connect(&user.address).await.unwrap();
        let dbus = DBusProxy::new(&observer).await.unwrap();
        let has_owner = |name: String| {
            let dbus = dbus.clone();
            async move {
                dbus.name_has_owner(zbus::names::BusName::try_from(name).unwrap())
                    .await
                    .unwrap()
            }
        };
        assert!(has_owner(first_seen.clone()).await);
        first.close().await.unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while has_owner(first_seen.clone()).await {
            assert!(
                Instant::now() < deadline,
                "the caller's upstream connection stayed open"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(has_owner(second_seen).await);
    }

    #[tokio::test]
    async fn broadcast_signals_are_re_emitted_on_the_private_bus() {
        let Some((_user, private, _service)) = setup().await else {
            return;
        };
        let app = connect(&private.address).await.unwrap();
        let rule = MatchRule::builder()
            .msg_type(Type::Signal)
            .sender(SERVICE)
            .unwrap()
            .interface(INTERFACE)
            .unwrap()
            .member("Changed")
            .unwrap()
            .build();
        let mut signals = MessageStream::for_match_rule(rule, &app, None)
            .await
            .unwrap();
        call(&app, "Broadcast", &("news",)).await.ok();
        let signal = tokio::time::timeout(Duration::from_secs(5), signals.next())
            .await
            .expect("no signal on the private bus")
            .unwrap()
            .unwrap();
        assert_eq!(signal.body().deserialize::<String>().unwrap(), "news");
        assert_eq!(signal.header().path().unwrap().as_str(), PATH);
    }

    #[tokio::test]
    async fn a_service_not_started_upstream_is_never_activated_there() {
        let marker = std::cell::RefCell::new(PathBuf::new());
        let Some(user) = TestBus::start_with("user-activatable", |dir| {
            let services = dir.join("services");
            std::fs::create_dir_all(&services).unwrap();
            *marker.borrow_mut() = dir.join("activated");
            std::fs::write(
                services.join(format!("{SERVICE}.service")),
                format!(
                    "[D-BUS Service]\nName={SERVICE}\nExec=/bin/touch {}\n",
                    marker.borrow().display()
                ),
            )
            .unwrap();
            format!("<servicedir>{}</servicedir>", services.display())
        }) else {
            return;
        };
        let marker = marker.into_inner();
        let Some(private) = TestBus::start("private-wallet") else {
            return;
        };
        forward(SERVICE, false, &private.address, &user.address)
            .await
            .unwrap();
        let app = connect(&private.address).await.unwrap();
        match call(&app, "Echo", &("hello",)).await {
            // dbus-daemon says NameHasNoOwner; other buses may say ServiceUnknown.
            Err(zbus::Error::MethodError(name, _, _)) => assert!(
                matches!(
                    name.as_str(),
                    "org.freedesktop.DBus.Error.NameHasNoOwner"
                        | "org.freedesktop.DBus.Error.ServiceUnknown"
                ),
                "unexpected error {name}"
            ),
            other => panic!("expected an error for a service not running, got {other:?}"),
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!marker.exists(), "the service was started on the user bus");

        // The same call from a forwarder that may start it does start it.
        let Some(private) = TestBus::start("private-start") else {
            return;
        };
        forward(SERVICE, true, &private.address, &user.address)
            .await
            .unwrap();
        let app = connect(&private.address).await.unwrap();
        // The fake service never takes the name, so the bus would hold the reply until
        // its activation timeout: don't wait for it.
        let pending = tokio::spawn(async move { call(&app, "Echo", &("hello",)).await });
        let deadline = Instant::now() + Duration::from_secs(5);
        while !marker.exists() {
            assert!(
                Instant::now() < deadline,
                "the bus never tried to start the service"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        pending.abort();
    }

    #[tokio::test]
    async fn forwarding_fails_without_a_user_bus() {
        let Some(private) = TestBus::start("private-alone") else {
            return;
        };
        let missing = "unix:abstract=oriel-forward-test-no-such-bus";
        assert!(forward(SERVICE, true, &private.address, missing)
            .await
            .is_err());
        // The name stays free for the fallback.
        let app = connect(&private.address).await.unwrap();
        let dbus = DBusProxy::new(&app).await.unwrap();
        assert!(!dbus
            .name_has_owner(zbus::names::BusName::try_from(SERVICE).unwrap())
            .await
            .unwrap());
    }

    fn tempfile_with(text: &str) -> std::fs::File {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!(
            "oriel-forward-fd-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        let _ = std::fs::remove_file(&path);
        file.write_all(text.as_bytes()).unwrap();
        file
    }
}
