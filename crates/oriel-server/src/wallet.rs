//! On-demand hosted `org.freedesktop.secrets` daemon for guest sessions.
//!
//! By default Oriel forwards wallet D-Bus names to whatever wallet is already running on the
//! host user bus and never auto-activates one (see [`crate::dbus_forward`]). On hosts with no
//! desktop login — or on Steam Frame game mode, where gamescope runs without a wallet —
//! remote apps therefore see no wallet.
//!
//! This module lets a connected client explicitly start and stop a hosted secrets daemon
//! (`ksecretd`, or `kwalletd6` on older Plasma 6) on the host user bus, pointed at Oriel's
//! own Wayland compositor socket so unlock/creation prompts appear inside the remote session:
//!
//! - **Single instance:** refuses to start if `org.freedesktop.secrets` already has an owner
//!   on the user bus.
//! - **Safe shutdown:** `ksecretd` writes changes to disk on a 5 s delay, and dying when its
//!   compositor closes loses recent writes. Before stopping a hosted daemon (on user request
//!   or server shutdown), Oriel calls `org.freedesktop.Secret.Service.Lock` on all collections
//!   to flush pending writes synchronously, stops the daemon, and only then tears down the
//!   compositor.
//! - **Upstream handoff:** if a desktop PAM login later replaces our hosted daemon via
//!   `KDBusService::Replace`, `NameOwnerChanged` reports a new unique owner; Oriel drops
//!   ownership without killing the replacement and transitions to
//!   [`SecretsServiceState::RunningExternal`].

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt;
use oriel_proto::SecretsServiceState;
use tokio::process::{Child, Command};
use tokio::sync::{watch, Mutex};
use tracing::{debug, info, warn};
use zbus::fdo::DBusProxy;
use zbus::names::BusName;
use zbus::zvariant::{ObjectPath, OwnedObjectPath, OwnedValue};
use zbus::Connection;

const SECRETS_BUS_NAME: &str = "org.freedesktop.secrets";
const SECRETS_OBJECT_PATH: &str = "/org/freedesktop/secrets";
const SECRETS_SERVICE_IFACE: &str = "org.freedesktop.Secret.Service";

const START_TIMEOUT: Duration = Duration::from_secs(5);
const LOCK_TIMEOUT: Duration = Duration::from_secs(3);
const STOP_TIMEOUT: Duration = Duration::from_secs(3);

static UNIT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Current state pushed to connected clients via [`oriel_proto::ControlMessage::SecretsStatus`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalletSnapshot {
    pub state: SecretsServiceState,
    pub error: Option<String>,
}

/// Configuration for [`WalletManager`].
#[derive(Debug, Clone)]
pub struct WalletConfig {
    /// Host user bus address (`unix:path=$XDG_RUNTIME_DIR/bus`), if present.
    pub user_bus_address: Option<String>,
    /// Host `XDG_RUNTIME_DIR` (passed to the hosted daemon so it shares host runtime state
    /// and is not killed as part of Oriel's private session runtime dir).
    pub host_runtime_dir: PathBuf,
    /// Absolute path to Oriel's Wayland compositor socket (`<session_runtime_dir>/<socket>`).
    pub wayland_socket: PathBuf,
    /// Secrets daemon executable to launch (`ksecretd`, or `kwalletd6` fallback).
    pub daemon_bin: Option<PathBuf>,
    /// Extra arguments passed to `daemon_bin` (empty in production; used by tests).
    pub daemon_args: Vec<String>,
    /// Prefer launching via `systemd-run --user` so `ksecretd`'s `SessionCloseWatcher` stays
    /// outside any logind session scope. Falls back to direct spawning when unavailable.
    pub use_systemd_run: bool,
}

impl WalletConfig {
    /// Detect the host user bus and installed secrets daemon for a live Oriel session.
    pub fn detect(host_runtime_dir: &Path, wayland_socket: PathBuf) -> Self {
        Self {
            user_bus_address: crate::dbus_forward::user_bus_address(host_runtime_dir),
            host_runtime_dir: host_runtime_dir.to_path_buf(),
            wayland_socket,
            daemon_bin: find_wallet_daemon(),
            daemon_args: Vec::new(),
            use_systemd_run: true,
        }
    }
}

/// Locate a supported secrets daemon (`ksecretd` preferred, `kwalletd6` for Plasma < 6.13).
pub fn find_wallet_daemon() -> Option<PathBuf> {
    let candidates = [
        (
            "ksecretd",
            &["/usr/bin/ksecretd", "/usr/libexec/ksecretd"][..],
        ),
        (
            "kwalletd6",
            &["/usr/bin/kwalletd6", "/usr/libexec/kwalletd6"][..],
        ),
    ];
    for (name, fallbacks) in candidates {
        if let Some(found) = find_in_path(name) {
            return Some(found);
        }
        for path in fallbacks {
            let p = Path::new(path);
            if is_executable(p) {
                return Some(p.to_path_buf());
            }
        }
    }
    None
}

fn find_in_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if is_executable(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path)
        .map(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
        .unwrap_or(false)
}

enum HostedProcess {
    SystemdUnit(String),
    Child(Child),
}

struct HostedWallet {
    /// Unique D-Bus name (e.g. `:1.42`) that our hosted daemon claimed on the user bus.
    owner: String,
    process: HostedProcess,
}

#[derive(Default)]
struct Inner {
    hosted: Option<HostedWallet>,
    /// True while [`WalletManager::start`] is actively launching and awaiting ownership.
    starting: bool,
}

/// Manages the optional Oriel-hosted secrets daemon on the host user bus.
pub struct WalletManager {
    config: WalletConfig,
    /// Serializes `start`, `stop`, and `shutdown` requests.
    op_lock: Mutex<()>,
    inner: Mutex<Inner>,
    status_tx: watch::Sender<WalletSnapshot>,
}

impl WalletManager {
    /// Create a manager and start watching `org.freedesktop.secrets` on the host user bus.
    pub fn start_manager(config: WalletConfig) -> Arc<Self> {
        let initial = WalletSnapshot {
            state: initial_state_without_bus(&config),
            error: None,
        };
        let (status_tx, _) = watch::channel(initial);
        let mgr = Arc::new(Self {
            config,
            op_lock: Mutex::new(()),
            inner: Mutex::new(Inner::default()),
            status_tx,
        });
        if mgr.config.user_bus_address.is_some() {
            let watcher = Arc::clone(&mgr);
            tokio::spawn(async move {
                watcher.watch_user_bus().await;
            });
        }
        mgr
    }

    /// Create a disabled manager (used in unit tests or headless environments without a host
    /// user bus).
    pub fn disabled(reason: impl Into<String>) -> Arc<Self> {
        let (status_tx, _) = watch::channel(WalletSnapshot {
            state: SecretsServiceState::Unavailable {
                reason: reason.into(),
            },
            error: None,
        });
        Arc::new(Self {
            config: WalletConfig {
                user_bus_address: None,
                host_runtime_dir: PathBuf::new(),
                wayland_socket: PathBuf::new(),
                daemon_bin: None,
                daemon_args: Vec::new(),
                use_systemd_run: false,
            },
            op_lock: Mutex::new(()),
            inner: Mutex::new(Inner::default()),
            status_tx,
        })
    }

    /// Subscribe to status updates. The returned receiver immediately holds the current state.
    pub fn subscribe(&self) -> watch::Receiver<WalletSnapshot> {
        self.status_tx.subscribe()
    }

    /// Latest status snapshot.
    pub fn snapshot(&self) -> WalletSnapshot {
        self.status_tx.borrow().clone()
    }

    fn publish(&self, state: SecretsServiceState, error: Option<String>) {
        let next = WalletSnapshot { state, error };
        self.status_tx.send_if_modified(|cur| {
            if *cur == next {
                false
            } else {
                *cur = next;
                true
            }
        });
    }

    fn idle_state(&self) -> SecretsServiceState {
        if self.config.user_bus_address.is_none() {
            SecretsServiceState::Unavailable {
                reason: "no host user D-Bus session".into(),
            }
        } else if self.config.daemon_bin.is_none() {
            SecretsServiceState::Unavailable {
                reason: "no supported secrets daemon (ksecretd or kwalletd6) installed".into(),
            }
        } else {
            SecretsServiceState::Stopped
        }
    }

    async fn watch_user_bus(self: Arc<Self>) {
        let Some(addr) = self.config.user_bus_address.as_deref() else {
            return;
        };
        let conn = match connect_bus(addr).await {
            Ok(c) => c,
            Err(err) => {
                warn!(error = %err, "cannot connect to host user bus to monitor secrets service");
                self.publish(
                    SecretsServiceState::Unavailable {
                        reason: format!("cannot connect to host user bus: {err}"),
                    },
                    None,
                );
                return;
            }
        };
        let dbus = match DBusProxy::new(&conn).await {
            Ok(p) => p,
            Err(err) => {
                warn!(error = %err, "failed to create DBusProxy on host user bus");
                return;
            }
        };

        let mut stream = match dbus
            .receive_name_owner_changed_with_args(&[(0, SECRETS_BUS_NAME)])
            .await
        {
            Ok(s) => s,
            Err(err) => {
                warn!(error = %err, "failed to subscribe to secrets NameOwnerChanged");
                return;
            }
        };

        // Initial probe after subscribing so we never miss a transition.
        let initial_owner = get_name_owner(&dbus, SECRETS_BUS_NAME).await;
        self.handle_owner_change(initial_owner.as_deref()).await;

        while let Some(signal) = stream.next().await {
            let Ok(args) = signal.args() else {
                continue;
            };
            if args.name().as_str() != SECRETS_BUS_NAME {
                continue;
            }
            let new_owner = args.new_owner().as_ref().map(|u| u.as_str());
            self.handle_owner_change(new_owner).await;
        }
    }

    async fn handle_owner_change(&self, new_owner: Option<&str>) {
        let mut inner = self.inner.lock().await;
        if inner.starting {
            return;
        }
        match new_owner {
            Some(owner) if !owner.is_empty() => {
                if let Some(hosted) = inner.hosted.as_ref() {
                    if hosted.owner == owner {
                        self.publish(SecretsServiceState::RunningHosted, None);
                        return;
                    }
                    // Another session (e.g. PAM login via KDBusService::Replace) took over.
                    info!(
                        old_owner = %hosted.owner,
                        new_owner = %owner,
                        "secrets service handed over to an external session"
                    );
                    if let Some(mut old) = inner.hosted.take() {
                        reap_if_exited(&mut old.process);
                    }
                }
                self.publish(SecretsServiceState::RunningExternal, None);
            }
            _ => {
                if let Some(mut old) = inner.hosted.take() {
                    info!(owner = %old.owner, "hosted secrets service exited");
                    reap_if_exited(&mut old.process);
                }
                self.publish(self.idle_state(), None);
            }
        }
    }

    /// Start the hosted secrets daemon on the host user bus if none is currently running.
    pub async fn start(&self) {
        let _op = self.op_lock.lock().await;

        let Some(addr) = self.config.user_bus_address.as_deref() else {
            self.publish(
                SecretsServiceState::Unavailable {
                    reason: "no host user D-Bus session".into(),
                },
                Some("no host user D-Bus session".into()),
            );
            return;
        };

        let conn = match connect_bus(addr).await {
            Ok(c) => c,
            Err(err) => {
                let msg = format!("cannot connect to host user bus: {err}");
                warn!(error = %err, "start secrets service failed");
                self.publish(self.idle_state(), Some(msg));
                return;
            }
        };
        let dbus = match DBusProxy::new(&conn).await {
            Ok(p) => p,
            Err(err) => {
                let msg = format!("D-Bus proxy failed: {err}");
                self.publish(self.idle_state(), Some(msg));
                return;
            }
        };

        // Never start a duplicate copy if anything already owns `org.freedesktop.secrets`.
        if let Some(existing) = get_name_owner(&dbus, SECRETS_BUS_NAME).await {
            let inner = self.inner.lock().await;
            if inner.hosted.as_ref().is_some_and(|h| h.owner == existing) {
                self.publish(SecretsServiceState::RunningHosted, None);
            } else {
                self.publish(SecretsServiceState::RunningExternal, None);
            }
            return;
        }

        let Some(daemon_bin) = self.config.daemon_bin.as_deref() else {
            let reason = "no supported secrets daemon (ksecretd or kwalletd6) installed".to_owned();
            self.publish(
                SecretsServiceState::Unavailable {
                    reason: reason.clone(),
                },
                Some(reason),
            );
            return;
        };

        {
            let mut inner = self.inner.lock().await;
            inner.starting = true;
            inner.hosted = None;
        }
        self.publish(SecretsServiceState::Starting, None);

        let result = self.spawn_and_wait(&dbus, addr, daemon_bin).await;

        let mut inner = self.inner.lock().await;
        inner.starting = false;
        match result {
            Ok(hosted) => {
                info!(
                    owner = %hosted.owner,
                    daemon = %daemon_bin.display(),
                    "started hosted secrets service on host user bus"
                );
                inner.hosted = Some(hosted);
                self.publish(SecretsServiceState::RunningHosted, None);
            }
            Err(err) => {
                warn!(error = %err, daemon = %daemon_bin.display(), "failed to start hosted secrets service");
                if get_name_owner(&dbus, SECRETS_BUS_NAME).await.is_some() {
                    self.publish(SecretsServiceState::RunningExternal, None);
                } else {
                    self.publish(self.idle_state(), Some(err));
                }
            }
        }
    }

    async fn spawn_and_wait(
        &self,
        dbus: &DBusProxy<'_>,
        user_bus_addr: &str,
        daemon_bin: &Path,
    ) -> Result<HostedWallet, String> {
        let mut owner_stream = dbus
            .receive_name_owner_changed_with_args(&[(0, SECRETS_BUS_NAME)])
            .await
            .map_err(|e| format!("failed to watch {SECRETS_BUS_NAME}: {e}"))?;

        // Re-check right after subscribing in case an external wallet raced us.
        if let Some(existing) = get_name_owner(dbus, SECRETS_BUS_NAME).await {
            return Err(format!(
                "another secrets service ({existing}) started concurrently"
            ));
        }

        let mut process = self.spawn_daemon(user_bus_addr, daemon_bin).await?;

        let deadline = tokio::time::Instant::now() + START_TIMEOUT;
        loop {
            if let Some(owner) = get_name_owner(dbus, SECRETS_BUS_NAME).await {
                return Ok(HostedWallet { owner, process });
            }
            if let HostedProcess::Child(ref mut child) = process {
                if let Ok(Some(status)) = child.try_wait() {
                    return Err(format!(
                        "{} exited before claiming {SECRETS_BUS_NAME} ({status})",
                        daemon_bin.display()
                    ));
                }
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                stop_process(
                    &mut process,
                    &self.config.host_runtime_dir,
                    Some(user_bus_addr),
                )
                .await;
                return Err(format!(
                    "{} did not claim {SECRETS_BUS_NAME} within {} s",
                    daemon_bin.display(),
                    START_TIMEOUT.as_secs()
                ));
            }
            let poll_wait = remaining.min(Duration::from_millis(150));
            if let Ok(Some(sig)) = tokio::time::timeout(poll_wait, owner_stream.next()).await {
                if let Ok(args) = sig.args() {
                    if args.name().as_str() == SECRETS_BUS_NAME {
                        if let Some(new_owner) = args.new_owner().as_ref() {
                            if !new_owner.is_empty() {
                                return Ok(HostedWallet {
                                    owner: new_owner.to_string(),
                                    process,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    async fn spawn_daemon(
        &self,
        user_bus_addr: &str,
        daemon_bin: &Path,
    ) -> Result<HostedProcess, String> {
        if self.config.use_systemd_run {
            match self.spawn_via_systemd_run(user_bus_addr, daemon_bin).await {
                Ok(unit) => return Ok(HostedProcess::SystemdUnit(unit)),
                Err(err) => {
                    debug!(
                        error = %err,
                        "systemd-run --user unavailable; spawning secrets daemon directly"
                    );
                }
            }
        }
        let child = self.spawn_direct(user_bus_addr, daemon_bin)?;
        Ok(HostedProcess::Child(child))
    }

    async fn spawn_via_systemd_run(
        &self,
        user_bus_addr: &str,
        daemon_bin: &Path,
    ) -> Result<String, String> {
        let seq = UNIT_SEQ.fetch_add(1, Ordering::Relaxed);
        let unit = format!("oriel-secrets-{}-{seq}.service", std::process::id());
        let mut cmd = Command::new("systemd-run");
        cmd.arg("--user")
            .arg(format!("--unit={unit}"))
            .arg("--collect")
            .arg("--quiet")
            .arg("--service-type=simple")
            .arg("--property=UnsetEnvironment=DISPLAY")
            .arg(format!("--setenv=DBUS_SESSION_BUS_ADDRESS={user_bus_addr}"))
            .arg(format!(
                "--setenv=XDG_RUNTIME_DIR={}",
                self.config.host_runtime_dir.display()
            ))
            .arg(format!(
                "--setenv=WAYLAND_DISPLAY={}",
                self.config.wayland_socket.display()
            ))
            .arg("--setenv=QT_QPA_PLATFORM=wayland")
            .arg("--")
            .arg(daemon_bin)
            .args(&self.config.daemon_args)
            // Reach the host user systemd instance, not Oriel's private session dir.
            .env("XDG_RUNTIME_DIR", &self.config.host_runtime_dir)
            .env("DBUS_SESSION_BUS_ADDRESS", user_bus_addr)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let out = cmd
            .output()
            .await
            .map_err(|e| format!("failed to run systemd-run: {e}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            return Err(format!("systemd-run failed ({}): {stderr}", out.status));
        }
        Ok(unit)
    }

    fn spawn_direct(&self, user_bus_addr: &str, daemon_bin: &Path) -> Result<Child, String> {
        let mut cmd = Command::new(daemon_bin);
        cmd.args(&self.config.daemon_args)
            .env("DBUS_SESSION_BUS_ADDRESS", user_bus_addr)
            .env("XDG_RUNTIME_DIR", &self.config.host_runtime_dir)
            .env("WAYLAND_DISPLAY", &self.config.wayland_socket)
            .env("QT_QPA_PLATFORM", "wayland")
            .env_remove("DISPLAY")
            .env_remove("XDG_SESSION_ID")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        cmd.spawn()
            .map_err(|e| format!("failed to spawn {}: {e}", daemon_bin.display()))
    }

    /// Lock all collections and stop the hosted secrets daemon, if Oriel owns it.
    pub async fn stop(&self) {
        self.stop_inner(false).await;
    }

    /// Server shutdown entry point: locks all collections and stops any hosted daemon before
    /// the Wayland compositor is torn down.
    pub async fn shutdown(&self) {
        self.stop_inner(true).await;
    }

    async fn stop_inner(&self, is_shutdown: bool) {
        let _op = self.op_lock.lock().await;

        let hosted = {
            let mut inner = self.inner.lock().await;
            inner.hosted.take()
        };
        let Some(mut hosted) = hosted else {
            return;
        };

        let Some(addr) = self.config.user_bus_address.as_deref() else {
            stop_process(&mut hosted.process, &self.config.host_runtime_dir, None).await;
            self.publish(self.idle_state(), None);
            return;
        };

        match connect_bus(addr).await {
            Ok(conn) => {
                let current_owner = match DBusProxy::new(&conn).await {
                    Ok(dbus) => get_name_owner(&dbus, SECRETS_BUS_NAME).await,
                    Err(_) => None,
                };
                if current_owner.as_deref() == Some(hosted.owner.as_str()) {
                    if let Err(err) = lock_all_collections(&conn).await {
                        warn!(
                            error = %err,
                            "failed to lock secrets collections before stopping hosted daemon"
                        );
                    }
                    stop_process(
                        &mut hosted.process,
                        &self.config.host_runtime_dir,
                        Some(addr),
                    )
                    .await;
                    info!(
                        owner = %hosted.owner,
                        shutdown = is_shutdown,
                        "locked collections and stopped hosted secrets service"
                    );
                } else {
                    debug!(
                        hosted_owner = %hosted.owner,
                        current_owner = ?current_owner,
                        "hosted secrets service already replaced or exited; leaving current owner alone"
                    );
                    reap_if_exited(&mut hosted.process);
                }

                let after = match DBusProxy::new(&conn).await {
                    Ok(dbus) => get_name_owner(&dbus, SECRETS_BUS_NAME).await,
                    Err(_) => None,
                };
                if after.is_some() {
                    self.publish(SecretsServiceState::RunningExternal, None);
                } else {
                    self.publish(self.idle_state(), None);
                }
            }
            Err(err) => {
                warn!(error = %err, "cannot connect to user bus to lock secrets collections");
                stop_process(
                    &mut hosted.process,
                    &self.config.host_runtime_dir,
                    Some(addr),
                )
                .await;
                self.publish(self.idle_state(), None);
            }
        }
    }
}

fn initial_state_without_bus(config: &WalletConfig) -> SecretsServiceState {
    if config.user_bus_address.is_none() {
        SecretsServiceState::Unavailable {
            reason: "no host user D-Bus session".into(),
        }
    } else if config.daemon_bin.is_none() {
        SecretsServiceState::Unavailable {
            reason: "no supported secrets daemon (ksecretd or kwalletd6) installed".into(),
        }
    } else {
        SecretsServiceState::Stopped
    }
}

async fn connect_bus(address: &str) -> zbus::Result<Connection> {
    zbus::connection::Builder::address(address)?.build().await
}

async fn get_name_owner(dbus: &DBusProxy<'_>, name: &str) -> Option<String> {
    let bus_name = BusName::try_from(name).ok()?;
    dbus.get_name_owner(bus_name)
        .await
        .ok()
        .map(|u| u.to_string())
        .filter(|s| !s.is_empty())
}

/// Call `org.freedesktop.Secret.Service.Lock` on every collection so `ksecretd` flushes
/// pending writes to disk before exit.
async fn lock_all_collections(conn: &Connection) -> Result<(), String> {
    tokio::time::timeout(LOCK_TIMEOUT, async {
        let reply = conn
            .call_method(
                Some(SECRETS_BUS_NAME),
                SECRETS_OBJECT_PATH,
                Some("org.freedesktop.DBus.Properties"),
                "Get",
                &(SECRETS_SERVICE_IFACE, "Collections"),
            )
            .await
            .map_err(|e| format!("Properties.Get(Collections) failed: {e}"))?;

        let val: OwnedValue = reply
            .body()
            .deserialize()
            .map_err(|e| format!("failed to decode Collections property: {e}"))?;
        let collections: Vec<OwnedObjectPath> = val
            .try_into()
            .map_err(|e| format!("Collections property was not an object-path array: {e}"))?;

        if collections.is_empty() {
            return Ok(());
        }
        let paths: Vec<ObjectPath<'_>> = collections.iter().map(|p| p.as_ref()).collect();
        let _ = conn
            .call_method(
                Some(SECRETS_BUS_NAME),
                SECRETS_OBJECT_PATH,
                Some(SECRETS_SERVICE_IFACE),
                "Lock",
                &(paths,),
            )
            .await
            .map_err(|e| format!("Secret.Service.Lock failed: {e}"))?;
        Ok(())
    })
    .await
    .map_err(|_| {
        format!(
            "locking secrets collections timed out after {} s",
            LOCK_TIMEOUT.as_secs()
        )
    })?
}

async fn stop_process(
    proc: &mut HostedProcess,
    host_runtime_dir: &Path,
    user_bus_addr: Option<&str>,
) {
    match proc {
        HostedProcess::SystemdUnit(unit) => {
            let mut cmd = Command::new("systemctl");
            cmd.args(["--user", "stop", unit.as_str()])
                // Reach the host user manager rather than Oriel's private session dir.
                .env("XDG_RUNTIME_DIR", host_runtime_dir)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            if let Some(addr) = user_bus_addr {
                cmd.env("DBUS_SESSION_BUS_ADDRESS", addr);
            }
            let _ = tokio::time::timeout(STOP_TIMEOUT, cmd.status()).await;
        }
        HostedProcess::Child(child) => {
            if let Some(pid) = child.id() {
                // SAFETY: `pid` belongs to our direct child process which has not been reaped yet.
                unsafe {
                    libc::kill(pid as libc::pid_t, libc::SIGTERM);
                }
            }
            match tokio::time::timeout(STOP_TIMEOUT, child.wait()).await {
                Ok(_) => {}
                Err(_) => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                }
            }
        }
    }
}

fn reap_if_exited(proc: &mut HostedProcess) {
    if let HostedProcess::Child(child) = proc {
        let _ = child.try_wait();
    }
}

/// Build the absolute Wayland socket path inside `session_runtime_dir`.
pub fn wayland_socket_path(session_runtime_dir: &Path, socket_name: &OsStr) -> PathBuf {
    session_runtime_dir.join(socket_name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead;
    use std::process::{Child as StdChild, Command as StdCommand};

    struct TestDir(PathBuf);
    impl TestDir {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(1);
            let dir = std::env::temp_dir().join(format!(
                "oriel-wallet-test-{label}-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct TestBus {
        address: String,
        child: StdChild,
        _dir: TestDir,
    }

    impl TestBus {
        fn start() -> Option<Self> {
            let dir = TestDir::new("bus");
            let conf = dir.path().join("bus.conf");
            let sock_dir = if dir.path().as_os_str().len() + 16 <= 107 {
                dir.path()
            } else {
                Path::new("/tmp")
            };
            let escaped_dir = sock_dir
                .display()
                .to_string()
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace(',', "%2C")
                .replace(';', "%3B");
            std::fs::write(
                &conf,
                format!(
                    r#"<!DOCTYPE busconfig PUBLIC "-//freedesktop//DTD D-Bus Bus Configuration 1.0//EN"
 "http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd">
<busconfig>
  <type>session</type>
  <listen>unix:tmpdir={escaped_dir}</listen>
  <policy context="default">
    <allow send_destination="*" eavesdrop="true"/>
    <allow eavesdrop="true"/>
    <allow own="*"/>
  </policy>
</busconfig>
"#
                ),
            )
            .ok()?;
            let mut child = StdCommand::new("dbus-daemon")
                .args(["--nofork", "--print-address=1", "--config-file"])
                .arg(&conf)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .ok()?;
            let Some(stdout) = child.stdout.take() else {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            };
            let mut reader = std::io::BufReader::new(stdout);
            let mut address = String::new();
            if reader.read_line(&mut address).is_err() {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            let address = address.trim().to_owned();
            if address.is_empty() {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            Some(Self {
                address,
                child,
                _dir: dir,
            })
        }
    }

    impl Drop for TestBus {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
            // SIGKILL prevents dbus-daemon from unlinking its socket when placed under /tmp.
            if let Some(path) = self
                .address
                .strip_prefix("unix:path=")
                .and_then(|s| s.split(',').next())
            {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    async fn wait_for_state(
        rx: &mut watch::Receiver<WalletSnapshot>,
        expected: SecretsServiceState,
    ) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            if rx.borrow().state == expected {
                return;
            }
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            assert!(
                !rem.is_zero(),
                "timed out waiting for state {expected:?}; current={:?}",
                *rx.borrow()
            );
            let _ = tokio::time::timeout(rem, rx.changed()).await;
        }
    }

    /// Writes a minimal Python fake `org.freedesktop.secrets` service that records its env,
    /// `Lock` calls, and SIGTERM to `log_file`. Uses `busctl`/pure-socket? Even simpler: uses
    /// `gi.repository.Gio` (GLib/GDBus, installed on Linux hosts) or skips if unavailable.
    fn write_fake_secrets_script(dir: &Path, log_file: &Path) -> Option<PathBuf> {
        let ok = StdCommand::new("python3")
            .args([
                "-c",
                "import gi; gi.require_version('Gio','2.0'); from gi.repository import Gio, GLib",
            ])
            .status()
            .ok()?
            .success();
        if !ok {
            return None;
        }
        let script = dir.join("fake-secrets.py");
        std::fs::write(
            &script,
            format!(
                r#"#!/usr/bin/env python3
import os, signal, sys
import gi
gi.require_version('Gio', '2.0')
from gi.repository import Gio, GLib

LOG = {log:?}
def log(msg):
    with open(LOG, 'a') as f:
        f.write(msg + '\n')
        f.flush()

log("ENV WAYLAND_DISPLAY=" + os.environ.get("WAYLAND_DISPLAY", "<unset>"))
log("ENV QT_QPA_PLATFORM=" + os.environ.get("QT_QPA_PLATFORM", "<unset>"))
log("ENV DISPLAY=" + os.environ.get("DISPLAY", "<unset>"))
log("ENV XDG_RUNTIME_DIR=" + os.environ.get("XDG_RUNTIME_DIR", "<unset>"))

XML = '''
<node>
  <interface name="org.freedesktop.Secret.Service">
    <method name="Lock">
      <arg type="ao" name="objects" direction="in"/>
      <arg type="ao" name="locked" direction="out"/>
      <arg type="o" name="Prompt" direction="out"/>
    </method>
    <property name="Collections" type="ao" access="read"/>
  </interface>
</node>
'''

loop = GLib.MainLoop()

def on_method_call(conn, sender, path, iface, method, params, inv):
    if method == "Lock":
        objs = params.unpack()[0]
        log("LOCK " + ",".join(objs))
        inv.return_value(GLib.Variant("(aoo)", (objs, "/")))

def on_get_prop(conn, sender, path, iface, prop):
    if prop == "Collections":
        return GLib.Variant("ao", ["/org/freedesktop/secrets/collection/default"])
    return None

conn = Gio.DBusConnection.new_for_address_sync(
    os.environ["DBUS_SESSION_BUS_ADDRESS"],
    Gio.DBusConnectionFlags.AUTHENTICATION_CLIENT | Gio.DBusConnectionFlags.MESSAGE_BUS_CONNECTION,
    None, None
)
node_info = Gio.DBusNodeInfo.new_for_xml(XML)
conn.register_object("/org/freedesktop/secrets", node_info.interfaces[0], on_method_call, on_get_prop, None)

def on_name_lost(conn, name):
    log("NAME_LOST")
    loop.quit()

Gio.bus_own_name_on_connection(
    conn,
    "org.freedesktop.secrets",
    Gio.BusNameOwnerFlags.ALLOW_REPLACEMENT,
    lambda c, n: log("NAME_ACQUIRED"),
    on_name_lost,
)

def on_sigterm(signum, frame):
    log("SIGTERM")
    GLib.idle_add(loop.quit)

signal.signal(signal.SIGTERM, on_sigterm)
loop.run()
log("EXITED")
"#,
                log = log_file.to_str()?
            ),
        )
        .ok()?;
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).ok()?;
        Some(script)
    }

    struct FakeSecretsIface;
    #[zbus::interface(name = "org.freedesktop.Secret.Service")]
    impl FakeSecretsIface {
        #[zbus(property)]
        fn collections(&self) -> Vec<OwnedObjectPath> {
            vec![OwnedObjectPath::try_from("/org/freedesktop/secrets/collection/default").unwrap()]
        }
        fn lock(&self, objects: Vec<OwnedObjectPath>) -> (Vec<OwnedObjectPath>, OwnedObjectPath) {
            (objects, OwnedObjectPath::try_from("/").unwrap())
        }
    }

    #[tokio::test]
    async fn unavailable_without_user_bus() {
        let mgr = WalletManager::start_manager(WalletConfig {
            user_bus_address: None,
            host_runtime_dir: PathBuf::from("/nonexistent"),
            wayland_socket: PathBuf::from("/nonexistent/wayland-1"),
            daemon_bin: None,
            daemon_args: Vec::new(),
            use_systemd_run: false,
        });
        assert!(matches!(
            mgr.snapshot().state,
            SecretsServiceState::Unavailable { .. }
        ));
    }

    #[tokio::test]
    async fn external_wallet_is_detected_and_not_replaced_or_stopped() {
        let Some(bus) = TestBus::start() else {
            return;
        };
        // Register an external secrets owner on the throwaway bus.
        let ext_conn = zbus::connection::Builder::address(bus.address.as_str())
            .unwrap()
            .name(SECRETS_BUS_NAME)
            .unwrap()
            .serve_at(SECRETS_OBJECT_PATH, FakeSecretsIface)
            .unwrap()
            .build()
            .await
            .unwrap();

        let dir = TestDir::new("ext");
        let mgr = WalletManager::start_manager(WalletConfig {
            user_bus_address: Some(bus.address.clone()),
            host_runtime_dir: dir.path().to_path_buf(),
            wayland_socket: dir.path().join("wayland-1"),
            daemon_bin: Some(PathBuf::from("/bin/false")),
            daemon_args: Vec::new(),
            use_systemd_run: false,
        });
        let mut rx = mgr.subscribe();
        wait_for_state(&mut rx, SecretsServiceState::RunningExternal).await;

        // `start()` must NOT spawn `/bin/false`, and `stop()` must NOT disturb `ext_conn`.
        mgr.start().await;
        assert_eq!(mgr.snapshot().state, SecretsServiceState::RunningExternal);
        mgr.stop().await;
        assert_eq!(mgr.snapshot().state, SecretsServiceState::RunningExternal);

        // Dropping the external owner transitions to `Stopped`.
        drop(ext_conn);
        wait_for_state(&mut rx, SecretsServiceState::Stopped).await;
    }

    #[tokio::test]
    async fn start_lock_and_stop_hosted_wallet_preserves_order_and_env() {
        let Some(bus) = TestBus::start() else {
            return;
        };
        let dir = TestDir::new("ext");
        let log_file = dir.path().join("fake-secrets.log");
        let Some(script) = write_fake_secrets_script(dir.path(), &log_file) else {
            return;
        };
        let wayland_sock = dir.path().join("session/wayland-7");

        let mgr = WalletManager::start_manager(WalletConfig {
            user_bus_address: Some(bus.address.clone()),
            host_runtime_dir: dir.path().to_path_buf(),
            wayland_socket: wayland_sock.clone(),
            daemon_bin: Some(script),
            daemon_args: Vec::new(),
            use_systemd_run: false,
        });
        let mut rx = mgr.subscribe();
        wait_for_state(&mut rx, SecretsServiceState::Stopped).await;

        mgr.start().await;
        assert_eq!(mgr.snapshot().state, SecretsServiceState::RunningHosted);
        assert_eq!(mgr.snapshot().error, None);

        mgr.shutdown().await;
        assert_eq!(mgr.snapshot().state, SecretsServiceState::Stopped);

        let log = std::fs::read_to_string(&log_file).unwrap();
        assert!(
            log.contains(&format!("ENV WAYLAND_DISPLAY={}", wayland_sock.display())),
            "unexpected log:\n{log}"
        );
        assert!(log.contains("ENV QT_QPA_PLATFORM=wayland"), "{log}");
        assert!(log.contains("ENV DISPLAY=<unset>"), "{log}");
        let lock_pos = log
            .find("LOCK /org/freedesktop/secrets/collection/default")
            .expect("Lock must be called before SIGTERM");
        let term_pos = log.find("SIGTERM").expect("SIGTERM must follow Lock");
        assert!(
            lock_pos < term_pos,
            "Lock must happen before SIGTERM:\n{log}"
        );
    }

    #[tokio::test]
    async fn handoff_to_external_owner_transfers_control() {
        let Some(bus) = TestBus::start() else {
            return;
        };
        let dir = TestDir::new("ext");
        let log_file = dir.path().join("fake-secrets.log");
        let Some(script) = write_fake_secrets_script(dir.path(), &log_file) else {
            return;
        };

        let mgr = WalletManager::start_manager(WalletConfig {
            user_bus_address: Some(bus.address.clone()),
            host_runtime_dir: dir.path().to_path_buf(),
            wayland_socket: dir.path().join("wayland-1"),
            daemon_bin: Some(script),
            daemon_args: Vec::new(),
            use_systemd_run: false,
        });
        let mut rx = mgr.subscribe();
        wait_for_state(&mut rx, SecretsServiceState::Stopped).await;

        mgr.start().await;
        assert_eq!(mgr.snapshot().state, SecretsServiceState::RunningHosted);

        // Simulate PAM login replacing our hosted daemon (`ReplaceExisting`).
        let replacer = zbus::connection::Builder::address(bus.address.as_str())
            .unwrap()
            .serve_at(SECRETS_OBJECT_PATH, FakeSecretsIface)
            .unwrap()
            .build()
            .await
            .unwrap();
        let dbus = DBusProxy::new(&replacer).await.unwrap();
        dbus.request_name(
            zbus::names::WellKnownName::try_from(SECRETS_BUS_NAME).unwrap(),
            zbus::fdo::RequestNameFlags::ReplaceExisting.into(),
        )
        .await
        .unwrap();

        wait_for_state(&mut rx, SecretsServiceState::RunningExternal).await;

        // Shutdown must NOT kill or lock the replacement wallet.
        mgr.shutdown().await;
        assert!(get_name_owner(&dbus, SECRETS_BUS_NAME).await.is_some());
        drop(replacer);
    }
}
