//! Discovery of attachable KWin Wayland sessions on the host.
//!
//! Scans both the user's host `$XDG_RUNTIME_DIR` (standard Plasma desktop session) and
//! `/proc` for nested `kwin_wayland` processes owned by the current UID (e.g. Steam Frame
//! desktop mode or nested Plasma sessions), verifying via a Wayland registry roundtrip
//! that each candidate actually offers `org_kde_plasma_window_management` and
//! `zkde_screencast_unstable_v1`.

use std::collections::HashSet;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use oriel_proto::{DiscoveredSession, SessionKind};
use tracing::debug;
use wayland_client::protocol::wl_registry;
use wayland_client::{Connection, Dispatch, QueueHandle};

use super::KwinAttachConfig;

/// Selector string for an isolated guest session.
pub const GUEST_SESSION_ID: &str = "guest";

/// Discover all sessions a client can pick on this host: attachable KWin sessions first,
/// followed by the isolated guest compositor session (`"guest"`).
///
/// `active_session_id` marks the matching entry `active = true` when a daemon is already
/// running for this user.
pub fn discover_sessions(
    host_runtime_dir: &Path,
    active_session_id: Option<&str>,
) -> Vec<DiscoveredSession> {
    let mut seen_sockets: HashSet<PathBuf> = HashSet::new();
    let mut sessions = Vec::new();

    for cand in collect_candidates(host_runtime_dir) {
        let canonical = std::fs::canonicalize(&cand.wayland_socket)
            .unwrap_or_else(|_| cand.wayland_socket.clone());
        if !seen_sockets.insert(canonical) {
            continue;
        }
        if !probe_kwin_attachable(&cand.wayland_socket) {
            continue;
        }
        let id = kwin_session_id(&cand.wayland_socket);
        let sock_name = cand
            .wayland_socket
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("wayland");
        let label = if cand.nested {
            format!("Nested KWin ({sock_name})")
        } else {
            format!("KDE Plasma ({sock_name})")
        };
        sessions.push(DiscoveredSession {
            active: active_session_id == Some(id.as_str()),
            id,
            kind: SessionKind::Kwin,
            label,
            wayland_socket: Some(cand.wayland_socket.display().to_string()),
            dbus_address: Some(cand.dbus_address),
        });
    }

    sessions.push(DiscoveredSession {
        id: GUEST_SESSION_ID.to_owned(),
        kind: SessionKind::Guest,
        label: "Isolated Oriel session".to_owned(),
        wayland_socket: None,
        dbus_address: None,
        active: active_session_id == Some(GUEST_SESSION_ID),
    });

    sessions
}

/// Stable session ID for a KWin Wayland socket path (`kwin:<abs-path>`).
pub fn kwin_session_id(wayland_socket: &Path) -> String {
    format!("kwin:{}", wayland_socket.display())
}

/// Parse a `--session` selector (`auto`, `guest`, `kwin`, or `kwin:<socket>`) against the
/// host's discovered sessions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedSession {
    Guest,
    Kwin {
        id: String,
        config: KwinAttachConfig,
    },
}

pub fn resolve_session_selector(
    host_runtime_dir: &Path,
    selector: &str,
    initial_command: Vec<String>,
) -> anyhow::Result<ResolvedSession> {
    let sel = selector.trim();
    if sel.eq_ignore_ascii_case("guest") {
        return Ok(ResolvedSession::Guest);
    }

    if sel.eq_ignore_ascii_case("auto") {
        let sessions = discover_sessions(host_runtime_dir, None);
        if let Some(first_kwin) = sessions.into_iter().find(|s| s.kind == SessionKind::Kwin) {
            let cfg = config_from_discovered(host_runtime_dir, &first_kwin, initial_command)?;
            return Ok(ResolvedSession::Kwin {
                id: first_kwin.id,
                config: cfg,
            });
        }
        return Ok(ResolvedSession::Guest);
    }

    if sel.eq_ignore_ascii_case("kwin") {
        let sessions = discover_sessions(host_runtime_dir, None);
        let first_kwin = sessions
            .into_iter()
            .find(|s| s.kind == SessionKind::Kwin)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "no attachable KWin Wayland session found (run `oriel-server sessions` to list available sessions)"
                )
            })?;
        let cfg = config_from_discovered(host_runtime_dir, &first_kwin, initial_command)?;
        return Ok(ResolvedSession::Kwin {
            id: first_kwin.id,
            config: cfg,
        });
    }

    if let Some(socket_spec) = sel.strip_prefix("kwin:") {
        // First check discovered sessions so we pick up a nested KWin's private D-Bus if any.
        let sessions = discover_sessions(host_runtime_dir, None);
        if let Some(found) = sessions.into_iter().find(|s| {
            s.kind == SessionKind::Kwin
                && (s.id == sel || s.wayland_socket.as_deref() == Some(socket_spec))
        }) {
            let cfg = config_from_discovered(host_runtime_dir, &found, initial_command)?;
            return Ok(ResolvedSession::Kwin {
                id: found.id,
                config: cfg,
            });
        }
        let cfg =
            KwinAttachConfig::discover(host_runtime_dir, Some(socket_spec), None, initial_command)?;
        let id = kwin_session_id(&cfg.wayland_socket);
        return Ok(ResolvedSession::Kwin { id, config: cfg });
    }

    anyhow::bail!(
        "invalid --session '{sel}': expected auto, guest, kwin, or kwin:<wayland-socket-path>"
    )
}

fn config_from_discovered(
    host_runtime_dir: &Path,
    session: &DiscoveredSession,
    initial_command: Vec<String>,
) -> anyhow::Result<KwinAttachConfig> {
    KwinAttachConfig::discover(
        host_runtime_dir,
        session.wayland_socket.as_deref(),
        session.dbus_address.as_deref(),
        initial_command,
    )
}

struct Candidate {
    wayland_socket: PathBuf,
    dbus_address: String,
    nested: bool,
}

fn collect_candidates(host_runtime_dir: &Path) -> Vec<Candidate> {
    let mut out = Vec::new();

    // 1. Standard Wayland sockets in host XDG_RUNTIME_DIR paired with the host user bus.
    if let Some(user_bus) = crate::dbus_forward::user_bus_address(host_runtime_dir) {
        if has_pipewire(host_runtime_dir, host_runtime_dir) {
            for sock in wayland_sockets_in(host_runtime_dir) {
                out.push(Candidate {
                    wayland_socket: sock,
                    dbus_address: user_bus.clone(),
                    nested: false,
                });
            }
        }
    }

    // 2. Nested `kwin_wayland` processes owned by our own UID (e.g. Frame desktop mode,
    //    Atrium XR, or nested test sessions).
    let my_uid = unsafe { libc::geteuid() };
    if let Ok(entries) = std::fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(pid_str) = name.to_str() else {
                continue;
            };
            if !pid_str.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let proc_dir = entry.path();
            let Ok(meta) = std::fs::metadata(&proc_dir) else {
                continue;
            };
            if meta.uid() != my_uid {
                continue;
            }
            let Ok(comm) = std::fs::read_to_string(proc_dir.join("comm")) else {
                continue;
            };
            if !comm.trim().starts_with("kwin_wayland") {
                continue;
            }
            if let Some(cand) = candidate_from_kwin_proc(&proc_dir, host_runtime_dir) {
                out.push(cand);
            }
        }
    }

    out
}

fn candidate_from_kwin_proc(proc_dir: &Path, host_runtime_dir: &Path) -> Option<Candidate> {
    let cmdline_bytes = std::fs::read(proc_dir.join("cmdline"))
        .ok()
        .unwrap_or_default();
    let args: Vec<&str> = cmdline_bytes
        .split(|&b| b == 0)
        .filter_map(|a| std::str::from_utf8(a).ok())
        .filter(|s| !s.is_empty())
        .collect();
    let explicit_socket = parse_kwin_socket_arg(&args);

    // `kwin_wayland` often carries `cap_sys_nice=ep`, making `/proc/<pid>/environ` unreadable
    // (non-dumpable). Walk ancestors only while they share the same `XDG_RUNTIME_DIR` (never
    // crossing out into an unrelated outer shell's D-Bus), and then check peer/child processes
    // sharing that exact runtime dir.
    let (mut runtime_dir, mut dbus_addr) = read_env_vars(proc_dir);
    if runtime_dir.is_none() || dbus_addr.is_none() {
        let mut cur = proc_dir.to_path_buf();
        for _ in 0..3 {
            let Some(ppid) = read_ppid(&cur) else {
                break;
            };
            if ppid <= 1 {
                break;
            }
            let parent_dir = PathBuf::from(format!("/proc/{ppid}"));
            let (p_rt, p_bus) = read_env_vars(&parent_dir);
            if let Some(ref rt) = runtime_dir {
                // Stop walking as soon as an ancestor belongs to a different runtime dir.
                if p_rt.as_ref() != Some(rt) {
                    break;
                }
            } else if p_rt.is_some() {
                runtime_dir = p_rt;
            }
            if dbus_addr.is_none() && p_bus.is_some() {
                dbus_addr = p_bus;
            }
            if runtime_dir.is_some() && dbus_addr.is_some() {
                break;
            }
            cur = parent_dir;
        }
    }

    let runtime_dir = runtime_dir.unwrap_or_else(|| host_runtime_dir.to_path_buf());
    if dbus_addr.is_none() {
        dbus_addr = find_dbus_for_runtime_dir(&runtime_dir);
    }
    let dbus_address = dbus_addr
        .or_else(|| crate::dbus_forward::user_bus_address(&runtime_dir))
        .or_else(|| crate::dbus_forward::user_bus_address(host_runtime_dir))?;
    if !has_pipewire(&runtime_dir, host_runtime_dir) {
        return None;
    }

    let wayland_socket = if let Some(sock) = explicit_socket {
        let p = PathBuf::from(sock);
        let full = if p.is_absolute() {
            p
        } else {
            runtime_dir.join(p)
        };
        is_unix_socket(&full).then_some(full)?
    } else {
        wayland_sockets_in(&runtime_dir).into_iter().next()?
    };

    let nested = runtime_dir != host_runtime_dir
        || args
            .iter()
            .any(|&a| a == "--virtual" || a == "--wayland-display" || a == "--socket");

    Some(Candidate {
        wayland_socket,
        dbus_address,
        nested,
    })
}

fn read_env_vars(proc_dir: &Path) -> (Option<PathBuf>, Option<String>) {
    let Ok(env_bytes) = std::fs::read(proc_dir.join("environ")) else {
        return (None, None);
    };
    let mut runtime_dir = None;
    let mut dbus_addr = None;
    for kv in env_bytes.split(|&b| b == 0) {
        if let Some(val) = kv.strip_prefix(b"XDG_RUNTIME_DIR=") {
            if let Ok(s) = std::str::from_utf8(val) {
                if !s.is_empty() {
                    runtime_dir = Some(PathBuf::from(s));
                }
            }
        } else if let Some(val) = kv.strip_prefix(b"DBUS_SESSION_BUS_ADDRESS=") {
            if let Ok(s) = std::str::from_utf8(val) {
                if !s.is_empty() {
                    dbus_addr = Some(s.to_owned());
                }
            }
        }
    }
    (runtime_dir, dbus_addr)
}

fn read_ppid(proc_dir: &Path) -> Option<u32> {
    let stat = std::fs::read_to_string(proc_dir.join("stat")).ok()?;
    // Fields after the last `)` are: state ppid ...
    let after_comm = stat.rsplit_once(')')?.1;
    let mut fields = after_comm.split_whitespace();
    let _state = fields.next()?;
    fields.next()?.parse().ok()
}

fn find_dbus_for_runtime_dir(target_runtime_dir: &Path) -> Option<String> {
    let my_uid = unsafe { libc::geteuid() };
    let entries = std::fs::read_dir("/proc").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid_str) = name.to_str() else {
            continue;
        };
        if !pid_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let proc_dir = entry.path();
        let Ok(meta) = std::fs::metadata(&proc_dir) else {
            continue;
        };
        if meta.uid() != my_uid {
            continue;
        }
        let (rt, bus) = read_env_vars(&proc_dir);
        if rt.as_deref() == Some(target_runtime_dir) {
            if let Some(addr) = bus {
                return Some(addr);
            }
        }
    }
    None
}

fn parse_kwin_socket_arg<'a>(args: &[&'a str]) -> Option<&'a str> {
    let mut iter = args.iter();
    while let Some(&arg) = iter.next() {
        if arg == "--socket" {
            return iter.next().copied();
        }
        if let Some(val) = arg.strip_prefix("--socket=") {
            if !val.is_empty() {
                return Some(val);
            }
        }
    }
    None
}

fn wayland_sockets_in(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut socks: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                return false;
            };
            name.starts_with("wayland-") && !name.ends_with(".lock") && is_unix_socket(p)
        })
        .collect();
    socks.sort();
    socks
}

fn has_pipewire(runtime_dir: &Path, host_runtime_dir: &Path) -> bool {
    is_unix_socket(&runtime_dir.join("pipewire-0"))
        || is_unix_socket(&host_runtime_dir.join("pipewire-0"))
}

fn is_unix_socket(path: &Path) -> bool {
    std::fs::metadata(path)
        .map(|m| m.file_type().is_socket())
        .unwrap_or(false)
}

#[derive(Default)]
struct ProbeState {
    has_window_mgmt: bool,
    has_screencast: bool,
}

impl Dispatch<wl_registry::WlRegistry, ()> for ProbeState {
    fn event(
        state: &mut Self,
        _: &wl_registry::WlRegistry,
        ev: wl_registry::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global { interface, .. } = ev {
            match interface.as_str() {
                "org_kde_plasma_window_management" => state.has_window_mgmt = true,
                "zkde_screencast_unstable_v1" => state.has_screencast = true,
                _ => {}
            }
        }
    }
}

/// Quick Wayland registry roundtrip verifying that `socket_path` is a responsive KWin
/// offering both `org_kde_plasma_window_management` and `zkde_screencast_unstable_v1`.
pub fn probe_kwin_attachable(socket_path: &Path) -> bool {
    let Ok(stream) = UnixStream::connect(socket_path) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(400)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(400)));
    let Ok(conn) = Connection::from_socket(stream) else {
        return false;
    };
    let mut queue = conn.new_event_queue();
    let qh = queue.handle();
    let _reg = conn.display().get_registry(&qh, ());
    let mut state = ProbeState::default();
    if let Err(err) = queue.roundtrip(&mut state) {
        debug!(socket = %socket_path.display(), error = %err, "Wayland probe roundtrip failed");
        return false;
    }
    state.has_window_mgmt && state.has_screencast
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_kwin_socket_args() {
        assert_eq!(
            parse_kwin_socket_arg(&["kwin_wayland", "--virtual", "--socket", "rw-spike"]),
            Some("rw-spike")
        );
        assert_eq!(
            parse_kwin_socket_arg(&["kwin_wayland", "--socket=wayland-2"]),
            Some("wayland-2")
        );
        assert_eq!(parse_kwin_socket_arg(&["kwin_wayland", "--virtual"]), None);
    }

    #[test]
    fn discover_always_includes_guest_and_marks_active() {
        let dir = std::env::temp_dir().join(format!("oriel-disc-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let list = discover_sessions(&dir, Some(GUEST_SESSION_ID));
        let guest = list.iter().find(|s| s.id == GUEST_SESSION_ID).unwrap();
        assert_eq!(guest.kind, SessionKind::Guest);
        assert!(guest.active);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_guest_selector_always_returns_guest() {
        let dir = std::env::temp_dir();
        let res = resolve_session_selector(&dir, "guest", Vec::new()).unwrap();
        assert!(matches!(res, ResolvedSession::Guest));
    }

    #[test]
    fn resolve_invalid_selector_errors() {
        let dir = std::env::temp_dir();
        assert!(resolve_session_selector(&dir, "bogus", Vec::new()).is_err());
    }
}
