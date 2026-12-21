//! QUIC server transport and ephemeral TLS/token authentication.

use std::collections::{HashMap, HashSet, VecDeque};
use std::net::{IpAddr, SocketAddr};
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use oriel_proto::selection::ReceivedClipboard;
use oriel_proto::xfer::{self, FileOffer, OfferSlot, XferOwner};
use oriel_proto::xfer_fuse::XferMount;
use oriel_proto::{
    read_audio_packet, read_bidi_stream_header, read_control_message, read_control_message_max,
    read_protocol_preamble, read_stream_header, write_audio_packet, write_control_message,
    write_stream_header, AudioPacketHeader, BidiStreamHeader, ClientRole, ControlMessage,
    FrameRect, LaunchState, PeerProtocol, PortRange, StreamHeader, VideoCodec, VideoFrameHeader,
    WindowId, CLOSE_CODE_PROTOCOL_MISMATCH, CLOSE_CODE_SUPERSEDED, MAX_AUTH_FRAME_BYTES,
    MAX_VIDEO_FRAME_BYTES, PROTOCOL_VERSION, PTY_LAUNCH_ID_BASE,
};
use quinn::{Endpoint, ServerConfig, TransportConfig, VarInt};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use tokio::sync::{broadcast, mpsc, oneshot, watch, Notify};
use tracing::{debug, info, warn};

use crate::audio::{start_per_app_playback_capture, AudioMicInjector};
use crate::compositor::{CompositorCommand, CompositorEvent, CompositorHandle, SelectionFetcher};
use crate::damage::FrameDamage;
use crate::media::WindowVideoEncoder;

/// A single-use session token waiting to be used.
#[derive(Debug, Clone)]
pub struct TokenGrant {
    pub expires: Instant,
    /// SHA-256 hex fingerprint of the client certificate the token is bound to. A bound token
    /// is only accepted from a connection that presented that certificate, so it is useless
    /// to anyone who learns it without also holding the client's private key.
    pub client_fp: Option<String>,
}

/// Single-use session tokens waiting to be used, by token.
pub type TokenMap = Arc<Mutex<HashMap<String, TokenGrant>>>;

/// Holds the ephemeral TLS certificate fingerprint and single-use expiring session tokens.
pub struct EphemeralCredentials {
    pub server_config: ServerConfig,
    pub cert_sha256_hex: String,
    pub valid_tokens: TokenMap,
}

impl EphemeralCredentials {
    /// Add a newly minted single-use session token with the given TTL, optionally bound to
    /// a client certificate fingerprint.
    pub fn add_token(&self, token: String, ttl: Duration, client_fp: Option<String>) {
        let now = Instant::now();
        if let Ok(mut map) = self.valid_tokens.lock() {
            map.retain(|_, grant| grant.expires > now);
            map.insert(
                token,
                TokenGrant {
                    expires: now + ttl,
                    client_fp: client_fp.map(|fp| fp.to_ascii_lowercase()),
                },
            );
        }
    }
}

/// Consume a single-use session token, returning `true` only if it existed, was not expired,
/// and, when bound to a client certificate, `presented_fp` is that certificate's fingerprint.
/// A token presented with the wrong certificate stays valid, so whoever tried it cannot keep
/// the client it was minted for from using it.
fn consume_token(
    valid_tokens: &Mutex<HashMap<String, TokenGrant>>,
    token: &str,
    presented_fp: Option<&str>,
) -> bool {
    let now = Instant::now();
    let Ok(mut map) = valid_tokens.lock() else {
        return false;
    };
    map.retain(|_, grant| grant.expires > now);
    let Some(grant) = map.get(token) else {
        return false;
    };
    if let Some(bound) = &grant.client_fp {
        if presented_fp != Some(bound.as_str()) {
            return false;
        }
    }
    map.remove(token);
    true
}

/// Asks every client for a certificate without requiring one, and accepts any certificate
/// whose handshake signature checks out: it is the client's proof that it holds the key
/// whose fingerprint a token may be bound to. Which certificates are acceptable is decided
/// per token by [`consume_token`], not here.
#[derive(Debug)]
struct AnyClientCertVerifier {
    supported: rustls::crypto::WebPkiSupportedAlgorithms,
}

impl rustls::server::danger::ClientCertVerifier for AnyClientCertVerifier {
    fn client_auth_mandatory(&self) -> bool {
        false
    }

    fn root_hint_subjects(&self) -> &[rustls::DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::server::danger::ClientCertVerified, rustls::Error> {
        Ok(rustls::server::danger::ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(message, cert, dss, &self.supported)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.supported)
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.supported.supported_schemes()
    }
}

/// SHA-256 hex fingerprint of the certificate the peer of `conn` presented, if any.
fn peer_cert_fingerprint(conn: &quinn::Connection) -> Option<String> {
    let identity = conn.peer_identity()?;
    let certs = identity.downcast::<Vec<CertificateDer<'static>>>().ok()?;
    certs
        .first()
        .map(|cert| hex_encode(&sha256_bytes(cert.as_ref())))
}

/// Generate a self-signed TLS 1.3 certificate and ephemeral session token.
pub fn generate_ephemeral_credentials(
    initial_token: String,
    initial_ttl: Duration,
) -> Result<EphemeralCredentials> {
    let cert = rcgen::generate_simple_self_signed(vec!["oriel.local".to_string()])
        .context("failed to generate self-signed TLS certificate")?;
    let cert_der = CertificateDer::from(cert.cert);
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(cert.signing_key.serialize_der()));

    let digest = sha256_bytes(cert_der.as_ref());
    let cert_sha256_hex = hex_encode(&digest);

    let client_verifier = Arc::new(AnyClientCertVerifier {
        supported: rustls::crypto::ring::default_provider().signature_verification_algorithms,
    });
    let mut rustls_config = rustls::ServerConfig::builder()
        .with_client_cert_verifier(client_verifier)
        .with_single_cert(vec![cert_der], key_der)
        .context("failed to build rustls ServerConfig")?;
    rustls_config.alpn_protocols = vec![b"oriel/1".to_vec()];

    let quic_crypto = quinn::crypto::rustls::QuicServerConfig::try_from(rustls_config)
        .context("failed to create QUIC server crypto config")?;
    let mut server_config = ServerConfig::with_crypto(Arc::new(quic_crypto));
    let mut transport = TransportConfig::default();
    transport.congestion_controller_factory(Arc::new(quinn::congestion::BbrConfig::default()));
    transport.keep_alive_interval(Some(Duration::from_secs(3)));
    if let Ok(idle) = Duration::from_secs(10).try_into() {
        transport.max_idle_timeout(Some(idle));
    }
    // Raised once the peer authenticates (see `handle_connection`).
    transport.receive_window(PRE_AUTH_RECEIVE_WINDOW.into());
    // Keep QUIC's connection-wide send_window generous (4 MiB) so video frames (bounded
    // by `MAX_IN_FLIGHT_FRAMES`) never block priority-100 Opus audio or priority-50 control
    // writes from entering Quinn's strict-priority packet scheduler.
    transport.send_window(4 * 1024 * 1024);
    transport.datagram_receive_buffer_size(Some(256 * 1024));
    transport.datagram_send_buffer_size(64 * 1024);
    transport.max_concurrent_bidi_streams(PRE_AUTH_BIDI_STREAMS.into());
    transport.max_concurrent_uni_streams(0u32.into());
    server_config.transport_config(Arc::new(transport));

    let mut tokens = HashMap::new();
    tokens.insert(
        initial_token,
        TokenGrant {
            expires: Instant::now() + initial_ttl,
            client_fp: None,
        },
    );

    Ok(EphemeralCredentials {
        server_config,
        cert_sha256_hex,
        valid_tokens: Arc::new(Mutex::new(tokens)),
    })
}

/// Where the QUIC server listens: an IP, and either a port range or (`None`) any free port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ListenSpec {
    pub ip: IpAddr,
    pub ports: Option<PortRange>,
}

impl std::fmt::Display for ListenSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (self.ip, self.ports) {
            (IpAddr::V4(ip), None) => write!(f, "{ip}"),
            (IpAddr::V6(ip), None) => write!(f, "[{ip}]"),
            (IpAddr::V4(ip), Some(ports)) => write!(f, "{ip}:{ports}"),
            (IpAddr::V6(ip), Some(ports)) => write!(f, "[{ip}]:{ports}"),
        }
    }
}

/// Parses `IP`, `IP:PORT` or `IP:START-END` (IPv6 in brackets when a port follows, e.g.
/// `[::]:7443`). Port `0` means any free port, like leaving the port out.
impl std::str::FromStr for ListenSpec {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let s = s.trim();
        if let Ok(ip) = s.parse::<IpAddr>() {
            return Ok(Self { ip, ports: None });
        }
        let (ip, ports) = if let Some(rest) = s.strip_prefix('[') {
            let (ip, rest) = rest
                .split_once(']')
                .with_context(|| format!("'{s}': missing ']' after the IPv6 address"))?;
            match rest {
                "" => (ip, None),
                _ => {
                    let ports = rest.strip_prefix(':').with_context(|| {
                        format!("'{s}': expected ':' and a port after the IPv6 address")
                    })?;
                    (ip, Some(ports))
                }
            }
        } else {
            let (ip, ports) = s
                .rsplit_once(':')
                .with_context(|| format!("'{s}' is not an IP address, IP:PORT or IP:START-END"))?;
            (ip, Some(ports))
        };
        let ip: IpAddr = ip
            .parse()
            .with_context(|| format!("'{ip}' is not an IP address"))?;
        let ports = match ports.map(str::trim) {
            None | Some("0") => None,
            Some(ports) => Some(
                ports
                    .parse::<PortRange>()
                    .with_context(|| format!("invalid port or port range '{ports}'"))?,
            ),
        };
        Ok(Self { ip, ports })
    }
}

/// Bind the QUIC endpoint. Without a port range the OS picks any free port; with one, the
/// first free port in it is used, and binding fails if none is.
pub fn bind_endpoint(server_config: ServerConfig, listen: ListenSpec) -> Result<Endpoint> {
    let bind_addr = |cfg: ServerConfig, addr: SocketAddr| -> std::io::Result<Endpoint> {
        let socket = oriel_proto::bind_quic_udp_socket(addr)?;
        Endpoint::new(
            quinn::EndpointConfig::default(),
            Some(cfg),
            socket,
            Arc::new(quinn::TokioRuntime),
        )
    };
    let Some(range) = listen.ports else {
        let addr = SocketAddr::new(listen.ip, 0);
        return bind_addr(server_config, addr)
            .with_context(|| format!("failed to bind a UDP port on {}", listen.ip));
    };
    for port in range.ports() {
        let addr = SocketAddr::new(listen.ip, port);
        match bind_addr(server_config.clone(), addr) {
            Ok(endpoint) => return Ok(endpoint),
            Err(err) if err.kind() == std::io::ErrorKind::AddrInUse => continue,
            Err(err) => {
                return Err(err).with_context(|| format!("failed to bind UDP {addr}"));
            }
        }
    }
    if range.start() == range.end() {
        anyhow::bail!("UDP port {range} on {} is already in use", listen.ip)
    }
    anyhow::bail!(
        "every UDP port in {range} on {} is already in use",
        listen.ip
    )
}

/// How long a newly authenticated display client waits for the client it replaces to tear
/// down (release input, stop its audio bridge) before starting anyway.
const TAKEOVER_TEARDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Limits on peers that have not authenticated yet.
#[derive(Debug, Clone, Copy)]
pub struct AuthLimits {
    /// How long a peer has, from accepting its connection, to finish the QUIC handshake,
    /// open the control stream and send its preamble and `AuthRequest`. Keep-alives would
    /// otherwise hold an idle unauthenticated connection open forever.
    pub timeout: Duration,
    /// Most connections that may be waiting to authenticate at once, so unauthenticated
    /// peers cannot pile up connections (and their buffers) without limit; a new one
    /// evicts the oldest. Once half are taken, peers must also prove they own their source
    /// address (a QUIC Retry), so packets with forged sources cannot fill the rest.
    pub max_pending: usize,
    /// Most of those that may come from one source (an IPv4 address or an IPv6 /64); more
    /// are refused. Only the first from a source is admitted without a Retry, so forged
    /// packets cannot use up another address's share.
    pub max_pending_per_source: usize,
}

impl Default for AuthLimits {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(10),
            max_pending: 32,
            max_pending_per_source: 8,
        }
    }
}

/// Flow control for a connection until it authenticates: room for the control stream
/// and its `AuthRequest` only, so an unauthenticated peer cannot make the server buffer
/// data on streams it never reads.
const PRE_AUTH_RECEIVE_WINDOW: u32 = 64 * 1024;
const PRE_AUTH_BIDI_STREAMS: u32 = 1;
/// What authenticated connections get: quinn's defaults.
const RECEIVE_WINDOW: VarInt = VarInt::MAX;
const MAX_STREAMS: u32 = 100;

/// Where an unauthenticated connection comes from, for [`AuthLimits::max_pending_per_source`].
/// An IPv6 host usually has a whole /64 to pick addresses from.
fn auth_source(addr: SocketAddr) -> IpAddr {
    match addr.ip().to_canonical() {
        IpAddr::V6(ip) => {
            let prefix = u128::from(ip) & !((1u128 << 64) - 1);
            IpAddr::V6(prefix.into())
        }
        v4 => v4,
    }
}

/// Connections waiting to authenticate, oldest first, and how many come from each source.
#[derive(Default)]
struct PendingCounts {
    next_id: u64,
    entries: std::collections::BTreeMap<u64, PendingEntry>,
    by_source: HashMap<IpAddr, usize>,
}

struct PendingEntry {
    source: IpAddr,
    /// Dropped to evict the connection (see [`PendingAuth::evicted`]).
    _evict: tokio::sync::oneshot::Sender<()>,
}

impl PendingCounts {
    /// Forget entry `id`; it no longer counts against any limit.
    fn remove(&mut self, id: u64) -> Option<PendingEntry> {
        let entry = self.entries.remove(&id)?;
        if let Some(n) = self.by_source.get_mut(&entry.source) {
            *n -= 1;
            if *n == 0 {
                self.by_source.remove(&entry.source);
            }
        }
        Some(entry)
    }
}

/// What to do with a new connection, from [`PendingAuth::admit`].
enum Admission {
    Admit(PendingAuth),
    /// Ask the peer to prove its address first.
    Retry,
    Refuse,
}

/// Counts a connection as waiting to authenticate until dropped.
struct PendingAuth {
    counts: Arc<std::sync::Mutex<PendingCounts>>,
    id: u64,
    evicted: Option<tokio::sync::oneshot::Receiver<()>>,
}

impl PendingAuth {
    /// When all slots are taken, the oldest connection is evicted to make room: an honest
    /// client authenticates within a round trip or two, so keeping it out would take a
    /// stream of new handshakes rather than a few slow ones.
    fn admit(
        counts: &Arc<std::sync::Mutex<PendingCounts>>,
        limits: &AuthLimits,
        incoming: &quinn::Incoming,
    ) -> Admission {
        let source = auth_source(incoming.remote_address());
        let mut c = counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let from_source = c.by_source.get(&source).copied().unwrap_or(0);
        // Without a Retry, the source address may be forged: such a peer could otherwise
        // use up another address's share, or fill the slots without being reachable.
        if !incoming.remote_address_validated()
            && (from_source > 0 || c.entries.len() >= limits.max_pending / 2)
        {
            return Admission::Retry;
        }
        if from_source >= limits.max_pending_per_source {
            return Admission::Refuse;
        }
        while c.entries.len() >= limits.max_pending.max(1) {
            // The oldest of the sources holding the most, so that one source cannot push
            // out an honest client from another, and many sources holding one each are
            // evicted oldest first.
            let Some(&most) = c.by_source.values().max() else {
                break;
            };
            let Some(oldest) = c
                .entries
                .iter()
                .find_map(|(&id, e)| (c.by_source.get(&e.source) == Some(&most)).then_some(id))
            else {
                break;
            };
            c.remove(oldest);
        }
        let id = c.next_id;
        c.next_id += 1;
        let (evict, evicted) = tokio::sync::oneshot::channel();
        c.entries.insert(
            id,
            PendingEntry {
                source,
                _evict: evict,
            },
        );
        *c.by_source.entry(source).or_default() += 1;
        Admission::Admit(Self {
            counts: Arc::clone(counts),
            id,
            evicted: Some(evicted),
        })
    }

    /// Resolves when the connection is evicted to make room for a newer one.
    fn evicted(&mut self) -> impl std::future::Future<Output = ()> + use<> {
        let rx = self.evicted.take();
        async move {
            match rx {
                Some(rx) => {
                    let _ = rx.await;
                }
                None => std::future::pending().await,
            }
        }
    }
}

impl Drop for PendingAuth {
    fn drop(&mut self) {
        self.counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(self.id);
    }
}

/// Event carried over the server's bounded broadcast ring buffer.
///
/// Frames are stored indirectly in a per-window slot so the 256-entry ring buffer
/// never pins superseded, consumed, closed, or disconnected GPU/CPU framebuffers.
#[derive(Clone, Debug)]
enum BusEvent {
    Event(CompositorEvent),
    Frame(Arc<std::sync::Mutex<Option<CompositorEvent>>>),
}

type FrameKey = (bool, WindowId);
type FrameSlot = Arc<std::sync::Mutex<Option<CompositorEvent>>>;

/// Broadcast hub that keeps control events ordered in a bounded ring buffer while
/// coalescing unread window/popup frames to at most one latest frame per window.
struct EventBus {
    tx: broadcast::Sender<BusEvent>,
    pending_frames: std::sync::Mutex<HashMap<FrameKey, FrameSlot>>,
}

impl EventBus {
    fn new(capacity: usize) -> Arc<Self> {
        let (tx, _) = broadcast::channel(capacity);
        Arc::new(Self {
            tx,
            pending_frames: std::sync::Mutex::new(HashMap::new()),
        })
    }

    fn subscribe(self: &Arc<Self>) -> EventSubscription {
        EventSubscription {
            rx: Some(self.tx.subscribe()),
            bus: Arc::clone(self),
        }
    }

    fn clear_pending_if_idle(&self) {
        if self.tx.receiver_count() != 0 {
            return;
        }
        let slots: Vec<FrameSlot> = self
            .pending_frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain()
            .map(|(_, slot)| slot)
            .collect();
        for slot in slots {
            let _ = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
    }

    fn prune_orphaned_frames(&self) {
        let evicted: Vec<FrameSlot> = {
            let mut map = self
                .pending_frames
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut evicted = Vec::new();
            map.retain(|_, slot| {
                // `strong_count == 1` means neither the broadcast ring buffer nor a
                // subscriber holds this slot (it was evicted during `RecvError::Lagged`).
                if Arc::strong_count(slot) == 1 {
                    evicted.push(Arc::clone(slot));
                    false
                } else {
                    true
                }
            });
            evicted
        };
        for slot in evicted {
            let _ = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
    }

    fn publish(&self, ev: CompositorEvent) {
        let frame_key = match &ev {
            CompositorEvent::FrameCommitted { window_id, .. } => Some((false, *window_id)),
            CompositorEvent::PopupFrame { window_id, .. } => Some((true, *window_id)),
            _ => None,
        };
        if let Some(key) = frame_key {
            if self.tx.receiver_count() == 0 {
                self.clear_pending_if_idle();
                return;
            }
            let (new_slot, evicted_orphan) = {
                let mut map = self
                    .pending_frames
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let mut replaced_old = None;
                if let Some(existing) = map.get(&key) {
                    // Only coalesce in place when the slot is still reachable by a subscriber.
                    if Arc::strong_count(existing) > 1 {
                        let mut guard = existing.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(old) = guard.take() {
                            // Subscriber hasn't read the previous frame yet: coalesce in place
                            // and drop the old VRAM/CPU buffer after releasing all locks.
                            *guard = Some(merge_superseded_frame(&old, ev));
                            replaced_old = Some(old);
                            drop(guard);
                            drop(map);
                            drop(replaced_old);
                            return;
                        }
                    }
                }
                let _ = replaced_old;
                let slot = Arc::new(std::sync::Mutex::new(Some(ev)));
                let evicted = map.insert(key, Arc::clone(&slot));
                (slot, evicted)
            };
            if let Some(old) = evicted_orphan {
                let _ = old.lock().unwrap_or_else(|e| e.into_inner()).take();
            }
            if self.tx.send(BusEvent::Frame(new_slot)).is_err() {
                self.clear_pending_if_idle();
            }
            return;
        }

        if let CompositorEvent::WindowClosed { window_id } = &ev {
            let removed_slots: Vec<FrameSlot> = {
                let mut map = self
                    .pending_frames
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                [false, true]
                    .into_iter()
                    .filter_map(|is_popup| map.remove(&(is_popup, *window_id)))
                    .collect()
            };
            for slot in removed_slots {
                let _ = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            }
        }
        let _ = self.tx.send(BusEvent::Event(ev));
    }
}

struct EventSubscription {
    rx: Option<broadcast::Receiver<BusEvent>>,
    bus: Arc<EventBus>,
}

impl EventSubscription {
    async fn recv(&mut self) -> std::result::Result<CompositorEvent, broadcast::error::RecvError> {
        let Some(rx) = self.rx.as_mut() else {
            return Err(broadcast::error::RecvError::Closed);
        };
        loop {
            match rx.recv().await? {
                BusEvent::Event(ev) => return Ok(ev),
                BusEvent::Frame(slot) => {
                    if let Some(ev) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                        return Ok(ev);
                    }
                }
            }
        }
    }
}

impl Drop for EventSubscription {
    fn drop(&mut self) {
        // Release the receiver before checking `receiver_count() == 0`.
        drop(self.rx.take());
        self.bus.clear_pending_if_idle();
    }
}

fn merge_superseded_frame(old: &CompositorEvent, mut new: CompositorEvent) -> CompositorEvent {
    if let (
        CompositorEvent::FrameCommitted {
            width: old_w,
            height: old_h,
            damage: old_damage,
            ..
        },
        CompositorEvent::FrameCommitted {
            width: new_w,
            height: new_h,
            damage: new_damage,
            ..
        },
    ) = (old, &mut new)
    {
        if (*old_w, *old_h) == (*new_w, *new_h) {
            let mut merged = old_damage.clone();
            merged.merge(std::mem::take(new_damage));
            *new_damage = merged;
        } else {
            *new_damage = FrameDamage::Full;
        }
    }
    new
}

/// State shared by every connection to this server.
struct Shared {
    valid_tokens: TokenMap,
    /// Connections that have not authenticated yet (see [`PendingAuth`]).
    pending_auth: Arc<std::sync::Mutex<PendingCounts>>,
    auth_limits: AuthLimits,
    cmd_tx: calloop::channel::Sender<CompositorCommand>,
    events: Arc<EventBus>,
    pty_mgr: Arc<crate::pty::PtyManager>,
    display: Arc<Mutex<DisplaySlot>>,
    /// Files this server offered on the clipboard, served to the display client.
    xfer_owner: Arc<XferOwner>,
    /// Where files offered by the display client are presented; `None` without FUSE.
    xfer_mount: Option<Arc<XferMount>>,
    /// The session's latest clipboard offer, for display clients that connect later.
    clipboard_offer: Arc<std::sync::Mutex<Option<ControlMessage>>>,
    /// Optional Oriel-hosted secrets daemon on the host user bus.
    wallet: Arc<crate::wallet::WalletManager>,
    /// GUI windows currently detached from the display client; remembered across
    /// disconnects/reconnects until reattached or closed.
    detached_windows: Arc<std::sync::Mutex<HashSet<WindowId>>>,
}

/// Handle incoming authenticated client sessions on an endpoint from [`bind_endpoint`].
pub async fn run_server(
    endpoint: Endpoint,
    creds: EphemeralCredentials,
    comp_handle: CompositorHandle,
    event_rx: mpsc::UnboundedReceiver<CompositorEvent>,
    xfer_mount: Option<Arc<XferMount>>,
    wallet: Arc<crate::wallet::WalletManager>,
) -> Result<()> {
    run_server_with_limits(
        endpoint,
        creds,
        comp_handle,
        event_rx,
        xfer_mount,
        wallet,
        AuthLimits::default(),
    )
    .await
}

/// [`run_server`] with the given limits on unauthenticated peers.
pub async fn run_server_with_limits(
    endpoint: Endpoint,
    creds: EphemeralCredentials,
    comp_handle: CompositorHandle,
    mut event_rx: mpsc::UnboundedReceiver<CompositorEvent>,
    xfer_mount: Option<Arc<XferMount>>,
    wallet: Arc<crate::wallet::WalletManager>,
    auth_limits: AuthLimits,
) -> Result<()> {
    let actual_addr = endpoint
        .local_addr()
        .context("failed to read the bound QUIC address")?;

    // The connect URI carries a session token, so it is never written to the
    // server's own output; `oriel-server attach` mints one on request.
    info!(%actual_addr, cert_sha256 = %creds.cert_sha256_hex, "Oriel server listening");

    let event_bus = EventBus::new(256);
    let bus_for_drain = Arc::clone(&event_bus);
    let (pty_event_tx, mut pty_event_rx) = mpsc::unbounded_channel::<CompositorEvent>();
    tokio::spawn(async move {
        let mut comp_open = true;
        let mut pty_open = true;
        while comp_open || pty_open {
            tokio::select! {
                ev = event_rx.recv(), if comp_open => match ev {
                    Some(ev) => bus_for_drain.publish(ev),
                    None => comp_open = false,
                },
                ev = pty_event_rx.recv(), if pty_open => match ev {
                    Some(ev) => bus_for_drain.publish(ev),
                    None => pty_open = false,
                },
            }
        }
    });

    let shared = Arc::new(Shared {
        valid_tokens: Arc::clone(&creds.valid_tokens),
        pending_auth: Arc::default(),
        auth_limits,
        cmd_tx: comp_handle.cmd_tx.clone(),
        pty_mgr: crate::pty::PtyManager::new(pty_event_tx),
        events: event_bus,
        display: Arc::new(Mutex::new(DisplaySlot::default())),
        xfer_owner: Arc::new(XferOwner::new()),
        clipboard_offer: Arc::default(),
        xfer_mount,
        wallet,
        detached_windows: Arc::default(),
    });
    while let Some(incoming) = endpoint.accept().await {
        let pending = match PendingAuth::admit(&shared.pending_auth, &shared.auth_limits, &incoming)
        {
            Admission::Admit(pending) => pending,
            Admission::Retry => {
                // Validated means it answered a Retry already, so this always succeeds.
                let _ = incoming.retry();
                continue;
            }
            Admission::Refuse => {
                debug!(remote = %incoming.remote_address(), "too many unauthenticated connections from this source; refusing");
                incoming.refuse();
                continue;
            }
        };
        let shared = Arc::clone(&shared);
        tokio::spawn(async move {
            if let Err(err) = handle_connection(incoming, pending, shared).await {
                warn!(error = %err, "client connection ended with error");
            }
        });
    }

    Ok(())
}

/// A connection that has authenticated, from [`authenticate`].
struct Authenticated {
    conn: quinn::Connection,
    send: quinn::SendStream,
    recv: quinn::RecvStream,
    remote: SocketAddr,
    /// Forgets the connection's cancelled and paused files when it goes.
    _forget_transfers: oriel_proto::transfers::ConnectionGuard,
    role: ClientRole,
    supported_codecs: Vec<VideoCodec>,
    enable_audio_bridge: bool,
    initial_scale: f64,
    start_detached: bool,
}

async fn handle_connection(
    incoming: quinn::Incoming,
    mut pending: PendingAuth,
    shared: Arc<Shared>,
) -> Result<()> {
    let remote = incoming.remote_address();
    let mut evicted = std::pin::pin!(pending.evicted());
    let authenticated = tokio::select! {
        // Once `authenticate` is done the token is spent: it wins any tie.
        biased;
        res = authenticate(incoming, &shared) => res?,
        () = &mut evicted => {
            debug!(%remote, "unauthenticated connection evicted for a newer one");
            return Ok(());
        }
    };
    let Some(Authenticated {
        conn,
        mut send,
        recv,
        remote,
        _forget_transfers,
        role,
        supported_codecs,
        enable_audio_bridge,
        initial_scale,
        start_detached,
    }) = authenticated
    else {
        return Ok(());
    };
    // Authenticated: no longer counts against the limit for unauthenticated peers.
    drop(pending);
    conn.set_receive_window(RECEIVE_WINDOW);
    conn.set_max_concurrent_bi_streams(MAX_STREAMS.into());
    conn.set_max_concurrent_uni_streams(MAX_STREAMS.into());

    let selected_codec = if supported_codecs.contains(&VideoCodec::SmartTile) {
        VideoCodec::SmartTile
    } else {
        supported_codecs
            .first()
            .copied()
            .unwrap_or(VideoCodec::Lz4Delta)
    };

    write_control_message(
        &mut send,
        &ControlMessage::AuthResponse {
            accepted: true,
            reason: None,
            selected_codec,
        },
    )
    .await?;

    let transfer_limiter = Arc::new(oriel_proto::rate_limit::RateLimiter::default());
    let pty_streams = spawn_bidi_stream_acceptor(
        conn.clone(),
        Arc::clone(&shared.pty_mgr),
        Arc::clone(&shared.xfer_owner),
        shared.cmd_tx.clone(),
        Arc::clone(&transfer_limiter),
    );
    let res = match role {
        ClientRole::PtyOnly => {
            info!(%remote, "PTY-only client authenticated");
            // The control stream stays open (and unused) for the connection's lifetime.
            conn.closed().await;
            Ok(())
        }
        ClientRole::Display => {
            run_display_session(
                &conn,
                send,
                recv,
                &shared,
                selected_codec,
                enable_audio_bridge,
                initial_scale,
                start_detached,
                transfer_limiter,
            )
            .await
        }
    };
    pty_streams.abort();
    res
}

/// The unauthenticated part of a connection: handshake, preamble and `AuthRequest`, each
/// within the peer's auth deadline. `None` when the peer was turned away.
async fn authenticate(incoming: quinn::Incoming, shared: &Shared) -> Result<Option<Authenticated>> {
    let timeout = shared.auth_limits.timeout;
    let deadline = tokio::time::Instant::now() + timeout;
    let before_deadline =
        |what: &'static str| move |_| anyhow!("peer did not {what} within {timeout:?}");
    let conn = tokio::time::timeout_at(deadline, incoming)
        .await
        .map_err(before_deadline("finish the QUIC handshake"))?
        .context("QUIC handshake failed")?;
    // Forget the connection's cancelled and paused files however this returns.
    let forget_transfers = oriel_proto::transfers::ConnectionGuard::new(conn.stable_id());
    let remote = conn.remote_address();
    info!(%remote, "QUIC peer connected");
    let timed_out = |err: anyhow::Error| {
        conn.close(VarInt::from_u32(0), b"authentication timed out");
        err
    };

    let (mut send, mut recv) = tokio::time::timeout_at(deadline, conn.accept_bi())
        .await
        .map_err(before_deadline("open the control stream"))
        .map_err(timed_out)?
        .context("failed to accept control stream")?;
    // Match the client's control stream priority so interactive events and acks beat video bursts.
    let _ = send.set_priority(50);

    // The preamble's layout is independent of the message encoding, so a client of any
    // version can be told about a mismatch through the QUIC close reason.
    let preamble = tokio::time::timeout_at(deadline, read_protocol_preamble(&mut recv))
        .await
        .map_err(before_deadline("send the protocol preamble"))
        .map_err(timed_out)??;
    let mismatch = match preamble {
        PeerProtocol::Version(PROTOCOL_VERSION) => None,
        PeerProtocol::Version(v) => Some(format!(
            "unsupported protocol version {v} (server speaks {PROTOCOL_VERSION})"
        )),
        PeerProtocol::Legacy => Some(format!(
            "client uses a protocol older than version 9 (server speaks {PROTOCOL_VERSION}); \
             update the client"
        )),
    };
    if let Some(reason) = mismatch {
        warn!(%remote, %reason, "rejecting client");
        conn.close(
            VarInt::from_u32(CLOSE_CODE_PROTOCOL_MISMATCH),
            reason.as_bytes(),
        );
        return Ok(None);
    }

    let auth_msg = tokio::time::timeout_at(
        deadline,
        read_control_message_max(&mut recv, MAX_AUTH_FRAME_BYTES),
    )
    .await
    .map_err(before_deadline("authenticate"))
    .map_err(timed_out)??
    .context("control stream closed before AuthRequest")?;

    let (token, role, supported_codecs, enable_audio_bridge, initial_scale, start_detached) =
        match auth_msg {
            ControlMessage::AuthRequest {
                token,
                role,
                supported_codecs,
                enable_audio_bridge,
                initial_scale,
                start_detached,
            } => (
                token,
                role,
                supported_codecs,
                enable_audio_bridge,
                initial_scale,
                start_detached,
            ),
            other => {
                warn!(?other, "unexpected initial control message");
                return Ok(None);
            }
        };

    let client_fp = peer_cert_fingerprint(&conn);
    if !consume_token(&shared.valid_tokens, &token, client_fp.as_deref()) {
        if let Err(err) = reject_auth(&mut send, "invalid or expired session token".into()).await {
            let stalled = err.downcast_ref::<tokio::time::error::Elapsed>().is_some();
            return Err(if stalled { timed_out(err) } else { err });
        }
        return Ok(None);
    }
    // Nothing may be awaited from here on: the token is spent, so the caller must not be
    // able to cancel this future (see `handle_connection`) after this point.
    Ok(Some(Authenticated {
        conn,
        send,
        recv,
        remote,
        _forget_transfers: forget_transfers,
        role,
        supported_codecs,
        enable_audio_bridge,
        initial_scale,
        start_detached,
    }))
}

/// How long to wait for the client to acknowledge an authentication rejection.
const REJECT_DELIVERY_TIMEOUT: Duration = Duration::from_secs(2);

/// Each step has its own budget rather than the auth deadline, so a late but honest client
/// still learns why; a peer that never grants flow-control credit for the rejection cannot
/// hold its slot past it either.
async fn reject_auth(send: &mut quinn::SendStream, reason: String) -> Result<()> {
    let rejection = ControlMessage::AuthResponse {
        accepted: false,
        reason: Some(reason),
        selected_codec: VideoCodec::Lz4Delta,
    };
    tokio::time::timeout(
        REJECT_DELIVERY_TIMEOUT,
        write_control_message(send, &rejection),
    )
    .await
    .map_err(|elapsed| {
        anyhow::Error::new(elapsed).context(format!(
            "peer did not take the rejection within {REJECT_DELIVERY_TIMEOUT:?}"
        ))
    })??;
    // The caller drops the connection next, which discards unacknowledged stream data;
    // wait until the client has the rejection so it can show the reason.
    let _ = send.finish();
    let _ = tokio::time::timeout(REJECT_DELIVERY_TIMEOUT, send.stopped()).await;
    Ok(())
}

/// Accept secondary bidirectional QUIC streams on `conn`: persistent remote PTYs and
/// reads of files this server offered on the clipboard.
fn spawn_bidi_stream_acceptor(
    conn: quinn::Connection,
    pty_mgr: Arc<crate::pty::PtyManager>,
    xfer_owner: Arc<XferOwner>,
    cmd_tx: calloop::channel::Sender<CompositorCommand>,
    transfer_limiter: Arc<oriel_proto::rate_limit::RateLimiter>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while let Ok((mut send_bi, mut recv_bi)) = conn.accept_bi().await {
            let pty = Arc::clone(&pty_mgr);
            let xfer_owner = Arc::clone(&xfer_owner);
            let transfer_limiter = Arc::clone(&transfer_limiter);
            let cmd_tx = cmd_tx.clone();
            let conn_id = conn.stable_id();
            tokio::spawn(async move {
                match read_bidi_stream_header(&mut recv_bi).await {
                    Ok(BidiStreamHeader::SelectionData { offer_id, mime }) => {
                        // The compositor hands the write end to the selection's owner, or
                        // reports that the offer is no longer current.
                        let mut source = None;
                        if let Ok((read, write)) = std::io::pipe() {
                            let (found_tx, found_rx) = tokio::sync::oneshot::channel();
                            let sent = cmd_tx.send(CompositorCommand::ReadSelection {
                                offer_id,
                                mime,
                                fd: write.into(),
                                found: found_tx,
                            });
                            if sent.is_ok() && matches!(found_rx.await, Ok(true)) {
                                source = Some(OwnedFd::from(read));
                            }
                        }
                        oriel_proto::selection::serve_selection_data(source, &mut send_bi).await;
                    }
                    Ok(
                        header @ (BidiStreamHeader::FileList { .. }
                        | BidiStreamHeader::FileRead { .. }),
                    ) => {
                        xfer::serve_request(
                            &xfer_owner,
                            conn_id,
                            &header,
                            &mut send_bi,
                            Some(transfer_limiter.as_ref()),
                        )
                        .await;
                    }
                    Ok(BidiStreamHeader::Pty {
                        pty_id,
                        resume_offset,
                        cols,
                        rows,
                        command,
                    }) => {
                        if let Err(err) = pty
                            .handle_pty_stream(
                                send_bi,
                                recv_bi,
                                pty_id,
                                resume_offset,
                                cols,
                                rows,
                                command,
                            )
                            .await
                        {
                            warn!(error = %err, "PTY stream error");
                        }
                    }
                    Err(err) => warn!(error = %err, "failed to read BidiStreamHeader"),
                }
            });
        }
    })
}

/// The display client currently being served. The server drives one display client at a
/// time: windows, input, display scale and audio are all session-wide, so two clients
/// would fight over them.
#[derive(Default)]
struct DisplaySlot {
    next_id: u64,
    active: Option<ActiveDisplay>,
}

struct ActiveDisplay {
    id: u64,
    remote: SocketAddr,
    /// Closes the client's connection with [`CLOSE_CODE_SUPERSEDED`].
    supersede: Box<dyn FnOnce() + Send>,
    /// Resolves once the client's session has fully torn down (its lease was dropped).
    finished: oneshot::Receiver<()>,
}

/// Held by the display session that owns the slot; dropping it frees the slot (unless a
/// newer client already took it) and wakes a client waiting to take over.
struct DisplayLease {
    slot: Arc<Mutex<DisplaySlot>>,
    id: u64,
    _finished: oneshot::Sender<()>,
}

impl DisplayLease {
    /// Whether a newer display client has taken the session from this one.
    fn superseded(&self) -> bool {
        self.slot
            .lock()
            .map(|s| s.active.as_ref().is_none_or(|a| a.id != self.id))
            .unwrap_or(true)
    }
}

impl Drop for DisplayLease {
    fn drop(&mut self) {
        if let Ok(mut slot) = self.slot.lock() {
            if slot.active.as_ref().is_some_and(|a| a.id == self.id) {
                slot.active = None;
            }
        }
    }
}

/// Make the caller the active display client. The previous one, if any, is superseded and
/// this waits (bounded) until its session has torn down, so the two never drive input or
/// run audio bridges at the same time. Call only after the client has authenticated, so
/// unauthenticated peers cannot kick the active session.
async fn take_over_display(
    slot: &Arc<Mutex<DisplaySlot>>,
    remote: SocketAddr,
    supersede: Box<dyn FnOnce() + Send>,
) -> DisplayLease {
    let (finished_tx, finished_rx) = oneshot::channel();
    let (id, previous) = {
        let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
        s.next_id += 1;
        let id = s.next_id;
        let previous = s.active.replace(ActiveDisplay {
            id,
            remote,
            supersede,
            finished: finished_rx,
        });
        (id, previous)
    };
    if let Some(previous) = previous {
        info!(
            previous = %previous.remote,
            new = %remote,
            "display session taken over by a newly connected client"
        );
        (previous.supersede)();
        if tokio::time::timeout(TAKEOVER_TEARDOWN_TIMEOUT, previous.finished)
            .await
            .is_err()
        {
            warn!(previous = %previous.remote, "previous display client did not tear down in time");
        }
    }
    DisplayLease {
        slot: Arc::clone(slot),
        id,
        _finished: finished_tx,
    }
}

static NEXT_SYNC_ID: AtomicU64 = AtomicU64::new(1);

/// A snapshot requested from the compositor whose [`CompositorEvent::SnapshotTaken`]
/// marker has not been seen on the event stream yet.
struct PendingSnapshot {
    sync_id: u64,
    reply: oneshot::Receiver<Vec<CompositorEvent>>,
}

fn request_snapshot(
    cmd_tx: &calloop::channel::Sender<CompositorCommand>,
) -> Result<PendingSnapshot> {
    let sync_id = NEXT_SYNC_ID.fetch_add(1, Ordering::Relaxed);
    let (reply_tx, reply) = oneshot::channel();
    cmd_tx
        .send(CompositorCommand::Snapshot {
            sync_id,
            reply: reply_tx,
        })
        .map_err(|_| anyhow!("compositor is no longer running"))?;
    Ok(PendingSnapshot { sync_id, reply })
}

/// Start the display client's audio bridge: each app's playback goes to the client on a
/// stream of its own, and microphone streams from the client are injected into the
/// session's virtual source. Returns when the session wants the microphone, and the guard
/// that keeps playback capture running.
fn start_audio_bridge(
    conn: &quinn::Connection,
    active_audio_streams: Arc<AtomicUsize>,
) -> (
    Option<mpsc::UnboundedReceiver<bool>>,
    Option<crate::audio::PlaybackBridgeGuard>,
) {
    struct ActiveAudioGuard(Arc<AtomicUsize>);
    impl ActiveAudioGuard {
        fn new(count: Arc<AtomicUsize>) -> Self {
            count.fetch_add(1, Ordering::Relaxed);
            Self(count)
        }
    }
    impl Drop for ActiveAudioGuard {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Relaxed);
        }
    }

    let (mic_rx, guard) = match start_per_app_playback_capture() {
        Ok(bridge) => {
            let mut streams = bridge.streams;
            let playback_conn = conn.clone();
            tokio::spawn(async move {
                while let Some(mut app_stream) = streams.recv().await {
                    let conn = playback_conn.clone();
                    let active_count = Arc::clone(&active_audio_streams);
                    tokio::spawn(async move {
                        let _active_guard = ActiveAudioGuard::new(active_count);
                        let Ok(mut stream) = conn.open_uni().await else {
                            warn!(
                                stream_id = app_stream.stream_id,
                                app_name = %app_stream.app_name,
                                "failed to open AudioPlaybackApp uni stream"
                            );
                            return;
                        };
                        // Give audio playback strict QUIC scheduling priority over video bursts
                        // so large video frames never starve 20ms Opus audio packets.
                        let _ = stream.set_priority(100);
                        let header = StreamHeader::AudioPlaybackApp {
                            stream_id: app_stream.stream_id,
                            app_name: app_stream.app_name.clone(),
                            media_name: app_stream.media_name.clone(),
                            icon_name: app_stream.icon_name.clone(),
                            media_role: app_stream.media_role.clone(),
                        };
                        if let Err(err) = write_stream_header(&mut stream, &header).await {
                            warn!(error = %err, "failed to write AudioPlaybackApp stream header");
                            return;
                        }
                        let mut seq = 0u32;
                        let mut prev_opus: Option<(u64, Vec<u8>)> = None;
                        let mut prev2_opus: Option<(u64, Vec<u8>)> = None;
                        let mut last_dgram_fallback_log: Option<Instant> = None;
                        while let Some(pkt) = app_stream.packets.recv().await {
                            // Prefer unreliable QUIC datagrams with 2-packet redundancy (`prev` =
                            // seq - 1, `prev2` = seq - 2): Quinn schedules DATAGRAM frames strictly
                            // ahead of STREAM data and drops never head-of-line block subsequent
                            // 20ms Opus frames. Omit `prev`/`prev2` across silence gaps (> 45ms)
                            // so we never replay pre-silence audio.
                            let prev_entry = prev_opus.as_ref().filter(|(prev_pts, _)| {
                                pkt.pts_ns.saturating_sub(*prev_pts) <= 45_000_000
                            });
                            let prev_bytes = prev_entry.map(|(_, data)| data.as_slice());
                            let prev2_bytes = prev_entry
                                .and_then(|(prev_pts, _)| {
                                    prev2_opus.as_ref().filter(|(prev2_pts, _)| {
                                        prev_pts.saturating_sub(*prev2_pts) <= 45_000_000
                                    })
                                })
                                .map(|(_, data)| data.as_slice());
                            let max_dgram = conn.max_datagram_size();
                            let sent_as_dgram = max_dgram
                                .and_then(|max_bytes| {
                                    oriel_proto::encode_audio_datagram(
                                        app_stream.stream_id,
                                        seq,
                                        pkt.pts_ns,
                                        &pkt.data,
                                        prev_bytes,
                                        prev2_bytes,
                                        max_bytes,
                                    )
                                })
                                .is_some_and(|dgram| conn.send_datagram(dgram.into()).is_ok());
                            seq = seq.wrapping_add(1);
                            prev2_opus = prev_opus.replace((pkt.pts_ns, pkt.data.clone()));
                            if !sent_as_dgram {
                                if last_dgram_fallback_log
                                    .is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
                                {
                                    last_dgram_fallback_log = Some(Instant::now());
                                    tracing::debug!(
                                        stream_id = app_stream.stream_id,
                                        opus_bytes = pkt.data.len(),
                                        ?max_dgram,
                                        "audio datagram fell back to reliable stream"
                                    );
                                }
                                let hdr = AudioPacketHeader {
                                    pts_ns: pkt.pts_ns,
                                    payload_len: pkt.data.len() as u32,
                                };
                                if let Err(err) =
                                    write_audio_packet(&mut stream, &hdr, &pkt.data).await
                                {
                                    warn!(error = %err, "AudioPlaybackApp stream write error");
                                    break;
                                }
                            }
                        }
                        let _ = stream.finish();
                    });
                }
            });
            (Some(bridge.mic_active), Some(bridge.guard))
        }
        Err(err) => {
            warn!(error = %err, "server audio capture unavailable");
            (None, None)
        }
    };

    let mic_conn = conn.clone();
    tokio::spawn(async move {
        while let Ok(mut recv_uni) = mic_conn.accept_uni().await {
            tokio::spawn(async move {
                match read_stream_header(&mut recv_uni).await {
                    Ok(StreamHeader::AudioCapture) => match AudioMicInjector::new() {
                        Ok(injector) => {
                            while let Ok(Some((hdr, payload))) =
                                read_audio_packet(&mut recv_uni).await
                            {
                                if let Err(err) = injector.push_audio(hdr.pts_ns, &payload) {
                                    warn!(error = %err, "server mic push error");
                                    break;
                                }
                            }
                        }
                        Err(err) => warn!(error = %err, "server mic injector unavailable"),
                    },
                    Ok(other) => warn!(?other, "unexpected uni stream from client"),
                    Err(err) => warn!(error = %err, "failed to read client uni stream header"),
                }
            });
        }
    });
    (mic_rx, guard)
}

/// Report the client's notification closes and actions to the session's apps, in the order
/// the client sent them (see [`crate::notifications::ClientHandle`]). A click with a local
/// activation token first gets the compositor's session token for the app; the next
/// message waits for it, so the close that usually follows a click cannot overtake it.
fn spawn_notification_reporter(
    notifications: crate::notifications::ClientHandle,
    cmd_tx: calloop::channel::Sender<CompositorCommand>,
) -> (
    mpsc::UnboundedSender<ControlMessage>,
    tokio::task::JoinHandle<()>,
) {
    const TOKEN_TIMEOUT: Duration = Duration::from_secs(2);
    let (tx, mut rx) = mpsc::unbounded_channel::<ControlMessage>();
    let task = tokio::spawn(async move {
        while let Some(msg) = rx.recv().await {
            match msg {
                ControlMessage::NotificationClosed { id, reason } => {
                    notifications.closed(id, reason);
                }
                ControlMessage::NotificationAction {
                    id,
                    action_key,
                    activation_token,
                } => {
                    let Some(pid) = notifications.owner(id, &action_key) else {
                        continue;
                    };
                    let session_token = match activation_token {
                        Some(local_token) => {
                            let (reply, token) = oneshot::channel();
                            let _ = cmd_tx.send(CompositorCommand::NotificationClicked {
                                pid,
                                default_action: action_key == "default",
                                local_token,
                                reply,
                            });
                            tokio::time::timeout(TOKEN_TIMEOUT, token)
                                .await
                                .ok()
                                .and_then(Result::ok)
                        }
                        None => None,
                    };
                    notifications.invoked(id, action_key, session_token.clone());
                    if let Some(session_token) = session_token {
                        // The app has been told now; give it time to activate a window.
                        let _ = cmd_tx
                            .send(CompositorCommand::NotificationActionDelivered { session_token });
                    }
                }
                _ => {}
            }
        }
    });
    (tx, task)
}

async fn run_display_session(
    conn: &quinn::Connection,
    mut send: quinn::SendStream,
    mut recv: quinn::RecvStream,
    shared: &Shared,
    selected_codec: VideoCodec,
    enable_audio_bridge: bool,
    initial_scale: f64,
    start_detached: bool,
    transfer_limiter: Arc<oriel_proto::rate_limit::RateLimiter>,
) -> Result<()> {
    let remote = conn.remote_address();
    let supersede_conn = conn.clone();
    let lease = take_over_display(
        &shared.display,
        remote,
        Box::new(move || {
            supersede_conn.close(
                VarInt::from_u32(CLOSE_CODE_SUPERSEDED),
                b"session opened by another client",
            );
        }),
    )
    .await;
    if lease.superseded() || conn.close_reason().is_some() {
        // Superseded or gone while waiting for the previous client to tear down.
        return Ok(());
    }

    info!(
        %remote,
        ?selected_codec,
        enable_audio_bridge,
        initial_scale,
        "display client authenticated; starting compositor/media loop"
    );
    let cmd_tx = shared.cmd_tx.clone();
    let pty_mgr = &shared.pty_mgr;
    // Subscribe only now: everything before this point is covered by the initial snapshot.
    let mut ev_rx = shared.events.subscribe();
    let _ = cmd_tx.send(CompositorCommand::SetDisplayScale {
        scale_factor: initial_scale,
    });
    let mut pending_snapshot = Some(request_snapshot(&cmd_tx)?);

    // Start bidirectional PipeWire <-> Opus audio bridge if requested.
    let active_audio_streams = Arc::new(AtomicUsize::new(0));
    let (mut mic_active_rx, audio_bridge_guard) = if enable_audio_bridge {
        start_audio_bridge(conn, Arc::clone(&active_audio_streams))
    } else {
        (None, None)
    };

    // Serialize and coalesce each client-synced desktop setting onto its own worker so
    // bursts cannot spawn unbounded blocking tasks or race on isolated portal config files.
    let color_scheme_tx = spawn_latest_applier(crate::session::apply_color_scheme);
    let button_layout_tx = spawn_latest_applier(|layout: Option<String>| {
        crate::session::apply_button_layout(layout.as_deref())
    });
    let accent_color_tx = spawn_latest_applier(crate::session::apply_accent_color);
    let contrast_tx = spawn_latest_applier(crate::session::apply_contrast);

    // Dedicated control-stream reader task: `read_control_message` performs multiple
    // `read_exact` calls and is NOT cancel-safe inside `tokio::select!`. Running it in its
    // own task with a bounded channel prevents partial-frame drops and applies QUIC backpressure.
    let (ctrl_in_tx, mut ctrl_in_rx) = mpsc::channel::<Result<ControlMessage>>(256);
    let ctrl_reader_task = tokio::spawn(async move {
        loop {
            match read_control_message(&mut recv).await {
                Ok(Some(msg)) => {
                    if ctrl_in_tx.send(Ok(msg)).await.is_err() {
                        break;
                    }
                }
                Ok(None) => break,
                Err(err) => {
                    let _ = ctrl_in_tx.send(Err(err)).await;
                    break;
                }
            }
        }
    });

    // Replies produced off the event loop (e.g. the app list, whose discovery blocks), so
    // slow work never stalls event forwarding and makes the event receiver lag.
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<ControlMessage>();

    // A client connecting to a session whose clipboard is already set gets it right away.
    let current_clipboard = shared.clipboard_offer.lock().unwrap().clone();
    if let Some(msg) = current_clipboard {
        let _ = out_tx.send(msg);
    }
    // Desktop notifications from remote apps, the ones queued while no client was connected
    // first. Dropped when the session ends, reporting what the client showed as closed.
    let notifications = crate::notifications::ClientLink::attach(out_tx.clone());
    let (notification_tx, notification_task) =
        spawn_notification_reporter(notifications.handle(), cmd_tx.clone());
    let wallet_status_task = {
        let mut wallet_rx = shared.wallet.subscribe();
        let out_tx = out_tx.clone();
        tokio::spawn(async move {
            loop {
                let snap = wallet_rx.borrow_and_update().clone();
                if out_tx
                    .send(ControlMessage::SecretsStatus {
                        state: snap.state,
                        error: snap.error,
                    })
                    .is_err()
                {
                    break;
                }
                if wallet_rx.changed().await.is_err() {
                    break;
                }
            }
        })
    };
    let (limits_tx, limits_rx) = watch::channel(oriel_proto::StreamLimits::default());
    let streaming_limiter = Arc::new(oriel_proto::rate_limit::RateLimiter::default());
    let resource_task = {
        let out_tx = out_tx.clone();
        tokio::spawn(async move {
            let mut sampler = Some(oriel_proto::resources::ResourceSampler::new());
            let mut interval = tokio::time::interval(Duration::from_secs(1));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                interval.tick().await;
                let mut s = sampler.take().unwrap();
                let Ok((s, usage)) = tokio::task::spawn_blocking(move || {
                    let u = s.sample();
                    (s, u)
                })
                .await
                else {
                    break;
                };
                sampler = Some(s);
                if out_tx.send(ControlMessage::ResourceUsage(usage)).is_err() {
                    break;
                }
            }
        })
    };
    let trace_status_task = {
        let out_tx = out_tx.clone();
        let mut trace_rx = oriel_proto::live_trace::subscribe_active();
        tokio::spawn(async move {
            let initial = *trace_rx.borrow_and_update();
            if initial
                && out_tx
                    .send(ControlMessage::TraceStatus { active: true })
                    .is_err()
            {
                return;
            }
            while trace_rx.changed().await.is_ok() {
                let active = *trace_rx.borrow_and_update();
                if out_tx.send(ControlMessage::TraceStatus { active }).is_err() {
                    break;
                }
            }
        })
    };
    let mut fwd = EventForwarder::new(
        conn.clone(),
        selected_codec,
        Arc::clone(&shared.xfer_owner),
        Arc::clone(&shared.clipboard_offer),
        out_tx.clone(),
        Arc::clone(&shared.detached_windows),
        start_detached,
        limits_rx,
        Arc::clone(&streaming_limiter),
        active_audio_streams,
    );

    // Bridge compositor events -> QUIC control/video streams and QUIC control messages -> compositor.
    let mut client_enabled_tracing = false;
    let loop_res: Result<()> = async {
    loop {
        let next_popup_refresh = fwd.next_popup_refresh();

        tokio::select! {
            Some(wid) = async {
                match next_popup_refresh {
                    Some((wid, wait)) => {
                        if !wait.is_zero() {
                            tokio::time::sleep(wait).await;
                        }
                        Some(wid)
                    }
                    None => std::future::pending().await,
                }
            } => {
                fwd.send_popup_lossless_refresh(&mut send, wid).await?;
            }
            Some(active) = async {
                match mic_active_rx.as_mut() {
                    Some(rx) => rx.recv().await,
                    None => std::future::pending().await,
                }
            } => {
                write_control_message(&mut send, &ControlMessage::SetMicActive { active }).await?;
            }
            Some(msg) = out_rx.recv() => {
                write_control_message(&mut send, &msg).await?;
            }
            ev = ev_rx.recv() => {
                match ev {
                    Ok(CompositorEvent::SnapshotTaken { sync_id })
                        if pending_snapshot.as_ref().is_some_and(|p| p.sync_id == sync_id) =>
                    {
                        let Some(pending) = pending_snapshot.take() else {
                            continue;
                        };
                        let mut events = pending
                            .reply
                            .await
                            .context("compositor dropped a snapshot request")?;
                        // PTY events reach the stream directly rather than through the
                        // compositor, so their snapshot is taken now: any PTY event still
                        // queued behind the marker is newer than the compositor snapshot
                        // and is applied after this one.
                        events.extend(pty_mgr.state_events());
                        fwd.apply_snapshot(&mut send, events).await?;
                    }
                    // A one-off request, not session state: no snapshot carries it.
                    Ok(ev @ CompositorEvent::ActivateWindow { .. }) => {
                        fwd.forward(&mut send, ev).await?
                    }
                    // Already reflected in the pending snapshot.
                    Ok(_) if pending_snapshot.is_some() => {}
                    Ok(ev) => fwd.forward(&mut send, ev).await?,
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        // Dropped events may include windows or programs that opened or
                        // closed; prune orphaned frame slots and resync from a snapshot.
                        warn!(skipped, "compositor event receiver lagged; resyncing client");
                        shared.events.prune_orphaned_frames();
                        pending_snapshot = Some(request_snapshot(&cmd_tx)?);
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            msg = ctrl_in_rx.recv() => {
                let msg = match msg {
                    Some(Ok(m)) => Some(m),
                    Some(Err(err)) => return Err(err),
                    None => None,
                };
                match msg {
                    Some(ControlMessage::WindowConfigured {
                        window_id,
                        width,
                        height,
                        scale_factor,
                        maximized,
                        fullscreen,
                        activated,
                        tiled,
                        resizing,
                    }) => {
                        fwd.set_window_resizing(window_id, resizing);
                        let _ = cmd_tx.send(CompositorCommand::ConfigureWindow {
                            window_id,
                            width,
                            height,
                            scale_factor,
                            maximized,
                            fullscreen,
                            activated,
                            tiled,
                            resizing,
                        });
                    }
                    Some(ControlMessage::DisplayScale { scale_factor }) => {
                        let _ = cmd_tx.send(CompositorCommand::SetDisplayScale { scale_factor });
                    }
                    Some(ControlMessage::ServerDownscale { enabled }) => {
                        let _ = cmd_tx.send(CompositorCommand::SetServerDownscale { enabled });
                    }
                    Some(ControlMessage::StreamLimits(raw)) => {
                        let limits = raw.sanitized();
                        streaming_limiter.set_rate_bps(limits.streaming_bps);
                        transfer_limiter.set_rate_bps(limits.transfer_bps);
                        let _ = limits_tx.send(limits);
                    }
                    Some(ControlMessage::WindowClosed { window_id }) => {
                        let _ = cmd_tx.send(CompositorCommand::CloseWindow { window_id });
                    }
                    Some(ControlMessage::ClipboardOffer { offer_id, mimes, text, files }) => {
                        let files = files.and_then(|f| match &shared.xfer_mount {
                            Some(mount) => {
                                let paths = mount.add_offer(conn.clone(), OfferSlot::Clipboard, f.offer_id, f.roots);
                                (!paths.is_empty()).then_some(paths)
                            }
                            None => {
                                debug!("ignoring clipboard files: no transfer mount");
                                None
                            }
                        });
                        debug!(?mimes, text = text.as_ref().map(String::len), files = files.as_ref().map(Vec::len), "client clipboard changed");
                        if files.is_some() || text.is_some() || !mimes.is_empty() {
                            let clip = ReceivedClipboard { offer_id, mimes, text, files };
                            let fetch = selection_fetcher(conn.clone());
                            let _ = cmd_tx.send(CompositorCommand::SetClipboard { clip, fetch });
                        }
                    }
                    Some(ControlMessage::PrimarySelectionText { text }) => {
                        let _ = cmd_tx.send(CompositorCommand::SetPrimarySelectionText { text });
                    }
                    Some(ControlMessage::DragEnter { window_id, x, y, offer_id, mimes, files }) => {
                        let files = files.and_then(|f| {
                            let mount = shared.xfer_mount.as_ref()?;
                            let paths = mount.add_offer(conn.clone(), OfferSlot::Drag, f.offer_id, f.roots);
                            (!paths.is_empty()).then_some(paths)
                        });
                        if files.is_some() || !mimes.is_empty() {
                            let clip = ReceivedClipboard { offer_id, mimes, text: None, files };
                            let fetch = selection_fetcher(conn.clone());
                            let _ = cmd_tx.send(CompositorCommand::DragStart { window_id, x, y, clip, fetch });
                        }
                    }
                    Some(ControlMessage::DragMotion { window_id, x, y }) => {
                        let _ = cmd_tx.send(CompositorCommand::DragMotion { window_id, x, y });
                    }
                    Some(ControlMessage::DragLeave) => {
                        let _ = cmd_tx.send(CompositorCommand::DragLeave);
                    }
                    Some(ControlMessage::DragDrop) => {
                        let _ = cmd_tx.send(CompositorCommand::DragDrop);
                    }
                    Some(ControlMessage::RemoteDragLeave) => {
                        let _ = cmd_tx.send(CompositorCommand::OutgoingDragLeave);
                    }
                    Some(ControlMessage::RemoteDragEnd) => {
                        let _ = cmd_tx.send(CompositorCommand::OutgoingDragEnd);
                    }
                    Some(ControlMessage::PointerMotion { window_id, x, y }) => {
                        let _ = cmd_tx.send(CompositorCommand::PointerMotion { window_id, x, y });
                    }
                    Some(ControlMessage::PointerButton { window_id, button, pressed }) => {
                        let _ = cmd_tx.send(CompositorCommand::PointerButton { window_id, button, pressed });
                    }
                    Some(ControlMessage::PointerLeave { window_id }) => {
                        let _ = cmd_tx.send(CompositorCommand::PointerLeave { window_id });
                    }
                    Some(ControlMessage::PointerAxis { window_id, dx, dy }) => {
                        let _ = cmd_tx.send(CompositorCommand::PointerAxis { window_id, dx, dy });
                    }
                    Some(ControlMessage::TabletAdded {
                        tablet_id,
                        name,
                        usb_id,
                        path,
                    }) => {
                        let _ = cmd_tx.send(CompositorCommand::TabletAdded {
                            tablet_id,
                            name,
                            usb_id,
                            path,
                        });
                    }
                    Some(ControlMessage::TabletRemoved { tablet_id }) => {
                        let _ = cmd_tx.send(CompositorCommand::TabletRemoved { tablet_id });
                    }
                    Some(ControlMessage::TabletToolAdded {
                        tool_id,
                        tool_type,
                        hardware_serial,
                        hardware_id_wacom,
                        capabilities,
                    }) => {
                        let _ = cmd_tx.send(CompositorCommand::TabletToolAdded {
                            tool_id,
                            tool_type,
                            hardware_serial,
                            hardware_id_wacom,
                            capabilities,
                        });
                    }
                    Some(ControlMessage::TabletToolRemoved { tool_id }) => {
                        let _ = cmd_tx.send(CompositorCommand::TabletToolRemoved { tool_id });
                    }
                    Some(ControlMessage::TabletToolFrame(frame)) => {
                        let _ = cmd_tx.send(CompositorCommand::TabletToolFrame(frame));
                    }
                    Some(ControlMessage::KeyEvent { window_id, keycode, pressed }) => {
                        let _ = cmd_tx.send(CompositorCommand::KeyEvent { window_id, keycode, pressed });
                    }
                    Some(ControlMessage::KeyRepeat { window_id, keycode }) => {
                        let _ = cmd_tx.send(CompositorCommand::KeyRepeat { window_id, keycode });
                    }
                    Some(ControlMessage::KeyboardEnter { window_id, pressed_keys }) => {
                        let _ = cmd_tx.send(CompositorCommand::KeyboardEnter { window_id, pressed_keys });
                    }
                    Some(ControlMessage::KeyboardLeave { window_id }) => {
                        let _ = cmd_tx.send(CompositorCommand::KeyboardLeave { window_id });
                    }
                    Some(ControlMessage::ListApps) => {
                        let out_tx = out_tx.clone();
                        tokio::spawn(async move {
                            let apps = tokio::task::spawn_blocking(crate::apps::discover_apps)
                                .await
                                .unwrap_or_default();
                            let _ = out_tx.send(ControlMessage::AppList { apps });
                        });
                    }
                    Some(ControlMessage::LaunchApp { launch_id, name, exec }) => {
                        let _ = cmd_tx.send(CompositorCommand::LaunchApp { launch_id, name, exec });
                    }
                    Some(ControlMessage::PauseTransfer { offer_id, path, paused }) => {
                        // The client's file, read through this server's transfer mount.
                        let file = oriel_proto::transfers::TransferFile {
                            direction: oriel_proto::transfers::TransferDirection::Incoming,
                            offer_id,
                            path,
                        };
                        oriel_proto::transfers::set_paused_file(conn.stable_id(), &file, paused);
                    }
                    Some(ControlMessage::TerminateApp { launch_id, force }) => {
                        if (launch_id & PTY_LAUNCH_ID_BASE) != 0 {
                            pty_mgr.terminate(launch_id & !PTY_LAUNCH_ID_BASE, force);
                        } else {
                            let _ = cmd_tx.send(CompositorCommand::TerminateApp { launch_id, force });
                        }
                    }
                    Some(ControlMessage::ColorScheme { scheme }) => {
                        let _ = color_scheme_tx.send(Some(scheme));
                    }
                    Some(ControlMessage::ButtonLayout { layout }) => {
                        let _ = button_layout_tx.send(Some(layout));
                    }
                    Some(ControlMessage::AccentColor { rgb }) => {
                        let _ = accent_color_tx.send(Some(rgb));
                    }
                    Some(
                        msg @ (ControlMessage::NotificationClosed { .. }
                        | ControlMessage::NotificationAction { .. }),
                    ) => {
                        let _ = notification_tx.send(msg);
                    }
                    Some(ControlMessage::Contrast { contrast }) => {
                        let _ = contrast_tx.send(Some(contrast));
                    }
                    Some(ControlMessage::FrameAck { window_id, pts_ns }) => {
                        fwd.ack_frame(window_id, pts_ns);
                    }
                    Some(ControlMessage::SetTracingAllowed { allowed }) => {
                        oriel_proto::live_trace::set_allowed(allowed);
                        client_enabled_tracing = allowed;
                        info!(allowed, "live tracing permission updated by client");
                    }
                    Some(ControlMessage::MarkIssue) => {
                        let seq = oriel_proto::live_trace::mark_issue();
                        info!(seq, "user marked issue");
                    }
                    Some(ControlMessage::StartSecretsService) => {
                        let wallet = Arc::clone(&shared.wallet);
                        tokio::spawn(async move {
                            wallet.start().await;
                        });
                    }
                    Some(ControlMessage::StopSecretsService) => {
                        let wallet = Arc::clone(&shared.wallet);
                        tokio::spawn(async move {
                            wallet.stop().await;
                        });
                    }
                    Some(ControlMessage::DetachWindow { window_id }) => {
                        fwd.detach_window(&mut send, window_id).await?;
                    }
                    Some(ControlMessage::AttachWindow { window_id }) => {
                        fwd.attach_window(&mut send, &cmd_tx, window_id).await?;
                    }
                    Some(ControlMessage::DetachPty { pty_id }) => {
                        pty_mgr.detach(pty_id);
                    }
                    Some(other) => {
                        info!(?other, "received control message");
                    }
                    None => break,
                }
            }
        }
    }
    Ok(())
    }
    .await;

    // Stop sending notifications here first: ones posted from now on wait for the next client.
    wallet_status_task.abort();
    resource_task.abort();
    trace_status_task.abort();
    if client_enabled_tracing {
        oriel_proto::live_trace::set_allowed(false);
    }
    drop(notification_tx);
    notification_task.abort();
    drop(notifications);

    // Tear down before releasing the slot, so a client taking over never overlaps with
    // this one's input or audio bridge.
    drop(ev_rx);
    ctrl_reader_task.abort();
    fwd.shutdown();
    let _ = cmd_tx.send(CompositorCommand::ReleaseInput);
    drop(audio_bridge_guard);
    let superseded = lease.superseded();
    if conn.close_reason().is_none() {
        conn.close(0u32.into(), b"session ended");
    }
    drop(lease);

    if superseded {
        info!(%remote, "display client disconnected: session taken over by another client");
        return Ok(());
    }
    loop_res
}

/// Run `apply` on a blocking worker for the latest value sent on the returned channel,
/// skipping values superseded while a previous one was being applied.
fn spawn_latest_applier<T>(apply: impl Fn(T) + Clone + Send + 'static) -> watch::Sender<Option<T>>
where
    T: Clone + Send + Sync + 'static,
{
    let (tx, mut rx) = watch::channel::<Option<T>>(None);
    tokio::spawn(async move {
        while rx.changed().await.is_ok() {
            let Some(value) = rx.borrow_and_update().clone() else {
                continue;
            };
            let apply = apply.clone();
            let _ = tokio::task::spawn_blocking(move || apply(value)).await;
        }
    });
    tx
}

struct PopupEncoderState {
    encoder: WindowVideoEncoder,
    width: u32,
    height: u32,
    logical_width: u32,
    logical_height: u32,
    geometry: FrameRect,
    input_bounds: FrameRect,
    last_update: Instant,
    last_refresh_sent: Option<Instant>,
}

const POPUP_STAGE1_REFRESH_DELAY: Duration = Duration::from_millis(35);
const POPUP_IDLE_REFRESH_DELAY: Duration = Duration::from_millis(120);
const POPUP_REFRESH_CHUNK_PACING: Duration = Duration::from_millis(4);

/// Fetch types of the client's selections over `conn` (see `oriel_proto::selection`).
fn selection_fetcher(conn: quinn::Connection) -> SelectionFetcher {
    let handle = tokio::runtime::Handle::current();
    SelectionFetcher(Arc::new(move |offer_id, mime, fd| {
        let conn = conn.clone();
        handle.spawn(async move {
            if let Err(err) =
                oriel_proto::selection::fetch_selection_data(&conn, offer_id, mime, fd).await
            {
                debug!(error = %format!("{err:#}"), "clipboard fetch from client failed");
            }
        });
    }))
}

/// Turn clipboard changes and file drags into control messages on `out_tx`, in order. Registering files
/// stats every path, which can block (a stalled network mount, or the transfer mount
/// itself), so it runs here and not in the session loop.
fn spawn_clipboard_worker(
    xfer_owner: Arc<XferOwner>,
    last_offer: Arc<std::sync::Mutex<Option<ControlMessage>>>,
    out_tx: mpsc::UnboundedSender<ControlMessage>,
) -> mpsc::UnboundedSender<CompositorEvent> {
    let (tx, mut rx) = mpsc::unbounded_channel::<CompositorEvent>();
    tokio::spawn(async move {
        while let Some(ev) = rx.recv().await {
            let msg = match ev {
                CompositorEvent::ClipboardOffer {
                    offer_id,
                    mimes,
                    text,
                    paths,
                } => {
                    let had_files = paths.is_some();
                    let files = match paths {
                        Some(paths) => {
                            let owner = Arc::clone(&xfer_owner);
                            tokio::task::spawn_blocking(move || {
                                owner.offer(OfferSlot::Clipboard, &paths)
                            })
                            .await
                            .ok()
                            .flatten()
                            .map(|(offer_id, roots)| FileOffer { offer_id, roots })
                        }
                        None => None,
                    };
                    // Files are offered as files only; their text form (paths on this
                    // machine) and file-list types mean nothing to the client.
                    let (mimes, text) = if files.is_some() {
                        (Vec::new(), None)
                    } else if had_files {
                        let mimes = mimes
                            .into_iter()
                            .filter(|m| {
                                !oriel_proto::xfer::FILE_SELECTION_MIMES.contains(&m.as_str())
                            })
                            .collect();
                        (mimes, text)
                    } else {
                        (mimes, text)
                    };
                    if files.is_none() && text.is_none() && mimes.is_empty() {
                        continue;
                    }
                    ControlMessage::ClipboardOffer {
                        offer_id,
                        mimes,
                        text,
                        files,
                    }
                }
                CompositorEvent::DragOffer {
                    window_id,
                    offer_id,
                    mimes,
                    paths,
                } => {
                    let files = match paths {
                        Some(paths) => {
                            let owner = Arc::clone(&xfer_owner);
                            tokio::task::spawn_blocking(move || {
                                owner.offer(OfferSlot::Drag, &paths)
                            })
                            .await
                            .ok()
                            .flatten()
                            .map(|(offer_id, roots)| FileOffer { offer_id, roots })
                        }
                        None => None,
                    };
                    // As for the clipboard: files are offered as files only.
                    let mimes = if files.is_some() { Vec::new() } else { mimes };
                    if files.is_none() && mimes.is_empty() {
                        continue;
                    }
                    ControlMessage::RemoteDragStart {
                        window_id,
                        offer_id,
                        mimes,
                        files,
                    }
                }
                _ => continue,
            };
            if matches!(msg, ControlMessage::ClipboardOffer { .. }) {
                *last_offer.lock().unwrap() = Some(msg.clone());
            }
            if out_tx.send(msg).is_err() {
                break;
            }
        }
    });
    tx
}

/// Forwards compositor events to one display client and tracks what that client has been
/// told, so a snapshot can retract windows and programs it missed the end of.
struct EventForwarder {
    conn: quinn::Connection,
    selected_codec: VideoCodec,
    session_start: Instant,
    video_pipelines: HashMap<WindowId, WindowVideoPipeline>,
    popup_encoders: HashMap<WindowId, PopupEncoderState>,
    /// Windows and popups announced to the client and not closed since.
    announced_windows: HashSet<WindowId>,
    /// Popup `window_id -> parent_id` mapping so popups of detached windows stay suppressed.
    popup_parents: HashMap<WindowId, WindowId>,
    /// Server-wide set of detached GUI toplevel windows (persists across reconnects).
    detached_windows: Arc<std::sync::Mutex<HashSet<WindowId>>>,
    /// When `true`, all existing toplevels in the initial snapshot are marked detached.
    detach_initial_snapshot: bool,
    /// Programs (launched apps, window entries, PTYs) the client shows as live, by launch id.
    live_programs: HashMap<u64, String>,
    /// Clipboard changes, applied in order by [`spawn_clipboard_worker`].
    clipboard_tx: mpsc::UnboundedSender<CompositorEvent>,
    limits_rx: watch::Receiver<oriel_proto::StreamLimits>,
    streaming_limiter: Arc<oriel_proto::rate_limit::RateLimiter>,
    active_audio_streams: Arc<AtomicUsize>,
}

impl EventForwarder {
    #[allow(clippy::too_many_arguments)]
    fn new(
        conn: quinn::Connection,
        selected_codec: VideoCodec,
        xfer_owner: Arc<XferOwner>,
        last_clipboard_offer: Arc<std::sync::Mutex<Option<ControlMessage>>>,
        out_tx: mpsc::UnboundedSender<ControlMessage>,
        detached_windows: Arc<std::sync::Mutex<HashSet<WindowId>>>,
        detach_initial_snapshot: bool,
        limits_rx: watch::Receiver<oriel_proto::StreamLimits>,
        streaming_limiter: Arc<oriel_proto::rate_limit::RateLimiter>,
        active_audio_streams: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            conn,
            clipboard_tx: spawn_clipboard_worker(xfer_owner, last_clipboard_offer, out_tx),
            selected_codec,
            session_start: Instant::now(),
            video_pipelines: HashMap::new(),
            popup_encoders: HashMap::new(),
            announced_windows: HashSet::new(),
            popup_parents: HashMap::new(),
            detached_windows,
            detach_initial_snapshot,
            live_programs: HashMap::new(),
            limits_rx,
            streaming_limiter,
            active_audio_streams,
        }
    }

    fn is_detached(&self, window_id: WindowId) -> bool {
        self.detached_windows
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&window_id)
    }

    /// Detach a remote GUI window from this display client: abort its video pipeline,
    /// close the local window (and any child popups), and keep it alive on the server.
    async fn detach_window(
        &mut self,
        send: &mut quinn::SendStream,
        window_id: WindowId,
    ) -> Result<()> {
        self.detached_windows
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(window_id);
        if let Some(pipeline) = self.video_pipelines.remove(&window_id) {
            pipeline.task.abort();
        }
        self.close_child_popups(send, window_id).await?;
        if self.announced_windows.remove(&window_id) {
            write_control_message(send, &ControlMessage::WindowClosed { window_id }).await?;
        }
        write_control_message(
            send,
            &ControlMessage::WindowDetached {
                window_id,
                detached: true,
            },
        )
        .await
    }

    async fn close_child_popups(
        &mut self,
        send: &mut quinn::SendStream,
        root_parent_id: WindowId,
    ) -> Result<()> {
        let mut parents = vec![root_parent_id];
        while let Some(parent_id) = parents.pop() {
            let child_popups: Vec<WindowId> = self
                .popup_parents
                .iter()
                .filter_map(|(&pid, &parent)| (parent == parent_id).then_some(pid))
                .collect();
            for popup_id in child_popups {
                self.popup_parents.remove(&popup_id);
                self.popup_encoders.remove(&popup_id);
                if self.announced_windows.remove(&popup_id) {
                    write_control_message(
                        send,
                        &ControlMessage::WindowClosed {
                            window_id: popup_id,
                        },
                    )
                    .await?;
                }
                parents.push(popup_id);
            }
        }
        Ok(())
    }

    /// Reattach a previously detached remote GUI window and replay its current state and
    /// latest frame from the compositor.
    async fn attach_window(
        &mut self,
        send: &mut quinn::SendStream,
        cmd_tx: &calloop::channel::Sender<CompositorCommand>,
        window_id: WindowId,
    ) -> Result<()> {
        self.detached_windows
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&window_id);
        write_control_message(
            send,
            &ControlMessage::WindowDetached {
                window_id,
                detached: false,
            },
        )
        .await?;
        let (reply_tx, reply_rx) = oneshot::channel();
        if cmd_tx
            .send(CompositorCommand::SnapshotWindow {
                window_id,
                reply: reply_tx,
            })
            .is_err()
        {
            return Ok(());
        }
        if let Ok(events) = reply_rx.await {
            for ev in events {
                self.forward(send, ev).await?;
            }
        }
        Ok(())
    }

    /// The popup whose pending progressive refresh is due next, and how long until it is.
    fn next_popup_refresh(&self) -> Option<(WindowId, Duration)> {
        self.popup_encoders
            .iter()
            .filter_map(|(&wid, st)| {
                let stage = st.encoder.pending_refresh_stage()?;
                let target_delay = match stage {
                    oriel_proto::smart_tile::RefreshStage::FastDct => POPUP_STAGE1_REFRESH_DELAY,
                    oriel_proto::smart_tile::RefreshStage::Lossless => POPUP_IDLE_REFRESH_DELAY,
                };
                let stage_wait = target_delay.saturating_sub(st.last_update.elapsed());
                let pace_wait = st.last_refresh_sent.map_or(Duration::ZERO, |t| {
                    POPUP_REFRESH_CHUNK_PACING.saturating_sub(t.elapsed())
                });
                Some((wid, stage_wait.max(pace_wait)))
            })
            .min_by_key(|&(_, wait)| wait)
    }

    async fn send_popup_lossless_refresh(
        &mut self,
        send: &mut quinn::SendStream,
        wid: WindowId,
    ) -> Result<()> {
        let pts_ns = self.session_start.elapsed().as_nanos() as u64;
        let Some(st) = self.popup_encoders.get_mut(&wid) else {
            return Ok(());
        };
        let Some(frame) = st
            .encoder
            .encode_lossless_refresh(st.width, st.height, pts_ns)
        else {
            st.last_refresh_sent = Some(Instant::now());
            return Ok(());
        };
        st.last_refresh_sent = Some(Instant::now());
        write_control_message(
            send,
            &ControlMessage::PopupFrame {
                window_id: wid,
                width: frame.width,
                height: frame.height,
                logical_width: st.logical_width,
                logical_height: st.logical_height,
                geometry: st.geometry,
                input_bounds: st.input_bounds,
                is_keyframe: frame.is_keyframe,
                bgra: frame.data,
            },
        )
        .await
    }

    fn ack_frame(&self, window_id: WindowId, pts_ns: u64) {
        if let Some(pipeline) = self.video_pipelines.get(&window_id) {
            pipeline.ack_frame(pts_ns);
        }
    }

    fn set_window_resizing(&self, window_id: WindowId, resizing: bool) {
        if let Some(pipeline) = self.video_pipelines.get(&window_id) {
            pipeline.set_resizing(resizing);
        }
    }

    /// Bring the client in line with `snapshot`: retract what it shows that no longer
    /// exists, then replay the snapshot (re-announcing what already exists is idempotent).
    async fn apply_snapshot(
        &mut self,
        send: &mut quinn::SendStream,
        snapshot: Vec<CompositorEvent>,
    ) -> Result<()> {
        let live_toplevels: HashSet<WindowId> = snapshot
            .iter()
            .filter_map(|ev| match ev {
                CompositorEvent::WindowCreated { window_id, .. } => Some(*window_id),
                _ => None,
            })
            .collect();
        let mut detached_now: Vec<WindowId> = {
            let mut detached = self
                .detached_windows
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            detached.retain(|id| live_toplevels.contains(id));
            if self.detach_initial_snapshot {
                detached.extend(live_toplevels.iter().copied());
                self.detach_initial_snapshot = false;
            }
            detached.iter().copied().collect()
        };
        detached_now.sort_unstable();

        let (stale_windows, stale_programs) =
            stale_entries(&self.announced_windows, &self.live_programs, &snapshot);
        for window_id in stale_windows {
            self.forward(send, CompositorEvent::WindowClosed { window_id })
                .await?;
        }
        for (launch_id, name) in stale_programs {
            // The real exit code is unknown; clients only use it to drop the entry.
            self.forward(
                send,
                CompositorEvent::AppState {
                    launch_id,
                    name,
                    state: LaunchState::Exited(0),
                },
            )
            .await?;
        }
        for ev in snapshot {
            self.forward(send, ev).await?;
        }
        for window_id in detached_now {
            write_control_message(
                send,
                &ControlMessage::WindowDetached {
                    window_id,
                    detached: true,
                },
            )
            .await?;
        }
        Ok(())
    }

    async fn forward(&mut self, send: &mut quinn::SendStream, ev: CompositorEvent) -> Result<()> {
        match ev {
            CompositorEvent::WindowCreated {
                window_id,
                title,
                app_id,
                width,
                height,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                self.announced_windows.insert(window_id);
                write_control_message(
                    send,
                    &ControlMessage::WindowCreated {
                        window_id,
                        title,
                        app_id,
                        width,
                        height,
                    },
                )
                .await?;
            }
            CompositorEvent::PopupCreated {
                window_id,
                parent_id,
                x,
                y,
                width,
                height,
            } => {
                if self.is_detached(parent_id) || !self.announced_windows.contains(&parent_id) {
                    return Ok(());
                }
                self.popup_parents.insert(window_id, parent_id);
                self.announced_windows.insert(window_id);
                write_control_message(
                    send,
                    &ControlMessage::PopupCreated {
                        window_id,
                        parent_id,
                        x,
                        y,
                        width,
                        height,
                    },
                )
                .await?;
            }
            CompositorEvent::PopupRepositioned {
                window_id,
                x,
                y,
                width,
                height,
            } => {
                if !self.announced_windows.contains(&window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::PopupRepositioned {
                        window_id,
                        x,
                        y,
                        width,
                        height,
                    },
                )
                .await?;
            }
            CompositorEvent::PopupFrame {
                window_id,
                width,
                height,
                logical_width,
                logical_height,
                geometry,
                input_bounds,
                bgra,
            } => {
                if !self.announced_windows.contains(&window_id) {
                    return Ok(());
                }
                let selected_codec = self.selected_codec;
                let st =
                    self.popup_encoders
                        .entry(window_id)
                        .or_insert_with(|| PopupEncoderState {
                            encoder: WindowVideoEncoder::new(selected_codec),
                            width,
                            height,
                            logical_width,
                            logical_height,
                            geometry,
                            input_bounds,
                            last_update: Instant::now(),
                            last_refresh_sent: None,
                        });
                st.width = width;
                st.height = height;
                st.logical_width = logical_width;
                st.logical_height = logical_height;
                st.geometry = geometry;
                st.input_bounds = input_bounds;
                st.last_update = Instant::now();
                st.last_refresh_sent = None;
                let pts_ns = self.session_start.elapsed().as_nanos() as u64;
                let frame = st.encoder.encode_bgra(width, height, pts_ns, &bgra, 80);
                write_control_message(
                    send,
                    &ControlMessage::PopupFrame {
                        window_id,
                        width: frame.width,
                        height: frame.height,
                        logical_width,
                        logical_height,
                        geometry,
                        input_bounds,
                        is_keyframe: frame.is_keyframe,
                        bgra: frame.data,
                    },
                )
                .await?;
            }
            CompositorEvent::StartMove { window_id } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(send, &ControlMessage::StartMove { window_id }).await?;
            }
            CompositorEvent::StartResize { window_id, edge } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(send, &ControlMessage::StartResize { window_id, edge })
                    .await?;
            }
            CompositorEvent::SetMaximized {
                window_id,
                maximized,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::SetMaximized {
                        window_id,
                        maximized,
                    },
                )
                .await?;
            }
            CompositorEvent::ActivateWindow {
                window_id,
                activation_token,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::ActivateWindow {
                        window_id,
                        activation_token,
                    },
                )
                .await?;
            }
            CompositorEvent::SetMinimized { window_id } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(send, &ControlMessage::SetMinimized { window_id }).await?;
            }
            CompositorEvent::SetFullscreen {
                window_id,
                fullscreen,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::SetFullscreen {
                        window_id,
                        fullscreen,
                    },
                )
                .await?;
            }
            CompositorEvent::AppWindow {
                launch_id,
                window_id,
            } => {
                write_control_message(
                    send,
                    &ControlMessage::AppWindow {
                        launch_id,
                        window_id,
                    },
                )
                .await?;
            }
            CompositorEvent::WindowParent {
                window_id,
                parent_id,
                modal,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::WindowParent {
                        window_id,
                        parent_id,
                        modal,
                    },
                )
                .await?;
            }
            CompositorEvent::ShowWindowMenu { window_id, x, y } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(send, &ControlMessage::ShowWindowMenu { window_id, x, y })
                    .await?;
            }
            CompositorEvent::SetDecorationMode {
                window_id,
                server_side,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::SetDecorationMode {
                        window_id,
                        server_side,
                    },
                )
                .await?;
            }
            CompositorEvent::WindowConfigured {
                window_id,
                width,
                height,
                scale_factor,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::WindowConfigured {
                        window_id,
                        width,
                        height,
                        scale_factor,
                        maximized: false,
                        fullscreen: false,
                        activated: true,
                        tiled: false,
                        resizing: false,
                    },
                )
                .await?;
            }
            CompositorEvent::WindowClosed { window_id } => {
                self.detached_windows
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&window_id);
                self.popup_parents.remove(&window_id);
                if let Some(pipeline) = self.video_pipelines.remove(&window_id) {
                    pipeline.task.abort();
                }
                self.popup_encoders.remove(&window_id);
                if self.announced_windows.remove(&window_id) {
                    write_control_message(send, &ControlMessage::WindowClosed { window_id })
                        .await?;
                }
                self.close_child_popups(send, window_id).await?;
            }
            CompositorEvent::CursorUpdate {
                window_id,
                visible,
                shape_name,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::CursorUpdate {
                        window_id,
                        visible,
                        shape_name,
                    },
                )
                .await?;
            }
            CompositorEvent::CursorBitmap {
                window_id,
                width,
                height,
                logical_width,
                logical_height,
                hotspot_x,
                hotspot_y,
                bgra,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::CursorBitmap {
                        window_id,
                        width,
                        height,
                        logical_width,
                        logical_height,
                        hotspot_x,
                        hotspot_y,
                        bgra,
                    },
                )
                .await?;
            }
            CompositorEvent::TabletToolCursorUpdate {
                tool_id,
                visible,
                shape_name,
            } => {
                write_control_message(
                    send,
                    &ControlMessage::TabletToolCursorUpdate {
                        tool_id,
                        visible,
                        shape_name,
                    },
                )
                .await?;
            }
            CompositorEvent::TabletToolCursorBitmap {
                tool_id,
                width,
                height,
                logical_width,
                logical_height,
                hotspot_x,
                hotspot_y,
                bgra,
            } => {
                write_control_message(
                    send,
                    &ControlMessage::TabletToolCursorBitmap {
                        tool_id,
                        width,
                        height,
                        logical_width,
                        logical_height,
                        hotspot_x,
                        hotspot_y,
                        bgra,
                    },
                )
                .await?;
            }
            ev @ (CompositorEvent::ClipboardOffer { .. } | CompositorEvent::DragOffer { .. }) => {
                let _ = self.clipboard_tx.send(ev);
            }
            CompositorEvent::DragFinished { offer_id } => {
                write_control_message(send, &ControlMessage::DragFinished { offer_id }).await?;
            }
            CompositorEvent::PrimarySelectionText { text } => {
                write_control_message(send, &ControlMessage::PrimarySelectionText { text }).await?;
            }
            CompositorEvent::AppState {
                launch_id,
                name,
                state,
            } => {
                if matches!(state, LaunchState::Exited(_)) {
                    self.live_programs.remove(&launch_id);
                } else {
                    self.live_programs.insert(launch_id, name.clone());
                }
                write_control_message(
                    send,
                    &ControlMessage::AppState {
                        launch_id,
                        name,
                        state,
                    },
                )
                .await?;
            }
            CompositorEvent::FrameCommitted {
                window_id,
                width,
                height,
                logical_width,
                logical_height,
                geometry,
                input_bounds,
                pixels,
                damage,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                let (conn, selected_codec, session_start) =
                    (&self.conn, self.selected_codec, self.session_start);
                if self
                    .video_pipelines
                    .get(&window_id)
                    .is_some_and(|p| p.task.is_finished())
                {
                    warn!(window_id, "respawning finished video pipeline");
                    self.video_pipelines.remove(&window_id);
                }
                let pipeline = self.video_pipelines.entry(window_id).or_insert_with(|| {
                    spawn_window_video_pipeline(
                        window_id,
                        conn.clone(),
                        selected_codec,
                        session_start,
                        self.limits_rx.clone(),
                        Arc::clone(&self.streaming_limiter),
                        Arc::clone(&self.active_audio_streams),
                    )
                });
                pipeline.push_frame(RawVideoFrame {
                    captured_pts_ns: session_start.elapsed().as_nanos() as u64,
                    width,
                    height,
                    logical_width,
                    logical_height,
                    geometry,
                    input_bounds,
                    pixels,
                    damage,
                });
            }
            CompositorEvent::SnapshotTaken { .. } => {}
        }
        Ok(())
    }

    fn shutdown(&mut self) {
        for (_, pipeline) in self.video_pipelines.drain() {
            pipeline.task.abort();
        }
        self.popup_encoders.clear();
        self.popup_parents.clear();
    }
}

/// What a client tracking `announced_windows` and `live_programs` shows that `snapshot`
/// no longer contains: windows/popups to close and programs to mark exited.
fn stale_entries(
    announced_windows: &HashSet<WindowId>,
    live_programs: &HashMap<u64, String>,
    snapshot: &[CompositorEvent],
) -> (Vec<WindowId>, Vec<(u64, String)>) {
    let mut windows = HashSet::new();
    let mut programs = HashSet::new();
    for ev in snapshot {
        match ev {
            CompositorEvent::WindowCreated { window_id, .. }
            | CompositorEvent::PopupCreated { window_id, .. } => {
                windows.insert(*window_id);
            }
            CompositorEvent::AppState {
                launch_id, state, ..
            } if !matches!(state, LaunchState::Exited(_)) => {
                programs.insert(*launch_id);
            }
            _ => {}
        }
    }
    let mut stale_windows: Vec<WindowId> = announced_windows
        .iter()
        .filter(|id| !windows.contains(*id))
        .copied()
        .collect();
    stale_windows.sort_unstable();
    let mut stale_programs: Vec<(u64, String)> = live_programs
        .iter()
        .filter(|(id, _)| !programs.contains(*id))
        .map(|(id, name)| (*id, name.clone()))
        .collect();
    stale_programs.sort_unstable();
    (stale_windows, stale_programs)
}

/// Maximum number of unacknowledged video frames allowed in flight per window.
/// Allows 60 FPS encode/send/decode overlap on heavy panning or rotating frames while keeping
/// latency bounded.
const MAX_IN_FLIGHT_FRAMES: usize = 3;

/// Safety timeout for waiting on a `FrameAck` so a stalled ack can never permanently deadlock a stream.
const FRAME_ACK_TIMEOUT: Duration = Duration::from_millis(400);

struct RawVideoFrame {
    /// Monotonic session-relative capture timestamp stamped when the frame arrives from the compositor.
    captured_pts_ns: u64,
    width: u32,
    height: u32,
    logical_width: u32,
    logical_height: u32,
    geometry: FrameRect,
    input_bounds: FrameRect,
    pixels: crate::gpu::FramePixels,
    /// What changed since the frame before it.
    damage: FrameDamage,
}

struct WindowVideoPipeline {
    latest_frame: Arc<Mutex<Option<RawVideoFrame>>>,
    notify: Arc<Notify>,
    ack_tx: watch::Sender<u64>,
    resizing: Arc<AtomicBool>,
    task: tokio::task::JoinHandle<()>,
}

impl WindowVideoPipeline {
    fn push_frame(&self, mut frame: RawVideoFrame) {
        let mut latest = self.latest_frame.lock().unwrap();
        // A frame replaced before it was encoded still counts: the next encode is relative
        // to the frame encoded before it.
        if let Some(skipped) = latest.take() {
            if (skipped.width, skipped.height) == (frame.width, frame.height) {
                let mut damage = skipped.damage;
                damage.merge(std::mem::take(&mut frame.damage));
                frame.damage = damage;
            } else {
                frame.damage = FrameDamage::Full;
            }
        }
        *latest = Some(frame);
        drop(latest);
        self.notify.notify_one();
    }

    fn ack_frame(&self, pts_ns: u64) {
        self.ack_tx.send_modify(|cur| {
            if pts_ns > *cur {
                *cur = pts_ns;
            }
        });
    }

    fn set_resizing(&self, resizing: bool) {
        let was_resizing = self.resizing.swap(resizing, Ordering::Relaxed);
        if was_resizing && !resizing {
            // Wake the idle loop so pending lossless refinement arms right after a resize drag ends.
            self.notify.notify_one();
        }
    }
}

fn spawn_window_video_pipeline(
    window_id: WindowId,
    conn: quinn::Connection,
    selected_codec: VideoCodec,
    session_start: Instant,
    limits_rx: watch::Receiver<oriel_proto::StreamLimits>,
    streaming_limiter: Arc<oriel_proto::rate_limit::RateLimiter>,
    active_audio_streams: Arc<AtomicUsize>,
) -> WindowVideoPipeline {
    let latest_frame = Arc::new(Mutex::new(None));
    let notify = Arc::new(Notify::new());
    let (ack_tx, ack_rx) = watch::channel(0u64);
    let resizing = Arc::new(AtomicBool::new(false));
    let task = tokio::spawn(run_window_video_pipeline(
        window_id,
        conn,
        selected_codec,
        session_start,
        latest_frame.clone(),
        notify.clone(),
        ack_rx,
        resizing.clone(),
        limits_rx,
        streaming_limiter,
        active_audio_streams,
    ));
    WindowVideoPipeline {
        latest_frame,
        notify,
        ack_tx,
        resizing,
        task,
    }
}

fn prune_acked_pts(in_flight_pts: &mut VecDeque<u64>, acked_pts: u64) {
    while in_flight_pts.front().is_some_and(|&pts| pts <= acked_pts) {
        in_flight_pts.pop_front();
    }
}

const MIN_VIDEO_QUALITY: u8 = 22;
/// Start above the AQ/spectral threshold (82) and below CPU-only 4:4:4 (85) so fast links
/// stay crisp and GPU-batched from the start while real transport congestion backs off.
const INITIAL_VIDEO_QUALITY: u8 = 84;
const CONGESTION_COOLDOWN: Duration = Duration::from_millis(500);
const CEILING_PROBE_STREAK: u32 = 15;
const CEILING_PROBE_STREAK_AUDIO: u32 = 45;

#[derive(Debug, Clone, Copy)]
struct VideoQualityState {
    quality: u8,
    quality_ceiling: u8,
    clean_lossy_streak: u32,
    backpressure_streak: u8,
    /// Exponential probe backoff (`0..=2` -> 45/90/180 frames) while audio is active so
    /// video stays at a stable rate instead of repeatedly probing into packet loss.
    audio_probe_backoff: u8,
}

impl VideoQualityState {
    fn new(max_quality: u8) -> Self {
        let max_q = max_quality.clamp(MIN_VIDEO_QUALITY, 95);
        Self {
            quality: INITIAL_VIDEO_QUALITY.min(max_q),
            quality_ceiling: max_q,
            clean_lossy_streak: 0,
            backpressure_streak: 0,
            audio_probe_backoff: 0,
        }
    }

    fn apply_max_quality(&mut self, max_quality: u8) {
        let max_q = max_quality.clamp(MIN_VIDEO_QUALITY, 95);
        self.quality_ceiling = self.quality_ceiling.min(max_q);
        self.quality = self.quality.min(max_q);
    }
}

#[derive(Debug, Clone, Copy)]
struct VideoQualityInput {
    max_quality: u8,
    used_lossy: bool,
    ack_timed_out: bool,
    send_elapsed: Duration,
    net_queue_delay: Duration,
    delta_lost: u64,
    delta_ce: u64,
    congestion_cooled: bool,
    audio_active: bool,
}

/// Link-agnostic adaptive DCT quality controller driven by QUIC transport signals
/// (`net_queue_delay`, packet loss, ECN/congestion events, and send-stream backpressure)
/// rather than post-decode `FrameAck` latency, so decode-bound frames on loopback,
/// 1 Gbps Ethernet, or Wi-Fi 6 pace frame rate via `MAX_IN_FLIGHT_FRAMES` instead of
/// dropping resolution. Tightens queueing thresholds and slows ceiling probing while
/// audio playback is active so video bursts never starve 20ms Opus audio on weak Wi-Fi.
/// Returns `true` when a congestion cut occurred.
fn step_video_quality(state: &mut VideoQualityState, input: VideoQualityInput) -> bool {
    let max_q = input.max_quality.clamp(MIN_VIDEO_QUALITY, 95);
    state.apply_max_quality(max_q);
    let (mild_send, med_send, hard_send) = if input.audio_active {
        (
            Duration::from_millis(15),
            Duration::from_millis(25),
            Duration::from_millis(50),
        )
    } else {
        (
            Duration::from_millis(20),
            Duration::from_millis(30),
            Duration::from_millis(60),
        )
    };
    let (mild_q, med_q, hard_q, clean_q) = if input.audio_active {
        (
            Duration::from_millis(10),
            Duration::from_millis(20),
            Duration::from_millis(40),
            Duration::from_millis(8),
        )
    } else {
        (
            Duration::from_millis(15),
            Duration::from_millis(30),
            Duration::from_millis(65),
            Duration::from_millis(12),
        )
    };
    let send_stalled = input.send_elapsed > mild_send;
    if input.net_queue_delay > mild_q || send_stalled {
        state.backpressure_streak = state.backpressure_streak.saturating_add(1);
    } else {
        state.backpressure_streak = 0;
    }

    if input.ack_timed_out
        || input.send_elapsed > hard_send
        || input.net_queue_delay > hard_q
        || input.delta_lost >= 3
    {
        state.quality_ceiling = state.quality.saturating_sub(6).max(MIN_VIDEO_QUALITY);
        state.quality = state.quality.saturating_sub(14).max(MIN_VIDEO_QUALITY);
        state.clean_lossy_streak = 0;
        state.backpressure_streak = 0;
        if input.audio_active {
            state.audio_probe_backoff = state.audio_probe_backoff.saturating_add(1).min(2);
        }
        return true;
    }
    if input.send_elapsed > med_send
        || input.net_queue_delay > med_q
        || input.delta_lost > 0
        || input.delta_ce > 0
    {
        state.quality_ceiling = state.quality.saturating_sub(3).max(MIN_VIDEO_QUALITY);
        state.quality = state.quality.saturating_sub(8).max(MIN_VIDEO_QUALITY);
        state.clean_lossy_streak = 0;
        state.backpressure_streak = 0;
        if input.audio_active {
            state.audio_probe_backoff = state.audio_probe_backoff.saturating_add(1).min(2);
        }
        return true;
    }
    if input.used_lossy && state.backpressure_streak >= 3 {
        state.quality_ceiling = state.quality.saturating_sub(2).max(MIN_VIDEO_QUALITY);
        state.quality = state.quality.saturating_sub(4).max(MIN_VIDEO_QUALITY);
        state.clean_lossy_streak = 0;
        state.backpressure_streak = 0;
        return true;
    }
    let probe_streak = if input.audio_active {
        CEILING_PROBE_STREAK_AUDIO << state.audio_probe_backoff
    } else {
        CEILING_PROBE_STREAK
    };
    if input.used_lossy
        && input.delta_lost == 0
        && input.delta_ce == 0
        && !send_stalled
        && input.net_queue_delay <= clean_q
        && input.congestion_cooled
    {
        state.clean_lossy_streak = state.clean_lossy_streak.saturating_add(1);
        if state.quality < state.quality_ceiling {
            if state.clean_lossy_streak.is_multiple_of(2) {
                state.quality = (state.quality + 2).min(state.quality_ceiling);
            }
        } else if state.clean_lossy_streak >= probe_streak {
            // Probe above the last congestion point so video recovers out of Half-Res
            // cleanly when bandwidth headroom returns.
            state.clean_lossy_streak = 0;
            state.quality_ceiling = (state.quality_ceiling + 2).min(max_q);
            state.quality = (state.quality + 2).min(state.quality_ceiling);
            state.audio_probe_backoff = state.audio_probe_backoff.saturating_sub(1);
        }
    }
    false
}

async fn run_window_video_pipeline(
    window_id: WindowId,
    conn: quinn::Connection,
    selected_codec: VideoCodec,
    session_start: Instant,
    latest_frame: Arc<Mutex<Option<RawVideoFrame>>>,
    notify: Arc<Notify>,
    mut ack_rx: watch::Receiver<u64>,
    resizing: Arc<AtomicBool>,
    limits_rx: watch::Receiver<oriel_proto::StreamLimits>,
    streaming_limiter: Arc<oriel_proto::rate_limit::RateLimiter>,
    active_audio_streams: Arc<AtomicUsize>,
) {
    let mut stream = match conn.open_uni().await {
        Ok(s) => s,
        Err(err) => {
            warn!(window_id, error = %err, "failed to open video uni stream");
            return;
        }
    };
    let _ = stream.set_priority(0);
    if let Err(err) = write_stream_header(
        &mut stream,
        &StreamHeader::Video {
            window_id,
            codec: selected_codec,
        },
    )
    .await
    {
        warn!(window_id, error = %err, "failed to write video StreamHeader");
        return;
    }

    let mut encoder = Some(WindowVideoEncoder::new(selected_codec));
    let mut in_flight_pts: VecDeque<u64> = VecDeque::new();
    let mut last_pts_ns: u64 = 0;
    let mut qstate = VideoQualityState::new(limits_rx.borrow().max_video_quality);
    let mut last_congestion: Option<Instant> = None;
    let mut last_dims: Option<(u32, u32, u32, u32, FrameRect, FrameRect)> = None;
    let mut last_motion_frame_at = Instant::now();
    let initial_stats = conn.stats().path;
    let mut prev_lost_packets = initial_stats.lost_packets;
    let mut prev_congestion_events = initial_stats.congestion_events;
    let initial_rtt = if !initial_stats.min_rtt.is_zero() {
        initial_stats.min_rtt
    } else {
        initial_stats.rtt
    };
    let mut net_min_rtt = initial_rtt.clamp(Duration::from_micros(100), Duration::from_millis(120));
    let mut min_rtt_sample_at = Instant::now();
    let mut refining_stage: Option<oriel_proto::smart_tile::RefreshStage> = None;
    // After a failed encode, the next frame's damage no longer describes what the encoder has.
    let mut damage_valid = true;
    const STAGE1_REFRESH_DELAY: Duration = Duration::from_millis(35);
    const IDLE_REFRESH_DELAY: Duration = Duration::from_millis(120);

    loop {
        // 1. Wait until a new frame is available in the 1-slot mailbox,
        //    or stream 2-stage progressive refinement (35ms Full-Res Q80 de-blur, 120ms lossless lock-in).
        let mut do_idle_refresh = false;
        loop {
            let notified = notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if latest_frame.lock().unwrap().is_some() {
                refining_stage = None;
                break;
            }
            let pending_stage = if !resizing.load(Ordering::Relaxed) && last_dims.is_some() {
                encoder.as_ref().and_then(|e| e.pending_refresh_stage())
            } else {
                None
            };
            if let Some(stage) = pending_stage {
                let target_delay = match stage {
                    oriel_proto::smart_tile::RefreshStage::FastDct => STAGE1_REFRESH_DELAY,
                    oriel_proto::smart_tile::RefreshStage::Lossless => IDLE_REFRESH_DELAY,
                };
                let wait = if refining_stage == Some(stage) {
                    Duration::ZERO
                } else {
                    target_delay.saturating_sub(last_motion_frame_at.elapsed())
                };
                if wait.is_zero() {
                    refining_stage = Some(stage);
                    do_idle_refresh = true;
                    break;
                }
                tokio::select! {
                    _ = notified => {}
                    res = ack_rx.changed() => {
                        if res.is_err() {
                            let _ = stream.finish();
                            return;
                        }
                        prune_acked_pts(&mut in_flight_pts, *ack_rx.borrow_and_update());
                    }
                    _ = tokio::time::sleep(wait) => {
                        if latest_frame.lock().unwrap().is_none() {
                            refining_stage = Some(stage);
                            do_idle_refresh = true;
                            break;
                        }
                    }
                }
            } else {
                tokio::select! {
                    _ = notified => {}
                    res = ack_rx.changed() => {
                        if res.is_err() {
                            let _ = stream.finish();
                            return;
                        }
                        prune_acked_pts(&mut in_flight_pts, *ack_rx.borrow_and_update());
                    }
                }
            }
        }

        // 2. Enforce end-to-end in-flight frame cap before taking/encoding the newest frame.
        //    Any newer frames arriving while waiting overwrite `latest_frame` in place.
        prune_acked_pts(&mut in_flight_pts, *ack_rx.borrow_and_update());
        let mut experienced_backpressure = false;
        let mut ack_timed_out = false;
        let ack_wait_start = Instant::now();
        let live_stats = conn.stats().path;
        let live_queue_delay = live_stats.rtt.saturating_sub(net_min_rtt);
        let audio_active = active_audio_streams.load(Ordering::Relaxed) > 0;
        let congested_hold = if audio_active {
            Duration::from_secs(4)
        } else {
            Duration::from_secs(2)
        };
        let recently_congested = last_congestion.is_some_and(|t| t.elapsed() < congested_hold);
        let max_in_flight = if resizing.load(Ordering::Relaxed)
            || recently_congested
            || (audio_active && live_queue_delay > Duration::from_millis(10))
        {
            1
        } else if net_min_rtt > Duration::from_millis(40) {
            3
        } else {
            MAX_IN_FLIGHT_FRAMES
        };
        while in_flight_pts.len() >= max_in_flight {
            experienced_backpressure = true;
            match tokio::time::timeout(FRAME_ACK_TIMEOUT, ack_rx.changed()).await {
                Ok(Ok(())) => {
                    prune_acked_pts(&mut in_flight_pts, *ack_rx.borrow_and_update());
                }
                Ok(Err(_)) => {
                    let _ = stream.finish();
                    return;
                }
                Err(_) => {
                    ack_timed_out = true;
                    in_flight_pts.pop_front();
                }
            }
        }
        let ack_wait_elapsed = if experienced_backpressure {
            ack_wait_start.elapsed()
        } else {
            Duration::ZERO
        };

        let encode_start = Instant::now();
        // Rectangles the frame's damage named; `None` for full damage or an idle refresh.
        let mut damage_rects: Option<usize> = None;
        let prev_motion_frame_at = last_motion_frame_at;
        let mut dims_changed = false;
        let (logical_width, logical_height, geometry, input_bounds, frame) = if do_idle_refresh {
            // Re-check mailbox in case a new frame arrived while waiting for credit.
            if latest_frame.lock().unwrap().is_some() {
                refining_stage = None;
                continue;
            }
            let Some((lw_phys, lh_phys, log_w, log_h, geometry, input_bounds)) = last_dims else {
                refining_stage = None;
                continue;
            };
            let pts_ns =
                (session_start.elapsed().as_nanos() as u64).max(last_pts_ns.saturating_add(1));
            let mut enc = encoder.take().unwrap();
            let encoded_res = tokio::task::spawn_blocking(move || {
                let frame = enc.encode_lossless_refresh(lw_phys, lh_phys, pts_ns);
                (enc, frame)
            })
            .await;
            let (enc, frame_opt) = match encoded_res {
                Ok(pair) => pair,
                Err(err) => {
                    warn!(window_id, error = %err, "video lossless refresh task panicked");
                    let _ = stream.finish();
                    return;
                }
            };
            let next_stage = enc.pending_refresh_stage();
            encoder = Some(enc);
            if next_stage.is_none() {
                refining_stage = None;
                let max_q = limits_rx
                    .borrow()
                    .max_video_quality
                    .clamp(MIN_VIDEO_QUALITY, 95);
                qstate.quality_ceiling = qstate.quality_ceiling.saturating_add(12).min(max_q);
                if !experienced_backpressure
                    && last_congestion.is_none_or(|t| t.elapsed() >= CONGESTION_COOLDOWN)
                {
                    qstate.quality = qstate
                        .quality
                        .saturating_add(20)
                        .min(qstate.quality_ceiling);
                }
            } else if next_stage != refining_stage {
                // Stage 1 finished; wait until `IDLE_REFRESH_DELAY` before Stage 2 lossless lock-in.
                refining_stage = None;
            }
            let Some(frame) = frame_opt else {
                refining_stage = None;
                last_motion_frame_at = Instant::now();
                continue;
            };
            last_pts_ns = pts_ns;
            (log_w, log_h, geometry, input_bounds, frame)
        } else {
            // 3. Take the latest frame AFTER acquiring credit so stale intermediate frames are skipped.
            let Some(raw) = latest_frame.lock().unwrap().take() else {
                continue;
            };
            // If the window was idle for >= 1.5s without recent congestion, restore quality so a
            // past burst never leaves the window stuck in low-quality mode. While audio is active
            // on a link that has already seen congestion, wait longer and keep the proven ceiling
            // so scrolling bursts don't repeatedly re-flood the link.
            const IDLE_QUALITY_RESET: Duration = Duration::from_millis(1500);
            const IDLE_QUALITY_RESET_AUDIO_CONGESTED: Duration = Duration::from_secs(6);
            let idle_reset_delay = if audio_active && last_congestion.is_some() {
                IDLE_QUALITY_RESET_AUDIO_CONGESTED
            } else {
                IDLE_QUALITY_RESET
            };
            if last_motion_frame_at.elapsed() >= idle_reset_delay
                && last_congestion.is_none_or(|t| t.elapsed() >= idle_reset_delay)
            {
                let max_q = limits_rx
                    .borrow()
                    .max_video_quality
                    .clamp(MIN_VIDEO_QUALITY, 95);
                if !(audio_active && last_congestion.is_some()) {
                    qstate.quality_ceiling = max_q;
                }
                qstate.quality = qstate
                    .quality
                    .max(INITIAL_VIDEO_QUALITY.min(qstate.quality_ceiling))
                    .min(qstate.quality_ceiling);
                qstate.clean_lossy_streak = 0;
                qstate.backpressure_streak = 0;
            }
            let max_q = limits_rx
                .borrow()
                .max_video_quality
                .clamp(MIN_VIDEO_QUALITY, 95);
            qstate.apply_max_quality(max_q);
            last_motion_frame_at = Instant::now();
            let pts_ns = raw.captured_pts_ns.max(last_pts_ns.saturating_add(1));
            last_pts_ns = pts_ns;
            let logical_width = raw.logical_width;
            let logical_height = raw.logical_height;
            let (geometry, input_bounds) = (raw.geometry, raw.input_bounds);
            dims_changed = last_dims.is_none_or(|(_, _, lw, lh, g, ib)| {
                lw != logical_width || lh != logical_height || g != geometry || ib != input_bounds
            });
            last_dims = Some((
                raw.width,
                raw.height,
                logical_width,
                logical_height,
                geometry,
                input_bounds,
            ));

            // 4. Encode off the async runtime thread so control/input latency stays unaffected.
            let mut enc = encoder.take().unwrap();
            enc.set_resizing(resizing.load(Ordering::Relaxed));
            let q = qstate.quality;
            let damage = if damage_valid {
                raw.damage
            } else {
                FrameDamage::Full
            };
            if let FrameDamage::Rects(rects) = &damage {
                damage_rects = Some(rects.len());
            }
            let encoded_res = tokio::task::spawn_blocking(move || {
                let res = enc.encode_frame(raw.width, raw.height, pts_ns, &raw.pixels, &damage, q);
                (enc, res)
            })
            .await;
            let (enc, frame_res) = match encoded_res {
                Ok(pair) => pair,
                Err(err) => {
                    warn!(window_id, error = %err, "video encoder task panicked");
                    let _ = stream.finish();
                    return;
                }
            };
            encoder = Some(enc);
            damage_valid = frame_res.is_ok();
            let frame = match frame_res {
                Ok(f) => f,
                Err(err) => {
                    warn!(window_id, error = %format!("{err:#}"), "video frame encode failed");
                    continue;
                }
            };
            (logical_width, logical_height, geometry, input_bounds, frame)
        };
        let encode_elapsed = encode_start.elapsed();

        // Skip empty no-op delta frames so they never consume an in-flight credit slot, wake the
        // client decoder, or reset the client frame pacer's interval anchor.
        if !do_idle_refresh
            && !frame.is_keyframe
            && frame.dirty_tiles == 0
            && !frame.had_copy_rect
            && !dims_changed
        {
            last_motion_frame_at = prev_motion_frame_at;
            continue;
        }

        // 5. Write encoded frame to the per-window QUIC stream and adapt DCT quality dynamically.
        let Ok(payload_len) = u32::try_from(frame.data.len()) else {
            warn!(
                window_id,
                bytes = frame.data.len(),
                "encoded video frame exceeds u32::MAX; dropping"
            );
            continue;
        };
        if frame.data.len() > MAX_VIDEO_FRAME_BYTES {
            warn!(
                window_id,
                bytes = frame.data.len(),
                max = MAX_VIDEO_FRAME_BYTES,
                "encoded video frame exceeds MAX_VIDEO_FRAME_BYTES; dropping"
            );
            continue;
        }
        let hdr = VideoFrameHeader {
            pts_ns: frame.pts_ns,
            width: frame.width,
            height: frame.height,
            logical_width,
            logical_height,
            geometry,
            input_bounds,
            is_keyframe: frame.is_keyframe,
            payload_len,
        };
        // Tiny interactive updates (e.g. typed characters, blinking cursors) skip shared
        // bandwidth-cap debt so another window's large frame never adds up to 500ms of lag.
        const INTERACTIVE_FRAME_BYTES: usize = 8 * 1024;
        let limit_wait = if frame.data.len() > INTERACTIVE_FRAME_BYTES {
            streaming_limiter.acquire(frame.data.len()).await
        } else {
            Duration::ZERO
        };
        let send_start = Instant::now();
        // When audio is playing over a recently congested link, spread medium/large frames
        // (> 24 KiB) into 16 KiB slices every 6ms so Quinn's audio datagrams interleave cleanly
        // instead of getting dropped in a single burst over weak Wi-Fi.
        let pace = (audio_active && recently_congested && frame.data.len() > 24 * 1024)
            .then_some((16 * 1024, Duration::from_millis(6)));
        if let Err(err) =
            oriel_proto::write_video_frame_paced(&mut stream, &hdr, &frame.data, pace).await
        {
            warn!(window_id, error = %err, "failed to write video frame");
            return;
        }
        let send_elapsed = if pace.is_some() {
            limit_wait
        } else {
            limit_wait + send_start.elapsed()
        };
        let path_stats = conn.stats().path;
        let now = Instant::now();
        let sample_rtt = if !path_stats.min_rtt.is_zero() {
            path_stats.min_rtt
        } else {
            path_stats.rtt
        };
        if sample_rtt < net_min_rtt || min_rtt_sample_at.elapsed() >= Duration::from_secs(30) {
            net_min_rtt = sample_rtt.clamp(Duration::from_micros(100), Duration::from_millis(120));
            min_rtt_sample_at = now;
        }
        let net_queue_delay = path_stats.rtt.saturating_sub(net_min_rtt);
        let delta_lost = path_stats.lost_packets.saturating_sub(prev_lost_packets);
        let delta_ce = path_stats
            .congestion_events
            .saturating_sub(prev_congestion_events);
        prev_lost_packets = path_stats.lost_packets;
        prev_congestion_events = path_stats.congestion_events;
        let enc_stats = encoder
            .as_ref()
            .map(|e| e.last_frame_stats())
            .unwrap_or_default();
        tracing::debug!(
            window_id,
            w = frame.width,
            h = frame.height,
            copy_rect = frame.had_copy_rect,
            dirty_tiles = frame.dirty_tiles,
            gpu_tiles = enc_stats.gpu_tiles,
            ext_tiles = enc_stats.extract_tiles,
            part_tiles = enc_stats.partial_border_tiles,
            settled_tiles = enc_stats.settled_tiles,
            ?damage_rects,
            refresh = do_idle_refresh,
            lossy = frame.used_lossy,
            quality = qstate.quality,
            bytes = frame.data.len(),
            net_rtt_ms = path_stats.rtt.as_millis() as u64,
            net_q_ms = net_queue_delay.as_millis() as u64,
            lost = delta_lost,
            ce = delta_ce,
            ack_wait_ms = ack_wait_elapsed.as_millis() as u64,
            encode_ms = encode_elapsed.as_millis() as u64,
            send_ms = send_elapsed.as_millis() as u64,
            "sent video frame"
        );
        if !do_idle_refresh {
            let congestion_cooled =
                last_congestion.is_none_or(|t| t.elapsed() >= CONGESTION_COOLDOWN);
            if step_video_quality(
                &mut qstate,
                VideoQualityInput {
                    max_quality: limits_rx.borrow().max_video_quality,
                    used_lossy: frame.used_lossy,
                    ack_timed_out,
                    send_elapsed,
                    net_queue_delay,
                    delta_lost,
                    delta_ce,
                    congestion_cooled,
                    audio_active,
                },
            ) {
                last_congestion = Some(now);
            }
        }

        // Track the exact wire `hdr.pts_ns` that the client echoes in `FrameAck`.
        debug_assert!(in_flight_pts.back().is_none_or(|&prev| hdr.pts_ns > prev));
        in_flight_pts.push_back(hdr.pts_ns);
        prune_acked_pts(&mut in_flight_pts, *ack_rx.borrow_and_update());
    }
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize().into()
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unauthenticated_peers_are_counted_by_address_or_ipv6_64() {
        let src = |s: &str| auth_source(s.parse().unwrap());
        assert_eq!(src("192.0.2.1:1"), src("192.0.2.1:2"));
        assert_ne!(src("192.0.2.1:1"), src("192.0.2.2:1"));
        // Over a dual-stack socket an IPv4 peer arrives as an IPv4-mapped address.
        assert_eq!(src("[::ffff:192.0.2.1]:1"), src("192.0.2.1:1"));
        assert_eq!(src("[2001:db8:1:2::1]:1"), src("[2001:db8:1:2:ffff::9]:1"));
        assert_ne!(src("[2001:db8:1:2::1]:1"), src("[2001:db8:1:3::1]:1"));
    }

    #[test]
    fn video_quality_uses_transport_congestion_and_ignores_decode_only_latency() {
        let default_max = oriel_proto::StreamLimits::default().max_video_quality;
        let mut st = VideoQualityState::new(default_max);
        let uncongested = VideoQualityInput {
            max_quality: default_max,
            used_lossy: true,
            ack_timed_out: false,
            send_elapsed: Duration::from_millis(1),
            net_queue_delay: Duration::from_millis(1),
            delta_lost: 0,
            delta_ce: 0,
            congestion_cooled: true,
            audio_active: false,
        };
        assert!(!step_video_quality(&mut st, uncongested));
        assert_eq!(st.quality, INITIAL_VIDEO_QUALITY);

        // Mild sustained network queueing cuts quality after 3 frames.
        let mild = VideoQualityInput {
            net_queue_delay: Duration::from_millis(18),
            ..uncongested
        };
        assert!(!step_video_quality(&mut st, mild));
        assert!(!step_video_quality(&mut st, mild));
        assert!(step_video_quality(&mut st, mild));
        let after_mild = st.quality;
        assert!(after_mild < INITIAL_VIDEO_QUALITY);

        // Packet loss cuts immediately.
        let loss = VideoQualityInput {
            delta_lost: 1,
            ..uncongested
        };
        assert!(step_video_quality(&mut st, loss));
        assert!(st.quality < after_mild);

        // Uncongested transport climbs back toward configured max quality without a byte cap.
        for _ in 0..160 {
            assert!(!step_video_quality(&mut st, uncongested));
        }
        assert_eq!(st.quality, default_max);
        assert_eq!(st.quality_ceiling, default_max);

        // Lowering max_quality clamps both quality and ceiling immediately.
        let capped = VideoQualityInput {
            max_quality: 72,
            ..uncongested
        };
        assert!(!step_video_quality(&mut st, capped));
        assert_eq!(st.quality, 72);
        assert_eq!(st.quality_ceiling, 72);

        // With active audio, 22ms queueing cuts immediately instead of waiting 3 frames.
        let audio_q = VideoQualityInput {
            net_queue_delay: Duration::from_millis(22),
            audio_active: true,
            ..capped
        };
        assert!(step_video_quality(&mut st, audio_q));
        assert!(st.quality < 72);
    }

    fn grant(expires: Instant, client_fp: Option<&str>) -> TokenGrant {
        TokenGrant {
            expires,
            client_fp: client_fp.map(str::to_string),
        }
    }

    #[test]
    fn single_use_and_expiring_tokens() {
        let map = Mutex::new(HashMap::new());
        {
            let mut guard = map.lock().unwrap();
            let later = Instant::now() + Duration::from_secs(60);
            guard.insert("valid".to_string(), grant(later, None));
            guard.insert(
                "expired".to_string(),
                grant(Instant::now() - Duration::from_secs(1), None),
            );
        }

        // First use of valid token succeeds; second use fails (single-use). An unbound token
        // does not care whether a client certificate was presented.
        assert!(consume_token(&map, "valid", Some("ab")));
        assert!(!consume_token(&map, "valid", None));

        // Expired token is rejected and pruned.
        assert!(!consume_token(&map, "expired", None));
        assert!(!consume_token(&map, "nonexistent", None));
        assert!(map.lock().unwrap().is_empty());
    }

    #[test]
    fn bound_tokens_need_the_bound_certificate() {
        let map = Mutex::new(HashMap::new());
        let later = Instant::now() + Duration::from_secs(60);
        map.lock()
            .unwrap()
            .insert("bound".to_string(), grant(later, Some("aa")));

        // Wrong or missing certificate: rejected, and the token stays usable.
        assert!(!consume_token(&map, "bound", None));
        assert!(!consume_token(&map, "bound", Some("bb")));
        assert!(consume_token(&map, "bound", Some("aa")));
        assert!(!consume_token(&map, "bound", Some("aa")));
    }

    #[test]
    fn listen_specs_parse_and_round_trip() {
        let any_v4 = ListenSpec {
            ip: "0.0.0.0".parse().unwrap(),
            ports: None,
        };
        let cases = [
            ("0.0.0.0", any_v4, "0.0.0.0"),
            ("0.0.0.0:0", any_v4, "0.0.0.0"),
            (
                "127.0.0.1:7443",
                ListenSpec {
                    ip: "127.0.0.1".parse().unwrap(),
                    ports: Some("7443".parse().unwrap()),
                },
                "127.0.0.1:7443",
            ),
            (
                "0.0.0.0:7443-7462",
                ListenSpec {
                    ports: Some("7443-7462".parse().unwrap()),
                    ..any_v4
                },
                "0.0.0.0:7443-7462",
            ),
            (
                "::",
                ListenSpec {
                    ip: "::".parse().unwrap(),
                    ports: None,
                },
                "[::]",
            ),
            (
                "[::1]:7443-7444",
                ListenSpec {
                    ip: "::1".parse().unwrap(),
                    ports: Some("7443-7444".parse().unwrap()),
                },
                "[::1]:7443-7444",
            ),
        ];
        for (input, spec, display) in cases {
            let parsed: ListenSpec = input.parse().unwrap();
            assert_eq!(parsed, spec, "{input}");
            assert_eq!(parsed.to_string(), display, "{input}");
            assert_eq!(display.parse::<ListenSpec>().unwrap(), spec, "{display}");
        }
        for bad in [
            "",
            "7443",
            "host:7443",
            "0.0.0.0:",
            "0.0.0.0:9-1",
            "[::1",
            "[::1]7443",
        ] {
            assert!(
                bad.parse::<ListenSpec>().is_err(),
                "{bad:?} should not parse"
            );
        }
    }

    fn test_server_config() -> ServerConfig {
        generate_ephemeral_credentials("t".into(), Duration::from_secs(1))
            .unwrap()
            .server_config
    }

    fn listen(spec: &str) -> ListenSpec {
        spec.parse().unwrap()
    }

    #[tokio::test]
    async fn bind_endpoint_stays_inside_the_requested_ports() {
        let any = bind_endpoint(test_server_config(), listen("127.0.0.1")).unwrap();
        let taken = any.local_addr().unwrap().port();
        assert_ne!(taken, 0);

        // A single port that is taken fails instead of falling back to another port.
        let err = bind_endpoint(test_server_config(), listen(&format!("127.0.0.1:{taken}")))
            .err()
            .unwrap();
        assert!(err.to_string().contains("already in use"), "{err:#}");

        // A range skips the taken port and stays inside the range.
        let end = taken.saturating_add(8);
        let ranged = bind_endpoint(
            test_server_config(),
            listen(&format!("127.0.0.1:{taken}-{end}")),
        )
        .unwrap();
        let port = ranged.local_addr().unwrap().port();
        assert!(port > taken && port <= end, "bound {port}");
    }

    fn app_state(launch_id: u64, state: LaunchState) -> CompositorEvent {
        CompositorEvent::AppState {
            launch_id,
            name: format!("app {launch_id}"),
            state,
        }
    }

    #[test]
    fn stale_entries_are_what_the_client_shows_but_the_snapshot_lacks() {
        let announced = HashSet::from([1, 2, 3, 4]);
        let live = HashMap::from([
            (10, "app 10".to_string()),
            (11, "app 11".to_string()),
            (12, "app 12".to_string()),
        ]);
        let snapshot = vec![
            CompositorEvent::WindowCreated {
                window_id: 1,
                title: String::new(),
                app_id: String::new(),
                width: 1,
                height: 1,
            },
            CompositorEvent::PopupCreated {
                window_id: 3,
                parent_id: 1,
                x: 0,
                y: 0,
                width: 1,
                height: 1,
            },
            // New since the client last heard: not stale, just announced by the replay.
            CompositorEvent::WindowCreated {
                window_id: 5,
                title: String::new(),
                app_id: String::new(),
                width: 1,
                height: 1,
            },
            app_state(10, LaunchState::Running),
            app_state(12, LaunchState::Exited(0)),
        ];

        let (windows, programs) = stale_entries(&announced, &live, &snapshot);
        assert_eq!(windows, vec![2, 4]);
        assert_eq!(
            programs,
            vec![(11, "app 11".to_string()), (12, "app 12".to_string())]
        );
    }

    fn superseder(flag: &Arc<std::sync::atomic::AtomicBool>) -> Box<dyn FnOnce() + Send> {
        let flag = Arc::clone(flag);
        Box::new(move || flag.store(true, Ordering::SeqCst))
    }

    #[tokio::test]
    async fn new_display_client_supersedes_and_waits_for_the_previous_one() {
        let slot = Arc::new(Mutex::new(DisplaySlot::default()));
        let addr: SocketAddr = "127.0.0.1:1".parse().unwrap();
        let first_closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let first = take_over_display(&slot, addr, superseder(&first_closed)).await;
        assert!(!first.superseded());

        let second_closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let takeover = {
            let slot = Arc::clone(&slot);
            let closed = Arc::clone(&second_closed);
            tokio::spawn(async move { take_over_display(&slot, addr, superseder(&closed)).await })
        };
        // The first client is told to go away, and the second waits for it to tear down.
        while !first_closed.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!takeover.is_finished());
        assert!(first.superseded());

        // Releasing the first lease lets the second through without freeing its slot.
        drop(first);
        let second = takeover.await.unwrap();
        assert!(!second.superseded());
        assert!(!second_closed.load(Ordering::SeqCst));

        drop(second);
        assert!(slot.lock().unwrap().active.is_none());
    }

    #[test]
    fn prune_acked_pts_pops_up_to_acked_timestamp() {
        let mut q = VecDeque::from([10, 20, 30, 40]);
        prune_acked_pts(&mut q, 5);
        assert_eq!(q, VecDeque::from([10, 20, 30, 40]));

        prune_acked_pts(&mut q, 20);
        assert_eq!(q, VecDeque::from([30, 40]));

        prune_acked_pts(&mut q, 100);
        assert!(q.is_empty());
    }

    fn test_frame_event(window_id: WindowId, bytes: Arc<Vec<u8>>) -> CompositorEvent {
        let rect = FrameRect {
            x: 0,
            y: 0,
            width: 4,
            height: 4,
        };
        CompositorEvent::FrameCommitted {
            window_id,
            width: 4,
            height: 4,
            logical_width: 4,
            logical_height: 4,
            geometry: rect,
            input_bounds: rect,
            pixels: crate::gpu::FramePixels::Cpu(bytes),
            damage: FrameDamage::Full,
        }
    }

    #[tokio::test]
    async fn event_bus_drops_superseded_closed_and_idle_frames() {
        let bus = EventBus::new(256);

        // No subscriber: frames are dropped immediately.
        let idle = Arc::new(vec![0u8; 64]);
        let idle_weak = Arc::downgrade(&idle);
        bus.publish(test_frame_event(1, idle));
        assert!(idle_weak.upgrade().is_none());

        // With a subscriber: unread frames coalesce in place and drop the older buffer.
        let mut sub = bus.subscribe();
        let f1 = Arc::new(vec![1u8; 64]);
        let f1_weak = Arc::downgrade(&f1);
        let f2 = Arc::new(vec![2u8; 64]);
        let f2_weak = Arc::downgrade(&f2);
        bus.publish(test_frame_event(1, f1));
        bus.publish(test_frame_event(1, f2));
        assert!(f1_weak.upgrade().is_none());
        assert!(f2_weak.upgrade().is_some());

        // Consuming clears the slot immediately rather than pinning it in the ring buffer.
        match sub.recv().await.unwrap() {
            CompositorEvent::FrameCommitted {
                pixels: crate::gpu::FramePixels::Cpu(got),
                ..
            } => assert_eq!(got[0], 2),
            other => panic!("unexpected event: {other:?}"),
        }
        assert!(f2_weak.upgrade().is_none());

        // WindowClosed drops any unread frame for that window immediately.
        let f3 = Arc::new(vec![3u8; 64]);
        let f3_weak = Arc::downgrade(&f3);
        bus.publish(test_frame_event(1, f3));
        assert!(f3_weak.upgrade().is_some());
        bus.publish(CompositorEvent::WindowClosed { window_id: 1 });
        assert!(f3_weak.upgrade().is_none());
        assert!(matches!(
            sub.recv().await.unwrap(),
            CompositorEvent::WindowClosed { window_id: 1 }
        ));

        // Dropping the last subscriber releases any unread frames immediately.
        let f4 = Arc::new(vec![4u8; 64]);
        let f4_weak = Arc::downgrade(&f4);
        bus.publish(test_frame_event(2, f4));
        assert!(f4_weak.upgrade().is_some());
        drop(sub);
        assert!(f4_weak.upgrade().is_none());

        // Lagged eviction must not freeze a window or keep its evicted frame pinned.
        let bus = EventBus::new(4);
        let mut sub = bus.subscribe();
        let evicted = Arc::new(vec![10u8; 64]);
        let evicted_weak = Arc::downgrade(&evicted);
        bus.publish(test_frame_event(9, evicted));
        for i in 0..8 {
            bus.publish(CompositorEvent::AppState {
                launch_id: i,
                name: "x".into(),
                state: LaunchState::Running,
            });
        }
        assert!(matches!(
            sub.recv().await,
            Err(broadcast::error::RecvError::Lagged(_))
        ));
        bus.prune_orphaned_frames();
        assert!(evicted_weak.upgrade().is_none());
        // Drain the 4 remaining buffered AppState messages before testing recovery.
        for _ in 0..4 {
            assert!(matches!(
                sub.recv().await.unwrap(),
                CompositorEvent::AppState { .. }
            ));
        }
        let recovered = Arc::new(vec![11u8; 64]);
        bus.publish(test_frame_event(9, recovered));
        match sub.recv().await.unwrap() {
            CompositorEvent::FrameCommitted {
                window_id: 9,
                pixels: crate::gpu::FramePixels::Cpu(got),
                ..
            } => assert_eq!(got[0], 11),
            other => panic!("expected recovered frame, got: {other:?}"),
        }

        // PopupFrame coalescing also drops superseded buffers immediately.
        let rect = FrameRect {
            x: 0,
            y: 0,
            width: 4,
            height: 4,
        };
        let popup_ev = |v: u8| CompositorEvent::PopupFrame {
            window_id: 42,
            width: 4,
            height: 4,
            logical_width: 4,
            logical_height: 4,
            geometry: rect,
            input_bounds: rect,
            bgra: vec![v; 64],
        };
        bus.publish(popup_ev(1));
        bus.publish(popup_ev(2));
        match sub.recv().await.unwrap() {
            CompositorEvent::PopupFrame {
                window_id: 42,
                bgra,
                ..
            } => assert_eq!(bgra[0], 2),
            other => panic!("expected coalesced popup frame, got: {other:?}"),
        }
    }
}
