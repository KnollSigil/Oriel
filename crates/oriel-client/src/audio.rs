//! Client-side native PipeWire + Opus audio bridge.
//!
//! Connects directly to the user's host PipeWire session via `pipewire-rs` for
//! low-latency 48kHz stereo speaker playback and 48kHz mono microphone capture,
//! compressed with 20ms Opus frames.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use pipewire as pw;
use pw::{properties::properties, spa, types::ObjectType};
use spa::pod::Pod;
use tokio::sync::{mpsc, watch};

const SAMPLE_RATE: u32 = 48_000;
const FRAME_SAMPLES: usize = 960; // 20ms @ 48kHz
const PLAYBACK_CHANNELS: u32 = 2;
const MIC_CHANNELS: u32 = 1;
const MAX_OPUS_PACKET_BYTES: usize = 4000;
/// Cap client playback jitter buffer at ~480ms of 48kHz stereo S16LE (92,160 bytes) so
/// bursty arrivals over weak Wi-Fi are absorbed without dropping audio samples.
const MAX_PLAYBACK_RINGBUF_BYTES: usize = FRAME_SAMPLES * (PLAYBACK_CHANNELS as usize) * 2 * 24;
/// Target initial pre-buffer cushion (~140ms = 7 Opus frames = 53,760 bytes) before draining
/// audio so video-start and heavy bursts are absorbed without audible stutter.
const PREBUFFER_PLAYBACK_BYTES: usize = FRAME_SAMPLES * (PLAYBACK_CHANNELS as usize) * 2 * 7;
/// Re-buffer target (~100ms = 5 Opus frames = 38,400 bytes) after an underrun so
/// recovery on lossy Tailscale/Wi-Fi links absorbs video jitter smoothly.
const REBUFFER_PLAYBACK_BYTES: usize = FRAME_SAMPLES * (PLAYBACK_CHANNELS as usize) * 2 * 5;

/// Linearly taper interleaved S16LE stereo samples down to zero to avoid clicks or buzz.
fn fade_out_stereo(samples: &mut [i16]) {
    let frames = samples.len() / PLAYBACK_CHANNELS as usize;
    if frames == 0 {
        return;
    }
    let denom = frames as f32;
    for f in 0..frames {
        let gain = (frames - f) as f32 / denom;
        let base = f * PLAYBACK_CHANNELS as usize;
        for ch in 0..PLAYBACK_CHANNELS as usize {
            samples[base + ch] = (samples[base + ch] as f32 * gain).round() as i16;
        }
    }
}

/// An Opus-encoded 48kHz mono microphone packet captured from the client's default source.
pub struct EncodedMicPacket {
    pub pts_ns: u64,
    pub data: Vec<u8>,
}

fn build_pcm_format_pod(channels: u32) -> Result<Vec<u8>> {
    let mut audio_info = spa::param::audio::AudioInfoRaw::new();
    audio_info.set_format(spa::param::audio::AudioFormat::S16LE);
    audio_info.set_rate(SAMPLE_RATE);
    audio_info.set_channels(channels);
    let mut position = [0; spa::param::audio::MAX_CHANNELS];
    if channels == 2 {
        position[0] = spa::sys::SPA_AUDIO_CHANNEL_FL;
        position[1] = spa::sys::SPA_AUDIO_CHANNEL_FR;
    } else if channels == 1 {
        position[0] = spa::sys::SPA_AUDIO_CHANNEL_MONO;
    }
    audio_info.set_position(position);

    let obj = pw::spa::pod::Object {
        type_: pw::spa::utils::SpaTypes::ObjectParamFormat.as_raw(),
        id: pw::spa::param::ParamType::EnumFormat.as_raw(),
        properties: audio_info.into(),
    };

    let (cursor, _) = pw::spa::pod::serialize::PodSerializer::serialize(
        std::io::Cursor::new(Vec::new()),
        &pw::spa::pod::Value::Object(obj),
    )
    .map_err(|e| anyhow::anyhow!("failed to serialize SPA audio format pod: {e:?}"))?;

    Ok(cursor.into_inner())
}

/// Maximum packet-sequence gap for which missing frames after the single faded PLC frame are
/// padded with silence to keep jitter buffer depth steady (~240ms = 12 Opus frames). Larger gaps
/// are treated as a silence gate or prolonged stall so the buffer is not flooded with zeros.
const MAX_BURST_SILENCE_PAD_GAP: i32 = 12;

/// Number of 20ms silent frames to append after the single faded PLC frame (and any FEC-recovered
/// frames) when `gap > 2` so small multi-packet loss bursts do not permanently drain the client
/// jitter buffer.
fn burst_silence_pad_frames(gap: i32, recovered_fec: usize) -> usize {
    if (3..=MAX_BURST_SILENCE_PAD_GAP).contains(&gap) {
        let missing = (gap - 1) as usize;
        // One slot is covered by the single faded PLC frame if anything remains unrecovered.
        missing.saturating_sub(recovered_fec).saturating_sub(1)
    } else {
        0
    }
}

struct PlaybackDecoderState {
    decoder: opus::Decoder,
    last_seq: Option<u32>,
    last_gap_log: Option<Instant>,
}

/// Plays incoming Opus-encoded 48kHz stereo audio packets onto the client's PipeWire output.
pub struct AudioPlaybackSink {
    ringbuf: Arc<Mutex<VecDeque<u8>>>,
    decoder: Mutex<PlaybackDecoderState>,
    quit_tx: pw::channel::Sender<()>,
}

impl Drop for AudioPlaybackSink {
    fn drop(&mut self) {
        let _ = self.quit_tx.send(());
    }
}

impl AudioPlaybackSink {
    pub fn new() -> Result<Self> {
        Self::new_for_app("Oriel", "Oriel Audio", "", "Music")
    }

    pub fn new_for_app(
        app_name: &str,
        media_name: &str,
        icon_name: &str,
        media_role: &str,
    ) -> Result<Self> {
        let decoder = opus::Decoder::new(SAMPLE_RATE, opus::Channels::Stereo)
            .context("failed to create client Opus stereo decoder")?;
        let ringbuf = Arc::new(Mutex::new(VecDeque::with_capacity(
            MAX_PLAYBACK_RINGBUF_BYTES,
        )));
        let thread_ringbuf = Arc::clone(&ringbuf);
        let (quit_tx, quit_rx) = pw::channel::channel();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<()>>();
        let app_name = app_name.to_string();
        let media_name = media_name.to_string();
        let icon_name = icon_name.to_string();
        let media_role = media_role.to_string();

        std::thread::Builder::new()
            .name("pw-client-playback".to_string())
            .spawn(move || {
                if let Err(err) = run_playback_loop(
                    thread_ringbuf,
                    quit_rx,
                    &app_name,
                    &media_name,
                    &icon_name,
                    &media_role,
                    &ready_tx,
                ) {
                    tracing::warn!(error = %err, "client PipeWire playback loop exited");
                }
            })
            .context("failed to spawn pw-client-playback thread")?;

        ready_rx
            .recv()
            .context("pw-client-playback thread exited before initializing")??;

        Ok(Self {
            ringbuf,
            decoder: Mutex::new(PlaybackDecoderState {
                decoder,
                last_seq: None,
                last_gap_log: None,
            }),
            quit_tx,
        })
    }

    pub fn push_audio(&self, _pts_ns: u64, data: &[u8]) -> Result<()> {
        let mut pcm = [0i16; FRAME_SAMPLES * PLAYBACK_CHANNELS as usize * 2];
        let decoded_frames = {
            let mut st = self
                .decoder
                .lock()
                .map_err(|_| anyhow::anyhow!("playback decoder lock poisoned"))?;
            st.decoder
                .decode(data, &mut pcm, false)
                .context("Opus playback decode failed")?
        };
        self.append_pcm(&pcm[..decoded_frames * PLAYBACK_CHANNELS as usize])
    }

    /// Decode an unreliable QUIC audio datagram with 2-packet redundant recovery (`prev` =
    /// `seq - 1`, `prev2` = `seq - 2`) and Opus PLC. Duplicates and out-of-order packets older
    /// than `last_seq` are silently ignored.
    pub fn push_audio_datagram(
        &self,
        seq: u32,
        cur: &[u8],
        prev: Option<&[u8]>,
        prev2: Option<&[u8]>,
    ) -> Result<()> {
        let mut pcm = [0i16; FRAME_SAMPLES * PLAYBACK_CHANNELS as usize * 2];
        let mut pending_chunks: Vec<Vec<i16>> = Vec::with_capacity(5);
        {
            let mut st = self
                .decoder
                .lock()
                .map_err(|_| anyhow::anyhow!("playback decoder lock poisoned"))?;
            let gap = match st.last_seq {
                None => 1i32,
                Some(last) => seq.wrapping_sub(last) as i32,
            };
            if gap <= 0 {
                return Ok(());
            }
            let use_prev2 = gap >= 3 && prev.is_some() && prev2.is_some();
            let use_prev = gap >= 2 && prev.is_some();
            let fec_planned = usize::from(use_prev2) + usize::from(use_prev);
            let missing = (gap - 1).max(0) as usize;
            let mut fec_recovered = 0usize;
            let mut pad_frames = 0usize;

            if missing > fec_planned {
                // Emit at most one softly faded PLC frame on unrecovered gaps: repeating raw
                // Opus PLC frames back-to-back produces an audible robotic buzz on music/video.
                if let Ok(n) = st.decoder.decode(&[], &mut pcm, false) {
                    let mut faded = pcm[..n * PLAYBACK_CHANNELS as usize].to_vec();
                    fade_out_stereo(&mut faded);
                    pending_chunks.push(faded);
                }
                // Pad any remaining missing slots with silence for bounded loss bursts so the
                // jitter buffer does not shrink by 20ms per lost packet and trigger an underrun.
                pad_frames = burst_silence_pad_frames(gap, fec_planned);
                if pad_frames > 0 {
                    let silence = vec![0i16; FRAME_SAMPLES * PLAYBACK_CHANNELS as usize];
                    for _ in 0..pad_frames {
                        pending_chunks.push(silence.clone());
                    }
                }
            }
            if use_prev2 {
                if let Some(prev2_opus) = prev2 {
                    if let Ok(n) = st.decoder.decode(prev2_opus, &mut pcm, false) {
                        fec_recovered += 1;
                        pending_chunks.push(pcm[..n * PLAYBACK_CHANNELS as usize].to_vec());
                    }
                }
            }
            if use_prev {
                if let Some(prev_opus) = prev {
                    if let Ok(n) = st.decoder.decode(prev_opus, &mut pcm, false) {
                        fec_recovered += 1;
                        pending_chunks.push(pcm[..n * PLAYBACK_CHANNELS as usize].to_vec());
                    }
                }
            }
            let recovered_fec = fec_recovered > 0;
            if gap > 1
                && st
                    .last_gap_log
                    .is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
            {
                st.last_gap_log = Some(Instant::now());
                tracing::debug!(
                    gap,
                    fec_recovered,
                    recovered_fec,
                    pad_frames,
                    "audio datagram sequence gap"
                );
            }
            let decoded_frames = st
                .decoder
                .decode(cur, &mut pcm, false)
                .context("Opus playback datagram decode failed")?;
            pending_chunks.push(pcm[..decoded_frames * PLAYBACK_CHANNELS as usize].to_vec());
            st.last_seq = Some(seq);
        }
        for chunk in pending_chunks {
            self.append_pcm(&chunk)?;
        }
        Ok(())
    }

    fn append_pcm(&self, samples: &[i16]) -> Result<()> {
        let mut buf = self
            .ringbuf
            .lock()
            .map_err(|_| anyhow::anyhow!("playback ringbuf lock poisoned"))?;
        for &sample in samples {
            let le = sample.to_le_bytes();
            buf.push_back(le[0]);
            buf.push_back(le[1]);
        }
        let stride = std::mem::size_of::<i16>() * PLAYBACK_CHANNELS as usize;
        if buf.len() > MAX_PLAYBACK_RINGBUF_BYTES {
            let overflow = buf.len() - MAX_PLAYBACK_RINGBUF_BYTES;
            let aligned_overflow = overflow.div_ceil(stride) * stride;
            let drop_bytes = aligned_overflow.min(buf.len());
            buf.drain(..drop_bytes);
        }
        Ok(())
    }
}

fn run_playback_loop(
    ringbuf: Arc<Mutex<VecDeque<u8>>>,
    quit_rx: pw::channel::Receiver<()>,
    app_name: &str,
    media_name: &str,
    icon_name: &str,
    media_role: &str,
    ready_tx: &std::sync::mpsc::Sender<Result<()>>,
) -> Result<()> {
    pw::init();

    let mainloop = match pw::main_loop::MainLoopRc::new(None) {
        Ok(m) => m,
        Err(e) => {
            let err = anyhow::anyhow!("PipeWire MainLoopRc::new (playback) failed: {e}");
            let _ = ready_tx.send(Err(anyhow::anyhow!("{err}")));
            return Err(err);
        }
    };

    let ml_quit_chan = mainloop.clone();
    let _quit_receiver = quit_rx.attach(mainloop.loop_(), move |_| {
        ml_quit_chan.quit();
    });

    let context = pw::context::ContextRc::new(&mainloop, None)
        .map_err(|e| anyhow::anyhow!("PipeWire ContextRc::new (playback) failed: {e}"))?;
    let core = context
        .connect_rc(None)
        .map_err(|e| anyhow::anyhow!("PipeWire context.connect_rc (playback) failed: {e}"))?;

    let app_label = if app_name.is_empty() {
        "Remote App"
    } else {
        app_name
    };
    let media_label = if media_name.is_empty() {
        app_label
    } else {
        media_name
    };
    let role_label = if media_role.is_empty() {
        "Music"
    } else {
        media_role
    };

    let mut props = properties! {
        *pw::keys::MEDIA_TYPE => "Audio",
        *pw::keys::MEDIA_CATEGORY => "Playback",
        *pw::keys::MEDIA_ROLE => role_label,
        *pw::keys::APP_NAME => app_label,
        *pw::keys::MEDIA_NAME => media_label,
        *pw::keys::NODE_DESCRIPTION => app_label,
        *pw::keys::AUDIO_CHANNELS => "2",
        "audio.position" => "FL,FR",
    };
    if !icon_name.is_empty() {
        props.insert(*pw::keys::APP_ICON_NAME, icon_name);
    }

    let stream = pw::stream::StreamBox::new(&core, app_label, props)
        .map_err(|e| anyhow::anyhow!("PipeWire Stream::new (playback) failed: {e}"))?;

    let ml_quit = mainloop.clone();
    let mut buffering = true;
    let mut rebuffer_target = PREBUFFER_PLAYBACK_BYTES;
    let mut last_underrun_log: Option<Instant> = None;
    let mut last_stats_log = Instant::now();
    let mut stats_callbacks: u32 = 0;
    let _listener = stream
        .add_local_listener_with_user_data(ringbuf)
        .process(move |stream, rb| {
            if Arc::strong_count(rb) == 1 {
                ml_quit.quit();
                return;
            }
            let Some(mut buffer) = stream.dequeue_buffer() else {
                return;
            };
            let requested_frames = buffer.requested() as usize;
            let datas = buffer.datas_mut();
            if datas.is_empty() {
                return;
            }
            let stride = std::mem::size_of::<i16>() * PLAYBACK_CHANNELS as usize;
            let data = &mut datas[0];
            let written_bytes = if let Some(slice) = data.data() {
                let desired_frames = if requested_frames > 0 {
                    requested_frames
                } else {
                    FRAME_SAMPLES
                };
                let target_bytes = ((desired_frames * stride).min(slice.len()) / stride) * stride;
                stats_callbacks = stats_callbacks.saturating_add(1);
                if let Ok(mut q) = rb.lock() {
                    if last_stats_log.elapsed() >= Duration::from_secs(1) {
                        let bytes_per_ms = (SAMPLE_RATE as f32 * stride as f32) / 1000.0;
                        tracing::debug!(
                            q_ms = q.len() as f32 / bytes_per_ms,
                            q_bytes = q.len(),
                            requested_frames,
                            target_bytes,
                            slice_len = slice.len(),
                            callbacks = stats_callbacks,
                            buffering,
                            "audio playback stats"
                        );
                        last_stats_log = Instant::now();
                        stats_callbacks = 0;
                    }
                    if buffering {
                        if q.len() >= rebuffer_target {
                            buffering = false;
                        } else {
                            slice[..target_bytes].fill(0);
                        }
                    }
                    if !buffering {
                        let avail = q.len().min(target_bytes);
                        let (s1, s2) = q.as_slices();
                        let n1 = avail.min(s1.len());
                        slice[..n1].copy_from_slice(&s1[..n1]);
                        if avail > n1 {
                            let n2 = avail - n1;
                            slice[n1..avail].copy_from_slice(&s2[..n2]);
                        }
                        q.drain(..avail);
                        if avail < target_bytes {
                            // Short linear fade-out on the last played frames prevents harsh clicks.
                            let fade_frames = (avail / stride).min(64);
                            if fade_frames > 0 {
                                let start_frame = (avail / stride) - fade_frames;
                                for f in 0..fade_frames {
                                    let gain = (fade_frames - f) as f32 / (fade_frames + 1) as f32;
                                    for ch in 0..PLAYBACK_CHANNELS as usize {
                                        let off = (start_frame + f) * stride + ch * 2;
                                        let sample =
                                            i16::from_le_bytes([slice[off], slice[off + 1]]);
                                        let faded = (sample as f32 * gain).round() as i16;
                                        slice[off..off + 2].copy_from_slice(&faded.to_le_bytes());
                                    }
                                }
                            }
                            slice[avail..target_bytes].fill(0);
                            if last_underrun_log
                                .is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
                            {
                                last_underrun_log = Some(Instant::now());
                                tracing::debug!(
                                    avail_bytes = avail,
                                    target_bytes,
                                    requested_frames,
                                    slice_len = slice.len(),
                                    "audio playback underrun; rebuffering"
                                );
                            }
                            // Re-arm a lighter 100ms jitter cushion after an underrun instead of
                            // repeatedly micro-stuttering or stalling for a full 140ms.
                            buffering = true;
                            rebuffer_target = REBUFFER_PLAYBACK_BYTES;
                        }
                    }
                } else {
                    slice[..target_bytes].fill(0);
                }
                target_bytes
            } else {
                0
            };
            let chunk = data.chunk_mut();
            *chunk.offset_mut() = 0;
            *chunk.stride_mut() = stride as i32;
            *chunk.size_mut() = written_bytes as u32;
        })
        .register()
        .map_err(|e| anyhow::anyhow!("PipeWire stream register (playback) failed: {e}"))?;

    let pod_bytes = build_pcm_format_pod(PLAYBACK_CHANNELS)?;
    let mut params = [Pod::from_bytes(&pod_bytes)
        .ok_or_else(|| anyhow::anyhow!("invalid SPA Pod bytes for playback"))?];

    stream
        .connect(
            spa::utils::Direction::Output,
            None,
            pw::stream::StreamFlags::AUTOCONNECT
                | pw::stream::StreamFlags::MAP_BUFFERS
                | pw::stream::StreamFlags::RT_PROCESS,
            &mut params,
        )
        .map_err(|e| anyhow::anyhow!("PipeWire stream.connect (playback) failed: {e}"))?;

    let _ = ready_tx.send(Ok(()));
    mainloop.run();
    Ok(())
}

/// Live host microphone routing & mute configuration.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MicConfig {
    pub target: Option<String>,
    pub muted: bool,
}

static MIC_CONFIG_TX: OnceLock<watch::Sender<MicConfig>> = OnceLock::new();

fn mic_config_sender() -> &'static watch::Sender<MicConfig> {
    MIC_CONFIG_TX.get_or_init(|| {
        let (tx, _rx) = watch::channel(MicConfig::default());
        tx
    })
}

/// Subscribe to live host microphone routing & mute changes.
pub fn subscribe_mic_config() -> watch::Receiver<MicConfig> {
    mic_config_sender().subscribe()
}

/// Sets the preferred host PipeWire microphone source (node name or serial).
/// Pass `None` to use the system default microphone.
pub fn set_mic_target(target: Option<String>) {
    let target = target.filter(|s| !s.is_empty());
    mic_config_sender().send_modify(|cfg| {
        cfg.target = target;
    });
}

/// Mutes or unmutes host microphone capture for remote applications.
pub fn set_mic_muted(muted: bool) {
    mic_config_sender().send_modify(|cfg| {
        cfg.muted = muted;
    });
}

fn default_mic_target() -> Option<String> {
    mic_config_sender().borrow().target.clone()
}

/// A host PipeWire microphone / audio input source discovered via the registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostMicSource {
    pub node_name: String,
    pub description: String,
}

/// Enumerates available host PipeWire input sources (`Audio/Source` / `Audio/Source/Virtual`).
pub fn list_host_mic_sources() -> Vec<HostMicSource> {
    std::thread::Builder::new()
        .name("pw-list-mics".to_string())
        .spawn(list_host_mic_sources_sync)
        .ok()
        .and_then(|h| h.join().ok())
        .unwrap_or_default()
}

fn list_host_mic_sources_sync() -> Vec<HostMicSource> {
    pw::init();
    let Ok(mainloop) = pw::main_loop::MainLoopRc::new(None) else {
        return Vec::new();
    };
    let Ok(context) = pw::context::ContextRc::new(&mainloop, None) else {
        return Vec::new();
    };
    let Ok(core) = context.connect_rc(None) else {
        return Vec::new();
    };
    let Ok(registry) = core.get_registry_rc() else {
        return Vec::new();
    };
    let Ok(pending) = core.sync(0) else {
        return Vec::new();
    };

    let sources: Rc<RefCell<Vec<HostMicSource>>> = Rc::new(RefCell::new(Vec::new()));
    let sources_reg = Rc::clone(&sources);
    let ml_quit = mainloop.clone();
    let ml_timeout = mainloop.clone();

    let _timer = mainloop.loop_().add_timer(move |_| {
        ml_timeout.quit();
    });
    let _ = _timer.update_timer(Some(Duration::from_secs(1)), None);

    let _core_listener = core
        .add_listener_local()
        .done(move |id, seq| {
            if id == pw::core::PW_ID_CORE && seq == pending {
                ml_quit.quit();
            }
        })
        .register();

    let _reg_listener = registry
        .add_listener_local()
        .global(move |obj| {
            if obj.type_ != ObjectType::Node {
                return;
            }
            let Some(props) = obj.props else {
                return;
            };
            let media_class = props.get("media.class").unwrap_or("");
            if media_class != "Audio/Source" && media_class != "Audio/Source/Virtual" {
                return;
            }
            let Some(node_name) = props.get("node.name").filter(|s| !s.is_empty()) else {
                return;
            };
            let description = props
                .get("node.description")
                .filter(|s| !s.is_empty())
                .or_else(|| props.get("node.nick").filter(|s| !s.is_empty()))
                .unwrap_or(node_name)
                .to_string();
            sources_reg.borrow_mut().push(HostMicSource {
                node_name: node_name.to_string(),
                description,
            });
        })
        .register();

    mainloop.run();

    let mut out = sources.borrow().clone();
    out.sort_by(|a, b| a.description.cmp(&b.description));
    out
}

/// Handle keeping the client's PipeWire microphone capture stream alive.
/// Dropping this handle immediately closes the host microphone stream.
pub struct MicCaptureHandle {
    quit_tx: pw::channel::Sender<()>,
}

impl Drop for MicCaptureHandle {
    fn drop(&mut self) {
        let _ = self.quit_tx.send(());
    }
}

/// Captures 48kHz mono audio from the client's PipeWire microphone source
/// (optionally pinned to `target_object` node name/serial, or [`set_mic_target`])
/// and yields 20ms Opus packets.
pub fn start_mic_capture(
    target_object: Option<&str>,
) -> Result<(MicCaptureHandle, mpsc::UnboundedReceiver<EncodedMicPacket>)> {
    let (tx, rx) = mpsc::unbounded_channel();
    let (quit_tx, quit_rx) = pw::channel::channel();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<()>>();
    let target = target_object
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(default_mic_target);

    std::thread::Builder::new()
        .name("pw-client-mic".to_string())
        .spawn(move || {
            if let Err(err) = run_mic_capture_loop(tx, quit_rx, target.as_deref(), &ready_tx) {
                tracing::warn!(error = %err, "client PipeWire mic capture loop exited");
            }
        })
        .context("failed to spawn pw-client-mic thread")?;

    ready_rx
        .recv()
        .context("pw-client-mic thread exited before initializing")??;

    Ok((MicCaptureHandle { quit_tx }, rx))
}

fn run_mic_capture_loop(
    tx: mpsc::UnboundedSender<EncodedMicPacket>,
    quit_rx: pw::channel::Receiver<()>,
    target_object: Option<&str>,
    ready_tx: &std::sync::mpsc::Sender<Result<()>>,
) -> Result<()> {
    pw::init();

    let mainloop = match pw::main_loop::MainLoopRc::new(None) {
        Ok(m) => m,
        Err(e) => {
            let err = anyhow::anyhow!("PipeWire MainLoopRc::new (client mic) failed: {e}");
            let _ = ready_tx.send(Err(anyhow::anyhow!("{err}")));
            return Err(err);
        }
    };

    let ml_quit_chan = mainloop.clone();
    let _quit_receiver = quit_rx.attach(mainloop.loop_(), move |_| {
        ml_quit_chan.quit();
    });

    let context = pw::context::ContextRc::new(&mainloop, None)
        .map_err(|e| anyhow::anyhow!("PipeWire ContextRc::new (client mic) failed: {e}"))?;
    let core = context
        .connect_rc(None)
        .map_err(|e| anyhow::anyhow!("PipeWire context.connect_rc (client mic) failed: {e}"))?;

    let mut props = properties! {
        *pw::keys::MEDIA_TYPE => "Audio",
        *pw::keys::MEDIA_CATEGORY => "Capture",
        *pw::keys::MEDIA_ROLE => "Communication",
        *pw::keys::APP_NAME => "Oriel",
        *pw::keys::MEDIA_NAME => "Oriel Microphone",
        *pw::keys::NODE_DESCRIPTION => "Oriel Microphone",
    };
    if let Some(target) = target_object.filter(|s| !s.is_empty()) {
        props.insert("target.object", target);
    }

    let stream = pw::stream::StreamBox::new(&core, "Oriel Microphone", props)
        .map_err(|e| anyhow::anyhow!("PipeWire Stream::new (client mic) failed: {e}"))?;

    let encoder = opus::Encoder::new(SAMPLE_RATE, opus::Channels::Mono, opus::Application::Voip)
        .context("failed to create client Opus mono encoder")?;

    struct MicCaptureState {
        encoder: opus::Encoder,
        pcm_accum: Vec<i16>,
        opus_buf: Vec<u8>,
        start: Instant,
        tx: mpsc::UnboundedSender<EncodedMicPacket>,
        mainloop: pw::main_loop::MainLoopRc,
    }

    let state = MicCaptureState {
        encoder,
        pcm_accum: Vec::with_capacity(FRAME_SAMPLES * 2),
        opus_buf: vec![0u8; MAX_OPUS_PACKET_BYTES],
        start: Instant::now(),
        tx,
        mainloop: mainloop.clone(),
    };

    let _listener = stream
        .add_local_listener_with_user_data(state)
        .process(|stream, st| {
            let Some(mut buffer) = stream.dequeue_buffer() else {
                return;
            };
            let datas = buffer.datas_mut();
            if datas.is_empty() {
                return;
            }
            let data = &mut datas[0];
            let valid_bytes = data.chunk().size() as usize;
            let Some(bytes) = data.data() else {
                return;
            };
            let slice = &bytes[..valid_bytes.min(bytes.len())];
            for &chunk in slice.as_chunks::<2>().0 {
                st.pcm_accum.push(i16::from_le_bytes(chunk));
            }

            while st.pcm_accum.len() >= FRAME_SAMPLES {
                let mut send_failed = false;
                {
                    let frame = &st.pcm_accum[..FRAME_SAMPLES];
                    if !frame.iter().all(|&s| s.abs() <= 16) {
                        if let Ok(encoded_len) = st.encoder.encode(frame, &mut st.opus_buf) {
                            let pkt = EncodedMicPacket {
                                pts_ns: st.start.elapsed().as_nanos() as u64,
                                data: st.opus_buf[..encoded_len].to_vec(),
                            };
                            send_failed = st.tx.send(pkt).is_err();
                        }
                    }
                }
                st.pcm_accum.drain(..FRAME_SAMPLES);
                if send_failed {
                    st.mainloop.quit();
                    return;
                }
            }
        })
        .register()
        .map_err(|e| anyhow::anyhow!("PipeWire stream register (client mic) failed: {e}"))?;

    let pod_bytes = build_pcm_format_pod(MIC_CHANNELS)?;
    let mut params = [Pod::from_bytes(&pod_bytes)
        .ok_or_else(|| anyhow::anyhow!("invalid SPA Pod bytes for client mic"))?];

    stream
        .connect(
            spa::utils::Direction::Input,
            None,
            pw::stream::StreamFlags::AUTOCONNECT
                | pw::stream::StreamFlags::MAP_BUFFERS
                | pw::stream::StreamFlags::RT_PROCESS,
            &mut params,
        )
        .map_err(|e| anyhow::anyhow!("PipeWire stream.connect (client mic) failed: {e}"))?;

    let _ = ready_tx.send(Ok(()));
    mainloop.run();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn burst_silence_pad_frames_bounds_padding_to_small_loss_bursts() {
        assert_eq!(burst_silence_pad_frames(0, 0), 0);
        assert_eq!(burst_silence_pad_frames(1, 0), 0);
        assert_eq!(burst_silence_pad_frames(2, 1), 0);
        assert_eq!(burst_silence_pad_frames(3, 2), 0);
        assert_eq!(burst_silence_pad_frames(4, 2), 0);
        assert_eq!(burst_silence_pad_frames(5, 2), 1);
        assert_eq!(burst_silence_pad_frames(3, 0), 1);
        assert_eq!(burst_silence_pad_frames(12, 0), 10);
        assert_eq!(burst_silence_pad_frames(12, 2), 8);
        assert_eq!(burst_silence_pad_frames(13, 0), 0);
    }
}
