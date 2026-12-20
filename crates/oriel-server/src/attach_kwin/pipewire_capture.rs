//! Multi-window PipeWire video consumer for KWin `zkde_screencast_unstable_v1` streams.
//!
//! Runs a single PipeWire `MainLoop` thread owning one `GpuImporter` (when GPU acceleration
//! is enabled) and one `StreamRc` per attached KWin window. Negotiates DMA-BUF with the GPU's
//! supported DRM modifiers (`DONT_FIXATE` -> fixate -> `SPA_DATA_DmaBuf`), importing each
//! frame into `GpuImporter` for zero-copy VRAM encoding, with automatic `MemFd` / `MemPtr`
//! fallback when GPU import or DMA-BUF is unavailable.

use std::cell::RefCell;
use std::collections::HashMap;
use std::os::fd::{AsRawFd, BorrowedFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::{Context, Result};
use oriel_proto::WindowId;
use pipewire as pw;
use pw::spa;
use pw::spa::buffer::DataType;
use pw::spa::pod::{ChoiceValue, Object, Pod, Property, PropertyFlags, Value};
use pw::spa::sys as ss;
use pw::spa::utils::{Choice, ChoiceEnum, ChoiceFlags};
use smithay::backend::allocator::dmabuf::{Dmabuf, DmabufFlags};
use smithay::backend::allocator::{Fourcc, Modifier};
use tracing::{debug, info, trace, warn};

use crate::gpu::{FramePixels, GpuImporter, GpuMode, Readback};

const DRM_FORMAT_MOD_LINEAR: u64 = 0;
const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

/// A captured frame from a KWin PipeWire window stream.
#[derive(Debug)]
pub struct CapturedFrame {
    pub window_id: WindowId,
    pub width: u32,
    pub height: u32,
    pub pixels: FramePixels,
}

/// Latest-wins per-window mailbox from the PipeWire capture thread to the attach loop.
/// Keeps at most one unread `CapturedFrame` (and its VRAM slot) per window.
#[derive(Clone)]
pub struct FrameMailbox {
    frames: Arc<Mutex<HashMap<WindowId, CapturedFrame>>>,
    ping: calloop::ping::Ping,
}

impl FrameMailbox {
    pub fn new() -> Result<(Self, calloop::ping::PingSource)> {
        let (ping, source) = calloop::ping::make_ping()
            .context("failed to create calloop ping for KWin frame mailbox")?;
        Ok((
            Self {
                frames: Arc::new(Mutex::new(HashMap::new())),
                ping,
            },
            source,
        ))
    }

    pub fn push(&self, frame: CapturedFrame) {
        let (replaced, should_ping) = {
            let mut map = self.frames.lock().unwrap_or_else(|e| e.into_inner());
            let was_empty = map.is_empty();
            let replaced = map.insert(frame.window_id, frame);
            (replaced, was_empty)
        };
        drop(replaced);
        if should_ping {
            self.ping.ping();
        }
    }

    pub fn remove(&self, window_id: WindowId) {
        let removed = self
            .frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&window_id);
        drop(removed);
    }

    pub fn drain(&self) -> Vec<CapturedFrame> {
        self.frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain()
            .map(|(_, frame)| frame)
            .collect()
    }
}

enum CaptureCmd {
    AddStream { window_id: WindowId, node_id: u32 },
    RemoveStream { window_id: WindowId },
    Quit,
}

/// Handle to the background PipeWire capture thread.
pub struct PipewireCapture {
    cmd_tx: pw::channel::Sender<CaptureCmd>,
    frames: FrameMailbox,
    thread: Option<JoinHandle<()>>,
}

impl PipewireCapture {
    /// Start the PipeWire capture thread connected to `pipewire_socket` (typically
    /// `<attached_runtime_dir>/pipewire-0`). Captured frames are published to `frames`.
    pub fn start(
        pipewire_socket: PathBuf,
        gpu_mode: GpuMode,
        frames: FrameMailbox,
    ) -> Result<Self> {
        let (cmd_tx, cmd_rx) = pw::channel::channel::<CaptureCmd>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<()>>();
        let frames_for_thread = frames.clone();

        let thread = std::thread::Builder::new()
            .name("oriel-kwin-pw".into())
            .spawn(move || {
                run_pw_thread(
                    pipewire_socket,
                    gpu_mode,
                    cmd_rx,
                    frames_for_thread,
                    ready_tx,
                );
            })
            .context("failed to spawn KWin PipeWire capture thread")?;

        ready_rx
            .recv()
            .context("KWin PipeWire capture thread exited before initializing")??;

        Ok(Self {
            cmd_tx,
            frames,
            thread: Some(thread),
        })
    }

    pub fn add_stream(&self, window_id: WindowId, node_id: u32) {
        let _ = self
            .cmd_tx
            .send(CaptureCmd::AddStream { window_id, node_id });
    }

    pub fn remove_stream(&self, window_id: WindowId) {
        self.frames.remove(window_id);
        let _ = self.cmd_tx.send(CaptureCmd::RemoveStream { window_id });
    }
}

impl Drop for PipewireCapture {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(CaptureCmd::Quit);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct ActiveStream {
    _stream: pw::stream::StreamRc,
    _listener: pw::stream::StreamListener<StreamUserData>,
}

struct StreamUserData {
    window_id: WindowId,
    gpu: Rc<RefCell<Option<GpuImporter>>>,
    frame_tx: FrameMailbox,
    cur_format: Option<NegotiatedFormat>,
}

#[derive(Debug, Clone, Copy)]
struct NegotiatedFormat {
    video_format: spa::param::video::VideoFormat,
    width: u32,
    height: u32,
    modifier: Option<u64>,
}

fn run_pw_thread(
    pipewire_socket: PathBuf,
    gpu_mode: GpuMode,
    cmd_rx: pw::channel::Receiver<CaptureCmd>,
    frame_tx: FrameMailbox,
    ready_tx: std::sync::mpsc::Sender<Result<()>>,
) {
    pw::init();

    let sock = match UnixStream::connect(&pipewire_socket) {
        Ok(s) => s,
        Err(err) => {
            let _ = ready_tx.send(Err(anyhow::anyhow!(
                "failed to connect to PipeWire socket {}: {err}",
                pipewire_socket.display()
            )));
            return;
        }
    };

    let mainloop = match pw::main_loop::MainLoopRc::new(None) {
        Ok(ml) => ml,
        Err(err) => {
            let _ = ready_tx.send(Err(anyhow::anyhow!("PipeWire MainLoop init failed: {err}")));
            return;
        }
    };
    let context = match pw::context::ContextRc::new(&mainloop, None) {
        Ok(c) => c,
        Err(err) => {
            let _ = ready_tx.send(Err(anyhow::anyhow!("PipeWire Context init failed: {err}")));
            return;
        }
    };
    let core = match context.connect_fd_rc(OwnedFd::from(sock), None) {
        Ok(c) => c,
        Err(err) => {
            let _ = ready_tx.send(Err(anyhow::anyhow!(
                "PipeWire connect_fd_rc({}) failed: {err}",
                pipewire_socket.display()
            )));
            return;
        }
    };

    let gpu_importer = match GpuImporter::new(&gpu_mode) {
        Ok(gpu) => gpu,
        Err(err) => {
            warn!(error = %format!("{err:#}"), "GPU importer unavailable for KWin attach; using CPU MemFd frames");
            None
        }
    };

    let offered_modifiers: Vec<u64> = gpu_importer
        .as_ref()
        .map(collect_argb8888_modifiers)
        .unwrap_or_default();
    info!(
        dmabuf = !offered_modifiers.is_empty(),
        modifiers = offered_modifiers.len(),
        "KWin PipeWire capture thread ready"
    );

    let gpu = Rc::new(RefCell::new(gpu_importer));
    let streams: Rc<RefCell<HashMap<WindowId, ActiveStream>>> = Rc::default();

    let ml_quit = mainloop.clone();
    let core_for_cmds = core.clone();
    let streams_for_cmds = Rc::clone(&streams);
    let gpu_for_cmds = Rc::clone(&gpu);
    let modifiers_for_cmds = Rc::new(offered_modifiers);
    let _cmd_attach = cmd_rx.attach(mainloop.loop_(), move |cmd| match cmd {
        CaptureCmd::AddStream { window_id, node_id } => {
            streams_for_cmds.borrow_mut().remove(&window_id);
            match create_window_stream(
                &core_for_cmds,
                window_id,
                node_id,
                Rc::clone(&gpu_for_cmds),
                frame_tx.clone(),
                &modifiers_for_cmds,
            ) {
                Ok(active) => {
                    streams_for_cmds.borrow_mut().insert(window_id, active);
                }
                Err(err) => {
                    warn!(window_id, node_id, error = %err, "failed to attach PipeWire stream for KWin window");
                }
            }
        }
        CaptureCmd::RemoveStream { window_id } => {
            streams_for_cmds.borrow_mut().remove(&window_id);
            let is_empty = streams_for_cmds.borrow().is_empty();
            if let Some(gpu) = gpu_for_cmds.borrow_mut().as_mut() {
                let ttl = if is_empty {
                    std::time::Duration::ZERO
                } else {
                    crate::gpu::GPU_IDLE_TTL
                };
                gpu.trim_idle(ttl);
            }
        }
        CaptureCmd::Quit => {
            streams_for_cmds.borrow_mut().clear();
            if let Some(gpu) = gpu_for_cmds.borrow_mut().as_mut() {
                gpu.trim_idle(std::time::Duration::ZERO);
            }
            ml_quit.quit();
        }
    });

    let _ = ready_tx.send(Ok(()));
    mainloop.run();
}

fn collect_argb8888_modifiers(gpu: &GpuImporter) -> Vec<u64> {
    let mut mods: Vec<u64> = gpu
        .formats()
        .into_iter()
        .filter(|f| f.code == Fourcc::Argb8888)
        .map(|f| u64::from(f.modifier))
        .collect();
    mods.sort_unstable();
    mods.dedup();
    if !mods.contains(&DRM_FORMAT_MOD_LINEAR) {
        mods.push(DRM_FORMAT_MOD_LINEAR);
    }
    if !mods.contains(&DRM_FORMAT_MOD_INVALID) {
        mods.push(DRM_FORMAT_MOD_INVALID);
    }
    mods
}

fn create_window_stream(
    core: &pw::core::CoreRc,
    window_id: WindowId,
    node_id: u32,
    gpu: Rc<RefCell<Option<GpuImporter>>>,
    frame_tx: FrameMailbox,
    offered_modifiers: &[u64],
) -> Result<ActiveStream> {
    let stream = pw::stream::StreamRc::new(
        core.clone(),
        &format!("oriel-kwin-win-{window_id}"),
        pw::properties::properties! {
            *pw::keys::MEDIA_TYPE => "Video",
            *pw::keys::MEDIA_CATEGORY => "Capture",
            *pw::keys::MEDIA_ROLE => "Screen",
        },
    )
    .context("StreamRc::new failed")?;

    let listener = stream
        .add_local_listener_with_user_data(StreamUserData {
            window_id,
            gpu,
            frame_tx,
            cur_format: None,
        })
        .state_changed(move |_, ud, old, new| {
            trace!(window_id = ud.window_id, ?old, ?new, "PipeWire stream state");
        })
        .param_changed(|stream, ud, id, param| {
            let Some(param) = param else { return };
            if id != spa::param::ParamType::Format.as_raw() {
                return;
            }
            let mut info = spa::param::video::VideoInfoRaw::default();
            if info.parse(param).is_err() {
                return;
            }

            let mod_prop = parse_modifier_prop(param);
            match mod_prop {
                Some((true, vals)) => {
                    let chosen = vals
                        .iter()
                        .copied()
                        .find(|&m| m != DRM_FORMAT_MOD_INVALID)
                        .unwrap_or_else(|| info.modifier());
                    debug!(
                        window_id = ud.window_id,
                        format = ?info.format(),
                        w = info.size().width,
                        h = info.size().height,
                        modifier = format_args!("0x{chosen:016x}"),
                        "fixating KWin DMA-BUF modifier"
                    );
                    let fixated = format_pod(Some(info.format()), Some(&[chosen]), false);
                    let fallback = format_pod(None, None, false);
                    let mut params = [
                        Pod::from_bytes(&fixated).unwrap(),
                        Pod::from_bytes(&fallback).unwrap(),
                    ];
                    if let Err(err) = stream.update_params(&mut params) {
                        warn!(window_id = ud.window_id, error = %err, "PipeWire modifier fixation update_params failed");
                    }
                    return;
                }
                Some((false, vals)) => {
                    let chosen = vals.first().copied().unwrap_or_else(|| info.modifier());
                    debug!(
                        window_id = ud.window_id,
                        format = ?info.format(),
                        w = info.size().width,
                        h = info.size().height,
                        modifier = format_args!("0x{chosen:016x}"),
                        "KWin PipeWire DMA-BUF format negotiated"
                    );
                    ud.cur_format = Some(NegotiatedFormat {
                        video_format: info.format(),
                        width: info.size().width,
                        height: info.size().height,
                        modifier: Some(chosen),
                    });
                }
                None => {
                    debug!(
                        window_id = ud.window_id,
                        format = ?info.format(),
                        w = info.size().width,
                        h = info.size().height,
                        "KWin PipeWire MemFd/SHM format negotiated"
                    );
                    ud.cur_format = Some(NegotiatedFormat {
                        video_format: info.format(),
                        width: info.size().width,
                        height: info.size().height,
                        modifier: None,
                    });
                }
            }

            let data_types = if ud.cur_format.and_then(|f| f.modifier).is_some() {
                1 << ss::SPA_DATA_DmaBuf
            } else {
                (1 << ss::SPA_DATA_MemFd) | (1 << ss::SPA_DATA_MemPtr)
            };
            let bufs = buffers_param(data_types);
            let mut params = [Pod::from_bytes(&bufs).unwrap()];
            if let Err(err) = stream.update_params(&mut params) {
                warn!(window_id = ud.window_id, error = %err, "PipeWire SPA_PARAM_Buffers update_params failed");
            }
        })
        .process(|stream, ud| {
            let Some(mut buf) = stream.dequeue_buffer() else {
                return;
            };
            let Some(fmt) = ud.cur_format else {
                return;
            };
            if fmt.width == 0 || fmt.height == 0 {
                return;
            }
            let datas = buf.datas_mut();
            if datas.is_empty() {
                return;
            }

            let first_type = datas[0].type_();
            if first_type == DataType::DmaBuf {
                if let Some(frame) = import_dmabuf_frame(ud, fmt, datas) {
                    ud.frame_tx.push(frame);
                }
            } else if first_type == DataType::MemFd || first_type == DataType::MemPtr {
                if let Some(frame) = import_shm_frame(ud.window_id, fmt, &mut datas[0]) {
                    ud.frame_tx.push(frame);
                }
            }
        })
        .register()
        .context("StreamRc listener register failed")?;

    let fmt_shm = format_pod(None, None, false);
    if !offered_modifiers.is_empty() {
        let fmt_dma = format_pod(None, Some(offered_modifiers), true);
        let mut params = [
            Pod::from_bytes(&fmt_dma).unwrap(),
            Pod::from_bytes(&fmt_shm).unwrap(),
        ];
        stream
            .connect(
                spa::utils::Direction::Input,
                Some(node_id),
                pw::stream::StreamFlags::AUTOCONNECT,
                &mut params,
            )
            .context("StreamRc::connect (DMA-BUF) failed")?;
    } else {
        let mut params = [Pod::from_bytes(&fmt_shm).unwrap()];
        stream
            .connect(
                spa::utils::Direction::Input,
                Some(node_id),
                pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
                &mut params,
            )
            .context("StreamRc::connect (SHM) failed")?;
    }

    Ok(ActiveStream {
        _stream: stream,
        _listener: listener,
    })
}

fn import_dmabuf_frame(
    ud: &StreamUserData,
    fmt: NegotiatedFormat,
    datas: &mut [spa::buffer::Data],
) -> Option<CapturedFrame> {
    let mut gpu_opt = ud.gpu.borrow_mut();
    let gpu = gpu_opt.as_mut()?;
    let fourcc = video_format_to_fourcc(fmt.video_format)?;
    let modifier = Modifier::from(fmt.modifier.unwrap_or(DRM_FORMAT_MOD_INVALID));

    let mut builder = Dmabuf::builder(
        (fmt.width as i32, fmt.height as i32),
        fourcc,
        modifier,
        DmabufFlags::empty(),
    );

    let mut plane_count = 0usize;
    for d in datas.iter() {
        if d.type_() != DataType::DmaBuf {
            continue;
        }
        let raw_fd = d.fd();
        if raw_fd < 0 {
            continue;
        }
        let chunk = d.chunk();
        let stride = u32::try_from(chunk.stride()).ok()?;
        let offset = chunk.offset();
        // SAFETY: PipeWire owns `raw_fd` for the duration of `process()`; we duplicate it
        // so `Dmabuf` holds its own independent `OwnedFd`.
        let owned = unsafe { BorrowedFd::borrow_raw(raw_fd) }
            .try_clone_to_owned()
            .ok()?;
        // Note: AMD DCC metadata planes report `chunk.size() == 0` with valid fd/offset/stride;
        // always include every `DataType::DmaBuf` plane.
        if !builder.add_plane(owned, offset, stride) {
            return None;
        }
        plane_count += 1;
    }
    if plane_count == 0 {
        return None;
    }
    builder.set_node(gpu.node());
    let dmabuf = builder.build()?;

    let readback = match gpu.start_readback(&dmabuf, None) {
        Ok(rb) => rb,
        Err(err) => {
            warn!(
                window_id = ud.window_id,
                error = %format!("{err:#}"),
                "GpuImporter::start_readback failed for KWin DMA-BUF frame"
            );
            return None;
        }
    };

    let (w, h, pixels) = match readback {
        Readback::Ready(frame) => frame,
        Readback::Pending { readback, fence } => {
            wait_sync_fd(&fence, 200);
            gpu.finish_readback(readback).ok()?
        }
        Readback::Polled { readback, fence } => {
            gpu.wait_fence(&fence);
            gpu.finish_readback(readback).ok()?
        }
    };

    Some(CapturedFrame {
        window_id: ud.window_id,
        width: w,
        height: h,
        pixels,
    })
}

fn wait_sync_fd(fd: &OwnedFd, timeout_ms: i32) {
    let mut pfd = libc::pollfd {
        fd: fd.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: `pfd` is a valid stack pollfd for the duration of the syscall.
    unsafe {
        let _ = libc::poll(&mut pfd, 1, timeout_ms);
    }
}

fn import_shm_frame(
    window_id: WindowId,
    fmt: NegotiatedFormat,
    data: &mut spa::buffer::Data,
) -> Option<CapturedFrame> {
    let offset = data.chunk().offset() as usize;
    let stride = usize::try_from(data.chunk().stride()).ok()?;
    let size = data.chunk().size() as usize;
    let w = fmt.width as usize;
    let h = fmt.height as usize;
    let row_bytes = w.checked_mul(4)?;
    if stride < row_bytes || h == 0 {
        return None;
    }
    let needed = offset.checked_add(stride.checked_mul(h)?)?;

    // Either PipeWire already mapped `data.data()` (MemPtr or MAP_BUFFERS), or we mmap `MemFd`.
    let owned_map: Option<Vec<u8>>;
    let slice: &[u8] = if let Some(mapped) = data.data() {
        if mapped.len() < needed {
            return None;
        }
        &mapped[offset..needed]
    } else if data.type_() == DataType::MemFd {
        let raw_fd = data.fd();
        if raw_fd < 0 {
            return None;
        }
        let map_len = (offset + size).max(needed);
        // SAFETY: `raw_fd` is a valid PipeWire MemFd for this callback; we unmap right after copy.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                raw_fd,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return None;
        }
        let copied = unsafe {
            let s = std::slice::from_raw_parts(ptr.cast::<u8>(), map_len);
            let v = s[offset..needed].to_vec();
            libc::munmap(ptr, map_len);
            v
        };
        owned_map = Some(copied);
        owned_map.as_deref()?
    } else {
        return None;
    };

    let bgra = pack_to_bgra(slice, w, h, stride, fmt.video_format)?;
    Some(CapturedFrame {
        window_id,
        width: fmt.width,
        height: fmt.height,
        pixels: FramePixels::Cpu(Arc::new(bgra)),
    })
}

pub(super) fn pack_to_bgra(
    src: &[u8],
    w: usize,
    h: usize,
    stride: usize,
    fmt: spa::param::video::VideoFormat,
) -> Option<Vec<u8>> {
    use spa::param::video::VideoFormat as F;
    let row_bytes = w.checked_mul(4)?;
    if src.len() < stride.checked_mul(h)? {
        return None;
    }
    let mut out = vec![0u8; row_bytes.checked_mul(h)?];
    match fmt {
        F::BGRA => {
            for y in 0..h {
                let s = &src[y * stride..y * stride + row_bytes];
                let d = &mut out[y * row_bytes..(y + 1) * row_bytes];
                d.copy_from_slice(s);
            }
        }
        F::BGRx => {
            for y in 0..h {
                let s = &src[y * stride..y * stride + row_bytes];
                let d = &mut out[y * row_bytes..(y + 1) * row_bytes];
                d.copy_from_slice(s);
                for px in d.as_chunks_mut::<4>().0 {
                    px[3] = 255;
                }
            }
        }
        F::RGBA | F::RGBx => {
            let opaque = fmt == F::RGBx;
            for y in 0..h {
                let s = &src[y * stride..y * stride + row_bytes];
                let d = &mut out[y * row_bytes..(y + 1) * row_bytes];
                for (sp, dp) in s.as_chunks::<4>().0.iter().zip(d.as_chunks_mut::<4>().0) {
                    dp[0] = sp[2];
                    dp[1] = sp[1];
                    dp[2] = sp[0];
                    dp[3] = if opaque { 255 } else { sp[3] };
                }
            }
        }
        _ => return None,
    }
    Some(out)
}

fn video_format_to_fourcc(fmt: spa::param::video::VideoFormat) -> Option<Fourcc> {
    use spa::param::video::VideoFormat as F;
    match fmt {
        F::BGRA => Some(Fourcc::Argb8888),
        F::BGRx => Some(Fourcc::Xrgb8888),
        F::RGBA => Some(Fourcc::Abgr8888),
        F::RGBx => Some(Fourcc::Xbgr8888),
        _ => None,
    }
}

fn parse_modifier_prop(param: &Pod) -> Option<(bool, Vec<u64>)> {
    let Ok((_, Value::Object(obj))) =
        spa::pod::deserialize::PodDeserializer::deserialize_any_from(param.as_bytes())
    else {
        return None;
    };
    for p in &obj.properties {
        if p.key == ss::SPA_FORMAT_VIDEO_modifier {
            let dont_fix = p.flags.contains(PropertyFlags::from_bits_retain(
                ss::SPA_POD_PROP_FLAG_DONT_FIXATE,
            ));
            let mut vals = Vec::new();
            match &p.value {
                Value::Long(v) => vals.push(*v as u64),
                Value::Choice(ChoiceValue::Long(Choice(_, ce))) => match ce {
                    ChoiceEnum::None(v) => vals.push(*v as u64),
                    ChoiceEnum::Enum {
                        default,
                        alternatives,
                    } => {
                        vals.push(*default as u64);
                        for a in alternatives {
                            if !vals.contains(&(*a as u64)) {
                                vals.push(*a as u64);
                            }
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
            return Some((dont_fix, vals));
        }
    }
    None
}

fn pod_bytes(v: Value) -> Vec<u8> {
    pw::spa::pod::serialize::PodSerializer::serialize(std::io::Cursor::new(Vec::new()), &v)
        .unwrap()
        .0
        .into_inner()
}

fn buffers_param(data_types: i32) -> Vec<u8> {
    pod_bytes(Value::Object(Object {
        type_: ss::SPA_TYPE_OBJECT_ParamBuffers,
        id: ss::SPA_PARAM_Buffers,
        properties: vec![Property {
            key: ss::SPA_PARAM_BUFFERS_dataType,
            flags: PropertyFlags::empty(),
            value: Value::Int(data_types),
        }],
    }))
}

fn format_pod(
    fmt_choice: Option<spa::param::video::VideoFormat>,
    modifiers: Option<&[u64]>,
    dont_fixate: bool,
) -> Vec<u8> {
    use spa::param::video::VideoFormat as F;
    let mut props = vec![
        Property::new(
            ss::SPA_FORMAT_mediaType,
            Value::Id(spa::utils::Id(ss::SPA_MEDIA_TYPE_video)),
        ),
        Property::new(
            ss::SPA_FORMAT_mediaSubtype,
            Value::Id(spa::utils::Id(ss::SPA_MEDIA_SUBTYPE_raw)),
        ),
        Property::new(
            ss::SPA_FORMAT_VIDEO_format,
            if let Some(f) = fmt_choice {
                Value::Id(spa::utils::Id(f.as_raw()))
            } else {
                Value::Choice(ChoiceValue::Id(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Enum {
                        default: spa::utils::Id(F::BGRA.as_raw()),
                        alternatives: vec![
                            spa::utils::Id(F::BGRA.as_raw()),
                            spa::utils::Id(F::BGRx.as_raw()),
                            spa::utils::Id(F::RGBA.as_raw()),
                            spa::utils::Id(F::RGBx.as_raw()),
                        ],
                    },
                )))
            },
        ),
        Property::new(
            ss::SPA_FORMAT_VIDEO_size,
            Value::Choice(ChoiceValue::Rectangle(Choice(
                ChoiceFlags::empty(),
                ChoiceEnum::Range {
                    default: spa::utils::Rectangle {
                        width: 640,
                        height: 480,
                    },
                    min: spa::utils::Rectangle {
                        width: 1,
                        height: 1,
                    },
                    max: spa::utils::Rectangle {
                        width: 8192,
                        height: 8192,
                    },
                },
            ))),
        ),
        Property::new(
            ss::SPA_FORMAT_VIDEO_framerate,
            Value::Choice(ChoiceValue::Fraction(Choice(
                ChoiceFlags::empty(),
                ChoiceEnum::Range {
                    default: spa::utils::Fraction { num: 60, denom: 1 },
                    min: spa::utils::Fraction { num: 0, denom: 1 },
                    max: spa::utils::Fraction {
                        num: 1000,
                        denom: 1,
                    },
                },
            ))),
        ),
    ];

    if let Some(mods) = modifiers {
        let mut flags = PropertyFlags::MANDATORY;
        if dont_fixate {
            flags |= PropertyFlags::from_bits_retain(ss::SPA_POD_PROP_FLAG_DONT_FIXATE);
        }
        let val = if mods.len() == 1 && !dont_fixate {
            Value::Long(mods[0] as i64)
        } else {
            Value::Choice(ChoiceValue::Long(Choice(
                ChoiceFlags::empty(),
                ChoiceEnum::Enum {
                    default: mods[0] as i64,
                    alternatives: mods.iter().map(|&m| m as i64).collect(),
                },
            )))
        };
        props.push(Property {
            key: ss::SPA_FORMAT_VIDEO_modifier,
            flags,
            value: val,
        });
    }

    pod_bytes(Value::Object(Object {
        type_: ss::SPA_TYPE_OBJECT_Format,
        id: ss::SPA_PARAM_EnumFormat,
        properties: props,
    }))
}
