//! Fast LZ4 + 4-way interleaved 12-bit rANS (Asymmetric Numeral Systems) entropy coder for `SmartTile`.
//!
//! Works like Zstandard (Zstd) / Finite-State Entropy:
//! 1. First applies fast LZ4 dictionary/RLE match compression (`lz4_flex::compress`) to collapse
//!    repeated zero-runs, tile headers, and block patterns.
//! 2. Then applies 4-way interleaved 12-bit rANS arithmetic coding over the LZ4 token/literal byte
//!    stream, squeezing an extra **12–25% off** the already-LZ4-compressed packet!
//!
//! Wire format (prefixed with `RANS_MAGIC_BIT` on the 32-bit uncompressed length word):
//! - `[0..4]`: `u32` LE = `raw_uncompressed_len | RANS_MAGIC_BIT` (`0x8000_0000`)
//! - `[4..8]`: `u32` LE = `lz4_stage_len` (`0` if rANS was applied directly to `raw`, else length of intermediate LZ4 stream)
//! - `[8]`: `header_mode`:
//!   - `0`: Sparse symbol table: `[num_active: u8]` (`1..=255`), followed by `num_active` entries of
//!     `(sym: u8, freq_le: u16)` (sum of `freq` == `4096`).
//!   - `1`: Dense 12-bit table: 256 packed 12-bit frequencies (`384` bytes total).
//!   - `2`: Constant single-byte run (`[sym: u8]`, repeated `stage_len` times).
//! - `[table_end .. table_end + 16]`: 4 initial 32-bit rANS states (`s0, s1, s2, s3` in LE).
//! - `[table_end + 16 ..]`: `u16` LE renormalization words emitted in reverse order.

use anyhow::{bail, Result};

/// High bit set on the 32-bit size prefix to distinguish an rANS-compressed payload from raw LZ4.
pub const RANS_MAGIC_BIT: u32 = 0x8000_0000;

/// Bit 30 set on the 32-bit size prefix (with `RANS_MAGIC_BIT` clear) to mark a packet split into
/// independent compressed chunks that encode and decode in parallel across CPU cores.
///
/// Layout:
/// - `[0..4]`: `u32` LE = `total_raw_len | CHUNKED_MAGIC_BIT`
/// - `[4]`: `num_chunks: u8` (`2..=8`)
/// - `[5 .. 5 + num_chunks * 14]`: `(orig_len: u32, comp_len: u32, tile_count: u16, ty_start: u16, ty_end: u16)` per chunk
/// - remaining bytes: concatenated compressed chunks (each decoded by `decompress_one`).
pub const CHUNKED_MAGIC_BIT: u32 = 0x4000_0000;

/// Metadata describing one independently compressed tile-row band inside a `CHUNKED_MAGIC_BIT` packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkBandMeta {
    pub raw_offset: usize,
    pub raw_len: usize,
    pub tile_count: u16,
    pub ty_start: u16,
    pub ty_end: u16,
}

/// Assemble a `CHUNKED_MAGIC_BIT` packet from `(orig_len, comp_bytes, tile_count, ty_start, ty_end)` chunks.
pub fn assemble_chunked_packet(
    raw_len: usize,
    chunks: &[(usize, Vec<u8>, u16, u16, u16)],
) -> Vec<u8> {
    assert!((2..=8).contains(&chunks.len()));
    assert!(raw_len < (CHUNKED_MAGIC_BIT as usize));
    let header_len = 5 + chunks.len() * 14;
    let total_comp: usize = chunks.iter().map(|(_, c, _, _, _)| c.len()).sum();
    let mut out = Vec::with_capacity(header_len + total_comp);
    out.extend_from_slice(&((raw_len as u32) | CHUNKED_MAGIC_BIT).to_le_bytes());
    out.push(chunks.len() as u8);
    for &(orig_len, ref comp, tile_count, ty_start, ty_end) in chunks {
        out.extend_from_slice(&(orig_len as u32).to_le_bytes());
        out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&tile_count.to_le_bytes());
        out.extend_from_slice(&ty_start.to_le_bytes());
        out.extend_from_slice(&ty_end.to_le_bytes());
    }
    for (_, comp, _, _, _) in chunks {
        out.extend_from_slice(comp);
    }
    out
}

/// Parsed compressed byte span for one band inside a `CHUNKED_MAGIC_BIT` packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkCompSpan<'a> {
    pub comp: &'a [u8],
    pub orig_len: usize,
    pub raw_offset: usize,
    pub tile_count: u16,
    pub ty_start: u16,
    pub ty_end: u16,
}

/// Validate a `CHUNKED_MAGIC_BIT` header and return `(total_raw_len, spans)` without allocating
/// the decompressed output buffer or spawning threads.
pub fn parse_chunked_spans(
    payload: &[u8],
    max_uncompressed: usize,
) -> Result<(usize, Vec<ChunkCompSpan<'_>>)> {
    if payload.len() < 5 {
        bail!("chunked payload too short: {} bytes", payload.len());
    }
    let header_word = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    let raw_out_len = (header_word & !(RANS_MAGIC_BIT | CHUNKED_MAGIC_BIT)) as usize;
    if raw_out_len > max_uncompressed {
        bail!("chunked declared size {raw_out_len} exceeds limit {max_uncompressed}");
    }
    let num_chunks = payload[4] as usize;
    if !(2..=8).contains(&num_chunks) {
        bail!("invalid chunk count {num_chunks} in chunked payload");
    }
    let table_end = 5 + num_chunks * 14;
    if payload.len() < table_end {
        bail!("chunked payload truncated before chunk table");
    }
    let mut spans = Vec::with_capacity(num_chunks);
    let mut orig_sum = 0usize;
    let mut data_off = table_end;
    for i in 0..num_chunks {
        let off = 5 + i * 14;
        let orig_len = u32::from_le_bytes([
            payload[off],
            payload[off + 1],
            payload[off + 2],
            payload[off + 3],
        ]) as usize;
        let comp_len = u32::from_le_bytes([
            payload[off + 4],
            payload[off + 5],
            payload[off + 6],
            payload[off + 7],
        ]) as usize;
        let tile_count = u16::from_le_bytes([payload[off + 8], payload[off + 9]]);
        let ty_start = u16::from_le_bytes([payload[off + 10], payload[off + 11]]);
        let ty_end = u16::from_le_bytes([payload[off + 12], payload[off + 13]]);
        let raw_offset = orig_sum;
        orig_sum = orig_sum
            .checked_add(orig_len)
            .ok_or_else(|| anyhow::anyhow!("chunked orig_len overflow"))?;
        let end = data_off
            .checked_add(comp_len)
            .ok_or_else(|| anyhow::anyhow!("chunked comp_len overflow"))?;
        if end > payload.len() {
            bail!("chunked payload truncated inside chunk {i}");
        }
        spans.push(ChunkCompSpan {
            comp: &payload[data_off..end],
            orig_len,
            raw_offset,
            tile_count,
            ty_start,
            ty_end,
        });
        data_off = end;
    }
    if orig_sum != raw_out_len {
        bail!("chunked orig_len sum {orig_sum} != header {raw_out_len}");
    }
    if data_off != payload.len() {
        bail!(
            "chunked payload has {} trailing bytes",
            payload.len() - data_off
        );
    }
    Ok((raw_out_len, spans))
}

/// Persistent worker pool shared by SmartTile parallel encode, decode, and post-filter stages.
/// Eliminates per-frame OS `clone()`/join overhead and keeps worker L1/L2 caches warm across
/// back-to-back stages within a frame. The calling thread participates in executing jobs.
pub(crate) fn par_run_scoped<'scope, F>(jobs: Vec<F>)
where
    F: FnOnce() + Send + 'scope,
{
    if jobs.is_empty() {
        return;
    }
    if jobs.len() == 1 {
        let mut iter = jobs.into_iter();
        if let Some(job) = iter.next() {
            job();
        }
        return;
    }
    codec_pool().run_scoped(jobs);
}

/// Return the number of total parallel threads (caller + persistent pool workers).
pub(crate) fn codec_pool_threads() -> usize {
    codec_pool().total_threads
}

/// Partition `0..total` into up to `max_parts` contiguous, maximally balanced `[start, end)` ranges.
/// For example, `split_balanced(19, 6)` yields 6 ranges of lengths `4, 3, 3, 3, 3, 3` instead of
/// `4, 4, 4, 4, 3` (which would leave one core idle).
pub(crate) fn split_balanced(total: usize, max_parts: usize) -> Vec<(usize, usize)> {
    let parts = max_parts.max(1).min(total);
    if parts == 0 {
        return Vec::new();
    }
    let base = total / parts;
    let rem = total % parts;
    let mut out = Vec::with_capacity(parts);
    let mut cur = 0usize;
    for i in 0..parts {
        let len = base + usize::from(i < rem);
        out.push((cur, cur + len));
        cur += len;
    }
    out
}

type ErasedJob = Box<dyn FnOnce() + Send + 'static>;

struct PoolBatchState {
    remaining: std::sync::atomic::AtomicUsize,
    first_panic: std::sync::Mutex<Option<Box<dyn std::any::Any + Send + 'static>>>,
}

struct PoolShared {
    queue: std::sync::Mutex<(
        std::collections::VecDeque<(ErasedJob, *const PoolBatchState)>,
        bool,
    )>,
    cv: std::sync::Condvar,
    /// Bumped on every job batch so workers can briefly spin before parking.
    epoch: std::sync::atomic::AtomicU64,
}

// Raw pointer inside the queue points to a stack-local `PoolBatchState` that is strictly alive
// until `remaining` reaches 0 and `run_scoped` waits for all jobs in that batch to complete.
unsafe impl Send for PoolShared {}
unsafe impl Sync for PoolShared {}

struct CodecPool {
    shared: std::sync::Arc<PoolShared>,
    total_threads: usize,
}

fn codec_pool() -> &'static CodecPool {
    static POOL: std::sync::OnceLock<CodecPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let total_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(1);
        let shared = std::sync::Arc::new(PoolShared {
            queue: std::sync::Mutex::new((std::collections::VecDeque::new(), false)),
            cv: std::sync::Condvar::new(),
            epoch: std::sync::atomic::AtomicU64::new(0),
        });
        for i in 0..total_threads.saturating_sub(1) {
            let sh = std::sync::Arc::clone(&shared);
            let _ = std::thread::Builder::new()
                .name(format!("oriel-codec-{i}"))
                .spawn(move || worker_loop(sh));
        }
        CodecPool {
            shared,
            total_threads,
        }
    })
}

fn execute_erased_job(job: ErasedJob, batch_ptr: *const PoolBatchState) {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
    // SAFETY: `batch_ptr` stays valid until the caller sees `remaining == 0`.
    let batch = unsafe { &*batch_ptr };
    if let Err(payload) = res {
        if let Ok(mut guard) = batch.first_panic.lock() {
            if guard.is_none() {
                *guard = Some(payload);
            }
        }
    }
    batch
        .remaining
        .fetch_sub(1, std::sync::atomic::Ordering::Release);
}

fn worker_loop(shared: std::sync::Arc<PoolShared>) {
    use std::sync::atomic::Ordering;
    loop {
        let task = {
            let mut guard = match shared.queue.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            if let Some(t) = guard.0.pop_front() {
                Some(t)
            } else {
                drop(guard);
                // Short spin avoids futex sleep/wake latency between back-to-back codec stages.
                let seen = shared.epoch.load(Ordering::Acquire);
                let mut woke = false;
                for _ in 0..400 {
                    std::hint::spin_loop();
                    if shared.epoch.load(Ordering::Acquire) != seen {
                        woke = true;
                        break;
                    }
                }
                let mut guard = match shared.queue.lock() {
                    Ok(g) => g,
                    Err(_) => return,
                };
                if woke {
                    guard.0.pop_front()
                } else {
                    while guard.0.is_empty() && !guard.1 {
                        guard = match shared.cv.wait(guard) {
                            Ok(g) => g,
                            Err(_) => return,
                        };
                    }
                    if guard.1 && guard.0.is_empty() {
                        return;
                    }
                    guard.0.pop_front()
                }
            }
        };
        if let Some((job, batch_ptr)) = task {
            execute_erased_job(job, batch_ptr);
        }
    }
}

impl CodecPool {
    fn run_scoped<'scope, F>(&self, jobs: Vec<F>)
    where
        F: FnOnce() + Send + 'scope,
    {
        use std::sync::atomic::Ordering;
        let total = jobs.len();
        if total == 0 {
            return;
        }
        if self.total_threads <= 1 || total == 1 {
            for job in jobs {
                job();
            }
            return;
        }

        let batch = PoolBatchState {
            remaining: std::sync::atomic::AtomicUsize::new(total),
            first_panic: std::sync::Mutex::new(None),
        };
        let batch_ptr: *const PoolBatchState = &batch;

        let mut iter = jobs.into_iter();
        // Caller takes the first job so it runs immediately while workers pick up the rest.
        let caller_job = iter.next().unwrap();

        {
            let mut guard = self.shared.queue.lock().unwrap();
            for job in iter {
                let boxed: Box<dyn FnOnce() + Send + 'scope> = Box::new(job);
                // SAFETY: `run_scoped` waits until `batch.remaining == 0` (every job finished)
                // before returning, so no reference inside `'scope` can outlive this call.
                let erased: ErasedJob = unsafe { std::mem::transmute(boxed) };
                guard.0.push_back((erased, batch_ptr));
            }
        }
        self.shared.epoch.fetch_add(1, Ordering::Release);
        self.shared.cv.notify_all();

        // Execute caller's job directly.
        execute_erased_job(
            // SAFETY: caller runs synchronously within `'scope`.
            unsafe {
                std::mem::transmute::<Box<dyn FnOnce() + Send + 'scope>, ErasedJob>(Box::new(
                    caller_job,
                ))
            },
            batch_ptr,
        );

        // Help drain any remaining queued jobs before spinning for in-flight workers.
        loop {
            let next = {
                let mut guard = self.shared.queue.lock().unwrap();
                guard.0.pop_front()
            };
            if let Some((job, ptr)) = next {
                execute_erased_job(job, ptr);
            } else {
                break;
            }
        }

        while batch.remaining.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        if let Some(payload) = batch.first_panic.into_inner().unwrap_or(None) {
            std::panic::resume_unwind(payload);
        }
    }
}

/// Decompress a `CHUNKED_MAGIC_BIT` packet in parallel while enforcing `max_uncompressed` BEFORE allocating.
pub fn decompress_chunked_bounded(
    payload: &[u8],
    max_uncompressed: usize,
    decompress_one: fn(&[u8], usize) -> Result<Vec<u8>>,
) -> Result<Vec<u8>> {
    let (raw, _) = decompress_chunked_with_meta(payload, max_uncompressed, decompress_one)?;
    Ok(raw)
}

/// Like [`decompress_chunked_bounded`], also returning per-chunk `(raw_offset, raw_len, tile_count, ty_start, ty_end)`
/// metadata so the decoder can decode disjoint tile-row bands in parallel without re-scanning.
pub fn decompress_chunked_with_meta(
    payload: &[u8],
    max_uncompressed: usize,
    decompress_one: fn(&[u8], usize) -> Result<Vec<u8>>,
) -> Result<(Vec<u8>, Vec<ChunkBandMeta>)> {
    let (raw_out_len, spans) = parse_chunked_spans(payload, max_uncompressed)?;
    let num_chunks = spans.len();
    let metas: Vec<ChunkBandMeta> = spans
        .iter()
        .map(|s| ChunkBandMeta {
            raw_offset: s.raw_offset,
            raw_len: s.orig_len,
            tile_count: s.tile_count,
            ty_start: s.ty_start,
            ty_end: s.ty_end,
        })
        .collect();

    let mut out = vec![0u8; raw_out_len];
    let mut rem = out.as_mut_slice();
    let mut dst_slices = Vec::with_capacity(num_chunks);
    for s in &spans {
        let (head, tail) = rem.split_at_mut(s.orig_len);
        dst_slices.push(head);
        rem = tail;
    }

    let results: Vec<std::sync::Mutex<Option<Result<()>>>> = (0..num_chunks)
        .map(|_| std::sync::Mutex::new(None))
        .collect();
    let jobs: Vec<_> = spans
        .into_iter()
        .zip(dst_slices)
        .zip(results.iter())
        .map(|((span, dst), slot)| {
            move || {
                let res = (|| {
                    let dec = decompress_one(span.comp, span.orig_len)?;
                    if dec.len() != span.orig_len {
                        bail!(
                            "chunk decoded to {} bytes, expected {}",
                            dec.len(),
                            span.orig_len
                        );
                    }
                    dst.copy_from_slice(&dec);
                    Ok(())
                })();
                *slot.lock().unwrap() = Some(res);
            }
        })
        .collect();
    par_run_scoped(jobs);
    for slot in results {
        slot.into_inner().unwrap().unwrap()?;
    }
    Ok((out, metas))
}

const PROB_BITS: u32 = 12;
const PROB_SCALE: usize = 1 << PROB_BITS; // 4096
const RANS_L: u32 = 1 << 16; // 65536 (16-bit word renormalization -> 32-bit state `[2^16, 2^28)`)
const NUM_CTX: usize = 4;

/// Maps previous byte -> 4-context class for split-context rANS (`header_mode = 3`):
/// - `0`: after `0` (EOB / zero runs)
/// - `1`: after `1..=63` (RLE run-length tokens -> next byte is usually a signed DCT coeff)
/// - `2`: after `192..=255` (negative signed DCT coeffs -> next byte is usually an RLE token/EOB)
/// - `3`: after `64..=191` (headers / literals / escape tags)
#[inline]
const fn byte_ctx(b: u8) -> usize {
    if b == 0 {
        0
    } else if b < 64 {
        1
    } else if b >= 192 {
        2
    } else {
        3
    }
}

fn build_sym_enc_table(freqs: &[u16; 256]) -> [SymEnc; 256] {
    let mut enc = [SymEnc {
        x_max: 0,
        rcp: 0,
        cmpl_freq: 0,
        cum: 0,
    }; 256];
    let mut cum = 0u32;
    for s in 0..256 {
        let f = freqs[s] as u32;
        if f > 0 {
            let x_max = ((RANS_L >> PROB_BITS) << 16) * f;
            let rcp = if f == 1 {
                0
            } else {
                (1u128 << 63).div_ceil(f as u128) as u64
            };
            enc[s] = SymEnc {
                x_max,
                rcp,
                cmpl_freq: (PROB_SCALE as u32) - f,
                cum,
            };
            cum += f;
        }
    }
    enc
}

fn write_freq_table(freqs: &[u16; 256], active: usize, out: &mut Vec<u8>) {
    if active > 0 && active < 128 {
        out.push(0);
        out.push(active as u8);
        for (s, &f) in freqs.iter().enumerate() {
            if f > 0 {
                out.push(s as u8);
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
    } else {
        out.push(1);
        for pair in 0..128 {
            let f0 = freqs[pair * 2] as u32;
            let f1 = freqs[pair * 2 + 1] as u32;
            let packed = f0 | (f1 << 12);
            out.push((packed & 0xFF) as u8);
            out.push(((packed >> 8) & 0xFF) as u8);
            out.push(((packed >> 16) & 0xFF) as u8);
        }
    }
}

fn read_freq_table(payload: &[u8], pos: &mut usize) -> Result<[u16; 256]> {
    if *pos >= payload.len() {
        bail!("unexpected EOF reading rANS table mode");
    }
    let sub_mode = payload[*pos];
    *pos += 1;
    let mut freqs = [0u16; 256];
    match sub_mode {
        0 => {
            if *pos >= payload.len() {
                bail!("unexpected EOF reading rANS sparse count");
            }
            let active = payload[*pos] as usize;
            *pos += 1;
            if active == 0 || *pos + active * 3 > payload.len() {
                bail!("invalid rANS sparse frequency table");
            }
            let mut prev_sym: Option<u8> = None;
            for _ in 0..active {
                let s = payload[*pos];
                if let Some(ps) = prev_sym {
                    if s <= ps {
                        bail!("non-monotonic symbol in rANS sparse table");
                    }
                }
                prev_sym = Some(s);
                let f = u16::from_le_bytes([payload[*pos + 1], payload[*pos + 2]]);
                if f == 0 || f > PROB_SCALE as u16 {
                    bail!("invalid rANS symbol frequency {f}");
                }
                freqs[s as usize] = f;
                *pos += 3;
            }
        }
        1 => {
            if *pos + 384 > payload.len() {
                bail!("unexpected EOF reading rANS dense frequency table");
            }
            for pair in 0..128 {
                let b0 = payload[*pos] as u32;
                let b1 = payload[*pos + 1] as u32;
                let b2 = payload[*pos + 2] as u32;
                *pos += 3;
                let packed = b0 | (b1 << 8) | (b2 << 16);
                freqs[pair * 2] = (packed & 0xFFF) as u16;
                freqs[pair * 2 + 1] = ((packed >> 12) & 0xFFF) as u16;
            }
        }
        _ => bail!("unknown rANS sub-table mode: {sub_mode}"),
    }
    let sum: usize = freqs.iter().map(|&f| f as usize).sum();
    if sum != PROB_SCALE {
        bail!("invalid rANS frequency sum {sum} (expected {PROB_SCALE})");
    }
    Ok(freqs)
}

fn encode_rans_ctx4_core(stage_input: &[u8], raw_len: usize, lz4_stage_len: u32) -> Vec<u8> {
    let n = stage_input.len();
    assert!(raw_len < (RANS_MAGIC_BIT as usize));
    let header_word = (raw_len as u32) | RANS_MAGIC_BIT;

    let mut counts = [[0u32; 256]; NUM_CTX];
    let mut totals = [0usize; NUM_CTX];
    let mut prev = 0u8;
    for &b in stage_input {
        let ctx = byte_ctx(prev);
        counts[ctx][b as usize] += 1;
        totals[ctx] += 1;
        prev = b;
    }

    let mut freqs = [[0u16; 256]; NUM_CTX];
    let mut actives = [0usize; NUM_CTX];
    let mut encs = [[SymEnc {
        x_max: 0,
        rcp: 0,
        cmpl_freq: 0,
        cum: 0,
    }; 256]; NUM_CTX];
    for c in 0..NUM_CTX {
        if totals[c] == 0 {
            freqs[c][0] = PROB_SCALE as u16;
            actives[c] = 1;
        } else {
            let (f, a, _) = normalize_frequencies(&counts[c], totals[c]);
            freqs[c] = f;
            actives[c] = a;
        }
        encs[c] = build_sym_enc_table(&freqs[c]);
    }

    let mut states = [RANS_L; 4];
    let mut words_rev: Vec<u16> = Vec::with_capacity(n / 2 + 32);

    for i in (0..n).rev() {
        let lane = i & 3;
        let ctx = if i == 0 {
            0
        } else {
            byte_ctx(stage_input[i - 1])
        };
        let se = &encs[ctx][stage_input[i] as usize];
        let mut x = states[lane];
        if x >= se.x_max {
            words_rev.push((x & 0xFFFF) as u16);
            x >>= 16;
        }
        let q = if se.rcp == 0 {
            x
        } else {
            (((x as u128) * (se.rcp as u128)) >> 63) as u32
        };
        states[lane] = x + se.cum + q * se.cmpl_freq;
    }

    let mut out = Vec::with_capacity(9 + 16 + words_rev.len() * 2 + 512);
    out.extend_from_slice(&header_word.to_le_bytes());
    out.extend_from_slice(&lz4_stage_len.to_le_bytes());
    out.push(3); // 4-context split rANS
    for c in 0..NUM_CTX {
        write_freq_table(&freqs[c], actives[c], &mut out);
    }
    for &st in &states {
        out.extend_from_slice(&st.to_le_bytes());
    }
    for &w in words_rev.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[derive(Clone, Copy)]
struct SymEnc {
    x_max: u32,
    rcp: u64,
    cmpl_freq: u32,
    cum: u32,
}

/// Normalize raw byte counts `counts[0..256]` so all active symbols have `freq >= 1`
/// and `sum(freqs) == PROB_SCALE (4096)`.
fn normalize_frequencies(counts: &[u32; 256], total: usize) -> ([u16; 256], usize, u8) {
    let mut freqs = [0u16; 256];
    let mut active = 0usize;
    let mut single_sym = 0u8;
    let mut sum = 0i32;
    let mut max_sym = 0usize;
    let mut max_cnt = 0u32;

    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            active += 1;
            single_sym = s as u8;
            if c > max_cnt {
                max_cnt = c;
                max_sym = s;
            }
            let scaled = (((c as u64) * (PROB_SCALE as u64) + (total as u64 / 2)) / (total as u64))
                .max(1) as u16;
            freqs[s] = scaled;
            sum += scaled as i32;
        }
    }

    if active <= 1 {
        freqs = [0u16; 256];
        freqs[single_sym as usize] = PROB_SCALE as u16;
        return (freqs, active, single_sym);
    }

    let mut diff = (PROB_SCALE as i32) - sum;
    if diff > 0 {
        freqs[max_sym] = (freqs[max_sym] as i32 + diff) as u16;
    } else if diff < 0 {
        let need_sub = (-diff) as u16;
        if freqs[max_sym] > need_sub {
            freqs[max_sym] -= need_sub;
        } else {
            // Distribute reductions across symbols with `freq > 1`, largest first.
            let mut order: Vec<usize> = (0..256).filter(|&s| freqs[s] > 1).collect();
            order.sort_unstable_by(|&a, &b| freqs[b].cmp(&freqs[a]));
            while diff < 0 {
                for &s in &order {
                    if freqs[s] > 1 && diff < 0 {
                        let take = (freqs[s] - 1).min((-diff) as u16).max(1);
                        // Take smoothly on large surpluses, or 1-by-1 near zero.
                        let step = if take > 4 { take / 2 } else { 1 };
                        freqs[s] -= step;
                        diff += step as i32;
                    }
                }
            }
        }
    }

    debug_assert_eq!(freqs.iter().map(|&f| f as usize).sum::<usize>(), PROB_SCALE);
    (freqs, active, single_sym)
}

fn encode_rans_core(stage_input: &[u8], raw_len: usize, lz4_stage_len: u32) -> Vec<u8> {
    let n = stage_input.len();
    assert!(raw_len < (RANS_MAGIC_BIT as usize));
    let header_word = (raw_len as u32) | RANS_MAGIC_BIT;

    if n == 0 {
        let mut out = Vec::with_capacity(9);
        out.extend_from_slice(&header_word.to_le_bytes());
        out.extend_from_slice(&lz4_stage_len.to_le_bytes());
        out.push(2);
        return out;
    }

    let mut counts = [0u32; 256];
    for &b in stage_input {
        counts[b as usize] += 1;
    }

    let (freqs, active, single_sym) = normalize_frequencies(&counts, n);
    if active == 1 {
        let mut out = Vec::with_capacity(10);
        out.extend_from_slice(&header_word.to_le_bytes());
        out.extend_from_slice(&lz4_stage_len.to_le_bytes());
        out.push(2);
        out.push(single_sym);
        return out;
    }

    // Build cumulative frequency + division-free 63-bit reciprocal table for rANS encode.
    let mut enc_tab = [SymEnc {
        x_max: 0,
        rcp: 0,
        cmpl_freq: 0,
        cum: 0,
    }; 256];
    let mut cum = 0u32;
    for s in 0..256 {
        let f = freqs[s] as u32;
        if f > 0 {
            // ceil(2^63 / f) without a software u128 division; 2^63 + f - 1 fits in u64.
            let rcp = (1u64 << 63).div_ceil(f as u64);
            enc_tab[s] = SymEnc {
                x_max: ((RANS_L >> PROB_BITS) << 16) * f,
                rcp,
                cmpl_freq: (PROB_SCALE as u32) - f,
                cum,
            };
            cum += f;
        }
    }

    // Emit u16 renormalization words into a backward buffer, then reverse into final payload.
    let mut words_rev: Vec<u16> = Vec::with_capacity(n / 2 + 16);
    let mut states = [RANS_L; 4];

    #[inline(always)]
    fn put_sym(state: &mut u32, sym: &SymEnc, words_rev: &mut Vec<u16>) {
        let mut x = *state;
        if x >= sym.x_max {
            words_rev.push((x & 0xFFFF) as u16);
            x >>= 16;
        }
        let q = (((x as u128) * (sym.rcp as u128)) >> 63) as u32;
        *state = x + q * sym.cmpl_freq + sym.cum;
    }

    let rem = n & 3;
    let aligned = n - rem;
    for lane in (0..rem).rev() {
        let b = stage_input[aligned + lane] as usize;
        put_sym(&mut states[lane], &enc_tab[b], &mut words_rev);
    }

    let mut idx = aligned;
    while idx > 0 {
        idx -= 4;
        put_sym(
            &mut states[3],
            &enc_tab[stage_input[idx + 3] as usize],
            &mut words_rev,
        );
        put_sym(
            &mut states[2],
            &enc_tab[stage_input[idx + 2] as usize],
            &mut words_rev,
        );
        put_sym(
            &mut states[1],
            &enc_tab[stage_input[idx + 1] as usize],
            &mut words_rev,
        );
        put_sym(
            &mut states[0],
            &enc_tab[stage_input[idx] as usize],
            &mut words_rev,
        );
    }

    let use_sparse = active <= 127;
    let table_bytes = if use_sparse { 1 + active * 3 } else { 1 + 384 };
    let mut out = Vec::with_capacity(8 + table_bytes + 16 + words_rev.len() * 2);
    out.extend_from_slice(&header_word.to_le_bytes());
    out.extend_from_slice(&lz4_stage_len.to_le_bytes());

    if use_sparse {
        out.push(0);
        out.push(active as u8);
        for (s, &f) in freqs.iter().enumerate() {
            if f > 0 {
                out.push(s as u8);
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
    } else {
        out.push(1);
        for pair in 0..128 {
            let f0 = freqs[pair * 2] as u32;
            let f1 = freqs[pair * 2 + 1] as u32;
            let packed = f0 | (f1 << 12);
            out.push((packed & 0xFF) as u8);
            out.push(((packed >> 8) & 0xFF) as u8);
            out.push(((packed >> 16) & 0xFF) as u8);
        }
    }

    for &st in &states {
        out.extend_from_slice(&st.to_le_bytes());
    }
    for &w in words_rev.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Compress `input` directly using 4-way interleaved 12-bit rANS (`lz4_stage_len == 0`).
pub fn compress_rans_prepend_size(input: &[u8]) -> Vec<u8> {
    encode_rans_core(input, input.len(), 0)
}

/// Maximum LZ4 body length for which we spend extra CPU on the serial 4-context split rANS pass.
/// Above this size, ctx4 only saves ~1–2% over order-0 4-way rANS while roughly tripling encode
/// time and doubling decode time (because `ctx = byte_ctx(prev)` breaks 4-lane ILP), causing
/// frame-rate spikes on detailed 1080p panning/rotating shots.
const CTX4_MAX_LZ4_BODY_BYTES: usize = 32 * 1024;

/// Compress an already-LZ4-compressed body (`lz4_with_4byte_prefix[4..]`) with 4-way interleaved 12-bit rANS
/// (selecting the smaller of single-context or, for small bodies, 4-context split rANS), returning `Some(rans_packet)` only
/// when it strictly beats `lz4_with_4byte_prefix.len()`.
pub fn compress_lz4_body_with_rans(raw_len: usize, lz4_with_prefix: &[u8]) -> Option<Vec<u8>> {
    if lz4_with_prefix.len() < 64 || raw_len >= (RANS_MAGIC_BIT as usize) {
        return None;
    }
    let lz4_body = &lz4_with_prefix[4..];
    let mut best = encode_rans_core(lz4_body, raw_len, lz4_body.len() as u32);
    if (1536..=CTX4_MAX_LZ4_BODY_BYTES).contains(&lz4_body.len()) {
        let ctx4 = encode_rans_ctx4_core(lz4_body, raw_len, lz4_body.len() as u32);
        if ctx4.len() < best.len() {
            best = ctx4;
        }
    }
    if best.len() < lz4_with_prefix.len() {
        Some(best)
    } else {
        None
    }
}

/// Decompress a `RANS_MAGIC_BIT`-prefixed 4-way interleaved rANS (or LZ4 + rANS) payload with strict `max_uncompressed` bounds.
pub fn decompress_rans_bounded(payload: &[u8], max_uncompressed: usize) -> Result<Vec<u8>> {
    if payload.len() < 9 {
        bail!("rANS payload too short: {} bytes", payload.len());
    }
    let header_word = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    let raw_out_len = (header_word & !RANS_MAGIC_BIT) as usize;
    if raw_out_len > max_uncompressed {
        bail!("rANS declared size {raw_out_len} exceeds limit {max_uncompressed}");
    }
    let lz4_stage_len =
        u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
    let out_len = if lz4_stage_len > 0 {
        // Upper bound on valid LZ4 compressed stream size for `max_uncompressed`
        let max_lz4 = max_uncompressed
            .saturating_add(max_uncompressed / 255)
            .saturating_add(64);
        if lz4_stage_len > max_lz4 {
            bail!("rANS LZ4 stage size {lz4_stage_len} exceeds limit {max_lz4}");
        }
        lz4_stage_len
    } else {
        raw_out_len
    };
    let mode = payload[8];
    if raw_out_len == 0 {
        return Ok(Vec::new());
    }

    if mode == 2 {
        if payload.len() < 10 {
            bail!("rANS constant payload missing symbol byte");
        }
        let stage_vec = vec![payload[9]; out_len];
        return if lz4_stage_len > 0 {
            lz4_flex::decompress(&stage_vec, raw_out_len)
                .map_err(|e| anyhow::anyhow!("failed to decompress LZ4 stage after rANS: {e}"))
        } else {
            Ok(stage_vec)
        };
    }

    if mode == 3 {
        let mut pos = 9usize;
        let mut sym_tables = [[0u8; PROB_SCALE]; NUM_CTX];
        let mut freq_tables = [[0u16; 256]; NUM_CTX];
        let mut cum_tables = [[0u16; 256]; NUM_CTX];
        for c in 0..NUM_CTX {
            let freqs = read_freq_table(payload, &mut pos)?;
            let mut cum = 0usize;
            for (s, &f) in freqs.iter().enumerate() {
                if f > 0 {
                    cum_tables[c][s] = cum as u16;
                    freq_tables[c][s] = f;
                    sym_tables[c][cum..cum + f as usize].fill(s as u8);
                    cum += f as usize;
                }
            }
        }
        if pos + 16 > payload.len() {
            bail!("unexpected EOF reading ctx4 rANS initial states");
        }
        let mut states = [0u32; 4];
        for st in &mut states {
            *st = u32::from_le_bytes([
                payload[pos],
                payload[pos + 1],
                payload[pos + 2],
                payload[pos + 3],
            ]);
            pos += 4;
        }
        let word_bytes = &payload[pos..];
        let mut wpos = 0usize;
        let mut stage_vec = vec![0u8; out_len];
        let mut prev = 0u8;
        const MASK: usize = PROB_SCALE - 1;

        for (i, dst) in stage_vec.iter_mut().enumerate() {
            let lane = i & 3;
            let ctx = byte_ctx(prev);
            let mut x = states[lane];
            let slot = (x as usize) & MASK;
            let sym = sym_tables[ctx][slot];
            let f = freq_tables[ctx][sym as usize] as u32;
            let cum = cum_tables[ctx][sym as usize] as u32;
            x = f * (x >> PROB_BITS) + (slot as u32) - cum;
            if x < RANS_L {
                if wpos + 2 > word_bytes.len() {
                    bail!("unexpected EOF renormalizing ctx4 rANS state {lane}");
                }
                let w = u16::from_le_bytes([word_bytes[wpos], word_bytes[wpos + 1]]) as u32;
                wpos += 2;
                x = (x << 16) | w;
            }
            states[lane] = x;
            *dst = sym;
            prev = sym;
        }

        return if lz4_stage_len > 0 {
            lz4_flex::decompress(&stage_vec, raw_out_len)
                .map_err(|e| anyhow::anyhow!("failed to decompress LZ4 stage after ctx4 rANS: {e}"))
        } else {
            Ok(stage_vec)
        };
    }

    let mut freqs = [0u16; 256];
    let mut pos = 9usize;
    match mode {
        0 => {
            if pos >= payload.len() {
                bail!("unexpected EOF reading rANS sparse count");
            }
            let active = payload[pos] as usize;
            pos += 1;
            if active == 0 || pos + active * 3 > payload.len() {
                bail!("invalid rANS sparse frequency table");
            }
            let mut prev_sym: Option<u8> = None;
            for _ in 0..active {
                let s = payload[pos];
                if let Some(ps) = prev_sym {
                    if s <= ps {
                        bail!("non-monotonic symbol in rANS sparse table");
                    }
                }
                prev_sym = Some(s);
                let f = u16::from_le_bytes([payload[pos + 1], payload[pos + 2]]);
                if f == 0 || f > PROB_SCALE as u16 {
                    bail!("invalid rANS symbol frequency {f}");
                }
                freqs[s as usize] = f;
                pos += 3;
            }
        }
        1 => {
            if pos + 384 > payload.len() {
                bail!("unexpected EOF reading rANS dense frequency table");
            }
            for pair in 0..128 {
                let b0 = payload[pos] as u32;
                let b1 = payload[pos + 1] as u32;
                let b2 = payload[pos + 2] as u32;
                pos += 3;
                let packed = b0 | (b1 << 8) | (b2 << 16);
                let f0 = (packed & 0xFFF) as u16;
                let f1 = ((packed >> 12) & 0xFFF) as u16;
                freqs[pair * 2] = f0;
                freqs[pair * 2 + 1] = f1;
            }
        }
        _ => bail!("unknown rANS header mode: {mode}"),
    }

    let sum: usize = freqs.iter().map(|&f| f as usize).sum();
    if sum != PROB_SCALE {
        bail!("invalid rANS frequency sum {sum} (expected {PROB_SCALE})");
    }

    if pos + 16 > payload.len() {
        bail!("unexpected EOF reading rANS initial states");
    }
    let mut s0 = u32::from_le_bytes([
        payload[pos],
        payload[pos + 1],
        payload[pos + 2],
        payload[pos + 3],
    ]);
    let mut s1 = u32::from_le_bytes([
        payload[pos + 4],
        payload[pos + 5],
        payload[pos + 6],
        payload[pos + 7],
    ]);
    let mut s2 = u32::from_le_bytes([
        payload[pos + 8],
        payload[pos + 9],
        payload[pos + 10],
        payload[pos + 11],
    ]);
    let mut s3 = u32::from_le_bytes([
        payload[pos + 12],
        payload[pos + 13],
        payload[pos + 14],
        payload[pos + 15],
    ]);
    pos += 16;

    // Build single-lookup O(1) decode table (`4096 * 4 = 16 KB` in L1 cache!):
    // Packed `u32` entry: `bits 0..8 = sym`, `bits 8..20 = freq`, `bits 20..32 = slot - cum`.
    let mut dec_tab = [0u32; PROB_SCALE];
    let mut cum = 0usize;
    for (s, &freq_u16) in freqs.iter().enumerate() {
        let f = freq_u16 as usize;
        if f > 0 {
            let base_entry = (s as u32) | ((f as u32) << 8);
            for bias in 0..f {
                dec_tab[cum + bias] = base_entry | ((bias as u32) << 20);
            }
            cum += f;
        }
    }

    let mut out = vec![0u8; out_len];
    let stream = &payload[pos..];
    let mut sp = 0usize;
    let mask = (PROB_SCALE as u32) - 1;

    let chunks4 = out_len / 4;
    let tail_len = out_len & 3;
    let out_ptr = out.as_mut_ptr();
    for i in 0..chunks4 {
        let entry0 = dec_tab[(s0 & mask) as usize];
        let entry1 = dec_tab[(s1 & mask) as usize];
        let entry2 = dec_tab[(s2 & mask) as usize];
        let entry3 = dec_tab[(s3 & mask) as usize];

        unsafe {
            let base = out_ptr.add(i * 4);
            *base = (entry0 & 0xFF) as u8;
            *base.add(1) = (entry1 & 0xFF) as u8;
            *base.add(2) = (entry2 & 0xFF) as u8;
            *base.add(3) = (entry3 & 0xFF) as u8;
        }

        s0 = ((entry0 >> 8) & 0xFFF) * (s0 >> PROB_BITS) + (entry0 >> 20);
        s1 = ((entry1 >> 8) & 0xFFF) * (s1 >> PROB_BITS) + (entry1 >> 20);
        s2 = ((entry2 >> 8) & 0xFFF) * (s2 >> PROB_BITS) + (entry2 >> 20);
        s3 = ((entry3 >> 8) & 0xFFF) * (s3 >> PROB_BITS) + (entry3 >> 20);

        let is_last_chunk = (i + 1) == chunks4;
        if s0 < RANS_L && (!is_last_chunk || tail_len > 0) {
            if sp + 2 > stream.len() {
                bail!("unexpected EOF renormalizing rANS state 0");
            }
            s0 = (s0 << 16) | (u16::from_le_bytes([stream[sp], stream[sp + 1]]) as u32);
            sp += 2;
        }
        if s1 < RANS_L && (!is_last_chunk || tail_len > 1) {
            if sp + 2 > stream.len() {
                bail!("unexpected EOF renormalizing rANS state 1");
            }
            s1 = (s1 << 16) | (u16::from_le_bytes([stream[sp], stream[sp + 1]]) as u32);
            sp += 2;
        }
        if s2 < RANS_L && (!is_last_chunk || tail_len > 2) {
            if sp + 2 > stream.len() {
                bail!("unexpected EOF renormalizing rANS state 2");
            }
            s2 = (s2 << 16) | (u16::from_le_bytes([stream[sp], stream[sp + 1]]) as u32);
            sp += 2;
        }
        if s3 < RANS_L && !is_last_chunk {
            if sp + 2 > stream.len() {
                bail!("unexpected EOF renormalizing rANS state 3");
            }
            s3 = (s3 << 16) | (u16::from_le_bytes([stream[sp], stream[sp + 1]]) as u32);
            sp += 2;
        }
    }

    let mut states = [s0, s1, s2, s3];
    let base_idx = chunks4 * 4;
    for lane in 0..tail_len {
        let st = &mut states[lane];
        let entry = dec_tab[(*st & mask) as usize];
        out[base_idx + lane] = (entry & 0xFF) as u8;
        *st = ((entry >> 8) & 0xFFF) * (*st >> PROB_BITS) + (entry >> 20);
        // No further symbols are decoded from `states[lane]` in the tail, so no renormalization needed.
    }

    if lz4_stage_len > 0 {
        lz4_flex::decompress(&out, raw_out_len)
            .map_err(|e| anyhow::anyhow!("failed to decompress LZ4 stage after rANS: {e}"))
    } else {
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_lz4_pack(raw: &[u8]) -> Vec<u8> {
        let mut out = (raw.len() as u32).to_le_bytes().to_vec();
        out.extend_from_slice(&lz4_flex::compress(raw));
        out
    }

    fn test_lz4_unpack(payload: &[u8], max_len: usize) -> Result<Vec<u8>> {
        if payload.len() < 4 {
            bail!("short");
        }
        let n = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
        if n > max_len {
            bail!("too big");
        }
        lz4_flex::decompress(&payload[4..], n).map_err(|e| anyhow::anyhow!("{e}"))
    }

    #[test]
    fn split_balanced_distributes_remainder_evenly() {
        assert_eq!(
            split_balanced(19, 6),
            vec![(0, 4), (4, 7), (7, 10), (10, 13), (13, 16), (16, 19)]
        );
        assert_eq!(split_balanced(3, 6), vec![(0, 1), (1, 2), (2, 3)]);
        assert_eq!(split_balanced(0, 4), Vec::<(usize, usize)>::new());
    }

    #[test]
    fn chunked_roundtrip_and_bounds_validation() {
        let a = b"alpha-band-0123456789".to_vec();
        let b = b"bravo-band-abcdefghij".to_vec();
        let c = b"charlie-band-xyz".to_vec();
        let total = a.len() + b.len() + c.len();
        let pkt = assemble_chunked_packet(
            total,
            &[
                (a.len(), test_lz4_pack(&a), 34, 0, 1),
                (b.len(), test_lz4_pack(&b), 68, 1, 3),
                (c.len(), test_lz4_pack(&c), 34, 3, 4),
            ],
        );

        let (decoded, metas) = decompress_chunked_with_meta(&pkt, total, test_lz4_unpack).unwrap();
        let mut expected = Vec::new();
        expected.extend_from_slice(&a);
        expected.extend_from_slice(&b);
        expected.extend_from_slice(&c);
        assert_eq!(decoded, expected);
        assert_eq!(metas.len(), 3);
        assert_eq!(
            metas[1],
            ChunkBandMeta {
                raw_offset: a.len(),
                raw_len: b.len(),
                tile_count: 68,
                ty_start: 1,
                ty_end: 3,
            }
        );

        // Enforce max_uncompressed before allocating.
        assert!(parse_chunked_spans(&pkt, total - 1).is_err());
        // Reject invalid chunk counts, truncated packets, and trailing garbage.
        assert!(parse_chunked_spans(&pkt[..4], total).is_err());
        let mut bad_count = pkt.clone();
        bad_count[4] = 1;
        assert!(parse_chunked_spans(&bad_count, total).is_err());
        let mut trailing = pkt.clone();
        trailing.push(0);
        assert!(parse_chunked_spans(&trailing, total).is_err());
        assert!(parse_chunked_spans(&pkt[..pkt.len() - 1], total).is_err());
        // Reject mismatched orig_len sum.
        let mut bad_sum = pkt;
        bad_sum[0] = bad_sum[0].wrapping_add(1);
        assert!(parse_chunked_spans(&bad_sum, total + 16).is_err());
    }
}
