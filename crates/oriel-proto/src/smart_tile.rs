//! Pure-Rust adaptive `SmartTile` desktop & video codec (`VideoCodec::SmartTile`).
//!
//! Combines:
//! - Sub-region vertical & horizontal scroll detection (`CopyRectOp`) for near-zero-bandwidth
//!   lossless scrolling even inside windows with fixed toolbars and sidebars.
//! - 64x64 dirty-tile skipping so unchanged regions cost 0 bytes.
//! - Per-tile adaptive lossless (raw/XOR BGRA) vs. lossy 8x8 integer DCT on 4:2:0 YCbCr
//!   with both Intra (I-tile) and zero-MV Inter-frame residual (P-tile) prediction.
//! - Bit-exact encoder/decoder reference reconstruction (zero drift across x86_64/aarch64)
//!   and automatic lossless refinement on idle.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

#[path = "smart_tile_simd.rs"]
pub mod simd;

#[cfg(feature = "gpu-encoder")]
#[path = "smart_tile_gpu.rs"]
pub mod gpu;

#[cfg(feature = "gpu-encoder")]
#[path = "smart_tile_vram.rs"]
pub mod vram;

#[path = "smart_tile_rans.rs"]
pub mod rans;

#[cfg(test)]
thread_local! {
    static FORCE_SCALAR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FORCE_DISABLE_GPU: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
#[inline]
fn snapshot_test_overrides() -> (bool, bool) {
    (FORCE_SCALAR.get(), FORCE_DISABLE_GPU.get())
}

#[cfg(not(test))]
#[inline]
const fn snapshot_test_overrides() -> (bool, bool) {
    (false, false)
}

#[cfg(test)]
#[inline]
fn apply_test_overrides(overrides: (bool, bool)) {
    FORCE_SCALAR.set(overrides.0);
    FORCE_DISABLE_GPU.set(overrides.1);
}

#[cfg(not(test))]
#[inline]
const fn apply_test_overrides(_overrides: (bool, bool)) {}

#[inline]
fn use_simd() -> bool {
    #[cfg(test)]
    {
        !FORCE_SCALAR.get()
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
#[cfg(feature = "gpu-encoder")]
fn use_gpu() -> bool {
    #[cfg(test)]
    {
        !FORCE_DISABLE_GPU.get() && !FORCE_SCALAR.get()
    }
    #[cfg(not(test))]
    {
        true
    }
}

/// Tile edge length in pixels (must be a multiple of 16 for 4:2:0 8x8 DCT blocks).
pub const TILE_SIZE: u32 = 64;

const PACKET_VERSION: u8 = 6;
const FLAG_KEYFRAME: u8 = 1 << 0;
/// Frame carries a dominant scroll motion vector `(mv_dx, mv_dy)` (`i16`, `i16`) after copy rects,
/// allowing tiles to use `MODE_MV_SKIP` or `MODE_FLAG_MV` against the previous reference frame.
const FLAG_FRAME_MV: u8 = 1 << 1;
/// At least one tile in this frame uses `MODE_FLAG_LOCAL_MV` against the previous reference frame,
/// so the decoder must snapshot `bgra` before decoding tiles.
const FLAG_PREV_REF: u8 = 1 << 2;
/// Resize keyframe that preserves the 2D overlapping rectangle `(0..min_w, 0..min_h)` from the
/// previous frame's reference buffer (zero-filling newly exposed right/bottom strips) so unchanged
/// top-left tiles can be skipped (0 bytes) across window resizes.
const FLAG_RESIZE_OVERLAP: u8 = 1 << 3;
/// JPEG XL-style per-tile Adaptive Quantization: every non-SCC Full-Res DCT tile (`MODE_DCT_INTRA`
/// or `MODE_DCT_INTER`, excluding `MODE_FLAG_SUBBLOCK_MASK` and `MODE_FLAG_SPECTRAL_HF`) carries a
/// 1-byte signed `delta_q: i8` offset (`{-4, 0, +4}`) applied to the packet's base `quality`.
const FLAG_TILE_AQ: u8 = 1 << 4;
/// High-quality 4:4:4 Chroma Mode (`quality >= 85`): non-SCC Full-Res `MODE_DCT_INTRA` and
/// `MODE_DCT_INTER` tiles (excluding `MODE_FLAG_SUBBLOCK_MASK`) encode full 64x64 Cb/Cr planes
/// with zero chroma subsampling for crisp colored text/icons/charts on local links.
const FLAG_CHROMA_444: u8 = 1 << 5;

const MODE_LOSSLESS_RAW: u8 = 0;
const MODE_LOSSLESS_XOR: u8 = 1;
const MODE_DCT_INTRA: u8 = 2;
const MODE_DCT_INTER: u8 = 3;
const MODE_DCT_HALF_INTRA: u8 = 4;
const MODE_DCT_HALF_INTER: u8 = 5;
const MODE_DCT_QUARTER_INTRA: u8 = 6;
const MODE_DCT_QUARTER_INTER: u8 = 7;
/// Lossless signed modular residual (`cur - ref`) encoded with Golomb-Rice coding
/// so idle refinement reuses the lossy preview already on the client.
const MODE_LOSSLESS_RESIDUAL: u8 = 8;
/// Exact bit-for-bit copy of `(x0 - mv_dx, y0 - mv_dy, tw, th)` from the previous reference frame.
const MODE_MV_SKIP: u8 = 9;
/// AV1-style Screen Content Coding: single solid color fill (`3 B` `[B,G,R]` or `4 B` `[B,G,R,A]`).
const MODE_SOLID: u8 = 10;
/// AV1-style Screen Content Coding: `2..=16` color exact palette with per-row Neighbor Color Cache
/// inheritance (`u16` bitmask) and 1/2/4-bit packed indices XOR-predicted against the row above.
const MODE_PALETTE: u8 = 11;
/// Practical Screen Content Coding adaptation for FreeType/GTK antialiased text: 2-endpoint
/// linear blend ramp (`c_bg`, `c_fg`, 4-bit `t in 0..=15` XOR-above-row plane).
const MODE_TEXT_RAMP: u8 = 12;
/// AV1-style Screen Content Coding: causal 2D Intra Block Copy (`sub_hdr = 0` whole-tile copy,
/// `sub_hdr = 1` `u64`-masked 8x8 2D sub-block copy + contiguous block-planar unmatched literals).
const MODE_INTRABC: u8 = 13;
/// AV1-style Screen-Content Full-Res Intra DCT: gates off in-loop deblocking/SAO and reconstructs
/// 4:4:4 colored text/UI edges via 2-byte Q6 Chroma-from-Luma `(alpha_cb, alpha_cr)` weights.
const MODE_DCT_SCC_INTRA: u8 = 14;
/// AV1-style Screen-Content Full-Res Inter DCT: gates off in-loop deblocking/SAO and reconstructs
/// 4:4:4 colored text/UI edges via 2-byte Q6 Chroma-from-Luma `(alpha_cb, alpha_cr)` weights.
const MODE_DCT_SCC_INTER: u8 = 15;

const CPU_SCAN_OPAQUE: u8 = 1 << 0;
const CPU_SCAN_SOLID: u8 = 1 << 1;
const CPU_SCAN_SCC: u8 = 1 << 2;

/// Bit flag OR'd onto Full-Res `MODE_DCT_INTER` (zero-MV) to carry a 2-byte `u16` `dirty_16x16_mask`
/// so video-border tiles update only active `16x16` quadrants and leave adjacent static UI untouched.
const MODE_FLAG_SUBBLOCK_MASK: u8 = 1 << 4;
/// Bit flag OR'd onto `MODE_DCT_INTRA` / `MODE_DCT_SCC_INTRA` for JPEG XL-style Spectral Progressive
/// Pass 1 (DC + low-AC zig-zag indices `0..SPECTRAL_SPLIT`). Disjoint from `MODE_FLAG_SUBBLOCK_MASK`
/// because Intra modes never carry a sub-block mask.
const MODE_FLAG_SPECTRAL_BASE: u8 = 1 << 4;
/// Bit flag OR'd onto `MODE_LOSSLESS_RESIDUAL` to enable JPEG XL / WebP-style Subtract-Green
/// reversible color decorrelation `(B-G, G, R-G)` before Golomb-Rice coding. Disjoint from
/// `MODE_FLAG_SUBBLOCK_MASK` and `MODE_FLAG_SPECTRAL_BASE` because it only applies to mode 8.
const MODE_FLAG_SUBTRACT_GREEN: u8 = 1 << 4;
/// Bit flag OR'd onto `MODE_LOSSLESS_RAW` to enable JPEG-LS / JPEG XL Modular `MED` gradient
/// prediction + Subtract-Green `(B-G, G, R-G)` before LZ4+rANS. Disjoint from other bit-4 flags.
const MODE_FLAG_LOSSLESS_MED: u8 = 1 << 4;
/// Bit flag OR'd onto `MODE_MV_SKIP` for Persistent Tile Cache / AV1 Golden-Frame hit: restores a
/// previously decoded lossless 64x64 tile in 2 bytes (`slot: u16`) from the lockstep ring cache.
const MODE_FLAG_CACHE_HIT: u8 = 1 << 4;
/// Number of 64x64 lossless tile slots in the lockstep Persistent Tile Cache (`256 * 16 KiB = 4 MiB` flat slab).
const TILE_CACHE_SLOTS: usize = 256;
/// Bit flag OR'd onto any `MODE_DCT_*INTER` tile mode to carry a per-tile 2D motion vector
/// `(dx: i8, dy: i8)` for panning video and moving objects.
const MODE_FLAG_LOCAL_MV: u8 = 1 << 5;
/// Bit flag OR'd onto `MODE_DCT_INTRA` / `MODE_DCT_SCC_INTRA` for JPEG XL-style Spectral Progressive
/// Pass 2 (high-AC zig-zag indices `SPECTRAL_SPLIT..64`), accumulated onto cached Pass-1 coefficients
/// in the DCT domain with zero duplicate bits and 100% bit-exact parity with single-pass Full-Res DCT.
const MODE_FLAG_SPECTRAL_HF: u8 = 1 << 5;
/// Zig-zag cutoff between Spectral Pass 1 (`0..10`, exact 4x4 upper-left frequency triangle
/// `row + col <= 3`) and Spectral Pass 2 (`10..64`, remaining 54 high-frequency AC coefficients).
const SPECTRAL_SPLIT: usize = 10;
/// Minimum dirty tile count in a single frame to engage Spectral Progressive Pass 1 on Intra tiles
/// (tab switches, new windows, photo-page scrolls, scene cuts), keeping small/medium updates
/// single-pass while engaging on full-window / large-pane bursts (`>= 96` tiles = ~20% of 1080p).
const SPECTRAL_BURST_MIN_TILES: usize = 96;
/// Bit flag OR'd onto any `MODE_DCT_*INTER` tile mode to predict from `(x0 - mv_dx, y0 - mv_dy)`
/// in the previous reference frame instead of `(x0, y0)`.
const MODE_FLAG_MV: u8 = 1 << 6;
/// Bit flag OR'd onto any `MODE_DCT_*` or `MODE_LOSSLESS_RESIDUAL` tile mode to indicate an alpha plane is included.
const MODE_FLAG_ALPHA: u8 = 1 << 7;

/// Window after a tile's last change during which a subsequent change increments its motion streak.
const MOTION_WINDOW: Duration = Duration::from_millis(220);

/// Window between consecutive non-scroll full-screen updates that counts as sustained video/motion
/// for the 2-frame Half-Res hysteresis latch.
const FULL_SCREEN_VIDEO_WINDOW: Duration = Duration::from_millis(500);

/// Window after a dimension change during which a subsequent resize switches to lossy DCT intra
/// keyframes so drag-resizing stays responsive on slower connections (refined losslessly when idle).
const RESIZE_LOSSY_WINDOW: Duration = Duration::from_millis(600);

/// Quality threshold at or below which even a single resize uses a lossy DCT intra keyframe
/// (adaptive congestion control has already detected a slow/congested link).
const RESIZE_CONGESTED_QUALITY: u8 = 68;

/// Number of consecutive motion updates before an opaque tile switches to lossy DCT.
const MOTION_STREAK_THRESHOLD: u8 = 2;

/// How long a lossy tile must stay unchanged before it is refined inside a regular frame
/// while other regions (e.g. a playing video) keep the window from going idle.
const SETTLED_REFINE_DELAY: Duration = Duration::from_millis(150);

/// Maximum settled lossy tiles refined losslessly per regular frame (bounded further by raw bytes).
const SETTLED_REFINE_MAX_TILES: usize = 12;

/// Maximum settled Half/Quarter-Res tiles upgraded via fast Stage-1 Full-Res DCT (at packet
/// quality) per regular frame when a large static region settles beside a playing video.
const SETTLED_STAGE1_MAX_TILES: usize = 24;

/// Raw (pre-LZ4) byte cap for settled refinement tiles appended to a single regular frame.
const SETTLED_REFINE_MAX_RAW_BYTES: usize = 48 * 1024;

/// Maximum number of tiles upgraded per progressive refinement packet (`DEFAULT_REFRESH_MAX_BYTES`
/// remains the primary compressed byte cap on high-entropy frames, while low-byte UI/Stage-1 DCT
/// packets can upgrade up to 384 tiles at once instead of trickling 48 tiles at a time).
pub const DEFAULT_REFRESH_CHUNK_TILES: usize = 384;

/// Target compressed byte budget per progressive lossless refinement packet.
/// Prevents high-entropy paused-video frames from producing 300–550 KB Wi-Fi bursts.
pub const DEFAULT_REFRESH_MAX_BYTES: usize = 48 * 1024;

/// Full-Res DCT quality used by the fast 35 ms Stage-1 progressive de-blur pass.
const STAGE1_DCT_QUALITY: u8 = 80;

/// Maximum supported framebuffer width/height in pixels for untrusted decoded frames.
pub const MAX_FRAME_DIM: u32 = 16_384;

/// Maximum allowed decoded BGRA framebuffer size in bytes (128 MiB).
pub const MAX_DECODED_FRAME_BYTES: usize = 128 * 1024 * 1024;

/// Validate decoded frame dimensions and return `width * height * 4` without overflow.
pub fn validate_frame_dims(width: u32, height: u32) -> Result<usize> {
    if width == 0 || height == 0 || width > MAX_FRAME_DIM || height > MAX_FRAME_DIM {
        bail!("invalid frame dimensions: {width}x{height} (max {MAX_FRAME_DIM})");
    }
    let bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .context("frame dimension byte-size overflow")?;
    if bytes > MAX_DECODED_FRAME_BYTES {
        bail!("decoded frame too large: {bytes} bytes (max {MAX_DECODED_FRAME_BYTES})");
    }
    Ok(bytes)
}

/// Compress a `SmartTile` packet using Zstd-style two-stage `LZ4 + 4-way interleaved rANS`
/// and emit whichever representation is strictly smallest.
/// Small lossless UI/cursor packets (`< 8 KB` LZ4) skip the rANS pass for sub-millisecond latency,
/// while lossy frames, cold keyframes, and idle lossless refresh chunks all benefit from rANS.
fn compress_packet_adaptive(raw: &[u8], used_lossy: bool) -> Vec<u8> {
    let lz4 = lz4_flex::compress_prepend_size(raw);
    let try_rans = if used_lossy {
        raw.len() >= 128
    } else {
        lz4.len() >= 8192
    };
    if try_rans && raw.len() < (rans::RANS_MAGIC_BIT as usize) {
        if let Some(lz4_rans) = rans::compress_lz4_body_with_rans(raw.len(), &lz4) {
            return lz4_rans;
        }
    }
    lz4
}

/// Decompress a size-prepended LZ4 or 4-way interleaved rANS payload while enforcing `max_uncompressed` BEFORE allocating.
pub fn decompress_lz4_bounded(payload: &[u8], max_uncompressed: usize) -> Result<Vec<u8>> {
    if payload.len() < 4 {
        bail!(
            "LZ4 payload too short for size prefix: {} bytes",
            payload.len()
        );
    }
    let header_word = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    if (header_word & rans::RANS_MAGIC_BIT) != 0 {
        return rans::decompress_rans_bounded(payload, max_uncompressed);
    }
    if (header_word & rans::CHUNKED_MAGIC_BIT) != 0 {
        return rans::decompress_chunked_bounded(
            payload,
            max_uncompressed,
            decompress_single_lz4_or_rans,
        );
    }
    let declared = header_word as usize;
    if declared > max_uncompressed {
        bail!("LZ4 declared uncompressed size {declared} exceeds limit {max_uncompressed}");
    }
    lz4_flex::decompress(&payload[4..], declared)
        .context("failed to decompress bounded LZ4 payload")
}

/// Decompress a single non-chunked LZ4 or 4-way interleaved rANS payload (rejects nested chunks).
fn decompress_single_lz4_or_rans(payload: &[u8], max_uncompressed: usize) -> Result<Vec<u8>> {
    if payload.len() < 4 {
        bail!(
            "chunk payload too short for size prefix: {} bytes",
            payload.len()
        );
    }
    let header_word = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    if (header_word & rans::RANS_MAGIC_BIT) != 0 {
        return rans::decompress_rans_bounded(payload, max_uncompressed);
    }
    if (header_word & rans::CHUNKED_MAGIC_BIT) != 0 {
        bail!("nested CHUNKED_MAGIC_BIT payloads are not allowed");
    }
    let declared = header_word as usize;
    if declared > max_uncompressed {
        bail!("LZ4 declared uncompressed size {declared} exceeds limit {max_uncompressed}");
    }
    lz4_flex::decompress(&payload[4..], declared)
        .context("failed to decompress bounded LZ4 payload")
}

/// In-place rectangular pixel copy (used for lossless scroll acceleration).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyRectOp {
    pub dst_x: u16,
    pub dst_y: u16,
    pub w: u16,
    pub h: u16,
    pub src_x: u16,
    pub src_y: u16,
}

/// Apply an in-place rectangular BGRA copy on a `width x height` framebuffer,
/// safely handling overlapping upward, downward, leftward, and rightward shifts.
pub fn apply_copy_rect(bgra: &mut [u8], width: u32, height: u32, op: CopyRectOp) {
    let w = op.w as usize;
    let h = op.h as usize;
    let sx = op.src_x as usize;
    let sy = op.src_y as usize;
    let dx = op.dst_x as usize;
    let dy = op.dst_y as usize;
    let fb_w = width as usize;
    let fb_h = height as usize;

    let Some(needed) = fb_w.checked_mul(fb_h).and_then(|px| px.checked_mul(4)) else {
        return;
    };
    if bgra.len() < needed
        || w == 0
        || h == 0
        || sx + w > fb_w
        || dx + w > fb_w
        || sy + h > fb_h
        || dy + h > fb_h
        || (sx == dx && sy == dy)
    {
        return;
    }

    let row_bytes = w * 4;
    let stride = fb_w * 4;
    if dy > sy {
        // Copying downward: iterate bottom-to-top to avoid overwriting source rows.
        for row in (0..h).rev() {
            let src_off = (sy + row) * stride + sx * 4;
            let dst_off = (dy + row) * stride + dx * 4;
            bgra.copy_within(src_off..src_off + row_bytes, dst_off);
        }
    } else {
        // Copying upward or horizontally: iterate top-to-bottom.
        for row in 0..h {
            let src_off = (sy + row) * stride + sx * 4;
            let dst_off = (dy + row) * stride + dx * 4;
            bgra.copy_within(src_off..src_off + row_bytes, dst_off);
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic fixed-point 8x8 orthonormal DCT-II / IDCT-III (pure i32)
// ---------------------------------------------------------------------------

// Orthonormal 8-point DCT basis constants scaled by 16384 (1 << 14):
// C4 = round(1/sqrt(8) * 16384) = round(0.5 * cos(4*pi/16) * 16384) = 5793
// Ck = round(0.5 * cos(k*pi/16) * 16384)
const C1: i32 = 8034;
const C2: i32 = 7568;
const C3: i32 = 6811;
const C4: i32 = 5793;
const C5: i32 = 4551;
const C6: i32 = 3135;
const C7: i32 = 1598;

#[inline]
fn dct_1d(x: [i32; 8], shift: u32) -> [i32; 8] {
    let round = 1i32 << (shift - 1);
    let s0 = x[0] + x[7];
    let s1 = x[1] + x[6];
    let s2 = x[2] + x[5];
    let s3 = x[3] + x[4];
    let d0 = x[0] - x[7];
    let d1 = x[1] - x[6];
    let d2 = x[2] - x[5];
    let d3 = x[3] - x[4];

    [
        (C4 * (s0 + s1 + s2 + s3) + round) >> shift,
        (C1 * d0 + C3 * d1 + C5 * d2 + C7 * d3 + round) >> shift,
        (C2 * s0 + C6 * s1 - C6 * s2 - C2 * s3 + round) >> shift,
        (C3 * d0 - C7 * d1 - C1 * d2 - C5 * d3 + round) >> shift,
        (C4 * (s0 - s1 - s2 + s3) + round) >> shift,
        (C5 * d0 - C1 * d1 + C7 * d2 + C3 * d3 + round) >> shift,
        (C6 * s0 - C2 * s1 + C2 * s2 - C6 * s3 + round) >> shift,
        (C7 * d0 - C5 * d1 + C3 * d2 - C1 * d3 + round) >> shift,
    ]
}

#[inline]
fn idct_1d(x: [i32; 8], shift: u32) -> [i32; 8] {
    let round = 1i32 << (shift - 1);
    let a0 = C4.wrapping_mul(x[0].wrapping_add(x[4]));
    let a1 = C4.wrapping_mul(x[0].wrapping_sub(x[4]));
    let b0 = C2.wrapping_mul(x[2]).wrapping_add(C6.wrapping_mul(x[6]));
    let b1 = C6.wrapping_mul(x[2]).wrapping_sub(C2.wrapping_mul(x[6]));

    let e0 = a0.wrapping_add(b0);
    let e1 = a1.wrapping_add(b1);
    let e2 = a1.wrapping_sub(b1);
    let e3 = a0.wrapping_sub(b0);

    let o0 = C1
        .wrapping_mul(x[1])
        .wrapping_add(C3.wrapping_mul(x[3]))
        .wrapping_add(C5.wrapping_mul(x[5]))
        .wrapping_add(C7.wrapping_mul(x[7]));
    let o1 = C3
        .wrapping_mul(x[1])
        .wrapping_sub(C7.wrapping_mul(x[3]))
        .wrapping_sub(C1.wrapping_mul(x[5]))
        .wrapping_sub(C5.wrapping_mul(x[7]));
    let o2 = C5
        .wrapping_mul(x[1])
        .wrapping_sub(C1.wrapping_mul(x[3]))
        .wrapping_add(C7.wrapping_mul(x[5]))
        .wrapping_add(C3.wrapping_mul(x[7]));
    let o3 = C7
        .wrapping_mul(x[1])
        .wrapping_sub(C5.wrapping_mul(x[3]))
        .wrapping_add(C3.wrapping_mul(x[5]))
        .wrapping_sub(C1.wrapping_mul(x[7]));

    [
        e0.wrapping_add(o0).wrapping_add(round) >> shift,
        e1.wrapping_add(o1).wrapping_add(round) >> shift,
        e2.wrapping_add(o2).wrapping_add(round) >> shift,
        e3.wrapping_add(o3).wrapping_add(round) >> shift,
        e3.wrapping_sub(o3).wrapping_add(round) >> shift,
        e2.wrapping_sub(o2).wrapping_add(round) >> shift,
        e1.wrapping_sub(o1).wrapping_add(round) >> shift,
        e0.wrapping_sub(o0).wrapping_add(round) >> shift,
    ]
}

/// Forward 2D 8x8 integer DCT. Input values are in `[-255, 255]`.
pub fn dct_8x8(input: &[i32; 64]) -> [i32; 64] {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { simd::avx2::dct_8x8(input) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            return unsafe { simd::neon::dct_8x8(input) };
        }
    }
    #[allow(unreachable_code)]
    simd::dct_8x8_scalar(input)
}

/// Inverse 2D 8x8 integer DCT.
pub fn idct_8x8(coeffs: &[i32; 64]) -> [i32; 64] {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { simd::avx2::idct_8x8(coeffs) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            return unsafe { simd::neon::idct_8x8(coeffs) };
        }
    }
    #[allow(unreachable_code)]
    simd::idct_8x8_scalar(coeffs)
}

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Standard JPEG Annex K luminance quantization matrix (Q=50 baseline).
const BASE_LUMA_QUANT: [u32; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

/// Softer chrominance quantization matrix (caps high-frequency rolloff below JPEG Annex K's
/// `99` wall to reduce sub-tile color blocking at high quality). Must match `smart_tile_vram.rs`.
const BASE_CHROMA_QUANT: [u32; 64] = [
    16, 16, 20, 28, 36, 44, 52, 56, 16, 18, 22, 32, 40, 48, 56, 60, 20, 22, 28, 38, 46, 54, 60, 64,
    28, 32, 38, 46, 54, 60, 64, 68, 36, 40, 46, 54, 60, 64, 68, 72, 44, 48, 54, 60, 64, 68, 72, 74,
    52, 56, 60, 64, 68, 72, 74, 76, 56, 60, 64, 68, 72, 74, 76, 78,
];

fn build_quant_table(base: &[u32; 64], quality: u8) -> [i32; 64] {
    let q = quality.clamp(1, 100) as u32;
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let mut table = [1i32; 64];
    for i in 0..64 {
        let v = ((base[i] * scale + 50) / 100).clamp(1, 255);
        table[i] = v as i32;
    }
    table
}

/// Computes gentle JPEG XL-style psychovisual per-tile quality delta (`+4` smooth gradients/faces,
/// `0` normal, `-4` very busy texture/action on congested links `< Q76`, disabled at `>= Q82`)
/// from 2x2 subsampled luma gradients. Avoids jarring tile-to-tile clarity popping on local links.
/// Matches the GPU VRAM WGSL `encode_vram_tiles_batch` AQ reduction bit-for-bit.
#[inline]
fn compute_tile_aq_delta_q(cur_y: &[i32; 64 * 64], frame_quality: u8) -> i8 {
    if frame_quality >= 82 {
        return 0;
    }
    let mut grad_sum = 0i32;
    for cy in 0..32usize {
        let row0 = (cy * 2) * 64;
        let row1 = row0 + 64;
        for cx in 0..32usize {
            let px0 = cx * 2;
            let y00 = cur_y[row0 + px0];
            let y01 = cur_y[row0 + px0 + 1];
            let y10 = cur_y[row1 + px0];
            grad_sum += (y01 - y00).abs() + (y10 - y00).abs();
        }
    }
    let avg_grad = grad_sum >> 11;
    if avg_grad <= 3 {
        4
    } else if avg_grad > 24 && frame_quality < 76 {
        -4
    } else {
        0
    }
}

#[inline]
fn quantize_div(val: i32, q: i32) -> i32 {
    if val >= 0 {
        (val + (q >> 1)) / q
    } else {
        -((-val + (q >> 1)) / q)
    }
}

/// AV1 / JPEG XL-style Inter AC quantization with a `0.375 * q` rounding bias (wider zero
/// deadzone `[0, 0.625 * q)`), suppressing near-zero temporal AC noise/shimmer on Inter video.
#[inline]
fn quantize_div_deadzone(val: i32, q: i32) -> i32 {
    let bias = (q * 3) >> 3;
    if val >= 0 {
        (val + bias) / q
    } else {
        -((-val + bias) / q)
    }
}

// ---------------------------------------------------------------------------
// Deterministic integer full-range BT.601 BGRA <-> 4:2:0 YCbCr conversion
// ---------------------------------------------------------------------------

/// Sentinel first byte (`0x80` = `-128`) in `MODE_DCT_INTER | MODE_FLAG_LOCAL_MV` indicating
/// 4 independent `32x32` quadrant half-pel motion vectors (`[(dx_h, dy_h); 4]` = 8 bytes).
const SUBTILE_MV_SENTINEL: i8 = i8::MIN;

/// Predicts a 64x64 tile's 4:2:0 YCbCr reference planes from `prev_bgra` using 4 independent
/// `32x32` quadrant half-pel motion vectors `quad_mvs = [TL, TR, BL, BR]`.
#[allow(clippy::too_many_arguments)]
fn bgra_tile_to_ycbcr420_quad_mvs(
    prev_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    quad_mvs: [(i8, i8); 4],
    y_plane: &mut [i32; 64 * 64],
    cb_plane: &mut [i32; 32 * 32],
    cr_plane: &mut [i32; 32 * 32],
) {
    let stride = fb_w as usize * 4;
    for (q_idx, &(dx_h, dy_h)) in quad_mvs.iter().enumerate() {
        let qx = (q_idx & 1) * 32;
        let qy = (q_idx >> 1) * 32;
        let sx_h = ((x0 as i32 + qx as i32) * 2 - dx_h as i32) as usize;
        let sy_h = ((y0 as i32 + qy as i32) * 2 - dy_h as i32) as usize;
        let bx = sx_h >> 1;
        let by = sy_h >> 1;
        let hx = sx_h & 1;
        let hy = sy_h & 1;

        for cy in 0..16usize {
            let py0 = cy * 2;
            let py1 = py0 + 1;
            for cx in 0..16usize {
                let px0 = cx * 2;
                let px1 = px0 + 1;
                let mut cb_sum = 0i32;
                let mut cr_sum = 0i32;
                for &(py, px) in &[(py0, px0), (py0, px1), (py1, px0), (py1, px1)] {
                    let sy0 = (by + py) * stride;
                    let sy1 = (by + py + hy) * stride;
                    let sx0 = (bx + px) * 4;
                    let sx1 = (bx + px + hx) * 4;
                    let (r, g, b) = if hx == 0 && hy == 0 {
                        let p = sy0 + sx0;
                        (
                            prev_bgra[p + 2] as i32,
                            prev_bgra[p + 1] as i32,
                            prev_bgra[p] as i32,
                        )
                    } else {
                        let p00 = sy0 + sx0;
                        let p01 = sy0 + sx1;
                        let p10 = sy1 + sx0;
                        let p11 = sy1 + sx1;
                        let b = (prev_bgra[p00] as i32
                            + prev_bgra[p01] as i32
                            + prev_bgra[p10] as i32
                            + prev_bgra[p11] as i32
                            + 2)
                            >> 2;
                        let g = (prev_bgra[p00 + 1] as i32
                            + prev_bgra[p01 + 1] as i32
                            + prev_bgra[p10 + 1] as i32
                            + prev_bgra[p11 + 1] as i32
                            + 2)
                            >> 2;
                        let r = (prev_bgra[p00 + 2] as i32
                            + prev_bgra[p01 + 2] as i32
                            + prev_bgra[p10 + 2] as i32
                            + prev_bgra[p11 + 2] as i32
                            + 2)
                            >> 2;
                        (r, g, b)
                    };
                    let (yv, cbv, crv) = rgb_to_ycbcr(r, g, b);
                    y_plane[(qy + py) * 64 + (qx + px)] = yv;
                    cb_sum += cbv;
                    cr_sum += crv;
                }
                let c_idx = ((qy >> 1) + cy) * 32 + ((qx >> 1) + cx);
                cb_plane[c_idx] = (cb_sum + 2) >> 2;
                cr_plane[c_idx] = (cr_sum + 2) >> 2;
            }
        }
    }
}

/// Fast 4-quadrant `32x32` sub-tile motion search for a 64x64 tile when a single tile MV leaves
/// high residual error (e.g. moving foreground object crossing static background).
/// Returns `Some([(dx_h, dy_h); 4])` only when the 4 quadrants beat the single MV by >= 25%.
#[allow(clippy::too_many_arguments)]
fn try_find_quad_mvs_32x32(
    prev_ref: &[u8],
    cur_bgra: &[u8],
    fb_w: u32,
    fb_h: u32,
    x0: u32,
    y0: u32,
    local_y0: u32,
    base_mv_hpel: (i8, i8),
) -> Option<[(i8, i8); 4]> {
    let stride = fb_w as usize * 4;
    let quad_sad = |qx: usize, qy: usize, dx: i32, dy: i32| -> Option<u32> {
        let sx = x0 as i32 + qx as i32 - dx;
        let sy = y0 as i32 + qy as i32 - dy;
        if sx < 0 || sy < 0 || (sx as u32) + 32 > fb_w || (sy as u32) + 32 > fb_h {
            return None;
        }
        let mut sad = 0u32;
        for py in (0..32usize).step_by(2) {
            let c_row = (local_y0 as usize + qy + py) * stride + (x0 as usize + qx) * 4;
            let p_row = (sy as usize + py) * stride + (sx as usize) * 4;
            for px in (0..32usize).step_by(2) {
                let c = c_row + px * 4;
                let p = p_row + px * 4;
                sad += cur_bgra[c + 1].abs_diff(prev_ref[p + 1]) as u32;
            }
        }
        Some(sad)
    };

    let base_dx = (base_mv_hpel.0 as i32) >> 1;
    let base_dy = (base_mv_hpel.1 as i32) >> 1;
    let mut base_total = 0u32;
    let mut best_total = 0u32;
    let mut mvs = [(0i8, 0i8); 4];
    for (q_idx, slot) in mvs.iter_mut().enumerate() {
        let qx = (q_idx & 1) * 32;
        let qy = (q_idx >> 1) * 32;
        let b_sad = quad_sad(qx, qy, base_dx, base_dy)?;
        base_total += b_sad;

        let mut best_dx = base_dx;
        let mut best_dy = base_dy;
        let mut best_s = b_sad;
        if let Some(z_sad) = quad_sad(qx, qy, 0, 0) {
            if z_sad < best_s {
                best_s = z_sad;
                best_dx = 0;
                best_dy = 0;
            }
        }
        for &step in &[4i32, 2, 1] {
            for &(ddx, ddy) in &[(-step, 0), (step, 0), (0, -step), (0, step)] {
                let ndx = (best_dx + ddx).clamp(-16, 16);
                let ndy = (best_dy + ddy).clamp(-16, 16);
                if let Some(s) = quad_sad(qx, qy, ndx, ndy) {
                    if s < best_s {
                        best_s = s;
                        best_dx = ndx;
                        best_dy = ndy;
                    }
                }
            }
        }
        best_total += best_s;
        *slot = ((best_dx * 2) as i8, (best_dy * 2) as i8);
    }

    let any_distinct = mvs.iter().any(|&m| m != mvs[0]);
    if any_distinct && base_total >= 1024 && best_total * 4 < base_total * 3 {
        Some(mvs)
    } else {
        None
    }
}

/// Converts a BGRA tile at half-pel origin `(x0_hpel, y0_hpel)` into full-resolution 4:4:4 YCbCr
/// planes (`64x64` each, padded by repeating edge pixels) for `FLAG_CHROMA_444`.
#[allow(clippy::too_many_arguments)]
fn bgra_tile_to_ycbcr444_hpel(
    bgra: &[u8],
    fb_w: u32,
    x0_hpel: u32,
    y0_hpel: u32,
    tw: u32,
    th: u32,
    y_plane: &mut [i32; 64 * 64],
    cb_plane: &mut [i32; 64 * 64],
    cr_plane: &mut [i32; 64 * 64],
) {
    let stride = fb_w as usize * 4;
    let max_x = (tw as usize).saturating_sub(1);
    let max_y = (th as usize).saturating_sub(1);
    let base_x = (x0_hpel >> 1) as usize;
    let base_y = (y0_hpel >> 1) as usize;
    let hx = (x0_hpel & 1) as usize;
    let hy = (y0_hpel & 1) as usize;
    for py in 0..64usize {
        let sy0 = base_y + py.min(max_y);
        let sy1 = base_y + (py + hy).min(max_y);
        let row0 = sy0 * stride;
        let row1 = sy1 * stride;
        for px in 0..64usize {
            let sx0 = base_x + px.min(max_x);
            let sx1 = base_x + (px + hx).min(max_x);
            let (r, g, b) = if hx == 0 && hy == 0 {
                let p = row0 + sx0 * 4;
                (bgra[p + 2] as i32, bgra[p + 1] as i32, bgra[p] as i32)
            } else {
                let p00 = row0 + sx0 * 4;
                let p01 = row0 + sx1 * 4;
                let p10 = row1 + sx0 * 4;
                let p11 = row1 + sx1 * 4;
                let b =
                    (bgra[p00] as i32 + bgra[p01] as i32 + bgra[p10] as i32 + bgra[p11] as i32 + 2)
                        >> 2;
                let g = (bgra[p00 + 1] as i32
                    + bgra[p01 + 1] as i32
                    + bgra[p10 + 1] as i32
                    + bgra[p11 + 1] as i32
                    + 2)
                    >> 2;
                let r = (bgra[p00 + 2] as i32
                    + bgra[p01 + 2] as i32
                    + bgra[p10 + 2] as i32
                    + bgra[p11 + 2] as i32
                    + 2)
                    >> 2;
                (r, g, b)
            };
            let (yv, cbv, crv) = rgb_to_ycbcr(r, g, b);
            let idx = py * 64 + px;
            y_plane[idx] = yv;
            cb_plane[idx] = cbv;
            cr_plane[idx] = crv;
        }
    }
}

/// Converts full-resolution 4:4:4 YCbCr (+ optional Alpha) planes back to BGRA.
#[allow(clippy::too_many_arguments)]
fn ycbcr444_to_bgra_tile(
    y_plane: &[i32; 64 * 64],
    cb_plane: &[i32; 64 * 64],
    cr_plane: &[i32; 64 * 64],
    a_plane: Option<&[i32; 64 * 64]>,
    bgra: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) {
    let stride = fb_w as usize * 4;
    for py in 0..(th as usize) {
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..(tw as usize) {
            let idx = py * 64 + px;
            let a = a_plane.map_or(255, |ap| ap[idx].clamp(0, 255) as u8);
            let (r, g, b) = ycbcr_to_rgb(y_plane[idx], cb_plane[idx], cr_plane[idx]);
            let p = row_off + px * 4;
            bgra[p] = b.min(a);
            bgra[p + 1] = g.min(a);
            bgra[p + 2] = r.min(a);
            bgra[p + 3] = a;
        }
    }
}

#[inline]
fn rgb_to_ycbcr(r: i32, g: i32, b: i32) -> (i32, i32, i32) {
    let y = ((77 * r + 150 * g + 29 * b + 128) >> 8).clamp(0, 255);
    let cb = (((-43 * r - 85 * g + 128 * b + 128) >> 8) + 128).clamp(0, 255);
    let cr = (((128 * r - 107 * g - 21 * b + 128) >> 8) + 128).clamp(0, 255);
    (y, cb, cr)
}

#[inline]
fn ycbcr_to_rgb(y: i32, cb: i32, cr: i32) -> (u8, u8, u8) {
    let c = cb - 128;
    let d = cr - 128;
    let r = (y + ((359 * d + 128) >> 8)).clamp(0, 255) as u8;
    let g = (y - ((88 * c + 183 * d + 128) >> 8)).clamp(0, 255) as u8;
    let b = (y + ((454 * c + 128) >> 8)).clamp(0, 255) as u8;
    (r, g, b)
}

/// Extract a tile `(x0, y0, tw, th)` from a BGRA framebuffer into padded 64x64 Y and 32x32 Cb/Cr planes.
/// Edge pixels are replicated to fill partial tiles so 8x8 DCT blocks have no artificial sharp borders.
#[allow(clippy::too_many_arguments)]
fn bgra_tile_to_ycbcr420(
    bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    y_plane: &mut [i32; 64 * 64],
    cb_plane: &mut [i32; 32 * 32],
    cr_plane: &mut [i32; 32 * 32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::bgra_tile_to_ycbcr420(
                    bgra, fb_w, x0, y0, tw, th, y_plane, cb_plane, cr_plane,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            unsafe {
                simd::neon::bgra_tile_to_ycbcr420(
                    bgra, fb_w, x0, y0, tw, th, y_plane, cb_plane, cr_plane,
                );
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    simd::bgra_tile_to_ycbcr420_scalar(bgra, fb_w, x0, y0, tw, th, y_plane, cb_plane, cr_plane);
}

/// Extract a motion-predicted tile `(x0_hpel, y0_hpel)` (half-pixel units: `2 * sx + hx`, `2 * sy + hy`)
/// into padded 64x64 Y and 32x32 Cb/Cr planes using bit-exact integer bilinear interpolation.
#[allow(clippy::too_many_arguments)]
fn bgra_tile_to_ycbcr420_hpel(
    bgra: &[u8],
    fb_w: u32,
    x0_hpel: u32,
    y0_hpel: u32,
    tw: u32,
    th: u32,
    y_plane: &mut [i32; 64 * 64],
    cb_plane: &mut [i32; 32 * 32],
    cr_plane: &mut [i32; 32 * 32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::bgra_tile_to_ycbcr420_hpel(
                    bgra, fb_w, x0_hpel, y0_hpel, tw, th, y_plane, cb_plane, cr_plane,
                );
            }
            return;
        }
    }
    simd::bgra_tile_to_ycbcr420_hpel_scalar(
        bgra, fb_w, x0_hpel, y0_hpel, tw, th, y_plane, cb_plane, cr_plane,
    );
}

/// Write reconstructed 64x64 Y + 32x32 Cb/Cr (+ optional 64x64 Alpha) planes back into a BGRA tile.
/// When `a_plane` is `Some`, RGB channels are clamped to `<= A` to preserve valid premultiplied ARGB8888.
#[allow(clippy::too_many_arguments)]
fn ycbcr420_to_bgra_tile(
    y_plane: &[i32; 64 * 64],
    cb_plane: &[i32; 32 * 32],
    cr_plane: &[i32; 32 * 32],
    a_plane: Option<&[i32; 64 * 64]>,
    bgra: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::ycbcr420_to_bgra_tile(
                    y_plane, cb_plane, cr_plane, a_plane, bgra, fb_w, x0, y0, tw, th,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            unsafe {
                simd::neon::ycbcr420_to_bgra_tile(
                    y_plane, cb_plane, cr_plane, a_plane, bgra, fb_w, x0, y0, tw, th,
                );
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    simd::ycbcr420_to_bgra_tile_scalar(
        y_plane, cb_plane, cr_plane, a_plane, bgra, fb_w, x0, y0, tw, th,
    );
}

#[allow(clippy::too_many_arguments)]
fn ycbcr420_cfl_to_bgra_tile(
    y_plane: &[i32; 64 * 64],
    cb_plane: &[i32; 32 * 32],
    cr_plane: &[i32; 32 * 32],
    a_plane: Option<&[i32; 64 * 64]>,
    alpha_cb: i8,
    alpha_cr: i8,
    bgra: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::ycbcr420_cfl_to_bgra_tile(
                    y_plane, cb_plane, cr_plane, a_plane, alpha_cb, alpha_cr, bgra, fb_w, x0, y0,
                    tw, th,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            unsafe {
                simd::neon::ycbcr420_cfl_to_bgra_tile(
                    y_plane, cb_plane, cr_plane, a_plane, alpha_cb, alpha_cr, bgra, fb_w, x0, y0,
                    tw, th,
                );
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    simd::ycbcr420_cfl_to_bgra_tile_scalar(
        y_plane, cb_plane, cr_plane, a_plane, alpha_cb, alpha_cr, bgra, fb_w, x0, y0, tw, th,
    );
}

#[inline]
fn solve_cfl_q6(sum_yy: i32, sum_yc: i32) -> i8 {
    if sum_yy < 256 {
        return 0;
    }
    let mut uyy = sum_yy as u32;
    let mut ayc = sum_yc.unsigned_abs();
    if uyy > 1_048_576 {
        uyy >>= 6;
        ayc >>= 6;
    }
    let mag = (((ayc << 6) + (uyy >> 1)) / uyy).min(127) as i32;
    if sum_yc < 0 {
        (-mag) as i8
    } else {
        mag as i8
    }
}

/// Bit-exact 32-bit integer least-squares Chroma-from-Luma `(alpha_cb, alpha_cr)` fitter
/// matching the GPU WGSL `solve_cfl_q6` reduction bit-for-bit.
#[allow(clippy::too_many_arguments)]
fn fit_cfl_alphas_cpu(
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    local_y0: u32,
    tw: u32,
    th: u32,
    recon_y: &[i32; 64 * 64],
    recon_cb: &[i32; 32 * 32],
    recon_cr: &[i32; 32 * 32],
) -> (i8, i8) {
    if tw == 0 || th == 0 {
        return (0, 0);
    }
    let stride = fb_w as usize * 4;
    let tw_u = tw as usize;
    let th_u = th as usize;
    let max_x = tw_u - 1;
    let max_y = th_u - 1;
    let mut sum_yy: i32 = 0;
    let mut sum_ycb: i32 = 0;
    let mut sum_ycr: i32 = 0;

    for py in 0..th_u {
        let row_off = (local_y0 as usize + py) * stride + (x0 as usize) * 4;
        let cy = py >> 1;
        let py0 = cy * 2;
        let py1 = (py0 + 1).min(max_y);
        for px in 0..tw_u {
            let p = row_off + px * 4;
            let b = cur_bgra[p] as i32;
            let g = cur_bgra[p + 1] as i32;
            let r = cur_bgra[p + 2] as i32;
            let (_, cur_cb, cur_cr) = rgb_to_ycbcr(r, g, b);

            let cx = px >> 1;
            let px0 = cx * 2;
            let px1 = (px0 + 1).min(max_x);
            let y_avg = (recon_y[py0 * 64 + px0]
                + recon_y[py0 * 64 + px1]
                + recon_y[py1 * 64 + px0]
                + recon_y[py1 * 64 + px1]
                + 2)
                >> 2;
            let y_ac = recon_y[py * 64 + px] - y_avg;
            let c_idx = cy * 32 + cx;
            sum_yy += y_ac * y_ac;
            sum_ycb += y_ac * (cur_cb - recon_cb[c_idx]);
            sum_ycr += y_ac * (cur_cr - recon_cr[c_idx]);
        }
    }
    (solve_cfl_q6(sum_yy, sum_ycb), solve_cfl_q6(sum_yy, sum_ycr))
}

/// Extract the alpha channel of a tile `(x0, y0, tw, th)` into a padded 64x64 plane.
fn bgra_tile_to_alpha(
    bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    a_plane: &mut [i32; 64 * 64],
) {
    let stride = fb_w as usize * 4;
    let max_x = tw as usize - 1;
    let max_y = th as usize - 1;
    for py in 0..64usize {
        let sy = (y0 as usize) + py.min(max_y);
        let row_base = sy * stride;
        for px in 0..64usize {
            let sx = (x0 as usize) + px.min(max_x);
            a_plane[py * 64 + px] = bgra[row_base + sx * 4 + 3] as i32;
        }
    }
}

/// Extract the alpha channel of a motion-predicted tile `(x0_hpel, y0_hpel)` into a padded 64x64 plane.
fn bgra_tile_to_alpha_hpel(
    bgra: &[u8],
    fb_w: u32,
    x0_hpel: u32,
    y0_hpel: u32,
    tw: u32,
    th: u32,
    a_plane: &mut [i32; 64 * 64],
) {
    let sx = x0_hpel >> 1;
    let sy = y0_hpel >> 1;
    let hx = (x0_hpel & 1) as usize;
    let hy = (y0_hpel & 1) as usize;
    if hx == 0 && hy == 0 {
        bgra_tile_to_alpha(bgra, fb_w, sx, sy, tw, th, a_plane);
        return;
    }
    let stride = fb_w as usize * 4;
    let max_x = tw as usize - 1;
    let max_y = th as usize - 1;
    for py in 0..64usize {
        let cy0 = py.min(max_y);
        let cy1 = (cy0 + hy).min(max_y);
        let row0 = (sy as usize + cy0) * stride;
        let row1 = (sy as usize + cy1) * stride;
        for px in 0..64usize {
            let cx0 = px.min(max_x);
            let cx1 = (cx0 + hx).min(max_x);
            let a00 = bgra[row0 + (sx as usize + cx0) * 4 + 3] as i32;
            let a01 = bgra[row0 + (sx as usize + cx1) * 4 + 3] as i32;
            let a10 = bgra[row1 + (sx as usize + cx0) * 4 + 3] as i32;
            let a11 = bgra[row1 + (sx as usize + cx1) * 4 + 3] as i32;
            a_plane[py * 64 + px] = match (hx, hy) {
                (1, 0) => (a00 + a01 + 1) >> 1,
                (0, 1) => (a00 + a10 + 1) >> 1,
                _ => (a00 + a01 + a10 + a11 + 2) >> 2,
            };
        }
    }
}

/// Extract a 2x2-downsampled tile `(x0, y0, tw, th)` into padded 32x32 Y and 16x16 Cb/Cr planes.
/// Used for progressive fast motion/scroll encoding at HiDPI (4x fewer pixels & DCT blocks).
#[allow(clippy::too_many_arguments)]
fn bgra_tile_to_ycbcr420_half(
    bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    y_plane: &mut [i32; 32 * 32],
    cb_plane: &mut [i32; 16 * 16],
    cr_plane: &mut [i32; 16 * 16],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::bgra_tile_to_ycbcr420_half(
                    bgra, fb_w, x0, y0, tw, th, y_plane, cb_plane, cr_plane,
                );
            }
            return;
        }
    }
    simd::bgra_tile_to_ycbcr420_half_scalar(
        bgra, fb_w, x0, y0, tw, th, y_plane, cb_plane, cr_plane,
    );
}

/// Write reconstructed 32x32 Y + 16x16 Cb/Cr (+ optional 32x32 Alpha) planes back into a BGRA tile
/// using deterministic integer bilinear upscaling (bit-identical on encoder and decoder).
#[allow(clippy::too_many_arguments)]
fn ycbcr420_half_to_bgra_tile(
    y_plane: &[i32; 32 * 32],
    cb_plane: &[i32; 16 * 16],
    cr_plane: &[i32; 16 * 16],
    a_plane: Option<&[i32; 32 * 32]>,
    bgra: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::ycbcr420_half_to_bgra_tile(
                    y_plane, cb_plane, cr_plane, a_plane, bgra, fb_w, x0, y0, tw, th,
                );
            }
            return;
        }
    }
    simd::ycbcr420_half_to_bgra_tile_scalar(
        y_plane, cb_plane, cr_plane, a_plane, bgra, fb_w, x0, y0, tw, th,
    );
}

/// Extract a 2x2-downsampled alpha plane `(32x32)` for a tile `(x0, y0, tw, th)`.
fn bgra_tile_to_alpha_half(
    bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    a_plane: &mut [i32; 32 * 32],
) {
    let stride = fb_w as usize * 4;
    let max_x = tw as usize - 1;
    let max_y = th as usize - 1;
    for hy in 0..32usize {
        let sy0 = (y0 as usize) + (hy * 2).min(max_y);
        let sy1 = (y0 as usize) + (hy * 2 + 1).min(max_y);
        let row0 = sy0 * stride;
        let row1 = sy1 * stride;
        for hx in 0..32usize {
            let sx0 = (x0 as usize) + (hx * 2).min(max_x);
            let sx1 = (x0 as usize) + (hx * 2 + 1).min(max_x);
            let a00 = bgra[row0 + sx0 * 4 + 3] as i32;
            let a01 = bgra[row0 + sx1 * 4 + 3] as i32;
            let a10 = bgra[row1 + sx0 * 4 + 3] as i32;
            let a11 = bgra[row1 + sx1 * 4 + 3] as i32;
            a_plane[hy * 32 + hx] = (a00 + a01 + a10 + a11 + 2) >> 2;
        }
    }
}

/// Extract a 4x4-downsampled tile `(x0, y0, tw, th)` into padded 16x16 Y and 8x8 Cb/Cr planes.
/// Used as a heavy-congestion fallback for large HiDPI video/motion updates (16x fewer pixels).
#[allow(clippy::too_many_arguments)]
fn bgra_tile_to_ycbcr420_quarter(
    bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    y_plane: &mut [i32; 16 * 16],
    cb_plane: &mut [i32; 8 * 8],
    cr_plane: &mut [i32; 8 * 8],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::bgra_tile_to_ycbcr420_quarter(
                    bgra, fb_w, x0, y0, tw, th, y_plane, cb_plane, cr_plane,
                );
            }
            return;
        }
    }
    simd::bgra_tile_to_ycbcr420_quarter_scalar(
        bgra, fb_w, x0, y0, tw, th, y_plane, cb_plane, cr_plane,
    );
}

/// Write reconstructed 16x16 Y + 8x8 Cb/Cr (+ optional 16x16 Alpha) planes back into a BGRA tile
/// using deterministic integer 4x4 bilinear upscaling (bit-identical on encoder and decoder).
#[allow(clippy::too_many_arguments)]
fn ycbcr420_quarter_to_bgra_tile(
    y_plane: &[i32; 16 * 16],
    cb_plane: &[i32; 8 * 8],
    cr_plane: &[i32; 8 * 8],
    a_plane: Option<&[i32; 16 * 16]>,
    bgra: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::ycbcr420_quarter_to_bgra_tile(
                    y_plane, cb_plane, cr_plane, a_plane, bgra, fb_w, x0, y0, tw, th,
                );
            }
            return;
        }
    }
    simd::ycbcr420_quarter_to_bgra_tile_scalar(
        y_plane, cb_plane, cr_plane, a_plane, bgra, fb_w, x0, y0, tw, th,
    );
}

/// Extract a 4x4-downsampled alpha plane `(16x16)` for a tile `(x0, y0, tw, th)`.
fn bgra_tile_to_alpha_quarter(
    bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    a_plane: &mut [i32; 16 * 16],
) {
    let stride = fb_w as usize * 4;
    let max_x = tw as usize - 1;
    let max_y = th as usize - 1;
    for qy in 0..16usize {
        let base_y = qy * 4;
        for qx in 0..16usize {
            let base_x = qx * 4;
            let mut sum_a = 0i32;
            for dy in 0..4usize {
                let sy = (y0 as usize) + (base_y + dy).min(max_y);
                let row = sy * stride;
                for dx in 0..4usize {
                    let sx = (x0 as usize) + (base_x + dx).min(max_x);
                    sum_a += bgra[row + sx * 4 + 3] as i32;
                }
            }
            a_plane[qy * 16 + qx] = (sum_a + 8) >> 4;
        }
    }
}

// ---------------------------------------------------------------------------
// Compact RLE + zigzag DCT block serialization
// ---------------------------------------------------------------------------

/// Write a quantized signed coefficient using 1 byte for `[-127, 127]` or 3 bytes (`0x80` + i16 LE).
#[inline]
fn write_coeff(out: &mut Vec<u8>, v: i32) {
    if (-127..=127).contains(&v) {
        out.push(v as i8 as u8);
    } else {
        out.push(0x80);
        let clamped = v.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        out.extend_from_slice(&clamped.to_le_bytes());
    }
}

#[inline]
fn read_coeff(data: &[u8], pos: &mut usize) -> Result<i32> {
    if *pos >= data.len() {
        bail!("unexpected EOF reading DCT coefficient");
    }
    let tag = data[*pos];
    *pos += 1;
    if tag == 0x80 {
        if *pos + 2 > data.len() {
            bail!("unexpected EOF reading i16 DCT coefficient");
        }
        let v = i16::from_le_bytes([data[*pos], data[*pos + 1]]) as i32;
        *pos += 2;
        Ok(v)
    } else {
        Ok(tag as i8 as i32)
    }
}

/// Serialize one quantized 8x8 block (DC delta-coded against `prev_dc`, AC zero-run + EOB).
fn encode_rle_block(q_block: &[i32; 64], prev_dc: &mut i32, out: &mut Vec<u8>) {
    let dc = q_block[0];
    write_coeff(out, dc - *prev_dc);
    *prev_dc = dc;

    let mut last_nz = 0usize;
    for zi in (1..64).rev() {
        if q_block[ZIGZAG[zi]] != 0 {
            last_nz = zi;
            break;
        }
    }
    if last_nz == 0 {
        out.push(0); // EOB immediately
        return;
    }

    let mut zeros = 0u8;
    for zi in 1..=last_nz {
        let v = q_block[ZIGZAG[zi]];
        if v == 0 {
            zeros += 1;
        } else {
            // Token byte: bit 7 = 0 means (run + 1) followed by coeff; 0 = EOB.
            // Since last_nz <= 63, zeros <= 62, so (zeros + 1) is always in 1..=63.
            out.push(zeros + 1);
            write_coeff(out, v);
            zeros = 0;
        }
    }
    if last_nz < 63 {
        out.push(0); // EOB
    }
}

/// Reversible integer 2x2 lifting Walsh-Hadamard transform over 4 quantized 8x8 DC coefficients
/// `(d00, d01, d10, d11)` representing a 16x16 superblock.
/// Maps identical `[c, c, c, c]` blocks to `(c, 0, 0, 0)` with zero dynamic-range expansion and 100% lossless inverse!
#[inline]
fn fwd_wht_2x2_reversible(d00: i32, d01: i32, d10: i32, d11: i32) -> (i32, i32, i32, i32) {
    let h0 = d01 - d00;
    let l0 = d00 + (h0 >> 1);
    let h1 = d11 - d10;
    let l1 = d10 + (h1 >> 1);
    let w10 = l1 - l0;
    let w00 = l0 + (w10 >> 1);
    let w11 = h1 - h0;
    let w01 = h0 + (w11 >> 1);
    (w00, w01, w10, w11)
}

#[inline]
fn inv_wht_2x2_reversible(w00: i32, w01: i32, w10: i32, w11: i32) -> (i32, i32, i32, i32) {
    let h0 = w01.wrapping_sub(w11 >> 1);
    let h1 = h0.wrapping_add(w11);
    let l0 = w00.wrapping_sub(w10 >> 1);
    let l1 = l0.wrapping_add(w10);
    let d00 = l0.wrapping_sub(h0 >> 1);
    let d01 = d00.wrapping_add(h0);
    let d10 = l1.wrapping_sub(h1 >> 1);
    let d11 = d10.wrapping_add(h1);
    (d00, d01, d10, d11)
}

#[inline]
fn apply_fwd_superblock_wht_dcs(dcs: &mut [i32], blocks_x: usize, blocks_y: usize) {
    let sb_x = blocks_x / 2;
    let sb_y = blocks_y / 2;
    for sy in 0..sb_y {
        let r0 = (sy * 2) * blocks_x;
        let r1 = r0 + blocks_x;
        for sx in 0..sb_x {
            let c0 = sx * 2;
            let (w00, w01, w10, w11) = fwd_wht_2x2_reversible(
                dcs[r0 + c0],
                dcs[r0 + c0 + 1],
                dcs[r1 + c0],
                dcs[r1 + c0 + 1],
            );
            dcs[r0 + c0] = w00;
            dcs[r0 + c0 + 1] = w01;
            dcs[r1 + c0] = w10;
            dcs[r1 + c0 + 1] = w11;
        }
    }
}

#[inline]
fn apply_inv_superblock_wht_dcs(dcs: &mut [i32], blocks_x: usize, blocks_y: usize) {
    let sb_x = blocks_x / 2;
    let sb_y = blocks_y / 2;
    for sy in 0..sb_y {
        let r0 = (sy * 2) * blocks_x;
        let r1 = r0 + blocks_x;
        for sx in 0..sb_x {
            let c0 = sx * 2;
            let (d00, d01, d10, d11) = inv_wht_2x2_reversible(
                dcs[r0 + c0],
                dcs[r0 + c0 + 1],
                dcs[r1 + c0],
                dcs[r1 + c0 + 1],
            );
            dcs[r0 + c0] = d00;
            dcs[r0 + c0 + 1] = d01;
            dcs[r1 + c0] = d10;
            dcs[r1 + c0 + 1] = d11;
        }
    }
}

const PLANE_MODE_DENSE: u8 = 0;
const PLANE_MODE_CBP: u8 = 1;
const PLANE_MODE_ZERO: u8 = 2;
/// Variable transform size: 4x4 grid of 16x16 integer DCT blocks (`TX_16x16`) with a 16-bit CBP
/// bitmask for smooth non-SCC 64x64 luma planes (4x fewer block boundaries, higher compaction).
const PLANE_MODE_TX16: u8 = 3;
/// 8x8 grid of 8x8 2D Asymmetric Discrete Sine Transform (`ADST`, DST-VII) blocks with a 64-bit
/// CBP bitmask for edge-growing residuals on non-SCC 64x64 luma planes.
const PLANE_MODE_ADST: u8 = 4;
/// Rectangular `16x8` DCT (`TX_16x8`, 4x8 grid of 32 blocks with 32-bit CBP) for horizontally
/// smooth / vertically detailed non-SCC 64x64 luma planes.
const PLANE_MODE_TX16X8: u8 = 5;
/// Rectangular `8x16` DCT (`TX_8x16`, 8x4 grid of 32 blocks with 32-bit CBP) for vertically
/// smooth / horizontally detailed non-SCC 64x64 luma planes.
const PLANE_MODE_TX8X16: u8 = 6;
/// Bit flag OR'd onto `PLANE_MODE_*` for Full-Res 64x64 Intra luma planes to carry 4 corner bytes
/// `[c00, c10, c01, c11]` defining a 2D bilinear Planar / H / V predictor (AV1 SMOOTH_PRED).
const PLANE_MODE_PLANAR_FLAG: u8 = 0x80;

/// Exact Q13 orthonormal 8-point DCT-II basis `round(8192 * alpha(k) * cos((2n+1)*k*pi/16))`.
const DCT8_BASIS: [[i32; 8]; 8] = [
    [2896, 2896, 2896, 2896, 2896, 2896, 2896, 2896],
    [4017, 3406, 2276, 799, -799, -2276, -3406, -4017],
    [3784, 1567, -1567, -3784, -3784, -1567, 1567, 3784],
    [3406, -799, -4017, -2276, 2276, 4017, 799, -3406],
    [2896, -2896, -2896, 2896, 2896, -2896, -2896, 2896],
    [2276, -4017, 799, 3406, -3406, -799, 4017, -2276],
    [1567, -3784, 3784, -1567, -1567, 3784, -3784, 1567],
    [799, -2276, 3406, -4017, 4017, -3406, 2276, -799],
];

/// Exact Q13 orthonormal 8-point ADST (DST-VII) basis
/// `round(8192 * sqrt(4/17) * sin((n+1)*(2k+1)*pi/17))` (max orthogonality error `5.2e-5`).
const ADST8_BASIS: [[i32; 8]; 8] = [
    [730, 1435, 2092, 2677, 3171, 3557, 3822, 3957],
    [2092, 3557, 3957, 3171, 1435, -730, -2677, -3822],
    [3171, 3822, 1435, -2092, -3957, -2677, 730, 3557],
    [3822, 2092, -2677, -3557, 730, 3957, 1435, -3171],
    [3957, -730, -3822, 1435, 3557, -2092, -3171, 2677],
    [3557, -3171, -730, 3822, -2677, -1435, 3957, -2092],
    [2677, -3957, 3171, -730, -2092, 3822, -3557, 1435],
    [1435, -2677, 3557, -3957, 3822, -3171, 2092, -730],
];

/// Exact Q13 orthonormal 16-point DCT-II basis `round(8192 * alpha(k) * cos((2n+1)*k*pi/32))`
/// where `alpha(0) = 1/4` (`2048`) and `alpha(k>0) = sqrt(2/16)` (`~2896.3`).
const DCT16_BASIS: [[i32; 16]; 16] = [
    [
        2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048,
        2048,
    ],
    [
        2882, 2772, 2555, 2240, 1838, 1365, 840, 284, -284, -840, -1365, -1838, -2240, -2555,
        -2772, -2882,
    ],
    [
        2841, 2408, 1609, 565, -565, -1609, -2408, -2841, -2841, -2408, -1609, -565, 565, 1609,
        2408, 2841,
    ],
    [
        2772, 1838, 284, -1365, -2555, -2882, -2240, -840, 840, 2240, 2882, 2555, 1365, -284,
        -1838, -2772,
    ],
    [
        2676, 1108, -1108, -2676, -2676, -1108, 1108, 2676, 2676, 1108, -1108, -2676, -2676, -1108,
        1108, 2676,
    ],
    [
        2555, 284, -2240, -2772, -840, 1838, 2882, 1365, -1365, -2882, -1838, 840, 2772, 2240,
        -284, -2555,
    ],
    [
        2408, -565, -2841, -1609, 1609, 2841, 565, -2408, -2408, 565, 2841, 1609, -1609, -2841,
        -565, 2408,
    ],
    [
        2240, -1365, -2772, 284, 2882, 840, -2555, -1838, 1838, 2555, -840, -2882, -284, 2772,
        1365, -2240,
    ],
    [
        2048, -2048, -2048, 2048, 2048, -2048, -2048, 2048, 2048, -2048, -2048, 2048, 2048, -2048,
        -2048, 2048,
    ],
    [
        1838, -2555, -840, 2882, -284, -2772, 1365, 2240, -2240, -1365, 2772, 284, -2882, 840,
        2555, -1838,
    ],
    [
        1609, -2841, 565, 2408, -2408, -565, 2841, -1609, -1609, 2841, -565, -2408, 2408, 565,
        -2841, 1609,
    ],
    [
        1365, -2882, 1838, 840, -2772, 2240, 284, -2555, 2555, -284, -2240, 2772, -840, -1838,
        2882, -1365,
    ],
    [
        1108, -2676, 2676, -1108, -1108, 2676, -2676, 1108, 1108, -2676, 2676, -1108, -1108, 2676,
        -2676, 1108,
    ],
    [
        840, -2240, 2882, -2555, 1365, 284, -1838, 2772, -2772, 1838, -284, -1365, 2555, -2882,
        2240, -840,
    ],
    [
        565, -1609, 2408, -2841, 2841, -2408, 1609, -565, -565, 1609, -2408, 2841, -2841, 2408,
        -1609, 565,
    ],
    [
        284, -840, 1365, -1838, 2240, -2555, 2772, -2882, 2882, -2772, 2555, -2240, 1838, -1365,
        840, -284,
    ],
];

/// Generate the 256-entry zig-zag scan order for a 16x16 DCT block at compile time.
const ZIGZAG_16: [usize; 256] = {
    let mut table = [0usize; 256];
    let mut idx = 0usize;
    let mut s = 0usize;
    while s <= 30 {
        if (s & 1) == 0 {
            let mut r = if s < 15 { s } else { 15 };
            let r_min = s.saturating_sub(15);
            loop {
                let c = s - r;
                table[idx] = r * 16 + c;
                idx += 1;
                if r == r_min {
                    break;
                }
                r -= 1;
            }
        } else {
            let mut c = if s < 15 { s } else { 15 };
            let c_min = s.saturating_sub(15);
            loop {
                let r = s - c;
                table[idx] = r * 16 + c;
                idx += 1;
                if c == c_min {
                    break;
                }
                c -= 1;
            }
        }
        s += 1;
    }
    table
};

/// Forward 2D 16x16 orthonormal integer DCT (deterministic 32-bit fixed-point).
fn dct_16x16(input: &[i32; 256]) -> [i32; 256] {
    let mut tmp = [0i32; 256];
    for r in 0..16 {
        let ro = r * 16;
        for k in 0..16 {
            let basis = &DCT16_BASIS[k];
            let mut sum = 0i32;
            for n in 0..16 {
                sum += input[ro + n] * basis[n];
            }
            tmp[ro + k] = (sum + 1024) >> 11;
        }
    }
    let mut out = [0i32; 256];
    for c in 0..16 {
        for k in 0..16 {
            let basis = &DCT16_BASIS[k];
            let mut sum = 0i32;
            for n in 0..16 {
                sum += tmp[n * 16 + c] * basis[n];
            }
            out[k * 16 + c] = (sum + 16_384) >> 15;
        }
    }
    out
}

/// Inverse 2D 16x16 orthonormal integer DCT (overflow-safe `i64` accumulation).
fn idct_16x16(coeffs: &[i32; 256]) -> [i32; 256] {
    let mut tmp = [0i32; 256];
    for c in 0..16 {
        for n in 0..16 {
            let mut sum = 0i64;
            for k in 0..16 {
                sum += (coeffs[k * 16 + c] as i64) * (DCT16_BASIS[k][n] as i64);
            }
            tmp[n * 16 + c] = ((sum + 1024) >> 11).clamp(-131_072, 131_072) as i32;
        }
    }
    let mut out = [0i32; 256];
    for r in 0..16 {
        let ro = r * 16;
        for n in 0..16 {
            let mut sum = 0i64;
            for k in 0..16 {
                sum += (tmp[ro + k] as i64) * (DCT16_BASIS[k][n] as i64);
            }
            out[ro + n] = ((sum + 16_384) >> 15).clamp(-1024, 1024) as i32;
        }
    }
    out
}

/// In-loop 4-tap deblocking across the 16x16 transform boundaries (`x = 16, 32, 48` and `y = 16, 32, 48`).
fn deblock_16x16_plane(plane: &mut [i32], q0: i32) {
    let beta = (q0 + 4).clamp(6, 36);
    let tc = ((q0 + 3) >> 2).clamp(1, 10);
    // Vertical boundaries
    for y in 0..64usize {
        let ro = y * 64;
        for bx in 1..4usize {
            let x = bx * 16;
            let p1 = plane[ro + x - 2];
            let p0 = plane[ro + x - 1];
            let q0v = plane[ro + x];
            let q1 = plane[ro + x + 1];
            if (p0 - q0v).abs() < beta
                && (p1 - p0).abs() < (beta >> 1)
                && (q1 - q0v).abs() < (beta >> 1)
            {
                let d = (((q0v - p0) * 3 + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                let d1 = (d >> 1).clamp(-(tc >> 1), tc >> 1);
                plane[ro + x - 2] = (p1 + d1).clamp(0, 255);
                plane[ro + x - 1] = (p0 + d).clamp(0, 255);
                plane[ro + x] = (q0v - d).clamp(0, 255);
                plane[ro + x + 1] = (q1 - d1).clamp(0, 255);
            }
        }
    }
    // Horizontal boundaries
    for x in 0..64usize {
        for by in 1..4usize {
            let y = by * 16;
            let p1 = plane[(y - 2) * 64 + x];
            let p0 = plane[(y - 1) * 64 + x];
            let q0v = plane[y * 64 + x];
            let q1 = plane[(y + 1) * 64 + x];
            if (p0 - q0v).abs() < beta
                && (p1 - p0).abs() < (beta >> 1)
                && (q1 - q0v).abs() < (beta >> 1)
            {
                let d = (((q0v - p0) * 3 + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                let d1 = (d >> 1).clamp(-(tc >> 1), tc >> 1);
                plane[(y - 2) * 64 + x] = (p1 + d1).clamp(0, 255);
                plane[(y - 1) * 64 + x] = (p0 + d).clamp(0, 255);
                plane[y * 64 + x] = (q0v - d).clamp(0, 255);
                plane[(y + 1) * 64 + x] = (q1 - d1).clamp(0, 255);
            }
        }
    }
}

/// Encode a 64x64 non-SCC luma plane using `TX_16x16` (4x4 grid of 16x16 integer DCT blocks
/// with a 16-bit CBP bitmask) and reconstruct into `recon_plane` bit-identically.
fn encode_and_reconstruct_plane_tx16(
    cur_plane: &[i32],
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    quant8: &[i32; 64],
    planar_corners: Option<[u8; 4]>,
    out: &mut Vec<u8>,
) {
    let mut q_blocks = [[0i32; 256]; 16];
    let mut cbp = 0u16;
    let is_true_inter = ref_plane.is_some() && planar_corners.is_none();
    let noise_gate = if is_true_inter && quant8[0] >= 18 {
        2
    } else if is_true_inter && quant8[0] >= 10 {
        1
    } else {
        0
    };
    for by in 0..4usize {
        for bx in 0..4usize {
            let b_idx = by * 4 + bx;
            let mut block = [0i32; 256];
            if let Some(ref_p) = ref_plane {
                for r in 0..16 {
                    let ro = (by * 16 + r) * 64 + bx * 16;
                    for c in 0..16 {
                        let mut d = cur_plane[ro + c] - ref_p[ro + c];
                        if noise_gate > 0 && d.abs() <= noise_gate {
                            d = 0;
                        }
                        block[r * 16 + c] = d;
                    }
                }
            } else {
                for r in 0..16 {
                    let ro = (by * 16 + r) * 64 + bx * 16;
                    for c in 0..16 {
                        block[r * 16 + c] = cur_plane[ro + c] - 128;
                    }
                }
            }
            let dct = dct_16x16(&block);
            let mut dequant = [0i32; 256];
            let mut any_nz = false;
            for r in 0..16 {
                for c in 0..16 {
                    let k = r * 16 + c;
                    let step = quant8[(r >> 1) * 8 + (c >> 1)];
                    let qv = if is_true_inter && quant8[0] >= 7 && k > 0 {
                        quantize_div_deadzone(dct[k], step)
                    } else {
                        quantize_div(dct[k], step)
                    };
                    q_blocks[b_idx][k] = qv;
                    if qv != 0 {
                        any_nz = true;
                        dequant[k] = qv.saturating_mul(step).clamp(-32_768, 32_768);
                    }
                }
            }
            if any_nz {
                cbp |= 1u16 << b_idx;
                let idct = idct_16x16(&dequant);
                if let Some(ref_p) = ref_plane {
                    for r in 0..16 {
                        let ro = (by * 16 + r) * 64 + bx * 16;
                        for c in 0..16 {
                            recon_plane[ro + c] = (ref_p[ro + c] + idct[r * 16 + c]).clamp(0, 255);
                        }
                    }
                } else {
                    for r in 0..16 {
                        let ro = (by * 16 + r) * 64 + bx * 16;
                        for c in 0..16 {
                            recon_plane[ro + c] = (idct[r * 16 + c] + 128).clamp(0, 255);
                        }
                    }
                }
            } else if let Some(ref_p) = ref_plane {
                for r in 0..16 {
                    let ro = (by * 16 + r) * 64 + bx * 16;
                    recon_plane[ro..ro + 16].copy_from_slice(&ref_p[ro..ro + 16]);
                }
            } else {
                for r in 0..16 {
                    let ro = (by * 16 + r) * 64 + bx * 16;
                    recon_plane[ro..ro + 16].fill(128);
                }
            }
        }
    }

    if cbp == 0 && planar_corners.is_none() {
        out.push(PLANE_MODE_ZERO);
        deblock_and_sao_plane(recon_plane, 64, 8, 8, quant8[0]);
        return;
    }

    let flag = if planar_corners.is_some() {
        PLANE_MODE_PLANAR_FLAG
    } else {
        0
    };
    out.push(PLANE_MODE_TX16 | flag);
    if let Some(corners) = planar_corners {
        out.extend_from_slice(&corners);
    }
    out.extend_from_slice(&cbp.to_le_bytes());

    let mut prev_dc = 0i32;
    for (b_idx, qb) in q_blocks.iter().enumerate() {
        if (cbp & (1u16 << b_idx)) == 0 {
            continue;
        }
        let dc = qb[0];
        write_coeff(out, dc - prev_dc);
        prev_dc = dc;

        let mut last_nz = 0usize;
        for zi in (1..256).rev() {
            if qb[ZIGZAG_16[zi]] != 0 {
                last_nz = zi;
                break;
            }
        }
        if last_nz == 0 {
            out.push(0);
            continue;
        }
        let mut zeros = 0usize;
        for zi in 1..=last_nz {
            let v = qb[ZIGZAG_16[zi]];
            if v == 0 {
                zeros += 1;
            } else {
                while zeros >= 254 {
                    out.push(255); // skip 254 zeros
                    zeros -= 254;
                }
                out.push((zeros + 1) as u8);
                write_coeff(out, v);
                zeros = 0;
            }
        }
        if last_nz < 255 {
            out.push(0);
        }
    }
    deblock_16x16_plane(recon_plane, quant8[0]);
}

/// Decode a `PLANE_MODE_TX16` 64x64 luma plane (4x4 grid of 16x16 DCT blocks).
fn decode_plane_tx16(
    data: &[u8],
    pos: &mut usize,
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    quant8: &[i32; 64],
) -> Result<()> {
    if *pos + 2 > data.len() {
        bail!("unexpected EOF reading TX16 CBP bitmask");
    }
    let cbp = u16::from_le_bytes([data[*pos], data[*pos + 1]]);
    *pos += 2;

    let mut prev_dc = 0i32;
    for by in 0..4usize {
        for bx in 0..4usize {
            let b_idx = by * 4 + bx;
            if (cbp & (1u16 << b_idx)) == 0 {
                if let Some(ref_p) = ref_plane {
                    for r in 0..16 {
                        let ro = (by * 16 + r) * 64 + bx * 16;
                        recon_plane[ro..ro + 16].copy_from_slice(&ref_p[ro..ro + 16]);
                    }
                } else {
                    for r in 0..16 {
                        let ro = (by * 16 + r) * 64 + bx * 16;
                        recon_plane[ro..ro + 16].fill(128);
                    }
                }
                continue;
            }
            let dc_delta = read_coeff(data, pos)?;
            let dc = prev_dc.saturating_add(dc_delta);
            prev_dc = dc;
            let mut dequant = [0i32; 256];
            dequant[0] = dc.saturating_mul(quant8[0]).clamp(-32_768, 32_768);
            if *pos >= data.len() {
                bail!("unexpected EOF reading TX16 RLE token");
            }
            let mut tok = data[*pos];
            *pos += 1;
            if tok != 0 {
                let mut zi = 1usize;
                loop {
                    if tok == 255 {
                        zi += 254;
                        if zi >= 256 {
                            bail!("TX16 RLE skip overflow");
                        }
                    } else {
                        let run = (tok - 1) as usize;
                        zi += run;
                        if zi >= 256 {
                            bail!("TX16 RLE run overflow");
                        }
                        let zz = ZIGZAG_16[zi];
                        let step = quant8[((zz >> 4) >> 1) * 8 + ((zz & 15) >> 1)];
                        let c = read_coeff(data, pos)?;
                        dequant[zz] = c.saturating_mul(step).clamp(-32_768, 32_768);
                        zi += 1;
                        if zi >= 256 {
                            break;
                        }
                    }
                    if *pos >= data.len() {
                        bail!("unexpected EOF reading TX16 RLE token");
                    }
                    tok = data[*pos];
                    *pos += 1;
                    if tok == 0 {
                        break;
                    }
                }
            }
            let idct = idct_16x16(&dequant);
            if let Some(ref_p) = ref_plane {
                for r in 0..16 {
                    let ro = (by * 16 + r) * 64 + bx * 16;
                    for c in 0..16 {
                        recon_plane[ro + c] = (ref_p[ro + c] + idct[r * 16 + c]).clamp(0, 255);
                    }
                }
            } else {
                for r in 0..16 {
                    let ro = (by * 16 + r) * 64 + bx * 16;
                    for c in 0..16 {
                        recon_plane[ro + c] = (idct[r * 16 + c] + 128).clamp(0, 255);
                    }
                }
            }
        }
    }
    deblock_16x16_plane(recon_plane, quant8[0]);
    Ok(())
}

/// Compile-time diagonal zig-zag scan order for an `8x16` (rows=8, cols=16) `TX_16x8` block.
const ZIGZAG_16X8: [usize; 128] = {
    let mut table = [0usize; 128];
    let mut idx = 0usize;
    let mut s = 0usize;
    while s <= 22 {
        if (s & 1) == 0 {
            let mut r = if s < 7 { s } else { 7 };
            let r_min = s.saturating_sub(15);
            loop {
                let c = s - r;
                table[idx] = r * 16 + c;
                idx += 1;
                if r == r_min {
                    break;
                }
                r -= 1;
            }
        } else {
            let mut c = if s < 15 { s } else { 15 };
            let c_min = s.saturating_sub(7);
            loop {
                let r = s - c;
                table[idx] = r * 16 + c;
                idx += 1;
                if c == c_min {
                    break;
                }
                c -= 1;
            }
        }
        s += 1;
    }
    table
};

/// Compile-time diagonal zig-zag scan order for a `16x8` (rows=16, cols=8) `TX_8x16` block.
const ZIGZAG_8X16: [usize; 128] = {
    let mut table = [0usize; 128];
    let mut idx = 0usize;
    let mut s = 0usize;
    while s <= 22 {
        if (s & 1) == 0 {
            let mut r = if s < 15 { s } else { 15 };
            let r_min = s.saturating_sub(7);
            loop {
                let c = s - r;
                table[idx] = r * 8 + c;
                idx += 1;
                if r == r_min {
                    break;
                }
                r -= 1;
            }
        } else {
            let mut c = if s < 7 { s } else { 7 };
            let c_min = s.saturating_sub(15);
            loop {
                let r = s - c;
                table[idx] = r * 8 + c;
                idx += 1;
                if c == c_min {
                    break;
                }
                c -= 1;
            }
        }
        s += 1;
    }
    table
};

/// Forward 2D 8x8 orthonormal integer ADST (DST-VII).
fn adst_8x8(input: &[i32; 64]) -> [i32; 64] {
    let mut tmp = [0i32; 64];
    for r in 0..8 {
        let ro = r * 8;
        for k in 0..8 {
            let basis = &ADST8_BASIS[k];
            let mut sum = 0i32;
            for n in 0..8 {
                sum += input[ro + n] * basis[n];
            }
            tmp[ro + k] = (sum + 1024) >> 11;
        }
    }
    let mut out = [0i32; 64];
    for c in 0..8 {
        for k in 0..8 {
            let basis = &ADST8_BASIS[k];
            let mut sum = 0i32;
            for n in 0..8 {
                sum += tmp[n * 8 + c] * basis[n];
            }
            out[k * 8 + c] = (sum + 16_384) >> 15;
        }
    }
    out
}

/// Inverse 2D 8x8 orthonormal integer ADST (overflow-safe `i64` accumulation).
fn iadst_8x8(coeffs: &[i32; 64]) -> [i32; 64] {
    let mut tmp = [0i32; 64];
    for c in 0..8 {
        for n in 0..8 {
            let mut sum = 0i64;
            for k in 0..8 {
                sum += (coeffs[k * 8 + c] as i64) * (ADST8_BASIS[k][n] as i64);
            }
            tmp[n * 8 + c] = ((sum + 1024) >> 11).clamp(-131_072, 131_072) as i32;
        }
    }
    let mut out = [0i32; 64];
    for r in 0..8 {
        let ro = r * 8;
        for n in 0..8 {
            let mut sum = 0i64;
            for k in 0..8 {
                sum += (tmp[ro + k] as i64) * (ADST8_BASIS[k][n] as i64);
            }
            out[ro + n] = ((sum + 16_384) >> 15).clamp(-1024, 1024) as i32;
        }
    }
    out
}

/// Forward 2D rectangular `16x8` (width=16, height=8) orthonormal integer DCT.
fn dct_16x8(input: &[i32; 128]) -> [i32; 128] {
    let mut tmp = [0i32; 128];
    for r in 0..8 {
        let ro = r * 16;
        for k in 0..16 {
            let basis = &DCT16_BASIS[k];
            let mut sum = 0i32;
            for n in 0..16 {
                sum += input[ro + n] * basis[n];
            }
            tmp[ro + k] = (sum + 1024) >> 11;
        }
    }
    let mut out = [0i32; 128];
    for c in 0..16 {
        for k in 0..8 {
            let basis = &DCT8_BASIS[k];
            let mut sum = 0i32;
            for n in 0..8 {
                sum += tmp[n * 16 + c] * basis[n];
            }
            out[k * 16 + c] = (sum + 16_384) >> 15;
        }
    }
    out
}

/// Inverse 2D rectangular `16x8` (width=16, height=8) orthonormal integer DCT.
fn idct_16x8(coeffs: &[i32; 128]) -> [i32; 128] {
    let mut tmp = [0i32; 128];
    for c in 0..16 {
        for n in 0..8 {
            let mut sum = 0i64;
            for k in 0..8 {
                sum += (coeffs[k * 16 + c] as i64) * (DCT8_BASIS[k][n] as i64);
            }
            tmp[n * 16 + c] = ((sum + 1024) >> 11).clamp(-131_072, 131_072) as i32;
        }
    }
    let mut out = [0i32; 128];
    for r in 0..8 {
        let ro = r * 16;
        for n in 0..16 {
            let mut sum = 0i64;
            for k in 0..16 {
                sum += (tmp[ro + k] as i64) * (DCT16_BASIS[k][n] as i64);
            }
            out[ro + n] = ((sum + 16_384) >> 15).clamp(-1024, 1024) as i32;
        }
    }
    out
}

/// Forward 2D rectangular `8x16` (width=8, height=16) orthonormal integer DCT.
fn dct_8x16(input: &[i32; 128]) -> [i32; 128] {
    let mut tmp = [0i32; 128];
    for r in 0..16 {
        let ro = r * 8;
        for k in 0..8 {
            let basis = &DCT8_BASIS[k];
            let mut sum = 0i32;
            for n in 0..8 {
                sum += input[ro + n] * basis[n];
            }
            tmp[ro + k] = (sum + 1024) >> 11;
        }
    }
    let mut out = [0i32; 128];
    for c in 0..8 {
        for k in 0..16 {
            let basis = &DCT16_BASIS[k];
            let mut sum = 0i32;
            for n in 0..16 {
                sum += tmp[n * 8 + c] * basis[n];
            }
            out[k * 8 + c] = (sum + 16_384) >> 15;
        }
    }
    out
}

/// Inverse 2D rectangular `8x16` (width=8, height=16) orthonormal integer DCT.
fn idct_8x16(coeffs: &[i32; 128]) -> [i32; 128] {
    let mut tmp = [0i32; 128];
    for c in 0..8 {
        for n in 0..16 {
            let mut sum = 0i64;
            for k in 0..16 {
                sum += (coeffs[k * 8 + c] as i64) * (DCT16_BASIS[k][n] as i64);
            }
            tmp[n * 8 + c] = ((sum + 1024) >> 11).clamp(-131_072, 131_072) as i32;
        }
    }
    let mut out = [0i32; 128];
    for r in 0..16 {
        let ro = r * 8;
        for n in 0..8 {
            let mut sum = 0i64;
            for k in 0..8 {
                sum += (tmp[ro + k] as i64) * (DCT8_BASIS[k][n] as i64);
            }
            out[ro + n] = ((sum + 16_384) >> 15).clamp(-1024, 1024) as i32;
        }
    }
    out
}

/// In-loop 4-tap deblocking across rectangular `bw x bh` transform boundaries on a 64x64 plane.
fn deblock_rect_plane(plane: &mut [i32], bw: usize, bh: usize, q0: i32) {
    let beta = (q0 + 4).clamp(6, 36);
    let tc = ((q0 + 3) >> 2).clamp(1, 10);
    let nx = 64 / bw;
    let ny = 64 / bh;
    for y in 0..64usize {
        let ro = y * 64;
        for bx in 1..nx {
            let x = bx * bw;
            let p1 = plane[ro + x - 2];
            let p0 = plane[ro + x - 1];
            let q0v = plane[ro + x];
            let q1 = plane[ro + x + 1];
            if (p0 - q0v).abs() < beta
                && (p1 - p0).abs() < (beta >> 1)
                && (q1 - q0v).abs() < (beta >> 1)
            {
                let d = (((q0v - p0) * 3 + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                plane[ro + x - 1] = (p0 + d).clamp(0, 255);
                plane[ro + x] = (q0v - d).clamp(0, 255);
            }
        }
    }
    for x in 0..64usize {
        for by in 1..ny {
            let y = by * bh;
            let p1 = plane[(y - 2) * 64 + x];
            let p0 = plane[(y - 1) * 64 + x];
            let q0v = plane[y * 64 + x];
            let q1 = plane[(y + 1) * 64 + x];
            if (p0 - q0v).abs() < beta
                && (p1 - p0).abs() < (beta >> 1)
                && (q1 - q0v).abs() < (beta >> 1)
            {
                let d = (((q0v - p0) * 3 + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                plane[(y - 1) * 64 + x] = (p0 + d).clamp(0, 255);
                plane[y * 64 + x] = (q0v - d).clamp(0, 255);
            }
        }
    }
}

/// Encode and reconstruct a 64x64 luma plane using 8x8 2D `ADST` (`PLANE_MODE_ADST`).
fn encode_and_reconstruct_plane_adst(
    cur_plane: &[i32],
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    quant8: &[i32; 64],
    planar_corners: Option<[u8; 4]>,
    out: &mut Vec<u8>,
) {
    let is_true_inter = ref_plane.is_some() && planar_corners.is_none();
    let noise_gate = if is_true_inter && quant8[0] >= 18 {
        2
    } else if is_true_inter && quant8[0] >= 10 {
        1
    } else {
        0
    };
    let mut cbp = 0u64;
    let mut q_blocks = [[0i32; 64]; 64];
    for by in 0..8usize {
        for bx in 0..8usize {
            let b_idx = by * 8 + bx;
            let mut blk = [0i32; 64];
            if let Some(ref_p) = ref_plane {
                for r in 0..8 {
                    let ro = (by * 8 + r) * 64 + bx * 8;
                    for c in 0..8 {
                        let mut d = cur_plane[ro + c] - ref_p[ro + c];
                        if noise_gate > 0 && d.abs() <= noise_gate {
                            d = 0;
                        }
                        blk[r * 8 + c] = d;
                    }
                }
            } else {
                for r in 0..8 {
                    let ro = (by * 8 + r) * 64 + bx * 8;
                    for c in 0..8 {
                        blk[r * 8 + c] = cur_plane[ro + c] - 128;
                    }
                }
            }
            let tr = adst_8x8(&blk);
            let mut any_nz = false;
            let mut dequant = [0i32; 64];
            for k in 0..64 {
                let step = quant8[k];
                let qv = if is_true_inter && quant8[0] >= 7 && k > 0 {
                    quantize_div_deadzone(tr[k], step)
                } else {
                    quantize_div(tr[k], step)
                };
                q_blocks[b_idx][k] = qv;
                if qv != 0 {
                    any_nz = true;
                    dequant[k] = qv.saturating_mul(step).clamp(-32_768, 32_768);
                }
            }
            if any_nz {
                cbp |= 1u64 << b_idx;
                let inv = iadst_8x8(&dequant);
                if let Some(ref_p) = ref_plane {
                    for r in 0..8 {
                        let ro = (by * 8 + r) * 64 + bx * 8;
                        for c in 0..8 {
                            recon_plane[ro + c] = (ref_p[ro + c] + inv[r * 8 + c]).clamp(0, 255);
                        }
                    }
                } else {
                    for r in 0..8 {
                        let ro = (by * 8 + r) * 64 + bx * 8;
                        for c in 0..8 {
                            recon_plane[ro + c] = (inv[r * 8 + c] + 128).clamp(0, 255);
                        }
                    }
                }
            } else if let Some(ref_p) = ref_plane {
                for r in 0..8 {
                    let ro = (by * 8 + r) * 64 + bx * 8;
                    recon_plane[ro..ro + 8].copy_from_slice(&ref_p[ro..ro + 8]);
                }
            } else {
                for r in 0..8 {
                    let ro = (by * 8 + r) * 64 + bx * 8;
                    recon_plane[ro..ro + 8].fill(128);
                }
            }
        }
    }

    if cbp == 0 && planar_corners.is_none() {
        out.push(PLANE_MODE_ZERO);
        deblock_and_sao_plane(recon_plane, 64, 8, 8, quant8[0]);
        return;
    }

    let flag = if planar_corners.is_some() {
        PLANE_MODE_PLANAR_FLAG
    } else {
        0
    };
    out.push(PLANE_MODE_ADST | flag);
    if let Some(corners) = planar_corners {
        out.extend_from_slice(&corners);
    }
    out.extend_from_slice(&cbp.to_le_bytes());

    // DST-VII (ADST) has no DC basis, so code qb[0] directly (zero-centered) instead of prev_dc delta.
    for (b_idx, qb) in q_blocks.iter().enumerate() {
        if (cbp & (1u64 << b_idx)) == 0 {
            continue;
        }
        let mut zero_dc = 0i32;
        encode_rle_block(qb, &mut zero_dc, out);
    }
    deblock_and_sao_plane(recon_plane, 64, 8, 8, quant8[0]);
}

/// Decode a `PLANE_MODE_ADST` 64x64 luma plane (8x8 grid of 8x8 2D ADST blocks).
fn decode_plane_adst(
    data: &[u8],
    pos: &mut usize,
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    quant8: &[i32; 64],
) -> Result<()> {
    if *pos + 8 > data.len() {
        bail!("unexpected EOF reading ADST CBP bitmask");
    }
    let cbp = u64::from_le_bytes([
        data[*pos],
        data[*pos + 1],
        data[*pos + 2],
        data[*pos + 3],
        data[*pos + 4],
        data[*pos + 5],
        data[*pos + 6],
        data[*pos + 7],
    ]);
    *pos += 8;

    for by in 0..8usize {
        for bx in 0..8usize {
            let b_idx = by * 8 + bx;
            if (cbp & (1u64 << b_idx)) == 0 {
                if let Some(ref_p) = ref_plane {
                    for r in 0..8 {
                        let ro = (by * 8 + r) * 64 + bx * 8;
                        recon_plane[ro..ro + 8].copy_from_slice(&ref_p[ro..ro + 8]);
                    }
                } else {
                    for r in 0..8 {
                        let ro = (by * 8 + r) * 64 + bx * 8;
                        recon_plane[ro..ro + 8].fill(128);
                    }
                }
                continue;
            }
            let c0 = read_coeff(data, pos)?;
            let mut dequant = [0i32; 64];
            dequant[0] = c0.saturating_mul(quant8[0]).clamp(-32_768, 32_768);
            if *pos >= data.len() {
                bail!("unexpected EOF reading ADST AC token");
            }
            let mut tok = data[*pos];
            *pos += 1;
            if tok != 0 {
                let mut zi = 1usize;
                loop {
                    let run = (tok - 1) as usize;
                    zi += run;
                    if zi >= 64 {
                        bail!("ADST RLE run overflow");
                    }
                    let zz = ZIGZAG[zi];
                    let v = read_coeff(data, pos)?;
                    dequant[zz] = v.saturating_mul(quant8[zz]).clamp(-32_768, 32_768);
                    zi += 1;
                    if zi >= 64 {
                        break;
                    }
                    if *pos >= data.len() {
                        bail!("unexpected EOF reading ADST AC token");
                    }
                    tok = data[*pos];
                    *pos += 1;
                    if tok == 0 {
                        break;
                    }
                }
            }
            let inv = iadst_8x8(&dequant);
            if let Some(ref_p) = ref_plane {
                for r in 0..8 {
                    let ro = (by * 8 + r) * 64 + bx * 8;
                    for c in 0..8 {
                        recon_plane[ro + c] = (ref_p[ro + c] + inv[r * 8 + c]).clamp(0, 255);
                    }
                }
            } else {
                for r in 0..8 {
                    let ro = (by * 8 + r) * 64 + bx * 8;
                    for c in 0..8 {
                        recon_plane[ro + c] = (inv[r * 8 + c] + 128).clamp(0, 255);
                    }
                }
            }
        }
    }
    deblock_and_sao_plane(recon_plane, 64, 8, 8, quant8[0]);
    Ok(())
}

/// Encode and reconstruct a 64x64 luma plane using rectangular `16x8` or `8x16` DCT
/// (`PLANE_MODE_TX16X8` when `is_16x8 == true`, `PLANE_MODE_TX8X16` when `false`).
fn encode_and_reconstruct_plane_rect(
    cur_plane: &[i32],
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    quant8: &[i32; 64],
    planar_corners: Option<[u8; 4]>,
    is_16x8: bool,
    out: &mut Vec<u8>,
) {
    let is_true_inter = ref_plane.is_some() && planar_corners.is_none();
    let noise_gate = if is_true_inter && quant8[0] >= 18 {
        2
    } else if is_true_inter && quant8[0] >= 10 {
        1
    } else {
        0
    };
    let (bw, bh, nx, ny) = if is_16x8 {
        (16, 8, 4, 8)
    } else {
        (8, 16, 8, 4)
    };
    let zz_table = if is_16x8 { &ZIGZAG_16X8 } else { &ZIGZAG_8X16 };
    let mut cbp = 0u32;
    let mut q_blocks = [[0i32; 128]; 32];

    for by in 0..ny {
        for bx in 0..nx {
            let b_idx = by * nx + bx;
            let mut blk = [0i32; 128];
            if let Some(ref_p) = ref_plane {
                for r in 0..bh {
                    let ro = (by * bh + r) * 64 + bx * bw;
                    for c in 0..bw {
                        let mut d = cur_plane[ro + c] - ref_p[ro + c];
                        if noise_gate > 0 && d.abs() <= noise_gate {
                            d = 0;
                        }
                        blk[r * bw + c] = d;
                    }
                }
            } else {
                for r in 0..bh {
                    let ro = (by * bh + r) * 64 + bx * bw;
                    for c in 0..bw {
                        blk[r * bw + c] = cur_plane[ro + c] - 128;
                    }
                }
            }
            let dct = if is_16x8 {
                dct_16x8(&blk)
            } else {
                dct_8x16(&blk)
            };
            let mut any_nz = false;
            let mut dequant = [0i32; 128];
            for r in 0..bh {
                for c in 0..bw {
                    let k = r * bw + c;
                    let step = if is_16x8 {
                        quant8[r * 8 + (c >> 1)]
                    } else {
                        quant8[(r >> 1) * 8 + c]
                    };
                    let qv = if is_true_inter && quant8[0] >= 7 && k > 0 {
                        quantize_div_deadzone(dct[k], step)
                    } else {
                        quantize_div(dct[k], step)
                    };
                    q_blocks[b_idx][k] = qv;
                    if qv != 0 {
                        any_nz = true;
                        dequant[k] = qv.saturating_mul(step).clamp(-32_768, 32_768);
                    }
                }
            }
            if any_nz {
                cbp |= 1u32 << b_idx;
                let idct = if is_16x8 {
                    idct_16x8(&dequant)
                } else {
                    idct_8x16(&dequant)
                };
                if let Some(ref_p) = ref_plane {
                    for r in 0..bh {
                        let ro = (by * bh + r) * 64 + bx * bw;
                        for c in 0..bw {
                            recon_plane[ro + c] = (ref_p[ro + c] + idct[r * bw + c]).clamp(0, 255);
                        }
                    }
                } else {
                    for r in 0..bh {
                        let ro = (by * bh + r) * 64 + bx * bw;
                        for c in 0..bw {
                            recon_plane[ro + c] = (idct[r * bw + c] + 128).clamp(0, 255);
                        }
                    }
                }
            } else if let Some(ref_p) = ref_plane {
                for r in 0..bh {
                    let ro = (by * bh + r) * 64 + bx * bw;
                    recon_plane[ro..ro + bw].copy_from_slice(&ref_p[ro..ro + bw]);
                }
            } else {
                for r in 0..bh {
                    let ro = (by * bh + r) * 64 + bx * bw;
                    recon_plane[ro..ro + bw].fill(128);
                }
            }
        }
    }

    if cbp == 0 && planar_corners.is_none() {
        out.push(PLANE_MODE_ZERO);
        deblock_and_sao_plane(recon_plane, 64, 8, 8, quant8[0]);
        return;
    }

    let flag = if planar_corners.is_some() {
        PLANE_MODE_PLANAR_FLAG
    } else {
        0
    };
    let mode = if is_16x8 {
        PLANE_MODE_TX16X8
    } else {
        PLANE_MODE_TX8X16
    };
    out.push(mode | flag);
    if let Some(corners) = planar_corners {
        out.extend_from_slice(&corners);
    }
    out.extend_from_slice(&cbp.to_le_bytes());

    let mut prev_dc = 0i32;
    for (b_idx, qb) in q_blocks.iter().enumerate() {
        if (cbp & (1u32 << b_idx)) == 0 {
            continue;
        }
        let dc = qb[0];
        write_coeff(out, dc - prev_dc);
        prev_dc = dc;
        let mut last_nz = 0usize;
        for zi in (1..128).rev() {
            if qb[zz_table[zi]] != 0 {
                last_nz = zi;
                break;
            }
        }
        if last_nz == 0 {
            out.push(0);
            continue;
        }
        let mut zeros = 0usize;
        for zi in 1..=last_nz {
            let v = qb[zz_table[zi]];
            if v == 0 {
                zeros += 1;
            } else {
                out.push((zeros + 1) as u8);
                write_coeff(out, v);
                zeros = 0;
            }
        }
        if last_nz < 127 {
            out.push(0);
        }
    }
    deblock_rect_plane(recon_plane, bw, bh, quant8[0]);
}

/// Decode a `PLANE_MODE_TX16X8` or `PLANE_MODE_TX8X16` 64x64 luma plane.
fn decode_plane_rect(
    data: &[u8],
    pos: &mut usize,
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    quant8: &[i32; 64],
    is_16x8: bool,
) -> Result<()> {
    if *pos + 4 > data.len() {
        bail!("unexpected EOF reading rectangular TX CBP bitmask");
    }
    let cbp = u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos += 4;
    let (bw, bh, nx, ny) = if is_16x8 {
        (16, 8, 4, 8)
    } else {
        (8, 16, 8, 4)
    };
    let zz_table = if is_16x8 { &ZIGZAG_16X8 } else { &ZIGZAG_8X16 };

    let mut prev_dc = 0i32;
    for by in 0..ny {
        for bx in 0..nx {
            let b_idx = by * nx + bx;
            if (cbp & (1u32 << b_idx)) == 0 {
                if let Some(ref_p) = ref_plane {
                    for r in 0..bh {
                        let ro = (by * bh + r) * 64 + bx * bw;
                        recon_plane[ro..ro + bw].copy_from_slice(&ref_p[ro..ro + bw]);
                    }
                } else {
                    for r in 0..bh {
                        let ro = (by * bh + r) * 64 + bx * bw;
                        recon_plane[ro..ro + bw].fill(128);
                    }
                }
                continue;
            }
            let dc_delta = read_coeff(data, pos)?;
            let dc = prev_dc.saturating_add(dc_delta);
            prev_dc = dc;
            let mut dequant = [0i32; 128];
            dequant[0] = dc.saturating_mul(quant8[0]).clamp(-32_768, 32_768);
            if *pos >= data.len() {
                bail!("unexpected EOF reading rectangular TX RLE token");
            }
            let mut tok = data[*pos];
            *pos += 1;
            if tok != 0 {
                let mut zi = 1usize;
                loop {
                    let run = (tok - 1) as usize;
                    zi += run;
                    if zi >= 128 {
                        bail!("rectangular TX RLE run overflow");
                    }
                    let zz = zz_table[zi];
                    let step = if is_16x8 {
                        quant8[(zz >> 4) * 8 + ((zz & 15) >> 1)]
                    } else {
                        quant8[((zz >> 3) >> 1) * 8 + (zz & 7)]
                    };
                    let v = read_coeff(data, pos)?;
                    dequant[zz] = v.saturating_mul(step).clamp(-32_768, 32_768);
                    zi += 1;
                    if zi >= 128 {
                        break;
                    }
                    if *pos >= data.len() {
                        bail!("unexpected EOF reading rectangular TX RLE token");
                    }
                    tok = data[*pos];
                    *pos += 1;
                    if tok == 0 {
                        break;
                    }
                }
            }
            let idct = if is_16x8 {
                idct_16x8(&dequant)
            } else {
                idct_8x16(&dequant)
            };
            if let Some(ref_p) = ref_plane {
                for r in 0..bh {
                    let ro = (by * bh + r) * 64 + bx * bw;
                    for c in 0..bw {
                        recon_plane[ro + c] = (ref_p[ro + c] + idct[r * bw + c]).clamp(0, 255);
                    }
                }
            } else {
                for r in 0..bh {
                    let ro = (by * bh + r) * 64 + bx * bw;
                    for c in 0..bw {
                        recon_plane[ro + c] = (idct[r * bw + c] + 128).clamp(0, 255);
                    }
                }
            }
        }
    }
    deblock_rect_plane(recon_plane, bw, bh, quant8[0]);
    Ok(())
}

/// Fast directional gradient classifier for 64x64 non-SCC luma planes:
/// selects `PLANE_MODE_TX16` (smooth isotropic), `PLANE_MODE_TX16X8` (horizontal stripes/bands),
/// `PLANE_MODE_TX8X16` (vertical stripes/columns), or `0` (standard 8x8 DCT).
#[inline]
fn classify_luma_tx_64(plane: &[i32; 64 * 64]) -> u8 {
    let mut h_sum = 0u32;
    let mut v_sum = 0u32;
    let mut count = 0u32;
    for y in (0..62usize).step_by(3) {
        let row0 = y * 64;
        let row1 = (y + 1) * 64;
        for x in (0..62usize).step_by(3) {
            let p = plane[row0 + x];
            h_sum += (plane[row0 + x + 1] - p).unsigned_abs();
            v_sum += (plane[row1 + x] - p).unsigned_abs();
            count += 1;
        }
    }
    let h_avg = h_sum / count.max(1);
    let v_avg = v_sum / count.max(1);
    if (h_avg + v_avg) <= 6 {
        PLANE_MODE_TX16
    } else if h_avg * 2 < v_avg && h_avg <= 6 {
        PLANE_MODE_TX16X8
    } else if v_avg * 2 < h_avg && v_avg <= 6 {
        PLANE_MODE_TX8X16
    } else {
        0
    }
}

/// Fills a 64x64 bilinear Planar / H / V prediction plane from 4 corner luma values
/// `(c00, c10, c01, c11)` using exact integer arithmetic (`63 * 63 = 3969`).
#[inline]
fn fill_planar_pred_64(pred: &mut [i32; 64 * 64], c00: u8, c10: u8, c01: u8, c11: u8) {
    let a = c00 as i32;
    let b = c10 as i32;
    let c = c01 as i32;
    let d = c11 as i32;
    for y in 0..64usize {
        let wy0 = (63 - y) as i32;
        let wy1 = y as i32;
        let row = y * 64;
        for x in 0..64usize {
            let wx0 = (63 - x) as i32;
            let wx1 = x as i32;
            let top = a * wx0 + b * wx1;
            let bot = c * wx0 + d * wx1;
            pred[row + x] = (top * wy0 + bot * wy1 + 1984) / 3969;
        }
    }
}

/// Evaluates whether 2D Planar / H / V corner prediction beats flat `128` by >= 25% SAD on a
/// 64x64 Intra luma plane. Returns `Some([c00, c10, c01, c11])` when beneficial.
#[inline]
fn try_select_planar_intra_pred(cur_plane: &[i32]) -> Option<[u8; 4]> {
    let c00 = cur_plane[0].clamp(0, 255) as u8;
    let c10 = cur_plane[63].clamp(0, 255) as u8;
    let c01 = cur_plane[63 * 64].clamp(0, 255) as u8;
    let c11 = cur_plane[63 * 64 + 63].clamp(0, 255) as u8;
    // Skip if corners are near-flat 128 (standard DC already handles it with 0 extra bytes).
    let a = c00 as i32;
    let b = c10 as i32;
    let c = c01 as i32;
    let d = c11 as i32;
    let mut flat_sad = 0i32;
    let mut planar_sad = 0i32;
    for sy in 0..8usize {
        let y = sy * 8 + 4;
        let wy0 = (63 - y) as i32;
        let wy1 = y as i32;
        let row = y * 64;
        for sx in 0..8usize {
            let x = sx * 8 + 4;
            let wx0 = (63 - x) as i32;
            let wx1 = x as i32;
            let v = cur_plane[row + x];
            let p = ((a * wx0 + b * wx1) * wy0 + (c * wx0 + d * wx1) * wy1 + 1984) / 3969;
            flat_sad += (v - 128).abs();
            planar_sad += (v - p).abs();
        }
    }
    if planar_sad * 4 < flat_sad * 3 && (flat_sad - planar_sad) >= 256 {
        Some([c00, c10, c01, c11])
    } else {
        None
    }
}

#[inline]
fn encode_plane_qblocks(
    q_blocks: &mut [[i32; 64]],
    blocks_x: usize,
    blocks_y: usize,
    out: &mut Vec<u8>,
) {
    let count = blocks_x * blocks_y;
    let mut cbp = 0u64;
    for (i, blk) in q_blocks.iter().enumerate().take(count) {
        if blk.iter().any(|&v| v != 0) {
            cbp |= 1u64 << i;
        }
    }
    if cbp == 0 {
        out.push(PLANE_MODE_ZERO);
        return;
    }
    let mask_bytes = count.div_ceil(8);
    let zero_blocks = count - cbp.count_ones() as usize;
    if zero_blocks * 2 > mask_bytes {
        out.push(PLANE_MODE_CBP);
        out.extend_from_slice(&cbp.to_le_bytes()[..mask_bytes]);
        let mut prev_dc = 0i32;
        for (i, blk) in q_blocks.iter().enumerate().take(count) {
            if (cbp & (1u64 << i)) != 0 {
                encode_rle_block(blk, &mut prev_dc, out);
            }
        }
        return;
    }

    out.push(PLANE_MODE_DENSE);
    let mut dcs = [0i32; 64];
    for i in 0..count {
        dcs[i] = q_blocks[i][0];
    }
    apply_fwd_superblock_wht_dcs(&mut dcs[..count], blocks_x, blocks_y);

    let mut prev_dc = 0i32;
    let sb_x = blocks_x / 2;
    let sb_y = blocks_y / 2;
    for i in 0..count {
        let by = i / blocks_x;
        let bx = i % blocks_x;
        let in_sb = by < sb_y * 2 && bx < sb_x * 2;
        if in_sb && (by & 1) == 0 && (bx & 1) == 0 {
            let dc = dcs[i];
            q_blocks[i][0] = dc;
            encode_rle_block(&q_blocks[i], &mut prev_dc, out);
        } else if in_sb {
            // Superblock WHT detail coefficient (w01, w10, w11) is already zero-centered!
            let mut zero_pred = 0i32;
            q_blocks[i][0] = dcs[i];
            encode_rle_block(&q_blocks[i], &mut zero_pred, out);
        } else {
            let dc = dcs[i];
            q_blocks[i][0] = dc;
            encode_rle_block(&q_blocks[i], &mut prev_dc, out);
        }
    }
}

/// Like [`encode_plane_qblocks`], but reads blocks straight from the GPU's packed layout (32 words
/// per block, two `i16` coefficients per word in natural order) and emits identical bytes.
/// Fuses `cbp`/`ac_bits` detection into one scan and runs forward zigzag RLE directly on the packed
/// words without unpacking into `[i32; 64]` or doing a reverse `last_nz` scan.
fn encode_plane_packed(words: &[i32], blocks_x: usize, blocks_y: usize, out: &mut Vec<u8>) {
    #[inline(always)]
    fn write_rle_packed(blk: &[i32], dc: i32, prev_dc: &mut i32, out: &mut Vec<u8>) {
        out.reserve(256);
        write_coeff(out, dc - *prev_dc);
        *prev_dc = dc;
        let mut zeros = 0u8;
        for &z_u8 in &ZIGZAG[1..64] {
            let z = z_u8 as usize;
            let w = blk[z >> 1] as u32;
            let v = ((w >> ((z & 1) << 4)) as u16) as i16 as i32;
            if v == 0 {
                zeros += 1;
            } else {
                out.push(zeros + 1);
                write_coeff(out, v);
                zeros = 0;
            }
        }
        if zeros > 0 {
            out.push(0); // EOB
        }
    }

    let count = blocks_x * blocks_y;
    let mut cbp = 0u64;
    let mut ac_mask = 0u64;
    for i in 0..count {
        let blk = &words[i * 32..i * 32 + 32];
        let w0 = blk[0] as u32;
        let mut ac = w0 >> 16;
        for &w in &blk[1..32] {
            ac |= w as u32;
        }
        if (w0 | ac) != 0 {
            let bit = 1u64 << i;
            cbp |= bit;
            if ac != 0 {
                ac_mask |= bit;
            }
        }
    }
    if cbp == 0 {
        out.push(PLANE_MODE_ZERO);
        return;
    }
    let mask_bytes = count.div_ceil(8);
    let zero_blocks = count - cbp.count_ones() as usize;
    if zero_blocks * 2 > mask_bytes {
        out.push(PLANE_MODE_CBP);
        out.extend_from_slice(&cbp.to_le_bytes()[..mask_bytes]);
        let mut prev_dc = 0i32;
        let mut rem = cbp;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            let bit = 1u64 << i;
            rem &= !bit;
            let blk = &words[i * 32..i * 32 + 32];
            let dc = (blk[0] as u32 & 0xFFFF) as u16 as i16 as i32;
            if (ac_mask & bit) == 0 {
                write_coeff(out, dc - prev_dc);
                prev_dc = dc;
                out.push(0);
            } else {
                write_rle_packed(blk, dc, &mut prev_dc, out);
            }
        }
        return;
    }

    out.push(PLANE_MODE_DENSE);
    let mut dcs = [0i32; 64];
    for (i, dc) in dcs.iter_mut().enumerate().take(count) {
        *dc = (words[i * 32] as u32 & 0xFFFF) as u16 as i16 as i32;
    }
    apply_fwd_superblock_wht_dcs(&mut dcs[..count], blocks_x, blocks_y);

    let mut prev_dc = 0i32;
    let sb_x = blocks_x / 2;
    let sb_y = blocks_y / 2;
    for (i, &dc) in dcs.iter().enumerate().take(count) {
        let by = i / blocks_x;
        let bx = i % blocks_x;
        let in_sb = by < sb_y * 2 && bx < sb_x * 2;
        // Superblock WHT detail coefficients (w01, w10, w11) are already zero-centered.
        let mut zero_pred = 0i32;
        let pred = if in_sb && ((by & 1) != 0 || (bx & 1) != 0) {
            &mut zero_pred
        } else {
            &mut prev_dc
        };
        let blk = &words[i * 32..i * 32 + 32];
        if (ac_mask & (1u64 << i)) == 0 {
            write_coeff(out, dc - *pred);
            *pred = dc;
            out.push(0); // EOB immediately
        } else {
            write_rle_packed(blk, dc, pred, out);
        }
    }
}

/// Encode a single plane (`plane_w x plane_w`, 64 or 32) of 8x8 DCT blocks and reconstruct
/// the exact decoded plane in-place (into `recon_plane`) so encoder and decoder stay bit-identical.
#[allow(clippy::too_many_arguments)]
fn encode_and_reconstruct_plane(
    cur_plane: &[i32],
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    quant: &[i32; 64],
    out: &mut Vec<u8>,
) {
    encode_and_reconstruct_plane_ext(
        cur_plane,
        ref_plane,
        recon_plane,
        plane_dim,
        blocks_x,
        blocks_y,
        quant,
        true,
        out,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_and_reconstruct_plane_ext(
    cur_plane: &[i32],
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    quant: &[i32; 64],
    apply_loop_filter: bool,
    out: &mut Vec<u8>,
) {
    let mut planar_buf = [0i32; 64 * 64];
    let (eff_ref, planar_corners) = if ref_plane.is_none()
        && apply_loop_filter
        && plane_dim == 64
        && blocks_x == 8
        && blocks_y == 8
    {
        if let Some(corners) = try_select_planar_intra_pred(cur_plane) {
            fill_planar_pred_64(
                &mut planar_buf,
                corners[0],
                corners[1],
                corners[2],
                corners[3],
            );
            (Some(planar_buf.as_slice()), Some(corners))
        } else {
            (None, None)
        }
    } else {
        (ref_plane, None)
    };
    let ref_plane = eff_ref;
    let is_true_inter = ref_plane.is_some() && planar_corners.is_none();
    let use_deadzone = is_true_inter && apply_loop_filter && quant[0] >= 7;
    let noise_gate = if use_deadzone && quant[0] >= 18 {
        2
    } else if use_deadzone && quant[0] >= 10 {
        1
    } else {
        0
    };
    let mode_pos = out.len();
    let count = blocks_x * blocks_y;
    let mut q_blocks_uninit: [std::mem::MaybeUninit<[i32; 64]>; 64] =
        [const { std::mem::MaybeUninit::uninit() }; 64];
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let mut block = [0i32; 64];
            if let Some(ref_p) = ref_plane {
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        let idx = row_off + c;
                        let mut d = cur_plane[idx] - ref_p[idx];
                        if noise_gate > 0 && d.abs() <= noise_gate {
                            d = 0;
                        }
                        block[r * 8 + c] = d;
                    }
                }
            } else {
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        block[r * 8 + c] = cur_plane[row_off + c] - 128;
                    }
                }
            }
            let dct = dct_8x8(&block);
            let q_slot = q_blocks_uninit[by * blocks_x + bx].write([0i32; 64]);
            let mut dequant = [0i32; 64];
            let q0 = quantize_div(dct[0], quant[0]);
            q_slot[0] = q0;
            dequant[0] = q0 * quant[0];
            let mut has_ac = false;
            for i in 1..64 {
                let qv = if use_deadzone {
                    quantize_div_deadzone(dct[i], quant[i])
                } else {
                    quantize_div(dct[i], quant[i])
                };
                q_slot[i] = qv;
                if qv != 0 {
                    has_ac = true;
                    dequant[i] = qv * quant[i];
                }
            }

            if !has_ac {
                let col0 = dequant[0].wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                if let Some(ref_p) = ref_plane {
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        for c in 0..8 {
                            let idx = row_off + c;
                            recon_plane[idx] = (ref_p[idx] + dc_spatial).clamp(0, 255);
                        }
                    }
                } else {
                    let v = (dc_spatial + 128).clamp(0, 255);
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        recon_plane[row_off..row_off + 8].fill(v);
                    }
                }
            } else {
                let idct = idct_8x8(&dequant);
                if let Some(ref_p) = ref_plane {
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        for c in 0..8 {
                            let idx = row_off + c;
                            recon_plane[idx] = (ref_p[idx] + idct[r * 8 + c]).clamp(0, 255);
                        }
                    }
                } else {
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        for c in 0..8 {
                            recon_plane[row_off + c] = (idct[r * 8 + c] + 128).clamp(0, 255);
                        }
                    }
                }
            }
        }
    }
    let q_blocks_init = unsafe {
        std::slice::from_raw_parts_mut(q_blocks_uninit.as_mut_ptr() as *mut [i32; 64], count)
    };
    if let Some(corners) = planar_corners {
        let mut tmp_plane = Vec::with_capacity(256);
        encode_plane_qblocks(q_blocks_init, blocks_x, blocks_y, &mut tmp_plane);
        debug_assert!(!tmp_plane.is_empty());
        out.push(tmp_plane[0] | PLANE_MODE_PLANAR_FLAG);
        out.extend_from_slice(&corners);
        out.extend_from_slice(&tmp_plane[1..]);
    } else {
        let _ = mode_pos;
        encode_plane_qblocks(q_blocks_init, blocks_x, blocks_y, out);
    }
    if apply_loop_filter {
        deblock_and_sao_plane(recon_plane, plane_dim, blocks_x, blocks_y, quant[0]);
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_plane(
    data: &[u8],
    pos: &mut usize,
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    quant: &[i32; 64],
) -> Result<()> {
    decode_plane_ext(
        data,
        pos,
        ref_plane,
        recon_plane,
        plane_dim,
        blocks_x,
        blocks_y,
        quant,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_plane_ext(
    data: &[u8],
    pos: &mut usize,
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    quant: &[i32; 64],
    apply_loop_filter: bool,
) -> Result<()> {
    if *pos >= data.len() {
        bail!("unexpected EOF reading DCT plane mode");
    }
    let raw_plane_mode = data[*pos];
    *pos += 1;
    let mut planar_buf = [0i32; 64 * 64];
    let (plane_mode, ref_plane) = if (raw_plane_mode & PLANE_MODE_PLANAR_FLAG) != 0 {
        if !apply_loop_filter
            || ref_plane.is_some()
            || plane_dim != 64
            || blocks_x != 8
            || blocks_y != 8
        {
            bail!("invalid PLANE_MODE_PLANAR_FLAG on non-64x64-Intra non-SCC plane");
        }
        if *pos + 4 > data.len() {
            bail!("unexpected EOF reading planar intra prediction corners");
        }
        fill_planar_pred_64(
            &mut planar_buf,
            data[*pos],
            data[*pos + 1],
            data[*pos + 2],
            data[*pos + 3],
        );
        *pos += 4;
        (
            raw_plane_mode & !PLANE_MODE_PLANAR_FLAG,
            Some(planar_buf.as_slice()),
        )
    } else {
        (raw_plane_mode, ref_plane)
    };
    let count = blocks_x * blocks_y;

    if plane_mode == PLANE_MODE_TX16 {
        if !apply_loop_filter || plane_dim != 64 || blocks_x != 8 || blocks_y != 8 {
            bail!("invalid PLANE_MODE_TX16 on non-64x64 non-SCC plane");
        }
        return decode_plane_tx16(data, pos, ref_plane, recon_plane, quant);
    }

    if plane_mode == PLANE_MODE_ADST {
        if !apply_loop_filter || plane_dim != 64 || blocks_x != 8 || blocks_y != 8 {
            bail!("invalid PLANE_MODE_ADST on non-64x64 non-SCC plane");
        }
        return decode_plane_adst(data, pos, ref_plane, recon_plane, quant);
    }

    if plane_mode == PLANE_MODE_TX16X8 || plane_mode == PLANE_MODE_TX8X16 {
        if !apply_loop_filter || plane_dim != 64 || blocks_x != 8 || blocks_y != 8 {
            bail!("invalid rectangular TX plane mode on non-64x64 non-SCC plane");
        }
        return decode_plane_rect(
            data,
            pos,
            ref_plane,
            recon_plane,
            quant,
            plane_mode == PLANE_MODE_TX16X8,
        );
    }

    if plane_mode == PLANE_MODE_ZERO {
        for by in 0..blocks_y {
            for bx in 0..blocks_x {
                if let Some(ref_p) = ref_plane {
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        recon_plane[row_off..row_off + 8]
                            .copy_from_slice(&ref_p[row_off..row_off + 8]);
                    }
                } else {
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        recon_plane[row_off..row_off + 8].fill(128);
                    }
                }
            }
        }
        if apply_loop_filter {
            deblock_and_sao_plane(recon_plane, plane_dim, blocks_x, blocks_y, quant[0]);
        }
        return Ok(());
    }

    if plane_mode == PLANE_MODE_CBP {
        let mask_bytes = count.div_ceil(8);
        if *pos + mask_bytes > data.len() {
            bail!("unexpected EOF reading DCT CBP bitmask");
        }
        let mut cbp_bytes = [0u8; 8];
        cbp_bytes[..mask_bytes].copy_from_slice(&data[*pos..*pos + mask_bytes]);
        *pos += mask_bytes;
        let cbp = u64::from_le_bytes(cbp_bytes);
        if count < 64 && (cbp >> count) != 0 {
            bail!("DCT CBP bitmask sets bits beyond {count} blocks");
        }
        let mut prev_dc = 0i32;
        for by in 0..blocks_y {
            for bx in 0..blocks_x {
                let b_idx = by * blocks_x + bx;
                if (cbp & (1u64 << b_idx)) == 0 {
                    if let Some(ref_p) = ref_plane {
                        for r in 0..8 {
                            let row_off = (by * 8 + r) * plane_dim + bx * 8;
                            recon_plane[row_off..row_off + 8]
                                .copy_from_slice(&ref_p[row_off..row_off + 8]);
                        }
                    } else {
                        for r in 0..8 {
                            let row_off = (by * 8 + r) * plane_dim + bx * 8;
                            recon_plane[row_off..row_off + 8].fill(128);
                        }
                    }
                    continue;
                }
                let dc_delta = read_coeff(data, pos)?;
                let dc = prev_dc.saturating_add(dc_delta);
                prev_dc = dc;
                let deq0 = dc.saturating_mul(quant[0]).clamp(-32_768, 32_768);
                if *pos >= data.len() {
                    bail!("unexpected EOF reading CBP DCT RLE token");
                }
                let first_tok = data[*pos];
                *pos += 1;
                if first_tok == 0 {
                    let col0 = deq0.wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                    let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                    if let Some(ref_p) = ref_plane {
                        for r in 0..8 {
                            let row_off = (by * 8 + r) * plane_dim + bx * 8;
                            for c in 0..8 {
                                let idx = row_off + c;
                                recon_plane[idx] = (ref_p[idx] + dc_spatial).clamp(0, 255);
                            }
                        }
                    } else {
                        let v = (dc_spatial + 128).clamp(0, 255);
                        for r in 0..8 {
                            let row_off = (by * 8 + r) * plane_dim + bx * 8;
                            recon_plane[row_off..row_off + 8].fill(v);
                        }
                    }
                } else {
                    let mut dequant = [0i32; 64];
                    dequant[0] = deq0;
                    let mut tok = first_tok;
                    let mut zi = 1usize;
                    loop {
                        let run = (tok - 1) as usize;
                        zi += run;
                        if zi >= 64 {
                            bail!("CBP DCT RLE run overflow");
                        }
                        let zz = ZIGZAG[zi];
                        let c = read_coeff(data, pos)?;
                        dequant[zz] = c.saturating_mul(quant[zz]).clamp(-32_768, 32_768);
                        zi += 1;
                        if zi >= 64 {
                            break;
                        }
                        if *pos >= data.len() {
                            bail!("unexpected EOF reading CBP DCT RLE token");
                        }
                        tok = data[*pos];
                        *pos += 1;
                        if tok == 0 {
                            break;
                        }
                    }
                    let idct = idct_8x8(&dequant);
                    if let Some(ref_p) = ref_plane {
                        for r in 0..8 {
                            let row_off = (by * 8 + r) * plane_dim + bx * 8;
                            for c in 0..8 {
                                let idx = row_off + c;
                                recon_plane[idx] = (ref_p[idx] + idct[r * 8 + c]).clamp(0, 255);
                            }
                        }
                    } else {
                        for r in 0..8 {
                            let row_off = (by * 8 + r) * plane_dim + bx * 8;
                            for c in 0..8 {
                                recon_plane[row_off + c] = (idct[r * 8 + c] + 128).clamp(0, 255);
                            }
                        }
                    }
                }
            }
        }
        if apply_loop_filter {
            deblock_and_sao_plane(recon_plane, plane_dim, blocks_x, blocks_y, quant[0]);
        }
        return Ok(());
    }

    if plane_mode != PLANE_MODE_DENSE {
        bail!("unknown DCT plane mode: {plane_mode}");
    }

    let mut prev_dc = 0i32;
    let sb_x = blocks_x / 2;
    let sb_y = blocks_y / 2;
    let mut ac_blocks: [std::mem::MaybeUninit<[i32; 64]>; 64] =
        [const { std::mem::MaybeUninit::uninit() }; 64];
    let mut has_ac = [false; 64];
    let mut dcs = [0i32; 64];

    for i in 0..count {
        let by = i / blocks_x;
        let bx = i % blocks_x;
        let in_sb = by < sb_y * 2 && bx < sb_x * 2;
        let dc_delta = read_coeff(data, pos)?;
        let dc = if in_sb && !((by & 1) == 0 && (bx & 1) == 0) {
            dc_delta
        } else {
            let v = prev_dc.saturating_add(dc_delta);
            prev_dc = v;
            v
        };
        dcs[i] = dc;

        if *pos >= data.len() {
            bail!("unexpected EOF reading DCT RLE token");
        }
        let first_tok = data[*pos];
        *pos += 1;
        if first_tok != 0 {
            let blk = ac_blocks[i].write([0i32; 64]);
            has_ac[i] = true;
            let mut tok = first_tok;
            let mut zi = 1usize;
            loop {
                let run = (tok - 1) as usize;
                zi += run;
                if zi >= 64 {
                    bail!("DCT RLE run overflow");
                }
                let zz = ZIGZAG[zi];
                let c = read_coeff(data, pos)?;
                blk[zz] = c.saturating_mul(quant[zz]).clamp(-32_768, 32_768);
                zi += 1;
                if zi >= 64 {
                    break;
                }
                if *pos >= data.len() {
                    bail!("unexpected EOF reading DCT RLE token");
                }
                tok = data[*pos];
                *pos += 1;
                if tok == 0 {
                    break;
                }
            }
        }
    }
    apply_inv_superblock_wht_dcs(&mut dcs[..count], blocks_x, blocks_y);

    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let b_idx = by * blocks_x + bx;
            let deq0 = dcs[b_idx].saturating_mul(quant[0]).clamp(-32_768, 32_768);
            if !has_ac[b_idx] {
                let col0 = deq0.wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                if let Some(ref_p) = ref_plane {
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        for c in 0..8 {
                            let idx = row_off + c;
                            recon_plane[idx] = (ref_p[idx] + dc_spatial).clamp(0, 255);
                        }
                    }
                } else {
                    let v = (dc_spatial + 128).clamp(0, 255);
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        recon_plane[row_off..row_off + 8].fill(v);
                    }
                }
            } else {
                let dequant = unsafe { ac_blocks[b_idx].assume_init_mut() };
                dequant[0] = deq0;
                let idct = idct_8x8(dequant);
                if let Some(ref_p) = ref_plane {
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        for c in 0..8 {
                            let idx = row_off + c;
                            recon_plane[idx] = (ref_p[idx] + idct[r * 8 + c]).clamp(0, 255);
                        }
                    }
                } else {
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        for c in 0..8 {
                            recon_plane[row_off + c] = (idct[r * 8 + c] + 128).clamp(0, 255);
                        }
                    }
                }
            }
        }
    }
    if apply_loop_filter {
        deblock_and_sao_plane(recon_plane, plane_dim, blocks_x, blocks_y, quant[0]);
    }
    Ok(())
}

/// Returns `true` iff natural 8x8 DCT index `k = row * 8 + col` belongs to Spectral Pass 1
/// (`ZIGZAG[0..SPECTRAL_SPLIT]`, which is the exact 4x4 upper-left triangle `row + col <= 3`).
#[inline]
const fn is_spectral_base_natural(k: usize) -> bool {
    ((k >> 3) + (k & 7)) <= 3
}

/// Serialize Spectral Pass 1 (`zi = 0..SPECTRAL_SPLIT`) for one quantized 8x8 block.
#[inline]
fn encode_rle_block_spectral_base(q_block: &[i32; 64], prev_dc: &mut i32, out: &mut Vec<u8>) {
    let dc = q_block[0];
    write_coeff(out, dc - *prev_dc);
    *prev_dc = dc;

    let mut last_nz = 0usize;
    for zi in (1..SPECTRAL_SPLIT).rev() {
        if q_block[ZIGZAG[zi]] != 0 {
            last_nz = zi;
            break;
        }
    }
    if last_nz == 0 {
        out.push(0); // EOB immediately
        return;
    }

    let mut zeros = 0u8;
    for zi in 1..=last_nz {
        let v = q_block[ZIGZAG[zi]];
        if v == 0 {
            zeros += 1;
        } else {
            out.push(zeros + 1);
            write_coeff(out, v);
            zeros = 0;
        }
    }
    if last_nz < SPECTRAL_SPLIT - 1 {
        out.push(0); // EOB
    }
}

/// Serialize Spectral Pass 2 (`zi = SPECTRAL_SPLIT..64`) for one quantized 8x8 block.
#[inline]
fn encode_rle_block_spectral_hf(q_block: &[i32; 64], out: &mut Vec<u8>) {
    let mut last_nz = 0usize;
    for zi in (SPECTRAL_SPLIT..64).rev() {
        if q_block[ZIGZAG[zi]] != 0 {
            last_nz = zi;
            break;
        }
    }
    if last_nz == 0 {
        out.push(0); // No HF coefficients in this block
        return;
    }

    let mut zeros = 0u8;
    for zi in SPECTRAL_SPLIT..=last_nz {
        let v = q_block[ZIGZAG[zi]];
        if v == 0 {
            zeros += 1;
        } else {
            out.push(zeros + 1);
            write_coeff(out, v);
            zeros = 0;
        }
    }
    if last_nz < 63 {
        out.push(0); // EOB
    }
}

/// Returns `true` if any packed GPU quantized block in `words` (`num_blocks * 32` `i32`s)
/// has a non-zero high-frequency coefficient (`zi in SPECTRAL_SPLIT..64`).
fn packed_blocks_have_hf(words: &[i32], num_blocks: usize) -> bool {
    for i in 0..num_blocks {
        let blk = &words[i * 32..i * 32 + 32];
        for (j, &w) in blk.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let k0 = j * 2;
            let k1 = k0 + 1;
            let wu = w as u32;
            if !is_spectral_base_natural(k0) && (wu & 0xFFFF) != 0 {
                return true;
            }
            if !is_spectral_base_natural(k1) && (wu >> 16) != 0 {
                return true;
            }
        }
    }
    false
}

/// Packs `q_blocks` (`count` blocks of `[i32; 64]`) into the GPU-compatible `i16x2` layout
/// (`count * 32` `i32` words) for compact `EncoderSpectralState` caching.
fn pack_qblocks_i16x2(q_blocks: &[[i32; 64]], out_words: &mut Vec<i32>) {
    out_words.reserve(q_blocks.len() * 32);
    for blk in q_blocks {
        for j in 0..32 {
            let q0 = blk[j * 2].clamp(i16::MIN as i32, i16::MAX as i32) as i16 as u16 as u32;
            let q1 = blk[j * 2 + 1].clamp(i16::MIN as i32, i16::MAX as i32) as i16 as u16 as u32;
            out_words.push((q0 | (q1 << 16)) as i32);
        }
    }
}

/// Serialize Spectral Pass 1 (`zi = 0..SPECTRAL_SPLIT`) from packed `i16x2` blocks.
fn encode_plane_packed_spectral_base(
    words: &[i32],
    blocks_x: usize,
    blocks_y: usize,
    out: &mut Vec<u8>,
) {
    let count = blocks_x * blocks_y;
    let mut dcs = [0i32; 64];
    for (i, dc) in dcs.iter_mut().enumerate().take(count) {
        *dc = (words[i * 32] as u32 & 0xFFFF) as u16 as i16 as i32;
    }
    apply_fwd_superblock_wht_dcs(&mut dcs[..count], blocks_x, blocks_y);

    let mut prev_dc = 0i32;
    let sb_x = blocks_x / 2;
    let sb_y = blocks_y / 2;
    for (i, &dc) in dcs.iter().enumerate().take(count) {
        let by = i / blocks_x;
        let bx = i % blocks_x;
        let in_sb = by < sb_y * 2 && bx < sb_x * 2;
        let mut zero_pred = 0i32;
        let pred = if in_sb && ((by & 1) != 0 || (bx & 1) != 0) {
            &mut zero_pred
        } else {
            &mut prev_dc
        };
        let blk = &words[i * 32..i * 32 + 32];
        let mut q = [0i32; 64];
        // Only unpack the 4 rows (`0..4`) that contain `is_spectral_base_natural(k)`.
        for j in 0..16 {
            let w = blk[j] as u32;
            q[j * 2] = (w & 0xFFFF) as u16 as i16 as i32;
            q[j * 2 + 1] = (w >> 16) as u16 as i16 as i32;
        }
        q[0] = dc;
        encode_rle_block_spectral_base(&q, pred, out);
    }
}

/// Serialize Spectral Pass 2 (`zi = SPECTRAL_SPLIT..64`) from cached packed `i16x2` blocks.
fn encode_plane_packed_spectral_hf(
    words: &[i32],
    blocks_x: usize,
    blocks_y: usize,
    out: &mut Vec<u8>,
) {
    let count = blocks_x * blocks_y;
    for i in 0..count {
        let blk = &words[i * 32..i * 32 + 32];
        let mut q = [0i32; 64];
        for (j, &w) in blk.iter().enumerate() {
            let wu = w as u32;
            q[j * 2] = (wu & 0xFFFF) as u16 as i16 as i32;
            q[j * 2 + 1] = (wu >> 16) as u16 as i16 as i32;
        }
        encode_rle_block_spectral_hf(&q, out);
    }
}

/// Forward-DCT + quantize a full Intra plane, reconstruct the **Pass-1 Spectral Base** (`zi < SPECTRAL_SPLIT`)
/// into `recon_plane`, and append the full quantized `i16x2` blocks (`0..64`) into `out_packed`.
#[allow(clippy::too_many_arguments)]
fn encode_intra_plane_spectral_pass1(
    cur_plane: &[i32],
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    quant: &[i32; 64],
    apply_loop_filter: bool,
    out_packed: &mut Vec<i32>,
) {
    let count = blocks_x * blocks_y;
    let mut q_blocks_uninit: [std::mem::MaybeUninit<[i32; 64]>; 64] =
        [const { std::mem::MaybeUninit::uninit() }; 64];
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let mut block = [0i32; 64];
            for r in 0..8 {
                let row_off = (by * 8 + r) * plane_dim + bx * 8;
                for c in 0..8 {
                    block[r * 8 + c] = cur_plane[row_off + c] - 128;
                }
            }
            let dct = dct_8x8(&block);
            let q_slot = q_blocks_uninit[by * blocks_x + bx].write([0i32; 64]);
            let mut dequant_base = [0i32; 64];
            let q0 = quantize_div(dct[0], quant[0]);
            q_slot[0] = q0;
            dequant_base[0] = (q0 * quant[0]).clamp(-32_768, 32_768);
            let mut has_base_ac = false;
            for i in 1..64 {
                let qv = quantize_div(dct[i], quant[i]);
                q_slot[i] = qv;
                if qv != 0 && is_spectral_base_natural(i) {
                    has_base_ac = true;
                    dequant_base[i] = (qv * quant[i]).clamp(-32_768, 32_768);
                }
            }
            if !has_base_ac {
                let col0 = dequant_base[0].wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                let v = (dc_spatial + 128).clamp(0, 255);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    recon_plane[row_off..row_off + 8].fill(v);
                }
            } else {
                let idct = idct_8x8(&dequant_base);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        recon_plane[row_off + c] = (idct[r * 8 + c] + 128).clamp(0, 255);
                    }
                }
            }
        }
    }
    let q_blocks_init =
        unsafe { std::slice::from_raw_parts(q_blocks_uninit.as_ptr() as *const [i32; 64], count) };
    pack_qblocks_i16x2(q_blocks_init, out_packed);
    if apply_loop_filter {
        deblock_and_sao_plane(recon_plane, plane_dim, blocks_x, blocks_y, quant[0]);
    }
}

/// Reconstructs the exact full-DCT Intra plane (`zi = 0..64`) from cached packed `i16x2` blocks.
/// Used by the encoder on Spectral Pass 2 so encoder and decoder stay 100% bit-identical.
#[allow(clippy::too_many_arguments)]
fn reconstruct_intra_plane_from_packed(
    words: &[i32],
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    quant: &[i32; 64],
    apply_loop_filter: bool,
) {
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let b_idx = by * blocks_x + bx;
            let blk = &words[b_idx * 32..b_idx * 32 + 32];
            let q0 = (blk[0] as u32 & 0xFFFF) as u16 as i16 as i32;
            let deq0 = q0.saturating_mul(quant[0]).clamp(-32_768, 32_768);
            let ac_bits = blk[1..]
                .iter()
                .fold((blk[0] as u32) >> 16, |acc, &w| acc | w as u32);
            if ac_bits == 0 {
                let col0 = deq0.wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                let v = (dc_spatial + 128).clamp(0, 255);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    recon_plane[row_off..row_off + 8].fill(v);
                }
            } else {
                let mut dequant = [0i32; 64];
                dequant[0] = deq0;
                for (j, &w) in blk.iter().enumerate() {
                    let wu = w as u32;
                    let k0 = j * 2;
                    let k1 = k0 + 1;
                    if k0 > 0 {
                        let c0 = (wu & 0xFFFF) as u16 as i16 as i32;
                        if c0 != 0 {
                            dequant[k0] = c0.saturating_mul(quant[k0]).clamp(-32_768, 32_768);
                        }
                    }
                    let c1 = (wu >> 16) as u16 as i16 as i32;
                    if c1 != 0 {
                        dequant[k1] = c1.saturating_mul(quant[k1]).clamp(-32_768, 32_768);
                    }
                }
                let idct = idct_8x8(&dequant);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        recon_plane[row_off + c] = (idct[r * 8 + c] + 128).clamp(0, 255);
                    }
                }
            }
        }
    }
    if apply_loop_filter {
        deblock_and_sao_plane(recon_plane, plane_dim, blocks_x, blocks_y, quant[0]);
    }
}

/// Decode Spectral Pass 1 (`zi = 0..SPECTRAL_SPLIT`) for an Intra plane, storing the quantized
/// Pass-1 coefficients (with inverse-WHT'd DC) into `out_q_base` (`count * SPECTRAL_SPLIT` `i16`s)
/// and reconstructing the Pass-1 preview into `recon_plane`.
#[allow(clippy::too_many_arguments)]
fn decode_plane_spectral_base(
    data: &[u8],
    pos: &mut usize,
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    quant: &[i32; 64],
    apply_loop_filter: bool,
    out_q_base: &mut Vec<i16>,
) -> Result<()> {
    let mut prev_dc = 0i32;
    let count = blocks_x * blocks_y;
    let sb_x = blocks_x / 2;
    let sb_y = blocks_y / 2;
    let mut dcs = [0i32; 64];
    let base_start = out_q_base.len();
    out_q_base.resize(base_start + count * SPECTRAL_SPLIT, 0);

    for i in 0..count {
        let by = i / blocks_x;
        let bx = i % blocks_x;
        let in_sb = by < sb_y * 2 && bx < sb_x * 2;
        let dc_delta = read_coeff(data, pos)?;
        let dc = if in_sb && !((by & 1) == 0 && (bx & 1) == 0) {
            dc_delta
        } else {
            let v = prev_dc.saturating_add(dc_delta);
            prev_dc = v;
            v
        };
        dcs[i] = dc;

        if *pos >= data.len() {
            bail!("unexpected EOF reading spectral base DCT RLE token");
        }
        let first_tok = data[*pos];
        *pos += 1;
        if first_tok != 0 {
            let mut tok = first_tok;
            let mut zi = 1usize;
            loop {
                let run = (tok - 1) as usize;
                zi += run;
                if zi >= SPECTRAL_SPLIT {
                    bail!("spectral base DCT RLE run overflow");
                }
                let c = read_coeff(data, pos)?;
                out_q_base[base_start + i * SPECTRAL_SPLIT + zi] =
                    c.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                zi += 1;
                if zi >= SPECTRAL_SPLIT {
                    break;
                }
                if *pos >= data.len() {
                    bail!("unexpected EOF reading spectral base DCT RLE token");
                }
                tok = data[*pos];
                *pos += 1;
                if tok == 0 {
                    break;
                }
            }
        }
    }
    apply_inv_superblock_wht_dcs(&mut dcs[..count], blocks_x, blocks_y);
    for (i, &dc) in dcs.iter().enumerate().take(count) {
        out_q_base[base_start + i * SPECTRAL_SPLIT] =
            dc.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }

    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let b_idx = by * blocks_x + bx;
            let q_sl = &out_q_base
                [base_start + b_idx * SPECTRAL_SPLIT..base_start + (b_idx + 1) * SPECTRAL_SPLIT];
            let deq0 = (q_sl[0] as i32)
                .saturating_mul(quant[0])
                .clamp(-32_768, 32_768);
            let mut has_ac = false;
            let mut dequant = [0i32; 64];
            dequant[0] = deq0;
            for zi in 1..SPECTRAL_SPLIT {
                let c = q_sl[zi] as i32;
                if c != 0 {
                    has_ac = true;
                    let zz = ZIGZAG[zi];
                    dequant[zz] = c.saturating_mul(quant[zz]).clamp(-32_768, 32_768);
                }
            }
            if !has_ac {
                let col0 = deq0.wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                let v = (dc_spatial + 128).clamp(0, 255);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    recon_plane[row_off..row_off + 8].fill(v);
                }
            } else {
                let idct = idct_8x8(&dequant);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        recon_plane[row_off + c] = (idct[r * 8 + c] + 128).clamp(0, 255);
                    }
                }
            }
        }
    }
    if apply_loop_filter {
        deblock_and_sao_plane(recon_plane, plane_dim, blocks_x, blocks_y, quant[0]);
    }
    Ok(())
}

/// Decode Spectral Pass 2 (`zi = SPECTRAL_SPLIT..64`) for an Intra plane, combining with
/// cached Pass-1 quantized coefficients `q_base` in the DCT domain for 100% bit-exact full IDCT.
#[allow(clippy::too_many_arguments)]
fn decode_plane_spectral_hf(
    data: &[u8],
    pos: &mut usize,
    q_base: &[i16],
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    quant: &[i32; 64],
    apply_loop_filter: bool,
) -> Result<()> {
    let count = blocks_x * blocks_y;
    if q_base.len() < count * SPECTRAL_SPLIT {
        bail!("spectral base cache size mismatch");
    }
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let b_idx = by * blocks_x + bx;
            let q_sl = &q_base[b_idx * SPECTRAL_SPLIT..(b_idx + 1) * SPECTRAL_SPLIT];
            let deq0 = (q_sl[0] as i32)
                .saturating_mul(quant[0])
                .clamp(-32_768, 32_768);
            let mut has_ac = false;
            let mut dequant = [0i32; 64];
            dequant[0] = deq0;
            for zi in 1..SPECTRAL_SPLIT {
                let c = q_sl[zi] as i32;
                if c != 0 {
                    has_ac = true;
                    let zz = ZIGZAG[zi];
                    dequant[zz] = c.saturating_mul(quant[zz]).clamp(-32_768, 32_768);
                }
            }

            if *pos >= data.len() {
                bail!("unexpected EOF reading spectral HF DCT RLE token");
            }
            let first_tok = data[*pos];
            *pos += 1;
            if first_tok != 0 {
                has_ac = true;
                let mut tok = first_tok;
                let mut zi = SPECTRAL_SPLIT;
                loop {
                    let run = (tok - 1) as usize;
                    zi += run;
                    if zi >= 64 {
                        bail!("spectral HF DCT RLE run overflow");
                    }
                    let zz = ZIGZAG[zi];
                    let c = read_coeff(data, pos)?;
                    dequant[zz] = c.saturating_mul(quant[zz]).clamp(-32_768, 32_768);
                    zi += 1;
                    if zi >= 64 {
                        break;
                    }
                    if *pos >= data.len() {
                        bail!("unexpected EOF reading spectral HF DCT RLE token");
                    }
                    tok = data[*pos];
                    *pos += 1;
                    if tok == 0 {
                        break;
                    }
                }
            }

            if !has_ac {
                let col0 = deq0.wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                let v = (dc_spatial + 128).clamp(0, 255);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    recon_plane[row_off..row_off + 8].fill(v);
                }
            } else {
                let idct = idct_8x8(&dequant);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        recon_plane[row_off + c] = (idct[r * 8 + c] + 128).clamp(0, 255);
                    }
                }
            }
        }
    }
    if apply_loop_filter {
        deblock_and_sao_plane(recon_plane, plane_dim, blocks_x, blocks_y, quant[0]);
    }
    Ok(())
}

/// Computes an exact 16-bit mask of which `16x16` quadrants within a `(tw, th)` tile changed
/// between `ref_bgra` and `cur_bgra`. Every changed quadrant (even by `1..3`) is marked so smooth
/// or dark video regions never freeze into stale `16x16` sub-tile blocks, while genuinely static
/// UI quadrants (`diff == 0`) remain untouched and bit-exact.
#[allow(clippy::too_many_arguments)]
fn compute_dirty_16x16_mask(
    ref_bgra: &[u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    ref_y0: u32,
    cur_y0: u32,
    tw: u32,
    th: u32,
) -> u16 {
    let stride = fb_w as usize * 4;
    let tw_u = tw as usize;
    let th_u = th as usize;
    let sb_cols = tw_u.div_ceil(16);
    let sb_rows = th_u.div_ceil(16);
    let mut exact_mask = 0u16;
    for sby in 0..sb_rows {
        let py0 = sby * 16;
        let py1 = (py0 + 16).min(th_u);
        for sbx in 0..sb_cols {
            let px0 = sbx * 16;
            let px1 = (px0 + 16).min(tw_u);
            let mut changed = false;
            for py in py0..py1 {
                let r_row = (ref_y0 as usize + py) * stride + (x0 as usize) * 4;
                let c_row = (cur_y0 as usize + py) * stride + (x0 as usize) * 4;
                let row_bytes = (px1 - px0) * 4;
                if ref_bgra[r_row + px0 * 4..r_row + px0 * 4 + row_bytes]
                    != cur_bgra[c_row + px0 * 4..c_row + px0 * 4 + row_bytes]
                {
                    changed = true;
                    break;
                }
            }
            if changed {
                exact_mask |= 1u16 << (sby * sb_cols + sbx);
            }
        }
    }
    exact_mask
}

/// Returns `true` if at least 16 pixels in the tile changed by `>= 6` in any channel
/// (distinguishing real video motion from subtle `+/-1..3` ambient glow or dither).
#[inline]
fn tile_has_strong_motion(
    prev_bgra: &[u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> bool {
    let stride = fb_w as usize * 4;
    let row_bytes = (tw as usize) * 4;
    let mut strong_px = 0u32;
    for py in 0..(th as usize) {
        let off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let a = &prev_bgra[off..off + row_bytes];
        let b = &cur_bgra[off..off + row_bytes];
        if a == b {
            continue;
        }
        for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
            if pa != pb
                && (pa[0].abs_diff(pb[0]) >= 6
                    || pa[1].abs_diff(pb[1]) >= 6
                    || pa[2].abs_diff(pb[2]) >= 6
                    || pa[3].abs_diff(pb[3]) >= 6)
            {
                strong_px += 1;
                if strong_px >= 16 {
                    return true;
                }
            }
        }
    }
    false
}

/// Encodes and reconstructs only the `8x8` Inter-DCT blocks belonging to active `16x16` quadrants
/// in `dirty_mask`. Uses raster-order DC prediction across active blocks and skips loop filtering
/// so untouched static UI quadrants stay completely isolated and bit-exact.
#[allow(clippy::too_many_arguments)]
fn encode_and_reconstruct_plane_masked(
    cur_plane: &[i32],
    ref_plane: &[i32],
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    sb_cols: usize,
    is_chroma: bool,
    dirty_mask: u16,
    quant: &[i32; 64],
    out: &mut Vec<u8>,
) {
    let mut prev_dc = 0i32;
    for by in 0..blocks_y {
        let sby = if is_chroma { by } else { by >> 1 };
        for bx in 0..blocks_x {
            let sbx = if is_chroma { bx } else { bx >> 1 };
            let sb_idx = sby * sb_cols + sbx;
            if (dirty_mask & (1u16 << sb_idx)) == 0 {
                continue;
            }
            let noise_gate = if quant[0] >= 18 {
                2
            } else if quant[0] >= 10 {
                1
            } else {
                0
            };
            let mut block = [0i32; 64];
            for r in 0..8 {
                let row_off = (by * 8 + r) * plane_dim + bx * 8;
                for c in 0..8 {
                    let idx = row_off + c;
                    let mut d = cur_plane[idx] - ref_plane[idx];
                    if noise_gate > 0 && d.abs() <= noise_gate {
                        d = 0;
                    }
                    block[r * 8 + c] = d;
                }
            }
            let dct = dct_8x8(&block);
            let mut q_blk = [0i32; 64];
            let mut dequant = [0i32; 64];
            let q0 = quantize_div(dct[0], quant[0]);
            q_blk[0] = q0;
            dequant[0] = q0 * quant[0];
            let mut has_ac = false;
            for i in 1..64 {
                let qv = if quant[0] >= 7 {
                    quantize_div_deadzone(dct[i], quant[i])
                } else {
                    quantize_div(dct[i], quant[i])
                };
                q_blk[i] = qv;
                if qv != 0 {
                    has_ac = true;
                    dequant[i] = qv * quant[i];
                }
            }
            encode_rle_block(&q_blk, &mut prev_dc, out);

            if !has_ac {
                let col0 = dequant[0].wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        let idx = row_off + c;
                        recon_plane[idx] = (ref_plane[idx] + dc_spatial).clamp(0, 255);
                    }
                }
            } else {
                let idct = idct_8x8(&dequant);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        let idx = row_off + c;
                        recon_plane[idx] = (ref_plane[idx] + idct[r * 8 + c]).clamp(0, 255);
                    }
                }
            }
        }
    }
}

/// Decodes only the `8x8` Inter-DCT blocks belonging to active `16x16` quadrants in `dirty_mask`.
#[allow(clippy::too_many_arguments)]
fn decode_plane_masked(
    data: &[u8],
    pos: &mut usize,
    ref_plane: &[i32],
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    sb_cols: usize,
    is_chroma: bool,
    dirty_mask: u16,
    quant: &[i32; 64],
) -> Result<()> {
    let mut prev_dc = 0i32;
    for by in 0..blocks_y {
        let sby = if is_chroma { by } else { by >> 1 };
        for bx in 0..blocks_x {
            let sbx = if is_chroma { bx } else { bx >> 1 };
            let sb_idx = sby * sb_cols + sbx;
            if (dirty_mask & (1u16 << sb_idx)) == 0 {
                continue;
            }
            let dc_delta = read_coeff(data, pos)?;
            let dc = prev_dc.saturating_add(dc_delta);
            prev_dc = dc;
            let deq0 = dc.saturating_mul(quant[0]).clamp(-32_768, 32_768);

            if *pos >= data.len() {
                bail!("unexpected EOF reading masked DCT RLE token");
            }
            let first_tok = data[*pos];
            *pos += 1;
            if first_tok == 0 {
                let col0 = deq0.wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        let idx = row_off + c;
                        recon_plane[idx] = (ref_plane[idx] + dc_spatial).clamp(0, 255);
                    }
                }
            } else {
                let mut dequant = [0i32; 64];
                dequant[0] = deq0;
                let mut tok = first_tok;
                let mut zi = 1usize;
                loop {
                    let run = (tok - 1) as usize;
                    zi += run;
                    if zi >= 64 {
                        bail!("masked DCT RLE run overflow");
                    }
                    let zz = ZIGZAG[zi];
                    let c = read_coeff(data, pos)?;
                    dequant[zz] = c.saturating_mul(quant[zz]).clamp(-32_768, 32_768);
                    zi += 1;
                    if zi >= 64 {
                        break;
                    }
                    if *pos >= data.len() {
                        bail!("unexpected EOF reading masked DCT RLE token");
                    }
                    tok = data[*pos];
                    *pos += 1;
                    if tok == 0 {
                        break;
                    }
                }
                let idct = idct_8x8(&dequant);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        let idx = row_off + c;
                        recon_plane[idx] = (ref_plane[idx] + idct[r * 8 + c]).clamp(0, 255);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Converts reconstructed 4:2:0 YCbCr (+ optional Alpha) planes back to BGRA, writing **only**
/// pixels inside `16x16` quadrants whose bit is set in `dirty_mask`.
#[allow(clippy::too_many_arguments)]
fn ycbcr420_to_bgra_tile_masked(
    y_plane: &[i32; 64 * 64],
    cb_plane: &[i32; 32 * 32],
    cr_plane: &[i32; 32 * 32],
    a_plane: Option<&[i32; 64 * 64]>,
    bgra: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    dirty_mask: u16,
) {
    let stride = fb_w as usize * 4;
    let tw_u = tw as usize;
    let th_u = th as usize;
    let sb_cols = tw_u.div_ceil(16);
    let sb_rows = th_u.div_ceil(16);
    for sby in 0..sb_rows {
        let py0 = sby * 16;
        let py1 = (py0 + 16).min(th_u);
        for sbx in 0..sb_cols {
            if (dirty_mask & (1u16 << (sby * sb_cols + sbx))) == 0 {
                continue;
            }
            let px0 = sbx * 16;
            let px1 = (px0 + 16).min(tw_u);
            for py in py0..py1 {
                let row_base = (y0 as usize + py) * stride + (x0 as usize) * 4;
                let cy = py >> 1;
                for px in px0..px1 {
                    let y_idx = py * 64 + px;
                    let c_idx = cy * 32 + (px >> 1);
                    let (mut r, mut g, mut b) =
                        ycbcr_to_rgb(y_plane[y_idx], cb_plane[c_idx], cr_plane[c_idx]);
                    let a = match a_plane {
                        Some(ap) => {
                            let av = ap[y_idx].clamp(0, 255) as u8;
                            r = r.min(av);
                            g = g.min(av);
                            b = b.min(av);
                            av
                        }
                        None => 255,
                    };
                    let dst = row_base + px * 4;
                    bgra[dst] = b;
                    bgra[dst + 1] = g;
                    bgra[dst + 2] = r;
                    bgra[dst + 3] = a;
                }
            }
        }
    }
}

/// Reusable plane buffers for `write_subblock_masked_dct_inter_tile` so border tiles
/// avoid zero-initializing 192 KiB on the stack per tile.
struct SubblockDctScratch {
    cur_y: [i32; 64 * 64],
    cur_cb: [i32; 32 * 32],
    cur_cr: [i32; 32 * 32],
    cur_a: [i32; 64 * 64],
    ref_y: [i32; 64 * 64],
    ref_cb: [i32; 32 * 32],
    ref_cr: [i32; 32 * 32],
    ref_a: [i32; 64 * 64],
    recon_y: [i32; 64 * 64],
    recon_cb: [i32; 32 * 32],
    recon_cr: [i32; 32 * 32],
    recon_a: [i32; 64 * 64],
}

impl SubblockDctScratch {
    fn new() -> Self {
        Self {
            cur_y: [0; 64 * 64],
            cur_cb: [0; 32 * 32],
            cur_cr: [0; 32 * 32],
            cur_a: [0; 64 * 64],
            ref_y: [0; 64 * 64],
            ref_cb: [0; 32 * 32],
            ref_cr: [0; 32 * 32],
            ref_a: [0; 64 * 64],
            recon_y: [0; 64 * 64],
            recon_cb: [0; 32 * 32],
            recon_cr: [0; 32 * 32],
            recon_a: [0; 64 * 64],
        }
    }
}

/// Encodes a partial video-border tile using `MODE_DCT_INTER | MODE_FLAG_SUBBLOCK_MASK`,
/// updating `ref_bgra` only inside active `16x16` quadrants so adjacent static UI stays bit-exact.
#[allow(clippy::too_many_arguments)]
fn write_subblock_masked_dct_inter_tile(
    ref_bgra: &mut [u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    local_y0: u32,
    tw: u32,
    th: u32,
    has_alpha: bool,
    dirty_mask: u16,
    luma_q: &[i32; 64],
    chroma_q: &[i32; 64],
    cur_y: &mut [i32; 64 * 64],
    cur_cb: &mut [i32; 32 * 32],
    cur_cr: &mut [i32; 32 * 32],
    cur_a: &mut [i32; 64 * 64],
    ref_y: &mut [i32; 64 * 64],
    ref_cb: &mut [i32; 32 * 32],
    ref_cr: &mut [i32; 32 * 32],
    ref_a: &mut [i32; 64 * 64],
    recon_y: &mut [i32; 64 * 64],
    recon_cb: &mut [i32; 32 * 32],
    recon_cr: &mut [i32; 32 * 32],
    recon_a: &mut [i32; 64 * 64],
    out: &mut Vec<u8>,
) {
    let alpha_flag = if has_alpha { MODE_FLAG_ALPHA } else { 0 };
    out.push(MODE_DCT_INTER | MODE_FLAG_SUBBLOCK_MASK | alpha_flag);
    out.extend_from_slice(&dirty_mask.to_le_bytes());

    bgra_tile_to_ycbcr420(cur_bgra, fb_w, x0, local_y0, tw, th, cur_y, cur_cb, cur_cr);
    bgra_tile_to_ycbcr420(ref_bgra, fb_w, x0, local_y0, tw, th, ref_y, ref_cb, ref_cr);
    if has_alpha {
        bgra_tile_to_alpha(cur_bgra, fb_w, x0, local_y0, tw, th, cur_a);
        bgra_tile_to_alpha(ref_bgra, fb_w, x0, local_y0, tw, th, ref_a);
    }

    let luma_bx = (tw as usize).div_ceil(8);
    let luma_by = (th as usize).div_ceil(8);
    let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
    let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
    let sb_cols = (tw as usize).div_ceil(16);

    encode_and_reconstruct_plane_masked(
        cur_y, ref_y, recon_y, 64, luma_bx, luma_by, sb_cols, false, dirty_mask, luma_q, out,
    );
    encode_and_reconstruct_plane_masked(
        cur_cb, ref_cb, recon_cb, 32, chroma_bx, chroma_by, sb_cols, true, dirty_mask, chroma_q,
        out,
    );
    encode_and_reconstruct_plane_masked(
        cur_cr, ref_cr, recon_cr, 32, chroma_bx, chroma_by, sb_cols, true, dirty_mask, chroma_q,
        out,
    );
    if has_alpha {
        encode_and_reconstruct_plane_masked(
            cur_a, ref_a, recon_a, 64, luma_bx, luma_by, sb_cols, false, dirty_mask, luma_q, out,
        );
    }
    ycbcr420_to_bgra_tile_masked(
        recon_y,
        recon_cb,
        recon_cr,
        if has_alpha { Some(recon_a) } else { None },
        ref_bgra,
        fb_w,
        x0,
        local_y0,
        tw,
        th,
        dirty_mask,
    );
}

/// HEVC-style in-loop 4-tap 8x8 boundary deblocking filter (`[p1, p0 | q0, q1]`) combined with
/// edge-preserving Sample Adaptive Offset (SAO) anti-ringing damping.
/// Eliminates 8x8 block grid edges inside the temporal reference loop while preserving sharp 1-px UI text.
fn deblock_and_sao_plane(
    plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    q_dc: i32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::deblock_and_sao_plane(plane, plane_dim, blocks_x, blocks_y, q_dc);
            }
            return;
        }
    }
    simd::deblock_and_sao_plane_scalar(plane, plane_dim, blocks_x, blocks_y, q_dc);
}

// ---------------------------------------------------------------------------
// Sub-region vertical & horizontal scroll detection
// ---------------------------------------------------------------------------

fn hash_row_strip(
    bgra: &[u8],
    width: usize,
    y: usize,
    x_start: usize,
    x_end: usize,
) -> (u64, bool) {
    let stride = width * 4;
    let base = y * stride;
    let step = ((x_end - x_start) / 96).max(1);
    let mut h: u64 = 0xcbf29ce484222325;
    let first_off = base + x_start * 4;
    let first_px = u32::from_ne_bytes([
        bgra[first_off],
        bgra[first_off + 1],
        bgra[first_off + 2],
        bgra[first_off + 3],
    ]);
    let mut uniform = true;
    let mut x = x_start;
    while x < x_end {
        let off = base + x * 4;
        let px = u32::from_ne_bytes([bgra[off], bgra[off + 1], bgra[off + 2], bgra[off + 3]]);
        if px != first_px {
            uniform = false;
        }
        h ^= px as u64;
        h = h.wrapping_mul(0x100000001b3);
        x += step;
    }
    (h, uniform)
}

fn hash_col_strip(
    bgra: &[u8],
    width: usize,
    x: usize,
    y_start: usize,
    y_end: usize,
) -> (u64, bool) {
    let stride = width * 4;
    let step = ((y_end - y_start) / 96).max(1);
    let mut h: u64 = 0xcbf29ce484222325;
    let first_off = y_start * stride + x * 4;
    let first_px = u32::from_ne_bytes([
        bgra[first_off],
        bgra[first_off + 1],
        bgra[first_off + 2],
        bgra[first_off + 3],
    ]);
    let mut uniform = true;
    let mut y = y_start;
    while y < y_end {
        let off = y * stride + x * 4;
        let px = u32::from_ne_bytes([bgra[off], bgra[off + 1], bgra[off + 2], bgra[off + 3]]);
        if px != first_px {
            uniform = false;
        }
        h ^= px as u64;
        h = h.wrapping_mul(0x100000001b3);
        y += step;
    }
    (h, uniform)
}

/// Detect a dominant vertical or horizontal scroll sub-rectangle between `prev` and `cur`.
pub fn detect_scroll_copy_rect(
    prev: &[u8],
    cur: &[u8],
    width: u32,
    height: u32,
) -> Option<CopyRectOp> {
    let w = width as usize;
    let h = height as usize;
    if w < 192 || h < 192 || prev.len() != cur.len() {
        return None;
    }
    if let Some(op) = detect_vertical_scroll(prev, cur, w, h) {
        return Some(op);
    }
    detect_horizontal_scroll(prev, cur, w, h)
}

fn detect_vertical_scroll(prev: &[u8], cur: &[u8], w: usize, h: usize) -> Option<CopyRectOp> {
    // 1. Fast exact-hash 3-band probe (handles both small and huge page-down scrolls).
    let bands = [(w / 4, (w * 3) / 4), (w / 6, w / 2), (w / 2, (w * 5) / 6)];
    for (x_start, x_end) in bands {
        if x_end <= x_start + 32 {
            continue;
        }
        if let Some(op) = detect_vertical_scroll_band(prev, cur, w, h, x_start, x_end) {
            return Some(op);
        }
    }
    // 2. Subpixel/smooth-scroll resilient 1D row-profile SAD fallback (for Chromium/VS Code
    //    where fractional smooth scrolling perturbs antialiased font pixels by a few levels).
    for (x_start, x_end) in bands {
        if x_end <= x_start + 32 {
            continue;
        }
        if let Some(op) = detect_vertical_scroll_fuzzy(prev, cur, w, h, x_start, x_end) {
            return Some(op);
        }
    }
    None
}

/// Compute a 4-segment mean-luma profile for row `y` across `[x_start, x_end)`.
/// Invariant to small subpixel antialiasing differences during fractional smooth scrolling.
fn row_luma_profile(bgra: &[u8], width: usize, y: usize, x_start: usize, x_end: usize) -> [i32; 4] {
    let stride = width * 4;
    let base = y * stride;
    let span = x_end - x_start;
    let seg_w = (span / 4).max(1);
    let step = (seg_w / 16).max(1);
    let mut prof = [0i32; 4];
    #[allow(clippy::needless_range_loop)]
    for s in 0..4 {
        let sx0 = x_start + s * seg_w;
        let sx1 = (sx0 + seg_w).min(x_end);
        let mut sum = 0i32;
        let mut cnt = 0i32;
        let mut x = sx0;
        while x < sx1 {
            let off = base + x * 4;
            let b = bgra[off] as i32;
            let g = bgra[off + 1] as i32;
            let r = bgra[off + 2] as i32;
            sum += (r + 2 * g + b) >> 2;
            cnt += 1;
            x += step;
        }
        prof[s] = if cnt > 0 { sum / cnt } else { 0 };
    }
    prof
}

#[inline]
fn profile_sad(a: &[i32; 4], b: &[i32; 4]) -> i32 {
    (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs() + (a[3] - b[3]).abs()
}

/// Fuzzy vertical scroll detector using 1D row-luma profile correlation.
/// Catches Chromium/VS Code fractional smooth-scrolling even when every antialiased pixel shifts slightly.
fn detect_vertical_scroll_fuzzy(
    prev: &[u8],
    cur: &[u8],
    w: usize,
    h: usize,
    x_start: usize,
    x_end: usize,
) -> Option<CopyRectOp> {
    let mut prev_prof = Vec::with_capacity(h);
    let mut cur_prof = Vec::with_capacity(h);
    for y in 0..h {
        prev_prof.push(row_luma_profile(prev, w, y, x_start, x_end));
        cur_prof.push(row_luma_profile(cur, w, y, x_start, x_end));
    }

    // Focus search on rows that actually changed (skip static top/bottom bars).
    let max_dy = (h / 3).min(240) as isize;
    let y_lo = (h / 8).max(16);
    let y_hi = h.saturating_sub(y_lo);
    if y_hi <= y_lo + 64 {
        return None;
    }

    // Baseline SAD at dy = 0 (how much the band changed without shifting).
    let mut base_sad: i64 = 0;
    let mut changed_samples = 0usize;
    for y in (y_lo..y_hi).step_by(2) {
        let d = profile_sad(&cur_prof[y], &prev_prof[y]);
        base_sad += d as i64;
        if d > 2 {
            changed_samples += 1;
        }
    }
    if changed_samples < 12 || base_sad < 80 {
        return None;
    }

    // Coarse-to-fine search over dy in [-max_dy, max_dy] (excluding 0).
    let mut best_dy: isize = 0;
    let mut best_sad: i64 = i64::MAX;

    // Coarse pass: test every integer dy (so odd smooth-scroll deltas never lose to line-height harmonics).
    for dy in -max_dy..=max_dy {
        if dy == 0 {
            continue;
        }
        let mut sad: i64 = 0;
        let mut count: i64 = 0;
        for y in (y_lo..y_hi).step_by(4) {
            let py = y as isize - dy;
            if py >= 0 && (py as usize) < h {
                sad += profile_sad(&cur_prof[y], &prev_prof[py as usize]) as i64;
                count += 1;
            }
        }
        if count > 0 {
            let norm_sad = sad * ((y_hi - y_lo) as i64 / 2) / count;
            if norm_sad < best_sad {
                best_sad = norm_sad;
                best_dy = dy;
            }
        }
    }

    // Fine pass: refine +/- 2 pixels around best_dy.
    let center = best_dy;
    for dy in (center - 2).max(-max_dy)..=(center + 2).min(max_dy) {
        if dy == 0 {
            continue;
        }
        let mut sad: i64 = 0;
        let mut count: i64 = 0;
        for y in (y_lo..y_hi).step_by(2) {
            let py = y as isize - dy;
            if py >= 0 && (py as usize) < h {
                sad += profile_sad(&cur_prof[y], &prev_prof[py as usize]) as i64;
                count += 1;
            }
        }
        if count > 0 {
            let norm_sad = sad * ((y_hi - y_lo) as i64 / 2) / count;
            if norm_sad < best_sad {
                best_sad = norm_sad;
                best_dy = dy;
            }
        }
    }

    // Require shifting by best_dy (allowing fractional subpixel interpolation between `py` and
    // `py +/- 1` for smooth-scrolling + subpixel font rendering) to explain at least 65% of the
    // row-profile difference.
    let subpel_prof_sad = |y: usize, dy: isize| -> i32 {
        let py = y as isize - dy;
        let p0 = prev_prof[py as usize];
        let p_prev = prev_prof[(py - 1).clamp(0, (h - 1) as isize) as usize];
        let p_next = prev_prof[(py + 1).clamp(0, (h - 1) as isize) as usize];
        let mut s_prev = 0i32;
        let mut s_next = 0i32;
        for k in 0..4 {
            let c = cur_prof[y][k];
            let lo0 = p0[k].min(p_prev[k]);
            let hi0 = p0[k].max(p_prev[k]);
            s_prev += if c < lo0 {
                lo0 - c
            } else if c > hi0 {
                c - hi0
            } else {
                0
            };
            let lo1 = p0[k].min(p_next[k]);
            let hi1 = p0[k].max(p_next[k]);
            s_next += if c < lo1 {
                lo1 - c
            } else if c > hi1 {
                c - hi1
            } else {
                0
            };
        }
        s_prev.min(s_next)
    };

    let mut subpel_sad: i64 = 0;
    let mut subpel_cnt: i64 = 0;
    for y in (y_lo..y_hi).step_by(2) {
        let py = y as isize - best_dy;
        if py >= 0 && (py as usize) < h {
            subpel_sad += subpel_prof_sad(y, best_dy) as i64;
            subpel_cnt += 1;
        }
    }
    let eff_best_sad = if subpel_cnt > 0 {
        best_sad.min(subpel_sad * ((y_hi - y_lo) as i64 / 2) / subpel_cnt)
    } else {
        best_sad
    };
    if best_dy == 0 || eff_best_sad * 100 > base_sad * 35 {
        return None;
    }

    // Find the longest contiguous vertical span where shifted row profiles match closely.
    let mut best_start = 0usize;
    let mut best_len = 0usize;
    let mut run_start = 0usize;
    let mut run_len = 0usize;
    let mut gap = 0usize;

    for y in 0..h {
        let py = y as isize - best_dy;
        let matches = if py >= 0 && (py as usize) < h {
            let d_shift = subpel_prof_sad(y, best_dy);
            let d_zero = profile_sad(&cur_prof[y], &prev_prof[y]);
            // Match if shifted error is small AND either it actually moved or is part of uniform spacing.
            d_shift <= 20 && (d_shift <= d_zero || d_zero <= 2)
        } else {
            false
        };
        if matches {
            if run_len == 0 {
                run_start = y;
            }
            run_len = (y - run_start) + 1;
            gap = 0;
            if run_len > best_len {
                best_len = run_len;
                best_start = run_start;
            }
        } else {
            gap += 1;
            if gap > 2 {
                run_len = 0;
                gap = 0;
            }
        }
    }

    if best_len < 64 {
        return None;
    }

    // Refine horizontal bounds in 16-pixel columns using approximate pixel match
    // (mean per-channel error <= 14 across sample rows, allowing up to 25% overlay rows).
    let stride = w * 4;
    let cols = w / 16;
    let mut sample_rows = Vec::with_capacity(12);
    let step_y = (best_len / 12).max(1);
    let mut sy = best_start;
    while sy < best_start + best_len && sample_rows.len() < 12 {
        sample_rows.push(sy);
        sy += step_y;
    }
    if sample_rows.is_empty() {
        return None;
    }

    let max_mismatches = sample_rows.len() / 4;
    let mut col_matches = vec![false; cols];
    #[allow(clippy::needless_range_loop)]
    for c in 0..cols {
        let x0 = c * 16;
        let mut mismatches = 0usize;
        for &y in &sample_rows {
            let py = (y as isize - best_dy) as usize;
            let py_prev = py.saturating_sub(1);
            let py_next = (py + 1).min(h - 1);
            let c_off = y * stride + x0 * 4;
            let p_off = py * stride + x0 * 4;
            let p_prev_off = py_prev * stride + x0 * 4;
            let p_next_off = py_next * stride + x0 * 4;
            // Sample 4 pixels across the 16-pixel column using subpixel vertical interval distance
            // so 0.1..0.9px fractional smooth-scrolling on high-contrast AA text still matches cleanly.
            let mut err_sum = 0u32;
            for px in (0..16).step_by(4) {
                let co = c_off + px * 4;
                let po = p_off + px * 4;
                let p0 = p_prev_off + px * 4;
                let p1 = p_next_off + px * 4;
                for ch in 0..3 {
                    let c = cur[co + ch];
                    let mid = prev[po + ch];
                    let lo = mid.min(prev[p0 + ch]).min(prev[p1 + ch]);
                    let hi = mid.max(prev[p0 + ch]).max(prev[p1 + ch]);
                    err_sum += if c < lo {
                        (lo - c) as u32
                    } else if c > hi {
                        (c - hi) as u32
                    } else {
                        0
                    };
                }
            }
            // 4 pixels * 3 channels = 12 channels; mean <= 14 -> sum <= 168.
            if err_sum > 168 {
                mismatches += 1;
                if mismatches > max_mismatches {
                    break;
                }
            }
        }
        col_matches[c] = mismatches <= max_mismatches;
    }

    let mut bx_start = 0usize;
    let mut bx_len = 0usize;
    let mut cx_start = 0usize;
    let mut cx_len = 0usize;
    for (c, &m) in col_matches.iter().enumerate() {
        if m {
            if cx_len == 0 {
                cx_start = c;
            }
            cx_len += 1;
            if cx_len > bx_len {
                bx_len = cx_len;
                bx_start = cx_start;
            }
        } else {
            cx_len = 0;
        }
    }

    let rect_x = bx_start * 16;
    let rect_w = bx_len * 16;
    if rect_w < 128 || rect_w * best_len < 64 * 64 * 6 {
        return None;
    }

    let src_y = (best_start as isize - best_dy) as usize;
    Some(CopyRectOp {
        dst_x: rect_x as u16,
        dst_y: best_start as u16,
        w: rect_w as u16,
        h: best_len as u16,
        src_x: rect_x as u16,
        src_y: src_y as u16,
    })
}

fn detect_vertical_scroll_band(
    prev: &[u8],
    cur: &[u8],
    w: usize,
    h: usize,
    x_start: usize,
    x_end: usize,
) -> Option<CopyRectOp> {
    let mut prev_hashes = Vec::with_capacity(h);
    let mut cur_hashes = Vec::with_capacity(h);
    let mut prev_map: HashMap<u64, usize> = HashMap::with_capacity(h);

    for y in 0..h {
        let (ph, p_unif) = hash_row_strip(prev, w, y, x_start, x_end);
        let (ch, c_unif) = hash_row_strip(cur, w, y, x_start, x_end);
        prev_hashes.push((ph, p_unif));
        cur_hashes.push((ch, c_unif));
        if !p_unif {
            prev_map.entry(ph).or_insert(y);
        }
    }

    let max_dy = (h / 2) as isize;
    let mut votes: HashMap<isize, usize> = HashMap::new();
    for y in 0..h {
        let (ch, c_unif) = cur_hashes[y];
        if c_unif || ch == prev_hashes[y].0 {
            continue;
        }
        if let Some(&py) = prev_map.get(&ch) {
            let dy = y as isize - py as isize;
            if dy != 0 && dy.abs() <= max_dy {
                *votes.entry(dy).or_insert(0) += 1;
            }
        }
    }

    let (best_dy, best_votes) = votes.into_iter().max_by_key(|&(_, v)| v)?;
    if best_votes < 24 {
        return None;
    }

    // Find the longest contiguous vertical run of rows matching `cur[y] == prev[y - best_dy]`
    // in the probed strip (allowing uniform background rows inside the scrolled viewport).
    let mut best_start = 0usize;
    let mut best_len = 0usize;
    let mut run_start = 0usize;
    let mut run_len = 0usize;
    let mut run_non_uniform = 0usize;
    let mut best_non_uniform = 0usize;

    for y in 0..h {
        let py = y as isize - best_dy;
        let matches = if py >= 0 && (py as usize) < h {
            let (ch, c_unif) = cur_hashes[y];
            let (ph, _) = prev_hashes[py as usize];
            ch == ph && (c_unif || ch != prev_hashes[y].0)
        } else {
            false
        };
        if matches {
            if run_len == 0 {
                run_start = y;
                run_non_uniform = 0;
            }
            run_len += 1;
            if !cur_hashes[y].1 {
                run_non_uniform += 1;
            }
            if run_len > best_len {
                best_len = run_len;
                best_start = run_start;
                best_non_uniform = run_non_uniform;
            }
        } else {
            run_len = 0;
        }
    }

    if best_len < 64 || best_non_uniform < 16 {
        return None;
    }

    // Refine horizontal bounds `[x_left, x_right)` in 16-pixel columns to exclude fixed sidebars/borders.
    // Allow up to 25% mismatched sample rows per column so small floating badges/overlays don't
    // reject the scroll rect (the dirty-tile pass automatically fixes any overlay tiles losslessly).
    let stride = w * 4;
    let cols = w / 16;
    let mut sample_rows = Vec::with_capacity(12);
    let step_y = (best_len / 12).max(1);
    let mut sy = best_start;
    while sy < best_start + best_len && sample_rows.len() < 12 {
        if !cur_hashes[sy].1 {
            sample_rows.push(sy);
        }
        sy += step_y;
    }
    if sample_rows.is_empty() {
        return None;
    }

    let max_mismatches = sample_rows.len() / 4;
    let mut col_matches = vec![false; cols];
    #[allow(clippy::needless_range_loop)]
    for c in 0..cols {
        let x0 = c * 16;
        let mut mismatches = 0usize;
        for &y in &sample_rows {
            let py = (y as isize - best_dy) as usize;
            let c_off = y * stride + x0 * 4;
            let p_off = py * stride + x0 * 4;
            if cur[c_off..c_off + 64] != prev[p_off..p_off + 64] {
                mismatches += 1;
                if mismatches > max_mismatches {
                    break;
                }
            }
        }
        col_matches[c] = mismatches <= max_mismatches;
    }

    // Find longest contiguous matching column span.
    let mut bx_start = 0usize;
    let mut bx_len = 0usize;
    let mut cx_start = 0usize;
    let mut cx_len = 0usize;
    for (c, &m) in col_matches.iter().enumerate() {
        if m {
            if cx_len == 0 {
                cx_start = c;
            }
            cx_len += 1;
            if cx_len > bx_len {
                bx_len = cx_len;
                bx_start = cx_start;
            }
        } else {
            cx_len = 0;
        }
    }

    let rect_x = bx_start * 16;
    let rect_w = bx_len * 16;
    if rect_w < 128 || rect_w * best_len < 64 * 64 * 6 {
        return None;
    }

    let src_y = (best_start as isize - best_dy) as usize;
    Some(CopyRectOp {
        dst_x: rect_x as u16,
        dst_y: best_start as u16,
        w: rect_w as u16,
        h: best_len as u16,
        src_x: rect_x as u16,
        src_y: src_y as u16,
    })
}

fn detect_horizontal_scroll(prev: &[u8], cur: &[u8], w: usize, h: usize) -> Option<CopyRectOp> {
    let y_start = h / 4;
    let y_end = (h * 3) / 4;

    let mut prev_hashes = Vec::with_capacity(w);
    let mut cur_hashes = Vec::with_capacity(w);
    let mut prev_map: HashMap<u64, usize> = HashMap::with_capacity(w);

    for x in 0..w {
        let (ph, p_unif) = hash_col_strip(prev, w, x, y_start, y_end);
        let (ch, c_unif) = hash_col_strip(cur, w, x, y_start, y_end);
        prev_hashes.push((ph, p_unif));
        cur_hashes.push((ch, c_unif));
        if !p_unif {
            prev_map.entry(ph).or_insert(x);
        }
    }

    let max_dx = (w / 2) as isize;
    let mut votes: HashMap<isize, usize> = HashMap::new();
    for x in 0..w {
        let (ch, c_unif) = cur_hashes[x];
        if c_unif || ch == prev_hashes[x].0 {
            continue;
        }
        if let Some(&px) = prev_map.get(&ch) {
            let dx = x as isize - px as isize;
            if dx != 0 && dx.abs() <= max_dx {
                *votes.entry(dx).or_insert(0) += 1;
            }
        }
    }

    let (best_dx, best_votes) = votes.into_iter().max_by_key(|&(_, v)| v)?;
    if best_votes < 24 {
        return None;
    }

    let mut best_start = 0usize;
    let mut best_len = 0usize;
    let mut run_start = 0usize;
    let mut run_len = 0usize;
    let mut run_non_uniform = 0usize;
    let mut best_non_uniform = 0usize;

    for x in 0..w {
        let px = x as isize - best_dx;
        let matches = if px >= 0 && (px as usize) < w {
            let (ch, c_unif) = cur_hashes[x];
            let (ph, _) = prev_hashes[px as usize];
            ch == ph && (c_unif || ch != prev_hashes[x].0)
        } else {
            false
        };
        if matches {
            if run_len == 0 {
                run_start = x;
                run_non_uniform = 0;
            }
            run_len += 1;
            if !cur_hashes[x].1 {
                run_non_uniform += 1;
            }
            if run_len > best_len {
                best_len = run_len;
                best_start = run_start;
                best_non_uniform = run_non_uniform;
            }
        } else {
            run_len = 0;
        }
    }

    if best_len < 64 || best_non_uniform < 16 {
        return None;
    }

    // Refine vertical bounds in 16-pixel rows.
    let stride = w * 4;
    let rows = h / 16;
    let mut sample_cols = Vec::with_capacity(12);
    let step_x = (best_len / 12).max(1);
    let mut sx = best_start;
    while sx < best_start + best_len && sample_cols.len() < 12 {
        if !cur_hashes[sx].1 {
            sample_cols.push(sx);
        }
        sx += step_x;
    }
    if sample_cols.is_empty() {
        return None;
    }

    let mut row_matches = vec![false; rows];
    #[allow(clippy::needless_range_loop)]
    for r in 0..rows {
        let y0 = r * 16;
        let mut ok = true;
        'outer: for dy in (0..16).step_by(4) {
            let y = y0 + dy;
            for &x in &sample_cols {
                let px = (x as isize - best_dx) as usize;
                let c_off = y * stride + x * 4;
                let p_off = y * stride + px * 4;
                if cur[c_off..c_off + 4] != prev[p_off..p_off + 4] {
                    ok = false;
                    break 'outer;
                }
            }
        }
        row_matches[r] = ok;
    }

    let mut by_start = 0usize;
    let mut by_len = 0usize;
    let mut cy_start = 0usize;
    let mut cy_len = 0usize;
    for (r, &m) in row_matches.iter().enumerate() {
        if m {
            if cy_len == 0 {
                cy_start = r;
            }
            cy_len += 1;
            if cy_len > by_len {
                by_len = cy_len;
                by_start = cy_start;
            }
        } else {
            cy_len = 0;
        }
    }

    let rect_y = by_start * 16;
    let rect_h = by_len * 16;
    if rect_h < 128 || best_len * rect_h < 64 * 64 * 6 {
        return None;
    }

    let src_x = (best_start as isize - best_dx) as usize;
    Some(CopyRectOp {
        dst_x: best_start as u16,
        dst_y: rect_y as u16,
        w: best_len as u16,
        h: rect_h as u16,
        src_x: src_x as u16,
        src_y: rect_y as u16,
    })
}

// ---------------------------------------------------------------------------
// SmartTileEncoder
// ---------------------------------------------------------------------------

/// Progressive fidelity state of a 64x64 tile currently displayed on the client.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum TileFidelity {
    #[default]
    Lossless,
    /// 2-endpoint 4-bit antialiased text ramp (`1 <= max_err <= 8`; already crisp, skips Stage-1 DCT).
    TextRamp,
    /// Full-resolution 1x1 DCT (`q` in `20..=95`).
    FullDct { q: u8, scc: bool },
    /// JPEG XL-style Spectral Progressive Pass-1 base (`zi = 0..SPECTRAL_SPLIT` at quality `q`),
    /// awaiting Pass-2 HF refinement (`zi = SPECTRAL_SPLIT..64`) in Stage 1 (`35 ms`).
    SpectralBase { q: u8, scc: bool },
    /// 2x2 downsampled Half-Res DCT.
    HalfDct { scc: bool },
    /// 4x4 downsampled Quarter-Res DCT.
    QuarterDct { scc: bool },
}

impl TileFidelity {
    #[inline]
    const fn is_lossy(self) -> bool {
        !matches!(self, Self::Lossless)
    }

    #[inline]
    const fn needs_stage1_dct(self) -> bool {
        match self {
            Self::Lossless | Self::TextRamp => false,
            Self::FullDct { q, .. } => q < 74,
            Self::SpectralBase { .. } | Self::HalfDct { .. } | Self::QuarterDct { .. } => true,
        }
    }

    #[inline]
    const fn is_scc_hint(self) -> bool {
        match self {
            Self::Lossless => false,
            Self::TextRamp => true,
            Self::FullDct { scc, .. }
            | Self::SpectralBase { scc, .. }
            | Self::HalfDct { scc }
            | Self::QuarterDct { scc } => scc,
        }
    }
}

/// Next progressive idle-refinement stage pending on a [`SmartTileEncoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefreshStage {
    /// Fast `35 ms` Stage-1 Full-Res `Q80` `MODE_DCT(_SCC)_INTER` de-blur pass for Half-Res,
    /// Quarter-Res, or low-Q (`Q < 74`) tiles.
    FastDct,
    /// `120 ms` Stage-2 bit-exact lossless residual/palette lock-in pass.
    Lossless,
}

/// Hierarchical 16-phase 4x4 Bayer spatial dispersion key (subdivided recursively across 8 bit
/// levels up to 256x256 tiles) so any prefix of progressive refresh tiles updates top, middle,
/// and bottom of the window uniformly instead of wiping top-to-bottom.
#[inline]
fn bayer_rank_2d(tx: usize, ty: usize) -> u32 {
    let mut bayer16 = 0u32;
    for lvl in 0..8usize {
        let bx = ((tx >> lvl) & 1) as u32;
        let by = ((ty >> lvl) & 1) as u32;
        let b2 = ((bx ^ by) << 1) | by;
        bayer16 |= b2 << ((7 - lvl) * 2);
    }
    (bayer16 << 16) | (((ty as u32) & 0xFF) << 8) | ((tx as u32) & 0xFF)
}

#[derive(Clone, Copy, Default)]
struct TileTrack {
    motion_streak: u8,
    last_change: Option<Instant>,
    fidelity: TileFidelity,
    /// Last converged local half-pel motion vector `(dx_h, dy_h)` for temporal/spatial GPU MV seeding.
    #[cfg(feature = "gpu-encoder")]
    last_mv_hpel: (i8, i8),
}

impl TileTrack {
    #[inline]
    const fn is_lossy(&self) -> bool {
        self.fidelity.is_lossy()
    }

    #[inline]
    const fn is_dct(&self) -> bool {
        matches!(
            self.fidelity,
            TileFidelity::FullDct { .. }
                | TileFidelity::SpectralBase { .. }
                | TileFidelity::HalfDct { .. }
                | TileFidelity::QuarterDct { .. }
        )
    }
}

/// Per tile (row-major, `cols` x `rows`), whether any of the `rects` `(x, y, w, h)` touches it.
fn damaged_tile_mask(
    rects: &[(u32, u32, u32, u32)],
    width: u32,
    height: u32,
    cols: usize,
    rows: usize,
) -> Vec<bool> {
    let mut mask = vec![false; cols * rows];
    for &(x, y, w, h) in rects {
        if w == 0 || h == 0 || x >= width || y >= height {
            continue;
        }
        let x1 = x.saturating_add(w).min(width);
        let y1 = y.saturating_add(h).min(height);
        let (tx0, tx1) = ((x / TILE_SIZE) as usize, ((x1 - 1) / TILE_SIZE) as usize);
        let (ty0, ty1) = ((y / TILE_SIZE) as usize, ((y1 - 1) / TILE_SIZE) as usize);
        for ty in ty0..=ty1 {
            mask[ty * cols + tx0..=ty * cols + tx1].fill(true);
        }
    }
    mask
}

/// Output of `SmartTileEncoder::encode` or `encode_lossless_refresh`.
pub struct SmartTilePacket {
    pub is_keyframe: bool,
    pub used_lossy: bool,
    pub had_copy_rect: bool,
    pub dirty_tiles: usize,
    pub payload: Vec<u8>,
}

/// Per-frame diagnostic counters from the VRAM encode path (for server debug logs).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct EncodeFrameStats {
    pub gpu_tiles: usize,
    pub extract_tiles: usize,
    pub partial_border_tiles: usize,
    pub settled_tiles: usize,
}

/// Resize a tightly-packed `BGRA` framebuffer from `(old_w, old_h)` to `(new_w, new_h)` while
/// preserving the 2D overlapping rectangle `(0..old_w.min(new_w), 0..old_h.min(new_h))` and
/// zero-filling any newly exposed right/bottom strips.
fn resize_bgra_preserve_overlap(
    old: &[u8],
    old_w: u32,
    old_h: u32,
    new_w: u32,
    new_h: u32,
) -> Vec<u8> {
    let expected_new = (new_w as usize) * (new_h as usize) * 4;
    let mut out = vec![0u8; expected_new];
    let expected_old = (old_w as usize) * (old_h as usize) * 4;
    if old_w == 0 || old_h == 0 || old.len() != expected_old {
        return out;
    }
    let copy_row_bytes = (old_w.min(new_w) as usize) * 4;
    let copy_h = old_h.min(new_h) as usize;
    let old_stride = (old_w as usize) * 4;
    let new_stride = (new_w as usize) * 4;
    for y in 0..copy_h {
        let src = y * old_stride;
        let dst = y * new_stride;
        out[dst..dst + copy_row_bytes].copy_from_slice(&old[src..src + copy_row_bytes]);
    }
    out
}

/// Remap per-tile tracking state across a resize that preserves `(0..old_w, 0..old_h)`.
/// Only tiles lying completely inside the previous bounds keep their prior tracking state;
/// edge/newly-exposed tiles reset to default so they are compared cleanly against `ref_bgra`.
fn remap_tiles_preserve_overlap(
    old: &[TileTrack],
    old_w: u32,
    old_h: u32,
    new_w: u32,
    new_h: u32,
) -> Vec<TileTrack> {
    let old_cols = old_w.div_ceil(TILE_SIZE) as usize;
    let old_rows = old_h.div_ceil(TILE_SIZE) as usize;
    let new_cols = new_w.div_ceil(TILE_SIZE) as usize;
    let new_rows = new_h.div_ceil(TILE_SIZE) as usize;
    let mut out = vec![TileTrack::default(); new_cols * new_rows];
    if old.len() != old_cols * old_rows {
        return out;
    }
    for ty in 0..new_rows {
        let y0 = (ty as u32) * TILE_SIZE;
        let th = (new_h - y0).min(TILE_SIZE);
        if ty >= old_rows || y0 + th > old_h {
            continue;
        }
        for tx in 0..new_cols {
            let x0 = (tx as u32) * TILE_SIZE;
            let tw = (new_w - x0).min(TILE_SIZE);
            if tx < old_cols && x0 + tw <= old_w {
                out[ty * new_cols + tx] = old[ty * old_cols + tx];
            }
        }
    }
    out
}

/// Cached full quantized 8x8 DCT blocks (`0..64`, packed `i16x2`) from Spectral Pass 1,
/// allowing Pass 2 (`MODE_FLAG_SPECTRAL_HF`) to emit `zi = SPECTRAL_SPLIT..64` with zero
/// extra forward DCT work on CPU or GPU.
struct EncoderSpectralTile {
    quality: u8,
    is_scc: bool,
    alpha_cb: i8,
    alpha_cr: i8,
    /// Packed `i16x2` quantized blocks (`(num_luma + 2 * num_chroma) * 32` `i32` words).
    q_words: Vec<i32>,
}

/// Emit Spectral Pass 2 (`MODE_FLAG_SPECTRAL_HF`) for a cached tile and reconstruct its
/// bit-exact full-DCT pixels (`zi = 0..64`) into `dst_bgra` at `(dst_x0, dst_y0)`.
#[allow(clippy::too_many_arguments)]
fn emit_and_reconstruct_spectral_hf_tile(
    state: &EncoderSpectralTile,
    tw: u32,
    th: u32,
    dst_bgra: &mut [u8],
    dst_w: u32,
    dst_x0: u32,
    dst_y0: u32,
    out: &mut Vec<u8>,
) {
    let mode = if state.is_scc {
        MODE_DCT_SCC_INTRA | MODE_FLAG_SPECTRAL_HF
    } else {
        MODE_DCT_INTRA | MODE_FLAG_SPECTRAL_HF
    };
    out.push(mode);

    let luma_bx = (tw as usize).div_ceil(8);
    let luma_by = (th as usize).div_ceil(8);
    let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
    let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
    let num_luma = luma_bx * luma_by;
    let num_chroma = chroma_bx * chroma_by;
    let luma_end = num_luma * 32;
    let cb_end = luma_end + num_chroma * 32;
    let cr_end = cb_end + num_chroma * 32;

    encode_plane_packed_spectral_hf(&state.q_words[..luma_end], luma_bx, luma_by, out);
    encode_plane_packed_spectral_hf(&state.q_words[luma_end..cb_end], chroma_bx, chroma_by, out);
    encode_plane_packed_spectral_hf(&state.q_words[cb_end..cr_end], chroma_bx, chroma_by, out);

    let luma_q = build_quant_table(&BASE_LUMA_QUANT, state.quality);
    let chroma_q = build_quant_table(&BASE_CHROMA_QUANT, state.quality);
    let mut recon_y = [0i32; 64 * 64];
    let mut recon_cb = [0i32; 32 * 32];
    let mut recon_cr = [0i32; 32 * 32];
    let apply_loop_filter = !state.is_scc;
    reconstruct_intra_plane_from_packed(
        &state.q_words[..luma_end],
        &mut recon_y,
        64,
        luma_bx,
        luma_by,
        &luma_q,
        apply_loop_filter,
    );
    reconstruct_intra_plane_from_packed(
        &state.q_words[luma_end..cb_end],
        &mut recon_cb,
        32,
        chroma_bx,
        chroma_by,
        &chroma_q,
        apply_loop_filter,
    );
    reconstruct_intra_plane_from_packed(
        &state.q_words[cb_end..cr_end],
        &mut recon_cr,
        32,
        chroma_bx,
        chroma_by,
        &chroma_q,
        apply_loop_filter,
    );
    if state.is_scc {
        ycbcr420_cfl_to_bgra_tile(
            &recon_y,
            &recon_cb,
            &recon_cr,
            None,
            state.alpha_cb,
            state.alpha_cr,
            dst_bgra,
            dst_w,
            dst_x0,
            dst_y0,
            tw,
            th,
        );
    } else {
        ycbcr420_to_bgra_tile(
            &recon_y, &recon_cb, &recon_cr, None, dst_bgra, dst_w, dst_x0, dst_y0, tw, th,
        );
    }
}

#[inline]
const fn is_cacheable_lossless_mode(mode: u8) -> bool {
    matches!(
        mode & 0x0F,
        MODE_LOSSLESS_RAW
            | MODE_LOSSLESS_XOR
            | MODE_LOSSLESS_RESIDUAL
            | MODE_PALETTE
            | MODE_INTRABC
    )
}

#[inline]
fn hash_tile64(tile: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &chunk in tile.as_chunks::<8>().0 {
        let v = u64::from_le_bytes(chunk);
        h = (h ^ v).wrapping_mul(0x1000_0000_01b3);
    }
    h
}

/// Deterministic 256-slot flat-slab ring-buffer Persistent Tile Cache (AV1 Golden-Frame / RDP
/// style), kept in 100% lockstep between encoder and decoder with zero extra wire messages.
#[derive(Default)]
struct TileRingCache {
    slots_slab: Vec<u8>,
    num_slots: usize,
    hashes: Vec<u64>,
    index: HashMap<u64, u16>,
    next_slot: usize,
}

impl TileRingCache {
    fn clear(&mut self) {
        self.slots_slab.clear();
        self.num_slots = 0;
        self.hashes.clear();
        self.index.clear();
        self.next_slot = 0;
    }

    fn copy_fb_tile64(fb: &[u8], fb_w: u32, x0: u32, y0: u32, dst: &mut [u8]) {
        let stride = fb_w as usize * 4;
        for py in 0..64usize {
            let src_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
            dst[py * 256..py * 256 + 256].copy_from_slice(&fb[src_off..src_off + 256]);
        }
    }

    #[inline]
    fn slot_slice(&self, slot: usize) -> Option<&[u8]> {
        if slot >= self.num_slots {
            return None;
        }
        let off = slot * 16384;
        self.slots_slab.get(off..off + 16384)
    }

    fn lookup_tile64(&self, tile: &[u8]) -> Option<u16> {
        if self.index.is_empty() || tile.len() != 16384 {
            return None;
        }
        let h = hash_tile64(tile);
        let &slot = self.index.get(&h)?;
        if self.slot_slice(slot as usize) == Some(tile) {
            Some(slot)
        } else {
            None
        }
    }

    fn lookup_fb(
        &self,
        fb: &[u8],
        fb_w: u32,
        x0: u32,
        y0: u32,
        scratch: &mut [u8; 16384],
    ) -> Option<u16> {
        if self.index.is_empty() {
            return None;
        }
        Self::copy_fb_tile64(fb, fb_w, x0, y0, scratch);
        self.lookup_tile64(scratch)
    }

    fn insert_tile64(&mut self, tile: &[u8], track_index: bool) {
        debug_assert_eq!(tile.len(), 16384);
        let slot = self.next_slot;
        self.next_slot = (self.next_slot + 1) % TILE_CACHE_SLOTS;
        let off = slot * 16384;
        if slot < self.num_slots {
            if track_index {
                let old_h = self.hashes[slot];
                if self.index.get(&old_h) == Some(&(slot as u16)) {
                    self.index.remove(&old_h);
                }
            }
            self.slots_slab[off..off + 16384].copy_from_slice(tile);
            if track_index {
                let h = hash_tile64(tile);
                self.hashes[slot] = h;
                self.index.insert(h, slot as u16);
            }
        } else {
            self.slots_slab.extend_from_slice(tile);
            self.num_slots += 1;
            if track_index {
                let h = hash_tile64(tile);
                self.hashes.push(h);
                self.index.insert(h, slot as u16);
            }
        }
    }

    fn insert_fb(&mut self, fb: &[u8], fb_w: u32, x0: u32, y0: u32, track_index: bool) {
        let mut buf = [0u8; 16384];
        Self::copy_fb_tile64(fb, fb_w, x0, y0, &mut buf);
        self.insert_tile64(&buf, track_index);
    }

    fn copy_slot_to_fb(&self, slot: u16, fb: &mut [u8], fb_w: u32, x0: u32, y0: u32) -> Result<()> {
        let Some(tile) = self.slot_slice(slot as usize) else {
            bail!(
                "SmartTile cache slot {slot} out of bounds (len {})",
                self.num_slots
            );
        };
        let stride = fb_w as usize * 4;
        for py in 0..64usize {
            let dst_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
            fb[dst_off..dst_off + 256].copy_from_slice(&tile[py * 256..py * 256 + 256]);
        }
        Ok(())
    }
}

/// Per-window adaptive `SmartTile` encoder.
#[derive(Default)]
pub struct SmartTileEncoder {
    width: u32,
    height: u32,
    /// Bit-exact reconstructed reference framebuffer matching the client decoder (empty when `vram_resident`).
    ref_bgra: Vec<u8>,
    /// Reusable snapshot of `ref_bgra` before the current frame, used only when a frame MV is active.
    prev_ref_bgra: Vec<u8>,
    /// Most recent lossless source framebuffer (used for automatic idle lossless refinement when CPU-resident).
    source_bgra: Vec<u8>,
    /// Persistent VRAM buffers when encoding zero-copy GPU `Dmabuf` textures.
    #[cfg(feature = "gpu-encoder")]
    vram_state: Option<Box<vram::VramWindowState>>,
    /// True when `ref_bgra` and `source_bgra` reside in `vram_state` on the GPU rather than CPU RAM.
    vram_resident: bool,
    tiles: Vec<TileTrack>,
    scratch_packet: Vec<u8>,
    /// Hysteresis latch for 2x2 half-res mode on HiDPI (enter under congestion/full-screen video,
    /// exit when uncongested so normal scrolling stays sharp at full resolution).
    in_half_res: bool,
    /// Hysteresis latch for 4x4 quarter-res congestion mode (enter <= 28, exit >= 40)
    /// to prevent oscillating across the quarter-res <-> half-res bandwidth cliff.
    in_quarter_res: bool,
    /// Consecutive full-screen (>= 80% dirty) frames with no scroll detected;
    /// throttles scroll probing to 1-in-8 frames during full-screen video playback.
    no_scroll_streak: u8,
    /// Consecutive non-scroll full-screen (`>= 50%` dirty) motion frames within `MOTION_WINDOW`;
    /// prevents one-shot UI tab switches at `57..=68` from dropping immediately into Half-Res blur.
    full_screen_video_streak: u8,
    /// Timestamp of the last non-scroll full-screen motion frame.
    last_full_screen_motion: Option<Instant>,
    /// Adaptive compressed bytes-per-tile estimate for VRAM Stage-1 DCT batches (`0` = uninitialized).
    #[cfg(feature = "gpu-encoder")]
    vram_stage1_bytes_per_tile: usize,
    /// Timestamp of the last window dimension change, used to detect active drag-resizing.
    last_resize: Option<Instant>,
    /// True while the client compositor reports `xdg_toplevel::State::Resizing` (interactive drag).
    resizing: bool,
    /// Sparse cache of Pass-1 quantized blocks for tiles in `TileFidelity::SpectralBase`.
    spectral_pending: HashMap<usize, EncoderSpectralTile>,
    /// Deterministic 512-slot Persistent Tile Cache kept in lockstep with `SmartTileDecoder`.
    tile_cache: Box<TileRingCache>,
    /// Diagnostic counters from the most recent VRAM encode pass.
    last_stats: EncodeFrameStats,
    /// Optional deterministic clock for unit tests so unoptimized debug runs never expire
    /// `MOTION_WINDOW` / `FULL_SCREEN_VIDEO_WINDOW` / `SETTLED_REFINE_DELAY` under CPU load.
    #[cfg(test)]
    test_clock: Option<Instant>,
}

impl SmartTileEncoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Diagnostic counters recorded by the most recent VRAM encode call.
    pub fn last_frame_stats(&self) -> EncodeFrameStats {
        self.last_stats
    }

    #[inline]
    fn now(&self) -> Instant {
        #[cfg(test)]
        if let Some(t) = self.test_clock {
            return t;
        }
        Instant::now()
    }

    #[cfg(test)]
    fn enable_test_clock(&mut self) {
        self.test_clock = Some(Instant::now());
    }

    #[cfg(test)]
    fn advance_test_clock(&mut self, delta: Duration) {
        let base = self.test_clock.unwrap_or_else(Instant::now);
        self.test_clock = Some(base + delta);
    }

    /// Update whether the client is actively performing an interactive resize drag.
    pub fn set_resizing(&mut self, resizing: bool) {
        self.resizing = resizing;
    }

    /// Returns the next progressive refinement stage pending on this window (`Some(RefreshStage::FastDct)`
    /// for 35 ms Full-Res Q80 de-blur, `Some(RefreshStage::Lossless)` for 120 ms lossless lock-in,
    /// or `None` when every tile is already 100% lossless).
    pub fn pending_refresh_stage(&self) -> Option<RefreshStage> {
        let mut any_lossy = false;
        for t in &self.tiles {
            if t.fidelity.needs_stage1_dct() {
                return Some(RefreshStage::FastDct);
            }
            if t.fidelity.is_lossy() {
                any_lossy = true;
            }
        }
        if any_lossy {
            Some(RefreshStage::Lossless)
        } else {
            None
        }
    }

    /// Returns `true` if any tile is currently displaying non-lossless pixels and awaits idle refresh.
    pub fn has_pending_lossless_refresh(&self) -> bool {
        self.pending_refresh_stage().is_some()
    }

    /// Lossy tiles left unchanged for at least `SETTLED_REFINE_DELAY`, eligible for refinement
    /// inside a regular frame while other regions (e.g. a playing video) stay active.
    /// Returns `(stage1_fast_dct, stage2_lossless)` ordered SCC-first in hierarchical Bayer order:
    /// small settled sets (`<= limit`) go straight to lossless; large settled sets run fast
    /// Full-Res DCT de-blurring (at packet quality) on up to `SETTLED_STAGE1_MAX_TILES` tiles
    /// alongside lossless lock-in.
    fn settled_refine_candidates(
        tiles: &[TileTrack],
        cols: usize,
        rows: usize,
        quality: u8,
        now: Instant,
    ) -> (Vec<(usize, usize, usize)>, Vec<(usize, usize, usize)>) {
        let lossless_limit = if quality <= 40 {
            8
        } else {
            SETTLED_REFINE_MAX_TILES
        };
        let mut all_settled: Vec<(bool, u32, bool, usize, usize, usize)> = Vec::new();
        for ty in 0..rows {
            for tx in 0..cols {
                let tidx = ty * cols + tx;
                let t = &tiles[tidx];
                if !t.is_lossy() {
                    continue;
                }
                let settled = t
                    .last_change
                    .is_none_or(|lc| now.duration_since(lc) >= SETTLED_REFINE_DELAY);
                if settled {
                    all_settled.push((
                        !t.fidelity.is_scc_hint(),
                        bayer_rank_2d(tx, ty),
                        t.fidelity.needs_stage1_dct(),
                        tx,
                        ty,
                        tidx,
                    ));
                }
            }
        }
        all_settled.sort_unstable_by_key(|&(non_scc, rank, ..)| (non_scc, rank));
        if all_settled.len() <= lossless_limit {
            let lossless = all_settled
                .into_iter()
                .map(|(_, _, _, tx, ty, tidx)| (tx, ty, tidx))
                .collect();
            return (Vec::new(), lossless);
        }
        let mut stage1 = Vec::new();
        let mut lossless = Vec::new();
        for (_, _, _, tx, ty, tidx) in all_settled {
            let needs_inframe_s1 = matches!(
                tiles[tidx].fidelity,
                TileFidelity::HalfDct { .. } | TileFidelity::QuarterDct { .. }
            );
            if needs_inframe_s1 && stage1.len() < SETTLED_STAGE1_MAX_TILES {
                stage1.push((tx, ty, tidx));
            } else if lossless.len() < lossless_limit {
                lossless.push((tx, ty, tidx));
            }
            if stage1.len() >= SETTLED_STAGE1_MAX_TILES && lossless.len() >= lossless_limit {
                break;
            }
        }
        (stage1, lossless)
    }

    /// Rewrite the `u32` tile count in `scratch_packet` (located after any frame MV).
    fn patch_tile_count(&mut self, count: usize) {
        let mut off = 4;
        if (self.scratch_packet[1] & FLAG_FRAME_MV) != 0 {
            off += 4;
        }
        self.scratch_packet[off..off + 4].copy_from_slice(&(count as u32).to_le_bytes());
    }

    /// Encode a new `BGRA` frame at the given DCT quality (`1..=100`).
    pub fn encode(&mut self, width: u32, height: u32, bgra: &[u8], quality: u8) -> SmartTilePacket {
        self.encode_with_damage(width, height, bgra, quality, None)
    }

    /// Like [`Self::encode`], given which pixels changed since the previous frame passed to this
    /// encoder: `damage` rectangles `(x, y, w, h)`, or `None` for anywhere. Tiles outside the
    /// damage are taken as unchanged without comparing them, so damage that misses a change
    /// leaves the client showing stale pixels until the tile is damaged again.
    pub fn encode_with_damage(
        &mut self,
        width: u32,
        height: u32,
        bgra: &[u8],
        quality: u8,
        damage: Option<&[(u32, u32, u32, u32)]>,
    ) -> SmartTilePacket {
        let expected_len = (width as usize) * (height as usize) * 4;
        assert_eq!(bgra.len(), expected_len, "BGRA buffer size mismatch");

        let cols = width.div_ceil(TILE_SIZE) as usize;
        let rows = height.div_ceil(TILE_SIZE) as usize;
        let total_tiles = cols * rows;
        let now = self.now();

        #[cfg(feature = "gpu-encoder")]
        if self.vram_resident && width == self.width && height == self.height {
            if let Some(vs) = self.vram_state.as_ref() {
                if let Some(dl_ref) = vs.download_ref_bgra() {
                    self.ref_bgra = dl_ref;
                }
                if self.has_pending_lossless_refresh() {
                    if let Some(dl_cur) = vs.download_cur_bgra() {
                        self.source_bgra = dl_cur;
                    }
                }
            }
            self.vram_resident = false;
            self.vram_state = None;
        }

        let old_w = self.width;
        let old_h = self.height;
        let is_resize = old_w != 0 && old_h != 0 && (width != old_w || height != old_h);
        let rapid_resize = is_resize
            && self
                .last_resize
                .is_some_and(|t| now.duration_since(t) <= RESIZE_LOSSY_WINDOW);
        if is_resize {
            self.last_resize = Some(now);
        }

        let is_keyframe = width != old_w
            || height != old_h
            || self.ref_bgra.len() != expected_len
            || self.tiles.len() != total_tiles;

        let quality = quality.clamp(20, 95);
        let lossy_keyframe = is_keyframe
            && is_resize
            && (self.resizing || rapid_resize || quality <= RESIZE_CONGESTED_QUALITY);

        let old_expected_len = (old_w as usize) * (old_h as usize) * 4;
        let preserve_overlap =
            is_resize && !self.vram_resident && self.ref_bgra.len() == old_expected_len;

        if is_keyframe {
            self.width = width;
            self.height = height;
            self.vram_resident = false;
            #[cfg(feature = "gpu-encoder")]
            {
                self.vram_state = None;
            }
            if preserve_overlap {
                self.ref_bgra =
                    resize_bgra_preserve_overlap(&self.ref_bgra, old_w, old_h, width, height);
                if self.source_bgra.len() == old_expected_len {
                    self.source_bgra = resize_bgra_preserve_overlap(
                        &self.source_bgra,
                        old_w,
                        old_h,
                        width,
                        height,
                    );
                } else {
                    self.source_bgra.clear();
                }
                self.tiles = remap_tiles_preserve_overlap(&self.tiles, old_w, old_h, width, height);
            } else {
                self.ref_bgra.resize(expected_len, 0);
                self.source_bgra.clear();
                self.tiles.clear();
                self.tiles.resize(total_tiles, TileTrack::default());
                self.tile_cache.clear();
            }
            self.prev_ref_bgra.clear();
            if !lossy_keyframe {
                self.in_half_res = false;
                self.in_quarter_res = false;
            }
            self.no_scroll_streak = 0;
            self.full_screen_video_streak = 0;
            self.last_full_screen_motion = None;
            self.spectral_pending.clear();
        }
        #[cfg(feature = "gpu-encoder")]
        {
            self.vram_stage1_bytes_per_tile = 0;
        }

        // 1. Identify dirty 64x64 tiles and update per-tile motion streaks.
        let source_valid =
            (!is_keyframe || preserve_overlap) && self.source_bgra.len() == expected_len;
        let damaged = damage
            .filter(|_| !is_keyframe)
            .map(|rects| damaged_tile_mask(rects, width, height, cols, rows));
        let force_all_dirty = is_keyframe && !preserve_overlap;
        let mut dirty_tiles = Vec::new();
        let mut tile_strong = vec![false; total_tiles];
        for ty in 0..rows {
            let y0 = (ty as u32) * TILE_SIZE;
            let th = (height - y0).min(TILE_SIZE);
            for tx in 0..cols {
                let x0 = (tx as u32) * TILE_SIZE;
                let tw = (width - x0).min(TILE_SIZE);
                let tidx = ty * cols + tx;

                // A lossy tile's reference holds a DCT approximation that never equals the source,
                // so compare it against the last lossless source frame instead; otherwise it would be
                // re-encoded (lossy) on every frame for as long as anything else keeps changing.
                let cmp_base = if source_valid && self.tiles[tidx].is_lossy() {
                    &self.source_bgra
                } else {
                    &self.ref_bgra
                };
                let maybe_changed = damaged.as_ref().is_none_or(|mask| mask[tidx]);
                let dirty = force_all_dirty
                    || (maybe_changed && !tile_equals(cmp_base, bgra, width, x0, y0, tw, th));
                if dirty {
                    let strong = is_keyframe
                        || !source_valid
                        || tile_has_strong_motion(&self.source_bgra, bgra, width, x0, y0, tw, th);
                    tile_strong[tidx] = strong;
                    let tr = &mut self.tiles[tidx];
                    if is_keyframe {
                        tr.motion_streak = 0;
                    } else if !strong && !tr.is_dct() && tr.motion_streak < MOTION_STREAK_THRESHOLD
                    {
                        // Subtle +/-1..5 change on a static/UI tile (e.g. YouTube ambient glow):
                        // do not escalate into continuous video motion streak. Active video tiles
                        // keep their streak across dark/slow scenes so they never explode into
                        // expensive lossless tiles mid-video.
                        tr.motion_streak = 1;
                    } else if let Some(prev_t) = tr.last_change {
                        if now.duration_since(prev_t) <= MOTION_WINDOW {
                            tr.motion_streak = tr.motion_streak.saturating_add(1);
                        } else {
                            tr.motion_streak = 1;
                        }
                    } else {
                        tr.motion_streak = 1;
                    }
                    tr.last_change = Some(now);
                    dirty_tiles.push((tx, ty, x0, y0, tw, th, tidx));
                } else if let Some(prev_t) = self.tiles[tidx].last_change {
                    if now.duration_since(prev_t) > MOTION_WINDOW {
                        self.tiles[tidx].motion_streak = 0;
                    }
                }
            }
        }

        // 2. Detect dominant scroll motion vector `(mv_dx, mv_dy)` for per-tile motion compensation.
        //    Unlike global CopyRect, each tile independently tests `(mv_dx, mv_dy)` against an
        //    unmodified snapshot of the previous reference frame, so stationary UI can never be
        //    pulled along while scrolled tiles get 0-byte lossless MV-Skip or small MV-Inter residuals.
        let can_scroll = !is_keyframe && dirty_tiles.len() >= 12;
        if !can_scroll {
            self.no_scroll_streak = 0;
        }
        let should_probe_scroll =
            can_scroll && (self.no_scroll_streak < 3 || self.no_scroll_streak >= 10);

        let frame_mv: Option<(i16, i16)> = if should_probe_scroll {
            detect_scroll_copy_rect(&self.ref_bgra, bgra, width, height).and_then(|op| {
                let dx = op.dst_x as i32 - op.src_x as i32;
                let dy = op.dst_y as i32 - op.src_y as i32;
                if (dx != 0 || dy != 0)
                    && dx >= i16::MIN as i32
                    && dx <= i16::MAX as i32
                    && dy >= i16::MIN as i32
                    && dy <= i16::MAX as i32
                {
                    Some((dx as i16, dy as i16))
                } else {
                    None
                }
            })
        } else {
            None
        };
        if frame_mv.is_some() {
            self.no_scroll_streak = 0;
        } else if can_scroll {
            self.no_scroll_streak = if self.no_scroll_streak >= 10 {
                3
            } else {
                self.no_scroll_streak + 1
            };
        }
        // Count active video tiles (used to distinguish single-frame bursts from continuous video).
        let active_video_count = if !is_keyframe {
            dirty_tiles
                .iter()
                .filter(|&&(_, _, _, _, _, _, tidx)| {
                    self.tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD
                })
                .count()
        } else {
            0
        };
        // Large motion/scroll/video updates immediately enter fast progressive lossy mode.
        let massive_motion = !is_keyframe && dirty_tiles.len() >= (total_tiles / 12).clamp(12, 48);
        let is_single_frame_burst = active_video_count < 16;
        // Cap single-frame burst DCT quality at Q64 when >= 120 tiles change at once
        // (e.g. scrolling a fully lossless photo page or starting a large video after idle)
        // so Frame 1 is ~2.5x smaller and never starves priority-100 audio; idle refinement
        // restores bit-exact lossless 35-120ms later once motion stops. Never cap sustained
        // video frames, or large HiDPI videos get permanently forced into Half-Res at Q64.
        let quality = if massive_motion && dirty_tiles.len() >= 120 && is_single_frame_burst {
            quality.min(64)
        } else {
            quality
        };
        let enable_local_mv = !is_keyframe && frame_mv.is_none() && massive_motion;
        let is_hidpi = width >= 1600 || height >= 1000;
        let full_screen_video =
            !is_keyframe && frame_mv.is_none() && dirty_tiles.len() * 2 >= total_tiles;
        if full_screen_video {
            if self
                .last_full_screen_motion
                .is_some_and(|t| now.duration_since(t) <= FULL_SCREEN_VIDEO_WINDOW)
            {
                self.full_screen_video_streak = self.full_screen_video_streak.saturating_add(1);
            } else {
                self.full_screen_video_streak = 1;
            }
            self.last_full_screen_motion = Some(now);
        } else {
            self.full_screen_video_streak = 0;
        }
        let allow_scaled_dct = massive_motion || lossy_keyframe;
        let sustained_full_screen_lossy = lossy_keyframe
            || (full_screen_video && (self.resizing || self.full_screen_video_streak >= 2));

        // Congestion-driven half-res (with 2-frame motion hysteresis): keep uncongested scrolling
        // and one-shot UI tab/page switches at crisp full-res, and drop to half-res on sustained
        // full-screen HiDPI video (>= 2 frames) when congested (`quality <= 68`), active resizes,
        // or moderate congestion (`quality <= 56`). Allow exiting back to full-res at `quality >= 74`
        // once bandwidth headroom returns even while full-screen video continues playing.
        if !is_hidpi || !allow_scaled_dct {
            self.in_half_res = false;
        } else if quality <= 56 || (sustained_full_screen_lossy && quality <= 68) {
            self.in_half_res = true;
        } else if (quality >= 74 && !self.resizing && !lossy_keyframe)
            || (quality >= 68 && !sustained_full_screen_lossy)
        {
            self.in_half_res = false;
        }
        let prefer_half_res = self.in_half_res;

        // Under sustained Wi-Fi congestion on large HiDPI video/motion/resize frames, drop to 4x4 quarter-res
        // DCT (6 blocks per 64x64 tile) with hysteresis (enter <= 28, exit >= 40) so we don't
        // oscillate across the quarter-res <-> half-res bandwidth cliff every few frames.
        if !is_hidpi || !allow_scaled_dct {
            self.in_quarter_res = false;
        } else if quality <= 28 {
            self.in_quarter_res = true;
        } else if quality >= 40 {
            self.in_quarter_res = false;
        }
        let prefer_quarter_res = self.in_quarter_res;
        let luma_q = build_quant_table(&BASE_LUMA_QUANT, quality);
        let chroma_q = build_quant_table(&BASE_CHROMA_QUANT, quality);

        let dirty_tile_count = dirty_tiles.len();
        for &(_, _, _, _, _, _, tidx) in &dirty_tiles {
            self.spectral_pending.remove(&tidx);
        }
        let allow_spectral =
            is_single_frame_burst && quality < 82 && dirty_tile_count >= SPECTRAL_BURST_MIN_TILES;
        let allow_aq = !is_keyframe
            && !prefer_half_res
            && !prefer_quarter_res
            && quality < 82
            && dirty_tile_count >= SPECTRAL_BURST_MIN_TILES;
        let allow_chroma_444 =
            quality >= 85 && !is_keyframe && !prefer_half_res && !prefer_quarter_res;
        let has_active_video_tiles = !is_keyframe
            && dirty_tiles.iter().any(|&(_, _, _, _, _, _, tidx)| {
                self.tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD
            });
        let allow_single_frame_scaled = full_screen_video && !has_active_video_tiles;
        // Once a video region is actively streaming (`has_active_video_tiles`), do NOT let
        // `massive_motion` pull single-frame static UI updates outside the video into lossy DCT.
        let allow_single_frame_lossy = massive_motion && !has_active_video_tiles;
        self.scratch_packet.clear();
        self.scratch_packet.push(PACKET_VERSION);
        let mut flags = 0u8;
        if is_keyframe {
            flags |= FLAG_KEYFRAME;
        }
        if preserve_overlap {
            flags |= FLAG_RESIZE_OVERLAP;
        }
        if frame_mv.is_some() {
            flags |= FLAG_FRAME_MV;
        }
        if allow_aq {
            flags |= FLAG_TILE_AQ;
        }
        if allow_chroma_444 {
            flags |= FLAG_CHROMA_444;
        }
        self.scratch_packet.push(flags);
        self.scratch_packet.push(quality);
        self.scratch_packet.push(0); // 0 copy rects
        if let Some((mv_dx, mv_dy)) = frame_mv {
            self.scratch_packet.extend_from_slice(&mv_dx.to_le_bytes());
            self.scratch_packet.extend_from_slice(&mv_dy.to_le_bytes());
        }
        self.scratch_packet
            .extend_from_slice(&(dirty_tile_count as u32).to_le_bytes());

        let need_prev_ref = frame_mv.is_some() || enable_local_mv;
        if need_prev_ref {
            self.prev_ref_bgra.resize(expected_len, 0);
            self.prev_ref_bgra.copy_from_slice(&self.ref_bgra);
        }

        // Check Persistent Tile Cache (AV1 Golden-Frame) before encoding: restores previously
        // seen lossless 64x64 tiles (e.g. tab switch back, closed popup/menu) in 7 bytes!
        #[cfg(feature = "gpu-encoder")]
        let mut any_cache_hit = false;
        if !is_keyframe
            && !prefer_half_res
            && !prefer_quarter_res
            && !self.tile_cache.index.is_empty()
        {
            let mut cache_scratch = [0u8; 16384];
            let mut remaining = Vec::with_capacity(dirty_tiles.len());
            for item in dirty_tiles {
                let (tx, ty, x0, y0, tw, th, tidx) = item;
                if tw == TILE_SIZE
                    && th == TILE_SIZE
                    && self.tiles[tidx].motion_streak < MOTION_STREAK_THRESHOLD
                {
                    if let Some(slot) =
                        self.tile_cache
                            .lookup_fb(bgra, width, x0, y0, &mut cache_scratch)
                    {
                        self.scratch_packet
                            .extend_from_slice(&(tx as u16).to_le_bytes());
                        self.scratch_packet
                            .extend_from_slice(&(ty as u16).to_le_bytes());
                        self.scratch_packet.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                        self.scratch_packet.extend_from_slice(&slot.to_le_bytes());
                        let _ = self.tile_cache.copy_slot_to_fb(
                            slot,
                            &mut self.ref_bgra,
                            width,
                            x0,
                            y0,
                        );
                        self.tiles[tidx].fidelity = TileFidelity::Lossless;
                        self.tiles[tidx].motion_streak = 0;
                        #[cfg(feature = "gpu-encoder")]
                        {
                            any_cache_hit = true;
                        }
                        continue;
                    }
                }
                remaining.push(item);
            }
            dirty_tiles = remaining;
        }

        let num_workers = if dirty_tiles.len() >= 48 && rows >= 4 {
            std::thread::available_parallelism()
                .map(|n| n.get().min(4))
                .unwrap_or(1)
        } else {
            1
        };

        let resize_active = self.resizing;
        let prev_src_full: Option<&[u8]> = if source_valid {
            Some(self.source_bgra.as_slice())
        } else {
            None
        };
        #[cfg(not(feature = "gpu-encoder"))]
        let gpu_encoded: Option<(bool, bool, RowColorCache, Vec<(u32, u32)>)> = None;
        #[cfg(feature = "gpu-encoder")]
        let gpu_encoded = if use_gpu()
            && !is_keyframe
            && !any_cache_hit
            && !allow_spectral
            && !allow_aq
            && !allow_chroma_444
            && !prefer_half_res
            && !prefer_quarter_res
            && dirty_tiles.len() >= gpu::GPU_MIN_BATCH_TILES
        {
            let prev_ref_buf = &mut self.prev_ref_bgra;
            gpu::global_gpu_engine().and_then(|engine| {
                encode_tiles_with_gpu(
                    engine,
                    &mut self.ref_bgra,
                    prev_ref_buf,
                    frame_mv.is_some() || enable_local_mv,
                    prev_src_full,
                    bgra,
                    &mut self.tiles,
                    width,
                    height,
                    &dirty_tiles,
                    quality,
                    resize_active,
                    allow_single_frame_lossy,
                    frame_mv,
                    &luma_q,
                    &chroma_q,
                    &mut self.scratch_packet,
                    || {},
                )
            })
        } else {
            None
        };

        #[cfg(feature = "gpu-encoder")]
        let gpu_batch_window = !is_keyframe
            && !allow_spectral
            && !allow_aq
            && !allow_chroma_444
            && !prefer_half_res
            && !prefer_quarter_res
            && dirty_tiles.len() >= gpu::GPU_MIN_BATCH_TILES;
        #[cfg(not(feature = "gpu-encoder"))]
        let gpu_batch_window = false;
        let allow_var_tx = !prefer_half_res && !prefer_quarter_res && !allow_chroma_444;
        let allow_inter_var_tx = allow_var_tx && !gpu_batch_window;
        let (mut used_lossy, used_local_mv, mut tail_row_cache) =
            if let Some((g_lossy, g_lmv, g_row_cache, g_cached_tiles)) = gpu_encoded {
                for (cx0, cy0) in g_cached_tiles {
                    self.tile_cache
                        .insert_fb(&self.ref_bgra, width, cx0, cy0, true);
                }
                (g_lossy, g_lmv, g_row_cache)
            } else {
                let prev_ref_slice: Option<&[u8]> = if need_prev_ref {
                    Some(self.prev_ref_bgra.as_slice())
                } else {
                    None
                };
                if num_workers > 1 {
                    // Partition dirty tiles by horizontal tile-row bands so each worker owns
                    // a disjoint mutable slice of `self.ref_bgra` and `self.tiles` with zero locks.
                    let rows_per_band = rows.div_ceil(num_workers);
                    let stride = width as usize * 4;
                    let mut band_tiles: Vec<Vec<(usize, usize, u32, u32, u32, u32, usize)>> =
                        vec![Vec::new(); num_workers];
                    for item in dirty_tiles {
                        let band = (item.1 / rows_per_band).min(num_workers - 1);
                        band_tiles[band].push(item);
                    }

                    let mut ref_rem = self.ref_bgra.as_mut_slice();
                    let mut tile_rem = self.tiles.as_mut_slice();
                    let mut band_slices = Vec::with_capacity(num_workers);
                    let mut start_row = 0usize;
                    #[allow(clippy::needless_range_loop)]
                    for band_idx in 0..num_workers {
                        if start_row >= rows {
                            break;
                        }
                        let end_row = ((band_idx + 1) * rows_per_band).min(rows);
                        let y_offset = ((start_row as u32) * TILE_SIZE).min(height);
                        let y_end = ((end_row as u32) * TILE_SIZE).min(height);
                        let px_rows = (y_end - y_offset) as usize;
                        let byte_len = px_rows * stride;
                        let (ref_chunk, next_ref) = ref_rem.split_at_mut(byte_len);
                        ref_rem = next_ref;

                        let tile_len = (end_row - start_row) * cols;
                        let (tile_chunk, next_tiles) = tile_rem.split_at_mut(tile_len);
                        tile_rem = next_tiles;

                        let cur_start_byte = (y_offset as usize) * stride;
                        let cur_chunk = &bgra[cur_start_byte..cur_start_byte + byte_len];
                        let prev_src_chunk =
                            prev_src_full.map(|s| &s[cur_start_byte..cur_start_byte + byte_len]);
                        band_slices.push((
                            ref_chunk,
                            cur_chunk,
                            prev_src_chunk,
                            tile_chunk,
                            y_offset,
                            start_row * cols,
                            std::mem::take(&mut band_tiles[band_idx]),
                        ));
                        start_row = end_row;
                    }

                    let test_overrides = snapshot_test_overrides();
                    let mut band_outputs: Vec<(
                        Vec<u8>,
                        bool,
                        bool,
                        RowColorCache,
                        Vec<(usize, EncoderSpectralTile)>,
                        Vec<(u32, u32)>,
                    )> = Vec::with_capacity(num_workers);
                    std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(num_workers);
                        for (
                            ref_chunk,
                            cur_chunk,
                            prev_src_chunk,
                            tile_chunk,
                            y_offset,
                            tidx_offset,
                            items,
                        ) in band_slices
                        {
                            handles.push(s.spawn(move || {
                                apply_test_overrides(test_overrides);
                                let mut out = Vec::with_capacity(items.len() * 512);
                                let mut local_lossy = false;
                                let mut local_mv_used = false;
                                let mut row_cache = RowColorCache::new();
                                let mut intrabc = Box::new(IntraBcHashTable::new());
                                let mut spectral_out = Vec::new();
                                let mut cache_out = Vec::new();
                                encode_tile_batch(
                                    ref_chunk,
                                    prev_ref_slice,
                                    prev_src_chunk,
                                    cur_chunk,
                                    tile_chunk,
                                    width,
                                    height,
                                    y_offset,
                                    tidx_offset,
                                    &items,
                                    is_keyframe,
                                    lossy_keyframe,
                                    resize_active,
                                    quality,
                                    allow_single_frame_lossy,
                                    allow_spectral,
                                    allow_aq,
                                    allow_var_tx,
                                    allow_inter_var_tx,
                                    allow_chroma_444,
                                    prefer_half_res,
                                    prefer_quarter_res,
                                    allow_single_frame_scaled,
                                    frame_mv,
                                    &luma_q,
                                    &chroma_q,
                                    &mut row_cache,
                                    Some(&mut intrabc),
                                    &mut out,
                                    &mut local_lossy,
                                    &mut local_mv_used,
                                    &mut spectral_out,
                                    &mut cache_out,
                                );
                                (
                                    out,
                                    local_lossy,
                                    local_mv_used,
                                    row_cache,
                                    spectral_out,
                                    cache_out,
                                )
                            }));
                        }
                        for h in handles {
                            band_outputs.push(h.join().expect("SmartTile worker panicked"));
                        }
                    });

                    let mut any_lossy = false;
                    let mut any_local_mv = false;
                    let mut last_cache = RowColorCache::new();
                    for (chunk_out, lossy, lmv, band_cache, band_spectral, band_cached_tiles) in
                        band_outputs
                    {
                        if !chunk_out.is_empty() {
                            last_cache = band_cache;
                        }
                        self.scratch_packet.extend_from_slice(&chunk_out);
                        any_lossy |= lossy;
                        any_local_mv |= lmv;
                        for (tidx, spec) in band_spectral {
                            self.spectral_pending.insert(tidx, spec);
                        }
                        for (cx0, cy0) in band_cached_tiles {
                            self.tile_cache
                                .insert_fb(&self.ref_bgra, width, cx0, cy0, true);
                        }
                    }
                    (any_lossy, any_local_mv, last_cache)
                } else {
                    let mut any_lossy = false;
                    let mut any_local_mv = false;
                    let mut row_cache = RowColorCache::new();
                    let mut intrabc = Box::new(IntraBcHashTable::new());
                    let mut spectral_out = Vec::new();
                    let mut cache_out = Vec::new();
                    encode_tile_batch(
                        &mut self.ref_bgra,
                        prev_ref_slice,
                        prev_src_full,
                        bgra,
                        &mut self.tiles,
                        width,
                        height,
                        0,
                        0,
                        &dirty_tiles,
                        is_keyframe,
                        lossy_keyframe,
                        resize_active,
                        quality,
                        allow_single_frame_lossy,
                        allow_spectral,
                        allow_aq,
                        allow_var_tx,
                        allow_inter_var_tx,
                        allow_chroma_444,
                        prefer_half_res,
                        prefer_quarter_res,
                        allow_single_frame_scaled,
                        frame_mv,
                        &luma_q,
                        &chroma_q,
                        &mut row_cache,
                        Some(&mut intrabc),
                        &mut self.scratch_packet,
                        &mut any_lossy,
                        &mut any_local_mv,
                        &mut spectral_out,
                        &mut cache_out,
                    );
                    for (tidx, spec) in spectral_out {
                        self.spectral_pending.insert(tidx, spec);
                    }
                    for (cx0, cy0) in cache_out {
                        self.tile_cache
                            .insert_fb(&self.ref_bgra, width, cx0, cy0, true);
                    }
                    (any_lossy, any_local_mv, row_cache)
                }
            };

        if used_local_mv {
            self.scratch_packet[1] |= FLAG_PREV_REF;
        }

        // Piggyback 2-stage refinement of settled lossy tiles (e.g. UI/images loaded beside a
        // playing video) so they sharpen rapidly while the video keeps streaming.
        // Note: Stage-2 lossless refinement works regardless of `allow_chroma_444`; only Stage-1
        // 4:2:0 DCT refinement is gated on `!allow_chroma_444`.
        if !is_keyframe {
            let (s1_refine, s2_refine) =
                Self::settled_refine_candidates(&self.tiles, cols, rows, quality, now);
            let run_s1 = !allow_chroma_444 && !s1_refine.is_empty();
            if run_s1 || !s2_refine.is_empty() {
                let raw_start = self.scratch_packet.len();
                let mut refined = 0usize;
                if run_s1 {
                    for &(tx, ty, tidx) in &s1_refine {
                        if self.scratch_packet.len() - raw_start >= SETTLED_REFINE_MAX_RAW_BYTES {
                            break;
                        }
                        tail_row_cache.advance_tile(tx as u32, ty as u32);
                        let x0 = (tx as u32) * TILE_SIZE;
                        let y0 = (ty as u32) * TILE_SIZE;
                        let tw = (width - x0).min(TILE_SIZE);
                        let th = (height - y0).min(TILE_SIZE);
                        self.scratch_packet
                            .extend_from_slice(&(tx as u16).to_le_bytes());
                        self.scratch_packet
                            .extend_from_slice(&(ty as u16).to_le_bytes());
                        if let Some(spec) = self.spectral_pending.remove(&tidx) {
                            emit_and_reconstruct_spectral_hf_tile(
                                &spec,
                                tw,
                                th,
                                &mut self.ref_bgra,
                                width,
                                x0,
                                y0,
                                &mut self.scratch_packet,
                            );
                            self.tiles[tidx].fidelity = TileFidelity::FullDct {
                                q: spec.quality.max(74),
                                scc: spec.is_scc,
                            };
                        } else {
                            let is_scc = self.tiles[tidx].fidelity.is_scc_hint();
                            write_fullres_dct_refinement_tile(
                                &mut self.ref_bgra,
                                bgra,
                                width,
                                x0,
                                y0,
                                tw,
                                th,
                                is_scc,
                                allow_aq,
                                &luma_q,
                                &chroma_q,
                                &mut self.scratch_packet,
                            );
                            self.tiles[tidx].fidelity = TileFidelity::FullDct {
                                q: quality,
                                scc: is_scc,
                            };
                        }
                        self.tiles[tidx].motion_streak = 0;
                        used_lossy = true;
                        refined += 1;
                    }
                }
                if !s2_refine.is_empty() {
                    let mut residual_samples =
                        Vec::with_capacity((TILE_SIZE as usize) * (TILE_SIZE as usize) * 4);
                    for &(tx, ty, tidx) in &s2_refine {
                        if self.scratch_packet.len() - raw_start >= SETTLED_REFINE_MAX_RAW_BYTES {
                            break;
                        }
                        tail_row_cache.advance_tile(tx as u32, ty as u32);
                        let x0 = (tx as u32) * TILE_SIZE;
                        let y0 = (ty as u32) * TILE_SIZE;
                        let tw = (width - x0).min(TILE_SIZE);
                        let th = (height - y0).min(TILE_SIZE);
                        self.scratch_packet
                            .extend_from_slice(&(tx as u16).to_le_bytes());
                        self.scratch_packet
                            .extend_from_slice(&(ty as u16).to_le_bytes());
                        let mode_pos = self.scratch_packet.len();
                        write_lossless_refinement_tile(
                            &mut self.ref_bgra,
                            bgra,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                            &mut tail_row_cache,
                            &mut residual_samples,
                            &mut self.scratch_packet,
                        );
                        if tw == TILE_SIZE
                            && th == TILE_SIZE
                            && is_cacheable_lossless_mode(self.scratch_packet[mode_pos])
                        {
                            self.tile_cache
                                .insert_fb(&self.ref_bgra, width, x0, y0, true);
                        }
                        self.spectral_pending.remove(&tidx);
                        self.tiles[tidx].fidelity = TileFidelity::Lossless;
                        self.tiles[tidx].motion_streak = 0;
                        refined += 1;
                    }
                }
                self.patch_tile_count(dirty_tile_count + refined);
            }
        }

        // Only keep a lossless source copy when at least one tile is lossy and awaits idle refresh.
        // Saves a full 33 MB memcpy on every lossless UI frame at 4K!
        if used_lossy || self.has_pending_lossless_refresh() {
            self.source_bgra.resize(expected_len, 0);
            self.source_bgra.copy_from_slice(bgra);
        }

        let payload = compress_packet_adaptive(&self.scratch_packet, used_lossy);
        SmartTilePacket {
            is_keyframe,
            used_lossy,
            had_copy_rect: frame_mv.is_some(),
            dirty_tiles: dirty_tile_count,
            payload,
        }
    }

    #[cfg(feature = "gpu-encoder")]
    /// Encode a GPU-resident `GpuTextureFrame` (`Dmabuf` window) directly in VRAM without copying
    /// full window framebuffers to CPU memory. Falls back to `read_to_cpu_bgra` only if GPU
    /// compute is disabled (`FORCE_DISABLE_GPU`) or VRAM allocation fails.
    pub fn encode_gpu_texture(
        &mut self,
        frame: &vram::GpuTextureFrame,
        quality: u8,
    ) -> Result<SmartTilePacket> {
        let width = frame.width;
        let height = frame.height;
        if width == 0 || height == 0 {
            bail!("empty GpuTextureFrame");
        }
        if !use_gpu() {
            self.vram_resident = false;
            self.vram_state = None;
            let cpu_bgra = frame
                .read_to_cpu_bgra()
                .context("failed to read GpuTextureFrame for CPU fallback")?;
            return Ok(self.encode(width, height, &cpu_bgra, quality));
        }

        let cols = width.div_ceil(TILE_SIZE) as usize;
        let rows = height.div_ceil(TILE_SIZE) as usize;
        let total_tiles = cols * rows;
        let now = self.now();

        let old_w = self.width;
        let old_h = self.height;
        let is_resize = old_w != 0 && old_h != 0 && (width != old_w || height != old_h);
        let rapid_resize = is_resize
            && self
                .last_resize
                .is_some_and(|t| now.duration_since(t) <= RESIZE_LOSSY_WINDOW);
        if is_resize {
            self.last_resize = Some(now);
        }

        let mut is_keyframe = width != old_w || height != old_h || self.tiles.len() != total_tiles;

        // `cur_buf` only holds the previous frame's source if the last frame was VRAM-encoded too.
        let cur_holds_prev_source = self.vram_resident;

        if self.vram_state.is_none() {
            self.vram_state = Some(Box::new(vram::VramWindowState::new(Arc::clone(
                &frame.engine,
            ))));
        }

        if !is_keyframe && !self.vram_resident {
            let expected_len = (width as usize) * (height as usize) * 4;
            if self.ref_bgra.len() == expected_len {
                if !self
                    .vram_state
                    .as_mut()
                    .unwrap()
                    .upload_ref_bgra(width, height, &self.ref_bgra)
                {
                    is_keyframe = true;
                }
            } else {
                is_keyframe = true;
            }
        }

        let quality = quality.clamp(20, 95);
        let lossy_keyframe = is_keyframe
            && is_resize
            && (self.resizing || rapid_resize || quality <= RESIZE_CONGESTED_QUALITY);

        let preserve_overlap = is_resize
            && self.vram_resident
            && self
                .vram_state
                .as_mut()
                .unwrap()
                .resize_preserve_overlap(width, height);

        if is_keyframe {
            self.width = width;
            self.height = height;
            if preserve_overlap {
                self.tiles = remap_tiles_preserve_overlap(&self.tiles, old_w, old_h, width, height);
            } else {
                self.tiles.clear();
                self.tiles.resize(total_tiles, TileTrack::default());
                self.tile_cache.clear();
            }
            if !lossy_keyframe {
                self.in_half_res = false;
                self.in_quarter_res = false;
            }
            self.no_scroll_streak = 0;
            self.full_screen_video_streak = 0;
            self.last_full_screen_motion = None;
            self.spectral_pending.clear();
        }
        self.vram_stage1_bytes_per_tile = 0;
        // Release any CPU-side full-frame buffers once VRAM-resident.
        if !self.ref_bgra.is_empty() {
            self.ref_bgra = Vec::new();
        }
        if !self.prev_ref_bgra.is_empty() {
            self.prev_ref_bgra = Vec::new();
        }
        if !self.source_bgra.is_empty() {
            self.source_bgra = Vec::new();
        }
        self.vram_resident = true;

        // VRAM scroll summaries cost < 0.08ms inside Pass 1; always probe so a preceding
        // non-scroll animation (e.g. streaming agent pane) never disables scroll detection.
        let probe_scroll = !is_keyframe;
        let enable_fast_ui = !is_keyframe && !self.in_half_res && !self.in_quarter_res;
        let force_all_dirty = is_keyframe && !preserve_overlap;

        let Some((scan_words_slice, gpu_scroll_mv, fast_extract_slice)) = self
            .vram_state
            .as_mut()
            .unwrap()
            .ingest_and_scan(frame, force_all_dirty, probe_scroll, enable_fast_ui)
        else {
            self.vram_resident = false;
            self.vram_state = None;
            let cpu_bgra = frame
                .read_to_cpu_bgra()
                .context("failed to read GpuTextureFrame after VRAM scan failure")?;
            return Ok(self.encode(width, height, &cpu_bgra, quality));
        };

        let mut dirty_tiles = Vec::new();
        for ty in 0..rows {
            let y0 = (ty as u32) * TILE_SIZE;
            let th = (height - y0).min(TILE_SIZE);
            for tx in 0..cols {
                let x0 = (tx as u32) * TILE_SIZE;
                let tw = (width - x0).min(TILE_SIZE);
                let tidx = ty * cols + tx;
                let flags = scan_words_slice[tidx * 2];
                let solid_px = scan_words_slice[tidx * 2 + 1];
                // Lossy tiles never match their DCT reference; judge them by source changes only.
                let dirty_flag = if cur_holds_prev_source && self.tiles[tidx].is_lossy() {
                    vram::SCAN_FLAG_SRC_CHANGED
                } else {
                    vram::SCAN_FLAG_DIRTY
                };
                let dirty = force_all_dirty || (flags & dirty_flag) != 0;
                if dirty {
                    let strong = is_keyframe
                        || !cur_holds_prev_source
                        || (flags & vram::SCAN_FLAG_STRONG_MOTION) != 0;
                    let tr = &mut self.tiles[tidx];
                    if is_keyframe {
                        tr.motion_streak = 0;
                    } else if !strong && !tr.is_dct() && tr.motion_streak < MOTION_STREAK_THRESHOLD
                    {
                        // Subtle +/-1..5 change on a static/UI tile (e.g. YouTube ambient glow):
                        // do not escalate into continuous video motion streak. Active video tiles
                        // keep their streak across dark/slow scenes so they never explode into
                        // expensive CPU lossless readback/encoding mid-video.
                        tr.motion_streak = 1;
                    } else if let Some(prev_t) = tr.last_change {
                        if now.duration_since(prev_t) <= MOTION_WINDOW {
                            tr.motion_streak = tr.motion_streak.saturating_add(1);
                        } else {
                            tr.motion_streak = 1;
                        }
                    } else {
                        tr.motion_streak = 1;
                    }
                    tr.last_change = Some(now);
                    dirty_tiles.push((tx, ty, x0, y0, tw, th, tidx, flags, solid_px));
                } else if let Some(prev_t) = self.tiles[tidx].last_change {
                    if now.duration_since(prev_t) > MOTION_WINDOW {
                        self.tiles[tidx].motion_streak = 0;
                    }
                }
            }
        }

        let can_scroll = !is_keyframe && dirty_tiles.len() >= 12;
        if !can_scroll {
            self.no_scroll_streak = 0;
        }
        let frame_mv = if can_scroll && probe_scroll {
            gpu_scroll_mv
        } else {
            None
        };
        if frame_mv.is_some() {
            self.no_scroll_streak = 0;
        } else if can_scroll {
            self.no_scroll_streak = if self.no_scroll_streak >= 10 {
                3
            } else {
                self.no_scroll_streak + 1
            };
        }
        // Count active video tiles (used to distinguish single-frame bursts from continuous video).
        let active_video_count = if !is_keyframe {
            dirty_tiles
                .iter()
                .filter(|&&(_, _, _, _, _, _, tidx, _, _)| {
                    self.tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD
                })
                .count()
        } else {
            0
        };

        let massive_motion = !is_keyframe && dirty_tiles.len() >= (total_tiles / 12).clamp(12, 48);
        let is_single_frame_burst = active_video_count < 16;
        // Cap single-frame burst DCT quality at Q64 when >= 120 tiles change at once
        // (e.g. scrolling a fully lossless photo page or starting a large video after idle)
        // so Frame 1 is ~2.5x smaller and never starves priority-100 audio; idle refinement
        // restores bit-exact lossless 35-120ms later once motion stops. Never cap sustained
        // video frames, or large HiDPI videos get permanently forced into Half-Res at Q64.
        let quality = if massive_motion && dirty_tiles.len() >= 120 && is_single_frame_burst {
            quality.min(64)
        } else {
            quality
        };
        let enable_local_mv = !is_keyframe && frame_mv.is_none() && massive_motion;
        let is_hidpi = width >= 1600 || height >= 1000;
        let full_screen_video =
            !is_keyframe && frame_mv.is_none() && dirty_tiles.len() * 2 >= total_tiles;
        if full_screen_video {
            if self
                .last_full_screen_motion
                .is_some_and(|t| now.duration_since(t) <= FULL_SCREEN_VIDEO_WINDOW)
            {
                self.full_screen_video_streak = self.full_screen_video_streak.saturating_add(1);
            } else {
                self.full_screen_video_streak = 1;
            }
            self.last_full_screen_motion = Some(now);
        } else {
            self.full_screen_video_streak = 0;
        }
        let allow_scaled_dct = massive_motion || lossy_keyframe;
        let sustained_full_screen_lossy = lossy_keyframe
            || (full_screen_video && (self.resizing || self.full_screen_video_streak >= 2));

        if !is_hidpi || !allow_scaled_dct {
            self.in_half_res = false;
        } else if quality <= 56 || (sustained_full_screen_lossy && quality <= 68) {
            self.in_half_res = true;
        } else if (quality >= 74 && !self.resizing && !lossy_keyframe)
            || (quality >= 68 && !sustained_full_screen_lossy)
        {
            self.in_half_res = false;
        }
        let prefer_half_res = self.in_half_res;

        if !is_hidpi || !allow_scaled_dct {
            self.in_quarter_res = false;
        } else if quality <= 28 {
            self.in_quarter_res = true;
        } else if quality >= 40 {
            self.in_quarter_res = false;
        }
        let prefer_quarter_res = self.in_quarter_res;

        let scale: u32 = if prefer_quarter_res {
            4
        } else if prefer_half_res {
            2
        } else {
            1
        };
        let luma_q = build_quant_table(&BASE_LUMA_QUANT, quality);
        let chroma_q = build_quant_table(&BASE_CHROMA_QUANT, quality);

        // Append settled lossy tiles (Stage-1 fast Q80 Full-Res de-blur + Stage-2 lossless lock-in)
        // so static UI/images loaded beside a playing video sharpen rapidly without pausing video.
        let num_changed = dirty_tiles.len();
        let has_active_video_tiles = !is_keyframe
            && dirty_tiles.iter().any(|&(_, _, _, _, _, _, tidx, _, _)| {
                self.tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD
            });
        let allow_single_frame_scaled = full_screen_video && !has_active_video_tiles;
        // Allow large bursts of newly-strong tiles (e.g. expanding/maximizing a video or a hard
        // scene cut covering >= 64 fresh tiles) to enter lossy DCT immediately instead of dumping
        // 1+ MB of CPU lossless readback tiles while another region of the video is already playing.
        let new_strong_tiles = if has_active_video_tiles {
            dirty_tiles
                .iter()
                .filter(|&&(_, _, _, _, _, _, tidx, sflags, _)| {
                    self.tiles[tidx].motion_streak < MOTION_STREAK_THRESHOLD
                        && (!cur_holds_prev_source || (sflags & vram::SCAN_FLAG_STRONG_MOTION) != 0)
                })
                .count()
        } else {
            0
        };
        let allow_single_frame_lossy =
            massive_motion && (!has_active_video_tiles || new_strong_tiles >= 64);
        let mut num_settled_s1 = 0usize;
        let mut num_settled_s2 = 0usize;
        if !is_keyframe {
            let (s1_refine, s2_refine) =
                Self::settled_refine_candidates(&self.tiles, cols, rows, quality, now);
            for (tx, ty, tidx) in s1_refine {
                let x0 = (tx as u32) * TILE_SIZE;
                let y0 = (ty as u32) * TILE_SIZE;
                let tw = (width - x0).min(TILE_SIZE);
                let th = (height - y0).min(TILE_SIZE);
                let flags = scan_words_slice[tidx * 2];
                let solid_px = scan_words_slice[tidx * 2 + 1];
                dirty_tiles.push((tx, ty, x0, y0, tw, th, tidx, flags, solid_px));
                num_settled_s1 += 1;
            }
            for (tx, ty, tidx) in s2_refine {
                let x0 = (tx as u32) * TILE_SIZE;
                let y0 = (ty as u32) * TILE_SIZE;
                let tw = (width - x0).min(TILE_SIZE);
                let th = (height - y0).min(TILE_SIZE);
                let flags = scan_words_slice[tidx * 2];
                let solid_px = scan_words_slice[tidx * 2 + 1];
                dirty_tiles.push((tx, ty, x0, y0, tw, th, tidx, flags, solid_px));
                num_settled_s2 += 1;
            }
        }
        let settled_s1_end = num_changed + num_settled_s1;
        let settled_total = num_settled_s1 + num_settled_s2;

        let allow_aq = scale == 1 && !is_keyframe && quality < 82;
        let dirty_tile_count = dirty_tiles.len();
        self.scratch_packet.clear();
        self.scratch_packet.push(PACKET_VERSION);
        let mut pkt_flags = 0u8;
        if is_keyframe {
            pkt_flags |= FLAG_KEYFRAME;
        }
        if preserve_overlap {
            pkt_flags |= FLAG_RESIZE_OVERLAP;
        }
        if frame_mv.is_some() {
            pkt_flags |= FLAG_FRAME_MV;
        }
        if allow_aq {
            pkt_flags |= FLAG_TILE_AQ;
        }
        self.scratch_packet.push(pkt_flags);
        self.scratch_packet.push(quality);
        self.scratch_packet.push(0); // 0 copy rects
        if let Some((mv_dx, mv_dy)) = frame_mv {
            self.scratch_packet.extend_from_slice(&mv_dx.to_le_bytes());
            self.scratch_packet.extend_from_slice(&mv_dy.to_le_bytes());
        }
        self.scratch_packet
            .extend_from_slice(&(dirty_tile_count as u32).to_le_bytes());

        // Single-pass Fast-UI path: when `1..=FAST_UI_MAX_TILES` lossless UI/cursor tiles changed,
        // Pass 1 already extracted their `(cur, ref)` pixels into `fast_extract_slice`, so we skip
        // the second synchronous `execute_encode_pass` + `dev.poll` roundtrip completely and commit
        // `cur -> ref` asynchronously on the GPU queue!
        let can_fast_ui = enable_fast_ui
            && !dirty_tiles.is_empty()
            && dirty_tiles.len() <= vram::FAST_UI_MAX_TILES
            && frame_mv.is_none()
            && !massive_motion
            && dirty_tiles
                .iter()
                .all(|&(_, _, _, _, _, _, tidx, sflags, _)| {
                    let wants_lossy = self.tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD;
                    let is_solid = (sflags & vram::SCAN_FLAG_SOLID) != 0;
                    let slot_plus1 = ((sflags >> 8) & 0xFF) as usize;
                    !wants_lossy
                        && (is_solid
                            || (slot_plus1 > 0 && slot_plus1 * 32768 <= fast_extract_slice.len()))
                });

        if can_fast_ui {
            let mut commit_rects = Vec::with_capacity(dirty_tiles.len());
            let mut recon_scatter_rects = Vec::new();
            let mut recon_scatter_pixels = Vec::new();
            let mut row_cache = RowColorCache::new();
            let mut fast_used_lossy = false;
            for &(tx, ty, x0, y0, tw, th, tidx, sflags, solid_px) in &dirty_tiles {
                self.spectral_pending.remove(&tidx);
                row_cache.advance_tile(tx as u32, ty as u32);
                self.scratch_packet
                    .extend_from_slice(&(tx as u16).to_le_bytes());
                self.scratch_packet
                    .extend_from_slice(&(ty as u16).to_le_bytes());
                if (sflags & vram::SCAN_FLAG_SOLID) != 0 {
                    write_solid_tile(
                        solid_px,
                        (sflags & vram::SCAN_FLAG_OPAQUE) != 0,
                        &mut row_cache,
                        &mut self.scratch_packet,
                    );
                    self.tiles[tidx].fidelity = TileFidelity::Lossless;
                    commit_rects.push(vram::TileRect { x0, y0, tw, th });
                } else {
                    let slot = (((sflags >> 8) & 0xFF) as usize) - 1;
                    let ex_base = slot * 32768;
                    let cur_tile = &fast_extract_slice[ex_base..ex_base + 16384];
                    let ref_tile = &fast_extract_slice[ex_base + 16384..ex_base + 32768];
                    if tw == TILE_SIZE
                        && th == TILE_SIZE
                        && self.tiles[tidx].motion_streak < MOTION_STREAK_THRESHOLD
                    {
                        if let Some(slot) = self.tile_cache.lookup_tile64(cur_tile) {
                            self.scratch_packet.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                            self.scratch_packet.extend_from_slice(&slot.to_le_bytes());
                            self.tiles[tidx].fidelity = TileFidelity::Lossless;
                            commit_rects.push(vram::TileRect { x0, y0, tw, th });
                            continue;
                        }
                    }
                    let mode_pos = self.scratch_packet.len();
                    let (cflags, _) = classify_cpu_tile(cur_tile, 64, 0, 0, tw, th);
                    if let Some((ramp_lossy, ramp_recon)) = write_lossless_tile_extracted(
                        cur_tile,
                        ref_tile,
                        tw,
                        th,
                        false,
                        (cflags & CPU_SCAN_SCC) != 0 && quality > 28,
                        &mut row_cache,
                        &mut self.scratch_packet,
                    ) {
                        self.tiles[tidx].fidelity = if ramp_lossy {
                            TileFidelity::TextRamp
                        } else {
                            TileFidelity::Lossless
                        };
                        fast_used_lossy |= ramp_lossy;
                        recon_scatter_rects.push(vram::TileRect { x0, y0, tw, th });
                        recon_scatter_pixels.extend_from_slice(&ramp_recon);
                    } else {
                        if tw == TILE_SIZE
                            && th == TILE_SIZE
                            && is_cacheable_lossless_mode(self.scratch_packet[mode_pos])
                        {
                            self.tile_cache.insert_tile64(cur_tile, true);
                        }
                        self.tiles[tidx].fidelity = TileFidelity::Lossless;
                        commit_rects.push(vram::TileRect { x0, y0, tw, th });
                    }
                }
            }
            let vs = self.vram_state.as_mut().unwrap();
            vs.commit_cur_to_ref_tiles(&commit_rects);
            if !recon_scatter_rects.is_empty() {
                vs.scatter_recon_tiles(&recon_scatter_rects, &recon_scatter_pixels);
            }
            self.last_stats = EncodeFrameStats {
                extract_tiles: dirty_tile_count,
                ..EncodeFrameStats::default()
            };
            let payload = compress_packet_adaptive(&self.scratch_packet, fast_used_lossy);
            return Ok(SmartTilePacket {
                is_keyframe: false,
                used_lossy: fast_used_lossy,
                had_copy_rect: false,
                dirty_tiles: dirty_tile_count,
                payload,
            });
        }

        let mut cmds = Vec::with_capacity(dirty_tile_count);
        let mut num_lossy_opaque = 0usize;
        let mut num_extract = 0usize;
        let mut num_partial_border = 0usize;
        let mut next_q_word_offset = 0u32;
        for (i, &(_tx, _ty, x0, y0, tw, th, tidx, sflags, _solid_px)) in
            dirty_tiles.iter().enumerate()
        {
            let is_opaque = (sflags & vram::SCAN_FLAG_OPAQUE) != 0;
            let is_solid = (sflags & vram::SCAN_FLAG_SOLID) != 0;
            let is_scc_raw = (sflags & vram::SCAN_FLAG_SCC) != 0;
            // Sustained video motion (streak >= 4) inside a Half-Res video should not flip to
            // Full-Res SCC, which creates a visible 64x64 Half-Res/Full-Res checkerboard.
            // Require >= 2 cardinal neighbors also at streak >= 4 so stray animated UI tiles
            // completely outside the video (e.g. hover/ambient glow/cursor) keep Full-Res SCC!
            let inside_video_interior =
                frame_mv.is_none() && self.tiles[tidx].motion_streak >= 4 && {
                    let mut n = 0u8;
                    if _tx > 0 && self.tiles[tidx - 1].motion_streak >= 4 {
                        n += 1;
                    }
                    if _tx + 1 < cols && self.tiles[tidx + 1].motion_streak >= 4 {
                        n += 1;
                    }
                    if _ty > 0 && self.tiles[tidx - cols].motion_streak >= 4 {
                        n += 1;
                    }
                    if _ty + 1 < rows && self.tiles[tidx + cols].motion_streak >= 4 {
                        n += 1;
                    }
                    n >= 2
                };
            let is_scc = is_scc_raw && !inside_video_interior;
            // On VRAM GPU, avoid reading back massive full-window batches (e.g. Chromium tab
            // switches, photo-page scrolls, or large video starts > 64 tiles) to a single CPU
            // thread (1-2 MB lossless bursts that stall tab switches and starve audio). Small and
            // medium flat-UI updates (`<= 64` tiles) keep instant lossless Palette / TextRamp.
            let scc_exempt_lossy = is_scc
                && !lossy_keyframe
                && !self.resizing
                && quality > 28
                && if frame_mv.is_some() {
                    num_changed <= 24
                } else {
                    num_changed <= 64 && self.tiles[tidx].motion_streak < MOTION_STREAK_THRESHOLD
                };
            let is_strong = is_keyframe
                || !cur_holds_prev_source
                || (sflags & vram::SCAN_FLAG_STRONG_MOTION) != 0;
            let wants_lossy = !is_solid
                && !scc_exempt_lossy
                && if is_keyframe {
                    lossy_keyframe
                } else {
                    i < num_changed
                        && (self.tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD
                            || (allow_single_frame_lossy && is_strong))
                };

            let in_video_cluster = self.tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD && {
                let mut n = 0u8;
                if _tx > 0 && self.tiles[tidx - 1].motion_streak >= MOTION_STREAK_THRESHOLD {
                    n += 1;
                }
                if _tx + 1 < cols && self.tiles[tidx + 1].motion_streak >= MOTION_STREAK_THRESHOLD {
                    n += 1;
                }
                if _ty > 0 && self.tiles[tidx - cols].motion_streak >= MOTION_STREAK_THRESHOLD {
                    n += 1;
                }
                if _ty + 1 < rows
                    && self.tiles[tidx + cols].motion_streak >= MOTION_STREAK_THRESHOLD
                {
                    n += 1;
                }
                n >= 2
            };
            let tile_scaled_ok =
                lossy_keyframe || self.resizing || allow_single_frame_scaled || in_video_cluster;
            let force_fullres = wants_lossy && scale > 1 && !tile_scaled_ok;

            let mut cflags = 0u32;
            if wants_lossy {
                cflags |= vram::CMD_FLAG_WANTS_LOSSY;
            }
            if is_opaque {
                cflags |= vram::CMD_FLAG_OPAQUE;
            }
            if is_solid {
                cflags |= vram::CMD_FLAG_SOLID;
            }
            if is_keyframe {
                cflags |= vram::CMD_FLAG_INTRA_ONLY;
            }
            if is_scc {
                cflags |= vram::CMD_FLAG_SCC;
            }
            if force_fullres {
                cflags |= vram::CMD_FLAG_FORCE_FULLRES;
            }
            if wants_lossy && !is_keyframe && frame_mv.is_none() {
                let (mut sdx, mut sdy) = self.tiles[tidx].last_mv_hpel;
                if sdx == 0 && sdy == 0 && _tx > 0 {
                    (sdx, sdy) = self.tiles[tidx - 1].last_mv_hpel;
                }
                if sdx == 0 && sdy == 0 && _ty > 0 {
                    (sdx, sdy) = self.tiles[tidx - cols].last_mv_hpel;
                }
                cflags |= ((sdx as u8 as u32) << 16) | ((sdy as u8 as u32) << 24);
            }

            let sb_dirty_mask = (sflags >> 16) as u16;
            let sb_cols = (tw as usize).div_ceil(16);
            let sb_rows = (th as usize).div_ceil(16);
            let num_sbs = sb_cols * sb_rows;
            let all_sbs_mask = if num_sbs == 16 {
                u16::MAX
            } else {
                (1u16 << num_sbs) - 1
            };
            // Only use the CPU 16x16 sub-block masked path when the tile could actually border
            // non-video / static UI. Interior video tiles (all in-bounds cardinal neighbors actively
            // streaming video) have no static UI to protect; keeping them on the GPU batch avoids
            // massive VRAM->CPU readbacks, single-threaded Full-Res DCT spikes (40-65 ms), and
            // Half-Res <-> Full-Res thrashing whenever one sub-block happens not to change.
            let all_neighbors_active_video = self.tiles[tidx].motion_streak
                >= MOTION_STREAK_THRESHOLD
                && (_tx == 0 || self.tiles[tidx - 1].motion_streak >= MOTION_STREAK_THRESHOLD)
                && (_tx + 1 == cols
                    || self.tiles[tidx + 1].motion_streak >= MOTION_STREAK_THRESHOLD)
                && (_ty == 0 || self.tiles[tidx - cols].motion_streak >= MOTION_STREAK_THRESHOLD)
                && (_ty + 1 == rows
                    || self.tiles[tidx + cols].motion_streak >= MOTION_STREAK_THRESHOLD);
            let is_partial_border = !is_keyframe
                && wants_lossy
                && !all_neighbors_active_video
                && sb_dirty_mask != 0
                && sb_dirty_mask != all_sbs_mask;
            if is_partial_border {
                num_partial_border += 1;
            }
            if i >= num_changed {
                cflags |= vram::CMD_FLAG_NO_MV_SKIP;
            }

            let (batch_idx, extract_idx, q_word_offset) =
                if wants_lossy && is_opaque && !is_partial_border {
                    let eff_scale = if (is_scc && scale <= 2) || force_fullres {
                        1
                    } else {
                        scale
                    };
                    let q_off = next_q_word_offset;
                    next_q_word_offset += vram::qblocks_words_per_tile(eff_scale) as u32;
                    let b = num_lossy_opaque as u32;
                    num_lossy_opaque += 1;
                    (b, u32::MAX, q_off)
                } else if !wants_lossy && is_solid {
                    (u32::MAX, u32::MAX, 0)
                } else {
                    let e = num_extract as u32;
                    num_extract += 1;
                    (u32::MAX, e, 0)
                };

            cmds.push(vram::VramTileCmd {
                x0,
                y0,
                tw,
                th,
                flags: cflags,
                batch_idx,
                extract_idx,
                q_word_offset,
            });
        }

        let allow_spectral =
            is_single_frame_burst && quality < 82 && num_changed >= SPECTRAL_BURST_MIN_TILES;
        let mut alpha_scatter_rects: Vec<vram::TileRect> = Vec::new();
        let mut alpha_scatter_pixels: Vec<u8> = Vec::new();
        let tiles_slice = &mut self.tiles;
        let spectral_pending = &mut self.spectral_pending;
        let tile_cache = &mut self.tile_cache;
        let out_buf = &mut self.scratch_packet;
        let parallel_gpu_pack = num_lossy_opaque == dirty_tiles.len()
            && num_extract == 0
            && !allow_spectral
            && num_lossy_opaque >= 64
            && settled_total == 0
            && dirty_tiles.windows(2).all(|w| w[0].1 <= w[1].1);
        let mut chunked_payload: Option<Vec<u8>> = None;

        let pass_res = self.vram_state.as_mut().unwrap().execute_encode_pass(
            &cmds,
            num_lossy_opaque,
            num_extract,
            scale,
            allow_spectral,
            allow_aq,
            quality,
            frame_mv,
            enable_local_mv,
            &luma_q,
            &chroma_q,
            |mv_res, qblocks_flat, extract_bytes| {
                if parallel_gpu_pack {
                    let mut any_lossy = false;
                    let mut any_local_mv = false;
                    for (cmd_idx, cmd) in cmds.iter().enumerate() {
                        let mv_word = mv_res[cmd_idx];
                        if (mv_word & vram::MV_RESULT_SKIP) != 0 {
                            if (mv_word & vram::MV_RESULT_NEAR_SKIP) != 0 {
                                any_lossy = true;
                            }
                            continue;
                        }
                        any_lossy = true;
                        let q_hdr = qblocks_flat[cmd.q_word_offset as usize] as u32;
                        let use_inter = (q_hdr & 1) != 0;
                        if use_inter && (mv_word & 0xFF) as u8 == MODE_FLAG_LOCAL_MV {
                            any_local_mv = true;
                        }
                    }
                    if any_local_mv {
                        out_buf[1] |= FLAG_PREV_REF;
                    }
                    let hdr_bytes = out_buf.as_slice();
                    let num_workers = rans::codec_pool_threads().clamp(2, 6);
                    // Split evenly across distinct tile rows present in `dirty_tiles` so every
                    // band is balanced and maps to a disjoint full-width pixel row band.
                    let mut row_ranges: Vec<(usize, usize, u16)> = Vec::new();
                    let mut ri = 0usize;
                    while ri < dirty_tiles.len() {
                        let cur_ty = dirty_tiles[ri].1;
                        let r_start = ri;
                        while ri < dirty_tiles.len() && dirty_tiles[ri].1 == cur_ty {
                            ri += 1;
                        }
                        row_ranges.push((r_start, ri, cur_ty as u16));
                    }
                    let split = rans::split_balanced(row_ranges.len(), num_workers);
                    let mut bands: Vec<(usize, usize, u16, u16)> = Vec::with_capacity(split.len());
                    for (r0, r1) in split {
                        let s_idx = row_ranges[r0].0;
                        let e_idx = row_ranges[r1 - 1].1;
                        let ty_start = row_ranges[r0].2;
                        let ty_end = row_ranges[r1 - 1].2 + 1;
                        bands.push((s_idx, e_idx, ty_start, ty_end));
                    }
                    let dirty_ref = &dirty_tiles;
                    let cmds_ref = &cmds;
                    if bands.len() >= 2 {
                        let result_slots: Vec<
                            std::sync::Mutex<
                                Option<(
                                    usize,
                                    Vec<u8>,
                                    u16,
                                    u16,
                                    u16,
                                    Vec<(usize, TileFidelity, (i8, i8))>,
                                )>,
                            >,
                        > = (0..bands.len())
                            .map(|_| std::sync::Mutex::new(None))
                            .collect();
                        let jobs: Vec<_> = bands
                            .iter()
                            .enumerate()
                            .zip(result_slots.iter())
                            .map(|((bi, &(s_idx, e_idx, ty_start, ty_end)), slot)| {
                                move || {
                                    let mut raw = Vec::with_capacity(
                                        (e_idx - s_idx).saturating_mul(2048) + 64,
                                    );
                                    if bi == 0 {
                                        raw.extend_from_slice(hdr_bytes);
                                    }
                                    let mut tracks = Vec::with_capacity(e_idx - s_idx);
                                    for cmd_idx in s_idx..e_idx {
                                        let (tx, ty, _x0, _y0, tw, th, tidx, _sflags, _solid) =
                                            dirty_ref[cmd_idx];
                                        let cmd = cmds_ref[cmd_idx];
                                        let mv_word = mv_res[cmd_idx];
                                        raw.extend_from_slice(&(tx as u16).to_le_bytes());
                                        raw.extend_from_slice(&(ty as u16).to_le_bytes());
                                        if (mv_word & vram::MV_RESULT_SKIP) != 0 {
                                            raw.push(MODE_MV_SKIP);
                                            let fid = if (mv_word & vram::MV_RESULT_NEAR_SKIP) != 0
                                            {
                                                TileFidelity::TextRamp
                                            } else {
                                                TileFidelity::Lossless
                                            };
                                            tracks.push((tidx, fid, (0, 0)));
                                            continue;
                                        }
                                        let is_scc_hint = (cmd.flags & vram::CMD_FLAG_SCC) != 0;
                                        let force_fullres =
                                            (cmd.flags & vram::CMD_FLAG_FORCE_FULLRES) != 0;
                                        let q_tile_base = cmd.q_word_offset as usize;
                                        let q_hdr = qblocks_flat[q_tile_base] as u32;
                                        let use_inter = (q_hdr & 1) != 0;
                                        let is_scc_dct = (q_hdr & 2) != 0;
                                        let alpha_cb = ((q_hdr >> 8) & 0xFF) as u8;
                                        let alpha_cr = ((q_hdr >> 16) & 0xFF) as u8;
                                        let aq_delta = ((q_hdr >> 24) & 0xFF) as i8;
                                        let q_blocks_base = q_tile_base + 1;
                                        let mv_flag = (mv_word & 0xFF) as u8;
                                        let eff_scale = if is_scc_dct || force_fullres {
                                            1
                                        } else {
                                            scale
                                        };
                                        let tile_eff_q =
                                            if allow_aq && eff_scale == 1 && !is_scc_dct {
                                                (quality as i32 + aq_delta as i32).clamp(20, 95)
                                                    as u8
                                            } else {
                                                quality
                                            };
                                        let (mode_inter, mode_intra, scaled_w, scaled_h) =
                                            if is_scc_dct {
                                                (
                                                    MODE_DCT_SCC_INTER,
                                                    MODE_DCT_SCC_INTRA,
                                                    tw as usize,
                                                    th as usize,
                                                )
                                            } else {
                                                match eff_scale {
                                                    4 => (
                                                        MODE_DCT_QUARTER_INTER,
                                                        MODE_DCT_QUARTER_INTRA,
                                                        (tw as usize).div_ceil(4),
                                                        (th as usize).div_ceil(4),
                                                    ),
                                                    2 => (
                                                        MODE_DCT_HALF_INTER,
                                                        MODE_DCT_HALF_INTRA,
                                                        (tw as usize).div_ceil(2),
                                                        (th as usize).div_ceil(2),
                                                    ),
                                                    _ => (
                                                        MODE_DCT_INTER,
                                                        MODE_DCT_INTRA,
                                                        tw as usize,
                                                        th as usize,
                                                    ),
                                                }
                                            };
                                        let luma_bx = scaled_w.div_ceil(8);
                                        let luma_by = scaled_h.div_ceil(8);
                                        let chroma_bx = scaled_w.div_ceil(2).div_ceil(8);
                                        let chroma_by = scaled_h.div_ceil(2).div_ceil(8);
                                        let num_luma = luma_bx * luma_by;
                                        let num_chroma = chroma_bx * chroma_by;
                                        let luma_end = q_blocks_base + num_luma * 32;
                                        let cb_end = luma_end + num_chroma * 32;
                                        let cr_end = cb_end + num_chroma * 32;
                                        let fid = match eff_scale {
                                            4 => TileFidelity::QuarterDct { scc: is_scc_hint },
                                            2 => TileFidelity::HalfDct { scc: is_scc_hint },
                                            _ => TileFidelity::FullDct {
                                                q: quality.max(tile_eff_q),
                                                scc: is_scc_dct || is_scc_hint,
                                            },
                                        };
                                        let lmv = if use_inter {
                                            raw.push(mode_inter | mv_flag);
                                            if mv_flag == MODE_FLAG_LOCAL_MV {
                                                let ldx = ((mv_word >> 8) & 0xFF) as u8;
                                                let ldy = ((mv_word >> 16) & 0xFF) as u8;
                                                raw.push(ldx);
                                                raw.push(ldy);
                                                (ldx as i8, ldy as i8)
                                            } else {
                                                (0, 0)
                                            }
                                        } else {
                                            raw.push(mode_intra);
                                            (0, 0)
                                        };
                                        if allow_aq && eff_scale == 1 && !is_scc_dct {
                                            raw.push(aq_delta as u8);
                                        }
                                        if is_scc_dct {
                                            raw.push(alpha_cb);
                                            raw.push(alpha_cr);
                                        }
                                        encode_plane_packed(
                                            &qblocks_flat[q_blocks_base..luma_end],
                                            luma_bx,
                                            luma_by,
                                            &mut raw,
                                        );
                                        encode_plane_packed(
                                            &qblocks_flat[luma_end..cb_end],
                                            chroma_bx,
                                            chroma_by,
                                            &mut raw,
                                        );
                                        encode_plane_packed(
                                            &qblocks_flat[cb_end..cr_end],
                                            chroma_bx,
                                            chroma_by,
                                            &mut raw,
                                        );
                                        tracks.push((tidx, fid, lmv));
                                    }
                                    let orig_len = raw.len();
                                    let comp = compress_packet_adaptive(&raw, any_lossy);
                                    *slot.lock().unwrap() = Some((
                                        orig_len,
                                        comp,
                                        (e_idx - s_idx) as u16,
                                        ty_start,
                                        ty_end,
                                        tracks,
                                    ));
                                }
                            })
                            .collect();
                        rans::par_run_scoped(jobs);
                        let mut total_raw = 0usize;
                        let mut chunks = Vec::with_capacity(bands.len());
                        for slot in result_slots {
                            let (orig_len, comp, tile_count, ty_start, ty_end, tracks) =
                                slot.into_inner().unwrap().unwrap();
                            total_raw += orig_len;
                            chunks.push((orig_len, comp, tile_count, ty_start, ty_end));
                            for (tidx, fid, lmv) in tracks {
                                spectral_pending.remove(&tidx);
                                tiles_slice[tidx].fidelity = fid;
                                tiles_slice[tidx].last_mv_hpel = lmv;
                            }
                        }
                        chunked_payload = Some(rans::assemble_chunked_packet(total_raw, &chunks));
                        return (any_lossy, any_local_mv);
                    }
                }
                let mut any_lossy = false;
                let mut any_local_mv = false;
                let mut refine_ref_local: Vec<u8> = Vec::new();
                let mut refine_samples = Vec::new();
                let mut row_cache = RowColorCache::new();
                let mut sb_scratch: Option<Box<SubblockDctScratch>> = None;
                let resize_active = self.resizing;

                for (cmd_idx, &(tx, ty, x0, y0, tw, th, tidx, sflags, solid_px)) in
                    dirty_tiles.iter().enumerate()
                {
                    let cmd = cmds[cmd_idx];
                    let mv_word = mv_res[cmd_idx];
                    if (mv_word & vram::MV_RESULT_SKIP) != 0 {
                        spectral_pending.remove(&tidx);
                        row_cache.advance_tile(tx as u32, ty as u32);
                        out_buf.extend_from_slice(&(tx as u16).to_le_bytes());
                        out_buf.extend_from_slice(&(ty as u16).to_le_bytes());
                        out_buf.push(MODE_MV_SKIP);
                        if (mv_word & vram::MV_RESULT_NEAR_SKIP) != 0 {
                            tiles_slice[tidx].fidelity = TileFidelity::TextRamp;
                            any_lossy = true;
                        } else {
                            tiles_slice[tidx].fidelity = TileFidelity::Lossless;
                        }
                        tiles_slice[tidx].last_mv_hpel = (0, 0);
                        continue;
                    }

                    let wants_lossy = (cmd.flags & vram::CMD_FLAG_WANTS_LOSSY) != 0;
                    let is_opaque = (cmd.flags & vram::CMD_FLAG_OPAQUE) != 0;
                    let is_solid = (cmd.flags & vram::CMD_FLAG_SOLID) != 0;
                    let is_scc_hint = (cmd.flags & vram::CMD_FLAG_SCC) != 0;
                    let force_fullres = (cmd.flags & vram::CMD_FLAG_FORCE_FULLRES) != 0;

                    if cmd.batch_idx != u32::MAX {
                        spectral_pending.remove(&tidx);
                        row_cache.advance_tile(tx as u32, ty as u32);
                        any_lossy = true;
                        out_buf.extend_from_slice(&(tx as u16).to_le_bytes());
                        out_buf.extend_from_slice(&(ty as u16).to_le_bytes());

                        let q_tile_base = cmd.q_word_offset as usize;
                        let q_hdr = qblocks_flat[q_tile_base] as u32;
                        let use_inter = (q_hdr & 1) != 0;
                        let is_scc_dct = (q_hdr & 2) != 0;
                        let alpha_cb = ((q_hdr >> 8) & 0xFF) as u8;
                        let alpha_cr = ((q_hdr >> 16) & 0xFF) as u8;
                        let aq_delta = ((q_hdr >> 24) & 0xFF) as i8;
                        let q_blocks_base = q_tile_base + 1;

                        let mv_flag = (mv_word & 0xFF) as u8;
                        let eff_scale = if is_scc_dct || force_fullres {
                            1
                        } else {
                            scale
                        };
                        let tile_eff_q = if allow_aq && eff_scale == 1 && !is_scc_dct {
                            (quality as i32 + aq_delta as i32).clamp(20, 95) as u8
                        } else {
                            quality
                        };
                        let (mode_inter, mode_intra, scaled_w, scaled_h) = if is_scc_dct {
                            (
                                MODE_DCT_SCC_INTER,
                                MODE_DCT_SCC_INTRA,
                                tw as usize,
                                th as usize,
                            )
                        } else {
                            match eff_scale {
                                4 => (
                                    MODE_DCT_QUARTER_INTER,
                                    MODE_DCT_QUARTER_INTRA,
                                    (tw as usize).div_ceil(4),
                                    (th as usize).div_ceil(4),
                                ),
                                2 => (
                                    MODE_DCT_HALF_INTER,
                                    MODE_DCT_HALF_INTRA,
                                    (tw as usize).div_ceil(2),
                                    (th as usize).div_ceil(2),
                                ),
                                _ => (MODE_DCT_INTER, MODE_DCT_INTRA, tw as usize, th as usize),
                            }
                        };
                        let luma_bx = scaled_w.div_ceil(8);
                        let luma_by = scaled_h.div_ceil(8);
                        let chroma_bx = scaled_w.div_ceil(2).div_ceil(8);
                        let chroma_by = scaled_h.div_ceil(2).div_ceil(8);
                        let num_luma = luma_bx * luma_by;
                        let num_chroma = chroma_bx * chroma_by;
                        let luma_end = q_blocks_base + num_luma * 32;
                        let cb_end = luma_end + num_chroma * 32;
                        let cr_end = cb_end + num_chroma * 32;

                        let emit_spectral_base = allow_spectral
                            && eff_scale == 1
                            && !use_inter
                            && packed_blocks_have_hf(
                                &qblocks_flat[q_blocks_base..cr_end],
                                num_luma + 2 * num_chroma,
                            );

                        tiles_slice[tidx].fidelity = if emit_spectral_base {
                            TileFidelity::SpectralBase {
                                q: tile_eff_q,
                                scc: is_scc_dct || is_scc_hint,
                            }
                        } else {
                            match eff_scale {
                                4 => TileFidelity::QuarterDct { scc: is_scc_hint },
                                2 => TileFidelity::HalfDct { scc: is_scc_hint },
                                _ => TileFidelity::FullDct {
                                    q: quality.max(tile_eff_q),
                                    scc: is_scc_dct || is_scc_hint,
                                },
                            }
                        };

                        if use_inter {
                            out_buf.push(mode_inter | mv_flag);
                            if mv_flag == MODE_FLAG_LOCAL_MV {
                                let ldx = ((mv_word >> 8) & 0xFF) as u8;
                                let ldy = ((mv_word >> 16) & 0xFF) as u8;
                                out_buf.push(ldx);
                                out_buf.push(ldy);
                                tiles_slice[tidx].last_mv_hpel = (ldx as i8, ldy as i8);
                                any_local_mv = true;
                            } else {
                                tiles_slice[tidx].last_mv_hpel = (0, 0);
                            }
                        } else {
                            tiles_slice[tidx].last_mv_hpel = (0, 0);
                            out_buf.push(if emit_spectral_base {
                                mode_intra | MODE_FLAG_SPECTRAL_BASE
                            } else {
                                mode_intra
                            });
                        }
                        if allow_aq && eff_scale == 1 && !is_scc_dct {
                            out_buf.push(aq_delta as u8);
                        }
                        if is_scc_dct {
                            out_buf.push(alpha_cb);
                            out_buf.push(alpha_cr);
                        }

                        if emit_spectral_base {
                            encode_plane_packed_spectral_base(
                                &qblocks_flat[q_blocks_base..luma_end],
                                luma_bx,
                                luma_by,
                                out_buf,
                            );
                            encode_plane_packed_spectral_base(
                                &qblocks_flat[luma_end..cb_end],
                                chroma_bx,
                                chroma_by,
                                out_buf,
                            );
                            encode_plane_packed_spectral_base(
                                &qblocks_flat[cb_end..cr_end],
                                chroma_bx,
                                chroma_by,
                                out_buf,
                            );
                            spectral_pending.insert(
                                tidx,
                                EncoderSpectralTile {
                                    quality: tile_eff_q,
                                    is_scc: is_scc_dct,
                                    alpha_cb: alpha_cb as i8,
                                    alpha_cr: alpha_cr as i8,
                                    q_words: qblocks_flat[q_blocks_base..cr_end].to_vec(),
                                },
                            );
                        } else {
                            encode_plane_packed(
                                &qblocks_flat[q_blocks_base..luma_end],
                                luma_bx,
                                luma_by,
                                out_buf,
                            );
                            encode_plane_packed(
                                &qblocks_flat[luma_end..cb_end],
                                chroma_bx,
                                chroma_by,
                                out_buf,
                            );
                            encode_plane_packed(
                                &qblocks_flat[cb_end..cr_end],
                                chroma_bx,
                                chroma_by,
                                out_buf,
                            );
                        }
                    } else if !wants_lossy && is_solid {
                        spectral_pending.remove(&tidx);
                        row_cache.advance_tile(tx as u32, ty as u32);
                        out_buf.extend_from_slice(&(tx as u16).to_le_bytes());
                        out_buf.extend_from_slice(&(ty as u16).to_le_bytes());
                        write_solid_tile(solid_px, is_opaque, &mut row_cache, out_buf);
                        tiles_slice[tidx].fidelity = TileFidelity::Lossless;
                        tiles_slice[tidx].last_mv_hpel = (0, 0);
                    } else if !wants_lossy {
                        row_cache.advance_tile(tx as u32, ty as u32);
                        out_buf.extend_from_slice(&(tx as u16).to_le_bytes());
                        out_buf.extend_from_slice(&(ty as u16).to_le_bytes());
                        let ex_base = (cmd.extract_idx as usize) * 32768;
                        let cur_tile = &extract_bytes[ex_base..ex_base + 16384];
                        let ref_tile = &extract_bytes[ex_base + 16384..ex_base + 32768];
                        if cmd_idx >= num_changed && cmd_idx < settled_s1_end {
                            // Stage-1 settled refinement: emit cached Spectral Pass 2 HF if
                            // pending, else upgrade Half/Quarter-Res -> Full-Res at packet quality.
                            let mut ref_local = [0u8; 16384];
                            if let Some(spec) = spectral_pending.remove(&tidx) {
                                emit_and_reconstruct_spectral_hf_tile(
                                    &spec,
                                    tw,
                                    th,
                                    &mut ref_local,
                                    64,
                                    0,
                                    0,
                                    out_buf,
                                );
                                tiles_slice[tidx].fidelity = TileFidelity::FullDct {
                                    q: spec.quality.max(74),
                                    scc: spec.is_scc,
                                };
                            } else {
                                ref_local.copy_from_slice(ref_tile);
                                let scc_hint =
                                    tiles_slice[tidx].fidelity.is_scc_hint() || is_scc_hint;
                                write_fullres_dct_refinement_tile(
                                    &mut ref_local,
                                    cur_tile,
                                    64,
                                    0,
                                    0,
                                    tw,
                                    th,
                                    scc_hint,
                                    allow_aq,
                                    &luma_q,
                                    &chroma_q,
                                    out_buf,
                                );
                                tiles_slice[tidx].fidelity = TileFidelity::FullDct {
                                    q: quality,
                                    scc: scc_hint,
                                };
                            }
                            tiles_slice[tidx].motion_streak = 0;
                            tiles_slice[tidx].last_mv_hpel = (0, 0);
                            any_lossy = true;
                            alpha_scatter_rects.push(vram::TileRect { x0, y0, tw, th });
                            alpha_scatter_pixels.extend_from_slice(&ref_local);
                        } else if cmd_idx >= settled_s1_end {
                            spectral_pending.remove(&tidx);
                            if tw == TILE_SIZE && th == TILE_SIZE {
                                if let Some(slot) = tile_cache.lookup_tile64(cur_tile) {
                                    out_buf.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                                    out_buf.extend_from_slice(&slot.to_le_bytes());
                                    tiles_slice[tidx].motion_streak = 0;
                                    tiles_slice[tidx].last_mv_hpel = (0, 0);
                                    tiles_slice[tidx].fidelity = TileFidelity::Lossless;
                                    continue;
                                }
                            }
                            let mode_pos = out_buf.len();
                            // Stage-2 settled refinement: lossless residual against client preview.
                            refine_ref_local.clear();
                            refine_ref_local.extend_from_slice(ref_tile);
                            write_lossless_refinement_tile(
                                &mut refine_ref_local,
                                cur_tile,
                                64,
                                0,
                                0,
                                tw,
                                th,
                                &mut row_cache,
                                &mut refine_samples,
                                out_buf,
                            );
                            if tw == TILE_SIZE
                                && th == TILE_SIZE
                                && is_cacheable_lossless_mode(out_buf[mode_pos])
                            {
                                tile_cache.insert_tile64(cur_tile, true);
                            }
                            tiles_slice[tidx].motion_streak = 0;
                            tiles_slice[tidx].last_mv_hpel = (0, 0);
                            tiles_slice[tidx].fidelity = TileFidelity::Lossless;
                        } else if !is_keyframe && (sflags & vram::SCAN_FLAG_STRONG_MOTION) == 0 {
                            spectral_pending.remove(&tidx);
                            if tw == TILE_SIZE && th == TILE_SIZE {
                                if let Some(slot) = tile_cache.lookup_tile64(cur_tile) {
                                    out_buf.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                                    out_buf.extend_from_slice(&slot.to_le_bytes());
                                    tiles_slice[tidx].last_mv_hpel = (0, 0);
                                    tiles_slice[tidx].fidelity = TileFidelity::Lossless;
                                    continue;
                                }
                            }
                            let mode_pos = out_buf.len();
                            // Subtle +/-1..3 update (e.g. YouTube ambient glow): signed modular
                            // Golomb-Rice residual compresses 5-10x smaller than bitwise XOR.
                            refine_ref_local.clear();
                            refine_ref_local.extend_from_slice(ref_tile);
                            write_lossless_refinement_tile(
                                &mut refine_ref_local,
                                cur_tile,
                                64,
                                0,
                                0,
                                tw,
                                th,
                                &mut row_cache,
                                &mut refine_samples,
                                out_buf,
                            );
                            if tw == TILE_SIZE
                                && th == TILE_SIZE
                                && is_cacheable_lossless_mode(out_buf[mode_pos])
                            {
                                tile_cache.insert_tile64(cur_tile, true);
                            }
                            tiles_slice[tidx].last_mv_hpel = (0, 0);
                            tiles_slice[tidx].fidelity = TileFidelity::Lossless;
                        } else {
                            spectral_pending.remove(&tidx);
                            if !is_keyframe && tw == TILE_SIZE && th == TILE_SIZE {
                                if let Some(slot) = tile_cache.lookup_tile64(cur_tile) {
                                    out_buf.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                                    out_buf.extend_from_slice(&slot.to_le_bytes());
                                    tiles_slice[tidx].fidelity = TileFidelity::Lossless;
                                    continue;
                                }
                            }
                            let mode_pos = out_buf.len();
                            let (cflags, _) = classify_cpu_tile(cur_tile, 64, 0, 0, tw, th);
                            let allow_ramp =
                                (cflags & CPU_SCAN_SCC) != 0 && !resize_active && quality > 28;
                            if let Some((ramp_lossy, ramp_recon)) = write_lossless_tile_extracted(
                                cur_tile,
                                ref_tile,
                                tw,
                                th,
                                is_keyframe,
                                allow_ramp,
                                &mut row_cache,
                                out_buf,
                            ) {
                                tiles_slice[tidx].fidelity = if ramp_lossy {
                                    TileFidelity::TextRamp
                                } else {
                                    TileFidelity::Lossless
                                };
                                any_lossy |= ramp_lossy;
                                alpha_scatter_rects.push(vram::TileRect { x0, y0, tw, th });
                                alpha_scatter_pixels.extend_from_slice(&ramp_recon);
                            } else {
                                if tw == TILE_SIZE
                                    && th == TILE_SIZE
                                    && is_cacheable_lossless_mode(out_buf[mode_pos])
                                {
                                    tile_cache.insert_tile64(cur_tile, true);
                                }
                                tiles_slice[tidx].fidelity = TileFidelity::Lossless;
                            }
                        }
                    } else {
                        spectral_pending.remove(&tidx);
                        // Video-border partial tile (16x16 sub-block mask) or semi-transparent
                        // lossy alpha tile: encode on 64x64 local buffer and scatter back to VRAM.
                        let ex_base = (cmd.extract_idx as usize) * 32768;
                        let cur_tile = &extract_bytes[ex_base..ex_base + 16384];
                        let mut ref_local = [0u8; 16384];
                        ref_local.copy_from_slice(&extract_bytes[ex_base + 16384..ex_base + 32768]);
                        let sb_dirty_mask = (sflags >> 16) as u16;
                        let sb_cols = (tw as usize).div_ceil(16);
                        let sb_rows = (th as usize).div_ceil(16);
                        let num_sbs = sb_cols * sb_rows;
                        let all_sbs_mask = if num_sbs == 16 {
                            u16::MAX
                        } else {
                            (1u16 << num_sbs) - 1
                        };
                        if !is_keyframe && sb_dirty_mask != 0 && sb_dirty_mask != all_sbs_mask {
                            // If this border tile scrolled in as Half/Quarter-Res, upgrade all
                            // quadrants to Full-Res once so the static UI half de-blurs, then
                            // crop strictly to `sb_dirty_mask` on every subsequent video frame.
                            let prev_was_scaled = matches!(
                                tiles_slice[tidx].fidelity,
                                TileFidelity::HalfDct { .. } | TileFidelity::QuarterDct { .. }
                            );
                            let eff_mask = if prev_was_scaled {
                                all_sbs_mask
                            } else {
                                sb_dirty_mask
                            };
                            row_cache.advance_tile(tx as u32, ty as u32);
                            out_buf.extend_from_slice(&(tx as u16).to_le_bytes());
                            out_buf.extend_from_slice(&(ty as u16).to_le_bytes());
                            let sb = sb_scratch
                                .get_or_insert_with(|| Box::new(SubblockDctScratch::new()));
                            write_subblock_masked_dct_inter_tile(
                                &mut ref_local,
                                cur_tile,
                                64,
                                0,
                                0,
                                tw,
                                th,
                                !is_opaque,
                                eff_mask,
                                &luma_q,
                                &chroma_q,
                                &mut sb.cur_y,
                                &mut sb.cur_cb,
                                &mut sb.cur_cr,
                                &mut sb.cur_a,
                                &mut sb.ref_y,
                                &mut sb.ref_cb,
                                &mut sb.ref_cr,
                                &mut sb.ref_a,
                                &mut sb.recon_y,
                                &mut sb.recon_cb,
                                &mut sb.recon_cr,
                                &mut sb.recon_a,
                                out_buf,
                            );
                            any_lossy = true;
                            tiles_slice[tidx].fidelity = TileFidelity::FullDct {
                                q: quality,
                                scc: is_scc_hint,
                            };
                            tiles_slice[tidx].last_mv_hpel = (0, 0);
                        } else {
                            let mut dummy_track = [tiles_slice[tidx]];
                            let mut local_lossy = false;
                            let mut local_mv_unused = false;
                            let mut spectral_unused = Vec::new();
                            let mut cache_local = Vec::new();
                            encode_tile_batch(
                                &mut ref_local,
                                None,
                                None,
                                cur_tile,
                                &mut dummy_track,
                                64,
                                64,
                                0,
                                0,
                                &[(tx, ty, 0, 0, tw, th, 0)],
                                is_keyframe,
                                lossy_keyframe,
                                resize_active,
                                quality,
                                allow_single_frame_lossy,
                                false,
                                allow_aq,
                                false,
                                false,
                                false,
                                prefer_half_res,
                                prefer_quarter_res,
                                allow_single_frame_scaled,
                                None,
                                &luma_q,
                                &chroma_q,
                                &mut row_cache,
                                None,
                                out_buf,
                                &mut local_lossy,
                                &mut local_mv_unused,
                                &mut spectral_unused,
                                &mut cache_local,
                            );
                            if !cache_local.is_empty() && tw == TILE_SIZE && th == TILE_SIZE {
                                tile_cache.insert_tile64(&ref_local, true);
                            }
                            any_lossy |= local_lossy;
                            tiles_slice[tidx].fidelity = dummy_track[0].fidelity;
                            tiles_slice[tidx].last_mv_hpel = (0, 0);
                        }
                        alpha_scatter_rects.push(vram::TileRect { x0, y0, tw, th });
                        alpha_scatter_pixels.extend_from_slice(&ref_local);
                    }
                }
                (any_lossy, any_local_mv)
            },
        );

        let (used_lossy, used_local_mv) = pass_res.context("VRAM SmartTile encode pass failed")?;

        if !alpha_scatter_rects.is_empty() {
            self.vram_state
                .as_mut()
                .unwrap()
                .scatter_recon_tiles(&alpha_scatter_rects, &alpha_scatter_pixels);
        }

        if used_local_mv {
            self.scratch_packet[1] |= FLAG_PREV_REF;
        }

        self.last_stats = EncodeFrameStats {
            gpu_tiles: num_lossy_opaque,
            extract_tiles: num_extract,
            partial_border_tiles: num_partial_border,
            settled_tiles: settled_total,
        };
        let payload = chunked_payload
            .unwrap_or_else(|| compress_packet_adaptive(&self.scratch_packet, used_lossy));
        Ok(SmartTilePacket {
            is_keyframe,
            used_lossy,
            had_copy_rect: frame_mv.is_some(),
            dirty_tiles: dirty_tile_count,
            payload,
        })
    }

    /// Encode a progressive refinement chunk for up to `max_tiles` tiles, stopping early once the
    /// compressed packet approaches `max_compressed_bytes`.
    ///
    /// - **Stage 1 (`RefreshStage::FastDct`)**: When any tile is Half-Res, Quarter-Res, or low-Q
    ///   (`Q < 74`), upgrades those tiles in hierarchical 4x4 Bayer order (SCC UI/text first) to
    ///   crisp Full-Res `Q80` `MODE_DCT(_SCC)_INTER` (`used_lossy = true`).
    /// - **Stage 2 (`RefreshStage::Lossless`)**: Refines remaining lossy / `TextRamp` tiles in
    ///   hierarchical 4x4 Bayer order to 100% bit-exact lossless (`used_lossy = false`).
    /// - Returns `None` once every tile is lossless.
    pub fn encode_lossless_refresh(
        &mut self,
        max_tiles: usize,
        max_compressed_bytes: usize,
    ) -> Option<SmartTilePacket> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        let stage = self.pending_refresh_stage()?;
        let tile_limit = max_tiles.max(1);
        let byte_budget = max_compressed_bytes.max(16 * 1024);
        let cols = self.width.div_ceil(TILE_SIZE) as usize;
        let rows = self.height.div_ceil(TILE_SIZE) as usize;

        match stage {
            RefreshStage::FastDct => {
                self.encode_stage1_dct_refresh(cols, rows, tile_limit, byte_budget)
            }
            RefreshStage::Lossless => {
                self.encode_stage2_lossless_refresh(cols, rows, tile_limit, byte_budget)
            }
        }
    }

    fn collect_refresh_candidates(
        &self,
        cols: usize,
        rows: usize,
        stage: RefreshStage,
        tile_limit: usize,
    ) -> Vec<(usize, usize, u32, u32, u32, u32, usize)> {
        let mut cands: Vec<(bool, u32, usize, usize, u32, u32, u32, u32, usize)> = Vec::new();
        for ty in 0..rows {
            let y0 = (ty as u32) * TILE_SIZE;
            let th = (self.height - y0).min(TILE_SIZE);
            for tx in 0..cols {
                let tidx = ty * cols + tx;
                let fid = self.tiles[tidx].fidelity;
                let eligible = match stage {
                    RefreshStage::FastDct => fid.needs_stage1_dct(),
                    RefreshStage::Lossless => fid.is_lossy(),
                };
                if !eligible {
                    continue;
                }
                let x0 = (tx as u32) * TILE_SIZE;
                let tw = (self.width - x0).min(TILE_SIZE);
                cands.push((
                    !fid.is_scc_hint(),
                    bayer_rank_2d(tx, ty),
                    tx,
                    ty,
                    x0,
                    y0,
                    tw,
                    th,
                    tidx,
                ));
            }
        }
        cands.sort_unstable_by_key(|&(non_scc, rank, ..)| (non_scc, rank));
        cands
            .into_iter()
            .take(tile_limit)
            .map(|(_, _, tx, ty, x0, y0, tw, th, tidx)| (tx, ty, x0, y0, tw, th, tidx))
            .collect()
    }

    fn encode_stage1_dct_refresh(
        &mut self,
        cols: usize,
        rows: usize,
        tile_limit: usize,
        byte_budget: usize,
    ) -> Option<SmartTilePacket> {
        let luma_q = build_quant_table(&BASE_LUMA_QUANT, STAGE1_DCT_QUALITY);
        let chroma_q = build_quant_table(&BASE_CHROMA_QUANT, STAGE1_DCT_QUALITY);

        #[cfg(feature = "gpu-encoder")]
        if self.vram_resident {
            let vram_batch_limit = if self.vram_stage1_bytes_per_tile == 0 {
                tile_limit.min(32)
            } else {
                (byte_budget / self.vram_stage1_bytes_per_tile.max(96))
                    .clamp(16.min(tile_limit), tile_limit)
            };
            let candidates = self.collect_refresh_candidates(
                cols,
                rows,
                RefreshStage::FastDct,
                vram_batch_limit,
            );
            if candidates.is_empty() {
                return None;
            }
            let vram_state = self.vram_state.as_mut()?;

            let mut spectral_cands = Vec::new();
            let mut normal_cands = Vec::new();
            for &cand in &candidates {
                if self.spectral_pending.contains_key(&cand.6) {
                    spectral_cands.push(cand);
                } else {
                    normal_cands.push(cand);
                }
            }

            let refresh_count = candidates.len();
            self.scratch_packet.clear();
            self.scratch_packet.push(PACKET_VERSION);
            self.scratch_packet.push(0);
            self.scratch_packet.push(STAGE1_DCT_QUALITY);
            self.scratch_packet.push(0);
            self.scratch_packet
                .extend_from_slice(&(refresh_count as u32).to_le_bytes());

            let mut alpha_scatter_rects: Vec<vram::TileRect> = Vec::new();
            let mut alpha_scatter_pixels: Vec<u8> = Vec::new();

            // Spectral Pass 2 (HF 10..64) needs ZERO GPU forward DCT: serialize cached `q_words`
            // directly on CPU and scatter bit-exact reconstructed tiles back to VRAM `ref_buf`.
            for &(tx, ty, x0, y0, tw, th, tidx) in &spectral_cands {
                if let Some(spec) = self.spectral_pending.remove(&tidx) {
                    self.scratch_packet
                        .extend_from_slice(&(tx as u16).to_le_bytes());
                    self.scratch_packet
                        .extend_from_slice(&(ty as u16).to_le_bytes());
                    let mut ref_local = [0u8; 16384];
                    emit_and_reconstruct_spectral_hf_tile(
                        &spec,
                        tw,
                        th,
                        &mut ref_local,
                        64,
                        0,
                        0,
                        &mut self.scratch_packet,
                    );
                    self.tiles[tidx].fidelity = TileFidelity::FullDct {
                        q: spec.quality.max(74),
                        scc: spec.is_scc,
                    };
                    alpha_scatter_rects.push(vram::TileRect { x0, y0, tw, th });
                    alpha_scatter_pixels.extend_from_slice(&ref_local);
                }
            }

            if !normal_cands.is_empty() {
                let mut cmds = Vec::with_capacity(normal_cands.len());
                let mut num_lossy_opaque = 0usize;
                let mut num_extract = 0usize;
                let mut next_q_word_offset = 0u32;
                for &(_tx, _ty, x0, y0, tw, th, tidx) in &normal_cands {
                    let sflags = vram_state.scan_flags(tidx);
                    let is_opaque = (sflags & vram::SCAN_FLAG_OPAQUE) != 0;
                    let is_scc = self.tiles[tidx].fidelity.is_scc_hint()
                        || (sflags & vram::SCAN_FLAG_SCC) != 0;
                    let mut cflags = vram::CMD_FLAG_WANTS_LOSSY;
                    if is_opaque {
                        cflags |= vram::CMD_FLAG_OPAQUE;
                    }
                    if is_scc {
                        cflags |= vram::CMD_FLAG_SCC;
                    }
                    let (batch_idx, extract_idx, q_word_offset) = if is_opaque {
                        let q_off = next_q_word_offset;
                        next_q_word_offset += vram::qblocks_words_per_tile(1) as u32;
                        let b = num_lossy_opaque as u32;
                        num_lossy_opaque += 1;
                        (b, u32::MAX, q_off)
                    } else {
                        let e = num_extract as u32;
                        num_extract += 1;
                        (u32::MAX, e, 0)
                    };
                    cmds.push(vram::VramTileCmd {
                        x0,
                        y0,
                        tw,
                        th,
                        flags: cflags,
                        batch_idx,
                        extract_idx,
                        q_word_offset,
                    });
                }

                let out_buf = &mut self.scratch_packet;
                let tiles_slice = &mut self.tiles;

                vram_state.execute_encode_pass(
                    &cmds,
                    num_lossy_opaque,
                    num_extract,
                    1,
                    false,
                    false,
                    STAGE1_DCT_QUALITY,
                    None,
                    false,
                    &luma_q,
                    &chroma_q,
                    |_mv_res, qblocks_flat, extract_bytes| {
                        for (cmd_idx, &(tx, ty, x0, y0, tw, th, tidx)) in
                            normal_cands.iter().enumerate()
                        {
                            let cmd = cmds[cmd_idx];
                            let is_opaque = (cmd.flags & vram::CMD_FLAG_OPAQUE) != 0;
                            let is_scc_hint = (cmd.flags & vram::CMD_FLAG_SCC) != 0;
                            out_buf.extend_from_slice(&(tx as u16).to_le_bytes());
                            out_buf.extend_from_slice(&(ty as u16).to_le_bytes());

                            if is_opaque {
                                let q_tile_base = cmd.q_word_offset as usize;
                                let q_hdr = qblocks_flat[q_tile_base] as u32;
                                let use_inter = (q_hdr & 1) != 0;
                                let is_scc_dct = (q_hdr & 2) != 0;
                                let alpha_cb = ((q_hdr >> 8) & 0xFF) as u8;
                                let alpha_cr = ((q_hdr >> 16) & 0xFF) as u8;
                                let q_blocks_base = q_tile_base + 1;

                                let luma_bx = (tw as usize).div_ceil(8);
                                let luma_by = (th as usize).div_ceil(8);
                                let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                                let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                                let num_luma = luma_bx * luma_by;
                                let num_chroma = chroma_bx * chroma_by;

                                if use_inter {
                                    out_buf.push(if is_scc_dct {
                                        MODE_DCT_SCC_INTER
                                    } else {
                                        MODE_DCT_INTER
                                    });
                                } else {
                                    out_buf.push(if is_scc_dct {
                                        MODE_DCT_SCC_INTRA
                                    } else {
                                        MODE_DCT_INTRA
                                    });
                                }
                                if is_scc_dct {
                                    out_buf.push(alpha_cb);
                                    out_buf.push(alpha_cr);
                                }

                                let luma_end = q_blocks_base + num_luma * 32;
                                let cb_end = luma_end + num_chroma * 32;
                                let cr_end = cb_end + num_chroma * 32;
                                encode_plane_packed(
                                    &qblocks_flat[q_blocks_base..luma_end],
                                    luma_bx,
                                    luma_by,
                                    out_buf,
                                );
                                encode_plane_packed(
                                    &qblocks_flat[luma_end..cb_end],
                                    chroma_bx,
                                    chroma_by,
                                    out_buf,
                                );
                                encode_plane_packed(
                                    &qblocks_flat[cb_end..cr_end],
                                    chroma_bx,
                                    chroma_by,
                                    out_buf,
                                );
                                tiles_slice[tidx].fidelity = TileFidelity::FullDct {
                                    q: STAGE1_DCT_QUALITY,
                                    scc: is_scc_dct || is_scc_hint,
                                };
                            } else {
                                let ex_base = (cmd.extract_idx as usize) * 32768;
                                let cur_tile = &extract_bytes[ex_base..ex_base + 16384];
                                let mut ref_local = [0u8; 16384];
                                ref_local.copy_from_slice(
                                    &extract_bytes[ex_base + 16384..ex_base + 32768],
                                );
                                write_fullres_dct_refinement_tile(
                                    &mut ref_local,
                                    cur_tile,
                                    64,
                                    0,
                                    0,
                                    tw,
                                    th,
                                    is_scc_hint,
                                    false,
                                    &luma_q,
                                    &chroma_q,
                                    out_buf,
                                );
                                tiles_slice[tidx].fidelity = TileFidelity::FullDct {
                                    q: STAGE1_DCT_QUALITY,
                                    scc: is_scc_hint,
                                };
                                alpha_scatter_rects.push(vram::TileRect { x0, y0, tw, th });
                                alpha_scatter_pixels.extend_from_slice(&ref_local);
                            }
                        }
                    },
                )?;
            }

            if !alpha_scatter_rects.is_empty() {
                vram_state.scatter_recon_tiles(&alpha_scatter_rects, &alpha_scatter_pixels);
            }

            let payload = compress_packet_adaptive(&self.scratch_packet, true);
            self.vram_stage1_bytes_per_tile = (payload.len() / refresh_count.max(1)).max(96);
            return Some(SmartTilePacket {
                is_keyframe: false,
                used_lossy: true,
                had_copy_rect: false,
                dirty_tiles: refresh_count,
                payload,
            });
        }

        let candidates =
            self.collect_refresh_candidates(cols, rows, RefreshStage::FastDct, tile_limit);
        if candidates.is_empty() {
            return None;
        }

        self.scratch_packet.clear();
        self.scratch_packet.push(PACKET_VERSION);
        self.scratch_packet.push(0);
        self.scratch_packet.push(STAGE1_DCT_QUALITY);
        self.scratch_packet.push(0);
        self.scratch_packet.extend_from_slice(&0u32.to_le_bytes());

        let mut refresh_count = 0usize;
        let mut next_check_raw_len = byte_budget;
        let mut ready_payload: Option<Vec<u8>> = None;

        for &(tx, ty, x0, y0, tw, th, tidx) in &candidates {
            self.scratch_packet
                .extend_from_slice(&(tx as u16).to_le_bytes());
            self.scratch_packet
                .extend_from_slice(&(ty as u16).to_le_bytes());
            if let Some(spec) = self.spectral_pending.remove(&tidx) {
                emit_and_reconstruct_spectral_hf_tile(
                    &spec,
                    tw,
                    th,
                    &mut self.ref_bgra,
                    self.width,
                    x0,
                    y0,
                    &mut self.scratch_packet,
                );
                self.tiles[tidx].fidelity = TileFidelity::FullDct {
                    q: spec.quality.max(74),
                    scc: spec.is_scc,
                };
            } else {
                let is_scc = self.tiles[tidx].fidelity.is_scc_hint();
                write_fullres_dct_refinement_tile(
                    &mut self.ref_bgra,
                    &self.source_bgra,
                    self.width,
                    x0,
                    y0,
                    tw,
                    th,
                    is_scc,
                    false,
                    &luma_q,
                    &chroma_q,
                    &mut self.scratch_packet,
                );
                self.tiles[tidx].fidelity = TileFidelity::FullDct {
                    q: STAGE1_DCT_QUALITY,
                    scc: is_scc,
                };
            }
            refresh_count += 1;

            if self.scratch_packet.len() >= next_check_raw_len {
                self.scratch_packet[4..8].copy_from_slice(&(refresh_count as u32).to_le_bytes());
                let compressed = compress_packet_adaptive(&self.scratch_packet, true);
                if compressed.len() >= byte_budget {
                    ready_payload = Some(compressed);
                    break;
                }
                let remaining_comp = byte_budget - compressed.len();
                let raw_per_comp =
                    (self.scratch_packet.len() / compressed.len().max(1)).clamp(1, 32);
                let extra_raw = (remaining_comp * raw_per_comp).max(16 * 1024);
                next_check_raw_len = self.scratch_packet.len() + extra_raw;
            }
        }
        if refresh_count == 0 {
            return None;
        }

        let payload = match ready_payload {
            Some(p) => p,
            None => {
                self.scratch_packet[4..8].copy_from_slice(&(refresh_count as u32).to_le_bytes());
                compress_packet_adaptive(&self.scratch_packet, true)
            }
        };
        Some(SmartTilePacket {
            is_keyframe: false,
            used_lossy: true,
            had_copy_rect: false,
            dirty_tiles: refresh_count,
            payload,
        })
    }

    fn encode_stage2_lossless_refresh(
        &mut self,
        cols: usize,
        rows: usize,
        tile_limit: usize,
        byte_budget: usize,
    ) -> Option<SmartTilePacket> {
        let candidates =
            self.collect_refresh_candidates(cols, rows, RefreshStage::Lossless, tile_limit);
        if candidates.is_empty() {
            return None;
        }

        #[cfg(feature = "gpu-encoder")]
        if self.vram_resident {
            let vram_state = self.vram_state.as_mut()?;
            let rects: Vec<vram::TileRect> = candidates
                .iter()
                .map(|&(_tx, _ty, x0, y0, tw, th, _tidx)| vram::TileRect { x0, y0, tw, th })
                .collect();

            self.scratch_packet.clear();
            self.scratch_packet.push(PACKET_VERSION);
            self.scratch_packet.push(0);
            self.scratch_packet.push(80);
            self.scratch_packet.push(0);
            self.scratch_packet.extend_from_slice(&0u32.to_le_bytes());

            let scratch_packet = &mut self.scratch_packet;
            let tiles_slice = &mut self.tiles;
            let tile_cache = &mut self.tile_cache;
            let mut refresh_count = 0usize;
            let mut ready_payload: Option<Vec<u8>> = None;

            vram_state.gather_refresh_tiles(&rects, |extract_bytes| {
                let mut next_check_raw_len = byte_budget;
                let mut residual_samples =
                    Vec::with_capacity((TILE_SIZE as usize) * (TILE_SIZE as usize) * 4);
                let mut ref_local = [0u8; 16384];
                let mut row_cache = RowColorCache::new();

                for (idx, &(tx, ty, _x0, _y0, tw, th, tidx)) in candidates.iter().enumerate() {
                    row_cache.advance_tile(tx as u32, ty as u32);
                    let ex_base = idx * 32768;
                    let cur_tile = &extract_bytes[ex_base..ex_base + 16384];
                    ref_local.copy_from_slice(&extract_bytes[ex_base + 16384..ex_base + 32768]);

                    scratch_packet.extend_from_slice(&(tx as u16).to_le_bytes());
                    scratch_packet.extend_from_slice(&(ty as u16).to_le_bytes());
                    if tw == TILE_SIZE && th == TILE_SIZE {
                        if let Some(slot) = tile_cache.lookup_tile64(cur_tile) {
                            scratch_packet.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                            scratch_packet.extend_from_slice(&slot.to_le_bytes());
                            tiles_slice[tidx].fidelity = TileFidelity::Lossless;
                            tiles_slice[tidx].motion_streak = 0;
                            refresh_count += 1;
                            continue;
                        }
                    }
                    let mode_pos = scratch_packet.len();
                    write_lossless_refinement_tile(
                        &mut ref_local,
                        cur_tile,
                        64,
                        0,
                        0,
                        tw,
                        th,
                        &mut row_cache,
                        &mut residual_samples,
                        scratch_packet,
                    );
                    if tw == TILE_SIZE
                        && th == TILE_SIZE
                        && is_cacheable_lossless_mode(scratch_packet[mode_pos])
                    {
                        tile_cache.insert_tile64(cur_tile, true);
                    }
                    tiles_slice[tidx].fidelity = TileFidelity::Lossless;
                    tiles_slice[tidx].motion_streak = 0;
                    self.spectral_pending.remove(&tidx);
                    refresh_count += 1;

                    if scratch_packet.len() >= next_check_raw_len {
                        scratch_packet[4..8].copy_from_slice(&(refresh_count as u32).to_le_bytes());
                        let compressed = lz4_flex::compress_prepend_size(scratch_packet);
                        if compressed.len() >= byte_budget {
                            let final_pkt = rans::compress_lz4_body_with_rans(
                                scratch_packet.len(),
                                &compressed,
                            )
                            .unwrap_or(compressed);
                            ready_payload = Some(final_pkt);
                            break;
                        }
                        let remaining_comp = byte_budget - compressed.len();
                        let raw_per_comp =
                            (scratch_packet.len() / compressed.len().max(1)).clamp(1, 32);
                        let extra_raw = (remaining_comp * raw_per_comp).max(16 * 1024);
                        next_check_raw_len = scratch_packet.len() + extra_raw;
                    }
                }
            })?;

            if refresh_count == 0 {
                return None;
            }
            vram_state.commit_cur_to_ref_tiles(&rects[..refresh_count]);
            if !self.has_pending_lossless_refresh() {
                self.in_half_res = false;
                self.in_quarter_res = false;
                self.no_scroll_streak = 0;
                self.full_screen_video_streak = 0;
                self.last_full_screen_motion = None;
                self.vram_stage1_bytes_per_tile = 0;
            }
            let payload = match ready_payload {
                Some(p) => p,
                None => {
                    self.scratch_packet[4..8]
                        .copy_from_slice(&(refresh_count as u32).to_le_bytes());
                    compress_packet_adaptive(&self.scratch_packet, false)
                }
            };
            return Some(SmartTilePacket {
                is_keyframe: false,
                used_lossy: false,
                had_copy_rect: false,
                dirty_tiles: refresh_count,
                payload,
            });
        }

        self.scratch_packet.clear();
        self.scratch_packet.push(PACKET_VERSION);
        self.scratch_packet.push(0); // not keyframe
        self.scratch_packet.push(80);
        self.scratch_packet.push(0); // 0 copy rects
        self.scratch_packet.extend_from_slice(&0u32.to_le_bytes()); // patched once tile count is known

        let mut refresh_count = 0usize;
        let mut next_check_raw_len = byte_budget;
        let mut ready_payload: Option<Vec<u8>> = None;
        let mut residual_samples =
            Vec::with_capacity((TILE_SIZE as usize) * (TILE_SIZE as usize) * 4);
        let mut row_cache = RowColorCache::new();

        let mut cache_scratch = [0u8; 16384];
        for &(tx, ty, x0, y0, tw, th, tidx) in &candidates {
            row_cache.advance_tile(tx as u32, ty as u32);
            self.scratch_packet
                .extend_from_slice(&(tx as u16).to_le_bytes());
            self.scratch_packet
                .extend_from_slice(&(ty as u16).to_le_bytes());
            if tw == TILE_SIZE && th == TILE_SIZE {
                if let Some(slot) = self.tile_cache.lookup_fb(
                    &self.source_bgra,
                    self.width,
                    x0,
                    y0,
                    &mut cache_scratch,
                ) {
                    self.scratch_packet.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                    self.scratch_packet.extend_from_slice(&slot.to_le_bytes());
                    let _ = self.tile_cache.copy_slot_to_fb(
                        slot,
                        &mut self.ref_bgra,
                        self.width,
                        x0,
                        y0,
                    );
                    self.tiles[tidx].fidelity = TileFidelity::Lossless;
                    self.tiles[tidx].motion_streak = 0;
                    refresh_count += 1;
                    continue;
                }
            }
            let mode_pos = self.scratch_packet.len();
            write_lossless_refinement_tile(
                &mut self.ref_bgra,
                &self.source_bgra,
                self.width,
                x0,
                y0,
                tw,
                th,
                &mut row_cache,
                &mut residual_samples,
                &mut self.scratch_packet,
            );
            if tw == TILE_SIZE
                && th == TILE_SIZE
                && is_cacheable_lossless_mode(self.scratch_packet[mode_pos])
            {
                self.tile_cache
                    .insert_fb(&self.ref_bgra, self.width, x0, y0, true);
            }
            self.tiles[tidx].fidelity = TileFidelity::Lossless;
            self.tiles[tidx].motion_streak = 0;
            self.spectral_pending.remove(&tidx);
            refresh_count += 1;

            if self.scratch_packet.len() >= next_check_raw_len {
                self.scratch_packet[4..8].copy_from_slice(&(refresh_count as u32).to_le_bytes());
                let compressed = lz4_flex::compress_prepend_size(&self.scratch_packet);
                if compressed.len() >= byte_budget {
                    let final_pkt =
                        rans::compress_lz4_body_with_rans(self.scratch_packet.len(), &compressed)
                            .unwrap_or(compressed);
                    ready_payload = Some(final_pkt);
                    break;
                }
                let remaining_comp = byte_budget - compressed.len();
                let raw_per_comp =
                    (self.scratch_packet.len() / compressed.len().max(1)).clamp(1, 32);
                let extra_raw = (remaining_comp * raw_per_comp).max(16 * 1024);
                next_check_raw_len = self.scratch_packet.len() + extra_raw;
            }
        }
        if refresh_count == 0 {
            return None;
        }

        if !self.has_pending_lossless_refresh() {
            self.in_half_res = false;
            self.in_quarter_res = false;
            self.no_scroll_streak = 0;
            self.full_screen_video_streak = 0;
            self.last_full_screen_motion = None;
            if !self.source_bgra.is_empty() {
                self.source_bgra = Vec::new();
            }
        }

        let payload = match ready_payload {
            Some(p) => p,
            None => {
                self.scratch_packet[4..8].copy_from_slice(&(refresh_count as u32).to_le_bytes());
                compress_packet_adaptive(&self.scratch_packet, false)
            }
        };
        Some(SmartTilePacket {
            is_keyframe: false,
            used_lossy: false,
            had_copy_rect: false,
            dirty_tiles: refresh_count,
            payload,
        })
    }
}

/// Encode a single Full-Res `Q80` Stage-1 DCT refinement tile (`MODE_DCT(_SCC)_INTER` or `INTRA`)
/// from `cur_bgra` against `ref_bgra`, updating `ref_bgra` bit-identically to `SmartTileDecoder`.
#[allow(clippy::too_many_arguments)]
fn write_fullres_dct_refinement_tile(
    ref_bgra: &mut [u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    is_scc: bool,
    emit_aq_zero: bool,
    luma_q: &[i32; 64],
    chroma_q: &[i32; 64],
    out: &mut Vec<u8>,
) {
    let has_alpha = !tile_is_opaque(cur_bgra, fb_w, x0, y0, tw, th);
    let alpha_flag = if has_alpha { MODE_FLAG_ALPHA } else { 0 };
    let mut cur_y = [0i32; 64 * 64];
    let mut cur_cb = [0i32; 32 * 32];
    let mut cur_cr = [0i32; 32 * 32];
    let mut ref_y = [0i32; 64 * 64];
    let mut ref_cb = [0i32; 32 * 32];
    let mut ref_cr = [0i32; 32 * 32];
    let mut recon_y = [0i32; 64 * 64];
    let mut recon_cb = [0i32; 32 * 32];
    let mut recon_cr = [0i32; 32 * 32];
    let mut cur_a = [0i32; 64 * 64];
    let mut ref_a = [0i32; 64 * 64];
    let mut recon_a = [0i32; 64 * 64];

    bgra_tile_to_ycbcr420(
        cur_bgra,
        fb_w,
        x0,
        y0,
        tw,
        th,
        &mut cur_y,
        &mut cur_cb,
        &mut cur_cr,
    );
    bgra_tile_to_ycbcr420(
        ref_bgra,
        fb_w,
        x0,
        y0,
        tw,
        th,
        &mut ref_y,
        &mut ref_cb,
        &mut ref_cr,
    );
    if has_alpha {
        bgra_tile_to_alpha(cur_bgra, fb_w, x0, y0, tw, th, &mut cur_a);
        bgra_tile_to_alpha(ref_bgra, fb_w, x0, y0, tw, th, &mut ref_a);
    }

    let use_inter = should_use_inter_tile(&cur_y, &ref_y);
    let luma_bx = (tw as usize).div_ceil(8);
    let luma_by = (th as usize).div_ceil(8);
    let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
    let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
    let apply_loop_filter = !is_scc;
    let mut cfl_patch_pos: Option<usize> = None;

    if use_inter {
        let m = if is_scc {
            MODE_DCT_SCC_INTER
        } else {
            MODE_DCT_INTER
        };
        out.push(m | alpha_flag);
        if emit_aq_zero && !is_scc {
            out.push(0);
        }
        if is_scc {
            cfl_patch_pos = Some(out.len());
            out.extend_from_slice(&[0, 0]);
        }
        encode_and_reconstruct_plane_ext(
            &cur_y,
            Some(&ref_y),
            &mut recon_y,
            64,
            luma_bx,
            luma_by,
            luma_q,
            apply_loop_filter,
            out,
        );
        encode_and_reconstruct_plane_ext(
            &cur_cb,
            Some(&ref_cb),
            &mut recon_cb,
            32,
            chroma_bx,
            chroma_by,
            chroma_q,
            apply_loop_filter,
            out,
        );
        encode_and_reconstruct_plane_ext(
            &cur_cr,
            Some(&ref_cr),
            &mut recon_cr,
            32,
            chroma_bx,
            chroma_by,
            chroma_q,
            apply_loop_filter,
            out,
        );
        if has_alpha {
            encode_and_reconstruct_plane_ext(
                &cur_a,
                Some(&ref_a),
                &mut recon_a,
                64,
                luma_bx,
                luma_by,
                luma_q,
                apply_loop_filter,
                out,
            );
        }
    } else {
        let m = if is_scc {
            MODE_DCT_SCC_INTRA
        } else {
            MODE_DCT_INTRA
        };
        out.push(m | alpha_flag);
        if emit_aq_zero && !is_scc {
            out.push(0);
        }
        if is_scc {
            cfl_patch_pos = Some(out.len());
            out.extend_from_slice(&[0, 0]);
        }
        encode_and_reconstruct_plane_ext(
            &cur_y,
            None,
            &mut recon_y,
            64,
            luma_bx,
            luma_by,
            luma_q,
            apply_loop_filter,
            out,
        );
        encode_and_reconstruct_plane_ext(
            &cur_cb,
            None,
            &mut recon_cb,
            32,
            chroma_bx,
            chroma_by,
            chroma_q,
            apply_loop_filter,
            out,
        );
        encode_and_reconstruct_plane_ext(
            &cur_cr,
            None,
            &mut recon_cr,
            32,
            chroma_bx,
            chroma_by,
            chroma_q,
            apply_loop_filter,
            out,
        );
        if has_alpha {
            encode_and_reconstruct_plane_ext(
                &cur_a,
                None,
                &mut recon_a,
                64,
                luma_bx,
                luma_by,
                luma_q,
                apply_loop_filter,
                out,
            );
        }
    }

    if let Some(patch_pos) = cfl_patch_pos {
        let (alpha_cb, alpha_cr) = fit_cfl_alphas_cpu(
            cur_bgra, fb_w, x0, y0, tw, th, &recon_y, &recon_cb, &recon_cr,
        );
        out[patch_pos] = alpha_cb as u8;
        out[patch_pos + 1] = alpha_cr as u8;
        ycbcr420_cfl_to_bgra_tile(
            &recon_y,
            &recon_cb,
            &recon_cr,
            if has_alpha { Some(&recon_a) } else { None },
            alpha_cb,
            alpha_cr,
            ref_bgra,
            fb_w,
            x0,
            y0,
            tw,
            th,
        );
    } else {
        ycbcr420_to_bgra_tile(
            &recon_y,
            &recon_cb,
            &recon_cr,
            if has_alpha { Some(&recon_a) } else { None },
            ref_bgra,
            fb_w,
            x0,
            y0,
            tw,
            th,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "gpu-encoder")]
fn encode_tiles_with_gpu(
    engine: &gpu::SmartTileGpuEngine,
    ref_bgra: &mut [u8],
    prev_ref_buf: &mut Vec<u8>,
    has_prev_ref: bool,
    prev_src_full: Option<&[u8]>,
    cur_bgra: &[u8],
    tiles: &mut [TileTrack],
    fb_w: u32,
    fb_h: u32,
    items: &[(usize, usize, u32, u32, u32, u32, usize)],
    quality: u8,
    resizing: bool,
    massive_motion: bool,
    frame_mv: Option<(i16, i16)>,
    luma_q: &[i32; 64],
    chroma_q: &[i32; 64],
    out: &mut Vec<u8>,
    on_submitted: impl FnOnce(),
) -> Option<(bool, bool, RowColorCache, Vec<(u32, u32)>)> {
    #[allow(clippy::large_enum_variant)]
    enum TilePlan {
        MvSkip {
            tx: usize,
            ty: usize,
            x0: u32,
            y0: u32,
            tw: u32,
            th: u32,
            tidx: usize,
            sx: u32,
            sy: u32,
            near_skip: bool,
        },
        GpuOpaqueLossy {
            tx: usize,
            ty: usize,
            x0: u32,
            y0: u32,
            tw: u32,
            th: u32,
            tidx: usize,
            batch_idx: usize,
        },
        CpuFallback {
            item: (usize, usize, u32, u32, u32, u32, usize),
        },
    }

    let mut plans = Vec::with_capacity(items.len());
    let mut gpu_descs = Vec::with_capacity(items.len());
    let mut needs_prev_copy_on_cpu = false;
    let rows_per_band = if items.len() >= 48 && fb_h.div_ceil(TILE_SIZE) >= 4 {
        let num_workers = std::thread::available_parallelism()
            .map(|n| n.get().min(4))
            .unwrap_or(1);
        (fb_h.div_ceil(TILE_SIZE) as usize).div_ceil(num_workers)
    } else {
        usize::MAX
    };

    for &item in items {
        let (tx, ty, x0, y0, tw, th, tidx) = item;
        let mv_src: Option<(u32, u32)> = match (has_prev_ref, frame_mv) {
            (true, Some((dx, dy))) => {
                let sx = x0 as i32 - dx as i32;
                let sy = y0 as i32 - dy as i32;
                if sx >= 0 && sy >= 0 && (sx as u32) + tw <= fb_w && (sy as u32) + th <= fb_h {
                    Some((sx as u32, sy as u32))
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some((sx, sy)) = mv_src {
            let exact = tile_equals_shifted(ref_bgra, cur_bgra, fb_w, sx, sy, x0, y0, tw, th);
            let near = !exact
                && tile_near_matches_shifted(ref_bgra, cur_bgra, fb_w, sx, sy, x0, y0, y0, tw, th);
            if exact || near {
                needs_prev_copy_on_cpu = true;
                plans.push(TilePlan::MvSkip {
                    tx,
                    ty,
                    x0,
                    y0,
                    tw,
                    th,
                    tidx,
                    sx,
                    sy,
                    near_skip: near,
                });
                continue;
            }
        }

        let (scan_flags, _) = classify_cpu_tile(cur_bgra, fb_w, x0, y0, tw, th);
        let is_solid = (scan_flags & CPU_SCAN_SOLID) != 0;
        let is_scc = (scan_flags & CPU_SCAN_SCC) != 0;
        let is_opaque = (scan_flags & CPU_SCAN_OPAQUE) != 0;
        let scc_exempt_lossy = is_scc
            && !resizing
            && quality > 28
            && (items.len() <= 64 || frame_mv.is_some())
            && (tiles[tidx].motion_streak < MOTION_STREAK_THRESHOLD || frame_mv.is_some());
        let strong_cmp_base: &[u8] = if tiles[tidx].is_lossy() {
            prev_src_full.unwrap_or(&*ref_bgra)
        } else {
            &*ref_bgra
        };
        let is_strong_tile =
            tile_has_strong_motion(strong_cmp_base, cur_bgra, fb_w, x0, y0, tw, th);
        let wants_lossy = !is_solid
            && !scc_exempt_lossy
            && (tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD
                || (massive_motion && is_strong_tile));
        let is_partial_border = if wants_lossy && is_opaque {
            let sb_cols = (tw as usize).div_ceil(16);
            let sb_rows = (th as usize).div_ceil(16);
            let num_sbs = sb_cols * sb_rows;
            let all_sbs_mask = if num_sbs == 16 {
                u16::MAX
            } else {
                (1u16 << num_sbs) - 1
            };
            let cmp_base: &[u8] = if tiles[tidx].is_lossy() {
                prev_src_full.unwrap_or(&*ref_bgra)
            } else {
                &*ref_bgra
            };
            let dm = compute_dirty_16x16_mask(cmp_base, cur_bgra, fb_w, x0, y0, y0, tw, th);
            dm != 0 && dm != all_sbs_mask
        } else {
            false
        };
        if !wants_lossy || !is_opaque || is_partial_border {
            if has_prev_ref {
                needs_prev_copy_on_cpu = true;
            }
            plans.push(TilePlan::CpuFallback { item });
            continue;
        }

        // Perform 2D motion estimation across up to 4 parallel bands when `gpu_descs.len() >= 48`.
        // `pred_x` and `pred_y` are in half-pixel (1/2-pel) units (`2 * sx + hx`, `2 * sy + hy`).
        let batch_idx = gpu_descs.len();
        gpu_descs.push(gpu::GpuTileDesc {
            x0,
            y0,
            tw,
            th,
            pred_x: x0 * 2,
            pred_y: y0 * 2,
            has_alpha: 0,
            use_inter: 1 | if is_scc { 2 } else { 0 },
        });
        plans.push(TilePlan::GpuOpaqueLossy {
            tx,
            ty,
            x0,
            y0,
            tw,
            th,
            tidx,
            batch_idx,
        });
    }

    if gpu_descs.len() < gpu::GPU_MIN_BATCH_TILES {
        return None;
    }

    if needs_prev_copy_on_cpu && (!has_prev_ref || prev_ref_buf.len() != ref_bgra.len()) {
        prev_ref_buf.resize(ref_bgra.len(), 0);
        prev_ref_buf.copy_from_slice(ref_bgra);
    }
    let prev_ref_full: Option<&[u8]> = if needs_prev_copy_on_cpu {
        Some(prev_ref_buf.as_slice())
    } else {
        None
    };

    let prepare_descs = |ref_slice: &[u8],
                         descs: &mut [gpu::GpuTileDesc]|
     -> Vec<(u8, Option<(i8, i8)>)> {
        let eval_mv_range = |slice: &mut [gpu::GpuTileDesc]| {
            let mut last_mv: (i8, i8) = (0, 0);
            let mut cur_b = usize::MAX;
            for desc in slice.iter_mut() {
                let ty = (desc.y0 / TILE_SIZE) as usize;
                let b = ty / rows_per_band;
                if b != cur_b {
                    cur_b = b;
                    last_mv = (0, 0);
                }
                let mv_src_in_bounds = if let (true, Some((dx, dy))) = (has_prev_ref, frame_mv) {
                    let sx = desc.x0 as i32 - dx as i32;
                    let sy = desc.y0 as i32 - dy as i32;
                    if sx >= 0
                        && sy >= 0
                        && (sx as u32) + desc.tw <= fb_w
                        && (sy as u32) + desc.th <= fb_h
                    {
                        Some((sx as u32, sy as u32))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((sx, sy)) = mv_src_in_bounds {
                    let mv_sad = tile_bgra_sad(
                        ref_slice, cur_bgra, fb_w, sx, sy, desc.x0, desc.y0, desc.tw, desc.th,
                    );
                    let zero_sad = tile_bgra_sad(
                        ref_slice, cur_bgra, fb_w, desc.x0, desc.y0, desc.x0, desc.y0, desc.tw,
                        desc.th,
                    );
                    if mv_sad < zero_sad {
                        desc.pred_x = sx * 2;
                        desc.pred_y = sy * 2;
                        desc.has_alpha = MODE_FLAG_MV as u32;
                    }
                } else if has_prev_ref {
                    if let Some((ldx, ldy, sx, sy)) = search_local_mv_2d(
                        ref_slice, cur_bgra, fb_w, fb_h, desc.x0, desc.y0, desc.y0, desc.tw,
                        desc.th, last_mv,
                    ) {
                        last_mv = (ldx, ldy);
                        desc.pred_x = sx;
                        desc.pred_y = sy;
                        desc.has_alpha = (MODE_FLAG_LOCAL_MV as u32)
                            | ((ldx as u8 as u32) << 8)
                            | ((ldy as u8 as u32) << 16);
                    }
                }
            }
        };

        if rows_per_band < usize::MAX && descs.len() >= 48 {
            // Split `descs` at exact band boundaries so each worker computes identical `last_local_mv` chains.
            let mut band_splits = Vec::with_capacity(4);
            let mut rem = &mut descs[..];
            let mut next_band = 1usize;
            while !rem.is_empty() && next_band < 4 {
                let split_pos = rem
                    .iter()
                    .position(|d| ((d.y0 / TILE_SIZE) as usize) >= next_band * rows_per_band);
                if let Some(pos) = split_pos {
                    let (head, tail) = rem.split_at_mut(pos);
                    if !head.is_empty() {
                        band_splits.push(head);
                    }
                    rem = tail;
                }
                next_band += 1;
            }
            if !rem.is_empty() {
                band_splits.push(rem);
            }
            let test_overrides = snapshot_test_overrides();
            std::thread::scope(|s| {
                for chunk in band_splits {
                    s.spawn(move || {
                        apply_test_overrides(test_overrides);
                        eval_mv_range(chunk);
                    });
                }
            });
        } else {
            eval_mv_range(descs);
        }

        let mut mv_info = Vec::with_capacity(descs.len());
        for d in descs.iter_mut() {
            let packed = d.has_alpha;
            d.has_alpha = 0;
            let flag = (packed & 0xFF) as u8;
            let lmv = if flag == MODE_FLAG_LOCAL_MV {
                let ldx = ((packed >> 8) & 0xFF) as u8 as i8;
                let ldy = ((packed >> 16) & 0xFF) as u8 as i8;
                Some((ldx, ldy))
            } else {
                None
            };
            mv_info.push((flag, lmv));
        }
        mv_info
    };

    let stride = fb_w as usize * 4;
    let total_rows = fb_h.div_ceil(TILE_SIZE) as usize;
    let cols = fb_w.div_ceil(TILE_SIZE) as usize;
    let mut used_lossy = false;
    let mut used_local_mv = false;
    let mut tail_cache = RowColorCache::new();
    let mut cached_tiles: Vec<(u32, u32)> = Vec::new();

    let apply_plan_range = |plan_slice: &[TilePlan],
                            batch_mv_info: &[(u8, Option<(i8, i8)>)],
                            ref_chunk: &mut [u8],
                            cur_chunk: &[u8],
                            tile_chunk: &mut [TileTrack],
                            y_offset: u32,
                            tidx_offset: usize,
                            qblocks_flat: &[i32],
                            recon_flat: &[u8],
                            row_cache: &mut RowColorCache,
                            intrabc: &mut IntraBcHashTable,
                            out_buf: &mut Vec<u8>,
                            local_lossy: &mut bool,
                            local_mv_used: &mut bool,
                            local_cache_out: &mut Vec<(u32, u32)>| {
        let unpack_blk = |words: &[i32]| -> [i32; 64] {
            let mut blk = [0i32; 64];
            for i in 0..32 {
                let w = words[i] as u32;
                blk[i * 2] = (w & 0xFFFF) as u16 as i16 as i32;
                blk[i * 2 + 1] = (w >> 16) as u16 as i16 as i32;
            }
            blk
        };

        for plan in plan_slice {
            match *plan {
                TilePlan::MvSkip {
                    tx,
                    ty,
                    x0,
                    y0,
                    tw,
                    th,
                    tidx,
                    sx,
                    sy,
                    near_skip,
                } => {
                    row_cache.advance_tile(tx as u32, ty as u32);
                    out_buf.extend_from_slice(&(tx as u16).to_le_bytes());
                    out_buf.extend_from_slice(&(ty as u16).to_le_bytes());
                    out_buf.push(MODE_MV_SKIP);
                    copy_tile_from_prev(
                        prev_ref_full.unwrap(),
                        ref_chunk,
                        fb_w,
                        sx,
                        sy,
                        x0,
                        y0 - y_offset,
                        tw,
                        th,
                    );
                    if near_skip {
                        tile_chunk[tidx - tidx_offset].fidelity = TileFidelity::TextRamp;
                        *local_lossy = true;
                    } else {
                        tile_chunk[tidx - tidx_offset].fidelity = TileFidelity::Lossless;
                    }
                }
                TilePlan::GpuOpaqueLossy {
                    tx,
                    ty,
                    x0,
                    y0,
                    tw,
                    th,
                    tidx,
                    batch_idx,
                    ..
                } => {
                    row_cache.advance_tile(tx as u32, ty as u32);
                    *local_lossy = true;
                    out_buf.extend_from_slice(&(tx as u16).to_le_bytes());
                    out_buf.extend_from_slice(&(ty as u16).to_le_bytes());

                    let (mv_flag, local_mv) = batch_mv_info[batch_idx];
                    let q_tile_base = batch_idx * 3073;
                    let q_hdr = qblocks_flat[q_tile_base] as u32;
                    let use_inter = (q_hdr & 1) != 0;
                    let is_scc_dct = (q_hdr & 2) != 0;
                    let alpha_cb = ((q_hdr >> 8) & 0xFF) as u8;
                    let alpha_cr = ((q_hdr >> 16) & 0xFF) as u8;
                    let q_blocks_base = q_tile_base + 1;

                    let luma_bx = (tw as usize).div_ceil(8);
                    let luma_by = (th as usize).div_ceil(8);
                    let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                    let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                    let num_luma = luma_bx * luma_by;
                    let num_chroma = chroma_bx * chroma_by;

                    if use_inter {
                        let m = if is_scc_dct {
                            MODE_DCT_SCC_INTER
                        } else {
                            MODE_DCT_INTER
                        };
                        out_buf.push(m | mv_flag);
                        if let Some((ldx, ldy)) = local_mv {
                            out_buf.push(ldx as u8);
                            out_buf.push(ldy as u8);
                            *local_mv_used = true;
                        }
                    } else {
                        out_buf.push(if is_scc_dct {
                            MODE_DCT_SCC_INTRA
                        } else {
                            MODE_DCT_INTRA
                        });
                    }
                    if is_scc_dct {
                        out_buf.push(alpha_cb);
                        out_buf.push(alpha_cr);
                    }

                    let mut seq_blk = 0usize;
                    let mut plane_blks = [[0i32; 64]; 64];
                    for blk_dst in plane_blks.iter_mut().take(num_luma) {
                        let s = q_blocks_base + seq_blk * 32;
                        *blk_dst = unpack_blk(&qblocks_flat[s..s + 32]);
                        seq_blk += 1;
                    }
                    encode_plane_qblocks(&mut plane_blks[..num_luma], luma_bx, luma_by, out_buf);

                    for blk_dst in plane_blks.iter_mut().take(num_chroma) {
                        let s = q_blocks_base + seq_blk * 32;
                        *blk_dst = unpack_blk(&qblocks_flat[s..s + 32]);
                        seq_blk += 1;
                    }
                    encode_plane_qblocks(
                        &mut plane_blks[..num_chroma],
                        chroma_bx,
                        chroma_by,
                        out_buf,
                    );

                    for blk_dst in plane_blks.iter_mut().take(num_chroma) {
                        let s = q_blocks_base + seq_blk * 32;
                        *blk_dst = unpack_blk(&qblocks_flat[s..s + 32]);
                        seq_blk += 1;
                    }
                    encode_plane_qblocks(
                        &mut plane_blks[..num_chroma],
                        chroma_bx,
                        chroma_by,
                        out_buf,
                    );

                    // Scatter reconstructed 64x64 BGRA tile back into `ref_chunk`.
                    let tile_byte_base = batch_idx * 4096 * 4;
                    let row_bytes = tw as usize * 4;
                    let rel_y0 = (y0 - y_offset) as usize;
                    for py in 0..(th as usize) {
                        let src_off = tile_byte_base + py * 64 * 4;
                        let dst_off = (rel_y0 + py) * stride + (x0 as usize) * 4;
                        ref_chunk[dst_off..dst_off + row_bytes]
                            .copy_from_slice(&recon_flat[src_off..src_off + row_bytes]);
                    }
                    tile_chunk[tidx - tidx_offset].fidelity = TileFidelity::FullDct {
                        q: quality,
                        scc: is_scc_dct,
                    };
                }
                TilePlan::CpuFallback { item } => {
                    let prev_src_chunk = prev_src_full.map(|s| {
                        let start = (y_offset as usize) * stride;
                        &s[start..start + cur_chunk.len()]
                    });
                    let mut spectral_unused = Vec::new();
                    encode_tile_batch(
                        ref_chunk,
                        prev_ref_full,
                        prev_src_chunk,
                        cur_chunk,
                        tile_chunk,
                        fb_w,
                        fb_h,
                        y_offset,
                        tidx_offset,
                        std::slice::from_ref(&item),
                        false,
                        false,
                        resizing,
                        quality,
                        massive_motion,
                        false,
                        false,
                        false,
                        false,
                        false,
                        false,
                        false,
                        false,
                        frame_mv,
                        luma_q,
                        chroma_q,
                        row_cache,
                        Some(intrabc),
                        out_buf,
                        local_lossy,
                        local_mv_used,
                        &mut spectral_unused,
                        local_cache_out,
                    );
                }
            }
        }
    };

    let plan_ty = |p: &TilePlan| -> usize {
        match *p {
            TilePlan::MvSkip { ty, .. } => ty,
            TilePlan::GpuOpaqueLossy { ty, .. } => ty,
            TilePlan::CpuFallback { item } => item.1,
        }
    };

    engine.encode_fullres_tiles_batch_with(
        cur_bgra,
        ref_bgra,
        prev_ref_full,
        fb_w,
        fb_h,
        &mut gpu_descs,
        luma_q,
        chroma_q,
        prepare_descs,
        on_submitted,
        |ref_bgra, batch_mv_info, qblocks_flat, recon_flat| {
            let mv_info_ref = batch_mv_info.as_slice();
            if rows_per_band < usize::MAX && plans.len() >= 48 {
                let num_workers = total_rows.div_ceil(rows_per_band).max(1);
                let mut band_slices = Vec::with_capacity(num_workers);
                let mut ref_rem = &mut ref_bgra[..];
                let mut tile_rem = &mut tiles[..];
                let mut plan_rem = &plans[..];
                let mut start_row = 0usize;

                while start_row < total_rows {
                    let end_row = (start_row + rows_per_band).min(total_rows);
                    let y_offset = (start_row as u32) * TILE_SIZE;
                    let y_end = ((end_row as u32) * TILE_SIZE).min(fb_h);
                    let byte_len = ((y_end - y_offset) as usize) * stride;
                    let (ref_chunk, next_ref) = ref_rem.split_at_mut(byte_len);
                    ref_rem = next_ref;

                    let tile_len = (end_row - start_row) * cols;
                    let (tile_chunk, next_tiles) = tile_rem.split_at_mut(tile_len);
                    tile_rem = next_tiles;

                    let split_pos = plan_rem
                        .iter()
                        .position(|p| plan_ty(p) >= end_row)
                        .unwrap_or(plan_rem.len());
                    let (plan_chunk, next_plans) = plan_rem.split_at(split_pos);
                    plan_rem = next_plans;

                    let cur_start_byte = (y_offset as usize) * stride;
                    let cur_chunk = &cur_bgra[cur_start_byte..cur_start_byte + byte_len];
                    band_slices.push((
                        plan_chunk,
                        ref_chunk,
                        cur_chunk,
                        tile_chunk,
                        y_offset,
                        start_row * cols,
                    ));
                    start_row = end_row;
                }

                let test_overrides = snapshot_test_overrides();
                let mut band_outputs = Vec::with_capacity(band_slices.len());
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(band_slices.len());
                    for (plan_chunk, ref_chunk, cur_chunk, tile_chunk, y_offset, tidx_offset) in
                        band_slices
                    {
                        handles.push(s.spawn(move || {
                            apply_test_overrides(test_overrides);
                            let mut local_out = Vec::with_capacity(plan_chunk.len() * 512);
                            let mut l_lossy = false;
                            let mut l_mv = false;
                            let mut band_cache = RowColorCache::new();
                            let mut band_ibc = Box::new(IntraBcHashTable::new());
                            let mut band_cached = Vec::new();
                            apply_plan_range(
                                plan_chunk,
                                mv_info_ref,
                                ref_chunk,
                                cur_chunk,
                                tile_chunk,
                                y_offset,
                                tidx_offset,
                                qblocks_flat,
                                recon_flat,
                                &mut band_cache,
                                &mut band_ibc,
                                &mut local_out,
                                &mut l_lossy,
                                &mut l_mv,
                                &mut band_cached,
                            );
                            (local_out, l_lossy, l_mv, band_cache, band_cached)
                        }));
                    }
                    for h in handles {
                        band_outputs.push(h.join().expect("SmartTile RLE worker panicked"));
                    }
                });

                for (chunk_out, l_lossy, l_mv, band_cache, band_cached) in band_outputs {
                    if !chunk_out.is_empty() {
                        tail_cache = band_cache;
                    }
                    out.extend_from_slice(&chunk_out);
                    used_lossy |= l_lossy;
                    used_local_mv |= l_mv;
                    cached_tiles.extend(band_cached);
                }
            } else {
                let mut single_ibc = Box::new(IntraBcHashTable::new());
                apply_plan_range(
                    &plans,
                    mv_info_ref,
                    ref_bgra,
                    cur_bgra,
                    tiles,
                    0,
                    0,
                    qblocks_flat,
                    recon_flat,
                    &mut tail_cache,
                    &mut single_ibc,
                    out,
                    &mut used_lossy,
                    &mut used_local_mv,
                    &mut cached_tiles,
                );
            }
        },
    )?;

    Some((used_lossy, used_local_mv, tail_cache, cached_tiles))
}

#[allow(clippy::too_many_arguments)]
fn encode_tile_batch(
    ref_bgra: &mut [u8],
    prev_ref_full: Option<&[u8]>,
    prev_src_chunk: Option<&[u8]>,
    cur_bgra: &[u8],
    tiles: &mut [TileTrack],
    fb_w: u32,
    fb_h: u32,
    y_offset: u32,
    tidx_offset: usize,
    items: &[(usize, usize, u32, u32, u32, u32, usize)],
    is_keyframe: bool,
    lossy_keyframe: bool,
    resizing: bool,
    quality: u8,
    massive_motion: bool,
    allow_spectral: bool,
    allow_aq: bool,
    allow_var_tx: bool,
    allow_inter_var_tx: bool,
    allow_chroma_444: bool,
    prefer_half_res: bool,
    prefer_quarter_res: bool,
    allow_single_frame_scaled: bool,
    frame_mv: Option<(i16, i16)>,
    luma_q: &[i32; 64],
    chroma_q: &[i32; 64],
    row_cache: &mut RowColorCache,
    mut intrabc: Option<&mut IntraBcHashTable>,
    out: &mut Vec<u8>,
    used_lossy: &mut bool,
    used_local_mv: &mut bool,
    spectral_out: &mut Vec<(usize, EncoderSpectralTile)>,
    cache_out: &mut Vec<(u32, u32)>,
) {
    let mut cur_y = [0i32; 64 * 64];
    let mut cur_cb = [0i32; 32 * 32];
    let mut cur_cr = [0i32; 32 * 32];
    let mut cur_a = [0i32; 64 * 64];
    let mut ref_y = [0i32; 64 * 64];
    let mut ref_cb = [0i32; 32 * 32];
    let mut ref_cr = [0i32; 32 * 32];
    let mut ref_a = [0i32; 64 * 64];
    let mut recon_y = [0i32; 64 * 64];
    let mut recon_cb = [0i32; 32 * 32];
    let mut recon_cr = [0i32; 32 * 32];
    let mut recon_a = [0i32; 64 * 64];

    let mut cur_hy = [0i32; 32 * 32];
    let mut cur_hcb = [0i32; 16 * 16];
    let mut cur_hcr = [0i32; 16 * 16];
    let mut cur_ha = [0i32; 32 * 32];
    let mut ref_hy = [0i32; 32 * 32];
    let mut ref_hcb = [0i32; 16 * 16];
    let mut ref_hcr = [0i32; 16 * 16];
    let mut ref_ha = [0i32; 32 * 32];
    let mut recon_hy = [0i32; 32 * 32];
    let mut recon_hcb = [0i32; 16 * 16];
    let mut recon_hcr = [0i32; 16 * 16];
    let mut recon_ha = [0i32; 32 * 32];

    let mut cur_qy = [0i32; 16 * 16];
    let mut cur_qcb = [0i32; 8 * 8];
    let mut cur_qcr = [0i32; 8 * 8];
    let mut cur_qa = [0i32; 16 * 16];
    let mut ref_qy = [0i32; 16 * 16];
    let mut ref_qcb = [0i32; 8 * 8];
    let mut ref_qcr = [0i32; 8 * 8];
    let mut ref_qa = [0i32; 16 * 16];
    let mut recon_qy = [0i32; 16 * 16];
    let mut recon_qcb = [0i32; 8 * 8];
    let mut recon_qcr = [0i32; 8 * 8];
    let mut recon_qa = [0i32; 16 * 16];

    let mut last_local_mv: (i8, i8) = (0, 0);

    for &(tx, ty, x0, y0, tw, th, tidx) in items {
        row_cache.advance_tile(tx as u32, ty as u32);
        let local_y0 = y0 - y_offset;
        let local_tidx = tidx - tidx_offset;
        out.extend_from_slice(&(tx as u16).to_le_bytes());
        out.extend_from_slice(&(ty as u16).to_le_bytes());

        let mv_src: Option<(u32, u32)> = match (prev_ref_full, frame_mv) {
            (Some(_), Some((dx, dy))) => {
                let sx = x0 as i32 - dx as i32;
                let sy = y0 as i32 - dy as i32;
                if sx >= 0 && sy >= 0 && (sx as u32) + tw <= fb_w && (sy as u32) + th <= fb_h {
                    Some((sx as u32, sy as u32))
                } else {
                    None
                }
            }
            _ => None,
        };

        // Fast exact or subpixel-AA near-match per-tile Motion Skip: 0 pixel bytes, preserves
        // razor-sharp text across smooth scrolling; near-skips refine bit-exact on idle.
        if let (Some(prev_full), Some((sx, sy))) = (prev_ref_full, mv_src) {
            if tile_equals_shifted(prev_full, cur_bgra, fb_w, sx, sy, x0, local_y0, tw, th) {
                out.push(MODE_MV_SKIP);
                copy_tile_from_prev(prev_full, ref_bgra, fb_w, sx, sy, x0, local_y0, tw, th);
                tiles[local_tidx].fidelity = TileFidelity::Lossless;
                continue;
            }
            if !is_keyframe
                && tile_near_matches_shifted(
                    prev_full, cur_bgra, fb_w, sx, sy, x0, y0, local_y0, tw, th,
                )
            {
                out.push(MODE_MV_SKIP);
                copy_tile_from_prev(prev_full, ref_bgra, fb_w, sx, sy, x0, local_y0, tw, th);
                tiles[local_tidx].fidelity = TileFidelity::TextRamp;
                *used_lossy = true;
                continue;
            }
        }

        let (scan_flags, solid_px) = classify_cpu_tile(cur_bgra, fb_w, x0, local_y0, tw, th);
        let is_solid = (scan_flags & CPU_SCAN_SOLID) != 0;
        let is_scc_raw = (scan_flags & CPU_SCAN_SCC) != 0;
        let inside_video_interior = frame_mv.is_none() && tiles[local_tidx].motion_streak >= 4 && {
            let cols = fb_w.div_ceil(TILE_SIZE) as usize;
            let mut n = 0u8;
            if tx > 0 && local_tidx > 0 && tiles[local_tidx - 1].motion_streak >= 4 {
                n += 1;
            }
            if tx + 1 < cols
                && local_tidx + 1 < tiles.len()
                && tiles[local_tidx + 1].motion_streak >= 4
            {
                n += 1;
            }
            if local_tidx >= cols && tiles[local_tidx - cols].motion_streak >= 4 {
                n += 1;
            }
            if local_tidx + cols < tiles.len() && tiles[local_tidx + cols].motion_streak >= 4 {
                n += 1;
            }
            n >= 2
        };
        let is_scc = is_scc_raw && !inside_video_interior;
        let is_opaque = (scan_flags & CPU_SCAN_OPAQUE) != 0;

        if is_solid {
            write_solid_tile(solid_px, is_opaque, row_cache, out);
            fill_bgra_tile_u32(ref_bgra, fb_w, x0, local_y0, tw, th, solid_px);
            tiles[local_tidx].fidelity = TileFidelity::Lossless;
            continue;
        }

        let scc_exempt_lossy = is_scc
            && !lossy_keyframe
            && !resizing
            && quality > 28
            && (items.len() <= 64 || frame_mv.is_some())
            && (tiles[local_tidx].motion_streak < MOTION_STREAK_THRESHOLD || frame_mv.is_some());
        let is_strong_tile = is_keyframe
            || tiles[local_tidx].is_dct()
            || tile_has_strong_motion(ref_bgra, cur_bgra, fb_w, x0, local_y0, tw, th);
        let wants_lossy = !scc_exempt_lossy
            && if is_keyframe {
                lossy_keyframe
            } else {
                tiles[local_tidx].motion_streak >= MOTION_STREAK_THRESHOLD
                    || (massive_motion && is_strong_tile)
            };
        let has_alpha = wants_lossy && !is_opaque;
        let alpha_flag = if has_alpha { MODE_FLAG_ALPHA } else { 0 };

        // Video-border partial tiles: if only a proper subset of 16x16 quadrants changed,
        // update only those active quadrants at Full-Res so adjacent static UI stays 100% lossless.
        if !is_keyframe && wants_lossy {
            let sb_cols = (tw as usize).div_ceil(16);
            let sb_rows = (th as usize).div_ceil(16);
            let num_sbs = sb_cols * sb_rows;
            let all_sbs_mask = if num_sbs == 16 {
                u16::MAX
            } else {
                (1u16 << num_sbs) - 1
            };
            let cmp_base: &[u8] = if tiles[local_tidx].is_lossy() {
                prev_src_chunk.unwrap_or(&*ref_bgra)
            } else {
                &*ref_bgra
            };
            let dirty_mask =
                compute_dirty_16x16_mask(cmp_base, cur_bgra, fb_w, x0, local_y0, local_y0, tw, th);
            if dirty_mask != 0 && dirty_mask != all_sbs_mask {
                let prev_was_scaled = matches!(
                    tiles[local_tidx].fidelity,
                    TileFidelity::HalfDct { .. } | TileFidelity::QuarterDct { .. }
                );
                let eff_mask = if prev_was_scaled {
                    all_sbs_mask
                } else {
                    dirty_mask
                };
                *used_lossy = true;
                write_subblock_masked_dct_inter_tile(
                    ref_bgra,
                    cur_bgra,
                    fb_w,
                    x0,
                    local_y0,
                    tw,
                    th,
                    has_alpha,
                    eff_mask,
                    luma_q,
                    chroma_q,
                    &mut cur_y,
                    &mut cur_cb,
                    &mut cur_cr,
                    &mut cur_a,
                    &mut ref_y,
                    &mut ref_cb,
                    &mut ref_cr,
                    &mut ref_a,
                    &mut recon_y,
                    &mut recon_cb,
                    &mut recon_cr,
                    &mut recon_a,
                    out,
                );
                tiles[local_tidx].fidelity = TileFidelity::FullDct {
                    q: quality,
                    scc: is_scc,
                };
                continue;
            }
        }

        // Pick the best temporal predictor:
        // 1. Frame scroll MV `(sx, sy)` if a scroll was detected, else
        // 2. Lightweight per-tile 2D diamond search + 1/2-pel refinement `(local_dx_hpel, local_dy_hpel)`.
        // `pred_x_hpel` and `pred_y_hpel` are in half-pixel units (`2 * sx + hx`, `2 * sy + hy`).
        let (pred_buf, pred_x_hpel, pred_y_hpel, mv_flag, local_mv): (
            &[u8],
            u32,
            u32,
            u8,
            Option<(i8, i8)>,
        ) = if wants_lossy {
            if let (Some(prev_full), Some((sx, sy))) = (prev_ref_full, mv_src) {
                let mv_sad = tile_bgra_sad(prev_full, cur_bgra, fb_w, sx, sy, x0, local_y0, tw, th);
                let zero_sad =
                    tile_bgra_sad(ref_bgra, cur_bgra, fb_w, x0, local_y0, x0, local_y0, tw, th);
                if mv_sad < zero_sad {
                    (prev_full, sx * 2, sy * 2, MODE_FLAG_MV, None)
                } else {
                    (ref_bgra, x0 * 2, local_y0 * 2, 0, None)
                }
            } else if let Some(prev_full) = prev_ref_full {
                if let Some((ldx_h, ldy_h, sx_h, sy_h)) = search_local_mv_2d(
                    prev_full,
                    cur_bgra,
                    fb_w,
                    fb_h,
                    x0,
                    y0,
                    local_y0,
                    tw,
                    th,
                    last_local_mv,
                ) {
                    last_local_mv = (ldx_h, ldy_h);
                    (
                        prev_full,
                        sx_h,
                        sy_h,
                        MODE_FLAG_LOCAL_MV,
                        Some((ldx_h, ldy_h)),
                    )
                } else {
                    (ref_bgra, x0 * 2, local_y0 * 2, 0, None)
                }
            } else {
                (ref_bgra, x0 * 2, local_y0 * 2, 0, None)
            }
        } else {
            (ref_bgra, x0 * 2, local_y0 * 2, 0, None)
        };
        let pred_x = pred_x_hpel >> 1;
        let pred_y = pred_y_hpel >> 1;

        let in_video_cluster = tiles[local_tidx].motion_streak >= MOTION_STREAK_THRESHOLD && {
            let cols = fb_w.div_ceil(TILE_SIZE) as usize;
            let mut n = 0u8;
            if tx > 0
                && local_tidx > 0
                && tiles[local_tidx - 1].motion_streak >= MOTION_STREAK_THRESHOLD
            {
                n += 1;
            }
            if tx + 1 < cols
                && local_tidx + 1 < tiles.len()
                && tiles[local_tidx + 1].motion_streak >= MOTION_STREAK_THRESHOLD
            {
                n += 1;
            }
            if local_tidx >= cols
                && tiles[local_tidx - cols].motion_streak >= MOTION_STREAK_THRESHOLD
            {
                n += 1;
            }
            if local_tidx + cols < tiles.len()
                && tiles[local_tidx + cols].motion_streak >= MOTION_STREAK_THRESHOLD
            {
                n += 1;
            }
            n >= 2
        };
        let tile_scaled_ok =
            lossy_keyframe || resizing || allow_single_frame_scaled || in_video_cluster;

        if wants_lossy && prefer_quarter_res && tile_scaled_ok {
            *used_lossy = true;
            bgra_tile_to_ycbcr420_quarter(
                cur_bgra,
                fb_w,
                x0,
                local_y0,
                tw,
                th,
                &mut cur_qy,
                &mut cur_qcb,
                &mut cur_qcr,
            );
            if !is_keyframe {
                bgra_tile_to_ycbcr420_quarter(
                    pred_buf,
                    fb_w,
                    pred_x,
                    pred_y,
                    tw,
                    th,
                    &mut ref_qy,
                    &mut ref_qcb,
                    &mut ref_qcr,
                );
            }
            if has_alpha {
                bgra_tile_to_alpha_quarter(cur_bgra, fb_w, x0, local_y0, tw, th, &mut cur_qa);
                if !is_keyframe {
                    bgra_tile_to_alpha_quarter(pred_buf, fb_w, pred_x, pred_y, tw, th, &mut ref_qa);
                }
            }

            let use_inter = !is_keyframe && should_use_inter_tile_quarter(&cur_qy, &ref_qy);
            let qw = (tw as usize).div_ceil(4);
            let qh = (th as usize).div_ceil(4);
            let luma_bx = qw.div_ceil(8);
            let luma_by = qh.div_ceil(8);
            let chroma_bx = qw.div_ceil(2).div_ceil(8);
            let chroma_by = qh.div_ceil(2).div_ceil(8);

            if use_inter {
                out.push(MODE_DCT_QUARTER_INTER | alpha_flag | mv_flag);
                if let Some((ldx, ldy)) = local_mv {
                    out.push(ldx as u8);
                    out.push(ldy as u8);
                    *used_local_mv = true;
                }
                encode_and_reconstruct_plane(
                    &cur_qy,
                    Some(&ref_qy),
                    &mut recon_qy,
                    16,
                    luma_bx,
                    luma_by,
                    luma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_qcb,
                    Some(&ref_qcb),
                    &mut recon_qcb,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_qcr,
                    Some(&ref_qcr),
                    &mut recon_qcr,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                if has_alpha {
                    encode_and_reconstruct_plane(
                        &cur_qa,
                        Some(&ref_qa),
                        &mut recon_qa,
                        16,
                        luma_bx,
                        luma_by,
                        luma_q,
                        out,
                    );
                }
            } else {
                out.push(MODE_DCT_QUARTER_INTRA | alpha_flag);
                encode_and_reconstruct_plane(
                    &cur_qy,
                    None,
                    &mut recon_qy,
                    16,
                    luma_bx,
                    luma_by,
                    luma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_qcb,
                    None,
                    &mut recon_qcb,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_qcr,
                    None,
                    &mut recon_qcr,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                if has_alpha {
                    encode_and_reconstruct_plane(
                        &cur_qa,
                        None,
                        &mut recon_qa,
                        16,
                        luma_bx,
                        luma_by,
                        luma_q,
                        out,
                    );
                }
            }

            ycbcr420_quarter_to_bgra_tile(
                &recon_qy,
                &recon_qcb,
                &recon_qcr,
                if has_alpha { Some(&recon_qa) } else { None },
                ref_bgra,
                fb_w,
                x0,
                local_y0,
                tw,
                th,
            );
            tiles[local_tidx].fidelity = TileFidelity::QuarterDct { scc: is_scc };
        } else if wants_lossy && prefer_half_res && !is_scc && tile_scaled_ok {
            *used_lossy = true;
            bgra_tile_to_ycbcr420_half(
                cur_bgra,
                fb_w,
                x0,
                local_y0,
                tw,
                th,
                &mut cur_hy,
                &mut cur_hcb,
                &mut cur_hcr,
            );
            if !is_keyframe {
                bgra_tile_to_ycbcr420_half(
                    pred_buf,
                    fb_w,
                    pred_x,
                    pred_y,
                    tw,
                    th,
                    &mut ref_hy,
                    &mut ref_hcb,
                    &mut ref_hcr,
                );
            }
            if has_alpha {
                bgra_tile_to_alpha_half(cur_bgra, fb_w, x0, local_y0, tw, th, &mut cur_ha);
                if !is_keyframe {
                    bgra_tile_to_alpha_half(pred_buf, fb_w, pred_x, pred_y, tw, th, &mut ref_ha);
                }
            }

            let use_inter = !is_keyframe && should_use_inter_tile_half(&cur_hy, &ref_hy);
            let hw = (tw as usize).div_ceil(2);
            let hh = (th as usize).div_ceil(2);
            let luma_bx = hw.div_ceil(8);
            let luma_by = hh.div_ceil(8);
            let chroma_bx = hw.div_ceil(2).div_ceil(8);
            let chroma_by = hh.div_ceil(2).div_ceil(8);

            if use_inter {
                out.push(MODE_DCT_HALF_INTER | alpha_flag | mv_flag);
                if let Some((ldx, ldy)) = local_mv {
                    out.push(ldx as u8);
                    out.push(ldy as u8);
                    *used_local_mv = true;
                }
                encode_and_reconstruct_plane(
                    &cur_hy,
                    Some(&ref_hy),
                    &mut recon_hy,
                    32,
                    luma_bx,
                    luma_by,
                    luma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_hcb,
                    Some(&ref_hcb),
                    &mut recon_hcb,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_hcr,
                    Some(&ref_hcr),
                    &mut recon_hcr,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                if has_alpha {
                    encode_and_reconstruct_plane(
                        &cur_ha,
                        Some(&ref_ha),
                        &mut recon_ha,
                        32,
                        luma_bx,
                        luma_by,
                        luma_q,
                        out,
                    );
                }
            } else {
                out.push(MODE_DCT_HALF_INTRA | alpha_flag);
                encode_and_reconstruct_plane(
                    &cur_hy,
                    None,
                    &mut recon_hy,
                    32,
                    luma_bx,
                    luma_by,
                    luma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_hcb,
                    None,
                    &mut recon_hcb,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_hcr,
                    None,
                    &mut recon_hcr,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                if has_alpha {
                    encode_and_reconstruct_plane(
                        &cur_ha,
                        None,
                        &mut recon_ha,
                        32,
                        luma_bx,
                        luma_by,
                        luma_q,
                        out,
                    );
                }
            }

            ycbcr420_half_to_bgra_tile(
                &recon_hy,
                &recon_hcb,
                &recon_hcr,
                if has_alpha { Some(&recon_ha) } else { None },
                ref_bgra,
                fb_w,
                x0,
                local_y0,
                tw,
                th,
            );
            tiles[local_tidx].fidelity = TileFidelity::HalfDct { scc: is_scc };
        } else if wants_lossy {
            debug_assert!(!(allow_aq && allow_chroma_444));
            *used_lossy = true;
            let luma_bx = (tw as usize).div_ceil(8);
            let luma_by = (th as usize).div_ceil(8);
            let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
            let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
            let apply_loop_filter = !is_scc;
            if has_alpha {
                bgra_tile_to_alpha(cur_bgra, fb_w, x0, local_y0, tw, th, &mut cur_a);
                if !is_keyframe {
                    bgra_tile_to_alpha_hpel(
                        pred_buf,
                        fb_w,
                        pred_x_hpel,
                        pred_y_hpel,
                        tw,
                        th,
                        &mut ref_a,
                    );
                }
            }

            if allow_chroma_444 && !is_scc {
                let mut cur_cb444 = [0i32; 64 * 64];
                let mut cur_cr444 = [0i32; 64 * 64];
                let mut ref_cb444 = [0i32; 64 * 64];
                let mut ref_cr444 = [0i32; 64 * 64];
                let mut recon_cb444 = [0i32; 64 * 64];
                let mut recon_cr444 = [0i32; 64 * 64];
                bgra_tile_to_ycbcr444_hpel(
                    cur_bgra,
                    fb_w,
                    x0 * 2,
                    local_y0 * 2,
                    tw,
                    th,
                    &mut cur_y,
                    &mut cur_cb444,
                    &mut cur_cr444,
                );
                if !is_keyframe {
                    bgra_tile_to_ycbcr444_hpel(
                        pred_buf,
                        fb_w,
                        pred_x_hpel,
                        pred_y_hpel,
                        tw,
                        th,
                        &mut ref_y,
                        &mut ref_cb444,
                        &mut ref_cr444,
                    );
                }
                let use_inter = !is_keyframe && should_use_inter_tile(&cur_y, &ref_y);
                if use_inter {
                    out.push(MODE_DCT_INTER | alpha_flag | mv_flag);
                    if let Some((ldx, ldy)) = local_mv {
                        out.push(ldx as u8);
                        out.push(ldy as u8);
                        *used_local_mv = true;
                    }
                    encode_and_reconstruct_plane_ext(
                        &cur_y,
                        Some(&ref_y),
                        &mut recon_y,
                        64,
                        luma_bx,
                        luma_by,
                        luma_q,
                        true,
                        out,
                    );
                    encode_and_reconstruct_plane_ext(
                        &cur_cb444,
                        Some(&ref_cb444),
                        &mut recon_cb444,
                        64,
                        luma_bx,
                        luma_by,
                        chroma_q,
                        true,
                        out,
                    );
                    encode_and_reconstruct_plane_ext(
                        &cur_cr444,
                        Some(&ref_cr444),
                        &mut recon_cr444,
                        64,
                        luma_bx,
                        luma_by,
                        chroma_q,
                        true,
                        out,
                    );
                    if has_alpha {
                        encode_and_reconstruct_plane_ext(
                            &cur_a,
                            Some(&ref_a),
                            &mut recon_a,
                            64,
                            luma_bx,
                            luma_by,
                            luma_q,
                            true,
                            out,
                        );
                    }
                } else {
                    out.push(MODE_DCT_INTRA | alpha_flag);
                    encode_and_reconstruct_plane_ext(
                        &cur_y,
                        None,
                        &mut recon_y,
                        64,
                        luma_bx,
                        luma_by,
                        luma_q,
                        true,
                        out,
                    );
                    encode_and_reconstruct_plane_ext(
                        &cur_cb444,
                        None,
                        &mut recon_cb444,
                        64,
                        luma_bx,
                        luma_by,
                        chroma_q,
                        true,
                        out,
                    );
                    encode_and_reconstruct_plane_ext(
                        &cur_cr444,
                        None,
                        &mut recon_cr444,
                        64,
                        luma_bx,
                        luma_by,
                        chroma_q,
                        true,
                        out,
                    );
                    if has_alpha {
                        encode_and_reconstruct_plane_ext(
                            &cur_a,
                            None,
                            &mut recon_a,
                            64,
                            luma_bx,
                            luma_by,
                            luma_q,
                            true,
                            out,
                        );
                    }
                }
                ycbcr444_to_bgra_tile(
                    &recon_y,
                    &recon_cb444,
                    &recon_cr444,
                    if has_alpha { Some(&recon_a) } else { None },
                    ref_bgra,
                    fb_w,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
                tiles[local_tidx].fidelity = TileFidelity::FullDct {
                    q: quality,
                    scc: false,
                };
                continue;
            }

            bgra_tile_to_ycbcr420(
                cur_bgra,
                fb_w,
                x0,
                local_y0,
                tw,
                th,
                &mut cur_y,
                &mut cur_cb,
                &mut cur_cr,
            );
            let mut quad_mvs: Option<[(i8, i8); 4]> = None;
            if !is_keyframe {
                if allow_inter_var_tx
                    && !is_scc
                    && !has_alpha
                    && tw == TILE_SIZE
                    && th == TILE_SIZE
                    && frame_mv.is_none()
                {
                    if let Some(prev_ref) = prev_ref_full {
                        if let Some(qm) = try_find_quad_mvs_32x32(
                            prev_ref,
                            cur_bgra,
                            fb_w,
                            fb_h,
                            x0,
                            y0,
                            local_y0,
                            local_mv.unwrap_or((0, 0)),
                        ) {
                            bgra_tile_to_ycbcr420_quad_mvs(
                                prev_ref,
                                fb_w,
                                x0,
                                y0,
                                qm,
                                &mut ref_y,
                                &mut ref_cb,
                                &mut ref_cr,
                            );
                            quad_mvs = Some(qm);
                        }
                    }
                }
                if quad_mvs.is_none() {
                    bgra_tile_to_ycbcr420_hpel(
                        pred_buf,
                        fb_w,
                        pred_x_hpel,
                        pred_y_hpel,
                        tw,
                        th,
                        &mut ref_y,
                        &mut ref_cb,
                        &mut ref_cr,
                    );
                }
            }

            let use_inter = !is_keyframe && should_use_inter_tile(&cur_y, &ref_y);
            let mut cfl_patch_pos: Option<usize> = None;
            let (aq_delta, tile_eff_q, aq_lq_buf, aq_cq_buf) = if allow_aq && !is_scc {
                let dq = compute_tile_aq_delta_q(&cur_y, quality);
                let eq = (quality as i32 + dq as i32).clamp(20, 95) as u8;
                if dq != 0 {
                    (
                        dq,
                        eq,
                        Some(build_quant_table(&BASE_LUMA_QUANT, eq)),
                        Some(build_quant_table(&BASE_CHROMA_QUANT, eq)),
                    )
                } else {
                    (0, quality, None, None)
                }
            } else {
                (0, quality, None, None)
            };
            let tile_lq = aq_lq_buf.as_ref().unwrap_or(luma_q);
            let tile_cq = aq_cq_buf.as_ref().unwrap_or(chroma_q);

            if use_inter {
                let m = if is_scc {
                    MODE_DCT_SCC_INTER
                } else {
                    MODE_DCT_INTER
                };
                if let Some(qm) = quad_mvs {
                    out.push(m | alpha_flag | MODE_FLAG_LOCAL_MV);
                    out.push(SUBTILE_MV_SENTINEL as u8);
                    for (dx_h, dy_h) in qm {
                        out.push(dx_h as u8);
                        out.push(dy_h as u8);
                    }
                    *used_local_mv = true;
                } else {
                    out.push(m | alpha_flag | mv_flag);
                    if let Some((ldx, ldy)) = local_mv {
                        out.push(ldx as u8);
                        out.push(ldy as u8);
                        *used_local_mv = true;
                    }
                }
                if allow_aq && !is_scc {
                    out.push(aq_delta as u8);
                }
                if is_scc {
                    cfl_patch_pos = Some(out.len());
                    out.extend_from_slice(&[0, 0]);
                }
                if allow_inter_var_tx && !is_scc && tw == 64 && th == 64 {
                    let mut res_y = [0i32; 64 * 64];
                    for i in 0..(64 * 64) {
                        res_y[i] = cur_y[i] - ref_y[i];
                    }
                    match classify_luma_tx_64(&res_y) {
                        PLANE_MODE_TX16 if (!allow_aq || aq_delta >= 4) => {
                            encode_and_reconstruct_plane_tx16(
                                &cur_y,
                                Some(&ref_y),
                                &mut recon_y,
                                tile_lq,
                                None,
                                out,
                            );
                        }
                        PLANE_MODE_TX16X8 => {
                            encode_and_reconstruct_plane_rect(
                                &cur_y,
                                Some(&ref_y),
                                &mut recon_y,
                                tile_lq,
                                None,
                                true,
                                out,
                            );
                        }
                        PLANE_MODE_TX8X16 => {
                            encode_and_reconstruct_plane_rect(
                                &cur_y,
                                Some(&ref_y),
                                &mut recon_y,
                                tile_lq,
                                None,
                                false,
                                out,
                            );
                        }
                        _ => {
                            encode_and_reconstruct_plane_ext(
                                &cur_y,
                                Some(&ref_y),
                                &mut recon_y,
                                64,
                                luma_bx,
                                luma_by,
                                tile_lq,
                                apply_loop_filter,
                                out,
                            );
                        }
                    }
                } else {
                    encode_and_reconstruct_plane_ext(
                        &cur_y,
                        Some(&ref_y),
                        &mut recon_y,
                        64,
                        luma_bx,
                        luma_by,
                        tile_lq,
                        apply_loop_filter,
                        out,
                    );
                }
                encode_and_reconstruct_plane_ext(
                    &cur_cb,
                    Some(&ref_cb),
                    &mut recon_cb,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                    apply_loop_filter,
                    out,
                );
                encode_and_reconstruct_plane_ext(
                    &cur_cr,
                    Some(&ref_cr),
                    &mut recon_cr,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                    apply_loop_filter,
                    out,
                );
                if has_alpha {
                    encode_and_reconstruct_plane_ext(
                        &cur_a,
                        Some(&ref_a),
                        &mut recon_a,
                        64,
                        luma_bx,
                        luma_by,
                        tile_lq,
                        apply_loop_filter,
                        out,
                    );
                }
            } else if allow_spectral && !has_alpha {
                let m = if is_scc {
                    MODE_DCT_SCC_INTRA
                } else {
                    MODE_DCT_INTRA
                };
                let num_luma = luma_bx * luma_by;
                let num_chroma = chroma_bx * chroma_by;
                let total_blocks = num_luma + 2 * num_chroma;
                let mut packed_q = Vec::with_capacity(total_blocks * 32);
                encode_intra_plane_spectral_pass1(
                    &cur_y,
                    &mut recon_y,
                    64,
                    luma_bx,
                    luma_by,
                    tile_lq,
                    apply_loop_filter,
                    &mut packed_q,
                );
                encode_intra_plane_spectral_pass1(
                    &cur_cb,
                    &mut recon_cb,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                    apply_loop_filter,
                    &mut packed_q,
                );
                encode_intra_plane_spectral_pass1(
                    &cur_cr,
                    &mut recon_cr,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                    apply_loop_filter,
                    &mut packed_q,
                );
                let (alpha_cb, alpha_cr) = if is_scc {
                    let (acb, acr) = fit_cfl_alphas_cpu(
                        cur_bgra, fb_w, x0, local_y0, tw, th, &recon_y, &recon_cb, &recon_cr,
                    );
                    ycbcr420_cfl_to_bgra_tile(
                        &recon_y, &recon_cb, &recon_cr, None, acb, acr, ref_bgra, fb_w, x0,
                        local_y0, tw, th,
                    );
                    (acb, acr)
                } else {
                    ycbcr420_to_bgra_tile(
                        &recon_y, &recon_cb, &recon_cr, None, ref_bgra, fb_w, x0, local_y0, tw, th,
                    );
                    (0, 0)
                };
                let luma_end = num_luma * 32;
                let cb_end = luma_end + num_chroma * 32;
                let cr_end = cb_end + num_chroma * 32;
                if packed_blocks_have_hf(&packed_q, total_blocks) {
                    out.push(m | MODE_FLAG_SPECTRAL_BASE);
                    if allow_aq && !is_scc {
                        out.push(aq_delta as u8);
                    }
                    if is_scc {
                        out.push(alpha_cb as u8);
                        out.push(alpha_cr as u8);
                    }
                    encode_plane_packed_spectral_base(&packed_q[..luma_end], luma_bx, luma_by, out);
                    encode_plane_packed_spectral_base(
                        &packed_q[luma_end..cb_end],
                        chroma_bx,
                        chroma_by,
                        out,
                    );
                    encode_plane_packed_spectral_base(
                        &packed_q[cb_end..cr_end],
                        chroma_bx,
                        chroma_by,
                        out,
                    );
                    spectral_out.push((
                        tidx,
                        EncoderSpectralTile {
                            quality: tile_eff_q,
                            is_scc,
                            alpha_cb,
                            alpha_cr,
                            q_words: packed_q,
                        },
                    ));
                    tiles[local_tidx].fidelity = TileFidelity::SpectralBase {
                        q: tile_eff_q,
                        scc: is_scc,
                    };
                } else {
                    out.push(m);
                    if allow_aq && !is_scc {
                        out.push(aq_delta as u8);
                    }
                    if is_scc {
                        out.push(alpha_cb as u8);
                        out.push(alpha_cr as u8);
                    }
                    encode_plane_packed(&packed_q[..luma_end], luma_bx, luma_by, out);
                    encode_plane_packed(&packed_q[luma_end..cb_end], chroma_bx, chroma_by, out);
                    encode_plane_packed(&packed_q[cb_end..cr_end], chroma_bx, chroma_by, out);
                    tiles[local_tidx].fidelity = TileFidelity::FullDct {
                        q: tile_eff_q,
                        scc: is_scc,
                    };
                }
                continue;
            } else {
                let m = if is_scc {
                    MODE_DCT_SCC_INTRA
                } else {
                    MODE_DCT_INTRA
                };
                out.push(m | alpha_flag);
                if allow_aq && !is_scc {
                    out.push(aq_delta as u8);
                }
                if is_scc {
                    cfl_patch_pos = Some(out.len());
                    out.extend_from_slice(&[0, 0]);
                }
                if allow_var_tx && !is_scc && tw == 64 && th == 64 {
                    let tx_choice = classify_luma_tx_64(&cur_y);
                    let mut planar_buf = [0i32; 64 * 64];
                    let (p_ref, corners) = if let Some(c) = try_select_planar_intra_pred(&cur_y) {
                        fill_planar_pred_64(&mut planar_buf, c[0], c[1], c[2], c[3]);
                        (Some(planar_buf.as_slice()), Some(c))
                    } else {
                        (None, None)
                    };
                    match tx_choice {
                        PLANE_MODE_TX16 if (!allow_aq || aq_delta >= 4) => {
                            encode_and_reconstruct_plane_tx16(
                                &cur_y,
                                p_ref,
                                &mut recon_y,
                                tile_lq,
                                corners,
                                out,
                            );
                        }
                        PLANE_MODE_TX16X8 => {
                            encode_and_reconstruct_plane_rect(
                                &cur_y,
                                p_ref,
                                &mut recon_y,
                                tile_lq,
                                corners,
                                true,
                                out,
                            );
                        }
                        PLANE_MODE_TX8X16 => {
                            encode_and_reconstruct_plane_rect(
                                &cur_y,
                                p_ref,
                                &mut recon_y,
                                tile_lq,
                                corners,
                                false,
                                out,
                            );
                        }
                        _ => {
                            if let (Some(p_slice), Some(c)) = (p_ref, corners) {
                                let mut tl_sad = 0u32;
                                let mut br_sad = 0u32;
                                for y in (0..32usize).step_by(4) {
                                    for x in (0..32usize).step_by(4) {
                                        let i0 = y * 64 + x;
                                        let i1 = (y + 32) * 64 + (x + 32);
                                        tl_sad += (cur_y[i0] - p_slice[i0]).unsigned_abs();
                                        br_sad += (cur_y[i1] - p_slice[i1]).unsigned_abs();
                                    }
                                }
                                if br_sad >= 256 && tl_sad * 2 < br_sad {
                                    encode_and_reconstruct_plane_adst(
                                        &cur_y,
                                        Some(p_slice),
                                        &mut recon_y,
                                        tile_lq,
                                        Some(c),
                                        out,
                                    );
                                } else {
                                    encode_and_reconstruct_plane_ext(
                                        &cur_y,
                                        None,
                                        &mut recon_y,
                                        64,
                                        luma_bx,
                                        luma_by,
                                        tile_lq,
                                        apply_loop_filter,
                                        out,
                                    );
                                }
                            } else {
                                encode_and_reconstruct_plane_ext(
                                    &cur_y,
                                    None,
                                    &mut recon_y,
                                    64,
                                    luma_bx,
                                    luma_by,
                                    tile_lq,
                                    apply_loop_filter,
                                    out,
                                );
                            }
                        }
                    }
                } else {
                    encode_and_reconstruct_plane_ext(
                        &cur_y,
                        None,
                        &mut recon_y,
                        64,
                        luma_bx,
                        luma_by,
                        tile_lq,
                        apply_loop_filter,
                        out,
                    );
                }
                encode_and_reconstruct_plane_ext(
                    &cur_cb,
                    None,
                    &mut recon_cb,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                    apply_loop_filter,
                    out,
                );
                encode_and_reconstruct_plane_ext(
                    &cur_cr,
                    None,
                    &mut recon_cr,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                    apply_loop_filter,
                    out,
                );
                if has_alpha {
                    encode_and_reconstruct_plane_ext(
                        &cur_a,
                        None,
                        &mut recon_a,
                        64,
                        luma_bx,
                        luma_by,
                        tile_lq,
                        apply_loop_filter,
                        out,
                    );
                }
            }

            if let Some(patch_pos) = cfl_patch_pos {
                let (alpha_cb, alpha_cr) = fit_cfl_alphas_cpu(
                    cur_bgra, fb_w, x0, local_y0, tw, th, &recon_y, &recon_cb, &recon_cr,
                );
                out[patch_pos] = alpha_cb as u8;
                out[patch_pos + 1] = alpha_cr as u8;
                ycbcr420_cfl_to_bgra_tile(
                    &recon_y,
                    &recon_cb,
                    &recon_cr,
                    if has_alpha { Some(&recon_a) } else { None },
                    alpha_cb,
                    alpha_cr,
                    ref_bgra,
                    fb_w,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            } else {
                ycbcr420_to_bgra_tile(
                    &recon_y,
                    &recon_cb,
                    &recon_cr,
                    if has_alpha { Some(&recon_a) } else { None },
                    ref_bgra,
                    fb_w,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            tiles[local_tidx].fidelity = TileFidelity::FullDct {
                q: quality.max(tile_eff_q),
                scc: is_scc,
            };
        } else {
            let allow_ramp = is_scc && is_opaque && !resizing && quality > 28;
            let ibc_ctx = intrabc.as_deref_mut().map(|t| (t, y_offset));
            let mode_pos = out.len();
            let ramp_lossy = write_scc_or_lossless_tile(
                ref_bgra,
                cur_bgra,
                fb_w,
                x0,
                local_y0,
                tw,
                th,
                is_opaque,
                is_scc,
                is_keyframe,
                allow_ramp,
                row_cache,
                ibc_ctx,
                out,
            );
            if tw == TILE_SIZE && th == TILE_SIZE && is_cacheable_lossless_mode(out[mode_pos]) {
                cache_out.push((x0, y0));
            }
            if ramp_lossy {
                *used_lossy = true;
            }
            tiles[local_tidx].fidelity = if ramp_lossy {
                TileFidelity::TextRamp
            } else {
                TileFidelity::Lossless
            };
        }
    }
}

fn should_use_inter_tile_half(cur_y: &[i32; 32 * 32], ref_y: &[i32; 32 * 32]) -> bool {
    let mut sum_y: i64 = 0;
    let mut inter_sad: i64 = 0;
    for i in (0..1024).step_by(2) {
        sum_y += cur_y[i] as i64;
        inter_sad += (cur_y[i] - ref_y[i]).abs() as i64;
    }
    let mean = (sum_y / 512) as i32;
    let mut intra_sad: i64 = 0;
    for i in (0..1024).step_by(2) {
        intra_sad += (cur_y[i] - mean).abs() as i64;
    }
    inter_sad * 10 <= intra_sad * 9
}

fn should_use_inter_tile_quarter(cur_y: &[i32; 16 * 16], ref_y: &[i32; 16 * 16]) -> bool {
    let mut sum_y: i64 = 0;
    let mut inter_sad: i64 = 0;
    for i in 0..256 {
        sum_y += cur_y[i] as i64;
        inter_sad += (cur_y[i] - ref_y[i]).abs() as i64;
    }
    let mean = (sum_y / 256) as i32;
    let mut intra_sad: i64 = 0;
    for &y in cur_y {
        intra_sad += (y - mean).abs() as i64;
    }
    inter_sad * 10 <= intra_sad * 9
}

fn tile_equals(a: &[u8], b: &[u8], fb_w: u32, x0: u32, y0: u32, tw: u32, th: u32) -> bool {
    tile_equals_shifted(a, b, fb_w, x0, y0, x0, y0, tw, th)
}

#[allow(clippy::too_many_arguments)]
fn tile_equals_shifted(
    src_fb: &[u8],
    dst_fb: &[u8],
    fb_w: u32,
    sx: u32,
    sy: u32,
    dx: u32,
    dy: u32,
    tw: u32,
    th: u32,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe {
                simd::avx2::tile_equals_shifted(src_fb, dst_fb, fb_w, sx, sy, dx, dy, tw, th)
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            return unsafe {
                simd::neon::tile_equals_shifted(src_fb, dst_fb, fb_w, sx, sy, dx, dy, tw, th)
            };
        }
    }
    #[allow(unreachable_code)]
    simd::tile_equals_shifted_scalar(src_fb, dst_fb, fb_w, sx, sy, dx, dy, tw, th)
}

/// Subpixel-AA tolerant scroll-MV match used to emit 0-byte `MODE_MV_SKIP` during smooth scrolling
/// with antialiased/subpixel-hinted fonts (matches the 8x8-block mean-preserving criterion in
/// `smart_tile_vram.rs`). Rejects any real content change (cursor, changed character, hover button)
/// via per-8x8-block signed mean conservation (`|mean_diff| <= 8`), exact alpha equality, whole-tile
/// mean L1 error `<= 8`, and `mv_sad * 4 < zero_sad`.
#[allow(clippy::too_many_arguments)]
fn tile_near_matches_shifted(
    prev_full: &[u8],
    cur_chunk: &[u8],
    fb_w: u32,
    sx: u32,
    sy: u32,
    x0: u32,
    global_y0: u32,
    local_y0: u32,
    tw: u32,
    th: u32,
) -> bool {
    let stride = fb_w as usize * 4;
    let tw_u = tw as usize;
    let th_u = th as usize;
    let mut total_mv_sad: u64 = 0;
    let mut total_zero_sad: u64 = 0;

    let mut py0 = 0usize;
    while py0 < th_u {
        let py_end = (py0 + 8).min(th_u);
        let mut px0 = 0usize;
        while px0 < tw_u {
            let px_end = (px0 + 8).min(tw_u);
            let mut blk_px = 0i32;
            let mut sum_db = 0i32;
            let mut sum_dg = 0i32;
            let mut sum_dr = 0i32;

            for py in py0..py_end {
                let s_row = (sy as usize + py) * stride + (sx as usize) * 4;
                let z_row = (global_y0 as usize + py) * stride + (x0 as usize) * 4;
                let d_row = (local_y0 as usize + py) * stride + (x0 as usize) * 4;
                for px in px0..px_end {
                    let so = s_row + px * 4;
                    let zo = z_row + px * 4;
                    let do_ = d_row + px * 4;
                    if cur_chunk[do_ + 3] != prev_full[so + 3] {
                        return false;
                    }
                    let cb = cur_chunk[do_] as i32;
                    let cg = cur_chunk[do_ + 1] as i32;
                    let cr = cur_chunk[do_ + 2] as i32;
                    let db = cb - prev_full[so] as i32;
                    let dg = cg - prev_full[so + 1] as i32;
                    let dr = cr - prev_full[so + 2] as i32;
                    sum_db += db;
                    sum_dg += dg;
                    sum_dr += dr;
                    total_mv_sad += (db.abs() + dg.abs() + dr.abs()) as u64;
                    total_zero_sad += ((cb - prev_full[zo] as i32).abs()
                        + (cg - prev_full[zo + 1] as i32).abs()
                        + (cr - prev_full[zo + 2] as i32).abs())
                        as u64;
                    blk_px += 1;
                }
            }
            let max_mean = blk_px * 14;
            if sum_db.abs() > max_mean || sum_dg.abs() > max_mean || sum_dr.abs() > max_mean {
                return false;
            }
            px0 += 8;
        }
        py0 += 8;
    }

    let total_px = (tw_u * th_u) as u64;
    total_mv_sad <= total_px * 36 && total_mv_sad * 3 < total_zero_sad
}

#[allow(clippy::too_many_arguments)]
fn copy_tile_from_prev(
    src_fb: &[u8],
    dst_fb: &mut [u8],
    fb_w: u32,
    sx: u32,
    sy: u32,
    dx: u32,
    dy: u32,
    tw: u32,
    th: u32,
) {
    let stride = fb_w as usize * 4;
    let row_bytes = tw as usize * 4;
    for py in 0..(th as usize) {
        let s_off = (sy as usize + py) * stride + (sx as usize) * 4;
        let d_off = (dy as usize + py) * stride + (dx as usize) * 4;
        dst_fb[d_off..d_off + row_bytes].copy_from_slice(&src_fb[s_off..s_off + row_bytes]);
    }
}

/// Fast sampled RGB SAD between `src_fb[sx, sy]` and `dst_fb[dx, dy]` (every 4th pixel)
/// to choose between zero-MV and frame-scroll-MV temporal prediction.
#[allow(clippy::too_many_arguments)]
fn tile_bgra_sad(
    src_fb: &[u8],
    dst_fb: &[u8],
    fb_w: u32,
    sx: u32,
    sy: u32,
    dx: u32,
    dy: u32,
    tw: u32,
    th: u32,
) -> u64 {
    let stride = fb_w as usize * 4;
    let mut sad = 0u64;
    let mut py = 0usize;
    while py < th as usize {
        let s_row = (sy as usize + py) * stride + (sx as usize) * 4;
        let d_row = (dy as usize + py) * stride + (dx as usize) * 4;
        let mut px = 0usize;
        while px < tw as usize {
            let sp = s_row + px * 4;
            let dp = d_row + px * 4;
            sad += (src_fb[sp] as i32 - dst_fb[dp] as i32).unsigned_abs() as u64
                + (src_fb[sp + 1] as i32 - dst_fb[dp + 1] as i32).unsigned_abs() as u64
                + (src_fb[sp + 2] as i32 - dst_fb[dp + 2] as i32).unsigned_abs() as u64;
            px += 4;
        }
        py += 2;
    }
    sad
}

/// Ultra-fast 8x8-grid sampled RGB SAD (64 pixels per 64x64 tile) for 2D diamond motion search.
#[allow(clippy::too_many_arguments)]
fn tile_bgra_sad_fast(
    src_fb: &[u8],
    dst_fb: &[u8],
    fb_w: u32,
    sx: u32,
    sy: u32,
    dx: u32,
    dy: u32,
    tw: u32,
    th: u32,
) -> u64 {
    let stride = fb_w as usize * 4;
    let mut sad = 0u64;
    let mut py = 4usize.min(th as usize - 1);
    while py < th as usize {
        let s_row = (sy as usize + py) * stride + (sx as usize) * 4;
        let d_row = (dy as usize + py) * stride + (dx as usize) * 4;
        let mut px = 4usize.min(tw as usize - 1);
        while px < tw as usize {
            let sp = s_row + px * 4;
            let dp = d_row + px * 4;
            sad += (src_fb[sp] as i32 - dst_fb[dp] as i32).unsigned_abs() as u64
                + (src_fb[sp + 1] as i32 - dst_fb[dp + 1] as i32).unsigned_abs() as u64
                + (src_fb[sp + 2] as i32 - dst_fb[dp + 2] as i32).unsigned_abs() as u64;
            px += 8;
        }
        py += 8;
    }
    sad
}

/// Sampled 8x8-grid RGB SAD at half-pixel reference coordinates `(x0_hpel, y0_hpel)`
/// (`2 * sx + hx`, `2 * sy + hy`, `hx, hy in {0, 1}`).
#[allow(clippy::too_many_arguments)]
fn tile_bgra_sad_hpel_fast(
    src_fb: &[u8],
    dst_fb: &[u8],
    fb_w: u32,
    x0_hpel: u32,
    y0_hpel: u32,
    dx: u32,
    dy: u32,
    tw: u32,
    th: u32,
) -> u64 {
    let sx = x0_hpel >> 1;
    let sy = y0_hpel >> 1;
    let hx = (x0_hpel & 1) as usize;
    let hy = (y0_hpel & 1) as usize;
    if hx == 0 && hy == 0 {
        return tile_bgra_sad_fast(src_fb, dst_fb, fb_w, sx, sy, dx, dy, tw, th);
    }
    let stride = fb_w as usize * 4;
    let max_x = tw as usize - 1;
    let max_y = th as usize - 1;
    let mut sad = 0u64;
    let mut py = 4usize.min(max_y);
    while py < th as usize {
        let cy1 = (py + hy).min(max_y);
        let s_row0 = (sy as usize + py) * stride;
        let s_row1 = (sy as usize + cy1) * stride;
        let d_row = (dy as usize + py) * stride + (dx as usize) * 4;
        let mut px = 4usize.min(max_x);
        while px < tw as usize {
            let cx1 = (px + hx).min(max_x);
            let i00 = s_row0 + (sx as usize + px) * 4;
            let i01 = s_row0 + (sx as usize + cx1) * 4;
            let i10 = s_row1 + (sx as usize + px) * 4;
            let i11 = s_row1 + (sx as usize + cx1) * 4;
            let (sb, sg, sr) = match (hx, hy) {
                (1, 0) => (
                    (src_fb[i00] as i32 + src_fb[i01] as i32 + 1) >> 1,
                    (src_fb[i00 + 1] as i32 + src_fb[i01 + 1] as i32 + 1) >> 1,
                    (src_fb[i00 + 2] as i32 + src_fb[i01 + 2] as i32 + 1) >> 1,
                ),
                (0, 1) => (
                    (src_fb[i00] as i32 + src_fb[i10] as i32 + 1) >> 1,
                    (src_fb[i00 + 1] as i32 + src_fb[i10 + 1] as i32 + 1) >> 1,
                    (src_fb[i00 + 2] as i32 + src_fb[i10 + 2] as i32 + 1) >> 1,
                ),
                _ => (
                    (src_fb[i00] as i32
                        + src_fb[i01] as i32
                        + src_fb[i10] as i32
                        + src_fb[i11] as i32
                        + 2)
                        >> 2,
                    (src_fb[i00 + 1] as i32
                        + src_fb[i01 + 1] as i32
                        + src_fb[i10 + 1] as i32
                        + src_fb[i11 + 1] as i32
                        + 2)
                        >> 2,
                    (src_fb[i00 + 2] as i32
                        + src_fb[i01 + 2] as i32
                        + src_fb[i10 + 2] as i32
                        + src_fb[i11 + 2] as i32
                        + 2)
                        >> 2,
                ),
            };
            let dp = d_row + px * 4;
            sad += (sb - dst_fb[dp] as i32).unsigned_abs() as u64
                + (sg - dst_fb[dp + 1] as i32).unsigned_abs() as u64
                + (sr - dst_fb[dp + 2] as i32).unsigned_abs() as u64;
            px += 8;
        }
        py += 8;
    }
    sad
}

/// Lightweight 4-step 8-neighbor Three-Step Search (`±24 px` integer range, refined to `1/2-pel`
/// sub-pixel precision in half-pixel units `[-48, +48]`) seeded from `(0, 0)` and the left-neighbor
/// tile's half-pel MV `seed_mv_hpel`. Returns `Some((dx_hpel, dy_hpel, sx_hpel, sy_hpel))` only
/// when the motion-compensated match beats zero-MV by at least 20%.
#[allow(clippy::too_many_arguments)]
fn search_local_mv_2d(
    prev_full: &[u8],
    cur_band: &[u8],
    fb_w: u32,
    fb_h: u32,
    x0: u32,
    y0: u32,
    local_y0: u32,
    tw: u32,
    th: u32,
    seed_mv_hpel: (i8, i8),
) -> Option<(i8, i8, u32, u32)> {
    const MAX_RANGE_INT: i32 = 24;
    const MAX_RANGE_HPEL: i32 = 48;
    let zero_sad = tile_bgra_sad_fast(prev_full, cur_band, fb_w, x0, y0, x0, local_y0, tw, th);
    // Skip search on near-stationary tiles (mean RGB diff < ~2/channel across 64 samples).
    if zero_sad < 384 {
        return None;
    }

    let mut best_dx_hpel = 0i32;
    let mut best_dy_hpel = 0i32;
    let mut best_sad = zero_sad;

    let eval_hpel = |dx_h: i32, dy_h: i32| -> Option<(u64, u32, u32)> {
        if dx_h.abs() > MAX_RANGE_HPEL || dy_h.abs() > MAX_RANGE_HPEL {
            return None;
        }
        let sx_h = (x0 as i32) * 2 - dx_h;
        let sy_h = (y0 as i32) * 2 - dy_h;
        if sx_h < 0 || sy_h < 0 {
            return None;
        }
        let sx = (sx_h as u32) >> 1;
        let sy = (sy_h as u32) >> 1;
        if sx + tw > fb_w || sy + th > fb_h {
            return None;
        }
        let sad = tile_bgra_sad_hpel_fast(
            prev_full,
            cur_band,
            fb_w,
            sx_h as u32,
            sy_h as u32,
            x0,
            local_y0,
            tw,
            th,
        );
        Some((sad, sx_h as u32, sy_h as u32))
    };

    // Test spatial neighbor MV predictor first (including its half-pel fractional phase!).
    if seed_mv_hpel != (0, 0) {
        if let Some((sad, _, _)) = eval_hpel(seed_mv_hpel.0 as i32, seed_mv_hpel.1 as i32) {
            if sad < best_sad {
                best_sad = sad;
                best_dx_hpel = seed_mv_hpel.0 as i32;
                best_dy_hpel = seed_mv_hpel.1 as i32;
            }
        }
    }

    // 4-step logarithmic 8-neighbor integer search (8 -> 4 -> 2 -> 1 px, i.e., 16 -> 8 -> 4 -> 2 hpel).
    let mut best_int_dx = best_dx_hpel / 2;
    let mut best_int_dy = best_dy_hpel / 2;
    for step in [8i32, 4, 2, 1] {
        if best_sad * 5 <= zero_sad && step >= 4 {
            continue;
        }
        let cx = best_int_dx;
        let cy = best_int_dy;
        for (ndx, ndy) in [
            (cx - step, cy),
            (cx + step, cy),
            (cx, cy - step),
            (cx, cy + step),
            (cx - step, cy - step),
            (cx + step, cy - step),
            (cx - step, cy + step),
            (cx + step, cy + step),
        ] {
            if ndx.abs() <= MAX_RANGE_INT && ndy.abs() <= MAX_RANGE_INT {
                if let Some((sad, _, _)) = eval_hpel(ndx * 2, ndy * 2) {
                    if sad < best_sad {
                        best_sad = sad;
                        best_int_dx = ndx;
                        best_int_dy = ndy;
                        best_dx_hpel = ndx * 2;
                        best_dy_hpel = ndy * 2;
                    }
                }
            }
        }
    }

    // Sub-pixel 1/2-pel refinement step (`±1` half-pel unit around the winning integer/seed vector).
    let cx_h = best_dx_hpel;
    let cy_h = best_dy_hpel;
    for (nhx, nhy) in [
        (cx_h - 1, cy_h),
        (cx_h + 1, cy_h),
        (cx_h, cy_h - 1),
        (cx_h, cy_h + 1),
        (cx_h - 1, cy_h - 1),
        (cx_h + 1, cy_h - 1),
        (cx_h - 1, cy_h + 1),
        (cx_h + 1, cy_h + 1),
    ] {
        if let Some((sad, _, _)) = eval_hpel(nhx, nhy) {
            if sad < best_sad {
                best_sad = sad;
                best_dx_hpel = nhx;
                best_dy_hpel = nhy;
            }
        }
    }

    if (best_dx_hpel != 0 || best_dy_hpel != 0) && best_sad * 10 <= zero_sad * 8 {
        let sx_hpel = ((x0 as i32) * 2 - best_dx_hpel) as u32;
        let sy_hpel = ((y0 as i32) * 2 - best_dy_hpel) as u32;
        Some((best_dx_hpel as i8, best_dy_hpel as i8, sx_hpel, sy_hpel))
    } else {
        None
    }
}

fn tile_is_opaque(bgra: &[u8], fb_w: u32, x0: u32, y0: u32, tw: u32, th: u32) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { simd::avx2::tile_is_opaque(bgra, fb_w, x0, y0, tw, th) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            return unsafe { simd::neon::tile_is_opaque(bgra, fb_w, x0, y0, tw, th) };
        }
    }
    #[allow(unreachable_code)]
    simd::tile_is_opaque_scalar(bgra, fb_w, x0, y0, tw, th)
}

/// Compare temporal residual energy vs. spatial intra energy on the luma plane.
fn should_use_inter_tile(cur_y: &[i32; 64 * 64], ref_y: &[i32; 64 * 64]) -> bool {
    // Sample every 4th pixel for speed (1024 samples per tile).
    let mut sum_y: i64 = 0;
    let mut inter_sad: i64 = 0;
    for i in (0..4096).step_by(4) {
        sum_y += cur_y[i] as i64;
        inter_sad += (cur_y[i] - ref_y[i]).abs() as i64;
    }
    let mean = (sum_y / 1024) as i32;
    let mut intra_sad: i64 = 0;
    for i in (0..4096).step_by(4) {
        intra_sad += (cur_y[i] - mean).abs() as i64;
    }
    inter_sad * 10 <= intra_sad * 9
}

fn count_identical_pixels(
    ref_bgra: &[u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe {
                simd::avx2::count_identical_pixels(ref_bgra, cur_bgra, fb_w, x0, y0, tw, th)
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            return unsafe {
                simd::neon::count_identical_pixels(ref_bgra, cur_bgra, fb_w, x0, y0, tw, th)
            };
        }
    }
    #[allow(unreachable_code)]
    simd::count_identical_pixels_scalar(ref_bgra, cur_bgra, fb_w, x0, y0, tw, th)
}

pub fn xor_encode_row(ref_row: &mut [u8], cur_row: &[u8], out: &mut Vec<u8>) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::xor_encode_row(ref_row, cur_row, out);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            unsafe {
                simd::neon::xor_encode_row(ref_row, cur_row, out);
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    simd::xor_encode_row_scalar(ref_row, cur_row, out);
}

pub fn xor_decode_row(dst_row: &mut [u8], src_row: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::xor_decode_row(dst_row, src_row);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            unsafe {
                simd::neon::xor_decode_row(dst_row, src_row);
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    simd::xor_decode_row_scalar(dst_row, src_row);
}

#[derive(Clone)]
struct RowColorCache {
    row_ty: u32,
    last_tx: u32,
    len: u8,
    colors: [u32; 16],
}

impl RowColorCache {
    #[inline]
    const fn new() -> Self {
        Self {
            row_ty: u32::MAX,
            last_tx: u32::MAX,
            len: 0,
            colors: [0; 16],
        }
    }

    /// Synchronize cache lifecycle across left-to-right tile rows and horizontal worker bands.
    #[inline]
    fn advance_tile(&mut self, tx: u32, ty: u32) {
        if ty != self.row_ty || tx <= self.last_tx {
            self.row_ty = ty;
            self.len = 0;
        }
        self.last_tx = tx;
    }

    #[inline]
    fn find(&self, color: u32) -> Option<u8> {
        for (i, &c) in self.colors.iter().enumerate().take(self.len as usize) {
            if c == color {
                return Some(i as u8);
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, color: u32) {
        if let Some(pos) = self.find(color) {
            let p = pos as usize;
            if p > 0 {
                self.colors.copy_within(0..p, 1);
                self.colors[0] = color;
            }
            return;
        }
        let cap = (self.len as usize).min(15);
        if cap > 0 {
            self.colors.copy_within(0..cap, 1);
        }
        self.colors[0] = color;
        if self.len < 16 {
            self.len += 1;
        }
    }
}

/// Single-pass zero-allocation CPU tile scan returning `(CPU_SCAN_*, first_px_u32)`.
fn classify_cpu_tile(bgra: &[u8], fb_w: u32, x0: u32, y0: u32, tw: u32, th: u32) -> (u8, u32) {
    if tw == 0 || th == 0 {
        return (CPU_SCAN_OPAQUE | CPU_SCAN_SOLID, 0xFF00_0000);
    }
    let stride = fb_w as usize * 4;
    let first_off = (y0 as usize) * stride + (x0 as usize) * 4;
    let first_px = u32::from_le_bytes([
        bgra[first_off],
        bgra[first_off + 1],
        bgra[first_off + 2],
        bgra[first_off + 3],
    ]);
    let mut and_mask = u32::MAX;
    let mut all_same = true;
    let mut horiz_eq = 0u32;
    let mut sharp_step = 0u32;
    let mut vert_neq = 0u32;
    let mut prev_row_first = first_px;

    for py in 0..(th as usize) {
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let row_first = u32::from_le_bytes([
            bgra[row_off],
            bgra[row_off + 1],
            bgra[row_off + 2],
            bgra[row_off + 3],
        ]);
        if py > 0 && row_first != prev_row_first {
            vert_neq += 1;
        }
        prev_row_first = row_first;
        and_mask &= row_first;
        if row_first != first_px {
            all_same = false;
        }
        let mut prev_px = row_first;
        for px in 1..(tw as usize) {
            let p = row_off + px * 4;
            let cur_px = u32::from_le_bytes([bgra[p], bgra[p + 1], bgra[p + 2], bgra[p + 3]]);
            and_mask &= cur_px;
            if cur_px == prev_px {
                horiz_eq += 1;
            } else {
                all_same = false;
                let db = (cur_px & 0xFF).abs_diff(prev_px & 0xFF);
                let dg = ((cur_px >> 8) & 0xFF).abs_diff((prev_px >> 8) & 0xFF);
                let dr = ((cur_px >> 16) & 0xFF).abs_diff((prev_px >> 16) & 0xFF);
                if db.max(dg).max(dr) >= 16 {
                    sharp_step += 1;
                }
                prev_px = cur_px;
            }
        }
    }

    let mut flags = 0u8;
    if (and_mask & 0xFF00_0000) == 0xFF00_0000 {
        flags |= CPU_SCAN_OPAQUE;
    }
    if all_same {
        flags |= CPU_SCAN_SOLID;
    } else {
        let pairs = tw.saturating_sub(1) * th;
        let has_bimodal_runs = pairs > 0
            && horiz_eq * 100 >= pairs * 68
            && sharp_step >= 1
            && sharp_step * 4 >= (pairs - horiz_eq);
        let is_clean_h_divider = horiz_eq == pairs && vert_neq <= 2;
        if has_bimodal_runs || is_clean_h_divider {
            flags |= CPU_SCAN_SCC;
        }
    }
    (flags, first_px)
}

#[inline]
fn fill_bgra_tile_u32(
    dst_bgra: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    color: u32,
) {
    let stride = fb_w as usize * 4;
    let px_bytes = color.to_le_bytes();
    for py in 0..(th as usize) {
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..(tw as usize) {
            let p = row_off + px * 4;
            dst_bgra[p..p + 4].copy_from_slice(&px_bytes);
        }
    }
}

#[inline]
fn write_solid_tile(
    solid_px: u32,
    is_opaque: bool,
    row_cache: &mut RowColorCache,
    out: &mut Vec<u8>,
) {
    let b = solid_px.to_le_bytes();
    if is_opaque && b[3] == 255 {
        out.push(MODE_SOLID);
        out.extend_from_slice(&b[..3]);
        row_cache.insert(u32::from_le_bytes([b[0], b[1], b[2], 255]));
    } else {
        out.push(MODE_SOLID | MODE_FLAG_ALPHA);
        out.extend_from_slice(&b);
        row_cache.insert(solid_px);
    }
}

#[inline]
fn eval_text_ramp_lut(c_bg: u32, c_fg: u32) -> [u32; 16] {
    let bg = c_bg.to_le_bytes();
    let fg = c_fg.to_le_bytes();
    let mut lut = [0u32; 16];
    for t in 0..16u32 {
        let inv = 15 - t;
        let b = (((bg[0] as u32 * inv + fg[0] as u32 * t) * 4369 + 32768) >> 16) as u8;
        let g = (((bg[1] as u32 * inv + fg[1] as u32 * t) * 4369 + 32768) >> 16) as u8;
        let r = (((bg[2] as u32 * inv + fg[2] as u32 * t) * 4369 + 32768) >> 16) as u8;
        lut[t as usize] = u32::from_le_bytes([b, g, r, 255]);
    }
    lut
}

/// Attempt lossless `MODE_SOLID` (1 color) or `MODE_PALETTE` (`2..=16` exact colors) with
/// per-row `RowColorCache` inheritance and XOR-above-row index prediction.
#[allow(clippy::too_many_arguments)]
fn try_write_palette_tile(
    mut ref_bgra: Option<&mut [u8]>,
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    is_opaque: bool,
    row_cache: &mut RowColorCache,
    out: &mut Vec<u8>,
) -> bool {
    if tw == 0 || th == 0 {
        return false;
    }
    let stride = fb_w as usize * 4;
    let mut uniq_colors = [0u32; 16];
    let mut uniq_counts = [0u32; 16];
    let mut n_uniq = 0usize;

    for py in 0..(th as usize) {
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..(tw as usize) {
            let p = row_off + px * 4;
            let c = u32::from_le_bytes([
                cur_bgra[p],
                cur_bgra[p + 1],
                cur_bgra[p + 2],
                if is_opaque { 255 } else { cur_bgra[p + 3] },
            ]);
            // Check MRU slot 0 first (hits 70-95% of background pixels on 1st comparison).
            let mut found = None;
            for (i, &uc) in uniq_colors.iter().enumerate().take(n_uniq) {
                if uc == c {
                    found = Some(i);
                    break;
                }
            }
            if let Some(idx) = found {
                uniq_counts[idx] += 1;
            } else {
                if n_uniq >= 16 {
                    return false;
                }
                uniq_colors[n_uniq] = c;
                uniq_counts[n_uniq] = 1;
                n_uniq += 1;
            }
        }
    }

    if n_uniq == 1 {
        write_solid_tile(uniq_colors[0], is_opaque, row_cache, out);
        if let Some(rf) = ref_bgra.as_deref_mut() {
            fill_bgra_tile_u32(rf, fb_w, x0, y0, tw, th, uniq_colors[0]);
        }
        return true;
    }

    // Build canonical palette: inherited colors from `row_cache` first (in ascending cache slot
    // order, signaled via 2-byte `cache_mask`), followed by new literal colors sorted by frequency.
    let mut cache_mask = 0u16;
    let mut is_cached = [false; 16];
    let mut palette = [0u32; 16];
    let mut pal_len = 0usize;

    for (ci, &cc) in row_cache
        .colors
        .iter()
        .enumerate()
        .take(row_cache.len as usize)
    {
        if is_opaque && (cc >> 24) != 0xFF {
            continue;
        }
        for ui in 0..n_uniq {
            if !is_cached[ui] && uniq_colors[ui] == cc {
                is_cached[ui] = true;
                cache_mask |= 1u16 << ci;
                palette[pal_len] = cc;
                pal_len += 1;
                break;
            }
        }
    }
    let num_cached = pal_len;
    let mut uncached: [(u32, u32); 16] = [(0, 0); 16];
    let mut num_uncached = 0usize;
    for ui in 0..n_uniq {
        if !is_cached[ui] {
            uncached[num_uncached] = (uniq_colors[ui], uniq_counts[ui]);
            num_uncached += 1;
        }
    }
    // Insertion sort descending by count (tie-break ascending by color u32 for determinism).
    for i in 1..num_uncached {
        let item = uncached[i];
        let mut j = i;
        while j > 0
            && (item.1 > uncached[j - 1].1
                || (item.1 == uncached[j - 1].1 && item.0 < uncached[j - 1].0))
        {
            uncached[j] = uncached[j - 1];
            j -= 1;
        }
        uncached[j] = item;
    }
    for &(c, _) in &uncached[..num_uncached] {
        palette[pal_len] = c;
        pal_len += 1;
    }
    debug_assert_eq!(pal_len, n_uniq);

    let (bits_per_idx, idx_bits_code): (usize, u8) = if pal_len <= 2 {
        (1, 0)
    } else if pal_len <= 4 {
        (2, 1)
    } else {
        (4, 2)
    };
    let hdr0 =
        (idx_bits_code << 6) | (if cache_mask != 0 { 1 << 5 } else { 0 }) | ((pal_len - 1) as u8);

    out.push(MODE_PALETTE | if is_opaque { 0 } else { MODE_FLAG_ALPHA });
    out.push(hdr0);
    if cache_mask != 0 {
        out.extend_from_slice(&cache_mask.to_le_bytes());
    }
    for &c in &palette[num_cached..pal_len] {
        let b = c.to_le_bytes();
        if is_opaque {
            out.extend_from_slice(&b[..3]);
        } else {
            out.extend_from_slice(&b);
        }
    }

    let row_packed_bytes = (tw as usize * bits_per_idx).div_ceil(8);
    out.reserve((th as usize) * row_packed_bytes);
    let mut prev_packed = [0u8; 32];
    let mut cur_packed = [0u8; 32];

    for py in 0..(th as usize) {
        cur_packed[..row_packed_bytes].fill(0);
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..(tw as usize) {
            let p = row_off + px * 4;
            let c = u32::from_le_bytes([
                cur_bgra[p],
                cur_bgra[p + 1],
                cur_bgra[p + 2],
                if is_opaque { 255 } else { cur_bgra[p + 3] },
            ]);
            let mut idx = 0u8;
            for (pi, &pc) in palette[..pal_len].iter().enumerate() {
                if pc == c {
                    idx = pi as u8;
                    break;
                }
            }
            let bit_pos = px * bits_per_idx;
            cur_packed[bit_pos >> 3] |= idx << (bit_pos & 7);
        }
        for b in 0..row_packed_bytes {
            out.push(cur_packed[b] ^ prev_packed[b]);
            prev_packed[b] = cur_packed[b];
        }
        if let Some(rf) = ref_bgra.as_deref_mut() {
            let row_bytes = tw as usize * 4;
            rf[row_off..row_off + row_bytes]
                .copy_from_slice(&cur_bgra[row_off..row_off + row_bytes]);
        }
    }

    for &c in palette[..pal_len].iter().rev() {
        row_cache.insert(c);
    }
    true
}

/// Attempt 2-endpoint 4-bit linear blend ramp (`MODE_TEXT_RAMP`) for opaque antialiased text tiles
/// whose intermediate FreeType/GTK shades overflow a 16-color exact palette (`max_ch_err <= 8`).
/// Returns `Some((has_residual_err, lut, indices_64x64))` when emitted.
#[allow(clippy::too_many_arguments)]
fn try_write_text_ramp_core(
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    row_cache: &mut RowColorCache,
    out: &mut Vec<u8>,
) -> Option<(bool, [u32; 16], [u8; 4096])> {
    let total_px = (tw as usize) * (th as usize);
    if total_px < 4 {
        return None;
    }
    let stride = fb_w as usize * 4;

    // 1. Boyer-Moore majority vote over horizontal matching pairs to find flat background `c_bg`.
    let mut cand_bg = u32::from_le_bytes([
        cur_bgra[(y0 as usize) * stride + (x0 as usize) * 4],
        cur_bgra[(y0 as usize) * stride + (x0 as usize) * 4 + 1],
        cur_bgra[(y0 as usize) * stride + (x0 as usize) * 4 + 2],
        255,
    ]);
    let mut vote = 0u32;
    for py in 0..(th as usize) {
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let mut prev = u32::from_le_bytes([
            cur_bgra[row_off],
            cur_bgra[row_off + 1],
            cur_bgra[row_off + 2],
            255,
        ]);
        for px in 1..(tw as usize) {
            let p = row_off + px * 4;
            let cur = u32::from_le_bytes([cur_bgra[p], cur_bgra[p + 1], cur_bgra[p + 2], 255]);
            if cur == prev {
                if vote == 0 {
                    cand_bg = cur;
                    vote = 1;
                } else if cur == cand_bg {
                    vote += 1;
                } else {
                    vote -= 1;
                }
            }
            prev = cur;
        }
    }

    // 2. Verify `c_bg` frequency and locate foreground endpoint `c_fg` at maximum L1 distance.
    let bg_b = cand_bg.to_le_bytes();
    let mut bg_count = 0usize;
    let mut best_fg = cand_bg;
    let mut best_dist = 0u32;
    for py in 0..(th as usize) {
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..(tw as usize) {
            let p = row_off + px * 4;
            let cur = u32::from_le_bytes([cur_bgra[p], cur_bgra[p + 1], cur_bgra[p + 2], 255]);
            if cur == cand_bg {
                bg_count += 1;
            } else {
                let d = cur_bgra[p].abs_diff(bg_b[0]) as u32
                    + cur_bgra[p + 1].abs_diff(bg_b[1]) as u32
                    + cur_bgra[p + 2].abs_diff(bg_b[2]) as u32;
                if d > best_dist || (d == best_dist && cur > best_fg) {
                    best_dist = d;
                    best_fg = cur;
                }
            }
        }
    }
    if bg_count * 4 < total_px || best_dist < 24 || best_fg == cand_bg {
        return None;
    }

    let fg_b = best_fg.to_le_bytes();
    let spans = [
        fg_b[0] as i32 - bg_b[0] as i32,
        fg_b[1] as i32 - bg_b[1] as i32,
        fg_b[2] as i32 - bg_b[2] as i32,
    ];
    let mut dom_ch = 0usize;
    if spans[1].abs() > spans[dom_ch].abs() {
        dom_ch = 1;
    }
    if spans[2].abs() > spans[dom_ch].abs() {
        dom_ch = 2;
    }
    let dom_span = spans[dom_ch];
    if dom_span.abs() < 8 {
        return None;
    }
    let dom_bg = bg_b[dom_ch] as i32;
    let abs_span = dom_span.abs();
    let sign_span = dom_span.signum();

    let lut = eval_text_ramp_lut(cand_bg, best_fg);
    let row_packed_bytes = (tw as usize).div_ceil(2);
    let mut packed_xor = [0u8; 64 * 32];
    let mut prev_packed = [0u8; 32];
    let mut cur_packed = [0u8; 32];
    let mut indices = [0u8; 4096];
    let mut tile_max_err = 0u8;

    for py in 0..(th as usize) {
        cur_packed[..row_packed_bytes].fill(0);
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..(tw as usize) {
            let p = row_off + px * 4;
            let b = cur_bgra[p];
            let g = cur_bgra[p + 1];
            let r = cur_bgra[p + 2];
            let cur = u32::from_le_bytes([b, g, r, 255]);
            let t = if cur == cand_bg {
                0u8
            } else if cur == best_fg {
                15u8
            } else {
                let delta = (cur_bgra[p + dom_ch] as i32 - dom_bg) * sign_span;
                let t_est = ((delta * 15 + (abs_span >> 1)) / abs_span).clamp(0, 15) as usize;
                let lo = t_est.saturating_sub(1);
                let hi = (t_est + 1).min(15);
                let mut best_t = t_est as u8;
                let mut best_l1 = u32::MAX;
                let mut best_merr = u8::MAX;
                for (ti, &lut_c) in lut.iter().enumerate().take(hi + 1).skip(lo) {
                    let lc = lut_c.to_le_bytes();
                    let eb = b.abs_diff(lc[0]);
                    let eg = g.abs_diff(lc[1]);
                    let er = r.abs_diff(lc[2]);
                    let l1 = eb as u32 + eg as u32 + er as u32;
                    if l1 < best_l1 {
                        best_l1 = l1;
                        best_merr = eb.max(eg).max(er);
                        best_t = ti as u8;
                    }
                }
                if best_merr > 8 {
                    return None;
                }
                tile_max_err = tile_max_err.max(best_merr);
                best_t
            };
            indices[py * 64 + px] = t;
            cur_packed[px >> 1] |= t << ((px & 1) * 4);
        }
        let dst_row = py * row_packed_bytes;
        for b_idx in 0..row_packed_bytes {
            packed_xor[dst_row + b_idx] = cur_packed[b_idx] ^ prev_packed[b_idx];
            prev_packed[b_idx] = cur_packed[b_idx];
        }
    }

    let bg_hit = row_cache.find(cand_bg);
    let fg_hit = row_cache.find(best_fg);
    let endpoint_hdr =
        (if bg_hit.is_some() { 0x01 } else { 0 }) | (if fg_hit.is_some() { 0x02 } else { 0 });
    out.push(MODE_TEXT_RAMP);
    out.push(endpoint_hdr);
    if let Some(ci) = bg_hit {
        out.push(ci);
    } else {
        out.extend_from_slice(&bg_b[..3]);
    }
    if let Some(ci) = fg_hit {
        out.push(ci);
    } else {
        out.extend_from_slice(&fg_b[..3]);
    }
    out.extend_from_slice(&packed_xor[..(th as usize) * row_packed_bytes]);

    row_cache.insert(best_fg);
    row_cache.insert(cand_bg);
    Some((tile_max_err > 0, lut, indices))
}

// ---------------------------------------------------------------------------
// AV1-Style 2D Intra Block Copy (`MODE_INTRABC` = 13): Whole-Tile & 8x8 Sub-Block
// ---------------------------------------------------------------------------

const IBC_KX: u64 = 0x517C_C1B7_2722_0A95;
const IBC_KX8: u64 = IBC_KX.wrapping_pow(8);
const IBC_KY: u64 = 0xBF58_476D_1CE4_E5B9;
const IBC_KY8: u64 = IBC_KY.wrapping_pow(8);
const IBC_SETS: usize = 2048;

#[derive(Clone, Copy, Default)]
struct IntraBcEntry {
    tag: u32,
    src_x: u16,
    src_local_y: u16,
}

/// 2-way set-associative L1-resident (`32 KiB`) hash table of non-solid 8x8 blocks in the
/// current horizontal band (`Way 0` retains first occurrence; `Way 1` holds MRU occurrence).
struct IntraBcHashTable {
    sets: [[IntraBcEntry; 2]; IBC_SETS],
}

impl IntraBcHashTable {
    fn new() -> Self {
        Self {
            sets: [[IntraBcEntry::default(); 2]; IBC_SETS],
        }
    }

    #[inline]
    fn split_hash(h: u64) -> (usize, u32) {
        let idx = (h as usize) & (IBC_SETS - 1);
        let tag = ((h >> 16) as u32) | 1; // bit 0 = 1 reserves 0 for empty slot
        (idx, tag)
    }

    #[inline]
    fn insert(&mut self, h: u64, src_x: u16, src_local_y: u16) {
        let (idx, tag) = Self::split_hash(h);
        let set = &mut self.sets[idx];
        let entry = IntraBcEntry {
            tag,
            src_x,
            src_local_y,
        };
        if set[0].tag == 0 {
            set[0] = entry;
        } else if set[0].tag == tag && set[0].src_x == src_x && set[0].src_local_y == src_local_y {
            // Already present in pinned slot
        } else {
            set[1] = entry;
        }
    }

    #[inline]
    fn lookup(&self, h: u64) -> [Option<(u32, u32)>; 2] {
        let (idx, tag) = Self::split_hash(h);
        let set = &self.sets[idx];
        // Test MRU Way 1 first, then pinned first-occurrence Way 0.
        let w1 = (set[1].tag == tag).then_some((set[1].src_x as u32, set[1].src_local_y as u32));
        let w0 = (set[0].tag == tag).then_some((set[0].src_x as u32, set[0].src_local_y as u32));
        [w1, w0]
    }

    /// Index all non-solid 8x8 pixel windows of a reconstructed screen-content tile in `O(tw * th)`
    /// via a 2D Rabin-Karp rolling hash over `Z / 2^64 Z` (exact match to `hash_8x8_direct`).
    fn insert_tile(
        &mut self,
        ref_bgra: &[u8],
        fb_w: u32,
        x0: u32,
        local_y0: u32,
        tw: u32,
        th: u32,
    ) {
        let w = tw as usize;
        let h = th as usize;
        if w < 8 || h < 8 || (x0 + tw) > u16::MAX as u32 || (local_y0 + th) > u16::MAX as u32 {
            return;
        }
        let stride = fb_w as usize * 4;
        let nx = w - 7;
        let ny = h - 7;

        let mut px_grid = [[0u32; 64]; 64];
        let mut h_rows = [[0u64; 57]; 64];
        let mut h_solid = [[false; 57]; 64];

        for py in 0..h {
            let row_off = (local_y0 as usize + py) * stride + (x0 as usize) * 4;
            let mut ph_row = [0u64; 64];
            for px in 0..w {
                let p = row_off + px * 4;
                let c = u32::from_le_bytes([
                    ref_bgra[p],
                    ref_bgra[p + 1],
                    ref_bgra[p + 2],
                    ref_bgra[p + 3],
                ]);
                px_grid[py][px] = c;
                ph_row[px] = ibc_px_hash(c);
            }
            // Horizontal right-to-left identical-pixel run count for O(1) solid-strip test.
            let mut run = 1u8;
            if nx - 1 < w {
                // Check tail `w-7..w`
                for px in ((w - 7)..(w - 1)).rev() {
                    run = if px_grid[py][px] == px_grid[py][px + 1] {
                        run + 1
                    } else {
                        1
                    };
                }
            }
            for px in (0..nx).rev() {
                run = if px + 1 < w && px_grid[py][px] == px_grid[py][px + 1] {
                    run.saturating_add(1)
                } else {
                    1
                };
                h_solid[py][px] = run >= 8;
            }
            let mut acc = 0u64;
            for &ph in &ph_row[..8] {
                acc = acc.wrapping_mul(IBC_KX).wrapping_add(ph);
            }
            h_rows[py][0] = acc;
            for px in 1..nx {
                acc = acc
                    .wrapping_mul(IBC_KX)
                    .wrapping_add(ph_row[px + 7])
                    .wrapping_sub(ph_row[px - 1].wrapping_mul(IBC_KX8));
                h_rows[py][px] = acc;
            }
        }

        for px in 0..nx {
            let mut v_solid_run = 0u8;
            for py in 0..7 {
                if h_solid[py][px] && (py == 0 || px_grid[py][px] == px_grid[py - 1][px]) {
                    v_solid_run += 1;
                } else if h_solid[py][px] {
                    v_solid_run = 1;
                } else {
                    v_solid_run = 0;
                }
            }
            let mut acc2d = 0u64;
            for r in &h_rows[..8] {
                acc2d = acc2d.wrapping_mul(IBC_KY).wrapping_add(r[px]);
            }
            for py in 0..ny {
                let bot = py + 7;
                if h_solid[bot][px] && (bot == 0 || px_grid[bot][px] == px_grid[bot - 1][px]) {
                    v_solid_run = v_solid_run.saturating_add(1);
                } else if h_solid[bot][px] {
                    v_solid_run = 1;
                } else {
                    v_solid_run = 0;
                }
                if v_solid_run < 8 {
                    self.insert(
                        acc2d,
                        (x0 + px as u32) as u16,
                        (local_y0 + py as u32) as u16,
                    );
                }
                if py + 1 < ny {
                    acc2d = acc2d
                        .wrapping_mul(IBC_KY)
                        .wrapping_add(h_rows[py + 8][px])
                        .wrapping_sub(h_rows[py][px].wrapping_mul(IBC_KY8));
                }
            }
        }
    }
}

#[inline]
fn ibc_px_hash(c: u32) -> u64 {
    let v = (c as u64)
        .wrapping_add(1)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    v ^ (v >> 32)
}

/// Compute `(is_solid, exact_2d_hash)` for a single 8x8 BGRA block at `(x, y)`.
#[inline]
fn hash_8x8_direct(
    bgra: &[u8],
    fb_w: u32,
    x: u32,
    y: u32,
    force_opaque_alpha: bool,
) -> (bool, u64) {
    let stride = fb_w as usize * 4;
    let p0 = (y as usize) * stride + (x as usize) * 4;
    let first = u32::from_le_bytes([
        bgra[p0],
        bgra[p0 + 1],
        bgra[p0 + 2],
        if force_opaque_alpha {
            255
        } else {
            bgra[p0 + 3]
        },
    ]);
    let mut all_same = true;
    let mut acc2d = 0u64;
    for dy in 0..8usize {
        let row_off = (y as usize + dy) * stride + (x as usize) * 4;
        let mut row_h = 0u64;
        for dx in 0..8usize {
            let p = row_off + dx * 4;
            let c = u32::from_le_bytes([
                bgra[p],
                bgra[p + 1],
                bgra[p + 2],
                if force_opaque_alpha { 255 } else { bgra[p + 3] },
            ]);
            if c != first {
                all_same = false;
            }
            row_h = row_h.wrapping_mul(IBC_KX).wrapping_add(ibc_px_hash(c));
        }
        acc2d = acc2d.wrapping_mul(IBC_KY).wrapping_add(row_h);
    }
    (all_same, acc2d)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn block_8x8_equals(
    src_bgra: &[u8],
    dst_bgra: &[u8],
    fb_w: u32,
    sx: u32,
    sy: u32,
    dx: u32,
    dy: u32,
    force_opaque_alpha: bool,
) -> bool {
    let stride = fb_w as usize * 4;
    for py in 0..8usize {
        let s_off = (sy as usize + py) * stride + (sx as usize) * 4;
        let d_off = (dy as usize + py) * stride + (dx as usize) * 4;
        if !force_opaque_alpha {
            if src_bgra[s_off..s_off + 32] != dst_bgra[d_off..d_off + 32] {
                return false;
            }
        } else {
            for px in 0..8usize {
                let sp = s_off + px * 4;
                let dp = d_off + px * 4;
                if src_bgra[sp..sp + 3] != dst_bgra[dp..dp + 3] || src_bgra[sp + 3] != 255 {
                    return false;
                }
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn try_write_whole_tile_intrabc(
    ref_bgra: &mut [u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    local_y0: u32,
    tw: u32,
    th: u32,
    is_opaque: bool,
    y_offset: u32,
    ibc: &IntraBcHashTable,
    out: &mut Vec<u8>,
) -> bool {
    if tw < 8 || th < 8 {
        return false;
    }
    let band_px_h = (ref_bgra.len() / (fb_w as usize * 4)) as u32;
    let sub_cols = (tw / 8) as usize;
    let sub_rows = (th / 8) as usize;

    // Anchor on the first non-solid 8x8 grid sub-block to probe candidate whole-tile copies in O(1).
    for by in 0..sub_rows {
        let off_y = (by as u32) * 8;
        for bx in 0..sub_cols {
            let off_x = (bx as u32) * 8;
            let (solid, h) =
                hash_8x8_direct(cur_bgra, fb_w, x0 + off_x, local_y0 + off_y, is_opaque);
            if solid {
                continue;
            }
            for cand in ibc.lookup(h).into_iter().flatten() {
                let (sx_b, sy_b) = cand;
                if sx_b < off_x || sy_b < off_y {
                    continue;
                }
                let cand_sx = sx_b - off_x;
                let cand_sy = sy_b - off_y;
                let global_sy = cand_sy + y_offset;
                if cand_sx + tw > fb_w
                    || cand_sy + th > band_px_h
                    || cand_sx > u16::MAX as u32
                    || global_sy > u16::MAX as u32
                {
                    continue;
                }
                // Enforce strict raster causality (also implies disjointness from `(x0, local_y0, tw, th)`),
                // ensuring every tile touched by `(cand_sx, cand_sy, tw, th)` has already been decoded.
                let causal = cand_sy + th <= local_y0
                    || (cand_sy + th <= local_y0 + th && cand_sx + tw <= x0);
                if !causal {
                    continue;
                }
                if tile_equals_shifted(
                    ref_bgra, cur_bgra, fb_w, cand_sx, cand_sy, x0, local_y0, tw, th,
                ) {
                    out.push(MODE_INTRABC | if is_opaque { 0 } else { MODE_FLAG_ALPHA });
                    out.push(0); // sub_hdr = 0 (whole-tile copy)
                    out.extend_from_slice(&(cand_sx as u16).to_le_bytes());
                    out.extend_from_slice(&(global_sy as u16).to_le_bytes());
                    let stride = fb_w as usize * 4;
                    let row_bytes = tw as usize * 4;
                    for py in 0..(th as usize) {
                        let off = (local_y0 as usize + py) * stride + (x0 as usize) * 4;
                        ref_bgra[off..off + row_bytes]
                            .copy_from_slice(&cur_bgra[off..off + row_bytes]);
                    }
                    return true;
                }
            }
            return false;
        }
    }
    false
}

struct SubBlockIntraBcPlan {
    bg_mask: u64,
    bg_color: u32,
    copy_mask: u64,
    coords: [(u16, u16); 64],
    matched_count: usize,
    bg_count: usize,
    non_solid_subs: usize,
}

#[allow(clippy::too_many_arguments)]
fn plan_subblock_intrabc(
    ref_bgra: &[u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    local_y0: u32,
    tw: u32,
    th: u32,
    is_opaque: bool,
    y_offset: u32,
    ibc: &IntraBcHashTable,
) -> SubBlockIntraBcPlan {
    let band_px_h = (ref_bgra.len() / (fb_w as usize * 4)) as u32;
    let stride = fb_w as usize * 4;
    let sub_cols = (tw as usize).div_ceil(8);
    let sub_rows = (th as usize).div_ceil(8);
    let mut plan = SubBlockIntraBcPlan {
        bg_mask: 0,
        bg_color: 0,
        copy_mask: 0,
        coords: [(0, 0); 64],
        matched_count: 0,
        bg_count: 0,
        non_solid_subs: 0,
    };

    let mut solid_sub_mask = 0u64;
    let mut solid_sub_colors = [0u32; 64];

    // Tiny 128-entry stack hash table for intra-tile matches from earlier sub-blocks `< sidx`.
    let mut intra_tags = [0u32; 128];
    let mut intra_pos = [(0u16, 0u16); 128];

    for by in 0..sub_rows {
        let dst_local_y = local_y0 + (by as u32) * 8;
        let bh = (local_y0 + th - dst_local_y).min(8);
        for bx in 0..sub_cols {
            let sidx = by * sub_cols + bx;
            let dst_x = x0 + (bx as u32) * 8;
            let bw = (x0 + tw - dst_x).min(8);
            if bw == 8 && bh == 8 {
                let (solid, h) = hash_8x8_direct(cur_bgra, fb_w, dst_x, dst_local_y, is_opaque);
                if solid {
                    let p0 = (dst_local_y as usize) * stride + (dst_x as usize) * 4;
                    solid_sub_mask |= 1u64 << sidx;
                    solid_sub_colors[sidx] = u32::from_le_bytes([
                        cur_bgra[p0],
                        cur_bgra[p0 + 1],
                        cur_bgra[p0 + 2],
                        if is_opaque { 255 } else { cur_bgra[p0 + 3] },
                    ]);
                } else {
                    plan.non_solid_subs += 1;
                    let mut hit: Option<(u16, u16)> = None;

                    // 1. Search external causal tiles in `ibc`.
                    for (cand_sx, cand_sy) in ibc.lookup(h).into_iter().flatten() {
                        let global_sy = cand_sy + y_offset;
                        if cand_sx + 8 > fb_w
                            || cand_sy + 8 > band_px_h
                            || cand_sx > u16::MAX as u32
                            || global_sy > u16::MAX as u32
                        {
                            continue;
                        }
                        let disjoint = cand_sx + 8 <= x0
                            || x0 + tw <= cand_sx
                            || cand_sy + 8 <= local_y0
                            || local_y0 + th <= cand_sy;
                        if disjoint
                            && block_8x8_equals(
                                ref_bgra,
                                cur_bgra,
                                fb_w,
                                cand_sx,
                                cand_sy,
                                dst_x,
                                dst_local_y,
                                is_opaque,
                            )
                        {
                            hit = Some((cand_sx as u16, global_sy as u16));
                            break;
                        }
                    }

                    // 2. Search already-completed intra-tile sub-blocks `< sidx`.
                    if hit.is_none() {
                        let i_slot = (h as usize) & 127;
                        let i_tag = ((h >> 16) as u32) | 1;
                        if intra_tags[i_slot] == i_tag {
                            let (isx, isy) =
                                (intra_pos[i_slot].0 as u32, intra_pos[i_slot].1 as u32);
                            let global_sy = isy + y_offset;
                            let causal_in_tile = isx >= x0
                                && isx + 8 <= x0 + tw
                                && isy >= local_y0
                                && isy + 8 <= local_y0 + th
                                && (isy + 8 <= dst_local_y
                                    || (isy + 8 <= dst_local_y + 8 && isx + 8 <= dst_x));
                            if causal_in_tile
                                && isx <= u16::MAX as u32
                                && global_sy <= u16::MAX as u32
                                && block_8x8_equals(
                                    cur_bgra,
                                    cur_bgra,
                                    fb_w,
                                    isx,
                                    isy,
                                    dst_x,
                                    dst_local_y,
                                    is_opaque,
                                )
                            {
                                hit = Some((isx as u16, global_sy as u16));
                            }
                        }
                    }

                    if let Some(coord) = hit {
                        plan.copy_mask |= 1u64 << sidx;
                        plan.coords[plan.matched_count] = coord;
                        plan.matched_count += 1;
                    } else if dst_x <= u16::MAX as u32 && dst_local_y <= u16::MAX as u32 {
                        let i_slot = (h as usize) & 127;
                        intra_tags[i_slot] = ((h >> 16) as u32) | 1;
                        intra_pos[i_slot] = (dst_x as u16, dst_local_y as u16);
                    }
                }
            }
        }
    }

    // Identify dominant solid 8x8 background color so solid background sub-blocks cost 0 literal bytes.
    if solid_sub_mask != 0 {
        let mut uniq_c = [0u32; 64];
        let mut uniq_n = [0u8; 64];
        let mut n_u = 0usize;
        let num_subs = sub_cols * sub_rows;
        for (sidx, &c) in solid_sub_colors.iter().enumerate().take(num_subs) {
            if (solid_sub_mask & (1u64 << sidx)) != 0 {
                let mut found = None;
                for (i, &uc) in uniq_c.iter().enumerate().take(n_u) {
                    if uc == c {
                        found = Some(i);
                        break;
                    }
                }
                if let Some(i) = found {
                    uniq_n[i] += 1;
                } else {
                    uniq_c[n_u] = c;
                    uniq_n[n_u] = 1;
                    n_u += 1;
                }
            }
        }
        let mut best_i = 0usize;
        for i in 1..n_u {
            if uniq_n[i] > uniq_n[best_i] {
                best_i = i;
            }
        }
        let dom_bg = uniq_c[best_i];
        plan.bg_color = dom_bg;
        for (sidx, &c) in solid_sub_colors.iter().enumerate().take(num_subs) {
            if (solid_sub_mask & (1u64 << sidx)) != 0 && c == dom_bg {
                plan.bg_mask |= 1u64 << sidx;
                plan.bg_count += 1;
            }
        }
    }
    plan
}

#[allow(clippy::too_many_arguments)]
fn emit_subblock_intrabc(
    ref_bgra: &mut [u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    local_y0: u32,
    tw: u32,
    th: u32,
    is_opaque: bool,
    plan: &SubBlockIntraBcPlan,
    out: &mut Vec<u8>,
) {
    let stride = fb_w as usize * 4;
    let sub_cols = (tw as usize).div_ceil(8);
    let sub_rows = (th as usize).div_ceil(8);
    let ch_bytes = if is_opaque { 3usize } else { 4usize };

    out.push(MODE_INTRABC | if is_opaque { 0 } else { MODE_FLAG_ALPHA });
    out.push(1); // sub_hdr = 1 (bg_mask + optional bg_color + copy_mask + coords + literals)
    out.extend_from_slice(&plan.bg_mask.to_le_bytes());
    if plan.bg_mask != 0 {
        let b = plan.bg_color.to_le_bytes();
        if is_opaque {
            out.extend_from_slice(&b[..3]);
        } else {
            out.extend_from_slice(&b);
        }
    }
    out.extend_from_slice(&plan.copy_mask.to_le_bytes());
    for &(sx, sy) in &plan.coords[..plan.matched_count] {
        out.extend_from_slice(&sx.to_le_bytes());
        out.extend_from_slice(&sy.to_le_bytes());
    }
    let skip_mask = plan.bg_mask | plan.copy_mask;
    for by in 0..sub_rows {
        let dst_local_y = local_y0 + (by as u32) * 8;
        let bh = (local_y0 + th - dst_local_y).min(8) as usize;
        for bx in 0..sub_cols {
            let sidx = by * sub_cols + bx;
            if (skip_mask & (1u64 << sidx)) != 0 {
                continue;
            }
            let dst_x = x0 + (bx as u32) * 8;
            let bw = (x0 + tw - dst_x).min(8) as usize;
            for py in 0..bh {
                let row_off = (dst_local_y as usize + py) * stride + (dst_x as usize) * 4;
                if is_opaque {
                    for px in 0..bw {
                        let p = row_off + px * 4;
                        out.extend_from_slice(&cur_bgra[p..p + 3]);
                    }
                } else {
                    out.extend_from_slice(&cur_bgra[row_off..row_off + bw * ch_bytes]);
                }
            }
        }
    }

    let row_bytes = tw as usize * 4;
    for py in 0..(th as usize) {
        let off = (local_y0 as usize + py) * stride + (x0 as usize) * 4;
        ref_bgra[off..off + row_bytes].copy_from_slice(&cur_bgra[off..off + row_bytes]);
    }
}

/// Encode a screen-content or lossless tile (`MODE_INTRABC` whole -> `MODE_PALETTE` ->
/// `MODE_INTRABC` 8x8 / `MODE_TEXT_RAMP` -> `XOR/RAW`).
/// Returns `true` iff `MODE_TEXT_RAMP` was chosen with non-zero (`<= 8`) AA quantization error
/// so the caller marks the tile for idle lossless cleanup.
#[allow(clippy::too_many_arguments)]
fn write_scc_or_lossless_tile(
    ref_bgra: &mut [u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    is_opaque: bool,
    is_scc: bool,
    force_raw: bool,
    allow_ramp: bool,
    row_cache: &mut RowColorCache,
    intrabc: Option<(&mut IntraBcHashTable, u32)>,
    out: &mut Vec<u8>,
) -> bool {
    if is_scc {
        if let Some((ref ibc, y_offset)) = intrabc {
            if try_write_whole_tile_intrabc(
                ref_bgra, cur_bgra, fb_w, x0, y0, tw, th, is_opaque, y_offset, ibc, out,
            ) {
                return false;
            }
        }
    }
    if try_write_palette_tile(
        Some(ref_bgra),
        cur_bgra,
        fb_w,
        x0,
        y0,
        tw,
        th,
        is_opaque,
        row_cache,
        out,
    ) {
        if is_scc {
            if let Some((ibc, _)) = intrabc {
                ibc.insert_tile(ref_bgra, fb_w, x0, y0, tw, th);
            }
        }
        return false;
    }

    let ibc_plan = if is_scc && tw >= 8 && th >= 8 {
        intrabc.as_ref().map(|&(ref ibc, y_offset)| {
            plan_subblock_intrabc(
                ref_bgra, cur_bgra, fb_w, x0, y0, tw, th, is_opaque, y_offset, ibc,
            )
        })
    } else {
        None
    };

    if let Some(ref plan) = ibc_plan {
        let unmatched_non_solid = plan.non_solid_subs.saturating_sub(plan.matched_count);
        if plan.matched_count >= 2 && (!allow_ramp || !is_opaque || unmatched_non_solid <= 3) {
            emit_subblock_intrabc(
                ref_bgra, cur_bgra, fb_w, x0, y0, tw, th, is_opaque, plan, out,
            );
            if let Some((ibc, _)) = intrabc {
                ibc.insert_tile(ref_bgra, fb_w, x0, y0, tw, th);
            }
            return false;
        }
    }

    if allow_ramp && is_opaque {
        if let Some((has_err, lut, indices)) =
            try_write_text_ramp_core(cur_bgra, fb_w, x0, y0, tw, th, row_cache, out)
        {
            let stride = fb_w as usize * 4;
            for py in 0..(th as usize) {
                let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
                for px in 0..(tw as usize) {
                    let p = row_off + px * 4;
                    let c = lut[indices[py * 64 + px] as usize].to_le_bytes();
                    ref_bgra[p..p + 4].copy_from_slice(&c);
                }
            }
            if is_scc {
                if let Some((ibc, _)) = intrabc {
                    ibc.insert_tile(ref_bgra, fb_w, x0, y0, tw, th);
                }
            }
            return has_err;
        }
    }

    if let Some(ref plan) = ibc_plan {
        if plan.matched_count >= 2 || plan.bg_count >= 16 {
            emit_subblock_intrabc(
                ref_bgra, cur_bgra, fb_w, x0, y0, tw, th, is_opaque, plan, out,
            );
            if let Some((ibc, _)) = intrabc {
                ibc.insert_tile(ref_bgra, fb_w, x0, y0, tw, th);
            }
            return false;
        }
    }

    write_lossless_tile(ref_bgra, cur_bgra, fb_w, x0, y0, tw, th, force_raw, out);
    if is_scc {
        if let Some((ibc, _)) = intrabc {
            ibc.insert_tile(ref_bgra, fb_w, x0, y0, tw, th);
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn write_lossless_tile(
    ref_bgra: &mut [u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    force_raw: bool,
    out: &mut Vec<u8>,
) {
    let stride = fb_w as usize * 4;
    let row_bytes = tw as usize * 4;
    let use_xor = if force_raw {
        false
    } else {
        // Count unchanged pixels: if >= 40% are identical, XOR produces long zero runs for LZ4.
        let same = count_identical_pixels(ref_bgra, cur_bgra, fb_w, x0, y0, tw, th);
        let total = (tw as usize) * (th as usize);
        same * 5 >= total * 2
    };

    if use_xor {
        out.push(MODE_LOSSLESS_XOR);
        out.reserve(row_bytes * (th as usize));
        for py in 0..(th as usize) {
            let off = (y0 as usize + py) * stride + (x0 as usize) * 4;
            xor_encode_row(
                &mut ref_bgra[off..off + row_bytes],
                &cur_bgra[off..off + row_bytes],
                out,
            );
        }
    } else {
        write_lossless_raw_or_med(cur_bgra, fb_w, x0, y0, tw, th, out);
        for py in 0..(th as usize) {
            let off = (y0 as usize + py) * stride + (x0 as usize) * 4;
            ref_bgra[off..off + row_bytes].copy_from_slice(&cur_bgra[off..off + row_bytes]);
        }
    }
}

/// JPEG-LS / JPEG XL Modular `MED` (Median Edge Detector) causal gradient predictor.
#[inline]
fn med_predict(l: u8, t: u8, tl: u8) -> u8 {
    let li = l as i32;
    let ti = t as i32;
    let tli = tl as i32;
    let max_lt = li.max(ti);
    let min_lt = li.min(ti);
    if tli >= max_lt {
        min_lt as u8
    } else if tli <= min_lt {
        max_lt as u8
    } else {
        (li + ti - tli).clamp(0, 255) as u8
    }
}

/// Emit a raw lossless tile using either JPEG-LS/JXL `MED + Subtract-Green` (`MODE_LOSSLESS_RAW | MODE_FLAG_LOSSLESS_MED`)
/// when it lowers pixel residual energy on photos/gradients, or plain `MODE_LOSSLESS_RAW`.
#[allow(clippy::too_many_arguments)]
fn write_lossless_raw_or_med(
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    out: &mut Vec<u8>,
) {
    let stride = fb_w as usize * 4;
    let tw_u = tw as usize;
    let th_u = th as usize;
    let row_bytes = tw_u * 4;

    // Quick subsampled check: use MED + Subtract-Green when it lowers L1 gradient energy
    // (including alpha energy on translucent tiles, with threshold scaled to sample count).
    let use_med = if tw_u >= 8 && th_u >= 8 {
        let mut raw_energy = 0u32;
        let mut med_energy = 0u32;
        let mut sample_count = 0u32;
        for py in (1..th_u).step_by(4) {
            let row = (y0 as usize + py) * stride + (x0 as usize) * 4;
            let prev_row = row - stride;
            for px in (1..tw_u).step_by(4) {
                let p = row + px * 4;
                let pl = p - 4;
                let pt = prev_row + px * 4;
                let ptl = pt - 4;
                let rb = cur_bgra[p].wrapping_sub(cur_bgra[pl]) as i8;
                let rg = cur_bgra[p + 1].wrapping_sub(cur_bgra[pl + 1]) as i8;
                let rr = cur_bgra[p + 2].wrapping_sub(cur_bgra[pl + 2]) as i8;
                let ra = cur_bgra[p + 3].wrapping_sub(cur_bgra[pl + 3]) as i8;
                raw_energy += rb.unsigned_abs() as u32
                    + rg.unsigned_abs() as u32
                    + rr.unsigned_abs() as u32
                    + ra.unsigned_abs() as u32;

                let mb = cur_bgra[p].wrapping_sub(med_predict(
                    cur_bgra[pl],
                    cur_bgra[pt],
                    cur_bgra[ptl],
                ));
                let mg = cur_bgra[p + 1].wrapping_sub(med_predict(
                    cur_bgra[pl + 1],
                    cur_bgra[pt + 1],
                    cur_bgra[ptl + 1],
                ));
                let mr = cur_bgra[p + 2].wrapping_sub(med_predict(
                    cur_bgra[pl + 2],
                    cur_bgra[pt + 2],
                    cur_bgra[ptl + 2],
                ));
                let ma = cur_bgra[p + 3].wrapping_sub(med_predict(
                    cur_bgra[pl + 3],
                    cur_bgra[pt + 3],
                    cur_bgra[ptl + 3],
                ));
                let mb_sg = mb.wrapping_sub(mg) as i8;
                let mr_sg = mr.wrapping_sub(mg) as i8;
                med_energy += mb_sg.unsigned_abs() as u32
                    + (mg as i8).unsigned_abs() as u32
                    + mr_sg.unsigned_abs() as u32
                    + (ma as i8).unsigned_abs() as u32;
                sample_count += 1;
            }
        }
        let min_energy = (sample_count / 4).max(8);
        med_energy * 10 < raw_energy * 8 && raw_energy >= min_energy
    } else {
        false
    };

    if use_med {
        out.push(MODE_LOSSLESS_RAW | MODE_FLAG_LOSSLESS_MED);
        out.reserve(row_bytes * th_u);
        for py in 0..th_u {
            let row = (y0 as usize + py) * stride + (x0 as usize) * 4;
            let prev_row = if py > 0 { row - stride } else { 0 };
            for px in 0..tw_u {
                let p = row + px * 4;
                let mut res = [0u8; 4];
                for c in 0..4 {
                    let l = if px > 0 { cur_bgra[p - 4 + c] } else { 0 };
                    let t = if py > 0 {
                        cur_bgra[prev_row + px * 4 + c]
                    } else {
                        0
                    };
                    let tl = if px > 0 && py > 0 {
                        cur_bgra[prev_row + (px - 1) * 4 + c]
                    } else {
                        0
                    };
                    res[c] = cur_bgra[p + c].wrapping_sub(med_predict(l, t, tl));
                }
                // Subtract-Green on RGB residuals
                out.push(res[0].wrapping_sub(res[1]));
                out.push(res[1]);
                out.push(res[2].wrapping_sub(res[1]));
                out.push(res[3]);
            }
        }
    } else {
        out.push(MODE_LOSSLESS_RAW);
        out.reserve(row_bytes * th_u);
        for py in 0..th_u {
            let off = (y0 as usize + py) * stride + (x0 as usize) * 4;
            out.extend_from_slice(&cur_bgra[off..off + row_bytes]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_lossless_med_tile(
    raw: &[u8],
    pos: &mut usize,
    bgra_mut: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> Result<()> {
    let stride = fb_w as usize * 4;
    let tw_u = tw as usize;
    let th_u = th as usize;
    let needed = tw_u * th_u * 4;
    if *pos + needed > raw.len() {
        bail!("unexpected EOF reading lossless MED tile");
    }
    for py in 0..th_u {
        let row = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let prev_row = if py > 0 { row - stride } else { 0 };
        for px in 0..tw_u {
            let p = row + px * 4;
            let d0 = raw[*pos];
            let d1 = raw[*pos + 1];
            let d2 = raw[*pos + 2];
            let d3 = raw[*pos + 3];
            *pos += 4;
            let res = [d0.wrapping_add(d1), d1, d2.wrapping_add(d1), d3];
            for c in 0..4 {
                let l = if px > 0 { bgra_mut[p - 4 + c] } else { 0 };
                let t = if py > 0 {
                    bgra_mut[prev_row + px * 4 + c]
                } else {
                    0
                };
                let tl = if px > 0 && py > 0 {
                    bgra_mut[prev_row + (px - 1) * 4 + c]
                } else {
                    0
                };
                bgra_mut[p + c] = med_predict(l, t, tl).wrapping_add(res[c]);
            }
        }
    }
    Ok(())
}

/// Encode an extracted 64x64 VRAM tile via `MODE_PALETTE` -> `MODE_TEXT_RAMP` -> `XOR/RAW`.
/// Returns `Some((has_err, recon_tile_64x64))` only when `MODE_TEXT_RAMP` had `has_err == true`
/// so the VRAM caller can scatter the exact ramp reconstruction back to VRAM `ref_bgra`.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "gpu-encoder")]
fn write_lossless_tile_extracted(
    cur_tile_64: &[u8],
    ref_tile_64: &[u8],
    tw: u32,
    th: u32,
    force_raw: bool,
    allow_ramp: bool,
    row_cache: &mut RowColorCache,
    out: &mut Vec<u8>,
) -> Option<(bool, [u8; 16384])> {
    let is_opaque = tile_is_opaque(cur_tile_64, 64, 0, 0, tw, th);
    if try_write_palette_tile(
        None,
        cur_tile_64,
        64,
        0,
        0,
        tw,
        th,
        is_opaque,
        row_cache,
        out,
    ) {
        return None;
    }
    if allow_ramp && is_opaque {
        if let Some((has_err, lut, indices)) =
            try_write_text_ramp_core(cur_tile_64, 64, 0, 0, tw, th, row_cache, out)
        {
            if has_err {
                let mut recon = [0u8; 16384];
                for py in 0..(th as usize) {
                    let row_off = py * 256;
                    for px in 0..(tw as usize) {
                        let p = row_off + px * 4;
                        let c = lut[indices[py * 64 + px] as usize].to_le_bytes();
                        recon[p..p + 4].copy_from_slice(&c);
                    }
                }
                return Some((true, recon));
            }
            return None;
        }
    }

    let stride = 64usize * 4;
    let row_bytes = tw as usize * 4;
    let use_xor = if force_raw {
        false
    } else {
        let same = count_identical_pixels(ref_tile_64, cur_tile_64, 64, 0, 0, tw, th);
        let total = (tw as usize) * (th as usize);
        same * 5 >= total * 2
    };

    if use_xor {
        out.push(MODE_LOSSLESS_XOR);
        out.reserve(row_bytes * (th as usize));
        for py in 0..(th as usize) {
            let off = py * stride;
            for b in 0..row_bytes {
                out.push(cur_tile_64[off + b] ^ ref_tile_64[off + b]);
            }
        }
    } else {
        write_lossless_raw_or_med(cur_tile_64, 64, 0, 0, tw, th, out);
    }
    None
}

#[inline]
fn zigzag_i8(d: i8) -> u8 {
    ((d << 1) ^ (d >> 7)) as u8
}

#[inline]
fn unzigzag_u8(u: u8) -> i8 {
    ((u >> 1) ^ 0u8.wrapping_sub(u & 1)) as i8
}

const RICE_MAX_UNARY: u32 = 15;

struct RiceBitWriter<'a> {
    out: &'a mut Vec<u8>,
    acc: u64,
    bits: u32,
}

impl<'a> RiceBitWriter<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, count: u32) {
        if count == 0 {
            return;
        }
        self.acc = (self.acc << count) | (val as u64);
        self.bits += count;
        while self.bits >= 8 {
            self.bits -= 8;
            self.out.push((self.acc >> self.bits) as u8);
        }
    }

    #[inline]
    fn write_rice(&mut self, u: u8, k: u8) {
        let q = (u >> k) as u32;
        if q < RICE_MAX_UNARY {
            // `q` zero bits followed by a `1` bit = value `1` in `q + 1` bits.
            self.write_bits(1, q + 1);
            if k > 0 {
                let rem = (u & ((1u8 << k) - 1)) as u32;
                self.write_bits(rem, k as u32);
            }
        } else {
            // Escape: 15 zero bits + `1` bit + raw 8-bit `u`.
            self.write_bits(1, RICE_MAX_UNARY + 1);
            self.write_bits(u as u32, 8);
        }
    }

    fn finish(mut self) {
        if self.bits > 0 {
            let pad = 8 - self.bits;
            self.out.push((self.acc << pad) as u8);
            self.bits = 0;
        }
    }
}

struct RiceBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    acc: u64,
    bits: u32,
}

impl<'a> RiceBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn ensure_bits(&mut self, need: u32) -> Result<()> {
        while self.bits < need {
            if self.byte_pos >= self.data.len() {
                bail!("unexpected EOF reading lossless residual bitstream");
            }
            self.acc = (self.acc << 8) | (self.data[self.byte_pos] as u64);
            self.byte_pos += 1;
            self.bits += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, count: u32) -> Result<u32> {
        if count == 0 {
            return Ok(0);
        }
        self.ensure_bits(count)?;
        self.bits -= count;
        let mask = (1u64 << count) - 1;
        Ok(((self.acc >> self.bits) & mask) as u32)
    }

    #[inline]
    fn read_rice(&mut self, k: u8) -> Result<u8> {
        let mut q = 0u32;
        loop {
            let bit = self.read_bits(1)?;
            if bit == 1 {
                break;
            }
            q += 1;
            if q > RICE_MAX_UNARY {
                bail!("invalid Rice unary prefix in lossless residual");
            }
        }
        if q < RICE_MAX_UNARY {
            let rem = self.read_bits(k as u32)?;
            Ok(((q << k) | rem) as u8)
        } else {
            Ok(self.read_bits(8)? as u8)
        }
    }
}

/// Encode a lossless refinement tile reusing the lossy `ref_bgra` preview already on the client
/// via 16x16 sub-block adaptive Golomb-Rice coding (`u16` non-zero sub-block skip mask + per-sub-block
/// 3-bit `k in 0..=5`), falling back to `MODE_SOLID` / `MODE_PALETTE` / `XOR` / `RAW` when estimated
/// LZ4-compressed fallback size is smaller (eliminating DCT-ringing residual bloat on flat UI).
#[allow(clippy::too_many_arguments)]
fn write_lossless_refinement_tile(
    ref_bgra: &mut [u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    row_cache: &mut RowColorCache,
    samples: &mut Vec<u8>,
    out: &mut Vec<u8>,
) {
    let stride = fb_w as usize * 4;
    let has_alpha = !tile_is_opaque(cur_bgra, fb_w, x0, y0, tw, th);
    let channels = if has_alpha { 4usize } else { 3usize };
    let tw_u = tw as usize;
    let th_u = th as usize;
    let num_pixels = tw_u * th_u;
    let raw_bytes = num_pixels * 4;

    // 1. Estimate LZ4-compressed fallback cost (`MODE_SOLID`, `MODE_PALETTE`, or `RAW/XOR + LZ4`)
    //    in one quick scan over `cur_bgra` so DCT ringing on flat UI never emits 1-4 KB Rice blocks.
    let mut uniq_colors = [0u32; 16];
    let mut n_uniq = 0usize;
    let mut overflow_palette = false;
    let mut horiz_transitions = 0usize;
    for py in 0..th_u {
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let mut prev_c = 0u32;
        for px in 0..tw_u {
            let p = row_off + px * 4;
            let c = u32::from_le_bytes([
                cur_bgra[p],
                cur_bgra[p + 1],
                cur_bgra[p + 2],
                if has_alpha { cur_bgra[p + 3] } else { 255 },
            ]);
            if px > 0 && c != prev_c {
                horiz_transitions += 1;
            }
            prev_c = c;
            if !overflow_palette {
                let mut found = false;
                for &uc in &uniq_colors[..n_uniq] {
                    if uc == c {
                        found = true;
                        break;
                    }
                }
                if !found {
                    if n_uniq < 16 {
                        uniq_colors[n_uniq] = c;
                        n_uniq += 1;
                    } else {
                        overflow_palette = true;
                    }
                }
            }
        }
    }

    let est_fallback_bytes = if !overflow_palette && n_uniq <= 1 {
        5usize
    } else if !overflow_palette {
        let bits = if n_uniq <= 2 {
            1usize
        } else if n_uniq <= 4 {
            2
        } else {
            4
        };
        let raw_pal = 2 + n_uniq * channels + th_u * (tw_u * bits).div_ceil(8);
        let lz4_pal = 20 + n_uniq * channels + (horiz_transitions * bits).div_ceil(4);
        lz4_pal.min(raw_pal)
    } else {
        (horiz_transitions * 4 + 48).min((raw_bytes * 7) / 8)
    };

    // 1b. Decide whether JPEG XL / WebP Subtract-Green `(B-G, G, R-G)` lowers residual L1 energy.
    let mut raw_sad = 0u32;
    let mut sg_sad = 0u32;
    for py in 0..th_u {
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..tw_u {
            let p = row_off + px * 4;
            let db = cur_bgra[p].wrapping_sub(ref_bgra[p]) as i8;
            let dg = cur_bgra[p + 1].wrapping_sub(ref_bgra[p + 1]) as i8;
            let dr = cur_bgra[p + 2].wrapping_sub(ref_bgra[p + 2]) as i8;
            raw_sad +=
                db.unsigned_abs() as u32 + dg.unsigned_abs() as u32 + dr.unsigned_abs() as u32;
            let db_sg = (db as u8).wrapping_sub(dg as u8) as i8;
            let dr_sg = (dr as u8).wrapping_sub(dg as u8) as i8;
            sg_sad += db_sg.unsigned_abs() as u32
                + dg.unsigned_abs() as u32
                + dr_sg.unsigned_abs() as u32;
        }
    }
    let use_subtract_green = sg_sad < raw_sad;

    // 2. Partition into up to 16 `16x16` sub-blocks, skipping exact-zero sub-blocks via `nonzero_mask`
    //    and selecting the optimal Rice parameter `k in 0..=5` independently per sub-block.
    let sb_cols = tw_u.div_ceil(16);
    let sb_rows = th_u.div_ceil(16);
    let num_sbs = sb_cols * sb_rows;

    samples.clear();
    let mut sb_offsets = [(0usize, 0usize); 16];
    let mut sb_best_k = [0u8; 16];
    let mut nonzero_mask = 0u16;
    let mut total_bits = 0usize;

    for sby in 0..sb_rows {
        let py0 = sby * 16;
        let py1 = (py0 + 16).min(th_u);
        for sbx in 0..sb_cols {
            let sb_idx = sby * sb_cols + sbx;
            let px0 = sbx * 16;
            let px1 = (px0 + 16).min(tw_u);
            let start = samples.len();
            let mut costs = [0usize; 6];
            let mut any_nz = false;

            for py in py0..py1 {
                let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
                for px in px0..px1 {
                    let p = row_off + px * 4;
                    let mut deltas = [0i8; 4];
                    let db = cur_bgra[p].wrapping_sub(ref_bgra[p]);
                    let dg = cur_bgra[p + 1].wrapping_sub(ref_bgra[p + 1]);
                    let dr = cur_bgra[p + 2].wrapping_sub(ref_bgra[p + 2]);
                    if use_subtract_green {
                        deltas[0] = db.wrapping_sub(dg) as i8;
                        deltas[1] = dg as i8;
                        deltas[2] = dr.wrapping_sub(dg) as i8;
                    } else {
                        deltas[0] = db as i8;
                        deltas[1] = dg as i8;
                        deltas[2] = dr as i8;
                    }
                    if has_alpha {
                        deltas[3] = cur_bgra[p + 3].wrapping_sub(ref_bgra[p + 3]) as i8;
                    }
                    for &d in &deltas[..channels] {
                        if d != 0 {
                            any_nz = true;
                        }
                        let u = zigzag_i8(d);
                        samples.push(u);
                        for k in 0..6u8 {
                            let q = (u >> k) as u32;
                            costs[k as usize] += if q < RICE_MAX_UNARY {
                                (q + 1 + k as u32) as usize
                            } else {
                                (RICE_MAX_UNARY + 1 + 8) as usize
                            };
                        }
                    }
                }
            }
            let end = samples.len();
            sb_offsets[sb_idx] = (start, end);
            if any_nz {
                nonzero_mask |= 1u16 << sb_idx;
                let bk = (0..6u8).min_by_key(|&k| costs[k as usize]).unwrap();
                sb_best_k[sb_idx] = bk;
                total_bits += 3 + costs[bk as usize];
            } else {
                samples.truncate(start);
                sb_offsets[sb_idx] = (start, start);
            }
        }
    }

    let encoded_bytes = total_bits.div_ceil(8);

    if encoded_bytes + 5 < est_fallback_bytes && encoded_bytes <= u16::MAX as usize {
        let alpha_flag = if has_alpha { MODE_FLAG_ALPHA } else { 0 };
        let sg_flag = if use_subtract_green {
            MODE_FLAG_SUBTRACT_GREEN
        } else {
            0
        };
        out.push(MODE_LOSSLESS_RESIDUAL | alpha_flag | sg_flag);
        out.extend_from_slice(&nonzero_mask.to_le_bytes());
        out.extend_from_slice(&(encoded_bytes as u16).to_le_bytes());

        if encoded_bytes > 0 {
            let start_len = out.len();
            out.reserve(encoded_bytes);
            let mut bw = RiceBitWriter::new(out);
            for sb_idx in 0..num_sbs {
                if (nonzero_mask & (1u16 << sb_idx)) != 0 {
                    let bk = sb_best_k[sb_idx];
                    bw.write_bits(bk as u32, 3);
                    let (s, e) = sb_offsets[sb_idx];
                    for &u in &samples[s..e] {
                        bw.write_rice(u, bk);
                    }
                }
            }
            bw.finish();
            debug_assert_eq!(out.len() - start_len, encoded_bytes);
        }

        let row_bytes = tw_u * 4;
        for py in 0..th_u {
            let off = (y0 as usize + py) * stride + (x0 as usize) * 4;
            ref_bgra[off..off + row_bytes].copy_from_slice(&cur_bgra[off..off + row_bytes]);
        }
    } else {
        let _ = write_scc_or_lossless_tile(
            ref_bgra, cur_bgra, fb_w, x0, y0, tw, th, !has_alpha, false, false, false, row_cache,
            None, out,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_solid_tile(
    raw: &[u8],
    pos: &mut usize,
    has_alpha: bool,
    row_cache: &mut RowColorCache,
    bgra_mut: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> Result<()> {
    let need = if has_alpha { 4 } else { 3 };
    if *pos + need > raw.len() {
        bail!("unexpected EOF reading MODE_SOLID tile");
    }
    let b = raw[*pos];
    let g = raw[*pos + 1];
    let r = raw[*pos + 2];
    let a = if has_alpha { raw[*pos + 3] } else { 255 };
    *pos += need;
    let color = u32::from_le_bytes([b, g, r, a]);
    fill_bgra_tile_u32(bgra_mut, fb_w, x0, y0, tw, th, color);
    row_cache.insert(color);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_palette_tile(
    raw: &[u8],
    pos: &mut usize,
    has_alpha: bool,
    row_cache: &mut RowColorCache,
    bgra_mut: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> Result<()> {
    if *pos >= raw.len() {
        bail!("unexpected EOF reading MODE_PALETTE header");
    }
    let hdr0 = raw[*pos];
    *pos += 1;
    if (hdr0 & 0x10) != 0 {
        bail!("reserved bit set in MODE_PALETTE hdr0: {hdr0:#x}");
    }
    let idx_bits_code = hdr0 >> 6;
    let has_cache_mask = (hdr0 & 0x20) != 0;
    let pal_len = ((hdr0 & 0x0F) as usize) + 1;
    if pal_len < 2 {
        bail!("invalid MODE_PALETTE length {pal_len} (< 2)");
    }
    let bits_per_idx = match idx_bits_code {
        0 if pal_len <= 2 => 1usize,
        1 if (3..=4).contains(&pal_len) => 2usize,
        2 if (5..=16).contains(&pal_len) => 4usize,
        _ => bail!("invalid MODE_PALETTE idx_bits_code={idx_bits_code} for pal_len={pal_len}"),
    };

    let mut palette = [0u32; 16];
    let mut filled = 0usize;
    if has_cache_mask {
        if *pos + 2 > raw.len() {
            bail!("unexpected EOF reading MODE_PALETTE cache_mask");
        }
        let mask = u16::from_le_bytes([raw[*pos], raw[*pos + 1]]);
        *pos += 2;
        if mask == 0 {
            bail!("empty cache_mask with has_cache_mask flag set in MODE_PALETTE");
        }
        let valid_mask = if row_cache.len >= 16 {
            u16::MAX
        } else {
            (1u16 << row_cache.len) - 1
        };
        if (mask & !valid_mask) != 0 {
            bail!(
                "MODE_PALETTE cache_mask {mask:#x} exceeds row_cache len {}",
                row_cache.len
            );
        }
        let num_cached = mask.count_ones() as usize;
        if num_cached > pal_len {
            bail!("MODE_PALETTE cache_mask count {num_cached} exceeds pal_len {pal_len}");
        }
        for (ci, &c) in row_cache.colors.iter().enumerate() {
            if (mask & (1u16 << ci)) != 0 {
                if !has_alpha && (c >> 24) != 0xFF {
                    bail!("opaque MODE_PALETTE referenced translucent cached color");
                }
                palette[filled] = c;
                filled += 1;
            }
        }
    }

    let lit_count = pal_len - filled;
    let color_bytes = if has_alpha { 4usize } else { 3usize };
    if *pos + lit_count * color_bytes > raw.len() {
        bail!("unexpected EOF reading MODE_PALETTE colors");
    }
    for _ in 0..lit_count {
        let b = raw[*pos];
        let g = raw[*pos + 1];
        let r = raw[*pos + 2];
        let a = if has_alpha { raw[*pos + 3] } else { 255 };
        *pos += color_bytes;
        palette[filled] = u32::from_le_bytes([b, g, r, a]);
        filled += 1;
    }

    let row_packed_bytes = (tw as usize * bits_per_idx).div_ceil(8);
    let plane_bytes = (th as usize) * row_packed_bytes;
    if *pos + plane_bytes > raw.len() {
        bail!("unexpected EOF reading MODE_PALETTE index plane");
    }

    let stride = fb_w as usize * 4;
    let idx_mask = ((1u32 << bits_per_idx) - 1) as u8;
    let mut cur_packed = [0u8; 32];
    for py in 0..(th as usize) {
        for b_idx in 0..row_packed_bytes {
            cur_packed[b_idx] ^= raw[*pos + b_idx];
        }
        *pos += row_packed_bytes;
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..(tw as usize) {
            let bit_pos = px * bits_per_idx;
            let idx = ((cur_packed[bit_pos >> 3] >> (bit_pos & 7)) & idx_mask) as usize;
            if idx >= pal_len {
                bail!("MODE_PALETTE pixel index {idx} out of range {pal_len}");
            }
            let p = row_off + px * 4;
            bgra_mut[p..p + 4].copy_from_slice(&palette[idx].to_le_bytes());
        }
    }

    for &c in palette[..pal_len].iter().rev() {
        row_cache.insert(c);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_text_ramp_tile(
    raw: &[u8],
    pos: &mut usize,
    row_cache: &mut RowColorCache,
    bgra_mut: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> Result<()> {
    if *pos >= raw.len() {
        bail!("unexpected EOF reading MODE_TEXT_RAMP header");
    }
    let hdr = raw[*pos];
    *pos += 1;
    if (hdr & !0x03) != 0 {
        bail!("invalid MODE_TEXT_RAMP endpoint_hdr: {hdr:#x}");
    }
    let read_ep = |pos: &mut usize, cached: bool| -> Result<u32> {
        if cached {
            if *pos >= raw.len() {
                bail!("unexpected EOF reading MODE_TEXT_RAMP cache index");
            }
            let ci = raw[*pos];
            *pos += 1;
            if ci >= row_cache.len {
                bail!(
                    "MODE_TEXT_RAMP cache index {ci} exceeds row_cache len {}",
                    row_cache.len
                );
            }
            let c = row_cache.colors[ci as usize];
            if (c >> 24) != 0xFF {
                bail!("MODE_TEXT_RAMP referenced translucent cached color");
            }
            Ok(c)
        } else {
            if *pos + 3 > raw.len() {
                bail!("unexpected EOF reading MODE_TEXT_RAMP endpoint RGB");
            }
            let c = u32::from_le_bytes([raw[*pos], raw[*pos + 1], raw[*pos + 2], 255]);
            *pos += 3;
            Ok(c)
        }
    };
    let c_bg = read_ep(pos, (hdr & 0x01) != 0)?;
    let c_fg = read_ep(pos, (hdr & 0x02) != 0)?;
    if c_bg == c_fg {
        bail!("invalid MODE_TEXT_RAMP with identical endpoints");
    }

    let row_packed_bytes = (tw as usize).div_ceil(2);
    let plane_bytes = (th as usize) * row_packed_bytes;
    if *pos + plane_bytes > raw.len() {
        bail!("unexpected EOF reading MODE_TEXT_RAMP plane");
    }

    let lut = eval_text_ramp_lut(c_bg, c_fg);
    let stride = fb_w as usize * 4;
    let mut cur_packed = [0u8; 32];
    for py in 0..(th as usize) {
        for b_idx in 0..row_packed_bytes {
            cur_packed[b_idx] ^= raw[*pos + b_idx];
        }
        *pos += row_packed_bytes;
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..(tw as usize) {
            let t = ((cur_packed[px >> 1] >> ((px & 1) * 4)) & 0x0F) as usize;
            let p = row_off + px * 4;
            bgra_mut[p..p + 4].copy_from_slice(&lut[t].to_le_bytes());
        }
    }

    row_cache.insert(c_fg);
    row_cache.insert(c_bg);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_intrabc_ext_tiles(
    sx: u32,
    sy: u32,
    bw: u32,
    bh: u32,
    decoded_tile_mask: &[bool],
    cols: usize,
) -> Result<()> {
    if decoded_tile_mask.is_empty() || bw == 0 || bh == 0 {
        return Ok(());
    }
    let stx0 = (sx / TILE_SIZE) as usize;
    let stx1 = ((sx + bw - 1) / TILE_SIZE) as usize;
    let sty0 = (sy / TILE_SIZE) as usize;
    let sty1 = ((sy + bh - 1) / TILE_SIZE) as usize;
    for sty in sty0..=sty1 {
        for stx in stx0..=stx1 {
            if !decoded_tile_mask[sty * cols + stx] {
                bail!("MODE_INTRABC referenced un-decoded keyframe tile ({stx}, {sty})");
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_intrabc_tile(
    raw: &[u8],
    pos: &mut usize,
    has_alpha: bool,
    decoded_tile_mask: &[bool],
    cols: usize,
    bgra_mut: &mut [u8],
    fb_w: u32,
    fb_h: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> Result<()> {
    if *pos >= raw.len() {
        bail!("unexpected EOF reading MODE_INTRABC sub_hdr");
    }
    let sub_hdr = raw[*pos];
    *pos += 1;
    let stride = fb_w as usize * 4;

    match sub_hdr {
        0 => {
            if *pos + 4 > raw.len() {
                bail!("unexpected EOF reading MODE_INTRABC whole-tile coords");
            }
            let sx = u16::from_le_bytes([raw[*pos], raw[*pos + 1]]) as u32;
            let sy = u16::from_le_bytes([raw[*pos + 2], raw[*pos + 3]]) as u32;
            *pos += 4;
            if sx + tw > fb_w || sy + th > fb_h {
                bail!("MODE_INTRABC whole-tile source ({sx}, {sy}) out of bounds");
            }
            let disjoint = sx + tw <= x0 || x0 + tw <= sx || sy + th <= y0 || y0 + th <= sy;
            if !disjoint {
                bail!(
                    "MODE_INTRABC whole-tile source ({sx}, {sy}) overlaps destination ({x0}, {y0})"
                );
            }
            validate_intrabc_ext_tiles(sx, sy, tw, th, decoded_tile_mask, cols)?;
            let copy_bytes = tw as usize * 4;
            for py in 0..(th as usize) {
                let s_off = (sy as usize + py) * stride + (sx as usize) * 4;
                let d_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
                bgra_mut.copy_within(s_off..s_off + copy_bytes, d_off);
                if !has_alpha {
                    for px in 0..(tw as usize) {
                        bgra_mut[d_off + px * 4 + 3] = 255;
                    }
                }
            }
            Ok(())
        }
        1 => {
            if *pos + 8 > raw.len() {
                bail!("unexpected EOF reading MODE_INTRABC bg_mask");
            }
            let bg_mask = u64::from_le_bytes([
                raw[*pos],
                raw[*pos + 1],
                raw[*pos + 2],
                raw[*pos + 3],
                raw[*pos + 4],
                raw[*pos + 5],
                raw[*pos + 6],
                raw[*pos + 7],
            ]);
            *pos += 8;
            let ch_bytes = if has_alpha { 4usize } else { 3usize };
            let mut bg_px = [0u8, 0, 0, 255];
            if bg_mask != 0 {
                if *pos + ch_bytes > raw.len() {
                    bail!("unexpected EOF reading MODE_INTRABC bg_color");
                }
                bg_px[0] = raw[*pos];
                bg_px[1] = raw[*pos + 1];
                bg_px[2] = raw[*pos + 2];
                if has_alpha {
                    bg_px[3] = raw[*pos + 3];
                }
                *pos += ch_bytes;
            }
            if *pos + 8 > raw.len() {
                bail!("unexpected EOF reading MODE_INTRABC copy_mask");
            }
            let copy_mask = u64::from_le_bytes([
                raw[*pos],
                raw[*pos + 1],
                raw[*pos + 2],
                raw[*pos + 3],
                raw[*pos + 4],
                raw[*pos + 5],
                raw[*pos + 6],
                raw[*pos + 7],
            ]);
            *pos += 8;
            let sub_cols = (tw as usize).div_ceil(8);
            let sub_rows = (th as usize).div_ceil(8);
            let num_subs = sub_cols * sub_rows;
            if (bg_mask | copy_mask) == 0 {
                bail!("invalid zero bg_mask|copy_mask in MODE_INTRABC");
            }
            if (bg_mask & copy_mask) != 0 {
                bail!("overlapping bg_mask and copy_mask in MODE_INTRABC");
            }
            if num_subs < 64 && ((bg_mask | copy_mask) >> num_subs) != 0 {
                bail!("MODE_INTRABC mask sets bits beyond {num_subs} sub-blocks");
            }

            let num_copied = copy_mask.count_ones() as usize;
            let mut coord_pos = *pos;
            let mut lit_pos = coord_pos
                .checked_add(num_copied * 4)
                .context("MODE_INTRABC coord stream overflow")?;
            if lit_pos > raw.len() {
                bail!("unexpected EOF reading MODE_INTRABC coords");
            }

            for by in 0..sub_rows {
                let dst_y = y0 + (by as u32) * 8;
                let bh = (y0 + th - dst_y).min(8);
                for bx in 0..sub_cols {
                    let sidx = by * sub_cols + bx;
                    let dst_x = x0 + (bx as u32) * 8;
                    let bw = (x0 + tw - dst_x).min(8);
                    let bit = 1u64 << sidx;
                    if (bg_mask & bit) != 0 {
                        for py in 0..(bh as usize) {
                            let d_off = (dst_y as usize + py) * stride + (dst_x as usize) * 4;
                            for px in 0..(bw as usize) {
                                let p = d_off + px * 4;
                                bgra_mut[p..p + 4].copy_from_slice(&bg_px);
                            }
                        }
                    } else if (copy_mask & bit) != 0 {
                        let sx = u16::from_le_bytes([raw[coord_pos], raw[coord_pos + 1]]) as u32;
                        let sy =
                            u16::from_le_bytes([raw[coord_pos + 2], raw[coord_pos + 3]]) as u32;
                        coord_pos += 4;
                        if sx + bw > fb_w || sy + bh > fb_h {
                            bail!("MODE_INTRABC sub-block source ({sx}, {sy}) out of bounds");
                        }
                        let disjoint_tile =
                            sx + bw <= x0 || x0 + tw <= sx || sy + bh <= y0 || y0 + th <= sy;
                        if disjoint_tile {
                            validate_intrabc_ext_tiles(sx, sy, bw, bh, decoded_tile_mask, cols)?;
                        } else {
                            let valid_intra = sx >= x0
                                && sx + bw <= x0 + tw
                                && sy >= y0
                                && sy + bh <= y0 + th
                                && (sy + bh <= dst_y
                                    || (sy + bh <= dst_y + bh && sx + bw <= dst_x));
                            if !valid_intra {
                                bail!(
                                    "non-causal intra-tile MODE_INTRABC source ({sx}, {sy}) for dst ({dst_x}, {dst_y})"
                                );
                            }
                        }
                        let copy_bytes = bw as usize * 4;
                        for py in 0..(bh as usize) {
                            let s_off = (sy as usize + py) * stride + (sx as usize) * 4;
                            let d_off = (dst_y as usize + py) * stride + (dst_x as usize) * 4;
                            bgra_mut.copy_within(s_off..s_off + copy_bytes, d_off);
                            if !has_alpha {
                                for px in 0..(bw as usize) {
                                    bgra_mut[d_off + px * 4 + 3] = 255;
                                }
                            }
                        }
                    } else {
                        let need = (bw as usize) * (bh as usize) * ch_bytes;
                        if lit_pos + need > raw.len() {
                            bail!("unexpected EOF reading MODE_INTRABC literals");
                        }
                        for py in 0..(bh as usize) {
                            let d_off = (dst_y as usize + py) * stride + (dst_x as usize) * 4;
                            if has_alpha {
                                let row_len = bw as usize * 4;
                                bgra_mut[d_off..d_off + row_len]
                                    .copy_from_slice(&raw[lit_pos..lit_pos + row_len]);
                                lit_pos += row_len;
                            } else {
                                for px in 0..(bw as usize) {
                                    let p = d_off + px * 4;
                                    bgra_mut[p] = raw[lit_pos];
                                    bgra_mut[p + 1] = raw[lit_pos + 1];
                                    bgra_mut[p + 2] = raw[lit_pos + 2];
                                    bgra_mut[p + 3] = 255;
                                    lit_pos += 3;
                                }
                            }
                        }
                    }
                }
            }
            *pos = lit_pos;
            Ok(())
        }
        _ => bail!("invalid MODE_INTRABC sub_hdr: {sub_hdr}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_lossless_residual_tile(
    raw: &[u8],
    pos: &mut usize,
    has_alpha: bool,
    use_subtract_green: bool,
    bgra_mut: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> Result<()> {
    if *pos + 4 > raw.len() {
        bail!("unexpected EOF reading lossless residual header");
    }
    let nonzero_mask = u16::from_le_bytes([raw[*pos], raw[*pos + 1]]);
    let bitstream_len = u16::from_le_bytes([raw[*pos + 2], raw[*pos + 3]]) as usize;
    *pos += 4;

    let tw_u = tw as usize;
    let th_u = th as usize;
    let sb_cols = tw_u.div_ceil(16);
    let sb_rows = th_u.div_ceil(16);
    let num_sbs = sb_cols * sb_rows;
    if num_sbs < 16 && (nonzero_mask >> num_sbs) != 0 {
        bail!("lossless residual nonzero_mask sets bits beyond {num_sbs} sub-blocks");
    }
    if nonzero_mask == 0 && bitstream_len != 0 {
        bail!("non-empty bitstream with zero nonzero_mask in lossless residual");
    }
    if *pos + bitstream_len > raw.len() {
        bail!("unexpected EOF reading lossless residual payload");
    }
    let bitstream = &raw[*pos..*pos + bitstream_len];
    *pos += bitstream_len;

    let stride = fb_w as usize * 4;
    let channels = if has_alpha { 4usize } else { 3usize };
    let mut br = RiceBitReader::new(bitstream);

    for sby in 0..sb_rows {
        let py0 = sby * 16;
        let py1 = (py0 + 16).min(th_u);
        for sbx in 0..sb_cols {
            let sb_idx = sby * sb_cols + sbx;
            let px0 = sbx * 16;
            let px1 = (px0 + 16).min(tw_u);
            if (nonzero_mask & (1u16 << sb_idx)) == 0 {
                if !has_alpha {
                    for py in py0..py1 {
                        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
                        for px in px0..px1 {
                            bgra_mut[row_off + px * 4 + 3] = 255;
                        }
                    }
                }
            } else {
                let k = br.read_bits(3)? as u8;
                if k > 5 {
                    bail!("invalid sub-block Rice parameter k={k} in lossless residual");
                }
                for py in py0..py1 {
                    let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
                    for px in px0..px1 {
                        let p = row_off + px * 4;
                        if use_subtract_green {
                            let d0 = unzigzag_u8(br.read_rice(k)?) as u8;
                            let d1 = unzigzag_u8(br.read_rice(k)?) as u8;
                            let d2 = unzigzag_u8(br.read_rice(k)?) as u8;
                            bgra_mut[p] = bgra_mut[p].wrapping_add(d0.wrapping_add(d1));
                            bgra_mut[p + 1] = bgra_mut[p + 1].wrapping_add(d1);
                            bgra_mut[p + 2] = bgra_mut[p + 2].wrapping_add(d2.wrapping_add(d1));
                            if has_alpha {
                                let d3 = unzigzag_u8(br.read_rice(k)?) as u8;
                                bgra_mut[p + 3] = bgra_mut[p + 3].wrapping_add(d3);
                            } else {
                                bgra_mut[p + 3] = 255;
                            }
                        } else {
                            for c in 0..channels {
                                let u = br.read_rice(k)?;
                                let d = unzigzag_u8(u) as u8;
                                bgra_mut[p + c] = bgra_mut[p + c].wrapping_add(d);
                            }
                            if !has_alpha {
                                bgra_mut[p + 3] = 255;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// SmartTileDecoder
// ---------------------------------------------------------------------------

struct DctDecodeScratch {
    ref_y: [i32; 64 * 64],
    ref_cb: [i32; 32 * 32],
    ref_cr: [i32; 32 * 32],
    ref_a: [i32; 64 * 64],
    recon_y: [i32; 64 * 64],
    recon_cb: [i32; 32 * 32],
    recon_cr: [i32; 32 * 32],
    recon_a: [i32; 64 * 64],
    ref_hy: [i32; 32 * 32],
    ref_hcb: [i32; 16 * 16],
    ref_hcr: [i32; 16 * 16],
    ref_ha: [i32; 32 * 32],
    recon_hy: [i32; 32 * 32],
    recon_hcb: [i32; 16 * 16],
    recon_hcr: [i32; 16 * 16],
    recon_ha: [i32; 32 * 32],
    ref_qy: [i32; 16 * 16],
    ref_qcb: [i32; 8 * 8],
    ref_qcr: [i32; 8 * 8],
    ref_qa: [i32; 16 * 16],
    recon_qy: [i32; 16 * 16],
    recon_qcb: [i32; 8 * 8],
    recon_qcr: [i32; 8 * 8],
    recon_qa: [i32; 16 * 16],
    ref_cb444: [i32; 64 * 64],
    ref_cr444: [i32; 64 * 64],
    recon_cb444: [i32; 64 * 64],
    recon_cr444: [i32; 64 * 64],
}

impl Default for DctDecodeScratch {
    fn default() -> Self {
        Self {
            ref_y: [0; 64 * 64],
            ref_cb: [0; 32 * 32],
            ref_cr: [0; 32 * 32],
            ref_a: [0; 64 * 64],
            recon_y: [0; 64 * 64],
            recon_cb: [0; 32 * 32],
            recon_cr: [0; 32 * 32],
            recon_a: [0; 64 * 64],
            ref_hy: [0; 32 * 32],
            ref_hcb: [0; 16 * 16],
            ref_hcr: [0; 16 * 16],
            ref_ha: [0; 32 * 32],
            recon_hy: [0; 32 * 32],
            recon_hcb: [0; 16 * 16],
            recon_hcr: [0; 16 * 16],
            recon_ha: [0; 32 * 32],
            ref_qy: [0; 16 * 16],
            ref_qcb: [0; 8 * 8],
            ref_qcr: [0; 8 * 8],
            ref_qa: [0; 16 * 16],
            recon_qy: [0; 16 * 16],
            recon_qcb: [0; 8 * 8],
            recon_qcr: [0; 8 * 8],
            recon_qa: [0; 16 * 16],
            ref_cb444: [0; 64 * 64],
            ref_cr444: [0; 64 * 64],
            recon_cb444: [0; 64 * 64],
            recon_cr444: [0; 64 * 64],
        }
    }
}

/// Cached Pass-1 quantized spectral base coefficients (`zi = 0..SPECTRAL_SPLIT`) for an Intra
/// tile awaiting Spectral Pass 2 (`MODE_FLAG_SPECTRAL_HF`).
struct DecoderSpectralTile {
    quality: u8,
    is_scc: bool,
    alpha_cb: i8,
    alpha_cr: i8,
    /// Quantized Pass-1 coefficients (`(num_luma + 2 * num_chroma) * SPECTRAL_SPLIT` `i16`s).
    q_base: Vec<i16>,
}

/// Per-window `SmartTile` decoder.
#[derive(Default)]
pub struct SmartTileDecoder {
    width: u32,
    height: u32,
    bgra: Arc<Vec<u8>>,
    /// Display-only post-filtered framebuffer ring (3 slots so the decoder can reuse a buffer
    /// while the UI thread holds the previous frame instead of allocating/freeing 8+ MB per frame;
    /// `bgra` itself remains 100% bit-exact for temporal Inter/residual decode).
    display_bgra_ring: [Arc<Vec<u8>>; 3],
    display_ring_idx: usize,
    /// Per-tile non-SCC video lossy scale (`0` = lossless/SCC/TextRamp, `1` = Full-Res DCT,
    /// `2` = Half-Res DCT, `4` = Quarter-Res DCT) used to gate cross-tile `64x64` deblocking.
    tile_video_scale: Vec<u8>,
    /// Quality level of the most recent non-SCC video DCT tile, preserved across lossless refresh
    /// packets so cross-tile deblocking strength does not abruptly pop during refinement.
    last_video_quality: u8,
    /// Reusable snapshot of `bgra` before the current frame, populated when `FLAG_FRAME_MV | FLAG_PREV_REF` is set.
    prev_bgra: Vec<u8>,
    /// Lazily allocated DCT plane scratch buffers so lossless frames avoid zeroing ~104 KiB on the stack.
    dct_scratch: Option<Box<DctDecodeScratch>>,
    /// Reusable per-worker DCT scratch pool for parallel row-band decode of `CHUNKED_MAGIC_BIT` packets.
    parallel_dct_scratch: Vec<Box<DctDecodeScratch>>,
    /// Sparse cache of Pass-1 spectral base coefficients for tiles awaiting Pass-2 HF refinement.
    spectral_cache: HashMap<usize, DecoderSpectralTile>,
    /// Deterministic 512-slot Persistent Tile Cache kept in lockstep with `SmartTileEncoder`.
    tile_cache: Box<TileRingCache>,
}

impl SmartTileDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Decode a `SmartTile` packet into the persistent reference BGRA framebuffer and return a clone.
    pub fn decode(&mut self, width: u32, height: u32, payload: &[u8]) -> Result<Vec<u8>> {
        let _ = self.decode_with_damage(width, height, payload)?;
        Ok((*self.bgra).clone())
    }

    /// Decode a `SmartTile` packet into the persistent BGRA framebuffer, returning a shared
    /// `Arc<Vec<u8>>` (zero-copy when the UI thread has finished presenting the previous frame)
    /// and the list of damaged physical pixel rectangles `(x, y, w, h)` for partial compositor damage.
    pub fn decode_with_damage(
        &mut self,
        width: u32,
        height: u32,
        payload: &[u8],
    ) -> Result<(Arc<Vec<u8>>, Vec<(i32, i32, i32, i32)>)> {
        let expected_len = validate_frame_dims(width, height)?;
        let cols = width.div_ceil(TILE_SIZE) as usize;
        let rows = height.div_ceil(TILE_SIZE) as usize;
        let max_tiles = cols * rows;
        let max_uncompressed = expected_len
            .saturating_add(max_tiles.saturating_mul(32))
            .saturating_add(4096)
            .min(MAX_DECODED_FRAME_BYTES + 2 * 1024 * 1024);

        let is_chunked_payload = payload.len() >= 4
            && (u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]])
                & rans::CHUNKED_MAGIC_BIT)
                != 0;
        let (chunk_total_raw, chunk_spans, chunk0_raw, fallback_raw) = if is_chunked_payload {
            let (total_raw, spans) = rans::parse_chunked_spans(payload, max_uncompressed)
                .context("failed to parse chunked SmartTile header")?;
            let raw0 = decompress_single_lz4_or_rans(spans[0].comp, spans[0].orig_len)
                .context("failed to decompress chunked SmartTile chunk 0")?;
            if raw0.len() != spans[0].orig_len {
                bail!(
                    "chunk 0 decoded to {} bytes, expected {}",
                    raw0.len(),
                    spans[0].orig_len
                );
            }
            (total_raw, Some(spans), Some(raw0), None)
        } else {
            let buf = decompress_lz4_bounded(payload, max_uncompressed)
                .context("failed to decompress SmartTile packet")?;
            (buf.len(), None, None, Some(buf))
        };
        let header_buf: &[u8] = chunk0_raw
            .as_deref()
            .or(fallback_raw.as_deref())
            .expect("either chunk0 or full raw buffer is present");
        if header_buf.len() < 8 {
            bail!("SmartTile packet too short: {} bytes", header_buf.len());
        }
        let version = header_buf[0];
        if version != PACKET_VERSION {
            bail!("unsupported SmartTile packet version: {version}");
        }
        let flags = header_buf[1];
        if (flags & !0x3F) != 0 {
            bail!("reserved SmartTile header flag bits set: {flags:#x}");
        }
        if (flags & FLAG_TILE_AQ) != 0 && (flags & FLAG_CHROMA_444) != 0 {
            bail!("invalid mutually exclusive SmartTile flags FLAG_TILE_AQ | FLAG_CHROMA_444");
        }
        let quality = header_buf[2];
        let num_copy_rects = header_buf[3] as usize;
        if num_copy_rects > 16 {
            bail!("SmartTile copy_rect count {num_copy_rects} exceeds limit 16");
        }
        let mut pos = 4usize;

        // If this is a chunked packet that cannot take the fused parallel path (e.g. CopyRect or 4:4:4),
        // assemble the full contiguous `raw` buffer using the persistent pool and decode serially.
        let header_min_len =
            4 + num_copy_rects * 12 + if (flags & FLAG_FRAME_MV) != 0 { 4 } else { 0 } + 4;
        let can_fast_chunked = chunk_spans.as_ref().is_some_and(|spans| {
            num_copy_rects == 0
                && (flags & FLAG_CHROMA_444) == 0
                && header_buf.len() >= header_min_len
                && spans.len() >= 2
                && spans.len() <= 8
        });
        let raw_holder: Vec<u8>;
        let raw: &[u8] = if let Some(ref buf) = fallback_raw {
            buf.as_slice()
        } else if can_fast_chunked {
            chunk0_raw.as_deref().unwrap()
        } else {
            let spans = chunk_spans.as_ref().unwrap();
            let raw0 = chunk0_raw.as_deref().unwrap();
            let mut full = vec![0u8; chunk_total_raw];
            full[..raw0.len()].copy_from_slice(raw0);
            let mut rem = &mut full[raw0.len()..];
            let mut dst_slices = Vec::with_capacity(spans.len() - 1);
            for s in &spans[1..] {
                let (head, tail) = rem.split_at_mut(s.orig_len);
                dst_slices.push(head);
                rem = tail;
            }
            let res_slots: Vec<std::sync::Mutex<Option<Result<()>>>> = (1..spans.len())
                .map(|_| std::sync::Mutex::new(None))
                .collect();
            let jobs: Vec<_> = spans[1..]
                .iter()
                .zip(dst_slices)
                .zip(res_slots.iter())
                .map(|((span, dst), slot)| {
                    move || {
                        let r = (|| {
                            let dec = decompress_single_lz4_or_rans(span.comp, span.orig_len)?;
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
                        *slot.lock().unwrap() = Some(r);
                    }
                })
                .collect();
            rans::par_run_scoped(jobs);
            for slot in res_slots {
                slot.into_inner().unwrap().unwrap()?;
            }
            raw_holder = full;
            raw_holder.as_slice()
        };

        let bgra_mut = Arc::make_mut(&mut self.bgra);
        let full_damage = (flags & FLAG_KEYFRAME) != 0
            || width != self.width
            || height != self.height
            || bgra_mut.len() != expected_len;
        let mut decoded_tile_mask = Vec::new();
        if full_damage {
            let old_w = self.width;
            let old_h = self.height;
            let preserve_overlap = (flags & FLAG_KEYFRAME) != 0
                && (flags & FLAG_RESIZE_OVERLAP) != 0
                && (width != old_w || height != old_h)
                && old_w > 0
                && old_h > 0
                && bgra_mut.len() == (old_w as usize) * (old_h as usize) * 4;
            decoded_tile_mask.resize(max_tiles, false);
            if preserve_overlap {
                let old_cols = old_w.div_ceil(TILE_SIZE) as usize;
                let old_rows = old_h.div_ceil(TILE_SIZE) as usize;
                let mut new_scales = vec![0u8; max_tiles];
                *bgra_mut = resize_bgra_preserve_overlap(bgra_mut, old_w, old_h, width, height);
                for ty in 0..rows {
                    let y0 = (ty as u32) * TILE_SIZE;
                    let th = (height - y0).min(TILE_SIZE);
                    if y0 + th > old_h {
                        continue;
                    }
                    for tx in 0..cols {
                        let x0 = (tx as u32) * TILE_SIZE;
                        let tw = (width - x0).min(TILE_SIZE);
                        if x0 + tw <= old_w {
                            decoded_tile_mask[ty * cols + tx] = true;
                            if ty < old_rows
                                && tx < old_cols
                                && self.tile_video_scale.len() == old_cols * old_rows
                            {
                                new_scales[ty * cols + tx] =
                                    self.tile_video_scale[ty * old_cols + tx];
                            }
                        }
                    }
                }
                self.tile_video_scale = new_scales;
            } else {
                bgra_mut.resize(expected_len, 0);
                self.tile_video_scale.clear();
                self.tile_video_scale.resize(max_tiles, 0);
                self.tile_cache.clear();
            }
            self.spectral_cache.clear();
            self.width = width;
            self.height = height;
        }

        let mut damage = Vec::new();
        if full_damage {
            damage.push((0, 0, width as i32, height as i32));
        }

        // 1. Apply CopyRect ops in-place.
        for _ in 0..num_copy_rects {
            if pos + 12 > raw.len() {
                bail!("unexpected EOF reading CopyRectOp");
            }
            let op = CopyRectOp {
                dst_x: u16::from_le_bytes([raw[pos], raw[pos + 1]]),
                dst_y: u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]),
                w: u16::from_le_bytes([raw[pos + 4], raw[pos + 5]]),
                h: u16::from_le_bytes([raw[pos + 6], raw[pos + 7]]),
                src_x: u16::from_le_bytes([raw[pos + 8], raw[pos + 9]]),
                src_y: u16::from_le_bytes([raw[pos + 10], raw[pos + 11]]),
            };
            pos += 12;
            if op.w == 0
                || op.h == 0
                || (op.src_x as u32 + op.w as u32) > width
                || (op.dst_x as u32 + op.w as u32) > width
                || (op.src_y as u32 + op.h as u32) > height
                || (op.dst_y as u32 + op.h as u32) > height
            {
                bail!(
                    "SmartTile CopyRectOp out of bounds: src=({},{}) dst=({},{}) size={}x{} frame={}x{}",
                    op.src_x, op.src_y, op.dst_x, op.dst_y, op.w, op.h, width, height
                );
            }
            apply_copy_rect(bgra_mut, width, height, op);
            if op.w > 0 && op.h > 0 && self.tile_video_scale.len() == cols * rows {
                let tx0 = (op.dst_x as usize) / (TILE_SIZE as usize);
                let ty0 = (op.dst_y as usize) / (TILE_SIZE as usize);
                let tx1 = ((op.dst_x as usize + op.w as usize).saturating_sub(1)
                    / (TILE_SIZE as usize))
                    .min(cols - 1);
                let ty1 = ((op.dst_y as usize + op.h as usize).saturating_sub(1)
                    / (TILE_SIZE as usize))
                    .min(rows - 1);
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        let idx = ty * cols + tx;
                        self.tile_video_scale[idx] = 0;
                        self.spectral_cache.remove(&idx);
                    }
                }
            }
            if !full_damage {
                damage.push((op.dst_x as i32, op.dst_y as i32, op.w as i32, op.h as i32));
            }
        }

        // 2. Optional frame-level scroll motion vector `(mv_dx, mv_dy)` and/or previous-frame snapshot.
        let frame_mv: Option<(i16, i16)> = if (flags & FLAG_FRAME_MV) != 0 {
            if pos + 4 > raw.len() {
                bail!("unexpected EOF reading SmartTile frame MV");
            }
            let dx = i16::from_le_bytes([raw[pos], raw[pos + 1]]);
            let dy = i16::from_le_bytes([raw[pos + 2], raw[pos + 3]]);
            pos += 4;
            Some((dx, dy))
        } else {
            None
        };
        let has_prev_snapshot = (flags & (FLAG_FRAME_MV | FLAG_PREV_REF)) != 0;
        let mut frame_local_mvs: Vec<[(i8, i8); 4]> = Vec::new();
        let mut any_local_mv_decoded = false;
        if has_prev_snapshot {
            self.prev_bgra.resize(expected_len, 0);
            self.prev_bgra.copy_from_slice(bgra_mut);
            frame_local_mvs.resize(max_tiles, [(0, 0); 4]);
        }

        if pos + 4 > raw.len() {
            bail!("unexpected EOF reading SmartTile tile count");
        }
        let num_tiles =
            u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        pos += 4;
        if num_tiles > max_tiles {
            bail!("SmartTile tile count {num_tiles} exceeds grid maximum {max_tiles}");
        }

        let luma_q = build_quant_table(&BASE_LUMA_QUANT, quality);
        let chroma_q = build_quant_table(&BASE_CHROMA_QUANT, quality);
        let has_tile_aq = (flags & FLAG_TILE_AQ) != 0;
        let is_chroma_444 = (flags & FLAG_CHROMA_444) != 0;
        let mut spectral_q_cache: Option<(u8, [i32; 64], [i32; 64])> = None;
        let stride = width as usize * 4;
        let dct_scratch = &mut self.dct_scratch;
        let mut row_cache = RowColorCache::new();

        let can_parallel_decode = can_fast_chunked
            && chunk_spans.as_ref().is_some_and(|spans| {
                num_tiles >= 64 && {
                    let mut tile_sum = 0usize;
                    let mut prev_ty_end = 0usize;
                    let mut ok = true;
                    for (bi, s) in spans.iter().enumerate() {
                        let ts = s.ty_start as usize;
                        let te = s.ty_end as usize;
                        if s.tile_count == 0
                            || ts >= te
                            || te > rows
                            || ts < prev_ty_end
                            || (bi == 0 && pos > s.orig_len)
                        {
                            ok = false;
                            break;
                        }
                        prev_ty_end = te;
                        tile_sum += s.tile_count as usize;
                    }
                    ok && tile_sum == num_tiles
                }
            });

        if can_parallel_decode {
            let spans = chunk_spans.as_ref().unwrap();
            let raw0 = chunk0_raw.as_deref().unwrap();
            let num_bands = spans.len();
            while self.parallel_dct_scratch.len() < num_bands {
                self.parallel_dct_scratch
                    .push(Box::new(DctDecodeScratch::default()));
            }
            let prev_ref: &[u8] = &self.prev_bgra;
            let header_end = pos;

            // Split `bgra_mut` into disjoint full-width row bands matching `[ty_start, ty_end)`.
            let mut band_slices: Vec<(usize, usize, &mut [u8])> = Vec::with_capacity(num_bands);
            let mut rem: &mut [u8] = bgra_mut;
            let mut cur_y = 0usize;
            for sp in spans {
                let ts = sp.ty_start as usize;
                let te = sp.ty_end as usize;
                let skip_y = (ts * TILE_SIZE as usize).saturating_sub(cur_y);
                if skip_y > 0 {
                    let (_, after_skip) = rem.split_at_mut(skip_y * stride);
                    rem = after_skip;
                }
                let base_y0 = ts * TILE_SIZE as usize;
                let end_y = (te * TILE_SIZE as usize).min(height as usize);
                let band_h = end_y - base_y0;
                let (band, rest) = rem.split_at_mut(band_h * stride);
                rem = rest;
                cur_y = end_y;
                band_slices.push((ts, te, band));
            }
            let scratches: Vec<&mut DctDecodeScratch> = self
                .parallel_dct_scratch
                .iter_mut()
                .take(num_bands)
                .map(|b| b.as_mut())
                .collect();

            let result_slots: Vec<
                std::sync::Mutex<
                    Option<Result<Vec<(usize, u8, Option<[(i8, i8); 4]>, (i32, i32, i32, i32))>>>,
                >,
            > = (0..num_bands)
                .map(|_| std::sync::Mutex::new(None))
                .collect();
            let jobs: Vec<_> = spans
                .iter()
                .enumerate()
                .zip(band_slices)
                .zip(scratches)
                .zip(result_slots.iter())
                .map(|((((bi, sp), (ts, te, band)), sc), slot)| {
                    let tile_count = sp.tile_count as usize;
                    let base_y0 = (ts as u32) * TILE_SIZE;
                    let lq = &luma_q;
                    let cq = &chroma_q;
                    let comp = sp.comp;
                    let orig_len = sp.orig_len;
                    move || {
                        // Chunk 0 is already decompressed and hot in L2 cache; chunks 1..N fuse
                        // decompression + tile decode in the same worker with zero inter-stage barrier.
                        let res = if bi == 0 {
                            decode_gpu_batch_band(
                                &raw0[header_end..],
                                tile_count,
                                ts as u32,
                                te as u32,
                                base_y0,
                                width,
                                height,
                                cols,
                                quality,
                                has_tile_aq,
                                has_prev_snapshot,
                                frame_mv,
                                prev_ref,
                                band,
                                lq,
                                cq,
                                sc,
                            )
                        } else {
                            decompress_single_lz4_or_rans(comp, orig_len).and_then(|dec| {
                                if dec.len() != orig_len {
                                    bail!(
                                        "chunk decoded to {} bytes, expected {orig_len}",
                                        dec.len()
                                    );
                                }
                                decode_gpu_batch_band(
                                    &dec,
                                    tile_count,
                                    ts as u32,
                                    te as u32,
                                    base_y0,
                                    width,
                                    height,
                                    cols,
                                    quality,
                                    has_tile_aq,
                                    has_prev_snapshot,
                                    frame_mv,
                                    prev_ref,
                                    band,
                                    lq,
                                    cq,
                                    sc,
                                )
                            })
                        };
                        *slot.lock().unwrap() = Some(res);
                    }
                })
                .collect();
            rans::par_run_scoped(jobs);

            for slot in result_slots {
                for (tidx, new_video_scale, tile_lmv, dmg_rect) in
                    slot.into_inner().unwrap().unwrap()?
                {
                    self.spectral_cache.remove(&tidx);
                    if let Some(lmv) = tile_lmv {
                        if tidx < frame_local_mvs.len() {
                            frame_local_mvs[tidx] = lmv;
                            any_local_mv_decoded = true;
                        }
                    }
                    let prev_video_scale = if tidx < self.tile_video_scale.len() {
                        let prev = self.tile_video_scale[tidx];
                        self.tile_video_scale[tidx] = new_video_scale;
                        prev
                    } else {
                        0
                    };
                    if new_video_scale > 0 {
                        self.last_video_quality = quality;
                    }
                    if !full_damage {
                        if prev_video_scale > 0 || new_video_scale > 0 {
                            let dx0 = dmg_rect.0.saturating_sub(4);
                            let dy0 = dmg_rect.1.saturating_sub(4);
                            let dx1 = (dmg_rect.0 + dmg_rect.2 + 4).min(width as i32);
                            let dy1 = (dmg_rect.1 + dmg_rect.3 + 4).min(height as i32);
                            damage.push((dx0, dy0, dx1 - dx0, dy1 - dy0));
                        } else {
                            damage.push(dmg_rect);
                        }
                    }
                    if !decoded_tile_mask.is_empty() {
                        decoded_tile_mask[tidx] = true;
                    }
                }
            }
            pos = raw.len();
        } else if can_fast_chunked {
            // Valid chunked header whose band metadata failed parallel validation; assemble full raw and decode serially.
            let spans = chunk_spans.as_ref().unwrap();
            let raw0 = chunk0_raw.as_deref().unwrap();
            let mut full = vec![0u8; chunk_total_raw];
            full[..raw0.len()].copy_from_slice(raw0);
            let mut rem = &mut full[raw0.len()..];
            let mut dst_slices = Vec::with_capacity(spans.len() - 1);
            for s in &spans[1..] {
                let (head, tail) = rem.split_at_mut(s.orig_len);
                dst_slices.push(head);
                rem = tail;
            }
            let res_slots: Vec<std::sync::Mutex<Option<Result<()>>>> = (1..spans.len())
                .map(|_| std::sync::Mutex::new(None))
                .collect();
            let jobs: Vec<_> = spans[1..]
                .iter()
                .zip(dst_slices)
                .zip(res_slots.iter())
                .map(|((span, dst), slot)| {
                    move || {
                        let r = (|| {
                            let dec = decompress_single_lz4_or_rans(span.comp, span.orig_len)?;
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
                        *slot.lock().unwrap() = Some(r);
                    }
                })
                .collect();
            rans::par_run_scoped(jobs);
            for slot in res_slots {
                slot.into_inner().unwrap().unwrap()?;
            }
            let raw = full.as_slice();
            bail!(
                "chunked SmartTile band metadata invalid for parallel decode (raw len {})",
                raw.len()
            );
        } else {
            for _ in 0..num_tiles {
                if pos + 5 > raw.len() {
                    bail!("unexpected EOF reading SmartTile tile header");
                }
                let tx = u16::from_le_bytes([raw[pos], raw[pos + 1]]) as u32;
                let ty = u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]) as u32;
                let mode = raw[pos + 4];
                pos += 5;
                row_cache.advance_tile(tx, ty);

                let x0 = tx * TILE_SIZE;
                let y0 = ty * TILE_SIZE;
                if x0 >= width || y0 >= height {
                    bail!("SmartTile out of bounds: ({tx}, {ty}) for {width}x{height}");
                }
                let tw = (width - x0).min(TILE_SIZE);
                let th = (height - y0).min(TILE_SIZE);
                let row_bytes = tw as usize * 4;

                let has_alpha = (mode & MODE_FLAG_ALPHA) != 0;
                let use_mv = (mode & MODE_FLAG_MV) != 0;
                let bit5 = (mode & MODE_FLAG_LOCAL_MV) != 0;
                let bit4 = (mode & MODE_FLAG_SUBBLOCK_MASK) != 0;
                let base_mode = mode & 0x0F;
                let is_intra_spectral_capable =
                    matches!(base_mode, MODE_DCT_INTRA | MODE_DCT_SCC_INTRA);
                let is_spectral_base = is_intra_spectral_capable && bit4;
                let is_spectral_hf = is_intra_spectral_capable && bit5;
                let use_subtract_green = base_mode == MODE_LOSSLESS_RESIDUAL && bit4;
                let use_lossless_med = base_mode == MODE_LOSSLESS_RAW && bit4;
                let is_cache_hit = base_mode == MODE_MV_SKIP && bit4;
                let has_subblock_mask = !is_intra_spectral_capable
                    && !use_subtract_green
                    && !use_lossless_med
                    && !is_cache_hit
                    && bit4;
                let use_local_mv = !is_intra_spectral_capable && bit5;
                if is_spectral_base && is_spectral_hf {
                    bail!(
                        "invalid SmartTile mode with both SPECTRAL_BASE and SPECTRAL_HF: {mode:#x}"
                    );
                }
                if (is_spectral_base || is_spectral_hf) && (use_mv || has_alpha) {
                    bail!("invalid SmartTile spectral mode flags: {mode:#x}");
                }
                if use_mv && use_local_mv {
                    bail!("invalid SmartTile mode with both MV and LOCAL_MV flags: {mode}");
                }
                if has_subblock_mask && (base_mode != MODE_DCT_INTER || use_mv || use_local_mv) {
                    bail!("invalid MODE_FLAG_SUBBLOCK_MASK on SmartTile mode: {mode:#x}");
                }
                let tidx = (ty as usize) * cols + (tx as usize);
                if !is_spectral_base && !is_spectral_hf {
                    self.spectral_cache.remove(&tidx);
                }
                let mv_src = |x0: u32, y0: u32, tw: u32, th: u32| -> Result<(u32, u32)> {
                    let (dx, dy) = frame_mv.context("tile uses MV without FLAG_FRAME_MV")?;
                    let sx = x0 as i32 - dx as i32;
                    let sy = y0 as i32 - dy as i32;
                    if sx < 0 || sy < 0 || (sx as u32) + tw > width || (sy as u32) + th > height {
                        bail!("SmartTile MV ({dx}, {dy}) out of bounds at ({x0}, {y0})");
                    }
                    Ok((sx as u32, sy as u32))
                };
                let mut tile_decoded_lmv: Option<[(i8, i8); 4]> = None;
                let mut read_local_mv_hpel_src = |pos: &mut usize| -> Result<(u32, u32)> {
                    if !has_prev_snapshot {
                        bail!("tile uses LOCAL_MV without FLAG_PREV_REF");
                    }
                    if *pos + 2 > raw.len() {
                        bail!("unexpected EOF reading SmartTile local MV");
                    }
                    let dx_h_i8 = raw[*pos] as i8;
                    let dy_h_i8 = raw[*pos + 1] as i8;
                    let dx_h = dx_h_i8 as i32;
                    let dy_h = dy_h_i8 as i32;
                    *pos += 2;
                    let sx_h = (x0 as i32) * 2 - dx_h;
                    let sy_h = (y0 as i32) * 2 - dy_h;
                    if sx_h < 0 || sy_h < 0 {
                        bail!("SmartTile local MV ({dx_h}, {dy_h}) out of bounds at ({x0}, {y0})");
                    }
                    let sx = (sx_h as u32) >> 1;
                    let sy = (sy_h as u32) >> 1;
                    if sx + tw > width || sy + th > height {
                        bail!("SmartTile local MV ({dx_h}, {dy_h}) out of bounds at ({x0}, {y0})");
                    }
                    tile_decoded_lmv = Some([(dx_h_i8, dy_h_i8); 4]);
                    Ok((sx_h as u32, sy_h as u32))
                };
                match base_mode {
                    MODE_LOSSLESS_RAW
                        if use_lossless_med && !has_alpha && !use_mv && !use_local_mv =>
                    {
                        decode_lossless_med_tile(&raw, &mut pos, bgra_mut, width, x0, y0, tw, th)?;
                    }
                    MODE_LOSSLESS_RAW if !has_alpha && !use_mv && !use_local_mv => {
                        let needed = row_bytes * th as usize;
                        if pos + needed > raw.len() {
                            bail!("unexpected EOF reading lossless raw tile");
                        }
                        for py in 0..(th as usize) {
                            let dst = (y0 as usize + py) * stride + (x0 as usize) * 4;
                            bgra_mut[dst..dst + row_bytes]
                                .copy_from_slice(&raw[pos..pos + row_bytes]);
                            pos += row_bytes;
                        }
                    }
                    MODE_LOSSLESS_XOR if !has_alpha && !use_mv && !use_local_mv => {
                        let needed = row_bytes * th as usize;
                        if pos + needed > raw.len() {
                            bail!("unexpected EOF reading lossless XOR tile");
                        }
                        for py in 0..(th as usize) {
                            let dst = (y0 as usize + py) * stride + (x0 as usize) * 4;
                            xor_decode_row(
                                &mut bgra_mut[dst..dst + row_bytes],
                                &raw[pos..pos + row_bytes],
                            );
                            pos += row_bytes;
                        }
                    }
                    MODE_MV_SKIP if is_cache_hit && !has_alpha && !use_mv && !use_local_mv => {
                        if tw != TILE_SIZE || th != TILE_SIZE {
                            bail!("MODE_FLAG_CACHE_HIT requires full 64x64 tile, got {tw}x{th}");
                        }
                        if pos + 2 > raw.len() {
                            bail!("unexpected EOF reading SmartTile cache hit slot");
                        }
                        let slot = u16::from_le_bytes([raw[pos], raw[pos + 1]]);
                        pos += 2;
                        self.tile_cache
                            .copy_slot_to_fb(slot, bgra_mut, width, x0, y0)?;
                    }
                    MODE_MV_SKIP if !has_alpha && !use_mv && !use_local_mv => {
                        let (sx, sy) = mv_src(x0, y0, tw, th)?;
                        copy_tile_from_prev(
                            &self.prev_bgra,
                            bgra_mut,
                            width,
                            sx,
                            sy,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    MODE_LOSSLESS_RESIDUAL if !use_mv && !use_local_mv => {
                        decode_lossless_residual_tile(
                            &raw,
                            &mut pos,
                            has_alpha,
                            use_subtract_green,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        )?;
                    }
                    MODE_SOLID if !use_mv && !use_local_mv => {
                        decode_solid_tile(
                            &raw,
                            &mut pos,
                            has_alpha,
                            &mut row_cache,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        )?;
                    }
                    MODE_PALETTE if !use_mv && !use_local_mv => {
                        decode_palette_tile(
                            &raw,
                            &mut pos,
                            has_alpha,
                            &mut row_cache,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        )?;
                    }
                    MODE_TEXT_RAMP if !has_alpha && !use_mv && !use_local_mv => {
                        decode_text_ramp_tile(
                            &raw,
                            &mut pos,
                            &mut row_cache,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        )?;
                    }
                    MODE_INTRABC if !use_mv && !use_local_mv => {
                        decode_intrabc_tile(
                            &raw,
                            &mut pos,
                            has_alpha,
                            &decoded_tile_mask,
                            cols,
                            bgra_mut,
                            width,
                            height,
                            x0,
                            y0,
                            tw,
                            th,
                        )?;
                    }
                    MODE_DCT_SCC_INTRA if is_spectral_base => {
                        if pos + 2 > raw.len() {
                            bail!("unexpected EOF reading MODE_DCT_SCC_INTRA spectral CfL weights");
                        }
                        let alpha_cb = raw[pos] as i8;
                        let alpha_cr = raw[pos + 1] as i8;
                        pos += 2;
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        let total_blocks = luma_bx * luma_by + 2 * chroma_bx * chroma_by;
                        let mut q_base = Vec::with_capacity(total_blocks * SPECTRAL_SPLIT);
                        decode_plane_spectral_base(
                            &raw,
                            &mut pos,
                            &mut sc.recon_y,
                            64,
                            luma_bx,
                            luma_by,
                            &luma_q,
                            false,
                            &mut q_base,
                        )?;
                        decode_plane_spectral_base(
                            &raw,
                            &mut pos,
                            &mut sc.recon_cb,
                            32,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                            false,
                            &mut q_base,
                        )?;
                        decode_plane_spectral_base(
                            &raw,
                            &mut pos,
                            &mut sc.recon_cr,
                            32,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                            false,
                            &mut q_base,
                        )?;
                        ycbcr420_cfl_to_bgra_tile(
                            &sc.recon_y,
                            &sc.recon_cb,
                            &sc.recon_cr,
                            None,
                            alpha_cb,
                            alpha_cr,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                        self.spectral_cache.insert(
                            tidx,
                            DecoderSpectralTile {
                                quality,
                                is_scc: true,
                                alpha_cb,
                                alpha_cr,
                                q_base,
                            },
                        );
                    }
                    MODE_DCT_SCC_INTRA if is_spectral_hf => {
                        let state = self.spectral_cache.remove(&tidx).with_context(|| {
                            format!("spectral HF SCC tile ({tx}, {ty}) has no cached base state")
                        })?;
                        if !state.is_scc {
                            bail!(
                                "spectral HF SCC tile ({tx}, {ty}) mismatched non-SCC base state"
                            );
                        }
                        let (tile_lq, tile_cq) = match spectral_q_cache {
                            Some((q, ref lq, ref cq)) if q == state.quality => (lq, cq),
                            _ => {
                                spectral_q_cache = Some((
                                    state.quality,
                                    build_quant_table(&BASE_LUMA_QUANT, state.quality),
                                    build_quant_table(&BASE_CHROMA_QUANT, state.quality),
                                ));
                                let (_, ref lq, ref cq) = spectral_q_cache.as_ref().unwrap();
                                (lq, cq)
                            }
                        };
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        let luma_len = luma_bx * luma_by * SPECTRAL_SPLIT;
                        let chroma_len = chroma_bx * chroma_by * SPECTRAL_SPLIT;
                        if state.q_base.len() != luma_len + 2 * chroma_len {
                            bail!("spectral HF SCC tile ({tx}, {ty}) cache length mismatch");
                        }
                        decode_plane_spectral_hf(
                            &raw,
                            &mut pos,
                            &state.q_base[..luma_len],
                            &mut sc.recon_y,
                            64,
                            luma_bx,
                            luma_by,
                            tile_lq,
                            false,
                        )?;
                        decode_plane_spectral_hf(
                            &raw,
                            &mut pos,
                            &state.q_base[luma_len..luma_len + chroma_len],
                            &mut sc.recon_cb,
                            32,
                            chroma_bx,
                            chroma_by,
                            tile_cq,
                            false,
                        )?;
                        decode_plane_spectral_hf(
                            &raw,
                            &mut pos,
                            &state.q_base[luma_len + chroma_len..],
                            &mut sc.recon_cr,
                            32,
                            chroma_bx,
                            chroma_by,
                            tile_cq,
                            false,
                        )?;
                        ycbcr420_cfl_to_bgra_tile(
                            &sc.recon_y,
                            &sc.recon_cb,
                            &sc.recon_cr,
                            None,
                            state.alpha_cb,
                            state.alpha_cr,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    MODE_DCT_SCC_INTRA if !use_mv && !use_local_mv => {
                        if pos + 2 > raw.len() {
                            bail!("unexpected EOF reading MODE_DCT_SCC_INTRA CfL weights");
                        }
                        let alpha_cb = raw[pos] as i8;
                        let alpha_cr = raw[pos + 1] as i8;
                        pos += 2;
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        decode_plane_ext(
                            &raw,
                            &mut pos,
                            None,
                            &mut sc.recon_y,
                            64,
                            luma_bx,
                            luma_by,
                            &luma_q,
                            false,
                        )?;
                        decode_plane_ext(
                            &raw,
                            &mut pos,
                            None,
                            &mut sc.recon_cb,
                            32,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                            false,
                        )?;
                        decode_plane_ext(
                            &raw,
                            &mut pos,
                            None,
                            &mut sc.recon_cr,
                            32,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                            false,
                        )?;
                        if has_alpha {
                            decode_plane_ext(
                                &raw,
                                &mut pos,
                                None,
                                &mut sc.recon_a,
                                64,
                                luma_bx,
                                luma_by,
                                &luma_q,
                                false,
                            )?;
                        }
                        ycbcr420_cfl_to_bgra_tile(
                            &sc.recon_y,
                            &sc.recon_cb,
                            &sc.recon_cr,
                            if has_alpha { Some(&sc.recon_a) } else { None },
                            alpha_cb,
                            alpha_cr,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    MODE_DCT_SCC_INTER => {
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        let (pred_buf, px0_hpel, py0_hpel): (&[u8], u32, u32) = if use_mv {
                            let (sx, sy) = mv_src(x0, y0, tw, th)?;
                            (&self.prev_bgra, sx * 2, sy * 2)
                        } else if use_local_mv {
                            let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                            (&self.prev_bgra, sx_h, sy_h)
                        } else {
                            (&*bgra_mut, x0 * 2, y0 * 2)
                        };
                        if pos + 2 > raw.len() {
                            bail!("unexpected EOF reading MODE_DCT_SCC_INTER CfL weights");
                        }
                        let alpha_cb = raw[pos] as i8;
                        let alpha_cr = raw[pos + 1] as i8;
                        pos += 2;
                        bgra_tile_to_ycbcr420_hpel(
                            pred_buf,
                            width,
                            px0_hpel,
                            py0_hpel,
                            tw,
                            th,
                            &mut sc.ref_y,
                            &mut sc.ref_cb,
                            &mut sc.ref_cr,
                        );
                        if has_alpha {
                            bgra_tile_to_alpha_hpel(
                                pred_buf,
                                width,
                                px0_hpel,
                                py0_hpel,
                                tw,
                                th,
                                &mut sc.ref_a,
                            );
                        }
                        decode_plane_ext(
                            &raw,
                            &mut pos,
                            Some(&sc.ref_y),
                            &mut sc.recon_y,
                            64,
                            luma_bx,
                            luma_by,
                            &luma_q,
                            false,
                        )?;
                        decode_plane_ext(
                            &raw,
                            &mut pos,
                            Some(&sc.ref_cb),
                            &mut sc.recon_cb,
                            32,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                            false,
                        )?;
                        decode_plane_ext(
                            &raw,
                            &mut pos,
                            Some(&sc.ref_cr),
                            &mut sc.recon_cr,
                            32,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                            false,
                        )?;
                        if has_alpha {
                            decode_plane_ext(
                                &raw,
                                &mut pos,
                                Some(&sc.ref_a),
                                &mut sc.recon_a,
                                64,
                                luma_bx,
                                luma_by,
                                &luma_q,
                                false,
                            )?;
                        }
                        ycbcr420_cfl_to_bgra_tile(
                            &sc.recon_y,
                            &sc.recon_cb,
                            &sc.recon_cr,
                            if has_alpha { Some(&sc.recon_a) } else { None },
                            alpha_cb,
                            alpha_cr,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    MODE_DCT_INTRA if is_spectral_base => {
                        let tile_q = if has_tile_aq {
                            if pos >= raw.len() {
                                bail!("unexpected EOF reading AQ delta_q");
                            }
                            let dq = raw[pos] as i8;
                            pos += 1;
                            (quality as i32 + dq as i32).clamp(20, 95) as u8
                        } else {
                            quality
                        };
                        let (tile_lq, tile_cq) = if tile_q == quality {
                            (&luma_q, &chroma_q)
                        } else {
                            match spectral_q_cache {
                                Some((q, ref lq, ref cq)) if q == tile_q => (lq, cq),
                                _ => {
                                    spectral_q_cache = Some((
                                        tile_q,
                                        build_quant_table(&BASE_LUMA_QUANT, tile_q),
                                        build_quant_table(&BASE_CHROMA_QUANT, tile_q),
                                    ));
                                    let (_, ref lq, ref cq) = spectral_q_cache.as_ref().unwrap();
                                    (lq, cq)
                                }
                            }
                        };
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        let total_blocks = luma_bx * luma_by + 2 * chroma_bx * chroma_by;
                        let mut q_base = Vec::with_capacity(total_blocks * SPECTRAL_SPLIT);
                        decode_plane_spectral_base(
                            &raw,
                            &mut pos,
                            &mut sc.recon_y,
                            64,
                            luma_bx,
                            luma_by,
                            tile_lq,
                            true,
                            &mut q_base,
                        )?;
                        decode_plane_spectral_base(
                            &raw,
                            &mut pos,
                            &mut sc.recon_cb,
                            32,
                            chroma_bx,
                            chroma_by,
                            tile_cq,
                            true,
                            &mut q_base,
                        )?;
                        decode_plane_spectral_base(
                            &raw,
                            &mut pos,
                            &mut sc.recon_cr,
                            32,
                            chroma_bx,
                            chroma_by,
                            tile_cq,
                            true,
                            &mut q_base,
                        )?;
                        ycbcr420_to_bgra_tile(
                            &sc.recon_y,
                            &sc.recon_cb,
                            &sc.recon_cr,
                            None,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                        self.spectral_cache.insert(
                            tidx,
                            DecoderSpectralTile {
                                quality: tile_q,
                                is_scc: false,
                                alpha_cb: 0,
                                alpha_cr: 0,
                                q_base,
                            },
                        );
                    }
                    MODE_DCT_INTRA if is_spectral_hf => {
                        let state = self.spectral_cache.remove(&tidx).with_context(|| {
                            format!("spectral HF tile ({tx}, {ty}) has no cached base state")
                        })?;
                        if state.is_scc {
                            bail!("spectral HF tile ({tx}, {ty}) mismatched SCC base state");
                        }
                        let (tile_lq, tile_cq) = match spectral_q_cache {
                            Some((q, ref lq, ref cq)) if q == state.quality => (lq, cq),
                            _ => {
                                spectral_q_cache = Some((
                                    state.quality,
                                    build_quant_table(&BASE_LUMA_QUANT, state.quality),
                                    build_quant_table(&BASE_CHROMA_QUANT, state.quality),
                                ));
                                let (_, ref lq, ref cq) = spectral_q_cache.as_ref().unwrap();
                                (lq, cq)
                            }
                        };
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        let luma_len = luma_bx * luma_by * SPECTRAL_SPLIT;
                        let chroma_len = chroma_bx * chroma_by * SPECTRAL_SPLIT;
                        if state.q_base.len() != luma_len + 2 * chroma_len {
                            bail!("spectral HF tile ({tx}, {ty}) cache length mismatch");
                        }
                        decode_plane_spectral_hf(
                            &raw,
                            &mut pos,
                            &state.q_base[..luma_len],
                            &mut sc.recon_y,
                            64,
                            luma_bx,
                            luma_by,
                            tile_lq,
                            true,
                        )?;
                        decode_plane_spectral_hf(
                            &raw,
                            &mut pos,
                            &state.q_base[luma_len..luma_len + chroma_len],
                            &mut sc.recon_cb,
                            32,
                            chroma_bx,
                            chroma_by,
                            tile_cq,
                            true,
                        )?;
                        decode_plane_spectral_hf(
                            &raw,
                            &mut pos,
                            &state.q_base[luma_len + chroma_len..],
                            &mut sc.recon_cr,
                            32,
                            chroma_bx,
                            chroma_by,
                            tile_cq,
                            true,
                        )?;
                        ycbcr420_to_bgra_tile(
                            &sc.recon_y,
                            &sc.recon_cb,
                            &sc.recon_cr,
                            None,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    MODE_DCT_INTRA if !use_mv && !use_local_mv => {
                        let tile_q = if has_tile_aq {
                            if pos >= raw.len() {
                                bail!("unexpected EOF reading AQ delta_q");
                            }
                            let dq = raw[pos] as i8;
                            pos += 1;
                            (quality as i32 + dq as i32).clamp(20, 95) as u8
                        } else {
                            quality
                        };
                        let (tile_lq, tile_cq) = if tile_q == quality {
                            (&luma_q, &chroma_q)
                        } else {
                            match spectral_q_cache {
                                Some((q, ref lq, ref cq)) if q == tile_q => (lq, cq),
                                _ => {
                                    spectral_q_cache = Some((
                                        tile_q,
                                        build_quant_table(&BASE_LUMA_QUANT, tile_q),
                                        build_quant_table(&BASE_CHROMA_QUANT, tile_q),
                                    ));
                                    let (_, ref lq, ref cq) = spectral_q_cache.as_ref().unwrap();
                                    (lq, cq)
                                }
                            }
                        };
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        decode_plane(
                            &raw,
                            &mut pos,
                            None,
                            &mut sc.recon_y,
                            64,
                            luma_bx,
                            luma_by,
                            tile_lq,
                        )?;
                        if is_chroma_444 {
                            decode_plane(
                                &raw,
                                &mut pos,
                                None,
                                &mut sc.recon_cb444,
                                64,
                                luma_bx,
                                luma_by,
                                tile_cq,
                            )?;
                            decode_plane(
                                &raw,
                                &mut pos,
                                None,
                                &mut sc.recon_cr444,
                                64,
                                luma_bx,
                                luma_by,
                                tile_cq,
                            )?;
                            if has_alpha {
                                decode_plane(
                                    &raw,
                                    &mut pos,
                                    None,
                                    &mut sc.recon_a,
                                    64,
                                    luma_bx,
                                    luma_by,
                                    tile_lq,
                                )?;
                            }
                            ycbcr444_to_bgra_tile(
                                &sc.recon_y,
                                &sc.recon_cb444,
                                &sc.recon_cr444,
                                if has_alpha { Some(&sc.recon_a) } else { None },
                                bgra_mut,
                                width,
                                x0,
                                y0,
                                tw,
                                th,
                            );
                        } else {
                            decode_plane(
                                &raw,
                                &mut pos,
                                None,
                                &mut sc.recon_cb,
                                32,
                                chroma_bx,
                                chroma_by,
                                tile_cq,
                            )?;
                            decode_plane(
                                &raw,
                                &mut pos,
                                None,
                                &mut sc.recon_cr,
                                32,
                                chroma_bx,
                                chroma_by,
                                tile_cq,
                            )?;
                            if has_alpha {
                                decode_plane(
                                    &raw,
                                    &mut pos,
                                    None,
                                    &mut sc.recon_a,
                                    64,
                                    luma_bx,
                                    luma_by,
                                    tile_lq,
                                )?;
                            }
                            ycbcr420_to_bgra_tile(
                                &sc.recon_y,
                                &sc.recon_cb,
                                &sc.recon_cr,
                                if has_alpha { Some(&sc.recon_a) } else { None },
                                bgra_mut,
                                width,
                                x0,
                                y0,
                                tw,
                                th,
                            );
                        }
                    }
                    MODE_DCT_INTER if has_subblock_mask => {
                        if pos + 2 > raw.len() {
                            bail!("unexpected EOF reading MODE_FLAG_SUBBLOCK_MASK dirty_mask");
                        }
                        let dirty_mask = u16::from_le_bytes([raw[pos], raw[pos + 1]]);
                        pos += 2;
                        let sb_cols = (tw as usize).div_ceil(16);
                        let sb_rows = (th as usize).div_ceil(16);
                        let num_sbs = sb_cols * sb_rows;
                        if dirty_mask == 0 {
                            bail!("MODE_FLAG_SUBBLOCK_MASK with zero dirty_mask");
                        }
                        if num_sbs < 16 && (dirty_mask >> num_sbs) != 0 {
                            bail!(
                            "MODE_FLAG_SUBBLOCK_MASK dirty_mask sets bits beyond {num_sbs} sub-blocks"
                        );
                        }
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        bgra_tile_to_ycbcr420(
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                            &mut sc.ref_y,
                            &mut sc.ref_cb,
                            &mut sc.ref_cr,
                        );
                        if has_alpha {
                            bgra_tile_to_alpha(bgra_mut, width, x0, y0, tw, th, &mut sc.ref_a);
                        }
                        decode_plane_masked(
                            &raw,
                            &mut pos,
                            &sc.ref_y,
                            &mut sc.recon_y,
                            64,
                            luma_bx,
                            luma_by,
                            sb_cols,
                            false,
                            dirty_mask,
                            &luma_q,
                        )?;
                        decode_plane_masked(
                            &raw,
                            &mut pos,
                            &sc.ref_cb,
                            &mut sc.recon_cb,
                            32,
                            chroma_bx,
                            chroma_by,
                            sb_cols,
                            true,
                            dirty_mask,
                            &chroma_q,
                        )?;
                        decode_plane_masked(
                            &raw,
                            &mut pos,
                            &sc.ref_cr,
                            &mut sc.recon_cr,
                            32,
                            chroma_bx,
                            chroma_by,
                            sb_cols,
                            true,
                            dirty_mask,
                            &chroma_q,
                        )?;
                        if has_alpha {
                            decode_plane_masked(
                                &raw,
                                &mut pos,
                                &sc.ref_a,
                                &mut sc.recon_a,
                                64,
                                luma_bx,
                                luma_by,
                                sb_cols,
                                false,
                                dirty_mask,
                                &luma_q,
                            )?;
                        }
                        ycbcr420_to_bgra_tile_masked(
                            &sc.recon_y,
                            &sc.recon_cb,
                            &sc.recon_cr,
                            if has_alpha { Some(&sc.recon_a) } else { None },
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                            dirty_mask,
                        );
                    }
                    MODE_DCT_INTER => {
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        let mut quad_mvs: Option<[(i8, i8); 4]> = None;
                        let (pred_buf, px0_hpel, py0_hpel): (&[u8], u32, u32) = if use_mv {
                            let (sx, sy) = mv_src(x0, y0, tw, th)?;
                            (&self.prev_bgra, sx * 2, sy * 2)
                        } else if use_local_mv {
                            if !has_prev_snapshot {
                                bail!("tile uses LOCAL_MV without FLAG_PREV_REF");
                            }
                            if pos < raw.len() && (raw[pos] as i8) == SUBTILE_MV_SENTINEL {
                                if tw != TILE_SIZE || th != TILE_SIZE || is_chroma_444 || has_alpha
                                {
                                    bail!("invalid 32x32 sub-tile MV on non-64x64/444/alpha tile");
                                }
                                if pos + 9 > raw.len() {
                                    bail!("unexpected EOF reading 32x32 sub-tile MVs");
                                }
                                pos += 1;
                                let mut qm = [(0i8, 0i8); 4];
                                for (q_idx, slot) in qm.iter_mut().enumerate() {
                                    let dx_h = raw[pos] as i8;
                                    let dy_h = raw[pos + 1] as i8;
                                    pos += 2;
                                    let qx = ((q_idx & 1) * 32) as i32;
                                    let qy = ((q_idx >> 1) * 32) as i32;
                                    let sx_h = (x0 as i32 + qx) * 2 - dx_h as i32;
                                    let sy_h = (y0 as i32 + qy) * 2 - dy_h as i32;
                                    if sx_h < 0 || sy_h < 0 {
                                        bail!("32x32 sub-tile MV out of bounds (negative)");
                                    }
                                    let sx_max = ((sx_h as u32) >> 1) + 32 + ((sx_h as u32) & 1);
                                    let sy_max = ((sy_h as u32) >> 1) + 32 + ((sy_h as u32) & 1);
                                    if sx_max > width || sy_max > height {
                                        bail!("32x32 sub-tile MV out of bounds");
                                    }
                                    *slot = (dx_h, dy_h);
                                }
                                tile_decoded_lmv = Some(qm);
                                quad_mvs = Some(qm);
                                (&self.prev_bgra, x0 * 2, y0 * 2)
                            } else {
                                let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                                (&self.prev_bgra, sx_h, sy_h)
                            }
                        } else {
                            (&*bgra_mut, x0 * 2, y0 * 2)
                        };
                        let tile_q = if has_tile_aq {
                            if pos >= raw.len() {
                                bail!("unexpected EOF reading AQ delta_q");
                            }
                            let dq = raw[pos] as i8;
                            pos += 1;
                            (quality as i32 + dq as i32).clamp(20, 95) as u8
                        } else {
                            quality
                        };
                        let (tile_lq, tile_cq) = if tile_q == quality {
                            (&luma_q, &chroma_q)
                        } else {
                            match spectral_q_cache {
                                Some((q, ref lq, ref cq)) if q == tile_q => (lq, cq),
                                _ => {
                                    spectral_q_cache = Some((
                                        tile_q,
                                        build_quant_table(&BASE_LUMA_QUANT, tile_q),
                                        build_quant_table(&BASE_CHROMA_QUANT, tile_q),
                                    ));
                                    let (_, ref lq, ref cq) = spectral_q_cache.as_ref().unwrap();
                                    (lq, cq)
                                }
                            }
                        };
                        if is_chroma_444 {
                            bgra_tile_to_ycbcr444_hpel(
                                pred_buf,
                                width,
                                px0_hpel,
                                py0_hpel,
                                tw,
                                th,
                                &mut sc.ref_y,
                                &mut sc.ref_cb444,
                                &mut sc.ref_cr444,
                            );
                            if has_alpha {
                                bgra_tile_to_alpha_hpel(
                                    pred_buf,
                                    width,
                                    px0_hpel,
                                    py0_hpel,
                                    tw,
                                    th,
                                    &mut sc.ref_a,
                                );
                            }
                            decode_plane(
                                &raw,
                                &mut pos,
                                Some(&sc.ref_y),
                                &mut sc.recon_y,
                                64,
                                luma_bx,
                                luma_by,
                                tile_lq,
                            )?;
                            decode_plane(
                                &raw,
                                &mut pos,
                                Some(&sc.ref_cb444),
                                &mut sc.recon_cb444,
                                64,
                                luma_bx,
                                luma_by,
                                tile_cq,
                            )?;
                            decode_plane(
                                &raw,
                                &mut pos,
                                Some(&sc.ref_cr444),
                                &mut sc.recon_cr444,
                                64,
                                luma_bx,
                                luma_by,
                                tile_cq,
                            )?;
                            if has_alpha {
                                decode_plane(
                                    &raw,
                                    &mut pos,
                                    Some(&sc.ref_a),
                                    &mut sc.recon_a,
                                    64,
                                    luma_bx,
                                    luma_by,
                                    tile_lq,
                                )?;
                            }
                            ycbcr444_to_bgra_tile(
                                &sc.recon_y,
                                &sc.recon_cb444,
                                &sc.recon_cr444,
                                if has_alpha { Some(&sc.recon_a) } else { None },
                                bgra_mut,
                                width,
                                x0,
                                y0,
                                tw,
                                th,
                            );
                        } else {
                            if let Some(qm) = quad_mvs {
                                bgra_tile_to_ycbcr420_quad_mvs(
                                    pred_buf,
                                    width,
                                    x0,
                                    y0,
                                    qm,
                                    &mut sc.ref_y,
                                    &mut sc.ref_cb,
                                    &mut sc.ref_cr,
                                );
                            } else {
                                bgra_tile_to_ycbcr420_hpel(
                                    pred_buf,
                                    width,
                                    px0_hpel,
                                    py0_hpel,
                                    tw,
                                    th,
                                    &mut sc.ref_y,
                                    &mut sc.ref_cb,
                                    &mut sc.ref_cr,
                                );
                            }
                            if has_alpha {
                                bgra_tile_to_alpha_hpel(
                                    pred_buf,
                                    width,
                                    px0_hpel,
                                    py0_hpel,
                                    tw,
                                    th,
                                    &mut sc.ref_a,
                                );
                            }
                            decode_plane(
                                &raw,
                                &mut pos,
                                Some(&sc.ref_y),
                                &mut sc.recon_y,
                                64,
                                luma_bx,
                                luma_by,
                                tile_lq,
                            )?;
                            decode_plane(
                                &raw,
                                &mut pos,
                                Some(&sc.ref_cb),
                                &mut sc.recon_cb,
                                32,
                                chroma_bx,
                                chroma_by,
                                tile_cq,
                            )?;
                            decode_plane(
                                &raw,
                                &mut pos,
                                Some(&sc.ref_cr),
                                &mut sc.recon_cr,
                                32,
                                chroma_bx,
                                chroma_by,
                                tile_cq,
                            )?;
                            if has_alpha {
                                decode_plane(
                                    &raw,
                                    &mut pos,
                                    Some(&sc.ref_a),
                                    &mut sc.recon_a,
                                    64,
                                    luma_bx,
                                    luma_by,
                                    tile_lq,
                                )?;
                            }
                            ycbcr420_to_bgra_tile(
                                &sc.recon_y,
                                &sc.recon_cb,
                                &sc.recon_cr,
                                if has_alpha { Some(&sc.recon_a) } else { None },
                                bgra_mut,
                                width,
                                x0,
                                y0,
                                tw,
                                th,
                            );
                        }
                    }
                    MODE_DCT_HALF_INTRA if !use_mv && !use_local_mv => {
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let hw = (tw as usize).div_ceil(2);
                        let hh = (th as usize).div_ceil(2);
                        let luma_bx = hw.div_ceil(8);
                        let luma_by = hh.div_ceil(8);
                        let chroma_bx = hw.div_ceil(2).div_ceil(8);
                        let chroma_by = hh.div_ceil(2).div_ceil(8);
                        decode_plane(
                            &raw,
                            &mut pos,
                            None,
                            &mut sc.recon_hy,
                            32,
                            luma_bx,
                            luma_by,
                            &luma_q,
                        )?;
                        decode_plane(
                            &raw,
                            &mut pos,
                            None,
                            &mut sc.recon_hcb,
                            16,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        decode_plane(
                            &raw,
                            &mut pos,
                            None,
                            &mut sc.recon_hcr,
                            16,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        if has_alpha {
                            decode_plane(
                                &raw,
                                &mut pos,
                                None,
                                &mut sc.recon_ha,
                                32,
                                luma_bx,
                                luma_by,
                                &luma_q,
                            )?;
                        }
                        ycbcr420_half_to_bgra_tile(
                            &sc.recon_hy,
                            &sc.recon_hcb,
                            &sc.recon_hcr,
                            if has_alpha { Some(&sc.recon_ha) } else { None },
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    MODE_DCT_HALF_INTER => {
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let hw = (tw as usize).div_ceil(2);
                        let hh = (th as usize).div_ceil(2);
                        let luma_bx = hw.div_ceil(8);
                        let luma_by = hh.div_ceil(8);
                        let chroma_bx = hw.div_ceil(2).div_ceil(8);
                        let chroma_by = hh.div_ceil(2).div_ceil(8);
                        let (pred_buf, px0, py0): (&[u8], u32, u32) = if use_mv {
                            let (sx, sy) = mv_src(x0, y0, tw, th)?;
                            (&self.prev_bgra, sx, sy)
                        } else if use_local_mv {
                            let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                            (&self.prev_bgra, sx_h >> 1, sy_h >> 1)
                        } else {
                            (&*bgra_mut, x0, y0)
                        };
                        bgra_tile_to_ycbcr420_half(
                            pred_buf,
                            width,
                            px0,
                            py0,
                            tw,
                            th,
                            &mut sc.ref_hy,
                            &mut sc.ref_hcb,
                            &mut sc.ref_hcr,
                        );
                        if has_alpha {
                            bgra_tile_to_alpha_half(
                                pred_buf,
                                width,
                                px0,
                                py0,
                                tw,
                                th,
                                &mut sc.ref_ha,
                            );
                        }
                        decode_plane(
                            &raw,
                            &mut pos,
                            Some(&sc.ref_hy),
                            &mut sc.recon_hy,
                            32,
                            luma_bx,
                            luma_by,
                            &luma_q,
                        )?;
                        decode_plane(
                            &raw,
                            &mut pos,
                            Some(&sc.ref_hcb),
                            &mut sc.recon_hcb,
                            16,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        decode_plane(
                            &raw,
                            &mut pos,
                            Some(&sc.ref_hcr),
                            &mut sc.recon_hcr,
                            16,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        if has_alpha {
                            decode_plane(
                                &raw,
                                &mut pos,
                                Some(&sc.ref_ha),
                                &mut sc.recon_ha,
                                32,
                                luma_bx,
                                luma_by,
                                &luma_q,
                            )?;
                        }
                        ycbcr420_half_to_bgra_tile(
                            &sc.recon_hy,
                            &sc.recon_hcb,
                            &sc.recon_hcr,
                            if has_alpha { Some(&sc.recon_ha) } else { None },
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    MODE_DCT_QUARTER_INTRA if !use_mv && !use_local_mv => {
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let qw = (tw as usize).div_ceil(4);
                        let qh = (th as usize).div_ceil(4);
                        let luma_bx = qw.div_ceil(8);
                        let luma_by = qh.div_ceil(8);
                        let chroma_bx = qw.div_ceil(2).div_ceil(8);
                        let chroma_by = qh.div_ceil(2).div_ceil(8);
                        decode_plane(
                            &raw,
                            &mut pos,
                            None,
                            &mut sc.recon_qy,
                            16,
                            luma_bx,
                            luma_by,
                            &luma_q,
                        )?;
                        decode_plane(
                            &raw,
                            &mut pos,
                            None,
                            &mut sc.recon_qcb,
                            8,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        decode_plane(
                            &raw,
                            &mut pos,
                            None,
                            &mut sc.recon_qcr,
                            8,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        if has_alpha {
                            decode_plane(
                                &raw,
                                &mut pos,
                                None,
                                &mut sc.recon_qa,
                                16,
                                luma_bx,
                                luma_by,
                                &luma_q,
                            )?;
                        }
                        ycbcr420_quarter_to_bgra_tile(
                            &sc.recon_qy,
                            &sc.recon_qcb,
                            &sc.recon_qcr,
                            if has_alpha { Some(&sc.recon_qa) } else { None },
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    MODE_DCT_QUARTER_INTER => {
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let qw = (tw as usize).div_ceil(4);
                        let qh = (th as usize).div_ceil(4);
                        let luma_bx = qw.div_ceil(8);
                        let luma_by = qh.div_ceil(8);
                        let chroma_bx = qw.div_ceil(2).div_ceil(8);
                        let chroma_by = qh.div_ceil(2).div_ceil(8);
                        let (pred_buf, px0, py0): (&[u8], u32, u32) = if use_mv {
                            let (sx, sy) = mv_src(x0, y0, tw, th)?;
                            (&self.prev_bgra, sx, sy)
                        } else if use_local_mv {
                            let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                            (&self.prev_bgra, sx_h >> 1, sy_h >> 1)
                        } else {
                            (&*bgra_mut, x0, y0)
                        };
                        bgra_tile_to_ycbcr420_quarter(
                            pred_buf,
                            width,
                            px0,
                            py0,
                            tw,
                            th,
                            &mut sc.ref_qy,
                            &mut sc.ref_qcb,
                            &mut sc.ref_qcr,
                        );
                        if has_alpha {
                            bgra_tile_to_alpha_quarter(
                                pred_buf,
                                width,
                                px0,
                                py0,
                                tw,
                                th,
                                &mut sc.ref_qa,
                            );
                        }
                        decode_plane(
                            &raw,
                            &mut pos,
                            Some(&sc.ref_qy),
                            &mut sc.recon_qy,
                            16,
                            luma_bx,
                            luma_by,
                            &luma_q,
                        )?;
                        decode_plane(
                            &raw,
                            &mut pos,
                            Some(&sc.ref_qcb),
                            &mut sc.recon_qcb,
                            8,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        decode_plane(
                            &raw,
                            &mut pos,
                            Some(&sc.ref_qcr),
                            &mut sc.recon_qcr,
                            8,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        if has_alpha {
                            decode_plane(
                                &raw,
                                &mut pos,
                                Some(&sc.ref_qa),
                                &mut sc.recon_qa,
                                16,
                                luma_bx,
                                luma_by,
                                &luma_q,
                            )?;
                        }
                        ycbcr420_quarter_to_bgra_tile(
                            &sc.recon_qy,
                            &sc.recon_qcb,
                            &sc.recon_qcr,
                            if has_alpha { Some(&sc.recon_qa) } else { None },
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    _ => bail!("unknown SmartTile mode: {mode}"),
                }
                if tw == TILE_SIZE && th == TILE_SIZE && is_cacheable_lossless_mode(mode) {
                    self.tile_cache.insert_fb(bgra_mut, width, x0, y0, false);
                }
                if let Some(lmv) = tile_decoded_lmv {
                    if tidx < frame_local_mvs.len() {
                        frame_local_mvs[tidx] = lmv;
                        any_local_mv_decoded = true;
                    }
                }
                if is_chroma_444 && (is_spectral_base || is_spectral_hf) {
                    bail!("invalid SmartTile spectral mode combined with FLAG_CHROMA_444");
                }
                let new_video_scale = if has_subblock_mask || is_chroma_444 {
                    0
                } else {
                    match base_mode {
                        MODE_DCT_INTRA | MODE_DCT_INTER => 1,
                        MODE_DCT_HALF_INTRA | MODE_DCT_HALF_INTER => 2,
                        MODE_DCT_QUARTER_INTRA | MODE_DCT_QUARTER_INTER => 4,
                        _ => 0,
                    }
                };
                let prev_video_scale = if tidx < self.tile_video_scale.len() {
                    let prev = self.tile_video_scale[tidx];
                    self.tile_video_scale[tidx] = new_video_scale;
                    prev
                } else {
                    0
                };
                if new_video_scale > 0 {
                    self.last_video_quality = quality;
                }
                if !full_damage {
                    if prev_video_scale > 0 || new_video_scale > 0 {
                        // Expand damage by 4px on each side so compositor repaints both OBMC (+/-4px)
                        // and cross-tile 64x64 deblocking (+/-3px) transitions on both sides of seams.
                        let dx0 = x0.saturating_sub(4);
                        let dy0 = y0.saturating_sub(4);
                        let dx1 = (x0 + tw + 4).min(width);
                        let dy1 = (y0 + th + 4).min(height);
                        damage.push((
                            dx0 as i32,
                            dy0 as i32,
                            (dx1 - dx0) as i32,
                            (dy1 - dy0) as i32,
                        ));
                    } else {
                        damage.push((x0 as i32, y0 as i32, tw as i32, th as i32));
                    }
                }
                if !decoded_tile_mask.is_empty() {
                    decoded_tile_mask[tidx] = true;
                }
            }
        }
        if pos != raw.len() {
            bail!(
                "SmartTile packet has {} trailing byte(s) after {} tile(s)",
                raw.len() - pos,
                num_tiles
            );
        }

        // Display-only post-filtering on non-SCC lossy video tiles:
        // 1. Cross-tile 64x64 deblocking between adjacent video tiles.
        // 2. AV1-style CDEF (Constrained Directional Enhancement Filter) to remove DCT mosquito
        //    noise along edges without blurring them.
        // Leaves `self.bgra` (the temporal reference buffer) and all lossless/SCC UI untouched.
        let any_video = self.tile_video_scale.iter().any(|&s| s > 0);
        if any_video {
            let deblock_q = if self.last_video_quality > 0 {
                self.last_video_quality
            } else {
                quality
            };
            let run_obmc = deblock_q <= 72 && any_local_mv_decoded && has_prev_snapshot;
            let run_chroma_smooth = self.tile_video_scale.iter().any(|&s| s >= 2);
            let run_deblock = has_adjacent_video_seams(&self.tile_video_scale, cols, rows);
            let run_cdef = deblock_q <= 68;
            if !run_obmc && !run_chroma_smooth && !run_deblock && !run_cdef {
                return Ok((Arc::clone(&self.bgra), damage));
            }
            let slot_idx = (0..self.display_bgra_ring.len())
                .map(|off| (self.display_ring_idx + off) % self.display_bgra_ring.len())
                .find(|&i| Arc::strong_count(&self.display_bgra_ring[i]) == 1)
                .unwrap_or(self.display_ring_idx);
            self.display_ring_idx = (slot_idx + 1) % self.display_bgra_ring.len();
            let disp = if let Some(existing) = Arc::get_mut(&mut self.display_bgra_ring[slot_idx]) {
                existing.resize(expected_len, 0);
                existing.copy_from_slice(&self.bgra);
                existing
            } else {
                self.display_bgra_ring[slot_idx] = Arc::new((*self.bgra).clone());
                Arc::get_mut(&mut self.display_bgra_ring[slot_idx]).expect("fresh Arc is unique")
            };
            if run_obmc {
                apply_obmc_video_seams(
                    disp,
                    &self.prev_bgra,
                    width as usize,
                    height as usize,
                    cols,
                    rows,
                    &self.tile_video_scale,
                    &frame_local_mvs,
                );
            }
            if run_chroma_smooth {
                smooth_scaled_chroma_video_tiles(
                    disp,
                    &self.bgra,
                    width as usize,
                    height as usize,
                    cols,
                    rows,
                    &self.tile_video_scale,
                );
            }
            if run_deblock {
                deblock_cross_tile_video_seams(
                    disp,
                    width as usize,
                    height as usize,
                    cols,
                    rows,
                    &self.tile_video_scale,
                    deblock_q,
                );
            }
            if run_cdef {
                apply_cdef_video_tiles(
                    disp,
                    width as usize,
                    height as usize,
                    cols,
                    rows,
                    &self.tile_video_scale,
                    deblock_q,
                );
            }
            Ok((Arc::clone(&self.display_bgra_ring[slot_idx]), damage))
        } else {
            Ok((Arc::clone(&self.bgra), damage))
        }
    }
}

/// Decode one tile-row band (`ty_start..ty_end`) of a `CHUNKED_MAGIC_BIT` GPU-packed packet into
/// its disjoint full-width `band_bgra` slice without touching shared decoder state.
#[allow(clippy::too_many_arguments)]
fn decode_gpu_batch_band(
    raw: &[u8],
    tile_count: usize,
    ty_start: u32,
    ty_end: u32,
    base_y0: u32,
    width: u32,
    height: u32,
    cols: usize,
    quality: u8,
    has_tile_aq: bool,
    has_prev_snapshot: bool,
    frame_mv: Option<(i16, i16)>,
    prev_bgra: &[u8],
    band_bgra: &mut [u8],
    luma_q: &[i32; 64],
    chroma_q: &[i32; 64],
    sc: &mut DctDecodeScratch,
) -> Result<Vec<(usize, u8, Option<[(i8, i8); 4]>, (i32, i32, i32, i32))>> {
    let mut pos = 0usize;
    let mut q_cache: Option<(u8, [i32; 64], [i32; 64])> = None;
    let mut out = Vec::with_capacity(tile_count);

    let mv_src = |x0: u32, y0: u32, tw: u32, th: u32| -> Result<(u32, u32)> {
        let (dx, dy) = frame_mv.context("tile uses MV without FLAG_FRAME_MV")?;
        let sx = x0 as i32 - dx as i32;
        let sy = y0 as i32 - dy as i32;
        if sx < 0 || sy < 0 || (sx as u32) + tw > width || (sy as u32) + th > height {
            bail!("SmartTile MV ({dx}, {dy}) out of bounds at ({x0}, {y0})");
        }
        Ok((sx as u32, sy as u32))
    };

    for _ in 0..tile_count {
        if pos + 5 > raw.len() {
            bail!("unexpected EOF reading chunked SmartTile tile header");
        }
        let tx = u16::from_le_bytes([raw[pos], raw[pos + 1]]) as u32;
        let ty = u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]) as u32;
        let mode = raw[pos + 4];
        pos += 5;

        if ty < ty_start || ty >= ty_end {
            bail!("chunked SmartTile ({tx}, {ty}) outside band rows {ty_start}..{ty_end}");
        }
        let x0 = tx * TILE_SIZE;
        let y0 = ty * TILE_SIZE;
        if x0 >= width || y0 >= height {
            bail!("SmartTile out of bounds: ({tx}, {ty}) for {width}x{height}");
        }
        let local_y0 = y0 - base_y0;
        let tw = (width - x0).min(TILE_SIZE);
        let th = (height - y0).min(TILE_SIZE);
        let tidx = (ty as usize) * cols + (tx as usize);

        let has_alpha = (mode & MODE_FLAG_ALPHA) != 0;
        let use_mv = (mode & MODE_FLAG_MV) != 0;
        let bit5 = (mode & MODE_FLAG_LOCAL_MV) != 0;
        let bit4 = (mode & MODE_FLAG_SUBBLOCK_MASK) != 0;
        let base_mode = mode & 0x0F;
        if has_alpha || bit4 {
            bail!("unsupported flag in chunked GPU batch tile mode: {mode:#x}");
        }
        let is_intra_spectral_capable = matches!(base_mode, MODE_DCT_INTRA | MODE_DCT_SCC_INTRA);
        if is_intra_spectral_capable && bit5 {
            bail!("unsupported spectral HF flag in chunked GPU batch tile mode: {mode:#x}");
        }
        let use_local_mv = !is_intra_spectral_capable && bit5;
        if use_mv && use_local_mv {
            bail!("invalid SmartTile mode with both MV and LOCAL_MV flags: {mode}");
        }

        let mut tile_decoded_lmv: Option<[(i8, i8); 4]> = None;
        let mut read_local_mv_hpel_src = |pos: &mut usize| -> Result<(u32, u32)> {
            if !has_prev_snapshot {
                bail!("tile uses LOCAL_MV without FLAG_PREV_REF");
            }
            if *pos + 2 > raw.len() {
                bail!("unexpected EOF reading SmartTile local MV");
            }
            let dx_h_i8 = raw[*pos] as i8;
            let dy_h_i8 = raw[*pos + 1] as i8;
            let dx_h = dx_h_i8 as i32;
            let dy_h = dy_h_i8 as i32;
            *pos += 2;
            let sx_h = (x0 as i32) * 2 - dx_h;
            let sy_h = (y0 as i32) * 2 - dy_h;
            if sx_h < 0 || sy_h < 0 {
                bail!("SmartTile local MV ({dx_h}, {dy_h}) out of bounds at ({x0}, {y0})");
            }
            let sx = (sx_h as u32) >> 1;
            let sy = (sy_h as u32) >> 1;
            if sx + tw > width || sy + th > height {
                bail!("SmartTile local MV ({dx_h}, {dy_h}) out of bounds at ({x0}, {y0})");
            }
            tile_decoded_lmv = Some([(dx_h_i8, dy_h_i8); 4]);
            Ok((sx_h as u32, sy_h as u32))
        };

        let read_tile_q =
            |pos: &mut usize, q_cache: &mut Option<(u8, [i32; 64], [i32; 64])>| -> Result<u8> {
                if has_tile_aq {
                    if *pos >= raw.len() {
                        bail!("unexpected EOF reading AQ delta_q");
                    }
                    let dq = raw[*pos] as i8;
                    *pos += 1;
                    let tq = (quality as i32 + dq as i32).clamp(20, 95) as u8;
                    if tq != quality && !matches!(q_cache, Some((q, _, _)) if *q == tq) {
                        *q_cache = Some((
                            tq,
                            build_quant_table(&BASE_LUMA_QUANT, tq),
                            build_quant_table(&BASE_CHROMA_QUANT, tq),
                        ));
                    }
                    Ok(tq)
                } else {
                    Ok(quality)
                }
            };

        match base_mode {
            MODE_MV_SKIP if !use_mv && !use_local_mv => {
                let (sx, sy) = mv_src(x0, y0, tw, th)?;
                copy_tile_from_prev(prev_bgra, band_bgra, width, sx, sy, x0, local_y0, tw, th);
            }
            MODE_DCT_SCC_INTRA if !use_mv && !use_local_mv => {
                if pos + 2 > raw.len() {
                    bail!("unexpected EOF reading MODE_DCT_SCC_INTRA CfL weights");
                }
                let alpha_cb = raw[pos] as i8;
                let alpha_cr = raw[pos + 1] as i8;
                pos += 2;
                let luma_bx = (tw as usize).div_ceil(8);
                let luma_by = (th as usize).div_ceil(8);
                let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                decode_plane_ext(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_y,
                    64,
                    luma_bx,
                    luma_by,
                    luma_q,
                    false,
                )?;
                decode_plane_ext(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_cb,
                    32,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    false,
                )?;
                decode_plane_ext(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_cr,
                    32,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    false,
                )?;
                ycbcr420_cfl_to_bgra_tile(
                    &sc.recon_y,
                    &sc.recon_cb,
                    &sc.recon_cr,
                    None,
                    alpha_cb,
                    alpha_cr,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            MODE_DCT_SCC_INTER => {
                let luma_bx = (tw as usize).div_ceil(8);
                let luma_by = (th as usize).div_ceil(8);
                let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                let (pred_buf, px0_hpel, py0_hpel): (&[u8], u32, u32) = if use_mv {
                    let (sx, sy) = mv_src(x0, y0, tw, th)?;
                    (prev_bgra, sx * 2, sy * 2)
                } else if use_local_mv {
                    let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                    (prev_bgra, sx_h, sy_h)
                } else {
                    (&*band_bgra, x0 * 2, local_y0 * 2)
                };
                if pos + 2 > raw.len() {
                    bail!("unexpected EOF reading MODE_DCT_SCC_INTER CfL weights");
                }
                let alpha_cb = raw[pos] as i8;
                let alpha_cr = raw[pos + 1] as i8;
                pos += 2;
                bgra_tile_to_ycbcr420_hpel(
                    pred_buf,
                    width,
                    px0_hpel,
                    py0_hpel,
                    tw,
                    th,
                    &mut sc.ref_y,
                    &mut sc.ref_cb,
                    &mut sc.ref_cr,
                );
                decode_plane_ext(
                    raw,
                    &mut pos,
                    Some(&sc.ref_y),
                    &mut sc.recon_y,
                    64,
                    luma_bx,
                    luma_by,
                    luma_q,
                    false,
                )?;
                decode_plane_ext(
                    raw,
                    &mut pos,
                    Some(&sc.ref_cb),
                    &mut sc.recon_cb,
                    32,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    false,
                )?;
                decode_plane_ext(
                    raw,
                    &mut pos,
                    Some(&sc.ref_cr),
                    &mut sc.recon_cr,
                    32,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    false,
                )?;
                ycbcr420_cfl_to_bgra_tile(
                    &sc.recon_y,
                    &sc.recon_cb,
                    &sc.recon_cr,
                    None,
                    alpha_cb,
                    alpha_cr,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            MODE_DCT_INTRA if !use_mv && !use_local_mv => {
                let tile_q = read_tile_q(&mut pos, &mut q_cache)?;
                let (tile_lq, tile_cq) = if tile_q == quality {
                    (luma_q, chroma_q)
                } else {
                    let (_, ref lq, ref cq) = q_cache.as_ref().unwrap();
                    (lq, cq)
                };
                let luma_bx = (tw as usize).div_ceil(8);
                let luma_by = (th as usize).div_ceil(8);
                let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_y,
                    64,
                    luma_bx,
                    luma_by,
                    tile_lq,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_cb,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_cr,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                )?;
                ycbcr420_to_bgra_tile(
                    &sc.recon_y,
                    &sc.recon_cb,
                    &sc.recon_cr,
                    None,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            MODE_DCT_INTER => {
                let luma_bx = (tw as usize).div_ceil(8);
                let luma_by = (th as usize).div_ceil(8);
                let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                let mut quad_mvs: Option<[(i8, i8); 4]> = None;
                let (pred_buf, px0_hpel, py0_hpel): (&[u8], u32, u32) = if use_mv {
                    let (sx, sy) = mv_src(x0, y0, tw, th)?;
                    (prev_bgra, sx * 2, sy * 2)
                } else if use_local_mv {
                    if !has_prev_snapshot {
                        bail!("tile uses LOCAL_MV without FLAG_PREV_REF");
                    }
                    if pos < raw.len() && (raw[pos] as i8) == SUBTILE_MV_SENTINEL {
                        if tw != TILE_SIZE || th != TILE_SIZE {
                            bail!("invalid 32x32 sub-tile MV on non-64x64 tile");
                        }
                        if pos + 9 > raw.len() {
                            bail!("unexpected EOF reading 32x32 sub-tile MVs");
                        }
                        pos += 1;
                        let mut qm = [(0i8, 0i8); 4];
                        for (q_idx, slot) in qm.iter_mut().enumerate() {
                            let dx_h = raw[pos] as i8;
                            let dy_h = raw[pos + 1] as i8;
                            pos += 2;
                            let qx = ((q_idx & 1) * 32) as i32;
                            let qy = ((q_idx >> 1) * 32) as i32;
                            let sx_h = (x0 as i32 + qx) * 2 - dx_h as i32;
                            let sy_h = (y0 as i32 + qy) * 2 - dy_h as i32;
                            if sx_h < 0 || sy_h < 0 {
                                bail!("32x32 sub-tile MV out of bounds (negative)");
                            }
                            let sx_max = ((sx_h as u32) >> 1) + 32 + ((sx_h as u32) & 1);
                            let sy_max = ((sy_h as u32) >> 1) + 32 + ((sy_h as u32) & 1);
                            if sx_max > width || sy_max > height {
                                bail!("32x32 sub-tile MV out of bounds");
                            }
                            *slot = (dx_h, dy_h);
                        }
                        tile_decoded_lmv = Some(qm);
                        quad_mvs = Some(qm);
                        (prev_bgra, x0 * 2, y0 * 2)
                    } else {
                        let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                        (prev_bgra, sx_h, sy_h)
                    }
                } else {
                    (&*band_bgra, x0 * 2, local_y0 * 2)
                };
                let tile_q = read_tile_q(&mut pos, &mut q_cache)?;
                let (tile_lq, tile_cq) = if tile_q == quality {
                    (luma_q, chroma_q)
                } else {
                    let (_, ref lq, ref cq) = q_cache.as_ref().unwrap();
                    (lq, cq)
                };
                if let Some(qm) = quad_mvs {
                    bgra_tile_to_ycbcr420_quad_mvs(
                        pred_buf,
                        width,
                        x0,
                        y0,
                        qm,
                        &mut sc.ref_y,
                        &mut sc.ref_cb,
                        &mut sc.ref_cr,
                    );
                } else {
                    bgra_tile_to_ycbcr420_hpel(
                        pred_buf,
                        width,
                        px0_hpel,
                        py0_hpel,
                        tw,
                        th,
                        &mut sc.ref_y,
                        &mut sc.ref_cb,
                        &mut sc.ref_cr,
                    );
                }
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_y),
                    &mut sc.recon_y,
                    64,
                    luma_bx,
                    luma_by,
                    tile_lq,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_cb),
                    &mut sc.recon_cb,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_cr),
                    &mut sc.recon_cr,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                )?;
                ycbcr420_to_bgra_tile(
                    &sc.recon_y,
                    &sc.recon_cb,
                    &sc.recon_cr,
                    None,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            MODE_DCT_HALF_INTRA if !use_mv && !use_local_mv => {
                let hw = (tw as usize).div_ceil(2);
                let hh = (th as usize).div_ceil(2);
                let luma_bx = hw.div_ceil(8);
                let luma_by = hh.div_ceil(8);
                let chroma_bx = hw.div_ceil(2).div_ceil(8);
                let chroma_by = hh.div_ceil(2).div_ceil(8);
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_hy,
                    32,
                    luma_bx,
                    luma_by,
                    luma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_hcb,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_hcr,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                ycbcr420_half_to_bgra_tile(
                    &sc.recon_hy,
                    &sc.recon_hcb,
                    &sc.recon_hcr,
                    None,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            MODE_DCT_HALF_INTER => {
                let hw = (tw as usize).div_ceil(2);
                let hh = (th as usize).div_ceil(2);
                let luma_bx = hw.div_ceil(8);
                let luma_by = hh.div_ceil(8);
                let chroma_bx = hw.div_ceil(2).div_ceil(8);
                let chroma_by = hh.div_ceil(2).div_ceil(8);
                let (pred_buf, px0, py0): (&[u8], u32, u32) = if use_mv {
                    let (sx, sy) = mv_src(x0, y0, tw, th)?;
                    (prev_bgra, sx, sy)
                } else if use_local_mv {
                    let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                    (prev_bgra, sx_h >> 1, sy_h >> 1)
                } else {
                    (&*band_bgra, x0, local_y0)
                };
                bgra_tile_to_ycbcr420_half(
                    pred_buf,
                    width,
                    px0,
                    py0,
                    tw,
                    th,
                    &mut sc.ref_hy,
                    &mut sc.ref_hcb,
                    &mut sc.ref_hcr,
                );
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_hy),
                    &mut sc.recon_hy,
                    32,
                    luma_bx,
                    luma_by,
                    luma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_hcb),
                    &mut sc.recon_hcb,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_hcr),
                    &mut sc.recon_hcr,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                ycbcr420_half_to_bgra_tile(
                    &sc.recon_hy,
                    &sc.recon_hcb,
                    &sc.recon_hcr,
                    None,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            MODE_DCT_QUARTER_INTRA if !use_mv && !use_local_mv => {
                let qw = (tw as usize).div_ceil(4);
                let qh = (th as usize).div_ceil(4);
                let luma_bx = qw.div_ceil(8);
                let luma_by = qh.div_ceil(8);
                let chroma_bx = qw.div_ceil(2).div_ceil(8);
                let chroma_by = qh.div_ceil(2).div_ceil(8);
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_qy,
                    16,
                    luma_bx,
                    luma_by,
                    luma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_qcb,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_qcr,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                ycbcr420_quarter_to_bgra_tile(
                    &sc.recon_qy,
                    &sc.recon_qcb,
                    &sc.recon_qcr,
                    None,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            MODE_DCT_QUARTER_INTER => {
                let qw = (tw as usize).div_ceil(4);
                let qh = (th as usize).div_ceil(4);
                let luma_bx = qw.div_ceil(8);
                let luma_by = qh.div_ceil(8);
                let chroma_bx = qw.div_ceil(2).div_ceil(8);
                let chroma_by = qh.div_ceil(2).div_ceil(8);
                let (pred_buf, px0, py0): (&[u8], u32, u32) = if use_mv {
                    let (sx, sy) = mv_src(x0, y0, tw, th)?;
                    (prev_bgra, sx, sy)
                } else if use_local_mv {
                    let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                    (prev_bgra, sx_h >> 1, sy_h >> 1)
                } else {
                    (&*band_bgra, x0, local_y0)
                };
                bgra_tile_to_ycbcr420_quarter(
                    pred_buf,
                    width,
                    px0,
                    py0,
                    tw,
                    th,
                    &mut sc.ref_qy,
                    &mut sc.ref_qcb,
                    &mut sc.ref_qcr,
                );
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_qy),
                    &mut sc.recon_qy,
                    16,
                    luma_bx,
                    luma_by,
                    luma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_qcb),
                    &mut sc.recon_qcb,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_qcr),
                    &mut sc.recon_qcr,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                ycbcr420_quarter_to_bgra_tile(
                    &sc.recon_qy,
                    &sc.recon_qcb,
                    &sc.recon_qcr,
                    None,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            _ => bail!("unsupported mode in chunked GPU batch tile: {mode:#x}"),
        }

        let new_video_scale = match base_mode {
            MODE_DCT_INTRA | MODE_DCT_INTER => 1,
            MODE_DCT_HALF_INTRA | MODE_DCT_HALF_INTER => 2,
            MODE_DCT_QUARTER_INTRA | MODE_DCT_QUARTER_INTER => 4,
            _ => 0,
        };
        out.push((
            tidx,
            new_video_scale,
            tile_decoded_lmv,
            (x0 as i32, y0 as i32, tw as i32, th as i32),
        ));
    }

    if pos != raw.len() {
        bail!(
            "chunked SmartTile band has {} trailing byte(s) after {} tile(s)",
            raw.len() - pos,
            tile_count
        );
    }
    Ok(out)
}

/// Returns `true` if any two horizontally or vertically adjacent tiles are both non-SCC video DCT.
fn has_adjacent_video_seams(tile_video_scale: &[u8], cols: usize, rows: usize) -> bool {
    if tile_video_scale.len() != cols * rows {
        return false;
    }
    for ty in 0..rows {
        let row = ty * cols;
        for tx in 0..cols {
            let s = tile_video_scale[row + tx];
            if s == 0 {
                continue;
            }
            if (tx + 1 < cols && tile_video_scale[row + tx + 1] > 0)
                || (ty + 1 < rows && tile_video_scale[row + cols + tx] > 0)
            {
                return true;
            }
        }
    }
    false
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn deblock_seam_6tap(
    bgra: &mut [u8],
    p2_o: usize,
    p1_o: usize,
    p0_o: usize,
    q0_o: usize,
    q1_o: usize,
    q2_o: usize,
    thresh: i32,
    max_d: i32,
    wide: bool,
) {
    // Preserve premultiplied-alpha invariant (`RGB <= A`): skip spans containing translucent pixels.
    if (bgra[p1_o + 3] & bgra[p0_o + 3] & bgra[q0_o + 3] & bgra[q1_o + 3]) != 255 {
        return;
    }
    let wide = wide && (bgra[p2_o + 3] & bgra[q2_o + 3]) == 255;
    let flat_thresh = ((thresh * 3) >> 2).max(16);
    for c in 0..3 {
        let p1 = bgra[p1_o + c] as i32;
        let p0 = bgra[p0_o + c] as i32;
        let q0 = bgra[q0_o + c] as i32;
        let q1 = bgra[q1_o + c] as i32;
        let d_seam = (q0 - p0).abs();
        if d_seam == 0 || d_seam >= thresh || (p1 - p0).abs() >= thresh || (q1 - q0).abs() >= thresh
        {
            continue;
        }
        if wide {
            let p2 = bgra[p2_o + c] as i32;
            let q2 = bgra[q2_o + c] as i32;
            if (p1 - p0).abs() <= flat_thresh
                && (p2 - p0).abs() <= flat_thresh
                && (q1 - q0).abs() <= flat_thresh
                && (q2 - q0).abs() <= flat_thresh
            {
                // AV1-style wide 6-tap flat-region filter: eliminates Half/Quarter-Res clamped
                // border cliffs while remaining invariant on true linear gradients.
                let np0 = (2 * p1 + 3 * p0 + 3 * q0 + 4) >> 3;
                let nq0 = (3 * p0 + 3 * q0 + 2 * q1 + 4) >> 3;
                let np1 = (3 * p2 + 3 * p1 + p0 + q0 + 4) >> 3;
                let nq1 = (p0 + q0 + 3 * q1 + 3 * q2 + 4) >> 3;
                let np2 = (6 * p2 + p1 + q0 + 4) >> 3;
                let nq2 = (p0 + q1 + 6 * q2 + 4) >> 3;
                bgra[p0_o + c] = np0.clamp(0, 255) as u8;
                bgra[q0_o + c] = nq0.clamp(0, 255) as u8;
                bgra[p1_o + c] = np1.clamp(0, 255) as u8;
                bgra[q1_o + c] = nq1.clamp(0, 255) as u8;
                bgra[p2_o + c] = np2.clamp(0, 255) as u8;
                bgra[q2_o + c] = nq2.clamp(0, 255) as u8;
                continue;
            }
        }
        let delta = (((q0 - p0) * 3 + (p1 - q1) + 4) >> 3).clamp(-max_d, max_d);
        if delta == 0 {
            continue;
        }
        bgra[p0_o + c] = (p0 + delta).clamp(0, 255) as u8;
        bgra[q0_o + c] = (q0 - delta).clamp(0, 255) as u8;
        bgra[p1_o + c] = (p1 + (delta >> 1)).clamp(0, 255) as u8;
        bgra[q1_o + c] = (q1 - (delta >> 1)).clamp(0, 255) as u8;
    }
}

/// Display-only bilinear chroma upsampling smoother for Half-Res (`scale=2`, 4x4 chroma blocks)
/// and Quarter-Res (`scale=4`, 8x8 chroma blocks) video tiles. Reads unmodified block-center
/// `(Co, Cg)` chroma from `ref_bgra` (never mutating it) and writes smoothly interpolated
/// `(Co, Cg)` back into `disp` while keeping every pixel's exact luma `Y` and alpha untouched.
/// Eliminates the 4x4 / 8x8 nearest-neighbor red/green staircase on colored edges and gradients
/// with zero wire-format or encoder/decoder reference changes.
#[allow(clippy::too_many_arguments)]
fn smooth_scaled_chroma_band(
    disp: &mut [u8],
    ref_bgra: &[u8],
    w: usize,
    h: usize,
    cols: usize,
    ty_start: usize,
    ty_end: usize,
    base_y0: usize,
    tile_video_scale: &[u8],
) {
    let stride = w * 4;
    const W8: [i32; 8] = [7, 5, 3, 1, 1, 3, 5, 7];

    #[inline(always)]
    fn sample_cocg(buf: &[u8], off: usize) -> (i32, i32) {
        let b = buf[off] as i32;
        let g = buf[off + 1] as i32;
        let r = buf[off + 2] as i32;
        let co = r - b;
        let cg = g - (b + (co >> 1));
        (co, cg)
    }

    #[inline(always)]
    fn write_cocg_keep_y(disp: &mut [u8], off: usize, new_co: i32, new_cg: i32) {
        let b = disp[off] as i32;
        let g = disp[off + 1] as i32;
        let r = disp[off + 2] as i32;
        let co_cur = r - b;
        let tmp_cur = b + (co_cur >> 1);
        let cg_cur = g - tmp_cur;
        let y = tmp_cur + (cg_cur >> 1);
        let tmp_new = y - (new_cg >> 1);
        let ng = (tmp_new + new_cg).clamp(0, 255) as u8;
        let nb = (tmp_new - (new_co >> 1)).clamp(0, 255) as u8;
        let nr = (nb as i32 + new_co).clamp(0, 255) as u8;
        disp[off] = nb;
        disp[off + 1] = ng;
        disp[off + 2] = nr;
    }

    // 16 + 2 halo max along each axis for a 64x64 tile at bs=4.
    let mut co_grid = [0i32; 18 * 18];
    let mut cg_grid = [0i32; 18 * 18];
    let mut valid_grid = [false; 18 * 18];

    for ty in ty_start..ty_end {
        let y0 = ty * TILE_SIZE as usize;
        let local_y0 = y0 - base_y0;
        let th = (h - y0).min(TILE_SIZE as usize);
        for tx in 0..cols {
            let scale = tile_video_scale[ty * cols + tx];
            if scale < 2 {
                continue;
            }
            let bs = if scale == 2 { 4usize } else { 8usize };
            let x0 = tx * TILE_SIZE as usize;
            let tw = (w - x0).min(TILE_SIZE as usize);
            let nbx = tw.div_ceil(bs);
            let nby = th.div_ceil(bs);
            let gw = nbx + 2;
            let half_bs = bs / 2;

            // Sample block centers (plus 1-block halo when neighbor is also a video tile).
            let mut any_invalid_inner = false;
            for gy in 0..(nby + 2) {
                let sy_raw = y0 as isize + (gy as isize - 1) * bs as isize + half_bs as isize;
                if sy_raw < 0 || sy_raw >= h as isize {
                    for gx in 0..gw {
                        valid_grid[gy * gw + gx] = false;
                    }
                    continue;
                }
                let sy = sy_raw as usize;
                let nty = sy / TILE_SIZE as usize;
                let row_off = sy * stride;
                let is_inner_y = gy >= 1 && gy <= nby;
                for gx in 0..gw {
                    let sx_raw = x0 as isize + (gx as isize - 1) * bs as isize + half_bs as isize;
                    let idx = gy * gw + gx;
                    if sx_raw < 0 || sx_raw >= w as isize {
                        valid_grid[idx] = false;
                        if is_inner_y && gx >= 1 && gx <= nbx {
                            any_invalid_inner = true;
                        }
                        continue;
                    }
                    let sx = sx_raw as usize;
                    let ntx = sx / TILE_SIZE as usize;
                    let off = row_off + sx * 4;
                    if tile_video_scale[nty * cols + ntx] == 0 || ref_bgra[off + 3] < 255 {
                        valid_grid[idx] = false;
                        if is_inner_y && gx >= 1 && gx <= nbx {
                            any_invalid_inner = true;
                        }
                        continue;
                    }
                    let (co, cg) = sample_cocg(ref_bgra, off);
                    co_grid[idx] = co;
                    cg_grid[idx] = cg;
                    valid_grid[idx] = true;
                }
            }
            if any_invalid_inner {
                // Skip rare translucent/edge tiles with invalid interior block centers.
                continue;
            }
            // Clamp invalid border halo slots to the nearest interior sample so the pixel loop
            // runs completely branch-free.
            for gx in 1..=nbx {
                if !valid_grid[gx] {
                    co_grid[gx] = co_grid[gw + gx];
                    cg_grid[gx] = cg_grid[gw + gx];
                }
                let bot = (nby + 1) * gw + gx;
                if !valid_grid[bot] {
                    co_grid[bot] = co_grid[nby * gw + gx];
                    cg_grid[bot] = cg_grid[nby * gw + gx];
                }
            }
            for gy in 1..=nby {
                let left = gy * gw;
                if !valid_grid[left] {
                    co_grid[left] = co_grid[left + 1];
                    cg_grid[left] = cg_grid[left + 1];
                }
                let right = left + nbx + 1;
                if !valid_grid[right] {
                    co_grid[right] = co_grid[right - 1];
                    cg_grid[right] = cg_grid[right - 1];
                }
            }
            // Corners
            for (cy, cx, ny, nx) in [
                (0usize, 0usize, 1usize, 1usize),
                (0, nbx + 1, 1, nbx),
                (nby + 1, 0, nby, 1),
                (nby + 1, nbx + 1, nby, nbx),
            ] {
                let ci = cy * gw + cx;
                if !valid_grid[ci] {
                    let ni = ny * gw + nx;
                    co_grid[ci] = co_grid[ni];
                    cg_grid[ci] = cg_grid[ni];
                }
            }

            if bs == 4 && tw == 64 && th == 64 {
                // Fast branch-free path for full 64x64 Half-Res video tiles (16x16 chroma blocks).
                for by in 0..16usize {
                    let gy = by + 1;
                    let row_c = gy * 18;
                    let py0 = local_y0 + by * 4;
                    for bx in 0..16usize {
                        let gx = bx + 1;
                        let cc_co = co_grid[row_c + gx];
                        let cc_cg = cg_grid[row_c + gx];
                        let l_co = co_grid[row_c + gx - 1];
                        let l_cg = cg_grid[row_c + gx - 1];
                        let r_co = co_grid[row_c + gx + 1];
                        let r_cg = cg_grid[row_c + gx + 1];
                        let u_co = co_grid[row_c - 18 + gx];
                        let u_cg = cg_grid[row_c - 18 + gx];
                        let d_co = co_grid[row_c + 18 + gx];
                        let d_cg = cg_grid[row_c + 18 + gx];
                        let ul_co = co_grid[row_c - 18 + gx - 1];
                        let ul_cg = cg_grid[row_c - 18 + gx - 1];
                        let ur_co = co_grid[row_c - 18 + gx + 1];
                        let ur_cg = cg_grid[row_c - 18 + gx + 1];
                        let dl_co = co_grid[row_c + 18 + gx - 1];
                        let dl_cg = cg_grid[row_c + 18 + gx - 1];
                        let dr_co = co_grid[row_c + 18 + gx + 1];
                        let dr_cg = cg_grid[row_c + 18 + gx + 1];
                        if cc_co == l_co
                            && cc_co == r_co
                            && cc_co == u_co
                            && cc_co == d_co
                            && cc_co == ul_co
                            && cc_co == ur_co
                            && cc_co == dl_co
                            && cc_co == dr_co
                            && cc_cg == l_cg
                            && cc_cg == r_cg
                            && cc_cg == u_cg
                            && cc_cg == d_cg
                            && cc_cg == ul_cg
                            && cc_cg == ur_cg
                            && cc_cg == dl_cg
                            && cc_cg == dr_cg
                        {
                            continue;
                        }

                        // Horizontally interpolated rows for self, up, down (`>> 3`).
                        let hc_co = [
                            (cc_co * 5 + l_co * 3 + 4) >> 3,
                            (cc_co * 7 + l_co + 4) >> 3,
                            (cc_co * 7 + r_co + 4) >> 3,
                            (cc_co * 5 + r_co * 3 + 4) >> 3,
                        ];
                        let hc_cg = [
                            (cc_cg * 5 + l_cg * 3 + 4) >> 3,
                            (cc_cg * 7 + l_cg + 4) >> 3,
                            (cc_cg * 7 + r_cg + 4) >> 3,
                            (cc_cg * 5 + r_cg * 3 + 4) >> 3,
                        ];
                        let hu_co = [
                            (u_co * 5 + ul_co * 3 + 4) >> 3,
                            (u_co * 7 + ul_co + 4) >> 3,
                            (u_co * 7 + ur_co + 4) >> 3,
                            (u_co * 5 + ur_co * 3 + 4) >> 3,
                        ];
                        let hu_cg = [
                            (u_cg * 5 + ul_cg * 3 + 4) >> 3,
                            (u_cg * 7 + ul_cg + 4) >> 3,
                            (u_cg * 7 + ur_cg + 4) >> 3,
                            (u_cg * 5 + ur_cg * 3 + 4) >> 3,
                        ];
                        let hd_co = [
                            (d_co * 5 + dl_co * 3 + 4) >> 3,
                            (d_co * 7 + dl_co + 4) >> 3,
                            (d_co * 7 + dr_co + 4) >> 3,
                            (d_co * 5 + dr_co * 3 + 4) >> 3,
                        ];
                        let hd_cg = [
                            (d_cg * 5 + dl_cg * 3 + 4) >> 3,
                            (d_cg * 7 + dl_cg + 4) >> 3,
                            (d_cg * 7 + dr_cg + 4) >> 3,
                            (d_cg * 5 + dr_cg * 3 + 4) >> 3,
                        ];

                        let px0 = x0 + bx * 4;
                        for (iy, wy_own, wy_n, nb_co, nb_cg) in [
                            (0usize, 5, 3, &hu_co, &hu_cg),
                            (1, 7, 1, &hu_co, &hu_cg),
                            (2, 7, 1, &hd_co, &hd_cg),
                            (3, 5, 3, &hd_co, &hd_cg),
                        ] {
                            let row_base = (py0 + iy) * stride + px0 * 4;
                            for ix in 0..4usize {
                                let d_off = row_base + ix * 4;
                                if disp[d_off + 3] < 255 {
                                    continue;
                                }
                                let nco = (hc_co[ix] * wy_own + nb_co[ix] * wy_n + 4) >> 3;
                                let ncg = (hc_cg[ix] * wy_own + nb_cg[ix] * wy_n + 4) >> 3;
                                write_cocg_keep_y(disp, d_off, nco, ncg);
                            }
                        }
                    }
                }
                continue;
            }

            // General path for edge tiles or Quarter-Res (bs=8).
            let w_shift = if bs == 4 { 3 } else { 4 };
            let w_sum = 1i32 << w_shift;
            let round_s = w_sum >> 1;
            const W4: [i32; 4] = [3, 1, 1, 3];
            for py in 0..th {
                let by = py / bs;
                let iy = py & (bs - 1);
                let gy = by + 1;
                let dny: isize = if iy < half_bs { -1 } else { 1 };
                let wy = if bs == 4 { W4[iy] } else { W8[iy] };
                let wy0 = w_sum - wy;
                let row_off = (local_y0 + py) * stride + x0 * 4;
                let gy_n = (gy as isize + dny) as usize;
                let row_c = gy * gw;
                let row_n = gy_n * gw;
                for px in 0..tw {
                    let d_off = row_off + px * 4;
                    if disp[d_off + 3] < 255 {
                        continue;
                    }
                    let bx = px / bs;
                    let ix = px & (bs - 1);
                    let gx = bx + 1;
                    let dnx: isize = if ix < half_bs { -1 } else { 1 };
                    let gx_n = (gx as isize + dnx) as usize;
                    let wx = if bs == 4 { W4[ix] } else { W8[ix] };
                    let wx0 = w_sum - wx;
                    let idx_cc = row_c + gx;
                    let idx_x = row_c + gx_n;
                    let idx_y = row_n + gx;
                    let idx_xy = row_n + gx_n;
                    let top_co = (co_grid[idx_cc] * wx0 + co_grid[idx_x] * wx + round_s) >> w_shift;
                    let bot_co = (co_grid[idx_y] * wx0 + co_grid[idx_xy] * wx + round_s) >> w_shift;
                    let new_co = (top_co * wy0 + bot_co * wy + round_s) >> w_shift;
                    let top_cg = (cg_grid[idx_cc] * wx0 + cg_grid[idx_x] * wx + round_s) >> w_shift;
                    let bot_cg = (cg_grid[idx_y] * wx0 + cg_grid[idx_xy] * wx + round_s) >> w_shift;
                    let new_cg = (top_cg * wy0 + bot_cg * wy + round_s) >> w_shift;
                    write_cocg_keep_y(disp, d_off, new_co, new_cg);
                }
            }
        }
    }
}

fn smooth_scaled_chroma_video_tiles(
    disp: &mut [u8],
    ref_bgra: &[u8],
    w: usize,
    h: usize,
    cols: usize,
    rows: usize,
    tile_video_scale: &[u8],
) {
    if tile_video_scale.len() != cols * rows || ref_bgra.len() != disp.len() || w == 0 || h == 0 {
        return;
    }
    let active_scaled = tile_video_scale.iter().filter(|&&s| s >= 2).count();
    let num_workers = if active_scaled >= 48 && rows >= 4 {
        rans::codec_pool_threads().clamp(1, 6)
    } else {
        1
    };
    if num_workers <= 1 {
        smooth_scaled_chroma_band(disp, ref_bgra, w, h, cols, 0, rows, 0, tile_video_scale);
        return;
    }
    let stride = w * 4;
    let ranges = rans::split_balanced(rows, num_workers);
    let mut rem: &mut [u8] = disp;
    let mut jobs = Vec::with_capacity(ranges.len());
    for (ty_start, ty_end) in ranges {
        let base_y0 = ty_start * TILE_SIZE as usize;
        let band_h = (ty_end * TILE_SIZE as usize).min(h).saturating_sub(base_y0);
        let split_at = (band_h * stride).min(rem.len());
        let (band, rest) = rem.split_at_mut(split_at);
        rem = rest;
        jobs.push(move || {
            smooth_scaled_chroma_band(
                band,
                ref_bgra,
                w,
                h,
                cols,
                ty_start,
                ty_end,
                base_y0,
                tile_video_scale,
            );
        });
    }
    rans::par_run_scoped(jobs);
}

#[allow(clippy::too_many_arguments)]
fn deblock_horizontal_seam_row(
    bgra: &mut [u8],
    w: usize,
    h: usize,
    cols: usize,
    ty: usize,
    base_y0: usize,
    tile_video_scale: &[u8],
    q_term: i32,
) {
    let stride = w * 4;
    let abs_y = ty * TILE_SIZE as usize;
    if abs_y < 3 || abs_y + 3 > h {
        return;
    }
    let y = abs_y - base_y0;
    for tx in 0..cols {
        let s_t = tile_video_scale[(ty - 1) * cols + tx];
        let s_b = tile_video_scale[ty * cols + tx];
        if s_t == 0 || s_b == 0 {
            continue;
        }
        let x0 = tx * TILE_SIZE as usize;
        let x1 = (x0 + TILE_SIZE as usize).min(w);
        let max_s = s_t.max(s_b) as i32;
        let thresh = (18 + q_term + max_s * 8).clamp(18, 68);
        let max_d = thresh / 2;
        let wide = max_s >= 2;
        for x in x0..x1 {
            let col_off = x * 4;
            deblock_seam_6tap(
                bgra,
                (y - 3) * stride + col_off,
                (y - 2) * stride + col_off,
                (y - 1) * stride + col_off,
                y * stride + col_off,
                (y + 1) * stride + col_off,
                (y + 2) * stride + col_off,
                thresh,
                max_d,
                wide,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn deblock_band(
    bgra: &mut [u8],
    w: usize,
    h: usize,
    cols: usize,
    ty_start: usize,
    ty_end: usize,
    base_y0: usize,
    tile_video_scale: &[u8],
    q_term: i32,
) {
    let stride = w * 4;
    // 1. Vertical 64x64 seams (`x = tx * 64`)
    for ty in ty_start..ty_end {
        let abs_y0 = ty * TILE_SIZE as usize;
        let y0 = abs_y0 - base_y0;
        let y1 = (abs_y0 + TILE_SIZE as usize).min(h) - base_y0;
        for tx in 1..cols {
            let s_l = tile_video_scale[ty * cols + (tx - 1)];
            let s_r = tile_video_scale[ty * cols + tx];
            if s_l == 0 || s_r == 0 {
                continue;
            }
            let x = tx * TILE_SIZE as usize;
            if x < 3 || x + 3 > w {
                continue;
            }
            let max_s = s_l.max(s_r) as i32;
            let thresh = (18 + q_term + max_s * 8).clamp(18, 68);
            let max_d = thresh / 2;
            let wide = max_s >= 2;
            for y in y0..y1 {
                let row = y * stride;
                deblock_seam_6tap(
                    bgra,
                    row + (x - 3) * 4,
                    row + (x - 2) * 4,
                    row + (x - 1) * 4,
                    row + x * 4,
                    row + (x + 1) * 4,
                    row + (x + 2) * 4,
                    thresh,
                    max_d,
                    wide,
                );
            }
        }
    }
    // 2. Horizontal 64x64 seams strictly inside this band (`ty > ty_start`).
    for ty in (ty_start + 1)..ty_end {
        deblock_horizontal_seam_row(bgra, w, h, cols, ty, base_y0, tile_video_scale, q_term);
    }
}

/// Adaptive 6-tap cross-tile deblocking filter across shared `64x64` vertical and horizontal seams
/// between adjacent non-SCC video tiles (`tile_video_scale > 0`). Smooths DC quantization steps
/// and clamped Half/Quarter-Res border seams without touching lossless or SCC UI tiles.
fn deblock_cross_tile_video_seams(
    bgra: &mut [u8],
    w: usize,
    h: usize,
    cols: usize,
    rows: usize,
    tile_video_scale: &[u8],
    quality: u8,
) {
    let q_term = (95i32 - quality as i32).max(0) / 2;
    let active_tiles = tile_video_scale.iter().filter(|&&s| s > 0).count();
    let num_workers = if active_tiles >= 64 && rows >= 6 {
        rans::codec_pool_threads().clamp(1, 6)
    } else {
        1
    };
    if num_workers <= 1 {
        deblock_band(bgra, w, h, cols, 0, rows, 0, tile_video_scale, q_term);
        return;
    }
    let stride = w * 4;
    let ranges = rans::split_balanced(rows, num_workers);
    let mut cross_seams = Vec::with_capacity(ranges.len());
    let mut rem: &mut [u8] = bgra;
    let mut jobs = Vec::with_capacity(ranges.len());
    for (ty_start, ty_end) in ranges {
        if ty_start > 0 {
            cross_seams.push(ty_start);
        }
        let base_y0 = ty_start * TILE_SIZE as usize;
        let band_h = (ty_end * TILE_SIZE as usize).min(h).saturating_sub(base_y0);
        let split_at = (band_h * stride).min(rem.len());
        let (band, rest) = rem.split_at_mut(split_at);
        rem = rest;
        jobs.push(move || {
            deblock_band(
                band,
                w,
                h,
                cols,
                ty_start,
                ty_end,
                base_y0,
                tile_video_scale,
                q_term,
            );
        });
    }
    rans::par_run_scoped(jobs);
    for ty in cross_seams {
        deblock_horizontal_seam_row(bgra, w, h, cols, ty, 0, tile_video_scale, q_term);
    }
}

/// AV1-style Overlapped Block Motion Compensation (OBMC) across shared `64x64` video tile
/// boundaries whose local motion vectors differ. Feathers a 4-pixel strip on each side of the seam
/// using the neighbor's half-pel motion prediction from `prev_bgra` (gated by a 36-level edge
/// threshold so foreground silhouettes are not ghosted), leaving `self.bgra` and UI untouched.
#[inline]
#[allow(clippy::too_many_arguments)]
fn obmc_blend_pixel(
    dst: &mut [u8],
    prev_bgra: &[u8],
    w: usize,
    h: usize,
    stride: usize,
    px: usize,
    py: usize,
    base_y0: usize,
    dx_px: i32,
    dy_px: i32,
    weight: i32,
) {
    let sx = px as i32 - dx_px;
    let sy = py as i32 - dy_px;
    if sx < 0 || sy < 0 || sx >= w as i32 || sy >= h as i32 {
        return;
    }
    let d_off = (py - base_y0) * stride + px * 4;
    if dst[d_off + 3] < 255 {
        return;
    }
    let p00 = sy as usize * stride + sx as usize * 4;
    if prev_bgra[p00 + 3] < 255 {
        return;
    }
    let pb = prev_bgra[p00] as i32;
    let pg = prev_bgra[p00 + 1] as i32;
    let pr = prev_bgra[p00 + 2] as i32;
    let db = (dst[d_off] as i32 - pb).abs();
    let dg = (dst[d_off + 1] as i32 - pg).abs();
    let dr = (dst[d_off + 2] as i32 - pr).abs();
    if db.max(dg).max(dr) >= 36 {
        return;
    }
    let w_own = 16 - weight;
    dst[d_off] = ((dst[d_off] as i32 * w_own + pb * weight + 8) >> 4) as u8;
    dst[d_off + 1] = ((dst[d_off + 1] as i32 * w_own + pg * weight + 8) >> 4) as u8;
    dst[d_off + 2] = ((dst[d_off + 2] as i32 * w_own + pr * weight + 8) >> 4) as u8;
}

#[allow(clippy::too_many_arguments)]
fn apply_obmc_horizontal_seam_row(
    bgra: &mut [u8],
    prev_bgra: &[u8],
    w: usize,
    h: usize,
    cols: usize,
    ty: usize,
    base_y0: usize,
    tile_video_scale: &[u8],
    local_mvs: &[[(i8, i8); 4]],
) {
    const WEIGHTS: [i32; 4] = [6, 4, 2, 1];
    let stride = w * 4;
    let y = ty * TILE_SIZE as usize;
    let bot_h = (h - y).min(WEIGHTS.len());
    let top_h = y.min(WEIGHTS.len());
    for tx in 0..cols {
        let t_idx = (ty - 1) * cols + tx;
        let b_idx = ty * cols + tx;
        if tile_video_scale[t_idx] == 0 || tile_video_scale[b_idx] == 0 {
            continue;
        }
        let x0 = tx * TILE_SIZE as usize;
        let x1 = (x0 + TILE_SIZE as usize).min(w);
        let x_mid = (x0 + 32).min(x1);
        for (xs, xe, slot_t, slot_b) in [(x0, x_mid, 2, 0), (x_mid, x1, 3, 1)] {
            if xs >= xe {
                continue;
            }
            let mv_t = local_mvs[t_idx][slot_t];
            let mv_b = local_mvs[b_idx][slot_b];
            if mv_t == mv_b {
                continue;
            }
            let t_dx = (mv_t.0 as i32 + 1) >> 1;
            let t_dy = (mv_t.1 as i32 + 1) >> 1;
            let b_dx = (mv_b.0 as i32 + 1) >> 1;
            let b_dy = (mv_b.1 as i32 + 1) >> 1;
            for (d, &wt) in WEIGHTS[..bot_h].iter().enumerate() {
                for x in xs..xe {
                    obmc_blend_pixel(
                        bgra,
                        prev_bgra,
                        w,
                        h,
                        stride,
                        x,
                        y + d,
                        base_y0,
                        t_dx,
                        t_dy,
                        wt,
                    );
                }
            }
            for (d, &wt) in WEIGHTS[..top_h].iter().enumerate() {
                for x in xs..xe {
                    obmc_blend_pixel(
                        bgra,
                        prev_bgra,
                        w,
                        h,
                        stride,
                        x,
                        y - 1 - d,
                        base_y0,
                        b_dx,
                        b_dy,
                        wt,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_obmc_band(
    bgra: &mut [u8],
    prev_bgra: &[u8],
    w: usize,
    h: usize,
    cols: usize,
    ty_start: usize,
    ty_end: usize,
    base_y0: usize,
    tile_video_scale: &[u8],
    local_mvs: &[[(i8, i8); 4]],
) {
    const WEIGHTS: [i32; 4] = [6, 4, 2, 1];
    let stride = w * 4;
    // 1. Vertical 64x64 seams (`x = tx * 64`): top half uses [TR vs TL], bottom half uses [BR vs BL].
    for ty in ty_start..ty_end {
        let y0 = ty * TILE_SIZE as usize;
        let y1 = (y0 + TILE_SIZE as usize).min(h);
        let y_mid = (y0 + 32).min(y1);
        for tx in 1..cols {
            let l_idx = ty * cols + (tx - 1);
            let r_idx = ty * cols + tx;
            if tile_video_scale[l_idx] == 0 || tile_video_scale[r_idx] == 0 {
                continue;
            }
            let x = tx * TILE_SIZE as usize;
            let right_w = (w - x).min(WEIGHTS.len());
            let left_w = x.min(WEIGHTS.len());
            for (ys, ye, slot_l, slot_r) in [(y0, y_mid, 1, 0), (y_mid, y1, 3, 2)] {
                if ys >= ye {
                    continue;
                }
                let mv_l = local_mvs[l_idx][slot_l];
                let mv_r = local_mvs[r_idx][slot_r];
                if mv_l == mv_r {
                    continue;
                }
                let l_dx = (mv_l.0 as i32 + 1) >> 1;
                let l_dy = (mv_l.1 as i32 + 1) >> 1;
                let r_dx = (mv_r.0 as i32 + 1) >> 1;
                let r_dy = (mv_r.1 as i32 + 1) >> 1;
                for y in ys..ye {
                    for (d, &wt) in WEIGHTS[..right_w].iter().enumerate() {
                        obmc_blend_pixel(
                            bgra,
                            prev_bgra,
                            w,
                            h,
                            stride,
                            x + d,
                            y,
                            base_y0,
                            l_dx,
                            l_dy,
                            wt,
                        );
                    }
                    for (d, &wt) in WEIGHTS[..left_w].iter().enumerate() {
                        obmc_blend_pixel(
                            bgra,
                            prev_bgra,
                            w,
                            h,
                            stride,
                            x - 1 - d,
                            y,
                            base_y0,
                            r_dx,
                            r_dy,
                            wt,
                        );
                    }
                }
            }
        }
    }

    // 2. Horizontal 64x64 seams strictly inside this band (`ty > ty_start`).
    for ty in (ty_start + 1)..ty_end {
        apply_obmc_horizontal_seam_row(
            bgra,
            prev_bgra,
            w,
            h,
            cols,
            ty,
            base_y0,
            tile_video_scale,
            local_mvs,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_obmc_video_seams(
    bgra: &mut [u8],
    prev_bgra: &[u8],
    w: usize,
    h: usize,
    cols: usize,
    rows: usize,
    tile_video_scale: &[u8],
    local_mvs: &[[(i8, i8); 4]],
) {
    if tile_video_scale.len() != cols * rows
        || local_mvs.len() != cols * rows
        || prev_bgra.len() != bgra.len()
    {
        return;
    }
    let active_tiles = tile_video_scale.iter().filter(|&&s| s > 0).count();
    let num_workers = if active_tiles >= 48 && rows >= 4 {
        rans::codec_pool_threads().clamp(1, 6)
    } else {
        1
    };
    if num_workers <= 1 {
        apply_obmc_band(
            bgra,
            prev_bgra,
            w,
            h,
            cols,
            0,
            rows,
            0,
            tile_video_scale,
            local_mvs,
        );
        return;
    }
    let stride = w * 4;
    let ranges = rans::split_balanced(rows, num_workers);
    let mut cross_seams = Vec::with_capacity(ranges.len());
    let mut rem: &mut [u8] = bgra;
    let mut jobs = Vec::with_capacity(ranges.len());
    for (ty_start, ty_end) in ranges {
        if ty_start > 0 {
            cross_seams.push(ty_start);
        }
        let base_y0 = ty_start * TILE_SIZE as usize;
        let band_h = (ty_end * TILE_SIZE as usize).min(h).saturating_sub(base_y0);
        let split_at = (band_h * stride).min(rem.len());
        let (band, rest) = rem.split_at_mut(split_at);
        rem = rest;
        jobs.push(move || {
            apply_obmc_band(
                band,
                prev_bgra,
                w,
                h,
                cols,
                ty_start,
                ty_end,
                base_y0,
                tile_video_scale,
                local_mvs,
            );
        });
    }
    rans::par_run_scoped(jobs);
    // Cross-band horizontal seams (3-5 seams total, runs serially on main thread with zero overlap).
    for ty in cross_seams {
        apply_obmc_horizontal_seam_row(
            bgra,
            prev_bgra,
            w,
            h,
            cols,
            ty,
            0,
            tile_video_scale,
            local_mvs,
        );
    }
}

/// AV1 CDEF non-linear constrain function: smooths small ringing deltas (`|diff| < threshold`)
/// while clamping large true edges back toward `0` so edges stay razor-sharp.
#[cfg(test)]
#[inline]
fn cdef_constrain(diff: i32, threshold: i32, damping: i32) -> i32 {
    if threshold <= 0 || diff == 0 {
        return 0;
    }
    let shift = (damping - (31 - (threshold as u32).leading_zeros() as i32)).max(0);
    let ad = diff.abs();
    let damp = (threshold - (ad >> shift)).max(0);
    diff.signum() * ad.min(damp)
}

/// Build a branchless lookup table for `cdef_constrain(diff, strength, damping)` over
/// `diff in -255..=255` (indexed by `(diff + 255) as usize`).
fn build_cdef_lut(strength: i32, damping: i32) -> [i16; 511] {
    let mut lut = [0i16; 511];
    let shift = if strength > 0 {
        (damping - (31 - (strength as u32).leading_zeros() as i32)).max(0)
    } else {
        0
    };
    for diff in -255..=255i32 {
        let v = if strength <= 0 || diff == 0 {
            0
        } else {
            let ad = diff.abs();
            let damp = (strength - (ad >> shift)).max(0);
            diff.signum() * ad.min(damp)
        };
        lut[(diff + 255) as usize] = v as i16;
    }
    lut
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cdef_constrain_16_avx2(
    diff: std::arch::x86_64::__m256i,
    thresh_v: std::arch::x86_64::__m256i,
    shift_v: std::arch::x86_64::__m128i,
    zero: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let ad = _mm256_abs_epi16(diff);
    let damp = _mm256_max_epi16(
        zero,
        _mm256_sub_epi16(thresh_v, _mm256_sra_epi16(ad, shift_v)),
    );
    let mag = _mm256_min_epi16(ad, damp);
    _mm256_sign_epi16(mag, diff)
}

/// Process 4 opaque BGRA pixels (`ci..ci+16`) using AVX2, bit-exact with the scalar CDEF loop.
/// Caller must ensure `ci`, `ci±poff`, `ci±soff` each have 16 readable bytes in `tile_copy`
/// and `dst` has 16 writable bytes in `bgra`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cdef_filter_4px_avx2(
    tile_copy: &[u8],
    ci: usize,
    poff: isize,
    soff: isize,
    bgra: &mut [u8],
    dst: usize,
    pri_t_v: std::arch::x86_64::__m256i,
    pri_s_v: std::arch::x86_64::__m128i,
    sec_t_v: std::arch::x86_64::__m256i,
    sec_s_v: std::arch::x86_64::__m128i,
    zero: std::arch::x86_64::__m256i,
    eight: std::arch::x86_64::__m256i,
) {
    use std::arch::x86_64::*;
    let ptr = tile_copy.as_ptr();
    let c = _mm256_cvtepu8_epi16(_mm_loadu_si128(ptr.add(ci) as *const __m128i));
    let p1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        ptr.offset(ci as isize + poff) as *const __m128i
    ));
    let p2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        ptr.offset(ci as isize - poff) as *const __m128i
    ));
    let s1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        ptr.offset(ci as isize + soff) as *const __m128i
    ));
    let s2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        ptr.offset(ci as isize - soff) as *const __m128i
    ));

    let cp1 = cdef_constrain_16_avx2(_mm256_sub_epi16(p1, c), pri_t_v, pri_s_v, zero);
    let cp2 = cdef_constrain_16_avx2(_mm256_sub_epi16(p2, c), pri_t_v, pri_s_v, zero);
    let cs1 = cdef_constrain_16_avx2(_mm256_sub_epi16(s1, c), sec_t_v, sec_s_v, zero);
    let cs2 = cdef_constrain_16_avx2(_mm256_sub_epi16(s2, c), sec_t_v, sec_s_v, zero);

    let pri_sum = _mm256_slli_epi16::<2>(_mm256_add_epi16(cp1, cp2));
    let sec_sum = _mm256_slli_epi16::<1>(_mm256_add_epi16(cs1, cs2));
    let sum = _mm256_add_epi16(pri_sum, sec_sum);
    // Match scalar rounding: `(sum + 8 - i32::from(sum < 0)) >> 4`.
    let neg = _mm256_cmpgt_epi16(zero, sum); // -1 where sum < 0, 0 otherwise
    let rounded = _mm256_add_epi16(_mm256_add_epi16(sum, eight), neg);
    let adj = _mm256_srai_epi16::<4>(rounded);
    let out16 = _mm256_add_epi16(c, adj);
    let packed = _mm_packus_epi16(
        _mm256_castsi256_si128(out16),
        _mm256_extracti128_si256::<1>(out16),
    );
    _mm_storeu_si128(bgra.as_mut_ptr().add(dst) as *mut __m128i, packed);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_cdef_band_avx2(
    bgra: &mut [u8],
    w: usize,
    h: usize,
    cols: usize,
    ty_start: usize,
    ty_end: usize,
    base_y0: usize,
    tile_video_scale: &[u8],
    base_pri: i32,
    damping: i32,
) {
    use std::arch::x86_64::*;
    const DIRS: [(isize, isize); 4] = [(1, 0), (1, 1), (0, 1), (1, -1)];
    const TILE_W: usize = 64;
    let stride = w * 4;
    let cdef_params = |strength: i32| -> (i16, i64) {
        let t = strength.max(1);
        let sh = (damping - (31 - (t as u32).leading_zeros() as i32)).max(0);
        (t as i16, sh as i64)
    };
    let (pri_t_full, pri_s_full) = cdef_params(base_pri.min(24));
    let (sec_t_full, sec_s_full) = cdef_params((base_pri.min(24) / 3).max(1));
    let pri_scaled_s = (base_pri + 4).min(24);
    let (pri_t_scaled, pri_s_scaled) = cdef_params(pri_scaled_s);
    let (sec_t_scaled, sec_s_scaled) = cdef_params((pri_scaled_s / 3).max(1));
    let pri_lut_full = build_cdef_lut(base_pri.min(24), damping);
    let sec_lut_full = build_cdef_lut((base_pri.min(24) / 3).max(1), damping);
    let pri_lut_scaled = build_cdef_lut(pri_scaled_s, damping);
    let sec_lut_scaled = build_cdef_lut((pri_scaled_s / 3).max(1), damping);
    let zero = _mm256_setzero_si256();
    let eight = _mm256_set1_epi16(8);
    let pri_tv_full = _mm256_set1_epi16(pri_t_full);
    let pri_sv_full = _mm_set_epi64x(0, pri_s_full);
    let sec_tv_full = _mm256_set1_epi16(sec_t_full);
    let sec_sv_full = _mm_set_epi64x(0, sec_s_full);
    let pri_tv_scaled = _mm256_set1_epi16(pri_t_scaled);
    let pri_sv_scaled = _mm_set_epi64x(0, pri_s_scaled);
    let sec_tv_scaled = _mm256_set1_epi16(sec_t_scaled);
    let sec_sv_scaled = _mm_set_epi64x(0, sec_s_scaled);

    let mut tile_copy = [0u8; TILE_W * TILE_W * 4];

    for ty in ty_start..ty_end {
        let y0 = ty * TILE_SIZE as usize - base_y0;
        let abs_y0 = ty * TILE_SIZE as usize;
        let th = (h - abs_y0).min(TILE_SIZE as usize);
        if th < 4 {
            continue;
        }
        for tx in 0..cols {
            let scale = tile_video_scale[ty * cols + tx];
            if scale == 0 {
                continue;
            }
            let x0 = tx * TILE_SIZE as usize;
            let tw = (w - x0).min(TILE_SIZE as usize);
            if tw < 4 {
                continue;
            }
            let (pri_tv, pri_sv, sec_tv, sec_sv, pri_lut, sec_lut) = if scale >= 2 {
                (
                    pri_tv_scaled,
                    pri_sv_scaled,
                    sec_tv_scaled,
                    sec_sv_scaled,
                    &pri_lut_scaled,
                    &sec_lut_scaled,
                )
            } else {
                (
                    pri_tv_full,
                    pri_sv_full,
                    sec_tv_full,
                    sec_sv_full,
                    &pri_lut_full,
                    &sec_lut_full,
                )
            };

            let mut all_opaque = true;
            for py in 0..th {
                let src = (y0 + py) * stride + x0 * 4;
                let dst = py * TILE_W * 4;
                let src_row = &bgra[src..src + tw * 4];
                tile_copy[dst..dst + tw * 4].copy_from_slice(src_row);
                if all_opaque {
                    let mut alpha_and = 0xFFu8;
                    for p in src_row.chunks_exact(4) {
                        alpha_and &= p[3];
                    }
                    all_opaque = alpha_and == 255;
                }
            }

            let bx_count = tw / 8;
            let by_count = th / 8;
            for by in 0..by_count {
                let by0 = by * 8;
                let r_start = usize::from(by0 == 0);
                let r_end = if by0 + 8 >= th { th - 1 } else { by0 + 8 } - by0;
                for bx in 0..bx_count {
                    let bx0 = bx * 8;
                    let mut dir_cost = [0i32; 4];
                    for r in [1usize, 3, 5] {
                        let row_base = (by0 + r) * TILE_W;
                        for c in [1usize, 3, 5] {
                            let y_c = tile_copy[(row_base + bx0 + c) * 4 + 1] as i32;
                            let g_e = tile_copy[(row_base + bx0 + c + 1) * 4 + 1] as i32;
                            let g_w = tile_copy[(row_base + bx0 + c - 1) * 4 + 1] as i32;
                            let g_s = tile_copy[(row_base + TILE_W + bx0 + c) * 4 + 1] as i32;
                            let g_n = tile_copy[(row_base - TILE_W + bx0 + c) * 4 + 1] as i32;
                            let g_se = tile_copy[(row_base + TILE_W + bx0 + c + 1) * 4 + 1] as i32;
                            let g_nw = tile_copy[(row_base - TILE_W + bx0 + c - 1) * 4 + 1] as i32;
                            let g_ne = tile_copy[(row_base - TILE_W + bx0 + c + 1) * 4 + 1] as i32;
                            let g_sw = tile_copy[(row_base + TILE_W + bx0 + c - 1) * 4 + 1] as i32;
                            dir_cost[0] += (y_c - g_e).abs() + (y_c - g_w).abs();
                            dir_cost[1] += (y_c - g_se).abs() + (y_c - g_nw).abs();
                            dir_cost[2] += (y_c - g_s).abs() + (y_c - g_n).abs();
                            dir_cost[3] += (y_c - g_ne).abs() + (y_c - g_sw).abs();
                        }
                    }
                    let mut best_dir = 0usize;
                    for d in 1..4 {
                        if dir_cost[d] < dir_cost[best_dir] {
                            best_dir = d;
                        }
                    }
                    let (pdx, pdy) = DIRS[best_dir];
                    let (sdx, sdy) = DIRS[(best_dir + 2) & 3];
                    let poff = (pdy * TILE_W as isize + pdx) * 4;
                    let soff = (sdy * TILE_W as isize + sdx) * 4;

                    let c_start = usize::from(bx0 == 0);
                    let c_end = if bx0 + 8 >= tw { tw - 1 } else { bx0 + 8 } - bx0;

                    if all_opaque {
                        for r in r_start..r_end {
                            let py = by0 + r;
                            let dst_row = (y0 + py) * stride + x0 * 4;
                            let ci_row = py * TILE_W * 4;
                            let mut c = c_start;
                            while c + 4 <= c_end {
                                let px = bx0 + c;
                                cdef_filter_4px_avx2(
                                    &tile_copy,
                                    ci_row + px * 4,
                                    poff,
                                    soff,
                                    bgra,
                                    dst_row + px * 4,
                                    pri_tv,
                                    pri_sv,
                                    sec_tv,
                                    sec_sv,
                                    zero,
                                    eight,
                                );
                                c += 4;
                            }
                            while c < c_end {
                                let px = bx0 + c;
                                let ci = ci_row + px * 4;
                                let p1 = (ci as isize + poff) as usize;
                                let p2 = (ci as isize - poff) as usize;
                                let s1 = (ci as isize + soff) as usize;
                                let s2 = (ci as isize - soff) as usize;
                                let dst = dst_row + px * 4;
                                for ch in 0..3 {
                                    let center = tile_copy[ci + ch] as i32;
                                    let base = (255 - center) as usize;
                                    let sum = 4
                                        * (pri_lut[base + tile_copy[p1 + ch] as usize] as i32
                                            + pri_lut[base + tile_copy[p2 + ch] as usize] as i32)
                                        + 2 * (sec_lut[base + tile_copy[s1 + ch] as usize] as i32
                                            + sec_lut[base + tile_copy[s2 + ch] as usize] as i32);
                                    let adj = (sum + 8 - i32::from(sum < 0)) >> 4;
                                    bgra[dst + ch] = (center + adj).clamp(0, 255) as u8;
                                }
                                c += 1;
                            }
                        }
                    } else {
                        for r in r_start..r_end {
                            let py = by0 + r;
                            let dst_row = (y0 + py) * stride + x0 * 4;
                            let ci_row = py * TILE_W * 4;
                            for c in c_start..c_end {
                                let px = bx0 + c;
                                let ci = ci_row + px * 4;
                                let p1 = (ci as isize + poff) as usize;
                                let p2 = (ci as isize - poff) as usize;
                                let s1 = (ci as isize + soff) as usize;
                                let s2 = (ci as isize - soff) as usize;
                                if tile_copy[ci + 3] < 255
                                    || tile_copy[p1 + 3] < 255
                                    || tile_copy[p2 + 3] < 255
                                    || tile_copy[s1 + 3] < 255
                                    || tile_copy[s2 + 3] < 255
                                {
                                    continue;
                                }
                                let dst = dst_row + px * 4;
                                for ch in 0..3 {
                                    let center = tile_copy[ci + ch] as i32;
                                    let base = (255 - center) as usize;
                                    let sum = 4
                                        * (pri_lut[base + tile_copy[p1 + ch] as usize] as i32
                                            + pri_lut[base + tile_copy[p2 + ch] as usize] as i32)
                                        + 2 * (sec_lut[base + tile_copy[s1 + ch] as usize] as i32
                                            + sec_lut[base + tile_copy[s2 + ch] as usize] as i32);
                                    let adj = (sum + 8 - i32::from(sum < 0)) >> 4;
                                    bgra[dst + ch] = (center + adj).clamp(0, 255) as u8;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn apply_cdef_band(
    bgra: &mut [u8],
    w: usize,
    h: usize,
    cols: usize,
    ty_start: usize,
    ty_end: usize,
    base_y0: usize,
    tile_video_scale: &[u8],
    base_pri: i32,
    damping: i32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                apply_cdef_band_avx2(
                    bgra,
                    w,
                    h,
                    cols,
                    ty_start,
                    ty_end,
                    base_y0,
                    tile_video_scale,
                    base_pri,
                    damping,
                );
            }
            return;
        }
    }
    const DIRS: [(isize, isize); 4] = [(1, 0), (1, 1), (0, 1), (1, -1)];
    const TILE_W: usize = 64;
    let stride = w * 4;
    let pri_lut_full = build_cdef_lut(base_pri.min(24), damping);
    let sec_lut_full = build_cdef_lut((base_pri.min(24) / 3).max(1), damping);
    let pri_scaled_s = (base_pri + 4).min(24);
    let pri_lut_scaled = build_cdef_lut(pri_scaled_s, damping);
    let sec_lut_scaled = build_cdef_lut((pri_scaled_s / 3).max(1), damping);
    let mut tile_copy = [0u8; TILE_W * TILE_W * 4];

    for ty in ty_start..ty_end {
        let y0 = ty * TILE_SIZE as usize - base_y0;
        let abs_y0 = ty * TILE_SIZE as usize;
        let th = (h - abs_y0).min(TILE_SIZE as usize);
        if th < 4 {
            continue;
        }
        for tx in 0..cols {
            let scale = tile_video_scale[ty * cols + tx];
            if scale == 0 {
                continue;
            }
            let x0 = tx * TILE_SIZE as usize;
            let tw = (w - x0).min(TILE_SIZE as usize);
            if tw < 4 {
                continue;
            }
            let (pri_lut, sec_lut) = if scale >= 2 {
                (&pri_lut_scaled, &sec_lut_scaled)
            } else {
                (&pri_lut_full, &sec_lut_full)
            };

            let mut all_opaque = true;
            for py in 0..th {
                let src = (y0 + py) * stride + x0 * 4;
                let dst = py * TILE_W * 4;
                let src_row = &bgra[src..src + tw * 4];
                tile_copy[dst..dst + tw * 4].copy_from_slice(src_row);
                if all_opaque {
                    let mut alpha_and = 0xFFu8;
                    for p in src_row.chunks_exact(4) {
                        alpha_and &= p[3];
                    }
                    all_opaque = alpha_and == 255;
                }
            }

            let bx_count = tw / 8;
            let by_count = th / 8;
            for by in 0..by_count {
                let by0 = by * 8;
                let r_start = usize::from(by0 == 0);
                let r_end = if by0 + 8 >= th { th - 1 } else { by0 + 8 } - by0;
                for bx in 0..bx_count {
                    let bx0 = bx * 8;
                    let mut dir_cost = [0i32; 4];
                    for r in [1usize, 3, 5] {
                        let row_base = (by0 + r) * TILE_W;
                        for c in [1usize, 3, 5] {
                            let y_c = tile_copy[(row_base + bx0 + c) * 4 + 1] as i32;
                            let g_e = tile_copy[(row_base + bx0 + c + 1) * 4 + 1] as i32;
                            let g_w = tile_copy[(row_base + bx0 + c - 1) * 4 + 1] as i32;
                            let g_s = tile_copy[(row_base + TILE_W + bx0 + c) * 4 + 1] as i32;
                            let g_n = tile_copy[(row_base - TILE_W + bx0 + c) * 4 + 1] as i32;
                            let g_se = tile_copy[(row_base + TILE_W + bx0 + c + 1) * 4 + 1] as i32;
                            let g_nw = tile_copy[(row_base - TILE_W + bx0 + c - 1) * 4 + 1] as i32;
                            let g_ne = tile_copy[(row_base - TILE_W + bx0 + c + 1) * 4 + 1] as i32;
                            let g_sw = tile_copy[(row_base + TILE_W + bx0 + c - 1) * 4 + 1] as i32;
                            dir_cost[0] += (y_c - g_e).abs() + (y_c - g_w).abs();
                            dir_cost[1] += (y_c - g_se).abs() + (y_c - g_nw).abs();
                            dir_cost[2] += (y_c - g_s).abs() + (y_c - g_n).abs();
                            dir_cost[3] += (y_c - g_ne).abs() + (y_c - g_sw).abs();
                        }
                    }
                    let mut best_dir = 0usize;
                    for d in 1..4 {
                        if dir_cost[d] < dir_cost[best_dir] {
                            best_dir = d;
                        }
                    }
                    let (pdx, pdy) = DIRS[best_dir];
                    let (sdx, sdy) = DIRS[(best_dir + 2) & 3];
                    let poff = (pdy * TILE_W as isize + pdx) * 4;
                    let soff = (sdy * TILE_W as isize + sdx) * 4;

                    let c_start = usize::from(bx0 == 0);
                    let c_end = if bx0 + 8 >= tw { tw - 1 } else { bx0 + 8 } - bx0;

                    for r in r_start..r_end {
                        let py = by0 + r;
                        let dst_row = (y0 + py) * stride + x0 * 4;
                        let ci_row = py * TILE_W * 4;
                        for c in c_start..c_end {
                            let px = bx0 + c;
                            let ci = ci_row + px * 4;
                            let p1 = (ci as isize + poff) as usize;
                            let p2 = (ci as isize - poff) as usize;
                            let s1 = (ci as isize + soff) as usize;
                            let s2 = (ci as isize - soff) as usize;
                            if !all_opaque
                                && (tile_copy[ci + 3] < 255
                                    || tile_copy[p1 + 3] < 255
                                    || tile_copy[p2 + 3] < 255
                                    || tile_copy[s1 + 3] < 255
                                    || tile_copy[s2 + 3] < 255)
                            {
                                continue;
                            }
                            let dst = dst_row + px * 4;
                            for ch in 0..3 {
                                let center = tile_copy[ci + ch] as i32;
                                let base = (255 - center) as usize;
                                let sum = 4
                                    * (pri_lut[base + tile_copy[p1 + ch] as usize] as i32
                                        + pri_lut[base + tile_copy[p2 + ch] as usize] as i32)
                                    + 2 * (sec_lut[base + tile_copy[s1 + ch] as usize] as i32
                                        + sec_lut[base + tile_copy[s2 + ch] as usize] as i32);
                                let adj = (sum + 8 - i32::from(sum < 0)) >> 4;
                                bgra[dst + ch] = (center + adj).clamp(0, 255) as u8;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Display-only AV1 CDEF (Constrained Directional Enhancement Filter) over non-SCC lossy video
/// tiles (`tile_video_scale > 0`). Detects the dominant 4-way edge direction (`0°, 45°, 90°, 135°`)
/// per 8x8 block and applies constrained directional deringing along the edge, leaving `self.bgra`,
/// translucent pixels, and all lossless/SCC UI tiles 100% untouched.
fn apply_cdef_video_tiles(
    bgra: &mut [u8],
    w: usize,
    h: usize,
    cols: usize,
    rows: usize,
    tile_video_scale: &[u8],
    quality: u8,
) {
    if tile_video_scale.len() != cols * rows || w < 4 || h < 4 {
        return;
    }
    let base_pri = (((70i32 - quality as i32) * 12) / 50).clamp(2, 12);
    let damping = 5i32;
    let active_tiles = tile_video_scale.iter().filter(|&&s| s > 0).count();
    let num_workers = if active_tiles >= 48 && rows >= 4 {
        rans::codec_pool_threads().clamp(1, 6)
    } else {
        1
    };
    if num_workers <= 1 {
        apply_cdef_band(
            bgra,
            w,
            h,
            cols,
            0,
            rows,
            0,
            tile_video_scale,
            base_pri,
            damping,
        );
        return;
    }
    let stride = w * 4;
    let ranges = rans::split_balanced(rows, num_workers);
    let mut rem: &mut [u8] = bgra;
    let mut jobs = Vec::with_capacity(ranges.len());
    for (ty_start, ty_end) in ranges {
        let base_y0 = ty_start * TILE_SIZE as usize;
        let band_h = (ty_end * TILE_SIZE as usize).min(h).saturating_sub(base_y0);
        let split_at = (band_h * stride).min(rem.len());
        let (band, rest) = rem.split_at_mut(split_at);
        rem = rest;
        jobs.push(move || {
            apply_cdef_band(
                band,
                w,
                h,
                cols,
                ty_start,
                ty_end,
                base_y0,
                tile_video_scale,
                base_pri,
                damping,
            );
        });
    }
    rans::par_run_scoped(jobs);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn damaged_tile_mask_marks_touched_tiles() {
        // 3x2 tiles over a 150x100 frame.
        let mask = damaged_tile_mask(&[(60, 10, 10, 10), (140, 90, 50, 50)], 150, 100, 3, 2);
        assert_eq!(mask, vec![true, true, false, false, false, true]);
        assert_eq!(damaged_tile_mask(&[], 150, 100, 3, 2), vec![false; 6]);
        assert_eq!(
            damaged_tile_mask(&[(500, 500, 10, 10), (0, 0, 0, 10)], 150, 100, 3, 2),
            vec![false; 6]
        );
    }

    #[test]
    fn encode_with_damage_compares_only_damaged_tiles() {
        let (w, h) = (256u32, 128u32);
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();
        let mut frame = vec![0x40u8; (w * h * 4) as usize];
        let key = enc.encode_with_damage(w, h, &frame, 90, Some(&[]));
        assert!(key.is_keyframe, "damage never skips a keyframe's tiles");
        assert_eq!(key.dirty_tiles, 8);
        dec.decode(w, h, &key.payload).unwrap();

        let paint = |frame: &mut [u8], x: u32, y: u32, v: u8| {
            let i = ((y * w + x) * 4) as usize;
            frame[i..i + 4].copy_from_slice(&[v, v, v, 0xff]);
        };
        // Two tiles change; damage names one of them and an unchanged one.
        paint(&mut frame, 10, 10, 0x90);
        paint(&mut frame, 200, 100, 0x90);
        let pkt = enc.encode_with_damage(w, h, &frame, 90, Some(&[(0, 0, 20, 20), (70, 70, 4, 4)]));
        assert!(!pkt.is_keyframe);
        assert_eq!(pkt.dirty_tiles, 1);
        let out = dec.decode(w, h, &pkt.payload).unwrap();
        assert_eq!(
            &out[((10 * w + 10) * 4) as usize..][..4],
            &[0x90, 0x90, 0x90, 0xff]
        );
        // The undamaged change is trusted away, as a compositor would.
        assert_eq!(&out[((100 * w + 200) * 4) as usize..][..4], &[0x40; 4]);

        // Full damage finds it.
        let pkt = enc.encode_with_damage(w, h, &frame, 90, None);
        assert_eq!(pkt.dirty_tiles, 1);
        let out = dec.decode(w, h, &pkt.payload).unwrap();
        assert_eq!(
            &out[((100 * w + 200) * 4) as usize..][..4],
            &[0x90, 0x90, 0x90, 0xff]
        );

        // No damage: nothing is encoded.
        let pkt = enc.encode_with_damage(w, h, &frame, 90, Some(&[]));
        assert_eq!(pkt.dirty_tiles, 0);
    }

    #[test]
    fn dct_idct_8x8_roundtrip_is_accurate() {
        let mut block = [0i32; 64];
        for r in 0..8 {
            for c in 0..8 {
                block[r * 8 + c] = ((r * 19 + c * 13) % 200) as i32 - 100;
            }
        }
        let coeffs = dct_8x8(&block);
        let recon = idct_8x8(&coeffs);
        for i in 0..64 {
            assert!(
                (block[i] - recon[i]).abs() <= 2,
                "mismatch at {i}: orig={}, recon={}",
                block[i],
                recon[i]
            );
        }
    }

    #[test]
    fn vertical_subregion_scroll_uses_copy_rect_and_stays_lossless() {
        let w = 512u32;
        let h = 512u32;
        let mut frame1 = vec![0u8; (w * h * 4) as usize];
        // Fixed left sidebar (0..96) + fixed top bar (0..48) + scrolling text-like pattern.
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                if x < 96 || y < 48 {
                    // Textured fixed sidebar & top bar (distinct per row/col so shifting breaks match).
                    frame1[idx] = (40 + ((y * 7 + x) % 50)) as u8;
                    frame1[idx + 1] = 40;
                    frame1[idx + 2] = 45;
                    frame1[idx + 3] = 255;
                } else {
                    // Distinct per-row pattern so scroll hashes are unique.
                    let v = ((y.wrapping_mul(37) ^ x.wrapping_mul(17)) & 0xFF) as u8;
                    frame1[idx] = v;
                    frame1[idx + 1] = v.wrapping_add((y & 0xFF) as u8);
                    frame1[idx + 2] = v.wrapping_mul(3);
                    frame1[idx + 3] = 255;
                }
            }
        }

        // Scroll content region (x >= 96, y >= 48) UP by 24 pixels.
        let mut frame2 = frame1.clone();
        let dy = 24u32;
        for y in 48..(h - dy) {
            for x in 96..w {
                let src = (((y + dy) * w + x) * 4) as usize;
                let dst = ((y * w + x) * 4) as usize;
                frame2[dst..dst + 4].copy_from_slice(&frame1[src..src + 4]);
            }
        }
        // Newly revealed strip at the bottom.
        for y in (h - dy)..h {
            for x in 96..w {
                let dst = ((y * w + x) * 4) as usize;
                frame2[dst] = 200;
                frame2[dst + 1] = 180;
                frame2[dst + 2] = 160;
                frame2[dst + 3] = 255;
            }
        }

        let op =
            detect_scroll_copy_rect(&frame1, &frame2, w, h).expect("should detect vertical scroll");
        assert_eq!(op.src_y as i32 - op.dst_y as i32, dy as i32);
        assert!(op.dst_x >= 96);
        assert!(op.dst_y >= 48);

        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();

        let p1 = enc.encode(w, h, &frame1, 80);
        assert!(p1.is_keyframe);
        let d1 = dec.decode(w, h, &p1.payload).unwrap();
        assert_eq!(d1, frame1);

        let p2 = enc.encode(w, h, &frame2, 80);
        assert!(!p2.is_keyframe);
        let d2 = dec.decode(w, h, &p2.payload).unwrap();
        assert_eq!(d2, enc.ref_bgra);
        // Purely stationary sidebar tile column (x = 0..64) must remain 100% untouched even before refresh.
        for y in 0..h {
            for x in 0..64u32 {
                let idx = ((y * w + x) * 4) as usize;
                assert_eq!(&d2[idx..idx + 4], &frame2[idx..idx + 4]);
            }
        }
        while let Some(refresh) =
            enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            let _ = dec.decode(w, h, &refresh.payload).unwrap();
        }
        assert_eq!(*dec.bgra, frame2);
    }

    #[test]
    fn continuous_motion_uses_lossy_dct_and_idle_refresh_restores_exact_pixels() {
        let w = 256u32;
        let h = 256u32;
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();

        let make_frame = |phase: u32| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let idx = ((y * w + x) * 4) as usize;
                    buf[idx] = ((x + phase * 5) & 0xFF) as u8;
                    buf[idx + 1] = ((y + phase * 3) & 0xFF) as u8;
                    buf[idx + 2] = (((x ^ y) + phase * 7) & 0xFF) as u8;
                    buf[idx + 3] = 255;
                }
            }
            buf
        };

        let f0 = make_frame(0);
        let p0 = enc.encode(w, h, &f0, 75);
        assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

        // Consecutive motion frames trigger lossy DCT (I/P tiles) with zero encoder/decoder drift.
        let f1 = make_frame(1);
        let p1 = enc.encode(w, h, &f1, 75);
        let d1 = dec.decode(w, h, &p1.payload).unwrap();
        assert_eq!(
            d1, enc.ref_bgra,
            "encoder and decoder reference must match bit-for-bit"
        );

        let f2 = make_frame(2);
        let p2 = enc.encode(w, h, &f2, 75);
        assert!(p2.used_lossy);
        assert!(enc.has_pending_lossless_refresh());
        let d2 = dec.decode(w, h, &p2.payload).unwrap();
        assert_eq!(d2, enc.ref_bgra, "P-tile reference must stay bit-exact");
        // Verify visual quality is close to source.
        let mut total_err: u64 = 0;
        for (a, b) in d2.iter().zip(f2.iter()) {
            total_err += a.abs_diff(*b) as u64;
        }
        let mean_err = total_err as f64 / f2.len() as f64;
        assert!(mean_err < 10.0, "mean channel error too high: {mean_err}");

        // Chunked idle lossless refinement restores 100% exact pixels.
        let mut refresh_chunks = 0usize;
        while let Some(refresh) =
            enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            let _ = dec.decode(w, h, &refresh.payload).unwrap();
            refresh_chunks += 1;
        }
        assert!(
            refresh_chunks >= 1,
            "should emit at least one refresh chunk"
        );
        assert!(!enc.has_pending_lossless_refresh());
        assert_eq!(*dec.bgra, f2);
    }

    #[test]
    fn transparent_tiles_use_lossy_alpha_dct_and_refine_losslessly() {
        // Test full-res (128x128), half-res (1600x1000 @ q=60), and quarter-res (1600x1000 @ q=26).
        for &(w, h, q) in &[(128u32, 128u32, 60u8), (1600, 1000, 60), (1600, 1000, 26)] {
            let mut enc = SmartTileEncoder::new();
            let mut dec = SmartTileDecoder::new();

            let make_frame = |step: u32| -> Vec<u8> {
                let mut buf = vec![0u8; (w * h * 4) as usize];
                for y in 0..h {
                    for x in 0..w {
                        let idx = ((y * w + x) * 4) as usize;
                        // Mix of transparent border (A=0), semi-transparent body (A=160), and gradient.
                        let a = if x < 16 || y < 16 {
                            0u8
                        } else {
                            ((120 + ((x + y + step * 7) % 100)) as u8).min(240)
                        };
                        // Valid premultiplied ARGB8888 (B, G, R <= A).
                        let b = (((x + step * 11) & 0xFF) as u8).min(a);
                        let g = (((y + step * 13) & 0xFF) as u8).min(a);
                        let r = ((((x ^ y) + step * 17) & 0xFF) as u8).min(a);
                        buf[idx] = b;
                        buf[idx + 1] = g;
                        buf[idx + 2] = r;
                        buf[idx + 3] = a;
                    }
                }
                buf
            };

            let f0 = make_frame(0);
            let p0 = enc.encode(w, h, &f0, q);
            assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

            // Consecutive motion frames use lossy alpha DCT (I-tile & P-tile) with bit-exact ref.
            let mut saw_lossy = false;
            let mut last_frame = f0;
            for step in 1..=3u32 {
                last_frame = make_frame(step);
                let pkt = enc.encode(w, h, &last_frame, q);
                saw_lossy |= pkt.used_lossy;
                let out = dec.decode(w, h, &pkt.payload).unwrap();
                assert_eq!(
                    out, enc.ref_bgra,
                    "alpha DCT reference drift for {w}x{h} q={q} step={step}"
                );
                // Every reconstructed pixel must remain valid premultiplied ARGB8888 (B, G, R <= A).
                for px in out.as_chunks::<4>().0 {
                    assert!(
                        px[0] <= px[3] && px[1] <= px[3] && px[2] <= px[3],
                        "invalid premultiplied pixel {:?} for {w}x{h} q={q}",
                        px
                    );
                }
            }
            assert!(saw_lossy, "expected lossy alpha DCT for {w}x{h} q={q}");

            // Idle lossless refinement restores 100% bit-exact RGBA pixels.
            while let Some(chunk) =
                enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
            {
                let _ = dec.decode(w, h, &chunk.payload).unwrap();
            }
            assert!(!enc.has_pending_lossless_refresh());
            assert_eq!(*dec.bgra, last_frame);
        }
    }

    #[test]
    fn static_ui_tile_beside_playing_video_settles_without_idle() {
        apply_test_overrides((false, true));
        let w = 1920u32;
        let h = 1080u32;
        let mut enc = SmartTileEncoder::new();
        enc.enable_test_clock();
        let mut dec = SmartTileDecoder::new();
        let cols = w.div_ceil(TILE_SIZE) as usize;
        let ui_tidx = cols + 1; // tile (1, 1): outside the video region

        let make_frame = |video_seed: u32, ui_phase: u32| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            let mut rng = video_seed.wrapping_mul(2_654_435_761).wrapping_add(1);
            for y in 0..h {
                for x in 0..w {
                    let idx = ((y * w + x) * 4) as usize;
                    let px = if x >= 384 && y >= 192 {
                        rng = rng.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                        let n = (rng >> 24) as u8;
                        [
                            n,
                            (n / 2).wrapping_add(x as u8),
                            (n / 3).wrapping_add(y as u8),
                        ]
                    } else if ui_phase > 0 && (64..128).contains(&x) && (64..128).contains(&y) {
                        // Sharp text-like pattern that DCT cannot reproduce exactly.
                        let on = ((x + ui_phase) * 7 + y * 3) % 5 < 2;
                        if on {
                            [250, 250, 250]
                        } else {
                            [20, 30, 40]
                        }
                    } else {
                        [35, 35, 40]
                    };
                    buf[idx..idx + 4].copy_from_slice(&[px[0], px[1], px[2], 255]);
                }
            }
            buf
        };

        let mut decode_and_check = |enc: &SmartTileEncoder, pkt: &SmartTilePacket| -> Vec<u8> {
            let out = dec.decode(w, h, &pkt.payload).unwrap();
            assert_eq!(out, enc.ref_bgra, "decoder must track encoder reference");
            out
        };

        let f = make_frame(0, 0);
        let p0 = enc.encode(w, h, &f, 50);
        decode_and_check(&enc, &p0);
        for i in 1..3 {
            enc.advance_test_clock(Duration::from_millis(16));
            let pkt = enc.encode(w, h, &make_frame(i, 0), 50);
            decode_and_check(&enc, &pkt);
        }

        // 1. Single-frame UI update mid-playback must stay immediately lossless (never caught
        //    in the playing video's `massive_motion` lossy mode).
        enc.advance_test_clock(Duration::from_millis(16));
        let p = enc.encode(w, h, &make_frame(3, 1), 50);
        decode_and_check(&enc, &p);
        assert!(
            !enc.tiles[ui_tidx].is_lossy(),
            "single-frame static UI tile outside video must stay lossless"
        );

        // 2. A second consecutive change on that UI tile (e.g. a brief UI animation) enters
        //    lossy mode and then settles back to lossless without waiting for video idle.
        enc.advance_test_clock(Duration::from_millis(16));
        let p_anim = enc.encode(w, h, &make_frame(4, 2), 50);
        decode_and_check(&enc, &p_anim);
        assert!(enc.tiles[ui_tidx].is_lossy());
        let changed_at = enc.tiles[ui_tidx].last_change;

        // Video keeps playing; the unchanged UI tile must not be re-encoded every frame.
        for i in 5..8 {
            enc.advance_test_clock(Duration::from_millis(16));
            let pkt = enc.encode(w, h, &make_frame(i, 2), 50);
            decode_and_check(&enc, &pkt);
            assert_eq!(
                enc.tiles[ui_tidx].last_change, changed_at,
                "unchanged lossy UI tile was treated as dirty"
            );
        }

        // Once settled, it is refined losslessly inside a regular video frame.
        enc.advance_test_clock(SETTLED_REFINE_DELAY + Duration::from_millis(20));
        let src = make_frame(8, 2);
        let pkt = enc.encode(w, h, &src, 50);
        let out = decode_and_check(&enc, &pkt);
        assert!(!enc.tiles[ui_tidx].is_lossy(), "UI tile should be refined");
        for y in 64..128usize {
            let off = (y * w as usize + 64) * 4;
            assert_eq!(
                out[off..off + 256],
                src[off..off + 256],
                "UI row {y} not lossless"
            );
        }
        apply_test_overrides((false, false));
    }

    #[test]
    fn hidpi_progressive_half_res_motion_and_chunked_lossless_refinement() {
        let w = 1920u32;
        let h = 1080u32;
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();

        let make_frame = |shift: u32| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let idx = ((y * w + x) * 4) as usize;
                    if x < 128 || y < 64 {
                        // Stationary toolbar & sidebar
                        buf[idx] = 35;
                        buf[idx + 1] = 35;
                        buf[idx + 2] = 40;
                        buf[idx + 3] = 255;
                    } else {
                        let sy = y + shift;
                        let lum = if (sy % 32) < 16 { 220u8 } else { 30u8 };
                        buf[idx] = lum;
                        buf[idx + 1] = lum;
                        buf[idx + 2] = lum;
                        buf[idx + 3] = 255;
                    }
                }
            }
            buf
        };

        let f0 = make_frame(0);
        let p0 = enc.encode(w, h, &f0, 75);
        assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

        let f1 = make_frame(12);
        let p1 = enc.encode(w, h, &f1, 75);
        assert!(p1.used_lossy);
        let d1 = dec.decode(w, h, &p1.payload).unwrap();
        assert_eq!(
            d1, enc.ref_bgra,
            "half-res DCT reference must match bit-for-bit"
        );

        // Second motion frame exercises half-res P-tiles.
        let f2 = make_frame(24);
        let p2 = enc.encode(w, h, &f2, 75);
        assert!(p2.used_lossy);
        let d2 = dec.decode(w, h, &p2.payload).unwrap();
        assert_eq!(
            d2, enc.ref_bgra,
            "half-res P-tile reference must stay bit-exact"
        );

        // Progressive chunked refinement should take multiple small chunks and end 100% lossless.
        let mut chunks = 0usize;
        while let Some(chunk) = enc.encode_lossless_refresh(16, DEFAULT_REFRESH_MAX_BYTES) {
            assert!(chunk.dirty_tiles <= 16);
            let _ = dec.decode(w, h, &chunk.payload).unwrap();
            chunks += 1;
        }
        assert!(
            chunks >= 2,
            "expected multiple progressive chunks, got {chunks}"
        );
        assert_eq!(*dec.bgra, f2);
    }

    #[test]
    fn quarter_res_congestion_fallback_stays_bit_exact_and_refines_losslessly() {
        let w = 1600u32;
        let h = 1000u32;
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();

        let make_frame = |phase: u32| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let idx = ((y * w + x) * 4) as usize;
                    buf[idx] = ((x.wrapping_mul(3) + phase * 11) & 0xFF) as u8;
                    buf[idx + 1] = ((y.wrapping_mul(5) + phase * 7) & 0xFF) as u8;
                    buf[idx + 2] = (((x ^ y) + phase * 13) & 0xFF) as u8;
                    buf[idx + 3] = 255;
                }
            }
            buf
        };

        let f0 = make_frame(0);
        let p0 = enc.encode(w, h, &f0, 75);
        assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

        // Heavy congestion quality (<= 28) on massive HiDPI motion triggers quarter-res DCT.
        let f1 = make_frame(1);
        let p1_half = {
            let mut enc_half = SmartTileEncoder::new();
            let _ = enc_half.encode(w, h, &f0, 75);
            enc_half.encode(w, h, &f1, 48)
        };
        let p1 = enc.encode(w, h, &f1, 28);
        assert!(p1.used_lossy);
        assert!(
            p1.payload.len() < p1_half.payload.len(),
            "quarter-res at q=28 ({}) should be smaller than half-res at q=48 ({})",
            p1.payload.len(),
            p1_half.payload.len()
        );
        let d1 = dec.decode(w, h, &p1.payload).unwrap();
        assert_eq!(
            d1, enc.ref_bgra,
            "quarter-res I-tile reference must match bit-for-bit"
        );

        // Second congested frame exercises quarter-res P-tiles.
        let f2 = make_frame(2);
        let p2 = enc.encode(w, h, &f2, 26);
        assert!(p2.used_lossy);
        let d2 = dec.decode(w, h, &p2.payload).unwrap();
        assert_eq!(
            d2, enc.ref_bgra,
            "quarter-res P-tile reference must stay bit-exact"
        );

        // Idle lossless refinement restores 100% exact pixels.
        while let Some(chunk) =
            enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            let _ = dec.decode(w, h, &chunk.payload).unwrap();
        }
        assert_eq!(*dec.bgra, f2);
    }

    #[test]
    fn lossless_refresh_respects_byte_budget_on_high_entropy_frames() {
        let w = 640u32;
        let h = 480u32;
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();

        // Deterministic pseudo-random photographic-like high-entropy noise.
        let make_noisy = |seed_init: u64| -> Vec<u8> {
            let mut s = seed_init;
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for px in buf.as_chunks_mut::<4>().0 {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                px[0] = (s >> 16) as u8;
                px[1] = (s >> 24) as u8;
                px[2] = (s >> 32) as u8;
                px[3] = 255;
            }
            buf
        };

        let f0 = make_noisy(1);
        let p0 = enc.encode(w, h, &f0, 70);
        let _ = dec.decode(w, h, &p0.payload).unwrap();

        let f1 = make_noisy(2);
        let p1 = enc.encode(w, h, &f1, 40);
        assert!(p1.used_lossy);
        let _ = dec.decode(w, h, &p1.payload).unwrap();

        let mut max_chunk_bytes = 0usize;
        let mut chunks = 0usize;
        while let Some(chunk) =
            enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            max_chunk_bytes = max_chunk_bytes.max(chunk.payload.len());
            assert!(
                chunk.dirty_tiles < DEFAULT_REFRESH_CHUNK_TILES,
                "high-entropy chunk should stop early well below 48 tiles, got {}",
                chunk.dirty_tiles
            );
            let _ = dec.decode(w, h, &chunk.payload).unwrap();
            chunks += 1;
        }
        assert!(chunks >= 4, "expected byte-budgeted chunks, got {chunks}");
        assert!(
            max_chunk_bytes <= DEFAULT_REFRESH_MAX_BYTES + 32 * 1024,
            "chunk size {max_chunk_bytes} exceeded budget ceiling"
        );
        assert_eq!(*dec.bgra, f1);
    }

    #[test]
    fn parallel_band_slicing_handles_non_divisible_tile_row_counts() {
        // 1008x310 has 16x5 = 80 tiles (>= 48 dirty tiles -> triggers 4-worker parallel path),
        // where 5 rows / 4 workers leaves the 4th band past the bottom of the framebuffer.
        let w = 1008u32;
        let h = 310u32;
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();

        let frame = vec![123u8; (w * h * 4) as usize];
        let pkt = enc.encode(w, h, &frame, 80);
        assert!(pkt.is_keyframe);
        let decoded = dec.decode(w, h, &pkt.payload).unwrap();
        assert_eq!(decoded, frame);
    }

    #[test]
    fn lossless_residual_refinement_reuses_lossy_preview_and_saves_bandwidth() {
        let w = 256u32;
        let h = 256u32;
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();

        // Smooth photographic-like gradient with subtle noise (realistic video/photo content).
        let make_photo = |phase: u32| -> Vec<u8> {
            let mut s = 0x1234_5678_9abc_def0u64 ^ (phase as u64);
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let jitter = ((s >> 58) as i32) - 3; // [-3, +3] subtle film grain
                    let idx = ((y * w + x) * 4) as usize;
                    buf[idx] = ((x as i32 + phase as i32 * 5 + jitter).clamp(0, 255)) as u8;
                    buf[idx + 1] = ((y as i32 + phase as i32 * 3 + jitter).clamp(0, 255)) as u8;
                    buf[idx + 2] = (((x as i32 + y as i32) / 2 + phase as i32 * 2 + jitter)
                        .clamp(0, 255)) as u8;
                    buf[idx + 3] = 255;
                }
            }
            buf
        };

        let f0 = make_photo(0);
        let p0 = enc.encode(w, h, &f0, 75);
        assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

        let f1 = make_photo(1);
        let p1 = enc.encode(w, h, &f1, 75);
        let _ = dec.decode(w, h, &p1.payload).unwrap();

        let f2 = make_photo(2);
        let p2 = enc.encode(w, h, &f2, 75);
        assert!(p2.used_lossy);
        let _ = dec.decode(w, h, &p2.payload).unwrap();

        // Measure total lossless refinement bytes vs. raw LZ4 size of the same frame.
        let raw_lz4_len = lz4_flex::compress_prepend_size(&f2).len();
        let mut total_refresh_bytes = 0usize;
        while let Some(chunk) =
            enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            total_refresh_bytes += chunk.payload.len();
            let _ = dec.decode(w, h, &chunk.payload).unwrap();
        }
        assert_eq!(
            *dec.bgra, f2,
            "lossless residual refinement must be 100% bit-exact"
        );
        assert!(
            total_refresh_bytes < (raw_lz4_len * 3) / 4,
            "expected Golomb-Rice lossless residual ({total_refresh_bytes} B) to significantly beat raw LZ4 ({raw_lz4_len} B)"
        );
    }

    #[test]
    fn per_tile_mv_skip_and_mv_inter_handle_scroll_without_pulling_stationary_ui() {
        let w = 640u32;
        let h = 512u32;
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();

        // Stationary left sidebar (x < 100, straddling tile col 1) + stationary top bar (y < 40)
        // + richly textured scrolling content area.
        let make_frame = |scroll_y: u32, jitter: i32| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let idx = ((y * w + x) * 4) as usize;
                    if x < 100 || y < 40 {
                        buf[idx] = (40 + ((y * 7 + x * 3) % 50)) as u8;
                        buf[idx + 1] = 42;
                        buf[idx + 2] = 48;
                        buf[idx + 3] = 255;
                    } else {
                        let sy = y + scroll_y;
                        let hi = (sy >> 8).wrapping_mul(19);
                        let v = ((sy.wrapping_mul(37) ^ x.wrapping_mul(17) ^ hi) & 0xFF) as i32;
                        buf[idx] = (v + jitter).clamp(0, 255) as u8;
                        buf[idx + 1] = (((v + ((sy.wrapping_mul(3) + hi) as i32 & 0xFF)) & 0xFF)
                            + jitter)
                            .clamp(0, 255) as u8;
                        buf[idx + 2] = (((v * 3 + hi as i32) & 0xFF) + jitter).clamp(0, 255) as u8;
                        buf[idx + 3] = 255;
                    }
                }
            }
            buf
        };

        let f0 = make_frame(0, 0);
        let p0 = enc.encode(w, h, &f0, 80);
        assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

        // 1. Exact scroll by 24px: interior scrolled tiles use 0-byte lossless MODE_MV_SKIP.
        let f1 = make_frame(24, 0);
        let p1 = enc.encode(w, h, &f1, 80);
        assert!(p1.had_copy_rect, "should detect frame scroll MV");
        let d1 = dec.decode(w, h, &p1.payload).unwrap();
        assert_eq!(d1, enc.ref_bgra);
        // Interior scrolled region (x >= 128, y in 64..h-64) must already be 100% bit-exact lossless!
        for y in 64..(h - 64) {
            for x in 128..w {
                let idx = ((y * w + x) * 4) as usize;
                assert_eq!(&d1[idx..idx + 4], &f1[idx..idx + 4]);
            }
        }
        // Stationary sidebar (x < 100, including straddling tile x=64..100) must not be pulled along.
        for y in 0..h {
            for x in 0..64u32 {
                let idx = ((y * w + x) * 4) as usize;
                assert_eq!(&d1[idx..idx + 4], &f1[idx..idx + 4]);
            }
        }

        // 2. Smooth scroll with subpixel antialiasing jitter (+2): exercises MV-Inter DCT residual.
        let f2 = make_frame(48, 2);
        let p2 = enc.encode(w, h, &f2, 76);
        assert!(p2.had_copy_rect, "should detect smooth-scroll MV");
        let d2 = dec.decode(w, h, &p2.payload).unwrap();
        assert_eq!(
            d2, enc.ref_bgra,
            "MV-Inter DCT reference must stay bit-exact"
        );

        // Idle lossless refinement restores 100% exact pixels.
        while let Some(chunk) =
            enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            let _ = dec.decode(w, h, &chunk.payload).unwrap();
        }
        assert_eq!(*dec.bgra, f2);
    }

    #[test]
    fn local_2d_mv_handles_diagonal_panning_video_with_bit_exact_reference() {
        let w = 640u32;
        let h = 512u32;
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();

        // Richly textured 2D landscape panning diagonally by (+9, +7) per frame with subtle film grain.
        let make_pan_frame = |step: i32| -> Vec<u8> {
            let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ (step as u64);
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let grain = ((s >> 61) as i32) - 2; // [-2, +2]
                    let wx = x as i32 - step * 9;
                    let wy = y as i32 - step * 7;
                    // Multi-frequency 2D texture so diagonal pan has a sharp unique SAD minimum.
                    let pat1 = ((wx.wrapping_mul(5) + wy.wrapping_mul(3)) & 63) * 3;
                    let pat2 = (((wx >> 3) ^ (wy >> 3)).wrapping_mul(29) & 127) + 40;
                    let idx = ((y * w + x) * 4) as usize;
                    buf[idx] = (pat1 + grain).clamp(0, 255) as u8;
                    buf[idx + 1] = (pat2 + grain).clamp(0, 255) as u8;
                    buf[idx + 2] = (((pat1 + pat2) / 2) + grain).clamp(0, 255) as u8;
                    buf[idx + 3] = 255;
                }
            }
            buf
        };

        let f0 = make_pan_frame(0);
        let p0 = enc.encode(w, h, &f0, 75);
        assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

        let f1 = make_pan_frame(1);
        let p1 = enc.encode(w, h, &f1, 60);
        assert!(
            !p1.had_copy_rect,
            "diagonal pan should not trigger 1D scroll MV"
        );
        assert!(p1.used_lossy);
        let raw1 = decompress_lz4_bounded(&p1.payload, MAX_DECODED_FRAME_BYTES).unwrap();
        assert_ne!(
            raw1[1] & FLAG_PREV_REF,
            0,
            "expected diagonal pan to use per-tile 2D local MVs (FLAG_PREV_REF)"
        );
        let d1 = dec.decode(w, h, &p1.payload).unwrap();
        assert_eq!(
            d1, enc.ref_bgra,
            "2D local MV reference must match bit-for-bit"
        );

        let f2 = make_pan_frame(2);
        let p2 = enc.encode(w, h, &f2, 50);
        assert!(p2.used_lossy);
        let d2 = dec.decode(w, h, &p2.payload).unwrap();
        assert_eq!(
            d2, enc.ref_bgra,
            "consecutive 2D local MV frame must stay bit-exact"
        );

        while let Some(chunk) =
            enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            let _ = dec.decode(w, h, &chunk.payload).unwrap();
        }
        assert_eq!(*dec.bgra, f2);
    }

    #[test]
    fn decoder_rejects_adversarial_packets_and_handles_tiny_dimensions() {
        let mut dec = SmartTileDecoder::new();

        // 1. Zero or huge dimensions rejected before allocation.
        assert!(dec.decode(0, 64, &[0, 0, 0, 0]).is_err());
        assert!(dec.decode(MAX_FRAME_DIM + 1, 64, &[0, 0, 0, 0]).is_err());
        assert!(dec.decode(16_384, 16_384, &[0, 0, 0, 0]).is_err());

        // 2. LZ4 decompression bomb (declared 4 GiB uncompressed size) rejected before allocation.
        let bomb = [0xFFu8, 0xFF, 0xFF, 0xFF, 0x00, 0x00];
        assert!(dec.decode(64, 64, &bomb).is_err());

        // 3. Uncapped num_tiles DoS rejected against grid maximum.
        let mut bad_tiles = vec![PACKET_VERSION, FLAG_KEYFRAME, 80, 0];
        bad_tiles.extend_from_slice(&10_000u32.to_le_bytes()); // 64x64 has max 1 tile
        let bad_tiles_lz4 = lz4_flex::compress_prepend_size(&bad_tiles);
        assert!(dec.decode(64, 64, &bad_tiles_lz4).is_err());

        // 4. Conflicting MV + LOCAL_MV flags rejected.
        let mut bad_mv = vec![PACKET_VERSION, FLAG_FRAME_MV | FLAG_PREV_REF, 80, 0];
        bad_mv.extend_from_slice(&0i16.to_le_bytes());
        bad_mv.extend_from_slice(&0i16.to_le_bytes());
        bad_mv.extend_from_slice(&1u32.to_le_bytes());
        bad_mv.extend_from_slice(&0u16.to_le_bytes());
        bad_mv.extend_from_slice(&0u16.to_le_bytes());
        bad_mv.push(MODE_DCT_INTER | MODE_FLAG_MV | MODE_FLAG_LOCAL_MV);
        let bad_mv_lz4 = lz4_flex::compress_prepend_size(&bad_mv);
        assert!(dec.decode(64, 64, &bad_mv_lz4).is_err());

        // 5. Crafted huge dc_delta in DCT block cannot panic with i32 overflow.
        let mut overflow_dct = vec![PACKET_VERSION, FLAG_KEYFRAME, 20, 0];
        overflow_dct.extend_from_slice(&1u32.to_le_bytes());
        overflow_dct.extend_from_slice(&0u16.to_le_bytes());
        overflow_dct.extend_from_slice(&0u16.to_le_bytes());
        overflow_dct.push(MODE_DCT_QUARTER_INTRA);
        for &plane_blocks in &[4usize, 1, 1] {
            // 3 planes for quarter-res (4 Y + 1 Cb + 1 Cr): PLANE_MODE_DENSE + escaped i16::MAX DC + EOB
            overflow_dct.push(PLANE_MODE_DENSE);
            for _ in 0..plane_blocks {
                overflow_dct.push(0x80);
                overflow_dct.extend_from_slice(&i16::MAX.to_le_bytes());
                overflow_dct.push(0);
            }
        }
        let overflow_lz4 = lz4_flex::compress_prepend_size(&overflow_dct);
        assert!(dec.decode(64, 64, &overflow_lz4).is_ok());

        // 6. Tiny edge dimensions (1x1, 3x5) roundtrip cleanly without panics.
        for &(w, h) in &[(1u32, 1u32), (3, 5)] {
            let mut enc = SmartTileEncoder::new();
            let mut tiny_dec = SmartTileDecoder::new();
            let f0 = vec![77u8; (w * h * 4) as usize];
            let p0 = enc.encode(w, h, &f0, 75);
            assert_eq!(tiny_dec.decode(w, h, &p0.payload).unwrap(), f0);
        }

        // 7. Public apply_copy_rect safely ignores undersized slices.
        let mut small = vec![0u8; 16];
        apply_copy_rect(
            &mut small,
            64,
            64,
            CopyRectOp {
                dst_x: 0,
                dst_y: 8,
                w: 32,
                h: 32,
                src_x: 0,
                src_y: 0,
            },
        );
    }

    #[test]
    fn simd_kernels_match_scalar_bit_for_bit() {
        let mut rng = 0x853c_49e6_748f_ea9bu64;
        let mut next_u32 = || -> u32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        // 1. 2D 8x8 DCT and IDCT bit-exactness across 256 random blocks (including full [-255, 255] & [-32768, 32768] bounds).
        for iter in 0..256 {
            let mut input = [0i32; 64];
            for v in &mut input {
                *v = match iter {
                    0 => -255,
                    1 => 255,
                    _ => (next_u32() % 511) as i32 - 255,
                };
            }
            let dct_simd = dct_8x8(&input);
            let dct_ref = simd::dct_8x8_scalar(&input);
            assert_eq!(dct_simd, dct_ref, "DCT mismatch on iteration {iter}");

            let idct_simd = idct_8x8(&dct_simd);
            let idct_ref = simd::idct_8x8_scalar(&dct_ref);
            assert_eq!(idct_simd, idct_ref, "IDCT mismatch on iteration {iter}");
        }

        // Also test full valid DCT output range (e.g. DC up to 32768, AC coefficients in [-4096, 4096]) on IDCT.
        let mut extreme_coeffs = [0i32; 64];
        extreme_coeffs[0] = 32_768;
        for (i, v) in extreme_coeffs.iter_mut().enumerate().skip(1) {
            *v = if i % 2 == 0 { 4096 } else { -4096 };
        }
        assert_eq!(
            idct_8x8(&extreme_coeffs),
            simd::idct_8x8_scalar(&extreme_coeffs)
        );

        // 2. Full-res and half-res BGRA <-> YCbCr 4:2:0 conversions (with and without alpha, full 64x64 and partial tiles).
        let fb_w = 140u32;
        let fb_h = 140u32;
        let mut src_bgra = vec![0u8; (fb_w * fb_h * 4) as usize];
        for b in &mut src_bgra {
            *b = (next_u32() & 0xFF) as u8;
        }

        for &(x0, y0, tw, th) in &[
            (0u32, 0u32, 64u32, 64u32),
            (12, 8, 64, 53),
            (64, 64, 45, 37),
        ] {
            // Full-res forward
            let mut y_simd = [0i32; 64 * 64];
            let mut cb_simd = [0i32; 32 * 32];
            let mut cr_simd = [0i32; 32 * 32];
            let mut y_ref = [0i32; 64 * 64];
            let mut cb_ref = [0i32; 32 * 32];
            let mut cr_ref = [0i32; 32 * 32];

            bgra_tile_to_ycbcr420(
                &src_bgra,
                fb_w,
                x0,
                y0,
                tw,
                th,
                &mut y_simd,
                &mut cb_simd,
                &mut cr_simd,
            );
            simd::bgra_tile_to_ycbcr420_scalar(
                &src_bgra,
                fb_w,
                x0,
                y0,
                tw,
                th,
                &mut y_ref,
                &mut cb_ref,
                &mut cr_ref,
            );
            assert_eq!(y_simd, y_ref);
            assert_eq!(cb_simd, cb_ref);
            assert_eq!(cr_simd, cr_ref);

            // Full-res inverse (opaque & transparent)
            let mut a_plane = [0i32; 64 * 64];
            bgra_tile_to_alpha(&src_bgra, fb_w, x0, y0, tw, th, &mut a_plane);

            for alpha_opt in [None, Some(&a_plane)] {
                let mut out_simd = vec![0u8; src_bgra.len()];
                let mut out_ref = vec![0u8; src_bgra.len()];
                ycbcr420_to_bgra_tile(
                    &y_simd,
                    &cb_simd,
                    &cr_simd,
                    alpha_opt,
                    &mut out_simd,
                    fb_w,
                    x0,
                    y0,
                    tw,
                    th,
                );
                simd::ycbcr420_to_bgra_tile_scalar(
                    &y_ref,
                    &cb_ref,
                    &cr_ref,
                    alpha_opt,
                    &mut out_ref,
                    fb_w,
                    x0,
                    y0,
                    tw,
                    th,
                );
                assert_eq!(out_simd, out_ref);
            }

            // Half-res forward
            let mut hy_simd = [0i32; 32 * 32];
            let mut hcb_simd = [0i32; 16 * 16];
            let mut hcr_simd = [0i32; 16 * 16];
            let mut hy_ref = [0i32; 32 * 32];
            let mut hcb_ref = [0i32; 16 * 16];
            let mut hcr_ref = [0i32; 16 * 16];

            bgra_tile_to_ycbcr420_half(
                &src_bgra,
                fb_w,
                x0,
                y0,
                tw,
                th,
                &mut hy_simd,
                &mut hcb_simd,
                &mut hcr_simd,
            );
            simd::bgra_tile_to_ycbcr420_half_scalar(
                &src_bgra,
                fb_w,
                x0,
                y0,
                tw,
                th,
                &mut hy_ref,
                &mut hcb_ref,
                &mut hcr_ref,
            );
            assert_eq!(hy_simd, hy_ref);
            assert_eq!(hcb_simd, hcb_ref);
            assert_eq!(hcr_simd, hcr_ref);

            // Half-res inverse (opaque & transparent)
            let mut ha_plane = [0i32; 32 * 32];
            bgra_tile_to_alpha_half(&src_bgra, fb_w, x0, y0, tw, th, &mut ha_plane);

            for alpha_opt in [None, Some(&ha_plane)] {
                let mut out_simd = vec![0u8; src_bgra.len()];
                let mut out_ref = vec![0u8; src_bgra.len()];
                ycbcr420_half_to_bgra_tile(
                    &hy_simd,
                    &hcb_simd,
                    &hcr_simd,
                    alpha_opt,
                    &mut out_simd,
                    fb_w,
                    x0,
                    y0,
                    tw,
                    th,
                );
                simd::ycbcr420_half_to_bgra_tile_scalar(
                    &hy_ref,
                    &hcb_ref,
                    &hcr_ref,
                    alpha_opt,
                    &mut out_ref,
                    fb_w,
                    x0,
                    y0,
                    tw,
                    th,
                );
                assert_eq!(out_simd, out_ref);
            }

            // Quarter-res forward & inverse (opaque & transparent)
            let mut qy_simd = [0i32; 16 * 16];
            let mut qcb_simd = [0i32; 8 * 8];
            let mut qcr_simd = [0i32; 8 * 8];
            let mut qy_ref = [0i32; 16 * 16];
            let mut qcb_ref = [0i32; 8 * 8];
            let mut qcr_ref = [0i32; 8 * 8];

            bgra_tile_to_ycbcr420_quarter(
                &src_bgra,
                fb_w,
                x0,
                y0,
                tw,
                th,
                &mut qy_simd,
                &mut qcb_simd,
                &mut qcr_simd,
            );
            simd::bgra_tile_to_ycbcr420_quarter_scalar(
                &src_bgra,
                fb_w,
                x0,
                y0,
                tw,
                th,
                &mut qy_ref,
                &mut qcb_ref,
                &mut qcr_ref,
            );
            assert_eq!(qy_simd, qy_ref);
            assert_eq!(qcb_simd, qcb_ref);
            assert_eq!(qcr_simd, qcr_ref);

            let mut qa_plane = [0i32; 16 * 16];
            bgra_tile_to_alpha_quarter(&src_bgra, fb_w, x0, y0, tw, th, &mut qa_plane);
            for alpha_opt in [None, Some(&qa_plane)] {
                let mut out_simd = vec![0u8; src_bgra.len()];
                let mut out_ref = vec![0u8; src_bgra.len()];
                ycbcr420_quarter_to_bgra_tile(
                    &qy_simd,
                    &qcb_simd,
                    &qcr_simd,
                    alpha_opt,
                    &mut out_simd,
                    fb_w,
                    x0,
                    y0,
                    tw,
                    th,
                );
                simd::ycbcr420_quarter_to_bgra_tile_scalar(
                    &qy_ref,
                    &qcb_ref,
                    &qcr_ref,
                    alpha_opt,
                    &mut out_ref,
                    fb_w,
                    x0,
                    y0,
                    tw,
                    th,
                );
                assert_eq!(out_simd, out_ref);
            }
        }

        // 3. tile_equals_shifted, tile_is_opaque, count_identical_pixels, and xor_encode/decode_row.
        let mut other_bgra = src_bgra.clone();
        for &(tw, th) in &[(64u32, 64u32), (61, 47), (15, 9)] {
            assert!(tile_equals(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th));
            assert_eq!(
                tile_equals(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th),
                simd::tile_equals_scalar(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th)
            );
            assert_eq!(
                count_identical_pixels(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th),
                (tw * th) as usize
            );
        }

        // Flip every 3rd pixel and test count_identical_pixels + tile_equals
        for (i, px) in other_bgra.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            if i % 3 == 0 {
                px[1] ^= 0x55;
            }
        }
        for &(tw, th) in &[(64u32, 64u32), (61, 47), (15, 9)] {
            assert_eq!(
                tile_equals(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th),
                simd::tile_equals_scalar(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th)
            );
            assert_eq!(
                count_identical_pixels(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th),
                simd::count_identical_pixels_scalar(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th)
            );
            assert_eq!(
                tile_is_opaque(&src_bgra, fb_w, 4, 4, tw, th),
                simd::tile_is_opaque_scalar(&src_bgra, fb_w, 4, 4, tw, th)
            );
        }

        // Test opaque detection when all alphas are 255 vs. one non-255 pixel at the tail
        let mut opaque_buf = vec![255u8; (fb_w * fb_h * 4) as usize];
        assert!(tile_is_opaque(&opaque_buf, fb_w, 0, 0, 64, 64));
        assert!(tile_is_opaque(&opaque_buf, fb_w, 0, 0, 61, 47));
        // Perturb the very last pixel's alpha in a 61x47 partial tile
        let last_alpha_idx = ((46 * fb_w + 60) * 4 + 3) as usize;
        opaque_buf[last_alpha_idx] = 254;
        assert!(!tile_is_opaque(&opaque_buf, fb_w, 0, 0, 61, 47));
        assert_eq!(
            tile_is_opaque(&opaque_buf, fb_w, 0, 0, 61, 47),
            simd::tile_is_opaque_scalar(&opaque_buf, fb_w, 0, 0, 61, 47)
        );

        // Test XOR encode/decode row across non-multiple-of-32 lengths
        for len in [256usize, 244, 63, 7, 1] {
            let mut ref_simd = src_bgra[..len].to_vec();
            let mut ref_scalar = ref_simd.clone();
            let cur = &other_bgra[..len];
            let mut out_simd = Vec::new();
            let mut out_scalar = Vec::new();

            xor_encode_row(&mut ref_simd, cur, &mut out_simd);
            simd::xor_encode_row_scalar(&mut ref_scalar, cur, &mut out_scalar);
            assert_eq!(out_simd, out_scalar);
            assert_eq!(ref_simd, ref_scalar);

            let mut dec_simd = src_bgra[..len].to_vec();
            xor_decode_row(&mut dec_simd, &out_simd);
            assert_eq!(&dec_simd[..], cur);
        }

        // Test deblock_and_sao_plane SIMD vs Scalar across full-res, half-res, quarter-res, and partial block grids
        for &(pdim, bx, by, q_dc) in &[
            (64usize, 8usize, 8usize, 8i32),
            (64, 7, 5, 24),
            (32, 4, 4, 16),
            (32, 3, 2, 32),
            (16, 2, 2, 40),
            (8, 1, 1, 12),
        ] {
            let mut p_simd = vec![0i32; pdim * pdim];
            for (k, v) in p_simd.iter_mut().enumerate() {
                *v = (((k * 37) ^ ((k >> 3) * 19)) & 0xFF) as i32;
            }
            let mut p_scal = p_simd.clone();
            deblock_and_sao_plane(&mut p_simd, pdim, bx, by, q_dc);
            simd::deblock_and_sao_plane_scalar(&mut p_scal, pdim, bx, by, q_dc);
            assert_eq!(
                p_simd, p_scal,
                "deblock_and_sao_plane SIMD vs Scalar mismatch for pdim={pdim} {bx}x{by} q_dc={q_dc}"
            );
        }

        // Quick throughput sanity check comparing SIMD vs Scalar kernels.
        let iters = 2000usize;
        let sample_block = [42i32; 64];
        let t0 = Instant::now();
        let mut acc_simd = 0i32;
        for _ in 0..iters {
            let d = dct_8x8(&sample_block);
            let id = idct_8x8(&d);
            acc_simd = acc_simd.wrapping_add(id[0]);
        }
        let d_simd = t0.elapsed();

        let t1 = Instant::now();
        let mut acc_scalar = 0i32;
        for _ in 0..iters {
            let d = simd::dct_8x8_scalar(&sample_block);
            let id = simd::idct_8x8_scalar(&d);
            acc_scalar = acc_scalar.wrapping_add(id[0]);
        }
        let d_scalar = t1.elapsed();
        assert_eq!(acc_simd, acc_scalar);

        let mut y_p = [0i32; 64 * 64];
        let mut cb_p = [0i32; 32 * 32];
        let mut cr_p = [0i32; 32 * 32];
        let mut out_fb = src_bgra.clone();
        let c_iters = 400usize;
        let tc0 = Instant::now();
        for _ in 0..c_iters {
            bgra_tile_to_ycbcr420(
                &src_bgra, fb_w, 0, 0, 64, 64, &mut y_p, &mut cb_p, &mut cr_p,
            );
            ycbcr420_to_bgra_tile(&y_p, &cb_p, &cr_p, None, &mut out_fb, fb_w, 0, 0, 64, 64);
        }
        let dc_simd = tc0.elapsed();

        let tc1 = Instant::now();
        for _ in 0..c_iters {
            simd::bgra_tile_to_ycbcr420_scalar(
                &src_bgra, fb_w, 0, 0, 64, 64, &mut y_p, &mut cb_p, &mut cr_p,
            );
            simd::ycbcr420_to_bgra_tile_scalar(
                &y_p,
                &cb_p,
                &cr_p,
                None,
                &mut out_fb,
                fb_w,
                0,
                0,
                64,
                64,
            );
        }
        let dc_scalar = tc1.elapsed();
        println!(
            "SIMD vs Scalar: DCT+IDCT {:?} vs {:?} ({:.2}x), YCbCr420 {:?} vs {:?} ({:.2}x)",
            d_simd,
            d_scalar,
            d_scalar.as_secs_f64() / d_simd.as_secs_f64().max(1e-9),
            dc_simd,
            dc_scalar,
            dc_scalar.as_secs_f64() / dc_simd.as_secs_f64().max(1e-9),
        );

        // Additional kernel benchmarks: Half-res YCbCr, tile_equals, tile_is_opaque, count_identical_pixels, xor_encode/decode
        let mut hy_p = [0i32; 32 * 32];
        let mut hcb_p = [0i32; 16 * 16];
        let mut hcr_p = [0i32; 16 * 16];
        let th0 = Instant::now();
        for _ in 0..c_iters {
            bgra_tile_to_ycbcr420_half(
                &src_bgra, fb_w, 0, 0, 64, 64, &mut hy_p, &mut hcb_p, &mut hcr_p,
            );
            ycbcr420_half_to_bgra_tile(
                &hy_p,
                &hcb_p,
                &hcr_p,
                None,
                &mut out_fb,
                fb_w,
                0,
                0,
                64,
                64,
            );
        }
        let dh_simd = th0.elapsed();

        let th1 = Instant::now();
        for _ in 0..c_iters {
            simd::bgra_tile_to_ycbcr420_half_scalar(
                &src_bgra, fb_w, 0, 0, 64, 64, &mut hy_p, &mut hcb_p, &mut hcr_p,
            );
            simd::ycbcr420_half_to_bgra_tile_scalar(
                &hy_p,
                &hcb_p,
                &hcr_p,
                None,
                &mut out_fb,
                fb_w,
                0,
                0,
                64,
                64,
            );
        }
        let dh_scalar = th1.elapsed();

        // Tile opaque check (10000 tiles)
        opaque_buf[last_alpha_idx] = 255;
        let op_iters = 10_000usize;
        let top0 = Instant::now();
        let mut op_acc = 0usize;
        for _ in 0..op_iters {
            op_acc +=
                std::hint::black_box(tile_is_opaque(&opaque_buf, fb_w, 0, 0, 64, 64)) as usize;
        }
        let dop_simd = top0.elapsed();

        let top1 = Instant::now();
        for _ in 0..op_iters {
            op_acc +=
                std::hint::black_box(simd::tile_is_opaque_scalar(&opaque_buf, fb_w, 0, 0, 64, 64))
                    as usize;
        }
        let dop_scalar = top1.elapsed();
        assert_eq!(op_acc, op_iters * 2);

        // Count identical pixels (5000 tiles)
        let id_iters = 5_000usize;
        let tid0 = Instant::now();
        let mut id_acc_s = 0usize;
        for _ in 0..id_iters {
            id_acc_s += std::hint::black_box(count_identical_pixels(
                &src_bgra,
                &other_bgra,
                fb_w,
                0,
                0,
                64,
                64,
            ));
        }
        let did_simd = tid0.elapsed();

        let tid1 = Instant::now();
        let mut id_acc_r = 0usize;
        for _ in 0..id_iters {
            id_acc_r += std::hint::black_box(simd::count_identical_pixels_scalar(
                &src_bgra,
                &other_bgra,
                fb_w,
                0,
                0,
                64,
                64,
            ));
        }
        let did_scalar = tid1.elapsed();
        assert_eq!(id_acc_s, id_acc_r);

        // 1080p full-frame XOR delta encode + decode (1920x1080 * 4 = 8.29 MB, 100 frames)
        let xor_len = 1920 * 1080 * 4;
        let mut xor_ref = vec![0xAAu8; xor_len];
        let xor_cur = vec![0x55u8; xor_len];
        let mut xor_out = Vec::with_capacity(xor_len);
        let xor_iters = 100usize;
        let tx0 = Instant::now();
        for _ in 0..xor_iters {
            xor_out.clear();
            xor_encode_row(
                std::hint::black_box(&mut xor_ref),
                std::hint::black_box(&xor_cur),
                &mut xor_out,
            );
            xor_decode_row(
                std::hint::black_box(&mut xor_ref),
                std::hint::black_box(&xor_out),
            );
        }
        let dx_simd = tx0.elapsed();

        let tx1 = Instant::now();
        for _ in 0..xor_iters {
            xor_out.clear();
            simd::xor_encode_row_scalar(
                std::hint::black_box(&mut xor_ref),
                std::hint::black_box(&xor_cur),
                &mut xor_out,
            );
            simd::xor_decode_row_scalar(
                std::hint::black_box(&mut xor_ref),
                std::hint::black_box(&xor_out),
            );
        }
        let dx_scalar = tx1.elapsed();

        println!(
            "Half-res YCbCr420: {:?} vs {:?} ({:.2}x)\n\
             tile_is_opaque (10k tiles): {:?} vs {:?} ({:.2}x)\n\
             count_identical_pixels (5k tiles): {:?} vs {:?} ({:.2}x)\n\
             1080p XOR encode+decode (100 frames): {:?} vs {:?} ({:.2}x)",
            dh_simd,
            dh_scalar,
            dh_scalar.as_secs_f64() / dh_simd.as_secs_f64().max(1e-9),
            dop_simd,
            dop_scalar,
            dop_scalar.as_secs_f64() / dop_simd.as_secs_f64().max(1e-9),
            did_simd,
            did_scalar,
            did_scalar.as_secs_f64() / did_simd.as_secs_f64().max(1e-9),
            dx_simd,
            dx_scalar,
            dx_scalar.as_secs_f64() / dx_simd.as_secs_f64().max(1e-9),
        );

        // End-to-end 1080p (1920x1080) SmartTileEncoder & SmartTileDecoder benchmark:
        // 1. Full-res 1080p lossy DCT motion sequence (q = 75)
        // 2. Half-res 1080p lossy DCT motion sequence (q = 50)
        // 3. Stationary/partial UI frame diffing (95% unchanged tiles)
        let w = 1920u32;
        let h = 1080u32;
        let frames: Vec<Vec<u8>> = (0..6u32)
            .map(|step| {
                let mut buf = vec![0u8; (w * h * 4) as usize];
                for y in 0..h {
                    let row = (y * w * 4) as usize;
                    for x in 0..w {
                        let idx = row + (x * 4) as usize;
                        buf[idx] = ((x.wrapping_mul(3) + step * 11) & 0xFF) as u8;
                        buf[idx + 1] = ((y.wrapping_mul(5) + step * 7) & 0xFF) as u8;
                        buf[idx + 2] = (((x ^ y) + step * 13) & 0xFF) as u8;
                        buf[idx + 3] = 255;
                    }
                }
                buf
            })
            .collect();

        let run_e2e = |force_scalar: bool,
                       disable_gpu: bool,
                       quality: u8|
         -> (Duration, Duration, usize, usize, Vec<u8>) {
            struct OverrideReset;
            impl Drop for OverrideReset {
                fn drop(&mut self) {
                    apply_test_overrides((false, false));
                }
            }
            let _reset = OverrideReset;
            apply_test_overrides((force_scalar, disable_gpu));
            let mut enc = SmartTileEncoder::new();
            let mut dec = SmartTileDecoder::new();
            // Prime with keyframe + first motion frame
            let p0 = enc.encode(w, h, &frames[0], quality);
            let _ = dec.decode(w, h, &p0.payload).unwrap();
            let p1 = enc.encode(w, h, &frames[1], quality);
            let _ = dec.decode(w, h, &p1.payload).unwrap();

            let mut enc_time = Duration::ZERO;
            let mut dec_time = Duration::ZERO;
            let mut total_pkt_bytes = 0usize;
            let mut total_lz4_only_bytes = 0usize;
            let mut last_dec = Vec::new();
            for f in &frames[2..6] {
                let t_e = Instant::now();
                let pkt = enc.encode(w, h, f, quality);
                enc_time += t_e.elapsed();
                total_pkt_bytes += pkt.payload.len();
                let raw = decompress_lz4_bounded(&pkt.payload, MAX_DECODED_FRAME_BYTES).unwrap();
                total_lz4_only_bytes += lz4_flex::compress_prepend_size(&raw).len();

                let t_d = Instant::now();
                let (buf, _) = dec.decode_with_damage(w, h, &pkt.payload).unwrap();
                dec_time += t_d.elapsed();
                last_dec = (*buf).clone();
            }
            drop(_reset);
            (
                enc_time / 4,
                dec_time / 4,
                total_pkt_bytes / 4,
                total_lz4_only_bytes / 4,
                last_dec,
            )
        };

        let (e_full_gpu, _d_full_gpu, pkt_full_bytes, lz4_full_bytes, out_full_gpu) =
            run_e2e(false, false, 75);
        let (e_full_simd, d_full_simd, _, _, out_full_simd) = run_e2e(false, true, 75);
        let (e_full_scal, d_full_scal, _, _, out_full_scal) = run_e2e(true, true, 75);
        assert_eq!(
            out_full_simd, out_full_scal,
            "end-to-end 1080p full-res SIMD vs Scalar must be bit-identical"
        );
        assert_eq!(
            out_full_gpu, out_full_simd,
            "end-to-end 1080p full-res GPU vs SIMD must be bit-identical"
        );

        let (e_half_simd, d_half_simd, pkt_half_bytes, lz4_half_bytes, out_half_simd) =
            run_e2e(false, true, 50);
        let (e_half_scal, d_half_scal, _, _, out_half_scal) = run_e2e(true, true, 50);
        assert_eq!(
            out_half_simd, out_half_scal,
            "end-to-end 1080p half-res must be bit-identical"
        );

        // Without the GPU encoder, the "GPU" run above takes the SIMD path.
        #[cfg(feature = "gpu-encoder")]
        if let Some(eng) = gpu::global_gpu_engine() {
            if let Ok(lt) = eng.last_timing.lock() {
                println!(
                    "GPU 1080p Stage Breakdown: PCIe Upload {:?} | GPU Compute+Readback {:?} | CPU RLE+Scatter {:?}",
                    lt.0, lt.1, lt.2
                );
            }
        }
        println!(
            "1080p Full-Res Motion (per frame): Encode GPU {:?} | SIMD {:?} | Scalar {:?} (GPU {:.2}x vs Scalar, {:.2}x vs SIMD) | Decode SIMD {:?} vs Scalar {:?} ({:.2}x) | Bandwidth: {} B (rANS) vs {} B (LZ4)\n\
             1080p Half-Res Motion (per frame): Encode SIMD {:?} vs Scalar {:?} ({:.2}x) | Decode SIMD {:?} vs Scalar {:?} ({:.2}x) | Bandwidth: {} B (rANS) vs {} B (LZ4)",
            e_full_gpu, e_full_simd, e_full_scal,
            e_full_scal.as_secs_f64() / e_full_gpu.as_secs_f64().max(1e-9),
            e_full_simd.as_secs_f64() / e_full_gpu.as_secs_f64().max(1e-9),
            d_full_simd, d_full_scal, d_full_scal.as_secs_f64() / d_full_simd.as_secs_f64().max(1e-9),
            pkt_full_bytes, lz4_full_bytes,
            e_half_simd, e_half_scal, e_half_scal.as_secs_f64() / e_half_simd.as_secs_f64().max(1e-9),
            d_half_simd, d_half_scal, d_half_scal.as_secs_f64() / d_half_simd.as_secs_f64().max(1e-9),
            pkt_half_bytes, lz4_half_bytes,
        );
    }

    #[cfg(feature = "gpu-encoder")]
    #[test]
    fn gpu_compute_shaders_match_cpu_bit_for_bit() {
        let Some(engine) = gpu::SmartTileGpuEngine::try_new_any() else {
            println!("No Vulkan/GLES wgpu adapter available in test environment; skipping GPU shader test");
            return;
        };
        println!(
            "Testing SmartTile GPU compute shaders on adapter '{}' ({:?})",
            engine.adapter_name, engine.device_type
        );

        let mut rng = 0x7654_3210_fedc_ba98u64;
        let mut next_u32 = || -> u32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        // 1. Verify `batch_dct_quant_idct` and `batch_idct` against scalar `dct_8x8` + `quantize_div` + `idct_8x8`.
        let num_blocks = 256usize;
        let quant = build_quant_table(&BASE_LUMA_QUANT, 75);
        let mut in_blocks = vec![[0i32; 64]; num_blocks];
        for blk in &mut in_blocks {
            for v in blk.iter_mut() {
                *v = (next_u32() % 511) as i32 - 255;
            }
        }
        let mut gpu_q = vec![[0i32; 64]; num_blocks];
        let mut gpu_idct = vec![[0i32; 64]; num_blocks];
        assert!(engine.batch_dct_quant_idct(&in_blocks, &quant, &mut gpu_q, &mut gpu_idct));

        let mut dequant_blocks = vec![[0i32; 64]; num_blocks];
        for i in 0..num_blocks {
            let cpu_dct = simd::dct_8x8_scalar(&in_blocks[i]);
            let mut cpu_q = [0i32; 64];
            let mut cpu_deq = [0i32; 64];
            for k in 0..64 {
                let qv = quantize_div(cpu_dct[k], quant[k]);
                cpu_q[k] = qv;
                cpu_deq[k] = (qv * quant[k]).clamp(-32_768, 32_768);
            }
            let cpu_idct = simd::idct_8x8_scalar(&cpu_deq);
            assert_eq!(
                gpu_q[i], cpu_q,
                "GPU vs CPU quantized DCT block mismatch at {i}"
            );
            assert_eq!(
                gpu_idct[i], cpu_idct,
                "GPU vs CPU IDCT block mismatch at {i}"
            );
            dequant_blocks[i] = cpu_deq;
        }

        let mut gpu_idct_only = vec![[0i32; 64]; num_blocks];
        assert!(engine.batch_idct(&dequant_blocks, &mut gpu_idct_only));
        assert_eq!(
            gpu_idct_only, gpu_idct,
            "GPU batch_idct_only must match batch_dct_quant_idct"
        );

        // 2. Verify `scan_dirty_and_opaque_tiles` on a 300x200 frame (5x4 = 20 tiles, including partial edge tiles).
        let w = 300u32;
        let h = 200u32;
        let ref_fb = vec![255u8; (w * h * 4) as usize];
        let mut cur_fb = ref_fb.clone();
        // Mark tile (1, 1) dirty (opaque)
        cur_fb[((70 * w + 70) * 4) as usize] = 12;
        // Mark partial edge tile (4, 3) transparent (and dirty)
        cur_fb[((195 * w + 295) * 4 + 3) as usize] = 128;

        let flags = engine
            .scan_dirty_and_opaque_tiles(&ref_fb, &cur_fb, w, h)
            .expect("scan_dirty_and_opaque_tiles should succeed");
        let cols = w.div_ceil(TILE_SIZE) as usize;
        let rows = h.div_ceil(TILE_SIZE) as usize;
        assert_eq!(flags.len(), cols * rows);
        for ty in 0..rows {
            let y0 = (ty as u32) * TILE_SIZE;
            let th = (h - y0).min(TILE_SIZE);
            for tx in 0..cols {
                let x0 = (tx as u32) * TILE_SIZE;
                let tw = (w - x0).min(TILE_SIZE);
                let tidx = ty * cols + tx;
                let cpu_dirty = !simd::tile_equals_scalar(&ref_fb, &cur_fb, w, x0, y0, tw, th);
                let cpu_opaque = simd::tile_is_opaque_scalar(&cur_fb, w, x0, y0, tw, th);
                let gpu_dirty = (flags[tidx] & 1) != 0;
                let gpu_opaque = (flags[tidx] & 2) != 0;
                assert_eq!(gpu_dirty, cpu_dirty, "dirty mismatch at tile ({tx}, {ty})");
                assert_eq!(
                    gpu_opaque, cpu_opaque,
                    "opaque mismatch at tile ({tx}, {ty})"
                );
            }
        }

        // 3. Verify full end-to-end `encode_tiles_with_gpu` vs CPU `encode_tile_batch` bit-exactness!
        let ew = 640u32;
        let eh = 512u32;
        let make_frame = |step: u32| -> Vec<u8> {
            let mut buf = vec![0u8; (ew * eh * 4) as usize];
            for y in 0..eh {
                for x in 0..ew {
                    let idx = ((y * ew + x) * 4) as usize;
                    buf[idx] = ((x.wrapping_mul(5) + step * 13) & 0xFF) as u8;
                    buf[idx + 1] = ((y.wrapping_mul(7) + step * 9) & 0xFF) as u8;
                    buf[idx + 2] = (((x ^ y) + step * 17) & 0xFF) as u8;
                    buf[idx + 3] = 255;
                }
            }
            buf
        };
        let f0 = make_frame(0);
        let f1 = make_frame(1);
        let f2 = make_frame(2);

        // Encode sequence with GPU enabled (using `engine` directly if global_gpu_engine skipped llvmpipe)
        let (p1_cpu, p2_cpu, enc_cpu) = {
            struct OverrideReset;
            impl Drop for OverrideReset {
                fn drop(&mut self) {
                    apply_test_overrides((false, false));
                }
            }
            let _reset = OverrideReset;
            apply_test_overrides((false, true));
            let mut enc_cpu = SmartTileEncoder::new();
            let _ = enc_cpu.encode(ew, eh, &f0, 75);
            let p1_cpu = enc_cpu.encode(ew, eh, &f1, 75);
            let p2_cpu = enc_cpu.encode(ew, eh, &f2, 75);
            (p1_cpu, p2_cpu, enc_cpu)
        };

        // Now run the exact same sequence through `encode_tiles_with_gpu` using `engine`.
        let mut enc_gpu = SmartTileEncoder::new();
        let _ = enc_gpu.encode(ew, eh, &f0, 75);
        for (frame, cpu_pkt) in [(&f1, &p1_cpu), (&f2, &p2_cpu)] {
            let ecols = ew.div_ceil(TILE_SIZE) as usize;
            let erows = eh.div_ceil(TILE_SIZE) as usize;
            let mut dirty = Vec::new();
            let now = Instant::now();
            for ty in 0..erows {
                let y0 = (ty as u32) * TILE_SIZE;
                let th = (eh - y0).min(TILE_SIZE);
                for tx in 0..ecols {
                    let x0 = (tx as u32) * TILE_SIZE;
                    let tw = (ew - x0).min(TILE_SIZE);
                    let tidx = ty * ecols + tx;
                    if !tile_equals(&enc_gpu.ref_bgra, frame, ew, x0, y0, tw, th) {
                        enc_gpu.tiles[tidx].motion_streak =
                            enc_gpu.tiles[tidx].motion_streak.saturating_add(1);
                        enc_gpu.tiles[tidx].last_change = Some(now);
                        dirty.push((tx, ty, x0, y0, tw, th, tidx));
                    }
                }
            }
            enc_gpu.prev_ref_bgra.resize(frame.len(), 0);
            enc_gpu.prev_ref_bgra.copy_from_slice(&enc_gpu.ref_bgra);
            let detected_mv =
                detect_scroll_copy_rect(&enc_gpu.ref_bgra, frame, ew, eh).and_then(|op| {
                    let dx = op.dst_x as i32 - op.src_x as i32;
                    let dy = op.dst_y as i32 - op.src_y as i32;
                    if dx != 0 || dy != 0 {
                        Some((dx as i16, dy as i16))
                    } else {
                        None
                    }
                });
            let lq = build_quant_table(&BASE_LUMA_QUANT, 75);
            let cq = build_quant_table(&BASE_CHROMA_QUANT, 75);
            let mut raw_pkt = vec![PACKET_VERSION, 0, 75, 0];
            if let Some((dx, dy)) = detected_mv {
                raw_pkt[1] |= FLAG_FRAME_MV;
                raw_pkt.extend_from_slice(&dx.to_le_bytes());
                raw_pkt.extend_from_slice(&dy.to_le_bytes());
            }
            raw_pkt.extend_from_slice(&(dirty.len() as u32).to_le_bytes());
            let (used_lossy_gpu, used_lmv, _, _) = encode_tiles_with_gpu(
                &engine,
                &mut enc_gpu.ref_bgra,
                &mut enc_gpu.prev_ref_bgra,
                true,
                None,
                frame,
                &mut enc_gpu.tiles,
                ew,
                eh,
                &dirty,
                75,
                false,
                true,
                detected_mv,
                &lq,
                &cq,
                &mut raw_pkt,
                || {},
            )
            .expect("GPU batch encode should succeed");
            if used_lmv {
                raw_pkt[1] |= FLAG_PREV_REF;
            }
            let gpu_payload = compress_packet_adaptive(&raw_pkt, used_lossy_gpu);
            assert_eq!(
                gpu_payload, cpu_pkt.payload,
                "GPU compute shader encoded packet must be 100% bit-identical to CPU!"
            );
        }
        assert_eq!(
            enc_gpu.ref_bgra, enc_cpu.ref_bgra,
            "GPU and CPU reference framebuffers must match bit-for-bit!"
        );
    }

    #[test]
    fn subpixel_hpel_motion_and_rans_entropy_coding_are_bit_exact() {
        // 1. Verify 4-way interleaved rANS roundtrip across empty, constant, sparse, and dense random payloads.
        assert_eq!(
            rans::decompress_rans_bounded(&rans::compress_rans_prepend_size(&[]), 1024).unwrap(),
            Vec::<u8>::new()
        );
        let const_buf = vec![42u8; 777];
        assert_eq!(
            rans::decompress_rans_bounded(&rans::compress_rans_prepend_size(&const_buf), 1024)
                .unwrap(),
            const_buf
        );

        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut skew_buf = Vec::with_capacity(8195);
        for _ in 0..8195 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let r = (rng >> 56) as u8;
            // Realistic skewed DCT RLE symbol distribution (zeros & small tokens dominate)
            skew_buf.push(if r < 150 {
                0
            } else if r < 210 {
                1
            } else if r < 240 {
                255
            } else {
                r
            });
        }
        let rans_comp = rans::compress_rans_prepend_size(&skew_buf);
        let lz4_comp = lz4_flex::compress_prepend_size(&skew_buf);
        assert!(
            rans_comp.len() < lz4_comp.len(),
            "expected rANS ({} B) to compress skewed DCT distribution smaller than LZ4 ({} B)",
            rans_comp.len(),
            lz4_comp.len()
        );
        assert_eq!(
            rans::decompress_rans_bounded(&rans_comp, 16384).unwrap(),
            skew_buf
        );

        // 2. Verify fractional half-pixel (`1.5 px`, `-2.5 px`) diagonal panning video across GPU, AVX2 SIMD, and Scalar!
        let w = 640u32;
        let h = 512u32;
        let world_w = (w * 2 + 128) as usize;
        let world_h = (h * 2 + 128) as usize;
        let mut world = vec![0u8; world_w * world_h * 3];
        for wy in 0..world_h {
            for wx in 0..world_w {
                let idx = (wy * world_w + wx) * 3;
                let v0 = (((wx * 3 + wy * 5) >> 1) & 0xFF) as u8;
                let v1 = (((wx ^ wy) >> 1) & 0xFF) as u8;
                let v2 = (((wx * 7).wrapping_sub(wy * 3) >> 2) & 0xFF) as u8;
                world[idx] = v0;
                world[idx + 1] = v1;
                world[idx + 2] = v2;
            }
        }
        // Sample `world` at half-pixel shifts `(step * 3, step * 5)` (i.e. +1.5 px, +2.5 px per frame!)
        let sample_hpel_frame = |step: usize| -> Vec<u8> {
            let ox = 32 + step * 3;
            let oy = 32 + step * 5;
            let mut fb = vec![0u8; (w * h * 4) as usize];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let wx = ox + x * 2;
                    let wy = oy + y * 2;
                    let widx = (wy * world_w + wx) * 3;
                    let didx = (y * w as usize + x) * 4;
                    fb[didx] = world[widx];
                    fb[didx + 1] = world[widx + 1];
                    fb[didx + 2] = world[widx + 2];
                    fb[didx + 3] = 255;
                }
            }
            fb
        };

        let f0 = sample_hpel_frame(0);
        let f1 = sample_hpel_frame(1);
        let f2 = sample_hpel_frame(2);

        let (p1_scal, p2_scal, enc_scal, p1_simd, p2_simd, enc_simd) = {
            struct OverrideReset;
            impl Drop for OverrideReset {
                fn drop(&mut self) {
                    apply_test_overrides((false, false));
                }
            }
            let _reset = OverrideReset;
            apply_test_overrides((true, true));
            let mut enc_scal = SmartTileEncoder::new();
            let _ = enc_scal.encode(w, h, &f0, 75);
            let p1_scal = enc_scal.encode(w, h, &f1, 75);
            let p2_scal = enc_scal.encode(w, h, &f2, 75);

            apply_test_overrides((false, true));
            let mut enc_simd = SmartTileEncoder::new();
            let _ = enc_simd.encode(w, h, &f0, 75);
            let p1_simd = enc_simd.encode(w, h, &f1, 75);
            let p2_simd = enc_simd.encode(w, h, &f2, 75);
            (p1_scal, p2_scal, enc_scal, p1_simd, p2_simd, enc_simd)
        };

        assert_eq!(
            p1_simd.payload, p1_scal.payload,
            "Half-pel SIMD vs Scalar packet 1 mismatch"
        );
        assert_eq!(
            p2_simd.payload, p2_scal.payload,
            "Half-pel SIMD vs Scalar packet 2 mismatch"
        );
        assert_eq!(enc_simd.ref_bgra, enc_scal.ref_bgra);

        let mut dec_clean = SmartTileDecoder::new();
        let mut enc_gpu = SmartTileEncoder::new();
        let p0_gpu = enc_gpu.encode(w, h, &f0, 75);
        let d0 = dec_clean.decode(w, h, &p0_gpu.payload).unwrap();
        assert_eq!(
            d0, enc_gpu.ref_bgra,
            "Decoded frame 0 must match GPU encoder reference"
        );

        let p1_gpu = enc_gpu.encode(w, h, &f1, 75);
        let d1 = dec_clean.decode(w, h, &p1_gpu.payload).unwrap();
        assert_eq!(
            d1, enc_gpu.ref_bgra,
            "Decoded frame 1 must match GPU encoder reference"
        );

        let p2_gpu = enc_gpu.encode(w, h, &f2, 75);
        let d2 = dec_clean.decode(w, h, &p2_gpu.payload).unwrap();

        assert_eq!(
            p1_gpu.payload, p1_simd.payload,
            "Half-pel GPU vs SIMD packet 1 mismatch"
        );
        assert_eq!(
            p2_gpu.payload, p2_simd.payload,
            "Half-pel GPU vs SIMD packet 2 mismatch"
        );
        assert_eq!(
            d2, enc_gpu.ref_bgra,
            "Decoded frame 2 must match GPU encoder reference"
        );
        assert_eq!(
            d2, enc_scal.ref_bgra,
            "Decoded frame 2 must match Scalar encoder reference"
        );

        // Verify that the lossy half-pel packets actually engaged two-stage LZ4 + rANS entropy coding!
        let hdr1 = u32::from_le_bytes([
            p1_gpu.payload[0],
            p1_gpu.payload[1],
            p1_gpu.payload[2],
            p1_gpu.payload[3],
        ]);
        assert_ne!(
            hdr1 & rans::RANS_MAGIC_BIT,
            0,
            "Expected lossy SmartTilePacket to select LZ4 + 4-way rANS compression"
        );
    }

    #[cfg(feature = "gpu-encoder")]
    #[test]
    fn vram_static_ui_tile_beside_playing_video_settles_without_idle() {
        let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
            eprintln!("Skipping VRAM settle test: no wgpu adapter available");
            return;
        };
        let (w, h) = (1920u32, 1080u32);
        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("test_vram_settle_tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let upload = |bgra: &[u8]| {
            engine.queue().write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bgra,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        };
        let frame = vram::GpuTextureFrame {
            engine: Arc::clone(&engine),
            texture: tex.clone(),
            view,
            crop_x: 0,
            crop_y: 0,
            width: w,
            height: h,
            rb_swizzle: false,
            external_memory: false,
        };
        let make_frame = |video_seed: u32, ui_phase: u32| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            let mut rng = video_seed.wrapping_mul(2_654_435_761).wrapping_add(1);
            for y in 0..h {
                for x in 0..w {
                    let idx = ((y * w + x) * 4) as usize;
                    let px = if x >= 384 && y >= 192 {
                        rng = rng.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                        let n = (rng >> 24) as u8;
                        [
                            n,
                            (n / 2).wrapping_add(x as u8),
                            (n / 3).wrapping_add(y as u8),
                        ]
                    } else if ui_phase > 0 && (64..128).contains(&x) && (64..128).contains(&y) {
                        let on = ((x + ui_phase) * 7 + y * 3) % 5 < 2;
                        if on {
                            [250, 250, 250]
                        } else {
                            [20, 30, 40]
                        }
                    } else {
                        [35, 35, 40]
                    };
                    buf[idx..idx + 4].copy_from_slice(&[px[0], px[1], px[2], 255]);
                }
            }
            buf
        };

        let cols = w.div_ceil(TILE_SIZE) as usize;
        let ui_tidx = cols + 1;
        let mut enc = SmartTileEncoder::new();
        enc.enable_test_clock();
        let mut dec = SmartTileDecoder::new();
        let mut step = |enc: &mut SmartTileEncoder, src: &[u8]| -> Vec<u8> {
            upload(src);
            enc.advance_test_clock(Duration::from_millis(16));
            let pkt = enc.encode_gpu_texture(&frame, 50).unwrap();
            dec.decode(w, h, &pkt.payload).unwrap().to_vec()
        };

        for i in 0..3 {
            step(&mut enc, &make_frame(i, 0));
        }
        // 1. Single-frame UI update mid-playback stays immediately lossless on VRAM too.
        step(&mut enc, &make_frame(3, 1));
        assert!(enc.vram_resident);
        assert!(
            !enc.tiles[ui_tidx].is_lossy(),
            "single-frame static UI tile outside video must stay lossless (VRAM)"
        );
        // 2. A second consecutive change enters lossy mode and settles without idle.
        step(&mut enc, &make_frame(4, 2));
        assert!(enc.tiles[ui_tidx].is_lossy());
        let changed_at = enc.tiles[ui_tidx].last_change;
        for i in 5..8 {
            step(&mut enc, &make_frame(i, 2));
            assert_eq!(
                enc.tiles[ui_tidx].last_change, changed_at,
                "unchanged lossy UI tile was treated as dirty (VRAM)"
            );
        }
        enc.advance_test_clock(SETTLED_REFINE_DELAY + Duration::from_millis(20));
        let src = make_frame(8, 2);
        let out = step(&mut enc, &src);
        assert!(
            !enc.tiles[ui_tidx].is_lossy(),
            "UI tile should be refined (VRAM)"
        );
        for y in 64..128usize {
            let off = (y * w as usize + 64) * 4;
            assert_eq!(
                out[off..off + 256],
                src[off..off + 256],
                "UI row {y} not lossless"
            );
        }
        // Remaining lossy video converges bit-exactly via idle refresh.
        while let Some(pkt) =
            enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            let _ = dec.decode(w, h, &pkt.payload).unwrap();
        }
        assert!(*dec.bgra == src, "VRAM stream must converge losslessly");
    }

    #[cfg(feature = "gpu-encoder")]
    #[test]
    fn vram_resident_gpu_texture_encoding_is_bit_exact_and_zero_cpu_buffer() {
        let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
            eprintln!("Skipping VRAM texture test: no wgpu adapter available");
            return;
        };

        let (crop_x, crop_y) = (16u32, 12u32);
        let (w, h) = (1600u32, 1024u32);
        let (tex_w, tex_h) = (w + crop_x + 8, h + crop_y + 8);

        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("test_vram_win_tex"),
            size: wgpu::Extent3d {
                width: tex_w,
                height: tex_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let upload_window_to_tex = |win_bgra: &[u8]| {
            let mut padded = vec![77u8; (tex_w * tex_h * 4) as usize];
            for y in 0..h as usize {
                let s = y * (w as usize) * 4;
                let d = ((crop_y as usize + y) * (tex_w as usize) + (crop_x as usize)) * 4;
                padded[d..d + (w as usize) * 4].copy_from_slice(&win_bgra[s..s + (w as usize) * 4]);
            }
            engine.queue().write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &padded,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(tex_w * 4),
                    rows_per_image: Some(tex_h),
                },
                wgpu::Extent3d {
                    width: tex_w,
                    height: tex_h,
                    depth_or_array_layers: 1,
                },
            );
        };

        let make_scene = |shift_x: i32, shift_y: i32| -> Vec<u8> {
            let mut fb = vec![0u8; (w * h * 4) as usize];
            for y in 0..h as i32 {
                for x in 0..w as i32 {
                    let idx = ((y as u32 * w + x as u32) * 4) as usize;
                    // Top-left 128x128: solid UI header; bottom-right 64x64: translucent alpha badge
                    if x < 128 && y < 128 {
                        fb[idx] = 40;
                        fb[idx + 1] = 44;
                        fb[idx + 2] = 52;
                        fb[idx + 3] = 255;
                    } else if x >= (w as i32 - 64) && y >= (h as i32 - 64) {
                        let a = 180u8;
                        fb[idx] = (((x + shift_x) * 3) as u8).min(a);
                        fb[idx + 1] = (((y + shift_y) * 5) as u8).min(a);
                        fb[idx + 2] = 120u8.min(a);
                        fb[idx + 3] = a;
                    } else {
                        let sx = (x + shift_x).rem_euclid(512);
                        let sy = (y + shift_y).rem_euclid(512);
                        fb[idx] = ((sx * 5 + sy * 3) & 0xFF) as u8;
                        fb[idx + 1] = (((sx * 7) ^ (sy * 11)) & 0xFF) as u8;
                        fb[idx + 2] = ((sx * 13 + sy * 17) & 0xFF) as u8;
                        fb[idx + 3] = 255;
                    }
                }
            }
            fb
        };

        let gpu_frame = vram::GpuTextureFrame {
            engine: Arc::clone(&engine),
            texture: tex.clone(),
            view,
            crop_x,
            crop_y,
            width: w,
            height: h,
            rb_swizzle: false,
            external_memory: false,
        };

        let assert_frames_eq = |got: &[u8], exp: &[u8], label: &str| {
            assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
            if got != exp {
                for i in (0..got.len()).step_by(4) {
                    if got[i..i + 4] != exp[i..i + 4] {
                        let px_idx = (i / 4) as u32;
                        let x = px_idx % w;
                        let y = px_idx / w;
                        panic!(
                            "{label}: first pixel mismatch at ({x}, {y}) tile=({}, {}): got={:?} exp={:?}",
                            x / 64,
                            y / 64,
                            &got[i..i + 4],
                            &exp[i..i + 4]
                        );
                    }
                }
            }
        };

        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();

        // 1. Keyframe (solid + lossless + alpha)
        let f0 = make_scene(0, 0);
        upload_window_to_tex(&f0);
        let pkt0 = enc.encode_gpu_texture(&gpu_frame, 75).unwrap();
        assert!(pkt0.is_keyframe);
        assert_eq!(
            enc.ref_bgra.capacity(),
            0,
            "CPU ref_bgra must stay unallocated"
        );
        assert_eq!(
            enc.source_bgra.capacity(),
            0,
            "CPU source_bgra must stay unallocated"
        );
        let dec0 = dec.decode(w, h, &pkt0.payload).unwrap().to_vec();
        assert_frames_eq(&dec0, &f0, "Keyframe");

        // 2. Small 1-tile cursor blink update
        let mut f_cursor = f0.clone();
        for py in 16..32 {
            for px in 16..24 {
                let idx = ((py * w + px) * 4) as usize;
                f_cursor[idx..idx + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
        upload_window_to_tex(&f_cursor);
        let pkt_cur = enc.encode_gpu_texture(&gpu_frame, 75).unwrap();
        assert_eq!(pkt_cur.dirty_tiles, 1);
        let dec_cur = dec.decode(w, h, &pkt_cur.payload).unwrap().to_vec();
        assert_frames_eq(&dec_cur, &f_cursor, "Single-tile UI update");

        // 3. Vertical scroll (+32 px) -> exercises GPU scroll detector + MV_SKIP
        let mut f_scroll = f_cursor.clone();
        let stride = (w * 4) as usize;
        for y in (160..(h as usize - 96)).rev() {
            let src = (y - 32) * stride + 128 * 4;
            let dst = y * stride + 128 * 4;
            let len = (w as usize - 256) * 4;
            f_scroll.copy_within(src..src + len, dst);
        }
        upload_window_to_tex(&f_scroll);
        let pkt_scr = enc.encode_gpu_texture(&gpu_frame, 75).unwrap();
        assert!(
            pkt_scr.had_copy_rect,
            "Expected GPU scroll summary to detect vertical scroll"
        );
        let dec_scr = dec.decode(w, h, &pkt_scr.payload).unwrap().to_vec();
        let vram_ref_scr = enc
            .vram_state
            .as_ref()
            .unwrap()
            .download_ref_bgra()
            .unwrap();
        assert_frames_eq(
            &dec_scr,
            &vram_ref_scr,
            "Zero drift after GPU scroll encode",
        );

        // 4. Full-res (Q=75), Half-res (Q=50), and Quarter-res (Q=26) motion frames + 1/2-pel local MV!
        let mut last_src = f_scroll;
        for &(step, q) in &[(1, 75u8), (2, 75u8), (3, 50u8), (4, 26u8), (5, 78u8)] {
            last_src = make_scene(step * 5, step * 3);
            upload_window_to_tex(&last_src);
            let pkt = enc.encode_gpu_texture(&gpu_frame, q).unwrap();
            assert!(pkt.used_lossy);
            assert_eq!(enc.ref_bgra.capacity(), 0);
            assert_eq!(enc.source_bgra.capacity(), 0);
            let dec_frame = dec.decode(w, h, &pkt.payload).unwrap().to_vec();
            let vram_ref = enc
                .vram_state
                .as_ref()
                .unwrap()
                .download_ref_bgra()
                .unwrap();
            assert_frames_eq(
                &dec_frame,
                &vram_ref,
                &format!("VRAM vs Decoder step={step} Q={q}"),
            );
        }

        // 5. Progressive idle lossless refresh directly from VRAM -> 100% bit-identical to `last_src`!
        assert!(enc.has_pending_lossless_refresh());
        let mut chunks = 0usize;
        let mut latest_dec = Vec::new();
        while let Some(ref_pkt) = enc.encode_lossless_refresh(48, 256 * 1024) {
            latest_dec = dec.decode(w, h, &ref_pkt.payload).unwrap();
            chunks += 1;
            assert!(chunks <= 64);
        }
        assert!(!enc.has_pending_lossless_refresh());
        assert_eq!(enc.ref_bgra.capacity(), 0);
        assert_eq!(enc.source_bgra.capacity(), 0);
        let vram_final = enc
            .vram_state
            .as_ref()
            .unwrap()
            .download_ref_bgra()
            .unwrap();
        assert_frames_eq(
            &latest_dec,
            &last_src,
            "Final idle lossless refresh (decoder)",
        );
        assert_frames_eq(
            &vram_final,
            &last_src,
            "Final idle lossless refresh (VRAM ref)",
        );
    }

    #[test]
    fn packed_plane_encoder_matches_unpacked() {
        let mut rng = 0x1234_5678u32;
        let mut next = || {
            rng = rng.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            rng >> 8
        };
        for (bx, by) in [(8usize, 8usize), (4, 4), (3, 5), (8, 3), (1, 1), (7, 8)] {
            for density in [0u32, 2, 10, 60] {
                let count = bx * by;
                let mut words = vec![0i32; count * 32];
                let mut blocks = vec![[0i32; 64]; count];
                for b in 0..count {
                    for c in 0..64 {
                        let v = if c == 0 {
                            (next() % 2001) as i32 - 1000
                        } else if next() % 100 < density {
                            let mag = if next() % 10 == 0 { 3000 } else { 40 };
                            (next() % (2 * mag + 1)) as i32 - mag as i32
                        } else {
                            0
                        };
                        blocks[b][c] = v;
                        let w = &mut words[b * 32 + c / 2];
                        let bits = (v as i16 as u16 as u32) << (16 * (c % 2));
                        *w = (*w as u32 | bits) as i32;
                    }
                }
                let mut expected = Vec::new();
                encode_plane_qblocks(&mut blocks, bx, by, &mut expected);
                let mut got = Vec::new();
                encode_plane_packed(&words, bx, by, &mut got);
                assert_eq!(got, expected, "{bx}x{by} density {density}");
            }
        }
    }

    #[cfg(all(feature = "gpu-encoder", unix))]
    #[test]
    fn partial_tile_half_and_quarter_res_zero_drift_across_cpu_and_all_gpus() {
        use std::os::unix::fs::MetadataExt;

        // Non-multiple-of-64 HiDPI dimensions: right edge has `tw = 30`, bottom edge has `th = 32`
        // (matching `2560x1440` where `1440 % 64 == 32`).
        let (w, h) = (1630u32, 1056u32);
        let make_frame = |step: i32| -> Vec<u8> {
            let mut fb = vec![0u8; (w * h * 4) as usize];
            for y in 0..h as i32 {
                for x in 0..w as i32 {
                    let idx = ((y as u32 * w + x as u32) * 4) as usize;
                    let sx = (x + step * 7).rem_euclid(512);
                    let sy = (y + step * 5).rem_euclid(512);
                    fb[idx] = ((sx * 9 + sy * 5) & 0xFF) as u8;
                    fb[idx + 1] = (((sx * 11) ^ (sy * 13)) & 0xFF) as u8;
                    fb[idx + 2] = ((sx * 17 + sy * 19 + step * 23) & 0xFF) as u8;
                    fb[idx + 3] = 255;
                }
            }
            fb
        };

        // 1. Verify CPU encoder vs scalar/SIMD decoder has zero drift and exact lossless refresh.
        {
            let mut enc = SmartTileEncoder::new();
            let mut dec_simd = SmartTileDecoder::new();
            let mut dec_scalar = SmartTileDecoder::new();
            let mut last = Vec::new();
            for &(step, q) in &[(0, 78u8), (1, 78), (2, 50), (3, 24), (4, 50)] {
                last = make_frame(step);
                let pkt = enc.encode(w, h, &last, q);
                let d_simd = dec_simd.decode(w, h, &pkt.payload).unwrap();
                FORCE_SCALAR.set(true);
                let d_scalar = dec_scalar.decode(w, h, &pkt.payload).unwrap();
                FORCE_SCALAR.set(false);
                assert_eq!(
                    d_simd.as_slice(),
                    d_scalar.as_slice(),
                    "CPU SIMD vs scalar decode mismatch at step={step} Q={q}"
                );
                assert_eq!(
                    d_simd.as_slice(),
                    enc.ref_bgra.as_slice(),
                    "CPU encoder ref vs decoder mismatch at step={step} Q={q}"
                );
            }
            let mut final_dec = Vec::new();
            while let Some(rpkt) = enc.encode_lossless_refresh(64, 512 * 1024) {
                final_dec = dec_simd.decode(w, h, &rpkt.payload).unwrap().to_vec();
            }
            assert_eq!(
                final_dec, last,
                "CPU partial-tile stream failed to converge losslessly"
            );
        }

        // 2. Verify every available hardware DRM render node (both discrete and integrated GPUs,
        // e.g. AMD wave64 and Intel SIMD16/32) maintains zero VRAM reference drift across
        // Full-Res (`Q=78`), Half-Res (`Q=50`), and Quarter-Res (`Q=24`).
        let mut engines: Vec<(String, Arc<gpu::SmartTileGpuEngine>)> = Vec::new();
        if let Ok(entries) = std::fs::read_dir("/dev/dri") {
            let mut paths: Vec<_> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("renderD"))
                })
                .collect();
            paths.sort();
            for path in paths {
                if let Ok(meta) = std::fs::metadata(&path) {
                    if let Some(eng) = gpu::engine_for_drm_dev(meta.rdev()) {
                        engines.push((path.display().to_string(), eng));
                    }
                }
            }
        }
        if engines.is_empty() {
            if let Some(eng) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
                engines.push(("fallback".into(), eng));
            }
        }

        for (label, engine) in engines {
            let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("test_partial_vram"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Bgra8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let gpu_frame = vram::GpuTextureFrame {
                engine: Arc::clone(&engine),
                texture: tex.clone(),
                view,
                crop_x: 0,
                crop_y: 0,
                width: w,
                height: h,
                rb_swizzle: false,
                external_memory: false,
            };

            let mut enc = SmartTileEncoder::new();
            let mut dec = SmartTileDecoder::new();
            let mut last = Vec::new();
            for &(step, q) in &[(0, 78u8), (1, 78), (2, 50), (3, 24), (4, 50)] {
                last = make_frame(step);
                engine.queue().write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &last,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 4),
                        rows_per_image: Some(h),
                    },
                    wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
                let pkt = enc.encode_gpu_texture(&gpu_frame, q).unwrap();
                let dec_bgra = dec.decode(w, h, &pkt.payload).unwrap();
                let vram_ref = enc
                    .vram_state
                    .as_ref()
                    .unwrap()
                    .download_ref_bgra()
                    .unwrap();
                if dec_bgra.as_slice() != vram_ref.as_slice() {
                    for i in (0..last.len()).step_by(4) {
                        if dec_bgra[i..i + 4] != vram_ref[i..i + 4] {
                            let px = (i / 4) as u32;
                            panic!(
                                "VRAM drift on {label} at step={step} Q={q} pixel ({}, {}): dec={:?} vram_ref={:?}",
                                px % w,
                                px / w,
                                &dec_bgra[i..i + 4],
                                &vram_ref[i..i + 4]
                            );
                        }
                    }
                }
            }

            let mut latest_dec = Vec::new();
            while let Some(rpkt) = enc.encode_lossless_refresh(64, 512 * 1024) {
                latest_dec = dec.decode(w, h, &rpkt.payload).unwrap().to_vec();
            }
            assert_eq!(
                latest_dec, last,
                "VRAM idle lossless refresh failed to converge bit-identically on {label}"
            );
        }
    }

    #[test]
    fn lossy_resize_keyframes_shrink_bandwidth_and_refine_losslessly() {
        let make_textured_frame = |w: u32, h: u32, seed: u32| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 4) as usize;
                    // Smooth gradients + fine texture so lossless is large while DCT compresses well.
                    let wave = (((x + seed) * 3) ^ ((y + seed) * 5)) & 0x3F;
                    buf[i] = ((x * 255 / w.max(1)) as u8).wrapping_add(wave as u8);
                    buf[i + 1] = ((y * 255 / h.max(1)) as u8).wrapping_add((wave / 2) as u8);
                    buf[i + 2] = (((x + y) * 127 / (w + h).max(1)) as u8).wrapping_add(30);
                    buf[i + 3] = 255;
                }
            }
            buf
        };

        // 1. Congested single resize (quality <= RESIZE_CONGESTED_QUALITY) immediately uses lossy DCT intra.
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();
        let f0 = make_textured_frame(320, 240, 0);
        let p0 = enc.encode(320, 240, &f0, 80);
        assert!(p0.is_keyframe && !p0.used_lossy);
        assert_eq!(
            dec.decode(320, 240, &p0.payload).unwrap().as_slice(),
            f0.as_slice()
        );

        let f1 = make_textured_frame(384, 256, 7);
        let p_congested = enc.encode(384, 256, &f1, 48);
        assert!(p_congested.is_keyframe);
        assert!(
            p_congested.used_lossy,
            "congested resize should use lossy DCT intra"
        );
        let dec1 = dec.decode(384, 256, &p_congested.payload).unwrap().to_vec();
        assert_eq!(dec1.len(), f1.len());

        // Compare payload size against a fresh lossless keyframe of the same frame.
        let mut lossless_enc = SmartTileEncoder::new();
        let p_lossless = lossless_enc.encode(384, 256, &f1, 80);
        assert!(
            p_congested.payload.len() * 2 < p_lossless.payload.len(),
            "lossy resize keyframe ({} B) should be much smaller than lossless ({} B)",
            p_congested.payload.len(),
            p_lossless.payload.len()
        );

        // Idle lossless refresh must converge to bit-identical pixels.
        assert!(enc.has_pending_lossless_refresh());
        let mut latest = dec1;
        while let Some(rpkt) = enc.encode_lossless_refresh(64, 512 * 1024) {
            latest = dec.decode(384, 256, &rpkt.payload).unwrap().to_vec();
        }
        assert_eq!(
            latest, f1,
            "idle refresh after lossy resize must be bit-exact"
        );

        // 2. Rapid consecutive resizes even at high quality (80) switch to lossy DCT intra.
        let mut enc2 = SmartTileEncoder::new();
        let mut dec2 = SmartTileDecoder::new();
        let a = make_textured_frame(256, 192, 1);
        let b = make_textured_frame(320, 240, 2);
        let c = make_textured_frame(384, 288, 3);
        let pa = enc2.encode(256, 192, &a, 80);
        let pb = enc2.encode(320, 240, &b, 80);
        let pc = enc2.encode(384, 288, &c, 80);
        assert!(!pa.used_lossy);
        assert!(
            !pb.used_lossy,
            "first resize at high quality stays lossless"
        );
        assert!(
            pc.is_keyframe && pc.used_lossy,
            "rapid second resize becomes lossy"
        );
        let _ = dec2.decode(256, 192, &pa.payload).unwrap();
        let _ = dec2.decode(320, 240, &pb.payload).unwrap();
        let mut latest2 = dec2.decode(384, 288, &pc.payload).unwrap().to_vec();
        while let Some(rpkt) = enc2.encode_lossless_refresh(64, 512 * 1024) {
            latest2 = dec2.decode(384, 288, &rpkt.payload).unwrap().to_vec();
        }
        assert_eq!(latest2, c);
    }

    #[test]
    fn resize_preserves_unchanged_2d_overlap_on_grow_and_shrink() {
        // Generate a deterministic textured canvas so cropping/expanding preserves exact top-left pixels.
        let sample_canvas = |w: u32, h: u32| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 4) as usize;
                    buf[i] = ((x * 7 + y * 3) & 0xFF) as u8;
                    buf[i + 1] = (((x * 5) ^ (y * 11)) & 0xFF) as u8;
                    buf[i + 2] = ((x + y * 13) & 0xFF) as u8;
                    buf[i + 3] = 255;
                }
            }
            buf
        };

        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();

        // Initial 256x192 (4x3 = 12 tiles)
        let f0 = sample_canvas(256, 192);
        let p0 = enc.encode(256, 192, &f0, 80);
        assert_eq!(p0.dirty_tiles, 12);
        assert_eq!(
            dec.decode(256, 192, &p0.payload).unwrap().as_slice(),
            f0.as_slice()
        );

        // Grow to 320x256 (5x4 = 20 tiles): top-left 12 tiles are identical -> only 8 new tiles sent!
        let f1 = sample_canvas(320, 256);
        let p1 = enc.encode(320, 256, &f1, 80);
        assert!(p1.is_keyframe);
        assert_eq!(
            p1.dirty_tiles, 8,
            "unchanged top-left 4x3 tiles should be skipped on grow"
        );
        assert_eq!(
            dec.decode(320, 256, &p1.payload).unwrap().as_slice(),
            f1.as_slice()
        );

        // Shrink to 200x150 (non-64-aligned, 4x3 = 12 tiles): every remaining pixel is unchanged -> 0 dirty tiles!
        let f2 = sample_canvas(200, 150);
        let p2 = enc.encode(200, 150, &f2, 80);
        assert!(p2.is_keyframe);
        assert_eq!(
            p2.dirty_tiles, 0,
            "shrinking to an unchanged top-left crop should send 0 tiles"
        );
        assert_eq!(
            dec.decode(200, 150, &p2.payload).unwrap().as_slice(),
            f2.as_slice()
        );

        // Grow back from non-64-aligned 200x150 to 270x200 (5x4 = 20 tiles) at congested Q=45:
        // top-left 3x2 = 6 full tiles inside (0..200, 0..150) are unchanged and skipped,
        // while newly exposed + partial edge tiles are lossy DCT intra and refine bit-identically.
        let f3 = sample_canvas(270, 200);
        let p3 = enc.encode(270, 200, &f3, 45);
        assert!(p3.is_keyframe && p3.used_lossy);
        assert_eq!(
            p3.dirty_tiles, 14,
            "only newly exposed and partial edge tiles (20 - 6 = 14) should be sent"
        );
        let mut latest = dec.decode(270, 200, &p3.payload).unwrap().to_vec();
        while let Some(rpkt) = enc.encode_lossless_refresh(64, 512 * 1024) {
            latest = dec.decode(270, 200, &rpkt.payload).unwrap().to_vec();
        }
        assert_eq!(
            latest, f3,
            "idle refresh after overlap-preserving lossy resize must be bit-exact"
        );
    }

    #[test]
    fn explicit_resizing_hint_makes_first_resize_lossy_even_at_high_quality() {
        let make_frame = |w: u32, h: u32, seed: u32| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 4) as usize;
                    buf[i] = ((x * 3 + seed) & 0xFF) as u8;
                    buf[i + 1] = ((y * 5 + seed) & 0xFF) as u8;
                    buf[i + 2] = (((x ^ y) + seed) & 0xFF) as u8;
                    buf[i + 3] = 255;
                }
            }
            buf
        };

        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();
        let f0 = make_frame(256, 192, 0);
        let p0 = enc.encode(256, 192, &f0, 80);
        assert!(!p0.used_lossy);
        let _ = dec.decode(256, 192, &p0.payload).unwrap();

        enc.set_resizing(true);
        let f1 = make_frame(320, 256, 17);
        let p1 = enc.encode(320, 256, &f1, 80);
        assert!(p1.is_keyframe);
        assert!(
            p1.used_lossy,
            "first resize while resizing=true should immediately use lossy DCT intra"
        );
        let mut latest = dec.decode(320, 256, &p1.payload).unwrap().to_vec();
        enc.set_resizing(false);
        while let Some(rpkt) = enc.encode_lossless_refresh(64, 512 * 1024) {
            latest = dec.decode(320, 256, &rpkt.payload).unwrap().to_vec();
        }
        assert_eq!(latest, f1);
    }

    #[test]
    fn scc_solid_palette_cache_and_text_ramp_roundtrip_and_band_parity() {
        // Non-multiple-of-64 grid: 9x6 = 54 tiles (>= 48 tiles and >= 4 rows so multi-threaded
        // horizontal band workers and per-row RowColorCache both run!).
        let (w, h) = (540u32, 330u32);
        let cols = w.div_ceil(TILE_SIZE) as usize;
        let rows = h.div_ceil(TILE_SIZE) as usize;

        let make_scc_frame = |variant: u32| -> Vec<u8> {
            let mut fb = vec![0u8; (w * h * 4) as usize];
            let bg = if variant == 0 {
                [0x1e, 0x1e, 0x1e, 255]
            } else {
                [0xf7, 0xf5, 0xf4, 255]
            };
            let fg = if variant == 0 {
                [0xd6, 0x9c, 0x56, 255]
            } else {
                [0x24, 0x1e, 0x1a, 255]
            };
            for ty in 0..rows {
                let y0 = (ty as u32) * TILE_SIZE;
                let th = (h - y0).min(TILE_SIZE);
                for tx in 0..cols {
                    let x0 = (tx as u32) * TILE_SIZE;
                    let tw = (w - x0).min(TILE_SIZE);
                    let kind = (tx + ty * 2 + variant as usize) % 6;
                    for py in 0..th {
                        for px in 0..tw {
                            let idx = (((y0 + py) * w + (x0 + px)) * 4) as usize;
                            let c = match kind {
                                // 0: Opaque solid
                                0 => bg,
                                // 1: Translucent premultiplied solid
                                1 => [40, 60, 80, 160],
                                // 2: 2-color crisp border/panel (1-bit palette)
                                2 => {
                                    if px == 0 || py == 0 || px == 16 {
                                        fg
                                    } else {
                                        bg
                                    }
                                }
                                // 3: 4-color UI badge (2-bit palette, inherits bg & fg from row cache)
                                3 => match (px / 8 + py / 8) % 4 {
                                    0 => bg,
                                    1 => fg,
                                    2 => [0x3c, 0x3c, 0x3c, 255],
                                    _ => [0xb0, 0xc9, 0x4e, 255],
                                },
                                // 4: 11-color syntax icon (4-bit palette)
                                4 => {
                                    if px < 44 && py < 44 && (px % 4 == 0) && (py % 4 == 0) {
                                        let k = ((px / 4 + py / 4) % 10) as u8;
                                        [20 + k * 20, 40 + k * 15, 220 - k * 15, 255]
                                    } else {
                                        bg
                                    }
                                }
                                // 5: Antialiased text ramp (> 20 unique intermediate shades due to ±2 gamma tweak)
                                _ => {
                                    if (6..56).contains(&px)
                                        && (8..52).contains(&py)
                                        && (py % 12 < 8)
                                        && (px % 7 >= 2)
                                    {
                                        let t = ((px * 3 + py * 5) % 15 + 1).min(15);
                                        let inv = 15 - t;
                                        let mut b = (((bg[0] as u32 * inv + fg[0] as u32 * t)
                                            * 4369
                                            + 32768)
                                            >> 16)
                                            as u8;
                                        let g = (((bg[1] as u32 * inv + fg[1] as u32 * t) * 4369
                                            + 32768)
                                            >> 16)
                                            as u8;
                                        let r = (((bg[2] as u32 * inv + fg[2] as u32 * t) * 4369
                                            + 32768)
                                            >> 16)
                                            as u8;
                                        if (2..14).contains(&t) && (px & 1) == 0 {
                                            b = b.saturating_add(2);
                                        }
                                        [b, g, r, 255]
                                    } else {
                                        bg
                                    }
                                }
                            };
                            fb[idx..idx + 4].copy_from_slice(&c);
                        }
                    }
                }
            }
            fb
        };

        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();

        let f0 = make_scc_frame(0);
        let p0 = enc.encode(w, h, &f0, 80);
        let raw0 = decompress_lz4_bounded(&p0.payload, MAX_DECODED_FRAME_BYTES).unwrap();
        // Verify raw uncompressed packet is dramatically smaller than 54 * 16 KiB = 884 KiB!
        assert!(
            raw0.len() < 90 * 1024,
            "SCC modes should shrink pre-LZ4 packet drastically, got {} B",
            raw0.len()
        );
        let d0 = dec.decode(w, h, &p0.payload).unwrap();
        assert_eq!(d0.as_slice(), enc.ref_bgra.as_slice());
        for (a, b) in d0.iter().zip(f0.iter()) {
            assert!(a.abs_diff(*b) <= 2, "AA ramp error exceeded 2: {a} vs {b}");
        }

        // One-shot full UI theme switch at Q=60: SCC exempts tiles from blurry Half-Res DCT!
        let f1 = make_scc_frame(1);
        let p1 = enc.encode(w, h, &f1, 60);
        let d1 = dec.decode(w, h, &p1.payload).unwrap();
        assert_eq!(d1.as_slice(), enc.ref_bgra.as_slice());
        for (a, b) in d1.iter().zip(f1.iter()) {
            assert!(
                a.abs_diff(*b) <= 2,
                "Frame-1 UI switch should be visually lossless (<=2 err), got {a} vs {b}"
            );
        }

        // Idle lossless refresh cleans up the ±2 gamma tweak on AA text ramp tiles bit-identically.
        let mut latest = d1;
        while let Some(rp) = enc.encode_lossless_refresh(64, 256 * 1024) {
            latest = dec.decode(w, h, &rp.payload).unwrap();
        }
        assert_eq!(latest, f1);
    }

    #[test]
    fn scc_decoder_rejects_adversarial_palette_and_text_ramp_packets() {
        let wrap = |tile_body: &[u8]| -> Vec<u8> {
            let mut raw = vec![PACKET_VERSION, FLAG_KEYFRAME, 80, 0];
            raw.extend_from_slice(&1u32.to_le_bytes()); // 1 tile
            raw.extend_from_slice(&0u16.to_le_bytes()); // tx = 0
            raw.extend_from_slice(&0u16.to_le_bytes()); // ty = 0
            raw.extend_from_slice(tile_body);
            lz4_flex::compress_prepend_size(&raw)
        };

        let mut dec = SmartTileDecoder::new();
        // 1. MODE_PALETTE with pal_len = 1 (hdr0 = 0x00)
        assert!(dec.decode(16, 16, &wrap(&[MODE_PALETTE, 0x00])).is_err());
        // 2. MODE_PALETTE with reserved bit 0x10 set
        assert!(dec.decode(16, 16, &wrap(&[MODE_PALETTE, 0x11])).is_err());
        // 3. MODE_PALETTE with idx_bits_code = 3
        assert!(dec.decode(16, 16, &wrap(&[MODE_PALETTE, 0xC5])).is_err());
        // 4. MODE_PALETTE referencing non-existent row_cache entry
        assert!(dec
            .decode(16, 16, &wrap(&[MODE_PALETTE, 0x21, 0x01, 0x00, 10, 20, 30]))
            .is_err());
        // 5. MODE_PALETTE 3-color (2-bit) with out-of-range pixel index 3 (0b11)
        let mut bad_idx = vec![MODE_PALETTE, (1 << 6) | 2, 0, 0, 0, 10, 10, 10, 20, 20, 20];
        bad_idx.resize(bad_idx.len() + 4 * 16, 0xFF);
        assert!(dec.decode(16, 16, &wrap(&bad_idx)).is_err());
        // 6. MODE_TEXT_RAMP with reserved bits in endpoint_hdr
        assert!(dec.decode(16, 16, &wrap(&[MODE_TEXT_RAMP, 0x04])).is_err());
        // 7. MODE_TEXT_RAMP with identical bg and fg endpoints
        let mut same_ep = vec![MODE_TEXT_RAMP, 0x00, 50, 60, 70, 50, 60, 70];
        same_ep.resize(same_ep.len() + 8 * 16, 0);
        assert!(dec.decode(16, 16, &wrap(&same_ep)).is_err());
        // 8. MODE_TEXT_RAMP with MODE_FLAG_ALPHA (disallowed)
        assert!(dec
            .decode(16, 16, &wrap(&[MODE_TEXT_RAMP | MODE_FLAG_ALPHA, 0x00]))
            .is_err());
    }

    #[test]
    fn scc_intrabc_2d_subblock_and_whole_tile_deduplicate_glyphs_and_icons() {
        // 1. Verify 2D Rabin-Karp rolling hash matches `hash_8x8_direct` at arbitrary (px, py) offsets.
        {
            let mut tile = vec![0x1eu8; 64 * 64 * 4];
            for y in 0..64u32 {
                for x in 0..64u32 {
                    let i = ((y * 64 + x) * 4) as usize;
                    if (5..49).contains(&x) && (7..53).contains(&y) && ((x * 3 + y * 5) % 4 == 0) {
                        tile[i] = ((x * 17 + y * 3) & 0xFF) as u8;
                        tile[i + 1] = ((x * 9 + y * 29) & 0xFF) as u8;
                        tile[i + 2] = ((x * 31 + y * 11) & 0xFF) as u8;
                    }
                    tile[i + 3] = 255;
                }
            }
            let mut ibc = IntraBcHashTable::new();
            ibc.insert_tile(&tile, 64, 0, 0, 64, 64);
            for &(px, py) in &[(5u32, 7u32), (11, 13), (23, 19), (37, 41), (41, 45)] {
                let (solid, h) = hash_8x8_direct(&tile, 64, px, py, true);
                assert!(!solid);
                let hits = ibc.lookup(h);
                assert!(
                    hits.into_iter().flatten().any(|c| c == (px, py)),
                    "rolling 2D hash failed to index non-8-aligned position ({px}, {py})"
                );
            }
        }

        // 2. Build a multi-band 640x384 (10x6 = 60 tiles) dark-mode code/icon canvas where each
        // non-empty tile contains > 24 multicolored antialiased shades (exceeding 16-color
        // MODE_PALETTE and 2-endpoint MODE_TEXT_RAMP), with repeated 8x8 glyph stamps placed at
        // non-8-aligned pixel coordinates AND repeated whole 64x64 tiles.
        let (w, h) = (640u32, 384u32);
        let mut fb = vec![0u8; (w * h * 4) as usize];
        for px in fb.as_chunks_mut::<4>().0 {
            *px = [0x1e, 0x1e, 0x1e, 255];
        }

        let stamp_glyph = |fb: &mut [u8], x0: u32, y0: u32, kind: u32| {
            for dy in 0..8u32 {
                for dx in 0..8u32 {
                    if (dx + dy * 2 + kind).is_multiple_of(3)
                        && (1..7).contains(&dx)
                        && (1..7).contains(&dy)
                    {
                        let i = (((y0 + dy) * w + (x0 + dx)) * 4) as usize;
                        // Mix of blue, orange, purple, and teal antialiased shades (>24 colors/tile)
                        let c = match (dx + dy + kind) % 4 {
                            0 => [
                                0xd6 - (dx as u8 * 7),
                                0x9c - (dy as u8 * 5),
                                0x56 + (dx as u8 * 4),
                                255,
                            ],
                            1 => [
                                0x78 + (dy as u8 * 6),
                                0x91 - (dx as u8 * 4),
                                0xce - (dy as u8 * 5),
                                255,
                            ],
                            2 => [
                                0xc0 - (dx as u8 * 5),
                                0x86 + (dy as u8 * 6),
                                0xc5 - (dx as u8 * 3),
                                255,
                            ],
                            _ => [
                                0xb0 - (dy as u8 * 4),
                                0xc9 - (dx as u8 * 5),
                                0x4e + (dy as u8 * 6),
                                255,
                            ],
                        };
                        fb[i..i + 4].copy_from_slice(&c);
                    }
                }
            }
        };

        for ty in 0..6u32 {
            for tx in 0..10u32 {
                let bx = tx * 64;
                let by = ty * 64;
                if tx == 5 && ty >= 1 {
                    // Exact whole-tile duplicate of (tx=1, ty) -> exercises `sub_hdr == 0`!
                    for py in 0..64u32 {
                        let s = (((by + py) * w + 64) * 4) as usize;
                        let d = (((by + py) * w + bx) * 4) as usize;
                        fb.copy_within(s..s + 64 * 4, d);
                    }
                    continue;
                }
                // Stamp 10 repeated glyphs per tile: source tile `tx == 0` places them at
                // non-8-aligned `(3, 5)` offsets (`IntraBcHashTable::insert_tile` indexes all offsets),
                // while later tiles `tx >= 1` place them on 8x8 sub-block boundaries + intra-tile repeats!
                let off_x = if tx == 0 { 3 } else { 0 };
                let off_y = if tx == 0 { 5 } else { 0 };
                for g in 0..10u32 {
                    let gx = bx + off_x + (g % 5) * 8;
                    let gy = by + off_y + (g / 5) * 24;
                    let kind = (g + (ty % 2) * 3) % 6;
                    stamp_glyph(&mut fb, gx, gy, kind);
                }
            }
        }

        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();
        let pkt = enc.encode(w, h, &fb, 80);
        assert!(
            !pkt.used_lossy,
            "IntraBC multi-color code canvas should encode 100% losslessly on frame 1"
        );
        let raw = decompress_lz4_bounded(&pkt.payload, MAX_DECODED_FRAME_BYTES).unwrap();
        // Verify raw pre-LZ4 stream is drastically smaller than 60 * 16,384 = 983,040 B
        assert!(
            raw.len() < 420_000,
            "expected IntraBC to shrink pre-LZ4 multi-color stream (<420 KB), got {} B",
            raw.len()
        );
        // Compare against pure 1D LZ4 of the raw BGRA buffer:
        let lz4_1d = lz4_flex::compress_prepend_size(&fb).len();
        assert!(
            pkt.payload.len() * 10 < lz4_1d * 8,
            "2D IntraBC packet ({} B) should beat 1D scanline LZ4 ({} B) by >20%",
            pkt.payload.len(),
            lz4_1d
        );
        let decoded = dec.decode(w, h, &pkt.payload).unwrap();
        assert_eq!(decoded, fb, "IntraBC decode must be 100% bit-exact");
    }

    #[test]
    fn scc_decoder_rejects_adversarial_intrabc_packets() {
        let wrap_two_tiles =
            |tile0_body: &[u8], tile1_tx: u16, tile1_ty: u16, tile1_body: &[u8]| -> Vec<u8> {
                let mut raw = vec![PACKET_VERSION, FLAG_KEYFRAME, 80, 0];
                raw.extend_from_slice(&2u32.to_le_bytes());
                raw.extend_from_slice(&0u16.to_le_bytes());
                raw.extend_from_slice(&0u16.to_le_bytes());
                raw.extend_from_slice(tile0_body);
                raw.extend_from_slice(&tile1_tx.to_le_bytes());
                raw.extend_from_slice(&tile1_ty.to_le_bytes());
                raw.extend_from_slice(tile1_body);
                lz4_flex::compress_prepend_size(&raw)
            };

        let mut dec = SmartTileDecoder::new();
        let solid0 = [MODE_SOLID, 10, 20, 30];

        // 1. Keyframe tile (0, 0) trying whole-tile copy from un-decoded future tile (64, 0)
        let future_whole = [MODE_INTRABC, 0, 64, 0, 0, 0];
        assert!(dec
            .decode(128, 64, &wrap_two_tiles(&future_whole, 1, 0, &solid0))
            .is_err());

        // 2. Whole-tile copy overlapping destination tile (64, 0) via sx = 32
        let overlap_whole = [MODE_INTRABC, 0, 32, 0, 0, 0];
        assert!(dec
            .decode(128, 64, &wrap_two_tiles(&solid0, 1, 0, &overlap_whole))
            .is_err());

        // 3. Whole-tile copy out of frame bounds (sx = 80 on width = 128, tw = 64)
        let oob_whole = [MODE_INTRABC, 0, 80, 0, 0, 0];
        assert!(dec
            .decode(128, 64, &wrap_two_tiles(&solid0, 1, 0, &oob_whole))
            .is_err());

        // 4. Sub-block IntraBC with zero bg_mask and zero copy_mask
        let mut zero_mask = vec![MODE_INTRABC, 1];
        zero_mask.extend_from_slice(&0u64.to_le_bytes());
        zero_mask.extend_from_slice(&0u64.to_le_bytes());
        assert!(dec
            .decode(128, 64, &wrap_two_tiles(&solid0, 1, 0, &zero_mask))
            .is_err());

        // 4b. Sub-block IntraBC with overlapping bg_mask and copy_mask
        let mut overlap_masks = vec![MODE_INTRABC, 1];
        overlap_masks.extend_from_slice(&1u64.to_le_bytes());
        overlap_masks.extend_from_slice(&[10, 20, 30]);
        overlap_masks.extend_from_slice(&1u64.to_le_bytes());
        assert!(dec
            .decode(128, 64, &wrap_two_tiles(&solid0, 1, 0, &overlap_masks))
            .is_err());

        // 5. Sub-block IntraBC on partial 16x16 edge tile setting bit 5 (>= 4 sub-blocks)
        let mut high_bit = vec![MODE_INTRABC, 1];
        high_bit.extend_from_slice(&0u64.to_le_bytes());
        high_bit.extend_from_slice(&(1u64 << 5).to_le_bytes());
        assert!(dec
            .decode(80, 16, &wrap_two_tiles(&solid0, 1, 0, &high_bit))
            .is_err());

        // 6. Sub-block IntraBC with non-causal intra-tile self-reference (sidx 0 copying from itself)
        let mut self_sub = vec![MODE_INTRABC, 1];
        self_sub.extend_from_slice(&0u64.to_le_bytes());
        self_sub.extend_from_slice(&1u64.to_le_bytes());
        self_sub.extend_from_slice(&64u16.to_le_bytes());
        self_sub.extend_from_slice(&0u16.to_le_bytes());
        self_sub.resize(self_sub.len() + 63 * 64 * 3, 0);
        assert!(dec
            .decode(128, 64, &wrap_two_tiles(&solid0, 1, 0, &self_sub))
            .is_err());

        // 7. Unknown sub_hdr = 2
        assert!(dec
            .decode(128, 64, &wrap_two_tiles(&solid0, 1, 0, &[MODE_INTRABC, 2]))
            .is_err());
    }

    #[test]
    fn scc_dct_no_deblock_and_cfl_match_across_scalar_simd_gpu_and_vram() {
        // Non-multiple-of-64 grid (610x350 -> 10x6 = 60 tiles, odd bottom edge 350%64 = 30)
        // populated with high-chroma colored code glyphs on dark #1e1e1e background.
        let (w, h) = (610u32, 350u32);
        let make_colored_code_motion = |step: u32| -> Vec<u8> {
            let mut fb = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 4) as usize;
                    let bg = [0x1e, 0x1e, 0x1e, 255];
                    // Colored 1-2px antialiased glyph strokes shifting diagonally per step
                    let gx = x.wrapping_add(step * 5);
                    let gy = y.wrapping_add(step * 3);
                    if (gy % 14 >= 2 && gy % 14 <= 10)
                        && (gx % 9 == 2 || (gy % 14 == 6 && (gx % 9) >= 2 && (gx % 9) <= 6))
                    {
                        // Saturating vivid red/orange or electric blue per tile column
                        let fg = if ((x / 64 + y / 64 + step) & 1) == 0 {
                            [0x40, 0x50, 0xf2, 255] // vivid red #f25040
                        } else {
                            [0xf5, 0x8a, 0x28, 255] // electric blue #288af5
                        };
                        fb[i..i + 4].copy_from_slice(&fg);
                    } else {
                        fb[i..i + 4].copy_from_slice(&bg);
                    }
                }
            }
            fb
        };

        let f0 = make_colored_code_motion(0);
        let f1 = make_colored_code_motion(1);
        let f2 = make_colored_code_motion(2); // motion_streak == 2 -> triggers MODE_DCT_SCC_*!
        let f3 = make_colored_code_motion(3); // consecutive MODE_DCT_SCC_INTER!

        // 1. CPU SIMD vs CPU Scalar bit-exact encoder & decoder parity!
        let (p2_simd, p3_simd, ref_simd) = {
            struct Reset;
            impl Drop for Reset {
                fn drop(&mut self) {
                    apply_test_overrides((false, false));
                }
            }
            let _r = Reset;
            apply_test_overrides((false, true)); // SIMD on, GPU off
            let mut enc = SmartTileEncoder::new();
            enc.enable_test_clock();
            let mut dec = SmartTileDecoder::new();
            let _ = dec
                .decode(w, h, &enc.encode(w, h, &f0, 68).payload)
                .unwrap();
            enc.advance_test_clock(Duration::from_millis(16));
            let _ = dec
                .decode(w, h, &enc.encode(w, h, &f1, 68).payload)
                .unwrap();
            enc.advance_test_clock(Duration::from_millis(16));
            let p2 = enc.encode(w, h, &f2, 68);
            assert!(
                p2.used_lossy,
                "motion_streak>=2 SCC should use MODE_DCT_SCC"
            );
            let d2 = dec.decode(w, h, &p2.payload).unwrap();
            assert_eq!(d2, enc.ref_bgra);
            enc.advance_test_clock(Duration::from_millis(16));
            let p3 = enc.encode(w, h, &f3, 52); // Q=52 tests SCC staying Full-Res while in_half_res!
            let d3 = dec.decode(w, h, &p3.payload).unwrap();
            assert_eq!(d3, enc.ref_bgra);
            (p2, p3, enc.ref_bgra)
        };

        {
            struct Reset;
            impl Drop for Reset {
                fn drop(&mut self) {
                    apply_test_overrides((false, false));
                }
            }
            let _r = Reset;
            apply_test_overrides((true, true)); // Scalar only
            let mut enc_sc = SmartTileEncoder::new();
            enc_sc.enable_test_clock();
            let mut dec_sc = SmartTileDecoder::new();
            let _ = dec_sc
                .decode(w, h, &enc_sc.encode(w, h, &f0, 68).payload)
                .unwrap();
            enc_sc.advance_test_clock(Duration::from_millis(16));
            let _ = dec_sc
                .decode(w, h, &enc_sc.encode(w, h, &f1, 68).payload)
                .unwrap();
            enc_sc.advance_test_clock(Duration::from_millis(16));
            let p2_sc = enc_sc.encode(w, h, &f2, 68);
            enc_sc.advance_test_clock(Duration::from_millis(16));
            let p3_sc = enc_sc.encode(w, h, &f3, 52);
            assert_eq!(
                p2_sc.payload, p2_simd.payload,
                "Scalar vs SIMD MODE_DCT_SCC packet mismatch"
            );
            assert_eq!(p3_sc.payload, p3_simd.payload);
            let _ = dec_sc.decode(w, h, &p2_sc.payload).unwrap();
            let d3_sc = dec_sc.decode(w, h, &p3_sc.payload).unwrap();
            assert_eq!(
                d3_sc, ref_simd,
                "Scalar vs SIMD CfL BGRA reconstruction mismatch"
            );
        }

        // 2. Verify CfL + no-deblock substantially improves colored-glyph chroma MSE over plain 4:2:0 DCT + deblock!
        {
            let lq = build_quant_table(&BASE_LUMA_QUANT, 68);
            let cq = build_quant_table(&BASE_CHROMA_QUANT, 68);
            let mut cy = [0i32; 4096];
            let mut ccb = [0i32; 1024];
            let mut ccr = [0i32; 1024];
            bgra_tile_to_ycbcr420(&f2, w, 0, 0, 64, 64, &mut cy, &mut ccb, &mut ccr);

            let mut ry_old = [0i32; 4096];
            let mut rcb_old = [0i32; 1024];
            let mut rcr_old = [0i32; 1024];
            let mut tmp = Vec::new();
            encode_and_reconstruct_plane(&cy, None, &mut ry_old, 64, 8, 8, &lq, &mut tmp);
            encode_and_reconstruct_plane(&ccb, None, &mut rcb_old, 32, 4, 4, &cq, &mut tmp);
            encode_and_reconstruct_plane(&ccr, None, &mut rcr_old, 32, 4, 4, &cq, &mut tmp);
            let mut out_old = vec![0u8; 64 * 64 * 4];
            ycbcr420_to_bgra_tile(
                &ry_old,
                &rcb_old,
                &rcr_old,
                None,
                &mut out_old,
                64,
                0,
                0,
                64,
                64,
            );

            let mut ry_scc = [0i32; 4096];
            let mut rcb_scc = [0i32; 1024];
            let mut rcr_scc = [0i32; 1024];
            tmp.clear();
            encode_and_reconstruct_plane_ext(
                &cy,
                None,
                &mut ry_scc,
                64,
                8,
                8,
                &lq,
                false,
                &mut tmp,
            );
            encode_and_reconstruct_plane_ext(
                &ccb,
                None,
                &mut rcb_scc,
                32,
                4,
                4,
                &cq,
                false,
                &mut tmp,
            );
            encode_and_reconstruct_plane_ext(
                &ccr,
                None,
                &mut rcr_scc,
                32,
                4,
                4,
                &cq,
                false,
                &mut tmp,
            );
            let (acb, acr) = fit_cfl_alphas_cpu(&f2, w, 0, 0, 64, 64, &ry_scc, &rcb_scc, &rcr_scc);
            assert!(
                acb != 0 || acr != 0,
                "expected non-zero CfL weights on vivid colored text"
            );
            let mut out_scc = vec![0u8; 64 * 64 * 4];
            ycbcr420_cfl_to_bgra_tile(
                &ry_scc,
                &rcb_scc,
                &rcr_scc,
                None,
                acb,
                acr,
                &mut out_scc,
                64,
                0,
                0,
                64,
                64,
            );

            let rgb_se = |recon: &[u8]| -> u64 {
                let mut se = 0u64;
                for py in 0..64usize {
                    for px in 0..64usize {
                        let s = (py * w as usize + px) * 4;
                        let d = (py * 64 + px) * 4;
                        for c in 0..3 {
                            let e = f2[s + c].abs_diff(recon[d + c]) as u64;
                            se += e * e;
                        }
                    }
                }
                se
            };
            let se_old = rgb_se(&out_old);
            let se_scc = rgb_se(&out_scc);
            assert!(
                se_scc * 2 < se_old,
                "expected SCC DCT + CfL squared error ({se_scc}) to be < 50% of 4:2:0+deblock ({se_old})"
            );
        }

        // 3. Hardware GPU batch shader (`smart_tile_gpu`) & zero-copy VRAM (`smart_tile_vram`) parity!
        #[cfg(feature = "gpu-encoder")]
        if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
            // 3a. `encode_tiles_with_gpu` bit-exact packet & ref parity vs CPU `p2_simd`!
            {
                let mut enc_g = SmartTileEncoder::new();
                enc_g.enable_test_clock();
                let _ = enc_g.encode(w, h, &f0, 68);
                enc_g.advance_test_clock(Duration::from_millis(16));
                let _ = enc_g.encode(w, h, &f1, 68);
                enc_g.advance_test_clock(Duration::from_millis(16));
                let ecols = w.div_ceil(TILE_SIZE) as usize;
                let erows = h.div_ceil(TILE_SIZE) as usize;
                let mut dirty = Vec::new();
                let now = enc_g.now();
                for ty in 0..erows {
                    let y0 = (ty as u32) * TILE_SIZE;
                    let th = (h - y0).min(TILE_SIZE);
                    for tx in 0..ecols {
                        let x0 = (tx as u32) * TILE_SIZE;
                        let tw = (w - x0).min(TILE_SIZE);
                        let tidx = ty * ecols + tx;
                        if !tile_equals(&enc_g.ref_bgra, &f2, w, x0, y0, tw, th) {
                            enc_g.tiles[tidx].motion_streak =
                                enc_g.tiles[tidx].motion_streak.saturating_add(1);
                            enc_g.tiles[tidx].last_change = Some(now);
                            dirty.push((tx, ty, x0, y0, tw, th, tidx));
                        }
                    }
                }
                enc_g.prev_ref_bgra.resize(f2.len(), 0);
                enc_g.prev_ref_bgra.copy_from_slice(&enc_g.ref_bgra);
                let lq = build_quant_table(&BASE_LUMA_QUANT, 68);
                let cq = build_quant_table(&BASE_CHROMA_QUANT, 68);
                let mut raw_pkt = vec![PACKET_VERSION, 0, 68, 0];
                raw_pkt.extend_from_slice(&(dirty.len() as u32).to_le_bytes());
                let (used_lossy_g, used_lmv_g, _, _) = encode_tiles_with_gpu(
                    &engine,
                    &mut enc_g.ref_bgra,
                    &mut enc_g.prev_ref_bgra,
                    true,
                    None,
                    &f2,
                    &mut enc_g.tiles,
                    w,
                    h,
                    &dirty,
                    68,
                    false,
                    true,
                    None,
                    &lq,
                    &cq,
                    &mut raw_pkt,
                    || {},
                )
                .expect("GPU SCC DCT batch encode should succeed");
                if used_lmv_g {
                    raw_pkt[1] |= FLAG_PREV_REF;
                }
                let gpu_payload = compress_packet_adaptive(&raw_pkt, used_lossy_g);
                assert_eq!(
                    gpu_payload, p2_simd.payload,
                    "smart_tile_gpu MODE_DCT_SCC packet must match CPU bit-for-bit"
                );
            }

            // 3b. `encode_gpu_texture` (VRAM) zero-drift across Q=68 (scale=1) & Q=52 (scale=2 override -> scale=1 SCC) + lossless idle convergence!
            {
                let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
                    label: Some("test_scc_vram_cfl"),
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Bgra8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                let gf = vram::GpuTextureFrame {
                    engine: Arc::clone(&engine),
                    texture: tex.clone(),
                    view,
                    crop_x: 0,
                    crop_y: 0,
                    width: w,
                    height: h,
                    rb_swizzle: false,
                    external_memory: false,
                };
                let mut venc = SmartTileEncoder::new();
                venc.enable_test_clock();
                let mut vdec = SmartTileDecoder::new();
                for (frame, q) in [(&f0, 68u8), (&f1, 68), (&f2, 68), (&f3, 52)] {
                    venc.advance_test_clock(Duration::from_millis(16));
                    engine.queue().write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        frame,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(w * 4),
                            rows_per_image: Some(h),
                        },
                        wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                    );
                    let pkt = venc.encode_gpu_texture(&gf, q).unwrap();
                    let dec_fb = vdec.decode(w, h, &pkt.payload).unwrap();
                    let vram_ref = venc
                        .vram_state
                        .as_ref()
                        .unwrap()
                        .download_ref_bgra()
                        .unwrap();
                    assert_eq!(
                        dec_fb, vram_ref,
                        "VRAM vs Decoder drift on MODE_DCT_SCC at Q={q}"
                    );
                }
                let mut final_fb = Vec::new();
                while let Some(rp) = venc.encode_lossless_refresh(64, 512 * 1024) {
                    final_fb = vdec.decode(w, h, &rp.payload).unwrap();
                }
                assert_eq!(final_fb, f3);
            }
        }
    }

    #[test]
    fn subblock_16x16_rice_and_lz4_fallback_beat_global_rice_and_reject_bad_headers() {
        // 1. Mixed natural tile (3 exact-zero 16x16 quadrants + 1 textured quadrant with ±6 deltas):
        //    16x16 sub-block Rice skips the 3 zero quadrants (`nonzero_mask` has 4 bits set out of 16).
        {
            let w = 64u32;
            let mut cur = vec![0u8; 64 * 64 * 4];
            for y in 0..64u32 {
                for x in 0..64u32 {
                    let i = ((y * 64 + x) * 4) as usize;
                    cur[i] = ((x * 7 + y * 5) & 0xFF) as u8;
                    cur[i + 1] = (((x * 11) ^ (y * 13)) & 0xFF) as u8;
                    cur[i + 2] = ((x * 3 + y * 17) & 0xFF) as u8;
                    cur[i + 3] = 255;
                }
            }
            let mut rf = cur.clone();
            // Perturb only top-left 32x32 (4 of the 16 sub-blocks) with ±6 error
            for y in 0..32u32 {
                for x in 0..32u32 {
                    let i = ((y * 64 + x) * 4) as usize;
                    rf[i] = rf[i].wrapping_add(((x + y) % 11) as u8).wrapping_sub(5);
                }
            }
            let mut dec_buf = rf.clone();
            let mut samples = Vec::new();
            let mut cache = RowColorCache::new();
            let mut tile_body = Vec::new();
            write_lossless_refinement_tile(
                &mut rf,
                &cur,
                w,
                0,
                0,
                64,
                64,
                &mut cache,
                &mut samples,
                &mut tile_body,
            );
            assert_eq!(tile_body[0] & 0x0F, MODE_LOSSLESS_RESIDUAL);
            let mask = u16::from_le_bytes([tile_body[1], tile_body[2]]);
            assert_eq!(
                mask.count_ones(),
                4,
                "only 4 of 16 sub-blocks had non-zero deltas"
            );
            // Tile-global Rice would need >= 2100 B (~1152 B just for the 12 zero sub-blocks + ~1026 B for the 4 active sub-blocks)!
            assert!(
                tile_body.len() < 1150,
                "expected 16x16 sub-block skip to stay < 1150 B (<55% of global Rice), got {} B",
                tile_body.len()
            );
            let mut pos = 1usize;
            decode_lossless_residual_tile(
                &tile_body,
                &mut pos,
                false,
                (tile_body[0] & MODE_FLAG_SUBTRACT_GREEN) != 0,
                &mut dec_buf,
                w,
                0,
                0,
                64,
                64,
            )
            .unwrap();
            assert_eq!(pos, tile_body.len());
            assert_eq!(dec_buf, cur);
        }

        // 2. DCT-ringing-polluted flat UI card (3 colors in `cur`, noisy ringing in `ref`):
        //    LZ4-aware fallback estimator picks `MODE_PALETTE` instead of bloated Rice!
        {
            let mut cur = vec![0u8; 64 * 64 * 4];
            let mut rf = vec![0u8; 64 * 64 * 4];
            for y in 0..64u32 {
                for x in 0..64u32 {
                    let i = ((y * 64 + x) * 4) as usize;
                    let c = if x == 0 || y == 0 {
                        [0x3c, 0x3c, 0x3c, 255]
                    } else if (8..24).contains(&y) && (8..40).contains(&x) {
                        [0xd6, 0x9c, 0x56, 255]
                    } else {
                        [0x1e, 0x1e, 0x1e, 255]
                    };
                    cur[i..i + 4].copy_from_slice(&c);
                    // Simulate ±4 DCT ringing noise everywhere in `rf`
                    let ring = (((x * 13 + y * 7) % 9) as i8 - 4) as u8;
                    rf[i] = c[0].wrapping_add(ring);
                    rf[i + 1] = c[1].wrapping_sub(ring);
                    rf[i + 2] = c[2].wrapping_add(ring / 2);
                    rf[i + 3] = 255;
                }
            }
            let mut samples = Vec::new();
            let mut cache = RowColorCache::new();
            let mut tile_body = Vec::new();
            write_lossless_refinement_tile(
                &mut rf,
                &cur,
                64,
                0,
                0,
                64,
                64,
                &mut cache,
                &mut samples,
                &mut tile_body,
            );
            assert_eq!(
                tile_body[0], MODE_PALETTE,
                "ringing-polluted flat UI card should fall back to compact MODE_PALETTE"
            );
        }

        // 3. Adversarial residual headers rejected cleanly.
        let wrap = |w: u32, h: u32, body: &[u8]| -> Result<Vec<u8>> {
            let mut raw = vec![PACKET_VERSION, FLAG_KEYFRAME, 80, 0];
            raw.extend_from_slice(&1u32.to_le_bytes());
            raw.extend_from_slice(&0u16.to_le_bytes());
            raw.extend_from_slice(&0u16.to_le_bytes());
            raw.extend_from_slice(body);
            SmartTileDecoder::new().decode(w, h, &lz4_flex::compress_prepend_size(&raw))
        };
        // 3a. 20x20 partial tile has 2x2 = 4 sub-blocks -> bit 4 (0x0010) is out of range!
        assert!(wrap(
            20,
            20,
            &[MODE_LOSSLESS_RESIDUAL, 0x10, 0x00, 0x01, 0x00, 0x00]
        )
        .is_err());
        // 3b. nonzero_mask == 0 with non-zero bitstream_len
        assert!(wrap(
            32,
            32,
            &[MODE_LOSSLESS_RESIDUAL, 0x00, 0x00, 0x01, 0x00, 0x00]
        )
        .is_err());
        // 3c. sub-block Rice parameter k = 6 (top 3 bits 0b110 = 0xC0) > 5
        assert!(wrap(
            16,
            16,
            &[MODE_LOSSLESS_RESIDUAL, 0x01, 0x00, 0x01, 0x00, 0xC0]
        )
        .is_err());
    }

    #[test]
    fn two_stage_bayer_progressive_refresh_and_half_res_hysteresis() {
        #[cfg(feature = "gpu-encoder")]
        let _ = gpu::global_gpu_engine();

        let w = 1600u32;
        let h = 1024u32;
        let make_photo = |phase: u32| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 4) as usize;
                    let wave =
                        (((x * (5 + phase * 2) + y * (3 + phase * 3)) ^ (phase * 71)) % 193) as u8;
                    let fine = (((x * 13) ^ (y * 17) ^ (phase * 29)) & 0x3F) as u8;
                    buf[i] = wave.wrapping_add(fine);
                    buf[i + 1] = ((y * 255 / h) as u8).wrapping_add(fine / 2);
                    buf[i + 2] = ((x * 255 / w) as u8).wrapping_add(wave / 2);
                    buf[i + 3] = 255;
                }
            }
            buf
        };

        let f0 = make_photo(0);
        let f1 = make_photo(1);
        let f2 = make_photo(2);

        // 1. 2-Frame Half-Res motion hysteresis at Q=64:
        //    Frame 1 (one-shot tab/page switch) stays crisp Full-Res; Frame 2 enters Half-Res.
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();
        let p0 = enc.encode(w, h, &f0, 80);
        let _ = dec.decode(w, h, &p0.payload).unwrap();

        let p1 = enc.encode(w, h, &f1, 64);
        assert!(
            !enc.in_half_res,
            "single full-screen update at Q=64 must stay Full-Res (2-frame hysteresis)"
        );
        assert_eq!(enc.full_screen_video_streak, 1);
        assert_eq!(dec.decode(w, h, &p1.payload).unwrap(), enc.ref_bgra);

        // Keep frame-2 within `FULL_SCREEN_VIDEO_WINDOW` even in slow unoptimized debug builds.
        enc.last_full_screen_motion = Some(Instant::now());
        let p2 = enc.encode(w, h, &f2, 64);
        assert!(
            enc.in_half_res,
            "second consecutive full-screen motion frame at Q=64 should enter Half-Res"
        );
        let d2 = dec.decode(w, h, &p2.payload).unwrap();
        assert_eq!(d2, enc.ref_bgra);

        // 2. Stage-1 (FastDct) fires first, upgrades Half-Res -> Full-Res Q80 uniformly across
        //    top and bottom halves via hierarchical Bayer order, then Stage-2 finishes lossless.
        assert_eq!(enc.pending_refresh_stage(), Some(RefreshStage::FastDct));
        let half_mse = |buf: &[u8], y_start: u32, y_end: u32| -> f64 {
            let mut sum = 0f64;
            let mut n = 0usize;
            for y in y_start..y_end {
                let row = (y * w * 4) as usize;
                for x in 0..(w as usize) {
                    let o = row + x * 4;
                    for c in 0..3 {
                        let d = buf[o + c] as f64 - f2[o + c] as f64;
                        sum += d * d;
                        n += 1;
                    }
                }
            }
            sum / n.max(1) as f64
        };

        let init_top = half_mse(&d2, 0, h / 2);
        let init_bot = half_mse(&d2, h / 2, h);

        // Run first partial Stage-1 chunk (120 tiles out of 400 = 30% of screen).
        let s1_a = enc
            .encode_lossless_refresh(120, 512 * 1024)
            .expect("expected Stage-1 FastDct chunk");
        assert!(s1_a.used_lossy, "Stage-1 chunk must report used_lossy=true");
        assert_eq!(s1_a.dirty_tiles, 120);
        let after_a = dec.decode(w, h, &s1_a.payload).unwrap();
        assert_eq!(
            after_a, enc.ref_bgra,
            "Stage-1 CPU reference must be bit-exact"
        );

        let mid_top = half_mse(&after_a, 0, h / 2);
        let mid_bot = half_mse(&after_a, h / 2, h);
        let top_ratio = mid_top / init_top;
        let bot_ratio = mid_bot / init_bot;
        assert!(
            top_ratio < 0.92 && bot_ratio < 0.92,
            "Bayer Stage-1 partial chunk must improve BOTH top ({init_top:.1} -> {mid_top:.1}, {top_ratio:.3}) and bottom ({init_bot:.1} -> {mid_bot:.1}, {bot_ratio:.3}) halves"
        );
        let balance = (bot_ratio / top_ratio).max(top_ratio / bot_ratio);
        assert!(
            balance < 1.15,
            "expected near-1.00x top/bottom relative improvement balance from Bayer ordering, got {balance:.3}x"
        );

        let mut saw_stage2 = false;
        while let Some(rp) =
            enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            if !rp.used_lossy {
                saw_stage2 = true;
            }
            let d = dec.decode(w, h, &rp.payload).unwrap();
            assert_eq!(d, enc.ref_bgra, "progressive refresh must stay bit-exact");
        }
        assert!(saw_stage2, "must run Stage-2 lossless lock-in");
        assert_eq!(enc.pending_refresh_stage(), None);
        assert_eq!(*dec.bgra, f2);

        // 3. Verify VRAM Stage-1 + Stage-2 bit-exactness when a GPU engine is available.
        #[cfg(feature = "gpu-encoder")]
        if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
            let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("bayer_stage1_vram_tex"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Bgra8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let gframe = vram::GpuTextureFrame {
                engine: Arc::clone(&engine),
                texture: tex.clone(),
                view,
                width: w,
                height: h,
                crop_x: 0,
                crop_y: 0,
                rb_swizzle: false,
                external_memory: false,
            };
            let upload = |src: &[u8]| {
                engine.queue().write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    src,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 4),
                        rows_per_image: Some(h),
                    },
                    wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
            };
            let mut venc = SmartTileEncoder::new();
            let mut vdec = SmartTileDecoder::new();
            upload(&f0);
            let _ = vdec
                .decode(w, h, &venc.encode_gpu_texture(&gframe, 80).unwrap().payload)
                .unwrap();
            upload(&f1);
            let _ = vdec
                .decode(w, h, &venc.encode_gpu_texture(&gframe, 52).unwrap().payload)
                .unwrap();
            assert!(
                venc.in_half_res,
                "Q=52 <= 56 should enter Half-Res immediately on frame 1"
            );
            assert_eq!(venc.pending_refresh_stage(), Some(RefreshStage::FastDct));

            let mut saw_vram_s1 = false;
            let mut saw_vram_s2 = false;
            while let Some(rp) =
                venc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
            {
                if rp.used_lossy {
                    saw_vram_s1 = true;
                } else {
                    saw_vram_s2 = true;
                }
                let _ = vdec.decode(w, h, &rp.payload).unwrap();
            }
            assert!(saw_vram_s1 && saw_vram_s2);
            assert_eq!(venc.pending_refresh_stage(), None);
            assert_eq!(
                *vdec.bgra, f1,
                "VRAM 2-stage Bayer refresh must converge bit-exact"
            );
        }
    }

    #[test]
    fn large_uncongested_video_stays_full_res_and_recovers_from_half_res() {
        let w = 1600u32;
        let h = 1024u32; // 25x16 = 400 tiles (>= 120, is_hidpi = true)
        let make_frame = |phase: u32| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            let p = phase as f64;
            let freq_y = 0.011 + p * 0.008;
            let freq_x = 0.007 + p * 0.006;
            for y in 0..h {
                let fy = y as f64;
                let row_env = 128.0 + 90.0 * (fy * freq_y + p * 1.9).sin();
                for x in 0..w {
                    let fx = x as f64;
                    let col_env = 128.0 + 90.0 * (fx * freq_x + p * 2.3).cos();
                    let tex = (((x.wrapping_mul(17) ^ y.wrapping_mul(29) ^ phase.wrapping_mul(53))
                        & 0x1F) as f64)
                        - 16.0;
                    let i = ((y * w + x) * 4) as usize;
                    buf[i] = (row_env * 0.6 + col_env * 0.4 + tex).clamp(4.0, 250.0) as u8;
                    buf[i + 1] = (row_env * 0.35 + col_env * 0.65 - tex).clamp(4.0, 250.0) as u8;
                    buf[i + 2] =
                        (128.0 + 80.0 * ((fx * 0.013 - fy * 0.009) * (1.0 + p * 0.4)).sin() + tex)
                            .clamp(4.0, 250.0) as u8;
                    buf[i + 3] = 255;
                }
            }
            buf
        };

        let frames: Vec<Vec<u8>> = (0..6).map(make_frame).collect();
        let assert_all_full_res = |enc: &SmartTileEncoder, label: &str| {
            assert!(!enc.in_half_res, "{label}: must stay out of Half-Res");
            assert!(!enc.in_quarter_res, "{label}: must stay out of Quarter-Res");
            for (idx, tile) in enc.tiles.iter().enumerate() {
                assert!(
                    !matches!(
                        tile.fidelity,
                        TileFidelity::HalfDct { .. }
                            | TileFidelity::QuarterDct { .. }
                            | TileFidelity::SpectralBase { .. }
                    ),
                    "{label}: tile {idx} dropped fidelity unexpectedly: {:?}",
                    tile.fidelity
                );
            }
        };

        // CPU path: sustained Q80 full-screen video stays full-res across frames,
        // enters Half-Res under Q64 congestion, and exits back to full-res at Q80.
        let mut enc = SmartTileEncoder::new();
        enc.enable_test_clock();
        let mut dec = SmartTileDecoder::new();
        let p0 = enc.encode(w, h, &frames[0], 80);
        assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), enc.ref_bgra);

        enc.advance_test_clock(Duration::from_millis(16));
        let p1 = enc.encode(w, h, &frames[1], 80);
        assert_eq!(dec.decode(w, h, &p1.payload).unwrap(), enc.ref_bgra);
        assert!(!enc.in_half_res, "frame 1 at Q80 must stay full-res");

        enc.advance_test_clock(Duration::from_millis(16));
        let p2 = enc.encode(w, h, &frames[2], 80);
        assert_eq!(dec.decode(w, h, &p2.payload).unwrap(), enc.ref_bgra);
        assert_all_full_res(&enc, "CPU frame 2 at Q80");

        enc.advance_test_clock(Duration::from_millis(16));
        let p3 = enc.encode(w, h, &frames[3], 80);
        assert_eq!(dec.decode(w, h, &p3.payload).unwrap(), enc.ref_bgra);
        assert_all_full_res(&enc, "CPU frame 3 at Q80");

        // Temporary congestion drop at Q64 enters Half-Res on sustained video.
        enc.advance_test_clock(Duration::from_millis(16));
        let p4 = enc.encode(w, h, &frames[4], 64);
        assert_eq!(dec.decode(w, h, &p4.payload).unwrap(), enc.ref_bgra);
        assert!(
            enc.in_half_res,
            "CPU Q64 sustained video should enter Half-Res"
        );

        // Recovery to Q80 exits Half-Res even while full-screen video continues.
        enc.advance_test_clock(Duration::from_millis(16));
        let p5 = enc.encode(w, h, &frames[5], 80);
        assert_eq!(dec.decode(w, h, &p5.payload).unwrap(), enc.ref_bgra);
        assert_all_full_res(&enc, "CPU recovery frame 5 at Q80");

        // VRAM path: mirror the same uncongested playback + recovery check when a GPU exists.
        #[cfg(feature = "gpu-encoder")]
        if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
            let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("large_video_full_res_vram_tex"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Bgra8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let gframe = vram::GpuTextureFrame {
                engine: Arc::clone(&engine),
                texture: tex.clone(),
                view,
                width: w,
                height: h,
                crop_x: 0,
                crop_y: 0,
                rb_swizzle: false,
                external_memory: false,
            };
            let upload = |src: &[u8]| {
                engine.queue().write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    src,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 4),
                        rows_per_image: Some(h),
                    },
                    wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
            };
            let mut venc = SmartTileEncoder::new();
            venc.enable_test_clock();
            let mut vdec = SmartTileDecoder::new();
            for (i, frame) in frames.iter().enumerate() {
                upload(frame);
                let q = if i == 4 { 64 } else { 80 };
                if i > 0 {
                    venc.advance_test_clock(Duration::from_millis(16));
                }
                let pkt = venc.encode_gpu_texture(&gframe, q).unwrap();
                let _ = vdec.decode(w, h, &pkt.payload).unwrap();
                match i {
                    2 | 3 => assert_all_full_res(&venc, &format!("VRAM frame {i} at Q80")),
                    4 => assert!(
                        venc.in_half_res,
                        "VRAM Q64 sustained video should enter Half-Res"
                    ),
                    5 => assert_all_full_res(&venc, "VRAM recovery frame 5 at Q80"),
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn smooth_scroll_antialiased_text_stays_crisp_with_near_mv_skip_and_converges_losslessly() {
        let w = 640u32;
        let h = 512u32;

        // Render antialiased text lines at fractional subpixel vertical offset `scroll_y`
        // (simulating smooth-scrolling with FreeType/Skia subpixel glyph hinting).
        let make_smooth_scroll_frame = |scroll_y: f32| -> Vec<u8> {
            let mut fb = vec![0u8; (w * h * 4) as usize];
            for px in fb.as_chunks_mut::<4>().0 {
                *px = [0x1e, 0x1e, 0x1e, 255];
            }
            // Stationary left sidebar (x < 80)
            for y in 0..h {
                for x in 0..80u32 {
                    let o = ((y * w + x) * 4) as usize;
                    fb[o..o + 4].copy_from_slice(&[0x28, 0x28, 0x2c, 255]);
                }
            }
            // Smooth-scrolled antialiased horizontal/vertical glyph strokes in main pane
            // with realistic varying line lengths and indentation (like code/prose).
            for y in 0..h {
                let wy = y as f32 + scroll_y;
                let line_idx = (wy / 24.0).floor() as i32;
                let local_y = wy - (line_idx as f32) * 24.0;
                let line_hash = (line_idx.wrapping_mul(2654435761u32 as i32) as u32) >> 16;
                let indent = 96 + ((line_hash & 3) * 36);
                let line_end = (indent + 120 + ((line_hash >> 2) % 340)).min(w - 16);
                for x in indent..line_end {
                    let ch_idx = (x - 96) / 10;
                    let lx = (x - 96) % 10;
                    let seed = (line_idx.wrapping_mul(31) ^ (ch_idx as i32).wrapping_mul(17)) & 7;
                    // Continuous fractional coverage in [0, 1] along Y for realistic ~2px AA strokes
                    let top_bar = (1.5 - (local_y - 5.5).abs()).clamp(0.0, 1.0);
                    let mid_bar = (1.5 - (local_y - 11.5).abs()).clamp(0.0, 1.0);
                    let stem = if (4.0..=15.0).contains(&local_y) && (lx == 2 || lx == 3) {
                        1.0
                    } else {
                        0.0
                    };
                    let cov = if (1..=7).contains(&lx) {
                        let base = if seed & 1 != 0 { top_bar } else { mid_bar };
                        base.max(stem)
                    } else {
                        0.0
                    };
                    if cov > 0.0 {
                        let o = ((y * w + x) * 4) as usize;
                        let fg: [f32; 3] = match seed % 3 {
                            0 => [214.0, 156.0, 86.0],
                            1 => [176.0, 201.0, 78.0],
                            _ => [212.0, 212.0, 212.0],
                        };
                        for c in 0..3 {
                            fb[o + c] = (30.0 + (fg[c] - 30.0) * cov).round() as u8;
                        }
                    }
                }
            }
            fb
        };

        // 1. CPU path: 6 consecutive fractional smooth-scroll frames (13.4 px/frame) at Q=60
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();
        let f0 = make_smooth_scroll_frame(0.0);
        let p0 = enc.encode(w, h, &f0, 80);
        assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

        let mut last_frame = f0;
        let mut total_scroll_bytes = 0usize;
        for step in 1..=6u32 {
            let f = make_smooth_scroll_frame(step as f32 * 13.4);
            let pkt = enc.encode(w, h, &f, 60);
            assert!(
                pkt.had_copy_rect,
                "step {step} should detect smooth scroll MV"
            );
            total_scroll_bytes += pkt.payload.len();
            let d = dec.decode(w, h, &pkt.payload).unwrap();
            assert_eq!(
                d, enc.ref_bgra,
                "smooth scroll step {step} must stay bit-exact"
            );
            // Never trigger Stage-1 DCT on smooth-scrolled AA text (stays crisp full-res!)
            assert_ne!(
                enc.pending_refresh_stage(),
                Some(RefreshStage::FastDct),
                "smooth-scrolled AA text should not degrade into low-Q/Half-Res DCT"
            );
            last_frame = f;
        }
        assert!(
            total_scroll_bytes < 60 * 1024,
            "6 smooth-scroll frames should stay very compact via near MV-Skip, got {total_scroll_bytes} B"
        );
        while let Some(rp) =
            enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            let _ = dec.decode(w, h, &rp.payload).unwrap();
        }
        assert_eq!(
            *dec.bgra, last_frame,
            "smooth scroll must converge 100% lossless on idle"
        );

        // 2. VRAM GPU path: identical fractional smooth-scroll sequence
        #[cfg(feature = "gpu-encoder")]
        if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
            let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("smooth_scroll_vram_tex"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Bgra8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let gframe = vram::GpuTextureFrame {
                engine: Arc::clone(&engine),
                texture: tex.clone(),
                view,
                width: w,
                height: h,
                crop_x: 0,
                crop_y: 0,
                rb_swizzle: false,
                external_memory: false,
            };
            let upload = |src: &[u8]| {
                engine.queue().write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    src,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 4),
                        rows_per_image: Some(h),
                    },
                    wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
            };
            let mut venc = SmartTileEncoder::new();
            let mut vdec = SmartTileDecoder::new();
            let vf0 = make_smooth_scroll_frame(0.0);
            upload(&vf0);
            let _ = vdec
                .decode(w, h, &venc.encode_gpu_texture(&gframe, 80).unwrap().payload)
                .unwrap();
            let mut v_last = vf0;
            for step in 1..=6u32 {
                let f = make_smooth_scroll_frame(step as f32 * 13.4);
                upload(&f);
                let pkt = venc.encode_gpu_texture(&gframe, 60).unwrap();
                assert!(
                    pkt.had_copy_rect,
                    "VRAM step {step} should detect smooth scroll MV"
                );
                let _ = vdec.decode(w, h, &pkt.payload).unwrap();
                // Already-on-screen scrolled tiles (top rows) must stay crisp via MODE_MV_SKIP
                // (Lossless/TextRamp) without dropping into Half/Quarter-Res DCT.
                let cols = (w / TILE_SIZE) as usize;
                let mut crisp_scrolled = 0usize;
                let mut total_scrolled = 0usize;
                for ty in 0..5usize {
                    for tx in 2..9usize {
                        total_scrolled += 1;
                        let fid = venc.tiles[ty * cols + tx].fidelity;
                        assert!(
                            !matches!(fid, TileFidelity::HalfDct { .. } | TileFidelity::QuarterDct { .. }),
                            "VRAM scrolled tile ({tx},{ty}) on step {step} dropped to scaled DCT: {fid:?}"
                        );
                        if matches!(fid, TileFidelity::Lossless | TileFidelity::TextRamp) {
                            crisp_scrolled += 1;
                        }
                    }
                }
                assert!(
                    crisp_scrolled * 10 >= total_scrolled * 8,
                    "expected >= 80% of VRAM scrolled tiles to stay crisp via MV-Skip on step {step}, got {crisp_scrolled}/{total_scrolled}"
                );
                v_last = f;
            }
            while let Some(rp) =
                venc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
            {
                let _ = vdec.decode(w, h, &rp.payload).unwrap();
            }
            assert_eq!(
                *vdec.bgra, v_last,
                "VRAM smooth scroll must converge 100% lossless on idle"
            );
        }
    }

    #[test]
    fn cross_tile_video_deblock_smooths_64x64_seams_without_touching_ui_or_ref() {
        let w = 1280u32;
        let h = 768u32;
        let make_frame = |phase: u32| -> Vec<u8> {
            let mut fb = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let o = ((y * w + x) * 4) as usize;
                    if x < 128 {
                        // Crisp flat UI sidebar with 1px border at x=127 and sharp text bars.
                        let is_border =
                            x == 127 || (y % 24 == 0) || ((x % 16 == 4) && (y % 24 < 12));
                        if is_border {
                            fb[o..o + 4].copy_from_slice(&[235, 235, 235, 255]);
                        } else {
                            fb[o..o + 4].copy_from_slice(&[30, 30, 34, 255]);
                        }
                    } else {
                        // Moving band-limited natural video waves + soft highlights across
                        // 64x64 tile boundaries so low-Q scaled DCT creates real tile-seam steps.
                        let fx = (x as f64 + phase as f64 * 23.0) / 36.0;
                        let fy = (y as f64 + phase as f64 * 17.0) / 31.0;
                        let r = (128.0 + 72.0 * fx.sin() + 34.0 * (fx * 1.9 + fy).cos())
                            .clamp(8.0, 248.0);
                        let g = (120.0 + 68.0 * fy.cos() + 32.0 * (fx - fy * 1.7).sin())
                            .clamp(8.0, 248.0);
                        let b = (115.0 + 64.0 * (fx * 1.3 + fy * 1.5).sin()).clamp(8.0, 248.0);
                        fb[o] = b as u8;
                        fb[o + 1] = g as u8;
                        fb[o + 2] = r as u8;
                        fb[o + 3] = 255;
                    }
                }
            }
            fb
        };

        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();

        // Keyframe
        let f0 = make_frame(0);
        let p0 = enc.encode(w, h, &f0, 80);
        let (d0, _) = dec.decode_with_damage(w, h, &p0.payload).unwrap();
        assert_eq!(*dec.bgra, enc.ref_bgra);
        assert_eq!(*d0, f0);

        // 4 consecutive video frames at low quality (Q=28) so video region enters Half/Quarter-Res DCT.
        let mut last_frame = f0;
        let mut last_disp = d0;
        for step in 1..=4u32 {
            let f = make_frame(step);
            let pkt = enc.encode(w, h, &f, 28);
            let (disp, _) = dec.decode_with_damage(w, h, &pkt.payload).unwrap();
            assert_eq!(
                *dec.bgra, enc.ref_bgra,
                "decoder reference buffer must remain 100% bit-exact on step {step}"
            );
            last_frame = f;
            last_disp = disp;
        }

        // 1. UI sidebar (x < 128) must be 100% bit-exact untouched by cross-tile video deblocking.
        for y in 0..h {
            for x in 0..128u32 {
                let o = ((y * w + x) * 4) as usize;
                assert_eq!(
                    &last_disp[o..o + 4],
                    &last_frame[o..o + 4],
                    "cross-tile video deblocking touched lossless UI pixel ({x}, {y})"
                );
            }
        }

        // 2. Measure 64x64 seam discontinuity error (step error vs ground-truth gradient)
        // inside the video region (x >= 192) before vs after display-only deblocking.
        let seam_step_err_mse = |buf: &[u8]| -> f64 {
            let mut sum = 0.0f64;
            let mut n = 0u64;
            for tx in 3..(w / TILE_SIZE) {
                let bx = tx * TILE_SIZE;
                for y in 0..h {
                    let o0 = ((y * w + (bx - 1)) * 4) as usize;
                    let o1 = ((y * w + bx) * 4) as usize;
                    for c in 0..3 {
                        let d_rec = buf[o1 + c] as f64 - buf[o0 + c] as f64;
                        let d_src = last_frame[o1 + c] as f64 - last_frame[o0 + c] as f64;
                        let err = d_rec - d_src;
                        sum += err * err;
                        n += 1;
                    }
                }
            }
            for ty in 1..(h / TILE_SIZE) {
                let by = ty * TILE_SIZE;
                for x in 192..w {
                    let o0 = (((by - 1) * w + x) * 4) as usize;
                    let o1 = ((by * w + x) * 4) as usize;
                    for c in 0..3 {
                        let d_rec = buf[o1 + c] as f64 - buf[o0 + c] as f64;
                        let d_src = last_frame[o1 + c] as f64 - last_frame[o0 + c] as f64;
                        let err = d_rec - d_src;
                        sum += err * err;
                        n += 1;
                    }
                }
            }
            sum / n.max(1) as f64
        };

        let raw_seam_mse = seam_step_err_mse(&dec.bgra);
        let filt_seam_mse = seam_step_err_mse(&last_disp);
        assert!(
            filt_seam_mse < raw_seam_mse * 0.90,
            "expected cross-tile deblocking to reduce 64x64 seam step error by >= 10% (raw={raw_seam_mse:.2}, filtered={filt_seam_mse:.2})"
        );

        // 3. After idle lossless refresh completes, decode_with_damage must return zero-copy exact ref.
        let mut final_disp = last_disp;
        while let Some(rp) =
            enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            let (d, _) = dec.decode_with_damage(w, h, &rp.payload).unwrap();
            assert_eq!(*dec.bgra, enc.ref_bgra);
            final_disp = d;
        }
        assert!(
            Arc::ptr_eq(&final_disp, &dec.bgra),
            "after lossless convergence, display_bgra must be zero-copy Arc::clone(&dec.bgra)"
        );
        assert_eq!(*final_disp, last_frame);
    }

    #[test]
    fn subblock_16x16_mask_stops_video_spillover_onto_adjacent_ui_and_rejects_bad_masks() {
        let w = 512u32;
        let h = 512u32;
        // Mixed-content window: crisp colored UI header + text at y=64..96, playing video at
        // y=100..480 (straddling tile row ty=1 = y=64..128 and left border x=100..480!).
        let make_frame = |phase: u32| -> Vec<u8> {
            let mut fb = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let o = ((y * w + x) * 4) as usize;
                    if (100..480).contains(&y) && (100..480).contains(&x) {
                        let fx = (x as f64 + phase as f64 * 17.0) / 32.0;
                        let fy = (y as f64 + phase as f64 * 13.0) / 29.0;
                        fb[o] = (128.0 + 90.0 * (fx + fy).sin()).clamp(4.0, 250.0) as u8;
                        fb[o + 1] = (120.0 + 85.0 * fy.cos()).clamp(4.0, 250.0) as u8;
                        fb[o + 2] = (130.0 + 95.0 * fx.sin()).clamp(4.0, 250.0) as u8;
                        fb[o + 3] = 255;
                    } else if (68..92).contains(&y) && (x % 8 == 2 || y == 74 || y == 86) {
                        // Crisp red/cyan UI text strokes in y=64..96 (same 64x64 tile as video y=100!)
                        fb[o..o + 4].copy_from_slice(&[64, 196, 248, 255]);
                    } else {
                        fb[o..o + 4].copy_from_slice(&[30, 30, 34, 255]);
                    }
                }
            }
            fb
        };

        // 1. CPU path: verify zero spillover in y=64..96 and x=64..96 across 6 video frames at Q=30.
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();
        let f0 = make_frame(0);
        let p0 = enc.encode(w, h, &f0, 80);
        assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

        let mut last_f = f0.clone();
        for step in 1..=6u32 {
            let f = make_frame(step);
            let pkt = enc.encode(w, h, &f, 30);
            let (disp, _) = dec.decode_with_damage(w, h, &pkt.payload).unwrap();
            assert_eq!(
                *dec.bgra, enc.ref_bgra,
                "CPU sub-block masked frame {step} must stay bit-exact with reference"
            );
            // Every pixel in y=64..96 (top two 16x16 quadrant rows of border tile row ty=1)
            // MUST remain 100% bit-exact lossless — zero video spillover!
            for y in 64..96u32 {
                for x in 0..w {
                    let o = ((y * w + x) * 4) as usize;
                    assert_eq!(
                        &disp[o..o + 4],
                        &f0[o..o + 4],
                        "video spilled onto static UI pixel ({x}, {y}) on CPU step {step}"
                    );
                }
            }
            // Same for left static margin x=64..96 (left two 16x16 quadrant cols of border col tx=1)
            for y in 0..h {
                for x in 64..96u32 {
                    let o = ((y * w + x) * 4) as usize;
                    assert_eq!(
                        &disp[o..o + 4],
                        &f0[o..o + 4],
                        "video spilled onto left UI margin pixel ({x}, {y}) on CPU step {step}"
                    );
                }
            }
            last_f = f;
        }
        while let Some(rp) =
            enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            let _ = dec.decode(w, h, &rp.payload).unwrap();
        }
        assert_eq!(*dec.bgra, last_f);

        // 2. VRAM GPU path: identical spillover-free guarantee.
        #[cfg(feature = "gpu-encoder")]
        if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
            let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("subblock_mask_vram_tex"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Bgra8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let gframe = vram::GpuTextureFrame {
                engine: Arc::clone(&engine),
                texture: tex.clone(),
                view,
                width: w,
                height: h,
                crop_x: 0,
                crop_y: 0,
                rb_swizzle: false,
                external_memory: false,
            };
            let upload = |src: &[u8]| {
                engine.queue().write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    src,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 4),
                        rows_per_image: Some(h),
                    },
                    wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
            };
            let mut venc = SmartTileEncoder::new();
            let mut vdec = SmartTileDecoder::new();
            upload(&f0);
            let _ = vdec
                .decode(w, h, &venc.encode_gpu_texture(&gframe, 80).unwrap().payload)
                .unwrap();
            let mut v_last = f0.clone();
            for step in 1..=6u32 {
                let f = make_frame(step);
                upload(&f);
                let pkt = venc.encode_gpu_texture(&gframe, 30).unwrap();
                let (disp, _) = vdec.decode_with_damage(w, h, &pkt.payload).unwrap();
                for y in 64..96u32 {
                    for x in 0..w {
                        let o = ((y * w + x) * 4) as usize;
                        assert_eq!(
                            &disp[o..o + 4],
                            &f0[o..o + 4],
                            "video spilled onto static UI pixel ({x}, {y}) on VRAM step {step}"
                        );
                    }
                }
                v_last = f;
            }
            while let Some(rp) =
                venc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
            {
                let _ = vdec.decode(w, h, &rp.payload).unwrap();
            }
            assert_eq!(
                *vdec.bgra, v_last,
                "VRAM sub-block masked frames must converge lossless"
            );
        }

        // 3. Adversarial malformed MODE_FLAG_SUBBLOCK_MASK packets must be cleanly rejected.
        let mut bad_dec = SmartTileDecoder::new();
        let seed_pkt = compress_packet_adaptive(
            &[
                PACKET_VERSION,
                FLAG_KEYFRAME,
                80,
                0,
                0,
                0,
                0,
                0, // 0 tiles
            ],
            false,
        );
        let _ = bad_dec.decode(40, 28, &seed_pkt).unwrap();

        let make_bad_tile = |mode: u8, extra: &[u8]| -> Vec<u8> {
            let mut raw = vec![PACKET_VERSION, 0, 60, 0, 1, 0, 0, 0, 0, 0, 0, 0, mode];
            raw.extend_from_slice(extra);
            compress_packet_adaptive(&raw, false)
        };
        // Zero mask
        assert!(bad_dec
            .decode(
                40,
                28,
                &make_bad_tile(MODE_DCT_INTER | MODE_FLAG_SUBBLOCK_MASK, &[0, 0])
            )
            .is_err());
        // Out-of-bounds mask bit (40x28 has 3x2 = 6 sub-blocks -> bit 6 invalid)
        assert!(bad_dec
            .decode(
                40,
                28,
                &make_bad_tile(MODE_DCT_INTER | MODE_FLAG_SUBBLOCK_MASK, &[1 << 6, 0])
            )
            .is_err());
        // Truncated mask header
        assert!(bad_dec
            .decode(
                40,
                28,
                &make_bad_tile(MODE_DCT_INTER | MODE_FLAG_SUBBLOCK_MASK, &[1])
            )
            .is_err());
        // Invalid mode combination (Intra + SUBBLOCK_MASK)
        assert!(bad_dec
            .decode(
                40,
                28,
                &make_bad_tile(MODE_DCT_INTRA | MODE_FLAG_SUBBLOCK_MASK, &[1, 0])
            )
            .is_err());
        // Invalid flag combination (MV + SUBBLOCK_MASK)
        assert!(bad_dec
            .decode(
                40,
                28,
                &make_bad_tile(
                    MODE_DCT_INTER | MODE_FLAG_SUBBLOCK_MASK | MODE_FLAG_MV,
                    &[1, 0]
                ),
            )
            .is_err());
    }

    #[test]
    fn mixed_content_scrolled_video_crops_edges_and_converges_all_static_tiles_on_cpu_and_vram() {
        let w = 1280u32;
        let h = 768u32;
        let cols = (w / TILE_SIZE) as usize; // 20
        let rows = (h / TILE_SIZE) as usize; // 12

        // Realistic mixed-content browser window:
        // - Top navbar (y < 96), left sidebar (x < 192), right comments (x >= 1024), bottom feed (y >= 576)
        // - Non-64-aligned <video> rectangle at x=204..1012, y=108..564 (straddling tile borders on all 4 sides)
        let make_page =
            |scroll_y: u32, video_phase: u32, card_ver: u32, spinner_phase: u32| -> Vec<u8> {
                let mut fb = vec![0u8; (w * h * 4) as usize];
                for y in 0..h {
                    let wy = y + scroll_y;
                    for x in 0..w {
                        let o = ((y * w + x) * 4) as usize;
                        if (204..1012).contains(&x) && (108..564).contains(&y) {
                            // Moving video inside non-64-aligned rectangle
                            let fx = (x as f64 + video_phase as f64 * 19.0) / 34.0;
                            let fy = (y as f64 + video_phase as f64 * 11.0) / 29.0;
                            fb[o] = (128.0 + 92.0 * (fx + fy).sin()).clamp(8.0, 248.0) as u8;
                            fb[o + 1] = (120.0 + 84.0 * fy.cos()).clamp(8.0, 248.0) as u8;
                            fb[o + 2] = (130.0 + 96.0 * fx.sin()).clamp(8.0, 248.0) as u8;
                            fb[o + 3] = 255;
                        } else if card_ver > 0 && (0..64).contains(&x) && (320..384).contains(&y) {
                            // Single-frame static card update at tile (0, 5) outside video
                            let p = ((x * 5 + y * 9 + card_ver * 41) & 0xFF) as u8;
                            fb[o..o + 4].copy_from_slice(&[p, p.wrapping_add(50), 210, 255]);
                        } else if spinner_phase > 0
                            && (1152..1216).contains(&x)
                            && (320..384).contains(&y)
                        {
                            // Isolated 1-tile animated UI widget at tile (18, 5) outside video
                            let p = ((x * 7 + y * 13 + spinner_phase * 37) & 0xFF) as u8;
                            fb[o..o + 4].copy_from_slice(&[200, p, p.wrapping_add(80), 255]);
                        } else {
                            // Crisp static UI text/cards/thumbnails outside video
                            let is_text = ((wy % 20) == 6 || (wy % 20) == 12) && ((x % 9) < 5);
                            let is_thumb = (1040..1260).contains(&x) && ((wy % 96) < 48);
                            if is_thumb {
                                fb[o] = ((x.wrapping_mul(3) + wy) & 0xFF) as u8;
                                fb[o + 1] = ((x ^ wy) & 0xFF) as u8;
                                fb[o + 2] = ((wy.wrapping_mul(5)) & 0xFF) as u8;
                                fb[o + 3] = 255;
                            } else if is_text {
                                fb[o..o + 4].copy_from_slice(&[228, 228, 234, 255]);
                            } else {
                                fb[o..o + 4].copy_from_slice(&[28, 28, 32, 255]);
                            }
                        }
                    }
                }
                fb
            };

        let is_strictly_outside_video = |tx: usize, ty: usize| -> bool {
            // Video spans x=204..1012 (tx=3..=15) and y=108..564 (ty=1..=8)
            !(3..16).contains(&tx) || !(1..9).contains(&ty)
        };

        // Helper that runs the full mixed-content lifecycle on any encoder closure (CPU or VRAM).
        let run_scenario = |label: &str,
                            mut encode_step: Box<
            dyn FnMut(&mut SmartTileEncoder, &[u8], u8) -> SmartTilePacket,
        >,
                            check_cpu_ref: bool| {
            let mut enc = SmartTileEncoder::new();
            enc.enable_test_clock();
            let mut dec = SmartTileDecoder::new();

            // Keyframe
            let f0 = make_page(0, 0, 0, 0);
            let p0 = encode_step(&mut enc, &f0, 80);
            let (d0, _) = dec.decode_with_damage(w, h, &p0.payload).unwrap();
            assert_eq!(*d0, f0, "{label}: keyframe mismatch");

            // Phase 1: Scroll video into view for 3 frames at Half-Res Q=48
            for s in 1..=3u32 {
                enc.advance_test_clock(Duration::from_millis(16));
                let f = make_page(s * 36, s, 0, 0);
                let pkt = encode_step(&mut enc, &f, 48);
                let _ = dec.decode_with_damage(w, h, &pkt.payload).unwrap();
                if check_cpu_ref {
                    assert_eq!(*dec.bgra, enc.ref_bgra, "{label}: scroll {s} ref mismatch");
                }
            }

            // Phase 2: Stop scrolling (scroll_y=108), wait past SETTLED_REFINE_DELAY, then
            // play 25 consecutive video frames at Q=48 (no idle!).
            enc.advance_test_clock(SETTLED_REFINE_DELAY + Duration::from_millis(20));
            let mut top_border_snapshot = Vec::new();
            let mut last_disp = d0;
            let mut last_src = f0;
            for v in 4..=28u32 {
                enc.advance_test_clock(Duration::from_millis(16));
                let f = make_page(108, v, 0, 0);
                let pkt = encode_step(&mut enc, &f, 48);
                let (disp, _) = dec.decode_with_damage(w, h, &pkt.payload).unwrap();
                if check_cpu_ref {
                    assert_eq!(
                        *dec.bgra, enc.ref_bgra,
                        "{label}: video frame {v} ref mismatch"
                    );
                }
                if v == 10 {
                    // Snapshot top border UI strip y=64..96 (inside border tile row ty=1)
                    // after initial border Half-Res -> Full-Res upgrade has landed.
                    let start = (64 * w * 4) as usize;
                    let end = (96 * w * 4) as usize;
                    top_border_snapshot = disp[start..end].to_vec();
                } else if v > 10 {
                    // Across frames 11..=28, top border UI strip y=64..96 MUST remain
                    // 100% frozen untouched (video cropped to 16x16 quadrants even after scroll!).
                    let start = (64 * w * 4) as usize;
                    let end = (96 * w * 4) as usize;
                    assert_eq!(
                        &disp[start..end],
                        &top_border_snapshot[..],
                        "{label}: top video-border UI strip mutated on video frame {v}"
                    );
                }
                last_disp = disp;
                last_src = f;
            }

            // Assert 100% of static tiles strictly outside the video converged to Lossless
            // and match ground-truth pixels bit-for-bit (ZERO stray static tiles stuck lossy!).
            let mut stray_lossy = Vec::new();
            for ty in 0..rows {
                for tx in 0..cols {
                    if !is_strictly_outside_video(tx, ty) {
                        continue;
                    }
                    let tidx = ty * cols + tx;
                    if enc.tiles[tidx].is_lossy() {
                        stray_lossy.push((tx, ty, enc.tiles[tidx].fidelity));
                    }
                    let x0 = (tx as u32) * TILE_SIZE;
                    let y0 = (ty as u32) * TILE_SIZE;
                    for py in 0..TILE_SIZE {
                        let off = (((y0 + py) * w + x0) * 4) as usize;
                        assert_eq!(
                            &last_disp[off..off + (TILE_SIZE as usize * 4)],
                            &last_src[off..off + (TILE_SIZE as usize * 4)],
                            "{label}: stray static tile ({tx},{ty}) row {py} not bit-exact lossless"
                        );
                    }
                }
            }
            assert!(
                stray_lossy.is_empty(),
                "{label}: stray static tiles outside video remained lossy: {stray_lossy:?}"
            );

            // Phase 3a: Single-frame static card update at (0, 5) outside video must stay Lossless!
            enc.advance_test_clock(Duration::from_millis(16));
            let f_card = make_page(108, 29, 1, 0);
            let p_card = encode_step(&mut enc, &f_card, 48);
            let _ = dec.decode_with_damage(w, h, &p_card.payload).unwrap();
            assert!(
                !enc.tiles[5 * cols].is_lossy(),
                "{label}: single-frame static card update outside video was caught as lossy"
            );

            // Phase 3b: Isolated 1-tile animated UI widget at (18, 5) outside video must NEVER
            // drop into Half-Res or Quarter-Res (2D video-cluster gating).
            for sp in 1..=5u32 {
                enc.advance_test_clock(Duration::from_millis(16));
                let f_sp = make_page(108, 29 + sp, 1, sp);
                let p_sp = encode_step(&mut enc, &f_sp, 48);
                let _ = dec.decode_with_damage(w, h, &p_sp.payload).unwrap();
                let fid = enc.tiles[5 * cols + 18].fidelity;
                assert!(
                    !matches!(fid, TileFidelity::HalfDct { .. } | TileFidelity::QuarterDct { .. }),
                    "{label}: isolated 1-tile UI widget outside video dropped to scaled DCT: {fid:?}"
                );
            }
        };

        // 1. Run full mixed-content lifecycle on CPU path
        run_scenario(
            "CPU",
            Box::new(move |enc, bgra, q| enc.encode(w, h, bgra, q)),
            true,
        );

        // 2. Run full mixed-content lifecycle on VRAM GPU path
        #[cfg(feature = "gpu-encoder")]
        if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
            let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("mixed_content_vram_tex"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Bgra8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let gframe = vram::GpuTextureFrame {
                engine: Arc::clone(&engine),
                texture: tex.clone(),
                view,
                width: w,
                height: h,
                crop_x: 0,
                crop_y: 0,
                rb_swizzle: false,
                external_memory: false,
            };
            run_scenario(
                "VRAM",
                Box::new(move |enc, bgra, q| {
                    engine.queue().write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        bgra,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(w * 4),
                            rows_per_image: Some(h),
                        },
                        wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                    );
                    enc.encode_gpu_texture(&gframe, q).unwrap()
                }),
                false,
            );
        }
    }

    #[test]
    fn mixed_content_ambient_glow_outside_video_stays_lossless_and_preserves_16x16_crop() {
        let w = 1280u32;
        let h = 768u32;
        let cols = (w / TILE_SIZE) as usize;
        let rows = (h / TILE_SIZE) as usize;

        // Simulates a browser video player with YouTube-style Ambient Mode glow extending
        // 1-2 full tiles outside the <video> rect (shifting background pixels by +/-1..2 RGB
        // every frame) with crisp text/UI sitting on top of the glow.
        let make_ambient_frame = |phase: u32| -> Vec<u8> {
            let mut fb = vec![0u8; (w * h * 4) as usize];
            let glow = (phase % 3) as u8; // +/-1..2 subtle ambient glow tick every frame
            for y in 0..h {
                for x in 0..w {
                    let o = ((y * w + x) * 4) as usize;
                    if (204..1012).contains(&x) && (108..564).contains(&y) {
                        let fx = (x as f64 + phase as f64 * 17.0) / 30.0;
                        let fy = (y as f64 + phase as f64 * 13.0) / 27.0;
                        fb[o] = (128.0 + 90.0 * (fx + fy).sin()).clamp(8.0, 248.0) as u8;
                        fb[o + 1] = (120.0 + 85.0 * fy.cos()).clamp(8.0, 248.0) as u8;
                        fb[o + 2] = (130.0 + 95.0 * fx.sin()).clamp(8.0, 248.0) as u8;
                        fb[o + 3] = 255;
                    } else {
                        let in_halo = (64..1152).contains(&x) && (0..640).contains(&y);
                        let is_text = ((y % 20) == 6 || (y % 20) == 12) && ((x % 9) < 5);
                        if is_text {
                            fb[o..o + 4].copy_from_slice(&[230, 230, 236, 255]);
                        } else if in_halo {
                            // Subtle +/-1..2 ambient glow on a smooth radial gradient
                            let grad = ((x / 16 + y / 16) & 15) as u8;
                            fb[o] = 24 + grad + glow;
                            fb[o + 1] = 22 + (grad / 2) + (glow / 2);
                            fb[o + 2] = 28 + grad + glow;
                            fb[o + 3] = 255;
                        } else {
                            fb[o..o + 4].copy_from_slice(&[26, 26, 30, 255]);
                        }
                    }
                }
            }
            fb
        };

        let is_strictly_outside_video =
            |tx: usize, ty: usize| -> bool { !(3..16).contains(&tx) || !(1..9).contains(&ty) };

        let run_ambient = |label: &str,
                           mut encode_step: Box<
            dyn FnMut(&mut SmartTileEncoder, &[u8], u8) -> SmartTilePacket,
        >| {
            let mut enc = SmartTileEncoder::new();
            let mut dec = SmartTileDecoder::new();
            let f0 = make_ambient_frame(0);
            let p0 = encode_step(&mut enc, &f0, 80);
            let _ = dec.decode_with_damage(w, h, &p0.payload).unwrap();

            for step in 1..=8u32 {
                let f = make_ambient_frame(step);
                let pkt = encode_step(&mut enc, &f, 45);
                let _ = dec.decode_with_damage(w, h, &pkt.payload).unwrap();
            }

            // Every tile 1-2 tiles outside the video (even inside the animated Ambient Mode
            // glow halo!) must stay crisp lossless/TextRamp — NEVER video DCT!
            for ty in 0..rows {
                for tx in 0..cols {
                    if !is_strictly_outside_video(tx, ty) {
                        continue;
                    }
                    let fid = enc.tiles[ty * cols + tx].fidelity;
                    assert!(
                        matches!(fid, TileFidelity::Lossless | TileFidelity::TextRamp),
                        "{label}: ambient-glow tile ({tx},{ty}) outside video was caught as video DCT: {fid:?}"
                    );
                }
            }

            // Border tile (tx=6, ty=1) above the video (y=64..96 is Ambient Mode UI, y=108..128 is video)
            // must stay FullDct (16x16 cropped) rather than dropping to HalfDct!
            let border_fid = enc.tiles[cols + 6].fidelity;
            assert!(
                !matches!(
                    border_fid,
                    TileFidelity::HalfDct { .. } | TileFidelity::QuarterDct { .. }
                ),
                "{label}: video border tile with ambient glow dropped to scaled DCT: {border_fid:?}"
            );
        };

        run_ambient(
            "CPU",
            Box::new(move |enc, bgra, q| enc.encode(w, h, bgra, q)),
        );

        #[cfg(feature = "gpu-encoder")]
        if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
            let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("ambient_glow_vram_tex"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Bgra8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let gframe = vram::GpuTextureFrame {
                engine: Arc::clone(&engine),
                texture: tex.clone(),
                view,
                width: w,
                height: h,
                crop_x: 0,
                crop_y: 0,
                rb_swizzle: false,
                external_memory: false,
            };
            run_ambient(
                "VRAM",
                Box::new(move |enc, bgra, q| {
                    engine.queue().write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        bgra,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(w * 4),
                            rows_per_image: Some(h),
                        },
                        wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                    );
                    enc.encode_gpu_texture(&gframe, q).unwrap()
                }),
            );
        }
    }

    #[test]
    fn panning_blurred_interior_video_tile_is_not_dropped_by_ambient_filter() {
        let (w, h) = (1280u32, 768u32);
        let cols = (w / TILE_SIZE) as usize;

        // Active video covers cols 4..16, rows 2..10; interior tile (9, 5) changes subtly
        // (+/-3 per frame, below the strong-motion threshold of 6) like a blurred panning wall.
        let make_frame = |phase: u32| -> Vec<u8> {
            let mut fb = vec![0u8; (w * h * 4) as usize];
            let drift = (phase * 3) as u8;
            for y in 0..h {
                for x in 0..w {
                    let o = ((y * w + x) * 4) as usize;
                    let tx = x / TILE_SIZE;
                    let ty = y / TILE_SIZE;
                    let in_video = (4..16).contains(&tx) && (2..10).contains(&ty);
                    let in_blurred_tile = tx == 9 && ty == 5;
                    let in_outside_glow = tx == 9 && ty == 1;
                    if in_blurred_tile {
                        let base = 100u8.saturating_add(drift);
                        let grad = (((x % 64) / 16) as u8) + (((y % 64) / 16) as u8);
                        fb[o..o + 4].copy_from_slice(&[base + grad, base + grad, base + grad, 255]);
                    } else if in_outside_glow {
                        let glow = ((phase % 2) * 3) as u8;
                        let grad = (((x % 64) / 16) as u8) + (((y % 64) / 16) as u8);
                        fb[o..o + 4].copy_from_slice(&[
                            100 + glow + grad,
                            100 + glow + grad,
                            100 + glow + grad,
                            255,
                        ]);
                    } else if in_video {
                        let fx = (x as f64 + phase as f64 * 17.0) / 28.0;
                        let fy = (y as f64 + phase as f64 * 13.0) / 25.0;
                        fb[o] = (128.0 + 90.0 * (fx + fy).sin()).clamp(8.0, 248.0) as u8;
                        fb[o + 1] = (120.0 + 85.0 * fy.cos()).clamp(8.0, 248.0) as u8;
                        fb[o + 2] = (130.0 + 95.0 * fx.sin()).clamp(8.0, 248.0) as u8;
                        fb[o + 3] = 255;
                    } else {
                        fb[o..o + 4].copy_from_slice(&[24, 24, 28, 255]);
                    }
                }
            }
            fb
        };

        let check_path = |label: &str,
                          mut encode_step: Box<
            dyn FnMut(&mut SmartTileEncoder, &[u8], u8) -> SmartTilePacket,
        >| {
            let mut enc = SmartTileEncoder::new();
            enc.enable_test_clock();
            let mut dec = SmartTileDecoder::new();
            let interior_off = (((5 * 64 + 32) * w + (9 * 64 + 32)) * 4) as usize;
            for step in 0..=4u32 {
                if step > 0 {
                    enc.advance_test_clock(Duration::from_millis(16));
                }
                let f = make_frame(step);
                let pkt = encode_step(&mut enc, &f, 84);
                let decoded = dec.decode(w, h, &pkt.payload).unwrap();
                let got = decoded[interior_off];
                let want = f[interior_off];
                assert!(
                    got.abs_diff(want) <= 2,
                    "{label}: blurred interior video tile froze on step {step} (got {got}, want {want})"
                );
            }
            let outside_fid = enc.tiles[cols + 9].fidelity;
            assert!(
                matches!(outside_fid, TileFidelity::Lossless | TileFidelity::TextRamp),
                "{label}: external ambient-glow tile promoted to DCT: {outside_fid:?}"
            );
        };

        check_path(
            "CPU",
            Box::new(move |enc, bgra, q| enc.encode(w, h, bgra, q)),
        );

        #[cfg(feature = "gpu-encoder")]
        if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
            let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("blurred_pan_vram_tex"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Bgra8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let gframe = vram::GpuTextureFrame {
                engine: Arc::clone(&engine),
                texture: tex.clone(),
                view,
                width: w,
                height: h,
                crop_x: 0,
                crop_y: 0,
                rb_swizzle: false,
                external_memory: false,
            };
            check_path(
                "VRAM",
                Box::new(move |enc, bgra, q| {
                    engine.queue().write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        bgra,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(w * 4),
                            rows_per_image: Some(h),
                        },
                        wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                    );
                    enc.encode_gpu_texture(&gframe, q).unwrap()
                }),
            );
        }
    }

    #[test]
    fn dirty_16x16_mask_includes_subtle_changes_without_freezing_subblocks() {
        let (w, h) = (64u32, 64u32);
        let prev = vec![100u8; (w * h * 4) as usize];
        let mut cur = prev.clone();
        // Quadrant (0, 0): strong change (+12)
        cur[0] = 112;
        // Quadrant (1, 0): subtle change (+2) that previously got dropped and frozen
        cur[16 * 4] = 102;
        // All other 14 quadrants stay bit-identical.
        let mask = compute_dirty_16x16_mask(&prev, &cur, w, 0, 0, 0, w, h);
        assert_eq!(mask, (1 << 0) | (1 << 1));
    }

    #[test]
    fn spectral_progressive_dct_is_bit_exact_saves_pass1_bandwidth_and_matches_cpu_and_vram() {
        // 960x576 = 15x9 = 135 tiles (>= SPECTRAL_BURST_MIN_TILES = 65):
        // Left half: rich high-frequency photographic texture.
        // Right half: crisp high-contrast black-on-white & colored code text (tests Gibbs ringing + CfL).
        let (w, h) = (960u32, 576u32);
        let make_page = |seed: u32| -> Vec<u8> {
            let mut fb = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 4) as usize;
                    if x < w / 2 {
                        let a = ((x.wrapping_mul(17) ^ y.wrapping_mul(29)).wrapping_add(seed * 41))
                            & 0xFF;
                        let r = (((x * 3 + y * 5 + seed * 19) & 0xFF) as i32 + ((a as i32) >> 1)
                            - 64)
                            .clamp(0, 255) as u8;
                        let g = (((x * 7 + y * 2 + seed * 37) & 0xFF) as i32
                            + (((a * 3) as i32) & 0x7F)
                            - 64)
                            .clamp(0, 255) as u8;
                        let b = (((x * 5 + y * 9 + seed * 53) & 0xFF) as i32 + ((a as i32) & 0x3F)
                            - 32)
                            .clamp(0, 255) as u8;
                        fb[i] = b;
                        fb[i + 1] = g;
                        fb[i + 2] = r;
                        fb[i + 3] = 255;
                    } else {
                        // Crisp 1-2px glyphs on pure white (top) and dark IDE background (bottom)
                        let is_dark = y >= h / 2;
                        let bg = if is_dark {
                            [0x1e, 0x1e, 0x1e, 255]
                        } else {
                            [0xff, 0xff, 0xff, 255]
                        };
                        let gx = x.wrapping_add(seed * 7);
                        let gy = y.wrapping_add(seed * 5);
                        if (gy % 12 >= 2 && gy % 12 <= 9)
                            && (gx % 8 == 2 || (gy % 12 == 5 && (gx % 8) >= 2 && (gx % 8) <= 5))
                        {
                            let fg = if is_dark {
                                [0x38, 0x55, 0xf2, 255] // vivid red syntax text
                            } else {
                                [0x00, 0x00, 0x00, 255] // pure black on pure white
                            };
                            fb[i..i + 4].copy_from_slice(&fg);
                        } else {
                            fb[i..i + 4].copy_from_slice(&bg);
                        }
                    }
                }
            }
            fb
        };

        let page0 = vec![0x20u8; (w * h * 4) as usize];
        let page1 = make_page(1);
        let mut page2 = make_page(17);
        for px in page2.as_chunks_mut::<4>().0 {
            px[0] = 255 - px[0];
            px[1] = 255 - px[1];
            px[2] = 255 - px[2];
        }
        let page3 = make_page(31);

        // 1. Direct single-tile check: Spectral Pass 1 + Pass 2 MUST be 100% bit-identical to
        //    single-pass Full-Res `MODE_DCT_INTRA` (non-SCC) and `MODE_DCT_SCC_INTRA` (SCC).
        for &(is_scc, tile_x, tile_y) in &[
            (false, 0u32, 0u32),
            (true, w / 2, 0u32),
            (true, w / 2, h / 2),
        ] {
            let q = 75u8;
            let lq = build_quant_table(&BASE_LUMA_QUANT, q);
            let cq = build_quant_table(&BASE_CHROMA_QUANT, q);

            let mut cur_y = [0i32; 64 * 64];
            let mut cur_cb = [0i32; 32 * 32];
            let mut cur_cr = [0i32; 32 * 32];
            bgra_tile_to_ycbcr420(
                &page1,
                w,
                tile_x,
                tile_y,
                64,
                64,
                &mut cur_y,
                &mut cur_cb,
                &mut cur_cr,
            );

            // Single-pass reference
            let mut single_y = [0i32; 64 * 64];
            let mut single_cb = [0i32; 32 * 32];
            let mut single_cr = [0i32; 32 * 32];
            let mut single_out = Vec::new();
            encode_and_reconstruct_plane_ext(
                &cur_y,
                None,
                &mut single_y,
                64,
                8,
                8,
                &lq,
                !is_scc,
                &mut single_out,
            );
            encode_and_reconstruct_plane_ext(
                &cur_cb,
                None,
                &mut single_cb,
                32,
                4,
                4,
                &cq,
                !is_scc,
                &mut single_out,
            );
            encode_and_reconstruct_plane_ext(
                &cur_cr,
                None,
                &mut single_cr,
                32,
                4,
                4,
                &cq,
                !is_scc,
                &mut single_out,
            );

            // Spectral Pass 1 -> Pass 2
            let mut base_y = [0i32; 64 * 64];
            let mut base_cb = [0i32; 32 * 32];
            let mut base_cr = [0i32; 32 * 32];
            let mut packed = Vec::new();
            encode_intra_plane_spectral_pass1(
                &cur_y,
                &mut base_y,
                64,
                8,
                8,
                &lq,
                !is_scc,
                &mut packed,
            );
            encode_intra_plane_spectral_pass1(
                &cur_cb,
                &mut base_cb,
                32,
                4,
                4,
                &cq,
                !is_scc,
                &mut packed,
            );
            encode_intra_plane_spectral_pass1(
                &cur_cr,
                &mut base_cr,
                32,
                4,
                4,
                &cq,
                !is_scc,
                &mut packed,
            );

            let luma_end = 64 * 32;
            let cb_end = luma_end + 16 * 32;
            let cr_end = cb_end + 16 * 32;
            assert!(
                packed_blocks_have_hf(&packed, 96),
                "expected non-zero HF on test tile"
            );

            let mut base_wire = Vec::new();
            encode_plane_packed_spectral_base(&packed[..luma_end], 8, 8, &mut base_wire);
            encode_plane_packed_spectral_base(&packed[luma_end..cb_end], 4, 4, &mut base_wire);
            encode_plane_packed_spectral_base(&packed[cb_end..cr_end], 4, 4, &mut base_wire);

            let mut hf_wire = Vec::new();
            encode_plane_packed_spectral_hf(&packed[..luma_end], 8, 8, &mut hf_wire);
            encode_plane_packed_spectral_hf(&packed[luma_end..cb_end], 4, 4, &mut hf_wire);
            encode_plane_packed_spectral_hf(&packed[cb_end..cr_end], 4, 4, &mut hf_wire);

            assert!(
                base_wire.len() < single_out.len() * 60 / 100,
                "Pass 1 spectral base ({} B) should be <60% of single-pass full DCT ({} B)",
                base_wire.len(),
                single_out.len(),
            );

            // Decode Pass 1 -> verify bit-exact match with encoder Pass 1
            let mut dec_base_y = [0i32; 64 * 64];
            let mut dec_base_cb = [0i32; 32 * 32];
            let mut dec_base_cr = [0i32; 32 * 32];
            let mut q_base = Vec::new();
            let mut bpos = 0usize;
            decode_plane_spectral_base(
                &base_wire,
                &mut bpos,
                &mut dec_base_y,
                64,
                8,
                8,
                &lq,
                !is_scc,
                &mut q_base,
            )
            .unwrap();
            decode_plane_spectral_base(
                &base_wire,
                &mut bpos,
                &mut dec_base_cb,
                32,
                4,
                4,
                &cq,
                !is_scc,
                &mut q_base,
            )
            .unwrap();
            decode_plane_spectral_base(
                &base_wire,
                &mut bpos,
                &mut dec_base_cr,
                32,
                4,
                4,
                &cq,
                !is_scc,
                &mut q_base,
            )
            .unwrap();
            assert_eq!(bpos, base_wire.len());
            assert_eq!(dec_base_y, base_y);
            assert_eq!(dec_base_cb, base_cb);
            assert_eq!(dec_base_cr, base_cr);

            // Decode Pass 2 -> verify 100% bit-exact match with single-pass Full-Res DCT!
            let mut dec_full_y = [0i32; 64 * 64];
            let mut dec_full_cb = [0i32; 32 * 32];
            let mut dec_full_cr = [0i32; 32 * 32];
            let mut hpos = 0usize;
            decode_plane_spectral_hf(
                &hf_wire,
                &mut hpos,
                &q_base[..64 * SPECTRAL_SPLIT],
                &mut dec_full_y,
                64,
                8,
                8,
                &lq,
                !is_scc,
            )
            .unwrap();
            decode_plane_spectral_hf(
                &hf_wire,
                &mut hpos,
                &q_base[64 * SPECTRAL_SPLIT..80 * SPECTRAL_SPLIT],
                &mut dec_full_cb,
                32,
                4,
                4,
                &cq,
                !is_scc,
            )
            .unwrap();
            decode_plane_spectral_hf(
                &hf_wire,
                &mut hpos,
                &q_base[80 * SPECTRAL_SPLIT..],
                &mut dec_full_cr,
                32,
                4,
                4,
                &cq,
                !is_scc,
            )
            .unwrap();
            assert_eq!(hpos, hf_wire.len());
            assert_eq!(
                dec_full_y, single_y,
                "Pass 1+2 Y must be bit-identical to single-pass DCT (is_scc={is_scc})"
            );
            assert_eq!(
                dec_full_cb, single_cb,
                "Pass 1+2 Cb must be bit-identical to single-pass DCT"
            );
            assert_eq!(
                dec_full_cr, single_cr,
                "Pass 1+2 Cr must be bit-identical to single-pass DCT"
            );
        }

        // 2. Full encoder/decoder lifecycle (Tab switch burst -> SpectralBase -> Stage-1 HF ->
        //    Stage-2 Lossless + interruption before Pass 2) on BOTH CPU and VRAM GPU!
        let run_lifecycle = |label: &str,
                             mut enc_fn: Box<
            dyn FnMut(&mut SmartTileEncoder, &[u8], u8) -> SmartTilePacket,
        >| {
            let mut enc = SmartTileEncoder::new();
            let mut dec = SmartTileDecoder::new();

            let p0 = enc_fn(&mut enc, &page0, 75);
            dec.decode(w, h, &p0.payload).unwrap();

            // Tab switch burst (135 dirty tiles >= SPECTRAL_BURST_MIN_TILES)
            let p1 = enc_fn(&mut enc, &page1, 75);
            assert!(
                p1.used_lossy,
                "{label}: 135-tile tab switch should use lossy spectral base"
            );
            let spectral_count = enc
                .tiles
                .iter()
                .filter(|t| matches!(t.fidelity, TileFidelity::SpectralBase { .. }))
                .count();
            assert!(
                spectral_count >= 60,
                "{label}: expected >= 60 SpectralBase tiles on tab switch, got {spectral_count}"
            );
            assert_eq!(
                enc.pending_refresh_stage(),
                Some(RefreshStage::FastDct),
                "{label}: SpectralBase tiles must schedule Stage-1 FastDct"
            );
            let d1 = dec.decode(w, h, &p1.payload).unwrap();
            assert_eq!(
                dec.spectral_cache.len(),
                spectral_count,
                "{label}: decoder spectral cache count must match encoder"
            );
            if !enc.vram_resident {
                assert_eq!(
                    d1, enc.ref_bgra,
                    "{label}: Pass 1 decoder/encoder ref drift"
                );
            }

            // Stage-1 Pass 2 (Spectral HF): drain all FastDct chunks
            let mut hf_bytes = 0usize;
            while enc.pending_refresh_stage() == Some(RefreshStage::FastDct) {
                let pkt = enc.encode_lossless_refresh(512, 512 * 1024).unwrap();
                hf_bytes += pkt.payload.len();
                let d_hf = dec.decode(w, h, &pkt.payload).unwrap();
                if !enc.vram_resident {
                    assert_eq!(
                        d_hf, enc.ref_bgra,
                        "{label}: Pass 2 HF decoder/encoder ref drift"
                    );
                }
            }
            assert!(
                enc.spectral_pending.is_empty() && dec.spectral_cache.is_empty(),
                "{label}: spectral caches must be empty after Stage-1 Pass 2 completes"
            );
            assert!(
                hf_bytes > 0,
                "{label}: expected non-empty HF refinement bytes"
            );

            // Stage-2 Lossless lock-in
            let mut final_img = Vec::new();
            while let Some(pkt) = enc.encode_lossless_refresh(512, 512 * 1024) {
                final_img = dec.decode(w, h, &pkt.payload).unwrap();
            }
            assert_eq!(
                final_img, page1,
                "{label}: Stage-2 lossless refresh must restore 100% bit-exact page1"
            );

            // Interruption safety: switch to page2 (SpectralBase pending), then immediately switch
            // to page3 BEFORE Pass 2 lands, then drain to lossless!
            let p2 = enc_fn(&mut enc, &page2, 75);
            dec.decode(w, h, &p2.payload).unwrap();
            assert!(
                !enc.spectral_pending.is_empty(),
                "{label}: page2 should queue SpectralBase"
            );

            let p3 = enc_fn(&mut enc, &page3, 75);
            let d3 = dec.decode(w, h, &p3.payload).unwrap();
            if !enc.vram_resident {
                assert_eq!(
                    d3, enc.ref_bgra,
                    "{label}: interrupted SpectralBase must stay bit-exact"
                );
            }
            let mut final3 = d3;
            while let Some(pkt) = enc.encode_lossless_refresh(512, 512 * 1024) {
                final3 = dec.decode(w, h, &pkt.payload).unwrap();
            }
            assert_eq!(
                final3, page3,
                "{label}: interrupted SpectralBase must converge to bit-exact page3"
            );
        };

        run_lifecycle(
            "CPU",
            Box::new(move |enc, bgra, q| enc.encode(w, h, bgra, q)),
        );

        #[cfg(feature = "gpu-encoder")]
        if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
            let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("spectral_vram_tex"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Bgra8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let gframe = vram::GpuTextureFrame {
                engine: Arc::clone(&engine),
                texture: tex.clone(),
                view,
                width: w,
                height: h,
                crop_x: 0,
                crop_y: 0,
                rb_swizzle: false,
                external_memory: false,
            };
            run_lifecycle(
                "VRAM",
                Box::new(move |enc, bgra, q| {
                    engine.queue().write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        bgra,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(w * 4),
                            rows_per_image: Some(h),
                        },
                        wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                    );
                    enc.encode_gpu_texture(&gframe, q).unwrap()
                }),
            );
        }
    }

    #[test]
    fn spectral_progressive_decoder_rejects_malformed_packets() {
        let make_pkt = |mode: u8, body: &[u8]| -> Vec<u8> {
            let mut raw = vec![PACKET_VERSION, 0, 75, 0, 1, 0, 0, 0, 0, 0, 0, 0, mode];
            raw.extend_from_slice(body);
            lz4_flex::compress_prepend_size(&raw)
        };

        let mut dec = SmartTileDecoder::new();
        // Initialize 64x64 frame with a solid tile.
        let init = make_pkt(MODE_SOLID, &[10, 20, 30]);
        dec.decode(64, 64, &init).unwrap();

        // 1. Orphan MODE_FLAG_SPECTRAL_HF without prior base state.
        assert!(dec
            .decode(
                64,
                64,
                &make_pkt(MODE_DCT_INTRA | MODE_FLAG_SPECTRAL_HF, &[0; 96])
            )
            .is_err());
        assert!(dec
            .decode(
                64,
                64,
                &make_pkt(MODE_DCT_SCC_INTRA | MODE_FLAG_SPECTRAL_HF, &[0; 96])
            )
            .is_err());

        // 2. Both SPECTRAL_BASE and SPECTRAL_HF set simultaneously.
        assert!(dec
            .decode(
                64,
                64,
                &make_pkt(
                    MODE_DCT_INTRA | MODE_FLAG_SPECTRAL_BASE | MODE_FLAG_SPECTRAL_HF,
                    &[0; 256]
                )
            )
            .is_err());

        // 3. Spectral flags combined with ALPHA or MV.
        assert!(dec
            .decode(
                64,
                64,
                &make_pkt(
                    MODE_DCT_INTRA | MODE_FLAG_SPECTRAL_BASE | MODE_FLAG_ALPHA,
                    &[0; 256]
                )
            )
            .is_err());
        assert!(dec
            .decode(
                64,
                64,
                &make_pkt(
                    MODE_DCT_INTRA | MODE_FLAG_SPECTRAL_BASE | MODE_FLAG_MV,
                    &[0; 256]
                )
            )
            .is_err());

        // 4. Valid non-SCC Spectral Base followed by mismatched SCC Spectral HF -> Err!
        let mut base_body = Vec::new();
        // 96 blocks (64 Y + 16 Cb + 16 Cr), each DC=0, EOB=0
        for _ in 0..96 {
            base_body.push(0);
            base_body.push(0);
        }
        dec.decode(
            64,
            64,
            &make_pkt(MODE_DCT_INTRA | MODE_FLAG_SPECTRAL_BASE, &base_body),
        )
        .unwrap();
        assert_eq!(dec.spectral_cache.len(), 1);
        assert!(dec
            .decode(
                64,
                64,
                &make_pkt(MODE_DCT_SCC_INTRA | MODE_FLAG_SPECTRAL_HF, &[0; 96])
            )
            .is_err());
    }

    #[test]
    fn av1_and_jxl_suite_all_8_features_roundtrip_bit_exact_and_reject_bad_packets() {
        // 1. TX_16x16 orthonormal integer DCT/IDCT accuracy & exact bit-exact plane roundtrip.
        let mut blk16 = [0i32; 256];
        for r in 0..16 {
            for c in 0..16 {
                blk16[r * 16 + c] = ((r as i32 * 9 + c as i32 * 5) - 100).clamp(-128, 127);
            }
        }
        let fwd = dct_16x16(&blk16);
        let inv = idct_16x16(&fwd);
        for i in 0..256 {
            assert!(
                (blk16[i] - inv[i]).abs() <= 1,
                "TX_16x16 roundtrip error > 1 at {i}: {} vs {}",
                blk16[i],
                inv[i]
            );
        }

        // 2. Planar / H / V directional Intra prediction + TX_16x16 plane bit-exactness.
        let mut grad_y = [0i32; 64 * 64];
        for y in 0..64usize {
            for x in 0..64usize {
                grad_y[y * 64 + x] = (20 + x * 2 + y) as i32;
            }
        }
        let corners = try_select_planar_intra_pred(&grad_y).expect("gradient must trigger planar");
        let mut planar_pred = [0i32; 64 * 64];
        fill_planar_pred_64(
            &mut planar_pred,
            corners[0],
            corners[1],
            corners[2],
            corners[3],
        );
        let lq = build_quant_table(&BASE_LUMA_QUANT, 75);
        let mut enc_recon = [0i32; 64 * 64];
        let mut tx16_wire = Vec::new();
        encode_and_reconstruct_plane_tx16(
            &grad_y,
            Some(&planar_pred),
            &mut enc_recon,
            &lq,
            Some(corners),
            &mut tx16_wire,
        );
        assert_eq!(tx16_wire[0], PLANE_MODE_TX16 | PLANE_MODE_PLANAR_FLAG);
        // Linear gradient predicted by planar should have near-zero residual!
        assert!(
            tx16_wire.len() < 32,
            "planar + TX_16x16 linear gradient should compress to < 32 B, got {} B",
            tx16_wire.len()
        );
        let mut dec_recon = [0i32; 64 * 64];
        let mut pos = 0usize;
        decode_plane_ext(
            &tx16_wire,
            &mut pos,
            None,
            &mut dec_recon,
            64,
            8,
            8,
            &lq,
            true,
        )
        .unwrap();
        assert_eq!(pos, tx16_wire.len());
        assert_eq!(
            dec_recon, enc_recon,
            "TX_16x16 + Planar decoder must match encoder bit-exact"
        );

        // 3. Subtract-Green MODE_LOSSLESS_RESIDUAL saves bandwidth on correlated luma residuals.
        let mut ref_bgra = vec![0u8; 64 * 64 * 4];
        let mut cur_bgra = vec![0u8; 64 * 64 * 4];
        for i in 0..(64 * 64) {
            let p = i * 4;
            let base = ((i * 3 + (i >> 6) * 5) & 0xFF) as u8;
            ref_bgra[p] = base;
            ref_bgra[p + 1] = base.wrapping_add(17);
            ref_bgra[p + 2] = base.wrapping_add(43);
            ref_bgra[p + 3] = 255;
            let delta = ((i % 7) as i8) - 3;
            cur_bgra[p] = ref_bgra[p].wrapping_add(delta as u8);
            cur_bgra[p + 1] = ref_bgra[p + 1].wrapping_add(delta as u8);
            cur_bgra[p + 2] = ref_bgra[p + 2].wrapping_add(delta as u8);
            cur_bgra[p + 3] = 255;
        }
        let mut cache = RowColorCache::new();
        let mut samples = Vec::new();
        let mut res_wire = Vec::new();
        let mut ref_copy = ref_bgra.clone();
        write_lossless_refinement_tile(
            &mut ref_copy,
            &cur_bgra,
            64,
            0,
            0,
            64,
            64,
            &mut cache,
            &mut samples,
            &mut res_wire,
        );
        assert_eq!(
            res_wire[0],
            MODE_LOSSLESS_RESIDUAL | MODE_FLAG_SUBTRACT_GREEN,
            "correlated RGB residual should select Subtract-Green"
        );
        let mut rpos = 1usize;
        let mut dec_bgra = ref_bgra.clone();
        decode_lossless_residual_tile(
            &res_wire,
            &mut rpos,
            false,
            true,
            &mut dec_bgra,
            64,
            0,
            0,
            64,
            64,
        )
        .unwrap();
        assert_eq!(
            dec_bgra, cur_bgra,
            "Subtract-Green residual must decode 100% bit-exact"
        );

        // 4. 4-Context Split rANS roundtrip on structured DCT-like byte stream.
        let mut dct_stream = Vec::with_capacity(4096);
        for i in 0..1024usize {
            dct_stream.push(0); // EOB
            dct_stream.push(((i % 5) + 1) as u8); // run token 1..5
            dct_stream.push(if (i & 1) == 0 { 1 } else { 255 }); // +-1 coeff
            dct_stream.push(0); // EOB
        }
        let lz4 = lz4_flex::compress_prepend_size(&dct_stream);
        if let Some(rans_pkt) = rans::compress_lz4_body_with_rans(dct_stream.len(), &lz4) {
            let round = rans::decompress_rans_bounded(&rans_pkt, dct_stream.len() + 64).unwrap();
            assert_eq!(
                round, dct_stream,
                "4-context rANS roundtrip must be bit-exact"
            );
        }

        // 5. JPEG XL AQ delta_q differentiation (smooth vs busy texture on congested Q=68, off at Q>=82).
        let smooth_dq = compute_tile_aq_delta_q(&grad_y, 68);
        assert_eq!(
            smooth_dq, 4,
            "smooth gradient at Q68 should get AQ delta_q = +4"
        );
        let mut noisy_y = [0i32; 64 * 64];
        for (i, slot) in noisy_y.iter_mut().enumerate() {
            *slot = if ((i ^ (i >> 6)) & 1) == 0 { 220 } else { 30 };
        }
        let noisy_dq = compute_tile_aq_delta_q(&noisy_y, 68);
        assert_eq!(
            noisy_dq, -4,
            "high-frequency texture at Q68 should get AQ delta_q = -4"
        );
        assert_eq!(
            compute_tile_aq_delta_q(&noisy_y, 85),
            0,
            "AQ disabled on high-Q local links"
        );

        // 6. CBP bitmask & all-zero plane + malformed CBP/TX16/Planar rejection.
        let mut all_zero = [[0i32; 64]; 64];
        let mut zero_wire = Vec::new();
        encode_plane_qblocks(&mut all_zero, 8, 8, &mut zero_wire);
        assert_eq!(zero_wire, vec![PLANE_MODE_ZERO]);

        let mut bad_pos = 0usize;
        let mut dummy_recon = [0i32; 64 * 64];
        // Invalid TX16 on SCC (`apply_loop_filter = false`)
        assert!(decode_plane_ext(
            &[PLANE_MODE_TX16, 0, 0],
            &mut bad_pos,
            None,
            &mut dummy_recon,
            64,
            8,
            8,
            &lq,
            false
        )
        .is_err());
        // Invalid Planar on Inter (`ref_plane.is_some()`)
        bad_pos = 0;
        assert!(decode_plane_ext(
            &[PLANE_MODE_PLANAR_FLAG | PLANE_MODE_ZERO, 0, 0, 0, 0],
            &mut bad_pos,
            Some(&grad_y),
            &mut dummy_recon,
            64,
            8,
            8,
            &lq,
            true
        )
        .is_err());
        // Invalid CBP setting bits beyond 4 blocks (2x2 chroma)
        bad_pos = 0;
        assert!(decode_plane_ext(
            &[PLANE_MODE_CBP, 0xFF],
            &mut bad_pos,
            None,
            &mut dummy_recon,
            32,
            2,
            2,
            &lq,
            true
        )
        .is_err());
    }

    #[test]
    fn av1_and_jxl_wave2_all_7_features_roundtrip_bit_exact_and_reject_bad_packets() {
        let lq = build_quant_table(&BASE_LUMA_QUANT, 75);

        // #2 Inter AC quantization deadzone & #5 temporal micro-noise gate.
        assert_eq!(quantize_div(6, 10), 1);
        assert_eq!(quantize_div_deadzone(6, 10), 0);
        assert_eq!(quantize_div_deadzone(-6, 10), 0);
        assert_eq!(quantize_div_deadzone(7, 10), 1);
        let low_q = build_quant_table(&BASE_LUMA_QUANT, 40);
        assert!(low_q[0] >= 18);
        let ref_y = [120i32; 64 * 64];
        let mut noisy_y = [120i32; 64 * 64];
        for (i, slot) in noisy_y.iter_mut().enumerate() {
            *slot = 120 + if (i & 1) == 0 { 1 } else { -1 };
        }
        let mut recon_y = [0i32; 64 * 64];
        let mut gated_wire = Vec::new();
        encode_and_reconstruct_plane_ext(
            &noisy_y,
            Some(&ref_y),
            &mut recon_y,
            64,
            8,
            8,
            &low_q,
            true,
            &mut gated_wire,
        );
        assert_eq!(
            gated_wire,
            vec![PLANE_MODE_ZERO],
            "temporal micro-noise gate should suppress +-1 video sensor noise to PLANE_MODE_ZERO"
        );

        // #3 JPEG-LS / JPEG XL MED gradient predictor + Subtract-Green lossless raw.
        let mut grad_bgra = vec![0u8; 64 * 64 * 4];
        for y in 0..64usize {
            for x in 0..64usize {
                let p = (y * 64 + x) * 4;
                grad_bgra[p] = (20 + x * 2 + y) as u8;
                grad_bgra[p + 1] = (40 + x * 2 + y) as u8;
                grad_bgra[p + 2] = (60 + x * 2 + y) as u8;
                grad_bgra[p + 3] = 255;
            }
        }
        let mut med_wire = Vec::new();
        write_lossless_raw_or_med(&grad_bgra, 64, 0, 0, 64, 64, &mut med_wire);
        assert_eq!(
            med_wire[0],
            MODE_LOSSLESS_RAW | MODE_FLAG_LOSSLESS_MED,
            "smooth RGB gradient should select MED + Subtract-Green"
        );
        let med_lz4 = lz4_flex::compress_prepend_size(&med_wire);
        assert!(
            med_lz4.len() < 512,
            "MED gradient tile should LZ4-compress far below 16 KiB, got {} B",
            med_lz4.len()
        );
        let mut med_dec = vec![0u8; 64 * 64 * 4];
        let mut mpos = 1usize;
        decode_lossless_med_tile(&med_wire, &mut mpos, &mut med_dec, 64, 0, 0, 64, 64).unwrap();
        assert_eq!(mpos, med_wire.len());
        assert_eq!(
            med_dec, grad_bgra,
            "MED lossless decode must be 100% bit-exact"
        );

        // #1 Persistent Tile Cache (512-slot lockstep ring cache for instant tab-switch-back).
        let (cw, ch) = (256u32, 128u32);
        let mut tab_a = vec![0u8; (cw * ch * 4) as usize];
        let mut tab_b = vec![0u8; (cw * ch * 4) as usize];
        for y in 0..ch as usize {
            for x in 0..cw as usize {
                let p = (y * cw as usize + x) * 4;
                // Rich non-solid pattern for Tab A
                tab_a[p] = ((x * 5 + y * 3) & 0xFF) as u8;
                tab_a[p + 1] = (((x * 7) ^ (y * 11)) & 0xFF) as u8;
                tab_a[p + 2] = ((x * 13 + y * 2) & 0xFF) as u8;
                tab_a[p + 3] = 255;
                // Distinct rich pattern for Tab B
                tab_b[p] = ((x * 11 + y * 17 + 80) & 0xFF) as u8;
                tab_b[p + 1] = ((x * 3 + y * 19 + 40) & 0xFF) as u8;
                tab_b[p + 2] = (((x * 17) ^ (y * 5)) & 0xFF) as u8;
                tab_b[p + 3] = 255;
            }
        }
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();
        let p1 = enc.encode(cw, ch, &tab_a, 80);
        dec.decode(cw, ch, &p1.payload).unwrap();
        assert_eq!(dec.bgra.as_slice(), tab_a.as_slice());
        let p2 = enc.encode(cw, ch, &tab_b, 80);
        dec.decode(cw, ch, &p2.payload).unwrap();
        assert_eq!(dec.bgra.as_slice(), tab_b.as_slice());
        // Simulate pausing on Tab B (> MOTION_WINDOW_MS) before switching back to Tab A.
        for t in &mut enc.tiles {
            t.motion_streak = 0;
        }
        // Switching back to Tab A should hit the persistent tile cache for all 8 tiles!
        let p3 = enc.encode(cw, ch, &tab_a, 80);
        dec.decode(cw, ch, &p3.payload).unwrap();
        assert_eq!(
            dec.bgra.as_slice(),
            tab_a.as_slice(),
            "Persistent Tile Cache switch-back must be 100% lossless"
        );
        assert_eq!(dec.bgra.as_slice(), enc.ref_bgra.as_slice());
        assert!(
            p3.payload.len() < 160,
            "Tab-switch-back of 8 rich 64x64 tiles should be tiny via cache hits, got {} B",
            p3.payload.len()
        );

        // #4 32x32 Sub-Tile Motion Vectors (moving object crossing static background).
        let (qw, qh) = (128u32, 128u32);
        let mut prev_q = vec![0u8; (qw * qh * 4) as usize];
        let mut cur_q = vec![0u8; (qw * qh * 4) as usize];
        for y in 0..qh as usize {
            for x in 0..qw as usize {
                let p = (y * qw as usize + x) * 4;
                // Smooth natural-image-like 2D luminance/color variation (realistic video texture)
                let fx = (x as f32 * 0.18).sin() * 55.0 + (y as f32 * 0.14).cos() * 55.0;
                let v = (128.0 + fx).clamp(0.0, 255.0) as u8;
                prev_q[p] = v;
                prev_q[p + 1] = ((128.0 + (x as f32 * 0.11 + y as f32 * 0.17).sin() * 90.0)
                    .clamp(0.0, 255.0)) as u8;
                prev_q[p + 2] = v.saturating_add(20);
                prev_q[p + 3] = 255;
            }
        }
        cur_q.copy_from_slice(&prev_q);
        // Move right half of tile (64, 64) — i.e., x in 96..128, y in 64..128 — by (+6, +4)
        for y in 64..128usize {
            for x in 96..128usize {
                let dst = (y * qw as usize + x) * 4;
                let src = ((y - 4) * qw as usize + (x - 6)) * 4;
                cur_q[dst..dst + 4].copy_from_slice(&prev_q[src..src + 4]);
            }
        }
        let qm = try_find_quad_mvs_32x32(&prev_q, &cur_q, qw, qh, 64, 64, 64, (0, 0))
            .expect("split static/moving 64x64 tile should trigger 32x32 quad MVs");
        assert_eq!(qm[0], (0, 0));
        assert_eq!(qm[2], (0, 0));
        assert_eq!(qm[1], (12, 8));
        assert_eq!(qm[3], (12, 8));

        // #6 4:4:4 Chroma Mode (`FLAG_CHROMA_444` at quality >= 85).
        let (fw, fh) = (256u32, 128u32);
        let mut f444_a = vec![0u8; (fw * fh * 4) as usize];
        let mut f444_b = vec![0u8; (fw * fh * 4) as usize];
        for y in 0..fh as usize {
            for x in 0..fw as usize {
                let p = (y * fw as usize + x) * 4;
                // Photographic multi-color texture (>16 colors, non-SCC) with sharp 1px chroma detail
                let base = ((x * 3 + y * 5) & 0x7F) as u8;
                let red = ((x + y) & 1) == 0;
                f444_a[p] = if red {
                    20 + (base >> 2)
                } else {
                    180 + (base >> 2)
                };
                f444_a[p + 1] = 80 + (base >> 1);
                f444_a[p + 2] = if red {
                    180 + (base >> 2)
                } else {
                    20 + (base >> 2)
                };
                f444_a[p + 3] = 255;
                f444_b[p] = if !red {
                    24 + (base >> 2)
                } else {
                    176 + (base >> 2)
                };
                f444_b[p + 1] = 84 + (base >> 1);
                f444_b[p + 2] = if !red {
                    176 + (base >> 2)
                } else {
                    24 + (base >> 2)
                };
                f444_b[p + 3] = 255;
            }
        }
        let mut enc444 = SmartTileEncoder::new();
        let mut dec444 = SmartTileDecoder::new();
        let k444 = enc444.encode(fw, fh, &f444_a, 88);
        dec444.decode(fw, fh, &k444.payload).unwrap();
        // Trigger motion streak >= 2 so lossy DCT runs at Q=88 -> FLAG_CHROMA_444
        let m1 = enc444.encode(fw, fh, &f444_b, 88);
        dec444.decode(fw, fh, &m1.payload).unwrap();
        let m2 = enc444.encode(fw, fh, &f444_a, 88);
        dec444.decode(fw, fh, &m2.payload).unwrap();
        let m3 = enc444.encode(fw, fh, &f444_b, 88);
        assert!(
            m3.used_lossy,
            "Q=88 motion frame should encode as lossy DCT"
        );
        assert_ne!(
            enc444.scratch_packet[1] & FLAG_CHROMA_444,
            0,
            "Q=88 motion frame should set FLAG_CHROMA_444"
        );
        dec444.decode(fw, fh, &m3.payload).unwrap();
        assert_eq!(
            dec444.bgra.as_slice(),
            enc444.ref_bgra.as_slice(),
            "4:4:4 chroma decode must match encoder bit-exact"
        );

        // #7 ADST + Rectangular TX_16x8 & TX_8x16 transforms: accuracy, classification & roundtrip.
        let mut blk8 = [0i32; 64];
        for r in 0..8 {
            for c in 0..8 {
                blk8[r * 8 + c] = ((r as i32 + 1) * (c as i32 + 1) * 3 - 80).clamp(-128, 127);
            }
        }
        let adst_inv = iadst_8x8(&adst_8x8(&blk8));
        for i in 0..64 {
            assert!(
                (blk8[i] - adst_inv[i]).abs() <= 1,
                "ADST 8x8 roundtrip err > 1 at {i}: {} vs {}",
                blk8[i],
                adst_inv[i]
            );
        }
        let mut blk128 = [0i32; 128];
        for (i, slot) in blk128.iter_mut().enumerate() {
            *slot = ((i as i32 * 7) % 200) - 100;
        }
        let r16x8 = idct_16x8(&dct_16x8(&blk128));
        let r8x16 = idct_8x16(&dct_8x16(&blk128));
        for i in 0..128 {
            assert!((blk128[i] - r16x8[i]).abs() <= 1, "TX_16x8 err > 1 at {i}");
            assert!((blk128[i] - r8x16[i]).abs() <= 1, "TX_8x16 err > 1 at {i}");
        }

        let mut h_stripes = [0i32; 64 * 64];
        let mut v_stripes = [0i32; 64 * 64];
        for y in 0..64usize {
            for x in 0..64usize {
                h_stripes[y * 64 + x] = if (y & 2) == 0 { 200 } else { 40 };
                v_stripes[y * 64 + x] = if (x & 2) == 0 { 200 } else { 40 };
            }
        }
        assert_eq!(classify_luma_tx_64(&h_stripes), PLANE_MODE_TX16X8);
        assert_eq!(classify_luma_tx_64(&v_stripes), PLANE_MODE_TX8X16);

        // Roundtrip plane encode/decode for ADST, TX_16x8, and TX_8x16.
        for &(mode, plane) in &[
            (PLANE_MODE_ADST, &h_stripes),
            (PLANE_MODE_TX16X8, &h_stripes),
            (PLANE_MODE_TX8X16, &v_stripes),
        ] {
            let mut enc_r = [0i32; 64 * 64];
            let mut dec_r = [0i32; 64 * 64];
            let mut wire = Vec::new();
            match mode {
                PLANE_MODE_ADST => {
                    encode_and_reconstruct_plane_adst(plane, None, &mut enc_r, &lq, None, &mut wire)
                }
                PLANE_MODE_TX16X8 => encode_and_reconstruct_plane_rect(
                    plane, None, &mut enc_r, &lq, None, true, &mut wire,
                ),
                PLANE_MODE_TX8X16 => encode_and_reconstruct_plane_rect(
                    plane, None, &mut enc_r, &lq, None, false, &mut wire,
                ),
                _ => unreachable!(),
            }
            assert_eq!(wire[0], mode);
            let mut pos = 0usize;
            decode_plane_ext(&wire, &mut pos, None, &mut dec_r, 64, 8, 8, &lq, true).unwrap();
            assert_eq!(pos, wire.len());
            assert_eq!(dec_r, enc_r, "plane mode {mode} must decode bit-exact");
        }

        // Malformed packet rejection for new plane modes.
        let mut dummy_recon = [0i32; 64 * 64];
        for &bad_mode in &[PLANE_MODE_ADST, PLANE_MODE_TX16X8, PLANE_MODE_TX8X16] {
            let mut bad_pos = 0usize;
            assert!(
                decode_plane_ext(
                    &[bad_mode, 0, 0, 0, 0, 0, 0, 0, 0],
                    &mut bad_pos,
                    None,
                    &mut dummy_recon,
                    64,
                    8,
                    8,
                    &lq,
                    false
                )
                .is_err(),
                "plane mode {bad_mode} must be rejected on SCC planes"
            );
            bad_pos = 0;
            assert!(
                decode_plane_ext(
                    &[bad_mode, 0],
                    &mut bad_pos,
                    None,
                    &mut dummy_recon,
                    64,
                    8,
                    8,
                    &lq,
                    true
                )
                .is_err(),
                "truncated CBP for plane mode {bad_mode} must be rejected"
            );
        }

        // Regression test: TextRamp (antialiased text) + semi-transparent tiles + VRAM/CPU lockstep.
        // Ensures `MODE_PALETTE | MODE_FLAG_TEXT_RAMP` never desyncs `tile_cache` between encoder & decoder!
        let (tw_w, tw_h) = (256u32, 128u32);
        let mut ui_a = vec![0u8; (tw_w * tw_h * 4) as usize];
        let mut ui_b = vec![0u8; (tw_w * tw_h * 4) as usize];
        for y in 0..tw_h as usize {
            for x in 0..tw_w as usize {
                let p = (y * tw_w as usize + x) * 4;
                if x < 128 {
                    // Left half: smooth 24-shade grayscale antialiased text ramp on dark bg (triggers TextRamp!)
                    let t = ((x + y) % 24) as u8;
                    let v = 30 + t * 8;
                    ui_a[p] = v;
                    ui_a[p + 1] = v;
                    ui_a[p + 2] = v;
                    ui_a[p + 3] = 255;
                    let v2 = 20 + (((x * 2 + y) % 24) as u8) * 9;
                    ui_b[p] = v2;
                    ui_b[p + 1] = v2;
                    ui_b[p + 2] = v2;
                    ui_b[p + 3] = 255;
                } else {
                    // Right half: rich multi-color lossless UI (inserted into tile_cache)
                    ui_a[p] = ((x * 5 + y * 3) & 0xFF) as u8;
                    ui_a[p + 1] = (((x * 7) ^ (y * 11)) & 0xFF) as u8;
                    ui_a[p + 2] = ((x * 13 + y * 2) & 0xFF) as u8;
                    ui_a[p + 3] = if y >= 64 { 200 } else { 255 }; // semi-transparent bottom-right!
                    ui_b[p] = ((x * 11 + y * 17 + 60) & 0xFF) as u8;
                    ui_b[p + 1] = ((x * 3 + y * 19 + 30) & 0xFF) as u8;
                    ui_b[p + 2] = (((x * 17) ^ (y * 5)) & 0xFF) as u8;
                    ui_b[p + 3] = if y >= 64 { 180 } else { 255 };
                }
            }
        }
        let mut enc_lock = SmartTileEncoder::new();
        let mut dec_lock = SmartTileDecoder::new();
        let lp1 = enc_lock.encode(tw_w, tw_h, &ui_a, 80);
        dec_lock.decode(tw_w, tw_h, &lp1.payload).unwrap();
        assert_eq!(enc_lock.tile_cache.next_slot, dec_lock.tile_cache.next_slot);
        assert_eq!(dec_lock.bgra.as_slice(), enc_lock.ref_bgra.as_slice());

        let lp2 = enc_lock.encode(tw_w, tw_h, &ui_b, 80);
        dec_lock.decode(tw_w, tw_h, &lp2.payload).unwrap();
        assert_eq!(enc_lock.tile_cache.next_slot, dec_lock.tile_cache.next_slot);
        assert_eq!(dec_lock.bgra.as_slice(), enc_lock.ref_bgra.as_slice());

        for t in &mut enc_lock.tiles {
            t.motion_streak = 0;
        }
        let lp3 = enc_lock.encode(tw_w, tw_h, &ui_a, 80);
        dec_lock.decode(tw_w, tw_h, &lp3.payload).unwrap();
        assert_eq!(
            enc_lock.tile_cache.next_slot, dec_lock.tile_cache.next_slot,
            "CPU tile_cache must stay in lockstep across TextRamp + alpha + cache hits"
        );
        assert_eq!(dec_lock.bgra.as_slice(), enc_lock.ref_bgra.as_slice());

        #[cfg(feature = "gpu-encoder")]
        if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
            let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("tile_cache_lockstep_vram_tex"),
                size: wgpu::Extent3d {
                    width: tw_w,
                    height: tw_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Bgra8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let gframe = vram::GpuTextureFrame {
                engine: Arc::clone(&engine),
                texture: tex.clone(),
                view,
                width: tw_w,
                height: tw_h,
                crop_x: 0,
                crop_y: 0,
                rb_swizzle: false,
                external_memory: false,
            };
            let upload = |src: &[u8]| {
                engine.queue().write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    src,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(tw_w * 4),
                        rows_per_image: Some(tw_h),
                    },
                    wgpu::Extent3d {
                        width: tw_w,
                        height: tw_h,
                        depth_or_array_layers: 1,
                    },
                );
            };
            let mut venc = SmartTileEncoder::new();
            let mut vdec = SmartTileDecoder::new();
            upload(&ui_a);
            let vp1 = venc.encode_gpu_texture(&gframe, 80).unwrap();
            vdec.decode(tw_w, tw_h, &vp1.payload).unwrap();
            assert_eq!(
                venc.tile_cache.next_slot, vdec.tile_cache.next_slot,
                "VRAM keyframe tile_cache must stay in lockstep across TextRamp + alpha"
            );
            upload(&ui_b);
            let vp2 = venc.encode_gpu_texture(&gframe, 80).unwrap();
            vdec.decode(tw_w, tw_h, &vp2.payload).unwrap();
            assert_eq!(
                venc.tile_cache.next_slot, vdec.tile_cache.next_slot,
                "VRAM delta tile_cache must stay in lockstep across TextRamp + alpha"
            );
            for t in &mut venc.tiles {
                t.motion_streak = 0;
            }
            upload(&ui_a);
            let vp3 = venc.encode_gpu_texture(&gframe, 80).unwrap();
            vdec.decode(tw_w, tw_h, &vp3.payload).unwrap();
            assert_eq!(
                venc.tile_cache.next_slot, vdec.tile_cache.next_slot,
                "VRAM switch-back tile_cache must stay in lockstep"
            );
            // Right half (x >= 128) is 100% lossless and must match ui_a bit-exact!
            for y in 0..tw_h as usize {
                let row = y * tw_w as usize * 4;
                assert_eq!(
                    &vdec.bgra[row + 128 * 4..row + tw_w as usize * 4],
                    &ui_a[row + 128 * 4..row + tw_w as usize * 4],
                    "VRAM cache-hit right-half row {y} must match ui_a bit-exact"
                );
            }
        }
    }

    #[test]
    fn audit_wave2_end_to_end_and_adversarial_validation() {
        // 1. End-to-end 32x32 quad-MVs + OBMC 4px damage expansion on a <32-tile window.
        let (qw, qh) = (128u32, 128u32);
        let mut qf0 = vec![0u8; (qw * qh * 4) as usize];
        for y in 0..qh as usize {
            for x in 0..qw as usize {
                let p = (y * qw as usize + x) * 4;
                let fx = (x as f32 * 0.18).sin() * 55.0 + (y as f32 * 0.14).cos() * 55.0;
                let v = (128.0 + fx).clamp(0.0, 255.0) as u8;
                qf0[p] = v;
                qf0[p + 1] = ((128.0 + (x as f32 * 0.11 + y as f32 * 0.17).sin() * 90.0)
                    .clamp(0.0, 255.0)) as u8;
                qf0[p + 2] = v.saturating_add(20);
                qf0[p + 3] = 255;
            }
        }
        let mut qf1 = qf0.clone();
        // Left half of tile (1, 1) shifts (+2, 0); right half shifts (+6, +4) -> full 64x64 quad-MV tile!
        for y in 64..128usize {
            for x in 64..96usize {
                let dst = (y * qw as usize + x) * 4;
                let src = (y * qw as usize + (x - 2)) * 4;
                qf1[dst..dst + 4].copy_from_slice(&qf0[src..src + 4]);
            }
            for x in 96..128usize {
                let dst = (y * qw as usize + x) * 4;
                let src = ((y - 4) * qw as usize + (x - 6)) * 4;
                qf1[dst..dst + 4].copy_from_slice(&qf0[src..src + 4]);
            }
        }
        let mut qenc = SmartTileEncoder::new();
        let mut qdec = SmartTileDecoder::new();
        let qp0 = qenc.encode(qw, qh, &qf0, 70);
        qdec.decode(qw, qh, &qp0.payload).unwrap();
        // Force motion_streak >= 2 on tile (1, 1) so lossy Inter + quad-MV search fires.
        for t in &mut qenc.tiles {
            t.motion_streak = MOTION_STREAK_THRESHOLD;
        }
        let qp1 = qenc.encode(qw, qh, &qf1, 70);
        let (_, q_dmg) = qdec.decode_with_damage(qw, qh, &qp1.payload).unwrap();
        assert_eq!(qdec.bgra.as_slice(), qenc.ref_bgra.as_slice());
        assert!(
            q_dmg.iter().any(|&(dx, dy, _, _)| dx == 60 && dy == 60),
            "video tile (64,64) damage must expand by 4px to (60,60) for OBMC, got {q_dmg:?}"
        );

        // 2. End-to-end opaque Intra TX_16x16 / TX_16x8 / TX_8x16 / ADST on a <96-tile resize keyframe.
        let (iw, ih) = (256u32, 64u32); // 4 opaque 64x64 tiles
        let mut intra_fb = vec![0u8; (iw * ih * 4) as usize];
        for y in 0..ih as usize {
            for x in 0..iw as usize {
                let p = (y * iw as usize + x) * 4;
                let v = match x / 64 {
                    0 => (40 + (x % 64) + y) as u8, // smooth -> TX_16x16
                    1 => {
                        if (y & 2) == 0 {
                            200
                        } else {
                            40
                        }
                    } // H-stripes -> TX_16x8
                    2 => {
                        if (x & 2) == 0 {
                            200
                        } else {
                            40
                        }
                    } // V-stripes -> TX_8x16
                    _ => {
                        // Edge-growing residual in BR quadrant -> ADST
                        let lx = x % 64;
                        if lx >= 32 && y >= 32 {
                            ((lx * 7 + y * 11) & 0xFF) as u8
                        } else {
                            120
                        }
                    }
                };
                intra_fb[p] = v;
                intra_fb[p + 1] = v.saturating_add((x & 7) as u8);
                intra_fb[p + 2] = v.saturating_sub((y & 7) as u8);
                intra_fb[p + 3] = 255;
            }
        }
        let mut ienc = SmartTileEncoder::new();
        let mut idec = SmartTileDecoder::new();
        let init_pkt = ienc.encode(64, 64, &vec![0u8; 64 * 64 * 4], 72);
        idec.decode(64, 64, &init_pkt.payload).unwrap();
        ienc.set_resizing(true);
        let ip0 = ienc.encode(iw, ih, &intra_fb, 72);
        assert!(
            ip0.used_lossy,
            "resize keyframe should encode opaque Intra DCT"
        );
        idec.decode(iw, ih, &ip0.payload).unwrap();
        assert_eq!(
            idec.bgra.as_slice(),
            ienc.ref_bgra.as_slice(),
            "opaque Intra variable-TX frame must decode 100% bit-exact"
        );

        // 3. FLAG_CHROMA_444 on partial edge tiles (150x90), semi-transparent alpha, and no cross-tile blur.
        let (pw, ph) = (150u32, 90u32);
        let mut p444_a = vec![0u8; (pw * ph * 4) as usize];
        let mut p444_b = vec![0u8; (pw * ph * 4) as usize];
        for y in 0..ph as usize {
            for x in 0..pw as usize {
                let p = (y * pw as usize + x) * 4;
                let base = ((x * 3 + y * 5) & 0x7F) as u8;
                let red = ((x + y) & 1) == 0;
                p444_a[p] = if red {
                    20 + (base >> 2)
                } else {
                    180 + (base >> 2)
                };
                p444_a[p + 1] = 80 + (base >> 1);
                p444_a[p + 2] = if red {
                    180 + (base >> 2)
                } else {
                    20 + (base >> 2)
                };
                p444_a[p + 3] = if x >= 128 { 190 } else { 255 };
                p444_b[p] = if !red {
                    24 + (base >> 2)
                } else {
                    176 + (base >> 2)
                };
                p444_b[p + 1] = 84 + (base >> 1);
                p444_b[p + 2] = if !red {
                    176 + (base >> 2)
                } else {
                    24 + (base >> 2)
                };
                p444_b[p + 3] = if x >= 128 { 170 } else { 255 };
            }
        }
        let mut penc = SmartTileEncoder::new();
        let mut pdec = SmartTileDecoder::new();
        for f in [&p444_a, &p444_b, &p444_a, &p444_b] {
            let pkt = penc.encode(pw, ph, f, 88);
            pdec.decode(pw, ph, &pkt.payload).unwrap();
            assert_eq!(pdec.bgra.as_slice(), penc.ref_bgra.as_slice());
        }
        assert!(
            pdec.tile_video_scale.iter().all(|&s| s == 0),
            "FLAG_CHROMA_444 tiles must not trigger cross-tile video deblocking blur"
        );

        // 4. MED lossless on smooth alpha-only shadow gradient & partial edge tiles (15x13 and 5x5).
        let mut alpha_grad = vec![0u8; 15 * 13 * 4];
        for y in 0..13usize {
            for x in 0..15usize {
                let p = (y * 15 + x) * 4;
                alpha_grad[p + 3] = (20 + x * 8 + y * 6) as u8;
            }
        }
        let mut med_a_wire = Vec::new();
        write_lossless_raw_or_med(&alpha_grad, 15, 0, 0, 15, 13, &mut med_a_wire);
        assert_eq!(
            med_a_wire[0],
            MODE_LOSSLESS_RAW | MODE_FLAG_LOSSLESS_MED,
            "smooth alpha-only gradient on partial 15x13 tile should select MED"
        );
        let mut med_a_dec = vec![0u8; 15 * 13 * 4];
        let mut apos = 1usize;
        decode_lossless_med_tile(&med_a_wire, &mut apos, &mut med_a_dec, 15, 0, 0, 15, 13).unwrap();
        assert_eq!(med_a_dec, alpha_grad);

        let tiny = vec![42u8; 5 * 5 * 4];
        let mut tiny_wire = Vec::new();
        write_lossless_raw_or_med(&tiny, 5, 0, 0, 5, 5, &mut tiny_wire);
        assert_eq!(
            tiny_wire[0], MODE_LOSSLESS_RAW,
            "<8x8 tile must fall back to RAW"
        );

        // 5. TileRingCache wrap-around & eviction past TILE_CACHE_SLOTS (256 slots).
        let (ww, wh) = (1024u32, 1280u32); // 16 * 20 = 320 > 256 tiles!
        let mut big_a = vec![0u8; (ww * wh * 4) as usize];
        let mut big_b = vec![0u8; (ww * wh * 4) as usize];
        for y in 0..wh as usize {
            for x in 0..ww as usize {
                let p = (y * ww as usize + x) * 4;
                let tx = x / 64;
                let ty = y / 64;
                big_a[p] = ((x * 3 + tx * 17) & 0xFF) as u8;
                big_a[p + 1] = ((y * 5 + ty * 23) & 0xFF) as u8;
                big_a[p + 2] = (((x ^ y) + tx * 7 + ty * 11) & 0xFF) as u8;
                big_a[p + 3] = 255;
                big_b[p] = big_a[p].wrapping_add(37);
                big_b[p + 1] = big_a[p + 1].wrapping_add(73);
                big_b[p + 2] = big_a[p + 2].wrapping_add(111);
                big_b[p + 3] = 255;
            }
        }
        let mut wenc = SmartTileEncoder::new();
        let mut wdec = SmartTileDecoder::new();
        let wp1 = wenc.encode(ww, wh, &big_a, 80);
        wdec.decode(ww, wh, &wp1.payload).unwrap();
        assert_eq!(wenc.tile_cache.num_slots, TILE_CACHE_SLOTS);
        assert_eq!(wenc.tile_cache.next_slot, wdec.tile_cache.next_slot);
        // Switch 2 tiles: one evicted (tile 0) and one still resident (tile 319) -> back to big_a.
        let mut partial_b = big_a.clone();
        for &(tx, ty) in &[(0usize, 0usize), (15usize, 19usize)] {
            for py in 0..64usize {
                let off = ((ty * 64 + py) * ww as usize + tx * 64) * 4;
                partial_b[off..off + 256].copy_from_slice(&big_b[off..off + 256]);
            }
        }
        let wp2 = wenc.encode(ww, wh, &partial_b, 80);
        wdec.decode(ww, wh, &wp2.payload).unwrap();
        for t in &mut wenc.tiles {
            t.motion_streak = 0;
        }
        let wp3 = wenc.encode(ww, wh, &big_a, 80);
        wdec.decode(ww, wh, &wp3.payload).unwrap();
        assert_eq!(wenc.tile_cache.next_slot, wdec.tile_cache.next_slot);
        assert_eq!(wdec.bgra.as_slice(), big_a.as_slice());

        // 6. Malformed / adversarial packet rejection tests.
        let pack = |raw: &[u8]| lz4_flex::compress_prepend_size(raw);
        let mut adec = SmartTileDecoder::new();
        // (a) Reserved flag bit 7 set
        assert!(adec
            .decode(64, 64, &pack(&[PACKET_VERSION, 0x80, 75, 0, 0, 0, 0, 0]))
            .is_err());
        // (b) Mutually exclusive FLAG_TILE_AQ | FLAG_CHROMA_444
        assert!(adec
            .decode(
                64,
                64,
                &pack(&[
                    PACKET_VERSION,
                    FLAG_TILE_AQ | FLAG_CHROMA_444,
                    85,
                    0,
                    0,
                    0,
                    0,
                    0
                ])
            )
            .is_err());
        // (c) Out-of-bounds CopyRectOp
        let mut oob_cr = vec![PACKET_VERSION, 0, 75, 1];
        oob_cr.extend_from_slice(&60000u16.to_le_bytes()); // dst_x
        oob_cr.extend_from_slice(&0u16.to_le_bytes()); // dst_y
        oob_cr.extend_from_slice(&64u16.to_le_bytes()); // w
        oob_cr.extend_from_slice(&64u16.to_le_bytes()); // h
        oob_cr.extend_from_slice(&0u16.to_le_bytes()); // src_x
        oob_cr.extend_from_slice(&0u16.to_le_bytes()); // src_y
        oob_cr.extend_from_slice(&0u32.to_le_bytes()); // 0 tiles
        assert!(adec.decode(64, 64, &pack(&oob_cr)).is_err());
        // (d) Trailing garbage byte after 0 tiles
        assert!(adec
            .decode(
                64,
                64,
                &pack(&[PACKET_VERSION, FLAG_KEYFRAME, 75, 0, 0, 0, 0, 0, 0xAA])
            )
            .is_err());
        // (e) OOB cache hit slot & truncated cache hit
        let mut oob_cache = vec![PACKET_VERSION, 0, 75, 0];
        oob_cache.extend_from_slice(&1u32.to_le_bytes());
        oob_cache.extend_from_slice(&0u16.to_le_bytes());
        oob_cache.extend_from_slice(&0u16.to_le_bytes());
        oob_cache.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
        oob_cache.extend_from_slice(&99u16.to_le_bytes());
        assert!(adec.decode(64, 64, &pack(&oob_cache)).is_err());
        oob_cache.pop(); // truncated 1-byte slot
        assert!(adec.decode(64, 64, &pack(&oob_cache)).is_err());
        // (f) Truncated SUBTILE_MV_SENTINEL quad-MV packet
        let mut bad_qmv = vec![PACKET_VERSION, FLAG_PREV_REF, 75, 0];
        bad_qmv.extend_from_slice(&1u32.to_le_bytes());
        bad_qmv.extend_from_slice(&0u16.to_le_bytes());
        bad_qmv.extend_from_slice(&0u16.to_le_bytes());
        bad_qmv.push(MODE_DCT_INTER | MODE_FLAG_LOCAL_MV);
        bad_qmv.push(SUBTILE_MV_SENTINEL as u8);
        bad_qmv.extend_from_slice(&[0, 0, 0]); // truncated (< 8 MV bytes)
        assert!(adec.decode(64, 64, &pack(&bad_qmv)).is_err());
        // (g) PLANE_MODE_PLANAR_FLAG on SCC (apply_loop_filter = false)
        let lq = build_quant_table(&BASE_LUMA_QUANT, 75);
        let mut ppos = 0usize;
        let mut pre = [0i32; 64 * 64];
        assert!(decode_plane_ext(
            &[PLANE_MODE_PLANAR_FLAG | PLANE_MODE_ZERO, 0, 0, 0, 0],
            &mut ppos,
            None,
            &mut pre,
            64,
            8,
            8,
            &lq,
            false
        )
        .is_err());
        // (h) Truncated MED payload
        let mut mpos = 1usize;
        let mut mdec = vec![0u8; 64 * 64 * 4];
        assert!(decode_lossless_med_tile(
            &[MODE_LOSSLESS_RAW | MODE_FLAG_LOSSLESS_MED, 1, 2, 3],
            &mut mpos,
            &mut mdec,
            64,
            0,
            0,
            64,
            64
        )
        .is_err());
    }

    #[test]
    fn cdef_lut_and_multiband_match_reference() {
        for strength in 1..=24 {
            let lut = build_cdef_lut(strength, 5);
            for diff in -255..=255i32 {
                assert_eq!(
                    lut[(diff + 255) as usize] as i32,
                    cdef_constrain(diff, strength, 5),
                    "CDEF LUT mismatch for strength={strength} diff={diff}"
                );
            }
        }
        // Non-multiple-of-64 grid large enough to trigger multi-threaded band splitting (>= 48 tiles, >= 4 rows).
        let w = 540usize;
        let h = 390usize;
        let cols = w.div_ceil(TILE_SIZE as usize);
        let rows = h.div_ceil(TILE_SIZE as usize);
        assert!(cols * rows >= 48 && rows >= 4);
        let mut frame_mt = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                frame_mt[off] = ((x * 13 + y * 7) % 256) as u8;
                frame_mt[off + 1] = ((x * 5 ^ y * 11) % 256) as u8;
                frame_mt[off + 2] = ((x * 3 + y * 17) % 256) as u8;
                frame_mt[off + 3] = 255;
            }
        }
        let mut frame_st = frame_mt.clone();
        let scales: Vec<u8> = (0..cols * rows)
            .map(|i| match i % 5 {
                0 => 0,
                1 => 2,
                _ => 1,
            })
            .collect();
        let base_pri = (((70i32 - 50i32) * 12) / 50).clamp(2, 12);
        apply_cdef_band(&mut frame_st, w, h, cols, 0, rows, 0, &scales, base_pri, 5);
        apply_cdef_video_tiles(&mut frame_mt, w, h, cols, rows, &scales, 50);
        assert_eq!(frame_mt, frame_st, "multi-band CDEF must match single-band");
    }

    #[cfg(feature = "gpu-encoder")]
    #[test]
    fn interior_video_tiles_with_partial_subblocks_stay_on_gpu_batch() {
        let Some(engine) = gpu::global_gpu_engine_arc() else {
            return;
        };
        let w = 640u32;
        let h = 448u32;
        let cols = (w / TILE_SIZE) as usize;
        let rows = (h / TILE_SIZE) as usize;
        let total_tiles = cols * rows;
        let make_frame = |phase: u32, freeze_tl_quad: bool| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let ly = y % TILE_SIZE;
                    let lx = x % TILE_SIZE;
                    let eff_phase = if freeze_tl_quad && lx < 16 && ly < 16 {
                        phase.saturating_sub(1)
                    } else {
                        phase
                    };
                    let off = ((y * w + x) * 4) as usize;
                    buf[off] = ((x * 3 + eff_phase * 29 + y) % 256) as u8;
                    buf[off + 1] = ((y * 5 + eff_phase * 17) % 256) as u8;
                    buf[off + 2] = (((x ^ y) * 7 + eff_phase * 23) % 256) as u8;
                    buf[off + 3] = 255;
                }
            }
            buf
        };
        let upload = |bgra: &[u8]| -> vram::GpuTextureFrame {
            let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("partial_subblock_test"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Bgra8Unorm,
                usage: wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            engine.queue().write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bgra,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            vram::GpuTextureFrame {
                engine: engine.clone(),
                texture: tex,
                view,
                crop_x: 0,
                crop_y: 0,
                width: w,
                height: h,
                rb_swizzle: false,
                external_memory: false,
            }
        };

        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();
        let t0 = Instant::now();
        for i in 0..5u32 {
            enc.test_clock = Some(t0 + Duration::from_millis(i as u64 * 16));
            let freeze_tl = i == 4;
            let px = make_frame(i + 1, freeze_tl);
            let gf = upload(&px);
            let pkt = enc.encode_gpu_texture(&gf, 50).unwrap();
            let _ = dec.decode(w, h, &pkt.payload).unwrap();
        }
        let st = enc.last_frame_stats();
        assert_eq!(
            st.partial_border_tiles, 0,
            "interior video tiles with one unchanged 16x16 quadrant must stay on GPU batch: {st:?}"
        );
        assert_eq!(st.extract_tiles, 0, "no CPU tile extract expected: {st:?}");
        assert_eq!(
            st.gpu_tiles, total_tiles,
            "all tiles should use GPU batch: {st:?}"
        );
    }

    #[cfg(feature = "gpu-encoder")]
    #[test]
    fn rotating_video_does_not_trigger_false_scroll_mv_on_vram() {
        let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
            return;
        };
        let w = 640u32;
        let h = 512u32;
        let cx = w as f32 * 0.5;
        let cy = h as f32 * 0.5;
        let make_frame = |step: u32| -> Vec<u8> {
            let angle = step as f32 * 0.035;
            let (sin_a, cos_a) = angle.sin_cos();
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                let dy = y as f32 - cy;
                for x in 0..w {
                    let dx = x as f32 - cx;
                    // Smooth rolling horizon gradient + high-frequency rotated scene detail.
                    let rx = dx * cos_a - dy * sin_a;
                    let ry = dx * sin_a + dy * cos_a;
                    let sky = (128.0 - ry * 0.42).clamp(16.0, 236.0);
                    let stripe = ((rx * 0.14).sin() * (ry * 0.14).cos() * 48.0).round();
                    let ridge = (((rx * 0.025).sin() * 60.0 + 40.0) - ry).clamp(-40.0, 40.0);
                    let luma = (sky + stripe + ridge).clamp(0.0, 255.0);
                    let i = ((y * w + x) * 4) as usize;
                    buf[i] = (luma * 1.05).clamp(0.0, 255.0) as u8;
                    buf[i + 1] = luma as u8;
                    buf[i + 2] = (luma * 0.92).clamp(0.0, 255.0) as u8;
                    buf[i + 3] = 255;
                }
            }
            buf
        };

        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("rotating_video_vram_tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let gf = vram::GpuTextureFrame {
            engine: Arc::clone(&engine),
            texture: tex.clone(),
            view,
            crop_x: 0,
            crop_y: 0,
            width: w,
            height: h,
            rb_swizzle: false,
            external_memory: false,
        };
        let upload = |bgra: &[u8]| {
            engine.queue().write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bgra,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        };

        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();
        let t0 = Instant::now();
        for step in 0..8u32 {
            enc.test_clock = Some(t0 + Duration::from_millis(step as u64 * 16));
            let px = make_frame(step);
            upload(&px);
            let pkt = enc.encode_gpu_texture(&gf, 50).unwrap();
            let _ = dec.decode(w, h, &pkt.payload).unwrap();
            if step > 0 {
                assert!(
                    !pkt.had_copy_rect,
                    "rotating video step {step} must not emit false global scroll MV (copy_rect=true)"
                );
            }
        }
    }

    #[test]
    fn smooth_scaled_chroma_removes_4x4_staircase_and_keeps_grayscale_exact() {
        let w = 128usize;
        let h = 128usize;
        let cols = 2usize;
        let rows = 2usize;
        let scales = [2u8; 4];

        // 1. Grayscale must be untouched bit-for-bit.
        let mut gray_ref = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let v = ((x * 2 + y) & 0xFF) as u8;
                let i = (y * w + x) * 4;
                gray_ref[i] = v;
                gray_ref[i + 1] = v;
                gray_ref[i + 2] = v;
                gray_ref[i + 3] = 255;
            }
        }
        let mut gray_disp = gray_ref.clone();
        smooth_scaled_chroma_video_tiles(&mut gray_disp, &gray_ref, w, h, cols, rows, &scales);
        assert_eq!(gray_disp, gray_ref, "grayscale must remain bit-exact");

        // 2. 4x4 block-quantized red/green gradient should smooth across x%4==3->0 boundaries
        //    while leaving ref_bgra untouched.
        let mut color_ref = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let bx = (x / 4) as i32;
                let by = (y / 4) as i32;
                let r = (128 + (bx - 16) * 4).clamp(20, 235) as u8;
                let g = (128 - (by - 16) * 4).clamp(20, 235) as u8;
                let b = 120u8;
                let i = (y * w + x) * 4;
                color_ref[i] = b;
                color_ref[i + 1] = g;
                color_ref[i + 2] = r;
                color_ref[i + 3] = 255;
            }
        }
        let color_orig = color_ref.clone();
        let mut color_disp = color_ref.clone();
        smooth_scaled_chroma_video_tiles(&mut color_disp, &color_ref, w, h, cols, rows, &scales);
        assert_eq!(color_ref, color_orig, "reference buffer must never mutate");

        let boundary_ratio = |buf: &[u8]| -> (f64, f64) {
            let (mut c_sum, mut c_n, mut i_sum, mut i_n) = (0u64, 0u64, 0u64, 0u64);
            for y in 8..(h - 8) {
                for x in 8..(w - 9) {
                    let o = (y * w + x) * 4;
                    let d = ((buf[o + 2] as i32 - buf[o + 1] as i32)
                        - (buf[o + 6] as i32 - buf[o + 5] as i32))
                        .abs() as u64;
                    if x % 4 == 3 {
                        c_sum += d;
                        c_n += 1;
                    } else {
                        i_sum += d;
                        i_n += 1;
                    }
                }
            }
            (c_sum as f64 / c_n as f64, i_sum as f64 / i_n as f64)
        };
        let (b_before, i_before) = boundary_ratio(&color_orig);
        let (b_after, i_after) = boundary_ratio(&color_disp);
        assert_eq!(i_before, 0.0);
        assert!(
            b_before > 3.5,
            "expected sharp 4x4 step before, got {b_before}"
        );
        assert!(
            b_after < b_before * 0.45,
            "expected smoothed 4x4 step after: before={b_before:.2} after={b_after:.2}"
        );
        assert!(
            i_after > 0.5,
            "expected smooth interpolation inside 4x4 block: {i_after:.2}"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn cdef_avx2_matches_scalar_lut_bit_exact() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let w = 136usize;
        let h = 136usize;
        let cols = w.div_ceil(TILE_SIZE as usize);
        let rows = h.div_ceil(TILE_SIZE as usize);
        let mut scales = vec![1u8; cols * rows];
        scales[1] = 2;
        scales[cols] = 4;
        let mut base = vec![0u8; w * h * 4];
        let mut rng = 0x1234_5678_9abc_def0u64;
        for y in 0..h {
            for x in 0..w {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let i = (y * w + x) * 4;
                base[i] = (rng >> 56) as u8;
                base[i + 1] = (rng >> 48) as u8;
                base[i + 2] = (rng >> 40) as u8;
                base[i + 3] = if x == 20 && y == 20 { 128 } else { 255 };
            }
        }
        for quality in [28u8, 50, 64] {
            let base_pri = (((70i32 - quality as i32) * 12) / 50).clamp(2, 12);
            let mut avx = base.clone();
            let mut scalar = base.clone();
            unsafe {
                apply_cdef_band_avx2(&mut avx, w, h, cols, 0, rows, 0, &scales, base_pri, 5);
            }
            // Temporarily force scalar path via `with_simd_override` or run helper with SIMD off.
            let prev = FORCE_SCALAR.with(|c| {
                let p = c.get();
                c.set(true);
                p
            });
            apply_cdef_band(&mut scalar, w, h, cols, 0, rows, 0, &scales, base_pri, 5);
            FORCE_SCALAR.with(|c| c.set(prev));
            assert_eq!(
                avx, scalar,
                "CDEF AVX2 mismatch vs scalar LUT at Q{quality}"
            );
        }
    }

    #[cfg(feature = "gpu-encoder")]
    #[test]
    fn chunked_gpu_batch_roundtrip_matches_serial_decode_and_rejects_nested() {
        let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
            return;
        };
        let w = 1024u32;
        let h = 640u32;
        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("chunked_roundtrip_tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let gf = vram::GpuTextureFrame {
            engine: Arc::clone(&engine),
            texture: tex.clone(),
            view,
            crop_x: 0,
            crop_y: 0,
            width: w,
            height: h,
            rb_swizzle: false,
            external_memory: false,
        };
        let make_frame = |step: u32| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 4) as usize;
                    let tx = (x as i32 + (step * 7) as i32) as f32;
                    let ty = (y as i32 + (step * 5) as i32) as f32;
                    let v = 128.0 + 70.0 * (tx * 0.03).sin() * (ty * 0.04).cos();
                    buf[i] = (v + 25.0 * (tx * 0.02).cos()).clamp(0.0, 255.0) as u8;
                    buf[i + 1] = v.clamp(0.0, 255.0) as u8;
                    buf[i + 2] = (v - 20.0 * (ty * 0.03).sin()).clamp(0.0, 255.0) as u8;
                    buf[i + 3] = 255;
                }
            }
            buf
        };

        let wrap_lz4 = |raw: &[u8]| -> Vec<u8> {
            let mut out = (raw.len() as u32).to_le_bytes().to_vec();
            out.extend_from_slice(&lz4_flex::compress(raw));
            out
        };
        for quality in [95u8, 50] {
            let mut enc = SmartTileEncoder::new();
            let mut dec_par = SmartTileDecoder::new();
            let mut dec_ser = SmartTileDecoder::new();
            let mut saw_chunked = false;
            let t0 = Instant::now();
            for step in 0..6u32 {
                enc.test_clock = Some(t0 + Duration::from_millis(step as u64 * 16));
                let px = make_frame(step);
                engine.queue().write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &px,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 4),
                        rows_per_image: Some(h),
                    },
                    wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
                let pkt = enc.encode_gpu_texture(&gf, quality).unwrap();
                let header_word = u32::from_le_bytes([
                    pkt.payload[0],
                    pkt.payload[1],
                    pkt.payload[2],
                    pkt.payload[3],
                ]);
                let out_par = dec_par.decode_with_damage(w, h, &pkt.payload).unwrap().0;
                if (header_word & rans::CHUNKED_MAGIC_BIT) != 0 {
                    saw_chunked = true;
                    // Re-wrap the exact raw bytes as a single LZ4 packet so `dec_ser` takes the serial path.
                    let raw = decompress_lz4_bounded(&pkt.payload, 32 * 1024 * 1024).unwrap();
                    let ser_pkt = wrap_lz4(&raw);
                    let out_ser = dec_ser.decode_with_damage(w, h, &ser_pkt).unwrap().0;
                    assert_eq!(
                        &*out_par, &*out_ser,
                        "parallel chunked decode diverged from serial at Q{quality} step {step}"
                    );
                } else {
                    let out_ser = dec_ser.decode_with_damage(w, h, &pkt.payload).unwrap().0;
                    assert_eq!(&*out_par, &*out_ser);
                }
            }
            assert!(
                saw_chunked,
                "expected CHUNKED_MAGIC_BIT packet during Q{quality} full-frame video"
            );
        }

        // Nested CHUNKED_MAGIC_BIT inside a chunk must be rejected.
        let inner = rans::assemble_chunked_packet(
            8,
            &[
                (4, wrap_lz4(&[1, 2, 3, 4]), 1, 0, 1),
                (4, wrap_lz4(&[5, 6, 7, 8]), 1, 1, 2),
            ],
        );
        let nested =
            rans::assemble_chunked_packet(16, &[(8, inner.clone(), 2, 0, 1), (8, inner, 2, 1, 2)]);
        assert!(decompress_lz4_bounded(&nested, 1024).is_err());
    }
}
