//! Panic-safe, thread-safe opaque C ABI for Windows, Linux, macOS, and iOS.
//!
//! Created by **RORN (Neeraj Ror)**.
//! Uses a global validated handle registry (`u64` non-zero IDs) so stale handles or
//! double-destroy calls never dereference freed pointers.

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use h265::{
    scale_rgba_bilinear, ColorMatrix, ColorRange, DecoderConfig, ErrorResilience, HevcDecoder,
    OutputFormat,
};
use h265enc::{EncoderConfig, HevcEncoder};

/// C ABI status codes.
pub const HEVC_OK: i32 = 0;
/// Decoded frame successfully popped into caller buffer.
pub const HEVC_FRAME_READY: i32 = 1;
/// Decoder needs more bitstream data (no frame ready yet).
pub const HEVC_NEED_MORE_DATA: i32 = 2;
/// Invalid pointer, zero handle, or invalid parameter.
pub const HEVC_ERR_INVALID_ARG: i32 = -1;
/// Caller output buffer is smaller than required bytes.
pub const HEVC_ERR_BUFFER_TOO_SMALL: i32 = -2;
/// Malformed bitstream, unsupported profile/chroma, or queue limit exceeded.
pub const HEVC_ERR_DECODE: i32 = -3;
/// Internal Rust panic caught at FFI boundary.
pub const HEVC_ERR_PANIC: i32 = -99;

/// Color matrix selector for `hevc_decoder_set_color`: ITU-R BT.601.
pub const HEVC_MATRIX_BT601: i32 = 0;
/// Color matrix selector for `hevc_decoder_set_color`: ITU-R BT.709.
pub const HEVC_MATRIX_BT709: i32 = 1;
/// Color matrix selector for `hevc_decoder_set_color`: ITU-R BT.2020.
pub const HEVC_MATRIX_BT2020: i32 = 2;

/// Output pixel format selector: RGBA8888.
pub const HEVC_FMT_RGBA8888: i32 = 0;
/// Output pixel format selector: RGB888.
pub const HEVC_FMT_RGB888: i32 = 1;
/// Output pixel format selector: NV12 (planar Y + interleaved UV).
pub const HEVC_FMT_NV12: i32 = 2;
/// Output pixel format selector: BGRA8888 (native Windows/macOS/iOS).
pub const HEVC_FMT_BGRA8888: i32 = 3;
/// Output pixel format selector: I420 (tight planar Y + U + V).
pub const HEVC_FMT_I420: i32 = 4;
/// Output pixel format selector: P010LE (16-bit LE MSB-aligned Y + interleaved UV 4:2:0).
pub const HEVC_FMT_P010: i32 = 5;

/// Error resilience mode: fail immediately on decode error.
pub const HEVC_RESILIENCE_STRICT: i32 = 0;
/// Error resilience mode: drop leading/corrupt slices until IRAP or recovery point.
pub const HEVC_RESILIENCE_WAIT_FOR_IRAP: i32 = 1;
/// Error resilience mode: skip corrupt NALs and continue decoding subsequent slices.
pub const HEVC_RESILIENCE_SKIP_CORRUPT: i32 = 2;

/// Stream dimensions, colorimetry, HDR10 SEI, and queue telemetry written by [`hevc_decoder_get_stream_info`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct HevcStreamInfo {
    /// Active sequence display width in pixels (`0` before first SPS).
    pub active_width: u32,
    /// Active sequence display height in pixels (`0` before first SPS).
    pub active_height: u32,
    /// Active luma sample bit depth (`8`, `10`, or `12`).
    pub active_bit_depth: u8,
    /// General profile IDC from VPS/SPS.
    pub profile_idc: u8,
    /// General level IDC (`level * 30`) from VPS/SPS.
    pub level_idc: u8,
    /// Non-zero (`1`) when HDR SEI or HDR transfer characteristics are active.
    pub is_hdr: u8,
    /// Reserved alignment padding (`0`).
    pub reserved_head: u32,
    /// Total pictures decoded and queued for output.
    pub frames_decoded: u64,
    /// Total pictures dropped before IRAP lock or due to missing parameter sets.
    pub frames_dropped: u64,
    /// Total malformed NALs or decode errors recovered by resilient modes.
    pub errors_recovered: u64,
    /// Number of decoded frames currently queued for pop.
    pub queued_frames: u64,
    /// HDR10 MaxCLL (`MaxContentLightLevel`) in nits, or `0` if absent.
    pub max_cll: u16,
    /// HDR10 MaxFALL (`MaxFrameAverageLightLevel`) in nits, or `0` if absent.
    pub max_fall: u16,
    /// Active color matrix (`0` = BT.601, `1` = BT.709, `2` = BT.2020).
    pub color_matrix: i32,
    /// Active sample swing (`0` = Limited, `1` = Full).
    pub full_range: i32,
    /// Reserved trailing ABI padding (`0`).
    pub reserved_tail: u32,
}

struct DecoderSlot {
    decoder: HevcDecoder,
    last_error: String,
}

static NEXT_DECODER_ID: AtomicU64 = AtomicU64::new(1);
static DECODERS: OnceLock<RwLock<HashMap<u64, Arc<Mutex<DecoderSlot>>>>> = OnceLock::new();

fn registry() -> &'static RwLock<HashMap<u64, Arc<Mutex<DecoderSlot>>>> {
    DECODERS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn lookup_slot(handle: u64) -> Option<Arc<Mutex<DecoderSlot>>> {
    if handle == 0 {
        return None;
    }
    let map = registry().read().unwrap_or_else(|e| e.into_inner());
    map.get(&handle).cloned()
}

const CRATE_VERSION_CSTR: &[u8] = b"v265-universal 0.2.0 (RORN / Neeraj Ror)\0";

/// Returns a static NUL-terminated UTF-8 codec version string (`v265-universal`).
#[no_mangle]
pub extern "C" fn hevc_version() -> *const std::ffi::c_char {
    CRATE_VERSION_CSTR.as_ptr().cast()
}

/// Creates a new H.265 decoder handle (`0` on failure).
#[no_mangle]
pub extern "C" fn hevc_decoder_create(max_width: u32, max_height: u32, threads: u32) -> u64 {
    catch_unwind(AssertUnwindSafe(|| {
        let mut cfg = DecoderConfig::default();
        if max_width > 0 {
            cfg.max_width = max_width;
        }
        if max_height > 0 {
            cfg.max_height = max_height;
        }
        cfg.threads = usize::try_from(threads).unwrap_or(0);

        let Ok(decoder) = HevcDecoder::new(cfg) else {
            return 0;
        };
        let id = NEXT_DECODER_ID.fetch_add(1, Ordering::Relaxed);
        let mut map = registry().write().unwrap_or_else(|e| e.into_inner());
        map.insert(
            id,
            Arc::new(Mutex::new(DecoderSlot {
                decoder,
                last_error: String::new(),
            })),
        );
        id
    }))
    .unwrap_or(0)
}

/// Destroys a decoder handle. Safe to call with `0` or an already-destroyed handle.
#[no_mangle]
pub extern "C" fn hevc_decoder_destroy(handle: u64) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle == 0 {
            return HEVC_OK;
        }
        let mut map = registry().write().unwrap_or_else(|e| e.into_inner());
        map.remove(&handle);
        HEVC_OK
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Resets internal decoder state and clears queued frames.
#[no_mangle]
pub extern "C" fn hevc_decoder_reset(handle: u64) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return HEVC_ERR_INVALID_ARG;
        };
        let mut slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        slot.decoder.reset();
        slot.last_error.clear();
        HEVC_OK
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Sets error resilience mode (`0` = Strict, `1` = WaitForIrap, `2` = SkipCorrupt).
#[no_mangle]
pub extern "C" fn hevc_decoder_set_resilience(handle: u64, mode: i32) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return HEVC_ERR_INVALID_ARG;
        };
        let mut slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        let resilience = ErrorResilience::from_u8(u8::try_from(mode).unwrap_or(0));
        slot.decoder.set_error_resilience(resilience);
        HEVC_OK
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Configures color matrix (`0` = BT.601, `1` = BT.709, `2` = BT.2020) and range (`0` = Limited, `1` = Full).
#[no_mangle]
pub extern "C" fn hevc_decoder_set_color(handle: u64, matrix: i32, full_range: i32) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return HEVC_ERR_INVALID_ARG;
        };
        let m = ColorMatrix::from_i32(matrix);
        let r = if full_range == 0 {
            ColorRange::Limited
        } else {
            ColorRange::Full
        };
        let mut slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        slot.decoder.set_color_conversion(m, r);
        HEVC_OK
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Loads an ISO/IEC 14496-15 `hvcC` configuration record into the decoder.
///
/// # Safety
/// If `len > 0`, `hvcc` must point to a readable buffer of at least `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn hevc_decoder_push_hvcc(
    handle: u64,
    hvcc: *const u8,
    len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return HEVC_ERR_INVALID_ARG;
        };
        if hvcc.is_null() || len == 0 {
            return HEVC_ERR_INVALID_ARG;
        }
        // SAFETY: Validated non-null readable buffer above.
        let bytes = unsafe { slice::from_raw_parts(hvcc, len) };
        let mut slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        match slot.decoder.push_hvcc_config(bytes) {
            Ok(_) => {
                slot.last_error.clear();
                HEVC_OK
            }
            Err(e) => {
                slot.last_error = e.to_string();
                HEVC_ERR_DECODE
            }
        }
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Auto-detects framing (Annex-B, `hvcC`, length-prefixed, or single NAL) and feeds `data`.
///
/// # Safety
/// If `len > 0`, `data` must point to a readable buffer of at least `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn hevc_decoder_push_auto(
    handle: u64,
    data: *const u8,
    len: usize,
    pts: i64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return HEVC_ERR_INVALID_ARG;
        };
        if len == 0 {
            return HEVC_OK;
        }
        if data.is_null() {
            return HEVC_ERR_INVALID_ARG;
        }
        // SAFETY: Caller verified `data` is non-null and valid for `len` bytes.
        let bytes = unsafe { slice::from_raw_parts(data, len) };
        let mut slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        match slot.decoder.push_auto(bytes, pts) {
            Ok(_) => {
                slot.last_error.clear();
                HEVC_OK
            }
            Err(e) => {
                slot.last_error = e.to_string();
                HEVC_ERR_DECODE
            }
        }
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Pushes an arbitrary Annex-B byte chunk into the incremental decoder.
///
/// # Safety
/// If `len > 0`, `data` must point to a readable buffer of at least `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn hevc_decoder_push_annex_b(
    handle: u64,
    data: *const u8,
    len: usize,
    pts: i64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return HEVC_ERR_INVALID_ARG;
        };
        if len == 0 {
            return HEVC_OK;
        }
        if data.is_null() {
            return HEVC_ERR_INVALID_ARG;
        }
        // SAFETY: Caller verified `data` is non-null and valid for `len` bytes.
        let bytes = unsafe { slice::from_raw_parts(data, len) };
        let mut slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        match slot.decoder.push_annex_b_chunk(bytes, pts) {
            Ok(_) => {
                slot.last_error.clear();
                HEVC_OK
            }
            Err(e) => {
                slot.last_error = e.to_string();
                HEVC_ERR_DECODE
            }
        }
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Pushes a length-prefixed MP4/MKV sample (`length_size` = `1`, `2`, `4`, or `0` to use `hvcC`).
///
/// # Safety
/// If `len > 0`, `data` must point to a readable buffer of at least `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn hevc_decoder_push_length_prefixed(
    handle: u64,
    data: *const u8,
    len: usize,
    length_size: u8,
    pts: i64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return HEVC_ERR_INVALID_ARG;
        };
        if len == 0 {
            return HEVC_OK;
        }
        if data.is_null() {
            return HEVC_ERR_INVALID_ARG;
        }
        // SAFETY: Caller verified `data` is non-null and valid for `len` bytes.
        let bytes = unsafe { slice::from_raw_parts(data, len) };
        let size_opt = if length_size == 0 {
            None
        } else {
            Some(length_size)
        };
        let mut slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        match slot.decoder.push_length_prefixed_sample(bytes, size_opt, pts) {
            Ok(_) => {
                slot.last_error.clear();
                HEVC_OK
            }
            Err(e) => {
                slot.last_error = e.to_string();
                HEVC_ERR_DECODE
            }
        }
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Finishes any buffered stream tail and flushes reordered frames into the output queue.
#[no_mangle]
pub extern "C" fn hevc_decoder_flush(handle: u64) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return HEVC_ERR_INVALID_ARG;
        };
        let mut slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        match slot.decoder.flush() {
            Ok(()) => {
                slot.last_error.clear();
                HEVC_OK
            }
            Err(e) => {
                slot.last_error = e.to_string();
                HEVC_ERR_DECODE
            }
        }
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Populates [`HevcStreamInfo`] with current dimensions, bit depth, HDR SEI, and queue counts.
///
/// # Safety
/// `out_info` must point to writable storage for `HevcStreamInfo`.
#[no_mangle]
pub unsafe extern "C" fn hevc_decoder_get_stream_info(
    handle: u64,
    out_info: *mut HevcStreamInfo,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return HEVC_ERR_INVALID_ARG;
        };
        if out_info.is_null() {
            return HEVC_ERR_INVALID_ARG;
        }
        let slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        let stats = slot.decoder.stats();
        let (matrix, range) = slot.decoder.color_conversion();
        let (max_cll, max_fall) = stats
            .hdr_metadata
            .and_then(|h| h.content_light_level)
            .map(|c| (c.max_content_light_level, c.max_pic_average_light_level))
            .unwrap_or((0, 0));

        let info = HevcStreamInfo {
            active_width: stats.active_width,
            active_height: stats.active_height,
            active_bit_depth: stats.active_bit_depth,
            profile_idc: stats.profile_idc,
            level_idc: stats.level_idc,
            is_hdr: u8::from(stats.hdr_metadata.is_some() || stats.active_bit_depth >= 10),
            reserved_head: 0,
            frames_decoded: stats.frames_decoded,
            frames_dropped: stats.frames_dropped,
            errors_recovered: stats.errors_recovered,
            queued_frames: slot.decoder.queued_frame_count() as u64,
            max_cll,
            max_fall,
            color_matrix: matrix as i32,
            full_range: i32::from(range == ColorRange::Full),
            reserved_tail: 0,
        };
        // SAFETY: Validated non-null pointer above.
        unsafe { *out_info = info };
        HEVC_OK
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Returns `1` if an End-of-Sequence/Bitstream NAL has been processed, `0` otherwise, or negative error code.
#[no_mangle]
pub extern "C" fn hevc_decoder_is_eos(handle: u64) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return HEVC_ERR_INVALID_ARG;
        };
        let slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        i32::from(slot.decoder.eos_reached())
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Copies the last UTF-8 error message into `out_buf` (NUL-terminated) and returns its full byte length.
///
/// # Safety
/// If `out_cap > 0`, `out_buf` must be a valid writable buffer of `out_cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn hevc_decoder_last_error(
    handle: u64,
    out_buf: *mut u8,
    out_cap: usize,
) -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return 0;
        };
        let slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        let msg = slot.last_error.as_bytes();
        if !out_buf.is_null() && out_cap > 0 {
            // SAFETY: Validated non-null pointer with capacity `out_cap`.
            let dst = unsafe { slice::from_raw_parts_mut(out_buf, out_cap) };
            let copy_len = msg.len().min(out_cap - 1);
            dst[..copy_len].copy_from_slice(&msg[..copy_len]);
            dst[copy_len] = 0;
        }
        msg.len()
    }))
    .unwrap_or(0)
}

/// Pops the next decoded frame tightly into `out_buf` in `pixel_format`.
///
/// # Safety
/// `out_buf` (if `out_cap > 0`), `out_width`, `out_height`, `out_pts`, and `out_bytes`
/// must be valid writable pointers when non-null.
#[no_mangle]
pub unsafe extern "C" fn hevc_decoder_pop_frame(
    handle: u64,
    pixel_format: i32,
    out_buf: *mut u8,
    out_cap: usize,
    out_width: *mut u32,
    out_height: *mut u32,
    out_pts: *mut i64,
    out_bytes: *mut usize,
) -> i32 {
    // SAFETY: Caller invariants are forwarded identically.
    unsafe {
        hevc_decoder_pop_frame_strided(
            handle,
            pixel_format,
            0,
            out_buf,
            out_cap,
            out_width,
            out_height,
            out_pts,
            out_bytes,
        )
    }
}

/// Pops the next decoded frame into `out_buf` in `pixel_format` with optional `stride_bytes` (`0` = tight).
///
/// # Safety
/// `out_buf` (if `out_cap > 0`), `out_width`, `out_height`, `out_pts`, and `out_bytes`
/// must be valid writable pointers when non-null.
#[no_mangle]
pub unsafe extern "C" fn hevc_decoder_pop_frame_strided(
    handle: u64,
    pixel_format: i32,
    stride_bytes: usize,
    out_buf: *mut u8,
    out_cap: usize,
    out_width: *mut u32,
    out_height: *mut u32,
    out_pts: *mut i64,
    out_bytes: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return HEVC_ERR_INVALID_ARG;
        };
        let Some(format) = OutputFormat::from_i32(pixel_format) else {
            return HEVC_ERR_INVALID_ARG;
        };
        if out_buf.is_null() || out_cap == 0 {
            return HEVC_ERR_INVALID_ARG;
        }
        // SAFETY: Non-null buffer validated above.
        let dst = unsafe { slice::from_raw_parts_mut(out_buf, out_cap) };
        let stride_opt = if stride_bytes == 0 {
            None
        } else {
            Some(stride_bytes)
        };

        let mut slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        match slot.decoder.pop_formatted_frame(format, stride_opt, dst) {
            Ok(Some((w, h, pts, written))) => {
                slot.last_error.clear();
                if !out_width.is_null() {
                    // SAFETY: Caller-provided non-null pointer.
                    unsafe { *out_width = w };
                }
                if !out_height.is_null() {
                    // SAFETY: Caller-provided non-null pointer.
                    unsafe { *out_height = h };
                }
                if !out_pts.is_null() {
                    // SAFETY: Caller-provided non-null pointer.
                    unsafe { *out_pts = pts };
                }
                if !out_bytes.is_null() {
                    // SAFETY: Caller-provided non-null pointer.
                    unsafe { *out_bytes = written };
                }
                HEVC_FRAME_READY
            }
            Ok(None) => HEVC_NEED_MORE_DATA,
            Err(
                ref e @ h265::H265Error::BufferTooSmall { required, .. },
            ) => {
                if !out_bytes.is_null() {
                    // SAFETY: Caller-provided non-null pointer.
                    unsafe { *out_bytes = required };
                }
                slot.last_error = e.to_string();
                HEVC_ERR_BUFFER_TOO_SMALL
            }
            Err(e @ h265::H265Error::InvalidDimensions(_)) => {
                slot.last_error = e.to_string();
                HEVC_ERR_INVALID_ARG
            }
            Err(e) => {
                slot.last_error = e.to_string();
                HEVC_ERR_DECODE
            }
        }
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Resizes tight RGBA8888 pixels via pure-Rust bilinear interpolation into `dst`.
///
/// # Safety
/// `src` and `dst` must point to readable/writable buffers covering the dimensions.
#[no_mangle]
pub unsafe extern "C" fn hevc_scale_rgba_bilinear(
    src: *const u8,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    dst: *mut u8,
    dst_cap: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if src.is_null() || dst.is_null() {
            return HEVC_ERR_INVALID_ARG;
        }
        let Some(src_bytes) = u64::from(src_w)
            .checked_mul(u64::from(src_h))
            .and_then(|px| px.checked_mul(4))
            .and_then(|b| usize::try_from(b).ok())
        else {
            return HEVC_ERR_INVALID_ARG;
        };
        let Some(dst_bytes) = u64::from(dst_w)
            .checked_mul(u64::from(dst_h))
            .and_then(|px| px.checked_mul(4))
            .and_then(|b| usize::try_from(b).ok())
        else {
            return HEVC_ERR_INVALID_ARG;
        };
        if dst_cap < dst_bytes {
            return HEVC_ERR_BUFFER_TOO_SMALL;
        }
        // SAFETY: Validated non-null pointers and checked byte lengths.
        let src_slice = unsafe { slice::from_raw_parts(src, src_bytes) };
        let Ok(scaled) = scale_rgba_bilinear(src_slice, src_w, src_h, dst_w, dst_h) else {
            return HEVC_ERR_INVALID_ARG;
        };
        // SAFETY: Validated `dst_cap >= dst_bytes == scaled.len()`.
        let dst_slice = unsafe { slice::from_raw_parts_mut(dst, dst_bytes) };
        dst_slice.copy_from_slice(&scaled);
        HEVC_OK
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Encodes a single RGBA8888 frame into a newly allocated Annex-B buffer (`hevc_free_buffer`).
///
/// # Safety
/// `rgba` must point to `rgba_len` readable bytes; `out_ptr` and `out_len` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn hevc_encode_rgba_i_frame(
    width: u32,
    height: u32,
    rgba: *const u8,
    rgba_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if rgba.is_null() || rgba_len == 0 || out_ptr.is_null() || out_len.is_null() {
            return HEVC_ERR_INVALID_ARG;
        }
        let Some(expected) = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|px| px.checked_mul(4))
            .and_then(|b| usize::try_from(b).ok())
        else {
            return HEVC_ERR_INVALID_ARG;
        };
        if rgba_len < expected {
            return HEVC_ERR_BUFFER_TOO_SMALL;
        }

        // SAFETY: Validated non-null `rgba` pointer with `rgba_len >= expected > 0`.
        let rgba_slice = unsafe { slice::from_raw_parts(rgba, rgba_len) };
        let Ok(mut enc) = HevcEncoder::new(EncoderConfig::new(width, height)) else {
            return HEVC_ERR_INVALID_ARG;
        };
        let Ok(encoded) = enc.encode_rgba(rgba_slice) else {
            return HEVC_ERR_DECODE;
        };

        let boxed = encoded.into_boxed_slice();
        let len = boxed.len();
        let raw = Box::into_raw(boxed) as *mut u8;
        // SAFETY: Non-null caller pointers verified above.
        unsafe {
            *out_ptr = raw;
            *out_len = len;
        }
        HEVC_OK
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Frees a buffer previously returned by [`hevc_encode_rgba_i_frame`].
///
/// # Safety
/// `ptr` and `len` must match the exact values written by `hevc_encode_rgba_i_frame`.
#[no_mangle]
pub unsafe extern "C" fn hevc_free_buffer(ptr: *mut u8, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() || len == 0 {
            return;
        }
        // SAFETY: `ptr` and `len` originated from `Box::into_raw(boxed_slice)` in this crate.
        let slice_ptr = std::ptr::slice_from_raw_parts_mut(ptr, len);
        let _ = unsafe { Box::from_raw(slice_ptr) };
    }));
}
