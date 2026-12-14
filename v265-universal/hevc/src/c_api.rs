//! Panic-safe, thread-safe opaque C ABI for Windows, Linux, macOS, and iOS.
//!
//! Uses a global validated handle registry (`u64` non-zero IDs) so stale handles or
//! double-destroy calls never dereference freed pointers.

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use h265::{ColorMatrix, ColorRange, DecoderConfig, HevcDecoder, NalFraming};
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

/// Output pixel format selector for [`hevc_decoder_pop_frame`].
pub const HEVC_FMT_RGBA8888: i32 = 0;
/// Packed 24-bit RGB output format.
pub const HEVC_FMT_RGB888: i32 = 1;
/// Planar-Y + interleaved-UV NV12 output format.
pub const HEVC_FMT_NV12: i32 = 2;

static NEXT_DECODER_ID: AtomicU64 = AtomicU64::new(1);
static DECODERS: OnceLock<RwLock<HashMap<u64, Arc<Mutex<HevcDecoder>>>>> = OnceLock::new();

fn registry() -> &'static RwLock<HashMap<u64, Arc<Mutex<HevcDecoder>>>> {
    DECODERS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn lookup_decoder(handle: u64) -> Option<Arc<Mutex<HevcDecoder>>> {
    if handle == 0 {
        return None;
    }
    let map = registry().read().unwrap_or_else(|e| e.into_inner());
    map.get(&handle).cloned()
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
        map.insert(id, Arc::new(Mutex::new(decoder)));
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
        let Some(arc) = lookup_decoder(handle) else {
            return HEVC_ERR_INVALID_ARG;
        };
        let mut dec = arc.lock().unwrap_or_else(|e| e.into_inner());
        dec.reset();
        HEVC_OK
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Configures color matrix (`0` = BT.601, `1` = BT.709) and range (`0` = Limited, `1` = Full).
#[no_mangle]
pub extern "C" fn hevc_decoder_set_color(handle: u64, matrix: i32, full_range: i32) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_decoder(handle) else {
            return HEVC_ERR_INVALID_ARG;
        };
        let m = if matrix == 0 {
            ColorMatrix::Bt601
        } else {
            ColorMatrix::Bt709
        };
        let r = if full_range == 0 {
            ColorRange::Limited
        } else {
            ColorRange::Full
        };
        let mut dec = arc.lock().unwrap_or_else(|e| e.into_inner());
        dec.set_color_conversion(m, r);
        HEVC_OK
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Pushes an Annex-B byte buffer into the decoder.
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
        let Some(arc) = lookup_decoder(handle) else {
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
        let mut dec = arc.lock().unwrap_or_else(|e| e.into_inner());
        match dec.push_stream(bytes, NalFraming::AnnexB, pts) {
            Ok(_) => HEVC_OK,
            Err(_) => HEVC_ERR_DECODE,
        }
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Flushes end-of-stream reordered frames into the output queue.
#[no_mangle]
pub extern "C" fn hevc_decoder_flush(handle: u64) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_decoder(handle) else {
            return HEVC_ERR_INVALID_ARG;
        };
        let mut dec = arc.lock().unwrap_or_else(|e| e.into_inner());
        match dec.flush() {
            Ok(()) => HEVC_OK,
            Err(_) => HEVC_ERR_DECODE,
        }
    }))
    .unwrap_or(HEVC_ERR_PANIC)
}

/// Pops the next decoded frame into `out_buf` in the requested `pixel_format`.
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
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_decoder(handle) else {
            return HEVC_ERR_INVALID_ARG;
        };
        if out_buf.is_null() || out_cap == 0 {
            return HEVC_ERR_INVALID_ARG;
        }
        // SAFETY: Non-null buffer validated above.
        let dst = unsafe { slice::from_raw_parts_mut(out_buf, out_cap) };
        let mut dec = arc.lock().unwrap_or_else(|e| e.into_inner());

        let result = match pixel_format {
            HEVC_FMT_RGBA8888 => dec.pop_rgba_frame(dst),
            HEVC_FMT_RGB888 => dec.pop_rgb_frame(dst),
            HEVC_FMT_NV12 => dec.pop_nv12_frame(dst),
            _ => return HEVC_ERR_INVALID_ARG,
        };

        match result {
            Ok(Some((w, h, pts))) => {
                let written = match pixel_format {
                    HEVC_FMT_RGBA8888 => (w as usize).saturating_mul(h as usize).saturating_mul(4),
                    HEVC_FMT_RGB888 => (w as usize).saturating_mul(h as usize).saturating_mul(3),
                    HEVC_FMT_NV12 => {
                        let wu = w as usize;
                        let hu = h as usize;
                        wu.saturating_mul(hu).saturating_add(
                            wu.div_ceil(2)
                                .saturating_mul(2)
                                .saturating_mul(hu.div_ceil(2)),
                        )
                    }
                    _ => 0,
                };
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
            Err(h265::H265Error::InvalidDimensions(_)) => HEVC_ERR_BUFFER_TOO_SMALL,
            Err(_) => HEVC_ERR_DECODE,
        }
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
        let Ok(mut enc) = HevcEncoder::new(EncoderConfig {
            width,
            height,
            repeat_parameter_sets: true,
            full_range: false,
        }) else {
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
