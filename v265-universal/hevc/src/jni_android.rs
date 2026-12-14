//! Panic-safe Android JNI bridge for `com.v265.hevc.HevcDecoder`.
//!
//! Created by **RORN (Neeraj Ror)**.
//! Uses an opaque `i64` handle registry (`0` reserved as invalid) so stale JNI handles,
//! concurrent calls, and double-destroy invocations remain memory-safe.

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use h265::{ColorMatrix, ColorRange, DecoderConfig, ErrorResilience, HevcDecoder, OutputFormat};
use h265enc::{EncoderConfig, HevcEncoder};
use jni::objects::{JByteArray, JByteBuffer, JClass, JLongArray, JString};
use jni::sys::{jboolean, jint, jlong, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;

struct JniDecoderSlot {
    decoder: HevcDecoder,
    last_error: String,
    scratch_i8: Vec<i8>,
    scratch_u8: Vec<u8>,
}

static LOGGER_ONCE: OnceLock<()> = OnceLock::new();
static NEXT_HANDLE_ID: AtomicI64 = AtomicI64::new(1);
static DECODERS: OnceLock<RwLock<HashMap<i64, Arc<Mutex<JniDecoderSlot>>>>> = OnceLock::new();

fn registry() -> &'static RwLock<HashMap<i64, Arc<Mutex<JniDecoderSlot>>>> {
    DECODERS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn lookup_slot(handle: jlong) -> Option<Arc<Mutex<JniDecoderSlot>>> {
    if handle <= 0 {
        return None;
    }
    let map = registry().read().unwrap_or_else(|e| e.into_inner());
    map.get(&handle).cloned()
}

fn ensure_android_logger() {
    LOGGER_ONCE.get_or_init(|| {
        android_logger::init_once(
            android_logger::Config::default()
                .with_max_level(log::LevelFilter::Info)
                .with_tag("v265_hevc"),
        );
    });
}

fn throw_illegal_state(env: &mut JNIEnv<'_>, message: &str) {
    let _ = env.throw_new("java/lang/IllegalStateException", message);
}

fn read_byte_array_into(
    env: &JNIEnv<'_>,
    data: &JByteArray<'_>,
    offset: jint,
    length: jint,
    scratch_i8: &mut Vec<i8>,
    scratch_u8: &mut Vec<u8>,
) -> bool {
    if offset < 0 || length < 0 {
        return false;
    }
    scratch_u8.clear();
    if length == 0 {
        return true;
    }
    let Ok(arr_len) = env.get_array_length(data) else {
        return false;
    };
    let (Some(off_usize), Some(len_usize), Some(total_usize)) = (
        usize::try_from(offset).ok(),
        usize::try_from(length).ok(),
        usize::try_from(arr_len).ok(),
    ) else {
        return false;
    };
    let Some(end) = off_usize.checked_add(len_usize) else {
        return false;
    };
    if end > total_usize {
        return false;
    }

    if scratch_i8.len() < len_usize {
        scratch_i8.resize(len_usize, 0);
    }
    if env
        .get_byte_array_region(data, offset, &mut scratch_i8[..len_usize])
        .is_err()
    {
        return false;
    }
    scratch_u8.reserve(len_usize);
    scratch_u8.extend(scratch_i8[..len_usize].iter().map(|&b| b as u8));
    true
}

fn read_byte_array_alloc(
    env: &JNIEnv<'_>,
    data: &JByteArray<'_>,
    offset: jint,
    length: jint,
) -> Option<Vec<u8>> {
    let mut tmp_i8 = Vec::new();
    let mut tmp_u8 = Vec::new();
    if read_byte_array_into(env, data, offset, length, &mut tmp_i8, &mut tmp_u8) {
        Some(tmp_u8)
    } else {
        None
    }
}

/// Initializes native Android logging (`android_logger`) and returns `true` on success.
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativeInit(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jboolean {
    let ok = catch_unwind(AssertUnwindSafe(|| {
        ensure_android_logger();
        true
    }));
    match ok {
        Ok(true) => JNI_TRUE,
        Ok(false) => JNI_FALSE,
        Err(_) => {
            throw_illegal_state(&mut env, "nativeInit panicked");
            JNI_FALSE
        }
    }
}

/// Creates a decoder handle (`> 0`) or returns `0` on invalid bounds or panic.
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativeCreate(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    max_width: jint,
    max_height: jint,
    threads: jint,
) -> jlong {
    catch_unwind(AssertUnwindSafe(|| {
        ensure_android_logger();
        let mut cfg = DecoderConfig::default();
        if max_width > 0 {
            cfg.max_width = max_width as u32;
        }
        if max_height > 0 {
            cfg.max_height = max_height as u32;
        }
        if threads > 0 {
            cfg.threads = threads as usize;
        }

        let Ok(decoder) = HevcDecoder::new(cfg) else {
            return 0;
        };
        let handle = NEXT_HANDLE_ID.fetch_add(1, Ordering::Relaxed);
        let mut map = registry().write().unwrap_or_else(|e| e.into_inner());
        map.insert(
            handle,
            Arc::new(Mutex::new(JniDecoderSlot {
                decoder,
                last_error: String::new(),
                scratch_i8: Vec::new(),
                scratch_u8: Vec::new(),
            })),
        );
        handle
    }))
    .unwrap_or(0)
}

/// Idempotently destroys a native decoder handle.
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativeDestroy(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if handle <= 0 {
            return;
        }
        let mut map = registry().write().unwrap_or_else(|e| e.into_inner());
        map.remove(&handle);
    }));
}

/// Resets decoder state and clears buffered frames.
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativeReset(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return -1;
        };
        let mut slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        slot.decoder.reset();
        slot.last_error.clear();
        0
    }))
    .unwrap_or(-99)
}

/// Sets error resilience mode (`0` = Strict, `1` = WaitForIrap, `2` = SkipCorrupt).
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativeSetResilience(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    mode: jint,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return -1;
        };
        let mut slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        let resilience = ErrorResilience::from_u8(u8::try_from(mode).unwrap_or(0));
        slot.decoder.set_error_resilience(resilience);
        0
    }))
    .unwrap_or(-99)
}

/// Configures color matrix (`0` = BT.601, `1` = BT.709, `2` = BT.2020) and full swing flag.
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativeSetColorConfig(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    matrix: jint,
    full_range: jboolean,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return -1;
        };
        let m = ColorMatrix::from_i32(matrix);
        let r = if full_range == JNI_TRUE {
            ColorRange::Full
        } else {
            ColorRange::Limited
        };
        let mut slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        slot.decoder.set_color_conversion(m, r);
        0
    }))
    .unwrap_or(-99)
}

/// Loads an ISO/IEC 14496-15 `hvcC` configuration record into the decoder.
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativePushHvccConfig(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    hvcc: JByteArray<'_>,
    offset: jint,
    length: jint,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return -1;
        };
        let mut guard = arc.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut *guard;
        if !read_byte_array_into(
            &env,
            &hvcc,
            offset,
            length,
            &mut slot.scratch_i8,
            &mut slot.scratch_u8,
        ) {
            return -1;
        }
        if slot.scratch_u8.is_empty() {
            return -1;
        }
        match slot.decoder.push_hvcc_config(&slot.scratch_u8) {
            Ok(_) => {
                slot.last_error.clear();
                0
            }
            Err(err) => {
                log::warn!("H.265 hvcC error: {err}");
                slot.last_error = err.to_string();
                -3
            }
        }
    }))
    .unwrap_or(-99)
}

/// Auto-detects Annex-B, `hvcC`, or length-prefixed framing and pushes `data`.
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativePushAuto(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    data: JByteArray<'_>,
    offset: jint,
    length: jint,
    pts: jlong,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return -1;
        };
        let mut guard = arc.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut *guard;
        if !read_byte_array_into(
            &env,
            &data,
            offset,
            length,
            &mut slot.scratch_i8,
            &mut slot.scratch_u8,
        ) {
            return -1;
        }
        if slot.scratch_u8.is_empty() {
            return 0;
        }
        match slot.decoder.push_auto(&slot.scratch_u8, pts) {
            Ok(_) => {
                slot.last_error.clear();
                0
            }
            Err(err) => {
                log::warn!("H.265 auto decode error: {err}");
                slot.last_error = err.to_string();
                -3
            }
        }
    }))
    .unwrap_or(-99)
}

/// Pushes an Annex-B `ByteArray` chunk (`[offset .. offset + length]`) into the decoder.
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativePushAnnexB(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    data: JByteArray<'_>,
    offset: jint,
    length: jint,
    pts: jlong,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return -1;
        };
        let mut guard = arc.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut *guard;
        if !read_byte_array_into(
            &env,
            &data,
            offset,
            length,
            &mut slot.scratch_i8,
            &mut slot.scratch_u8,
        ) {
            return -1;
        }
        if slot.scratch_u8.is_empty() {
            return 0;
        }
        match slot.decoder.push_annex_b_chunk(&slot.scratch_u8, pts) {
            Ok(_) => {
                slot.last_error.clear();
                0
            }
            Err(err) => {
                log::warn!("H.265 decode error: {err}");
                slot.last_error = err.to_string();
                -3
            }
        }
    }))
    .unwrap_or(-99)
}

/// Pushes a length-prefixed MP4/MKV sample (`length_size` = `1`, `2`, `4`, or `0` for `hvcC` default).
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativePushLengthPrefixed(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    data: JByteArray<'_>,
    offset: jint,
    length: jint,
    length_size: jint,
    pts: jlong,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return -1;
        };
        if !(0..=4).contains(&length_size) {
            return -1;
        }
        let mut guard = arc.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut *guard;
        if !read_byte_array_into(
            &env,
            &data,
            offset,
            length,
            &mut slot.scratch_i8,
            &mut slot.scratch_u8,
        ) {
            return -1;
        }
        if slot.scratch_u8.is_empty() {
            return 0;
        }
        let size_opt = if length_size == 0 {
            None
        } else {
            Some(length_size as u8)
        };
        match slot
            .decoder
            .push_length_prefixed_sample(&slot.scratch_u8, size_opt, pts)
        {
            Ok(_) => {
                slot.last_error.clear();
                0
            }
            Err(err) => {
                log::warn!("H.265 length-prefixed decode error: {err}");
                slot.last_error = err.to_string();
                -3
            }
        }
    }))
    .unwrap_or(-99)
}

/// Zero-copy bitstream push from an Android direct `ByteBuffer` (`MediaExtractor.readSampleData`).
///
/// `framing_mode`: `0` = Auto, `1` = Annex-B, `2` = hvcC record, `3` = Length-prefixed (hvcC default).
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativePushDirectBuffer(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    direct_buf: JByteBuffer<'_>,
    offset: jint,
    length: jint,
    framing_mode: jint,
    pts: jlong,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return -1;
        };
        if offset < 0 || length < 0 {
            return -1;
        }
        if length == 0 {
            return 0;
        }
        let Ok(ptr) = env.get_direct_buffer_address(&direct_buf) else {
            return -1;
        };
        let Ok(cap) = env.get_direct_buffer_capacity(&direct_buf) else {
            return -1;
        };
        let (Some(off), Some(len)) = (usize::try_from(offset).ok(), usize::try_from(length).ok()) else {
            return -1;
        };
        let Some(end) = off.checked_add(len) else {
            return -1;
        };
        if ptr.is_null() || end > cap {
            return -1;
        }

        // SAFETY: `get_direct_buffer_address` and `get_direct_buffer_capacity` validate the JVM direct buffer.
        let bytes = unsafe { slice::from_raw_parts(ptr, cap) };
        let input = &bytes[off..end];

        let mut slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        let res = match framing_mode {
            0 => slot.decoder.push_auto(input, pts),
            1 => slot.decoder.push_annex_b_chunk(input, pts),
            2 => slot.decoder.push_hvcc_config(input).map(|cfg| cfg.parameter_nals.len()),
            3 => slot.decoder.push_length_prefixed_sample(input, None, pts),
            _ => return -1,
        };
        match res {
            Ok(_) => {
                slot.last_error.clear();
                0
            }
            Err(err) => {
                log::warn!("H.265 direct buffer decode error: {err}");
                slot.last_error = err.to_string();
                -3
            }
        }
    }))
    .unwrap_or(-99)
}

/// Returns `true` when an End-of-Sequence or End-of-Bitstream NAL has been processed.
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativeIsEosReached(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jboolean {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return JNI_FALSE;
        };
        let slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        if slot.decoder.eos_reached() {
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    }))
    .unwrap_or(JNI_FALSE)
}

/// Flushes end-of-stream frames from the decoder DPB.
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativeFlush(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return -1;
        };
        let mut slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        match slot.decoder.flush() {
            Ok(()) => {
                slot.last_error.clear();
                0
            }
            Err(err) => {
                slot.last_error = err.to_string();
                -3
            }
        }
    }))
    .unwrap_or(-99)
}

/// Writes stream telemetry into `out_info` (supports 5-element legacy, 11-element, or 12-element extended array).
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativeGetStreamInfo(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    out_info: JLongArray<'_>,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return -1;
        };
        let Ok(len) = env.get_array_length(&out_info) else {
            return -1;
        };
        if len < 5 {
            return -1;
        }
        let slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        let stats = slot.decoder.stats();
        let (max_cll, max_fall) = stats
            .hdr_metadata
            .and_then(|h| h.content_light_level)
            .map(|c| (i64::from(c.max_content_light_level), i64::from(c.max_pic_average_light_level)))
            .unwrap_or((0, 0));
        let is_hdr = i64::from(stats.hdr_metadata.is_some() || stats.active_bit_depth >= 10);

        let all_vals = [
            i64::from(stats.active_width),
            i64::from(stats.active_height),
            i64::from(stats.active_bit_depth),
            i64::try_from(stats.frames_decoded).unwrap_or(i64::MAX),
            i64::try_from(slot.decoder.queued_frame_count()).unwrap_or(i64::MAX),
            i64::from(stats.profile_idc),
            i64::from(stats.level_idc),
            is_hdr,
            max_cll,
            max_fall,
            i64::try_from(stats.frames_dropped).unwrap_or(i64::MAX),
            i64::try_from(stats.errors_recovered).unwrap_or(i64::MAX),
        ];

        let write_len = if len >= 12 {
            12
        } else if len >= 11 {
            11
        } else {
            5
        };
        if env.set_long_array_region(&out_info, 0, &all_vals[..write_len]).is_err() {
            return -1;
        }
        0
    }))
    .unwrap_or(-99)
}

/// Returns the most recent decoder error string (or `""` if none).
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativeGetLastError<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> JString<'local> {
    catch_unwind(AssertUnwindSafe(|| {
        let msg = lookup_slot(handle)
            .map(|arc| arc.lock().unwrap_or_else(|e| e.into_inner()).last_error.clone())
            .unwrap_or_default();
        env.new_string(&msg).unwrap_or_default()
    }))
    .unwrap_or_default()
}

/// Pops the next decoded frame as RGBA8888 directly into an Android direct `ByteBuffer`.
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativePopRgbaDirect(
    env: JNIEnv<'_>,
    class: JClass<'_>,
    handle: jlong,
    out_direct_buf: JByteBuffer<'_>,
    out_meta: JLongArray<'_>,
) -> jint {
    Java_com_v265_hevc_HevcDecoder_nativePopFormattedDirect(
        env,
        class,
        handle,
        OutputFormat::Rgba8888 as jint,
        0,
        out_direct_buf,
        out_meta,
    )
}

/// Pops the next decoded frame in `pixel_format` with optional `stride_bytes` (`0` = tight) into a direct `ByteBuffer`.
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativePopFormattedDirect(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    pixel_format: jint,
    stride_bytes: jint,
    out_direct_buf: JByteBuffer<'_>,
    out_meta: JLongArray<'_>,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_slot(handle) else {
            return -1;
        };
        let Some(format) = OutputFormat::from_i32(pixel_format) else {
            return -1;
        };
        if stride_bytes < 0 {
            return -1;
        }
        let Ok(meta_len) = env.get_array_length(&out_meta) else {
            return -1;
        };
        if meta_len < 4 {
            return -1;
        }
        let Ok(ptr) = env.get_direct_buffer_address(&out_direct_buf) else {
            return -1;
        };
        let Ok(cap) = env.get_direct_buffer_capacity(&out_direct_buf) else {
            return -1;
        };
        if ptr.is_null() || cap == 0 {
            return -2;
        }

        // SAFETY: `get_direct_buffer_address` and `get_direct_buffer_capacity` validate the JVM direct buffer.
        let dst = unsafe { slice::from_raw_parts_mut(ptr, cap) };
        let stride_opt = if stride_bytes == 0 {
            None
        } else {
            usize::try_from(stride_bytes).ok()
        };

        let mut slot = arc.lock().unwrap_or_else(|e| e.into_inner());
        match slot.decoder.pop_formatted_frame(format, stride_opt, dst) {
            Ok(Some((w, h, pts, written))) => {
                slot.last_error.clear();
                let meta = [
                    i64::from(w),
                    i64::from(h),
                    pts,
                    i64::try_from(written).unwrap_or(i64::MAX),
                ];
                if env.set_long_array_region(&out_meta, 0, &meta).is_err() {
                    return -1;
                }
                1
            }
            Ok(None) => 2,
            Err(
                ref e @ h265::H265Error::BufferTooSmall { required, .. },
            ) => {
                let req_i64 = i64::try_from(required).unwrap_or(i64::MAX);
                let _ = env.set_long_array_region(&out_meta, 0, &[0, 0, 0, req_i64]);
                slot.last_error = e.to_string();
                -2
            }
            Err(e @ h265::H265Error::InvalidDimensions(_)) => {
                slot.last_error = e.to_string();
                -1
            }
            Err(e) => {
                slot.last_error = e.to_string();
                -3
            }
        }
    }))
    .unwrap_or(-99)
}

/// Encodes a tight RGBA8888 `ByteArray` into an Annex-B H.265 `ByteArray` for Android loopback tests.
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativeEncodeRgbaIFrame<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    width: jint,
    height: jint,
    rgba: JByteArray<'local>,
) -> JByteArray<'local> {
    catch_unwind(AssertUnwindSafe(|| {
        if width <= 0 || height <= 0 {
            return JByteArray::default();
        }
        let w = width as u32;
        let h = height as u32;
        let Ok(len) = env.get_array_length(&rgba) else {
            return JByteArray::default();
        };
        let Some(rgba_u8) = read_byte_array_alloc(&env, &rgba, 0, len) else {
            return JByteArray::default();
        };

        let Ok(mut enc) = HevcEncoder::new(EncoderConfig::new(w, h)) else {
            return JByteArray::default();
        };
        let Ok(encoded) = enc.encode_rgba(&rgba_u8) else {
            return JByteArray::default();
        };
        env.byte_array_from_slice(&encoded)
            .unwrap_or_else(|_| JByteArray::default())
    }))
    .unwrap_or_default()
}
