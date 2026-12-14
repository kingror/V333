//! Panic-safe Android JNI bridge for `com.v265.hevc.HevcDecoder`.
//!
//! Uses an opaque `i64` handle registry (`0` reserved as invalid) so stale JNI handles,
//! concurrent calls, and double-destroy invocations remain memory-safe.

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use h265::{ColorMatrix, ColorRange, DecoderConfig, HevcDecoder, NalFraming};
use h265enc::{EncoderConfig, HevcEncoder};
use jni::objects::{JByteArray, JByteBuffer, JClass, JLongArray};
use jni::sys::{jboolean, jint, jlong, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;

static LOGGER_ONCE: OnceLock<()> = OnceLock::new();
static NEXT_HANDLE_ID: AtomicI64 = AtomicI64::new(1);
static DECODERS: OnceLock<RwLock<HashMap<i64, Arc<Mutex<HevcDecoder>>>>> = OnceLock::new();

fn registry() -> &'static RwLock<HashMap<i64, Arc<Mutex<HevcDecoder>>>> {
    DECODERS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn lookup_decoder(handle: jlong) -> Option<Arc<Mutex<HevcDecoder>>> {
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
        map.insert(handle, Arc::new(Mutex::new(decoder)));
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
        let Some(arc) = lookup_decoder(handle) else {
            return -1;
        };
        let mut dec = arc.lock().unwrap_or_else(|e| e.into_inner());
        dec.reset();
        0
    }))
    .unwrap_or(-99)
}

/// Configures color matrix (`0` = BT.601, `1` = BT.709) and swing (`0` = Limited, `1` = Full).
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativeSetColorConfig(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    matrix: jint,
    full_range: jboolean,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_decoder(handle) else {
            return -1;
        };
        let m = if matrix == 0 {
            ColorMatrix::Bt601
        } else {
            ColorMatrix::Bt709
        };
        let r = if full_range == JNI_TRUE {
            ColorRange::Full
        } else {
            ColorRange::Limited
        };
        let mut dec = arc.lock().unwrap_or_else(|e| e.into_inner());
        dec.set_color_conversion(m, r);
        0
    }))
    .unwrap_or(-99)
}

/// Pushes an Annex-B `ByteArray` slice (`[offset .. offset + length]`) into the decoder.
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
        let Some(arc) = lookup_decoder(handle) else {
            return -1;
        };
        if offset < 0 || length < 0 {
            return -1;
        }
        if length == 0 {
            return 0;
        }
        let Ok(arr_len) = env.get_array_length(&data) else {
            return -1;
        };
        let Ok(off_usize) = usize::try_from(offset) else {
            return -1;
        };
        let Ok(len_usize) = usize::try_from(length) else {
            return -1;
        };
        let Ok(total_usize) = usize::try_from(arr_len) else {
            return -1;
        };
        let Some(end) = off_usize.checked_add(len_usize) else {
            return -1;
        };
        if end > total_usize {
            return -1;
        }

        let mut buf = vec![0i8; len_usize];
        if env.get_byte_array_region(&data, offset, &mut buf).is_err() {
            return -1;
        }
        let bytes: Vec<u8> = buf.into_iter().map(|b| b as u8).collect();

        let mut dec = arc.lock().unwrap_or_else(|e| e.into_inner());
        match dec.push_stream(&bytes, NalFraming::AnnexB, pts) {
            Ok(_) => 0,
            Err(err) => {
                log::warn!("H.265 decode error: {err}");
                -3
            }
        }
    }))
    .unwrap_or(-99)
}

/// Flushes end-of-stream frames from the decoder DPB.
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativeFlush(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_decoder(handle) else {
            return -1;
        };
        let mut dec = arc.lock().unwrap_or_else(|e| e.into_inner());
        match dec.flush() {
            Ok(()) => 0,
            Err(_) => -3,
        }
    }))
    .unwrap_or(-99)
}

/// Pops the next decoded frame as RGBA8888 directly into an Android direct `ByteBuffer`.
///
/// Writes `[width, height, pts, byte_count]` into `out_meta` (`length >= 4`).
/// Returns `1` if a frame was written, `2` if no frame is queued, or `< 0` on error.
#[no_mangle]
pub extern "system" fn Java_com_v265_hevc_HevcDecoder_nativePopRgbaDirect(
    env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    out_direct_buf: JByteBuffer<'_>,
    out_meta: JLongArray<'_>,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(arc) = lookup_decoder(handle) else {
            return -1;
        };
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
        let mut dec = arc.lock().unwrap_or_else(|e| e.into_inner());
        match dec.pop_rgba_frame(dst) {
            Ok(Some((w, h, pts))) => {
                let bytes = i64::from(w) * i64::from(h) * 4;
                let meta = [i64::from(w), i64::from(h), pts, bytes];
                if env.set_long_array_region(&out_meta, 0, &meta).is_err() {
                    return -1;
                }
                1
            }
            Ok(None) => 2,
            Err(h265::H265Error::InvalidDimensions(_)) => -2,
            Err(_) => -3,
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
        let Ok(len_usize) = usize::try_from(len) else {
            return JByteArray::default();
        };
        let mut raw_i8 = vec![0i8; len_usize];
        if env.get_byte_array_region(&rgba, 0, &mut raw_i8).is_err() {
            return JByteArray::default();
        }
        let rgba_u8: Vec<u8> = raw_i8.into_iter().map(|b| b as u8).collect();

        let Ok(mut enc) = HevcEncoder::new(EncoderConfig {
            width: w,
            height: h,
            repeat_parameter_sets: true,
            full_range: false,
        }) else {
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
