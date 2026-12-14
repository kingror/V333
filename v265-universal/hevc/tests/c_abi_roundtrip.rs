#![cfg(feature = "c-abi")]

use std::ffi::CStr;
use std::ptr;

use hevc::c_api::{
    hevc_decoder_create, hevc_decoder_destroy, hevc_decoder_flush, hevc_decoder_get_stream_info,
    hevc_decoder_is_eos, hevc_decoder_pop_frame, hevc_decoder_pop_frame_strided,
    hevc_decoder_push_annex_b, hevc_decoder_push_auto, hevc_decoder_reset,
    hevc_decoder_set_resilience, hevc_encode_rgba_i_frame, hevc_free_buffer,
    hevc_scale_rgba_bilinear, hevc_version, HevcStreamInfo, HEVC_ERR_BUFFER_TOO_SMALL,
    HEVC_ERR_INVALID_ARG, HEVC_FMT_BGRA8888, HEVC_FMT_I420, HEVC_FMT_P010, HEVC_FMT_RGBA8888,
    HEVC_FRAME_READY, HEVC_NEED_MORE_DATA, HEVC_OK, HEVC_RESILIENCE_WAIT_FOR_IRAP,
};

#[test]
fn c_abi_end_to_end_encode_and_chunked_decode() {
    // SAFETY: `hevc_version` returns a static NUL-terminated UTF-8 string.
    let version = unsafe { CStr::from_ptr(hevc_version()) }
        .to_str()
        .expect("utf8 version");
    assert!(version.contains("RORN"));

    let w = 32u32;
    let h = 32u32;
    let mut rgba_in = vec![0u8; (w * h * 4) as usize];
    for px in rgba_in.chunks_exact_mut(4) {
        px.copy_from_slice(&[64, 180, 220, 255]);
    }

    let mut encoded_ptr: *mut u8 = ptr::null_mut();
    let mut encoded_len: usize = 0;

    // SAFETY: Valid input RGBA buffer and output pointers.
    let enc_rc = unsafe {
        hevc_encode_rgba_i_frame(
            w,
            h,
            rgba_in.as_ptr(),
            rgba_in.len(),
            &mut encoded_ptr,
            &mut encoded_len,
        )
    };
    assert_eq!(enc_rc, HEVC_OK);
    assert!(!encoded_ptr.is_null());
    assert!(encoded_len > 0);

    // SAFETY: `encoded_ptr` and `encoded_len` were produced by `hevc_encode_rgba_i_frame`.
    let encoded_slice = unsafe { std::slice::from_raw_parts(encoded_ptr, encoded_len) };

    let dec = hevc_decoder_create(1920, 1080, 0);
    assert_ne!(dec, 0);

    // Feed in small 17-byte chunks to verify incremental Annex-B framing across C ABI.
    for chunk in encoded_slice.chunks(17) {
        // SAFETY: Valid slice chunk pointer and length.
        let rc = unsafe { hevc_decoder_push_annex_b(dec, chunk.as_ptr(), chunk.len(), 1234) };
        assert_eq!(rc, HEVC_OK);
    }
    assert_eq!(hevc_decoder_flush(dec), HEVC_OK);

    let mut info = HevcStreamInfo::default();
    // SAFETY: Valid output struct pointer.
    assert_eq!(unsafe { hevc_decoder_get_stream_info(dec, &mut info) }, HEVC_OK);
    assert_eq!(info.active_width, w);
    assert_eq!(info.active_height, h);
    assert_eq!(info.active_bit_depth, 8);
    assert_eq!(info.frames_decoded, 1);

    let mut tiny_buf = [0u8; 16];
    let mut out_w = 0u32;
    let mut out_h = 0u32;
    let mut out_pts = 0i64;
    let mut out_bytes = 0usize;

    // Verify undersized buffer reports exact byte requirement without discarding the frame.
    // SAFETY: Valid destination buffer and output pointers.
    let small_rc = unsafe {
        hevc_decoder_pop_frame(
            dec,
            HEVC_FMT_RGBA8888,
            tiny_buf.as_mut_ptr(),
            tiny_buf.len(),
            &mut out_w,
            &mut out_h,
            &mut out_pts,
            &mut out_bytes,
        )
    };
    assert_eq!(small_rc, HEVC_ERR_BUFFER_TOO_SMALL);
    assert_eq!(out_bytes, (w * h * 4) as usize);

    let mut rgba_out = vec![0u8; out_bytes];
    // SAFETY: Valid destination buffer and output pointers.
    let pop_rc = unsafe {
        hevc_decoder_pop_frame(
            dec,
            HEVC_FMT_RGBA8888,
            rgba_out.as_mut_ptr(),
            rgba_out.len(),
            &mut out_w,
            &mut out_h,
            &mut out_pts,
            &mut out_bytes,
        )
    };
    assert_eq!(pop_rc, HEVC_FRAME_READY);
    assert_eq!((out_w, out_h, out_pts, out_bytes), (w, h, 1234, rgba_out.len()));

    // Verify bilinear scaler across C ABI (32x32 -> 16x16).
    let mut scaled_rgba = vec![0u8; (16 * 16 * 4) as usize];
    // SAFETY: Valid input and output RGBA buffers.
    let scale_rc = unsafe {
        hevc_scale_rgba_bilinear(
            rgba_out.as_ptr(),
            w,
            h,
            16,
            16,
            scaled_rgba.as_mut_ptr(),
            scaled_rgba.len(),
        )
    };
    assert_eq!(scale_rc, HEVC_OK);

    // Queue should now be empty.
    // SAFETY: Valid buffer pointers.
    let empty_rc = unsafe {
        hevc_decoder_pop_frame(
            dec,
            HEVC_FMT_RGBA8888,
            rgba_out.as_mut_ptr(),
            rgba_out.len(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    assert_eq!(empty_rc, HEVC_NEED_MORE_DATA);

    // Verify reset + push_auto + resilience + BGRA strided pop + I420 pop.
    assert_eq!(hevc_decoder_reset(dec), HEVC_OK);
    assert_eq!(hevc_decoder_set_resilience(dec, HEVC_RESILIENCE_WAIT_FOR_IRAP), HEVC_OK);
    // SAFETY: Valid stream slice.
    assert_eq!(unsafe { hevc_decoder_push_auto(dec, encoded_slice.as_ptr(), encoded_slice.len(), 777) }, HEVC_OK);
    assert_eq!(hevc_decoder_flush(dec), HEVC_OK);

    let stride = (w as usize) * 4 + 32;
    let mut strided_bgra = vec![0u8; stride * (h as usize)];
    let mut written_bgra = 0usize;
    // SAFETY: Valid strided BGRA buffer.
    let bgra_rc = unsafe {
        hevc_decoder_pop_frame_strided(
            dec,
            HEVC_FMT_BGRA8888,
            stride,
            strided_bgra.as_mut_ptr(),
            strided_bgra.len(),
            ptr::null_mut(),
            ptr::null_mut(),
            &mut out_pts,
            &mut written_bgra,
        )
    };
    assert_eq!(bgra_rc, HEVC_FRAME_READY);
    assert_eq!(out_pts, 777);
    assert_eq!(written_bgra, stride * (h as usize) - 32);

    // Push once more for I420 pop verification.
    // SAFETY: Valid stream slice.
    assert_eq!(unsafe { hevc_decoder_push_auto(dec, encoded_slice.as_ptr(), encoded_slice.len(), 888) }, HEVC_OK);
    assert_eq!(hevc_decoder_flush(dec), HEVC_OK);
    let mut i420_buf = vec![0u8; (w * h * 3 / 2) as usize];
    // SAFETY: Valid I420 buffer.
    let i420_rc = unsafe {
        hevc_decoder_pop_frame(
            dec,
            HEVC_FMT_I420,
            i420_buf.as_mut_ptr(),
            i420_buf.len(),
            ptr::null_mut(),
            ptr::null_mut(),
            &mut out_pts,
            ptr::null_mut(),
        )
    };
    assert_eq!(i420_rc, HEVC_FRAME_READY);
    assert_eq!(out_pts, 888);

    // Push once more for P010 pop verification.
    // SAFETY: Valid stream slice.
    assert_eq!(unsafe { hevc_decoder_push_auto(dec, encoded_slice.as_ptr(), encoded_slice.len(), 999) }, HEVC_OK);
    assert_eq!(hevc_decoder_flush(dec), HEVC_OK);
    let mut p010_buf = vec![0u8; (w * h * 3) as usize];
    let mut p010_written = 0usize;
    // SAFETY: Valid P010 buffer.
    let p010_rc = unsafe {
        hevc_decoder_pop_frame(
            dec,
            HEVC_FMT_P010,
            p010_buf.as_mut_ptr(),
            p010_buf.len(),
            ptr::null_mut(),
            ptr::null_mut(),
            &mut out_pts,
            &mut p010_written,
        )
    };
    assert_eq!(p010_rc, HEVC_FRAME_READY);
    assert_eq!(out_pts, 999);
    assert_eq!(p010_written, (w * h * 3) as usize);

    // Verify EOS detection over C ABI (EOS_NUT = 36 -> 0x48, 0x01).
    assert_eq!(hevc_decoder_is_eos(dec), 0);
    let eos_nal = [0x00u8, 0x00, 0x00, 0x01, 0x48, 0x01];
    // SAFETY: Valid static EOS NAL slice.
    assert_eq!(
        unsafe { hevc_decoder_push_auto(dec, eos_nal.as_ptr(), eos_nal.len(), 1000) },
        HEVC_OK
    );
    assert_eq!(hevc_decoder_flush(dec), HEVC_OK);
    assert_eq!(hevc_decoder_is_eos(dec), 1);

    // Idempotent destroy + invalid handle checks + cleanup
    assert_eq!(hevc_decoder_destroy(dec), HEVC_OK);
    assert_eq!(hevc_decoder_destroy(dec), HEVC_OK);
    assert_eq!(hevc_decoder_is_eos(dec), HEVC_ERR_INVALID_ARG);

    // SAFETY: Matches allocation from `hevc_encode_rgba_i_frame`.
    unsafe { hevc_free_buffer(encoded_ptr, encoded_len) };
}
