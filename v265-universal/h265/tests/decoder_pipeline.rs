//! End-to-end integration tests for the pure-Rust `h265` decoder pipeline.
//!
//! Created by **RORN (Neeraj Ror)**.

use h265::{
    detect_stream_framing, parse_sei_rbsp, yuv_to_packed_strided, yuv_to_rgba8888,
    ChromaSubsampling, ColorMatrix, ColorRange, DecodedPictureHashInfo, DecoderConfig,
    DetectedFraming, Dpb, ErrorResilience, H265Error, HevcDecoder, NalUnitType, OutputFormat,
    ParameterSetStore, PictureHashType, PixelPlanes, PpsInfo, ProfileTierLevel, RawNal,
    SeiMessage, SpsInfo, VideoFrame,
};

fn make_frame(width: u32, height: u32, poc: i32, pts: i64) -> VideoFrame {
    let y_len = (width * height) as usize;
    let c_len = ((width / 2) * (height / 2)) as usize;
    VideoFrame {
        width,
        height,
        y_stride: width as usize,
        chroma_stride: (width / 2) as usize,
        chroma_width: width / 2,
        chroma_height: height / 2,
        bit_depth: 8,
        subsampling: ChromaSubsampling::Yuv420,
        poc,
        pts,
        is_hdr: false,
        hdr_metadata: None,
        sar: (1, 1),
        planes: PixelPlanes::U8 {
            y: vec![128; y_len],
            u: vec![128; c_len],
            v: vec![128; c_len],
        },
    }
}

fn make_sps(sps_id: u8, width: u32, height: u32) -> SpsInfo {
    SpsInfo {
        sps_id,
        vps_id: 0,
        max_sub_layers: 1,
        profile_tier_level: ProfileTierLevel {
            general_profile_space: 0,
            general_tier_flag: false,
            general_profile_idc: 1,
            general_level_idc: 93,
        },
        separate_colour_plane: false,
        chroma_subsampling: ChromaSubsampling::Yuv420,
        coded_width: width,
        coded_height: height,
        display_width: width,
        display_height: height,
        bit_depth_luma: 8,
        bit_depth_chroma: 8,
        log2_max_pic_order_cnt_lsb: 8,
        max_dec_pic_buffering: 4,
        max_num_reorder_pics: 2,
        ctb_log2_size_y: 4,
        pic_size_in_ctbs_y: (width / 16) * (height / 16),
        vui_color: None,
    }
}

#[test]
fn color_converter_reports_exact_required_bytes_on_buffer_too_small() {
    let frame = make_frame(16, 12, 0, 100);
    let mut small = [0u8; 32];

    let err = yuv_to_rgba8888(&frame, ColorMatrix::Bt709, ColorRange::Limited, &mut small)
        .expect_err("small RGBA buffer must fail");
    assert_eq!(
        err,
        H265Error::BufferTooSmall {
            required: 16 * 12 * 4,
            provided: 32,
        }
    );

    let err_nv12 = yuv_to_packed_strided(
        &frame,
        ColorMatrix::Bt709,
        ColorRange::Limited,
        OutputFormat::Nv12,
        Some(32),
        &mut small,
    )
    .expect_err("small strided NV12 buffer must fail");
    assert_eq!(
        err_nv12,
        H265Error::BufferTooSmall {
            required: 32 * (12 + 6),
            provided: 32,
        }
    );
}

#[test]
fn parameter_set_store_switches_active_resolution_across_pps_ids() {
    let mut store = ParameterSetStore::new();
    assert!(!store.insert_sps(make_sps(0, 640, 360)).expect("sps 0"));
    assert!(store.insert_sps(make_sps(1, 1920, 1080)).expect("sps 1"));

    store
        .insert_pps(PpsInfo {
            pps_id: 2,
            sps_id: 0,
            dependent_slice_segments_enabled: false,
            output_flag_present: false,
            num_extra_slice_header_bits: 0,
            init_qp: 26,
            tiles_enabled: false,
            entropy_coding_sync_enabled: false,
            deblocking_filter_control_present: false,
            pps_deblocking_filter_disabled: false,
        })
        .expect("pps 2");

    let (_, active_sps, _) = store.activate_for_pps(2).expect("activate pps 2");
    assert_eq!((active_sps.display_width, active_sps.display_height), (640, 360));
}

#[test]
fn dpb_reorders_b_frames_and_flushes_on_irap() {
    let mut dpb = Dpb::new(6, 2);
    let mut out = Vec::new();
    out.extend(dpb.insert_picture(make_frame(16, 16, 0, 0), 0, true, true));
    out.extend(dpb.insert_picture(make_frame(16, 16, 8, 80), 0, true, true));
    out.extend(dpb.insert_picture(make_frame(16, 16, 4, 40), 1, true, true));
    out.extend(dpb.insert_picture(make_frame(16, 16, 2, 20), 2, false, true));
    out.extend(dpb.insert_picture(make_frame(16, 16, 6, 60), 2, false, true));
    out.extend(dpb.handle_irap(false));

    let pocs: Vec<i32> = out.into_iter().map(|f| f.poc).collect();
    assert_eq!(pocs, vec![0, 2, 4, 6, 8]);
}

#[test]
fn sei_parses_decoded_picture_hash_and_decoder_resilience_handles_corrupt_nals() {
    // SEI payloadType=132 (decoded_picture_hash), hash_type=2 (checksum: 3 x 4 bytes = 12) + rbsp trailing 0x80
    let sei_rbsp = [
        132u8, 13, 2, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC,
        0x80,
    ];
    let msgs = parse_sei_rbsp(&sei_rbsp).expect("parse sei");
    match &msgs[0] {
        SeiMessage::DecodedPictureHash(info) => {
            assert_eq!(info.hash_type, PictureHashType::Checksum);
            assert_eq!(info.digests.len(), 3);
        }
        other => panic!("unexpected SEI: {other:?}"),
    }

    let bad_nal = [0x42, 0x01, 0x00]; // truncated SPS
    let raw = RawNal::from_bytes(&bad_nal).expect("valid header");
    assert_eq!(raw.header.nal_unit_type, NalUnitType::SpsNut);

    let mut strict = HevcDecoder::new(DecoderConfig::default()).expect("strict");
    strict.push_nal(&bad_nal, 0).expect("queued to inner");
    assert!(strict.flush().is_err());

    let mut cfg = DecoderConfig::default();
    cfg.error_resilience = ErrorResilience::WaitForIrap;
    let mut resilient = HevcDecoder::new(cfg).expect("resilient");
    resilient.push_nal(&bad_nal, 0).expect("suppressed");
    resilient.flush().expect("flush");
    assert!(resilient.stats().errors_recovered >= 1);
}

#[test]
fn verifies_picture_checksum_p010_and_zero_padded_annex_b() {
    let frame = make_frame(8, 8, 0, 100);
    let checksum = frame.compute_picture_checksum().expect("checksum");
    let matching = DecodedPictureHashInfo {
        hash_type: PictureHashType::Checksum,
        digests: checksum.iter().map(|v| v.to_be_bytes().to_vec()).collect(),
    };
    assert!(frame.verify_picture_hash(&matching).expect("verify ok"));

    let mut mismatched = matching.clone();
    mismatched.digests[0][3] ^= 0x01;
    assert!(!frame.verify_picture_hash(&mismatched).expect("verify mismatch"));

    let mut p010 = vec![0u8; frame.p010_byte_len().expect("p010 len")];
    let written = yuv_to_packed_strided(
        &frame,
        ColorMatrix::Bt709,
        ColorRange::Limited,
        OutputFormat::P010,
        None,
        &mut p010,
    )
    .expect("p010 convert");
    assert_eq!(written, 8 * 8 * 3);
    assert_eq!(u16::from_le_bytes([p010[0], p010[1]]), 128u16 << 8);

    // Zero-padded Annex-B EOS NAL (nal_unit_type = 36 -> 0x48, 0x01)
    let padded_eos = [0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x48, 0x01];
    assert_eq!(detect_stream_framing(&padded_eos), Some(DetectedFraming::AnnexB));
    let mut dec = HevcDecoder::new(DecoderConfig::default()).expect("dec");
    dec.push_auto(&padded_eos, 0).expect("push eos");
    dec.flush().expect("flush");
    assert!(dec.eos_reached());
}
