//! Edge-case, strided planar YUV, chunked Annex-B, and H.265 IRAP/RASL resilience tests.
//!
//! Created by **RORN (Neeraj Ror)**.

use h265::{
    yuv_to_i420_strided, yuv_to_nv12_strided, yuv_to_p010_strided, yuv_to_packed_strided,
    AnnexBChunker, BitReader, ChromaSubsampling, ColorMatrix, ColorRange, DecoderConfig,
    ErrorResilience, H265Error, HevcDecoder, NalUnitType, OutputFormat, PixelPlanes, VideoFrame,
};

fn test_frame_8bit(width: u32, height: u32) -> VideoFrame {
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    VideoFrame {
        width,
        height,
        y_stride: width as usize,
        chroma_stride: cw as usize,
        chroma_width: cw,
        chroma_height: ch,
        bit_depth: 8,
        subsampling: ChromaSubsampling::Yuv420,
        poc: 0,
        pts: 42,
        is_hdr: false,
        hdr_metadata: None,
        sar: (1, 1),
        planes: PixelPlanes::U8 {
            y: vec![200u8; (width * height) as usize],
            u: vec![90u8; (cw * ch) as usize],
            v: vec![180u8; (cw * ch) as usize],
        },
    }
}

#[test]
fn strided_nv12_i420_and_p010_preserve_padding_and_validate_bounds() {
    let frame = test_frame_8bit(10, 6);

    // NV12 with 16-byte stride: 16 * (6 + 3) = 144
    let mut nv12 = vec![0x55u8; 16 * 9];
    let written_nv12 = yuv_to_nv12_strided(&frame, Some(16), &mut nv12).expect("strided nv12");
    assert_eq!(written_nv12, 144);
    assert_eq!(&nv12[0..10], &[200u8; 10]);
    assert_eq!(&nv12[10..16], &[0x55u8; 6]);
    assert_eq!(nv12[16 * 6], 90);
    assert_eq!(nv12[16 * 6 + 1], 180);

    // I420 with 16-byte luma stride (`c_stride = 8`): 16*6 + 8*3*2 = 96 + 48 = 144
    let mut i420 = vec![0x77u8; 144];
    let written_i420 = yuv_to_i420_strided(&frame, Some(16), &mut i420).expect("strided i420");
    assert_eq!(written_i420, 144);
    assert_eq!(&i420[10..16], &[0x77u8; 6]);
    assert_eq!(&i420[96..101], &[90u8; 5]);
    assert_eq!(&i420[101..104], &[0x77u8; 3]);
    assert_eq!(&i420[120..125], &[180u8; 5]);

    // P010 with 32-byte stride: 32 * (6 + 3) = 288
    let mut p010 = vec![0x33u8; 32 * 9];
    let written_p010 = yuv_to_p010_strided(&frame, Some(32), &mut p010).expect("strided p010");
    assert_eq!(written_p010, 288);
    assert_eq!(u16::from_le_bytes([p010[0], p010[1]]), 200u16 << 8);
    assert_eq!(p010[20], 0x33);

    // Undersized strided P010 returns exact required size
    let mut tiny = [0u8; 8];
    let err = yuv_to_packed_strided(
        &frame,
        ColorMatrix::Bt709,
        ColorRange::Limited,
        OutputFormat::P010,
        Some(32),
        &mut tiny,
    )
    .expect_err("small strided p010");
    assert_eq!(
        err,
        H265Error::BufferTooSmall {
            required: 288,
            provided: 8,
        }
    );
}

#[test]
fn chunker_linear_scan_splits_1byte_annex_b_with_emulation_prevention() {
    let mut stream = Vec::new();
    stream.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
    stream.extend_from_slice(&[0x40, 0x01, 0x00, 0x00, 0x03, 0x00, 0xAA]);
    stream.extend_from_slice(&[0x00, 0x00, 0x01]);
    stream.extend_from_slice(&[0x42, 0x01, 0x00, 0x00, 0x03, 0x01, 0xBB]);
    stream.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
    stream.extend_from_slice(&[0x44, 0x01, 0xCC]);

    let mut chunker = AnnexBChunker::new();
    let mut nals = Vec::new();
    for byte in stream.chunks(1) {
        nals.extend(chunker.push(byte).expect("1-byte chunk"));
    }
    nals.extend(chunker.finish().expect("finish"));

    assert_eq!(nals.len(), 3);
    assert_eq!(nals[0].header.nal_unit_type, NalUnitType::VpsNut);
    assert_eq!(
        nals[0].rbsp_payload().expect("vps rbsp"),
        vec![0x00, 0x00, 0x00, 0xAA]
    );
    assert_eq!(nals[1].header.nal_unit_type, NalUnitType::SpsNut);
    assert_eq!(
        nals[1].rbsp_payload().expect("sps rbsp"),
        vec![0x00, 0x00, 0x01, 0xBB]
    );
    assert_eq!(nals[2].header.nal_unit_type, NalUnitType::PpsNut);
}

#[test]
fn bitreader_rejects_oversized_ue_and_handles_empty_rbsp() {
    // 32 consecutive zero bits exceed max 31 leading zeros for ue(v)
    let zeros = [0u8; 8];
    let mut br = BitReader::new(&zeros);
    assert!(!br.more_rbsp_data());
    assert!(br.read_ue().is_err());
}

#[test]
fn bla_always_sets_no_rasl_output_flag_even_after_history() {
    let mut cfg = DecoderConfig::default();
    cfg.error_resilience = ErrorResilience::WaitForIrap;
    let mut dec = HevcDecoder::new(cfg).expect("dec");

    // BLA_W_LP = 16 -> NAL header: (16 << 1) = 0x20, 0x01
    let bla = [0x00, 0x00, 0x01, 0x20, 0x01, 0x80];
    // RASL_N = 8 -> NAL header: (8 << 1) = 0x10, 0x01
    let rasl_n = [0x00, 0x00, 0x01, 0x10, 0x01, 0x80];

    dec.push_annex_b_chunk(&bla, 100).expect("push bla");
    assert!(dec.no_rasl_output_flag());
    dec.push_annex_b_chunk(&rasl_n, 101).expect("push rasl_n");
    dec.flush().expect("flush");
    assert!(dec.stats().frames_dropped >= 1);
}
