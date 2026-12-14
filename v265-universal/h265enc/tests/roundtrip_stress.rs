//! Multi-frame GOP + AUD + Suffix Checksum SEI + EOS stress tests for `h265enc` <-> `h265`.
//!
//! Created by **RORN (Neeraj Ror)**.

use h265::{DecoderConfig, HevcDecoder, NalUnitType, extract_annex_b_nals};
use h265enc::{generate_color_bars_rgba, EncoderConfig, HevcEncoder};

#[test]
fn gop_with_aud_checksum_sei_and_eos_roundtrips_verified_over_tiny_chunks() {
    let mut cfg = EncoderConfig::new(42, 26);
    cfg.keyframe_interval = 3;
    cfg.full_range = true;
    cfg.hdr_sei_cll = Some((1000, 300));

    let mut enc = HevcEncoder::new(cfg)
        .expect("enc")
        .with_aud(true)
        .with_checksum_sei(true);

    let mut packet = Vec::new();
    let mut bitstream = Vec::new();
    for i in 0..6u32 {
        let rgba = generate_color_bars_rgba(42, 26, i).expect("bars");
        let written = enc.encode_rgba_into(&rgba, &mut packet).expect("encode_into");
        assert_eq!(written, packet.len());
        bitstream.extend_from_slice(&packet);
    }
    bitstream.extend_from_slice(&enc.finish_annex_b_eos());

    let parsed_nals = extract_annex_b_nals(&bitstream).expect("extract nals");
    assert!(parsed_nals.iter().any(|n| n.header.nal_unit_type == NalUnitType::AudNut));
    assert!(parsed_nals.iter().any(|n| n.header.nal_unit_type == NalUnitType::TrailR));
    assert_eq!(
        parsed_nals.last().unwrap().header.nal_unit_type,
        NalUnitType::EosNut
    );

    let mut dec = HevcDecoder::new(DecoderConfig::default()).expect("dec");
    for (idx, chunk) in bitstream.chunks(3).enumerate() {
        dec.push_annex_b_chunk(chunk, (idx as i64) * 10)
            .expect("push 3-byte chunk");
    }
    dec.flush().expect("flush");
    assert!(dec.eos_reached());

    let mut decoded_count = 0usize;
    while let Some((frame, checksum_ok)) = dec.pop_frame_verified().expect("pop verified") {
        assert_eq!((frame.width, frame.height), (42, 26));
        assert!(frame.is_hdr);
        assert_eq!(checksum_ok, Some(true));
        decoded_count += 1;
        dec.recycle_frame(frame);
    }
    assert_eq!(decoded_count, 6);
}
