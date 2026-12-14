#![forbid(unsafe_code)]

//! Multi-GOP random-access timeline indexing and frame scrubbing integration tests.
//!
//! Created by **RORN (Neeraj Ror)**.

use h265::{
    decode_annex_b, yuv_to_rgba8888_vec, ColorMatrix, ColorRange, DecoderConfig, FrameScrubber,
    OutputFormat, OutputSurface, TimelineIndex,
};
use h265enc::{generate_color_bars_rgba, wrap_annex_b_nal, EncoderConfig, HevcEncoder};
use hevc::{index_timeline, scrub_frame_to_surface};

#[test]
fn scrubs_across_non_repeating_multi_gop_cropped_stream_pixel_exact() {
    let width = 34u32;
    let height = 22u32;

    let mut enc_cfg = EncoderConfig::new(width, height);
    enc_cfg.keyframe_interval = 3;
    enc_cfg.repeat_parameter_sets = false; // Force scrubber to inject cached GOP parameter sets!
    enc_cfg.hdr_sei_cll = Some((1100, 350));

    let mut encoder = HevcEncoder::new(enc_cfg)
        .expect("encoder")
        .with_checksum_sei(true)
        .with_aud(true);

    let mut stream = Vec::new();
    for i in 0..9u32 {
        let rgba = generate_color_bars_rgba(width, height, i).expect("bars");
        encoder.append_rgba_annex_b(&rgba, &mut stream).expect("encode");
    }
    stream.extend_from_slice(&encoder.finish_annex_b_eos());

    let reference_frames = decode_annex_b(&stream).expect("sequential decode");
    assert_eq!(reference_frames.len(), 9);

    let timeline = index_timeline(&stream).expect("timeline index");
    assert_eq!(timeline.frame_count(), 9);
    assert_eq!(timeline.keyframe_indices(), vec![0, 3, 6]);
    assert_eq!(timeline.gops().len(), 3);
    assert_eq!(timeline.dimensions(), (width, height));

    let mut scrubber = FrameScrubber::new(DecoderConfig::default()).expect("scrubber");
    let mut surface = OutputSurface::new();

    // Jump backwards and forwards across GOP 2, GOP 0, GOP 1 out of order
    for target in [7usize, 1, 8, 4, 0, 5, 2, 6, 3, 7] {
        let scrubbed_frame = scrubber
            .scrub_frame(&stream, &timeline, target)
            .expect("scrub frame");
        assert_eq!(scrubbed_frame.width, width);
        assert_eq!(scrubbed_frame.height, height);
        assert_eq!(scrubbed_frame.poc, reference_frames[target].poc);

        let ref_rgba =
            yuv_to_rgba8888_vec(&reference_frames[target], ColorMatrix::Bt601, ColorRange::Limited)
                .expect("ref rgba");
        scrubber
            .scrub_frame_into_surface(
                &stream,
                &timeline,
                target,
                OutputFormat::Rgba8888,
                None,
                &mut surface,
            )
            .expect("scrub surface");
        assert_eq!(surface.active_bytes(), ref_rgba.as_slice());
    }

    // Direct POC scrub inside GOP #2 (POC = 2 corresponds to global frame index 8)
    let by_poc = scrubber
        .scrub_poc(&stream, &timeline, 2, Some(2))
        .expect("scrub poc=2 in gop=2");
    let ref8_rgba =
        yuv_to_rgba8888_vec(&reference_frames[8], ColorMatrix::Bt601, ColorRange::Limited)
            .expect("ref8");
    let poc8_rgba =
        yuv_to_rgba8888_vec(&by_poc, ColorMatrix::Bt601, ColorRange::Limited).expect("poc8");
    assert_eq!(poc8_rgba, ref8_rgba);

    // One-shot facade helper
    let mut one_shot_surface = OutputSurface::new();
    let (entry, gop) = scrub_frame_to_surface(
        &stream,
        5,
        OutputFormat::Nv12,
        &mut one_shot_surface,
    )
    .expect("one shot scrub");
    assert_eq!(entry.decode_index, 5);
    assert_eq!(gop.gop_id, 1);
    assert_eq!((one_shot_surface.width, one_shot_surface.height), (width, height));
}

#[test]
fn resilient_timeline_tolerates_corrupt_prefix_slices() {
    let mut enc = HevcEncoder::new(EncoderConfig::new(32, 16)).expect("enc");
    let rgba = generate_color_bars_rgba(32, 16, 0).expect("bars");
    let clean = enc.encode_rgba(&rgba).expect("encode");

    let mut dirty = wrap_annex_b_nal(1, &[0xFF, 0x00, 0x11]);
    dirty.extend_from_slice(&clean);

    let timeline = TimelineIndex::from_annex_b_resilient(&dirty, 3000).expect("resilient scan");
    assert!(timeline.frame_count() >= 1);
}
