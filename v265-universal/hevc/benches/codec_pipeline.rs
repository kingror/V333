#![forbid(unsafe_code)]

//! End-to-end pure-Rust HEVC pipeline benchmark (encode -> decode -> surface reuse -> GOP scrub).
//!
//! Created by **RORN (Neeraj Ror)**.
//! Run with: `cargo bench -p hevc`

use std::hint::black_box;
use std::time::Instant;

use h265::{
    DecoderConfig, FrameScrubber, HevcDecoder, OutputFormat, OutputSurface, TimelineIndex,
};
use h265enc::{generate_color_bars_rgba, EncoderConfig, HevcEncoder};

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    println!("v265-universal End-to-End Codec Pipeline Benchmark (RORN / Neeraj Ror)");
    println!("{}", "-".repeat(92));

    let width = 320u32;
    let height = 240u32;
    let total_frames = 30usize;

    let mut enc_cfg = EncoderConfig::new(width, height);
    enc_cfg.keyframe_interval = 10;
    enc_cfg.repeat_parameter_sets = false;
    let mut encoder = HevcEncoder::new(enc_cfg).expect("encoder");

    let t_enc = Instant::now();
    let mut stream = Vec::with_capacity(total_frames * 120_000);
    for idx in 0..total_frames {
        let rgba = generate_color_bars_rgba(width, height, idx as u32).expect("pattern");
        encoder.append_rgba_annex_b(&rgba, &mut stream).expect("encode");
    }
    let enc_secs = t_enc.elapsed().as_secs_f64().max(1e-9);
    println!(
        "Encode {width}x{height} ({total_frames} frames, GOP=10) : {:.2} ms ({:.1} fps, {:.2} MiB Annex-B)",
        enc_secs * 1000.0,
        (total_frames as f64) / enc_secs,
        (stream.len() as f64) / 1_048_576.0
    );

    let mut decoder = HevcDecoder::new(DecoderConfig::default()).expect("decoder");
    let mut surface = OutputSurface::new();
    let decode_iters = 5usize;
    let t_dec = Instant::now();
    let mut total_decoded = 0usize;
    for _ in 0..decode_iters {
        decoder.reset();
        for chunk in stream.chunks(16 * 1024) {
            decoder.push_annex_b_chunk(black_box(chunk), 0).expect("chunk");
        }
        decoder.flush().expect("flush");
        while decoder
            .pop_into_surface(OutputFormat::Rgba8888, None, &mut surface)
            .expect("surface")
        {
            black_box(surface.active_bytes().len());
            total_decoded += 1;
        }
    }
    let dec_secs = t_dec.elapsed().as_secs_f64().max(1e-9);
    println!(
        "Decode + LUT RGBA OutputSurface ({decode_iters}x{total_frames}): {:.2} ms ({:.1} fps, {:.2} MiB/s)",
        dec_secs * 1000.0,
        (total_decoded as f64) / dec_secs,
        ((stream.len() * decode_iters) as f64) / (dec_secs * 1_048_576.0)
    );

    let t_idx = Instant::now();
    let index = TimelineIndex::from_annex_b(&stream).expect("timeline index");
    let idx_us = t_idx.elapsed().as_secs_f64() * 1_000_000.0;
    println!(
        "TimelineIndex::from_annex_b ({} frames, {} GOPs): {:.1} us",
        index.frame_count(),
        index.gops().len(),
        idx_us
    );

    let mut scrubber = FrameScrubber::new(DecoderConfig::default()).expect("scrubber");
    let scrub_targets = [24usize, 5, 19, 0, 29, 12];
    let t_scrub = Instant::now();
    for &target in &scrub_targets {
        scrubber
            .scrub_frame_into_surface(
                &stream,
                &index,
                target,
                OutputFormat::Rgba8888,
                None,
                &mut surface,
            )
            .expect("scrub frame");
        black_box(surface.poc);
    }
    let scrub_ms = t_scrub.elapsed().as_secs_f64() * 1000.0;
    println!(
        "FrameScrubber random-access seeks ({} jumps) : {:.2} ms total ({:.2} ms/seek)",
        scrub_targets.len(),
        scrub_ms,
        scrub_ms / (scrub_targets.len() as f64)
    );
}

#[cfg(target_arch = "wasm32")]
fn main() {
    println!("Run codec_pipeline benchmark on a native host target.");
}
