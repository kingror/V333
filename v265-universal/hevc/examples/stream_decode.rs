//! Minimal cross-platform streaming encode -> chunked decode example using the `hevc` crate.
//!
//! Created by **RORN (Neeraj Ror)**.
//! Run with: `cargo run -p hevc --example stream_decode`

use hevc::h265::OutputSurface;
use hevc::h265enc::{generate_color_bars_rgba, EncoderConfig, HevcEncoder};
use hevc::{HevcStreamDecoder, OutputFormat};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut enc = HevcEncoder::new(EncoderConfig {
        width: 320,
        height: 180,
        repeat_parameter_sets: true,
        full_range: false,
        hdr_sei_cll: None,
        keyframe_interval: 2,
    })?
    .with_aud(true)
    .with_checksum_sei(true);

    let mut stream = Vec::new();
    let mut scratch = Vec::new();
    for idx in 0..4u32 {
        let rgba = generate_color_bars_rgba(320, 180, idx)?;
        enc.encode_rgba_into(&rgba, &mut scratch)?;
        stream.extend_from_slice(&scratch);
    }
    stream.extend_from_slice(&enc.finish_annex_b_eos());

    let mut decoder = HevcStreamDecoder::resilient(1920, 1080)?;
    for (chunk_idx, chunk) in stream.chunks(512).enumerate() {
        decoder.push_chunk(chunk, (chunk_idx as i64) * 1000)?;
    }
    decoder.finish()?;

    let mut surface = OutputSurface::new();
    let mut frames = 0usize;
    while decoder.next_into_surface(OutputFormat::Rgba8888, None, &mut surface)? {
        frames += 1;
        println!(
            "Decoded frame #{frames}: {}x{} pts={} poc={} bytes={}",
            surface.width,
            surface.height,
            surface.pts,
            surface.poc,
            surface.active_bytes().len()
        );
    }

    let diag = decoder.diagnostics();
    println!(
        "Stream summary: decoded={} dropped={} recovered={}",
        diag.frames_decoded, diag.frames_dropped, diag.errors_recovered
    );
    Ok(())
}
