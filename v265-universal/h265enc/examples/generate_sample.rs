use std::env;
use std::fs;
use std::process;

use h265enc::{generate_color_bars_rgba, EncoderConfig, HevcEncoder};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut positional = Vec::new();
    let mut hdr = false;
    let mut checksum = false;
    for arg in &args {
        if arg == "--hdr" {
            hdr = true;
        } else if arg == "--checksum" {
            checksum = true;
        } else {
            positional.push(arg.as_str());
        }
    }

    let out_path = positional.first().copied().unwrap_or("sample_320x240.hevc");
    let frame_count: u32 = positional
        .get(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let width: u32 = positional
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(320);
    let height: u32 = positional
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(240);

    let mut encoder = HevcEncoder::new(EncoderConfig {
        width,
        height,
        repeat_parameter_sets: false,
        full_range: false,
        hdr_sei_cll: if hdr { Some((1000, 400)) } else { None },
        keyframe_interval: 5,
    })
    .unwrap_or_else(|e| {
        eprintln!("Encoder init failed: {e}");
        process::exit(1);
    })
    .with_checksum_sei(checksum);

    let mut bitstream = Vec::new();
    for idx in 0..frame_count {
        let rgba = generate_color_bars_rgba(width, height, idx).expect("generate pattern");
        let chunk = encoder.encode_rgba(&rgba).expect("encode frame");
        bitstream.extend_from_slice(&chunk);
    }
    bitstream.extend_from_slice(&encoder.finish_annex_b_eos());

    fs::write(out_path, &bitstream).unwrap_or_else(|e| {
        eprintln!("Failed to write '{out_path}': {e}");
        process::exit(1);
    });
    println!(
        "Generated {out_path} ({width}x{height}, {frame_count} frames, hdr_sei={hdr}, checksum_sei={checksum}, {} bytes Annex-B HEVC)",
        bitstream.len()
    );
}
