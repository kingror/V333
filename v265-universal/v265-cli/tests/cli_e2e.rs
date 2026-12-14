#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use h265::decode_annex_b_to_rgba;
use h265enc::wrap_annex_b_nal;
use v265_cli::cli::{execute, parse_args};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(label: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "v265_cli_test_{label}_{}_{seq}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn cli_encode_inspect_decode_and_scrub_exact_roundtrip() {
    let dir = make_temp_dir("roundtrip");
    let hevc_path = dir.join("clip.hevc");
    let frames_dir = dir.join("frames");
    let scrub_rgba = dir.join("scrub_4.rgba");
    let scrub_ppm = dir.join("scrub_4.ppm");

    // 1. encode-sample (6 frames, 32x16, GOP=3, HDR + checksum + AUD + EOS)
    let enc_cmd = parse_args([
        "encode-sample",
        hevc_path.to_str().unwrap(),
        "--frames",
        "6",
        "--width",
        "32",
        "--height",
        "16",
        "--gop",
        "3",
        "--hdr",
        "--checksum",
        "--aud",
        "--eos",
    ])
    .expect("parse encode-sample");
    let enc_out = execute(enc_cmd).expect("run encode-sample");
    assert!(enc_out.contains("Generated 6 frames"));

    // 2. inspect JSON & text
    let inspect_json = execute(
        parse_args(["inspect", hevc_path.to_str().unwrap(), "--json"]).expect("parse inspect"),
    )
    .expect("run inspect json");
    assert!(inspect_json.contains("\"width\":32"));
    assert!(inspect_json.contains("\"height\":16"));
    assert!(inspect_json.contains("\"frame_count\":6"));
    assert!(inspect_json.contains("\"gop_count\":2"));
    assert!(inspect_json.contains("\"keyframes\":[0,3]"));

    // 3. decode to PPM
    let dec_out = execute(
        parse_args([
            "decode",
            hevc_path.to_str().unwrap(),
            "--format",
            "ppm",
            "--out-dir",
            frames_dir.to_str().unwrap(),
        ])
        .expect("parse decode"),
    )
    .expect("run decode");
    assert!(dec_out.contains("Decoded 6 frame(s)"));
    let ppm_bytes = fs::read(frames_dir.join("frame_0004.ppm")).expect("read frame_0004.ppm");
    assert!(ppm_bytes.starts_with(b"P6\n32 16\n255\n"));

    // 4. scrub frame #4 to RGBA and verify pixel-exact against sequential decode
    let scrub_msg = execute(
        parse_args([
            "scrub",
            hevc_path.to_str().unwrap(),
            "--frame",
            "4",
            "--out",
            scrub_rgba.to_str().unwrap(),
            "--format",
            "rgba",
        ])
        .expect("parse scrub rgba"),
    )
    .expect("run scrub rgba");
    assert!(scrub_msg.contains("Scrubbed frame #4"));

    let scrub_ppm_msg = execute(
        parse_args([
            "scrub",
            hevc_path.to_str().unwrap(),
            "--frame",
            "4",
            "--out",
            scrub_ppm.to_str().unwrap(),
        ])
        .expect("parse scrub ppm"),
    )
    .expect("run scrub ppm");
    assert!(scrub_ppm_msg.contains("POC=1"));

    let stream = fs::read(&hevc_path).expect("read clip");
    let seq_rgba = decode_annex_b_to_rgba(&stream).expect("seq decode");
    let scrubbed_bytes = fs::read(&scrub_rgba).expect("read scrubbed rgba");
    assert_eq!(scrubbed_bytes, seq_rgba[4].2);
    assert_eq!(fs::read(&scrub_ppm).expect("read scrubbed ppm"), ppm_bytes);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_bench_and_resilient_decode_work_end_to_end() {
    let bench_out = execute(
        parse_args([
            "bench",
            "--iterations",
            "2",
            "--width",
            "32",
            "--height",
            "16",
            "--frames",
            "4",
            "--gop",
            "2",
        ])
        .expect("parse bench"),
    )
    .expect("run bench");
    assert!(bench_out.contains("TimelineIndex SWAR scan"));
    assert!(bench_out.contains("FrameScrubber Random-Access GOP Seek"));

    // Build a stream prefixed by an orphan TRAIL_R NAL and decode with --resilient
    let dir = make_temp_dir("resilient");
    let clean_path = dir.join("clean.hevc");
    let dirty_path = dir.join("dirty.hevc");
    execute(
        parse_args([
            "encode-sample",
            clean_path.to_str().unwrap(),
            "--frames",
            "2",
            "--width",
            "32",
            "--height",
            "16",
        ])
        .unwrap(),
    )
    .unwrap();
    let mut dirty = wrap_annex_b_nal(1, &[0x80, 0xFF, 0x22]);
    dirty.extend_from_slice(&fs::read(&clean_path).unwrap());
    fs::write(&dirty_path, &dirty).unwrap();

    let dec_msg = execute(
        parse_args(["decode", dirty_path.to_str().unwrap(), "--resilient"]).unwrap(),
    )
    .expect("resilient decode");
    assert!(dec_msg.contains("Decoded 2 frame(s)"));
    assert!(dec_msg.contains("dropped=1"));

    let _ = fs::remove_dir_all(&dir);
}
