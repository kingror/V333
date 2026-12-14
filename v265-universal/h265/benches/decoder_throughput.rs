#![forbid(unsafe_code)]

//! Pure-Rust, zero-external-dependency microbenchmarks for `h265` hot paths.
//!
//! Created by **RORN (Neeraj Ror)**.
//! Run with: `cargo bench -p h265`

use std::hint::black_box;
use std::time::Instant;

use h265::{
    scan_annex_b_spans, scale_rgba_bilinear, yuv_to_packed_strided, AnnexBChunker,
    ChromaSubsampling, ColorMatrix, ColorRange, OutputFormat, PixelPlanes, VideoFrame,
};

fn build_synthetic_yuv420_frame(width: u32, height: u32) -> VideoFrame {
    let w = width as usize;
    let h = height as usize;
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    let c_len = (cw as usize) * (ch as usize);

    let y: Vec<u8> = (0..(w * h)).map(|i| ((i * 13 + 16) % 220 + 16) as u8).collect();
    let u: Vec<u8> = (0..c_len).map(|i| ((i * 7 + 32) % 200 + 24) as u8).collect();
    let v: Vec<u8> = (0..c_len).map(|i| ((i * 11 + 64) % 200 + 24) as u8).collect();

    VideoFrame {
        width,
        height,
        y_stride: w,
        chroma_stride: cw as usize,
        chroma_width: cw,
        chroma_height: ch,
        bit_depth: 8,
        subsampling: ChromaSubsampling::Yuv420,
        poc: 0,
        pts: 0,
        is_hdr: false,
        hdr_metadata: None,
        sar: (1, 1),
        planes: PixelPlanes::U8 { y, u, v },
    }
}

fn build_synthetic_annex_b_buffer(nal_count: usize, payload_bytes: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(nal_count * (payload_bytes + 6));
    for idx in 0..nal_count {
        buf.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        let nal_byte0 = if idx % 30 == 0 { 0x26 } else { 0x02 }; // IDR or TRAIL_R
        buf.push(nal_byte0);
        buf.push(0x01);
        buf.resize(buf.len() + payload_bytes, ((idx * 17 + 0x55) & 0xFE) as u8);
    }
    buf
}

fn report(name: &str, iterations: usize, bytes_per_iter: usize, elapsed_secs: f64) {
    let safe_secs = elapsed_secs.max(1e-9);
    let fps = (iterations as f64) / safe_secs;
    let mb_per_sec = ((iterations as f64) * (bytes_per_iter as f64)) / (safe_secs * 1_048_576.0);
    let us_per_iter = (safe_secs * 1_000_000.0) / (iterations as f64);
    println!(
        "{name:<40} | {iterations:>5} iters | {us_per_iter:>9.2} us/iter | {fps:>8.1} fps | {mb_per_sec:>8.2} MiB/s"
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    println!("v265-universal h265 Pure-Rust Benchmarks (RORN / Neeraj Ror)");
    println!("{}", "-".repeat(92));

    let f720 = build_synthetic_yuv420_frame(1280, 720);
    let mut out_rgba_720 = vec![0u8; f720.rgba_byte_len().expect("720p len")];
    let iters_720 = 120usize;
    let t0 = Instant::now();
    for _ in 0..iters_720 {
        let written = yuv_to_packed_strided(
            black_box(&f720),
            ColorMatrix::Bt709,
            ColorRange::Limited,
            OutputFormat::Rgba8888,
            None,
            &mut out_rgba_720,
        )
        .expect("720p rgba");
        black_box(written);
    }
    report("LUT YUV420 -> RGBA8888 (1280x720)", iters_720, out_rgba_720.len(), t0.elapsed().as_secs_f64());

    let f1080 = build_synthetic_yuv420_frame(1920, 1080);
    let mut out_rgba_1080 = vec![0u8; f1080.rgba_byte_len().expect("1080p len")];
    let iters_1080 = 60usize;
    let t1 = Instant::now();
    for _ in 0..iters_1080 {
        let written = yuv_to_packed_strided(
            black_box(&f1080),
            ColorMatrix::Bt709,
            ColorRange::Limited,
            OutputFormat::Rgba8888,
            None,
            &mut out_rgba_1080,
        )
        .expect("1080p rgba");
        black_box(written);
    }
    report("LUT YUV420 -> RGBA8888 (1920x1080)", iters_1080, out_rgba_1080.len(), t1.elapsed().as_secs_f64());

    let mut out_nv12_1080 = vec![0u8; f1080.nv12_byte_len().expect("nv12 len")];
    let t2 = Instant::now();
    for _ in 0..iters_1080 {
        let written = yuv_to_packed_strided(
            black_box(&f1080),
            ColorMatrix::Bt709,
            ColorRange::Limited,
            OutputFormat::Nv12,
            None,
            &mut out_nv12_1080,
        )
        .expect("1080p nv12");
        black_box(written);
    }
    report("YUV420 -> NV12 (1920x1080)", iters_1080, out_nv12_1080.len(), t2.elapsed().as_secs_f64());

    let mut out_p010_1080 = vec![0u8; f1080.p010_byte_len().expect("p010 len")];
    let t3 = Instant::now();
    for _ in 0..iters_1080 {
        let written = yuv_to_packed_strided(
            black_box(&f1080),
            ColorMatrix::Bt2020,
            ColorRange::Limited,
            OutputFormat::P010,
            None,
            &mut out_p010_1080,
        )
        .expect("1080p p010");
        black_box(written);
    }
    report("YUV420 -> P010LE (1920x1080)", iters_1080, out_p010_1080.len(), t3.elapsed().as_secs_f64());

    let small_rgba = vec![128u8; 640 * 360 * 4];
    let scale_iters = 40usize;
    let t4 = Instant::now();
    for _ in 0..scale_iters {
        let scaled = scale_rgba_bilinear(black_box(&small_rgba), 640, 360, 1280, 720).expect("scale");
        black_box(scaled);
    }
    report("Bilinear RGBA 640x360 -> 1280x720", scale_iters, 1280 * 720 * 4, t4.elapsed().as_secs_f64());

    let annex_b = build_synthetic_annex_b_buffer(120, 4096);
    let scan_iters = 200usize;
    let t5 = Instant::now();
    for _ in 0..scan_iters {
        let spans = scan_annex_b_spans(black_box(&annex_b)).expect("scan");
        black_box(spans.len());
    }
    report("SWAR scan_annex_b_spans (~480 KiB)", scan_iters, annex_b.len(), t5.elapsed().as_secs_f64());

    let mut chunker = AnnexBChunker::new();
    let mut reused_nals = Vec::with_capacity(128);
    let t6 = Instant::now();
    for _ in 0..scan_iters {
        reused_nals.clear();
        for piece in annex_b.chunks(16 * 1024) {
            chunker.push_into(black_box(piece), &mut reused_nals).expect("chunk");
        }
        chunker.finish_into(&mut reused_nals).expect("finish");
        black_box(reused_nals.len());
    }
    report("AnnexBChunker::push_into (16 KiB chunks)", scan_iters, annex_b.len(), t6.elapsed().as_secs_f64());
}

#[cfg(target_arch = "wasm32")]
fn main() {
    println!("Run h265 benchmarks on a native host target.");
}
