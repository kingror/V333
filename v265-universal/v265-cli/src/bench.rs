//! Built-in pure-Rust throughput & scrub latency benchmark runner for `v265 bench`.
//!
//! Created by **RORN (Neeraj Ror)**.

use std::fmt::Write;
use std::hint::black_box;
use std::time::Instant;

use h265::{
    scan_annex_b_spans, DecoderConfig, FrameScrubber, HevcDecoder, OutputFormat, OutputSurface,
    TimelineIndex,
};
use h265enc::{generate_color_bars_rgba, EncoderConfig, HevcEncoder};

/// Benchmark suite configuration parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchConfig {
    /// Timed measurement repetitions for decode and conversion stages.
    pub iterations: usize,
    /// Synthetic clip width when no input bitstream path is specified.
    pub width: u32,
    /// Synthetic clip height when no input bitstream path is specified.
    pub height: u32,
    /// Synthetic clip frame count when no input bitstream path is specified.
    pub frames: usize,
    /// Synthetic GOP keyframe cadence.
    pub gop: u32,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            iterations: 10,
            width: 160,
            height: 120,
            frames: 12,
            gop: 4,
        }
    }
}

/// Measured throughput & latency metrics for a single benchmark stage.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchMetric {
    /// Human-readable benchmark stage label.
    pub name: String,
    /// Total frames or operations measured.
    pub operations: usize,
    /// Total wall-clock elapsed seconds.
    pub elapsed_secs: f64,
    /// Effective operations/frames per second.
    pub ops_per_sec: f64,
    /// Effective byte throughput in MiB/s.
    pub mib_per_sec: f64,
    /// Average microseconds per operation.
    pub avg_us: f64,
}

/// Runs the CLI benchmark suite on `input_stream`, or generates a multi-GOP synthetic clip if `None`.
pub fn run_benchmarks(
    input_stream: Option<&[u8]>,
    cfg: &BenchConfig,
) -> Result<Vec<BenchMetric>, String> {
    let iters = cfg.iterations.max(1);
    let synthetic_buf;
    let stream: &[u8] = match input_stream {
        Some(bytes) if !bytes.is_empty() => bytes,
        _ => {
            let mut enc_cfg = EncoderConfig::new(cfg.width.max(16), cfg.height.max(16));
            enc_cfg.keyframe_interval = cfg.gop.max(1);
            enc_cfg.repeat_parameter_sets = false;
            let mut enc = HevcEncoder::new(enc_cfg).map_err(|e| e.to_string())?;
            let frame_count = cfg.frames.max(2);
            let mut buf = Vec::new();
            for i in 0..frame_count {
                let rgba = generate_color_bars_rgba(cfg.width.max(16), cfg.height.max(16), i as u32)
                    .map_err(|e| e.to_string())?;
                enc.append_rgba_annex_b(&rgba, &mut buf)
                    .map_err(|e| e.to_string())?;
            }
            synthetic_buf = buf;
            &synthetic_buf
        }
    };

    let mut metrics = Vec::with_capacity(4);

    // 1. SWAR Annex-B span indexing + TimelineIndex build
    let t0 = Instant::now();
    let mut indexed_frames = 0usize;
    let mut last_index = TimelineIndex::from_annex_b(stream).map_err(|e| e.to_string())?;
    for _ in 0..iters {
        let spans = scan_annex_b_spans(black_box(stream)).map_err(|e| e.to_string())?;
        black_box(spans.len());
        last_index = TimelineIndex::from_annex_b(black_box(stream)).map_err(|e| e.to_string())?;
        indexed_frames = last_index.frame_count();
    }
    metrics.push(make_metric(
        format!("TimelineIndex SWAR scan ({indexed_frames} frames)"),
        iters,
        stream.len() * iters,
        t0.elapsed().as_secs_f64(),
    ));

    // 2. Full decode into reusable OutputSurface (RGBA8888 LUT)
    let mut dec = HevcDecoder::new(DecoderConfig::default()).map_err(|e| e.to_string())?;
    let mut surface = OutputSurface::new();
    let mut total_frames = 0usize;
    let mut total_surface_bytes = 0usize;
    let t1 = Instant::now();
    for _ in 0..iters {
        dec.reset();
        for chunk in stream.chunks(16 * 1024) {
            dec.push_annex_b_chunk(black_box(chunk), 0)
                .map_err(|e| e.to_string())?;
        }
        dec.flush().map_err(|e| e.to_string())?;
        while dec
            .pop_into_surface(OutputFormat::Rgba8888, None, &mut surface)
            .map_err(|e| e.to_string())?
        {
            total_frames += 1;
            total_surface_bytes += surface.active_bytes().len();
            black_box(surface.poc);
        }
    }
    metrics.push(make_metric(
        "Chunked Decode + LUT RGBA OutputSurface",
        total_frames.max(1),
        total_surface_bytes,
        t1.elapsed().as_secs_f64(),
    ));

    // 3. NV12 planar/semi-planar decode throughput
    let mut total_nv12_frames = 0usize;
    let mut total_nv12_bytes = 0usize;
    let t2 = Instant::now();
    for _ in 0..iters {
        dec.reset();
        dec.push_annex_b_chunk(black_box(stream), 0)
            .map_err(|e| e.to_string())?;
        dec.flush().map_err(|e| e.to_string())?;
        while dec
            .pop_into_surface(OutputFormat::Nv12, None, &mut surface)
            .map_err(|e| e.to_string())?
        {
            total_nv12_frames += 1;
            total_nv12_bytes += surface.active_bytes().len();
            black_box(surface.poc);
        }
    }
    metrics.push(make_metric(
        "Decode + NV12 Strided OutputSurface",
        total_nv12_frames.max(1),
        total_nv12_bytes,
        t2.elapsed().as_secs_f64(),
    ));

    // 4. Random-access FrameScrubber seeks across GOPs
    if indexed_frames > 0 {
        let mut scrubber = FrameScrubber::new(DecoderConfig::default()).map_err(|e| e.to_string())?;
        let targets = [
            indexed_frames - 1,
            0,
            indexed_frames / 2,
            (indexed_frames.saturating_sub(1)).min(1),
        ];
        let mut scrub_ops = 0usize;
        let mut scrub_bytes = 0usize;
        let t3 = Instant::now();
        for _ in 0..iters {
            for &target in &targets {
                scrubber
                    .scrub_frame_into_surface(
                        stream,
                        &last_index,
                        target,
                        OutputFormat::Rgba8888,
                        None,
                        &mut surface,
                    )
                    .map_err(|e| e.to_string())?;
                scrub_ops += 1;
                scrub_bytes += surface.active_bytes().len();
            }
        }
        metrics.push(make_metric(
            "FrameScrubber Random-Access GOP Seek",
            scrub_ops.max(1),
            scrub_bytes,
            t3.elapsed().as_secs_f64(),
        ));
    }

    Ok(metrics)
}

fn make_metric(name: String, operations: usize, total_bytes: usize, elapsed_secs: f64) -> BenchMetric {
    let safe_secs = elapsed_secs.max(1e-9);
    let ops_per_sec = (operations as f64) / safe_secs;
    let mib_per_sec = (total_bytes as f64) / (safe_secs * 1_048_576.0);
    let avg_us = (safe_secs * 1_000_000.0) / (operations as f64);
    BenchMetric {
        name,
        operations,
        elapsed_secs: safe_secs,
        ops_per_sec,
        mib_per_sec,
        avg_us,
    }
}

/// Formats benchmark results into an aligned console table.
#[must_use]
pub fn format_bench_table(metrics: &[BenchMetric]) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "v265-universal Benchmark Report (RORN / Neeraj Ror)");
    let _ = writeln!(out, "{}", "-".repeat(88));
    for m in metrics {
        let _ = writeln!(
            out,
            "{:<40} | {:>5} ops | {:>8.1} us/op | {:>8.1} op/s | {:>7.2} MiB/s",
            m.name, m.operations, m.avg_us, m.ops_per_sec, m.mib_per_sec
        );
    }
    out
}
