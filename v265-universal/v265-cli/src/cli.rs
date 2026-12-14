//! Zero-dependency CLI command parser and dispatcher for `v265`.
//!
//! Created by **RORN (Neeraj Ror)**.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use h265::{
    DecoderConfig, ErrorResilience, FrameScrubber, HevcDecoder, OutputFormat, OutputSurface,
    TimelineIndex,
};
use h265enc::{generate_color_bars_rgba, EncoderConfig, HevcEncoder};

use crate::bench::{format_bench_table, run_benchmarks, BenchConfig};
use crate::export::{write_frame_to_path, write_surface_to_path, ExportFormat};
use crate::inspect::{format_report_json, format_report_text, inspect_bitstream};

/// Parsed subcommand for the `v265` CLI binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliCommand {
    /// Print CLI help usage.
    Help,
    /// Print `v265-universal` version banner.
    Version,
    /// Inspect stream headers, VPS/SPS/PPS, HDR metadata, and GOP timeline.
    Inspect {
        /// Path to `.hevc` / Annex-B / container sample file.
        input: PathBuf,
        /// Emit compact JSON instead of human-readable text.
        json: bool,
        /// Skip corrupt NAL units instead of aborting.
        resilient: bool,
    },
    /// Decode an entire Annex-B stream and optionally write frame files to `--out-dir`.
    Decode {
        /// Input `.hevc` file path.
        input: PathBuf,
        /// Output pixel/image format (`ppm`, `rgba`, `bgra`, `rgb`, `nv12`, `i420`, `p010`).
        format: ExportFormat,
        /// Optional output directory where `frame_0000.<ext>` files are written.
        out_dir: Option<PathBuf>,
        /// Optional maximum number of frames to decode/write.
        max_frames: Option<usize>,
        /// Custom packed output stride in bytes (ignored for `ppm`).
        stride_bytes: Option<usize>,
        /// Enable `WaitForIrap` error resilience.
        resilient: bool,
    },
    /// Random-access scrub to a single frame index or POC and export it.
    Scrub {
        /// Input `.hevc` file path.
        input: PathBuf,
        /// Target 0-based decode frame index (mutually exclusive with `--poc`).
        frame_index: Option<usize>,
        /// Target Picture Order Count (`--poc`).
        poc: Option<i32>,
        /// Optional GOP scope when seeking by `--poc`.
        gop_id: Option<usize>,
        /// Output file path (extension sets default format unless `--format` is passed).
        out: PathBuf,
        /// Explicit output format override.
        format: Option<ExportFormat>,
        /// Custom packed output stride in bytes (ignored for `ppm`).
        stride_bytes: Option<usize>,
    },
    /// Generate a valid multi-GOP Annex-B `.hevc` test sample using `h265enc`.
    EncodeSample {
        /// Output `.hevc` file path.
        out: PathBuf,
        /// Number of frames to generate.
        frames: u32,
        /// Frame width (must be non-zero even).
        width: u32,
        /// Frame height (must be non-zero even).
        height: u32,
        /// Keyframe interval (`1` = all-IDR, `> 1` emits IDR + TRAIL_R).
        gop: u32,
        /// Include HDR10 Prefix SEI (`MaxCLL=1000`, `MaxFALL=400`).
        hdr: bool,
        /// Include Suffix SEI `decoded_picture_hash` checksums.
        checksum: bool,
        /// Include Access Unit Delimiters (`AUD_NUT = 35`).
        aud: bool,
        /// Append an End-of-Sequence (`EOS_NUT = 36`) NAL at the end.
        eos: bool,
    },
    /// Run pure-Rust decode, color-LUT, and scrubbing benchmarks.
    Bench {
        /// Optional `.hevc` file path (generates synthetic stream if omitted).
        input: Option<PathBuf>,
        /// Timed iterations.
        iterations: usize,
        /// Synthetic stream width.
        width: u32,
        /// Synthetic stream height.
        height: u32,
        /// Synthetic stream frames.
        frames: usize,
        /// Synthetic keyframe interval.
        gop: u32,
    },
}

/// Returns full CLI usage help text.
#[must_use]
pub fn help_text() -> &'static str {
    "v265 — Pure-Rust H.265/HEVC CLI Toolkit (Created by RORN / Neeraj Ror)

USAGE:
  v265 inspect <input.hevc> [--json] [--resilient]
  v265 decode  <input.hevc> [--format ppm|rgba|bgra|rgb|nv12|i420|p010] [--out-dir DIR]
                            [--max-frames N] [--stride BYTES] [--resilient]
  v265 scrub   <input.hevc> (--frame N | --poc P [--gop G]) --out <file>
                            [--format ppm|rgba|bgra|rgb|nv12|i420|p010] [--stride BYTES]
  v265 encode-sample <out.hevc> [--frames N] [--width W] [--height H] [--gop K]
                                [--hdr] [--checksum] [--aud] [--eos]
  v265 bench   [<input.hevc>] [--iterations N] [--width W] [--height H] [--frames N] [--gop K]
  v265 version
  v265 help"
}

/// Parses command-line arguments (excluding program name `argv[0]`).
pub fn parse_args<I, S>(args: I) -> Result<CliCommand, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let items: Vec<String> = args.into_iter().map(Into::into).collect();
    let Some(sub) = items.first().map(String::as_str) else {
        return Ok(CliCommand::Help);
    };
    let rest = &items[1..];

    match sub {
        "help" | "-h" | "--help" => Ok(CliCommand::Help),
        "version" | "-V" | "--version" => Ok(CliCommand::Version),
        "inspect" => parse_inspect(rest),
        "decode" => parse_decode(rest),
        "scrub" => parse_scrub(rest),
        "encode-sample" => parse_encode_sample(rest),
        "bench" => parse_bench(rest),
        other => Err(format!("unknown subcommand '{other}'. Run 'v265 help'.")),
    }
}

fn parse_inspect(args: &[String]) -> Result<CliCommand, String> {
    let mut input: Option<PathBuf> = None;
    let mut json = false;
    let mut resilient = false;
    for arg in args {
        match arg.as_str() {
            "--json" => json = true,
            "--resilient" => resilient = true,
            flag if flag.starts_with('-') => return Err(format!("unknown inspect flag '{flag}'")),
            val => {
                if input.is_some() {
                    return Err(format!("unexpected positional argument '{val}'"));
                }
                input = Some(PathBuf::from(val));
            }
        }
    }
    let input = input.ok_or_else(|| "inspect requires <input.hevc>".to_string())?;
    Ok(CliCommand::Inspect {
        input,
        json,
        resilient,
    })
}

fn parse_decode(args: &[String]) -> Result<CliCommand, String> {
    let mut input: Option<PathBuf> = None;
    let mut format = ExportFormat::Ppm;
    let mut out_dir: Option<PathBuf> = None;
    let mut max_frames: Option<usize> = None;
    let mut stride_bytes: Option<usize> = None;
    let mut resilient = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--format" => {
                let val = next_val(args, &mut i, "--format")?;
                format = ExportFormat::from_name(val)?;
            }
            "--out-dir" => {
                let val = next_val(args, &mut i, "--out-dir")?;
                out_dir = Some(PathBuf::from(val));
            }
            "--max-frames" => {
                let val = next_val(args, &mut i, "--max-frames")?;
                max_frames = Some(parse_usize(val, "--max-frames")?);
            }
            "--stride" => {
                let val = next_val(args, &mut i, "--stride")?;
                stride_bytes = Some(parse_usize(val, "--stride")?);
            }
            "--resilient" => resilient = true,
            flag if flag.starts_with('-') => return Err(format!("unknown decode flag '{flag}'")),
            val => {
                if input.is_some() {
                    return Err(format!("unexpected positional argument '{val}'"));
                }
                input = Some(PathBuf::from(val));
            }
        }
        i += 1;
    }
    let input = input.ok_or_else(|| "decode requires <input.hevc>".to_string())?;
    Ok(CliCommand::Decode {
        input,
        format,
        out_dir,
        max_frames,
        stride_bytes,
        resilient,
    })
}

fn parse_scrub(args: &[String]) -> Result<CliCommand, String> {
    let mut input: Option<PathBuf> = None;
    let mut frame_index: Option<usize> = None;
    let mut poc: Option<i32> = None;
    let mut gop_id: Option<usize> = None;
    let mut out: Option<PathBuf> = None;
    let mut format: Option<ExportFormat> = None;
    let mut stride_bytes: Option<usize> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--frame" => {
                let val = next_val(args, &mut i, "--frame")?;
                frame_index = Some(parse_usize(val, "--frame")?);
            }
            "--poc" => {
                let val = next_val(args, &mut i, "--poc")?;
                poc = Some(val.parse::<i32>().map_err(|_| format!("invalid integer '{val}' for --poc"))?);
            }
            "--gop" => {
                let val = next_val(args, &mut i, "--gop")?;
                gop_id = Some(parse_usize(val, "--gop")?);
            }
            "--out" => {
                let val = next_val(args, &mut i, "--out")?;
                out = Some(PathBuf::from(val));
            }
            "--format" => {
                let val = next_val(args, &mut i, "--format")?;
                format = Some(ExportFormat::from_name(val)?);
            }
            "--stride" => {
                let val = next_val(args, &mut i, "--stride")?;
                stride_bytes = Some(parse_usize(val, "--stride")?);
            }
            flag if flag.starts_with('-') => return Err(format!("unknown scrub flag '{flag}'")),
            val => {
                if input.is_some() {
                    return Err(format!("unexpected positional argument '{val}'"));
                }
                input = Some(PathBuf::from(val));
            }
        }
        i += 1;
    }
    let input = input.ok_or_else(|| "scrub requires <input.hevc>".to_string())?;
    let out = out.ok_or_else(|| "scrub requires --out <file>".to_string())?;
    if frame_index.is_none() && poc.is_none() {
        return Err("scrub requires either --frame <N> or --poc <P>".to_string());
    }
    if frame_index.is_some() && poc.is_some() {
        return Err("scrub accepts --frame or --poc, not both".to_string());
    }
    Ok(CliCommand::Scrub {
        input,
        frame_index,
        poc,
        gop_id,
        out,
        format,
        stride_bytes,
    })
}

fn parse_encode_sample(args: &[String]) -> Result<CliCommand, String> {
    let mut out: Option<PathBuf> = None;
    let mut frames = 6u32;
    let mut width = 320u32;
    let mut height = 240u32;
    let mut gop = 3u32;
    let mut hdr = false;
    let mut checksum = false;
    let mut aud = false;
    let mut eos = true;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" => frames = parse_u32(next_val(args, &mut i, "--frames")?, "--frames")?,
            "--width" => width = parse_u32(next_val(args, &mut i, "--width")?, "--width")?,
            "--height" => height = parse_u32(next_val(args, &mut i, "--height")?, "--height")?,
            "--gop" => gop = parse_u32(next_val(args, &mut i, "--gop")?, "--gop")?,
            "--hdr" => hdr = true,
            "--checksum" => checksum = true,
            "--aud" => aud = true,
            "--eos" => eos = true,
            "--no-eos" => eos = false,
            flag if flag.starts_with('-') => {
                return Err(format!("unknown encode-sample flag '{flag}'"))
            }
            val => {
                if out.is_some() {
                    return Err(format!("unexpected positional argument '{val}'"));
                }
                out = Some(PathBuf::from(val));
            }
        }
        i += 1;
    }
    let out = out.ok_or_else(|| "encode-sample requires <out.hevc>".to_string())?;
    Ok(CliCommand::EncodeSample {
        out,
        frames,
        width,
        height,
        gop,
        hdr,
        checksum,
        aud,
        eos,
    })
}

fn parse_bench(args: &[String]) -> Result<CliCommand, String> {
    let mut input: Option<PathBuf> = None;
    let mut cfg = BenchConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--iterations" => {
                cfg.iterations = parse_usize(next_val(args, &mut i, "--iterations")?, "--iterations")?;
            }
            "--width" => cfg.width = parse_u32(next_val(args, &mut i, "--width")?, "--width")?,
            "--height" => cfg.height = parse_u32(next_val(args, &mut i, "--height")?, "--height")?,
            "--frames" => cfg.frames = parse_usize(next_val(args, &mut i, "--frames")?, "--frames")?,
            "--gop" => cfg.gop = parse_u32(next_val(args, &mut i, "--gop")?, "--gop")?,
            flag if flag.starts_with('-') => return Err(format!("unknown bench flag '{flag}'")),
            val => {
                if input.is_some() {
                    return Err(format!("unexpected positional argument '{val}'"));
                }
                input = Some(PathBuf::from(val));
            }
        }
        i += 1;
    }
    Ok(CliCommand::Bench {
        input,
        iterations: cfg.iterations,
        width: cfg.width,
        height: cfg.height,
        frames: cfg.frames,
        gop: cfg.gop,
    })
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_usize(val: &str, flag: &str) -> Result<usize, String> {
    val.parse::<usize>()
        .map_err(|_| format!("invalid integer '{val}' for {flag}"))
}

fn parse_u32(val: &str, flag: &str) -> Result<u32, String> {
    val.parse::<u32>()
        .map_err(|_| format!("invalid integer '{val}' for {flag}"))
}

/// Executes a parsed [`CliCommand`] and returns formatted console output.
pub fn execute(cmd: CliCommand) -> Result<String, String> {
    match cmd {
        CliCommand::Help => Ok(help_text().to_string()),
        CliCommand::Version => Ok(format!(
            "v265 CLI ({}) — Created by RORN (Neeraj Ror)",
            HevcDecoder::version()
        )),
        CliCommand::Inspect {
            input,
            json,
            resilient,
        } => {
            let bytes = read_file(&input)?;
            let report = inspect_bitstream(&bytes, resilient)?;
            Ok(if json {
                format_report_json(&report)
            } else {
                format_report_text(&report)
            })
        }
        CliCommand::Decode {
            input,
            format,
            out_dir,
            max_frames,
            stride_bytes,
            resilient,
        } => {
            let bytes = read_file(&input)?;
            let mut cfg = DecoderConfig::default();
            if resilient {
                cfg.error_resilience = ErrorResilience::WaitForIrap;
            }
            let mut dec = HevcDecoder::new(cfg).map_err(|e| e.to_string())?;
            for (idx, chunk) in bytes.chunks(32 * 1024).enumerate() {
                dec.push_auto(chunk, i64::try_from(idx).unwrap_or(0))
                    .map_err(|e| e.to_string())?;
            }
            dec.flush().map_err(|e| e.to_string())?;

            if let Some(ref dir) = out_dir {
                fs::create_dir_all(dir)
                    .map_err(|e| format!("failed to create '{}': {e}", dir.display()))?;
            }

            let limit = max_frames.unwrap_or(usize::MAX);
            let mut count = 0usize;
            let mut bytes_written = 0usize;
            let mut scratch = Vec::new();
            let (matrix, range) = dec.color_conversion();

            while count < limit {
                let Some(frame) = dec.pop_frame() else {
                    break;
                };
                if let Some(ref dir) = out_dir {
                    let filename = format!("frame_{count:04}.{}", format.extension());
                    let path = dir.join(filename);
                    bytes_written += write_frame_to_path(
                        &frame,
                        format,
                        matrix,
                        range,
                        stride_bytes,
                        &mut scratch,
                        &path,
                    )?;
                }
                dec.recycle_frame(frame);
                count += 1;
            }

            let stats = dec.stats();
            Ok(format!(
                "Decoded {count} frame(s) ({}x{}, {}-bit, dropped={}, recovered={}); wrote {bytes_written} bytes.",
                stats.active_width,
                stats.active_height,
                stats.active_bit_depth,
                stats.frames_dropped,
                stats.errors_recovered,
            ))
        }
        CliCommand::Scrub {
            input,
            frame_index,
            poc,
            gop_id,
            out,
            format,
            stride_bytes,
        } => {
            let bytes = read_file(&input)?;
            let index = TimelineIndex::from_annex_b(&bytes).map_err(|e| e.to_string())?;
            let target_idx = match (frame_index, poc) {
                (Some(idx), None) => idx,
                (None, Some(target_poc)) => index
                    .find_entry_by_poc(target_poc, gop_id)
                    .ok_or_else(|| format!("POC {target_poc} not found in timeline"))?
                    .decode_index,
                _ => return Err("specify either --frame or --poc".to_string()),
            };

            let export_fmt = format.unwrap_or_else(|| ExportFormat::from_path_extension(&out));
            let eff_stride = if export_fmt == ExportFormat::Ppm {
                None
            } else {
                stride_bytes
            };
            let mut scrubber = FrameScrubber::new(DecoderConfig::default()).map_err(|e| e.to_string())?;
            let mut surface = OutputSurface::new();
            scrubber
                .scrub_frame_into_surface(
                    &bytes,
                    &index,
                    target_idx,
                    export_fmt.output_format(),
                    eff_stride,
                    &mut surface,
                )
                .map_err(|e| e.to_string())?;

            if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create '{}': {e}", parent.display()))?;
            }
            let written = write_surface_to_path(&surface, export_fmt, &out)?;
            Ok(format!(
                "Scrubbed frame #{target_idx} (POC={}, {}x{}) -> '{}' ({written} bytes).",
                surface.poc,
                surface.width,
                surface.height,
                out.display()
            ))
        }
        CliCommand::EncodeSample {
            out,
            frames,
            width,
            height,
            gop,
            hdr,
            checksum,
            aud,
            eos,
        } => {
            let count = frames.max(1);
            let mut cfg = EncoderConfig::new(width, height);
            cfg.keyframe_interval = gop.max(1);
            cfg.repeat_parameter_sets = false;
            if hdr {
                cfg.hdr_sei_cll = Some((1000, 400));
            }
            let mut enc = HevcEncoder::new(cfg)
                .map_err(|e| e.to_string())?
                .with_checksum_sei(checksum)
                .with_aud(aud);

            let mut stream = Vec::new();
            for idx in 0..count {
                let rgba = generate_color_bars_rgba(width, height, idx).map_err(|e| e.to_string())?;
                enc.append_rgba_annex_b(&rgba, &mut stream)
                    .map_err(|e| e.to_string())?;
            }
            if eos {
                stream.extend_from_slice(&enc.finish_annex_b_eos());
            }

            if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create '{}': {e}", parent.display()))?;
            }
            let mut file = File::create(&out)
                .map_err(|e| format!("failed to create '{}': {e}", out.display()))?;
            file.write_all(&stream)
                .map_err(|e| format!("failed to write '{}': {e}", out.display()))?;
            Ok(format!(
                "Generated {count} frames ({width}x{height}, gop={}) -> '{}' ({} bytes).",
                gop.max(1),
                out.display(),
                stream.len()
            ))
        }
        CliCommand::Bench {
            input,
            iterations,
            width,
            height,
            frames,
            gop,
        } => {
            let input_bytes = match input {
                Some(ref p) => Some(read_file(p)?),
                None => None,
            };
            let cfg = BenchConfig {
                iterations,
                width,
                height,
                frames,
                gop,
            };
            let metrics = run_benchmarks(input_bytes.as_deref(), &cfg)?;
            Ok(format_bench_table(&metrics))
        }
    }
}

fn read_file(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("failed to read '{}': {e}", path.display()))
}

/// Executes CLI using process `std::env::args().skip(1)` and returns a process exit code.
#[must_use]
pub fn run_env() -> ExitCode {
    match parse_args(std::env::args().skip(1)).and_then(execute) {
        Ok(msg) => {
            if !msg.is_empty() {
                println!("{msg}");
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("v265 error: {err}");
            ExitCode::FAILURE
        }
    }
}
