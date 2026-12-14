//! Zero-dependency image and raw YUV/RGB export helpers (PPM P6, RGBA, BGRA, RGB, NV12, I420, P010).
//!
//! Created by **RORN (Neeraj Ror)**.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use h265::{
    yuv_to_packed_strided, ColorMatrix, ColorRange, OutputFormat, OutputSurface, VideoFrame,
};

/// Output file format supported by `v265 decode` and `v265 scrub`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    /// Binary Portable Pixmap (`P6` RGB24, zero external image deps).
    Ppm,
    /// Packed 32-bit RGBA8888 raw pixels.
    Rgba,
    /// Packed 32-bit BGRA8888 raw pixels.
    Bgra,
    /// Packed 24-bit RGB888 raw pixels.
    Rgb,
    /// Semi-planar 8-bit NV12 (`Y + UV`).
    Nv12,
    /// Planar 8-bit I420 (`Y + U + V`).
    I420,
    /// Semi-planar 16-bit LE P010 (`Y + UV`).
    P010,
}

impl ExportFormat {
    /// Parses a case-insensitive format name (`ppm`, `rgba`, `bgra`, `rgb`, `nv12`, `i420`, `p010`).
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ppm" => Ok(Self::Ppm),
            "rgba" | "rgba8888" => Ok(Self::Rgba),
            "bgra" | "bgra8888" => Ok(Self::Bgra),
            "rgb" | "rgb888" => Ok(Self::Rgb),
            "nv12" => Ok(Self::Nv12),
            "i420" | "yuv420" => Ok(Self::I420),
            "p010" | "p010le" => Ok(Self::P010),
            other => Err(format!(
                "unsupported output format '{other}' (expected ppm, rgba, bgra, rgb, nv12, i420, p010)"
            )),
        }
    }

    /// Infers export format from a file path extension when `--format` is omitted.
    #[must_use]
    pub fn from_path_extension(path: &Path) -> Self {
        let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
            return Self::Ppm;
        };
        match ext.to_ascii_lowercase().as_str() {
            "rgba" => Self::Rgba,
            "bgra" => Self::Bgra,
            "rgb" => Self::Rgb,
            "nv12" => Self::Nv12,
            "i420" | "yuv" => Self::I420,
            "p010" => Self::P010,
            _ => Self::Ppm,
        }
    }

    /// Default filename extension for exported frames.
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Ppm => "ppm",
            Self::Rgba => "rgba",
            Self::Bgra => "bgra",
            Self::Rgb => "rgb",
            Self::Nv12 => "nv12",
            Self::I420 => "i420",
            Self::P010 => "p010",
        }
    }

    /// Underlying `h265::OutputFormat` used for color/plane packing.
    #[must_use]
    pub const fn output_format(self) -> OutputFormat {
        match self {
            Self::Ppm | Self::Rgb => OutputFormat::Rgb888,
            Self::Rgba => OutputFormat::Rgba8888,
            Self::Bgra => OutputFormat::Bgra8888,
            Self::Nv12 => OutputFormat::Nv12,
            Self::I420 => OutputFormat::I420,
            Self::P010 => OutputFormat::P010,
        }
    }
}

/// Serializes tightly packed RGB888 bytes into binary PPM (`P6`) format.
pub fn encode_ppm_p6_rgb(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("PPM dimensions must be non-zero".to_string());
    }
    let w = usize::try_from(width).map_err(|_| "width exceeds usize".to_string())?;
    let h = usize::try_from(height).map_err(|_| "height exceeds usize".to_string())?;
    let expected = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| "PPM buffer size overflow".to_string())?;
    if rgb.len() < expected {
        return Err(format!(
            "RGB buffer too small for PPM: need {expected} bytes, got {}",
            rgb.len()
        ));
    }
    let header = format!("P6\n{width} {height}\n255\n");
    let mut out = Vec::with_capacity(header.len() + expected);
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&rgb[..expected]);
    Ok(out)
}

/// Converts and writes a decoded [`VideoFrame`] to `path` in `format`, reusing `scratch` buffer.
pub fn write_frame_to_path(
    frame: &VideoFrame,
    format: ExportFormat,
    matrix: ColorMatrix,
    range: ColorRange,
    dst_stride_bytes: Option<usize>,
    scratch: &mut Vec<u8>,
    path: &Path,
) -> Result<usize, String> {
    let out_fmt = format.output_format();
    let effective_stride = if format == ExportFormat::Ppm {
        None
    } else {
        dst_stride_bytes
    };
    let required = frame
        .output_byte_len(out_fmt, effective_stride)
        .map_err(|e| e.to_string())?;
    if scratch.len() < required {
        scratch.resize(required, 0);
    }
    let written = yuv_to_packed_strided(
        frame,
        matrix,
        range,
        out_fmt,
        effective_stride,
        &mut scratch[..required],
    )
    .map_err(|e| e.to_string())?;

    let mut file = File::create(path)
        .map_err(|e| format!("failed to create '{}': {e}", path.display()))?;
    if format == ExportFormat::Ppm {
        let header = format!("P6\n{} {}\n255\n", frame.width, frame.height);
        file.write_all(header.as_bytes())
            .map_err(|e| format!("failed to write PPM header: {e}"))?;
        file.write_all(&scratch[..written])
            .map_err(|e| format!("failed to write PPM pixels: {e}"))?;
        Ok(header.len() + written)
    } else {
        file.write_all(&scratch[..written])
            .map_err(|e| format!("failed to write frame bytes: {e}"))?;
        Ok(written)
    }
}

/// Writes an [`OutputSurface`] directly to `path`, wrapping `Rgb888` surfaces in `P6` when `format == Ppm`.
pub fn write_surface_to_path(
    surface: &OutputSurface,
    format: ExportFormat,
    path: &Path,
) -> Result<usize, String> {
    let active = surface.active_bytes();
    let mut file = File::create(path)
        .map_err(|e| format!("failed to create '{}': {e}", path.display()))?;

    match format {
        ExportFormat::Ppm => {
            if surface.format != OutputFormat::Rgb888 {
                return Err("PPM export requires Rgb888 surface format".to_string());
            }
            let ppm = encode_ppm_p6_rgb(active, surface.width, surface.height)?;
            file.write_all(&ppm)
                .map_err(|e| format!("failed to write PPM: {e}"))?;
            Ok(ppm.len())
        }
        _ => {
            file.write_all(active)
                .map_err(|e| format!("failed to write surface bytes: {e}"))?;
            Ok(active.len())
        }
    }
}
