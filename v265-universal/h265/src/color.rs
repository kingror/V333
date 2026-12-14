use crate::error::{H265Error, Result};
use crate::frame::{ChromaSubsampling, OutputFormat, PixelPlanes, VideoFrame};

/// YUV-to-RGB color matrix coefficients.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ColorMatrix {
    /// ITU-R BT.601 (SD video, H.273 `matrix_coeffs = 5` or `6`).
    Bt601 = 0,
    /// ITU-R BT.709 (HD video, H.273 `matrix_coeffs = 1`).
    Bt709 = 1,
    /// ITU-R BT.2020 (UHD/HDR non-constant luminance, H.273 `matrix_coeffs = 9` or `10`).
    Bt2020 = 2,
}

impl ColorMatrix {
    /// Resolves a `ColorMatrix` from an ITU-T H.273 / H.265 VUI `matrix_coeffs` code.
    #[must_use]
    pub const fn from_h273(matrix_coeffs: u8) -> Option<Self> {
        match matrix_coeffs {
            1 => Some(Self::Bt709),
            5 | 6 => Some(Self::Bt601),
            9 | 10 => Some(Self::Bt2020),
            _ => None,
        }
    }

    /// Converts numeric ABI code (`0` = BT.601, `1` = BT.709, `2` = BT.2020) into `ColorMatrix`.
    #[must_use]
    pub const fn from_i32(code: i32) -> Self {
        match code {
            0 => Self::Bt601,
            2 => Self::Bt2020,
            _ => Self::Bt709,
        }
    }
}

/// Sample value range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorRange {
    /// Video / studio swing (`Y: 16..=235`, `Cb/Cr: 16..=240` for 8-bit).
    Limited,
    /// PC / JPEG full swing (`0..=255` for 8-bit).
    Full,
}

struct YuvLut {
    y: [i32; 256],
    rv: [i32; 256],
    gu: [i32; 256],
    gv: [i32; 256],
    bu: [i32; 256],
}

const fn build_yuv_lut(
    cy: i32,
    c_rv: i32,
    c_gu: i32,
    c_gv: i32,
    c_bu: i32,
    y_offset: i32,
) -> YuvLut {
    let mut lut = YuvLut {
        y: [0; 256],
        rv: [0; 256],
        gu: [0; 256],
        gv: [0; 256],
        bu: [0; 256],
    };
    let mut i = 0usize;
    while i < 256 {
        let v = i as i32;
        lut.y[i] = cy * (v - y_offset) + 128;
        lut.rv[i] = c_rv * (v - 128);
        lut.gu[i] = c_gu * (v - 128);
        lut.gv[i] = c_gv * (v - 128);
        lut.bu[i] = c_bu * (v - 128);
        i += 1;
    }
    lut
}

const LUT_BT601_LIMITED: YuvLut = build_yuv_lut(298, 409, -100, -208, 516, 16);
const LUT_BT601_FULL: YuvLut = build_yuv_lut(256, 359, -88, -183, 454, 0);
const LUT_BT709_LIMITED: YuvLut = build_yuv_lut(298, 459, -55, -136, 541, 16);
const LUT_BT709_FULL: YuvLut = build_yuv_lut(256, 403, -48, -120, 475, 0);
const LUT_BT2020_LIMITED: YuvLut = build_yuv_lut(298, 430, -48, -167, 548, 16);
const LUT_BT2020_FULL: YuvLut = build_yuv_lut(256, 377, -42, -146, 482, 0);

#[inline]
const fn select_lut(matrix: ColorMatrix, range: ColorRange) -> &'static YuvLut {
    match (matrix, range) {
        (ColorMatrix::Bt601, ColorRange::Limited) => &LUT_BT601_LIMITED,
        (ColorMatrix::Bt601, ColorRange::Full) => &LUT_BT601_FULL,
        (ColorMatrix::Bt709, ColorRange::Limited) => &LUT_BT709_LIMITED,
        (ColorMatrix::Bt709, ColorRange::Full) => &LUT_BT709_FULL,
        (ColorMatrix::Bt2020, ColorRange::Limited) => &LUT_BT2020_LIMITED,
        (ColorMatrix::Bt2020, ColorRange::Full) => &LUT_BT2020_FULL,
    }
}

#[inline]
fn sample_to_8bit(sample: u16, bit_depth: u8) -> u8 {
    match bit_depth {
        8 => (sample & 0xFF) as u8,
        10 => ((sample.min(1023).saturating_add(2)) >> 2).min(255) as u8,
        12 => ((sample.min(4095).saturating_add(8)) >> 4).min(255) as u8,
        _ => 0,
    }
}

#[inline]
fn lut_yuv_to_rgb(y: u8, u: u8, v: u8, lut: &YuvLut) -> [u8; 3] {
    let yv = lut.y[usize::from(y)];
    let ui = usize::from(u);
    let vi = usize::from(v);
    let r = (yv + lut.rv[vi]) >> 8;
    let g = (yv + lut.gu[ui] + lut.gv[vi]) >> 8;
    let b = (yv + lut.bu[ui]) >> 8;
    [
        r.clamp(0, 255) as u8,
        g.clamp(0, 255) as u8,
        b.clamp(0, 255) as u8,
    ]
}

#[inline]
fn chroma_coords(x: usize, y: usize, subsampling: ChromaSubsampling) -> (usize, usize) {
    match subsampling {
        ChromaSubsampling::Mono => (0, 0),
        ChromaSubsampling::Yuv420 => (x >> 1, y >> 1),
        ChromaSubsampling::Yuv422 => (x >> 1, y),
        ChromaSubsampling::Yuv444 => (x, y),
    }
}

/// Converts a validated `VideoFrame` into packed RGBA8888 into `out_rgba`.
pub fn yuv_to_rgba8888(
    frame: &VideoFrame,
    matrix: ColorMatrix,
    range: ColorRange,
    out_rgba: &mut [u8],
) -> Result<usize> {
    yuv_to_packed_strided(frame, matrix, range, OutputFormat::Rgba8888, None, out_rgba)
}

/// Allocates a tight RGBA8888 buffer and converts `frame` into it.
pub fn yuv_to_rgba8888_vec(
    frame: &VideoFrame,
    matrix: ColorMatrix,
    range: ColorRange,
) -> Result<Vec<u8>> {
    frame.validate()?;
    let required = frame.rgba_byte_len()?;
    let mut out = vec![0u8; required];
    yuv_to_packed_strided(frame, matrix, range, OutputFormat::Rgba8888, None, &mut out)?;
    Ok(out)
}

/// Converts `frame` into any `OutputFormat` using a caller-reusable `Vec<u8>`, growing only when needed.
pub fn yuv_to_packed_strided_into_vec(
    frame: &VideoFrame,
    matrix: ColorMatrix,
    range: ColorRange,
    format: OutputFormat,
    dst_stride_bytes: Option<usize>,
    out: &mut Vec<u8>,
) -> Result<usize> {
    frame.validate()?;
    let required = frame.output_byte_len(format, dst_stride_bytes)?;
    if out.len() < required {
        out.resize(required, 0);
    }
    yuv_to_packed_strided(frame, matrix, range, format, dst_stride_bytes, &mut out[..required])
}

/// Converts a validated `VideoFrame` into packed BGRA8888 into `out_bgra`.
pub fn yuv_to_bgra8888(
    frame: &VideoFrame,
    matrix: ColorMatrix,
    range: ColorRange,
    out_bgra: &mut [u8],
) -> Result<usize> {
    yuv_to_packed_strided(frame, matrix, range, OutputFormat::Bgra8888, None, out_bgra)
}

/// Converts a validated `VideoFrame` into packed RGB888 into `out_rgb`.
pub fn yuv_to_rgb888(
    frame: &VideoFrame,
    matrix: ColorMatrix,
    range: ColorRange,
    out_rgb: &mut [u8],
) -> Result<usize> {
    yuv_to_packed_strided(frame, matrix, range, OutputFormat::Rgb888, None, out_rgb)
}

/// Converts a validated `VideoFrame` into any `OutputFormat` with optional packed `dst_stride_bytes`.
pub fn yuv_to_packed_strided(
    frame: &VideoFrame,
    matrix: ColorMatrix,
    range: ColorRange,
    format: OutputFormat,
    dst_stride_bytes: Option<usize>,
    out: &mut [u8],
) -> Result<usize> {
    frame.validate()?;
    let required = frame.output_byte_len(format, dst_stride_bytes)?;
    if out.len() < required {
        return Err(H265Error::BufferTooSmall {
            required,
            provided: out.len(),
        });
    }

    match format {
        OutputFormat::Rgba8888 => {
            let stride = dst_stride_bytes.unwrap_or((frame.width as usize) * 4);
            convert_packed::<4, false>(frame, matrix, range, stride, &mut out[..required])?;
            Ok(required)
        }
        OutputFormat::Bgra8888 => {
            let stride = dst_stride_bytes.unwrap_or((frame.width as usize) * 4);
            convert_packed::<4, true>(frame, matrix, range, stride, &mut out[..required])?;
            Ok(required)
        }
        OutputFormat::Rgb888 => {
            let stride = dst_stride_bytes.unwrap_or((frame.width as usize) * 3);
            convert_packed::<3, false>(frame, matrix, range, stride, &mut out[..required])?;
            Ok(required)
        }
        OutputFormat::Nv12 => yuv_to_nv12_strided(frame, dst_stride_bytes, out),
        OutputFormat::I420 => yuv_to_i420_strided(frame, dst_stride_bytes, out),
        OutputFormat::P010 => yuv_to_p010_strided(frame, dst_stride_bytes, out),
    }
}

fn convert_packed<const CHANNELS: usize, const BGRA: bool>(
    frame: &VideoFrame,
    matrix: ColorMatrix,
    range: ColorRange,
    dst_stride_bytes: usize,
    out: &mut [u8],
) -> Result<()> {
    let w = usize::try_from(frame.width)
        .map_err(|_| H265Error::InvalidDimensions("width exceeds usize".to_string()))?;
    let h = usize::try_from(frame.height)
        .map_err(|_| H265Error::InvalidDimensions("height exceeds usize".to_string()))?;
    let active_row_bytes = w * CHANNELS;
    let lut = select_lut(matrix, range);

    match &frame.planes {
        PixelPlanes::U8 { y, u, v } => {
            for row in 0..h {
                let y_row = &y[row * frame.y_stride..row * frame.y_stride + w];
                let row_off = row * dst_stride_bytes;
                let out_row = &mut out[row_off..row_off + active_row_bytes];
                if frame.subsampling == ChromaSubsampling::Mono {
                    for (&ys, px) in y_row.iter().zip(out_row.chunks_exact_mut(CHANNELS)) {
                        write_pixel::<CHANNELS, BGRA>(px, lut_yuv_to_rgb(ys, 128, 128, lut));
                    }
                } else if frame.subsampling == ChromaSubsampling::Yuv420 {
                    let c_base = (row >> 1) * frame.chroma_stride;
                    let pairs = w >> 1;
                    let even_w = pairs << 1;
                    let u_row = &u[c_base..c_base + pairs];
                    let v_row = &v[c_base..c_base + pairs];
                    let y_pairs = y_row[..even_w].chunks_exact(2);
                    let out_pairs = out_row[..even_w * CHANNELS].chunks_exact_mut(CHANNELS * 2);

                    for (y_pair, (dst_pair, (&u_val, &v_val))) in
                        y_pairs.zip(out_pairs.zip(u_row.iter().zip(v_row.iter())))
                    {
                        let ui = usize::from(u_val);
                        let vi = usize::from(v_val);
                        let rv = lut.rv[vi];
                        let guv = lut.gu[ui] + lut.gv[vi];
                        let bu = lut.bu[ui];

                        let y0 = lut.y[usize::from(y_pair[0])];
                        let y1 = lut.y[usize::from(y_pair[1])];

                        let rgb0 = [
                            ((y0 + rv) >> 8).clamp(0, 255) as u8,
                            ((y0 + guv) >> 8).clamp(0, 255) as u8,
                            ((y0 + bu) >> 8).clamp(0, 255) as u8,
                        ];
                        let rgb1 = [
                            ((y1 + rv) >> 8).clamp(0, 255) as u8,
                            ((y1 + guv) >> 8).clamp(0, 255) as u8,
                            ((y1 + bu) >> 8).clamp(0, 255) as u8,
                        ];
                        write_pixel::<CHANNELS, BGRA>(&mut dst_pair[..CHANNELS], rgb0);
                        write_pixel::<CHANNELS, BGRA>(&mut dst_pair[CHANNELS..], rgb1);
                    }
                    if (w & 1) == 1 {
                        let col = w - 1;
                        let c_idx = c_base + (col >> 1);
                        let rgb = lut_yuv_to_rgb(y_row[col], u[c_idx], v[c_idx], lut);
                        write_pixel::<CHANNELS, BGRA>(&mut out_row[col * CHANNELS..], rgb);
                    }
                } else {
                    let (_, cy) = chroma_coords(0, row, frame.subsampling);
                    let c_base = cy * frame.chroma_stride;
                    for (col, (&ys, px)) in y_row
                        .iter()
                        .zip(out_row.chunks_exact_mut(CHANNELS))
                        .enumerate()
                    {
                        let (cx, _) = chroma_coords(col, row, frame.subsampling);
                        let c_idx = c_base + cx;
                        let rgb = lut_yuv_to_rgb(ys, u[c_idx], v[c_idx], lut);
                        write_pixel::<CHANNELS, BGRA>(px, rgb);
                    }
                }
            }
        }
        PixelPlanes::U16 { y, u, v } => {
            let depth = frame.bit_depth;
            for row in 0..h {
                let y_row = &y[row * frame.y_stride..row * frame.y_stride + w];
                let row_off = row * dst_stride_bytes;
                let out_row = &mut out[row_off..row_off + active_row_bytes];
                if frame.subsampling == ChromaSubsampling::Mono {
                    for (&ys, px) in y_row.iter().zip(out_row.chunks_exact_mut(CHANNELS)) {
                        let rgb = lut_yuv_to_rgb(sample_to_8bit(ys, depth), 128, 128, lut);
                        write_pixel::<CHANNELS, BGRA>(px, rgb);
                    }
                } else if frame.subsampling == ChromaSubsampling::Yuv420 {
                    let c_base = (row >> 1) * frame.chroma_stride;
                    let pairs = w >> 1;
                    let even_w = pairs << 1;
                    let u_row = &u[c_base..c_base + pairs];
                    let v_row = &v[c_base..c_base + pairs];
                    let y_pairs = y_row[..even_w].chunks_exact(2);
                    let out_pairs = out_row[..even_w * CHANNELS].chunks_exact_mut(CHANNELS * 2);

                    for (y_pair, (dst_pair, (&u_val, &v_val))) in
                        y_pairs.zip(out_pairs.zip(u_row.iter().zip(v_row.iter())))
                    {
                        let ui = usize::from(sample_to_8bit(u_val, depth));
                        let vi = usize::from(sample_to_8bit(v_val, depth));
                        let rv = lut.rv[vi];
                        let guv = lut.gu[ui] + lut.gv[vi];
                        let bu = lut.bu[ui];

                        let y0 = lut.y[usize::from(sample_to_8bit(y_pair[0], depth))];
                        let y1 = lut.y[usize::from(sample_to_8bit(y_pair[1], depth))];

                        let rgb0 = [
                            ((y0 + rv) >> 8).clamp(0, 255) as u8,
                            ((y0 + guv) >> 8).clamp(0, 255) as u8,
                            ((y0 + bu) >> 8).clamp(0, 255) as u8,
                        ];
                        let rgb1 = [
                            ((y1 + rv) >> 8).clamp(0, 255) as u8,
                            ((y1 + guv) >> 8).clamp(0, 255) as u8,
                            ((y1 + bu) >> 8).clamp(0, 255) as u8,
                        ];
                        write_pixel::<CHANNELS, BGRA>(&mut dst_pair[..CHANNELS], rgb0);
                        write_pixel::<CHANNELS, BGRA>(&mut dst_pair[CHANNELS..], rgb1);
                    }
                    if (w & 1) == 1 {
                        let col = w - 1;
                        let c_idx = c_base + (col >> 1);
                        let rgb = lut_yuv_to_rgb(
                            sample_to_8bit(y_row[col], depth),
                            sample_to_8bit(u[c_idx], depth),
                            sample_to_8bit(v[c_idx], depth),
                            lut,
                        );
                        write_pixel::<CHANNELS, BGRA>(&mut out_row[col * CHANNELS..], rgb);
                    }
                } else {
                    let (_, cy) = chroma_coords(0, row, frame.subsampling);
                    let c_base = cy * frame.chroma_stride;
                    for (col, (&ys, px)) in y_row
                        .iter()
                        .zip(out_row.chunks_exact_mut(CHANNELS))
                        .enumerate()
                    {
                        let (cx, _) = chroma_coords(col, row, frame.subsampling);
                        let c_idx = c_base + cx;
                        let rgb = lut_yuv_to_rgb(
                            sample_to_8bit(ys, depth),
                            sample_to_8bit(u[c_idx], depth),
                            sample_to_8bit(v[c_idx], depth),
                            lut,
                        );
                        write_pixel::<CHANNELS, BGRA>(px, rgb);
                    }
                }
            }
        }
    }

    Ok(())
}

#[inline]
fn write_pixel<const CHANNELS: usize, const BGRA: bool>(dst: &mut [u8], rgb: [u8; 3]) {
    if BGRA {
        dst[0] = rgb[2];
        dst[1] = rgb[1];
        dst[2] = rgb[0];
    } else {
        dst[0] = rgb[0];
        dst[1] = rgb[1];
        dst[2] = rgb[2];
    }
    if CHANNELS == 4 {
        dst[3] = 255;
    }
}

/// Converts a validated `VideoFrame` into 8-bit NV12 (tight Y plane + interleaved UV plane).
pub fn yuv_to_nv12(frame: &VideoFrame, out_nv12: &mut [u8]) -> Result<usize> {
    yuv_to_nv12_strided(frame, None, out_nv12)
}

/// Converts a validated `VideoFrame` into 8-bit NV12 with optional custom row `dst_stride_bytes`.
pub fn yuv_to_nv12_strided(
    frame: &VideoFrame,
    dst_stride_bytes: Option<usize>,
    out_nv12: &mut [u8],
) -> Result<usize> {
    convert_yuv420_output_strided(frame, dst_stride_bytes, out_nv12, false)
}

/// Converts a validated `VideoFrame` into 8-bit tight planar I420 (`Y + U + V`).
pub fn yuv_to_i420(frame: &VideoFrame, out_i420: &mut [u8]) -> Result<usize> {
    yuv_to_i420_strided(frame, None, out_i420)
}

/// Converts a validated `VideoFrame` into 8-bit planar I420 with optional custom luma `dst_stride_bytes`.
pub fn yuv_to_i420_strided(
    frame: &VideoFrame,
    dst_stride_bytes: Option<usize>,
    out_i420: &mut [u8],
) -> Result<usize> {
    convert_yuv420_output_strided(frame, dst_stride_bytes, out_i420, true)
}

/// Converts a validated `VideoFrame` into P010LE (16-bit LE MSB-aligned Y + interleaved UV 4:2:0).
pub fn yuv_to_p010(frame: &VideoFrame, out_p010: &mut [u8]) -> Result<usize> {
    yuv_to_p010_strided(frame, None, out_p010)
}

/// Converts a validated `VideoFrame` into P010LE with optional custom row `dst_stride_bytes`.
pub fn yuv_to_p010_strided(
    frame: &VideoFrame,
    dst_stride_bytes: Option<usize>,
    out_p010: &mut [u8],
) -> Result<usize> {
    frame.validate()?;
    let required = frame.p010_strided_byte_len(dst_stride_bytes)?;
    if out_p010.len() < required {
        return Err(H265Error::BufferTooSmall {
            required,
            provided: out_p010.len(),
        });
    }

    let w = usize::try_from(frame.width)
        .map_err(|_| H265Error::InvalidDimensions("width exceeds usize".to_string()))?;
    let h = usize::try_from(frame.height)
        .map_err(|_| H265Error::InvalidDimensions("height exceeds usize".to_string()))?;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let y_row_stride = dst_stride_bytes.unwrap_or(w * 2);
    let uv_row_stride = dst_stride_bytes.unwrap_or(cw * 4);
    let y_bytes = y_row_stride * h;
    let shift = 16u8.saturating_sub(frame.bit_depth);
    let max_sample = (1u16 << frame.bit_depth) - 1;

    let (y_dst, uv_dst) = out_p010[..required].split_at_mut(y_bytes);

    match &frame.planes {
        PixelPlanes::U8 { y, u, v } => {
            for row in 0..h {
                let src = &y[row * frame.y_stride..row * frame.y_stride + w];
                let dst = &mut y_dst[row * y_row_stride..row * y_row_stride + w * 2];
                for (col, &sample) in src.iter().enumerate() {
                    let le = (u16::from(sample) << shift).to_le_bytes();
                    dst[col * 2] = le[0];
                    dst[col * 2 + 1] = le[1];
                }
            }
            for crow in 0..ch {
                let luma_row = crow * 2;
                let dst_row = &mut uv_dst[crow * uv_row_stride..crow * uv_row_stride + cw * 4];
                match frame.subsampling {
                    ChromaSubsampling::Mono => {
                        for chunk in dst_row.chunks_exact_mut(2) {
                            chunk[0] = 0x00;
                            chunk[1] = 0x80;
                        }
                    }
                    ChromaSubsampling::Yuv420 | ChromaSubsampling::Yuv422 => {
                        let base = if frame.subsampling == ChromaSubsampling::Yuv420 {
                            crow * frame.chroma_stride
                        } else {
                            luma_row.min(h - 1) * frame.chroma_stride
                        };
                        for ccol in 0..cw {
                            let u_le = (u16::from(u[base + ccol]) << shift).to_le_bytes();
                            let v_le = (u16::from(v[base + ccol]) << shift).to_le_bytes();
                            let off = ccol * 4;
                            dst_row[off] = u_le[0];
                            dst_row[off + 1] = u_le[1];
                            dst_row[off + 2] = v_le[0];
                            dst_row[off + 3] = v_le[1];
                        }
                    }
                    ChromaSubsampling::Yuv444 => {
                        let base = luma_row.min(h - 1) * frame.chroma_stride;
                        for ccol in 0..cw {
                            let sx = (ccol * 2).min(w - 1);
                            let u_le = (u16::from(u[base + sx]) << shift).to_le_bytes();
                            let v_le = (u16::from(v[base + sx]) << shift).to_le_bytes();
                            let off = ccol * 4;
                            dst_row[off] = u_le[0];
                            dst_row[off + 1] = u_le[1];
                            dst_row[off + 2] = v_le[0];
                            dst_row[off + 3] = v_le[1];
                        }
                    }
                }
            }
        }
        PixelPlanes::U16 { y, u, v } => {
            for row in 0..h {
                let src = &y[row * frame.y_stride..row * frame.y_stride + w];
                let dst = &mut y_dst[row * y_row_stride..row * y_row_stride + w * 2];
                for (col, &sample) in src.iter().enumerate() {
                    let le = (sample.min(max_sample) << shift).to_le_bytes();
                    dst[col * 2] = le[0];
                    dst[col * 2 + 1] = le[1];
                }
            }
            for crow in 0..ch {
                let luma_row = crow * 2;
                let dst_row = &mut uv_dst[crow * uv_row_stride..crow * uv_row_stride + cw * 4];
                match frame.subsampling {
                    ChromaSubsampling::Mono => {
                        for chunk in dst_row.chunks_exact_mut(2) {
                            chunk[0] = 0x00;
                            chunk[1] = 0x80;
                        }
                    }
                    ChromaSubsampling::Yuv420 | ChromaSubsampling::Yuv422 => {
                        let base = if frame.subsampling == ChromaSubsampling::Yuv420 {
                            crow * frame.chroma_stride
                        } else {
                            luma_row.min(h - 1) * frame.chroma_stride
                        };
                        for ccol in 0..cw {
                            let u_le = (u[base + ccol].min(max_sample) << shift).to_le_bytes();
                            let v_le = (v[base + ccol].min(max_sample) << shift).to_le_bytes();
                            let off = ccol * 4;
                            dst_row[off] = u_le[0];
                            dst_row[off + 1] = u_le[1];
                            dst_row[off + 2] = v_le[0];
                            dst_row[off + 3] = v_le[1];
                        }
                    }
                    ChromaSubsampling::Yuv444 => {
                        let base = luma_row.min(h - 1) * frame.chroma_stride;
                        for ccol in 0..cw {
                            let sx = (ccol * 2).min(w - 1);
                            let u_le = (u[base + sx].min(max_sample) << shift).to_le_bytes();
                            let v_le = (v[base + sx].min(max_sample) << shift).to_le_bytes();
                            let off = ccol * 4;
                            dst_row[off] = u_le[0];
                            dst_row[off + 1] = u_le[1];
                            dst_row[off + 2] = v_le[0];
                            dst_row[off + 3] = v_le[1];
                        }
                    }
                }
            }
        }
    }

    Ok(required)
}

fn convert_yuv420_output_strided(
    frame: &VideoFrame,
    dst_stride_bytes: Option<usize>,
    out: &mut [u8],
    planar_i420: bool,
) -> Result<usize> {
    frame.validate()?;
    let required = if planar_i420 {
        frame.i420_strided_byte_len(dst_stride_bytes)?
    } else {
        frame.nv12_strided_byte_len(dst_stride_bytes)?
    };
    if out.len() < required {
        return Err(H265Error::BufferTooSmall {
            required,
            provided: out.len(),
        });
    }

    let w = usize::try_from(frame.width)
        .map_err(|_| H265Error::InvalidDimensions("width exceeds usize".to_string()))?;
    let h = usize::try_from(frame.height)
        .map_err(|_| H265Error::InvalidDimensions("height exceeds usize".to_string()))?;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let y_row_stride = dst_stride_bytes.unwrap_or(w);
    let nv12_uv_stride = dst_stride_bytes.unwrap_or(cw * 2);
    let i420_c_stride = match dst_stride_bytes {
        Some(s) => s.div_ceil(2),
        None => cw,
    };
    let y_bytes = y_row_stride * h;
    let c_plane_bytes = i420_c_stride * ch;

    let (y_dst, uv_dst) = out[..required].split_at_mut(y_bytes);

    match &frame.planes {
        PixelPlanes::U8 { y, u, v } => {
            for row in 0..h {
                let src = &y[row * frame.y_stride..row * frame.y_stride + w];
                y_dst[row * y_row_stride..row * y_row_stride + w].copy_from_slice(src);
            }
            if planar_i420 {
                let (u_dst, v_dst) = uv_dst.split_at_mut(c_plane_bytes);
                write_chroma_420_u8(
                    frame.subsampling,
                    frame.chroma_stride,
                    i420_c_stride,
                    w,
                    h,
                    cw,
                    ch,
                    u,
                    v,
                    u_dst,
                    v_dst,
                );
            } else {
                write_chroma_nv12_u8(
                    frame.subsampling,
                    frame.chroma_stride,
                    nv12_uv_stride,
                    w,
                    h,
                    cw,
                    ch,
                    u,
                    v,
                    uv_dst,
                );
            }
        }
        PixelPlanes::U16 { y, u, v } => {
            let depth = frame.bit_depth;
            for row in 0..h {
                let src = &y[row * frame.y_stride..row * frame.y_stride + w];
                let dst = &mut y_dst[row * y_row_stride..row * y_row_stride + w];
                for col in 0..w {
                    dst[col] = sample_to_8bit(src[col], depth);
                }
            }
            if planar_i420 {
                let (u_dst, v_dst) = uv_dst.split_at_mut(c_plane_bytes);
                write_chroma_420_u16(
                    frame.subsampling,
                    frame.chroma_stride,
                    i420_c_stride,
                    w,
                    h,
                    cw,
                    ch,
                    depth,
                    u,
                    v,
                    u_dst,
                    v_dst,
                );
            } else {
                write_chroma_nv12_u16(
                    frame.subsampling,
                    frame.chroma_stride,
                    nv12_uv_stride,
                    w,
                    h,
                    cw,
                    ch,
                    depth,
                    u,
                    v,
                    uv_dst,
                );
            }
        }
    }

    Ok(required)
}

#[allow(clippy::too_many_arguments)]
fn write_chroma_nv12_u8(
    subsampling: ChromaSubsampling,
    chroma_stride: usize,
    dst_uv_stride: usize,
    w: usize,
    h: usize,
    cw: usize,
    ch: usize,
    u: &[u8],
    v: &[u8],
    uv_dst: &mut [u8],
) {
    for crow in 0..ch {
        let luma_row = crow * 2;
        let dst_row = &mut uv_dst[crow * dst_uv_stride..crow * dst_uv_stride + cw * 2];
        match subsampling {
            ChromaSubsampling::Mono => dst_row.fill(128),
            ChromaSubsampling::Yuv420 => {
                let base = crow * chroma_stride;
                for ccol in 0..cw {
                    dst_row[ccol * 2] = u[base + ccol];
                    dst_row[ccol * 2 + 1] = v[base + ccol];
                }
            }
            ChromaSubsampling::Yuv422 => {
                let base = luma_row.min(h - 1) * chroma_stride;
                for ccol in 0..cw {
                    dst_row[ccol * 2] = u[base + ccol];
                    dst_row[ccol * 2 + 1] = v[base + ccol];
                }
            }
            ChromaSubsampling::Yuv444 => {
                let base = luma_row.min(h - 1) * chroma_stride;
                for ccol in 0..cw {
                    let sx = (ccol * 2).min(w - 1);
                    dst_row[ccol * 2] = u[base + sx];
                    dst_row[ccol * 2 + 1] = v[base + sx];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_chroma_420_u8(
    subsampling: ChromaSubsampling,
    chroma_stride: usize,
    dst_c_stride: usize,
    w: usize,
    h: usize,
    cw: usize,
    ch: usize,
    u: &[u8],
    v: &[u8],
    u_dst: &mut [u8],
    v_dst: &mut [u8],
) {
    for crow in 0..ch {
        let luma_row = crow * 2;
        let u_row = &mut u_dst[crow * dst_c_stride..crow * dst_c_stride + cw];
        let v_row = &mut v_dst[crow * dst_c_stride..crow * dst_c_stride + cw];
        match subsampling {
            ChromaSubsampling::Mono => {
                u_row.fill(128);
                v_row.fill(128);
            }
            ChromaSubsampling::Yuv420 => {
                let base = crow * chroma_stride;
                u_row.copy_from_slice(&u[base..base + cw]);
                v_row.copy_from_slice(&v[base..base + cw]);
            }
            ChromaSubsampling::Yuv422 => {
                let base = luma_row.min(h - 1) * chroma_stride;
                u_row.copy_from_slice(&u[base..base + cw]);
                v_row.copy_from_slice(&v[base..base + cw]);
            }
            ChromaSubsampling::Yuv444 => {
                let base = luma_row.min(h - 1) * chroma_stride;
                for ccol in 0..cw {
                    let sx = (ccol * 2).min(w - 1);
                    u_row[ccol] = u[base + sx];
                    v_row[ccol] = v[base + sx];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_chroma_nv12_u16(
    subsampling: ChromaSubsampling,
    chroma_stride: usize,
    dst_uv_stride: usize,
    w: usize,
    h: usize,
    cw: usize,
    ch: usize,
    depth: u8,
    u: &[u16],
    v: &[u16],
    uv_dst: &mut [u8],
) {
    for crow in 0..ch {
        let luma_row = crow * 2;
        let dst_row = &mut uv_dst[crow * dst_uv_stride..crow * dst_uv_stride + cw * 2];
        match subsampling {
            ChromaSubsampling::Mono => dst_row.fill(128),
            ChromaSubsampling::Yuv420 => {
                let base = crow * chroma_stride;
                for ccol in 0..cw {
                    dst_row[ccol * 2] = sample_to_8bit(u[base + ccol], depth);
                    dst_row[ccol * 2 + 1] = sample_to_8bit(v[base + ccol], depth);
                }
            }
            ChromaSubsampling::Yuv422 => {
                let base = luma_row.min(h - 1) * chroma_stride;
                for ccol in 0..cw {
                    dst_row[ccol * 2] = sample_to_8bit(u[base + ccol], depth);
                    dst_row[ccol * 2 + 1] = sample_to_8bit(v[base + ccol], depth);
                }
            }
            ChromaSubsampling::Yuv444 => {
                let base = luma_row.min(h - 1) * chroma_stride;
                for ccol in 0..cw {
                    let sx = (ccol * 2).min(w - 1);
                    dst_row[ccol * 2] = sample_to_8bit(u[base + sx], depth);
                    dst_row[ccol * 2 + 1] = sample_to_8bit(v[base + sx], depth);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_chroma_420_u16(
    subsampling: ChromaSubsampling,
    chroma_stride: usize,
    dst_c_stride: usize,
    w: usize,
    h: usize,
    cw: usize,
    ch: usize,
    depth: u8,
    u: &[u16],
    v: &[u16],
    u_dst: &mut [u8],
    v_dst: &mut [u8],
) {
    for crow in 0..ch {
        let luma_row = crow * 2;
        let u_row = &mut u_dst[crow * dst_c_stride..crow * dst_c_stride + cw];
        let v_row = &mut v_dst[crow * dst_c_stride..crow * dst_c_stride + cw];
        match subsampling {
            ChromaSubsampling::Mono => {
                u_row.fill(128);
                v_row.fill(128);
            }
            ChromaSubsampling::Yuv420 => {
                let base = crow * chroma_stride;
                for ccol in 0..cw {
                    u_row[ccol] = sample_to_8bit(u[base + ccol], depth);
                    v_row[ccol] = sample_to_8bit(v[base + ccol], depth);
                }
            }
            ChromaSubsampling::Yuv422 => {
                let base = luma_row.min(h - 1) * chroma_stride;
                for ccol in 0..cw {
                    u_row[ccol] = sample_to_8bit(u[base + ccol], depth);
                    v_row[ccol] = sample_to_8bit(v[base + ccol], depth);
                }
            }
            ChromaSubsampling::Yuv444 => {
                let base = luma_row.min(h - 1) * chroma_stride;
                for ccol in 0..cw {
                    let sx = (ccol * 2).min(w - 1);
                    u_row[ccol] = sample_to_8bit(u[base + sx], depth);
                    v_row[ccol] = sample_to_8bit(v[base + sx], depth);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_420_frame(w: u32, h: u32, y_val: u8, u_val: u8, v_val: u8) -> VideoFrame {
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        VideoFrame {
            width: w,
            height: h,
            y_stride: w as usize,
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
            planes: PixelPlanes::U8 {
                y: vec![y_val; (w * h) as usize],
                u: vec![u_val; (cw * ch) as usize],
                v: vec![v_val; (cw * ch) as usize],
            },
        }
    }

    #[test]
    fn converts_bt601_and_bt2020_limited_accurately() {
        let black = solid_420_frame(4, 4, 16, 128, 128);
        let rgba_601 =
            yuv_to_rgba8888_vec(&black, ColorMatrix::Bt601, ColorRange::Limited).expect("bt601");
        assert!(rgba_601.chunks_exact(4).all(|px| px == [0, 0, 0, 255]));

        let white = solid_420_frame(4, 4, 235, 128, 128);
        let rgba_2020 =
            yuv_to_rgba8888_vec(&white, ColorMatrix::Bt2020, ColorRange::Limited).expect("bt2020");
        assert!(rgba_2020.chunks_exact(4).all(|px| px == [255, 255, 255, 255]));
    }

    #[test]
    fn converts_bgra_strided_and_i420() {
        let tinted = solid_420_frame(4, 4, 81, 90, 240);
        let rgba = yuv_to_rgba8888_vec(&tinted, ColorMatrix::Bt601, ColorRange::Limited).expect("rgba");
        let mut bgra = vec![0u8; tinted.rgba_byte_len().unwrap()];
        yuv_to_bgra8888(&tinted, ColorMatrix::Bt601, ColorRange::Limited, &mut bgra).expect("bgra");
        assert_eq!(bgra[0], rgba[2]);
        assert_eq!(bgra[1], rgba[1]);
        assert_eq!(bgra[2], rgba[0]);
        assert_eq!(bgra[3], 255);

        let stride = 32usize;
        let mut strided = vec![0xAAu8; stride * 4];
        yuv_to_packed_strided(
            &tinted,
            ColorMatrix::Bt601,
            ColorRange::Limited,
            OutputFormat::Rgba8888,
            Some(stride),
            &mut strided,
        )
        .expect("strided rgba");
        assert_eq!(&strided[0..16], &rgba[0..16]);
        assert_eq!(strided[16], 0xAA);

        let mut i420 = vec![0u8; tinted.nv12_byte_len().unwrap()];
        yuv_to_i420(&tinted, &mut i420).expect("i420");
        assert!(i420[..16].iter().all(|&b| b == 81));
        assert!(i420[16..20].iter().all(|&b| b == 90));
        assert!(i420[20..24].iter().all(|&b| b == 240));
    }

    #[test]
    fn converts_10bit_frame_safely() {
        let frame = VideoFrame {
            width: 2,
            height: 2,
            y_stride: 2,
            chroma_stride: 1,
            chroma_width: 1,
            chroma_height: 1,
            bit_depth: 10,
            subsampling: ChromaSubsampling::Yuv420,
            poc: 0,
            pts: 0,
            is_hdr: true,
            hdr_metadata: None,
            sar: (1, 1),
            planes: PixelPlanes::U16 {
                y: vec![940; 4], // 235 << 2
                u: vec![512],    // 128 << 2
                v: vec![512],
            },
        };
        let rgba =
            yuv_to_rgba8888_vec(&frame, ColorMatrix::Bt709, ColorRange::Limited).expect("10bit");
        assert!(rgba.chunks_exact(4).all(|px| px == [255, 255, 255, 255]));
    }

    #[test]
    fn converts_p010_from_8bit_and_10bit_frames_correctly() {
        let frame_10bit = VideoFrame {
            width: 2,
            height: 2,
            y_stride: 2,
            chroma_stride: 1,
            chroma_width: 1,
            chroma_height: 1,
            bit_depth: 10,
            subsampling: ChromaSubsampling::Yuv420,
            poc: 0,
            pts: 0,
            is_hdr: true,
            hdr_metadata: None,
            sar: (1, 1),
            planes: PixelPlanes::U16 {
                y: vec![940; 4],
                u: vec![512],
                v: vec![640],
            },
        };
        let mut p010 = vec![0u8; frame_10bit.p010_byte_len().expect("len")];
        let written = yuv_to_p010(&frame_10bit, &mut p010).expect("p010 10bit");
        assert_eq!(written, 12);
        assert_eq!(u16::from_le_bytes([p010[0], p010[1]]), 940 << 6);
        assert_eq!(u16::from_le_bytes([p010[8], p010[9]]), 512 << 6);
        assert_eq!(u16::from_le_bytes([p010[10], p010[11]]), 640 << 6);

        let frame_8bit = solid_420_frame(2, 2, 200, 128, 90);
        let mut p010_8 = vec![0u8; frame_8bit.p010_byte_len().expect("len")];
        yuv_to_p010(&frame_8bit, &mut p010_8).expect("p010 8bit");
        assert_eq!(u16::from_le_bytes([p010_8[0], p010_8[1]]), 200 << 8);
        assert_eq!(u16::from_le_bytes([p010_8[8], p010_8[9]]), 128 << 8);
        assert_eq!(u16::from_le_bytes([p010_8[10], p010_8[11]]), 90 << 8);
    }

    #[test]
    fn yuv420_fast_path_handles_odd_dimensions_accurately() {
        let frame = solid_420_frame(5, 3, 235, 128, 128);
        let rgba =
            yuv_to_rgba8888_vec(&frame, ColorMatrix::Bt709, ColorRange::Limited).expect("odd 5x3");
        assert_eq!(rgba.len(), 5 * 3 * 4);
        assert!(rgba.chunks_exact(4).all(|px| px == [255, 255, 255, 255]));
    }

    #[test]
    fn lut_matches_scalar_math_across_matrices_and_ranges() {
        for matrix in [ColorMatrix::Bt601, ColorMatrix::Bt709, ColorMatrix::Bt2020] {
            for range in [ColorRange::Limited, ColorRange::Full] {
                let lut = select_lut(matrix, range);
                for y in [16u8, 81, 128, 235, 255] {
                    for u in [16u8, 90, 128, 240] {
                        for v in [16u8, 128, 200, 240] {
                            let rgb = lut_yuv_to_rgb(y, u, v, lut);
                            let (cy, c_rv, c_gu, c_gv, c_bu, y_off) = match (matrix, range) {
                                (ColorMatrix::Bt601, ColorRange::Limited) => {
                                    (298, 409, -100, -208, 516, 16)
                                }
                                (ColorMatrix::Bt601, ColorRange::Full) => {
                                    (256, 359, -88, -183, 454, 0)
                                }
                                (ColorMatrix::Bt709, ColorRange::Limited) => {
                                    (298, 459, -55, -136, 541, 16)
                                }
                                (ColorMatrix::Bt709, ColorRange::Full) => {
                                    (256, 403, -48, -120, 475, 0)
                                }
                                (ColorMatrix::Bt2020, ColorRange::Limited) => {
                                    (298, 430, -48, -167, 548, 16)
                                }
                                (ColorMatrix::Bt2020, ColorRange::Full) => {
                                    (256, 377, -42, -146, 482, 0)
                                }
                            };
                            let c = i32::from(y) - y_off;
                            let d = i32::from(u) - 128;
                            let e = i32::from(v) - 128;
                            let expected = [
                                ((cy * c + c_rv * e + 128) >> 8).clamp(0, 255) as u8,
                                ((cy * c + c_gu * d + c_gv * e + 128) >> 8).clamp(0, 255) as u8,
                                ((cy * c + c_bu * d + 128) >> 8).clamp(0, 255) as u8,
                            ];
                            assert_eq!(rgb, expected);
                        }
                    }
                }
            }
        }
    }
}
