use crate::error::{H265Error, Result};
use crate::frame::{ChromaSubsampling, PixelPlanes, VideoFrame};

/// YUV-to-RGB color matrix coefficients.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMatrix {
    /// ITU-R BT.601 (SD video).
    Bt601,
    /// ITU-R BT.709 (HD / UHD video).
    Bt709,
}

/// Sample value range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorRange {
    /// Video / studio swing (`Y: 16..=235`, `Cb/Cr: 16..=240` for 8-bit).
    Limited,
    /// PC / JPEG full swing (`0..=255` for 8-bit).
    Full,
}

#[inline]
fn sample_to_8bit(sample: u16, bit_depth: u8) -> u8 {
    match bit_depth {
        8 => (sample & 0xFF) as u8,
        10 => ((sample.min(1023)) >> 2) as u8,
        12 => ((sample.min(4095)) >> 4) as u8,
        _ => 0,
    }
}

#[inline]
fn yuv_sample_to_rgb(y: i32, u: i32, v: i32, matrix: ColorMatrix, range: ColorRange) -> [u8; 3] {
    let (cy, c_rv, c_gu, c_gv, c_bu, y_offset) = match (matrix, range) {
        (ColorMatrix::Bt601, ColorRange::Limited) => (298, 409, -100, -208, 516, 16),
        (ColorMatrix::Bt601, ColorRange::Full) => (256, 359, -88, -183, 454, 0),
        (ColorMatrix::Bt709, ColorRange::Limited) => (298, 459, -55, -136, 541, 16),
        (ColorMatrix::Bt709, ColorRange::Full) => (256, 403, -48, -120, 475, 0),
    };

    let c = y - y_offset;
    let d = u - 128;
    let e = v - 128;

    let r = (cy * c + c_rv * e + 128) >> 8;
    let g = (cy * c + c_gu * d + c_gv * e + 128) >> 8;
    let b = (cy * c + c_bu * d + 128) >> 8;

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
    frame.validate()?;
    let required = frame.rgba_byte_len()?;
    if out_rgba.len() < required {
        return Err(H265Error::InvalidDimensions(format!(
            "output RGBA buffer too small: need {required} bytes, got {}",
            out_rgba.len()
        )));
    }

    convert_packed::<4>(frame, matrix, range, &mut out_rgba[..required])?;
    Ok(required)
}

/// Converts a validated `VideoFrame` into packed RGB888 into `out_rgb`.
pub fn yuv_to_rgb888(
    frame: &VideoFrame,
    matrix: ColorMatrix,
    range: ColorRange,
    out_rgb: &mut [u8],
) -> Result<usize> {
    frame.validate()?;
    let required = frame.rgb_byte_len()?;
    if out_rgb.len() < required {
        return Err(H265Error::InvalidDimensions(format!(
            "output RGB buffer too small: need {required} bytes, got {}",
            out_rgb.len()
        )));
    }

    convert_packed::<3>(frame, matrix, range, &mut out_rgb[..required])?;
    Ok(required)
}

fn convert_packed<const CHANNELS: usize>(
    frame: &VideoFrame,
    matrix: ColorMatrix,
    range: ColorRange,
    out: &mut [u8],
) -> Result<()> {
    let w = usize::try_from(frame.width)
        .map_err(|_| H265Error::InvalidDimensions("width exceeds usize".to_string()))?;
    let h = usize::try_from(frame.height)
        .map_err(|_| H265Error::InvalidDimensions("height exceeds usize".to_string()))?;

    match &frame.planes {
        PixelPlanes::U8 { y, u, v } => {
            for row in 0..h {
                let y_row = &y[row * frame.y_stride..row * frame.y_stride + w];
                let out_row = &mut out[row * w * CHANNELS..(row + 1) * w * CHANNELS];
                if frame.subsampling == ChromaSubsampling::Mono {
                    for col in 0..w {
                        let rgb = yuv_sample_to_rgb(i32::from(y_row[col]), 128, 128, matrix, range);
                        write_pixel::<CHANNELS>(&mut out_row[col * CHANNELS..], rgb);
                    }
                } else {
                    let (_, cy) = chroma_coords(0, row, frame.subsampling);
                    let c_base = cy * frame.chroma_stride;
                    for col in 0..w {
                        let (cx, _) = chroma_coords(col, row, frame.subsampling);
                        let c_idx = c_base + cx;
                        let rgb = yuv_sample_to_rgb(
                            i32::from(y_row[col]),
                            i32::from(u[c_idx]),
                            i32::from(v[c_idx]),
                            matrix,
                            range,
                        );
                        write_pixel::<CHANNELS>(&mut out_row[col * CHANNELS..], rgb);
                    }
                }
            }
        }
        PixelPlanes::U16 { y, u, v } => {
            let depth = frame.bit_depth;
            for row in 0..h {
                let y_row = &y[row * frame.y_stride..row * frame.y_stride + w];
                let out_row = &mut out[row * w * CHANNELS..(row + 1) * w * CHANNELS];
                if frame.subsampling == ChromaSubsampling::Mono {
                    for col in 0..w {
                        let y8 = i32::from(sample_to_8bit(y_row[col], depth));
                        let rgb = yuv_sample_to_rgb(y8, 128, 128, matrix, range);
                        write_pixel::<CHANNELS>(&mut out_row[col * CHANNELS..], rgb);
                    }
                } else {
                    let (_, cy) = chroma_coords(0, row, frame.subsampling);
                    let c_base = cy * frame.chroma_stride;
                    for col in 0..w {
                        let (cx, _) = chroma_coords(col, row, frame.subsampling);
                        let c_idx = c_base + cx;
                        let y8 = i32::from(sample_to_8bit(y_row[col], depth));
                        let u8_val = i32::from(sample_to_8bit(u[c_idx], depth));
                        let v8_val = i32::from(sample_to_8bit(v[c_idx], depth));
                        let rgb = yuv_sample_to_rgb(y8, u8_val, v8_val, matrix, range);
                        write_pixel::<CHANNELS>(&mut out_row[col * CHANNELS..], rgb);
                    }
                }
            }
        }
    }

    Ok(())
}

#[inline]
fn write_pixel<const CHANNELS: usize>(dst: &mut [u8], rgb: [u8; 3]) {
    dst[0] = rgb[0];
    dst[1] = rgb[1];
    dst[2] = rgb[2];
    if CHANNELS == 4 {
        dst[3] = 255;
    }
}

/// Converts a validated `VideoFrame` into 8-bit NV12 (tight Y plane + interleaved UV plane).
pub fn yuv_to_nv12(frame: &VideoFrame, out_nv12: &mut [u8]) -> Result<usize> {
    frame.validate()?;
    let required = frame.nv12_byte_len()?;
    if out_nv12.len() < required {
        return Err(H265Error::InvalidDimensions(format!(
            "output NV12 buffer too small: need {required} bytes, got {}",
            out_nv12.len()
        )));
    }

    let w = usize::try_from(frame.width)
        .map_err(|_| H265Error::InvalidDimensions("width exceeds usize".to_string()))?;
    let h = usize::try_from(frame.height)
        .map_err(|_| H265Error::InvalidDimensions("height exceeds usize".to_string()))?;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let y_bytes = w * h;

    let (y_dst, uv_dst) = out_nv12[..required].split_at_mut(y_bytes);

    match &frame.planes {
        PixelPlanes::U8 { y, u, v } => {
            for row in 0..h {
                let src = &y[row * frame.y_stride..row * frame.y_stride + w];
                y_dst[row * w..(row + 1) * w].copy_from_slice(src);
            }
            for crow in 0..ch {
                let luma_row = crow * 2;
                let dst_row = &mut uv_dst[crow * cw * 2..(crow + 1) * cw * 2];
                match frame.subsampling {
                    ChromaSubsampling::Mono => dst_row.fill(128),
                    ChromaSubsampling::Yuv420 => {
                        let base = crow * frame.chroma_stride;
                        for ccol in 0..cw {
                            dst_row[ccol * 2] = u[base + ccol];
                            dst_row[ccol * 2 + 1] = v[base + ccol];
                        }
                    }
                    ChromaSubsampling::Yuv422 => {
                        let base = luma_row.min(h - 1) * frame.chroma_stride;
                        for ccol in 0..cw {
                            dst_row[ccol * 2] = u[base + ccol];
                            dst_row[ccol * 2 + 1] = v[base + ccol];
                        }
                    }
                    ChromaSubsampling::Yuv444 => {
                        let base = luma_row.min(h - 1) * frame.chroma_stride;
                        for ccol in 0..cw {
                            let sx = (ccol * 2).min(w - 1);
                            dst_row[ccol * 2] = u[base + sx];
                            dst_row[ccol * 2 + 1] = v[base + sx];
                        }
                    }
                }
            }
        }
        PixelPlanes::U16 { y, u, v } => {
            let depth = frame.bit_depth;
            for row in 0..h {
                let src = &y[row * frame.y_stride..row * frame.y_stride + w];
                let dst = &mut y_dst[row * w..(row + 1) * w];
                for col in 0..w {
                    dst[col] = sample_to_8bit(src[col], depth);
                }
            }
            for crow in 0..ch {
                let luma_row = crow * 2;
                let dst_row = &mut uv_dst[crow * cw * 2..(crow + 1) * cw * 2];
                match frame.subsampling {
                    ChromaSubsampling::Mono => dst_row.fill(128),
                    ChromaSubsampling::Yuv420 => {
                        let base = crow * frame.chroma_stride;
                        for ccol in 0..cw {
                            dst_row[ccol * 2] = sample_to_8bit(u[base + ccol], depth);
                            dst_row[ccol * 2 + 1] = sample_to_8bit(v[base + ccol], depth);
                        }
                    }
                    ChromaSubsampling::Yuv422 => {
                        let base = luma_row.min(h - 1) * frame.chroma_stride;
                        for ccol in 0..cw {
                            dst_row[ccol * 2] = sample_to_8bit(u[base + ccol], depth);
                            dst_row[ccol * 2 + 1] = sample_to_8bit(v[base + ccol], depth);
                        }
                    }
                    ChromaSubsampling::Yuv444 => {
                        let base = luma_row.min(h - 1) * frame.chroma_stride;
                        for ccol in 0..cw {
                            let sx = (ccol * 2).min(w - 1);
                            dst_row[ccol * 2] = sample_to_8bit(u[base + sx], depth);
                            dst_row[ccol * 2 + 1] = sample_to_8bit(v[base + sx], depth);
                        }
                    }
                }
            }
        }
    }

    Ok(required)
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
            planes: PixelPlanes::U8 {
                y: vec![y_val; (w * h) as usize],
                u: vec![u_val; (cw * ch) as usize],
                v: vec![v_val; (cw * ch) as usize],
            },
        }
    }

    #[test]
    fn converts_bt601_limited_black_and_white_accurately() {
        let black = solid_420_frame(4, 4, 16, 128, 128);
        let mut rgba = vec![0u8; black.rgba_byte_len().expect("rgba len")];
        yuv_to_rgba8888(&black, ColorMatrix::Bt601, ColorRange::Limited, &mut rgba)
            .expect("convert black");
        assert!(rgba.chunks_exact(4).all(|px| px == [0, 0, 0, 255]));

        let white = solid_420_frame(4, 4, 235, 128, 128);
        yuv_to_rgba8888(&white, ColorMatrix::Bt601, ColorRange::Limited, &mut rgba)
            .expect("convert white");
        assert!(rgba.chunks_exact(4).all(|px| px == [255, 255, 255, 255]));
    }

    #[test]
    fn clamps_out_of_range_yuv_values_without_overflow() {
        let extreme = solid_420_frame(2, 2, 255, 255, 255);
        let mut rgba = vec![0u8; extreme.rgba_byte_len().expect("rgba len")];
        yuv_to_rgba8888(&extreme, ColorMatrix::Bt709, ColorRange::Full, &mut rgba)
            .expect("convert extreme");
        assert_eq!(rgba.len(), 16);
        assert_eq!(rgba[3], 255);
    }

    #[test]
    fn converts_to_nv12() {
        let f = solid_420_frame(4, 4, 80, 90, 200);
        let mut nv12 = vec![0u8; f.nv12_byte_len().expect("nv12 len")];
        let written = yuv_to_nv12(&f, &mut nv12).expect("nv12");
        assert_eq!(written, 24);
        assert!(nv12[..16].iter().all(|&b| b == 80));
        assert!(nv12[16..].chunks_exact(2).all(|uv| uv == [90, 200]));
    }
}
