use crate::bitstream::{BitWriter, CabacContext, CabacEncoder};
use crate::error::{H265EncError, Result};
use crate::nal_writer::{
    build_pps_rbsp, build_sps_rbsp, build_vps_rbsp, wrap_annex_b_nal, write_idr_slice_header,
};

const CTB_SIZE: usize = 16;
const INIT_SPLIT_CU_FLAG_I_0: u8 = 139;

/// Configuration for [`HevcEncoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncoderConfig {
    /// Active frame width (must be non-zero and even for 4:2:0 chroma).
    pub width: u32,
    /// Active frame height (must be non-zero and even for 4:2:0 chroma).
    pub height: u32,
    /// Emit VPS/SPS/PPS before every encoded IDR frame.
    pub repeat_parameter_sets: bool,
    /// Use full-range `[0..=255]` BT.601 conversion instead of studio-swing limited range.
    pub full_range: bool,
}

impl EncoderConfig {
    /// Validates encoder dimensions.
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            return Err(H265EncError::InvalidInput(
                "width and height must be non-zero".to_string(),
            ));
        }
        if (self.width & 1) != 0 || (self.height & 1) != 0 {
            return Err(H265EncError::InvalidInput(
                "width and height must be even for 4:2:0 encoding".to_string(),
            ));
        }
        if self.width > 8192 || self.height > 4320 {
            return Err(H265EncError::InvalidInput(
                "dimensions exceed 8K limit (8192x4320)".to_string(),
            ));
        }
        Ok(())
    }
}

/// Pure-Rust H.265 / HEVC Annex-B I-frame encoder (`I_PCM` intra lossless coding).
#[derive(Debug, Clone)]
pub struct HevcEncoder {
    config: EncoderConfig,
    coded_width: u32,
    coded_height: u32,
    level_idc: u8,
    frames_encoded: u64,
}

impl HevcEncoder {
    /// Creates and validates an encoder instance.
    pub fn new(config: EncoderConfig) -> Result<Self> {
        config.validate()?;
        let coded_width = align_up_16(config.width)?;
        let coded_height = align_up_16(config.height)?;
        let level_idc = select_level_idc(coded_width, coded_height);

        Ok(Self {
            config,
            coded_width,
            coded_height,
            level_idc,
            frames_encoded: 0,
        })
    }

    /// Returns the coded luma dimensions (padded up to 16x16 CTB boundaries).
    #[must_use]
    pub const fn coded_dimensions(&self) -> (u32, u32) {
        (self.coded_width, self.coded_height)
    }

    /// Encodes a tight RGBA8888 frame into an Annex-B H.265 byte stream (`VPS + SPS + PPS + IDR_W_RADL`).
    pub fn encode_rgba(&mut self, rgba: &[u8]) -> Result<Vec<u8>> {
        let w = usize::try_from(self.config.width)
            .map_err(|_| H265EncError::Overflow("width exceeds usize"))?;
        let h = usize::try_from(self.config.height)
            .map_err(|_| H265EncError::Overflow("height exceeds usize"))?;
        let expected = w
            .checked_mul(h)
            .and_then(|px| px.checked_mul(4))
            .ok_or(H265EncError::Overflow("RGBA byte count overflow"))?;
        if rgba.len() < expected {
            return Err(H265EncError::InvalidInput(format!(
                "RGBA buffer too small: need {expected} bytes, got {}",
                rgba.len()
            )));
        }

        let (y_plane, u_plane, v_plane) = rgba_to_padded_yuv420(
            rgba,
            w,
            h,
            self.coded_width as usize,
            self.coded_height as usize,
            self.config.full_range,
        );
        self.encode_padded_yuv420(&y_plane, &u_plane, &v_plane)
    }

    /// Encodes tight planar 8-bit YUV420 buffers into an Annex-B H.265 byte stream.
    pub fn encode_yuv420(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Result<Vec<u8>> {
        let w = usize::try_from(self.config.width)
            .map_err(|_| H265EncError::Overflow("width exceeds usize"))?;
        let h = usize::try_from(self.config.height)
            .map_err(|_| H265EncError::Overflow("height exceeds usize"))?;
        let cw = w / 2;
        let ch = h / 2;

        let expected_y = w.checked_mul(h).ok_or(H265EncError::Overflow("Y size overflow"))?;
        let expected_c = cw.checked_mul(ch).ok_or(H265EncError::Overflow("UV size overflow"))?;
        if y.len() < expected_y || u.len() < expected_c || v.len() < expected_c {
            return Err(H265EncError::InvalidInput(
                "input YUV420 planes smaller than configured dimensions".to_string(),
            ));
        }

        let coded_w = self.coded_width as usize;
        let coded_h = self.coded_height as usize;
        let padded_y = pad_plane_edge(y, w, h, coded_w, coded_h);
        let padded_u = pad_plane_edge(u, cw, ch, coded_w / 2, coded_h / 2);
        let padded_v = pad_plane_edge(v, cw, ch, coded_w / 2, coded_h / 2);
        self.encode_padded_yuv420(&padded_y, &padded_u, &padded_v)
    }

    fn encode_padded_yuv420(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Result<Vec<u8>> {
        let coded_w = self.coded_width as usize;
        let coded_h = self.coded_height as usize;
        let ctb_cols = coded_w / CTB_SIZE;
        let ctb_rows = coded_h / CTB_SIZE;
        let total_ctbs = ctb_cols
            .checked_mul(ctb_rows)
            .ok_or(H265EncError::Overflow("CTB count overflow"))?;

        let estimated_rbsp = 64 + total_ctbs * 392;
        let mut slice_writer = BitWriter::with_capacity(estimated_rbsp);
        write_idr_slice_header(&mut slice_writer);

        let mut cabac = CabacEncoder::new();
        let mut split_cu_ctx = CabacContext::from_init(INIT_SPLIT_CU_FLAG_I_0, 26);

        let chroma_w = coded_w / 2;
        let mut ctb_idx = 0usize;

        for ctb_row in 0..ctb_rows {
            let y0 = ctb_row * CTB_SIZE;
            let cy0 = ctb_row * (CTB_SIZE / 2);
            for ctb_col in 0..ctb_cols {
                let x0 = ctb_col * CTB_SIZE;
                let cx0 = ctb_col * (CTB_SIZE / 2);
                let is_last = ctb_idx + 1 == total_ctbs;

                cabac.encode_decision(0, &mut split_cu_ctx, &mut slice_writer);
                cabac.encode_terminate(1, &mut slice_writer);

                for dy in 0..CTB_SIZE {
                    let row_start = (y0 + dy) * coded_w + x0;
                    slice_writer.write_aligned_bytes(&y[row_start..row_start + CTB_SIZE]);
                }
                for dy in 0..(CTB_SIZE / 2) {
                    let row_start = (cy0 + dy) * chroma_w + cx0;
                    slice_writer.write_aligned_bytes(&u[row_start..row_start + (CTB_SIZE / 2)]);
                }
                for dy in 0..(CTB_SIZE / 2) {
                    let row_start = (cy0 + dy) * chroma_w + cx0;
                    slice_writer.write_aligned_bytes(&v[row_start..row_start + (CTB_SIZE / 2)]);
                }

                cabac.reinit_engine();
                cabac.encode_terminate(u8::from(is_last), &mut slice_writer);

                ctb_idx += 1;
            }
        }

        let slice_rbsp = slice_writer.into_bytes();
        let slice_nal = wrap_annex_b_nal(19, &slice_rbsp);

        let mut annex_b = Vec::with_capacity(slice_nal.len() + 128);
        if self.frames_encoded == 0 || self.config.repeat_parameter_sets {
            let vps_rbsp = build_vps_rbsp(self.level_idc);
            let sps_rbsp = build_sps_rbsp(
                self.config.width,
                self.config.height,
                self.coded_width,
                self.coded_height,
                self.level_idc,
            );
            let pps_rbsp = build_pps_rbsp();
            annex_b.extend_from_slice(&wrap_annex_b_nal(32, &vps_rbsp));
            annex_b.extend_from_slice(&wrap_annex_b_nal(33, &sps_rbsp));
            annex_b.extend_from_slice(&wrap_annex_b_nal(34, &pps_rbsp));
        }
        annex_b.extend_from_slice(&slice_nal);

        self.frames_encoded = self.frames_encoded.saturating_add(1);
        Ok(annex_b)
    }
}

fn align_up_16(dim: u32) -> Result<u32> {
    dim.checked_add(15)
        .map(|v| v & !15u32)
        .ok_or(H265EncError::Overflow("dimension alignment overflow"))
}

fn select_level_idc(coded_w: u32, coded_h: u32) -> u8 {
    let pixels = u64::from(coded_w) * u64::from(coded_h);
    if pixels <= 128_000 {
        63
    } else if pixels <= 983_040 {
        93
    } else if pixels <= 2_228_224 {
        120
    } else {
        153
    }
}

fn pad_plane_edge(src: &[u8], w: usize, h: usize, coded_w: usize, coded_h: usize) -> Vec<u8> {
    let mut dst = vec![0u8; coded_w * coded_h];
    for row in 0..coded_h {
        let sy = row.min(h - 1);
        let src_row = &src[sy * w..(sy + 1) * w];
        let dst_row = &mut dst[row * coded_w..(row + 1) * coded_w];
        dst_row[..w].copy_from_slice(src_row);
        if coded_w > w {
            let edge = src_row[w - 1];
            dst_row[w..coded_w].fill(edge);
        }
    }
    dst
}

#[inline]
fn rgb_to_yuv_bt601(r: u8, g: u8, b: u8, full_range: bool) -> (u8, u8, u8) {
    let r = i32::from(r);
    let g = i32::from(g);
    let b = i32::from(b);
    if full_range {
        let y = ((77 * r + 150 * g + 29 * b + 128) >> 8).clamp(0, 255) as u8;
        let u = (((-43 * r - 85 * g + 128 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
        let v = (((128 * r - 107 * g - 21 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
        (y, u, v)
    } else {
        let y = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16).clamp(16, 235) as u8;
        let u = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128).clamp(16, 240) as u8;
        let v = (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128).clamp(16, 240) as u8;
        (y, u, v)
    }
}

fn rgba_to_padded_yuv420(
    rgba: &[u8],
    w: usize,
    h: usize,
    coded_w: usize,
    coded_h: usize,
    full_range: bool,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let cw = w / 2;
    let ch = h / 2;
    let coded_cw = coded_w / 2;
    let coded_ch = coded_h / 2;

    let mut y_src = vec![0u8; w * h];
    let mut u_src = vec![128u8; cw * ch];
    let mut v_src = vec![128u8; cw * ch];

    for row in 0..h {
        let row_px = &rgba[row * w * 4..(row + 1) * w * 4];
        for col in 0..w {
            let p = col * 4;
            let (y, _, _) = rgb_to_yuv_bt601(row_px[p], row_px[p + 1], row_px[p + 2], full_range);
            y_src[row * w + col] = y;
        }
    }

    for crow in 0..ch {
        let r0 = crow * 2;
        let r1 = r0 + 1;
        for ccol in 0..cw {
            let c0 = ccol * 2;
            let c1 = c0 + 1;

            let p00 = (r0 * w + c0) * 4;
            let p01 = (r0 * w + c1) * 4;
            let p10 = (r1 * w + c0) * 4;
            let p11 = (r1 * w + c1) * 4;

            let avg_r = ((u16::from(rgba[p00])
                + u16::from(rgba[p01])
                + u16::from(rgba[p10])
                + u16::from(rgba[p11])
                + 2)
                / 4) as u8;
            let avg_g = ((u16::from(rgba[p00 + 1])
                + u16::from(rgba[p01 + 1])
                + u16::from(rgba[p10 + 1])
                + u16::from(rgba[p11 + 1])
                + 2)
                / 4) as u8;
            let avg_b = ((u16::from(rgba[p00 + 2])
                + u16::from(rgba[p01 + 2])
                + u16::from(rgba[p10 + 2])
                + u16::from(rgba[p11 + 2])
                + 2)
                / 4) as u8;

            let (_, u, v) = rgb_to_yuv_bt601(avg_r, avg_g, avg_b, full_range);
            u_src[crow * cw + ccol] = u;
            v_src[crow * cw + ccol] = v;
        }
    }

    (
        pad_plane_edge(&y_src, w, h, coded_w, coded_h),
        pad_plane_edge(&u_src, cw, ch, coded_cw, coded_ch),
        pad_plane_edge(&v_src, cw, ch, coded_cw, coded_ch),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use h265::{ColorMatrix, ColorRange, DecoderConfig, HevcDecoder, NalFraming, PixelPlanes};

    #[test]
    fn roundtrip_aligned_32x32_yuv420_exact() {
        let w = 32u32;
        let h = 32u32;
        let y_in: Vec<u8> = (0..(w * h) as usize).map(|i| ((i * 7 + 13) % 256) as u8).collect();
        let u_in: Vec<u8> = (0..((w / 2) * (h / 2)) as usize)
            .map(|i| ((i * 11 + 40) % 256) as u8)
            .collect();
        let v_in: Vec<u8> = (0..((w / 2) * (h / 2)) as usize)
            .map(|i| ((i * 17 + 90) % 256) as u8)
            .collect();

        let mut enc = HevcEncoder::new(EncoderConfig {
            width: w,
            height: h,
            repeat_parameter_sets: true,
            full_range: false,
        })
        .expect("create encoder");
        let stream = enc.encode_yuv420(&y_in, &u_in, &v_in).expect("encode yuv420");

        let mut dec = HevcDecoder::new(DecoderConfig::default()).expect("create decoder");
        dec.push_stream(&stream, NalFraming::AnnexB, 42_000)
            .expect("push stream");
        dec.flush().expect("flush");

        let out = dec.pop_frame().expect("decoded frame present");
        assert_eq!(out.width, w);
        assert_eq!(out.height, h);
        assert_eq!(out.pts, 42_000);
        match out.planes {
            PixelPlanes::U8 { y, u, v } => {
                assert_eq!(y, y_in);
                assert_eq!(u, u_in);
                assert_eq!(v, v_in);
            }
            PixelPlanes::U16 { .. } => panic!("expected 8-bit frame"),
        }
    }

    #[test]
    fn roundtrip_cropped_20x18_rgba() {
        let w = 20u32;
        let h = 18u32;
        let mut rgba_in = vec![0u8; (w * h * 4) as usize];
        for px in rgba_in.chunks_exact_mut(4) {
            px.copy_from_slice(&[200, 120, 60, 255]);
        }

        let mut enc = HevcEncoder::new(EncoderConfig {
            width: w,
            height: h,
            repeat_parameter_sets: true,
            full_range: false,
        })
        .expect("create encoder");
        assert_eq!(enc.coded_dimensions(), (32, 32));
        let stream = enc.encode_rgba(&rgba_in).expect("encode rgba");

        let mut dec = HevcDecoder::new(DecoderConfig {
            color_matrix: ColorMatrix::Bt601,
            color_range: ColorRange::Limited,
            ..DecoderConfig::default()
        })
        .expect("create decoder");
        dec.push_stream(&stream, NalFraming::AnnexB, 99)
            .expect("push stream");
        dec.flush().expect("flush");

        let mut rgba_out = vec![0u8; (w * h * 4) as usize];
        let info = dec
            .pop_rgba_frame(&mut rgba_out)
            .expect("pop rgba")
            .expect("frame available");
        assert_eq!(info, (w, h, 99));

        for (got, want) in rgba_out.iter().zip(rgba_in.iter()) {
            let diff = got.abs_diff(*want);
            assert!(diff <= 4, "channel diff too high: got={got}, want={want}");
        }
    }
}
