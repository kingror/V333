use crate::bitstream::{BitWriter, CabacContext, CabacEncoder};
use crate::error::{H265EncError, Result};
use crate::nal_writer::{
    build_aud_rbsp, build_eos_annex_b_nal, build_hdr_prefix_sei_rbsp, build_hvcc_record,
    build_nal_bytes, build_picture_checksum_sei_rbsp, build_pps_rbsp, build_sps_rbsp,
    build_vps_rbsp, wrap_annex_b_nal, wrap_length_prefixed_nal, write_idr_slice_header,
    write_trail_i_slice_header,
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
    /// Emit VPS/SPS/PPS before every encoded IDR frame in Annex-B output.
    pub repeat_parameter_sets: bool,
    /// Use full-range `[0..=255]` BT.601 conversion instead of studio-swing limited range.
    pub full_range: bool,
    /// Optional Prefix SEI HDR10 static metadata `(max_cll, max_fall)` in nits.
    pub hdr_sei_cll: Option<(u16, u16)>,
    /// Keyframe (`IDR_W_RADL`) cadence (`0` or `1` = all-IDR; `> 1` emits `IDR_W_RADL` then `TRAIL_R` frames with incrementing POC).
    pub keyframe_interval: u32,
}

impl EncoderConfig {
    /// Creates a standard all-IDR configuration with `repeat_parameter_sets = true`, limited range, and no HDR SEI.
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            repeat_parameter_sets: true,
            full_range: false,
            hdr_sei_cll: None,
            keyframe_interval: 1,
        }
    }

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

/// Pure-Rust H.265 / HEVC Annex-B & `hvcC` multi-frame I-slice (`IDR_W_RADL` / `TRAIL_R`) encoder (`I_PCM`).
#[derive(Debug, Clone)]
pub struct HevcEncoder {
    config: EncoderConfig,
    coded_width: u32,
    coded_height: u32,
    level_idc: u8,
    frames_encoded: u64,
    poc_since_idr: u32,
    emit_checksum_sei: bool,
    emit_aud: bool,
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
            poc_since_idr: 0,
            emit_checksum_sei: false,
            emit_aud: false,
        })
    }

    /// Enables or disables Suffix SEI (`payloadType = 132`) `decoded_picture_hash` checksum emission per frame.
    #[must_use]
    pub const fn with_checksum_sei(mut self, enabled: bool) -> Self {
        self.emit_checksum_sei = enabled;
        self
    }

    /// Sets Suffix SEI (`payloadType = 132`) `decoded_picture_hash` emission in place.
    pub fn set_checksum_sei(&mut self, enabled: bool) {
        self.emit_checksum_sei = enabled;
    }

    /// Enables or disables Access Unit Delimiter (`AUD_NUT = 35`) emission at the start of every frame.
    #[must_use]
    pub const fn with_aud(mut self, enabled: bool) -> Self {
        self.emit_aud = enabled;
        self
    }

    /// Sets Access Unit Delimiter (`AUD_NUT = 35`) emission in place.
    pub fn set_aud(&mut self, enabled: bool) {
        self.emit_aud = enabled;
    }

    /// Returns the coded luma dimensions (padded up to 16x16 CTB boundaries).
    #[must_use]
    pub const fn coded_dimensions(&self) -> (u32, u32) {
        (self.coded_width, self.coded_height)
    }

    /// Builds an ISO/IEC 14496-15 `HEVCDecoderConfigurationRecord` (`hvcC`) matching this encoder.
    #[must_use]
    pub fn build_hvcc_config(&self) -> Vec<u8> {
        let vps_nal = build_nal_bytes(32, &build_vps_rbsp(self.level_idc));
        let sps_nal = build_nal_bytes(
            33,
            &build_sps_rbsp(
                self.config.width,
                self.config.height,
                self.coded_width,
                self.coded_height,
                self.level_idc,
                self.config.full_range,
            ),
        );
        let pps_nal = build_nal_bytes(34, &build_pps_rbsp());
        build_hvcc_record(&vps_nal, &sps_nal, &pps_nal, self.level_idc)
    }

    /// Returns an Annex-B End-of-Sequence (`EOS_NUT = 36`) NAL unit to cleanly terminate elementary streams.
    #[must_use]
    pub fn finish_annex_b_eos(&self) -> Vec<u8> {
        build_eos_annex_b_nal()
    }

    /// Encodes a tight RGBA8888 frame into an Annex-B H.265 byte stream (`[AUD + VPS + SPS + PPS + SEI] + IDR_W_RADL / TRAIL_R`).
    pub fn encode_rgba(&mut self, rgba: &[u8]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.append_rgba_annex_b(rgba, &mut out)?;
        Ok(out)
    }

    /// Encodes a tight RGBA8888 frame into caller-reused Annex-B buffer `out` (clearing previous contents first).
    pub fn encode_rgba_into(&mut self, rgba: &[u8], out: &mut Vec<u8>) -> Result<usize> {
        out.clear();
        self.append_rgba_annex_b(rgba, out)
    }

    /// Encodes and appends a tight RGBA8888 Annex-B frame onto `out`, returning the byte count written.
    pub fn append_rgba_annex_b(&mut self, rgba: &[u8], out: &mut Vec<u8>) -> Result<usize> {
        let (nal_type, poc_lsb) = self.next_nal_type_and_poc();
        let (slice_rbsp, checksum_sei) = self.encode_rgba_slice_rbsp(rgba, nal_type, poc_lsb)?;
        let before = out.len();
        self.append_annex_b_into(nal_type, &slice_rbsp, checksum_sei.as_deref(), out);
        Ok(out.len() - before)
    }

    /// Encodes a slice of tight RGBA8888 frames into one continuous Annex-B H.265 elementary stream.
    pub fn encode_rgba_sequence(&mut self, frames: &[&[u8]]) -> Result<Vec<u8>> {
        if frames.is_empty() {
            return Err(H265EncError::InvalidInput(
                "frames sequence must not be empty".to_string(),
            ));
        }
        let mut out = Vec::new();
        for frame in frames {
            self.append_rgba_annex_b(frame, &mut out)?;
        }
        Ok(out)
    }

    /// Encodes a tight RGBA8888 frame into a 4-byte length-prefixed sample (`IDR_W_RADL` or `TRAIL_R`) for MP4/`hvcC`.
    pub fn encode_rgba_length_prefixed(&mut self, rgba: &[u8]) -> Result<Vec<u8>> {
        let (nal_type, poc_lsb) = self.next_nal_type_and_poc();
        let (slice_rbsp, checksum_sei) = self.encode_rgba_slice_rbsp(rgba, nal_type, poc_lsb)?;
        let mut sample = Vec::new();
        if self.emit_aud {
            sample.extend_from_slice(&wrap_length_prefixed_nal(35, &build_aud_rbsp(0)));
        }
        if let Some((max_cll, max_fall)) = self.config.hdr_sei_cll {
            if self.frames_encoded == 0 || (nal_type == 19 && self.config.repeat_parameter_sets) {
                let sei_rbsp = build_hdr_prefix_sei_rbsp(max_cll, max_fall);
                sample.extend_from_slice(&wrap_length_prefixed_nal(39, &sei_rbsp));
            }
        }
        sample.extend_from_slice(&wrap_length_prefixed_nal(nal_type, &slice_rbsp));
        if let Some(ref sei_rbsp) = checksum_sei {
            sample.extend_from_slice(&wrap_length_prefixed_nal(40, sei_rbsp));
        }
        self.advance_frame_counters(nal_type == 19);
        Ok(sample)
    }

    /// Encodes tight planar 8-bit YUV420 buffers into an Annex-B H.265 byte stream.
    pub fn encode_yuv420(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Result<Vec<u8>> {
        let (nal_type, poc_lsb) = self.next_nal_type_and_poc();
        let (slice_rbsp, checksum_sei) = self.encode_yuv420_slice_rbsp(y, u, v, nal_type, poc_lsb)?;
        let mut out = Vec::new();
        self.append_annex_b_into(nal_type, &slice_rbsp, checksum_sei.as_deref(), &mut out);
        Ok(out)
    }

    fn next_nal_type_and_poc(&self) -> (u8, u32) {
        let interval = u64::from(self.config.keyframe_interval.max(1));
        if interval <= 1 || self.frames_encoded % interval == 0 {
            (19, 0) // IDR_W_RADL
        } else {
            (1, self.poc_since_idr.wrapping_add(1) & 0xFF) // TRAIL_R
        }
    }

    fn advance_frame_counters(&mut self, was_idr: bool) {
        self.frames_encoded = self.frames_encoded.saturating_add(1);
        if was_idr {
            self.poc_since_idr = 0;
        } else {
            self.poc_since_idr = self.poc_since_idr.wrapping_add(1);
        }
    }

    fn encode_rgba_slice_rbsp(
        &self,
        rgba: &[u8],
        nal_type: u8,
        poc_lsb: u32,
    ) -> Result<(Vec<u8>, Option<Vec<u8>>)> {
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

        let coded_w = self.coded_width as usize;
        let coded_h = self.coded_height as usize;
        let (y_plane, u_plane, v_plane) =
            rgba_to_padded_yuv420(rgba, w, h, coded_w, coded_h, self.config.full_range);
        let checksum_sei = if self.emit_checksum_sei {
            Some(build_picture_checksum_sei_rbsp(
                &y_plane,
                &u_plane,
                &v_plane,
                coded_w,
                coded_w / 2,
                w,
                h,
            ))
        } else {
            None
        };
        let slice_rbsp =
            self.encode_padded_yuv420_rbsp(&y_plane, &u_plane, &v_plane, nal_type, poc_lsb)?;
        Ok((slice_rbsp, checksum_sei))
    }

    fn encode_yuv420_slice_rbsp(
        &self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        nal_type: u8,
        poc_lsb: u32,
    ) -> Result<(Vec<u8>, Option<Vec<u8>>)> {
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

        let checksum_sei = if self.emit_checksum_sei {
            Some(build_picture_checksum_sei_rbsp(y, u, v, w, cw, w, h))
        } else {
            None
        };

        let coded_w = self.coded_width as usize;
        let coded_h = self.coded_height as usize;
        let padded_y = pad_plane_edge(y, w, h, coded_w, coded_h);
        let padded_u = pad_plane_edge(u, cw, ch, coded_w / 2, coded_h / 2);
        let padded_v = pad_plane_edge(v, cw, ch, coded_w / 2, coded_h / 2);
        let slice_rbsp =
            self.encode_padded_yuv420_rbsp(&padded_y, &padded_u, &padded_v, nal_type, poc_lsb)?;
        Ok((slice_rbsp, checksum_sei))
    }

    fn encode_padded_yuv420_rbsp(
        &self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        nal_type: u8,
        poc_lsb: u32,
    ) -> Result<Vec<u8>> {
        let coded_w = self.coded_width as usize;
        let coded_h = self.coded_height as usize;
        let ctb_cols = coded_w / CTB_SIZE;
        let ctb_rows = coded_h / CTB_SIZE;
        let total_ctbs = ctb_cols
            .checked_mul(ctb_rows)
            .ok_or(H265EncError::Overflow("CTB count overflow"))?;

        let estimated_rbsp = 64 + total_ctbs * 392;
        let mut slice_writer = BitWriter::with_capacity(estimated_rbsp);
        if nal_type == 19 {
            write_idr_slice_header(&mut slice_writer);
        } else {
            write_trail_i_slice_header(&mut slice_writer, poc_lsb);
        }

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

        Ok(slice_writer.into_bytes())
    }

    fn append_annex_b_into(
        &mut self,
        nal_type: u8,
        slice_rbsp: &[u8],
        checksum_sei_rbsp: Option<&[u8]>,
        annex_b: &mut Vec<u8>,
    ) {
        let is_idr = nal_type == 19;
        let slice_nal = wrap_annex_b_nal(nal_type, slice_rbsp);
        annex_b.reserve(slice_nal.len() + 256);
        if self.emit_aud {
            annex_b.extend_from_slice(&wrap_annex_b_nal(35, &build_aud_rbsp(0)));
        }
        if self.frames_encoded == 0 || (is_idr && self.config.repeat_parameter_sets) {
            let vps_rbsp = build_vps_rbsp(self.level_idc);
            let sps_rbsp = build_sps_rbsp(
                self.config.width,
                self.config.height,
                self.coded_width,
                self.coded_height,
                self.level_idc,
                self.config.full_range,
            );
            let pps_rbsp = build_pps_rbsp();
            annex_b.extend_from_slice(&wrap_annex_b_nal(32, &vps_rbsp));
            annex_b.extend_from_slice(&wrap_annex_b_nal(33, &sps_rbsp));
            annex_b.extend_from_slice(&wrap_annex_b_nal(34, &pps_rbsp));
        }
        if let Some((max_cll, max_fall)) = self.config.hdr_sei_cll {
            if self.frames_encoded == 0 || (is_idr && self.config.repeat_parameter_sets) {
                let sei_rbsp = build_hdr_prefix_sei_rbsp(max_cll, max_fall);
                annex_b.extend_from_slice(&wrap_annex_b_nal(39, &sei_rbsp));
            }
        }
        annex_b.extend_from_slice(&slice_nal);
        if let Some(sei_rbsp) = checksum_sei_rbsp {
            annex_b.extend_from_slice(&wrap_annex_b_nal(40, sei_rbsp));
        }
        self.advance_frame_counters(is_idr);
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
    use crate::nal_writer::wrap_annex_b_nal;
    use crate::pattern::generate_color_bars_rgba;
    use h265::{
        decode_annex_b_to_rgba, scale_video_frame_to_yuv420_u8, CabacContext as DecCabacContext,
        CabacDecoder, ColorMatrix, ColorRange, DecoderConfig, ErrorResilience, HevcDecoder,
        OutputFormat, OutputSurface, PixelPlanes,
    };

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
            hdr_sei_cll: None,
            keyframe_interval: 1,
        })
        .expect("create encoder");
        let stream = enc.encode_yuv420(&y_in, &u_in, &v_in).expect("encode yuv420");

        let mut dec = HevcDecoder::new(DecoderConfig::default()).expect("create decoder");
        for chunk in stream.chunks(64) {
            dec.push_annex_b_chunk(chunk, 42_000).expect("chunk");
        }
        dec.flush().expect("flush");

        assert_eq!(dec.color_conversion(), (ColorMatrix::Bt601, ColorRange::Limited));
        let out = dec.pop_frame().expect("decoded frame present");
        assert_eq!(out.width, w);
        assert_eq!(out.height, h);
        match &out.planes {
            PixelPlanes::U8 { y, u, v } => {
                assert_eq!(*y, y_in);
                assert_eq!(*u, u_in);
                assert_eq!(*v, v_in);
            }
            PixelPlanes::U16 { .. } => panic!("expected 8-bit frame"),
        }
        dec.recycle_frame(out);
        assert_eq!(dec.pooled_frame_count(), 1);
    }

    #[test]
    fn cabac_decoder_interoperates_bit_exact_with_h265enc_ipcm_ctbs() {
        let y_in = vec![91u8; 32 * 16]; // 2 CTBs horizontally
        let u_in = vec![110u8; 16 * 8];
        let v_in = vec![145u8; 16 * 8];
        let enc = HevcEncoder::new(EncoderConfig::new(32, 16)).expect("enc");
        let rbsp = enc
            .encode_padded_yuv420_rbsp(&y_in, &u_in, &v_in, 19, 0)
            .expect("rbsp");

        // Header bytes for IDR_W_RADL I-slice:
        // first=1, no_out=0, pps=ue(0)='1', type=ue(2)='011', qp=se(0)='1', rbsp_stop='1' -> 8 bits exact (1 byte).
        let mut cabac_dec = CabacDecoder::new(&rbsp[1..]).expect("cabac init");
        let mut ctx = DecCabacContext::from_init(INIT_SPLIT_CU_FLAG_I_0, 26);

        // CTB 0
        assert_eq!(cabac_dec.decode_decision(&mut ctx).unwrap(), 0);
        assert_eq!(cabac_dec.decode_terminate().unwrap(), 1);
        let pcm0 = cabac_dec.read_pcm_bytes_and_reinit(384).unwrap();
        assert!(pcm0[..256].iter().all(|&b| b == 91));
        assert!(pcm0[256..320].iter().all(|&b| b == 110));
        assert!(pcm0[320..384].iter().all(|&b| b == 145));
        cabac_dec.reinit().unwrap();
        assert_eq!(cabac_dec.decode_terminate().unwrap(), 0);

        // CTB 1 (last CTB)
        assert_eq!(cabac_dec.decode_decision(&mut ctx).unwrap(), 0);
        assert_eq!(cabac_dec.decode_terminate().unwrap(), 1);
        let pcm1 = cabac_dec.read_pcm_bytes_and_reinit(384).unwrap();
        assert_eq!(pcm1.len(), 384);
        cabac_dec.reinit().unwrap();
        assert_eq!(cabac_dec.decode_terminate().unwrap(), 1);
    }

    #[test]
    fn roundtrip_multiframe_gop_with_trail_r_and_output_surface() {
        let mut cfg = EncoderConfig::new(32, 16);
        cfg.keyframe_interval = 3;
        let mut enc = HevcEncoder::new(cfg).expect("enc");

        let mut dec = HevcDecoder::new(DecoderConfig::default()).expect("dec");
        for idx in 0..5u32 {
            let rgba = generate_color_bars_rgba(32, 16, idx).expect("bars");
            let packet = enc.encode_rgba(&rgba).expect("encode gop frame");
            dec.push_annex_b_chunk(&packet, i64::from(idx) * 33_333)
                .expect("push gop packet");
        }
        dec.flush().expect("flush gop");

        let mut surface = OutputSurface::new();
        let mut pocs = Vec::new();
        while dec
            .pop_into_surface(OutputFormat::Rgba8888, None, &mut surface)
            .expect("pop surface")
        {
            assert_eq!((surface.width, surface.height), (32, 16));
            assert_eq!(surface.active_bytes().len(), 32 * 16 * 4);
            pocs.push(surface.poc);
        }
        assert_eq!(pocs, vec![0, 1, 2, 0, 1]);
    }

    #[test]
    fn roundtrip_cropped_non_multiple_of_16_with_hdr_sei_and_scaler() {
        let w = 38u32;
        let h = 22u32;
        let rgba_in = generate_color_bars_rgba(w, h, 2).expect("pattern");

        let mut enc = HevcEncoder::new(EncoderConfig {
            width: w,
            height: h,
            repeat_parameter_sets: true,
            full_range: true,
            hdr_sei_cll: Some((1200, 450)),
            keyframe_interval: 1,
        })
        .expect("enc");
        let stream = enc.encode_rgba(&rgba_in).expect("encode cropped hdr");

        let mut dec = HevcDecoder::new(DecoderConfig::default()).expect("dec");
        dec.push_auto(&stream, 9001).expect("auto push");
        dec.flush().expect("flush");

        let stats = dec.stats();
        assert_eq!((stats.active_width, stats.active_height), (38, 22));
        assert!(stats.sei_count >= 3);
        let hdr = stats.hdr_metadata.expect("hdr metadata parsed");
        assert_eq!(hdr.content_light_level.unwrap().max_content_light_level, 1200);

        let frame = dec.pop_frame().expect("frame");
        assert!(frame.is_hdr);
        assert_eq!(frame.pts, 9001);

        let scaled = scale_video_frame_to_yuv420_u8(&frame, 64, 48).expect("scale");
        assert_eq!((scaled.width, scaled.height), (64, 48));
    }

    #[test]
    fn roundtrip_hvcc_and_length_prefixed_pattern() {
        let w = 24u32;
        let h = 20u32;
        let rgba_in = generate_color_bars_rgba(w, h, 0).expect("pattern");

        let mut enc = HevcEncoder::new(EncoderConfig {
            width: w,
            height: h,
            repeat_parameter_sets: false,
            full_range: true,
            hdr_sei_cll: None,
            keyframe_interval: 1,
        })
        .expect("create encoder");

        let hvcc = enc.build_hvcc_config();
        let sample = enc.encode_rgba_length_prefixed(&rgba_in).expect("encode hvcc sample");

        let mut dec = HevcDecoder::new(DecoderConfig::default()).expect("create decoder");
        let parsed_hvcc = dec.push_hvcc_config(&hvcc).expect("push hvcc");
        assert_eq!(parsed_hvcc.length_size, 4);

        dec.push_length_prefixed_sample(&sample, None, 777)
            .expect("push sample");
        dec.flush().expect("flush");

        assert_eq!(dec.color_conversion(), (ColorMatrix::Bt601, ColorRange::Full));
        let (dw, dh, dpts, rgba_out) = dec
            .pop_rgba_vec()
            .expect("pop rgba")
            .expect("frame ready");
        assert_eq!((dw, dh, dpts), (w, h, 777));
        assert_eq!(rgba_out.len(), rgba_in.len());
    }

    #[test]
    fn wait_for_irap_drops_orphan_trailing_nal_then_decodes_idr() {
        let mut enc = HevcEncoder::new(EncoderConfig::new(32, 16)).expect("enc");
        let rgba = generate_color_bars_rgba(32, 16, 0).expect("bars");
        let idr_stream = enc.encode_rgba(&rgba).expect("encode");

        let orphan_trail = wrap_annex_b_nal(1, &[0x80, 0xFF, 0x11]);
        let mut combined = orphan_trail;
        combined.extend_from_slice(&idr_stream);

        let mut cfg = DecoderConfig::default();
        cfg.error_resilience = ErrorResilience::WaitForIrap;
        let mut dec = HevcDecoder::new(cfg).expect("dec");
        dec.push_annex_b_chunk(&combined, 55).expect("resilient push");
        dec.flush().expect("flush");

        let stats = dec.stats();
        assert_eq!(stats.frames_dropped, 1);
        assert_eq!(stats.frames_decoded, 1);
        let frame = dec.pop_frame().expect("idr decoded after orphan drop");
        assert_eq!(frame.pts, 55);
    }

    #[test]
    fn one_shot_helper_decodes_multiframe_annex_b() {
        let mut enc = HevcEncoder::new(EncoderConfig {
            width: 32,
            height: 16,
            repeat_parameter_sets: false,
            full_range: false,
            hdr_sei_cll: None,
            keyframe_interval: 1,
        })
        .expect("enc");
        let f0 = generate_color_bars_rgba(32, 16, 0).expect("bars0");
        let f1 = generate_color_bars_rgba(32, 16, 1).expect("bars1");
        let f2 = generate_color_bars_rgba(32, 16, 2).expect("bars2");
        let stream = enc
            .encode_rgba_sequence(&[&f0, &f1, &f2])
            .expect("sequence");
        let decoded = decode_annex_b_to_rgba(&stream).expect("decode all");
        assert_eq!(decoded.len(), 3);
        assert_eq!((decoded[0].0, decoded[0].1), (32, 16));
    }

    #[test]
    fn roundtrip_suffix_picture_checksum_sei_matches_decoded_frame() {
        let mut enc = HevcEncoder::new(EncoderConfig::new(26, 18))
            .expect("enc")
            .with_checksum_sei(true);
        let rgba = generate_color_bars_rgba(26, 18, 3).expect("bars");
        let mut stream = enc.encode_rgba(&rgba).expect("encode with checksum");
        stream.extend_from_slice(&enc.finish_annex_b_eos());

        let mut dec = HevcDecoder::new(DecoderConfig::default()).expect("dec");
        dec.push_auto(&stream, 1234).expect("push");
        dec.flush().expect("flush");

        assert!(dec.eos_reached());
        let frame = dec.pop_frame().expect("decoded frame");
        assert_eq!(dec.verify_latest_checksum(&frame), Ok(Some(true)));
    }
}
