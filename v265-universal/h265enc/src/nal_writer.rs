use crate::bitstream::BitWriter;

/// Writes a 2-byte H.265 NAL unit header (`forbidden_zero_bit=0`, `layer_id=0`, `temporal_id_plus1=1`).
pub fn write_nal_header(nal_bytes: &mut Vec<u8>, nal_unit_type: u8) {
    let b0 = (nal_unit_type & 0x3F) << 1;
    let b1 = 0x01;
    nal_bytes.push(b0);
    nal_bytes.push(b1);
}

/// Inserts `0x03` emulation-prevention bytes into `rbsp` and returns raw NAL bytes starting at the 2-byte header.
#[must_use]
pub fn build_nal_bytes(nal_unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len().saturating_add(12));
    write_nal_header(&mut out, nal_unit_type);

    let mut zero_run: u8 = 0;
    for &byte in rbsp {
        if zero_run >= 2 && byte <= 0x03 {
            out.push(0x03);
            zero_run = 0;
        }
        out.push(byte);
        if byte == 0x00 {
            zero_run = zero_run.saturating_add(1);
        } else {
            zero_run = 0;
        }
    }
    out
}

/// Inserts `0x03` emulation-prevention bytes into `rbsp` and wraps with a 4-byte Annex-B start code.
#[must_use]
pub fn wrap_annex_b_nal(nal_unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
    let nal = build_nal_bytes(nal_unit_type, rbsp);
    let mut out = Vec::with_capacity(nal.len().saturating_add(4));
    out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
    out.extend_from_slice(&nal);
    out
}

/// Wraps an RBSP with emulation prevention and a 4-byte big-endian MP4/`hvcC` length prefix.
#[must_use]
pub fn wrap_length_prefixed_nal(nal_unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
    let nal = build_nal_bytes(nal_unit_type, rbsp);
    let len_be = (nal.len() as u32).to_be_bytes();
    let mut out = Vec::with_capacity(nal.len().saturating_add(4));
    out.extend_from_slice(&len_be);
    out.extend_from_slice(&nal);
    out
}

/// Builds a Prefix SEI RBSP (`payload_type = 137, 144, 5`) carrying HDR10 static metadata & RORN tag.
#[must_use]
pub fn build_hdr_prefix_sei_rbsp(max_cll: u16, max_fall: u16) -> Vec<u8> {
    let mut rbsp = Vec::with_capacity(64);

    // 1. Mastering Display Colour Volume (payloadType = 137, payloadSize = 24)
    rbsp.extend_from_slice(&[137, 24]);
    rbsp.extend_from_slice(&13250u16.to_be_bytes()); // Green x
    rbsp.extend_from_slice(&34500u16.to_be_bytes()); // Green y
    rbsp.extend_from_slice(&7500u16.to_be_bytes()); // Blue x
    rbsp.extend_from_slice(&3000u16.to_be_bytes()); // Blue y
    rbsp.extend_from_slice(&34000u16.to_be_bytes()); // Red x
    rbsp.extend_from_slice(&16000u16.to_be_bytes()); // Red y
    rbsp.extend_from_slice(&15635u16.to_be_bytes()); // White x (D65)
    rbsp.extend_from_slice(&16450u16.to_be_bytes()); // White y (D65)
    rbsp.extend_from_slice(&10_000_000u32.to_be_bytes()); // 1000 nits
    rbsp.extend_from_slice(&50u32.to_be_bytes()); // 0.005 nits

    // 2. Content Light Level Info (payloadType = 144, payloadSize = 4)
    rbsp.extend_from_slice(&[144, 4]);
    rbsp.extend_from_slice(&max_cll.to_be_bytes());
    rbsp.extend_from_slice(&max_fall.to_be_bytes());

    // 3. Unregistered User Data (payloadType = 5, 16-byte UUID + ASCII tag)
    let tag = b"v265-universal by RORN (Neeraj Ror)";
    rbsp.push(5);
    rbsp.push((16 + tag.len()) as u8);
    rbsp.extend_from_slice(b"V265RORNHEVC0001");
    rbsp.extend_from_slice(tag);

    rbsp.push(0x80); // rbsp_trailing_bits
    rbsp
}

/// Computes ITU-T H.265 Annex D.2.20 additive 32-bit `picture_checksum` over strided 8-bit YUV planes
/// and serializes a `decoded_picture_hash` SEI RBSP (`payloadType = 132`, `hash_type = 2`).
#[must_use]
pub fn build_picture_checksum_sei_rbsp(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    y_stride: usize,
    chroma_stride: usize,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    let sum_y = checksum_plane_u8(y, y_stride, width, height);
    let sum_u = checksum_plane_u8(u, chroma_stride, cw, ch);
    let sum_v = checksum_plane_u8(v, chroma_stride, cw, ch);

    let mut rbsp = Vec::with_capacity(16);
    rbsp.push(132); // payloadType = decoded_picture_hash
    rbsp.push(13); // 1 byte hash_type + 3 * 4 bytes checksum
    rbsp.push(2); // hash_type = Checksum
    rbsp.extend_from_slice(&sum_y.to_be_bytes());
    rbsp.extend_from_slice(&sum_u.to_be_bytes());
    rbsp.extend_from_slice(&sum_v.to_be_bytes());
    rbsp.push(0x80); // rbsp_trailing_bits
    rbsp
}

fn checksum_plane_u8(plane: &[u8], stride: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0u32;
    for row in 0..h {
        let base = row * stride;
        let line = &plane[base..base + w];
        for (col, &sample) in line.iter().enumerate() {
            let xor_mask = ((col & 0xFF) ^ (row & 0xFF) ^ (col >> 8) ^ (row >> 8)) as u32;
            sum = sum.wrapping_add(u32::from(sample) ^ xor_mask);
        }
    }
    sum
}

/// Builds an Access Unit Delimiter (`AUD_NUT = 35`) RBSP (`pic_type = 0` for I, `1` for P/I, `2` for B/P/I).
#[must_use]
pub const fn build_aud_rbsp(pic_type: u8) -> [u8; 1] {
    [((pic_type & 0x07) << 5) | 0x10]
}

/// Builds an Annex-B Access Unit Delimiter (`AUD_NUT = 35`) NAL unit.
#[must_use]
pub fn build_aud_annex_b_nal(pic_type: u8) -> Vec<u8> {
    wrap_annex_b_nal(35, &build_aud_rbsp(pic_type))
}

/// Builds an Annex-B End-of-Sequence (`EOS_NUT = 36`) NAL unit.
#[must_use]
pub fn build_eos_annex_b_nal() -> Vec<u8> {
    wrap_annex_b_nal(36, &[])
}

/// Builds an ISO/IEC 14496-15 `HEVCDecoderConfigurationRecord` (`hvcC` box bytes) with 4-byte sample lengths.
#[must_use]
pub fn build_hvcc_record(vps_nal: &[u8], sps_nal: &[u8], pps_nal: &[u8], level_idc: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(48 + vps_nal.len() + sps_nal.len() + pps_nal.len());
    out.push(1); // configurationVersion = 1
    out.push(0x01); // general_profile_space=0, tier=0, profile_idc=1 (Main)
    out.extend_from_slice(&0x4000_0000u32.to_be_bytes()); // profile compatibility
    out.extend_from_slice(&[0x90, 0x00, 0x00, 0x00, 0x00, 0x00]); // progressive + frame-only constraints
    out.push(level_idc);
    out.extend_from_slice(&[0xF0, 0x00]); // min_spatial_segmentation_idc = 0
    out.push(0xFC); // parallelismType = 0
    out.push(0xFD); // chromaFormat = 1 (4:2:0)
    out.push(0xF8); // bitDepthLumaMinus8 = 0
    out.push(0xF8); // bitDepthChromaMinus8 = 0
    out.extend_from_slice(&[0x00, 0x00]); // avgFrameRate = 0
    out.push(0x0F); // constantFrameRate=0, numTemporalLayers=1, temporalIdNested=1, lengthSizeMinusOne=3 (4 bytes)
    out.push(3); // numOfArrays = 3 (VPS, SPS, PPS)

    for (nal_type, nal) in [(32u8, vps_nal), (33u8, sps_nal), (34u8, pps_nal)] {
        out.push(0x80 | (nal_type & 0x3F)); // array_completeness = 1
        out.extend_from_slice(&1u16.to_be_bytes()); // numNalus = 1
        out.extend_from_slice(&(nal.len() as u16).to_be_bytes());
        out.extend_from_slice(nal);
    }

    out
}

/// Encodes `profile_tier_level(1, 0)` for Main Profile (`profile_idc = 1`) at `level_idc`.
pub fn write_profile_tier_level(w: &mut BitWriter, level_idc: u8) {
    w.write_bits(0, 2);
    w.write_flag(false);
    w.write_bits(1, 5);
    w.write_bits(0x4000_0000, 32);
    w.write_flag(true);
    w.write_flag(false);
    w.write_flag(false);
    w.write_flag(true);
    w.write_bits(0, 32);
    w.write_bits(0, 12);
    w.write_bits(u32::from(level_idc), 8);
}

/// Builds a compliant H.265 VPS RBSP payload (`vps_video_parameter_set_id = 0`).
#[must_use]
pub fn build_vps_rbsp(level_idc: u8) -> Vec<u8> {
    let mut w = BitWriter::with_capacity(32);
    w.write_bits(0, 4);
    w.write_flag(true);
    w.write_flag(true);
    w.write_bits(0, 6);
    w.write_bits(0, 3);
    w.write_flag(true);
    w.write_bits(0xFFFF, 16);
    write_profile_tier_level(&mut w, level_idc);
    w.write_flag(false);
    w.write_ue(0);
    w.write_ue(0);
    w.write_ue(0);
    w.write_bits(0, 6);
    w.write_ue(0);
    w.write_flag(false);
    w.write_flag(false);
    w.write_rbsp_trailing_bits();
    w.into_bytes()
}

/// Builds a compliant H.265 SPS RBSP payload with 16x16 CTBs, conformance crop, `I_PCM`, and BT.601 VUI.
#[must_use]
pub fn build_sps_rbsp(
    display_width: u32,
    display_height: u32,
    coded_width: u32,
    coded_height: u32,
    level_idc: u8,
    full_range: bool,
) -> Vec<u8> {
    let mut w = BitWriter::with_capacity(80);
    w.write_bits(0, 4);
    w.write_bits(0, 3);
    w.write_flag(true);
    write_profile_tier_level(&mut w, level_idc);
    w.write_ue(0);
    w.write_ue(1);
    w.write_ue(coded_width);
    w.write_ue(coded_height);

    let needs_crop = coded_width != display_width || coded_height != display_height;
    w.write_flag(needs_crop);
    if needs_crop {
        let right_crop = coded_width.saturating_sub(display_width) / 2;
        let bottom_crop = coded_height.saturating_sub(display_height) / 2;
        w.write_ue(0);
        w.write_ue(right_crop);
        w.write_ue(0);
        w.write_ue(bottom_crop);
    }

    w.write_ue(0);
    w.write_ue(0);
    w.write_ue(4);
    w.write_flag(false);
    w.write_ue(0);
    w.write_ue(0);
    w.write_ue(0);

    w.write_ue(0);
    w.write_ue(1);
    w.write_ue(0);
    w.write_ue(1);
    w.write_ue(0);
    w.write_ue(0);

    w.write_flag(false);
    w.write_flag(false);
    w.write_flag(false);

    w.write_flag(true);
    w.write_bits(7, 4);
    w.write_bits(7, 4);
    w.write_ue(1);
    w.write_ue(0);
    w.write_flag(true);

    w.write_ue(0);
    w.write_flag(false);
    w.write_flag(false);
    w.write_flag(false);

    // Emit Annex E VUI signaling BT.601 matrix_coeffs=6 and limited/full range.
    w.write_flag(true); // vui_parameters_present_flag
    w.write_flag(false); // aspect_ratio_info_present_flag
    w.write_flag(false); // overscan_info_present_flag
    w.write_flag(true); // video_signal_type_present_flag
    w.write_bits(5, 3); // video_format = Unspecified
    w.write_flag(full_range); // video_full_range_flag
    w.write_flag(true); // colour_description_present_flag
    w.write_bits(6, 8); // colour_primaries = 6 (SMPTE 170M / BT.601)
    w.write_bits(6, 8); // transfer_characteristics = 6 (BT.601)
    w.write_bits(6, 8); // matrix_coeffs = 6 (BT.601)
    w.write_flag(false); // chroma_loc_info_present_flag
    w.write_flag(false); // neutral_chroma_indication_flag
    w.write_flag(false); // field_seq_flag
    w.write_flag(false); // frame_field_info_present_flag
    w.write_flag(false); // default_display_window_flag
    w.write_flag(false); // vui_timing_info_present_flag
    w.write_flag(false); // bitstream_restriction_flag

    w.write_flag(false); // sps_extension_present_flag
    w.write_rbsp_trailing_bits();
    w.into_bytes()
}

/// Builds a compliant H.265 PPS RBSP payload matching the SPS configuration.
#[must_use]
pub fn build_pps_rbsp() -> Vec<u8> {
    let mut w = BitWriter::with_capacity(16);
    w.write_ue(0);
    w.write_ue(0);
    w.write_flag(false);
    w.write_flag(false);
    w.write_bits(0, 3);
    w.write_flag(false);
    w.write_flag(false);
    w.write_ue(0);
    w.write_ue(0);
    w.write_se(0);
    w.write_flag(false);
    w.write_flag(false);
    w.write_flag(false);
    w.write_se(0);
    w.write_se(0);
    w.write_flag(false);
    w.write_flag(false);
    w.write_flag(false);
    w.write_flag(false);
    w.write_flag(false);
    w.write_flag(false);
    w.write_flag(true);
    w.write_flag(true);
    w.write_flag(false);
    w.write_flag(true);
    w.write_flag(false);
    w.write_flag(false);
    w.write_ue(0);
    w.write_flag(false);
    w.write_flag(false);
    w.write_rbsp_trailing_bits();
    w.into_bytes()
}

/// Writes the `slice_segment_header` for an `IDR_W_RADL` (`nal_unit_type = 19`) I-slice and byte-aligns.
pub fn write_idr_slice_header(w: &mut BitWriter) {
    w.write_flag(true);
    w.write_flag(false);
    w.write_ue(0);
    w.write_ue(2);
    w.write_se(0);
    w.write_rbsp_trailing_bits();
}

/// Writes the `slice_segment_header` for a `TRAIL_R` (`nal_unit_type = 1`) I-slice with explicit
/// 8-bit `pic_order_cnt_lsb` and inline empty RPS (`short_term_ref_pic_set_sps_flag = 0`), then byte-aligns.
pub fn write_trail_i_slice_header(w: &mut BitWriter, pic_order_cnt_lsb: u32) {
    w.write_flag(true); // first_slice_segment_in_pic_flag = 1
    w.write_ue(0); // slice_pic_parameter_set_id = 0
    w.write_ue(2); // slice_type = I (2)
    w.write_bits(pic_order_cnt_lsb & 0xFF, 8); // slice_pic_order_cnt_lsb (log2_max_poc_lsb = 8)
    w.write_flag(false); // short_term_ref_pic_set_sps_flag = 0 (inline empty RPS)
    w.write_ue(0); // num_negative_pics = 0
    w.write_ue(0); // num_positive_pics = 0
    w.write_se(0); // slice_qp_delta = 0
    w.write_rbsp_trailing_bits();
}
