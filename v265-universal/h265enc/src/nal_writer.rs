use crate::bitstream::BitWriter;

/// Writes a 2-byte H.265 NAL unit header (`forbidden_zero_bit=0`, `layer_id=0`, `temporal_id_plus1=1`).
pub fn write_nal_header(nal_bytes: &mut Vec<u8>, nal_unit_type: u8) {
    let b0 = (nal_unit_type & 0x3F) << 1;
    let b1 = 0x01;
    nal_bytes.push(b0);
    nal_bytes.push(b1);
}

/// Inserts `0x03` emulation-prevention bytes into `rbsp` and wraps with a 4-byte Annex-B start code.
#[must_use]
pub fn wrap_annex_b_nal(nal_unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len().saturating_add(16));
    out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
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

/// Builds a compliant H.265 SPS RBSP payload with 16x16 CTBs, conformance crop, and `pcm_enabled_flag = 1`.
#[must_use]
pub fn build_sps_rbsp(
    display_width: u32,
    display_height: u32,
    coded_width: u32,
    coded_height: u32,
    level_idc: u8,
) -> Vec<u8> {
    let mut w = BitWriter::with_capacity(64);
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
    w.write_flag(false);
    w.write_flag(false);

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

/// Writes the `slice_segment_header` for an `IDR_W_RADL` I-slice and byte-aligns the writer.
pub fn write_idr_slice_header(w: &mut BitWriter) {
    w.write_flag(true);
    w.write_flag(false);
    w.write_ue(0);
    w.write_ue(2);
    w.write_se(0);
    w.write_rbsp_trailing_bits();
}
