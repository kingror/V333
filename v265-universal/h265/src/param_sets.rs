use crate::error::{H265Error, Result};
use crate::frame::ChromaSubsampling;

/// Decoded H.265 `profile_tier_level` metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileTierLevel {
    pub general_profile_space: u8,
    pub general_tier_flag: bool,
    pub general_profile_idc: u8,
    pub general_level_idc: u8,
}

/// Decoded Video Parameter Set (VPS) metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VpsInfo {
    pub vps_id: u8,
    pub max_layers: u8,
    pub max_sub_layers: u8,
    pub profile_tier_level: ProfileTierLevel,
}

/// Decoded Sequence Parameter Set (SPS) metadata including active display dimensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpsInfo {
    pub sps_id: u8,
    pub vps_id: u8,
    pub max_sub_layers: u8,
    pub profile_tier_level: ProfileTierLevel,
    pub chroma_subsampling: ChromaSubsampling,
    pub coded_width: u32,
    pub coded_height: u32,
    pub display_width: u32,
    pub display_height: u32,
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    pub log2_max_pic_order_cnt_lsb: u8,
}

/// Decoded Picture Parameter Set (PPS) metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PpsInfo {
    pub pps_id: u8,
    pub sps_id: u8,
    pub dependent_slice_segments_enabled: bool,
    pub output_flag_present: bool,
    pub num_extra_slice_header_bits: u8,
    pub init_qp: i32,
}

/// MSB-first bit reader supporting unsigned and signed Exp-Golomb decoding.
struct BitReader<'a> {
    data: &'a [u8],
    bit_offset: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_offset: 0,
        }
    }

    fn read_bit(&mut self) -> Result<u8> {
        let total_bits = self.data.len().saturating_mul(8);
        if self.bit_offset >= total_bits {
            return Err(H265Error::UnexpectedEof("reading bit from parameter set"));
        }
        let byte_idx = self.bit_offset / 8;
        let bit_in_byte = 7 - (self.bit_offset % 8);
        self.bit_offset += 1;
        Ok((self.data[byte_idx] >> bit_in_byte) & 0x01)
    }

    fn read_bits(&mut self, count: u8) -> Result<u32> {
        if count > 32 {
            return Err(H265Error::InvalidParameterSet(
                "cannot read more than 32 bits into u32".to_string(),
            ));
        }
        let mut acc = 0u32;
        for _ in 0..count {
            acc = (acc << 1) | u32::from(self.read_bit()?);
        }
        Ok(acc)
    }

    fn read_flag(&mut self) -> Result<bool> {
        Ok(self.read_bit()? != 0)
    }

    fn skip_bits(&mut self, count: usize) -> Result<()> {
        let new_offset = self
            .bit_offset
            .checked_add(count)
            .ok_or_else(|| H265Error::InvalidParameterSet("bit offset overflow".to_string()))?;
        let total_bits = self.data.len().saturating_mul(8);
        if new_offset > total_bits {
            return Err(H265Error::UnexpectedEof("skipping bits in parameter set"));
        }
        self.bit_offset = new_offset;
        Ok(())
    }

    fn read_ue(&mut self) -> Result<u32> {
        let mut leading_zeros: u32 = 0;
        while self.read_bit()? == 0 {
            leading_zeros += 1;
            if leading_zeros > 31 {
                return Err(H265Error::InvalidParameterSet(
                    "Exp-Golomb ue(v) exceeded 31 leading zeros".to_string(),
                ));
            }
        }
        if leading_zeros == 0 {
            return Ok(0);
        }
        let suffix = self.read_bits(leading_zeros as u8)?;
        let base = 1u32
            .checked_shl(leading_zeros)
            .and_then(|v| v.checked_sub(1))
            .ok_or_else(|| H265Error::InvalidParameterSet("ue(v) overflow".to_string()))?;
        base.checked_add(suffix)
            .ok_or_else(|| H265Error::InvalidParameterSet("ue(v) value overflow".to_string()))
    }

    fn read_se(&mut self) -> Result<i32> {
        let code_num = self.read_ue()?;
        if code_num == 0 {
            return Ok(0);
        }
        let magnitude = i64::from(code_num.div_ceil(2));
        let signed = if (code_num & 1) == 1 {
            magnitude
        } else {
            -magnitude
        };
        i32::try_from(signed)
            .map_err(|_| H265Error::InvalidParameterSet("se(v) out of i32 range".to_string()))
    }
}

fn parse_profile_tier_level(
    reader: &mut BitReader<'_>,
    profile_present_flag: bool,
    max_sub_layers_minus1: u8,
) -> Result<ProfileTierLevel> {
    let mut ptl = ProfileTierLevel {
        general_profile_space: 0,
        general_tier_flag: false,
        general_profile_idc: 0,
        general_level_idc: 0,
    };

    if profile_present_flag {
        ptl.general_profile_space = reader.read_bits(2)? as u8;
        ptl.general_tier_flag = reader.read_flag()?;
        ptl.general_profile_idc = reader.read_bits(5)? as u8;
        reader.skip_bits(32 + 4 + 44)?;
    }

    ptl.general_level_idc = reader.read_bits(8)? as u8;

    let mut sub_layer_profile_present = [false; 8];
    let mut sub_layer_level_present = [false; 8];
    if usize::from(max_sub_layers_minus1) > 7 {
        return Err(H265Error::InvalidParameterSet(
            "max_sub_layers_minus1 exceeds 6".to_string(),
        ));
    }

    for i in 0..usize::from(max_sub_layers_minus1) {
        sub_layer_profile_present[i] = reader.read_flag()?;
        sub_layer_level_present[i] = reader.read_flag()?;
    }
    if max_sub_layers_minus1 > 0 {
        for _ in max_sub_layers_minus1..8 {
            reader.skip_bits(2)?;
        }
    }
    for i in 0..usize::from(max_sub_layers_minus1) {
        if sub_layer_profile_present[i] {
            reader.skip_bits(88)?;
        }
        if sub_layer_level_present[i] {
            reader.skip_bits(8)?;
        }
    }

    Ok(ptl)
}

/// Parses an H.265 VPS RBSP payload (after the 2-byte NAL header and emulation removal).
pub fn parse_vps(rbsp: &[u8]) -> Result<VpsInfo> {
    let mut r = BitReader::new(rbsp);
    let vps_id = r.read_bits(4)? as u8;
    let _base_layer_internal = r.read_flag()?;
    let _base_layer_available = r.read_flag()?;
    let max_layers_minus1 = r.read_bits(6)? as u8;
    let max_sub_layers_minus1 = r.read_bits(3)? as u8;
    let _temporal_id_nesting = r.read_flag()?;
    let reserved = r.read_bits(16)?;
    if reserved != 0xFFFF {
        return Err(H265Error::InvalidParameterSet(
            "vps_reserved_0xffff_16bits must be 0xFFFF".to_string(),
        ));
    }
    let ptl = parse_profile_tier_level(&mut r, true, max_sub_layers_minus1)?;
    Ok(VpsInfo {
        vps_id,
        max_layers: max_layers_minus1.saturating_add(1),
        max_sub_layers: max_sub_layers_minus1.saturating_add(1),
        profile_tier_level: ptl,
    })
}

/// Parses an H.265 SPS RBSP payload (after the 2-byte NAL header and emulation removal).
pub fn parse_sps(rbsp: &[u8]) -> Result<SpsInfo> {
    let mut r = BitReader::new(rbsp);
    let vps_id = r.read_bits(4)? as u8;
    let max_sub_layers_minus1 = r.read_bits(3)? as u8;
    if max_sub_layers_minus1 > 6 {
        return Err(H265Error::InvalidParameterSet(
            "sps_max_sub_layers_minus1 must be <= 6".to_string(),
        ));
    }
    let _temporal_id_nesting = r.read_flag()?;
    let ptl = parse_profile_tier_level(&mut r, true, max_sub_layers_minus1)?;

    let sps_id_raw = r.read_ue()?;
    let sps_id = u8::try_from(sps_id_raw)
        .ok()
        .filter(|&v| v <= 15)
        .ok_or_else(|| H265Error::InvalidParameterSet("sps_seq_parameter_set_id > 15".to_string()))?;

    let chroma_format_idc = r.read_ue()?;
    let mut separate_colour_plane_flag = false;
    if chroma_format_idc == 3 {
        separate_colour_plane_flag = r.read_flag()?;
    }

    let chroma_subsampling = match (chroma_format_idc, separate_colour_plane_flag) {
        (0, _) | (3, true) => ChromaSubsampling::Mono,
        (1, false) => ChromaSubsampling::Yuv420,
        (2, false) => ChromaSubsampling::Yuv422,
        (3, false) => ChromaSubsampling::Yuv444,
        _ => {
            return Err(H265Error::InvalidParameterSet(format!(
                "invalid chroma_format_idc {chroma_format_idc}"
            )));
        }
    };

    let coded_width = r.read_ue()?;
    let coded_height = r.read_ue()?;
    if coded_width == 0 || coded_height == 0 {
        return Err(H265Error::InvalidParameterSet(
            "SPS picture dimensions must be non-zero".to_string(),
        ));
    }

    let (sub_width_c, sub_height_c) = match chroma_subsampling {
        ChromaSubsampling::Mono | ChromaSubsampling::Yuv444 => (1u32, 1u32),
        ChromaSubsampling::Yuv420 => (2u32, 2u32),
        ChromaSubsampling::Yuv422 => (2u32, 1u32),
    };

    let conformance_window_flag = r.read_flag()?;
    let (crop_left, crop_right, crop_top, crop_bottom) = if conformance_window_flag {
        (r.read_ue()?, r.read_ue()?, r.read_ue()?, r.read_ue()?)
    } else {
        (0, 0, 0, 0)
    };

    let horiz_crop = crop_left
        .checked_add(crop_right)
        .and_then(|v| v.checked_mul(sub_width_c))
        .ok_or_else(|| H265Error::InvalidParameterSet("horizontal crop overflow".to_string()))?;
    let vert_crop = crop_top
        .checked_add(crop_bottom)
        .and_then(|v| v.checked_mul(sub_height_c))
        .ok_or_else(|| H265Error::InvalidParameterSet("vertical crop overflow".to_string()))?;

    let display_width = coded_width.checked_sub(horiz_crop).ok_or_else(|| {
        H265Error::InvalidParameterSet("conformance horizontal crop exceeds coded width".to_string())
    })?;
    let display_height = coded_height.checked_sub(vert_crop).ok_or_else(|| {
        H265Error::InvalidParameterSet("conformance vertical crop exceeds coded height".to_string())
    })?;
    if display_width == 0 || display_height == 0 {
        return Err(H265Error::InvalidParameterSet(
            "cropped display dimensions must be non-zero".to_string(),
        ));
    }

    let bit_depth_luma_minus8 = r.read_ue()?;
    let bit_depth_chroma_minus8 = r.read_ue()?;
    let bit_depth_luma = u8::try_from(bit_depth_luma_minus8.saturating_add(8))
        .ok()
        .filter(|&b| matches!(b, 8 | 10 | 12))
        .ok_or_else(|| {
            H265Error::InvalidParameterSet("unsupported luma bit depth in SPS".to_string())
        })?;
    let bit_depth_chroma = u8::try_from(bit_depth_chroma_minus8.saturating_add(8))
        .ok()
        .filter(|&b| matches!(b, 8 | 10 | 12))
        .ok_or_else(|| {
            H265Error::InvalidParameterSet("unsupported chroma bit depth in SPS".to_string())
        })?;

    let log2_max_poc_minus4 = r.read_ue()?;
    if log2_max_poc_minus4 > 12 {
        return Err(H265Error::InvalidParameterSet(
            "log2_max_pic_order_cnt_lsb_minus4 > 12".to_string(),
        ));
    }

    Ok(SpsInfo {
        sps_id,
        vps_id,
        max_sub_layers: max_sub_layers_minus1.saturating_add(1),
        profile_tier_level: ptl,
        chroma_subsampling,
        coded_width,
        coded_height,
        display_width,
        display_height,
        bit_depth_luma,
        bit_depth_chroma,
        log2_max_pic_order_cnt_lsb: (log2_max_poc_minus4 as u8) + 4,
    })
}

/// Parses an H.265 PPS RBSP payload (after the 2-byte NAL header and emulation removal).
pub fn parse_pps(rbsp: &[u8]) -> Result<PpsInfo> {
    let mut r = BitReader::new(rbsp);
    let pps_id_raw = r.read_ue()?;
    let pps_id = u8::try_from(pps_id_raw)
        .ok()
        .filter(|&v| v <= 63)
        .ok_or_else(|| H265Error::InvalidParameterSet("pps_pic_parameter_set_id > 63".to_string()))?;

    let sps_id_raw = r.read_ue()?;
    let sps_id = u8::try_from(sps_id_raw)
        .ok()
        .filter(|&v| v <= 15)
        .ok_or_else(|| H265Error::InvalidParameterSet("pps_seq_parameter_set_id > 15".to_string()))?;

    let dependent_slice_segments_enabled = r.read_flag()?;
    let output_flag_present = r.read_flag()?;
    let num_extra_slice_header_bits = r.read_bits(3)? as u8;
    let _sign_data_hiding_enabled = r.read_flag()?;
    let _cabac_init_present = r.read_flag()?;
    let _num_ref_idx_l0 = r.read_ue()?;
    let _num_ref_idx_l1 = r.read_ue()?;
    let init_qp_minus26 = r.read_se()?;
    let init_qp = 26i32
        .checked_add(init_qp_minus26)
        .ok_or_else(|| H265Error::InvalidParameterSet("init_qp overflow".to_string()))?;

    Ok(PpsInfo {
        pps_id,
        sps_id,
        dependent_slice_segments_enabled,
        output_flag_present,
        num_extra_slice_header_bits,
        init_qp,
    })
}
