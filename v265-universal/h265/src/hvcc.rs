use crate::error::{H265Error, Result};
use crate::nal::RawNal;

/// Parsed ISO/IEC 14496-15 `HEVCDecoderConfigurationRecord` (`hvcC` box payload).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HvccConfig {
    /// Configuration record version (`1`).
    pub configuration_version: u8,
    /// Profile space (`0..=3`).
    pub general_profile_space: u8,
    /// Tier flag (`false` = Main, `true` = High).
    pub general_tier_flag: bool,
    /// Profile IDC (`1` = Main, `2` = Main 10).
    pub general_profile_idc: u8,
    /// Level IDC (`level * 30`).
    pub general_level_idc: u8,
    /// Chroma format IDC (`0` = Mono, `1` = 4:2:0, `2` = 4:2:2, `3` = 4:4:4).
    pub chroma_format_idc: u8,
    /// Luma bit depth (`8`, `10`, or `12`).
    pub bit_depth_luma: u8,
    /// Chroma bit depth (`8`, `10`, or `12`).
    pub bit_depth_chroma: u8,
    /// Average frame rate in 256-pixel units per second (`0` if unspecified).
    pub avg_frame_rate: u16,
    /// Size of the per-sample NAL unit length prefix in bytes (`1`, `2`, or `4`).
    pub length_size: u8,
    /// Ordered initialization NAL units (VPS, SPS, PPS, prefix SEI) ready for decoding.
    pub parameter_nals: Vec<RawNal>,
}

impl HvccConfig {
    /// Parses a binary `HEVCDecoderConfigurationRecord` (`hvcC` box bytes).
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < 23 {
            return Err(H265Error::UnexpectedEof(
                "reading 23-byte HEVCDecoderConfigurationRecord header",
            ));
        }

        let configuration_version = data[0];
        if configuration_version != 1 {
            return Err(H265Error::InvalidHvcc(format!(
                "unsupported hvcC configurationVersion {configuration_version} (expected 1)"
            )));
        }

        let general_profile_space = (data[1] >> 6) & 0x03;
        let general_tier_flag = ((data[1] >> 5) & 0x01) != 0;
        let general_profile_idc = data[1] & 0x1F;
        let general_level_idc = data[12];
        let chroma_format_idc = data[16] & 0x03;
        let bit_depth_luma = (data[17] & 0x07).saturating_add(8);
        let bit_depth_chroma = (data[18] & 0x07).saturating_add(8);
        let avg_frame_rate = u16::from_be_bytes([data[19], data[20]]);

        let length_size_minus_one = data[21] & 0x03;
        let length_size = length_size_minus_one + 1;
        if !matches!(length_size, 1 | 2 | 4) {
            return Err(H265Error::InvalidHvcc(format!(
                "unsupported hvcC lengthSizeMinusOne={length_size_minus_one} (yields length_size={length_size})"
            )));
        }

        let num_of_arrays = usize::from(data[22]);
        let mut cursor = 23usize;
        let mut parameter_nals = Vec::new();

        for _ in 0..num_of_arrays {
            let hdr_end = cursor
                .checked_add(3)
                .ok_or_else(|| H265Error::InvalidHvcc("offset overflow in hvcC array header".to_string()))?;
            if hdr_end > data.len() {
                return Err(H265Error::UnexpectedEof("reading hvcC NAL array header"));
            }
            let num_nalus = usize::from(u16::from_be_bytes([data[cursor + 1], data[cursor + 2]]));
            cursor = hdr_end;

            for _ in 0..num_nalus {
                let len_end = cursor
                    .checked_add(2)
                    .ok_or_else(|| H265Error::InvalidHvcc("offset overflow in hvcC NAL length".to_string()))?;
                if len_end > data.len() {
                    return Err(H265Error::UnexpectedEof("reading hvcC NAL unit length"));
                }
                let nal_len = usize::from(u16::from_be_bytes([data[cursor], data[cursor + 1]]));
                let nal_end = len_end
                    .checked_add(nal_len)
                    .ok_or_else(|| H265Error::InvalidHvcc("offset overflow in hvcC NAL payload".to_string()))?;
                if nal_end > data.len() {
                    return Err(H265Error::UnexpectedEof("reading hvcC NAL unit payload"));
                }
                if nal_len > 0 {
                    parameter_nals.push(RawNal::from_bytes(&data[len_end..nal_end])?);
                }
                cursor = nal_end;
            }
        }

        Ok(Self {
            configuration_version,
            general_profile_space,
            general_tier_flag,
            general_profile_idc,
            general_level_idc,
            chroma_format_idc,
            bit_depth_luma,
            bit_depth_chroma,
            avg_frame_rate,
            length_size,
            parameter_nals,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nal::NalUnitType;

    #[test]
    fn parses_valid_hvcc_record() {
        let mut hvcc = vec![
            1,    // configurationVersion
            0x01, // space=0, tier=0, profile=1 (Main)
            0x40, 0x00, 0x00, 0x00, // profile compatibility
            0x90, 0x00, 0x00, 0x00, 0x00, 0x00, // constraints
            93,   // general_level_idc (3.1)
            0xF0, 0x00, // min_spatial_segmentation_idc
            0xFC, // parallelismType
            0xFD, // chromaFormat = 1 (4:2:0)
            0xF8, // bitDepthLumaMinus8 = 0
            0xF8, // bitDepthChromaMinus8 = 0
            0x00, 0x00, // avgFrameRate
            0x0F, // lengthSizeMinusOne = 3 (4 bytes)
            2,    // numOfArrays
        ];
        // Array 0: VPS (type 32), 1 NAL of length 4
        hvcc.extend_from_slice(&[0xA0, 0x00, 0x01, 0x00, 0x04, 0x40, 0x01, 0x0C, 0x01]);
        // Array 1: PPS (type 34), 1 NAL of length 3
        hvcc.extend_from_slice(&[0xA2, 0x00, 0x01, 0x00, 0x03, 0x44, 0x01, 0xC1]);

        let parsed = HvccConfig::parse(&hvcc).expect("parse hvcC");
        assert_eq!(parsed.configuration_version, 1);
        assert_eq!(parsed.general_profile_idc, 1);
        assert_eq!(parsed.general_level_idc, 93);
        assert_eq!(parsed.length_size, 4);
        assert_eq!(parsed.parameter_nals.len(), 2);
        assert_eq!(parsed.parameter_nals[0].header.nal_unit_type, NalUnitType::VpsNut);
        assert_eq!(parsed.parameter_nals[1].header.nal_unit_type, NalUnitType::PpsNut);
    }
}
