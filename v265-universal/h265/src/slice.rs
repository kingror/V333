use crate::bitreader::BitReader;
pub use crate::dpb::PocTracker;
use crate::error::{H265Error, Result};
use crate::nal::{NalUnitType, RawNal};
use crate::param_sets::{PpsInfo, SpsInfo};

/// Slice coding type (`slice_type` per ITU-T H.265 Table 7-7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceType {
    /// Bi-predictive slice (`slice_type = 0`).
    B,
    /// Predictive slice (`slice_type = 1`).
    P,
    /// Intra slice (`slice_type = 2`).
    I,
}

/// Lightweight parsed summary of an H.265 slice segment header for AU detection and POC tracking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceHeaderSummary {
    /// NAL unit type from the 2-byte NAL header.
    pub nal_unit_type: NalUnitType,
    /// True if this slice segment starts a new coded picture.
    pub first_slice_segment_in_pic: bool,
    /// IRAP `no_output_of_prior_pics_flag` signaling DPB flush without display of prior frames.
    pub no_output_of_prior_pics: bool,
    /// Referenced Picture Parameter Set ID (`0..=63`).
    pub pps_id: u8,
    /// True if this is a dependent slice segment inheriting header syntax from the prior independent slice.
    pub dependent_slice_segment: bool,
    /// Decoded slice coding type (`I`, `P`, or `B`) when parsed.
    pub slice_type: Option<SliceType>,
    /// Output visibility flag (`pic_output_flag`).
    pub pic_output_flag: bool,
    /// Raw `slice_pic_order_cnt_lsb` value (`0` for IDR pictures).
    pub pic_order_cnt_lsb: Option<u32>,
}

/// Parses key Access Unit & POC fields from a VCL slice NAL unit (ITU-T H.265 7.3.6.1).
pub fn parse_slice_header_summary(
    nal: &RawNal,
    sps: Option<&SpsInfo>,
    pps: Option<&PpsInfo>,
) -> Result<SliceHeaderSummary> {
    if !nal.header.nal_unit_type.is_vcl() {
        return Err(H265Error::InvalidBitstream(
            "cannot parse slice header from non-VCL NAL unit".to_string(),
        ));
    }

    let rbsp = nal.rbsp_payload()?;
    parse_slice_header_summary_from_rbsp(nal.header.nal_unit_type, &rbsp, sps, pps)
}

/// Parses key Access Unit & POC fields from a pre-stripped slice RBSP buffer (zero allocation).
pub fn parse_slice_header_summary_from_rbsp(
    nal_unit_type: NalUnitType,
    rbsp: &[u8],
    sps: Option<&SpsInfo>,
    pps: Option<&PpsInfo>,
) -> Result<SliceHeaderSummary> {
    if !nal_unit_type.is_vcl() {
        return Err(H265Error::InvalidBitstream(
            "cannot parse slice header from non-VCL NAL unit".to_string(),
        ));
    }

    let mut r = BitReader::new(rbsp);

    let first_slice_segment_in_pic = r.read_flag()?;
    let no_output_of_prior_pics = if nal_unit_type.is_irap() {
        r.read_flag()?
    } else {
        false
    };
    let pps_id_raw = r.read_ue()?;
    let pps_id = u8::try_from(pps_id_raw)
        .ok()
        .filter(|&v| v <= 63)
        .ok_or_else(|| H265Error::InvalidBitstream("slice_pic_parameter_set_id > 63".to_string()))?;

    let (Some(pps), Some(sps)) = (pps.filter(|p| p.pps_id == pps_id), sps) else {
        return Ok(SliceHeaderSummary {
            nal_unit_type,
            first_slice_segment_in_pic,
            no_output_of_prior_pics,
            pps_id,
            dependent_slice_segment: false,
            slice_type: None,
            pic_output_flag: true,
            pic_order_cnt_lsb: None,
        });
    };

    let mut dependent_slice_segment = false;
    if !first_slice_segment_in_pic {
        if pps.dependent_slice_segments_enabled {
            dependent_slice_segment = r.read_flag()?;
        }
        let addr_bits = ceil_log2_u32(sps.pic_size_in_ctbs_y);
        if addr_bits > 0 {
            r.skip_bits(addr_bits as usize)?;
        }
    }

    if dependent_slice_segment {
        return Ok(SliceHeaderSummary {
            nal_unit_type,
            first_slice_segment_in_pic,
            no_output_of_prior_pics,
            pps_id,
            dependent_slice_segment,
            slice_type: None,
            pic_output_flag: true,
            pic_order_cnt_lsb: None,
        });
    }

    if pps.num_extra_slice_header_bits > 0 {
        r.skip_bits(usize::from(pps.num_extra_slice_header_bits))?;
    }

    let slice_type = match r.read_ue()? {
        0 => Some(SliceType::B),
        1 => Some(SliceType::P),
        2 => Some(SliceType::I),
        other => {
            return Err(H265Error::InvalidBitstream(format!(
                "invalid slice_type {other}"
            )));
        }
    };

    let pic_output_flag = if pps.output_flag_present {
        r.read_flag()?
    } else {
        true
    };

    if sps.separate_colour_plane {
        r.skip_bits(2)?;
    }

    let pic_order_cnt_lsb = if !nal_unit_type.is_idr() {
        Some(r.read_bits(sps.log2_max_pic_order_cnt_lsb)?)
    } else {
        Some(0)
    };

    Ok(SliceHeaderSummary {
        nal_unit_type,
        first_slice_segment_in_pic,
        no_output_of_prior_pics,
        pps_id,
        dependent_slice_segment,
        slice_type,
        pic_output_flag,
        pic_order_cnt_lsb,
    })
}

fn ceil_log2_u32(val: u32) -> u8 {
    if val <= 1 {
        0
    } else {
        (32 - (val - 1).leading_zeros()) as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_poc_across_wraparound_and_idr_reset() {
        let mut tracker = PocTracker::new();
        assert_eq!(tracker.update(NalUnitType::IdrWRadl, 0, 0, 4), 0);
        assert_eq!(tracker.update(NalUnitType::TrailR, 0, 12, 4), -4);
        assert_eq!(tracker.update(NalUnitType::TrailR, 0, 14, 4), -2);
        assert_eq!(tracker.update(NalUnitType::TrailR, 0, 2, 4), 18);
        assert_eq!(tracker.update(NalUnitType::IdrNLp, 0, 0, 4), 0);
    }

    #[test]
    fn parses_idr_slice_header_first_flag() {
        let nal = RawNal::from_bytes(&[0x26, 0x01, 0xAC, 0x00]).expect("valid nal");
        let summary = parse_slice_header_summary(&nal, None, None).expect("summary");
        assert!(summary.first_slice_segment_in_pic);
        assert!(!summary.no_output_of_prior_pics);
        assert_eq!(summary.pps_id, 0);
    }
}
