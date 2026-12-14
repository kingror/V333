use crate::bitreader::BitReader;
use crate::color::{ColorMatrix, ColorRange};
use crate::error::{H265Error, Result};
use crate::frame::ChromaSubsampling;

/// Decoded H.265 `profile_tier_level` metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileTierLevel {
    /// Profile space (`general_profile_space`, `0..=3`).
    pub general_profile_space: u8,
    /// Tier flag (`false` = Main tier, `true` = High tier).
    pub general_tier_flag: bool,
    /// Profile IDC (`1` = Main, `2` = Main 10, `3` = Main Still Picture, `4` = RExt).
    pub general_profile_idc: u8,
    /// Level IDC multiplied by 30 (e.g., `93` = Level 3.1, `120` = Level 4.0, `153` = Level 5.1).
    pub general_level_idc: u8,
}

/// Decoded VUI video signal and colorimetry metadata from SPS Annex E.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VuiColorInfo {
    /// True if full `[0..=255]` (`2^n - 1`) range is signaled; false for limited studio swing.
    pub full_range: bool,
    /// ITU-T H.273 colour primaries code (`1` = BT.709, `6` = SMPTE 170M, `9` = BT.2020).
    pub colour_primaries: Option<u8>,
    /// ITU-T H.273 transfer characteristics code (`1` = BT.709, `16` = PQ/SMPTE 2084, `18` = HLG).
    pub transfer_characteristics: Option<u8>,
    /// ITU-T H.273 matrix coefficients (`1` = BT.709, `5/6` = BT.601, `9/10` = BT.2020).
    pub matrix_coeffs: Option<u8>,
    /// Sample aspect ratio numerator when `aspect_ratio_info_present_flag` is set.
    pub sar_width: Option<u16>,
    /// Sample aspect ratio denominator when `aspect_ratio_info_present_flag` is set.
    pub sar_height: Option<u16>,
    /// Nominal clock ticks per frame (`num_units_in_tick`).
    pub timing_num_units_in_tick: Option<u32>,
    /// Nominal clock frequency in Hz (`time_scale`).
    pub timing_time_scale: Option<u32>,
}

impl VuiColorInfo {
    /// Converts VUI flags into `(ColorMatrix, ColorRange)` for YUV-to-RGB rendering.
    #[must_use]
    pub fn to_color_conversion(&self) -> (ColorMatrix, ColorRange) {
        let matrix = self
            .matrix_coeffs
            .and_then(ColorMatrix::from_h273)
            .unwrap_or(ColorMatrix::Bt709);
        let range = if self.full_range {
            ColorRange::Full
        } else {
            ColorRange::Limited
        };
        (matrix, range)
    }

    /// Computes estimated nominal frame rate in frames per second if VUI timing is present.
    #[must_use]
    pub fn fps_estimate(&self) -> Option<f64> {
        let units = self.timing_num_units_in_tick?;
        let scale = self.timing_time_scale?;
        if units == 0 || scale == 0 {
            return None;
        }
        Some(f64::from(scale) / f64::from(units))
    }
}

/// Decoded Video Parameter Set (VPS) metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VpsInfo {
    /// Video Parameter Set ID (`vps_video_parameter_set_id`, `0..=15`).
    pub vps_id: u8,
    /// Maximum coded video layers (`vps_max_layers_minus1 + 1`).
    pub max_layers: u8,
    /// Maximum temporal sub-layers (`vps_max_sub_layers_minus1 + 1`).
    pub max_sub_layers: u8,
    /// General profile, tier, and level descriptor.
    pub profile_tier_level: ProfileTierLevel,
}

/// Decoded Sequence Parameter Set (SPS) metadata including active display dimensions, DPB reorder depth, and VUI colorimetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpsInfo {
    /// Sequence Parameter Set ID (`sps_seq_parameter_set_id`, `0..=15`).
    pub sps_id: u8,
    /// Referenced Video Parameter Set ID (`sps_video_parameter_set_id`, `0..=15`).
    pub vps_id: u8,
    /// Maximum temporal sub-layers (`sps_max_sub_layers_minus1 + 1`).
    pub max_sub_layers: u8,
    /// General profile, tier, and level descriptor.
    pub profile_tier_level: ProfileTierLevel,
    /// True when 4:4:4 planes are coded as separate monochrome channels.
    pub separate_colour_plane: bool,
    /// Chroma subsampling layout (`Mono`, `Yuv420`, `Yuv422`, `Yuv444`).
    pub chroma_subsampling: ChromaSubsampling,
    /// Coded luma width before conformance cropping (`pic_width_in_luma_samples`).
    pub coded_width: u32,
    /// Coded luma height before conformance cropping (`pic_height_in_luma_samples`).
    pub coded_height: u32,
    /// Active display width after conformance window cropping.
    pub display_width: u32,
    /// Active display height after conformance window cropping.
    pub display_height: u32,
    /// Luma sample bit depth (`8`, `10`, or `12`).
    pub bit_depth_luma: u8,
    /// Chroma sample bit depth (`8`, `10`, or `12`).
    pub bit_depth_chroma: u8,
    /// Bit width of `slice_pic_order_cnt_lsb` (`4..=16`).
    pub log2_max_pic_order_cnt_lsb: u8,
    /// Maximum DPB picture slots required by the sequence.
    pub max_dec_pic_buffering: u32,
    /// Maximum number of display-order reordered pictures.
    pub max_num_reorder_pics: u32,
    /// Log2 CTB size (`4` = 16x16, `5` = 32x32, `6` = 64x64).
    pub ctb_log2_size_y: u8,
    /// Total CTBs per coded picture (`PicSizeInCtbsY`).
    pub pic_size_in_ctbs_y: u32,
    /// Optional Annex E VUI colorimetry, SAR, and timing info.
    pub vui_color: Option<VuiColorInfo>,
}

/// Decoded Picture Parameter Set (PPS) metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PpsInfo {
    /// Picture Parameter Set ID (`pps_pic_parameter_set_id`, `0..=63`).
    pub pps_id: u8,
    /// Referenced Sequence Parameter Set ID (`pps_seq_parameter_set_id`, `0..=15`).
    pub sps_id: u8,
    /// Whether dependent slice segments are allowed in slices referencing this PPS.
    pub dependent_slice_segments_enabled: bool,
    /// Whether `pic_output_flag` syntax element is present in slice headers.
    pub output_flag_present: bool,
    /// Extra bits present at the start of slice headers (`0..=7`).
    pub num_extra_slice_header_bits: u8,
    /// Initial slice quantization parameter (`26 + init_qp_minus26`).
    pub init_qp: i32,
    /// Whether tile partitioning is enabled (`tiles_enabled_flag`).
    pub tiles_enabled: bool,
    /// Whether Wavefront Parallel Processing (WPP) is enabled (`entropy_coding_sync_enabled_flag`).
    pub entropy_coding_sync_enabled: bool,
    /// Whether deblocking override controls exist in the PPS/slice header.
    pub deblocking_filter_control_present: bool,
    /// Default PPS deblocking disable flag.
    pub pps_deblocking_filter_disabled: bool,
}

/// Multi-slot parameter set repository holding up to 16 VPS, 16 SPS, and 64 PPS tables.
#[derive(Debug, Clone)]
pub struct ParameterSetStore {
    vps: [Option<VpsInfo>; 16],
    sps: [Option<SpsInfo>; 16],
    pps: [Option<PpsInfo>; 64],
    active_vps_id: Option<u8>,
    active_sps_id: Option<u8>,
    active_pps_id: Option<u8>,
}

impl Default for ParameterSetStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ParameterSetStore {
    /// Creates an empty multi-ID parameter set store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            vps: std::array::from_fn(|_| None),
            sps: std::array::from_fn(|_| None),
            pps: std::array::from_fn(|_| None),
            active_vps_id: None,
            active_sps_id: None,
            active_pps_id: None,
        }
    }

    /// Clears all stored VPS, SPS, and PPS tables and resets active IDs.
    pub fn clear(&mut self) {
        self.vps.fill(None);
        self.sps.fill(None);
        self.pps.fill(None);
        self.active_vps_id = None;
        self.active_sps_id = None;
        self.active_pps_id = None;
    }

    /// Stores a decoded VPS by `vps_id` (`0..=15`).
    pub fn insert_vps(&mut self, vps: VpsInfo) -> Result<()> {
        let idx = usize::from(vps.vps_id);
        let slot = self.vps.get_mut(idx).ok_or_else(|| {
            H265Error::InvalidParameterSet(format!("vps_id {} out of 0..=15 range", vps.vps_id))
        })?;
        self.active_vps_id = Some(vps.vps_id);
        *slot = Some(vps);
        Ok(())
    }

    /// Stores a decoded SPS by `sps_id` (`0..=15`) and marks it active if no active SPS is bound yet.
    /// Returns `true` if active display dimensions or bit depth changed relative to the prior active SPS.
    pub fn insert_sps(&mut self, sps: SpsInfo) -> Result<bool> {
        let idx = usize::from(sps.sps_id);
        if idx >= self.sps.len() {
            return Err(H265Error::InvalidParameterSet(format!(
                "sps_id {} out of 0..=15 range",
                sps.sps_id
            )));
        }
        let changed = self.active_sps().is_some_and(|prev| {
            prev.display_width != sps.display_width
                || prev.display_height != sps.display_height
                || prev.bit_depth_luma != sps.bit_depth_luma
                || prev.chroma_subsampling != sps.chroma_subsampling
        });
        self.active_sps_id = Some(sps.sps_id);
        self.sps[idx] = Some(sps);
        Ok(changed)
    }

    /// Stores a decoded PPS by `pps_id` (`0..=63`) and binds active PPS/SPS IDs if resolvable.
    pub fn insert_pps(&mut self, pps: PpsInfo) -> Result<()> {
        let idx = usize::from(pps.pps_id);
        if idx >= self.pps.len() {
            return Err(H265Error::InvalidParameterSet(format!(
                "pps_id {} out of 0..=63 range",
                pps.pps_id
            )));
        }
        self.active_pps_id = Some(pps.pps_id);
        if self.sps.get(usize::from(pps.sps_id)).and_then(Option::as_ref).is_some() {
            self.active_sps_id = Some(pps.sps_id);
        }
        self.pps[idx] = Some(pps);
        Ok(())
    }

    /// Activates the parameter-set chain referenced by `pps_id` and returns `(PPS, SPS, optional VPS)`.
    pub fn activate_for_pps(
        &mut self,
        pps_id: u8,
    ) -> Option<(&PpsInfo, &SpsInfo, Option<&VpsInfo>)> {
        let pps = self.pps.get(usize::from(pps_id))?.as_ref()?;
        let sps_id = pps.sps_id;
        let vps_id = self.sps.get(usize::from(sps_id))?.as_ref()?.vps_id;
        self.active_pps_id = Some(pps_id);
        self.active_sps_id = Some(sps_id);
        self.active_vps_id = Some(vps_id);
        let pps_ref = self.pps[usize::from(pps_id)].as_ref()?;
        let sps_ref = self.sps[usize::from(sps_id)].as_ref()?;
        let vps_ref = self.vps.get(usize::from(vps_id)).and_then(Option::as_ref);
        Some((pps_ref, sps_ref, vps_ref))
    }

    /// Looks up a stored VPS by ID.
    #[must_use]
    pub fn get_vps(&self, vps_id: u8) -> Option<&VpsInfo> {
        self.vps.get(usize::from(vps_id)).and_then(Option::as_ref)
    }

    /// Looks up a stored SPS by ID.
    #[must_use]
    pub fn get_sps(&self, sps_id: u8) -> Option<&SpsInfo> {
        self.sps.get(usize::from(sps_id)).and_then(Option::as_ref)
    }

    /// Looks up a stored PPS by ID.
    #[must_use]
    pub fn get_pps(&self, pps_id: u8) -> Option<&PpsInfo> {
        self.pps.get(usize::from(pps_id)).and_then(Option::as_ref)
    }

    /// Returns the currently active VPS, if any.
    #[must_use]
    pub fn active_vps(&self) -> Option<&VpsInfo> {
        self.active_vps_id.and_then(|id| self.get_vps(id))
    }

    /// Returns the currently active SPS, if any.
    #[must_use]
    pub fn active_sps(&self) -> Option<&SpsInfo> {
        self.active_sps_id.and_then(|id| self.get_sps(id))
    }

    /// Returns the currently active PPS, if any.
    #[must_use]
    pub fn active_pps(&self) -> Option<&PpsInfo> {
        self.active_pps_id.and_then(|id| self.get_pps(id))
    }

    /// Returns counts of currently populated `(vps, sps, pps)` slots.
    #[must_use]
    pub fn slot_counts(&self) -> (usize, usize, usize) {
        (
            self.vps.iter().filter(|x| x.is_some()).count(),
            self.sps.iter().filter(|x| x.is_some()).count(),
            self.pps.iter().filter(|x| x.is_some()).count(),
        )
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
    if max_sub_layers_minus1 > 6 {
        return Err(H265Error::InvalidParameterSet(
            "vps_max_sub_layers_minus1 must be <= 6".to_string(),
        ));
    }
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
    let log2_max_pic_order_cnt_lsb = (log2_max_poc_minus4 as u8) + 4;

    let mut max_dec_pic_buffering = 1u32;
    let mut max_num_reorder_pics = 0u32;
    let mut ctb_log2_size_y = 6u8;
    let mut vui_color = None;

    if let Ok(tail) = parse_optional_sps_tail(
        &mut r,
        max_sub_layers_minus1,
        log2_max_pic_order_cnt_lsb,
    ) {
        max_dec_pic_buffering = tail.max_dec_pic_buffering;
        max_num_reorder_pics = tail.max_num_reorder_pics;
        ctb_log2_size_y = tail.ctb_log2_size_y;
        vui_color = tail.vui_color;
    }

    let ctb_size = 1u32.checked_shl(u32::from(ctb_log2_size_y)).unwrap_or(64);
    let ctb_cols = coded_width.div_ceil(ctb_size);
    let ctb_rows = coded_height.div_ceil(ctb_size);
    let pic_size_in_ctbs_y = ctb_cols.saturating_mul(ctb_rows).max(1);

    Ok(SpsInfo {
        sps_id,
        vps_id,
        max_sub_layers: max_sub_layers_minus1.saturating_add(1),
        profile_tier_level: ptl,
        separate_colour_plane: separate_colour_plane_flag,
        chroma_subsampling,
        coded_width,
        coded_height,
        display_width,
        display_height,
        bit_depth_luma,
        bit_depth_chroma,
        log2_max_pic_order_cnt_lsb,
        max_dec_pic_buffering,
        max_num_reorder_pics,
        ctb_log2_size_y,
        pic_size_in_ctbs_y,
        vui_color,
    })
}

struct SpsTail {
    max_dec_pic_buffering: u32,
    max_num_reorder_pics: u32,
    ctb_log2_size_y: u8,
    vui_color: Option<VuiColorInfo>,
}

fn parse_optional_sps_tail(
    r: &mut BitReader<'_>,
    max_sub_layers_minus1: u8,
    log2_max_poc_lsb: u8,
) -> Result<SpsTail> {
    if r.bits_remaining() < 8 {
        return Err(H265Error::UnexpectedEof("reading SPS tail"));
    }
    let sub_layer_ordering_present = r.read_flag()?;
    let start_layer = if sub_layer_ordering_present {
        0
    } else {
        max_sub_layers_minus1
    };
    let mut max_dec_pic_buffering = 1u32;
    let mut max_num_reorder_pics = 0u32;
    for _ in start_layer..=max_sub_layers_minus1 {
        max_dec_pic_buffering = r.read_ue()?.saturating_add(1);
        max_num_reorder_pics = r.read_ue()?;
        let _max_latency_increase_plus1 = r.read_ue()?;
    }

    let log2_min_luma_cb_minus3 = r.read_ue()?;
    let log2_diff_max_min_cb = r.read_ue()?;
    let ctb_log2_size_y = u8::try_from(
        log2_min_luma_cb_minus3
            .saturating_add(3)
            .saturating_add(log2_diff_max_min_cb),
    )
    .unwrap_or(6)
    .clamp(4, 6);

    let _log2_min_tb = r.read_ue()?;
    let _log2_diff_max_min_tb = r.read_ue()?;
    let _max_tb_depth_inter = r.read_ue()?;
    let _max_tb_depth_intra = r.read_ue()?;

    let scaling_list_enabled = r.read_flag()?;
    if scaling_list_enabled {
        let sps_scaling_list_data_present = r.read_flag()?;
        if sps_scaling_list_data_present {
            skip_scaling_list_data(r)?;
        }
    }

    let _amp_enabled = r.read_flag()?;
    let _sao_enabled = r.read_flag()?;
    let pcm_enabled = r.read_flag()?;
    if pcm_enabled {
        r.skip_bits(8)?;
        let _ = r.read_ue()?;
        let _ = r.read_ue()?;
        let _ = r.read_flag()?;
    }

    let num_st_rps = usize::try_from(r.read_ue()?).unwrap_or(65);
    if num_st_rps > 64 {
        return Ok(SpsTail {
            max_dec_pic_buffering,
            max_num_reorder_pics,
            ctb_log2_size_y,
            vui_color: None,
        });
    }
    let mut num_delta_pocs = Vec::with_capacity(num_st_rps);
    for idx in 0..num_st_rps {
        let count = skip_st_ref_pic_set(r, idx, &num_delta_pocs)?;
        num_delta_pocs.push(count);
    }

    let long_term_present = r.read_flag()?;
    if long_term_present {
        let num_lt = r.read_ue()?.min(32);
        for _ in 0..num_lt {
            r.skip_bits(usize::from(log2_max_poc_lsb).saturating_add(1))?;
        }
    }

    let _temporal_mvp = r.read_flag()?;
    let _strong_intra_smoothing = r.read_flag()?;
    let vui_present = r.read_flag()?;
    if !vui_present {
        return Ok(SpsTail {
            max_dec_pic_buffering,
            max_num_reorder_pics,
            ctb_log2_size_y,
            vui_color: None,
        });
    }

    let mut sar_width = None;
    let mut sar_height = None;
    let aspect_present = r.read_flag()?;
    if aspect_present {
        let idc = r.read_bits(8)? as u8;
        if idc == 255 {
            sar_width = Some(r.read_bits(16)? as u16);
            sar_height = Some(r.read_bits(16)? as u16);
        } else if let Some((w, h)) = sar_from_idc(idc) {
            sar_width = Some(w);
            sar_height = Some(h);
        }
    }
    let overscan_present = r.read_flag()?;
    if overscan_present {
        let _ = r.read_flag()?;
    }

    let mut full_range = false;
    let mut colour_primaries = None;
    let mut transfer_characteristics = None;
    let mut matrix_coeffs = None;

    let video_signal_type_present = r.read_flag()?;
    if video_signal_type_present {
        let _video_format = r.read_bits(3)?;
        full_range = r.read_flag()?;
        let colour_desc_present = r.read_flag()?;
        if colour_desc_present {
            colour_primaries = Some(r.read_bits(8)? as u8);
            transfer_characteristics = Some(r.read_bits(8)? as u8);
            matrix_coeffs = Some(r.read_bits(8)? as u8);
        }
    }

    let mut timing_num_units_in_tick = None;
    let mut timing_time_scale = None;
    if r.bits_remaining() >= 4 {
        if r.read_flag().unwrap_or(false) {
            let _ = r.read_ue();
            let _ = r.read_ue();
        }
        let _neutral_chroma = r.read_flag().unwrap_or(false);
        let _field_seq = r.read_flag().unwrap_or(false);
        let _frame_field = r.read_flag().unwrap_or(false);
        if r.read_flag().unwrap_or(false) {
            let _ = r.read_ue();
            let _ = r.read_ue();
            let _ = r.read_ue();
            let _ = r.read_ue();
        }
        if r.bits_remaining() >= 65 && r.read_flag().unwrap_or(false) {
            timing_num_units_in_tick = r.read_bits(32).ok();
            timing_time_scale = r.read_bits(32).ok();
        }
    }

    let vui_color = if video_signal_type_present
        || sar_width.is_some()
        || timing_time_scale.is_some()
    {
        Some(VuiColorInfo {
            full_range,
            colour_primaries,
            transfer_characteristics,
            matrix_coeffs,
            sar_width,
            sar_height,
            timing_num_units_in_tick,
            timing_time_scale,
        })
    } else {
        None
    };

    Ok(SpsTail {
        max_dec_pic_buffering,
        max_num_reorder_pics,
        ctb_log2_size_y,
        vui_color,
    })
}

fn sar_from_idc(idc: u8) -> Option<(u16, u16)> {
    match idc {
        1 => Some((1, 1)),
        2 => Some((12, 11)),
        3 => Some((10, 11)),
        4 => Some((16, 11)),
        5 => Some((40, 33)),
        6 => Some((24, 11)),
        7 => Some((20, 11)),
        8 => Some((32, 11)),
        9 => Some((80, 33)),
        10 => Some((18, 11)),
        11 => Some((15, 11)),
        12 => Some((64, 33)),
        13 => Some((160, 99)),
        14 => Some((4, 3)),
        15 => Some((3, 2)),
        16 => Some((2, 1)),
        _ => None,
    }
}

fn skip_scaling_list_data(r: &mut BitReader<'_>) -> Result<()> {
    for size_id in 0..4u8 {
        let step = if size_id == 3 { 3 } else { 1 };
        let mut matrix_id = 0u8;
        while matrix_id < 6 {
            let pred_mode_flag = r.read_flag()?;
            if !pred_mode_flag {
                let _ = r.read_ue()?;
            } else {
                let coef_num = 64usize.min(1usize << (4 + (size_id << 1)));
                if size_id > 1 {
                    let _ = r.read_se()?;
                }
                for _ in 0..coef_num {
                    let _ = r.read_se()?;
                }
            }
            matrix_id += step;
        }
    }
    Ok(())
}

fn skip_st_ref_pic_set(
    r: &mut BitReader<'_>,
    st_rps_idx: usize,
    prev_num_delta_pocs: &[usize],
) -> Result<usize> {
    let inter_pred = if st_rps_idx != 0 {
        r.read_flag()?
    } else {
        false
    };
    if inter_pred {
        let delta_idx_minus1 = if st_rps_idx == prev_num_delta_pocs.len() {
            r.read_ue()? as usize
        } else {
            0
        };
        let _delta_rps_sign = r.read_flag()?;
        let _abs_delta_rps_minus1 = r.read_ue()?;
        let ref_rps_idx = st_rps_idx
            .checked_sub(delta_idx_minus1 + 1)
            .ok_or_else(|| H265Error::InvalidParameterSet("invalid st_rps RefRpsIdx".to_string()))?;
        let ref_count = *prev_num_delta_pocs.get(ref_rps_idx).ok_or_else(|| {
            H265Error::InvalidParameterSet("missing reference RPS entry".to_string())
        })?;
        let mut count = 0usize;
        for _ in 0..=ref_count {
            let used_by_curr = r.read_flag()?;
            let use_delta = if !used_by_curr { r.read_flag()? } else { true };
            if used_by_curr || use_delta {
                count += 1;
            }
        }
        Ok(count)
    } else {
        let num_neg = r.read_ue()? as usize;
        let num_pos = r.read_ue()? as usize;
        for _ in 0..num_neg {
            let _ = r.read_ue()?;
            let _ = r.read_flag()?;
        }
        for _ in 0..num_pos {
            let _ = r.read_ue()?;
            let _ = r.read_flag()?;
        }
        Ok(num_neg.saturating_add(num_pos))
    }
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

    let mut tiles_enabled = false;
    let mut entropy_coding_sync_enabled = false;
    let mut deblocking_filter_control_present = false;
    let mut pps_deblocking_filter_disabled = false;

    if r.bits_remaining() >= 8 {
        let _constrained_intra_pred = r.read_flag()?;
        let _transform_skip_enabled = r.read_flag()?;
        if r.read_flag()? {
            let _diff_cu_qp_delta_depth = r.read_ue()?;
        }
        let _cb_qp_offset = r.read_se()?;
        let _cr_qp_offset = r.read_se()?;
        let _slice_chroma_qp_offsets = r.read_flag()?;
        let _weighted_pred = r.read_flag()?;
        let _weighted_bipred = r.read_flag()?;
        let _transquant_bypass = r.read_flag()?;
        tiles_enabled = r.read_flag()?;
        entropy_coding_sync_enabled = r.read_flag()?;
        if tiles_enabled {
            let num_cols_minus1 = r.read_ue()?.min(64) as usize;
            let num_rows_minus1 = r.read_ue()?.min(64) as usize;
            let uniform_spacing = r.read_flag()?;
            if !uniform_spacing {
                for _ in 0..num_cols_minus1 {
                    let _ = r.read_ue()?;
                }
                for _ in 0..num_rows_minus1 {
                    let _ = r.read_ue()?;
                }
            }
            let _loop_filter_across_tiles = r.read_flag()?;
        }
        let _loop_filter_across_slices = r.read_flag()?;
        deblocking_filter_control_present = r.read_flag()?;
        if deblocking_filter_control_present {
            let _override_enabled = r.read_flag()?;
            pps_deblocking_filter_disabled = r.read_flag()?;
        }
    }

    Ok(PpsInfo {
        pps_id,
        sps_id,
        dependent_slice_segments_enabled,
        output_flag_present,
        num_extra_slice_header_bits,
        init_qp,
        tiles_enabled,
        entropy_coding_sync_enabled,
        deblocking_filter_control_present,
        pps_deblocking_filter_disabled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_sps(sps_id: u8, width: u32, height: u32) -> SpsInfo {
        SpsInfo {
            sps_id,
            vps_id: 0,
            max_sub_layers: 1,
            profile_tier_level: ProfileTierLevel {
                general_profile_space: 0,
                general_tier_flag: false,
                general_profile_idc: 1,
                general_level_idc: 93,
            },
            separate_colour_plane: false,
            chroma_subsampling: ChromaSubsampling::Yuv420,
            coded_width: width,
            coded_height: height,
            display_width: width,
            display_height: height,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            log2_max_pic_order_cnt_lsb: 8,
            max_dec_pic_buffering: 2,
            max_num_reorder_pics: 0,
            ctb_log2_size_y: 4,
            pic_size_in_ctbs_y: (width / 16) * (height / 16),
            vui_color: None,
        }
    }

    #[test]
    fn parameter_set_store_tracks_multi_id_switching() {
        let mut store = ParameterSetStore::new();
        assert!(!store.insert_sps(sample_sps(0, 640, 360)).unwrap());
        assert!(store.insert_sps(sample_sps(1, 1280, 720)).unwrap());
        store
            .insert_pps(PpsInfo {
                pps_id: 3,
                sps_id: 0,
                dependent_slice_segments_enabled: false,
                output_flag_present: false,
                num_extra_slice_header_bits: 0,
                init_qp: 26,
                tiles_enabled: false,
                entropy_coding_sync_enabled: false,
                deblocking_filter_control_present: false,
                pps_deblocking_filter_disabled: false,
            })
            .unwrap();

        let (pps, sps, _) = store.activate_for_pps(3).expect("resolve pps 3");
        assert_eq!(pps.pps_id, 3);
        assert_eq!((sps.sps_id, sps.display_width, sps.display_height), (0, 640, 360));
        assert_eq!(store.slot_counts(), (0, 2, 1));
    }
}
