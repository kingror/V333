//! Random-access GOP timeline indexing and frame scrubbing for H.265 / HEVC Annex-B streams.
//!
//! Created by **RORN (Neeraj Ror)**.

use crate::color::yuv_to_packed_strided;
use crate::decoder::{DecoderConfig, ErrorResilience, HevcDecoder, NalFraming};
use crate::dpb::PocTracker;
use crate::error::{H265Error, Result};
use crate::frame::{OutputFormat, VideoFrame};
use crate::nal::{scan_annex_b_spans, strip_emulation_prevention_into, NalUnitType};
use crate::param_sets::{parse_pps, parse_sps, parse_vps, ParameterSetStore};
use crate::pool::OutputSurface;
use crate::slice::{parse_slice_header_summary_from_rbsp, SliceType};

/// Indexed metadata describing a single coded picture in an Annex-B HEVC stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimelineEntry {
    /// Zero-based picture index in bitstream decode order.
    pub decode_index: usize,
    /// Zero-based Group-of-Pictures (GOP) index starting at each IRAP picture.
    pub gop_id: usize,
    /// Decoded Picture Order Count (`PicOrderCntVal`).
    pub poc: i32,
    /// Presentation timestamp ticks synthesized from the timeline timescale/step.
    pub pts_ticks: i64,
    /// First slice NAL unit type (`IdrWRadl`, `CraNut`, `TrailR`, etc.).
    pub nal_unit_type: NalUnitType,
    /// Slice coding type (`I`, `P`, or `B`) when resolvable from parameter sets.
    pub slice_type: Option<SliceType>,
    /// True if this picture is an Intra Random Access Point (`IDR`, `CRA`, or `BLA`).
    pub is_irap: bool,
    /// Temporal sub-layer index (`nuh_temporal_id_plus1 - 1`).
    pub temporal_id: u8,
    /// Inclusive byte offset of this picture's Access Unit in the Annex-B stream.
    pub byte_offset: usize,
    /// Exclusive byte offset covering all slice segments and trailing suffix SEI for this picture.
    pub byte_end: usize,
}

/// Random-access Group-of-Pictures (GOP) anchor with snapshot parameter sets for mid-stream seeks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GopRecord {
    /// Zero-based GOP identifier.
    pub gop_id: usize,
    /// First picture decode index belonging to this GOP (the IRAP frame).
    pub start_frame_index: usize,
    /// Number of coded pictures belonging to this GOP.
    pub frame_count: usize,
    /// Byte offset where the IRAP Access Unit begins in the Annex-B stream.
    pub irap_byte_offset: usize,
    /// NAL unit type of the IRAP anchor (`IdrWRadl`, `IdrNLp`, `CraNut`, `BlaWLp`, etc.).
    pub irap_type: NalUnitType,
    /// POC of the IRAP anchor frame.
    pub irap_poc: i32,
    /// Raw NAL bytes (without start codes) for all active `VPS`, `SPS`, and `PPS` parameter sets
    /// required to decode this GOP independently on random access.
    pub param_set_nals: Vec<Vec<u8>>,
}

/// Complete GOP and frame timeline index scanned from an Annex-B H.265 stream.
#[derive(Debug, Clone, PartialEq)]
pub struct TimelineIndex {
    entries: Vec<TimelineEntry>,
    gops: Vec<GopRecord>,
    total_bytes: usize,
    active_width: u32,
    active_height: u32,
    active_bit_depth: u8,
    max_num_reorder_pics: u32,
    fps_estimate: Option<f64>,
    pts_step_ticks: i64,
}

impl TimelineIndex {
    /// Scans an Annex-B byte stream into a random-access [`TimelineIndex`] using 1-tick/frame timestamps.
    pub fn from_annex_b(stream: &[u8]) -> Result<Self> {
        Self::build(stream, 1, false)
    }

    /// Scans an Annex-B byte stream using an explicit per-frame `pts_step_ticks` (e.g., `3000` on a 90 kHz clock).
    pub fn from_annex_b_with_pts_step(stream: &[u8], pts_step_ticks: i64) -> Result<Self> {
        Self::build(stream, pts_step_ticks.max(1), false)
    }

    /// Scans an Annex-B byte stream while skipping corrupt non-fatal NAL headers/slices when possible.
    pub fn from_annex_b_resilient(stream: &[u8], pts_step_ticks: i64) -> Result<Self> {
        Self::build(stream, pts_step_ticks.max(1), true)
    }

    fn build(stream: &[u8], pts_step_ticks: i64, resilient: bool) -> Result<Self> {
        let spans = match scan_annex_b_spans(stream) {
            Ok(s) => s,
            Err(e) => {
                if resilient {
                    Vec::new()
                } else {
                    return Err(e);
                }
            }
        };

        let mut store = ParameterSetStore::new();
        let mut poc_tracker = PocTracker::new();
        let mut scratch_rbsp = Vec::with_capacity(512);

        let mut raw_vps: Vec<Option<Vec<u8>>> = vec![None; 16];
        let mut raw_sps: Vec<Option<Vec<u8>>> = vec![None; 16];
        let mut raw_pps: Vec<Option<Vec<u8>>> = vec![None; 64];

        let mut entries: Vec<TimelineEntry> = Vec::new();
        let mut gops: Vec<GopRecord> = Vec::new();

        let mut pending_au_start: Option<usize> = None;
        let mut max_num_reorder_pics = 0u32;
        let mut active_width = 0u32;
        let mut active_height = 0u32;
        let mut active_bit_depth = 0u8;
        let mut fps_estimate: Option<f64> = None;

        for span in spans {
            let nal_bytes = &stream[span.nal_offset..span.end_offset];
            let nt = span.header.nal_unit_type;

            match nt {
                NalUnitType::VpsNut => {
                    if let Err(e) = strip_emulation_prevention_into(&nal_bytes[2..], &mut scratch_rbsp)
                        .and_then(|()| parse_vps(&scratch_rbsp))
                        .and_then(|vps| {
                            let id = usize::from(vps.vps_id);
                            store.insert_vps(vps)?;
                            if let Some(slot) = raw_vps.get_mut(id) {
                                *slot = Some(nal_bytes.to_vec());
                            }
                            Ok(())
                        })
                    {
                        if !resilient {
                            return Err(e);
                        }
                    }
                }
                NalUnitType::SpsNut => {
                    if let Err(e) = strip_emulation_prevention_into(&nal_bytes[2..], &mut scratch_rbsp)
                        .and_then(|()| parse_sps(&scratch_rbsp))
                        .and_then(|sps| {
                            let id = usize::from(sps.sps_id);
                            active_width = sps.display_width;
                            active_height = sps.display_height;
                            active_bit_depth = sps.bit_depth_luma;
                            max_num_reorder_pics = max_num_reorder_pics.max(sps.max_num_reorder_pics);
                            if let Some(vui) = sps.vui_color.as_ref() {
                                if fps_estimate.is_none() {
                                    fps_estimate = vui.fps_estimate();
                                }
                            }
                            store.insert_sps(sps)?;
                            if let Some(slot) = raw_sps.get_mut(id) {
                                *slot = Some(nal_bytes.to_vec());
                            }
                            Ok(())
                        })
                    {
                        if !resilient {
                            return Err(e);
                        }
                    }
                }
                NalUnitType::PpsNut => {
                    if let Err(e) = strip_emulation_prevention_into(&nal_bytes[2..], &mut scratch_rbsp)
                        .and_then(|()| parse_pps(&scratch_rbsp))
                        .and_then(|pps| {
                            let id = usize::from(pps.pps_id);
                            store.insert_pps(pps)?;
                            if let Some(slot) = raw_pps.get_mut(id) {
                                *slot = Some(nal_bytes.to_vec());
                            }
                            Ok(())
                        })
                    {
                        if !resilient {
                            return Err(e);
                        }
                    }
                }
                NalUnitType::AudNut | NalUnitType::PrefixSeiNut => {
                    if pending_au_start.is_none() {
                        pending_au_start = Some(span.start_code_offset);
                    }
                }
                NalUnitType::SuffixSeiNut => {
                    if let Some(last) = entries.last_mut() {
                        last.byte_end = span.end_offset;
                    }
                }
                _ if nt.is_vcl() => {
                    if let Err(e) = strip_emulation_prevention_into(&nal_bytes[2..], &mut scratch_rbsp) {
                        if !resilient {
                            return Err(e);
                        }
                        pending_au_start = None;
                        continue;
                    }

                    let summary = match parse_slice_header_summary_from_rbsp(
                        nt,
                        &scratch_rbsp,
                        store.active_sps(),
                        store.active_pps(),
                    ) {
                        Ok(s) => {
                            if store.active_pps().is_some_and(|p| p.pps_id == s.pps_id) {
                                s
                            } else if let Some((pps_exact, sps_exact, _)) =
                                store.activate_for_pps(s.pps_id)
                            {
                                let sps_c = sps_exact.clone();
                                let pps_c = pps_exact.clone();
                                active_width = sps_c.display_width;
                                active_height = sps_c.display_height;
                                active_bit_depth = sps_c.bit_depth_luma;
                                max_num_reorder_pics = max_num_reorder_pics.max(sps_c.max_num_reorder_pics);
                                parse_slice_header_summary_from_rbsp(
                                    nt,
                                    &scratch_rbsp,
                                    Some(&sps_c),
                                    Some(&pps_c),
                                )?
                            } else {
                                s
                            }
                        }
                        Err(e) => {
                            if !resilient {
                                return Err(e);
                            }
                            pending_au_start = None;
                            continue;
                        }
                    };

                    if summary.first_slice_segment_in_pic {
                        let temporal_id = span.header.nuh_temporal_id_plus1.saturating_sub(1);
                        let poc = if let Some(sps) = store.active_sps() {
                            if let Some(lsb) = summary.pic_order_cnt_lsb {
                                poc_tracker.update(
                                    nt,
                                    temporal_id,
                                    lsb,
                                    sps.log2_max_pic_order_cnt_lsb,
                                )
                            } else if nt.is_idr() {
                                poc_tracker.update(nt, temporal_id, 0, 8)
                            } else {
                                entries.last().map_or(0, |e| e.poc.saturating_add(1))
                            }
                        } else {
                            entries.last().map_or(0, |e| e.poc.saturating_add(1))
                        };

                        let decode_index = entries.len();
                        let au_start = pending_au_start.take().unwrap_or(span.start_code_offset);

                        if nt.is_irap() || gops.is_empty() {
                            let param_set_nals = collect_param_sets(&raw_vps, &raw_sps, &raw_pps);
                            let gop_id = gops.len();
                            gops.push(GopRecord {
                                gop_id,
                                start_frame_index: decode_index,
                                frame_count: 1,
                                irap_byte_offset: au_start,
                                irap_type: nt,
                                irap_poc: poc,
                                param_set_nals,
                            });
                        } else if let Some(last_gop) = gops.last_mut() {
                            last_gop.frame_count = last_gop.frame_count.saturating_add(1);
                        }

                        let gop_id = gops.len().saturating_sub(1);
                        let pts_ticks = i64::try_from(decode_index)
                            .unwrap_or(i64::MAX)
                            .saturating_mul(pts_step_ticks);

                        entries.push(TimelineEntry {
                            decode_index,
                            gop_id,
                            poc,
                            pts_ticks,
                            nal_unit_type: nt,
                            slice_type: summary.slice_type,
                            is_irap: nt.is_irap(),
                            temporal_id,
                            byte_offset: au_start,
                            byte_end: span.end_offset,
                        });
                    } else if let Some(last) = entries.last_mut() {
                        last.byte_end = span.end_offset;
                    }
                    pending_au_start = None;
                }
                _ => {
                    pending_au_start = None;
                }
            }
        }

        Ok(Self {
            entries,
            gops,
            total_bytes: stream.len(),
            active_width,
            active_height,
            active_bit_depth,
            max_num_reorder_pics,
            fps_estimate,
            pts_step_ticks,
        })
    }

    /// Returns all indexed pictures in decode order.
    #[must_use]
    pub fn entries(&self) -> &[TimelineEntry] {
        &self.entries
    }

    /// Returns all indexed GOP anchor records.
    #[must_use]
    pub fn gops(&self) -> &[GopRecord] {
        &self.gops
    }

    /// Returns decode indices of all IRAP (`IDR`/`CRA`/`BLA`) keyframes.
    #[must_use]
    pub fn keyframe_indices(&self) -> Vec<usize> {
        self.entries
            .iter()
            .filter(|e| e.is_irap)
            .map(|e| e.decode_index)
            .collect()
    }

    /// Returns total coded pictures indexed.
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.entries.len()
    }

    /// Returns total indexed stream length in bytes.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Returns active display dimensions `(width, height)` observed in the sequence SPS, or `(0, 0)` if missing.
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.active_width, self.active_height)
    }

    /// Returns active sample bit depth observed in SPS, or `0` if missing.
    #[must_use]
    pub const fn bit_depth(&self) -> u8 {
        self.active_bit_depth
    }

    /// Returns maximum DPB display reorder count from SPS.
    #[must_use]
    pub const fn max_num_reorder_pics(&self) -> u32 {
        self.max_num_reorder_pics
    }

    /// Returns estimated FPS from VUI timing metadata when present.
    #[must_use]
    pub const fn fps_estimate(&self) -> Option<f64> {
        self.fps_estimate
    }

    /// Returns configured per-frame timestamp step in ticks.
    #[must_use]
    pub const fn pts_step_ticks(&self) -> i64 {
        self.pts_step_ticks
    }

    /// Returns the timeline entry at `decode_index`, or an out-of-range error.
    pub fn entry(&self, decode_index: usize) -> Result<&TimelineEntry> {
        self.entries.get(decode_index).ok_or_else(|| {
            H265Error::InvalidBitstream(format!(
                "frame index {decode_index} out of bounds (total {})",
                self.entries.len()
            ))
        })
    }

    /// Returns the GOP record for `gop_id`.
    pub fn gop(&self, gop_id: usize) -> Result<&GopRecord> {
        self.gops.get(gop_id).ok_or_else(|| {
            H265Error::InvalidBitstream(format!(
                "GOP index {gop_id} out of bounds (total {})",
                self.gops.len()
            ))
        })
    }

    /// Finds the nearest preceding IRAP GOP anchor for `decode_index`.
    #[must_use]
    pub fn nearest_irap_for_frame(&self, decode_index: usize) -> Option<&GopRecord> {
        let entry = self.entries.get(decode_index)?;
        self.gops.get(entry.gop_id)
    }

    /// Looks up the first entry matching `poc`, optionally scoped to a specific `gop_id`.
    #[must_use]
    pub fn find_entry_by_poc(&self, poc: i32, gop_id: Option<usize>) -> Option<&TimelineEntry> {
        self.entries.iter().find(|e| {
            e.poc == poc && gop_id.map_or(true, |gid| e.gop_id == gid)
        })
    }

    /// Finds the entry whose `pts_ticks` is closest to `target_pts_ticks` via binary search.
    #[must_use]
    pub fn find_nearest_by_pts(&self, target_pts_ticks: i64) -> Option<&TimelineEntry> {
        if self.entries.is_empty() {
            return None;
        }
        let pos = self
            .entries
            .partition_point(|e| e.pts_ticks < target_pts_ticks);
        if pos == 0 {
            self.entries.first()
        } else if pos >= self.entries.len() {
            self.entries.last()
        } else {
            let prev = &self.entries[pos - 1];
            let curr = &self.entries[pos];
            if target_pts_ticks.saturating_sub(prev.pts_ticks)
                <= curr.pts_ticks.saturating_sub(target_pts_ticks)
            {
                Some(prev)
            } else {
                Some(curr)
            }
        }
    }
}

fn collect_param_sets(
    raw_vps: &[Option<Vec<u8>>],
    raw_sps: &[Option<Vec<u8>>],
    raw_pps: &[Option<Vec<u8>>],
) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for slot in raw_vps.iter().flatten() {
        out.push(slot.clone());
    }
    for slot in raw_sps.iter().flatten() {
        out.push(slot.clone());
    }
    for slot in raw_pps.iter().flatten() {
        out.push(slot.clone());
    }
    out
}

/// Random-access HEVC frame scrubber seeking to arbitrary GOPs/POCs without linear full-stream decode.
///
/// Injects cached GOP `(VPS, SPS, PPS)` parameter sets before each IRAP seek so mid-stream jumps
/// succeed even when encoders disable repeating parameter sets at IDR keyframes.
pub struct FrameScrubber {
    decoder: HevcDecoder,
    cached_frame: Option<(usize, usize, VideoFrame)>,
}

impl FrameScrubber {
    /// Creates a new reusable [`FrameScrubber`] from `config`.
    pub fn new(config: DecoderConfig) -> Result<Self> {
        Ok(Self {
            decoder: HevcDecoder::new(config)?,
            cached_frame: None,
        })
    }

    /// Clears the last-frame cache and internal decoder state while retaining pooled allocations.
    pub fn reset(&mut self) {
        if let Some((_, _, frame)) = self.cached_frame.take() {
            self.decoder.recycle_frame(frame);
        }
        self.decoder.reset();
    }

    /// Returns the most recently scrubbed `decode_index`, if any.
    #[must_use]
    pub fn current_frame_index(&self) -> Option<usize> {
        self.cached_frame.as_ref().map(|(idx, _, _)| *idx)
    }

    /// Seeks to and decodes the exact picture at `decode_index` in `stream`.
    pub fn scrub_frame(
        &mut self,
        stream: &[u8],
        index: &TimelineIndex,
        decode_index: usize,
    ) -> Result<VideoFrame> {
        if let Some((cached_idx, cached_bytes, ref cached)) = self.cached_frame {
            if cached_idx == decode_index && cached_bytes == stream.len() {
                return Ok(cached.clone());
            }
        }

        let target = index.entry(decode_index)?;
        let gop = index.gop(target.gop_id)?;
        let gop_end_idx = gop
            .start_frame_index
            .saturating_add(gop.frame_count)
            .saturating_sub(1);
        let reorder = usize::try_from(index.max_num_reorder_pics()).unwrap_or(0);
        let feed_last_idx = decode_index.saturating_add(reorder).min(gop_end_idx);

        self.decoder.reset();
        // Inject cached VPS/SPS/PPS before feeding GOP IRAP slice so non-repeating streams seek cleanly.
        for param_nal in &gop.param_set_nals {
            self.decoder.push_nal(param_nal, target.pts_ticks)?;
        }

        for entry_idx in gop.start_frame_index..=feed_last_idx {
            let entry = index.entry(entry_idx)?;
            let end = entry.byte_end.min(stream.len());
            if entry.byte_offset < end {
                self.decoder
                    .push_stream(&stream[entry.byte_offset..end], NalFraming::AnnexB, entry.pts_ticks)?;
            }
        }
        self.decoder.flush()?;

        // Count how many pictures inside this GOP up to `target` share `target.poc` (normally 0 prior).
        let target_poc_ordinal = index.entries()[gop.start_frame_index..=decode_index]
            .iter()
            .filter(|e| e.poc == target.poc)
            .count()
            .saturating_sub(1);

        let mut matching_seen = 0usize;
        let mut selected: Option<VideoFrame> = None;
        let mut fallback: Option<VideoFrame> = None;

        while let Some(frame) = self.decoder.pop_frame() {
            if frame.poc == target.poc && selected.is_none() {
                if matching_seen == target_poc_ordinal {
                    selected = Some(frame);
                    continue;
                }
                matching_seen += 1;
            }
            if let Some(prev) = fallback.replace(frame) {
                self.decoder.recycle_frame(prev);
            }
        }

        let chosen = match (selected, fallback) {
            (Some(s), Some(f)) => {
                self.decoder.recycle_frame(f);
                s
            }
            (Some(s), None) => s,
            (None, Some(f)) => f,
            (None, None) => {
                return Err(H265Error::DecodeFailure(format!(
                    "scrubber decoded zero frames for target index {decode_index} (GOP {})",
                    gop.gop_id
                )));
            }
        };

        if let Some((_, _, old)) = self.cached_frame.replace((decode_index, stream.len(), chosen.clone())) {
            self.decoder.recycle_frame(old);
        }
        Ok(chosen)
    }

    /// Seeks to `decode_index`, converts it into `format`, and writes it into reusable `surface`.
    pub fn scrub_frame_into_surface(
        &mut self,
        stream: &[u8],
        index: &TimelineIndex,
        decode_index: usize,
        format: OutputFormat,
        dst_stride_bytes: Option<usize>,
        surface: &mut OutputSurface,
    ) -> Result<()> {
        let frame = self.scrub_frame(stream, index, decode_index)?;
        let required = frame.output_byte_len(format, dst_stride_bytes)?;
        if surface.data.len() < required {
            surface.data.resize(required, 0);
        }
        let (matrix, range) = self.decoder.color_conversion();
        let written = yuv_to_packed_strided(
            &frame,
            matrix,
            range,
            format,
            dst_stride_bytes,
            &mut surface.data,
        )?;
        surface.width = frame.width;
        surface.height = frame.height;
        surface.pts = frame.pts;
        surface.poc = frame.poc;
        surface.format = format;
        surface.stride_bytes = dst_stride_bytes.unwrap_or(0);
        surface.written_bytes = written;
        surface.is_hdr = frame.is_hdr;
        surface.hdr_metadata = frame.hdr_metadata;
        Ok(())
    }

    /// Seeks directly by Picture Order Count (`poc`) inside an optional `gop_id`.
    pub fn scrub_poc(
        &mut self,
        stream: &[u8],
        index: &TimelineIndex,
        poc: i32,
        gop_id: Option<usize>,
    ) -> Result<VideoFrame> {
        let entry = index.find_entry_by_poc(poc, gop_id).ok_or_else(|| {
            H265Error::InvalidBitstream(format!(
                "POC {poc} not found in timeline (gop {:?})",
                gop_id
            ))
        })?;
        self.scrub_frame(stream, index, entry.decode_index)
    }

    /// Seeks to the coded picture closest to `pts_ticks`.
    pub fn scrub_by_pts(
        &mut self,
        stream: &[u8],
        index: &TimelineIndex,
        pts_ticks: i64,
    ) -> Result<VideoFrame> {
        let entry = index.find_nearest_by_pts(pts_ticks).ok_or_else(|| {
            H265Error::InvalidBitstream("timeline index is empty".to_string())
        })?;
        self.scrub_frame(stream, index, entry.decode_index)
    }

    /// Overrides the YUV-to-RGB color matrix and sample swing used by `scrub_frame_into_surface`.
    pub fn set_color_conversion(&mut self, matrix: crate::color::ColorMatrix, range: crate::color::ColorRange) {
        self.decoder.set_color_conversion(matrix, range);
    }

    /// Sets error resilience mode on the underlying scrubber decoder.
    pub fn set_error_resilience(&mut self, mode: ErrorResilience) {
        self.decoder.set_error_resilience(mode);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_or_headerless_stream_builds_empty_timeline() {
        let idx = TimelineIndex::from_annex_b(&[]).expect("empty");
        assert_eq!(idx.frame_count(), 0);
        assert!(idx.gops().is_empty());
        assert!(idx.find_nearest_by_pts(100).is_none());
    }

    #[test]
    fn timeline_scans_synthetic_irap_and_trailing_slices() {
        // Synthetic IDR_W_RADL (type=19 -> 0x26 0x01) followed by TRAIL_R (type=1 -> 0x02 0x01)
        let stream = [
            0x00, 0x00, 0x00, 0x01, 0x26, 0x01, 0xAA, 0x00, 0x00, 0x01, 0x02, 0x01, 0xBB,
            0x00, 0x00, 0x00, 0x01, 0x26, 0x01, 0xCC,
        ];
        let idx = TimelineIndex::from_annex_b_with_pts_step(&stream, 3000).expect("timeline");
        assert_eq!(idx.frame_count(), 3);
        assert_eq!(idx.gops().len(), 2);
        assert_eq!(idx.keyframe_indices(), vec![0, 2]);
        assert_eq!(idx.entries()[1].gop_id, 0);
        assert_eq!(idx.entries()[1].pts_ticks, 3000);
        assert_eq!(idx.nearest_irap_for_frame(1).unwrap().gop_id, 0);
        assert_eq!(idx.nearest_irap_for_frame(2).unwrap().gop_id, 1);
        assert_eq!(idx.find_nearest_by_pts(2900).unwrap().decode_index, 1);
    }
}
