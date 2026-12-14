use crate::frame::VideoFrame;
use crate::nal::NalUnitType;

/// Reference status of a Decoded Picture Buffer (DPB) slot (ITU-T H.265 8.3.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefPicStatus {
    /// Picture is not currently referenced by any slice in the active coded video sequence.
    UnusedForReference,
    /// Picture is retained as a short-term reference picture.
    ShortTermReference,
    /// Picture is retained as a long-term reference picture.
    LongTermReference,
}

/// Single picture slot tracked inside [`Dpb`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DpbSlot {
    /// Decoded pixel planes and timing metadata.
    pub frame: VideoFrame,
    /// Full signed Picture Order Count (`PicOrderCntVal`).
    pub poc: i32,
    /// Temporal sub-layer identifier (`TemporalId` in `0..=6`).
    pub temporal_id: u8,
    /// Monotonic decode-order index assigned when inserted.
    pub decode_order: u64,
    /// Current RPS reference marking status.
    pub ref_status: RefPicStatus,
    /// Whether this picture still needs to be emitted in display order.
    pub needed_for_output: bool,
}

/// Decodes full Picture Order Count (POC) values across IDR resets and LSB wrap-arounds (ITU-T H.265 8.3.1).
#[derive(Debug, Clone, Default)]
pub struct PocTracker {
    prev_tid0_pic_order_cnt_msb: i64,
    prev_tid0_pic_order_cnt_lsb: i64,
    first_pic_after_irap: bool,
}

impl PocTracker {
    /// Creates a fresh POC tracker.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            prev_tid0_pic_order_cnt_msb: 0,
            prev_tid0_pic_order_cnt_lsb: 0,
            first_pic_after_irap: true,
        }
    }

    /// Resets tracked reference POC state.
    pub fn reset(&mut self) {
        self.prev_tid0_pic_order_cnt_msb = 0;
        self.prev_tid0_pic_order_cnt_lsb = 0;
        self.first_pic_after_irap = true;
    }

    /// Computes full signed `PicOrderCntVal` from a slice summary and `SpsInfo`.
    pub fn update(
        &mut self,
        nal_unit_type: NalUnitType,
        temporal_id: u8,
        pic_order_cnt_lsb: u32,
        log2_max_poc_lsb: u8,
    ) -> i32 {
        if nal_unit_type.is_idr() {
            self.prev_tid0_pic_order_cnt_msb = 0;
            self.prev_tid0_pic_order_cnt_lsb = 0;
            self.first_pic_after_irap = false;
            return 0;
        }

        let max_poc_lsb = 1i64 << u32::from(log2_max_poc_lsb.clamp(4, 16));
        let half = max_poc_lsb / 2;
        let lsb = i64::from(pic_order_cnt_lsb) % max_poc_lsb;

        let msb = if nal_unit_type.is_irap() && self.first_pic_after_irap {
            0
        } else if (lsb < self.prev_tid0_pic_order_cnt_lsb)
            && ((self.prev_tid0_pic_order_cnt_lsb - lsb) >= half)
        {
            self.prev_tid0_pic_order_cnt_msb.saturating_add(max_poc_lsb)
        } else if (lsb > self.prev_tid0_pic_order_cnt_lsb)
            && ((lsb - self.prev_tid0_pic_order_cnt_lsb) > half)
        {
            self.prev_tid0_pic_order_cnt_msb.saturating_sub(max_poc_lsb)
        } else {
            self.prev_tid0_pic_order_cnt_msb
        };

        let poc = msb.saturating_add(lsb);
        self.first_pic_after_irap = false;

        if temporal_id == 0
            && !nal_unit_type.is_rasl()
            && !matches!(nal_unit_type, NalUnitType::RadlN | NalUnitType::RadlR)
        {
            self.prev_tid0_pic_order_cnt_msb = msb;
            self.prev_tid0_pic_order_cnt_lsb = lsb;
        }

        i32::try_from(poc).unwrap_or(0)
    }
}

/// Decoded Picture Buffer (DPB) managing reference slots, RPS marking, IRAP flushes, and POC display bumping.
#[derive(Debug, Clone)]
pub struct Dpb {
    slots: Vec<DpbSlot>,
    max_dpb_size: usize,
    max_num_reorder_pics: usize,
    next_decode_order: u64,
}

impl Default for Dpb {
    fn default() -> Self {
        Self::new(16, 0)
    }
}

impl Dpb {
    /// Creates a DPB configured with maximum buffering capacity and reorder depth (`<= 16`).
    #[must_use]
    pub fn new(max_dpb_size: usize, max_num_reorder_pics: usize) -> Self {
        Self {
            slots: Vec::with_capacity(max_dpb_size.clamp(1, 16)),
            max_dpb_size: max_dpb_size.clamp(1, 16),
            max_num_reorder_pics: max_num_reorder_pics.min(16),
            next_decode_order: 0,
        }
    }

    /// Updates DPB capacity and reorder depth when SPS parameters change.
    pub fn reconfigure(&mut self, max_dpb_size: usize, max_num_reorder_pics: usize) {
        self.max_dpb_size = max_dpb_size.clamp(1, 16);
        self.max_num_reorder_pics = max_num_reorder_pics.min(self.max_dpb_size);
    }

    /// Clears all buffered slots and resets decode sequence numbering.
    pub fn clear(&mut self) {
        self.slots.clear();
        self.next_decode_order = 0;
    }

    /// Returns the number of slots currently retained in the DPB.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns true if no pictures are currently stored in the DPB.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Marks all existing reference pictures as unused for reference (e.g., on IRAP).
    pub fn mark_all_unused(&mut self) {
        for slot in &mut self.slots {
            slot.ref_status = RefPicStatus::UnusedForReference;
        }
        self.prune_unused_non_output();
    }

    /// Applies Reference Picture Set (RPS) marking given active short-term and long-term reference POCs.
    pub fn apply_rps_marking(&mut self, short_term_pocs: &[i32], long_term_pocs: &[i32]) {
        for slot in &mut self.slots {
            if long_term_pocs.contains(&slot.poc) {
                slot.ref_status = RefPicStatus::LongTermReference;
            } else if short_term_pocs.contains(&slot.poc) {
                slot.ref_status = RefPicStatus::ShortTermReference;
            } else {
                slot.ref_status = RefPicStatus::UnusedForReference;
            }
        }
        self.prune_unused_non_output();
    }

    /// Handles IRAP picture arrival (`no_output_of_prior_pics` drains prior pictures or bumps them).
    pub fn handle_irap(&mut self, no_output_of_prior_pics: bool) -> Vec<VideoFrame> {
        let mut drained = Vec::new();
        if no_output_of_prior_pics {
            self.slots.clear();
        } else {
            self.mark_all_unused();
            while let Some(frame) = self.pop_lowest_poc_output() {
                drained.push(frame);
            }
        }
        drained
    }

    /// Inserts a newly decoded picture into the DPB and bumps any frames ready for display order.
    pub fn insert_picture(
        &mut self,
        frame: VideoFrame,
        temporal_id: u8,
        is_reference: bool,
        needed_for_output: bool,
    ) -> Vec<VideoFrame> {
        let poc = frame.poc;
        let decode_order = self.next_decode_order;
        self.next_decode_order = self.next_decode_order.saturating_add(1);

        self.slots.push(DpbSlot {
            frame,
            poc,
            temporal_id,
            decode_order,
            ref_status: if is_reference {
                RefPicStatus::ShortTermReference
            } else {
                RefPicStatus::UnusedForReference
            },
            needed_for_output,
        });

        self.bump_ready_outputs()
    }

    /// Bumps pictures out in ascending POC order whenever buffered outputs exceed `max_num_reorder_pics`
    /// or total slots exceed `max_dpb_size`.
    pub fn bump_ready_outputs(&mut self) -> Vec<VideoFrame> {
        let mut ready = Vec::new();
        loop {
            let output_count = self.slots.iter().filter(|s| s.needed_for_output).count();
            if output_count <= self.max_num_reorder_pics && self.slots.len() <= self.max_dpb_size {
                break;
            }
            if let Some(frame) = self.pop_lowest_poc_output() {
                ready.push(frame);
            } else {
                self.prune_oldest_unused();
                break;
            }
        }
        ready
    }

    /// Drains all remaining output pictures in ascending POC order (at EOS or sequence reset).
    pub fn drain_all_outputs(&mut self) -> Vec<VideoFrame> {
        let mut out = Vec::new();
        while let Some(frame) = self.pop_lowest_poc_output() {
            out.push(frame);
        }
        self.prune_unused_non_output();
        out
    }

    /// Returns POCs of all active reference pictures (`ShortTermReference` or `LongTermReference`).
    #[must_use]
    pub fn active_reference_pocs(&self) -> Vec<i32> {
        self.slots
            .iter()
            .filter(|s| s.ref_status != RefPicStatus::UnusedForReference)
            .map(|s| s.poc)
            .collect()
    }

    fn pop_lowest_poc_output(&mut self) -> Option<VideoFrame> {
        let best_idx = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.needed_for_output)
            .min_by_key(|(_, s)| (s.poc, s.decode_order))
            .map(|(i, _)| i)?;

        let frame = if self.slots[best_idx].ref_status == RefPicStatus::UnusedForReference {
            self.slots.swap_remove(best_idx).frame
        } else {
            self.slots[best_idx].needed_for_output = false;
            self.slots[best_idx].frame.clone()
        };
        self.prune_unused_non_output();
        Some(frame)
    }

    fn prune_unused_non_output(&mut self) {
        self.slots.retain(|s| {
            s.needed_for_output || s.ref_status != RefPicStatus::UnusedForReference
        });
    }

    fn prune_oldest_unused(&mut self) {
        if self.slots.len() > self.max_dpb_size {
            if let Some((idx, _)) = self
                .slots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.decode_order)
            {
                self.slots.swap_remove(idx);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{ChromaSubsampling, PixelPlanes};

    fn dummy_frame(poc: i32, pts: i64) -> VideoFrame {
        VideoFrame {
            width: 2,
            height: 2,
            y_stride: 2,
            chroma_stride: 1,
            chroma_width: 1,
            chroma_height: 1,
            bit_depth: 8,
            subsampling: ChromaSubsampling::Yuv420,
            poc,
            pts,
            is_hdr: false,
            hdr_metadata: None,
            sar: (1, 1),
            planes: PixelPlanes::U8 {
                y: vec![16; 4],
                u: vec![128; 1],
                v: vec![128; 1],
            },
        }
    }

    #[test]
    fn reorders_b_frames_into_ascending_poc_display_order() {
        let mut dpb = Dpb::new(6, 2);
        // Decode order: I(POC 0), P(POC 4), B(POC 2), B(POC 1), B(POC 3)
        let mut emitted = Vec::new();
        emitted.extend(dpb.insert_picture(dummy_frame(0, 0), 0, true, true));
        emitted.extend(dpb.insert_picture(dummy_frame(4, 40), 0, true, true));
        emitted.extend(dpb.insert_picture(dummy_frame(2, 20), 1, true, true));
        emitted.extend(dpb.insert_picture(dummy_frame(1, 10), 2, false, true));
        emitted.extend(dpb.insert_picture(dummy_frame(3, 30), 2, false, true));
        emitted.extend(dpb.drain_all_outputs());

        let pocs: Vec<i32> = emitted.into_iter().map(|f| f.poc).collect();
        assert_eq!(pocs, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn rps_marking_and_irap_no_output_flush_work() {
        let mut dpb = Dpb::new(4, 1);
        dpb.insert_picture(dummy_frame(0, 0), 0, true, true);
        dpb.insert_picture(dummy_frame(4, 40), 0, true, true);
        dpb.apply_rps_marking(&[4], &[]);
        assert_eq!(dpb.active_reference_pocs(), vec![4]);

        let dropped = dpb.handle_irap(true);
        assert!(dropped.is_empty());
        assert!(dpb.is_empty());
    }
}
