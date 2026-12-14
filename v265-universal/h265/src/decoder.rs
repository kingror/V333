use std::collections::VecDeque;

use rust_h265::{parse_annex_b, DecodeError, Decoder, Frame, PixelData};

use crate::color::{yuv_to_nv12, yuv_to_rgb888, yuv_to_rgba8888, ColorMatrix, ColorRange};
use crate::error::{H265Error, Result};
use crate::frame::{ChromaSubsampling, PixelPlanes, VideoFrame};
use crate::nal::{extract_annex_b_nals, extract_length_prefixed_nals, NalUnitType, RawNal};
use crate::param_sets::{parse_pps, parse_sps, parse_vps, PpsInfo, SpsInfo, VpsInfo};

const MAX_QUEUED_FRAMES: usize = 32;
const MAX_QUEUED_FRAME_BYTES: usize = 128 * 1024 * 1024;

/// NAL unit stream framing format expected by [`HevcDecoder::push_stream`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NalFraming {
    /// Annex-B start codes (`0x000001` or `0x00000001`).
    AnnexB,
    /// Container length-prefixed NALs (`1`, `2`, or `4` big-endian length bytes).
    LengthPrefixed { length_size: u8 },
}

/// Configuration bounds and rendering preferences for [`HevcDecoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecoderConfig {
    /// Maximum permitted display width (guards against OOM from malformed SPS).
    pub max_width: u32,
    /// Maximum permitted display height (guards against OOM from malformed SPS).
    pub max_height: u32,
    /// Maximum buffered decoded frames held in the output queue.
    pub max_queued_frames: usize,
    /// Number of worker threads (`0` = single-threaded; ignored on `wasm32`).
    pub threads: usize,
    /// Default color matrix used by `pop_rgba_frame` / `pop_rgb_frame`.
    pub color_matrix: ColorMatrix,
    /// Default sample swing used by `pop_rgba_frame` / `pop_rgb_frame`.
    pub color_range: ColorRange,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            max_width: 8192,
            max_height: 4320,
            max_queued_frames: MAX_QUEUED_FRAMES,
            threads: 0,
            color_matrix: ColorMatrix::Bt709,
            color_range: ColorRange::Limited,
        }
    }
}

/// Telemetry counters describing parsed parameter sets and decoded pictures.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DecoderStats {
    pub nals_fed: u64,
    pub frames_decoded: u64,
    pub vps_count: u64,
    pub sps_count: u64,
    pub pps_count: u64,
    pub active_width: u32,
    pub active_height: u32,
    pub active_bit_depth: u8,
}

/// Stateful pure-Rust H.265 / HEVC decoder with parameter-set validation and display reordering.
pub struct HevcDecoder {
    config: DecoderConfig,
    inner: Decoder,
    pending_frames: VecDeque<VideoFrame>,
    pending_bytes: usize,
    pending_pts: VecDeque<i64>,
    last_vps: Option<VpsInfo>,
    last_sps: Option<SpsInfo>,
    last_pps: Option<PpsInfo>,
    stats: DecoderStats,
}

impl HevcDecoder {
    /// Creates a new decoder configured for display-ordered frame output.
    pub fn new(config: DecoderConfig) -> Result<Self> {
        if config.max_width == 0 || config.max_height == 0 {
            return Err(H265Error::InvalidDimensions(
                "max_width and max_height must be non-zero".to_string(),
            ));
        }
        if config.max_queued_frames == 0 {
            return Err(H265Error::InvalidDimensions(
                "max_queued_frames must be at least 1".to_string(),
            ));
        }
        let inner = build_inner_decoder(config.threads);
        Ok(Self {
            config,
            inner,
            pending_frames: VecDeque::new(),
            pending_bytes: 0,
            pending_pts: VecDeque::new(),
            last_vps: None,
            last_sps: None,
            last_pps: None,
            stats: DecoderStats::default(),
        })
    }

    /// Resets all decoder state, reference buffers, and queued frames.
    pub fn reset(&mut self) {
        self.inner = build_inner_decoder(self.config.threads);
        self.pending_frames.clear();
        self.pending_bytes = 0;
        self.pending_pts.clear();
        self.last_vps = None;
        self.last_sps = None;
        self.last_pps = None;
        self.stats = DecoderStats::default();
    }

    /// Feeds an encoded H.265 packet or elementary stream using the selected `framing`.
    pub fn push_stream(&mut self, data: &[u8], framing: NalFraming, pts: i64) -> Result<usize> {
        if data.is_empty() {
            return Ok(0);
        }

        let nals = match framing {
            NalFraming::AnnexB => extract_annex_b_nals(data)?,
            NalFraming::LengthPrefixed { length_size } => {
                extract_length_prefixed_nals(data, usize::from(length_size))?
            }
        };

        let mut fed = 0usize;
        for nal in &nals {
            if nal.header.nal_unit_type.is_vcl() {
                self.pending_pts.push_back(pts);
            }
            self.push_validated_nal(nal)?;
            fed += 1;
        }
        Ok(fed)
    }

    /// Feeds a single NAL unit (starting at the 2-byte NAL header, without start code).
    pub fn push_nal(&mut self, nal_bytes: &[u8], pts: i64) -> Result<()> {
        let header = crate::nal::NalHeader::parse(nal_bytes)?;
        let raw = RawNal {
            header,
            data: nal_bytes.to_vec(),
        };
        if raw.header.nal_unit_type.is_vcl() {
            self.pending_pts.push_back(pts);
        }
        self.push_validated_nal(&raw)
    }

    /// Flushes any reordered frames remaining in the DPB at end-of-stream.
    pub fn flush(&mut self) -> Result<()> {
        while let Some(raw_frame) = self.inner.flush() {
            self.enqueue_converted_frame(raw_frame)?;
        }
        if let Some(err) = self.drain_first_error() {
            return Err(err);
        }
        Ok(())
    }

    /// Returns the number of decoded frames waiting in the output queue.
    #[must_use]
    pub fn queued_frame_count(&self) -> usize {
        self.pending_frames.len()
    }

    /// Pops the next decoded planar YUV frame in display order.
    pub fn pop_frame(&mut self) -> Option<VideoFrame> {
        let frame = self.pending_frames.pop_front()?;
        self.pending_bytes = self.pending_bytes.saturating_sub(frame.approx_byte_size());
        Some(frame)
    }

    /// Pops the next decoded frame and converts it directly into packed RGBA8888.
    pub fn pop_rgba_frame(&mut self, out_rgba: &mut [u8]) -> Result<Option<(u32, u32, i64)>> {
        let Some(frame) = self.pending_frames.front() else {
            return Ok(None);
        };
        let dims = (frame.width, frame.height, frame.pts);
        yuv_to_rgba8888(
            frame,
            self.config.color_matrix,
            self.config.color_range,
            out_rgba,
        )?;
        let popped = self.pop_frame();
        debug_assert!(popped.is_some());
        Ok(Some(dims))
    }

    /// Pops the next decoded frame and converts it directly into packed RGB888.
    pub fn pop_rgb_frame(&mut self, out_rgb: &mut [u8]) -> Result<Option<(u32, u32, i64)>> {
        let Some(frame) = self.pending_frames.front() else {
            return Ok(None);
        };
        let dims = (frame.width, frame.height, frame.pts);
        yuv_to_rgb888(
            frame,
            self.config.color_matrix,
            self.config.color_range,
            out_rgb,
        )?;
        let popped = self.pop_frame();
        debug_assert!(popped.is_some());
        Ok(Some(dims))
    }

    /// Pops the next decoded frame and converts it directly into NV12.
    pub fn pop_nv12_frame(&mut self, out_nv12: &mut [u8]) -> Result<Option<(u32, u32, i64)>> {
        let Some(frame) = self.pending_frames.front() else {
            return Ok(None);
        };
        let dims = (frame.width, frame.height, frame.pts);
        yuv_to_nv12(frame, out_nv12)?;
        let popped = self.pop_frame();
        debug_assert!(popped.is_some());
        Ok(Some(dims))
    }

    /// Returns a snapshot of current decoder statistics.
    #[must_use]
    pub fn stats(&self) -> DecoderStats {
        self.stats.clone()
    }

    /// Returns the most recently parsed SPS metadata, if any.
    #[must_use]
    pub fn active_sps(&self) -> Option<&SpsInfo> {
        self.last_sps.as_ref()
    }

    /// Returns the most recently parsed VPS metadata, if any.
    #[must_use]
    pub fn active_vps(&self) -> Option<&VpsInfo> {
        self.last_vps.as_ref()
    }

    /// Returns the most recently parsed PPS metadata, if any.
    #[must_use]
    pub fn active_pps(&self) -> Option<&PpsInfo> {
        self.last_pps.as_ref()
    }

    /// Updates default color conversion matrix and range for subsequent `pop_*` calls.
    pub fn set_color_conversion(&mut self, matrix: ColorMatrix, range: ColorRange) {
        self.config.color_matrix = matrix;
        self.config.color_range = range;
    }

    fn push_validated_nal(&mut self, nal: &RawNal) -> Result<()> {
        match nal.header.nal_unit_type {
            NalUnitType::VpsNut => {
                let rbsp = nal.rbsp_payload()?;
                let vps = parse_vps(&rbsp)?;
                self.last_vps = Some(vps);
                self.stats.vps_count = self.stats.vps_count.saturating_add(1);
            }
            NalUnitType::SpsNut => {
                let rbsp = nal.rbsp_payload()?;
                let sps = parse_sps(&rbsp)?;
                if sps.display_width > self.config.max_width
                    || sps.display_height > self.config.max_height
                {
                    return Err(H265Error::InvalidParameterSet(format!(
                        "SPS dimensions {}x{} exceed configured maximum {}x{}",
                        sps.display_width,
                        sps.display_height,
                        self.config.max_width,
                        self.config.max_height
                    )));
                }
                self.stats.active_width = sps.display_width;
                self.stats.active_height = sps.display_height;
                self.stats.active_bit_depth = sps.bit_depth_luma;
                self.last_sps = Some(sps);
                self.stats.sps_count = self.stats.sps_count.saturating_add(1);
            }
            NalUnitType::PpsNut => {
                let rbsp = nal.rbsp_payload()?;
                let pps = parse_pps(&rbsp)?;
                self.last_pps = Some(pps);
                self.stats.pps_count = self.stats.pps_count.saturating_add(1);
            }
            _ => {}
        }

        let mut annex_b = Vec::with_capacity(nal.data.len().saturating_add(4));
        annex_b.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        annex_b.extend_from_slice(&nal.data);

        for unit in parse_annex_b(&annex_b) {
            self.inner.decode_nal(&unit).map_err(map_decode_error)?;
        }

        self.stats.nals_fed = self.stats.nals_fed.saturating_add(1);
        self.drain_inner_outputs()?;
        Ok(())
    }

    fn drain_inner_outputs(&mut self) -> Result<()> {
        while let Some(raw_frame) = self.inner.next_output() {
            self.enqueue_converted_frame(raw_frame)?;
        }
        if let Some(err) = self.drain_first_error() {
            return Err(err);
        }
        Ok(())
    }

    fn drain_first_error(&mut self) -> Option<H265Error> {
        let mut first: Option<H265Error> = None;
        while let Some(err) = self.inner.next_error() {
            if first.is_none() {
                first = Some(map_decode_error(err));
            }
        }
        first
    }

    fn enqueue_converted_frame(&mut self, frame: Frame) -> Result<()> {
        let converted = convert_rust_h265_frame(frame, self.pending_pts.pop_front().unwrap_or(0))?;
        let byte_size = converted.approx_byte_size();

        if !self.pending_frames.is_empty()
            && (self.pending_frames.len() >= self.config.max_queued_frames
                || self.pending_bytes.saturating_add(byte_size) > MAX_QUEUED_FRAME_BYTES)
        {
            return Err(H265Error::QueueLimitExceeded(
                "pop queued frames before pushing more bitstreams".to_string(),
            ));
        }

        self.stats.active_width = converted.width;
        self.stats.active_height = converted.height;
        self.stats.active_bit_depth = converted.bit_depth;
        self.stats.frames_decoded = self.stats.frames_decoded.saturating_add(1);
        self.pending_bytes = self.pending_bytes.saturating_add(byte_size);
        self.pending_frames.push_back(converted);
        Ok(())
    }
}

fn build_inner_decoder(threads: usize) -> Decoder {
    let base = Decoder::new().with_display_order();
    #[cfg(not(target_arch = "wasm32"))]
    {
        if threads > 1 {
            return base.with_threads(threads);
        }
    }
    let _ = threads;
    base
}

fn convert_rust_h265_frame(frame: Frame, pts: i64) -> Result<VideoFrame> {
    let subsampling = match frame.chroma_format_idc {
        0 => ChromaSubsampling::Mono,
        1 => ChromaSubsampling::Yuv420,
        2 => ChromaSubsampling::Yuv422,
        3 => ChromaSubsampling::Yuv444,
        other => {
            return Err(H265Error::Unsupported(format!(
                "unsupported chroma_format_idc {other}"
            )));
        }
    };

    let (cw, ch) = subsampling.chroma_dimensions(frame.width, frame.height);
    let y_stride = usize::try_from(frame.width)
        .map_err(|_| H265Error::InvalidDimensions("frame width exceeds usize".to_string()))?;
    let chroma_stride = usize::try_from(cw)
        .map_err(|_| H265Error::InvalidDimensions("chroma width exceeds usize".to_string()))?;

    let planes = match (frame.y, frame.u, frame.v) {
        (PixelData::U8(y), PixelData::U8(u), PixelData::U8(v)) => PixelPlanes::U8 { y, u, v },
        (PixelData::U16(y), PixelData::U16(u), PixelData::U16(v)) => PixelPlanes::U16 { y, u, v },
        _ => {
            return Err(H265Error::DecodeFailure(
                "decoded YUV planes have inconsistent sample types".to_string(),
            ));
        }
    };

    let vf = VideoFrame {
        width: frame.width,
        height: frame.height,
        y_stride,
        chroma_stride,
        chroma_width: cw,
        chroma_height: ch,
        bit_depth: frame.bit_depth,
        subsampling,
        poc: frame.pic_order_cnt,
        pts,
        planes,
    };
    vf.validate()?;
    Ok(vf)
}

fn map_decode_error(err: DecodeError) -> H265Error {
    match err {
        DecodeError::Unsupported(msg) => H265Error::Unsupported(msg.to_string()),
        DecodeError::ResourceLimit(msg) => H265Error::QueueLimitExceeded(msg.to_string()),
        other => H265Error::DecodeFailure(other.to_string()),
    }
}
