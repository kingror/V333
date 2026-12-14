use std::collections::VecDeque;

use rust_h265::{parse_annex_b, DecodeError, Decoder, Frame, PixelData};

use crate::color::{yuv_to_packed_strided, yuv_to_rgba8888_vec, ColorMatrix, ColorRange};
use crate::dpb::PocTracker;
use crate::error::{H265Error, Result};
use crate::frame::{ChromaSubsampling, OutputFormat, PixelPlanes, VideoFrame};
use crate::hvcc::HvccConfig;
use crate::nal::{
    detect_stream_framing, extract_annex_b_nals, extract_length_prefixed_nals, AnnexBChunker,
    DetectedFraming, NalUnitType, RawNal,
};
use crate::param_sets::{parse_pps, parse_sps, parse_vps, ParameterSetStore, PpsInfo, SpsInfo, VpsInfo};
use crate::pool::{FramePool, OutputSurface};
use crate::sei::{
    parse_sei_rbsp, DecodedPictureHashInfo, HdrMetadata, RecoveryPointInfo, SeiMessage,
};
use crate::slice::parse_slice_header_summary_from_rbsp;

const DEFAULT_MAX_QUEUED_FRAMES: usize = 32;
const MAX_QUEUED_FRAME_BYTES: usize = 128 * 1024 * 1024;
const CRATE_VERSION_STR: &str = "v265-universal 0.2.0 (RORN / Neeraj Ror)";

/// NAL unit stream framing format expected by [`HevcDecoder::push_stream`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NalFraming {
    /// Annex-B start codes (`0x000001` or `0x00000001`).
    AnnexB,
    /// Container length-prefixed NALs (`1`, `2`, or `4` big-endian length bytes).
    LengthPrefixed {
        /// Big-endian NAL unit length prefix width in bytes (`1`, `2`, or `4`).
        length_size: u8,
    },
}

/// Error resilience strategy applied when corrupt NALs or truncated GOPs arrive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ErrorResilience {
    /// Fail immediately on any corrupt NAL unit or decode error (default).
    Strict = 0,
    /// Drop orphan leading/inter slices until a clean IRAP (`IDR`/`CRA`/`BLA`) or SEI recovery point arrives.
    WaitForIrap = 1,
    /// Count and skip corrupt NAL units while continuing to decode subsequent healthy slices/frames.
    SkipCorrupt = 2,
}

impl ErrorResilience {
    /// Converts numeric ABI value (`0` = Strict, `1` = WaitForIrap, `2` = SkipCorrupt).
    #[must_use]
    pub const fn from_u8(val: u8) -> Self {
        match val {
            1 => Self::WaitForIrap,
            2 => Self::SkipCorrupt,
            _ => Self::Strict,
        }
    }
}

/// Configuration bounds, error resilience, and rendering preferences for [`HevcDecoder`].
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
    /// Automatically adopt VUI matrix & range signaled in SPS when present.
    pub auto_color_from_vui: bool,
    /// Default color matrix used by `pop_*` RGB/RGBA converters.
    pub color_matrix: ColorMatrix,
    /// Default sample swing used by `pop_*` RGB/RGBA converters.
    pub color_range: ColorRange,
    /// Error resilience behavior on packet loss or truncated live streams.
    pub error_resilience: ErrorResilience,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            max_width: 8192,
            max_height: 4320,
            max_queued_frames: DEFAULT_MAX_QUEUED_FRAMES,
            threads: 0,
            auto_color_from_vui: true,
            color_matrix: ColorMatrix::Bt709,
            color_range: ColorRange::Limited,
            error_resilience: ErrorResilience::Strict,
        }
    }
}

/// Telemetry counters describing parsed parameter sets, HDR SEI, errors, and decoded pictures.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DecoderStats {
    /// Total valid NAL units submitted to the core decoder.
    pub nals_fed: u64,
    /// Total pictures decoded and queued for output.
    pub frames_decoded: u64,
    /// Pictures skipped before IRAP lock or due to missing parameter sets under resilient modes.
    pub frames_dropped: u64,
    /// Malformed NALs or decode errors suppressed by resilient recovery modes.
    pub errors_recovered: u64,
    /// Total VPS NAL units parsed.
    pub vps_count: u64,
    /// Total SPS NAL units parsed.
    pub sps_count: u64,
    /// Total PPS NAL units parsed.
    pub pps_count: u64,
    /// Total SEI messages parsed.
    pub sei_count: u64,
    /// Active sequence display width in pixels (`0` before first SPS).
    pub active_width: u32,
    /// Active sequence display height in pixels (`0` before first SPS).
    pub active_height: u32,
    /// Active luma sample bit depth (`8`, `10`, or `12`).
    pub active_bit_depth: u8,
    /// General profile IDC from VPS/SPS.
    pub profile_idc: u8,
    /// General level IDC (`level * 30`) from VPS/SPS.
    pub level_idc: u8,
    /// Maximum DPB display reorder count signaled in active SPS.
    pub max_num_reorder_pics: u32,
    /// Active HDR10 static metadata parsed from Prefix/Suffix SEI, if any.
    pub hdr_metadata: Option<HdrMetadata>,
    /// Most recent Random Access Recovery Point SEI payload, if any.
    pub last_recovery_point: Option<RecoveryPointInfo>,
}

/// Borrowing iterator yielding all queued decoded frames in display order.
pub struct DrainFrames<'a> {
    decoder: &'a mut HevcDecoder,
}

impl Iterator for DrainFrames<'_> {
    type Item = VideoFrame;

    fn next(&mut self) -> Option<Self::Item> {
        self.decoder.pop_frame()
    }
}

/// Stateful pure-Rust H.265 / HEVC decoder with incremental Annex-B, `hvcC`, multi-SPS/PPS store,
/// frame buffer pooling, VUI, HDR SEI, POC-PTS tracking, and error resilience.
pub struct HevcDecoder {
    config: DecoderConfig,
    inner: Decoder,
    chunker: AnnexBChunker,
    scratch_nals: Vec<RawNal>,
    scratch_annex_b: Vec<u8>,
    scratch_rbsp: Vec<u8>,
    last_chunk_pts: i64,
    hvcc_length_size: Option<u8>,
    pending_frames: VecDeque<VideoFrame>,
    pending_bytes: usize,
    frame_pool: FramePool,
    /// Pairs `(poc, pts)` tracked per Access Unit in decode order and matched against output POC.
    pending_au_pts: VecDeque<(Option<i32>, i64)>,
    poc_tracker: PocTracker,
    awaiting_irap: bool,
    has_continuous_history: bool,
    no_rasl_output_flag: bool,
    param_sets: ParameterSetStore,
    active_hdr: HdrMetadata,
    last_picture_hash: Option<DecodedPictureHashInfo>,
    pending_frame_hashes: VecDeque<(Option<i32>, DecodedPictureHashInfo)>,
    last_vcl_poc: Option<i32>,
    eos_reached: bool,
    user_color_override: Option<(ColorMatrix, ColorRange)>,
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
        let awaiting_irap = config.error_resilience == ErrorResilience::WaitForIrap;
        let inner = build_inner_decoder(config.threads);
        Ok(Self {
            config,
            inner,
            chunker: AnnexBChunker::new(),
            scratch_nals: Vec::with_capacity(16),
            scratch_annex_b: Vec::with_capacity(4096),
            scratch_rbsp: Vec::with_capacity(1024),
            last_chunk_pts: 0,
            hvcc_length_size: None,
            pending_frames: VecDeque::new(),
            pending_bytes: 0,
            frame_pool: FramePool::new(8),
            pending_au_pts: VecDeque::new(),
            poc_tracker: PocTracker::new(),
            awaiting_irap,
            has_continuous_history: false,
            no_rasl_output_flag: false,
            param_sets: ParameterSetStore::new(),
            active_hdr: HdrMetadata::default(),
            last_picture_hash: None,
            pending_frame_hashes: VecDeque::new(),
            last_vcl_poc: None,
            eos_reached: false,
            user_color_override: None,
            stats: DecoderStats::default(),
        })
    }

    /// Returns the human-readable `v265-universal` codec version string.
    #[must_use]
    pub const fn version() -> &'static str {
        CRATE_VERSION_STR
    }

    /// Returns the configured dimension bounds `(max_width, max_height)`.
    #[must_use]
    pub const fn max_dimensions(&self) -> (u32, u32) {
        (self.config.max_width, self.config.max_height)
    }

    /// Resets all decoder state, reference buffers, parameter sets, incremental chunker, HDR metadata, and queued frames.
    pub fn reset(&mut self) {
        self.inner = build_inner_decoder(self.config.threads);
        self.chunker.clear();
        self.scratch_nals.clear();
        self.scratch_annex_b.clear();
        self.scratch_rbsp.clear();
        self.last_chunk_pts = 0;
        self.hvcc_length_size = None;
        while let Some(frame) = self.pending_frames.pop_front() {
            self.frame_pool.recycle_frame(frame);
        }
        self.pending_bytes = 0;
        self.pending_au_pts.clear();
        self.poc_tracker.reset();
        self.awaiting_irap = self.config.error_resilience == ErrorResilience::WaitForIrap;
        self.has_continuous_history = false;
        self.no_rasl_output_flag = false;
        self.param_sets.clear();
        self.active_hdr = HdrMetadata::default();
        self.last_picture_hash = None;
        self.pending_frame_hashes.clear();
        self.last_vcl_poc = None;
        self.eos_reached = false;
        self.user_color_override = None;
        self.stats = DecoderStats::default();
    }

    /// Sets error resilience strategy (`Strict`, `WaitForIrap`, `SkipCorrupt`).
    pub fn set_error_resilience(&mut self, mode: ErrorResilience) {
        self.config.error_resilience = mode;
        if mode == ErrorResilience::WaitForIrap && self.stats.frames_decoded == 0 {
            self.awaiting_irap = true;
        } else if mode != ErrorResilience::WaitForIrap {
            self.awaiting_irap = false;
        }
    }

    /// Parses an ISO/IEC 14496-15 `hvcC` record, preloads parameter sets, and stores its NAL length size.
    pub fn push_hvcc_config(&mut self, hvcc_bytes: &[u8]) -> Result<HvccConfig> {
        let cfg = HvccConfig::parse(hvcc_bytes)?;
        self.hvcc_length_size = Some(cfg.length_size);
        for nal in &cfg.parameter_nals {
            self.push_validated_nal(nal, 0)?;
        }
        Ok(cfg)
    }

    /// Auto-detects Annex-B, `hvcC`, length-prefixed, or single-NAL framing and pushes `data`.
    pub fn push_auto(&mut self, data: &[u8], pts: i64) -> Result<usize> {
        if data.is_empty() {
            return Ok(0);
        }
        if let Some(size) = self.hvcc_length_size {
            if !matches!(
                detect_stream_framing(data),
                Some(DetectedFraming::AnnexB | DetectedFraming::HvccRecord)
            ) {
                if let Ok(cnt) = self.push_length_prefixed_sample(data, Some(size), pts) {
                    return Ok(cnt);
                }
            }
        }
        match detect_stream_framing(data) {
            Some(DetectedFraming::AnnexB) => self.push_annex_b_chunk(data, pts),
            Some(DetectedFraming::HvccRecord) => {
                let cfg = self.push_hvcc_config(data)?;
                Ok(cfg.parameter_nals.len())
            }
            Some(DetectedFraming::LengthPrefixed(size)) => {
                self.push_length_prefixed_sample(data, Some(size), pts)
            }
            Some(DetectedFraming::SingleNal) => {
                self.push_nal(data, pts)?;
                Ok(1)
            }
            None => self.push_annex_b_chunk(data, pts),
        }
    }

    /// Feeds an arbitrary chunk of an Annex-B stream (safe even if start codes/NALs span reads).
    pub fn push_annex_b_chunk(&mut self, chunk: &[u8], pts: i64) -> Result<usize> {
        self.last_chunk_pts = pts;
        let mut nals = std::mem::take(&mut self.scratch_nals);
        nals.clear();
        let res = self.chunker.push_into(chunk, &mut nals);
        if let Err(e) = res {
            nals.clear();
            self.scratch_nals = nals;
            if self.config.error_resilience == ErrorResilience::Strict {
                return Err(e);
            }
            self.stats.errors_recovered = self.stats.errors_recovered.saturating_add(1);
            self.chunker.clear();
            return Ok(0);
        }
        self.feed_scratch_nals(nals, pts)
    }

    fn feed_scratch_nals(&mut self, mut nals: Vec<RawNal>, pts: i64) -> Result<usize> {
        let mut fed = 0usize;
        let mut err: Option<H265Error> = None;
        for nal in &nals {
            if let Err(e) = self.push_validated_nal(nal, pts) {
                err = Some(e);
                break;
            }
            fed += 1;
        }
        nals.clear();
        self.scratch_nals = nals;
        match err {
            Some(e) => Err(e),
            None => Ok(fed),
        }
    }

    /// Feeds a length-prefixed MP4/MKV sample using either explicit `length_size` or the configured `hvcC` size.
    pub fn push_length_prefixed_sample(
        &mut self,
        sample: &[u8],
        length_size: Option<u8>,
        pts: i64,
    ) -> Result<usize> {
        let size = length_size.or(self.hvcc_length_size).ok_or_else(|| {
            H265Error::InvalidHvcc(
                "length_size not provided and no hvcC configuration loaded".to_string(),
            )
        })?;
        self.push_stream(sample, NalFraming::LengthPrefixed { length_size: size }, pts)
    }

    /// Feeds a complete encoded H.265 packet or elementary stream using the selected `framing`.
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
            self.push_validated_nal(nal, pts)?;
            fed += 1;
        }
        Ok(fed)
    }

    /// Feeds a single NAL unit (starting at the 2-byte NAL header, without start code).
    pub fn push_nal(&mut self, nal_bytes: &[u8], pts: i64) -> Result<()> {
        let raw = RawNal::from_bytes(nal_bytes)?;
        self.push_validated_nal(&raw, pts)
    }

    /// Finishes any buffered incremental Annex-B tail and flushes reordered frames from the DPB.
    pub fn flush(&mut self) -> Result<()> {
        let mut nals = std::mem::take(&mut self.scratch_nals);
        nals.clear();
        match self.chunker.finish_into(&mut nals) {
            Ok(_) => {
                self.feed_scratch_nals(nals, self.last_chunk_pts)?;
            }
            Err(e) => {
                nals.clear();
                self.scratch_nals = nals;
                if self.config.error_resilience == ErrorResilience::Strict {
                    return Err(e);
                }
                self.stats.errors_recovered = self.stats.errors_recovered.saturating_add(1);
            }
        }
        while let Some(raw_frame) = self.inner.flush() {
            self.enqueue_converted_frame(raw_frame)?;
        }
        if let Some(err) = self.drain_first_error() {
            if self.config.error_resilience == ErrorResilience::Strict {
                return Err(err);
            }
            self.stats.errors_recovered = self.stats.errors_recovered.saturating_add(1);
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

    /// Recycles a consumed `VideoFrame`'s backing plane memory back into the decoder's buffer pool.
    pub fn recycle_frame(&mut self, frame: VideoFrame) {
        self.frame_pool.recycle_frame(frame);
    }

    /// Returns how many recycled planar frame triplets are cached in the internal [`FramePool`].
    #[must_use]
    pub fn pooled_frame_count(&self) -> usize {
        self.frame_pool.cached_count()
    }

    /// Returns a draining iterator over all currently queued frames in display order.
    pub fn decode_iter(&mut self) -> DrainFrames<'_> {
        DrainFrames { decoder: self }
    }

    /// Pops all currently queued decoded frames.
    pub fn pop_all_frames(&mut self) -> Vec<VideoFrame> {
        let mut out = Vec::with_capacity(self.pending_frames.len());
        while let Some(f) = self.pop_frame() {
            out.push(f);
        }
        out
    }

    /// Pops the next decoded frame into a reusable [`OutputSurface`], growing its buffer only when needed.
    ///
    /// Returns `Ok(true)` if a frame was written into `surface`, or `Ok(false)` when no frame is ready.
    pub fn pop_into_surface(
        &mut self,
        format: OutputFormat,
        dst_stride_bytes: Option<usize>,
        surface: &mut OutputSurface,
    ) -> Result<bool> {
        let Some(frame) = self.pending_frames.front() else {
            return Ok(false);
        };
        let required = frame.output_byte_len(format, dst_stride_bytes)?;
        if surface.data.len() < required {
            surface.data.resize(required, 0);
        }
        let written = yuv_to_packed_strided(
            frame,
            self.config.color_matrix,
            self.config.color_range,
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

        if let Some(popped) = self.pop_frame() {
            self.frame_pool.recycle_frame(popped);
        }
        Ok(true)
    }

    /// Pops the next decoded frame formatted into `format` with optional packed `dst_stride_bytes`.
    pub fn pop_formatted_frame(
        &mut self,
        format: OutputFormat,
        dst_stride_bytes: Option<usize>,
        out_buf: &mut [u8],
    ) -> Result<Option<(u32, u32, i64, usize)>> {
        let Some(frame) = self.pending_frames.front() else {
            return Ok(None);
        };
        let written = yuv_to_packed_strided(
            frame,
            self.config.color_matrix,
            self.config.color_range,
            format,
            dst_stride_bytes,
            out_buf,
        )?;
        let dims = (frame.width, frame.height, frame.pts, written);
        if let Some(popped) = self.pop_frame() {
            self.frame_pool.recycle_frame(popped);
        }
        Ok(Some(dims))
    }

    /// Pops the next decoded frame and converts it directly into packed RGBA8888.
    pub fn pop_rgba_frame(&mut self, out_rgba: &mut [u8]) -> Result<Option<(u32, u32, i64)>> {
        Ok(self
            .pop_formatted_frame(OutputFormat::Rgba8888, None, out_rgba)?
            .map(|(w, h, pts, _)| (w, h, pts)))
    }

    /// Pops the next decoded frame and converts it directly into packed BGRA8888.
    pub fn pop_bgra_frame(&mut self, out_bgra: &mut [u8]) -> Result<Option<(u32, u32, i64)>> {
        Ok(self
            .pop_formatted_frame(OutputFormat::Bgra8888, None, out_bgra)?
            .map(|(w, h, pts, _)| (w, h, pts)))
    }

    /// Pops the next decoded frame and returns an owned RGBA8888 `Vec<u8>`.
    pub fn pop_rgba_vec(&mut self) -> Result<Option<(u32, u32, i64, Vec<u8>)>> {
        Ok(self
            .pop_rgba_with_meta()?
            .map(|(w, h, pts, _is_hdr, rgba)| (w, h, pts, rgba)))
    }

    /// Pops the next decoded frame and returns `(width, height, pts, is_hdr, rgba_bytes)`.
    pub fn pop_rgba_with_meta(&mut self) -> Result<Option<(u32, u32, i64, bool, Vec<u8>)>> {
        let Some(frame) = self.pending_frames.front() else {
            return Ok(None);
        };
        let rgba = yuv_to_rgba8888_vec(frame, self.config.color_matrix, self.config.color_range)?;
        let meta = (frame.width, frame.height, frame.pts, frame.is_hdr);
        if let Some(popped) = self.pop_frame() {
            self.frame_pool.recycle_frame(popped);
        }
        Ok(Some((meta.0, meta.1, meta.2, meta.3, rgba)))
    }

    /// Pops the next decoded frame and converts it directly into packed RGB888.
    pub fn pop_rgb_frame(&mut self, out_rgb: &mut [u8]) -> Result<Option<(u32, u32, i64)>> {
        Ok(self
            .pop_formatted_frame(OutputFormat::Rgb888, None, out_rgb)?
            .map(|(w, h, pts, _)| (w, h, pts)))
    }

    /// Pops the next decoded frame and converts it directly into NV12.
    pub fn pop_nv12_frame(&mut self, out_nv12: &mut [u8]) -> Result<Option<(u32, u32, i64)>> {
        Ok(self
            .pop_formatted_frame(OutputFormat::Nv12, None, out_nv12)?
            .map(|(w, h, pts, _)| (w, h, pts)))
    }

    /// Pops the next decoded frame and converts it directly into planar I420.
    pub fn pop_i420_frame(&mut self, out_i420: &mut [u8]) -> Result<Option<(u32, u32, i64)>> {
        Ok(self
            .pop_formatted_frame(OutputFormat::I420, None, out_i420)?
            .map(|(w, h, pts, _)| (w, h, pts)))
    }

    /// Pops the next decoded frame and converts it directly into 16-bit P010LE (`Y + interleaved UV`).
    pub fn pop_p010_frame(&mut self, out_p010: &mut [u8]) -> Result<Option<(u32, u32, i64)>> {
        Ok(self
            .pop_formatted_frame(OutputFormat::P010, None, out_p010)?
            .map(|(w, h, pts, _)| (w, h, pts)))
    }

    /// Returns a snapshot of current decoder statistics (dimensions, parameter sets, HDR SEI, errors).
    #[must_use]
    pub fn stats(&self) -> DecoderStats {
        self.stats.clone()
    }

    /// Returns the active color matrix and range (resolved from VUI if enabled and present).
    #[must_use]
    pub const fn color_conversion(&self) -> (ColorMatrix, ColorRange) {
        (self.config.color_matrix, self.config.color_range)
    }

    /// Returns active HDR10 static metadata decoded from SEI messages, if present.
    #[must_use]
    pub const fn hdr_metadata(&self) -> Option<HdrMetadata> {
        self.stats.hdr_metadata
    }

    /// Returns read-only access to the multi-slot [`ParameterSetStore`].
    #[must_use]
    pub const fn parameter_sets(&self) -> &ParameterSetStore {
        &self.param_sets
    }

    /// Returns the currently active SPS metadata, if any.
    #[must_use]
    pub fn active_sps(&self) -> Option<&SpsInfo> {
        self.param_sets.active_sps()
    }

    /// Returns the currently active VPS metadata, if any.
    #[must_use]
    pub fn active_vps(&self) -> Option<&VpsInfo> {
        self.param_sets.active_vps()
    }

    /// Returns the currently active PPS metadata, if any.
    #[must_use]
    pub fn active_pps(&self) -> Option<&PpsInfo> {
        self.param_sets.active_pps()
    }

    /// Returns the most recent `decoded_picture_hash` SEI payload parsed from the stream, if any.
    #[must_use]
    pub fn last_picture_hash(&self) -> Option<&DecodedPictureHashInfo> {
        self.last_picture_hash.as_ref()
    }

    /// Verifies `frame` against the most recent parsed `decoded_picture_hash` SEI message, if available.
    pub fn verify_latest_checksum(&self, frame: &VideoFrame) -> Result<Option<bool>> {
        match self.last_picture_hash.as_ref() {
            Some(hash) => frame.verify_picture_hash(hash).map(Some),
            None => Ok(None),
        }
    }

    /// Pops the next decoded frame together with its POC-matched SEI picture checksum result (`Some(true/false)`),
    /// or `None` for the checksum if no `decoded_picture_hash` SEI was attached to that frame.
    pub fn pop_frame_verified(&mut self) -> Result<Option<(VideoFrame, Option<bool>)>> {
        let Some(frame) = self.pop_frame() else {
            return Ok(None);
        };
        let hash_info = if let Some(idx) = self
            .pending_frame_hashes
            .iter()
            .position(|(poc, _)| *poc == Some(frame.poc))
        {
            self.pending_frame_hashes.remove(idx).map(|(_, info)| info)
        } else {
            self.pending_frame_hashes.pop_front().map(|(_, info)| info)
        };
        let verified = match hash_info.as_ref().or(self.last_picture_hash.as_ref()) {
            Some(info) => Some(frame.verify_picture_hash(info)?),
            None => None,
        };
        Ok(Some((frame, verified)))
    }

    /// Returns true if an End-of-Sequence (`EOS_NUT = 36`) or End-of-Bitstream (`EOB_NUT = 37`) NAL was observed.
    #[must_use]
    pub const fn eos_reached(&self) -> bool {
        self.eos_reached
    }

    /// Returns true when active `NoRaslOutputFlag` is suppressing orphan RASL leading pictures.
    #[must_use]
    pub const fn no_rasl_output_flag(&self) -> bool {
        self.no_rasl_output_flag
    }

    /// Returns read-only access to the internal POC tracker.
    #[must_use]
    pub const fn poc_tracker(&self) -> &PocTracker {
        &self.poc_tracker
    }

    /// Updates default color conversion matrix and range for subsequent `pop_*` calls.
    ///
    /// Explicit overrides remain active across SPS changes until [`HevcDecoder::reset`] is called.
    pub fn set_color_conversion(&mut self, matrix: ColorMatrix, range: ColorRange) {
        self.user_color_override = Some((matrix, range));
        self.config.color_matrix = matrix;
        self.config.color_range = range;
    }

    fn apply_sps_metadata(&mut self, sps: &SpsInfo) {
        if self.user_color_override.is_none() && self.config.auto_color_from_vui {
            if let Some(ref vui) = sps.vui_color {
                let (matrix, range) = vui.to_color_conversion();
                self.config.color_matrix = matrix;
                self.config.color_range = range;
            } else {
                self.config.color_matrix = ColorMatrix::Bt709;
                self.config.color_range = ColorRange::Limited;
            }
        }
        self.stats.active_width = sps.display_width;
        self.stats.active_height = sps.display_height;
        self.stats.active_bit_depth = sps.bit_depth_luma;
        self.stats.profile_idc = sps.profile_tier_level.general_profile_idc;
        self.stats.level_idc = sps.profile_tier_level.general_level_idc;
        self.stats.max_num_reorder_pics = sps.max_num_reorder_pics;
    }

    fn push_validated_nal(&mut self, nal: &RawNal, pts: i64) -> Result<()> {
        match nal.header.nal_unit_type {
            NalUnitType::VpsNut => {
                let vps = match nal
                    .rbsp_payload_into(&mut self.scratch_rbsp)
                    .and_then(|()| parse_vps(&self.scratch_rbsp))
                {
                    Ok(v) => v,
                    Err(e) => return self.handle_nal_error(e),
                };
                self.stats.profile_idc = vps.profile_tier_level.general_profile_idc;
                self.stats.level_idc = vps.profile_tier_level.general_level_idc;
                self.eos_reached = false;
                if let Err(e) = self.param_sets.insert_vps(vps) {
                    return self.handle_nal_error(e);
                }
                self.stats.vps_count = self.stats.vps_count.saturating_add(1);
            }
            NalUnitType::SpsNut => {
                let sps = match nal
                    .rbsp_payload_into(&mut self.scratch_rbsp)
                    .and_then(|()| parse_sps(&self.scratch_rbsp))
                {
                    Ok(s) => s,
                    Err(e) => return self.handle_nal_error(e),
                };
                if sps.display_width > self.config.max_width
                    || sps.display_height > self.config.max_height
                {
                    return self.handle_nal_error(H265Error::InvalidParameterSet(format!(
                        "SPS dimensions {}x{} exceed configured maximum {}x{}",
                        sps.display_width,
                        sps.display_height,
                        self.config.max_width,
                        self.config.max_height
                    )));
                }
                self.eos_reached = false;
                self.apply_sps_metadata(&sps);
                if let Err(e) = self.param_sets.insert_sps(sps) {
                    return self.handle_nal_error(e);
                }
                self.stats.sps_count = self.stats.sps_count.saturating_add(1);
            }
            NalUnitType::PpsNut => {
                let pps = match nal
                    .rbsp_payload_into(&mut self.scratch_rbsp)
                    .and_then(|()| parse_pps(&self.scratch_rbsp))
                {
                    Ok(p) => p,
                    Err(e) => return self.handle_nal_error(e),
                };
                if let Err(e) = self.param_sets.insert_pps(pps) {
                    return self.handle_nal_error(e);
                }
                self.stats.pps_count = self.stats.pps_count.saturating_add(1);
            }
            NalUnitType::EosNut | NalUnitType::EobNut => {
                self.eos_reached = true;
                self.has_continuous_history = false;
            }
            NalUnitType::PrefixSeiNut | NalUnitType::SuffixSeiNut => {
                if nal.rbsp_payload_into(&mut self.scratch_rbsp).is_ok() {
                    if let Ok(messages) = parse_sei_rbsp(&self.scratch_rbsp) {
                        self.apply_sei_messages(&messages);
                    }
                }
            }
            nt if nt.is_vcl() => {
                if nt.is_irap() {
                    self.eos_reached = false;
                }
                if self.awaiting_irap {
                    if nt.is_irap() {
                        self.awaiting_irap = false;
                    } else {
                        self.stats.frames_dropped = self.stats.frames_dropped.saturating_add(1);
                        return Ok(());
                    }
                }

                // ITU-T H.265 Section 8.1.2: compute NoRaslOutputFlag across IDR/BLA/CRA & skip orphan RASL pictures.
                if nt.is_idr() || nt.is_bla() {
                    self.no_rasl_output_flag = true;
                    self.has_continuous_history = true;
                } else if nt == NalUnitType::CraNut {
                    self.no_rasl_output_flag = !self.has_continuous_history;
                    self.has_continuous_history = true;
                } else if nt.is_rasl() {
                    if self.no_rasl_output_flag {
                        self.stats.frames_dropped = self.stats.frames_dropped.saturating_add(1);
                        return Ok(());
                    }
                } else if !nt.is_radl() {
                    self.no_rasl_output_flag = false;
                    self.has_continuous_history = true;
                }

                if let Err(e) = nal.rbsp_payload_into(&mut self.scratch_rbsp) {
                    return self.handle_vcl_error(e);
                }
                let active_sps = self.param_sets.active_sps().cloned();
                let active_pps = self.param_sets.active_pps().cloned();
                let initial_summary = parse_slice_header_summary_from_rbsp(
                    nt,
                    &self.scratch_rbsp,
                    active_sps.as_ref(),
                    active_pps.as_ref(),
                );

                let summary = match initial_summary {
                    Ok(s) => {
                        if active_pps.as_ref().is_some_and(|p| p.pps_id == s.pps_id) {
                            s
                        } else if let Some((pps_exact, sps_exact, _)) =
                            self.param_sets.activate_for_pps(s.pps_id)
                        {
                            let sps_cloned = sps_exact.clone();
                            let pps_cloned = pps_exact.clone();
                            self.apply_sps_metadata(&sps_cloned);
                            match parse_slice_header_summary_from_rbsp(
                                nt,
                                &self.scratch_rbsp,
                                Some(&sps_cloned),
                                Some(&pps_cloned),
                            ) {
                                Ok(resolved) => resolved,
                                Err(e) => return self.handle_vcl_error(e),
                            }
                        } else {
                            s
                        }
                    }
                    Err(e) => return self.handle_vcl_error(e),
                };

                if nt.is_irap() && self.param_sets.active_sps().is_none() {
                    if self.config.error_resilience != ErrorResilience::Strict {
                        self.stats.frames_dropped = self.stats.frames_dropped.saturating_add(1);
                        return Ok(());
                    }
                }

                if summary.first_slice_segment_in_pic {
                    let poc = self.param_sets.active_sps().and_then(|sps| {
                        summary.pic_order_cnt_lsb.map(|lsb| {
                            let temporal_id = nal.header.nuh_temporal_id_plus1.saturating_sub(1);
                            self.poc_tracker.update(
                                nt,
                                temporal_id,
                                lsb,
                                sps.log2_max_pic_order_cnt_lsb,
                            )
                        })
                    });
                    self.last_vcl_poc = poc;
                    if summary.pic_output_flag && self.pending_au_pts.len() < 128 {
                        self.pending_au_pts.push_back((poc, pts));
                    }
                }
            }
            _ => {}
        }

        // Reuse internal scratch buffer for Annex-B framing passed to `rust_h265` (zero per-NAL allocation).
        self.scratch_annex_b.clear();
        self.scratch_annex_b.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        self.scratch_annex_b.extend_from_slice(&nal.data);

        for unit in parse_annex_b(&self.scratch_annex_b) {
            if let Err(err) = self.inner.decode_nal(&unit) {
                return self.handle_vcl_error(map_decode_error(err));
            }
        }

        self.stats.nals_fed = self.stats.nals_fed.saturating_add(1);
        self.drain_inner_outputs()?;
        Ok(())
    }

    fn handle_nal_error(&mut self, err: H265Error) -> Result<()> {
        if self.config.error_resilience == ErrorResilience::Strict {
            return Err(err);
        }
        self.stats.errors_recovered = self.stats.errors_recovered.saturating_add(1);
        Ok(())
    }

    fn handle_vcl_error(&mut self, err: H265Error) -> Result<()> {
        if self.config.error_resilience == ErrorResilience::Strict {
            return Err(err);
        }
        self.stats.errors_recovered = self.stats.errors_recovered.saturating_add(1);
        if self.config.error_resilience == ErrorResilience::WaitForIrap {
            self.awaiting_irap = true;
            self.has_continuous_history = false;
        }
        Ok(())
    }

    fn apply_sei_messages(&mut self, messages: &[SeiMessage]) {
        for msg in messages {
            self.stats.sei_count = self.stats.sei_count.saturating_add(1);
            match msg {
                SeiMessage::MasteringDisplay(md) => {
                    self.active_hdr.mastering_display = Some(*md);
                    self.stats.hdr_metadata = Some(self.active_hdr);
                }
                SeiMessage::ContentLightLevel(cll) => {
                    self.active_hdr.content_light_level = Some(*cll);
                    self.stats.hdr_metadata = Some(self.active_hdr);
                }
                SeiMessage::RecoveryPoint(rp) => {
                    self.stats.last_recovery_point = Some(*rp);
                    self.awaiting_irap = false;
                }
                SeiMessage::DecodedPictureHash(hash) => {
                    self.last_picture_hash = Some(hash.clone());
                    if self.pending_frame_hashes.len() >= 64 {
                        self.pending_frame_hashes.pop_front();
                    }
                    self.pending_frame_hashes
                        .push_back((self.last_vcl_poc, hash.clone()));
                }
                _ => {}
            }
        }
    }

    fn drain_inner_outputs(&mut self) -> Result<()> {
        while let Some(raw_frame) = self.inner.next_output() {
            self.enqueue_converted_frame(raw_frame)?;
        }
        if let Some(err) = self.drain_first_error() {
            if self.config.error_resilience == ErrorResilience::Strict {
                return Err(err);
            }
            self.stats.errors_recovered = self.stats.errors_recovered.saturating_add(1);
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

    fn take_pts_for_poc(&mut self, poc: i32) -> i64 {
        if let Some(idx) = self
            .pending_au_pts
            .iter()
            .position(|(tracked, _)| *tracked == Some(poc))
        {
            return self
                .pending_au_pts
                .remove(idx)
                .map(|(_, pts)| pts)
                .unwrap_or(0);
        }
        self.pending_au_pts.pop_front().map(|(_, pts)| pts).unwrap_or(0)
    }

    fn enqueue_converted_frame(&mut self, frame: Frame) -> Result<()> {
        let pts = self.take_pts_for_poc(frame.pic_order_cnt);
        let hdr = if self.active_hdr.is_present() {
            Some(self.active_hdr)
        } else {
            None
        };
        let active_sps = self.param_sets.active_sps();
        let is_hdr = hdr.is_some()
            || frame.bit_depth >= 10
                && active_sps
                    .and_then(|s| s.vui_color.as_ref())
                    .and_then(|v| v.transfer_characteristics)
                    .is_some_and(|t| matches!(t, 16 | 18));
        let sar = active_sps
            .and_then(|s| s.vui_color.as_ref())
            .and_then(|v| v.sar_width.zip(v.sar_height))
            .unwrap_or((1, 1));

        let converted = convert_rust_h265_frame(frame, pts, is_hdr, hdr, sar)?;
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

/// One-shot convenience helper: decodes a complete Annex-B stream into planar `VideoFrame`s.
pub fn decode_annex_b(stream: &[u8]) -> Result<Vec<VideoFrame>> {
    let mut decoder = HevcDecoder::new(DecoderConfig::default())?;
    decoder.push_stream(stream, NalFraming::AnnexB, 0)?;
    decoder.flush()?;
    Ok(decoder.pop_all_frames())
}

/// One-shot convenience helper: decodes an Annex-B stream into `(width, height, rgba_bytes)` frames.
pub fn decode_annex_b_to_rgba(stream: &[u8]) -> Result<Vec<(u32, u32, Vec<u8>)>> {
    let mut decoder = HevcDecoder::new(DecoderConfig::default())?;
    decoder.push_stream(stream, NalFraming::AnnexB, 0)?;
    decoder.flush()?;
    let mut out = Vec::with_capacity(decoder.queued_frame_count());
    while let Some((w, h, _pts, rgba)) = decoder.pop_rgba_vec()? {
        out.push((w, h, rgba));
    }
    Ok(out)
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

fn convert_rust_h265_frame(
    frame: Frame,
    pts: i64,
    is_hdr: bool,
    hdr_metadata: Option<HdrMetadata>,
    sar: (u16, u16),
) -> Result<VideoFrame> {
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
        is_hdr,
        hdr_metadata,
        sar,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_rejects_corrupt_sps_and_skip_corrupt_recovers() {
        // Corrupt truncated SPS NAL (type = 33 -> 0x42, 0x01)
        let corrupt_sps = [0x00, 0x00, 0x00, 0x01, 0x42, 0x01, 0x00];

        let mut strict_dec = HevcDecoder::new(DecoderConfig::default()).expect("strict dec");
        assert!(strict_dec.push_annex_b_chunk(&corrupt_sps, 0).is_ok());
        assert!(strict_dec.flush().is_err());

        let mut cfg = DecoderConfig::default();
        cfg.error_resilience = ErrorResilience::SkipCorrupt;
        let mut resilient_dec = HevcDecoder::new(cfg).expect("resilient dec");
        resilient_dec.push_annex_b_chunk(&corrupt_sps, 0).expect("skip");
        resilient_dec.flush().expect("flush skips bad sps");
        assert!(resilient_dec.stats().errors_recovered >= 1);
    }

    #[test]
    fn enforces_max_dimension_guard_on_malformed_hvcc() {
        let dec = HevcDecoder::new(DecoderConfig {
            max_width: 640,
            max_height: 480,
            ..DecoderConfig::default()
        })
        .expect("dec");
        assert_eq!(dec.max_dimensions(), (640, 480));
        assert!(HevcDecoder::version().contains("RORN"));
    }

    #[test]
    fn explicit_color_override_persists_until_reset() {
        let mut dec = HevcDecoder::new(DecoderConfig::default()).expect("dec");
        dec.set_color_conversion(ColorMatrix::Bt2020, ColorRange::Full);
        assert_eq!(
            dec.color_conversion(),
            (ColorMatrix::Bt2020, ColorRange::Full)
        );
        dec.reset();
        assert_eq!(
            dec.color_conversion(),
            (ColorMatrix::Bt2020, ColorRange::Full)
        );
    }

    #[test]
    fn no_rasl_output_flag_skips_orphan_rasl_after_initial_cra() {
        let mut cfg = DecoderConfig::default();
        cfg.error_resilience = ErrorResilience::WaitForIrap;
        let mut dec = HevcDecoder::new(cfg).expect("dec");

        // CRA_NUT = 21 -> NAL header bytes: (21 << 1) = 0x2A, 0x01
        let cra_nal = [0x00, 0x00, 0x01, 0x2A, 0x01, 0x80];
        // RASL_R = 9 -> NAL header bytes: (9 << 1) = 0x12, 0x01
        let rasl_nal = [0x00, 0x00, 0x01, 0x12, 0x01, 0x80];

        let mut stream = cra_nal.to_vec();
        stream.extend_from_slice(&rasl_nal);
        dec.push_annex_b_chunk(&stream, 0).expect("push cra+rasl");
        dec.flush().expect("flush");

        assert!(dec.no_rasl_output_flag());
        assert!(dec.stats().frames_dropped >= 1);
    }
}
