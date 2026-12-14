//! Ergonomic, zero-unsafe high-level Rust facade over `h265` and `h265enc`.
//!
//! Created by **RORN (Neeraj Ror)**.

use h265::{
    decode_annex_b, decode_annex_b_to_rgba, ColorMatrix, ColorRange, DecoderConfig, DecoderStats,
    DrainFrames, ErrorResilience, FrameScrubber, GopRecord, HdrMetadata, HevcDecoder, HvccConfig,
    NalFraming, OutputFormat, OutputSurface, Result, TimelineEntry, TimelineIndex, VideoFrame,
};

pub use h265::{FrameScrubber as HevcScrubber, TimelineIndex as HevcTimelineIndex};

/// Human-friendly diagnostics snapshot combining stream parameters, colorimetry, and queue counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecoderDiagnostics {
    /// Core decoder counters and active sequence telemetry.
    pub stats: DecoderStats,
    /// Active output color matrix.
    pub color_matrix: ColorMatrix,
    /// Active sample swing range.
    pub color_range: ColorRange,
    /// Number of decoded frames waiting to be popped.
    pub queued_frames: usize,
    /// Number of recycled planar frames cached in the internal [`h265::FramePool`].
    pub pooled_frames: usize,
    /// Number of `(VPS, SPS, PPS)` parameter sets currently cached in the store.
    pub parameter_set_counts: (usize, usize, usize),
}

/// Decodes a complete Annex-B HEVC byte stream into planar YUV [`VideoFrame`]s.
pub fn decode(bitstream: &[u8]) -> Result<Vec<VideoFrame>> {
    decode_annex_b(bitstream)
}

/// Decodes a complete Annex-B HEVC byte stream into tight `(width, height, rgba8888)` frames.
pub fn decode_to_rgba(bitstream: &[u8]) -> Result<Vec<(u32, u32, Vec<u8>)>> {
    decode_annex_b_to_rgba(bitstream)
}

/// Scans an Annex-B bitstream into a random-access [`TimelineIndex`] (GOP anchors + POC/PTS offsets).
pub fn index_timeline(bitstream: &[u8]) -> Result<TimelineIndex> {
    TimelineIndex::from_annex_b(bitstream)
}

/// One-shot helper: seeks directly to `frame_index` via GOP/IRAP indexing and populates `surface`.
pub fn scrub_frame_to_surface(
    bitstream: &[u8],
    frame_index: usize,
    format: OutputFormat,
    surface: &mut OutputSurface,
) -> Result<(TimelineEntry, GopRecord)> {
    let index = TimelineIndex::from_annex_b(bitstream)?;
    let entry = index.entry(frame_index)?.clone();
    let gop = index.gop(entry.gop_id)?.clone();
    let mut scrubber = FrameScrubber::new(DecoderConfig::default())?;
    scrubber.scrub_frame_into_surface(bitstream, &index, frame_index, format, None, surface)?;
    Ok((entry, gop))
}

/// Ergonomic streaming HEVC decoder wrapping [`HevcDecoder`] with reusable surface output & diagnostics.
pub struct HevcStreamDecoder {
    inner: HevcDecoder,
}

impl HevcStreamDecoder {
    /// Creates a new stream decoder with default bounds (8K max, display-ordered output).
    pub fn new() -> Result<Self> {
        Ok(Self {
            inner: HevcDecoder::new(DecoderConfig::default())?,
        })
    }

    /// Creates a stream decoder from an explicit [`DecoderConfig`].
    pub fn with_config(config: DecoderConfig) -> Result<Self> {
        Ok(Self {
            inner: HevcDecoder::new(config)?,
        })
    }

    /// Creates a stream decoder configured for packet-loss resilience (`WaitForIrap`).
    pub fn resilient(max_width: u32, max_height: u32) -> Result<Self> {
        let mut cfg = DecoderConfig::default();
        cfg.max_width = max_width.max(16);
        cfg.max_height = max_height.max(16);
        cfg.error_resilience = ErrorResilience::WaitForIrap;
        Self::with_config(cfg)
    }

    /// Preloads an ISO/IEC 14496-15 `hvcC` configuration box and returns parsed metadata.
    pub fn push_hvcc(&mut self, hvcc: &[u8]) -> Result<HvccConfig> {
        self.inner.push_hvcc_config(hvcc)
    }

    /// Pushes an arbitrary chunk or packet with automatic framing detection.
    pub fn push_chunk(&mut self, chunk: &[u8], pts: i64) -> Result<usize> {
        self.inner.push_auto(chunk, pts)
    }

    /// Pushes bytes using explicit [`NalFraming`] (`AnnexB` or `LengthPrefixed`).
    pub fn push_framed(&mut self, data: &[u8], framing: NalFraming, pts: i64) -> Result<usize> {
        self.inner.push_stream(data, framing, pts)
    }

    /// Flushes any buffered Annex-B tail and drains remaining reordered frames.
    pub fn finish(&mut self) -> Result<()> {
        self.inner.flush()
    }

    /// Resets all decoder state while keeping pooled memory reusable.
    pub fn reset(&mut self) {
        self.inner.reset();
    }

    /// Configures error resilience behavior dynamically.
    pub fn set_resilience(&mut self, mode: ErrorResilience) {
        self.inner.set_error_resilience(mode);
    }

    /// Overrides the YUV-to-RGB color matrix and sample swing.
    pub fn set_color(&mut self, matrix: ColorMatrix, range: ColorRange) {
        self.inner.set_color_conversion(matrix, range);
    }

    /// Pops the next decoded planar [`VideoFrame`] in display order.
    pub fn next_frame(&mut self) -> Option<VideoFrame> {
        self.inner.pop_frame()
    }

    /// Returns consumed frame memory back into the internal buffer pool.
    pub fn recycle(&mut self, frame: VideoFrame) {
        self.inner.recycle_frame(frame);
    }

    /// Returns a draining iterator over all queued planar frames.
    pub fn frames(&mut self) -> DrainFrames<'_> {
        self.inner.decode_iter()
    }

    /// Pops the next frame into a caller-reused [`OutputSurface`] without reallocating steady-state buffers.
    pub fn next_into_surface(
        &mut self,
        format: OutputFormat,
        stride_bytes: Option<usize>,
        surface: &mut OutputSurface,
    ) -> Result<bool> {
        self.inner.pop_into_surface(format, stride_bytes, surface)
    }

    /// Verifies `frame` against the most recently parsed `decoded_picture_hash` SEI message.
    pub fn verify_latest_checksum(&self, frame: &VideoFrame) -> Result<Option<bool>> {
        self.inner.verify_latest_checksum(frame)
    }

    /// Returns true if End-of-Sequence (`EOS_NUT`) or End-of-Bitstream (`EOB_NUT`) was received.
    #[must_use]
    pub const fn eos_reached(&self) -> bool {
        self.inner.eos_reached()
    }

    /// Returns active HDR10 static metadata if signaled by SEI messages.
    #[must_use]
    pub const fn hdr_metadata(&self) -> Option<HdrMetadata> {
        self.inner.hdr_metadata()
    }

    /// Returns a combined diagnostics snapshot.
    #[must_use]
    pub fn diagnostics(&self) -> DecoderDiagnostics {
        let (color_matrix, color_range) = self.inner.color_conversion();
        DecoderDiagnostics {
            stats: self.inner.stats(),
            color_matrix,
            color_range,
            queued_frames: self.inner.queued_frame_count(),
            pooled_frames: self.inner.pooled_frame_count(),
            parameter_set_counts: self.inner.parameter_sets().slot_counts(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use h265enc::{generate_color_bars_rgba, EncoderConfig, HevcEncoder};

    #[test]
    fn facade_streams_and_reuses_output_surface() {
        let mut enc_cfg = EncoderConfig::new(32, 16);
        enc_cfg.keyframe_interval = 2;
        let mut enc = HevcEncoder::new(enc_cfg).expect("enc");

        let mut stream = Vec::new();
        for idx in 0..4u32 {
            let rgba = generate_color_bars_rgba(32, 16, idx).expect("bars");
            stream.extend_from_slice(&enc.encode_rgba(&rgba).expect("encode"));
        }

        let frames = decode(&stream).expect("one-shot decode");
        assert_eq!(frames.len(), 4);

        let mut dec = HevcStreamDecoder::resilient(1920, 1080).expect("stream dec");
        for (i, chunk) in stream.chunks(73).enumerate() {
            dec.push_chunk(chunk, i as i64).expect("push chunk");
        }
        dec.finish().expect("finish");

        let mut surface = OutputSurface::new();
        let mut count = 0usize;
        while dec
            .next_into_surface(OutputFormat::Rgba8888, None, &mut surface)
            .expect("surface pop")
        {
            assert_eq!((surface.width, surface.height), (32, 16));
            count += 1;
        }
        assert_eq!(count, 4);
        let diag = dec.diagnostics();
        assert_eq!(diag.stats.frames_decoded, 4);
        assert_eq!(diag.parameter_set_counts, (1, 1, 1));
    }
}
