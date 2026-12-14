use std::collections::VecDeque;

use crate::frame::{OutputFormat, PixelPlanes, VideoFrame};
use crate::sei::HdrMetadata;

/// Reusable planar YUV buffer pool avoiding per-frame heap allocations during continuous playback.
#[derive(Debug, Default)]
pub struct FramePool {
    max_cached: usize,
    u8_buffers: VecDeque<(Vec<u8>, Vec<u8>, Vec<u8>)>,
    u16_buffers: VecDeque<(Vec<u16>, Vec<u16>, Vec<u16>)>,
}

impl FramePool {
    /// Creates a new buffer pool caching up to `max_cached` recycled planar frame triplets.
    #[must_use]
    pub fn new(max_cached: usize) -> Self {
        Self {
            max_cached: max_cached.clamp(1, 64),
            u8_buffers: VecDeque::new(),
            u16_buffers: VecDeque::new(),
        }
    }

    /// Returns the number of cached 8-bit and high-bit-depth plane triplets currently pooled.
    #[must_use]
    pub fn cached_count(&self) -> usize {
        self.u8_buffers.len() + self.u16_buffers.len()
    }

    /// Clears all cached buffers, releasing heap memory immediately.
    pub fn clear(&mut self) {
        self.u8_buffers.clear();
        self.u16_buffers.clear();
    }

    /// Acquires or allocates zero-initialized 8-bit Y, U, and V plane buffers.
    #[must_use]
    pub fn acquire_u8(&mut self, y_len: usize, c_len: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        if let Some((mut y, mut u, mut v)) = self.u8_buffers.pop_front() {
            y.resize(y_len, 0);
            u.resize(c_len, 0);
            v.resize(c_len, 0);
            (y, u, v)
        } else {
            (vec![0u8; y_len], vec![0u8; c_len], vec![0u8; c_len])
        }
    }

    /// Acquires or allocates zero-initialized 10/12-bit Y, U, and V plane buffers.
    #[must_use]
    pub fn acquire_u16(&mut self, y_len: usize, c_len: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        if let Some((mut y, mut u, mut v)) = self.u16_buffers.pop_front() {
            y.resize(y_len, 0);
            u.resize(c_len, 0);
            v.resize(c_len, 0);
            (y, u, v)
        } else {
            (vec![0u16; y_len], vec![0u16; c_len], vec![0u16; c_len])
        }
    }

    /// Returns a consumed `VideoFrame`'s backing plane vectors back into the pool for reuse.
    pub fn recycle_frame(&mut self, frame: VideoFrame) {
        match frame.planes {
            PixelPlanes::U8 { y, u, v } => {
                if self.u8_buffers.len() < self.max_cached {
                    self.u8_buffers.push_back((y, u, v));
                }
            }
            PixelPlanes::U16 { y, u, v } => {
                if self.u16_buffers.len() < self.max_cached {
                    self.u16_buffers.push_back((y, u, v));
                }
            }
        }
    }
}

/// Reusable caller-owned packed/planar output surface eliminating allocations in frame-render loops.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputSurface {
    /// Active display width in pixels.
    pub width: u32,
    /// Active display height in pixels.
    pub height: u32,
    /// Presentation timestamp (`pts`).
    pub pts: i64,
    /// Picture Order Count (`poc`).
    pub poc: i32,
    /// Active output format stored in [`Self::data`].
    pub format: OutputFormat,
    /// Row stride in bytes for packed formats (`0` when tightly packed or planar).
    pub stride_bytes: usize,
    /// Total valid bytes written into [`Self::data`].
    pub written_bytes: usize,
    /// True if frame originates from HDR SEI or 10/12-bit HDR signaling.
    pub is_hdr: bool,
    /// Active HDR10 static metadata when present.
    pub hdr_metadata: Option<HdrMetadata>,
    /// Backing pixel buffer reused across `pop_into_surface` calls.
    pub data: Vec<u8>,
}

impl Default for OutputSurface {
    fn default() -> Self {
        Self::new()
    }
}

impl OutputSurface {
    /// Creates an empty reusable output surface.
    #[must_use]
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            pts: 0,
            poc: 0,
            format: OutputFormat::Rgba8888,
            stride_bytes: 0,
            written_bytes: 0,
            is_hdr: false,
            hdr_metadata: None,
            data: Vec::new(),
        }
    }

    /// Creates an output surface pre-reserved to `capacity_bytes`.
    #[must_use]
    pub fn with_capacity(capacity_bytes: usize) -> Self {
        let mut s = Self::new();
        s.data.reserve(capacity_bytes);
        s
    }

    /// Returns the active slice of converted pixel bytes for the most recently popped frame.
    #[must_use]
    pub fn active_bytes(&self) -> &[u8] {
        let end = self.written_bytes.min(self.data.len());
        &self.data[..end]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::ChromaSubsampling;

    #[test]
    fn frame_pool_reuses_recycled_allocations() {
        let mut pool = FramePool::new(2);
        let frame = VideoFrame {
            width: 16,
            height: 16,
            y_stride: 16,
            chroma_stride: 8,
            chroma_width: 8,
            chroma_height: 8,
            bit_depth: 8,
            subsampling: ChromaSubsampling::Yuv420,
            poc: 0,
            pts: 0,
            is_hdr: false,
            hdr_metadata: None,
            sar: (1, 1),
            planes: PixelPlanes::U8 {
                y: vec![1; 256],
                u: vec![2; 64],
                v: vec![3; 64],
            },
        };
        let cap_y = match &frame.planes {
            PixelPlanes::U8 { y, .. } => y.capacity(),
            PixelPlanes::U16 { .. } => 0,
        };
        pool.recycle_frame(frame);
        assert_eq!(pool.cached_count(), 1);

        let (y, u, v) = pool.acquire_u8(128, 32);
        assert!(y.capacity() >= cap_y);
        assert_eq!((y.len(), u.len(), v.len()), (128, 32, 32));
        assert_eq!(pool.cached_count(), 0);
    }
}
