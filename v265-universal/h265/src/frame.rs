use crate::error::{H265Error, Result};

/// Chroma subsampling layouts supported across decoder planes and color converters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChromaSubsampling {
    /// Monochrome (4:0:0), luma only.
    Mono,
    /// Planar 4:2:0 (U and V have half width and half height).
    Yuv420,
    /// Planar 4:2:2 (U and V have half width and full height).
    Yuv422,
    /// Planar 4:4:4 (U and V match full luma width and height).
    Yuv444,
}

impl ChromaSubsampling {
    /// Computes expected chroma plane dimensions `(chroma_width, chroma_height)`.
    pub fn chroma_dimensions(self, luma_width: u32, luma_height: u32) -> (u32, u32) {
        match self {
            Self::Mono => (0, 0),
            Self::Yuv420 => (luma_width.div_ceil(2), luma_height.div_ceil(2)),
            Self::Yuv422 => (luma_width.div_ceil(2), luma_height),
            Self::Yuv444 => (luma_width, luma_height),
        }
    }
}

/// Decoded sample storage (`u8` for 8-bit, `u16` for 10/12-bit).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PixelPlanes {
    /// 8-bit samples in `[0..=255]`.
    U8 {
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
    },
    /// High bit-depth samples (`10`-bit in `[0..=1023]`, `12`-bit in `[0..=4095]`).
    U16 {
        y: Vec<u16>,
        u: Vec<u16>,
        v: Vec<u16>,
    },
}

/// Decoded video frame with cropped planar YUV buffers and presentation metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoFrame {
    pub width: u32,
    pub height: u32,
    pub y_stride: usize,
    pub chroma_stride: usize,
    pub chroma_width: u32,
    pub chroma_height: u32,
    pub bit_depth: u8,
    pub subsampling: ChromaSubsampling,
    pub poc: i32,
    pub pts: i64,
    pub planes: PixelPlanes,
}

impl VideoFrame {
    /// Validates internal plane lengths and strides before reading samples.
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            return Err(H265Error::InvalidDimensions(
                "frame width and height must be non-zero".to_string(),
            ));
        }
        if !matches!(self.bit_depth, 8 | 10 | 12) {
            return Err(H265Error::Unsupported(format!(
                "unsupported bit depth {}",
                self.bit_depth
            )));
        }
        let w = usize::try_from(self.width)
            .map_err(|_| H265Error::InvalidDimensions("width exceeds usize".to_string()))?;
        let h = usize::try_from(self.height)
            .map_err(|_| H265Error::InvalidDimensions("height exceeds usize".to_string()))?;
        let cw = usize::try_from(self.chroma_width)
            .map_err(|_| H265Error::InvalidDimensions("chroma width exceeds usize".to_string()))?;
        let ch = usize::try_from(self.chroma_height)
            .map_err(|_| H265Error::InvalidDimensions("chroma height exceeds usize".to_string()))?;

        if self.y_stride < w {
            return Err(H265Error::InvalidDimensions(
                "luma stride is smaller than frame width".to_string(),
            ));
        }
        if self.subsampling != ChromaSubsampling::Mono && self.chroma_stride < cw {
            return Err(H265Error::InvalidDimensions(
                "chroma stride is smaller than chroma width".to_string(),
            ));
        }

        let min_y_len = checked_plane_len(self.y_stride, h, w)?;
        let min_c_len = if self.subsampling == ChromaSubsampling::Mono {
            0
        } else {
            checked_plane_len(self.chroma_stride, ch, cw)?
        };

        let (y_len, u_len, v_len) = match &self.planes {
            PixelPlanes::U8 { y, u, v } => {
                if self.bit_depth != 8 {
                    return Err(H265Error::InvalidDimensions(
                        "U8 plane buffer mismatches >8-bit frame metadata".to_string(),
                    ));
                }
                (y.len(), u.len(), v.len())
            }
            PixelPlanes::U16 { y, u, v } => {
                if self.bit_depth == 8 {
                    return Err(H265Error::InvalidDimensions(
                        "U16 plane buffer mismatches 8-bit frame metadata".to_string(),
                    ));
                }
                (y.len(), u.len(), v.len())
            }
        };

        if y_len < min_y_len || u_len < min_c_len || v_len < min_c_len {
            return Err(H265Error::InvalidDimensions(
                "YUV plane buffer shorter than required stride/height extent".to_string(),
            ));
        }

        Ok(())
    }

    /// Returns an estimated byte footprint across all pixel planes for queue budgeting.
    #[must_use]
    pub fn approx_byte_size(&self) -> usize {
        match &self.planes {
            PixelPlanes::U8 { y, u, v } => y
                .len()
                .saturating_add(u.len())
                .saturating_add(v.len()),
            PixelPlanes::U16 { y, u, v } => y
                .len()
                .saturating_add(u.len())
                .saturating_add(v.len())
                .saturating_mul(2),
        }
    }

    /// Computes required tight RGBA8888 output buffer byte count (`width * height * 4`).
    pub fn rgba_byte_len(&self) -> Result<usize> {
        let w = usize::try_from(self.width)
            .map_err(|_| H265Error::InvalidDimensions("width exceeds usize".to_string()))?;
        let h = usize::try_from(self.height)
            .map_err(|_| H265Error::InvalidDimensions("height exceeds usize".to_string()))?;
        w.checked_mul(h)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| H265Error::InvalidDimensions("RGBA byte count overflow".to_string()))
    }

    /// Computes required tight RGB888 output buffer byte count (`width * height * 3`).
    pub fn rgb_byte_len(&self) -> Result<usize> {
        let w = usize::try_from(self.width)
            .map_err(|_| H265Error::InvalidDimensions("width exceeds usize".to_string()))?;
        let h = usize::try_from(self.height)
            .map_err(|_| H265Error::InvalidDimensions("height exceeds usize".to_string()))?;
        w.checked_mul(h)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| H265Error::InvalidDimensions("RGB byte count overflow".to_string()))
    }

    /// Computes required tight NV12 output buffer byte count (`w * h + ceil(w/2) * ceil(h/2) * 2`).
    pub fn nv12_byte_len(&self) -> Result<usize> {
        let w = usize::try_from(self.width)
            .map_err(|_| H265Error::InvalidDimensions("width exceeds usize".to_string()))?;
        let h = usize::try_from(self.height)
            .map_err(|_| H265Error::InvalidDimensions("height exceeds usize".to_string()))?;
        let y_bytes = w
            .checked_mul(h)
            .ok_or_else(|| H265Error::InvalidDimensions("NV12 Y plane overflow".to_string()))?;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let uv_bytes = cw
            .checked_mul(2)
            .and_then(|row| row.checked_mul(ch))
            .ok_or_else(|| H265Error::InvalidDimensions("NV12 UV plane overflow".to_string()))?;
        y_bytes
            .checked_add(uv_bytes)
            .ok_or_else(|| H265Error::InvalidDimensions("NV12 total byte overflow".to_string()))
    }
}

fn checked_plane_len(stride: usize, rows: usize, active_width: usize) -> Result<usize> {
    if rows == 0 || active_width == 0 {
        return Ok(0);
    }
    rows.checked_sub(1)
        .and_then(|r| r.checked_mul(stride))
        .and_then(|head| head.checked_add(active_width))
        .ok_or_else(|| H265Error::InvalidDimensions("plane extent overflow".to_string()))
}
