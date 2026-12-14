use crate::error::{H265Error, Result};
use crate::sei::{DecodedPictureHashInfo, HdrMetadata, PictureHashType};

/// Output pixel layout identifiers shared across Rust, C ABI, Android, and WebAssembly APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum OutputFormat {
    /// Packed 32-bit `R, G, B, A` bytes (`width * height * 4`).
    Rgba8888 = 0,
    /// Packed 24-bit `R, G, B` bytes (`width * height * 3`).
    Rgb888 = 1,
    /// Planar Y + interleaved UV (`YUV 4:2:0` semi-planar NV12).
    Nv12 = 2,
    /// Packed 32-bit `B, G, R, A` bytes (`width * height * 4`, native Windows/macOS/Metal/Skia).
    Bgra8888 = 3,
    /// Tight planar `Y + U + V` (`YUV 4:2:0` planar I420).
    I420 = 4,
    /// Semi-planar 10/16-bit LE `Y` + interleaved `UV` (`YUV 4:2:0` P010LE, samples MSB-aligned).
    P010 = 5,
}

impl OutputFormat {
    /// Converts a raw integer ABI code into an `OutputFormat`.
    #[must_use]
    pub const fn from_i32(code: i32) -> Option<Self> {
        match code {
            0 => Some(Self::Rgba8888),
            1 => Some(Self::Rgb888),
            2 => Some(Self::Nv12),
            3 => Some(Self::Bgra8888),
            4 => Some(Self::I420),
            5 => Some(Self::P010),
            _ => None,
        }
    }
}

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
        /// Luma (Y) sample plane.
        y: Vec<u8>,
        /// Chroma Cb (U) sample plane.
        u: Vec<u8>,
        /// Chroma Cr (V) sample plane.
        v: Vec<u8>,
    },
    /// High bit-depth samples (`10`-bit in `[0..=1023]`, `12`-bit in `[0..=4095]`).
    U16 {
        /// 16-bit luma (Y) sample plane.
        y: Vec<u16>,
        /// 16-bit chroma Cb (U) sample plane.
        u: Vec<u16>,
        /// 16-bit chroma Cr (V) sample plane.
        v: Vec<u16>,
    },
}

/// Decoded video frame with cropped planar YUV buffers, stride info, HDR metadata, and presentation timestamp.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoFrame {
    /// Active display width in pixels.
    pub width: u32,
    /// Active display height in pixels.
    pub height: u32,
    /// Luma row stride in samples (`>= width`).
    pub y_stride: usize,
    /// Chroma row stride in samples (`>= chroma_width`).
    pub chroma_stride: usize,
    /// Active chroma width in samples.
    pub chroma_width: u32,
    /// Active chroma height in samples.
    pub chroma_height: u32,
    /// Bit depth per sample (`8`, `10`, or `12`).
    pub bit_depth: u8,
    /// Chroma subsampling format (`Mono`, `Yuv420`, `Yuv422`, `Yuv444`).
    pub subsampling: ChromaSubsampling,
    /// Picture Order Count (`PicOrderCntVal`).
    pub poc: i32,
    /// Presentation timestamp propagated from the input stream.
    pub pts: i64,
    /// True if frame originates from HDR SEI or 10/12-bit HDR transfer characteristics.
    pub is_hdr: bool,
    /// Optional active HDR10 static metadata decoded from SEI messages.
    pub hdr_metadata: Option<HdrMetadata>,
    /// Sample aspect ratio `(width, height)`.
    pub sar: (u16, u16),
    /// Backing planar YUV sample storage.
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

    /// Normalizes padded plane strides into a tightly packed `VideoFrame` (`y_stride == width`).
    pub fn into_normalized_tight(self) -> Result<Self> {
        self.validate()?;
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = self.chroma_width as usize;
        let ch = self.chroma_height as usize;

        if self.y_stride == w && (self.subsampling == ChromaSubsampling::Mono || self.chroma_stride == cw) {
            return Ok(self);
        }

        let planes = match &self.planes {
            PixelPlanes::U8 { y, u, v } => PixelPlanes::U8 {
                y: copy_tight_rows(y, self.y_stride, w, h)?,
                u: copy_tight_rows(u, self.chroma_stride, cw, ch)?,
                v: copy_tight_rows(v, self.chroma_stride, cw, ch)?,
            },
            PixelPlanes::U16 { y, u, v } => PixelPlanes::U16 {
                y: copy_tight_rows(y, self.y_stride, w, h)?,
                u: copy_tight_rows(u, self.chroma_stride, cw, ch)?,
                v: copy_tight_rows(v, self.chroma_stride, cw, ch)?,
            },
        };

        Ok(Self {
            width: self.width,
            height: self.height,
            y_stride: w,
            chroma_stride: cw,
            chroma_width: self.chroma_width,
            chroma_height: self.chroma_height,
            bit_depth: self.bit_depth,
            subsampling: self.subsampling,
            poc: self.poc,
            pts: self.pts,
            is_hdr: self.is_hdr,
            hdr_metadata: self.hdr_metadata,
            sar: self.sar,
            planes,
        })
    }

    /// Extracts tightly packed 8-bit planar Y, U, and V slices (rounding-downshifting 10/12-bit if needed).
    pub fn to_tight_yuv_u8(&self) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        self.validate()?;
        let w = usize::try_from(self.width)
            .map_err(|_| H265Error::InvalidDimensions("width exceeds usize".to_string()))?;
        let h = usize::try_from(self.height)
            .map_err(|_| H265Error::InvalidDimensions("height exceeds usize".to_string()))?;
        let cw = usize::try_from(self.chroma_width)
            .map_err(|_| H265Error::InvalidDimensions("chroma width exceeds usize".to_string()))?;
        let ch = usize::try_from(self.chroma_height)
            .map_err(|_| H265Error::InvalidDimensions("chroma height exceeds usize".to_string()))?;

        let y_total = w
            .checked_mul(h)
            .ok_or_else(|| H265Error::InvalidDimensions("tight Y size overflow".to_string()))?;
        let c_total = cw
            .checked_mul(ch)
            .ok_or_else(|| H265Error::InvalidDimensions("tight UV size overflow".to_string()))?;

        let mut y_out = Vec::with_capacity(y_total);
        let mut u_out = Vec::with_capacity(c_total);
        let mut v_out = Vec::with_capacity(c_total);

        match &self.planes {
            PixelPlanes::U8 { y, u, v } => {
                for row in 0..h {
                    y_out.extend_from_slice(&y[row * self.y_stride..row * self.y_stride + w]);
                }
                for row in 0..ch {
                    u_out.extend_from_slice(
                        &u[row * self.chroma_stride..row * self.chroma_stride + cw],
                    );
                    v_out.extend_from_slice(
                        &v[row * self.chroma_stride..row * self.chroma_stride + cw],
                    );
                }
            }
            PixelPlanes::U16 { y, u, v } => {
                let shift = self.bit_depth.saturating_sub(8);
                let half = if shift > 0 { 1u16 << (shift - 1) } else { 0 };
                let max_val = (1u16 << self.bit_depth) - 1;
                for row in 0..h {
                    for &s in &y[row * self.y_stride..row * self.y_stride + w] {
                        let rounded = s.min(max_val).saturating_add(half) >> shift;
                        y_out.push(rounded.min(255) as u8);
                    }
                }
                for row in 0..ch {
                    for &s in &u[row * self.chroma_stride..row * self.chroma_stride + cw] {
                        let rounded = s.min(max_val).saturating_add(half) >> shift;
                        u_out.push(rounded.min(255) as u8);
                    }
                    for &s in &v[row * self.chroma_stride..row * self.chroma_stride + cw] {
                        let rounded = s.min(max_val).saturating_add(half) >> shift;
                        v_out.push(rounded.min(255) as u8);
                    }
                }
            }
        }

        Ok((y_out, u_out, v_out))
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

    /// Computes required tight RGBA8888 / BGRA8888 output buffer byte count (`width * height * 4`).
    pub fn rgba_byte_len(&self) -> Result<usize> {
        self.packed_strided_byte_len(4, None)
    }

    /// Computes required tight RGB888 output buffer byte count (`width * height * 3`).
    pub fn rgb_byte_len(&self) -> Result<usize> {
        self.packed_strided_byte_len(3, None)
    }

    /// Computes required byte count for a packed format with optional custom `stride_bytes`.
    pub fn packed_strided_byte_len(
        &self,
        channels: usize,
        stride_bytes: Option<usize>,
    ) -> Result<usize> {
        let w = usize::try_from(self.width)
            .map_err(|_| H265Error::InvalidDimensions("width exceeds usize".to_string()))?;
        let h = usize::try_from(self.height)
            .map_err(|_| H265Error::InvalidDimensions("height exceeds usize".to_string()))?;
        let tight_row = w
            .checked_mul(channels)
            .ok_or_else(|| H265Error::InvalidDimensions("row byte count overflow".to_string()))?;
        let row_stride = match stride_bytes {
            Some(s) => {
                if s < tight_row {
                    return Err(H265Error::InvalidDimensions(format!(
                        "stride {s} smaller than active row bytes {tight_row}"
                    )));
                }
                s
            }
            None => tight_row,
        };
        checked_plane_len(row_stride, h, tight_row)
    }

    /// Computes required tight NV12 / I420 output buffer byte count (`w * h + ceil(w/2) * ceil(h/2) * 2`).
    pub fn nv12_byte_len(&self) -> Result<usize> {
        self.nv12_strided_byte_len(None)
    }

    /// Computes required NV12 output buffer byte count with optional custom `stride_bytes`.
    pub fn nv12_strided_byte_len(&self, stride_bytes: Option<usize>) -> Result<usize> {
        let w = usize::try_from(self.width)
            .map_err(|_| H265Error::InvalidDimensions("width exceeds usize".to_string()))?;
        let h = usize::try_from(self.height)
            .map_err(|_| H265Error::InvalidDimensions("height exceeds usize".to_string()))?;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let min_uv_row = cw
            .checked_mul(2)
            .ok_or_else(|| H265Error::InvalidDimensions("NV12 UV row overflow".to_string()))?;

        match stride_bytes {
            Some(stride) => {
                let min_stride = w.max(min_uv_row);
                if stride < min_stride {
                    return Err(H265Error::InvalidDimensions(format!(
                        "NV12 stride {stride} smaller than minimum row bytes {min_stride}"
                    )));
                }
                let y_bytes = stride
                    .checked_mul(h)
                    .ok_or_else(|| H265Error::InvalidDimensions("NV12 strided Y overflow".to_string()))?;
                let uv_bytes = stride
                    .checked_mul(ch)
                    .ok_or_else(|| H265Error::InvalidDimensions("NV12 strided UV overflow".to_string()))?;
                y_bytes
                    .checked_add(uv_bytes)
                    .ok_or_else(|| H265Error::InvalidDimensions("NV12 strided total overflow".to_string()))
            }
            None => {
                let y_bytes = w
                    .checked_mul(h)
                    .ok_or_else(|| H265Error::InvalidDimensions("YUV Y plane overflow".to_string()))?;
                let uv_bytes = min_uv_row
                    .checked_mul(ch)
                    .ok_or_else(|| H265Error::InvalidDimensions("YUV UV plane overflow".to_string()))?;
                y_bytes
                    .checked_add(uv_bytes)
                    .ok_or_else(|| H265Error::InvalidDimensions("YUV total byte overflow".to_string()))
            }
        }
    }

    /// Computes required I420 output buffer byte count with optional custom luma `stride_bytes` (`c_stride = ceil(stride/2)`).
    pub fn i420_strided_byte_len(&self, stride_bytes: Option<usize>) -> Result<usize> {
        let Some(stride) = stride_bytes else {
            return self.nv12_byte_len();
        };
        let w = usize::try_from(self.width)
            .map_err(|_| H265Error::InvalidDimensions("width exceeds usize".to_string()))?;
        let h = usize::try_from(self.height)
            .map_err(|_| H265Error::InvalidDimensions("height exceeds usize".to_string()))?;
        if stride < w {
            return Err(H265Error::InvalidDimensions(format!(
                "I420 luma stride {stride} smaller than width {w}"
            )));
        }
        let ch = h.div_ceil(2);
        let c_stride = stride.div_ceil(2);
        let y_bytes = stride
            .checked_mul(h)
            .ok_or_else(|| H265Error::InvalidDimensions("I420 strided Y overflow".to_string()))?;
        let uv_bytes = c_stride
            .checked_mul(2)
            .and_then(|row| row.checked_mul(ch))
            .ok_or_else(|| H265Error::InvalidDimensions("I420 strided UV overflow".to_string()))?;
        y_bytes
            .checked_add(uv_bytes)
            .ok_or_else(|| H265Error::InvalidDimensions("I420 strided total overflow".to_string()))
    }

    /// Computes required tight P010LE (16-bit per sample Y + interleaved UV) output byte count.
    pub fn p010_byte_len(&self) -> Result<usize> {
        self.nv12_byte_len()?
            .checked_mul(2)
            .ok_or_else(|| H265Error::InvalidDimensions("P010 total byte overflow".to_string()))
    }

    /// Computes required P010LE output byte count with optional custom row `stride_bytes`.
    pub fn p010_strided_byte_len(&self, stride_bytes: Option<usize>) -> Result<usize> {
        let Some(stride) = stride_bytes else {
            return self.p010_byte_len();
        };
        let w = usize::try_from(self.width)
            .map_err(|_| H265Error::InvalidDimensions("width exceeds usize".to_string()))?;
        let h = usize::try_from(self.height)
            .map_err(|_| H265Error::InvalidDimensions("height exceeds usize".to_string()))?;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let min_y_row = w
            .checked_mul(2)
            .ok_or_else(|| H265Error::InvalidDimensions("P010 Y row overflow".to_string()))?;
        let min_uv_row = cw
            .checked_mul(4)
            .ok_or_else(|| H265Error::InvalidDimensions("P010 UV row overflow".to_string()))?;
        let min_stride = min_y_row.max(min_uv_row);
        if stride < min_stride {
            return Err(H265Error::InvalidDimensions(format!(
                "P010 stride {stride} smaller than minimum row bytes {min_stride}"
            )));
        }
        let rows = h
            .checked_add(ch)
            .ok_or_else(|| H265Error::InvalidDimensions("P010 row count overflow".to_string()))?;
        stride
            .checked_mul(rows)
            .ok_or_else(|| H265Error::InvalidDimensions("P010 strided total overflow".to_string()))
    }

    /// Computes required byte count for `OutputFormat`.
    pub fn output_byte_len(&self, format: OutputFormat, stride_bytes: Option<usize>) -> Result<usize> {
        match format {
            OutputFormat::Rgba8888 | OutputFormat::Bgra8888 => {
                self.packed_strided_byte_len(4, stride_bytes)
            }
            OutputFormat::Rgb888 => self.packed_strided_byte_len(3, stride_bytes),
            OutputFormat::Nv12 => self.nv12_strided_byte_len(stride_bytes),
            OutputFormat::I420 => self.i420_strided_byte_len(stride_bytes),
            OutputFormat::P010 => self.p010_strided_byte_len(stride_bytes),
        }
    }

    /// Computes the ITU-T H.265 Annex D.2.20 additive 32-bit `picture_checksum` `[Y, Cb, Cr]`.
    pub fn compute_picture_checksum(&self) -> Result<[u32; 3]> {
        self.validate()?;
        let w = usize::try_from(self.width)
            .map_err(|_| H265Error::InvalidDimensions("width exceeds usize".to_string()))?;
        let h = usize::try_from(self.height)
            .map_err(|_| H265Error::InvalidDimensions("height exceeds usize".to_string()))?;
        let cw = usize::try_from(self.chroma_width)
            .map_err(|_| H265Error::InvalidDimensions("chroma width exceeds usize".to_string()))?;
        let ch = usize::try_from(self.chroma_height)
            .map_err(|_| H265Error::InvalidDimensions("chroma height exceeds usize".to_string()))?;

        let (sum_y, sum_u, sum_v) = match &self.planes {
            PixelPlanes::U8 { y, u, v } => (
                plane_checksum_u8(y, self.y_stride, w, h),
                plane_checksum_u8(u, self.chroma_stride, cw, ch),
                plane_checksum_u8(v, self.chroma_stride, cw, ch),
            ),
            PixelPlanes::U16 { y, u, v } => (
                plane_checksum_u16(y, self.y_stride, w, h),
                plane_checksum_u16(u, self.chroma_stride, cw, ch),
                plane_checksum_u16(v, self.chroma_stride, cw, ch),
            ),
        };
        Ok([sum_y, sum_u, sum_v])
    }

    /// Verifies this frame against a parsed `decoded_picture_hash` SEI message when `hash_type == Checksum`.
    ///
    /// Returns `Ok(true)` if the checksum matches all active planes, `Ok(false)` on mismatch or unsupported
    /// digest length, or an error if frame dimensions/strides are invalid.
    pub fn verify_picture_hash(&self, info: &DecodedPictureHashInfo) -> Result<bool> {
        if info.hash_type != PictureHashType::Checksum {
            self.validate()?;
            return Ok(false);
        }
        let expected = self.compute_picture_checksum()?;
        let active_planes = if self.subsampling == ChromaSubsampling::Mono {
            1
        } else {
            3
        };
        if info.digests.len() < active_planes {
            return Ok(false);
        }
        for (idx, &computed) in expected.iter().take(active_planes).enumerate() {
            let bytes = &info.digests[idx];
            if bytes.len() != 4 {
                return Ok(false);
            }
            let target = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if computed != target {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

fn plane_checksum_u8(plane: &[u8], stride: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0u32;
    for y in 0..h {
        let row = &plane[y * stride..y * stride + w];
        for (x, &sample) in row.iter().enumerate() {
            let xor_mask = ((x & 0xFF) ^ (y & 0xFF) ^ (x >> 8) ^ (y >> 8)) as u32;
            sum = sum.wrapping_add(u32::from(sample) ^ xor_mask);
        }
    }
    sum
}

fn plane_checksum_u16(plane: &[u16], stride: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0u32;
    for y in 0..h {
        let row = &plane[y * stride..y * stride + w];
        for (x, &sample) in row.iter().enumerate() {
            let xor_mask = ((x & 0xFF) ^ (y & 0xFF) ^ (x >> 8) ^ (y >> 8)) as u32;
            let lo = u32::from(sample & 0xFF) ^ xor_mask;
            let hi = u32::from(sample >> 8) ^ xor_mask;
            sum = sum.wrapping_add(lo).wrapping_add(hi);
        }
    }
    sum
}

fn copy_tight_rows<T: Copy>(
    src: &[T],
    stride: usize,
    width: usize,
    height: usize,
) -> Result<Vec<T>> {
    let total = width
        .checked_mul(height)
        .ok_or_else(|| H265Error::InvalidDimensions("normalized plane overflow".to_string()))?;
    let mut out = Vec::with_capacity(total);
    for row in 0..height {
        let start = row * stride;
        out.extend_from_slice(&src[start..start + width]);
    }
    Ok(out)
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
