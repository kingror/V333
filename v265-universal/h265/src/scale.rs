use crate::error::{H265Error, Result};
use crate::frame::{ChromaSubsampling, PixelPlanes, VideoFrame};

/// Resizes a tightly packed RGBA8888 image using checked 16.16 fixed-point bilinear interpolation.
pub fn scale_rgba_bilinear(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(H265Error::InvalidDimensions(
            "source and destination dimensions must be non-zero".to_string(),
        ));
    }
    let sw = usize::try_from(src_w)
        .map_err(|_| H265Error::InvalidDimensions("src_w exceeds usize".to_string()))?;
    let sh = usize::try_from(src_h)
        .map_err(|_| H265Error::InvalidDimensions("src_h exceeds usize".to_string()))?;
    let dw = usize::try_from(dst_w)
        .map_err(|_| H265Error::InvalidDimensions("dst_w exceeds usize".to_string()))?;
    let dh = usize::try_from(dst_h)
        .map_err(|_| H265Error::InvalidDimensions("dst_h exceeds usize".to_string()))?;

    let expected_src = sw
        .checked_mul(sh)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| H265Error::InvalidDimensions("source RGBA size overflow".to_string()))?;
    if src.len() < expected_src {
        return Err(H265Error::InvalidDimensions(format!(
            "source RGBA buffer too small: need {expected_src} bytes, got {}",
            src.len()
        )));
    }
    let expected_dst = dw
        .checked_mul(dh)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| H265Error::InvalidDimensions("dest RGBA size overflow".to_string()))?;

    if sw == dw && sh == dh {
        return Ok(src[..expected_src].to_vec());
    }

    let mut dst = vec![0u8; expected_dst];
    scale_packed_plane::<4>(src, sw, sh, sw * 4, &mut dst, dw, dh);
    Ok(dst)
}

/// Converts and scales any validated `VideoFrame` into a tight 8-bit YUV420 `VideoFrame` at `dst_w x dst_h`.
pub fn scale_video_frame_to_yuv420_u8(
    frame: &VideoFrame,
    dst_w: u32,
    dst_h: u32,
) -> Result<VideoFrame> {
    if dst_w == 0 || dst_h == 0 {
        return Err(H265Error::InvalidDimensions(
            "target dimensions must be non-zero".to_string(),
        ));
    }
    frame.validate()?;

    let (y_src, u_src, v_src) = frame.to_tight_yuv_u8()?;
    let sw = frame.width as usize;
    let sh = frame.height as usize;
    let dw = usize::try_from(dst_w)
        .map_err(|_| H265Error::InvalidDimensions("dst_w exceeds usize".to_string()))?;
    let dh = usize::try_from(dst_h)
        .map_err(|_| H265Error::InvalidDimensions("dst_h exceeds usize".to_string()))?;
    let dcw_u32 = dst_w.div_ceil(2);
    let dch_u32 = dst_h.div_ceil(2);
    let dcw = dcw_u32 as usize;
    let dch = dch_u32 as usize;

    let y_len = dw
        .checked_mul(dh)
        .ok_or_else(|| H265Error::InvalidDimensions("scaled Y size overflow".to_string()))?;
    let c_len = dcw
        .checked_mul(dch)
        .ok_or_else(|| H265Error::InvalidDimensions("scaled UV size overflow".to_string()))?;

    let mut y_dst = vec![0u8; y_len];
    scale_packed_plane::<1>(&y_src, sw, sh, sw, &mut y_dst, dw, dh);

    let (u_dst, v_dst) = if frame.subsampling == ChromaSubsampling::Mono {
        (vec![128u8; c_len], vec![128u8; c_len])
    } else {
        let scw = frame.chroma_width as usize;
        let sch = frame.chroma_height as usize;
        let mut u_out = vec![128u8; c_len];
        let mut v_out = vec![128u8; c_len];
        scale_packed_plane::<1>(&u_src, scw, sch, scw, &mut u_out, dcw, dch);
        scale_packed_plane::<1>(&v_src, scw, sch, scw, &mut v_out, dcw, dch);
        (u_out, v_out)
    };

    let scaled = VideoFrame {
        width: dst_w,
        height: dst_h,
        y_stride: dw,
        chroma_stride: dcw,
        chroma_width: dcw_u32,
        chroma_height: dch_u32,
        bit_depth: 8,
        subsampling: ChromaSubsampling::Yuv420,
        poc: frame.poc,
        pts: frame.pts,
        is_hdr: frame.is_hdr,
        hdr_metadata: frame.hdr_metadata,
        sar: frame.sar,
        planes: PixelPlanes::U8 {
            y: y_dst,
            u: u_dst,
            v: v_dst,
        },
    };
    scaled.validate()?;
    Ok(scaled)
}

fn scale_packed_plane<const CHANNELS: usize>(
    src: &[u8],
    sw: usize,
    sh: usize,
    src_stride: usize,
    dst: &mut [u8],
    dw: usize,
    dh: usize,
) {
    let x_step = if dw > 1 && sw > 1 {
        (((sw - 1) as u64) << 16) / ((dw - 1) as u64)
    } else {
        0
    };
    let y_step = if dh > 1 && sh > 1 {
        (((sh - 1) as u64) << 16) / ((dh - 1) as u64)
    } else {
        0
    };

    for dy in 0..dh {
        let fy = (dy as u64) * y_step;
        let y0 = ((fy >> 16) as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let wy1 = (fy & 0xFFFF) as u32;
        let wy0 = 65536 - wy1;

        let row0 = &src[y0 * src_stride..];
        let row1 = &src[y1 * src_stride..];
        let out_row = &mut dst[dy * dw * CHANNELS..(dy + 1) * dw * CHANNELS];

        for (dx, out_px) in out_row.chunks_exact_mut(CHANNELS).enumerate() {
            let fx = (dx as u64) * x_step;
            let x0 = ((fx >> 16) as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let wx1 = (fx & 0xFFFF) as u32;
            let wx0 = 65536 - wx1;

            let w00 = (u64::from(wx0) * u64::from(wy0)) >> 16;
            let w01 = (u64::from(wx1) * u64::from(wy0)) >> 16;
            let w10 = (u64::from(wx0) * u64::from(wy1)) >> 16;
            let w11 = 65536u64.saturating_sub(w00 + w01 + w10);

            for (c, slot) in out_px.iter_mut().enumerate() {
                let p00 = u64::from(row0[x0 * CHANNELS + c]);
                let p01 = u64::from(row0[x1 * CHANNELS + c]);
                let p10 = u64::from(row1[x0 * CHANNELS + c]);
                let p11 = u64::from(row1[x1 * CHANNELS + c]);
                let val = (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11 + 32768) >> 16;
                *slot = val.min(255) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_scaler_preserves_solid_and_upscales_cleanly() {
        let mut src = Vec::with_capacity(2 * 2 * 4);
        // Top-left red, top-right green, bottom-left blue, bottom-right white
        src.extend_from_slice(&[255, 0, 0, 255, 0, 255, 0, 255]);
        src.extend_from_slice(&[0, 0, 255, 255, 255, 255, 255, 255]);

        let scaled = scale_rgba_bilinear(&src, 2, 2, 4, 4).expect("scale 2x2->4x4");
        assert_eq!(scaled.len(), 4 * 4 * 4);
        assert_eq!(&scaled[0..4], &[255, 0, 0, 255]);
        assert_eq!(&scaled[12..16], &[0, 255, 0, 255]);
        assert_eq!(&scaled[48..52], &[0, 0, 255, 255]);
        assert_eq!(&scaled[60..64], &[255, 255, 255, 255]);
    }
}
