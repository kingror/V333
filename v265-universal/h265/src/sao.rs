use crate::error::{H265Error, Result};

/// SAO Edge Offset directional class (`sao_eo_class` per ITU-T H.265 Table 7-8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SaoEdgeClass {
    /// `0`: 1-D 0-degree horizontal (`(x-1,y)` and `(x+1,y)`).
    Horizontal0 = 0,
    /// `1`: 1-D 90-degree vertical (`(x,y-1)` and `(x,y+1)`).
    Vertical90 = 1,
    /// `2`: 1-D 135-degree diagonal (`(x-1,y-1)` and `(x+1,y+1)`).
    Diag135 = 2,
    /// `3`: 1-D 45-degree diagonal (`(x+1,y-1)` and `(x-1,y+1)`).
    Diag45 = 3,
}

/// Sample Adaptive Offset (SAO) filter parameters for a CTB component (ITU-T H.265 8.7.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaoParams {
    /// SAO disabled for this CTB component.
    None,
    /// Band offset (`start_band` in `0..=31`, 4 consecutive band offsets `offsets[0..4]`).
    BandOffset {
        /// Starting band index (`0..=31`, mod 32 wrap for consecutive bands).
        start_band: u8,
        /// Signed offset adjustments for the 4 active bands.
        offsets: [i8; 4],
    },
    /// Edge offset using directional neighbor comparison.
    EdgeOffset {
        /// Directional comparison axis.
        class: SaoEdgeClass,
        /// Offsets mapped to edge indices `[idx1 (valley), idx2 (half-valley), idx3 (half-peak), idx4 (peak)]`.
        offsets: [i8; 4],
    },
}

/// Applies SAO filtering from `src` into `dst` across a single CTB/region (`bit_depth` = 8, 10, or 12).
#[allow(clippy::too_many_arguments)]
pub fn apply_sao_region_u16(
    src: &[u16],
    dst: &mut [u16],
    stride: usize,
    pic_w: usize,
    pic_h: usize,
    x0: usize,
    y0: usize,
    region_w: usize,
    region_h: usize,
    bit_depth: u8,
    params: SaoParams,
) -> Result<()> {
    if !matches!(bit_depth, 8 | 10 | 12) {
        return Err(H265Error::Unsupported(format!(
            "unsupported bit depth {bit_depth} for SAO filter"
        )));
    }
    if stride < pic_w || pic_w == 0 || pic_h == 0 {
        return Err(H265Error::InvalidDimensions(
            "invalid SAO picture dimensions or stride".to_string(),
        ));
    }
    let min_len = (pic_h - 1)
        .checked_mul(stride)
        .and_then(|s| s.checked_add(pic_w))
        .ok_or_else(|| H265Error::InvalidDimensions("SAO plane extent overflow".to_string()))?;
    if src.len() < min_len || dst.len() < min_len {
        return Err(H265Error::InvalidDimensions(
            "SAO source or destination buffer smaller than picture extent".to_string(),
        ));
    }

    let x_end = x0.saturating_add(region_w).min(pic_w);
    let y_end = y0.saturating_add(region_h).min(pic_h);
    let max_sample = (1i32 << bit_depth) - 1;

    match params {
        SaoParams::None => {
            for y in y0..y_end {
                let row_off = y * stride;
                dst[row_off + x0..row_off + x_end]
                    .copy_from_slice(&src[row_off + x0..row_off + x_end]);
            }
        }
        SaoParams::BandOffset { start_band, offsets } => {
            let band_shift = bit_depth - 5;
            for y in y0..y_end {
                let row_off = y * stride;
                for x in x0..x_end {
                    let s = src[row_off + x];
                    let band = ((s >> band_shift) & 31) as u8;
                    let delta = band.wrapping_sub(start_band) & 31;
                    let adj = if delta < 4 {
                        i32::from(offsets[usize::from(delta)])
                    } else {
                        0
                    };
                    dst[row_off + x] = (i32::from(s) + adj).clamp(0, max_sample) as u16;
                }
            }
        }
        SaoParams::EdgeOffset { class, offsets } => {
            let (dx0, dy0, dx1, dy1): (isize, isize, isize, isize) = match class {
                SaoEdgeClass::Horizontal0 => (-1, 0, 1, 0),
                SaoEdgeClass::Vertical90 => (0, -1, 0, 1),
                SaoEdgeClass::Diag135 => (-1, -1, 1, 1),
                SaoEdgeClass::Diag45 => (1, -1, -1, 1),
            };
            for y in y0..y_end {
                let row_off = y * stride;
                for x in x0..x_end {
                    let nx0 = x as isize + dx0;
                    let ny0 = y as isize + dy0;
                    let nx1 = x as isize + dx1;
                    let ny1 = y as isize + dy1;
                    if nx0 < 0
                        || ny0 < 0
                        || nx1 < 0
                        || ny1 < 0
                        || nx0 >= pic_w as isize
                        || ny0 >= pic_h as isize
                        || nx1 >= pic_w as isize
                        || ny1 >= pic_h as isize
                    {
                        dst[row_off + x] = src[row_off + x];
                        continue;
                    }
                    let c = src[row_off + x];
                    let a = src[(ny0 as usize) * stride + (nx0 as usize)];
                    let b = src[(ny1 as usize) * stride + (nx1 as usize)];
                    let edge_idx = sign_diff(c, a) + sign_diff(c, b);
                    let adj = match edge_idx {
                        -2 => i32::from(offsets[0]),
                        -1 => i32::from(offsets[1]),
                        1 => i32::from(offsets[2]),
                        2 => i32::from(offsets[3]),
                        _ => 0,
                    };
                    dst[row_off + x] = (i32::from(c) + adj).clamp(0, max_sample) as u16;
                }
            }
        }
    }

    Ok(())
}

#[inline]
fn sign_diff(c: u16, n: u16) -> i8 {
    match c.cmp(&n) {
        std::cmp::Ordering::Greater => 1,
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_offset_adjusts_matching_bands_with_clamping() {
        let src = [10u16, 200, 255, 80];
        let mut dst = [0u16; 4];
        // For 8-bit, band = sample >> 3: 255 >> 3 == 31, 200 >> 3 == 25, 10 >> 3 == 1
        let params = SaoParams::BandOffset {
            start_band: 25,
            offsets: [4, 0, 0, 0],
        };
        apply_sao_region_u16(&src, &mut dst, 4, 4, 1, 0, 0, 4, 1, 8, params).unwrap();
        assert_eq!(dst, [10, 204, 255, 80]);
    }

    #[test]
    fn edge_offset_identifies_valleys_and_peaks() {
        // Horizontal row: [50, 20 (valley, idx=-2), 50 (peak, idx=2), 30]
        let src = [50u16, 20, 50, 30];
        let mut dst = [0u16; 4];
        let params = SaoParams::EdgeOffset {
            class: SaoEdgeClass::Horizontal0,
            offsets: [5, 2, -2, -6],
        };
        apply_sao_region_u16(&src, &mut dst, 4, 4, 1, 0, 0, 4, 1, 8, params).unwrap();
        assert_eq!(dst, [50, 25, 44, 30]);
    }
}
