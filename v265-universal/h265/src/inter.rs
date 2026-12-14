use crate::error::{H265Error, Result};

/// H.265 Table 8-8 luma 8-tap fractional interpolation filter coefficients (`frac = 0..=3` quarter-pel).
#[rustfmt::skip]
pub const LUMA_FILTER: [[i32; 8]; 4] = [
    [ 0,  0,   0, 64,  0,   0,  0,  0],
    [-1,  4, -10, 58, 17,  -5,  1,  0],
    [-1,  4, -11, 40, 40, -11,  4, -1],
    [ 0,  1,  -5, 17, 58, -10,  4, -1],
];

/// H.265 Table 8-9 chroma 4-tap fractional interpolation filter coefficients (`frac = 0..=7` eighth-pel).
#[rustfmt::skip]
pub const CHROMA_FILTER: [[i32; 4]; 8] = [
    [ 0, 64,  0,  0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

/// Performs separable 8-tap H.265 quarter-pel luma motion compensation for an `w x h` PU.
///
/// `ref_plane` must cover at least `[0..ref_h]` rows of `ref_stride`, and `origin_x/origin_y` are
/// clamped at reference boundaries using edge replication (motion vector `mv_x/mv_y` in 1/4-pel units).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_luma_block(
    ref_plane: &[u16],
    ref_stride: usize,
    ref_w: usize,
    ref_h: usize,
    origin_x: i32,
    origin_y: i32,
    mv_x_qpel: i32,
    mv_y_qpel: i32,
    pu_w: usize,
    pu_h: usize,
    bit_depth: u8,
    dst: &mut [u16],
) -> Result<()> {
    validate_mc_inputs(ref_plane.len(), ref_stride, ref_w, ref_h, pu_w, pu_h, bit_depth, dst.len())?;

    let int_x = origin_x + mv_x_qpel.div_euclid(4);
    let int_y = origin_y + mv_y_qpel.div_euclid(4);
    let frac_x = mv_x_qpel.rem_euclid(4) as usize;
    let frac_y = mv_y_qpel.rem_euclid(4) as usize;

    let max_sample = (1i32 << bit_depth) - 1;
    let shift1 = i32::from(bit_depth) - 8;
    let shift2 = 6i32;
    let offset1 = if shift1 > 0 { 1i32 << (shift1 - 1) } else { 0 };
    let offset2 = 1i32 << (shift2 - 1);

    if frac_x == 0 && frac_y == 0 {
        for row in 0..pu_h {
            let sy = (int_y + row as i32).clamp(0, ref_h as i32 - 1) as usize;
            for col in 0..pu_w {
                let sx = (int_x + col as i32).clamp(0, ref_w as i32 - 1) as usize;
                dst[row * pu_w + col] = ref_plane[sy * ref_stride + sx].min(max_sample as u16);
            }
        }
        return Ok(());
    }

    let cx = &LUMA_FILTER[frac_x];
    let cy = &LUMA_FILTER[frac_y];

    if frac_y == 0 {
        for row in 0..pu_h {
            let sy = (int_y + row as i32).clamp(0, ref_h as i32 - 1) as usize;
            let row_slice = &ref_plane[sy * ref_stride..];
            for col in 0..pu_w {
                let mut sum = 0i32;
                for (tap, &coeff) in cx.iter().enumerate() {
                    let sx = (int_x + col as i32 + tap as i32 - 3).clamp(0, ref_w as i32 - 1) as usize;
                    sum += coeff * i32::from(row_slice[sx]);
                }
                let val = (sum + 32) >> 6;
                dst[row * pu_w + col] = val.clamp(0, max_sample) as u16;
            }
        }
        return Ok(());
    }

    if frac_x == 0 {
        for row in 0..pu_h {
            for col in 0..pu_w {
                let sx = (int_x + col as i32).clamp(0, ref_w as i32 - 1) as usize;
                let mut sum = 0i32;
                for (tap, &coeff) in cy.iter().enumerate() {
                    let sy = (int_y + row as i32 + tap as i32 - 3).clamp(0, ref_h as i32 - 1) as usize;
                    sum += coeff * i32::from(ref_plane[sy * ref_stride + sx]);
                }
                let val = (sum + 32) >> 6;
                dst[row * pu_w + col] = val.clamp(0, max_sample) as u16;
            }
        }
        return Ok(());
    }

    let tmp_h = pu_h + 7;
    let mut tmp = vec![0i32; pu_w * tmp_h];
    for row in 0..tmp_h {
        let sy = (int_y + row as i32 - 3).clamp(0, ref_h as i32 - 1) as usize;
        let row_slice = &ref_plane[sy * ref_stride..];
        for col in 0..pu_w {
            let mut sum = 0i32;
            for (tap, &coeff) in cx.iter().enumerate() {
                let sx = (int_x + col as i32 + tap as i32 - 3).clamp(0, ref_w as i32 - 1) as usize;
                sum += coeff * i32::from(row_slice[sx]);
            }
            tmp[row * pu_w + col] = (sum + offset1) >> shift1;
        }
    }

    for row in 0..pu_h {
        for col in 0..pu_w {
            let mut sum = 0i32;
            for (tap, &coeff) in cy.iter().enumerate() {
                sum += coeff * tmp[(row + tap) * pu_w + col];
            }
            let val = ((sum + offset2) >> shift2) >> (14 - i32::from(bit_depth));
            dst[row * pu_w + col] = val.clamp(0, max_sample) as u16;
        }
    }

    Ok(())
}

/// Performs separable 4-tap H.265 1/8-pel chroma motion compensation for an `pu_w x pu_h` chroma PU.
#[allow(clippy::too_many_arguments)]
pub fn interpolate_chroma_block(
    ref_plane: &[u16],
    ref_stride: usize,
    ref_w: usize,
    ref_h: usize,
    origin_x: i32,
    origin_y: i32,
    mv_x_eighth_pel: i32,
    mv_y_eighth_pel: i32,
    pu_w: usize,
    pu_h: usize,
    bit_depth: u8,
    dst: &mut [u16],
) -> Result<()> {
    validate_mc_inputs(ref_plane.len(), ref_stride, ref_w, ref_h, pu_w, pu_h, bit_depth, dst.len())?;

    let int_x = origin_x + mv_x_eighth_pel.div_euclid(8);
    let int_y = origin_y + mv_y_eighth_pel.div_euclid(8);
    let frac_x = mv_x_eighth_pel.rem_euclid(8) as usize;
    let frac_y = mv_y_eighth_pel.rem_euclid(8) as usize;
    let max_sample = (1i32 << bit_depth) - 1;

    let cx = &CHROMA_FILTER[frac_x];
    let cy = &CHROMA_FILTER[frac_y];

    let tmp_h = pu_h + 3;
    let mut tmp = vec![0i32; pu_w * tmp_h];
    for row in 0..tmp_h {
        let sy = (int_y + row as i32 - 1).clamp(0, ref_h as i32 - 1) as usize;
        let row_slice = &ref_plane[sy * ref_stride..];
        for col in 0..pu_w {
            let mut sum = 0i32;
            for (tap, &coeff) in cx.iter().enumerate() {
                let sx = (int_x + col as i32 + tap as i32 - 1).clamp(0, ref_w as i32 - 1) as usize;
                sum += coeff * i32::from(row_slice[sx]);
            }
            tmp[row * pu_w + col] = sum >> i32::from(bit_depth - 8);
        }
    }

    let shift2 = 12 - (i32::from(bit_depth) - 8);
    let offset2 = 1i32 << (shift2 - 1);
    for row in 0..pu_h {
        for col in 0..pu_w {
            let mut sum = 0i32;
            for (tap, &coeff) in cy.iter().enumerate() {
                sum += coeff * tmp[(row + tap) * pu_w + col];
            }
            let val = (sum + offset2) >> shift2;
            dst[row * pu_w + col] = val.clamp(0, max_sample) as u16;
        }
    }

    Ok(())
}

/// Applies default bi-predictive averaging `(pred_l0 + pred_l1 + 1) >> 1` with clipping.
pub fn bipred_average_blocks(
    pred_l0: &[u16],
    pred_l1: &[u16],
    bit_depth: u8,
    dst: &mut [u16],
) -> Result<()> {
    if pred_l0.len() != pred_l1.len() || dst.len() < pred_l0.len() {
        return Err(H265Error::InvalidDimensions(
            "bi-prediction slice lengths mismatch".to_string(),
        ));
    }
    let max_sample = (1u16 << bit_depth.clamp(8, 12)) - 1;
    for i in 0..pred_l0.len() {
        let avg = (u32::from(pred_l0[i]) + u32::from(pred_l1[i]) + 1) >> 1;
        dst[i] = (avg as u16).min(max_sample);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_mc_inputs(
    plane_len: usize,
    ref_stride: usize,
    ref_w: usize,
    ref_h: usize,
    pu_w: usize,
    pu_h: usize,
    bit_depth: u8,
    dst_len: usize,
) -> Result<()> {
    if ref_w == 0 || ref_h == 0 || pu_w == 0 || pu_h == 0 {
        return Err(H265Error::InvalidDimensions(
            "reference and PU dimensions must be non-zero".to_string(),
        ));
    }
    if ref_stride < ref_w {
        return Err(H265Error::InvalidDimensions(
            "reference stride smaller than reference width".to_string(),
        ));
    }
    if !matches!(bit_depth, 8 | 10 | 12) {
        return Err(H265Error::Unsupported(format!(
            "unsupported bit depth {bit_depth}"
        )));
    }
    let needed_ref = (ref_h - 1)
        .checked_mul(ref_stride)
        .and_then(|s| s.checked_add(ref_w))
        .ok_or_else(|| H265Error::InvalidDimensions("reference extent overflow".to_string()))?;
    if plane_len < needed_ref {
        return Err(H265Error::InvalidDimensions(
            "reference plane buffer shorter than dimensions".to_string(),
        ));
    }
    let needed_dst = pu_w
        .checked_mul(pu_h)
        .ok_or_else(|| H265Error::InvalidDimensions("PU area overflow".to_string()))?;
    if dst_len < needed_dst {
        return Err(H265Error::InvalidDimensions(
            "MC destination buffer too small".to_string(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_pel_luma_preserves_constant_field_and_interpolates_step() {
        let flat = vec![120u16; 16 * 16];
        let mut dst = vec![0u16; 4 * 4];
        interpolate_luma_block(&flat, 16, 16, 16, 4, 4, 2, 2, 4, 4, 8, &mut dst).unwrap();
        assert!(dst.iter().all(|&v| v == 120));

        // Linear ramp along X should interpolate smoothly at half-pel (+2 qpel).
        let mut ramp = vec![0u16; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                ramp[y * 16 + x] = (x * 10) as u16;
            }
        }
        interpolate_luma_block(&ramp, 16, 16, 16, 4, 4, 2, 0, 4, 4, 8, &mut dst).unwrap();
        assert_eq!(dst[0], 45);
        assert_eq!(dst[1], 55);
    }

    #[test]
    fn chroma_eighth_pel_and_bipred_average_work() {
        let flat = vec![200u16; 8 * 8];
        let mut pred0 = vec![0u16; 4];
        let mut pred1 = vec![100u16; 4];
        let mut out = vec![0u16; 4];
        interpolate_chroma_block(&flat, 8, 8, 8, 2, 2, 3, 5, 2, 2, 8, &mut pred0).unwrap();
        assert!(pred0.iter().all(|&v| v == 200));

        bipred_average_blocks(&pred0, &pred1, 8, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 150));

        pred1[0] = 101;
        bipred_average_blocks(&pred0, &pred1, 8, &mut out).unwrap();
        assert_eq!(out[0], 151); // (200 + 101 + 1) >> 1
    }
}
