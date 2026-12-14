use crate::error::{H265Error, Result};

const LEVEL_SCALE: [i32; 6] = [40, 45, 51, 57, 64, 72];

/// 4x4 DST-VII forward/inverse integer basis (ITU-T H.265 Section 8.6.4.1).
#[rustfmt::skip]
const DST_4X4: [[i32; 4]; 4] = [
    [29,  55,  74,  84],
    [74,  74,   0, -74],
    [84, -29, -74,  55],
    [55, -84,  74, -29],
];

/// Full 32x32 DCT-II integer basis matrix (ITU-T H.265 Table 8-10) cosine quarter-wave LUT scaled by `64 * sqrt(2)`.
///
/// Indexed by quantized phase `m` in `0..=32` representing `round_norm(64 * sqrt(2) * cos(m * pi / 64))`.
/// Sub-sampled automatically via `step = 32 / N` for `4x4`, `8x8`, `16x16`, and `32x32` integer transforms.
#[rustfmt::skip]
const DCT_COS_LUT: [i32; 33] = [
    90, 90, 90, 90, 89, 88, 87, 85,
    83, 82, 80, 78, 75, 73, 70, 67,
    64, 61, 57, 54, 50, 46, 43, 38,
    36, 31, 25, 22, 18, 13,  9,  4,
    0,
];

/// Dequantizes an `n x n` transform coefficient block per ITU-T H.265 Section 8.6.3.
pub fn dequantize_block(
    coeffs: &[i32],
    n: usize,
    qp: i32,
    bit_depth: u8,
    scaling_list: Option<&[u8]>,
    out: &mut [i32],
) -> Result<()> {
    if !matches!(n, 4 | 8 | 16 | 32) {
        return Err(H265Error::InvalidDimensions(format!(
            "transform size must be 4, 8, 16, or 32 (got {n})"
        )));
    }
    let count = n * n;
    if coeffs.len() < count || out.len() < count {
        return Err(H265Error::InvalidDimensions(
            "coefficient buffer shorter than transform block".to_string(),
        ));
    }
    let log2_n = n.trailing_zeros() as i32;
    let bd_shift = i32::from(bit_depth) + log2_n - 5;
    let qp_clamped = qp.clamp(0, 51 + 6 * i32::from(bit_depth - 8));
    let qp_per = qp_clamped / 6;
    let qp_rem = (qp_clamped % 6) as usize;
    let level_scale = LEVEL_SCALE[qp_rem];

    for idx in 0..count {
        let m = scaling_list
            .and_then(|sl| sl.get(idx).copied())
            .map_or(16i64, i64::from);
        let scaled = if qp_per >= bd_shift {
            (i64::from(coeffs[idx]) * m * i64::from(level_scale)) << (qp_per - bd_shift)
        } else {
            (i64::from(coeffs[idx]) * m * i64::from(level_scale) + (1i64 << (bd_shift - qp_per - 1)))
                >> (bd_shift - qp_per)
        };
        out[idx] = scaled.clamp(-32768, 32767) as i32;
    }

    Ok(())
}

/// Applies ITU-T H.265 8.6.4 inverse transform (`4x4` DST-VII or `4x4..=32x32` DCT-II) to `dequant`.
pub fn inverse_transform_block(
    dequant: &[i32],
    n: usize,
    use_dst_4x4: bool,
    bit_depth: u8,
    residual_out: &mut [i32],
) -> Result<()> {
    if !matches!(n, 4 | 8 | 16 | 32) {
        return Err(H265Error::InvalidDimensions(format!(
            "inverse transform size must be 4, 8, 16, or 32 (got {n})"
        )));
    }
    if dequant.len() < n * n || residual_out.len() < n * n {
        return Err(H265Error::InvalidDimensions(
            "transform buffers smaller than N*N".to_string(),
        ));
    }
    if !matches!(bit_depth, 8 | 10 | 12) {
        return Err(H265Error::Unsupported(format!(
            "unsupported bit depth {bit_depth} for inverse transform"
        )));
    }

    let shift1 = 7i32;
    let shift2 = 20 - i32::from(bit_depth);
    let offset1 = 1i32 << (shift1 - 1);
    let offset2 = 1i32 << (shift2 - 1);

    let mut tmp = vec![0i32; n * n];

    // Stage 1: vertical 1-D inverse transform (columns)
    for x in 0..n {
        for y in 0..n {
            let mut sum = 0i64;
            for k in 0..n {
                let c = i64::from(dequant[k * n + x]);
                let basis = if n == 4 && use_dst_4x4 {
                    i64::from(DST_4X4[k][y])
                } else {
                    i64::from(dct_coeff(n, k, y))
                };
                sum += c * basis;
            }
            tmp[y * n + x] = ((sum + i64::from(offset1)) >> shift1).clamp(-32768, 32767) as i32;
        }
    }

    // Stage 2: horizontal 1-D inverse transform (rows)
    for y in 0..n {
        for x in 0..n {
            let mut sum = 0i64;
            for k in 0..n {
                let t = i64::from(tmp[y * n + k]);
                let basis = if n == 4 && use_dst_4x4 {
                    i64::from(DST_4X4[k][x])
                } else {
                    i64::from(dct_coeff(n, k, x))
                };
                sum += t * basis;
            }
            residual_out[y * n + x] = ((sum + i64::from(offset2)) >> shift2) as i32;
        }
    }

    Ok(())
}

/// Adds predicted samples and inverse-transformed residual with `[0..=(1<<bit_depth)-1]` clipping.
pub fn reconstruct_residual_block(
    pred: &[u16],
    residual: &[i32],
    bit_depth: u8,
    dst: &mut [u16],
) -> Result<()> {
    if pred.len() != residual.len() || dst.len() < pred.len() {
        return Err(H265Error::InvalidDimensions(
            "reconstruction slice sizes mismatch".to_string(),
        ));
    }
    let max_sample = (1i32 << bit_depth.clamp(8, 12)) - 1;
    for i in 0..pred.len() {
        dst[i] = (i32::from(pred[i]) + residual[i]).clamp(0, max_sample) as u16;
    }
    Ok(())
}

#[inline]
fn dct_coeff(n: usize, k: usize, j: usize) -> i32 {
    if k == 0 {
        return 64;
    }
    let step = 32 / n;
    let phase = (k * step * (2 * j + 1)) % 128;
    if phase <= 32 {
        DCT_COS_LUT[phase]
    } else if phase <= 64 {
        -DCT_COS_LUT[64 - phase]
    } else if phase <= 96 {
        -DCT_COS_LUT[phase - 64]
    } else {
        DCT_COS_LUT[128 - phase]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_impulse_produces_uniform_residual_across_all_sizes() {
        for n in [4usize, 8, 16, 32] {
            let mut dequant = vec![0i32; n * n];
            dequant[0] = 2048;
            let mut residual = vec![0i32; n * n];
            inverse_transform_block(&dequant, n, false, 8, &mut residual).unwrap();
            let first = residual[0];
            assert!(first > 0);
            assert!(residual.iter().all(|&v| v == first));
        }
    }

    #[test]
    fn pure_integer_dct_basis_matches_standard_4x4_8x8_and_orthogonality_bounds() {
        let expected_4x4 = [
            [64, 64, 64, 64],
            [83, 36, -36, -83],
            [64, -64, -64, 64],
            [36, -83, 83, -36],
        ];
        for (k, row) in expected_4x4.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                assert_eq!(dct_coeff(4, k, j), val);
            }
        }
        let expected_row1_8x8 = [89, 75, 50, 18, -18, -50, -75, -89];
        for (j, &val) in expected_row1_8x8.iter().enumerate() {
            assert_eq!(dct_coeff(8, 1, j), val);
        }

        // Verify 32x32 row norms sit within 0.3% of 32 * 64^2 = 131_072 with small cross-dots.
        for i in 0..32usize {
            let norm: i64 = (0..32).map(|j| i64::from(dct_coeff(32, i, j)).pow(2)).sum();
            assert!((130_500..=131_500).contains(&norm), "row {i} norm={norm}");
            for k in (i + 1)..32 {
                let dot: i64 = (0..32)
                    .map(|j| i64::from(dct_coeff(32, i, j)) * i64::from(dct_coeff(32, k, j)))
                    .sum();
                assert!(dot.abs() <= 400, "rows ({i}, {k}) dot={dot}");
            }
        }
    }

    #[test]
    fn dst_4x4_and_dequant_reconstruct_safely() {
        let mut coeffs = [0i32; 16];
        coeffs[0] = 10;
        let mut deq = [0i32; 16];
        let mut res = [0i32; 16];
        dequantize_block(&coeffs, 4, 22, 8, None, &mut deq).unwrap();
        inverse_transform_block(&deq, 4, true, 8, &mut res).unwrap();

        let pred = [100u16; 16];
        let mut recon = [0u16; 16];
        reconstruct_residual_block(&pred, &res, 8, &mut recon).unwrap();
        assert!(recon.iter().all(|&s| s <= 255));
    }
}
