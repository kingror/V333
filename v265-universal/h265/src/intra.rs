use crate::error::{H265Error, Result};

/// Intra prediction mode (`0..=34`) per ITU-T H.265 Section 8.4.4.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntraMode {
    /// Mode 0: Planar bilinear interpolation.
    Planar,
    /// Mode 1: DC flat average with optional 4..16 edge filtering.
    Dc,
    /// Modes `2..=34`: Directional angular prediction (`10` = Horizontal, `26` = Vertical).
    Angular(u8),
}

impl IntraMode {
    /// Converts a raw HEVC mode index (`0..=34`) into [`IntraMode`].
    pub fn from_u8(mode: u8) -> Result<Self> {
        match mode {
            0 => Ok(Self::Planar),
            1 => Ok(Self::Dc),
            2..=34 => Ok(Self::Angular(mode)),
            other => Err(H265Error::InvalidBitstream(format!(
                "invalid HEVC intra prediction mode {other}"
            ))),
        }
    }
}

/// Neighboring reconstructed reference samples surrounding an `N x N` intra TU.
///
/// Layout uses `1`-D slices of length `2 * n` (`top[0..2*n]`, `left[0..2*n]`) plus `top_left`.
#[derive(Debug, Clone)]
pub struct IntraNeighbours<'a> {
    /// Top-left corner sample `p[-1][-1]`.
    pub top_left: Option<u16>,
    /// Above reference samples `p[0..2*n][-1]`.
    pub top: &'a [Option<u16>],
    /// Left reference samples `p[-1][0..2*n]`.
    pub left: &'a [Option<u16>],
}

#[rustfmt::skip]
const INTRA_PRED_ANGLE: [i32; 33] = [
    32, 26, 21, 17, 13,  9,  5,  2,
     0, -2, -5, -9, -13, -17, -21, -26,
   -32, -26, -21, -17, -13, -9, -5, -2,
     0,  2,  5,  9, 13, 17, 21, 26, 32,
];

#[rustfmt::skip]
const INV_ANGLE: [i32; 15] = [
    -4096, -1638, -910, -630, -482, -390, -315, -256,
     -315,  -390, -482, -630, -910, -1638, -4096,
];

/// Performs ITU-T H.265 8.4.4.2 intra sample prediction into an `n * n` output buffer (`n` in `4, 8, 16, 32`).
pub fn predict_intra_block(
    mode: IntraMode,
    n: usize,
    bit_depth: u8,
    is_luma: bool,
    strong_intra_smoothing: bool,
    neighbours: &IntraNeighbours<'_>,
    dst: &mut [u16],
) -> Result<()> {
    if !matches!(n, 4 | 8 | 16 | 32) {
        return Err(H265Error::InvalidDimensions(format!(
            "intra prediction block size must be 4, 8, 16, or 32 (got {n})"
        )));
    }
    if !matches!(bit_depth, 8 | 10 | 12) {
        return Err(H265Error::Unsupported(format!(
            "unsupported bit depth {bit_depth} for intra prediction"
        )));
    }
    if neighbours.top.len() < 2 * n || neighbours.left.len() < 2 * n {
        return Err(H265Error::InvalidDimensions(
            "intra reference arrays must each hold at least 2*N samples".to_string(),
        ));
    }
    if dst.len() < n * n {
        return Err(H265Error::InvalidDimensions(
            "intra destination buffer smaller than N*N".to_string(),
        ));
    }

    let max_sample = (1u16 << bit_depth) - 1;
    let default_val = 1u16 << (bit_depth - 1);
    let (top_arr, left_arr) = unpack_top_left_arrays(
        n,
        default_val,
        bit_depth,
        is_luma,
        strong_intra_smoothing,
        mode,
        neighbours,
    );

    match mode {
        IntraMode::Planar => {
            let log2_n = n.trailing_zeros() as usize;
            let n_i32 = n as i32;
            for y in 0..n {
                for x in 0..n {
                    let top_r = i32::from(top_arr[n + 1]);
                    let bot_l = i32::from(left_arr[n + 1]);
                    let h_pred = (n_i32 - 1 - x as i32) * i32::from(left_arr[y + 1])
                        + (x as i32 + 1) * top_r;
                    let v_pred = (n_i32 - 1 - y as i32) * i32::from(top_arr[x + 1])
                        + (y as i32 + 1) * bot_l;
                    let val = (h_pred + v_pred + n_i32) >> (log2_n + 1);
                    dst[y * n + x] = (val.clamp(0, i32::from(max_sample))) as u16;
                }
            }
        }
        IntraMode::Dc => {
            let mut sum = 0u32;
            for i in 1..=n {
                sum += u32::from(top_arr[i]) + u32::from(left_arr[i]);
            }
            let log2_n = n.trailing_zeros();
            let dc_val = ((sum + (n as u32)) >> (log2_n + 1)).min(u32::from(max_sample)) as u16;

            for y in 0..n {
                for x in 0..n {
                    let sample = if is_luma && n < 32 {
                        if x == 0 && y == 0 {
                            (u32::from(left_arr[1]) + 2 * u32::from(dc_val) + u32::from(top_arr[1]) + 2) >> 2
                        } else if x == 0 {
                            (u32::from(left_arr[y + 1]) + 3 * u32::from(dc_val) + 2) >> 2
                        } else if y == 0 {
                            (u32::from(top_arr[x + 1]) + 3 * u32::from(dc_val) + 2) >> 2
                        } else {
                            u32::from(dc_val)
                        }
                    } else {
                        u32::from(dc_val)
                    };
                    dst[y * n + x] = sample.min(u32::from(max_sample)) as u16;
                }
            }
        }
        IntraMode::Angular(m) => {
            let angle = INTRA_PRED_ANGLE[usize::from(m - 2)];
            let is_ver = m >= 18;
            let main_ref = if is_ver { &top_arr } else { &left_arr };
            let side_ref = if is_ver { &left_arr } else { &top_arr };

            let mut ref_main = vec![0u16; 3 * n + 2];
            if angle < 0 {
                let inv = INV_ANGLE[usize::from(m - 11)];
                let start_idx = n; // maps ref[-1..=n] around offset n
                for x in 0..=n {
                    ref_main[start_idx + x] = main_ref[x];
                }
                let neg_limit = (n as i32 * angle) >> 5;
                let mut k = -1i32;
                while k >= neg_limit {
                    let side_idx = ((k * inv + 128) >> 8) as usize;
                    let idx = (start_idx as i32 + k) as usize;
                    ref_main[idx] = side_ref[side_idx.min(2 * n)];
                    k -= 1;
                }
                for y in 0..n {
                    for x in 0..n {
                        let (p_i, p_j) = if is_ver { (x, y) } else { (y, x) };
                        let i_idx = ((p_j as i32 + 1) * angle) >> 5;
                        let i_fact = ((p_j as i32 + 1) * angle) & 31;
                        let base = (start_idx as i32 + p_i as i32 + 1 + i_idx) as usize;
                        let val = if i_fact != 0 {
                            ((32 - i_fact) * i32::from(ref_main[base])
                                + i_fact * i32::from(ref_main[base + 1])
                                + 16)
                                >> 5
                        } else {
                            i32::from(ref_main[base])
                        };
                        dst[y * n + x] = val.clamp(0, i32::from(max_sample)) as u16;
                    }
                }
            } else {
                for y in 0..n {
                    for x in 0..n {
                        let (p_i, p_j) = if is_ver { (x, y) } else { (y, x) };
                        let i_idx = (((p_j + 1) as i32 * angle) >> 5) as usize;
                        let i_fact = ((p_j + 1) as i32 * angle) & 31;
                        let base = p_i + 1 + i_idx;
                        let val = if i_fact != 0 {
                            ((32 - i_fact) * i32::from(main_ref[base])
                                + i_fact * i32::from(main_ref[base + 1])
                                + 16)
                                >> 5
                        } else {
                            i32::from(main_ref[base])
                        };
                        let mut sample = val.clamp(0, i32::from(max_sample));
                        if is_luma && n < 32 && p_i == 0 && (m == 26 || m == 10) {
                            let edge = i32::from(main_ref[1])
                                + ((i32::from(side_ref[p_j + 1]) - i32::from(side_ref[0])) >> 1);
                            sample = edge.clamp(0, i32::from(max_sample));
                        }
                        dst[y * n + x] = sample as u16;
                    }
                }
            }
        }
    }

    Ok(())
}

fn build_substituted_refs(n: usize, default_val: u16, neighbours: &IntraNeighbours<'_>) -> Vec<u16> {
    let total = 4 * n + 1;
    let mut ring = vec![None; total];
    // Scan order: left[2n-1 .. 0], top_left, top[0 .. 2n-1]
    for i in 0..2 * n {
        ring[2 * n - 1 - i] = neighbours.left[i];
    }
    ring[2 * n] = neighbours.top_left;
    for i in 0..2 * n {
        ring[2 * n + 1 + i] = neighbours.top[i];
    }

    let first_avail = ring.iter().flatten().copied().next();
    let mut out = vec![default_val; total];
    if let Some(first) = first_avail {
        let mut last = first;
        for (idx, item) in ring.iter().enumerate() {
            if let Some(v) = item {
                last = *v;
            }
            out[idx] = last;
        }
    }
    out
}

fn apply_reference_filtering(
    n: usize,
    bit_depth: u8,
    strong_intra_smoothing: bool,
    ring: &mut [u16],
) {
    let tl = ring[2 * n];
    let top_end = ring[4 * n];
    let bot_end = ring[0];
    let top_mid = ring[3 * n];
    let left_mid = ring[n];
    let threshold = 1i32 << (bit_depth.saturating_sub(5));

    let strong_ok = strong_intra_smoothing
        && n == 32
        && (i32::from(bot_end) + i32::from(tl) - 2 * i32::from(left_mid)).abs() < threshold
        && (i32::from(tl) + i32::from(top_end) - 2 * i32::from(top_mid)).abs() < threshold;

    let orig = ring.to_vec();
    if strong_ok {
        let n_i32 = 2 * n as i32;
        for i in 1..2 * n {
            let i_i32 = i as i32;
            ring[2 * n - i] = (((n_i32 - i_i32) * i32::from(orig[2 * n])
                + i_i32 * i32::from(orig[0])
                + 32)
                >> 6) as u16;
            ring[2 * n + i] = (((n_i32 - i_i32) * i32::from(orig[2 * n])
                + i_i32 * i32::from(orig[4 * n])
                + 32)
                >> 6) as u16;
        }
    } else {
        for idx in 1..4 * n {
            ring[idx] = ((u32::from(orig[idx - 1])
                + 2 * u32::from(orig[idx])
                + u32::from(orig[idx + 1])
                + 2)
                >> 2) as u16;
        }
    }
}

fn unpack_top_left_arrays(
    n: usize,
    default_val: u16,
    bit_depth: u8,
    is_luma: bool,
    strong_intra_smoothing: bool,
    mode: IntraMode,
    neighbours: &IntraNeighbours<'_>,
) -> (Vec<u16>, Vec<u16>) {
    let mut ring = build_substituted_refs(n, default_val, neighbours);
    let filter_mode = match mode {
        IntraMode::Planar => n >= 8,
        IntraMode::Dc => false,
        IntraMode::Angular(m) => {
            let dist_ver = (i32::from(m) - 26).abs();
            let dist_hor = (i32::from(m) - 10).abs();
            let min_dist = dist_ver.min(dist_hor);
            match n {
                8 => min_dist > 7,
                16 => min_dist > 1,
                32 => min_dist > 0,
                _ => false,
            }
        }
    };
    if is_luma && filter_mode {
        apply_reference_filtering(n, bit_depth, strong_intra_smoothing, &mut ring);
    }

    let mut top = vec![0u16; 2 * n + 1];
    let mut left = vec![0u16; 2 * n + 1];
    top[0] = ring[2 * n];
    left[0] = ring[2 * n];
    for i in 1..=2 * n {
        top[i] = ring[2 * n + i];
        left[i] = ring[2 * n - i];
    }
    (top, left)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_dc_vertical_and_planar_4x4() {
        let top = [Some(100u16); 8];
        let left = [Some(100u16); 8];
        let nb = IntraNeighbours {
            top_left: Some(100),
            top: &top,
            left: &left,
        };
        let mut dst = [0u16; 16];

        predict_intra_block(IntraMode::Dc, 4, 8, false, false, &nb, &mut dst).unwrap();
        assert!(dst.iter().all(|&v| v == 100));

        predict_intra_block(IntraMode::Planar, 4, 8, false, false, &nb, &mut dst).unwrap();
        assert!(dst.iter().all(|&v| v == 100));

        let ramp_top = [
            Some(10), Some(20), Some(30), Some(40), Some(50), Some(60), Some(70), Some(80),
        ];
        let nb_ramp = IntraNeighbours {
            top_left: Some(10),
            top: &ramp_top,
            left: &left,
        };
        predict_intra_block(
            IntraMode::Angular(26),
            4,
            8,
            false,
            false,
            &nb_ramp,
            &mut dst,
        )
        .unwrap();
        assert_eq!(&dst[0..4], &[10, 20, 30, 40]);
        assert_eq!(&dst[12..16], &[10, 20, 30, 40]);
    }

    #[test]
    fn substitutes_missing_reference_samples_to_mid_gray() {
        let none = [None; 8];
        let nb = IntraNeighbours {
            top_left: None,
            top: &none,
            left: &none,
        };
        let mut dst = [0u16; 16];
        predict_intra_block(IntraMode::Dc, 4, 8, true, false, &nb, &mut dst).unwrap();
        assert!(dst.iter().all(|&v| v == 128));
    }
}
