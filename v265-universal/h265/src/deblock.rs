use crate::error::{H265Error, Result};

/// Deblocking boundary strength (`bS`) per ITU-T H.265 Section 8.7.2.4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum BoundaryStrength {
    /// No deblocking filter applied (`bS = 0`).
    None = 0,
    /// Inter edge with differing MV/ref or non-zero residual (`bS = 1`).
    Weak = 1,
    /// Intra block edge (`bS = 2`).
    Strong = 2,
}

#[rustfmt::skip]
const BETA_TABLE: [i32; 52] = [
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  6,  7,  8,  9,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 20,
    22, 24, 26, 28, 30, 32, 34, 36, 38, 40,
    42, 44, 46, 48, 50, 52, 54, 56, 58, 60,
    62, 64,
];

#[rustfmt::skip]
const TC_TABLE: [i32; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 2, 2, 2,
    2, 3, 3, 3, 3, 4, 4, 4, 5, 5,
    6, 6, 7, 8, 9, 10, 11, 13, 14, 16,
    18, 20, 22, 24,
];

/// Computes boundary strength `bS` for an adjacent PU/TU edge (`0`, `1`, or `2`).
#[must_use]
pub fn compute_boundary_strength(
    p_is_intra: bool,
    q_is_intra: bool,
    has_non_zero_coeff: bool,
    mv_or_ref_diff: bool,
) -> BoundaryStrength {
    if p_is_intra || q_is_intra {
        BoundaryStrength::Strong
    } else if has_non_zero_coeff || mv_or_ref_diff {
        BoundaryStrength::Weak
    } else {
        BoundaryStrength::None
    }
}

/// Applies ITU-T H.265 8.7.2.5.7 deblocking to 4 lines across a vertical or horizontal luma edge.
///
/// Each line provides 4 pixels on P-side (`[p3, p2, p1, p0]`) and 4 on Q-side (`[q0, q1, q2, q3]`).
pub fn deblock_luma_edge_4lines(
    lines: &mut [[u16; 8]; 4],
    bs: BoundaryStrength,
    qp_avg: i32,
    beta_offset_div2: i32,
    tc_offset_div2: i32,
    bit_depth: u8,
) -> Result<()> {
    if !matches!(bit_depth, 8 | 10 | 12) {
        return Err(H265Error::Unsupported(format!(
            "unsupported bit depth {bit_depth} in deblocking filter"
        )));
    }
    if bs == BoundaryStrength::None {
        return Ok(());
    }

    let max_sample = (1i32 << bit_depth) - 1;
    let shift_bd = i32::from(bit_depth - 8);
    let q_beta = (qp_avg + (beta_offset_div2 << 1)).clamp(0, 51) as usize;
    let q_tc = (qp_avg + 2 * i32::from(bs == BoundaryStrength::Strong) + (tc_offset_div2 << 1))
        .clamp(0, 53) as usize;

    let beta = BETA_TABLE[q_beta] << shift_bd;
    let tc = TC_TABLE[q_tc] << shift_bd;
    if tc <= 0 {
        return Ok(());
    }

    let dp0 = (i32::from(lines[0][1]) - 2 * i32::from(lines[0][2]) + i32::from(lines[0][3])).abs();
    let dq0 = (i32::from(lines[0][6]) - 2 * i32::from(lines[0][5]) + i32::from(lines[0][4])).abs();
    let dp3 = (i32::from(lines[3][1]) - 2 * i32::from(lines[3][2]) + i32::from(lines[3][3])).abs();
    let dq3 = (i32::from(lines[3][6]) - 2 * i32::from(lines[3][5]) + i32::from(lines[3][4])).abs();

    let d = dp0 + dq0 + dp3 + dq3;
    if d >= beta {
        return Ok(());
    }

    let strong_filter = d < (beta >> 2)
        && ((i32::from(lines[0][0]) - i32::from(lines[0][3])).abs()
            + (i32::from(lines[0][7]) - i32::from(lines[0][4])).abs())
            < (beta >> 3)
        && ((i32::from(lines[3][0]) - i32::from(lines[3][3])).abs()
            + (i32::from(lines[3][7]) - i32::from(lines[3][4])).abs())
            < (beta >> 3)
        && (i32::from(lines[0][3]) - i32::from(lines[0][4])).abs() < ((5 * tc + 1) >> 1)
        && (i32::from(lines[3][3]) - i32::from(lines[3][4])).abs() < ((5 * tc + 1) >> 1);

    for line in lines.iter_mut() {
        let [p3, p2, p1, p0, q0, q1, q2, q3] = line.map(i32::from);
        if strong_filter {
            let tc2 = tc << 1;
            line[1] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3)
                .clamp(p2 - tc2, p2 + tc2)
                .clamp(0, max_sample) as u16;
            line[2] = ((p2 + p1 + p0 + q0 + 2) >> 2)
                .clamp(p1 - tc2, p1 + tc2)
                .clamp(0, max_sample) as u16;
            line[3] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3)
                .clamp(p0 - tc2, p0 + tc2)
                .clamp(0, max_sample) as u16;
            line[4] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3)
                .clamp(q0 - tc2, q0 + tc2)
                .clamp(0, max_sample) as u16;
            line[5] = ((p0 + q0 + q1 + q2 + 2) >> 2)
                .clamp(q1 - tc2, q1 + tc2)
                .clamp(0, max_sample) as u16;
            line[6] = ((p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3)
                .clamp(q2 - tc2, q2 + tc2)
                .clamp(0, max_sample) as u16;
        } else {
            let delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
            if delta.abs() < 10 * tc {
                let d0 = delta.clamp(-tc, tc);
                line[3] = (p0 + d0).clamp(0, max_sample) as u16;
                line[4] = (q0 - d0).clamp(0, max_sample) as u16;
                if (dp0 + dp3) < (beta + (beta >> 1)) >> 3 {
                    let dp = ((((p2 + p0 + 1) >> 1) - p1 + d0) >> 1).clamp(-(tc >> 1), tc >> 1);
                    line[2] = (p1 + dp).clamp(0, max_sample) as u16;
                }
                if (dq0 + dq3) < (beta + (beta >> 1)) >> 3 {
                    let dq = ((((q2 + q0 + 1) >> 1) - q1 - d0) >> 1).clamp(-(tc >> 1), tc >> 1);
                    line[5] = (q1 + dq).clamp(0, max_sample) as u16;
                }
            }
        }
    }

    Ok(())
}

/// Applies ITU-T H.265 8.7.2.5.8 chroma deblocking filter when `bS == BoundaryStrength::Strong`.
pub fn deblock_chroma_edge(
    line: &mut [u16; 4],
    bs: BoundaryStrength,
    qp_c: i32,
    tc_offset_div2: i32,
    bit_depth: u8,
) -> Result<()> {
    if !matches!(bit_depth, 8 | 10 | 12) {
        return Err(H265Error::Unsupported(format!(
            "unsupported bit depth {bit_depth} in chroma deblocking"
        )));
    }
    if bs != BoundaryStrength::Strong {
        return Ok(());
    }
    let max_sample = (1i32 << bit_depth) - 1;
    let q_tc = (qp_c + 2 + (tc_offset_div2 << 1)).clamp(0, 53) as usize;
    let tc = TC_TABLE[q_tc] << i32::from(bit_depth - 8);
    if tc <= 0 {
        return Ok(());
    }
    let [p1, p0, q0, q1] = line.map(i32::from);
    let delta = (((((q0 - p0) << 2) + p1 - q1 + 4) >> 3)).clamp(-tc, tc);
    line[1] = (p0 + delta).clamp(0, max_sample) as u16;
    line[2] = (q0 - delta).clamp(0, max_sample) as u16;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooths_blocking_step_without_exceeding_bounds() {
        let mut lines = [[100, 100, 100, 100, 112, 112, 112, 112]; 4];
        deblock_luma_edge_4lines(&mut lines, BoundaryStrength::Strong, 36, 0, 0, 8).unwrap();
        // Boundary p0 (idx 3) and q0 (idx 4) should move toward each other.
        assert!(lines[0][3] > 100);
        assert!(lines[0][4] < 112);
    }

    #[test]
    fn chroma_edge_skips_weak_bs_and_filters_strong_bs() {
        let mut line = [90, 90, 106, 106];
        deblock_chroma_edge(&mut line, BoundaryStrength::Weak, 36, 0, 8).unwrap();
        assert_eq!(line, [90, 90, 106, 106]);

        deblock_chroma_edge(&mut line, BoundaryStrength::Strong, 36, 0, 8).unwrap();
        assert!(line[1] > 90 && line[2] < 106);
    }
}
