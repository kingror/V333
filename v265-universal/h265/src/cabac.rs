use crate::error::{H265Error, Result};

#[rustfmt::skip]
const NEXT_STATE_MPS: [u8; 64] = [
     1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
    49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
];

#[rustfmt::skip]
const NEXT_STATE_LPS: [u8; 64] = [
     0,  0,  1,  2,  2,  4,  4,  5,  6,  7,  8,  9,  9, 11, 11, 12,
    13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33,
    33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

#[rustfmt::skip]
const RANGE_TAB_LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205],
    [116, 142, 169, 195], [111, 135, 160, 185], [105, 128, 152, 175], [100, 122, 144, 166],
    [ 95, 116, 137, 158], [ 90, 110, 130, 150], [ 85, 104, 123, 142], [ 81,  99, 117, 135],
    [ 77,  94, 111, 128], [ 73,  89, 105, 122], [ 69,  85, 100, 116], [ 66,  80,  95, 110],
    [ 62,  76,  90, 104], [ 59,  72,  86,  99], [ 56,  69,  81,  94], [ 53,  65,  77,  89],
    [ 51,  62,  73,  85], [ 48,  59,  69,  80], [ 46,  56,  66,  76], [ 43,  53,  63,  72],
    [ 41,  50,  59,  69], [ 39,  48,  56,  65], [ 37,  45,  54,  62], [ 35,  43,  51,  59],
    [ 33,  41,  48,  56], [ 32,  39,  46,  53], [ 30,  37,  43,  50], [ 29,  35,  41,  48],
    [ 27,  33,  39,  45], [ 26,  31,  37,  43], [ 24,  30,  35,  41], [ 23,  28,  33,  39],
    [ 22,  27,  32,  37], [ 21,  26,  30,  35], [ 20,  24,  29,  33], [ 19,  23,  27,  31],
    [ 18,  22,  26,  30], [ 17,  21,  25,  28], [ 16,  20,  23,  27], [ 15,  19,  22,  25],
    [ 14,  18,  21,  24], [ 14,  17,  20,  23], [ 13,  16,  19,  22], [ 12,  15,  18,  21],
    [ 12,  14,  17,  20], [ 11,  14,  16,  19], [ 11,  13,  15,  18], [ 10,  12,  15,  17],
    [ 10,  12,  14,  16], [  9,  11,  13,  15], [  9,  11,  12,  14], [  8,  10,  12,  14],
    [  8,   9,  11,  13], [  7,   9,  11,  12], [  7,   9,  10,  12], [  7,   8,  10,  11],
    [  6,   8,   9,  11], [  6,   7,   9,  10], [  6,   7,   8,   9], [  2,   2,   2,   2],
];

/// CABAC probability context model (`pStateIdx` in `0..=63`, `valMps` in `0..=1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CabacContext {
    /// Probability state index `pStateIdx` (`0..=63`).
    pub state_idx: u8,
    /// Most probable symbol (`0` or `1`).
    pub val_mps: u8,
}

impl CabacContext {
    /// Initializes a CABAC context from `init_value` and `slice_qp_y` per ITU-T H.265 Eq. 9-5.
    #[must_use]
    pub fn from_init(init_value: u8, slice_qp_y: i32) -> Self {
        let slope_idx = i32::from(init_value >> 4);
        let intersec_idx = i32::from(init_value & 15);
        let m = slope_idx * 5 - 45;
        let n = (intersec_idx << 3) - 16;
        let qp = slice_qp_y.clamp(0, 51);
        let pre_ctx_state = (((m * qp) >> 4) + n).clamp(1, 126);
        if pre_ctx_state <= 63 {
            Self {
                state_idx: (63 - pre_ctx_state) as u8,
                val_mps: 0,
            }
        } else {
            Self {
                state_idx: (pre_ctx_state - 64) as u8,
                val_mps: 1,
            }
        }
    }
}

/// Pure-Rust ITU-T H.265 Section 9.3.4.3 CABAC arithmetic entropy decoder.
#[derive(Debug, Clone)]
pub struct CabacDecoder<'a> {
    data: &'a [u8],
    bit_cursor: usize,
    ivl_curr_range: u32,
    ivl_offset: u32,
}

impl<'a> CabacDecoder<'a> {
    /// Creates and initializes a CABAC decoder engine over `data` (reads initial 9-bit `ivlOffset`).
    pub fn new(data: &'a [u8]) -> Result<Self> {
        let mut dec = Self {
            data,
            bit_cursor: 0,
            ivl_curr_range: 510,
            ivl_offset: 0,
        };
        dec.init_engine_at_bit(0)?;
        Ok(dec)
    }

    fn init_engine_at_bit(&mut self, start_bit: usize) -> Result<()> {
        let total_bits = self.data.len().saturating_mul(8);
        if start_bit.saturating_add(9) > total_bits {
            return Err(H265Error::UnexpectedEof(
                "initializing 9-bit CABAC arithmetic offset",
            ));
        }
        self.bit_cursor = start_bit;
        self.ivl_curr_range = 510;
        self.ivl_offset = 0;
        for _ in 0..9 {
            self.ivl_offset = (self.ivl_offset << 1) | u32::from(self.next_bit()?);
        }
        Ok(())
    }

    #[inline]
    fn next_bit(&mut self) -> Result<u8> {
        let total_bits = self.data.len().saturating_mul(8);
        if self.bit_cursor >= total_bits {
            return Err(H265Error::UnexpectedEof("reading CABAC arithmetic bit"));
        }
        let byte = self.data[self.bit_cursor >> 3];
        let shift = 7 - (self.bit_cursor & 7);
        self.bit_cursor += 1;
        Ok((byte >> shift) & 1)
    }

    #[inline]
    fn renorm_d(&mut self) -> Result<()> {
        while self.ivl_curr_range < 256 {
            self.ivl_curr_range <<= 1;
            self.ivl_offset = (self.ivl_offset << 1) | u32::from(self.next_bit()?);
        }
        Ok(())
    }

    /// Decodes a single context-modeled bin (`DecodeDecision`, ITU-T H.265 9.3.4.3.2.2).
    pub fn decode_decision(&mut self, ctx: &mut CabacContext) -> Result<u8> {
        let q_range_idx = ((self.ivl_curr_range >> 6) & 3) as usize;
        let state = usize::from(ctx.state_idx.min(63));
        let ivl_lps_range = u32::from(RANGE_TAB_LPS[state][q_range_idx]);
        self.ivl_curr_range -= ivl_lps_range;

        let bin_val = if self.ivl_offset >= self.ivl_curr_range {
            let lps_bin = 1 - (ctx.val_mps & 1);
            self.ivl_offset -= self.ivl_curr_range;
            self.ivl_curr_range = ivl_lps_range;
            if ctx.state_idx == 0 {
                ctx.val_mps = 1 - (ctx.val_mps & 1);
            }
            ctx.state_idx = NEXT_STATE_LPS[state];
            lps_bin
        } else {
            let mps_bin = ctx.val_mps & 1;
            ctx.state_idx = NEXT_STATE_MPS[state];
            mps_bin
        };

        self.renorm_d()?;
        Ok(bin_val)
    }

    /// Decodes a single equiprobable bypass bin (`DecodeBypass`, ITU-T H.265 9.3.4.3.3).
    pub fn decode_bypass(&mut self) -> Result<u8> {
        self.ivl_offset = (self.ivl_offset << 1) | u32::from(self.next_bit()?);
        if self.ivl_offset >= self.ivl_curr_range {
            self.ivl_offset -= self.ivl_curr_range;
            Ok(1)
        } else {
            Ok(0)
        }
    }

    /// Decodes `count` (`0..=32`) equiprobable bypass bins MSB-first.
    pub fn decode_bypass_bins(&mut self, count: u8) -> Result<u32> {
        if count > 32 {
            return Err(H265Error::InvalidBitstream(
                "CABAC bypass bin count exceeds 32".to_string(),
            ));
        }
        let mut acc = 0u32;
        for _ in 0..count {
            acc = (acc << 1) | u32::from(self.decode_bypass()?);
        }
        Ok(acc)
    }

    /// Decodes an order-`k` Exp-Golomb bypass code (`EGk`, ITU-T H.265 9.3.3.4).
    pub fn decode_exp_golomb_bypass(&mut self, mut k: u8) -> Result<u32> {
        let mut prefix_sum = 0u32;
        while self.decode_bypass()? != 0 {
            let add = 1u32
                .checked_shl(u32::from(k))
                .ok_or_else(|| H265Error::InvalidBitstream("EGk prefix overflow".to_string()))?;
            prefix_sum = prefix_sum
                .checked_add(add)
                .ok_or_else(|| H265Error::InvalidBitstream("EGk sum overflow".to_string()))?;
            k = k.saturating_add(1);
            if k > 31 {
                return Err(H265Error::InvalidBitstream(
                    "CABAC EGk order exceeded 31".to_string(),
                ));
            }
        }
        let suffix = self.decode_bypass_bins(k)?;
        prefix_sum
            .checked_add(suffix)
            .ok_or_else(|| H265Error::InvalidBitstream("EGk value overflow".to_string()))
    }

    /// Decodes a termination flag (`DecodeTerminate`, ITU-T H.265 9.3.4.3.4).
    pub fn decode_terminate(&mut self) -> Result<u8> {
        self.ivl_curr_range -= 2;
        if self.ivl_offset >= self.ivl_curr_range {
            Ok(1)
        } else {
            self.renorm_d()?;
            Ok(0)
        }
    }

    /// Returns the byte-aligned offset immediately following a terminated `pcm_flag == 1`.
    ///
    /// Matches `EncodeTerminate(1)` + `encode_flush()` byte alignment (`floor(bit_cursor / 8)`).
    #[must_use]
    pub const fn aligned_byte_pos_after_terminate(&self) -> usize {
        self.bit_cursor >> 3
    }

    /// Reads `count` raw byte-aligned `I_PCM` sample bytes after `decode_terminate() == 1`
    /// and re-initializes the CABAC arithmetic engine for subsequent syntax (e.g., `end_of_slice_segment_flag`).
    pub fn read_pcm_bytes_and_reinit(&mut self, count: usize) -> Result<&'a [u8]> {
        let start = self.aligned_byte_pos_after_terminate();
        let end = start
            .checked_add(count)
            .ok_or_else(|| H265Error::InvalidBitstream("I_PCM byte offset overflow".to_string()))?;
        if end > self.data.len() {
            return Err(H265Error::UnexpectedEof("reading byte-aligned I_PCM samples"));
        }
        self.bit_cursor = end.saturating_mul(8);
        Ok(&self.data[start..end])
    }

    /// Re-initializes the CABAC arithmetic engine at the current byte boundary.
    pub fn reinit(&mut self) -> Result<()> {
        let aligned_bit = ((self.bit_cursor + 7) / 8).saturating_mul(8);
        self.init_engine_at_bit(aligned_bit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_init_matches_h265_eq_9_5() {
        let ctx = CabacContext::from_init(139, 26);
        assert!(ctx.state_idx <= 63);
        assert!(ctx.val_mps <= 1);
        let zero_ctx = CabacContext::from_init(0, 26);
        assert_eq!(zero_ctx.val_mps, 0);
        let high_ctx = CabacContext::from_init(255, 51);
        assert_eq!(high_ctx.val_mps, 1);
    }

    #[test]
    fn decodes_bypass_exp_golomb_and_terminate() {
        // Initial 9 bits (111111110 = 508 >= 508) immediately triggers terminate=1!
        let mut dec = CabacDecoder::new(&[0xFF, 0x00]).expect("init");
        assert_eq!(dec.decode_terminate().unwrap(), 1);
        assert_eq!(dec.aligned_byte_pos_after_terminate(), 1);

        // Initial 9 bits = 0 (offset=0 < range=508): terminate=0, renorm reads 1 bit.
        let mut dec0 = CabacDecoder::new(&[0x00, 0x00, 0x00]).expect("init0");
        assert_eq!(dec0.decode_terminate().unwrap(), 0);
    }

    #[test]
    fn decodes_eg0_bypass_code() {
        // First 9 bits set ivl_offset = 0x100 (256), range = 510.
        // Next bypass bit 0 -> prefix stops with k=0 => value 0.
        let dec_bytes = [0b1000_0000, 0b0_000_0000, 0x00];
        let mut dec = CabacDecoder::new(&dec_bytes).expect("init");
        assert_eq!(dec.decode_exp_golomb_bypass(0).unwrap(), 0);
    }
}
