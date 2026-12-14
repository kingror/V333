/// MSB-first RBSP bit writer supporting unsigned/signed Exp-Golomb and byte alignment.
#[derive(Debug, Default, Clone)]
pub struct BitWriter {
    bytes: Vec<u8>,
    current_byte: u8,
    bits_in_current: u8,
}

impl BitWriter {
    /// Creates an empty bit writer with pre-allocated capacity.
    #[must_use]
    pub fn with_capacity(byte_capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(byte_capacity),
            current_byte: 0,
            bits_in_current: 0,
        }
    }

    /// Writes a single bit (`0` or `1`).
    pub fn write_bit(&mut self, bit: u8) {
        self.current_byte = (self.current_byte << 1) | (bit & 1);
        self.bits_in_current += 1;
        if self.bits_in_current == 8 {
            self.bytes.push(self.current_byte);
            self.current_byte = 0;
            self.bits_in_current = 0;
        }
    }

    /// Writes the lowest `count` bits of `value` MSB-first (`count <= 32`).
    pub fn write_bits(&mut self, value: u32, count: u8) {
        for shift in (0..count).rev() {
            let bit = ((value >> shift) & 1) as u8;
            self.write_bit(bit);
        }
    }

    /// Writes a boolean flag (`1` or `0`).
    pub fn write_flag(&mut self, flag: bool) {
        self.write_bit(u8::from(flag));
    }

    /// Writes an unsigned Exp-Golomb code `ue(v)`.
    pub fn write_ue(&mut self, value: u32) {
        let code_num = u64::from(value) + 1;
        let bit_len = 64 - code_num.leading_zeros();
        let leading_zeros = bit_len - 1;
        for _ in 0..leading_zeros {
            self.write_bit(0);
        }
        for shift in (0..bit_len).rev() {
            self.write_bit(((code_num >> shift) & 1) as u8);
        }
    }

    /// Writes a signed Exp-Golomb code `se(v)`.
    pub fn write_se(&mut self, value: i32) {
        let code_num: u32 = if value <= 0 {
            value.unsigned_abs().saturating_mul(2)
        } else {
            value
                .unsigned_abs()
                .saturating_mul(2)
                .saturating_sub(1)
        };
        self.write_ue(code_num);
    }

    /// Returns true if the writer currently sits on an exact byte boundary.
    #[must_use]
    pub const fn is_byte_aligned(&self) -> bool {
        self.bits_in_current == 0
    }

    /// Writes `rbsp_trailing_bits()` (`1` stop bit followed by `0`s to byte alignment).
    pub fn write_rbsp_trailing_bits(&mut self) {
        self.write_bit(1);
        self.byte_align_zero();
    }

    /// Pads with zero bits until byte-aligned (`byte_alignment` after `pcm_alignment_zero_bit`).
    pub fn byte_align_zero(&mut self) {
        while self.bits_in_current != 0 {
            self.write_bit(0);
        }
    }

    /// Writes a complete byte slice directly when byte-aligned (pads with zeros first if unaligned).
    pub fn write_aligned_bytes(&mut self, data: &[u8]) {
        self.byte_align_zero();
        self.bytes.extend_from_slice(data);
    }

    /// Consumes the writer and returns finalized RBSP bytes (byte-aligned with 0 padding).
    #[must_use]
    pub fn into_bytes(mut self) -> Vec<u8> {
        self.byte_align_zero();
        self.bytes
    }
}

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

/// Context state (`pStateIdx` in `0..=63`, `valMps` in `0..=1`) initialized per H.265 9.3.2.2.
#[derive(Debug, Clone, Copy)]
pub struct CabacContext {
    /// Probability state index `pStateIdx` (`0..=63`).
    pub state_idx: u8,
    /// Most probable symbol (`0` or `1`).
    pub val_mps: u8,
}

impl CabacContext {
    /// Initializes a CABAC context from `init_value` and `slice_qp_y` (ITU-T H.265 Eq. 9-5).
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

/// Compliant HEVC CABAC arithmetic encoder engine (ITU-T H.265 Section 9.3.4.3).
#[derive(Debug, Clone)]
pub struct CabacEncoder {
    ivl_low: u32,
    ivl_curr_range: u32,
    bits_outstanding: u32,
    first_bit_flag: bool,
}

impl Default for CabacEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl CabacEncoder {
    /// Creates an initialized CABAC arithmetic engine (`ivlLow = 0`, `ivlCurrRange = 510`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ivl_low: 0,
            ivl_curr_range: 510,
            bits_outstanding: 0,
            first_bit_flag: true,
        }
    }

    /// Re-initializes the arithmetic coder state (e.g., immediately after `pcm_sample()`).
    pub fn reinit_engine(&mut self) {
        self.ivl_low = 0;
        self.ivl_curr_range = 510;
        self.bits_outstanding = 0;
        self.first_bit_flag = true;
    }

    /// Encodes a single context-coded bin (`EncodeDecision`, ITU-T H.265 9.3.4.3.2).
    pub fn encode_decision(&mut self, bin_val: u8, ctx: &mut CabacContext, writer: &mut BitWriter) {
        let q_range_idx = ((self.ivl_curr_range >> 6) & 3) as usize;
        let lps = u32::from(RANGE_TAB_LPS[usize::from(ctx.state_idx)][q_range_idx]);
        self.ivl_curr_range -= lps;

        if bin_val != ctx.val_mps {
            self.ivl_low += self.ivl_curr_range;
            self.ivl_curr_range = lps;
            if ctx.state_idx == 0 {
                ctx.val_mps = 1 - ctx.val_mps;
            }
            ctx.state_idx = NEXT_STATE_LPS[usize::from(ctx.state_idx)];
        } else {
            ctx.state_idx = NEXT_STATE_MPS[usize::from(ctx.state_idx)];
        }

        self.renorm_e(writer);
    }

    /// Encodes a termination bin (`EncodeTerminate`, ITU-T H.265 9.3.4.3.5).
    /// When `bin_val == 1`, immediately calls `encode_flush` to finalize & byte-align.
    pub fn encode_terminate(&mut self, bin_val: u8, writer: &mut BitWriter) {
        self.ivl_curr_range -= 2;
        if (bin_val & 1) != 0 {
            self.ivl_low += self.ivl_curr_range;
            self.ivl_curr_range = 2;
            self.renorm_e(writer);
            self.encode_flush(writer);
        } else {
            self.renorm_e(writer);
        }
    }

    fn renorm_e(&mut self, writer: &mut BitWriter) {
        while self.ivl_curr_range < 256 {
            if self.ivl_low < 256 {
                self.put_bit(0, writer);
            } else if self.ivl_low >= 512 {
                self.ivl_low -= 512;
                self.put_bit(1, writer);
            } else {
                self.ivl_low -= 256;
                self.bits_outstanding += 1;
            }
            self.ivl_curr_range <<= 1;
            self.ivl_low <<= 1;
        }
    }

    fn put_bit(&mut self, b: u8, writer: &mut BitWriter) {
        if self.first_bit_flag {
            self.first_bit_flag = false;
        } else {
            writer.write_bit(b);
        }
        while self.bits_outstanding > 0 {
            writer.write_bit(1 - (b & 1));
            self.bits_outstanding -= 1;
        }
    }

    fn encode_flush(&mut self, writer: &mut BitWriter) {
        let bit9 = ((self.ivl_low >> 9) & 1) as u8;
        let bit8 = ((self.ivl_low >> 8) & 1) as u8;
        self.put_bit(bit9, writer);
        writer.write_bit(bit8);
        writer.write_bit(1);
        writer.byte_align_zero();
    }
}
