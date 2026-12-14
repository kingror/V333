use crate::error::{H265Error, Result};

/// Unified MSB-first RBSP bit reader supporting unsigned/signed Exp-Golomb and byte-aligned reads.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    bit_offset: usize,
}

impl<'a> BitReader<'a> {
    /// Creates a bit reader positioned at bit `0` of `data`.
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_offset: 0,
        }
    }

    /// Returns the current cursor position in bits from the start of the slice.
    #[must_use]
    pub const fn bit_offset(&self) -> usize {
        self.bit_offset
    }

    /// Returns how many unread bits remain in the underlying slice.
    #[must_use]
    pub const fn bits_remaining(&self) -> usize {
        self.data
            .len()
            .saturating_mul(8)
            .saturating_sub(self.bit_offset)
    }

    /// Returns true if the reader currently sits on an exact byte boundary.
    #[must_use]
    pub const fn is_byte_aligned(&self) -> bool {
        (self.bit_offset & 7) == 0
    }

    /// Reads a single bit (`0` or `1`).
    pub fn read_bit(&mut self) -> Result<u8> {
        let total_bits = self.data.len().saturating_mul(8);
        if self.bit_offset >= total_bits {
            return Err(H265Error::UnexpectedEof("reading bit from RBSP"));
        }
        let byte_idx = self.bit_offset >> 3;
        let bit_in_byte = 7 - (self.bit_offset & 7);
        self.bit_offset += 1;
        Ok((self.data[byte_idx] >> bit_in_byte) & 0x01)
    }

    /// Reads a single boolean flag (`u(1)`).
    pub fn read_flag(&mut self) -> Result<bool> {
        Ok(self.read_bit()? != 0)
    }

    /// Reads `count` (`0..=32`) bits MSB-first into a `u32`.
    pub fn read_bits(&mut self, count: u8) -> Result<u32> {
        if count > 32 {
            return Err(H265Error::InvalidBitstream(
                "cannot read more than 32 bits into u32".to_string(),
            ));
        }
        let mut acc = 0u32;
        for _ in 0..count {
            acc = (acc << 1) | u32::from(self.read_bit()?);
        }
        Ok(acc)
    }

    /// Advances the cursor by `count` bits without decoding their values.
    pub fn skip_bits(&mut self, count: usize) -> Result<()> {
        let new_offset = self
            .bit_offset
            .checked_add(count)
            .ok_or_else(|| H265Error::InvalidBitstream("bit offset overflow".to_string()))?;
        let total_bits = self.data.len().saturating_mul(8);
        if new_offset > total_bits {
            return Err(H265Error::UnexpectedEof("skipping bits in RBSP"));
        }
        self.bit_offset = new_offset;
        Ok(())
    }

    /// Advances to the next byte boundary if not already byte-aligned.
    pub fn byte_align(&mut self) -> Result<()> {
        let rem = self.bit_offset & 7;
        if rem != 0 {
            self.skip_bits(8 - rem)?;
        }
        Ok(())
    }

    /// Reads an unsigned Exp-Golomb coded integer `ue(v)` per ITU-T H.265 Section 9.2.
    pub fn read_ue(&mut self) -> Result<u32> {
        let mut leading_zeros: u32 = 0;
        while self.read_bit()? == 0 {
            leading_zeros += 1;
            if leading_zeros > 31 {
                return Err(H265Error::InvalidBitstream(
                    "Exp-Golomb ue(v) exceeded 31 leading zeros".to_string(),
                ));
            }
        }
        if leading_zeros == 0 {
            return Ok(0);
        }
        let suffix = self.read_bits(leading_zeros as u8)?;
        let base = 1u32
            .checked_shl(leading_zeros)
            .and_then(|v| v.checked_sub(1))
            .ok_or_else(|| H265Error::InvalidBitstream("ue(v) overflow".to_string()))?;
        base.checked_add(suffix)
            .ok_or_else(|| H265Error::InvalidBitstream("ue(v) value overflow".to_string()))
    }

    /// Reads a signed Exp-Golomb coded integer `se(v)` per ITU-T H.265 Section 9.2.2.
    pub fn read_se(&mut self) -> Result<i32> {
        let code_num = self.read_ue()?;
        if code_num == 0 {
            return Ok(0);
        }
        let magnitude = i64::from(code_num.div_ceil(2));
        let signed = if (code_num & 1) == 1 {
            magnitude
        } else {
            -magnitude
        };
        i32::try_from(signed)
            .map_err(|_| H265Error::InvalidBitstream("se(v) out of i32 range".to_string()))
    }

    /// Returns true if meaningful syntax remains before `rbsp_trailing_bits()` (`1` followed by `0`s).
    #[must_use]
    pub fn more_rbsp_data(&self) -> bool {
        let total_bits = self.data.len().saturating_mul(8);
        if self.bit_offset >= total_bits {
            return false;
        }
        let first_byte = self.bit_offset >> 3;
        for byte_idx in (first_byte..self.data.len()).rev() {
            let b = self.data[byte_idx];
            if b != 0 {
                let last_one_in_byte = 7usize - (b.trailing_zeros() as usize);
                let last_one_offset = (byte_idx << 3) + last_one_in_byte;
                return last_one_offset > self.bit_offset;
            }
        }
        false
    }

    /// Byte-aligns and reads `len` raw bytes directly from the underlying RBSP slice.
    pub fn read_aligned_slice(&mut self, len: usize) -> Result<&'a [u8]> {
        self.byte_align()?;
        let byte_start = self.bit_offset >> 3;
        let byte_end = byte_start
            .checked_add(len)
            .ok_or_else(|| H265Error::InvalidBitstream("aligned slice overflow".to_string()))?;
        if byte_end > self.data.len() {
            return Err(H265Error::UnexpectedEof("reading byte-aligned RBSP slice"));
        }
        self.bit_offset = byte_end.saturating_mul(8);
        Ok(&self.data[byte_start..byte_end])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_exp_golomb_and_trailing_bits() {
        // ue(0)=1, ue(2)=011, se(-1)=010, rbsp_trailing_bits=1 => 0xB5 (exact byte)
        let bytes = [0xB5u8];
        let mut r = BitReader::new(&bytes);
        assert!(r.more_rbsp_data());
        assert_eq!(r.read_ue().unwrap(), 0);
        assert_eq!(r.read_ue().unwrap(), 2);
        assert_eq!(r.read_se().unwrap(), -1);
        assert!(!r.more_rbsp_data());
        assert_eq!(r.read_bit().unwrap(), 1);
        assert_eq!(r.bits_remaining(), 0);
        assert!(!r.more_rbsp_data());
    }

    #[test]
    fn more_rbsp_data_handles_trailing_zero_bytes_and_mid_byte_stop_bits() {
        // 1 bit payload ('0') + stop bit ('1') + trailing zero padding ([0x40, 0x00, 0x00])
        let mut r = BitReader::new(&[0x40, 0x00, 0x00]);
        assert!(r.more_rbsp_data());
        assert_eq!(r.read_bit().unwrap(), 0);
        assert!(!r.more_rbsp_data());

        // Mid-byte trailing bits: 0xF0 = 1111_0000, bit_offset=3 sits on last '1' bit
        let mut r2 = BitReader::new(&[0xF0]);
        r2.skip_bits(3).unwrap();
        assert!(!r2.more_rbsp_data());
    }

    #[test]
    fn detects_eof_cleanly() {
        let mut r = BitReader::new(&[0x00]);
        assert!(matches!(r.read_bits(9), Err(H265Error::UnexpectedEof(_))));
    }
}
