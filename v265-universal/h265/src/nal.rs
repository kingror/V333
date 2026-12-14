use crate::error::{H265Error, Result};

/// H.265 / HEVC NAL unit type identifiers (ITU-T H.265 Table 7-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum NalUnitType {
    TrailN = 0,
    TrailR = 1,
    TsaN = 2,
    TsaR = 3,
    StsaN = 4,
    StsaR = 5,
    RadlN = 6,
    RadlR = 7,
    RaslN = 8,
    RaslR = 9,
    BlaWLp = 16,
    BlaWRadl = 17,
    BlaNLp = 18,
    IdrWRadl = 19,
    IdrNLp = 20,
    CraNut = 21,
    VpsNut = 32,
    SpsNut = 33,
    PpsNut = 34,
    AudNut = 35,
    EosNut = 36,
    EobNut = 37,
    FdNut = 38,
    PrefixSeiNut = 39,
    SuffixSeiNut = 40,
    /// Unassigned or reserved NAL unit type.
    Other(u8),
}

impl From<u8> for NalUnitType {
    fn from(value: u8) -> Self {
        match value {
            0 => Self::TrailN,
            1 => Self::TrailR,
            2 => Self::TsaN,
            3 => Self::TsaR,
            4 => Self::StsaN,
            5 => Self::StsaR,
            6 => Self::RadlN,
            7 => Self::RadlR,
            8 => Self::RaslN,
            9 => Self::RaslR,
            16 => Self::BlaWLp,
            17 => Self::BlaWRadl,
            18 => Self::BlaNLp,
            19 => Self::IdrWRadl,
            20 => Self::IdrNLp,
            21 => Self::CraNut,
            32 => Self::VpsNut,
            33 => Self::SpsNut,
            34 => Self::PpsNut,
            35 => Self::AudNut,
            36 => Self::EosNut,
            37 => Self::EobNut,
            38 => Self::FdNut,
            39 => Self::PrefixSeiNut,
            40 => Self::SuffixSeiNut,
            other => Self::Other(other),
        }
    }
}

impl NalUnitType {
    /// Returns true if the NAL unit is a Video Coding Layer (VCL) slice segment.
    #[must_use]
    pub const fn is_vcl(self) -> bool {
        match self {
            Self::Other(v) => v < 32,
            Self::VpsNut
            | Self::SpsNut
            | Self::PpsNut
            | Self::AudNut
            | Self::EosNut
            | Self::EobNut
            | Self::FdNut
            | Self::PrefixSeiNut
            | Self::SuffixSeiNut => false,
            _ => true,
        }
    }
}

/// Parsed 2-byte H.265 NAL unit header (`nal_unit_header`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NalHeader {
    pub nal_unit_type: NalUnitType,
    pub nuh_layer_id: u8,
    pub nuh_temporal_id_plus1: u8,
}

impl NalHeader {
    /// Parses the 2-byte NAL unit header per ITU-T H.265 Section 7.3.1.2.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 2 {
            return Err(H265Error::UnexpectedEof("reading 2-byte NAL header"));
        }
        let b0 = bytes[0];
        let b1 = bytes[1];
        if (b0 & 0x80) != 0 {
            return Err(H265Error::InvalidBitstream(
                "NAL header forbidden_zero_bit must be 0".to_string(),
            ));
        }
        let nal_type_raw = (b0 >> 1) & 0x3F;
        let nuh_layer_id = ((b0 & 0x01) << 5) | ((b1 >> 3) & 0x1F);
        let nuh_temporal_id_plus1 = b1 & 0x07;
        if nuh_temporal_id_plus1 == 0 {
            return Err(H265Error::InvalidBitstream(
                "NAL header nuh_temporal_id_plus1 must not be 0".to_string(),
            ));
        }
        Ok(Self {
            nal_unit_type: NalUnitType::from(nal_type_raw),
            nuh_layer_id,
            nuh_temporal_id_plus1,
        })
    }
}

/// Extracted NAL unit without its start code or length prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawNal {
    pub header: NalHeader,
    /// Full NAL unit bytes beginning with the 2-byte NAL header.
    pub data: Vec<u8>,
}

impl RawNal {
    /// Returns the NAL unit payload (after the 2-byte header) with emulation prevention removed.
    pub fn rbsp_payload(&self) -> Result<Vec<u8>> {
        if self.data.len() < 2 {
            return Err(H265Error::UnexpectedEof("extracting RBSP payload"));
        }
        strip_emulation_prevention(&self.data[2..])
    }
}

/// Removes `0x03` emulation-prevention bytes from `0x00 0x00 0x03` sequences (ITU-T H.265 7.3.1.1).
pub fn strip_emulation_prevention(nal_body: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(nal_body.len());
    let mut zero_run: u8 = 0;

    for (idx, &byte) in nal_body.iter().enumerate() {
        if zero_run >= 2 && byte == 0x03 {
            if let Some(&next) = nal_body.get(idx + 1) {
                if next > 0x03 {
                    return Err(H265Error::InvalidBitstream(format!(
                        "invalid emulation_prevention_three_byte sequence before 0x{next:02X}"
                    )));
                }
            }
            zero_run = 0;
            continue;
        }
        out.push(byte);
        if byte == 0x00 {
            zero_run = zero_run.saturating_add(1);
        } else {
            zero_run = 0;
        }
    }

    Ok(out)
}

/// Splits an Annex-B byte stream (`0x000001` or `0x00000001` start codes) into validated `RawNal` units.
pub fn extract_annex_b_nals(stream: &[u8]) -> Result<Vec<RawNal>> {
    let mut nals = Vec::new();
    let len = stream.len();
    let mut i = 0usize;

    while i + 2 < len {
        if let Some(sc_len) = start_code_len_at(stream, i) {
            let nal_start = i + sc_len;
            let mut next = nal_start;
            let mut found_next = len;
            while next + 2 < len {
                if start_code_len_at(stream, next).is_some() {
                    found_next = next;
                    break;
                }
                next += 1;
            }
            let slice = trim_trailing_zero_padding(&stream[nal_start..found_next]);
            if !slice.is_empty() {
                let header = NalHeader::parse(slice)?;
                nals.push(RawNal {
                    header,
                    data: slice.to_vec(),
                });
            }
            i = found_next;
        } else {
            i += 1;
        }
    }

    Ok(nals)
}

/// Splits an MP4/hvcC length-prefixed NAL stream (1, 2, or 4-byte big-endian length prefix).
pub fn extract_length_prefixed_nals(stream: &[u8], length_size: usize) -> Result<Vec<RawNal>> {
    if !matches!(length_size, 1 | 2 | 4) {
        return Err(H265Error::InvalidBitstream(format!(
            "NAL length prefix size must be 1, 2, or 4 bytes, got {length_size}"
        )));
    }

    let mut nals = Vec::new();
    let mut offset = 0usize;

    while offset < stream.len() {
        let end_len = offset.checked_add(length_size).ok_or_else(|| {
            H265Error::InvalidBitstream("offset overflow reading NAL length prefix".to_string())
        })?;
        if end_len > stream.len() {
            return Err(H265Error::UnexpectedEof("reading NAL unit length prefix"));
        }

        let nal_len: usize = match length_size {
            1 => usize::from(stream[offset]),
            2 => usize::from(u16::from_be_bytes([stream[offset], stream[offset + 1]])),
            4 => {
                let raw = u32::from_be_bytes([
                    stream[offset],
                    stream[offset + 1],
                    stream[offset + 2],
                    stream[offset + 3],
                ]);
                usize::try_from(raw).map_err(|_| {
                    H265Error::InvalidBitstream("NAL length exceeds addressable usize".to_string())
                })?
            }
            _ => {
                return Err(H265Error::InvalidBitstream(
                    "invalid NAL length size".to_string(),
                ));
            }
        };

        let nal_end = end_len.checked_add(nal_len).ok_or_else(|| {
            H265Error::InvalidBitstream("NAL unit end offset overflowed".to_string())
        })?;
        if nal_end > stream.len() {
            return Err(H265Error::UnexpectedEof("reading length-prefixed NAL payload"));
        }

        let slice = &stream[end_len..nal_end];
        if !slice.is_empty() {
            let header = NalHeader::parse(slice)?;
            nals.push(RawNal {
                header,
                data: slice.to_vec(),
            });
        }
        offset = nal_end;
    }

    Ok(nals)
}

#[inline]
fn start_code_len_at(buf: &[u8], idx: usize) -> Option<usize> {
    if idx + 3 <= buf.len() && buf[idx] == 0x00 && buf[idx + 1] == 0x00 && buf[idx + 2] == 0x01 {
        Some(3)
    } else if idx + 4 <= buf.len()
        && buf[idx] == 0x00
        && buf[idx + 1] == 0x00
        && buf[idx + 2] == 0x00
        && buf[idx + 3] == 0x01
    {
        Some(4)
    } else {
        None
    }
}

#[inline]
fn trim_trailing_zero_padding(mut slice: &[u8]) -> &[u8] {
    while let Some(&last) = slice.last() {
        if last == 0x00 {
            slice = &slice[..slice.len() - 1];
        } else {
            break;
        }
    }
    slice
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_annex_b_three_and_four_byte_start_codes() {
        let stream = [
            0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0C, 0x00, 0x00, 0x01, 0x42, 0x01, 0x01, 0xAA,
            0x00, 0x00, 0x00, 0x01, 0x26, 0x01, 0xBB, 0x00, 0x00,
        ];
        let nals = extract_annex_b_nals(&stream).expect("valid annex-b");
        assert_eq!(nals.len(), 3);
        assert_eq!(nals[0].header.nal_unit_type, NalUnitType::VpsNut);
        assert_eq!(nals[1].header.nal_unit_type, NalUnitType::SpsNut);
        assert_eq!(nals[2].header.nal_unit_type, NalUnitType::IdrWRadl);
        assert_eq!(nals[2].data, vec![0x26, 0x01, 0xBB]);
    }

    #[test]
    fn strips_emulation_prevention_three_byte() {
        let escaped = [0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x03, 0x01, 0x42];
        let rbsp = strip_emulation_prevention(&escaped).expect("valid emulation prevention");
        assert_eq!(rbsp, vec![0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x42]);
    }

    #[test]
    fn parses_length_prefixed_nals() {
        let packet = [0x00, 0x00, 0x00, 0x03, 0x40, 0x01, 0x0F];
        let nals = extract_length_prefixed_nals(&packet, 4).expect("valid hvcc packet");
        assert_eq!(nals.len(), 1);
        assert_eq!(nals[0].header.nal_unit_type, NalUnitType::VpsNut);
    }
}
