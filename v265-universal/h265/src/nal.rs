use crate::error::{H265Error, Result};

const DEFAULT_MAX_ANNEX_B_BUFFER_BYTES: usize = 32 * 1024 * 1024;

/// H.265 / HEVC NAL unit type identifiers (ITU-T H.265 Table 7-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum NalUnitType {
    /// Non-reference trailing picture (`0`).
    TrailN = 0,
    /// Reference trailing picture (`1`).
    TrailR = 1,
    /// Non-reference temporal sub-layer access picture (`2`).
    TsaN = 2,
    /// Reference temporal sub-layer access picture (`3`).
    TsaR = 3,
    /// Non-reference step-wise temporal sub-layer access picture (`4`).
    StsaN = 4,
    /// Reference step-wise temporal sub-layer access picture (`5`).
    StsaR = 5,
    /// Non-reference RADL leading picture (`6`).
    RadlN = 6,
    /// Reference RADL leading picture (`7`).
    RadlR = 7,
    /// Non-reference RASL leading picture (`8`).
    RaslN = 8,
    /// Reference RASL leading picture (`9`).
    RaslR = 9,
    /// Broken Link Access with leading pictures (`16`).
    BlaWLp = 16,
    /// Broken Link Access with RADL pictures (`17`).
    BlaWRadl = 17,
    /// Broken Link Access without leading pictures (`18`).
    BlaNLp = 18,
    /// Instantaneous Decoding Refresh with RADL pictures (`19`).
    IdrWRadl = 19,
    /// Instantaneous Decoding Refresh without leading pictures (`20`).
    IdrNLp = 20,
    /// Clean Random Access picture (`21`).
    CraNut = 21,
    /// Video Parameter Set (`32`).
    VpsNut = 32,
    /// Sequence Parameter Set (`33`).
    SpsNut = 33,
    /// Picture Parameter Set (`34`).
    PpsNut = 34,
    /// Access Unit Delimiter (`35`).
    AudNut = 35,
    /// End of Sequence (`36`).
    EosNut = 36,
    /// End of Bitstream (`37`).
    EobNut = 37,
    /// Filler Data (`38`).
    FdNut = 38,
    /// Prefix Supplemental Enhancement Information (`39`).
    PrefixSeiNut = 39,
    /// Suffix Supplemental Enhancement Information (`40`).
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
    /// Returns raw 6-bit NAL unit type code (`0..=63`).
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::TrailN => 0,
            Self::TrailR => 1,
            Self::TsaN => 2,
            Self::TsaR => 3,
            Self::StsaN => 4,
            Self::StsaR => 5,
            Self::RadlN => 6,
            Self::RadlR => 7,
            Self::RaslN => 8,
            Self::RaslR => 9,
            Self::BlaWLp => 16,
            Self::BlaWRadl => 17,
            Self::BlaNLp => 18,
            Self::IdrWRadl => 19,
            Self::IdrNLp => 20,
            Self::CraNut => 21,
            Self::VpsNut => 32,
            Self::SpsNut => 33,
            Self::PpsNut => 34,
            Self::AudNut => 35,
            Self::EosNut => 36,
            Self::EobNut => 37,
            Self::FdNut => 38,
            Self::PrefixSeiNut => 39,
            Self::SuffixSeiNut => 40,
            Self::Other(v) => v,
        }
    }

    /// Returns true if the NAL unit is a Video Coding Layer (VCL) slice segment (`0..=31`).
    #[must_use]
    pub const fn is_vcl(self) -> bool {
        self.as_u8() < 32
    }

    /// Returns true if the NAL unit is an Intra Random Access Point (`BLA_W_LP ..= RSV_IRAP_VCL23`).
    #[must_use]
    pub const fn is_irap(self) -> bool {
        let code = self.as_u8();
        code >= 16 && code <= 23
    }

    /// Returns true if the NAL unit is an Instantaneous Decoding Refresh picture (`IDR_W_RADL` or `IDR_N_LP`).
    #[must_use]
    pub const fn is_idr(self) -> bool {
        matches!(self, Self::IdrWRadl | Self::IdrNLp)
    }

    /// Returns true if the NAL unit is a Broken Link Access IRAP (`BLA_W_LP`, `BLA_W_RADL`, `BLA_N_LP`).
    #[must_use]
    pub const fn is_bla(self) -> bool {
        matches!(self, Self::BlaWLp | Self::BlaWRadl | Self::BlaNLp)
    }

    /// Returns true if the NAL unit is a RADL (Random Access Decodable Leading) picture (`RADL_N` or `RADL_R`).
    #[must_use]
    pub const fn is_radl(self) -> bool {
        matches!(self, Self::RadlN | Self::RadlR)
    }

    /// Returns true if the NAL unit is a RASL (Random Access Skipped Leading) picture (`RASL_N` or `RASL_R`).
    #[must_use]
    pub const fn is_rasl(self) -> bool {
        matches!(self, Self::RaslN | Self::RaslR)
    }

    /// Returns true if the NAL unit is a Prefix or Suffix SEI packet.
    #[must_use]
    pub const fn is_sei(self) -> bool {
        matches!(self, Self::PrefixSeiNut | Self::SuffixSeiNut)
    }
}

/// Parsed 2-byte H.265 NAL unit header (`nal_unit_header`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NalHeader {
    /// 6-bit NAL unit type identifier.
    pub nal_unit_type: NalUnitType,
    /// Layer identifier (`nuh_layer_id`, `0..=62`).
    pub nuh_layer_id: u8,
    /// Temporal layer identifier plus one (`nuh_temporal_id_plus1`, `1..=7`).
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
    /// Parsed 2-byte NAL header.
    pub header: NalHeader,
    /// Full NAL unit bytes beginning with the 2-byte NAL header.
    pub data: Vec<u8>,
}

impl RawNal {
    /// Constructs and validates a `RawNal` from raw NAL bytes (header + RBSP).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let header = NalHeader::parse(bytes)?;
        Ok(Self {
            header,
            data: bytes.to_vec(),
        })
    }

    /// Returns the NAL unit payload (after the 2-byte header) with emulation prevention removed.
    pub fn rbsp_payload(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(self.data.len().saturating_sub(2));
        self.rbsp_payload_into(&mut out)?;
        Ok(out)
    }

    /// Writes the RBSP payload (after the 2-byte header) into caller-reused `dst`.
    pub fn rbsp_payload_into(&self, dst: &mut Vec<u8>) -> Result<()> {
        if self.data.len() < 2 {
            return Err(H265Error::UnexpectedEof("extracting RBSP payload"));
        }
        strip_emulation_prevention_into(&self.data[2..], dst)
    }
}

/// Detected container/stream framing format inspected from packet bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectedFraming {
    /// Annex-B start codes (`0x000001` or `0x00000001`).
    AnnexB,
    /// ISO/IEC 14496-15 `HEVCDecoderConfigurationRecord` (`hvcC`).
    HvccRecord,
    /// Length-prefixed MP4/MKV NAL units (`4` or `2` byte big-endian length).
    LengthPrefixed(u8),
    /// Single bare NAL unit starting with a valid 2-byte H.265 NAL header.
    SingleNal,
}

/// Inspects a sample buffer to infer its likely H.265 framing format.
#[must_use]
pub fn detect_stream_framing(data: &[u8]) -> Option<DetectedFraming> {
    if data.len() < 2 {
        return None;
    }
    if start_code_len_at(data, 0).is_some() || has_leading_zero_annex_b(data) {
        return Some(DetectedFraming::AnnexB);
    }
    if crate::hvcc::HvccConfig::parse(data).is_ok() {
        return Some(DetectedFraming::HvccRecord);
    }
    if data.len() >= 6 && extract_length_prefixed_nals(data, 4).is_ok() {
        return Some(DetectedFraming::LengthPrefixed(4));
    }
    if data.len() >= 4 && extract_length_prefixed_nals(data, 2).is_ok() {
        return Some(DetectedFraming::LengthPrefixed(2));
    }
    if NalHeader::parse(data).is_ok() {
        return Some(DetectedFraming::SingleNal);
    }
    None
}

/// Removes `0x03` emulation-prevention bytes from `0x00 0x00 0x03` sequences (ITU-T H.265 7.3.1.1).
pub fn strip_emulation_prevention(nal_body: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(nal_body.len());
    strip_emulation_prevention_into(nal_body, &mut out)?;
    Ok(out)
}

/// Removes `0x03` emulation-prevention bytes from `nal_body` into a reusable `out` buffer.
pub fn strip_emulation_prevention_into(nal_body: &[u8], out: &mut Vec<u8>) -> Result<()> {
    out.clear();
    if out.capacity() < nal_body.len() {
        out.reserve(nal_body.len() - out.capacity());
    }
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

    Ok(())
}

/// Byte-range view of a single Annex-B NAL unit inside an existing buffer without copying its payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NalSpan {
    /// Byte offset where the leading `0x000001` or `0x00000001` start code begins.
    pub start_code_offset: usize,
    /// Byte offset where the 2-byte NAL header starts (`start_code_offset + 3` or `+ 4`).
    pub nal_offset: usize,
    /// Exclusive end byte offset (after trimming trailing `0x00` padding before the next start code).
    pub end_offset: usize,
    /// Parsed 2-byte NAL unit header.
    pub header: NalHeader,
}

/// Scans an Annex-B stream into zero-copy [`NalSpan`] descriptors using SWAR start-code search.
pub fn scan_annex_b_spans(stream: &[u8]) -> Result<Vec<NalSpan>> {
    let mut spans = Vec::new();
    let Some(mut sc) = find_start_code(stream, 0) else {
        return Ok(spans);
    };

    loop {
        let nal_start = sc.0 + sc.1;
        let next = find_start_code(stream, nal_start);
        let raw_end = next.map_or(stream.len(), |(pos, _)| pos);
        if nal_start < raw_end {
            let trimmed = trim_trailing_zero_padding(&stream[nal_start..raw_end]);
            if !trimmed.is_empty() {
                let header = NalHeader::parse(trimmed)?;
                spans.push(NalSpan {
                    start_code_offset: sc.0,
                    nal_offset: nal_start,
                    end_offset: nal_start + trimmed.len(),
                    header,
                });
            }
        }
        match next {
            Some(next_sc) => sc = next_sc,
            None => break,
        }
    }

    Ok(spans)
}

/// Splits a complete Annex-B byte stream (`0x000001` or `0x00000001` start codes) into `RawNal` units.
pub fn extract_annex_b_nals(stream: &[u8]) -> Result<Vec<RawNal>> {
    let mut chunker = AnnexBChunker::new();
    let mut nals = Vec::new();
    chunker.push_into(stream, &mut nals)?;
    chunker.finish_into(&mut nals)?;
    Ok(nals)
}

/// Incremental Annex-B stream framer supporting arbitrary read/socket chunk boundaries with OOM protection.
#[derive(Debug, Clone)]
pub struct AnnexBChunker {
    buffer: Vec<u8>,
    scan_offset: usize,
    max_buffer_bytes: usize,
}

impl Default for AnnexBChunker {
    fn default() -> Self {
        Self::new()
    }
}

impl AnnexBChunker {
    /// Creates an incremental Annex-B framer with a 32 MiB accumulation guard.
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_buffer_bytes(DEFAULT_MAX_ANNEX_B_BUFFER_BYTES)
    }

    /// Creates an incremental Annex-B framer with a custom buffer cap (`>= 1024` bytes).
    #[must_use]
    pub fn with_max_buffer_bytes(max_buffer_bytes: usize) -> Self {
        Self {
            buffer: Vec::new(),
            scan_offset: 0,
            max_buffer_bytes: max_buffer_bytes.max(1024),
        }
    }

    /// Clears any buffered incomplete NAL bytes.
    pub fn clear(&mut self) {
        self.buffer.clear();
        self.scan_offset = 0;
    }

    /// Returns the number of unconsumed bytes currently buffered.
    #[must_use]
    pub fn buffered_len(&self) -> usize {
        self.buffer.len()
    }

    /// Appends `chunk` and returns all complete NAL units terminated by a subsequent start code.
    pub fn push(&mut self, chunk: &[u8]) -> Result<Vec<RawNal>> {
        let mut nals = Vec::new();
        self.push_into(chunk, &mut nals)?;
        Ok(nals)
    }

    /// Appends `chunk` and pushes all complete NAL units into caller-reused `out`, returning count appended.
    pub fn push_into(&mut self, chunk: &[u8], out: &mut Vec<RawNal>) -> Result<usize> {
        if !chunk.is_empty() {
            let new_len = self
                .buffer
                .len()
                .checked_add(chunk.len())
                .ok_or_else(|| H265Error::QueueLimitExceeded("Annex-B buffer length overflow".to_string()))?;
            if new_len > self.max_buffer_bytes {
                return Err(H265Error::QueueLimitExceeded(format!(
                    "Annex-B buffer exceeded {} bytes without terminating start code",
                    self.max_buffer_bytes
                )));
            }
            self.buffer.extend_from_slice(chunk);
        }

        let before = out.len();
        let Some(first_sc) = find_start_code(&self.buffer, 0) else {
            // Retain only up to 3 trailing bytes in case a 3- or 4-byte start code splits across chunks.
            if self.buffer.len() > 3 {
                let keep_from = self.buffer.len() - 3;
                self.buffer.drain(..keep_from);
            }
            self.scan_offset = 0;
            return Ok(0);
        };

        let mut cursor = first_sc.0;
        let mut nal_start = first_sc.0 + first_sc.1;
        let mut search_from = self.scan_offset.max(nal_start);

        while let Some((next_sc_pos, next_sc_len)) = find_start_code(&self.buffer, search_from) {
            let slice = trim_trailing_zero_padding(&self.buffer[nal_start..next_sc_pos]);
            if !slice.is_empty() {
                out.push(RawNal::from_bytes(slice)?);
            }
            cursor = next_sc_pos;
            nal_start = next_sc_pos + next_sc_len;
            search_from = nal_start;
        }

        if cursor > 0 {
            self.buffer.drain(..cursor);
        }
        self.scan_offset = self.buffer.len().saturating_sub(3);

        Ok(out.len() - before)
    }

    /// Flushes the final trailing NAL unit at end-of-stream.
    pub fn finish(&mut self) -> Result<Vec<RawNal>> {
        let mut nals = Vec::new();
        self.finish_into(&mut nals)?;
        Ok(nals)
    }

    /// Flushes the final trailing NAL unit at end-of-stream into `out`, returning count appended.
    pub fn finish_into(&mut self, out: &mut Vec<RawNal>) -> Result<usize> {
        let before = out.len();
        if let Some((sc_pos, sc_len)) = find_start_code(&self.buffer, 0) {
            let nal_start = sc_pos + sc_len;
            if nal_start < self.buffer.len() {
                let slice = trim_trailing_zero_padding(&self.buffer[nal_start..]);
                if !slice.is_empty() {
                    out.push(RawNal::from_bytes(slice)?);
                }
            }
        }
        self.clear();
        Ok(out.len() - before)
    }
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
            nals.push(RawNal::from_bytes(slice)?);
        }
        offset = nal_end;
    }

    Ok(nals)
}

#[inline]
fn has_leading_zero_annex_b(buf: &[u8]) -> bool {
    let mut i = 0usize;
    let limit = buf.len().min(64);
    while i < limit && buf[i] == 0x00 {
        i += 1;
    }
    i >= 2 && i < buf.len() && buf[i] == 0x01
}

#[inline]
fn find_start_code(buf: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut i = from;
    let len = buf.len();
    // Fast-skip 4-byte blocks containing no `0x00` byte using SWAR bit-hack.
    while i + 7 <= len {
        let word = u32::from_ne_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
        let has_zero = (word.wrapping_sub(0x0101_0101) & !word & 0x8080_8080) != 0;
        if !has_zero {
            i += 4;
            continue;
        }
        if let Some(sc_len) = start_code_len_at(buf, i) {
            return Some((i, sc_len));
        }
        i += 1;
    }
    while i + 2 < len {
        if let Some(sc_len) = start_code_len_at(buf, i) {
            return Some((i, sc_len));
        }
        i += 1;
    }
    None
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
    fn parses_annex_b_across_arbitrary_byte_chunks() {
        let stream = [
            0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0C, 0x00, 0x00, 0x01, 0x42, 0x01, 0x01, 0xAA,
            0x00, 0x00, 0x00, 0x01, 0x26, 0x01, 0xBB, 0x00, 0x00,
        ];
        let mut chunker = AnnexBChunker::new();
        let mut collected = Vec::new();
        for piece in stream.chunks(2) {
            collected.extend(chunker.push(piece).expect("push chunk"));
        }
        collected.extend(chunker.finish().expect("finish chunker"));

        assert_eq!(collected.len(), 3);
        assert_eq!(collected[0].header.nal_unit_type, NalUnitType::VpsNut);
        assert_eq!(collected[1].header.nal_unit_type, NalUnitType::SpsNut);
        assert_eq!(collected[2].header.nal_unit_type, NalUnitType::IdrWRadl);
        assert!(collected[2].header.nal_unit_type.is_irap());
        assert!(collected[2].header.nal_unit_type.is_idr());
        assert_eq!(collected[2].data, vec![0x26, 0x01, 0xBB]);
    }

    #[test]
    fn strips_emulation_prevention_three_byte() {
        let escaped = [0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x03, 0x01, 0x42];
        let rbsp = strip_emulation_prevention(&escaped).expect("valid emulation prevention");
        assert_eq!(rbsp, vec![0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x42]);
    }

    #[test]
    fn parses_length_prefixed_and_detects_framing() {
        let packet = [0x00, 0x00, 0x00, 0x03, 0x40, 0x01, 0x0F];
        assert_eq!(detect_stream_framing(&packet), Some(DetectedFraming::LengthPrefixed(4)));
        let annex_b = [0x00, 0x00, 0x01, 0x40, 0x01, 0x0F];
        assert_eq!(detect_stream_framing(&annex_b), Some(DetectedFraming::AnnexB));

        let nals = extract_length_prefixed_nals(&packet, 4).expect("valid hvcc packet");
        assert_eq!(nals.len(), 1);
        assert_eq!(nals[0].header.nal_unit_type, NalUnitType::VpsNut);
    }

    #[test]
    fn chunker_enforces_max_buffer_guard_and_detects_zero_padded_annex_b() {
        let padded = [0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0F];
        assert_eq!(detect_stream_framing(&padded), Some(DetectedFraming::AnnexB));
        let extracted = extract_annex_b_nals(&padded).expect("extract padded");
        assert_eq!(extracted.len(), 1);
        assert_eq!(extracted[0].header.nal_unit_type, NalUnitType::VpsNut);

        let mut chunker = AnnexBChunker::with_max_buffer_bytes(1024);
        let mut oversized = vec![0x00, 0x00, 0x01, 0x26, 0x01];
        oversized.resize(1500, 0xAA);
        let err = chunker.push(&oversized).unwrap_err();
        assert!(matches!(err, H265Error::QueueLimitExceeded(_)));
    }

    #[test]
    fn chunker_handles_single_byte_splits_and_leading_garbage() {
        let mut stream = vec![0xFF, 0xEE, 0x00, 0xDD];
        stream.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0A, 0x00, 0x00]);
        stream.extend_from_slice(&[0x00, 0x00, 0x01, 0x2A, 0x01, 0xCC]); // CRA_NUT=21 -> 0x2A

        let mut chunker = AnnexBChunker::new();
        let mut out = Vec::new();
        for b in stream.chunks(1) {
            out.extend(chunker.push(b).expect("1-byte chunk"));
        }
        out.extend(chunker.finish().expect("finish"));
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].header.nal_unit_type, NalUnitType::VpsNut);
        assert_eq!(out[1].header.nal_unit_type, NalUnitType::CraNut);
        assert_eq!(out[1].data, vec![0x2A, 0x01, 0xCC]);
    }
}
