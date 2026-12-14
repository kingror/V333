use crate::error::{H265Error, Result};

/// H.265 SEI payload type identifiers (ITU-T H.265 Annex D).
const SEI_USER_DATA_UNREGISTERED: u32 = 5;
const SEI_RECOVERY_POINT: u32 = 6;
const SEI_DECODED_PICTURE_HASH: u32 = 132;
const SEI_MASTERING_DISPLAY_COLOUR_VOLUME: u32 = 137;
const SEI_CONTENT_LIGHT_LEVEL_INFO: u32 = 144;

/// SMPTE ST 2086 / H.265 Annex D.2.28 mastering display colour volume HDR metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MasteringDisplayInfo {
    /// Display primaries X chromaticity coordinates in 0.00002 units (`[G, B, R]` order).
    pub display_primaries_x: [u16; 3],
    /// Display primaries Y chromaticity coordinates in 0.00002 units (`[G, B, R]` order).
    pub display_primaries_y: [u16; 3],
    /// White point X chromaticity coordinate in 0.00002 units.
    pub white_point_x: u16,
    /// White point Y chromaticity coordinate in 0.00002 units.
    pub white_point_y: u16,
    /// Nominal maximum display luminance in units of 0.0001 cd/m^2.
    pub max_display_mastering_luminance: u32,
    /// Nominal minimum display luminance in units of 0.0001 cd/m^2.
    pub min_display_mastering_luminance: u32,
}

/// CEA-861.3 / H.265 Annex D.2.35 HDR10 Content Light Level Information (`MaxCLL` / `MaxFALL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContentLightLevelInfo {
    /// Maximum Content Light Level (cd/m^2 / nits).
    pub max_content_light_level: u16,
    /// Maximum Frame-Average Light Level (cd/m^2 / nits).
    pub max_pic_average_light_level: u16,
}

/// Combined active HDR10 static metadata carried by SEI messages.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HdrMetadata {
    /// Mastering display colour volume SEI payload when present.
    pub mastering_display: Option<MasteringDisplayInfo>,
    /// Content light level info (`MaxCLL`/`MaxFALL`) when present.
    pub content_light_level: Option<ContentLightLevelInfo>,
}

impl HdrMetadata {
    /// Returns true if either Mastering Display or Content Light Level metadata is populated.
    #[must_use]
    pub const fn is_present(&self) -> bool {
        self.mastering_display.is_some() || self.content_light_level.is_some()
    }
}

/// Random Access Recovery Point SEI payload (`payload_type = 6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecoveryPointInfo {
    /// Signed POC offset from the current picture where clean recovery completes.
    pub recovery_poc_cnt: i32,
    /// True if decoded frames at the recovery point match continuous decoding identically.
    pub exact_match_flag: bool,
    /// True if broken link is signaled across stream splicing boundaries.
    pub broken_link_flag: bool,
}

/// Unregistered user data SEI payload (`payload_type = 5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserDataUnregistered {
    /// 16-byte UUID identifying the user data producer.
    pub uuid: [u8; 16],
    /// Raw user payload bytes following the UUID.
    pub data: Vec<u8>,
}

/// Verification digest algorithm carried by `decoded_picture_hash` SEI (`payloadType = 132`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PictureHashType {
    /// Per-plane MD5 digest (`16` bytes per plane).
    Md5 = 0,
    /// Per-plane 16-bit CRC digest (`2` bytes per plane).
    Crc = 1,
    /// Per-plane 32-bit additive checksum (`4` bytes per plane).
    Checksum = 2,
}

/// ITU-T H.265 Annex D.2.20 `decoded_picture_hash` SEI payload (`payloadType = 132`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedPictureHashInfo {
    /// Digest algorithm signaled by `hash_type`.
    pub hash_type: PictureHashType,
    /// Per-component raw digest byte vectors (`[Y]`, or `[Y, Cb, Cr]`).
    pub digests: Vec<Vec<u8>>,
}

/// Decoded SEI message variants parsed from Prefix/Suffix SEI NAL RBSPs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SeiMessage {
    /// SMPTE ST 2086 mastering display colour volume (`payloadType = 137`).
    MasteringDisplay(MasteringDisplayInfo),
    /// Content light level metadata (`payloadType = 144`).
    ContentLightLevel(ContentLightLevelInfo),
    /// Random-access recovery point (`payloadType = 6`).
    RecoveryPoint(RecoveryPointInfo),
    /// Decoded picture verification hash (`payloadType = 132`).
    DecodedPictureHash(DecodedPictureHashInfo),
    /// Unregistered UUID user data (`payloadType = 5`).
    UserDataUnregistered(UserDataUnregistered),
    /// Unrecognized or custom SEI message payload.
    Unknown {
        /// Numeric SEI payload type identifier.
        payload_type: u32,
        /// Unparsed raw SEI payload bytes.
        payload: Vec<u8>,
    },
}

/// Parses one or more concatenated SEI messages from a Prefix or Suffix SEI RBSP payload.
pub fn parse_sei_rbsp(rbsp: &[u8]) -> Result<Vec<SeiMessage>> {
    let mut out = Vec::new();
    let mut offset = 0usize;

    while offset < rbsp.len() {
        // rbsp_trailing_bits() is a single 0x80 byte at end-of-RBSP.
        if offset + 1 == rbsp.len() && rbsp[offset] == 0x80 {
            break;
        }

        let payload_type = read_ff_sum(rbsp, &mut offset, "SEI payloadType")?;
        let payload_size_u32 = read_ff_sum(rbsp, &mut offset, "SEI payloadSize")?;
        let payload_size = usize::try_from(payload_size_u32).map_err(|_| {
            H265Error::InvalidBitstream("SEI payloadSize exceeds addressable usize".to_string())
        })?;

        let end = offset.checked_add(payload_size).ok_or_else(|| {
            H265Error::InvalidBitstream("SEI payload offset overflow".to_string())
        })?;
        if end > rbsp.len() {
            return Err(H265Error::UnexpectedEof("reading SEI payload bytes"));
        }

        let slice = &rbsp[offset..end];
        let msg = match payload_type {
            SEI_USER_DATA_UNREGISTERED => parse_user_data_unregistered(slice)?,
            SEI_RECOVERY_POINT => parse_recovery_point(slice)?,
            SEI_DECODED_PICTURE_HASH => parse_decoded_picture_hash(slice)?,
            SEI_MASTERING_DISPLAY_COLOUR_VOLUME => parse_mastering_display(slice)?,
            SEI_CONTENT_LIGHT_LEVEL_INFO => parse_content_light_level(slice)?,
            other => SeiMessage::Unknown {
                payload_type: other,
                payload: slice.to_vec(),
            },
        };
        out.push(msg);
        offset = end;
    }

    Ok(out)
}

fn read_ff_sum(data: &[u8], offset: &mut usize, what: &'static str) -> Result<u32> {
    let mut total = 0u32;
    loop {
        let Some(&byte) = data.get(*offset) else {
            return Err(H265Error::UnexpectedEof(what));
        };
        *offset += 1;
        total = total
            .checked_add(u32::from(byte))
            .ok_or_else(|| H265Error::InvalidBitstream("SEI ff_byte sum overflowed".to_string()))?;
        if byte != 0xFF {
            return Ok(total);
        }
    }
}

fn parse_user_data_unregistered(slice: &[u8]) -> Result<SeiMessage> {
    if slice.len() < 16 {
        return Err(H265Error::UnexpectedEof("reading SEI user_data_unregistered UUID"));
    }
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&slice[..16]);
    Ok(SeiMessage::UserDataUnregistered(UserDataUnregistered {
        uuid,
        data: slice[16..].to_vec(),
    }))
}

fn parse_mastering_display(slice: &[u8]) -> Result<SeiMessage> {
    if slice.len() < 24 {
        return Err(H265Error::UnexpectedEof(
            "reading SEI mastering_display_colour_volume (24 bytes)",
        ));
    }
    let display_primaries_x = [
        u16::from_be_bytes([slice[0], slice[1]]),
        u16::from_be_bytes([slice[4], slice[5]]),
        u16::from_be_bytes([slice[8], slice[9]]),
    ];
    let display_primaries_y = [
        u16::from_be_bytes([slice[2], slice[3]]),
        u16::from_be_bytes([slice[6], slice[7]]),
        u16::from_be_bytes([slice[10], slice[11]]),
    ];
    let white_point_x = u16::from_be_bytes([slice[12], slice[13]]);
    let white_point_y = u16::from_be_bytes([slice[14], slice[15]]);
    let max_display_mastering_luminance =
        u32::from_be_bytes([slice[16], slice[17], slice[18], slice[19]]);
    let min_display_mastering_luminance =
        u32::from_be_bytes([slice[20], slice[21], slice[22], slice[23]]);

    Ok(SeiMessage::MasteringDisplay(MasteringDisplayInfo {
        display_primaries_x,
        display_primaries_y,
        white_point_x,
        white_point_y,
        max_display_mastering_luminance,
        min_display_mastering_luminance,
    }))
}

fn parse_content_light_level(slice: &[u8]) -> Result<SeiMessage> {
    if slice.len() < 4 {
        return Err(H265Error::UnexpectedEof(
            "reading SEI content_light_level_info (4 bytes)",
        ));
    }
    Ok(SeiMessage::ContentLightLevel(ContentLightLevelInfo {
        max_content_light_level: u16::from_be_bytes([slice[0], slice[1]]),
        max_pic_average_light_level: u16::from_be_bytes([slice[2], slice[3]]),
    }))
}

fn parse_recovery_point(slice: &[u8]) -> Result<SeiMessage> {
    let mut bit_off = 0usize;
    let total_bits = slice.len().saturating_mul(8);

    let read_bit = |off: &mut usize| -> Result<u8> {
        if *off >= total_bits {
            return Err(H265Error::UnexpectedEof("reading SEI recovery_point"));
        }
        let b = (slice[*off / 8] >> (7 - (*off % 8))) & 1;
        *off += 1;
        Ok(b)
    };

    let mut leading_zeros = 0u32;
    while read_bit(&mut bit_off)? == 0 {
        leading_zeros += 1;
        if leading_zeros > 31 {
            return Err(H265Error::InvalidBitstream(
                "SEI recovery_poc_cnt Exp-Golomb exceeded 31 leading zeros".to_string(),
            ));
        }
    }
    let mut suffix = 0u32;
    for _ in 0..leading_zeros {
        suffix = (suffix << 1) | u32::from(read_bit(&mut bit_off)?);
    }
    let code_num = if leading_zeros == 0 {
        0u32
    } else {
        (1u32 << leading_zeros) - 1 + suffix
    };
    let mag = i64::from(code_num.div_ceil(2));
    let recovery_poc_cnt = i32::try_from(if (code_num & 1) == 1 { mag } else { -mag })
        .map_err(|_| H265Error::InvalidBitstream("recovery_poc_cnt out of i32 range".to_string()))?;

    let exact_match_flag = read_bit(&mut bit_off)? != 0;
    let broken_link_flag = read_bit(&mut bit_off)? != 0;

    Ok(SeiMessage::RecoveryPoint(RecoveryPointInfo {
        recovery_poc_cnt,
        exact_match_flag,
        broken_link_flag,
    }))
}

fn parse_decoded_picture_hash(slice: &[u8]) -> Result<SeiMessage> {
    if slice.is_empty() {
        return Err(H265Error::UnexpectedEof("reading SEI decoded_picture_hash hash_type"));
    }
    let (hash_type, digest_len) = match slice[0] {
        0 => (PictureHashType::Md5, 16usize),
        1 => (PictureHashType::Crc, 2usize),
        2 => (PictureHashType::Checksum, 4usize),
        other => {
            return Err(H265Error::InvalidBitstream(format!(
                "unsupported decoded_picture_hash hash_type {other}"
            )));
        }
    };
    let rest = &slice[1..];
    if rest.is_empty() || rest.len() % digest_len != 0 {
        return Err(H265Error::InvalidBitstream(
            "decoded_picture_hash byte length invalid for hash_type".to_string(),
        ));
    }
    let digests = rest
        .chunks_exact(digest_len)
        .take(3)
        .map(|chunk| chunk.to_vec())
        .collect();
    Ok(SeiMessage::DecodedPictureHash(DecodedPictureHashInfo {
        hash_type,
        digests,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hdr10_sei_pair_and_user_data() {
        let mut rbsp = Vec::new();
        // Message 1: Content Light Level Info (type = 144, size = 4) -> MaxCLL=1000, MaxFALL=400
        rbsp.extend_from_slice(&[144, 4, 0x03, 0xE8, 0x01, 0x90]);
        // Message 2: User data unregistered (type = 5, size = 20)
        rbsp.push(5);
        rbsp.push(20);
        rbsp.extend_from_slice(&[0x56, 0x32, 0x36, 0x35, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        rbsp.extend_from_slice(b"RORN");
        rbsp.push(0x80);

        let msgs = parse_sei_rbsp(&rbsp).expect("parse multi SEI");
        assert_eq!(msgs.len(), 2);
        assert_eq!(
            msgs[0],
            SeiMessage::ContentLightLevel(ContentLightLevelInfo {
                max_content_light_level: 1000,
                max_pic_average_light_level: 400,
            })
        );
        match &msgs[1] {
            SeiMessage::UserDataUnregistered(u) => assert_eq!(u.data, b"RORN"),
            other => panic!("unexpected SEI variant: {other:?}"),
        }
    }

    #[test]
    fn parses_recovery_point_and_mastering_display() {
        let mut rbsp = Vec::new();
        // Recovery point: type=6, size=1, se(0)=>1-bit '1', exact=1, broken=0 -> 0b1100_0000 = 0xC0
        rbsp.extend_from_slice(&[6, 1, 0xC0]);
        // Mastering display: type=137, size=24
        rbsp.extend_from_slice(&[137, 24]);
        rbsp.extend_from_slice(&13250u16.to_be_bytes());
        rbsp.extend_from_slice(&34500u16.to_be_bytes());
        rbsp.extend_from_slice(&7500u16.to_be_bytes());
        rbsp.extend_from_slice(&3000u16.to_be_bytes());
        rbsp.extend_from_slice(&34000u16.to_be_bytes());
        rbsp.extend_from_slice(&16000u16.to_be_bytes());
        rbsp.extend_from_slice(&15635u16.to_be_bytes());
        rbsp.extend_from_slice(&16450u16.to_be_bytes());
        rbsp.extend_from_slice(&10_000_000u32.to_be_bytes()); // 1000 nits
        rbsp.extend_from_slice(&50u32.to_be_bytes()); // 0.005 nits
        rbsp.push(0x80);

        let msgs = parse_sei_rbsp(&rbsp).expect("parse HDR SEI");
        assert_eq!(
            msgs[0],
            SeiMessage::RecoveryPoint(RecoveryPointInfo {
                recovery_poc_cnt: 0,
                exact_match_flag: true,
                broken_link_flag: false,
            })
        );
        match msgs[1] {
            SeiMessage::MasteringDisplay(md) => {
                assert_eq!(md.max_display_mastering_luminance, 10_000_000);
                assert_eq!(md.min_display_mastering_luminance, 50);
            }
            ref other => panic!("unexpected SEI: {other:?}"),
        }
    }

    #[test]
    fn parses_decoded_picture_hash_crc_and_checksum() {
        // payloadType = 132, size = 7 (hash_type = 1 CRC, 3 components x 2 bytes)
        let rbsp = [132u8, 7, 1, 0x12, 0x34, 0xAB, 0xCD, 0xEF, 0x01, 0x80];
        let msgs = parse_sei_rbsp(&rbsp).expect("parse picture hash");
        assert_eq!(msgs.len(), 1);
        match &msgs[0] {
            SeiMessage::DecodedPictureHash(h) => {
                assert_eq!(h.hash_type, PictureHashType::Crc);
                assert_eq!(h.digests.len(), 3);
                assert_eq!(h.digests[0], vec![0x12, 0x34]);
                assert_eq!(h.digests[2], vec![0xEF, 0x01]);
            }
            other => panic!("unexpected SEI: {other:?}"),
        }
    }
}
