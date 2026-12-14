#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Pure-Rust, zero-unsafe H.265 / HEVC decoder engine and bitstream toolkit.

pub mod color;
pub mod decoder;
pub mod error;
pub mod frame;
pub mod nal;
pub mod param_sets;

pub use color::{yuv_to_nv12, yuv_to_rgb888, yuv_to_rgba8888, ColorMatrix, ColorRange};
pub use decoder::{DecoderConfig, DecoderStats, HevcDecoder, NalFraming};
pub use error::{H265Error, Result};
pub use frame::{ChromaSubsampling, PixelPlanes, VideoFrame};
pub use nal::{
    extract_annex_b_nals, extract_length_prefixed_nals, strip_emulation_prevention, NalHeader,
    NalUnitType, RawNal,
};
pub use param_sets::{parse_pps, parse_sps, parse_vps, PpsInfo, ProfileTierLevel, SpsInfo, VpsInfo};
