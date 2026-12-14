#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Pure-Rust, zero-unsafe H.265 / HEVC Annex-B, `hvcC`, and SEI I-frame encoder.
//!
//! Created by **RORN (Neeraj Ror)**.

pub mod bitstream;
pub mod encoder;
pub mod error;
pub mod nal_writer;
pub mod pattern;

pub use encoder::{EncoderConfig, HevcEncoder};
pub use error::{H265EncError, Result};
pub use pattern::generate_color_bars_rgba;
