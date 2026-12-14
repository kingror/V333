#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Pure-Rust, zero-unsafe H.265 / HEVC Annex-B I-frame encoder.

pub mod bitstream;
pub mod encoder;
pub mod error;
pub mod nal_writer;

pub use encoder::{EncoderConfig, HevcEncoder};
pub use error::{H265EncError, Result};
