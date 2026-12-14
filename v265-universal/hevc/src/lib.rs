#![cfg_attr(
    not(any(feature = "c-abi", feature = "android-jni")),
    forbid(unsafe_code)
)]
#![warn(missing_docs)]

//! Cross-platform Rust facade and ABI surface for `h265` and `h265enc`.
//!
//! Created by **RORN (Neeraj Ror)**.

pub use h265;
pub use h265enc;

#[forbid(unsafe_code)]
pub mod facade;

pub use facade::{
    decode, decode_to_rgba, index_timeline, scrub_frame_to_surface, DecoderDiagnostics,
    HevcScrubber, HevcStreamDecoder, HevcTimelineIndex,
};

#[cfg(feature = "c-abi")]
pub mod c_api;

#[cfg(feature = "android-jni")]
pub mod jni_android;

#[cfg(feature = "wasm")]
#[forbid(unsafe_code)]
pub mod wasm_web;
