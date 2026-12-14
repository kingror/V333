#![cfg_attr(
    not(any(feature = "c-abi", feature = "android-jni")),
    forbid(unsafe_code)
)]
#![warn(missing_docs)]

//! Cross-platform ABI surface for `h265` and `h265enc`.

pub use h265;
pub use h265enc;

#[cfg(feature = "c-abi")]
pub mod c_api;

#[cfg(feature = "android-jni")]
pub mod jni_android;

#[cfg(feature = "wasm")]
#[forbid(unsafe_code)]
pub mod wasm_web;
