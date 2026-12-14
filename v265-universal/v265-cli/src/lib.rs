#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Pure-Rust CLI toolkit and library for `v265-universal` (`inspect`, `decode`, `scrub`, `encode-sample`, `bench`).
//!
//! Created by **RORN (Neeraj Ror)**.

/// Pure-Rust throughput and random-access scrubbing benchmarks.
pub mod bench;
/// Zero-dependency CLI argument parser and command dispatcher.
pub mod cli;
/// Zero-dependency PPM (P6) and raw YUV/RGB export helpers.
pub mod export;
/// Stream header, parameter set, HDR SEI, and GOP timeline inspection helpers.
pub mod inspect;
