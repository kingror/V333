use thiserror::Error;

/// Convenience result alias for `h265` operations.
pub type Result<T> = std::result::Result<T, H265Error>;

/// Errors produced by H.265 bitstream parsing, validation, decoding, or color conversion.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum H265Error {
    /// Input byte stream or parameter set ended prematurely.
    #[error("unexpected end of H.265 bitstream while {0}")]
    UnexpectedEof(&'static str),

    /// Input NAL framing or RBSP syntax is malformed.
    #[error("invalid H.265 syntax: {0}")]
    InvalidBitstream(String),

    /// Parameter set is missing or violates configured stream bounds.
    #[error("parameter set error: {0}")]
    InvalidParameterSet(String),

    /// Dimensions, strides, or buffer capacities overflowed or failed validation.
    #[error("invalid frame dimensions or buffer size: {0}")]
    InvalidDimensions(String),

    /// Feature or chroma format is unsupported by the decoder or converter.
    #[error("unsupported H.265 feature: {0}")]
    Unsupported(String),

    /// Underlying pure-Rust HEVC decoder rejected or failed on a NAL unit.
    #[error("H.265 decode failure: {0}")]
    DecodeFailure(String),

    /// Output frame queue reached its configured memory/frame cap.
    #[error("decoder output queue limit exceeded: {0}")]
    QueueLimitExceeded(String),
}
