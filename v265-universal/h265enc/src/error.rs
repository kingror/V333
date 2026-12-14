use thiserror::Error;

/// Convenience result alias for `h265enc` operations.
pub type Result<T> = std::result::Result<T, H265EncError>;

/// Errors produced during H.265 encoding.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum H265EncError {
    /// Frame dimensions or buffer sizes do not match requirements.
    #[error("invalid encoder dimensions or buffer size: {0}")]
    InvalidInput(String),

    /// Arithmetic overflow occurred while sizing buffers.
    #[error("buffer size overflow: {0}")]
    Overflow(&'static str),
}
