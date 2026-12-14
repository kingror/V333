#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Pure-Rust, zero-unsafe H.265 / HEVC decoder engine and bitstream toolkit.
//!
//! Created by **RORN (Neeraj Ror)**.

pub mod bitreader;
pub mod cabac;
pub mod color;
pub mod deblock;
pub mod decoder;
pub mod dpb;
pub mod error;
pub mod frame;
pub mod hvcc;
pub mod inter;
pub mod intra;
pub mod nal;
pub mod param_sets;
pub mod pool;
pub mod sao;
pub mod scale;
pub mod sei;
pub mod slice;
pub mod timeline;
pub mod transform;

pub use bitreader::BitReader;
pub use cabac::{CabacContext, CabacDecoder};
pub use color::{
    yuv_to_bgra8888, yuv_to_i420, yuv_to_i420_strided, yuv_to_nv12, yuv_to_nv12_strided,
    yuv_to_p010, yuv_to_p010_strided, yuv_to_packed_strided, yuv_to_packed_strided_into_vec,
    yuv_to_rgb888, yuv_to_rgba8888, yuv_to_rgba8888_vec, ColorMatrix, ColorRange,
};
pub use deblock::{
    compute_boundary_strength, deblock_chroma_edge, deblock_luma_edge_4lines, BoundaryStrength,
};
pub use decoder::{
    decode_annex_b, decode_annex_b_to_rgba, DecoderConfig, DecoderStats, DrainFrames,
    ErrorResilience, HevcDecoder, NalFraming,
};
pub use dpb::{Dpb, DpbSlot, PocTracker, RefPicStatus};
pub use error::{H265Error, Result};
pub use frame::{ChromaSubsampling, OutputFormat, PixelPlanes, VideoFrame};
pub use hvcc::HvccConfig;
pub use inter::{
    bipred_average_blocks, interpolate_chroma_block, interpolate_luma_block, CHROMA_FILTER,
    LUMA_FILTER,
};
pub use intra::{predict_intra_block, IntraMode, IntraNeighbours};
pub use nal::{
    detect_stream_framing, extract_annex_b_nals, extract_length_prefixed_nals, scan_annex_b_spans,
    strip_emulation_prevention, strip_emulation_prevention_into, AnnexBChunker, DetectedFraming,
    NalHeader, NalSpan, NalUnitType, RawNal,
};
pub use param_sets::{
    parse_pps, parse_sps, parse_vps, ParameterSetStore, PpsInfo, ProfileTierLevel, SpsInfo,
    VpsInfo, VuiColorInfo,
};
pub use pool::{FramePool, OutputSurface};
pub use sao::{apply_sao_region_u16, SaoEdgeClass, SaoParams};
pub use scale::{scale_rgba_bilinear, scale_video_frame_to_yuv420_u8};
pub use sei::{
    parse_sei_rbsp, ContentLightLevelInfo, DecodedPictureHashInfo, HdrMetadata,
    MasteringDisplayInfo, PictureHashType, RecoveryPointInfo, SeiMessage, UserDataUnregistered,
};
pub use slice::{
    parse_slice_header_summary, parse_slice_header_summary_from_rbsp, SliceHeaderSummary,
    SliceType,
};
pub use timeline::{FrameScrubber, GopRecord, TimelineEntry, TimelineIndex};
pub use transform::{dequantize_block, inverse_transform_block, reconstruct_residual_block};
