//! Zero-unsafe WebAssembly bindings (`wasm-bindgen`) for browser and worker environments.
//!
//! Created by **RORN (Neeraj Ror)**.

use h265::{
    ColorMatrix, ColorRange, DecoderConfig, ErrorResilience, HevcDecoder, OutputFormat,
    OutputSurface,
};
use h265enc::{generate_color_bars_rgba, EncoderConfig, HevcEncoder};
use js_sys::Uint8Array;
use wasm_bindgen::prelude::*;

/// Lightweight frame metadata returned by in-place `pop_rgba_into`.
#[wasm_bindgen]
pub struct WasmFrameMeta {
    width: u32,
    height: u32,
    pts: f64,
    bytes_written: usize,
}

#[wasm_bindgen]
impl WasmFrameMeta {
    /// Decoded display width in pixels.
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Decoded display height in pixels.
    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Presentation timestamp (`pts`).
    #[wasm_bindgen(getter)]
    pub fn pts(&self) -> f64 {
        self.pts
    }

    /// Total bytes written into caller buffer.
    #[wasm_bindgen(getter)]
    pub fn bytes_written(&self) -> usize {
        self.bytes_written
    }
}

/// Decoded RGBA8888 frame returned to JavaScript callers.
#[wasm_bindgen]
pub struct WasmDecodedFrame {
    width: u32,
    height: u32,
    pts: f64,
    is_hdr: bool,
    rgba: Vec<u8>,
}

#[wasm_bindgen]
impl WasmDecodedFrame {
    /// Decoded display width in pixels.
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Decoded display height in pixels.
    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Presentation timestamp (`pts`) as JS-safe `number`.
    #[wasm_bindgen(getter)]
    pub fn pts(&self) -> f64 {
        self.pts
    }

    /// True if frame carries HDR SEI or 10/12-bit HDR transfer signaling.
    #[wasm_bindgen(getter)]
    pub fn is_hdr(&self) -> bool {
        self.is_hdr
    }

    /// Tight RGBA8888 pixel data copied to a fresh JS `Uint8Array`.
    pub fn take_rgba(&self) -> Uint8Array {
        Uint8Array::from(self.rgba.as_slice())
    }
}

/// Stateful pure-Rust H.265 / HEVC decoder exposed to WebAssembly.
#[wasm_bindgen]
pub struct WasmHevcDecoder {
    inner: HevcDecoder,
    surface: OutputSurface,
}

#[wasm_bindgen]
impl WasmHevcDecoder {
    /// Creates a new WebAssembly H.265 decoder with optional dimension caps.
    #[wasm_bindgen(constructor)]
    pub fn new(max_width: u32, max_height: u32) -> Result<WasmHevcDecoder, JsValue> {
        let mut cfg = DecoderConfig::default();
        if max_width > 0 {
            cfg.max_width = max_width;
        }
        if max_height > 0 {
            cfg.max_height = max_height;
        }
        cfg.threads = 0;

        let inner = HevcDecoder::new(cfg).map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Self {
            inner,
            surface: OutputSurface::new(),
        })
    }

    /// Sets error resilience (`0` = Strict, `1` = WaitForIrap, `2` = SkipCorrupt).
    pub fn set_error_resilience(&mut self, mode: u8) {
        self.inner.set_error_resilience(ErrorResilience::from_u8(mode));
    }

    /// Configures BT.601 (`0`), BT.709 (`1`), or BT.2020 (`2`) matrix and color range.
    pub fn set_color_conversion(&mut self, matrix_code: u8, full_range: bool) {
        let matrix = ColorMatrix::from_i32(i32::from(matrix_code));
        let range = if full_range {
            ColorRange::Full
        } else {
            ColorRange::Limited
        };
        self.inner.set_color_conversion(matrix, range);
    }

    /// Loads an MP4/MKV `hvcC` configuration record into the decoder and returns NAL length size.
    pub fn push_hvcc_config(&mut self, hvcc: &[u8]) -> Result<u8, JsValue> {
        let cfg = self
            .inner
            .push_hvcc_config(hvcc)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(cfg.length_size)
    }

    /// Auto-detects Annex-B, `hvcC`, or length-prefixed framing and pushes `data`.
    pub fn push_auto(&mut self, data: &[u8], pts: f64) -> Result<usize, JsValue> {
        let pts_i64 = if pts.is_finite() { pts as i64 } else { 0 };
        self.inner
            .push_auto(data, pts_i64)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Pushes an arbitrary Annex-B chunk into the incremental decoder.
    pub fn push_annex_b(&mut self, data: &[u8], pts: f64) -> Result<usize, JsValue> {
        let pts_i64 = if pts.is_finite() { pts as i64 } else { 0 };
        self.inner
            .push_annex_b_chunk(data, pts_i64)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Pushes a length-prefixed MP4/MKV sample (`length_size` = `1`, `2`, `4`, or `0` for `hvcC`).
    pub fn push_length_prefixed(
        &mut self,
        sample: &[u8],
        length_size: u8,
        pts: f64,
    ) -> Result<usize, JsValue> {
        let pts_i64 = if pts.is_finite() { pts as i64 } else { 0 };
        let size_opt = if length_size == 0 {
            None
        } else {
            Some(length_size)
        };
        self.inner
            .push_length_prefixed_sample(sample, size_opt, pts_i64)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Flushes remaining reordered frames at end-of-stream.
    pub fn flush(&mut self) -> Result<(), JsValue> {
        self.inner
            .flush()
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Active stream width from SPS or latest frame.
    #[wasm_bindgen(getter)]
    pub fn active_width(&self) -> u32 {
        self.inner.stats().active_width
    }

    /// Active stream height from SPS or latest frame.
    #[wasm_bindgen(getter)]
    pub fn active_height(&self) -> u32 {
        self.inner.stats().active_height
    }

    /// Active luma bit depth (`8`, `10`, or `12`).
    #[wasm_bindgen(getter)]
    pub fn active_bit_depth(&self) -> u8 {
        self.inner.stats().active_bit_depth
    }

    /// True if stream signals HDR SEI or 10/12-bit HDR content.
    #[wasm_bindgen(getter)]
    pub fn is_hdr(&self) -> bool {
        let stats = self.inner.stats();
        stats.hdr_metadata.is_some() || stats.active_bit_depth >= 10
    }

    /// HDR10 MaxCLL (cd/m^2) if present, else `0`.
    #[wasm_bindgen(getter)]
    pub fn max_cll(&self) -> u16 {
        self.inner
            .stats()
            .hdr_metadata
            .and_then(|h| h.content_light_level)
            .map_or(0, |c| c.max_content_light_level)
    }

    /// HDR10 MaxFALL (cd/m^2) if present, else `0`.
    #[wasm_bindgen(getter)]
    pub fn max_fall(&self) -> u16 {
        self.inner
            .stats()
            .hdr_metadata
            .and_then(|h| h.content_light_level)
            .map_or(0, |c| c.max_pic_average_light_level)
    }

    /// Returns total decoded frame count.
    #[wasm_bindgen(getter)]
    pub fn frames_decoded(&self) -> u64 {
        self.inner.stats().frames_decoded
    }

    /// Returns total dropped frame count during IRAP/error recovery.
    #[wasm_bindgen(getter)]
    pub fn frames_dropped(&self) -> u64 {
        self.inner.stats().frames_dropped
    }

    /// Returns how many decoded frames are currently queued.
    pub fn queued_count(&self) -> usize {
        self.inner.queued_frame_count()
    }

    /// Pops the next decoded frame directly into caller `dst` (`Uint8ClampedArray`/`Uint8Array`) in RGBA8888.
    pub fn pop_rgba_into(&mut self, dst: &mut [u8]) -> Result<Option<WasmFrameMeta>, JsValue> {
        let Some((width, height, pts, bytes_written)) = self
            .inner
            .pop_formatted_frame(OutputFormat::Rgba8888, None, dst)
            .map_err(|e| JsValue::from_str(&e.to_string()))?
        else {
            return Ok(None);
        };
        Ok(Some(WasmFrameMeta {
            width,
            height,
            pts: pts as f64,
            bytes_written,
        }))
    }

    /// Pops the next decoded frame into the internal reusable WASM RGBA surface.
    ///
    /// **Important JS memory-safety note**: Read `new Uint8ClampedArray(wasm.memory.buffer, decoder.surface_ptr, decoder.surface_len)`
    /// immediately before invoking any subsequent WASM call that allocates or grows `WebAssembly.Memory`,
    /// because memory growth detaches prior `ArrayBuffer` views.
    pub fn pop_rgba_surface(&mut self) -> Result<Option<WasmFrameMeta>, JsValue> {
        let ready = self
            .inner
            .pop_into_surface(OutputFormat::Rgba8888, None, &mut self.surface)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        if !ready {
            return Ok(None);
        }
        Ok(Some(WasmFrameMeta {
            width: self.surface.width,
            height: self.surface.height,
            pts: self.surface.pts as f64,
            bytes_written: self.surface.written_bytes,
        }))
    }

    /// Byte offset inside `wasm.memory.buffer` holding the latest `pop_rgba_surface()` pixels.
    /// Valid until the next call to `pop_rgba_surface()` or `reset()`.
    #[wasm_bindgen(getter)]
    pub fn surface_ptr(&self) -> usize {
        self.surface.active_bytes().as_ptr() as usize
    }

    /// Active RGBA byte count (`width * height * 4`) at `surface_ptr()`.
    #[wasm_bindgen(getter)]
    pub fn surface_len(&self) -> usize {
        self.surface.written_bytes
    }

    /// True when an End-of-Sequence or End-of-Bitstream NAL has been processed.
    #[wasm_bindgen(getter)]
    pub fn eos_reached(&self) -> bool {
        self.inner.eos_reached()
    }

    /// Pops the next decoded frame using the decoder's active VUI/configured color conversion.
    pub fn pop_rgba_frame(&mut self) -> Result<Option<WasmDecodedFrame>, JsValue> {
        let Some((width, height, pts, is_hdr, rgba)) = self
            .inner
            .pop_rgba_with_meta()
            .map_err(|e| JsValue::from_str(&e.to_string()))?
        else {
            return Ok(None);
        };

        Ok(Some(WasmDecodedFrame {
            width,
            height,
            pts: pts as f64,
            is_hdr,
            rgba,
        }))
    }

    /// Resets the decoder and clears all buffered frames.
    pub fn reset(&mut self) {
        self.inner.reset();
        self.surface.written_bytes = 0;
    }
}

/// Stateful multi-frame pure-Rust H.265 / HEVC encoder exposed to WebAssembly.
#[wasm_bindgen]
pub struct WasmHevcEncoder {
    inner: HevcEncoder,
    reuse_buf: Vec<u8>,
}

#[wasm_bindgen]
impl WasmHevcEncoder {
    /// Creates a multi-frame WebAssembly H.265 encoder (`IDR_W_RADL` + `TRAIL_R` cadence).
    #[wasm_bindgen(constructor)]
    pub fn new(
        width: u32,
        height: u32,
        keyframe_interval: u32,
        full_range: bool,
    ) -> Result<WasmHevcEncoder, JsValue> {
        let mut cfg = EncoderConfig::new(width, height);
        cfg.keyframe_interval = keyframe_interval.max(1);
        cfg.full_range = full_range;
        let inner = HevcEncoder::new(cfg).map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Self {
            inner,
            reuse_buf: Vec::new(),
        })
    }

    /// Enables or disables Suffix `decoded_picture_hash` checksum SEI per frame.
    pub fn set_checksum_sei(&mut self, enabled: bool) {
        self.inner.set_checksum_sei(enabled);
    }

    /// Enables or disables Access Unit Delimiter (`AUD_NUT = 35`) NAL emission per frame.
    pub fn set_aud(&mut self, enabled: bool) {
        self.inner.set_aud(enabled);
    }

    /// Builds an ISO/IEC 14496-15 `hvcC` configuration box matching this encoder.
    pub fn build_hvcc_config(&self) -> Uint8Array {
        Uint8Array::from(self.inner.build_hvcc_config().as_slice())
    }

    /// Encodes a tight RGBA8888 frame into an Annex-B H.265 `Uint8Array`.
    pub fn encode_rgba_annex_b(&mut self, rgba: &[u8]) -> Result<Uint8Array, JsValue> {
        self.inner
            .encode_rgba_into(rgba, &mut self.reuse_buf)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Uint8Array::from(self.reuse_buf.as_slice()))
    }

    /// Encodes a tight RGBA8888 frame into a 4-byte length-prefixed MP4/`hvcC` sample.
    pub fn encode_rgba_length_prefixed(&mut self, rgba: &[u8]) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .encode_rgba_length_prefixed(rgba)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    /// Returns an Annex-B End-of-Sequence (`EOS_NUT = 36`) NAL unit to terminate the stream.
    pub fn finish_eos(&self) -> Uint8Array {
        Uint8Array::from(self.inner.finish_annex_b_eos().as_slice())
    }
}

/// Encodes an RGBA8888 frame in WebAssembly into an Annex-B H.265 `Uint8Array`.
#[wasm_bindgen]
pub fn encode_rgba_i_frame_wasm(
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<Uint8Array, JsValue> {
    let mut enc = HevcEncoder::new(EncoderConfig::new(width, height))
        .map_err(|e| JsValue::from_str(&e.to_string()))?;

    let bytes = enc
        .encode_rgba(rgba)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(Uint8Array::from(bytes.as_slice()))
}

/// Generates an animated Annex-B HEVC color-bar sample directly in WebAssembly for self-testing.
#[wasm_bindgen]
pub fn generate_test_pattern_hevc_wasm(
    width: u32,
    height: u32,
    frame_index: u32,
) -> Result<Uint8Array, JsValue> {
    let rgba = generate_color_bars_rgba(width, height, frame_index)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    encode_rgba_i_frame_wasm(width, height, &rgba)
}
