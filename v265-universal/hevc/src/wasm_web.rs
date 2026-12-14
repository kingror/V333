//! Zero-unsafe WebAssembly bindings (`wasm-bindgen`) for browser and worker environments.

use h265::{ColorMatrix, ColorRange, DecoderConfig, HevcDecoder, NalFraming};
use h265enc::{EncoderConfig, HevcEncoder};
use js_sys::Uint8Array;
use wasm_bindgen::prelude::*;

/// Decoded RGBA8888 frame returned to JavaScript callers.
#[wasm_bindgen]
pub struct WasmDecodedFrame {
    width: u32,
    height: u32,
    pts: f64,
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

    /// Tight RGBA8888 pixel data copied to a fresh JS `Uint8Array`.
    pub fn take_rgba(&self) -> Uint8Array {
        Uint8Array::from(self.rgba.as_slice())
    }
}

/// Stateful pure-Rust H.265 / HEVC decoder exposed to WebAssembly.
#[wasm_bindgen]
pub struct WasmHevcDecoder {
    inner: HevcDecoder,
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
        Ok(Self { inner })
    }

    /// Configures BT.601 vs BT.709 matrix and limited vs full color range.
    pub fn set_color_conversion(&mut self, use_bt709: bool, full_range: bool) {
        let matrix = if use_bt709 {
            ColorMatrix::Bt709
        } else {
            ColorMatrix::Bt601
        };
        let range = if full_range {
            ColorRange::Full
        } else {
            ColorRange::Limited
        };
        self.inner.set_color_conversion(matrix, range);
    }

    /// Pushes an Annex-B byte slice into the decoder.
    pub fn push_annex_b(&mut self, data: &[u8], pts: f64) -> Result<usize, JsValue> {
        let pts_i64 = if pts.is_finite() { pts as i64 } else { 0 };
        self.inner
            .push_stream(data, NalFraming::AnnexB, pts_i64)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Flushes remaining reordered frames at end-of-stream.
    pub fn flush(&mut self) -> Result<(), JsValue> {
        self.inner
            .flush()
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Returns how many decoded frames are currently queued.
    pub fn queued_count(&self) -> usize {
        self.inner.queued_frame_count()
    }

    /// Pops the next decoded frame as RGBA8888, or `undefined` if none is ready.
    pub fn pop_rgba_frame(&mut self) -> Result<Option<WasmDecodedFrame>, JsValue> {
        let Some(frame) = self.inner.pop_frame() else {
            return Ok(None);
        };
        let byte_len = frame
            .rgba_byte_len()
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let mut rgba = vec![0u8; byte_len];
        h265::yuv_to_rgba8888(&frame, ColorMatrix::Bt709, ColorRange::Limited, &mut rgba)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;

        Ok(Some(WasmDecodedFrame {
            width: frame.width,
            height: frame.height,
            pts: frame.pts as f64,
            rgba,
        }))
    }

    /// Resets the decoder and clears all buffered frames.
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Encodes an RGBA8888 frame in WebAssembly into an Annex-B H.265 `Uint8Array`.
#[wasm_bindgen]
pub fn encode_rgba_i_frame_wasm(
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<Uint8Array, JsValue> {
    let mut enc = HevcEncoder::new(EncoderConfig {
        width,
        height,
        repeat_parameter_sets: true,
        full_range: false,
    })
    .map_err(|e| JsValue::from_str(&e.to_string()))?;

    let bytes = enc
        .encode_rgba(rgba)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(Uint8Array::from(bytes.as_slice()))
}
