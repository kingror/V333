# v265-universal

**Created by RORN (Neeraj Ror)**

A 100% pure-Rust, zero-C-dependency, cross-platform H.265 / HEVC codec Cargo workspace (`h265`, `h265enc`, `hevc`, `v265-cli`) designed for effortless builds on **Windows, Linux, macOS, Android (16 KB page aligned), iOS, and Web (WebAssembly)**.

Core codec crates (`h265`, `h265enc`, `v265-cli`, `hevc::facade`, and `hevc::wasm_web`) enforce `#![forbid(unsafe_code)]`, use zero C/C++ toolchains or `build.rs`, and isolate FFI/JNI boundaries strictly inside `hevc/src/{c_api.rs, jni_android.rs}` with checked arithmetic and `std::panic::catch_unwind`.

---

## Workspace Architecture

```text
v265-universal/
├── Cargo.toml                                  # Workspace root (members: h265, h265enc, hevc, v265-cli)
├── Makefile                                    # Cross-platform build/test/bench/cli shortcuts (make test, bench, cli, android, wasm)
├── .cargo/config.toml                          # Global Android 16 KB ELF alignment (-Wl,-z,max-page-size=16384)
├── scripts/
│   ├── build-all.sh                            # Runs workspace tests, bench compile, CLI inspect/scrub, wasm32 & android checks
│   ├── build-android.sh                        # 16 KB ELF-aligned cargo-ndk build + strict 2**14 check
│   ├── build-apple.sh                          # macOS universal .dylib + iOS HevcCodec.xcframework builder
│   └── build-windows.ps1                       # Windows MSVC/GNU test + release DLL build helper
├── h265/                                       # Crate 1: Pure-Rust H.265 decoder (#![forbid(unsafe_code)])
│   ├── benches/decoder_throughput.rs           # Pure-Rust LUT color, SWAR Annex-B & scaler microbenchmarks (`cargo bench -p h265`)
│   ├── src/
│   │   ├── lib.rs                              # Public toolkit re-exports
│   │   ├── error.rs                            # Typed decode/framing/BufferTooSmall errors
│   │   ├── bitreader.rs                        # Unified MSB-first RBSP / Exp-Golomb reader
│   │   ├── nal.rs                              # 2-byte NAL header, SWAR Annex-B span scanner, zero-alloc push_into & RBSP
│   │   ├── hvcc.rs                             # ISO/IEC 14496-15 HEVCDecoderConfigurationRecord parser
│   │   ├── param_sets.rs                       # VPS/SPS/PPS parsers + ParameterSetStore (16 VPS / 16 SPS / 64 PPS)
│   │   ├── slice.rs                            # Zero-alloc RBSP slice segment header summary + H.265 8.3.1 POC tracking
│   │   ├── timeline.rs                         # Random-access TimelineIndex (GOP anchors + cached parameter sets) & FrameScrubber
│   │   ├── cabac.rs                            # ITU-T H.265 9.3 CABAC arithmetic entropy decoder & I_PCM reader
│   │   ├── intra.rs                            # ITU-T H.265 8.4.4.2 35-mode intra predictor & ref smoothing
│   │   ├── inter.rs                            # ITU-T H.265 8.5.3.3 8-tap luma 1/4-pel, 4-tap chroma 1/8-pel & bi-pred
│   │   ├── transform.rs                        # ITU-T H.265 Table 8-10 pure-integer 4x4 DST-VII & 4..32 DCT-II
│   │   ├── deblock.rs                          # ITU-T H.265 8.7.2 bS calculation, beta/tc LUTs, luma/chroma filter
│   │   ├── sao.rs                              # ITU-T H.265 8.7.3 Sample Adaptive Offset (Band & Edge Offset)
│   │   ├── dpb.rs                              # Explicit DPB slots, RPS marking, IRAP flush, POC display reorder
│   │   ├── pool.rs                             # Zero-churn FramePool & reusable OutputSurface
│   │   ├── sei.rs                              # HDR10, RecoveryPoint, DecodedPictureHash (MD5/CRC/Checksum), UUID SEIs
│   │   ├── frame.rs                            # Cropped VideoFrame, strided OutputFormat (incl. P010), picture_checksum
│   │   ├── color.rs                            # Compile-time const BT.601/709/2020 YUV->RGB LUTs & BCE strided RGBA/BGRA/RGB/NV12/I420/P010
│   │   ├── scale.rs                            # Checked fixed-point bilinear frame & RGBA scaler
│   │   └── decoder.rs                          # Stateful HevcDecoder with NoRaslOutputFlag, scratch NAL reuse, pool & EOS
│   ├── examples/decode_hevc.rs                 # Streaming .hevc Annex-B example inspector
│   └── tests/
│       ├── decoder_pipeline.rs                 # Integration tests: BufferTooSmall, P010, SEI checksum & resilience
│       └── resilience_and_edge_cases.rs        # Strided NV12/I420/P010, 1-byte chunker, BitReader, BLA/RASL tests
├── h265enc/                                    # Crate 2: Pure-Rust H.265 multi-frame I_PCM encoder (#![forbid(unsafe_code)])
│   ├── src/{lib,error,bitstream,nal_writer,pattern,encoder}.rs
│   ├── examples/generate_sample.rs             # Multi-frame IDR + TRAIL_R Annex-B .hevc generator (--hdr, --checksum)
│   └── tests/roundtrip_stress.rs               # GOP + AUD + Checksum SEI + EOS 3-byte chunked verification
├── hevc/                                       # Crate 3: Cross-platform Rust facade & ABI crate
│   ├── benches/codec_pipeline.rs               # Pure-Rust encode -> decode -> OutputSurface -> FrameScrubber benchmark
│   ├── include/
│   │   ├── hevc.h                              # C99/Swift header (1:1 with c_api.rs, incl. P010 & hevc_decoder_is_eos)
│   │   ├── hevc.hpp                            # Header-only C++17 RAII wrapper (v265::Decoder)
│   │   └── module.modulemap                    # Clang module map for SwiftPM / Xcode
│   ├── apple/
│   │   ├── Package.swift                       # Swift Package Manager manifest wrapping HevcCodec.xcframework
│   │   └── Sources/V265Hevc/HevcDecoder.swift  # Idiomatic Swift decoder wrapper (auto-grow popFrame, isEosReached)
│   ├── android/
│   │   ├── build.gradle.kts                    # Ready-to-use Android library module (compileSdk 35, 16 KB packaging)
│   │   └── com/v265/hevc/HevcDecoder.kt        # AutoCloseable Kotlin wrapper (direct ByteBuffer zero-copy push/pop)
│   ├── examples/stream_decode.rs               # Streaming HevcStreamDecoder + OutputSurface example
│   ├── src/
│   │   ├── lib.rs                              # Public crate facade & feature-gated ABI modules
│   │   ├── facade.rs                           # High-level zero-unsafe Rust API (decode, HevcStreamDecoder, HevcScrubber)
│   │   ├── c_api.rs                            # Panic-safe C ABI (Windows/Linux/macOS/iOS)
│   │   ├── jni_android.rs                      # Panic-safe Android JNI bridge (zero-copy DirectBuffer + scratch reuse)
│   │   └── wasm_web.rs                         # Zero-unsafe WebAssembly bindings (WasmHevcDecoder + WasmHevcEncoder)
│   └── tests/
│       ├── c_abi_roundtrip.rs                  # C ABI encode -> chunked decode -> BufferTooSmall -> EOS/P010 test
│       └── scrubbing_roundtrip.rs              # Multi-GOP random-access scrubbing parity tests (non-repeating VPS/SPS/PPS)
└── v265-cli/                                   # Crate 4: Zero-dependency pure-Rust CLI (`v265`, #![forbid(unsafe_code)])
    ├── Cargo.toml                              # Binary crate `v265` depending only on h265, h265enc, hevc
    ├── src/
    │   ├── main.rs                             # `v265` binary entry point
    │   ├── lib.rs                              # Reusable CLI library modules
    │   ├── cli.rs                              # Subcommands: inspect, decode, scrub, encode-sample, bench, version
    │   ├── inspect.rs                          # Text & JSON stream/GOP/HDR inspector
    │   ├── export.rs                           # Zero-dependency binary PPM (`P6`) and raw RGBA/RGB/NV12/I420/P010 writer
    │   └── bench.rs                            # Interactive pure-Rust throughput & random-seek latency reporter
    └── tests/cli_e2e.rs                        # End-to-end encode -> inspect -> decode -> scrub -> bench verification
```

---

## Quick Start

### High-Level Rust API & Random-Access Timeline Scrubbing (`hevc`)

```rust
use hevc::{
    index_timeline, scrub_frame_to_surface, HevcScrubber, HevcStreamDecoder, OutputFormat,
    h265::{DecoderConfig, OutputSurface},
};

let mut decoder = HevcStreamDecoder::resilient(3840, 2160)?;
decoder.push_chunk(&annex_b_bytes, 0)?;
decoder.finish()?;

let mut surface = OutputSurface::new();
while decoder.next_into_surface(OutputFormat::Rgba8888, None, &mut surface)? {
    let pixels: &[u8] = surface.active_bytes();
    println!("frame {}x{} pts={} len={}", surface.width, surface.height, surface.pts, pixels.len());
}

// Instant random-access GOP/POC scrubbing (works even when parameter sets don't repeat at every IDR):
let timeline = index_timeline(&annex_b_bytes)?;
let mut scrubber = HevcScrubber::new(DecoderConfig::default())?;
scrubber.scrub_frame_into_surface(&annex_b_bytes, &timeline, 4, OutputFormat::Rgba8888, None, &mut surface)?;
```

### `v265` CLI Tool (`inspect`, `decode`, `scrub`, `encode-sample`, `bench`)

```bash
# Build release CLI binary
cargo build --release -p v265-cli --bin v265

# Generate a multi-GOP cropped HDR + picture_checksum Annex-B clip
cargo run --release -p v265-cli --bin v265 -- encode-sample clip.hevc --frames 12 --width 326 --height 242 --gop 4 --hdr --checksum --aud --eos

# Inspect VPS/SPS/PPS, HDR metadata, keyframes, and GOP byte spans (text or JSON)
cargo run --release -p v265-cli --bin v265 -- inspect clip.hevc
cargo run --release -p v265-cli --bin v265 -- inspect clip.hevc --json

# Random-access scrub frame #7 (or by --poc) directly to a binary PPM image or raw NV12/RGBA
cargo run --release -p v265-cli --bin v265 -- scrub clip.hevc --frame 7 --out frame_7.ppm
cargo run --release -p v265-cli --bin v265 -- scrub clip.hevc --poc 2 --gop 1 --out gop1_poc2.rgba

# Decode all frames to PPM / NV12 / RGBA / P010
cargo run --release -p v265-cli --bin v265 -- decode clip.hevc --format ppm --out-dir ./decoded_frames --resilient

# Run built-in pure-Rust benchmarks (pass a file or omit for auto-generated multi-GOP clip)
cargo run --release -p v265-cli --bin v265 -- bench clip.hevc --iterations 25
cargo bench -p h265
cargo bench -p hevc
```

### Run Full Workspace Tests & Pipeline

```bash
# Run all pure-Rust DSP, CABAC, DPB, SEI, P010, C ABI, GOP scrubbing, & CLI tests
make test

# Or run the full cross-target verification pipeline
bash scripts/build-all.sh
```

---

## Platform Build Commands

### Linux (`x86_64` / `aarch64`)

```bash
cargo build --release -p hevc --features c-abi
# Outputs: target/release/libhevc.so, target/release/libhevc.a, header: hevc/include/hevc.h
```

### Windows (`x86_64-pc-windows-msvc` or `x86_64-pc-windows-gnu`)

```powershell
.\scripts\build-windows.ps1
# Or manually:
cargo build --release -p hevc --features c-abi
# Outputs (MSVC): target\release\hevc.dll, target\release\hevc.dll.lib, target\release\hevc.lib
```

### macOS & iOS (`XCFramework` + SwiftPM)

Run the automated Apple script on macOS to produce both `libhevc_macos_universal.dylib` and `HevcCodec.xcframework` for `hevc/apple/Package.swift`:

```bash
rustup target add aarch64-apple-darwin x86_64-apple-darwin aarch64-apple-ios aarch64-apple-ios-sim x86_64-apple-ios
bash scripts/build-apple.sh
```

### Android (16 KB Page-Aligned `.so` via `cargo-ndk`)

`.cargo/config.toml` applies `-Wl,-z,max-page-size=16384` and `-Wl,-z,common-page-size=16384` to `[target.'cfg(target_os = "android")']`:

```bash
rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android i686-linux-android
cargo install cargo-ndk
bash scripts/build-android.sh ./app/src/main/jniLibs
```

Copy `hevc/android/com/v265/hevc/HevcDecoder.kt` (or import `hevc/android/build.gradle.kts`) into your Android project. Use `pushDirectAuto(directByteBuffer)` with `MediaExtractor.readSampleData` for zero-copy native input and `popRgbaInto(directOut)` for zero-copy output. `scripts/build-android.sh` enforces `align 2**14` / `0x4000` via `llvm-objdump` / `readelf`.

### Web / WebAssembly (`wasm32-unknown-unknown`)

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-pack

wasm-pack build hevc --target web --release -- \
  --no-default-features --features wasm
```

For zero-copy Canvas rendering in WebAssembly, call `decoder.pop_rgba_surface()` and immediately read `new Uint8ClampedArray(wasm.memory.buffer, decoder.surface_ptr, decoder.surface_len)` before invoking any allocating WASM call. Multi-frame encoding is exposed via `WasmHevcEncoder` (`encode_rgba_annex_b`, `encode_rgba_length_prefixed`, `build_hvcc_config`, `finish_eos`).

### C++17 Header-Only Integration

Include `hevc/include/hevc.hpp` alongside `libhevc` for RAII `v265::Decoder` lifetime management, automatic `BufferTooSmall` vector resizing, `v265::Decoder::is_eos()`, `v265::Format::P010`, and `v265::encode_rgba_i_frame`.
