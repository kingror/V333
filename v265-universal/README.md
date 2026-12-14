# v265-universal

A 100% pure-Rust, zero-C-dependency, cross-platform H.265 / HEVC codec Cargo workspace (`h265`, `h265enc`, `hevc`).

- **`h265/`**: Pure-Rust H.265 / HEVC bitstream & decoder engine (`#![forbid(unsafe_code)]`), Annex-B / length-prefixed NAL parsing, VPS/SPS/PPS parsing & bounds validation, YUV planar frame management, and overflow-checked BT.601 / BT.709 YUV-to-RGBA8888 / RGB888 / NV12 color conversion.
- **`h265enc/`**: Pure-Rust H.265 / HEVC I-frame encoder (`#![forbid(unsafe_code)]`) generating compliant Annex-B VPS, SPS, PPS, and `IDR_W_RADL` (`I_PCM`) frames with RGBA/YUV420 input support and built-in roundtrip tests against `h265`.
- **`hevc/`**: Cross-platform ABI crate exposing:
  - `c-abi`: Thread-safe opaque C ABI for Windows, Linux, macOS, and iOS (`staticlib` / `cdylib`).
  - `android-jni`: Panic-safe Android JNI bridge (`cdylib`) with 16 KB ELF page alignment.
  - `wasm`: Safe WebAssembly bindings (`wasm-bindgen`, zero `unsafe` code).

## Prerequisites

- Rust toolchain (`rustup` >= 1.78)
- No C compiler, no CMake, no FFmpeg, and no `build.rs` scripts are required.

Run the full workspace unit and roundtrip test suite on your host:

```bash
cargo test --workspace
```

---

## Platform Build Commands

### 1. Linux (`x86_64` / `aarch64`)

```bash
cargo build --release -p hevc --features c-abi
# Output: target/release/libhevc.so and target/release/libhevc.a
```

### 2. Windows (`x86_64-pc-windows-msvc` or `x86_64-pc-windows-gnu`)

```powershell
cargo build --release -p hevc --features c-abi
# Output (MSVC): target\release\hevc.dll, target\release\hevc.dll.lib, target\release\hevc.lib
```

### 3. macOS (`aarch64-apple-darwin` & `x86_64-apple-darwin` Universal Binary)

```bash
rustup target add aarch64-apple-darwin x86_64-apple-darwin
cargo build --release -p hevc --features c-abi --target aarch64-apple-darwin
cargo build --release -p hevc --features c-abi --target x86_64-apple-darwin

lipo -create \
  target/aarch64-apple-darwin/release/libhevc.dylib \
  target/x86_64-apple-darwin/release/libhevc.dylib \
  -output libhevc_universal.dylib
```

### 4. Android (16 KB Page-Aligned `.so` via `cargo-ndk`)

Install targets and `cargo-ndk` (Android NDK is used only as the final ELF linker via `.cargo/config.toml`):

```bash
rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android
cargo install cargo-ndk

cargo ndk \
  -t arm64-v8a \
  -t armeabi-v7a \
  -t x86_64 \
  -P 24 \
  -o ./android-jniLibs \
  build --release -p hevc --no-default-features --features android-jni
```

Verify 16 KB ELF alignment (`Align == 0x4000`) on `arm64-v8a`:

```bash
llvm-readelf -l ./android-jniLibs/arm64-v8a/libhevc.so | grep -A1 LOAD
```

### 5. iOS (`aarch64-apple-ios` & Simulator XCFramework)

```bash
rustup target add aarch64-apple-ios aarch64-apple-ios-sim x86_64-apple-ios

cargo build --release -p hevc --features c-abi --target aarch64-apple-ios
cargo build --release -p hevc --features c-abi --target aarch64-apple-ios-sim
cargo build --release -p hevc --features c-abi --target x86_64-apple-ios

lipo -create \
  target/aarch64-apple-ios-sim/release/libhevc.a \
  target/x86_64-apple-ios/release/libhevc.a \
  -output target/libhevc_sim_universal.a

xcodebuild -create-xcframework \
  -library target/aarch64-apple-ios/release/libhevc.a \
  -library target/libhevc_sim_universal.a \
  -output ./HevcCodec.xcframework
```

### 6. Web / WebAssembly (`wasm32-unknown-unknown`)

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-pack

wasm-pack build hevc --target web --release -- \
  --no-default-features --features wasm
# Output: hevc/pkg/hevc.js and hevc/pkg/hevc_bg.wasm
```
