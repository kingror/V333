#!/usr/bin/env bash
set -euo pipefail

# Cross-Platform Verification & Build Helper for v265-universal
# Created by RORN (Neeraj Ror)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> [1/6] Running pure-Rust workspace unit, SEI, slice, scaler, scrub, & CLI tests..."
cargo test --workspace

echo "==> [2/6] Compiling pure-Rust benchmark harnesses..."
cargo bench --workspace --no-run

echo "==> [3/6] Checking hevc crate across feature combinations..."
cargo check -p hevc --no-default-features --features c-abi
cargo check -p hevc --no-default-features --features android-jni
cargo check -p hevc --no-default-features --features wasm

echo "==> [4/6] Exercising v265 CLI (encode-sample -> inspect -> scrub PPM -> bench)..."
TMP_DIR="$(mktemp -d -t v265_cli_XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT
SAMPLE_FILE="$TMP_DIR/sample.hevc"
SCRUB_PPM="$TMP_DIR/frame_3.ppm"
cargo run -p v265-cli --bin v265 -- encode-sample "$SAMPLE_FILE" --frames 6 --width 326 --height 242 --gop 3 --hdr --checksum --aud --eos
cargo run -p v265-cli --bin v265 -- inspect "$SAMPLE_FILE"
cargo run -p v265-cli --bin v265 -- scrub "$SAMPLE_FILE" --frame 3 --out "$SCRUB_PPM"
cargo run -p v265-cli --bin v265 -- bench "$SAMPLE_FILE" --iterations 2

echo "==> [5/6] Checking WebAssembly build (zero-unsafe wasm feature)..."
if command -v rustup >/dev/null 2>&1 && rustup target list --installed | grep -q "wasm32-unknown-unknown"; then
  cargo check -p hevc --no-default-features --features wasm --target wasm32-unknown-unknown
else
  echo "Skipping wasm32 check (run: rustup target add wasm32-unknown-unknown)"
fi

echo "==> [6/6] Building Android JNI .so (16 KB ELF aligned) if cargo-ndk is installed..."
if command -v cargo-ndk >/dev/null 2>&1; then
  bash "$ROOT_DIR/scripts/build-android.sh" "$ROOT_DIR/android-jniLibs"
else
  echo "Skipping Android cargo-ndk build (cargo-ndk not found in PATH)"
fi

echo "All checks completed."
