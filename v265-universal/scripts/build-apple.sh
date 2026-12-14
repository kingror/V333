#!/usr/bin/env bash
set -euo pipefail

# Build Script for macOS Universal Binary & iOS HevcCodec.xcframework
# Created by RORN (Neeraj Ror) — v265-universal

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

HOST_OS="$(uname -s)"
if [[ "$HOST_OS" != "Darwin" ]]; then
  echo "Error: build-apple.sh requires macOS with Xcode command line tools." >&2
  exit 1
fi

echo "==> Building macOS Universal dynamic library (arm64 + x86_64)..."
cargo build --release -p hevc --features c-abi --target aarch64-apple-darwin
cargo build --release -p hevc --features c-abi --target x86_64-apple-darwin
lipo -create \
  target/aarch64-apple-darwin/release/libhevc.dylib \
  target/x86_64-apple-darwin/release/libhevc.dylib \
  -output target/libhevc_macos_universal.dylib

echo "==> Building iOS device & simulator static libraries..."
cargo build --release -p hevc --features c-abi --target aarch64-apple-ios
cargo build --release -p hevc --features c-abi --target aarch64-apple-ios-sim
cargo build --release -p hevc --features c-abi --target x86_64-apple-ios

lipo -create \
  target/aarch64-apple-ios-sim/release/libhevc.a \
  target/x86_64-apple-ios/release/libhevc.a \
  -output target/libhevc_ios_sim_universal.a

rm -rf "$ROOT_DIR/HevcCodec.xcframework"
xcodebuild -create-xcframework \
  -library target/aarch64-apple-ios/release/libhevc.a -headers hevc/include \
  -library target/libhevc_ios_sim_universal.a -headers hevc/include \
  -output "$ROOT_DIR/HevcCodec.xcframework"

echo "Done:"
echo "  macOS dylib:   $ROOT_DIR/target/libhevc_macos_universal.dylib"
echo "  XCFramework:   $ROOT_DIR/HevcCodec.xcframework"
