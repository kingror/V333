#!/usr/bin/env bash
set -euo pipefail

# Build & 16 KB ELF Page-Alignment Verification Script for Android
# Created by RORN (Neeraj Ror) — v265-universal

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-$ROOT_DIR/android-jniLibs}"
MIN_API="${ANDROID_API_LEVEL:-24}"

if ! command -v cargo-ndk >/dev/null 2>&1; then
  echo "Error: cargo-ndk is required. Install with: cargo install cargo-ndk" >&2
  exit 1
fi

cd "$ROOT_DIR"

echo "==> Building 16 KB page-aligned libhevc.so for Android (API >= $MIN_API)..."
cargo ndk \
  -t arm64-v8a \
  -t armeabi-v7a \
  -t x86_64 \
  -t x86 \
  -P "$MIN_API" \
  -o "$OUT_DIR" \
  build --release -p hevc --no-default-features --features android-jni

SO_ARM64="$OUT_DIR/arm64-v8a/libhevc.so"
if command -v llvm-objdump >/dev/null 2>&1; then
  echo "==> Verifying 16 KB ELF LOAD segment alignment on arm64-v8a (llvm-objdump)..."
  LOAD_OUT="$(llvm-objdump -p "$SO_ARM64" | grep LOAD || true)"
  echo "$LOAD_OUT"
  if ! echo "$LOAD_OUT" | grep -q "2\*\*14"; then
    echo "Error: 16 KB alignment (2**14) missing on $SO_ARM64" >&2
    exit 1
  fi
elif command -v readelf >/dev/null 2>&1; then
  echo "==> Verifying 16 KB ELF LOAD segment alignment on arm64-v8a (readelf)..."
  LOAD_OUT="$(readelf -l "$SO_ARM64" | grep -A1 LOAD || true)"
  echo "$LOAD_OUT"
  if ! echo "$LOAD_OUT" | grep -qi "0x4000"; then
    echo "Error: 16 KB alignment (0x4000) missing on $SO_ARM64" >&2
    exit 1
  fi
fi

echo "Done. Native Android libraries written to: $OUT_DIR"
