# v265-universal Cross-Platform Build & Test Makefile
# Created by RORN (Neeraj Ror)

.PHONY: all test check clippy bench cli linux android apple wasm sample clean

all: test

test:
	cargo test --workspace --all-features
	cargo test -p hevc --no-default-features --features c-abi

check:
	cargo check --workspace --all-targets
	cargo check -p hevc --no-default-features --features wasm --target wasm32-unknown-unknown

clippy:
	cargo clippy --workspace --all-targets -- -D warnings

bench:
	cargo bench -p h265
	cargo bench -p hevc
	cargo run --release -p v265-cli --bin v265 -- bench --iterations 15 --width 320 --height 240 --frames 12

cli:
	cargo build --release -p v265-cli --bin v265

linux:
	cargo build --release -p hevc --no-default-features --features c-abi

android:
	bash scripts/build-android.sh ./app/src/main/jniLibs

apple:
	bash scripts/build-apple.sh

wasm:
	wasm-pack build hevc --target web --release -- --no-default-features --features wasm

sample:
	cargo run -p v265-cli --bin v265 -- encode-sample sample_hdr_checksum.hevc --frames 6 --width 326 --height 242 --gop 3 --hdr --checksum --aud --eos
	cargo run -p v265-cli --bin v265 -- inspect sample_hdr_checksum.hevc
	cargo run -p v265-cli --bin v265 -- scrub sample_hdr_checksum.hevc --frame 4 --out sample_frame_4.ppm

clean:
	cargo clean
	rm -rf hevc/pkg sample_hdr_checksum.hevc sample_frame_4.ppm
