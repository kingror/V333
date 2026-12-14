use std::env;
use std::fs::File;
use std::io::Read;
use std::process;

use h265::{DecoderConfig, ErrorResilience, HevcDecoder};

fn main() {
    let mut args = env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("Usage: cargo run -p h265 --example decode_hevc -- <input.hevc> [--resilient]");
        process::exit(2);
    };
    let resilient = args.any(|a| a == "--resilient");

    let mut file = File::open(&path).unwrap_or_else(|e| {
        eprintln!("Failed to open '{path}': {e}");
        process::exit(1);
    });

    let mut cfg = DecoderConfig::default();
    if resilient {
        cfg.error_resilience = ErrorResilience::WaitForIrap;
    }

    let mut decoder = HevcDecoder::new(cfg).expect("create decoder");
    let mut buf = [0u8; 4096];
    let mut frame_index = 0usize;

    loop {
        let n = file.read(&mut buf).unwrap_or_else(|e| {
            eprintln!("Read error: {e}");
            process::exit(1);
        });
        if n == 0 {
            break;
        }
        decoder
            .push_annex_b_chunk(&buf[..n], frame_index as i64)
            .unwrap_or_else(|e| {
                eprintln!("Decode error: {e}");
                process::exit(1);
            });
        while let Some(frame) = decoder.pop_frame() {
            let rgba_bytes = frame.rgba_byte_len().unwrap_or(0);
            let hash_status = match decoder.verify_latest_checksum(&frame) {
                Ok(Some(true)) => ", checksum=PASS",
                Ok(Some(false)) => ", checksum=FAIL",
                Ok(None) | Err(_) => "",
            };
            println!(
                "Frame #{frame_index}: {}x{} (bit_depth={}, poc={}, hdr={}, rgba_bytes={rgba_bytes}{hash_status})",
                frame.width, frame.height, frame.bit_depth, frame.poc, frame.is_hdr
            );
            frame_index += 1;
        }
    }

    decoder.flush().expect("flush decoder");
    while let Some(frame) = decoder.pop_frame() {
        let rgba_bytes = frame.rgba_byte_len().unwrap_or(0);
        let hash_status = match decoder.verify_latest_checksum(&frame) {
            Ok(Some(true)) => ", checksum=PASS",
            Ok(Some(false)) => ", checksum=FAIL",
            Ok(None) | Err(_) => "",
        };
        println!(
            "Frame #{frame_index}: {}x{} (bit_depth={}, poc={}, hdr={}, rgba_bytes={rgba_bytes}{hash_status})",
            frame.width, frame.height, frame.bit_depth, frame.poc, frame.is_hdr
        );
        frame_index += 1;
    }

    let stats = decoder.stats();
    println!(
        "Done. frames={}, dropped={}, recovered_errs={}, NALs={}, VPS/SPS/PPS/SEI={}/{}/{}/{}, active={}x{} ({}-bit, profile={}, level={}), eos={}",
        stats.frames_decoded,
        stats.frames_dropped,
        stats.errors_recovered,
        stats.nals_fed,
        stats.vps_count,
        stats.sps_count,
        stats.pps_count,
        stats.sei_count,
        stats.active_width,
        stats.active_height,
        stats.active_bit_depth,
        stats.profile_idc,
        stats.level_idc,
        decoder.eos_reached()
    );
    if let Some(hdr) = stats.hdr_metadata {
        println!("HDR Metadata: {hdr:?}");
    }
}
