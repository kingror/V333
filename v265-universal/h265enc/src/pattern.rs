use crate::error::{H265EncError, Result};

/// Generates an animated RGBA8888 color-bar test frame for deterministic codec verification.
pub fn generate_color_bars_rgba(width: u32, height: u32, frame_index: u32) -> Result<Vec<u8>> {
    if width == 0 || height == 0 || (width & 1) != 0 || (height & 1) != 0 {
        return Err(H265EncError::InvalidInput(
            "test pattern width and height must be non-zero and even".to_string(),
        ));
    }

    let w = usize::try_from(width).map_err(|_| H265EncError::Overflow("width exceeds usize"))?;
    let h = usize::try_from(height).map_err(|_| H265EncError::Overflow("height exceeds usize"))?;
    let total_bytes = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(4))
        .ok_or(H265EncError::Overflow("test pattern buffer overflow"))?;

    const BARS: [[u8; 3]; 8] = [
        [235, 235, 235], // White
        [235, 235, 16],  // Yellow
        [16, 235, 235],  // Cyan
        [16, 235, 16],   // Green
        [235, 16, 235],  // Magenta
        [235, 16, 16],   // Red
        [16, 16, 235],   // Blue
        [16, 16, 16],    // Black
    ];

    let mut rgba = vec![0u8; total_bytes];
    let shift = ((frame_index as usize) * 8) % w;
    let bar_h = (h * 3) / 4;

    for row in 0..h {
        let out_row = &mut rgba[row * w * 4..(row + 1) * w * 4];
        for col in 0..w {
            let shifted_x = (col + shift) % w;
            let [r, g, b] = if row < bar_h {
                let bar_idx = (shifted_x * BARS.len()) / w;
                BARS[bar_idx]
            } else {
                let luma = ((shifted_x * 255) / w.max(1)) as u8;
                [luma, luma.wrapping_add(40), 255 - luma]
            };
            let px = col * 4;
            out_row[px] = r;
            out_row[px + 1] = g;
            out_row[px + 2] = b;
            out_row[px + 3] = 255;
        }
    }

    Ok(rgba)
}
