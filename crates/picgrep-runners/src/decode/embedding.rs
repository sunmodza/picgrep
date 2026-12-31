//! The visual fingerprint behind `--similar`.

use super::DecodedImage;

/// `sextant.rem_euclid(6.0)` for the range `-1..=1` that a red hue can have, without its slow division.
pub(crate) fn wrap_hue(sextant: f32) -> f32 {
    if sextant < 0.0 {
        sextant + 6.0
    } else {
        sextant
    }
}

/// Computes a fast, deterministic 80-dimensional L2-normalized visual fingerprint combining:
/// - 32-bin saturation-weighted HSV color histogram (captures palette & tone)
/// - 4x4 spatial RGB grid (48 dims — captures composition, layout, sky/ground & object placement)
///
/// Works 100% offline with zero external ML weights for `--similar <image>` ranking.
pub fn compute_visual_embedding(img: &DecodedImage) -> Vec<f32> {
    let mut hist = [0.0f32; 32];
    let mut grid = [0.0f32; 48]; // 4 * 4 * 3
    let mut grid_counts = [0.0f32; 16];

    let w = img.width.max(1) as usize;
    let h = img.height.max(1) as usize;
    // Subsample evenly up to ~128x128 pixels for sub-millisecond speed even on 4K photos
    let step_x = (w / 128).max(1);
    let step_y = (h / 128).max(1);

    let mut y = 0usize;
    while y < h {
        let gy = ((y * 4) / h).min(3);
        let mut x = 0usize;
        while x < w {
            let gx = ((x * 4) / w).min(3);
            let idx = (y * w + x) * 3;
            let r = f32::from(img.rgb[idx]) / 255.0;
            let g = f32::from(img.rgb[idx + 1]) / 255.0;
            let b = f32::from(img.rgb[idx + 2]) / 255.0;

            let cell = gy * 4 + gx;
            grid[cell * 3] += r;
            grid[cell * 3 + 1] += g;
            grid[cell * 3 + 2] += b;
            grid_counts[cell] += 1.0;

            let maxc = r.max(g).max(b);
            let minc = r.min(g).min(b);
            let delta = maxc - minc;
            let sat = if maxc > 1e-6 { delta / maxc } else { 0.0 };
            if sat < 0.14 {
                // 4 grayscale / luminance bins (28..32)
                let vbin = ((maxc * 4.0) as usize).min(3);
                hist[28 + vbin] += 0.5;
            } else {
                // 28 hue bins (0..28) weighted by saturation & brightness
                let mut hue = if delta < 1e-6 {
                    0.0
                } else if (maxc - r).abs() < 1e-6 {
                    wrap_hue((g - b) / delta)
                } else if (maxc - g).abs() < 1e-6 {
                    (b - r) / delta + 2.0
                } else {
                    (r - g) / delta + 4.0
                };
                hue /= 6.0;
                let hbin = ((hue * 28.0) as usize).min(27);
                hist[hbin] += 0.35 + sat;
            }
            x += step_x;
        }
        y += step_y;
    }

    // L2-normalize histogram (weight 0.55) and spatial grid (weight 0.45) separately so both contribute
    let h_norm = hist.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    for v in &mut hist {
        *v = (*v / h_norm) * 0.55;
    }

    for cell in 0..16 {
        let c = grid_counts[cell].max(1.0);
        grid[cell * 3] /= c;
        grid[cell * 3 + 1] /= c;
        grid[cell * 3 + 2] /= c;
    }
    let g_norm = grid.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    for v in &mut grid {
        *v = (*v / g_norm) * 0.45;
    }

    let mut vec = Vec::with_capacity(80);
    vec.extend_from_slice(&hist);
    vec.extend_from_slice(&grid);
    let total_norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    for v in &mut vec {
        *v /= total_norm;
    }
    vec
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_hue_equals_rem_euclid_for_every_red_hue() {
        // Both callers scale bytes to `0..=1` and divide by the spread between the channels.
        let unit = |byte: u8| f32::from(byte) / 255.0;
        for r in 1..=255u8 {
            for g in 0..=r {
                for b in (0..=r).filter(|&b| g.min(b) < r) {
                    let delta = unit(r) - unit(g).min(unit(b));
                    let sextant = (unit(g) - unit(b)) / delta;
                    let expected = sextant.rem_euclid(6.0);
                    assert_eq!(wrap_hue(sextant).to_bits(), expected.to_bits());
                }
            }
        }
    }
}
