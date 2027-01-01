use std::path::Path;

use image::{Rgb, RgbImage};
use picgrep_core::BoundingBox;

use crate::error::EngineError;
use crate::MatchRecord;

/// Options for rendering a `--contact-sheet` image grid (FR-5.4).
#[derive(Debug, Clone)]
pub struct ContactSheetOptions {
    pub tile_width: u32,
    pub tile_height: u32,
    pub columns: Option<u32>,
    pub draw_boxes: bool,
    pub draw_labels: bool,
    pub padding: u32,
}

impl Default for ContactSheetOptions {
    fn default() -> Self {
        Self {
            tile_width: 320,
            tile_height: 240,
            columns: None,
            draw_boxes: true,
            draw_labels: true,
            padding: 8,
        }
    }
}

/// Renders matched images into a single labeled contact sheet grid (JPEG/PNG).
pub fn generate_contact_sheet(
    matches: &[MatchRecord],
    output_path: &Path,
    opts: &ContactSheetOptions,
) -> Result<(), EngineError> {
    if matches.is_empty() {
        return Err(EngineError::ContactSheet(
            "cannot generate contact sheet with 0 matched images".into(),
        ));
    }

    let count = matches.len() as u32;
    let cols = opts
        .columns
        .unwrap_or_else(|| (count as f32).sqrt().ceil() as u32)
        .clamp(1, 6)
        .min(count);
    let rows = count.div_ceil(cols);

    let caption_h = if opts.draw_labels { 24u32 } else { 0u32 };
    let cell_w = opts.tile_width;
    let cell_h = opts.tile_height + caption_h;
    let pad = opts.padding;

    let canvas_w = cols * cell_w + (cols + 1) * pad;
    let canvas_h = rows * cell_h + (rows + 1) * pad;
    let mut canvas = RgbImage::from_pixel(canvas_w, canvas_h, Rgb([24, 24, 28]));

    const BOX_COLORS: [[u8; 3]; 6] = [
        [255, 80, 80],
        [80, 220, 120],
        [80, 170, 255],
        [255, 200, 60],
        [220, 100, 255],
        [60, 230, 220],
    ];

    for (idx, rec) in matches.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let ox = pad + col * (cell_w + pad);
        let oy = pad + row * (cell_h + pad);

        // Fill tile background
        fill_rect(
            &mut canvas,
            ox,
            oy,
            cell_w,
            opts.tile_height,
            Rgb([36, 36, 42]),
        );

        if let Ok(decoded) = picgrep_runners::decode_image_file(&rec.path) {
            if let Ok((tile_rgb, lb)) =
                picgrep_runners::letterbox_rgb(&decoded, opts.tile_width, opts.tile_height)
            {
                for y in 0..opts.tile_height {
                    for x in 0..opts.tile_width {
                        let base = ((y * opts.tile_width + x) * 3) as usize;
                        canvas.put_pixel(
                            ox + x,
                            oy + y,
                            Rgb([tile_rgb[base], tile_rgb[base + 1], tile_rgb[base + 2]]),
                        );
                    }
                }

                if opts.draw_boxes {
                    for (bi, mbox) in rec.matched_boxes.iter().enumerate() {
                        let color = Rgb(BOX_COLORS[bi % BOX_COLORS.len()]);
                        let rect = map_box_to_tile(mbox.bbox, &lb);
                        draw_rect_outline(
                            &mut canvas,
                            ox + rect.0,
                            oy + rect.1,
                            rect.2,
                            rect.3,
                            2,
                            color,
                        );
                        if opts.draw_labels {
                            let tag = format!("{} {:.0}%", mbox.label, mbox.conf * 100.0);
                            let tx = (ox + rect.0 + 2).min(ox + cell_w.saturating_sub(8));
                            let ty =
                                (oy + rect.1 + 2).min(oy + opts.tile_height.saturating_sub(11));
                            let pill_w = ((tag.chars().count() as u32) * 6 + 4)
                                .min((ox + cell_w).saturating_sub(tx));
                            fill_rect(
                                &mut canvas,
                                tx.saturating_sub(1),
                                ty.saturating_sub(1),
                                pill_w,
                                10,
                                Rgb([16, 16, 20]),
                            );
                            draw_text_5x7(&mut canvas, tx + 1, ty, &tag, color);
                        }
                    }
                }
            }
        }

        if opts.draw_labels {
            let cap_y = oy + opts.tile_height;
            fill_rect(&mut canvas, ox, cap_y, cell_w, caption_h, Rgb([18, 18, 22]));
            let fname = rec
                .path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| rec.path.display().to_string());
            let max_chars = ((cell_w.saturating_sub(8)) / 6) as usize;
            let truncated = if fname.chars().count() > max_chars && max_chars > 3 {
                let kept: String = fname.chars().take(max_chars - 3).collect();
                format!("{kept}...")
            } else {
                fname
            };
            draw_text_5x7(
                &mut canvas,
                ox + 4,
                cap_y + 8,
                &truncated,
                Rgb([235, 235, 240]),
            );
        }
    }

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    canvas.save(output_path).map_err(|e| {
        EngineError::ContactSheet(format!("failed to save `{}`: {e}", output_path.display()))
    })?;
    Ok(())
}

fn map_box_to_tile(bbox: BoundingBox, lb: &picgrep_runners::LetterboxInfo) -> (u32, u32, u32, u32) {
    let x1 = (bbox.x1 * lb.orig_w as f32 * lb.scale + lb.pad_x)
        .round()
        .clamp(0.0, (lb.target_w.saturating_sub(1)) as f32) as u32;
    let y1 = (bbox.y1 * lb.orig_h as f32 * lb.scale + lb.pad_y)
        .round()
        .clamp(0.0, (lb.target_h.saturating_sub(1)) as f32) as u32;
    let x2 = (bbox.x2 * lb.orig_w as f32 * lb.scale + lb.pad_x)
        .round()
        .clamp((x1 + 1) as f32, lb.target_w as f32) as u32;
    let y2 = (bbox.y2 * lb.orig_h as f32 * lb.scale + lb.pad_y)
        .round()
        .clamp((y1 + 1) as f32, lb.target_h as f32) as u32;
    (x1, y1, x2 - x1, y2 - y1)
}

fn fill_rect(img: &mut RgbImage, x: u32, y: u32, w: u32, h: u32, color: Rgb<u8>) {
    let max_x = (x + w).min(img.width());
    let max_y = (y + h).min(img.height());
    for py in y..max_y {
        for px in x..max_x {
            img.put_pixel(px, py, color);
        }
    }
}

fn draw_rect_outline(
    img: &mut RgbImage,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    thickness: u32,
    color: Rgb<u8>,
) {
    if w == 0 || h == 0 {
        return;
    }
    let t = thickness.max(1);
    fill_rect(img, x, y, w, t.min(h), color);
    fill_rect(img, x, y + h.saturating_sub(t), w, t.min(h), color);
    fill_rect(img, x, y, t.min(w), h, color);
    fill_rect(img, x + w.saturating_sub(t), y, t.min(w), h, color);
}

/// Minimal embedded 5x7 uppercase/ASCII bitmap font for crisp dependency-free contact-sheet captions.
fn draw_text_5x7(img: &mut RgbImage, start_x: u32, start_y: u32, text: &str, color: Rgb<u8>) {
    let mut cx = start_x;
    for ch in text.chars() {
        let glyph = glyph_5x7(ch.to_ascii_uppercase());
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..5u32 {
                if (bits >> (4 - col)) & 1 == 1 {
                    let px = cx + col;
                    let py = start_y + row as u32;
                    if px < img.width() && py < img.height() {
                        img.put_pixel(px, py, color);
                    }
                }
            }
        }
        cx += 6;
        if cx + 5 >= img.width() {
            break;
        }
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' => [
            0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10011, 0b10101, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
        '-' => [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
        '_' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111,
        ],
        ':' => [
            0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000,
        ],
        '%' => [
            0b11001, 0b11010, 0b00100, 0b00100, 0b01011, 0b10011, 0b00000,
        ],
        '/' => [
            0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0b00000,
        ],
        _ => [0b00000; 7],
    }
}

#[cfg(test)]
mod tests {
    use picgrep_runners::LetterboxInfo;

    use super::*;

    /// A 1600x900 photo fills the width of a 320x240 tile, with 30 px of padding above and below.
    const LANDSCAPE: LetterboxInfo = LetterboxInfo {
        target_w: 320,
        target_h: 240,
        scale: 0.2,
        pad_x: 0.0,
        pad_y: 30.0,
        orig_w: 1600,
        orig_h: 900,
    };

    /// An 800x1600 photo fills the height of the tile, with 100 px of padding on both sides.
    const PORTRAIT: LetterboxInfo = LetterboxInfo {
        target_w: 320,
        target_h: 240,
        scale: 0.15,
        pad_x: 100.0,
        pad_y: 0.0,
        orig_w: 800,
        orig_h: 1600,
    };

    #[test]
    fn a_full_image_box_covers_the_photo_but_not_its_padding() {
        let full = BoundingBox::new(0.0, 0.0, 1.0, 1.0);
        assert_eq!(map_box_to_tile(full, &LANDSCAPE), (0, 30, 320, 180));
        assert_eq!(map_box_to_tile(full, &PORTRAIT), (100, 0, 120, 240));
    }

    #[test]
    fn a_box_at_the_right_or_bottom_edge_stays_inside_the_tile() {
        let right = BoundingBox::new(0.75, 0.5, 1.0, 1.0);
        assert_eq!(map_box_to_tile(right, &LANDSCAPE), (240, 120, 80, 90));
        let bottom = BoundingBox::new(0.5, 0.75, 1.0, 1.0);
        assert_eq!(map_box_to_tile(bottom, &PORTRAIT), (160, 180, 60, 60));

        // Even a box without any area is drawn on the last pixel, not past it.
        let corner = BoundingBox::new(1.0, 1.0, 1.0, 1.0);
        assert_eq!(map_box_to_tile(corner, &LANDSCAPE), (319, 210, 1, 1));
        assert_eq!(map_box_to_tile(corner, &PORTRAIT), (220, 239, 1, 1));
    }

    #[test]
    fn no_matches_is_an_error_and_writes_no_file() {
        let tmp = tempfile::tempdir().unwrap();
        let output = tmp.path().join("sheet.png");
        let result = generate_contact_sheet(&[], &output, &ContactSheetOptions::default());
        assert!(matches!(result, Err(EngineError::ContactSheet(_))));
        assert!(!output.exists());
    }

    #[test]
    fn long_names_with_multi_byte_letters_do_not_panic() {
        let tmp = tempfile::tempdir().unwrap();
        let output = tmp.path().join("sheet.png");
        for letter in ["é", "本", "📷"] {
            // Shift by one byte at a time, so the cut lands at every position inside a letter.
            for shift in 0..letter.len() {
                let name = format!("{}{}.jpg", "x".repeat(shift), letter.repeat(80));
                let record = MatchRecord {
                    path: name.into(),
                    blake3: String::new(),
                    similarity_score: None,
                    matched_boxes: Vec::new(),
                    outputs: Default::default(),
                };
                generate_contact_sheet(&[record], &output, &ContactSheetOptions::default())
                    .unwrap();
            }
        }
    }
}
