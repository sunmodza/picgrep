use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::{fs, process};

use image::{ImageFormat, Rgb, RgbImage};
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

const BACKGROUND: [u8; 3] = [24, 24, 28];
const CAPTION_HEIGHT: u32 = 24;
const MAX_AUTO_COLUMNS: u32 = 6;
const TILE_SIDES: std::ops::RangeInclusive<u32> = 32..=2048;
const MAX_PADDING: u32 = 256;
/// The canvas is held in memory with 3 bytes per pixel.
const MAX_PIXELS: u64 = 500_000_000;

/// Checks a contact sheet before a long search collects its images: the sizes, the file format that the
/// extension of `output_path` stands for, and that a file can be created there. Writes nothing.
pub fn check_contact_sheet(
    output_path: &Path,
    opts: &ContactSheetOptions,
) -> Result<(), EngineError> {
    opts.check()?;
    sheet_format(output_path)?;
    let unusable = |reason: String| {
        EngineError::ContactSheet(format!(
            "cannot write to `{}`: {reason}",
            output_path.display()
        ))
    };
    if output_path.is_dir() {
        return Err(unusable("it is a folder".into()));
    }
    // Missing folders are created later, which only fails if a file is in the way.
    let folders = output_path.ancestors().skip(1);
    match folders.into_iter().find(|f| f.symlink_metadata().is_ok()) {
        Some(folder) if !folder.is_dir() => {
            Err(unusable(format!("`{}` is not a folder", folder.display())))
        }
        _ => Ok(()),
    }
}

impl ContactSheetOptions {
    fn check(&self) -> Result<(), EngineError> {
        let (low, high) = (TILE_SIDES.start(), TILE_SIDES.end());
        for (name, side) in [
            ("tile width", self.tile_width),
            ("tile height", self.tile_height),
        ] {
            if !TILE_SIDES.contains(&side) {
                return Err(EngineError::ContactSheet(format!(
                    "{name} {side} is not between {low} and {high} pixels"
                )));
            }
        }
        if self.padding > MAX_PADDING {
            return Err(EngineError::ContactSheet(format!(
                "padding {} is more than {MAX_PADDING} pixels",
                self.padding
            )));
        }
        Ok(())
    }
}

fn sheet_format(path: &Path) -> Result<ImageFormat, EngineError> {
    ImageFormat::from_path(path)
        .ok()
        .filter(ImageFormat::writing_enabled)
        .ok_or_else(|| {
            EngineError::ContactSheet(format!(
                "`{}` needs an image extension that picgrep can write, e.g. .jpg, .png or .webp",
                path.display()
            ))
        })
}

fn max_side(format: ImageFormat) -> u64 {
    match format {
        ImageFormat::WebP => 16_383,
        ImageFormat::Jpeg | ImageFormat::Gif => 65_535,
        _ => u64::from(u32::MAX),
    }
}

/// Columns, canvas width and canvas height of a sheet with `count` tiles.
fn grid(count: usize, opts: &ContactSheetOptions) -> (u64, u64, u64) {
    let count = count as u64;
    let cols = match opts.columns {
        Some(cols) => u64::from(cols),
        None => ((count as f64).sqrt().ceil() as u64).min(MAX_AUTO_COLUMNS.into()),
    }
    .clamp(1, count.max(1));
    let caption = if opts.draw_labels { CAPTION_HEIGHT } else { 0 };
    let pad = u64::from(opts.padding);
    let side = |tiles: u64, size: u32| tiles * (u64::from(size) + pad) + pad;
    (
        cols,
        side(cols, opts.tile_width),
        side(count.div_ceil(cols), opts.tile_height + caption),
    )
}

fn check_canvas(
    count: usize,
    format: ImageFormat,
    opts: &ContactSheetOptions,
) -> Result<(u32, u32, u32), EngineError> {
    let fits = |count: usize| {
        let (_, width, height) = grid(count, opts);
        width.max(height) <= max_side(format) && width * height <= MAX_PIXELS
    };
    if fits(count) {
        let (cols, width, height) = grid(count, opts);
        return Ok((cols as u32, width as u32, height as u32));
    }
    let (_, width, height) = grid(count, opts);
    // More tiles never make a smaller sheet, so the largest number that fits can be searched for.
    let (mut low, mut high) = (0, count);
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if fits(middle) {
            low = middle;
        } else {
            high = middle;
        }
    }
    let advice = match low {
        0 => "use smaller tiles or fewer columns".to_string(),
        n if max_side(format) < u64::from(u32::MAX) => {
            format!("limit the search to {n} results, or write a .png file, which can be larger")
        }
        n => format!("limit the search to {n} results"),
    };
    let name = format.extensions_str().first().copied().unwrap_or("image");
    Err(EngineError::ContactSheet(format!(
        "a sheet of {count} images ({width} x {height} pixels) is too large for one {name} file; {advice}"
    )))
}

/// Returns `true` if the file at `path` looks like a sheet of this module, or is the empty file that earlier versions
/// left behind when they could not write one. It recognises the outermost pixels, so it also works for old sheets.
///
/// JPEG compresses blocks of 8 pixels, so these pixels only keep one color if the padding is at least 8 (the
/// default). Other formats need a padding of 1.
pub(crate) fn is_contact_sheet(path: &Path) -> bool {
    // JPEG and the palette of GIF change the color a little, but everywhere in the same way. The dark edge of a
    // photo is never that even.
    const TOLERANCE: u8 = 12;
    const SPREAD: u8 = 3;
    if path.metadata().is_ok_and(|file| file.len() == 0) {
        return true;
    }
    let Ok(sheet) = picgrep_runners::decode_image_file_with_limit(path, None) else {
        return false;
    };
    let (width, height) = (sheet.width, sheet.height);
    if width < *TILE_SIDES.start() || height < *TILE_SIDES.start() {
        return false;
    }
    let pixel = |x: u32, y: u32| {
        let at = (y as usize * width as usize + x as usize) * 3;
        [sheet.rgb[at], sheet.rgb[at + 1], sheet.rgb[at + 2]]
    };
    let is_near =
        |a: [u8; 3], b: [u8; 3], most: u8| a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= most);
    let corner = pixel(0, 0);
    let is_frame = |x: u32, y: u32| is_near(pixel(x, y), corner, SPREAD);
    is_near(corner, BACKGROUND, TOLERANCE)
        && (0..width).all(|x| is_frame(x, 0) && is_frame(x, height - 1))
        && (0..height).all(|y| is_frame(0, y) && is_frame(width - 1, y))
}

/// Renders matched images into a single contact sheet. The format follows the extension of `output_path`.
///
/// With `draw_labels` each tile is captioned `#N file name`, where N is the position in `matches`, counted from 1.
/// The number identifies a tile even when the small built-in font cannot show its name: characters outside ASCII
/// appear as boxes.
///
/// An existing file is replaced only once the new sheet is complete. A file in `matches` is never replaced.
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

    opts.check()?;
    let format = sheet_format(output_path)?;
    let (cols, canvas_w, canvas_h) = check_canvas(matches.len(), format, opts)?;
    // Keeps a link in place and recognises a photo under another spelling of its path.
    let target = output_path
        .canonicalize()
        .unwrap_or_else(|_| output_path.to_path_buf());
    let is_target = |rec: &MatchRecord| rec.path.canonicalize().is_ok_and(|p| p == target);
    if target.exists() && matches.iter().any(is_target) {
        return Err(EngineError::ContactSheet(format!(
            "`{}` is one of the matched images; choose another output file, or delete it if it is an old sheet",
            output_path.display()
        )));
    }

    let caption_h = if opts.draw_labels { CAPTION_HEIGHT } else { 0 };
    let cell_w = opts.tile_width;
    let cell_h = opts.tile_height + caption_h;
    let pad = opts.padding;
    let mut canvas = RgbImage::from_pixel(canvas_w, canvas_h, Rgb(BACKGROUND));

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
            let number = format!("#{} ", idx + 1);
            // A narrow tile shows at least the number.
            let max_chars = (((cell_w - 8) / 6) as usize).saturating_sub(number.len());
            let name = if fname.chars().count() <= max_chars {
                fname
            } else if max_chars > 3 {
                let kept: String = fname.chars().take(max_chars - 3).collect();
                format!("{kept}...")
            } else {
                String::new()
            };
            let caption = number + &name;
            draw_text_5x7(
                &mut canvas,
                ox + 4,
                cap_y + 8,
                &caption,
                Rgb([235, 235, 240]),
            );
        }
    }

    let mut bytes = Vec::new();
    canvas
        .write_to(&mut Cursor::new(&mut bytes), format)
        .map_err(|e| save_error(output_path, e))?;
    replace_file(&target, &bytes).map_err(|e| save_error(output_path, e))
}

fn save_error(path: &Path, err: impl std::fmt::Display) -> EngineError {
    EngineError::ContactSheet(format!("failed to save `{}`: {err}", path.display()))
}

/// Writes next to `path` first, so that a full disk leaves the old file as it was.
fn replace_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let folder = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    fs::create_dir_all(folder)?;
    let unfinished: PathBuf = folder.join(format!(".picgrep-sheet-{}.tmp", process::id()));
    let result = fs::write(&unfinished, bytes).and_then(|()| fs::rename(&unfinished, path));
    if result.is_err() {
        let _ = fs::remove_file(&unfinished);
    }
    result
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

/// Draws text with a minimal embedded 5x7 font. Letters are upper case, and characters it does not have are boxes.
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
        '!' => [
            0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100,
        ],
        '"' => [
            0b01010, 0b01010, 0b01010, 0b00000, 0b00000, 0b00000, 0b00000,
        ],
        '#' => [
            0b01010, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0b01010,
        ],
        '$' => [
            0b00100, 0b01111, 0b10100, 0b01110, 0b00101, 0b11110, 0b00100,
        ],
        '&' => [
            0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101,
        ],
        '\'' => [
            0b00100, 0b00100, 0b01000, 0b00000, 0b00000, 0b00000, 0b00000,
        ],
        '(' => [
            0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010,
        ],
        ')' => [
            0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000,
        ],
        '*' => [
            0b00000, 0b00100, 0b10101, 0b01110, 0b10101, 0b00100, 0b00000,
        ],
        '+' => [
            0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000,
        ],
        ',' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b00100, 0b01000,
        ],
        ';' => [
            0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b00100, 0b01000,
        ],
        '<' => [
            0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010,
        ],
        '=' => [
            0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000,
        ],
        '>' => [
            0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000,
        ],
        '?' => [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b00000, 0b00100,
        ],
        '@' => [
            0b01110, 0b10001, 0b10111, 0b10101, 0b10111, 0b10000, 0b01110,
        ],
        '[' => [
            0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110,
        ],
        '\\' => [
            0b10000, 0b01000, 0b00100, 0b00100, 0b00010, 0b00001, 0b00000,
        ],
        ']' => [
            0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110,
        ],
        '^' => [
            0b00100, 0b01010, 0b10001, 0b00000, 0b00000, 0b00000, 0b00000,
        ],
        '`' => [
            0b01000, 0b00100, 0b00010, 0b00000, 0b00000, 0b00000, 0b00000,
        ],
        '{' => [
            0b00011, 0b00100, 0b00100, 0b01000, 0b00100, 0b00100, 0b00011,
        ],
        '|' => [
            0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        '}' => [
            0b11000, 0b00100, 0b00100, 0b00010, 0b00100, 0b00100, 0b11000,
        ],
        '~' => [
            0b00000, 0b00000, 0b01000, 0b10101, 0b00010, 0b00000, 0b00000,
        ],
        c if c.is_whitespace() || c.is_control() => [0; 7],
        _ => [
            0b11111, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11111,
        ],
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

    fn record(path: impl Into<PathBuf>) -> MatchRecord {
        MatchRecord {
            path: path.into(),
            blake3: String::new(),
            similarity_score: None,
            matched_boxes: Vec::new(),
            outputs: Default::default(),
        }
    }

    #[test]
    fn long_names_with_multi_byte_letters_do_not_panic() {
        let tmp = tempfile::tempdir().unwrap();
        let output = tmp.path().join("sheet.png");
        for letter in ["é", "本", "📷"] {
            // Shift by one byte at a time, so the cut lands at every position inside a letter.
            for shift in 0..letter.len() {
                let name = format!("{}{}.jpg", "x".repeat(shift), letter.repeat(80));
                generate_contact_sheet(&[record(name)], &output, &ContactSheetOptions::default())
                    .unwrap();
            }
        }
    }

    #[test]
    fn every_printable_ascii_character_has_its_own_glyph() {
        let missing = glyph_5x7('本');
        assert_ne!(missing, [0; 7]);
        let mut seen = std::collections::HashMap::new();
        for ch in '!'..='~' {
            let glyph = glyph_5x7(ch.to_ascii_uppercase());
            assert!(glyph != [0; 7] && glyph != missing, "{ch}");
            if let Some(other) = seen.insert(glyph, ch.to_ascii_uppercase()) {
                assert_eq!(
                    other,
                    ch.to_ascii_uppercase(),
                    "two characters look the same"
                );
            }
        }
        assert_eq!(glyph_5x7(' '), [0; 7]);
        assert_eq!(glyph_5x7('é'), missing);
    }

    #[test]
    fn captions_start_with_the_number_of_the_result() {
        let tmp = tempfile::tempdir().unwrap();
        let output = tmp.path().join("sheet.png");
        let opts = ContactSheetOptions {
            columns: Some(2),
            ..Default::default()
        };
        // The second name only differs in its number, and a Thai name still shows one.
        let records = [record("แมว.jpg"), record("แมว.jpg")];
        generate_contact_sheet(&records, &output, &opts).unwrap();
        let sheet = image::open(&output).unwrap().to_rgb8();
        let caption = |column: u32, text: &str| {
            let (x, y) = (
                opts.padding + column * (opts.tile_width + opts.padding) + 4,
                opts.padding + opts.tile_height + 8,
            );
            let mut expected = RgbImage::from_pixel(60, 8, Rgb([18, 18, 22]));
            draw_text_5x7(&mut expected, 0, 0, text, Rgb([235, 235, 240]));
            image::imageops::crop_imm(&sheet, x, y, 60, 8).to_image() == expected
        };
        assert!(caption(0, "#1 แมว.jpg"));
        assert!(caption(1, "#2 แมว.jpg"));
    }

    #[test]
    fn unusable_outputs_and_sizes_are_found_before_a_search() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("file");
        fs::write(&file, "x").unwrap();
        let default = ContactSheetOptions::default();
        let new_folder = tmp.path().join("new/folder/sheet.PNG");
        check_contact_sheet(&new_folder, &default).unwrap();
        check_contact_sheet(Path::new("sheet.webp"), &default).unwrap();
        assert!(!new_folder.parent().unwrap().exists());

        for bad in ["sheet", "sheet.txt", "sheet.heic", "", "file/sheet.png"] {
            let err = check_contact_sheet(&tmp.path().join(bad), &default).unwrap_err();
            assert!(matches!(err, EngineError::ContactSheet(_)), "{bad}: {err}");
        }
        for (tile_width, tile_height) in [(0, 240), (320, 31), (4_000_000_000, 240)] {
            let opts = ContactSheetOptions {
                tile_width,
                tile_height,
                ..Default::default()
            };
            assert!(check_contact_sheet(Path::new("a.png"), &opts).is_err());
            let sheet = tmp.path().join("a.png");
            assert!(generate_contact_sheet(&[record("x")], &sheet, &opts).is_err());
        }
    }

    #[test]
    fn a_sheet_that_is_too_large_says_how_many_images_fit_and_keeps_the_old_file() {
        let tmp = tempfile::tempdir().unwrap();
        let output = tmp.path().join("sheet.jpg");
        fs::write(&output, "old sheet").unwrap();
        let records = vec![record("x.jpg"); 1600];
        let opts = ContactSheetOptions::default();
        let err = generate_contact_sheet(&records, &output, &opts).unwrap_err();
        // 240 rows of 272 pixels and 6 columns.
        assert!(err.to_string().contains("1440 results"), "{err}");
        assert!(err.to_string().contains(".png"), "{err}");
        assert_eq!(fs::read(&output).unwrap(), b"old sheet");
        assert_eq!(fs::read_dir(tmp.path()).unwrap().count(), 1);

        let fits = |count| check_canvas(count, ImageFormat::Jpeg, &opts);
        assert!(fits(1440).is_ok() && fits(1441).is_err());
        assert!(check_canvas(usize::MAX >> 16, ImageFormat::Png, &opts).is_err());
    }

    #[test]
    fn a_matched_image_is_never_replaced() {
        let tmp = tempfile::tempdir().unwrap();
        let photo = tmp.path().join("a.png");
        RgbImage::from_pixel(8, 8, Rgb([200, 0, 0]))
            .save(&photo)
            .unwrap();
        let before = fs::read(&photo).unwrap();
        let other_spelling = tmp.path().join(".").join("a.png");
        let opts = ContactSheetOptions::default();
        let err = generate_contact_sheet(&[record(&photo)], &other_spelling, &opts).unwrap_err();
        assert!(err.to_string().contains("one of the matched images"));
        assert_eq!(fs::read(&photo).unwrap(), before);
    }

    #[test]
    fn a_sheet_is_recognised_in_every_size_and_a_dark_photo_is_not_one() {
        let tmp = tempfile::tempdir().unwrap();
        // Strong colors up to the edge of a tile give JPEG the hardest time.
        let photo = tmp.path().join("photo.png");
        let noise = |x: u32, y: u32| {
            let hash = (x * 7919 + y * 104_729 + 13).wrapping_mul(2_654_435_761) >> 24;
            Rgb([0, 1, 2].map(|bit| if hash >> bit & 1 == 1 { 255 } else { 0 }))
        };
        RgbImage::from_fn(90, 60, noise).save(&photo).unwrap();
        let records = vec![record(&photo); 7];
        for (tile_width, tile_height, columns, padding, name) in [
            (250, 150, Some(3), 8, "sheet.jpg"),
            (333, 217, None, 8, "sheet.jpg"),
            (101, 77, Some(2), 9, "sheet.jpg"),
            (64, 65, Some(7), 16, "sheet.jpg"),
            (101, 77, None, 8, "sheet.gif"),
            (101, 77, None, 1, "sheet.png"),
        ] {
            for draw_labels in [true, false] {
                let opts = ContactSheetOptions {
                    tile_width,
                    tile_height,
                    columns,
                    padding,
                    draw_labels,
                    ..Default::default()
                };
                let sheet = tmp.path().join(name);
                generate_contact_sheet(&records, &sheet, &opts).unwrap();
                assert!(is_contact_sheet(&sheet), "{name}: {opts:?}");
            }
        }

        assert!(!is_contact_sheet(&photo));
        let night = tmp.path().join("night.png");
        let dark = |x: u32, y: u32| Rgb(BACKGROUND.map(|c| c + noise(x, y).0[0] / 40));
        RgbImage::from_fn(90, 60, dark).save(&night).unwrap();
        assert!(!is_contact_sheet(&night));
        // An earlier version left an empty file behind when a sheet failed.
        let empty = tmp.path().join("empty.jpg");
        fs::write(&empty, "").unwrap();
        assert!(is_contact_sheet(&empty));
    }

    #[test]
    fn any_number_of_columns_can_be_chosen() {
        let columns = |columns, count| {
            let opts = ContactSheetOptions {
                columns,
                ..Default::default()
            };
            grid(count, &opts).0
        };
        assert_eq!(columns(Some(10), 40), 10);
        assert_eq!(columns(Some(10), 3), 3);
        assert_eq!(columns(Some(0), 3), 1);
        assert_eq!(columns(None, 1000), 6);
        assert_eq!(columns(None, 4), 2);
    }
}
