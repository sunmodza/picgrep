use std::fs::{self, File};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicU32, Ordering};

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
const CAPTION_BACKGROUND: [u8; 3] = [18, 18, 22];
const CAPTION_HEIGHT: u32 = 24;
const MAX_AUTO_COLUMNS: u32 = 6;
const TILE_SIDES: std::ops::RangeInclusive<u32> = 32..=2048;
const MAX_PADDING: u32 = 256;
/// The canvas is held in memory with 3 bytes per pixel.
const MAX_PIXELS: u64 = 500_000_000;

/// Checks a contact sheet before a long search collects its images: the sizes, the file format that the
/// extension of `output_path` stands for, and that a file can be created there. For that it creates an empty file next to
/// `output_path`, or an empty folder where a missing one belongs, and deletes it again.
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
    let target = link_target(output_path);
    // Missing folders are created later.
    let folders = target.ancestors().skip(1).map(or_current_folder);
    let Some(folder) = folders.into_iter().find(|f| f.symlink_metadata().is_ok()) else {
        return Ok(());
    };
    if !folder.is_dir() {
        return Err(unusable(format!("`{}` is not a folder", folder.display())));
    }
    let probe = unfinished_file(folder);
    // Files and folders can need different permissions: in `C:\`, normal users may only create folders.
    let is_direct_parent = target.parent().map(or_current_folder) == Some(folder);
    let tried = if is_direct_parent {
        File::create_new(&probe).and_then(|file| {
            drop(file);
            fs::remove_file(&probe)
        })
    } else {
        fs::create_dir(&probe).and_then(|()| fs::remove_dir(&probe))
    };
    tried.map_err(|e| unusable(e.to_string()))
}

/// The file behind a link, so that the link stays in place.
fn link_target(output_path: &Path) -> PathBuf {
    output_path
        .canonicalize()
        .unwrap_or_else(|_| output_path.to_path_buf())
}

fn or_current_folder(folder: &Path) -> &Path {
    if folder.as_os_str().is_empty() {
        Path::new(".")
    } else {
        folder
    }
}

/// A new name in `folder`. Two threads can work on sheets at the same time.
fn unfinished_file(folder: &Path) -> PathBuf {
    static COUNT: AtomicU32 = AtomicU32::new(0);
    let count = COUNT.fetch_add(1, Ordering::Relaxed);
    folder.join(format!(".picgrep-sheet-{}-{count}.tmp", process::id()))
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
    /// How much the pixels of an even edge differ.
    const SPREAD: u8 = 3;
    // Up to v0.3.6 a label could run through the padding on the right, up to the last column but one. JPEG then also
    // changes the last column, but not beside the padding at the top and the caption at the bottom.
    const SPREAD_BESIDE_LABEL: u8 = 96;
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
    let format = ImageFormat::from_path(path).ok();
    // JPEG rounds the color and the palette of GIF changes it, but everywhere in the same way. A screenshot in dark
    // mode can have an even edge, too, so the color must not differ more than that.
    let tolerance = match format {
        Some(ImageFormat::Jpeg) => 1,
        Some(ImageFormat::Gif) => 12,
        _ => 0,
    };
    let corner = pixel(0, 0);
    let is_frame = |x: u32, y: u32| is_near(pixel(x, y), corner, SPREAD);
    let can_hold_label = |y: u32| y >= 8 && y + CAPTION_HEIGHT < height;
    let is_beside_label =
        |y: u32| can_hold_label(y) && is_near(pixel(width - 1, y), corner, SPREAD_BESIDE_LABEL);
    // A sheet with labels has captions. This row of the last one is too far below its text for JPEG to mix them.
    let has_caption = || {
        let mut columns = 16..TILE_SIDES.start() - 8;
        columns.all(|x| is_near(pixel(x, height - 10), CAPTION_BACKGROUND, SPREAD))
    };
    let is_right_edge = || {
        (0..height).all(|y| is_frame(width - 1, y))
            || format == Some(ImageFormat::Jpeg)
                && has_caption()
                && (0..height).all(|y| is_frame(width - 1, y) || is_beside_label(y))
    };
    is_near(corner, BACKGROUND, tolerance)
        && (0..width).all(|x| is_frame(x, 0) && is_frame(x, height - 1))
        && (0..height).all(|y| is_frame(0, y))
        && is_right_edge()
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
    render_contact_sheet(matches, output_path, opts, || false)?.save()
}

/// A finished sheet that is not on the disk yet.
#[derive(Debug)]
pub struct RenderedSheet {
    output_path: PathBuf,
    target: PathBuf,
    bytes: Vec<u8>,
}

impl RenderedSheet {
    /// Writes the file, or replaces an earlier one.
    pub fn save(&self) -> Result<(), EngineError> {
        replace_file(&self.target, &self.bytes).map_err(|e| save_error(&self.output_path, e))
    }
}

/// The slow part of [`generate_contact_sheet`], which writes nothing. `is_cancelled` is asked before each image and
/// ends the work with [`EngineError::Cancelled`].
pub fn render_contact_sheet(
    matches: &[MatchRecord],
    output_path: &Path,
    opts: &ContactSheetOptions,
    is_cancelled: impl Fn() -> bool,
) -> Result<RenderedSheet, EngineError> {
    if matches.is_empty() {
        return Err(EngineError::ContactSheet(
            "cannot generate contact sheet with 0 matched images".into(),
        ));
    }

    opts.check()?;
    let format = sheet_format(output_path)?;
    let (cols, canvas_w, canvas_h) = check_canvas(matches.len(), format, opts)?;
    // This also recognises a photo under another spelling of its path.
    let target = link_target(output_path);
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
        if is_cancelled() {
            return Err(EngineError::Cancelled);
        }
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
                            draw_text_5x7(&mut canvas, tx + 1, ty, ox + cell_w, &tag, color);
                        }
                    }
                }
            }
        }

        if opts.draw_labels {
            let cap_y = oy + opts.tile_height;
            fill_rect(
                &mut canvas,
                ox,
                cap_y,
                cell_w,
                caption_h,
                Rgb(CAPTION_BACKGROUND),
            );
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
                ox + cell_w,
                &caption,
                Rgb([235, 235, 240]),
            );
        }
    }

    let mut bytes = Vec::new();
    canvas
        .write_to(&mut Cursor::new(&mut bytes), format)
        .map_err(|e| save_error(output_path, e))?;
    Ok(RenderedSheet {
        output_path: output_path.to_path_buf(),
        target,
        bytes,
    })
}

fn save_error(path: &Path, err: impl std::fmt::Display) -> EngineError {
    EngineError::ContactSheet(format!("failed to save `{}`: {err}", path.display()))
}

/// Writes next to `path` first, so that a full disk leaves the old file as it was.
fn replace_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let folder = or_current_folder(path.parent().unwrap_or(path));
    fs::create_dir_all(folder)?;
    let unfinished = unfinished_file(folder);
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
/// Nothing is drawn at `end_x` or to the right of it.
fn draw_text_5x7(
    img: &mut RgbImage,
    start_x: u32,
    start_y: u32,
    end_x: u32,
    text: &str,
    color: Rgb<u8>,
) {
    let end_x = end_x.min(img.width());
    let mut cx = start_x;
    for ch in text.chars() {
        let glyph = glyph_5x7(ch.to_ascii_uppercase());
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..5u32 {
                if (bits >> (4 - col)) & 1 == 1 {
                    let px = cx + col;
                    let py = start_y + row as u32;
                    if px < end_x && py < img.height() {
                        img.put_pixel(px, py, color);
                    }
                }
            }
        }
        cx += 6;
        if cx >= end_x {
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
    use picgrep_dsl::MatchedBox;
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
            draw_text_5x7(&mut expected, 0, 0, 60, text, Rgb([235, 235, 240]));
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
        // The check leaves nothing behind.
        assert_eq!(fs::read_dir(tmp.path()).unwrap().count(), 1);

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

    fn label_at(x1: f32, y1: f32) -> MatchedBox {
        MatchedBox {
            package_id: "yolo/coco".into(),
            label: "traffic light with a long name".into(),
            conf: 0.88,
            bbox: BoundingBox::new(x1, y1, 1.0, 1.0),
        }
    }

    #[test]
    fn labels_stay_inside_their_tile_and_the_sheet_is_recognised() {
        let tmp = tempfile::tempdir().unwrap();
        let photo = tmp.path().join("photo.png");
        RgbImage::from_pixel(90, 60, Rgb([200, 210, 220]))
            .save(&photo)
            .unwrap();
        let mut long = record(&photo);
        for (x1, y1) in [
            (0.7, 0.0),
            (0.85, 0.2),
            (0.93, 0.5),
            (0.97, 0.8),
            (0.99, 0.98),
        ] {
            long.matched_boxes.push(label_at(x1, y1));
        }
        for columns in [1, 3] {
            for (tile_width, tile_height) in [(320, 240), (101, 77), (32, 32)] {
                let opts = ContactSheetOptions {
                    tile_width,
                    tile_height,
                    columns: Some(columns),
                    ..Default::default()
                };
                let records = vec![long.clone(); 3];
                for name in ["sheet.jpg", "sheet.png", "sheet.gif", "sheet.webp"] {
                    let sheet = tmp.path().join(name);
                    generate_contact_sheet(&records, &sheet, &opts).unwrap();
                    assert!(is_contact_sheet(&sheet), "{name}: {opts:?}");
                }
                let sheet = image::open(tmp.path().join("sheet.png")).unwrap().to_rgb8();
                for (x, _, pixel) in sheet.enumerate_pixels() {
                    if x % (tile_width + opts.padding) < opts.padding {
                        assert_eq!(pixel.0, BACKGROUND, "column {x}: {opts:?}");
                    }
                }
            }
        }
    }

    /// v0.3.6 ended a label one pixel before the edge of the sheet and not at the edge of its tile.
    #[test]
    fn a_sheet_of_an_earlier_version_is_recognised_although_labels_reach_its_edge() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("sheet.jpg");
        let (tile_height, colors) = (77, [[255, 80, 80], [255, 200, 60], [60, 230, 220]]);
        // JPEG works on blocks of 8 pixels, so the width decides how far a letter spreads.
        for width in 336..344 {
            let height = tile_height + CAPTION_HEIGHT + 16;
            let mut sheet = RgbImage::from_pixel(width, height, Rgb(BACKGROUND));
            fill_rect(&mut sheet, 8, 8, width - 16, tile_height, Rgb([114; 3]));
            let caption = Rgb(CAPTION_BACKGROUND);
            fill_rect(
                &mut sheet,
                8,
                8 + tile_height,
                width - 16,
                CAPTION_HEIGHT,
                caption,
            );
            draw_text_5x7(
                &mut sheet,
                12,
                16 + tile_height,
                width,
                "000000025603.JPG",
                Rgb([235; 3]),
            );
            for (n, y) in (10..tile_height).step_by(8).enumerate() {
                let (x, color) = (width - 30 + n as u32 % 6, Rgb(colors[n % 3]));
                draw_text_5x7(&mut sheet, x, y, width - 1, "MW%8#MW", color);
            }
            sheet.save(&path).unwrap();
            assert!(is_contact_sheet(&path), "{width}");

            // Labels cannot explain a bright edge beside the caption, or in a format that keeps every pixel.
            let as_png = tmp.path().join("screenshot.png");
            fill_rect(&mut sheet, width - 1, 20, 1, 9, Rgb([90; 3]));
            sheet.save(&as_png).unwrap();
            assert!(!is_contact_sheet(&as_png), "{width}");
            fill_rect(&mut sheet, width - 1, height - 20, 1, 9, Rgb([90; 3]));
            sheet.save(&path).unwrap();
            assert!(!is_contact_sheet(&path), "{width}");
        }
    }

    /// A dark page with a light content block. `scrollbar` is its color and how many rows it has.
    fn screenshot(background: [u8; 3], scrollbar: Option<([u8; 3], u32)>) -> RgbImage {
        let mut image = RgbImage::from_pixel(1280, 800, Rgb(background));
        fill_rect(&mut image, 200, 100, 700, 500, Rgb([220, 220, 225]));
        if let Some((color, rows)) = scrollbar {
            fill_rect(&mut image, 1268, 60, 12, rows, Rgb(color));
        }
        image
    }

    #[test]
    fn a_screenshot_in_dark_mode_is_not_a_sheet() {
        let tmp = tempfile::tempdir().unwrap();
        let is_sheet = |image: &RgbImage, name: &str| {
            let path = tmp.path().join(name);
            image.save(&path).unwrap();
            is_contact_sheet(&path)
        };
        for background in [[27, 27, 31], BACKGROUND] {
            for scrollbar in [([90, 90, 94], 300), ([60, 60, 64], 30)] {
                let image = screenshot(background, Some(scrollbar));
                for name in ["a.jpg", "a.png"] {
                    assert!(!is_sheet(&image, name), "{background:?} {scrollbar:?}");
                }
            }
        }
        // Without a scrollbar all four edges are even, but in another color than those of a sheet.
        for background in [[27, 27, 31], [30, 30, 30]] {
            let image = screenshot(background, None);
            for name in ["a.jpg", "a.png"] {
                assert!(!is_sheet(&image, name), "{background:?}");
            }
        }
    }

    #[test]
    fn a_cancelled_sheet_writes_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let output = tmp.path().join("new/sheet.png");
        let records = vec![record("x.jpg"); 3];
        let asked = std::cell::Cell::new(0);
        let is_cancelled = || asked.replace(asked.get() + 1) == 1;
        let opts = ContactSheetOptions::default();
        let result = render_contact_sheet(&records, &output, &opts, is_cancelled);
        assert!(matches!(result, Err(EngineError::Cancelled)));
        assert_eq!(asked.get(), 2);

        let sheet = render_contact_sheet(&records, &output, &opts, || false).unwrap();
        assert!(!output.parent().unwrap().exists());
        sheet.save().unwrap();
        assert!(is_contact_sheet(&output));
    }

    /// Forbids new files in `folder`. Returns `false` if that has no effect, as for root.
    fn forbid_new_files(folder: &Path) -> bool {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(folder, fs::Permissions::from_mode(0o555)).unwrap();
        }
        #[cfg(windows)]
        {
            let icacls = process::Command::new("icacls")
                .arg(folder)
                .args(["/deny", "*S-1-1-0:(WD)"])
                .output()
                .unwrap();
            assert!(icacls.status.success(), "{icacls:?}");
        }
        File::create(folder.join("allowed")).is_err()
    }

    #[test]
    fn a_folder_without_write_permission_is_found_before_a_search() {
        let tmp = tempfile::tempdir().unwrap();
        let folder = tmp.path().join("read-only");
        fs::create_dir(&folder).unwrap();
        if !forbid_new_files(&folder) {
            return;
        }
        let opts = ContactSheetOptions::default();
        let err = check_contact_sheet(&folder.join("sheet.png"), &opts).unwrap_err();
        assert!(err.to_string().contains("cannot write to"), "{err}");
        // On Unix, this folder forbids new folders, too. On Windows they have their own permission, which `C:\` grants.
        let in_new_folder = folder.join("new/sheet.png");
        let checked = check_contact_sheet(&in_new_folder, &opts);
        let saved = generate_contact_sheet(&[record("x.jpg")], &in_new_folder, &opts);
        assert_eq!(checked.is_ok(), cfg!(windows), "{checked:?}");
        assert_eq!(saved.is_ok(), cfg!(windows), "{saved:?}");
        let left: Vec<_> = fs::read_dir(&folder).unwrap().flatten().collect();
        assert_eq!(left.len(), usize::from(cfg!(windows)), "{left:?}");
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
