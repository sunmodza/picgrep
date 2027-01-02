mod embedding;
mod resize;

use std::fs;
use std::io::Cursor;
use std::mem;
use std::path::{Path, PathBuf};

use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, Rgb, RgbImage, Rgba};
use picgrep_core::{BoundingBox, LetterboxAlign};
use zune_jpeg::JpegDecoder;

pub use self::embedding::compute_visual_embedding;
pub(crate) use self::embedding::wrap_hue;
pub use self::resize::resize_rgb;
use crate::error::RunnerError;

/// Decoded RGB8 image held in memory for inference.
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    /// Packed RGB8 pixel buffer of length `width * height * 3`.
    pub rgb: Vec<u8>,
}

/// Letterbox transformation metadata for mapping model output boxes back to normalized `[0, 1]` coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LetterboxInfo {
    pub target_w: u32,
    pub target_h: u32,
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
    pub orig_w: u32,
    pub orig_h: u32,
}

impl LetterboxInfo {
    /// Maps a pixel point `(x, y)` in letterboxed target coordinates back to normalized original `[0, 1]` coordinates.
    pub fn unmap_point(&self, x: f32, y: f32) -> (f32, f32) {
        let ox = (x - self.pad_x) / self.scale / self.orig_w.max(1) as f32;
        let oy = (y - self.pad_y) / self.scale / self.orig_h.max(1) as f32;
        (ox, oy)
    }

    /// Maps a pixel box `[x1, y1, x2, y2]` in letterboxed target coordinates back to normalized original `[0, 1]` coordinates.
    pub fn unletterbox(&self, x1: f32, y1: f32, x2: f32, y2: f32) -> BoundingBox {
        let ox1 = (x1 - self.pad_x) / self.scale / self.orig_w.max(1) as f32;
        let oy1 = (y1 - self.pad_y) / self.scale / self.orig_h.max(1) as f32;
        let ox2 = (x2 - self.pad_x) / self.scale / self.orig_w.max(1) as f32;
        let oy2 = (y2 - self.pad_y) / self.scale / self.orig_h.max(1) as f32;
        BoundingBox::new(ox1, oy1, ox2, oy2)
    }
}

/// Returns `true` if `path` has a supported camera RAW extension (decoded via embedded JPEG preview).
pub fn is_raw_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "3fr"
            | "arw"
            | "cr2"
            | "cr3"
            | "dng"
            | "erf"
            | "iiq"
            | "mos"
            | "mrw"
            | "nef"
            | "nrw"
            | "orf"
            | "pef"
            | "raf"
            | "rw2"
            | "srw"
    )
}

/// Returns `true` if `path` has an Apple HEIF/HEIC extension.
pub fn is_heic_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(ext.to_ascii_lowercase().as_str(), "heic" | "heif")
}

/// Extensions of the formats that are decoded directly, without a RAW preview or a system converter.
const STANDARD_EXTENSIONS: [&str; 12] = [
    "jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "gif", "pnm", "pbm", "pgm", "ppm",
];

/// Supported image file extensions (JPEG, PNG, WebP, BMP, TIFF, GIF, PNM, HEIC/HEIF, and 16 Camera RAW formats).
pub fn is_supported_image_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    STANDARD_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
        || is_raw_extension(path)
        || is_heic_extension(path)
}

/// Decodes an image file (JPEG via SIMD `zune-jpeg`, PNG/WebP/BMP/TIFF/GIF/PNM via `image`, RAW via embedded preview).
pub fn decode_image_file(path: &Path) -> Result<DecodedImage, RunnerError> {
    decode_image_file_with_limit(path, None)
}

/// Decodes an image file while enforcing an optional maximum megapixel guard (prevents OOM on huge images).
pub fn decode_image_file_with_limit(
    path: &Path,
    max_megapixels: Option<f64>,
) -> Result<DecodedImage, RunnerError> {
    let bytes = fs::read(path).map_err(|e| RunnerError::ImageDecode {
        path: path.to_path_buf(),
        reason: e.to_string(),
    })?;
    decode_image_bytes_with_limit(path, &bytes, max_megapixels)
}

/// Decodes raw image bytes into RGB8. Uses `zune-jpeg` fast path when JPEG magic bytes are present.
pub fn decode_image_bytes(path: &Path, bytes: &[u8]) -> Result<DecodedImage, RunnerError> {
    decode_image_bytes_with_limit(path, bytes, None)
}

/// Decodes raw image bytes into RGB8 with optional megapixel safety guard, Camera RAW embedded preview
/// extraction, and HEIC system-codec fallback.
pub fn decode_image_bytes_with_limit(
    path: &Path,
    bytes: &[u8],
    max_megapixels: Option<f64>,
) -> Result<DecodedImage, RunnerError> {
    decode_image_bytes_reusing(path, bytes, max_megapixels, Vec::new())
}

/// Like [`decode_image_bytes_with_limit`], but decodes JPEGs into the memory of `buffer`.
///
/// The result is upright: an EXIF orientation is applied, so boxes and anchors refer to the image
/// as viewers show it. Transparent pixels are blended over a plain background.
pub fn decode_image_bytes_reusing(
    path: &Path,
    bytes: &[u8],
    max_megapixels: Option<f64>,
    buffer: Vec<u8>,
) -> Result<DecodedImage, RunnerError> {
    let mut buffer = buffer;
    // Shown when no later decoder can read the file either.
    let mut first_error = None;

    // 1. Camera RAW: largest embedded JPEG preview (pure safe Rust, zero C/LibRaw dependency)
    if is_raw_extension(path) {
        match decode_embedded_jpeg(path, bytes, max_megapixels, mem::take(&mut buffer)) {
            Some(Ok(decoded)) => return Ok(decoded),
            Some(Err(e)) if is_limit_error(&e) => return Err(e),
            Some(Err(e)) => first_error = Some(e),
            None => {}
        }
    }

    // 2. Apple HEIC/HEIF. Sync tools also give this extension to converted JPEGs.
    if is_heic_extension(path) && bytes.get(4..8).is_some_and(|b| b == b"ftyp") {
        return decode_heic(path, bytes, max_megapixels, buffer, HEIC_CONVERTER);
    }

    // 3. Fast SIMD JPEG path via zune-jpeg for standard JPEGs (magic 0xFF 0xD8)
    let is_jpeg = bytes.starts_with(&[0xFF, 0xD8]);
    if is_jpeg {
        if !bytes.ends_with(&[0xFF, 0xD9]) && walk_jpeg(bytes).shows_nothing() {
            return Err(decode_error(path, "the JPEG ends before its image data"));
        }
        match decode_jpeg_fast_with_limit(path, bytes, max_megapixels, buffer, None) {
            Ok(decoded) => return Ok(decoded),
            Err(e) if is_limit_error(&e) => return Err(e),
            // CMYK and slightly irregular files need the lenient decoder below.
            Err(_) => {}
        }
    }

    match decode_with_image_crate(path, bytes, max_megapixels) {
        Ok(decoded) => Ok(decoded),
        Err(e) if is_limit_error(&e) => Err(e),
        Err(e) => {
            // Final fallback: TIFF-wrapped RAW container that wasn't named with a RAW extension.
            // A damaged JPEG is not one: its embedded JPEG is only a thumbnail.
            if !is_jpeg && first_error.is_none() {
                if let Some(Ok(decoded)) =
                    decode_embedded_jpeg(path, bytes, max_megapixels, Vec::new())
                {
                    return Ok(decoded);
                }
            }
            Err(first_error.unwrap_or(e))
        }
    }
}

/// Whether `bytes` are a JPEG without its end. The decoders paint whatever is missing in one color and report
/// success, so the caller has to warn that results may be wrong.
pub fn jpeg_is_truncated(bytes: &[u8]) -> bool {
    if !bytes.starts_with(&[0xFF, 0xD8]) || bytes.ends_with(&[0xFF, 0xD9]) {
        return false;
    }
    let layout = walk_jpeg(bytes);
    // Stray bytes between the segments also stop the walk, but the decoders skip them.
    let has_end = || bytes[layout.len..].windows(2).any(|w| w == [0xFF, 0xD9]);
    !layout.complete && !has_end()
}

/// Decodes the formats of the `image` crate, and the JPEGs that `zune-jpeg` refuses.
fn decode_with_image_crate(
    path: &Path,
    bytes: &[u8],
    max_megapixels: Option<f64>,
) -> Result<DecodedImage, RunnerError> {
    let failed = |e: image::ImageError| decode_error(path, e);
    let mut decoder = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| decode_error(path, e))?
        .into_decoder()
        .map_err(failed)?;
    let (width, height) = decoder.dimensions();
    if width == 0 || height == 0 {
        return Err(decode_error(path, "image has zero dimensions"));
    }
    // Both limits are checked before the pixel buffer is allocated.
    check_megapixel_limit(path, width, height, max_megapixels)?;
    image::Limits::default()
        .reserve(decoder.total_bytes())
        .map_err(failed)?;
    // A damaged tag must not cost the image.
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let pixels = DynamicImage::from_decoder(decoder).map_err(failed)?;
    Ok(upright(path, flatten(pixels), orientation))
}

fn decode_error(path: &Path, reason: impl ToString) -> RunnerError {
    RunnerError::ImageDecode {
        path: path.to_path_buf(),
        reason: reason.to_string(),
    }
}

fn is_limit_error(error: &RunnerError) -> bool {
    matches!(error, RunnerError::ImageDecode { reason, .. } if reason.contains("megapixel limit"))
}

/// Turns the pixels the way viewers show them.
fn upright(path: &Path, rgb: RgbImage, orientation: Orientation) -> DecodedImage {
    let mut image = DynamicImage::ImageRgb8(rgb);
    image.apply_orientation(orientation);
    let rgb = image.into_rgb8();
    DecodedImage {
        path: path.to_path_buf(),
        width: rgb.width(),
        height: rgb.height(),
        rgb: rgb.into_raw(),
    }
}

/// Drops the alpha channel by blending over white, the background of most viewers and documents.
/// Content that is itself nearly white (logos, dark-mode text) would vanish there and gets black.
fn flatten(image: DynamicImage) -> RgbImage {
    if !image.color().has_alpha() {
        return image.into_rgb8();
    }
    let rgba = image.into_rgba8();
    let (mut light, mut weight) = (0u64, 0u64);
    for Rgba([r, g, b, a]) in rgba.pixels() {
        let luma = (299 * u64::from(*r) + 587 * u64::from(*g) + 114 * u64::from(*b)) / 1000;
        light += luma * u64::from(*a);
        weight += u64::from(*a);
    }
    const NEARLY_WHITE: u64 = 200;
    let background = if weight > 0 && light > NEARLY_WHITE * weight {
        0u32
    } else {
        255
    };
    let mut rgb = RgbImage::new(rgba.width(), rgba.height());
    for (Rgb(out), Rgba([r, g, b, a])) in rgb.pixels_mut().zip(rgba.pixels()) {
        let a = u32::from(*a);
        *out =
            [*r, *g, *b].map(|c| ((u32::from(c) * a + background * (255 - a) + 127) / 255) as u8);
    }
    rgb
}

fn check_megapixel_limit(
    path: &Path,
    width: u32,
    height: u32,
    max_megapixels: Option<f64>,
) -> Result<(), RunnerError> {
    let Some(max_mp) = max_megapixels.filter(|&max_mp| max_mp > 0.0) else {
        return Ok(());
    };
    let mp = (f64::from(width) * f64::from(height)) / 1_000_000.0;
    if mp > max_mp {
        return Err(decode_error(
            path,
            format!(
                "image dimensions {width}x{height} ({mp:.1} MP) exceed megapixel limit ({max_mp:.1} MP)"
            ),
        ));
    }
    Ok(())
}

/// Scans a Camera RAW container (DNG, CR2, CR3, NEF, ARW, ORF, RAF, RW2, etc.) for embedded
/// standard JPEG previews and returns the one with the most pixels.
pub fn extract_largest_embedded_jpeg(bytes: &[u8]) -> Option<&[u8]> {
    embedded_jpegs(bytes).into_iter().next()
}

/// Decodes the largest embedded JPEG that works and fits the limit. `None` if there is none at all.
fn decode_embedded_jpeg(
    path: &Path,
    bytes: &[u8],
    max_megapixels: Option<f64>,
    mut buffer: Vec<u8>,
) -> Option<Result<DecodedImage, RunnerError>> {
    // Many cameras write the orientation only into the container.
    let container_orientation = container_orientation(bytes);
    let mut error: Option<RunnerError> = None;
    for jpeg in embedded_jpegs(bytes) {
        let buffer = mem::take(&mut buffer);
        match decode_jpeg_fast_with_limit(path, jpeg, max_megapixels, buffer, container_orientation)
        {
            Ok(decoded) => return Some(Ok(decoded)),
            // The limit is what the user can change, so that error wins.
            Err(e) if error.as_ref().is_some_and(is_limit_error) && !is_limit_error(&e) => {}
            Err(e) => error = Some(e),
        }
    }
    error.map(Err)
}

/// The orientation in the header of a Camera RAW file. Most of them are TIFF files.
fn container_orientation(bytes: &[u8]) -> Option<Orientation> {
    // The first directory of the formats below is near the start.
    let header = &bytes[..bytes.len().min(1 << 16)];
    // Canon CR3 is an ISO media file with a TIFF block in its `CMT1` box.
    if header.get(4..12) == Some(b"ftypcrx ") {
        let at = header.windows(6).position(|w| w == b"CMT1II")?;
        return Orientation::from_exif_chunk(&header[at + 4..]);
    }
    let standard: &[u8] = match header.get(..4)? {
        // Olympus and Panasonic write their own number into an otherwise normal TIFF header.
        b"IIRO" | b"IIRS" | b"IIU\0" => b"II*\0",
        b"MMOR" => b"MM\0*",
        _ => return Orientation::from_exif_chunk(bytes),
    };
    Orientation::from_exif_chunk(&[standard, &header[4..]].concat())
}

/// The complete JPEG previews inside `bytes`, those with the most pixels first.
fn embedded_jpegs(bytes: &[u8]) -> Vec<&[u8]> {
    let mut found: Vec<(u64, &[u8])> = Vec::new();
    // Crafted files can hold many starts that share one long tail without an end.
    let mut wasted = bytes.len().saturating_mul(4);
    let mut i = 0usize;
    while i + 3 < bytes.len() {
        if bytes[i..].starts_with(&[0xFF, 0xD8, 0xFF]) {
            let jpeg = walk_jpeg(&bytes[i..]);
            if jpeg.complete {
                if jpeg.pixels > 0 && jpeg.len >= 128 {
                    found.push((jpeg.pixels, &bytes[i..i + jpeg.len]));
                }
                i += jpeg.len;
                continue;
            }
            match wasted.checked_sub(jpeg.len) {
                Some(rest) => wasted = rest,
                None => break,
            }
        }
        i += 1;
    }
    found.sort_by_key(|&(pixels, jpeg)| std::cmp::Reverse((pixels, jpeg.len())));
    found.into_iter().map(|(_, jpeg)| jpeg).collect()
}

/// What the markers of a JPEG say about it.
#[derive(Debug, Default)]
struct JpegLayout {
    /// Bytes up to and including the end marker, or up to where the walk failed.
    len: usize,
    /// Whether the end marker was reached.
    complete: bool,
    /// Whether the bytes ran out before the end marker.
    cut: bool,
    /// Width times height, or 0 when the coding is not one that previews use. The sensor data of
    /// some RAW formats is a lossless JPEG, which no normal decoder reads.
    pixels: u64,
    /// Bytes of coded image data.
    scan_bytes: usize,
}

impl JpegLayout {
    /// Whether a cut JPEG has too little image data to show anything of the picture. A small or plain image needs
    /// few bytes, but at least one bit for each block of 8x8 pixels.
    fn shows_nothing(&self) -> bool {
        const FEW_BYTES: usize = 64;
        let blocks = (self.pixels / 64).max(1);
        self.cut && self.scan_bytes < FEW_BYTES && (self.scan_bytes as u64) * 8 < blocks
    }
}

/// Walks a JPEG from its start marker, stepping over each segment by its length, so the end of an
/// embedded EXIF thumbnail is not taken for the end of the image.
fn walk_jpeg(bytes: &[u8]) -> JpegLayout {
    let mut jpeg = JpegLayout::default();
    let mut pos = 2usize;
    loop {
        jpeg.len = pos.min(bytes.len());
        // Any number of 0xFF bytes may stand before the marker itself.
        if bytes.get(pos).is_some_and(|&byte| byte != 0xFF) {
            return jpeg;
        }
        while bytes.get(pos) == Some(&0xFF) {
            pos += 1;
        }
        let Some(&marker) = bytes.get(pos) else {
            jpeg.cut = true;
            return jpeg;
        };
        pos += 1;
        match marker {
            0xD9 => {
                jpeg.len = pos;
                jpeg.complete = true;
                return jpeg;
            }
            // Restart markers belong inside image data, and a new start means another image.
            0x00 | 0xD0..=0xD8 => return jpeg,
            _ => {}
        }
        let Some(&[high, low]) = bytes.get(pos..pos + 2) else {
            jpeg.cut = true;
            return jpeg;
        };
        let size = usize::from(u16::from_be_bytes([high, low]));
        if size < 2 {
            return jpeg;
        }
        // Baseline, extended and progressive frames: precision, height, width.
        if matches!(marker, 0xC0..=0xC2) {
            if let Some(&[h1, h2, w1, w2]) = bytes.get(pos + 3..pos + 7) {
                let side = |bytes| u64::from(u16::from_be_bytes(bytes));
                jpeg.pixels = side([h1, h2]) * side([w1, w2]);
            }
        }
        pos += size;
        if marker == 0xDA {
            let start = pos;
            while pos < bytes.len()
                && (bytes[pos] != 0xFF || matches!(bytes.get(pos + 1), Some(0x00 | 0xD0..=0xD7)))
            {
                pos += 1;
            }
            jpeg.scan_bytes += pos.saturating_sub(start);
        }
    }
}

/// Converters for HEIC/HEIF images: part of macOS, or from `libheif`.
const HEIC_CONVERTER: &str = if cfg!(target_os = "macos") {
    "sips"
} else {
    "heif-convert"
};

/// Decodes a HEIC/HEIF image with the system converter `program`.
fn decode_heic(
    path: &Path,
    bytes: &[u8],
    max_megapixels: Option<f64>,
    buffer: Vec<u8>,
    program: &str,
) -> Result<DecodedImage, RunnerError> {
    // The converter decodes all pixels, so the limit has to be checked before it runs.
    if let Some((width, height)) = heif_dimensions(bytes) {
        check_megapixel_limit(path, width, height, max_megapixels)?;
    }
    let Some(converted) = convert_heic_to_jpeg(path, program) else {
        return Err(decode_error(
            path,
            "HEIC/HEIF decoding requires macOS `sips` or `heif-convert` (libheif) on PATH",
        ));
    };
    // Some converters turn the pixels but keep the old tag, so the tag cannot be trusted here.
    let (pixels, _) = decode_jpeg_pixels(path, &converted, max_megapixels, buffer)?;
    Ok(upright(path, pixels, Orientation::NoTransforms))
}

/// The largest image size (`ispe` property) in the HEIF header. Tiled images have several.
fn heif_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let number = |at: usize| {
        let bytes: [u8; 4] = bytes.get(at..at + 4)?.try_into().ok()?;
        Some(u32::from_be_bytes(bytes))
    };
    let mut pos = 0usize;
    while bytes.get(pos + 4..pos + 8)? != b"meta" {
        let size = number(pos)? as usize;
        // Sizes 0 and 1 mean "to the end" and "64 bits": no header box needs them.
        pos = pos.checked_add(size.max(8))?;
    }
    let end = pos.saturating_add(number(pos)? as usize).min(bytes.len());
    let header = bytes.get(pos..end)?;
    header
        .windows(8)
        .enumerate()
        .filter(|(_, window)| *window == b"ispe\0\0\0\0")
        .filter_map(|(at, _)| Some((number(pos + at + 8)?, number(pos + at + 12)?)))
        .max_by_key(|&(width, height)| u64::from(width) * u64::from(height))
}

fn convert_heic_to_jpeg(path: &Path, program: &str) -> Option<Vec<u8>> {
    // A folder only this user can open: a known name in a shared folder could be a planted link.
    let mut builder = tempfile::Builder::new();
    builder.prefix("picgrep-heic-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(fs::Permissions::from_mode(0o700));
    }
    let dir = builder.tempdir().ok()?;
    let output = dir.path().join("converted.jpg");
    let input = converter_argument(path);

    let mut command = std::process::Command::new(program);
    if cfg!(target_os = "macos") {
        command.args(["-s", "format", "jpeg"]);
        command.arg(input).arg("--out").arg(&output);
    } else {
        command.arg(input).arg(&output);
    }
    let status = command
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .ok()?;
    if !status.success() {
        return None;
    }
    fs::read(&output).ok()
}

/// A relative path may start with `-`, which the converter would read as an option.
fn converter_argument(path: &Path) -> PathBuf {
    if path.is_relative() {
        Path::new(".").join(path)
    } else {
        path.to_path_buf()
    }
}

/// The decoder leaves the rest of a damaged image unwritten, so old pixels must not remain here.
fn zeroed(mut buffer: Vec<u8>, len: usize) -> Vec<u8> {
    if buffer.capacity() < len {
        return vec![0; len];
    }
    buffer.clear();
    buffer.resize(len, 0);
    buffer
}

/// Decodes a JPEG and turns it upright. Its own EXIF orientation wins over `container_orientation`.
fn decode_jpeg_fast_with_limit(
    path: &Path,
    bytes: &[u8],
    max_megapixels: Option<f64>,
    buffer: Vec<u8>,
    container_orientation: Option<Orientation>,
) -> Result<DecodedImage, RunnerError> {
    let (pixels, own_orientation) = decode_jpeg_pixels(path, bytes, max_megapixels, buffer)?;
    let orientation = own_orientation
        .or(container_orientation)
        .unwrap_or(Orientation::NoTransforms);
    Ok(upright(path, pixels, orientation))
}

/// The stored pixels of a JPEG and the orientation its EXIF data names.
fn decode_jpeg_pixels(
    path: &Path,
    bytes: &[u8],
    max_megapixels: Option<f64>,
    buffer: Vec<u8>,
) -> Result<(RgbImage, Option<Orientation>), RunnerError> {
    let failed = |reason: String| decode_error(path, reason);
    let mut decoder = JpegDecoder::new(bytes);
    decoder
        .decode_headers()
        .map_err(|e| failed(format!("{e:?}")))?;
    let info = decoder
        .info()
        .ok_or_else(|| failed("missing JPEG info".into()))?;
    let width = u32::from(info.width);
    let height = u32::from(info.height);
    check_megapixel_limit(path, width, height, max_megapixels)?;
    let orientation = decoder
        .exif()
        .and_then(|exif| Orientation::from_exif_chunk(exif));
    let size = decoder.output_buffer_size();
    let mut pixels = zeroed(
        buffer,
        size.ok_or_else(|| failed("missing JPEG info".into()))?,
    );
    decoder
        .decode_into(&mut pixels)
        .map_err(|e| failed(format!("{e:?}")))?;
    if pixels.len() == (width as usize) * (height as usize) {
        pixels = pixels.into_iter().flat_map(|g| [g, g, g]).collect();
    }
    // `from_raw` would also accept a longer buffer, which holds another color space.
    if pixels.len() != (width as usize) * (height as usize) * 3 {
        return Err(failed("non-RGB JPEG color space; falling back".into()));
    }
    let rgb = RgbImage::from_raw(width, height, pixels)
        .ok_or_else(|| failed("missing JPEG pixels".into()))?;
    Ok((rgb, orientation))
}

/// Letterboxes an RGB8 image into `(target_w, target_h)` preserving aspect ratio with centered 114 gray padding.
pub fn letterbox_rgb(
    img: &DecodedImage,
    target_w: u32,
    target_h: u32,
) -> Result<(Vec<u8>, LetterboxInfo), RunnerError> {
    letterbox_rgb_with_options(img, target_w, target_h, 114, LetterboxAlign::Center)
}

/// Letterboxes an RGB8 image with configurable `pad_value` and alignment (`Center` for YOLOv8, `TopLeft` for YOLOX).
pub fn letterbox_rgb_with_options(
    img: &DecodedImage,
    target_w: u32,
    target_h: u32,
    pad_value: u8,
    align: LetterboxAlign,
) -> Result<(Vec<u8>, LetterboxInfo), RunnerError> {
    // A manifest with an input side of 0 would otherwise panic below.
    let (target_w, target_h) = (target_w.max(1), target_h.max(1));
    let scale_w = target_w as f32 / img.width.max(1) as f32;
    let scale_h = target_h as f32 / img.height.max(1) as f32;
    let scale = scale_w.min(scale_h);

    let new_w = ((img.width as f32 * scale).round() as u32).clamp(1, target_w);
    let new_h = ((img.height as f32 * scale).round() as u32).clamp(1, target_h);
    let resized = resize_rgb(img, new_w, new_h)?;

    let (pad_x, pad_y) = match align {
        LetterboxAlign::Center => ((target_w - new_w) / 2, (target_h - new_h) / 2),
        LetterboxAlign::TopLeft => (0, 0),
    };
    let mut canvas = vec![pad_value; (target_w as usize) * (target_h as usize) * 3];

    for y in 0..new_h {
        let src_row_start = (y as usize) * (new_w as usize) * 3;
        let dst_row_start = (((y + pad_y) as usize) * (target_w as usize) + (pad_x as usize)) * 3;
        let row_bytes = (new_w as usize) * 3;
        canvas[dst_row_start..dst_row_start + row_bytes]
            .copy_from_slice(&resized[src_row_start..src_row_start + row_bytes]);
    }

    Ok((
        canvas,
        LetterboxInfo {
            target_w,
            target_h,
            scale,
            pad_x: pad_x as f32,
            pad_y: pad_y as f32,
            orig_w: img.width,
            orig_h: img.height,
        },
    ))
}

/// Resizes an image preserving aspect ratio (limiting max side to `max_side`) and right/bottom-pads to multiples of 32
/// for DBNet / RapidOCR PP-OCRv4 `det.onnx`. Returns `(rgb_canvas, padded_w, padded_h, valid_w, valid_h)`.
pub fn resize_pad_multiple_32(
    img: &DecodedImage,
    max_side: u32,
) -> Result<(Vec<u8>, u32, u32, u32, u32), RunnerError> {
    let longest = img.width.max(img.height).max(1);
    let ratio = if longest > max_side {
        max_side as f32 / longest as f32
    } else {
        1.0
    };
    let valid_w = ((img.width as f32 * ratio).round() as u32).max(1);
    let valid_h = ((img.height as f32 * ratio).round() as u32).max(1);
    let padded_w = valid_w.div_ceil(32) * 32;
    let padded_h = valid_h.div_ceil(32) * 32;

    let resized = resize_rgb(img, valid_w, valid_h)?;
    let mut canvas = vec![0u8; (padded_w as usize) * (padded_h as usize) * 3];
    for y in 0..valid_h {
        let src = (y as usize) * (valid_w as usize) * 3;
        let dst = (y as usize) * (padded_w as usize) * 3;
        let row_bytes = (valid_w as usize) * 3;
        canvas[dst..dst + row_bytes].copy_from_slice(&resized[src..src + row_bytes]);
    }
    Ok((canvas, padded_w, padded_h, valid_w, valid_h))
}

/// Resizes a text-line crop to fixed height `target_h` (48px for PP-OCRv4 `rec.onnx`) preserving aspect ratio
/// and right-pads with zeros to `max(min_w, resized_w)` (capped at `max_w`).
pub fn resize_ocr_rec_crop(
    crop: &DecodedImage,
    target_h: u32,
    min_w: u32,
    max_w: u32,
) -> Result<(Vec<u8>, u32, u32), RunnerError> {
    let ratio = crop.width as f32 / crop.height.max(1) as f32;
    let resized_w = ((target_h as f32 * ratio).ceil() as u32).clamp(1, max_w);
    let canvas_w = resized_w.max(min_w).min(max_w);
    let resized = resize_rgb(crop, resized_w, target_h)?;
    let mut canvas = vec![0u8; (canvas_w as usize) * (target_h as usize) * 3];
    for y in 0..target_h {
        let src = (y as usize) * (resized_w as usize) * 3;
        let dst = (y as usize) * (canvas_w as usize) * 3;
        let row_bytes = (resized_w as usize) * 3;
        canvas[dst..dst + row_bytes].copy_from_slice(&resized[src..src + row_bytes]);
    }
    Ok((canvas, canvas_w, target_h))
}

/// Extracts a cropped RGB8 sub-image for a normalized `BoundingBox`.
pub fn crop_rgb(img: &DecodedImage, bbox: BoundingBox) -> DecodedImage {
    let x1 = ((bbox.x1 * img.width as f32).floor() as u32).min(img.width.saturating_sub(1));
    let y1 = ((bbox.y1 * img.height as f32).floor() as u32).min(img.height.saturating_sub(1));
    let x2 = ((bbox.x2 * img.width as f32).ceil() as u32).clamp(x1 + 1, img.width);
    let y2 = ((bbox.y2 * img.height as f32).ceil() as u32).clamp(y1 + 1, img.height);
    crop_pixels(img, [x1, y1, x2, y2])
}

/// Copies the pixels from `(x1, y1)` up to, but not including, `(x2, y2)`.
pub(crate) fn crop_pixels(img: &DecodedImage, [x1, y1, x2, y2]: [u32; 4]) -> DecodedImage {
    let cw = x2 - x1;
    let ch = y2 - y1;
    let mut out = Vec::with_capacity((cw as usize) * (ch as usize) * 3);
    for y in y1..y2 {
        let start = ((y as usize) * (img.width as usize) + (x1 as usize)) * 3;
        let end = start + (cw as usize) * 3;
        out.extend_from_slice(&img.rgb[start..end]);
    }
    DecodedImage {
        path: img.path.clone(),
        width: cw,
        height: ch,
        rgb: out,
    }
}

/// Splits an image that is much longer than wide (or wider than high) into tiles along its long
/// side, as `[x1, y1, x2, y2]` pixel boxes. Each is `max(short side, tile)` long and shares at least
/// 1/8 of that with the next one. Full-page captures keep their detail this way, where shrinking
/// the whole image would lose it. `None` for ordinary images, 16:9 included, and for images that
/// are hardly longer than a tile, because shrinking them costs next to nothing.
pub(crate) fn long_image_tiles(width: u32, height: u32, tile: u32) -> Option<Vec<[u32; 4]>> {
    let (long, short) = (width.max(height), width.min(height));
    let tile = tile.max(short);
    if f64::from(long) <= 1.8 * f64::from(short) || u64::from(long) * 4 <= u64::from(tile) * 5 {
        return None;
    }
    let overlap = tile / 8;
    let steps = (long - tile).div_ceil(tile - overlap);
    let tiles = (0..=steps)
        .map(|i| {
            let start = (u64::from(long - tile) * u64::from(i) / u64::from(steps)) as u32;
            if height >= width {
                [0, start, width, start + tile]
            } else {
                [start, 0, start + tile, height]
            }
        })
        .collect();
    Some(tiles)
}

#[cfg(test)]
mod decode_extra_tests {
    use std::io::Cursor;

    use image::{ImageBuffer, ImageFormat, Rgb};

    use super::*;

    #[test]
    fn raw_embedded_jpeg_preview_extracts_and_decodes() {
        let img = ImageBuffer::from_pixel(32, 24, Rgb([210u8, 80, 40]));
        let mut jpeg_buf = Vec::new();
        let mut cursor = std::io::Cursor::new(&mut jpeg_buf);
        img.write_to(&mut cursor, image::ImageFormat::Jpeg).unwrap();

        // Wrap real JPEG preview inside a synthetic CR2/DNG-like container with TIFF header + padding
        let mut raw_bytes = vec![0x49, 0x49, 0x2A, 0x00, 0x10, 0x00, 0x00, 0x00];
        raw_bytes.extend_from_slice(&[0x00; 64]);
        raw_bytes.extend_from_slice(&jpeg_buf);
        raw_bytes.extend_from_slice(&[0xAA; 32]);

        let decoded = decode_image_bytes(Path::new("IMG_0001.CR2"), &raw_bytes).unwrap();
        assert_eq!(decoded.width, 32);
        assert_eq!(decoded.height, 24);
        assert!(is_raw_extension(Path::new("photo.NEF")));
        assert!(is_supported_image_extension(Path::new("photo.dng")));
    }

    const RED: [u8; 3] = [220, 20, 20];
    const GREEN: [u8; 3] = [20, 180, 20];
    const BLUE: [u8; 3] = [20, 20, 220];
    const WHITE: [u8; 3] = [250, 250, 250];

    fn encoded(image: impl Into<DynamicImage>, format: ImageFormat) -> Vec<u8> {
        let mut bytes = Vec::new();
        image
            .into()
            .write_to(&mut Cursor::new(&mut bytes), format)
            .unwrap();
        bytes
    }

    /// 48x32 pixels: red and green above, blue and white below.
    fn quadrants() -> RgbImage {
        RgbImage::from_fn(48, 32, |x, y| {
            Rgb(match (x < 24, y < 16) {
                (true, true) => RED,
                (false, true) => GREEN,
                (true, false) => BLUE,
                (false, false) => WHITE,
            })
        })
    }

    /// The TIFF structure with one orientation tag that EXIF data and RAW containers start with.
    fn exif(orientation: u8) -> Vec<u8> {
        let mut tiff = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
        tiff.extend([orientation, 0, 0, 0, 0, 0, 0, 0]);
        tiff
    }

    /// Puts an APP1 segment behind the start marker of a JPEG.
    fn with_app1(jpeg: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8, 0xFF, 0xE1];
        out.extend((payload.len() as u16 + 2).to_be_bytes());
        out.extend(payload);
        out.extend(&jpeg[2..]);
        out
    }

    fn with_orientation(jpeg: &[u8], orientation: u8) -> Vec<u8> {
        with_app1(jpeg, &[b"Exif\0\0".to_vec(), exif(orientation)].concat())
    }

    /// The colors near the top left, top right and bottom left corners.
    fn corners(img: &DecodedImage) -> [[u8; 3]; 3] {
        let (w, h) = (img.width as usize, img.height as usize);
        [(4, 4), (w - 5, 4), (4, h - 5)].map(|(x, y)| {
            let at = (y * w + x) * 3;
            let pixel = &img.rgb[at..at + 3];
            [RED, GREEN, BLUE, WHITE]
                .into_iter()
                .min_by_key(|color| -> u32 {
                    (0..3).map(|i| u32::from(color[i].abs_diff(pixel[i]))).sum()
                })
                .unwrap()
        })
    }

    #[test]
    fn every_exif_orientation_is_shown_upright() {
        let jpeg = encoded(quadrants(), ImageFormat::Jpeg);
        let expected = [
            (1, [RED, GREEN, BLUE]),
            (2, [GREEN, RED, WHITE]),
            (3, [WHITE, BLUE, GREEN]),
            (4, [BLUE, WHITE, RED]),
            (5, [RED, BLUE, GREEN]),
            (6, [BLUE, RED, WHITE]),
            (7, [WHITE, GREEN, BLUE]),
            (8, [GREEN, WHITE, RED]),
            // Not a valid value: the pixels stay as they are.
            (9, [RED, GREEN, BLUE]),
        ];
        for (orientation, colors) in expected {
            let bytes = with_orientation(&jpeg, orientation);
            let img = decode_image_bytes(Path::new("a.jpg"), &bytes).unwrap();
            let size = if (5..=8).contains(&orientation) {
                (32, 48)
            } else {
                (48, 32)
            };
            assert_eq!((img.width, img.height), size, "orientation {orientation}");
            assert_eq!(corners(&img), colors, "orientation {orientation}");
        }
    }

    #[test]
    fn the_orientation_of_other_formats_is_applied_too() {
        use image::codecs::png::PngEncoder;
        use image::ImageEncoder;

        let mut png = Vec::new();
        let mut encoder = PngEncoder::new(&mut png);
        encoder.set_exif_metadata(exif(6)).unwrap();
        quadrants().write_with_encoder(encoder).unwrap();

        let img = decode_image_bytes(Path::new("a.png"), &png).unwrap();
        assert_eq!((img.width, img.height), (32, 48));
        assert_eq!(corners(&img), [BLUE, RED, WHITE]);
    }

    #[test]
    fn a_raw_preview_uses_its_own_orientation_or_that_of_the_container() {
        let jpeg = encoded(quadrants(), ImageFormat::Jpeg);
        let decode = |container: Vec<u8>, preview: &[u8]| {
            let bytes = [container, vec![0; 32], preview.to_vec()].concat();
            corners(&decode_image_bytes(Path::new("a.nef"), &bytes).unwrap())
        };
        assert_eq!(decode(exif(6), &jpeg), [BLUE, RED, WHITE]);
        assert_eq!(
            decode(exif(6), &with_orientation(&jpeg, 1)),
            [RED, GREEN, BLUE]
        );
        assert_eq!(decode(vec![0xAA; 32], &jpeg), [RED, GREEN, BLUE]);
        // Olympus ORF and Panasonic RW2 headers.
        for magic in [b"IIRO", b"IIRS", b"IIU\0"] {
            let container = [&magic[..], &exif(6)[4..]].concat();
            assert_eq!(decode(container, &jpeg), [BLUE, RED, WHITE], "{magic:?}");
        }
        let mut big_endian = b"MMOR\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06".to_vec();
        big_endian.extend([0; 6]);
        assert_eq!(decode(big_endian, &jpeg), [BLUE, RED, WHITE]);
        // Canon CR3.
        let boxes = b"\0\0\0\x18ftypcrx \0\0\0\x01crx isom\0\0\0\x22CMT1";
        let cr3 = [&boxes[..], &exif(6)].concat();
        assert_eq!(decode(cr3, &jpeg), [BLUE, RED, WHITE]);
    }

    #[test]
    fn every_standard_extension_has_a_decoder() {
        for extension in STANDARD_EXTENSIONS {
            let format = ImageFormat::from_extension(extension).unwrap();
            let (name, image) = (format!("a.{extension}"), quadrants());
            let bytes = if extension == "gif" {
                encoded(DynamicImage::from(image).into_rgba8(), format)
            } else {
                encoded(image, format)
            };
            assert!(is_supported_image_extension(Path::new(&name)));
            let img = decode_image_bytes(Path::new(&name), &bytes).unwrap();
            assert_eq!((img.width, img.height), (48, 32), "{name}");
            assert_eq!(corners(&img), [RED, GREEN, BLUE], "{name}");
        }
        // The gray and bilevel kinds of PNM: 2x1 pixels, black and white.
        for pnm in [
            &b"P5 2 1 255\n\x00\xFF"[..],
            b"P4 2 1\n\x80",
            b"P1 2 1\n1 0\n",
        ] {
            let img = decode_image_bytes(Path::new("a.pnm"), pnm).unwrap();
            assert_eq!(img.rgb, [0, 0, 0, 255, 255, 255]);
        }
    }

    #[test]
    fn only_the_first_frame_of_a_gif_is_used() {
        use image::codecs::gif::GifEncoder;
        let mut gif = Vec::new();
        {
            let mut encoder = GifEncoder::new(&mut gif);
            for color in [RED, BLUE] {
                let [r, g, b] = color;
                let frame = image::RgbaImage::from_pixel(8, 8, Rgba([r, g, b, 255]));
                encoder.encode_frame(image::Frame::new(frame)).unwrap();
            }
        }
        let img = decode_image_bytes(Path::new("a.gif"), &gif).unwrap();
        assert_eq!((img.width, img.height), (8, 8));
        assert_eq!(img.rgb[..3], RED);
    }

    #[test]
    fn transparent_pixels_get_a_background_that_shows_the_content() {
        let decode = |pixels: &[[u8; 4]]| {
            let image =
                image::RgbaImage::from_fn(pixels.len() as u32, 1, |x, _| Rgba(pixels[x as usize]));
            let png = encoded(image, ImageFormat::Png);
            let rgb = decode_image_bytes(Path::new("a.png"), &png).unwrap().rgb;
            rgb.chunks(3)
                .map(|p| [p[0], p[1], p[2]])
                .collect::<Vec<_>>()
        };
        assert_eq!(
            decode(&[[0, 0, 0, 0], [220, 20, 20, 255], [0, 0, 0, 128]]),
            [[255, 255, 255], [220, 20, 20], [127, 127, 127]]
        );
        // White text stays readable.
        assert_eq!(
            decode(&[[0, 0, 0, 0], [255, 255, 255, 255], [255, 255, 255, 128]]),
            [[0, 0, 0], [255, 255, 255], [128, 128, 128]]
        );
        assert_eq!(decode(&[[9, 9, 9, 0]]), [[255, 255, 255]]);
        // Opaque pixels keep their exact values.
        assert_eq!(
            decode(&[[1, 2, 3, 255], [250, 251, 252, 255]]),
            [[1, 2, 3], [250, 251, 252]]
        );
    }

    /// The sensor data of a CR2 file: a lossless JPEG (SOF3) that is larger than the preview.
    fn lossless_jpeg() -> Vec<u8> {
        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xC4, 0, 4, 0, 0];
        jpeg.extend([0xFF, 0xC3, 0, 11, 14, 0x0F, 0, 0x0F, 0, 1, 1, 0x11, 0]);
        jpeg.extend([0xFF, 0xDA, 0, 8, 1, 1, 0, 1, 0, 0]);
        jpeg.extend([0x55; 20_000]);
        jpeg.extend([0xFF, 0xD9]);
        jpeg
    }

    #[test]
    fn raw_sensor_data_and_exif_thumbnails_are_not_taken_for_the_preview() {
        let preview = encoded(quadrants(), ImageFormat::Jpeg);
        let thumbnail = encoded(RgbImage::new(16, 8), ImageFormat::Jpeg);

        let canon = [vec![0; 64], preview.clone(), vec![0; 9], lossless_jpeg()].concat();
        let img = decode_image_bytes(Path::new("a.cr2"), &canon).unwrap();
        assert_eq!((img.width, img.height), (48, 32));

        let fuji = [vec![0; 64], with_app1(&preview, &thumbnail), vec![0; 64]].concat();
        let img = decode_image_bytes(Path::new("a.raf"), &fuji).unwrap();
        assert_eq!((img.width, img.height), (48, 32));
    }

    #[test]
    fn a_broken_or_too_large_raw_preview_gives_way_to_the_next_one() {
        let small = encoded(quadrants(), ImageFormat::Jpeg);
        let large = encoded(RgbImage::from_pixel(400, 300, Rgb(RED)), ImageFormat::Jpeg);
        // Without its tables the large preview still looks complete from outside.
        let tables = large.windows(2).position(|w| w == [0xFF, 0xC4]).unwrap();
        let mut broken = large.clone();
        broken[tables + 1] = 0xFE;

        let size = |bytes: &[u8], limit| {
            decode_image_bytes_with_limit(Path::new("a.nef"), bytes, limit)
                .map(|img| (img.width, img.height))
                .map_err(|e| e.to_string())
        };
        assert_eq!(size(&[&*broken, &*small].concat(), None), Ok((48, 32)));
        let both = [&*large, &*small].concat();
        assert_eq!(size(&both, None), Ok((400, 300)));
        assert_eq!(size(&both, Some(0.01)), Ok((48, 32)));
        let error = size(&both, Some(0.0001)).unwrap_err();
        assert!(error.contains("megapixel limit"), "{error}");
    }

    #[test]
    fn a_file_full_of_jpeg_starts_is_scanned_in_linear_time() {
        let started = std::time::Instant::now();
        let starts = [0xFF, 0xD8, 0xFF, 0xE0].repeat(1 << 20);
        assert_eq!(extract_largest_embedded_jpeg(&starts), None);

        // Each start jumps into the same long chain of tiny segments, which has no end.
        let count = 8_000usize;
        let mut shared_tail = Vec::new();
        for i in 0..count {
            let size = ((count - i) * 6 - 4) as u16;
            shared_tail.extend([0xFF, 0xD8, 0xFF, 0xFE]);
            shared_tail.extend(size.to_be_bytes());
        }
        shared_tail.extend([0xFF, 0xFE, 0, 2].repeat(1 << 19));
        assert_eq!(extract_largest_embedded_jpeg(&shared_tail), None);
        assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
    }

    #[test]
    fn a_jpeg_without_image_data_is_an_error_but_half_a_photo_is_used() {
        let noise = |x: u32, y: u32| Rgb([(x * 7 + y * 13) as u8, (x * y) as u8, (x ^ y) as u8]);
        let photo = encoded(RgbImage::from_fn(320, 240, noise), ImageFormat::Jpeg);
        // Even a thumbnail inside must not stand in for the lost picture.
        let thumbnail = encoded(RgbImage::new(16, 8), ImageFormat::Jpeg);
        let photo = with_app1(&photo, &thumbnail);
        let scan = photo.windows(2).rposition(|w| w == [0xFF, 0xDA]).unwrap() + 2;

        for len in [scan, scan + 12, scan + 40] {
            let error = decode_image_bytes(Path::new("a.jpg"), &photo[..len])
                .unwrap_err()
                .to_string();
            assert!(error.contains("ends before its image data"), "{error}");
        }
        let half = &photo[..photo.len() / 2];
        assert!(!walk_jpeg(half).complete && jpeg_is_truncated(half));
        assert!(!jpeg_is_truncated(&photo));
        let img = decode_image_bytes(Path::new("a.jpg"), half).unwrap();
        assert_eq!((img.width, img.height), (320, 240));
        assert!(walk_jpeg(&photo).complete);
    }

    #[test]
    fn a_small_plain_jpeg_without_its_end_marker_is_used() {
        for side in [1, 16, 32, 64, 96, 100] {
            let jpeg = encoded(
                RgbImage::from_pixel(side, side, Rgb([200, 20, 20])),
                ImageFormat::Jpeg,
            );
            let cut = &jpeg[..jpeg.len() - 2];
            let whole = decode_image_bytes(Path::new("a.jpg"), &jpeg).unwrap();
            let img = decode_image_bytes(Path::new("a.jpg"), cut)
                .unwrap_or_else(|e| panic!("{side} px: {e}"));
            assert_eq!(img.rgb, whole.rgb, "{side} px");
            assert!(jpeg_is_truncated(cut) && !jpeg_is_truncated(&jpeg));
        }
    }

    #[test]
    fn a_complete_jpeg_with_stray_bytes_is_not_taken_for_a_cut_one() {
        let jpeg = encoded(quadrants(), ImageFormat::Jpeg);
        let second_segment = 4 + usize::from(u16::from_be_bytes([jpeg[4], jpeg[5]]));
        let stray = [
            &jpeg[..second_segment],
            b"\0\0",
            &jpeg[second_segment..],
            b"TRAILER",
        ]
        .concat();
        let layout = walk_jpeg(&stray);
        assert!(!layout.complete && !layout.cut && !jpeg_is_truncated(&stray));
        let img = decode_image_bytes(Path::new("a.jpg"), &stray).unwrap();
        assert_eq!((img.width, img.height), (48, 32));
        assert_eq!(corners(&img), [RED, GREEN, BLUE]);
        // Every cut before the stray bytes is seen as one.
        assert!((2..second_segment).all(|len| walk_jpeg(&stray[..len]).cut));
    }

    #[test]
    fn a_jpeg_named_heic_is_decoded_and_a_short_file_is_an_error() {
        let jpeg = encoded(quadrants(), ImageFormat::Jpeg);
        let img = decode_image_bytes(Path::new("a.heic"), &jpeg).unwrap();
        assert_eq!((img.width, img.height), (48, 32));
        for bytes in [&b""[..], b"\0\0", b"\0\0\0\x18fty"] {
            assert!(decode_image_bytes(Path::new("a.heic"), bytes).is_err());
        }
    }

    /// The header of a HEIF file whose 4000x3000 picture is made of 512x512 tiles.
    fn heif_header() -> Vec<u8> {
        let ispe = |w: u32, h: u32| {
            let mut property = b"\0\0\0\x14ispe\0\0\0\0".to_vec();
            property.extend(w.to_be_bytes());
            property.extend(h.to_be_bytes());
            property
        };
        let properties = [ispe(512, 512), ispe(4000, 3000), ispe(320, 240)].concat();
        let mut bytes = b"\0\0\0\x10ftypheic\0\0\0\0".to_vec();
        bytes.extend((properties.len() as u32 + 12).to_be_bytes());
        bytes.extend(b"meta\0\0\0\0");
        bytes.extend(properties);
        bytes
    }

    #[test]
    fn a_heic_image_is_measured_before_the_converter_runs() {
        assert_eq!(heif_dimensions(&heif_header()), Some((4000, 3000)));
        assert_eq!(heif_dimensions(b"\0\0\0\x10ftypheic\0\0\0\0"), None);

        let decode = |limit| {
            let (path, bytes) = (Path::new("a.heic"), heif_header());
            decode_heic(path, &bytes, limit, Vec::new(), "picgrep-no-such-converter")
                .unwrap_err()
                .to_string()
        };
        assert!(decode(Some(5.0)).contains("megapixel limit"));
        // Without a converter the error names what to install.
        let error = decode(None);
        assert!(error.contains("`sips`") && error.contains("`heif-convert`"));
    }

    #[test]
    fn a_path_is_never_read_as_an_option_of_the_converter() {
        let argument = converter_argument(Path::new("-x.heic"));
        assert!(!argument.to_string_lossy().starts_with('-'));
        assert_eq!(argument, Path::new(".").join("-x.heic"));
        let absolute = std::env::temp_dir().join("-x.heic");
        assert_eq!(converter_argument(&absolute), absolute);
    }

    #[cfg(unix)]
    #[test]
    fn the_converter_writes_into_a_private_folder() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("convert");
        let (jpeg, log) = (dir.path().join("in.jpg"), dir.path().join("log"));
        fs::write(&jpeg, encoded(quadrants(), ImageFormat::Jpeg)).unwrap();
        // The output is the last argument of both converters.
        fs::write(
            &script,
            format!(
                "#!/bin/sh\nfor out; do :; done\necho \"$out\" >> '{}'\nls -ld \"$(dirname \"$out\")\" >> '{}'\ncp '{}' \"$out\"\n",
                log.display(),
                log.display(),
                jpeg.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let program = script.to_str().unwrap();
        for _ in 0..2 {
            let (path, bytes) = (Path::new("a.heic"), heif_header());
            let img = decode_heic(path, &bytes, None, Vec::new(), program).unwrap();
            assert_eq!((img.width, img.height), (48, 32));
        }
        let log = fs::read_to_string(&log).unwrap();
        let lines: Vec<&str> = log.lines().collect();
        assert_ne!(lines[0], lines[2], "each run needs its own folder");
        for (output, folder) in [(lines[0], lines[1]), (lines[2], lines[3])] {
            assert!(folder.starts_with("drwx------"), "{folder}");
            assert!(!Path::new(output).exists(), "the folder must be removed");
        }
    }

    #[test]
    fn only_long_images_are_split_into_tiles() {
        let ordinary = [(4032, 3024), (1920, 1080), (1080, 1920), (300, 900), (0, 0)];
        let hardly_longer = [(1000, 540), (1024, 512), (512, 1024), (1200, 60)];
        for (w, h) in ordinary.into_iter().chain(hardly_longer) {
            assert_eq!(long_image_tiles(w, h, 960), None, "{w}x{h}");
        }
        assert_eq!(
            long_image_tiles(1280, 2400, 960).unwrap(),
            [[0, 0, 1280, 1280], [0, 1120, 1280, 2400]]
        );
        for (w, h) in [(1280u32, 7390u32), (400, 8001), (1900, 60), (7, 99_999)] {
            let tiles = long_image_tiles(w, h, 960).unwrap();
            let along = |t: &[u32; 4]| if h > w { (t[1], t[3]) } else { (t[0], t[2]) };
            let length = w.min(h).max(960);
            assert_eq!(along(&tiles[0]).0, 0);
            assert_eq!(along(tiles.last().unwrap()).1, w.max(h));
            assert!(tiles.iter().all(|t| along(t).1 - along(t).0 == length));
            for pair in tiles.windows(2) {
                let shared = along(&pair[0]).1 - along(&pair[1]).0;
                assert!(shared >= length / 8 - 1, "{w}x{h}: {shared}");
            }
        }
    }

    #[test]
    fn letterboxing_to_a_side_of_zero_does_not_panic() {
        let img = DecodedImage {
            path: PathBuf::from("a.png"),
            width: 4,
            height: 2,
            rgb: vec![9; 24],
        };
        for (width, height) in [(0, 8), (8, 0), (0, 0)] {
            let (pixels, info) = letterbox_rgb(&img, width, height).unwrap();
            assert_eq!(
                pixels.len() as u32,
                info.target_w * info.target_h * 3,
                "{width}x{height}"
            );
        }
    }

    #[test]
    fn a_damaged_jpeg_never_shows_pixels_left_in_the_reused_buffer() {
        let noise = |x: u32, y: u32| Rgb([(x * 7 + y * 13) as u8, (x * y) as u8, (x ^ y) as u8]);
        let mut jpeg = Vec::new();
        let (width, height) = (48, 40);
        ImageBuffer::from_fn(width, height, noise)
            .write_to(&mut Cursor::new(&mut jpeg), ImageFormat::Jpeg)
            .unwrap();
        let size = (width * height * 3) as usize;
        for len in (0..jpeg.len()).step_by(7) {
            let decode = |buffer| {
                decode_image_bytes_reusing(Path::new("a.jpg"), &jpeg[..len], None, buffer)
                    .map(|img| img.rgb)
                    .map_err(|e| e.to_string())
            };
            assert_eq!(
                decode(vec![0xAB; 2 * size]),
                decode(Vec::new()),
                "{len} bytes"
            );
        }
        // The current decoder fills every pixel itself, so the images above cannot show a missing reset.
        for len in [3, 8, 9] {
            assert_eq!(zeroed(vec![0xAB; 8], len), vec![0; len]);
        }
    }

    #[test]
    fn megapixel_limit_rejects_oversized_image_before_full_decode() {
        let img = ImageBuffer::from_pixel(200, 200, Rgb([40u8, 120, 200]));
        let mut png_buf = Vec::new();
        let mut cursor = std::io::Cursor::new(&mut png_buf);
        img.write_to(&mut cursor, image::ImageFormat::Png).unwrap();

        // 200x200 = 0.04 MP -> allowed at 0.1 MP, rejected at 0.01 MP
        assert!(decode_image_bytes_with_limit(Path::new("a.png"), &png_buf, Some(0.1)).is_ok());
        let err = decode_image_bytes_with_limit(Path::new("a.png"), &png_buf, Some(0.01))
            .unwrap_err()
            .to_string();
        assert!(err.contains("megapixel limit"));
    }

    #[test]
    fn visual_embedding_ranks_similar_higher_than_different() {
        let red_a = DecodedImage {
            path: PathBuf::from("a.jpg"),
            width: 32,
            height: 32,
            rgb: [220u8, 30, 30].repeat(32 * 32),
        };
        let red_b = DecodedImage {
            path: PathBuf::from("b.jpg"),
            width: 32,
            height: 32,
            rgb: [205u8, 35, 35].repeat(32 * 32),
        };
        let blue = DecodedImage {
            path: PathBuf::from("c.jpg"),
            width: 32,
            height: 32,
            rgb: [20u8, 40, 230].repeat(32 * 32),
        };
        let ea = compute_visual_embedding(&red_a);
        let eb = compute_visual_embedding(&red_b);
        let ec = compute_visual_embedding(&blue);
        let sim_ab = crate::onnx::cosine_similarity(&ea, &eb);
        let sim_ac = crate::onnx::cosine_similarity(&ea, &ec);
        assert!(sim_ab > 0.95, "sim_ab={sim_ab}");
        assert!(sim_ab > sim_ac + 0.3, "sim_ab={sim_ab} sim_ac={sim_ac}");
    }
}
