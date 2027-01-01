mod embedding;
mod resize;

use std::fs;
use std::path::{Path, PathBuf};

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

/// Supported image file extensions (JPEG, PNG, WebP, BMP, TIFF, GIF, PNM, HEIC/HEIF, and 16 Camera RAW formats).
pub fn is_supported_image_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "jpg"
            | "jpeg"
            | "png"
            | "webp"
            | "bmp"
            | "tif"
            | "tiff"
            | "gif"
            | "pnm"
            | "pbm"
            | "pgm"
            | "ppm"
    ) || is_raw_extension(path)
        || is_heic_extension(path)
}

/// Decodes an image file (JPEG via SIMD `zune-jpeg`, PNG/WebP/BMP/TIFF via `image`, RAW via embedded preview).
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
pub fn decode_image_bytes_reusing(
    path: &Path,
    bytes: &[u8],
    max_megapixels: Option<f64>,
    buffer: Vec<u8>,
) -> Result<DecodedImage, RunnerError> {
    // 1. Camera RAW: extract largest embedded JPEG preview (pure safe Rust, zero C/LibRaw dependency)
    if is_raw_extension(path) {
        if let Some(jpeg_slice) = extract_largest_embedded_jpeg(bytes) {
            return decode_jpeg_fast_with_limit(path, jpeg_slice, max_megapixels, buffer);
        }
    }

    // 2. Apple HEIC/HEIF: attempt system converter (`sips` on macOS, `heif-convert` on Linux/Windows)
    if is_heic_extension(path) {
        if let Some(converted_bytes) = try_convert_heic_to_jpeg(path) {
            return decode_jpeg_fast_with_limit(path, &converted_bytes, max_megapixels, buffer);
        }
        return Err(RunnerError::ImageDecode {
            path: path.to_path_buf(),
            reason: "HEIC/HEIF decoding requires macOS `sips` or `heif-convert` (libheif) on PATH"
                .into(),
        });
    }

    // 3. Fast SIMD JPEG path via zune-jpeg for standard JPEGs (magic 0xFF 0xD8)
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        match decode_jpeg_fast_with_limit(path, bytes, max_megapixels, buffer) {
            Ok(decoded) => return Ok(decoded),
            Err(RunnerError::ImageDecode { reason, .. }) if reason.contains("megapixel limit") => {
                return Err(RunnerError::ImageDecode {
                    path: path.to_path_buf(),
                    reason,
                });
            }
            Err(_) => {}
        }
    }

    // 4. Header-only megapixel check via `image` crate before allocating full pixel buffer
    if let Some(max_mp) = max_megapixels {
        if max_mp > 0.0 {
            if let Ok(reader) =
                image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()
            {
                if let Ok((w, h)) = reader.into_dimensions() {
                    check_megapixel_limit(path, w, h, max_mp)?;
                }
            }
        }
    }

    let dyn_img = match image::load_from_memory(bytes) {
        Ok(img) => img,
        Err(e) => {
            // Final fallback: TIFF-wrapped RAW container that wasn't named with a RAW extension
            if let Some(jpeg_slice) = extract_largest_embedded_jpeg(bytes) {
                if let Ok(decoded) =
                    decode_jpeg_fast_with_limit(path, jpeg_slice, max_megapixels, Vec::new())
                {
                    return Ok(decoded);
                }
            }
            return Err(RunnerError::ImageDecode {
                path: path.to_path_buf(),
                reason: e.to_string(),
            });
        }
    };
    let rgb_img = dyn_img.to_rgb8();
    let (width, height) = rgb_img.dimensions();
    if width == 0 || height == 0 {
        return Err(RunnerError::ImageDecode {
            path: path.to_path_buf(),
            reason: "image has zero dimensions".into(),
        });
    }
    if let Some(max_mp) = max_megapixels {
        if max_mp > 0.0 {
            check_megapixel_limit(path, width, height, max_mp)?;
        }
    }
    Ok(DecodedImage {
        path: path.to_path_buf(),
        width,
        height,
        rgb: rgb_img.into_raw(),
    })
}

fn check_megapixel_limit(
    path: &Path,
    width: u32,
    height: u32,
    max_mp: f64,
) -> Result<(), RunnerError> {
    let mp = (f64::from(width) * f64::from(height)) / 1_000_000.0;
    if mp > max_mp {
        return Err(RunnerError::ImageDecode {
            path: path.to_path_buf(),
            reason: format!(
                "image dimensions {width}x{height} ({mp:.1} MP) exceed megapixel limit ({max_mp:.1} MP)"
            ),
        });
    }
    Ok(())
}

/// Scans a Camera RAW container (DNG, CR2, CR3, NEF, ARW, ORF, RAF, RW2, etc.) for embedded
/// standard JPEG previews (`0xFF 0xD8 0xFF ... 0xFF 0xD9`) and returns the largest candidate slice.
pub fn extract_largest_embedded_jpeg(bytes: &[u8]) -> Option<&[u8]> {
    let mut best: Option<&[u8]> = None;
    let mut i = 0usize;
    let len = bytes.len();
    while i + 3 < len {
        if bytes[i] == 0xFF && bytes[i + 1] == 0xD8 && bytes[i + 2] == 0xFF {
            let marker = bytes[i + 3];
            // Standard JPEG segment markers after SOI: APP0..APP15, DQT, SOF0/2, DHT
            if matches!(marker, 0xE0..=0xEF | 0xDB | 0xC0 | 0xC2 | 0xC4) {
                // Find matching EOI (0xFF 0xD9) while walking JPEG markers or scanning bounded window
                if let Some(end_offset) = find_jpeg_end(&bytes[i..]) {
                    let candidate = &bytes[i..i + end_offset];
                    if candidate.len() >= 128
                        && match best {
                            None => true,
                            Some(b) => candidate.len() > b.len(),
                        }
                    {
                        best = Some(candidate);
                    }
                    i += end_offset;
                    continue;
                }
            }
        }
        i += 1;
    }
    best
}

fn find_jpeg_end(slice: &[u8]) -> Option<usize> {
    let mut pos = 2usize;
    let len = slice.len();
    while pos + 1 < len {
        if slice[pos] == 0xFF && slice[pos + 1] == 0xD9 {
            return Some(pos + 2);
        }
        pos += 1;
    }
    None
}

fn try_convert_heic_to_jpeg(path: &Path) -> Option<Vec<u8>> {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    path.hash(&mut hasher);
    let tmp_path = std::env::temp_dir().join(format!(
        "picgrep_heic_{}_{:x}.jpg",
        std::process::id(),
        hasher.finish()
    ));
    let status = if cfg!(target_os = "macos") {
        std::process::Command::new("sips")
            .args(["-s", "format", "jpeg"])
            .arg(path)
            .arg("--out")
            .arg(&tmp_path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .ok()?
    } else {
        std::process::Command::new("heif-convert")
            .arg(path)
            .arg(&tmp_path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .ok()?
    };
    if !status.success() {
        let _ = fs::remove_file(&tmp_path);
        return None;
    }
    let data = fs::read(&tmp_path).ok();
    let _ = fs::remove_file(&tmp_path);
    data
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

fn decode_jpeg_fast_with_limit(
    path: &Path,
    bytes: &[u8],
    max_megapixels: Option<f64>,
    buffer: Vec<u8>,
) -> Result<DecodedImage, RunnerError> {
    let mut decoder = JpegDecoder::new(bytes);
    decoder
        .decode_headers()
        .map_err(|e| RunnerError::ImageDecode {
            path: path.to_path_buf(),
            reason: format!("{e:?}"),
        })?;
    let info = decoder.info().ok_or_else(|| RunnerError::ImageDecode {
        path: path.to_path_buf(),
        reason: "missing JPEG info".into(),
    })?;
    let width = u32::from(info.width);
    let height = u32::from(info.height);
    if let Some(max_mp) = max_megapixels {
        if max_mp > 0.0 {
            check_megapixel_limit(path, width, height, max_mp)?;
        }
    }
    let failed = |reason: String| RunnerError::ImageDecode {
        path: path.to_path_buf(),
        reason,
    };
    let size = decoder.output_buffer_size();
    let mut pixels = zeroed(
        buffer,
        size.ok_or_else(|| failed("missing JPEG info".into()))?,
    );
    decoder
        .decode_into(&mut pixels)
        .map_err(|e| failed(format!("{e:?}")))?;
    let expected_rgb = (width as usize) * (height as usize) * 3;
    let rgb = if pixels.len() == expected_rgb {
        pixels
    } else if pixels.len() == (width as usize) * (height as usize) {
        let mut out = Vec::with_capacity(expected_rgb);
        for g in pixels {
            out.extend_from_slice(&[g, g, g]);
        }
        out
    } else {
        return Err(RunnerError::ImageDecode {
            path: path.to_path_buf(),
            reason: "non-RGB JPEG color space; falling back".into(),
        });
    };
    Ok(DecodedImage {
        path: path.to_path_buf(),
        width,
        height,
        rgb,
    })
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

    #[test]
    fn a_damaged_jpeg_never_shows_pixels_left_in_the_reused_buffer() {
        let noise = |x: u32, y: u32| Rgb([(x * 7 + y * 13) as u8, (x * y) as u8, (x ^ y) as u8]);
        let mut jpeg = Vec::new();
        ImageBuffer::from_fn(320, 240, noise)
            .write_to(&mut Cursor::new(&mut jpeg), ImageFormat::Jpeg)
            .unwrap();
        for len in (0..jpeg.len()).step_by(97) {
            let decode = |buffer| {
                decode_image_bytes_reusing(Path::new("a.jpg"), &jpeg[..len], None, buffer)
                    .map(|img| img.rgb)
                    .map_err(|e| e.to_string())
            };
            assert_eq!(
                decode(vec![0xAB; 1 << 20]),
                decode(Vec::new()),
                "{len} bytes"
            );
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
