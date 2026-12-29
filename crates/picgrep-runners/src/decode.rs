use std::fs;
use std::path::{Path, PathBuf};

use fast_image_resize::images::{Image as FirImage, ImageRef as FirImageRef};
use fast_image_resize::{PixelType, ResizeAlg, ResizeOptions, Resizer};
use picgrep_core::{BoundingBox, LetterboxAlign};
use zune_jpeg::JpegDecoder;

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
    /// Maps a pixel box `[x1, y1, x2, y2]` in letterboxed target coordinates back to normalized original `[0, 1]` coordinates.
    pub fn unletterbox(&self, x1: f32, y1: f32, x2: f32, y2: f32) -> BoundingBox {
        let ox1 = (x1 - self.pad_x) / self.scale / self.orig_w.max(1) as f32;
        let oy1 = (y1 - self.pad_y) / self.scale / self.orig_h.max(1) as f32;
        let ox2 = (x2 - self.pad_x) / self.scale / self.orig_w.max(1) as f32;
        let oy2 = (y2 - self.pad_y) / self.scale / self.orig_h.max(1) as f32;
        BoundingBox::new(ox1, oy1, ox2, oy2)
    }
}

/// Supported image file extensions for v1 (JPEG, PNG, WebP, BMP, TIFF).
pub fn is_supported_image_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "jpg" | "jpeg" | "png" | "webp" | "bmp" | "tif" | "tiff"
    )
}

/// Decodes an image file (JPEG via SIMD `zune-jpeg`, PNG/WebP/BMP/TIFF via `image`).
pub fn decode_image_file(path: &Path) -> Result<DecodedImage, RunnerError> {
    let bytes = fs::read(path).map_err(|e| RunnerError::ImageDecode {
        path: path.to_path_buf(),
        reason: e.to_string(),
    })?;
    decode_image_bytes(path, &bytes)
}

/// Decodes raw image bytes into RGB8. Uses `zune-jpeg` fast path when JPEG magic bytes are present.
pub fn decode_image_bytes(path: &Path, bytes: &[u8]) -> Result<DecodedImage, RunnerError> {
    // Fast SIMD JPEG path via zune-jpeg for standard JPEGs (magic 0xFF 0xD8)
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        if let Ok(decoded) = decode_jpeg_fast(path, bytes) {
            return Ok(decoded);
        }
    }

    let dyn_img = image::load_from_memory(bytes).map_err(|e| RunnerError::ImageDecode {
        path: path.to_path_buf(),
        reason: e.to_string(),
    })?;
    let rgb_img = dyn_img.to_rgb8();
    let (width, height) = rgb_img.dimensions();
    if width == 0 || height == 0 {
        return Err(RunnerError::ImageDecode {
            path: path.to_path_buf(),
            reason: "image has zero dimensions".into(),
        });
    }
    Ok(DecodedImage {
        path: path.to_path_buf(),
        width,
        height,
        rgb: rgb_img.into_raw(),
    })
}

fn decode_jpeg_fast(path: &Path, bytes: &[u8]) -> Result<DecodedImage, RunnerError> {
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
    let pixels = decoder.decode().map_err(|e| RunnerError::ImageDecode {
        path: path.to_path_buf(),
        reason: format!("{e:?}"),
    })?;
    let width = u32::from(info.width);
    let height = u32::from(info.height);
    let expected_rgb = (width as usize) * (height as usize) * 3;
    let rgb = if pixels.len() == expected_rgb {
        pixels
    } else if pixels.len() == (width as usize) * (height as usize) {
        // Grayscale JPEG -> expand to RGB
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

/// SIMD-accelerated RGB8 resize using `fast_image_resize`.
pub fn resize_rgb(img: &DecodedImage, dst_w: u32, dst_h: u32) -> Result<Vec<u8>, RunnerError> {
    let src = FirImageRef::new(img.width, img.height, &img.rgb, PixelType::U8x3)
        .map_err(|e| RunnerError::Resize(e.to_string()))?;
    let mut dst = FirImage::new(dst_w, dst_h, PixelType::U8x3);
    let mut resizer = Resizer::new();
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(
        fast_image_resize::FilterType::Bilinear,
    ));
    resizer
        .resize(&src, &mut dst, Some(&opts))
        .map_err(|e| RunnerError::Resize(e.to_string()))?;
    Ok(dst.into_vec())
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
