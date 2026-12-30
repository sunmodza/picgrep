//! Inline terminal image preview renderer using the Kitty Graphics Protocol
//! (supported by Kitty, Ghostty, WezTerm, latest iTerm2, and Konsole).

use std::io::{self, Write};
use std::path::Path;

use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use picgrep_dsl::MatchedBox;
use picgrep_runners::decode_image_file;

/// Renders `path` as an inline thumbnail (height `max_height` px) with optional matched bounding
/// boxes overlaid, emitted via Kitty Graphics Protocol chunked APC sequences to `out`.
pub fn render_kitty_preview<W: Write>(
    path: &Path,
    boxes: &[MatchedBox],
    max_height: u32,
    out: &mut W,
) -> io::Result<()> {
    let Ok(decoded) = decode_image_file(path) else {
        return Ok(());
    };
    let Some(img) = RgbImage::from_raw(decoded.width, decoded.height, decoded.rgb) else {
        return Ok(());
    };

    let target_h = max_height.clamp(48, 1200);
    let dyn_img = DynamicImage::ImageRgb8(img);
    let thumb = if dyn_img.height() > target_h {
        let ratio = f64::from(target_h) / f64::from(dyn_img.height().max(1));
        let target_w = ((f64::from(dyn_img.width()) * ratio).round() as u32).max(1);
        dyn_img.thumbnail(target_w, target_h)
    } else {
        dyn_img
    };

    let mut rgb = thumb.to_rgb8();
    let (w, h) = rgb.dimensions();

    // Overlay matched bounding boxes in high-visibility cyan
    for b in boxes {
        let x1 = ((b.bbox.x1 * w as f32).round() as i32).clamp(0, w.saturating_sub(1) as i32);
        let y1 = ((b.bbox.y1 * h as f32).round() as i32).clamp(0, h.saturating_sub(1) as i32);
        let x2 = ((b.bbox.x2 * w as f32).round() as i32).clamp(x1, w.saturating_sub(1) as i32);
        let y2 = ((b.bbox.y2 * h as f32).round() as i32).clamp(y1, h.saturating_sub(1) as i32);
        let color = if b.label.starts_with("text:") {
            Rgb([52, 211, 153])
        } else {
            Rgb([56, 189, 248])
        };
        draw_rect(&mut rgb, x1 as u32, y1 as u32, x2 as u32, y2 as u32, color);
    }

    let mut png_bytes = Vec::new();
    let mut cursor = io::Cursor::new(&mut png_bytes);
    if DynamicImage::ImageRgb8(rgb)
        .write_to(&mut cursor, ImageFormat::Png)
        .is_err()
    {
        return Ok(());
    }

    let b64 = base64_encode(&png_bytes);
    let chunk_size = 4096;
    let bytes = b64.as_bytes();
    let mut offset = 0;
    let mut first = true;
    while offset < bytes.len() {
        let end = (offset + chunk_size).min(bytes.len());
        let more = usize::from(end < bytes.len());
        let chunk = std::str::from_utf8(&bytes[offset..end]).unwrap_or("");
        if first {
            write!(out, "\x1b_Ga=T,f=100,q=2,m={more};{chunk}\x1b\\")?;
            first = false;
        } else {
            write!(out, "\x1b_Gm={more};{chunk}\x1b\\")?;
        }
        offset = end;
    }
    writeln!(out)?;
    Ok(())
}

fn draw_rect(img: &mut RgbImage, x1: u32, y1: u32, x2: u32, y2: u32, color: Rgb<u8>) {
    let (w, h) = img.dimensions();
    for t in 0..2u32 {
        let ty1 = (y1 + t).min(h.saturating_sub(1));
        let ty2 = y2.saturating_sub(t).min(h.saturating_sub(1));
        for x in x1..=x2.min(w.saturating_sub(1)) {
            img.put_pixel(x, ty1, color);
            img.put_pixel(x, ty2, color);
        }
        let tx1 = (x1 + t).min(w.saturating_sub(1));
        let tx2 = x2.saturating_sub(t).min(w.saturating_sub(1));
        for y in y1..=y2.min(h.saturating_sub(1)) {
            img.put_pixel(tx1, y, color);
            img.put_pixel(tx2, y, color);
        }
    }
}

/// Minimal, allocation-light, pure-safe-Rust RFC 4648 base64 encoder (zero extra dependencies).
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_encodes_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"picgrep"), "cGljZ3JlcA==");
    }

    #[test]
    fn kitty_preview_emits_valid_apc_sequence() {
        let tmp = tempfile::tempdir().unwrap();
        let img_path = tmp.path().join("sample.png");
        RgbImage::from_pixel(16, 16, Rgb([20, 180, 240]))
            .save(&img_path)
            .unwrap();
        let mut buf = Vec::new();
        render_kitty_preview(&img_path, &[], 120, &mut buf).unwrap();
        let out = String::from_utf8(buf).unwrap();
        assert!(out.starts_with("\x1b_Ga=T,f=100,q=2,m="));
        assert!(out.contains("\x1b\\"));
    }
}
