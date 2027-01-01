use std::borrow::Cow;

use picgrep_core::{Detection, InferenceOutput, SceneTag};

use crate::decode::{crop_pixels, crop_rgb, long_image_tiles, resize_rgb, wrap_hue, DecodedImage};
use crate::error::RunnerError;
use crate::Runner;

/// Built-in deterministic image quality, sharpness, exposure, and aspect-ratio heuristic runner (`builtin/quality`).
#[derive(Debug, Clone)]
pub struct QualityRunner {
    package_id: String,
}

impl QualityRunner {
    pub fn new(package_id: impl Into<String>) -> Self {
        Self {
            package_id: package_id.into(),
        }
    }

    pub fn analyze(&self, img: &DecodedImage) -> Result<InferenceOutput, RunnerError> {
        let mut tags = Vec::new();

        // Downscale large images to max 256px side for fast, scale-consistent Laplacian & luminance stats.
        let (rgb_slice, w, h) = shrink_for_analysis(img)?;

        let n_pixels = (w as usize) * (h as usize);
        let (luma, luma_sum) = luma_of(&rgb_slice);
        let mean_luma = (luma_sum / n_pixels.max(1) as f64) as f32;

        // Discrete 4-neighbor Laplacian variance for sharpness/blur detection.
        let lap_var = match long_image_tiles(img.width, img.height, ANALYSIS_SIDE) {
            None => laplacian_variance(&luma, w as usize, h as usize),
            // A full-page capture would be shrunk until its text is a gray mush. Empty parts of
            // a page are smooth, so the sharpest tile decides.
            Some(tiles) => {
                let mut sharpest = 0.0_f32;
                for tile in tiles {
                    sharpest = sharpest.max(sharpness(&crop_pixels(img, tile))?);
                }
                sharpest
            }
        };
        const BLUR_THRESHOLD: f32 = 80.0;
        if lap_var < BLUR_THRESHOLD {
            let conf = (1.0 - (lap_var / BLUR_THRESHOLD) * 0.45).clamp(0.55, 0.99);
            tags.push(SceneTag {
                tag: "blur".into(),
                conf,
            });
        } else {
            let conf = (0.55 + ((lap_var - BLUR_THRESHOLD) / 400.0).min(0.44)).clamp(0.55, 0.99);
            tags.push(SceneTag {
                tag: "sharp".into(),
                conf,
            });
        }

        // Brightness / exposure heuristics.
        if mean_luma < 60.0 {
            let conf = (1.0 - (mean_luma / 60.0) * 0.45).clamp(0.55, 0.99);
            tags.push(SceneTag {
                tag: "dark".into(),
                conf,
            });
            if mean_luma < 30.0 {
                tags.push(SceneTag {
                    tag: "underexposed".into(),
                    conf,
                });
            }
        } else if mean_luma > 200.0 {
            let conf = (0.55 + ((mean_luma - 200.0) / 55.0) * 0.44).clamp(0.55, 0.99);
            tags.push(SceneTag {
                tag: "bright".into(),
                conf,
            });
            if mean_luma > 235.0 {
                tags.push(SceneTag {
                    tag: "overexposed".into(),
                    conf,
                });
            }
        }

        // Aspect ratio tags.
        let ratio = img.width as f32 / img.height.max(1) as f32;
        if ratio > 1.1 {
            tags.push(SceneTag {
                tag: "landscape".into(),
                conf: 0.99,
            });
        } else if ratio < 0.909 {
            tags.push(SceneTag {
                tag: "portrait".into(),
                conf: 0.99,
            });
        } else {
            tags.push(SceneTag {
                tag: "square".into(),
                conf: 0.99,
            });
        }

        // Resolution tags.
        if img.width.max(img.height) >= 1280 && img.width.min(img.height) >= 720 {
            tags.push(SceneTag {
                tag: "hd".into(),
                conf: 0.99,
            });
        }
        if img.width < 400 || img.height < 400 {
            tags.push(SceneTag {
                tag: "lowres".into(),
                conf: 0.99,
            });
        }

        Ok(InferenceOutput {
            scene_tags: tags,
            ..Default::default()
        })
    }
}

impl Runner for QualityRunner {
    fn package_id(&self) -> &str {
        &self.package_id
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        _prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        batch
            .iter()
            .map(|img| {
                let mut out = self.analyze(img)?;
                out.scene_tags.retain(|t| t.conf >= conf_floor);
                Ok(out)
            })
            .collect()
    }
}

/// Longest side at which the image statistics are measured.
const ANALYSIS_SIDE: u32 = 256;

fn shrink_for_analysis(img: &DecodedImage) -> Result<(Cow<'_, [u8]>, u32, u32), RunnerError> {
    let max_side = img.width.max(img.height);
    if max_side <= ANALYSIS_SIDE {
        return Ok((Cow::Borrowed(&img.rgb), img.width, img.height));
    }
    let scale = ANALYSIS_SIDE as f32 / max_side as f32;
    let w = ((img.width as f32 * scale).round() as u32).max(4);
    let h = ((img.height as f32 * scale).round() as u32).max(4);
    Ok((Cow::Owned(resize_rgb(img, w, h)?), w, h))
}

/// The brightness of each pixel, and the sum of them all.
fn luma_of(rgb: &[u8]) -> (Vec<f32>, f64) {
    let mut luma = Vec::with_capacity(rgb.len() / 3);
    let mut luma_sum = 0.0_f64;
    for chunk in rgb.as_chunks::<3>().0 {
        let y =
            0.299 * f64::from(chunk[0]) + 0.587 * f64::from(chunk[1]) + 0.114 * f64::from(chunk[2]);
        luma_sum += y;
        luma.push(y as f32);
    }
    (luma, luma_sum)
}

fn sharpness(img: &DecodedImage) -> Result<f32, RunnerError> {
    let (rgb, w, h) = shrink_for_analysis(img)?;
    Ok(laplacian_variance(&luma_of(&rgb).0, w as usize, h as usize))
}

fn laplacian_variance(luma: &[f32], w: usize, h: usize) -> f32 {
    if w < 3 || h < 3 {
        return 0.0;
    }
    let count = ((w - 2) * (h - 2)) as f64;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for y in 1..(h - 1) {
        let row = y * w;
        for x in 1..(w - 1) {
            let center = luma[row + x];
            let lap = luma[row - w + x] + luma[row + w + x] + luma[row + x - 1] + luma[row + x + 1]
                - 4.0 * center;
            let v = f64::from(lap);
            sum += v;
            sum_sq += v * v;
        }
    }
    let mean = sum / count;
    ((sum_sq / count) - mean * mean).max(0.0) as f32
}

/// Built-in HSV dominant color enricher and scene color tagger (`builtin/color`).
#[derive(Debug, Clone)]
pub struct ColorRunner {
    package_id: String,
}

impl ColorRunner {
    pub fn new(package_id: impl Into<String>) -> Self {
        Self {
            package_id: package_id.into(),
        }
    }

    pub fn classify_colors(&self, img: &DecodedImage, conf_floor: f32) -> Vec<SceneTag> {
        const NAMES: [&str; 12] = [
            "red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "white", "gray",
            "black", "brown",
        ];
        let mut counts = [0u64; 12];
        let total = (img.width as u64) * (img.height as u64);
        if total == 0 {
            return Vec::new();
        }

        // Stride sampling for very large images while remaining 100% deterministic.
        // A stride that shares a factor with the width would only ever see a few columns.
        let mut stride = (total / 16_384).max(1);
        while gcd(stride, u64::from(img.width)) != 1 {
            stride += 1;
        }
        let mut sampled = 0u64;
        for chunk in img.rgb.as_chunks::<3>().0.iter().step_by(stride as usize) {
            let idx = rgb_to_color_bucket(chunk[0], chunk[1], chunk[2]);
            counts[idx] += 1;
            sampled += 1;
        }

        let mut tags = Vec::new();
        for (i, &c) in counts.iter().enumerate() {
            let ratio = (c as f32) / (sampled.max(1) as f32);
            if ratio >= conf_floor {
                tags.push(SceneTag {
                    tag: NAMES[i].to_string(),
                    conf: ratio,
                });
            }
        }
        tags.sort_by(|a, b| b.conf.total_cmp(&a.conf).then_with(|| a.tag.cmp(&b.tag)));
        tags
    }
}

/// Share of an object that must have a color before the object counts as `red`. Another clause of the query can lower
/// the floor of the whole stage (`red~0.01`), which must not give every object more colors.
const MIN_OBJECT_COLOR_SHARE: f32 = 0.15;

impl Runner for ColorRunner {
    fn package_id(&self) -> &str {
        &self.package_id
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        _prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        Ok(batch
            .iter()
            .map(|img| InferenceOutput {
                scene_tags: self.classify_colors(img, conf_floor),
                ..Default::default()
            })
            .collect())
    }

    fn enrich_detections(
        &self,
        img: &DecodedImage,
        detections: &mut [Detection],
        conf_floor: f32,
    ) -> Result<(), RunnerError> {
        for det in detections.iter_mut() {
            let crop = crop_rgb(img, det.bbox);
            let color_tags = self.classify_colors(&crop, conf_floor.max(MIN_OBJECT_COLOR_SHARE));
            for tag in color_tags {
                if !det.attrs.contains(&tag.tag) {
                    det.attrs.push(tag.tag);
                }
            }
        }
        Ok(())
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn rgb_to_color_bucket(r: u8, g: u8, b: u8) -> usize {
    let rf = f32::from(r) / 255.0;
    let gf = f32::from(g) / 255.0;
    let bf = f32::from(b) / 255.0;

    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let delta = max - min;

    let v = max;
    let s = if max <= 1e-6 { 0.0 } else { delta / max };

    // Achromatic buckets: black (10), white (8), gray (9)
    if v < 0.16 {
        return 10; // black
    }
    if s < 0.15 {
        if v > 0.85 {
            return 8; // white
        }
        return 9; // gray
    }
    // Dark shadows have a weak tint that nobody would name.
    if v < 0.30 && s < 0.25 {
        return 9; // gray
    }

    let hue = if delta <= 1e-6 {
        0.0
    } else if (max - rf).abs() <= 1e-6 {
        60.0 * wrap_hue((gf - bf) / delta)
    } else if (max - gf).abs() <= 1e-6 {
        60.0 * (((bf - rf) / delta) + 2.0)
    } else {
        60.0 * (((rf - gf) / delta) + 4.0)
    };

    // Brown: dark orange, or a paler one that is not bright (tan, wood, skin)
    if (15.0..45.0).contains(&hue) && (v < 0.70 || (s < 0.60 && v < 0.86)) {
        return 11; // brown
    }
    if (10.0..15.0).contains(&hue) && v < 0.55 && s > 0.25 {
        return 11; // brown
    }
    // Pink: high-value desaturated red/magenta
    if ((315.0..=360.0).contains(&hue) || hue < 15.0) && v > 0.72 && s < 0.55 {
        return 7; // pink
    }

    match hue {
        h if !(15.0..345.0).contains(&h) => 0, // red
        h if h < 45.0 => 1,                    // orange
        h if h < 72.0 => 2,                    // yellow
        h if h < 165.0 => 3,                   // green
        h if h < 200.0 => 4,                   // cyan
        h if h < 260.0 => 5,                   // blue
        h if h < 315.0 => 6,                   // purple
        _ => 7,                                // pink
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    /// The name given to an image filled with one color.
    fn name_of(rgb: [u8; 3]) -> String {
        let img = DecodedImage {
            path: PathBuf::from("solid.png"),
            width: 1,
            height: 1,
            rgb: rgb.to_vec(),
        };
        let mut tags = ColorRunner::new("core/color").classify_colors(&img, 0.5);
        assert_eq!(tags.len(), 1, "{rgb:?} should get exactly one name");
        tags.remove(0).tag
    }

    #[test]
    fn a_low_threshold_elsewhere_gives_an_object_no_more_colors() {
        let mut rgb = [220, 20, 20].repeat(95);
        rgb.extend([30, 80, 220].repeat(5));
        let img = DecodedImage {
            path: PathBuf::from("mostly_red.png"),
            width: 10,
            height: 10,
            rgb,
        };
        let colors = |conf_floor| {
            let mut found = [Detection {
                label: "cup".into(),
                bbox: picgrep_core::BoundingBox::new(0.0, 0.0, 1.0, 1.0),
                conf: 0.9,
                attrs: vec![],
            }];
            let runner = ColorRunner::new("core/color");
            runner
                .enrich_detections(&img, &mut found, conf_floor)
                .unwrap();
            found[0].attrs.clone()
        };
        assert_eq!(colors(0.01), ["red"]);
        assert_eq!(colors(0.01), colors(0.15));
    }

    #[test]
    fn every_color_gets_the_name_people_expect() {
        let cases = [
            // Plain colors
            ([220, 20, 20], "red"),
            ([255, 140, 0], "orange"),
            ([255, 220, 0], "yellow"),
            ([30, 160, 50], "green"),
            ([0, 200, 220], "cyan"),
            ([30, 80, 220], "blue"),
            ([130, 40, 200], "purple"),
            ([255, 105, 180], "pink"),
            ([250, 250, 250], "white"),
            ([128, 128, 128], "gray"),
            ([10, 10, 10], "black"),
            ([130, 70, 20], "brown"),
            // The same hue gets another name when it is darker
            ([250, 135, 40], "orange"),
            ([125, 67, 20], "brown"),
            ([0, 0, 128], "blue"),
            ([0, 0, 30], "black"),
            // ... or paler
            ([255, 30, 30], "red"),
            ([255, 160, 160], "pink"),
            ([235, 240, 250], "white"),
            ([100, 105, 110], "gray"),
            // Brown things: sienna, tan, wood, leather, khaki, skin
            ([160, 82, 45], "brown"),
            ([210, 180, 140], "brown"),
            ([150, 111, 80], "brown"),
            ([172, 100, 60], "brown"),
            ([195, 176, 145], "brown"),
            ([141, 85, 60], "brown"),
            // ... but not chocolate, peru and dark reds
            ([210, 105, 30], "orange"),
            ([205, 133, 63], "orange"),
            ([178, 34, 34], "red"),
            ([139, 0, 0], "red"),
            ([114, 47, 55], "red"),
            ([165, 42, 42], "red"),
            // Warm shadows
            ([50, 42, 38], "gray"),
            ([60, 50, 46], "gray"),
            // Reds on both sides of hue 0
            ([220, 20, 60], "red"),
            ([220, 50, 20], "red"),
        ];
        for (rgb, expected) in cases {
            assert_eq!(name_of(rgb), expected, "{rgb:?}");
        }
    }

    fn painted(width: u32, height: u32, color: impl Fn(u32, u32) -> [u8; 3]) -> DecodedImage {
        DecodedImage {
            path: PathBuf::from("painted.png"),
            width,
            height,
            rgb: (0..height)
                .flat_map(|y| (0..width).map(move |x| (x, y)))
                .flat_map(|(x, y)| color(x, y))
                .collect(),
        }
    }

    #[test]
    fn a_regular_pattern_does_not_hide_the_main_color() {
        for (size, period) in [(2048, 256), (1024, 64)] {
            let img = painted(size, size, |x, _| {
                if x % period == 0 {
                    [220, 20, 20]
                } else {
                    [30, 80, 220]
                }
            });
            let tags = ColorRunner::new("core/color").classify_colors(&img, 0.1);
            assert_eq!(tags.len(), 1, "{size}: {tags:?}");
            assert_eq!(tags[0].tag, "blue");
            assert!(tags[0].conf > 0.9);
        }
    }

    fn quality_tags(img: &DecodedImage) -> Vec<String> {
        let out = QualityRunner::new("core/quality").analyze(img).unwrap();
        out.scene_tags.into_iter().map(|t| t.tag).collect()
    }

    #[test]
    fn hd_does_not_depend_on_how_the_image_is_turned() {
        for (w, h, hd) in [
            (1920, 1080, true),
            (1080, 1920, true),
            (1280, 700, false),
            (700, 1280, false),
        ] {
            let tags = quality_tags(&painted(w, h, |_, _| [90; 3]));
            assert_eq!(tags.contains(&"hd".into()), hd, "{w}x{h}");
        }
    }

    #[test]
    fn a_long_page_is_as_sharp_as_its_sharpest_part() {
        // Text-like lines at the top of a mostly empty page.
        let page = |height: u32, contrast: u8| {
            painted(640, height, move |x, y| {
                let ink = y < 600 && y % 16 < 8 && x % 12 < 7 && (x / 60 + y / 16) % 5 != 0;
                [if ink { 255 - contrast } else { 255 }; 3]
            })
        };
        for height in [480, 900, 6000] {
            let tags = quality_tags(&page(height, 250));
            assert!(tags.contains(&"sharp".into()), "{height}: {tags:?}");
            let tags = quality_tags(&page(height, 6));
            assert!(tags.contains(&"blur".into()), "{height}: {tags:?}");
        }
    }
}
