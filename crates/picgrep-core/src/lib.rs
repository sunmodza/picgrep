//! Core data contracts, normalized bounding-box geometry, manifest types, and paths for `picgrep`.

use std::path::{Path, PathBuf};

/// Normalized bounding box in `[0.0, 1.0]` image coordinates (`[x1, y1, x2, y2]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundingBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl BoundingBox {
    /// Creates a normalized bounding box, clamping coordinates into `[0.0, 1.0]`
    /// and ensuring `x1 <= x2` and `y1 <= y2`.
    pub fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        let (x1, x2) = if x1 <= x2 { (x1, x2) } else { (x2, x1) };
        let (y1, y2) = if y1 <= y2 { (y1, y2) } else { (y2, y1) };
        Self {
            x1: x1.clamp(0.0, 1.0),
            y1: y1.clamp(0.0, 1.0),
            x2: x2.clamp(0.0, 1.0),
            y2: y2.clamp(0.0, 1.0),
        }
    }

    pub fn width(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    pub fn height(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }

    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }

    pub fn center(&self) -> (f32, f32) {
        ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)
    }
}

/// Object detection entry produced by a detector model.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub label: String,
    pub box_coords: BoundingBox,
    pub conf: f32,
    pub attrs: Vec<String>,
}

/// Image-level scene or quality tag produced by a classifier or enricher.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneTag {
    pub tag: String,
    pub conf: f32,
}

/// Text span produced by an OCR runner.
#[derive(Debug, Clone, PartialEq)]
pub struct OcrSpan {
    pub text: String,
    pub box_coords: BoundingBox,
    pub conf: f32,
}

/// Standard inference output contract per `(image, package)`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InferenceOutput {
    pub detections: Vec<Detection>,
    pub scene_tags: Vec<SceneTag>,
    pub ocr_spans: Vec<OcrSpan>,
}

/// Capability role declared in a package `manifest.yaml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    Detector,
    Classifier,
    Enricher,
    Ocr,
    OpenVocab,
}

/// Relative compute cost tier used by the query planner for short-circuit ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CostTier {
    VeryLow = 0,
    Low = 1,
    Medium = 2,
    High = 3,
}

/// Local directory layout under `~/.picgrep/` (overridable via `PICGREP_HOME`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PicgrepPaths {
    pub root: PathBuf,
}

impl PicgrepPaths {
    pub fn from_root(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn config_file(&self) -> PathBuf {
        self.root.join("config.toml")
    }

    pub fn registry_dir(&self) -> PathBuf {
        self.root.join("registry")
    }

    pub fn packages_dir(&self) -> PathBuf {
        self.root.join("packages")
    }

    pub fn weights_dir(&self) -> PathBuf {
        self.root.join("weights")
    }

    pub fn cache_db(&self) -> PathBuf {
        self.root.join("cache.sqlite")
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounding_box_clamps_and_orders_coords() {
        let b = BoundingBox::new(1.5, 0.8, -0.2, 0.2);
        assert_eq!(b.x1, 0.0);
        assert_eq!(b.x2, 1.0);
        assert_eq!(b.y1, 0.2);
        assert_eq!(b.y2, 0.8);
        assert!((b.area() - 0.6).abs() < 1e-6);
    }

    #[test]
    fn cost_tier_ordering_is_cheapest_first() {
        assert!(CostTier::VeryLow < CostTier::Low);
        assert!(CostTier::Low < CostTier::Medium);
        assert!(CostTier::Medium < CostTier::High);
    }

    #[test]
    fn paths_match_spec_layout() {
        let paths = PicgrepPaths::from_root("/tmp/.picgrep");
        assert_eq!(
            paths.config_file(),
            PathBuf::from("/tmp/.picgrep/config.toml")
        );
        assert_eq!(
            paths.cache_db(),
            PathBuf::from("/tmp/.picgrep/cache.sqlite")
        );
        assert_eq!(paths.weights_dir(), PathBuf::from("/tmp/.picgrep/weights"));
    }
}
