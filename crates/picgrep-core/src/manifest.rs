use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::CoreError;

/// Capability role declared in a package `manifest.yaml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Detector,
    Classifier,
    Enricher,
    Ocr,
    OpenVocab,
}

impl Role {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Detector => "detector",
            Self::Classifier => "classifier",
            Self::Enricher => "enricher",
            Self::Ocr => "ocr",
            Self::OpenVocab => "open_vocab",
        }
    }

    /// Returns `true` if detections from this role carry bounding boxes usable in spatial relations.
    pub fn supports_spatial(&self) -> bool {
        matches!(self, Self::Detector | Self::Ocr)
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Relative compute cost tier used by the query planner for short-circuit ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CostTier {
    VeryLow = 0,
    Low = 1,
    Medium = 2,
    High = 3,
}

impl CostTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::VeryLow => "very_low",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

impl fmt::Display for CostTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Model weight file descriptor with upstream URL and required SHA-256 checksum.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightSource {
    pub name: String,
    pub url: String,
    pub sha256: String,
    #[serde(default)]
    pub size_bytes: Option<u64>,
}

/// Transport protocol for Tier-2 isolated plugins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginTransport {
    Stdio,
    UnixSocket,
    Http,
}

/// Configuration block for Tier-2 external isolated plugins.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginSpec {
    pub transport: PluginTransport,
    #[serde(default)]
    pub command: Vec<String>,
    #[serde(default)]
    pub endpoint: Option<String>,
    #[serde(default)]
    pub env_type: Option<String>,
}

/// Channel ordering expected by an ONNX vision model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorOrder {
    #[default]
    Rgb,
    Bgr,
}

/// Pixel value normalization expected by an ONNX vision model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputScale {
    /// `[0.0, 1.0]` via `pixel / 255.0` (YOLOv8 / YOLOv11 default).
    #[default]
    Unit,
    /// `[0.0, 255.0]` raw float32 values (Official Megvii YOLOX default).
    Raw255,
    /// `[-1.0, 1.0]` via `(pixel / 255.0 - 0.5) / 0.5` (RapidOCR PP-OCRv4 `rec.onnx` default).
    Symmetric,
    /// ImageNet `(pixel / 255.0 - mean) / std` (RapidOCR `det.onnx` / classifiers).
    Imagenet,
}

/// Letterbox alignment strategy for object detectors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LetterboxAlign {
    #[default]
    Center,
    TopLeft,
}

/// Manifest-configurable pre/post-processing specification for Tier-1 Zero-Code ONNX models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreprocessSpec {
    #[serde(default)]
    pub color_order: ColorOrder,
    #[serde(default)]
    pub scale: InputScale,
    #[serde(default = "default_pad_value")]
    pub pad_value: u8,
    #[serde(default)]
    pub letterbox_align: LetterboxAlign,
    /// For YOLOX/YOLOv5 `[B, N, 5+C]` outputs: `true` applies anchor-free stride `[8, 16, 32]` grid decoding;
    /// `false` treats box outputs as already decoded (`decode_in_inference = true`).
    #[serde(default)]
    pub decode_grid: bool,
    /// Optional character dictionary filename (e.g. `ppocr_keys_v1.txt`) inside the package directory.
    #[serde(default)]
    pub dict_file: Option<String>,
    /// Whether CTC decoding appends a space (`' '`) at index `dict_len + 1` (PaddleOCR/RapidOCR `use_space_char`).
    #[serde(default = "default_true")]
    pub use_space_char: bool,
    /// Output activation for classifiers/DETR: `"softmax"` (default single-label) or `"sigmoid"` (multi-label).
    #[serde(default)]
    pub activation: Option<String>,
    /// Box coordinate layout for DETR/RT-DETR runners: `"cxcywh"` (default) or `"xyxy"`.
    #[serde(default)]
    pub box_format: Option<String>,
    /// Optional score divisor for regression/aesthetic runners (e.g. `10.0` normalizes 0..10 to 0..1).
    #[serde(default)]
    pub score_scale: Option<f32>,
    /// Optional Hugging Face `tokenizer.json` asset filename (for SigLIP / multilingual open-vocab runners).
    #[serde(default)]
    pub tokenizer_file: Option<String>,
    /// Optional per-channel mean override (in `[0, 1]` scale) for custom normalization.
    #[serde(default)]
    pub mean: Option<[f32; 3]>,
    /// Optional per-channel std override (in `[0, 1]` scale) for custom normalization.
    #[serde(default)]
    pub std: Option<[f32; 3]>,
}

fn default_pad_value() -> u8 {
    114
}

fn default_true() -> bool {
    true
}

impl Default for PreprocessSpec {
    fn default() -> Self {
        Self {
            color_order: ColorOrder::Rgb,
            scale: InputScale::Unit,
            pad_value: default_pad_value(),
            letterbox_align: LetterboxAlign::Center,
            decode_grid: false,
            dict_file: None,
            use_space_char: true,
            activation: None,
            box_format: None,
            score_scale: None,
            tokenizer_file: None,
            mean: None,
            std: None,
        }
    }
}

/// Capability manifest (`manifest.yaml`) for a model package.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub id: String,
    pub version: String,
    pub license: String,
    #[serde(default)]
    pub commercial_use: Option<bool>,
    #[serde(default)]
    pub description: String,
    pub role: Role,
    pub cost: CostTier,
    pub runner: String,
    #[serde(default = "default_confidence")]
    pub default_conf: f32,
    /// Minimum confidence floor used when caching inference outputs so threshold tuning (`~0.8` -> `~0.6`) hits cache.
    #[serde(default)]
    pub cache_conf_floor: Option<f32>,
    /// Estimated inference latency per image in milliseconds (used to break ties within the same `CostTier`).
    #[serde(default)]
    pub est_ms: Option<f32>,
    #[serde(default)]
    pub input_size: Option<[u32; 2]>,
    #[serde(default)]
    pub preprocess: PreprocessSpec,
    #[serde(default)]
    pub classes: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub aliases: BTreeMap<String, String>,
    #[serde(default)]
    pub weights: Vec<WeightSource>,
    /// Auxiliary SHA-256 verified files stored in `~/.picgrep/packages/<id>/<name>` (e.g. OCR dictionaries, tokenizers).
    #[serde(default)]
    pub assets: Vec<WeightSource>,
    #[serde(default)]
    pub plugin: Option<PluginSpec>,
}

fn default_confidence() -> f32 {
    0.35
}

/// Bundle manifest (`bundles/<name>.yaml`) grouping multiple packages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleManifest {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub packages: Vec<String>,
}

impl Manifest {
    /// Parses a manifest from YAML and validates required fields.
    pub fn from_yaml(yaml: &str) -> Result<Self, CoreError> {
        let m: Self = serde_yaml::from_str(yaml)?;
        m.validate()?;
        Ok(m)
    }

    /// Validates manifest schema invariants.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.id.trim().is_empty() || !self.id.contains('/') {
            return Err(CoreError::InvalidManifest(format!(
                "package id '{}' must be formatted as '<namespace>/<name>'",
                self.id
            )));
        }
        if self.version.trim().is_empty() {
            return Err(CoreError::InvalidManifest(format!(
                "package '{}' must declare a non-empty version",
                self.id
            )));
        }
        if self.license.trim().is_empty() {
            return Err(CoreError::InvalidManifest(format!(
                "package '{}' must declare a license",
                self.id
            )));
        }
        if !(0.0..=1.0).contains(&self.default_conf) {
            return Err(CoreError::InvalidManifest(format!(
                "package '{}' default_conf {} must be within [0.0, 1.0]",
                self.id, self.default_conf
            )));
        }
        if self.runner.trim().is_empty() {
            return Err(CoreError::InvalidManifest(format!(
                "package '{}' must declare a runner",
                self.id
            )));
        }
        for w in &self.weights {
            if w.sha256.len() != 64 || !w.sha256.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(CoreError::InvalidManifest(format!(
                    "weight '{}' in package '{}' must have a 64-char hex sha256",
                    w.name, self.id
                )));
            }
        }
        for a in &self.assets {
            if a.name.trim().is_empty()
                || a.name.contains('/')
                || a.name.contains('\\')
                || a.name.contains("..")
            {
                return Err(CoreError::InvalidManifest(format!(
                    "asset '{}' in package '{}' must be a safe single filename",
                    a.name, self.id
                )));
            }
            if a.sha256.len() != 64 || !a.sha256.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(CoreError::InvalidManifest(format!(
                    "asset '{}' in package '{}' must have a 64-char hex sha256",
                    a.name, self.id
                )));
            }
        }
        if self.is_tier2() && self.plugin.is_none() {
            return Err(CoreError::InvalidManifest(format!(
                "Tier-2 plugin package '{}' must include a `plugin` configuration block",
                self.id
            )));
        }
        Ok(())
    }

    /// Returns `true` if this package executes external code (Tier-2 plugin).
    pub fn is_tier2(&self) -> bool {
        self.plugin.is_some() || self.runner.starts_with("plugin")
    }

    /// Returns `true` if the package license permits commercial use.
    pub fn is_commercial_friendly(&self) -> bool {
        if let Some(flag) = self.commercial_use {
            return flag;
        }
        let lic = self.license.to_ascii_lowercase();
        let non_commercial_markers = ["nc", "agpl", "non-commercial", "noncommercial", "research"];
        if non_commercial_markers.iter().any(|m| lic.contains(m)) {
            return false;
        }
        let permissive = [
            "mit",
            "apache",
            "bsd",
            "isc",
            "mpl",
            "cc0",
            "unlicense",
            "zlib",
        ];
        permissive.iter().any(|p| lic.contains(p))
    }

    /// Returns the short namespace prefix (e.g., `"yolo"` for `"yolo/coco"` or `"factory"` for `"factory/box-det"`).
    pub fn namespace(&self) -> &str {
        self.id.split('/').next().unwrap_or(&self.id)
    }

    /// Returns all canonical vocabulary terms exposed by this package (`classes` + `tags`).
    pub fn vocab_terms(&self) -> Vec<&str> {
        self.classes
            .iter()
            .chain(self.tags.iter())
            .map(String::as_str)
            .collect()
    }

    /// Resolves an alias to its canonical class/tag name if present in this manifest.
    pub fn resolve_alias<'a>(&'a self, term: &'a str) -> &'a str {
        self.aliases.get(term).map(String::as_str).unwrap_or(term)
    }

    /// Effective confidence floor used for caching/inference so raising or lowering term thresholds
    /// above this floor (e.g. `~0.8` -> `~0.6` -> `~0.35`) achieves 100% cache reuse.
    pub fn effective_cache_floor(&self, min_requested_conf: f32) -> f32 {
        let base_floor = self.cache_conf_floor.unwrap_or_else(|| match self.role {
            Role::Detector | Role::Ocr | Role::OpenVocab => self.default_conf.min(0.15),
            Role::Classifier | Role::Enricher => self.default_conf.min(0.15),
        });
        min_requested_conf.min(base_floor).clamp(0.0, 1.0)
    }

    /// Estimated latency in milliseconds when no adaptive hardware measurement exists yet.
    pub fn default_est_ms(&self) -> f32 {
        self.est_ms.unwrap_or(match self.cost {
            CostTier::VeryLow => 0.5,
            CostTier::Low => 5.0,
            CostTier::Medium => 20.0,
            CostTier::High => 80.0,
        })
    }

    /// Checks whether `term` (or its alias) is declared in this manifest's classes or tags.
    pub fn supports_term(&self, term: &str) -> bool {
        let canonical = self.resolve_alias(term);
        self.classes.iter().any(|c| c == canonical) || self.tags.iter().any(|t| t == canonical)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_starter_yaml_manifest() {
        let yaml = r#"
id: yolo/coco
version: 1.0.0
license: Apache-2.0
commercial_use: true
description: COCO detector
role: detector
cost: medium
runner: onnx-yolo
default_conf: 0.35
classes: [cat, dog, sofa]
aliases:
  couch: sofa
weights:
  - name: yolov8n.onnx
    url: https://example.com/yolov8n.onnx
    sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
"#;
        let m = Manifest::from_yaml(yaml).unwrap();
        assert_eq!(m.id, "yolo/coco");
        assert_eq!(m.namespace(), "yolo");
        assert_eq!(m.resolve_alias("couch"), "sofa");
        assert!(m.supports_term("couch"));
        assert!(m.supports_term("cat"));
        assert!(!m.supports_term("unicorn"));
        assert!(m.is_commercial_friendly());
        assert!(!m.is_tier2());
    }

    #[test]
    fn rejects_invalid_manifest_fields() {
        let bad_sha = r#"
id: custom/bad
version: 1.0.0
license: MIT
role: detector
cost: low
runner: onnx-yolo
weights:
  - name: model.onnx
    url: https://example.com/m.onnx
    sha256: short
"#;
        assert!(Manifest::from_yaml(bad_sha).is_err());

        let bad_id = r#"
id: noslash
version: 1.0.0
license: MIT
role: classifier
cost: very_low
runner: builtin/quality
"#;
        assert!(Manifest::from_yaml(bad_id).is_err());
    }

    #[test]
    fn commercial_license_detection() {
        let yaml_agpl = r#"
id: yolo/ultralytics
version: 1.0.0
license: AGPL-3.0
role: detector
cost: medium
runner: onnx-yolo
"#;
        let m = Manifest::from_yaml(yaml_agpl).unwrap();
        assert!(!m.is_commercial_friendly());

        let yaml_mit = r#"
id: core/quality
version: 1.0.0
license: MIT
role: classifier
cost: very_low
runner: builtin/quality
"#;
        let m2 = Manifest::from_yaml(yaml_mit).unwrap();
        assert!(m2.is_commercial_friendly());
    }
}
