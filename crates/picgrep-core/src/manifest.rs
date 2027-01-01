use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::CoreError;
use crate::names::{validate_file_name, validate_package_id};

/// Part of every cache key. Raise it whenever the same model would give another result for the same
/// file (image decoding, resizing, built-in inference) or the stored form of
/// [`InferenceOutput`](crate::InferenceOutput) changes.
pub const PIPELINE_REV: u32 = 1;

/// Largest accepted model input side. The largest official pack uses 1024.
const MAX_INPUT_SIDE: u32 = 8192;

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

impl PluginSpec {
    /// SHA-256 over everything that decides which code runs or which server is called.
    pub fn trust_digest(&self) -> String {
        sha256_of_json(&(self.transport, &self.command, &self.endpoint))
    }

    /// What the user approves when trusting this plugin, such as `command: ["python", "run.py"]`.
    pub fn target(&self) -> String {
        match self.transport {
            PluginTransport::Stdio => format!("command: {:?}", self.command),
            PluginTransport::UnixSocket | PluginTransport::Http => {
                format!("endpoint: {:?}", self.endpoint.as_deref().unwrap_or(""))
            }
        }
    }
}

/// JSON keeps the parts apart, so `["a b"]` and `["a", "b"]` get different digests.
fn sha256_of_json(value: &impl Serialize) -> String {
    let json = serde_json::to_vec(value).expect("plain data always serializes");
    format!("{:x}", Sha256::digest(json))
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
        validate_package_id(&self.id).map_err(|e| CoreError::InvalidManifest(e.to_string()))?;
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
        self.validate_numbers()?;
        for w in &self.weights {
            self.validate_file("weight", &w.name)?;
            if w.sha256.len() != 64 || !w.sha256.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(CoreError::InvalidManifest(format!(
                    "weight '{}' in package '{}' must have a 64-char hex sha256",
                    w.name, self.id
                )));
            }
        }
        for a in &self.assets {
            self.validate_file("asset", &a.name)?;
            if a.name.eq_ignore_ascii_case("manifest.yaml") {
                return Err(CoreError::InvalidManifest(format!(
                    "asset '{}' in package '{}' would replace the manifest",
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
        let preprocess = &self.preprocess;
        for (field, name) in [
            ("dict_file", &preprocess.dict_file),
            ("tokenizer_file", &preprocess.tokenizer_file),
        ] {
            if let Some(name) = name {
                self.validate_file(field, name)?;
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

    fn validate_file(&self, field: &str, name: &str) -> Result<(), CoreError> {
        validate_file_name(name).map_err(|e| {
            CoreError::InvalidManifest(format!("{field} in package '{}': {e}", self.id))
        })
    }

    /// Rejects numbers that would make a runner panic or divide by zero.
    fn validate_numbers(&self) -> Result<(), CoreError> {
        let usable_divisor = |v: &f32| v.is_finite() && *v != 0.0;
        let pre = &self.preprocess;
        let problem = if self
            .input_size
            .is_some_and(|size| size.iter().any(|side| !(1..=MAX_INPUT_SIDE).contains(side)))
        {
            format!("input_size must be within [1, {MAX_INPUT_SIDE}] on both sides")
        } else if self
            .cache_conf_floor
            .is_some_and(|v| !(0.0..=1.0).contains(&v))
        {
            "cache_conf_floor must be within [0.0, 1.0]".to_string()
        } else if self.est_ms.is_some_and(|v| !(v.is_finite() && v >= 0.0)) {
            "est_ms must be a number that is not negative".to_string()
        } else if pre.mean.is_some_and(|m| !m.iter().all(|v| v.is_finite())) {
            "preprocess.mean must contain only finite numbers".to_string()
        } else if pre.std.is_some_and(|s| !s.iter().all(usable_divisor)) {
            "preprocess.std must contain only finite numbers other than 0".to_string()
        } else if pre.score_scale.is_some_and(|v| !usable_divisor(&v)) {
            "preprocess.score_scale must be a finite number other than 0".to_string()
        } else {
            return Ok(());
        };
        Err(CoreError::InvalidManifest(format!(
            "package '{}': {problem}",
            self.id
        )))
    }

    /// Short hash of everything that decides what the model returns for an image. Changes when a pack
    /// is published or added again under the same version with other weights, classes or settings.
    pub fn inference_revision(&self) -> String {
        // The name counts because some runners use it to tell the weights of a pack apart.
        fn files(files: &[WeightSource]) -> Vec<(&str, String)> {
            files
                .iter()
                .map(|f| match f.sha256.as_str() {
                    "" => (f.name.as_str(), f.url.clone()),
                    sha256 => (f.name.as_str(), sha256.to_ascii_lowercase()),
                })
                .collect()
        }
        let mut revision = sha256_of_json(&(
            PIPELINE_REV,
            self.role,
            &self.runner,
            files(&self.weights),
            files(&self.assets),
            self.input_size,
            &self.preprocess,
            &self.classes,
            &self.tags,
            &self.plugin,
        ));
        revision.truncate(12);
        revision
    }

    /// The version to use in cache keys and timing rows: `<version>+<inference_revision>`.
    pub fn cache_version(&self) -> String {
        format!("{}+{}", self.version, self.inference_revision())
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
        // Whole words only: "Limited" contains "mit" and "Licence" contains "nc".
        let lic = self.license.to_lowercase();
        let words = || {
            lic.split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
        };
        let restricted = |word: &str| {
            matches!(word, "nc" | "limited" | "evaluation")
                || word.starts_with("gpl")
                || word.starts_with("agpl")
        };
        // Joined, so that "non-commercial" and "non commercial" read the same.
        let joined: String = words().collect();
        if joined.contains("noncommercial")
            || joined.contains("research")
            || words().any(restricted)
        {
            return false;
        }
        words().any(|word| {
            let family = word.trim_end_matches(|c: char| c.is_ascii_digit());
            matches!(
                word,
                "mit" | "isc" | "zlib" | "ncsa" | "unlicense" | "cc0" | "0bsd"
            ) || matches!(family, "apache" | "bsd" | "mpl")
        })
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
        match self.aliases.get(term) {
            // An alias must not hide a class or tag of the same name.
            Some(canonical) if !self.declares(term) => canonical,
            _ => term,
        }
    }

    fn declares(&self, term: &str) -> bool {
        self.classes.iter().chain(&self.tags).any(|t| t == term)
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
        self.declares(self.resolve_alias(term))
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
    fn an_alias_does_not_hide_a_class_of_the_same_name() {
        // seg/segformer 1.0.0 had this alias and is still installed on user machines.
        let mut m = base();
        m.classes = vec!["water".into(), "sea".into()];
        m.aliases = [("sea", "water"), ("ocean", "water"), ("lake", "gone")]
            .map(|(alias, class)| (alias.to_string(), class.to_string()))
            .into();
        assert_eq!(m.resolve_alias("sea"), "sea");
        assert_eq!(m.resolve_alias("ocean"), "water");
        assert!(m.supports_term("sea"));
        assert!(!m.supports_term("lake"));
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

    const BASE: &str = r#"
id: my/det
version: 1.0.0
license: MIT
role: detector
cost: low
runner: onnx-yolo
classes: [cat, dog]
"#;

    fn base() -> Manifest {
        Manifest::from_yaml(BASE).unwrap()
    }

    fn file(name: &str) -> WeightSource {
        WeightSource {
            name: name.into(),
            url: "https://example.com/a".into(),
            sha256: "a".repeat(64),
            size_bytes: None,
        }
    }

    fn assert_invalid(manifest: &Manifest, what: &str) {
        let result = manifest.validate();
        assert!(
            matches!(result, Err(CoreError::InvalidManifest(_))),
            "{what}: {result:?}"
        );
    }

    #[test]
    fn unsafe_ids_are_rejected_when_parsing() {
        for id in ["../..", "../../x", "a/../b", "a/b/c", "C:/x", "a//b", "/a"] {
            let yaml = BASE.replace("my/det", id);
            assert!(Manifest::from_yaml(&yaml).is_err(), "{id}");
        }
    }

    #[test]
    fn every_official_manifest_is_valid() {
        let registry = concat!(env!("CARGO_MANIFEST_DIR"), "/../../registry/packages");
        let mut checked = 0;
        for namespace in std::fs::read_dir(registry).unwrap() {
            for package in std::fs::read_dir(namespace.unwrap().path()).unwrap() {
                let path = package.unwrap().path().join("manifest.yaml");
                let yaml = std::fs::read_to_string(&path).unwrap();
                if let Err(e) = Manifest::from_yaml(&yaml) {
                    panic!("{}: {e}", path.display());
                }
                checked += 1;
            }
        }
        assert!(checked >= 35, "{checked}");
    }

    #[test]
    fn pack_files_must_be_plain_file_names() {
        for name in [
            "C:x",
            "a:b",
            ".",
            "..",
            "",
            "a/b",
            "a\\b",
            "../../x",
            "/etc/passwd",
        ] {
            let mut m = base();
            m.assets = vec![file(name)];
            assert_invalid(&m, name);
            m.assets.clear();
            m.weights = vec![file(name)];
            assert_invalid(&m, name);
            m.weights.clear();
            m.preprocess.dict_file = Some(name.into());
            assert_invalid(&m, name);
            m.preprocess.dict_file = None;
            m.preprocess.tokenizer_file = Some(name.into());
            assert_invalid(&m, name);
        }
        let mut m = base();
        m.assets = vec![file("Manifest.YAML")];
        assert_invalid(&m, "manifest.yaml");
        m.assets = vec![file("keys v1.txt")];
        m.preprocess.dict_file = Some("keys v1.txt".into());
        m.validate().unwrap();
    }

    #[test]
    fn numbers_that_break_a_runner_are_rejected() {
        type Change = fn(&mut Manifest);
        let bad: [(&str, Change); 11] = [
            ("zero width", |m| m.input_size = Some([0, 640])),
            ("zero height", |m| m.input_size = Some([640, 0])),
            ("huge input", |m| m.input_size = Some([1_000_000; 2])),
            ("zero std", |m| m.preprocess.std = Some([0.0, 1.0, 1.0])),
            ("nan std", |m| m.preprocess.std = Some([1.0, 1.0, f32::NAN])),
            ("infinite mean", |m| {
                m.preprocess.mean = Some([f32::INFINITY, 0.0, 0.0]);
            }),
            ("zero score_scale", |m| m.preprocess.score_scale = Some(0.0)),
            ("high floor", |m| m.cache_conf_floor = Some(2.0)),
            ("nan floor", |m| m.cache_conf_floor = Some(f32::NAN)),
            ("negative est_ms", |m| m.est_ms = Some(-1.0)),
            ("nan est_ms", |m| m.est_ms = Some(f32::NAN)),
        ];
        for (what, change) in bad {
            let mut m = base();
            change(&mut m);
            assert_invalid(&m, what);
        }
        let mut m = base();
        m.input_size = Some([1, MAX_INPUT_SIDE]);
        m.cache_conf_floor = Some(0.0);
        m.est_ms = Some(0.0);
        m.validate().unwrap();
    }

    #[test]
    fn revision_follows_what_changes_the_result() {
        let mut m = base();
        m.weights = vec![file("m.onnx")];
        let revision = m.inference_revision();
        assert_eq!(m.cache_version(), format!("1.0.0+{revision}"));

        let same: [fn(&mut Manifest); 8] = [
            |m| m.description = "other".into(),
            |m| m.license = "ISC".into(),
            |m| m.commercial_use = Some(false),
            |m| m.default_conf = 0.9,
            |m| m.est_ms = Some(3.0),
            |m| drop(m.aliases.insert("kitty".into(), "cat".into())),
            |m| m.weights[0].url = "https://mirror.example.com/a".into(),
            |m| m.weights[0].sha256 = "A".repeat(64),
        ];
        for (i, change) in same.iter().enumerate() {
            let mut changed = m.clone();
            change(&mut changed);
            assert_eq!(changed.inference_revision(), revision, "{i}");
        }

        let different: [fn(&mut Manifest); 9] = [
            |m| m.weights[0].sha256 = "b".repeat(64),
            |m| m.assets.push(file("keys.txt")),
            |m| m.classes.reverse(),
            |m| m.tags.push("x".into()),
            |m| m.input_size = Some([320, 320]),
            |m| m.preprocess.scale = InputScale::Symmetric,
            |m| m.runner = "onnx-detr".into(),
            |m| m.role = Role::Classifier,
            |m| {
                m.plugin = Some(PluginSpec {
                    transport: PluginTransport::Http,
                    command: vec![],
                    endpoint: Some("http://127.0.0.1:1".into()),
                    env_type: None,
                });
            },
        ];
        for (i, change) in different.iter().enumerate() {
            let mut changed = m.clone();
            change(&mut changed);
            assert_ne!(changed.inference_revision(), revision, "{i}");
        }

        // Without a checksum, the address is all there is to tell two files apart.
        m.weights[0].sha256.clear();
        let without_sha = m.inference_revision();
        m.weights[0].url.push('2');
        assert_ne!(m.inference_revision(), without_sha);
    }

    #[test]
    fn trust_digest_covers_transport_command_and_endpoint() {
        let spec = PluginSpec {
            transport: PluginTransport::Stdio,
            command: vec!["a b".into()],
            endpoint: None,
            env_type: None,
        };
        let digest = spec.trust_digest();
        assert_eq!(digest.len(), 64);
        let mut env_only = spec.clone();
        env_only.env_type = Some("uv".into());
        assert_eq!(env_only.trust_digest(), digest);

        let mut split = spec.clone();
        split.command = vec!["a".into(), "b".into()];
        let mut http = spec.clone();
        http.transport = PluginTransport::Http;
        let mut endpoint = spec.clone();
        endpoint.endpoint = Some("x".into());
        for other in [split, http, endpoint] {
            assert_ne!(other.trust_digest(), digest);
        }
        assert_eq!(spec.target(), r#"command: ["a b"]"#);
    }

    #[test]
    fn license_guess_compares_whole_words() {
        let guess = |license: &str| {
            let mut m = base();
            m.license = license.into();
            m.is_commercial_friendly()
        };
        for license in [
            "MIT",
            "MIT-0",
            "MIT Licence",
            "MIT OR Apache-2.0",
            "Apache-2.0",
            "Apache2",
            "Apache2.0",
            "BSD-3-Clause",
            "BSD3",
            "0BSD",
            "ISC",
            "MPL-2.0",
            "MPL2.0",
            "CC0-1.0",
            "Unlicense",
            "Zlib",
            "NCSA",
        ] {
            assert!(guess(license), "{license}");
        }
        for license in [
            "Limited",
            "Limited-Use",
            "Limited evaluation only, no redistribution",
            "Evaluation permitted",
            "sample license",
            "UNLICENSED",
            "Permitted-Research",
            "Research-Only",
            "GPL-3.0",
            "GPLv3",
            "GPL-3.0 AND MIT",
            "AGPL-3.0",
            "AGPL-3.0-only",
            "CC-BY-NC-4.0",
            "NVIDIA-NonCommercial",
            "MIT, non-commercial use",
            "MIT, non commercial use",
            "custom",
        ] {
            assert!(!guess(license), "{license}");
        }

        let mut m = base();
        m.license = "custom".into();
        m.commercial_use = Some(true);
        assert!(m.is_commercial_friendly());
    }
}
