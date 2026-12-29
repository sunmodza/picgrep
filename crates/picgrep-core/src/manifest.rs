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
    #[serde(default)]
    pub input_size: Option<[u32; 2]>,
    #[serde(default)]
    pub classes: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub aliases: BTreeMap<String, String>,
    #[serde(default)]
    pub weights: Vec<WeightSource>,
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
