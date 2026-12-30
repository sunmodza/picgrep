//! Custom / personal model pack registration (`picgrep pack add` and MCP `picgrep_add_pack`).
//!
//! Supports installing any user-provided ONNX model from:
//! - Hugging Face shorthand: `hf://owner/repo/path/to/model.onnx` (or `hf://owner/repo@rev/...`)
//! - Hugging Face web/resolve URLs (`.../blob/...` is automatically rewritten to `.../resolve/...`)
//! - Any direct HTTPS URL (`https://.../model.onnx`)
//! - Local filesystem `.onnx` files (`./models/defect.onnx`)
//!
//! Automatically computes & pins SHA-256 checksums, stores weights in `~/.picgrep/weights/<sha256>.onnx`,
//! and optionally auto-discovers class/tag labels from Hugging Face `config.json` (`id2label`).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use picgrep_core::{CostTier, Manifest, PreprocessSpec, Role, WeightSource};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{stream_and_hash, InstallOptions, InstallReport, PackageManager, RegistryError};

/// Allowed Tier-1 zero-code ONNX runners for `add_custom_pack`.
pub const TIER1_ONNX_RUNNERS: &[&str] = &[
    "onnx-yolo",
    "onnx-detr",
    "onnx-classifier",
    "onnx-enricher",
    "onnx-seg",
    "onnx-pose",
    "onnx-ocr",
    "onnx-clip",
    "onnx-siglip",
    "onnx-embed",
    "onnx-score",
];

/// Specification for registering a custom ONNX model pack.
#[derive(Debug, Clone)]
pub struct CustomPackSpec {
    /// Package ID in `namespace/name` format (e.g. `my/helmet` or `factory/defect`).
    pub id: String,
    /// Model source: `hf://owner/repo/file.onnx`, `https://huggingface.co/...`, `https://...`, or local path.
    pub from: String,
    /// Capability role (`detector`, `classifier`, `ocr`, `open_vocab`).
    pub role: Role,
    /// Optional explicit Tier-1 runner (`onnx-yolo`, `onnx-classifier`, `onnx-ocr`, `onnx-clip`).
    pub runner: Option<String>,
    /// Class names for detectors (auto-discovered from Hugging Face `config.json` if omitted).
    pub classes: Vec<String>,
    /// Tag names for classifiers (auto-discovered from Hugging Face `config.json` if omitted).
    pub tags: Vec<String>,
    /// Optional expected SHA-256 hex digest. When omitted, computed automatically and pinned in the manifest.
    pub sha256: Option<String>,
    /// License identifier (defaults to `custom`).
    pub license: Option<String>,
    /// Human-readable description.
    pub description: Option<String>,
    /// Default confidence threshold (defaults to `0.35`).
    pub default_conf: Option<f32>,
    /// Optional `[width, height]` input resolution.
    pub input_size: Option<[u32; 2]>,
    /// Optional compute cost tier override.
    pub cost: Option<CostTier>,
    /// Pre/post-processing options (RGB/BGR, scale, decode_grid, etc.).
    pub preprocess: PreprocessSpec,
    /// Enforce commercial-friendly license check.
    pub commercial_only: bool,
}

/// Result returned after registering a custom pack.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomPackReport {
    pub package_id: String,
    pub resolved_url: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub runner: String,
    pub role: Role,
    pub manifest_path: String,
    pub labels_auto_discovered: bool,
    pub labels_count: usize,
    pub install: InstallReport,
}

/// Parsed model source URL or local file path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedSource {
    Remote {
        url: String,
        filename: String,
        hf_config_url: Option<String>,
    },
    Local {
        path: PathBuf,
        filename: String,
    },
}

/// Resolves `hf://`, Hugging Face `/blob/` URLs, direct HTTP(S) URLs, or local file paths.
pub fn resolve_model_source_url(raw: &str) -> Result<ResolvedSource, RegistryError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(RegistryError::Registry(
            "model source `--from` cannot be empty".into(),
        ));
    }

    // 1. Hugging Face shorthand: `hf://owner/repo/path/to/model.onnx` or `hf://owner/repo@rev/path/to/model.onnx`
    if let Some(rest) = trimmed.strip_prefix("hf://") {
        let mut parts = rest.splitn(3, '/');
        let owner = parts.next().unwrap_or("");
        let repo_and_rev = parts.next().unwrap_or("");
        let file_path = parts.next().unwrap_or("").trim_start_matches('/');
        if owner.is_empty() || repo_and_rev.is_empty() || file_path.is_empty() {
            return Err(RegistryError::Registry(format!(
                "invalid Hugging Face URI `{trimmed}`: expected `hf://<owner>/<repo>/<path/to/model.onnx>` (or `hf://<owner>/<repo>@<rev>/<file.onnx>`)"
            )));
        }
        let (repo, rev) = match repo_and_rev.split_once('@') {
            Some((r, rv)) if !rv.is_empty() => (r, rv),
            _ => (repo_and_rev, "main"),
        };
        let url = format!("https://huggingface.co/{owner}/{repo}/resolve/{rev}/{file_path}");
        let hf_config_url = Some(format!(
            "https://huggingface.co/{owner}/{repo}/resolve/{rev}/config.json"
        ));
        let filename = file_path
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or("model.onnx")
            .to_string();
        return Ok(ResolvedSource::Remote {
            url,
            filename,
            hf_config_url,
        });
    }

    // 2. HTTP / HTTPS URL (auto-rewrite Hugging Face `/blob/` -> `/resolve/`).
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        let mut url = trimmed.to_string();
        let mut hf_config_url = None;

        if url.starts_with("https://huggingface.co/") {
            if url.contains("/blob/") {
                url = url.replacen("/blob/", "/resolve/", 1);
            }
            // Extract `https://huggingface.co/{owner}/{repo}/resolve/{rev}/...` -> config.json
            if let Some(after) = url.strip_prefix("https://huggingface.co/") {
                let segs: Vec<&str> = after.split('/').collect();
                if segs.len() >= 5 && segs[2] == "resolve" {
                    hf_config_url = Some(format!(
                        "https://huggingface.co/{}/{}/resolve/{}/config.json",
                        segs[0], segs[1], segs[3]
                    ));
                }
            }
        }

        let filename = url
            .split('?')
            .next()
            .unwrap_or(&url)
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or("model.onnx")
            .to_string();

        return Ok(ResolvedSource::Remote {
            url,
            filename,
            hf_config_url,
        });
    }

    // 3. Local filesystem path (with optional `file://` prefix).
    let local_str = trimmed.strip_prefix("file://").unwrap_or(trimmed);
    let path = PathBuf::from(local_str);
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("model.onnx")
        .to_string();
    Ok(ResolvedSource::Local { path, filename })
}

/// Returns the user's Hugging Face token from environment (`HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`), if set.
pub(crate) fn hf_token_from_env() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Fetches `config.json` from a Hugging Face repo and extracts ordered `id2label` entries, if present.
pub fn fetch_hf_labels(config_url: &str) -> Option<Vec<String>> {
    let agent = ureq::AgentBuilder::new()
        .user_agent(concat!("picgrep/", env!("CARGO_PKG_VERSION")))
        .timeout_connect(std::time::Duration::from_secs(15))
        .timeout_read(std::time::Duration::from_secs(15))
        .build();
    let mut req = agent.get(config_url);
    if config_url.starts_with("https://huggingface.co/") {
        if let Some(tok) = hf_token_from_env() {
            req = req.set("Authorization", &format!("Bearer {tok}"));
        }
    }
    let body = req.call().ok()?.into_string().ok()?;
    parse_hf_id2label(&body)
}

/// Parses a Hugging Face `config.json` payload and returns normalized labels ordered by numeric class ID.
pub fn parse_hf_id2label(json_body: &str) -> Option<Vec<String>> {
    let val: serde_json::Value = serde_json::from_str(json_body).ok()?;
    let obj = val.get("id2label")?.as_object()?;
    let mut ordered: BTreeMap<usize, String> = BTreeMap::new();
    for (k, v) in obj {
        let idx = k.parse::<usize>().ok()?;
        let label = v.as_str()?.trim();
        if !label.is_empty() {
            ordered.insert(idx, normalize_label_token(label));
        }
    }
    if ordered.is_empty() {
        return None;
    }
    Some(ordered.into_values().collect())
}

/// Normalizes a raw Hugging Face label (e.g. `"Safety Helmet"` -> `"safety_helmet"`) for clean DSL queries.
pub fn normalize_label_token(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut last_sep = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_sep = false;
        } else if !last_sep && !out.is_empty() {
            out.push('_');
            last_sep = true;
        }
    }
    out.trim_end_matches('_').to_string()
}

fn default_runner_for_role(role: Role) -> &'static str {
    match role {
        Role::Detector => "onnx-yolo",
        Role::Classifier | Role::Enricher => "onnx-classifier",
        Role::Ocr => "onnx-ocr",
        Role::OpenVocab => "onnx-clip",
    }
}

fn default_cost_for_role(role: Role) -> CostTier {
    match role {
        Role::Classifier | Role::Enricher => CostTier::Low,
        Role::Detector | Role::Ocr => CostTier::Medium,
        Role::OpenVocab => CostTier::High,
    }
}

fn default_input_size_for_role(role: Role) -> Option<[u32; 2]> {
    match role {
        Role::Detector => Some([640, 640]),
        Role::Classifier | Role::Enricher | Role::OpenVocab => Some([224, 224]),
        Role::Ocr => None,
    }
}

impl PackageManager {
    /// Installs a package directly from a local `manifest.yaml` file.
    ///
    /// Relative weight/asset paths inside the YAML are resolved relative to the YAML file's parent directory.
    pub fn install_from_yaml_file(
        &self,
        yaml_path: &Path,
        opts: &InstallOptions,
    ) -> Result<InstallReport, RegistryError> {
        let raw = fs::read_to_string(yaml_path)?;
        let mut manifest = Manifest::from_yaml(&raw)?;
        let base_dir = yaml_path.parent().unwrap_or_else(|| Path::new("."));

        for w in &mut manifest.weights {
            if !w.url.starts_with("http://")
                && !w.url.starts_with("https://")
                && !w.url.starts_with("file://")
                && !Path::new(&w.url).is_absolute()
            {
                let resolved = base_dir.join(&w.url);
                w.url = resolved.to_string_lossy().into_owned();
            }
        }
        for a in &mut manifest.assets {
            if !a.url.starts_with("http://")
                && !a.url.starts_with("https://")
                && !a.url.starts_with("file://")
                && !Path::new(&a.url).is_absolute()
            {
                let resolved = base_dir.join(&a.url);
                a.url = resolved.to_string_lossy().into_owned();
            }
        }

        self.install_manifest(&manifest, opts)
    }

    /// Registers and installs a custom personal ONNX model pack from Hugging Face, HTTPS, or a local `.onnx` file.
    pub fn add_custom_pack(
        &self,
        spec: &CustomPackSpec,
    ) -> Result<CustomPackReport, RegistryError> {
        if !spec.id.contains('/') || spec.id.starts_with('/') || spec.id.ends_with('/') {
            return Err(RegistryError::Registry(format!(
                "invalid pack ID `{}`: expected `namespace/name` (e.g. `my/helmet`)",
                spec.id
            )));
        }

        let runner = spec
            .runner
            .clone()
            .unwrap_or_else(|| default_runner_for_role(spec.role).to_string());
        if !TIER1_ONNX_RUNNERS.contains(&runner.as_str()) {
            return Err(RegistryError::Registry(format!(
                "unsupported custom pack runner `{runner}`: expected one of {}",
                TIER1_ONNX_RUNNERS.join(", ")
            )));
        }

        let resolved = resolve_model_source_url(&spec.from)?;

        let mut classes = spec.classes.clone();
        let mut tags = spec.tags.clone();
        let mut labels_auto_discovered = false;

        // Auto-discover labels from Hugging Face config.json when user didn't pass classes/tags.
        if classes.is_empty() && tags.is_empty() {
            if let ResolvedSource::Remote {
                hf_config_url: Some(ref cfg_url),
                ..
            } = resolved
            {
                if let Some(discovered) = fetch_hf_labels(cfg_url) {
                    match spec.role {
                        Role::Detector => classes = discovered,
                        Role::Classifier | Role::Enricher => tags = discovered,
                        _ => {}
                    }
                    labels_auto_discovered = true;
                }
            }
        }

        if spec.role == Role::Detector && classes.is_empty() {
            return Err(RegistryError::Registry(
                "detector packs require `--classes` (comma-separated class names), or a Hugging Face repo with `config.json` `id2label`".into(),
            ));
        }
        if matches!(spec.role, Role::Classifier | Role::Enricher) && tags.is_empty() {
            return Err(RegistryError::Registry(
                "classifier packs require `--tags` (comma-separated tag names), or a Hugging Face repo with `config.json` `id2label`".into(),
            ));
        }

        // Download or read the `.onnx` file into a temporary file while streaming SHA-256.
        let weights_dir = self.paths.weights_dir();
        fs::create_dir_all(&weights_dir)?;
        let tmp_path = weights_dir.join(format!("custom-{}.part", std::process::id()));

        let (resolved_url, filename, actual_sha256, size_bytes) = match &resolved {
            ResolvedSource::Remote { url, filename, .. } => {
                if std::env::var("PICGREP_OFFLINE").ok().as_deref() == Some("1") {
                    return Err(RegistryError::DownloadFailed {
                        url: url.clone(),
                        reason: "PICGREP_OFFLINE=1 is set; network downloads are disabled".into(),
                    });
                }
                eprintln!("  Downloading {filename} from {url} ...");
                let agent = ureq::AgentBuilder::new()
                    .user_agent(concat!("picgrep/", env!("CARGO_PKG_VERSION")))
                    .timeout_connect(std::time::Duration::from_secs(30))
                    .timeout_read(std::time::Duration::from_secs(300))
                    .build();
                let mut req = agent.get(url);
                if url.starts_with("https://huggingface.co/") {
                    if let Some(tok) = hf_token_from_env() {
                        req = req.set("Authorization", &format!("Bearer {tok}"));
                    }
                }
                let resp = req.call().map_err(|e| RegistryError::DownloadFailed {
                    url: url.clone(),
                    reason: e.to_string(),
                })?;
                let mut reader = resp.into_reader();
                let mut out_file = File::create(&tmp_path)?;
                let mut hasher = Sha256::new();
                if let Err(e) = stream_and_hash(&mut reader, &mut out_file, &mut hasher) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(RegistryError::Io(e));
                }
                out_file.flush()?;
                let size_bytes = out_file.metadata()?.len();
                drop(out_file);
                let sha = hex::encode(hasher.finalize());
                (url.clone(), filename.clone(), sha, size_bytes)
            }
            ResolvedSource::Local { path, filename } => {
                let mut src = File::open(path).map_err(|e| RegistryError::DownloadFailed {
                    url: path.display().to_string(),
                    reason: e.to_string(),
                })?;
                let mut out_file = File::create(&tmp_path)?;
                let mut hasher = Sha256::new();
                if let Err(e) = stream_and_hash(&mut src, &mut out_file, &mut hasher) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(RegistryError::Io(e));
                }
                out_file.flush()?;
                let size_bytes = out_file.metadata()?.len();
                drop(out_file);
                let sha = hex::encode(hasher.finalize());
                let abs = fs::canonicalize(path).unwrap_or_else(|_| path.clone());
                (
                    format!("file://{}", abs.display()),
                    filename.clone(),
                    sha,
                    size_bytes,
                )
            }
        };

        if let Some(ref expected) = spec.sha256 {
            let expected_clean = expected.trim().to_ascii_lowercase();
            if actual_sha256 != expected_clean {
                let _ = fs::remove_file(&tmp_path);
                return Err(RegistryError::ChecksumMismatch {
                    weight: filename,
                    expected: expected_clean,
                    actual: actual_sha256,
                });
            }
        }

        // Move verified weight into content-addressed store `~/.picgrep/weights/<sha256>.onnx`.
        let final_weight_path = self.paths.weight_file(&actual_sha256);
        if final_weight_path.exists() {
            let _ = fs::remove_file(&tmp_path);
        } else {
            fs::rename(&tmp_path, &final_weight_path)?;
        }

        let manifest = Manifest {
            id: spec.id.clone(),
            version: "1.0.0".to_string(),
            license: spec.license.clone().unwrap_or_else(|| "custom".to_string()),
            description: spec
                .description
                .clone()
                .unwrap_or_else(|| format!("Custom ONNX pack ({filename})")),
            role: spec.role,
            cost: spec
                .cost
                .unwrap_or_else(|| default_cost_for_role(spec.role)),
            est_ms: None,
            default_conf: spec.default_conf.unwrap_or(0.35),
            cache_conf_floor: Some(0.15),
            commercial_use: None,
            runner,
            classes: classes.clone(),
            tags: tags.clone(),
            aliases: BTreeMap::new(),
            weights: vec![WeightSource {
                name: filename,
                url: resolved_url.clone(),
                sha256: actual_sha256.clone(),
                size_bytes: Some(size_bytes),
            }],
            assets: Vec::new(),
            input_size: spec
                .input_size
                .or_else(|| default_input_size_for_role(spec.role)),
            preprocess: spec.preprocess.clone(),
            plugin: None,
        };

        let install = self.install_manifest(
            &manifest,
            &InstallOptions {
                commercial_only: spec.commercial_only,
                manifest_only: false,
                force: false,
            },
        )?;

        let manifest_path = self
            .paths
            .package_dir(&manifest.id)
            .join("manifest.yaml")
            .display()
            .to_string();

        Ok(CustomPackReport {
            package_id: manifest.id,
            resolved_url,
            sha256: actual_sha256,
            size_bytes,
            runner: manifest.runner,
            role: manifest.role,
            manifest_path,
            labels_auto_discovered,
            labels_count: classes.len() + tags.len(),
            install,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use picgrep_core::PicgrepPaths;

    #[test]
    fn resolves_hf_shorthand_and_blob_urls() {
        let r1 = resolve_model_source_url("hf://ultralytics/yolov8/yolov8n.onnx").unwrap();
        assert_eq!(
            r1,
            ResolvedSource::Remote {
                url: "https://huggingface.co/ultralytics/yolov8/resolve/main/yolov8n.onnx".into(),
                filename: "yolov8n.onnx".into(),
                hf_config_url: Some(
                    "https://huggingface.co/ultralytics/yolov8/resolve/main/config.json".into()
                ),
            }
        );

        let r2 = resolve_model_source_url("hf://org/model@v2/onnx/det.onnx").unwrap();
        assert_eq!(
            r2,
            ResolvedSource::Remote {
                url: "https://huggingface.co/org/model/resolve/v2/onnx/det.onnx".into(),
                filename: "det.onnx".into(),
                hf_config_url: Some(
                    "https://huggingface.co/org/model/resolve/v2/config.json".into()
                ),
            }
        );

        let r3 = resolve_model_source_url(
            "https://huggingface.co/org/repo/blob/main/weights/helmet.onnx",
        )
        .unwrap();
        assert_eq!(
            r3,
            ResolvedSource::Remote {
                url: "https://huggingface.co/org/repo/resolve/main/weights/helmet.onnx".into(),
                filename: "helmet.onnx".into(),
                hf_config_url: Some(
                    "https://huggingface.co/org/repo/resolve/main/config.json".into()
                ),
            }
        );
    }

    #[test]
    fn parses_hf_id2label_in_numeric_order() {
        let body = r#"{"id2label": {"2": "Safety Vest", "0": "Hard Hat", "1": "Person"}}"#;
        let labels = parse_hf_id2label(body).unwrap();
        assert_eq!(labels, vec!["hard_hat", "person", "safety_vest"]);
    }

    #[test]
    fn adds_custom_local_onnx_pack_and_installs_yaml_file() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = PicgrepPaths::from_root(tmp.path().join("home"));
        let pm = PackageManager::new(paths.clone()).unwrap();

        let fake_onnx = tmp.path().join("helmet_v1.onnx");
        fs::write(&fake_onnx, b"fake-onnx-model-bytes").unwrap();

        let report = pm
            .add_custom_pack(&CustomPackSpec {
                id: "my/helmet".into(),
                from: fake_onnx.display().to_string(),
                role: Role::Detector,
                runner: None,
                classes: vec!["helmet".into(), "vest".into()],
                tags: Vec::new(),
                sha256: None,
                license: Some("MIT".into()),
                description: Some("Personal helmet detector".into()),
                default_conf: Some(0.4),
                input_size: Some([640, 640]),
                cost: None,
                preprocess: PreprocessSpec::default(),
                commercial_only: true,
            })
            .unwrap();

        assert_eq!(report.package_id, "my/helmet");
        assert_eq!(report.runner, "onnx-yolo");
        assert_eq!(report.labels_count, 2);
        assert!(paths.weight_file(&report.sha256).exists());
        assert!(Path::new(&report.manifest_path).exists());

        // Re-install from the generated manifest.yaml into a fresh PICGREP_HOME
        let paths2 = PicgrepPaths::from_root(tmp.path().join("home2"));
        let pm2 = PackageManager::new(paths2).unwrap();
        let rep2 = pm2
            .install_from_yaml_file(Path::new(&report.manifest_path), &InstallOptions::default())
            .unwrap();
        assert_eq!(rep2.package_id, "my/helmet");
        assert_eq!(rep2.weights_verified, 1);
    }
}
