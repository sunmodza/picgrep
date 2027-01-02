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
use std::convert::Infallible;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use picgrep_core::{
    validate_file_name, validate_package_id, CostTier, Manifest, PreprocessSpec, Role, WeightSource,
};
use serde::{Deserialize, Serialize};

use crate::{store, sync, InstallOptions, InstallReport, PackageManager, RegistryError};

/// Custom packs carry build metadata in their version, so that an update of picgrep never mistakes one
/// with an official id for an old official pack.
const CUSTOM_PACK_VERSION: &str = "1.0.0+custom";

/// Largest class index accepted from a remote `config.json`.
const MAX_LABEL_INDEX: usize = 100_000;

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
    /// Where the model came from, without credentials. The manifest keeps them.
    pub resolved_url: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub runner: String,
    pub role: Role,
    pub manifest_path: String,
    pub labels_auto_discovered: bool,
    pub labels_count: usize,
    /// Labels that were changed so that a query can contain them, as `given label -> name in queries`.
    pub renamed_labels: BTreeMap<String, String>,
    pub install: InstallReport,
}

/// Outcome of [`PackageManager::add_custom_pack_checked`].
#[derive(Debug, Clone)]
pub enum PackAddition<T, E> {
    /// The pack is installed. `check` is what the check returned.
    Added {
        report: Box<CustomPackReport>,
        check: T,
    },
    /// The check refused the model. Nothing was installed or changed.
    Rejected(E),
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
        // A query can hold a token, which must not become part of the file name.
        let (path, query) = rest.split_at(rest.find(['?', '#']).unwrap_or(rest.len()));
        let mut parts = path.splitn(3, '/');
        let owner = parts.next().unwrap_or("");
        let repo_and_rev = parts.next().unwrap_or("");
        let file_path = parts.next().unwrap_or("").trim_start_matches('/');
        if owner.is_empty() || repo_and_rev.is_empty() || file_path.is_empty() {
            return Err(RegistryError::Registry(format!(
                "invalid Hugging Face URI `{}`: expected `hf://<owner>/<repo>/<path/to/model.onnx>` (or `hf://<owner>/<repo>@<rev>/<file.onnx>`)",
                sync::redact_url(trimmed)
            )));
        }
        let (repo, rev) = match repo_and_rev.split_once('@') {
            Some((r, rv)) if !rv.is_empty() => (r, rv),
            _ => (repo_and_rev, "main"),
        };
        let url = format!("https://huggingface.co/{owner}/{repo}/resolve/{rev}/{file_path}{query}");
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

        // Without a path, the last part is the host, perhaps with a token before it.
        let shown = sync::redact_url(&url);
        let filename = shown
            .split('?')
            .next()
            .unwrap_or(&shown)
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
    let path = store::local_path(trimmed).to_path_buf();
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("model.onnx")
        .to_string();
    Ok(ResolvedSource::Local { path, filename })
}

/// Fetches `config.json` from a Hugging Face repo and extracts its `id2label` entries, ordered by class index.
/// Returns `None` if the repo has no such file or no usable labels.
pub fn fetch_hf_labels(config_url: &str) -> Result<Option<Vec<String>>, RegistryError> {
    let Some(response) = store::http_get_if_exists(config_url, Duration::from_secs(15))? else {
        return Ok(None);
    };
    Ok(parse_hf_id2label(&response.into_string()?))
}

/// Parses a Hugging Face `config.json` payload. The position of a label in the result is its class index:
/// indices without a label become `unused_<index>`, because a gap would give all later classes wrong names.
pub fn parse_hf_id2label(json_body: &str) -> Option<Vec<String>> {
    let val: serde_json::Value = serde_json::from_str(json_body).ok()?;
    let obj = val.get("id2label")?.as_object()?;
    let mut by_index: BTreeMap<usize, &str> = BTreeMap::new();
    for (k, v) in obj {
        let label = v.as_str().unwrap_or("").trim();
        if !label.is_empty() {
            by_index.insert(k.parse().ok()?, label);
        }
    }
    let last = *by_index.keys().next_back()?;
    if last > MAX_LABEL_INDEX {
        return None;
    }
    let label_at = |i: usize| match by_index.get(&i) {
        Some(label) => query_name(label, i),
        None => format!("unused_{i}"),
    };
    Some((0..=last).map(label_at).collect())
}

/// The name under which a query can find the class `index` with this label.
fn query_name(label: &str, index: usize) -> String {
    let name = normalize_label_token(label);
    if name.is_empty() {
        // Nothing is left of labels in other scripts.
        format!("class_{index}")
    } else if name.bytes().all(|b| b.is_ascii_digit()) {
        // A query would read it as a number.
        format!("_{name}")
    } else {
        name
    }
}

/// Labels typed by the user, in the form that queries need.
#[derive(Default)]
struct QueryLabels {
    names: Vec<String>,
    /// The given labels that were changed.
    renamed: BTreeMap<String, String>,
    /// Those of them that a query can contain, so that both spellings work.
    aliases: BTreeMap<String, String>,
}

impl QueryLabels {
    fn from_user(labels: &[String]) -> Result<Self, RegistryError> {
        let mut out = Self::default();
        for (i, label) in labels.iter().enumerate() {
            let label = label.trim();
            if label.is_empty() {
                return Err(RegistryError::Registry(format!(
                    "label {} is empty; the position of a label is its class index, so give every class a name",
                    i + 1
                )));
            }
            let name = query_name(label, i);
            if name != label {
                out.renamed.insert(label.to_string(), name.clone());
            }
            out.names.push(name);
        }
        let can_be_typed = |label: &str| {
            label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                && label.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                && !label.ends_with('-')
        };
        for (label, name) in &out.renamed {
            if can_be_typed(label) && !out.names.contains(label) {
                out.aliases.insert(label.clone(), name.clone());
            }
        }
        Ok(out)
    }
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
        Role::Classifier => "onnx-classifier",
        // Only this runner adds attributes to single objects.
        Role::Enricher => "onnx-enricher",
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
        let folder = yaml_path.parent().unwrap_or(yaml_path);
        sync::resolve_relative_sources(&mut manifest, folder)?;
        self.install_manifest(&manifest, opts)
    }

    /// Registers and installs a custom personal ONNX model pack from Hugging Face, HTTPS, or a local `.onnx` file,
    /// without trying the model. See [`Self::add_custom_pack_checked`].
    pub fn add_custom_pack(
        &self,
        spec: &CustomPackSpec,
    ) -> Result<CustomPackReport, RegistryError> {
        match self.add_custom_pack_checked(spec, |_| Ok::<(), Infallible>(()))? {
            PackAddition::Added { report, .. } => Ok(*report),
            PackAddition::Rejected(never) => match never {},
        }
    }

    /// Like [`Self::add_custom_pack`], but lets `check` try the model before the pack is installed.
    ///
    /// `check` gets the new manifest while the weight is already in the store. If it refuses the model,
    /// or anything else fails, an installed pack with the same id stays as it was and the new weight is
    /// deleted, unless an installed pack uses it.
    pub fn add_custom_pack_checked<T, E>(
        &self,
        spec: &CustomPackSpec,
        check: impl FnOnce(&Manifest) -> Result<T, E>,
    ) -> Result<PackAddition<T, E>, RegistryError> {
        validate_package_id(&spec.id)?;
        let runner = custom_runner(spec)?;
        let resolved = resolve_model_source_url(&spec.from)?;
        let (resolved_url, filename, hf_config_url) = match resolved {
            ResolvedSource::Remote {
                url,
                filename,
                hf_config_url,
            } => (url, filename, hf_config_url),
            ResolvedSource::Local { path, filename } => {
                let path = std::path::absolute(&path).unwrap_or(path);
                (format!("file://{}", path.display()), filename, None)
            }
        };
        // Only a label for the user, and not every address ends in a usable file name.
        let filename = match validate_file_name(&filename) {
            Ok(()) => filename,
            Err(_) => "model.onnx".to_string(),
        };
        let classes = QueryLabels::from_user(&spec.classes)?;
        let tags = QueryLabels::from_user(&spec.tags)?;
        let mut renamed_labels = classes.renamed;
        renamed_labels.extend(tags.renamed);
        let mut aliases = classes.aliases;
        aliases.extend(tags.aliases);

        let mut manifest = Manifest {
            id: spec.id.clone(),
            version: CUSTOM_PACK_VERSION.to_string(),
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
            classes: classes.names,
            tags: tags.names,
            aliases,
            weights: vec![WeightSource {
                name: filename,
                url: resolved_url,
                // Not known yet.
                sha256: "0".repeat(64),
                size_bytes: None,
            }],
            assets: Vec::new(),
            input_size: spec
                .input_size
                .or_else(|| default_input_size_for_role(spec.role)),
            preprocess: spec.preprocess.clone(),
            plugin: None,
        };
        let opts = InstallOptions {
            commercial_only: spec.commercial_only,
            ..InstallOptions::default()
        };
        // Before the download, which can be large.
        self.check_installable(&manifest, &opts)?;

        let labels_auto_discovered =
            discover_missing_labels(&mut manifest, hf_config_url.as_deref())?;

        self.paths.ensure_dirs()?;
        store::remove_stale_temp_files(&self.paths.weights_dir());
        let weight = &mut manifest.weights[0];
        let fetched = store::fetch(
            &weight.url,
            &weight.name,
            None,
            &self.paths.weights_dir().join("custom"),
        )?;
        if let Some(expected) = &spec.sha256 {
            let expected = expected.trim().to_ascii_lowercase();
            if fetched.sha256 != expected {
                return Err(RegistryError::ChecksumMismatch {
                    weight: weight.name.clone(),
                    expected,
                    actual: fetched.sha256,
                });
            }
        }
        weight.sha256 = fetched.sha256;
        weight.size_bytes = Some(fetched.size_bytes);
        let weight = weight.clone();

        let stored = self.paths.weight_file(&weight.sha256);
        let is_new = !stored.exists();
        fetched.file.store_as(&stored, &weight.sha256)?;
        // Dropped last, also when `check` panics.
        let _unused_weight = is_new.then_some(UnusedWeight {
            manager: self,
            sha256: &weight.sha256,
        });

        let check = match check(&manifest) {
            Ok(check) => check,
            Err(refusal) => return Ok(PackAddition::Rejected(refusal)),
        };
        let install = self.install_manifest(&manifest, &opts)?;

        let report = CustomPackReport {
            manifest_path: self
                .paths
                .package_dir(&manifest.id)
                .join("manifest.yaml")
                .display()
                .to_string(),
            package_id: manifest.id,
            resolved_url: sync::redact_url(&weight.url),
            sha256: weight.sha256.clone(),
            size_bytes: fetched.size_bytes,
            runner: manifest.runner,
            role: manifest.role,
            labels_auto_discovered,
            labels_count: manifest.classes.len() + manifest.tags.len(),
            renamed_labels,
            install,
        };
        Ok(PackAddition::Added {
            report: Box::new(report),
            check,
        })
    }

    /// Searches the text of all manifests, so that a pack counts even if this version cannot read it.
    fn is_weight_in_use(&self, sha256: &str) -> bool {
        let root = self.paths.packages_dir();
        match sync::find_files(&root, 2, sync::is_manifest_file) {
            Ok(manifests) => manifests.iter().any(|path| {
                fs::read_to_string(path)
                    .map_or(true, |text| text.to_ascii_lowercase().contains(sha256))
            }),
            Err(_) => true,
        }
    }
}

/// Deletes a weight that this call stored, unless a pack uses it by the time of the drop.
struct UnusedWeight<'a> {
    manager: &'a PackageManager,
    sha256: &'a str,
}

impl Drop for UnusedWeight<'_> {
    fn drop(&mut self) {
        if !self.manager.is_weight_in_use(self.sha256) {
            let _ = fs::remove_file(self.manager.paths.weight_file(self.sha256));
        }
    }
}

/// The runner for a custom pack. Refuses those that need more than one model file.
fn custom_runner(spec: &CustomPackSpec) -> Result<String, RegistryError> {
    let needs_several_files = |runner: &str| matches!(runner, "onnx-clip" | "onnx-siglip");
    let runner = spec
        .runner
        .clone()
        .unwrap_or_else(|| default_runner_for_role(spec.role).to_string());
    if spec.role == Role::OpenVocab || needs_several_files(&runner) {
        return Err(RegistryError::Registry(
            "open-vocabulary models need an image model, a text model and tokenizer files, which \
             `pack add` cannot combine; describe them in a manifest.yaml and run `picgrep install ./manifest.yaml`"
                .into(),
        ));
    }
    if !TIER1_ONNX_RUNNERS.contains(&runner.as_str()) {
        let supported: Vec<&str> = TIER1_ONNX_RUNNERS
            .iter()
            .copied()
            .filter(|r| !needs_several_files(r))
            .collect();
        return Err(RegistryError::Registry(format!(
            "unsupported custom pack runner `{runner}`: expected one of {}",
            supported.join(", ")
        )));
    }
    Ok(runner)
}

/// Fills in the labels from Hugging Face when the user gave none. Returns `true` if it did.
fn discover_missing_labels(
    manifest: &mut Manifest,
    hf_config_url: Option<&str>,
) -> Result<bool, RegistryError> {
    let (kind, option) = match manifest.role {
        Role::Detector => ("detector", "`--classes` (comma-separated class names)"),
        Role::Classifier | Role::Enricher => ("classifier", "`--tags` (comma-separated tag names)"),
        Role::Ocr | Role::OpenVocab => return Ok(false),
    };
    let is_detector = manifest.role == Role::Detector;
    let has_none = manifest.classes.is_empty() && manifest.tags.is_empty();
    let labels = if is_detector {
        &mut manifest.classes
    } else {
        &mut manifest.tags
    };
    if !labels.is_empty() {
        return Ok(false);
    }
    if let (true, Some(url)) = (has_none, hf_config_url) {
        if let Some(found) = fetch_hf_labels(url)? {
            *labels = found;
            return Ok(true);
        }
    }
    Err(RegistryError::Registry(format!(
        "{kind} packs require {option}, or a Hugging Face repo with `config.json` `id2label`"
    )))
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
    fn a_query_is_not_part_of_an_hf_file_name() {
        for query in ["?token=SECRET", "?token=SEC/RET", "#SECRET"] {
            let source = format!("hf://org/model@v2/onnx/m.onnx{query}");
            assert_eq!(
                resolve_model_source_url(&source).unwrap(),
                ResolvedSource::Remote {
                    url: format!("https://huggingface.co/org/model/resolve/v2/onnx/m.onnx{query}"),
                    filename: "m.onnx".into(),
                    hf_config_url: Some(
                        "https://huggingface.co/org/model/resolve/v2/config.json".into()
                    ),
                }
            );
        }
        // The path to the model is missing.
        for source in [
            "hf://org/m.onnx?token=SECRET",
            "hf://org/model?token=SEC/RET",
        ] {
            let error = resolve_model_source_url(source).unwrap_err().to_string();
            assert!(error.contains("hf://org/m"), "{error}");
            assert!(!error.contains("SEC"), "{error}");
        }
    }

    fn helmet_spec(from: String) -> CustomPackSpec {
        CustomPackSpec {
            id: "my/helmet".into(),
            from,
            role: Role::Detector,
            runner: None,
            classes: vec!["helmet".into()],
            tags: Vec::new(),
            sha256: None,
            license: None,
            description: None,
            default_conf: None,
            input_size: None,
            cost: None,
            preprocess: PreprocessSpec::default(),
            commercial_only: false,
        }
    }

    #[test]
    fn file_urls_with_three_slashes_name_local_models() {
        let path_of = |url: &str| match resolve_model_source_url(url).unwrap() {
            ResolvedSource::Local { path, filename } => {
                assert_eq!(filename, "w.onnx");
                path
            }
            remote => panic!("{remote:?}"),
        };
        assert_eq!(path_of("file:///m/w.onnx"), Path::new("/m/w.onnx"));
        let drive = if cfg!(windows) { "C:/m" } else { "/C:/m" };
        assert_eq!(
            path_of("file:///C:/m/w.onnx"),
            Path::new(drive).join("w.onnx")
        );

        let tmp = tempfile::tempdir().unwrap();
        let pm = PackageManager::new(PicgrepPaths::from_root(tmp.path().join("home"))).unwrap();
        let model = tmp.path().join("w.onnx");
        fs::write(&model, "model").unwrap();
        let path = model.display().to_string().replace('\\', "/");
        let url = format!("file:///{}", path.trim_start_matches('/'));
        pm.add_custom_pack(&helmet_spec(url)).unwrap();
    }

    #[test]
    fn a_token_in_the_query_is_stored_but_not_shown() {
        let (port, _requests) = store::tests::serve(|_| store::tests::http_ok(b"model"));
        let tmp = tempfile::tempdir().unwrap();
        let pm = PackageManager::new(PicgrepPaths::from_root(tmp.path().join("home"))).unwrap();
        let base = format!("http://127.0.0.1:{port}/m.onnx");
        let url = format!("{base}?token=SECRET");
        let report = pm.add_custom_pack(&helmet_spec(url.clone())).unwrap();
        assert_eq!(report.resolved_url, format!("{base}?..."));

        let mut manifest = pm.list_installed().unwrap().remove(0);
        assert_eq!(manifest.weights[0].url, url);
        assert_eq!(manifest.weights[0].name, "m.onnx");
        sync::redact_manifest(&mut manifest);
        assert!(!serde_yaml::to_string(&manifest).unwrap().contains("SECRET"));
    }

    #[test]
    fn parses_hf_id2label_in_numeric_order() {
        let body = r#"{"id2label": {"2": "Safety Vest", "0": "Hard Hat", "1": "Person"}}"#;
        let labels = parse_hf_id2label(body).unwrap();
        assert_eq!(labels, vec!["hard_hat", "person", "safety_vest"]);
    }

    #[test]
    fn missing_hf_labels_keep_their_class_index() {
        let body = r#"{"id2label": {"1": "person", "2": "bicycle", "4": "car"}}"#;
        assert_eq!(
            parse_hf_id2label(body).unwrap(),
            ["unused_0", "person", "bicycle", "unused_3", "car"]
        );
        let body = r#"{"id2label": {"0": "a", "1": " ", "2": "猫", "3": "b", "4": null}}"#;
        assert_eq!(
            parse_hf_id2label(body).unwrap(),
            ["a", "unused_1", "class_2", "b"]
        );
        for useless in [
            r#"{"id2label": {}}"#,
            r#"{"id2label": {"0": ""}}"#,
            r#"{"id2label": {"0": "a", "4000000000": "b"}}"#,
        ] {
            assert_eq!(parse_hf_id2label(useless), None, "{useless}");
        }
    }

    #[test]
    fn user_labels_can_be_queried() {
        let given = [
            "House Cat",
            "Person",
            "hard-hat",
            "หมวก",
            "7",
            "3D Printer",
            "dog",
        ];
        let labels = QueryLabels::from_user(&given.map(String::from)).unwrap();
        assert_eq!(
            labels.names,
            [
                "house_cat",
                "person",
                "hard_hat",
                "class_3",
                "_7",
                "3d_printer",
                "dog"
            ]
        );
        assert_eq!(labels.renamed.len(), 6);
        let aliases: Vec<_> = labels.aliases.keys().map(String::as_str).collect();
        assert_eq!(aliases, ["Person", "hard-hat"]);
        assert!(QueryLabels::from_user(&["a".into(), " ".into(), "b".into()]).is_err());
    }

    #[test]
    fn enrichers_get_a_runner_that_can_enrich() {
        assert_eq!(default_runner_for_role(Role::Enricher), "onnx-enricher");
        assert_eq!(default_runner_for_role(Role::Classifier), "onnx-classifier");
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
