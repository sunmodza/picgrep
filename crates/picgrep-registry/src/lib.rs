//! Model package manager, pointer registry, manifest validation, and SHA-256 weight storage.

pub mod custom;
pub mod starter;

pub use custom::{
    fetch_hf_labels, normalize_label_token, parse_hf_id2label, resolve_model_source_url,
    CustomPackReport, CustomPackSpec, ResolvedSource, TIER1_ONNX_RUNNERS,
};

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use picgrep_core::{
    BundleManifest, CoreError, CostTier, Manifest, PicgrepConfig, PicgrepPaths, RegistrySource,
    Role, WeightSource,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Names of built-in starter packages shipped with `picgrep`.
pub const STARTER_PACKAGES: &[&str] = &[
    "core/quality",
    "core/color",
    "yolo/coco",
    "ocr/rapid",
    "clip/open",
];

#[derive(Debug, Error)]
pub enum RegistryError {
    #[error("core error: {0}")]
    Core(#[from] CoreError),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("YAML error: {0}")]
    Yaml(#[from] serde_yaml::Error),
    #[error("package `{0}` not found in any configured registry")]
    PackageNotFound(String),
    #[error("bundle `@{0}` not found in any configured registry")]
    BundleNotFound(String),
    #[error("package `{0}` is not installed")]
    NotInstalled(String),
    #[error("package `{id}` has license `{license}` which is blocked by `--commercial-only`")]
    LicenseNotCommercial { id: String, license: String },
    #[error("weight download failed for `{url}`: {reason}")]
    DownloadFailed { url: String, reason: String },
    #[error("SHA-256 checksum mismatch for `{weight}`: expected {expected}, got {actual}")]
    ChecksumMismatch {
        weight: String,
        expected: String,
        actual: String,
    },
    #[error("registry error: {0}")]
    Registry(String),
}

/// Options controlling `picgrep install`.
#[derive(Debug, Clone, Default)]
pub struct InstallOptions {
    pub commercial_only: bool,
    /// When `true`, installs manifest metadata without downloading remote weights (useful for offline dry-runs or lazy fetch).
    pub manifest_only: bool,
    pub force: bool,
}

/// Summary returned for each installed package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstallReport {
    pub package_id: String,
    pub version: String,
    pub license: String,
    pub commercial_friendly: bool,
    pub is_tier2: bool,
    pub role: Role,
    pub cost: CostTier,
    pub weights_verified: usize,
    pub weights_reused_from_store: usize,
}

/// Entry returned by `picgrep vocab`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VocabEntry {
    pub term: String,
    pub providers: Vec<VocabProvider>,
    pub aliases: Vec<String>,
    pub collision: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VocabProvider {
    pub package_id: String,
    pub namespace: String,
    pub role: Role,
    pub cost: CostTier,
}

/// Model Package Manager operating on `~/.picgrep/`.
pub struct PackageManager {
    paths: PicgrepPaths,
}

impl PackageManager {
    pub fn new(paths: PicgrepPaths) -> Result<Self, RegistryError> {
        paths.ensure_dirs()?;
        Ok(Self { paths })
    }

    pub fn paths(&self) -> &PicgrepPaths {
        &self.paths
    }

    /// Loads `config.toml`.
    pub fn load_config(&self) -> Result<PicgrepConfig, RegistryError> {
        Ok(PicgrepConfig::load(&self.paths.config_file())?)
    }

    /// Saves `config.toml`.
    pub fn save_config(&self, cfg: &PicgrepConfig) -> Result<(), RegistryError> {
        Ok(cfg.save(&self.paths.config_file())?)
    }

    /// Lists all available packages from embedded starter pack + synced local/private registries.
    pub fn available_manifests(&self) -> Result<Vec<Manifest>, RegistryError> {
        let mut by_id: BTreeMap<String, Manifest> = BTreeMap::new();
        for m in starter::load_embedded_manifests() {
            by_id.insert(m.id.clone(), m);
        }
        // Overlay manifests found in ~/.picgrep/registry/
        for path in find_yaml_files(&self.paths.registry_dir(), "manifest.yaml")? {
            if let Ok(raw) = fs::read_to_string(&path) {
                if let Ok(m) = Manifest::from_yaml(&raw) {
                    by_id.insert(m.id.clone(), m);
                }
            }
        }
        Ok(by_id.into_values().collect())
    }

    /// Lists all available bundles (`@bundle/<name>`) from embedded + synced registries.
    pub fn available_bundles(&self) -> Result<Vec<BundleManifest>, RegistryError> {
        let mut by_name: BTreeMap<String, BundleManifest> = BTreeMap::new();
        for b in starter::load_embedded_bundles() {
            by_name.insert(b.name.clone(), b);
        }
        let reg_dir = self.paths.registry_dir();
        if reg_dir.exists() {
            for entry in fs::read_dir(&reg_dir)? {
                let entry = entry?;
                let bundles_dir = entry.path().join("bundles");
                if bundles_dir.is_dir() {
                    for f in fs::read_dir(bundles_dir)? {
                        let f = f?;
                        if f.path().extension().and_then(|e| e.to_str()) == Some("yaml") {
                            if let Ok(raw) = fs::read_to_string(f.path()) {
                                if let Ok(b) = serde_yaml::from_str::<BundleManifest>(&raw) {
                                    by_name.insert(b.name.clone(), b);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(by_name.into_values().collect())
    }

    /// Searches available packages by substring match across id, description, role, classes, tags, and aliases.
    pub fn search(
        &self,
        query: &str,
        commercial_only: bool,
    ) -> Result<Vec<Manifest>, RegistryError> {
        let q = query.trim().to_ascii_lowercase();
        let all = self.available_manifests()?;
        Ok(all
            .into_iter()
            .filter(|m| !commercial_only || m.is_commercial_friendly())
            .filter(|m| {
                if q.is_empty() {
                    return true;
                }
                m.id.to_ascii_lowercase().contains(&q)
                    || m.description.to_ascii_lowercase().contains(&q)
                    || m.role.as_str().contains(&q)
                    || m.classes
                        .iter()
                        .any(|c| c.to_ascii_lowercase().contains(&q))
                    || m.tags.iter().any(|t| t.to_ascii_lowercase().contains(&q))
                    || m.aliases
                        .keys()
                        .any(|a| a.to_ascii_lowercase().contains(&q))
            })
            .collect())
    }

    /// Installs a single package (`yolo/coco`), a bundle (`@bundle/starter`), or a local `manifest.yaml` file.
    pub fn install(
        &self,
        spec: &str,
        opts: &InstallOptions,
    ) -> Result<Vec<InstallReport>, RegistryError> {
        let as_path = Path::new(spec);
        if as_path.is_file()
            && matches!(
                as_path.extension().and_then(|e| e.to_str()),
                Some("yaml" | "yml")
            )
        {
            return Ok(vec![self.install_from_yaml_file(as_path, opts)?]);
        }

        if let Some(bundle_name) = spec.strip_prefix("@bundle/") {
            let bundles = self.available_bundles()?;
            let bundle = bundles
                .into_iter()
                .find(|b| b.name == bundle_name)
                .ok_or_else(|| RegistryError::BundleNotFound(format!("bundle/{bundle_name}")))?;

            let mut reports = Vec::new();
            for pkg_id in &bundle.packages {
                reports.push(self.install_single(pkg_id, opts)?);
            }
            return Ok(reports);
        }

        Ok(vec![self.install_single(spec, opts)?])
    }

    /// Installs a single package by ID from available registries, verifying license & weight SHA-256 digests.
    pub fn install_single(
        &self,
        package_id: &str,
        opts: &InstallOptions,
    ) -> Result<InstallReport, RegistryError> {
        let manifest = self
            .available_manifests()?
            .into_iter()
            .find(|m| m.id == package_id)
            .ok_or_else(|| RegistryError::PackageNotFound(package_id.to_string()))?;

        self.install_manifest(&manifest, opts)
    }

    /// Installs directly from an already-parsed `Manifest` (useful for custom local manifests and tests).
    pub fn install_manifest(
        &self,
        manifest: &Manifest,
        opts: &InstallOptions,
    ) -> Result<InstallReport, RegistryError> {
        manifest.validate()?;

        if opts.commercial_only && !manifest.is_commercial_friendly() {
            return Err(RegistryError::LicenseNotCommercial {
                id: manifest.id.clone(),
                license: manifest.license.clone(),
            });
        }

        let mut weights_verified = 0usize;
        let mut weights_reused = 0usize;

        if !opts.manifest_only {
            for weight in &manifest.weights {
                let target = self.paths.weight_file(&weight.sha256);
                if target.exists() && !opts.force {
                    // Re-verify existing file integrity!
                    let actual = sha256_file(&target)?;
                    if actual.eq_ignore_ascii_case(&weight.sha256) {
                        weights_reused += 1;
                        weights_verified += 1;
                        continue;
                    }
                    // Corrupted cached weight -> re-download
                    let _ = fs::remove_file(&target);
                }

                download_and_verify_weight(weight, &target)?;
                weights_verified += 1;
            }
        }

        let pkg_dir = self.paths.package_dir(&manifest.id);
        fs::create_dir_all(&pkg_dir)?;

        if !opts.manifest_only {
            for asset in &manifest.assets {
                let target = pkg_dir.join(&asset.name);
                if target.exists() && !opts.force {
                    let actual = sha256_file(&target)?;
                    if actual.eq_ignore_ascii_case(&asset.sha256) {
                        weights_reused += 1;
                        weights_verified += 1;
                        continue;
                    }
                    let _ = fs::remove_file(&target);
                }

                download_and_verify_weight(asset, &target)?;
                weights_verified += 1;
            }
        }

        let yaml = serde_yaml::to_string(manifest)?;
        fs::write(pkg_dir.join("manifest.yaml"), yaml)?;

        Ok(InstallReport {
            package_id: manifest.id.clone(),
            version: manifest.version.clone(),
            license: manifest.license.clone(),
            commercial_friendly: manifest.is_commercial_friendly(),
            is_tier2: manifest.is_tier2(),
            role: manifest.role,
            cost: manifest.cost,
            weights_verified,
            weights_reused_from_store: weights_reused,
        })
    }

    /// Removes an installed package manifest (and Tier-2 directory if any).
    pub fn remove(&self, package_id: &str) -> Result<(), RegistryError> {
        let pkg_dir = self.paths.package_dir(package_id);
        if !pkg_dir.join("manifest.yaml").exists() {
            return Err(RegistryError::NotInstalled(package_id.to_string()));
        }
        fs::remove_dir_all(&pkg_dir)?;
        Ok(())
    }

    /// Lists all installed package manifests sorted by `(cost, id)`.
    pub fn list_installed(&self) -> Result<Vec<Manifest>, RegistryError> {
        let mut manifests = Vec::new();
        for path in find_yaml_files(&self.paths.packages_dir(), "manifest.yaml")? {
            let raw = fs::read_to_string(&path)?;
            let m = Manifest::from_yaml(&raw)?;
            manifests.push(m);
        }
        manifests.sort_by(|a, b| a.cost.cmp(&b.cost).then_with(|| a.id.cmp(&b.id)));
        Ok(manifests)
    }

    /// Ensures the zero-weight built-in heuristic packages (`core/quality`, `core/color`) are installed.
    pub fn ensure_builtins_installed(&self) -> Result<(), RegistryError> {
        let installed = self.list_installed()?;
        for builtin_id in ["core/quality", "core/color"] {
            if !installed.iter().any(|m| m.id == builtin_id) {
                let _ = self.install_single(builtin_id, &InstallOptions::default())?;
            }
        }
        Ok(())
    }

    /// Returns the content-addressed local weight paths for an installed package.
    pub fn resolved_weight_paths(&self, manifest: &Manifest) -> Vec<PathBuf> {
        manifest
            .weights
            .iter()
            .map(|w| self.paths.weight_file(&w.sha256))
            .collect()
    }

    /// Builds a manifest-driven vocabulary index across all installed models (FR-2.1, FR-3.2, FR-3.4).
    pub fn vocab(&self) -> Result<Vec<VocabEntry>, RegistryError> {
        let installed = self.list_installed()?;
        let mut map: BTreeMap<String, VocabEntry> = BTreeMap::new();

        for m in &installed {
            let provider = VocabProvider {
                package_id: m.id.clone(),
                namespace: m.namespace().to_string(),
                role: m.role,
                cost: m.cost,
            };

            for term in m.vocab_terms() {
                let entry = map.entry(term.to_string()).or_insert_with(|| VocabEntry {
                    term: term.to_string(),
                    providers: Vec::new(),
                    aliases: Vec::new(),
                    collision: false,
                });
                if !entry
                    .providers
                    .iter()
                    .any(|p| p.package_id == provider.package_id)
                {
                    entry.providers.push(provider.clone());
                }
            }

            for (alias, canonical) in &m.aliases {
                if let Some(entry) = map.get_mut(canonical) {
                    if !entry.aliases.contains(alias) {
                        entry.aliases.push(alias.clone());
                    }
                }
            }
        }

        for entry in map.values_mut() {
            entry.aliases.sort();
            // Packs sharing a namespace and role (`yolo/coco` + `yolo/coco-nano`) are size variants, not a
            // collision: the query compiler picks one of them.
            entry.collision = entry.providers.iter().any(|p| {
                p.namespace != entry.providers[0].namespace || p.role != entry.providers[0].role
            });
        }

        Ok(map.into_values().collect())
    }

    /// Registers a private or third-party registry (local directory path, `file://`, or remote URL)
    /// and syncs any local manifests into `~/.picgrep/registry/<name>/`.
    pub fn add_registry(&self, name: &str, url_or_path: &str) -> Result<usize, RegistryError> {
        if name.trim().is_empty() || name.contains('/') || name.contains('\\') {
            return Err(RegistryError::Registry(format!(
                "invalid registry name `{name}`"
            )));
        }
        let mut cfg = self.load_config()?;
        cfg.registries.retain(|r| r.name != name);
        cfg.registries.push(RegistrySource {
            name: name.to_string(),
            url: url_or_path.to_string(),
        });
        self.save_config(&cfg)?;

        let dest = self.paths.registry_dir().join(name);
        if dest.exists() {
            fs::remove_dir_all(&dest)?;
        }
        fs::create_dir_all(&dest)?;

        // If the source is a local filesystem directory (or `file://`), copy its manifests & bundles directly.
        let local_path = url_or_path.strip_prefix("file://").unwrap_or(url_or_path);
        let src_path = Path::new(local_path);
        if src_path.is_dir() {
            let count = sync_local_registry_dir(src_path, &dest)?;
            return Ok(count);
        }

        // For remote Git URLs, attempt a shallow `git clone --depth 1` if `git` is available.
        if url_or_path.starts_with("http://")
            || url_or_path.starts_with("https://")
            || url_or_path.starts_with("git@")
        {
            let status = std::process::Command::new("git")
                .args(["clone", "--depth", "1", url_or_path])
                .arg(&dest)
                .status();
            if let Ok(st) = status {
                if st.success() {
                    let count = find_yaml_files(&dest, "manifest.yaml")?.len();
                    return Ok(count);
                }
            }
        }

        Ok(0)
    }
}

fn sync_local_registry_dir(src: &Path, dest: &Path) -> Result<usize, RegistryError> {
    let mut synced = 0usize;
    for manifest_path in find_yaml_files(src, "manifest.yaml")? {
        let raw = fs::read_to_string(&manifest_path)?;
        let manifest = Manifest::from_yaml(&raw)?;
        let rel = manifest_path.strip_prefix(src).unwrap_or(&manifest_path);
        let out_path = dest.join(rel);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&out_path, serde_yaml::to_string(&manifest)?)?;
        synced += 1;
    }

    let bundles_src = src.join("bundles");
    if bundles_src.is_dir() {
        let bundles_dest = dest.join("bundles");
        fs::create_dir_all(&bundles_dest)?;
        for entry in fs::read_dir(&bundles_src)? {
            let entry = entry?;
            if entry.path().extension().and_then(|e| e.to_str()) == Some("yaml") {
                fs::copy(entry.path(), bundles_dest.join(entry.file_name()))?;
            }
        }
    }
    Ok(synced)
}

fn find_yaml_files(root: &Path, filename: &str) -> Result<Vec<PathBuf>, RegistryError> {
    let mut out = Vec::new();
    if !root.exists() {
        return Ok(out);
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.file_name().and_then(|n| n.to_str()) == Some(filename) {
                out.push(path);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Computes lowercase hex SHA-256 of a file using streaming I/O.
pub fn sha256_file(path: &Path) -> Result<String, io::Error> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn download_and_verify_weight(weight: &WeightSource, dest: &Path) -> Result<(), RegistryError> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = dest.with_extension("part");
    let mut hasher = Sha256::new();
    let mut out_file = File::create(&tmp_path)?;

    let copy_res: Result<(), RegistryError> =
        if let Some(local) = weight.url.strip_prefix("file://") {
            let mut src = File::open(local).map_err(|e| RegistryError::DownloadFailed {
                url: weight.url.clone(),
                reason: e.to_string(),
            })?;
            stream_and_hash(&mut src, &mut out_file, &mut hasher).map_err(RegistryError::Io)
        } else if weight.url.starts_with("http://") || weight.url.starts_with("https://") {
            let size_hint = weight
                .size_bytes
                .map(|b| format!(" ({:.1} MB)", b as f64 / (1024.0 * 1024.0)))
                .unwrap_or_default();
            eprintln!("  Downloading {}{} ...", weight.name, size_hint);
            let agent = ureq::AgentBuilder::new()
                .user_agent(concat!("picgrep/", env!("CARGO_PKG_VERSION")))
                .timeout_connect(std::time::Duration::from_secs(30))
                .timeout_read(std::time::Duration::from_secs(300))
                .build();
            let mut req = agent.get(&weight.url);
            if weight.url.starts_with("https://huggingface.co/") {
                if let Some(tok) = custom::hf_token_from_env() {
                    req = req.set("Authorization", &format!("Bearer {tok}"));
                }
            }
            let resp = req.call().map_err(|e| RegistryError::DownloadFailed {
                url: weight.url.clone(),
                reason: e.to_string(),
            })?;
            let mut reader = resp.into_reader();
            stream_and_hash(&mut reader, &mut out_file, &mut hasher).map_err(RegistryError::Io)
        } else {
            // Allow direct local filesystem paths in private registries.
            let mut src = File::open(&weight.url).map_err(|e| RegistryError::DownloadFailed {
                url: weight.url.clone(),
                reason: e.to_string(),
            })?;
            stream_and_hash(&mut src, &mut out_file, &mut hasher).map_err(RegistryError::Io)
        };

    if let Err(err) = copy_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    out_file.flush()?;
    drop(out_file);

    let actual = hex::encode(hasher.finalize());
    if !actual.eq_ignore_ascii_case(&weight.sha256) {
        let _ = fs::remove_file(&tmp_path);
        return Err(RegistryError::ChecksumMismatch {
            weight: weight.name.clone(),
            expected: weight.sha256.clone(),
            actual,
        });
    }

    if dest.exists() {
        let _ = fs::remove_file(dest);
    }
    fs::rename(&tmp_path, dest)?;
    Ok(())
}

fn stream_and_hash<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    hasher: &mut Sha256,
) -> io::Result<()> {
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        writer.write_all(&buf[..n])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_pm() -> (tempfile::TempDir, PackageManager) {
        let tmp = tempfile::tempdir().unwrap();
        let pm = PackageManager::new(PicgrepPaths::from_root(tmp.path())).unwrap();
        (tmp, pm)
    }

    #[test]
    fn starter_pack_contains_five_packages_and_validates() {
        assert_eq!(STARTER_PACKAGES.len(), 5);
        let manifests = starter::load_embedded_manifests();
        assert_eq!(manifests.len(), 35);
        let bundles = starter::load_embedded_bundles();
        assert_eq!(bundles.len(), 11);
    }

    #[test]
    fn all_repo_registry_manifests_and_bundles_validate() {
        let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let packages_root = workspace_root.join("registry").join("packages");
        let bundles_root = workspace_root.join("registry").join("bundles");

        let manifest_files = find_yaml_files(&packages_root, "manifest.yaml").unwrap();
        assert!(
            manifest_files.len() >= 5,
            "expected at least 5 registry manifests"
        );

        let mut known_ids = std::collections::BTreeSet::new();
        for path in manifest_files {
            let raw = fs::read_to_string(&path).unwrap();
            let manifest = Manifest::from_yaml(&raw)
                .unwrap_or_else(|e| panic!("invalid manifest {}: {e}", path.display()));

            // Enforce directory path `<ns>/<name>/manifest.yaml` matches `manifest.id`
            let rel = path
                .strip_prefix(&packages_root)
                .unwrap()
                .parent()
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            assert_eq!(
                rel, manifest.id,
                "registry path `{rel}` must match manifest id `{}`",
                manifest.id
            );
            known_ids.insert(manifest.id);
        }

        if bundles_root.is_dir() {
            for entry in fs::read_dir(&bundles_root).unwrap() {
                let path = entry.unwrap().path();
                if path.extension().and_then(|e| e.to_str()) == Some("yaml") {
                    let raw = fs::read_to_string(&path).unwrap();
                    let bundle: BundleManifest = serde_yaml::from_str(&raw)
                        .unwrap_or_else(|e| panic!("invalid bundle {}: {e}", path.display()));
                    for pkg in &bundle.packages {
                        assert!(
                            known_ids.contains(pkg),
                            "bundle `{}` references unknown package `{pkg}`",
                            bundle.name
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn search_install_list_vocab_and_remove_builtins() {
        let (_tmp, pm) = temp_pm();

        let hits = pm.search("blur", false).unwrap();
        assert!(hits.iter().any(|m| m.id == "core/quality"));

        let reports = pm
            .install("core/quality", &InstallOptions::default())
            .unwrap();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].package_id, "core/quality");
        assert!(reports[0].commercial_friendly);

        pm.install("core/color", &InstallOptions::default())
            .unwrap();
        let installed = pm.list_installed().unwrap();
        assert_eq!(installed.len(), 2);

        let vocab = pm.vocab().unwrap();
        assert!(vocab
            .iter()
            .any(|v| v.term == "blur" && v.aliases.contains(&"blurry".into())));
        assert!(vocab.iter().any(|v| v.term == "red"));

        pm.remove("core/color").unwrap();
        assert_eq!(pm.list_installed().unwrap().len(), 1);
        assert!(matches!(
            pm.remove("core/color"),
            Err(RegistryError::NotInstalled(_))
        ));
    }

    #[test]
    fn install_bundle_manifest_only_and_detect_vocab_collisions() {
        let (_tmp, pm) = temp_pm();
        let reports = pm
            .install(
                "@bundle/starter",
                &InstallOptions {
                    manifest_only: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(reports.len(), 4);

        let vocab = pm.vocab().unwrap();
        // `orange` is in both `core/color` (tag) and `yolo/coco` (class) -> collision flagged!
        let orange = vocab.iter().find(|v| v.term == "orange").unwrap();
        assert!(orange.collision);
        assert_eq!(orange.providers.len(), 2);
    }

    #[test]
    fn vocab_does_not_flag_size_variants_as_collisions() {
        let (_tmp, pm) = temp_pm();
        let opts = InstallOptions {
            manifest_only: true,
            ..Default::default()
        };
        pm.install("@bundle/starter", &opts).unwrap();
        pm.install("@bundle/lite", &opts).unwrap();

        let vocab = pm.vocab().unwrap();
        // `yolo/coco` and `yolo/coco-nano` both provide `cat`, which a bare `cat` query accepts.
        let cat = vocab.iter().find(|v| v.term == "cat").unwrap();
        assert_eq!(cat.providers.len(), 2);
        assert!(!cat.collision);
        // `orange` is still a color and a fruit.
        let orange = vocab.iter().find(|v| v.term == "orange").unwrap();
        assert!(orange.collision);
    }

    #[test]
    fn private_registry_sha256_verification_dedup_and_commercial_only() {
        let (_tmp, pm) = temp_pm();
        let reg_tmp = tempfile::tempdir().unwrap();

        // Create a real local weight file and auxiliary asset file and compute exact SHA-256
        let weight_bytes = b"fake-onnx-model-binary-content-v1";
        let weight_file = reg_tmp.path().join("factory_box.onnx");
        fs::write(&weight_file, weight_bytes).unwrap();
        let digest = sha256_file(&weight_file).unwrap();

        let dict_bytes = b"A\nB\nC\n";
        let dict_file = reg_tmp.path().join("labels.txt");
        fs::write(&dict_file, dict_bytes).unwrap();
        let dict_digest = sha256_file(&dict_file).unwrap();

        // Write a private registry package with valid SHA-256 weight + asset
        let pkg_dir = reg_tmp.path().join("packages/factory/box");
        fs::create_dir_all(&pkg_dir).unwrap();
        let weight_url = format!(
            "file://{}",
            weight_file.display().to_string().replace('\\', "/")
        );
        let dict_url = format!(
            "file://{}",
            dict_file.display().to_string().replace('\\', "/")
        );
        let valid_yaml = format!(
            r#"
id: factory/box
version: 1.2.0
license: MIT
description: Factory cardboard box detector
role: detector
cost: low
runner: onnx-yolo
default_conf: 0.4
classes: [box, pallet]
weights:
  - name: factory_box.onnx
    url: "{weight_url}"
    sha256: "{digest}"
assets:
  - name: labels.txt
    url: "{dict_url}"
    sha256: "{dict_digest}"
"#
        );
        fs::write(pkg_dir.join("manifest.yaml"), valid_yaml).unwrap();

        // Write a non-commercial AGPL package with a tampered SHA-256
        let agpl_dir = reg_tmp.path().join("packages/research/secret");
        fs::create_dir_all(&agpl_dir).unwrap();
        let bad_sha = "f".repeat(64);
        let agpl_yaml = format!(
            r#"
id: research/secret
version: 0.1.0
license: AGPL-3.0
description: Research-only model
role: detector
cost: high
runner: onnx-yolo
classes: [secret_obj]
weights:
  - name: secret.onnx
    url: "{weight_url}"
    sha256: "{bad_sha}"
"#
        );
        fs::write(agpl_dir.join("manifest.yaml"), agpl_yaml).unwrap();

        let synced = pm
            .add_registry("corp", reg_tmp.path().to_str().unwrap())
            .unwrap();
        assert_eq!(synced, 2);

        // Commercial-only blocks AGPL package
        let err = pm
            .install(
                "research/secret",
                &InstallOptions {
                    commercial_only: true,
                    ..Default::default()
                },
            )
            .unwrap_err();
        assert!(matches!(err, RegistryError::LicenseNotCommercial { .. }));

        // Tampered SHA-256 fails verification even when commercial_only = false
        let err_sha = pm
            .install("research/secret", &InstallOptions::default())
            .unwrap_err();
        assert!(matches!(err_sha, RegistryError::ChecksumMismatch { .. }));

        // Valid SHA-256 installs cleanly and stores content-addressed weight + package asset
        let rep1 = pm
            .install("factory/box", &InstallOptions::default())
            .unwrap();
        assert_eq!(rep1[0].weights_verified, 2);
        assert_eq!(rep1[0].weights_reused_from_store, 0);
        assert!(pm.paths().weight_file(&digest).exists());
        assert!(pm
            .paths()
            .package_dir("factory/box")
            .join("labels.txt")
            .exists());

        // Re-installing reuses verified weight & asset without re-downloading
        let rep2 = pm
            .install("factory/box", &InstallOptions::default())
            .unwrap();
        assert_eq!(rep2[0].weights_reused_from_store, 2);
    }
}
