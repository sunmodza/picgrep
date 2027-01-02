//! Model package manager, pointer registry, manifest validation, and SHA-256 weight storage.

pub mod custom;
pub mod starter;
mod store;
mod sync;

pub use custom::{
    fetch_hf_labels, normalize_label_token, parse_hf_id2label, resolve_model_source_url,
    CustomPackReport, CustomPackSpec, PackAddition, ResolvedSource, TIER1_ONNX_RUNNERS,
};
pub use store::sha256_file;
pub use sync::{redact_manifest, redact_url};

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use picgrep_core::{
    one_line, validate_package_id, BundleManifest, CoreError, CostTier, Manifest, PicgrepConfig,
    PicgrepPaths, Role, WeightSource,
};
use picgrep_dsl::narrow_candidates;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Starts the first line of an installed manifest that did not come from the official registry. A
/// comment, because the manifest format must stay the one that released versions know.
const SOURCE_COMMENT: &str = "# picgrep source: ";

/// Runners without a model file.
const BUILTIN_RUNNERS: &[&str] = &["builtin/quality", "builtin/color"];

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
    #[error("cannot download `{url}`: {reason}")]
    DownloadFailed { url: String, reason: String },
    #[error("SHA-256 checksum mismatch for `{weight}`: expected {expected}, got {actual}")]
    ChecksumMismatch {
        weight: String,
        expected: String,
        actual: String,
    },
    #[error("package `{0}` runs external code (Tier-2 plugin) and is refused here; install it in a terminal with `picgrep install {0}` and approve it with `picgrep trust {0}`")]
    Tier2Refused(String),
    #[error("`{id}` is an official package, but registry `{registry}` has another one with the same name; choose with `--registry official` or `--registry {registry}`")]
    RegistryConflict { id: String, registry: String },
    /// Only with [`InstallOptions::keep_local`].
    #[error("`{0}` was installed from a file or with `picgrep pack add` and would be replaced")]
    LocalPackage(String),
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
    /// Fails with [`RegistryError::LocalPackage`], before anything is written, if a package from a registry would
    /// replace one that the user installed from a file or with `picgrep pack add`. Packages that v0.3.6 or earlier
    /// installed are recognised only by a model file on this computer or the license `custom`.
    pub keep_local: bool,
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
    /// Where the manifest came from.
    pub source: PackageSource,
}

/// Where a manifest comes from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackageSource {
    /// The official registry, which is compiled into picgrep.
    BuiltIn,
    /// A registry added with `picgrep registry add <name> ...`.
    Registry(String),
    /// A manifest file or `picgrep pack add`.
    Local,
}

impl PackageSource {
    /// The source that a user means by a registry name. `official` is the built-in registry.
    pub fn from_registry_name(name: &str) -> Self {
        if name.eq_ignore_ascii_case(sync::OFFICIAL_REGISTRY) {
            Self::BuiltIn
        } else {
            Self::Registry(name.to_string())
        }
    }
}

impl fmt::Display for PackageSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BuiltIn => f.write_str("official (built in)"),
            Self::Registry(name) => write!(f, "registry `{name}`"),
            Self::Local => f.write_str("local"),
        }
    }
}

/// A package that can be installed, and the registry that offers it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AvailablePackage {
    pub manifest: Manifest,
    pub source: PackageSource,
}

/// An installed package whose `manifest.yaml` cannot be used.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrokenPackage {
    /// The folder below `packages/`. Not always a valid id.
    pub package_id: String,
    pub manifest_path: PathBuf,
    pub problem: String,
    /// What the user can do about it, as a sentence.
    pub repair: String,
}

/// An installed manifest as it is on disk.
struct InstalledManifest {
    manifest: Manifest,
    /// The user installed it from a file or another registry, so official corrections do not apply.
    is_own_choice: bool,
}

impl InstalledManifest {
    /// The official manifest that is built into this version, if it is newer than this one.
    fn newer_official(&self) -> Option<Manifest> {
        let installed = &self.manifest;
        if self.is_own_choice {
            return None;
        }
        starter::embedded_manifest(&installed.id).filter(|official| {
            is_newer(&official.version, &installed.version) && official.runner == installed.runner
        })
    }
}

/// An installed official package for which this picgrep version knows newer files, or another command
/// of an external plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackUpdate {
    pub package_id: String,
    pub installed_version: String,
    pub available_version: String,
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
    refuse_tier2: bool,
}

impl PackageManager {
    pub fn new(paths: PicgrepPaths) -> Result<Self, RegistryError> {
        // In a home that cannot be written, searches still work. Whatever writes reports the error.
        let _ = paths.ensure_dirs();
        Ok(Self {
            paths,
            refuse_tier2: false,
        })
    }

    /// Makes every install through this manager refuse packages that run external code, no matter
    /// whether they come from a registry, a bundle or a file. For callers that act for an AI agent.
    pub fn refuse_tier2(mut self) -> Self {
        self.refuse_tier2 = true;
        self
    }

    pub fn paths(&self) -> &PicgrepPaths {
        &self.paths
    }

    /// Loads `config.toml`. Registry URLs come without the credentials that older releases stored.
    pub fn load_config(&self) -> Result<PicgrepConfig, RegistryError> {
        let mut cfg = PicgrepConfig::load(&self.paths.config_file())?;
        for registry in &mut cfg.registries {
            registry.url = redact_url(&registry.url);
        }
        Ok(cfg)
    }

    /// Saves `config.toml`. An interrupted write keeps the old file.
    pub fn save_config(&self, cfg: &PicgrepConfig) -> Result<(), RegistryError> {
        self.paths.ensure_dirs()?;
        let temp = store::TempDir::create_in(self.paths.root())?;
        let draft = temp.path.join("config.toml");
        cfg.save(&draft)?;
        // The file itself may be a link to one the user keeps elsewhere.
        let config_file = self.paths.config_file();
        let dest = fs::canonicalize(&config_file).unwrap_or(config_file);
        Ok(store::write_atomically(&dest, &fs::read(&draft)?)?)
    }

    /// Lists every installable package with its source: the official ones first, then those of each
    /// added registry. An id can occur more than once.
    pub fn available_packages(&self) -> Result<Vec<AvailablePackage>, RegistryError> {
        let mut official: Vec<Manifest> = starter::load_embedded_manifests();
        let mut others = Vec::new();
        let urls = self.registry_urls();
        for (name, path) in self.registry_files(sync::is_manifest_file)? {
            let Ok(mut manifest) = sync::read_manifest(&path) else {
                continue;
            };
            let folder = path.parent().unwrap_or(&path);
            sync::resolve_relative_sources(&mut manifest, folder)?;
            // A copy of the official registry is not a competitor: whichever is newer counts.
            if urls
                .get(&name)
                .is_some_and(|url| sync::is_official_url(url))
            {
                if let Some(built_in) = official.iter_mut().find(|m| m.id == manifest.id) {
                    if is_newer(&manifest.version, &built_in.version) {
                        *built_in = manifest;
                    }
                    continue;
                }
            }
            others.push(AvailablePackage {
                manifest,
                source: PackageSource::Registry(name),
            });
        }
        let official = official.into_iter().map(|manifest| AvailablePackage {
            manifest,
            source: PackageSource::BuiltIn,
        });
        Ok(official.chain(others).collect())
    }

    /// Lists all available packages from the built-in registry and the added ones, one per id.
    /// Other registries cannot replace an official package here, see [`Self::install_from`].
    pub fn available_manifests(&self) -> Result<Vec<Manifest>, RegistryError> {
        let mut by_id: BTreeMap<String, AvailablePackage> = BTreeMap::new();
        for package in self.available_packages()? {
            let taken_by = by_id.get(&package.manifest.id).map(|p| &p.source);
            if taken_by != Some(&PackageSource::BuiltIn) {
                by_id.insert(package.manifest.id.clone(), package);
            }
        }
        Ok(by_id.into_values().map(|p| p.manifest).collect())
    }

    /// Lists all available bundles (`@bundle/<name>`), one per name. Official ones win.
    pub fn available_bundles(&self) -> Result<Vec<BundleManifest>, RegistryError> {
        let mut by_name: BTreeMap<String, BundleManifest> = BTreeMap::new();
        for (bundle, source) in self.all_bundles()? {
            if source == PackageSource::BuiltIn || !starter::has_embedded_bundle(&bundle.name) {
                by_name.insert(bundle.name.clone(), bundle);
            }
        }
        Ok(by_name.into_values().collect())
    }

    fn all_bundles(&self) -> Result<Vec<(BundleManifest, PackageSource)>, RegistryError> {
        let mut bundles: Vec<_> = starter::load_embedded_bundles()
            .into_iter()
            .map(|b| (b, PackageSource::BuiltIn))
            .collect();
        let urls = self.registry_urls();
        for (name, path) in self.registry_files(sync::is_bundle_file)? {
            let Some(bundle) = sync::read_bundle(&path) else {
                continue;
            };
            // Bundles have no version, so a copy of the official registry only adds new ones.
            let is_official_copy = urls
                .get(&name)
                .is_some_and(|url| sync::is_official_url(url));
            if !(is_official_copy && starter::has_embedded_bundle(&bundle.name)) {
                bundles.push((bundle, PackageSource::Registry(name)));
            }
        }
        Ok(bundles)
    }

    /// Files in the added registries, each with the name of its registry.
    fn registry_files(
        &self,
        accept: impl Fn(&Path) -> bool,
    ) -> Result<Vec<(String, PathBuf)>, RegistryError> {
        let root = self.paths.registry_dir();
        let files = sync::find_files(&root, 1, accept)?;
        let with_name = |path: PathBuf| {
            let first = path.strip_prefix(&root).ok()?.components().next()?;
            Some((first.as_os_str().to_string_lossy().into_owned(), path))
        };
        Ok(files.into_iter().filter_map(with_name).collect())
    }

    /// Where each added registry came from, as far as the configuration says.
    fn registry_urls(&self) -> BTreeMap<String, String> {
        let cfg = self.load_config().unwrap_or_default();
        cfg.registries
            .into_iter()
            .map(|r| (r.name, r.url))
            .collect()
    }

    /// Searches available packages by substring match across id, description, role, classes, tags, and aliases.
    pub fn search(
        &self,
        query: &str,
        commercial_only: bool,
    ) -> Result<Vec<Manifest>, RegistryError> {
        let mut found = self.available_manifests()?;
        found.retain(|m| matches_search(m, query, commercial_only));
        Ok(found)
    }

    /// Like [`Self::search`], but lists the offers of every registry and names their source.
    pub fn search_packages(
        &self,
        query: &str,
        commercial_only: bool,
    ) -> Result<Vec<AvailablePackage>, RegistryError> {
        let mut found = self.available_packages()?;
        found.retain(|p| matches_search(&p.manifest, query, commercial_only));
        found.sort_by(|a, b| a.manifest.id.cmp(&b.manifest.id));
        Ok(found)
    }

    /// Installs a single package (`yolo/coco`), a bundle (`@bundle/starter` or `@starter`), or a local
    /// `manifest.yaml` file.
    ///
    /// Fails with [`RegistryError::RegistryConflict`] when an added registry has another package
    /// under an official id. The caller then has to name the source, see [`Self::install_from`].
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
        self.install_resolved(None, spec, opts)
    }

    /// Installs a package or bundle as one registry offers it. Automatic installs must use
    /// [`PackageSource::BuiltIn`], so that an added registry cannot slip in another model.
    /// Members of a bundle that its registry lacks come from wherever they are available.
    pub fn install_from(
        &self,
        source: &PackageSource,
        spec: &str,
        opts: &InstallOptions,
    ) -> Result<Vec<InstallReport>, RegistryError> {
        self.install_resolved(Some(source), spec, opts)
    }

    fn install_resolved(
        &self,
        source: Option<&PackageSource>,
        spec: &str,
        opts: &InstallOptions,
    ) -> Result<Vec<InstallReport>, RegistryError> {
        let available = self.available_packages()?;
        let packages = match spec.strip_prefix('@') {
            Some(name) => {
                let name = name.strip_prefix("bundle/").unwrap_or(name);
                self.resolve_bundle(&available, source, name)?
            }
            None => vec![resolve_package(&available, source, spec)?
                .ok_or_else(|| not_offered(source, spec))?],
        };
        // Everything is checked first, so that a refused member leaves no half-installed bundle.
        for (manifest, source) in &packages {
            self.check_installable(manifest, opts)?;
            self.check_sources(manifest, source)?;
        }
        if opts.keep_local {
            let would_be_lost = |offer: &Manifest| {
                let installed = self.paths.package_dir(&offer.id).join("manifest.yaml");
                let yaml = fs::read_to_string(installed).unwrap_or_default();
                is_local_package(&yaml, offer)
            };
            let replaced = packages.iter().filter(|(offer, _)| would_be_lost(offer));
            let replaced: Vec<&str> = replaced.map(|(offer, _)| offer.id.as_str()).collect();
            if !replaced.is_empty() {
                return Err(RegistryError::LocalPackage(replaced.join("`, `")));
            }
        }
        packages
            .into_iter()
            .map(|(manifest, source)| self.store_package(manifest, opts, source.clone()))
            .collect()
    }

    fn resolve_bundle<'a>(
        &self,
        available: &'a [AvailablePackage],
        source: Option<&PackageSource>,
        name: &str,
    ) -> Result<Vec<Offer<'a, Manifest>>, RegistryError> {
        let bundles = self.all_bundles()?;
        let offers = bundles
            .iter()
            .filter(|(bundle, _)| bundle.name == name)
            .map(|(bundle, source)| (bundle, source))
            .collect();
        let (bundle, bundle_source) = pick_offer(offers, source, &format!("@bundle/{name}"))?
            .ok_or_else(|| RegistryError::BundleNotFound(format!("bundle/{name}")))?;
        // An official bundle means the official packages.
        let member_source = match bundle_source {
            PackageSource::BuiltIn => Some(bundle_source),
            _ => source,
        };
        let resolve_member = |id: &String| match resolve_package(available, member_source, id)? {
            Some(offer) => Ok(offer),
            None => resolve_package(available, None, id)?
                .ok_or_else(|| RegistryError::PackageNotFound(id.clone())),
        };
        bundle.packages.iter().map(resolve_member).collect()
    }

    /// Installs directly from an already-parsed `Manifest` (useful for custom local manifests and tests).
    ///
    /// An installed package with the same id stays as it is until all files are complete.
    pub fn install_manifest(
        &self,
        manifest: &Manifest,
        opts: &InstallOptions,
    ) -> Result<InstallReport, RegistryError> {
        self.check_installable(manifest, opts)?;
        self.store_package(manifest, opts, PackageSource::Local)
    }

    /// Refuses a package before anything is downloaded or written.
    fn check_installable(
        &self,
        manifest: &Manifest,
        opts: &InstallOptions,
    ) -> Result<(), RegistryError> {
        manifest.validate()?;
        if self.refuse_tier2 && manifest.is_tier2() {
            return Err(RegistryError::Tier2Refused(manifest.id.clone()));
        }
        if opts.commercial_only && !manifest.is_commercial_friendly() {
            return Err(RegistryError::LicenseNotCommercial {
                id: manifest.id.clone(),
                license: manifest.license.clone(),
            });
        }
        // Such a package would install, but then no query could use it.
        let runner = manifest.runner.as_str();
        let is_onnx = TIER1_ONNX_RUNNERS.contains(&runner);
        let problem = if manifest.is_tier2() || BUILTIN_RUNNERS.contains(&runner) {
            return Ok(());
        } else if !is_onnx {
            format!("this picgrep version has no runner `{runner}`; a newer one may have it (`picgrep update`)")
        } else if manifest.weights.is_empty() {
            format!("runner `{runner}` needs at least one entry in `weights`")
        } else {
            return Ok(());
        };
        Err(RegistryError::Registry(format!(
            "package `{}` cannot be installed: {problem}",
            manifest.id
        )))
    }

    /// Registries that were downloaded must not make picgrep open files outside of them.
    fn check_sources(
        &self,
        manifest: &Manifest,
        source: &PackageSource,
    ) -> Result<(), RegistryError> {
        let PackageSource::Registry(name) = source else {
            return Ok(());
        };
        // Without a configuration entry, nothing shows that the user chose a local folder.
        match self.registry_urls().get(name) {
            Some(url) if !sync::is_git_url(url) => Ok(()),
            _ => sync::check_downloaded_sources(manifest, &self.paths.registry_dir().join(name)),
        }
    }

    /// Downloads what is missing, then puts all files in place. The manifest comes last, so that an
    /// error before that leaves an already installed version in use.
    fn store_package(
        &self,
        manifest: &Manifest,
        opts: &InstallOptions,
        source: PackageSource,
    ) -> Result<InstallReport, RegistryError> {
        self.paths.ensure_dirs()?;
        let mut downloaded = 0usize;
        let mut reused = 0usize;
        let package_dir = PackageDir::create(self.paths.checked_package_dir(&manifest.id)?)?;

        let mut new_assets = Vec::new();
        if !opts.manifest_only {
            store::remove_stale_temp_files(&self.paths.weights_dir());
            store::remove_stale_temp_files(&package_dir.path);
            for weight in &manifest.weights {
                let target = self.paths.weight_file(&weight.sha256);
                if !opts.force && store::has_sha256(&target, &weight.sha256)? {
                    reused += 1;
                    continue;
                }
                store::fetch_verified(weight, &target)?.store_as(&target, &weight.sha256)?;
                downloaded += 1;
            }
            for asset in &manifest.assets {
                let target = package_dir.path.join(&asset.name);
                if !opts.force && store::has_sha256(&target, &asset.sha256)? {
                    reused += 1;
                    continue;
                }
                let file = store::fetch_verified(asset, &target)?;
                new_assets.push((file, target, &asset.sha256));
                downloaded += 1;
            }
        }
        let mut yaml = serde_yaml::to_string(manifest)?;
        if source != PackageSource::BuiltIn {
            let source = source.to_string();
            yaml = format!("{SOURCE_COMMENT}{}\n{yaml}", source.escape_debug());
        }
        for (file, target, sha256) in new_assets {
            file.store_as(&target, sha256)?;
        }
        store::write_atomically(&package_dir.path.join("manifest.yaml"), yaml.as_bytes())?;
        package_dir.keep();

        Ok(InstallReport {
            package_id: manifest.id.clone(),
            version: manifest.version.clone(),
            license: manifest.license.clone(),
            commercial_friendly: manifest.is_commercial_friendly(),
            is_tier2: manifest.is_tier2(),
            role: manifest.role,
            cost: manifest.cost,
            weights_verified: downloaded + reused,
            weights_reused_from_store: reused,
            source,
        })
    }

    /// Removes an installed package with all its files, and withdraws the trust in its plugin.
    /// Works for packages with a broken manifest, too.
    pub fn remove(&self, package_id: &str) -> Result<(), RegistryError> {
        let pkg_dir = self.paths.removable_package_dir(package_id)?;
        if !pkg_dir.join("manifest.yaml").exists() {
            return Err(RegistryError::NotInstalled(package_id.to_string()));
        }
        // First, so that an error cannot leave trust behind for a package that is gone.
        let mut cfg = self.load_config()?;
        if cfg.untrust(package_id) {
            self.save_config(&cfg)?;
        }
        fs::remove_dir_all(&pkg_dir)?;
        Ok(())
    }

    /// Lists all installed package manifests sorted by `(cost, id)`.
    ///
    /// A manifest that cannot be used is skipped with a warning on stderr, once per process. Official
    /// packages get the corrections of this picgrep version without a new download. Packages that the
    /// user installed from a file or another registry stay as they are.
    pub fn list_installed(&self) -> Result<Vec<Manifest>, RegistryError> {
        static WARNED: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());

        let (installed, broken) = self.scan_installed()?;
        for package in broken {
            let mut warned = WARNED.lock().unwrap_or_else(|e| e.into_inner());
            if warned.insert(package.manifest_path.clone()) {
                let warning = format!(
                    "skipping an installed package, its manifest cannot be used: {}: {}. {}",
                    package.manifest_path.display(),
                    package.problem,
                    package.repair,
                );
                eprintln!("picgrep: warning: {}", one_line(&warning));
            }
        }
        let corrected = |installed: InstalledManifest| {
            let official = installed.newer_official();
            official
                .filter(|official| can_replace(&installed.manifest, official))
                .unwrap_or(installed.manifest)
        };
        let mut manifests: Vec<Manifest> = installed.into_iter().map(corrected).collect();
        manifests.sort_by(|a, b| a.cost.cmp(&b.cost).then_with(|| a.id.cmp(&b.id)));
        Ok(manifests)
    }

    /// Installed packages that [`Self::list_installed`] has to skip.
    pub fn broken_packages(&self) -> Result<Vec<BrokenPackage>, RegistryError> {
        Ok(self.scan_installed()?.1)
    }

    /// Installed official packages that need `picgrep install <id>` to get newer files. Corrections
    /// that need no download are already part of [`Self::list_installed`], except for external plugins:
    /// a new command needs the approval of the user.
    pub fn pack_updates(&self) -> Result<Vec<PackUpdate>, RegistryError> {
        let (installed, _) = self.scan_installed()?;
        let updates = installed.into_iter().filter_map(|installed| {
            let official = installed.newer_official()?;
            let installed = installed.manifest;
            (!can_replace(&installed, &official)).then_some(PackUpdate {
                package_id: installed.id,
                installed_version: installed.version,
                available_version: official.version,
            })
        });
        Ok(updates.collect())
    }

    fn scan_installed(
        &self,
    ) -> Result<(Vec<InstalledManifest>, Vec<BrokenPackage>), RegistryError> {
        let root = self.paths.packages_dir();
        let read = |path: &Path| -> Result<InstalledManifest, RegistryError> {
            let yaml = fs::read_to_string(path)?;
            Ok(InstalledManifest {
                manifest: Manifest::from_yaml(&yaml)?,
                is_own_choice: yaml.lines().any(|line| line.starts_with(SOURCE_COMMENT)),
            })
        };
        let mut manifests = Vec::new();
        let mut broken = Vec::new();
        for path in sync::find_files(&root, 2, sync::is_manifest_file)? {
            match read(&path) {
                Ok(manifest) => manifests.push(manifest),
                // Another process has just removed it.
                Err(RegistryError::Io(e)) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => {
                    let folder = path.parent().and_then(|p| p.strip_prefix(&root).ok());
                    let package_id = folder.unwrap_or(&path).to_string_lossy();
                    let package_id = package_id.replace(std::path::MAIN_SEPARATOR, "/");
                    broken.push(BrokenPackage {
                        repair: self.repair_advice(&package_id, &path),
                        package_id,
                        problem: e.to_string(),
                        manifest_path: path,
                    });
                }
            }
        }
        Ok((manifests, broken))
    }

    fn repair_advice(&self, package_id: &str, manifest_path: &Path) -> String {
        let remove = format!("`picgrep remove \"{package_id}\"`");
        // A file outside of a package folder, or a folder name that no id can express.
        let can_remove = self
            .paths
            .removable_package_dir(package_id)
            .is_ok_and(|dir| manifest_path.parent() == Some(&dir));
        if !can_remove {
            "Delete this file by hand.".into()
        } else if validate_package_id(package_id).is_ok() {
            format!("Install or add `{package_id}` again, or delete it with {remove}.")
        } else {
            format!("Delete it with {remove}.")
        }
    }

    /// Installs the built-in packs if nothing is installed yet. Other homes stay as they are: a search finds the
    /// built-in words anyway, and an installed `core/color` would make `orange` ambiguous next to `yolo/coco`.
    pub fn set_up_new_home(&self) -> Result<(), RegistryError> {
        if !self.list_installed()?.is_empty() {
            return Ok(());
        }
        for id in starter::BUILT_IN_PACKS {
            self.install_from(&PackageSource::BuiltIn, id, &InstallOptions::default())?;
        }
        Ok(())
    }

    /// Builds a manifest-driven vocabulary index across all installed models (FR-2.1, FR-3.2, FR-3.4) and the
    /// built-in words that a search adds to them.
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
                // An alias that is also a class of its own is not used as an alias.
                if m.resolve_alias(alias) != canonical {
                    continue;
                }
                if let Some(entry) = map.get_mut(canonical) {
                    if !entry.aliases.contains(alias) {
                        entry.aliases.push(alias.clone());
                    }
                }
            }
        }

        for entry in map.values_mut() {
            entry.aliases.sort();
            // The same rule as in the query compiler, so that the flag means `E104`. Tags of
            // open-vocabulary packs are only example prompts that all of them can score.
            let declaring: Vec<&Manifest> = installed
                .iter()
                .filter(|m| m.supports_term(&entry.term))
                .collect();
            entry.collision = declaring.iter().any(|m| m.role != Role::OpenVocab)
                && narrow_candidates(&declaring).len() > 1;
        }

        // A search also uses the built-in packs, but only for words that nothing installed knows.
        for m in starter::built_in_packs() {
            let is_known = |term: &str| installed.iter().any(|m| m.supports_term(term));
            for term in m.vocab_terms().into_iter().filter(|term| !is_known(term)) {
                let names = m.aliases.keys();
                let aliases = names.filter(|a| m.resolve_alias(a) == term && !is_known(a));
                let entry = VocabEntry {
                    term: term.to_string(),
                    providers: vec![VocabProvider {
                        package_id: m.id.clone(),
                        namespace: m.namespace().to_string(),
                        role: m.role,
                        cost: m.cost,
                    }],
                    aliases: aliases.cloned().collect(),
                    collision: false,
                };
                map.entry(term.to_string()).or_insert(entry);
            }
        }

        Ok(map.into_values().collect())
    }
}

/// Something that a registry offers, and where.
type Offer<'a, T> = (&'a T, &'a PackageSource);

/// Ids that differ only in case count as the same package, because they share a folder on Windows and
/// macOS. Within one registry the exact spelling is preferred.
fn resolve_package<'a>(
    available: &'a [AvailablePackage],
    source: Option<&PackageSource>,
    id: &str,
) -> Result<Option<Offer<'a, Manifest>>, RegistryError> {
    let mut offers: Vec<Offer<'a, Manifest>> = available
        .iter()
        .filter(|p| p.manifest.id.eq_ignore_ascii_case(id))
        .map(|p| (&p.manifest, &p.source))
        .collect();
    offers.sort_by_key(|(manifest, _)| manifest.id == id);
    pick_offer(offers, source, id)
}

/// Picks one of the offers for `id`, the last one if a registry has several. Without a wanted source,
/// an official offer that differs from another one needs a decision by the user.
fn pick_offer<'a, T: PartialEq>(
    offers: Vec<Offer<'a, T>>,
    wanted: Option<&PackageSource>,
    id: &str,
) -> Result<Option<Offer<'a, T>>, RegistryError> {
    if let Some(wanted) = wanted {
        let mut offers = offers.into_iter().rev();
        return Ok(offers.find(|(_, source)| *source == wanted));
    }
    let is_official = |offer: &&Offer<'a, T>| *offer.1 == PackageSource::BuiltIn;
    let Some(official) = offers.iter().find(is_official).copied() else {
        return Ok(offers.last().copied());
    };
    for (offer, source) in &offers {
        if let PackageSource::Registry(registry) = source {
            if *offer != official.0 {
                return Err(RegistryError::RegistryConflict {
                    id: id.to_string(),
                    registry: registry.clone(),
                });
            }
        }
    }
    Ok(Some(official))
}

fn not_offered(source: Option<&PackageSource>, id: &str) -> RegistryError {
    match source {
        Some(source) => RegistryError::Registry(format!("package `{id}` not found in {source}")),
        None => RegistryError::PackageNotFound(id.to_string()),
    }
}

/// The folder of a package that is being installed. Dropping it removes the folder again if this
/// install created it and left it empty.
struct PackageDir {
    path: PathBuf,
    is_new: bool,
}

impl PackageDir {
    fn create(path: PathBuf) -> io::Result<Self> {
        let is_new = !path.exists();
        fs::create_dir_all(&path)?;
        Ok(Self { path, is_new })
    }

    fn keep(mut self) {
        self.is_new = false;
    }
}

impl Drop for PackageDir {
    fn drop(&mut self) {
        if self.is_new {
            // Both calls fail on a folder that is not empty.
            let _ = fs::remove_dir(&self.path);
            if let Some(namespace) = self.path.parent() {
                let _ = fs::remove_dir(namespace);
            }
        }
    }
}

/// Returns `true` if the newer manifest can be used without asking the user. External plugins stay as
/// the user approved them.
fn can_replace(installed: &Manifest, newer: &Manifest) -> bool {
    !installed.is_tier2() && !newer.is_tier2() && has_same_files(installed, newer)
}

/// Returns `true` if the user installed this manifest from a file or with `picgrep pack add`, and not from the registry
/// that has `offer`.
fn is_local_package(yaml: &str, offer: &Manifest) -> bool {
    let mut source = yaml.lines().filter_map(|l| l.strip_prefix(SOURCE_COMMENT));
    if let Some(source) = source.next() {
        return source == PackageSource::Local.to_string();
    }
    // Up to v0.3.6 no source was noted. Official packages are downloaded from the web, and none has the license
    // `custom`, which `pack add` sets when the user names no other.
    let Ok(installed) = Manifest::from_yaml(yaml) else {
        return false;
    };
    let mut files = installed.weights.iter().chain(&installed.assets);
    let has_own_file = files.any(|file| !store::is_http_url(&file.url));
    (has_own_file || installed.license == "custom")
        && (&installed.weights, &installed.assets) != (&offer.weights, &offer.assets)
}

/// Returns `true` if both manifests can use the same downloaded files.
fn has_same_files(a: &Manifest, b: &Manifest) -> bool {
    let weights =
        |m: &Manifest| -> Vec<String> { m.weights.iter().map(|w| w.sha256.clone()).collect() };
    let assets = |m: &Manifest| -> Vec<(String, String)> {
        let pair = |a: &WeightSource| (a.name.clone(), a.sha256.clone());
        m.assets.iter().map(pair).collect()
    };
    weights(a) == weights(b) && assets(a) == assets(b)
}

fn matches_search(m: &Manifest, query: &str, commercial_only: bool) -> bool {
    let q = query.trim().to_ascii_lowercase();
    let contains = |text: &String| text.to_ascii_lowercase().contains(&q);
    (!commercial_only || m.is_commercial_friendly())
        && (contains(&m.id)
            || contains(&m.description)
            || m.role.as_str().contains(&q)
            || m.classes.iter().any(contains)
            || m.tags.iter().any(contains)
            || m.aliases.keys().any(contains))
}

/// Compares plain versions such as `1.0.1` by number. Anything else, such as `1.0.0+custom` or
/// `2.0.0-rc.1`, is never newer or older.
fn is_newer(candidate: &str, current: &str) -> bool {
    let parts = |version: &str| -> Option<Vec<u64>> {
        let mut parts = version
            .trim()
            .split('.')
            .map(|part| part.parse().ok())
            .collect::<Option<Vec<u64>>>()?;
        while parts.last() == Some(&0) {
            parts.pop();
        }
        Some(parts)
    };
    matches!((parts(candidate), parts(current)), (Some(new), Some(old)) if new > old)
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
    fn the_built_in_registry_is_complete() {
        let manifests = starter::load_embedded_manifests();
        assert_eq!(manifests.len(), 35);
        let bundles = starter::load_embedded_bundles();
        assert_eq!(bundles.len(), 11);
    }

    /// Clients only get what is compiled in, so a pack that is missing in starter.rs would never ship.
    #[test]
    fn all_repo_registry_manifests_and_bundles_validate() {
        let registry = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../registry");
        let read = |path: &PathBuf| fs::read_to_string(path).unwrap();

        let packages = registry.join("packages");
        let mut on_disk = BTreeMap::new();
        for path in sync::find_files(&packages, 0, sync::is_manifest_file).unwrap() {
            let manifest = sync::read_manifest(&path)
                .unwrap_or_else(|e| panic!("invalid manifest {}: {e}", path.display()));
            let folder = path.parent().unwrap().strip_prefix(&packages).unwrap();
            let folder = folder.to_string_lossy().replace('\\', "/");
            assert_eq!(folder, manifest.id, "the folder must be named like the id");
            on_disk.insert(manifest.id, read(&path));
        }
        let embedded: BTreeMap<String, String> = starter::EMBEDDED_MANIFESTS
            .iter()
            .map(|(id, raw)| (id.to_string(), raw.to_string()))
            .collect();
        assert!(
            on_disk.keys().eq(embedded.keys()),
            "EMBEDDED_MANIFESTS in crates/picgrep-registry/src/starter.rs must list exactly the packs in \
             registry/packages: {:?} are on disk, {:?} are listed",
            on_disk.keys(),
            embedded.keys()
        );
        assert!(
            on_disk == embedded,
            "a pack in starter.rs includes the file of another pack"
        );

        let mut on_disk = BTreeMap::new();
        for path in sync::find_files(&registry, 0, sync::is_bundle_file).unwrap() {
            let bundle: BundleManifest = serde_yaml::from_str(&read(&path))
                .unwrap_or_else(|e| panic!("invalid bundle {}: {e}", path.display()));
            assert_eq!(
                path.file_stem().unwrap().to_str(),
                Some(bundle.name.as_str())
            );
            for id in &bundle.packages {
                assert!(
                    embedded.contains_key(id),
                    "bundle `{}` references unknown package `{id}`",
                    bundle.name
                );
            }
            on_disk.insert(bundle.name, read(&path));
        }
        let embedded: BTreeMap<String, String> = starter::EMBEDDED_BUNDLES
            .iter()
            .map(|(name, raw)| (name.to_string(), raw.to_string()))
            .collect();
        assert!(
            on_disk == embedded,
            "EMBEDDED_BUNDLES in crates/picgrep-registry/src/starter.rs must list exactly the files in registry/bundles"
        );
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
    fn vocab_follows_the_query_compiler() {
        let (_tmp, pm) = temp_pm();
        let opts = InstallOptions {
            manifest_only: true,
            ..Default::default()
        };
        for id in ["yolo/coco", "pose/movenet", "seg/segformer"] {
            pm.install(id, &opts).unwrap();
        }
        let vocab = pm.vocab().unwrap();
        let entry = |term: &str| vocab.iter().find(|v| v.term == term).unwrap();
        // The only real object detector answers a bare `person`.
        assert_eq!(entry("person").providers.len(), 3);
        assert!(!entry("person").collision);
        assert!(picgrep_dsl::compile_query("person", &pm.list_installed().unwrap()).is_ok());
    }

    #[test]
    fn versions_are_compared_by_number() {
        for (new, old) in [("1.0.1", "1.0.0"), ("1.10.0", "1.9.9"), ("2", "1.9")] {
            assert!(is_newer(new, old), "{new} > {old}");
            assert!(!is_newer(old, new), "{old} < {new}");
        }
        for (a, b) in [
            ("1.0", "1.0.0"),
            ("1.0.1", "1.0.0+custom"),
            ("2.0.0-rc.1", "1.0.0"),
            ("", "1.0.0"),
        ] {
            assert!(!is_newer(a, b) && !is_newer(b, a), "{a} {b}");
        }
    }

    #[test]
    fn packs_of_the_user_are_recognised_also_without_a_source() {
        let official = starter::embedded_manifest("yolo/coco").unwrap();
        let is_local = |change: &dyn Fn(&mut Manifest), source: &str| {
            let mut installed = official.clone();
            change(&mut installed);
            let yaml = serde_yaml::to_string(&installed).unwrap();
            is_local_package(&format!("{source}{yaml}"), &official)
        };
        let url = |url: &'static str| move |m: &mut Manifest| m.weights[0].url = url.into();
        // What v0.3.6 wrote.
        assert!(is_local(&url("file://C:\\models\\m.onnx"), ""));
        assert!(is_local(&url("/srv/models/m.onnx"), ""));
        let pack_add = |m: &mut Manifest| {
            m.license = "custom".into();
            m.weights[0].sha256 = "0".repeat(64);
        };
        assert!(is_local(&pack_add, ""));
        // An older official manifest.
        let older = |m: &mut Manifest| m.version = "1.0.0".into();
        assert!(!is_local(&older, ""));

        // What this version writes.
        let unchanged = |_: &mut Manifest| ();
        assert!(!is_local(&unchanged, ""));
        assert!(is_local(
            &unchanged,
            &format!("{SOURCE_COMMENT}{}\n", PackageSource::Local)
        ));
        let corp = PackageSource::Registry("corp".into());
        assert!(!is_local(&pack_add, &format!("{SOURCE_COMMENT}{corp}\n")));

        // A registry in a local folder can offer such files, too.
        let mut offer = official.clone();
        pack_add(&mut offer);
        url("/srv/models/m.onnx")(&mut offer);
        let yaml = serde_yaml::to_string(&offer).unwrap();
        assert!(!is_local_package(&yaml, &offer));
        assert!(!is_local_package("", &offer));

        for manifest in starter::load_embedded_manifests() {
            let yaml = serde_yaml::to_string(&manifest).unwrap();
            assert!(!is_local_package(&yaml, &official), "{}", manifest.id);
        }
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
