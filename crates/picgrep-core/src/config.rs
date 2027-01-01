use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::manifest::{Manifest, Role};
use crate::names::{stays_inside_packages_dir, validate_package_id};

const OFFICIAL_REGISTRY_NAME: &str = "official";
const OFFICIAL_REGISTRY_URL: &str = "https://github.com/sunmodza/picgrep";
/// The address written by releases up to v0.3.6. Nobody owns that GitHub account.
const OLD_OFFICIAL_REGISTRY_URL: &str = "https://github.com/picgrep/registry";

/// Returns `true` if `PICGREP_OFFLINE` forbids network access. Unset, empty, `0` and `false` mean
/// online. Check it right before every download, git clone or update request.
pub fn offline_mode() -> bool {
    means_offline(std::env::var_os("PICGREP_OFFLINE").as_deref())
}

fn means_offline(value: Option<&OsStr>) -> bool {
    value.is_some_and(|value| {
        let value = value.to_string_lossy();
        let value = value.trim();
        !(value.is_empty() || value == "0" || value.eq_ignore_ascii_case("false"))
    })
}

/// Local directory layout under `~/.picgrep/` (overridable via `PICGREP_HOME`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PicgrepPaths {
    pub root: PathBuf,
}

impl PicgrepPaths {
    /// Resolves the default `picgrep` home directory (`$PICGREP_HOME` or `~/.picgrep`).
    pub fn resolve_default() -> Result<Self, CoreError> {
        if let Ok(custom) = std::env::var("PICGREP_HOME") {
            if !custom.trim().is_empty() {
                return Ok(Self::from_root(custom));
            }
        }
        let home = dirs::home_dir().ok_or_else(|| {
            CoreError::Config("could not determine user home directory; set PICGREP_HOME".into())
        })?;
        Ok(Self::from_root(home.join(".picgrep")))
    }

    pub fn from_root(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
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

    /// Content-addressed path for a verified weight file by its SHA-256 hex digest.
    pub fn weight_file(&self, sha256: &str) -> PathBuf {
        self.weights_dir().join(format!("{sha256}.onnx"))
    }

    /// Directory where an installed package's manifest (and optional Tier-2 venv) lives.
    /// An id that would lead out of `packages/` gives a path inside it that no package uses.
    /// Before writing or deleting, use [`Self::checked_package_dir`] to get an error instead.
    pub fn package_dir(&self, package_id: &str) -> PathBuf {
        self.removable_package_dir(package_id)
            .unwrap_or_else(|_| self.packages_dir().join(".invalid-id"))
    }

    /// Like [`Self::package_dir`], but refuses every id that [`validate_package_id`] refuses.
    pub fn checked_package_dir(&self, package_id: &str) -> Result<PathBuf, CoreError> {
        validate_package_id(package_id)?;
        Ok(self.package_dir(package_id))
    }

    /// Directory of a package to remove. Also accepts ids that only releases up to v0.3.6 allowed
    /// (`my/Hard Hat`, `my/a/b`), as long as the directory lies inside `packages/` on this platform.
    pub fn removable_package_dir(&self, package_id: &str) -> Result<PathBuf, CoreError> {
        if !stays_inside_packages_dir(package_id) {
            validate_package_id(package_id)?;
        }
        let mut dir = self.packages_dir();
        dir.extend(package_id.split('/'));
        Ok(dir)
    }

    /// Ensures the `~/.picgrep/` directory hierarchy exists on disk.
    pub fn ensure_dirs(&self) -> Result<(), CoreError> {
        fs::create_dir_all(&self.root)?;
        fs::create_dir_all(self.registry_dir())?;
        fs::create_dir_all(self.packages_dir())?;
        fs::create_dir_all(self.weights_dir())?;
        Ok(())
    }
}

/// Hardware execution provider preference.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionProviderPref {
    #[default]
    Auto,
    Cuda,
    // Only aliases, so that a saved config.toml can still be read by v0.3.6.
    #[serde(alias = "coreml")]
    CoreMl,
    #[serde(alias = "directml")]
    DirectMl,
    Cpu,
}

impl ExecutionProviderPref {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cuda => "cuda",
            Self::CoreMl => "coreml",
            Self::DirectMl => "directml",
            Self::Cpu => "cpu",
        }
    }
}

/// Configured pointer registry entry (central or private).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegistrySource {
    pub name: String,
    pub url: String,
}

/// User configuration stored at `~/.picgrep/config.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PicgrepConfig {
    #[serde(default)]
    pub execution_provider: ExecutionProviderPref,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    /// Installed package that answers `text:` queries when several OCR packs are installed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_ocr: Option<String>,
    /// Installed package that answers open-vocabulary prompts when several such packs are installed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_open_vocab: Option<String>,
    #[serde(default = "default_registries")]
    pub registries: Vec<RegistrySource>,
    /// Map of trusted Tier-2 plugin `package_id` -> `<version>#<PluginSpec::trust_digest>`.
    #[serde(default)]
    pub trusted_plugins: BTreeMap<String, String>,
}

fn default_batch_size() -> usize {
    16
}

/// The registries listed when `config.toml` does not set any. Official packs are built in.
pub fn default_registries() -> Vec<RegistrySource> {
    vec![RegistrySource {
        name: OFFICIAL_REGISTRY_NAME.into(),
        url: OFFICIAL_REGISTRY_URL.into(),
    }]
}

impl Default for PicgrepConfig {
    fn default() -> Self {
        Self {
            execution_provider: ExecutionProviderPref::Auto,
            batch_size: default_batch_size(),
            preferred_ocr: None,
            preferred_open_vocab: None,
            registries: default_registries(),
            trusted_plugins: BTreeMap::new(),
        }
    }
}

impl PicgrepConfig {
    /// Loads `config.toml`, returning `Default::default()` if the file does not exist yet.
    pub fn load(path: &Path) -> Result<Self, CoreError> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)?;
        let mut cfg: Self = toml::from_str(&raw)?;
        for registry in &mut cfg.registries {
            if registry.name == OFFICIAL_REGISTRY_NAME && registry.url == OLD_OFFICIAL_REGISTRY_URL
            {
                registry.url = OFFICIAL_REGISTRY_URL.into();
            }
        }
        Ok(cfg)
    }

    /// Saves `config.toml` atomically-ish via write.
    pub fn save(&self, path: &Path) -> Result<(), CoreError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let rendered = toml::to_string_pretty(self)?;
        fs::write(path, rendered)?;
        Ok(())
    }

    /// The package set in `config.toml` for `role` (OCR and open-vocabulary only), if any.
    pub fn preferred_package(&self, role: Role) -> Option<&str> {
        let preferred = match role {
            Role::Ocr => &self.preferred_ocr,
            Role::OpenVocab => &self.preferred_open_vocab,
            Role::Detector | Role::Classifier | Role::Enricher => &None,
        };
        preferred
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
    }

    /// Returns `true` if the user approved exactly this version and this command or endpoint.
    /// The digest does not cover the files that a command runs.
    pub fn is_trusted(&self, manifest: &Manifest) -> bool {
        match trust_value(manifest) {
            Some(value) => self.trusted_plugins.get(&manifest.id) == Some(&value),
            None => false,
        }
    }

    /// Records the user's approval of this version and its command or endpoint.
    /// Fails for a package that runs no external code.
    pub fn trust(&mut self, manifest: &Manifest) -> Result<(), CoreError> {
        let value = trust_value(manifest).ok_or_else(|| {
            CoreError::Config(format!(
                "package `{}` runs no external code, so there is nothing to trust",
                manifest.id
            ))
        })?;
        self.trusted_plugins.insert(manifest.id.clone(), value);
        Ok(())
    }

    /// Withdraws the approval of a package. Returns `false` if there was none.
    pub fn untrust(&mut self, package_id: &str) -> bool {
        self.trusted_plugins.remove(package_id).is_some()
    }

    /// Compares the version only. Use [`Self::is_trusted`], which also covers the command.
    pub fn is_plugin_trusted(&self, package_id: &str, version: &str) -> bool {
        self.trusted_plugins.get(package_id).map(String::as_str) == Some(version)
    }

    /// Records the version only, which [`Self::is_trusted`] does not accept. Use [`Self::trust`].
    pub fn trust_plugin(&mut self, package_id: impl Into<String>, version: impl Into<String>) {
        self.trusted_plugins
            .insert(package_id.into(), version.into());
    }
}

fn trust_value(manifest: &Manifest) -> Option<String> {
    let plugin = manifest.plugin.as_ref()?;
    Some(format!("{}#{}", manifest.version, plugin.trust_digest()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plugin_manifest(command: &str) -> Manifest {
        Manifest::from_yaml(&format!(
            r#"
id: demo/plug
version: 1.0.0
license: MIT
role: detector
cost: high
runner: plugin/stdio
plugin:
  transport: stdio
  command: [python, {command}]
"#
        ))
        .unwrap()
    }

    fn load_str(toml: &str) -> PicgrepConfig {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("config.toml");
        fs::write(&path, toml).unwrap();
        PicgrepConfig::load(&path).unwrap()
    }

    #[test]
    fn offline_values() {
        for online in ["", " ", "0", "false", "FALSE", " False "] {
            assert!(!means_offline(Some(OsStr::new(online))), "{online:?}");
        }
        for offline in ["1", "true", "yes", "no"] {
            assert!(means_offline(Some(OsStr::new(offline))), "{offline:?}");
        }
        assert!(!means_offline(None));
    }

    #[test]
    fn trust_covers_the_command() {
        let good = plugin_manifest("good.py");
        let evil = plugin_manifest("evil.py");
        let mut cfg = PicgrepConfig::default();
        assert!(!cfg.is_trusted(&good));

        cfg.trust(&good).unwrap();
        assert!(cfg.is_trusted(&good));
        assert!(!cfg.is_trusted(&evil));
        let mut newer = good.clone();
        newer.version = "1.0.1".into();
        assert!(!cfg.is_trusted(&newer));

        assert!(cfg.untrust("demo/plug"));
        assert!(!cfg.is_trusted(&good));
        assert!(!cfg.untrust("demo/plug"));
    }

    #[test]
    fn a_version_only_approval_must_be_given_again() {
        let good = plugin_manifest("good.py");
        let mut cfg = PicgrepConfig::default();
        cfg.trust_plugin("demo/plug", "1.0.0");
        assert!(!cfg.is_trusted(&good));
        cfg.trust(&good).unwrap();
        assert!(cfg.is_trusted(&good));
    }

    #[test]
    fn only_packages_with_external_code_can_be_trusted() {
        let mut manifest = plugin_manifest("good.py");
        manifest.plugin = None;
        let mut cfg = PicgrepConfig::default();
        assert!(cfg.trust(&manifest).is_err());
        assert!(!cfg.is_trusted(&manifest));
        assert!(cfg.trusted_plugins.is_empty());
    }

    #[test]
    fn execution_provider_names() {
        for provider in [
            ExecutionProviderPref::Auto,
            ExecutionProviderPref::Cuda,
            ExecutionProviderPref::CoreMl,
            ExecutionProviderPref::DirectMl,
            ExecutionProviderPref::Cpu,
        ] {
            let cfg = load_str(&format!("execution_provider = \"{}\"", provider.as_str()));
            assert_eq!(cfg.execution_provider, provider);
        }
        let old = [
            ("core_ml", ExecutionProviderPref::CoreMl),
            ("direct_ml", ExecutionProviderPref::DirectMl),
        ];
        for (name, provider) in old {
            let cfg = load_str(&format!("execution_provider = \"{name}\""));
            assert_eq!(cfg.execution_provider, provider);
            // v0.3.6 can only read this spelling.
            assert!(toml::to_string(&cfg).unwrap().contains(name));
        }
    }

    #[test]
    fn default_registry_is_kept_and_the_old_address_is_replaced() {
        assert_eq!(load_str(""), PicgrepConfig::default());
        let cfg = load_str("execution_provider = \"cpu\"");
        assert_eq!(cfg.registries, default_registries());
        for registry in default_registries() {
            assert!(registry.url.starts_with(env!("CARGO_PKG_REPOSITORY")));
        }
        assert!(!env!("CARGO_PKG_REPOSITORY").is_empty());
        assert!(load_str("registries = []").registries.is_empty());

        let cfg = load_str(
            r#"
[[registries]]
name = "official"
url = "https://github.com/picgrep/registry"
[[registries]]
name = "mirror"
url = "https://github.com/picgrep/registry"
"#,
        );
        assert_eq!(cfg.registries[0], default_registries()[0]);
        assert_eq!(cfg.registries[1].url, OLD_OFFICIAL_REGISTRY_URL);
    }

    #[test]
    fn preferred_packages_are_optional() {
        let cfg = PicgrepConfig::default();
        assert_eq!(cfg.preferred_package(Role::Ocr), None);
        assert!(!toml::to_string(&cfg).unwrap().contains("preferred"));

        let cfg = load_str("preferred_ocr = \"ocr/server\"\npreferred_open_vocab = \" \"");
        assert_eq!(cfg.preferred_package(Role::Ocr), Some("ocr/server"));
        assert_eq!(cfg.preferred_package(Role::OpenVocab), None);
        assert_eq!(cfg.preferred_package(Role::Detector), None);
        assert_eq!(load_str(&toml::to_string(&cfg).unwrap()), cfg);
    }

    #[test]
    fn package_directories_stay_inside_packages() {
        let paths = PicgrepPaths::from_root("home");
        let packages = paths.packages_dir();
        for id in [
            "../..",
            "../../victim",
            "a/..",
            "a/../../x",
            "x/.",
            "a\\..\\..\\b",
            "/a/b",
            "a//b",
            "",
            "a",
        ] {
            assert!(paths.checked_package_dir(id).is_err(), "{id:?}");
            assert!(paths.removable_package_dir(id).is_err(), "{id:?}");
            assert_eq!(
                paths.package_dir(id),
                packages.join(".invalid-id"),
                "{id:?}"
            );
        }
        // Accepted by v0.3.6: no longer valid, but still removable.
        for id in ["my/Hard Hat", "my/a/b", "x/หมวก"] {
            assert!(paths.checked_package_dir(id).is_err(), "{id:?}");
            let dir = paths.removable_package_dir(id).unwrap();
            assert!(dir.starts_with(&packages));
            assert_eq!(paths.package_dir(id), dir);
        }
        // Special on Windows, ordinary folders elsewhere.
        for id in ["my/aux", "my/v1:2", "C:/x/y", "a/..."] {
            assert!(paths.checked_package_dir(id).is_err(), "{id:?}");
            let removable = paths.removable_package_dir(id);
            assert_eq!(removable.is_ok(), cfg!(unix), "{id:?}");
            assert!(paths.package_dir(id).starts_with(&packages), "{id:?}");
        }
        let dir = paths.checked_package_dir("yolo/coco").unwrap();
        assert_eq!(dir, packages.join("yolo").join("coco"));
    }

    #[test]
    fn config_toml_roundtrip_and_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = PicgrepPaths::from_root(tmp.path());
        paths.ensure_dirs().unwrap();
        assert!(paths.registry_dir().is_dir());
        assert!(paths.packages_dir().is_dir());
        assert!(paths.weights_dir().is_dir());

        let mut cfg = PicgrepConfig {
            execution_provider: ExecutionProviderPref::Cpu,
            batch_size: 32,
            ..Default::default()
        };
        cfg.trust_plugin("custom/dino", "0.2.0");
        cfg.save(&paths.config_file()).unwrap();

        let loaded = PicgrepConfig::load(&paths.config_file()).unwrap();
        assert_eq!(loaded, cfg);
        assert!(loaded.is_plugin_trusted("custom/dino", "0.2.0"));
        assert!(!loaded.is_plugin_trusted("custom/dino", "0.3.0"));
    }

    #[test]
    fn weight_and_package_paths() {
        let paths = PicgrepPaths::from_root("/tmp/.picgrep");
        assert_eq!(
            paths.weight_file("deadbeef"),
            PathBuf::from("/tmp/.picgrep/weights/deadbeef.onnx")
        );
        assert_eq!(
            paths.package_dir("yolo/coco"),
            PathBuf::from("/tmp/.picgrep/packages/yolo/coco")
        );
    }
}
