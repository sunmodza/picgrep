use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::CoreError;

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
    pub fn package_dir(&self, package_id: &str) -> PathBuf {
        let mut dir = self.packages_dir();
        for segment in package_id.split('/') {
            dir.push(segment);
        }
        dir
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
    CoreMl,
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
    #[serde(default)]
    pub registries: Vec<RegistrySource>,
    /// Map of trusted Tier-2 plugin `package_id` -> approved `version`.
    #[serde(default)]
    pub trusted_plugins: BTreeMap<String, String>,
}

fn default_batch_size() -> usize {
    16
}

impl Default for PicgrepConfig {
    fn default() -> Self {
        Self {
            execution_provider: ExecutionProviderPref::Auto,
            batch_size: default_batch_size(),
            registries: vec![RegistrySource {
                name: "official".into(),
                url: "https://github.com/picgrep/registry".into(),
            }],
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
        let cfg: Self = toml::from_str(&raw)?;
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

    pub fn is_plugin_trusted(&self, package_id: &str, version: &str) -> bool {
        self.trusted_plugins.get(package_id).map(String::as_str) == Some(version)
    }

    pub fn trust_plugin(&mut self, package_id: impl Into<String>, version: impl Into<String>) {
        self.trusted_plugins
            .insert(package_id.into(), version.into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
