use std::path::PathBuf;

use picgrep_cache::CacheError;
use picgrep_core::CoreError;
use picgrep_dsl::DslError;
use picgrep_registry::RegistryError;
use picgrep_runners::RunnerError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("core error: {0}")]
    Core(#[from] CoreError),
    #[error("{0}")]
    Dsl(#[from] DslError),
    #[error("cache error: {0}")]
    Cache(#[from] CacheError),
    #[error("registry error: {0}")]
    Registry(#[from] RegistryError),
    #[error("runner error: {0}")]
    Runner(#[from] RunnerError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid exclude pattern `{pattern}`: {reason}")]
    InvalidExclude { pattern: String, reason: String },
    /// An installed package is broken. Only queries that need it fail.
    #[error("package `{package_id}` cannot be used: {reason}; a newer picgrep may support it, or remove it with `picgrep remove {package_id}`")]
    UnusablePackage { package_id: String, reason: String },
    /// The package was installed with `--manifest-only`, or somebody deleted the file.
    #[error("model file `{}` of package `{package_id}` is missing; get it with `picgrep install {package_id}`, or add a pack of your own again with `picgrep pack add` or from its manifest.yaml", path.display())]
    MissingModelFile { package_id: String, path: PathBuf },
    /// A bug in picgrep or in a library. Matches may have been reported before it.
    #[error("the search for image files stopped early, so results are missing: {0}")]
    WalkFailed(String),
    /// The caller set [`SearchOptions::cancel`](crate::SearchOptions::cancel).
    #[error("the search was cancelled")]
    Cancelled,
    #[error("contact sheet error: {0}")]
    ContactSheet(String),
}
