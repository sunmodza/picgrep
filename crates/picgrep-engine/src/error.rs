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
    #[error("contact sheet error: {0}")]
    ContactSheet(String),
}
