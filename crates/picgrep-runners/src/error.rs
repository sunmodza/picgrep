use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum RunnerError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to decode image `{path}`: {reason}")]
    ImageDecode { path: PathBuf, reason: String },
    #[error("image resize error: {0}")]
    Resize(String),
    #[error("ONNX runtime error: {0}")]
    Onnx(String),
    #[error("missing model weight `{0}` — run `picgrep install` to fetch weights")]
    MissingWeight(PathBuf),
    #[error("unsupported runner `{0}`")]
    UnsupportedRunner(String),
    #[error("Tier-2 plugin `{package_id}@{version}` requires explicit trust confirmation before executing external code ({detail})")]
    UntrustedPlugin {
        package_id: String,
        version: String,
        detail: String,
    },
    #[error("plugin RPC error: {0}")]
    PluginRpc(String),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}
