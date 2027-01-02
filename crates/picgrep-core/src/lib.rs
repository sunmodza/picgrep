//! Core data contracts, normalized bounding-box geometry, manifest types, and paths for `picgrep`.

pub mod config;
pub mod error;
pub mod geometry;
pub mod inference;
pub mod manifest;
pub mod names;
pub mod printable;

pub use config::{
    offline_mode, ExecutionProviderPref, PicgrepConfig, PicgrepPaths, RegistrySource,
};
pub use error::CoreError;
pub use geometry::{BoundingBox, FrameAnchor, SpatialRelation};
pub use inference::{Detection, InferenceOutput, OcrSpan, SceneTag};
pub use manifest::{
    BundleManifest, ColorOrder, CostTier, InputScale, LetterboxAlign, Manifest, PluginSpec,
    PluginTransport, PreprocessSpec, Role, WeightSource, PIPELINE_REV,
};
pub use names::{validate_file_name, validate_name_segment, validate_package_id};
pub use printable::{one_line, without_controls};
