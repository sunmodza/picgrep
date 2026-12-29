//! Model package manager, pointer registry, manifest validation, and SHA-256 weight storage.

pub use picgrep_core::{CostTier, PicgrepPaths, Role};

/// Names of built-in starter packages shipped with `picgrep`.
pub const STARTER_PACKAGES: &[&str] = &[
    "core/quality",
    "core/color",
    "yolo/coco",
    "ocr/rapid",
    "clip/open",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starter_pack_contains_five_packages() {
        assert_eq!(STARTER_PACKAGES.len(), 5);
    }
}
