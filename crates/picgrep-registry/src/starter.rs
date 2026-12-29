use picgrep_core::{BundleManifest, Manifest};

/// Embedded YAML manifests for the built-in starter pack (FR-2.5).
pub const EMBEDDED_MANIFESTS: &[(&str, &str)] = &[
    (
        "core/quality",
        include_str!("../../../registry/packages/core/quality/manifest.yaml"),
    ),
    (
        "core/color",
        include_str!("../../../registry/packages/core/color/manifest.yaml"),
    ),
    (
        "yolo/coco",
        include_str!("../../../registry/packages/yolo/coco/manifest.yaml"),
    ),
    (
        "ocr/rapid",
        include_str!("../../../registry/packages/ocr/rapid/manifest.yaml"),
    ),
    (
        "clip/open",
        include_str!("../../../registry/packages/clip/open/manifest.yaml"),
    ),
];

/// Embedded bundle manifests (`@bundle/<name>`).
pub const EMBEDDED_BUNDLES: &[(&str, &str)] = &[
    (
        "starter",
        include_str!("../../../registry/bundles/starter.yaml"),
    ),
    ("qa", include_str!("../../../registry/bundles/qa.yaml")),
    (
        "ecommerce",
        include_str!("../../../registry/bundles/ecommerce.yaml"),
    ),
];

pub fn load_embedded_manifests() -> Vec<Manifest> {
    EMBEDDED_MANIFESTS
        .iter()
        .map(|(id, raw)| {
            Manifest::from_yaml(raw)
                .unwrap_or_else(|e| panic!("embedded manifest `{id}` failed validation: {e}"))
        })
        .collect()
}

pub fn load_embedded_bundles() -> Vec<BundleManifest> {
    EMBEDDED_BUNDLES
        .iter()
        .map(|(name, raw)| {
            serde_yaml::from_str(raw)
                .unwrap_or_else(|e| panic!("embedded bundle `{name}` failed parse: {e}"))
        })
        .collect()
}
