use picgrep_core::{BundleManifest, Manifest};

/// Embedded YAML manifests for the built-in starter & community pack registry (FR-2.5).
pub const EMBEDDED_MANIFESTS: &[(&str, &str)] = &[
    // Built-in zero-dependency heuristics
    (
        "core/quality",
        include_str!("../../../registry/packages/core/quality/manifest.yaml"),
    ),
    (
        "core/color",
        include_str!("../../../registry/packages/core/color/manifest.yaml"),
    ),
    // General-purpose COCO detectors (Megvii YOLOX family: Nano -> L)
    (
        "yolo/coco-nano",
        include_str!("../../../registry/packages/yolo/coco-nano/manifest.yaml"),
    ),
    (
        "yolo/coco-tiny",
        include_str!("../../../registry/packages/yolo/coco-tiny/manifest.yaml"),
    ),
    (
        "yolo/coco",
        include_str!("../../../registry/packages/yolo/coco/manifest.yaml"),
    ),
    (
        "yolo/coco-m",
        include_str!("../../../registry/packages/yolo/coco-m/manifest.yaml"),
    ),
    (
        "yolo/coco-l",
        include_str!("../../../registry/packages/yolo/coco-l/manifest.yaml"),
    ),
    // Domain-specific detectors
    (
        "face/yolo",
        include_str!("../../../registry/packages/face/yolo/manifest.yaml"),
    ),
    (
        "plate/anpr",
        include_str!("../../../registry/packages/plate/anpr/manifest.yaml"),
    ),
    (
        "doc/layout",
        include_str!("../../../registry/packages/doc/layout/manifest.yaml"),
    ),
    (
        "safety/fire-smoke",
        include_str!("../../../registry/packages/safety/fire-smoke/manifest.yaml"),
    ),
    // OCR engines (RapidOCR PP-OCRv4 & English Mobile & Server)
    (
        "ocr/english",
        include_str!("../../../registry/packages/ocr/english/manifest.yaml"),
    ),
    (
        "ocr/rapid",
        include_str!("../../../registry/packages/ocr/rapid/manifest.yaml"),
    ),
    (
        "ocr/server",
        include_str!("../../../registry/packages/ocr/server/manifest.yaml"),
    ),
    // Content moderation & media forensics classifiers
    (
        "safety/nsfw",
        include_str!("../../../registry/packages/safety/nsfw/manifest.yaml"),
    ),
    (
        "forensics/ai-detect",
        include_str!("../../../registry/packages/forensics/ai-detect/manifest.yaml"),
    ),
    (
        "forensics/deepfake",
        include_str!("../../../registry/packages/forensics/deepfake/manifest.yaml"),
    ),
    // Open-vocab CLIP & Tier-2 VLM / Grounding plugins
    (
        "clip/open",
        include_str!("../../../registry/packages/clip/open/manifest.yaml"),
    ),
    (
        "vllm/qwen25-vl",
        include_str!("../../../registry/packages/vllm/qwen25-vl/manifest.yaml"),
    ),
    (
        "vllm/gemma3-vision",
        include_str!("../../../registry/packages/vllm/gemma3-vision/manifest.yaml"),
    ),
    (
        "ollama/vision",
        include_str!("../../../registry/packages/ollama/vision/manifest.yaml"),
    ),
    (
        "grounding/dino",
        include_str!("../../../registry/packages/grounding/dino/manifest.yaml"),
    ),
];

/// Embedded bundle manifests (`@bundle/<name>`).
pub const EMBEDDED_BUNDLES: &[(&str, &str)] = &[
    (
        "starter",
        include_str!("../../../registry/bundles/starter.yaml"),
    ),
    ("lite", include_str!("../../../registry/bundles/lite.yaml")),
    ("qa", include_str!("../../../registry/bundles/qa.yaml")),
    (
        "ecommerce",
        include_str!("../../../registry/bundles/ecommerce.yaml"),
    ),
    ("cctv", include_str!("../../../registry/bundles/cctv.yaml")),
    (
        "moderation",
        include_str!("../../../registry/bundles/moderation.yaml"),
    ),
    ("docs", include_str!("../../../registry/bundles/docs.yaml")),
    ("pro", include_str!("../../../registry/bundles/pro.yaml")),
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
