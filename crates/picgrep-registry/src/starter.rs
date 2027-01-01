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
    // Transformer object detectors (DETR / RT-DETR v2 / RF-DETR)
    (
        "detr/rtdetr-v2",
        include_str!("../../../registry/packages/detr/rtdetr-v2/manifest.yaml"),
    ),
    (
        "detr/rfdetr",
        include_str!("../../../registry/packages/detr/rfdetr/manifest.yaml"),
    ),
    // Segmentation & MediaPipe masks
    (
        "seg/segformer",
        include_str!("../../../registry/packages/seg/segformer/manifest.yaml"),
    ),
    (
        "seg/mediapipe-selfie",
        include_str!("../../../registry/packages/seg/mediapipe-selfie/manifest.yaml"),
    ),
    // Human pose & keypoints (MoveNet Lightning & YOLO26-Pose)
    (
        "pose/movenet",
        include_str!("../../../registry/packages/pose/movenet/manifest.yaml"),
    ),
    (
        "pose/yolo",
        include_str!("../../../registry/packages/pose/yolo/manifest.yaml"),
    ),
    // Multilingual SigLIP 2, DINOv2 / ArcFace embeddings, Facial Emotion enricher, Depth & IQA, Multi-Label Tagger
    (
        "clip/siglip2",
        include_str!("../../../registry/packages/clip/siglip2/manifest.yaml"),
    ),
    (
        "embed/dinov2",
        include_str!("../../../registry/packages/embed/dinov2/manifest.yaml"),
    ),
    (
        "face/arcface",
        include_str!("../../../registry/packages/face/arcface/manifest.yaml"),
    ),
    (
        "face/emotion",
        include_str!("../../../registry/packages/face/emotion/manifest.yaml"),
    ),
    (
        "depth/anything-v2",
        include_str!("../../../registry/packages/depth/anything-v2/manifest.yaml"),
    ),
    (
        "score/image-quality",
        include_str!("../../../registry/packages/score/image-quality/manifest.yaml"),
    ),
    (
        "tags/wd14",
        include_str!("../../../registry/packages/tags/wd14/manifest.yaml"),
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
    (
        "portraits",
        include_str!("../../../registry/bundles/portraits.yaml"),
    ),
    (
        "multilingual",
        include_str!("../../../registry/bundles/multilingual.yaml"),
    ),
    (
        "vision-pro",
        include_str!("../../../registry/bundles/vision-pro.yaml"),
    ),
];

/// The ids of [`built_in_packs`].
pub const BUILT_IN_PACKS: [&str; 2] = ["core/quality", "core/color"];

pub fn load_embedded_manifests() -> Vec<Manifest> {
    EMBEDDED_MANIFESTS
        .iter()
        .map(|(id, raw)| {
            Manifest::from_yaml(raw)
                .unwrap_or_else(|e| panic!("embedded manifest `{id}` failed validation: {e}"))
        })
        .collect()
}

/// Parses only this one, because `list_installed` asks for every installed package.
pub(crate) fn embedded_manifest(package_id: &str) -> Option<Manifest> {
    let (id, raw) = EMBEDDED_MANIFESTS
        .iter()
        .find(|(id, _)| *id == package_id)?;
    Some(
        Manifest::from_yaml(raw)
            .unwrap_or_else(|e| panic!("embedded manifest `{id}` failed validation: {e}")),
    )
}

/// The packs without model files: `core/quality` and `core/color`. A search uses them for words that no installed
/// pack knows, so they work in every home and offline.
pub fn built_in_packs() -> Vec<Manifest> {
    BUILT_IN_PACKS
        .iter()
        .filter_map(|id| embedded_manifest(id))
        .collect()
}

pub(crate) fn has_embedded_bundle(bundle_name: &str) -> bool {
    EMBEDDED_BUNDLES
        .iter()
        .any(|(name, _)| *name == bundle_name)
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
