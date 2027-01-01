//! Permanent pre-flight & live ONNX compatibility validator for picgrep model packs.
//!
//! Runs automatically during `picgrep pack add` (and on demand via `picgrep pack validate`)
//! so incompatible ONNX operators (e.g. `ConvInteger(10)`), unsupported input tensor dtypes
//! (e.g. `float16`), missing companion files, or mismatched class/dictionary sizes are
//! reported immediately instead of failing silently later. A panic inside a runner is not caught.

use std::path::PathBuf;

use ort::value::TensorElementType;
use picgrep_core::{BoundingBox, Detection, InputScale, Manifest, PicgrepConfig, PicgrepPaths};
use serde::Serialize;

use crate::build_runner;
use crate::decode::DecodedImage;
use crate::onnx::{load_onnx_session, CtcDictionary};
use crate::onnx_extra::squeeze_trailing_ones;

/// Summary of an ONNX input or output tensor signature.
#[derive(Debug, Clone, Serialize)]
pub struct TensorSignature {
    pub weight: String,
    pub name: String,
    pub dtype: String,
    pub shape: Vec<i64>,
}

/// Complete compatibility & live dry-run validation report for a single pack.
#[derive(Debug, Clone, Serialize)]
pub struct PackValidationReport {
    pub package_id: String,
    pub runner: String,
    pub license: String,
    pub commercial_safe: bool,
    pub supported: bool,
    pub dry_run_ms: Option<f64>,
    pub inputs: Vec<TensorSignature>,
    pub outputs: Vec<TensorSignature>,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    /// Things worth checking when a pack is first added. Nothing is wrong, so they are not warnings.
    pub notes: Vec<String>,
}

/// Supported Tier-1 ONNX runner identifiers.
pub const SUPPORTED_ONNX_RUNNERS: &[&str] = &[
    "onnx-yolo",
    "onnx-detr",
    "onnx-classifier",
    "onnx-enricher",
    "onnx-ocr",
    "onnx-clip",
    "onnx-siglip",
    "onnx-seg",
    "onnx-pose",
    "onnx-embed",
    "onnx-score",
];

/// Size of the alphabet built into the `onnx-ocr` runner plus the CTC blank. That runner falls back to
/// it when a pack has no readable dictionary.
const BUILTIN_OCR_VOCAB: usize = 72;

/// Not square, so that a runner mixing up width and height has a chance to show it.
fn synthetic_test_image() -> DecodedImage {
    let w = 320u32;
    let h = 240u32;
    let mut rgb = vec![240u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 3) as usize;
            let in_box = (64..192).contains(&x) && (48..208).contains(&y);
            if in_box {
                rgb[idx] = ((x * 255) / w) as u8;
                rgb[idx + 1] = ((y * 255) / h) as u8;
                rgb[idx + 2] = 120;
            } else {
                rgb[idx] = 230;
                rgb[idx + 1] = 235;
                rgb[idx + 2] = 242;
            }
        }
    }
    DecodedImage {
        path: PathBuf::from("synthetic_validate.png"),
        width: w,
        height: h,
        rgb,
    }
}

/// Companion files an open-vocabulary runner needs next to its two encoders.
fn missing_open_vocab_parts(manifest: &Manifest, paths: &PicgrepPaths) -> Vec<String> {
    let mut missing = Vec::new();
    if manifest.weights.len() < 2 {
        missing.push("a text model as second weight".to_string());
    }
    let tokenizer_files = if manifest.runner.trim() == "onnx-clip" {
        vec!["vocab.json", "merges.txt"]
    } else {
        vec![manifest
            .preprocess
            .tokenizer_file
            .as_deref()
            .unwrap_or("tokenizer.json")]
    };
    let dir = paths.package_dir(&manifest.id);
    for name in tokenizer_files {
        if !dir.join(name).is_file() {
            missing.push(format!("tokenizer file `{name}` in `{}`", dir.display()));
        }
    }
    missing
}

/// Checks the dictionary of an `onnx-ocr` recogniser against the vocabulary size of its output.
/// Without a readable dictionary the runner uses its built-in alphabet, which has to fit exactly.
fn check_ocr_dictionary(
    manifest: &Manifest,
    paths: &PicgrepPaths,
    weight_name: &str,
    model_vocab: usize,
    errors: &mut Vec<String>,
    warnings: &mut Vec<String>,
) {
    let declared = manifest.preprocess.dict_file.as_deref();
    let loaded = declared.and_then(|name| {
        let raw = std::fs::read_to_string(paths.package_dir(&manifest.id).join(name)).ok()?;
        Some((name, raw))
    });
    if let Some((dict_name, raw)) = loaded {
        let dict = CtcDictionary::from_ppocr_keys_text(&raw, manifest.preprocess.use_space_char);
        if dict.len() != model_vocab {
            warnings.push(format!(
                "OCR dictionary `{dict_name}` has {} entries (incl. blank/space) while `{weight_name}` outputs vocab size {model_vocab}.",
                dict.len()
            ));
        }
    } else if model_vocab != BUILTIN_OCR_VOCAB {
        let why = match declared {
            Some(name) => format!("its dictionary `{name}` cannot be read"),
            None => "the manifest sets no `preprocess.dict_file`".to_string(),
        };
        errors.push(format!(
            "OCR model `{weight_name}` outputs vocab size {model_vocab}, but {why} and the built-in alphabet has {BUILTIN_OCR_VOCAB} entries. Write a manifest.yaml that lists the dictionary under `assets` and in `preprocess.dict_file`, then run `picgrep install ./manifest.yaml`."
        ));
    }
}

/// True for an `onnx-score` output that is one number per image.
fn is_single_score(shape: &[i64]) -> bool {
    match shape {
        [] => false,
        [only] => *only == 1,
        [_, rest @ ..] => rest.iter().all(|&d| d == 1),
    }
}

fn describe_ort_error(err: &str) -> String {
    if err.contains("ConvInteger") {
        format!(
            "{err} — HINT: ONNX Runtime CPU does not support ConvInteger(10); use `onnx/model_quantized.onnx` or FP32 `onnx/model.onnx` instead of `model_int8.onnx`."
        )
    } else if err.contains("Float16") || err.contains("float16") {
        format!(
            "{err} — HINT: picgrep runners expect float32 (or uint8 for MoveNet) image tensors; use FP32 or dynamic UINT8 `model_quantized.onnx` instead of FP16."
        )
    } else {
        err.to_string()
    }
}

/// Validates a pack manifest, loads every declared ONNX weight on the local runtime,
/// checks input/output tensor compatibility with the declared runner, and runs a live
/// synthetic dry-run forward pass to guarantee the pack actually works.
pub fn validate_pack_live(
    manifest: &Manifest,
    paths: &PicgrepPaths,
    config: &PicgrepConfig,
) -> PackValidationReport {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let mut notes = Vec::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();

    let runner_name = manifest.runner.trim().to_string();
    let commercial_safe = manifest.is_commercial_friendly();

    if !commercial_safe {
        warnings.push(format!(
            "Non-commercial or copyleft license (`{}`); excluded when running with `--commercial-only`.",
            manifest.license
        ));
    }

    if let Err(e) = manifest.validate() {
        errors.push(format!("Manifest schema error: {e}"));
    }

    // Tier-2 external plugin: no local ONNX weights to load, verify plugin block exists.
    if runner_name.starts_with("plugin/") {
        if manifest.plugin.is_none() {
            errors.push("Tier-2 plugin runner requires a `plugin:` block in manifest.yaml.".into());
        } else {
            warnings.push(
                "Tier-2 external plugin: requires explicit `picgrep trust` before live execution, and the plugin program or server itself, which picgrep does not include."
                    .into(),
            );
        }
        return PackValidationReport {
            package_id: manifest.id.clone(),
            runner: runner_name,
            license: manifest.license.clone(),
            commercial_safe,
            supported: errors.is_empty(),
            dry_run_ms: None,
            inputs,
            outputs,
            errors,
            warnings,
            notes,
        };
    }

    // Built-in zero-ML runner
    if runner_name.starts_with("builtin/") {
        let t0 = std::time::Instant::now();
        let img = synthetic_test_image();
        match build_runner(manifest, paths, config) {
            Ok(runner) => match runner.infer_batch(&[&img], 0.15, &[]) {
                Ok(_) => {}
                Err(e) => errors.push(format!("Built-in dry-run failed: {e}")),
            },
            Err(e) => errors.push(format!("Failed to initialize built-in runner: {e}")),
        }
        return PackValidationReport {
            package_id: manifest.id.clone(),
            runner: runner_name,
            license: manifest.license.clone(),
            commercial_safe,
            supported: errors.is_empty(),
            dry_run_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
            inputs,
            outputs,
            errors,
            warnings,
            notes,
        };
    }

    // Tier-1 ONNX runner: verify runner name is supported
    if !SUPPORTED_ONNX_RUNNERS.contains(&runner_name.as_str()) {
        errors.push(format!(
            "Unsupported runner `{runner_name}`. Supported native ONNX runners: {}",
            SUPPORTED_ONNX_RUNNERS.join(", ")
        ));
        return PackValidationReport {
            package_id: manifest.id.clone(),
            runner: runner_name,
            license: manifest.license.clone(),
            commercial_safe,
            supported: false,
            dry_run_ms: None,
            inputs,
            outputs,
            errors,
            warnings,
            notes,
        };
    }

    if manifest.weights.is_empty() {
        errors.push(format!(
            "ONNX runner `{runner_name}` declares no weights in manifest.yaml."
        ));
    }

    if matches!(runner_name.as_str(), "onnx-clip" | "onnx-siglip") {
        // Without these every prompt would get a meaningless score, or fail at the first search.
        for part in missing_open_vocab_parts(manifest, paths) {
            errors.push(format!(
                "Open-vocabulary runner `{runner_name}` needs a vision model, a text model and tokenizer files; missing: {part}."
            ));
        }
    }

    if matches!(
        runner_name.as_str(),
        "onnx-classifier"
            | "onnx-enricher"
            | "onnx-seg"
            | "onnx-embed"
            | "onnx-score"
            | "onnx-siglip"
    ) && manifest.preprocess.scale == InputScale::Unit
        && (manifest.preprocess.mean.is_none() || manifest.preprocess.std.is_none())
    {
        // The manifest cannot tell a chosen `unit` from the default, so this must not look like a defect.
        notes.push(
            "Input pixels are scaled to 0..1 (`preprocess.scale: unit`, the default). That is right if the model expects it; many models need `imagenet` or `symmetric` instead."
                .into(),
        );
    }

    // 1. Inspect every declared ONNX weight by loading an actual ORT session.
    for (wi, w) in manifest.weights.iter().enumerate() {
        let weight_path = paths.weight_file(&w.sha256);
        if !weight_path.exists() {
            errors.push(format!(
                "Weight `{}` not found at `{}` (get it with `picgrep install {}`, or add a pack of your own again with `picgrep pack add` or from its manifest.yaml).",
                w.name,
                weight_path.display(),
                manifest.id
            ));
            continue;
        }
        match load_onnx_session(&weight_path, Some(paths), config.execution_provider) {
            Ok(session) => {
                let is_text_model =
                    wi > 0 && matches!(runner_name.as_str(), "onnx-clip" | "onnx-siglip");
                for inp in session.inputs() {
                    let dtype_opt = inp.dtype().tensor_type();
                    let shape: Vec<i64> = inp
                        .dtype()
                        .tensor_shape()
                        .map(|s| s.iter().copied().collect())
                        .unwrap_or_default();
                    let dtype_str = format!("{:?}", dtype_opt);
                    inputs.push(TensorSignature {
                        weight: w.name.clone(),
                        name: inp.name().to_string(),
                        dtype: dtype_str.clone(),
                        shape: shape.clone(),
                    });

                    // Enforce image-tensor dtype compatibility on primary vision input
                    if !is_text_model && shape.len() == 4 {
                        match dtype_opt {
                            Some(TensorElementType::Float32) => {}
                            Some(TensorElementType::Uint8) if runner_name == "onnx-pose" => {}
                            Some(other) => {
                                errors.push(format!(
                                    "Unsupported vision input dtype `{other:?}` on `{}` (`{}`) for runner `{runner_name}` (expected Float32{}).",
                                    w.name,
                                    inp.name(),
                                    if runner_name == "onnx-pose" { " or Uint8" } else { "" }
                                ));
                            }
                            None => {}
                        }
                    }
                }

                for (oi, out) in session.outputs().iter().enumerate() {
                    let dtype_opt = out.dtype().tensor_type();
                    let shape: Vec<i64> = out
                        .dtype()
                        .tensor_shape()
                        .map(|s| s.iter().copied().collect())
                        .unwrap_or_default();
                    outputs.push(TensorSignature {
                        weight: w.name.clone(),
                        name: out.name().to_string(),
                        dtype: format!("{:?}", dtype_opt),
                        shape: shape.clone(),
                    });

                    // Check label count compatibility for classifiers/enrichers
                    if matches!(runner_name.as_str(), "onnx-classifier" | "onnx-enricher")
                        && squeeze_trailing_ones(&shape).len() == 2
                        && shape[1] > 0
                    {
                        let model_classes = shape[1] as usize;
                        let declared = if !manifest.tags.is_empty() {
                            manifest.tags.len()
                        } else {
                            manifest.classes.len()
                        };
                        if declared == 0 {
                            errors.push(format!(
                                "Runner `{runner_name}` outputs {model_classes} classes, but manifest declares 0 `tags`/`classes`."
                            ));
                        } else if declared > model_classes {
                            errors.push(format!(
                                "Manifest declares {declared} labels, exceeding model output size {model_classes}."
                            ));
                        } else if declared < model_classes && model_classes <= 200 {
                            warnings.push(format!(
                                "Manifest declares {declared} labels while `{}` outputs {model_classes} classes (verify id2label index alignment).",
                                w.name
                            ));
                        }
                    }

                    // Check OCR recognizer dictionary alignment against CTC vocab size
                    if runner_name == "onnx-ocr"
                        && wi == manifest.weights.len().saturating_sub(1)
                        && shape.len() == 3
                        && shape[2] > 10
                    {
                        check_ocr_dictionary(
                            manifest,
                            paths,
                            &w.name,
                            shape[2] as usize,
                            &mut errors,
                            &mut warnings,
                        );
                    }

                    if runner_name == "onnx-score"
                        && oi == 0
                        && is_single_score(&shape)
                        && manifest.preprocess.score_scale.is_none()
                        && manifest.preprocess.activation.is_none()
                    {
                        warnings.push(format!(
                            "`{}` returns one score, which is clamped to 0..1. Set `preprocess.score_scale` (e.g. 10 for a 0..10 score) or `preprocess.activation: sigmoid` if its range is different, or `activation: none` if it is not.",
                            w.name
                        ));
                    }
                }
            }
            Err(e) => {
                errors.push(format!(
                    "Failed to load ONNX model `{}`: {}",
                    w.name,
                    describe_ort_error(&e.to_string())
                ));
            }
        }
    }

    // 2. Live dry-run forward pass through the real Runner implementation.
    let mut dry_run_ms = None;
    if errors.is_empty() {
        let img = synthetic_test_image();
        let t0 = std::time::Instant::now();
        let prompts = if matches!(runner_name.as_str(), "onnx-clip" | "onnx-siglip") {
            vec!["a geometric test shape".to_string()]
        } else {
            Vec::new()
        };
        match build_runner(manifest, paths, config) {
            Ok(runner) => match runner.infer_batch(
                &[&img],
                manifest.cache_conf_floor.unwrap_or(0.15),
                &prompts,
            ) {
                Ok(outs) => {
                    dry_run_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    if runner_name == "onnx-enricher" {
                        // Searches use the enricher on the boxes of a photo, not on whole images.
                        let mut boxes = [(0.1, 0.4), (0.5, 0.9)].map(|(x1, x2)| Detection {
                            label: "synthetic".into(),
                            bbox: BoundingBox::new(x1, 0.2, x2, 0.8),
                            conf: 0.9,
                            attrs: Vec::new(),
                        });
                        if let Err(e) = runner.enrich_detections(&img, &mut boxes, 0.15) {
                            errors.push(format!(
                                "Live dry-run on two detection boxes failed: {}",
                                describe_ort_error(&e.to_string())
                            ));
                        }
                    }
                    for o in &outs {
                        for d in &o.detections {
                            let coords = [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2];
                            if coords
                                .iter()
                                .any(|c| !c.is_finite() || *c < -1e-3 || *c > 1.001)
                            {
                                errors.push(format!(
                                    "Runner produced out-of-range bounding box {:?} for `{}`.",
                                    coords, d.label
                                ));
                            }
                            if !d.conf.is_finite() || d.conf < 0.0 || d.conf > 1.001 {
                                errors.push(format!(
                                    "Runner produced invalid confidence {} for `{}`.",
                                    d.conf, d.label
                                ));
                            }
                        }
                        for t in &o.scene_tags {
                            if !t.conf.is_finite() || t.conf < 0.0 || t.conf > 1.001 {
                                errors.push(format!(
                                    "Runner produced invalid tag confidence {} for `{}`.",
                                    t.conf, t.tag
                                ));
                            }
                        }
                        if let Some(ref emb) = o.embedding {
                            let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
                            if !norm.is_finite() || (norm - 1.0).abs() > 0.02 {
                                errors.push(format!(
                                    "Runner produced non-unit embedding L2 norm {norm:.4} (expected ~1.0)."
                                ));
                            }
                        }
                    }
                }
                Err(e) => {
                    errors.push(format!(
                        "Live dry-run inference failed: {}",
                        describe_ort_error(&e.to_string())
                    ));
                }
            },
            Err(e) => {
                errors.push(format!("Failed to construct runner `{runner_name}`: {e}"));
            }
        }
    }

    PackValidationReport {
        package_id: manifest.id.clone(),
        runner: runner_name,
        license: manifest.license.clone(),
        commercial_safe,
        supported: errors.is_empty(),
        dry_run_ms,
        inputs,
        outputs,
        errors,
        warnings,
        notes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use picgrep_core::{CostTier, PreprocessSpec, Role};

    #[test]
    fn rejects_unsupported_runner_name_with_clear_error() {
        let dir = tempfile::tempdir().unwrap();
        let paths = PicgrepPaths::from_root(dir.path().to_path_buf());
        let cfg = PicgrepConfig::default();
        let m = Manifest {
            id: "custom/unknown".into(),
            version: "1.0.0".into(),
            license: "MIT".into(),
            commercial_use: Some(true),
            description: "Unsupported runner test".into(),
            role: Role::Detector,
            cost: CostTier::Medium,
            runner: "onnx-magic-unsupported".into(),
            default_conf: 0.4,
            cache_conf_floor: Some(0.15),
            est_ms: Some(20.0),
            input_size: Some([640, 640]),
            preprocess: PreprocessSpec::default(),
            classes: vec!["widget".into()],
            tags: vec![],
            aliases: Default::default(),
            weights: vec![],
            assets: vec![],
            plugin: None,
        };
        let rep = validate_pack_live(&m, &paths, &cfg);
        assert!(!rep.supported);
        assert!(rep.errors.iter().any(|e| e.contains("Unsupported runner")));
    }

    #[test]
    fn validates_builtin_quality_pack_live() {
        let dir = tempfile::tempdir().unwrap();
        let paths = PicgrepPaths::from_root(dir.path().to_path_buf());
        let cfg = PicgrepConfig::default();
        let m = Manifest {
            id: "core/quality".into(),
            version: "1.0.0".into(),
            license: "MIT".into(),
            commercial_use: Some(true),
            description: "Built-in quality".into(),
            role: Role::Classifier,
            cost: CostTier::VeryLow,
            runner: "builtin/quality".into(),
            default_conf: 0.5,
            cache_conf_floor: Some(0.15),
            est_ms: Some(0.5),
            input_size: None,
            preprocess: PreprocessSpec::default(),
            classes: vec![],
            tags: vec!["blur".into(), "sharp".into()],
            aliases: Default::default(),
            weights: vec![],
            assets: vec![],
            plugin: None,
        };
        let rep = validate_pack_live(&m, &paths, &cfg);
        assert!(rep.supported, "errors: {:?}", rep.errors);
        assert!(rep.dry_run_ms.is_some());
    }
}
