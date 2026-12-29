//! Tier-1 built-in heuristic & ONNX Runtime runners plus Tier-2 isolated JSON-RPC plugin runner.

pub mod builtin;
pub mod decode;
pub mod error;
pub mod onnx;
pub mod plugin;

use std::sync::Arc;

pub use builtin::{ColorRunner, QualityRunner};
pub use decode::{
    crop_rgb, decode_image_bytes, decode_image_file, is_supported_image_extension, letterbox_rgb,
    resize_rgb, DecodedImage, LetterboxInfo,
};
pub use error::RunnerError;
pub use onnx::{
    cosine_similarity, ctc_greedy_decode, decode_yolo_output, execution_provider_order, greedy_nms,
    l2_normalize, softmax, ExecutionProvider, OnnxClassifierRunner, OnnxClipRunner, OnnxOcrRunner,
    OnnxYoloRunner,
};
use picgrep_core::{Detection, InferenceOutput, Manifest, PicgrepConfig, PicgrepPaths};
pub use plugin::PluginRunner;

/// Unified inference interface implemented by Tier-1 built-in, Tier-1 ONNX, and Tier-2 plugin runners.
pub trait Runner: Send + Sync {
    fn package_id(&self) -> &str;

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError>;

    /// Optional hook for `Role::Enricher` runners to attach attributes directly onto detector bounding boxes.
    fn enrich_detections(
        &self,
        _img: &DecodedImage,
        _detections: &mut [Detection],
        _conf_floor: f32,
    ) -> Result<(), RunnerError> {
        Ok(())
    }
}

/// Builds the appropriate `Runner` implementation from an installed package `Manifest`.
pub fn build_runner(
    manifest: &Manifest,
    paths: &PicgrepPaths,
    config: &PicgrepConfig,
) -> Result<Arc<dyn Runner>, RunnerError> {
    if manifest.is_tier2() {
        return Ok(Arc::new(PluginRunner::new(manifest.clone(), config)?));
    }

    let weight_paths: Vec<_> = manifest
        .weights
        .iter()
        .map(|w| paths.weight_file(&w.sha256))
        .collect();

    match manifest.runner.as_str() {
        "builtin/quality" => Ok(Arc::new(QualityRunner::new(manifest.id.clone()))),
        "builtin/color" => Ok(Arc::new(ColorRunner::new(manifest.id.clone()))),
        "onnx-yolo" => {
            let weight = weight_paths.into_iter().next().ok_or_else(|| {
                RunnerError::Onnx(format!("package `{}` declares no ONNX weight", manifest.id))
            })?;
            Ok(Arc::new(OnnxYoloRunner::new(
                manifest.clone(),
                weight,
                config.execution_provider,
                config.batch_size,
            )))
        }
        "onnx-classifier" => {
            let weight = weight_paths.into_iter().next().ok_or_else(|| {
                RunnerError::Onnx(format!("package `{}` declares no ONNX weight", manifest.id))
            })?;
            Ok(Arc::new(OnnxClassifierRunner::new(
                manifest.clone(),
                weight,
                config.execution_provider,
                config.batch_size,
            )))
        }
        "onnx-ocr" => Ok(Arc::new(OnnxOcrRunner::new(
            manifest.clone(),
            weight_paths,
            config.execution_provider,
        ))),
        "onnx-clip" => Ok(Arc::new(OnnxClipRunner::new(
            manifest.clone(),
            weight_paths,
            config.execution_provider,
        ))),
        other => Err(RunnerError::UnsupportedRunner(other.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    use image::{ImageBuffer, ImageFormat, Rgb};
    use picgrep_core::{BoundingBox, CostTier, PluginSpec, PluginTransport, Role};

    use super::*;

    fn solid_image(w: u32, h: u32, color: [u8; 3]) -> DecodedImage {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..(w * h) {
            rgb.extend_from_slice(&color);
        }
        DecodedImage {
            path: PathBuf::from("synthetic.png"),
            width: w,
            height: h,
            rgb,
        }
    }

    fn checkerboard_image(w: u32, h: u32) -> DecodedImage {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let c = if ((x / 4) + (y / 4)) % 2 == 0 {
                    255u8
                } else {
                    0u8
                };
                rgb.extend_from_slice(&[c, c, c]);
            }
        }
        DecodedImage {
            path: PathBuf::from("sharp.png"),
            width: w,
            height: h,
            rgb,
        }
    }

    #[test]
    fn decode_supports_all_five_v1_formats_and_rejects_corrupt() {
        let tmp = tempfile::tempdir().unwrap();
        let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_fn(32, 24, |x, y| Rgb([(x * 8) as u8, (y * 10) as u8, 128]));

        let formats = [
            ("test.jpg", ImageFormat::Jpeg),
            ("test.png", ImageFormat::Png),
            ("test.webp", ImageFormat::WebP),
            ("test.bmp", ImageFormat::Bmp),
            ("test.tiff", ImageFormat::Tiff),
        ];

        for (name, fmt) in formats {
            let p = tmp.path().join(name);
            assert!(is_supported_image_extension(&p));
            img.save_with_format(&p, fmt).unwrap();
            let decoded = decode_image_file(&p).unwrap();
            assert_eq!(decoded.width, 32);
            assert_eq!(decoded.height, 24);
            assert_eq!(decoded.rgb.len(), 32 * 24 * 3);
        }

        let corrupt = tmp.path().join("corrupt.jpg");
        std::fs::write(&corrupt, b"not a valid image payload").unwrap();
        assert!(matches!(
            decode_image_file(&corrupt),
            Err(RunnerError::ImageDecode { .. })
        ));
    }

    #[test]
    fn quality_runner_distinguishes_blur_sharp_dark_bright_and_aspect() {
        let runner = QualityRunner::new("core/quality");

        let flat_dark = solid_image(640, 480, [10, 10, 10]);
        let out_dark = runner
            .infer_batch(&[&flat_dark], 0.5, &[])
            .unwrap()
            .pop()
            .unwrap();
        assert!(out_dark.scene_tags.iter().any(|t| t.tag == "blur"));
        assert!(out_dark.scene_tags.iter().any(|t| t.tag == "dark"));
        assert!(out_dark.scene_tags.iter().any(|t| t.tag == "landscape"));

        let sharp_portrait = checkerboard_image(300, 600);
        let out_sharp = runner
            .infer_batch(&[&sharp_portrait], 0.5, &[])
            .unwrap()
            .pop()
            .unwrap();
        assert!(out_sharp.scene_tags.iter().any(|t| t.tag == "sharp"));
        assert!(out_sharp.scene_tags.iter().any(|t| t.tag == "portrait"));
        assert!(out_sharp.scene_tags.iter().any(|t| t.tag == "lowres"));

        let bright_hd = solid_image(1280, 720, [250, 250, 250]);
        let out_hd = runner
            .infer_batch(&[&bright_hd], 0.5, &[])
            .unwrap()
            .pop()
            .unwrap();
        assert!(out_hd.scene_tags.iter().any(|t| t.tag == "bright"));
        assert!(out_hd.scene_tags.iter().any(|t| t.tag == "overexposed"));
        assert!(out_hd.scene_tags.iter().any(|t| t.tag == "hd"));
    }

    #[test]
    fn color_runner_classifies_whole_image_and_enriches_box_crops() {
        let runner = ColorRunner::new("core/color");

        // Half red on left, half blue on right
        let w = 100u32;
        let h = 100u32;
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for _y in 0..h {
            for x in 0..w {
                if x < 50 {
                    rgb.extend_from_slice(&[220, 20, 20]);
                } else {
                    rgb.extend_from_slice(&[20, 40, 220]);
                }
            }
        }
        let img = DecodedImage {
            path: PathBuf::from("split.png"),
            width: w,
            height: h,
            rgb,
        };
        let out = runner
            .infer_batch(&[&img], 0.25, &[])
            .unwrap()
            .pop()
            .unwrap();
        assert!(out.scene_tags.iter().any(|t| t.tag == "red"));
        assert!(out.scene_tags.iter().any(|t| t.tag == "blue"));

        let mut dets = vec![
            Detection {
                label: "cup".into(),
                bbox: BoundingBox::new(0.05, 0.1, 0.45, 0.9),
                conf: 0.9,
                attrs: vec![],
            },
            Detection {
                label: "laptop".into(),
                bbox: BoundingBox::new(0.55, 0.1, 0.95, 0.9),
                conf: 0.9,
                attrs: vec![],
            },
        ];
        runner.enrich_detections(&img, &mut dets, 0.5).unwrap();
        assert!(dets[0].attrs.contains(&"red".into()));
        assert!(!dets[0].attrs.contains(&"blue".into()));
        assert!(dets[1].attrs.contains(&"blue".into()));
        assert!(!dets[1].attrs.contains(&"red".into()));
    }

    #[test]
    fn yolo_postprocess_letterbox_and_nms_are_deterministic() {
        let img = solid_image(640, 320, [100, 100, 100]);
        let (_canvas, lb) = letterbox_rgb(&img, 640, 640).unwrap();
        assert_eq!(lb.pad_x, 0.0);
        assert_eq!(lb.pad_y, 160.0);

        // Two overlapping `cat` boxes + one `dog` box in [1, 4+2, 3] layout
        let classes = vec!["cat".into(), "dog".into()];
        let dims = [1, 6, 3];
        let data = vec![
            // cx (3 candidates)
            320.0, 325.0, 100.0, // cy
            320.0, 322.0, 320.0, // w
            100.0, 100.0, 80.0, // h
            100.0, 100.0, 80.0, // cat score
            0.92, 0.80, 0.05, // dog score
            0.05, 0.10, 0.88,
        ];
        let dets = decode_yolo_output(&dims, &data, 0, &classes, &lb, 0.35, 0.45);
        // Overlapping second cat should be suppressed by NMS, leaving 1 cat + 1 dog.
        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].label, "cat");
        assert_eq!(dets[1].label, "dog");
    }

    #[test]
    fn ctc_greedy_decoder_collapses_repeats_and_blanks() {
        // Alphabet starts with ' ', '0', '1', ... -> index 1=' ', 2='0', 3='1', ..., 12='A', 13='B'
        let vocab = 20;
        let steps = 5;
        let mut probs = vec![0.0_f32; steps * vocab];
        // step 0: blank(0)
        probs[0] = 0.99;
        // step 1: 'A' (index 12)
        probs[vocab + 12] = 0.9;
        // step 2: 'A' repeat (collapsed)
        probs[2 * vocab + 12] = 0.8;
        // step 3: blank(0)
        probs[3 * vocab] = 0.95;
        // step 4: 'A' again (emitted because separated by blank)
        probs[4 * vocab + 12] = 0.85;

        let (text, conf) = ctc_greedy_decode(&probs, steps, vocab, " 0123456789ABCDEF");
        assert_eq!(text, "AA");
        assert!(conf > 0.8);
    }

    #[test]
    fn tier2_plugin_enforces_trust_gate_and_runs_stdio_rpc() {
        #[cfg(windows)]
        let command = vec![
            "powershell".into(),
            "-NoProfile".into(),
            "-Command".into(),
            r#"$l1=[Console]::In.ReadLine(); Write-Output '{"jsonrpc":"2.0","id":1,"result":{"name":"mock","version":"0.1.0"}}'; $l2=[Console]::In.ReadLine(); Write-Output '{"jsonrpc":"2.0","id":2,"result":{"outputs":[{"detections":[{"label":"widget","box":[0.1,0.2,0.5,0.6],"conf":0.93,"attrs":[]}],"scene_tags":[],"ocr_spans":[]}]}}'; $null=[Console]::In.ReadLine()"#.into(),
        ];
        #[cfg(not(windows))]
        let command = vec![
            "sh".into(),
            "-c".into(),
            r#"read l1; printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"name":"mock","version":"0.1.0"}}'; read l2; printf '%s\n' '{"jsonrpc":"2.0","id":2,"result":{"outputs":[{"detections":[{"label":"widget","box":[0.1,0.2,0.5,0.6],"conf":0.93,"attrs":[]}],"scene_tags":[],"ocr_spans":[]}]}}'; read l3"#.into(),
        ];

        let manifest = Manifest {
            id: "custom/mock-plugin".into(),
            version: "0.1.0".into(),
            license: "MIT".into(),
            commercial_use: Some(true),
            description: "mock stdio json-rpc plugin".into(),
            role: Role::Detector,
            cost: CostTier::High,
            runner: "plugin/stdio".into(),
            default_conf: 0.4,
            input_size: None,
            classes: vec!["widget".into()],
            tags: vec![],
            aliases: BTreeMap::new(),
            weights: vec![],
            plugin: Some(PluginSpec {
                transport: PluginTransport::Stdio,
                command,
                endpoint: None,
                env_type: Some("stdio".into()),
            }),
        };

        let img = solid_image(32, 32, [128, 128, 128]);

        // Untrusted by default -> MUST be blocked!
        let mut cfg = PicgrepConfig::default();
        let untrusted = PluginRunner::new(manifest.clone(), &cfg).unwrap();
        let err = untrusted.infer_batch(&[&img], 0.4, &[]).unwrap_err();
        assert!(matches!(err, RunnerError::UntrustedPlugin { .. }));

        // After explicit trust confirmation -> executes JSON-RPC over stdio cleanly!
        cfg.trust_plugin("custom/mock-plugin", "0.1.0");
        let trusted = PluginRunner::new(manifest, &cfg).unwrap();
        let outputs = trusted.infer_batch(&[&img], 0.4, &[]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].detections.len(), 1);
        assert_eq!(outputs[0].detections[0].label, "widget");
    }
}
