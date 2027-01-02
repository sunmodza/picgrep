//! Tier-1 built-in heuristic & ONNX Runtime runners plus Tier-2 isolated JSON-RPC plugin runner.

pub mod builtin;
pub mod clip_bpe;
pub mod decode;
pub mod error;
pub mod onnx;
pub mod onnx_extra;
pub mod plugin;
pub mod validate;

use std::sync::Arc;

pub use builtin::{ColorRunner, QualityRunner};
pub use clip_bpe::ClipBpeTokenizer;
pub use decode::{
    compute_visual_embedding, crop_rgb, decode_image_bytes, decode_image_bytes_with_limit,
    decode_image_file, decode_image_file_with_limit, extract_largest_embedded_jpeg,
    is_heic_extension, is_raw_extension, is_supported_image_extension, letterbox_rgb,
    letterbox_rgb_with_options, resize_ocr_rec_crop, resize_pad_multiple_32, resize_rgb,
    DecodedImage, LetterboxInfo,
};
pub use error::RunnerError;
pub use onnx::{
    cosine_similarity, ctc_greedy_decode, decode_yolo_output, decode_yolo_output_with_options,
    detect_runtime_info, execution_provider_order, extract_dbnet_boxes, extract_dbnet_boxes_valid,
    fill_nchw_configured, get_or_init_ort_env, greedy_nms, l2_normalize, onnxruntime_lib_name,
    probe_runtime_diagnostics, sigmoid, softmax, CtcDictionary, ExecutionProvider,
    OnnxClassifierRunner, OnnxClipRunner, OnnxOcrRunner, OnnxYoloRunner, RuntimeDiagnostics,
    RuntimeInfo,
};
pub use onnx_extra::{
    decode_depth_map_tags, decode_detr_outputs, decode_movenet_keypoints,
    decode_movenet_keypoints_with_aspect, decode_score_tags, decode_score_tags_with_activation,
    decode_semantic_seg_map, decode_yolo_pose_outputs, decode_yolo_seg_outputs,
    derive_pose_attributes, derive_pose_attributes_with_aspect, HfJsonTokenizer, OnnxDetrRunner,
    OnnxEmbedRunner, OnnxEnricherRunner, OnnxPoseRunner, OnnxScoreRunner, OnnxSegRunner,
    OnnxSiglipRunner,
};
use picgrep_core::{Detection, InferenceOutput, Manifest, PicgrepConfig, PicgrepPaths};
pub use plugin::{show_plugin_stderr, PluginRunner};
pub use validate::{
    validate_pack_live, PackValidationReport, TensorSignature, SUPPORTED_ONNX_RUNNERS,
};

/// Unified inference interface implemented by Tier-1 built-in, Tier-1 ONNX, and Tier-2 plugin runners.
pub trait Runner: Send + Sync {
    fn package_id(&self) -> &str;

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError>;

    /// Runs batched inference and returns `(outputs, pure_infer_ms_per_image)` excluding
    /// one-time session loading and cross-thread mutex wait time.
    fn infer_batch_timed(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<(Vec<InferenceOutput>, f32), RunnerError> {
        let t0 = std::time::Instant::now();
        let out = self.infer_batch(batch, conf_floor, prompts)?;
        let per_img = (t0.elapsed().as_secs_f32() * 1000.0) / (batch.len().max(1) as f32);
        Ok((out, per_img))
    }

    /// Optional hook for `Role::Enricher` runners to attach attributes directly onto detector bounding boxes.
    fn enrich_detections(
        &self,
        _img: &DecodedImage,
        _detections: &mut [Detection],
        _conf_floor: f32,
    ) -> Result<(), RunnerError> {
        Ok(())
    }

    /// Optional hook for `Role::OpenVocab` (CLIP) runners to score arbitrary text prompts against
    /// a cached image embedding in SQLite WAL with zero vision inference.
    fn score_cached_embedding(
        &self,
        _embedding: &[f32],
        _conf_floor: f32,
        _prompts: &[String],
    ) -> Result<Vec<picgrep_core::SceneTag>, RunnerError> {
        Ok(Vec::new())
    }
}

/// Why [`build_runner`] would refuse `manifest`, without touching any file.
pub fn check_manifest(manifest: &Manifest) -> Result<(), RunnerError> {
    let runner = manifest.runner.as_str();
    if manifest.is_tier2() {
        return match manifest.plugin {
            Some(_) => Ok(()),
            None => Err(RunnerError::PluginRpc(format!(
                "package `{}` is missing `plugin` specification",
                manifest.id
            ))),
        };
    }
    if matches!(runner, "builtin/quality" | "builtin/color") {
        return Ok(());
    }
    if !SUPPORTED_ONNX_RUNNERS.contains(&runner) {
        return Err(RunnerError::UnsupportedRunner(runner.to_string()));
    }
    if manifest.weights.is_empty() {
        return Err(RunnerError::Onnx(format!(
            "package `{}` declares no ONNX weight",
            manifest.id
        )));
    }
    Ok(())
}

/// Builds the appropriate `Runner` implementation from an installed package `Manifest`.
pub fn build_runner(
    manifest: &Manifest,
    paths: &PicgrepPaths,
    config: &PicgrepConfig,
) -> Result<Arc<dyn Runner>, RunnerError> {
    check_manifest(manifest)?;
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
            Ok(Arc::new(
                OnnxYoloRunner::new(
                    manifest.clone(),
                    weight,
                    config.execution_provider,
                    config.batch_size,
                )
                .with_paths(paths.clone()),
            ))
        }
        "onnx-classifier" => {
            let weight = weight_paths.into_iter().next().ok_or_else(|| {
                RunnerError::Onnx(format!("package `{}` declares no ONNX weight", manifest.id))
            })?;
            Ok(Arc::new(
                OnnxClassifierRunner::new(
                    manifest.clone(),
                    weight,
                    config.execution_provider,
                    config.batch_size,
                )
                .with_paths(paths.clone()),
            ))
        }
        "onnx-ocr" => Ok(Arc::new(
            OnnxOcrRunner::new(manifest.clone(), weight_paths, config.execution_provider)
                .with_paths(paths.clone()),
        )),
        "onnx-clip" => Ok(Arc::new(
            OnnxClipRunner::new(manifest.clone(), weight_paths, config.execution_provider)
                .with_paths(paths.clone()),
        )),
        "onnx-detr" => {
            let weight = weight_paths.into_iter().next().ok_or_else(|| {
                RunnerError::Onnx(format!("package `{}` declares no ONNX weight", manifest.id))
            })?;
            Ok(Arc::new(
                OnnxDetrRunner::new(
                    manifest.clone(),
                    weight,
                    config.execution_provider,
                    config.batch_size,
                )
                .with_paths(paths.clone()),
            ))
        }
        "onnx-enricher" => {
            let weight = weight_paths.into_iter().next().ok_or_else(|| {
                RunnerError::Onnx(format!("package `{}` declares no ONNX weight", manifest.id))
            })?;
            Ok(Arc::new(
                OnnxEnricherRunner::new(manifest.clone(), weight, config.execution_provider)
                    .with_batch_size(config.batch_size)
                    .with_paths(paths.clone()),
            ))
        }
        "onnx-seg" => {
            let weight = weight_paths.into_iter().next().ok_or_else(|| {
                RunnerError::Onnx(format!("package `{}` declares no ONNX weight", manifest.id))
            })?;
            Ok(Arc::new(
                OnnxSegRunner::new(manifest.clone(), weight, config.execution_provider)
                    .with_paths(paths.clone()),
            ))
        }
        "onnx-pose" => {
            let weight = weight_paths.into_iter().next().ok_or_else(|| {
                RunnerError::Onnx(format!("package `{}` declares no ONNX weight", manifest.id))
            })?;
            Ok(Arc::new(
                OnnxPoseRunner::new(manifest.clone(), weight, config.execution_provider)
                    .with_paths(paths.clone()),
            ))
        }
        "onnx-siglip" => Ok(Arc::new(
            OnnxSiglipRunner::new(manifest.clone(), weight_paths, config.execution_provider)
                .with_paths(paths.clone()),
        )),
        "onnx-embed" => {
            let weight = weight_paths.into_iter().next().ok_or_else(|| {
                RunnerError::Onnx(format!("package `{}` declares no ONNX weight", manifest.id))
            })?;
            Ok(Arc::new(
                OnnxEmbedRunner::new(
                    manifest.clone(),
                    weight,
                    config.execution_provider,
                    config.batch_size,
                )
                .with_paths(paths.clone()),
            ))
        }
        "onnx-score" => {
            let weight = weight_paths.into_iter().next().ok_or_else(|| {
                RunnerError::Onnx(format!("package `{}` declares no ONNX weight", manifest.id))
            })?;
            Ok(Arc::new(
                OnnxScoreRunner::new(manifest.clone(), weight, config.execution_provider)
                    .with_paths(paths.clone()),
            ))
        }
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
    fn bgr_raw255_and_top_left_letterbox_match_official_yolox_spec() {
        use ndarray::Array4;
        use picgrep_core::{ColorOrder, InputScale, LetterboxAlign};

        // 16x8 image with distinct RGB = [10, 120, 240]
        let img = solid_image(16, 8, [10, 120, 240]);
        let (canvas, lb) =
            letterbox_rgb_with_options(&img, 16, 16, 114, LetterboxAlign::TopLeft).unwrap();
        // Top-left align: pad_x = 0, pad_y = 0, bottom half (y=8..16) filled with 114
        assert_eq!(lb.pad_x, 0.0);
        assert_eq!(lb.pad_y, 0.0);
        assert_eq!(&canvas[0..3], &[10, 120, 240]);
        let bottom_row = 12 * 16 * 3;
        assert_eq!(&canvas[bottom_row..bottom_row + 3], &[114, 114, 114]);

        let mut tensor = Array4::<f32>::zeros((1, 3, 16, 16));
        fill_nchw_configured(
            &mut tensor,
            0,
            &canvas,
            16,
            16,
            ColorOrder::Bgr,
            InputScale::Raw255,
        );
        // Channel 0 = B (240.0), Channel 1 = G (120.0), Channel 2 = R (10.0) in raw [0..255]
        assert_eq!(tensor[[0, 0, 0, 0]], 240.0);
        assert_eq!(tensor[[0, 1, 0, 0]], 120.0);
        assert_eq!(tensor[[0, 2, 0, 0]], 10.0);
        // Padded region stays 114.0 across all 3 channels
        assert_eq!(tensor[[0, 0, 12, 0]], 114.0);
        assert_eq!(tensor[[0, 1, 12, 0]], 114.0);
        assert_eq!(tensor[[0, 2, 12, 0]], 114.0);
    }

    #[test]
    fn yolo_decode_grid_toggle_controls_stride_decoding_without_double_scaling() {
        // 640x640 YOLOX stride grid has exact N = 80*80 + 40*40 + 20*20 = 8400 anchors
        let lb = LetterboxInfo {
            target_w: 640,
            target_h: 640,
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
            orig_w: 640,
            orig_h: 640,
        };
        let classes = vec!["person".into(), "cat".into()];
        let n = 8400usize;
        let row_len = 5 + classes.len();

        // Case 1: Raw YOLOX grid offsets (`decode_grid = true`) at anchor index 80*10 + 20 = 820 (stride=8, gx=20, gy=10)
        // Expected center = ((20 + 0.5)*8, (10 + 0.5)*8) = (164, 84), w = exp(2.0)*8 = 59.11, h = exp(2.0)*8 = 59.11
        let mut raw_data = vec![0.0_f32; n * row_len];
        let anchor_idx = 80 * 10 + 20;
        let base = anchor_idx * row_len;
        raw_data[base] = 0.5;
        raw_data[base + 1] = 0.5;
        raw_data[base + 2] = 2.0;
        raw_data[base + 3] = 2.0;
        raw_data[base + 4] = 0.9; // objectness
        raw_data[base + 6] = 0.9; // cat

        let dets_grid = decode_yolo_output_with_options(
            &[1, n, row_len],
            &raw_data,
            0,
            &classes,
            &lb,
            0.35,
            0.45,
            true,
        );
        assert_eq!(dets_grid.len(), 1);
        assert_eq!(dets_grid[0].label, "cat");
        let (cx, cy) = dets_grid[0].bbox.center();
        assert!((cx - 164.0 / 640.0).abs() < 0.005);
        assert!((cy - 84.0 / 640.0).abs() < 0.005);

        // Case 2: Model exported with `decode_in_inference = true` (`decode_grid = false`):
        // coordinates are already absolute pixels [cx=320, cy=320, w=128, h=128] -> MUST NOT multiply by stride!
        let mut decoded_data = vec![0.0_f32; n * row_len];
        decoded_data[base] = 320.0;
        decoded_data[base + 1] = 320.0;
        decoded_data[base + 2] = 128.0;
        decoded_data[base + 3] = 128.0;
        decoded_data[base + 4] = 0.95;
        decoded_data[base + 5] = 0.95; // person

        let dets_nogrid = decode_yolo_output_with_options(
            &[1, n, row_len],
            &decoded_data,
            0,
            &classes,
            &lb,
            0.35,
            0.45,
            false,
        );
        assert_eq!(dets_nogrid.len(), 1);
        assert_eq!(dets_nogrid[0].label, "person");
        assert!((dets_nogrid[0].bbox.x1 - 0.4).abs() < 0.005);
        assert!((dets_nogrid[0].bbox.x2 - 0.6).abs() < 0.005);
    }

    #[test]
    fn rapidocr_det_pad32_rec_symmetric_norm_and_ctc_dict_alignment() {
        use ndarray::Array4;
        use picgrep_core::{ColorOrder, InputScale};

        // 1. det.onnx padding to multiple of 32
        let img = solid_image(100, 50, [255, 128, 0]);
        let (_det_canvas, pw, ph, vw, vh) = resize_pad_multiple_32(&img, 960).unwrap();
        assert_eq!(pw % 32, 0);
        assert_eq!(ph % 32, 0);
        assert_eq!((pw, ph), (128, 64));
        assert_eq!((vw, vh), (100, 50));

        // 2. rec.onnx height=48 aspect-preserving resize + right-pad + [-1.0, 1.0] symmetric norm
        let (rec_canvas, rw, rh) = resize_ocr_rec_crop(&img, 48, 320, 1024).unwrap();
        assert_eq!((rw, rh), (320, 48));
        let mut rec_tensor = Array4::<f32>::zeros((1, 3, 48, 320));
        fill_nchw_configured(
            &mut rec_tensor,
            0,
            &rec_canvas,
            320,
            48,
            ColorOrder::Rgb,
            InputScale::Symmetric,
        );
        // White R=255 -> +1.0, B=0 -> -1.0, right-padded pixel (x=319) = 0 -> -1.0
        assert!((rec_tensor[[0, 0, 0, 0]] - 1.0).abs() < 1e-4);
        assert!((rec_tensor[[0, 2, 0, 0]] - (-1.0)).abs() < 1e-4);
        assert!((rec_tensor[[0, 0, 0, 319]] - (-1.0)).abs() < 1e-4);

        // 3. PaddleOCR / RapidOCR `ppocr_keys_v1.txt` CTC alignment:
        //    index 0 = blank, index 1 = 'A', index 2 = 'B', index 3 = 'C', index 4 = ' ' (use_space_char=true)
        let dict = CtcDictionary::from_ppocr_keys_text("A\r\nB\r\nC\n", true);
        assert_eq!(dict.len(), 5);
        assert_eq!(dict.get(0), None);
        assert_eq!(dict.get(1), Some('A'));
        assert_eq!(dict.get(3), Some('C'));
        assert_eq!(dict.get(4), Some(' '));

        let vocab = 5usize;
        // Sequence: [1='A', 1='A'(dup collapsed), 0=blank, 4=' ', 2='B', 3='C'] => "A BC"
        let seq = [1usize, 1, 0, 4, 2, 3];
        let mut probs = vec![0.0_f32; seq.len() * vocab];
        for (t, &tok) in seq.iter().enumerate() {
            probs[t * vocab + tok] = 0.95;
        }
        let (decoded, conf) = dict.decode_greedy(&probs, seq.len(), vocab);
        assert_eq!(decoded, "A BC");
        assert!((conf - 0.95).abs() < 1e-4);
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
            cache_conf_floor: None,
            est_ms: None,
            input_size: None,
            classes: vec!["widget".into()],
            tags: vec![],
            aliases: BTreeMap::new(),
            weights: vec![],
            assets: vec![],
            plugin: Some(PluginSpec {
                transport: PluginTransport::Stdio,
                command,
                endpoint: None,
                env_type: Some("stdio".into()),
            }),
            preprocess: Default::default(),
        };

        let img = solid_image(32, 32, [128, 128, 128]);

        // Untrusted by default -> MUST be blocked!
        let mut cfg = PicgrepConfig::default();
        let untrusted = PluginRunner::new(manifest.clone(), &cfg).unwrap();
        let err = untrusted.infer_batch(&[&img], 0.4, &[]).unwrap_err();
        assert!(matches!(err, RunnerError::UntrustedPlugin { .. }));

        // After explicit trust confirmation -> executes JSON-RPC over stdio cleanly!
        cfg.trust(&manifest).unwrap();
        let trusted = PluginRunner::new(manifest, &cfg).unwrap();
        let outputs = trusted.infer_batch(&[&img], 0.4, &[]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].detections.len(), 1);
        assert_eq!(outputs[0].detections[0].label, "widget");
    }
}
