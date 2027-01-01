//! Extended native Tier-1 ONNX runners covering 7 additional vision model families:
//!
//! 1. `onnx-detr` (`OnnxDetrRunner`): DETR, RT-DETR v2, RF-DETR object detectors
//! 2. `onnx-enricher` (`OnnxEnricherRunner`): crop-level attribute/emotion classifiers (`smiling:person`)
//! 3. `onnx-seg` (`OnnxSegRunner`): semantic segmentation (SegFormer, MediaPipe Selfie) & YOLO-Seg masks
//! 4. `onnx-pose` (`OnnxPoseRunner`): MoveNet & YOLO-Pose 17-keypoint human pose + geometric attributes
//! 5. `onnx-siglip` (`OnnxSiglipRunner`): Multilingual SigLIP / SigLIP 2 dual-encoder with `tokenizer.json`
//! 6. `onnx-embed` (`OnnxEmbedRunner`): DINOv2 & ArcFace/MobileFaceNet L2-normalized embedding extractor
//! 7. `onnx-score` (`OnnxScoreRunner`): Depth Anything V2 & Image Quality / Aesthetic regression scoring

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use ndarray::{Array2, Array4};
use ort::session::Session;
use ort::value::Tensor;
use picgrep_core::{
    BoundingBox, Detection, ExecutionProviderPref, InferenceOutput, InputScale, Manifest,
    PicgrepPaths, PreprocessSpec, SceneTag,
};

use crate::decode::{
    crop_rgb, letterbox_rgb_with_options, resize_rgb, DecodedImage, LetterboxInfo,
};
use crate::error::RunnerError;
use crate::onnx::{
    cosine_similarity, fill_nchw_preprocess, greedy_nms, l2_normalize, load_onnx_session, sigmoid,
    softmax,
};
use crate::Runner;

/// Writes one image into slot `batch_idx` of an NCHW tensor, normalized as `preprocess` in the
/// manifest says. There is no per-runner default: without `scale` the values are plain `0..1`.
fn fill_image(
    tensor: &mut Array4<f32>,
    batch_idx: usize,
    rgb: &[u8],
    w: u32,
    h: u32,
    spec: &PreprocessSpec,
) {
    fill_nchw_preprocess(
        tensor,
        batch_idx,
        rgb,
        w as usize,
        h as usize,
        spec,
        InputScale::Unit,
    );
}

/// Drops trailing dimensions of size 1 while the rank is above 2, so that the `[B, C, 1, 1]` output
/// of a CNN head without a flatten layer is read as `[B, C]`.
pub(crate) fn squeeze_trailing_ones(shape: &[i64]) -> &[i64] {
    let mut dims = shape;
    while dims.len() > 2 && dims[dims.len() - 1] == 1 {
        dims = &dims[..dims.len() - 1];
    }
    dims
}

/// Splits a model output into the class scores of each of the `b` images that went in.
fn class_rows<'a>(shape: &[i64], data: &'a [f32], b: usize) -> Result<Vec<&'a [f32]>, RunnerError> {
    let dims = squeeze_trailing_ones(shape);
    let num_classes = dims.last().map_or(0, |&d| d.max(0) as usize);
    let rows_match = b == 1 || dims.first() == Some(&(b as i64));
    if b == 0 || num_classes == 0 || data.len() < b * num_classes || !rows_match {
        return Err(RunnerError::Onnx(format!(
            "model output shape {shape:?} does not hold one row of class scores for each of {b} input image(s)"
        )));
    }
    Ok(data
        .chunks(data.len() / b)
        .take(b)
        .map(|row| &row[..num_classes])
        .collect())
}

// ============================================================================
// 1. DETR / RT-DETR v2 / RF-DETR Object Detector (`onnx-detr`)
// ============================================================================

/// Native Tier-1 ONNX runner for DETR, RT-DETR v2, and RF-DETR detectors (`onnx-detr`).
pub struct OnnxDetrRunner {
    manifest: Manifest,
    weight_path: PathBuf,
    picgrep_paths: Option<PicgrepPaths>,
    ep_pref: ExecutionProviderPref,
    batch_size: usize,
    session: Mutex<Option<Session>>,
}

impl OnnxDetrRunner {
    pub fn new(
        manifest: Manifest,
        weight_path: PathBuf,
        ep_pref: ExecutionProviderPref,
        batch_size: usize,
    ) -> Self {
        Self {
            manifest,
            weight_path,
            picgrep_paths: None,
            ep_pref,
            batch_size: batch_size.max(1),
            session: Mutex::new(None),
        }
    }

    pub fn with_paths(mut self, paths: PicgrepPaths) -> Self {
        self.picgrep_paths = Some(paths);
        self
    }
}

impl Runner for OnnxDetrRunner {
    fn package_id(&self) -> &str {
        &self.manifest.id
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        _prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let mut guard = self
            .session
            .lock()
            .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
        if guard.is_none() {
            *guard = Some(load_onnx_session(
                &self.weight_path,
                self.picgrep_paths.as_ref(),
                self.ep_pref,
            )?);
        }
        let session = guard.as_mut().unwrap();
        let (tw, th) = self
            .manifest
            .input_size
            .map(|[w, h]| (w, h))
            .unwrap_or((640, 640));
        let use_sigmoid = self
            .manifest
            .preprocess
            .activation
            .as_deref()
            .map(|s| s.eq_ignore_ascii_case("sigmoid"))
            .unwrap_or(true);
        let xyxy = self
            .manifest
            .preprocess
            .box_format
            .as_deref()
            .map(|s| s.eq_ignore_ascii_case("xyxy"))
            .unwrap_or(false);
        let expects_orig_sizes = session.inputs().len() >= 2;
        let output_names: Vec<String> = session
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect();

        let mut results = Vec::with_capacity(batch.len());
        for chunk in batch.chunks(self.batch_size) {
            let b = chunk.len();
            let mut tensor = Array4::<f32>::zeros((b, 3, th as usize, tw as usize));
            let mut orig_sizes = Array2::<i64>::zeros((b, 2));
            for (bi, img) in chunk.iter().enumerate() {
                let rgb = resize_rgb(img, tw, th)?;
                fill_image(&mut tensor, bi, &rgb, tw, th, &self.manifest.preprocess);
                // The official RT-DETR / D-FINE post-processor expects [width, height].
                orig_sizes[[bi, 0]] = img.width as i64;
                orig_sizes[[bi, 1]] = img.height as i64;
            }

            let img_val =
                Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let outputs = if expects_orig_sizes {
                let size_val =
                    Tensor::from_array(orig_sizes).map_err(|e| RunnerError::Onnx(e.to_string()))?;
                session
                    .run(ort::inputs![img_val, size_val])
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?
            } else {
                session
                    .run(ort::inputs![img_val])
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?
            };

            if outputs.len() >= 3 {
                // RT-DETR exported 3-output format: labels [B, Q], boxes [B, Q, 4], scores [B, Q]
                let (_, labels_i64) = outputs[0]
                    .try_extract_tensor::<i64>()
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?;
                let (b_shape, boxes) = outputs[1]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?;
                let (_, scores) = outputs[2]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?;
                let q = b_shape.get(1).copied().unwrap_or(0) as usize;
                for (bi, img) in chunk.iter().enumerate() {
                    let dets = decode_rtdetr_post_outputs(
                        labels_i64,
                        boxes,
                        scores,
                        bi,
                        q,
                        img.width as f32,
                        img.height as f32,
                        &self.manifest.classes,
                        conf_floor,
                    );
                    results.push(InferenceOutput {
                        detections: dets,
                        ..Default::default()
                    });
                }
            } else if outputs.len() >= 2 {
                // Standard DETR / RF-DETR 2-output format: logits [B, Q, C], pred_boxes [B, Q, 4]
                let (l_shape, logits) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?;
                let (b_shape, boxes) = outputs[1]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?;
                let (logits_dims, logits_data, boxes_data) = if detr_boxes_come_first(
                    [&output_names[0], &output_names[1]],
                    [l_shape.last() == Some(&4), b_shape.last() == Some(&4)],
                ) {
                    // Some exports emit (pred_boxes, logits) reversed
                    (b_shape, boxes, logits)
                } else {
                    (l_shape, logits, boxes)
                };
                let q = logits_dims.get(1).copied().unwrap_or(0) as usize;
                let c = logits_dims.get(2).copied().unwrap_or(0) as usize;
                for bi in 0..b {
                    let dets = decode_detr_outputs(
                        logits_data,
                        boxes_data,
                        bi,
                        q,
                        c,
                        &self.manifest.classes,
                        conf_floor,
                        use_sigmoid,
                        xyxy,
                    );
                    results.push(InferenceOutput {
                        detections: dets,
                        ..Default::default()
                    });
                }
            } else {
                return Err(RunnerError::Onnx(format!(
                    "DETR model `{}` returned {} output tensor(s); expected 2 (logits, boxes) or 3 (labels, boxes, scores)",
                    self.manifest.id,
                    outputs.len()
                )));
            }
        }
        Ok(results)
    }
}

/// Tells whether a 2-output DETR export lists its boxes before its logits. Output names decide first,
/// because with exactly 4 classes both tensors end in 4; the shapes decide when the names do not.
fn detr_boxes_come_first(names: [&str; 2], ends_in_4: [bool; 2]) -> bool {
    let is_boxes = |i: usize| {
        let n = names[i].to_ascii_lowercase();
        ends_in_4[i] && (n.contains("box") || n == "dets")
    };
    let is_logits = |i: usize| {
        let n = names[i].to_ascii_lowercase();
        n.contains("logit") || n == "labels"
    };
    let first_is_boxes = is_boxes(0) || (is_logits(1) && ends_in_4[0]);
    let second_is_boxes = is_boxes(1) || (is_logits(0) && ends_in_4[1]);
    if first_is_boxes != second_is_boxes {
        return first_is_boxes;
    }
    ends_in_4[0] && !ends_in_4[1]
}

/// Decodes standard DETR / RT-DETR / RF-DETR `(logits [B, Q, C], pred_boxes [B, Q, 4])` tensors.
#[allow(clippy::too_many_arguments)]
pub fn decode_detr_outputs(
    logits: &[f32],
    boxes: &[f32],
    batch_idx: usize,
    num_queries: usize,
    num_classes: usize,
    classes: &[String],
    conf_floor: f32,
    use_sigmoid: bool,
    xyxy: bool,
) -> Vec<Detection> {
    if num_queries == 0 || num_classes == 0 {
        return Vec::new();
    }
    let mut raw = Vec::new();
    let logit_batch_base = batch_idx * num_queries * num_classes;
    let box_batch_base = batch_idx * num_queries * 4;
    // Classic DETR uses softmax with the last index (num_classes - 1) as "no-object" background.
    let valid_classes = if !use_sigmoid && num_classes == classes.len() + 1 {
        classes.len()
    } else {
        num_classes.min(classes.len())
    };

    for q in 0..num_queries {
        let l_start = logit_batch_base + q * num_classes;
        if l_start + num_classes > logits.len() {
            break;
        }
        let slice = &logits[l_start..l_start + num_classes];
        let (best_ci, best_conf) = if use_sigmoid {
            let mut best_c = 0usize;
            let mut best_p = 0.0_f32;
            for (ci, &v) in slice.iter().take(valid_classes).enumerate() {
                let p = sigmoid(v);
                if p > best_p {
                    best_p = p;
                    best_c = ci;
                }
            }
            (best_c, best_p)
        } else {
            let probs = softmax(slice);
            let mut best_c = 0usize;
            let mut best_p = 0.0_f32;
            for (ci, &p) in probs.iter().take(valid_classes).enumerate() {
                if p > best_p {
                    best_p = p;
                    best_c = ci;
                }
            }
            (best_c, best_p)
        };

        if best_conf < conf_floor {
            continue;
        }
        let b_start = box_batch_base + q * 4;
        if b_start + 4 > boxes.len() {
            break;
        }
        let (x1, y1, x2, y2) = if xyxy {
            (
                boxes[b_start],
                boxes[b_start + 1],
                boxes[b_start + 2],
                boxes[b_start + 3],
            )
        } else {
            let cx = boxes[b_start];
            let cy = boxes[b_start + 1];
            let bw = boxes[b_start + 2];
            let bh = boxes[b_start + 3];
            (cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5)
        };
        let bbox = BoundingBox::new(x1, y1, x2, y2);
        if bbox.area() <= 0.0 {
            continue;
        }
        if let Some(label) = classes.get(best_ci) {
            raw.push(Detection {
                label: label.clone(),
                bbox,
                conf: best_conf,
                attrs: Vec::new(),
            });
        }
    }
    greedy_nms(raw, 0.55)
}

#[allow(clippy::too_many_arguments)]
fn decode_rtdetr_post_outputs(
    labels: &[i64],
    boxes: &[f32],
    scores: &[f32],
    batch_idx: usize,
    num_queries: usize,
    img_w: f32,
    img_h: f32,
    classes: &[String],
    conf_floor: f32,
) -> Vec<Detection> {
    let mut raw = Vec::new();
    let base_q = batch_idx * num_queries;
    let base_b = batch_idx * num_queries * 4;
    for q in 0..num_queries {
        let Some(&conf) = scores.get(base_q + q) else {
            break;
        };
        if conf < conf_floor {
            continue;
        }
        let ci = labels.get(base_q + q).copied().unwrap_or(-1);
        if ci < 0 {
            continue;
        }
        let Some(label) = classes.get(ci as usize) else {
            continue;
        };
        let bi = base_b + q * 4;
        if bi + 4 > boxes.len() {
            break;
        }
        let mut x1 = boxes[bi];
        let mut y1 = boxes[bi + 1];
        let mut x2 = boxes[bi + 2];
        let mut y2 = boxes[bi + 3];
        if x2 > 1.5 || y2 > 1.5 {
            x1 /= img_w.max(1.0);
            y1 /= img_h.max(1.0);
            x2 /= img_w.max(1.0);
            y2 /= img_h.max(1.0);
        }
        let bbox = BoundingBox::new(x1, y1, x2, y2);
        if bbox.area() > 0.0 {
            raw.push(Detection {
                label: label.clone(),
                bbox,
                conf,
                attrs: Vec::new(),
            });
        }
    }
    greedy_nms(raw, 0.55)
}

// ============================================================================
// 2. Crop-Level ONNX Enricher (`onnx-enricher`, e.g. Facial Emotion / Attributes)
// ============================================================================

/// Native Tier-1 ONNX crop enricher (`onnx-enricher`) attaching attribute tags directly onto detector boxes.
pub struct OnnxEnricherRunner {
    manifest: Manifest,
    weight_path: PathBuf,
    picgrep_paths: Option<PicgrepPaths>,
    ep_pref: ExecutionProviderPref,
    batch_size: usize,
    session: Mutex<Option<Session>>,
}

impl OnnxEnricherRunner {
    pub fn new(manifest: Manifest, weight_path: PathBuf, ep_pref: ExecutionProviderPref) -> Self {
        Self {
            manifest,
            weight_path,
            picgrep_paths: None,
            ep_pref,
            batch_size: 16,
            session: Mutex::new(None),
        }
    }

    pub fn with_paths(mut self, paths: PicgrepPaths) -> Self {
        self.picgrep_paths = Some(paths);
        self
    }

    /// Sets how many crops go into one model call at most (default 16).
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    fn classify_crops(
        &self,
        crops: &[DecodedImage],
        conf_floor: f32,
    ) -> Result<Vec<Vec<SceneTag>>, RunnerError> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        let mut guard = self
            .session
            .lock()
            .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
        if guard.is_none() {
            *guard = Some(load_onnx_session(
                &self.weight_path,
                self.picgrep_paths.as_ref(),
                self.ep_pref,
            )?);
        }
        let session = guard.as_mut().unwrap();
        let (tw, th) = self
            .manifest
            .input_size
            .map(|[w, h]| (w, h))
            .unwrap_or((224, 224));

        let mut all_tags = Vec::with_capacity(crops.len());
        for chunk in crops.chunks(self.batch_size) {
            match self.classify_chunk(session, chunk, tw, th, conf_floor) {
                Ok(tags) => all_tags.extend(tags),
                // Many exports have a static batch dimension of 1, or answer with one row per call.
                Err(_) if chunk.len() > 1 => {
                    for crop in chunk {
                        all_tags.extend(self.classify_chunk(
                            session,
                            std::slice::from_ref(crop),
                            tw,
                            th,
                            conf_floor,
                        )?);
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(all_tags)
    }

    fn classify_chunk(
        &self,
        session: &mut Session,
        crops: &[DecodedImage],
        tw: u32,
        th: u32,
        conf_floor: f32,
    ) -> Result<Vec<Vec<SceneTag>>, RunnerError> {
        let labels = if !self.manifest.tags.is_empty() {
            &self.manifest.tags
        } else {
            &self.manifest.classes
        };
        let use_sigmoid = self
            .manifest
            .preprocess
            .activation
            .as_deref()
            .map(|s| s.eq_ignore_ascii_case("sigmoid"))
            .unwrap_or(false);

        let b = crops.len();
        let mut tensor = Array4::<f32>::zeros((b, 3, th as usize, tw as usize));
        for (bi, crop) in crops.iter().enumerate() {
            let rgb = resize_rgb(crop, tw, th)?;
            fill_image(&mut tensor, bi, &rgb, tw, th, &self.manifest.preprocess);
        }
        let input_val = Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
        let outputs = session
            .run(ort::inputs![input_val])
            .map_err(|e| RunnerError::Onnx(e.to_string()))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| RunnerError::Onnx(e.to_string()))?;
        let mut all_tags = Vec::with_capacity(b);
        for slice in class_rows(shape, data, b)? {
            let probs: Vec<f32> = if use_sigmoid {
                slice.iter().map(|&x| sigmoid(x)).collect()
            } else {
                softmax(slice)
            };
            let mut tags = Vec::new();
            for (ci, &p) in probs.iter().enumerate() {
                if p >= conf_floor {
                    if let Some(tag) = labels.get(ci) {
                        tags.push(SceneTag {
                            tag: tag.clone(),
                            conf: p,
                        });
                    }
                }
            }
            all_tags.push(tags);
        }
        Ok(all_tags)
    }
}

impl Runner for OnnxEnricherRunner {
    fn package_id(&self) -> &str {
        &self.manifest.id
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        _prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        let owned: Vec<DecodedImage> = batch.iter().map(|img| (*img).clone()).collect();
        let per_img = self.classify_crops(&owned, conf_floor)?;
        Ok(per_img
            .into_iter()
            .map(|scene_tags| InferenceOutput {
                scene_tags,
                ..Default::default()
            })
            .collect())
    }

    fn enrich_detections(
        &self,
        img: &DecodedImage,
        detections: &mut [Detection],
        conf_floor: f32,
    ) -> Result<(), RunnerError> {
        if detections.is_empty() {
            return Ok(());
        }
        let mut crops = Vec::with_capacity(detections.len());
        let mut indices = Vec::with_capacity(detections.len());
        for (i, det) in detections.iter().enumerate() {
            if det.bbox.area() > 0.0 {
                crops.push(crop_rgb(img, det.bbox));
                indices.push(i);
            }
        }
        let use_sigmoid = self
            .manifest
            .preprocess
            .activation
            .as_deref()
            .map(|s| s.eq_ignore_ascii_case("sigmoid"))
            .unwrap_or(false);
        // Discrete attributes attached onto detections should respect the pack's `default_conf`
        // rather than emitting noisy near-uniform classes at `cache_conf_floor` (0.15).
        let attr_threshold = self.manifest.default_conf.max(conf_floor);
        let tag_lists = self.classify_crops(&crops, attr_threshold)?;
        for (idx, mut tags) in indices.into_iter().zip(tag_lists) {
            tags.sort_by(|a, b| b.conf.total_cmp(&a.conf));
            if !use_sigmoid {
                // Single-label softmax enricher (e.g. face/emotion): emit only top-1 non-contradictory class.
                tags.truncate(1);
            }
            for st in tags {
                if !detections[idx].attrs.contains(&st.tag) {
                    detections[idx].attrs.push(st.tag);
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// 3. Semantic & Instance Segmentation (`onnx-seg`: SegFormer, MediaPipe, YOLO-Seg)
// ============================================================================

/// Native Tier-1 ONNX segmentation runner (`onnx-seg`) supporting:
/// - Semantic segmentation maps `[B, C, H, W]` (SegFormer, DeepLab)
/// - Binary foreground segmentation `[B, 1, H, W]` / `[B, H, W, 1]` (MediaPipe Selfie Segmentation)
/// - Instance segmentation (`YOLO-Seg`: `[B, 4+C+32, N]` + proto `[B, 32, Mh, Mw]`)
pub struct OnnxSegRunner {
    manifest: Manifest,
    weight_path: PathBuf,
    picgrep_paths: Option<PicgrepPaths>,
    ep_pref: ExecutionProviderPref,
    session: Mutex<Option<Session>>,
}

impl OnnxSegRunner {
    pub fn new(manifest: Manifest, weight_path: PathBuf, ep_pref: ExecutionProviderPref) -> Self {
        Self {
            manifest,
            weight_path,
            picgrep_paths: None,
            ep_pref,
            session: Mutex::new(None),
        }
    }

    pub fn with_paths(mut self, paths: PicgrepPaths) -> Self {
        self.picgrep_paths = Some(paths);
        self
    }
}

impl Runner for OnnxSegRunner {
    fn package_id(&self) -> &str {
        &self.manifest.id
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        _prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let mut guard = self
            .session
            .lock()
            .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
        if guard.is_none() {
            *guard = Some(load_onnx_session(
                &self.weight_path,
                self.picgrep_paths.as_ref(),
                self.ep_pref,
            )?);
        }
        let session = guard.as_mut().unwrap();
        let (tw, th) = self
            .manifest
            .input_size
            .map(|[w, h]| (w, h))
            .unwrap_or((512, 512));
        let labels = if !self.manifest.classes.is_empty() {
            &self.manifest.classes
        } else {
            &self.manifest.tags
        };

        let mut results = Vec::with_capacity(batch.len());
        for img in batch {
            let rgb = resize_rgb(img, tw, th)?;
            let mut tensor = Array4::<f32>::zeros((1, 3, th as usize, tw as usize));
            fill_image(&mut tensor, 0, &rgb, tw, th, &self.manifest.preprocess);
            let input_val =
                Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let outputs = session
                .run(ort::inputs![input_val])
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;

            if outputs.len() >= 2 {
                // YOLO-Seg 2-output instance segmentation: dets [1, 4+C+M, N], protos [1, M, Mh, Mw]
                let (d_shape, d_data) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?;
                let (p_shape, p_data) = outputs[1]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?;
                let d_dims: Vec<usize> = d_shape.iter().map(|&x| x as usize).collect();
                let p_dims: Vec<usize> = p_shape.iter().map(|&x| x as usize).collect();
                let out = decode_yolo_seg_outputs(
                    &d_dims, d_data, &p_dims, p_data, labels, tw as f32, th as f32, conf_floor,
                );
                results.push(out);
            } else {
                // Semantic / Binary segmentation map: [1, C, H, W] or [1, H, W, C]
                let (shape, data) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?;
                let dims: Vec<usize> = shape.iter().map(|&x| x as usize).collect();
                let out = decode_semantic_seg_map(&dims, data, labels, conf_floor);
                results.push(out);
            }
        }
        Ok(results)
    }
}

/// Decodes a semantic (`[1, C, H, W]`) or binary foreground (`[1, 1, H, W]` / `[1, H, W, 1]`) segmentation map
/// into per-class area coverage `SceneTag`s (`conf` = pixel fraction in `[0, 1]`) and tight `Detection` boxes.
pub fn decode_semantic_seg_map(
    dims: &[usize],
    data: &[f32],
    labels: &[String],
    min_coverage: f32,
) -> InferenceOutput {
    if dims.len() != 4 {
        return InferenceOutput::default();
    }
    // Detect NHWC (e.g. MediaPipe [1, H, W, 1] or [1, H, W, C]) vs standard ONNX NCHW [1, C, H, W].
    let is_nhwc = (dims[3] == 1 && dims[1] > 1 && dims[2] > 1)
        || (dims[3] == labels.len() && dims[1] != labels.len() && dims[1] >= 4 && dims[2] >= 4);
    let (c, h, w, nhwc) = if is_nhwc {
        (dims[3], dims[1], dims[2], true)
    } else {
        (dims[1], dims[2], dims[3], false)
    };
    if c == 0 || h == 0 || w == 0 {
        return InferenceOutput::default();
    }
    let total_pixels = (h * w) as f32;

    if c == 1 {
        // Binary foreground mask (e.g. MediaPipe Selfie Segmentation)
        let mut fg_count = 0usize;
        let mut min_x = w;
        let mut min_y = h;
        let mut max_x = 0usize;
        let mut max_y = 0usize;
        for y in 0..h {
            for x in 0..w {
                let raw = data[y * w + x];
                let prob = if (0.0..=1.0).contains(&raw) {
                    raw
                } else {
                    sigmoid(raw)
                };
                if prob >= 0.5 {
                    fg_count += 1;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                }
            }
        }
        let fg_ratio = fg_count as f32 / total_pixels;
        let bg_ratio = 1.0 - fg_ratio;
        let fg_name = labels
            .first()
            .cloned()
            .unwrap_or_else(|| "foreground".to_string());
        let bg_name = labels
            .get(1)
            .cloned()
            .unwrap_or_else(|| "background".to_string());
        let mut scene_tags = Vec::new();
        let mut detections = Vec::new();
        if fg_ratio >= min_coverage.min(0.05) {
            scene_tags.push(SceneTag {
                tag: fg_name.clone(),
                conf: fg_ratio,
            });
            if fg_count > 0 {
                detections.push(Detection {
                    label: fg_name,
                    bbox: BoundingBox::new(
                        min_x as f32 / w as f32,
                        min_y as f32 / h as f32,
                        (max_x + 1) as f32 / w as f32,
                        (max_y + 1) as f32 / h as f32,
                    ),
                    conf: fg_ratio,
                    attrs: vec![format!("area_{}pct", (fg_ratio * 100.0).round() as u32)],
                });
            }
        }
        if bg_ratio >= min_coverage.min(0.05) {
            scene_tags.push(SceneTag {
                tag: bg_name,
                conf: bg_ratio,
            });
        }
        return InferenceOutput {
            detections,
            scene_tags,
            ..Default::default()
        };
    }

    // Multi-class semantic segmentation: per-pixel argmax across C channels.
    let mut counts = vec![0usize; c];
    let mut bounds = vec![(w, h, 0usize, 0usize); c];
    let hw = h * w;
    for y in 0..h {
        for x in 0..w {
            let mut best_c = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for ch in 0..c {
                let idx = if nhwc {
                    (y * w + x) * c + ch
                } else {
                    ch * hw + y * w + x
                };
                if let Some(&v) = data.get(idx) {
                    if v > best_v {
                        best_v = v;
                        best_c = ch;
                    }
                }
            }
            counts[best_c] += 1;
            let b = &mut bounds[best_c];
            b.0 = b.0.min(x);
            b.1 = b.1.min(y);
            b.2 = b.2.max(x);
            b.3 = b.3.max(y);
        }
    }

    let floor = min_coverage.clamp(0.01, 1.0);
    let mut scene_tags = Vec::new();
    let mut detections = Vec::new();
    for (ci, &cnt) in counts.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        let ratio = cnt as f32 / total_pixels;
        if ratio < floor {
            continue;
        }
        let Some(label) = labels.get(ci) else {
            continue;
        };
        scene_tags.push(SceneTag {
            tag: label.clone(),
            conf: ratio,
        });
        let (x1, y1, x2, y2) = bounds[ci];
        detections.push(Detection {
            label: label.clone(),
            bbox: BoundingBox::new(
                x1 as f32 / w as f32,
                y1 as f32 / h as f32,
                (x2 + 1) as f32 / w as f32,
                (y2 + 1) as f32 / h as f32,
            ),
            conf: ratio,
            attrs: vec![format!("area_{}pct", (ratio * 100.0).round() as u32)],
        });
    }
    scene_tags.sort_by(|a, b| b.conf.total_cmp(&a.conf));
    InferenceOutput {
        detections,
        scene_tags,
        ..Default::default()
    }
}

/// `greedy_nms` for detections that carry the index of their proposal.
fn greedy_nms_with_index(
    mut proposals: Vec<(usize, Detection)>,
    iou_threshold: f32,
) -> Vec<(usize, Detection)> {
    proposals.sort_by(|(_, a), (_, b)| {
        b.conf
            .total_cmp(&a.conf)
            .then_with(|| a.label.cmp(&b.label))
            .then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1))
            .then_with(|| a.bbox.y1.total_cmp(&b.bbox.y1))
    });
    let mut kept: Vec<(usize, Detection)> = Vec::new();
    for (i, det) in proposals {
        let suppressed = kept
            .iter()
            .any(|(_, k)| k.label == det.label && k.bbox.iou(&det.bbox) >= iou_threshold);
        if !suppressed {
            kept.push((i, det));
        }
    }
    kept
}

/// Decodes YOLO-Seg 2-output tensors (`[1, 4+C+M, N]` + proto `[1, M, Mh, Mw]`).
#[allow(clippy::too_many_arguments)]
pub fn decode_yolo_seg_outputs(
    det_dims: &[usize],
    det_data: &[f32],
    proto_dims: &[usize],
    proto_data: &[f32],
    classes: &[String],
    input_w: f32,
    input_h: f32,
    conf_floor: f32,
) -> InferenceOutput {
    if det_dims.len() != 3 || proto_dims.len() != 4 {
        return InferenceOutput::default();
    }
    let mask_dim = proto_dims[1];
    let mh = proto_dims[2];
    let mw = proto_dims[3];
    let c = classes.len();
    let expected_ch = 4 + c + mask_dim;
    let channels_first = det_dims[1] == expected_ch;
    let n = if channels_first {
        det_dims[2]
    } else {
        det_dims[1]
    };
    let get = |ch: usize, i: usize| -> f32 {
        if channels_first {
            det_data.get(ch * n + i).copied().unwrap_or(0.0)
        } else {
            det_data.get(i * det_dims[2] + ch).copied().unwrap_or(0.0)
        }
    };

    let mut raw = Vec::new();
    for i in 0..n {
        let mut best_c = 0usize;
        let mut best_p = 0.0_f32;
        for ci in 0..c {
            let p = get(4 + ci, i);
            if p > best_p {
                best_p = p;
                best_c = ci;
            }
        }
        if best_p < conf_floor {
            continue;
        }
        let cx = get(0, i);
        let cy = get(1, i);
        let bw = get(2, i);
        let bh = get(3, i);
        let bbox = BoundingBox::new(
            (cx - bw * 0.5) / input_w.max(1.0),
            (cy - bh * 0.5) / input_h.max(1.0),
            (cx + bw * 0.5) / input_w.max(1.0),
            (cy + bh * 0.5) / input_h.max(1.0),
        );
        if bbox.area() <= 0.0 {
            continue;
        }
        raw.push((
            i,
            Detection {
                label: classes[best_c].clone(),
                bbox,
                conf: best_p,
                attrs: Vec::new(),
            },
        ));
    }

    // Masks are measured after NMS only: a raw YOLO-Seg head emits many proposals for one object, and
    // each of them would add to the area of its class.
    let mut mask_area_by_class: BTreeMap<String, f32> = BTreeMap::new();
    let mut detections = Vec::new();
    for (i, mut det) in greedy_nms_with_index(raw, 0.45) {
        let bbox = det.bbox;
        // Compute instance mask pixel area inside bbox using prototype dot product.
        let x_start = ((bbox.x1 * mw as f32).floor() as usize).min(mw);
        let x_end = ((bbox.x2 * mw as f32).ceil() as usize).min(mw);
        let y_start = ((bbox.y1 * mh as f32).floor() as usize).min(mh);
        let y_end = ((bbox.y2 * mh as f32).ceil() as usize).min(mh);
        let mut coeffs = Vec::with_capacity(mask_dim);
        for m in 0..mask_dim {
            coeffs.push(get(4 + c + m, i));
        }
        let mut fg = 0usize;
        let mhw = mh * mw;
        for y in y_start..y_end {
            for x in x_start..x_end {
                let mut acc = 0.0_f32;
                let pix = y * mw + x;
                for (m, &coef) in coeffs.iter().enumerate() {
                    acc += coef * proto_data.get(m * mhw + pix).copied().unwrap_or(0.0);
                }
                if sigmoid(acc) >= 0.5 {
                    fg += 1;
                }
            }
        }
        let mask_ratio = if mhw > 0 {
            fg as f32 / mhw as f32
        } else {
            bbox.area()
        };
        *mask_area_by_class.entry(det.label.clone()).or_insert(0.0) += mask_ratio;
        det.attrs
            .push(format!("area_{}pct", (mask_ratio * 100.0).round() as u32));
        detections.push(det);
    }

    let scene_tags = mask_area_by_class
        .into_iter()
        .map(|(tag, area)| SceneTag {
            tag,
            conf: area.min(1.0),
        })
        .collect();
    InferenceOutput {
        detections,
        scene_tags,
        ..Default::default()
    }
}

// ============================================================================
// 4. Human Pose & Keypoints (`onnx-pose`: MoveNet & YOLO-Pose)
// ============================================================================

/// Native Tier-1 ONNX human pose runner (`onnx-pose`) supporting MoveNet & YOLO-Pose (17 COCO keypoints).
pub struct OnnxPoseRunner {
    manifest: Manifest,
    weight_path: PathBuf,
    picgrep_paths: Option<PicgrepPaths>,
    ep_pref: ExecutionProviderPref,
    session: Mutex<Option<Session>>,
}

impl OnnxPoseRunner {
    pub fn new(manifest: Manifest, weight_path: PathBuf, ep_pref: ExecutionProviderPref) -> Self {
        Self {
            manifest,
            weight_path,
            picgrep_paths: None,
            ep_pref,
            session: Mutex::new(None),
        }
    }

    pub fn with_paths(mut self, paths: PicgrepPaths) -> Self {
        self.picgrep_paths = Some(paths);
        self
    }
}

impl Runner for OnnxPoseRunner {
    fn package_id(&self) -> &str {
        &self.manifest.id
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        _prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let mut guard = self
            .session
            .lock()
            .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
        if guard.is_none() {
            *guard = Some(load_onnx_session(
                &self.weight_path,
                self.picgrep_paths.as_ref(),
                self.ep_pref,
            )?);
        }
        let session = guard.as_mut().unwrap();
        let (tw, th) = self
            .manifest
            .input_size
            .map(|[w, h]| (w, h))
            .unwrap_or((640, 640));

        let (is_u8_input, nhwc_channels) = session
            .inputs()
            .first()
            .map(|inp| {
                let is_u8 = matches!(
                    inp.dtype().tensor_type(),
                    Some(ort::value::TensorElementType::Uint8)
                );
                let ch = inp.dtype().tensor_shape().and_then(|d| {
                    if d.len() == 4 && (d[3] == 3 || d[3] == 4) {
                        Some(d[3] as usize)
                    } else {
                        None
                    }
                });
                (is_u8, ch)
            })
            .unwrap_or((false, None));

        let mut results = Vec::with_capacity(batch.len());
        for img in batch {
            let letterbox = || {
                letterbox_rgb_with_options(
                    img,
                    tw,
                    th,
                    self.manifest.preprocess.pad_value,
                    self.manifest.preprocess.letterbox_align,
                )
            };
            // MoveNet (uint8) gets the plainly resized image and needs no letterbox at all.
            let mut letterbox_info = None;
            let outputs = if is_u8_input {
                let ch = nhwc_channels.unwrap_or(3);
                let mut buf = Vec::with_capacity((tw * th) as usize * ch);
                let rgb_resized = resize_rgb(img, tw, th)?;
                if ch == 4 {
                    for px in rgb_resized.chunks_exact(3) {
                        buf.push(px[0]);
                        buf.push(px[1]);
                        buf.push(px[2]);
                        buf.push(255u8);
                    }
                } else {
                    buf.extend_from_slice(&rgb_resized);
                }
                let arr = Array4::<u8>::from_shape_vec((1, th as usize, tw as usize, ch), buf)
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?;
                let input_val =
                    Tensor::from_array(arr).map_err(|e| RunnerError::Onnx(e.to_string()))?;
                session
                    .run(ort::inputs![input_val])
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?
            } else {
                let (canvas, lb) = letterbox()?;
                letterbox_info = Some(lb);
                let mut tensor = Array4::<f32>::zeros((1, 3, th as usize, tw as usize));
                fill_image(&mut tensor, 0, &canvas, tw, th, &self.manifest.preprocess);
                let input_val =
                    Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
                session
                    .run(ort::inputs![input_val])
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?
            };
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let dims: Vec<usize> = shape.iter().map(|&x| x as usize).collect();

            let dets = if dims.len() == 4 && dims[2] == 17 && dims[3] == 3 {
                let aspect = img.width as f32 / img.height.max(1) as f32;
                decode_movenet_keypoints_with_aspect(data, conf_floor, aspect)
            } else if dims.len() == 3 {
                let lb = match letterbox_info {
                    Some(lb) => lb,
                    None => letterbox()?.1,
                };
                decode_yolo_pose_outputs(&dims, data, &lb, conf_floor)
            } else {
                Vec::new()
            };

            let mut tag_set: HashMap<String, f32> = HashMap::new();
            for d in &dets {
                for attr in &d.attrs {
                    let e = tag_set.entry(attr.clone()).or_insert(0.0);
                    *e = e.max(d.conf);
                }
            }
            let scene_tags = tag_set
                .into_iter()
                .map(|(tag, conf)| SceneTag { tag, conf })
                .collect();
            results.push(InferenceOutput {
                detections: dets,
                scene_tags,
                ..Default::default()
            });
        }
        Ok(results)
    }
}

/// Derives deterministic, human-queryable pose attributes from 17 COCO keypoints `[(x, y, vis)]` in `[0, 1]`.
///
/// COCO indices: 0=nose, 1=l_eye, 2=r_eye, 5=l_shoulder, 6=r_shoulder,
/// 9=l_wrist, 10=r_wrist, 11=l_hip, 12=r_hip, 13=l_knee, 14=r_knee, 15=l_ankle, 16=r_ankle.
///
/// Assumes a square image; see `derive_pose_attributes_with_aspect` for any other shape.
pub fn derive_pose_attributes(kps: &[(f32, f32, f32)], min_vis: f32) -> Vec<String> {
    derive_pose_attributes_with_aspect(kps, min_vis, 1.0)
}

/// `derive_pose_attributes` for an image with the given `width / height`. Keypoints are normalized by
/// width and height separately, so an x distance has to be scaled before it is compared with a y distance.
pub fn derive_pose_attributes_with_aspect(
    kps: &[(f32, f32, f32)],
    min_vis: f32,
    aspect: f32,
) -> Vec<String> {
    if kps.len() < 17 {
        return Vec::new();
    }
    let vis = |i: usize| kps[i].2 >= min_vis;
    let mut attrs = Vec::new();

    // Facing camera: nose + both eyes visible, eyes horizontally separated (not a collapsed side profile),
    // and nose horizontally positioned near/between the eyes.
    if vis(0) && vis(1) && vis(2) {
        let eye_dx = (kps[1].0 - kps[2].0).abs();
        let eye_min_x = kps[1].0.min(kps[2].0);
        let eye_max_x = kps[1].0.max(kps[2].0);
        let nose_between =
            kps[0].0 >= eye_min_x - eye_dx * 0.5 && kps[0].0 <= eye_max_x + eye_dx * 0.5;
        if eye_dx >= 0.015 && nose_between {
            attrs.push("facing_camera".to_string());
        }
    }

    // Hands up / arms raised (remember y=0 is TOP of image)
    let head_y = if vis(0) {
        Some(kps[0].1)
    } else if vis(1) && vis(2) {
        Some((kps[1].1 + kps[2].1) * 0.5)
    } else {
        None
    };
    let shoulder_y = match (vis(5), vis(6)) {
        (true, true) => Some((kps[5].1 + kps[6].1) * 0.5),
        (true, false) => Some(kps[5].1),
        (false, true) => Some(kps[6].1),
        _ => None,
    };

    let l_wrist_high = vis(9) && head_y.is_some_and(|hy| kps[9].1 < hy);
    let r_wrist_high = vis(10) && head_y.is_some_and(|hy| kps[10].1 < hy);
    if l_wrist_high || r_wrist_high {
        attrs.push("hands_up".to_string());
    }
    if let Some(sy) = shoulder_y {
        if vis(9) && vis(10) && kps[9].1 < sy && kps[10].1 < sy {
            attrs.push("arms_raised".to_string());
        }
    }

    // Standing / sitting / lying / full_body / close_up from shoulder -> hip -> knee -> ankle geometry
    let hip_y = match (vis(11), vis(12)) {
        (true, true) => Some((kps[11].1 + kps[12].1) * 0.5),
        (true, false) => Some(kps[11].1),
        (false, true) => Some(kps[12].1),
        _ => None,
    };
    let knee_y = match (vis(13), vis(14)) {
        (true, true) => Some((kps[13].1 + kps[14].1) * 0.5),
        (true, false) => Some(kps[13].1),
        (false, true) => Some(kps[14].1),
        _ => None,
    };
    let ankle_y = match (vis(15), vis(16)) {
        (true, true) => Some((kps[15].1 + kps[16].1) * 0.5),
        (true, false) => Some(kps[15].1),
        (false, true) => Some(kps[16].1),
        _ => None,
    };

    if shoulder_y.is_some() && hip_y.is_some() && ankle_y.is_some() {
        attrs.push("full_body".to_string());
    } else if shoulder_y.is_some() && hip_y.is_none() && ankle_y.is_none() {
        attrs.push("close_up".to_string());
    }

    if let (Some(sy), Some(hy)) = (shoulder_y, hip_y) {
        let sx = if vis(5) && vis(6) {
            (kps[5].0 + kps[6].0) * 0.5
        } else if vis(5) {
            kps[5].0
        } else {
            kps[6].0
        };
        let hx = if vis(11) && vis(12) {
            (kps[11].0 + kps[12].0) * 0.5
        } else if vis(11) {
            kps[11].0
        } else {
            kps[12].0
        };
        let torso_dy = (hy - sy).abs();
        let torso_dx_norm = (hx - sx).abs();
        let torso_dx = torso_dx_norm * aspect;
        // Lying requires both a horizontal torso AND legs that are not standing vertically beneath the hips
        // (avoids misclassifying a forward-leaning / crouching person as lying).
        let legs_horizontal = match ankle_y {
            Some(ay) => {
                let leg_dy = (ay - hy).abs();
                let full_dy = (ay - sy).abs();
                let ax = if vis(15) && vis(16) {
                    (kps[15].0 + kps[16].0) * 0.5
                } else if vis(15) {
                    kps[15].0
                } else {
                    kps[16].0
                };
                let full_dx = ((ax - sx).abs() * aspect).max(torso_dx);
                leg_dy < torso_dx * 0.75 && full_dx > full_dy * 1.25
            }
            None => true,
        };
        if torso_dx > torso_dy * 1.6 && torso_dx_norm > 0.10 && legs_horizontal {
            attrs.push("lying".to_string());
        } else if let Some(ky) = knee_y {
            let thigh_dy = (ky - hy).abs();
            // Sitting: knees roughly at hip height (small vertical drop vs torso length)
            if torso_dy > 0.05 && thigh_dy < torso_dy * 0.45 {
                attrs.push("sitting".to_string());
            } else if ankle_y.is_some_and(|ay| (ay - hy) > torso_dy * 0.85) {
                attrs.push("standing".to_string());
            }
        }
    }

    attrs
}

/// Decodes MoveNet `[1, 1, 17, 3]` output (`[y, x, score]`) into a `person` Detection with pose attributes.
///
/// Assumes a square image; see `decode_movenet_keypoints_with_aspect` for any other shape.
pub fn decode_movenet_keypoints(data: &[f32], conf_floor: f32) -> Vec<Detection> {
    decode_movenet_keypoints_with_aspect(data, conf_floor, 1.0)
}

/// `decode_movenet_keypoints` for an image with the given `width / height`.
pub fn decode_movenet_keypoints_with_aspect(
    data: &[f32],
    conf_floor: f32,
    aspect: f32,
) -> Vec<Detection> {
    if data.len() < 17 * 3 {
        return Vec::new();
    }
    let mut kps = Vec::with_capacity(17);
    let mut min_x = 1.0_f32;
    let mut min_y = 1.0_f32;
    let mut max_x = 0.0_f32;
    let mut max_y = 0.0_f32;
    let mut vis_count = 0usize;
    let mut score_sum = 0.0_f32;

    for i in 0..17 {
        let y = data[i * 3].clamp(0.0, 1.0);
        let x = data[i * 3 + 1].clamp(0.0, 1.0);
        let s = data[i * 3 + 2];
        kps.push((x, y, s));
        if s >= 0.25 {
            vis_count += 1;
            score_sum += s;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }
    if vis_count < 3 {
        return Vec::new();
    }
    let avg_conf = score_sum / vis_count as f32;
    if avg_conf < conf_floor {
        return Vec::new();
    }
    let pad = 0.03;
    let bbox = BoundingBox::new(min_x - pad, min_y - pad, max_x + pad, max_y + pad);
    let attrs = derive_pose_attributes_with_aspect(&kps, 0.25, aspect);
    vec![Detection {
        label: "person".to_string(),
        bbox,
        conf: avg_conf,
        attrs,
    }]
}

/// Decodes YOLO-Pose `[1, 56, N]` or `[1, N, 56]` (4 bbox + 1 conf + 17*3 keypoints) tensors.
pub fn decode_yolo_pose_outputs(
    dims: &[usize],
    data: &[f32],
    lb: &LetterboxInfo,
    conf_floor: f32,
) -> Vec<Detection> {
    if dims.len() != 3 {
        return Vec::new();
    }
    let channels_first = dims[1] == 56 || dims[1] == 57;
    let stride_ch = if channels_first { dims[1] } else { dims[2] };
    if stride_ch < 56 {
        return Vec::new();
    }
    let n = if channels_first { dims[2] } else { dims[1] };
    let get = |ch: usize, i: usize| -> f32 {
        if channels_first {
            data.get(ch * n + i).copied().unwrap_or(0.0)
        } else {
            data.get(i * stride_ch + ch).copied().unwrap_or(0.0)
        }
    };
    let kp_offset = stride_ch - 51;
    // End-to-end NMS-free YOLO26-Pose emits `[1, 300, 57]` as `[x1, y1, x2, y2, score, class_id, 17*3]`,
    // often already normalized in `[0, 1]`. Classic YOLOv8/v11-Pose emits `[1, 56, 8400]` as `[cx, cy, w, h, score, 17*3]` in pixels.
    let is_e2e_xyxy = stride_ch == 57;
    // The YOLO26-Pose export divides all 51 keypoint values by the input size, visibility included, so
    // the largest visibility is then about 1 / target_w. Decided once for the whole tensor: in a normal
    // 0..1 export, one fully hidden person must not be scaled up.
    let max_vis = (0..n)
        .flat_map(|i| (0..17).map(move |k| (k, i)))
        .map(|(k, i)| get(kp_offset + k * 3 + 2, i))
        .fold(0.0_f32, f32::max);
    let input_w = lb.target_w as f32;
    let vis_is_scaled = is_e2e_xyxy && max_vis > 0.0 && max_vis * input_w <= 1.01;
    let aspect = lb.orig_w as f32 / lb.orig_h.max(1) as f32;

    let mut raw = Vec::new();
    for i in 0..n {
        let conf = get(4, i);
        if conf < conf_floor {
            continue;
        }
        let b0 = get(0, i);
        let b1 = get(1, i);
        let b2 = get(2, i);
        let b3 = get(3, i);
        let is_normalized = is_e2e_xyxy && b2 <= 1.5 && b3 <= 1.5;

        let bbox = if is_e2e_xyxy {
            if is_normalized {
                let (x1, y1) = lb.unmap_point(b0 * lb.target_w as f32, b1 * lb.target_h as f32);
                let (x2, y2) = lb.unmap_point(b2 * lb.target_w as f32, b3 * lb.target_h as f32);
                BoundingBox::new(x1, y1, x2, y2)
            } else {
                let (x1, y1) = lb.unmap_point(b0, b1);
                let (x2, y2) = lb.unmap_point(b2, b3);
                BoundingBox::new(x1, y1, x2, y2)
            }
        } else {
            let (x1, y1) = lb.unmap_point(b0 - b2 * 0.5, b1 - b3 * 0.5);
            let (x2, y2) = lb.unmap_point(b0 + b2 * 0.5, b1 + b3 * 0.5);
            BoundingBox::new(x1, y1, x2, y2)
        };
        if bbox.area() <= 0.0 {
            continue;
        }

        let mut kps = Vec::with_capacity(17);
        for k in 0..17 {
            let kx_raw = get(kp_offset + k * 3, i);
            let ky_raw = get(kp_offset + k * 3 + 1, i);
            let mut kv = get(kp_offset + k * 3 + 2, i);
            if vis_is_scaled && is_normalized {
                kv = (kv * input_w).clamp(0.0, 1.0);
            }
            let (kx, ky) = if is_normalized {
                lb.unmap_point(kx_raw * lb.target_w as f32, ky_raw * lb.target_h as f32)
            } else {
                lb.unmap_point(kx_raw, ky_raw)
            };
            kps.push((kx.clamp(0.0, 1.0), ky.clamp(0.0, 1.0), kv));
        }
        let attrs = derive_pose_attributes_with_aspect(&kps, 0.3, aspect);
        raw.push(Detection {
            label: "person".to_string(),
            bbox,
            conf,
            attrs,
        });
    }
    greedy_nms(raw, 0.45)
}

// ============================================================================
// 5. Multilingual SigLIP / SigLIP 2 (`onnx-siglip`) + Pure-Rust `tokenizer.json`
// ============================================================================

/// BPE merges as `(left id, right id) -> (rank, merged id)`.
type BpeMerges = HashMap<(u32, u32), (u32, u32)>;

/// Pure-Rust Hugging Face `tokenizer.json` loader supporting SentencePiece/Unigram (`▁`) and WordPiece (`##`)
/// vocabularies for multilingual text prompts (English, Thai, Chinese, Japanese, Korean, 100+ languages).
#[derive(Debug, Clone)]
pub struct HfJsonTokenizer {
    vocab: HashMap<String, i64>,
    unk_id: i64,
    eos_id: Option<i64>,
    pad_id: i64,
    max_len: usize,
    use_sp_prefix: bool,
    prepend_sp_prefix: bool,
    max_token_chars: usize,
    /// Empty for vocabularies without merges, which use longest match.
    merges: BpeMerges,
}

impl HfJsonTokenizer {
    /// Parses a Hugging Face `tokenizer.json` string (Unigram, BPE, or WordPiece models).
    pub fn from_json_str(json_str: &str, max_len: usize) -> Result<Self, RunnerError> {
        let root: serde_json::Value = serde_json::from_str(json_str)
            .map_err(|e| RunnerError::Onnx(format!("invalid tokenizer.json: {e}")))?;
        let mut vocab = HashMap::new();
        let mut use_sp_prefix = false;
        let mut max_token_chars = 1usize;

        if let Some(model) = root.get("model") {
            if let Some(arr) = model.get("vocab").and_then(|v| v.as_array()) {
                // Unigram / SentencePiece format: `[["<pad>", 0.0], ["▁hello", -3.2], ...]`
                for (idx, item) in arr.iter().enumerate() {
                    if let Some(tok) = item
                        .as_array()
                        .and_then(|a| a.first())
                        .and_then(|s| s.as_str())
                    {
                        if tok.starts_with('▁') {
                            use_sp_prefix = true;
                        }
                        max_token_chars = max_token_chars.max(tok.chars().count());
                        vocab.insert(tok.to_string(), idx as i64);
                    }
                }
            } else if let Some(obj) = model.get("vocab").and_then(|v| v.as_object()) {
                // BPE / WordPiece format: `{"hello": 123, ...}`
                for (tok, id_val) in obj {
                    if let Some(id) = id_val.as_i64() {
                        if tok.starts_with('▁') {
                            use_sp_prefix = true;
                        }
                        max_token_chars = max_token_chars.max(tok.chars().count());
                        vocab.insert(tok.clone(), id);
                    }
                }
            }
        }
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for entry in added {
                if let (Some(content), Some(id)) = (
                    entry.get("content").and_then(|s| s.as_str()),
                    entry.get("id").and_then(|n| n.as_i64()),
                ) {
                    vocab.insert(content.to_string(), id);
                }
            }
        }

        if vocab.is_empty() {
            return Err(RunnerError::Onnx(
                "tokenizer.json contains no vocabulary entries".into(),
            ));
        }

        let unk_id = vocab
            .get("<unk>")
            .or_else(|| vocab.get("[UNK]"))
            .copied()
            .unwrap_or(0);
        let eos_id = end_token_id(&root, &vocab);
        let pad_id = vocab
            .get("<pad>")
            .or_else(|| vocab.get("[PAD]"))
            .copied()
            .unwrap_or_else(|| eos_id.unwrap_or(0));

        // Gemma / SigLIP 2 uses `normalizer: { "type": "Replace", "pattern": {"String": " "}, "content": "▁" }`
        // which replaces internal spaces with `▁` WITHOUT prepending `▁` at position 0.
        let is_replace_space_only = root
            .get("normalizer")
            .and_then(|n| n.get("type"))
            .and_then(|t| t.as_str())
            == Some("Replace");
        let prepend_sp_prefix = use_sp_prefix && !is_replace_space_only;

        let merges = if use_sp_prefix {
            parse_bpe_merges(&root, &vocab)
        } else {
            HashMap::new()
        };

        Ok(Self {
            vocab,
            unk_id,
            eos_id,
            pad_id,
            max_len: max_len.max(16),
            use_sp_prefix,
            prepend_sp_prefix,
            max_token_chars: max_token_chars.min(32),
            merges,
        })
    }

    pub fn from_file(path: &Path, max_len: usize) -> Result<Self, RunnerError> {
        let raw = fs::read_to_string(path).map_err(|e| {
            RunnerError::Onnx(format!(
                "failed to read tokenizer `{}`: {e}",
                path.display()
            ))
        })?;
        Self::from_json_str(&raw, max_len)
    }

    /// UTF-8 byte fallback (`<0xXX>`) used by Gemma / SigLIP 2 / SentencePiece for rare scripts and emoji.
    fn push_fallback(&self, ch: char, ids: &mut Vec<i64>) {
        let before = ids.len();
        let mut utf8_buf = [0u8; 4];
        for b in ch.encode_utf8(&mut utf8_buf).bytes() {
            if let Some(&id) = self.vocab.get(&format!("<0x{b:02X}>")) {
                ids.push(id);
            }
        }
        if ids.len() == before {
            ids.push(self.unk_id);
        }
    }

    fn encode_longest_match(&self, chars: &[char]) -> Vec<i64> {
        let mut ids = Vec::new();
        let mut i = 0usize;
        while i < chars.len() && ids.len() + 1 < self.max_len {
            let max_end = (i + self.max_token_chars).min(chars.len());
            let matched = (i + 1..=max_end).rev().find_map(|end| {
                let cand: String = chars[i..end].iter().collect();
                self.vocab.get(&cand).map(|&id| (id, end))
            });
            if let Some((id, next_i)) = matched {
                ids.push(id);
                i = next_i;
            } else {
                self.push_fallback(chars[i], &mut ids);
                i += 1;
            }
        }
        ids
    }

    /// Applies the BPE merges, lowest rank first, starting from single characters.
    fn encode_bpe(&self, chars: &[char]) -> Vec<i64> {
        let mut ids = Vec::with_capacity(chars.len());
        // Text far beyond the context length cannot change the result; do not spend time on it.
        for &ch in chars.iter().take(self.max_len * self.max_token_chars) {
            let mut buf = [0u8; 4];
            match self.vocab.get(&*ch.encode_utf8(&mut buf)) {
                Some(&id) => ids.push(id),
                None => self.push_fallback(ch, &mut ids),
            }
        }
        while let Some((_, at, merged)) = ids
            .windows(2)
            .enumerate()
            .filter_map(|(i, w)| {
                let pair = (u32::try_from(w[0]).ok()?, u32::try_from(w[1]).ok()?);
                let &(rank, id) = self.merges.get(&pair)?;
                Some((rank, i, id))
            })
            .min()
        {
            ids[at] = i64::from(merged);
            ids.remove(at + 1);
        }
        ids
    }

    /// Encodes a Unicode prompt (English, Thai, CJK, etc.) into fixed-length `max_len` token IDs.
    pub fn encode(&self, text: &str) -> Vec<i64> {
        let mut ids = Vec::with_capacity(self.max_len);
        let cleaned = text.trim();
        if self.use_sp_prefix {
            // SigLIP was trained on lowercased text and its tokenizer lowercases.
            let cleaned = cleaned.to_lowercase();
            // SentencePiece / Gemma / SigLIP 2 over `▁`-separated Unicode characters: BPE merges when the
            // file has them, otherwise greedy longest match.
            let mut sp = String::with_capacity(cleaned.len() + 8);
            let mut prev_space = self.prepend_sp_prefix;
            for ch in cleaned.chars() {
                if ch.is_whitespace() {
                    prev_space = true;
                } else {
                    if prev_space {
                        sp.push('▁');
                        prev_space = false;
                    }
                    sp.push(ch);
                }
            }
            let chars: Vec<char> = sp.chars().collect();
            ids = if self.merges.is_empty() {
                self.encode_longest_match(&chars)
            } else {
                self.encode_bpe(&chars)
            };
            ids.truncate(self.max_len - 1); // leave room for the end token
        } else {
            // WordPiece / whitespace greedy subword fallback.
            for word in cleaned.split_whitespace() {
                if ids.len() + 1 >= self.max_len {
                    break;
                }
                let lower = word.to_lowercase();
                if let Some(&id) = self.vocab.get(&lower) {
                    ids.push(id);
                    continue;
                }
                let chars: Vec<char> = lower.chars().collect();
                let mut i = 0usize;
                while i < chars.len() && ids.len() + 1 < self.max_len {
                    let max_end = (i + self.max_token_chars).min(chars.len());
                    let mut matched = None;
                    for end in (i + 1..=max_end).rev() {
                        let sub: String = chars[i..end].iter().collect();
                        let key = if i == 0 { sub } else { format!("##{sub}") };
                        if let Some(&id) = self.vocab.get(&key) {
                            matched = Some((id, end));
                            break;
                        }
                    }
                    if let Some((id, next_i)) = matched {
                        ids.push(id);
                        i = next_i;
                    } else {
                        ids.push(self.unk_id);
                        i += 1;
                    }
                }
            }
        }

        if let Some(eos) = self.eos_id {
            if ids.len() < self.max_len {
                ids.push(eos);
            }
        }
        while ids.len() < self.max_len {
            ids.push(self.pad_id);
        }
        ids.truncate(self.max_len);
        ids
    }
}

/// The token that ends every prompt: what the file's own `post_processor` appends, otherwise a token
/// with a usual name. The name alone can mislead: in SigLIP 2 `</s>` is an ordinary token next to the
/// real end token `<eos>`.
fn end_token_id(root: &serde_json::Value, vocab: &HashMap<String, i64>) -> Option<i64> {
    let appended = root
        .pointer("/post_processor/single")
        .and_then(|s| s.as_array())
        .and_then(|template| template.last())
        .and_then(|last| last.pointer("/SpecialToken/id"))
        .and_then(|name| name.as_str());
    let is_special = |name: &str| {
        root.get("added_tokens")
            .and_then(|v| v.as_array())
            .is_some_and(|added| {
                added.iter().any(|t| {
                    t.get("content").and_then(|c| c.as_str()) == Some(name)
                        && t.get("special").and_then(|s| s.as_bool()) == Some(true)
                })
            })
    };
    let usual = ["</s>", "<eos>", "[SEP]"];
    appended
        .into_iter()
        .chain(usual.into_iter().filter(|name| is_special(name)))
        .chain(usual)
        .find_map(|name| vocab.get(name).copied())
}

/// Reads `model.merges` of a BPE `tokenizer.json`, written as `"a b"` strings or `["a", "b"]` pairs.
/// Kept as ids, because SigLIP 2 has about 580,000 of them.
fn parse_bpe_merges(root: &serde_json::Value, vocab: &HashMap<String, i64>) -> BpeMerges {
    let Some(model) = root.get("model") else {
        return HashMap::new();
    };
    let list = match (
        model.get("type").and_then(|t| t.as_str()),
        model.get("merges").and_then(|m| m.as_array()),
    ) {
        (Some("BPE"), Some(list)) => list,
        _ => return HashMap::new(),
    };
    let mut merges = HashMap::with_capacity(list.len());
    let mut merged = String::new();
    for (rank, entry) in list.iter().enumerate() {
        let pair = match entry {
            serde_json::Value::String(s) => s.split_once(' '),
            serde_json::Value::Array(a) => match a.as_slice() {
                [l, r] => l.as_str().zip(r.as_str()),
                _ => None,
            },
            _ => None,
        };
        let Some((left, right)) = pair else {
            continue;
        };
        merged.clear();
        merged.push_str(left);
        merged.push_str(right);
        let id_of = |tok: &str| vocab.get(tok).and_then(|&id| u32::try_from(id).ok());
        if let (Some(l), Some(r), Some(m)) = (id_of(left), id_of(right), id_of(&merged)) {
            merges.entry((l, r)).or_insert((rank as u32, m));
        }
    }
    merges
}

/// Native Tier-1 ONNX Multilingual SigLIP / SigLIP 2 runner (`onnx-siglip`).
pub struct OnnxSiglipRunner {
    manifest: Manifest,
    weight_paths: Vec<PathBuf>,
    picgrep_paths: Option<PicgrepPaths>,
    ep_pref: ExecutionProviderPref,
    vision_session: Mutex<Option<Session>>,
    text_session: Mutex<Option<Session>>,
    tokenizer: Mutex<Option<Arc<HfJsonTokenizer>>>,
    text_cache: Mutex<HashMap<String, Vec<f32>>>,
}

impl OnnxSiglipRunner {
    pub fn new(
        manifest: Manifest,
        weight_paths: Vec<PathBuf>,
        ep_pref: ExecutionProviderPref,
    ) -> Self {
        Self {
            manifest,
            weight_paths,
            picgrep_paths: None,
            ep_pref,
            vision_session: Mutex::new(None),
            text_session: Mutex::new(None),
            tokenizer: Mutex::new(None),
            text_cache: Mutex::new(HashMap::new()),
        }
    }

    pub fn with_paths(mut self, paths: PicgrepPaths) -> Self {
        self.picgrep_paths = Some(paths);
        self
    }

    fn resolve_vision_and_text(&self) -> (Option<&PathBuf>, Option<&PathBuf>) {
        let mut vision = None;
        let mut text = None;
        for (idx, w) in self.manifest.weights.iter().enumerate() {
            let n = w.name.to_ascii_lowercase();
            if n.contains("vision") {
                vision = self.weight_paths.get(idx);
            } else if n.contains("text") {
                text = self.weight_paths.get(idx);
            }
        }
        if vision.is_none() {
            vision = self.weight_paths.first();
        }
        if text.is_none() {
            text = self.weight_paths.get(1);
        }
        (vision, text)
    }

    fn ensure_tokenizer(&self) -> Result<Arc<HfJsonTokenizer>, RunnerError> {
        let mut guard = self
            .tokenizer
            .lock()
            .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
        if let Some(ref tok) = *guard {
            return Ok(Arc::clone(tok));
        }
        let tok_file = self
            .manifest
            .preprocess
            .tokenizer_file
            .as_deref()
            .unwrap_or("tokenizer.json");
        let path = self
            .picgrep_paths
            .as_ref()
            .map(|p| p.package_dir(&self.manifest.id).join(tok_file))
            .ok_or_else(|| {
                RunnerError::Onnx("SigLIP runner missing PicgrepPaths for tokenizer.json".into())
            })?;
        let tok = Arc::new(HfJsonTokenizer::from_file(&path, 64)?);
        *guard = Some(Arc::clone(&tok));
        Ok(tok)
    }

    fn encode_text_prompt(&self, prompt: &str) -> Result<Vec<f32>, RunnerError> {
        if let Ok(cache) = self.text_cache.lock() {
            if let Some(v) = cache.get(prompt) {
                return Ok(v.clone());
            }
        }
        let (_, text_path) = self.resolve_vision_and_text();
        let text_path = text_path.ok_or_else(|| {
            RunnerError::Onnx(format!(
                "SigLIP package `{}` declares no text_model ONNX weight",
                self.manifest.id
            ))
        })?;
        let tokenizer = self.ensure_tokenizer()?;
        let token_ids = tokenizer.encode(prompt);
        let seq_len = token_ids.len();

        let mut guard = self
            .text_session
            .lock()
            .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
        if guard.is_none() {
            *guard = Some(load_onnx_session(
                text_path,
                self.picgrep_paths.as_ref(),
                self.ep_pref,
            )?);
        }
        let session = guard.as_mut().unwrap();
        let input_arr = Array2::from_shape_vec((1, seq_len), token_ids)
            .map_err(|e| RunnerError::Onnx(e.to_string()))?;
        let ids_val =
            Tensor::from_array(input_arr).map_err(|e| RunnerError::Onnx(e.to_string()))?;

        let outputs = if session.inputs().len() >= 2 {
            let mask_arr = Array2::<i64>::ones((1, seq_len));
            let mask_val =
                Tensor::from_array(mask_arr).map_err(|e| RunnerError::Onnx(e.to_string()))?;
            session
                .run(ort::inputs![ids_val, mask_val])
                .map_err(|e| RunnerError::Onnx(e.to_string()))?
        } else {
            session
                .run(ort::inputs![ids_val])
                .map_err(|e| RunnerError::Onnx(e.to_string()))?
        };

        // Prefer pooled `pooler_output` (rank 2 `[1, D]`) if multiple outputs exist.
        let mut best_vec: Option<Vec<f32>> = None;
        for (_, out_val) in outputs.iter() {
            if let Ok((shape, data)) = out_val.try_extract_tensor::<f32>() {
                if shape.len() == 2 {
                    best_vec = Some(data.to_vec());
                    break;
                } else if best_vec.is_none() && shape.len() == 3 {
                    // Mean-pool sequence tokens `[1, S, D]` if no explicit pooler_output
                    let s = shape[1] as usize;
                    let d = shape[2] as usize;
                    if s > 0 && d > 0 {
                        let mut pooled = vec![0.0_f32; d];
                        for t in 0..s {
                            for j in 0..d {
                                pooled[j] += data[t * d + j];
                            }
                        }
                        for v in &mut pooled {
                            *v /= s as f32;
                        }
                        best_vec = Some(pooled);
                    }
                }
            }
        }
        let vec = best_vec.ok_or_else(|| {
            RunnerError::Onnx("SigLIP text model returned no float embedding tensor".into())
        })?;
        let vec = l2_normalize(&vec);
        if let Ok(mut cache) = self.text_cache.lock() {
            cache.insert(prompt.to_string(), vec.clone());
        }
        Ok(vec)
    }

    fn encode_image(&self, img: &DecodedImage) -> Result<Vec<f32>, RunnerError> {
        let (vision_path, _) = self.resolve_vision_and_text();
        let vision_path = vision_path.ok_or_else(|| {
            RunnerError::Onnx(format!(
                "SigLIP package `{}` declares no vision_model ONNX weight",
                self.manifest.id
            ))
        })?;
        let (tw, th) = self
            .manifest
            .input_size
            .map(|[w, h]| (w, h))
            .unwrap_or((224, 224));
        let rgb = resize_rgb(img, tw, th)?;
        let mut tensor = Array4::<f32>::zeros((1, 3, th as usize, tw as usize));
        fill_image(&mut tensor, 0, &rgb, tw, th, &self.manifest.preprocess);

        let mut guard = self
            .vision_session
            .lock()
            .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
        if guard.is_none() {
            *guard = Some(load_onnx_session(
                vision_path,
                self.picgrep_paths.as_ref(),
                self.ep_pref,
            )?);
        }
        let session = guard.as_mut().unwrap();
        let input_val = Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
        let outputs = session
            .run(ort::inputs![input_val])
            .map_err(|e| RunnerError::Onnx(e.to_string()))?;

        let mut best_vec: Option<Vec<f32>> = None;
        for (_, out_val) in outputs.iter() {
            if let Ok((shape, data)) = out_val.try_extract_tensor::<f32>() {
                if shape.len() == 2 {
                    best_vec = Some(data.to_vec());
                    break;
                } else if best_vec.is_none() && shape.len() == 3 {
                    let s = shape[1] as usize;
                    let d = shape[2] as usize;
                    if s > 0 && d > 0 {
                        let mut pooled = vec![0.0_f32; d];
                        for t in 0..s {
                            for j in 0..d {
                                pooled[j] += data[t * d + j];
                            }
                        }
                        for v in &mut pooled {
                            *v /= s as f32;
                        }
                        best_vec = Some(pooled);
                    }
                }
            }
        }
        let vec = best_vec.ok_or_else(|| {
            RunnerError::Onnx("SigLIP vision model returned no float embedding tensor".into())
        })?;
        let vec = l2_normalize(&vec);
        Ok(vec)
    }
}

impl Runner for OnnxSiglipRunner {
    fn package_id(&self) -> &str {
        &self.manifest.id
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        let mut results = Vec::with_capacity(batch.len());
        for img in batch {
            let emb = self.encode_image(img)?;
            let scene_tags = self.score_cached_embedding(&emb, conf_floor, prompts)?;
            results.push(InferenceOutput {
                scene_tags,
                embedding: Some(emb),
                ..Default::default()
            });
        }
        Ok(results)
    }

    fn score_cached_embedding(
        &self,
        embedding: &[f32],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<SceneTag>, RunnerError> {
        let mut tags = Vec::new();
        for prompt in prompts {
            let text_emb = self.encode_text_prompt(prompt)?;
            let cos = cosine_similarity(embedding, &text_emb);
            // Map SigLIP cosine similarity into calibrated [0, 1] confidence (SigLIP typical match range 0.08..0.28).
            let score = sigmoid((cos - 0.10) * 14.0);
            if score >= conf_floor {
                tags.push(SceneTag {
                    tag: prompt.clone(),
                    conf: score,
                });
            }
        }
        Ok(tags)
    }
}

// ============================================================================
// 6. Neural Embedding Extractor (`onnx-embed`: DINOv2 / ArcFace / MobileFaceNet)
// ============================================================================

/// Native Tier-1 ONNX single-encoder embedding runner (`onnx-embed`) for DINOv2 & ArcFace/MobileFaceNet.
pub struct OnnxEmbedRunner {
    manifest: Manifest,
    weight_path: PathBuf,
    picgrep_paths: Option<PicgrepPaths>,
    ep_pref: ExecutionProviderPref,
    batch_size: usize,
    session: Mutex<Option<Session>>,
}

impl OnnxEmbedRunner {
    pub fn new(
        manifest: Manifest,
        weight_path: PathBuf,
        ep_pref: ExecutionProviderPref,
        batch_size: usize,
    ) -> Self {
        Self {
            manifest,
            weight_path,
            picgrep_paths: None,
            ep_pref,
            batch_size: batch_size.max(1),
            session: Mutex::new(None),
        }
    }

    pub fn with_paths(mut self, paths: PicgrepPaths) -> Self {
        self.picgrep_paths = Some(paths);
        self
    }
}

impl Runner for OnnxEmbedRunner {
    fn package_id(&self) -> &str {
        &self.manifest.id
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        _conf_floor: f32,
        _prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let mut guard = self
            .session
            .lock()
            .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
        if guard.is_none() {
            *guard = Some(load_onnx_session(
                &self.weight_path,
                self.picgrep_paths.as_ref(),
                self.ep_pref,
            )?);
        }
        let session = guard.as_mut().unwrap();
        let (tw, th) = self
            .manifest
            .input_size
            .map(|[w, h]| (w, h))
            .unwrap_or((224, 224));

        let mut results = Vec::with_capacity(batch.len());
        for chunk in batch.chunks(self.batch_size) {
            let b = chunk.len();
            let mut tensor = Array4::<f32>::zeros((b, 3, th as usize, tw as usize));
            for (bi, img) in chunk.iter().enumerate() {
                let rgb = resize_rgb(img, tw, th)?;
                fill_image(&mut tensor, bi, &rgb, tw, th, &self.manifest.preprocess);
            }
            let input_val =
                Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let outputs = session
                .run(ort::inputs![input_val])
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;

            // Extract [B, D] pooler output or [B, S, D] CLS token (index 0) for DINOv2.
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let tag_name = self
                .manifest
                .tags
                .first()
                .cloned()
                .unwrap_or_else(|| "embedded".to_string());

            let needed = match shape.len() {
                2 | 3 => shape[1..].iter().map(|&d| d.max(0) as usize).product(),
                _ => 0,
            };
            if matches!(shape.len(), 2 | 3) && (needed == 0 || data.len() < b * needed) {
                return Err(RunnerError::Onnx(format!(
                    "embedding output shape {shape:?} does not hold one vector for each of {b} input image(s)"
                )));
            }

            for bi in 0..b {
                let vec = if shape.len() == 2 {
                    let d = shape[1] as usize;
                    data[bi * d..(bi + 1) * d].to_vec()
                } else if shape.len() == 3 {
                    // CLS token [bi, 0, ..]
                    let s = shape[1] as usize;
                    let d = shape[2] as usize;
                    let start = bi * s * d;
                    data[start..start + d].to_vec()
                } else {
                    Vec::new()
                };
                let vec = if vec.is_empty() {
                    vec
                } else {
                    l2_normalize(&vec)
                };
                results.push(InferenceOutput {
                    scene_tags: vec![SceneTag {
                        tag: tag_name.clone(),
                        conf: 1.0,
                    }],
                    embedding: if vec.is_empty() { None } else { Some(vec) },
                    ..Default::default()
                });
            }
        }
        Ok(results)
    }
}

// ============================================================================
// 7. Regression, Image Quality (IQA) & Depth Scoring (`onnx-score`)
// ============================================================================

/// Native Tier-1 ONNX runner (`onnx-score`) for:
/// - Monocular Depth maps (`DepthAnything V2`: `[B, 1, H, W]` / `[B, H, W]` -> `shallow_depth`, `deep_scene`, `close_subject`)
/// - Continuous regression / IQA / Aesthetic predictors (`[B, 1]` scalar or `[B, 2]` good/bad logits)
pub struct OnnxScoreRunner {
    manifest: Manifest,
    weight_path: PathBuf,
    picgrep_paths: Option<PicgrepPaths>,
    ep_pref: ExecutionProviderPref,
    session: Mutex<Option<Session>>,
}

impl OnnxScoreRunner {
    pub fn new(manifest: Manifest, weight_path: PathBuf, ep_pref: ExecutionProviderPref) -> Self {
        Self {
            manifest,
            weight_path,
            picgrep_paths: None,
            ep_pref,
            session: Mutex::new(None),
        }
    }

    pub fn with_paths(mut self, paths: PicgrepPaths) -> Self {
        self.picgrep_paths = Some(paths);
        self
    }
}

impl Runner for OnnxScoreRunner {
    fn package_id(&self) -> &str {
        &self.manifest.id
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        _prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let mut guard = self
            .session
            .lock()
            .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
        if guard.is_none() {
            *guard = Some(load_onnx_session(
                &self.weight_path,
                self.picgrep_paths.as_ref(),
                self.ep_pref,
            )?);
        }
        let session = guard.as_mut().unwrap();
        let (tw, th) = self
            .manifest
            .input_size
            .map(|[w, h]| (w, h))
            .unwrap_or((224, 224));

        let mut results = Vec::with_capacity(batch.len());
        for img in batch {
            let rgb = resize_rgb(img, tw, th)?;
            let mut tensor = Array4::<f32>::zeros((1, 3, th as usize, tw as usize));
            fill_image(&mut tensor, 0, &rgb, tw, th, &self.manifest.preprocess);
            let input_val =
                Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let outputs = session
                .run(ort::inputs![input_val])
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let dims: Vec<usize> = shape.iter().map(|&x| x as usize).collect();

            let scene_tags = if dims.len() >= 3 && dims.iter().product::<usize>() >= 64 {
                // Spatial depth map (e.g. DepthAnything V2 [1, H, W] or [1, 1, H, W])
                let (h, w) = if dims.len() == 4 {
                    (dims[2], dims[3])
                } else {
                    (dims[1], dims[2])
                };
                decode_depth_map_tags(data, h, w, conf_floor)
            } else {
                decode_score_tags_with_activation(
                    data,
                    &self.manifest.tags,
                    self.manifest.preprocess.score_scale,
                    self.manifest.preprocess.activation.as_deref(),
                    conf_floor,
                )
            };
            results.push(InferenceOutput {
                scene_tags,
                ..Default::default()
            });
        }
        Ok(results)
    }
}

/// Analyzes a monocular depth map (higher values = closer to camera, DepthAnything convention)
/// and emits `close_subject`, `shallow_depth`, and `deep_scene` tags with calibrated confidences.
/// `deep_scene` only means that there is no near subject in the centre; it does not recognise landscapes.
pub fn decode_depth_map_tags(data: &[f32], h: usize, w: usize, conf_floor: f32) -> Vec<SceneTag> {
    if h == 0 || w == 0 || data.len() < h * w {
        return Vec::new();
    }
    let slice = &data[..h * w];
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in slice {
        if v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    let range = max_v - min_v;
    // A constant map says nothing about near and far. (No finite value at all gives a negative range.)
    if range <= (max_v.abs().max(min_v.abs()) * 1e-4).max(1e-6) {
        return Vec::new();
    }

    // Compare center region (foreground subject) vs outer border (background).
    let y0 = h / 4;
    let y1 = (h * 3) / 4;
    let x0 = w / 4;
    let x1 = (w * 3) / 4;
    let mut center_sum = 0.0_f32;
    let mut center_n = 0usize;
    let mut border_sum = 0.0_f32;
    let mut border_n = 0usize;
    for y in 0..h {
        for x in 0..w {
            let norm = (slice[y * w + x] - min_v) / range;
            if y >= y0 && y < y1 && x >= x0 && x < x1 {
                center_sum += norm;
                center_n += 1;
            } else {
                border_sum += norm;
                border_n += 1;
            }
        }
    }
    let center_mean = if center_n > 0 {
        center_sum / center_n as f32
    } else {
        0.5
    };
    let border_mean = if border_n > 0 {
        border_sum / border_n as f32
    } else {
        0.5
    };
    let fg_bg_sep = (center_mean - border_mean).clamp(0.0, 1.0);
    let close_conf = (0.5 + fg_bg_sep * 1.4).clamp(0.0, 1.0);
    let shallow_conf = (fg_bg_sep * 2.2).clamp(0.0, 1.0);
    let deep_conf = (1.0 - shallow_conf).clamp(0.0, 1.0);

    let mut tags = Vec::new();
    if close_conf >= conf_floor && fg_bg_sep >= 0.15 {
        tags.push(SceneTag {
            tag: "close_subject".into(),
            conf: close_conf,
        });
    }
    if shallow_conf >= conf_floor {
        tags.push(SceneTag {
            tag: "shallow_depth".into(),
            conf: shallow_conf,
        });
    }
    if deep_conf >= conf_floor {
        tags.push(SceneTag {
            tag: "deep_scene".into(),
            conf: deep_conf,
        });
    }
    tags
}

/// Decodes continuous regression (`[1]` / `[1, 1]`) or binary quality logits (`[1, 2]`) into `SceneTag`s.
/// A single score is divided by `score_scale` if given, and clamped to `0..1`.
pub fn decode_score_tags(
    data: &[f32],
    labels: &[String],
    score_scale: Option<f32>,
    conf_floor: f32,
) -> Vec<SceneTag> {
    decode_score_tags_with_activation(data, labels, score_scale, None, conf_floor)
}

/// `decode_score_tags` with the manifest's `activation`: `"sigmoid"` maps a single raw score through the
/// sigmoid when there is no `score_scale`. The mapping never depends on the value itself, so a better
/// image cannot get a lower score.
pub fn decode_score_tags_with_activation(
    data: &[f32],
    labels: &[String],
    score_scale: Option<f32>,
    activation: Option<&str>,
    conf_floor: f32,
) -> Vec<SceneTag> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut tags = Vec::new();
    if data.len() == 1 {
        let raw = data[0];
        let norm = if let Some(scale) = score_scale {
            (raw / scale.max(1e-6)).clamp(0.0, 1.0)
        } else if activation.is_some_and(|a| a.eq_ignore_ascii_case("sigmoid")) {
            sigmoid(raw)
        } else {
            raw.clamp(0.0, 1.0)
        };
        let high_tag = labels
            .first()
            .cloned()
            .unwrap_or_else(|| "high_quality".into());
        let low_tag = labels
            .get(1)
            .cloned()
            .unwrap_or_else(|| "low_quality".into());
        if norm >= conf_floor {
            tags.push(SceneTag {
                tag: high_tag,
                conf: norm,
            });
        }
        if 1.0 - norm >= conf_floor {
            tags.push(SceneTag {
                tag: low_tag,
                conf: 1.0 - norm,
            });
        }
    } else {
        let probs = softmax(data);
        for (i, &p) in probs.iter().enumerate() {
            if p >= conf_floor {
                if let Some(tag) = labels.get(i) {
                    tags.push(SceneTag {
                        tag: tag.clone(),
                        conf: p,
                    });
                }
            }
        }
    }
    tags
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detr_decoder_handles_sigmoid_cxcywh_and_softmax_background() {
        let classes = vec!["person".into(), "bicycle".into()];
        // 2 queries, 2 classes, sigmoid cxcywh
        let logits = vec![
            3.0, -2.0, // q0: person (~0.95)
            -3.0, 2.5, // q1: bicycle (~0.92)
        ];
        let boxes = vec![
            0.5, 0.5, 0.4, 0.6, // q0 -> [0.3, 0.2, 0.7, 0.8]
            0.2, 0.5, 0.2, 0.2, // q1 -> [0.1, 0.4, 0.3, 0.6]
        ];
        let dets = decode_detr_outputs(&logits, &boxes, 0, 2, 2, &classes, 0.5, true, false);
        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].label, "person");
        assert!((dets[0].bbox.x1 - 0.3).abs() < 1e-4);
        assert_eq!(dets[1].label, "bicycle");

        // Classic DETR softmax with background at index 2 (num_classes = classes.len() + 1)
        let bg_logits = vec![
            0.1, 0.1, 8.0, // background wins -> suppressed
            5.0, 0.0, 0.0, // person wins
        ];
        let dets_sm = decode_detr_outputs(&bg_logits, &boxes, 0, 2, 3, &classes, 0.5, false, false);
        assert_eq!(dets_sm.len(), 1);
        assert_eq!(dets_sm[0].label, "person");
    }

    #[test]
    fn semantic_seg_decoder_computes_exact_area_coverage_and_mediapipe_binary_mask() {
        // 4x4 image, 2 classes (0=sky top half, 1=road bottom half) in NCHW [1, 2, 4, 4]
        let mut data = vec![0.0_f32; 2 * 16];
        for y in 0..4 {
            for x in 0..4 {
                if y < 2 {
                    data[y * 4 + x] = 5.0; // sky
                } else {
                    data[16 + y * 4 + x] = 5.0; // road
                }
            }
        }
        let labels = vec!["sky".into(), "road".into()];
        let out = decode_semantic_seg_map(&[1, 2, 4, 4], &data, &labels, 0.25);
        assert_eq!(out.scene_tags.len(), 2);
        assert!((out.scene_tags[0].conf - 0.5).abs() < 1e-4);
        assert!(out
            .detections
            .iter()
            .any(|d| d.label == "sky" && d.bbox.y2 <= 0.51));

        // MediaPipe binary selfie mask [1, 4, 4, 1]: center 2x2 is foreground (25% area)
        let mut mp = vec![0.0_f32; 16];
        mp[5] = 0.95;
        mp[6] = 0.95;
        mp[9] = 0.95;
        mp[10] = 0.95;
        let mp_out = decode_semantic_seg_map(
            &[1, 4, 4, 1],
            &mp,
            &["person".into(), "background".into()],
            0.1,
        );
        let person_tag = mp_out
            .scene_tags
            .iter()
            .find(|t| t.tag == "person")
            .unwrap();
        assert!((person_tag.conf - 0.25).abs() < 1e-4);
    }

    #[test]
    fn pose_decoder_derives_hands_up_facing_camera_and_standing_from_movenet() {
        let mut data = vec![0.0_f32; 17 * 3];
        let mut set_kp = |idx: usize, x: f32, y: f32, s: f32| {
            data[idx * 3] = y;
            data[idx * 3 + 1] = x;
            data[idx * 3 + 2] = s;
        };
        set_kp(0, 0.50, 0.20, 0.95); // nose
        set_kp(1, 0.48, 0.18, 0.95); // left_eye
        set_kp(2, 0.52, 0.18, 0.95); // right_eye
        set_kp(5, 0.42, 0.32, 0.95); // left_shoulder
        set_kp(6, 0.58, 0.32, 0.95); // right_shoulder
        set_kp(9, 0.38, 0.10, 0.95); // left_wrist ABOVE nose -> hands_up & arms_raised
        set_kp(10, 0.62, 0.10, 0.95); // right_wrist ABOVE nose
        set_kp(11, 0.45, 0.55, 0.95); // left_hip
        set_kp(12, 0.55, 0.55, 0.95); // right_hip
        set_kp(13, 0.45, 0.75, 0.95); // left_knee
        set_kp(14, 0.55, 0.75, 0.95); // right_knee
        set_kp(15, 0.45, 0.92, 0.95); // left_ankle
        set_kp(16, 0.55, 0.92, 0.95); // right_ankle

        let dets = decode_movenet_keypoints(&data, 0.35);
        assert_eq!(dets.len(), 1);
        let attrs = &dets[0].attrs;
        assert!(attrs.contains(&"facing_camera".into()));
        assert!(attrs.contains(&"hands_up".into()));
        assert!(attrs.contains(&"arms_raised".into()));
        assert!(attrs.contains(&"full_body".into()));
        assert!(attrs.contains(&"standing".into()));
    }

    #[test]
    fn hf_json_tokenizer_encodes_multilingual_thai_and_english_prompts() {
        let tok_json = r#"{
            "model": {
                "type": "Unigram",
                "vocab": [
                    ["<pad>", 0.0],
                    ["<unk>", 0.0],
                    ["</s>", 0.0],
                    ["▁cat", -1.0],
                    ["▁แมว", -1.0],
                    ["▁บน", -1.0],
                    ["▁โซฟา", -1.0]
                ]
            }
        }"#;
        let tok = HfJsonTokenizer::from_json_str(tok_json, 16).unwrap();
        let ids = tok.encode("แมว บน โซฟา");
        assert_eq!(ids.len(), 16);
        assert_eq!(&ids[0..4], &[4, 5, 6, 2]);
        assert_eq!(ids[4], 0);
    }

    #[test]
    fn depth_and_quality_score_decoders_emit_calibrated_tags() {
        // 8x8 depth map with close subject in center (10.0) and far background (1.0)
        let mut depth = vec![1.0_f32; 64];
        for y in 2..6 {
            for x in 2..6 {
                depth[y * 8 + x] = 10.0;
            }
        }
        let d_tags = decode_depth_map_tags(&depth, 8, 8, 0.5);
        assert!(d_tags.iter().any(|t| t.tag == "close_subject"));
        assert!(d_tags.iter().any(|t| t.tag == "shallow_depth"));

        // Continuous regression score 8.5 / 10.0 -> 0.85
        let q_tags = decode_score_tags(
            &[8.5],
            &["aesthetic".into(), "low_aesthetic".into()],
            Some(10.0),
            0.5,
        );
        assert_eq!(q_tags.len(), 1);
        assert_eq!(q_tags[0].tag, "aesthetic");
        assert!((q_tags[0].conf - 0.85).abs() < 1e-4);
    }

    #[test]
    fn hf_json_tokenizer_matches_siglip2_replace_normalizer_and_byte_fallback() {
        // Mirrors onnx-community/siglip2-base-patch16-224-ONNX/tokenizer.json
        let tok_json = r#"{
            "normalizer": { "type": "Replace", "pattern": { "String": " " }, "content": "▁" },
            "model": {
                "type": "BPE",
                "vocab": {
                    "<pad>": 0,
                    "<eos>": 1,
                    "<unk>": 3,
                    "wild": 28155,
                    "▁animals": 8398,
                    "▁in": 575,
                    "▁nature": 4460,
                    "แม": 157273,
                    "ว": 235702,
                    "<0xF0>": 240,
                    "<0x9F>": 159,
                    "<0x90>": 144,
                    "<0xB1>": 177
                }
            }
        }"#;
        let tok = HfJsonTokenizer::from_json_str(tok_json, 16).unwrap();
        let en = tok.encode("wild animals in nature");
        assert_eq!(&en[0..5], &[28155, 8398, 575, 4460, 1]);
        let th = tok.encode("แมว");
        assert_eq!(&th[0..3], &[157273, 235702, 1]);
        // Rare emoji falls back to UTF-8 <0xXX> byte tokens instead of <unk>
        let emoji = tok.encode("🐱");
        assert_eq!(&emoji[0..5], &[240, 159, 144, 177, 1]);
    }

    #[test]
    fn yolo_e2e_6col_and_yolo26_pose_57col_decode_cleanly() {
        use crate::decode::LetterboxInfo;
        use crate::onnx::decode_yolo_output_with_options;
        let lb = LetterboxInfo {
            orig_w: 1024,
            orig_h: 1024,
            target_w: 1024,
            target_h: 1024,
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
        };
        let classes = vec!["doc_title".to_string(), "plain_text".to_string()];
        // [1, 2, 6] DocLayout-YOLO end-to-end NMS-free output
        let doc_data = vec![
            80.0, 50.0, 850.0, 100.0, 0.85, 0.0, // doc_title
            80.0, 400.0, 760.0, 650.0, 0.94, 1.0, // plain_text
        ];
        let dets = decode_yolo_output_with_options(
            &[1, 2, 6],
            &doc_data,
            0,
            &classes,
            &lb,
            0.35,
            0.45,
            false,
        );
        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].label, "plain_text");
        assert_eq!(dets[1].label, "doc_title");

        // [1, 1, 57] YOLO26-Pose normalized xyxy + 17*3 keypoints
        let lb_pose = LetterboxInfo {
            orig_w: 640,
            orig_h: 640,
            target_w: 640,
            target_h: 640,
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
        };
        let mut pose_row = vec![0.0_f32; 57];
        pose_row[0] = 0.2;
        pose_row[1] = 0.1;
        pose_row[2] = 0.8;
        pose_row[3] = 0.95;
        pose_row[4] = 0.92; // conf
        pose_row[5] = 0.0; // class_id = person
                           // Nose (0) + eyes (1,2) + shoulders (5,6) + wrists above nose (9,10)
        for (k, x, y) in [
            (0, 0.5, 0.2),
            (1, 0.47, 0.18),
            (2, 0.53, 0.18),
            (5, 0.42, 0.32),
            (6, 0.58, 0.32),
            (9, 0.38, 0.12),
            (10, 0.62, 0.12),
        ] {
            pose_row[6 + k * 3] = x;
            pose_row[6 + k * 3 + 1] = y;
            pose_row[6 + k * 3 + 2] = 0.95;
        }
        let pose_dets = decode_yolo_pose_outputs(&[1, 1, 57], &pose_row, &lb_pose, 0.30);
        assert_eq!(pose_dets.len(), 1);
        assert_eq!(pose_dets[0].label, "person");
        assert!(pose_dets[0].attrs.contains(&"hands_up".to_string()));
        assert!(pose_dets[0].attrs.contains(&"facing_camera".to_string()));
    }

    #[test]
    fn enricher_crop_handles_edge_touching_boxes_without_panic() {
        use crate::decode::crop_rgb;
        let img = DecodedImage {
            path: PathBuf::from("test.png"),
            width: 100,
            height: 80,
            rgb: vec![128u8; 100 * 80 * 3],
        };
        let c1 = crop_rgb(&img, BoundingBox::new(0.98, 0.98, 1.0, 1.0));
        assert!(c1.width >= 1 && c1.height >= 1);
        let c2 = crop_rgb(&img, BoundingBox::new(0.0, 0.0, 0.02, 0.02));
        assert!(c2.width >= 1 && c2.height >= 1);
        let c3 = crop_rgb(&img, BoundingBox::new(1.0, 1.0, 1.0, 1.0));
        assert!(c3.width >= 1 && c3.height >= 1);
    }

    #[test]
    fn pose_heuristics_reject_side_profile_and_forward_crouch_as_lying() {
        // Real MoveNet keypoints from 10_single_person_pose.jpg (boy crouching in side profile on grass)
        let mut kps = vec![(0.0_f32, 0.0_f32, 0.0_f32); 17];
        kps[0] = (0.414, 0.254, 0.444); // nose left of both eyes
        kps[1] = (0.423, 0.229, 0.416); // l_eye & r_eye overlapping (side profile)
        kps[2] = (0.421, 0.228, 0.305);
        kps[5] = (0.556, 0.320, 0.583); // shoulders
        kps[6] = (0.589, 0.310, 0.335);
        kps[11] = (0.818, 0.512, 0.451); // hips leaning forward
        kps[12] = (0.876, 0.514, 0.441);
        kps[13] = (0.421, 0.653, 0.604); // knees
        kps[14] = (0.535, 0.634, 0.352);
        kps[16] = (0.588, 0.832, 0.498); // ankle firmly below hips
        let attrs = derive_pose_attributes(&kps, 0.25);
        assert!(attrs.contains(&"full_body".to_string()));
        assert!(!attrs.contains(&"lying".to_string()));
        assert!(!attrs.contains(&"facing_camera".to_string()));

        // True horizontal lying person: shoulders, hips, and ankles along a horizontal line
        let mut lying = vec![(0.0_f32, 0.0_f32, 0.0_f32); 17];
        lying[5] = (0.20, 0.60, 0.9);
        lying[6] = (0.22, 0.62, 0.9);
        lying[11] = (0.55, 0.61, 0.9);
        lying[12] = (0.56, 0.63, 0.9);
        lying[15] = (0.88, 0.62, 0.9);
        lying[16] = (0.89, 0.64, 0.9);
        let lying_attrs = derive_pose_attributes(&lying, 0.25);
        assert!(lying_attrs.contains(&"lying".to_string()));
    }
    #[test]
    fn yolo_seg_area_ignores_duplicate_proposals() {
        // Two classes, one mask channel, 10x10 prototype grid that is foreground everywhere.
        let classes = ["box".to_string(), "other".to_string()];
        let protos = vec![1.0_f32; 100];
        let tags_of = |boxes: &[[f32; 4]]| {
            // Rows [cx, cy, w, h, p(box), p(other), mask coefficient] in a 100x100 input.
            let data: Vec<f32> = boxes
                .iter()
                .flat_map(|b| b.iter().copied().chain([0.9, 0.1, 5.0]))
                .collect();
            decode_yolo_seg_outputs(
                &[1, boxes.len(), 7],
                &data,
                &[1, 1, 10, 10],
                &protos,
                &classes,
                100.0,
                100.0,
                0.25,
            )
        };
        let left = [20.0, 50.0, 20.0, 20.0]; // 4% of the image
        let right = [80.0, 50.0, 20.0, 40.0]; // 8%
        for (boxes, count, area) in [
            (vec![left], 1, 0.04),
            (vec![left; 12], 1, 0.04),
            (vec![left, right, left, right], 2, 0.12),
        ] {
            let out = tags_of(&boxes);
            assert_eq!(out.detections.len(), count);
            assert_eq!(out.scene_tags.len(), 1);
            assert_eq!(out.scene_tags[0].tag, "box");
            assert!(
                (out.scene_tags[0].conf - area).abs() < 1e-4,
                "{:?}",
                out.scene_tags
            );
        }
        let out = tags_of(&[left, right]);
        let area_of = |left_half: bool| {
            let d = out
                .detections
                .iter()
                .find(|d| (d.bbox.x1 < 0.5) == left_half);
            d.unwrap().attrs.clone()
        };
        assert_eq!(area_of(true), ["area_4pct"]);
        assert_eq!(area_of(false), ["area_8pct"]);
    }

    #[test]
    fn yolo_pose_visibility_scale_is_decided_for_the_whole_tensor() {
        let lb = LetterboxInfo {
            orig_w: 640,
            orig_h: 640,
            target_w: 640,
            target_h: 640,
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
        };
        let row = |x: f32, vis: f32| {
            let mut r = vec![0.0_f32; 57];
            r[..5].copy_from_slice(&[x, 0.1, x + 0.3, 0.9, 0.9]);
            for (k, kx, ky) in [(0, 0.15, 0.3), (9, 0.05, 0.2), (10, 0.25, 0.2)] {
                r[6 + k * 3..9 + k * 3].copy_from_slice(&[x + kx, ky, vis]);
            }
            r
        };
        let hands_up = |first: f32, second: f32| -> Vec<bool> {
            let data = [row(0.1, first), row(0.6, second)].concat();
            let mut dets = decode_yolo_pose_outputs(&[1, 2, 57], &data, &lb, 0.3);
            dets.sort_by(|a, b| a.bbox.x1.total_cmp(&b.bbox.x1));
            dets.iter()
                .map(|d| d.attrs.contains(&"hands_up".to_string()))
                .collect()
        };
        assert_eq!(hands_up(0.95 / 640.0, 0.1 / 640.0), [true, false]);
        // A normal 0..1 export with one hidden person: 0.001 stays hidden.
        assert_eq!(hands_up(0.95, 0.001), [true, false]);
    }

    #[test]
    fn pose_attributes_do_not_depend_on_the_shape_of_the_canvas() {
        // Torso leaning 45 degrees: shoulder at (100, 100) px, hip at (280, 280) px, ankles hidden.
        let attrs = |w: f32, h: f32| {
            let mut kps = vec![(0.0, 0.0, 0.0); 17];
            kps[5] = (100.0 / w, 100.0 / h, 0.9);
            kps[11] = (280.0 / w, 280.0 / h, 0.9);
            derive_pose_attributes_with_aspect(&kps, 0.25, w / h)
        };
        assert_eq!(attrs(600.0, 1200.0), attrs(1200.0, 600.0));
        assert!(!attrs(600.0, 1200.0).contains(&"lying".to_string()));

        // The decoders pass the shape of the photo on.
        let mut data = vec![0.0_f32; 51];
        for (k, x, y) in [(5, 0.2, 0.1), (6, 0.2, 0.1), (11, 0.5, 0.25)] {
            data[k * 3..k * 3 + 3].copy_from_slice(&[y, x, 0.9]);
        }
        let lying = |dets: Vec<Detection>| dets[0].attrs.contains(&"lying".to_string());
        assert!(lying(decode_movenet_keypoints(&data, 0.3)));
        assert!(!lying(decode_movenet_keypoints_with_aspect(
            &data, 0.3, 0.5
        )));
    }

    #[test]
    fn siglip_tokenizer_ignores_letter_case() {
        let tok = HfJsonTokenizer::from_json_str(
            r#"{"normalizer":{"type":"Replace"},"model":{"type":"BPE","vocab":{"<pad>":0,"<eos>":1,"<unk>":3,"wild":10,"▁animals":11}}}"#,
            16,
        )
        .unwrap();
        assert_eq!(&tok.encode("wild animals")[..3], &[10, 11, 1]);
        assert_eq!(tok.encode("Wild ANIMALS"), tok.encode("wild animals"));
    }

    #[test]
    fn siglip_tokenizer_ends_prompts_with_the_real_end_token() {
        // Like the SigLIP 2 file: `</s>` is an ordinary token, `<eos>` ends the prompt.
        let vocab = r#"{"<pad>":0,"<eos>":1,"<unk>":3,"cat":10,"</s>":213}"#;
        let added = r#"[{"id":1,"content":"<eos>","special":true},{"id":213,"content":"</s>","special":false}]"#;
        let template = r#"{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<eos>","type_id":0}}]}"#;
        for (extra, want) in [
            (format!(r#","post_processor":{template}"#), 1),
            (format!(r#","added_tokens":{added}"#), 1),
            // Nothing in the file decides: the first usual name wins, as before.
            (String::new(), 213),
        ] {
            let json = format!(
                r#"{{"normalizer":{{"type":"Replace"}},"model":{{"type":"BPE","vocab":{vocab}}}{extra}}}"#
            );
            let tok = HfJsonTokenizer::from_json_str(&json, 16).unwrap();
            assert_eq!(&tok.encode("cat")[..3], &[10, want, 0], "{extra}");
        }
    }

    #[test]
    fn siglip_tokenizer_applies_bpe_merges_in_rank_order() {
        // Longest match gives `mood|y`; the merges give `mo|ody`.
        let vocab = r#"{"<pad>":0,"<eos>":1,"<unk>":3,"m":10,"o":11,"d":12,"y":13,"mo":14,"dy":15,"ody":16,"mood":17,"▁mo":18,"<0xC3>":195,"<0xA9>":169}"#;
        for merges in [
            r#"["m o", "d y", "o dy", "mo od", "missing x"]"#,
            r#"[["m","o"], ["d","y"], ["o","dy"], ["mo","od"]]"#,
        ] {
            let json = format!(
                r#"{{"normalizer":{{"type":"Replace"}},"model":{{"type":"BPE","vocab":{vocab},"merges":{merges}}}}}"#
            );
            let tok = HfJsonTokenizer::from_json_str(&json, 16).unwrap();
            assert_eq!(&tok.encode("Moody")[..3], &[14, 16, 1]);
            // Byte fallback still works, and the end token survives a prompt that is too long.
            assert_eq!(&tok.encode("mé")[..4], &[10, 195, 169, 1]);
            let long = tok.encode(&"moody".repeat(1000));
            assert_eq!((long.len(), long[15]), (16, 1));
        }
        let no_merges = format!(
            r#"{{"normalizer":{{"type":"Replace"}},"model":{{"type":"BPE","vocab":{vocab}}}}}"#
        );
        let tok = HfJsonTokenizer::from_json_str(&no_merges, 16).unwrap();
        assert_eq!(&tok.encode("moody")[..3], &[17, 13, 1]);
    }

    #[test]
    fn constant_depth_map_gets_no_depth_tags() {
        for v in [0.0, 1.0, 250.0, f32::NAN] {
            assert!(decode_depth_map_tags(&[v; 64], 8, 8, 0.01).is_empty());
        }
    }

    #[test]
    fn single_score_mapping_is_monotonic_in_every_mode() {
        let labels = ["hi".to_string()];
        for (scale, activation) in [
            (None, None),
            (None, Some("none")),
            (None, Some("sigmoid")),
            (Some(10.0), None),
        ] {
            let confs: Vec<f32> = [-1.0, -0.1, 0.0, 0.1, 1.0, 1.1, 5.0]
                .iter()
                .map(|&raw| {
                    decode_score_tags_with_activation(&[raw], &labels, scale, activation, 0.0)[0]
                        .conf
                })
                .collect();
            assert!(
                confs.windows(2).all(|w| w[0] <= w[1]),
                "{scale:?} {activation:?}: {confs:?}"
            );
        }
    }

    #[test]
    fn detr_output_order_comes_from_names_then_shapes() {
        let first = detr_boxes_come_first;
        assert!(first(["pred_boxes", "logits"], [true, true]));
        assert!(first(["dets", "labels"], [true, true]));
        assert!(!first(["logits", "pred_boxes"], [true, true]));
        assert!(first(["a", "b"], [true, false]));
        assert!(!first(["a", "b"], [false, true]));
        // A name that contradicts the shape does not win.
        assert!(!first(["box_logits", "out"], [false, true]));
    }

    #[test]
    fn class_rows_reads_unflattened_heads_and_rejects_missing_rows() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(
            class_rows(&[2, 3, 1, 1], &data, 2).unwrap(),
            [&data[..3], &data[3..]]
        );
        // [B, T, C] outputs keep reading the first token of each image.
        assert_eq!(class_rows(&[1, 2, 3], &data, 1).unwrap(), [&data[..3]]);
        for shape in [&[1, 3][..], &[2, 0], &[]] {
            assert!(class_rows(shape, &data[..3], 2).is_err(), "{shape:?}");
        }
    }
}
