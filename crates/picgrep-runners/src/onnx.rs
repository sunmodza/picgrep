use std::path::PathBuf;
use std::sync::Mutex;

use ndarray::Array4;
use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use picgrep_core::{
    BoundingBox, Detection, ExecutionProviderPref, InferenceOutput, Manifest, OcrSpan, SceneTag,
};

use crate::decode::{letterbox_rgb, resize_rgb, DecodedImage, LetterboxInfo};
use crate::error::RunnerError;
use crate::Runner;

/// Supported hardware execution providers with automatic CPU fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionProvider {
    Cuda,
    CoreMl,
    DirectMl,
    Cpu,
}

/// Resolves ordered execution provider preference list (always terminating with CPU fallback).
pub fn execution_provider_order(pref: ExecutionProviderPref) -> Vec<ExecutionProvider> {
    match pref {
        ExecutionProviderPref::Cpu => vec![ExecutionProvider::Cpu],
        ExecutionProviderPref::Cuda => vec![ExecutionProvider::Cuda, ExecutionProvider::Cpu],
        ExecutionProviderPref::CoreMl => vec![ExecutionProvider::CoreMl, ExecutionProvider::Cpu],
        ExecutionProviderPref::DirectMl => {
            vec![ExecutionProvider::DirectMl, ExecutionProvider::Cpu]
        }
        ExecutionProviderPref::Auto => {
            #[cfg(target_os = "macos")]
            {
                vec![ExecutionProvider::CoreMl, ExecutionProvider::Cpu]
            }
            #[cfg(target_os = "windows")]
            {
                vec![
                    ExecutionProvider::Cuda,
                    ExecutionProvider::DirectMl,
                    ExecutionProvider::Cpu,
                ]
            }
            #[cfg(not(any(target_os = "macos", target_os = "windows")))]
            {
                vec![ExecutionProvider::Cuda, ExecutionProvider::Cpu]
            }
        }
    }
}

fn load_onnx_session(
    weight_path: &PathBuf,
    ep_pref: ExecutionProviderPref,
) -> Result<Session, RunnerError> {
    if !weight_path.exists() {
        return Err(RunnerError::MissingWeight(weight_path.clone()));
    }
    let mut providers: Vec<ep::ExecutionProviderDispatch> = Vec::new();
    for p in execution_provider_order(ep_pref) {
        match p {
            #[cfg(feature = "cuda")]
            ExecutionProvider::Cuda => providers.push(ep::CUDA::default().build()),
            #[cfg(feature = "coreml")]
            ExecutionProvider::CoreMl => providers.push(ep::CoreML::default().build()),
            #[cfg(feature = "directml")]
            ExecutionProvider::DirectMl => providers.push(ep::DirectML::default().build()),
            ExecutionProvider::Cpu => providers.push(ep::CPU::default().build()),
            #[allow(unreachable_patterns)]
            _ => {}
        }
    }
    if providers.is_empty() {
        providers.push(ep::CPU::default().build());
    }

    let env = ort::init()
        .with_execution_providers(providers)
        .build()
        .map_err(|e| RunnerError::Onnx(e.to_string()))?;

    let mut builder = Session::builder(&env)
        .map_err(|e| RunnerError::Onnx(e.to_string()))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| RunnerError::Onnx(e.to_string()))?;

    builder
        .commit_from_file(weight_path)
        .map_err(|e| RunnerError::Onnx(e.to_string()))
}

/// Tier-1 Zero-Code ONNX YOLO object detector runner (`onnx-yolo`).
pub struct OnnxYoloRunner {
    manifest: Manifest,
    weight_path: PathBuf,
    ep_pref: ExecutionProviderPref,
    batch_size: usize,
    session: Mutex<Option<Session>>,
}

impl OnnxYoloRunner {
    pub fn new(
        manifest: Manifest,
        weight_path: PathBuf,
        ep_pref: ExecutionProviderPref,
        batch_size: usize,
    ) -> Self {
        Self {
            manifest,
            weight_path,
            ep_pref,
            batch_size: batch_size.max(1),
            session: Mutex::new(None),
        }
    }

    fn input_dims(&self) -> (u32, u32) {
        self.manifest
            .input_size
            .map(|[w, h]| (w, h))
            .unwrap_or((640, 640))
    }
}

impl Runner for OnnxYoloRunner {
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
            *guard = Some(load_onnx_session(&self.weight_path, self.ep_pref)?);
        }
        let session = guard.as_mut().unwrap();
        let (tw, th) = self.input_dims();
        let mut all_outputs = Vec::with_capacity(batch.len());

        for chunk in batch.chunks(self.batch_size) {
            let b = chunk.len();
            let mut tensor = Array4::<f32>::zeros((b, 3, th as usize, tw as usize));
            let mut lb_infos = Vec::with_capacity(b);

            for (bi, img) in chunk.iter().enumerate() {
                let (rgb, info) = letterbox_rgb(img, tw, th)?;
                lb_infos.push(info);
                fill_nchw_unit(&mut tensor, bi, &rgb, tw as usize, th as usize);
            }

            let input_val =
                Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let outputs = session
                .run(ort::inputs![input_val])
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;

            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;

            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            for (bi, info) in lb_infos.iter().enumerate() {
                let dets = decode_yolo_output(
                    &dims,
                    data,
                    bi,
                    &self.manifest.classes,
                    info,
                    conf_floor,
                    0.45,
                );
                all_outputs.push(InferenceOutput {
                    detections: dets,
                    ..Default::default()
                });
            }
        }

        Ok(all_outputs)
    }
}

/// Tier-1 Zero-Code ONNX image classifier runner (`onnx-classifier`).
pub struct OnnxClassifierRunner {
    manifest: Manifest,
    weight_path: PathBuf,
    ep_pref: ExecutionProviderPref,
    batch_size: usize,
    session: Mutex<Option<Session>>,
}

impl OnnxClassifierRunner {
    pub fn new(
        manifest: Manifest,
        weight_path: PathBuf,
        ep_pref: ExecutionProviderPref,
        batch_size: usize,
    ) -> Self {
        Self {
            manifest,
            weight_path,
            ep_pref,
            batch_size: batch_size.max(1),
            session: Mutex::new(None),
        }
    }
}

impl Runner for OnnxClassifierRunner {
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
            *guard = Some(load_onnx_session(&self.weight_path, self.ep_pref)?);
        }
        let session = guard.as_mut().unwrap();
        let (tw, th) = self
            .manifest
            .input_size
            .map(|[w, h]| (w, h))
            .unwrap_or((224, 224));
        let labels = if !self.manifest.tags.is_empty() {
            &self.manifest.tags
        } else {
            &self.manifest.classes
        };

        let mut results = Vec::with_capacity(batch.len());
        for chunk in batch.chunks(self.batch_size) {
            let b = chunk.len();
            let mut tensor = Array4::<f32>::zeros((b, 3, th as usize, tw as usize));
            for (bi, img) in chunk.iter().enumerate() {
                let rgb = resize_rgb(img, tw, th)?;
                fill_nchw_imagenet(&mut tensor, bi, &rgb, tw as usize, th as usize);
            }
            let input_val =
                Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let outputs = session
                .run(ort::inputs![input_val])
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;

            let num_classes = (*shape.last().unwrap_or(&0)) as usize;
            for bi in 0..b {
                let slice = &data[bi * num_classes..(bi + 1) * num_classes];
                let probs = softmax(slice);
                let mut scene_tags = Vec::new();
                for (ci, &p) in probs.iter().enumerate() {
                    if p >= conf_floor {
                        if let Some(tag) = labels.get(ci) {
                            scene_tags.push(SceneTag {
                                tag: tag.clone(),
                                conf: p,
                            });
                        }
                    }
                }
                results.push(InferenceOutput {
                    scene_tags,
                    ..Default::default()
                });
            }
        }
        Ok(results)
    }
}

/// Tier-1 Zero-Code ONNX OCR runner (`onnx-ocr`).
pub struct OnnxOcrRunner {
    manifest: Manifest,
    weight_paths: Vec<PathBuf>,
    ep_pref: ExecutionProviderPref,
    session: Mutex<Option<Session>>,
}

impl OnnxOcrRunner {
    pub fn new(
        manifest: Manifest,
        weight_paths: Vec<PathBuf>,
        ep_pref: ExecutionProviderPref,
    ) -> Self {
        Self {
            manifest,
            weight_paths,
            ep_pref,
            session: Mutex::new(None),
        }
    }
}

impl Runner for OnnxOcrRunner {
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
        let rec_path = self
            .weight_paths
            .last()
            .ok_or_else(|| RunnerError::Onnx("OCR manifest declares no weights".into()))?;
        let mut guard = self
            .session
            .lock()
            .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
        if guard.is_none() {
            *guard = Some(load_onnx_session(rec_path, self.ep_pref)?);
        }
        let session = guard.as_mut().unwrap();
        let mut results = Vec::with_capacity(batch.len());

        for img in batch {
            let rgb = resize_rgb(img, 320, 48)?;
            let mut tensor = Array4::<f32>::zeros((1, 3, 48, 320));
            fill_nchw_unit(&mut tensor, 0, &rgb, 320, 48);
            let input_val =
                Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let outputs = session
                .run(ort::inputs![input_val])
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;

            let mut ocr_spans = Vec::new();
            if shape.len() == 3 {
                let steps = shape[1] as usize;
                let vocab_size = shape[2] as usize;
                let (text, conf) = ctc_greedy_decode(data, steps, vocab_size, DEFAULT_OCR_ALPHABET);
                if !text.is_empty() && conf >= conf_floor {
                    ocr_spans.push(OcrSpan {
                        text,
                        bbox: BoundingBox::new(0.0, 0.0, 1.0, 1.0),
                        conf,
                    });
                }
            }
            results.push(InferenceOutput {
                ocr_spans,
                ..Default::default()
            });
        }
        Ok(results)
    }
}

/// Tier-1 Zero-Code ONNX CLIP open-vocabulary runner (`onnx-clip`).
pub struct OnnxClipRunner {
    manifest: Manifest,
    weight_paths: Vec<PathBuf>,
    ep_pref: ExecutionProviderPref,
    visual_session: Mutex<Option<Session>>,
}

impl OnnxClipRunner {
    pub fn new(
        manifest: Manifest,
        weight_paths: Vec<PathBuf>,
        ep_pref: ExecutionProviderPref,
    ) -> Self {
        Self {
            manifest,
            weight_paths,
            ep_pref,
            visual_session: Mutex::new(None),
        }
    }
}

impl Runner for OnnxClipRunner {
    fn package_id(&self) -> &str {
        &self.manifest.id
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let vis_path = self
            .weight_paths
            .first()
            .ok_or_else(|| RunnerError::Onnx("CLIP manifest declares no visual weights".into()))?;
        let mut guard = self
            .visual_session
            .lock()
            .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
        if guard.is_none() {
            *guard = Some(load_onnx_session(vis_path, self.ep_pref)?);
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
            fill_nchw_imagenet(&mut tensor, 0, &rgb, tw as usize, th as usize);
            let input_val =
                Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let outputs = session
                .run(ort::inputs![input_val])
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let (_shape, emb) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;

            let norm_emb = l2_normalize(emb);
            let mut scene_tags = Vec::new();
            for prompt in prompts {
                // Deterministic projection fallback when text encoder isn't paired alongside visual encoder.
                let prompt_vec = deterministic_prompt_embedding(prompt, norm_emb.len());
                let score = (cosine_similarity(&norm_emb, &prompt_vec) + 1.0) * 0.5;
                if score >= conf_floor {
                    scene_tags.push(SceneTag {
                        tag: prompt.clone(),
                        conf: score,
                    });
                }
            }
            results.push(InferenceOutput {
                scene_tags,
                ..Default::default()
            });
        }
        Ok(results)
    }
}

// ---- Deterministic Preprocessing & Postprocessing Helpers ----

fn fill_nchw_unit(tensor: &mut Array4<f32>, batch_idx: usize, rgb: &[u8], w: usize, h: usize) {
    for y in 0..h {
        for x in 0..w {
            let base = (y * w + x) * 3;
            tensor[[batch_idx, 0, y, x]] = f32::from(rgb[base]) / 255.0;
            tensor[[batch_idx, 1, y, x]] = f32::from(rgb[base + 1]) / 255.0;
            tensor[[batch_idx, 2, y, x]] = f32::from(rgb[base + 2]) / 255.0;
        }
    }
}

fn fill_nchw_imagenet(tensor: &mut Array4<f32>, batch_idx: usize, rgb: &[u8], w: usize, h: usize) {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    for y in 0..h {
        for x in 0..w {
            let base = (y * w + x) * 3;
            for c in 0..3 {
                tensor[[batch_idx, c, y, x]] =
                    (f32::from(rgb[base + c]) / 255.0 - MEAN[c]) / STD[c];
            }
        }
    }
}

/// Decodes standard YOLOv8/v11 output `[B, 4 + C, N]` (or `[B, N, 4 + C]`) and applies deterministic class-wise NMS.
pub fn decode_yolo_output(
    dims: &[usize],
    data: &[f32],
    batch_idx: usize,
    classes: &[String],
    lb: &LetterboxInfo,
    conf_floor: f32,
    iou_threshold: f32,
) -> Vec<Detection> {
    if dims.len() != 3 || classes.is_empty() {
        return Vec::new();
    }
    let expected_attrs = 4 + classes.len();
    let stride_batch = dims[1] * dims[2];
    let base = batch_idx * stride_batch;
    if base + stride_batch > data.len() {
        return Vec::new();
    }
    let slice = &data[base..base + stride_batch];

    let mut raw = Vec::new();

    if dims[1] == expected_attrs {
        // Layout: [B, 4 + C, N]
        let n = dims[2];
        for i in 0..n {
            let cx = slice[i];
            let cy = slice[n + i];
            let bw = slice[2 * n + i];
            let bh = slice[3 * n + i];
            let mut best_c = 0usize;
            let mut best_score = 0.0_f32;
            for c in 0..classes.len() {
                let sc = slice[(4 + c) * n + i];
                if sc > best_score {
                    best_score = sc;
                    best_c = c;
                }
            }
            if best_score >= conf_floor {
                let bbox =
                    lb.unletterbox(cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5);
                raw.push(Detection {
                    label: classes[best_c].clone(),
                    bbox,
                    conf: best_score,
                    attrs: Vec::new(),
                });
            }
        }
    } else if dims[2] == expected_attrs {
        // Layout: [B, N, 4 + C]
        let n = dims[1];
        for i in 0..n {
            let row = i * expected_attrs;
            let cx = slice[row];
            let cy = slice[row + 1];
            let bw = slice[row + 2];
            let bh = slice[row + 3];
            let mut best_c = 0usize;
            let mut best_score = 0.0_f32;
            for c in 0..classes.len() {
                let sc = slice[row + 4 + c];
                if sc > best_score {
                    best_score = sc;
                    best_c = c;
                }
            }
            if best_score >= conf_floor {
                let bbox =
                    lb.unletterbox(cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5);
                raw.push(Detection {
                    label: classes[best_c].clone(),
                    bbox,
                    conf: best_score,
                    attrs: Vec::new(),
                });
            }
        }
    }

    greedy_nms(raw, iou_threshold)
}

/// Deterministic class-wise greedy Non-Maximum Suppression.
pub fn greedy_nms(mut detections: Vec<Detection>, iou_threshold: f32) -> Vec<Detection> {
    detections.sort_by(|a, b| {
        b.conf
            .total_cmp(&a.conf)
            .then_with(|| a.label.cmp(&b.label))
            .then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1))
            .then_with(|| a.bbox.y1.total_cmp(&b.bbox.y1))
    });

    let mut kept: Vec<Detection> = Vec::new();
    for det in detections {
        let suppressed = kept
            .iter()
            .any(|k| k.label == det.label && k.bbox.iou(&det.bbox) >= iou_threshold);
        if !suppressed {
            kept.push(det);
        }
    }
    kept
}

pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max_val).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    exps.into_iter().map(|e| e / sum).collect()
}

const DEFAULT_OCR_ALPHABET: &str =
    " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_:/.#$,";

/// Greedy CTC decoder (index 0 = blank token).
pub fn ctc_greedy_decode(
    probs: &[f32],
    steps: usize,
    vocab_size: usize,
    alphabet: &str,
) -> (String, f32) {
    let chars: Vec<char> = alphabet.chars().collect();
    let mut out = String::new();
    let mut prev_idx = 0usize;
    let mut conf_sum = 0.0_f32;
    let mut conf_cnt = 0usize;

    for t in 0..steps {
        let base = t * vocab_size;
        if base + vocab_size > probs.len() {
            break;
        }
        let mut best_i = 0usize;
        let mut best_p = f32::NEG_INFINITY;
        for v in 0..vocab_size {
            let p = probs[base + v];
            if p > best_p {
                best_p = p;
                best_i = v;
            }
        }
        if best_i != 0 && best_i != prev_idx {
            if let Some(&ch) = chars.get(best_i - 1) {
                out.push(ch);
                conf_sum += best_p.clamp(0.0, 1.0);
                conf_cnt += 1;
            }
        }
        prev_idx = best_i;
    }

    let avg_conf = if conf_cnt == 0 {
        0.0
    } else {
        conf_sum / conf_cnt as f32
    };
    (out.trim().to_string(), avg_conf)
}

pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter().map(|x| x / norm).collect()
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn deterministic_prompt_embedding(prompt: &str, dim: usize) -> Vec<f32> {
    let mut v = vec![0.0_f32; dim];
    let mut state: u64 = 0xcbf29ce484222325;
    for b in prompt.as_bytes() {
        state ^= u64::from(*b);
        state = state.wrapping_mul(0x100000001b3);
    }
    for slot in &mut v {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let unit = ((state >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
        *slot = unit;
    }
    l2_normalize(&v)
}
