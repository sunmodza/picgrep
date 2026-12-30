use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use ndarray::{Array2, Array4};
use ort::ep::{self, ExecutionProvider as OrtExecutionProvider};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use picgrep_core::{
    BoundingBox, ColorOrder, Detection, ExecutionProviderPref, InferenceOutput, InputScale,
    Manifest, OcrSpan, PicgrepPaths, PreprocessSpec, SceneTag,
};

use crate::clip_bpe::{ClipBpeTokenizer, CLIP_CONTEXT_LENGTH};

use crate::decode::{
    crop_rgb, letterbox_rgb_with_options, resize_ocr_rec_crop, resize_pad_multiple_32, resize_rgb,
    DecodedImage, LetterboxInfo,
};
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

/// Discovery snapshot of local ONNX Runtime shared libraries.
#[derive(Debug, Clone)]
pub struct RuntimeInfo {
    pub dylib_path: Option<PathBuf>,
    pub searched_paths: Vec<PathBuf>,
    pub preferred_providers: Vec<ExecutionProvider>,
}

/// Full live runtime diagnostics returned for `picgrep doctor`.
#[derive(Debug, Clone)]
pub struct RuntimeDiagnostics {
    pub info: RuntimeInfo,
    pub init_ok: bool,
    pub init_error: Option<String>,
    pub ort_build_info: Option<String>,
    pub ort_version: Option<String>,
    pub available_providers: Vec<String>,
    pub is_windows_system_v17: bool,
}

/// Platform-specific ONNX Runtime shared library filename.
pub fn onnxruntime_lib_name() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "onnxruntime.dll"
    }
    #[cfg(target_os = "macos")]
    {
        "libonnxruntime.dylib"
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        "libonnxruntime.so"
    }
}

/// Searches standard locations for the ONNX Runtime shared library in priority order:
/// 1. `ORT_DYLIB_PATH` environment variable
/// 2. `<PICGREP_HOME>/runtime/<lib>`
/// 3. `<picgrep_exe_dir>/<lib>`
/// 4. OS system library locations (e.g. `C:\Windows\System32\onnxruntime.dll` on Windows 11)
pub fn detect_runtime_info(
    paths: Option<&PicgrepPaths>,
    ep_pref: ExecutionProviderPref,
) -> RuntimeInfo {
    let lib = onnxruntime_lib_name();
    let mut candidates = Vec::new();

    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        if !env_path.trim().is_empty() {
            candidates.push(PathBuf::from(env_path));
        }
    }
    if let Some(p) = paths {
        let rt_dir = p.root().join("runtime");
        candidates.push(rt_dir.join(lib));
        collect_versioned_ort_libs(&rt_dir, &mut candidates);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(lib));
            collect_versioned_ort_libs(dir, &mut candidates);
        }
    }

    #[cfg(target_os = "windows")]
    {
        candidates.push(PathBuf::from(r"C:\Windows\System32\onnxruntime.dll"));
    }
    #[cfg(target_os = "macos")]
    {
        candidates.push(PathBuf::from("/opt/homebrew/lib/libonnxruntime.dylib"));
        candidates.push(PathBuf::from("/usr/local/lib/libonnxruntime.dylib"));
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        candidates.push(PathBuf::from("/usr/lib/libonnxruntime.so"));
        candidates.push(PathBuf::from("/usr/local/lib/libonnxruntime.so"));
        candidates.push(PathBuf::from("/usr/lib/x86_64-linux-gnu/libonnxruntime.so"));
        candidates.push(PathBuf::from(
            "/usr/lib/aarch64-linux-gnu/libonnxruntime.so",
        ));
    }

    let dylib_path = candidates.iter().find(|p| p.is_file()).cloned();
    RuntimeInfo {
        dylib_path,
        searched_paths: candidates,
        preferred_providers: execution_provider_order(ep_pref),
    }
}

fn collect_versioned_ort_libs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let matches_lib = if cfg!(target_os = "macos") {
            name_str.starts_with("libonnxruntime.") && name_str.ends_with(".dylib")
        } else if cfg!(target_os = "windows") {
            name_str.eq_ignore_ascii_case("onnxruntime.dll")
        } else {
            name_str.starts_with("libonnxruntime.so.")
        };
        if matches_lib {
            found.push(entry.path());
        }
    }
    found.sort();
    found.reverse();
    out.extend(found);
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

static ORT_ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();

/// Initializes (once per process) the ONNX Runtime dynamic environment, probing standard library paths.
pub fn get_or_init_ort_env(
    paths: Option<&PicgrepPaths>,
    ep_pref: ExecutionProviderPref,
) -> Result<&'static ort::environment::Environment, RunnerError> {
    let res = ORT_ENV.get_or_init(|| {
        let info = detect_runtime_info(paths, ep_pref);
        let mut providers: Vec<ep::ExecutionProviderDispatch> = Vec::new();
        for p in &info.preferred_providers {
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

        let builder = if let Some(ref dylib) = info.dylib_path {
            ort::init_from(dylib).map_err(|e| {
                format!("failed to load ONNX Runtime library `{}`: {e}", dylib.display())
            })?
        } else {
            ort::init_from(onnxruntime_lib_name()).map_err(|e| {
                format!(
                    "could not locate `{}` ({e}). Set ORT_DYLIB_PATH or place `{}` into `~/.picgrep/runtime/`",
                    onnxruntime_lib_name(),
                    onnxruntime_lib_name()
                )
            })?
        };

        builder
            .with_execution_providers(providers)
            .build()
            .map_err(|e| e.to_string())
    });

    res.as_ref().map_err(|e| RunnerError::Onnx(e.clone()))
}

/// Probes the live ONNX Runtime library version, build info, and available execution providers (`picgrep doctor`).
pub fn probe_runtime_diagnostics(
    paths: Option<&PicgrepPaths>,
    ep_pref: ExecutionProviderPref,
) -> RuntimeDiagnostics {
    let info = detect_runtime_info(paths, ep_pref);
    let init_res = get_or_init_ort_env(paths, ep_pref);

    match init_res {
        Ok(_) => {
            let build_info = ort::info().to_string();
            let ort_version = extract_ort_version(&build_info, info.dylib_path.as_deref());
            let mut available = Vec::new();
            if ep::CPU::is_available().unwrap_or(false) {
                available.push("CPU".to_string());
            }
            #[cfg(feature = "cuda")]
            if ep::CUDA::is_available().unwrap_or(false) {
                available.push("CUDA".to_string());
            }
            #[cfg(feature = "directml")]
            if ep::DirectML::is_available().unwrap_or(false) {
                available.push("DirectML".to_string());
            }
            #[cfg(feature = "coreml")]
            if ep::CoreML::is_available().unwrap_or(false) {
                available.push("CoreML".to_string());
            }

            let is_win_sys = info.dylib_path.as_ref().is_some_and(|p| {
                p.to_string_lossy()
                    .to_ascii_lowercase()
                    .contains("system32\\onnxruntime.dll")
            });
            let is_v17 = ort_version
                .as_deref()
                .is_some_and(|v| v.starts_with("1.17"));

            RuntimeDiagnostics {
                info,
                init_ok: true,
                init_error: None,
                ort_build_info: Some(build_info),
                ort_version,
                available_providers: available,
                is_windows_system_v17: is_win_sys || is_v17,
            }
        }
        Err(e) => RuntimeDiagnostics {
            info,
            init_ok: false,
            init_error: Some(e.to_string()),
            ort_build_info: None,
            ort_version: None,
            available_providers: Vec::new(),
            is_windows_system_v17: false,
        },
    }
}

fn extract_ort_version(build_info: &str, dylib_path: Option<&Path>) -> Option<String> {
    // 1. Check `git-branch=rel-1.xx.x` inside `ort::info()`
    if let Some(rest) = build_info.split("git-branch=").nth(1) {
        let branch = rest.split([',', ' ', '\n']).next().unwrap_or("").trim();
        let cleaned = branch.strip_prefix("rel-").unwrap_or(branch);
        if cleaned.starts_with("1.") || cleaned.starts_with("2.") {
            return Some(cleaned.to_string());
        }
    }
    // 2. Fallback on Windows: scan UTF-16LE `FileVersion` metadata in PE resource section (safe Rust, no `unsafe`)
    if let Some(path) = dylib_path {
        if let Some(v) = scan_pe_utf16_version(path) {
            return Some(v);
        }
    }
    None
}

fn scan_pe_utf16_version(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    let needle: Vec<u8> = "FileVersion\0"
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect();
    let pos = bytes
        .windows(needle.len())
        .position(|w| w == needle.as_slice())?;
    let mut cursor = pos + needle.len();
    // Skip UTF-16LE null padding between key and value
    while cursor + 1 < bytes.len() && bytes[cursor] == 0 && bytes[cursor + 1] == 0 {
        cursor += 2;
    }
    let mut u16s = Vec::new();
    while cursor + 1 < bytes.len() && u16s.len() < 64 {
        let code = u16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
        if code == 0 {
            break;
        }
        u16s.push(code);
        cursor += 2;
    }
    let s = String::from_utf16(&u16s).ok()?;
    if s.trim().is_empty() {
        None
    } else {
        Some(s)
    }
}

pub(crate) fn load_onnx_session(
    weight_path: &Path,
    paths: Option<&PicgrepPaths>,
    ep_pref: ExecutionProviderPref,
) -> Result<Session, RunnerError> {
    if !weight_path.exists() {
        return Err(RunnerError::MissingWeight(weight_path.to_path_buf()));
    }
    let env = get_or_init_ort_env(paths, ep_pref)?;
    let mut builder = Session::builder(env)
        .map_err(|e| RunnerError::Onnx(e.to_string()))?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| RunnerError::Onnx(e.to_string()))?;

    builder
        .commit_from_file(weight_path)
        .map_err(|e| RunnerError::Onnx(e.to_string()))
}

/// Tier-1 Zero-Code ONNX YOLO / YOLOX object detector runner (`onnx-yolo`).
pub struct OnnxYoloRunner {
    manifest: Manifest,
    weight_path: PathBuf,
    picgrep_paths: Option<PicgrepPaths>,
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

    fn input_dims(&self) -> (u32, u32) {
        self.manifest
            .input_size
            .map(|[w, h]| (w, h))
            .unwrap_or((640, 640))
    }

    fn run_chunk(
        session: &mut Session,
        chunk: &[&DecodedImage],
        tw: u32,
        th: u32,
        classes: &[String],
        preprocess: &PreprocessSpec,
        conf_floor: f32,
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        let b = chunk.len();
        let mut tensor = Array4::<f32>::zeros((b, 3, th as usize, tw as usize));
        let mut lb_infos = Vec::with_capacity(b);

        for (bi, img) in chunk.iter().enumerate() {
            let (rgb, info) = letterbox_rgb_with_options(
                img,
                tw,
                th,
                preprocess.pad_value,
                preprocess.letterbox_align,
            )?;
            lb_infos.push(info);
            fill_nchw_configured(
                &mut tensor,
                bi,
                &rgb,
                tw as usize,
                th as usize,
                preprocess.color_order,
                preprocess.scale,
            );
        }

        let input_val = Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
        let outputs = session
            .run(ort::inputs![input_val])
            .map_err(|e| RunnerError::Onnx(e.to_string()))?;

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| RunnerError::Onnx(e.to_string()))?;

        let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let mut out = Vec::with_capacity(b);
        for (bi, info) in lb_infos.iter().enumerate() {
            let dets = decode_yolo_output_with_options(
                &dims,
                data,
                bi,
                classes,
                info,
                conf_floor,
                0.45,
                preprocess.decode_grid,
            );
            out.push(InferenceOutput {
                detections: dets,
                ..Default::default()
            });
        }
        Ok(out)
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
        prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        Ok(self.infer_batch_timed(batch, conf_floor, prompts)?.0)
    }

    fn infer_batch_timed(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        _prompts: &[String],
    ) -> Result<(Vec<InferenceOutput>, f32), RunnerError> {
        if batch.is_empty() {
            return Ok((Vec::new(), 0.0));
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
        let t_infer = std::time::Instant::now();
        let (tw, th) = self.input_dims();
        let mut all_outputs = Vec::with_capacity(batch.len());

        for chunk in batch.chunks(self.batch_size) {
            match Self::run_chunk(
                session,
                chunk,
                tw,
                th,
                &self.manifest.classes,
                &self.manifest.preprocess,
                conf_floor,
            ) {
                Ok(out) => all_outputs.extend(out),
                // Many exported ONNX models have a static batch dimension of 1; gracefully fall back to batch=1.
                Err(_) if chunk.len() > 1 => {
                    for single in chunk {
                        let out = Self::run_chunk(
                            session,
                            &[*single],
                            tw,
                            th,
                            &self.manifest.classes,
                            &self.manifest.preprocess,
                            conf_floor,
                        )?;
                        all_outputs.extend(out);
                    }
                }
                Err(e) => return Err(e),
            }
        }

        let per_img_ms = (t_infer.elapsed().as_secs_f32() * 1000.0) / (batch.len() as f32);
        Ok((all_outputs, per_img_ms))
    }
}

/// Tier-1 Zero-Code ONNX image classifier runner (`onnx-classifier`).
pub struct OnnxClassifierRunner {
    manifest: Manifest,
    weight_path: PathBuf,
    picgrep_paths: Option<PicgrepPaths>,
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
        let labels = if !self.manifest.tags.is_empty() {
            &self.manifest.tags
        } else {
            &self.manifest.classes
        };

        let is_nhwc = session
            .inputs()
            .first()
            .and_then(|inp| inp.dtype().tensor_shape())
            .map(|dims| dims.len() == 4 && dims[3] == 3 && dims[1] != 3)
            .unwrap_or(false);

        let mut results = Vec::with_capacity(batch.len());
        for chunk in batch.chunks(self.batch_size) {
            let b = chunk.len();
            let input_val = if is_nhwc {
                let mut tensor = Array4::<f32>::zeros((b, th as usize, tw as usize, 3));
                let mut nchw_tmp = Array4::<f32>::zeros((1, 3, th as usize, tw as usize));
                for (bi, img) in chunk.iter().enumerate() {
                    let rgb = if self.manifest.preprocess.pad_value == 255 {
                        letterbox_rgb_with_options(
                            img,
                            tw,
                            th,
                            255,
                            self.manifest.preprocess.letterbox_align,
                        )?
                        .0
                    } else {
                        resize_rgb(img, tw, th)?
                    };
                    fill_nchw_preprocess(
                        &mut nchw_tmp,
                        0,
                        &rgb,
                        tw as usize,
                        th as usize,
                        &self.manifest.preprocess,
                        InputScale::Imagenet,
                    );
                    for y in 0..th as usize {
                        for x in 0..tw as usize {
                            tensor[[bi, y, x, 0]] = nchw_tmp[[0, 0, y, x]];
                            tensor[[bi, y, x, 1]] = nchw_tmp[[0, 1, y, x]];
                            tensor[[bi, y, x, 2]] = nchw_tmp[[0, 2, y, x]];
                        }
                    }
                }
                Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?
            } else {
                let mut tensor = Array4::<f32>::zeros((b, 3, th as usize, tw as usize));
                for (bi, img) in chunk.iter().enumerate() {
                    let rgb = if self.manifest.preprocess.pad_value == 255 {
                        letterbox_rgb_with_options(
                            img,
                            tw,
                            th,
                            255,
                            self.manifest.preprocess.letterbox_align,
                        )?
                        .0
                    } else {
                        resize_rgb(img, tw, th)?
                    };
                    fill_nchw_preprocess(
                        &mut tensor,
                        bi,
                        &rgb,
                        tw as usize,
                        th as usize,
                        &self.manifest.preprocess,
                        InputScale::Imagenet,
                    );
                }
                Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?
            };
            let outputs = session
                .run(ort::inputs![input_val])
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| RunnerError::Onnx(e.to_string()))?;

            let num_classes = (*shape.last().unwrap_or(&0)) as usize;
            let act_mode = self
                .manifest
                .preprocess
                .activation
                .as_deref()
                .unwrap_or("softmax")
                .to_ascii_lowercase();
            for bi in 0..b {
                let slice = &data[bi * num_classes..(bi + 1) * num_classes];
                let probs: Vec<f32> = match act_mode.as_str() {
                    "none" | "identity" | "probs" => slice.to_vec(),
                    "sigmoid" => slice.iter().map(|&x| sigmoid(x)).collect(),
                    _ => softmax(slice),
                };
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

/// CTC character dictionary matching official PaddleOCR / RapidOCR `CTCLabelDecode`:
/// - Index `0`: CTC blank token (`None`)
/// - Indices `1..=N`: lines from `ppocr_keys_v1.txt` (each line = 1 character)
/// - Index `N + 1` (when `use_space_char == true`): `' '` (space)
#[derive(Debug, Clone)]
pub struct CtcDictionary {
    /// Entry 0 is `None` (blank); indices `1..` hold decoded characters.
    entries: Vec<Option<char>>,
}

impl CtcDictionary {
    /// Parses a PaddleOCR / RapidOCR `ppocr_keys_v1.txt` dictionary file.
    pub fn from_ppocr_keys_text(raw: &str, use_space_char: bool) -> Self {
        let mut entries = Vec::with_capacity(raw.lines().count() + 2);
        entries.push(None); // index 0 = CTC blank
        for line in raw.split('\n') {
            let clean = line.strip_suffix('\r').unwrap_or(line);
            if let Some(ch) = clean.chars().next() {
                entries.push(Some(ch));
            }
        }
        if use_space_char {
            entries.push(Some(' '));
        }
        Self { entries }
    }

    /// Creates a dictionary from an inline alphabet string (`index 0 = blank`, `1..=N = chars`).
    pub fn from_alphabet(alphabet: &str) -> Self {
        let mut entries = Vec::with_capacity(alphabet.chars().count() + 1);
        entries.push(None);
        for ch in alphabet.chars() {
            entries.push(Some(ch));
        }
        Self { entries }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.len() <= 1
    }

    pub fn get(&self, index: usize) -> Option<char> {
        self.entries.get(index).copied().flatten()
    }

    /// Greedy CTC decode collapsing consecutive identical tokens and dropping index `0` (blank).
    pub fn decode_greedy(&self, probs: &[f32], steps: usize, vocab_size: usize) -> (String, f32) {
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
                if let Some(ch) = self.get(best_i) {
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
}

/// Tier-1 Zero-Code ONNX OCR runner (`onnx-ocr`), supporting both:
/// - 2-stage RapidOCR / PP-OCRv4 (`det.onnx` + `rec.onnx` + `ppocr_keys_v1.txt`):
///   - `det.onnx`: aspect-preserving resize + pad to multiple of 32 + ImageNet normalization -> DBNet boxes
///   - `rec.onnx`: height=48px aspect-preserving resize + right-pad + `[-1.0, 1.0]` symmetric normalization -> CTC decode
/// - 1-stage recognition-only (`rec.onnx`)
pub struct OnnxOcrRunner {
    manifest: Manifest,
    weight_paths: Vec<PathBuf>,
    picgrep_paths: Option<PicgrepPaths>,
    ep_pref: ExecutionProviderPref,
    det_session: Mutex<Option<Session>>,
    rec_session: Mutex<Option<Session>>,
    dict: OnceLock<CtcDictionary>,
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
            picgrep_paths: None,
            ep_pref,
            det_session: Mutex::new(None),
            rec_session: Mutex::new(None),
            dict: OnceLock::new(),
        }
    }

    pub fn with_paths(mut self, paths: PicgrepPaths) -> Self {
        self.picgrep_paths = Some(paths);
        self
    }

    fn dictionary(&self) -> &CtcDictionary {
        self.dict.get_or_init(|| {
            if let (Some(dict_name), Some(paths)) =
                (&self.manifest.preprocess.dict_file, &self.picgrep_paths)
            {
                let dict_path = paths.package_dir(&self.manifest.id).join(dict_name);
                if let Ok(raw) = fs::read_to_string(&dict_path) {
                    return CtcDictionary::from_ppocr_keys_text(
                        &raw,
                        self.manifest.preprocess.use_space_char,
                    );
                }
            }
            CtcDictionary::from_alphabet(DEFAULT_OCR_ALPHABET)
        })
    }

    fn recognize_crop(
        rec_session: &mut Session,
        crop: &DecodedImage,
        dict: &CtcDictionary,
        preprocess: &PreprocessSpec,
        use_rapidocr_rec_defaults: bool,
        conf_floor: f32,
        bbox: BoundingBox,
    ) -> Result<Option<OcrSpan>, RunnerError> {
        let (rgb, canvas_w, canvas_h) = if use_rapidocr_rec_defaults {
            // RapidOCR PP-OCRv4: fixed height 48px preserving aspect ratio + right-pad with 0
            resize_ocr_rec_crop(crop, 48, 320, 1024)?
        } else {
            (resize_rgb(crop, 320, 48)?, 320, 48)
        };
        let scale = if use_rapidocr_rec_defaults && preprocess.scale == InputScale::Unit {
            InputScale::Symmetric
        } else {
            preprocess.scale
        };

        let mut tensor = Array4::<f32>::zeros((1, 3, canvas_h as usize, canvas_w as usize));
        fill_nchw_configured(
            &mut tensor,
            0,
            &rgb,
            canvas_w as usize,
            canvas_h as usize,
            preprocess.color_order,
            scale,
        );
        let input_val = Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
        let outputs = rec_session
            .run(ort::inputs![input_val])
            .map_err(|e| RunnerError::Onnx(e.to_string()))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| RunnerError::Onnx(e.to_string()))?;

        if shape.len() == 3 {
            let steps = shape[1] as usize;
            let vocab_size = shape[2] as usize;
            let (text, conf) = dict.decode_greedy(data, steps, vocab_size);
            if !text.is_empty() && conf >= conf_floor {
                return Ok(Some(OcrSpan { text, bbox, conf }));
            }
        }
        Ok(None)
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
        prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        Ok(self.infer_batch_timed(batch, conf_floor, prompts)?.0)
    }

    fn infer_batch_timed(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        _prompts: &[String],
    ) -> Result<(Vec<InferenceOutput>, f32), RunnerError> {
        if batch.is_empty() {
            return Ok((Vec::new(), 0.0));
        }
        let rec_path = self
            .weight_paths
            .last()
            .ok_or_else(|| RunnerError::Onnx("OCR manifest declares no weights".into()))?;
        let mut rec_guard = self
            .rec_session
            .lock()
            .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
        if rec_guard.is_none() {
            *rec_guard = Some(load_onnx_session(
                rec_path,
                self.picgrep_paths.as_ref(),
                self.ep_pref,
            )?);
        }
        let rec_session = rec_guard.as_mut().unwrap();

        let has_det = self.weight_paths.len() >= 2;
        let mut det_guard = self
            .det_session
            .lock()
            .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
        if has_det && det_guard.is_none() {
            *det_guard = Some(load_onnx_session(
                &self.weight_paths[0],
                self.picgrep_paths.as_ref(),
                self.ep_pref,
            )?);
        }

        let dict = self.dictionary();
        let t_infer = std::time::Instant::now();
        let mut results = Vec::with_capacity(batch.len());
        for img in batch {
            let mut ocr_spans = Vec::new();
            if let Some(det_session) = det_guard.as_mut() {
                // Stage 1: RapidOCR PP-OCRv4 `det.onnx` (multiple-of-32 resize/pad + ImageNet normalization)
                let (rgb, pad_w, pad_h, valid_w, valid_h) = resize_pad_multiple_32(img, 960)?;
                let mut tensor = Array4::<f32>::zeros((1, 3, pad_h as usize, pad_w as usize));
                fill_nchw_configured(
                    &mut tensor,
                    0,
                    &rgb,
                    pad_w as usize,
                    pad_h as usize,
                    self.manifest.preprocess.color_order,
                    InputScale::Imagenet,
                );
                let input_val =
                    Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
                let det_out = det_session
                    .run(ort::inputs![input_val])
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?;
                let (dshape, ddata) = det_out[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?;

                let boxes = if dshape.len() == 4 {
                    extract_dbnet_boxes_valid(
                        ddata,
                        dshape[3] as usize,
                        dshape[2] as usize,
                        valid_w as usize,
                        valid_h as usize,
                        0.3,
                    )
                } else {
                    vec![BoundingBox::new(0.0, 0.0, 1.0, 1.0)]
                };

                for bbox in boxes {
                    let crop = crop_rgb(img, bbox);
                    if let Some(span) = Self::recognize_crop(
                        rec_session,
                        &crop,
                        dict,
                        &self.manifest.preprocess,
                        true,
                        conf_floor,
                        bbox,
                    )? {
                        ocr_spans.push(span);
                    }
                }
            } else if let Some(span) = Self::recognize_crop(
                rec_session,
                img,
                dict,
                &self.manifest.preprocess,
                false,
                conf_floor,
                BoundingBox::new(0.0, 0.0, 1.0, 1.0),
            )? {
                ocr_spans.push(span);
            }
            results.push(InferenceOutput {
                ocr_spans,
                ..Default::default()
            });
        }
        let per_img_ms = (t_infer.elapsed().as_secs_f32() * 1000.0) / (batch.len() as f32);
        Ok((results, per_img_ms))
    }
}

/// Extracts normalized text-region bounding boxes from a DBNet / PP-OCRv4 probability map `[H, W]`.
pub fn extract_dbnet_boxes(
    prob_map: &[f32],
    w: usize,
    h: usize,
    threshold: f32,
) -> Vec<BoundingBox> {
    extract_dbnet_boxes_valid(prob_map, w, h, w, h, threshold)
}

/// Extracts normalized text-region bounding boxes from a padded DBNet probability map `[H, W]`,
/// normalizing coordinates against the unpadded resized region `(valid_w, valid_h)`.
pub fn extract_dbnet_boxes_valid(
    prob_map: &[f32],
    w: usize,
    h: usize,
    valid_w: usize,
    valid_h: usize,
    threshold: f32,
) -> Vec<BoundingBox> {
    if w == 0 || h == 0 || valid_w == 0 || valid_h == 0 || prob_map.len() < w * h {
        return Vec::new();
    }
    let vw = valid_w.min(w);
    let vh = valid_h.min(h);
    let mut visited = vec![false; w * h];
    let mut boxes = Vec::new();
    let mut queue = VecDeque::new();

    for y in 0..vh {
        for x in 0..vw {
            let idx = y * w + x;
            if visited[idx] || prob_map[idx] < threshold {
                continue;
            }
            visited[idx] = true;
            queue.push_back((x, y));
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (x, x, y, y);
            let mut pixels = 0usize;

            while let Some((cx, cy)) = queue.pop_front() {
                pixels += 1;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                let neighbors = [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ];
                for (nx, ny) in neighbors {
                    if nx < vw && ny < vh {
                        let nidx = ny * w + nx;
                        if !visited[nidx] && prob_map[nidx] >= threshold {
                            visited[nidx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            if pixels >= 9 {
                let bw = (max_x - min_x + 1) as f32;
                let bh = (max_y - min_y + 1) as f32;
                // Standard DBNet unclip expansion (unclip_ratio = 1.6): d = area * 1.6 / perimeter
                let unclip_d = (bw * bh * 1.6) / (2.0 * (bw + bh));
                let pad_x = unclip_d.max(bh * 0.65).max(3.0);
                let pad_y = unclip_d.max(bh * 0.50).max(3.0);
                let x1 = ((min_x as f32) - pad_x) / (vw as f32);
                let y1 = ((min_y as f32) - pad_y) / (vh as f32);
                let x2 = ((min_x as f32) + bw + pad_x) / (vw as f32);
                let y2 = ((min_y as f32) + bh + pad_y) / (vh as f32);
                boxes.push(BoundingBox::new(x1, y1, x2, y2));
            }
        }
    }
    boxes
}

/// Tier-1 Zero-Code ONNX CLIP open-vocabulary runner (`onnx-clip`).
/// Open-vocabulary CLIP runner (`onnx-clip`) supporting BOTH real dual-encoder ONNX inference
/// (`vision_model_int8.onnx` + `text_model_int8.onnx` + OpenAI CLIP BPE tokenizer) AND cached
/// 512-dim image embedding re-scoring across new text prompts with zero vision re-inference.
pub struct OnnxClipRunner {
    manifest: Manifest,
    weight_paths: Vec<PathBuf>,
    picgrep_paths: Option<PicgrepPaths>,
    ep_pref: ExecutionProviderPref,
    visual_session: Mutex<Option<Session>>,
    text_session: Mutex<Option<Session>>,
    tokenizer: Mutex<Option<ClipBpeTokenizer>>,
    text_embed_cache: Mutex<HashMap<String, Vec<f32>>>,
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
            picgrep_paths: None,
            ep_pref,
            visual_session: Mutex::new(None),
            text_session: Mutex::new(None),
            tokenizer: Mutex::new(None),
            text_embed_cache: Mutex::new(HashMap::new()),
        }
    }

    pub fn with_paths(mut self, paths: PicgrepPaths) -> Self {
        self.picgrep_paths = Some(paths);
        self
    }

    /// Encodes a natural-language prompt into an L2-normalized CLIP text embedding using the real
    /// `text_model` ONNX graph + BPE tokenizer (cached per prompt), falling back cleanly only when
    /// no text model/vocab is present (e.g. lightweight synthetic unit tests).
    fn encode_text_prompt(&self, prompt: &str, dim_hint: usize) -> Result<Vec<f32>, RunnerError> {
        {
            let cache = self
                .text_embed_cache
                .lock()
                .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
            if let Some(vec) = cache.get(prompt) {
                return Ok(vec.clone());
            }
        }

        let Some(text_path) = self.weight_paths.get(1) else {
            return Ok(deterministic_prompt_embedding(prompt, dim_hint));
        };
        if !text_path.is_file() {
            return Ok(deterministic_prompt_embedding(prompt, dim_hint));
        }

        // Load CLIP BPE tokenizer from package directory (`vocab.json` + `merges.txt`)
        let (input_ids, attention_mask) = {
            let mut tok_guard = self
                .tokenizer
                .lock()
                .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
            if tok_guard.is_none() {
                if let Some(paths) = &self.picgrep_paths {
                    let pkg_dir = paths.package_dir(&self.manifest.id);
                    let vocab = pkg_dir.join("vocab.json");
                    let merges = pkg_dir.join("merges.txt");
                    if vocab.is_file() && merges.is_file() {
                        *tok_guard = Some(ClipBpeTokenizer::from_files(&vocab, &merges)?);
                    }
                }
            }
            let Some(tok) = tok_guard.as_ref() else {
                return Ok(deterministic_prompt_embedding(prompt, dim_hint));
            };
            tok.encode(prompt)
        };

        let mut sess_guard = self
            .text_session
            .lock()
            .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
        if sess_guard.is_none() {
            *sess_guard = Some(load_onnx_session(
                text_path,
                self.picgrep_paths.as_ref(),
                self.ep_pref,
            )?);
        }
        let session = sess_guard.as_mut().unwrap();

        let ids_arr = Array2::from_shape_vec((1, CLIP_CONTEXT_LENGTH), input_ids)
            .map_err(|e| RunnerError::Onnx(e.to_string()))?;
        let mask_arr = Array2::from_shape_vec((1, CLIP_CONTEXT_LENGTH), attention_mask)
            .map_err(|e| RunnerError::Onnx(e.to_string()))?;

        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        let outputs = if input_names.len() >= 2 {
            let id_t = Tensor::from_array(ids_arr).map_err(|e| RunnerError::Onnx(e.to_string()))?;
            let mask_t =
                Tensor::from_array(mask_arr).map_err(|e| RunnerError::Onnx(e.to_string()))?;
            if input_names[0].contains("mask") {
                session.run(ort::inputs![mask_t, id_t])
            } else {
                session.run(ort::inputs![id_t, mask_t])
            }
        } else {
            let id_t = Tensor::from_array(ids_arr).map_err(|e| RunnerError::Onnx(e.to_string()))?;
            session.run(ort::inputs![id_t])
        }
        .map_err(|e| RunnerError::Onnx(e.to_string()))?;

        let emb = extract_clip_2d_embedding(&outputs, "text_embeds")?;
        let norm = l2_normalize(&emb);

        let mut cache = self
            .text_embed_cache
            .lock()
            .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
        cache.insert(prompt.to_string(), norm.clone());
        Ok(norm)
    }

    fn score_prompts_against_embedding(
        &self,
        norm_img_emb: &[f32],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<SceneTag>, RunnerError> {
        let mut scene_tags = Vec::new();
        let has_real_text = self.weight_paths.get(1).is_some_and(|p| p.is_file());
        for prompt in prompts {
            let prompt_vec = self.encode_text_prompt(prompt, norm_img_emb.len())?;
            let raw_cos = cosine_similarity(norm_img_emb, &prompt_vec);
            // Real CLIP cosine similarity lies in ~[0.12, 0.38] for matches; clamp negative to 0.
            let score = if has_real_text {
                raw_cos.clamp(0.0, 1.0)
            } else {
                (raw_cos + 1.0) * 0.5
            };
            if score >= conf_floor {
                scene_tags.push(SceneTag {
                    tag: prompt.clone(),
                    conf: score,
                });
            }
        }
        Ok(scene_tags)
    }
}

/// Extracts the pooled `[1, D]` embedding vector from a CLIP vision/text ONNX output set,
/// preferring named `preferred_name` (`"image_embeds"` / `"text_embeds"`) or the first 2D tensor.
fn extract_clip_2d_embedding(
    outputs: &ort::session::SessionOutputs<'_>,
    preferred_name: &str,
) -> Result<Vec<f32>, RunnerError> {
    if let Some(val) = outputs.get(preferred_name) {
        if let Ok((_shape, data)) = val.try_extract_tensor::<f32>() {
            return Ok(data.to_vec());
        }
    }
    // Prefer any 2D `[1, D]` output tensor (pooled projection) over 3D `last_hidden_state`
    for (_name, val) in outputs.iter() {
        if let Ok((shape, data)) = val.try_extract_tensor::<f32>() {
            if shape.len() == 2 && shape[0] == 1 && shape[1] >= 64 {
                return Ok(data.to_vec());
            }
        }
    }
    let (_shape, data) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| RunnerError::Onnx(e.to_string()))?;
    Ok(data.to_vec())
}

/// Writes RGB8 pixels into NCHW float32 using OpenAI CLIP's exact normalization constants:
/// `mean = [0.48145466, 0.4578275, 0.40821073]`, `std = [0.26862954, 0.26130258, 0.27577711]`.
fn fill_nchw_clip_norm(tensor: &mut Array4<f32>, rgb: &[u8], w: usize, h: usize) {
    const INV_255: f32 = 1.0 / 255.0;
    const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
    const INV_STD: [f32; 3] = [1.0 / 0.268_629_54, 1.0 / 0.261_302_6, 1.0 / 0.275_777_1];
    let hw = w * h;
    let out = tensor.as_slice_mut().expect("contiguous NCHW");
    let (r_plane, rest) = out[..3 * hw].split_at_mut(hw);
    let (g_plane, b_plane) = rest.split_at_mut(hw);
    for (i, px) in rgb.chunks_exact(3).take(hw).enumerate() {
        r_plane[i] = (f32::from(px[0]) * INV_255 - MEAN[0]) * INV_STD[0];
        g_plane[i] = (f32::from(px[1]) * INV_255 - MEAN[1]) * INV_STD[1];
        b_plane[i] = (f32::from(px[2]) * INV_255 - MEAN[2]) * INV_STD[2];
    }
}

/// Center-crops an image to a square then resizes to `(tw, th)` (standard OpenAI CLIP preprocessing).
fn center_crop_resize_clip(img: &DecodedImage, tw: u32, th: u32) -> Result<Vec<u8>, RunnerError> {
    let min_side = img.width.min(img.height);
    if img.width == img.height || min_side == 0 {
        return resize_rgb(img, tw, th);
    }
    let dx = (img.width - min_side) as f32 / (2.0 * img.width as f32);
    let dy = (img.height - min_side) as f32 / (2.0 * img.height as f32);
    let cropped = crop_rgb(img, BoundingBox::new(dx, dy, 1.0 - dx, 1.0 - dy));
    resize_rgb(&cropped, tw, th)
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
        let (tw, th) = self
            .manifest
            .input_size
            .map(|[w, h]| (w, h))
            .unwrap_or((224, 224));

        let mut embeddings = Vec::with_capacity(batch.len());
        {
            let mut guard = self
                .visual_session
                .lock()
                .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
            if guard.is_none() {
                *guard = Some(load_onnx_session(
                    vis_path,
                    self.picgrep_paths.as_ref(),
                    self.ep_pref,
                )?);
            }
            let session = guard.as_mut().unwrap();

            for img in batch {
                let rgb = center_crop_resize_clip(img, tw, th)?;
                let mut tensor = Array4::<f32>::zeros((1, 3, th as usize, tw as usize));
                fill_nchw_clip_norm(&mut tensor, &rgb, tw as usize, th as usize);
                let input_val =
                    Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
                let outputs = session
                    .run(ort::inputs![input_val])
                    .map_err(|e| RunnerError::Onnx(e.to_string()))?;
                let emb = extract_clip_2d_embedding(&outputs, "image_embeds")?;
                embeddings.push(l2_normalize(&emb));
            }
        }

        let mut results = Vec::with_capacity(batch.len());
        for norm_emb in embeddings {
            let scene_tags =
                self.score_prompts_against_embedding(&norm_emb, conf_floor, prompts)?;
            results.push(InferenceOutput {
                scene_tags,
                embedding: Some(norm_emb),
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
        self.score_prompts_against_embedding(embedding, conf_floor, prompts)
    }
}

// ---- Deterministic Preprocessing & Postprocessing Helpers ----

/// Writes packed RGB8 pixels into a contiguous `[B, 3, H, W]` NCHW float32 tensor with configurable
/// `ColorOrder` (`Rgb` vs `Bgr`) and `InputScale` (`Unit`, `Raw255`, `Symmetric`, `Imagenet`).
pub fn fill_nchw_configured(
    tensor: &mut Array4<f32>,
    batch_idx: usize,
    rgb: &[u8],
    w: usize,
    h: usize,
    color_order: ColorOrder,
    scale: InputScale,
) {
    let hw = w * h;
    let base_offset = batch_idx * 3 * hw;
    let out = tensor
        .as_slice_mut()
        .expect("contiguous standard-layout NCHW tensor");
    let (c0_plane, rest) = out[base_offset..base_offset + 3 * hw].split_at_mut(hw);
    let (c1_plane, c2_plane) = rest.split_at_mut(hw);

    let (i0, i1, i2) = match color_order {
        ColorOrder::Rgb => (0usize, 1usize, 2usize),
        ColorOrder::Bgr => (2usize, 1usize, 0usize),
    };

    const INV_255: f32 = 1.0 / 255.0;
    const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const IMAGENET_INV_STD: [f32; 3] = [1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225];

    match scale {
        InputScale::Unit => {
            for (i, px) in rgb.chunks_exact(3).take(hw).enumerate() {
                c0_plane[i] = f32::from(px[i0]) * INV_255;
                c1_plane[i] = f32::from(px[i1]) * INV_255;
                c2_plane[i] = f32::from(px[i2]) * INV_255;
            }
        }
        InputScale::Raw255 => {
            for (i, px) in rgb.chunks_exact(3).take(hw).enumerate() {
                c0_plane[i] = f32::from(px[i0]);
                c1_plane[i] = f32::from(px[i1]);
                c2_plane[i] = f32::from(px[i2]);
            }
        }
        InputScale::Symmetric => {
            // (pixel / 255.0 - 0.5) / 0.5 == pixel * (2.0 / 255.0) - 1.0
            const TWO_OVER_255: f32 = 2.0 / 255.0;
            for (i, px) in rgb.chunks_exact(3).take(hw).enumerate() {
                c0_plane[i] = f32::from(px[i0]) * TWO_OVER_255 - 1.0;
                c1_plane[i] = f32::from(px[i1]) * TWO_OVER_255 - 1.0;
                c2_plane[i] = f32::from(px[i2]) * TWO_OVER_255 - 1.0;
            }
        }
        InputScale::Imagenet => {
            for (i, px) in rgb.chunks_exact(3).take(hw).enumerate() {
                c0_plane[i] =
                    (f32::from(px[i0]) * INV_255 - IMAGENET_MEAN[i0]) * IMAGENET_INV_STD[i0];
                c1_plane[i] =
                    (f32::from(px[i1]) * INV_255 - IMAGENET_MEAN[i1]) * IMAGENET_INV_STD[i1];
                c2_plane[i] =
                    (f32::from(px[i2]) * INV_255 - IMAGENET_MEAN[i2]) * IMAGENET_INV_STD[i2];
            }
        }
    }
}

/// Decodes YOLO output (`decode_grid = false` by default).
pub fn decode_yolo_output(
    dims: &[usize],
    data: &[f32],
    batch_idx: usize,
    classes: &[String],
    lb: &LetterboxInfo,
    conf_floor: f32,
    iou_threshold: f32,
) -> Vec<Detection> {
    decode_yolo_output_with_options(
        dims,
        data,
        batch_idx,
        classes,
        lb,
        conf_floor,
        iou_threshold,
        false,
    )
}

/// Decodes YOLOv8/v11 (`[B, 4+C, N]` or `[B, N, 4+C]`) AND YOLOX/YOLOv5 (`[B, N, 5+C]` with objectness * class prob)
/// with explicit manifest-controlled `decode_grid` (preventing accidental double stride-decoding when a model was exported
/// with `decode_in_inference = true`), clamping confidences to `[0.0, 1.0]`, and applying deterministic class-wise NMS.
#[allow(clippy::too_many_arguments)]
pub fn decode_yolo_output_with_options(
    dims: &[usize],
    data: &[f32],
    batch_idx: usize,
    classes: &[String],
    lb: &LetterboxInfo,
    conf_floor: f32,
    iou_threshold: f32,
    decode_grid: bool,
) -> Vec<Detection> {
    if dims.len() != 3 || classes.is_empty() {
        return Vec::new();
    }
    let attrs_v8 = 4 + classes.len();
    let attrs_v5_yolox = 5 + classes.len();
    let stride_batch = dims[1] * dims[2];
    let base = batch_idx * stride_batch;
    if base + stride_batch > data.len() {
        return Vec::new();
    }
    let slice = &data[base..base + stride_batch];
    let mut raw = Vec::new();

    if dims[1] == attrs_v8 {
        // YOLOv8/v11 layout: [B, 4 + C, N]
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
            let conf = best_score.clamp(0.0, 1.0);
            if conf >= conf_floor {
                let bbox =
                    lb.unletterbox(cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5);
                raw.push(Detection {
                    label: classes[best_c].clone(),
                    bbox,
                    conf,
                    attrs: Vec::new(),
                });
            }
        }
    } else if dims[2] == attrs_v8 {
        // Transposed YOLOv8 layout: [B, N, 4 + C]
        let n = dims[1];
        for i in 0..n {
            let row = i * attrs_v8;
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
            let conf = best_score.clamp(0.0, 1.0);
            if conf >= conf_floor {
                let bbox =
                    lb.unletterbox(cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5);
                raw.push(Detection {
                    label: classes[best_c].clone(),
                    bbox,
                    conf,
                    attrs: Vec::new(),
                });
            }
        }
    } else if dims[2] == attrs_v5_yolox || (decode_grid && dims[2] > 5) {
        // YOLOX / YOLOv5 layout: [B, N, 5 + C] where index 4 is objectness
        let row_len = dims[2];
        let num_model_classes = row_len - 5;
        let n = dims[1];
        let yolox_grid = if decode_grid {
            maybe_yolox_grid(n, lb.target_w, lb.target_h)
        } else {
            None
        };
        for i in 0..n {
            let row = i * row_len;
            let obj = slice[row + 4];
            if obj < conf_floor {
                continue;
            }
            let mut best_c = 0usize;
            let mut best_cls = 0.0_f32;
            for c in 0..num_model_classes {
                let sc = slice[row + 5 + c];
                if sc > best_cls {
                    best_cls = sc;
                    best_c = c;
                }
            }
            let conf = (obj * best_cls).clamp(0.0, 1.0);
            if conf >= conf_floor {
                if let Some(label) = classes.get(best_c) {
                    let (cx, cy, bw, bh) = if let Some(ref grid) = yolox_grid {
                        let (gx, gy, stride) = grid[i];
                        (
                            (slice[row] + gx) * stride,
                            (slice[row + 1] + gy) * stride,
                            slice[row + 2].exp() * stride,
                            slice[row + 3].exp() * stride,
                        )
                    } else {
                        (slice[row], slice[row + 1], slice[row + 2], slice[row + 3])
                    };
                    let bbox =
                        lb.unletterbox(cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5);
                    raw.push(Detection {
                        label: label.clone(),
                        bbox,
                        conf,
                        attrs: Vec::new(),
                    });
                }
            }
        }
    } else if dims[2] == 6 {
        // End-to-end NMS-free YOLO layout (YOLOv10 / DocLayout-YOLO / YOLO26):
        // `[B, N, 6]` where each row is `[x1, y1, x2, y2, score, class_id]`.
        let n = dims[1];
        let mut max_coord = 0.0_f32;
        for i in 0..n {
            let row = i * 6;
            if slice[row + 4] >= conf_floor {
                for j in 0..4 {
                    max_coord = max_coord.max(slice[row + j].abs());
                }
            }
        }
        let coords_normalized = max_coord > 0.0 && max_coord <= 1.5;
        let sx = if coords_normalized {
            lb.target_w as f32
        } else {
            1.0
        };
        let sy = if coords_normalized {
            lb.target_h as f32
        } else {
            1.0
        };
        for i in 0..n {
            let row = i * 6;
            let conf = slice[row + 4].clamp(0.0, 1.0);
            if conf < conf_floor {
                continue;
            }
            let cid = slice[row + 5].round().max(0.0) as usize;
            if let Some(label) = classes.get(cid) {
                let x1 = slice[row] * sx;
                let y1 = slice[row + 1] * sy;
                let x2 = slice[row + 2] * sx;
                let y2 = slice[row + 3] * sy;
                if x2 > x1 && y2 > y1 {
                    let bbox = lb.unletterbox(x1, y1, x2, y2);
                    raw.push(Detection {
                        label: label.clone(),
                        bbox,
                        conf,
                        attrs: Vec::new(),
                    });
                }
            }
        }
    }

    greedy_nms(raw, iou_threshold)
}

/// Generates standard YOLOX anchor-free stride grids `[8, 16, 32]` if `n` matches the exact grid count
/// (e.g. `8400` for `640x640`, `3549` for `416x416`).
fn maybe_yolox_grid(n: usize, w: u32, h: u32) -> Option<Vec<(f32, f32, f32)>> {
    let strides = [8u32, 16, 32];
    let expected: usize = strides.iter().map(|&s| ((w / s) * (h / s)) as usize).sum();
    if expected != n {
        return None;
    }
    let mut grid = Vec::with_capacity(n);
    for s in strides {
        let gw = w / s;
        let gh = h / s;
        for gy in 0..gh {
            for gx in 0..gw {
                grid.push((gx as f32, gy as f32, s as f32));
            }
        }
    }
    Some(grid)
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

/// Numerically stable logistic sigmoid.
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

/// Fills an NCHW tensor using `PreprocessSpec` (custom mean/std if set, otherwise honoring `spec.scale` directly).
pub fn fill_nchw_preprocess(
    tensor: &mut Array4<f32>,
    batch_idx: usize,
    rgb: &[u8],
    w: usize,
    h: usize,
    spec: &picgrep_core::PreprocessSpec,
    _default_scale: InputScale,
) {
    if let (Some(mean), Some(std)) = (spec.mean, spec.std) {
        let bgr = spec.color_order == ColorOrder::Bgr;
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 3;
                let (c0, c1, c2) = if bgr {
                    (rgb[p + 2] as f32, rgb[p + 1] as f32, rgb[p] as f32)
                } else {
                    (rgb[p] as f32, rgb[p + 1] as f32, rgb[p + 2] as f32)
                };
                tensor[[batch_idx, 0, y, x]] = (c0 / 255.0 - mean[0]) / std[0];
                tensor[[batch_idx, 1, y, x]] = (c1 / 255.0 - mean[1]) / std[1];
                tensor[[batch_idx, 2, y, x]] = (c2 / 255.0 - mean[2]) / std[2];
            }
        }
        return;
    }
    fill_nchw_configured(tensor, batch_idx, rgb, w, h, spec.color_order, spec.scale);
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

/// Greedy CTC decoder using an inline alphabet string (`index 0 = blank`).
pub fn ctc_greedy_decode(
    probs: &[f32],
    steps: usize,
    vocab_size: usize,
    alphabet: &str,
) -> (String, f32) {
    CtcDictionary::from_alphabet(alphabet).decode_greedy(probs, steps, vocab_size)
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
