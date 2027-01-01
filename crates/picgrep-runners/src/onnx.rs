use std::collections::{HashMap, VecDeque};
use std::ffi::OsStr;
use std::fs;
use std::mem;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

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
    crop_pixels, crop_rgb, letterbox_rgb_with_options, long_image_tiles, resize_ocr_rec_crop,
    resize_pad_multiple_32, resize_rgb, DecodedImage, LetterboxInfo,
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
/// 5. On Windows, the absolute folders in `PATH`
pub fn detect_runtime_info(
    paths: Option<&PicgrepPaths>,
    ep_pref: ExecutionProviderPref,
) -> RuntimeInfo {
    let exe = std::env::current_exe().ok();
    let candidates = runtime_candidates(
        std::env::var("ORT_DYLIB_PATH").ok().as_deref(),
        paths.map(PicgrepPaths::root),
        exe.as_deref().and_then(Path::parent),
        std::env::var_os("PATH").as_deref(),
    );
    let dylib_path = candidates.iter().find(|p| p.is_file()).cloned();
    RuntimeInfo {
        dylib_path,
        searched_paths: candidates,
        preferred_providers: execution_provider_order(ep_pref),
    }
}

/// Every place that may hold the library, best first. The environment comes in as arguments so
/// tests do not depend on it.
fn runtime_candidates(
    env_path: Option<&str>,
    home: Option<&Path>,
    exe_dir: Option<&Path>,
    search_path: Option<&OsStr>,
) -> Vec<PathBuf> {
    let lib = onnxruntime_lib_name();
    let mut candidates = Vec::new();

    if let Some(env_path) = env_path.filter(|p| !p.trim().is_empty()) {
        candidates.push(PathBuf::from(env_path));
    }
    if let Some(home) = home {
        let rt_dir = home.join("runtime");
        candidates.push(rt_dir.join(lib));
        collect_versioned_ort_libs(&rt_dir, &mut candidates);
    }
    if let Some(dir) = exe_dir {
        candidates.push(dir.join(lib));
        collect_versioned_ort_libs(dir, &mut candidates);
    }

    #[cfg(target_os = "windows")]
    {
        candidates.push(PathBuf::from(r"C:\Windows\System32\onnxruntime.dll"));
        // An empty or relative entry means the current folder, which may hold anybody's files.
        candidates.extend(
            search_path
                .into_iter()
                .flat_map(std::env::split_paths)
                .filter(|dir| dir.is_absolute())
                .map(|dir| dir.join(lib)),
        );
    }
    #[cfg(not(target_os = "windows"))]
    let _ = search_path; // The system loader searches its own places there.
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
    candidates
}

/// The library to load. Without a known file, Linux and macOS ask the system loader for the bare
/// name. Windows would also look for that in the current folder, so there it is an error.
fn library_to_load(found: Option<&Path>) -> Result<PathBuf, String> {
    match found {
        Some(path) => Ok(path.to_path_buf()),
        None if cfg!(target_os = "windows") => Err(missing_runtime_error()),
        None => Ok(PathBuf::from(onnxruntime_lib_name())),
    }
}

fn missing_runtime_error() -> String {
    let lib = onnxruntime_lib_name();
    format!(
        "could not locate `{lib}`. Set ORT_DYLIB_PATH or place `{lib}` into `~/.picgrep/runtime/`"
    )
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

static ORT_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

/// A start that failed, and the library file it failed with.
struct FailedStart {
    library: PathBuf,
    modified: Option<SystemTime>,
    error: String,
}

static ORT_FAILED_START: Mutex<Option<FailedStart>> = Mutex::new(None);

/// Initializes (once per process) the ONNX Runtime dynamic environment, probing standard library paths.
///
/// A failure is not final: a server or TUI that keeps running works as soon as a good library is
/// in place. Only the very same file is not tried again, because every image of a scan would.
pub fn get_or_init_ort_env(
    paths: Option<&PicgrepPaths>,
    ep_pref: ExecutionProviderPref,
) -> Result<&'static ort::environment::Environment, RunnerError> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    // The guarded value is replaced as a whole, so it is valid even after a panic.
    let mut failed = ORT_FAILED_START
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let info = detect_runtime_info(paths, ep_pref);
    match start_unless_failed_before(&mut failed, info.dylib_path.as_deref(), || {
        start_ort_env(&info)
    }) {
        Ok(env) => Ok(ORT_ENV.get_or_init(|| env)),
        Err(e) => Err(RunnerError::Onnx(e)),
    }
}

/// Runs `start`, but repeats the last error while the library file is the one that caused it.
fn start_unless_failed_before<T>(
    failed: &mut Option<FailedStart>,
    library: Option<&Path>,
    start: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    let modified = library.and_then(|p| fs::metadata(p).ok()?.modified().ok());
    if let Some(last) = failed.as_ref() {
        if library == Some(&last.library) && modified == last.modified {
            return Err(last.error.clone());
        }
    }
    let result = start();
    *failed = match (&result, library) {
        (Err(error), Some(library)) => Some(FailedStart {
            library: library.to_path_buf(),
            modified,
            error: error.clone(),
        }),
        _ => None,
    };
    result
}

fn start_ort_env(info: &RuntimeInfo) -> Result<ort::environment::Environment, String> {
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

    let library = library_to_load(info.dylib_path.as_deref())?;
    ort::init_from(&library)
        .map_err(|e| match &info.dylib_path {
            Some(path) => {
                format!(
                    "failed to load ONNX Runtime library `{}`: {e}",
                    path.display()
                )
            }
            None => format!("{} ({e})", missing_runtime_error()),
        })?
        .with_execution_providers(providers)
        .build()
        .map_err(|e| e.to_string())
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
            check_yolo_output(&dims, data, bi, classes, info, conf_floor, preprocess)?;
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
                    fill_nchw_spec(
                        &mut nchw_tmp,
                        0,
                        &rgb,
                        tw as usize,
                        th as usize,
                        &self.manifest.preprocess,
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
                    fill_nchw_spec(
                        &mut tensor,
                        bi,
                        &rgb,
                        tw as usize,
                        th as usize,
                        &self.manifest.preprocess,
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

            let num_classes = class_count(shape, data.len(), b)?;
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

/// The number of class scores per image in a classifier output of shape `[B, C]`. Exports with more
/// dimensions of size 1, such as `[B, C, 1, 1]` or `[B, 1, C]`, mean the same, and so does `[C]` for
/// one image.
pub(crate) fn class_count(
    shape: &[i64],
    data_len: usize,
    batch: usize,
) -> Result<usize, RunnerError> {
    let mut dims = shape;
    while let [rest @ .., 1] = dims {
        if rest.len() < 2 {
            break;
        }
        dims = rest;
    }
    match (dims.first(), dims.last()) {
        (Some(&b), Some(&c))
            if c > 0
                && data_len == batch * c as usize
                && (batch == 1 || b == batch as i64) =>
        {
            Ok(c as usize)
        }
        _ => Err(RunnerError::Onnx(format!(
            "unexpected classifier output shape {shape:?} for {batch} image(s) (expected [batch, classes])"
        ))),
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
    ) -> Result<(String, f32), RunnerError> {
        let (rgb, canvas_w, canvas_h) = if use_rapidocr_rec_defaults {
            // RapidOCR PP-OCRv4: fixed height 48px preserving aspect ratio + right-pad with 0
            resize_ocr_rec_crop(crop, OCR_REC_HEIGHT, 320, OCR_REC_MAX_WIDTH)?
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
            return Ok(dict.decode_greedy(data, steps, vocab_size));
        }
        Ok((String::new(), 0.0))
    }

    /// Reads one detected text line, in pieces if it is too long for the recognizer.
    fn recognize_line(
        rec_session: &mut Session,
        line: &DecodedImage,
        dict: &CtcDictionary,
        preprocess: &PreprocessSpec,
    ) -> Result<(String, f32), RunnerError> {
        let max_width = (u64::from(line.height) * u64::from(OCR_REC_MAX_WIDTH)
            / u64::from(OCR_REC_HEIGHT)) as u32;
        if line.width <= max_width {
            return Self::recognize_crop(rec_session, line, dict, preprocess, true);
        }
        let mut text = String::new();
        let mut conf_sum = 0.0;
        let mut chars = 0usize;
        for piece in split_long_line(line, max_width) {
            let crop = crop_pixels(line, [piece.start, 0, piece.end, line.height]);
            let (part, conf) = Self::recognize_crop(rec_session, &crop, dict, preprocess, true)?;
            if part.is_empty() {
                continue;
            }
            if piece.after_space && !text.is_empty() {
                text.push(' ');
            }
            text.push_str(&part);
            conf_sum += conf * part.chars().count() as f32;
            chars += part.chars().count();
        }
        Ok((text, conf_sum / chars.max(1) as f32))
    }

    /// Finds the text lines of an image.
    fn detect_lines(
        det_session: &mut Session,
        img: &DecodedImage,
        preprocess: &PreprocessSpec,
    ) -> Result<Vec<BoundingBox>, RunnerError> {
        let whole_image = || vec![BoundingBox::new(0.0, 0.0, 1.0, 1.0)];
        let Some(tiles) = long_image_tiles(img.width, img.height, OCR_DET_SIDE) else {
            let mask = Self::detect_text(det_session, img, preprocess)?;
            return Ok(mask.map_or_else(whole_image, TextMask::into_boxes));
        };
        // Phone screenshots are this long too, but their letters are large. Shrunk, they are read
        // as well as in tiles, and faster.
        if whole_image_may_do(img.width, img.height) {
            let Some(mask) = Self::detect_text(det_session, img, preprocess)? else {
                return Ok(whole_image());
            };
            let mask_height = mask.height as f32;
            let boxes = mask.into_boxes();
            if lines_are_tall(&boxes, mask_height) && boxes_hold_the_detail(img, &boxes) {
                return Ok(boxes);
            }
        }
        // The marks of all tiles go into one mask, so a line that crosses a tile edge stays whole
        // and a line that two tiles see is not found twice.
        let mut stitched = StitchedMask::new(img.width, img.height);
        for tile in tiles {
            let crop = crop_pixels(img, tile);
            let Some(mask) = Self::detect_text(det_session, &crop, preprocess)? else {
                return Ok(whole_image());
            };
            stitched.add(&mask, tile[0], tile[1]);
        }
        Ok(stitched.mask.into_boxes())
    }

    /// Runs `det.onnx` once (multiple-of-32 resize/pad + ImageNet normalization). `None` if the
    /// output is not a DBNet map.
    fn detect_text(
        det_session: &mut Session,
        img: &DecodedImage,
        preprocess: &PreprocessSpec,
    ) -> Result<Option<TextMask>, RunnerError> {
        let (rgb, pad_w, pad_h, valid_w, valid_h) = resize_pad_multiple_32(img, OCR_DET_SIDE)?;
        let mut tensor = Array4::<f32>::zeros((1, 3, pad_h as usize, pad_w as usize));
        fill_nchw_configured(
            &mut tensor,
            0,
            &rgb,
            pad_w as usize,
            pad_h as usize,
            preprocess.color_order,
            InputScale::Imagenet,
        );
        let input_val = Tensor::from_array(tensor).map_err(|e| RunnerError::Onnx(e.to_string()))?;
        let det_out = det_session
            .run(ort::inputs![input_val])
            .map_err(|e| RunnerError::Onnx(e.to_string()))?;
        let (dshape, ddata) = det_out[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| RunnerError::Onnx(e.to_string()))?;
        if dshape.len() != 4 {
            return Ok(None);
        }
        Ok(Some(TextMask::new(
            ddata,
            dshape[3] as usize,
            dshape[2] as usize,
            valid_w as usize,
            valid_h as usize,
            0.3,
        )))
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
            let mut keep = |(text, conf): (String, f32), bbox| {
                if !text.is_empty() && conf >= conf_floor {
                    ocr_spans.push(OcrSpan { text, bbox, conf });
                }
            };
            let preprocess = &self.manifest.preprocess;
            if let Some(det_session) = det_guard.as_mut() {
                for bbox in Self::detect_lines(det_session, img, preprocess)? {
                    let line = crop_rgb(img, bbox);
                    keep(
                        Self::recognize_line(rec_session, &line, dict, preprocess)?,
                        bbox,
                    );
                }
            } else {
                keep(
                    Self::recognize_crop(rec_session, img, dict, preprocess, false)?,
                    BoundingBox::new(0.0, 0.0, 1.0, 1.0),
                );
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

/// Longest side at which the text detector sees an image, or each tile of a very long one.
const OCR_DET_SIDE: u32 = 960;
/// Whether shrinking a long image to `OCR_DET_SIDE` can leave its text large enough. Beyond these
/// limits small text can vanish without a trace, and then nothing tells that tiles are needed.
fn whole_image_may_do(width: u32, height: u32) -> bool {
    let (long, short) = (width.max(height), width.min(height));
    u64::from(long) * 2 <= u64::from(short) * 5 && long <= OCR_DET_SIDE * 10 / 3
}

/// Whether nearly all text boxes are at least `MIN_LINE_HEIGHT` high in a mask of `mask_height`.
/// A few small labels or specks do not count.
fn lines_are_tall(boxes: &[BoundingBox], mask_height: f32) -> bool {
    /// In mask pixels. The detector reads letters of about 12 pixels well, and their boxes are
    /// 18 high. The next smaller boxes are 15 to 16 high, and there it starts to miss words.
    const MIN_LINE_HEIGHT: f32 = 17.0;
    let small = boxes
        .iter()
        .filter(|b| (b.y2 - b.y1) * mask_height < MIN_LINE_HEIGHT)
        .count();
    !boxes.is_empty() && small * 8 <= boxes.len()
}

/// Whether the boxes hold nearly all of the sharp detail of an image. Small letters that the
/// detector missed are such detail. Icons and soft photos have little of it.
fn boxes_hold_the_detail(img: &DecodedImage, boxes: &[BoundingBox]) -> bool {
    const CELL: usize = 16;
    /// Edges in a cell, and the brightness step that makes one. Gray text on white has over 100.
    const MANY_EDGES: usize = 24;
    const EDGE: u8 = 40;
    let (width, height) = (img.width as usize, img.height as usize);
    let (mut inside, mut outside) = (0usize, 0usize);
    for top in (0..height).step_by(CELL) {
        for left in (0..width).step_by(CELL) {
            let (bottom, right) = ((top + CELL).min(height), (left + CELL).min(width));
            let edges: usize = (top..bottom)
                .map(|y| {
                    let row = &img.rgb[(y * width + left) * 3..(y * width + right) * 3];
                    let green = row.iter().skip(1).step_by(3);
                    let next = green.clone().skip(1);
                    green
                        .zip(next)
                        .filter(|(a, b)| a.abs_diff(**b) >= EDGE)
                        .count()
                })
                .sum();
            if edges < MANY_EDGES {
                continue;
            }
            let x = (left + right) as f32 / (2 * width) as f32;
            let y = (top + bottom) as f32 / (2 * height) as f32;
            if boxes
                .iter()
                .any(|b| b.x1 <= x && x <= b.x2 && b.y1 <= y && y <= b.y2)
            {
                inside += 1;
            } else {
                outside += 1;
            }
        }
    }
    outside * 10 <= inside
}

/// Input height of the PP-OCRv4 recognizer.
const OCR_REC_HEIGHT: u32 = 48;
/// Widest recognizer input. Longer lines are read in pieces.
const OCR_REC_MAX_WIDTH: u32 = 4096;

/// A range of pixel columns of a text line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LinePiece {
    start: u32,
    end: u32,
    /// Whether the gap before this piece is as wide as a space.
    after_space: bool,
}

/// Cuts a text line into pieces of at most `max_width` columns, each time in the widest gap near
/// the end of the piece. Squeezing the whole line instead would make it unreadable.
fn split_long_line(line: &DecodedImage, max_width: u32) -> Vec<LinePiece> {
    let max_width = max_width.max(2);
    // Brightness range of a column: small where no letter is.
    let contrast = |x: u32| {
        let (mut low, mut high) = (u8::MAX, u8::MIN);
        for row in line.rgb.chunks_exact(line.width as usize * 3) {
            let green = row[x as usize * 3 + 1];
            low = low.min(green);
            high = high.max(green);
        }
        high - low
    };
    let mut pieces = Vec::new();
    let mut piece = LinePiece {
        start: 0,
        end: line.width,
        after_space: false,
    };
    while line.width - piece.start > max_width {
        let last = piece.start + max_width;
        // Ten line heights hold a word gap in practically every text.
        let first = last - line.height.saturating_mul(10).clamp(1, max_width / 2);
        let columns: Vec<u8> = (first..last).map(contrast).collect();
        let empty = columns.iter().min().map_or(0, |low| low.saturating_add(24));
        let (mut gap, mut gap_len, mut run) = (0usize, 0usize, 0usize);
        for (x, &column) in columns.iter().enumerate() {
            run = if column <= empty { run + 1 } else { 0 };
            if run > gap_len {
                (gap, gap_len) = (x + 1 - run, run);
            }
        }
        piece.end = first + (gap + gap_len / 2) as u32;
        piece.end = piece.end.max(piece.start + 1);
        pieces.push(piece);
        piece = LinePiece {
            start: piece.end,
            end: line.width,
            after_space: gap_len as u32 * 6 >= line.height,
        };
    }
    pieces.push(piece);
    pieces
}

/// The pixels that the text detector marked, at the scale it worked at.
struct TextMask {
    width: usize,
    height: usize,
    marked: Vec<bool>,
}

impl TextMask {
    /// Takes the unpadded `(valid_w, valid_h)` part of a `[H, W]` probability map.
    fn new(
        prob_map: &[f32],
        w: usize,
        h: usize,
        valid_w: usize,
        valid_h: usize,
        threshold: f32,
    ) -> Self {
        let (width, height) = (valid_w.min(w), valid_h.min(h));
        if width == 0 || height == 0 || prob_map.len() < w * h {
            return Self::empty(0, 0);
        }
        let marked = prob_map
            .chunks_exact(w)
            .take(height)
            .flat_map(|row| row[..width].iter().map(|&p| p >= threshold))
            .collect();
        Self {
            width,
            height,
            marked,
        }
    }

    fn empty(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            marked: vec![false; width * height],
        }
    }
}

/// One text mask for a whole image that the detector saw in tiles.
struct StitchedMask {
    mask: TextMask,
    /// Mask pixels per image pixel.
    scale: f64,
    /// How far along the long side the tiles so far reach.
    covered: usize,
}

impl StitchedMask {
    fn new(width: u32, height: u32) -> Self {
        // `long_image_tiles` makes tiles that are this long, and the detector shrinks them to fit.
        let tile = OCR_DET_SIDE.max(width.min(height));
        let scale = f64::from(OCR_DET_SIDE) / f64::from(tile);
        let scaled = |side: u32| (f64::from(side) * scale).round() as usize;
        Self {
            mask: TextMask::empty(scaled(width), scaled(height)),
            scale,
            covered: 0,
        }
    }

    /// Adds the mask of the tile whose top left corner is at the image pixel `(x, y)`. Each tile
    /// decides up to the middle of its overlap, because it sees text at its edge only in part.
    fn add(&mut self, tile: &TextMask, x: u32, y: u32) {
        let scaled = |at: u32| (f64::from(at) * self.scale).round() as usize;
        let (x, y) = (scaled(x), scaled(y));
        let vertical = self.mask.height >= self.mask.width;
        let (start, len) = if vertical {
            (y, tile.height)
        } else {
            (x, tile.width)
        };
        let skip = self.covered.saturating_sub(start) / 2;
        self.covered = start + len;
        let (skip_x, skip_y) = if vertical { (0, skip) } else { (skip, 0) };

        // Rounding can make a tile one pixel larger than its place.
        let width = tile.width.min(self.mask.width.saturating_sub(x));
        let height = tile.height.min(self.mask.height.saturating_sub(y));
        if skip_x >= width {
            return;
        }
        for row in skip_y..height {
            let from = row * tile.width;
            let to = (y + row) * self.mask.width + x;
            self.mask.marked[to + skip_x..to + width]
                .copy_from_slice(&tile.marked[from + skip_x..from + width]);
        }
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
    TextMask::new(prob_map, w, h, valid_w, valid_h, threshold).into_boxes()
}

impl TextMask {
    /// One normalized box around each connected group of marked pixels, grown to the full letters.
    fn into_boxes(self) -> Vec<BoundingBox> {
        let (vw, vh, mut marked) = (self.width, self.height, self.marked);
        let mut boxes = Vec::new();
        let mut queue = VecDeque::new();

        for y in 0..vh {
            for x in 0..vw {
                // Visited pixels lose their mark.
                if !mem::take(&mut marked[y * vw + x]) {
                    continue;
                }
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
                        if nx < vw && ny < vh && mem::take(&mut marked[ny * vw + nx]) {
                            queue.push_back((nx, ny));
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
    /// `text_model` ONNX graph + BPE tokenizer (cached per prompt). A missing file is an error,
    /// because scores against anything else would look like real answers.
    fn encode_text_prompt(&self, prompt: &str) -> Result<Vec<f32>, RunnerError> {
        {
            let cache = self
                .text_embed_cache
                .lock()
                .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
            if let Some(vec) = cache.get(prompt) {
                return Ok(vec.clone());
            }
        }

        let text_path = self.weight_paths.get(1).ok_or_else(|| {
            RunnerError::Onnx(format!(
                "package `{}` declares no CLIP text model (the second weight), so it cannot score a prompt",
                self.manifest.id
            ))
        })?;
        if !text_path.is_file() {
            return Err(RunnerError::MissingWeight(text_path.clone()));
        }

        // Load CLIP BPE tokenizer from package directory (`vocab.json` + `merges.txt`)
        let (input_ids, attention_mask) = {
            let mut tok_guard = self
                .tokenizer
                .lock()
                .map_err(|_| RunnerError::Onnx("mutex poisoned".into()))?;
            if tok_guard.is_none() {
                let pkg_dir = self
                    .picgrep_paths
                    .as_ref()
                    .map(|paths| paths.package_dir(&self.manifest.id))
                    .unwrap_or_default();
                let vocab = pkg_dir.join("vocab.json");
                let merges = pkg_dir.join("merges.txt");
                if !vocab.is_file() || !merges.is_file() {
                    return Err(RunnerError::Onnx(format!(
                        "package `{}` needs `vocab.json` and `merges.txt` in `{}` to read a prompt; reinstall it",
                        self.manifest.id,
                        pkg_dir.display()
                    )));
                }
                *tok_guard = Some(ClipBpeTokenizer::from_files(&vocab, &merges)?);
            }
            let tok = tok_guard.as_ref().unwrap();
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
        for prompt in prompts {
            let prompt_vec = self.encode_text_prompt(prompt)?;
            // Real CLIP cosine similarity lies in ~[0.12, 0.38] for matches; clamp negative to 0.
            let score = cosine_similarity(norm_img_emb, &prompt_vec).clamp(0.0, 1.0);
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
    for (i, px) in rgb.as_chunks::<3>().0.iter().take(hw).enumerate() {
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
            for (i, px) in rgb.as_chunks::<3>().0.iter().take(hw).enumerate() {
                c0_plane[i] = f32::from(px[i0]) * INV_255;
                c1_plane[i] = f32::from(px[i1]) * INV_255;
                c2_plane[i] = f32::from(px[i2]) * INV_255;
            }
        }
        InputScale::Raw255 => {
            for (i, px) in rgb.as_chunks::<3>().0.iter().take(hw).enumerate() {
                c0_plane[i] = f32::from(px[i0]);
                c1_plane[i] = f32::from(px[i1]);
                c2_plane[i] = f32::from(px[i2]);
            }
        }
        InputScale::Symmetric => {
            // (pixel / 255.0 - 0.5) / 0.5 == pixel * (2.0 / 255.0) - 1.0
            const TWO_OVER_255: f32 = 2.0 / 255.0;
            for (i, px) in rgb.as_chunks::<3>().0.iter().take(hw).enumerate() {
                c0_plane[i] = f32::from(px[i0]) * TWO_OVER_255 - 1.0;
                c1_plane[i] = f32::from(px[i1]) * TWO_OVER_255 - 1.0;
                c2_plane[i] = f32::from(px[i2]) * TWO_OVER_255 - 1.0;
            }
        }
        InputScale::Imagenet => {
            for (i, px) in rgb.as_chunks::<3>().0.iter().take(hw).enumerate() {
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

/// How a YOLO head lays out its `[B, _, _]` output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum YoloLayout {
    /// YOLOv8/v11: `[B, 4 + C, N]`.
    ChannelsFirst,
    /// Transposed YOLOv8: `[B, N, 4 + C]`.
    Rows,
    /// YOLOX/YOLOv5: `[B, N, 5 + C]` where index 4 is objectness.
    Objectness,
    /// NMS-free models (YOLOv10/DocLayout-YOLO/YOLO26): `[B, N, 6]` with
    /// `[x1, y1, x2, y2, score, class_id]` rows.
    EndToEnd,
}

/// The layout of one image's `slice` of the output, or `None` if it fits no known head.
fn yolo_layout(
    dims: &[usize],
    slice: &[f32],
    num_classes: usize,
    conf_floor: f32,
    decode_grid: bool,
) -> Option<YoloLayout> {
    let (attrs_v8, attrs_v5_yolox) = (4 + num_classes, 5 + num_classes);
    if decode_grid {
        // Only YOLOX has this grid, so any other row length means a wrong class list.
        return (dims[2] == attrs_v5_yolox).then_some(YoloLayout::Objectness);
    }
    if dims[2] == 6 && rows_are_end_to_end(slice, num_classes, conf_floor) {
        // With one or two classes the row length alone also fits two of the heads below, and a short
        // list can have as many rows as the first one has channels.
        Some(YoloLayout::EndToEnd)
    } else if dims[1] == attrs_v8 {
        Some(YoloLayout::ChannelsFirst)
    } else if dims[2] == attrs_v8 {
        Some(YoloLayout::Rows)
    } else if dims[2] == attrs_v5_yolox {
        Some(YoloLayout::Objectness)
    } else if dims[2] == 6 {
        Some(YoloLayout::EndToEnd)
    } else {
        None
    }
}

/// Whether six-value rows hold corners, a score and a class number. Other heads have thousands of
/// rows and fractional scores in the last column. Unused rows may be filled with -1. Rows with a low
/// score still count, because in a transposed head with two classes that column belongs to one class only.
fn rows_are_end_to_end(slice: &[f32], num_classes: usize, conf_floor: f32) -> bool {
    const MAX_ROWS: usize = 1000;
    slice.len() <= MAX_ROWS * 6
        && slice.as_chunks::<6>().0.iter().all(|row| {
            let (score, class_id) = (row[4], row[5]);
            score < 0.0
                || ((0.0..=1.0).contains(&score)
                    && class_id.fract() == 0.0
                    && (0.0..num_classes as f32).contains(&class_id)
                    && (score < conf_floor || (row[2] > row[0] && row[3] > row[1])))
        })
}

/// Refuses an output that [`decode_yolo_output_with_options`] could only turn into nothing, so a
/// wrong number of classes does not look like an image without objects.
fn check_yolo_output(
    dims: &[usize],
    data: &[f32],
    batch_idx: usize,
    classes: &[String],
    lb: &LetterboxInfo,
    conf_floor: f32,
    preprocess: &PreprocessSpec,
) -> Result<(), RunnerError> {
    let c = classes.len();
    let misfit = || {
        let expected = if preprocess.decode_grid {
            format!("{} attributes with `decode_grid`", 5 + c)
        } else {
            format!(
                "{} or {} attributes, or 6 for end-to-end models",
                4 + c,
                5 + c
            )
        };
        RunnerError::Onnx(format!(
            "output shape {dims:?} does not fit {c} classes (expected {expected}); check `classes` in the manifest"
        ))
    };
    if dims.len() != 3 || c == 0 {
        return Err(misfit());
    }
    let size = dims[1] * dims[2];
    let slice = data
        .get(batch_idx * size..(batch_idx + 1) * size)
        .ok_or_else(|| {
            RunnerError::Onnx(format!(
                "output shape {dims:?} has no row for image {} of the batch",
                batch_idx + 1
            ))
        })?;
    let layout =
        yolo_layout(dims, slice, c, conf_floor, preprocess.decode_grid).ok_or_else(misfit)?;
    if layout == YoloLayout::Objectness
        && preprocess.decode_grid
        && maybe_yolox_grid(dims[1], lb.target_w, lb.target_h).is_none()
    {
        return Err(RunnerError::Onnx(format!(
            "`decode_grid` is set, but {} anchors do not fit a {}x{} input; check `input_size` in the manifest",
            dims[1], lb.target_w, lb.target_h
        )));
    }
    Ok(())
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
    let stride_batch = dims[1] * dims[2];
    let base = batch_idx * stride_batch;
    if base + stride_batch > data.len() {
        return Vec::new();
    }
    let slice = &data[base..base + stride_batch];
    let mut raw = Vec::new();
    let layout = yolo_layout(dims, slice, classes.len(), conf_floor, decode_grid);

    if layout == Some(YoloLayout::ChannelsFirst) {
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
    } else if layout == Some(YoloLayout::Rows) {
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
    } else if layout == Some(YoloLayout::Objectness) {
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
    } else if layout == Some(YoloLayout::EndToEnd) {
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

/// Fills an NCHW tensor as `spec` says: custom mean/std if set, otherwise `spec.scale`, whose default
/// is plain `0..1`. No runner has a default of its own.
pub fn fill_nchw_spec(
    tensor: &mut Array4<f32>,
    batch_idx: usize,
    rgb: &[u8],
    w: usize,
    h: usize,
    spec: &PreprocessSpec,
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use picgrep_core::{CostTier, Role, WeightSource};

    use super::*;

    fn detection(label: &str, x1: f32, conf: f32) -> Detection {
        Detection {
            label: label.into(),
            bbox: BoundingBox::new(x1, 0.0, x1 + 0.3, 0.3),
            conf,
            attrs: Vec::new(),
        }
    }

    #[test]
    fn nms_drops_the_weaker_of_two_overlapping_boxes_with_one_label() {
        // Shifted by a third of their width, two boxes have an IoU of 0.5.
        let pair = vec![detection("cat", 0.0, 0.7), detection("cat", 0.1, 0.9)];
        let kept = greedy_nms(pair.clone(), 0.45);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].conf, 0.9);
        assert_eq!(greedy_nms(pair, 0.6).len(), 2);

        let labels = vec![detection("cat", 0.0, 0.7), detection("dog", 0.0, 0.9)];
        assert_eq!(greedy_nms(labels, 0.45).len(), 2);
        assert!(greedy_nms(Vec::new(), 0.45).is_empty());
    }

    #[test]
    fn vectors_are_normalized_without_dividing_by_zero() {
        let unit = l2_normalize(&[3.0, 4.0]);
        assert!((unit[0] - 0.6).abs() < 1e-6 && (unit[1] - 0.8).abs() < 1e-6);
        assert_eq!(l2_normalize(&[0.0, 0.0]), [0.0, 0.0]);
        assert!((cosine_similarity(&unit, &unit) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cpu_is_always_the_last_execution_provider() {
        for pref in [
            ExecutionProviderPref::Auto,
            ExecutionProviderPref::Cpu,
            ExecutionProviderPref::Cuda,
            ExecutionProviderPref::CoreMl,
            ExecutionProviderPref::DirectMl,
        ] {
            let order = execution_provider_order(pref);
            assert_eq!(order.last(), Some(&ExecutionProvider::Cpu));
        }
    }

    #[test]
    fn the_runtime_version_is_read_from_the_build_info() {
        let info = "ORT Build Info: git-branch=rel-1.20.1, git-commit-id=5c1b7cc";
        assert_eq!(extract_ort_version(info, None).as_deref(), Some("1.20.1"));
        assert_eq!(extract_ort_version("git-branch=main, x", None), None);
    }

    #[test]
    fn the_runtime_library_is_searched_in_order_and_never_in_the_current_folder() {
        let lib = onnxruntime_lib_name();
        let tmp = tempfile::tempdir().unwrap();
        let (home, exe_dir) = (tmp.path().join("home"), tmp.path().join("bin"));
        let on_path = tmp.path().join("on-path");
        let search_path =
            std::env::join_paths([Path::new(""), Path::new("relative"), &on_path]).unwrap();
        let candidates = runtime_candidates(
            Some("/from/env/lib"),
            Some(&home),
            Some(&exe_dir),
            Some(&search_path),
        );
        assert_eq!(
            candidates[..3],
            [
                PathBuf::from("/from/env/lib"),
                home.join("runtime").join(lib),
                exe_dir.join(lib)
            ]
        );
        assert!(candidates[1..]
            .iter()
            .all(|p| p.is_absolute() || p.has_root()));
        if cfg!(target_os = "windows") {
            assert_eq!(candidates.last(), Some(&on_path.join(lib)));
        }
        let unset = runtime_candidates(Some(" "), Some(&home), None, None);
        assert_eq!(unset[0], home.join("runtime").join(lib));

        assert_eq!(library_to_load(Some(&on_path)), Ok(on_path));
        let bare_name = library_to_load(None);
        if cfg!(target_os = "windows") {
            assert!(bare_name.unwrap_err().contains("ORT_DYLIB_PATH"));
        } else {
            assert_eq!(bare_name, Ok(PathBuf::from(lib)));
        }
    }

    #[test]
    fn a_failed_runtime_start_is_tried_again_once_the_library_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let (bad, good) = (tmp.path().join("bad"), tmp.path().join("good"));
        fs::write(&bad, "garbage").unwrap();
        fs::write(&good, "library").unwrap();
        let mut failed = None;
        let mut starts = 0;
        let mut start = |library: Option<&Path>, works: bool| {
            let before = starts;
            let result = start_unless_failed_before(&mut failed, library, || {
                starts += 1;
                works.then_some(()).ok_or_else(|| "bad image".to_string())
            });
            (result.is_ok(), starts - before)
        };
        assert_eq!(start(Some(&bad), false), (false, 1));
        assert_eq!(start(Some(&bad), true), (false, 0), "same file, same error");
        assert_eq!(start(Some(&good), true), (true, 1));
        // Without a file there is nothing to compare, so each call tries.
        assert_eq!(start(None, false), (false, 1));
        assert_eq!(start(None, true), (true, 1));

        assert_eq!(start(Some(&bad), false), (false, 1));
        let later =
            fs::metadata(&bad).unwrap().modified().unwrap() + std::time::Duration::from_secs(60);
        let file = fs::File::options().write(true).open(&bad).unwrap();
        file.set_modified(later).unwrap();
        drop(file);
        assert_eq!(start(Some(&bad), true), (true, 1), "the file was replaced");
    }

    fn names(count: usize) -> Vec<String> {
        (0..count).map(|i| format!("class{i}")).collect()
    }

    /// An image that fills the model input without any scaling.
    const FULL: LetterboxInfo = LetterboxInfo {
        target_w: 640,
        target_h: 640,
        scale: 1.0,
        pad_x: 0.0,
        pad_y: 0.0,
        orig_w: 640,
        orig_h: 640,
    };

    /// The decoded boxes as `(label, confidence, corners in pixels)`.
    fn decode(dims: [usize; 3], data: &[f32], classes: usize) -> Vec<(String, f32, [i32; 4])> {
        check(dims, data, classes, false).unwrap();
        decode_yolo_output(&dims, data, 0, &names(classes), &FULL, 0.3, 0.45)
            .into_iter()
            .map(|d| {
                let b = d.bbox;
                let corners = [b.x1, b.y1, b.x2, b.y2].map(|v| (v * 640.0).round() as i32);
                (d.label, d.conf, corners)
            })
            .collect()
    }

    fn check(
        dims: [usize; 3],
        data: &[f32],
        classes: usize,
        decode_grid: bool,
    ) -> Result<(), String> {
        let preprocess = PreprocessSpec {
            decode_grid,
            ..Default::default()
        };
        check_yolo_output(&dims, data, 0, &names(classes), &FULL, 0.3, &preprocess)
            .map_err(|e| e.to_string())
    }

    #[test]
    fn end_to_end_rows_are_recognized_for_any_number_of_classes() {
        let mut data = vec![0.0; 300 * 6];
        data[..6].copy_from_slice(&[64.0, 64.0, 320.0, 320.0, 0.9, 0.0]);
        for classes in [1, 2, 3] {
            let second = if classes == 1 { 0.0 } else { 1.0 };
            data[6..12].copy_from_slice(&[320.0, 320.0, 576.0, 576.0, 0.8, second]);
            assert_eq!(
                decode([1, 300, 6], &data, classes),
                [
                    ("class0".to_string(), 0.9, [64, 64, 320, 320]),
                    (format!("class{second}"), 0.8, [320, 320, 576, 576]),
                ],
                "{classes} classes"
            );
        }
    }

    #[test]
    fn end_to_end_rows_may_be_padded_with_negative_values() {
        for classes in [1, 2, 3] {
            let last = classes - 1;
            let expected = [(format!("class{last}"), 0.9, [64, 64, 320, 320])];
            // Exports with a dynamic row count can have as many rows as a YOLOv8 head has channels.
            for rows in [300, 4 + classes, 1] {
                for padding in [-1.0, 0.0] {
                    let mut data = vec![padding; rows * 6];
                    data[..6].copy_from_slice(&[64.0, 64.0, 320.0, 320.0, 0.9, last as f32]);
                    assert_eq!(
                        decode([1, rows, 6], &data, classes),
                        expected,
                        "{classes} classes, {rows} rows, padding {padding}"
                    );
                }
            }
        }
    }

    /// Column 4 is the score of the first class here, so an image with the second class only has no row whose
    /// "score" reaches the floor.
    #[test]
    fn a_short_transposed_head_with_two_classes_is_not_end_to_end() {
        let anchors = 336;
        let mut rows = [10.0, 10.0, 8.0, 8.0, 0.001, 0.002].repeat(anchors);
        rows[..6].copy_from_slice(&[320.0, 320.0, 64.0, 128.0, 0.1, 0.9]);
        assert_eq!(
            decode([1, anchors, 6], &rows, 2),
            [("class1".to_string(), 0.9, [288, 256, 352, 384])]
        );
    }

    #[test]
    fn six_values_per_anchor_still_mean_yolov8_or_yolov5_in_real_heads() {
        let anchors = 8400;
        let (cx, cy, w, h) = (320.0, 320.0, 64.0, 128.0);
        let corners = [288, 256, 352, 384];

        let mut rows = vec![0.0; anchors * 6];
        rows[..6].copy_from_slice(&[cx, cy, w, h, 0.1, 0.9]);
        assert_eq!(
            decode([1, anchors, 6], &rows, 2),
            [("class1".to_string(), 0.9, corners)]
        );

        let mut columns = vec![0.0; anchors * 6];
        for (i, value) in [cx, cy, w, h, 0.1, 0.9].into_iter().enumerate() {
            columns[i * anchors] = value;
        }
        assert_eq!(
            decode([1, 6, anchors], &columns, 2),
            [("class1".to_string(), 0.9, corners)]
        );

        rows[..6].copy_from_slice(&[cx, cy, w, h, 0.5, 0.8]);
        assert_eq!(
            decode([1, anchors, 6], &rows, 1),
            [("class0".to_string(), 0.4, corners)]
        );
    }

    #[test]
    fn a_yolo_output_that_fits_no_layout_is_an_error() {
        let error = check([1, 84, 100], &[0.0; 8400], 3, false).unwrap_err();
        assert!(error.contains("[1, 84, 100]"), "{error}");
        assert!(error.contains("3 classes"), "{error}");

        assert!(check([1, 84, 100], &[0.0; 8400], 80, false).is_ok());
        assert!(check([1, 100, 84], &[0.0; 8400], 80, false).is_ok());
        assert!(check([1, 100, 85], &[0.0; 8500], 80, false).is_ok());
        assert!(check([1, 100, 6], &[0.0; 600], 80, false).is_ok());
        assert!(check([1, 84, 100], &[0.0; 100], 80, false).is_err());

        // The raw YOLOX grid has to match the input size: 640 px give 8400 anchors.
        assert!(check([1, 8400, 6], &[0.0; 50_400], 1, true).is_ok());
        let error = check([1, 100, 6], &[0.0; 600], 1, true).unwrap_err();
        assert!(error.contains("decode_grid"), "{error}");

        // The grid leaves no doubt about the layout, so the class count has to match exactly.
        let yolox = vec![0.0; 8400 * 85];
        assert!(check([1, 8400, 85], &yolox, 80, true).is_ok());
        for classes in [3, 81] {
            let error = check([1, 8400, 85], &yolox, classes, true).unwrap_err();
            let (misfit, expected) = (
                format!("does not fit {classes} classes"),
                format!("expected {} attributes", 5 + classes),
            );
            assert!(
                error.contains(&misfit) && error.contains(&expected),
                "{error}"
            );
        }
    }

    #[test]
    fn classifier_outputs_may_keep_their_spatial_dimensions() {
        let count = |shape: &[i64], len, batch| class_count(shape, len, batch).ok();
        assert_eq!(count(&[1, 3], 3, 1), Some(3));
        assert_eq!(count(&[1, 3, 1, 1], 3, 1), Some(3));
        assert_eq!(count(&[2, 3], 6, 2), Some(3));
        assert_eq!(count(&[1, 1], 1, 1), Some(1));
        assert_eq!(count(&[1, 1, 1, 1], 1, 1), Some(1));
        assert_eq!(count(&[2, 3], 5, 2), None);
        assert_eq!(count(&[1, 3], 3, 2), None);
        // Or with leading dimensions of size 1.
        assert_eq!(count(&[3], 3, 1), Some(3));
        assert_eq!(count(&[1, 1, 3], 3, 1), Some(3));
        assert_eq!(count(&[1, 1, 1, 3], 3, 1), Some(3));
        assert_eq!(count(&[2, 1, 3], 6, 2), Some(3));
        assert_eq!(count(&[1, 3, 7, 7], 147, 1), None);
        assert_eq!(count(&[1, 2, 3], 6, 1), None);
        assert_eq!(count(&[3, 2], 6, 2), None);
        assert_eq!(count(&[1, 0], 0, 1), None);
        assert_eq!(count(&[], 1, 1), None);
    }

    #[test]
    fn a_dbnet_map_gives_one_box_per_block() {
        let (w, h) = (64usize, 32usize);
        let mut map = vec![0.0; w * h];
        assert!(extract_dbnet_boxes(&map, w, h, 0.3).is_empty());

        let blocks = [(4usize, 3usize), (36, 20)];
        for (left, top) in blocks {
            for y in top..top + 6 {
                map[y * w + left..y * w + left + 20].fill(0.9);
            }
        }
        let boxes = extract_dbnet_boxes(&map, w, h, 0.3);
        assert_eq!(boxes.len(), 2);
        for (b, (left, top)) in boxes.iter().zip(blocks) {
            assert!(b.x1 * 64.0 <= left as f32 && b.x2 * 64.0 >= (left + 20) as f32);
            assert!(b.y1 * 32.0 <= top as f32 && b.y2 * 32.0 >= (top + 6) as f32);
        }
        // A map that is too short for its size is ignored.
        assert!(extract_dbnet_boxes(&map[1..], w, h, 0.3).is_empty());
    }

    /// Cuts a whole mask into the tiles of a `w`x`h` image and stitches them. Each tile misses the
    /// marks next to its cut edges, like a detector that sees only half a letter.
    fn stitch(w: u32, h: u32, whole: &TextMask) -> TextMask {
        const BLIND: usize = 24;
        let mut stitched = StitchedMask::new(w, h);
        assert_eq!(stitched.mask.width, whole.width);
        assert_eq!(stitched.mask.height, whole.height);
        let scaled = |v: u32| (f64::from(v) * stitched.scale).round() as usize;
        let tiles = long_image_tiles(w, h, OCR_DET_SIDE).unwrap();
        let masks: Vec<_> = tiles
            .iter()
            .map(|&[x1, y1, x2, y2]| {
                let (left, top) = (scaled(x1), scaled(y1));
                let mut mask = TextMask::empty(scaled(x2 - x1), scaled(y2 - y1));
                for y in 0..mask.height {
                    for x in 0..mask.width {
                        let blind = (y1 > 0 && y < BLIND)
                            || (y2 < h && y + BLIND >= mask.height)
                            || (x1 > 0 && x < BLIND)
                            || (x2 < w && x + BLIND >= mask.width);
                        let (wx, wy) = (left + x, top + y);
                        mask.marked[y * mask.width + x] = !blind
                            && wx < whole.width
                            && wy < whole.height
                            && whole.marked[wy * whole.width + wx];
                    }
                }
                mask
            })
            .collect();
        for (mask, tile) in masks.iter().zip(&tiles) {
            stitched.add(mask, tile[0], tile[1]);
        }
        stitched.mask
    }

    #[test]
    fn tiles_of_a_long_page_give_the_boxes_of_the_whole_page() {
        // A 1280x7390 page is seen at 3/4 of its size, with a text line every 30 pixels.
        let mut page = TextMask::empty(960, 5543);
        let lines = (10..5520).step_by(30);
        for top in lines.clone() {
            for y in top..top + 10 {
                page.marked[y * 960 + 40..y * 960 + 700].fill(true);
            }
        }
        let boxes = stitch(1280, 7390, &page).into_boxes();
        assert_eq!(boxes.len(), lines.count());
        assert_eq!(boxes, page.into_boxes());

        // One line along the whole width of a strip crosses every tile edge.
        let mut strip = TextMask::empty(6000, 60);
        for y in 20..36 {
            strip.marked[y * 6000 + 10..y * 6000 + 5990].fill(true);
        }
        let boxes = stitch(6000, 60, &strip).into_boxes();
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes, strip.into_boxes());
    }

    #[test]
    fn a_long_image_is_read_in_tiles_unless_its_text_is_large() {
        for (w, h) in [
            (1080, 2400),
            (1290, 2796),
            (1440, 3200),
            (2400, 1080),
            (1280, 2400),
        ] {
            assert!(whole_image_may_do(w, h), "{w}x{h}");
        }
        for (w, h) in [
            (1280, 4800),
            (1280, 7390),
            (2560, 4800),
            (1900, 60),
            (400, 1600),
        ] {
            assert!(!whole_image_may_do(w, h), "{w}x{h}");
        }

        // Marks of text lines with these heights, as the detector gives them for a phone screen.
        let tall = |heights: &[usize]| {
            let mut mask = TextMask::empty(432, 960);
            for (i, &height) in heights.iter().enumerate() {
                for y in 30 + i * 40..30 + i * 40 + height {
                    mask.marked[y * 432 + 40..y * 432 + 300].fill(true);
                }
            }
            let boxes = mask.into_boxes();
            assert_eq!(boxes.len(), heights.len());
            lines_are_tall(&boxes, 960.0)
        };
        assert!(tall(&[7; 20]));
        assert!(!tall(&[6; 20]));
        // One small label among many lines does not matter, small text below a headline does.
        assert!(tall(&[7, 7, 9, 12, 7, 8, 7, 7, 4]));
        assert!(!tall(&[20, 20, 20, 5, 5]));
        // Without any text in sight only the tiles can tell.
        assert!(!tall(&[]));

        // A headline that was found, and below it small letters that were not.
        let page = |letters: std::ops::Range<u32>| DecodedImage {
            path: PathBuf::new(),
            width: 320,
            height: 640,
            rgb: (0..640)
                .flat_map(|y| (0..320).map(move |x| (x, y)))
                .flat_map(|(x, y)| {
                    [if letters.contains(&y) && x % 4 < 2 {
                        90u8
                    } else {
                        250
                    }; 3]
                })
                .collect(),
        };
        let headline = [BoundingBox::new(0.0, 0.0, 1.0, 0.2)];
        assert!(boxes_hold_the_detail(&page(16..112), &headline));
        assert!(!boxes_hold_the_detail(&page(16..240), &headline));
    }

    #[test]
    fn a_very_long_line_is_cut_between_words() {
        // Letters of 4 columns with gaps of 2, and a gap of 12 after every tenth letter.
        const WORD: u32 = 70;
        let (width, height) = (WORD * 30, 20u32);
        let is_letter = |x: u32| x % WORD < 58 && x % WORD % 6 < 4;
        let rgb = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .flat_map(|(x, y)| [if is_letter(x) && y % 2 == 0 { 0u8 } else { 255 }; 3])
            .collect();
        let line = DecodedImage {
            path: PathBuf::new(),
            width,
            height,
            rgb,
        };
        let pieces = split_long_line(&line, 500);
        assert_eq!(pieces[0].start, 0);
        assert_eq!(pieces.last().unwrap().end, width);
        assert!(pieces.iter().all(|p| p.end - p.start <= 500));
        for pair in pieces.windows(2) {
            assert_eq!(pair[0].end, pair[1].start);
            assert!(pair[1].start % WORD >= 58, "cut at {}", pair[1].start);
            assert!(pair[1].after_space);
        }
        // Even a line without any gap is cut and ends.
        let solid = DecodedImage {
            rgb: vec![0; line.rgb.len()],
            ..line
        };
        let pieces = split_long_line(&solid, 1);
        assert!(pieces.iter().all(|p| p.end > p.start));
        assert_eq!(pieces.last().unwrap().end, width);
    }

    #[test]
    fn a_long_text_line_keeps_its_proportions() {
        let line = DecodedImage {
            path: PathBuf::new(),
            width: 1900,
            height: 40,
            rgb: vec![255; 1900 * 40 * 3],
        };
        let (_, width, height) =
            resize_ocr_rec_crop(&line, OCR_REC_HEIGHT, 320, OCR_REC_MAX_WIDTH).unwrap();
        assert_eq!((width, height), (2280, 48));
    }

    fn clip_manifest() -> Manifest {
        let weight = |name: &str| WeightSource {
            name: name.into(),
            url: String::new(),
            sha256: String::new(),
            size_bytes: None,
        };
        Manifest {
            id: "clip/test".into(),
            version: "1.0.0".into(),
            license: "MIT".into(),
            commercial_use: Some(true),
            description: String::new(),
            role: Role::OpenVocab,
            cost: CostTier::High,
            runner: "onnx-clip".into(),
            default_conf: 0.2,
            cache_conf_floor: None,
            est_ms: None,
            input_size: None,
            classes: vec![],
            tags: vec![],
            aliases: BTreeMap::new(),
            weights: vec![weight("vision.onnx"), weight("text.onnx")],
            assets: vec![],
            plugin: None,
            preprocess: Default::default(),
        }
    }

    #[test]
    fn clip_does_not_score_a_prompt_without_its_text_model_and_vocabulary() {
        let tmp = tempfile::tempdir().unwrap();
        let (vision, text) = (tmp.path().join("v.onnx"), tmp.path().join("t.onnx"));
        let score = |weights: &[&PathBuf]| {
            let weights = weights.iter().map(|&p| p.clone()).collect();
            OnnxClipRunner::new(clip_manifest(), weights, ExecutionProviderPref::Cpu)
                .with_paths(PicgrepPaths::from_root(tmp.path().join("home")))
                .score_cached_embedding(&[1.0, 0.0], 0.0, &["two cats".into()])
                .unwrap_err()
        };
        assert!(matches!(score(&[&vision, &text]), RunnerError::MissingWeight(p) if p == text));
        let error = score(&[&vision]).to_string();
        assert!(error.contains("no CLIP text model"), "{error}");

        fs::write(&text, "").unwrap();
        let error = score(&[&vision, &text]).to_string();
        assert!(
            error.contains("vocab.json") && error.contains("merges.txt"),
            "{error}"
        );
    }
}
