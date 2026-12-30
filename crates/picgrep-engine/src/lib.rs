//! Cost-based query planner, bounded-memory concurrent execution pipeline, explainability, and contact sheet generator.

pub mod advisor;
pub mod contact_sheet;
pub mod error;
pub mod planner;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

pub use advisor::{
    advise_query, AdvisoryStage, ClauseAnalysis, ClauseCoverage, PackSummary, PlanReadiness,
    QueryPlanReport, VlmRequirement,
};
pub use contact_sheet::{generate_contact_sheet, ContactSheetOptions};
use crossbeam_channel::bounded;
pub use error::EngineError;
use ignore::overrides::OverrideBuilder;
use ignore::WalkBuilder;
use picgrep_cache::{CacheKey, CacheStore};
use picgrep_core::{InferenceOutput, Manifest, PicgrepConfig, PicgrepPaths};
use picgrep_dsl::{
    compile_query, evaluate_partial, EvalContext, EvalTraceNode, MatchedBox, ResolvedQuery, TriBool,
};
use picgrep_runners::{
    build_runner, compute_visual_embedding, cosine_similarity, decode_image_bytes_with_limit,
    is_raw_extension, is_supported_image_extension, DecodedImage, Runner,
};
pub use planner::{ExecutionPlan, PlanStage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Standard Unix `grep`-compatible exit codes for `picgrep`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ExitCode {
    Match = 0,
    NoMatch = 1,
    Error = 2,
}

/// Execution options for a query run.
#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub recursive: bool,
    pub invert_match: bool,
    pub limit: Option<usize>,
    pub no_cache: bool,
    pub explain: bool,
    /// Bounded batch size for parallel chunk processing (keeps RAM constant even on 100k+ files).
    pub chunk_size: usize,
    /// Glob/gitignore patterns passed via `--exclude` (supports `!pattern` to re-include).
    pub exclude_patterns: Vec<String>,
    /// Maximum allowed image size in megapixels before skipping (prevents OOM / decompression bombs).
    pub max_megapixels: Option<f64>,
    /// Optional reference visual embedding for `--similar <image>` scoring & ranking.
    pub similarity_ref: Option<Vec<f32>>,
    /// When `true` (e.g., `picgrep --top N 'clip:"..."'`), open-vocabulary CLIP stages score all
    /// candidates down to `0.0` so the CLI can rank surviving matches descending by cosine similarity.
    pub open_vocab_rank_mode: bool,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            recursive: false,
            invert_match: false,
            limit: None,
            no_cache: false,
            explain: false,
            chunk_size: 64,
            exclude_patterns: Vec::new(),
            max_megapixels: Some(100.0),
            similarity_ref: None,
            open_vocab_rank_mode: false,
        }
    }
}

/// Default noisy system, dependency, and photo-library cache directories skipped during recursive scans.
const DEFAULT_EXCLUDED_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "bower_components",
    "site-packages",
    "dist-packages",
    "__pycache__",
    "$RECYCLE.BIN",
    "System Volume Information",
    "@eaDir",
    "#recycle",
    "#snapshot",
    "@Recycle",
    "@Recently-Snapshot",
];

fn is_default_excluded_dir(name: &str) -> bool {
    if DEFAULT_EXCLUDED_DIRS
        .iter()
        .any(|d| d.eq_ignore_ascii_case(name))
    {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".lrdata")
        || lower.ends_with(".lrlibrary")
        || lower.ends_with(".photoslibrary")
        || lower.starts_with("appdata_")
}

/// Skips a camera RAW file when a sibling JPEG with the exact same stem exists in the same folder
/// (prevents double-counting RAW+JPEG camera pairs unless `.jpg` files are excluded).
fn has_sibling_jpeg(path: &Path, skip_jpg: bool) -> bool {
    if skip_jpg || !is_raw_extension(path) {
        return false;
    }
    let Some(stem) = path.file_stem() else {
        return false;
    };
    let Some(parent) = path.parent() else {
        return false;
    };
    for ext in ["jpg", "jpeg", "JPG", "JPEG"] {
        let mut candidate = stem.to_os_string();
        candidate.push(".");
        candidate.push(ext);
        if parent.join(candidate).is_file() {
            return true;
        }
    }
    false
}

/// Input targets for a query run: filesystem paths or piped stdin paths.
#[derive(Debug, Clone)]
pub enum SearchInput {
    Paths(Vec<PathBuf>),
    StdinPaths(Vec<PathBuf>),
}

/// Single matched image record emitted as soon as found (FR-5.1, FR-5.2).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchRecord {
    pub path: PathBuf,
    pub blake3: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub similarity_score: Option<f32>,
    pub matched_boxes: Vec<MatchedBox>,
    pub outputs: BTreeMap<String, InferenceOutput>,
}

/// Per-image diagnostic record for `--explain` (FR-5.3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageExplain {
    pub path: PathBuf,
    pub matched: bool,
    pub short_circuited: bool,
    pub stages_executed: Vec<String>,
    pub stages_cached: Vec<String>,
    pub trace: EvalTraceNode,
}

/// Complete run statistics and optional explainability traces.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSummary {
    pub plan: ExecutionPlan,
    pub total_scanned: u64,
    pub total_matched: u64,
    pub corrupt_skipped: u64,
    pub short_circuited: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub elapsed_ms: u64,
    pub explains: Vec<ImageExplain>,
}

impl RunSummary {
    pub fn cache_hit_ratio(&self) -> f64 {
        let total = self.cache_hits + self.cache_misses;
        if total == 0 {
            0.0
        } else {
            (self.cache_hits as f64) / (total as f64)
        }
    }

    pub fn format_explain(&self) -> String {
        let mut out = self.plan.format_dry_run();
        out.push_str(&format!(
            "\nExecution Summary:\n  scanned: {} | matched: {} | corrupt skipped: {} | short-circuited: {}\n  cache: {} hits / {} misses ({:.1}% hit rate) | elapsed: {} ms\n",
            self.total_scanned,
            self.total_matched,
            self.corrupt_skipped,
            self.short_circuited,
            self.cache_hits,
            self.cache_misses,
            self.cache_hit_ratio() * 100.0,
            self.elapsed_ms
        ));
        if !self.explains.is_empty() {
            out.push_str("\nPer-Image Breakdown:\n");
            for ex in &self.explains {
                let status = if ex.matched { "MATCH" } else { "NO-MATCH" };
                let sc = if ex.short_circuited {
                    " [short-circuited]"
                } else {
                    ""
                };
                out.push_str(&format!("  {} -> {}{}\n", ex.path.display(), status, sc));
                if !ex.stages_cached.is_empty() {
                    out.push_str(&format!(
                        "    cache hits: {}\n",
                        ex.stages_cached.join(", ")
                    ));
                }
                if !ex.stages_executed.is_empty() {
                    out.push_str(&format!(
                        "    inferred:   {}\n",
                        ex.stages_executed.join(", ")
                    ));
                }
                format_trace_tree(&ex.trace, 4, &mut out);
            }
        }
        out
    }
}

fn format_trace_tree(node: &EvalTraceNode, indent: usize, out: &mut String) {
    let pad = " ".repeat(indent);
    out.push_str(&format!(
        "{pad}- {}: {:?} ({})\n",
        node.description, node.verdict, node.detail
    ));
    for child in &node.children {
        format_trace_tree(child, indent + 2, out);
    }
}

/// Core query execution engine supporting custom runner injection (for tests) or real manifest-backed runners.
pub struct SearchEngine {
    manifests: Vec<Manifest>,
    runners: BTreeMap<String, Arc<dyn Runner>>,
    cache: Arc<CacheStore>,
    /// Execution provider tag (`"cpu"`, `"cuda"`, `"directml"`, `"coreml"`, `"auto"`)
    /// used to isolate adaptive EMA latency measurements per hardware backend.
    provider: String,
}

impl SearchEngine {
    /// Creates an engine using installed manifests, `~/.picgrep` paths/config, and SQLite WAL cache.
    pub fn from_installed(
        manifests: Vec<Manifest>,
        paths: &PicgrepPaths,
        config: &PicgrepConfig,
        cache: Arc<CacheStore>,
    ) -> Result<Self, EngineError> {
        let mut runners: BTreeMap<String, Arc<dyn Runner>> = BTreeMap::new();
        for m in &manifests {
            let runner = build_runner(m, paths, config)?;
            runners.insert(m.id.clone(), runner);
        }
        Ok(Self {
            manifests,
            runners,
            cache,
            provider: config.execution_provider.as_str().to_string(),
        })
    }

    /// Creates an engine with explicitly provided runners (defaults to `"cpu"` timing scope).
    pub fn with_runners(
        manifests: Vec<Manifest>,
        runners: BTreeMap<String, Arc<dyn Runner>>,
        cache: Arc<CacheStore>,
    ) -> Self {
        Self::with_runners_and_provider(manifests, runners, cache, "cpu")
    }

    /// Creates an engine with explicitly provided runners and execution provider tag for adaptive timing isolation.
    pub fn with_runners_and_provider(
        manifests: Vec<Manifest>,
        runners: BTreeMap<String, Arc<dyn Runner>>,
        cache: Arc<CacheStore>,
        provider: impl Into<String>,
    ) -> Self {
        Self {
            manifests,
            runners,
            cache,
            provider: provider.into(),
        }
    }

    /// Compiles and plans a query without executing it (Dry-Run Plan), factoring in provider-scoped adaptive timings.
    pub fn plan_query(&self, query: &str) -> Result<(ResolvedQuery, ExecutionPlan), EngineError> {
        let resolved = compile_query(query, &self.manifests)?;
        let timings = self
            .cache
            .get_timings_for_provider(&self.provider)
            .unwrap_or_default();
        let plan = ExecutionPlan::from_resolved_with_timings(&resolved, &timings);
        Ok((resolved, plan))
    }

    /// Executes `query` over `input` using bounded-channel discovery and parallel short-circuiting evaluation,
    /// streaming every `MatchRecord` to `on_match` immediately as it is found.
    pub fn execute<F>(
        &self,
        query: &str,
        input: SearchInput,
        opts: &SearchOptions,
        mut on_match: F,
    ) -> Result<RunSummary, EngineError>
    where
        F: FnMut(&MatchRecord),
    {
        let start = Instant::now();
        let (mut resolved, plan) = self.plan_query(query)?;
        if opts.open_vocab_rank_mode {
            lower_open_vocab_thresholds(&mut resolved.expr);
        }

        // Bounded discovery channel keeps memory constant even over 100k+ image trees.
        let (tx, rx) = bounded::<PathBuf>(512);
        let recursive = opts.recursive;
        let exclude_patterns = opts.exclude_patterns.clone();

        let walker_handle = thread::spawn(move || match input {
            SearchInput::StdinPaths(paths) => {
                for p in paths {
                    if tx.send(p).is_err() {
                        break;
                    }
                }
            }
            SearchInput::Paths(roots) => {
                let targets = if roots.is_empty() {
                    vec![PathBuf::from(".")]
                } else {
                    roots
                };
                let skip_jpg = exclude_patterns
                    .iter()
                    .any(|p| p.to_ascii_lowercase().contains("*.jpg"));
                let reinclude_hidden = exclude_patterns.iter().any(|p| p.starts_with('!'));
                for root in targets {
                    if root.is_file() {
                        if tx.send(root).is_err() {
                            return;
                        }
                        continue;
                    }
                    let mut wb = WalkBuilder::new(&root);
                    wb.standard_filters(false)
                        .hidden(false)
                        .sort_by_file_name(|a, b| a.cmp(b));
                    if !recursive {
                        wb.max_depth(Some(1));
                    }
                    if !exclude_patterns.is_empty() {
                        let mut ob = OverrideBuilder::new(&root);
                        for pat in &exclude_patterns {
                            if let Some(stripped) = pat.strip_prefix('!') {
                                let _ = ob.add(stripped);
                            } else {
                                let _ = ob.add(&format!("!{pat}"));
                            }
                        }
                        if let Ok(ov) = ob.build() {
                            wb.overrides(ov);
                        }
                    }
                    if !reinclude_hidden {
                        wb.filter_entry(|e| {
                            if e.depth() == 0 {
                                return true;
                            }
                            if e.file_type().is_some_and(|ft| ft.is_dir()) {
                                let name = e.file_name().to_string_lossy();
                                return !is_default_excluded_dir(&name);
                            }
                            true
                        });
                    }
                    for entry in wb.build().flatten() {
                        let path = entry.path();
                        if path.is_file()
                            && is_supported_image_extension(path)
                            && !has_sibling_jpeg(path, skip_jpg)
                            && tx.send(path.to_path_buf()).is_err()
                        {
                            return;
                        }
                    }
                }
            }
        });

        let total_scanned = AtomicU64::new(0);
        let corrupt_skipped = AtomicU64::new(0);
        let short_circuited = AtomicU64::new(0);
        let cache_hits = AtomicU64::new(0);
        let cache_misses = AtomicU64::new(0);
        let mut total_matched = 0u64;
        let mut explains = Vec::new();
        let chunk_size = opts.chunk_size.max(1);
        let mut limit_reached = false;

        loop {
            if limit_reached {
                break;
            }
            let mut batch_paths = Vec::with_capacity(chunk_size);
            while batch_paths.len() < chunk_size {
                match rx.recv() {
                    Ok(p) => batch_paths.push(p),
                    Err(_) => break,
                }
            }
            if batch_paths.is_empty() {
                break;
            }

            // Evaluate chunk in parallel with Rayon; results remain in deterministic `batch_paths` order!
            let outcomes: Vec<Result<Option<ImageOutcome>, EngineError>> = batch_paths
                .par_iter()
                .map(|path| {
                    total_scanned.fetch_add(1, Ordering::Relaxed);
                    self.process_single_image(
                        path,
                        &resolved,
                        &plan,
                        opts,
                        &corrupt_skipped,
                        &short_circuited,
                        &cache_hits,
                        &cache_misses,
                    )
                })
                .collect();

            for item in outcomes {
                let Some(outcome) = item? else {
                    continue;
                };
                if opts.explain {
                    explains.push(outcome.explain);
                }
                if let Some(rec) = outcome.matched_record {
                    on_match(&rec);
                    total_matched += 1;
                    if let Some(limit) = opts.limit {
                        if total_matched as usize >= limit {
                            limit_reached = true;
                            break;
                        }
                    }
                }
            }
        }

        drop(rx);
        let _ = walker_handle.join();

        Ok(RunSummary {
            plan,
            total_scanned: total_scanned.load(Ordering::Relaxed),
            total_matched,
            corrupt_skipped: corrupt_skipped.load(Ordering::Relaxed),
            short_circuited: short_circuited.load(Ordering::Relaxed),
            cache_hits: cache_hits.load(Ordering::Relaxed),
            cache_misses: cache_misses.load(Ordering::Relaxed),
            elapsed_ms: start.elapsed().as_millis() as u64,
            explains,
        })
    }

    /// Standalone visual similarity search (`--similar <image>` without a DSL filter):
    /// walks `input`, decodes images with the megapixel guard, scores every valid image against
    /// `ref_embedding` via cosine similarity, and returns all scored `MatchRecord`s sorted descending.
    pub fn execute_similarity_only(
        &self,
        ref_embedding: &[f32],
        input: SearchInput,
        opts: &SearchOptions,
    ) -> Result<(Vec<MatchRecord>, u64, u64), EngineError> {
        let (tx, rx) = bounded::<PathBuf>(512);
        let recursive = opts.recursive;
        let exclude_patterns = opts.exclude_patterns.clone();

        let walker_handle = thread::spawn(move || match input {
            SearchInput::StdinPaths(paths) => {
                for p in paths {
                    if tx.send(p).is_err() {
                        break;
                    }
                }
            }
            SearchInput::Paths(roots) => {
                let targets = if roots.is_empty() {
                    vec![PathBuf::from(".")]
                } else {
                    roots
                };
                let skip_jpg = exclude_patterns
                    .iter()
                    .any(|p| p.to_ascii_lowercase().contains("*.jpg"));
                let reinclude_hidden = exclude_patterns.iter().any(|p| p.starts_with('!'));
                for root in targets {
                    if root.is_file() {
                        if tx.send(root).is_err() {
                            return;
                        }
                        continue;
                    }
                    let mut wb = WalkBuilder::new(&root);
                    wb.standard_filters(false)
                        .hidden(false)
                        .sort_by_file_name(|a, b| a.cmp(b));
                    if !recursive {
                        wb.max_depth(Some(1));
                    }
                    if !exclude_patterns.is_empty() {
                        let mut ob = OverrideBuilder::new(&root);
                        for pat in &exclude_patterns {
                            if let Some(stripped) = pat.strip_prefix('!') {
                                let _ = ob.add(stripped);
                            } else {
                                let _ = ob.add(&format!("!{pat}"));
                            }
                        }
                        if let Ok(ov) = ob.build() {
                            wb.overrides(ov);
                        }
                    }
                    if !reinclude_hidden {
                        wb.filter_entry(|e| {
                            if e.depth() == 0 {
                                return true;
                            }
                            if e.file_type().is_some_and(|ft| ft.is_dir()) {
                                let name = e.file_name().to_string_lossy();
                                return !is_default_excluded_dir(&name);
                            }
                            true
                        });
                    }
                    for entry in wb.build().flatten() {
                        let path = entry.path();
                        if path.is_file()
                            && is_supported_image_extension(path)
                            && !has_sibling_jpeg(path, skip_jpg)
                            && tx.send(path.to_path_buf()).is_err()
                        {
                            return;
                        }
                    }
                }
            }
        });

        let total_scanned = AtomicU64::new(0);
        let corrupt_skipped = AtomicU64::new(0);
        let mut records: Vec<MatchRecord> = Vec::new();
        let chunk_size = opts.chunk_size.max(1);

        loop {
            let mut batch_paths = Vec::with_capacity(chunk_size);
            while batch_paths.len() < chunk_size {
                match rx.recv() {
                    Ok(p) => batch_paths.push(p),
                    Err(_) => break,
                }
            }
            if batch_paths.is_empty() {
                break;
            }
            let scored: Vec<Option<MatchRecord>> = batch_paths
                .par_iter()
                .map(|path| {
                    total_scanned.fetch_add(1, Ordering::Relaxed);
                    let bytes = match fs::read(path) {
                        Ok(b) => b,
                        Err(err) => {
                            eprintln!(
                                "warning: skipping unreadable file `{}`: {err}",
                                path.display()
                            );
                            corrupt_skipped.fetch_add(1, Ordering::Relaxed);
                            return None;
                        }
                    };
                    let blake3_hash = blake3::hash(&bytes).to_hex().to_string();
                    let img = match decode_image_bytes_with_limit(path, &bytes, opts.max_megapixels)
                    {
                        Ok(i) => i,
                        Err(err) => {
                            eprintln!("warning: skipping image `{}`: {err}", path.display());
                            corrupt_skipped.fetch_add(1, Ordering::Relaxed);
                            return None;
                        }
                    };
                    let emb = compute_visual_embedding(&img);
                    let score = cosine_similarity(ref_embedding, &emb);
                    Some(MatchRecord {
                        path: path.to_path_buf(),
                        blake3: blake3_hash,
                        similarity_score: Some(score),
                        matched_boxes: Vec::new(),
                        outputs: BTreeMap::new(),
                    })
                })
                .collect();
            records.extend(scored.into_iter().flatten());
        }

        drop(rx);
        let _ = walker_handle.join();

        records.sort_by(|a, b| {
            let sb = b.similarity_score.unwrap_or(f32::NEG_INFINITY);
            let sa = a.similarity_score.unwrap_or(f32::NEG_INFINITY);
            sb.total_cmp(&sa).then_with(|| a.path.cmp(&b.path))
        });

        Ok((
            records,
            total_scanned.load(Ordering::Relaxed),
            corrupt_skipped.load(Ordering::Relaxed),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn process_single_image(
        &self,
        path: &Path,
        resolved: &ResolvedQuery,
        plan: &ExecutionPlan,
        opts: &SearchOptions,
        corrupt_skipped: &AtomicU64,
        short_circuited: &AtomicU64,
        cache_hits: &AtomicU64,
        cache_misses: &AtomicU64,
    ) -> Result<Option<ImageOutcome>, EngineError> {
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(err) => {
                eprintln!(
                    "warning: skipping unreadable file `{}`: {err}",
                    path.display()
                );
                corrupt_skipped.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
        };
        let blake3_hash = blake3::hash(&bytes).to_hex().to_string();

        let mut ctx = EvalContext::new();
        let mut decoded_cache: Option<DecodedImage> = None;
        let mut stages_executed = Vec::new();
        let mut stages_cached = Vec::new();
        let mut did_short_circuit = false;

        for (stage_idx, stage) in plan.stages.iter().enumerate() {
            let is_open_vocab_stage = !stage.open_vocab_prompts.is_empty();
            let effective_conf_floor = if opts.open_vocab_rank_mode && is_open_vocab_stage {
                0.0
            } else {
                stage.conf_floor
            };
            let cache_floor = if is_open_vocab_stage {
                0.0
            } else {
                stage.conf_floor
            };
            let cache_key = CacheKey::new(
                &blake3_hash,
                &stage.package_id,
                &stage.package_version,
                cache_floor,
            );

            let cached = if opts.no_cache {
                None
            } else {
                self.cache.get(&cache_key)?
            };

            let output = if let Some(mut hit) = cached {
                cache_hits.fetch_add(1, Ordering::Relaxed);
                stages_cached.push(stage.package_id.clone());
                if is_open_vocab_stage {
                    if let (Some(emb), Some(runner)) = (
                        hit.embedding.as_deref(),
                        self.runners.get(&stage.package_id),
                    ) {
                        hit.scene_tags = runner.score_cached_embedding(
                            emb,
                            effective_conf_floor,
                            &stage.open_vocab_prompts,
                        )?;
                    }
                }
                hit
            } else {
                cache_misses.fetch_add(1, Ordering::Relaxed);
                if decoded_cache.is_none() {
                    match decode_image_bytes_with_limit(path, &bytes, opts.max_megapixels) {
                        Ok(img) => decoded_cache = Some(img),
                        Err(err) => {
                            eprintln!("warning: skipping image `{}`: {err}", path.display());
                            corrupt_skipped.fetch_add(1, Ordering::Relaxed);
                            return Ok(None);
                        }
                    }
                }
                let img = decoded_cache.as_ref().unwrap();
                let runner = self.runners.get(&stage.package_id).ok_or_else(|| {
                    picgrep_runners::RunnerError::UnsupportedRunner(stage.package_id.clone())
                })?;

                let batch_slice = &[img];
                let (mut batch_out, per_image_ms) = runner.infer_batch_timed(
                    batch_slice,
                    effective_conf_floor,
                    &stage.open_vocab_prompts,
                )?;
                if !opts.no_cache {
                    let _ = self.cache.record_timing(
                        &stage.package_id,
                        &stage.package_version,
                        &self.provider,
                        per_image_ms,
                    );
                }
                let out = batch_out.pop().unwrap_or_default();

                // If this stage is an enricher targeting detector boxes (e.g. `red mug`), enrich those boxes!
                if !stage.enrich_targets.is_empty() {
                    for target_pkg in &stage.enrich_targets {
                        if let Some(target_out) = ctx.outputs.get_mut(target_pkg) {
                            runner.enrich_detections(
                                img,
                                &mut target_out.detections,
                                stage.conf_floor,
                            )?;
                        }
                    }
                }

                stages_executed.push(stage.package_id.clone());
                if !opts.no_cache {
                    self.cache.put(&cache_key, &out)?;
                }
                out
            };

            // Also run crop enrichment if enricher came from cache and target detections don't have attrs yet
            if !stage.enrich_targets.is_empty()
                && stages_cached.last().map(String::as_str) == Some(stage.package_id.as_str())
            {
                if let Some(runner) = self.runners.get(&stage.package_id) {
                    let needs_enrich = stage.enrich_targets.iter().any(|t| {
                        ctx.outputs
                            .get(t)
                            .is_some_and(|o| o.detections.iter().any(|d| d.attrs.is_empty()))
                    });
                    if needs_enrich {
                        if decoded_cache.is_none() {
                            if let Ok(img) =
                                decode_image_bytes_with_limit(path, &bytes, opts.max_megapixels)
                            {
                                decoded_cache = Some(img);
                            }
                        }
                        if let Some(img) = decoded_cache.as_ref() {
                            for target_pkg in &stage.enrich_targets {
                                if let Some(target_out) = ctx.outputs.get_mut(target_pkg) {
                                    let _ = runner.enrich_detections(
                                        img,
                                        &mut target_out.detections,
                                        stage.conf_floor,
                                    );
                                }
                            }
                        }
                    }
                }
            }

            ctx.insert(stage.package_id.clone(), output);

            // Cost-based short-circuiting check after every stage!
            let partial = evaluate_partial(&resolved.expr, &ctx);
            if partial.verdict.is_known() && stage_idx + 1 < plan.stages.len() {
                did_short_circuit = true;
                short_circuited.fetch_add(1, Ordering::Relaxed);
                break;
            }
        }

        let eval = evaluate_partial(&resolved.expr, &ctx);
        let raw_matched = eval.verdict == TriBool::True;
        let final_matched = if opts.invert_match {
            !raw_matched
        } else {
            raw_matched
        };

        let matched_record = if final_matched {
            let similarity_score = if let Some(ref_emb) = opts.similarity_ref.as_deref() {
                if decoded_cache.is_none() {
                    if let Ok(img) =
                        decode_image_bytes_with_limit(path, &bytes, opts.max_megapixels)
                    {
                        decoded_cache = Some(img);
                    }
                }
                decoded_cache.as_ref().map(|img| {
                    let emb = compute_visual_embedding(img);
                    cosine_similarity(ref_emb, &emb)
                })
            } else if opts.open_vocab_rank_mode {
                ctx.outputs
                    .values()
                    .filter(|o| o.embedding.is_some())
                    .flat_map(|o| o.scene_tags.iter().map(|t| t.conf))
                    .reduce(f32::max)
            } else {
                None
            };
            Some(MatchRecord {
                path: path.to_path_buf(),
                blake3: blake3_hash,
                similarity_score,
                matched_boxes: eval.matched_boxes,
                outputs: ctx.outputs,
            })
        } else {
            None
        };

        Ok(Some(ImageOutcome {
            matched_record,
            explain: ImageExplain {
                path: path.to_path_buf(),
                matched: final_matched,
                short_circuited: did_short_circuit,
                stages_executed,
                stages_cached,
                trace: eval.trace,
            },
        }))
    }
}

struct ImageOutcome {
    matched_record: Option<MatchRecord>,
    explain: ImageExplain,
}

fn lower_open_vocab_thresholds(expr: &mut picgrep_dsl::ResolvedExpr) {
    use picgrep_dsl::ResolvedExpr;
    match expr {
        ResolvedExpr::Term(t) => {
            if t.role == picgrep_core::Role::OpenVocab {
                t.conf_threshold = 0.0;
            }
        }
        ResolvedExpr::And { items } => {
            for item in items {
                lower_open_vocab_thresholds(item);
            }
        }
        ResolvedExpr::Or { branches } => {
            for b in branches {
                lower_open_vocab_thresholds(b);
            }
        }
        ResolvedExpr::Not { inner } => lower_open_vocab_thresholds(inner),
        ResolvedExpr::Group { inner, .. } => lower_open_vocab_thresholds(inner),
        ResolvedExpr::Ocr(_) | ResolvedExpr::Spatial { .. } => {}
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use image::{ImageBuffer, Rgb};
    use picgrep_core::{BoundingBox, CostTier, Detection, Role};
    use picgrep_runners::{ColorRunner, QualityRunner, RunnerError};

    use super::*;

    struct CountingDetector {
        id: String,
        calls: Arc<AtomicUsize>,
    }

    impl Runner for CountingDetector {
        fn package_id(&self) -> &str {
            &self.id
        }

        fn infer_batch(
            &self,
            batch: &[&DecodedImage],
            _conf_floor: f32,
            _prompts: &[String],
        ) -> Result<Vec<InferenceOutput>, RunnerError> {
            self.calls.fetch_add(batch.len(), Ordering::SeqCst);
            Ok(batch
                .iter()
                .map(|_| InferenceOutput {
                    detections: vec![
                        Detection {
                            label: "cat".into(),
                            bbox: BoundingBox::new(0.2, 0.25, 0.5, 0.55),
                            conf: 0.91,
                            attrs: vec![],
                        },
                        Detection {
                            label: "sofa".into(),
                            bbox: BoundingBox::new(0.1, 0.5, 0.9, 0.9),
                            conf: 0.95,
                            attrs: vec![],
                        },
                    ],
                    ..Default::default()
                })
                .collect())
        }
    }

    fn test_manifests() -> Vec<Manifest> {
        vec![
            Manifest {
                id: "core/quality".into(),
                version: "1.0.0".into(),
                license: "MIT".into(),
                commercial_use: Some(true),
                description: "quality".into(),
                role: Role::Classifier,
                cost: CostTier::VeryLow,
                runner: "builtin/quality".into(),
                default_conf: 0.5,
                cache_conf_floor: None,
                est_ms: None,
                input_size: None,
                classes: vec![],
                tags: vec!["blur".into(), "sharp".into(), "dark".into()],
                aliases: BTreeMap::new(),
                weights: vec![],
                assets: vec![],
                plugin: None,
                preprocess: Default::default(),
            },
            Manifest {
                id: "core/color".into(),
                version: "1.0.0".into(),
                license: "MIT".into(),
                commercial_use: Some(true),
                description: "color".into(),
                role: Role::Enricher,
                cost: CostTier::VeryLow,
                runner: "builtin/color".into(),
                default_conf: 0.25,
                cache_conf_floor: None,
                est_ms: None,
                input_size: None,
                classes: vec![],
                tags: vec!["red".into(), "blue".into()],
                aliases: BTreeMap::new(),
                weights: vec![],
                assets: vec![],
                plugin: None,
                preprocess: Default::default(),
            },
            Manifest {
                id: "yolo/coco".into(),
                version: "1.0.0".into(),
                license: "Apache-2.0".into(),
                commercial_use: Some(true),
                description: "coco".into(),
                role: Role::Detector,
                cost: CostTier::Medium,
                runner: "onnx-yolo".into(),
                default_conf: 0.35,
                cache_conf_floor: None,
                est_ms: None,
                input_size: Some([640, 640]),
                classes: vec!["cat".into(), "sofa".into()],
                tags: vec![],
                aliases: BTreeMap::new(),
                weights: vec![],
                assets: vec![],
                plugin: None,
                preprocess: Default::default(),
            },
        ]
    }

    fn write_blurry_png(path: &Path) {
        let img = ImageBuffer::from_pixel(64, 64, Rgb([100u8, 100u8, 100u8]));
        img.save(path).unwrap();
    }

    fn write_sharp_red_png(path: &Path) {
        let img = ImageBuffer::from_fn(64, 64, |x, y| {
            if ((x / 4) + (y / 4)) % 2 == 0 {
                Rgb([230u8, 20, 20])
            } else {
                Rgb([180u8, 10, 10])
            }
        });
        img.save(path).unwrap();
    }

    #[test]
    fn short_circuit_skips_expensive_detector_on_blurry_images_and_caches_results() {
        let tmp = tempfile::tempdir().unwrap();
        let blurry = tmp.path().join("01_blurry.png");
        let sharp = tmp.path().join("02_sharp.png");
        let corrupt = tmp.path().join("03_corrupt.jpg");
        write_blurry_png(&blurry);
        write_sharp_red_png(&sharp);
        fs::write(&corrupt, b"garbage-bytes").unwrap();

        let calls = Arc::new(AtomicUsize::new(0));
        let mut runners: BTreeMap<String, Arc<dyn Runner>> = BTreeMap::new();
        runners.insert(
            "core/quality".into(),
            Arc::new(QualityRunner::new("core/quality")),
        );
        runners.insert(
            "core/color".into(),
            Arc::new(ColorRunner::new("core/color")),
        );
        runners.insert(
            "yolo/coco".into(),
            Arc::new(CountingDetector {
                id: "yolo/coco".into(),
                calls: Arc::clone(&calls),
            }),
        );

        let cache = Arc::new(CacheStore::open(&tmp.path().join("cache.sqlite")).unwrap());
        let engine = SearchEngine::with_runners(test_manifests(), runners, cache);

        let opts = SearchOptions {
            explain: true,
            ..Default::default()
        };
        let mut matched = Vec::new();
        let summary = engine
            .execute(
                "-blur cat on sofa",
                SearchInput::Paths(vec![tmp.path().to_path_buf()]),
                &opts,
                |m| matched.push(m.clone()),
            )
            .unwrap();

        assert_eq!(summary.total_scanned, 3);
        assert_eq!(summary.corrupt_skipped, 1);
        assert_eq!(summary.total_matched, 1);
        assert_eq!(summary.short_circuited, 1);
        assert_eq!(matched[0].path, sharp);
        // CRITICAL PROOF OF FR-4.1: Expensive detector was called ONLY ONCE (on sharp image), NEVER on blurry image!
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        let explain_text = summary.format_explain();
        assert!(explain_text.contains("short-circuited"));
        assert!(explain_text.contains("core/quality"));

        // Second run: all valid images hit cache (3 hits: blurry/quality, sharp/quality, sharp/yolo);
        // only the uncached corrupt file records a miss before skipping, and detector calls stay at 1!
        let mut matched2 = Vec::new();
        let summary2 = engine
            .execute(
                "-blur cat on sofa",
                SearchInput::Paths(vec![tmp.path().to_path_buf()]),
                &opts,
                |m| matched2.push(m.clone()),
            )
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(summary2.cache_hits, 3);
        assert_eq!(summary2.cache_misses, 1);
        assert_eq!(matched2.len(), 1);
        assert_eq!(matched2[0].path, sharp);

        // Contact sheet generation (FR-5.4)
        let sheet_path = tmp.path().join("sheet.jpg");
        generate_contact_sheet(&matched2, &sheet_path, &ContactSheetOptions::default()).unwrap();
        let decoded_sheet = picgrep_runners::decode_image_file(&sheet_path).unwrap();
        assert!(decoded_sheet.width >= 320);
        assert!(decoded_sheet.height >= 240);
    }

    #[test]
    fn invert_match_limit_and_stdin_paths_are_deterministic() {
        let tmp = tempfile::tempdir().unwrap();
        let p1 = tmp.path().join("a.png");
        let p2 = tmp.path().join("b.png");
        let p3 = tmp.path().join("c.png");
        write_blurry_png(&p1);
        write_sharp_red_png(&p2);
        write_blurry_png(&p3);

        let mut runners: BTreeMap<String, Arc<dyn Runner>> = BTreeMap::new();
        runners.insert(
            "core/quality".into(),
            Arc::new(QualityRunner::new("core/quality")),
        );
        let cache = Arc::new(CacheStore::open_in_memory().unwrap());
        let engine = SearchEngine::with_runners(test_manifests(), runners, cache);

        // Stdin paths + invert match on `sharp` -> returns `a.png` and `c.png`
        let mut inv = Vec::new();
        let opts_inv = SearchOptions {
            invert_match: true,
            ..Default::default()
        };
        engine
            .execute(
                "sharp",
                SearchInput::StdinPaths(vec![p1.clone(), p2.clone(), p3.clone()]),
                &opts_inv,
                |m| inv.push(m.path.clone()),
            )
            .unwrap();
        assert_eq!(inv, vec![p1.clone(), p3.clone()]);

        // Limit 1 on `blur` returns exactly `[a.png]`
        let mut lim = Vec::new();
        let opts_lim = SearchOptions {
            limit: Some(1),
            ..Default::default()
        };
        engine
            .execute(
                "blur",
                SearchInput::StdinPaths(vec![p1.clone(), p2, p3]),
                &opts_lim,
                |m| lim.push(m.path.clone()),
            )
            .unwrap();
        assert_eq!(lim, vec![p1]);
    }

    #[test]
    fn exit_codes_follow_grep_convention() {
        assert_eq!(ExitCode::Match as i32, 0);
        assert_eq!(ExitCode::NoMatch as i32, 1);
        assert_eq!(ExitCode::Error as i32, 2);
    }
}
