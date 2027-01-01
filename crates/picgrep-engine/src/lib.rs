//! Cost-based query planner, bounded-memory concurrent execution pipeline, explainability, and contact sheet generator.

pub mod advisor;
pub mod contact_sheet;
mod discover;
pub mod error;
mod excludes;
pub mod planner;
mod query_text;
mod rank;
mod result_cache;
mod similar;
mod source;
mod unknown_words;
mod warnings;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub use advisor::{
    advise_query, advise_query_with, advise_search, guessed_words, needed_built_in, needed_packs,
    pack_for_term, AdvisoryStage, ClauseAnalysis, ClauseCoverage, PackSummary, PlanReadiness,
    QueryPlanReport, VlmRequirement, STARTER_PACKS,
};
pub use contact_sheet::{
    check_contact_sheet, generate_contact_sheet, render_contact_sheet, ContactSheetOptions,
    RenderedSheet,
};
pub use discover::missing_paths;
use discover::Chunks;
pub use error::EngineError;
use picgrep_cache::{CacheStore, Payload};
use picgrep_core::{InferenceOutput, Manifest, PicgrepConfig, PicgrepPaths, Role};
use picgrep_dsl::{
    compile_query_with, evaluate_partial, EvalContext, EvalTraceNode, MatchedBox, PackPreferences,
    ResolvedQuery, ScopeNote, TriBool,
};
use picgrep_registry::starter::built_in_packs;
use picgrep_runners::{build_runner, cosine_similarity, Runner, RunnerError};
pub use planner::{ExecutionPlan, PlanStage};
pub use rank::{can_rank, rank_records};
use rayon::prelude::*;
use result_cache::{FileToSearch, NewStamp, ResultCache, StageKeys, DEFAULT_MAX_MEGAPIXELS};
use serde::{Deserialize, Serialize, Serializer};
pub use similar::reference_embedding;
use source::{PixelPool, SourceImage};
pub use warnings::{SearchWarning, WarningKind, Warnings};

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
    /// Patterns of `--exclude` with the rules of `.gitignore`: the last match wins, `!pattern` re-includes.
    /// They also apply to files that are named one by one, and there to every folder in the path as it was given
    /// (below the current folder, if the file is in it). An invalid pattern is an error.
    pub exclude_patterns: Vec<String>,
    /// Maximum allowed image size in megapixels before skipping (prevents OOM / decompression bombs).
    pub max_megapixels: Option<f64>,
    /// Optional reference visual embedding for `--similar <image>` scoring & ranking.
    pub similarity_ref: Option<Vec<f32>>,
    /// Ranks by open-vocabulary prompts (`picgrep --top N 'clip:"..."'`): wanted prompts without an explicit
    /// `~confidence` accept every image, and each match gets a `similarity_score`.
    /// Set it with [`SearchOptions::set_result_limits`]. It has no effect if [`can_rank`] is `false`.
    pub open_vocab_rank_mode: bool,
    /// A contact sheet that will be written after the search. An earlier sheet at this path is not searched, and
    /// the search fails at once if the path is one of the photos to search.
    pub output_path: Option<PathBuf>,
    /// Receives problems that do not stop the search. The default prints them to stderr.
    pub warnings: Warnings,
    /// Once this is set, the search ends with [`EngineError::Cancelled`] after the images it is working on.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl SearchOptions {
    /// An error if the caller no longer wants the result.
    pub(crate) fn check_cancelled(&self) -> Result<(), EngineError> {
        let is_set = |flag: &Arc<AtomicBool>| flag.load(Ordering::Relaxed);
        if self.cancel.as_ref().is_some_and(is_set) {
            return Err(EngineError::Cancelled);
        }
        Ok(())
    }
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
            max_megapixels: Some(DEFAULT_MAX_MEGAPIXELS),
            similarity_ref: None,
            open_vocab_rank_mode: false,
            output_path: None,
            warnings: Warnings::default(),
            cancel: None,
        }
    }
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
    #[serde(serialize_with = "serialize_path")]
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
    #[serde(serialize_with = "serialize_path")]
    pub path: PathBuf,
    pub matched: bool,
    pub short_circuited: bool,
    pub stages_executed: Vec<String>,
    pub stages_cached: Vec<String>,
    pub trace: EvalTraceNode,
}

/// JSON holds only Unicode, so other file names get replacement characters. Such a path cannot be opened again, but
/// otherwise one of them would cost the whole output.
fn serialize_path<S: Serializer>(path: &Path, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&path.to_string_lossy())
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
    /// Notes of the scope check, e.g. that a word falls back to an open-vocabulary model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<ScopeNote>,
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

    /// The plan and what happened, for `--explain`. Leaves out the notes that every run already gives as warnings.
    pub fn format_explain(&self) -> String {
        let mut plan = self.plan.clone();
        let is_warning = |text: &String| {
            let mut notes = self.notes.iter();
            notes.any(|note| note.kind.always_shown() && note.message == *text)
        };
        plan.notes.retain(|text| !is_warning(text));
        let mut out = plan.format_dry_run();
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
    /// Built-in packs that are not installed. They answer only words that `manifests` does not know.
    built_in: Vec<Manifest>,
    runners: BTreeMap<String, Arc<dyn Runner>>,
    /// Why the runner of a package could not be built. Only queries that need the package fail.
    unusable: BTreeMap<String, String>,
    preferences: PackPreferences,
    cache: Arc<CacheStore>,
    /// Execution provider tag (`"cpu"`, `"cuda"`, `"directml"`, `"coreml"`, `"auto"`)
    /// used to isolate adaptive EMA latency measurements per hardware backend.
    provider: String,
}

impl SearchEngine {
    /// Creates an engine using installed manifests, `~/.picgrep` paths/config, and SQLite WAL cache.
    /// A package that cannot be used only fails the queries that need it. The built-in packs need not be installed.
    pub fn from_installed(
        manifests: Vec<Manifest>,
        paths: &PicgrepPaths,
        config: &PicgrepConfig,
        cache: Arc<CacheStore>,
    ) -> Result<Self, EngineError> {
        let mut built_in = built_in_packs();
        built_in.retain(|pack| !manifests.iter().any(|m| m.id == pack.id));
        let mut runners: BTreeMap<String, Arc<dyn Runner>> = BTreeMap::new();
        let mut unusable = BTreeMap::new();
        for m in manifests.iter().chain(&built_in) {
            match build_runner(m, paths, config) {
                Ok(runner) => {
                    runners.insert(m.id.clone(), runner);
                }
                Err(err) => {
                    unusable.insert(m.id.clone(), err.to_string());
                }
            }
        }
        Ok(Self {
            manifests,
            built_in,
            runners,
            unusable,
            preferences: pack_preferences(config),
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
            built_in: Vec::new(),
            runners,
            unusable: BTreeMap::new(),
            preferences: PackPreferences::default(),
            cache,
            provider: provider.into(),
        }
    }

    fn runner(&self, package_id: &str) -> Result<&Arc<dyn Runner>, EngineError> {
        self.runners
            .get(package_id)
            .ok_or_else(|| EngineError::UnusablePackage {
                package_id: package_id.to_string(),
                reason: self
                    .unusable
                    .get(package_id)
                    .cloned()
                    .unwrap_or_else(|| "it has no runner".to_string()),
            })
    }

    /// Fails if `query` needs an installed package that this picgrep cannot use.
    fn check_packages(&self, query: &ResolvedQuery) -> Result<(), EngineError> {
        let mut needed = query.requirements.iter().map(|r| &r.package_id);
        match needed.find(|id| self.unusable.contains_key(*id)) {
            Some(id) => self.runner(id).map(|_| ()),
            None => Ok(()),
        }
    }

    /// Compiles a query for the packs that a search would use, and checks that they can be used.
    pub fn compile(&self, query: &str) -> Result<ResolvedQuery, EngineError> {
        let (installed, preferences) = (&self.manifests, &self.preferences);
        let added = needed_built_in(query, installed, &self.built_in, preferences);
        let resolved = if added.is_empty() {
            compile_query_with(query, installed, preferences)?
        } else {
            compile_query_with(query, &[installed, &added[..]].concat(), preferences)?
        };
        self.check_packages(&resolved)?;
        Ok(resolved)
    }

    /// Compiles and plans a query without executing it (Dry-Run Plan), factoring in provider-scoped adaptive timings.
    /// Like a search, it fails if the query needs a package that cannot be used.
    pub fn plan_query(&self, query: &str) -> Result<(ResolvedQuery, ExecutionPlan), EngineError> {
        let resolved = self.compile(query)?;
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
        // Otherwise a broken package only shows up at the first image that gets this far.
        for stage in &plan.stages {
            self.runner(&stage.package_id)?;
        }
        let ranks = opts.open_vocab_rank_mode && can_rank(&resolved, opts.invert_match);
        if ranks {
            rank::lower_thresholds(&mut resolved.expr);
        }
        let notes = std::mem::take(&mut resolved.notes);

        let (rx, walker_handle) = discover::spawn(input, opts)?;
        for note in notes.iter().filter(|note| note.kind.always_shown()) {
            let message = note.message.clone();
            opts.warnings
                .add(WarningKind::OpenVocabFallback, None, message);
        }

        let run = Run {
            engine: self,
            resolved: &resolved,
            stages: self.stage_runs(&plan, ranks, opts),
            opts,
            ranks,
            cache: ResultCache::new(&self.cache, opts),
            pool: PixelPool::default(),
            counts: Counts::default(),
        };
        let mut total_matched = 0u64;
        let mut explains = Vec::new();
        let mut chunks = Chunks::new(rx, opts);
        let mut limit_reached = opts.limit == Some(0);

        while !limit_reached {
            let Some(batch_paths) = chunks.next() else {
                break;
            };
            let files = run.cache.look_up(batch_paths, |blake3_hash| {
                let stages = run.stages.iter();
                let mut keys: Vec<_> = stages.flat_map(|s| s.keys.to_read(blake3_hash)).collect();
                if opts.similarity_ref.is_some() {
                    keys.push(similar::cache_key(blake3_hash, opts.max_megapixels));
                }
                keys
            });

            // Evaluate chunk in parallel with Rayon; results remain in deterministic path order!
            let outcomes: Vec<Result<Option<ImageOutcome>, EngineError>> =
                files.into_par_iter().map(|file| run.search(file)).collect();

            let seen = outcomes.iter().flatten().flatten();
            let new_stamps: Vec<_> = seen.filter_map(|o| o.new_stamp.clone()).collect();
            run.cache.flush(&new_stamps);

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

        drop(chunks);
        discover::finish(walker_handle)?;
        opts.check_cancelled()?;
        if opts.similarity_ref.is_some() {
            similar::drop_outdated(&run.cache);
        }

        let counts = run.counts;
        Ok(RunSummary {
            plan,
            total_scanned: counts.total_scanned.into_inner(),
            total_matched,
            corrupt_skipped: counts.corrupt_skipped.into_inner(),
            short_circuited: counts.short_circuited.into_inner(),
            cache_hits: counts.cache_hits.into_inner(),
            cache_misses: counts.cache_misses.into_inner(),
            elapsed_ms: start.elapsed().as_millis() as u64,
            explains,
            notes,
        })
    }

    fn stage_runs<'a>(
        &'a self,
        plan: &'a ExecutionPlan,
        ranks: bool,
        opts: &SearchOptions,
    ) -> Vec<StageRun<'a>> {
        let stages = plan.stages.iter().map(|stage| {
            let is_open_vocab = !stage.open_vocab_prompts.is_empty();
            let floor = if ranks && is_open_vocab {
                0.0
            } else {
                stage.conf_floor
            };
            let manifest = self.manifests.iter().find(|m| m.id == stage.package_id);
            let rescores = is_open_vocab && manifest.is_some_and(result_cache::rescores_embeddings);
            StageRun {
                stage,
                floor,
                rescores,
                keys: StageKeys::new(stage, floor, rescores, opts),
            }
        });
        stages.collect()
    }
}

/// The packs the user prefers in `config.toml`, for [`compile_query_with`].
pub fn pack_preferences(config: &PicgrepConfig) -> PackPreferences {
    let preferred = |role| config.preferred_package(role).map(str::to_string);
    PackPreferences {
        ocr: preferred(Role::Ocr),
        open_vocab: preferred(Role::OpenVocab),
    }
}

/// A planned stage with everything that is the same for every image.
struct StageRun<'a> {
    stage: &'a PlanStage,
    floor: f32,
    /// A cached image embedding is compared with the prompts of this query.
    rescores: bool,
    keys: StageKeys,
}

#[derive(Default)]
struct Counts {
    total_scanned: AtomicU64,
    corrupt_skipped: AtomicU64,
    short_circuited: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
}

/// One search over many images.
struct Run<'a> {
    engine: &'a SearchEngine,
    resolved: &'a ResolvedQuery,
    stages: Vec<StageRun<'a>>,
    opts: &'a SearchOptions,
    ranks: bool,
    cache: ResultCache<'a>,
    pool: PixelPool,
    counts: Counts,
}

impl Run<'_> {
    /// Returns `None`, after a warning, for a file that cannot be read or decoded.
    fn search(&self, file: FileToSearch) -> Result<Option<ImageOutcome>, EngineError> {
        self.opts.check_cancelled()?;
        let count = |counter: &AtomicU64| counter.fetch_add(1, Ordering::Relaxed);
        count(&self.counts.total_scanned);
        let path = file.path.as_path();
        let skip = |err: &dyn std::fmt::Display| {
            warn_skipped(&self.opts.warnings, path, err);
            count(&self.counts.corrupt_skipped);
            Ok(None)
        };
        let (known_hash, fetched) = match file.known {
            Some(known) => (Some(known.blake3_hash), known.payloads),
            None => (None, Vec::new()),
        };
        let max_megapixels = self.opts.max_megapixels;
        let opened = SourceImage::open(&self.pool, path, known_hash, file.stamp, max_megapixels);
        let mut source = match opened {
            Ok(source) => source,
            Err(err) => return skip(&err),
        };

        let mut ctx = EvalContext::new();
        let mut stages_executed = Vec::new();
        let mut stages_cached = Vec::new();
        let mut did_short_circuit = false;
        let mut verdict = TriBool::Unknown;
        let mut fetched = fetched.as_slice();

        for run in &self.stages {
            let stage = run.stage;
            let (stage_fetched, rest) = fetched.split_at(run.keys.count().min(fetched.len()));
            fetched = rest;
            // Cost-based short-circuiting! The score of a ranked match depends on every branch of an OR, and the
            // stages run in an order that changes with the measured times.
            let is_decided = match verdict {
                TriBool::Unknown => false,
                TriBool::True => !self.ranks,
                TriBool::False => true,
            };
            if is_decided {
                did_short_circuit = true;
                continue;
            }

            let runner = self.engine.runner(&stage.package_id)?;
            let failed = |err| runner_error(&stage.package_id, err);
            let cached = self.cached_output(run, runner, &source, stage_fetched);
            let output = match cached.map_err(failed)? {
                Some(hit) => {
                    count(&self.counts.cache_hits);
                    stages_cached.push(stage.package_id.clone());
                    hit
                }
                None => {
                    count(&self.counts.cache_misses);
                    let img = match source.decoded() {
                        Ok(img) => img,
                        Err(err) => return skip(&err),
                    };
                    let (mut batch_out, per_image_ms) = runner
                        .infer_batch_timed(&[img], run.floor, &stage.open_vocab_prompts)
                        .map_err(failed)?;
                    let out = batch_out.pop().unwrap_or_default();
                    stages_executed.push(stage.package_id.clone());
                    let timing = (self.engine.provider.as_str(), per_image_ms);
                    let key = run.keys.to_write(source.blake3(), source.megapixels());
                    self.cache.save(key, &out, timing);
                    out
                }
            };

            // Attributes of detected objects (`red mug`) are not cached, so every run adds them anew.
            for target in &stage.enrich_targets {
                let Some(target) = ctx.outputs.get_mut(target) else {
                    continue;
                };
                if target.detections.is_empty() {
                    continue;
                }
                let img = match source.decoded() {
                    Ok(img) => img,
                    Err(err) => return skip(&err),
                };
                runner
                    .enrich_detections(img, &mut target.detections, stage.conf_floor)
                    .map_err(failed)?;
            }
            ctx.insert(stage.package_id.clone(), output);
            verdict = evaluate_partial(&self.resolved.expr, &ctx).verdict;
        }
        if did_short_circuit {
            count(&self.counts.short_circuited);
        }

        let eval = evaluate_partial(&self.resolved.expr, &ctx);
        let matched = (eval.verdict == TriBool::True) != self.opts.invert_match;
        let matched_record = matched.then(|| MatchRecord {
            path: path.to_path_buf(),
            blake3: source.blake3().to_string(),
            similarity_score: self.similarity_score(&mut source, fetched, &ctx),
            matched_boxes: eval.matched_boxes,
            outputs: ctx.outputs,
        });
        if source.is_truncated() {
            warn_truncated(&self.opts.warnings, path);
        }

        Ok(Some(ImageOutcome {
            matched_record,
            new_stamp: source.new_stamp(),
            explain: ImageExplain {
                path: path.to_path_buf(),
                matched,
                short_circuited: did_short_circuit,
                stages_executed,
                stages_cached,
                trace: eval.trace,
            },
        }))
    }

    fn cached_output(
        &self,
        run: &StageRun,
        runner: &Arc<dyn Runner>,
        source: &SourceImage,
        fetched: &[Option<Payload>],
    ) -> Result<Option<InferenceOutput>, RunnerError> {
        let keys = run.keys.to_read(source.blake3());
        let Some(mut hit) = self.cache.get(&keys, fetched) else {
            return Ok(None);
        };
        if run.rescores {
            let Some(embedding) = hit.embedding.as_deref() else {
                return Ok(None);
            };
            let prompts = &run.stage.open_vocab_prompts;
            hit.scene_tags = runner.score_cached_embedding(embedding, run.floor, prompts)?;
        }
        Ok(Some(hit))
    }

    fn similarity_score(
        &self,
        source: &mut SourceImage,
        fetched: &[Option<Payload>],
        ctx: &EvalContext,
    ) -> Option<f32> {
        if let Some(reference) = self.opts.similarity_ref.as_deref() {
            let max_megapixels = self.opts.max_megapixels;
            similar::visual_embedding(&self.cache, source, fetched, max_megapixels)
                .ok()
                .map(|embedding| cosine_similarity(reference, &embedding))
        } else if self.ranks {
            rank::score(&self.resolved.expr, ctx)
        } else {
            None
        }
    }
}

/// A runner does not know which package has to be installed again.
fn runner_error(package_id: &str, err: RunnerError) -> EngineError {
    match err {
        RunnerError::MissingWeight(path) => EngineError::MissingModelFile {
            package_id: package_id.to_string(),
            path,
        },
        err => err.into(),
    }
}

fn warn_skipped(warnings: &Warnings, path: &Path, err: &dyn std::fmt::Display) {
    let message = format!("skipping `{}`: {err}", path.display());
    warnings.add(WarningKind::SkippedImage, Some(path), message);
}

fn warn_truncated(warnings: &Warnings, path: &Path) {
    let message = format!(
        "image `{}` is truncated; results may be wrong",
        path.display()
    );
    warnings.add(WarningKind::TruncatedImage, Some(path), message);
}

struct ImageOutcome {
    matched_record: Option<MatchRecord>,
    new_stamp: Option<NewStamp>,
    explain: ImageExplain,
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::AtomicUsize;

    use image::{ImageBuffer, Rgb};
    use picgrep_core::{BoundingBox, CostTier, Detection, Role};
    use picgrep_runners::{ColorRunner, DecodedImage, QualityRunner};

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
    fn a_panic_of_the_file_walker_is_an_error() {
        let tmp = tempfile::tempdir().unwrap();
        let photo = tmp.path().join("a.png");
        write_blurry_png(&photo);
        let quality: Arc<dyn Runner> = Arc::new(QualityRunner::new("core/quality"));
        let engine = SearchEngine::with_runners(
            test_manifests(),
            BTreeMap::from([("core/quality".to_string(), quality)]),
            Arc::new(CacheStore::open_in_memory().unwrap()),
        );
        let opts = SearchOptions::default();
        let paths = vec![photo.clone(), tmp.path().join(discover::PANICS)];
        let input = || SearchInput::StdinPaths(paths.clone());

        let mut found = Vec::new();
        let searched = engine.execute("blur", input(), &opts, |m| found.push(m.path.clone()));
        let compared = engine.execute_similarity_only(&[1.0], input(), &opts);
        for err in [searched.unwrap_err(), compared.unwrap_err()] {
            assert!(matches!(err, EngineError::WalkFailed(_)), "{err}");
            assert!(err.to_string().contains("no more files"), "{err}");
        }
        assert_eq!(found, [photo]);
    }

    #[test]
    fn a_path_that_is_not_unicode_still_gives_valid_json() {
        #[cfg(unix)]
        let name = {
            use std::os::unix::ffi::OsStringExt;
            std::ffi::OsString::from_vec(b"bad\xff.jpg".to_vec())
        };
        #[cfg(windows)]
        let name = {
            use std::os::windows::ffi::OsStringExt;
            let name: Vec<u16> = "bad".encode_utf16().chain([0xD800]).collect();
            std::ffi::OsString::from_wide(&name)
        };
        let record = MatchRecord {
            path: name.clone().into(),
            blake3: "00".into(),
            similarity_score: None,
            matched_boxes: Vec::new(),
            outputs: BTreeMap::new(),
        };
        let explain = ImageExplain {
            path: name.into(),
            matched: false,
            short_circuited: false,
            stages_executed: Vec::new(),
            stages_cached: Vec::new(),
            trace: EvalTraceNode {
                description: String::new(),
                verdict: TriBool::False,
                detail: String::new(),
                children: Vec::new(),
            },
        };
        for json in [
            serde_json::to_value(record).unwrap(),
            serde_json::to_value(explain).unwrap(),
        ] {
            assert!(json["path"].as_str().unwrap().starts_with("bad\u{fffd}"));
        }
    }

    #[test]
    fn exit_codes_follow_grep_convention() {
        assert_eq!(ExitCode::Match as i32, 0);
        assert_eq!(ExitCode::NoMatch as i32, 1);
        assert_eq!(ExitCode::Error as i32, 2);
    }
}
