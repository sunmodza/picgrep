//! Feasibility, pack-requirement, and VLM/vLLM handoff planner (`picgrep plan "<query>"`).
//!
//! Unlike [`crate::planner::ExecutionPlan`], which requires every model to already be installed,
//! [`advise_query`] parses any Scene Query DSL expression and evaluates it against:
//! 1. Currently installed packages (`~/.picgrep/packages/`)
//! 2. Available packages & bundles in configured registries (starter + private)
//! 3. Uncovered semantic/open-world terms that require Open-Vocab (`clip/open`),
//!    a custom ONNX model, or a Vision-Language Model (**vLLM**).
//!
//! The scope checker of `picgrep-dsl` decides about every term, so the plan and a search agree about a query.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use picgrep_core::{BundleManifest, CostTier, Manifest, Role};
use picgrep_dsl::{
    check_scope_with, compile_query_with, known_spelling, narrow_candidates, normalize_expr,
    parse_query, text_literals_to_regex, AndSeparator, Diagnostic, DslError, Expr, OcrExpr,
    PackPreferences, Quantifier, ResolvedExpr, ResolvedQuery, ResolvedSpatialOperand, ResolvedTerm,
    ScopeNote, ScopeNoteKind, SpatialOperand, TermExpr,
};
use picgrep_registry::starter::built_in_packs;
use picgrep_runners::check_manifest;
use serde::{Deserialize, Serialize};

use crate::query_text::{format_ocr, format_query, format_term};
use crate::unknown_words::{Prefix, Words};
use crate::EngineError;

/// The packs of `@bundle/starter` that picgrep may install by itself. They are also the first choice when
/// several packs could answer a term.
pub const STARTER_PACKS: [&str; 4] = ["core/quality", "core/color", "yolo/coco", "ocr/rapid"];

/// Overall execution readiness status returned by `picgrep plan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanReadiness {
    /// All required packs are already installed and the query can run deterministically now.
    Ready,
    /// Query is 100% deterministic, but one or more registry packs must be installed first.
    InstallRequired,
    /// Query contains semantic or open-world terms requiring VLM/vLLM (or custom ONNX / Tier-2 plugin)
    /// alongside any deterministic `picgrep` pre-filter packs.
    VlmAssisted,
    /// Query has a semantic conflict (e.g., class name collision or invalid spatial role) to resolve.
    NeedsQueryFix,
}

impl PlanReadiness {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ready => "READY (100% deterministic with installed packs)",
            Self::InstallRequired => "INSTALL REQUIRED (100% deterministic after installing packs)",
            Self::VlmAssisted => "HYBRID / vLLM ASSISTED (deterministic pre-filter + VLM/vLLM)",
            Self::NeedsQueryFix => "QUERY FIX NEEDED (resolve collision or role warning)",
        }
    }
}

/// Coverage resolution for a single query clause or term.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClauseCoverage {
    Installed,
    AvailableInRegistry,
    NeedsVlm,
    NeedsQueryFix,
}

/// Summary of a model pack referenced by the plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackSummary {
    pub id: String,
    pub version: String,
    pub role: Role,
    pub cost: CostTier,
    pub est_ms: f32,
    pub license: String,
    pub commercial_friendly: bool,
    pub installed: bool,
    pub download_bytes: u64,
    pub matched_terms: Vec<String>,
}

/// Detailed explanation of a term/clause requiring VLM/vLLM or a custom model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VlmRequirement {
    pub term: String,
    pub needs_bounding_boxes: bool,
    pub clip_fallback_possible: bool,
    pub reason: String,
    pub recommendation: String,
}

/// Per-clause breakdown of how each part of the query is fulfilled.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClauseAnalysis {
    pub expression: String,
    pub coverage: ClauseCoverage,
    pub package_id: Option<String>,
    pub canonical_term: Option<String>,
    pub role: Option<Role>,
    pub note: String,
}

/// Ordered pipeline stage in the advisory funnel (cheapest deterministic -> expensive / vLLM).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdvisoryStage {
    pub stage_index: usize,
    pub executor: String,
    pub status: String,
    pub role: String,
    pub cost: String,
    pub est_ms: Option<f32>,
    pub handles: Vec<String>,
}

/// Complete output of `picgrep plan "<query>"`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryPlanReport {
    pub query: String,
    pub readiness: PlanReadiness,
    pub deterministic_coverage_pct: u8,
    pub installed_packs_used: Vec<PackSummary>,
    pub missing_packs_to_install: Vec<PackSummary>,
    pub recommended_install_commands: Vec<String>,
    pub vlm_requirements: Vec<VlmRequirement>,
    pub hybrid_prefilter_query: Option<String>,
    pub stages: Vec<AdvisoryStage>,
    pub clauses: Vec<ClauseAnalysis>,
    pub warnings: Vec<String>,
    pub notes: Vec<String>,
}

impl QueryPlanReport {
    /// Formats a crisp, human-readable terminal plan report.
    pub fn format_human(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("Query Plan: `{}`\n", self.query));
        out.push_str(&format!("  Status:   {}\n", self.readiness.label()));
        out.push_str(&format!(
            "  Coverage: {}% deterministic via picgrep packs\n",
            self.deterministic_coverage_pct
        ));

        if !self.installed_packs_used.is_empty() {
            out.push_str("\nInstalled Packs Used:\n");
            for p in &self.installed_packs_used {
                out.push_str(&format!(
                    "  [READY] {}@{} [{} · {} · ~{:.1}ms] -> {}\n",
                    p.id,
                    p.version,
                    p.role,
                    p.cost,
                    p.est_ms,
                    p.matched_terms.join(", ")
                ));
            }
        }

        if !self.missing_packs_to_install.is_empty() {
            out.push_str("\nPacks To Install:\n");
            for p in &self.missing_packs_to_install {
                let size = if p.download_bytes == 0 {
                    "built-in (0 MB)".to_string()
                } else {
                    format!("{:.1} MB", p.download_bytes as f64 / (1024.0 * 1024.0))
                };
                out.push_str(&format!(
                    "  [INSTALL] {}@{} [{} · {} · {} · {}] -> {}\n",
                    p.id,
                    p.version,
                    p.role,
                    p.cost,
                    p.license,
                    size,
                    p.matched_terms.join(", ")
                ));
            }
            if !self.recommended_install_commands.is_empty() {
                out.push_str("\nInstall Command:\n");
                for (i, commands) in self.recommended_install_commands.iter().enumerate() {
                    if i > 0 {
                        out.push_str("  or one by one:\n");
                    }
                    // Windows PowerShell 5.1 does not know `&&`.
                    for cmd in commands.split(" && ") {
                        out.push_str(&format!("  $ {cmd}\n"));
                    }
                }
            }
        }

        if !self.vlm_requirements.is_empty() {
            out.push_str("\nWhere VLM / vLLM Is Needed:\n");
            for req in &self.vlm_requirements {
                let kind = if req.needs_bounding_boxes {
                    "Grounding VLM / Custom Detector"
                } else {
                    "VLM / vLLM Semantic Check"
                };
                out.push_str(&format!("  [vLLM] `{}` ({kind})\n", req.term));
                out.push_str(&format!("         Why: {}\n", req.reason));
                out.push_str(&format!("         How: {}\n", req.recommendation));
            }
            if let Some(prefilter) = &self.hybrid_prefilter_query {
                let quoted = shell_quote(prefilter);
                out.push_str("\nRecommended Hybrid Workflow (picgrep Pre-Filter -> vLLM):\n");
                out.push_str(&format!(
                    "  1. Filter fast with picgrep:\n     $ picgrep -r --jsonl --contact-sheet candidates.jpg {} ./images\n",
                    quoted
                ));
                if cfg!(windows) && quoted.contains(r#"\""#) {
                    out.push_str(
                        "     (for Windows PowerShell 5.1; in PowerShell 7.3 or later and in Git Bash write \" instead of \\\")\n",
                    );
                }
                let vlm_terms: Vec<&str> = self
                    .vlm_requirements
                    .iter()
                    .map(|v| v.term.as_str())
                    .collect();
                out.push_str(&format!(
                    "  2. Send ONLY surviving candidates (or contact sheet) to vLLM (e.g., Qwen2.5-VL / Gemma-3) to verify: {}\n",
                    vlm_terms.join(", ")
                ));
            } else {
                out.push_str("\nRecommended Workflow:\n");
                out.push_str(
                    "  No deterministic pre-filter terms in this query. Add cheap filters (e.g., `-blur`, `person`, `text:...`) or send directly to an OpenAI-compatible vLLM Vision endpoint.\n",
                );
            }
        }

        if !self.stages.is_empty() {
            out.push_str("\nExecution Funnel (Cheapest -> Most Expensive):\n");
            for s in &self.stages {
                let ms = s
                    .est_ms
                    .map(|v| format!("~{v:.1}ms/img"))
                    .unwrap_or_else(|| "remote/VLM".to_string());
                out.push_str(&format!(
                    "  Stage {}: {} [{} · {} · {} · {}] -> {}\n",
                    s.stage_index,
                    s.executor,
                    s.status,
                    s.role,
                    s.cost,
                    ms,
                    s.handles.join(", ")
                ));
            }
        }

        if !self.warnings.is_empty() {
            out.push_str("\nWarnings / Action Needed:\n");
            for w in &self.warnings {
                out.push_str(&format!("  ! {w}\n"));
            }
        }

        if !self.notes.is_empty() {
            out.push_str("\nNotes:\n");
            for n in &self.notes {
                out.push_str(&format!("  - {n}\n"));
            }
        }

        out
    }
}

/// Analyzes a query against installed and available registry manifests to produce an actionable plan.
pub fn advise_query(
    query: &str,
    installed: &[Manifest],
    available: &[Manifest],
    bundles: &[BundleManifest],
) -> Result<QueryPlanReport, EngineError> {
    advise_query_with(
        query,
        installed,
        available,
        bundles,
        &PackPreferences::default(),
    )
}

/// [`advise_query`] with the user's preferred packs, see [`crate::pack_preferences`].
pub fn advise_query_with(
    query: &str,
    installed: &[Manifest],
    available: &[Manifest],
    bundles: &[BundleManifest],
    prefs: &PackPreferences,
) -> Result<QueryPlanReport, EngineError> {
    let ast = parse_query(query)?;

    let installed_ids: BTreeSet<String> = installed.iter().map(|m| m.id.clone()).collect();
    // Installed packs first and in their order, because the compiler takes the first of several equal ones.
    let missing = available.iter().filter(|m| !installed_ids.contains(&m.id));
    let catalog: Vec<Manifest> = installed.iter().chain(missing).cloned().collect();

    // Packs that are not installed can turn a word into an adjective (`smiling person`). A query that already
    // runs must keep the meaning it has.
    let runs_now = compile_query_with(query, installed, prefs).is_ok_and(|q| !falls_back(&q));
    let normalized = if runs_now {
        normalize_expr(&ast, installed)
    } else {
        let words = Words { catalog: &catalog };
        normalize_expr(&words.join_adjectives(&ast), &catalog)
    };

    let analyze = |expr: &Expr, together: Vec<String>, usable: &[Manifest]| {
        let mut advisor = AdvisorCtx {
            query,
            usable: usable.to_vec(),
            installed_ids: &installed_ids,
            catalog: &catalog,
            prefs,
            together,
            pack_terms: BTreeMap::new(),
            vlm_reqs: BTreeMap::new(),
            clauses: Vec::new(),
            warnings: Vec::new(),
            notes: Vec::new(),
            has_query_fix_issue: false,
        };
        let checked = advisor.check(expr);
        let is_used =
            |m: &&Manifest| installed_ids.contains(&m.id) || advisor.pack_terms.contains_key(&m.id);
        let used: Vec<Manifest> = catalog.iter().filter(is_used).cloned().collect();
        (advisor, checked, used)
    };
    let (mut advisor, mut checked, mut used) = analyze(&normalized, Vec::new(), installed);
    if advisor.vlm_reqs.is_empty() && !advisor.has_query_fix_issue {
        let collides = compile_query_with(query, &used, prefs)
            .is_err_and(|err| err.diagnostics.iter().any(|d| d.code == "E104"));
        if collides {
            // Two packs to install know the same word. One pack that knows more of the query may be enough.
            let mut words = Vec::new();
            collect_words(&normalized, &mut words);
            (advisor, checked, used) = analyze(&normalized, words, installed);
        }
    }
    // A pack to install can take over a word that an installed one answers now: `orange{1}` is a fruit for
    // `yolo/coco`. The plan shows what a search does after the installation.
    if advisor.vlm_reqs.is_empty()
        && !advisor.has_query_fix_issue
        && used.len() > installed.len()
        && compile_query_with(query, &used, prefs).is_ok()
    {
        // `orange road` also means something else when none of these packs knows the fruit.
        let normalized = normalize_expr(&ast, &used);
        (advisor, checked, used) = analyze(&normalized, Vec::new(), &used);
    }
    let mut hybrid_prefilter_query = None;
    if advisor.vlm_reqs.is_empty() {
        // The terms are fine one by one; this also checks them together.
        if !advisor.has_query_fix_issue {
            match compile_query_with(query, &used, prefs) {
                Ok(resolved) => advisor.add_notes(&resolved, &[ScopeNoteKind::Hint]),
                Err(err) => advisor.add_fix(describe(first_diagnostic(err).as_ref())),
            }
        }
    } else {
        hybrid_prefilter_query = prefilter_over(&checked)
            .map(|expr| format_query(&expr, &catalog))
            .filter(|text| compile_query_with(text, &used, prefs).is_ok_and(|q| !falls_back(&q)));
    }

    let mut installed_packs_used = Vec::new();
    let mut missing_packs_to_install = Vec::new();
    for (pkg_id, terms) in &advisor.pack_terms {
        if let Some(m) = catalog.iter().find(|m| m.id == *pkg_id) {
            let is_inst = installed_ids.contains(pkg_id);
            let summary = PackSummary {
                id: m.id.clone(),
                version: m.version.clone(),
                role: m.role,
                cost: m.cost,
                est_ms: m.default_est_ms(),
                license: m.license.clone(),
                commercial_friendly: m.is_commercial_friendly(),
                installed: is_inst,
                download_bytes: total_download_bytes(m),
                matched_terms: terms.iter().cloned().collect(),
            };
            if is_inst {
                installed_packs_used.push(summary);
            } else {
                missing_packs_to_install.push(summary);
            }
        }
    }

    let sort_packs = |v: &mut Vec<PackSummary>| {
        v.sort_by(|a, b| {
            a.cost
                .cmp(&b.cost)
                .then_with(|| a.est_ms.total_cmp(&b.est_ms))
                .then_with(|| a.id.cmp(&b.id))
        });
    };
    sort_packs(&mut installed_packs_used);
    sort_packs(&mut missing_packs_to_install);

    let recommended_install_commands =
        build_install_commands(&missing_packs_to_install, bundles, &installed_ids, &catalog);

    let vlm_requirements: Vec<VlmRequirement> = advisor.vlm_reqs.into_values().collect();

    let mut all_packs: Vec<PackSummary> = installed_packs_used
        .iter()
        .chain(missing_packs_to_install.iter())
        .cloned()
        .collect();
    // Order stages strictly in real execution order:
    // whole-image cheap filters -> detectors -> crop-only enrichers (depend on detector boxes) -> slower stages
    let max_det_cost = all_packs
        .iter()
        .filter(|p| p.role == Role::Detector)
        .map(|p| (p.cost, p.est_ms))
        .max_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    all_packs.sort_by(|a, b| {
        let eff = |p: &PackSummary| -> (CostTier, f32, u8) {
            let crop_only_enricher = p.role == Role::Enricher
                && !p.matched_terms.is_empty()
                && p.matched_terms.iter().all(|t| t.contains("(attr on "));
            if crop_only_enricher {
                if let Some((dc, dms)) = max_det_cost {
                    return (dc, dms + p.est_ms, 1);
                }
            }
            (p.cost, p.est_ms, 0)
        };
        let ea = eff(a);
        let eb = eff(b);
        ea.0.cmp(&eb.0)
            .then_with(|| ea.1.total_cmp(&eb.1))
            .then_with(|| ea.2.cmp(&eb.2))
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut stages = Vec::new();
    for (idx, p) in all_packs.iter().enumerate() {
        stages.push(AdvisoryStage {
            stage_index: idx + 1,
            executor: p.id.clone(),
            status: if p.installed {
                "installed".to_string()
            } else {
                "to-install".to_string()
            },
            role: p.role.as_str().to_string(),
            cost: p.cost.as_str().to_string(),
            est_ms: Some(p.est_ms),
            handles: p.matched_terms.clone(),
        });
    }
    if !vlm_requirements.is_empty() {
        stages.push(AdvisoryStage {
            stage_index: stages.len() + 1,
            executor: "vLLM / VLM Vision Stage".to_string(),
            status: "vlm-handoff".to_string(),
            role: "vlm".to_string(),
            cost: "very_high".to_string(),
            est_ms: None,
            handles: vlm_requirements.iter().map(|v| v.term.clone()).collect(),
        });
    }

    let total_clauses = advisor.clauses.len();
    let covered_clauses = advisor
        .clauses
        .iter()
        .filter(|c| {
            matches!(
                c.coverage,
                ClauseCoverage::Installed | ClauseCoverage::AvailableInRegistry
            )
        })
        .count();
    let deterministic_coverage_pct = (covered_clauses * 100)
        .checked_div(total_clauses)
        .unwrap_or(100) as u8;

    let readiness = if advisor.has_query_fix_issue {
        PlanReadiness::NeedsQueryFix
    } else if !vlm_requirements.is_empty() {
        PlanReadiness::VlmAssisted
    } else if !missing_packs_to_install.is_empty() {
        PlanReadiness::InstallRequired
    } else {
        PlanReadiness::Ready
    };

    Ok(QueryPlanReport {
        query: query.to_string(),
        readiness,
        deterministic_coverage_pct,
        installed_packs_used,
        missing_packs_to_install,
        recommended_install_commands,
        vlm_requirements,
        hybrid_prefilter_query,
        stages,
        clauses: advisor.clauses,
        warnings: advisor.warnings,
        notes: advisor.notes,
    })
}

/// The plan for a search. The built-in packs that it would use count as installed, because it needs no installation
/// for them.
pub fn advise_search(
    query: &str,
    installed: &[Manifest],
    available: &[Manifest],
    bundles: &[BundleManifest],
    prefs: &PackPreferences,
) -> Result<QueryPlanReport, EngineError> {
    let needed = needed_packs(query, installed, available, prefs);
    let mut usable = built_in_packs();
    usable.retain(|pack| needed.contains(&pack.id));
    usable.splice(..0, installed.iter().cloned());
    advise_query_with(query, &usable, available, bundles, prefs)
}

/// The ids of the packs that `query` needs besides the installed ones. Nothing has to be downloaded for a query that
/// the built-in packs can answer.
pub fn needed_packs(
    query: &str,
    installed: &[Manifest],
    available: &[Manifest],
    prefs: &PackPreferences,
) -> Vec<String> {
    let built_in = needed_built_in(query, installed, &built_in_packs(), prefs);
    let usable = [installed, &built_in].concat();
    if missing_packs(query, &usable, available, prefs).is_empty() {
        return built_in.into_iter().map(|pack| pack.id).collect();
    }
    missing_packs(query, installed, available, prefs)
}

/// The packs of `built_in` that know a word of `query` which no installed pack knows. A query that the installed packs
/// can answer keeps its meaning.
pub fn needed_built_in(
    query: &str,
    installed: &[Manifest],
    built_in: &[Manifest],
    prefs: &PackPreferences,
) -> Vec<Manifest> {
    let missing = missing_packs(query, installed, built_in, prefs);
    let packs = built_in.iter().filter(|pack| missing.contains(&pack.id));
    packs.cloned().collect()
}

/// A word that an open-vocabulary model would only guess counts as missing.
fn missing_packs(
    query: &str,
    installed: &[Manifest],
    available: &[Manifest],
    prefs: &PackPreferences,
) -> Vec<String> {
    let mut missing: Vec<String> = match compile_query_with(query, installed, prefs) {
        Ok(resolved) => guessed_words(&resolved.notes)
            .filter_map(|word| pack_for_term(word, available))
            .map(|pack| pack.id.clone())
            .collect(),
        Err(_) => advise_query_with(query, installed, available, &[], prefs)
            .map(|report| report.missing_packs_to_install)
            .unwrap_or_default()
            .into_iter()
            .map(|pack| pack.id)
            .collect(),
    };
    missing.retain(|id| !installed.iter().any(|pack| pack.id == *id));
    missing.sort();
    missing.dedup();
    missing
}

/// Words that no fixed vocabulary knows, so that an open-vocabulary model scores them.
pub fn guessed_words(notes: &[ScopeNote]) -> impl Iterator<Item = &str> {
    let guessed = notes.iter().filter(|note| note.kind.always_shown());
    guessed.filter_map(|note| note.term.as_deref())
}

/// The pack to recommend for a bare word, e.g. for a search that failed because nothing installed knows it.
/// Open-vocabulary packs are left out: they accept any word.
pub fn pack_for_term<'m>(term: &str, available: &'m [Manifest]) -> Option<&'m Manifest> {
    best_pack(available, term, &[], |m| m.role != Role::OpenVocab)
}

/// The best pack among those that know `term`: the default detector, else the one that knows most of the words
/// `together`, else the cheapest. Of two packs with one namespace and role, one that allows commercial use wins.
fn best_pack<'m>(
    packs: &'m [Manifest],
    term: &str,
    together: &[String],
    accepts: impl Fn(&Manifest) -> bool,
) -> Option<&'m Manifest> {
    let name = known_spelling(packs, term, &accepts)?;
    let candidates: Vec<&Manifest> = packs
        .iter()
        .filter(|m| accepts(m) && m.supports_term(&name))
        .collect();
    let has_free_variant = |m: &Manifest| {
        candidates.iter().any(|other| {
            other.is_commercial_friendly()
                && (other.namespace(), other.role) == (m.namespace(), m.role)
        })
    };
    let candidates: Vec<&Manifest> = candidates
        .iter()
        .copied()
        .filter(|m| m.is_commercial_friendly() || !has_free_variant(m))
        .collect();
    narrow_candidates(&candidates).into_iter().min_by_key(|m| {
        let known = together.iter().filter(|word| m.supports_term(word));
        (
            m.id != "yolo/coco",
            Reverse(known.count()),
            m.cost,
            (m.default_est_ms() * 10.0) as u32,
            m.id.len(),
            m.id.clone(),
        )
    })
}

/// Every object, tag and attribute that the query names.
fn collect_words(expr: &Expr, words: &mut Vec<String>) {
    let mut add = |term: &TermExpr| {
        words.extend(term.attrs.iter().chain([&term.name]).cloned());
    };
    match expr {
        Expr::Term(term) => add(term),
        Expr::Spatial { lhs, rhs, .. } => {
            for side in [lhs, rhs] {
                if let SpatialOperand::Term(term) = side {
                    add(term);
                }
            }
        }
        Expr::Or {
            branches: items, ..
        }
        | Expr::And { items, .. } => items.iter().for_each(|item| collect_words(item, words)),
        Expr::Not { inner, .. } | Expr::Group { inner, .. } => collect_words(inner, words),
        Expr::Ocr(_) => {}
    }
}

fn falls_back(query: &ResolvedQuery) -> bool {
    let mut notes = query.notes.iter();
    notes.any(|note| note.kind == ScopeNoteKind::OpenVocabFallback)
}

fn first_diagnostic(err: DslError) -> Option<Diagnostic> {
    err.diagnostics.into_iter().next()
}

/// A problem of the query in one line.
fn describe(problem: Option<&Diagnostic>) -> String {
    let Some(problem) = problem else {
        return "The query cannot run.".to_string();
    };
    let middle = match problem.code.as_str() {
        "E101" | "E106" => ": whole-image tags have no bounding boxes",
        "E104" => "; the name collides",
        _ => "",
    };
    let help = problem.help.as_deref().unwrap_or(&problem.label);
    format!("{}{middle}; {help}", problem.message)
}

/// Quotes a query for the shell of this system, PowerShell or a POSIX shell.
fn shell_quote(query: &str) -> String {
    if cfg!(windows) {
        powershell_quote(query)
    } else {
        format!("'{}'", query.replace('\'', r"'\''"))
    }
}

/// Without double quotes in the query, every PowerShell passes it on unchanged. Those of a prompt have to stay, and
/// Windows PowerShell 5.1 needs a backslash before them, and two for each backslash directly before one.
/// PowerShell also ends a string at a typographic apostrophe. `shellQuery` in website/app.js does the same.
fn powershell_quote(query: &str) -> String {
    let mut out = String::from("'");
    let mut backslashes = 0;
    for c in text_literals_to_regex(query).chars() {
        match c {
            '"' => out.push_str(&"\\".repeat(backslashes + 1)),
            '\'' | '\u{2018}'..='\u{201B}' => out.push(c),
            _ => {}
        }
        backslashes = if c == '\\' { backslashes + 1 } else { 0 };
        out.push(c);
    }
    out.push('\'');
    out
}

fn total_download_bytes(m: &Manifest) -> u64 {
    m.weights
        .iter()
        .chain(m.assets.iter())
        .filter_map(|w| w.size_bytes)
        .sum()
}

fn build_install_commands(
    missing: &[PackSummary],
    bundles: &[BundleManifest],
    installed_ids: &BTreeSet<String>,
    catalog: &[Manifest],
) -> Vec<String> {
    if missing.is_empty() {
        return Vec::new();
    }
    let missing_set: BTreeSet<String> = missing.iter().map(|p| p.id.clone()).collect();
    let mut cmds = Vec::new();

    let mut best_bundle: Option<&BundleManifest> = None;
    for b in bundles {
        let b_set: BTreeSet<String> = b.packages.iter().cloned().collect();
        // A filtered catalog (`--commercial-only`) lacks packs that the bundle would install.
        if !b_set.iter().all(|id| catalog.iter().any(|m| m.id == *id)) {
            continue;
        }
        if missing_set.is_subset(&b_set) {
            let extra = b_set
                .iter()
                .filter(|id| !missing_set.contains(*id) && !installed_ids.contains(*id))
                .count();
            if extra <= 2 {
                match best_bundle {
                    None => best_bundle = Some(b),
                    Some(cur) if b.packages.len() < cur.packages.len() => best_bundle = Some(b),
                    _ => {}
                }
            }
        }
    }

    if missing.len() == 1 {
        cmds.push(format!("picgrep install {}", missing[0].id));
    } else {
        if let Some(b) = best_bundle {
            cmds.push(format!("picgrep install @bundle/{}", b.name));
        }
        let individual: Vec<String> = missing
            .iter()
            .map(|p| format!("picgrep install {}", p.id))
            .collect();
        cmds.push(individual.join(" && "));
    }
    cmds
}

/// A part of the query with what the local packs can answer.
struct Checked {
    expr: Expr,
    /// The packs answer this part completely.
    is_local: bool,
    parts: Vec<Checked>,
    /// For a term, or each side of a relation: what remains once an unknown attribute or the relation is dropped.
    loose: Vec<Option<Expr>>,
}

/// The loosest local query: it accepts every image that the full query accepts. `None` means that the packs know
/// nothing useful. Negation swaps it with [`prefilter_under`], so an unknown term in an OR or a NOT cannot simply
/// be left out.
fn prefilter_over(node: &Checked) -> Option<Expr> {
    match &node.expr {
        Expr::And { .. } => join_all(node.parts.iter().map(prefilter_over)),
        Expr::Or { .. } => join_any(node.parts.iter().map(prefilter_over), true),
        Expr::Not { .. } => negate(prefilter_under(&node.parts[0])),
        Expr::Group { quantifier, .. } => match quantifier {
            Some(_) if node.is_local => Some(node.expr.clone()),
            Some(q) if q.min == 0 => None,
            _ => prefilter_over(&node.parts[0]),
        },
        _ if node.is_local => Some(node.expr.clone()),
        _ => join_all(node.loose.iter().cloned()),
    }
}

/// The tightest local query: it accepts no image that the full query rejects.
fn prefilter_under(node: &Checked) -> Option<Expr> {
    match &node.expr {
        Expr::And { .. } => {
            let parts: Option<Vec<Expr>> = node.parts.iter().map(prefilter_under).collect();
            join_all(parts?.into_iter().map(Some))
        }
        Expr::Or { .. } => join_any(node.parts.iter().map(prefilter_under), false),
        Expr::Not { .. } => negate(prefilter_over(&node.parts[0])),
        Expr::Group {
            quantifier: None, ..
        } => prefilter_under(&node.parts[0]),
        _ => node.is_local.then(|| node.expr.clone()),
    }
}

fn negate(inner: Option<Expr>) -> Option<Expr> {
    inner.map(|inner| Expr::Not {
        span: inner.span(),
        inner: Box::new(inner),
    })
}

/// Joins the known parts with AND.
fn join_all(parts: impl Iterator<Item = Option<Expr>>) -> Option<Expr> {
    let mut items = Vec::new();
    for part in parts.flatten() {
        match part {
            Expr::And { items: inner, .. } => items.extend(inner),
            other => items.push(other),
        }
    }
    let span = items.first()?.span();
    Some(if items.len() == 1 {
        items.remove(0)
    } else {
        Expr::And {
            items,
            separators: Vec::new(),
            span,
        }
    })
}

/// Joins the known parts with OR. With `needs_all` one unknown part makes the result unknown.
fn join_any(parts: impl Iterator<Item = Option<Expr>>, needs_all: bool) -> Option<Expr> {
    let mut branches = Vec::new();
    for part in parts {
        match part {
            Some(Expr::Or { branches: b, .. }) => branches.extend(b),
            Some(other) => branches.push(other),
            None if needs_all => return None,
            None => {}
        }
    }
    let span = branches.first()?.span();
    Some(if branches.len() == 1 {
        branches.remove(0)
    } else {
        Expr::Or { branches, span }
    })
}

/// Where a term stands. Only inside a relation it needs the relation for its error message.
#[derive(Clone, Copy)]
enum Place {
    Alone,
    Subject(picgrep_core::SpatialRelation),
    Target(picgrep_core::SpatialRelation),
}

struct AdvisorCtx<'a> {
    query: &'a str,
    /// The packs that answer a term if they can: the installed ones, and in a second pass also those to install.
    usable: Vec<Manifest>,
    installed_ids: &'a BTreeSet<String>,
    /// Every installed or available pack, the installed ones first.
    catalog: &'a [Manifest],
    prefs: &'a PackPreferences,
    /// Words that one pack should know together, see [`best_pack`]. Usually empty.
    together: Vec<String>,
    pack_terms: BTreeMap<String, BTreeSet<String>>,
    vlm_reqs: BTreeMap<String, VlmRequirement>,
    clauses: Vec<ClauseAnalysis>,
    warnings: Vec<String>,
    notes: Vec<String>,
    has_query_fix_issue: bool,
}

impl<'a> AdvisorCtx<'a> {
    fn check(&mut self, expr: &Expr) -> Checked {
        let mut parts: Vec<Checked> = match expr {
            Expr::Or {
                branches: items, ..
            }
            | Expr::And { items, .. } => items.iter().map(|item| self.check(item)).collect(),
            Expr::Not { inner, .. } | Expr::Group { inner, .. } => vec![self.check(inner)],
            Expr::Term(term) => return self.check_term(term, Place::Alone),
            Expr::Ocr(ocr) => return self.check_ocr(ocr),
            Expr::Spatial {
                lhs, relation, rhs, ..
            } => {
                let sides = [
                    self.check_operand(lhs, Place::Subject(*relation)),
                    self.check_operand(rhs, Place::Target(*relation)),
                ];
                return Checked {
                    expr: expr.clone(),
                    is_local: sides.iter().all(|side| side.is_local),
                    parts: Vec::new(),
                    loose: sides.into_iter().flat_map(|side| side.loose).collect(),
                };
            }
        };
        if let Expr::And {
            items, separators, ..
        } = expr
        {
            let words = self.words();
            for (i, pair) in items.windows(2).enumerate() {
                if separators.get(i) == Some(&AndSeparator::Whitespace)
                    && words.may_describe(&pair[0], &pair[1])
                    && has_upper_bound(&pair[1])
                {
                    // `dancing cat{1}` may allow more cats than `cat{1}`.
                    parts[i + 1].is_local = false;
                }
            }
        }
        Checked {
            expr: expr.clone(),
            is_local: parts.iter().all(|part| part.is_local),
            parts,
            loose: Vec::new(),
        }
    }

    fn check_operand(&mut self, operand: &SpatialOperand, place: Place) -> Checked {
        match operand {
            SpatialOperand::Term(term) => self.check_term(term, place),
            SpatialOperand::Ocr(ocr) => self.check_ocr(ocr),
        }
    }

    fn check_ocr(&mut self, ocr: &OcrExpr) -> Checked {
        let text = format_ocr(ocr);
        let chosen = picgrep_dsl::choose_ocr_pack(&self.usable, self.prefs)
            .map(|choice| choice.chosen.id.clone());
        let pack = chosen.and_then(|id| self.pack(&id)).or_else(|| {
            let packs = self.catalog.iter().filter(|m| m.role == Role::Ocr);
            packs.min_by_key(|m| {
                (
                    Some(&m.id) != self.prefs.ocr.as_ref(),
                    m.id != "ocr/rapid",
                    m.is_tier2(),
                    m.cost,
                    (m.default_est_ms() * 10.0) as u32,
                    m.id.clone(),
                )
            })
        });
        let Some(pack) = pack else {
            self.add_vlm(
                text,
                !ocr.anchors.is_empty(),
                false,
                "No OCR package is available in configured registries.".into(),
                "Install an OCR pack (e.g. `ocr/rapid`) or use a VLM/vLLM model with strong OCR (e.g. Qwen2.5-VL).",
            );
            return leaf(Expr::Ocr(ocr.clone()), false, None);
        };
        if self.refuse_broken_pack(text.clone(), [&pack.id].into_iter()) {
            return leaf(Expr::Ocr(ocr.clone()), false, None);
        }
        let note = if self.installed_ids.contains(&pack.id) {
            format!("Handled by installed OCR pack `{}`", pack.id)
        } else {
            format!("Install `{}` to enable deterministic OCR matching", pack.id)
        };
        self.add_covered(pack, text.clone(), text, None, note);
        leaf(
            Expr::Ocr(ocr.clone()),
            true,
            loosen(ocr.quantifier).map(|quantifier| {
                Expr::Ocr(OcrExpr {
                    quantifier,
                    ..ocr.clone()
                })
            }),
        )
    }

    fn check_term(&mut self, term: &TermExpr, place: Place) -> Checked {
        let unusable = || leaf(Expr::Term(term.clone()), false, None);

        // 1. What the installed packs say. A guess by an open-vocabulary model is not an answer here.
        let now = self.resolve(term, place, &self.usable);
        if let Ok(resolved) = &now {
            if !falls_back(resolved) {
                return self.accept(term, resolved, None);
            }
        }
        let problem = now.err();
        if problem.as_ref().is_some_and(|p| p.code == "E104") {
            self.add_term_fix(term, problem);
            return unusable();
        }

        // 2. Which packs are missing.
        let prefix = self.words().read_prefix(term);
        if term.quoted || matches!(&prefix, Prefix::Prompt) {
            return match self.prompt_pack(term) {
                PromptPack::Found(pack) => self.try_with(term, place, &[pack], None),
                PromptPack::NeedsAdapter(id) => {
                    self.add_vlm(
                        format_term(term),
                        false,
                        false,
                        format!("`{id}` is a Tier-2 template."),
                        &format!(
                            "`{id}` only works with your own adapter that speaks picgrep JSON-RPC."
                        ),
                    );
                    unusable()
                }
                PromptPack::None => {
                    self.add_term_fix(term, problem);
                    unusable()
                }
            };
        }
        let (namespace, attrs) = match &prefix {
            Prefix::Namespace(ns) => (Some(ns.as_str()), term.attrs.clone()),
            Prefix::Attribute(attr) => {
                (None, [&term.attrs[..], std::slice::from_ref(attr)].concat())
            }
            Prefix::None | Prefix::Prompt => (None, term.attrs.clone()),
        };

        let mut missing = Vec::new();
        let mut unknown_attrs = Vec::new();
        for attr in &attrs {
            let is_attribute = |m: &Manifest| matches!(m.role, Role::Enricher | Role::Classifier);
            let is_enricher = |m: &Manifest| m.role == Role::Enricher;
            if known_spelling(&self.usable, attr, is_attribute).is_some() {
                continue;
            }
            let pack = best_pack(self.catalog, attr, &self.together, is_enricher)
                .or_else(|| best_pack(self.catalog, attr, &self.together, is_attribute));
            match pack {
                Some(pack) => missing.push(pack),
                None => unknown_attrs.push(attr.clone()),
            }
        }

        let in_namespace = |m: &Manifest| {
            m.role != Role::OpenVocab
                && namespace.is_none_or(|ns| m.namespace() == ns || m.id == ns)
        };
        let is_detector = |m: &Manifest| m.role == Role::Detector && in_namespace(m);
        // Boxes are needed here, so a detector wins over a tag of the same name (`orange` the fruit).
        let needs_object = !matches!(place, Place::Alone)
            || !term.anchors.is_empty()
            || !attrs.is_empty()
            || term.quantifier.is_some_and(|q| q.min >= 2);
        let name = &term.name;
        let knows = |accepts: &dyn Fn(&Manifest) -> bool| {
            known_spelling(&self.usable, name, accepts).is_some()
        };
        let detector =
            best_pack(self.catalog, name, &self.together, is_detector).filter(|_| needs_object);
        let pack = detector.or_else(|| best_pack(self.catalog, name, &self.together, in_namespace));
        let is_installed = if detector.is_some() {
            knows(&is_detector)
        } else {
            knows(&in_namespace)
        };
        match pack {
            Some(pack) if !is_installed => missing.push(pack),
            Some(_) => {}
            None => {
                self.add_unknown_term(term, place, &unknown_attrs);
                return unusable();
            }
        }
        if unknown_attrs.is_empty() {
            return self.try_with(term, place, &missing, None);
        }
        let is_known = |attr: &&String| !unknown_attrs.contains(attr);
        let is_unknown_attr = matches!(&prefix, Prefix::Attribute(attr) if !is_known(&attr));
        let object = TermExpr {
            attrs: term.attrs.iter().filter(is_known).cloned().collect(),
            prefix: term.prefix.clone().filter(|_| !is_unknown_attr),
            ..term.clone()
        };
        self.try_with(term, place, &missing, Some((object, unknown_attrs)))
    }

    /// Checks `term` again with the packs to install. `without_attrs` is the term without the attributes that
    /// no pack knows.
    fn try_with(
        &mut self,
        term: &TermExpr,
        place: Place,
        missing: &[&Manifest],
        without_attrs: Option<(TermExpr, Vec<String>)>,
    ) -> Checked {
        let missing = missing.iter().copied().cloned();
        let packs: Vec<Manifest> = self.usable.iter().cloned().chain(missing).collect();
        let (checked, place) = match (&without_attrs, place) {
            // An object with an attribute needs boxes, also after the attribute is dropped.
            (Some((object, _)), Place::Alone) => {
                (object, Place::Subject(picgrep_core::SpatialRelation::Near))
            }
            (Some((object, _)), _) => (object, place),
            (None, _) => (term, place),
        };
        match self.resolve(checked, place, &packs) {
            Ok(resolved) if !falls_back(&resolved) => self.accept(term, &resolved, without_attrs),
            Ok(_) => {
                self.add_unknown_term(term, place, &[]);
                leaf(Expr::Term(term.clone()), false, None)
            }
            Err(problem) => {
                match &without_attrs {
                    Some((_, attrs)) if problem.code == "E101" => {
                        let (attr, name) = (&attrs[0], &term.name);
                        let message = format!(
                            "attribute `{attr}` needs an object, but `{name}` is one of the whole-image tags"
                        );
                        self.add_term_fix(
                            term,
                            Some(Diagnostic {
                                code: "E107".into(),
                                message,
                                help: Some(format!("remove `{attr}` or name an object")),
                                ..problem
                            }),
                        );
                    }
                    _ => self.add_term_fix(term, Some(problem)),
                }
                leaf(Expr::Term(term.clone()), false, None)
            }
        }
    }

    /// Lets the scope checker decide about one term in its place.
    fn resolve(
        &self,
        term: &TermExpr,
        place: Place,
        manifests: &[Manifest],
    ) -> Result<ResolvedQuery, Diagnostic> {
        let term = SpatialOperand::Term(term.clone());
        let expr = match (term, place) {
            (SpatialOperand::Term(term), Place::Alone) => Expr::Term(term),
            (term, Place::Subject(relation) | Place::Target(relation)) => Expr::Spatial {
                span: term.span(),
                lhs: term.clone(),
                relation,
                rhs: term,
            },
            (SpatialOperand::Ocr(ocr), Place::Alone) => Expr::Ocr(ocr),
        };
        check_scope_with(self.query, &expr, manifests, self.prefs).map_err(|err| {
            let mut problems = err.diagnostics;
            // Both sides are the same term, and each side gets its own advice.
            let problem = match place {
                Place::Target(_) => problems.pop(),
                _ => (!problems.is_empty()).then(|| problems.swap_remove(0)),
            };
            problem.expect("a scope error has a diagnostic")
        })
    }

    /// Records the packs that answer `term`.
    fn accept(
        &mut self,
        term: &TermExpr,
        query: &ResolvedQuery,
        without_attrs: Option<(TermExpr, Vec<String>)>,
    ) -> Checked {
        self.add_notes(query, &[ScopeNoteKind::Alias, ScopeNoteKind::PackChoice]);
        let Some(resolved) = resolved_term(&query.expr) else {
            return leaf(Expr::Term(term.clone()), false, None);
        };
        let attrs = resolved.attrs.iter().map(|attr| &attr.package_id);
        if self.refuse_broken_pack(format_term(term), attrs.chain([&resolved.package_id])) {
            return leaf(Expr::Term(term.clone()), false, None);
        }
        let target = &term.name;
        for attr in &resolved.attrs {
            let Some(pack) = self.pack(&attr.package_id) else {
                continue;
            };
            let raw = &attr.raw_name;
            let note = if self.installed_ids.contains(&pack.id) {
                format!(
                    "Crop attribute `{raw}` handled by installed enricher `{}`",
                    pack.id
                )
            } else {
                format!(
                    "Install `{}` to evaluate `{raw}` on `{target}` crops",
                    pack.id
                )
            };
            let label = format!("{} (attr on {target})", attr.canonical_name);
            let canonical = Some(attr.canonical_name.clone());
            self.add_covered(pack, label, format!("{raw}:{target}"), canonical, note);
        }
        if let Some((_, unknown_attrs)) = &without_attrs {
            self.add_unknown_attrs(unknown_attrs, target);
        }
        let Some(pack) = self.pack(&resolved.package_id) else {
            return leaf(Expr::Term(term.clone()), false, None);
        };
        if pack.role == Role::OpenVocab && !term.name.is_ascii() && pack.runner == "onnx-clip" {
            let note = format!(
                "`{}` understands English only. For other languages install `clip/siglip2` and set `preferred_open_vocab = \"clip/siglip2\"` in config.toml.",
                pack.id
            );
            self.add_note(note);
        }
        let note = if self.installed_ids.contains(&pack.id) {
            format!("Handled by installed pack `{}` ({})", pack.id, pack.role)
        } else {
            format!(
                "Install `{}` ({}) for deterministic matching",
                pack.id, pack.role
            )
        };
        let canonical = resolved.canonical_name.clone();
        let text = format_term(term);
        self.add_covered(pack, canonical.clone(), text, Some(canonical), note);

        let is_local = without_attrs.is_none();
        let object = without_attrs.map_or_else(|| term.clone(), |(object, _)| object);
        let loose = loosen(object.quantifier).map(|quantifier| {
            let mut loose = TermExpr {
                quantifier,
                ..object
            };
            // `orange near forklift` means the fruit, but `orange` alone could also be the color.
            let is_bare = loose.prefix.is_none()
                && loose.attrs.is_empty()
                && loose.anchors.is_empty()
                && loose.quantifier.is_none();
            let is_tag = |m: &Manifest| !matches!(m.role, Role::Detector | Role::OpenVocab);
            if is_bare
                && pack.role == Role::Detector
                && known_spelling(self.catalog, &loose.name, is_tag).is_some()
            {
                loose.prefix = Some(pack.namespace().to_string());
            }
            Expr::Term(loose)
        });
        leaf(Expr::Term(term.clone()), is_local, loose)
    }

    fn words(&self) -> Words<'a> {
        Words {
            catalog: self.catalog,
        }
    }

    fn pack(&self, id: &str) -> Option<&'a Manifest> {
        self.catalog.iter().find(|m| m.id == id)
    }

    /// The open-vocabulary pack to install for `clip:"a phrase"`.
    fn prompt_pack(&self, term: &TermExpr) -> PromptPack<'a> {
        let ns = term.prefix.as_deref().map(str::to_ascii_lowercase);
        let choice = picgrep_dsl::choose_open_vocab_pack(self.catalog, ns.as_deref(), self.prefs);
        let Some(choice) = choice else {
            return PromptPack::None;
        };
        let runnable = choice.candidates.iter().copied().filter(|m| !m.is_tier2());
        let best = runnable.min_by_key(|m| {
            (
                Some(&m.id) != self.prefs.open_vocab.as_ref(),
                !term.name.is_ascii() && m.runner != "onnx-siglip",
                m.cost,
                (m.default_est_ms() * 10.0) as u32,
                m.id.clone(),
            )
        });
        match best {
            Some(pack) => PromptPack::Found(pack),
            None => PromptPack::NeedsAdapter(choice.chosen.id.clone()),
        }
    }

    fn add_covered(
        &mut self,
        pack: &Manifest,
        label: String,
        expression: String,
        canonical_term: Option<String>,
        note: String,
    ) {
        self.pack_terms
            .entry(pack.id.clone())
            .or_default()
            .insert(label);
        self.clauses.push(ClauseAnalysis {
            expression,
            coverage: if self.installed_ids.contains(&pack.id) {
                ClauseCoverage::Installed
            } else {
                ClauseCoverage::AvailableInRegistry
            },
            package_id: Some(pack.id.clone()),
            canonical_term,
            role: Some(pack.role),
            note,
        });
    }

    fn add_vlm(
        &mut self,
        term: String,
        needs_bounding_boxes: bool,
        clip_fallback_possible: bool,
        reason: String,
        recommendation: &str,
    ) {
        self.clauses.push(ClauseAnalysis {
            expression: term.clone(),
            coverage: ClauseCoverage::NeedsVlm,
            package_id: None,
            canonical_term: None,
            role: None,
            note: reason.clone(),
        });
        self.vlm_reqs.insert(
            term.clone(),
            VlmRequirement {
                term,
                needs_bounding_boxes,
                clip_fallback_possible,
                reason,
                recommendation: recommendation.to_string(),
            },
        );
    }

    fn add_unknown_attrs(&mut self, attrs: &[String], target: &str) {
        for attr in attrs {
            self.add_vlm(
                format!("{attr}:{target}"),
                false,
                false,
                format!("Fine-grained object attribute `{attr}` on `{target}` has no deterministic crop enricher pack."),
                &format!("Use `picgrep` to locate `{target}` crops first, then ask vLLM (e.g. Qwen2.5-VL / Gemma-3) whether `{target}` has attribute `{attr}`."),
            );
        }
    }

    fn add_unknown_term(&mut self, term: &TermExpr, place: Place, unknown_attrs: &[String]) {
        self.add_unknown_attrs(unknown_attrs, &term.name);
        let name = &term.name;
        let needs_boxes = !matches!(place, Place::Alone)
            || !term.anchors.is_empty()
            || term
                .quantifier
                .is_some_and(|q| q != Quantifier::AT_LEAST_ONE);
        let has_clip = self.catalog.iter().any(|m| m.role == Role::OpenVocab);
        let (reason, recommendation) = if needs_boxes {
            (
                format!("`{name}` is not in any installed/registry detector vocabulary, and requires bounding-box coordinates (for spatial relation, @anchor, or exact count)."),
                "Use a Grounding VLM via vLLM (e.g. Qwen2.5-VL / Molmo), or train & export a custom ONNX detector (`manifest.yaml` + `.onnx`).",
            )
        } else if has_clip {
            (
                format!("`{name}` is not in any deterministic pack vocabulary (quality/color/COCO/OCR)."),
                "For coarse whole-image concepts, `clip/open` can score it; for fine-grained semantics, actions, or reasoning, pass `picgrep` pre-filtered candidates to vLLM (e.g. Qwen2.5-VL-7B-Instruct or Gemma-3).",
            )
        } else {
            (
                format!("`{name}` is not covered by any installed or registry pack."),
                "Pre-filter candidates with deterministic `picgrep` terms first, then verify this concept via vLLM Vision API or a Tier-2 plugin.",
            )
        };
        self.add_vlm(
            format_term(term),
            needs_boxes,
            !needs_boxes && has_clip,
            reason,
            recommendation,
        );
    }

    fn add_term_fix(&mut self, term: &TermExpr, problem: Option<Diagnostic>) {
        self.add_clause_fix(format_term(term), describe(problem.as_ref()));
    }

    /// Reports an installed pack that a search would refuse to use. Returns whether there is one.
    fn refuse_broken_pack<'p>(
        &mut self,
        expression: String,
        mut pack_ids: impl Iterator<Item = &'p String>,
    ) -> bool {
        let message = pack_ids.find_map(|id| {
            let pack = self.pack(id).filter(|_| self.installed_ids.contains(id))?;
            let err = check_manifest(pack).err()?;
            let err = EngineError::UnusablePackage {
                package_id: id.clone(),
                reason: err.to_string(),
            };
            Some(err.to_string())
        });
        let is_broken = message.is_some();
        if let Some(message) = message {
            self.add_clause_fix(expression, message);
        }
        is_broken
    }

    fn add_clause_fix(&mut self, expression: String, message: String) {
        self.clauses.push(ClauseAnalysis {
            expression,
            coverage: ClauseCoverage::NeedsQueryFix,
            package_id: None,
            canonical_term: None,
            role: None,
            note: message.clone(),
        });
        self.add_fix(message);
    }

    fn add_fix(&mut self, message: String) {
        self.has_query_fix_issue = true;
        if !self.warnings.contains(&message) {
            self.warnings.push(message);
        }
    }

    fn add_note(&mut self, note: String) {
        if !self.notes.contains(&note) {
            self.notes.push(note);
        }
    }

    fn add_notes(&mut self, query: &ResolvedQuery, kinds: &[ScopeNoteKind]) {
        for note in query.notes.iter().filter(|n| kinds.contains(&n.kind)) {
            self.add_note(note.message.clone());
        }
    }
}

enum PromptPack<'m> {
    Found(&'m Manifest),
    /// Only a plugin template with this package ID exists.
    NeedsAdapter(String),
    None,
}

fn leaf(expr: Expr, is_local: bool, loose: Option<Expr>) -> Checked {
    Checked {
        expr,
        is_local,
        parts: Vec::new(),
        loose: vec![loose],
    }
}

/// Without its relation or attribute a term matches more objects, so only the lower bound of a count still holds.
/// `None` means that the term says nothing any more.
fn loosen(quantifier: Option<Quantifier>) -> Option<Option<Quantifier>> {
    match quantifier {
        Some(q) if q.min == 0 => None,
        Some(q) => Some(Some(Quantifier::range(q.min, None))),
        None => Some(None),
    }
}

fn has_upper_bound(expr: &Expr) -> bool {
    let is_bounded = |quantifier: Option<Quantifier>| quantifier.is_some_and(|q| q.max.is_some());
    let is_side_bounded = |side: &SpatialOperand| match side {
        SpatialOperand::Term(term) => is_bounded(term.quantifier),
        SpatialOperand::Ocr(ocr) => is_bounded(ocr.quantifier),
    };
    match expr {
        Expr::Term(term) => is_bounded(term.quantifier),
        Expr::Spatial { lhs, rhs, .. } => is_side_bounded(lhs) || is_side_bounded(rhs),
        _ => false,
    }
}

fn resolved_term(expr: &ResolvedExpr) -> Option<&ResolvedTerm> {
    match expr {
        ResolvedExpr::Term(term)
        | ResolvedExpr::Spatial {
            lhs: ResolvedSpatialOperand::Term(term),
            ..
        } => Some(term),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use picgrep_registry::starter;

    #[test]
    fn plan_identifies_missing_packs_and_install_commands() {
        let available = starter::load_embedded_manifests();
        let bundles = starter::load_embedded_bundles();
        let installed: Vec<Manifest> = available
            .iter()
            .filter(|m| m.id == "core/quality")
            .cloned()
            .collect();

        let report = advise_query(
            r#"-blur red mug left-of laptop text:/INV-\d+/"#,
            &installed,
            &available,
            &bundles,
        )
        .unwrap();

        assert_eq!(report.readiness, PlanReadiness::InstallRequired);
        assert_eq!(report.deterministic_coverage_pct, 100);
        assert_eq!(report.installed_packs_used.len(), 1);
        assert_eq!(report.installed_packs_used[0].id, "core/quality");

        let missing_ids: Vec<&str> = report
            .missing_packs_to_install
            .iter()
            .map(|p| p.id.as_str())
            .collect();
        assert!(missing_ids.contains(&"core/color"));
        assert!(missing_ids.contains(&"yolo/coco"));
        assert!(missing_ids.contains(&"ocr/rapid") || missing_ids.contains(&"ocr/english"));
        assert!(report
            .recommended_install_commands
            .iter()
            .any(|c| c.contains("@bundle/")));
        assert!(report.vlm_requirements.is_empty());
    }

    #[test]
    fn plan_flags_vlm_requirements_and_builds_hybrid_prefilter_query() {
        let available = starter::load_embedded_manifests();
        let bundles = starter::load_embedded_bundles();
        let starter_ids = [
            "core/quality",
            "core/color",
            "yolo/coco",
            "ocr/rapid",
            "clip/open",
        ];
        let installed: Vec<Manifest> = available
            .iter()
            .filter(|m| starter_ids.contains(&m.id.as_str()))
            .cloned()
            .collect();

        let report = advise_query(
            "-blur wearing_helmet:person near forklift",
            &installed,
            &available,
            &bundles,
        )
        .unwrap();

        assert_eq!(report.readiness, PlanReadiness::VlmAssisted);
        assert!(report.vlm_requirements.len() >= 2);
        assert!(report
            .vlm_requirements
            .iter()
            .any(|v| v.term.contains("wearing_helmet:person")));
        assert!(report
            .vlm_requirements
            .iter()
            .any(|v| v.term == "forklift" && v.needs_bounding_boxes));
        let prefilter = report.hybrid_prefilter_query.as_deref().unwrap_or("");
        assert!(prefilter.contains("-blur"));
        assert!(prefilter.contains("person"));
        assert!(report.format_human().contains("vLLM"));

        // With `face/emotion` now in the built-in registry, `smiling:person` is natively covered!
        let emo_report =
            advise_query("-blur smiling:person", &installed, &available, &bundles).unwrap();
        assert_eq!(emo_report.readiness, PlanReadiness::InstallRequired);
        assert!(emo_report
            .missing_packs_to_install
            .iter()
            .any(|p| p.id == "face/emotion"));
    }

    fn packs(ids: &[&str]) -> Vec<Manifest> {
        let available = starter::load_embedded_manifests();
        let pack = |id: &&str| available.iter().find(|m| m.id == *id).cloned();
        ids.iter()
            .map(|id| pack(id).unwrap_or_else(|| panic!("no pack {id}")))
            .collect()
    }

    fn advise(query: &str, installed: &[&str]) -> QueryPlanReport {
        let available = starter::load_embedded_manifests();
        let bundles = starter::load_embedded_bundles();
        advise_query(query, &packs(installed), &available, &bundles)
            .unwrap_or_else(|e| panic!("{query}: {e}"))
    }

    fn missing(report: &QueryPlanReport) -> Vec<&str> {
        let packs = report.missing_packs_to_install.iter();
        packs.map(|p| p.id.as_str()).collect()
    }

    /// Queries of every kind: fine, ambiguous, misused and unknown.
    fn many_queries() -> Vec<String> {
        let parts = [
            "cat",
            "Cat",
            "couch",
            "person{2}",
            "person @left",
            "orange",
            "orange{2}",
            "orange @top",
            "blur",
            "blur{2}",
            "blur @top",
            "red",
            "red~0.5",
            "red @top",
            "@center red mug",
            "smiling:person",
            "blur:person",
            "red:blur",
            "red orange",
            "gray pink cat",
            "yolo:cat",
            "yolo:unicorn",
            "core:orange",
            "unicorn",
            "unicorn{2}",
            "wearing_helmet:person",
            "foo:cat",
            "constructor",
            "text:\"a\"",
            "text:/a\\/b/ @top",
            "clip:\"a dog\"",
            "clip:\"a dog\" @top",
            "clip:\"a dog\"{2}",
            "yolo:\"cat\"",
            "semantic:\"แมว\"",
            "outdoor",
            "face",
            "angry face",
            "doc_table",
            "hands_up",
            "detr:cat",
            "1girl",
        ];
        let mut queries: Vec<String> = parts.iter().map(|p| p.to_string()).collect();
        for (i, a) in parts.iter().enumerate() {
            let b = parts[(i * 7 + 3) % parts.len()];
            queries.extend([
                format!("{a} {b}"),
                format!("{a}, {b}"),
                format!("{a} | {b}"),
                format!("-({a} {b})"),
                format!("({a} | cat) @top"),
                format!("-{a}"),
            ]);
            // Two anchored or quantified sides are fine, a second relation is not valid syntax.
            queries.extend([format!("{a} on sofa"), format!("cat near {a}")]);
        }
        queries.retain(|q| parse_query(q).is_ok());
        queries
    }

    #[test]
    fn the_plan_agrees_with_the_compiler() {
        let available = starter::load_embedded_manifests();
        let bundles = starter::load_embedded_bundles();
        let sets: [&[&str]; 6] = [
            &[],
            &["core/quality", "core/color"],
            &STARTER_PACKS,
            &[
                "core/quality",
                "core/color",
                "yolo/coco",
                "ocr/rapid",
                "clip/open",
            ],
            &[
                "core/quality",
                "pose/movenet",
                "pose/yolo",
                "seg/segformer",
                "yolo/coco-nano",
                "ocr/english",
            ],
            &[
                "core/color",
                "detr/rfdetr",
                "yolo/coco",
                "face/emotion",
                "clip/siglip2",
            ],
        ];
        let queries = many_queries();
        assert!(queries.len() > 250, "{}", queries.len());
        for ids in sets {
            let installed = packs(ids);
            for query in &queries {
                let context = format!("`{query}` with {ids:?}");
                let report = advise_query(query, &installed, &available, &bundles).unwrap();
                let now = picgrep_dsl::compile_query(query, &installed);
                let runs = now.as_ref().is_ok_and(|q| !falls_back(q));
                assert_eq!(
                    report.readiness == PlanReadiness::Ready,
                    runs,
                    "{context}: {report:?}"
                );

                let to_install = missing(&report);
                let new = available
                    .iter()
                    .filter(|m| to_install.contains(&m.id.as_str()));
                let after: Vec<Manifest> = installed.iter().chain(new).cloned().collect();
                let then = picgrep_dsl::compile_query(query, &after);
                match report.readiness {
                    PlanReadiness::Ready | PlanReadiness::InstallRequired => {
                        let used = then.unwrap_or_else(|e| panic!("{context}: {e}"));
                        assert!(!falls_back(&used), "{context}");
                        for id in to_install {
                            let needed = used.requirements.iter().any(|r| r.package_id == id);
                            assert!(needed, "{context}: {id} is not needed");
                        }
                    }
                    PlanReadiness::NeedsQueryFix => {
                        assert!(!report.warnings.is_empty(), "{context}");
                        assert!(!runs, "{context}");
                    }
                    PlanReadiness::VlmAssisted => {
                        assert!(!report.vlm_requirements.is_empty(), "{context}");
                    }
                }
                if let Some(prefilter) = &report.hybrid_prefilter_query {
                    let filter = picgrep_dsl::compile_query(prefilter, &after);
                    assert!(
                        filter.is_ok_and(|q| !falls_back(&q)),
                        "{context}: {prefilter}"
                    );
                }
            }
        }
    }

    #[test]
    fn misused_tags_need_a_query_fix() {
        let clip = [&STARTER_PACKS[..], &["clip/open"]].concat();
        for query in [
            "blur @top",
            "red @top mug",
            "blur{2}",
            "red:landscape",
            "blur on sofa",
            "clip:\"a dog\" @top",
            "yolo:\"cat\"",
            "foo:\"cat\"",
            "dancing:blur",
            "(cat landscape) @top",
        ] {
            let report = advise(query, &clip);
            assert_eq!(
                report.readiness,
                PlanReadiness::NeedsQueryFix,
                "{query}: {report:?}"
            );
        }
        for query in [
            "orange{2}",
            "orange @top",
            "Person",
            "clip:\"a dog on grass\"",
            "red~0.5 cup",
        ] {
            let report = advise(query, &clip);
            assert_eq!(
                report.readiness,
                PlanReadiness::Ready,
                "{query}: {report:?}"
            );
        }
        // Without the detector the color is not the answer to a question about objects.
        assert_eq!(
            missing(&advise("orange @top", &["core/color"])),
            ["yolo/coco"]
        );
    }

    #[test]
    fn the_default_packs_are_recommended_first() {
        let core = ["core/quality", "core/color"];
        assert_eq!(missing(&advise("text:\"a\"", &core)), ["ocr/rapid"]);
        assert_eq!(missing(&advise("person", &core)), ["yolo/coco"]);
        assert_eq!(missing(&advise("clip:\"a dog\"", &core)), ["clip/open"]);
        assert_eq!(missing(&advise("clip:\"แมว\"", &core)), ["clip/siglip2"]);
        let used = advise("text:\"a\"", &["ocr/english"]).installed_packs_used;
        assert_eq!(used[0].id, "ocr/english");

        let installed = packs(&["ocr/rapid", "ocr/server"]);
        let prefs = PackPreferences {
            ocr: Some("ocr/server".into()),
            open_vocab: None,
        };
        let report = advise_query_with("text:\"a\"", &installed, &installed, &[], &prefs).unwrap();
        assert_eq!(report.installed_packs_used[0].id, "ocr/server");

        // Each pack alone would do, but together they would make `sky` ambiguous.
        for query in ["outdoors sky -monochrome", "sky outdoors"] {
            assert_eq!(missing(&advise(query, &core)), ["tags/wd14"], "{query}");
        }

        let available = starter::load_embedded_manifests();
        let pack = |term| pack_for_term(term, &available).map(|m| m.id.as_str());
        assert_eq!(pack("Person"), Some("yolo/coco"));
        assert_eq!(pack("unicorn"), None);
    }

    #[test]
    fn the_prefilter_keeps_every_image_that_the_query_could_match() {
        for (query, expected) in [
            ("(unicorn | cat) -dark", Some("-dark")),
            ("cat | unicorn", None),
            ("-(unicorn cat)", None),
            ("-(unicorn | cat)", Some("-cat")),
            ("(cat unicorn) | dog", Some("cat | dog")),
            ("-dancing:person unicorn", None),
            ("dancing:person{2,3} sharp", Some("person{2,} sharp")),
            ("dancing:person{0}", None),
            (
                "-blur doc_table~0.7 @top helmet",
                Some("-blur doc_table~0.7 @top"),
            ),
            ("person~0.755 near zebra_toy", Some("person~0.755")),
            ("cat{2} on unicorn", Some("cat{2,}")),
            ("cat{0} on unicorn", None),
            ("-(cat on unicorn) dog", Some("dog")),
            ("(cat | unicorn){2} dog", Some("dog")),
            ("(cat | dog){2} unicorn", Some("(cat | dog){2}")),
            ("red, unicorn, cup", Some("red, cup")),
            ("-(red cup) unicorn", Some("-(red cup)")),
            ("-(cat on sofa) unicorn", Some("-cat on sofa")),
            ("orange near forklift", Some("yolo:orange")),
            ("dancing:orange", Some("yolo:orange")),
            ("red orange near forklift", Some("red orange")),
            ("orange @top near forklift", Some("orange @top")),
            ("(cat | dog) unicorn -blur", Some("(cat | dog) -blur")),
            ("person @left unicorn", Some("person @left")),
            (
                r#"text:"a\"b"~0.9 @top unicorn"#,
                Some(r#"text:"a\"b"~0.9 @top"#),
            ),
            (r"text:/a\/b/ unicorn", Some(r"text:/a\/b/")),
            (r#"-(text:"x" on car) unicorn"#, Some(r#"-text:"x" on car"#)),
            // An adjective before an unknown object describes that object, not the whole image.
            ("red forklift", None),
            ("red, forklift", Some("red")),
            ("red~0.5 forklift", Some("red~0.5")),
            ("-red forklift", Some("-red")),
            ("-blur gray red forklift cat", Some("-blur cat")),
            ("red forklift on sofa", Some("sofa")),
            ("cat on red forklift", Some("cat")),
            ("(red forklift) @top dog", Some("dog")),
            ("-(red forklift) dog", Some("dog")),
            ("red yolo:forklift cat", Some("cat")),
            ("red dancing:person", Some("red person")),
            ("person~0.7 | red unicorn{2}", None),
            // An unknown word before an object may be an adjective, which allows more of the others.
            ("dancing cat", Some("cat")),
            ("dancing cat{0}", None),
            ("dancing, cat{0}", Some("cat{0}")),
            ("dancing cat{1,2}", Some("cat+")),
            ("dancing red cat{1}", Some("red cat+")),
            ("red dancing cat{1}", Some("cat+")),
            ("(dancing cat{1}) @top", Some("cat+ @top")),
            ("cat on dancing sofa{2}", Some("cat sofa{2,}")),
            ("dancing cat on sofa", Some("cat on sofa")),
            ("dancing cat on sofa{2}", Some("cat sofa{2,}")),
        ] {
            let report = advise(query, &STARTER_PACKS);
            assert_eq!(
                report.hybrid_prefilter_query.as_deref(),
                expected,
                "{query}"
            );
        }
    }

    /// A small generator with a fixed seed, so that a failure can be repeated.
    struct Dice(u64);

    impl Dice {
        fn roll(&mut self, sides: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 20) as usize % sides
        }

        fn pick<'t>(&mut self, texts: &[&'t str]) -> &'t str {
            texts[self.roll(texts.len())]
        }

        fn term(&mut self) -> String {
            let words = [
                "cat", "dog", "person", "red", "blue", "blur", "forklift", "unicorn", "dancing",
                "big",
            ];
            let prefix = self.pick(&[
                "", "", "", "", "", "dancing:", "red:", "dancing ", "big ", "red ",
            ]);
            let count = self.pick(&["", "", "", "", "{0}", "{1}", "{2}", "{1,2}", "{2,}", "?"]);
            let anchor = self.pick(&["", "", "", "", " @top", " @left"]);
            format!("{prefix}{}{count}{anchor}", self.pick(&words))
        }

        fn query(&mut self, depth: usize) -> String {
            let items: Vec<String> = (0..1 + self.roll(3))
                .map(|_| match self.roll(if depth == 0 { 8 } else { 12 }) {
                    0..=5 => self.term(),
                    6 => format!("-{}", self.term()),
                    7 => format!("{} near {}", self.term(), self.term()),
                    8 | 9 => format!("-({})", self.query(depth - 1)),
                    10 => format!("({})", self.query(depth - 1)),
                    _ => {
                        let suffix = self.pick(&["{2}", "{1,}", " @top"]);
                        format!("({}){suffix}", self.query(depth - 1))
                    }
                })
                .collect();
            let separator = self.pick(&[" ", " ", " ", ", ", " | "]);
            items.join(separator)
        }

        fn objects(&mut self, labels: &[&str]) -> Vec<picgrep_core::Detection> {
            (0..self.roll(5))
                .map(|_| {
                    let (x, y) = (self.roll(7) as f32 / 10.0, self.roll(7) as f32 / 10.0);
                    let attrs = ["red", "blue", "dancing", "big"];
                    picgrep_core::Detection {
                        label: self.pick(labels).into(),
                        bbox: picgrep_core::BoundingBox::new(x, y, x + 0.3, y + 0.3),
                        conf: 0.9,
                        attrs: attrs
                            .iter()
                            .filter(|_| self.roll(2) == 0)
                            .map(|attr| attr.to_string())
                            .collect(),
                    }
                })
                .collect()
        }

        fn tags(&mut self, tags: &[&str]) -> Vec<picgrep_core::SceneTag> {
            tags.iter()
                .filter(|_| self.roll(2) == 0)
                .map(|tag| picgrep_core::SceneTag {
                    tag: tag.to_string(),
                    conf: 0.9,
                })
                .collect()
        }
    }

    /// Lets new packs know the words that the catalog lacks, and compares both queries on invented images.
    #[test]
    fn no_prefilter_rejects_an_image_that_a_complete_set_of_packs_would_accept() {
        use picgrep_core::InferenceOutput;
        let new_pack = |id: &str, role: &str, runner: &str, words: &[&str]| -> Manifest {
            let list = if role == "detector" {
                "classes"
            } else {
                "tags"
            };
            serde_json::from_value(serde_json::json!({
                "id": id, "version": "1.0.0", "license": "MIT", "role": role, "cost": "medium",
                "runner": runner, "default_conf": 0.5, list: words,
            }))
            .unwrap()
        };
        let things = ["forklift", "unicorn"];
        let moods = ["dancing", "big"];
        let all = ["forklift", "unicorn", "dancing", "big"];
        let futures = [
            vec![
                new_pack("new/things", "detector", "onnx-yolo", &things),
                new_pack("new/moods", "enricher", "onnx-enricher", &moods),
            ],
            vec![new_pack("new/things", "detector", "onnx-yolo", &all)],
            vec![
                new_pack("new/things", "detector", "onnx-yolo", &things),
                new_pack("new/moods", "classifier", "onnx-classifier", &moods),
            ],
        ];
        let installed = packs(&STARTER_PACKS);
        let mut dice = Dice(0x9E37_79B9_7F4A_7C15);
        let (mut compared, mut accepted) = (0, 0);
        for _ in 0..3000 {
            let query = dice.query(2);
            let Ok(report) = advise_query(&query, &installed, &installed, &[]) else {
                continue;
            };
            let Some(prefilter) = &report.hybrid_prefilter_query else {
                continue;
            };
            let filter = picgrep_dsl::compile_query(prefilter, &installed).unwrap();
            for future in &futures {
                let complete = [&installed[..], &future[..]].concat();
                let Ok(full) = picgrep_dsl::compile_query(&query, &complete) else {
                    continue;
                };
                compared += 1;
                for _ in 0..30 {
                    let mut image = picgrep_dsl::EvalContext::new();
                    for pack in &complete {
                        let mut output = InferenceOutput::default();
                        match pack.id.as_str() {
                            "yolo/coco" => {
                                output.detections = dice.objects(&["cat", "dog", "person"])
                            }
                            "new/things" => {
                                let classes: Vec<&str> =
                                    pack.classes.iter().map(String::as_str).collect();
                                output.detections = dice.objects(&classes);
                            }
                            "core/color" => output.scene_tags = dice.tags(&["red", "blue"]),
                            "core/quality" => output.scene_tags = dice.tags(&["blur"]),
                            "new/moods" => output.scene_tags = dice.tags(&moods),
                            _ => {}
                        }
                        image.insert(pack.id.clone(), output);
                    }
                    if picgrep_dsl::evaluate(&full.expr, &image).0 {
                        accepted += 1;
                        assert!(
                            picgrep_dsl::evaluate(&filter.expr, &image).0,
                            "`{prefilter}` rejects an image that `{query}` accepts: {image:?}"
                        );
                    }
                }
            }
        }
        assert!(compared > 500 && accepted > 2000, "{compared} {accepted}");
    }

    #[test]
    fn a_printed_command_survives_the_shell() {
        let report = advise(r#"text:"it's" unicorn"#, &STARTER_PACKS);
        let quoted = if cfg!(windows) {
            "'text:/it''s/'"
        } else {
            r#"'text:"it'\''s"'"#
        };
        let printed = report.format_human();
        assert!(printed.contains(quoted), "{printed}");
        assert_eq!(
            report.hybrid_prefilter_query.as_deref(),
            Some(r#"text:"it's""#)
        );
        let clip = [&STARTER_PACKS[..], &["clip/open"]].concat();
        let printed = advise(r#"clip:"a dog", forklift near sofa"#, &clip).format_human();
        assert_eq!(
            printed.contains("(for Windows PowerShell 5.1;"),
            cfg!(windows),
            "{printed}"
        );
    }

    #[test]
    fn a_query_is_quoted_for_every_powershell_where_possible() {
        for (query, expected) in [
            (r#"text:"Exit sign" sofa"#, "'text:/Exit sign/ sofa'"),
            ("-blur cat", "'-blur cat'"),
            ("text:\"it’s\"", "'text:/it’’s/'"),
            ("clip:\"‘a’ ‚b‛\"", "'clip:\\\"‘‘a’’ ‚‚b‛‛\\\"'"),
            (r#"clip:"a dog""#, r#"'clip:\"a dog\"'"#),
            (r#"clip:"a \"b\"""#, r#"'clip:\"a \\\"b\\\"\"'"#),
        ] {
            assert_eq!(powershell_quote(query), expected);
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_powershell_passes_a_quoted_query_on() {
        // A second PowerShell, started as a program like picgrep, prints the arguments that it receives.
        let queries = [
            r#"text:"Exit sign" sofa"#,
            r#"clip:"a dog" -text:"it's""#,
            r#"text:"it’s" clip:"‘a’ ‚b‛""#,
        ];
        for query in queries {
            // As numbers, because the code page of the console does not have every character.
            let echo = "foreach ($a in $args) { ($a.ToCharArray() | % { [int]$_ }) -join ' ' }";
            let dir = tempfile::tempdir().unwrap();
            let script = dir.path().join("echo.ps1");
            std::fs::write(&script, echo).unwrap();
            let command = format!(
                "& powershell.exe -NoProfile -ExecutionPolicy Bypass -File '{}' {}",
                script.display(),
                shell_quote(query)
            );
            let output = std::process::Command::new("powershell.exe")
                .args(["-NoProfile", "-NonInteractive", "-Command", &command])
                .output()
                .unwrap();
            let received = String::from_utf8_lossy(&output.stdout);
            let sent = text_literals_to_regex(query);
            let sent: Vec<String> = sent.encode_utf16().map(|c| c.to_string()).collect();
            assert_eq!(received.trim(), sent.join(" "), "{query}");
        }
    }

    #[test]
    fn several_install_commands_are_printed_one_per_line() {
        let report = advise("hands_up road", &STARTER_PACKS);
        let printed = report.format_human();
        assert!(report.missing_packs_to_install.len() > 1, "{printed}");
        assert!(!printed.contains("&&"), "{printed}");
        for pack in &report.missing_packs_to_install {
            let line = format!("  $ picgrep install {}\n", pack.id);
            assert!(printed.contains(&line), "{printed}");
        }
        // Scripts read the JSON, which stays as it was.
        let json = report.recommended_install_commands;
        assert!(json.iter().any(|cmd| cmd.contains(" && ")), "{json:?}");
    }

    #[test]
    fn a_word_is_listed_under_the_pack_that_answers_it_after_the_installation() {
        let report = advise("oven orange{1}", &["core/quality", "core/color"]);
        assert_eq!(missing(&report), ["yolo/coco"]);
        assert!(report.installed_packs_used.is_empty(), "{report:?}");
        assert_eq!(report.readiness, PlanReadiness::InstallRequired);
        let terms = &report.missing_packs_to_install[0].matched_terms;
        assert_eq!(terms, &["orange", "oven"]);
        let is_new = |c: &ClauseAnalysis| c.coverage == ClauseCoverage::AvailableInRegistry;
        assert!(report.clauses.iter().all(is_new), "{report:?}");
    }

    #[test]
    fn a_plan_describes_the_query_as_the_packs_to_install_read_it() {
        // `orange` is an object only for yolo/coco, which this plan does not install.
        let before = ["core/quality", "core/color"];
        let report = advise("orange road", &before);
        assert_eq!(missing(&report), ["seg/segformer"]);
        let after = advise("orange road", &[&before[..], &["seg/segformer"]].concat());
        let meaning = |report: &QueryPlanReport| {
            let packs = report.installed_packs_used.iter();
            let packs = packs.chain(&report.missing_packs_to_install);
            let terms = packs.map(|p| (p.id.clone(), p.matched_terms.clone()));
            terms.collect::<BTreeMap<_, _>>()
        };
        assert_eq!(meaning(&report), meaning(&after));
        assert_eq!(meaning(&report)["core/color"], ["orange (attr on road)"]);
    }

    #[test]
    fn a_bundle_with_a_pack_outside_the_catalog_is_not_recommended() {
        let bundles = starter::load_embedded_bundles();
        let mut available = starter::load_embedded_manifests();
        let commands = |available: &[Manifest]| {
            let report = advise_query("nsfw ai_generated", &[], available, &bundles).unwrap();
            report.recommended_install_commands.join("\n")
        };
        assert!(commands(&available).contains("@bundle/moderation"));
        available.retain(Manifest::is_commercial_friendly);
        assert!(!commands(&available).contains("@bundle/"));
    }

    #[test]
    fn recommendations_for_boxes_name_no_pack_without_boxes() {
        for query in ["forklift on sofa", "forklift @top", "forklift{3}"] {
            let report = advise(query, &STARTER_PACKS);
            let advice = &report.vlm_requirements[0].recommendation;
            assert!(
                !advice.contains("DINO") && !advice.contains("clip"),
                "{advice}"
            );
        }
    }

    #[test]
    fn plan_flags_collisions_and_invalid_spatial_roles() {
        let available = starter::load_embedded_manifests();
        let bundles = starter::load_embedded_bundles();

        let col = advise_query("orange", &available, &available, &bundles).unwrap();
        assert_eq!(col.readiness, PlanReadiness::NeedsQueryFix);
        assert!(col.warnings.iter().any(|w| w.contains("collides")));

        let bad_spatial = advise_query("blur on sofa", &available, &available, &bundles).unwrap();
        assert_eq!(bad_spatial.readiness, PlanReadiness::NeedsQueryFix);
        assert!(bad_spatial
            .warnings
            .iter()
            .any(|w| w.contains("whole-image tags")));
    }
}
