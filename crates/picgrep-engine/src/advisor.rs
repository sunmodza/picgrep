//! Feasibility, pack-requirement, and VLM/vLLM handoff planner (`picgrep plan "<query>"`).
//!
//! Unlike [`crate::planner::build_plan`], which requires every model to already be installed,
//! [`advise_query`] parses any Scene Query DSL expression and evaluates it against:
//! 1. Currently installed packages (`~/.picgrep/packages/`)
//! 2. Available packages & bundles in configured registries (starter + private)
//! 3. Uncovered semantic/open-world terms that require Open-Vocab (`clip/open`),
//!    a custom ONNX / Tier-2 grounding model, or a Vision-Language Model (**vLLM**).

use std::collections::{BTreeMap, BTreeSet};

use picgrep_core::{BundleManifest, CostTier, Manifest, Role};
use picgrep_dsl::{
    parse_query, AndSeparator, Expr, OcrExpr, OcrPattern, Quantifier, SpatialOperand, TermExpr,
};
use serde::{Deserialize, Serialize};

use crate::EngineError;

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
                for cmd in &self.recommended_install_commands {
                    out.push_str(&format!("  $ {cmd}\n"));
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
                out.push_str("\nRecommended Hybrid Workflow (picgrep Pre-Filter -> vLLM):\n");
                out.push_str(&format!(
                    "  1. Filter fast with picgrep:\n     $ picgrep -r --jsonl --contact-sheet candidates.jpg \"{prefilter}\" ./images\n"
                ));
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
                    "  No deterministic pre-filter terms in this query. Add cheap filters (e.g., `-blur`, `person`, `text:...`) or send directly to a vLLM Tier-2 plugin / OpenAI-compatible Vision endpoint.\n",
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
    let ast = parse_query(query)?;

    let installed_ids: BTreeSet<String> = installed.iter().map(|m| m.id.clone()).collect();
    let mut catalog: BTreeMap<String, Manifest> = BTreeMap::new();
    for m in available {
        catalog.insert(m.id.clone(), m.clone());
    }
    for m in installed {
        catalog.insert(m.id.clone(), m.clone());
    }
    let catalog_vec: Vec<Manifest> = catalog.values().cloned().collect();

    let mut advisor = AdvisorCtx {
        installed_ids: &installed_ids,
        catalog: &catalog_vec,
        pack_terms: BTreeMap::new(),
        vlm_reqs: BTreeMap::new(),
        clauses: Vec::new(),
        warnings: Vec::new(),
        notes: Vec::new(),
        deterministic_fragments: Vec::new(),
        has_query_fix_issue: false,
    };

    let normalized = advisor.fold_whitespace_attributes(&ast);
    advisor.visit_expr(&normalized, false);

    let mut installed_packs_used = Vec::new();
    let mut missing_packs_to_install = Vec::new();

    for (pkg_id, terms) in &advisor.pack_terms {
        if let Some(m) = catalog.get(pkg_id) {
            let is_inst = installed_ids.contains(pkg_id);
            let download_bytes = total_download_bytes(m);
            let summary = PackSummary {
                id: m.id.clone(),
                version: m.version.clone(),
                role: m.role,
                cost: m.cost,
                est_ms: m.default_est_ms(),
                license: m.license.clone(),
                commercial_friendly: m.is_commercial_friendly(),
                installed: is_inst,
                download_bytes,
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
        build_install_commands(&missing_packs_to_install, bundles, &installed_ids);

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

    let hybrid_prefilter_query =
        if !vlm_requirements.is_empty() && !advisor.deterministic_fragments.is_empty() {
            let mut dedup = Vec::new();
            for f in &advisor.deterministic_fragments {
                if !dedup.contains(f) {
                    dedup.push(f.clone());
                }
            }
            Some(dedup.join(" "))
        } else {
            None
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

fn manifest_resolve_term(m: &Manifest, lower: &str) -> Option<String> {
    if m.supports_term(lower) {
        Some(m.resolve_alias(lower).to_string())
    } else {
        None
    }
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
) -> Vec<String> {
    if missing.is_empty() {
        return Vec::new();
    }
    let missing_set: BTreeSet<String> = missing.iter().map(|p| p.id.clone()).collect();
    let mut cmds = Vec::new();

    let mut best_bundle: Option<&BundleManifest> = None;
    for b in bundles {
        let b_set: BTreeSet<String> = b.packages.iter().cloned().collect();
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

struct AnalyzeOutcome {
    full_deterministic: bool,
    prefilter_fragment: Option<String>,
}

struct AdvisorCtx<'a> {
    installed_ids: &'a BTreeSet<String>,
    catalog: &'a [Manifest],
    pack_terms: BTreeMap<String, BTreeSet<String>>,
    vlm_reqs: BTreeMap<String, VlmRequirement>,
    clauses: Vec<ClauseAnalysis>,
    warnings: Vec<String>,
    notes: Vec<String>,
    deterministic_fragments: Vec<String>,
    has_query_fix_issue: bool,
}

impl<'a> AdvisorCtx<'a> {
    fn is_known_namespace(&self, prefix: &str) -> bool {
        self.catalog.iter().any(|m| {
            m.namespace().eq_ignore_ascii_case(prefix) || m.id.eq_ignore_ascii_case(prefix)
        })
    }

    fn split_prefix_and_attrs(&self, term: &TermExpr) -> (Option<String>, Vec<String>) {
        let mut ns = None;
        let mut attrs = term.attrs.clone();
        if let Some(pref) = &term.prefix {
            if self.is_known_namespace(pref) {
                ns = Some(pref.clone());
            } else {
                attrs.insert(0, pref.clone());
            }
        }
        (ns, attrs)
    }

    fn is_pure_enricher_term(&self, term: &TermExpr) -> bool {
        if term.prefix.is_some()
            || !term.attrs.is_empty()
            || !term.anchors.is_empty()
            || term.quantifier.is_some()
        {
            return false;
        }
        let lower = term.name.to_ascii_lowercase();
        let has_enricher = self
            .catalog
            .iter()
            .any(|m| m.role == Role::Enricher && m.supports_term(&lower));
        let has_detector = self
            .catalog
            .iter()
            .any(|m| m.role == Role::Detector && m.supports_term(&lower));
        has_enricher && !has_detector
    }

    fn is_detector_target(&self, term: &TermExpr) -> bool {
        let lower = term.name.to_ascii_lowercase();
        let (ns, _) = self.split_prefix_and_attrs(term);
        self.catalog.iter().any(|m| {
            if let Some(ns) = &ns {
                if !m.namespace().eq_ignore_ascii_case(ns) && !m.id.eq_ignore_ascii_case(ns) {
                    return false;
                }
            }
            m.role == Role::Detector && m.supports_term(&lower)
        })
    }

    fn fold_whitespace_attributes(&self, expr: &Expr) -> Expr {
        match expr {
            Expr::Or { branches, span } => Expr::Or {
                branches: branches
                    .iter()
                    .map(|b| self.fold_whitespace_attributes(b))
                    .collect(),
                span: *span,
            },
            Expr::Not { inner, span } => Expr::Not {
                inner: Box::new(self.fold_whitespace_attributes(inner)),
                span: *span,
            },
            Expr::Group {
                inner,
                quantifier,
                anchors,
                span,
            } => Expr::Group {
                inner: Box::new(self.fold_whitespace_attributes(inner)),
                quantifier: *quantifier,
                anchors: anchors.clone(),
                span: *span,
            },
            Expr::And {
                items,
                separators,
                span,
            } => {
                let folded: Vec<Expr> = items
                    .iter()
                    .map(|i| self.fold_whitespace_attributes(i))
                    .collect();
                let mut new_items = Vec::new();
                let mut new_seps = Vec::new();
                let mut idx = 0usize;
                while idx < folded.len() {
                    if idx + 1 < folded.len()
                        && matches!(separators.get(idx), Some(AndSeparator::Whitespace))
                    {
                        if let Expr::Term(attr_term) = &folded[idx] {
                            if self.is_pure_enricher_term(attr_term) {
                                match &folded[idx + 1] {
                                    Expr::Term(target) if self.is_detector_target(target) => {
                                        let mut merged = target.clone();
                                        merged.attrs.insert(0, attr_term.name.clone());
                                        new_items.push(Expr::Term(merged));
                                        if let Some(sep) = separators.get(idx + 1) {
                                            new_seps.push(*sep);
                                        }
                                        idx += 2;
                                        continue;
                                    }
                                    Expr::Spatial {
                                        lhs: SpatialOperand::Term(target),
                                        relation,
                                        rhs,
                                        span: sp_span,
                                    } if self.is_detector_target(target) => {
                                        let mut merged = target.clone();
                                        merged.attrs.insert(0, attr_term.name.clone());
                                        new_items.push(Expr::Spatial {
                                            lhs: SpatialOperand::Term(merged),
                                            relation: *relation,
                                            rhs: rhs.clone(),
                                            span: *sp_span,
                                        });
                                        if let Some(sep) = separators.get(idx + 1) {
                                            new_seps.push(*sep);
                                        }
                                        idx += 2;
                                        continue;
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    new_items.push(folded[idx].clone());
                    if let Some(sep) = separators.get(idx) {
                        new_seps.push(*sep);
                    }
                    idx += 1;
                }
                if new_items.len() == 1 {
                    new_items.pop().unwrap()
                } else {
                    Expr::And {
                        items: new_items,
                        separators: new_seps,
                        span: *span,
                    }
                }
            }
            other => other.clone(),
        }
    }

    fn visit_expr(&mut self, expr: &Expr, negated: bool) {
        match expr {
            Expr::Or { branches, .. } => {
                for b in branches {
                    self.visit_expr(b, negated);
                }
            }
            Expr::And { items, .. } => {
                for it in items {
                    self.visit_expr(it, negated);
                }
            }
            Expr::Not { inner, .. } => {
                self.visit_expr(inner, !negated);
            }
            Expr::Group { inner, .. } => {
                self.visit_expr(inner, negated);
            }
            Expr::Term(term) => {
                self.analyze_term(term, false, negated);
            }
            Expr::Ocr(ocr) => {
                self.analyze_ocr(ocr, negated);
            }
            Expr::Spatial {
                lhs, relation, rhs, ..
            } => {
                let lhs_res = match lhs {
                    SpatialOperand::Term(t) => self.analyze_term(t, true, false),
                    SpatialOperand::Ocr(o) => self.analyze_ocr(o, false),
                };
                let rhs_res = match rhs {
                    SpatialOperand::Term(t) => self.analyze_term(t, true, false),
                    SpatialOperand::Ocr(o) => self.analyze_ocr(o, false),
                };
                if lhs_res.full_deterministic && rhs_res.full_deterministic {
                    let frag = format!(
                        "{} {} {}",
                        format_operand(lhs),
                        relation.as_str(),
                        format_operand(rhs)
                    );
                    let frag = if negated { format!("-({frag})") } else { frag };
                    self.deterministic_fragments.push(frag);
                } else if !negated {
                    if let Some(f) = lhs_res.prefilter_fragment {
                        self.deterministic_fragments.push(f);
                    }
                    if let Some(f) = rhs_res.prefilter_fragment {
                        self.deterministic_fragments.push(f);
                    }
                }
            }
        }
    }

    fn analyze_ocr(&mut self, ocr: &OcrExpr, negated: bool) -> AnalyzeOutcome {
        let expr_str = format_ocr(ocr);
        let matched = self
            .catalog
            .iter()
            .filter(|m| m.role == Role::Ocr)
            .min_by_key(|m| {
                (
                    !self.installed_ids.contains(&m.id),
                    m.cost,
                    (m.default_est_ms() * 10.0) as u32,
                    m.id.clone(),
                )
            });

        if let Some(m) = matched {
            let is_inst = self.installed_ids.contains(&m.id);
            self.pack_terms
                .entry(m.id.clone())
                .or_default()
                .insert(expr_str.clone());
            self.clauses.push(ClauseAnalysis {
                expression: expr_str.clone(),
                coverage: if is_inst {
                    ClauseCoverage::Installed
                } else {
                    ClauseCoverage::AvailableInRegistry
                },
                package_id: Some(m.id.clone()),
                canonical_term: None,
                role: Some(Role::Ocr),
                note: if is_inst {
                    format!("Handled by installed OCR pack `{}`", m.id)
                } else {
                    format!("Install `{}` to enable deterministic OCR matching", m.id)
                },
            });
            let frag = if negated {
                format!("-{expr_str}")
            } else {
                expr_str.clone()
            };
            self.deterministic_fragments.push(frag);
            AnalyzeOutcome {
                full_deterministic: true,
                prefilter_fragment: Some(expr_str),
            }
        } else {
            self.vlm_reqs.insert(
                expr_str.clone(),
                VlmRequirement {
                    term: expr_str.clone(),
                    needs_bounding_boxes: !ocr.anchors.is_empty(),
                    clip_fallback_possible: false,
                    reason: "No OCR package is available in configured registries.".into(),
                    recommendation:
                        "Install an OCR pack (e.g. `ocr/rapid`) or use a VLM/vLLM model with strong OCR (e.g. Qwen2.5-VL)."
                            .into(),
                },
            );
            self.clauses.push(ClauseAnalysis {
                expression: expr_str,
                coverage: ClauseCoverage::NeedsVlm,
                package_id: None,
                canonical_term: None,
                role: None,
                note: "No OCR pack in registry; requires OCR pack or VLM/vLLM.".into(),
            });
            AnalyzeOutcome {
                full_deterministic: false,
                prefilter_fragment: None,
            }
        }
    }

    fn analyze_term(&mut self, term: &TermExpr, in_spatial: bool, negated: bool) -> AnalyzeOutcome {
        let lower = term.name.to_ascii_lowercase();
        let expr_str = format_term(term);
        let (namespace, attrs) = self.split_prefix_and_attrs(term);

        let mut all_attrs_deterministic = true;
        for attr in &attrs {
            if !self.analyze_inline_attr(attr, &term.name) {
                all_attrs_deterministic = false;
            }
        }

        let mut candidates: Vec<(&Manifest, String)> = Vec::new();
        for m in self.catalog {
            if m.role == Role::OpenVocab {
                continue;
            }
            if let Some(ns) = &namespace {
                if !m.namespace().eq_ignore_ascii_case(ns) && !m.id.eq_ignore_ascii_case(ns) {
                    continue;
                }
            }
            if let Some(canon) = manifest_resolve_term(m, &lower) {
                candidates.push((m, canon));
            }
        }

        if in_spatial {
            let det_only: Vec<(&Manifest, String)> = candidates
                .iter()
                .filter(|(m, _)| m.role == Role::Detector)
                .cloned()
                .collect();
            if !det_only.is_empty() {
                candidates = det_only;
            } else if !candidates.is_empty() {
                let (m, _) = &candidates[0];
                let msg = format!(
                    "`{}` comes from `{}` (role `{}`), which produces whole-image tags rather than bounding boxes and cannot be used in a spatial relation.",
                    term.name, m.id, m.role
                );
                self.warnings.push(msg.clone());
                self.has_query_fix_issue = true;
                self.clauses.push(ClauseAnalysis {
                    expression: expr_str,
                    coverage: ClauseCoverage::NeedsQueryFix,
                    package_id: Some(m.id.clone()),
                    canonical_term: Some(candidates[0].1.clone()),
                    role: Some(m.role),
                    note: msg,
                });
                return AnalyzeOutcome {
                    full_deterministic: false,
                    prefilter_fragment: None,
                };
            }
        }

        if candidates.len() > 1 && namespace.is_none() {
            let installed_cands: Vec<(&Manifest, String)> = candidates
                .iter()
                .filter(|(m, _)| self.installed_ids.contains(&m.id))
                .cloned()
                .collect();
            // Deduplicate size variants within the same namespace (e.g., `yolo/coco` vs `yolo/coco-nano`),
            // preferring the canonical default (`yolo/coco`) or shortest/fastest pack per namespace.
            let mut by_ns: BTreeMap<String, (&Manifest, String)> = BTreeMap::new();
            let has_installed_cands = !installed_cands.is_empty();
            let pool = if !has_installed_cands {
                candidates.clone()
            } else {
                installed_cands
            };
            for (m, canon) in pool {
                let ns_key = m.namespace().to_ascii_lowercase();
                let prefer_new = match by_ns.get(&ns_key) {
                    None => true,
                    Some((cur, _)) => {
                        if m.id == "yolo/coco" {
                            true
                        } else if cur.id == "yolo/coco" {
                            false
                        } else {
                            m.id.len() < cur.id.len()
                        }
                    }
                };
                if prefer_new {
                    by_ns.insert(ns_key, (m, canon));
                }
            }
            let active: Vec<(&Manifest, String)> = by_ns.into_values().collect();

            if active.len() > 1 {
                if has_installed_cands {
                    let options: Vec<String> = active
                        .iter()
                        .map(|(m, _)| format!("`{}:{}` ({})", m.namespace(), term.name, m.id))
                        .collect();
                    let msg = format!(
                        "Term `{}` collides across multiple installed packs: {}. Prefix with a namespace to disambiguate.",
                        term.name,
                        options.join(" vs ")
                    );
                    self.warnings.push(msg.clone());
                    self.has_query_fix_issue = true;
                    self.clauses.push(ClauseAnalysis {
                        expression: expr_str,
                        coverage: ClauseCoverage::NeedsQueryFix,
                        package_id: None,
                        canonical_term: None,
                        role: None,
                        note: msg,
                    });
                    return AnalyzeOutcome {
                        full_deterministic: false,
                        prefilter_fragment: None,
                    };
                }
                // Multiple uninstalled registry packs can satisfy this term: recommend the best default
                // (prefer `yolo/coco`, then lowest cost, fastest estimated latency, shortest ID).
                let best = active
                    .into_iter()
                    .min_by_key(|(m, _)| {
                        (
                            m.id != "yolo/coco",
                            m.cost,
                            (m.default_est_ms() * 10.0) as u32,
                            m.id.len(),
                            m.id.clone(),
                        )
                    })
                    .unwrap();
                candidates = vec![best];
            } else {
                candidates = active;
            }
        }

        if let Some((m, canon)) = candidates.first() {
            if !canon.eq_ignore_ascii_case(&term.name) {
                self.notes.push(format!(
                    "Alias `{}` resolves to `{}` in `{}`.",
                    term.name, canon, m.id
                ));
            }
            let is_inst = self.installed_ids.contains(&m.id);
            self.pack_terms
                .entry(m.id.clone())
                .or_default()
                .insert(canon.clone());
            self.clauses.push(ClauseAnalysis {
                expression: expr_str,
                coverage: if is_inst {
                    ClauseCoverage::Installed
                } else {
                    ClauseCoverage::AvailableInRegistry
                },
                package_id: Some(m.id.clone()),
                canonical_term: Some(canon.clone()),
                role: Some(m.role),
                note: if is_inst {
                    format!("Handled by installed pack `{}` ({})", m.id, m.role)
                } else {
                    format!("Install `{}` ({}) for deterministic matching", m.id, m.role)
                },
            });
            let base_frag = if all_attrs_deterministic {
                format_term(term)
            } else {
                let mut clean = term.clone();
                clean.attrs.clear();
                if namespace.is_none() {
                    clean.prefix = None;
                }
                format_term(&clean)
            };
            if !in_spatial {
                let frag = if negated {
                    format!("-{base_frag}")
                } else {
                    base_frag.clone()
                };
                self.deterministic_fragments.push(frag);
            }
            return AnalyzeOutcome {
                full_deterministic: all_attrs_deterministic,
                prefilter_fragment: Some(base_frag),
            };
        }

        let needs_boxes = in_spatial
            || !term.anchors.is_empty()
            || matches!(term.quantifier, Some(q) if q != Quantifier::AT_LEAST_ONE);

        let has_clip_in_catalog = self.catalog.iter().any(|m| m.role == Role::OpenVocab);
        let (reason, recommendation) = if needs_boxes {
            (
                format!(
                    "`{}` is not in any installed/registry detector vocabulary, and requires bounding-box coordinates (for spatial relation, @anchor, or exact count).",
                    term.name
                ),
                "Use a Grounding VLM via vLLM (e.g. Qwen2.5-VL / Molmo), a Tier-2 Grounding DINO plugin, or train & export a custom ONNX detector (`manifest.yaml` + `.onnx`).".to_string(),
            )
        } else if has_clip_in_catalog {
            (
                format!(
                    "`{}` is not in any deterministic pack vocabulary (quality/color/COCO/OCR).",
                    term.name
                ),
                "For coarse whole-image concepts, `clip/open` can score it; for fine-grained semantics, actions, or reasoning, pass `picgrep` pre-filtered candidates to vLLM (e.g. Qwen2.5-VL-7B-Instruct or Gemma-3).".to_string(),
            )
        } else {
            (
                format!(
                    "`{}` is not covered by any installed or registry pack.",
                    term.name
                ),
                "Pre-filter candidates with deterministic `picgrep` terms first, then verify this concept via vLLM Vision API or a Tier-2 plugin.".to_string(),
            )
        };

        self.vlm_reqs.insert(
            expr_str.clone(),
            VlmRequirement {
                term: expr_str.clone(),
                needs_bounding_boxes: needs_boxes,
                clip_fallback_possible: !needs_boxes && has_clip_in_catalog,
                reason: reason.clone(),
                recommendation,
            },
        );
        self.clauses.push(ClauseAnalysis {
            expression: expr_str,
            coverage: ClauseCoverage::NeedsVlm,
            package_id: None,
            canonical_term: None,
            role: None,
            note: reason,
        });
        AnalyzeOutcome {
            full_deterministic: false,
            prefilter_fragment: None,
        }
    }

    fn analyze_inline_attr(&mut self, attr: &str, target_name: &str) -> bool {
        let lower = attr.to_ascii_lowercase();
        let matched = self
            .catalog
            .iter()
            .filter(|m| m.role == Role::Enricher && m.supports_term(&lower))
            .min_by_key(|m| {
                (
                    !self.installed_ids.contains(&m.id),
                    m.cost,
                    (m.default_est_ms() * 10.0) as u32,
                    m.id.clone(),
                )
            });

        if let Some(m) = matched {
            let canon = m.resolve_alias(&lower).to_string();
            let is_inst = self.installed_ids.contains(&m.id);
            self.pack_terms
                .entry(m.id.clone())
                .or_default()
                .insert(format!("{canon} (attr on {target_name})"));
            self.clauses.push(ClauseAnalysis {
                expression: format!("{attr}:{target_name}"),
                coverage: if is_inst {
                    ClauseCoverage::Installed
                } else {
                    ClauseCoverage::AvailableInRegistry
                },
                package_id: Some(m.id.clone()),
                canonical_term: Some(canon),
                role: Some(Role::Enricher),
                note: if is_inst {
                    format!(
                        "Crop attribute `{attr}` handled by installed enricher `{}`",
                        m.id
                    )
                } else {
                    format!(
                        "Install `{}` to evaluate `{attr}` on `{target_name}` crops",
                        m.id
                    )
                },
            });
            true
        } else {
            let key = format!("{attr}:{target_name}");
            let reason = format!(
                "Fine-grained object attribute `{attr}` on `{target_name}` has no deterministic crop enricher pack."
            );
            let recommendation = format!(
                "Use `picgrep` to locate `{target_name}` crops first, then ask vLLM (e.g. Qwen2.5-VL / Gemma-3) whether `{target_name}` has attribute `{attr}`."
            );
            self.vlm_reqs.insert(
                key.clone(),
                VlmRequirement {
                    term: key.clone(),
                    needs_bounding_boxes: false,
                    clip_fallback_possible: false,
                    reason: reason.clone(),
                    recommendation,
                },
            );
            self.clauses.push(ClauseAnalysis {
                expression: key,
                coverage: ClauseCoverage::NeedsVlm,
                package_id: None,
                canonical_term: None,
                role: None,
                note: reason,
            });
            false
        }
    }
}

fn format_operand(op: &SpatialOperand) -> String {
    match op {
        SpatialOperand::Term(t) => format_term(t),
        SpatialOperand::Ocr(o) => format_ocr(o),
    }
}

fn format_term(t: &TermExpr) -> String {
    let mut s = String::new();
    for attr in &t.attrs {
        s.push_str(attr);
        s.push(' ');
    }
    if let Some(pref) = &t.prefix {
        s.push_str(pref);
        s.push(':');
    }
    s.push_str(&t.name);
    if let Some(q) = t.quantifier {
        s.push_str(&q.to_string());
    }
    if let Some(c) = t.confidence {
        s.push_str(&format!("~{c:.2}"));
    }
    for a in &t.anchors {
        s.push(' ');
        s.push_str(a.as_str());
    }
    s
}

fn format_ocr(o: &OcrExpr) -> String {
    let mut s = match &o.pattern {
        OcrPattern::Literal(txt) => format!("text:\"{txt}\""),
        OcrPattern::Regex(pat) => format!("text:/{pat}/"),
    };
    if let Some(q) = o.quantifier {
        s.push_str(&q.to_string());
    }
    for a in &o.anchors {
        s.push(' ');
        s.push_str(a.as_str());
    }
    s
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
