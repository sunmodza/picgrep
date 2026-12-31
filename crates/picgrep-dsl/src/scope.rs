use std::collections::{BTreeMap, BTreeSet};

use picgrep_core::{CostTier, FrameAnchor, Manifest, Role, SpatialRelation};
use serde::{Deserialize, Serialize};

use crate::ast::{AndSeparator, Expr, OcrExpr, OcrPattern, Quantifier, SpatialOperand, TermExpr};
use crate::error::{Diagnostic, DslError, Span};

/// Non-fatal informational notice produced during static scope checking (e.g., alias expansion or open-vocab fallback).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeNote {
    pub message: String,
    pub span: Span,
}

/// Package inference requirement extracted by static scope checking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackageRequirement {
    pub package_id: String,
    pub package_version: String,
    pub role: Role,
    pub cost: CostTier,
    /// Estimated latency per image in milliseconds from manifest (overridable by adaptive cache timings).
    pub est_ms: f32,
    /// Cache/inference confidence floor (low enough that raising/lowering query thresholds `~0.8 -> ~0.6` hits cache).
    pub conf_floor: f32,
    /// Prompts needed when `role == Role::OpenVocab`.
    pub open_vocab_prompts: Vec<String>,
    /// Target detector package IDs when `role == Role::Enricher` is used for object attributes.
    pub enrich_targets: Vec<String>,
}

/// Resolved object/tag/attribute term bound to concrete installed package(s).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedTerm {
    pub raw_name: String,
    pub canonical_name: String,
    pub package_id: String,
    pub role: Role,
    pub conf_threshold: f32,
    pub quantifier: Quantifier,
    pub anchors: Vec<FrameAnchor>,
    /// Attribute requirements (e.g., `red` from `core/color` attached to `cup`).
    pub attrs: Vec<ResolvedAttr>,
    pub span: Span,
}

/// Resolved attribute attached to a detector term (`red mug`, `smiling:person`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedAttr {
    pub raw_name: String,
    pub canonical_name: String,
    pub package_id: String,
    pub conf_threshold: f32,
}

/// Resolved OCR predicate bound to an installed OCR package.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedOcr {
    pub pattern: OcrPattern,
    pub package_id: String,
    pub conf_threshold: f32,
    pub quantifier: Quantifier,
    pub anchors: Vec<FrameAnchor>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ResolvedSpatialOperand {
    Term(ResolvedTerm),
    Ocr(ResolvedOcr),
}

impl ResolvedSpatialOperand {
    pub fn package_id(&self) -> &str {
        match self {
            Self::Term(t) => &t.package_id,
            Self::Ocr(o) => &o.package_id,
        }
    }

    pub fn quantifier(&self) -> Quantifier {
        match self {
            Self::Term(t) => t.quantifier,
            Self::Ocr(o) => o.quantifier,
        }
    }
}

/// Fully type-checked and manifest-bound query AST ready for planning and evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ResolvedExpr {
    Or {
        branches: Vec<ResolvedExpr>,
    },
    And {
        items: Vec<ResolvedExpr>,
    },
    Not {
        inner: Box<ResolvedExpr>,
    },
    Spatial {
        lhs: ResolvedSpatialOperand,
        relation: SpatialRelation,
        rhs: ResolvedSpatialOperand,
    },
    Term(ResolvedTerm),
    Ocr(ResolvedOcr),
    Group {
        inner: Box<ResolvedExpr>,
        quantifier: Option<Quantifier>,
        anchors: Vec<FrameAnchor>,
    },
}

/// Output of static scope checking against installed manifests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedQuery {
    pub source: String,
    pub expr: ResolvedExpr,
    /// Required packages sorted strictly from cheapest (`VeryLow`) to most expensive (`High`).
    pub requirements: Vec<PackageRequirement>,
    pub notes: Vec<ScopeNote>,
}

/// Checks and resolves an AST against installed model manifests (FR-3.3 & FR-3.4).
pub fn check_scope(
    source: &str,
    expr: &Expr,
    manifests: &[Manifest],
) -> Result<ResolvedQuery, DslError> {
    let mut checker = ScopeChecker {
        manifests,
        diagnostics: Vec::new(),
        notes: Vec::new(),
        req_map: BTreeMap::new(),
    };

    let normalized = checker.fold_whitespace_attributes(expr);
    let resolved = checker.resolve_expr(&normalized);

    if !checker.diagnostics.is_empty() {
        return Err(DslError::multiple(source, checker.diagnostics));
    }

    let mut requirements: Vec<PackageRequirement> = checker.req_map.into_values().collect();
    requirements.sort_by(|a, b| {
        a.cost
            .cmp(&b.cost)
            .then_with(|| a.est_ms.total_cmp(&b.est_ms))
            .then_with(|| a.package_id.cmp(&b.package_id))
    });

    Ok(ResolvedQuery {
        source: source.to_string(),
        expr: resolved.expect("no diagnostics implies resolved expression"),
        requirements,
        notes: checker.notes,
    })
}

struct ScopeChecker<'a> {
    manifests: &'a [Manifest],
    diagnostics: Vec<Diagnostic>,
    notes: Vec<ScopeNote>,
    req_map: BTreeMap<String, PackageRequirement>,
}

impl<'a> ScopeChecker<'a> {
    /// Folds bare enricher adjectives followed by whitespace + detector noun (e.g. `red mug` or `red mug left-of laptop`).
    fn fold_whitespace_attributes(&self, expr: &Expr) -> Expr {
        match expr {
            Expr::And {
                items,
                separators,
                span,
            } => {
                let folded_children: Vec<Expr> = items
                    .iter()
                    .map(|e| self.fold_whitespace_attributes(e))
                    .collect();
                let mut out_items = Vec::new();
                let mut out_seps = Vec::new();
                let mut i = 0;

                while i < folded_children.len() {
                    if i + 1 < folded_children.len()
                        && separators.get(i) == Some(&AndSeparator::Whitespace)
                        && self.is_bare_enricher_term(&folded_children[i])
                    {
                        if let Expr::Term(attr_term) = &folded_children[i] {
                            match &folded_children[i + 1] {
                                Expr::Term(target) if self.looks_like_detector_term(target) => {
                                    let mut merged = target.clone();
                                    merged.attrs.insert(0, attr_term.name.clone());
                                    merged.span = attr_term.span.merge(merged.span);
                                    out_items.push(Expr::Term(merged));
                                    if i + 1 < separators.len() {
                                        out_seps.push(separators[i + 1]);
                                    }
                                    i += 2;
                                    continue;
                                }
                                Expr::Spatial {
                                    lhs: SpatialOperand::Term(target),
                                    relation,
                                    rhs,
                                    span: sp_span,
                                } if self.looks_like_detector_term(target) => {
                                    let mut merged = target.clone();
                                    merged.attrs.insert(0, attr_term.name.clone());
                                    merged.span = attr_term.span.merge(merged.span);
                                    out_items.push(Expr::Spatial {
                                        lhs: SpatialOperand::Term(merged),
                                        relation: *relation,
                                        rhs: rhs.clone(),
                                        span: attr_term.span.merge(*sp_span),
                                    });
                                    if i + 1 < separators.len() {
                                        out_seps.push(separators[i + 1]);
                                    }
                                    i += 2;
                                    continue;
                                }
                                _ => {}
                            }
                        }
                    }

                    out_items.push(folded_children[i].clone());
                    if i < separators.len() {
                        out_seps.push(separators[i]);
                    }
                    i += 1;
                }

                if out_items.len() == 1 {
                    out_items.pop().unwrap()
                } else {
                    // Ensure separators length matches items.len() - 1
                    out_seps.truncate(out_items.len().saturating_sub(1));
                    Expr::And {
                        items: out_items,
                        separators: out_seps,
                        span: *span,
                    }
                }
            }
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
            other => other.clone(),
        }
    }

    fn is_bare_enricher_term(&self, expr: &Expr) -> bool {
        let Expr::Term(t) = expr else {
            return false;
        };
        if t.prefix.is_some()
            || !t.attrs.is_empty()
            || t.confidence.is_some()
            || t.quantifier.is_some()
            || !t.anchors.is_empty()
        {
            return false;
        }
        let has_enricher = self
            .manifests
            .iter()
            .any(|m| m.role == Role::Enricher && m.supports_term(&t.name));
        let has_detector = self
            .manifests
            .iter()
            .any(|m| m.role == Role::Detector && m.supports_term(&t.name));
        has_enricher && !has_detector
    }

    fn looks_like_detector_term(&self, term: &TermExpr) -> bool {
        self.manifests.iter().any(|m| {
            m.role == Role::Detector
                && m.supports_term(&term.name)
                && term
                    .prefix
                    .as_deref()
                    .map(|p| m.namespace() == p || m.id == p)
                    .unwrap_or(true)
        })
    }

    fn register_requirement(
        &mut self,
        manifest: &Manifest,
        conf: f32,
        open_vocab_prompt: Option<&str>,
        enrich_target: Option<&str>,
    ) {
        let floor = manifest.effective_cache_floor(conf);
        let entry = self
            .req_map
            .entry(manifest.id.clone())
            .or_insert_with(|| PackageRequirement {
                package_id: manifest.id.clone(),
                package_version: manifest.version.clone(),
                role: manifest.role,
                cost: manifest.cost,
                est_ms: manifest.default_est_ms(),
                conf_floor: floor,
                open_vocab_prompts: Vec::new(),
                enrich_targets: Vec::new(),
            });
        if floor < entry.conf_floor {
            entry.conf_floor = floor;
        }
        if let Some(prompt) = open_vocab_prompt {
            if !entry.open_vocab_prompts.iter().any(|p| p == prompt) {
                entry.open_vocab_prompts.push(prompt.to_string());
            }
        }
        if let Some(target) = enrich_target {
            if !entry.enrich_targets.iter().any(|t| t == target) {
                entry.enrich_targets.push(target.to_string());
            }
        }
    }

    fn resolve_expr(&mut self, expr: &Expr) -> Option<ResolvedExpr> {
        match expr {
            Expr::Or { branches, .. } => {
                let mut out = Vec::new();
                for b in branches {
                    if let Some(rb) = self.resolve_expr(b) {
                        out.push(rb);
                    }
                }
                Some(ResolvedExpr::Or { branches: out })
            }
            Expr::And { items, .. } => {
                let mut out = Vec::new();
                for item in items {
                    if let Some(ri) = self.resolve_expr(item) {
                        out.push(ri);
                    }
                }
                Some(ResolvedExpr::And { items: out })
            }
            Expr::Not { inner, .. } => {
                let inner = self.resolve_expr(inner)?;
                Some(ResolvedExpr::Not {
                    inner: Box::new(inner),
                })
            }
            Expr::Group {
                inner,
                quantifier,
                anchors,
                ..
            } => {
                let inner = self.resolve_expr(inner)?;
                Some(ResolvedExpr::Group {
                    inner: Box::new(inner),
                    quantifier: *quantifier,
                    anchors: anchors.clone(),
                })
            }
            Expr::Term(t) => self.resolve_term(t, false).map(ResolvedExpr::Term),
            Expr::Ocr(o) => self.resolve_ocr(o).map(ResolvedExpr::Ocr),
            Expr::Spatial {
                lhs, relation, rhs, ..
            } => {
                let r_lhs = self.resolve_spatial_operand(lhs, *relation);
                let r_rhs = self.resolve_spatial_operand(rhs, *relation);
                match (r_lhs, r_rhs) {
                    (Some(l), Some(r)) => Some(ResolvedExpr::Spatial {
                        lhs: l,
                        relation: *relation,
                        rhs: r,
                    }),
                    _ => None,
                }
            }
        }
    }

    fn resolve_spatial_operand(
        &mut self,
        op: &SpatialOperand,
        relation: SpatialRelation,
    ) -> Option<ResolvedSpatialOperand> {
        match op {
            SpatialOperand::Term(t) => {
                let rt = self.resolve_term(t, true)?;
                if !rt.role.supports_spatial() {
                    self.diagnostics.push(
                        Diagnostic::new(
                            "E101",
                            format!(
                                "{} `{}` cannot be used with spatial relation `{}`",
                                rt.role, rt.raw_name, relation
                            ),
                            t.span,
                            format!(
                                "`{}` comes from `{}` (role: {}) which produces no bounding boxes",
                                rt.canonical_name, rt.package_id, rt.role
                            ),
                        )
                        .with_help(format!(
                            "combine image-level tags with AND instead of `{relation}`, e.g. `{} sofa`",
                            rt.raw_name
                        )),
                    );
                    return None;
                }
                Some(ResolvedSpatialOperand::Term(rt))
            }
            SpatialOperand::Ocr(o) => self.resolve_ocr(o).map(ResolvedSpatialOperand::Ocr),
        }
    }

    fn resolve_ocr(&mut self, ocr: &OcrExpr) -> Option<ResolvedOcr> {
        let ocr_pkgs: Vec<&Manifest> = self
            .manifests
            .iter()
            .filter(|m| m.role == Role::Ocr)
            .collect();
        if ocr_pkgs.is_empty() {
            self.diagnostics.push(
                Diagnostic::new(
                    "E102",
                    "`text:` query requires an OCR package, but none is installed",
                    ocr.span,
                    "no installed package has role `ocr`",
                )
                .with_help("install an OCR package first: `picgrep install ocr/rapid`"),
            );
            return None;
        }
        let pkg = ocr_pkgs[0];
        let conf = ocr.confidence.unwrap_or(pkg.default_conf);
        self.register_requirement(pkg, conf, None, None);

        Some(ResolvedOcr {
            pattern: ocr.pattern.clone(),
            package_id: pkg.id.clone(),
            conf_threshold: conf,
            quantifier: ocr.quantifier.unwrap_or_default(),
            anchors: ocr.anchors.clone(),
            span: ocr.span,
        })
    }

    fn resolve_term(&mut self, term: &TermExpr, in_spatial: bool) -> Option<ResolvedTerm> {
        // Handle `prefix:name`: determine if prefix is a package namespace OR an attribute qualifier (`smiling:person`).
        let mut explicit_namespace: Option<&str> = None;
        let mut all_attrs: Vec<String> = term.attrs.clone();

        if let Some(prefix) = &term.prefix {
            let matches_namespace = self
                .manifests
                .iter()
                .any(|m| m.namespace() == prefix || m.id == *prefix)
                || (prefix == "semantic"
                    && self.manifests.iter().any(|m| m.role == Role::OpenVocab));
            if matches_namespace {
                explicit_namespace = Some(prefix.as_str());
            } else if prefix == "clip" || prefix == "semantic" {
                self.diagnostics.push(
                    Diagnostic::new(
                        "E105",
                        format!("open-vocabulary query `{prefix}:\"{}\"` requires `clip/open`, which is not installed", term.name),
                        term.span,
                        "no installed package has role `open_vocab`",
                    )
                    .with_help("install CLIP open-vocabulary support: `picgrep install clip/open`"),
                );
                return None;
            } else {
                // Check if prefix is an enricher/attribute tag (e.g. `smiling:person` or `red:mug`).
                let matches_attr = self.manifests.iter().any(|m| {
                    matches!(m.role, Role::Enricher | Role::Classifier) && m.supports_term(prefix)
                });
                if matches_attr {
                    all_attrs.insert(0, prefix.clone());
                } else {
                    self.diagnostics.push(
                        Diagnostic::new(
                            "E103",
                            format!("unknown namespace or attribute `{prefix}`"),
                            term.span,
                            format!("no installed package has namespace `{prefix}` and no enricher provides attribute `{prefix}`"),
                        )
                        .with_help("run `picgrep models` or `picgrep vocab` to inspect installed namespaces and attributes"),
                    );
                    return None;
                }
            }
        }

        // Find candidate manifests matching `term.name` (directly or via alias).
        let mut candidates: Vec<&Manifest> = self
            .manifests
            .iter()
            .filter(|m| {
                explicit_namespace
                    .map(|ns| m.namespace() == ns || m.id == ns)
                    .unwrap_or(true)
            })
            .filter(|m| m.supports_term(&term.name))
            .collect();

        // Packs that share a namespace and role (e.g. `yolo/coco` + `yolo/coco-nano` after installing
        // `@bundle/starter` and `@bundle/lite`) cannot be told apart by a `namespace:term` prefix, so use one of them.
        if candidates.len() > 1 {
            let kept = one_pack_per_namespace(&candidates);
            if let [chosen] = kept.as_slice() {
                let variants: Vec<String> =
                    candidates.iter().map(|m| format!("`{}`", m.id)).collect();
                self.notes.push(ScopeNote {
                    message: format!(
                        "term `{}` is provided by {}; using `{}`",
                        term.name,
                        variants.join(", "),
                        chosen.id
                    ),
                    span: term.span,
                });
            }
            candidates = kept;
        }

        // If a term is used in a spatial context or has attributes/anchors and BOTH a detector and an enricher/classifier declare it
        // (e.g., `orange` is both a fruit in `yolo/coco` and a color in `core/color`!), prefer the detector!
        if candidates.len() > 1
            && (in_spatial
                || !term.anchors.is_empty()
                || !all_attrs.is_empty()
                || term.quantifier.is_some())
        {
            let detectors: Vec<&Manifest> = candidates
                .iter()
                .copied()
                .filter(|m| m.role == Role::Detector)
                .collect();
            if detectors.len() == 1 {
                candidates = detectors;
            }
        }

        if candidates.len() > 1 {
            let pkg_list = candidates
                .iter()
                .map(|m| format!("`{}`", m.id))
                .collect::<Vec<_>>()
                .join(", ");
            let suggestions = candidates
                .iter()
                .map(|m| format!("`{}:{}`", m.namespace(), term.name))
                .collect::<Vec<_>>()
                .join(" or ");
            self.diagnostics.push(
                Diagnostic::new(
                    "E104",
                    format!(
                        "ambiguous term `{}` found in multiple packages: {pkg_list}",
                        term.name
                    ),
                    term.span,
                    "multiple installed models provide this class/tag",
                )
                .with_help(format!("disambiguate with a namespace, e.g. {suggestions}")),
            );
            return None;
        }

        let (chosen_manifest, canonical_name, is_open_vocab_fallback) = if let Some(m) =
            candidates.first().copied()
        {
            let canonical = m.resolve_alias(&term.name).to_string();
            if canonical != term.name {
                self.notes.push(ScopeNote {
                    message: format!(
                        "resolved alias `{}` -> `{canonical}` via `{}`",
                        term.name, m.id
                    ),
                    span: term.span,
                });
            }
            (m, canonical, false)
        } else if let Some(ns) = explicit_namespace {
            if let Some(ov) = self
                .manifests
                .iter()
                .find(|m| m.role == Role::OpenVocab && (m.namespace() == ns || ns == "semantic"))
            {
                (ov, term.name.clone(), true)
            } else {
                self.diagnostics.push(
                    Diagnostic::new(
                        "E105",
                        format!("package namespace `{ns}` does not declare `{}`", term.name),
                        term.span,
                        "class/tag not found in specified namespace",
                    )
                    .with_help(format!(
                        "run `picgrep vocab` to inspect terms provided by `{ns}`"
                    )),
                );
                return None;
            }
        } else {
            // Try fallback to an installed `open_vocab` package (e.g., `clip/open`).
            if let Some(ov) = self.manifests.iter().find(|m| m.role == Role::OpenVocab) {
                self.notes.push(ScopeNote {
                    message: format!(
                        "term `{}` not in fixed vocab; falling back to `{}` [open-vocab · slower]",
                        term.name, ov.id
                    ),
                    span: term.span,
                });
                (ov, term.name.clone(), true)
            } else {
                self.diagnostics.push(
                    Diagnostic::new(
                        "E105",
                        format!("unknown term `{}`: no installed model recognizes it", term.name),
                        term.span,
                        "not declared in any installed package manifest",
                    )
                    .with_help("run `picgrep vocab` to see available terms, or install `clip/open` for open-vocabulary matching"),
                );
                return None;
            }
        };

        // Non-spatial roles cannot take frame anchors (`@top`) or object-count quantifiers (`{2}`).
        if !chosen_manifest.role.supports_spatial() && !term.anchors.is_empty() {
            self.diagnostics.push(
                Diagnostic::new(
                    "E106",
                    format!(
                        "{} tag `{}` cannot use frame anchor `{}`",
                        chosen_manifest.role, term.name, term.anchors[0]
                    ),
                    term.span,
                    format!(
                        "`{}` from `{}` is an image-level tag with no bounding box",
                        canonical_name, chosen_manifest.id
                    ),
                )
                .with_help("remove the `@anchor` or use a detector class instead"),
            );
            return None;
        }

        // Resolve attached attributes (`red mug`, `smiling:person`).
        let mut resolved_attrs = Vec::new();
        let mut seen_attrs = BTreeSet::new();
        for attr in &all_attrs {
            let attr_manifest = self
                .manifests
                .iter()
                .find(|m| m.role == Role::Enricher && m.supports_term(attr))
                .or_else(|| {
                    self.manifests
                        .iter()
                        .find(|m| m.role == Role::Classifier && m.supports_term(attr))
                });
            let Some(am) = attr_manifest else {
                self.diagnostics.push(
                    Diagnostic::new(
                        "E107",
                        format!("unknown attribute `{attr}` on `{}`", term.name),
                        term.span,
                        "no installed enricher or classifier provides this attribute",
                    )
                    .with_help(
                        "install `core/color` or an enricher package that defines this attribute",
                    ),
                );
                return None;
            };
            let canonical_attr = am.resolve_alias(attr).to_string();
            if seen_attrs.insert(canonical_attr.clone()) {
                self.register_requirement(
                    am,
                    am.default_conf,
                    None,
                    Some(chosen_manifest.id.as_str()),
                );
                resolved_attrs.push(ResolvedAttr {
                    raw_name: attr.clone(),
                    canonical_name: canonical_attr,
                    package_id: am.id.clone(),
                    conf_threshold: am.default_conf,
                });
            }
        }

        let conf = term.confidence.unwrap_or(chosen_manifest.default_conf);
        self.register_requirement(
            chosen_manifest,
            conf,
            if is_open_vocab_fallback || chosen_manifest.role == Role::OpenVocab {
                Some(canonical_name.as_str())
            } else {
                None
            },
            None,
        );

        Some(ResolvedTerm {
            raw_name: term.name.clone(),
            canonical_name,
            package_id: chosen_manifest.id.clone(),
            role: chosen_manifest.role,
            conf_threshold: conf,
            quantifier: term.quantifier.unwrap_or_default(),
            anchors: term.anchors.clone(),
            attrs: resolved_attrs,
            span: term.span,
        })
    }
}

/// Keeps one candidate per namespace and role: the shortest package ID (`yolo/coco` before `yolo/coco-nano`),
/// then the cheapest, then the first alphabetically. This is the same default the query advisor picks.
fn one_pack_per_namespace<'m>(candidates: &[&'m Manifest]) -> Vec<&'m Manifest> {
    let rank = |m: &Manifest| (m.id.len(), m.cost, m.id.clone());
    let mut kept: Vec<&'m Manifest> = Vec::new();
    for &m in candidates {
        match kept
            .iter_mut()
            .find(|k| k.namespace() == m.namespace() && k.role == m.role)
        {
            Some(k) => {
                if rank(m) < rank(k) {
                    *k = m;
                }
            }
            None => kept.push(m),
        }
    }
    kept
}
