use std::collections::{BTreeMap, BTreeSet};

use picgrep_core::{CostTier, FrameAnchor, Manifest, Role, SpatialRelation};
use serde::{Deserialize, Serialize};

use crate::ast::{AndSeparator, Expr, OcrExpr, OcrPattern, Quantifier, SpatialOperand, TermExpr};
use crate::error::{Diagnostic, DslError, Span};
use crate::normalize::{is_bare_adjective, leading_object, normalize_expr};
use crate::vocab::{
    accepts_namespace, choose_ocr_pack, choose_open_vocab_pack, enriches_crops, is_attribute_pack,
    known_spelling, narrow_candidates, PackChoice, PackPreferences, Prefix, Vocab,
};

/// Why a [`ScopeNote`] was produced. Callers use it to decide which notes to show in an ordinary run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScopeNoteKind {
    /// A name was resolved to the class or tag it stands for (`couch` -> `sofa`, `Cat` -> `cat`).
    Alias,
    /// Several installed packs fit, or the requested one is missing, and one was picked.
    PackChoice,
    /// A bare word is in no fixed vocabulary, so an open-vocabulary model scores it. A typo looks like this too.
    OpenVocabFallback,
    /// The query is valid but may not mean what it looks like (`-red car`).
    Hint,
}

impl ScopeNoteKind {
    /// Returns `true` for notes to show on every run. The others belong to `--explain`.
    pub fn always_shown(self) -> bool {
        self == Self::OpenVocabFallback
    }
}

/// Non-fatal informational notice produced during static scope checking (e.g., alias expansion or open-vocab fallback).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeNote {
    pub kind: ScopeNoteKind,
    /// The query term the note is about, as written, if there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub term: Option<String>,
    pub message: String,
    pub span: Span,
}

/// Package inference requirement extracted by static scope checking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackageRequirement {
    pub package_id: String,
    pub package_version: String,
    /// [`Manifest::cache_version`]: cached results and measured timings belong to exactly this model revision.
    #[serde(default, skip_serializing)]
    pub cache_version: String,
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
    /// The query sets the threshold (`clip:"a dog"~0.3`), so ranking must not lower it.
    #[serde(default)]
    pub explicit_confidence: bool,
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
    /// The pack adds attributes to each detected object, so its whole-image tags must not decide for the object.
    #[serde(default)]
    pub crop_enriched: bool,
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
    check_scope_with(source, expr, manifests, &PackPreferences::default())
}

/// [`check_scope`] with the user's preferred packs.
pub fn check_scope_with(
    source: &str,
    expr: &Expr,
    manifests: &[Manifest],
    prefs: &PackPreferences,
) -> Result<ResolvedQuery, DslError> {
    let mut checker = ScopeChecker {
        source,
        manifests,
        vocab: Vocab { manifests },
        prefs,
        diagnostics: Vec::new(),
        notes: Vec::new(),
        req_map: BTreeMap::new(),
        negated: None,
    };

    let normalized = normalize_expr(expr, manifests);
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
    source: &'a str,
    manifests: &'a [Manifest],
    vocab: Vocab<'a>,
    prefs: &'a PackPreferences,
    diagnostics: Vec<Diagnostic>,
    notes: Vec<ScopeNote>,
    req_map: BTreeMap<String, PackageRequirement>,
    /// The term or relation directly after a `-`, while it is being resolved. The minus binds to one term, so a
    /// suggestion of several words needs parentheses there.
    negated: Option<Span>,
}

/// Side of a spatial relation, used to word the help text.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Subject,
    Target,
}

impl<'a> ScopeChecker<'a> {
    /// Adds a note once, however often the query repeats the term.
    fn note(&mut self, kind: ScopeNoteKind, term: Option<&str>, span: Span, message: String) {
        if self
            .notes
            .iter()
            .any(|n| n.kind == kind && n.message == message)
        {
            return;
        }
        self.notes.push(ScopeNote {
            kind,
            term: term.map(str::to_string),
            message,
            span,
        });
    }

    /// The query text of `span`.
    fn text(&self, span: Span) -> &'a str {
        self.source.get(span.start..span.end).unwrap_or_default()
    }

    /// Words a suggested rewrite so that it keeps its meaning: after a minus, `-(blur sofa)` instead of `blur sofa`.
    fn suggest(&self, rewrite: String) -> String {
        if self.negated.is_some() {
            format!("`-({rewrite})`")
        } else {
            format!("`{rewrite}`")
        }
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
                cache_version: manifest.cache_version(),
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
            Expr::And {
                items, separators, ..
            } => {
                self.note_negated_adjectives(items, separators);
                let mut out = Vec::new();
                for item in items {
                    if let Some(ri) = self.resolve_expr(item) {
                        out.push(ri);
                    }
                }
                Some(ResolvedExpr::And { items: out })
            }
            Expr::Not { inner, .. } => {
                let outer = self.negated.replace(inner.span());
                let resolved = self.resolve_expr(inner);
                self.negated = outer;
                Some(ResolvedExpr::Not {
                    inner: Box::new(resolved?),
                })
            }
            Expr::Group {
                inner, quantifier, ..
            } => {
                let outer = self.negated.take();
                let resolved = self.resolve_expr(inner);
                self.negated = outer;
                Some(ResolvedExpr::Group {
                    inner: Box::new(resolved?),
                    quantifier: *quantifier,
                })
            }
            Expr::Term(t) => self.resolve_term(t, false).map(ResolvedExpr::Term),
            Expr::Ocr(o) => self.resolve_ocr(o).map(ResolvedExpr::Ocr),
            Expr::Spatial {
                lhs, relation, rhs, ..
            } => {
                let r_lhs = self.resolve_spatial_operand(lhs, *relation, Side::Subject);
                let r_rhs = self.resolve_spatial_operand(rhs, *relation, Side::Target);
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

    /// `-red car` negates only `red`, so it still requires a car. Say so, because `red car` is one phrase.
    fn note_negated_adjectives(&mut self, items: &[Expr], separators: &[AndSeparator]) {
        for (pair, separator) in items.windows(2).zip(separators) {
            let Expr::Not { inner, span } = &pair[0] else {
                continue;
            };
            let Expr::Term(adjective) = inner.as_ref() else {
                continue;
            };
            if *separator != AndSeparator::Whitespace || !is_bare_adjective(adjective, self.vocab) {
                continue;
            }
            if let Some(object) = leading_object(&pair[1], self.vocab) {
                let adj = &adjective.name;
                let rest = self.text(pair[1].span());
                let mut rewrite = format!("`-({adj} {rest})`");
                // `adj:` can only stand directly before a plain name.
                if object.attrs.is_empty() && object.prefix.is_none() {
                    rewrite.push_str(&format!(" or `-{adj}:{rest}`"));
                }
                let message = format!(
                    "`-{adj} {rest}` means the image is not {adj} and has `{rest}`; to exclude `{adj} {rest}` write {rewrite}"
                );
                self.note(ScopeNoteKind::Hint, Some(adj), *span, message);
            }
        }
    }

    fn resolve_spatial_operand(
        &mut self,
        op: &SpatialOperand,
        relation: SpatialRelation,
        side: Side,
    ) -> Option<ResolvedSpatialOperand> {
        match op {
            SpatialOperand::Term(t) => {
                let rt = self.resolve_term(t, true)?;
                if !rt.role.supports_spatial() {
                    let name = &rt.raw_name;
                    let help = match (rt.role, side) {
                        (Role::Enricher, Side::Subject) => format!(
                            "write `{name}` together with its object, e.g. `{name}:cup {relation} sofa`"
                        ),
                        (Role::Enricher, Side::Target) => format!(
                            "write `{name}` together with its object, e.g. `cat {relation} {name}:sofa`"
                        ),
                        _ => format!(
                            "combine image-level tags with AND instead of `{relation}`, e.g. {}",
                            self.suggest(format!("{name} sofa"))
                        ),
                    };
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
                        .with_help(help),
                    );
                    return None;
                }
                Some(ResolvedSpatialOperand::Term(rt))
            }
            SpatialOperand::Ocr(o) => self.resolve_ocr(o).map(ResolvedSpatialOperand::Ocr),
        }
    }

    fn resolve_ocr(&mut self, ocr: &OcrExpr) -> Option<ResolvedOcr> {
        let Some(choice) = choose_ocr_pack(self.manifests, self.prefs) else {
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
        };
        self.note_pack_choice("`text:`", "preferred_ocr", Role::Ocr, &choice, ocr.span);
        let pkg = choice.chosen;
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

    /// Names every pack that fits, so that an installed pack is not ignored without a word.
    fn note_pack_choice(
        &mut self,
        clause: &str,
        config_key: &str,
        role: Role,
        choice: &PackChoice<'_>,
        span: Span,
    ) {
        let preferred = match role {
            Role::Ocr => self.prefs.ocr.as_deref(),
            _ => self.prefs.open_vocab.as_deref(),
        };
        let chosen = &choice.chosen.id;
        if let Some(preferred) = preferred {
            if !self
                .manifests
                .iter()
                .any(|m| m.role == role && m.id == preferred)
            {
                let message = format!(
                    "`{config_key}` names `{preferred}`, which is not an installed {role} package; using `{chosen}`"
                );
                self.note(ScopeNoteKind::PackChoice, None, span, message);
            }
        }
        if choice.candidates.len() > 1 {
            let message = format!(
                "{clause} can be answered by {}; using `{chosen}` (set `{config_key}` in config.toml to choose another)",
                id_list(&choice.candidates)
            );
            self.note(ScopeNoteKind::PackChoice, None, span, message);
        }
    }

    /// Picks the open-vocabulary pack for a prompt out of `packs` and notes the choice.
    fn pick_open_vocab(
        &mut self,
        packs: impl IntoIterator<Item = &'a Manifest>,
        namespace: Option<&str>,
        span: Span,
    ) -> Option<&'a Manifest> {
        let choice = choose_open_vocab_pack(packs, namespace, self.prefs)?;
        if let Some(ns) = namespace {
            if ns == "clip" && choice.chosen.namespace() != ns {
                let message = format!(
                    "no installed package has namespace `clip`; using open-vocabulary package `{}`",
                    choice.chosen.id
                );
                self.note(ScopeNoteKind::PackChoice, None, span, message);
            }
        }
        self.note_pack_choice(
            "an open-vocabulary prompt",
            "preferred_open_vocab",
            Role::OpenVocab,
            &choice,
            span,
        );
        Some(choice.chosen)
    }

    /// Splits `prefix:name` into a package namespace or an attribute. Reports an unusable prefix and returns `None`.
    fn resolve_prefix(&mut self, term: &TermExpr, prefix: &str) -> Option<Prefix> {
        let lower = prefix.to_ascii_lowercase();
        let resolved = self.vocab.classify_prefix(prefix);

        if resolved.is_none() && matches!(lower.as_str(), "clip" | "semantic") {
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
        }

        let name = &term.name;
        let Some(resolved) = resolved else {
            let help = if !term.quoted {
                "run `picgrep models` or `picgrep vocab` to inspect installed namespaces and attributes"
                    .to_string()
            } else if lower == "text" {
                format!("write `text:` in lower case, e.g. `text:\"{name}\"`")
            } else {
                format!("install the package that provides `{prefix}:` (see `picgrep search {lower}`), or write `clip:\"{name}\"` for an open-vocabulary prompt or `text:\"{name}\"` to read words in the image")
            };
            self.diagnostics.push(
                Diagnostic::new(
                    "E103",
                    format!("unknown namespace or attribute `{prefix}`"),
                    term.span,
                    format!("no installed package has namespace `{prefix}` and no enricher provides attribute `{prefix}`"),
                )
                .with_help(help),
            );
            return None;
        };

        let takes_prompts = match &resolved {
            Prefix::Namespace(ns) => {
                choose_open_vocab_pack(self.manifests, Some(ns), self.prefs).is_some()
            }
            Prefix::Attribute => false,
        };
        if term.quoted && !takes_prompts {
            let help = if lower == "text" {
                format!("write `text:` in lower case, e.g. `text:\"{name}\"`")
            } else if self.declares_unquoted(&resolved, name) {
                format!("write `{prefix}:{name}` without quotes, or `clip:\"{name}\"` for an open-vocabulary prompt")
            } else {
                format!("write `clip:\"{name}\"` for an open-vocabulary prompt or `text:\"{name}\"` to read words in the image")
            };
            self.diagnostics.push(
                Diagnostic::new(
                    "E103",
                    format!("`{prefix}:` cannot take a quoted prompt"),
                    term.span,
                    format!("`{prefix}` is not the namespace of an open-vocabulary package"),
                )
                .with_help(help),
            );
            return None;
        }
        Some(resolved)
    }

    /// Returns `true` if `prefix:name` is a class or tag that only needs the quotes removed.
    fn declares_unquoted(&self, prefix: &Prefix, name: &str) -> bool {
        let namespace = match prefix {
            Prefix::Namespace(ns) => Some(ns.as_str()),
            Prefix::Attribute => None,
        };
        is_identifier(name)
            && known_spelling(self.manifests, name, |m| accepts_namespace(m, namespace)).is_some()
    }

    /// Packs that declare `term`, narrowed to one where a rule decides between them.
    fn find_candidates(
        &mut self,
        term: &TermExpr,
        name: &str,
        namespace: Option<&str>,
        needs_boxes: bool,
    ) -> Vec<&'a Manifest> {
        let declared: Vec<&'a Manifest> = self
            .manifests
            .iter()
            .filter(|m| accepts_namespace(m, namespace) && m.supports_term(name))
            .collect();
        // The tags of an open-vocabulary pack (`outdoor`) are only example prompts that every such pack can score.
        // So the preference decides, and without one the first pack that lists the tag.
        if !declared.is_empty() && declared.iter().all(|m| m.role == Role::OpenVocab) {
            let others = self
                .manifests
                .iter()
                .filter(|m| !declared.iter().any(|d| d.id == m.id));
            return self
                .pick_open_vocab(declared.iter().copied().chain(others), namespace, term.span)
                .into_iter()
                .collect();
        }
        if declared.len() < 2 {
            return declared;
        }

        let mut candidates = narrow_candidates(&declared);
        // If a term is used in a spatial context or has attributes/anchors and BOTH a detector and an enricher/classifier declare it
        // (e.g., `orange` is both a fruit in `yolo/coco` and a color in `core/color`!), prefer the detector!
        if candidates.len() > 1 && needs_boxes {
            let detectors: Vec<&Manifest> = candidates
                .iter()
                .copied()
                .filter(|m| m.role == Role::Detector)
                .collect();
            let detectors = narrow_candidates(&detectors);
            if detectors.len() == 1 {
                candidates = detectors;
            }
        }

        if let [chosen] = candidates.as_slice() {
            let message = format!(
                "term `{}` is provided by {}; using `{}`",
                term.name,
                id_list(&declared),
                chosen.id
            );
            self.note(
                ScopeNoteKind::PackChoice,
                Some(&term.name),
                term.span,
                message,
            );
        }
        candidates
    }

    fn report_ambiguous(&mut self, term: &TermExpr, attrs: &[String], candidates: &[&Manifest]) {
        // `smiling:yolo:person` is not valid, but the adjective can stand in front: `smiling yolo:person`.
        let (adjectives, dropped): (Vec<&String>, Vec<&String>) =
            attrs.iter().partition(|a| self.vocab.is_adjective(a));
        let adjectives: String = adjectives.iter().map(|a| format!("{a} ")).collect();
        let suggestions = candidates
            .iter()
            .map(|m| {
                let rewrite = format!("{adjectives}{}:{}", m.namespace(), term.name);
                match self.negated {
                    // `-smiling yolo:person` would require a person, so show the whole negated clause.
                    Some(clause) if !adjectives.is_empty() => {
                        self.suggest(self.replace_name(clause, term, &rewrite))
                    }
                    _ => format!("`{rewrite}`"),
                }
            })
            .collect::<Vec<_>>()
            .join(" or ");
        let mut help = format!("disambiguate with a namespace, e.g. {suggestions}");
        if let Some(attr) = dropped.first() {
            help.push_str(&format!(
                "; `{attr}` cannot be combined with a namespace, so this leaves it out"
            ));
        }
        if attrs.is_empty() && candidates.iter().any(|m| m.role == Role::Enricher) {
            help.push_str(&format!(
                "; for an object with this colour or attribute write `{0}:<object>`, e.g. `{0}:cat`",
                term.name
            ));
        }
        self.diagnostics.push(
            Diagnostic::new(
                "E104",
                format!(
                    "ambiguous term `{}` found in multiple packages: {}",
                    term.name,
                    id_list(candidates)
                ),
                term.span,
                "multiple installed models provide this class/tag",
            )
            .with_help(help),
        );
    }

    /// The query text of `clause` with `prefix:name` of `term` replaced. Counts, anchors and the rest of a relation stay.
    fn replace_name(&self, clause: Span, term: &TermExpr, rewrite: &str) -> String {
        let written = match &term.prefix {
            Some(prefix) => format!("{prefix}:{}", term.name),
            None => term.name.clone(),
        };
        let before = self.text(Span::new(clause.start, term.span.start));
        let after = self.text(Span::new(term.span.end, clause.end));
        let replaced = self.text(term.span).replacen(&written, rewrite, 1);
        format!("{before}{replaced}{after}")
    }

    fn resolve_term(&mut self, term: &TermExpr, in_spatial: bool) -> Option<ResolvedTerm> {
        // Handle `prefix:name`: determine if prefix is a package namespace OR an attribute qualifier (`smiling:person`).
        let mut explicit_namespace: Option<String> = None;
        let mut all_attrs: Vec<String> = term.attrs.clone();
        if let Some(prefix) = &term.prefix {
            match self.resolve_prefix(term, prefix)? {
                Prefix::Namespace(ns) => explicit_namespace = Some(ns),
                // Folded adjectives were written before the prefix: `red smiling:person`.
                Prefix::Attribute => all_attrs.push(prefix.clone()),
            }
        }
        let namespace = explicit_namespace.as_deref();

        // Find the manifest matching `term.name` (directly or via alias). A quoted prompt is not vocabulary.
        let spelling = if term.quoted {
            None
        } else {
            known_spelling(self.manifests, &term.name, |m| {
                accepts_namespace(m, namespace)
            })
        };
        let needs_boxes = in_spatial
            || !term.anchors.is_empty()
            || !all_attrs.is_empty()
            || term.quantifier.is_some();
        let candidates = match &spelling {
            Some(name) => self.find_candidates(term, name, namespace, needs_boxes),
            None => Vec::new(),
        };
        if candidates.len() > 1 {
            self.report_ambiguous(term, &all_attrs, &candidates);
            return None;
        }

        let (chosen_manifest, canonical_name) = if let (Some(m), Some(name)) =
            (candidates.first().copied(), &spelling)
        {
            let canonical = m.resolve_alias(name).to_string();
            if canonical != term.name {
                let message = format!(
                    "resolved alias `{}` -> `{canonical}` via `{}`",
                    term.name, m.id
                );
                self.note(ScopeNoteKind::Alias, Some(&term.name), term.span, message);
            }
            (m, canonical)
        } else if let Some(ns) = namespace {
            let Some(ov) = self.pick_open_vocab(self.manifests, Some(ns), term.span) else {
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
            };
            (ov, term.name.clone())
        } else {
            // Try fallback to an installed `open_vocab` package (e.g., `clip/open`).
            let Some(ov) = self.pick_open_vocab(self.manifests, None, term.span) else {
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
            };
            let message = format!(
                "term `{}` not in fixed vocab; falling back to `{}` [open-vocab · slower]",
                term.name, ov.id
            );
            self.note(
                ScopeNoteKind::OpenVocabFallback,
                Some(&term.name),
                term.span,
                message,
            );
            (ov, term.name.clone())
        };

        self.check_image_level_use(term, &all_attrs, chosen_manifest, &canonical_name)?;
        let resolved_attrs = self.resolve_attrs(term, &all_attrs, chosen_manifest)?;

        let conf = term.confidence.unwrap_or(chosen_manifest.default_conf);
        self.register_requirement(
            chosen_manifest,
            conf,
            (chosen_manifest.role == Role::OpenVocab).then_some(canonical_name.as_str()),
            None,
        );

        Some(ResolvedTerm {
            raw_name: term.name.clone(),
            canonical_name,
            package_id: chosen_manifest.id.clone(),
            role: chosen_manifest.role,
            conf_threshold: conf,
            explicit_confidence: term.confidence.is_some(),
            quantifier: term.quantifier.unwrap_or_default(),
            anchors: term.anchors.clone(),
            attrs: resolved_attrs,
            span: term.span,
        })
    }

    /// Rejects what an image-level tag cannot answer: an anchor (`@top`), a count (`{2}`) or an attribute.
    /// Returns `None` after reporting a problem.
    fn check_image_level_use(
        &mut self,
        term: &TermExpr,
        attrs: &[String],
        manifest: &Manifest,
        canonical_name: &str,
    ) -> Option<()> {
        let (role, name) = (manifest.role, &term.name);
        if !role.supports_spatial() {
            if let Some(anchor) = term.anchors.first() {
                let advice = if role == Role::Enricher {
                    format!(
                        "put the anchor after the object, e.g. {}, or remove it",
                        self.suggest(format!("{name} cup {anchor}"))
                    )
                } else {
                    "remove the `@anchor` or use a detector class instead".to_string()
                };
                let help = format!(
                    "{advice}; if the anchor is on a group, move `{name}` outside the parentheses"
                );
                self.diagnostics.push(
                    Diagnostic::new(
                        "E106",
                        format!("{role} tag `{name}` cannot use frame anchor `{anchor}`"),
                        term.span,
                        format!(
                            "`{canonical_name}` from `{}` is an image-level tag with no bounding box",
                            manifest.id
                        ),
                    )
                    .with_help(help),
                );
                return None;
            }
            if let Some(q) = term.quantifier.filter(|q| q.min >= 2) {
                self.diagnostics.push(
                    Diagnostic::new(
                        "E106",
                        format!("{role} tag `{name}` cannot use count `{q}`"),
                        term.span,
                        format!(
                            "`{canonical_name}` from `{}` is an image-level tag: it is present or absent, never counted",
                            manifest.id
                        ),
                    )
                    .with_help("remove the count or use a detector class instead"),
                );
                return None;
            }
        }
        if let (Some(attr), false) = (attrs.first(), role == Role::Detector) {
            let help = if role == Role::OpenVocab {
                format!("for an open-vocabulary idea write `clip:\"{attr} {name}\"`")
            } else {
                format!(
                    "to test both for the whole image write {}",
                    self.suggest(format!("{attr}, {name}"))
                )
            };
            self.diagnostics.push(
                Diagnostic::new(
                    "E107",
                    format!("attribute `{attr}` needs an object detector class, but `{name}` is not one"),
                    term.span,
                    format!("`{canonical_name}` from `{}` has role `{role}`", manifest.id),
                )
                .with_help(help),
            );
            return None;
        }
        Some(())
    }

    /// Resolves attached attributes (`red mug`, `smiling:person`).
    fn resolve_attrs(
        &mut self,
        term: &TermExpr,
        attrs: &[String],
        target: &Manifest,
    ) -> Option<Vec<ResolvedAttr>> {
        let mut resolved_attrs = Vec::new();
        let mut seen_attrs = BTreeSet::new();
        for attr in attrs {
            let manifests = self.manifests;
            let found = known_spelling(manifests, attr, is_attribute_pack).and_then(|name| {
                let declares = |role: Role| {
                    manifests
                        .iter()
                        .find(|m| m.role == role && m.supports_term(&name))
                };
                let m = declares(Role::Enricher).or_else(|| declares(Role::Classifier))?;
                Some((m, m.resolve_alias(&name).to_string()))
            });
            let Some((am, canonical_attr)) = found else {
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
            if seen_attrs.insert(canonical_attr.clone()) {
                self.register_requirement(am, am.default_conf, None, Some(target.id.as_str()));
                resolved_attrs.push(ResolvedAttr {
                    raw_name: attr.clone(),
                    canonical_name: canonical_attr,
                    package_id: am.id.clone(),
                    conf_threshold: am.default_conf,
                    crop_enriched: enriches_crops(am),
                });
            }
        }
        Some(resolved_attrs)
    }
}

fn id_list(manifests: &[&Manifest]) -> String {
    manifests
        .iter()
        .map(|m| format!("`{}`", m.id))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Returns `true` if `name` can be written in a query without quotes.
fn is_identifier(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}
