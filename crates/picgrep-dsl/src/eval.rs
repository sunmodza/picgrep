use std::collections::BTreeMap;

use picgrep_core::{BoundingBox, Detection, InferenceOutput, OcrSpan, Role, SpatialRelation};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::ast::{OcrPattern, Quantifier};
use crate::scope::{ResolvedAttr, ResolvedExpr, ResolvedOcr, ResolvedSpatialOperand, ResolvedTerm};

/// Three-valued logic result supporting cost-based short-circuit evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TriBool {
    True,
    False,
    Unknown,
}

impl TriBool {
    pub fn negate(self) -> Self {
        match self {
            Self::True => Self::False,
            Self::False => Self::True,
            Self::Unknown => Self::Unknown,
        }
    }

    pub fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::False, _) | (_, Self::False) => Self::False,
            (Self::True, Self::True) => Self::True,
            _ => Self::Unknown,
        }
    }

    pub fn or(self, other: Self) -> Self {
        match (self, other) {
            (Self::True, _) | (_, Self::True) => Self::True,
            (Self::False, Self::False) => Self::False,
            _ => Self::Unknown,
        }
    }

    pub fn is_known(self) -> bool {
        !matches!(self, Self::Unknown)
    }

    pub fn as_bool(self) -> Option<bool> {
        match self {
            Self::True => Some(true),
            Self::False => Some(false),
            Self::Unknown => None,
        }
    }
}

/// Per-image inference outputs indexed by `package_id`.
#[derive(Debug, Clone, Default)]
pub struct EvalContext {
    pub outputs: BTreeMap<String, InferenceOutput>,
}

impl EvalContext {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, package_id: impl Into<String>, output: InferenceOutput) {
        self.outputs.insert(package_id.into(), output);
    }

    pub fn get(&self, package_id: &str) -> Option<&InferenceOutput> {
        self.outputs.get(package_id)
    }
}

/// A bounding box that contributed to matching a query (used for `--json` and `--contact-sheet`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchedBox {
    pub label: String,
    pub package_id: String,
    #[serde(rename = "box")]
    pub bbox: BoundingBox,
    pub conf: f32,
}

/// Human-readable per-predicate evaluation trace (used by `--explain`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalTraceNode {
    pub description: String,
    pub verdict: TriBool,
    pub detail: String,
    #[serde(default)]
    pub children: Vec<EvalTraceNode>,
}

/// Result of evaluating a `ResolvedExpr` against an `EvalContext`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalResult {
    pub verdict: TriBool,
    pub trace: EvalTraceNode,
    pub matched_boxes: Vec<MatchedBox>,
}

/// Evaluates a resolved query expression against all currently available package outputs.
/// Missing packages yield `TriBool::Unknown`, enabling short-circuiting on `AND`/`OR`.
pub fn evaluate_partial(expr: &ResolvedExpr, ctx: &EvalContext) -> EvalResult {
    let (trace, hits) = eval_node(expr, ctx);
    EvalResult {
        verdict: trace.verdict,
        trace,
        matched_boxes: hits.into_iter().map(|h| h.matched).collect(),
    }
}

/// Evaluates a resolved query expression assuming all required packages have run.
/// Any remaining `Unknown` resolves to `false`.
pub fn evaluate(expr: &ResolvedExpr, ctx: &EvalContext) -> (bool, EvalResult) {
    let res = evaluate_partial(expr, ctx);
    (res.verdict == TriBool::True, res)
}

/// A detection or OCR span that made a clause true.
#[derive(Debug, Clone)]
struct Hit {
    matched: MatchedBox,
    is_text: bool,
    /// Position in the package output. Together with the package and the kind it identifies the object, so two
    /// objects with equal boxes stay apart and one object found by two clauses does not count twice.
    index: usize,
    /// Whether a group quantifier counts it. The target of a relation is shown but not counted.
    counted: bool,
}

impl Hit {
    fn from_detection(package_id: &str, index: usize, d: &Detection) -> Self {
        Self {
            matched: MatchedBox {
                label: d.label.clone(),
                package_id: package_id.to_string(),
                bbox: d.bbox,
                conf: d.conf,
            },
            is_text: false,
            index,
            counted: true,
        }
    }

    fn from_span(package_id: &str, index: usize, s: &OcrSpan) -> Self {
        Self {
            matched: MatchedBox {
                label: format!("text:{}", s.text),
                package_id: package_id.to_string(),
                bbox: s.bbox,
                conf: s.conf,
            },
            is_text: true,
            index,
            counted: true,
        }
    }

    fn is_same_object(&self, other: &Self) -> bool {
        self.index == other.index
            && self.is_text == other.is_text
            && self.matched.package_id == other.matched.package_id
    }
}

/// Appends `more` to `hits` without repeating an object.
fn merge_hits(hits: &mut Vec<Hit>, more: Vec<Hit>) {
    if hits.is_empty() {
        *hits = more;
        return;
    }
    for hit in more {
        match hits.iter_mut().find(|h| h.is_same_object(&hit)) {
            Some(known) => known.counted |= hit.counted,
            None => hits.push(hit),
        }
    }
}

fn known(passed: bool) -> TriBool {
    if passed {
        TriBool::True
    } else {
        TriBool::False
    }
}

fn leaf(description: String, verdict: TriBool, detail: String) -> EvalTraceNode {
    EvalTraceNode {
        description,
        verdict,
        detail,
        children: vec![],
    }
}

/// Evaluates one node. The hits are empty unless the verdict is `True`.
fn eval_node(expr: &ResolvedExpr, ctx: &EvalContext) -> (EvalTraceNode, Vec<Hit>) {
    match expr {
        ResolvedExpr::Or { branches } => {
            let mut verdict = TriBool::False;
            let mut children = Vec::with_capacity(branches.len());
            let mut hits = Vec::new();
            for branch in branches {
                // A branch that is not true has no hits, so only matching branches show boxes.
                let (child, branch_hits) = eval_node(branch, ctx);
                merge_hits(&mut hits, branch_hits);
                verdict = verdict.or(child.verdict);
                children.push(child);
            }
            let trace = EvalTraceNode {
                description: "OR".into(),
                verdict,
                detail: format!("{} branches", branches.len()),
                children,
            };
            (trace, hits)
        }
        ResolvedExpr::And { items } => {
            let mut verdict = TriBool::True;
            let mut children = Vec::with_capacity(items.len());
            let mut hits = Vec::new();
            for item in items {
                let (child, item_hits) = eval_node(item, ctx);
                merge_hits(&mut hits, item_hits);
                verdict = verdict.and(child.verdict);
                children.push(child);
            }
            if verdict != TriBool::True {
                hits.clear();
            }
            let trace = EvalTraceNode {
                description: "AND".into(),
                verdict,
                detail: format!("{} predicates", items.len()),
                children,
            };
            (trace, hits)
        }
        ResolvedExpr::Not { inner } => {
            // Do not record boxes from negated sub-expressions as positive matches.
            let (child, _) = eval_node(inner, ctx);
            let verdict = child.verdict.negate();
            let trace = EvalTraceNode {
                description: format!("NOT ({})", child.description),
                verdict,
                detail: format!("negated inner -> {verdict:?}"),
                children: vec![child],
            };
            (trace, Vec::new())
        }
        ResolvedExpr::Group { inner, quantifier } => {
            let (child, hits) = eval_node(inner, ctx);
            match quantifier {
                Some(q) => eval_counted_group(*q, inner, ctx, child, hits),
                None => (child, hits),
            }
        }
        ResolvedExpr::Term(term) => eval_term(term, ctx),
        ResolvedExpr::Ocr(ocr) => eval_ocr(ocr, ctx),
        ResolvedExpr::Spatial { lhs, relation, rhs } => eval_spatial(lhs, *relation, rhs, ctx),
    }
}

/// Applies a quantifier to a group, e.g. `(cat | dog){2}`.
///
/// A false group counts 0. A true group counts its distinct objects (for `A rel B` the `A` objects), or 1 when it
/// has none, as with `(blur | dark)+`.
fn eval_counted_group(
    q: Quantifier,
    inner: &ResolvedExpr,
    ctx: &EvalContext,
    child: EvalTraceNode,
    hits: Vec<Hit>,
) -> (EvalTraceNode, Vec<Hit>) {
    let count = match child.verdict {
        TriBool::True => hits.iter().filter(|h| h.counted).count().max(1),
        TriBool::False | TriBool::Unknown => 0,
    };
    let (verdict, detail) = if child.verdict == TriBool::Unknown {
        (
            TriBool::Unknown,
            "waiting for required model outputs".to_string(),
        )
    } else {
        // `cat | text:/x/` is true after the first model, but the second one can still add objects to count.
        let missing = match child.verdict {
            TriBool::True => first_missing_package(inner, ctx),
            _ => None,
        };
        let passed = match missing {
            Some(_) => q.decided_at_least(count),
            None => Some(q.matches(count)),
        };
        match (passed, missing) {
            (Some(passed), _) => (
                known(passed),
                format!("matched {count} items against quantifier `{q}`"),
            ),
            (None, missing) => (
                TriBool::Unknown,
                format!(
                    "{count} items so far, waiting for `{}`",
                    missing.unwrap_or_default()
                ),
            ),
        }
    };
    let trace = EvalTraceNode {
        description: format!("GROUP{q}"),
        verdict,
        detail,
        children: vec![child],
    };
    let hits = if verdict == TriBool::True {
        hits
    } else {
        Vec::new()
    };
    (trace, hits)
}

/// The first package used anywhere in `expr` that has no output yet.
fn first_missing_package<'e>(expr: &'e ResolvedExpr, ctx: &EvalContext) -> Option<&'e str> {
    let missing = |id: &'e str| ctx.get(id).is_none().then_some(id);
    let missing_term = |t: &'e ResolvedTerm| {
        missing(&t.package_id).or_else(|| t.attrs.iter().find_map(|a| missing(&a.package_id)))
    };
    let missing_operand = |op: &'e ResolvedSpatialOperand| match op {
        ResolvedSpatialOperand::Term(t) => missing_term(t),
        ResolvedSpatialOperand::Ocr(o) => missing(&o.package_id),
    };
    match expr {
        ResolvedExpr::Or { branches: children } | ResolvedExpr::And { items: children } => {
            children.iter().find_map(|c| first_missing_package(c, ctx))
        }
        ResolvedExpr::Not { inner } | ResolvedExpr::Group { inner, .. } => {
            first_missing_package(inner, ctx)
        }
        ResolvedExpr::Spatial { lhs, rhs, .. } => {
            missing_operand(lhs).or_else(|| missing_operand(rhs))
        }
        ResolvedExpr::Term(t) => missing_term(t),
        ResolvedExpr::Ocr(o) => missing(&o.package_id),
    }
}

fn eval_spatial(
    lhs: &ResolvedSpatialOperand,
    relation: SpatialRelation,
    rhs: &ResolvedSpatialOperand,
    ctx: &EvalContext,
) -> (EvalTraceNode, Vec<Hit>) {
    let description = format!("{} {} {}", operand_label(lhs), relation, operand_label(rhs));
    let (lhs_hits, rhs_hits) = match (collect_operand(lhs, ctx), collect_operand(rhs, ctx)) {
        (Ok(l), Ok(r)) => (l, r),
        (Err(package), _) | (_, Err(package)) => {
            let detail = format!("waiting for `{package}`");
            return (leaf(description, TriBool::Unknown, detail), Vec::new());
        }
    };

    let mut rhs_related = vec![false; rhs_hits.len()];
    let mut matched_lhs = Vec::new();
    for a in &lhs_hits {
        let mut found = false;
        for (b, related) in rhs_hits.iter().zip(&mut rhs_related) {
            // A box always overlaps itself, so `person near person` must compare different people.
            if !a.is_same_object(b) && a.matched.bbox.matches_relation(relation, &b.matched.bbox) {
                found = true;
                *related = true;
            }
        }
        if found {
            matched_lhs.push(a.clone());
        }
    }

    // `cat on sofa{2}` counts the sofas that have a cat on them. Without any pair there is nothing to relate,
    // so `cat{0} on sofa{1}` counts all sofas.
    let lhs_count = matched_lhs.len();
    let rhs_count = if matched_lhs.is_empty() {
        rhs_hits.len()
    } else {
        rhs_related.iter().filter(|r| **r).count()
    };
    let passed = lhs.quantifier().matches(lhs_count) && rhs.quantifier().matches(rhs_count);
    let detail = format!(
        "{lhs_count} of {} lhs detections satisfied `{relation}` against {rhs_count} of {} rhs detections (lhs_q=`{}`, rhs_q=`{}`)",
        lhs_hits.len(),
        rhs_hits.len(),
        lhs.quantifier(),
        rhs.quantifier()
    );

    let mut hits = Vec::new();
    if passed {
        hits = matched_lhs;
        let targets = rhs_hits
            .into_iter()
            .zip(rhs_related)
            .filter(|(_, related)| *related)
            .map(|(hit, _)| Hit {
                counted: false,
                ..hit
            })
            .collect();
        merge_hits(&mut hits, targets);
    }
    (leaf(description, known(passed), detail), hits)
}

/// Detections that satisfy a detector term.
struct SelectedDetections<'a> {
    matching: Vec<(usize, &'a Detection)>,
    /// An enricher that has not run yet and could make more detections match.
    waiting_for: Option<&'a str>,
}

fn select_detections<'a>(
    term: &'a ResolvedTerm,
    output: &'a InferenceOutput,
    ctx: &EvalContext,
) -> SelectedDetections<'a> {
    let mut selected = SelectedDetections {
        matching: Vec::new(),
        waiting_for: None,
    };
    let candidates = output.detections.iter().enumerate().filter(|(_, d)| {
        d.label == term.canonical_name
            && d.conf >= term.conf_threshold
            && term.anchors.iter().all(|a| d.bbox.matches_anchor(*a))
    });
    for (index, det) in candidates {
        let mut verdict = TriBool::True;
        let mut missing = None;
        for attr in &term.attrs {
            let attr_verdict = detection_has_attr(det, attr, ctx);
            if attr_verdict == TriBool::Unknown {
                missing = Some(attr.package_id.as_str());
            }
            verdict = verdict.and(attr_verdict);
        }
        match verdict {
            TriBool::True => selected.matching.push((index, det)),
            TriBool::Unknown => selected.waiting_for = missing,
            TriBool::False => {}
        }
    }
    selected
}

fn eval_term(term: &ResolvedTerm, ctx: &EvalContext) -> (EvalTraceNode, Vec<Hit>) {
    let description = format_term_desc(term);
    let Some(output) = ctx.get(&term.package_id) else {
        let detail = format!("waiting for `{}`", term.package_id);
        return (leaf(description, TriBool::Unknown, detail), Vec::new());
    };

    if term.role == Role::Detector {
        let selected = select_detections(term, output, ctx);
        let count = selected.matching.len();
        let passed = match selected.waiting_for {
            // More objects may match once the enricher has run. Decide early only if that cannot change the answer.
            Some(package) => match term.quantifier.decided_at_least(count) {
                Some(passed) if count > 0 => passed,
                _ => {
                    let detail = format!("waiting for attribute enricher package `{package}`");
                    return (leaf(description, TriBool::Unknown, detail), Vec::new());
                }
            },
            None => term.quantifier.matches(count),
        };
        let detail = format!(
            "count={count} (conf>={:.2}, quantifier=`{}`)",
            term.conf_threshold, term.quantifier
        );
        let hits = if passed {
            selected
                .matching
                .into_iter()
                .map(|(i, d)| Hit::from_detection(&term.package_id, i, d))
                .collect()
        } else {
            Vec::new()
        };
        (leaf(description, known(passed), detail), hits)
    } else {
        // Classifier, Enricher (image-level), or OpenVocab tag
        let best_conf = output
            .scene_tags
            .iter()
            .filter(|t| t.tag == term.canonical_name)
            .map(|t| t.conf)
            .reduce(f32::max);
        // An absent tag never counts, not even with `~0`.
        let count = usize::from(best_conf.is_some_and(|c| c >= term.conf_threshold));
        let passed = term.quantifier.matches(count);
        // Three decimals: CLIP scores often differ from the threshold only in the third one.
        let detail = format!(
            "tag `{}` conf={:.3} (threshold>={:.3})",
            term.canonical_name,
            best_conf.unwrap_or(0.0),
            term.conf_threshold
        );
        (leaf(description, known(passed), detail), Vec::new())
    }
}

/// Whether one detection has an attribute. `Unknown` means that the enricher has not run yet.
fn detection_has_attr(det: &Detection, attr: &ResolvedAttr, ctx: &EvalContext) -> TriBool {
    // 1. Check inline `det.attrs` (populated by crop enricher or detector model).
    if det.attrs.iter().any(|a| a == &attr.canonical_name) {
        return TriBool::True;
    }
    // 2. Check the package output for an overlapping detection with the attribute label.
    let Some(attr_out) = ctx.get(&attr.package_id) else {
        return TriBool::Unknown;
    };
    let box_match = attr_out.detections.iter().any(|ed| {
        ed.label == attr.canonical_name
            && ed.conf >= attr.conf_threshold
            && det.bbox.iou(&ed.bbox) >= 0.5
    });
    // 3. A pack that only tags whole images can say nothing better about the object. A crop enricher already
    //    looked at the object itself, so the colour of the whole image must not override its answer.
    let image_match = !attr.crop_enriched
        && attr_out.detections.is_empty()
        && attr_out
            .scene_tags
            .iter()
            .any(|st| st.tag == attr.canonical_name && st.conf >= attr.conf_threshold);
    known(box_match || image_match)
}

fn eval_ocr(ocr: &ResolvedOcr, ctx: &EvalContext) -> (EvalTraceNode, Vec<Hit>) {
    let description = format_ocr_desc(ocr);
    let Some(output) = ctx.get(&ocr.package_id) else {
        let detail = format!("waiting for `{}`", ocr.package_id);
        return (leaf(description, TriBool::Unknown, detail), Vec::new());
    };

    let hits = filter_ocr_spans(&output.ocr_spans, ocr);
    let count = hits.len();
    let passed = ocr.quantifier.matches(count);
    let detail = format!(
        "matched {count} OCR spans (conf>={:.2}, quantifier=`{}`)",
        ocr.conf_threshold, ocr.quantifier
    );
    let hits = if passed { hits } else { Vec::new() };
    (leaf(description, known(passed), detail), hits)
}

fn filter_ocr_spans(spans: &[OcrSpan], ocr: &ResolvedOcr) -> Vec<Hit> {
    let compiled_re = match &ocr.pattern {
        OcrPattern::Regex(pat) => Regex::new(pat).ok(),
        OcrPattern::Literal(_) => None,
    };
    spans
        .iter()
        .enumerate()
        .filter(|(_, s)| s.conf >= ocr.conf_threshold)
        .filter(|(_, s)| ocr.anchors.iter().all(|a| s.bbox.matches_anchor(*a)))
        .filter(|(_, s)| match &ocr.pattern {
            OcrPattern::Literal(needle) => s.text.contains(needle.as_str()),
            OcrPattern::Regex(_) => compiled_re.as_ref().is_some_and(|re| re.is_match(&s.text)),
        })
        .map(|(i, s)| Hit::from_span(&ocr.package_id, i, s))
        .collect()
}

/// Objects on one side of a relation, or the package that has to run first.
fn collect_operand<'a>(
    op: &'a ResolvedSpatialOperand,
    ctx: &'a EvalContext,
) -> Result<Vec<Hit>, &'a str> {
    match op {
        ResolvedSpatialOperand::Term(term) => {
            let output = ctx.get(&term.package_id).ok_or(term.package_id.as_str())?;
            let selected = select_detections(term, output, ctx);
            match selected.waiting_for {
                Some(package) => Err(package),
                None => Ok(selected
                    .matching
                    .into_iter()
                    .map(|(i, d)| Hit::from_detection(&term.package_id, i, d))
                    .collect()),
            }
        }
        ResolvedSpatialOperand::Ocr(ocr) => {
            let output = ctx.get(&ocr.package_id).ok_or(ocr.package_id.as_str())?;
            Ok(filter_ocr_spans(&output.ocr_spans, ocr))
        }
    }
}

fn operand_label(op: &ResolvedSpatialOperand) -> String {
    match op {
        ResolvedSpatialOperand::Term(t) => format_term_desc(t),
        ResolvedSpatialOperand::Ocr(o) => format_ocr_desc(o),
    }
}

fn format_term_desc(term: &ResolvedTerm) -> String {
    let mut s = String::new();
    for a in &term.attrs {
        s.push_str(&a.canonical_name);
        s.push(' ');
    }
    s.push_str(&term.canonical_name);
    if term.quantifier != Quantifier::AT_LEAST_ONE {
        s.push_str(&term.quantifier.to_string());
    }
    for anchor in &term.anchors {
        s.push(' ');
        s.push_str(&anchor.to_string());
    }
    s
}

fn format_ocr_desc(ocr: &ResolvedOcr) -> String {
    match &ocr.pattern {
        OcrPattern::Literal(l) => format!("text:\"{l}\""),
        OcrPattern::Regex(r) => format!("text:/{r}/"),
    }
}
