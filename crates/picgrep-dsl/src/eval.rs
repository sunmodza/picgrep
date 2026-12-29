use std::collections::BTreeMap;

use picgrep_core::{BoundingBox, Detection, InferenceOutput, OcrSpan, Role};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::ast::OcrPattern;
use crate::scope::{ResolvedExpr, ResolvedOcr, ResolvedSpatialOperand, ResolvedTerm};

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
    let mut boxes = Vec::new();
    let trace = eval_node(expr, ctx, &mut boxes);
    EvalResult {
        verdict: trace.verdict,
        trace,
        matched_boxes: boxes,
    }
}

/// Evaluates a resolved query expression assuming all required packages have run.
/// Any remaining `Unknown` resolves to `false`.
pub fn evaluate(expr: &ResolvedExpr, ctx: &EvalContext) -> (bool, EvalResult) {
    let res = evaluate_partial(expr, ctx);
    (res.verdict == TriBool::True, res)
}

fn eval_node(expr: &ResolvedExpr, ctx: &EvalContext, boxes: &mut Vec<MatchedBox>) -> EvalTraceNode {
    match expr {
        ResolvedExpr::Or { branches } => {
            let mut verdict = TriBool::False;
            let mut children = Vec::with_capacity(branches.len());
            for branch in branches {
                let child = eval_node(branch, ctx, boxes);
                verdict = verdict.or(child.verdict);
                children.push(child);
            }
            EvalTraceNode {
                description: "OR".into(),
                verdict,
                detail: format!("{} branches", branches.len()),
                children,
            }
        }
        ResolvedExpr::And { items } => {
            let mut verdict = TriBool::True;
            let mut children = Vec::with_capacity(items.len());
            for item in items {
                let child = eval_node(item, ctx, boxes);
                verdict = verdict.and(child.verdict);
                children.push(child);
            }
            EvalTraceNode {
                description: "AND".into(),
                verdict,
                detail: format!("{} predicates", items.len()),
                children,
            }
        }
        ResolvedExpr::Not { inner } => {
            // Do not record boxes from negated sub-expressions as positive matches.
            let mut ignored_boxes = Vec::new();
            let child = eval_node(inner, ctx, &mut ignored_boxes);
            let verdict = child.verdict.negate();
            EvalTraceNode {
                description: format!("NOT ({})", child.description),
                verdict,
                detail: format!("negated inner -> {verdict:?}"),
                children: vec![child],
            }
        }
        ResolvedExpr::Group {
            inner,
            quantifier,
            anchors,
        } => {
            if let Some(q) = quantifier {
                // Collect boxes from inner expression (e.g., `(cat | dog){2}`).
                let mut group_boxes = Vec::new();
                let child = eval_node(inner, ctx, &mut group_boxes);
                if child.verdict == TriBool::Unknown {
                    return EvalTraceNode {
                        description: format!("GROUP{q}"),
                        verdict: TriBool::Unknown,
                        detail: "waiting for required model outputs".into(),
                        children: vec![child],
                    };
                }
                let filtered: Vec<MatchedBox> = group_boxes
                    .into_iter()
                    .filter(|b| anchors.iter().all(|a| b.bbox.matches_anchor(*a)))
                    .collect();
                let count = filtered.len();
                let passed = q.matches(count);
                if passed {
                    boxes.extend(filtered);
                }
                EvalTraceNode {
                    description: format!("GROUP{q}"),
                    verdict: if passed {
                        TriBool::True
                    } else {
                        TriBool::False
                    },
                    detail: format!("matched {count} items against quantifier `{q}`"),
                    children: vec![child],
                }
            } else {
                let child = eval_node(inner, ctx, boxes);
                if !anchors.is_empty() {
                    // If anchors were placed on a non-quantified group, filter boxes.
                    boxes.retain(|b| anchors.iter().all(|a| b.bbox.matches_anchor(*a)));
                }
                child
            }
        }
        ResolvedExpr::Term(term) => eval_term(term, ctx, boxes),
        ResolvedExpr::Ocr(ocr) => eval_ocr(ocr, ctx, boxes),
        ResolvedExpr::Spatial { lhs, relation, rhs } => {
            let lhs_boxes = match collect_spatial_boxes(lhs, ctx) {
                Some(b) => b,
                None => {
                    return EvalTraceNode {
                        description: format!(
                            "{} {} {}",
                            operand_label(lhs),
                            relation,
                            operand_label(rhs)
                        ),
                        verdict: TriBool::Unknown,
                        detail: format!("waiting for `{}`", lhs.package_id()),
                        children: vec![],
                    };
                }
            };
            let rhs_boxes = match collect_spatial_boxes(rhs, ctx) {
                Some(b) => b,
                None => {
                    return EvalTraceNode {
                        description: format!(
                            "{} {} {}",
                            operand_label(lhs),
                            relation,
                            operand_label(rhs)
                        ),
                        verdict: TriBool::Unknown,
                        detail: format!("waiting for `{}`", rhs.package_id()),
                        children: vec![],
                    };
                }
            };

            let mut matched_lhs = Vec::new();
            let mut matched_rhs_indices = Vec::new();
            for a in &lhs_boxes {
                let mut found = false;
                for (j, b) in rhs_boxes.iter().enumerate() {
                    if a.bbox.matches_relation(*relation, &b.bbox) {
                        found = true;
                        if !matched_rhs_indices.contains(&j) {
                            matched_rhs_indices.push(j);
                        }
                    }
                }
                if found {
                    matched_lhs.push(a.clone());
                }
            }

            let lhs_ok = lhs.quantifier().matches(matched_lhs.len());
            let rhs_ok = rhs.quantifier().matches(rhs_boxes.len());
            let passed = lhs_ok && rhs_ok;

            if passed {
                boxes.extend(matched_lhs.iter().cloned());
                for j in matched_rhs_indices {
                    boxes.push(rhs_boxes[j].clone());
                }
            }

            EvalTraceNode {
                description: format!("{} {} {}", operand_label(lhs), relation, operand_label(rhs)),
                verdict: if passed { TriBool::True } else { TriBool::False },
                detail: format!(
                    "{} lhs detections satisfied `{relation}` against {} rhs detections (lhs_q=`{}`, rhs_q=`{}`)",
                    matched_lhs.len(),
                    rhs_boxes.len(),
                    lhs.quantifier(),
                    rhs.quantifier()
                ),
                children: vec![],
            }
        }
    }
}

fn eval_term(term: &ResolvedTerm, ctx: &EvalContext, boxes: &mut Vec<MatchedBox>) -> EvalTraceNode {
    let Some(output) = ctx.get(&term.package_id) else {
        return EvalTraceNode {
            description: format_term_desc(term),
            verdict: TriBool::Unknown,
            detail: format!("waiting for `{}`", term.package_id),
            children: vec![],
        };
    };

    if term.role == Role::Detector {
        // Also ensure any required attribute enricher packages are present if detection doesn't carry inline attrs.
        let matching: Vec<&Detection> = output
            .detections
            .iter()
            .filter(|d| d.label == term.canonical_name && d.conf >= term.conf_threshold)
            .filter(|d| term.anchors.iter().all(|a| d.bbox.matches_anchor(*a)))
            .filter(|d| detection_matches_attrs(d, term, ctx))
            .collect();

        // Check if we're still missing an enricher package that isn't attached inline on detections.
        if !term.attrs.is_empty() && matching.is_empty() {
            let missing_attr_pkg = term.attrs.iter().any(|a| ctx.get(&a.package_id).is_none());
            if missing_attr_pkg
                && output
                    .detections
                    .iter()
                    .any(|d| d.label == term.canonical_name && d.conf >= term.conf_threshold)
            {
                return EvalTraceNode {
                    description: format_term_desc(term),
                    verdict: TriBool::Unknown,
                    detail: "waiting for attribute enricher package".into(),
                    children: vec![],
                };
            }
        }

        let count = matching.len();
        let passed = term.quantifier.matches(count);
        if passed {
            for d in matching {
                boxes.push(MatchedBox {
                    label: d.label.clone(),
                    package_id: term.package_id.clone(),
                    bbox: d.bbox,
                    conf: d.conf,
                });
            }
        }
        EvalTraceNode {
            description: format_term_desc(term),
            verdict: if passed {
                TriBool::True
            } else {
                TriBool::False
            },
            detail: format!(
                "count={count} (conf>={:.2}, quantifier=`{}`)",
                term.conf_threshold, term.quantifier
            ),
            children: vec![],
        }
    } else {
        // Classifier, Enricher (image-level), or OpenVocab tag
        let best_conf = output
            .scene_tags
            .iter()
            .filter(|t| t.tag == term.canonical_name)
            .map(|t| t.conf)
            .fold(0.0_f32, f32::max);
        let count = usize::from(best_conf >= term.conf_threshold);
        let passed = term.quantifier.matches(count);
        EvalTraceNode {
            description: format_term_desc(term),
            verdict: if passed {
                TriBool::True
            } else {
                TriBool::False
            },
            detail: format!(
                "tag `{}` conf={best_conf:.2} (threshold>={:.2})",
                term.canonical_name, term.conf_threshold
            ),
            children: vec![],
        }
    }
}

fn detection_matches_attrs(det: &Detection, term: &ResolvedTerm, ctx: &EvalContext) -> bool {
    for attr in &term.attrs {
        // 1. Check inline `det.attrs` (populated by crop enricher or detector model).
        if det.attrs.iter().any(|a| a == &attr.canonical_name) {
            continue;
        }
        // 2. Fallback: check enricher package output for overlapping detection with the attribute label
        //    or scene-level tag if the enricher ran at image level.
        if let Some(attr_out) = ctx.get(&attr.package_id) {
            let box_match = attr_out.detections.iter().any(|ed| {
                ed.label == attr.canonical_name
                    && ed.conf >= attr.conf_threshold
                    && det.bbox.iou(&ed.bbox) >= 0.5
            });
            if box_match {
                continue;
            }
            // If enricher produced image-level scene tags only (no box-level detections), allow fallback.
            if attr_out.detections.is_empty()
                && attr_out
                    .scene_tags
                    .iter()
                    .any(|st| st.tag == attr.canonical_name && st.conf >= attr.conf_threshold)
            {
                continue;
            }
        }
        return false;
    }
    true
}

fn eval_ocr(ocr: &ResolvedOcr, ctx: &EvalContext, boxes: &mut Vec<MatchedBox>) -> EvalTraceNode {
    let Some(output) = ctx.get(&ocr.package_id) else {
        return EvalTraceNode {
            description: format_ocr_desc(ocr),
            verdict: TriBool::Unknown,
            detail: format!("waiting for `{}`", ocr.package_id),
            children: vec![],
        };
    };

    let matched = filter_ocr_spans(&output.ocr_spans, ocr);
    let count = matched.len();
    let passed = ocr.quantifier.matches(count);
    if passed {
        for span in matched {
            boxes.push(MatchedBox {
                label: format!("text:{}", span.text),
                package_id: ocr.package_id.clone(),
                bbox: span.bbox,
                conf: span.conf,
            });
        }
    }

    EvalTraceNode {
        description: format_ocr_desc(ocr),
        verdict: if passed {
            TriBool::True
        } else {
            TriBool::False
        },
        detail: format!(
            "matched {count} OCR spans (conf>={:.2}, quantifier=`{}`)",
            ocr.conf_threshold, ocr.quantifier
        ),
        children: vec![],
    }
}

fn filter_ocr_spans<'a>(spans: &'a [OcrSpan], ocr: &ResolvedOcr) -> Vec<&'a OcrSpan> {
    let compiled_re = match &ocr.pattern {
        OcrPattern::Regex(pat) => Regex::new(pat).ok(),
        OcrPattern::Literal(_) => None,
    };
    spans
        .iter()
        .filter(|s| s.conf >= ocr.conf_threshold)
        .filter(|s| ocr.anchors.iter().all(|a| s.bbox.matches_anchor(*a)))
        .filter(|s| match &ocr.pattern {
            OcrPattern::Literal(needle) => s.text.contains(needle.as_str()),
            OcrPattern::Regex(_) => compiled_re.as_ref().is_some_and(|re| re.is_match(&s.text)),
        })
        .collect()
}

fn collect_spatial_boxes(
    op: &ResolvedSpatialOperand,
    ctx: &EvalContext,
) -> Option<Vec<MatchedBox>> {
    match op {
        ResolvedSpatialOperand::Term(term) => {
            let output = ctx.get(&term.package_id)?;
            // If attributes are required and none are inline, wait for enricher output if missing.
            if !term.attrs.is_empty() {
                for a in &term.attrs {
                    let any_inline = output.detections.iter().any(|d| {
                        d.label == term.canonical_name && d.attrs.contains(&a.canonical_name)
                    });
                    if !any_inline && ctx.get(&a.package_id).is_none() {
                        return None;
                    }
                }
            }
            Some(
                output
                    .detections
                    .iter()
                    .filter(|d| d.label == term.canonical_name && d.conf >= term.conf_threshold)
                    .filter(|d| term.anchors.iter().all(|a| d.bbox.matches_anchor(*a)))
                    .filter(|d| detection_matches_attrs(d, term, ctx))
                    .map(|d| MatchedBox {
                        label: d.label.clone(),
                        package_id: term.package_id.clone(),
                        bbox: d.bbox,
                        conf: d.conf,
                    })
                    .collect(),
            )
        }
        ResolvedSpatialOperand::Ocr(ocr) => {
            let output = ctx.get(&ocr.package_id)?;
            Some(
                filter_ocr_spans(&output.ocr_spans, ocr)
                    .into_iter()
                    .map(|s| MatchedBox {
                        label: format!("text:{}", s.text),
                        package_id: ocr.package_id.clone(),
                        bbox: s.bbox,
                        conf: s.conf,
                    })
                    .collect(),
            )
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
    if term.quantifier != crate::ast::Quantifier::AT_LEAST_ONE {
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
