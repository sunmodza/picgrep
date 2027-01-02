//! Writes a parsed query back as text that parses to the same query.

use std::fmt::Write;

use picgrep_core::{FrameAnchor, Manifest, Role};
use picgrep_dsl::{
    known_spelling, Expr, OcrExpr, OcrPattern, Quantifier, SpatialOperand, TermExpr,
};

/// `manifests` tell which words are adjectives: `red, mug` must not become `red mug`.
pub(crate) fn format_query(expr: &Expr, manifests: &[Manifest]) -> String {
    let format = |expr: &Expr| format_query(expr, manifests);
    match expr {
        Expr::Or { branches, .. } => {
            let branches: Vec<String> = branches.iter().map(format).collect();
            branches.join(" | ")
        }
        Expr::And { items, .. } => {
            let mut out = String::new();
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    let folds = is_adjective(&items[i - 1], manifests);
                    out.push_str(if folds { ", " } else { " " });
                }
                match item {
                    Expr::Or { .. } => out.push_str(&format!("({})", format(item))),
                    _ => out.push_str(&format(item)),
                }
            }
            out
        }
        Expr::Not { inner, .. } => {
            let is_plain = match inner.as_ref() {
                Expr::Ocr(_) | Expr::Group { .. } => true,
                Expr::Term(term) => term.attrs.is_empty(),
                // The minus binds to the relation, but an adjective in front of it would take the minus alone.
                Expr::Spatial { lhs, rhs, .. } => !has_adjectives(lhs) && !has_adjectives(rhs),
                _ => false,
            };
            if is_plain {
                format!("-{}", format(inner))
            } else {
                format!("-({})", format(inner))
            }
        }
        Expr::Spatial {
            lhs, relation, rhs, ..
        } => format!("{} {relation} {}", format_operand(lhs), format_operand(rhs)),
        Expr::Term(term) => format_term(term),
        Expr::Ocr(ocr) => format_ocr(ocr),
        Expr::Group {
            inner,
            quantifier,
            anchors,
            ..
        } => {
            let mut out = format!("({})", format(inner));
            push_suffixes(&mut out, None, *quantifier, anchors);
            out
        }
    }
}

fn is_adjective(expr: &Expr, manifests: &[Manifest]) -> bool {
    let Expr::Term(term) = expr else {
        return false;
    };
    let is_bare = term.prefix.is_none()
        && term.attrs.is_empty()
        && term.confidence.is_none()
        && term.quantifier.is_none()
        && term.anchors.is_empty();
    let declares = |role: Role| known_spelling(manifests, &term.name, |m| m.role == role).is_some();
    is_bare && declares(Role::Enricher) && !declares(Role::Detector)
}

fn has_adjectives(operand: &SpatialOperand) -> bool {
    matches!(operand, SpatialOperand::Term(term) if !term.attrs.is_empty())
}

fn format_operand(operand: &SpatialOperand) -> String {
    match operand {
        SpatialOperand::Term(term) => format_term(term),
        SpatialOperand::Ocr(ocr) => format_ocr(ocr),
    }
}

pub(crate) fn format_term(term: &TermExpr) -> String {
    let mut out = String::new();
    for attr in &term.attrs {
        out.push_str(attr);
        out.push(' ');
    }
    if let Some(prefix) = &term.prefix {
        out.push_str(prefix);
        out.push(':');
    }
    if term.quoted {
        out.push_str(&quote(&term.name));
    } else {
        out.push_str(&term.name);
    }
    push_suffixes(&mut out, term.confidence, term.quantifier, &term.anchors);
    out
}

pub(crate) fn format_ocr(ocr: &OcrExpr) -> String {
    let mut out = match &ocr.pattern {
        OcrPattern::Literal(text) => format!("text:{}", quote(text)),
        OcrPattern::Regex(pattern) => format!("text:/{}/", pattern.replace('/', r"\/")),
    };
    push_suffixes(&mut out, ocr.confidence, ocr.quantifier, &ocr.anchors);
    out
}

fn push_suffixes(
    out: &mut String,
    confidence: Option<f32>,
    quantifier: Option<Quantifier>,
    anchors: &[FrameAnchor],
) {
    if let Some(confidence) = confidence {
        let _ = write!(out, "~{confidence}");
    }
    if let Some(quantifier) = quantifier {
        let _ = write!(out, "{quantifier}");
    }
    for anchor in anchors {
        let _ = write!(out, " {anchor}");
    }
}

fn quote(text: &str) -> String {
    let escaped = text
        .replace('\\', r"\\")
        .replace('"', "\\\"")
        .replace('\n', r"\n")
        .replace('\t', r"\t");
    format!("\"{escaped}\"")
}

#[cfg(test)]
mod tests {
    use picgrep_dsl::parse_query;
    use picgrep_registry::starter::load_embedded_manifests;

    use super::*;

    #[test]
    fn a_written_query_parses_to_the_same_query() {
        let manifests = load_embedded_manifests();
        for query in [
            "-blur person{3,}",
            "person{2} @top",
            "cat+ dog* bird?",
            "(cat | dog){2} @left",
            "cat~0.7{2,4}",
            "person~0.855",
            r"text:/INV\-\d+/~0.5{2} @bottom",
            r"text:/a\/b/",
            r#"text:"a \"b\" c\\d\ne""#,
            r#"clip:"a \"red\" car"~0.3"#,
            r#"-text:"Draft" invoice"#,
            "red, mug",
            "-cat on sofa",
            "-(cat dog)",
            "(cat | dog) -(bird | horse)",
            r#"text:"Exit" @top near person"#,
            "smiling:person | yolo:cat",
        ] {
            let parsed = parse_query(query).unwrap();
            assert_eq!(format_query(&parsed, &manifests), query);
        }
    }
}
