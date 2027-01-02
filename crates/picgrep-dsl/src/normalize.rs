//! Rewrites a parsed query into the form that is resolved against packs: adjectives join their object and
//! group anchors move to the objects inside the group.

use picgrep_core::{FrameAnchor, Manifest};

use crate::ast::{AndSeparator, Expr, SpatialOperand, TermExpr};
use crate::vocab::Vocab;

/// Folds adjectives onto the object that follows (`red mug`, `gray pink cat`, `cat on red sofa`) and pushes the
/// anchors of a group down to the objects inside it. The result has no anchors on groups.
///
/// In a spatial relation the anchor applies to the subject: `(cat on sofa) @top` means `cat @top on sofa`.
pub fn normalize_expr(expr: &Expr, manifests: &[Manifest]) -> Expr {
    // Fold first: `(red mug) @top` must put the anchor on the mug, not on `red`.
    push_group_anchors(fold_attributes(expr, Vocab { manifests }), &[])
}

fn fold_attributes(expr: &Expr, vocab: Vocab<'_>) -> Expr {
    match expr {
        Expr::And {
            items,
            separators,
            span,
        } => {
            // Right to left, so a run of adjectives (`gray pink cat`) joins the object one by one.
            let mut out: Vec<Expr> = Vec::with_capacity(items.len());
            let mut out_seps: Vec<AndSeparator> = Vec::with_capacity(separators.len());
            for (i, item) in items.iter().enumerate().rev() {
                let mut item = fold_attributes(item, vocab);
                let separator = separators.get(i).copied();
                if separator == Some(AndSeparator::Whitespace) {
                    if let (Expr::Term(adjective), Some(next)) = (&item, out.last_mut()) {
                        if attach_adjective(next, adjective, vocab) {
                            continue;
                        }
                    }
                    if complete_spatial_target(&mut item, &mut out, vocab) {
                        // The separator after the removed object now follows this item.
                        out.push(item);
                        continue;
                    }
                }
                if !out.is_empty() {
                    out_seps.push(separator.unwrap_or(AndSeparator::Explicit));
                }
                out.push(item);
            }
            out.reverse();
            out_seps.reverse();

            if out.len() == 1 {
                out.remove(0)
            } else {
                Expr::And {
                    items: out,
                    separators: out_seps,
                    span: *span,
                }
            }
        }
        Expr::Or { branches, span } => Expr::Or {
            branches: branches.iter().map(|b| fold_attributes(b, vocab)).collect(),
            span: *span,
        },
        Expr::Not { inner, span } => Expr::Not {
            inner: Box::new(fold_attributes(inner, vocab)),
            span: *span,
        },
        Expr::Group {
            inner,
            quantifier,
            anchors,
            span,
        } => Expr::Group {
            inner: Box::new(fold_attributes(inner, vocab)),
            quantifier: *quantifier,
            anchors: anchors.clone(),
            span: *span,
        },
        other => other.clone(),
    }
}

/// A plain colour or other enricher word that can join the object after it. A leading anchor (`@center red mug`)
/// is allowed because it moves to the object. In `red @center mug` the anchor belongs to `red`, which is an error.
pub(crate) fn is_bare_adjective(term: &TermExpr, vocab: Vocab<'_>) -> bool {
    term.prefix.is_none()
        && term.attrs.is_empty()
        && term.confidence.is_none()
        && term.quantifier.is_none()
        && term.anchors.len() == term.leading_anchors
        && vocab.is_adjective(&term.name)
}

/// The object that an adjective before `expr` describes: the term itself or the subject of a relation.
pub(crate) fn leading_object<'e>(expr: &'e Expr, vocab: Vocab<'_>) -> Option<&'e TermExpr> {
    match expr {
        Expr::Term(t)
        | Expr::Spatial {
            lhs: SpatialOperand::Term(t),
            ..
        } => vocab.is_detector_term(t).then_some(t),
        _ => None,
    }
}

fn attach_adjective(target: &mut Expr, adjective: &TermExpr, vocab: Vocab<'_>) -> bool {
    if !is_bare_adjective(adjective, vocab) || leading_object(target, vocab).is_none() {
        return false;
    }
    match target {
        Expr::Term(object) => merge_adjective(object, adjective),
        Expr::Spatial {
            lhs: SpatialOperand::Term(object),
            span,
            ..
        } => {
            merge_adjective(object, adjective);
            *span = adjective.span.merge(*span);
        }
        _ => return false,
    }
    true
}

/// Turns `cat on red` followed by `sofa` into `cat on red:sofa`. Only a plain object completes the relation:
/// `cat on red sofa left-of lamp` stays an error because the sofa would belong to two relations.
fn complete_spatial_target(item: &mut Expr, following: &mut Vec<Expr>, vocab: Vocab<'_>) -> bool {
    let Expr::Spatial {
        rhs: SpatialOperand::Term(target),
        span,
        ..
    } = item
    else {
        return false;
    };
    if !is_bare_adjective(target, vocab) {
        return false;
    }
    match following.pop() {
        Some(Expr::Term(mut object)) if vocab.is_detector_term(&object) => {
            merge_adjective(&mut object, target);
            *span = span.merge(object.span);
            *target = object;
            true
        }
        Some(other) => {
            following.push(other);
            false
        }
        None => false,
    }
}

fn merge_adjective(object: &mut TermExpr, adjective: &TermExpr) {
    object.attrs.insert(0, adjective.name.clone());
    object
        .anchors
        .splice(0..0, adjective.anchors.iter().copied());
    object.leading_anchors += adjective.anchors.len();
    object.span = adjective.span.merge(object.span);
}

fn push_group_anchors(expr: Expr, inherited: &[FrameAnchor]) -> Expr {
    let push_all = |exprs: Vec<Expr>| -> Vec<Expr> {
        exprs
            .into_iter()
            .map(|e| push_group_anchors(e, inherited))
            .collect()
    };
    match expr {
        Expr::Or { branches, span } => Expr::Or {
            branches: push_all(branches),
            span,
        },
        Expr::And {
            items,
            separators,
            span,
        } => Expr::And {
            items: push_all(items),
            separators,
            span,
        },
        Expr::Not { inner, span } => Expr::Not {
            inner: Box::new(push_group_anchors(*inner, inherited)),
            span,
        },
        Expr::Spatial {
            mut lhs,
            relation,
            rhs,
            span,
        } => {
            match &mut lhs {
                SpatialOperand::Term(t) => add_anchors(&mut t.anchors, inherited),
                SpatialOperand::Ocr(o) => add_anchors(&mut o.anchors, inherited),
            }
            Expr::Spatial {
                lhs,
                relation,
                rhs,
                span,
            }
        }
        Expr::Term(mut t) => {
            add_anchors(&mut t.anchors, inherited);
            Expr::Term(t)
        }
        Expr::Ocr(mut o) => {
            add_anchors(&mut o.anchors, inherited);
            Expr::Ocr(o)
        }
        Expr::Group {
            inner,
            quantifier,
            anchors,
            span,
        } => {
            let mut all = inherited.to_vec();
            add_anchors(&mut all, &anchors);
            Expr::Group {
                inner: Box::new(push_group_anchors(*inner, &all)),
                quantifier,
                anchors: Vec::new(),
                span,
            }
        }
    }
}

fn add_anchors(anchors: &mut Vec<FrameAnchor>, more: &[FrameAnchor]) {
    for anchor in more {
        if !anchors.contains(anchor) {
            anchors.push(*anchor);
        }
    }
}
