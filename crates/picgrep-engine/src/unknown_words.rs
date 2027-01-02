//! Words that no pack knows can still be adjectives or objects. In `red forklift` the color belongs to the forklift, and
//! `dancing cat{0}` allows cats that do not dance. A pre-filter must not read such words as if they stood alone.

use picgrep_core::{Manifest, Role};
use picgrep_dsl::{known_spelling, AndSeparator, Expr, SpatialOperand, TermExpr};

/// What the text before `:` means to the catalog.
pub(crate) enum Prefix {
    None,
    Namespace(String),
    Attribute(String),
    /// `clip:`, `semantic:` or the namespace of an open-vocabulary pack.
    Prompt,
}

#[derive(Clone, Copy)]
pub(crate) struct Words<'m> {
    /// Every installed or available pack.
    pub(crate) catalog: &'m [Manifest],
}

impl Words<'_> {
    pub(crate) fn read_prefix(&self, term: &TermExpr) -> Prefix {
        let Some(prefix) = &term.prefix else {
            return Prefix::None;
        };
        let declares = |ns: &str| {
            let in_ns = |m: &&Manifest| m.namespace() == ns || m.id == ns;
            let mut packs = self.catalog.iter().filter(in_ns).peekable();
            let exists = packs.peek().is_some();
            (exists, packs.all(|m| m.role == Role::OpenVocab))
        };
        for ns in [prefix.clone(), prefix.to_ascii_lowercase()] {
            match declares(&ns) {
                _ if matches!(ns.as_str(), "clip" | "semantic") => return Prefix::Prompt,
                (true, true) => return Prefix::Prompt,
                (true, false) => return Prefix::Namespace(ns),
                (false, _) => {}
            }
        }
        Prefix::Attribute(prefix.clone())
    }

    /// Joins adjectives to a following object that no pack knows, as [`picgrep_dsl::normalize_expr`] does for known
    /// objects. Use it before that function, which moves anchors.
    pub(crate) fn join_adjectives(&self, expr: &Expr) -> Expr {
        let mut expr = expr.clone();
        self.join_in(&mut expr);
        expr
    }

    fn join_in(&self, expr: &mut Expr) {
        match expr {
            Expr::And {
                items, separators, ..
            } => {
                items.iter_mut().for_each(|item| self.join_in(item));
                // Right to left, so that every adjective of `small red forklift` reaches the object.
                for i in (1..items.len()).rev() {
                    if separators.get(i - 1) != Some(&AndSeparator::Whitespace) {
                        continue;
                    }
                    let (before, after) = items.split_at_mut(i);
                    match self.join_pair(&mut before[i - 1], &mut after[0]) {
                        Joined::Left => items.remove(i - 1),
                        Joined::Right => items.remove(i),
                        Joined::Nothing => continue,
                    };
                    separators.remove(i - 1);
                }
                if items.len() == 1 {
                    *expr = items.remove(0);
                }
            }
            Expr::Or { branches, .. } => branches.iter_mut().for_each(|b| self.join_in(b)),
            Expr::Not { inner, .. } | Expr::Group { inner, .. } => self.join_in(inner),
            Expr::Term(_) | Expr::Ocr(_) | Expr::Spatial { .. } => {}
        }
    }

    /// Tells which of the two is now part of the other one.
    fn join_pair(&self, left: &mut Expr, right: &mut Expr) -> Joined {
        match (left, right) {
            // `red forklift`, `red forklift on sofa`
            (
                Expr::Term(adjective),
                Expr::Term(object)
                | Expr::Spatial {
                    lhs: SpatialOperand::Term(object),
                    ..
                },
            ) if self.is_adjective(adjective) && self.is_unknown_object(object) => {
                describe(object, adjective);
                Joined::Left
            }
            // `cat on red forklift`
            (
                Expr::Spatial {
                    rhs: SpatialOperand::Term(target),
                    ..
                },
                Expr::Term(object),
            ) if self.is_adjective(target) && self.is_unknown_object(object) => {
                describe(object, target);
                *target = object.clone();
                Joined::Right
            }
            _ => Joined::Nothing,
        }
    }

    fn knows(&self, name: &str, accepts: impl Fn(&Manifest) -> bool) -> bool {
        known_spelling(self.catalog, name, accepts).is_some()
    }

    /// The same rule as in picgrep-dsl: an enricher declares the plain word, and no detector does.
    fn is_adjective(&self, term: &TermExpr) -> bool {
        is_plain(term)
            && term.attrs.is_empty()
            && term.anchors.len() == term.leading_anchors
            && self.knows(&term.name, |m| m.role == Role::Enricher)
            && !self.knows(&term.name, |m| m.role == Role::Detector)
    }

    /// Whether the term may be an object that the packs cannot find.
    fn is_unknown_object(&self, term: &TermExpr) -> bool {
        if term.quoted {
            return false;
        }
        match self.read_prefix(term) {
            Prefix::None => !self.knows(&term.name, |_| true),
            Prefix::Prompt => false,
            Prefix::Namespace(ns) => !self.knows(&term.name, |m| m.namespace() == ns || m.id == ns),
            Prefix::Attribute(attr) => {
                let is_attribute =
                    |m: &Manifest| matches!(m.role, Role::Enricher | Role::Classifier);
                !self.knows(&attr, is_attribute) || !self.knows(&term.name, |_| true)
            }
        }
    }

    /// Whether the last word of `left` is unknown and could be an adjective of `right`.
    pub(crate) fn may_describe(&self, left: &Expr, right: &Expr) -> bool {
        let (word, object) = match (left, right) {
            (
                Expr::Term(word),
                Expr::Term(object)
                | Expr::Spatial {
                    lhs: SpatialOperand::Term(object),
                    ..
                },
            )
            | (
                Expr::Spatial {
                    rhs: SpatialOperand::Term(word),
                    ..
                },
                Expr::Term(object),
            ) => (word, object),
            _ => return false,
        };
        // Anchors say nothing here: those of a group have already moved to the word.
        is_plain(word) && !object.quoted && !self.knows(&word.name, |_| true)
    }
}

enum Joined {
    Left,
    Right,
    Nothing,
}

/// Neither a prefix nor a suffix, except anchors.
fn is_plain(term: &TermExpr) -> bool {
    term.prefix.is_none() && !term.quoted && term.confidence.is_none() && term.quantifier.is_none()
}

fn describe(object: &mut TermExpr, adjective: &TermExpr) {
    object.attrs.insert(0, adjective.name.clone());
    let anchors = adjective.anchors.iter().copied();
    object.anchors.splice(0..0, anchors);
    object.leading_anchors += adjective.anchors.len();
    object.span = adjective.span.merge(object.span);
}
