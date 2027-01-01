//! Vocabulary lookup and the rules that pick one pack when several installed packs fit.
//!
//! The scope checker, the query advisor, `picgrep vocab` and the TUI share these rules, so they agree about a query.

use picgrep_core::{Manifest, Role};

use crate::ast::TermExpr;

/// Packs the user prefers when several installed packs can answer the same kind of clause (package IDs).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PackPreferences {
    /// Pack for `text:` clauses, e.g. `ocr/server`.
    pub ocr: Option<String>,
    /// Pack for open-vocabulary prompts, e.g. `clip/siglip2`.
    pub open_vocab: Option<String>,
}

/// The pack picked for an OCR or open-vocabulary clause, with every pack that could have been picked.
#[derive(Debug, Clone, PartialEq)]
pub struct PackChoice<'m> {
    pub chosen: &'m Manifest,
    pub candidates: Vec<&'m Manifest>,
}

impl<'m> PackChoice<'m> {
    fn new(candidates: Vec<&'m Manifest>, preferred: Option<&str>) -> Option<Self> {
        let chosen = candidates
            .iter()
            .find(|m| Some(m.id.as_str()) == preferred)
            .or_else(|| candidates.first())
            .copied()?;
        Some(Self { chosen, candidates })
    }
}

/// Picks the pack for `text:` clauses: the preferred one if it is listed, else the first.
pub fn choose_ocr_pack<'m>(
    manifests: impl IntoIterator<Item = &'m Manifest>,
    prefs: &PackPreferences,
) -> Option<PackChoice<'m>> {
    let candidates = manifests
        .into_iter()
        .filter(|m| m.role == Role::Ocr)
        .collect();
    PackChoice::new(candidates, prefs.ocr.as_deref())
}

/// Picks the pack for an open-vocabulary prompt: the preferred one if it fits, else the first.
///
/// `namespace` is the prefix the user wrote. `None` (a bare word) and `semantic` accept every open-vocabulary pack.
/// `clip` does too when no open-vocabulary pack has that namespace.
/// For a tag that some packs list (`outdoor`), give those packs first: they win when no preference applies.
pub fn choose_open_vocab_pack<'m>(
    manifests: impl IntoIterator<Item = &'m Manifest>,
    namespace: Option<&str>,
    prefs: &PackPreferences,
) -> Option<PackChoice<'m>> {
    let all: Vec<&Manifest> = manifests
        .into_iter()
        .filter(|m| m.role == Role::OpenVocab)
        .collect();
    let candidates = match namespace {
        None | Some("semantic") => all,
        Some(ns) => {
            let in_ns: Vec<&Manifest> = all
                .iter()
                .copied()
                .filter(|m| in_namespace(m, ns))
                .collect();
            if in_ns.is_empty() && ns == "clip" {
                all
            } else {
                in_ns
            }
        }
    };
    PackChoice::new(candidates, prefs.open_vocab.as_deref())
}

/// Narrows the packs that declare one term to those the user has to choose between.
///
/// One element means the query compiler uses that pack. More than one means the bare term is ambiguous (`E104`).
/// 1. Packs that share a namespace and role (`yolo/coco`, `yolo/coco-nano`) are size variants: one is kept.
/// 2. When only detectors remain, exactly one real object detector wins over pose and segmentation packs.
pub fn narrow_candidates<'m>(candidates: &[&'m Manifest]) -> Vec<&'m Manifest> {
    let kept = one_pack_per_namespace(candidates);
    if kept.len() > 1 && kept.iter().all(|m| m.role == Role::Detector) {
        let object_detectors: Vec<&Manifest> = kept
            .iter()
            .copied()
            .filter(|m| matches!(m.runner.as_str(), "onnx-yolo" | "onnx-detr"))
            .collect();
        if object_detectors.len() == 1 {
            return object_detectors;
        }
    }
    kept
}

/// Keeps one candidate per namespace and role: the shortest package ID (`yolo/coco` before `yolo/coco-nano`),
/// then the cheapest, then the first alphabetically.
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

/// Returns `true` if the runner of this pack adds attributes to each detected object.
/// The whole-image tags of such a pack say nothing about a single object.
pub fn enriches_crops(manifest: &Manifest) -> bool {
    matches!(manifest.runner.as_str(), "builtin/color" | "onnx-enricher")
}

/// Returns `true` if `namespace` (`yolo`) or the full package ID names this pack.
pub(crate) fn in_namespace(manifest: &Manifest, namespace: &str) -> bool {
    manifest.namespace() == namespace || manifest.id == namespace
}

/// Like [`in_namespace`], but `None` accepts every pack.
pub(crate) fn accepts_namespace(manifest: &Manifest, namespace: Option<&str>) -> bool {
    match namespace {
        Some(ns) => in_namespace(manifest, ns),
        None => true,
    }
}

/// The spelling of `name` that the accepted packs declare: exactly as written, else in ASCII lower case.
///
/// Exact matches win, so custom packs with upper-case labels stay reachable. Open-vocabulary packs only match
/// exactly, because their text is a prompt that must not be changed.
pub fn known_spelling(
    manifests: &[Manifest],
    name: &str,
    accepts: impl Fn(&Manifest) -> bool,
) -> Option<String> {
    if manifests
        .iter()
        .any(|m| accepts(m) && m.supports_term(name))
    {
        return Some(name.to_string());
    }
    let lower = name.to_ascii_lowercase();
    manifests
        .iter()
        .any(|m| m.role != Role::OpenVocab && accepts(m) && m.supports_term(&lower))
        .then_some(lower)
}

/// What the text before `:` in `prefix:name` means.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Prefix {
    /// A package namespace in its installed spelling, or `clip` / `semantic` when an open-vocabulary pack exists.
    Namespace(String),
    /// An attribute of the object (`smiling:person`).
    Attribute,
}

/// Term lookups over the installed manifests.
#[derive(Clone, Copy)]
pub(crate) struct Vocab<'m> {
    pub manifests: &'m [Manifest],
}

impl Vocab<'_> {
    pub fn classify_prefix(&self, prefix: &str) -> Option<Prefix> {
        let has_open_vocab = self.manifests.iter().any(|m| m.role == Role::OpenVocab);
        for spelling in [prefix.to_string(), prefix.to_ascii_lowercase()] {
            if self.manifests.iter().any(|m| in_namespace(m, &spelling))
                || (has_open_vocab && matches!(spelling.as_str(), "clip" | "semantic"))
            {
                return Some(Prefix::Namespace(spelling));
            }
            if self
                .manifests
                .iter()
                .any(|m| is_attribute_pack(m) && m.supports_term(&spelling))
            {
                return Some(Prefix::Attribute);
            }
        }
        None
    }

    /// Returns `true` if a bare `name` can only be an adjective: an enricher declares it and no detector does.
    pub fn is_adjective(&self, name: &str) -> bool {
        let relevant = |m: &Manifest| matches!(m.role, Role::Enricher | Role::Detector);
        known_spelling(self.manifests, name, relevant).is_some_and(|name| {
            !self
                .manifests
                .iter()
                .any(|m| m.role == Role::Detector && m.supports_term(&name))
        })
    }

    /// Returns `true` if `term` names an object class that an installed detector can find.
    pub fn is_detector_term(&self, term: &TermExpr) -> bool {
        if term.quoted {
            return false;
        }
        let namespace = match term.prefix.as_deref().map(|p| self.classify_prefix(p)) {
            None | Some(Some(Prefix::Attribute)) => None,
            Some(Some(Prefix::Namespace(ns))) => Some(ns),
            Some(None) => return false,
        };
        known_spelling(self.manifests, &term.name, |m| {
            m.role == Role::Detector && accepts_namespace(m, namespace.as_deref())
        })
        .is_some()
    }
}

/// Roles that can provide an attribute such as `red` in `red mug`.
pub(crate) fn is_attribute_pack(manifest: &Manifest) -> bool {
    matches!(manifest.role, Role::Enricher | Role::Classifier)
}
