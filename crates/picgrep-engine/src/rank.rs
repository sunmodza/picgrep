//! Ranking of results: `--top N` with open-vocabulary prompts, and `--similar`.

use picgrep_core::Role;
use picgrep_dsl::{
    evaluate_partial, EvalContext, Quantifier, ResolvedExpr, ResolvedQuery, ResolvedTerm, TriBool,
};

use crate::{MatchRecord, SearchOptions};

impl SearchOptions {
    /// Applies `--top` and `--limit`. Call it after setting `invert_match` and `similarity_ref`.
    ///
    /// Returns `Some(n)` when the results are ranked: then the search visits every image, and the caller passes
    /// the collected records and `n` to [`rank_records`]. Otherwise the search itself stops after the first matches.
    pub fn set_result_limits(
        &mut self,
        query: &ResolvedQuery,
        top: Option<usize>,
        limit: Option<usize>,
    ) -> Option<usize> {
        self.open_vocab_rank_mode =
            self.similarity_ref.is_none() && top.is_some() && can_rank(query, self.invert_match);
        let keep = match (top, limit) {
            (Some(top), Some(limit)) => Some(top.min(limit)),
            (top, limit) => top.or(limit),
        };
        if self.open_vocab_rank_mode || self.similarity_ref.is_some() {
            let keep = keep.unwrap_or(10);
            self.limit = (keep == 0).then_some(0);
            Some(keep)
        } else {
            self.limit = keep;
            None
        }
    }
}

/// Returns `true` if the matches can be ranked by an open-vocabulary prompt that they should fit.
/// A prompt that is only excluded (`-clip:"a cat"`, `clip:"a cat"{0}`, `--invert-match`) gives no order.
pub fn can_rank(query: &ResolvedQuery, invert_match: bool) -> bool {
    !invert_match && has_wanted_prompt(&query.expr)
}

/// Sorts by similarity, best first, and keeps the first `keep` records. Records without a score come last.
pub fn rank_records(records: &mut Vec<MatchRecord>, keep: usize) {
    let score = |r: &MatchRecord| r.similarity_score.unwrap_or(f32::NEG_INFINITY);
    records.sort_by(|a, b| {
        score(b)
            .total_cmp(&score(a))
            .then_with(|| a.path.cmp(&b.path))
    });
    records.truncate(keep);
}

/// `{0}`, `?` and `*` accept images without the object, so they do not ask for it.
fn asks_for_presence(quantifier: Quantifier) -> bool {
    quantifier.matches(1) && !quantifier.matches(0)
}

fn is_wanted_prompt(term: &ResolvedTerm) -> bool {
    term.role == Role::OpenVocab && asks_for_presence(term.quantifier)
}

fn is_positive_group(quantifier: Option<Quantifier>) -> bool {
    quantifier.map_or(true, asks_for_presence)
}

fn has_wanted_prompt(expr: &ResolvedExpr) -> bool {
    match expr {
        ResolvedExpr::Term(t) => is_wanted_prompt(t),
        ResolvedExpr::And { items } | ResolvedExpr::Or { branches: items } => {
            items.iter().any(has_wanted_prompt)
        }
        ResolvedExpr::Group { inner, quantifier } => {
            is_positive_group(*quantifier) && has_wanted_prompt(inner)
        }
        ResolvedExpr::Not { .. } | ResolvedExpr::Ocr(_) | ResolvedExpr::Spatial { .. } => false,
    }
}

/// Lets every image pass the wanted prompts, because ranking decides between them. A threshold that the query
/// sets stays, and so does the one of an excluded prompt.
pub(crate) fn lower_thresholds(expr: &mut ResolvedExpr) {
    match expr {
        ResolvedExpr::Term(t) => {
            if is_wanted_prompt(t) && !t.explicit_confidence {
                t.conf_threshold = 0.0;
            }
        }
        ResolvedExpr::And { items } => items.iter_mut().for_each(lower_thresholds),
        ResolvedExpr::Or { branches } => {
            // In `cat | clip:"a dog"` the prompt would otherwise accept every photo without a cat.
            if branches.iter().all(has_only_prompts) {
                branches.iter_mut().for_each(lower_thresholds);
            }
        }
        ResolvedExpr::Group { inner, quantifier } => {
            if is_positive_group(*quantifier) {
                lower_thresholds(inner);
            }
        }
        ResolvedExpr::Not { .. } | ResolvedExpr::Ocr(_) | ResolvedExpr::Spatial { .. } => {}
    }
}

fn has_only_prompts(expr: &ResolvedExpr) -> bool {
    match expr {
        ResolvedExpr::Term(t) => is_wanted_prompt(t),
        ResolvedExpr::And { items } | ResolvedExpr::Or { branches: items } => {
            items.iter().all(has_only_prompts)
        }
        ResolvedExpr::Group { inner, quantifier } => {
            is_positive_group(*quantifier) && has_only_prompts(inner)
        }
        ResolvedExpr::Not { .. } | ResolvedExpr::Ocr(_) | ResolvedExpr::Spatial { .. } => false,
    }
}

/// How well an image fits the wanted prompts: the worst one of an AND, the best one of an OR.
pub(crate) fn score(expr: &ResolvedExpr, ctx: &EvalContext) -> Option<f32> {
    match expr {
        ResolvedExpr::Term(t) if is_wanted_prompt(t) => {
            let tags = &ctx.get(&t.package_id)?.scene_tags;
            tags.iter()
                .filter(|tag| tag.tag == t.canonical_name)
                .map(|tag| tag.conf)
                .reduce(f32::max)
        }
        ResolvedExpr::And { items } => items.iter().filter_map(|i| score(i, ctx)).reduce(f32::min),
        ResolvedExpr::Or { branches } => {
            let is_false = |b: &ResolvedExpr| evaluate_partial(b, ctx).verdict == TriBool::False;
            let best = |skip_false: bool| {
                branches
                    .iter()
                    .filter(|b| !(skip_false && is_false(b)))
                    .filter_map(|b| score(b, ctx))
                    .reduce(f32::max)
            };
            // A photo that matches only through `cat` in `cat | clip:"a dog"` still gets a place in the order.
            best(true).or_else(|| best(false))
        }
        ResolvedExpr::Group { inner, quantifier } if is_positive_group(*quantifier) => {
            score(inner, ctx)
        }
        _ => None,
    }
}
