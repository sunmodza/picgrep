use std::collections::{BTreeMap, BTreeSet};

use picgrep_core::{FrameAnchor, Manifest, Role, SpatialRelation};
use picgrep_dsl::{
    choose_ocr_pack, choose_open_vocab_pack, known_spelling, narrow_candidates, PackPreferences,
};

/// Autocomplete suggestion rendered in interactive mode (`picgrep -i`, FR-3.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Suggestion {
    /// Text inserted when accepting the suggestion.
    pub insert_text: String,
    /// Display label in the popup list.
    pub label: String,
    /// Structured metadata badge, e.g. `[yolo/coco · detector · medium]` or `[open-vocab · slower]`.
    pub badge: String,
    /// Optional alias / collision / usage note.
    pub detail: Option<String>,
}

/// Computes context-aware autocomplete suggestions derived strictly from installed `Manifest`s.
pub fn suggest(query: &str, cursor: usize, manifests: &[Manifest]) -> Vec<Suggestion> {
    suggest_with(query, cursor, manifests, &PackPreferences::default())
}

/// [`suggest`] with the user's preferred packs, so the badges name the packs that will run.
pub fn suggest_with(
    query: &str,
    cursor: usize,
    manifests: &[Manifest],
    prefs: &PackPreferences,
) -> Vec<Suggestion> {
    let prefix = &query[..cursor.min(query.len())];

    // Identify the active token being typed and the preceding completed token.
    let context = Context::new(prefix);
    if context.in_literal {
        return Vec::new();
    }
    let current_raw = &prefix[context.token_start..];
    let neg_prefix = if current_raw.starts_with('-') {
        "-"
    } else {
        ""
    };
    let current = current_raw.strip_prefix('-').unwrap_or(current_raw);

    // 1. Frame anchor suggestions after `@`
    if let Some(anchor_prefix) = current.strip_prefix('@') {
        return FrameAnchor::ALL
            .iter()
            .filter(|a| a.as_str().starts_with(anchor_prefix))
            .map(|a| {
                let text = format!("@{}", a.as_str());
                Suggestion {
                    insert_text: format!("{neg_prefix}{text}"),
                    label: text,
                    badge: "[anchor · region]".into(),
                    detail: Some("frame region anchor".into()),
                }
            })
            .collect();
    }

    // 2. Namespace-scoped suggestions after `<ns>:`
    if let Some((ns, partial_name)) = current.split_once(':') {
        let in_namespace = |m: &Manifest| m.namespace() == ns || m.id == ns;
        if manifests.iter().any(in_namespace) {
            let mut out = Vec::new();
            for (term, packs) in packs_by_term(manifests.iter().filter(|m| in_namespace(m))) {
                if !matches!(match_rank(term, partial_name), Some(0 | 1)) {
                    continue;
                }
                for m in narrow_candidates(&packs) {
                    if m.resolve_alias(term) == term {
                        out.push(Suggestion {
                            insert_text: format!("{neg_prefix}{ns}:{term}"),
                            label: format!("{ns}:{term}"),
                            badge: pack_badge(m),
                            detail: None,
                        });
                    }
                }
            }
            return out;
        }
    }

    let mut suggestions = Vec::new();

    // 3. Spatial relation suggestions right after a detector noun (or OCR term) + whitespace!
    if let Some(prev) = context.prev_token {
        // A relation cannot be excluded, and it would replace the `-`.
        if neg_prefix.is_empty() && is_spatial_capable_token(prev, manifests) {
            for rel in SpatialRelation::ALL {
                if current.is_empty() || rel.as_str().starts_with(current) {
                    suggestions.push(Suggestion {
                        insert_text: rel.as_str().to_string(),
                        label: rel.as_str().to_string(),
                        badge: "[spatial · relation]".into(),
                        detail: Some(format!("spatial relation after `{prev}`")),
                    });
                }
            }
        }
    }

    // 4. OCR predicate suggestion when an OCR package is installed
    if let Some(ocr) = choose_ocr_pack(manifests, prefs) {
        if current.is_empty() || "text:".starts_with(current) {
            suggestions.push(Suggestion {
                insert_text: format!("{neg_prefix}text:\"\""),
                label: "text:\"...\"".into(),
                badge: pack_badge(ocr.chosen),
                detail: Some("OCR literal substring or `/regex/` match".into()),
            });
        }
    }

    // 5. Installed vocabulary + alias suggestions with collision detection
    let mut vocab_matches = Vec::new();
    for (term, packs) in packs_by_term(manifests) {
        let is_term = packs.iter().any(|m| m.resolve_alias(term) == term);
        let Some(rank) = match_rank(term, current) else {
            continue;
        };
        if !is_term && (current.is_empty() || rank > 1) {
            continue;
        }
        let chosen = packs_to_offer(&packs, manifests, prefs);
        let is_collision = chosen.len() > 1;
        for m in chosen {
            let canonical = m.resolve_alias(term);
            let (insert_text, detail) = if is_collision {
                let scoped = format!("{}:{term}", m.namespace());
                let detail = format!("collision across models; inserts `{scoped}`");
                (format!("{neg_prefix}{scoped}"), Some(detail))
            } else {
                let detail = (canonical != term).then(|| format!("alias for `{canonical}`"));
                (format!("{neg_prefix}{term}"), detail)
            };
            let label = if canonical == term {
                term.to_string()
            } else {
                format!("{term} -> {canonical}")
            };
            vocab_matches.push((
                rank,
                m.cost,
                Suggestion {
                    insert_text,
                    label,
                    badge: pack_badge(m),
                    detail,
                },
            ));
        }
    }

    vocab_matches.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.label.cmp(&b.2.label))
    });
    let had_vocab_match = !vocab_matches.is_empty();
    suggestions.extend(vocab_matches.into_iter().map(|(_, _, s)| s));

    // 6. Open-vocab fallback tag `[open-vocab · slower]` when term is out-of-vocab and OpenVocab model is installed
    if is_word(current) && !had_vocab_match && suggestions.is_empty() {
        if let Some(ov) = choose_open_vocab_pack(manifests, None, prefs) {
            suggestions.push(Suggestion {
                insert_text: format!("{neg_prefix}{current}"),
                label: current.to_string(),
                badge: "[open-vocab · slower]".into(),
                detail: Some(format!("zero-shot fallback via `{}`", ov.chosen.id)),
            });
        }
    }

    suggestions
}

/// Applies a selected suggestion by replacing the word around `cursor`, but not its suffix (`{2}`, `~0.7`, `@top`)
/// and not a quoted text or regex after it. Returns `(new_query, new_cursor)`.
pub fn apply_suggestion(query: &str, cursor: usize, suggestion: &Suggestion) -> (String, usize) {
    let (before, after) = query.split_at(cursor.min(query.len()));
    let token_start = Context::new(before).token_start;
    let rest = word_len(after);
    let literal_follows = after[rest..].starts_with(['"', '/']);
    let mut insert_text = suggestion.insert_text.as_str();
    let kept = if token_start == before.len() && (rest > 0 || literal_follows) {
        // The cursor is in front of a word, not in it: keep that word.
        format!(" {after}")
    } else if !literal_follows {
        after[rest..].to_string()
    } else if let Some(prefix) = insert_text.strip_suffix("\"\"") {
        // `text:""` takes over the text or regex that is already typed.
        insert_text = prefix;
        after[rest..].to_string()
    } else {
        format!(" {}", &after[rest..])
    };

    let mut out = format!("{}{insert_text}", &before[..token_start]);
    let new_cursor = out.len();
    out.push_str(&kept);
    (out, new_cursor)
}

/// Where the cursor stands, derived from the text before it.
#[derive(Default)]
struct Context<'q> {
    /// Start of the token that is being typed. The token is empty after a space or an operator.
    token_start: usize,
    /// The token before it, unless `(`, `|` or `,` separates the two.
    prev_token: Option<&'q str>,
    /// The cursor is inside `"..."` or `/.../`.
    in_literal: bool,
}

impl<'q> Context<'q> {
    fn new(prefix: &'q str) -> Self {
        let mut context = Self::default();
        let mut literals = LiteralTracker::default();
        let mut in_braces = false;
        for (i, c) in prefix.char_indices() {
            if literals.covers(c) {
                continue;
            }
            // The comma in `cat{1,3}` does not start a new word.
            in_braces = c == '{' || (in_braces && c != '}');
            if in_braces {
                continue;
            }
            if c.is_ascii_whitespace() {
                if context.token_start < i {
                    context.prev_token = Some(&prefix[context.token_start..i]);
                }
            } else if matches!(c, '(' | '|' | ',') {
                context.prev_token = None;
            } else {
                continue;
            }
            context.token_start = i + 1;
        }
        context.in_literal = literals.open.is_some();
        context
    }
}

/// Follows `"..."` and `/.../`, in which spaces and operators are plain text.
#[derive(Default)]
struct LiteralTracker {
    open: Option<char>,
    escaped: bool,
}

impl LiteralTracker {
    /// Takes the next character and returns `true` if it belongs to a literal, delimiters included.
    fn covers(&mut self, c: char) -> bool {
        match self.open {
            Some(_) if self.escaped => self.escaped = false,
            Some(_) if c == '\\' => self.escaped = true,
            Some(delimiter) if c == delimiter => self.open = None,
            Some(_) => {}
            None if matches!(c, '"' | '/') => self.open = Some(c),
            None => return false,
        }
        true
    }
}

/// Length of the word at the start of `text`, without a quoted text or regex and without the suffix that quantifiers,
/// confidences and anchors add.
fn word_len(text: &str) -> usize {
    let ends_word = |c: char| c.is_ascii_whitespace() || "()|,{~?+*@\"/".contains(c);
    text.find(ends_word).unwrap_or(text.len())
}

/// How well `name` completes the typed text, best first: it starts with it (0), starts with it in lower case (1)
/// or contains it (2). The query compiler tries the lower case too, so `Cat` means `cat` if no pack declares `Cat`.
fn match_rank(name: &str, typed: &str) -> Option<u8> {
    let lower = typed.to_ascii_lowercase();
    if name.starts_with(typed) {
        Some(0)
    } else if name.starts_with(&lower) {
        Some(1)
    } else {
        (name.contains(typed) || name.contains(&lower)).then_some(2)
    }
}

/// Returns `true` for text that the query language reads as one name.
fn is_word(text: &str) -> bool {
    !text.is_empty()
        && text
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
}

fn pack_badge(m: &Manifest) -> String {
    format!("[{} · {} · {}]", m.id, m.role, m.cost)
}

/// Every class, tag and alias with the packs that declare it.
fn packs_by_term<'m>(
    manifests: impl IntoIterator<Item = &'m Manifest>,
) -> BTreeMap<&'m str, Vec<&'m Manifest>> {
    let mut packs: BTreeMap<&str, Vec<&Manifest>> = BTreeMap::new();
    for m in manifests {
        let terms: BTreeSet<&str> = m.vocab_terms().into_iter().collect();
        let aliases = m.aliases.iter();
        let aliases = aliases
            .filter(|(_, canonical)| terms.contains(canonical.as_str()))
            .map(|(alias, _)| alias.as_str());
        let names: BTreeSet<&str> = terms.iter().copied().chain(aliases).collect();
        for name in names {
            packs.entry(name).or_default().push(m);
        }
    }
    packs
}

/// Narrows the packs that declare a bare term like the query compiler does. More than one means a collision.
fn packs_to_offer<'m>(
    packs: &[&'m Manifest],
    manifests: &'m [Manifest],
    prefs: &PackPreferences,
) -> Vec<&'m Manifest> {
    if packs.iter().any(|m| m.role != Role::OpenVocab) {
        return narrow_candidates(packs);
    }
    // Every open-vocabulary pack can score the example tags of another one.
    let all = packs.iter().copied().chain(manifests);
    let choice = choose_open_vocab_pack(all, None, prefs);
    choice.map(|c| c.chosen).into_iter().collect()
}

fn is_spatial_capable_token(token: &str, manifests: &[Manifest]) -> bool {
    let clean = token.trim_start_matches('-');
    if clean.starts_with("text:") {
        return manifests.iter().any(|m| m.role == Role::Ocr);
    }
    // Strip quantifier, confidence and anchor suffixes like `cat{2}`, `cat~0.7`, `cat+`, `cat@top`
    let base = clean
        .split(['{', '~', '?', '+', '*', '@'])
        .next()
        .unwrap_or(clean);
    let term_name = base.rsplit(':').next().unwrap_or(base);
    known_spelling(manifests, term_name, |m| m.role == Role::Detector).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{pack, test_manifests};

    fn insert(text: &str) -> Suggestion {
        Suggestion {
            insert_text: text.into(),
            label: text.into(),
            badge: String::new(),
            detail: None,
        }
    }

    fn apply(query: &str, cursor: usize, text: &str) -> (String, usize) {
        apply_suggestion(query, cursor, &insert(text))
    }

    fn has_relation(suggestions: &[Suggestion]) -> bool {
        suggestions
            .iter()
            .any(|s| s.badge == "[spatial · relation]")
    }

    fn inserts(suggestions: &[Suggestion]) -> Vec<&str> {
        suggestions.iter().map(|s| s.insert_text.as_str()).collect()
    }

    #[test]
    fn accepting_replaces_the_whole_word_under_the_cursor() {
        assert_eq!(apply("cat", 1, "cat"), ("cat".into(), 3));
        assert_eq!(apply("red", 2, "red"), ("red".into(), 3));
        assert_eq!(apply("ca sofa", 2, "cat"), ("cat sofa".into(), 3));
        assert_eq!(apply("(-ca)", 4, "-cat"), ("(-cat)".into(), 5));
        assert_eq!(apply("blur|ca", 7, "cat"), ("blur|cat".into(), 8));
    }

    #[test]
    fn accepting_keeps_suffixes_of_the_word() {
        assert_eq!(
            apply("ca{2} on sofa", 2, "cat"),
            ("cat{2} on sofa".into(), 3)
        );
        for suffix in ["~0.7", "?", "+", "*", "@top", "|dog", ",dog"] {
            let (query, cursor) = apply(&format!("ca{suffix}"), 1, "cat");
            assert_eq!((query, cursor), (format!("cat{suffix}"), 3));
        }
    }

    #[test]
    fn accepting_before_a_word_keeps_that_word() {
        assert_eq!(apply("cat sofa", 4, "on"), ("cat on sofa".into(), 6));
        assert_eq!(apply("cat ", 4, "on"), ("cat on".into(), 6));
        assert_eq!(apply("()", 1, "cat"), ("(cat)".into(), 4));
    }

    #[test]
    fn an_operator_starts_a_new_word() {
        let m = test_manifests();
        let empty = suggest("", 0, &m);
        for query in ["blur|", "blur |", "blur (", "blur, ", "cat | ", "cat ( "] {
            assert_eq!(suggest(query, query.len(), &m), empty, "{query:?}");
        }
        assert!(!has_relation(&empty));
        // The relation still follows a noun inside the new group.
        assert!(has_relation(&suggest("blur | cat ", 11, &m)));
        assert!(has_relation(&suggest("cat@top ", 8, &m)));
    }

    #[test]
    fn a_minus_is_kept_and_offers_no_relations() {
        let m = test_manifests();
        let suggestions = suggest("cat -", 5, &m);
        assert!(!suggestions.is_empty());
        assert!(suggestions.iter().all(|s| s.insert_text.starts_with('-')));
        assert!(!has_relation(&suggestions));
        assert_eq!(inserts(&suggest("-@bottom-l", 10, &m)), ["-@bottom-left"]);
    }

    #[test]
    fn nothing_is_suggested_inside_quotes_or_after_a_suffix() {
        let m = test_manifests();
        for query in ["text:\"ca", "text:\"a ca", "text:/ca", "text:\"a \\\" ca"] {
            assert_eq!(suggest(query, query.len(), &m), [], "{query:?}");
        }
        // These are not words for the open-vocabulary model.
        for query in [
            "cat{2",
            "cat{1,",
            "cat{1, ",
            "cat{1,3",
            "cat~0.5",
            "text:\"a\"",
        ] {
            assert_eq!(suggest(query, query.len(), &m), [], "{query:?}");
        }
        // A quoted text with spaces is one word, and a relation can follow it.
        assert!(has_relation(&suggest("text:\"a b\" ", 11, &m)));
    }

    #[test]
    fn accepting_keeps_a_literal_that_is_already_typed() {
        let m = test_manifests();
        for literal in ["\"Error 500\"", "/INV-[0-9]+/", "\"a \\\" b\"{2} cat"] {
            for (typed, rest) in [("te", "xt:"), ("text", ":"), ("text:", "")] {
                let query = format!("red {typed}{rest}{literal}");
                let cursor = 4 + typed.len();
                let suggestions = suggest(&query, cursor, &m);
                assert_eq!(inserts(&suggestions), ["text:\"\""], "{query}");
                let accepted = apply_suggestion(&query, cursor, &suggestions[0]);
                assert_eq!(accepted, (format!("red text:{literal}"), 9));
            }
        }
        let (query, cursor) = apply("-te:\"a b\"", 3, "-text:\"\"");
        assert_eq!((query.as_str(), cursor), ("-text:\"a b\"", 6));
        // Another suggestion does not take the literal over, and a literal after the cursor is a word of its own.
        assert_eq!(apply("ca\"a b\"", 2, "cat"), ("cat \"a b\"".into(), 3));
        assert_eq!(apply("\"a b\"", 0, "cat"), ("cat \"a b\"".into(), 3));
        assert_eq!(
            apply("text:\"a b\"", 0, "cat"),
            ("cat text:\"a b\"".into(), 3)
        );
    }

    #[test]
    fn a_range_quantifier_is_part_of_the_word() {
        let m = test_manifests();
        assert_eq!(suggest("cat{1,3}", 6, &m), []);
        for query in ["cat{1,3} ", "cat{2,} ", "cat{1, 3} "] {
            assert!(has_relation(&suggest(query, query.len(), &m)), "{query:?}");
        }
        assert_eq!(inserts(&suggest("cat{1,3},sof", 12, &m)), ["sofa"]);
    }

    #[test]
    fn capital_letters_find_the_lower_case_name() {
        let mut m = test_manifests();
        for query in ["Cat", "Ca", "CAT"] {
            let suggestions = suggest(query, query.len(), &m);
            assert_eq!(inserts(&suggestions), ["cat"], "{query}");
            assert!(suggestions[0].badge.starts_with("[yolo/coco · "));
        }
        assert_eq!(inserts(&suggest("-Cou", 4, &m)), ["-couch"]);
        assert_eq!(inserts(&suggest("yolo:Ca", 7, &m)), ["yolo:cat"]);
        let unknown = suggest("Cyberpunk", 9, &m);
        assert_eq!(inserts(&unknown), ["Cyberpunk"]);
        assert_eq!(unknown[0].badge, "[open-vocab · slower]");

        // The exact spelling comes first, like in the compiler.
        m.push(pack("brand/logos", "onnx-yolo", &["Cat"]));
        m[5].cost = picgrep_core::CostTier::High;
        assert_eq!(inserts(&suggest("Cat", 3, &m)), ["Cat", "cat"]);
        assert_eq!(inserts(&suggest("cat", 3, &m)), ["cat"]);
    }

    #[test]
    fn size_variants_are_one_suggestion() {
        let mut m = test_manifests();
        m.insert(0, pack("yolo/coco-nano", "onnx-yolo", &["cat", "sofa"]));
        m[0].aliases.insert("couch".into(), "sofa".into());

        for (query, text) in [("cat", "cat"), ("couch", "couch"), ("yolo:cat", "yolo:cat")] {
            let suggestions = suggest(query, query.len(), &m);
            assert_eq!(inserts(&suggestions), [text]);
            // The badge names the pack that the query compiler picks.
            assert!(suggestions[0].badge.starts_with("[yolo/coco · "));
        }
        assert_eq!(suggest("cat", 3, &m)[0].detail, None);
        // Two different detectors still collide.
        assert_eq!(inserts(&suggest("box", 3, &m)), ["factory:box", "yolo:box"]);
    }

    #[test]
    fn the_object_detector_wins_over_pose_and_segmentation_packs() {
        let m = [
            pack("pose/movenet", "onnx-movenet", &["person"]),
            pack("seg/segformer", "onnx-segformer", &["person", "sky"]),
            pack("yolo/coco", "onnx-yolo", &["person"]),
        ];
        let suggestions = suggest("person", 6, &m);
        assert_eq!(inserts(&suggestions), ["person"]);
        assert!(suggestions[0].badge.starts_with("[yolo/coco · "));
        assert_eq!(inserts(&suggest("seg:per", 7, &m)), ["seg:person"]);
    }

    #[test]
    fn suggestions_name_the_preferred_packs() {
        let mut m = test_manifests();
        for (id, role) in [("ocr/server", Role::Ocr), ("clip/siglip2", Role::OpenVocab)] {
            let mut extra = pack(id, "onnx", &[]);
            extra.role = role;
            m.push(extra);
        }
        let badge = |query: &str, prefs: &PackPreferences| {
            let found = suggest_with(query, query.len(), &m, prefs);
            assert_eq!(found.len(), 1, "{query}");
            format!("{} {:?}", found[0].badge, found[0].detail)
        };
        let default = PackPreferences::default();
        let prefs = PackPreferences {
            ocr: Some("ocr/server".into()),
            open_vocab: Some("clip/siglip2".into()),
        };
        assert!(badge("text", &default).contains("ocr/rapid"));
        assert!(badge("text", &prefs).contains("ocr/server"));
        assert!(badge("cyberpunk", &default).contains("clip/open"));
        assert!(badge("cyberpunk", &prefs).contains("clip/siglip2"));
        // `indoor` is an example tag of clip/open that every such pack can score.
        assert!(badge("indoor", &default).contains("clip/open"));
        assert!(badge("indoor", &prefs).contains("clip/siglip2"));
    }
}
