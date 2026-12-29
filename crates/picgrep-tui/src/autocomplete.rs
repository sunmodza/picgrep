use std::collections::BTreeMap;

use picgrep_core::{FrameAnchor, Manifest, Role, SpatialRelation};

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
    let prefix = &query[..cursor.min(query.len())];

    // Identify the active token being typed and the preceding completed token.
    let (prev_token, current_raw) = split_context(prefix);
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
                    insert_text: text.clone(),
                    label: text,
                    badge: "[anchor · region]".into(),
                    detail: Some("frame region anchor".into()),
                }
            })
            .collect();
    }

    // 2. Namespace-scoped suggestions after `<ns>:`
    if let Some((ns, partial_name)) = current.split_once(':') {
        let matching_pkgs: Vec<&Manifest> = manifests
            .iter()
            .filter(|m| m.namespace() == ns || m.id == ns)
            .collect();
        if !matching_pkgs.is_empty() {
            let mut out = Vec::new();
            for m in matching_pkgs {
                for term in m.vocab_terms() {
                    if term.starts_with(partial_name) {
                        out.push(Suggestion {
                            insert_text: format!("{neg_prefix}{ns}:{term}"),
                            label: format!("{ns}:{term}"),
                            badge: format!("[{} · {} · {}]", m.id, m.role, m.cost),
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
    if let Some(prev) = prev_token {
        if is_spatial_capable_token(prev, manifests) {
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
    if let Some(ocr_pkg) = manifests.iter().find(|m| m.role == Role::Ocr) {
        if current.is_empty() || "text:".starts_with(current) {
            suggestions.push(Suggestion {
                insert_text: format!("{neg_prefix}text:\"\""),
                label: "text:\"...\"".into(),
                badge: format!("[{} · {} · {}]", ocr_pkg.id, ocr_pkg.role, ocr_pkg.cost),
                detail: Some("OCR literal substring or `/regex/` match".into()),
            });
        }
    }

    // 5. Installed vocabulary + alias suggestions with collision detection
    let mut provider_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for m in manifests {
        for term in m.vocab_terms() {
            *provider_counts.entry(term).or_insert(0) += 1;
        }
    }

    let mut vocab_matches = Vec::new();
    for m in manifests {
        for term in m.vocab_terms() {
            if current.is_empty() || term.contains(current) {
                let is_collision = provider_counts.get(term).copied().unwrap_or(0) > 1;
                let insert_text = if is_collision {
                    format!("{neg_prefix}{}:{term}", m.namespace())
                } else {
                    format!("{neg_prefix}{term}")
                };
                let detail = if is_collision {
                    Some(format!(
                        "collision across models; inserts `{}:{term}`",
                        m.namespace()
                    ))
                } else {
                    None
                };
                vocab_matches.push((
                    !term.starts_with(current),
                    m.cost,
                    Suggestion {
                        insert_text,
                        label: term.to_string(),
                        badge: format!("[{} · {} · {}]", m.id, m.role, m.cost),
                        detail,
                    },
                ));
            }
        }

        for (alias, canonical) in &m.aliases {
            if !current.is_empty() && alias.starts_with(current) {
                vocab_matches.push((
                    false,
                    m.cost,
                    Suggestion {
                        insert_text: format!("{neg_prefix}{alias}"),
                        label: format!("{alias} -> {canonical}"),
                        badge: format!("[{} · {} · {}]", m.id, m.role, m.cost),
                        detail: Some(format!("alias for `{canonical}`")),
                    },
                ));
            }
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
    if !current.is_empty() && !had_vocab_match && suggestions.is_empty() {
        if let Some(ov) = manifests.iter().find(|m| m.role == Role::OpenVocab) {
            suggestions.push(Suggestion {
                insert_text: format!("{neg_prefix}{current}"),
                label: current.to_string(),
                badge: "[open-vocab · slower]".into(),
                detail: Some(format!("zero-shot fallback via `{}`", ov.id)),
            });
        }
    }

    suggestions
}

/// Applies a selected suggestion by replacing the current token at `cursor`.
/// Returns `(new_query, new_cursor)`.
pub fn apply_suggestion(query: &str, cursor: usize, suggestion: &Suggestion) -> (String, usize) {
    let cursor = cursor.min(query.len());
    let before = &query[..cursor];
    let after = &query[cursor..];

    let token_start = before
        .rfind(|c: char| c.is_ascii_whitespace() || matches!(c, '(' | '|' | ','))
        .map(|i| i + 1)
        .unwrap_or(0);

    let mut out = String::with_capacity(query.len() + suggestion.insert_text.len() + 1);
    out.push_str(&query[..token_start]);
    out.push_str(&suggestion.insert_text);
    let new_cursor = out.len();
    out.push_str(after);
    (out, new_cursor)
}

fn split_context(prefix: &str) -> (Option<&str>, &str) {
    if prefix.is_empty() {
        return (None, "");
    }
    let ends_with_ws = prefix
        .chars()
        .last()
        .is_some_and(|c| c.is_ascii_whitespace());
    let parts: Vec<&str> = prefix
        .split(|c: char| c.is_ascii_whitespace() || matches!(c, '(' | '|' | ','))
        .filter(|s| !s.is_empty())
        .collect();
    if ends_with_ws {
        (parts.last().copied(), "")
    } else {
        let current = parts.last().copied().unwrap_or("");
        let prev = if parts.len() >= 2 {
            Some(parts[parts.len() - 2])
        } else {
            None
        };
        (prev, current)
    }
}

fn is_spatial_capable_token(token: &str, manifests: &[Manifest]) -> bool {
    let clean = token.trim_start_matches('-');
    if clean.starts_with("text:") {
        return manifests.iter().any(|m| m.role == Role::Ocr);
    }
    // Strip quantifier / confidence suffixes like `cat{2}`, `cat~0.7`, `cat+`
    let base = clean
        .split(['{', '~', '?', '+', '*'])
        .next()
        .unwrap_or(clean);
    let term_name = base.rsplit(':').next().unwrap_or(base);
    manifests
        .iter()
        .any(|m| m.role == Role::Detector && m.supports_term(term_name))
}
