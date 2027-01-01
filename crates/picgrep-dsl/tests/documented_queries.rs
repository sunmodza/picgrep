//! The registry vocabulary and the published example queries must be usable.

mod common;

use common::*;
use picgrep_core::Manifest;
use picgrep_dsl::{compile_query, parse_query, Expr};

const STARTER: [&str; 4] = ["core/color", "core/quality", "ocr/rapid", "yolo/coco"];

#[test]
fn every_registry_term_can_be_written_in_a_query() {
    for m in registry() {
        for name in m
            .vocab_terms()
            .into_iter()
            .chain(m.aliases.keys().map(String::as_str))
        {
            for query in [name.to_string(), format!("{}:{name}", m.namespace())] {
                let parsed = parse_query(&query);
                assert!(
                    matches!(&parsed, Ok(Expr::Term(t)) if t.name == name),
                    "`{query}` of {}: {parsed:?}",
                    m.id
                );
            }
        }
    }
}

#[test]
fn website_example_queries_parse() {
    let catalog = std::fs::read_to_string(repo_root().join("website/data/catalog.js")).unwrap();
    let mut checked = 0;
    let mut in_examples = false;
    for line in catalog.lines().map(str::trim) {
        if line.starts_with("\"examples\": [") {
            in_examples = true;
            continue;
        }
        if line.starts_with(']') {
            in_examples = false;
        }
        let literal = match line.strip_prefix("\"query\": ") {
            Some(rest) => rest,
            None if in_examples => line,
            None => continue,
        };
        let literal = literal.trim_end_matches(',');
        let query = literal
            .strip_prefix('"')
            .and_then(|l| l.strip_suffix('"'))
            .unwrap_or_else(|| panic!("not a string: {literal}"))
            .replace("\\\"", "\"")
            .replace("\\\\", "\\");
        // Some examples add command line options, or are nothing else.
        let query = query.split("--").next().unwrap_or_default().trim();
        if query.is_empty() {
            continue;
        }
        if let Err(err) = parse_query(query) {
            panic!("{err}");
        }
        checked += 1;
    }
    assert!(checked > 40, "only {checked} examples found");
}

/// Queries from README.md, docs/SKILL.md and the skill files, each with the packs it needs next to the starter packs.
#[test]
fn documented_queries_compile() {
    let skill_example = [
        "score/image-quality",
        "seg/segformer",
        "pose/yolo",
        "face/emotion",
        "depth/anything-v2",
    ];
    let cases: [(&str, &[&str]); 14] = [
        ("-dark text:/Error 500/ @top", &[]),
        ("cat{2} on sofa -dog", &[]),
        (r"-blur text:/INV-\d+/", &[]),
        (r#"-blur person text:"1042""#, &["pose/movenet"]),
        ("person -car -bus -truck", &["pose/movenet"]),
        ("red mug~0.8 left-of laptop @center", &[]),
        ("red mug~0.8 @center left-of laptop", &[]),
        ("@center red mug~0.8 left-of laptop", &[]),
        ("cat on red sofa", &[]),
        ("blur sofa", &[]),
        (
            "sky~0.3 hands_up smiling:person shallow_depth high_quality~0.8",
            &skill_example,
        ),
        (
            "sky~0.3 hands_up smiling yolo:person shallow_depth high_quality~0.8",
            &skill_example,
        ),
        (
            r#"-blur clip:"wild animals in nature" -person"#,
            &["clip/open"],
        ),
        (
            r#"clip:"แมวสองตัวนอนบนโซฟา""#,
            &["clip/open", "clip/siglip2"],
        ),
    ];
    for (query, packs) in cases {
        let ids: Vec<&str> = STARTER.iter().chain(packs).copied().collect();
        let manifests: Vec<Manifest> = registry_packs(&ids);
        if let Err(err) = compile_query(query, &manifests) {
            panic!("{err}");
        }
    }
}
