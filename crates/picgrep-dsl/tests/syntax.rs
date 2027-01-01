//! What the lexer, parser and scope checker accept, and what their errors say.

mod common;

use common::*;
use picgrep_core::{FrameAnchor, Role};
use picgrep_dsl::{
    compile_query, parse_query, Expr, OcrPattern, Quantifier, ResolvedExpr, ResolvedQuery,
    ResolvedSpatialOperand, ResolvedTerm,
};

fn parsed_term(query: &str) -> picgrep_dsl::TermExpr {
    match parse_query(query) {
        Ok(Expr::Term(t)) => t,
        other => panic!("`{query}` is not one term: {other:?}"),
    }
}

fn term(query: ResolvedQuery) -> ResolvedTerm {
    match query.expr {
        ResolvedExpr::Term(t) => t,
        other => panic!("not one term: {other:?}"),
    }
}

fn operands(query: &str) -> (ResolvedTerm, ResolvedTerm) {
    match compile(query).expr {
        ResolvedExpr::Spatial {
            lhs: ResolvedSpatialOperand::Term(l),
            rhs: ResolvedSpatialOperand::Term(r),
            ..
        } => (l, r),
        other => panic!("`{query}` is not one relation: {other:?}"),
    }
}

#[test]
fn backslash_before_any_character_is_kept() {
    for (query, expected) in [
        ("text:\"\\ก\"", "\\ก"),
        ("text:\"\\é x\"", "\\é x"),
        ("text:\"\\d\"", "\\d"),
        ("text:\"\\\\\"", "\\"),
    ] {
        let Ok(Expr::Ocr(ocr)) = parse_query(query) else {
            panic!("`{query}` should parse")
        };
        assert_eq!(ocr.pattern, OcrPattern::Literal(expected.into()));
    }
}

#[test]
fn no_query_text_makes_the_parser_panic() {
    let bases = [
        r#"-blur text:"a \n b"~0.5{2} @top"#,
        r#"(red cat{1,2} on sofa | text:/a\/\d/) clip:"x\"y""#,
        "1girl~0.7 @center yolo:cat?, dog*",
    ];
    for base in bases {
        for (i, _) in base.char_indices() {
            let (head, tail) = base.split_at(i);
            for insert in ["", "\\", "\"", "ก", "\\ก", "é", "🐈", "/", "~", "{", "("] {
                for query in [format!("{head}{insert}{tail}"), format!("{head}{insert}")] {
                    // Rendering the error slices the query too.
                    if let Err(err) = parse_query(&query) {
                        assert!(err.to_string().contains("error["));
                    }
                }
            }
        }
    }
}

#[test]
fn nesting_is_limited_with_a_clear_error() {
    let nested = |n: usize| format!("{}cat{}", "(".repeat(n), ")".repeat(n));
    assert!(compile_query(&nested(32), &starter()).is_ok());
    for n in [33, 1000, 100_000] {
        let err = parse_query(&nested(n)).unwrap_err();
        assert_eq!(err.diagnostics[0].code, "E002");
        assert_eq!(err.diagnostics[0].message, "query is nested too deeply");
        assert_eq!(err.diagnostics[0].span.start, 32);
    }
    // Only open parentheses count, not all of them.
    assert!(parse_query(&"(cat) ".repeat(100)).is_ok());
}

#[test]
fn names_can_start_with_a_digit() {
    for name in ["1girl", "3d_printer", "2_0", "1girl-solo"] {
        assert_eq!(parsed_term(name).name, name);
    }
    let prefixed = parsed_term("tags:1girl~0.4{2}");
    assert_eq!(prefixed.prefix.as_deref(), Some("tags"));
    assert_eq!(prefixed.name, "1girl");
    assert_eq!(prefixed.confidence, Some(0.4));
    assert_eq!(prefixed.quantifier, Some(Quantifier::exact(2)));
    assert!(matches!(parse_query("-2girls"), Ok(Expr::Not { .. })));
    assert_eq!(parsed_term("cat~0.7{2}").confidence, Some(0.7));

    for query in ["cat~1e-3", "cat~0.7dog", "cat~1_0"] {
        let err = parse_query(query).unwrap_err().to_string();
        assert!(err.contains("E006"), "`{query}`: {err}");
    }
    assert!(parse_query("cat{2x}")
        .unwrap_err()
        .to_string()
        .contains("E007"));
}

#[test]
fn ocr_takes_confidence_and_count_in_either_order() {
    for query in ["text:/INV/{2}~0.8", "text:/INV/~0.8{2}"] {
        let Ok(Expr::Ocr(ocr)) = parse_query(query) else {
            panic!("`{query}` should parse")
        };
        assert_eq!(ocr.confidence, Some(0.8));
        assert_eq!(ocr.quantifier, Some(Quantifier::exact(2)));
        assert_eq!((ocr.span.start, ocr.span.end), (0, query.len()));
    }
}

#[test]
fn queries_in_the_empty_query_help_compile() {
    let err = parse_query("").unwrap_err();
    let help = err.diagnostics[0].help.clone().unwrap();
    let examples: Vec<&str> = help.split('`').skip(1).step_by(2).collect();
    assert_eq!(examples.len(), 2);
    for query in examples {
        compile(query);
    }
}

#[test]
fn a_run_of_adjectives_joins_the_object() {
    let t = term(compile("gray pink cat{2}"));
    assert_eq!(t.canonical_name, "cat");
    assert_eq!(attr_names(&t), ["gray", "pink"]);
    assert_eq!(t.quantifier, Quantifier::exact(2));

    assert_eq!(
        attr_names(&term(compile("red blue yolo:cup"))),
        ["red", "blue"]
    );
    assert_eq!(attr_names(&term(compile("red blue:cup"))), ["red", "blue"]);

    // A comma keeps the colour a separate clause.
    let ResolvedExpr::And { items } = compile("red, blue cup").expr else {
        panic!()
    };
    assert_eq!(items.len(), 2);
    assert!(matches!(&items[0], ResolvedExpr::Term(t) if t.role == Role::Enricher));
    assert!(matches!(&items[1], ResolvedExpr::Term(t) if attr_names(t) == ["blue"]));
}

#[test]
fn an_adjective_joins_the_target_of_a_relation() {
    let (cat, sofa) = operands("cat on red sofa~0.6 @bottom");
    assert!(cat.attrs.is_empty());
    assert_eq!(sofa.canonical_name, "sofa");
    assert_eq!(attr_names(&sofa), ["red"]);
    assert_eq!(sofa.conf_threshold, 0.6);
    assert_eq!(sofa.anchors, [FrameAnchor::Bottom]);

    let (cat, sofa) = operands("gray pink cat on red blue sofa");
    assert_eq!(attr_names(&cat), ["gray", "pink"]);
    assert_eq!(attr_names(&sofa), ["red", "blue"]);

    // What follows the object is still its own clause.
    let ResolvedExpr::And { items } = compile("cat on red sofa, dog").expr else {
        panic!()
    };
    assert_eq!(items.len(), 2);

    for query in [
        "cat on red sofa left-of laptop",
        "-cat on red sofa",
        "cat on red, sofa",
    ] {
        let err = error(query);
        assert!(err.contains("E101"), "`{query}`: {err}");
        assert!(err.contains("`cat on red:sofa`"), "`{query}`: {err}");
    }
    assert!(error("red on sofa").contains("`red:cup on sofa`"));
    assert!(error("blur on sofa").contains("`blur sofa`"));
}

#[test]
fn a_leading_anchor_moves_past_the_adjective() {
    let (cup, _) = operands("@center red mug~0.8 left-of laptop");
    assert_eq!(cup.canonical_name, "cup");
    assert_eq!(attr_names(&cup), ["red"]);
    assert_eq!(cup.anchors, [FrameAnchor::Center]);
    assert_eq!(cup.conf_threshold, 0.8);
    assert_eq!(
        operands("red mug~0.8 @center left-of laptop").0.anchors,
        cup.anchors
    );
    assert_eq!(
        term(compile("@center red cup @top")).anchors,
        [FrameAnchor::Center, FrameAnchor::Top]
    );

    // A trailing anchor belongs to the word before it, and a colour of the whole image has no position.
    for query in ["red @top cup", "@top red", "red @top"] {
        let err = error(query);
        assert!(err.contains("E106"), "`{query}`: {err}");
        assert!(err.contains("`red cup @top`"), "`{query}`: {err}");
    }
}

#[test]
fn minus_before_an_adjective_negates_only_the_adjective() {
    let ResolvedExpr::And { items } = compile("-red cup").expr else {
        panic!("`-red cup` is two clauses")
    };
    assert!(matches!(&items[0], ResolvedExpr::Not { .. }));
    assert!(matches!(&items[1], ResolvedExpr::Term(t) if t.attrs.is_empty()));

    let red_cup = Image::new(vec![det("cup", [0.1, 0.1, 0.3, 0.3], &["red"])]);
    let blue_cup = Image::new(vec![det("cup", [0.1, 0.1, 0.3, 0.3], &["blue"])]);
    let no_cup = Image::new(vec![]);
    for (image, expected) in [(red_cup, false), (blue_cup, true), (no_cup, true)] {
        assert_eq!(image.matches("-red:cup"), expected);
        assert_eq!(image.matches("-(red cup)"), expected);
    }
}

#[test]
fn names_are_found_in_lower_case_when_the_exact_spelling_is_unknown() {
    let manifests = starter_with_clip();
    for query in [
        "Cat{2}", "yolo:Cat", "YOLO:CAT", "RED Mug", "Red:Cup", "CAT",
    ] {
        let resolved = compile_query(query, &manifests).unwrap();
        assert!(
            resolved
                .requirements
                .iter()
                .all(|r| r.role != Role::OpenVocab),
            "`{query}`"
        );
        assert_eq!(term(resolved).package_id, "yolo/coco", "`{query}`");
    }
    assert_eq!(attr_names(&term(compile("RED Mug"))), ["red"]);

    // An exact match in a custom pack wins over the lower-case one.
    let mut custom = manifests.clone();
    custom.push(manifest(
        "my/cats",
        "detector",
        "low",
        "onnx-yolo",
        0.4,
        "classes: [Cat]",
    ));
    let exact = term(compile_query("Cat", &custom).unwrap());
    assert_eq!(
        (exact.package_id.as_str(), exact.canonical_name.as_str()),
        ("my/cats", "Cat")
    );
    assert_eq!(
        term(compile_query("cat", &custom).unwrap()).package_id,
        "yolo/coco"
    );

    // Prompts keep their spelling, quoted or not.
    for (query, prompt) in [
        (r#"clip:"Cat""#, "Cat"),
        ("clip:Cat", "Cat"),
        ("Eiffel_Tower", "Eiffel_Tower"),
    ] {
        let resolved = compile_query(query, &manifests).unwrap();
        assert_eq!(resolved.requirements[0].package_id, "clip/open");
        assert_eq!(resolved.requirements[0].open_vocab_prompts, [prompt]);
    }
}

#[test]
fn an_attribute_needs_an_object() {
    let manifests = starter_with_clip();
    for (query, help) in [
        ("red:landscape", "`red, landscape`"),
        ("red:lighthouse", "`clip:\"red lighthouse\"`"),
    ] {
        let err = compile_query(query, &manifests).unwrap_err().to_string();
        assert!(err.contains("E107"), "{err}");
        assert!(err.contains(help), "{err}");
    }
    assert!(compile_query("red:cup", &manifests).is_ok());
    assert!(compile_query("red landscape", &manifests).is_ok());
}

#[test]
fn an_image_level_tag_cannot_be_counted_or_anchored() {
    for query in ["blur{2}", "blur{2,}", "red{3}", "(blur | dark) @top"] {
        assert!(error(query).contains("E106"), "`{query}`");
    }
    let err = compile_query(r#"clip:"x"{2,}"#, &starter_with_clip()).unwrap_err();
    assert!(err.to_string().contains("E106"));
    for (query, tag) in [
        ("(cat -blur) @top", "blur"),
        ("(gray, cat) @top", "gray"),
        ("(red | cat) @top", "red"),
        ("(-red car) @top", "red"),
    ] {
        let err = error(query);
        let help = format!("move `{tag}` outside the parentheses");
        assert!(err.contains("E106") && err.contains(&help), "{err}");
    }
    for query in ["blur{0}", "blur?", "blur*", "blur+", "blur{1}", "blur{0,3}"] {
        compile(query);
    }
}

#[test]
fn suggestions_after_a_minus_do_not_reverse_the_query() {
    for (query, suggestion) in [
        ("-blur on sofa", "`-(blur sofa)`"),
        ("-red:landscape", "`-(red, landscape)`"),
        ("-red @top", "`-(red cup @top)`"),
    ] {
        let err = error(query);
        assert!(err.contains(suggestion), "`{query}`: {err}");
        let resolved = compile(suggestion.trim_matches('`'));
        assert!(matches!(resolved.expr, ResolvedExpr::Not { .. }));
    }
}

#[test]
fn ambiguous_colour_help_shows_the_attribute_form() {
    let err = error("orange cat");
    assert!(err.contains("E104"), "{err}");
    assert!(err.contains("`core:orange` or `yolo:orange`"), "{err}");
    assert!(err.contains("`orange:cat`"), "{err}");
    assert_eq!(attr_names(&term(compile("orange:cat"))), ["orange"]);
}

#[test]
fn a_quoted_prompt_needs_an_open_vocab_namespace() {
    let mut manifests = starter_with_clip();
    manifests.push(manifest(
        "vllm/qwen25-vl",
        "open_vocab",
        "high",
        "onnx-clip",
        0.5,
        "tags: []",
    ));
    let t = term(compile_query(r#"vllm:"two people arguing""#, &manifests).unwrap());
    assert_eq!(t.package_id, "vllm/qwen25-vl");
    assert_eq!(t.canonical_name, "two people arguing");

    let installed = "cannot take a quoted prompt";
    let unknown = "unknown namespace or attribute";
    for (query, headline, help) in [
        (r#"yolo:"cat""#, installed, "`yolo:cat` without quotes"),
        (r#"red:"mug""#, installed, "`red:mug` without quotes"),
        (r#"yolo:"a red mug""#, installed, r#"`clip:"a red mug"`"#),
        (r#"ocr:"Total""#, installed, r#"`text:"Total"`"#),
        // A pack that takes prompts may provide it, so do not say that it cannot.
        (r#"ollama:"a cat""#, unknown, "install the package"),
        (r#"ollama:"a cat""#, unknown, r#"`clip:"a cat"`"#),
        (r#"Text:"Total""#, unknown, r#"`text:"Total"`"#),
    ] {
        let err = compile_query(query, &manifests).unwrap_err().to_string();
        assert!(err.contains("E103"), "`{query}`: {err}");
        assert!(err.contains(headline), "`{query}`: {err}");
        assert!(err.contains(help), "`{query}`: {err}");
    }
}
