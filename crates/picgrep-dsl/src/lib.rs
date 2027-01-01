//! Scene query DSL lexer, AST parser, compiler-style diagnostics, static scope checker, and deterministic evaluator.

pub mod ast;
pub mod error;
pub mod eval;
pub mod lexer;
pub mod normalize;
pub mod parser;
pub mod scope;
pub mod vocab;

pub use ast::{AndSeparator, Expr, OcrExpr, OcrPattern, Quantifier, SpatialOperand, TermExpr};
pub use error::{Diagnostic, DslError, Span};
pub use eval::{
    evaluate, evaluate_partial, EvalContext, EvalResult, EvalTraceNode, MatchedBox, TriBool,
};
pub use lexer::text_literals_to_regex;
pub use normalize::normalize_expr;
pub use parser::parse_query;
pub use scope::{
    check_scope_with, PackageRequirement, ResolvedAttr, ResolvedExpr, ResolvedOcr, ResolvedQuery,
    ResolvedSpatialOperand, ResolvedTerm, ScopeNote, ScopeNoteKind,
};
pub use vocab::{
    choose_ocr_pack, choose_open_vocab_pack, enriches_crops, known_spelling, narrow_candidates,
    PackChoice, PackPreferences,
};

use picgrep_core::Manifest;

/// Convenience helper: parses and statically validates a query against installed manifests.
pub fn compile_query(source: &str, manifests: &[Manifest]) -> Result<ResolvedQuery, DslError> {
    compile_query_with(source, manifests, &PackPreferences::default())
}

/// [`compile_query`] with the user's preferred packs (`preferred_ocr`, `preferred_open_vocab`).
pub fn compile_query_with(
    source: &str,
    manifests: &[Manifest],
    prefs: &PackPreferences,
) -> Result<ResolvedQuery, DslError> {
    let ast = parse_query(source)?;
    check_scope_with(source, &ast, manifests, prefs)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use picgrep_core::{
        BoundingBox, CostTier, Detection, FrameAnchor, InferenceOutput, Manifest, OcrSpan, Role,
        SceneTag, SpatialRelation,
    };

    use super::*;

    fn starter_manifests() -> Vec<Manifest> {
        let mut yolo_aliases = BTreeMap::new();
        yolo_aliases.insert("couch".into(), "sofa".into());
        yolo_aliases.insert("mug".into(), "cup".into());

        vec![
            Manifest {
                id: "core/quality".into(),
                version: "1.0.0".into(),
                license: "MIT".into(),
                commercial_use: Some(true),
                description: "quality".into(),
                role: Role::Classifier,
                cost: CostTier::VeryLow,
                runner: "builtin/quality".into(),
                default_conf: 0.5,
                cache_conf_floor: None,
                est_ms: None,
                input_size: None,
                classes: vec![],
                tags: vec![
                    "blur".into(),
                    "sharp".into(),
                    "dark".into(),
                    "indoor".into(),
                ],
                aliases: BTreeMap::new(),
                weights: vec![],
                assets: vec![],
                plugin: None,
                preprocess: Default::default(),
            },
            Manifest {
                id: "core/color".into(),
                version: "1.0.0".into(),
                license: "MIT".into(),
                commercial_use: Some(true),
                description: "color".into(),
                role: Role::Enricher,
                cost: CostTier::VeryLow,
                runner: "builtin/color".into(),
                default_conf: 0.25,
                cache_conf_floor: None,
                est_ms: None,
                input_size: None,
                classes: vec![],
                tags: vec![
                    "red".into(),
                    "blue".into(),
                    "green".into(),
                    "smiling".into(),
                ],
                aliases: BTreeMap::new(),
                weights: vec![],
                assets: vec![],
                plugin: None,
                preprocess: Default::default(),
            },
            Manifest {
                id: "yolo/coco".into(),
                version: "1.0.0".into(),
                license: "Apache-2.0".into(),
                commercial_use: Some(true),
                description: "coco".into(),
                role: Role::Detector,
                cost: CostTier::Medium,
                runner: "onnx-yolo".into(),
                default_conf: 0.35,
                cache_conf_floor: None,
                est_ms: None,
                input_size: Some([640, 640]),
                classes: vec![
                    "cat".into(),
                    "dog".into(),
                    "sofa".into(),
                    "cup".into(),
                    "laptop".into(),
                    "person".into(),
                    "car".into(),
                    "box".into(),
                ],
                tags: vec![],
                aliases: yolo_aliases,
                weights: vec![],
                assets: vec![],
                plugin: None,
                preprocess: Default::default(),
            },
            Manifest {
                id: "ocr/rapid".into(),
                version: "1.0.0".into(),
                license: "Apache-2.0".into(),
                commercial_use: Some(true),
                description: "ocr".into(),
                role: Role::Ocr,
                cost: CostTier::Medium,
                runner: "onnx-ocr".into(),
                default_conf: 0.5,
                cache_conf_floor: None,
                est_ms: None,
                input_size: None,
                classes: vec![],
                tags: vec![],
                aliases: BTreeMap::new(),
                weights: vec![],
                assets: vec![],
                plugin: None,
                preprocess: Default::default(),
            },
            Manifest {
                id: "clip/open".into(),
                version: "1.0.0".into(),
                license: "MIT".into(),
                commercial_use: Some(true),
                description: "clip".into(),
                role: Role::OpenVocab,
                cost: CostTier::High,
                runner: "onnx-clip".into(),
                default_conf: 0.25,
                cache_conf_floor: None,
                est_ms: None,
                input_size: None,
                classes: vec![],
                tags: vec!["outdoor".into()],
                aliases: BTreeMap::new(),
                weights: vec![],
                assets: vec![],
                plugin: None,
                preprocess: Default::default(),
            },
        ]
    }

    fn factory_manifest() -> Manifest {
        Manifest {
            id: "factory/inspect".into(),
            version: "2.0.0".into(),
            license: "MIT".into(),
            commercial_use: Some(true),
            description: "factory box detector".into(),
            role: Role::Detector,
            cost: CostTier::Low,
            runner: "onnx-yolo".into(),
            default_conf: 0.4,
            cache_conf_floor: None,
            est_ms: None,
            input_size: Some([640, 640]),
            classes: vec!["box".into(), "defect".into()],
            tags: vec![],
            aliases: BTreeMap::new(),
            weights: vec![],
            assets: vec![],
            plugin: None,
            preprocess: Default::default(),
        }
    }

    fn det(label: &str, x1: f32, y1: f32, x2: f32, y2: f32, conf: f32) -> Detection {
        Detection {
            label: label.into(),
            bbox: BoundingBox::new(x1, y1, x2, y2),
            conf,
            attrs: vec![],
        }
    }

    fn det_attr(
        label: &str,
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        conf: f32,
        attrs: &[&str],
    ) -> Detection {
        Detection {
            label: label.into(),
            bbox: BoundingBox::new(x1, y1, x2, y2),
            conf,
            attrs: attrs.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    // ---- Parser & Quantifier Tests (FR-1.1) ----

    #[test]
    fn parse_quantifier_question() {
        let Expr::Term(t) = parse_query("cat?").unwrap() else {
            panic!()
        };
        assert_eq!(t.quantifier, Some(Quantifier::OPTIONAL));
    }

    #[test]
    fn parse_quantifier_plus_no_space() {
        let Expr::Term(t) = parse_query("cat+").unwrap() else {
            panic!()
        };
        assert_eq!(t.quantifier, Some(Quantifier::AT_LEAST_ONE));
    }

    #[test]
    fn parse_quantifier_star() {
        let Expr::Term(t) = parse_query("cat*").unwrap() else {
            panic!()
        };
        assert_eq!(t.quantifier, Some(Quantifier::ANY));
    }

    #[test]
    fn parse_quantifier_exact() {
        let Expr::Term(t) = parse_query("cat{2}").unwrap() else {
            panic!()
        };
        assert_eq!(t.quantifier, Some(Quantifier::exact(2)));
    }

    #[test]
    fn parse_quantifier_range_bounded() {
        let Expr::Term(t) = parse_query("cat{1,3}").unwrap() else {
            panic!()
        };
        assert_eq!(t.quantifier, Some(Quantifier::range(1, Some(3))));
    }

    #[test]
    fn parse_quantifier_range_open() {
        let Expr::Term(t) = parse_query("cat{2,}").unwrap() else {
            panic!()
        };
        assert_eq!(t.quantifier, Some(Quantifier::range(2, None)));
    }

    #[test]
    fn parse_plus_with_spaces_is_and_not_quantifier() {
        let expr = parse_query("cat + dog").unwrap();
        let Expr::And {
            items, separators, ..
        } = expr
        else {
            panic!()
        };
        assert_eq!(items.len(), 2);
        assert_eq!(separators, vec![AndSeparator::Explicit]);
    }

    #[test]
    fn parse_comma_and_whitespace_and() {
        let expr = parse_query("cat, dog -blur").unwrap();
        let Expr::And {
            items, separators, ..
        } = expr
        else {
            panic!()
        };
        assert_eq!(items.len(), 3);
        assert_eq!(
            separators,
            vec![AndSeparator::Explicit, AndSeparator::Whitespace]
        );
    }

    #[test]
    fn parse_or_precedence_lower_than_and() {
        let expr = parse_query("cat dog | person car").unwrap();
        let Expr::Or { branches, .. } = expr else {
            panic!()
        };
        assert_eq!(branches.len(), 2);
        assert!(matches!(branches[0], Expr::And { .. }));
        assert!(matches!(branches[1], Expr::And { .. }));
    }

    #[test]
    fn parse_negated_group() {
        let expr = parse_query("-(cat | dog)").unwrap();
        let Expr::Not { inner, .. } = expr else {
            panic!()
        };
        assert!(matches!(*inner, Expr::Group { .. }));
    }

    #[test]
    fn parse_all_spatial_relations() {
        for rel in SpatialRelation::ALL {
            let q = format!("cat {} sofa", rel.as_str());
            let expr = parse_query(&q).unwrap();
            let Expr::Spatial { relation, .. } = expr else {
                panic!("failed for {q}")
            };
            assert_eq!(relation, *rel);
        }
    }

    #[test]
    fn parse_all_nine_anchors_trailing_and_leading() {
        for anchor in FrameAnchor::ALL {
            let q1 = format!("person @{}", anchor.as_str());
            let Expr::Term(t1) = parse_query(&q1).unwrap() else {
                panic!()
            };
            assert_eq!(t1.anchors, vec![*anchor]);

            let q2 = format!("@{} person", anchor.as_str());
            let Expr::Term(t2) = parse_query(&q2).unwrap() else {
                panic!()
            };
            assert_eq!(t2.anchors, vec![*anchor]);
        }
    }

    #[test]
    fn parse_confidence_and_quantifier_either_order() {
        let Expr::Term(t1) = parse_query("cat~0.7{2}").unwrap() else {
            panic!()
        };
        assert_eq!(t1.confidence, Some(0.7));
        assert_eq!(t1.quantifier, Some(Quantifier::exact(2)));

        let Expr::Term(t2) = parse_query("cat{2}~0.7").unwrap() else {
            panic!()
        };
        assert_eq!(t2.confidence, Some(0.7));
        assert_eq!(t2.quantifier, Some(Quantifier::exact(2)));
    }

    #[test]
    fn parse_ocr_literal_and_regex() {
        let Expr::Ocr(o1) = parse_query(r#"text:"Error 500" @top-right"#).unwrap() else {
            panic!()
        };
        assert_eq!(o1.pattern, OcrPattern::Literal("Error 500".into()));
        assert_eq!(o1.anchors, vec![FrameAnchor::TopRight]);

        let Expr::Ocr(o2) = parse_query(r#"text:/INV-\d+/~0.8{2}"#).unwrap() else {
            panic!()
        };
        assert_eq!(o2.pattern, OcrPattern::Regex(r"INV-\d+".into()));
        assert_eq!(o2.confidence, Some(0.8));
        assert_eq!(o2.quantifier, Some(Quantifier::exact(2)));
    }

    #[test]
    fn parse_namespace_and_colon_attr() {
        let Expr::Term(t) = parse_query("factory:box~0.6").unwrap() else {
            panic!()
        };
        assert_eq!(t.prefix.as_deref(), Some("factory"));
        assert_eq!(t.name, "box");
        assert_eq!(t.confidence, Some(0.6));
    }

    // ---- Compiler-Style Diagnostics Tests (FR-1.7) ----

    #[test]
    fn diag_empty_query() {
        let err = parse_query("   ").unwrap_err();
        assert!(err.to_string().contains("E001"));
    }

    #[test]
    fn diag_unterminated_string() {
        let err = parse_query(r#"text:"Error 500"#).unwrap_err();
        let rendered = err.to_string();
        assert!(rendered.contains("E001"));
        assert!(rendered.contains("unterminated string literal"));
        assert!(rendered.contains("^"));
    }

    #[test]
    fn diag_unterminated_regex() {
        let err = parse_query(r#"text:/INV-\d+"#).unwrap_err();
        assert!(err.to_string().contains("unterminated regex"));
    }

    #[test]
    fn diag_invalid_regex() {
        let err = parse_query(r#"text:/[unclosed/"#).unwrap_err();
        assert!(err.to_string().contains("E005"));
    }

    #[test]
    fn a_text_without_quotes_gets_a_form_that_every_shell_keeps() {
        let err = parse_query("text:Error 500").unwrap_err().to_string();
        assert!(err.contains("E005"), "{err}");
        assert!(err.contains("shell removed the quotes"), "{err}");
        assert!(err.contains("`text:/Error 500/`"), "{err}");
    }

    #[test]
    fn a_text_literal_as_regex_finds_the_same_text() {
        for (query, expected) in [
            (r#"text:"Exit sign" sofa"#, "text:/Exit sign/ sofa"),
            (
                r#"-text:"a.b"~0.5{2} @top | text: "50%""#,
                r"-text:/a\.b/~0.5{2} @top | text: /50%/",
            ),
            (r#"text:"INV-1/2""#, r"text:/INV\-1\/2/"),
            (
                r#"clip:"a text:" text:/"x"/"#,
                r#"clip:"a text:" text:/"x"/"#,
            ),
            (r#"foo-text:"x""#, r#"foo-text:"x""#),
            (r#"text:"open"#, r#"text:"open"#),
        ] {
            assert_eq!(text_literals_to_regex(query), expected);
        }
        for text in [
            "say \"hi\"",
            r"C:\new [1] (a|b)*",
            "a\nb\tc",
            "ราคา 5$",
            "a/b#&~",
            "",
        ] {
            let escaped = text.replace('\\', r"\\").replace('"', "\\\"");
            let query = text_literals_to_regex(&format!("text:\"{escaped}\""));
            assert!(!query.contains(['"', '\n']), "{query}");
            let Expr::Ocr(ocr) = parse_query(&query).unwrap() else {
                panic!("{query} is no OCR predicate");
            };
            let OcrPattern::Regex(pattern) = ocr.pattern else {
                panic!("{query} has no regex");
            };
            let found = regex::Regex::new(&pattern).unwrap().find(text).unwrap();
            assert_eq!(found.as_str(), text);
        }
    }

    #[test]
    fn diag_invalid_quantifier_range() {
        let err = parse_query("cat{5,2}").unwrap_err();
        let rendered = err.to_string();
        assert!(rendered.contains("E007"));
        assert!(rendered.contains("{2,5}"));
    }

    #[test]
    fn diag_confidence_out_of_range() {
        let err = parse_query("cat~1.5").unwrap_err();
        assert!(err.to_string().contains("E006"));
    }

    #[test]
    fn diag_unknown_anchor() {
        let err = parse_query("cat @middle-ish").unwrap_err();
        let rendered = err.to_string();
        assert!(rendered.contains("E004"));
        assert!(rendered.contains("@center"));
    }

    #[test]
    fn diag_unclosed_paren() {
        let err = parse_query("(cat | dog").unwrap_err();
        assert!(err.to_string().contains("unclosed parenthesis"));
    }

    #[test]
    fn diag_missing_rhs_spatial() {
        let err = parse_query("cat on").unwrap_err();
        assert!(err.to_string().contains("expected target object"));
    }

    #[test]
    fn diag_dangling_or() {
        let err = parse_query("cat |").unwrap_err();
        assert!(err.to_string().contains("expected expression after `|`"));
    }

    #[test]
    fn diag_dangling_negation() {
        let err = parse_query("-").unwrap_err();
        assert!(err.to_string().contains("expected expression after `-`"));
    }

    #[test]
    fn diag_unexpected_character() {
        let err = parse_query("cat $ dog").unwrap_err();
        assert!(err.to_string().contains("unexpected character `$`"));
    }

    // ---- Static Scope Checking Tests (FR-3.3 & FR-3.4) ----

    #[test]
    fn scope_rejects_classifier_in_spatial_relation() {
        let manifests = starter_manifests();
        let err = compile_query("blur on sofa", &manifests).unwrap_err();
        let rendered = err.to_string();
        assert!(rendered.contains("E101"));
        assert!(rendered.contains("core/quality"));
    }

    #[test]
    fn scope_rejects_ocr_when_no_ocr_installed() {
        let manifests: Vec<Manifest> = starter_manifests()
            .into_iter()
            .filter(|m| m.role != Role::Ocr)
            .collect();
        let err = compile_query(r#"text:"Error 500""#, &manifests).unwrap_err();
        let rendered = err.to_string();
        assert!(rendered.contains("E102"));
        assert!(rendered.contains("picgrep install ocr/rapid"));
    }

    #[test]
    fn scope_rejects_anchor_on_classifier() {
        let manifests = starter_manifests();
        let err = compile_query("blur @top", &manifests).unwrap_err();
        assert!(err.to_string().contains("E106"));
    }

    #[test]
    fn scope_resolves_aliases_and_records_note() {
        let manifests = starter_manifests();
        let rq = compile_query("cat on couch", &manifests).unwrap();
        assert!(rq
            .notes
            .iter()
            .any(|n| n.message.contains("couch") && n.message.contains("sofa")));
    }

    #[test]
    fn scope_detects_collision_and_allows_namespace() {
        let mut manifests = starter_manifests();
        manifests.push(factory_manifest());

        let err = compile_query("box", &manifests).unwrap_err();
        let rendered = err.to_string();
        assert!(rendered.contains("E104"));
        assert!(rendered.contains("factory:box"));

        let rq = compile_query("factory:box", &manifests).unwrap();
        assert_eq!(rq.requirements.len(), 1);
        assert_eq!(rq.requirements[0].package_id, "factory/inspect");
    }

    /// `starter_manifests()` plus `@bundle/lite`, `@bundle/cctv` and `@bundle/pro` YOLO sizes.
    fn manifests_with_yolo_sizes() -> Vec<Manifest> {
        let mut manifests = starter_manifests();
        let coco = manifests.iter().find(|m| m.id == "yolo/coco").unwrap();
        let variant = |id: &str, cost: CostTier| Manifest {
            id: id.into(),
            cost,
            ..coco.clone()
        };
        let nano = variant("yolo/coco-nano", CostTier::Low);
        let medium = variant("yolo/coco-m", CostTier::Medium);
        // Cheapest first, the order `list_installed()` returns.
        manifests.insert(0, nano);
        manifests.push(medium);
        manifests
    }

    #[test]
    fn scope_picks_one_size_when_several_yolo_packs_are_installed() {
        let manifests = manifests_with_yolo_sizes();
        for query in [
            "cat",
            "yolo:cat",
            "cat{2}",
            "red cup",
            "cat on sofa",
            "couch",
        ] {
            let rq = compile_query(query, &manifests).unwrap();
            let yolo: Vec<&str> = rq
                .requirements
                .iter()
                .map(|r| r.package_id.as_str())
                .filter(|id| id.starts_with("yolo/"))
                .collect();
            assert_eq!(yolo, vec!["yolo/coco"], "query `{query}`");
        }

        let rq = compile_query("cat", &manifests).unwrap();
        assert!(rq
            .notes
            .iter()
            .any(|n| n.message.contains("yolo/coco-nano") && n.message.contains("yolo/coco`")));

        // Without the default size, the shorter ID wins whatever the install order.
        let mut no_default = manifests.clone();
        no_default.retain(|m| m.id != "yolo/coco");
        let forward = compile_query("cat", &no_default).unwrap();
        no_default.reverse();
        let reversed = compile_query("cat", &no_default).unwrap();
        assert_eq!(forward.requirements[0].package_id, "yolo/coco-m");
        assert_eq!(reversed.requirements[0].package_id, "yolo/coco-m");
    }

    #[test]
    fn scope_still_reports_collision_across_namespaces_with_several_yolo_packs() {
        let mut manifests = manifests_with_yolo_sizes();
        manifests.push(factory_manifest());

        let rendered = compile_query("box", &manifests).unwrap_err().to_string();
        assert!(rendered.contains("E104"));
        // Each namespace is offered once.
        assert_eq!(rendered.matches("yolo:box").count(), 1);
        assert!(rendered.contains("factory:box"));
        assert!(compile_query("yolo:box", &manifests).is_ok());
    }

    #[test]
    fn scope_folds_whitespace_attribute_onto_detector_and_spatial() {
        let manifests = starter_manifests();
        let rq = compile_query("red mug left-of laptop", &manifests).unwrap();
        let ResolvedExpr::Spatial {
            lhs: ResolvedSpatialOperand::Term(t),
            relation,
            ..
        } = rq.expr
        else {
            panic!()
        };
        assert_eq!(relation, SpatialRelation::LeftOf);
        assert_eq!(t.canonical_name, "cup");
        assert_eq!(t.attrs.len(), 1);
        assert_eq!(t.attrs[0].canonical_name, "red");
        assert_eq!(t.attrs[0].package_id, "core/color");
    }

    #[test]
    fn scope_supports_colon_attribute_syntax() {
        let manifests = starter_manifests();
        let rq = compile_query("smiling:person", &manifests).unwrap();
        let ResolvedExpr::Term(t) = rq.expr else {
            panic!()
        };
        assert_eq!(t.canonical_name, "person");
        assert_eq!(t.attrs.len(), 1);
        assert_eq!(t.attrs[0].canonical_name, "smiling");
    }

    #[test]
    fn scope_falls_back_to_open_vocab_when_installed() {
        let manifests = starter_manifests();
        let rq = compile_query("cyberpunk_neon", &manifests).unwrap();
        assert_eq!(rq.requirements[0].package_id, "clip/open");
        assert_eq!(
            rq.requirements[0].open_vocab_prompts,
            vec!["cyberpunk_neon"]
        );
        assert!(rq.notes.iter().any(|n| n.message.contains("open-vocab")));
    }

    #[test]
    fn scope_rejects_unknown_term_without_open_vocab() {
        let manifests: Vec<Manifest> = starter_manifests()
            .into_iter()
            .filter(|m| m.role != Role::OpenVocab)
            .collect();
        let err = compile_query("unicorn", &manifests).unwrap_err();
        assert!(err.to_string().contains("E105"));
    }

    #[test]
    fn scope_orders_requirements_by_cost_cheapest_first() {
        let manifests = starter_manifests();
        let rq = compile_query("unicorn cat -blur", &manifests).unwrap();
        let costs: Vec<CostTier> = rq.requirements.iter().map(|r| r.cost).collect();
        assert_eq!(
            costs,
            vec![CostTier::VeryLow, CostTier::Medium, CostTier::High]
        );
    }

    // ---- Deterministic Evaluator & Short-Circuit Tests ----

    #[test]
    fn eval_exact_quantifier_on_spatial_relation() {
        let manifests = starter_manifests();
        let rq = compile_query("cat{2} on sofa", &manifests).unwrap();

        let mut ctx = EvalContext::new();
        ctx.insert(
            "yolo/coco",
            InferenceOutput {
                detections: vec![
                    det("sofa", 0.1, 0.5, 0.9, 0.95, 0.9),
                    det("cat", 0.2, 0.3, 0.4, 0.55, 0.85),
                    det("cat", 0.55, 0.32, 0.75, 0.55, 0.80),
                ],
                ..Default::default()
            },
        );

        let (matched, res) = evaluate(&rq.expr, &ctx);
        assert!(matched);
        assert_eq!(res.matched_boxes.len(), 3);

        // Adding a third cat on the sofa makes `cat{2} on sofa` FALSE!
        ctx.outputs
            .get_mut("yolo/coco")
            .unwrap()
            .detections
            .push(det("cat", 0.75, 0.35, 0.88, 0.55, 0.75));
        let (matched_3, _) = evaluate(&rq.expr, &ctx);
        assert!(!matched_3);
    }

    #[test]
    fn eval_strict_negation_guarantees_zero() {
        let manifests = starter_manifests();
        let rq = compile_query("cat -dog", &manifests).unwrap();

        let mut ctx = EvalContext::new();
        ctx.insert(
            "yolo/coco",
            InferenceOutput {
                detections: vec![det("cat", 0.2, 0.2, 0.5, 0.5, 0.9)],
                ..Default::default()
            },
        );
        assert!(evaluate(&rq.expr, &ctx).0);

        // Even a single dog at default conf makes `-dog` false
        ctx.outputs
            .get_mut("yolo/coco")
            .unwrap()
            .detections
            .push(det("dog", 0.6, 0.6, 0.8, 0.8, 0.4));
        assert!(!evaluate(&rq.expr, &ctx).0);
    }

    #[test]
    fn eval_negated_or_group() {
        let manifests = starter_manifests();
        let rq = compile_query("sofa -(cat | dog)", &manifests).unwrap();

        let mut ctx = EvalContext::new();
        ctx.insert(
            "yolo/coco",
            InferenceOutput {
                detections: vec![det("sofa", 0.1, 0.5, 0.9, 0.9, 0.9)],
                ..Default::default()
            },
        );
        assert!(evaluate(&rq.expr, &ctx).0);

        ctx.outputs
            .get_mut("yolo/coco")
            .unwrap()
            .detections
            .push(det("dog", 0.2, 0.2, 0.4, 0.4, 0.8));
        assert!(!evaluate(&rq.expr, &ctx).0);
    }

    #[test]
    fn eval_confidence_override_filters_low_score() {
        let manifests = starter_manifests();
        let rq = compile_query("cat~0.7", &manifests).unwrap();

        let mut ctx = EvalContext::new();
        ctx.insert(
            "yolo/coco",
            InferenceOutput {
                detections: vec![det("cat", 0.2, 0.2, 0.5, 0.5, 0.65)],
                ..Default::default()
            },
        );
        assert!(!evaluate(&rq.expr, &ctx).0);

        ctx.outputs.get_mut("yolo/coco").unwrap().detections[0].conf = 0.72;
        assert!(evaluate(&rq.expr, &ctx).0);
    }

    #[test]
    fn eval_quantifiers_question_star_range() {
        let manifests = starter_manifests();

        let rq_opt = compile_query("cat?", &manifests).unwrap();
        let rq_range = compile_query("cat{1,2}", &manifests).unwrap();
        let rq_open = compile_query("cat{2,}", &manifests).unwrap();
        let rq_star = compile_query("cat*", &manifests).unwrap();

        let mut ctx = EvalContext::new();
        ctx.insert("yolo/coco", InferenceOutput::default());
        assert!(evaluate(&rq_opt.expr, &ctx).0);
        assert!(evaluate(&rq_star.expr, &ctx).0);
        assert!(!evaluate(&rq_range.expr, &ctx).0);
        assert!(!evaluate(&rq_open.expr, &ctx).0);

        ctx.outputs
            .get_mut("yolo/coco")
            .unwrap()
            .detections
            .push(det("cat", 0.1, 0.1, 0.3, 0.3, 0.9));
        assert!(evaluate(&rq_opt.expr, &ctx).0);
        assert!(evaluate(&rq_range.expr, &ctx).0);
        assert!(!evaluate(&rq_open.expr, &ctx).0);

        ctx.outputs
            .get_mut("yolo/coco")
            .unwrap()
            .detections
            .push(det("cat", 0.5, 0.5, 0.7, 0.7, 0.9));
        assert!(!evaluate(&rq_opt.expr, &ctx).0);
        assert!(evaluate(&rq_range.expr, &ctx).0);
        assert!(evaluate(&rq_open.expr, &ctx).0);

        ctx.outputs
            .get_mut("yolo/coco")
            .unwrap()
            .detections
            .push(det("cat", 0.7, 0.7, 0.9, 0.9, 0.9));
        assert!(!evaluate(&rq_range.expr, &ctx).0);
        assert!(evaluate(&rq_open.expr, &ctx).0);
    }

    #[test]
    fn eval_attribute_matching_inline_and_enricher() {
        let manifests = starter_manifests();
        let rq = compile_query("red mug left-of laptop", &manifests).unwrap();

        let mut ctx = EvalContext::new();
        ctx.insert(
            "yolo/coco",
            InferenceOutput {
                detections: vec![
                    det_attr("cup", 0.1, 0.4, 0.25, 0.6, 0.9, &["red"]),
                    det("laptop", 0.35, 0.35, 0.75, 0.65, 0.95),
                ],
                ..Default::default()
            },
        );
        ctx.insert("core/color", InferenceOutput::default());
        assert!(evaluate(&rq.expr, &ctx).0);

        // Wrong color attribute -> false
        ctx.outputs.get_mut("yolo/coco").unwrap().detections[0].attrs = vec!["blue".into()];
        assert!(!evaluate(&rq.expr, &ctx).0);
    }

    #[test]
    fn eval_ocr_literal_regex_and_anchor() {
        let manifests = starter_manifests();
        let rq_lit = compile_query(r#"text:"Error 500" @top-left"#, &manifests).unwrap();
        let rq_re = compile_query(r#"text:/INV-\d+/"#, &manifests).unwrap();

        let mut ctx = EvalContext::new();
        ctx.insert(
            "ocr/rapid",
            InferenceOutput {
                ocr_spans: vec![
                    OcrSpan {
                        text: "HTTP Error 500 Internal".into(),
                        bbox: BoundingBox::new(0.05, 0.05, 0.3, 0.15),
                        conf: 0.92,
                    },
                    OcrSpan {
                        text: "Invoice INV-40291".into(),
                        bbox: BoundingBox::new(0.6, 0.7, 0.9, 0.8),
                        conf: 0.88,
                    },
                ],
                ..Default::default()
            },
        );

        assert!(evaluate(&rq_lit.expr, &ctx).0);
        assert!(evaluate(&rq_re.expr, &ctx).0);

        // Wrong anchor -> false
        let rq_wrong_anchor =
            compile_query(r#"text:"Error 500" @bottom-right"#, &manifests).unwrap();
        assert!(!evaluate(&rq_wrong_anchor.expr, &ctx).0);
    }

    #[test]
    fn eval_three_valued_short_circuit_and_or() {
        let manifests = starter_manifests();
        let rq = compile_query("-blur cat on sofa", &manifests).unwrap();

        // Only run `core/quality` (cheap) and image IS blurry -> short-circuits to False without `yolo/coco`!
        let mut ctx = EvalContext::new();
        ctx.insert(
            "core/quality",
            InferenceOutput {
                scene_tags: vec![SceneTag {
                    tag: "blur".into(),
                    conf: 0.9,
                }],
                ..Default::default()
            },
        );
        let partial = evaluate_partial(&rq.expr, &ctx);
        assert_eq!(partial.verdict, TriBool::False);

        // If image is NOT blurry -> Unknown until `yolo/coco` runs
        ctx.insert(
            "core/quality",
            InferenceOutput {
                scene_tags: vec![SceneTag {
                    tag: "sharp".into(),
                    conf: 0.9,
                }],
                ..Default::default()
            },
        );
        assert_eq!(evaluate_partial(&rq.expr, &ctx).verdict, TriBool::Unknown);

        // OR short-circuit: `blur | cat` resolves to True as soon as `blur` is True!
        let rq_or = compile_query("blur | cat", &manifests).unwrap();
        ctx.insert(
            "core/quality",
            InferenceOutput {
                scene_tags: vec![SceneTag {
                    tag: "blur".into(),
                    conf: 0.9,
                }],
                ..Default::default()
            },
        );
        assert_eq!(evaluate_partial(&rq_or.expr, &ctx).verdict, TriBool::True);
    }

    #[test]
    fn eval_spatial_in_and_inside() {
        let manifests = starter_manifests();
        let mut ctx = EvalContext::new();
        ctx.insert(
            "yolo/coco",
            InferenceOutput {
                detections: vec![
                    det("car", 0.1, 0.2, 0.9, 0.8, 0.95),
                    det("person", 0.3, 0.3, 0.6, 0.7, 0.9),
                ],
                ..Default::default()
            },
        );
        assert!(
            evaluate(
                &compile_query("person in car", &manifests).unwrap().expr,
                &ctx
            )
            .0
        );
        assert!(
            evaluate(
                &compile_query("person inside car", &manifests).unwrap().expr,
                &ctx
            )
            .0
        );
        assert!(
            !evaluate(
                &compile_query("car inside person", &manifests).unwrap().expr,
                &ctx
            )
            .0
        );
    }

    #[test]
    fn eval_group_quantifier() {
        let manifests = starter_manifests();
        let rq = compile_query("(cat | dog){2}", &manifests).unwrap();
        let mut ctx = EvalContext::new();
        ctx.insert(
            "yolo/coco",
            InferenceOutput {
                detections: vec![
                    det("cat", 0.1, 0.1, 0.3, 0.3, 0.9),
                    det("dog", 0.5, 0.5, 0.7, 0.7, 0.9),
                ],
                ..Default::default()
            },
        );
        assert!(evaluate(&rq.expr, &ctx).0);
    }

    #[test]
    fn eval_scene_tag_and_open_vocab() {
        let manifests = starter_manifests();
        let rq = compile_query("indoor cyberpunk_neon", &manifests).unwrap();
        let mut ctx = EvalContext::new();
        ctx.insert(
            "core/quality",
            InferenceOutput {
                scene_tags: vec![SceneTag {
                    tag: "indoor".into(),
                    conf: 0.8,
                }],
                ..Default::default()
            },
        );
        ctx.insert(
            "clip/open",
            InferenceOutput {
                scene_tags: vec![SceneTag {
                    tag: "cyberpunk_neon".into(),
                    conf: 0.4,
                }],
                ..Default::default()
            },
        );
        assert!(evaluate(&rq.expr, &ctx).0);
    }

    #[test]
    fn eval_hyphenated_identifiers_and_anchors() {
        let manifests = starter_manifests();
        let rq = compile_query("person @top-right", &manifests).unwrap();
        let mut ctx = EvalContext::new();
        ctx.insert(
            "yolo/coco",
            InferenceOutput {
                detections: vec![det("person", 0.7, 0.05, 0.95, 0.3, 0.9)],
                ..Default::default()
            },
        );
        assert!(evaluate(&rq.expr, &ctx).0);
    }

    #[test]
    fn eval_trace_contains_human_readable_details() {
        let manifests = starter_manifests();
        let rq = compile_query("cat -blur", &manifests).unwrap();
        let mut ctx = EvalContext::new();
        ctx.insert(
            "core/quality",
            InferenceOutput {
                scene_tags: vec![SceneTag {
                    tag: "blur".into(),
                    conf: 0.85,
                }],
                ..Default::default()
            },
        );
        ctx.insert(
            "yolo/coco",
            InferenceOutput {
                detections: vec![det("cat", 0.2, 0.2, 0.5, 0.5, 0.9)],
                ..Default::default()
            },
        );
        let (matched, res) = evaluate(&rq.expr, &ctx);
        assert!(!matched);
        assert_eq!(res.trace.children.len(), 2);
        assert_eq!(res.trace.children[0].verdict, TriBool::True);
        assert_eq!(res.trace.children[1].verdict, TriBool::False);
    }

    #[test]
    fn diag_renders_line_column_and_help() {
        let d = Diagnostic::new("E007", "bad range", Span::new(3, 8), "min > max")
            .with_help("try `{2,5}`");
        let rendered = d.render("cat{5,2} on sofa");
        assert!(rendered.contains("query:1:4"));
        assert!(rendered.contains("^^^^^ min > max"));
        assert!(rendered.contains("= help: try `{2,5}`"));
    }

    #[test]
    fn parse_escaped_string_and_regex_slash() {
        let Expr::Ocr(o1) = parse_query(r#"text:"say \"hi\"""#).unwrap() else {
            panic!()
        };
        assert_eq!(o1.pattern, OcrPattern::Literal("say \"hi\"".into()));

        let Expr::Ocr(o2) = parse_query(r#"text:/a\/b/"#).unwrap() else {
            panic!()
        };
        assert_eq!(o2.pattern, OcrPattern::Regex("a/b".into()));
    }

    #[test]
    fn scope_rejects_unknown_namespace() {
        let manifests = starter_manifests();
        let err = compile_query("unknown_ns:cat", &manifests).unwrap_err();
        assert!(err.to_string().contains("E103"));
    }

    #[test]
    fn scope_rejects_missing_term_in_valid_namespace() {
        let manifests = starter_manifests();
        let err = compile_query("yolo:unicorn", &manifests).unwrap_err();
        assert!(err.to_string().contains("E105"));
    }

    #[test]
    fn scope_prefers_detector_over_color_in_spatial_context() {
        let mut manifests = starter_manifests();
        manifests[1].tags.push("orange".into());
        manifests[2].classes.push("orange".into());

        // `orange on sofa` unambiguously selects detector `yolo/coco`!
        let rq = compile_query("orange on sofa", &manifests).unwrap();
        let ResolvedExpr::Spatial {
            lhs: ResolvedSpatialOperand::Term(t),
            ..
        } = rq.expr
        else {
            panic!()
        };
        assert_eq!(t.package_id, "yolo/coco");
    }

    #[test]
    fn parse_and_compile_clip_open_vocab_phrase_and_hybrid() {
        let manifests = starter_manifests();
        let rq = compile_query(r#"-blur clip:"wild animals in nature" -person"#, &manifests)
            .expect("hybrid clip query should compile");
        let pkg_ids: Vec<&str> = rq
            .requirements
            .iter()
            .map(|r| r.package_id.as_str())
            .collect();
        assert!(pkg_ids.contains(&"core/quality"));
        assert!(pkg_ids.contains(&"yolo/coco"));
        assert!(pkg_ids.contains(&"clip/open"));
        let clip_req = rq
            .requirements
            .iter()
            .find(|r| r.package_id == "clip/open")
            .unwrap();
        assert_eq!(clip_req.open_vocab_prompts, vec!["wild animals in nature"]);

        let rq2 = compile_query(
            r#"semantic:"outdoor sports and recreation"~0.22"#,
            &manifests,
        )
        .expect("semantic alias with confidence should compile");
        let clip_req2 = rq2
            .requirements
            .iter()
            .find(|r| r.package_id == "clip/open")
            .unwrap();
        assert_eq!(
            clip_req2.open_vocab_prompts,
            vec!["outdoor sports and recreation"]
        );
        let ResolvedExpr::Term(t) = rq2.expr else {
            panic!("expected single resolved term");
        };
        assert_eq!(t.package_id, "clip/open");
        assert_eq!(t.role, Role::OpenVocab);
        assert_eq!(t.canonical_name, "outdoor sports and recreation");
        assert!((t.conf_threshold - 0.22).abs() < 1e-6);
    }
}
