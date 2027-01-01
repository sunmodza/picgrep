//! What a compiled query means for the objects, tags and text found in one image.

mod common;

use common::*;
use picgrep_core::InferenceOutput;
use picgrep_dsl::{evaluate_partial, EvalContext, TriBool};

const TOP_LEFT: [f32; 4] = [0.05, 0.05, 0.25, 0.25];
const BOTTOM_RIGHT: [f32; 4] = [0.75, 0.75, 0.95, 0.95];

fn one(label: &str) -> Image {
    Image::new(vec![det(label, TOP_LEFT, &[])])
}

fn cat_and_dog() -> Image {
    Image::new(vec![
        det("cat", TOP_LEFT, &[]),
        det("dog", BOTTOM_RIGHT, &[]),
    ])
}

#[test]
fn quantified_group_counts_only_when_its_condition_is_true() {
    one("cat").assert_all(&[
        ("(cat dog)+", false),
        ("(cat dog){1}", false),
        ("(cat dog){0}", true),
        ("(cat -dog)+", true),
        ("(dog | person){0}", true),
    ]);
    cat_and_dog().assert_all(&[
        ("(cat -dog)+", false),
        ("(cat dog){2}", true),
        ("(cat person){2}", false),
    ]);
}

#[test]
fn quantified_group_of_tags_or_negations_counts_as_one() {
    let blurry = one("cat").with("core/quality", tags(&[("blur", 0.9)]));
    blurry.assert_all(&[
        ("(blur | dark)+", true),
        ("(blur | dark){1}", true),
        ("(blur | dark){0}", false),
        ("(-dog)+", true),
        ("(-cat)+", false),
    ]);
}

#[test]
fn group_counts_distinct_objects_and_the_subjects_of_a_relation() {
    one("cat").assert_all(&[("(cat | cat){2}", false), ("(cat | cat){1}", true)]);

    let cat_on_sofa = Image::new(vec![
        det("sofa", [0.1, 0.5, 0.9, 0.95], &[]),
        det("cat", [0.2, 0.3, 0.4, 0.55], &[]),
    ]);
    cat_on_sofa.assert_all(&[
        ("cat on sofa", true),
        ("(cat on sofa){1}", true),
        ("(cat on sofa){2}", false),
        ("(cat on sofa | sofa){2}", true),
    ]);
}

#[test]
fn two_objects_with_the_same_box_stay_two_objects() {
    let image = Image::new(vec![det("cat", TOP_LEFT, &[]), det("cat", TOP_LEFT, &[])]);
    image.assert_all(&[
        ("(cat | cat){2}", true),
        ("cat{2}", true),
        ("cat near cat", true),
    ]);
}

#[test]
fn quantified_group_waits_for_every_package_that_can_add_objects() {
    let mut ctx = EvalContext::new();
    ctx.insert("core/quality", tags(&[("blur", 0.9)]));
    assert_eq!(verdict("(blur | cat){2}", &ctx), TriBool::Unknown);
    // More objects cannot change these answers, so the detector is not needed.
    assert_eq!(verdict("(blur | cat)+", &ctx), TriBool::True);
    assert_eq!(verdict("(blur | cat){0}", &ctx), TriBool::False);
    assert_eq!(verdict("(-blur cat){2}", &ctx), TriBool::False);

    ctx.insert(
        "yolo/coco",
        dets(vec![
            det("cat", TOP_LEFT, &[]),
            det("cat", BOTTOM_RIGHT, &[]),
        ]),
    );
    assert_eq!(verdict("(blur | cat){2}", &ctx), TriBool::True);

    let mut ctx = EvalContext::new();
    ctx.insert("yolo/coco", dets(vec![det("cat", TOP_LEFT, &[])]));
    assert_eq!(verdict("(cat | text:/1042/){2}", &ctx), TriBool::Unknown);
    assert_eq!(verdict("(cat | text:/1042/){1}", &ctx), TriBool::Unknown);
    ctx.insert("ocr/rapid", spans(vec![text("INVOICE 1042", BOTTOM_RIGHT)]));
    assert_eq!(verdict("(cat | text:/1042/){2}", &ctx), TriBool::True);
    assert_eq!(verdict("(cat | text:/1042/){1}", &ctx), TriBool::False);
}

#[test]
fn group_anchor_applies_to_every_object_in_the_group() {
    one("cat").assert_all(&[
        ("(cat | dog) @bottom-right", false),
        ("(cat | dog) @top-left", true),
        ("(cat | dog)+ @bottom-right", false),
        ("(cat | dog)+ @top-left", true),
        ("((cat) | dog) @bottom-right", false),
        ("((cat | dog) @top) @left", true),
        ("((cat | dog) @top) @right", false),
        // There is no cat at the bottom right.
        ("(-cat) @bottom-right", true),
        ("-(cat | dog) @bottom-right", true),
        ("-(cat | dog) @top-left", false),
    ]);

    let cat_on_sofa = Image::new(vec![
        det("sofa", [0.1, 0.5, 0.9, 0.95], &[]),
        det("cat", [0.05, 0.3, 0.3, 0.55], &[]),
    ]);
    cat_on_sofa.assert_all(&[
        ("(cat on sofa) @left", true),
        ("(cat on sofa) @right", false),
        ("cat @left on sofa", true),
    ]);

    let words = Image::new(vec![]).with("ocr/rapid", spans(vec![text("SALE", TOP_LEFT)]));
    words.assert_all(&[
        (r#"(text:"SALE" | cat) @top-left"#, true),
        (r#"(text:"SALE" | cat) @bottom-right"#, false),
    ]);
}

#[test]
fn group_anchor_keeps_the_boxes_of_other_clauses() {
    let image = Image::new(vec![
        det("cat", TOP_LEFT, &[]),
        det("person", BOTTOM_RIGHT, &[]),
    ]);
    assert_eq!(
        image.labels("person, (cat | dog) @top-left"),
        ["cat", "person"]
    );
}

#[test]
fn an_object_is_never_related_to_itself() {
    one("person").assert_all(&[
        ("person near person", false),
        ("person in person", false),
        ("person{0} near person", true),
    ]);
    one("sofa").assert_all(&[("couch near sofa", false), ("sofa inside couch", false)]);

    let close = Image::new(vec![
        det("person", [0.1, 0.1, 0.3, 0.6], &[]),
        det("person", [0.3, 0.1, 0.5, 0.6], &[]),
    ]);
    assert!(close.matches("person near person"));
    assert_eq!(close.labels("person near person"), ["person", "person"]);
    assert!(close.matches("(person near person){2}"));

    let far = Image::new(vec![
        det("person", TOP_LEFT, &[]),
        det("person", BOTTOM_RIGHT, &[]),
    ]);
    assert!(!far.matches("person near person"));

    let word = Image::new(vec![]).with("ocr/rapid", spans(vec![text("a", TOP_LEFT)]));
    assert!(!word.matches("text:/a/ near text:/a/"));
    // Text and objects are different things even at the same position in their output.
    let both = one("cat").with("ocr/rapid", spans(vec![text("a", TOP_LEFT)]));
    assert!(both.matches("text:/a/ near cat"));
}

#[test]
fn target_quantifier_counts_the_objects_in_the_relation() {
    let sofa_a = det("sofa", [0.0, 0.5, 0.4, 0.95], &[]);
    let sofa_b = det("sofa", [0.6, 0.5, 1.0, 0.95], &[]);
    let cat = det("cat", [0.1, 0.3, 0.3, 0.55], &[]);

    Image::new(vec![sofa_a.clone(), sofa_b.clone(), cat]).assert_all(&[
        ("cat on sofa", true),
        ("cat on sofa{1}", true),
        ("cat on sofa{2}", false),
    ]);
    Image::new(vec![sofa_a.clone(), sofa_b]).assert_all(&[
        ("cat{0} on sofa", true),
        ("cat{0} on sofa{1}", false),
        ("cat{0} on sofa{2}", true),
    ]);
    Image::new(vec![sofa_a]).assert_all(&[("cat{0} on sofa{1}", true)]);
    Image::new(vec![]).assert_all(&[("cat{0} on sofa", false)]);
}

#[test]
fn matched_boxes_come_only_from_clauses_that_matched() {
    let image = Image::new(vec![
        det("cat", TOP_LEFT, &[]),
        det("person", BOTTOM_RIGHT, &[]),
    ]);
    assert_eq!(image.labels("(cat dog) | person"), ["person"]);
    assert_eq!(image.labels("(cat dog) | cat"), ["cat"]);
    assert_eq!(image.labels("cat, cat"), ["cat"]);
    assert_eq!(image.labels("cat | person"), ["cat", "person"]);
    assert!(image.labels("cat dog").is_empty());
    assert!(image.labels("(cat | person){3}").is_empty());
    assert!(!image.matches("(cat dog){1}"));
}

#[test]
fn colour_of_the_whole_image_does_not_decide_for_an_object() {
    let blue_cup = Image::new(vec![det("cup", TOP_LEFT, &["blue"])])
        .with("core/color", tags(&[("red", 0.9), ("blue", 0.2)]));
    blue_cup.assert_all(&[
        ("red cup", false),
        ("red:cup", false),
        ("blue cup", true),
        ("-(red cup)", true),
        ("-red:cup", true),
        ("red cup near cup", false),
        // Separate clauses still test the whole image.
        ("red, cup", true),
    ]);
}

#[test]
fn attribute_from_an_image_level_pack_still_uses_the_image_tags() {
    // Neither a classifier nor a custom enricher with a classifier runner looks at crops.
    for (role, runner) in [
        ("classifier", "onnx-classifier"),
        ("enricher", "onnx-classifier"),
    ] {
        let mut manifests = starter();
        manifests.push(manifest(
            "my/mood",
            role,
            "low",
            runner,
            0.5,
            "tags: [happy]",
        ));
        let query = picgrep_dsl::compile_query("happy:person", &manifests).unwrap();
        let happy = one("person").with("my/mood", tags(&[("happy", 0.9)]));
        let sad = one("person").with("my/mood", tags(&[("happy", 0.1)]));
        assert!(
            picgrep_dsl::evaluate(&query.expr, &happy.context()).0,
            "{role}"
        );
        assert!(
            !picgrep_dsl::evaluate(&query.expr, &sad.context()).0,
            "{role}"
        );
    }
}

#[test]
fn attribute_count_waits_for_the_enricher() {
    let mut ctx = EvalContext::new();
    let plain = || {
        vec![
            det("cup", TOP_LEFT, &["red"]),
            det("cup", BOTTOM_RIGHT, &[]),
        ]
    };
    ctx.insert("yolo/coco", dets(plain()));
    assert_eq!(verdict("red cup{1}", &ctx), TriBool::Unknown);
    assert_eq!(verdict("red cup", &ctx), TriBool::True);

    let mut enriched = plain();
    enriched[1].attrs.push("red".into());
    ctx.insert("yolo/coco", dets(enriched));
    ctx.insert("core/color", InferenceOutput::default());
    assert_eq!(verdict("red cup{1}", &ctx), TriBool::False);
    assert_eq!(verdict("red cup{2}", &ctx), TriBool::True);
}

#[test]
fn a_tag_the_model_did_not_report_is_absent_at_every_threshold() {
    let image = one("cat");
    image.assert_all(&[("blur~0", false), ("-blur~0", true), ("blur{0}", true)]);
    let faint = image.with("core/quality", tags(&[("blur", 0.01)]));
    faint.assert_all(&[("blur~0", true), ("-blur~0", false), ("blur", false)]);
}

#[test]
fn trace_shows_tag_scores_with_three_decimals() {
    let image = one("cat").with("core/quality", tags(&[("blur", 0.4963)]));
    let trace = evaluate_partial(&compile("blur").expr, &image.context()).trace;
    assert_eq!(trace.verdict, TriBool::False);
    assert!(trace.detail.contains("0.496"), "{}", trace.detail);
    assert!(trace.detail.contains("0.500"), "{}", trace.detail);
}

#[test]
fn positional_relations_work_in_both_directions() {
    let person_above_car = Image::new(vec![
        det("car", [0.5, 0.5, 0.9, 0.9], &[]),
        det("person", [0.55, 0.1, 0.75, 0.45], &[]),
    ]);
    person_above_car.assert_all(&[
        ("person above car", true),
        ("car below person", true),
        ("person near car", true),
        ("car above person", false),
        ("person below car", false),
    ]);

    let person_right_of_car = Image::new(vec![
        det("car", [0.1, 0.4, 0.4, 0.7], &[]),
        det("person", [0.5, 0.4, 0.7, 0.7], &[]),
    ]);
    person_right_of_car.assert_all(&[
        ("person right-of car", true),
        ("car left-of person", true),
        ("car right-of person", false),
        ("person left-of car", false),
    ]);

    let far_apart = Image::new(vec![
        det("car", [0.5, 0.5, 0.9, 0.9], &[]),
        det("person", [0.1, 0.1, 0.3, 0.3], &[]),
    ]);
    far_apart.assert_all(&[("person near car", false)]);
}

/// Every order in which the outputs of four packages can arrive.
fn orders() -> Vec<Vec<usize>> {
    let mut all = Vec::new();
    for a in 0..4usize {
        for b in 0..4 {
            for c in 0..4 {
                for d in 0..4 {
                    let order = vec![a, b, c, d];
                    if (0..4).all(|i| order.contains(&i)) {
                        all.push(order);
                    }
                }
            }
        }
    }
    all
}

#[test]
fn a_decided_verdict_never_changes_when_more_outputs_arrive() {
    let image = Image::new(vec![
        det("cat", TOP_LEFT, &["gray"]),
        det("cat", BOTTOM_RIGHT, &["blue", "gray"]),
        det("sofa", [0.0, 0.2, 0.6, 0.6], &[]),
    ])
    .with("core/quality", tags(&[("blur", 0.9)]))
    .with("core/color", tags(&[("red", 0.8), ("blue", 0.3)]))
    .with("ocr/rapid", spans(vec![text("A", TOP_LEFT)]));
    assert_eq!(orders().len(), 24);

    for query in [
        "(blur | cat){2}",
        "(blur | cat)+",
        "(cat | text:/A/){2}",
        "(cat | text:/A/){3}",
        "(cat | text:/A/){1}",
        "(blur | red | cat){0}",
        "((blur | cat){2} | text:/A/){3}",
        "(-blur | text:/A/)+",
        "(red cat | blur){1}",
        "blue cat{1}",
        "gray cat{2} -red:sofa",
        "-(blue:cat | text:/B/)",
        "(cat on sofa | text:/A/){2}",
        "gray cat near sofa{1} | dark",
        "(cat | dog) @top-left, blur",
    ] {
        let resolved = compile(query);
        let full = evaluate_partial(&resolved.expr, &image.context());
        assert!(full.verdict.is_known(), "`{query}` stays open");
        for order in orders() {
            let mut ctx = EvalContext::new();
            for i in order {
                let (id, output) = &image.outputs[i];
                ctx.insert(id.clone(), output.clone());
                let partial = evaluate_partial(&resolved.expr, &ctx);
                assert!(
                    !partial.verdict.is_known() || partial.verdict == full.verdict,
                    "`{query}` was {:?} too early",
                    partial.verdict
                );
            }
            let last = evaluate_partial(&resolved.expr, &ctx);
            assert_eq!(last.matched_boxes, full.matched_boxes, "`{query}`");
        }
    }
}
