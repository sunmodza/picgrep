//! Which pack answers a clause when several fit, and which notes say so.

mod common;

use common::*;
use picgrep_core::Manifest;
use picgrep_dsl::{
    choose_ocr_pack, choose_open_vocab_pack, compile_query, compile_query_with, narrow_candidates,
    PackPreferences, ResolvedQuery, ScopeNoteKind,
};

fn packages(query: &str, manifests: &[Manifest]) -> Vec<String> {
    let resolved = compile_query(query, manifests).unwrap_or_else(|e| panic!("`{query}`: {e}"));
    resolved
        .requirements
        .into_iter()
        .map(|r| r.package_id)
        .collect()
}

fn notes(query: &ResolvedQuery, kind: ScopeNoteKind) -> Vec<&str> {
    query
        .notes
        .iter()
        .filter(|n| n.kind == kind)
        .map(|n| n.message.as_str())
        .collect()
}

#[test]
fn one_object_detector_wins_over_pose_and_segmentation_packs() {
    let with_pose = registry_packs(&[
        "core/color",
        "core/quality",
        "ocr/rapid",
        "pose/movenet",
        "yolo/coco",
    ]);
    let vision_pro = registry_packs(&["pose/movenet", "seg/segformer", "detr/rtdetr-v2"]);
    assert_eq!(packages("person", &with_pose), ["yolo/coco"]);
    assert_eq!(packages("person", &vision_pro), ["detr/rtdetr-v2"]);
    assert_eq!(packages("person -car", &vision_pro), ["detr/rtdetr-v2"]);
    assert_eq!(packages("seg:person", &vision_pro), ["seg/segformer"]);
    assert_eq!(
        packages("person near car{2}", &vision_pro),
        ["detr/rtdetr-v2"]
    );
    assert!(packages(r#"-blur person text:"1042""#, &with_pose).contains(&"yolo/coco".into()));

    let resolved = compile_query("person", &vision_pro).unwrap();
    let notes = notes(&resolved, ScopeNoteKind::PackChoice);
    assert_eq!(notes.len(), 1);
    for id in ["pose/movenet", "seg/segformer", "using `detr/rtdetr-v2`"] {
        assert!(notes[0].contains(id), "{}", notes[0]);
    }
}

#[test]
fn object_detectors_of_two_namespaces_stay_ambiguous() {
    let both = registry_packs(&["detr/rtdetr-v2", "yolo/coco", "pose/movenet"]);
    let err = compile_query("person", &both).unwrap_err().to_string();
    assert!(err.contains("E104"), "{err}");
    assert!(err.contains("`detr:person`") && err.contains("`yolo:person`"));

    // The suggestion keeps the attribute: `smiling:yolo:person` is not valid syntax.
    let mut with_face = both.clone();
    with_face.extend(registry_packs(&["face/emotion"]));
    let err = compile_query("smiling:person", &with_face).unwrap_err();
    assert!(err.to_string().contains("`smiling yolo:person`"), "{err}");
    assert!(compile_query("smiling yolo:person", &with_face).is_ok());
}

#[test]
fn narrowing_leaves_a_colour_and_a_class_to_the_user() {
    let manifests = starter();
    let orange: Vec<&Manifest> = manifests
        .iter()
        .filter(|m| m.supports_term("orange"))
        .collect();
    assert_eq!(narrow_candidates(&orange).len(), 2);
    let cat: Vec<&Manifest> = manifests
        .iter()
        .filter(|m| m.supports_term("cat"))
        .collect();
    assert_eq!(narrow_candidates(&cat).len(), 1);
    assert!(narrow_candidates(&[]).is_empty());
}

#[test]
fn notes_name_every_ocr_and_open_vocab_pack_and_preferences_choose() {
    let manifests = registry_packs(&["clip/open", "clip/siglip2", "ocr/rapid", "ocr/server"]);
    let prefs = PackPreferences {
        ocr: Some("ocr/server".into()),
        open_vocab: Some("clip/siglip2".into()),
    };
    for (query, default, other) in [
        (r#"text:"x""#, "ocr/rapid", "ocr/server"),
        (r#"clip:"x""#, "clip/open", "clip/siglip2"),
        (r#"semantic:"แมว""#, "clip/open", "clip/siglip2"),
        ("lighthouse", "clip/open", "clip/siglip2"),
        ("outdoor", "clip/open", "clip/siglip2"),
    ] {
        let resolved = compile_query(query, &manifests).unwrap();
        assert_eq!(resolved.requirements[0].package_id, default, "`{query}`");
        let notes = notes(&resolved, ScopeNoteKind::PackChoice);
        assert_eq!(notes.len(), 1, "`{query}`: {notes:?}");
        assert!(notes[0].contains(default) && notes[0].contains(other));

        let preferred = compile_query_with(query, &manifests, &prefs).unwrap();
        assert_eq!(preferred.requirements[0].package_id, other, "`{query}`");
    }

    // The prefix still wins over the preference, and a missing preferred pack is reported.
    let prefs = PackPreferences {
        ocr: Some("ocr/english".into()),
        open_vocab: Some("vllm/qwen25-vl".into()),
    };
    let resolved = compile_query_with(r#"text:"x" clip:"y""#, &manifests, &prefs).unwrap();
    let notes = notes(&resolved, ScopeNoteKind::PackChoice).join("\n");
    assert!(
        notes.contains("`preferred_ocr` names `ocr/english`"),
        "{notes}"
    );
    assert!(resolved
        .requirements
        .iter()
        .all(|r| ["ocr/rapid", "clip/open"].contains(&r.package_id.as_str())));

    // One installed pack needs no note.
    let single = compile_query(r#"text:"x" clip:"y""#, &starter_with_clip()).unwrap();
    assert!(single.notes.is_empty(), "{:?}", single.notes);
}

#[test]
fn clip_prefix_uses_any_open_vocab_pack_when_there_is_no_clip_pack() {
    let mut manifests = starter();
    for query in [r#"clip:"x""#, r#"semantic:"x""#, "clip:x"] {
        let err = compile_query(query, &manifests).unwrap_err().to_string();
        assert!(err.contains("E105"), "{err}");
    }
    manifests.push(clip("my/clip"));
    for query in [r#"clip:"x""#, "clip:x", "clip:cat", r#"CLIP:"x""#] {
        let resolved = compile_query(query, &manifests).unwrap();
        assert_eq!(resolved.requirements[0].package_id, "my/clip", "`{query}`");
        assert!(notes(&resolved, ScopeNoteKind::PackChoice)[0].contains("my/clip"));
        assert!(notes(&resolved, ScopeNoteKind::OpenVocabFallback).is_empty());
    }
}

#[test]
fn only_a_bare_unknown_word_gives_the_note_that_is_always_shown() {
    let manifests = starter_with_clip();
    let shown = |query: &str| -> Vec<Option<String>> {
        compile_query(query, &manifests)
            .unwrap()
            .notes
            .into_iter()
            .filter(|n| n.kind.always_shown())
            .map(|n| n.term)
            .collect()
    };
    assert_eq!(shown("catt~0.2 -dog"), [Some("catt".to_string())]);
    assert_eq!(shown("uhd | (uhd cat)").len(), 1);
    for query in [
        r#"clip:"catt""#,
        "clip:catt",
        r#"semantic:"catt""#,
        "couch",
        "Cat",
        "outdoor",
        "-red car",
    ] {
        assert!(shown(query).is_empty(), "`{query}`");
    }
    let resolved = compile_query("couch", &manifests).unwrap();
    assert_eq!(notes(&resolved, ScopeNoteKind::Alias).len(), 1);
}

#[test]
fn hint_explains_a_negated_adjective() {
    let hints = |query: &str| {
        let resolved = compile_query(query, &starter()).unwrap();
        notes(&resolved, ScopeNoteKind::Hint).join("\n")
    };
    assert!(hints("-red car").contains("`-(red car)` or `-red:car`"));
    assert!(hints("-red car near person").contains("`-red:car`"));
    for query in ["-red, car", "-(red car)", "-red:car", "-blur car", "-red"] {
        assert_eq!(hints(query), "", "`{query}`");
    }
}

#[test]
fn pack_choice_helpers_follow_the_given_order() {
    let none = PackPreferences::default();
    let manifests = registry_packs(&["clip/open", "clip/siglip2", "ocr/rapid", "vllm/qwen25-vl"]);
    assert_eq!(
        choose_ocr_pack(&manifests, &none).unwrap().chosen.id,
        "ocr/rapid"
    );
    let clip = choose_open_vocab_pack(&manifests, Some("clip"), &none).unwrap();
    assert_eq!(
        (clip.chosen.id.as_str(), clip.candidates.len()),
        ("clip/open", 2)
    );
    let any = choose_open_vocab_pack(&manifests, None, &none).unwrap();
    assert_eq!(any.candidates.len(), 3);
    assert!(choose_open_vocab_pack(&manifests, Some("yolo"), &none).is_none());
    assert!(choose_ocr_pack(&starter()[..1], &none).is_none());
}
