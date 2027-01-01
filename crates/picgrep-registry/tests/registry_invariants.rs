//! Rules that the official manifests must keep. registry/tests/registry.test.mjs checks the same data,
//! and the website copy of it, for contributors without Rust.

use std::collections::BTreeSet;
use std::path::Path;

use picgrep_core::Manifest;
use picgrep_dsl::{compile_query, parse_query};
use picgrep_registry::starter::{load_embedded_bundles, load_embedded_manifests};

/// Named one by one, so that a new pack with 80 other classes is not held to this list.
const COCO_80_PACKS: [&str; 6] = [
    "yolo/coco",
    "yolo/coco-nano",
    "yolo/coco-tiny",
    "yolo/coco-m",
    "yolo/coco-l",
    "detr/rtdetr-v2",
];

const COCO_80: &str = "person bicycle car motorcycle airplane bus train truck boat traffic_light \
    fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe \
    backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat \
    baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana \
    apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed \
    dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink \
    refrigerator book clock vase scissors teddy_bear hair_drier toothbrush";

#[test]
fn files_named_in_preprocess_are_assets() {
    for m in load_embedded_manifests() {
        let pre = &m.preprocess;
        for file in [&pre.dict_file, &pre.tokenizer_file].into_iter().flatten() {
            let is_asset = m.assets.iter().any(|a| a.name == *file);
            assert!(is_asset, "{}: {file} is not in assets", m.id);
        }
        for file in m.weights.iter().chain(&m.assets) {
            assert!(file.url.starts_with("https://"), "{}: {}", m.id, file.url);
            assert!(file.size_bytes.is_some(), "{}: {}", m.id, file.name);
        }
    }
}

#[test]
fn vocabulary_is_unique_and_can_be_queried() {
    for m in load_embedded_manifests() {
        for terms in [&m.classes, &m.tags] {
            let unique: BTreeSet<_> = terms.iter().collect();
            assert_eq!(unique.len(), terms.len(), "{}: duplicate term", m.id);
        }
        let terms = m.vocab_terms();
        for (alias, target) in &m.aliases {
            assert!(
                terms.contains(&target.as_str()),
                "{}: {alias} -> {target}",
                m.id
            );
            assert!(
                !terms.contains(&alias.as_str()),
                "{}: {alias} hides a term",
                m.id
            );
        }
        let alone = [m.clone()];
        for term in &terms {
            assert!(!term.starts_with("coco_class_"), "{}: {term}", m.id);
            let spellings = m
                .aliases
                .iter()
                .filter(|(_, target)| target == term)
                .map(|(alias, _)| alias.as_str());
            let can_be_queried = std::iter::once(*term)
                .chain(spellings)
                .any(|name| compile_query(name, &alone).is_ok());
            assert!(can_be_queried, "{}: no query can contain `{term}`", m.id);
        }
    }
}

#[test]
fn coco_packs_list_the_coco_classes_in_order() {
    let manifests = load_embedded_manifests();
    for id in COCO_80_PACKS {
        let m = manifests.iter().find(|m| m.id == id).unwrap();
        let classes = m.classes.iter().map(|class| match class.as_str() {
            "sofa" => "couch",
            other => other,
        });
        assert!(classes.eq(COCO_80.split_whitespace()), "{id}");
        assert_eq!(m.resolve_alias("coco_class_43"), "knife", "{id}");
        assert_eq!(m.resolve_alias("coco_class_76"), "scissors", "{id}");
    }
}

#[test]
fn website_examples_are_valid_queries() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../website/data/catalog.js");
    let text = std::fs::read_to_string(path).unwrap();
    let json = text.split_once("window.PICGREP_CATALOG =").unwrap().1;
    let json = json.trim().trim_end_matches(';');
    let catalog: serde_json::Value = serde_json::from_str(json).unwrap();
    let packs = catalog["packs"].as_array().unwrap();
    assert_eq!(packs.len(), load_embedded_manifests().len());
    assert_eq!(
        catalog["bundles"].as_array().unwrap().len(),
        load_embedded_bundles().len()
    );
    let installed: Vec<Manifest> = load_embedded_manifests();
    for pack in packs {
        let id = pack["id"].as_str().unwrap();
        assert!(installed.iter().any(|m| m.id == id), "{id}");
        for example in pack["examples"].as_array().unwrap() {
            let query = example.as_str().unwrap();
            parse_query(query).unwrap_or_else(|e| panic!("{id}: `{query}`: {e}"));
        }
    }
}
