use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use picgrep_cache::CacheStore;
use picgrep_core::{
    InferenceOutput, Manifest, PicgrepConfig, PicgrepPaths, SceneTag, WeightSource,
};
use picgrep_engine::{
    advise_query_with, pack_preferences, EngineError, ExecutionPlan, PlanReadiness,
    QueryPlanReport, SearchEngine, SearchInput, SearchOptions, WarningKind,
};
use picgrep_runners::RunnerError;

use super::{manifest, names, quiet, search, write_photo, Packs};

fn folder(path: &Path) -> SearchInput {
    SearchInput::Paths(vec![path.to_path_buf()])
}

fn nothing(_: &str, _: f32, _: &[String]) -> InferenceOutput {
    InferenceOutput::default()
}

#[test]
fn a_pack_with_new_weights_does_not_get_the_old_results() {
    let tmp = tempfile::tempdir().unwrap();
    write_photo(tmp.path(), "cat.png");
    let db = tmp.path().join("c.sqlite");
    let mut packs = Packs::default().cats();
    for (classes, calls) in [(&["cat"][..], 1), (&["cat"], 1), (&["cat", "dog"], 2)] {
        packs.manifests[0].classes = classes.iter().map(|c| c.to_string()).collect();
        let engine = packs.engine(&db);
        search(&engine, "cat", folder(tmp.path()), &quiet()).unwrap();
        assert_eq!(packs.calls(), calls, "{classes:?}");
        // The measured time belongs to the same revision.
        let (_, plan) = engine.plan_query("cat").unwrap();
        assert!(plan.stages[0].adaptive_timing);
        assert_eq!(plan.stages[0].package_version, "1.0.0");
    }
}

#[test]
fn a_plugin_answer_is_only_reused_for_the_same_prompts() {
    let tmp = tempfile::tempdir().unwrap();
    write_photo(tmp.path(), "a.png");
    let agrees = |_: &str, _: f32, prompts: &[String]| InferenceOutput {
        scene_tags: prompts
            .iter()
            .map(|p| SceneTag {
                tag: p.clone(),
                conf: 0.9,
            })
            .collect(),
        ..Default::default()
    };
    let pack = manifest("toy/vlm", "open_vocab", "plugin-jsonrpc", &[]);
    let packs = Packs::default().add(pack, Box::new(agrees), Box::new(|_| Ok(())));
    let engine = packs.engine(&tmp.path().join("c.sqlite"));
    for (query, calls) in [
        (r#"toy:"a unicorn""#, 1),
        (r#"toy:"a dragon""#, 2),
        (r#"toy:"a unicorn""#, 2),
        (r#"toy:"a unicorn" toy:"a dragon""#, 3),
        (r#"toy:"a dragon" toy:"a unicorn""#, 3),
    ] {
        let (found, _) = search(&engine, query, folder(tmp.path()), &quiet()).unwrap();
        assert_eq!(found.len(), 1, "{query}");
        assert_eq!(packs.calls(), calls, "{query}");
    }
}

#[test]
fn clip_scores_new_prompts_from_the_saved_embedding() {
    let tmp = tempfile::tempdir().unwrap();
    write_photo(tmp.path(), "dog80_beach60.png");
    let packs = Packs::default().clip();
    let engine = packs.engine(&tmp.path().join("c.sqlite"));
    for query in [
        r#"clip:"a dog""#,
        r#"clip:"a beach""#,
        r#"clip:"a dog"~0.7"#,
    ] {
        let (found, _) = search(&engine, query, folder(tmp.path()), &quiet()).unwrap();
        assert_eq!(found.len(), 1, "{query}");
    }
    assert_eq!(packs.calls(), 1);
}

#[test]
fn a_cached_result_does_not_bypass_the_megapixel_limit() {
    let tmp = tempfile::tempdir().unwrap();
    write_photo(tmp.path(), "cat.png"); // 64 pixels
    let packs = Packs::default().cats();
    let engine = packs.engine(&tmp.path().join("c.sqlite"));
    let run = |max_megapixels| {
        let opts = SearchOptions {
            max_megapixels,
            ..quiet()
        };
        let (found, summary) = search(&engine, "cat", folder(tmp.path()), &opts).unwrap();
        (found.len(), summary.corrupt_skipped)
    };
    for _ in 0..2 {
        assert_eq!(run(None), (1, 0));
        assert_eq!(run(Some(0.000_01)), (0, 1));
        assert_eq!(run(Some(100.0)), (1, 0));
        assert_eq!(run(Some(0.0)), (1, 0));
        assert_eq!(run(Some(500.0)), (1, 0));
    }
    // What passes the default limit passes a higher one, so the model ran once.
    assert_eq!(packs.calls(), 1);
}

#[test]
fn a_damaged_row_is_computed_again_and_repaired() {
    let tmp = tempfile::tempdir().unwrap();
    for name in ["cat1.png", "cat2.png"] {
        write_photo(tmp.path(), name);
    }
    let db = tmp.path().join("c.sqlite");
    let packs = Packs::default().cats();
    search(&packs.engine(&db), "cat", folder(tmp.path()), &quiet()).unwrap();
    let damaged = rusqlite::Connection::open(&db).unwrap();
    damaged
        .execute("UPDATE inference_cache SET payload = x'0011'", [])
        .unwrap();
    drop(damaged);

    for calls in [4, 4] {
        let opts = quiet();
        let (found, _) = search(&packs.engine(&db), "cat", folder(tmp.path()), &opts).unwrap();
        assert_eq!(names(&found), ["cat1", "cat2"]);
        assert_eq!(packs.calls(), calls);
        assert!(opts.warnings.all().is_empty());
    }
}

#[test]
fn a_cache_that_cannot_be_written_costs_one_warning_and_no_result() {
    let tmp = tempfile::tempdir().unwrap();
    for i in 0..5 {
        write_photo(tmp.path(), &format!("cat{i}.png"));
    }
    let db = tmp.path().join("c.sqlite");
    let packs = Packs::default().cats();
    let engine = packs.engine(&db);
    rusqlite::Connection::open(&db)
        .unwrap()
        .execute_batch(
            "CREATE TRIGGER full BEFORE INSERT ON inference_cache
             BEGIN SELECT RAISE(ABORT, 'disk is full'); END;",
        )
        .unwrap();
    let opts = SearchOptions {
        chunk_size: 1,
        ..quiet()
    };
    let (found, _) = search(&engine, "cat", folder(tmp.path()), &opts).unwrap();
    assert_eq!(found.len(), 5);
    let warnings = opts.warnings.all();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert_eq!(warnings[0].kind, WarningKind::CacheNotSaved);
    assert!(warnings[0].message.contains("disk is full"));
}

#[test]
fn a_repeat_search_runs_every_attribute_model_again() {
    let tmp = tempfile::tempdir().unwrap();
    write_photo(tmp.path(), "cat.png");
    let adds = |attr: &'static str| {
        move |d: &mut picgrep_core::Detection| {
            d.attrs.push(attr.to_string());
            Ok(())
        }
    };
    let color = manifest("core/color", "enricher", "builtin/color", &["red"]);
    let mood = manifest("face/emotion", "enricher", "onnx-enricher", &["happy"]);
    let packs = Packs::default()
        .cats()
        .add(color, Box::new(nothing), Box::new(adds("red")))
        .add(mood, Box::new(nothing), Box::new(adds("happy")));
    let engine = packs.engine(&tmp.path().join("c.sqlite"));
    for query in [
        "happy:cat red:cat",
        "happy:cat red:cat",
        "red:cat",
        "red happy cat",
    ] {
        let (found, _) = search(&engine, query, folder(tmp.path()), &quiet()).unwrap();
        assert_eq!(found.len(), 1, "{query}");
    }
}

#[test]
fn a_failing_attribute_model_is_an_error_also_on_a_cached_run() {
    let tmp = tempfile::tempdir().unwrap();
    write_photo(tmp.path(), "cat.png");
    let fails = Arc::new(AtomicBool::new(false));
    let enrich = {
        let fails = Arc::clone(&fails);
        move |_: &mut picgrep_core::Detection| match fails.load(Ordering::SeqCst) {
            true => Err(RunnerError::Onnx("weights are gone".into())),
            false => Ok(()),
        }
    };
    let mood = manifest("face/emotion", "enricher", "onnx-enricher", &["happy"]);
    let packs = Packs::default()
        .cats()
        .add(mood, Box::new(nothing), Box::new(enrich));
    let engine = packs.engine(&tmp.path().join("c.sqlite"));
    assert!(search(&engine, "happy:cat", folder(tmp.path()), &quiet()).is_ok());
    fails.store(true, Ordering::SeqCst);
    let err = search(&engine, "happy:cat", folder(tmp.path()), &quiet()).unwrap_err();
    assert!(err.to_string().contains("weights are gone"), "{err}");
}

#[test]
fn a_broken_package_only_fails_the_queries_that_need_it() {
    let tmp = tempfile::tempdir().unwrap();
    let photo = image::RgbImage::from_pixel(32, 32, image::Rgb([220, 20, 20]));
    photo.save(tmp.path().join("red.png")).unwrap();
    let color = manifest("core/color", "enricher", "builtin/color", &["red"]);
    let future = manifest("new/model", "detector", "onnx-from-the-future", &["robot"]);
    let paths = PicgrepPaths::from_root(tmp.path().join("home"));
    let cache = Arc::new(CacheStore::open_in_memory().unwrap());
    let engine = SearchEngine::from_installed(
        vec![color.clone(), future.clone()],
        &paths,
        &PicgrepConfig::default(),
        cache,
    )
    .unwrap();
    let (found, _) = search(&engine, "red", folder(tmp.path()), &quiet()).unwrap();
    assert_eq!(found.len(), 1);
    for query in ["robot", "red | robot"] {
        let err = search(&engine, query, folder(tmp.path()), &quiet()).unwrap_err();
        assert!(matches!(err, EngineError::UnusablePackage { .. }), "{err}");
        assert!(
            err.to_string().contains("picgrep remove new/model"),
            "{err}"
        );
        // Both kinds of plan say the same.
        let refused = engine.plan_query(query).unwrap_err();
        assert_eq!(refused.to_string(), err.to_string());
        let advice = advise(query, &[color.clone(), future.clone()]);
        assert_eq!(advice.readiness, PlanReadiness::NeedsQueryFix, "{query}");
        assert_eq!(advice.warnings, [err.to_string()]);
    }
    assert!(engine.plan_query("red").is_ok());
    let advice = advise("red", &[color.clone(), future]);
    assert_eq!(advice.readiness, PlanReadiness::Ready);

    // An ONNX pack without weights, as the object, as its attribute and for text.
    let cats = manifest("no/weights", "detector", "onnx-yolo", &["cat"]);
    let dogs = manifest("my/dogs", "detector", "builtin/quality", &["dog"]);
    let mood = manifest("no/mood", "enricher", "onnx-enricher", &["happy"]);
    let ocr = manifest("no/ocr", "ocr", "onnx-ocr", &[]);
    for (query, packs) in [
        ("red cat", vec![color.clone(), cats]),
        ("happy dog", vec![dogs, mood]),
        ("red text:\"a\"", vec![color, ocr]),
    ] {
        let broken = packs[1].id.clone();
        let advice = advise(query, &packs);
        assert_eq!(advice.readiness, PlanReadiness::NeedsQueryFix, "{query}");
        assert!(advice.warnings[0].contains(&broken), "{query}");
    }
}

fn advise(query: &str, installed: &[Manifest]) -> QueryPlanReport {
    advise_query_with(query, installed, &[], &[], &Default::default()).unwrap()
}

#[test]
fn plans_and_searches_use_the_packs_that_the_config_prefers() {
    let tmp = tempfile::tempdir().unwrap();
    let pack = |id: &str, role: &str, runner: &str| -> Manifest {
        let mut pack = manifest(id, role, runner, &[]);
        pack.weights = vec![WeightSource {
            name: "model.onnx".into(),
            url: "https://example.com/model.onnx".into(),
            sha256: "0".repeat(64),
            size_bytes: Some(1),
        }];
        pack
    };
    let manifests = [
        pack("ocr/one", "ocr", "onnx-ocr"),
        pack("ocr/two", "ocr", "onnx-ocr"),
        pack("clip/one", "open_vocab", "onnx-clip"),
        pack("clip/two", "open_vocab", "onnx-clip"),
    ];
    let paths = PicgrepPaths::from_root(tmp.path());
    let configured = PicgrepConfig {
        preferred_ocr: Some("ocr/two".into()),
        preferred_open_vocab: Some("clip/two".into()),
        ..Default::default()
    };
    for (config, number) in [(PicgrepConfig::default(), "one"), (configured, "two")] {
        let cache = Arc::new(CacheStore::open_in_memory().unwrap());
        let engine =
            SearchEngine::from_installed(manifests.to_vec(), &paths, &config, cache).unwrap();
        for (query, kind) in [
            ("text:\"a\"", "ocr"),
            ("clip:\"a\"", "clip"),
            ("unicorn", "clip"),
        ] {
            let used = |plan: &ExecutionPlan| plan.stages[0].package_id.clone();
            let expected = format!("{kind}/{number}");
            assert_eq!(used(&engine.plan_query(query).unwrap().1), expected);
            let nothing = SearchInput::StdinPaths(Vec::new());
            let (_, run) = search(&engine, query, nothing, &quiet()).unwrap();
            assert_eq!(used(&run.plan), expected);
            // `picgrep plan` does not count a guess at a bare word as an answer.
            if query != "unicorn" {
                let prefs = pack_preferences(&config);
                let advice = advise_query_with(query, &manifests, &[], &[], &prefs).unwrap();
                assert_eq!(advice.installed_packs_used[0].id, expected);
            }
        }
    }
}
