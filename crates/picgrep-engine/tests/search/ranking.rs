use std::path::Path;

use picgrep_core::{CostTier, PicgrepPaths};
use picgrep_engine::{
    can_rank, rank_records, MatchRecord, SearchEngine, SearchInput, SearchOptions, WarningKind,
};

use super::{names, quiet, search, write_photo, Packs};

/// Searches like the command line does with `--top` and `--limit`.
fn ranked(
    root: &Path,
    query: &str,
    top: Option<usize>,
    limit: Option<usize>,
    invert_match: bool,
) -> Vec<MatchRecord> {
    let packs = Packs::default().cats().clip();
    let engine = packs.engine(&root.join("c.sqlite"));
    let mut opts = SearchOptions {
        invert_match,
        ..quiet()
    };
    let (resolved, _) = engine.plan_query(query).unwrap();
    let keep = opts.set_result_limits(&resolved, top, limit);
    let input = SearchInput::Paths(vec![root.to_path_buf()]);
    let (mut found, _) = search(&engine, query, input, &opts).unwrap();
    if let Some(keep) = keep {
        rank_records(&mut found, keep);
    }
    found
}

fn photos(names: &[&str]) -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    for name in names {
        write_photo(tmp.path(), &format!("{name}.png"));
    }
    tmp
}

#[test]
fn top_fills_up_with_the_best_images_below_the_threshold() {
    let tmp = photos(&["dog10", "dog30", "dog20", "dog90"]);
    let top = |query: &str, n| names(&ranked(tmp.path(), query, Some(n), None, false));
    assert_eq!(top(r#"clip:"a dog""#, 3), ["dog90", "dog30", "dog20"]);
    // A threshold in the query is the user's decision.
    assert_eq!(top(r#"clip:"a dog"~0.25"#, 3), ["dog90", "dog30"]);
    assert_eq!(
        names(&ranked(tmp.path(), r#"clip:"a dog""#, None, None, false)),
        ["dog90"]
    );
}

#[test]
fn excluded_prompts_keep_their_threshold_and_do_not_rank() {
    let tmp = photos(&[
        "cat1_dog90",
        "cat2_dog10",
        "cat3_dog20_beach30",
        "dog5_beach70",
    ]);
    let top = |query: &str| {
        let with_top = names(&ranked(tmp.path(), query, Some(10), None, false));
        let mut sorted = with_top.clone();
        sorted.sort();
        let all = names(&ranked(tmp.path(), query, None, None, false));
        (with_top, sorted == all)
    };
    for query in [
        r#"cat -clip:"a dog""#,
        r#"clip:"a dog"{0}"#,
        r#"-(clip:"a dog" cat)"#,
        r#"-(-clip:"a dog")"#,
    ] {
        let (found, same_as_without_top) = top(query);
        assert!(
            !found.is_empty() && same_as_without_top,
            "{query}: {found:?}"
        );
    }
    assert_eq!(
        top(r#"clip:"a beach" -clip:"a dog""#).0,
        ["dog5_beach70", "cat3_dog20_beach30", "cat2_dog10"]
    );
}

#[test]
fn inverted_matches_are_listed_without_ranking() {
    let tmp = photos(&["dog10", "dog60", "dog90"]);
    let found = ranked(tmp.path(), r#"clip:"a dog""#, Some(5), None, true);
    assert_eq!(names(&found), ["dog10"]);
    let engine = Packs::default().clip().engine(&tmp.path().join("d.sqlite"));
    let (query, _) = engine.plan_query(r#"clip:"a dog""#).unwrap();
    assert!(can_rank(&query, false) && !can_rank(&query, true));
}

#[test]
fn an_or_only_returns_real_matches_and_ranks_them_by_the_best_branch() {
    let tmp = photos(&["cat1_dog5", "cat2_dog60", "dog10", "dog80", "none"]);
    let top = |query: &str| names(&ranked(tmp.path(), query, Some(4), None, false));
    assert_eq!(
        top(r#"cat | clip:"a dog""#),
        ["dog80", "cat2_dog60", "cat1_dog5"]
    );
    // With prompts only, every image is a candidate.
    assert_eq!(
        top(r#"clip:"a dog" | clip:"a beach""#)[..2],
        ["dog80", "cat2_dog60"]
    );
    assert_eq!(top(r#"clip:"a dog" | clip:"a beach""#).len(), 4);
}

#[test]
fn the_score_does_not_depend_on_which_model_runs_first() {
    let tmp = photos(&["dog90_beach60"]);
    for detector_ms in [1.0, 10_000.0] {
        let mut packs = Packs::default().cats().clip();
        for pack in &mut packs.manifests {
            pack.cost = CostTier::High;
            let is_detector = pack.id == "yolo/coco";
            pack.est_ms = Some(if is_detector { detector_ms } else { 100.0 });
        }
        let engine = packs.engine(&tmp.path().join(format!("{detector_ms}.sqlite")));
        let mut opts = quiet();
        let query = r#"(clip:"a dog" cat) | clip:"a beach""#;
        let (resolved, _) = engine.plan_query(query).unwrap();
        opts.set_result_limits(&resolved, Some(5), None);
        let input = SearchInput::Paths(vec![tmp.path().to_path_buf()]);
        let (found, _) = search(&engine, query, input, &opts).unwrap();
        assert_eq!(found[0].similarity_score, Some(0.6), "{detector_ms} ms");
    }
}

#[test]
fn several_wanted_prompts_rank_by_the_worst_one() {
    let tmp = photos(&["dog90_beach10", "dog40_beach45", "dog10_beach80"]);
    let found = ranked(
        tmp.path(),
        r#"clip:"a dog" clip:"a beach""#,
        Some(1),
        None,
        false,
    );
    assert_eq!(names(&found), ["dog40_beach45"]);
    assert_eq!(found[0].similarity_score, Some(0.4));
}

#[test]
fn a_limit_of_zero_returns_nothing() {
    let tmp = photos(&["cat1_dog90", "cat2_dog80"]);
    for query in ["cat", r#"clip:"a dog""#] {
        for (top, limit) in [(Some(0), None), (None, Some(0)), (Some(0), Some(5))] {
            let found = ranked(tmp.path(), query, top, limit, false);
            assert!(found.is_empty(), "{query} {top:?} {limit:?}");
        }
    }
    assert_eq!(ranked(tmp.path(), "cat", Some(1), None, false).len(), 1);
    assert_eq!(
        ranked(tmp.path(), r#"clip:"a dog""#, Some(5), Some(1), false).len(),
        1
    );

    let paths = PicgrepPaths::from_root(tmp.path().join("home"));
    let engine = SearchEngine::for_similarity(&paths, true).unwrap();
    let opts = SearchOptions {
        limit: Some(0),
        ..quiet()
    };
    let input = SearchInput::Paths(vec![tmp.path().to_path_buf()]);
    let (found, scanned, _) = engine
        .execute_similarity_only(&[1.0], input, &opts)
        .unwrap();
    assert_eq!((found.len(), scanned), (0, 0));
}

#[test]
fn a_guess_by_an_open_vocabulary_model_is_announced_once() {
    let tmp = photos(&["dog90", "dog80"]);
    let engine = Packs::default()
        .cats()
        .clip()
        .engine(&tmp.path().join("c.sqlite"));
    let run = |query: &str| {
        let opts = quiet();
        let input = SearchInput::Paths(vec![tmp.path().to_path_buf()]);
        let (_, summary) = search(&engine, query, input, &opts).unwrap();
        let explained = summary.format_explain();
        (opts.warnings.all(), summary.notes, explained)
    };
    let (warnings, notes, explained) = run("dog");
    assert_eq!((warnings.len(), notes.len()), (1, 1));
    // `--explain` prints this text below the warning.
    assert!(!explained.contains("Notes:"), "{explained}");
    assert!(run("Cat").2.contains("Notes:"));
    assert_eq!(warnings[0].kind, WarningKind::OpenVocabFallback);
    assert!(warnings[0].to_line().starts_with("note: term `dog`"));
    assert!(run(r#"cat clip:"a dog""#).0.is_empty());
}
