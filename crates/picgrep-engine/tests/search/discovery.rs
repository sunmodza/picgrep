use std::fs;
use std::path::{Path, PathBuf};

use picgrep_engine::{
    missing_paths, reference_embedding, EngineError, SearchInput, SearchOptions, WarningKind,
};

use super::{quiet, search, write_photo, Packs};

/// The searched images relative to `root`, in order, with `/` between folders.
fn searched(
    root: &Path,
    input: SearchInput,
    opts: &SearchOptions,
) -> Result<Vec<String>, EngineError> {
    let engine = Packs::default().cats().engine(&root.join("cache.sqlite"));
    let (found, _) = search(&engine, "cat | -cat", input, opts)?;
    let relative = |path: &Path| {
        let path = path.strip_prefix(root).unwrap_or(path);
        path.to_string_lossy().replace('\\', "/")
    };
    Ok(found.iter().map(|r| relative(&r.path)).collect())
}

fn excluding(patterns: &[&str]) -> SearchOptions {
    SearchOptions {
        exclude_patterns: patterns.iter().map(|p| p.to_string()).collect(),
        ..quiet()
    }
}

fn all_photos(root: &Path, patterns: &[&str]) -> Vec<String> {
    let input = SearchInput::Paths(vec![root.to_path_buf()]);
    searched(root, input, &excluding(patterns)).unwrap()
}

#[test]
fn junk_folders_are_skipped_unless_a_pattern_includes_them() {
    let tmp = tempfile::tempdir().unwrap();
    for name in [
        "b.jpg",
        "a/2.jpg",
        "a/1.jpg",
        ".hidden.jpg",
        "node_modules/n.jpg",
        ".git/g.jpg",
        "@eaDir/thumb.jpg",
    ] {
        write_photo(tmp.path(), name);
    }
    fs::write(tmp.path().join("notes.txt"), "x").unwrap();
    let usual = [".hidden.jpg", "a/1.jpg", "a/2.jpg", "b.jpg"];
    assert_eq!(all_photos(tmp.path(), &[]), usual);
    assert_eq!(
        all_photos(tmp.path(), &["!node_modules"]),
        [&usual[..], &["node_modules/n.jpg"]].concat()
    );
    let only_top = SearchOptions {
        recursive: false,
        ..quiet()
    };
    let input = SearchInput::Paths(vec![tmp.path().to_path_buf()]);
    assert_eq!(
        searched(tmp.path(), input, &only_top).unwrap(),
        [".hidden.jpg", "b.jpg"]
    );
}

#[test]
fn a_searched_folder_is_never_skipped_for_its_own_name() {
    let tmp = tempfile::tempdir().unwrap();
    write_photo(tmp.path(), "node_modules/n.jpg");
    let input = || SearchInput::Paths(vec![tmp.path().join("node_modules")]);
    for opts in [quiet(), excluding(&["node_modules"])] {
        assert_eq!(
            searched(tmp.path(), input(), &opts).unwrap(),
            ["node_modules/n.jpg"]
        );
    }
}

#[test]
fn exclude_patterns_follow_the_rules_of_gitignore() {
    let tmp = tempfile::tempdir().unwrap();
    for name in [
        "p1.jpg",
        "p2.jpg",
        "sub/p1.jpg",
        "sub/deep/s.jpg",
        "#r/x.jpg",
    ] {
        write_photo(tmp.path(), name);
    }
    let cases: [(&[&str], &[&str]); 9] = [
        (&["p*"], &["#r/x.jpg", "sub/deep/s.jpg"]),
        (
            &["p*", "!p2.jpg"],
            &["#r/x.jpg", "p2.jpg", "sub/deep/s.jpg"],
        ),
        (
            &["/p1.jpg"],
            &["#r/x.jpg", "p2.jpg", "sub/deep/s.jpg", "sub/p1.jpg"],
        ),
        (
            &["./p1.jpg"],
            &["#r/x.jpg", "p2.jpg", "sub/deep/s.jpg", "sub/p1.jpg"],
        ),
        (&["sub/"], &["#r/x.jpg", "p1.jpg", "p2.jpg"]),
        (
            &["sub/deep"],
            &["#r/x.jpg", "p1.jpg", "p2.jpg", "sub/p1.jpg"],
        ),
        (
            &["sub/*.jpg"],
            &["#r/x.jpg", "p1.jpg", "p2.jpg", "sub/deep/s.jpg"],
        ),
        (
            &["#r"],
            &["p1.jpg", "p2.jpg", "sub/deep/s.jpg", "sub/p1.jpg"],
        ),
        (&["*.{png,jpg}"], &[]),
    ];
    for (patterns, expected) in cases {
        assert_eq!(all_photos(tmp.path(), patterns), expected, "{patterns:?}");
    }
}

#[test]
fn a_pattern_may_repeat_the_path_of_the_searched_folder() {
    let tmp = tempfile::tempdir().unwrap();
    for name in ["a.jpg", "private/b.jpg", "x/private/c.jpg"] {
        write_photo(&tmp.path().join("photos"), name);
    }
    let root = tmp.path().join("photos");
    for separator in if cfg!(windows) {
        ["/", "\\"]
    } else {
        ["/", "/"]
    } {
        let pattern = format!("{}{separator}private", root.display());
        assert_eq!(
            all_photos(&root, &[&pattern]),
            ["a.jpg", "x/private/c.jpg"],
            "{pattern}"
        );
    }
}

#[test]
fn excludes_also_apply_to_files_named_one_by_one() {
    let tmp = tempfile::tempdir().unwrap();
    let paths: Vec<PathBuf> = ["a.jpg", "private/b.jpg", "c.png"]
        .iter()
        .map(|name| write_photo(tmp.path(), name))
        .collect();
    for input in [SearchInput::Paths, SearchInput::StdinPaths] {
        let opts = excluding(&["private", "*.png"]);
        assert_eq!(
            searched(tmp.path(), input(paths.clone()), &opts).unwrap(),
            ["a.jpg"]
        );
    }
}

#[test]
fn a_file_outside_the_current_folder_is_not_hidden_by_the_dots_in_its_path() {
    let tmp = tempfile::tempdir().unwrap();
    // Tests run in the folder of their crate.
    let photo = PathBuf::from("../../docs/assets/demo_contact_sheet.jpg");
    for input in [SearchInput::Paths, SearchInput::StdinPaths] {
        let found = searched(tmp.path(), input(vec![photo.clone()]), &excluding(&[".*"]));
        assert_eq!(found.unwrap().len(), 1);
    }
}

#[test]
fn excluding_every_named_file_is_reported_once() {
    let tmp = tempfile::tempdir().unwrap();
    let paths: Vec<PathBuf> = ["tmp/photos/a.jpg", "tmp/photos/b.jpg"]
        .iter()
        .map(|name| write_photo(tmp.path(), name))
        .collect();
    for input in [SearchInput::Paths, SearchInput::StdinPaths] {
        let kinds = |patterns: &[&str]| {
            let opts = excluding(patterns);
            searched(tmp.path(), input(paths.clone()), &opts).unwrap();
            let warnings = opts.warnings.all();
            warnings.iter().map(|w| w.kind).collect::<Vec<_>>()
        };
        assert_eq!(kinds(&["tmp"]), [WarningKind::AllFilesExcluded]);
        assert!(kinds(&["a.jpg"]).is_empty());
    }
    let folder = SearchInput::Paths(vec![tmp.path().join("tmp/photos")]);
    assert_eq!(
        searched(tmp.path(), folder, &excluding(&["tmp"])).unwrap(),
        ["tmp/photos/a.jpg", "tmp/photos/b.jpg"]
    );
}

#[test]
fn an_invalid_pattern_stops_the_search_and_is_named() {
    let tmp = tempfile::tempdir().unwrap();
    let photo = write_photo(tmp.path(), "a.jpg");
    for input in [
        SearchInput::Paths(vec![tmp.path().to_path_buf()]),
        SearchInput::StdinPaths(vec![photo.clone()]),
    ] {
        for pattern in ["p[1", "{a,b", "[z-a]"] {
            let err = searched(tmp.path(), input.clone(), &excluding(&["*.gif", pattern]))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains(&format!("exclude pattern `{pattern}`")),
                "{err}"
            );
        }
    }
}

#[test]
fn a_raw_and_jpeg_pair_counts_once_but_an_excluded_jpeg_hides_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    for name in ["a.JPG", "a.nef", "b.nef", "c.jpeg", "c.DNG"] {
        write_photo(tmp.path(), name);
    }
    fs::create_dir(tmp.path().join("b.jpg")).unwrap();
    let scanned = |patterns: &[&str]| {
        let engine = Packs::default().cats().engine(&tmp.path().join("c.sqlite"));
        let input = SearchInput::Paths(vec![tmp.path().to_path_buf()]);
        let (_, summary) = search(&engine, "cat", input, &excluding(patterns)).unwrap();
        summary.total_scanned
    };
    assert_eq!(scanned(&[]), 3);
    assert_eq!(scanned(&["unrelated"]), 3);
    assert_eq!(scanned(&["a.JPG"]), 3);
    assert_eq!(scanned(&["*.nef", "*.DNG"]), 2);
    assert_eq!(scanned(&["*.JPG", "*.jpeg"]), 3);
}

#[test]
fn missing_paths_are_reported_and_the_others_are_still_searched() {
    let tmp = tempfile::tempdir().unwrap();
    let photo = write_photo(tmp.path(), "a.jpg");
    let missing = tmp.path().join("typo");
    let only_missing = std::slice::from_ref(&missing);
    assert_eq!(
        missing_paths(&[photo.clone(), missing.clone()]),
        only_missing
    );

    let opts = quiet();
    let input = SearchInput::Paths(vec![missing.clone(), photo]);
    assert_eq!(searched(tmp.path(), input, &opts).unwrap(), ["a.jpg"]);
    assert_eq!(opts.warnings.missing_paths(), only_missing);
    let warnings = opts.warnings.all();
    assert_eq!(warnings.len(), 1);
    assert_eq!(
        warnings[0].to_line(),
        format!("picgrep: {}: No such file or directory", missing.display())
    );
}

#[test]
fn a_name_that_no_file_can_have_is_a_missing_path() {
    let tmp = tempfile::tempdir().unwrap();
    let photo = write_photo(tmp.path(), "a.jpg");
    // Windows does not even look for the first two, and Unix not for the third.
    let odd = [
        tmp.path().join("*.jpg"),
        PathBuf::from("file:///C:/photos/a.jpg"),
        photo.join("b.jpg"),
    ];
    assert_eq!(missing_paths(&odd), odd);

    let opts = quiet();
    let paths = odd.iter().cloned().chain([photo]).collect();
    let found = searched(tmp.path(), SearchInput::Paths(paths), &opts);
    assert_eq!(found.unwrap(), ["a.jpg"]);
    assert_eq!(opts.warnings.missing_paths(), odd);
    assert_eq!(opts.warnings.total(), 3, "{:?}", opts.warnings.all());
}

#[test]
fn a_folder_on_stdin_is_named_as_such() {
    let tmp = tempfile::tempdir().unwrap();
    write_photo(tmp.path(), "sub/a.jpg");
    let opts = quiet();
    let input = SearchInput::StdinPaths(vec![tmp.path().join("sub")]);
    assert!(searched(tmp.path(), input, &opts).unwrap().is_empty());
    let warnings = opts.warnings.all();
    assert_eq!(warnings.len(), 1);
    assert_eq!(warnings[0].kind, WarningKind::FolderOnStdin);
}

#[cfg(unix)]
#[test]
fn an_unreadable_folder_is_reported() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = tempfile::tempdir().unwrap();
    write_photo(tmp.path(), "a.jpg");
    write_photo(tmp.path(), "locked/b.jpg");
    let locked = tmp.path().join("locked");
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
    // The superuser can read everything.
    let is_superuser = fs::read_dir(&locked).is_ok();
    let opts = quiet();
    let input = SearchInput::Paths(vec![tmp.path().to_path_buf()]);
    let found = searched(tmp.path(), input, &opts);
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
    if is_superuser {
        return;
    }
    assert_eq!(found.unwrap(), ["a.jpg"]);
    let warnings = opts.warnings.all();
    assert_eq!(warnings.len(), 1);
    assert_eq!(warnings[0].kind, WarningKind::UnreadableFolder);
    assert_eq!(warnings[0].path.as_deref(), Some(locked.as_path()));
}

#[cfg(unix)]
#[test]
fn an_earlier_contact_sheet_is_recognised_behind_a_link_with_another_name() {
    use picgrep_engine::{generate_contact_sheet, ContactSheetOptions};
    let tmp = tempfile::tempdir().unwrap();
    let (photos, elsewhere) = (tmp.path().join("photos"), tmp.path().join("elsewhere"));
    write_photo(&photos, "a.jpg");
    fs::create_dir(&elsewhere).unwrap();
    let engine = Packs::default().cats().engine(&tmp.path().join("c.sqlite"));
    let link = photos.join("latest.png");
    std::os::unix::fs::symlink(elsewhere.join("sheet.png"), &link).unwrap();
    for _ in 0..2 {
        let opts = SearchOptions {
            output_path: Some(link.clone()),
            ..quiet()
        };
        let input = SearchInput::Paths(vec![photos.clone()]);
        let (found, _) = search(&engine, "-cat", input, &opts).unwrap();
        assert_eq!(super::names(&found), ["a"]);
        let target = elsewhere.join("sheet.png");
        generate_contact_sheet(&found, &target, &ContactSheetOptions::default()).unwrap();
        generate_contact_sheet(&found, &link, &ContactSheetOptions::default()).unwrap();
    }
}

#[test]
fn a_cut_jpeg_is_used_and_reported() {
    let tmp = tempfile::tempdir().unwrap();
    let whole = tmp.path().join("whole.jpg");
    let noise = |x: u32, y: u32| image::Rgb([(x * 7 + y * 13) as u8, (x * y) as u8, (x ^ y) as u8]);
    image::RgbImage::from_fn(64, 64, noise)
        .save(&whole)
        .unwrap();
    let bytes = fs::read(&whole).unwrap();
    let half = tmp.path().join("half.jpg");
    fs::write(&half, &bytes[..bytes.len() * 3 / 4]).unwrap();

    let engine = Packs::default().cats().engine(&tmp.path().join("c.sqlite"));
    let input = || SearchInput::Paths(vec![tmp.path().to_path_buf()]);
    let (searching, comparing, reference) = (quiet(), quiet(), quiet());
    reference_embedding(&whole, None, &reference.warnings).unwrap();
    reference_embedding(&half, None, &reference.warnings).unwrap();
    let (found, _) = search(&engine, "-cat", input(), &searching).unwrap();
    assert_eq!(super::names(&found), ["half", "whole"]);
    let (found, ..) = engine
        .execute_similarity_only(&[1.0], input(), &comparing)
        .unwrap();
    assert_eq!(found.len(), 2);
    for opts in [searching, comparing, reference] {
        let warnings = opts.warnings.all();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert_eq!(warnings[0].kind, WarningKind::TruncatedImage);
        assert_eq!(warnings[0].path.as_deref(), Some(half.as_path()));
        assert!(warnings[0].message.contains("results may be wrong"));
    }
}

/// Runs this test again as a program whose stderr nobody reads.
#[test]
fn a_closed_stderr_does_not_stop_the_search() {
    use std::io::Read;
    use std::process::{Command, Stdio};
    const IS_CHILD: &str = "PICGREP_TEST_CLOSED_STDERR";
    if std::env::var_os(IS_CHILD).is_some() {
        // The parent closes stdin once stderr is closed.
        std::io::stdin().read_to_end(&mut Vec::new()).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        write_photo(tmp.path(), "good.png");
        fs::write(tmp.path().join("bad.jpg"), "no image").unwrap();
        // A damaged cache gives a warning of its own.
        let db = tmp.path().join("damaged.sqlite");
        fs::write(&db, "no database".repeat(100)).unwrap();
        picgrep_cache::CacheStore::open_or_recreate(&db).unwrap();
        let opts = SearchOptions {
            warnings: Default::default(),
            ..quiet()
        };
        let input = SearchInput::Paths(vec![tmp.path().to_path_buf()]);
        assert_eq!(searched(tmp.path(), input, &opts).unwrap(), ["good.png"]);
        return;
    }
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "--nocapture"])
        .arg("discovery::a_closed_stderr_does_not_stop_the_search")
        .env(IS_CHILD, "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stderr.take());
    drop(child.stdin.take());
    let output = child.wait_with_output().unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{text}");
    assert!(text.contains("1 passed"), "{text}");
}

#[test]
fn an_earlier_contact_sheet_is_not_searched_and_a_photo_is_not_replaced() {
    use picgrep_engine::{generate_contact_sheet, ContactSheetOptions};
    let tmp = tempfile::tempdir().unwrap();
    let photo = write_photo(tmp.path(), "a.jpg");
    let engine = Packs::default().cats().engine(&tmp.path().join("c.sqlite"));
    let folder = || SearchInput::Paths(vec![tmp.path().to_path_buf()]);
    let (found, _) = search(&engine, "-cat", folder(), &quiet()).unwrap();
    let with_output = |path: PathBuf| SearchOptions {
        output_path: Some(path),
        ..quiet()
    };

    for name in ["sheet.jpg", "sheet.gif", "sheet.png", "sheet.webp"] {
        let sheet = tmp.path().join(name);
        generate_contact_sheet(&found, &sheet, &ContactSheetOptions::default()).unwrap();
        let (again, _) = search(&engine, "-cat", folder(), &with_output(sheet.clone())).unwrap();
        assert_eq!(super::names(&again), ["a"], "{name}");
        fs::remove_file(sheet).unwrap();
    }

    // An empty file is what an earlier version left behind when it could not write the sheet.
    let empty = tmp.path().join("empty.jpg");
    fs::write(&empty, "").unwrap();
    let opts = with_output(empty.clone());
    let (again, summary) = search(&engine, "-cat", folder(), &opts).unwrap();
    assert_eq!(
        (super::names(&again), summary.corrupt_skipped),
        (vec!["a".into()], 0)
    );
    fs::remove_file(empty).unwrap();

    let err = search(&engine, "-cat", folder(), &with_output(photo.clone())).unwrap_err();
    assert!(
        err.to_string().contains("choose another output file"),
        "{err}"
    );
    let named = SearchInput::StdinPaths(vec![photo.clone()]);
    assert!(search(&engine, "-cat", named, &with_output(photo.clone())).is_err());
    // A photo outside the search, or an excluded one, is the user's own decision.
    let opts = SearchOptions {
        exclude_patterns: vec!["a.jpg".into()],
        ..with_output(photo)
    };
    assert!(search(&engine, "-cat", folder(), &opts).is_ok());
}
