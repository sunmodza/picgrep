//! The same query on the same home gives the same answer in the CLI, over MCP and in the interactive mode: the same
//! images, the same notes and the same errors. Offline and without model files.

use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};

use image::{ImageBuffer, Rgb};
use picgrep_core::PicgrepPaths;
use picgrep_engine::SearchOptions;
use picgrep_tui::{DiagnosticState, InteractiveOptions, TuiApp};
use serde_json::{json, Map, Value};

/// What a user learns from one search. Only ranked results have an order that means something.
#[derive(Debug, PartialEq)]
enum Answer {
    Found {
        matches: Vec<Value>,
        notes: BTreeSet<String>,
        /// Packs that know a word which was only guessed.
        suggested: BTreeSet<String>,
    },
    Failed(String),
}

struct Case {
    query: Option<&'static str>,
    /// Options of `picgrep_search`, which are named like the flags of the CLI.
    options: Value,
}

fn query(query: &'static str) -> Case {
    with_options(query, json!({}))
}

fn with_options(query: &'static str, options: Value) -> Case {
    Case {
        query: Some(query),
        options,
    }
}

fn picgrep(home: &Path, photos: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_picgrep"));
    command
        .env("PICGREP_HOME", home)
        .env("PICGREP_OFFLINE", "1")
        .env_remove("PICGREP_NO_AUTO_INSTALL")
        .current_dir(photos);
    command
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).replace('\r', "")
}

fn sorted(mut matches: Vec<Value>, is_ranked: bool) -> Vec<Value> {
    if !is_ranked {
        matches.sort_by_key(|m| m["path"].to_string());
    }
    matches
}

/// The pack in "`pose/yolo` knows `hands_up`; install it with ...".
fn suggested_pack(hint: &str) -> Option<String> {
    let (pack, _) = hint.strip_prefix('`')?.split_once("` knows `")?;
    Some(pack.to_string())
}

/// An error without the part of its advice that differs: the CLI names a command and the server a tool.
fn common_error(error: &str) -> String {
    let lines = error.trim_end().lines();
    let lines = lines.filter(|line| !line.starts_with("help: `picgrep_plan`"));
    let lines = lines.map(|line| line.split("; install it with ").next().unwrap());
    lines.collect::<Vec<_>>().join("\n")
}

/// The interactive mode shows an error without the pack that is missing, and with other help instead.
fn without_help(error: &str) -> String {
    let lines = error.trim_end().lines();
    let lines = lines.filter(|line| !line.contains("help: ") && line.trim() != "|");
    lines.collect::<Vec<_>>().join("\n")
}

fn ask_cli(home: &Path, photos: &Path, case: &Case) -> Answer {
    let mut command = picgrep(home, photos);
    command.args(["-r", "--json"]);
    for (name, value) in case.options.as_object().unwrap() {
        let flag = format!("--{}", name.replace('_', "-"));
        match value {
            Value::Bool(_) => command.arg(flag),
            Value::String(text) => command.args([&flag, text]),
            Value::Array(list) => command.args([&flag, list[0].as_str().unwrap()]),
            number => command.args([flag, number.to_string()]),
        };
    }
    let out = command
        .arg("--")
        .args(case.query)
        .arg(".")
        .output()
        .unwrap();
    let errors = stderr(&out);
    if out.status.code() == Some(2) {
        // Warnings about single images may come first.
        let error = match errors.find("picgrep: model file") {
            Some(at) => &errors[at + "picgrep: ".len()..],
            None => errors.strip_prefix("picgrep: ").unwrap_or(&errors),
        };
        // Only the CLI has a flag for offline use, which this remark explains.
        let error = error.split("\npicgrep: offline/sandbox note").next();
        return Answer::Failed(common_error(error.unwrap()));
    }
    let mut matches: Vec<Value> = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(out.status.code(), Some(i32::from(matches.is_empty())));
    for output in matches
        .iter_mut()
        .flat_map(|m| m["outputs"].as_object_mut())
    {
        for (_, output) in output {
            output.as_object_mut().unwrap().remove("embedding");
        }
    }
    let lines = |prefix| errors.lines().filter_map(move |l| l.strip_prefix(prefix));
    Answer::Found {
        matches: sorted(matches, case.options.get("similar").is_some()),
        notes: lines("warning: ")
            .chain(lines("note: ").filter(|note| suggested_pack(note).is_none()))
            .map(str::to_string)
            .collect(),
        suggested: lines("note: ").filter_map(suggested_pack).collect(),
    }
}

/// Leaves only the outputs of packs that ran on both sides. The measured times decide which pack runs first, and a
/// search stops as soon as the answer is known, so one side may have asked a pack that the other did not need.
fn keep_shared_outputs(left: &mut Answer, right: &mut Answer) {
    let (Answer::Found { matches: left, .. }, Answer::Found { matches: right, .. }) = (left, right)
    else {
        return;
    };
    for (left, right) in left.iter_mut().zip(right) {
        if let (Some(left), Some(right)) = (
            left["outputs"].as_object_mut(),
            right["outputs"].as_object_mut(),
        ) {
            // A comparison with `similar` asks no pack at all.
            let is_same = left == right;
            left.retain(|pack, _| right.contains_key(pack));
            right.retain(|pack, _| left.contains_key(pack));
            assert!(is_same || !left.is_empty(), "no pack ran on both sides");
        }
    }
}

/// One server answers all cases.
fn ask_mcp(home: &Path, photos: &Path, cases: &[Case]) -> Vec<Answer> {
    let mut child = picgrep(home, photos)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    for (id, case) in cases.iter().enumerate() {
        let mut arguments: Map<String, Value> = case.options.as_object().unwrap().clone();
        arguments.insert("paths".into(), json!(["."]));
        arguments.insert("recursive".into(), json!(true));
        arguments.extend(case.query.map(|query| ("query".into(), json!(query))));
        let params = json!({"name": "picgrep_search", "arguments": arguments});
        let request = json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": params});
        writeln!(stdin, "{request}").unwrap();
    }
    drop(stdin);
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{}", stderr(&out));
    let answers: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(answers.len(), cases.len());

    let read = |(answer, case): (&Value, &Case)| {
        let result = &answer["result"];
        let text = result["content"][0]["text"].as_str().unwrap();
        if result["isError"] == true {
            return Answer::Failed(common_error(text));
        }
        let result: Value = serde_json::from_str(text).unwrap();
        let mut notes = BTreeSet::new();
        let mut suggested = BTreeSet::new();
        for note in result["notes"].as_array().unwrap() {
            let note = note.as_str().unwrap();
            let hint = note
                .rmatch_indices(". ")
                .find_map(|(at, _)| Some((&note[..at], suggested_pack(&note[at + 2..])?)));
            notes.insert(hint.as_ref().map_or(note, |(note, _)| note).to_string());
            suggested.extend(hint.map(|(_, pack)| pack));
        }
        Answer::Found {
            matches: sorted(
                result["matches"].as_array().unwrap().clone(),
                case.options.get("similar").is_some(),
            ),
            notes,
            suggested,
        }
    };
    answers.iter().zip(cases).map(read).collect()
}

/// The interactive mode shows paths, and it has no option for one search only.
fn check_tui(home: &Path, photos: &Path, query: &str, expected: &Answer) {
    let options = InteractiveOptions {
        query: Some(query.to_string()),
        paths: vec![photos.to_path_buf()],
        commercial_only: false,
        search: SearchOptions {
            recursive: true,
            ..Default::default()
        },
    };
    let mut app = TuiApp::from_paths(PicgrepPaths::from_root(home), options).unwrap();
    app.run_live_search();
    match expected {
        Answer::Failed(error) => {
            let shown = match app.diagnostic {
                DiagnosticState::Invalid(text) => text,
                _ => app.search_error.unwrap_or_default(),
            };
            assert_eq!(without_help(&shown), without_help(error), "{query}");
        }
        Answer::Found { matches, notes, .. } => {
            let file_name = |path: &Path| path.file_name().unwrap().to_str().unwrap().to_string();
            let shown: BTreeSet<String> = app.matched_paths.iter().map(|p| file_name(p)).collect();
            let expected: BTreeSet<String> = matches
                .iter()
                .map(|m| file_name(Path::new(m["path"].as_str().unwrap())))
                .collect();
            assert_eq!(shown, expected, "{query}");
            let DiagnosticState::Valid { notes: shown, .. } = app.diagnostic else {
                panic!("{query}: {:?}", app.diagnostic);
            };
            for note in notes.iter().filter(|n| n.contains("open-vocabulary")) {
                assert!(
                    shown.iter().any(|s| s.contains(note.as_str())),
                    "{note}: {shown:?}"
                );
            }
        }
    }
}

fn write_photos(folder: &Path) {
    fs::create_dir(folder.join("sub")).unwrap();
    let photos = [
        ("red.png", [230u8, 20, 20]),
        ("blue.png", [20, 40, 230]),
        ("sub/red2.png", [225, 25, 20]),
        ("sub/orange.png", [250, 140, 10]),
    ];
    for (name, [r, g, b]) in photos {
        let image = ImageBuffer::from_fn(64, 64, |x, y| {
            if (x / 4 + y / 4) % 2 == 0 {
                Rgb([r, g, b])
            } else {
                Rgb([r / 4 * 3, g / 4 * 3, b / 4 * 3])
            }
        });
        image.save(folder.join(name)).unwrap();
    }
    fs::write(folder.join("broken.jpg"), b"no image").unwrap();
}

/// Compares the three programs and returns their answers.
fn compare(packs: &[&str], cases: &[Case]) -> Vec<Answer> {
    let (home, photos) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    write_photos(photos.path());
    for pack in packs {
        let out = picgrep(home.path(), photos.path())
            .args(["install", pack, "--manifest-only"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", stderr(&out));
    }
    // The CLI comes first, so that it cannot profit from what the server installs.
    let mut answers: Vec<Answer> = cases
        .iter()
        .map(|case| ask_cli(home.path(), photos.path(), case))
        .collect();
    let mut over_mcp = ask_mcp(home.path(), photos.path(), cases);
    for ((case, cli), mcp) in cases.iter().zip(&mut answers).zip(&mut over_mcp) {
        keep_shared_outputs(cli, mcp);
        let asked = format!("{packs:?} {:?} {}", case.query, case.options);
        assert_eq!(cli, mcp, "{asked}: left is the CLI, right is MCP");
        if let (Some(query), true) = (case.query, case.options == json!({})) {
            check_tui(home.path(), photos.path(), query, cli);
        }
    }
    answers
}

#[track_caller]
fn count(answer: &Answer) -> usize {
    match answer {
        Answer::Found { matches, .. } => matches.len(),
        Answer::Failed(error) => panic!("{error}"),
    }
}

#[track_caller]
fn error(answer: &Answer) -> &str {
    match answer {
        Answer::Failed(error) => error,
        found => panic!("{found:?}"),
    }
}

#[test]
fn a_new_home_gives_the_same_answers() {
    let answers = compare(
        &[],
        &[
            query("red"),
            query("-blur -red"),
            query("red | blue"),
            query("landscape"),
            with_options("red", json!({"invert_match": true})),
            with_options("red", json!({"exclude": ["sub"]})),
            with_options("red | blue | orange", json!({"limit": 2, "no_cache": true})),
            Case {
                query: None,
                options: json!({"similar": "red.png", "top": 3}),
            },
            with_options("-blue", json!({"similar": "red.png", "top": 2})),
            query("red &"),
            query("person"),
            query("text:\"sale\""),
        ],
    );
    assert_eq!(
        answers[..9].iter().map(count).collect::<Vec<_>>(),
        [2, 2, 3, 0, 2, 1, 2, 3, 2]
    );
    let Answer::Found { notes, .. } = &answers[0] else {
        unreachable!()
    };
    assert!(notes.iter().any(|n| n.contains("broken.jpg")), "{notes:?}");
    for (answer, code) in answers[9..].iter().zip(["E0", "E105", "E102"]) {
        assert!(error(answer).contains(code), "{answer:?}");
    }
    assert!(error(&answers[10]).contains("`yolo/coco` knows `person`"));
}

#[test]
fn installed_packs_give_the_same_answers() {
    // Only one pack, which is not built in.
    let answers = compare(
        &["yolo/coco"],
        &[
            query("red"),
            query("blur orange"),
            query("core:orange"),
            query("orange"),
            query("red person"),
            query("red | orange"),
        ],
    );
    // `orange` is the fruit that the installed pack knows, and the built-in packs answer the other words.
    assert_eq!(
        answers[..3].iter().map(count).collect::<Vec<_>>(),
        [2, 0, 1]
    );
    for answer in &answers[3..5] {
        assert!(error(answer).contains("`picgrep install yolo/coco`"));
    }
    assert!(error(&answers[5]).contains("E104"));

    // An open-vocabulary model does not guess a word that a built-in pack knows.
    let answers = compare(&["clip/open"], &[query("red"), query("blur wombat")]);
    assert_eq!(answers.iter().map(count).collect::<Vec<_>>(), [2, 0]);

    // No photo is blurred, so the models are never asked.
    let answers = compare(
        &["@starter", "clip/open"],
        &[
            query("blur person"),
            query("blur hands_up"),
            query("blur zebra{2,} | red"),
            query("blur wombat | blue"),
            query("nope:cat"),
        ],
    );
    assert_eq!(count(&answers[0]), 0);
    assert_eq!(answers[2..4].iter().map(count).collect::<Vec<_>>(), [2, 1]);
    let Answer::Found {
        notes, suggested, ..
    } = &answers[1]
    else {
        panic!("{:?}", answers[1]);
    };
    assert!(notes.iter().any(|n| n.contains("hands_up")), "{notes:?}");
    assert_eq!(suggested.len(), 1);
    assert!(error(&answers[4]).contains("nope"));
}
