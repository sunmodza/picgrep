//! Flags and subcommands of the real binary, without network access and without model files.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use image::{ImageBuffer, Rgb};
use tempfile::TempDir;

/// A home folder and a folder with photos: two sharp red ones, one sharp blue one.
struct Setup {
    home: TempDir,
    photos: TempDir,
}

struct Run {
    code: i32,
    stdout: String,
    stderr: String,
}

impl From<Output> for Run {
    fn from(out: Output) -> Self {
        Self {
            code: out.status.code().unwrap(),
            stdout: String::from_utf8(out.stdout).unwrap(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }
}

impl Run {
    #[track_caller]
    fn expect(self, code: i32) -> Self {
        assert_eq!(
            self.code, code,
            "stdout: {}\nstderr: {}",
            self.stdout, self.stderr
        );
        self
    }

    fn json(&self) -> serde_json::Value {
        serde_json::from_str(&self.stdout).unwrap_or_else(|e| panic!("{e}: {}", self.stdout))
    }

    fn file_names(&self) -> Vec<&str> {
        let name = |line: &str| line.rfind(['/', '\\']).map_or(0, |at| at + 1);
        self.stdout.lines().map(|l| &l[name(l)..]).collect()
    }
}

impl Setup {
    fn new() -> Self {
        let setup = Self {
            home: tempfile::tempdir().unwrap(),
            photos: tempfile::tempdir().unwrap(),
        };
        write_photo(&setup.photo("a_red.png"), [230, 20, 20]);
        write_photo(&setup.photo("b_red.png"), [225, 25, 20]);
        write_photo(&setup.photo("c_blue.png"), [20, 40, 230]);
        setup
    }

    fn photo(&self, name: &str) -> PathBuf {
        self.photos.path().join(name)
    }

    fn folder(&self) -> &str {
        self.photos.path().to_str().unwrap()
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_picgrep"));
        command
            .env("PICGREP_HOME", self.home.path())
            .env("PICGREP_OFFLINE", "1")
            .env_remove("PICGREP_NO_AUTO_INSTALL")
            .current_dir(self.photos.path())
            .stdin(Stdio::null())
            .args(args);
        command
    }

    fn run(&self, args: &[&str]) -> Run {
        self.command(args).output().unwrap().into()
    }

    fn run_with_stdin(&self, args: &[&str], stdin: &[u8]) -> Run {
        let mut child = self
            .command(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(stdin).unwrap();
        child.wait_with_output().unwrap().into()
    }

    /// Writes a manifest outside of the home folder and returns its path.
    fn manifest(&self, name: &str, yaml: &str) -> String {
        let path = self.home.path().join(name);
        fs::write(&path, yaml).unwrap();
        path.to_str().unwrap().to_string()
    }

    fn installed(&self, id: &str) -> PathBuf {
        self.home.path().join("packages").join(id)
    }
}

fn write_photo(path: &Path, [r, g, b]: [u8; 3]) {
    let image = ImageBuffer::from_fn(64, 64, |x, y| {
        if (x / 4 + y / 4) % 2 == 0 {
            Rgb([r, g, b])
        } else {
            Rgb([r / 4 * 3, g / 4 * 3, b / 4 * 3])
        }
    });
    image.save(path).unwrap();
}

fn plugin_manifest(command: &str) -> String {
    format!(
        "id: vl/test\nversion: 0.1.0\nlicense: MIT\ndescription: Test plugin\nrole: detector\ncost: high\n\
         runner: plugin/stdio\nclasses: [gizmo]\nplugin:\n  transport: stdio\n  command: [{command}]\n"
    )
}

#[test]
fn limits_apply_to_lists_and_counts() {
    let s = Setup::new();
    let dir = s.folder();
    assert_eq!(s.run(&["red", dir]).expect(0).stdout.lines().count(), 2);
    assert_eq!(
        s.run(&["red", dir, "--limit", "1", "-c"]).expect(0).stdout,
        "1\n"
    );
    // Nothing to rank by, so `--top` is a plain limit.
    assert_eq!(
        s.run(&["red", dir, "--top", "1"]).expect(0).file_names(),
        ["a_red.png"]
    );
    for flag in ["--limit", "--top"] {
        assert_eq!(s.run(&["red", dir, flag, "0"]).expect(1).stdout, "");
        assert_eq!(
            s.run(&["red", dir, flag, "0", "-c"]).expect(1).stdout,
            "0\n"
        );
        assert_eq!(
            s.run(&["red", dir, flag, "0", "--json"]).expect(1).stdout,
            "[]\n"
        );
        assert_eq!(
            s.run(&["--similar", "a_red.png", dir, flag, "0"])
                .expect(1)
                .stdout,
            ""
        );
        s.run(&["red on", dir, flag, "0"]).expect(2);
    }
}

#[test]
fn a_missing_path_is_an_error_but_the_others_are_searched() {
    let s = Setup::new();
    for query in [
        &["red"][..],
        &["--similar", "a_red.png"],
        &["red", "--similar", "a_red.png"],
    ] {
        let run = s
            .run(&[query, &["./nowhere", s.folder()]].concat())
            .expect(2);
        assert!(run.stdout.contains("a_red.png"), "{query:?}");
        assert_eq!(run.stderr.matches("nowhere").count(), 1, "{}", run.stderr);
        assert!(run.stderr.contains("No such file or directory"));
    }
    s.run(&["green", "nowhere"]).expect(2);
}

#[test]
fn excludes_apply_to_files_named_one_by_one_and_on_stdin() {
    let s = Setup::new();
    let run = s.run(&["red", "a_red.png", "b_red.png", "--exclude", "a_*"]);
    assert_eq!(run.expect(0).file_names(), ["b_red.png"]);
    let run = s.run_with_stdin(&["red", "--exclude", "a_*"], b"a_red.png\nb_red.png\n");
    assert_eq!(run.expect(0).file_names(), ["b_red.png"]);
}

#[cfg(unix)]
#[test]
fn stdin0_reads_names_separated_by_nul_and_a_line_break() {
    let s = Setup::new();
    let odd = s.photo("a\nred.png");
    write_photo(&odd, [230, 20, 20]);
    let mut input = Vec::new();
    input.extend_from_slice(b"a_red.png\0");
    input.extend_from_slice(odd.to_str().unwrap().as_bytes());
    input.push(0);
    input.extend_from_slice(b"b_red.png\0");
    let run = s
        .run_with_stdin(&["red", "--stdin0", "-0"], &input)
        .expect(0);
    let mut names: Vec<&str> = run
        .stdout
        .split('\0')
        .filter(|path| !path.is_empty())
        .map(|path| path.rsplit('/').next().unwrap())
        .collect();
    names.sort_unstable();
    assert_eq!(names, ["a\nred.png", "a_red.png", "b_red.png"]);
}

#[test]
fn stdin_may_start_with_a_byte_order_mark_and_may_name_a_folder() {
    let s = Setup::new();
    fs::create_dir(s.photo("sub")).unwrap();
    let run = s.run_with_stdin(
        &["red"],
        b"\xEF\xBB\xBFa_red.png\r\nsub\r\nbad\xff.png\r\nb_red.png",
    );
    let run = run.expect(0);
    assert_eq!(run.file_names(), ["a_red.png", "b_red.png"]);
    assert!(run.stderr.contains("`sub` is a folder"), "{}", run.stderr);
    assert!(run.stderr.contains("bad\u{fffd}.png"), "{}", run.stderr);
}

#[test]
fn similar_counts_everything_and_lists_ten() {
    let s = Setup::new();
    for i in 0..9 {
        write_photo(&s.photo(&format!("d_{i}.png")), [200, 20, 20 + i]);
    }
    let similar = ["--similar", "a_red.png", s.folder()];
    let with = |more: &[&str]| s.run(&[&similar, more].concat()).expect(0);
    assert_eq!(with(&[]).stdout.lines().count(), 10);
    assert_eq!(with(&["-c"]).stdout, "12\n");
    assert_eq!(with(&["-c", "--top", "3"]).stdout, "3\n");
    assert_eq!(with(&["-c", "--limit", "4"]).stdout, "4\n");
    let hybrid = s.run(&["--similar", "a_red.png", "sharp", s.folder(), "-c"]);
    assert_eq!(hybrid.expect(0).stdout, "12\n");
    assert!(with(&["--explain"]).stderr.contains("scanned: 12"));
    // There is no query whose result `-v` could turn around.
    let inverted = s
        .run(&["--similar", "a_red.png", s.folder(), "-v"])
        .expect(2);
    assert!(
        inverted.stderr.contains("`-v` needs a query"),
        "{}",
        inverted.stderr
    );
}

#[test]
fn similar_tells_paths_from_queries() {
    let s = Setup::new();
    for (folder, photo) in [("exc", "e.png"), ("sky", "s.png"), ("red", "r.png")] {
        fs::create_dir(s.photo(folder)).unwrap();
        write_photo(&s.photo(folder).join(photo), [225, 20, 20]);
    }
    let count = |args: &[&str]| {
        let run = s
            .run(&[&["--similar", "a_red.png", "-c"], args].concat())
            .expect(0);
        run.stdout.trim().parse::<u32>().unwrap()
    };
    let absolute = s.photo("exc");
    assert_eq!(count(&["exc", "sky"]), 2);
    assert_eq!(count(&[absolute.to_str().unwrap(), "sky"]), 2);
    assert_eq!(count(&["./red", "sky"]), 2);
    assert_eq!(count(&["red"]), 1);

    // `red` is a query that works, so it stays one.
    let run = s
        .run(&["--similar", "a_red.png", "-c", "red", "sky"])
        .expect(0);
    assert_eq!(run.stdout, "1\n");
    assert!(run.stderr.contains("write `./red`"), "{}", run.stderr);

    let run = s
        .run(&["--similar", "a_red.png", "./typo", "sky"])
        .expect(2);
    assert!(
        run.stderr.contains("./typo: No such file or directory"),
        "{}",
        run.stderr
    );

    let run = s.run_with_stdin(
        &["--similar", "a_red.png", "-c", "-"],
        b"b_red.png\nc_blue.png\n",
    );
    assert_eq!(run.expect(0).stdout, "2\n");

    // An open-vocabulary model accepts any word, which does not make a folder name a query.
    s.run(&["install", "clip/open", "--manifest-only"])
        .expect(0);
    assert_eq!(count(&["exc", "sky"]), 2);
    // Only a pack that is not installed knows `sky`.
    assert_eq!(count(&["sky", "exc"]), 2);
    assert_eq!(count(&["red", "sky"]), 1);
}

#[test]
fn a_contact_sheet_is_not_searched_and_never_replaces_a_photo() {
    let s = Setup::new();
    for _ in 0..2 {
        let run = s
            .run(&["red", ".", "-c", "--contact-sheet", "sheet.png"])
            .expect(0);
        assert_eq!(run.stdout, "2\n");
    }
    let run = s.run(&[
        "--similar",
        "a_red.png",
        ".",
        "-c",
        "--contact-sheet",
        "sheet.png",
    ]);
    assert_eq!(run.expect(0).stdout, "3\n");

    let photo = fs::read(s.photo("a_red.png")).unwrap();
    for query in [&["red"][..], &["--similar", "b_red.png"]] {
        s.run(&[query, &[".", "--contact-sheet", "a_red.png"]].concat())
            .expect(2);
        assert_eq!(fs::read(s.photo("a_red.png")).unwrap(), photo);
    }
    // The reference can lie outside of the searched folder.
    fs::create_dir(s.photo("album")).unwrap();
    write_photo(&s.photo("album").join("r.png"), [225, 20, 20]);
    for query in [&["album"][..], &["red", "album"]] {
        let sheet = ["--contact-sheet", "album/../a_red.png"];
        let run = s
            .run(&[&["--similar", "a_red.png"], query, &sheet].concat())
            .expect(2);
        assert_eq!(run.stdout, "");
        assert!(run.stderr.contains("reference image"), "{}", run.stderr);
        assert_eq!(fs::read(s.photo("a_red.png")).unwrap(), photo);
    }
    // Found out before the search, not after it.
    let run = s
        .run(&["red", ".", "--contact-sheet", "sheet.unknown"])
        .expect(2);
    assert_eq!(run.stdout, "");
}

// Apple's file systems accept only names that are valid Unicode.
#[cfg(any(windows, target_os = "linux"))]
#[test]
fn a_file_name_that_is_not_unicode_costs_no_results() {
    #[cfg(unix)]
    let name = {
        use std::os::unix::ffi::OsStringExt;
        std::ffi::OsString::from_vec(b"a_\xff.png".to_vec())
    };
    #[cfg(windows)]
    let name = {
        use std::os::windows::ffi::OsStringExt;
        let units: Vec<u16> = "a_"
            .encode_utf16()
            .chain([0xD800])
            .chain(".png".encode_utf16())
            .collect();
        std::ffi::OsString::from_wide(&units)
    };
    let s = Setup::new();
    fs::copy(s.photo("a_red.png"), s.photos.path().join(name)).unwrap();
    assert_eq!(
        s.run(&["red", s.folder(), "--json"])
            .expect(0)
            .json()
            .as_array()
            .unwrap()
            .len(),
        3
    );
    let similar = s
        .run(&["--similar", "a_red.png", s.folder(), "--json"])
        .expect(0);
    assert_eq!(similar.json().as_array().unwrap().len(), 4);
    let lines = s.run(&["red", s.folder(), "--jsonl"]).expect(0);
    assert_eq!(lines.stdout.lines().count(), 3);
}

#[test]
fn a_closed_pipe_ends_the_search_without_a_panic() {
    let s = Setup::new();
    for i in 0..300u32 {
        // Every file needs its own cache entry.
        let image = ImageBuffer::from_fn(16, 16, |x, y| {
            if (x, y) == (0, 0) {
                Rgb([200, (i % 50) as u8, (i / 50) as u8])
            } else {
                Rgb([230u8, 20, 20])
            }
        });
        image.save(s.photo(&format!("many_{i:03}.bmp"))).unwrap();
    }
    let with_closed_stdout = |args: &[&str]| {
        let mut command = s.command(args);
        let mut child = command
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        drop(child.stdout.take());
        Run::from(child.wait_with_output().unwrap()).expect(0)
    };
    for args in [
        &["pack", "list"][..],
        &["search", "--json"],
        &["red", s.folder(), "--json"],
        &["red", s.folder(), "-c"],
        &["--similar", "a_red.png", s.folder()],
    ] {
        assert_eq!(with_closed_stdout(args).stderr, "", "{args:?}");
    }
    s.run(&["cache", "clear"]).expect(0);
    with_closed_stdout(&["red", s.folder()]);
    let entries = s.run(&["cache", "stats", "--json"]).expect(0).json()["total_entries"].clone();
    let entries = entries.as_u64().unwrap();
    assert!(
        (1..300).contains(&entries),
        "searched {entries} images for nobody"
    );
}

#[test]
fn interactive_mode_refuses_pipes_and_flags_it_cannot_honour() {
    let s = Setup::new();
    let started = Instant::now();
    let run = s.run(&["-i", "red", "."]).expect(2);
    assert!(started.elapsed() < Duration::from_secs(20));
    assert_eq!(run.stdout, "");
    assert!(run.stderr.contains("needs a terminal"), "{}", run.stderr);
    for flags in [
        &["--json"][..],
        &["--jsonl"],
        &["-0"],
        &["--stdin0"],
        &["-c"],
        &["--contact-sheet", "x.png"],
        &["--similar", "a_red.png"],
        &["--explain"],
        &["--top", "3"],
    ] {
        let run = s.run(&[&["-i"], flags].concat()).expect(2);
        assert!(
            run.stderr.contains("cannot be used with"),
            "{flags:?}: {}",
            run.stderr
        );
    }
    let run = s.run(&["-i", "red", "nowhere"]).expect(2);
    assert!(
        run.stderr.contains("nowhere: No such file"),
        "{}",
        run.stderr
    );
}

#[test]
fn commercial_only_leaves_out_restricted_packs() {
    let s = Setup::new();
    let pack = s.manifest(
        "nc.yaml",
        "id: my/quality\nversion: 1.0.0\nlicense: CC-BY-NC-4.0\ndescription: Not for work\nrole: classifier\n\
         cost: very_low\nrunner: builtin/quality\ntags: [sharp, blur]\n",
    );
    let refused = s.run(&["install", &pack, "--commercial-only"]).expect(2);
    assert!(
        refused.stderr.contains("CC-BY-NC-4.0"),
        "{}",
        refused.stderr
    );
    s.run(&["install", &pack]).expect(0);
    let used = |args: &[&str]| {
        let run = s.run(&[args, &[s.folder(), "--json"]].concat()).expect(0);
        let outputs = run.json()[0]["outputs"].as_object().unwrap().clone();
        outputs
            .into_iter()
            .map(|(pack, _)| pack)
            .collect::<Vec<_>>()
    };
    assert_eq!(used(&["sharp"]), ["my/quality"]);
    // The built-in pack is free to use and knows the word too.
    assert_eq!(used(&["sharp", "--commercial-only"]), ["core/quality"]);
    assert_eq!(used(&["sharp"]), ["my/quality"]);
    let run = s.run(&["my:sharp", s.folder(), "--commercial-only"]);
    let run = run.expect(2);
    assert!(run.stderr.contains("E103"), "{}", run.stderr);
}

#[test]
fn built_in_packs_answer_only_words_that_nothing_installed_knows() {
    let s = Setup::new();
    fs::create_dir(s.photo("red")).unwrap();
    s.run(&["install", "yolo/coco", "--manifest-only"])
        .expect(0);
    // The fruit. Its model is missing, so the search cannot finish.
    let asks_detector = || {
        let run = s.run(&["orange", "."]).expect(2);
        assert!(
            run.stderr.contains("`yolo/coco` is missing"),
            "{}",
            run.stderr
        );
    };
    let similar = || {
        let run = s.run(&["--similar", "a_red.png", "-c", "red", "."]);
        run.expect(0).stdout
    };
    asks_detector();
    let before = similar();
    s.run(&["red", "."]).expect(0);
    s.run(&["core:orange", "."]).expect(1);
    // What was searched before changes nothing.
    asks_detector();
    assert_eq!(similar(), before);
    let models = s.run(&["models"]).expect(0).stdout;
    assert!(!models.contains("core/"), "{models}");
    let plan = s.run(&["plan", "red", "--json"]).expect(0).json();
    assert_eq!(plan["readiness"], "ready");

    let vocab = s.run(&["vocab", "--json"]).expect(0).json();
    let packs = |word: &str| {
        let entries = vocab.as_array().unwrap().iter();
        let entry = entries.clone().find(|e| e["term"] == word).unwrap();
        assert_eq!(entry["collision"], false);
        let providers = entry["providers"].as_array().unwrap().iter();
        providers
            .map(|p| p["package_id"].clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(packs("red"), ["core/color"]);
    assert_eq!(packs("orange"), ["yolo/coco"]);

    // A removed pack stays removed.
    s.run(&["install", "core/color"]).expect(0);
    let run = s.run(&["orange", "."]).expect(2);
    assert!(run.stderr.contains("E104"), "{}", run.stderr);
    s.run(&["remove", "core/color"]).expect(0);
    s.run(&["red", "."]).expect(0);
    asks_detector();
}

#[test]
fn a_missing_model_of_an_own_pack_is_not_sought_in_a_registry() {
    let s = Setup::new();
    let pack = s.manifest(
        "box.yaml",
        &format!(
            "id: my/box\nversion: 1.0.0\nlicense: MIT\ndescription: Boxes\nrole: detector\ncost: medium\n\
             runner: onnx-yolo\nclasses: [crate]\nweights:\n  - name: m.onnx\n    url: https://example.com/m.onnx\n    \
             sha256: {}\n",
            "a".repeat(64)
        ),
    );
    s.run(&["install", &pack, "--manifest-only"]).expect(0);
    for args in [&["crate", "."][..], &["pack", "validate", "my/box"]] {
        let run = s.run(args).expect(2);
        let all = run.stdout + &run.stderr;
        assert!(
            all.contains("`picgrep pack add` or from its manifest.yaml"),
            "{all}"
        );
    }
}

#[test]
fn nothing_is_downloaded_when_that_is_forbidden() {
    let s = Setup::new();
    let run = s
        .command(&["cat", s.folder()])
        .env_remove("PICGREP_OFFLINE")
        .env("PICGREP_NO_AUTO_INSTALL", "TRUE")
        .output();
    let run = Run::from(run.unwrap()).expect(2);
    assert!(
        run.stderr.contains("E105") && run.stderr.contains("picgrep setup"),
        "{}",
        run.stderr
    );
    assert!(!run.stderr.contains("auto-installing"));

    let junk = "https://example.invalid/model.onnx";
    for args in [
        &["install", "ocr/english"][..],
        &["setup"],
        &["pack", "add", "my/x", "--from", junk, "--classes", "a"],
        &[
            "registry",
            "add",
            "team",
            "https://user:SECRET@example.invalid/a",
        ],
        &["update", "--check"],
        &["update", "--version", "0.1.0", "--force"],
    ] {
        let run = s.command(args).env("PICGREP_OFFLINE", "True").output();
        let run = Run::from(run.unwrap()).expect(2);
        assert!(
            run.stderr.contains("PICGREP_OFFLINE"),
            "{args:?}: {}",
            run.stderr
        );
        assert!(!run.stderr.contains("SECRET") && !run.stdout.contains("SECRET"));
    }
    assert!(!s.installed("ocr/english").join("manifest.yaml").exists());
}

#[test]
fn update_checks_the_requested_version_without_the_network() {
    let s = Setup::new();
    let run = s
        .run(&["update", "--check", "--version", "v0.0.1"])
        .expect(0);
    assert!(
        run.stdout.contains("newer than the requested 0.0.1"),
        "{}",
        run.stdout
    );
    let json = s
        .run(&["update", "--check", "--version", "0.0.1", "--json"])
        .expect(0)
        .json();
    assert_eq!(json["latest_version"], "0.0.1");
    assert_eq!(json["requested_version"], "0.0.1");
    for args in [
        &["update", "--check", "--version", "vbogus"][..],
        &["update", "--version", "1.2"],
    ] {
        let run = s.run(args).expect(2);
        assert!(run.stderr.contains("is not a version"), "{}", run.stderr);
    }
}

#[test]
fn trust_belongs_to_one_command_of_an_installed_plugin() {
    let s = Setup::new();
    let config = || fs::read_to_string(s.home.path().join("config.toml")).unwrap_or_default();
    let plugin = s.manifest("plugin.yaml", &plugin_manifest("no-such-program, one"));
    s.run(&["trust", "vl/test", "--version", "0.1.0"]).expect(2);
    s.run(&["install", &plugin]).expect(0);
    s.run(&["install", "core/color"]).expect(0);
    for args in [
        &["trust", "core/color"][..],
        &["trust", "vl/test@9.9.9"],
        &["trust", "vl/test", "--version", "9.9.9"],
        &["trust", "vl/test@0.1.0", "--version", "9.9.9"],
    ] {
        s.run(args).expect(2);
        assert!(!config().contains("vl/test"), "{args:?}");
    }
    let is_refused = || {
        let run = s.run(&["gizmo", "a_red.png"]).expect(2);
        run.stderr.contains("requires explicit trust")
    };
    assert!(is_refused());

    let run = s.run(&["trust", "vl/test@0.1.0"]).expect(0);
    assert!(run.stdout.contains("vl/test@0.1.0") && run.stdout.contains("no-such-program"));
    assert!(s
        .run(&["doctor"])
        .expect(0)
        .stdout
        .contains("plugin (trusted)"));
    assert!(!is_refused());

    // The same version with another command.
    fs::write(&plugin, plugin_manifest("no-such-program, two")).unwrap();
    s.run(&["install", &plugin]).expect(0);
    assert!(s
        .run(&["doctor"])
        .expect(0)
        .stdout
        .contains("plugin (not trusted"));
    assert!(is_refused());

    s.run(&["trust", "vl/test"]).expect(0);
    s.run(&["remove", "vl/test"]).expect(0);
    assert!(!config().contains("vl/test"));
    s.run(&["remove", "vl/test"]).expect(2);
}

#[test]
fn registries_are_listed_searched_and_chosen_by_name() {
    let s = Setup::new();
    let registry = s.home.path().join("team registry");
    for (id, yaml) in [
        (
            "yolo/coco",
            "description: \"shadow \\e]0;TITLE\\a\\e[31mred\\nyolo/fake v1\"\nlicense: MIT",
        ),
        ("team/tags", "description: Ours\nlicense: MIT"),
    ] {
        let folder = registry.join(id);
        fs::create_dir_all(&folder).unwrap();
        let yaml = format!("id: {id}\nversion: 9.0.0\nrole: classifier\ncost: very_low\nrunner: builtin/quality\ntags: [sharp]\n{yaml}\n");
        fs::write(folder.join("manifest.yaml"), yaml).unwrap();
    }
    let run = s
        .run(&["registry", "add", "team", registry.to_str().unwrap()])
        .expect(0);
    assert!(run.stdout.contains("synced 2 package"), "{}", run.stdout);
    let list = s.run(&["registry", "list"]).expect(0).stdout;
    assert!(
        list.contains("official (built in)") && list.contains("team registry"),
        "{list}"
    );

    let found = s.run(&["search", "yolo/coco"]).expect(0).stdout;
    assert!(!found.contains('\x1b') && !found.contains('\x07'));
    let shadow = found.lines().find(|l| l.contains("shadow")).unwrap();
    assert!(
        shadow.contains("yolo/fake") && shadow.contains("registry `team`"),
        "{shadow}"
    );
    let json = s.run(&["search", "yolo/coco", "--json"]).expect(0).json();
    let sources: Vec<_> = json
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["id"] == "yolo/coco")
        .map(|p| &p["source"])
        .collect();
    assert_eq!(
        sources,
        [
            &serde_json::json!("built_in"),
            &serde_json::json!({"registry": "team"})
        ]
    );

    let run = s
        .run(&["install", "yolo/coco", "--manifest-only"])
        .expect(2);
    assert!(run.stderr.contains("--registry official"), "{}", run.stderr);
    let run = s
        .run(&["install", "yolo/coco", "--registry", "team"])
        .expect(0);
    assert!(run.stdout.contains("registry `team`"), "{}", run.stdout);
    let run = s
        .run(&[
            "install",
            "yolo/coco",
            "--registry",
            "official",
            "--manifest-only",
        ])
        .expect(0);
    assert!(run.stdout.contains("official (built in)"), "{}", run.stdout);
    s.run(&["install", "team/tags"]).expect(0);
}

#[test]
fn packs_and_bundles_show_sizes_and_sources() {
    let s = Setup::new();
    let bundle = s
        .run(&["pack", "info", "@bundle/starter", "--json"])
        .expect(0)
        .json();
    let sizes = bundle["members"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["size_bytes"].as_u64().unwrap());
    assert_eq!(
        bundle["total_size_bytes"].as_u64().unwrap(),
        sizes.sum::<u64>()
    );
    assert!(bundle["total_size_bytes"].as_u64().unwrap() > 1_000_000);
    assert!(s
        .run(&["pack", "info", "@starter"])
        .expect(0)
        .stdout
        .contains("Total size:"));
    assert!(s
        .run(&["pack", "info", "clip/siglip2"])
        .expect(0)
        .stdout
        .contains("https://huggingface.co/"));
    assert!(s
        .run(&["pack", "info", "grounding/dino"])
        .expect(0)
        .stdout
        .contains("command:"));
    let install = s.run(&["install", "@starter", "--manifest-only"]).expect(0);
    assert!(
        install.stdout.contains("Installed ocr/rapid@"),
        "{}",
        install.stdout
    );
    let list = s.run(&["pack", "list", "ocr"]).expect(0).stdout;
    assert!(
        list.contains("ocr/rapid") && list.contains("installed"),
        "{list}"
    );
}

#[test]
fn an_empty_list_is_exit_code_1_with_and_without_json() {
    let s = Setup::new();
    for command in [&["search"][..], &["pack", "list"]] {
        let plain = s.run(&[command, &["zzzqq"]].concat()).expect(1);
        assert!(
            plain.stderr.contains("No packages found"),
            "{}",
            plain.stderr
        );
        s.run(&[command, &["zzzqq", "--json"]].concat())
            .expect(1)
            .json();
        s.run(&[command, &["vision", "--json"]].concat())
            .expect(0)
            .json();
    }
    assert_eq!(s.run(&["search", "zzzqq"]).stdout, "");
    assert_eq!(s.run(&["search", "zzzqq", "--json"]).stdout, "[]\n");
}

#[test]
fn a_refused_pack_add_changes_nothing() {
    let s = Setup::new();
    let junk = s.home.path().join("junk.onnx");
    fs::write(&junk, b"no model").unwrap();
    let junk = junk.to_str().unwrap();
    let add =
        |id: &str, more: &[&str]| s.run(&[&["pack", "add", id, "--from", junk], more].concat());

    s.run(&["install", "yolo/coco", "--manifest-only"])
        .expect(0);
    let pack = s.installed("yolo/coco");
    fs::write(pack.join("extra.txt"), b"kept").unwrap();
    let manifest = fs::read(pack.join("manifest.yaml")).unwrap();
    let run = add("yolo/coco", &["--classes", "x"]).expect(2);
    assert!(
        run.stderr.contains("Nothing was installed or changed"),
        "{}",
        run.stderr
    );
    let report = add("yolo/coco", &["--classes", "x", "--json"])
        .expect(2)
        .json();
    assert_eq!(report["supported"], false);
    assert_eq!(fs::read(pack.join("manifest.yaml")).unwrap(), manifest);
    assert!(pack.join("extra.txt").exists());
    assert_eq!(
        fs::read_dir(s.home.path().join("weights")).unwrap().count(),
        0
    );

    let victim = s.home.path().join("victim");
    fs::create_dir_all(victim.join("sub")).unwrap();
    fs::write(victim.join("precious.txt"), b"kept").unwrap();
    for id in ["../victim", "../../victim", "x/../..", "my/../../victim"] {
        add(id, &["--classes", "x"]).expect(2);
        assert!(
            victim.join("precious.txt").exists() && victim.join("sub").exists(),
            "{id}"
        );
    }
    for bad in [
        &["--classes", "x", "--input-size", "0"][..],
        &["--classes", "x", "--input-size", "9000"],
        &["--classes", "a,,b"],
        &["--classes", "x", "--role", "open_vocab"],
        &["--classes", "x", "--role", "wizard"],
    ] {
        add("my/new", bad).expect(2);
        assert!(!s.installed("my/new").exists(), "{bad:?}");
    }

    let run = add("my/new", &["--classes", "House Cat,dog", "--skip-validate"]).expect(0);
    assert!(
        run.stdout.contains("House Cat -> house_cat"),
        "{}",
        run.stdout
    );
    let run = s.run(&["pack", "validate", "my/new"]).expect(2);
    assert!(
        run.stdout.contains("[UNSUPPORTED] my/new"),
        "{}",
        run.stdout
    );
    s.run(&["install", "core/quality"]).expect(0);
    s.run(&["pack", "validate", "core/quality"]).expect(0);
    s.run(&["pack", "validate", "my/other"]).expect(2);
}

#[test]
fn credentials_in_a_model_url_are_not_printed() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut request = BufReader::new(stream.try_clone().unwrap()).lines();
            let first = request.next().unwrap().unwrap();
            // The client may not see the answer if its request is still unread.
            while !request.next().unwrap().unwrap().is_empty() {}
            let status = if first.contains("/model.onnx") {
                "200 OK"
            } else {
                "403 Forbidden"
            };
            let answer =
                format!("HTTP/1.1 {status}\r\nContent-Length: 4\r\nConnection: close\r\n\r\nonnx");
            stream.write_all(answer.as_bytes()).unwrap();
        }
    });
    let s = Setup::new();
    let add = |file: &str, more: &[&str]| -> Run {
        let url = format!("http://user:s3cret@{address}/{file}");
        let args = ["pack", "add", "my/new", "--classes", "x", "--from", &url];
        s.command(&[&args, more].concat())
            .env_remove("PICGREP_OFFLINE")
            .output()
            .unwrap()
            .into()
    };
    let shown = format!("http://{address}/");
    for run in [
        add("model.onnx", &["--skip-validate"]).expect(0),
        add("model.onnx", &["--skip-validate", "--json"]).expect(0),
        add("refused.onnx", &["--skip-validate"]).expect(2),
        s.run(&["pack", "info", "my/new"]).expect(0),
        s.run(&["pack", "info", "my/new", "--json"]).expect(0),
        s.run(&["models", "--json"]).expect(0),
    ] {
        let all = run.stdout + &run.stderr;
        assert!(all.contains(&shown) && !all.contains("s3cret"), "{all}");
    }

    // An `@` in a folder name is not the end of a password.
    let model = s.home.path().join("me@home").join("model.onnx");
    fs::create_dir(model.parent().unwrap()).unwrap();
    fs::write(&model, b"onnx").unwrap();
    let model = model.to_str().unwrap();
    let args = ["pack", "add", "my/local", "--classes", "x", "--from", model];
    let run = s.run(&[&args[..], &["--skip-validate"]].concat()).expect(0);
    assert!(run.stdout.contains(model), "{}", run.stdout);
    let run = s.run(&["pack", "info", "my/local", "--json"]).expect(0);
    let url = run.json()["manifest"]["weights"][0]["url"].clone();
    assert_eq!(url, format!("file://{model}"));
}

#[test]
fn a_broken_manifest_is_named_and_does_not_stop_the_others() {
    let s = Setup::new();
    s.run(&["red", "."]).expect(0);
    let folder = s.installed("x/y");
    fs::create_dir_all(&folder).unwrap();
    fs::write(folder.join("manifest.yaml"), "id: [").unwrap();
    let run = s.run(&["red", "."]).expect(0);
    assert_eq!(run.stdout.lines().count(), 2);
    assert_eq!(
        run.stderr.matches("manifest.yaml").count(),
        1,
        "{}",
        run.stderr
    );
    let doctor = s.run(&["doctor"]).expect(2).stdout;
    assert!(doctor.contains("picgrep remove \"x/y\""), "{doctor}");
    s.run(&["remove", "x/y"]).expect(0);
    s.run(&["doctor"]).expect(0);
}

#[test]
fn a_damaged_cache_costs_a_warning_and_can_be_cleared() {
    let s = Setup::new();
    let cache = s.home.path().join("cache.sqlite");
    let damage = || fs::write(&cache, [7u8; 20_000]).unwrap();
    damage();
    let run = s.run(&["red", "."]).expect(0);
    assert_eq!(run.stdout.lines().count(), 2);
    assert_eq!(
        run.stderr.matches("was damaged").count(),
        1,
        "{}",
        run.stderr
    );
    assert_eq!(s.run(&["red", "."]).expect(0).stderr, "");

    damage();
    let run = s.run(&["cache", "stats"]).expect(2);
    assert!(
        run.stderr.contains("cache.sqlite") && run.stderr.contains("picgrep cache clear"),
        "{}",
        run.stderr
    );
    s.run(&["cache", "clear"]).expect(0);
    s.run(&["cache", "stats"]).expect(0);
}

#[test]
fn cache_clear_can_be_limited_to_a_package() {
    let s = Setup::new();
    s.run(&["red -blur", "."]).expect(0);
    let ids = || {
        let stats = s.run(&["cache", "stats", "--json"]).expect(0).json();
        let packages = stats["packages"].as_array().unwrap().iter();
        packages
            .map(|p| p["package_id"].as_str().unwrap().to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(ids(), ["core/color", "core/quality"]);
    let run = s
        .run(&["cache", "clear", "--package", "core/color"])
        .expect(0);
    assert!(run.stdout.starts_with("Cleared 3 "), "{}", run.stdout);
    assert_eq!(ids(), ["core/quality"]);
}

#[test]
fn doctor_checks_what_it_calls_verified() {
    let s = Setup::new();
    let model = s.home.path().join("tiny.onnx");
    fs::write(&model, b"weights").unwrap();
    let model = model.to_str().unwrap();
    s.run(&[
        "pack",
        "add",
        "my/pack",
        "--from",
        model,
        "--classes",
        "x",
        "--skip-validate",
    ])
    .expect(0);
    let doctor = |code| {
        let run = s.run(&["doctor"]).expect(code);
        run.stdout
            .lines()
            .find(|l| l.contains("my/pack"))
            .unwrap()
            .to_string()
    };
    assert!(doctor(0).contains("ready (1 weight(s) verified)"));
    let weight = fs::read_dir(s.home.path().join("weights"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    fs::write(&weight, b"tampered").unwrap();
    assert!(doctor(2).contains("checksum mismatch of `tiny.onnx`; add `my/pack` again"));
    fs::remove_file(&weight).unwrap();
    assert!(doctor(0).contains("missing `tiny.onnx`"));

    s.run(&["install", "ocr/rapid", "--manifest-only"])
        .expect(0);
    s.run(&["install", "core/color"]).expect(0);
    let all = s.run(&["doctor"]).expect(0).stdout;
    assert!(all.contains("run `picgrep install ocr/rapid`"), "{all}");
    assert!(
        all.lines()
            .any(|l| l.contains("core/color") && l.ends_with("ready (built-in)")),
        "{all}"
    );

    let config = s.home.path().join("config.toml");
    fs::write(&config, "execution_provider = \"cuda\"\n").unwrap();
    let warns = s
        .run(&["doctor"])
        .expect(0)
        .stdout
        .contains("has no effect");
    assert_eq!(warns, !cfg!(feature = "cuda"));
    fs::write(&config, "xx = [").unwrap();
    let broken = s.run(&["doctor"]).expect(2).stdout;
    assert!(
        broken.contains("Configuration: ERROR") && broken.contains("config.toml"),
        "{broken}"
    );
    s.run(&["red", "."]).expect(2);
}

#[test]
fn a_guessed_word_is_reported_with_the_pack_that_knows_it() {
    let s = Setup::new();
    for pack in ["core/quality", "core/color"] {
        s.run(&["install", pack]).expect(0);
    }
    s.run(&["install", "clip/open", "--manifest-only"])
        .expect(0);
    for (word, pack) in [("hands_up", "pose/movenet"), ("laptop", "yolo/coco")] {
        // The model itself is missing, so the search cannot finish.
        let run = s.run(&[word, "."]).expect(2);
        let warnings = run.stderr.matches("falling back to `clip/open`").count();
        assert_eq!(warnings, 1, "{}", run.stderr);
        assert!(
            run.stderr.contains(&format!("picgrep install {pack}")),
            "{}",
            run.stderr
        );
    }
    let run = s.run(&["clip:\"a laptop\"", "."]).expect(2);
    assert!(!run.stderr.contains("note:"), "{}", run.stderr);
    let run = s.run(&["red", "."]).expect(0);
    assert_eq!(run.stderr, "");
}

#[test]
fn plan_and_search_use_the_preferred_pack() {
    let s = Setup::new();
    for pack in ["ocr/rapid", "ocr/server"] {
        s.run(&["install", pack, "--manifest-only"]).expect(0);
    }
    let used = || {
        let plan = s.run(&["plan", "text:\"hi\"", "--json"]).expect(0).json();
        plan["installed_packs_used"][0]["id"]
            .as_str()
            .unwrap()
            .to_string()
    };
    assert_eq!(used(), "ocr/rapid");
    fs::write(
        s.home.path().join("config.toml"),
        "preferred_ocr = \"ocr/server\"\n",
    )
    .unwrap();
    assert_eq!(used(), "ocr/server");
}

#[test]
fn an_unknown_word_names_the_pack_that_knows_it() {
    let s = Setup::new();
    for (query, pack) in [
        ("cat", "yolo/coco"),
        ("hands_up", "pose/movenet"),
        ("smiling:person", "face/emotion"),
    ] {
        let run = s.run(&[query, "."]).expect(2);
        assert!(
            run.stderr.contains(&format!("`picgrep install {pack}`")),
            "{}",
            run.stderr
        );
        assert!(!run.stderr.contains("clip/open"), "{}", run.stderr);
    }
    // Each word gets its own advice.
    let run = s.run(&["unicorn cat", "."]).expect(2);
    assert!(
        run.stderr.contains("install `clip/open`")
            && run.stderr.contains("`yolo/coco` knows `cat`;"),
        "{}",
        run.stderr
    );
    // The license of the pack counts, too.
    let run = s.run(&["--commercial-only", "sky", "."]).expect(2);
    assert!(!run.stderr.contains("seg/segformer"), "{}", run.stderr);
    let run = s.run(&["sky", "."]).expect(2);
    assert!(run.stderr.contains("seg/segformer"), "{}", run.stderr);
}

#[test]
fn a_short_option_before_the_query_is_not_searched() {
    let s = Setup::new();
    for (args, hint) in [
        (["-t1", "red"], "write `-t 1`"),
        (["-rt1", "red"], "write `-r -t 1`"),
        (["-H100", "red"], "write `-H 100`"),
    ] {
        let run = s.run(&[args[0], args[1], s.folder()]).expect(2);
        assert_eq!(run.stdout, "");
        assert!(run.stderr.contains(hint), "{}", run.stderr);
    }
    for args in [["-t", "1", "red", "."], ["red", ".", "-t1", "-r"]] {
        assert_eq!(s.run(&args).expect(0).stdout.lines().count(), 1);
    }
    // Queries that start with the letters of options.
    assert_eq!(s.run(&["-red", "."]).expect(0).file_names(), ["c_blue.png"]);
    assert_eq!(s.run(&["-blur", "."]).expect(0).stdout.lines().count(), 3);
    let run = s.run(&["-(t3)", "."]).expect(2);
    assert!(run.stderr.contains("E105"), "{}", run.stderr);
}

/// The release notes name these codes.
#[test]
fn a_limit_of_zero_and_an_inverted_ranking_have_their_own_exit_codes() {
    let s = Setup::new();
    for limit in ["--limit", "--top"] {
        assert_eq!(s.run(&["red", ".", limit, "0"]).expect(1).stdout, "");
    }
    let run = s.run(&["-v", "--similar", "a_red.png", "."]).expect(2);
    assert!(run.stderr.contains("needs a query"), "{}", run.stderr);
}

#[test]
fn a_contact_sheet_command_can_be_repeated() {
    let s = Setup::new();
    for name in ["sheet.jpg", "sheet.png", "sheet.gif", "sheet.webp"] {
        for _ in 0..2 {
            let run = s.run(&["red", ".", "--contact-sheet", name]).expect(0);
            assert_eq!(run.file_names(), ["a_red.png", "b_red.png"], "{name}");
        }
        fs::remove_file(s.photo(name)).unwrap();
    }
}

#[test]
fn a_preference_without_effect_is_reported() {
    let s = Setup::new();
    for pack in ["ocr/english", "ocr/rapid"] {
        s.run(&["install", pack, "--manifest-only"]).expect(0);
    }
    fs::create_dir(s.photo("empty")).unwrap();
    let search = |query: &str| s.run(&[query, "empty"]).expect(1).stderr;
    let doctor = || s.run(&["doctor"]).expect(0).stdout;
    let plan = || s.run(&["plan", "text:\"hi\""]).expect(0).stdout;
    let write = |config: &str| fs::write(s.home.path().join("config.toml"), config).unwrap();

    write("preferred_ocr = \"ocr/rapid\"\n\n[trusted_plugins]\n");
    assert_eq!(search("text:\"hi\""), "");
    assert!(!doctor().contains("preferred_ocr"));
    for (config, hint) in [
        (
            "[trusted_plugins]\npreferred_ocr = \"ocr/rapid\"\n",
            "move the line to the top",
        ),
        ("preferred_ocr = \"ocr/rapd\"\n", "names `ocr/rapd`"),
        ("prefered_ocr = \"ocr/rapid\"\n", "is not a setting"),
    ] {
        write(config);
        for output in [search("text:\"hi\""), doctor(), plan()] {
            assert!(output.contains(hint), "{config}: {output}");
        }
        // This search would not use the pack anyway.
        assert_eq!(search("red"), "");
        // Without a terminal the interactive mode ends at once.
        let interactive = s.run(&["-i", "red", "empty"]).expect(2).stderr;
        assert!(interactive.contains(hint), "{config}: {interactive}");
    }

    // An installed pack is not called missing.
    let own = "id: my/ocr\nversion: 1.0.0\nlicense: CC-BY-NC-4.0\nrole: ocr\ncost: medium\nrunner: onnx-ocr\nweights:\n  - name: m.onnx\n    url: https://example.com/m.onnx\n    sha256: 0000000000000000000000000000000000000000000000000000000000000000\n";
    let own = s.manifest("ocr.yaml", own);
    s.run(&["install", &own, "--manifest-only"]).expect(0);
    write("preferred_ocr = \"my/ocr\"\n");
    assert_eq!(search("text:\"hi\""), "");
    let text = ["text:\"hi\"", "empty", "--commercial-only", "--explain"];
    let search = s.run(&text).expect(1).stderr;
    let plan = s.run(&["plan", text[0], text[2]]).expect(0).stdout;
    for output in [search, plan] {
        assert!(
            output.contains("whose license CC-BY-NC-4.0") && !output.contains("not an installed"),
            "{output}"
        );
    }
}

#[test]
fn installing_over_an_own_pack_is_reported() {
    let s = Setup::new();
    let own = "id: yolo/coco\nversion: 9.9.9\nlicense: MIT\nrole: detector\ncost: medium\nrunner: onnx-yolo\nclasses: [helmet]\nweights:\n  - name: m.onnx\n    url: https://example.com/m.onnx\n    sha256: 0000000000000000000000000000000000000000000000000000000000000000\n";
    let own = s.manifest("own.yaml", own);
    let version = || {
        let manifest = s.installed("yolo/coco").join("manifest.yaml");
        let manifest = fs::read_to_string(manifest).unwrap();
        manifest.contains("9.9.9")
    };
    for args in [
        &["install", "yolo/coco", "--manifest-only"][..],
        &["install", "@bundle/starter", "--manifest-only"],
        &["setup", "--manifest-only"],
    ] {
        for _ in 0..2 {
            let run = s.run(&["install", &own, "--manifest-only"]).expect(0);
            assert_eq!(run.stderr, "");
            assert!(version());
        }
        let run = s.run(args).expect(0);
        assert!(
            run.stderr.contains("this replaces your own `yolo/coco`"),
            "{args:?}: {}",
            run.stderr
        );
        assert!(!version());
        assert_eq!(s.run(args).expect(0).stderr, "");
    }
}

#[test]
fn a_bundle_that_fails_after_it_replaced_an_own_pack_says_so() {
    let s = Setup::new();
    let pack = |id: &str, class: &str, url: &str, file: &Path| {
        format!(
            "id: {id}\nversion: 1.0.0\nlicense: MIT\nrole: detector\ncost: low\nrunner: onnx-yolo\n\
             classes: [{class}]\nweights:\n  - name: m.onnx\n    url: {url}\n    sha256: {}\n",
            picgrep_registry::sha256_file(file).unwrap()
        )
    };
    let corp = s.home.path().join("corp");
    for folder in ["packages/corp/one", "packages/corp/two", "bundles"] {
        fs::create_dir_all(corp.join(folder)).unwrap();
    }
    let weight = s.photo("a_red.png");
    let url = weight.to_str().unwrap();
    let write = |file: &str, text: String| fs::write(corp.join(file), text).unwrap();
    write(
        "packages/corp/one/manifest.yaml",
        pack("corp/one", "crate", url, &weight),
    );
    write(
        "packages/corp/two/manifest.yaml",
        pack(
            "corp/two",
            "pallet",
            "https://example.com/m.onnx",
            &s.photo("b_red.png"),
        ),
    );
    write(
        "bundles/both.yaml",
        "name: both\ndescription: Both\npackages: [corp/one, corp/two]\n".into(),
    );
    s.run(&["registry", "add", "corp", corp.to_str().unwrap()])
        .expect(0);

    let own = s.manifest("own.yaml", &pack("corp/one", "helmet", url, &weight));
    s.run(&["install", &own]).expect(0);
    // The second pack would need a download.
    let run = s.run(&["install", "@bundle/both"]).expect(2);
    let installed = fs::read_to_string(s.installed("corp/one").join("manifest.yaml")).unwrap();
    assert!(installed.contains("crate"), "{installed}");
    assert!(
        run.stderr.contains("this replaces your own `corp/one`"),
        "{}",
        run.stderr
    );
}

#[test]
fn a_home_that_cannot_be_created_stops_only_what_writes_there() {
    let s = Setup::new();
    let file = s.home.path().join("file");
    fs::write(&file, "").unwrap();
    let run = |args: &[&str]| -> Run {
        let mut command = s.command(args);
        command.env("PICGREP_HOME", file.join("home"));
        command.output().unwrap().into()
    };
    let found = run(&["-l", "sharp", s.folder()]).expect(0);
    assert_eq!(found.file_names().len(), 3);
    let doctor = run(&["doctor"]).expect(2);
    assert!(
        doctor.stdout.contains("Home folder: ERROR"),
        "{}",
        doctor.stdout
    );
    run(&["install", "core/color"]).expect(2);
}

#[test]
fn a_bundle_with_an_unknown_pack_is_not_called_safe() {
    let s = Setup::new();
    let registry = s.home.path().join("source");
    fs::create_dir_all(registry.join("bundles")).unwrap();
    fs::write(
        registry.join("bundles/zzkit.yaml"),
        "name: zzkit\ndescription: Test bundle\npackages:\n  - core/color\n  - team/gone\n",
    )
    .unwrap();
    s.run(&["registry", "add", "team", registry.to_str().unwrap()])
        .expect(0);
    let list = s.run(&["pack", "list", "zzkit"]).expect(0).stdout;
    assert!(
        list.contains("team/gone (MISSING)") && !list.contains("COMMERCIAL-SAFE"),
        "{list}"
    );
    s.run(&["pack", "list", "zzkit", "--commercial-only"])
        .expect(1);
}

#[test]
fn a_cut_reference_image_is_reported_by_the_cli_and_mcp() {
    let s = Setup::new();
    let noise = |x: u32, y: u32| Rgb([(x * 7 + y * 13) as u8, (x * y) as u8, (x ^ y) as u8]);
    let whole = s.home.path().join("whole.jpg");
    ImageBuffer::from_fn(64, 64, noise).save(&whole).unwrap();
    let bytes = fs::read(&whole).unwrap();
    let half = s.home.path().join("half.jpg");
    fs::write(&half, &bytes[..bytes.len() * 3 / 4]).unwrap();

    let run = s
        .run(&["--similar", half.to_str().unwrap(), s.folder()])
        .expect(0);
    assert!(
        run.stderr.contains("half.jpg") && run.stderr.contains("truncated"),
        "{}",
        run.stderr
    );
    let call = serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "picgrep_search", "arguments": {"similar": half, "paths": [s.folder()]}}});
    let run = s
        .run_with_stdin(&["mcp"], format!("{call}\n").as_bytes())
        .expect(0);
    assert!(
        run.stdout.contains("half.jpg") && run.stdout.contains("truncated"),
        "{}",
        run.stdout
    );
}
