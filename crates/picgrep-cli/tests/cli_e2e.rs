use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use image::{ImageBuffer, Rgb};

fn picgrep_bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_picgrep"))
}

fn write_blurry_dark_png(path: &Path) {
    let img = ImageBuffer::from_pixel(64, 64, Rgb([15u8, 15u8, 15u8]));
    img.save(path).unwrap();
}

fn write_sharp_red_png(path: &Path) {
    let img = ImageBuffer::from_fn(64, 64, |x, y| {
        if ((x / 4) + (y / 4)) % 2 == 0 {
            Rgb([230u8, 20u8, 20u8])
        } else {
            Rgb([180u8, 10u8, 10u8])
        }
    });
    img.save(path).unwrap();
}

#[test]
fn cli_exit_codes_flags_stdin_pipe_json_jsonl_explain_and_contact_sheet() {
    let home = tempfile::tempdir().unwrap();
    let imgs = tempfile::tempdir().unwrap();
    let sub = imgs.path().join("nested");
    fs::create_dir_all(&sub).unwrap();

    let p_blur = imgs.path().join("01_blur.png");
    let p_sharp = imgs.path().join("02_sharp_red.png");
    let p_nested = sub.join("03_nested_red.png");
    write_blurry_dark_png(&p_blur);
    write_sharp_red_png(&p_sharp);
    write_sharp_red_png(&p_nested);

    // 1. Subcommands: search, install, models, vocab
    let search_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args(["search", "quality"])
        .output()
        .unwrap();
    assert_eq!(search_out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&search_out.stdout).contains("core/quality"));

    let install_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args(["install", "core/quality", "--commercial-only"])
        .output()
        .unwrap();
    assert_eq!(install_out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&install_out.stdout).contains("MIT"));

    let install_color = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args(["install", "core/color"])
        .output()
        .unwrap();
    assert_eq!(install_color.status.code(), Some(0));

    let models_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .arg("models")
        .output()
        .unwrap();
    assert_eq!(models_out.status.code(), Some(0));
    let models_txt = String::from_utf8_lossy(&models_out.stdout);
    assert!(models_txt.contains("core/quality"));
    assert!(models_txt.contains("core/color"));

    let vocab_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .arg("vocab")
        .output()
        .unwrap();
    assert_eq!(vocab_out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&vocab_out.stdout).contains("blur"));

    // 1b. `picgrep plan` advises missing packs + VLM/vLLM handoff + JSON output
    let plan_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args(["plan", "--json", "-blur red mug near forklift"])
        .output()
        .unwrap();
    assert_eq!(plan_out.status.code(), Some(0));
    let plan_json: serde_json::Value = serde_json::from_slice(&plan_out.stdout).unwrap();
    assert_eq!(plan_json["readiness"], "vlm_assisted");
    assert!(plan_json["missing_packs_to_install"]
        .as_array()
        .unwrap()
        .iter()
        .any(|p| p["id"] == "yolo/coco"));
    assert!(plan_json["vlm_requirements"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v["term"] == "forklift"));
    assert!(plan_json["hybrid_prefilter_query"]
        .as_str()
        .unwrap()
        .contains("-blur"));

    // 2. Leading hyphen negation query (`-blur red`) + exit code 0 (match) + non-recursive
    let q_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args(["-blur red", imgs.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(q_out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&q_out.stdout);
    assert!(stdout.contains("02_sharp_red.png"));
    assert!(!stdout.contains("01_blur.png"));
    assert!(!stdout.contains("03_nested_red.png"));

    // 3. Recursive `-r` + `-c` count = 2
    let rec_count = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args(["-r", "-c", "-blur red", imgs.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(rec_count.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&rec_count.stdout).trim(), "2");

    // 4. `--limit 1` + `--jsonl`
    let jsonl_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args([
            "-r",
            "--limit",
            "1",
            "--jsonl",
            "red",
            imgs.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(jsonl_out.status.code(), Some(0));
    let lines: Vec<&str> = std::str::from_utf8(&jsonl_out.stdout)
        .unwrap()
        .lines()
        .collect();
    assert_eq!(lines.len(), 1);
    let parsed: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert!(parsed.get("blake3").is_some());

    // 5. Invert match `-v` on `red` -> matches `01_blur.png`
    let inv_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args(["-v", "-l", "red", imgs.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(inv_out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&inv_out.stdout).contains("01_blur.png"));

    // 6. No match -> Exit Code 1!
    let nomatch_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args(["blue", imgs.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(nomatch_out.status.code(), Some(1));

    // 7. Syntax / static scope error -> Exit Code 2!
    let err_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args(["blur on red", imgs.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(err_out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&err_out.stderr).contains("E101"));

    // 8. Stdin path piping + `--json` + `--contact-sheet` + `--explain`
    let sheet = imgs.path().join("out_sheet.jpg");
    let mut child = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args([
            "--json",
            "--explain",
            "--contact-sheet",
            sheet.to_str().unwrap(),
            "-blur red",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "{}", p_blur.display()).unwrap();
        writeln!(stdin, "{}", p_sharp.display()).unwrap();
    }
    let piped = child.wait_with_output().unwrap();
    assert_eq!(piped.status.code(), Some(0));
    let arr: serde_json::Value = serde_json::from_slice(&piped.stdout).unwrap();
    assert_eq!(arr.as_array().unwrap().len(), 1);
    assert!(String::from_utf8_lossy(&piped.stderr).contains("Execution Summary:"));
    assert!(sheet.exists());

    // 9. Cache stats & clear
    let stats_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args(["cache", "stats"])
        .output()
        .unwrap();
    assert_eq!(stats_out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&stats_out.stdout).contains("Total entries:"));

    let clear_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args(["cache", "clear"])
        .output()
        .unwrap();
    assert_eq!(clear_out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&clear_out.stdout).contains("Cleared"));
}

#[test]
fn cli_builtin_bootstrap_and_no_auto_install_guard() {
    let home = tempfile::tempdir().unwrap();
    let imgs = tempfile::tempdir().unwrap();
    write_sharp_red_png(&imgs.path().join("sharp_red.png"));

    // 1. Fresh PICGREP_HOME with ZERO prior install: built-in `-blur red` works out of the box!
    let out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args([
            "--no-auto-install",
            "-c",
            "-blur red",
            imgs.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "1");

    // 2. With `--no-auto-install`, querying an uninstalled starter ONNX class (`cat`) fails fast with E105 (no network).
    let no_auto = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args(["--no-auto-install", "cat", imgs.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(no_auto.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&no_auto.stderr);
    assert!(stderr.contains("E105"));
    assert!(!stderr.contains("auto-installing"));

    // 3. `PICGREP_OFFLINE=1` also disables auto-install cleanly for air-gapped CI and prints self-healing guidance.
    let offline = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .env("PICGREP_OFFLINE", "1")
        .args(["text:/INV/", imgs.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(offline.status.code(), Some(2));
    let offline_err = String::from_utf8_lossy(&offline.stderr);
    assert!(offline_err.contains("E102"));
    assert!(offline_err.contains("picgrep setup"));
    assert!(!offline_err.contains("auto-installing"));

    // 4. `picgrep setup --manifest-only --json` bootstraps starter manifests for offline/sandboxed agents.
    let setup = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args(["setup", "--manifest-only", "--json"])
        .output()
        .unwrap();
    assert_eq!(setup.status.code(), Some(0));
    let setup_json: serde_json::Value =
        serde_json::from_slice(&setup.stdout).expect("valid setup json");
    assert_eq!(setup_json["zero_ml_ready"], true);
    assert!(setup_json["installed"].as_array().unwrap().len() >= 4);
}

#[test]
fn cli_null_exclude_megapixel_guard_similar_ranking_and_kitty_preview() {
    let home = tempfile::tempdir().unwrap();
    let imgs = tempfile::tempdir().unwrap();
    let ignored_dir = imgs.path().join("node_modules");
    fs::create_dir_all(&ignored_dir).unwrap();

    let p_red = imgs.path().join("a_red.png");
    let p_blue = imgs.path().join("b_blue.png");
    let p_ignored = ignored_dir.join("ignored_red.png");
    write_sharp_red_png(&p_red);
    write_sharp_red_png(&p_ignored);
    ImageBuffer::from_pixel(64, 64, Rgb([20u8, 40, 230]))
        .save(&p_blue)
        .unwrap();

    // 1. Default junk dir skip (`node_modules`) + `-0` NUL-terminated output
    let null_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args([
            "--no-auto-install",
            "-r",
            "-0",
            "red",
            imgs.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(null_out.status.code(), Some(0));
    let parts: Vec<&[u8]> = null_out
        .stdout
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .collect();
    assert_eq!(parts.len(), 1);
    let first = String::from_utf8_lossy(parts[0]);
    assert!(first.contains("a_red.png"));
    assert!(!first.contains("node_modules"));

    // 2. `--exclude '*blue*'` skips `b_blue.png`, which matches without it
    let control = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args([
            "--no-auto-install",
            "-r",
            "-c",
            "blue",
            imgs.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&control.stdout).trim(), "1");
    let exc_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args([
            "--no-auto-install",
            "-r",
            "-c",
            "--exclude",
            "*blue*",
            "blue",
            imgs.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(exc_out.status.code(), Some(1));

    // 3. `--max-image-megapixels 0.001` skips 64x64 (0.004 MP) cleanly without crashing
    let mp_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args([
            "--no-auto-install",
            "--no-cache",
            "--max-image-megapixels",
            "0.001",
            "red",
            imgs.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(mp_out.status.code(), Some(1));

    // 4. Standalone `--similar` ranks `a_red.png` #1 above `b_blue.png` with zero ML models!
    let sim_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args([
            "--similar",
            p_red.to_str().unwrap(),
            "--top",
            "2",
            "--json",
            imgs.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(sim_out.status.code(), Some(0));
    let sim_arr: serde_json::Value = serde_json::from_slice(&sim_out.stdout).unwrap();
    let items = sim_arr.as_array().unwrap();
    assert_eq!(items.len(), 2);
    assert!(items[0]["path"].as_str().unwrap().contains("a_red.png"));
    assert!(
        items[0]["similarity_score"].as_f64().unwrap()
            > items[1]["similarity_score"].as_f64().unwrap()
    );

    // 5. Hybrid `--similar` + DSL filter (`-blur red`) returns ONLY filtered matches ranked by similarity
    let hyb_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args([
            "--no-auto-install",
            "--similar",
            p_red.to_str().unwrap(),
            "--top",
            "5",
            "-blur red",
            imgs.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(hyb_out.status.code(), Some(0));
    let hyb_txt = String::from_utf8_lossy(&hyb_out.stdout);
    assert!(hyb_txt.contains("a_red.png"));
    assert!(!hyb_txt.contains("b_blue.png"));

    // 6. `-p` / `--preview` emits Kitty Graphics Protocol APC sequences + path
    let prev_out = picgrep_bin()
        .env("PICGREP_HOME", home.path())
        .args([
            "--no-auto-install",
            "-p",
            "-H",
            "120",
            "red",
            imgs.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(prev_out.status.code(), Some(0));
    let prev_txt = String::from_utf8_lossy(&prev_out.stdout);
    assert!(prev_txt.contains("\x1b_Ga=T,f=100"));
    assert!(prev_txt.contains("a_red.png"));
}
