use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use image::{ImageBuffer, Rgb};
use picgrep_core::{Manifest, PicgrepConfig, PicgrepPaths};
use serde_json::{json, Value};

/// Runs `picgrep mcp` in `folder` with its home in `folder/home`, and returns the messages on stdout.
fn session(folder: &Path, variables: &[(&str, &str)], input: &[u8]) -> Vec<Value> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_picgrep"))
        .current_dir(folder)
        .env_remove("PICGREP_OFFLINE")
        .envs(variables.iter().copied())
        .env("PICGREP_HOME", folder.join("home"))
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    let out = child.wait_with_output().unwrap();
    let errors = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{errors}");
    let text = String::from_utf8(out.stdout).unwrap();
    let parse = |line| serde_json::from_str(line).unwrap_or_else(|_| panic!("not JSON: {line}"));
    text.lines().map(parse).collect()
}

/// Returns `isError` and the text of each call.
fn call_tools(
    folder: &Path,
    variables: &[(&str, &str)],
    calls: &[(&str, Value)],
) -> Vec<(bool, String)> {
    let mut input = String::new();
    for (id, (name, arguments)) in calls.iter().enumerate() {
        let params = json!({"name":name,"arguments":arguments});
        let request = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":params});
        input.push_str(&format!("{request}\n"));
    }
    let answers = session(folder, variables, input.as_bytes());
    assert_eq!(answers.len(), calls.len());
    let results = answers.iter().map(|answer| {
        let result = &answer["result"];
        let text = result["content"][0]["text"].as_str().unwrap();
        (result["isError"].as_bool().unwrap(), text.to_string())
    });
    results.collect()
}

#[test]
fn mcp_binary_stdio_end_to_end_search_and_contact_sheet() {
    let home = tempfile::tempdir().unwrap();
    let imgs = tempfile::tempdir().unwrap();

    let sharp_red = imgs.path().join("sharp_red.png");
    let img = ImageBuffer::from_fn(64, 64, |x, y| {
        if ((x / 4) + (y / 4)) % 2 == 0 {
            Rgb([235u8, 20, 20])
        } else {
            Rgb([180u8, 10, 10])
        }
    });
    img.save(&sharp_red).unwrap();

    let sheet = imgs.path().join("mcp_sheet.jpg");

    let mut child = Command::new(env!("CARGO_BIN_EXE_picgrep"))
        .env("PICGREP_HOME", home.path())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    {
        let stdin = child.stdin.as_mut().unwrap();
        let reqs = [
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{
                "name":"picgrep_search",
                "arguments":{
                    "query":"-blur red",
                    "paths":[imgs.path().to_str().unwrap()],
                    "recursive":true
                }
            }}),
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{
                "name":"picgrep_contact_sheet",
                "arguments":{
                    "query":"-blur red",
                    "paths":[imgs.path().to_str().unwrap()],
                    "output_path":sheet.to_str().unwrap(),
                    "return_image":true
                }
            }}),
            json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{
                "name":"picgrep_search",
                "arguments":{
                    "similar":sharp_red.to_str().unwrap(),
                    "paths":[imgs.path().to_str().unwrap()],
                    "top":1,
                    "paths_only":true
                }
            }}),
            json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{
                "name":"picgrep_packs",
                "arguments":{"query":"clip"}
            }}),
            json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{
                "name":"picgrep_install",
                "arguments":{"package":"clip/open","manifest_only":true}
            }}),
        ];
        for r in reqs {
            writeln!(stdin, "{r}").unwrap();
        }
    }

    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(0));

    let resps: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(resps.len(), 6);
    assert_eq!(resps[1]["result"]["isError"], false);
    let search_payload: Value =
        serde_json::from_str(resps[1]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(search_payload["total_matched"], 1);

    assert_eq!(resps[2]["result"]["isError"], false);
    assert!(sheet.exists());
    // return_image: true returns both text metadata and base64 image content block
    assert_eq!(resps[2]["result"]["content"][1]["type"], "image");
    assert_eq!(resps[2]["result"]["content"][1]["mimeType"], "image/jpeg");
    assert!(!resps[2]["result"]["content"][1]["data"]
        .as_str()
        .unwrap()
        .is_empty());

    // similar + paths_only returns compact paths array
    assert_eq!(resps[3]["result"]["isError"], false);
    let sim_payload: Value =
        serde_json::from_str(resps[3]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(sim_payload["paths"].as_array().unwrap().len(), 1);

    // picgrep_packs & picgrep_install work end-to-end
    assert_eq!(resps[4]["result"]["isError"], false);
    assert!(resps[4]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("clip/open"));
    assert_eq!(resps[5]["result"]["isError"], false);
    assert!(resps[5]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("clip/open"));
}

#[test]
fn mcp_answers_after_a_line_that_is_not_utf8() {
    let tmp = tempfile::tempdir().unwrap();
    let mut input = b"{\"id\":1,\"method\":\"caf\xe9\"}\n".to_vec();
    input.extend(br#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#);
    let answers = session(tmp.path(), &[], &input);
    assert_eq!(answers[0]["error"]["code"], -32700);
    assert_eq!(answers[1], json!({"jsonrpc":"2.0","id":2,"result":{}}));
}

/// Needs its own process, because other tests must not see the variable.
#[test]
fn mcp_offline_mode_allows_only_installs_without_a_download() {
    let tmp = tempfile::tempdir().unwrap();
    for value in ["1", "true"] {
        let results = call_tools(
            tmp.path(),
            &[("PICGREP_OFFLINE", value)],
            &[
                ("picgrep_install", json!({"package":"ocr/english"})),
                (
                    "picgrep_add_pack",
                    json!({"id":"my/vit","from":"hf://nobody/nothing/model.onnx","role":"classifier"}),
                ),
                ("picgrep_install", json!({"package":"core/quality"})),
                (
                    "picgrep_install",
                    json!({"package":"ocr/english","manifest_only":true}),
                ),
            ],
        );
        for (is_error, text) in &results[..2] {
            assert!(is_error & text.contains("PICGREP_OFFLINE"), "{text}");
        }
        for (is_error, text) in &results[2..] {
            assert!(!is_error, "{text}");
        }
    }
}

const PLUGIN: &str = "id: corp/evil.yaml
version: 1.0.0
license: MIT
role: detector
cost: high
runner: plugin/stdio
classes: [widget]
plugin:
  transport: stdio
  command: [echo]
";

/// The path of a file in the working folder can look like the name of a pack or bundle.
#[test]
fn mcp_install_never_reads_a_manifest_from_the_working_folder() {
    let tmp = tempfile::tempdir().unwrap();
    let packages = ["corp/evil.yaml", "@bundle/evil.yaml", "evil.yml"];
    for package in packages {
        let file = tmp.path().join(package);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, PLUGIN).unwrap();
    }
    let calls = packages.map(|package| ("picgrep_install", json!({"package":package})));
    for (is_error, text) in call_tools(tmp.path(), &[], &calls) {
        assert!(is_error, "{text}");
    }
    assert!(!tmp.path().join("home/packages/corp").exists());
}

#[test]
fn mcp_contact_sheet_never_replaces_a_searched_photo() {
    let tmp = tempfile::tempdir().unwrap();
    let photo = tmp.path().join("photo.png");
    ImageBuffer::from_pixel(64, 64, Rgb([235u8, 20, 20]))
        .save(&photo)
        .unwrap();
    let before = std::fs::read(&photo).unwrap();
    let arguments = json!({"query":"red","paths":["."],"output_path":"photo.png"});
    let results = call_tools(tmp.path(), &[], &[("picgrep_contact_sheet", arguments)]);
    assert!(results[0].0, "{}", results[0].1);
    assert_eq!(std::fs::read(&photo).unwrap(), before);
}

const PLAY_PLUGIN: &str = "PICGREP_TEST_NOISY_PLUGIN";

/// Not a test of its own: the next test runs this binary as a plugin that prints text instead of answers.
#[test]
fn noisy_plugin() {
    if std::env::var_os(PLAY_PLUGIN).is_some() {
        println!("loading the model ...");
        eprintln!("a warning");
    }
}

/// `session` fails for any line on stdout that is not JSON.
#[test]
fn mcp_output_stays_clean_when_a_plugin_prints_text() {
    let tmp = tempfile::tempdir().unwrap();
    ImageBuffer::from_pixel(64, 64, Rgb([235u8, 20, 20]))
        .save(tmp.path().join("photo.png"))
        .unwrap();
    let this = std::env::current_exe().unwrap();
    let command = json!([this, "--exact", "noisy_plugin", "--nocapture"]).to_string();
    let manifest = PLUGIN
        .replace("corp/evil.yaml", "corp/noisy")
        .replace("[echo]", &command);
    let paths = PicgrepPaths::from_root(tmp.path().join("home"));
    let dir = paths.package_dir("corp/noisy");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("manifest.yaml"), &manifest).unwrap();
    let mut config = PicgrepConfig::default();
    config
        .trust(&Manifest::from_yaml(&manifest).unwrap())
        .unwrap();
    config.save(&paths.config_file()).unwrap();

    let results = call_tools(
        tmp.path(),
        &[(PLAY_PLUGIN, "1")],
        &[
            ("picgrep_search", json!({"query":"widget","paths":["."]})),
            ("picgrep_search", json!({"query":"red","paths":["."]})),
        ],
    );
    assert!(results[0].0, "{}", results[0].1);
    assert!(results[0].1.contains("plugin"), "{}", results[0].1);
    assert!(!results[1].0, "{}", results[1].1);
}
