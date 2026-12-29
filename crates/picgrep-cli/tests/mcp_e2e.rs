use std::io::Write;
use std::process::{Command, Stdio};

use image::{ImageBuffer, Rgb};
use serde_json::{json, Value};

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
                    "output_path":sheet.to_str().unwrap()
                }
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
    assert_eq!(resps.len(), 3);
    assert_eq!(resps[1]["result"]["isError"], false);
    let search_payload: Value =
        serde_json::from_str(resps[1]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(search_payload["total_matched"], 1);

    assert_eq!(resps[2]["result"]["isError"], false);
    assert!(sheet.exists());
}
