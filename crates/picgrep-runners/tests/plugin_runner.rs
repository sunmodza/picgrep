//! Tier-2 plugin runner against small shell scripts and an in-test HTTP server. No python or node.

mod common;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use common::{manifest, red_blue_image, Home};
use picgrep_core::{InferenceOutput, PluginSpec, PluginTransport, Role};
use picgrep_runners::{build_runner, DecodedImage, RunnerError};

const INIT: &str = r#"{"jsonrpc":"2.0","id":1,"result":{}}"#;
const ONE_OUTPUT: &str = r#"{"jsonrpc":"2.0","id":2,"result":{"outputs":[{"detections":[{"label":"widget","box":[0.1,0.2,0.5,0.6],"conf":0.93,"attrs":[]}],"scene_tags":[],"ocr_spans":[]}]}}"#;
const NO_OUTPUTS: &str = r#"{"jsonrpc":"2.0","id":2,"result":{"outputs":[]}}"#;

fn run(spec: PluginSpec, img: &DecodedImage) -> Result<Vec<InferenceOutput>, RunnerError> {
    let mut home = Home::new();
    let mut m = manifest("plugin/test", Role::Detector, [32, 32], &["widget"]);
    m.plugin = Some(spec);
    home.config.trust(&m).unwrap();
    build_runner(&m, &home.paths, &home.config)?.infer_batch(&[img], 0.4, &[])
}

fn image() -> DecodedImage {
    red_blue_image(32, 32)
}

#[test]
fn a_changed_command_needs_new_trust() {
    let mut home = Home::new();
    let mut m = manifest("plugin/test", Role::Detector, [32, 32], &["widget"]);
    m.plugin = Some(stdio(&[Step::ReadLine]));
    home.config.trust(&m).unwrap();
    m.plugin = Some(stdio(&[Step::Print("something else")]));
    let runner = build_runner(&m, &home.paths, &home.config).unwrap();
    let err = runner.infer_batch(&[&image()], 0.4, &[]).unwrap_err();
    assert!(matches!(err, RunnerError::UntrustedPlugin { .. }), "{err}");
    let text = err.to_string();
    assert!(text.contains("something else"), "{text}");
    assert!(text.contains("`picgrep trust test/pack`"), "{text}");
}

#[test]
fn a_plugin_that_cannot_be_reached_is_named_with_its_program_or_address() {
    let spec = |transport, command: &[&str], endpoint: &str| PluginSpec {
        transport,
        command: command.iter().map(|s| s.to_string()).collect(),
        endpoint: Some(endpoint.to_string()),
        env_type: None,
    };
    // Nothing listens on a port that was just given back.
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr();
    let address = format!("http://{}/infer", port.unwrap());
    let mut cases = vec![
        (
            spec(PluginTransport::Stdio, &["no-such-program", "x"], ""),
            "no-such-program",
        ),
        (spec(PluginTransport::Http, &[], &address), &address),
    ];
    if cfg!(unix) {
        let socket = "/no/such/plugin.sock";
        cases.push((spec(PluginTransport::UnixSocket, &[], socket), socket));
    }
    for (spec, target) in cases {
        let err = run(spec, &image()).unwrap_err().to_string();
        assert!(err.contains("`test/pack`") && err.contains(target), "{err}");
    }
}

// ---- stdio ----

/// One step of a mock plugin, written for both PowerShell and sh.
enum Step<'a> {
    ReadLine,
    Print(&'a str),
    WritePid(&'a Path),
    /// More than a pipe holds (64 KiB at most). Carriage returns are invisible in the test log.
    FloodStderr,
    Stderr(&'a str),
    Sleep,
}

fn stdio(steps: &[Step]) -> PluginSpec {
    let mut script = Vec::new();
    for step in steps {
        script.push(match (cfg!(windows), step) {
            (true, Step::ReadLine) => "$null=[Console]::In.ReadLine()".into(),
            (true, Step::Print(s)) => format!("[Console]::Out.WriteLine('{s}')"),
            (true, Step::WritePid(p)) => {
                format!("[IO.File]::WriteAllText('{}', \"$PID\")", p.display())
            }
            (true, Step::FloodStderr) => "[Console]::Error.Write(\"`r\" * 70000)".into(),
            (true, Step::Stderr(s)) => format!("[Console]::Error.WriteLine('{s}')"),
            (true, Step::Sleep) => "Start-Sleep 60".into(),
            (false, Step::ReadLine) => "read -r line".into(),
            (false, Step::Print(s)) => format!("printf '%s\\n' '{s}'"),
            (false, Step::WritePid(p)) => format!("printf '%s' $$ > '{}'", p.display()),
            (false, Step::FloodStderr) => {
                "head -c 70000 /dev/zero | tr '\\000' '\\r' >&2".to_string()
            }
            (false, Step::Stderr(s)) => format!("printf '%s\\n' '{s}' >&2"),
            (false, Step::Sleep) => "exec sleep 60".into(),
        });
    }
    let shell: &[&str] = if cfg!(windows) {
        &["powershell", "-NoProfile", "-Command"]
    } else {
        &["sh", "-c"]
    };
    let mut command: Vec<String> = shell.iter().map(|s| s.to_string()).collect();
    command.push(script.join("; "));
    PluginSpec {
        transport: PluginTransport::Stdio,
        command,
        endpoint: None,
        env_type: None,
    }
}

fn process_exists(pid: &str) -> bool {
    if cfg!(windows) {
        let filter = format!("PID eq {pid}");
        let out = Command::new("tasklist")
            .args(["/NH", "/FO", "CSV", "/FI", &filter])
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).contains(&format!("\"{pid}\""))
    } else {
        Command::new("sh")
            .args(["-c", &format!("kill -0 {pid} 2>/dev/null")])
            .status()
            .unwrap()
            .success()
    }
}

#[test]
fn stdio_plugin_may_fill_the_stderr_pipe() {
    let t0 = Instant::now();
    let out = run(
        stdio(&[
            Step::FloodStderr,
            Step::ReadLine,
            Step::Print(INIT),
            Step::ReadLine,
            Step::Print(ONE_OUTPUT),
        ]),
        &image(),
    )
    .unwrap();
    assert_eq!(out[0].detections[0].label, "widget");
    assert!(t0.elapsed() < Duration::from_secs(50));
}

#[test]
fn stdio_plugin_is_stopped_after_a_protocol_error() {
    let tmp = tempfile::tempdir().unwrap();
    let bad_init = tmp.path().join("bad_init");
    let bad_infer = tmp.path().join("bad_infer");
    let cases = [
        (
            &bad_init,
            stdio(&[
                Step::WritePid(&bad_init),
                Step::ReadLine,
                Step::Print("oops"),
                Step::Sleep,
            ]),
            "invalid initialize response",
        ),
        (
            &bad_infer,
            stdio(&[
                Step::WritePid(&bad_infer),
                Step::ReadLine,
                Step::Print(INIT),
                Step::ReadLine,
                Step::Print("oops"),
                Step::Sleep,
            ]),
            "invalid infer response",
        ),
    ];
    for (pid_file, spec, want) in cases {
        let err = run(spec, &image()).unwrap_err().to_string();
        assert!(err.contains(want) && err.contains("test/pack"), "{err}");
        let pid = std::fs::read_to_string(pid_file).unwrap();
        assert!(!process_exists(&pid), "{want}: process {pid} still runs");
    }
}

#[test]
fn stdio_plugin_that_ignores_shutdown_is_stopped() {
    let tmp = tempfile::tempdir().unwrap();
    let pid_file = tmp.path().join("pid");
    let t0 = Instant::now();
    let out = run(
        stdio(&[
            Step::WritePid(&pid_file),
            Step::ReadLine,
            Step::Print(INIT),
            Step::ReadLine,
            Step::Print(ONE_OUTPUT),
            Step::Sleep,
        ]),
        &image(),
    )
    .unwrap();
    assert_eq!(out.len(), 1);
    assert!(t0.elapsed() < Duration::from_secs(50));
    let pid = std::fs::read_to_string(&pid_file).unwrap();
    assert!(!process_exists(&pid));
}

#[test]
fn stdio_plugin_that_exits_without_answering_reports_its_stderr() {
    let err = run(stdio(&[Step::Stderr("No module named mock")]), &image())
        .unwrap_err()
        .to_string();
    assert!(err.contains("without answering `initialize`"), "{err}");
    assert!(err.contains("No module named mock"), "{err}");
}

#[test]
fn stdio_plugin_may_print_blank_lines() {
    let out = run(
        stdio(&[
            Step::Print(""),
            Step::ReadLine,
            Step::Print(INIT),
            Step::Print(""),
            Step::ReadLine,
            Step::Print(ONE_OUTPUT),
        ]),
        &image(),
    )
    .unwrap();
    assert_eq!(out[0].detections[0].label, "widget");
}

#[test]
fn stdio_plugin_with_too_few_outputs_is_an_error() {
    let err = run(
        stdio(&[
            Step::ReadLine,
            Step::Print(INIT),
            Step::ReadLine,
            Step::Print(NO_OUTPUTS),
        ]),
        &image(),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("0 outputs for 1 images"), "{err}");
}

// ---- HTTP ----

/// Answers one POST with `body` and hands back the JSON it received.
fn http_plugin(body: &'static str) -> (PluginSpec, JoinHandle<serde_json::Value>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}/infer", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream);
        let mut length = 0usize;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let line = line.trim().to_ascii_lowercase();
            if let Some(v) = line.strip_prefix("content-length:") {
                length = v.trim().parse().unwrap();
            }
            if line.is_empty() {
                break;
            }
        }
        let mut request = vec![0u8; length];
        reader.read_exact(&mut request).unwrap();
        write!(
            reader.get_mut(),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        serde_json::from_slice(&request).unwrap()
    });
    let spec = PluginSpec {
        transport: PluginTransport::Http,
        command: vec![],
        endpoint: Some(endpoint),
        env_type: None,
    };
    (spec, server)
}

#[test]
fn http_plugin_gets_absolute_paths() {
    let (spec, server) = http_plugin(ONE_OUTPUT);
    let mut img = image();
    // Tests run in the package folder, so this relative path exists.
    img.path = PathBuf::from("src/lib.rs");
    let out = run(spec, &img).unwrap();
    assert_eq!(out[0].detections[0].label, "widget");
    let request = server.join().unwrap();
    let sent = Path::new(request["params"]["images"][0]["path"].as_str().unwrap());
    assert!(sent.is_absolute(), "{}", sent.display());
    assert!(sent.is_file(), "{}", sent.display());
}

#[test]
fn http_plugin_with_too_few_outputs_is_an_error() {
    let (spec, server) = http_plugin(NO_OUTPUTS);
    let err = run(spec, &image()).unwrap_err();
    server.join().unwrap();
    assert!(matches!(err, RunnerError::PluginRpc(_)));
    assert!(err.to_string().contains("0 outputs for 1 images"), "{err}");
}

// ---- Unix socket ----

/// Runs one image against a Unix socket server that sends `reply` and closes the connection.
#[cfg(unix)]
fn run_unix_socket(reply: &'static str) -> RunnerError {
    use std::os::unix::net::UnixListener;
    let tmp = tempfile::tempdir().unwrap();
    let socket = tmp.path().join("plugin.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    let server = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        reader.get_mut().write_all(reply.as_bytes()).unwrap();
        line
    });
    let spec = PluginSpec {
        transport: PluginTransport::UnixSocket,
        command: vec![],
        endpoint: Some(socket.display().to_string()),
        env_type: None,
    };
    let err = run(spec, &image()).unwrap_err();
    assert!(server.join().unwrap().contains("\"method\":\"infer\""));
    err
}

#[cfg(unix)]
#[test]
fn unix_socket_plugin_with_too_few_outputs_is_an_error() {
    let err = run_unix_socket(NO_OUTPUTS).to_string();
    assert!(err.contains("0 outputs for 1 images"), "{err}");
}

#[cfg(unix)]
#[test]
fn unix_socket_plugin_that_closes_without_answering_is_named() {
    let err = run_unix_socket("").to_string();
    assert!(err.contains("closed the connection"), "{err}");
    assert!(err.contains("test/pack"), "{err}");
}
