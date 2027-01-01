use std::fmt::Display;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use picgrep_core::{InferenceOutput, Manifest, PicgrepConfig, PluginSpec, PluginTransport};
use serde::{Deserialize, Serialize};

use crate::decode::DecodedImage;
use crate::error::RunnerError;
use crate::Runner;

#[derive(Debug, Serialize)]
struct RpcRequest<P> {
    jsonrpc: &'static str,
    id: u64,
    method: &'static str,
    params: P,
}

#[derive(Debug, Deserialize)]
struct RpcResponse<R> {
    #[allow(dead_code)]
    jsonrpc: Option<String>,
    #[allow(dead_code)]
    id: Option<u64>,
    result: Option<R>,
    error: Option<RpcErrorObj>,
}

#[derive(Debug, Deserialize)]
struct RpcErrorObj {
    code: i64,
    message: String,
}

#[derive(Debug, Serialize)]
struct InferParams<'a> {
    images: Vec<InferImageParam<'a>>,
}

#[derive(Debug, Serialize)]
struct InferImageParam<'a> {
    path: String,
    conf_floor: f32,
    prompts: &'a [String],
}

#[derive(Debug, Deserialize)]
struct InferResult {
    outputs: Vec<InferenceOutput>,
}

impl RpcResponse<InferResult> {
    fn into_outputs(self, package_id: &str) -> Result<Vec<InferenceOutput>, RunnerError> {
        if let Some(err) = self.error {
            let problem = format!("infer error {}: {}", err.code, err.message);
            return Err(plugin_error(package_id, problem));
        }
        let result = self
            .result
            .ok_or_else(|| plugin_error(package_id, "returned neither result nor error"))?;
        Ok(result.outputs)
    }
}

/// With several plugins installed, only the package name tells which one to repair.
fn plugin_error(package_id: &str, problem: impl Display) -> RunnerError {
    RunnerError::PluginRpc(format!("plugin `{package_id}`: {problem}"))
}

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Long on purpose: a local vision-language model can need minutes for one answer.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(600);
/// Only ends the threads of requests that were given up; [`ANSWER_TIMEOUT`] comes long before.
const SOCKET_TIMEOUT: Duration = Duration::from_secs(24 * 3600);
const SHUTDOWN_GRACE: Duration = Duration::from_secs(3);
const STDERR_TAIL_BYTES: usize = 2048;

static SHOW_STDERR: AtomicBool = AtomicBool::new(true);

/// Turns the live output of plugin stderr on (the default) or off for the whole process. A full-screen
/// program has to turn it off, because the text would land on its display. Error messages quote the
/// end of stderr either way.
pub fn show_plugin_stderr(show: bool) {
    SHOW_STDERR.store(show, Ordering::Relaxed);
}

/// Tier-2 Isolated External Plugin Runner (JSON-RPC 2.0 over stdio / Unix socket / local HTTP).
pub struct PluginRunner {
    manifest: Manifest,
    spec: PluginSpec,
    trusted: bool,
    answer_timeout: Duration,
    /// When the plugin server last answered any request.
    last_answer: Mutex<Option<Instant>>,
}

impl PluginRunner {
    pub fn new(manifest: Manifest, config: &PicgrepConfig) -> Result<Self, RunnerError> {
        let spec = manifest.plugin.clone().ok_or_else(|| {
            RunnerError::PluginRpc(format!(
                "package `{}` is missing `plugin` specification",
                manifest.id
            ))
        })?;
        let trusted = config.is_trusted(&manifest);
        Ok(Self {
            manifest,
            spec,
            trusted,
            answer_timeout: ANSWER_TIMEOUT,
            last_answer: Mutex::new(None),
        })
    }

    fn ensure_trusted(&self) -> Result<(), RunnerError> {
        if !self.trusted {
            return Err(RunnerError::UntrustedPlugin {
                package_id: self.manifest.id.clone(),
                version: self.manifest.version.clone(),
                detail: self.spec.target(),
            });
        }
        Ok(())
    }

    fn endpoint(&self) -> Result<&str, RunnerError> {
        let endpoint = self.spec.endpoint.as_deref();
        endpoint.ok_or_else(|| plugin_error(&self.manifest.id, "its manifest has no `endpoint`"))
    }

    fn infer_via_stdio(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        let id = self.manifest.id.as_str();
        let mut plugin = PluginProcess::spawn(id, &self.spec.command)?;

        // 1. Handshake (`initialize`)
        let init_line = plugin.call(&RpcRequest {
            jsonrpc: "2.0",
            id: 1,
            method: "initialize",
            params: serde_json::json!({ "protocol_version": "1.0" }),
        })?;
        let init_resp: RpcResponse<serde_json::Value> = serde_json::from_str(init_line.trim())
            .map_err(|e| {
                let line = init_line.trim();
                plugin_error(id, format!("invalid initialize response `{line}`: {e}"))
            })?;
        if let Some(err) = init_resp.error {
            let problem = format!("initialize error {}: {}", err.code, err.message);
            return Err(plugin_error(id, problem));
        }

        // 2. Batch inference (`infer`)
        let resp_line = plugin.call(&infer_request(2, batch, conf_floor, prompts))?;
        let resp: RpcResponse<InferResult> = serde_json::from_str(resp_line.trim())
            .map_err(|e| plugin_error(id, format!("invalid infer response: {e}")))?;

        // 3. Shutdown gracefully
        plugin.shutdown();
        resp.into_outputs(id)
    }

    fn infer_via_http(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        let endpoint = self.endpoint()?;
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(CONNECT_TIMEOUT)
            .timeout_read(SOCKET_TIMEOUT)
            .build();
        let post = agent.post(endpoint);
        let req = serde_json::to_value(infer_request(1, batch, conf_floor, prompts))?;
        let id = self.manifest.id.clone();
        self.ask_server(move || {
            post.send_json(req)
                .map_err(|e| plugin_error(&id, format!("HTTP call failed: {e}")))?
                .into_json()
                .map_err(|e| plugin_error(&id, format!("invalid infer response: {e}")))
        })
    }

    /// Runs one request to a plugin server and waits for the answer. There is one open request per
    /// CPU thread and many servers work on one at a time, so the time limit starts again whenever the
    /// server answers any of them. Otherwise it would also count the time spent in the server's queue.
    fn ask_server(
        &self,
        ask: impl FnOnce() -> Result<RpcResponse<InferResult>, RunnerError> + Send + 'static,
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        let started = Instant::now();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(ask());
        });
        loop {
            let last_answer = self.last_answer.lock().ok().and_then(|t| *t);
            let active = last_answer.map_or(started, |t| t.max(started));
            let left = (active + self.answer_timeout).saturating_duration_since(Instant::now());
            match rx.recv_timeout(left) {
                Ok(answer) => {
                    let answer = answer?;
                    if let Ok(mut t) = self.last_answer.lock() {
                        *t = Some(Instant::now());
                    }
                    return answer.into_outputs(&self.manifest.id);
                }
                Err(RecvTimeoutError::Timeout) if !left.is_zero() => {}
                Err(RecvTimeoutError::Timeout) => {
                    let endpoint = self.spec.endpoint.as_deref().unwrap_or("");
                    let problem =
                        format!("{endpoint:?} sent no answer for {:?}", self.answer_timeout);
                    return Err(plugin_error(&self.manifest.id, problem));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(plugin_error(&self.manifest.id, "the request failed"));
                }
            }
        }
    }

    #[cfg(unix)]
    fn infer_via_unix_socket(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        use std::os::unix::net::UnixStream;
        let endpoint = self.endpoint()?;
        let id = self.manifest.id.clone();
        let mut stream = UnixStream::connect(endpoint)
            .map_err(|e| plugin_error(&id, format!("cannot connect to {endpoint:?}: {e}")))?;
        stream.set_read_timeout(Some(SOCKET_TIMEOUT))?;
        let req = serde_json::to_string(&infer_request(1, batch, conf_floor, prompts))?;
        self.ask_server(move || {
            writeln!(stream, "{req}")
                .and_then(|()| stream.flush())
                .map_err(|e| plugin_error(&id, format!("cannot send the request: {e}")))?;
            let line = read_answer(&mut BufReader::new(stream))
                .map_err(|e| plugin_error(&id, format!("cannot read the answer: {e}")))?
                .ok_or_else(|| {
                    plugin_error(&id, "closed the connection without answering `infer`")
                })?;
            serde_json::from_str(line.trim())
                .map_err(|e| plugin_error(&id, format!("invalid infer response: {e}")))
        })
    }

    #[cfg(not(unix))]
    fn infer_via_unix_socket(
        &self,
        _batch: &[&DecodedImage],
        _conf_floor: f32,
        _prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        Err(plugin_error(
            &self.manifest.id,
            "Unix domain sockets are not supported on this OS; use `stdio` or `http` transport",
        ))
    }
}

impl Runner for PluginRunner {
    fn package_id(&self) -> &str {
        &self.manifest.id
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        self.ensure_trusted()?;
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let outputs = match self.spec.transport {
            PluginTransport::Stdio => self.infer_via_stdio(batch, conf_floor, prompts),
            PluginTransport::Http => self.infer_via_http(batch, conf_floor, prompts),
            PluginTransport::UnixSocket => self.infer_via_unix_socket(batch, conf_floor, prompts),
        }?;
        // A missing output must not look like "nothing found", whatever the transport.
        if outputs.len() != batch.len() {
            let problem = format!(
                "returned {} outputs for {} images",
                outputs.len(),
                batch.len()
            );
            return Err(plugin_error(&self.manifest.id, problem));
        }
        Ok(outputs)
    }
}

/// Builds the `infer` request shared by all three transports.
fn infer_request<'a>(
    id: u64,
    batch: &[&DecodedImage],
    conf_floor: f32,
    prompts: &'a [String],
) -> RpcRequest<InferParams<'a>> {
    let images = batch
        .iter()
        .map(|img| InferImageParam {
            path: absolute_path_string(&img.path),
            conf_floor,
            prompts,
        })
        .collect();
    RpcRequest {
        jsonrpc: "2.0",
        id,
        method: "infer",
        params: InferParams { images },
    }
}

/// The protocol promises absolute paths, because a plugin server has its own working directory.
/// Not `canonicalize`: on Windows that gives `\\?\` paths that many programs cannot open.
fn absolute_path_string(path: &Path) -> String {
    std::path::absolute(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

/// Reads the next line that is not blank. `None` means that the other side closed the stream.
fn read_answer(reader: &mut impl BufRead) -> io::Result<Option<String>> {
    let mut line = String::new();
    while reader.read_line(&mut line)? > 0 {
        if !line.trim().is_empty() {
            return Ok(Some(line));
        }
        line.clear();
    }
    Ok(None)
}

/// A running stdio plugin. Dropping it ends the process, so no error path leaves one behind.
struct PluginProcess {
    package_id: String,
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    stderr_tail: Arc<Mutex<Vec<u8>>>,
    stderr_thread: Option<JoinHandle<()>>,
}

impl PluginProcess {
    fn spawn(package_id: &str, command: &[String]) -> Result<Self, RunnerError> {
        let (program, args) = command
            .split_first()
            .ok_or_else(|| plugin_error(package_id, "its manifest has no `command`"))?;
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| plugin_error(package_id, format!("cannot start `{program}`: {e}")))?;
        let (Some(stdin), Some(stdout), Some(stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(plugin_error(package_id, "cannot open its pipes"));
        };
        let stderr_tail = Arc::new(Mutex::new(Vec::new()));
        let tail = Arc::clone(&stderr_tail);
        let stderr_thread = thread::spawn(move || forward_stderr(stderr, &tail));
        Ok(Self {
            package_id: package_id.to_string(),
            child,
            stdin: Some(stdin),
            stdout: BufReader::new(stdout),
            stderr_tail,
            stderr_thread: Some(stderr_thread),
        })
    }

    /// Sends one request line and returns the response line.
    fn call<P: Serialize>(&mut self, req: &RpcRequest<P>) -> Result<String, RunnerError> {
        let line = serde_json::to_string(req)?;
        let sent = match self.stdin.as_mut() {
            Some(stdin) => writeln!(stdin, "{line}").and_then(|()| stdin.flush()),
            None => Err(io::ErrorKind::BrokenPipe.into()),
        };
        // A plugin that has already exited breaks the pipe; its exit status explains more than that.
        let reply = match sent {
            Ok(()) => read_answer(&mut self.stdout)
                .map_err(|e| {
                    plugin_error(&self.package_id, format!("cannot read the answer: {e}"))
                })?
                .ok_or(None),
            Err(e) => Err(Some(e)),
        };
        reply.map_err(|send_error| self.no_answer_error(req.method, send_error))
    }

    fn no_answer_error(&mut self, method: &str, send_error: Option<io::Error>) -> RunnerError {
        self.stdin = None;
        let what = match self.wait_bounded(Duration::from_secs(1)) {
            Some(status) => format!("process exited ({status}) without answering `{method}`"),
            None => format!("process closed its output without answering `{method}`"),
        };
        let mut msg = what;
        if let Some(e) = send_error {
            msg.push_str(&format!(" ({e})"));
        }
        // The process is gone, so the reader thread is about to see the end of stderr. Do not join
        // it: a grandchild may still hold the pipe open.
        if let Some(handle) = &self.stderr_thread {
            let deadline = Instant::now() + Duration::from_millis(500);
            while !handle.is_finished() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(5));
            }
        }
        if let Ok(tail) = self.stderr_tail.lock() {
            let text = String::from_utf8_lossy(&tail);
            if !text.trim().is_empty() {
                msg.push_str("; stderr: ");
                msg.push_str(text.trim());
            }
        }
        plugin_error(&self.package_id, msg)
    }

    /// Asks the plugin to end and gives it a few seconds; `Drop` stops one that ignores this.
    fn shutdown(mut self) {
        let req = RpcRequest {
            jsonrpc: "2.0",
            id: 3,
            method: "shutdown",
            params: serde_json::json!({}),
        };
        if let (Some(mut stdin), Ok(line)) = (self.stdin.take(), serde_json::to_string(&req)) {
            let _ = writeln!(stdin, "{line}");
            let _ = stdin.flush();
        }
        let _ = self.wait_bounded(SHUTDOWN_GRACE);
    }

    fn wait_bounded(&mut self, limit: Duration) -> Option<ExitStatus> {
        let deadline = Instant::now() + limit;
        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => return Some(status),
                Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(5)),
                _ => return None,
            }
        }
    }
}

impl Drop for PluginProcess {
    fn drop(&mut self) {
        // Close stdin first: `kill` does not reach a program started through a launcher such as
        // `uv run`, but the end of its input does.
        self.stdin = None;
        if !matches!(self.child.try_wait(), Ok(Some(_))) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// Passes the plugin's stderr on to ours (see [`show_plugin_stderr`]) and remembers the end of it for error messages.
/// It has to be read all the time: a full pipe would block the plugin.
fn forward_stderr(mut src: impl Read, tail: &Mutex<Vec<u8>>) {
    let mut buf = [0u8; 4096];
    loop {
        let n = match src.read(&mut buf) {
            Ok(0) => return,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return,
        };
        if SHOW_STDERR.load(Ordering::Relaxed) {
            let _ = io::stderr().write_all(&buf[..n]);
        }
        if let Ok(mut tail) = tail.lock() {
            tail.extend_from_slice(&buf[..n]);
            let excess = tail.len().saturating_sub(STDERR_TAIL_BYTES);
            tail.drain(..excess);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;

    use super::*;

    const ANSWER: &str =
        r#"{"result":{"outputs":[{"detections":[],"scene_tags":[],"ocr_spans":[]}]}}"#;

    /// Takes `requests` connections at once, but answers them one after the other.
    /// Without `delay` it never answers.
    fn slow_server(requests: usize, delay: Option<Duration>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}/", listener.local_addr().unwrap());
        thread::spawn(move || {
            let open: Vec<_> = (0..requests)
                .map(|_| listener.accept().unwrap().0)
                .collect();
            let Some(delay) = delay else {
                thread::sleep(Duration::from_secs(60));
                return;
            };
            for stream in open {
                let mut reader = BufReader::new(stream);
                let mut length = 0;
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
                reader.read_exact(&mut vec![0; length]).unwrap();
                thread::sleep(delay);
                write!(
                    reader.get_mut(),
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{ANSWER}",
                    ANSWER.len()
                )
                .unwrap();
            }
        });
        endpoint
    }

    fn http_runner(endpoint: &str, answer_timeout: Duration) -> PluginRunner {
        let manifest = Manifest::from_yaml(&format!(
            "id: test/slow\nversion: 1.0.0\nlicense: MIT\ndescription: test\nrole: detector\ncost: high\nrunner: plugin/http\nclasses: [widget]\nplugin:\n  transport: http\n  endpoint: {endpoint}\n"
        ))
        .unwrap();
        PluginRunner {
            spec: manifest.plugin.clone().unwrap(),
            manifest,
            trusted: true,
            answer_timeout,
            last_answer: Mutex::new(None),
        }
    }

    fn image() -> DecodedImage {
        DecodedImage {
            path: "a.png".into(),
            width: 1,
            height: 1,
            rgb: vec![0; 3],
        }
    }

    #[test]
    fn time_in_the_queue_of_a_busy_server_does_not_count_as_silence() {
        // The last answer comes after 4 s, later than the limit of 2.5 s for a silent server.
        let endpoint = slow_server(5, Some(Duration::from_millis(800)));
        let runner = http_runner(&endpoint, Duration::from_millis(2500));
        thread::scope(|s| {
            let calls: Vec<_> = (0..5)
                .map(|_| s.spawn(|| runner.infer_batch(&[&image()], 0.1, &[])))
                .collect();
            for call in calls {
                assert_eq!(call.join().unwrap().unwrap().len(), 1);
            }
        });
    }

    #[test]
    fn a_silent_server_is_an_error_that_names_the_plugin() {
        let runner = http_runner(&slow_server(1, None), Duration::from_millis(300));
        let err = runner
            .infer_batch(&[&image()], 0.1, &[])
            .unwrap_err()
            .to_string();
        assert!(err.contains("test/slow") && err.contains("300ms"), "{err}");
    }

    #[test]
    fn blank_lines_are_not_the_end_of_the_output() {
        let mut src = "\n  \r\nanswer\n\n".as_bytes();
        assert_eq!(read_answer(&mut src).unwrap().as_deref(), Some("answer\n"));
        assert_eq!(read_answer(&mut src).unwrap(), None);
    }

    #[test]
    fn hidden_stderr_is_still_kept_for_error_messages() {
        show_plugin_stderr(false);
        let tail = Mutex::new(Vec::new());
        forward_stderr("No module named mock".as_bytes(), &tail);
        show_plugin_stderr(true);
        assert_eq!(*tail.lock().unwrap(), b"No module named mock");
    }
}
