use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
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
    fn into_outputs(self) -> Result<Vec<InferenceOutput>, RunnerError> {
        if let Some(err) = self.error {
            return Err(RunnerError::PluginRpc(format!(
                "plugin infer error {}: {}",
                err.code, err.message
            )));
        }
        let result = self.result.ok_or_else(|| {
            RunnerError::PluginRpc("plugin returned neither result nor error".into())
        })?;
        Ok(result.outputs)
    }
}

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Long on purpose: a local vision-language model can need minutes for one answer.
const READ_TIMEOUT: Duration = Duration::from_secs(600);
const SHUTDOWN_GRACE: Duration = Duration::from_secs(3);
const STDERR_TAIL_BYTES: usize = 2048;

/// Tier-2 Isolated External Plugin Runner (JSON-RPC 2.0 over stdio / Unix socket / local HTTP).
pub struct PluginRunner {
    manifest: Manifest,
    spec: PluginSpec,
    trusted: bool,
}

impl PluginRunner {
    pub fn new(manifest: Manifest, config: &PicgrepConfig) -> Result<Self, RunnerError> {
        let spec = manifest.plugin.clone().ok_or_else(|| {
            RunnerError::PluginRpc(format!(
                "package `{}` is missing `plugin` specification",
                manifest.id
            ))
        })?;
        let trusted = config.is_plugin_trusted(&manifest.id, &manifest.version);
        Ok(Self {
            manifest,
            spec,
            trusted,
        })
    }

    fn ensure_trusted(&self) -> Result<(), RunnerError> {
        if !self.trusted {
            let detail = match self.spec.transport {
                PluginTransport::Stdio => format!("command: {:?}", self.spec.command),
                PluginTransport::UnixSocket | PluginTransport::Http => {
                    format!("endpoint: {:?}", self.spec.endpoint)
                }
            };
            return Err(RunnerError::UntrustedPlugin {
                package_id: self.manifest.id.clone(),
                version: self.manifest.version.clone(),
                detail,
            });
        }
        Ok(())
    }

    fn infer_via_stdio(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        let mut plugin = PluginProcess::spawn(&self.manifest.id, &self.spec.command)?;

        // 1. Handshake (`initialize`)
        let init_line = plugin.call(&RpcRequest {
            jsonrpc: "2.0",
            id: 1,
            method: "initialize",
            params: serde_json::json!({ "protocol_version": "1.0" }),
        })?;
        let init_resp: RpcResponse<serde_json::Value> = serde_json::from_str(init_line.trim())
            .map_err(|e| {
                RunnerError::PluginRpc(format!(
                    "invalid initialize response `{}`: {e}",
                    init_line.trim()
                ))
            })?;
        if let Some(err) = init_resp.error {
            return Err(RunnerError::PluginRpc(format!(
                "plugin initialize error {}: {}",
                err.code, err.message
            )));
        }

        // 2. Batch inference (`infer`)
        let resp_line = plugin.call(&infer_request(2, batch, conf_floor, prompts))?;
        let resp: RpcResponse<InferResult> = serde_json::from_str(resp_line.trim())
            .map_err(|e| RunnerError::PluginRpc(format!("invalid infer response: {e}")))?;

        // 3. Shutdown gracefully
        plugin.shutdown();
        resp.into_outputs()
    }

    fn infer_via_http(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        let endpoint =
            self.spec.endpoint.as_deref().ok_or_else(|| {
                RunnerError::PluginRpc("HTTP plugin must specify `endpoint`".into())
            })?;
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(CONNECT_TIMEOUT)
            .timeout_read(READ_TIMEOUT)
            .build();
        let resp = agent
            .post(endpoint)
            .send_json(serde_json::to_value(infer_request(
                1, batch, conf_floor, prompts,
            ))?)
            .map_err(|e| RunnerError::PluginRpc(format!("HTTP plugin call failed: {e}")))?;
        let body: RpcResponse<InferResult> = resp
            .into_json()
            .map_err(|e| RunnerError::PluginRpc(format!("HTTP plugin JSON decode failed: {e}")))?;
        body.into_outputs()
    }

    #[cfg(unix)]
    fn infer_via_unix_socket(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        use std::os::unix::net::UnixStream;
        let endpoint = self.spec.endpoint.as_deref().ok_or_else(|| {
            RunnerError::PluginRpc("Unix socket plugin must specify `endpoint`".into())
        })?;
        let mut stream = UnixStream::connect(endpoint)?;
        stream.set_read_timeout(Some(READ_TIMEOUT))?;
        let req = infer_request(1, batch, conf_floor, prompts);
        writeln!(stream, "{}", serde_json::to_string(&req)?)?;
        stream.flush()?;
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let body: RpcResponse<InferResult> = serde_json::from_str(line.trim())
            .map_err(|e| RunnerError::PluginRpc(format!("invalid infer response: {e}")))?;
        body.into_outputs()
    }

    #[cfg(not(unix))]
    fn infer_via_unix_socket(
        &self,
        _batch: &[&DecodedImage],
        _conf_floor: f32,
        _prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        Err(RunnerError::PluginRpc(
            "Unix domain sockets are not supported on this OS; use `stdio` or `http` transport"
                .into(),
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
            return Err(RunnerError::PluginRpc(format!(
                "plugin `{}` returned {} outputs for {} images",
                self.manifest.id,
                outputs.len(),
                batch.len()
            )));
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
        let (program, args) = command.split_first().ok_or_else(|| {
            RunnerError::PluginRpc("stdio plugin command must not be empty".into())
        })?;
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let (Some(stdin), Some(stdout), Some(stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(RunnerError::PluginRpc("failed to open plugin pipes".into()));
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
        let mut reply = String::new();
        // A plugin that has already exited breaks the pipe; its exit status explains more than that.
        if sent.is_ok() {
            self.stdout.read_line(&mut reply)?;
        }
        if reply.trim().is_empty() {
            return Err(self.no_answer_error(req.method, sent.err()));
        }
        Ok(reply)
    }

    fn no_answer_error(&mut self, method: &str, send_error: Option<io::Error>) -> RunnerError {
        self.stdin = None;
        let what = match self.wait_bounded(Duration::from_secs(1)) {
            Some(status) => format!("process exited ({status}) without answering `{method}`"),
            None => format!("process closed its output without answering `{method}`"),
        };
        let mut msg = format!("plugin `{}` {what}", self.package_id);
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
        RunnerError::PluginRpc(msg)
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

/// Passes the plugin's stderr on to ours and remembers the end of it for error messages.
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
        let _ = io::stderr().write_all(&buf[..n]);
        if let Ok(mut tail) = tail.lock() {
            tail.extend_from_slice(&buf[..n]);
            let excess = tail.len().saturating_sub(STDERR_TAIL_BYTES);
            tail.drain(..excess);
        }
    }
}
