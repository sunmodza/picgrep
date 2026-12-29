use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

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
        let (program, args) = self.spec.command.split_first().ok_or_else(|| {
            RunnerError::PluginRpc("stdio plugin command must not be empty".into())
        })?;

        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| RunnerError::PluginRpc("failed to open plugin stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| RunnerError::PluginRpc("failed to open plugin stdout".into()))?;
        let mut reader = BufReader::new(stdout);

        // 1. Handshake (`initialize`)
        let init_req = RpcRequest {
            jsonrpc: "2.0",
            id: 1,
            method: "initialize",
            params: serde_json::json!({ "protocol_version": "1.0" }),
        };
        writeln!(stdin, "{}", serde_json::to_string(&init_req)?)?;
        stdin.flush()?;
        let mut init_line = String::new();
        reader.read_line(&mut init_line)?;
        let init_resp: RpcResponse<serde_json::Value> = serde_json::from_str(init_line.trim())
            .map_err(|e| {
                RunnerError::PluginRpc(format!("invalid initialize response `{init_line}`: {e}"))
            })?;
        if let Some(err) = init_resp.error {
            let _ = child.kill();
            return Err(RunnerError::PluginRpc(format!(
                "plugin initialize error {}: {}",
                err.code, err.message
            )));
        }

        // 2. Batch inference (`infer`)
        let images = batch
            .iter()
            .map(|img| InferImageParam {
                path: img.path.to_string_lossy().into_owned(),
                conf_floor,
                prompts,
            })
            .collect();
        let infer_req = RpcRequest {
            jsonrpc: "2.0",
            id: 2,
            method: "infer",
            params: InferParams { images },
        };
        writeln!(stdin, "{}", serde_json::to_string(&infer_req)?)?;
        stdin.flush()?;

        let mut resp_line = String::new();
        reader.read_line(&mut resp_line)?;
        let resp: RpcResponse<InferResult> = serde_json::from_str(resp_line.trim())
            .map_err(|e| RunnerError::PluginRpc(format!("invalid infer response: {e}")))?;

        // 3. Shutdown gracefully
        let shutdown_req = RpcRequest {
            jsonrpc: "2.0",
            id: 3,
            method: "shutdown",
            params: serde_json::json!({}),
        };
        let _ = writeln!(stdin, "{}", serde_json::to_string(&shutdown_req)?);
        let _ = stdin.flush();
        drop(stdin);
        let _ = child.wait();

        if let Some(err) = resp.error {
            return Err(RunnerError::PluginRpc(format!(
                "plugin infer error {}: {}",
                err.code, err.message
            )));
        }
        let result = resp.result.ok_or_else(|| {
            RunnerError::PluginRpc("plugin returned neither result nor error".into())
        })?;
        if result.outputs.len() != batch.len() {
            return Err(RunnerError::PluginRpc(format!(
                "plugin returned {} outputs for {} images",
                result.outputs.len(),
                batch.len()
            )));
        }
        Ok(result.outputs)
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
        let images = batch
            .iter()
            .map(|img| InferImageParam {
                path: img.path.to_string_lossy().into_owned(),
                conf_floor,
                prompts,
            })
            .collect();
        let req = RpcRequest {
            jsonrpc: "2.0",
            id: 1,
            method: "infer",
            params: InferParams { images },
        };
        let resp = ureq::post(endpoint)
            .send_json(serde_json::to_value(&req)?)
            .map_err(|e| RunnerError::PluginRpc(format!("HTTP plugin call failed: {e}")))?;
        let body: RpcResponse<InferResult> = resp
            .into_json()
            .map_err(|e| RunnerError::PluginRpc(format!("HTTP plugin JSON decode failed: {e}")))?;
        if let Some(err) = body.error {
            return Err(RunnerError::PluginRpc(format!(
                "plugin error {}: {}",
                err.code, err.message
            )));
        }
        let result = body
            .result
            .ok_or_else(|| RunnerError::PluginRpc("missing result in HTTP RPC response".into()))?;
        Ok(result.outputs)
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
        let images = batch
            .iter()
            .map(|img| InferImageParam {
                path: img.path.to_string_lossy().into_owned(),
                conf_floor,
                prompts,
            })
            .collect();
        let req = RpcRequest {
            jsonrpc: "2.0",
            id: 1,
            method: "infer",
            params: InferParams { images },
        };
        writeln!(stream, "{}", serde_json::to_string(&req)?)?;
        stream.flush()?;
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let body: RpcResponse<InferResult> = serde_json::from_str(line.trim())?;
        if let Some(err) = body.error {
            return Err(RunnerError::PluginRpc(format!(
                "plugin error {}: {}",
                err.code, err.message
            )));
        }
        let result = body
            .result
            .ok_or_else(|| RunnerError::PluginRpc("missing result in Unix socket RPC".into()))?;
        Ok(result.outputs)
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
        match self.spec.transport {
            PluginTransport::Stdio => self.infer_via_stdio(batch, conf_floor, prompts),
            PluginTransport::Http => self.infer_via_http(batch, conf_floor, prompts),
            PluginTransport::UnixSocket => self.infer_via_unix_socket(batch, conf_floor, prompts),
        }
    }
}
