//! Model Context Protocol (MCP) JSON-RPC 2.0 stdio server (`picgrep mcp`, FR-5.5).

use std::io::{self, BufRead, BufReader, Write};
use std::path::PathBuf;
use std::sync::Arc;

use picgrep_cache::CacheStore;
use picgrep_core::{PicgrepConfig, PicgrepPaths};
use picgrep_engine::{
    advise_query, generate_contact_sheet, ContactSheetOptions, MatchRecord, SearchEngine,
    SearchInput, SearchOptions,
};
use picgrep_registry::PackageManager;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Standard MCP tool names exposed by `picgrep mcp`.
pub const MCP_TOOLS: &[&str] = &[
    "picgrep_search",
    "picgrep_models",
    "picgrep_vocab",
    "picgrep_plan",
    "picgrep_explain",
    "picgrep_contact_sheet",
];

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[allow(dead_code)]
    jsonrpc: Option<String>,
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i64,
    message: String,
}

/// Starts the MCP JSON-RPC 2.0 server on process `stdin`/`stdout`.
pub fn run_stdio_server(paths: PicgrepPaths) -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    serve_io(reader, &mut writer, paths).map_err(|e| e.to_string())
}

/// Runs the MCP JSON-RPC 2.0 loop over arbitrary `BufRead` and `Write` streams (testable in-process).
pub fn serve_io<R: BufRead, W: Write>(
    mut reader: R,
    writer: &mut W,
    paths: PicgrepPaths,
) -> io::Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(err) => {
                let resp = JsonRpcResponse {
                    jsonrpc: "2.0",
                    id: Value::Null,
                    result: None,
                    error: Some(JsonRpcError {
                        code: -32700,
                        message: format!("parse error: {err}"),
                    }),
                };
                writeln!(
                    writer,
                    "{}",
                    serde_json::to_string(&resp).unwrap_or_default()
                )?;
                writer.flush()?;
                continue;
            }
        };

        // Notifications omit `id` and expect no response.
        let Some(id) = req.id else {
            continue;
        };

        let response = handle_request(id, &req.method, &req.params, &paths);
        writeln!(
            writer,
            "{}",
            serde_json::to_string(&response).unwrap_or_default()
        )?;
        writer.flush()?;
    }
    Ok(())
}

fn handle_request(
    id: Value,
    method: &str,
    params: &Value,
    paths: &PicgrepPaths,
) -> JsonRpcResponse {
    match method {
        "initialize" => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "picgrep",
                    "version": env!("CARGO_PKG_VERSION")
                }
            })),
            error: None,
        },
        "ping" => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({})),
            error: None,
        },
        "tools/list" => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({ "tools": tool_definitions() })),
            error: None,
        },
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let tool_result = dispatch_tool(name, &args, paths);
            JsonRpcResponse {
                jsonrpc: "2.0",
                id,
                result: Some(tool_result),
                error: None,
            }
        }
        other => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(JsonRpcError {
                code: -32601,
                message: format!("method not found: `{other}`"),
            }),
        },
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "picgrep_search",
            "description": "Search and filter local images using deterministic picgrep Scene Query DSL (quantifiers, negation, spatial relations, anchors, OCR, attributes). Returns structured JSON matches and optional contact sheet.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Scene query DSL expression (e.g. `cat{2} on sofa -dog` or `-blur red`)" },
                    "paths": { "type": "array", "items": { "type": "string" }, "description": "Files or directories to scan" },
                    "recursive": { "type": "boolean", "default": true },
                    "limit": { "type": "integer", "minimum": 1 },
                    "invert_match": { "type": "boolean", "default": false },
                    "no_cache": { "type": "boolean", "default": false },
                    "contact_sheet": { "type": "string", "description": "Optional output image path to render matched contact sheet" }
                },
                "required": ["query", "paths"]
            }
        },
        {
            "name": "picgrep_models",
            "description": "List installed picgrep model packages with versions, roles, compute costs, and licenses.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "picgrep_vocab",
            "description": "List queryable vocabulary terms, provider packages, aliases, and collisions derived from installed model manifests.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "picgrep_plan",
            "description": "Analyze any picgrep query against installed AND registry packs to report which packs are ready, which packs to install (`picgrep install ...`), and which uncovered semantic terms require a VLM/vLLM handoff with a deterministic pre-filter query.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Scene query DSL expression to plan" },
                    "commercial_only": { "type": "boolean", "default": false }
                },
                "required": ["query"]
            }
        },
        {
            "name": "picgrep_explain",
            "description": "Validate a picgrep scene query statically against installed models and return its cost-ordered Dry-Run execution plan.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Scene query DSL expression to validate and plan" }
                },
                "required": ["query"]
            }
        },
        {
            "name": "picgrep_contact_sheet",
            "description": "Run a picgrep query and generate a single labeled contact sheet image grid (with bounding boxes & filenames) suitable for VLM inspection.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "paths": { "type": "array", "items": { "type": "string" } },
                    "output_path": { "type": "string", "description": "Destination image path (e.g. out.jpg)" },
                    "recursive": { "type": "boolean", "default": true },
                    "limit": { "type": "integer", "minimum": 1 },
                    "tile_width": { "type": "integer", "default": 320 },
                    "tile_height": { "type": "integer", "default": 240 },
                    "columns": { "type": "integer", "minimum": 1 },
                    "draw_boxes": { "type": "boolean", "default": true },
                    "draw_labels": { "type": "boolean", "default": true }
                },
                "required": ["query", "paths", "output_path"]
            }
        }
    ])
}

fn dispatch_tool(name: &str, args: &Value, paths: &PicgrepPaths) -> Value {
    match name {
        "picgrep_models" => tool_models(paths),
        "picgrep_vocab" => tool_vocab(paths),
        "picgrep_plan" => tool_plan(args, paths),
        "picgrep_explain" => tool_explain(args, paths),
        "picgrep_search" => tool_search(args, paths),
        "picgrep_contact_sheet" => tool_contact_sheet(args, paths),
        other => tool_err(format!("unknown tool `{other}`")),
    }
}

fn tool_ok(payload: Value) -> Value {
    json!({
        "content": [{
            "type": "text",
            "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
        }],
        "isError": false
    })
}

fn tool_err(message: String) -> Value {
    json!({
        "content": [{
            "type": "text",
            "text": message
        }],
        "isError": true
    })
}

fn load_pm_and_engine(
    paths: &PicgrepPaths,
    no_cache: bool,
) -> Result<(PackageManager, SearchEngine), String> {
    let pm = PackageManager::new(paths.clone()).map_err(|e| e.to_string())?;
    if pm.list_installed().map(|m| m.is_empty()).unwrap_or(false) {
        let _ = pm.ensure_builtins_installed();
    }
    let manifests = pm.list_installed().map_err(|e| e.to_string())?;
    let config = PicgrepConfig::load(&paths.config_file()).map_err(|e| e.to_string())?;
    let cache = if no_cache {
        CacheStore::open_in_memory()
    } else {
        CacheStore::open(&paths.cache_db())
    }
    .map_err(|e| e.to_string())?;
    let engine = SearchEngine::from_installed(manifests, paths, &config, Arc::new(cache))
        .map_err(|e| e.to_string())?;
    Ok((pm, engine))
}

fn tool_models(paths: &PicgrepPaths) -> Value {
    let pm = match PackageManager::new(paths.clone()) {
        Ok(pm) => pm,
        Err(e) => return tool_err(e.to_string()),
    };
    if pm.list_installed().map(|m| m.is_empty()).unwrap_or(false) {
        let _ = pm.ensure_builtins_installed();
    }
    match pm.list_installed() {
        Ok(models) => tool_ok(json!({ "models": models })),
        Err(e) => tool_err(e.to_string()),
    }
}

fn tool_vocab(paths: &PicgrepPaths) -> Value {
    let pm = match PackageManager::new(paths.clone()) {
        Ok(pm) => pm,
        Err(e) => return tool_err(e.to_string()),
    };
    if pm.list_installed().map(|m| m.is_empty()).unwrap_or(false) {
        let _ = pm.ensure_builtins_installed();
    }
    match pm.vocab() {
        Ok(vocab) => tool_ok(json!({ "vocab": vocab })),
        Err(e) => tool_err(e.to_string()),
    }
}

fn tool_plan(args: &Value, paths: &PicgrepPaths) -> Value {
    let Some(query) = args.get("query").and_then(Value::as_str) else {
        return tool_err("missing required argument `query`".into());
    };
    let commercial_only = args
        .get("commercial_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let pm = match PackageManager::new(paths.clone()) {
        Ok(pm) => pm,
        Err(e) => return tool_err(e.to_string()),
    };
    let mut installed = match pm.list_installed() {
        Ok(m) => m,
        Err(e) => return tool_err(e.to_string()),
    };
    let mut available = match pm.available_manifests() {
        Ok(m) => m,
        Err(e) => return tool_err(e.to_string()),
    };
    if commercial_only {
        installed.retain(|m| m.is_commercial_friendly());
        available.retain(|m| m.is_commercial_friendly());
    }
    let bundles = pm.available_bundles().unwrap_or_default();
    match advise_query(query, &installed, &available, &bundles) {
        Ok(report) => tool_ok(json!({
            "report": report,
            "rendered": report.format_human()
        })),
        Err(e) => tool_err(e.to_string()),
    }
}

fn tool_explain(args: &Value, paths: &PicgrepPaths) -> Value {
    let Some(query) = args.get("query").and_then(Value::as_str) else {
        return tool_err("missing required argument `query`".into());
    };
    let (_, engine) = match load_pm_and_engine(paths, true) {
        Ok(v) => v,
        Err(e) => return tool_err(e),
    };
    match engine.plan_query(query) {
        Ok((_resolved, plan)) => tool_ok(json!({
            "plan": plan,
            "rendered": plan.format_dry_run()
        })),
        Err(e) => tool_err(e.to_string()),
    }
}

fn extract_paths(args: &Value) -> Result<Vec<PathBuf>, String> {
    let arr = args
        .get("paths")
        .and_then(Value::as_array)
        .ok_or_else(|| "missing required array argument `paths`".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_str()
            .ok_or_else(|| "`paths` items must be strings".to_string())?;
        out.push(PathBuf::from(s));
    }
    Ok(out)
}

fn tool_search(args: &Value, paths: &PicgrepPaths) -> Value {
    let Some(query) = args.get("query").and_then(Value::as_str) else {
        return tool_err("missing required argument `query`".into());
    };
    let scan_paths = match extract_paths(args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let recursive = args
        .get("recursive")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let invert_match = args
        .get("invert_match")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let no_cache = args
        .get("no_cache")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .map(|n| n as usize);
    let contact_sheet = args
        .get("contact_sheet")
        .and_then(Value::as_str)
        .map(PathBuf::from);

    let (_, engine) = match load_pm_and_engine(paths, no_cache) {
        Ok(v) => v,
        Err(e) => return tool_err(e),
    };

    let opts = SearchOptions {
        recursive,
        invert_match,
        limit,
        no_cache,
        ..Default::default()
    };
    let mut matches: Vec<MatchRecord> = Vec::new();
    let summary = match engine.execute(query, SearchInput::Paths(scan_paths), &opts, |rec| {
        matches.push(rec.clone());
    }) {
        Ok(s) => s,
        Err(e) => return tool_err(e.to_string()),
    };

    let mut sheet_created = None;
    if let Some(sheet_path) = contact_sheet {
        if !matches.is_empty() {
            if let Err(e) =
                generate_contact_sheet(&matches, &sheet_path, &ContactSheetOptions::default())
            {
                return tool_err(e.to_string());
            }
            sheet_created = Some(sheet_path.display().to_string());
        }
    }

    tool_ok(json!({
        "query": query,
        "total_scanned": summary.total_scanned,
        "total_matched": summary.total_matched,
        "corrupt_skipped": summary.corrupt_skipped,
        "short_circuited": summary.short_circuited,
        "cache_hits": summary.cache_hits,
        "cache_misses": summary.cache_misses,
        "elapsed_ms": summary.elapsed_ms,
        "contact_sheet": sheet_created,
        "matches": matches
    }))
}

fn tool_contact_sheet(args: &Value, paths: &PicgrepPaths) -> Value {
    let Some(query) = args.get("query").and_then(Value::as_str) else {
        return tool_err("missing required argument `query`".into());
    };
    let Some(output_path_str) = args.get("output_path").and_then(Value::as_str) else {
        return tool_err("missing required argument `output_path`".into());
    };
    let scan_paths = match extract_paths(args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let recursive = args
        .get("recursive")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .map(|n| n as usize);

    let sheet_opts = ContactSheetOptions {
        tile_width: args
            .get("tile_width")
            .and_then(Value::as_u64)
            .unwrap_or(320) as u32,
        tile_height: args
            .get("tile_height")
            .and_then(Value::as_u64)
            .unwrap_or(240) as u32,
        columns: args
            .get("columns")
            .and_then(Value::as_u64)
            .map(|n| n as u32),
        draw_boxes: args
            .get("draw_boxes")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        draw_labels: args
            .get("draw_labels")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        ..Default::default()
    };

    let (_, engine) = match load_pm_and_engine(paths, false) {
        Ok(v) => v,
        Err(e) => return tool_err(e),
    };

    let opts = SearchOptions {
        recursive,
        limit,
        ..Default::default()
    };
    let mut matches: Vec<MatchRecord> = Vec::new();
    let summary = match engine.execute(query, SearchInput::Paths(scan_paths), &opts, |rec| {
        matches.push(rec.clone());
    }) {
        Ok(s) => s,
        Err(e) => return tool_err(e.to_string()),
    };

    let out_path = PathBuf::from(output_path_str);
    if matches.is_empty() {
        return tool_err("no images matched query; contact sheet not generated".into());
    }
    if let Err(e) = generate_contact_sheet(&matches, &out_path, &sheet_opts) {
        return tool_err(e.to_string());
    }

    tool_ok(json!({
        "output_path": out_path.display().to_string(),
        "total_matched": summary.total_matched,
        "total_scanned": summary.total_scanned
    }))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn mcp_exposes_core_tools_and_handles_jsonrpc_lifecycle() {
        assert_eq!(MCP_TOOLS.len(), 6);
        let tmp = tempfile::tempdir().unwrap();
        let paths = PicgrepPaths::from_root(tmp.path());

        let requests = [
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
            json!({"jsonrpc":"2.0","method":"notifications/initialized","params":{}}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}),
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"picgrep_models","arguments":{}}}),
            json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"picgrep_vocab","arguments":{}}}),
            json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"picgrep_explain","arguments":{"query":"-blur red"}}}),
            json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"picgrep_plan","arguments":{"query":"-blur red mug near forklift"}}}),
        ];
        let input = requests
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let mut output = Vec::new();
        serve_io(Cursor::new(input.as_bytes()), &mut output, paths).unwrap();

        let lines: Vec<Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();

        // Notification produces no response -> 6 responses for 6 requests with IDs
        assert_eq!(lines.len(), 6);
        assert_eq!(lines[0]["id"], 1);
        assert_eq!(lines[0]["result"]["serverInfo"]["name"], "picgrep");

        let tools = lines[1]["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 6);

        assert_eq!(lines[2]["result"]["isError"], false);
        assert!(lines[2]["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("core/quality"));

        assert_eq!(lines[3]["result"]["isError"], false);
        assert!(lines[3]["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("blur"));

        assert_eq!(lines[4]["result"]["isError"], false);
        assert!(lines[4]["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Query Plan"));

        assert_eq!(lines[5]["result"]["isError"], false);
        let plan_txt = lines[5]["result"]["content"][0]["text"].as_str().unwrap();
        assert!(plan_txt.contains("vlm_assisted"));
        assert!(plan_txt.contains("forklift"));
    }

    #[test]
    fn mcp_self_healing_diagnostics_guide_agent_from_e101_and_e104_to_valid_query() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = PicgrepPaths::from_root(tmp.path());
        let pm = PackageManager::new(paths.clone()).unwrap();
        // Install @bundle/starter (manifest_only) so `orange` collides between `core/color` & `yolo/coco`
        // and `blur` is a classifier (`core/quality`) while `sofa` is a detector (`yolo/coco`).
        pm.install(
            "@bundle/starter",
            &picgrep_registry::InstallOptions {
                manifest_only: true,
                ..Default::default()
            },
        )
        .unwrap();

        let requests = [
            // Turn 1: Agent writes invalid classifier spatial relation `blur on sofa` -> gets E101 with fix hint
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"picgrep_explain","arguments":{"query":"blur on sofa"}}}),
            // Turn 2: Agent self-corrects to `-blur sofa` -> succeeds!
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"picgrep_explain","arguments":{"query":"-blur sofa"}}}),
            // Turn 3: Agent writes ambiguous colliding term `orange` -> gets E104 with exact namespace hint `yolo:orange` / `core:orange`
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"picgrep_explain","arguments":{"query":"orange"}}}),
            // Turn 4: Agent self-corrects to `yolo:orange` -> succeeds!
            json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"picgrep_explain","arguments":{"query":"yolo:orange"}}}),
        ];
        let input = requests
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let mut output = Vec::new();
        serve_io(Cursor::new(input.as_bytes()), &mut output, paths).unwrap();

        let resps: Vec<Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(resps.len(), 4);

        // E101 returned cleanly with `isError: true` and actionable help
        assert_eq!(resps[0]["result"]["isError"], true);
        let e101 = resps[0]["result"]["content"][0]["text"].as_str().unwrap();
        assert!(e101.contains("E101"));
        assert!(e101.contains("help:"));

        // Self-corrected Turn 2 passes
        assert_eq!(resps[1]["result"]["isError"], false);

        // E104 returned cleanly with namespace suggestions
        assert_eq!(resps[2]["result"]["isError"], true);
        let e104 = resps[2]["result"]["content"][0]["text"].as_str().unwrap();
        assert!(e104.contains("E104"));
        assert!(e104.contains("yolo:orange"));

        // Self-corrected Turn 4 passes
        assert_eq!(resps[3]["result"]["isError"], false);
    }
}
