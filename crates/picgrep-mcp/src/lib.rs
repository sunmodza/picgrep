//! Model Context Protocol (MCP) JSON-RPC 2.0 stdio server (`picgrep mcp`, FR-5.5).

use std::collections::BTreeSet;
use std::io::{self, BufRead, BufReader, Write};
use std::path::PathBuf;
use std::sync::Arc;

use picgrep_cache::CacheStore;
use picgrep_core::{ColorOrder, InputScale, PicgrepConfig, PicgrepPaths, PreprocessSpec, Role};
use picgrep_engine::{
    advise_query, generate_contact_sheet, ContactSheetOptions, MatchRecord, SearchEngine,
    SearchInput, SearchOptions,
};
use picgrep_registry::{CustomPackSpec, InstallOptions, PackageManager};
use picgrep_runners::{compute_visual_embedding, decode_image_file_with_limit};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Standard MCP tool names exposed by `picgrep mcp`.
pub const MCP_TOOLS: &[&str] = &[
    "picgrep_search",
    "picgrep_models",
    "picgrep_packs",
    "picgrep_install",
    "picgrep_add_pack",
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
        "initialize" => {
            let negotiated_version = match params.get("protocolVersion").and_then(Value::as_str) {
                Some("2024-11-05") => "2024-11-05",
                _ => "2025-03-26",
            };
            JsonRpcResponse {
                jsonrpc: "2.0",
                id,
                result: Some(json!({
                    "protocolVersion": negotiated_version,
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": "picgrep",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                })),
                error: None,
            }
        }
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
            "title": "Search Local Images",
            "description": "Search and filter local image files or folders using the picgrep Scene Query DSL (object counts like `cat{2}`, exclusions like `-dog`, spatial relations like `on`/`@top`, OCR regex like `text:/INV-\\d+/`, quality/color tags like `-blur`/`-dark`, and open-vocab `clip:\"...\"`) and/or zero-ML visual similarity (`similar`). Use this tool when you want structured JSON matches or matching file paths; use `picgrep_contact_sheet` instead when you need a single labeled grid image for visual inspection, or `picgrep_plan`/`picgrep_explain` first to check required packs without scanning images. Read-only on image folders; updates the local SQLite cache unless `no_cache: true`, and only writes an image file if `contact_sheet` is set (overwriting if it already exists). Returns JSON with `total_scanned`, `total_matched`, `corrupt_skipped`, `elapsed_ms`, optional `contact_sheet`, and either `paths` (when `paths_only: true`) or detailed `matches`.",
            "annotations": {
                "title": "Search Local Images",
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Scene Query DSL expression (e.g. `cat{2} on sofa -dog`, `-dark text:/Error 500/ @top`, or `clip:\"wild animals\"`). Required unless `similar` is provided."
                    },
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "minItems": 1,
                        "description": "One or more local file or directory paths to scan for images."
                    },
                    "recursive": {
                        "type": "boolean",
                        "default": true,
                        "description": "Recursively descend into subdirectories when scanning directory paths."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Stop scanning after finding this many matching images (ignored during similarity/CLIP ranking until final truncation)."
                    },
                    "top": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Rank matches descending by similarity or CLIP score and return only the top N results."
                    },
                    "similar": {
                        "type": "string",
                        "description": "Local path to a reference image for zero-ML visual similarity or near-duplicate ranking. Can be used alone or combined with `query`."
                    },
                    "paths_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, return only matching file paths in `paths` instead of full detection bounding boxes (saves ~30x tokens)."
                    },
                    "exclude": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Glob patterns for paths to skip during traversal (e.g. `*.png`, `thumbs/**`)."
                    },
                    "invert_match": {
                        "type": "boolean",
                        "default": false,
                        "description": "Invert query matching to return images that do NOT match `query` (analogous to `grep -v`)."
                    },
                    "no_cache": {
                        "type": "boolean",
                        "default": false,
                        "description": "Bypass the persistent SQLite WAL cache and use an in-memory cache for this call."
                    },
                    "contact_sheet": {
                        "type": "string",
                        "description": "Optional destination image path (e.g. `./review.jpg`) to render matched images into a labeled grid; overwrites any existing file at that path."
                    }
                },
                "required": ["paths"]
            }
        },
        {
            "name": "picgrep_models",
            "title": "List Installed Models",
            "description": "List locally installed picgrep model packs with their IDs, versions, roles, compute costs, classes/tags, and licenses. Use this tool to inspect what is already installed locally; use `picgrep_packs` to browse uninstalled registry packs/bundles, or `picgrep_vocab` to inspect queryable terms and namespace collisions. Safe read-only local check (auto-seeds built-in `core/quality` and `core/color` manifests if empty) with no network calls. Returns JSON `{ \"models\": [...] }`.",
            "annotations": {
                "title": "List Installed Models",
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }
        },
        {
            "name": "picgrep_packs",
            "title": "Browse Registry Model Packs",
            "description": "Search or list available model packs and curated `@bundle/*` collections in the built-in picgrep registry, showing license, commercial-safety flag, compute cost, sample classes/tags, Tier-1 MCP installability, and local install status. Use this tool before calling `picgrep_install` to discover pack IDs, or use `picgrep_models` to view only already-installed packs. Safe read-only local catalog lookup with no network calls. Returns JSON `{ \"total_packs\": N, \"packs\": [...], \"bundles\": [...] }`.",
            "annotations": {
                "title": "Browse Registry Model Packs",
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Optional case-insensitive keyword filter matched against pack IDs, descriptions, classes, tags, and bundle names (e.g. `ocr`, `face`, `clip`, `plate`, `nsfw`)."
                    },
                    "commercial_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, restrict results to commercial-friendly licenses (MIT, Apache-2.0, BSD)."
                    },
                    "include_bundles": {
                        "type": "boolean",
                        "default": true,
                        "description": "When true, include matching curated `@bundle/*` entries in the returned `bundles` array."
                    }
                }
            }
        },
        {
            "name": "picgrep_install",
            "title": "Install Registry Model Pack",
            "description": "Install a SHA-256 verified Tier-1 ONNX model pack (e.g. `clip/open`, `face/yolo`, `ocr/english`) or bundle (e.g. `@bundle/starter`, `@bundle/docs`) from the picgrep registry. Use `picgrep_packs` or `picgrep_plan` first to find registry pack IDs; use `picgrep_add_pack` instead for custom Hugging Face, HTTPS, or local `.onnx` models not in the registry. Refuses Tier-2 external code plugins for security (those must be installed and trusted from a terminal) and honors `PICGREP_OFFLINE=1`. Side effects: downloads verified weights and writes manifests under `PICGREP_HOME/packs` and `PICGREP_HOME/weights` unless `manifest_only: true`. Returns JSON `{ \"package\": ..., \"installed_count\": N, \"installed\": [...] }`.",
            "annotations": {
                "title": "Install Registry Model Pack",
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": true
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "package": {
                        "type": "string",
                        "description": "Registry pack ID (e.g. `clip/open`, `yolo/coco`, `ocr/rapid`) or bundle ID (e.g. `@bundle/starter`, `@bundle/multilingual`)."
                    },
                    "commercial_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, refuse installing any pack with a non-commercial or copyleft (e.g. AGPL-3.0) license."
                    },
                    "manifest_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, install only pack manifest metadata without downloading ONNX weight files from the network."
                    }
                },
                "required": ["package"]
            }
        },
        {
            "name": "picgrep_add_pack",
            "title": "Add Custom ONNX Model Pack",
            "description": "Register and install a custom Tier-1 ONNX model pack from Hugging Face (`hf://owner/repo/model.onnx` or `https://huggingface.co/...`), an HTTPS URL, or a local `.onnx` file. Use this tool for custom models outside the built-in registry; use `picgrep_install` for curated registry packs and `picgrep_packs` to browse existing packs first. Automatically computes SHA-256, discovers `id2label` classes/tags from Hugging Face `config.json` when omitted, and runs a live 256x256 ONNX Runtime compatibility check unless `skip_validate: true`. Side effects: downloads or copies model weights and writes a manifest under `PICGREP_HOME/packs/<id>`, rolling back and deleting the pack directory automatically if live validation fails. Returns JSON `{ \"added\": ..., \"validation\": ... }` (or the install report when `skip_validate: true`).",
            "annotations": {
                "title": "Add Custom ONNX Model Pack",
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": true
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Unique pack ID in `namespace/name` format (e.g. `my/helmet` or `factory/defect`)."
                    },
                    "from": {
                        "type": "string",
                        "description": "Model source: `hf://owner/repo/model.onnx`, Hugging Face blob/resolve URL, direct HTTPS URL, or local `.onnx` file path."
                    },
                    "role": {
                        "type": "string",
                        "enum": ["detector", "classifier", "enricher", "ocr", "open_vocab"],
                        "default": "detector",
                        "description": "Model role determining how outputs map to DSL predicates (`detector`, `classifier`, `enricher`, `ocr`, or `open_vocab`)."
                    },
                    "runner": {
                        "type": "string",
                        "enum": ["onnx-yolo", "onnx-detr", "onnx-classifier", "onnx-enricher", "onnx-seg", "onnx-pose", "onnx-ocr", "onnx-clip", "onnx-siglip", "onnx-embed", "onnx-score"],
                        "description": "Optional Tier-1 ONNX runner architecture override (auto-selected from `role` if omitted)."
                    },
                    "classes": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Ordered class names for object detectors or segmentation models (optional when Hugging Face `config.json` includes `id2label`)."
                    },
                    "tags": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Ordered tag names for image classifiers or crop enrichers (optional when Hugging Face `config.json` includes `id2label`)."
                    },
                    "sha256": {
                        "type": "string",
                        "description": "Optional expected lowercase hex SHA-256 checksum to verify against the model file (auto-computed if omitted)."
                    },
                    "license": {
                        "type": "string",
                        "default": "custom",
                        "description": "SPDX license identifier or label stored in the pack manifest (e.g. `MIT`, `Apache-2.0`, `custom`)."
                    },
                    "description": {
                        "type": "string",
                        "description": "Short human-readable summary of what this custom model detects or classifies."
                    },
                    "conf": {
                        "type": "number",
                        "default": 0.35,
                        "description": "Default confidence threshold in [0.0, 1.0] applied when queries omit an explicit `~conf` threshold."
                    },
                    "input_size": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Square input tensor width/height in pixels (e.g. `640` for YOLO, `224` for ViT classifiers)."
                    },
                    "color_order": {
                        "type": "string",
                        "enum": ["rgb", "bgr"],
                        "default": "rgb",
                        "description": "Channel color order expected by the ONNX model (`rgb` or `bgr`)."
                    },
                    "scale": {
                        "type": "string",
                        "enum": ["unit", "raw255", "symmetric", "imagenet"],
                        "default": "unit",
                        "description": "Pixel normalization scheme: `unit` ([0,1]), `raw255` ([0,255]), `symmetric` ([-1,1]), or `imagenet` (ImageNet mean/std)."
                    },
                    "decode_grid": {
                        "type": "boolean",
                        "default": false,
                        "description": "Enable YOLOX raw stride-grid decoding (set true for YOLOX exports without built-in grid decoding)."
                    },
                    "commercial_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, reject adding the pack if `license` is not commercial-friendly (MIT/Apache-2.0/BSD)."
                    },
                    "skip_validate": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, skip the automatic live ONNX Runtime load and 256x256 dry-run compatibility check after registration."
                    }
                },
                "required": ["id", "from"]
            }
        },
        {
            "name": "picgrep_vocab",
            "title": "List Queryable Vocabulary",
            "description": "List all queryable DSL terms, owning model packs, aliases, and cross-pack namespace collisions (e.g. `yolo:orange` vs `core:orange`) derived from installed model manifests. Call this tool when you need to check which exact class/tag names exist before writing a `picgrep_search` query or when resolving an `E104` ambiguity error; use `picgrep_models` for package metadata or `picgrep_packs` to discover uninstalled packs. Safe read-only local lookup with no side effects or network calls. Returns JSON `{ \"vocab\": { ... } }`.",
            "annotations": {
                "title": "List Queryable Vocabulary",
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }
        },
        {
            "name": "picgrep_plan",
            "title": "Plan Query Against Registry",
            "description": "Analyze a picgrep Scene Query DSL expression against both installed AND registry model packs to report which packs are already ready, which missing packs can be installed via `picgrep_install`, and which uncovered semantic terms need VLM assistance alongside a recommended local pre-filter query. Use this tool before `picgrep_search` when unsure whether the required models are installed; use `picgrep_explain` instead to inspect the exact cost-ordered dry-run stages using only already-installed packs. Safe read-only analysis with no filesystem or network writes. Returns JSON `{ \"report\": ..., \"rendered\": \"...\" }`.",
            "annotations": {
                "title": "Plan Query Against Registry",
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Scene Query DSL expression to analyze (e.g. `-blur cat{2} on sofa -dog`, `person text:/INV-\\d+/`, or `red mug near forklift`)."
                    },
                    "commercial_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, only consider commercial-friendly (MIT/Apache-2.0/BSD) installed and registry packs during planning."
                    }
                },
                "required": ["query"]
            }
        },
        {
            "name": "picgrep_explain",
            "title": "Explain Query Execution Plan",
            "description": "Validate a picgrep Scene Query DSL expression statically against currently installed model packs and return its cost-ordered short-circuit dry-run execution plan (with self-healing `E101`/`E104` hints if invalid or ambiguous). Use this tool to verify DSL syntax and check execution cost before running `picgrep_search`; use `picgrep_plan` instead when you also want recommendations for uninstalled registry packs. Safe read-only local dry run that scans no images and performs no network or disk writes. Returns JSON `{ \"plan\": ..., \"rendered\": \"...\" }`.",
            "annotations": {
                "title": "Explain Query Execution Plan",
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Scene Query DSL expression to validate and plan against installed packs (e.g. `-blur person text:/INV-\\d+/` or `yolo:orange`)."
                    }
                },
                "required": ["query"]
            }
        },
        {
            "name": "picgrep_contact_sheet",
            "title": "Generate Labeled Contact Sheet",
            "description": "Execute a picgrep Scene Query DSL search and render matching images into a single labeled contact-sheet grid image (with optional bounding boxes and filenames) for fast VLM inspection. Choose this tool instead of `picgrep_search` when you want to visually review multiple matched images in one image read; set `return_image: true` to also receive the rendered contact sheet inline as base64 MCP image content. Side effects: writes (and overwrites if it already exists) the image file at `output_path` and updates the local SQLite cache; returns an error without writing a file if zero images match. Returns JSON `{ \"output_path\": ..., \"total_matched\": N, \"total_scanned\": M }` plus an optional inline MCP `image` content block.",
            "annotations": {
                "title": "Generate Labeled Contact Sheet",
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Scene Query DSL expression used to select images for the contact sheet (e.g. `cat{2} on sofa -dog` or `-blur person text:/INV-\\d+/`)."
                    },
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "minItems": 1,
                        "description": "One or more local file or directory paths to scan for matching images."
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Destination image file path (e.g. `./review.jpg`, `.png`, or `.webp`). Existing files at this path are overwritten."
                    },
                    "recursive": {
                        "type": "boolean",
                        "default": true,
                        "description": "Recursively descend into subdirectories when scanning directory paths."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Maximum number of matched images to include as tiles in the contact sheet (e.g. `16` for a 4x4 review grid)."
                    },
                    "tile_width": {
                        "type": "integer",
                        "minimum": 32,
                        "default": 320,
                        "description": "Width of each thumbnail tile in pixels."
                    },
                    "tile_height": {
                        "type": "integer",
                        "minimum": 32,
                        "default": 240,
                        "description": "Height of each thumbnail tile in pixels."
                    },
                    "columns": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional fixed number of grid columns (auto-calculated from match count when omitted)."
                    },
                    "draw_boxes": {
                        "type": "boolean",
                        "default": true,
                        "description": "When true, draw detected object and OCR bounding boxes onto each thumbnail tile."
                    },
                    "draw_labels": {
                        "type": "boolean",
                        "default": true,
                        "description": "When true, draw class/OCR labels and the source filename on each thumbnail tile."
                    },
                    "return_image": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, also return the rendered contact sheet inline as a base64 MCP `image` content block (ideal for Claude Desktop and VLM clients)."
                    }
                },
                "required": ["query", "paths", "output_path"]
            }
        }
    ])
}

fn dispatch_tool(name: &str, args: &Value, paths: &PicgrepPaths) -> Value {
    match name {
        "picgrep_models" => tool_models(paths),
        "picgrep_packs" => tool_packs(args, paths),
        "picgrep_install" => tool_install(args, paths),
        "picgrep_add_pack" => tool_add_pack(args, paths),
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

fn tool_packs(args: &Value, paths: &PicgrepPaths) -> Value {
    let query = args.get("query").and_then(Value::as_str);
    let commercial_only = args
        .get("commercial_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let include_bundles = args
        .get("include_bundles")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let pm = match PackageManager::new(paths.clone()) {
        Ok(pm) => pm,
        Err(e) => return tool_err(e.to_string()),
    };
    if pm.list_installed().map(|m| m.is_empty()).unwrap_or(false) {
        let _ = pm.ensure_builtins_installed();
    }

    let installed_ids: BTreeSet<String> = pm
        .list_installed()
        .unwrap_or_default()
        .into_iter()
        .map(|m| m.id)
        .collect();

    let manifests = match pm.search(query.unwrap_or(""), commercial_only) {
        Ok(m) => m,
        Err(e) => return tool_err(e.to_string()),
    };

    let packs_json: Vec<Value> = manifests
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "version": m.version,
                "role": m.role,
                "cost": m.cost,
                "license": m.license,
                "commercial_friendly": m.is_commercial_friendly(),
                "is_tier2": m.is_tier2(),
                "mcp_installable": !m.is_tier2(),
                "installed": installed_ids.contains(&m.id),
                "description": m.description,
                "classes_count": m.classes.len(),
                "tags_count": m.tags.len(),
                "sample_terms": m.classes.iter().chain(m.tags.iter()).take(12).cloned().collect::<Vec<_>>()
            })
        })
        .collect();

    let bundles_json: Vec<Value> = if include_bundles {
        let needle = query.map(|q| q.to_ascii_lowercase());
        pm.available_bundles()
            .unwrap_or_default()
            .into_iter()
            .filter(|b| match &needle {
                None => true,
                Some(n) => {
                    b.name.to_ascii_lowercase().contains(n)
                        || b.description.to_ascii_lowercase().contains(n)
                        || b.packages
                            .iter()
                            .any(|p| p.to_ascii_lowercase().contains(n))
                }
            })
            .map(|b| {
                let id = if b.name.starts_with('@') {
                    b.name.clone()
                } else {
                    format!("@bundle/{}", b.name.trim_start_matches("bundle/"))
                };
                json!({
                    "id": id,
                    "description": b.description,
                    "packages": b.packages
                })
            })
            .collect()
    } else {
        Vec::new()
    };

    tool_ok(json!({
        "total_packs": packs_json.len(),
        "packs": packs_json,
        "bundles": bundles_json
    }))
}

fn tool_install(args: &Value, paths: &PicgrepPaths) -> Value {
    let Some(package) = args.get("package").and_then(Value::as_str) else {
        return tool_err("missing required argument `package`".into());
    };
    let commercial_only = args
        .get("commercial_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let manifest_only = args
        .get("manifest_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if !manifest_only && std::env::var("PICGREP_OFFLINE").ok().as_deref() == Some("1") {
        return tool_err(
            "PICGREP_OFFLINE=1 is set; network downloads are disabled. Run `picgrep setup` or `picgrep install` outside the offline sandbox."
                .into(),
        );
    }

    let pm = match PackageManager::new(paths.clone()) {
        Ok(pm) => pm,
        Err(e) => return tool_err(e.to_string()),
    };

    // Safety guard: refuse Tier-2 external code plugins over MCP (must be installed & trusted from terminal).
    if let Ok(available) = pm.available_manifests() {
        let target_ids: Vec<String> = if let Some(bundle_name) = package.strip_prefix('@') {
            let short = bundle_name.trim_start_matches("bundle/");
            pm.available_bundles()
                .unwrap_or_default()
                .into_iter()
                .find(|b| b.name == bundle_name || b.name == short || b.name == package)
                .map(|b| b.packages)
                .unwrap_or_default()
        } else {
            vec![package.to_string()]
        };

        for tid in &target_ids {
            if let Some(m) = available.iter().find(|m| &m.id == tid) {
                if m.is_tier2() {
                    return tool_err(format!(
                        "Refused to install Tier-2 external plugin `{}` over MCP for security. Only SHA-256 verified Tier-1 ONNX packs can be installed via MCP. Run `picgrep install {}` and `picgrep trust {}` in your terminal instead.",
                        m.id, m.id, m.id
                    ));
                }
            }
        }
    }

    let opts = InstallOptions {
        commercial_only,
        manifest_only,
        force: false,
    };

    match pm.install(package, &opts) {
        Ok(reports) => tool_ok(json!({
            "package": package,
            "installed_count": reports.len(),
            "installed": reports
        })),
        Err(e) => tool_err(e.to_string()),
    }
}

fn tool_add_pack(args: &Value, paths: &PicgrepPaths) -> Value {
    let Some(id) = args.get("id").and_then(Value::as_str) else {
        return tool_err("missing required argument `id`".into());
    };
    let Some(from) = args.get("from").and_then(Value::as_str) else {
        return tool_err("missing required argument `from`".into());
    };
    let role_str = args
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or("detector");
    let role = match role_str.to_ascii_lowercase().as_str() {
        "detector" => Role::Detector,
        "classifier" => Role::Classifier,
        "enricher" => Role::Enricher,
        "ocr" => Role::Ocr,
        "open_vocab" | "open-vocab" | "clip" => Role::OpenVocab,
        other => {
            return tool_err(format!(
                "invalid `role` `{other}` (expected detector, classifier, ocr, open_vocab)"
            ));
        }
    };
    let color_order = match args
        .get("color_order")
        .and_then(Value::as_str)
        .unwrap_or("rgb")
        .to_ascii_lowercase()
        .as_str()
    {
        "rgb" => ColorOrder::Rgb,
        "bgr" => ColorOrder::Bgr,
        other => {
            return tool_err(format!(
                "invalid `color_order` `{other}` (expected rgb or bgr)"
            ))
        }
    };
    let scale = match args
        .get("scale")
        .and_then(Value::as_str)
        .unwrap_or("unit")
        .to_ascii_lowercase()
        .as_str()
    {
        "unit" => InputScale::Unit,
        "raw255" => InputScale::Raw255,
        "symmetric" => InputScale::Symmetric,
        "imagenet" => InputScale::Imagenet,
        other => {
            return tool_err(format!(
                "invalid `scale` `{other}` (expected unit, raw255, symmetric, imagenet)"
            ));
        }
    };
    let decode_grid = args
        .get("decode_grid")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let pm = match PackageManager::new(paths.clone()) {
        Ok(pm) => pm,
        Err(e) => return tool_err(e.to_string()),
    };

    let spec = CustomPackSpec {
        id: id.to_string(),
        from: from.to_string(),
        role,
        runner: args
            .get("runner")
            .and_then(Value::as_str)
            .map(str::to_string),
        classes: extract_string_array(args, "classes"),
        tags: extract_string_array(args, "tags"),
        sha256: args
            .get("sha256")
            .and_then(Value::as_str)
            .map(str::to_string),
        license: args
            .get("license")
            .and_then(Value::as_str)
            .map(str::to_string),
        description: args
            .get("description")
            .and_then(Value::as_str)
            .map(str::to_string),
        default_conf: args.get("conf").and_then(Value::as_f64).map(|v| v as f32),
        input_size: args
            .get("input_size")
            .and_then(Value::as_u64)
            .map(|n| [n as u32, n as u32]),
        cost: None,
        preprocess: PreprocessSpec {
            color_order,
            scale,
            decode_grid,
            ..PreprocessSpec::default()
        },
        commercial_only: args
            .get("commercial_only")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    };

    let skip_validate = args
        .get("skip_validate")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    match pm.add_custom_pack(&spec) {
        Ok(report) => {
            if !skip_validate {
                let cfg = pm.load_config().unwrap_or_default();
                if let Ok(raw) = std::fs::read_to_string(&report.manifest_path) {
                    if let Ok(manifest) = picgrep_core::Manifest::from_yaml(&raw) {
                        let vrep = picgrep_runners::validate_pack_live(&manifest, pm.paths(), &cfg);
                        if !vrep.supported {
                            let _ =
                                std::fs::remove_dir_all(pm.paths().package_dir(&report.package_id));
                            return tool_err(format!(
                                "UNSUPPORTED model for `{}` (rolled back): {}",
                                report.package_id,
                                vrep.errors.join("; ")
                            ));
                        }
                        return tool_ok(json!({ "added": report, "validation": vrep }));
                    }
                }
            }
            tool_ok(json!(report))
        }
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

fn extract_string_array(args: &Value, key: &str) -> Vec<String> {
    args.get(key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn tool_search(args: &Value, paths: &PicgrepPaths) -> Value {
    let query = args
        .get("query")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let similar_path = args
        .get("similar")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if query.is_none() && similar_path.is_none() {
        return tool_err("missing required argument: provide `query` and/or `similar`".into());
    }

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
    let paths_only = args
        .get("paths_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .map(|n| n as usize);
    let top = args.get("top").and_then(Value::as_u64).map(|n| n as usize);
    let exclude_patterns = extract_string_array(args, "exclude");
    let contact_sheet = args
        .get("contact_sheet")
        .and_then(Value::as_str)
        .map(PathBuf::from);

    let similarity_ref = if let Some(ref_str) = similar_path {
        let ref_img =
            match decode_image_file_with_limit(PathBuf::from(ref_str).as_path(), Some(100.0)) {
                Ok(img) => img,
                Err(e) => {
                    return tool_err(format!(
                        "failed to decode `similar` reference image `{ref_str}`: {e}"
                    ))
                }
            };
        Some(compute_visual_embedding(&ref_img))
    } else {
        None
    };

    // Pure `--similar` mode without a DSL query.
    if query.is_none() {
        let ref_vec = similarity_ref.clone().expect("checked above");
        let opts = SearchOptions {
            recursive,
            no_cache,
            exclude_patterns,
            similarity_ref,
            ..Default::default()
        };
        let cache = Arc::new(
            CacheStore::open_in_memory()
                .unwrap_or_else(|_| CacheStore::open(&paths.cache_db()).expect("cache store")),
        );
        let engine =
            SearchEngine::with_runners(Vec::new(), std::collections::BTreeMap::new(), cache);
        let (mut matches, total_scanned, corrupt_skipped) =
            match engine.execute_similarity_only(&ref_vec, SearchInput::Paths(scan_paths), &opts) {
                Ok(v) => v,
                Err(e) => return tool_err(e.to_string()),
            };
        matches.sort_by(|a, b| {
            b.similarity_score
                .unwrap_or(f32::NEG_INFINITY)
                .total_cmp(&a.similarity_score.unwrap_or(f32::NEG_INFINITY))
                .then_with(|| a.path.cmp(&b.path))
        });
        if let Some(k) = top.or(limit) {
            matches.truncate(k);
        }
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
        if paths_only {
            let file_paths: Vec<String> = matches
                .iter()
                .map(|m| m.path.display().to_string())
                .collect();
            return tool_ok(json!({
                "similar": similar_path,
                "total_scanned": total_scanned,
                "total_matched": file_paths.len(),
                "corrupt_skipped": corrupt_skipped,
                "contact_sheet": sheet_created,
                "paths": file_paths
            }));
        }
        return tool_ok(json!({
            "similar": similar_path,
            "total_scanned": total_scanned,
            "total_matched": matches.len(),
            "corrupt_skipped": corrupt_skipped,
            "contact_sheet": sheet_created,
            "matches": matches
        }));
    }

    let query_str = query.expect("checked above");
    let (_, engine) = match load_pm_and_engine(paths, no_cache) {
        Ok(v) => v,
        Err(e) => return tool_err(e),
    };

    let has_open_vocab = engine
        .plan_query(query_str)
        .map(|(_r, p)| p.stages.iter().any(|s| !s.open_vocab_prompts.is_empty()))
        .unwrap_or(false);
    let open_vocab_rank_mode = similarity_ref.is_none() && top.is_some() && has_open_vocab;
    let ranking_mode = similarity_ref.is_some() || open_vocab_rank_mode;
    let effective_limit = if ranking_mode { None } else { limit.or(top) };

    let opts = SearchOptions {
        recursive,
        invert_match,
        limit: effective_limit,
        no_cache,
        exclude_patterns,
        similarity_ref,
        open_vocab_rank_mode,
        ..Default::default()
    };
    let mut matches: Vec<MatchRecord> = Vec::new();
    let summary = match engine.execute(query_str, SearchInput::Paths(scan_paths), &opts, |rec| {
        matches.push(rec.clone());
    }) {
        Ok(s) => s,
        Err(e) => return tool_err(e.to_string()),
    };

    if ranking_mode {
        matches.sort_by(|a, b| {
            b.similarity_score
                .unwrap_or(f32::NEG_INFINITY)
                .total_cmp(&a.similarity_score.unwrap_or(f32::NEG_INFINITY))
                .then_with(|| a.path.cmp(&b.path))
        });
        if let Some(k) = top.or(limit) {
            matches.truncate(k);
        }
    }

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

    if paths_only {
        let file_paths: Vec<String> = matches
            .iter()
            .map(|m| m.path.display().to_string())
            .collect();
        return tool_ok(json!({
            "query": query_str,
            "total_scanned": summary.total_scanned,
            "total_matched": file_paths.len(),
            "corrupt_skipped": summary.corrupt_skipped,
            "short_circuited": summary.short_circuited,
            "cache_hits": summary.cache_hits,
            "cache_misses": summary.cache_misses,
            "elapsed_ms": summary.elapsed_ms,
            "contact_sheet": sheet_created,
            "paths": file_paths
        }));
    }

    tool_ok(json!({
        "query": query_str,
        "total_scanned": summary.total_scanned,
        "total_matched": matches.len(),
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
    let return_image = args
        .get("return_image")
        .and_then(Value::as_bool)
        .unwrap_or(false);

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

    let meta_payload = json!({
        "output_path": out_path.display().to_string(),
        "total_matched": summary.total_matched,
        "total_scanned": summary.total_scanned
    });

    if return_image {
        let bytes = match std::fs::read(&out_path) {
            Ok(b) => b,
            Err(e) => return tool_err(format!("failed to read generated contact sheet: {e}")),
        };
        let mime = match out_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("png") => "image/png",
            Some("webp") => "image/webp",
            _ => "image/jpeg",
        };
        return json!({
            "content": [
                {
                    "type": "text",
                    "text": serde_json::to_string_pretty(&meta_payload).unwrap_or_default()
                },
                {
                    "type": "image",
                    "data": encode_base64(&bytes),
                    "mimeType": mime
                }
            ],
            "isError": false
        });
    }

    tool_ok(meta_payload)
}

/// Standard RFC 4648 base64 encoder (zero extra dependencies).
fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn mcp_exposes_core_tools_and_handles_jsonrpc_lifecycle() {
        assert_eq!(MCP_TOOLS.len(), 9);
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
            json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"picgrep_packs","arguments":{"query":"ocr"}}}),
            json!({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"picgrep_install","arguments":{"package":"yolo/coco","manifest_only":true}}}),
            json!({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"picgrep_install","arguments":{"package":"vllm/qwen25-vl","manifest_only":true}}}),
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

        // Notification produces no response -> 9 responses for 9 requests with IDs
        assert_eq!(lines.len(), 9);
        assert_eq!(lines[0]["id"], 1);
        assert_eq!(lines[0]["result"]["serverInfo"]["name"], "picgrep");

        let tools = lines[1]["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 9);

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

        // picgrep_packs returns matching OCR packs
        assert_eq!(lines[6]["result"]["isError"], false);
        let packs_txt = lines[6]["result"]["content"][0]["text"].as_str().unwrap();
        assert!(packs_txt.contains("ocr/rapid"));

        // picgrep_install allows Tier-1 ONNX packs
        assert_eq!(lines[7]["result"]["isError"], false);
        let inst_txt = lines[7]["result"]["content"][0]["text"].as_str().unwrap();
        assert!(inst_txt.contains("yolo/coco"));

        // picgrep_install refuses Tier-2 external plugins over MCP
        assert_eq!(lines[8]["result"]["isError"], true);
        let err_txt = lines[8]["result"]["content"][0]["text"].as_str().unwrap();
        assert!(err_txt.contains("Tier-2"));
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

    #[test]
    fn mcp_tool_definitions_have_full_schema_descriptions_and_annotations() {
        let tools = tool_definitions();
        let arr = tools.as_array().unwrap();
        assert_eq!(arr.len(), MCP_TOOLS.len());
        for tool in arr {
            let name = tool["name"].as_str().unwrap();
            assert!(MCP_TOOLS.contains(&name), "unexpected tool {name}");
            assert!(
                !tool["description"].as_str().unwrap_or("").is_empty(),
                "{name} missing description"
            );
            let ann = tool["annotations"]
                .as_object()
                .expect("missing annotations");
            for key in [
                "title",
                "readOnlyHint",
                "destructiveHint",
                "idempotentHint",
                "openWorldHint",
            ] {
                assert!(ann.contains_key(key), "{name} missing annotation `{key}`");
            }
            let props = tool["inputSchema"]["properties"].as_object().unwrap();
            for (prop_name, prop_schema) in props {
                let desc = prop_schema["description"].as_str().unwrap_or("");
                assert!(
                    desc.len() >= 10,
                    "{name}.{prop_name} missing descriptive schema documentation"
                );
            }
        }
    }

    #[test]
    fn base64_encoder_matches_rfc4648() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
    }
}
