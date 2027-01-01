//! Model Context Protocol (MCP) JSON-RPC 2.0 stdio server (`picgrep mcp`, FR-5.5).

pub mod advice;
mod arguments;
mod server;

use std::collections::BTreeSet;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use advice::{describe_query_error, ignored_preferences};
use arguments::Arguments;
use picgrep_cache::CacheStore;
use picgrep_core::{
    validate_package_id, BundleManifest, PicgrepConfig, PicgrepPaths, PreprocessSpec, Role,
};
use picgrep_dsl::{ResolvedQuery, ScopeNote};
use picgrep_engine::{
    advise_search, check_contact_sheet, missing_paths, pack_for_term, pack_preferences,
    rank_records, render_contact_sheet, ContactSheetOptions, EngineError, MatchRecord,
    SearchEngine, SearchInput, SearchOptions, WarningKind, Warnings,
};
use picgrep_registry::{
    redact_manifest, CustomPackSpec, InstallOptions, PackAddition, PackageManager, PackageSource,
    RegistryError,
};
use picgrep_runners::{compute_visual_embedding, decode_image_file_with_limit, validate_pack_live};
use serde::de::DeserializeOwned;
use serde_json::{json, Map, Value};
use server::Cancelled;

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

/// Starts the MCP JSON-RPC 2.0 server on process `stdin`/`stdout`.
pub fn run_stdio_server(paths: PicgrepPaths) -> Result<(), String> {
    let reader = BufReader::new(io::stdin().lock());
    // Not locked for the whole session: a stray `println!` on another thread would then wait for ever.
    serve_io(reader, &mut io::stdout(), paths).map_err(|e| e.to_string())
}

/// Runs the MCP JSON-RPC 2.0 loop over arbitrary `BufRead` and `Write` streams (testable in-process).
pub fn serve_io<R: BufRead, W: Write + Send>(
    reader: R,
    writer: &mut W,
    paths: PicgrepPaths,
) -> io::Result<()> {
    server::serve(
        reader,
        writer,
        Arc::new(move |tool, arguments, cancelled| {
            dispatch_tool(tool, arguments, &paths, cancelled).unwrap_or_else(tool_err)
        }),
    )
}

/// The advertised tools. Their input schemas are also what [`arguments::check`] enforces.
fn tool_definitions() -> &'static Value {
    static DEFINITIONS: OnceLock<Value> = OnceLock::new();
    DEFINITIONS.get_or_init(define_tools)
}

fn define_tools() -> Value {
    json!([
        {
            "name": "picgrep_search",
            "title": "Search Local Images",
            "description": "Search local image files and folders and return the matching files. Query examples: `cat{2} on sofa -dog` (objects, counts, relations, exclusions), `-blur text:/INV-\\d+/` (printed text), `red car | bicycle`, `clip:\"a rainy street\"` (free description; needs an open-vocabulary pack such as `clip/open`). A bare word is a visible object or tag; `text:` reads printed words. `similar` ranks images by likeness to a reference image and needs no model. If you are not sure which packs a query needs, call `picgrep_plan` first; to look at the matches, use `picgrep_contact_sheet`. Full matches are long: set `paths_only`, `limit` or `top` for large folders. Never changes the images; results are kept in the picgrep cache. Returns JSON with `total_scanned`, `total_matched`, `matches` (or `paths`), `missing_paths` and `notes`. Read `notes`: they report skipped files and words that no installed pack knows exactly.",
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
                        "description": "What to look for, e.g. `cat{2} on sofa -dog`, `-dark text:/Error 500/ @top` or `clip:\"wild animals\"`. Required unless `similar` is given."
                    },
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "minItems": 1,
                        "description": "Files or folders to search. If some do not exist, the others are searched and the result lists `missing_paths`. `~` is not expanded."
                    },
                    "recursive": {
                        "type": "boolean",
                        "default": true,
                        "description": "Also search subfolders."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Stop after this many matches. Ranked results (see `top`) are cut to this number at the end. If `top` is set too, the smaller number counts."
                    },
                    "top": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Return only the N best matches. `similar` and wanted open-vocabulary prompts such as `clip:\"...\"` give a ranking; for any other query this is the same as `limit`."
                    },
                    "similar": {
                        "type": "string",
                        "description": "Path of a reference image. Ranks images by similar colors and layout, for near-duplicates. Works alone or together with `query`."
                    },
                    "paths_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "Return only the file paths, in `paths`, without boxes, scores and recognized text. Much shorter."
                    },
                    "exclude": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Files and folders to skip, with the rules of .gitignore, e.g. `*.png`, `thumbs/` or `!keep.png`."
                    },
                    "invert_match": {
                        "type": "boolean",
                        "default": false,
                        "description": "Return the images that do not match `query`."
                    },
                    "no_cache": {
                        "type": "boolean",
                        "default": false,
                        "description": "Neither read nor write the saved results of earlier searches."
                    },
                    "contact_sheet": {
                        "type": "string",
                        "description": "Also draw the matches into one labeled grid image at this path, e.g. `./review.jpg`. The file must not exist yet; `picgrep_contact_sheet` can replace one. Without matches no file is written."
                    }
                },
                "required": ["paths"]
            }
        },
        {
            "name": "picgrep_models",
            "title": "List Installed Models",
            "description": "List the installed model packs with version, role, cost, classes, tags and license. Use `picgrep_packs` for packs that can be installed and `picgrep_vocab` for the words that queries can use. No network access; installs the built-in packs `core/quality` and `core/color` if nothing is installed yet. Searches can use those two in any case. Returns JSON `{ \"models\": [...] }`, plus `broken` if an installed pack cannot be used.",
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
            "description": "List or search the packs and bundles that can be installed, with license, cost, sample classes and tags, and whether they are installed. Packs with `is_tier2: true` are templates for external programs: the user must supply the program and install the pack in a terminal. No network access. Returns JSON `{ \"total_packs\": N, \"packs\": [...], \"bundles\": [...] }`; an id can occur once per registry.",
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
                        "description": "Keyword to look for in ids, descriptions, roles, classes, tags and aliases, and in the names, descriptions and members of bundles, e.g. `ocr`, `face` or `plate`."
                    },
                    "commercial_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "List only packs with a license that allows commercial use (e.g. MIT, Apache-2.0, BSD), and bundles that contain only such packs."
                    },
                    "include_bundles": {
                        "type": "boolean",
                        "default": true,
                        "description": "Also list matching bundles."
                    }
                }
            }
        },
        {
            "name": "picgrep_install",
            "title": "Install Registry Model Pack",
            "description": "Install a model pack such as `clip/open` or `ocr/english`, or a bundle such as `@bundle/starter`, from the registry. Find ids with `picgrep_packs` or `picgrep_plan`; use `picgrep_add_pack` for your own ONNX model. Downloads the model files, which can be hundreds of MB, checks their SHA-256 and writes below `PICGREP_HOME/packages` and `PICGREP_HOME/weights`. Refuses packs that run external programs (Tier-2) and manifest files; the user installs those in a terminal. Refuses to replace a pack that the user added from a file or a model of their own. It cannot recognise every such pack that v0.3.6 or earlier added. With PICGREP_OFFLINE set, only packs that need no download can be installed. Returns JSON `{ \"package\": ..., \"installed_count\": N, \"installed\": [...] }`.",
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
                        "description": "Pack id (e.g. `yolo/coco`, `ocr/rapid`) or bundle id (e.g. `@bundle/starter`). Not a file path."
                    },
                    "commercial_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "Refuse packs whose license does not allow commercial use or is copyleft (e.g. AGPL-3.0)."
                    },
                    "registry": {
                        "type": "string",
                        "description": "Registry to install from: `official`, or the name of one that the user added. Needed only if both offer a different pack under this id; ask the user then."
                    },
                    "manifest_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "Write only the manifest, without the model files. Queries can then be planned but not run."
                    }
                },
                "required": ["package"]
            }
        },
        {
            "name": "picgrep_add_pack",
            "title": "Add Custom ONNX Model Pack",
            "description": "Install your own ONNX model as a pack, from Hugging Face, an HTTPS address or a local `.onnx` file. Use `picgrep_install` for packs from the registry. Records the SHA-256, reads missing labels from the Hugging Face `config.json`, and test-runs the model with ONNX Runtime unless `skip_validate` is true. Writes below `PICGREP_HOME/packages/<id>` and `PICGREP_HOME/weights`, and replaces an installed pack with the same id. If anything fails, installed packs stay as they were. Returns JSON `{ \"added\": ..., \"validation\": ... }`, or only the install report with `skip_validate: true`.",
            "annotations": {
                "title": "Add Custom ONNX Model Pack",
                "readOnlyHint": false,
                "destructiveHint": true,
                "idempotentHint": true,
                "openWorldHint": true
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Id for the pack: `namespace/name` with letters, digits, `.`, `_` and `-`, e.g. `my/helmet`."
                    },
                    "from": {
                        "type": "string",
                        "description": "The model: `hf://owner/repo/model.onnx`, a Hugging Face or other HTTPS address, or the path of a local `.onnx` file."
                    },
                    "role": {
                        "type": "string",
                        "enum": ["detector", "classifier", "enricher", "ocr"],
                        "default": "detector",
                        "description": "What the model does: `detector` finds objects, `classifier` tags whole images, `enricher` tags detected objects, `ocr` reads text. Open-vocabulary models (CLIP, SigLIP) and OCR models with their own dictionary need several files; describe them in a manifest.yaml and install it in a terminal."
                    },
                    "runner": {
                        "type": "string",
                        "enum": ["onnx-yolo", "onnx-detr", "onnx-classifier", "onnx-enricher", "onnx-seg", "onnx-pose", "onnx-ocr", "onnx-embed", "onnx-score"],
                        "description": "How to run the model. Chosen from `role` if omitted."
                    },
                    "classes": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Class names of a detector, in the order of the model outputs. Every class needs a name. Optional if the Hugging Face `config.json` has `id2label`."
                    },
                    "tags": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Tag names of a classifier or enricher, in the order of the model outputs. Every output needs a name. Optional if the Hugging Face `config.json` has `id2label`."
                    },
                    "sha256": {
                        "type": "string",
                        "description": "Expected SHA-256 of the model file, as 64 hexadecimal digits. Any other file is refused."
                    },
                    "license": {
                        "type": "string",
                        "default": "custom",
                        "description": "License of the model, as an SPDX id such as `MIT` or `Apache-2.0`."
                    },
                    "description": {
                        "type": "string",
                        "description": "One sentence about what the model recognizes."
                    },
                    "conf": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                        "default": 0.35,
                        "description": "Confidence threshold for queries that set none with `~`, e.g. `helmet~0.5`."
                    },
                    "input_size": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 8192,
                        "description": "Width and height of the square model input in pixels. Default: 640 for detectors, 224 for classifiers and enrichers."
                    },
                    "color_order": {
                        "type": "string",
                        "enum": ["rgb", "bgr"],
                        "default": "rgb",
                        "description": "Channel order that the model expects."
                    },
                    "scale": {
                        "type": "string",
                        "enum": ["unit", "raw255", "symmetric", "imagenet"],
                        "default": "unit",
                        "description": "Pixel values that the model expects: `unit` 0 to 1, `raw255` 0 to 255, `symmetric` -1 to 1, `imagenet` ImageNet mean and deviation."
                    },
                    "decode_grid": {
                        "type": "boolean",
                        "default": false,
                        "description": "Set to true for YOLOX models exported without grid decoding."
                    },
                    "commercial_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "Refuse the pack if `license` does not allow commercial use."
                    },
                    "skip_validate": {
                        "type": "boolean",
                        "default": false,
                        "description": "Install without the test run."
                    }
                },
                "required": ["id", "from"]
            }
        },
        {
            "name": "picgrep_vocab",
            "title": "List Queryable Vocabulary",
            "description": "List every word that queries can use with the installed and the built-in packs, which packs know it, its aliases, and words that several packs claim (write `yolo:orange` or `core:orange` then). Use it to find exact class and tag names or to resolve an `E104` error. No network access; installs the built-in packs if nothing is installed yet. Returns JSON `{ \"vocab\": [...] }`.",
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
            "description": "Find out what a query needs: which installed packs cover it, which packs to add with `picgrep_install`, and which parts only a vision model such as you can judge, with a local query to narrow down the images first. Use `picgrep_explain` for the exact steps with the installed packs. Scans no images and uses no network; creates the picgrep folder with the built-in packs if it is missing. Returns JSON `{ \"report\": ..., \"rendered\": \"...\" }`.",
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
                        "description": "The query to analyze, e.g. `-blur cat{2} on sofa -dog`, `-blur text:/INV-\\d+/` or `red mug near forklift`."
                    },
                    "commercial_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "Use only packs with a license that allows commercial use (e.g. MIT, Apache-2.0, BSD)."
                    }
                },
                "required": ["query"]
            }
        },
        {
            "name": "picgrep_explain",
            "title": "Explain Query Execution Plan",
            "description": "Check a query against the installed packs and show the steps of the search in the order in which they would run, with measured times if earlier searches have saved some. Mistakes come back as an error with a code such as `E101` or `E104` and a suggested fix. Use `picgrep_plan` to find packs that are not installed. Scans no images and uses no network; creates the picgrep folder with the built-in packs if it is missing. Returns JSON `{ \"plan\": ..., \"rendered\": \"...\" }`.",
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
                        "description": "The query to check, e.g. `-blur text:/INV-\\d+/` or `yolo:orange`."
                    }
                },
                "required": ["query"]
            }
        },
        {
            "name": "picgrep_contact_sheet",
            "title": "Generate Labeled Contact Sheet",
            "description": "Search like `picgrep_search` and draw the matches into one grid image with numbered file names and boxes, so that many matches can be reviewed at a glance. Set `return_image` to also get the image in the answer. Writes `output_path` and replaces an existing file there, but never one of the searched photos. Returns an error and writes nothing if no image matches or the sheet would be too large; set `limit` to keep it small. Returns JSON `{ \"output_path\": ..., \"total_matched\": N, \"total_scanned\": M, \"missing_paths\": [...], \"notes\": [...] }`.",
            "annotations": {
                "title": "Generate Labeled Contact Sheet",
                "readOnlyHint": false,
                "destructiveHint": true,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Which images to show, e.g. `cat{2} on sofa -dog` or `-blur text:/INV-\\d+/`."
                    },
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "minItems": 1,
                        "description": "Files or folders to search. If some do not exist, the others are searched and the result lists `missing_paths`. `~` is not expanded."
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Image file to write, e.g. `./review.jpg`, .png or .webp. An existing file is replaced."
                    },
                    "recursive": {
                        "type": "boolean",
                        "default": true,
                        "description": "Also search subfolders."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Stop after this many matches, e.g. `16` for a grid of 4 x 4."
                    },
                    "tile_width": {
                        "type": "integer",
                        "minimum": 32,
                        "maximum": 2048,
                        "default": 320,
                        "description": "Width of each picture in the grid, in pixels."
                    },
                    "tile_height": {
                        "type": "integer",
                        "minimum": 32,
                        "maximum": 2048,
                        "default": 240,
                        "description": "Height of each picture in the grid, in pixels."
                    },
                    "columns": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Number of columns, at most one per match. Chosen from the number of matches if omitted, then at most 6."
                    },
                    "draw_boxes": {
                        "type": "boolean",
                        "default": true,
                        "description": "Draw boxes around the objects and text that matched."
                    },
                    "draw_labels": {
                        "type": "boolean",
                        "default": true,
                        "description": "Write the number and file name under each picture, and labels at the boxes."
                    },
                    "return_image": {
                        "type": "boolean",
                        "default": false,
                        "description": "Also return the sheet as an MCP image. Needs a .jpg, .jpeg, .png or .webp `output_path`."
                    }
                },
                "required": ["query", "paths", "output_path"]
            }
        }
    ])
}

type ToolResult = Result<Value, String>;

fn dispatch_tool(
    name: &str,
    given: &Map<String, Value>,
    paths: &PicgrepPaths,
    cancelled: &Cancelled,
) -> ToolResult {
    let mut tools = tool_definitions().as_array().into_iter().flatten();
    let tool = tools
        .find(|tool| tool["name"] == name)
        .ok_or_else(|| format!("unknown tool `{name}`"))?;
    let args = arguments::check(&tool["inputSchema"], given)?;
    match name {
        "picgrep_models" => tool_models(paths),
        "picgrep_packs" => tool_packs(&args, paths),
        "picgrep_install" => tool_install(&args, paths),
        "picgrep_add_pack" => tool_add_pack(&args, paths, cancelled),
        "picgrep_vocab" => tool_vocab(paths),
        "picgrep_plan" => tool_plan(&args, paths),
        "picgrep_explain" => tool_explain(&args, paths),
        "picgrep_search" => tool_search(&args, paths, cancelled),
        "picgrep_contact_sheet" => tool_contact_sheet(&args, paths, cancelled),
        other => Err(format!("unknown tool `{other}`")),
    }
}

fn text(e: impl ToString) -> String {
    e.to_string()
}

/// Like [`text`], and names the packs that a query needs.
fn query_error(error: &EngineError, pm: &PackageManager) -> String {
    let EngineError::Dsl(dsl) = error else {
        return error.to_string();
    };
    let install = |id: &str| format!("install it with `picgrep_install` (package `{id}`)");
    let mut message = describe_query_error(dsl, pm, false, install);
    let is_unknown = |code: &str| matches!(code, "E103" | "E105");
    let names_pack = message.contains("`picgrep_install`");
    if !names_pack && dsl.diagnostics.iter().any(|d| is_unknown(&d.code)) {
        message.push_str("help: `picgrep_plan` shows which packs or models this query needs\n");
    }
    message
}

fn tool_ok(payload: Value) -> Value {
    json!({
        "content": [{ "type": "text", "text": payload.to_string() }],
        "isError": false
    })
}

fn tool_err(message: String) -> Value {
    json!({
        "content": [{ "type": "text", "text": message }],
        "isError": true
    })
}

/// The manager that every tool uses. It never installs external code.
fn open_manager(paths: &PicgrepPaths) -> Result<PackageManager, String> {
    let pm = PackageManager::new(paths.clone())
        .map_err(text)?
        .refuse_tier2();
    // In a home that cannot be written, searches still work.
    let _ = pm.set_up_new_home();
    Ok(pm)
}

fn load_engine(
    pm: &PackageManager,
    config: &PicgrepConfig,
    cache: CacheStore,
) -> Result<SearchEngine, String> {
    let manifests = pm.list_installed().map_err(text)?;
    SearchEngine::from_installed(manifests, pm.paths(), config, Arc::new(cache)).map_err(text)
}

/// For tools that search.
fn load_search_engine(pm: &PackageManager, no_cache: bool) -> Result<SearchEngine, String> {
    let cache = if no_cache {
        CacheStore::open_in_memory()
    } else {
        CacheStore::open_or_recreate(&pm.paths().cache_db())
    };
    load_engine(pm, &pm.load_config().map_err(text)?, cache.map_err(text)?)
}

fn tool_models(paths: &PicgrepPaths) -> ToolResult {
    let pm = open_manager(paths)?;
    let mut models = pm.list_installed().map_err(text)?;
    models.iter_mut().for_each(redact_manifest);
    let mut result = json!({ "models": models });
    // The warning about them goes to stderr, which an agent does not see.
    let broken = pm.broken_packages().unwrap_or_default();
    if !broken.is_empty() {
        let broken = broken.iter().map(
            |pack| json!({ "id": pack.package_id, "problem": pack.problem, "repair": pack.repair }),
        );
        result["broken"] = broken.collect();
    }
    Ok(tool_ok(result))
}

fn tool_packs(args: &Arguments, paths: &PicgrepPaths) -> ToolResult {
    let query = args.non_blank("query").unwrap_or_default();
    let commercial_only = args.flag("commercial_only");
    let pm = open_manager(paths)?;

    let installed_ids: BTreeSet<String> = pm
        .list_installed()
        .unwrap_or_default()
        .into_iter()
        .map(|m| m.id)
        .collect();

    let packages = pm.search_packages(query, commercial_only).map_err(text)?;
    let packs_json: Vec<Value> = packages
        .iter()
        .map(|package| {
            let m = &package.manifest;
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
                "registry": registry_name(&package.source),
                "description": m.description,
                "classes_count": m.classes.len(),
                "tags_count": m.tags.len(),
                "sample_terms": m.classes.iter().chain(m.tags.iter()).take(12).collect::<Vec<_>>()
            })
        })
        .collect();

    let bundles_json: Vec<Value> = if args.flag("include_bundles") {
        // All packs and not only those that fit `query`, or a bundle would seem to have unknown members.
        let friendly_ids: BTreeSet<String> = pm
            .available_manifests()
            .map_err(text)?
            .into_iter()
            .filter(|m| m.is_commercial_friendly())
            .map(|m| m.id)
            .collect();
        let is_friendly =
            |b: &BundleManifest| b.packages.iter().all(|id| friendly_ids.contains(id));
        let needle = query.to_ascii_lowercase();
        let contains = |text: &String| text.to_ascii_lowercase().contains(&needle);
        pm.available_bundles()
            .map_err(text)?
            .iter()
            .filter(|b| !commercial_only || is_friendly(b))
            .filter(|b| {
                contains(&b.name) || contains(&b.description) || b.packages.iter().any(contains)
            })
            .map(|b| {
                json!({
                    "id": format!("@bundle/{}", b.name.trim_start_matches("@bundle/").trim_start_matches("bundle/")),
                    "description": b.description,
                    "packages": b.packages,
                    "commercial_friendly": is_friendly(b)
                })
            })
            .collect()
    } else {
        Vec::new()
    };

    Ok(tool_ok(json!({
        "total_packs": packs_json.len(),
        "packs": packs_json,
        "bundles": bundles_json
    })))
}

/// The name that `picgrep_install` accepts as `registry`.
fn registry_name(source: &PackageSource) -> &str {
    match source {
        PackageSource::BuiltIn => "official",
        PackageSource::Registry(name) => name,
        PackageSource::Local => "local",
    }
}

fn tool_install(args: &Arguments, paths: &PicgrepPaths) -> ToolResult {
    let package = args.expect_text("package").trim();
    check_package_argument(package)?;
    let opts = InstallOptions {
        commercial_only: args.flag("commercial_only"),
        manifest_only: args.flag("manifest_only"),
        // Only a person may give up a pack of their own.
        keep_local: true,
        ..Default::default()
    };
    let pm = open_manager(paths)?;
    let installed = match args.non_blank("registry") {
        Some(name) => pm.install_from(&PackageSource::from_registry_name(name), package, &opts),
        None => pm.install(package, &opts),
    };
    let reports = installed.map_err(|e| match e {
        RegistryError::RegistryConflict { id, registry } => format!(
            "`{id}` is an official package, but registry `{registry}` has another one with the same name. Ask the user which one to install, then set `registry` to \"official\" or \"{registry}\"."
        ),
        RegistryError::LocalPackage(ids) => format!(
            "nothing was installed: the user added `{ids}` from a file or a model of their own, and this would replace it. Ask the user. To replace it, they can run `picgrep install {package}` in a terminal."
        ),
        other => other.to_string(),
    })?;
    Ok(tool_ok(json!({
        "package": package,
        "installed_count": reports.len(),
        "installed": reports
    })))
}

/// Only names from a registry. A manifest file could come from the folder that the agent works in, and then
/// nobody has approved the model behind it.
fn check_package_argument(package: &str) -> Result<(), String> {
    let id = match package.strip_prefix('@') {
        Some(name) => format!("bundle/{}", name.strip_prefix("bundle/").unwrap_or(name)),
        None => package.to_string(),
    };
    // `corp/pack.yaml` is a valid id and also the path of a file.
    let lower = package.to_ascii_lowercase();
    let is_file = lower.ends_with(".yaml") || lower.ends_with(".yml");
    if is_file || validate_package_id(&id).is_err() {
        return Err(format!(
            "`{package}` is not the name of a pack or bundle, such as `yolo/coco` or `@bundle/starter`. Manifest files can only be installed in a terminal, with `picgrep install <file>`."
        ));
    }
    Ok(())
}

/// The value of an argument whose schema lists the names of the variants of `T`.
fn variant<T: DeserializeOwned>(args: &Arguments, name: &str) -> Result<T, String> {
    serde_json::from_value(args.expect_text(name).into()).map_err(|e| format!("`{name}`: {e}"))
}

/// A blank value is an error, because without it the model would be installed unchecked and nobody would notice.
fn expected_sha256(args: &Arguments) -> Result<Option<String>, String> {
    let Some(given) = args.text("sha256") else {
        return Ok(None);
    };
    let hash = given.trim();
    if hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Ok(Some(hash.to_string()));
    }
    Err(format!(
        "`sha256` must be 64 hexadecimal digits, got `{given}`. Leave it out to install without a check."
    ))
}

fn tool_add_pack(args: &Arguments, paths: &PicgrepPaths, cancelled: &Cancelled) -> ToolResult {
    let owned = |name: &str| args.non_blank(name).map(str::to_string);
    let spec = CustomPackSpec {
        id: args.expect_text("id").trim().to_string(),
        from: args.expect_text("from").to_string(),
        role: variant::<Role>(args, "role")?,
        runner: owned("runner"),
        classes: args.texts("classes"),
        tags: args.texts("tags"),
        sha256: expected_sha256(args)?,
        license: owned("license"),
        description: owned("description"),
        default_conf: args.fraction("conf"),
        input_size: args.size("input_size").map(|side| [side, side]),
        cost: None,
        preprocess: PreprocessSpec {
            color_order: variant(args, "color_order")?,
            scale: variant(args, "scale")?,
            decode_grid: args.flag("decode_grid"),
            ..PreprocessSpec::default()
        },
        commercial_only: args.flag("commercial_only"),
    };
    let skip_validate = args.flag("skip_validate");
    let pm = open_manager(paths)?;
    let config = pm.load_config().map_err(text)?;

    let addition = pm.add_custom_pack_checked(&spec, |manifest| {
        if cancelled.is_set() {
            return Err("cancelled".to_string());
        }
        if skip_validate {
            return Ok(None);
        }
        let validation = validate_pack_live(manifest, pm.paths(), &config);
        if validation.supported {
            Ok(Some(validation))
        } else {
            Err(validation.errors.join("; "))
        }
    });
    match addition.map_err(text)? {
        PackAddition::Added {
            report,
            check: Some(validation),
        } => Ok(tool_ok(
            json!({ "added": report, "validation": validation }),
        )),
        PackAddition::Added {
            report,
            check: None,
        } => Ok(tool_ok(json!(report))),
        PackAddition::Rejected(problem) => Err(format!(
            "UNSUPPORTED model for `{}`; nothing was installed or changed: {problem}",
            spec.id
        )),
    }
}

fn tool_vocab(paths: &PicgrepPaths) -> ToolResult {
    let vocab = open_manager(paths)?.vocab().map_err(text)?;
    Ok(tool_ok(json!({ "vocab": vocab })))
}

fn tool_plan(args: &Arguments, paths: &PicgrepPaths) -> ToolResult {
    let pm = open_manager(paths)?;
    let installed = pm.list_installed().map_err(text)?;
    let mut usable = installed.clone();
    let mut available = pm.available_manifests().map_err(text)?;
    let commercial_only = args.flag("commercial_only");
    if commercial_only {
        usable.retain(|m| m.is_commercial_friendly());
        available.retain(|m| m.is_commercial_friendly());
    }
    let bundles = pm.available_bundles().unwrap_or_default();
    let config = pm.load_config().map_err(text)?;
    let preferences = pack_preferences(&config);
    let query = args.expect_text("query");
    let mut report =
        advise_search(query, &usable, &available, &bundles, &preferences).map_err(text)?;
    advice::add_ignored_preferences(&mut report, paths, &config, &installed, commercial_only);
    Ok(tool_ok(json!({
        "report": report,
        "rendered": report.format_human()
    })))
}

fn tool_explain(args: &Arguments, paths: &PicgrepPaths) -> ToolResult {
    let pm = open_manager(paths)?;
    // The measured times in the cache decide the order of the stages. A dry run creates no cache and repairs none.
    let cache_db = paths.cache_db();
    let saved = cache_db.exists().then(|| CacheStore::open(&cache_db).ok());
    let cache = match saved.flatten() {
        Some(cache) => cache,
        None => CacheStore::open_in_memory().map_err(text)?,
    };
    let engine = load_engine(&pm, &pm.load_config().map_err(text)?, cache)?;
    let (_, plan) = engine
        .plan_query(args.expect_text("query"))
        .map_err(|e| query_error(&e, &pm))?;
    Ok(tool_ok(json!({
        "plan": plan,
        "rendered": plan.format_dry_run()
    })))
}

/// The paths to search, and those of them that do not exist. An error if none of them exists, because an empty
/// result would look as if no image matched.
fn scan_paths(args: &Arguments) -> Result<(Vec<PathBuf>, Vec<String>), String> {
    let all: Vec<PathBuf> = args.texts("paths").into_iter().map(PathBuf::from).collect();
    let missing = missing_paths(&all);
    let names: Vec<String> = missing.iter().map(|p| p.display().to_string()).collect();
    if missing.len() < all.len() {
        return Ok((all, names));
    }
    let folder = std::env::current_dir().unwrap_or_default();
    Err(format!(
        "path not found: `{}`. Relative paths start at `{}`, and `~` is not expanded.",
        names.join("`, `"),
        folder.display()
    ))
}

fn tool_search(args: &Arguments, paths: &PicgrepPaths, cancelled: &Cancelled) -> ToolResult {
    let query = args.non_blank("query");
    let similar = args.non_blank("similar");
    if query.is_none() && similar.is_none() {
        return Err("missing required argument: provide `query` and/or `similar`".into());
    }
    let (scan_paths, missing) = scan_paths(args)?;
    let sheet = args.text("contact_sheet").map(PathBuf::from);
    if let Some(sheet) = &sheet {
        check_is_new(sheet)?;
        check_contact_sheet(sheet, &ContactSheetOptions::default()).map_err(text)?;
    }
    let similarity_ref = match similar {
        Some(path) => {
            let image = decode_image_file_with_limit(Path::new(path), Some(100.0))
                .map_err(|e| format!("failed to decode `similar` reference image `{path}`: {e}"))?;
            Some(compute_visual_embedding(&image))
        }
        None => None,
    };
    let warnings = Warnings::silent();
    let mut opts = SearchOptions {
        recursive: args.flag("recursive"),
        invert_match: args.flag("invert_match"),
        no_cache: args.flag("no_cache"),
        exclude_patterns: args.texts("exclude"),
        similarity_ref,
        output_path: sheet.clone(),
        warnings: warnings.clone(),
        cancel: Some(cancelled.flag()),
        ..Default::default()
    };
    let (top, limit) = (args.count("top"), args.count("limit"));
    let input = SearchInput::Paths(scan_paths);
    let pm = open_manager(paths)?;

    let mut matches: Vec<MatchRecord> = Vec::new();
    let (mut scope_notes, mut preference_notes) = (Vec::new(), Vec::new());
    let mut result = if let Some(query) = query {
        let engine = load_search_engine(&pm, opts.no_cache)?;
        let (resolved, _) = engine.plan_query(query).map_err(|e| query_error(&e, &pm))?;
        preference_notes = unused_preferences(&resolved, &pm)?;
        let ranked = opts.set_result_limits(&resolved, top, limit);
        let summary = engine
            .execute(query, input, &opts, |rec| {
                cancelled.stop_if_set();
                matches.push(rec.clone());
            })
            .map_err(|e| query_error(&e, &pm))?;
        if let Some(keep) = ranked {
            // The engine keeps 10 when nothing is said, but then this tool returns everything.
            let is_limited = top.is_some() || limit.is_some();
            rank_records(&mut matches, if is_limited { keep } else { usize::MAX });
        }
        scope_notes = summary.notes;
        json!({
            "query": query,
            "total_scanned": summary.total_scanned,
            "corrupt_skipped": summary.corrupt_skipped,
            "short_circuited": summary.short_circuited,
            "cache_hits": summary.cache_hits,
            "cache_misses": summary.cache_misses,
            "elapsed_ms": summary.elapsed_ms,
        })
    } else {
        let reference = opts.similarity_ref.clone().unwrap_or_default();
        let (ranked, total_scanned, corrupt_skipped) =
            SearchEngine::for_similarity(paths, opts.no_cache)
                .and_then(|engine| engine.execute_similarity_only(&reference, input, &opts))
                .map_err(text)?;
        matches = ranked;
        matches.truncate(top.into_iter().chain(limit).min().unwrap_or(usize::MAX));
        json!({
            "similar": similar,
            "total_scanned": total_scanned,
            "corrupt_skipped": corrupt_skipped,
        })
    };

    cancelled.stop_if_set();
    let sheet = sheet.filter(|_| !matches.is_empty());
    if let Some(sheet) = &sheet {
        let opts = ContactSheetOptions::default();
        save_sheet(&matches, sheet, &opts, cancelled, || check_is_new(sheet))?;
    }
    result["contact_sheet"] = json!(sheet.map(|sheet| sheet.display().to_string()));
    result["total_matched"] = json!(matches.len());
    result["missing_paths"] = json!(missing);
    let notes = search_notes(&warnings, &scope_notes, &pm);
    result["notes"] = json!([preference_notes, notes].concat());
    if args.flag("paths_only") {
        let paths = matches.iter().map(|m| m.path.display().to_string());
        result["paths"] = paths.collect();
    } else {
        result["matches"] = matches
            .into_iter()
            .map(match_json)
            .collect::<Result<_, _>>()?;
    }
    Ok(tool_ok(result))
}

/// Draws the sheet and writes it, unless the call is cancelled before that. `check` runs right before the file is
/// written.
fn save_sheet(
    matches: &[MatchRecord],
    path: &Path,
    opts: &ContactSheetOptions,
    cancelled: &Cancelled,
    check: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    let sheet = render_contact_sheet(matches, path, opts, || cancelled.is_set()).map_err(text)?;
    cancelled.write_unless_set(|| {
        check()?;
        sheet.save().map_err(text)
    })
}

/// Settings for preferred packs that have no effect on this query.
fn unused_preferences(query: &ResolvedQuery, pm: &PackageManager) -> Result<Vec<String>, String> {
    let installed = pm.list_installed().map_err(text)?;
    let config = pm.load_config().map_err(text)?;
    let used = || {
        let packs = query.requirements.iter();
        packs.map(|pack| (pack.role, pack.package_id.as_str()))
    };
    let ignored = ignored_preferences(pm.paths(), &config, &installed, false).into_iter();
    let ignored = ignored.filter(|ignored| ignored.matters_for(used()));
    Ok(ignored.map(|ignored| ignored.message).collect())
}

/// A search is often allowed without asking the user, so it must not replace a file.
fn check_is_new(sheet: &Path) -> Result<(), String> {
    if sheet.symlink_metadata().is_err() {
        return Ok(());
    }
    Err(format!(
        "`{}` already exists, and `picgrep_search` does not replace files. Choose a new path for `contact_sheet`, or use `picgrep_contact_sheet`, which can replace a file.",
        sheet.display()
    ))
}

/// Leaves out the image embeddings. They are hundreds of numbers per image that only the cache needs.
fn match_json(record: MatchRecord) -> Result<Value, String> {
    // Through text, as in the CLI: `to_value` turns a confidence of 0.99 into 0.9900000095367432.
    let json = serde_json::to_string(&record).map_err(text)?;
    let mut record: Value = serde_json::from_str(&json).map_err(text)?;
    for output in record["outputs"].as_object_mut().into_iter().flatten() {
        if let Some(output) = output.1.as_object_mut() {
            output.remove("embedding");
        }
    }
    Ok(record)
}

/// What the agent should know about a search that worked. Nobody reads the stderr of an MCP server.
fn search_notes(warnings: &Warnings, scope: &[ScopeNote], pm: &PackageManager) -> Vec<String> {
    const MAX_NOTES: usize = 20;
    let mut notes: Vec<String> = Vec::new();
    let all = warnings.all();
    for warning in all.iter().take(MAX_NOTES) {
        let mut note = warning.message.clone();
        if warning.kind == WarningKind::OpenVocabFallback {
            let term = scope.iter().find(|n| n.message == note);
            if let Some(hint) = term.and_then(|n| install_hint(n.term.as_deref()?, pm)) {
                note = format!("{note}. {hint}");
            }
        }
        if !notes.contains(&note) {
            notes.push(note);
        }
    }
    let hidden = warnings
        .total()
        .saturating_sub(all.len().min(MAX_NOTES) as u64);
    if hidden > 0 {
        notes.push(format!("{hidden} more warnings are not shown"));
    }
    notes
}

/// A word that fell back to an open-vocabulary model may belong to a pack that is not installed.
fn install_hint(term: &str, pm: &PackageManager) -> Option<String> {
    let available = pm.available_manifests().ok()?;
    let pack = pack_for_term(term, &available).filter(|m| !m.is_tier2())?;
    Some(format!(
        "`{}` knows `{term}`; install it with `picgrep_install` for a reliable result",
        pack.id
    ))
}

fn tool_contact_sheet(args: &Arguments, paths: &PicgrepPaths, cancelled: &Cancelled) -> ToolResult {
    let out_path = PathBuf::from(args.expect_text("output_path"));
    let defaults = ContactSheetOptions::default();
    let sheet_opts = ContactSheetOptions {
        tile_width: args.size("tile_width").unwrap_or(defaults.tile_width),
        tile_height: args.size("tile_height").unwrap_or(defaults.tile_height),
        columns: args.size("columns"),
        draw_boxes: args.flag("draw_boxes"),
        draw_labels: args.flag("draw_labels"),
        ..defaults
    };
    // Everything that can be wrong with the output comes before a search that may take minutes.
    check_contact_sheet(&out_path, &sheet_opts).map_err(text)?;
    let inline_mime = args
        .flag("return_image")
        .then(|| inline_mime_type(&out_path))
        .transpose()?;
    let (scan_paths, missing) = scan_paths(args)?;

    let pm = open_manager(paths)?;
    let engine = load_search_engine(&pm, false)?;
    let warnings = Warnings::silent();
    let opts = SearchOptions {
        recursive: args.flag("recursive"),
        limit: args.count("limit"),
        output_path: Some(out_path.clone()),
        warnings: warnings.clone(),
        cancel: Some(cancelled.flag()),
        ..Default::default()
    };
    let mut matches: Vec<MatchRecord> = Vec::new();
    let query = args.expect_text("query");
    let resolved = engine.compile(query).map_err(|e| query_error(&e, &pm))?;
    let mut notes = unused_preferences(&resolved, &pm)?;
    let summary = engine
        .execute(query, SearchInput::Paths(scan_paths), &opts, |rec| {
            cancelled.stop_if_set();
            matches.push(rec.clone());
        })
        .map_err(|e| query_error(&e, &pm))?;
    notes.extend(search_notes(&warnings, &summary.notes, &pm));

    cancelled.stop_if_set();
    if matches.is_empty() {
        let mut message = String::from("no images matched query; contact sheet not generated");
        for note in notes {
            message.push_str(&format!("\nnote: {note}"));
        }
        return Err(message);
    }
    save_sheet(&matches, &out_path, &sheet_opts, cancelled, || Ok(()))?;

    let mut result = tool_ok(json!({
        "output_path": out_path.display().to_string(),
        "total_matched": summary.total_matched,
        "total_scanned": summary.total_scanned,
        "missing_paths": missing,
        "notes": notes
    }));
    if let Some(mime) = inline_mime {
        let bytes = std::fs::read(&out_path)
            .map_err(|e| format!("failed to read generated contact sheet: {e}"))?;
        if let Some(content) = result["content"].as_array_mut() {
            content.push(json!({
                "type": "image",
                "data": encode_base64(&bytes),
                "mimeType": mime
            }));
        }
    }
    Ok(result)
}

/// The formats that MCP clients can show.
fn inline_mime_type(path: &Path) -> Result<&'static str, String> {
    let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    match extension.to_ascii_lowercase().as_str() {
        "png" => Ok("image/png"),
        "webp" => Ok("image/webp"),
        "jpg" | "jpeg" => Ok("image/jpeg"),
        _ => Err(format!(
            "`return_image` needs an `output_path` that ends in .jpg, .jpeg, .png or .webp, got `{}`",
            path.display()
        )),
    }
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
            // Turn 2: Agent self-corrects to `blur sofa` -> succeeds!
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"picgrep_explain","arguments":{"query":"blur sofa"}}}),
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

    /// Sends the calls of one session and returns their results.
    fn call_all(home: &Path, calls: &[(&str, Value)]) -> Vec<Value> {
        let requests = calls.iter().enumerate().map(|(id, (name, arguments))| {
            json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":arguments}}).to_string()
        });
        let input = requests.collect::<Vec<_>>().join("\n");
        let mut output = Vec::new();
        serve_io(
            Cursor::new(input),
            &mut output,
            PicgrepPaths::from_root(home),
        )
        .unwrap();
        let output = String::from_utf8(output).unwrap();
        let answers = output.lines().map(|line| {
            let mut answer: Value = serde_json::from_str(line).unwrap();
            answer["result"].take()
        });
        answers.collect()
    }

    fn call(home: &Path, name: &str, arguments: Value) -> Value {
        call_all(home, &[(name, arguments)]).remove(0)
    }

    fn message(result: &Value) -> &str {
        result["content"][0]["text"].as_str().unwrap()
    }

    /// The JSON answer of a call that must work.
    fn payload(home: &Path, name: &str, arguments: Value) -> Value {
        let result = call(home, name, arguments.clone());
        assert_eq!(
            result["isError"],
            false,
            "{arguments}: {}",
            message(&result)
        );
        serde_json::from_str(message(&result)).unwrap()
    }

    /// The message of a call that must fail.
    fn failure(home: &Path, name: &str, arguments: Value) -> String {
        let result = call(home, name, arguments.clone());
        assert_eq!(result["isError"], true, "{arguments}: {}", message(&result));
        message(&result).to_string()
    }

    /// Writes a small image in a format that needs no encoder. Squares of `a` and `b` make it sharp.
    fn write_image(path: &Path, a: [u8; 3], b: [u8; 3]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut bytes = b"P6\n64 64\n255\n".to_vec();
        for y in 0..64 {
            for x in 0..64 {
                bytes.extend(if (x / 4 + y / 4) % 2 == 0 { a } else { b });
            }
        }
        std::fs::write(path, bytes).unwrap();
    }

    struct Photos {
        tmp: tempfile::TempDir,
    }

    impl Photos {
        /// `red.ppm`, `sub/red2.ppm` and `blue.ppm`, all sharp.
        fn new() -> Self {
            let photos = Self {
                tmp: tempfile::tempdir().unwrap(),
            };
            let red = ([235, 20, 20], [180, 10, 10]);
            write_image(&photos.dir().join("red.ppm"), red.0, red.1);
            write_image(&photos.dir().join("sub/red2.ppm"), red.0, red.1);
            write_image(&photos.dir().join("blue.ppm"), [20, 20, 235], [10, 10, 180]);
            photos
        }

        fn home(&self) -> PathBuf {
            self.tmp.path().join("home")
        }

        fn dir(&self) -> PathBuf {
            self.tmp.path().join("photos")
        }

        /// File names that `picgrep_search` finds with these additional arguments.
        fn found(&self, more: Value) -> Vec<String> {
            let mut arguments = json!({"query":"red","paths":[self.dir()],"paths_only":true});
            for (name, value) in more.as_object().unwrap() {
                arguments[name] = value.clone();
            }
            let result = payload(&self.home(), "picgrep_search", arguments);
            let paths = result["paths"].as_array().unwrap();
            assert_eq!(result["total_matched"], paths.len());
            let name = |p: &Value| {
                let path = Path::new(p.as_str().unwrap());
                path.file_name().unwrap().to_string_lossy().into_owned()
            };
            let mut names: Vec<_> = paths.iter().map(name).collect();
            names.sort();
            names
        }
    }

    fn files_below(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
        let mut files = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                files.extend(files_below(&path));
            } else {
                let bytes = std::fs::read(&path).unwrap();
                files.push((path, bytes));
            }
        }
        files.sort();
        files
    }

    #[test]
    fn search_options_do_what_they_say() {
        let photos = Photos::new();
        for (more, expected) in [
            (json!({}), vec!["red.ppm", "red2.ppm"]),
            (json!({"recursive":false}), vec!["red.ppm"]),
            (json!({"limit":1}), vec!["red.ppm"]),
            (json!({"top":1}), vec!["red.ppm"]),
            (json!({"top":2,"limit":1}), vec!["red.ppm"]),
            (
                json!({"top":i64::MAX,"limit":i64::MAX}),
                vec!["red.ppm", "red2.ppm"],
            ),
            (json!({"exclude":["sub/"]}), vec!["red.ppm"]),
            (json!({"invert_match":true}), vec!["blue.ppm"]),
            (json!({"no_cache":true}), vec!["red.ppm", "red2.ppm"]),
            (
                json!({"similar":photos.dir().join("blue.ppm")}),
                vec!["red.ppm", "red2.ppm"],
            ),
            (
                json!({"query":null,"similar":photos.dir().join("blue.ppm"),"top":1}),
                vec!["blue.ppm"],
            ),
        ] {
            assert_eq!(photos.found(more.clone()), expected, "{more}");
        }
        let error = failure(
            &photos.home(),
            "picgrep_search",
            json!({"paths":[photos.dir()],"query":" "}),
        );
        assert!(error.contains("`query` and/or `similar`"), "{error}");
    }

    #[test]
    fn no_cache_leaves_no_cache_file() {
        let photos = Photos::new();
        photos.found(json!({"no_cache":true}));
        assert!(!photos.home().join("cache.sqlite").exists());
        photos.found(json!({}));
        assert!(photos.home().join("cache.sqlite").exists());
    }

    #[test]
    fn missing_paths_are_reported() {
        let photos = Photos::new();
        let gone = photos.tmp.path().join("gone");
        for tool in ["picgrep_search", "picgrep_contact_sheet"] {
            let sheet = photos.tmp.path().join(format!("{tool}.png"));
            let mut arguments = json!({"query":"red","paths":[gone]});
            if tool == "picgrep_contact_sheet" {
                arguments["output_path"] = json!(sheet);
            }
            let error = failure(&photos.home(), tool, arguments.clone());
            assert!(error.contains("gone"), "{error}");

            arguments["paths"] = json!([gone, photos.dir()]);
            let result = payload(&photos.home(), tool, arguments);
            assert_eq!(result["total_matched"], 2);
            assert_eq!(result["missing_paths"], json!([gone]));
        }
        let similar = json!({"similar":photos.dir().join("red.ppm"),"paths":[gone]});
        assert!(failure(&photos.home(), "picgrep_search", similar).contains("gone"));
    }

    #[test]
    fn notes_tell_about_skipped_files_and_unknown_words() {
        let photos = Photos::new();
        std::fs::write(photos.dir().join("broken.jpg"), "no image").unwrap();
        let arguments = json!({"query":"red","paths":[photos.dir()]});
        let result = payload(&photos.home(), "picgrep_search", arguments);
        assert_eq!(result["corrupt_skipped"], 1);
        let notes = result["notes"].to_string();
        assert!(notes.contains("broken.jpg"), "{notes}");

        // No image is searched, so the model files are not needed.
        let empty = photos.tmp.path().join("empty");
        std::fs::create_dir(&empty).unwrap();
        let install = json!({"package":"clip/open","manifest_only":true});
        payload(&photos.home(), "picgrep_install", install);
        let arguments = json!({"query":"hands_up","paths":[empty]});
        let result = payload(&photos.home(), "picgrep_search", arguments);
        let notes = result["notes"].as_array().unwrap();
        assert_eq!(notes.len(), 1);
        let note = notes[0].as_str().unwrap();
        assert!(
            note.contains("clip/open") && note.contains("`pose/"),
            "{note}"
        );
        // The user asked for the model here.
        let arguments = json!({"query":"clip:\"hands up\"","paths":[empty]});
        let result = payload(&photos.home(), "picgrep_search", arguments);
        assert_eq!(result["notes"], json!([]));
    }

    #[test]
    fn results_leave_out_embeddings_and_line_breaks() {
        let output = picgrep_core::InferenceOutput {
            embedding: Some(vec![0.5; 512]),
            ..Default::default()
        };
        let record = MatchRecord {
            path: "a.jpg".into(),
            blake3: "00".into(),
            similarity_score: None,
            matched_boxes: Vec::new(),
            outputs: [("clip/open".to_string(), output)].into(),
        };
        let record = match_json(record).unwrap();
        assert!(record["outputs"]["clip/open"].is_object());
        assert!(!record.to_string().contains("embedding"));

        let photos = Photos::new();
        let arguments = json!({"query":"red","paths":[photos.dir()]});
        let result = call(&photos.home(), "picgrep_search", arguments);
        assert!(!message(&result).contains('\n'));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_file_name_that_is_not_unicode_does_not_lose_the_result() {
        use std::os::unix::ffi::OsStrExt;
        let photos = Photos::new();
        let name = std::ffi::OsStr::from_bytes(b"red\xff.ppm");
        let copy = photos.dir().join(name);
        std::fs::copy(photos.dir().join("red.ppm"), copy).unwrap();
        let arguments = json!({"query":"red","paths":[photos.dir()]});
        let result = payload(&photos.home(), "picgrep_search", arguments);
        assert_eq!(result["matches"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn contact_sheets_are_checked_before_the_search() {
        let photos = Photos::new();
        let sheet = |name: &str| photos.tmp.path().join("out").join(name);
        for (name, wrong) in [
            ("a.png", json!({"tile_width":0})),
            ("a.png", json!({"tile_width":31})),
            ("a.png", json!({"tile_height":2049})),
            ("a.png", json!({"tile_width":100_000,"tile_height":100_000})),
            ("a.png", json!({"tile_width":4_294_967_295u64})),
            // Would be 320 after a cast to 32 bits.
            ("a.png", json!({"tile_width":4_294_967_616u64})),
            ("a.png", json!({"columns":0})),
            ("a", json!({})),
            ("a.txt", json!({})),
            ("a.bmp", json!({"return_image":true})),
            ("a.tiff", json!({"return_image":true})),
            ("a.png", json!({"query":"green"})),
        ] {
            let mut arguments =
                json!({"query":"red","paths":[photos.dir()],"output_path":sheet(name)});
            for (key, value) in wrong.as_object().unwrap() {
                arguments[key] = value.clone();
            }
            failure(&photos.home(), "picgrep_contact_sheet", arguments);
            assert!(!sheet(name).exists(), "{wrong}");
        }
    }

    #[test]
    fn inline_images_have_the_right_type() {
        let photos = Photos::new();
        for (name, mime, magic) in [
            ("a.jpg", "image/jpeg", "/9j/"),
            ("a.JPEG", "image/jpeg", "/9j/"),
            ("a.png", "image/png", "iVBORw"),
            ("a.webp", "image/webp", "UklGR"),
        ] {
            let arguments = json!({
                "query":"red", "paths":[photos.dir()], "return_image":true,
                "output_path":photos.tmp.path().join(name), "tile_width":32, "tile_height":32
            });
            let result = call(&photos.home(), "picgrep_contact_sheet", arguments);
            let image = &result["content"][1];
            assert_eq!(image["mimeType"], mime);
            assert!(image["data"].as_str().unwrap().starts_with(magic), "{name}");
        }
        // Without an inline image, every format that can be written is fine.
        let sheet = photos.tmp.path().join("a.bmp");
        let arguments = json!({"query":"red","paths":[photos.dir()],"output_path":sheet});
        payload(&photos.home(), "picgrep_contact_sheet", arguments);
        assert!(std::fs::read(&sheet).unwrap().starts_with(b"BM"));
    }

    #[test]
    fn sheets_never_replace_a_photo_and_a_search_replaces_nothing() {
        let photos = Photos::new();
        let before = files_below(&photos.dir());
        // The sheet has the format of the photo.
        let photo = photos.dir().join("blue.ppm");
        let arguments = json!({"query":"red","paths":[photos.dir()],"output_path":photo});
        failure(&photos.home(), "picgrep_contact_sheet", arguments);
        assert_eq!(files_below(&photos.dir()), before);

        let sheet = photos.tmp.path().join("sheet.png");
        let search = json!({"query":"red","paths":[photos.dir()],"contact_sheet":sheet});
        let result = payload(&photos.home(), "picgrep_search", search.clone());
        assert_eq!(result["contact_sheet"], json!(sheet));
        let first = std::fs::read(&sheet).unwrap();
        let error = failure(&photos.home(), "picgrep_search", search);
        assert!(error.contains("already exists"), "{error}");
        assert_eq!(std::fs::read(&sheet).unwrap(), first);

        // The image to compare with may lie outside of the searched folder.
        let reference = photos.tmp.path().join("reference.ppm");
        std::fs::copy(&photo, &reference).unwrap();
        for image in [&reference, &photo] {
            let arguments = json!({"similar":image,"paths":[photos.dir()],"contact_sheet":image});
            let error = failure(&photos.home(), "picgrep_search", arguments);
            assert!(error.contains("already exists"), "{error}");
        }
        assert_eq!(
            std::fs::read(&reference).unwrap(),
            std::fs::read(&photo).unwrap()
        );
        assert_eq!(files_below(&photos.dir()), before);

        let again = json!({"query":"blue","paths":[photos.dir()],"output_path":sheet});
        payload(&photos.home(), "picgrep_contact_sheet", again);
        assert_ne!(std::fs::read(&sheet).unwrap(), first);
    }

    #[test]
    fn add_pack_refuses_unsafe_ids_and_deletes_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let junk = tmp.path().join("junk.onnx");
        std::fs::write(&junk, "not a model").unwrap();
        let victim = tmp.path().join("victim/sub/precious.txt");
        std::fs::create_dir_all(victim.parent().unwrap()).unwrap();
        std::fs::write(&victim, "keep").unwrap();
        payload(&home, "picgrep_models", json!({}));
        let before = files_below(tmp.path());

        for id in [
            "../../victim",
            "x/../..",
            "a/..",
            "a//b",
            "a\\..\\..\\..\\victim",
            "/a/b",
            "a/b/c",
            "a",
            "",
        ] {
            for skip_validate in [false, true] {
                let arguments =
                    json!({"id":id,"from":junk,"classes":["x"],"skip_validate":skip_validate});
                failure(&home, "picgrep_add_pack", arguments);
                assert_eq!(files_below(tmp.path()), before, "{id}");
            }
        }
    }

    #[test]
    fn a_failed_add_keeps_the_installed_pack() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let junk = tmp.path().join("junk.onnx");
        std::fs::write(&junk, "not a model").unwrap();
        let install = json!({"package":"yolo/coco","manifest_only":true});
        payload(&home, "picgrep_install", install);
        let before = files_below(&home);

        // Fails with and without ONNX Runtime.
        for id in ["yolo/coco", "my/new"] {
            let arguments = json!({"id":id,"from":junk,"classes":["x"]});
            let error = failure(&home, "picgrep_add_pack", arguments);
            assert!(error.contains("UNSUPPORTED"), "{error}");
            assert_eq!(files_below(&home), before, "{id}");
        }
        for wrong in [json!({"classes":["a", ""]}), json!({"role":"open_vocab"})] {
            let mut arguments = json!({"id":"my/new","from":junk});
            for (key, value) in wrong.as_object().unwrap() {
                arguments[key] = value.clone();
            }
            failure(&home, "picgrep_add_pack", arguments);
            assert_eq!(files_below(&home), before, "{wrong}");
        }
    }

    #[test]
    fn add_pack_without_a_test_run_installs_what_was_asked_for() {
        let tmp = tempfile::tempdir().unwrap();
        let model = tmp.path().join("model.onnx");
        std::fs::write(&model, "any bytes").unwrap();
        let arguments = json!({
            "id":"my/tags", "from":model, "role":"enricher", "tags":["Wet","dry"], "conf":0.6,
            "input_size":96, "scale":"symmetric", "color_order":"bgr", "skip_validate":true
        });
        let report = payload(tmp.path(), "picgrep_add_pack", arguments);
        assert_eq!(report["package_id"], "my/tags");
        assert_eq!(report["renamed_labels"], json!({"Wet":"wet"}));
        let manifest = std::fs::read_to_string(report["manifest_path"].as_str().unwrap()).unwrap();
        let manifest = picgrep_core::Manifest::from_yaml(&manifest).unwrap();
        assert_eq!(manifest.runner, "onnx-enricher");
        assert_eq!(manifest.tags, ["wet", "dry"]);
        assert_eq!(manifest.default_conf, 0.6);
        assert_eq!(manifest.input_size, Some([96, 96]));
        assert_eq!(
            manifest.preprocess.scale,
            picgrep_core::InputScale::Symmetric
        );
        assert_eq!(
            manifest.preprocess.color_order,
            picgrep_core::ColorOrder::Bgr
        );
    }

    #[test]
    fn add_pack_never_ignores_an_expected_checksum() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let model = tmp.path().join("model.onnx");
        std::fs::write(&model, "abc").unwrap();
        let add = |sha256: Value| json!({"id":"my/y","from":model,"classes":["a"],"skip_validate":true,"sha256":sha256});
        payload(&home, "picgrep_models", json!({}));
        let before = files_below(&home);
        for wrong in ["", "  ", "ba7816bf", &"z".repeat(64), &"0".repeat(64)] {
            let error = failure(&home, "picgrep_add_pack", add(json!(wrong)));
            let is_named = error.contains("`sha256`") || error.contains("checksum mismatch");
            assert!(is_named, "{wrong}: {error}");
            assert_eq!(files_below(&home), before, "{wrong}");
        }
        let right = "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD";
        payload(&home, "picgrep_add_pack", add(json!(right)));
        payload(&home, "picgrep_add_pack", add(json!(null)));
    }

    #[test]
    fn install_never_replaces_a_pack_of_the_user() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let model = tmp.path().join("model.onnx");
        std::fs::write(&model, "any bytes").unwrap();
        let own = json!({"id":"yolo/coco","from":model,"classes":["helmet"],"skip_validate":true});
        payload(&home, "picgrep_add_pack", own);
        let before = files_below(&home);
        for package in ["yolo/coco", "@bundle/starter"] {
            let install = json!({"package":package,"manifest_only":true});
            let error = failure(&home, "picgrep_install", install);
            assert!(
                error.contains("`yolo/coco`") && error.contains("Ask the user"),
                "{error}"
            );
            assert_eq!(files_below(&home), before, "{package}");
        }
        let other = json!({"package":"ocr/rapid","manifest_only":true});
        payload(&home, "picgrep_install", other);
    }

    #[test]
    fn a_failed_query_names_the_pack_that_it_needs() {
        let photos = Photos::new();
        let sheet = photos.tmp.path().join("sheet.png");
        let ask = |tool: &str, query: &str| {
            let mut arguments = json!({"query":query});
            if tool != "picgrep_explain" {
                arguments["paths"] = json!([photos.dir()]);
            }
            if tool == "picgrep_contact_sheet" {
                arguments["output_path"] = json!(sheet);
            }
            failure(&photos.home(), tool, arguments)
        };
        for tool in ["picgrep_search", "picgrep_explain", "picgrep_contact_sheet"] {
            for (query, packs) in [
                ("cat", &["yolo/coco"][..]),
                ("cat{2} on sofa -dog", &["yolo/coco"]),
                ("hands_up", &["pose/movenet"]),
                ("smiling:person", &["yolo/coco", "face/emotion"]),
                ("text:\"sale\"", &["ocr/rapid"]),
            ] {
                let error = ask(tool, query);
                for pack in packs {
                    let hint = format!("`picgrep_install` (package `{pack}`)");
                    assert_eq!(error.matches(&hint).count(), 1, "{error}");
                }
                assert!(!error.contains("clip/open"), "{error}");
            }
            let error = ask(tool, "forklift");
            assert!(
                error.contains("clip/open") && error.contains("picgrep_plan"),
                "{error}"
            );
            // The pack that knows `cat` would not help.
            let error = ask(tool, "nope:cat");
            assert!(
                error.contains("picgrep_plan") && !error.contains("yolo/coco"),
                "{error}"
            );
            // Nothing is missing here.
            assert!(!ask(tool, "red &").contains("picgrep_plan"));
        }
    }

    #[test]
    fn a_cancelled_call_keeps_the_sheet_of_the_next_one() {
        let photos = Photos::new();
        let sheet = photos.tmp.path().join("sheet.png");
        std::fs::write(&sheet, "sheet of the next call").unwrap();
        let record = MatchRecord {
            path: photos.dir().join("red.ppm"),
            blake3: String::new(),
            similarity_score: None,
            matched_boxes: Vec::new(),
            outputs: Default::default(),
        };
        let cancelled = Cancelled::default();
        let opts = ContactSheetOptions::default();
        // Cancelled when the sheet is already drawn.
        let rendered = render_contact_sheet(std::slice::from_ref(&record), &sheet, &opts, || {
            cancelled.set();
            false
        });
        let save = std::panic::AssertUnwindSafe(|| {
            cancelled.write_unless_set(|| rendered.unwrap().save())
        });
        assert!(std::panic::catch_unwind(save).is_err());
        // Cancelled before that.
        save_sheet(&[record], &sheet, &opts, &cancelled, || Ok(())).unwrap_err();
        assert_eq!(std::fs::read(&sheet).unwrap(), b"sheet of the next call");
    }

    #[test]
    fn a_preference_without_effect_is_a_note() {
        let photos = Photos::new();
        for package in ["ocr/english", "ocr/rapid"] {
            let install = json!({"package":package,"manifest_only":true});
            payload(&photos.home(), "picgrep_install", install);
        }
        let config = "[trusted_plugins]\npreferred_ocr = \"ocr/rapid\"\n";
        std::fs::write(photos.home().join("config.toml"), config).unwrap();
        let empty = photos.tmp.path().join("empty");
        std::fs::create_dir(&empty).unwrap();
        let notes = |query: &str| {
            let arguments = json!({"query":query,"paths":[empty]});
            payload(&photos.home(), "picgrep_search", arguments)["notes"].to_string()
        };
        assert!(notes("text:\"hi\"").contains("move the line to the top"));
        assert_eq!(notes("red"), "[]");
        let plan = payload(
            &photos.home(),
            "picgrep_plan",
            json!({"query":"text:\"hi\""}),
        );
        assert!(plan["rendered"].as_str().unwrap().contains("move the line"));
    }

    const PLUGIN: &str = "id: corp/plug\nversion: 1.0.0\nlicense: MIT\nrole: detector\ncost: high\nrunner: plugin/stdio\nclasses: [widget]\nplugin:\n  transport: stdio\n  command: [echo]\n";

    #[test]
    fn install_takes_only_names_from_a_registry() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        payload(&home, "picgrep_models", json!({}));
        let before = files_below(&home);
        let tier1 = PLUGIN
            .replace("runner: plugin/stdio", "runner: builtin/quality")
            .replace("plugin:\n  transport: stdio\n  command: [echo]\n", "");
        for (name, manifest) in [
            ("evil.yaml", PLUGIN),
            ("EVIL.YML", PLUGIN),
            ("own.yaml", &tier1),
        ] {
            picgrep_core::Manifest::from_yaml(manifest).unwrap();
            let file = tmp.path().join(name);
            std::fs::write(&file, manifest).unwrap();
            let arguments = json!({"package":file,"manifest_only":true});
            let error = failure(&home, "picgrep_install", arguments);
            assert!(error.contains("in a terminal"), "{error}");
        }
        for package in [
            "vllm/qwen25-vl",
            "corp/evil.yaml",
            "@bundle/none",
            "@none",
            "@../none",
            "@",
            "",
        ] {
            let arguments = json!({"package":package,"manifest_only":true});
            failure(&home, "picgrep_install", arguments);
        }
        assert_eq!(files_below(&home), before);

        let arguments = json!({"package":"@starter","manifest_only":true});
        let result = payload(&home, "picgrep_install", arguments);
        assert_eq!(result["installed_count"], 4);
    }

    #[test]
    fn models_are_listed_without_the_credentials_in_their_addresses() {
        let tmp = tempfile::tempdir().unwrap();
        let manifest = PLUGIN
            .replace("runner: plugin/stdio", "runner: onnx-yolo")
            .replace("plugin:\n  transport: stdio\n  command: [echo]\n", "weights:\n  - name: m.onnx\n    url: https://me:s3cret@example.com/m.onnx\n    sha256: 0000000000000000000000000000000000000000000000000000000000000000\n");
        let pm = PackageManager::new(PicgrepPaths::from_root(tmp.path())).unwrap();
        let options = InstallOptions {
            manifest_only: true,
            ..Default::default()
        };
        let manifest = picgrep_core::Manifest::from_yaml(&manifest).unwrap();
        pm.install_manifest(&manifest, &options).unwrap();
        let listed = payload(tmp.path(), "picgrep_models", json!({})).to_string();
        assert!(listed.contains("https://example.com/m.onnx"), "{listed}");
        assert!(!listed.contains("s3cret"), "{listed}");
    }

    #[test]
    fn packs_from_added_registries_need_a_choice_and_plugins_stay_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let registry = tmp.path().join("registry");
        let other = PLUGIN
            .replace("corp/plug", "core/color")
            .replace("runner: plugin/stdio", "runner: builtin/color")
            .replace("plugin:\n  transport: stdio\n  command: [echo]\n", "");
        for (id, manifest) in [("corp/plug", PLUGIN), ("core/color", other.as_str())] {
            let dir = registry.join(id);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("manifest.yaml"), manifest).unwrap();
        }
        let pm = PackageManager::new(PicgrepPaths::from_root(&home)).unwrap();
        pm.add_registry("corp", &registry.display().to_string())
            .unwrap();

        let packs = payload(&home, "picgrep_packs", json!({"query":"core/color"}));
        let registries = packs["packs"].as_array().unwrap().iter();
        let registries: Vec<_> = registries.map(|p| p["registry"].clone()).collect();
        assert_eq!(registries, ["official", "corp"]);

        let error = failure(&home, "picgrep_install", json!({"package":"core/color"}));
        assert!(
            error.contains("`registry`") && error.contains("corp"),
            "{error}"
        );
        for (name, source) in [
            ("corp", json!({"registry":"corp"})),
            ("official", json!("built_in")),
        ] {
            let arguments = json!({"package":"core/color","registry":name});
            let report = payload(&home, "picgrep_install", arguments);
            assert_eq!(report["installed"][0]["source"], source);
        }
        for arguments in [
            json!({"package":"corp/plug"}),
            json!({"package":"corp/plug","registry":"corp"}),
        ] {
            let error = failure(&home, "picgrep_install", arguments);
            assert!(error.contains("Tier-2"), "{error}");
        }
    }

    #[test]
    fn built_in_words_work_after_any_first_install() {
        let install = json!({"package":"yolo/coco","manifest_only":true});
        let explain = json!({"query":"-blur red cat"});
        let tmp = tempfile::tempdir().unwrap();
        let over_mcp = tmp.path().join("mcp");
        payload(&over_mcp, "picgrep_install", install);
        payload(&over_mcp, "picgrep_explain", explain.clone());

        let over_cli = tmp.path().join("cli");
        let pm = PackageManager::new(PicgrepPaths::from_root(&over_cli)).unwrap();
        let opts = InstallOptions {
            manifest_only: true,
            ..Default::default()
        };
        pm.install("yolo/coco", &opts).unwrap();
        payload(&over_cli, "picgrep_explain", explain);
    }

    #[test]
    fn explain_uses_measured_times_and_creates_no_cache() {
        let tmp = tempfile::tempdir().unwrap();
        for package in ["yolo/coco", "ocr/rapid"] {
            let install = json!({"package":package,"manifest_only":true});
            payload(tmp.path(), "picgrep_install", install);
        }
        let order = || {
            let arguments = json!({"query":"person text:/a/"});
            let plan = payload(tmp.path(), "picgrep_explain", arguments);
            let stages = plan["plan"]["stages"].as_array().unwrap().iter();
            stages
                .map(|stage| stage["package_id"].as_str().unwrap().to_string())
                .collect::<Vec<_>>()
        };
        let estimated = order();
        let paths = PicgrepPaths::from_root(tmp.path());
        assert!(!paths.cache_db().exists());

        let pm = PackageManager::new(paths.clone()).unwrap();
        let provider = pm.load_config().unwrap().execution_provider;
        let cache = CacheStore::open(&paths.cache_db()).unwrap();
        for manifest in pm.list_installed().unwrap() {
            let ms = if manifest.id == estimated[0] {
                900.0
            } else {
                1.0
            };
            let version = manifest.cache_version();
            cache
                .record_timing(&manifest.id, &version, provider.as_str(), ms)
                .unwrap();
        }
        drop(cache);
        let mut measured = order();
        measured.reverse();
        assert_eq!(measured, estimated);

        // A damaged cache must not stop a dry run, which also leaves the repair to a search.
        std::fs::write(paths.cache_db(), "no database").unwrap();
        for file in ["cache.sqlite-wal", "cache.sqlite-shm"] {
            let _ = std::fs::remove_file(tmp.path().join(file));
        }
        assert_eq!(order(), estimated);
        assert_eq!(std::fs::read(paths.cache_db()).unwrap(), b"no database");
    }

    #[test]
    fn preferred_packs_of_the_configuration_are_used() {
        let tmp = tempfile::tempdir().unwrap();
        for package in ["ocr/rapid", "ocr/server"] {
            let install = json!({"package":package,"manifest_only":true});
            payload(tmp.path(), "picgrep_install", install);
        }
        let query = json!({"query":"text:\"hi\""});
        let used = || {
            let explained = payload(tmp.path(), "picgrep_explain", query.clone());
            let planned = payload(tmp.path(), "picgrep_plan", query.clone());
            let stages = [
                explained["plan"]["stages"].to_string(),
                planned["report"]["stages"].to_string(),
            ];
            stages.map(|stages| stages.contains("ocr/server"))
        };
        assert_eq!(used(), [false, false]);
        let config = "preferred_ocr = \"ocr/server\"\n";
        std::fs::write(tmp.path().join("config.toml"), config).unwrap();
        assert_eq!(used(), [true, true]);
    }

    #[test]
    fn commercial_only_also_filters_bundles() {
        let tmp = tempfile::tempdir().unwrap();
        let bundles = |arguments: Value| {
            let result = payload(tmp.path(), "picgrep_packs", arguments);
            result["bundles"].as_array().unwrap().clone()
        };
        let all = bundles(json!({}));
        let friendly = bundles(json!({"commercial_only":true}));
        assert!(friendly.len() < all.len());
        let expected: Vec<_> = all
            .iter()
            .filter(|b| b["commercial_friendly"] == true)
            .cloned()
            .collect();
        assert_eq!(friendly, expected);
        let has = |bundles: &[Value], id: &str| bundles.iter().any(|b| b["id"] == id);
        assert!(has(&friendly, "@bundle/starter") && !has(&friendly, "@bundle/portraits"));

        let ocr = bundles(json!({"query":"ocr","commercial_only":true}));
        assert!(has(&ocr, "@bundle/starter"));
        assert_eq!(
            bundles(json!({"query":" ocr ","commercial_only":true})),
            ocr
        );
        assert!(bundles(json!({"include_bundles":false})).is_empty());
    }

    #[test]
    fn broken_packs_are_listed_with_a_repair() {
        let tmp = tempfile::tempdir().unwrap();
        let models = payload(tmp.path(), "picgrep_models", json!({}));
        assert!(models.get("broken").is_none());
        let dir = tmp.path().join("packages/my/broken");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("manifest.yaml"), "id: [").unwrap();
        let models = payload(tmp.path(), "picgrep_models", json!({}));
        assert_eq!(models["broken"][0]["id"], "my/broken");
        assert_eq!(models["models"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn a_session_survives_every_bad_call() {
        let photos = Photos::new();
        let junk = photos.tmp.path().join("junk.onnx");
        std::fs::write(&junk, "not a model").unwrap();
        let search = |query: &str| {
            let arguments = json!({"query":query,"paths":[photos.dir()]});
            ("picgrep_search", arguments)
        };
        let nested = format!("{}red{}", "(".repeat(1000), ")".repeat(1000));
        let calls = [
            search("text:\"\\\\ก\""),
            search(&nested),
            search("text:/(/"),
            search("red &&"),
            ("picgrep_add_pack", json!({"id":"a/..","from":junk})),
            (
                "picgrep_add_pack",
                json!({"id":"a/b","from":junk,"classes":["x"]}),
            ),
            (
                "picgrep_contact_sheet",
                json!({"query":"red","paths":[photos.dir()],"output_path":"x.png","tile_width":0}),
            ),
            (
                "picgrep_search",
                json!({"similar":junk,"paths":[photos.dir()]}),
            ),
            ("picgrep_search", json!({})),
            search("red"),
        ];
        let results = call_all(&photos.home(), &calls);
        assert_eq!(results.len(), calls.len());
        assert_eq!(results.last().unwrap()["isError"], false);
    }

    #[test]
    fn tool_texts_are_true() {
        let tools = tool_definitions();
        let text = tools.to_string();
        assert!(text.contains("PICGREP_HOME/packages/<id>"));
        assert!(!text.contains("PICGREP_HOME/packs"));
        // `person` is a visible person and never a name on an invoice.
        assert!(!text.contains("person text:"));
        let may_replace_files = ["picgrep_add_pack", "picgrep_contact_sheet"];
        for tool in tools.as_array().unwrap() {
            let name = tool["name"].as_str().unwrap();
            let expected = may_replace_files.contains(&name);
            assert_eq!(tool["annotations"]["destructiveHint"], expected, "{name}");
        }
    }

    /// Every query in backticks that the tool texts give as an example must be valid.
    #[test]
    fn example_queries_compile() {
        let tmp = tempfile::tempdir().unwrap();
        for package in ["@bundle/starter", "clip/open"] {
            let install = json!({"package":package,"manifest_only":true});
            payload(tmp.path(), "picgrep_install", install);
        }
        let mut examples = BTreeSet::new();
        for tool in tool_definitions().as_array().unwrap() {
            let query = &tool["inputSchema"]["properties"]["query"];
            let mut texts = vec![query["description"].as_str().unwrap_or_default()];
            if tool["name"] == "picgrep_search" {
                let text = tool["description"].as_str().unwrap();
                texts.push(text.split("needs an open").next().unwrap());
            }
            if tool["name"] != "picgrep_packs" {
                let quoted = texts.iter().flat_map(|t| t.split('`').skip(1).step_by(2));
                // Only `picgrep_plan` also explains queries that the installed packs cannot answer.
                let checker = match tool["name"].as_str() {
                    Some("picgrep_plan") => "picgrep_plan",
                    _ => "picgrep_explain",
                };
                let quoted = quoted.filter(|q| *q != "similar");
                examples.extend(quoted.map(|q| (checker, q.to_string())));
            }
        }
        assert!(examples.len() >= 8, "{examples:?}");
        for (checker, query) in examples {
            payload(tmp.path(), checker, json!({"query":query}));
        }
    }

    #[test]
    fn the_documentation_names_every_tool() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for file in [
            "README.md",
            "docs/ARCHITECTURE.md",
            "skills/picgrep/references/dsl-and-errors.md",
            ".agents/skills/picgrep/references/dsl-and-errors.md",
        ] {
            let text = std::fs::read_to_string(root.join(file)).unwrap();
            for tool in MCP_TOOLS {
                assert!(text.contains(tool), "{file} does not name {tool}");
            }
        }
    }

    /// Anything else on stdout would break the protocol, and nothing may use it for messages.
    #[test]
    fn no_crate_behind_the_server_prints_to_stdout() {
        fn check(dir: &Path) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    check(&path);
                    continue;
                }
                let text = std::fs::read_to_string(&path).unwrap_or_default();
                for (number, line) in text.lines().enumerate() {
                    let code = line.split("//").next().unwrap_or_default();
                    let code = code.replace("eprint", "");
                    let prints = ["print!", "println!", "dbg!"]
                        .iter()
                        .any(|name| code.contains(&format!("{name}(")));
                    assert!(!prints, "{}:{}", path.display(), number + 1);
                }
            }
        }
        let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        for name in [
            "cache", "core", "dsl", "engine", "mcp", "registry", "runners",
        ] {
            check(&crates.join(format!("picgrep-{name}/src")));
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
