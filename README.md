# picgrep

**Deterministic, Pluggable-Model Vision Grep CLI in Rust.**

`picgrep` is a single-binary, Unix-first CLI for searching and filtering local image collections using a concise regex-like scene query DSL, deterministic normalized bounding-box evaluation, a manifest-driven model package manager (Tier-1 Zero-Code ONNX + Tier-2 Isolated Plugins), version-pinned SQLite WAL caching, manifest-driven interactive TUI autocomplete, contact sheet rendering, and an MCP server for AI coding agents.

---

## Key Features

- **Deterministic Scene Query DSL**: Exact quantifiers (`cat{2} on sofa`), strict negation (`-dog`, `-(cat | dog)`), 8 spatial relations (`on`, `in`, `inside`, `near`, `left-of`, `right-of`, `above`, `below`), 9 frame anchors (`@top`, `@center`, `@top-right`, ...), attributes (`red mug`, `smiling:person`), image tags (`-blur`, `dark`), OCR (`text:"Error 500"`, `text:/INV-\d+/`), package namespaces (`factory:box`), per-term confidence (`cat~0.7`), and Rust-compiler-style diagnostics.
- **Model Package Manager**: `search`, `install`, `install @bundle/<name>`, `remove`, `models`, `vocab`, `registry add`, with strict SHA-256 verification into a deduplicated content-addressed weights store (`~/.picgrep/weights/<sha256>.onnx`) and `--commercial-only` license safety.
- **Cost-Based Short-Circuiting & Version-Pinned Cache**: Orders model stages strictly cheapest-first (`very_low -> low -> medium -> high`) using 3-valued logic (`True`/`False`/`Unknown`) to skip expensive models on rejected images, backed by SQLite WAL (`rusqlite`) + LZ4-compressed `postcard` blobs keyed by `(blake3_hash, package_id, package_version, conf_floor)`.
- **Unix-First & AI-Agent Ready**: `-r`, `-l`, `-v`, `-c`, `--json`, `--jsonl`, `--limit N`, stdin path piping, `--explain`, `--contact-sheet out.jpg`, standard `grep` exit codes (`0` match, `1` no match, `2` error), interactive TUI (`picgrep -i`), and MCP stdio server (`picgrep mcp`).

---

## Build & Install

```bash
cargo build --release --workspace
# Binary: target/release/picgrep (or target/release/picgrep.exe on Windows)

# Optional hardware Execution Provider features for ONNX Runtime:
# cargo build --release -p picgrep-cli --features picgrep-runners/cuda
# cargo build --release -p picgrep-cli --features picgrep-runners/coreml
# cargo build --release -p picgrep-cli --features picgrep-runners/directml
```

---

## CLI Reference

### Querying Images
```bash
# Built-in heuristics (core/quality & core/color auto-bootstrap on first run)
picgrep "-blur red" ./photos
picgrep -r -c "-dark sharp" ./dataset

# Exact counts, spatial relations, negation, anchors, OCR
picgrep -r "cat{2} on sofa -dog" ./album
picgrep -r 'text:/INV-\d+/ @top-right' ./receipts
picgrep -r "red mug left-of laptop @center" ./desk

# Unix piping, JSON/JSONL, limits, explainability, and contact sheets
find ./screenshots -name "*.png" | picgrep --jsonl 'text:"Error 500"'
picgrep -r --explain "-blur cat~0.7 on couch" ./dataset
picgrep -r --limit 16 --contact-sheet review.jpg "cat on sofa" ./dataset
picgrep -r -v "blur" ./dataset          # invert match
picgrep -r --no-cache "sharp" ./dataset # bypass cache
```

### Exit Codes
| Code | Meaning |
|------|---------|
| `0` | At least one matching image found (or subcommand succeeded) |
| `1` | Zero matching images found |
| `2` | Syntax error, static scope error, or runtime/system error |

### Package, Registry & Cache Management
```bash
picgrep search yolo
picgrep install core/quality
picgrep install @bundle/starter --commercial-only
picgrep models
picgrep vocab
picgrep remove clip/open

picgrep registry add corp /path/to/private-registry
picgrep registry list

picgrep cache stats
picgrep cache clear
picgrep cache clear --package yolo/coco

picgrep trust custom/grounding-dino     # explicit confirmation for Tier-2 plugins
picgrep doctor                          # inspect ONNX Runtime version, EPs & installed weights
picgrep plan "-blur red mug near forklift"  # check required packs, install cmds & where vLLM is needed
picgrep plan --json "-blur cat on sofa" # machine-readable plan for CI / AI Agents
picgrep -i ./dataset                    # interactive manifest-driven TUI
picgrep mcp                             # MCP JSON-RPC 2.0 stdio server
```

---

## Scene Query DSL Cheat Sheet

| Feature | Syntax Examples |
|---------|----------------|
| **Quantifiers** | `cat?` (0–1), `cat+` (≥1), `cat*` (≥0), `cat{2}` (exact 2), `cat{1,3}` (1–3), `cat{2,}` (≥2) |
| **Boolean Logic** | OR: `cat \| dog` · AND: `cat dog`, `cat, dog`, `cat + dog` · NOT: `-dog`, `-(cat \| dog)` |
| **Spatial Relations** | `on`, `in`, `inside`, `near`, `left-of`, `right-of`, `above`, `below` |
| **Frame Anchors** | `@top`, `@bottom`, `@left`, `@right`, `@center`, `@top-left`, `@top-right`, `@bottom-left`, `@bottom-right` |
| **Attributes & Tags** | `red mug`, `smiling:person`, `-blur`, `dark`, `landscape`, `hd` |
| **OCR Predicates** | `text:"Error 500"`, `text:/INV-\d+/`, `text:"Sale" @top-right` |
| **Namespace & Conf** | `factory:box`, `yolo:orange`, `cat~0.7`, `cat{2}~0.65` |

### Query Semantics Notes (for Humans & AI Agents)
- **`@region` attachment**: `@anchor` binds to the immediately preceding term (or immediately following term when leading). In `red mug~0.8 left-of laptop @center`, `@center` applies to `laptop`; to anchor `mug`, write `red mug~0.8 @center left-of laptop`.
- **Per-clause evaluation**: Separate clauses in an `AND` conjunction are evaluated independently without cross-clause object co-reference (e.g., `(bottle{2} near person) (text:"FRAGILE" above bottle)` checks each spatial predicate independently over the image's detections).
- **Threshold tuning & cache reuse**: Detections are cached at a low `cache_conf_floor` (default `0.15`), while `~0.8` / `~0.6` filtering runs during evaluation — tuning confidence thresholds above `0.15` achieves **0 cache misses**.
- **Adaptive planner ordering**: Within the same `cost` tier, the planner orders stages by `est_ms` (and adapts automatically via EMA timings measured on your hardware in SQLite `model_timings_v2`, keyed by `(package_id, package_version, provider)`), running `yolo/coco` (`12ms`) + `core/color` crop enrichment (`+0.4ms`) before slower 2-stage `ocr/rapid` (`35ms`).

---

## Benchmarks

### 1. ORT Pipeline Smoke Benchmark (Synthetic ONNX Graph)

> **Scope note:** Measured by `crates/picgrep-engine/tests/real_onnx_e2e.rs` over 300 images using real `ort` FFI sessions against lightweight synthetic `.onnx` graphs (IR v8, opset 17, `640×640` YOLO + `48×320` OCR) loaded via Windows `C:\Windows\System32\onnxruntime.dll` (CPU). This verifies end-to-end ONNX Runtime wiring, short-circuit funnel skips, and SQLite WAL cache speed — **not** neural inference latency of full pretrained YOLOX-S + RapidOCR weights.

Query: `-blur cat on sofa text:/ERR\d+/` (300 images: 180 blurry, 60 sharp dog, 30 sharp cat+sofa without text, 30 full matches)

| Mode | Wall Time | `core/quality` Calls | `onnx-yolo` Calls | `onnx-ocr` Calls | Speedup vs Naive |
|------|-----------|----------------------|-------------------|------------------|------------------|
| **Naive (No Short-Circuit)** | `605 ms` | 300 | 300 | 300 | 1.0× |
| **Funnel Short-Circuit (Cold)** | `251 ms` | 300 | 120 (`-60%`) | 60 (`-80%`) | **2.4×** |
| **Warm Cache (2nd Run)** | `15 ms` | 0 | 0 | 0 | **40.3×** |

### 2. Real Pretrained Benchmark (YOLOX-S + RapidOCR PP-OCRv4)

Install all verified Apache-2.0 / MIT starter models (`core/quality`, `core/color`, `yolo/coco`, `ocr/rapid` + `ppocr_keys_v1.txt`) natively in one command:

```bash
picgrep install @bundle/starter
picgrep doctor
```

| Dataset & Query | Hardware / EP | Naive (No Short-Circuit) | Funnel Short-Circuit (Cold) | Warm Cache (2nd Run) | Skipped Calls (YOLO / OCR) |
|-----------------|---------------|--------------------------|-----------------------------|----------------------|----------------------------|
| _TBD (real photos + screenshots)_ | _TBD (CPU / DirectML / CUDA)_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

---

## Authoring a Tier-1 Zero-Code ONNX Manifest (`manifest.yaml`)

```yaml
id: factory/defect-v2
version: 1.0.0
license: Apache-2.0
commercial_use: true
description: PCB solder defect detector
role: detector            # detector | classifier | enricher | ocr | open_vocab
cost: medium              # very_low | low | medium | high
runner: onnx-yolo         # builtin/quality | builtin/color | onnx-yolo | onnx-classifier | onnx-ocr | onnx-clip
default_conf: 0.40
cache_conf_floor: 0.15
est_ms: 12.0
input_size: [640, 640]
preprocess:               # optional; defaults match YOLOv8 (rgb, unit, pad=114, center, decode_grid=false)
  color_order: bgr        # rgb | bgr (Official Megvii YOLOX-S uses bgr)
  scale: raw255           # unit [0,1] | raw255 [0,255] | symmetric [-1,1] | imagenet
  pad_value: 114          # letterbox padding value [0..255]
  letterbox_align: top_left # center | top_left (Official YOLOX uses top_left)
  decode_grid: true       # true for raw YOLOX stride [8,16,32] heads; false if exported with decode_in_inference
  # dict_file: ppocr_keys_v1.txt  # for onnx-ocr CTC vocabulary file in package dir
  # use_space_char: true          # append space token at index N+1 (0=blank, 1..N=dict lines)
classes:
  - solder_bridge
  - missing_part
aliases:
  bridge: solder_bridge
weights:
  - name: pcb_yolov8s.onnx
    url: https://artifacts.internal/models/pcb_yolov8s.onnx
    sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
```

---

## Authoring a Tier-2 Isolated Plugin (`manifest.yaml` + JSON-RPC 2.0)

Tier-2 plugins run in an isolated process (`stdio`, `unix_socket`, or local `http`) and require explicit user confirmation (`picgrep trust <pkg>`) before execution:

```yaml
id: custom/grounding-dino
version: 0.2.0
license: Apache-2.0
role: open_vocab
cost: high
runner: plugin/stdio
default_conf: 0.35
plugin:
  transport: stdio        # stdio | unix_socket | http
  env_type: uv_venv
  command: ["uv", "run", "--project", "./plugin-env", "python", "server.py"]
```

Newline-delimited JSON-RPC 2.0 messages:
1. `initialize`: `{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocol_version":"1.0"}}`
2. `infer`: `{"jsonrpc":"2.0","id":2,"method":"infer","params":{"images":[{"path":"/abs/a.jpg","conf_floor":0.35,"prompts":["red mug"]}]}}`
3. `shutdown`: `{"jsonrpc":"2.0","id":3,"method":"shutdown","params":{}}`

---

## AI Agent Integration (MCP)

Configure `picgrep mcp` in Claude Code, Gemini CLI, or Codex MCP settings:

```json
{
  "mcpServers": {
    "picgrep": {
      "command": "picgrep",
      "args": ["mcp"]
    }
  }
}
```

Exposed MCP tools: `picgrep_search`, `picgrep_models`, `picgrep_vocab`, `picgrep_plan`, `picgrep_explain`, and `picgrep_contact_sheet`.

---

## Website (Showcase, Pack Hub & Live Query Planner)

Live site: **https://sunmodza.github.io/picgrep/**

A standalone static web app lives in [`website/`](website/index.html) and deploys automatically to **GitHub Pages** via [`.github/workflows/pages.yml`](.github/workflows/pages.yml), featuring:
- **Product Showcase & Live Contact Sheet Preview**
- **Use-Case & Pack Finder** (search by goal in English or Thai to see whether `picgrep` handles it natively or needs VLM/vLLM)
- **Full Pack Catalog & 80-Class Vocab Explorer** (synced with `registry/packages/`)
- **Interactive `picgrep plan` Studio** (type any DSL query, toggle installed packs, inspect the cost funnel, install commands, and hybrid `picgrep -> vLLM` handoff)

---

## Workspace Layout

```text
crates/
├── picgrep-core/      # Normalized BoundingBox geometry, data contracts, Manifest & Config
├── picgrep-dsl/       # Lexer, recursive-descent AST parser, diagnostics, scope checker, evaluator
├── picgrep-cache/     # SQLite WAL + LZ4-compressed postcard version-pinned cache
├── picgrep-registry/  # Model package manager, starter pack, SHA-256 verification, vocab index
├── picgrep-runners/   # SIMD decode/resize, builtin heuristics, ONNX Runtime & Tier-2 JSON-RPC runners
├── picgrep-engine/    # Cost-based query planner, bounded-channel pipeline, --explain, contact sheet
├── picgrep-tui/       # Manifest-driven autocomplete & ratatui interactive workbench (`picgrep -i`)
├── picgrep-mcp/       # MCP JSON-RPC 2.0 stdio server (`picgrep mcp`)
└── picgrep-cli/       # Unix-first `picgrep` binary & integration test suite
```

## License

Licensed under the [MIT License](LICENSE).
