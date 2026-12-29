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
input_size: [640, 640]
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

Exposed MCP tools: `picgrep_search`, `picgrep_models`, `picgrep_vocab`, `picgrep_explain`, and `picgrep_contact_sheet`.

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

Dual-licensed under MIT or Apache-2.0.
