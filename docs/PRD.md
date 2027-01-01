# picgrep — Product Requirements Document (PRD)

## 1. Product Overview & Target Audience

`picgrep` is a deterministic, pluggable-model Vision Grep CLI written in Rust for searching and filtering local images using a concise regex-like query DSL. It includes a model package manager (ONNX and external plugins) and manifest-driven autocomplete reflecting actually installed models.

### Problems Solved
- CLIP-only image search tools (`rclip`, `visiongrep`) cannot count objects accurately, cannot evaluate spatial relationships, handle negation (`-dog`) unreliably, and cannot plug in custom domain models.
- Dataset curation platforms (`FiftyOne`, `Pixeltable`) are too heavy for quick terminal workflows or CI pipelines.

### Primary User Groups
1. **ML / CV Engineers**: Filter and debug 10,000+ image datasets with custom team-trained `.onnx` models.
2. **QA / CI & Automation Engineers**: Verify Playwright screenshots, e-commerce product image quality, or CCTV frames with deterministic results and clear exit codes.
3. **AI Coding Agents (Claude Code, Gemini CLI, Codex)**: Invoke multi-model image filtering via MCP / JSON / Contact Sheet before forwarding narrowed candidates to a VLM.

---

## 2. Functional Requirements

### FR-1: Scene Query DSL & Evaluator
Convert a one-line query into an AST and evaluate deterministically on normalized bounding boxes `[0.0, 1.0]` and image-level scene tags.

| ID | Requirement | Details & Acceptance Criteria |
|----|-------------|-------------------------------|
| **FR-1.1** | Quantifiers | Support `?` (0–1), `+` (≥1), `*` (≥0), `{n}`, `{m,n}`, `{m,}` scoped to the sub-expression (e.g., `cat{2} on sofa`). |
| **FR-1.2** | Logic & Negation | Support OR (`a \| b`), AND (whitespace, `,`, or ` + ` with spaces), and negation (`-term`, `-(a \| b)`) requiring zero detections. |
| **FR-1.3** | Spatial Relations | Support `on`, `in`, `inside`, `near`, `left-of`, `right-of`, `above`, `below` between two object groups. |
| **FR-1.4** | Frame Anchors | Support `@top`, `@bottom`, `@left`, `@right`, `@center`, `@top-left`, `@top-right`, `@bottom-left`, `@bottom-right`. |
| **FR-1.5** | Attributes, Tags & OCR | Support object-prefix attributes (`red mug`, `smiling:person`), scene-level tags (`-blur`, `indoor`), and OCR text predicates (`text:"Error 500"`, `text:/INV-\d+/`). |
| **FR-1.6** | Namespace & Confidence | Support explicit package namespaces on class collisions (`factory:box`) and per-term confidence overrides (`cat~0.7`). |
| **FR-1.7** | Error Diagnostics | Point to exact character spans on syntax errors with actionable fix hints (Rust compiler diagnostic style). |

### FR-2: Model Package Manager
Search, install, update, and remove models from a single CLI without dependency conflicts.

| ID | Requirement | Details & Acceptance Criteria |
|----|-------------|-------------------------------|
| **FR-2.1** | Package Commands | Support `picgrep search`, `picgrep install [pkg]`, `picgrep install @bundle/[name]`, `picgrep remove [pkg]`, `picgrep models`, `picgrep vocab`, `picgrep registry add` (private registries). |
| **FR-2.2** | Capability Manifest | Every package defines `manifest.yaml` with `id`, `version`, `license`, `role` (`detector`, `classifier`, `enricher`, `ocr`, `open_vocab`), `cost` (`very_low`..`high`), `default_conf`, `classes`/`tags`, `aliases`, and weights download URL + `sha256`. |
| **FR-2.3** | Tier 1: Zero-Code ONNX | Core provides built-in runners (`builtin/quality`, `builtin/color`, and the ONNX runners listed in [PACKS.md](PACKS.md)) so most packages work with just YAML + `.onnx` and no Python runtime. |
| **FR-2.4** | Tier 2: Isolated Plugin | Support external plugins (e.g., Grounding DINO, SAM, Custom PyTorch) via JSON-RPC over stdio or Unix Socket in isolated environments (`uv venv` / Docker / Local HTTP). |
| **FR-2.5** | Pointer Registry & Starter Pack | Ship the official manifests inside the binary, add private registries from a folder or Git URL with `picgrep registry add`, and download weights directly from upstream (Hugging Face / GitHub Releases). Include at least 5 starter packages: `core/quality`, `core/color`, `yolo/coco`, `ocr/rapid`, `clip/open`. |

### FR-3: Manifest-Driven DX & TUI
Automatically derive autocomplete suggestions and static validation rules from installed package manifests.

| ID | Requirement | Details & Acceptance Criteria |
|----|-------------|-------------------------------|
| **FR-3.1** | Interactive TUI (`picgrep -i`) | Interactive mode for editing queries with live autocomplete popup and real-time matching file count/preview. |
| **FR-3.2** | Context-Aware Autocomplete | Suggest only installed vocabulary with `[package · role · cost]` badges; suggest regions after `@`; suggest spatial relations after detector nouns; tag unknown terms with `[open-vocab · slower]` when an open-vocab model is installed. |
| **FR-3.3** | Static Scope Checking | Fail fast before scanning on invalid usage: e.g., classifier tag used with spatial relation (`blur on sofa`), unsupported term with no open-vocab fallback, or `text:` without an installed OCR package. |
| **FR-3.4** | Alias & Collision Handling | Resolve aliases automatically via manifest (`couch -> sofa`) and warn/guide disambiguation when multiple models expose the same class name. |

### FR-4: Query Planner & Smart Cache

| ID | Requirement | Details & Acceptance Criteria |
|----|-------------|-------------------------------|
| **FR-4.1** | Cost-Based Short-Circuiting | Order predicate evaluation strictly from cheapest to most expensive (`Metadata -> Cache -> Heuristic (blur/dark) -> Detector/OCR -> Open-Vocab/Tier 2`), aborting evaluation on an image immediately once satisfaction is impossible. |
| **FR-4.2** | Version-Pinned Local Cache | Store inference outputs locally in SQLite WAL (`rusqlite`) keyed by `(blake3_file_hash, package_id, package_version + inference revision, conf_floor)` to prevent stale results across model upgrades. |
| **FR-4.3** | Cache Management | Support `picgrep cache stats`, `picgrep cache clear`, and `--no-cache` to bypass cache reads/force fresh inference. |

### FR-5: CLI, CI/CD & AI Agent Integration

| ID | Requirement | Details & Acceptance Criteria |
|----|-------------|-------------------------------|
| **FR-5.1** | Unix-First CLI Flags | Support `-r` (recursive), `-l` (paths only), `-v` (invert match), `-c` (count), `--json` / `--jsonl` (boxes, tags, scores), `--limit N`, and reading file paths from `stdin` for piping. |
| **FR-5.2** | Streaming & Exit Codes | Stream matched paths to `stdout` immediately without buffering the entire directory; return standard grep exit codes: `0` = match found, `1` = no match, `2` = syntax/system error. |
| **FR-5.3** | Explainability (`--explain`) | Display the execution plan, cache hit ratio, and per-predicate pass/fail breakdown per image while searching. `picgrep plan <query>` shows the plan without searching. |
| **FR-5.4** | Contact Sheet Output | Support `--contact-sheet out.jpg` to render matched images in a grid with optional bounding-box overlays and filenames for human review or VLM consumption. |
| **FR-5.5** | AI Agent Integration (MCP) | Support `picgrep mcp` exposing standard MCP tools for searching images, listing installed models/vocab, explaining queries, and generating contact sheets. |

---

## 3. Non-Functional Requirements

| Category | Acceptance Criteria |
|----------|---------------------|
| **Cold Start Latency** | `<= 20 ms` startup & cached query execution (single Rust binary). |
| **Throughput & Concurrency** | Parallel directory walking (`ignore`), multi-core SIMD decode & resize (`zune-jpeg`, `fast_image_resize`), and ONNX Runtime (`ort`) inference in parallel across images. Each model call gets one image; dynamic batching is a goal and not implemented yet. |
| **Memory Bounds** | Bounded channels between pipeline stages to maintain constant RAM usage even over `100,000+` images. |
| **Reliability & Determinism** | Identical query + identical image set + identical package versions = 100% identical results. Corrupted/unreadable images are skipped with a warning to `stderr` without crashing. |
| **Security & License Safety** | Tier 1 executes no external code and enforces `sha256` verification on every weight file. Tier 2 requires explicit user confirmation before executing external plugin code. Display license clearly on install and support `--commercial-only`. |
| **Portability & Hardware** | Prebuilt single binary for Linux `x86_64`, macOS (`Apple Silicon`/`Intel`), and Windows `x86_64`; other platforms through `cargo install`. Released binaries run on the CPU. `CUDA`, `CoreML` and `DirectML` are compile-time options of a source build. |
| **Image Format Support** | JPEG, PNG, WebP, BMP, TIFF, GIF (first frame), PNM, HEIC/HEIF (with `sips` on macOS or `heif-convert` from libheif elsewhere), and camera RAW through the embedded JPEG preview. Video frames in future phases. |

---

## 4. Core Data Contracts

### 4.1 Standard Inference Output (per image, per package)
```json
{
  "detections": [
    { "label": "cat", "box": [0.1, 0.2, 0.5, 0.8], "conf": 0.91, "attrs": ["orange"] }
  ],
  "scene_tags": [
    { "tag": "indoor", "conf": 0.88 }
  ],
  "ocr_spans": [
    { "text": "Error 500", "box": [0.05, 0.05, 0.4, 0.12], "conf": 0.95 }
  ]
}
```

### 4.2 Cache Key & Storage (`~/.picgrep/cache.sqlite`)
- **Key**: `(blake3_hash, package_id, package_version + inference revision, conf_floor)`. Prompts and the megapixel limit are added to the hash where they matter.
- **Value**: Compressed binary blob (`postcard` + `lz4`) of `InferenceOutput`

### 4.3 Local Directory Layout (`~/.picgrep/`)
```text
~/.picgrep/
├── config.toml      # Defaults, private registries, execution provider preference, trusted plugins
├── registry/        # Copies of registries added with `registry add`
├── packages/        # Installed manifests
├── weights/         # Content-addressed .onnx files stored by sha256 (deduplicated across packages)
├── runtime/         # Optional: your own ONNX Runtime library
└── cache.sqlite     # Inference output cache (SQLite WAL mode)
```
