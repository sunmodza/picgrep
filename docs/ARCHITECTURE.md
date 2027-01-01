# picgrep — System Architecture

## 1. Crate Dependency Graph

```text
                    picgrep-cli (bin: picgrep)
                   /       |        \         \
          picgrep-tui  picgrep-mcp  picgrep-engine  picgrep-registry
                \          |         /    |    \        /
                 \         |        /     |     \      /
                  picgrep-dsl   picgrep-runners  picgrep-cache
                         \          |           /
                          \         |          /
                           └─── picgrep-core ──┘
```

- **`picgrep-core`**: Zero-business-logic foundational types (data contracts, normalized `BoundingBox` geometry, `Manifest`, `Role`, `CostTier`, `PicgrepPaths`, `PicgrepConfig`, common errors).
- **`picgrep-dsl`**: Pure, deterministic query compiler & evaluator:
  1. **Lexer** -> token stream with exact byte spans (`Span { start, end }`).
  2. **Parser** -> recursive-descent AST (`Expr::And`, `Expr::Or`, `Expr::Not`, `Expr::Spatial`, `Expr::Term`, `Expr::Ocr`).
  3. **Diagnostics** -> Rust-compiler-style underlined caret snippets + fix hints.
  4. **Static Scope Checker** -> resolves aliases (`couch -> sofa`), namespaces (`factory:box`), confidence floors (`cat~0.7`), validates roles (rejects classifier in spatial relation, checks OCR availability, warns on ambiguous collisions, falls back to `open_vocab` when installed).
  5. **Evaluator** -> deterministic evaluation returning `EvalResult { matched: bool, trace: EvalTrace, matched_boxes: Vec<MatchedBox> }`.
- **`picgrep-cache`**: SQLite (`rusqlite` bundled, WAL mode, `PRAGMA synchronous = NORMAL`) storing `postcard`-encoded, compressed `InferenceOutput` keyed by `(blake3_hash, package_id, package_version, conf_floor_bp)` where `conf_floor_bp = (conf_floor * 10_000.0).round() as u32`.
  - **File stamps** (Linux and macOS): records each file's device, inode, size, modified time and change time with its hash. A repeat search reuses the hash of an unchanged file without reading it. `picgrep cache clear` removes the stamps too.
  - **Batching**: a chunk of images is looked up in one read transaction. New results are grouped into one write, at most 50 ms apart while a chunk runs. Stamps and fingerprints are skipped, not waited for, while another program is writing to the cache.
  - **Similarity fingerprints**: `--similar` saves its 80-number fingerprints as `builtin/similarity`, so a repeat search does not decode the images again. They are saved per `--max-image-megapixels` value. `--no-cache` neither reads nor saves them.
- **`picgrep-registry`**: Manages `~/.picgrep/`:
  - Embedded starter manifests (`core/quality`, `core/color`, `yolo/coco`, `ocr/rapid`, `clip/open`) + bundles (`@bundle/starter`, `@bundle/qa`, `@bundle/ecommerce`).
  - Pointer Git registry sync & private registries (`registry add`).
  - Content-addressed weights store `~/.picgrep/weights/<sha256>.onnx` with streaming SHA-256 verification.
  - Commercial license filtering (`--commercial-only`).
- **`picgrep-runners`**:
  - `Runner` trait: `fn infer_batch(&self, inputs: &[ImageFrame], conf_floor: f32) -> Result<Vec<InferenceOutput>>`.
  - **Built-in Heuristic Runners** (no external weights required):
    - `builtin/quality`: Laplacian variance sharpness (`blur`/`sharp`), luminance (`dark`/`bright`/`overexposed`), resolution & aspect ratio (`portrait`/`landscape`/`square`, `lowres`/`hd`).
    - `builtin/color`: Dominant HSV color extraction (`red`, `orange`, `yellow`, `green`, `cyan`, `blue`, `purple`, `pink`, `white`, `gray`, `black`, `brown`) for both whole-image tags and per-detection bounding-box crops (enricher role).
  - **Tier 1 ONNX Runners** (`ort` with EP selection: CUDA -> CoreML -> DirectML -> CPU):
    - `onnx-yolo`: Letterbox resize (SIMD via `fast_image_resize`), NCHW float32 tensor, NMS post-processing for YOLOv8/v11 outputs.
    - `onnx-classifier`: Resize + ImageNet normalization + softmax/sigmoid multi-label tagging.
    - `onnx-ocr`: Text detection + CTC/recognition pipeline returning `OcrSpan`.
    - `onnx-clip`: Image & text encoder cosine similarity for open-vocabulary matching.
  - **Tier 2 Isolated Plugin Runner**:
    - JSON-RPC 2.0 over stdio / Unix socket / local HTTP.
    - Explicit trust confirmation recorded in `config.toml` (`[trusted_plugins]`) before first execution.
- **`picgrep-engine`**:
  - **Cost-Based Query Planner**: Converts resolved AST into a staged execution plan ordered by `CostTier` (`VeryLow` -> `Low` -> `Medium` -> `High`).
  - **Short-Circuiting Evaluator**: Evaluates partial known packages after each stage using three-valued logic (`True`, `False`, `Unknown`). If the AST resolves to `False` (or `True` when no further boxes are needed for `--json`/`--contact-sheet`), skips remaining expensive models for that image!
  - **Bounded Parallel Pipeline**:
    1. Discovery stage (`ignore::WalkBuilder` or `stdin` lines) -> bounded channel (`cap = 512`).
    2. Hash & Cache-Lookup stage (`blake3` + `CacheStore`) -> bounded channel (`cap = 256`).
    3. Decode & Cheap Heuristic stage (parallel rayon/worker pool, SIMD decode `zune-jpeg` / `image`) -> bounded channel (`cap = 128`).
    4. Dynamic Batching Inference stage (groups images needing the same ONNX package up to `batch_size` or timeout) -> evaluates & emits matches immediately to `stdout` / sink.
  - **Contact Sheet Generator**: Renders matched images into a configurable grid (`--contact-sheet out.jpg`) with bounding-box overlays and filename captions.
- **`picgrep-tui`**: `ratatui` + `crossterm` interactive query workbench (`picgrep -i`) with context-aware autocomplete, live scope diagnostics, and incremental result updates.
- **`picgrep-mcp`**: JSON-RPC 2.0 Model Context Protocol server over stdio (`picgrep mcp`) exposing `search_images`, `list_models`, `list_vocab`, `explain_query`, and `generate_contact_sheet`.

---

## 2. Deterministic Spatial Geometry Specification

All bounding boxes are normalized `[x1, y1, x2, y2]` in `[0.0, 1.0]` with `x1 <= x2`, `y1 <= y2`, origin `(0, 0)` at top-left.

Let box $A$ have center $(cx_A, cy_A)$, width $w_A$, height $h_A$, area $S_A$, and box $B$ similarly.

| Relation | Deterministic Rule |
|----------|--------------------|
| `A in B` / `A inside B` | $\text{intersection}(A, B) / \max(S_A, \epsilon) \ge 0.75$ |
| `A on B` | Horizontal overlap ratio $\frac{\min(x2_A, x2_B) - \max(x1_A, x1_B)}{\max(w_A, \epsilon)} \ge 0.25$ AND $cy_A < cy_B$ AND vertical gap/contact $y2_A \in [y1_B - 0.15 h_B, y2_B]$ |
| `A on B` (seated; also enough on its own) | $S_A < 0.75 S_B$ AND $\text{intersection}(A, B) / \max(S_A, \epsilon) \ge 0.70$ AND $y2_A \le y2_B - 0.05 h_B$. The last check is skipped when $y2_B \ge 0.98$, because the photo cuts $B$ off and its floor edge is out of view. Something on the floor in front of a cut-off $B$ can therefore match too. |
| `A above B` | $cy_A < cy_B$ AND horizontal overlap $> 0$ (or $\|cx_A - cx_B\| \le 0.5(w_A + w_B)$) AND $y2_A \le cy_B$ |
| `A below B` | Symmetric to `above` (`B above A`) |
| `A left-of B` | $cx_A < cx_B$ AND vertical overlap $> 0$ (or $\|cy_A - cy_B\| \le 0.5(h_A + h_B)$) AND $x2_A \le cx_B + 0.15 w_B$ |
| `A right-of B` | Symmetric to `left-of` (`B left-of A`) |
| `A near B` | Minimum edge-to-edge Euclidean distance $d_{\text{edge}}(A, B) \le 0.15$ (or boxes overlap) |

### Frame Anchors (`@region`)
Evaluated on box center $(cx, cy)$:
- `@top`: $cy \le 0.35$
- `@bottom`: $cy \ge 0.65$
- `@left`: $cx \le 0.35$
- `@right`: $cx \ge 0.65$
- `@center`: $0.25 \le cx \le 0.75 \land 0.25 \le cy \le 0.75$
- `@top-left`: $cx \le 0.40 \land cy \le 0.40$
- `@top-right`: $cx \ge 0.60 \land cy \le 0.40$
- `@bottom-left`: $cx \le 0.40 \land cy \ge 0.60$
- `@bottom-right`: $cx \ge 0.60 \land cy \ge 0.60$

### Query Evaluation & Planner Semantics
1. **`@region` Binding Precedence**: A trailing `@region` binds strictly to the immediately preceding term (e.g., in `red mug~0.8 left-of laptop @center`, `@center` constrains `laptop`, NOT `red mug`; to constrain `red mug`, write `red mug~0.8 @center left-of laptop` or `@center red mug~0.8 left-of laptop`).
2. **Independent Clause Evaluation (No Cross-Clause Co-Reference)**: Distinct conjunction clauses evaluate independently (existential per clause). For example, `(warehouse:bottle{2} near person) (text:"FRAGILE" above warehouse:bottle)` passes if at least 2 bottles are near a person AND at least 1 bottle has `"FRAGILE"` above it, even if those are different bottle instances in the same image.
3. **Low Cache Floor (`cache_conf_floor`) & Superset Lookup**: Packages cache detections at a low floor (`min(manifest.cache_conf_floor.unwrap_or(0.15), requested_conf)`) and filter per-term thresholds (`~0.8`, `~0.6`, `~0.35`) during evaluation. Lookups query `WHERE conf_floor_bp <= requested ORDER BY conf_floor_bp DESC LIMIT 1`, and writes at a lower floor atomically prune superseded higher-floor rows — so tuning `~0.8 → ~0.6 → ~0.05 → ~0.8` incurs zero duplicate cache bloat and 0 misses when moving back up!
4. **Provider-Scoped Adaptive Cost Tie-Breaking**: Within the same `CostTier` (`very_low`, `low`, `medium`, `high`), `ExecutionPlan` breaks ties using per-model latency (`est_ms` from manifest initially, automatically updated via EMA in SQLite `model_timings_v2` keyed by `(package_id, package_version, provider)` on actual cache misses only, `batch_elapsed / batch_size`). Crop enrichers are scheduled at `max(target.effective_ms) + enricher.ms` so cheap crop filters (e.g., `core/color` at `0.4ms` after `yolo/coco` at `12ms`) run before slower siblings (`ocr/rapid` at `35ms`).

---

## 3. Tier 2 Isolated Plugin Protocol (JSON-RPC 2.0)

Communication over stdio (newline-delimited JSON) or Unix Socket:

1. **Handshake (`initialize`)**:
   - Request: `{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocol_version":"1.0"}}`
   - Response: `{"jsonrpc":"2.0","id":1,"result":{"name":"grounding-dino","version":"0.1.0","capabilities":["detector","open_vocab"]}}`
2. **Batch Inference (`infer`)**:
   - Request: `{"jsonrpc":"2.0","id":2,"method":"infer","params":{"images":[{"path":"/abs/img.jpg","conf_floor":0.35,"prompts":["red mug"]}]}}`
   - Response: `{"jsonrpc":"2.0","id":2,"result":{"outputs":[{"detections":[...],"scene_tags":[],"ocr_spans":[]}]}}`
3. **Shutdown (`shutdown`)**:
   - Request: `{"jsonrpc":"2.0","id":3,"method":"shutdown","params":{}}`
