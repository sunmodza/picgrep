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

The picture is simplified. The exact dependencies between the crates:

| Crate | Uses |
|-------|------|
| `picgrep-cache`, `picgrep-dsl`, `picgrep-runners` | `picgrep-core` |
| `picgrep-registry` | `picgrep-core`, `picgrep-dsl` |
| `picgrep-engine` | `picgrep-core`, `picgrep-cache`, `picgrep-dsl`, `picgrep-registry`, `picgrep-runners` |
| `picgrep-tui`, `picgrep-mcp` | the five above and `picgrep-core` |
| `picgrep-cli` | all of them |

- **`picgrep-core`**: Zero-business-logic foundational types (data contracts, normalized `BoundingBox` geometry, `Manifest`, `Role`, `CostTier`, `PicgrepPaths`, `PicgrepConfig`, common errors).
- **`picgrep-dsl`**: Pure, deterministic query compiler & evaluator:
  1. **Lexer** -> token stream with exact byte spans (`Span { start, end }`).
  2. **Parser** -> recursive-descent AST (`Expr::And`, `Expr::Or`, `Expr::Not`, `Expr::Spatial`, `Expr::Term`, `Expr::Ocr`, `Expr::Group`).
  3. **Diagnostics** -> Rust-compiler-style underlined caret snippets + fix hints.
  4. **Static Scope Checker** -> resolves aliases (`couch -> sofa`), namespaces (`factory:box`), confidence floors (`cat~0.7`), validates roles (rejects classifier in spatial relation, checks OCR availability, warns on ambiguous collisions, falls back to `open_vocab` when installed).
  5. **Evaluator** -> deterministic evaluation returning `EvalResult { verdict: TriBool, trace: EvalTraceNode, matched_boxes: Vec<MatchedBox> }`.
- **`picgrep-cache`**: SQLite (`rusqlite` bundled, WAL mode, `PRAGMA synchronous = NORMAL`) storing `postcard`-encoded, compressed `InferenceOutput` keyed by `(blake3_hash, package_id, version, conf_floor_bp)` where `conf_floor_bp = (conf_floor * 10_000.0).round() as u32`.
  - **Key details**: `version` is the pack version plus a 12-digit revision, a hash of everything in the manifest that changes the output (runner, model files, input size, preprocessing, classes, tags) and of picgrep's own pipeline version. A corrected pack or pipeline therefore never reuses old results. The image part of the key also holds the `--max-image-megapixels` limit and, where a model needs them, the prompts. A cached result therefore never bypasses a lower limit; a higher limit reuses the results of the default one.
  - **File stamps** (Linux and macOS): records each file's device, inode, size, modified time and change time with its hash. A repeat search reuses the hash of an unchanged file without reading it. `picgrep cache clear` removes the stamps too.
  - **Batching**: a chunk of images is looked up in one read transaction. New results are grouped into one write, at most 50 ms apart while a chunk runs. Stamps and fingerprints are skipped, not waited for, while another program is writing to the cache.
  - **Similarity fingerprints**: `--similar` saves its 80-number fingerprints as `builtin/similarity`, so a repeat search does not decode the images again. They are saved per `--max-image-megapixels` value, and fingerprints of older formats are deleted. `--no-cache` neither reads nor saves them.
- **`picgrep-registry`**: Manages `~/.picgrep/`:
  - The official registry is compiled into the binary: all 35 manifests and 11 bundles from `registry/` (`starter.rs`). An installed official pack uses the corrected manifest of a newer picgrep when the model files are the same.
  - Private registries (`registry add`) are copied once from a folder or a Git URL. If one offers a different pack under an official id, `install` asks for `--registry <name>`.
  - Content-addressed weights store `~/.picgrep/weights/<sha256>.onnx` with streaming SHA-256 verification.
  - Commercial license filtering (`--commercial-only`).
- **`picgrep-runners`**:
  - `Runner` trait: `fn infer_batch(&self, batch: &[&DecodedImage], conf_floor: f32, prompts: &[String]) -> Result<Vec<InferenceOutput>, RunnerError>`.
  - **Built-in Heuristic Runners** (no external weights required):
    - `builtin/quality`: Laplacian variance sharpness (`blur`/`sharp`), luminance (`dark`/`bright`/`overexposed`/`underexposed`), resolution & aspect ratio (`portrait`/`landscape`/`square`, `lowres`/`hd`). Sharpness of images longer than 1.8:1 is taken from their sharpest tile.
    - `builtin/color`: Dominant HSV color extraction (`red`, `orange`, `yellow`, `green`, `cyan`, `blue`, `purple`, `pink`, `white`, `gray`, `black`, `brown`) for both whole-image tags and per-detection bounding-box crops (enricher role).
  - **Tier 1 ONNX Runners** (`ort`; release binaries run on the CPU. CUDA, CoreML and DirectML need a build from source with `--features cuda`, `coreml` or `directml` on `picgrep-cli`):
    - `onnx-yolo`: Letterbox resize (SIMD via `fast_image_resize`), NCHW float32 tensor, post-processing for YOLOv8/v11, YOLOX/YOLOv5 and NMS-free (YOLOv10, YOLO26) outputs.
    - `onnx-detr`: DETR, RT-DETR v2 and RF-DETR detectors.
    - `onnx-classifier`: Resize + normalization from `preprocess.scale` (default: `unit`, plain 0..1) + softmax or sigmoid multi-label tagging.
    - `onnx-enricher`: The same on the crop of each detected object (`smiling:person`).
    - `onnx-seg`: Semantic segmentation; a class matches by the share of the image it covers.
    - `onnx-pose`: 17-keypoint human pose and tags derived from it (`hands_up`, `standing`).
    - `onnx-score`: Depth and image-quality scores turned into tags.
    - `onnx-embed`: Image embeddings, cached and returned by `--json`.
    - `onnx-ocr`: Text detection + CTC/recognition pipeline returning `OcrSpan`. Images longer than 1.8:1 and than 1200 px are searched for text in overlapping tiles, which are as long as the short side of the image but at least 960 px. Up to 2.5:1 and 3200 px, picgrep first looks at the whole image and makes no tiles if that finds large, readable text.
    - `onnx-clip`: Image & text encoder cosine similarity for open-vocabulary matching.
    - `onnx-siglip`: The same for SigLIP 2 with its multilingual tokenizer.
  - **Tier 2 Isolated Plugin Runner**:
    - JSON-RPC 2.0 over stdio / Unix socket / local HTTP.
    - Explicit trust confirmation recorded in `config.toml` (`[trusted_plugins]`) before first execution. The approval covers the version and a hash of transport, command and endpoint, so a changed command asks again.
- **`picgrep-engine`**:
  - **Cost-Based Query Planner**: Converts resolved AST into a staged execution plan ordered by `CostTier` (`VeryLow` -> `Low` -> `Medium` -> `High`). A search that needs an installed pack which this picgrep cannot use is refused, and `picgrep plan` and the error name the pack; other queries still run.
  - **Short-Circuiting Evaluator**: Evaluates partial known packages after each stage using three-valued logic (`True`, `False`, `Unknown`). If the AST resolves to `False` (or `True` when no further boxes are needed for `--json`/`--contact-sheet`), skips remaining expensive models for that image!
  - **Bounded Parallel Pipeline**:
    1. Discovery (`ignore::WalkBuilder` or `stdin` lines) feeds one bounded channel (`cap = 512`). If the walk fails part way, the search is an error, not a partial result.
    2. Paths are taken in chunks of 64. The hashes (`blake3`) and cached results of a chunk are looked up together.
    3. The images of a chunk run in parallel (rayon). Each image is decoded only when a model needs it (`zune-jpeg` / `image`; transparent pixels become white, or black if the content is nearly white) and goes through the plan from cheap to expensive. Models get one image per call; combining several images into one ONNX batch is not implemented.
    4. Matches are written in path order after each chunk, so memory stays constant for large folders.
  - **Contact Sheet Generator**: Renders matched images into a configurable grid (`--contact-sheet out.jpg`) with bounding-box overlays and filename captions.
- **`picgrep-tui`**: `ratatui` + `crossterm` interactive query workbench (`picgrep -i`) with context-aware autocomplete, live scope diagnostics, and a scrollable match list. `Enter` runs the search.
- **`picgrep-mcp`**: JSON-RPC 2.0 Model Context Protocol server over stdio (`picgrep mcp`) exposing `picgrep_search`, `picgrep_models`, `picgrep_packs`, `picgrep_install`, `picgrep_add_pack`, `picgrep_vocab`, `picgrep_plan`, `picgrep_explain`, and `picgrep_contact_sheet`.
  - Protocol versions `2024-11-05`, `2025-03-26` and `2025-06-18`. Tool calls run one after another; pings are answered meanwhile.
  - A cancelled search stops after the images in work and gets no answer. A cancelled install finishes first.

---

## 2. Deterministic Spatial Geometry Specification

All bounding boxes are normalized `[x1, y1, x2, y2]` in `[0.0, 1.0]` with `x1 <= x2`, `y1 <= y2`, origin `(0, 0)` at top-left. They are relative to the whole image after EXIF rotation. For a long page screenshot, `@top` is therefore the top of the page, not of the first screen.

Let box $A$ have center $(cx_A, cy_A)$, width $w_A$, height $h_A$, area $S_A$, and box $B$ similarly.

| Relation | Deterministic Rule |
|----------|--------------------|
| `A in B` / `A inside B` | $\text{intersection}(A, B) / \max(S_A, \epsilon) \ge 0.75$ |
| `A on B` | Horizontal overlap ratio $\frac{\min(x2_A, x2_B) - \max(x1_A, x1_B)}{\max(w_A, \epsilon)} \ge 0.25$ AND $cy_A < cy_B$ AND vertical gap/contact $y2_A \in [y1_B - 0.15 h_B, y2_B]$ |
| `A on B` (seated; also enough on its own) | $S_A < 0.75 S_B$ AND $\text{intersection}(A, B) / \max(S_A, \epsilon) \ge 0.70$ AND $y2_A \le y2_B - 0.05 h_B$. The last check is skipped when $y2_B \ge 0.98$, because the photo cuts $B$ off and its floor edge is out of view. Something on the floor in front of a cut-off $B$ can therefore match too. |
| `A above B` | $cy_A < cy_B$ AND either horizontal overlap $> 0$ or $\lvert cx_A - cx_B \rvert \le 0.5(w_A + w_B)$, AND either $y2_A \le cy_B$ or $y1_B \ge cy_A$ |
| `A below B` | `B above A`, which is also the mirror image of `above` |
| `A left-of B` | $cx_A < cx_B$ AND either vertical overlap $> 0$ or $\lvert cy_A - cy_B \rvert \le 0.5(h_A + h_B)$, AND either $x2_A \le cx_B + 0.15 w_B$ or $x1_B \ge cx_A - 0.15 w_A$ |
| `A right-of B` | `B left-of A`, which is also the mirror image of `left-of` |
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
1. **`@region` Binding Precedence**: A trailing `@region` binds strictly to the immediately preceding term (e.g., in `red mug~0.8 left-of laptop @center`, `@center` constrains `laptop`, NOT `red mug`; to constrain `red mug`, write `red mug~0.8 @center left-of laptop` or `@center red mug~0.8 left-of laptop`). On a group the anchor applies to every object in it, and in `(A rel B) @region` to `A`. Image-level tags cannot have an anchor (`E106`).
2. **Independent Clause Evaluation (No Cross-Clause Co-Reference)**: Distinct conjunction clauses evaluate independently (existential per clause). For example, `(warehouse:bottle{2} near person) (text:"FRAGILE" above warehouse:bottle)` passes if at least 2 bottles are near a person AND at least 1 bottle has `"FRAGILE"` above it, even if those are different bottle instances in the same image.
3. **Adjectives and Negation**: Adjectives join the object after them on both sides of a relation (`gray pink cat`, `cat on red sofa`); a comma keeps clauses apart. `-` covers the next term, or the whole relation that starts there (`-cat on sofa` is `-(cat on sofa)`). Write `-(red car)` or `-red:car` to exclude red cars, and `-(cat on red sofa)` or `-cat on red:sofa` for a relation, since `-cat on red sofa` is an `E101` error.
4. **Counts in Relations**: `cat{2} on sofa` counts the related cats. `cat on sofa{2}` counts the related sofas, or all sofas when no cat is on one. `(cat on sofa){2}` counts the cats.
5. **Default Model**: Of several installed OCR or open-vocabulary packs the cheapest is used (`clip/open` before `clip/siglip2`). `preferred_ocr` and `preferred_open_vocab` at the top of `config.toml` choose another.
6. **Low Cache Floor (`cache_conf_floor`) & Superset Lookup**: Packages cache detections at a low floor (`min(manifest.cache_conf_floor.unwrap_or(0.15), requested_conf)`) and filter per-term thresholds (`~0.8`, `~0.6`, `~0.35`) during evaluation. Lookups query `WHERE conf_floor_bp <= requested ORDER BY conf_floor_bp DESC LIMIT 1`, and writes at a lower floor atomically prune superseded higher-floor rows — so tuning `~0.8 → ~0.6 → ~0.05 → ~0.8` incurs zero duplicate cache bloat and 0 misses when moving back up!
7. **Provider-Scoped Adaptive Cost Tie-Breaking**: Within the same `CostTier` (`very_low`, `low`, `medium`, `high`), `ExecutionPlan` breaks ties using per-model latency (`est_ms` from manifest initially, automatically updated via EMA in SQLite `model_timings_v2` keyed by `(package_id, package_version, provider)` on actual cache misses only). Crop enrichers are scheduled at `max(target.effective_ms) + enricher.ms` so cheap crop filters (e.g., `core/color` at `0.4ms` after `yolo/coco` at `12ms`) run before slower siblings (`ocr/rapid` at `35ms`).

---

## 3. Tier 2 Isolated Plugin Protocol (JSON-RPC 2.0)

`picgrep` ships four plugin manifests as templates (`grounding/dino`, `ollama/vision`, `vllm/qwen25-vl`, `vllm/gemma3-vision`). They need an adapter that you write and that speaks this protocol; a stock Ollama or vLLM server does not. Put the address of your adapter into `endpoint` (or its path into `command`) in a copy of the manifest. The endpoints in the templates use the ports of Ollama (11434) and vLLM (8000).

| Transport | How a call works |
|-----------|------------------|
| stdio (`plugin/stdio`) | One process per call, newline-delimited JSON: `initialize`, `infer`, `shutdown`. Standard error is shown to the user. |
| HTTP (`plugin/http`) | One POST to `endpoint` with the `infer` request (`id` 1). The response body is the JSON-RPC response. No `initialize`, no `shutdown`. |
| Unix socket (not on Windows) | One connection with one `infer` line (`id` 1) and one answer line. No `initialize`, no `shutdown`. |

Image paths are absolute, and `outputs` must have one entry per image. An HTTP or socket server may be silent for at most 10 minutes; the limit starts again with every answer. The messages over stdio:

1. **Handshake (`initialize`)**:
   - Request: `{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocol_version":"1.0"}}`
   - Response: `{"jsonrpc":"2.0","id":1,"result":{"name":"grounding-dino","version":"0.1.0","capabilities":["detector","open_vocab"]}}`
2. **Batch Inference (`infer`)**:
   - Request: `{"jsonrpc":"2.0","id":2,"method":"infer","params":{"images":[{"path":"/abs/img.jpg","conf_floor":0.35,"prompts":["red mug"]}]}}`
   - Response: `{"jsonrpc":"2.0","id":2,"result":{"outputs":[{"detections":[...],"scene_tags":[],"ocr_spans":[]}]}}`
3. **Shutdown (`shutdown`)**:
   - Request: `{"jsonrpc":"2.0","id":3,"method":"shutdown","params":{}}`
   - The process has 3 seconds to exit.
