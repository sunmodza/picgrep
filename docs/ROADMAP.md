# picgrep — Roadmap

**The version number shows how mature picgrep is, not how many features it has.** Ten new features with the same maturity are not a +0.1. A release without any new feature can be one.

Features are quick to add today. Knowing that they give correct results, keep working and do not break someone's script takes longer, so that is what we count.

## Maturity levels

Each area is at one of three levels. A level counts only when everything in its cell is true and anyone can check it.

| Area | 1 · Works | 2 · Measured | 3 · Proven |
|------|-----------|--------------|------------|
| **Correct results** | Tests pass on known examples. | Accuracy is published for photos that the models were not trained on. Packs that cannot be measured say so. | Default settings come from those measurements. No open bug gives wrong results. |
| **Reliability** | A damaged file or pack does not stop a search. | Tested on Windows, macOS and Linux, with real models, and on 100,000 photos with steady memory use. | A month of public use without a crash or data loss that is still open. |
| **Benchmarks** | We measured speed, memory, accuracy and agents. | All from one version, with repeated runs, and with scripts and data that others can get. | Someone outside the project repeated them with similar results. |
| **Stability** | Release notes list what changed. | Query syntax, JSON fields, exit codes, manifest format and MCP tools are written down, and tests guard them. | Two +0.1 versions in a row broke no script. |
| **Safety** | Downloads are checked, and plugins need approval. | A security review covered downloads, plugins and the MCP server, and its findings are fixed. | Someone outside the project reviewed it. No known serious problem is open. |
| **Ease of use** | The docs cover every command. | Documented examples are tested, and a new user gets a correct first result with the README alone. | People outside the project use it for real work without our help. |

**Today (`v0.3.7`):** every area is at level 1. Some already meet part of level 2; for example, documented queries are tested.

## What each step means

| Step | When |
|------|------|
| **+0.0.1** | A new build. Every published build needs its own number, so this one only counts builds. It says nothing about features or maturity. |
| **+0.1** | At least one area reached the next level, and no area fell back. |
| **0.9** | Every area is at level 2 or higher. |
| **1.0** | Every area is at level 3. |

- **Features never raise the version by 0.1,** however many there are or how big they are. The release notes are the place for them.
- **0.9 is not just the number after 0.8.** Until every area is at level 2, we continue with 0.8.1, 0.8.2 and so on.
- **New features start as experimental** and are marked that way. They lose the mark when they meet the levels that picgrep has reached. Experimental features may change at any time and do not hold back a version.
- **Changes that break scripts wait for the next +0.1**, but are never a reason for one. A better way can be added at once: the old way keeps working with a warning and is removed in the next +0.1. Fixes for wrong results or security do not wait. The release notes name each of them.
- **A level can be lost.** If it is no longer true, this page says so, and the next +0.1 waits until it is true again.
- Each +0.1 names the area that moved up, with a link to the evidence. Only then does a maintainer put `[minor]` into the title of the commit on `main`, which makes the release script raise the version by 0.1.

These rules apply until 1.0. After that we may choose different ones.

## Where we are heading

Directions, not promises. None of them is needed for a version, and the list will change. What is being built right now is in the issues labeled [`building`](https://github.com/sunmodza/picgrep/issues?q=is%3Aopen+label%3Abuilding) and [`experimental`](https://github.com/sunmodza/picgrep/issues?q=is%3Aopen+label%3Aexperimental). [CONTRIBUTING.md](../CONTRIBUTING.md) explains how to suggest or announce a feature.

- **Explore and discover** ([#29](https://github.com/sunmodza/picgrep/issues/29)): find unusual photos, compare with a normal group, find more like one, group a folder. Useful for research too.
- **Automation** ([#30](https://github.com/sunmodza/picgrep/issues/30)): answer while paths arrive, watch a folder, search images by web address, check several queries in one run.
- **The right model for each query** ([#28](https://github.com/sunmodza/picgrep/issues/28)): packs store their measured accuracy, and you choose fast, balanced or accurate.
- **Agents:** fewer tokens for open-ended searches.
- **More places to run:** Linux arm64, GPU, and more package managers ([AUR: #13](https://github.com/sunmodza/picgrep/issues/13)).
- **Research images:** 16-bit, FITS and DICOM, and packs for nature research.

**Not planned:** a web crawler, cloud search, accounts or telemetry, changing or deleting your photos, and training models.

---

## Finished: Milestones 0–10

<details>
<summary>The original build plan, completed in v0.1–v0.3</summary>

### Milestone 0: Repository Setup & Workspace Skeleton
- [x] Initialize Cargo workspace with all 9 crates (`core`, `dsl`, `cache`, `registry`, `runners`, `engine`, `tui`, `mcp`, `cli`).
- [x] Author `README.md`, `docs/PRD.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`, `.gitignore`, `rustfmt.toml`, `clippy.toml`, `.github/workflows/ci.yml`.
- [x] Add embedded starter manifests (`core/quality`, `core/color`, `yolo/coco`, `ocr/rapid`, `clip/open`) and starter bundle (`@bundle/starter`).
- [x] Verify `cargo check --workspace` and `cargo test --workspace` pass cleanly.

### Milestone 1: Core Data Contracts & Geometry (`picgrep-core`)
- [x] Complete `BoundingBox` normalized geometry (`[0.0, 1.0]`, area, IoU, edge distance, containment, `on`/`in`/`inside`/`near`/`left-of`/`right-of`/`above`/`below`, all 9 `@anchor` regions).
- [x] Complete `InferenceOutput`, `Detection`, `SceneTag`, `OcrSpan`, `Manifest`, `Role`, `CostTier`, `WeightSource`, `PicgrepConfig`, `PicgrepPaths`.
- [x] Add serde JSON/YAML/TOML round-trip tests and comprehensive geometry unit tests (edge cases, clamping, exact boundaries).

### Milestone 2: Scene Query DSL, Diagnostics, Scope Checker & Evaluator (`picgrep-dsl`)
- [x] Implement Lexer with exact byte spans and escape handling for quoted strings (`text:"Error 500"`) and regex literals (`text:/INV-\d+/`).
- [x] Implement Recursive-Descent Parser supporting:
  - Quantifiers: `?`, `+`, `*`, `{n}`, `{m,n}`, `{m,}` (FR-1.1)
  - Logic & Negation: `|`, AND (space, `,`, ` + `), `-term`, `-(a | b)`, parentheses grouping (FR-1.2)
  - Spatial relations: `on`, `in`, `inside`, `near`, `left-of`, `right-of`, `above`, `below` (FR-1.3)
  - Frame anchors: `@top`, `@bottom`, `@left`, `@right`, `@center`, `@top-left`, `@top-right`, `@bottom-left`, `@bottom-right` (FR-1.4)
  - Attributes (`red mug`, `smiling:person`), scene tags (`-blur`, `indoor`), OCR (`text:"..."`, `text:/.../`) (FR-1.5)
  - Namespaces (`factory:box`) and confidence overrides (`cat~0.7`) (FR-1.6)
- [x] Implement Rust-compiler-style error diagnostics with caret spans and fix suggestions (FR-1.7).
- [x] Implement Static Scope Checker against installed manifests: alias resolution (`couch -> sofa`), collision detection & namespace disambiguation, classifier-in-spatial rejection (`blur on sofa`), OCR-missing error, open-vocab fallback tagging (FR-3.3, FR-3.4).
- [x] Implement Deterministic Evaluator + Three-Valued Partial Evaluator (for short-circuiting) + `EvalTrace` (for `--explain`).
- [x] 50+ unit tests covering every grammar production, precedence rule, diagnostic message, static check, spatial relation, quantifier, and negation edge case.

### Milestone 3: Version-Pinned Local Cache (`picgrep-cache`)
- [x] Implement SQLite WAL store (`rusqlite` with bundled SQLite) at `~/.picgrep/cache.sqlite`.
- [x] Key by `(blake3_hash, package_id, package_version, conf_floor_bp)` and store compressed `postcard` binary blobs of `InferenceOutput` (FR-4.2).
- [x] Implement `get`, `put`, `stats` (entry count, DB size, hit/miss counters, breakdown by package/version), `clear` (all or by package) (FR-4.3).
- [x] Add concurrency & version-invalidation tests (upgrading package version or changing `conf_floor` never returns stale cache entries).

### Milestone 4: Model Package Manager & Pointer Registry (`picgrep-registry`)
- [x] Implement manifest schema validation (`manifest.yaml` with `id`, `version`, `license`, `role`, `cost`, `default_conf`, `classes`/`tags`, `aliases`, `weights` + `sha256`, `runner`) (FR-2.2).
- [x] Embed starter pack manifests (`core/quality`, `core/color`, `yolo/coco`, `ocr/rapid`, `clip/open`) and bundles (`@bundle/starter`, `@bundle/qa`, `@bundle/ecommerce`) (FR-2.5).
- [x] Implement `search`, `install [pkg]`, `install @bundle/[name]`, `remove [pkg]`, `models`, `vocab`, `registry add` (FR-2.1).
- [x] Implement streaming weight download with strict `sha256` verification and content-addressed storage in `~/.picgrep/weights/<sha256>.onnx`, plus license display and `--commercial-only` enforcement.
- [x] Integration tests using temp `~/.picgrep` (`PICGREP_HOME`) and local mock HTTP/file registry & weight fixtures.

### Milestone 5: Tier 1 Built-in & ONNX Runners + Tier 2 Plugin Protocol (`picgrep-runners`)
- [x] Implement fast multi-format image decoding (JPEG via `zune-jpeg`, PNG/WebP/BMP/TIFF via `image`) and SIMD resizing (`fast_image_resize`), skipping corrupted files with warnings to `stderr`.
- [x] Implement Built-in Heuristic Runners:
  - `builtin/quality`: deterministic Laplacian variance blur score (`blur`, `sharp`), luminance (`dark`, `bright`, `overexposed`), resolution & aspect ratio (`portrait`, `landscape`, `square`, `lowres`, `hd`).
  - `builtin/color`: deterministic HSV dominant color classification (`red`, `orange`, `yellow`, `green`, `cyan`, `blue`, `purple`, `pink`, `white`, `gray`, `black`, `brown`) for both whole-image and per-box enricher crops.
- [x] Implement Tier 1 ONNX Runtime runners (`ort`; CUDA/CoreML/DirectML are compile-time options, released binaries run on the CPU). Inference runs one image at a time; dynamic batching is not implemented:
  - `onnx-yolo` (letterbox + NCHW + NMS)
  - `onnx-classifier` (resize + normalize + softmax/sigmoid)
  - `onnx-ocr` (text detection/recognition pipeline)
  - `onnx-clip` (image/text embedding cosine similarity)
- [x] Implement Tier 2 Isolated Plugin Runner (JSON-RPC 2.0 over stdio / Unix socket / local HTTP) with explicit user trust confirmation (`config.toml` `[trusted_plugins]`) (FR-2.4).
- [x] Unit & integration tests with synthetic test images (blurry vs sharp, dark vs bright, solid red/blue squares, corrupted image handling, mock Tier 2 stdio plugin process).

### Milestone 6: Cost-Based Query Planner, Pipeline, Explain & Contact Sheet (`picgrep-engine`)
- [x] Implement Cost-Based Query Planner sorting required packages strictly by `CostTier` (`VeryLow -> Low -> Medium -> High`) and respecting `--no-cache` (FR-4.1).
- [x] Implement bounded-channel concurrent pipeline (`ignore` parallel walker / stdin reader -> `blake3` + cache lookup -> decode & cheap heuristics -> inference, one image per call -> three-valued short-circuit evaluator -> streaming output emitter) keeping constant memory (FR-4.1, FR-5.2).
- [x] Implement `--explain` output: execution plan, cache hit statistics, and per-image per-predicate pass/fail traces (FR-5.3).
- [x] Implement `--contact-sheet out.jpg` generator rendering matched images into a grid with optional bounding boxes and filename labels (FR-5.4).
- [x] End-to-end tests verifying short-circuiting actually skips expensive runners when cheap predicates fail, determinism across repeated runs, and valid JPEG contact sheet creation.

### Milestone 7: Unix-First CLI (`picgrep-cli`)
- [x] Wire all flags and subcommands cleanly with `clap`:
  - Query mode: `-r`, `-l`, `-v`, `-c`, `--json`, `--jsonl`, `--limit N`, `--explain`, `--contact-sheet <PATH>`, `--no-cache`, `--commercial-only`, `-i` (TUI), stdin path piping (FR-5.1, FR-5.2).
  - Package subcommands: `search`, `install`, `remove`, `models`, `vocab`, `registry add`.
  - Cache subcommands: `cache stats`, `cache clear`.
  - MCP subcommand: `mcp`.
- [x] Enforce standard grep exit codes: `0` (≥1 match), `1` (0 matches), `2` (syntax/runtime error).
- [x] End-to-end CLI binary tests (`assert_cmd` / `std::process::Command`) verifying exit codes, streaming output, stdin piping, JSON/JSONL schema, `-v`, `-c`, `-l`, `--limit`, `--explain`, `--contact-sheet`.

### Milestone 8: Manifest-Driven Interactive TUI (`picgrep-tui`)
- [x] Implement context-aware autocomplete engine derived directly from installed manifests:
  - Vocabulary suggestions with `[package · role · cost]` badges (FR-3.2)
  - `@` region anchor suggestions
  - Spatial relation suggestions after detector nouns
  - `[open-vocab · slower]` indicator for out-of-vocab terms when an open-vocab model is installed
  - Alias hints (`couch -> sofa`) and collision warnings
- [x] Build `ratatui` + `crossterm` interactive UI (`picgrep -i`) with query input bar, live autocomplete dropdown, static scope diagnostic banner, and real-time match counter + scrollable matched file list (FR-3.1).
- [x] Unit tests for the autocomplete state machine and TUI rendering via `ratatui::backend::TestBackend`.

### Milestone 9: AI Agent MCP Server (`picgrep-mcp`)
- [x] Implement MCP JSON-RPC 2.0 stdio server (`picgrep mcp`) supporting `initialize`, `tools/list`, `tools/call` (FR-5.5).
- [x] Expose tools:
  - `picgrep_search`: run query with path, recursive, limit, format (json/contact_sheet).
  - `picgrep_models`: list installed packages with roles, costs, versions, licenses.
  - `picgrep_vocab`: list queryable vocabulary, aliases, and collisions.
  - `picgrep_explain`: dry-run query plan + static diagnostics.
  - `picgrep_contact_sheet`: generate a labeled contact sheet for matched images.
- [x] Integration tests driving the MCP server over piped stdin/stdout JSON-RPC messages.

### Milestone 10: Polish, Benchmarks, Performance & Full Verification
- [x] Benchmark cold-start & cached query latency (verify `< 20 ms` cached execution target on release build — measured **14.87 ms min / 15.95 ms median** full process wall-clock, **2 ms** internal query execution on 11.04 MB release binary).
- [x] Stress-test bounded memory & determinism across generated synthetic image sets (1,000+ images) + corrupt files (`stress_1020_images_determinism_corrupt_skip_and_cache_speedup`).
- [x] Verify `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` all pass with zero warnings.
- [x] Update `README.md` with complete CLI reference, DSL cheat sheet, manifest authoring guide, and Tier-2 plugin guide.

</details>
