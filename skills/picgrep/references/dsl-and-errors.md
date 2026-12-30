# `picgrep` DSL Syntax, Error Recovery & MCP Reference

## Scene Query DSL

| Feature | Syntax & Examples | Notes |
|---------|-------------------|-------|
| **Quantifiers** | `cat?` (0–1), `cat+` (1+), `cat*` (0+), `cat{2}`, `cat{1,3}`, `cat{2,}` | Exact instance count over detector/OCR boxes |
| **Logic & Strict Negation** | `a \| b` (OR), `a b` / `a, b` (AND), `-dog` (guaranteed 0), `-(a \| b)` | Evaluated with 3-valued short-circuiting |
| **Spatial Relations** | `on`, `in`, `inside`, `near`, `left-of`, `right-of`, `above`, `below` | Only on detector/OCR boxes (NOT whole-image tags). RHS must be a single term: write `(person near car \| person near truck)`, not `person near (car \| truck)`. |
| **Frame Anchors** | `@top`, `@bottom`, `@left`, `@right`, `@center`, `@top-left`, `@top-right`, `@bottom-left`, `@bottom-right` | In `A rel B @anchor`, `@anchor` binds to `B` unless parenthesized. |
| **Attributes & Zero-ML Tags** | `red mug`, `smiling:person`, `-blur`, `-dark`, `overexposed`, `landscape`, `portrait`, `hd` | Zero-ML quality & color work 100% offline; `face/emotion` enriches object crops |
| **Segmentation, Pose & Depth** | `sky~0.3`, `selfie_person~0.2`, `hands_up`, `standing`, `shallow_depth`, `high_quality~0.8` | Area-ratio masks (`onnx-seg`), 17-kpt geometry (`onnx-pose`), depth & IQA (`onnx-score`) |
| **OCR** | `text:/Error 500/`, `text:/INV-\d+/`, `text:/Total/ @bottom-right` | Prefer `/regex/` over nested double quotes in shell commands |
| **Open-Vocab CLIP / SigLIP 2** | `clip:"wild animals in nature"`, `clip:"แมวสองตัวนอนบนโซฟา"`, `semantic:"moody sunset"~0.24` | Requires `clip/open` or `clip/siglip2` (100+ languages); pair with `--top N`. Vectors cache in SQLite WAL across unseen prompts. |
| **Namespace & Confidence** | `yolo:bottle`, `warehouse:box`, `person~0.75` | Results cache down to `conf_floor = 0.15` so retuning `~0.8 -> ~0.5` hits 100% cache |

## Error Recovery Table (Exit Code `2`)

| Code | Cause | Immediate Fix |
|------|-------|---------------|
| `E003` | Invalid spatial RHS (e.g. `a near (b \| c)`) | Expand to `(a near b \| a near c)` |
| `E005` | Missing quotes or `/regex/` after `text:` (often shell stripped quotes) | Rewrite using slash regex: `text:/Error 500/` |
| `E101` | Whole-image tag used in spatial relation (e.g. `blur on sofa`) | Move tag out as AND predicate: `-blur cat on sofa` |
| `E102` | `text:` used with no OCR pack installed | Run `picgrep setup` or `picgrep install ocr/rapid` (or `ocr/english`) |
| `E104` | Class name collision across multiple installed packs | Prefix with namespace from error hint, e.g. `yolo:bottle` |
| `E105` | Term not recognized by installed packs | Run `picgrep plan --json "<query>"` to find the right pack or use `clip:"..."` |

## Safety, Hygiene & Exit Codes

- **Read-only & zero telemetry:** `picgrep` never modifies target images and sends zero telemetry.
- **Exit codes:** `0` = matches found, `1` = no matches, `2` = syntax/scope/runtime error.
- **Streams:** `stdout` is strictly machine-readable results; all progress/warnings/explain logs go to `stderr`.
- **Flags:** `-0` (`--null` for `xargs -0`), `--exclude <glob>`, `--max-image-megapixels <MP>`, `--commercial-only`, `--no-auto-install` / `PICGREP_OFFLINE=1`, `--explain`, `-c` (count), `-v` (invert).

## MCP Server (`picgrep mcp`)

Stdio JSON-RPC 2.0 server exposing 9 typed tools:
- `picgrep_plan` — dry-run query planner & missing-pack advisor
- `picgrep_search` — structured search returning JSON boxes/tags/OCR (supports `top`, `similar`, `paths_only`, `exclude`)
- `picgrep_models` — list installed models, roles, costs & licenses
- `picgrep_packs` — browse/search all 35 built-in packs, 11 bundles & commercial-safety status
- `picgrep_install` — install a pack or `@bundle/...` with SHA-256 verification
- `picgrep_add_pack` — register custom Hugging Face (`hf://`) or local `.onnx` packs
- `picgrep_vocab` — inspect queryable classes, tags, aliases & collisions
- `picgrep_explain` — execution funnel & cache-hit diagnostics
- `picgrep_contact_sheet` — generate a single labeled visual grid (supports inline base64 `return_image`)
