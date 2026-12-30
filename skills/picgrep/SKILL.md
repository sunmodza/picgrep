---
name: picgrep
description: Fast, pluggable Vision Grep CLI in Rust for searching local images with exact object counts, spatial relations, strict negation, OCR regex, visual similarity ranking, 22 zero-code ONNX packs, and contact sheets before VLM/vLLM inspection.
---

# `picgrep` — Vision Grep CLI for AI Agents

Use `picgrep` to filter local image directories deterministically before inspecting images yourself or sending them to a VLM / `vLLM`. Never loop over hundreds of images with Python/PIL or pass raw unscreened folders to a VLM when `picgrep` can narrow them down in milliseconds.

## Core Commands

```bash
# 1. Plan first if unsure which packs are needed or whether VLM is required
picgrep plan --json "<query>"

# 2. Fast recursive search returning structured JSONL (boxes, tags, OCR, scores)
picgrep -r --jsonl "<query>" ./images

# 3. Safe shell piping with NUL-terminated paths
picgrep -r -0 "<query>" ./images | xargs -0 -n 1 ...

# 4. Generate a single labeled Contact Sheet for visual verification (10x-50x fewer VLM tokens)
picgrep -r --limit 16 --contact-sheet candidates.jpg "<query>" ./images

# 5. Visual similarity search (standalone OR combined with exact DSL filters!)
picgrep -r --similar ./reference.jpg --top 10 ./images
picgrep -r --similar ./reference.jpg --top 10 "-blur -dark bottle" ./catalog

# 6. Open-vocabulary CLIP natural-language search (with cached 512-dim SQLite vectors + hybrid YOLO filters!)
picgrep install clip/open
picgrep -r --top 10 'clip:"wild animals in nature"' ./images
picgrep -r --top 10 '-blur clip:"wild animals in nature" -person' ./images
```

## Scene Query DSL Quick Reference

- **Quantifiers**: `cat?` (0–1), `cat+` (1+), `cat*` (0+), `cat{2}` (exact 2), `cat{1,3}`, `cat{2,}`
- **Logic & Strict Negation**: `a | b` (OR), `a b` / `a, b` (AND), `-dog` (guaranteed 0), `-(a | b)`
- **Spatial Relations** (only on detector/OCR boxes, NOT whole-image tags): `on`, `in`, `inside`, `near`, `left-of`, `right-of`, `above`, `below`
  - Right-hand side of a spatial relation must be a single object/OCR term (e.g., `person near car | person near truck`, NOT `person near (car | truck)`).
- **Frame Anchors**: `@top`, `@bottom`, `@left`, `@right`, `@center`, `@top-left`, `@top-right`, `@bottom-left`, `@bottom-right`
  - In `A rel B @anchor`, `@anchor` binds to `B` unless parenthesized.
- **Attributes & Whole-Image Tags**: `red mug`, `-blur`, `-dark`, `landscape`, `portrait`, `hd`
- **OCR**: `text:"Error 500"`, `text:/INV-\d+/`, `text:"Total" @bottom-right`
- **Open-Vocab CLIP** (requires `clip/open`): `clip:"wild animals in nature"`, `semantic:"moody sunset"~0.24`; add `--top N` to rank matches by cosine similarity (cached 512-dim embeddings reuse across unseen prompts with zero vision re-inference)
- **Namespace & Confidence**: `yolo:orange` (resolve class collisions), `person~0.75` (custom threshold; cached down to `0.15` so retuning hits 100% cache)

## Error Recovery Rules (Exit Code 2)

| Diagnostic | Meaning | Action |
|------------|---------|--------|
| `E003` | Invalid spatial operand | Rewrite `a near (b \| c)` as `(a near b \| a near c)` |
| `E101` | Whole-image tag used in spatial relation (e.g., `blur on sofa`) | Move tag out as an AND predicate: `-blur cat on sofa` |
| `E102` | `text:` used with no OCR pack installed | Run `picgrep install ocr/rapid` (or `ocr/english`) |
| `E104` | Class name collision across installed packs | Prefix with namespace shown in error hint (e.g. `yolo:box`) |
| `E105` | Term not recognized by installed packs | Run `picgrep plan --json "<query>"` to find the right pack or split into local pre-filter + VLM |

## Safety & Hygiene Flags

- `--exclude '*.png'` / `--exclude 'Archive/'` — skip unwanted paths (`node_modules`, `.git`, `$RECYCLE.BIN`, `@eaDir`, `*.photoslibrary` are skipped by default).
- `--max-image-megapixels 100` — guards against OOM on huge images (`none` to disable).
- `--no-auto-install` / `PICGREP_OFFLINE=1` — disable automatic starter-pack fetching in air-gapped CI.
- `--commercial-only` — restrict packs to permissive commercial licenses (MIT / Apache-2.0 / BSD).
- `stdout` is strictly machine-readable results; all progress/warnings/explain logs go to `stderr`.
- Exit codes: `0` = matches found, `1` = no matches, `2` = syntax/scope/runtime error.

## MCP Server Mode

`picgrep mcp` exposes `picgrep_plan`, `picgrep_search`, `picgrep_models`, `picgrep_vocab`, `picgrep_explain`, and `picgrep_contact_sheet` over stdio JSON-RPC 2.0.
