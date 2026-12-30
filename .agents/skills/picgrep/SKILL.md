---
name: picgrep
description: Search, count, and filter local images, screenshots, and photo folders with exact object counts, spatial relations, OCR regex, strict negation, segmentation, pose, depth, emotion, multilingual CLIP/SigLIP 2, duplicate/similar search, and labeled contact sheets — saves 3x-26x vision tokens and prevents >100-image VLM limits.
---

# `picgrep` — Vision Grep CLI for Coding Agents

Use `picgrep` whenever a user asks to search, count, filter, audit, or inspect local images or screenshots. Never open 20–100+ raw images individually or write ad-hoc Python/PIL loops when a single `picgrep` call answers the filter in milliseconds.

## Golden Rules (Maximum Accuracy, Minimum Tokens)

1. **Combine ALL constraints into ONE `picgrep` query** (e.g. `'-dark text:/Error 500/ @top'` or `'person -car -bus -truck'`) — never split filters across separate commands.
2. **Use `-l` whenever you only need matching filenames** (~30× fewer tokens than `--jsonl`). Only use `--jsonl` when you need OCR text, bounding boxes, or scores.
3. **Never double-check pure filter results by opening raw images.** When the user asks to describe or visually reason about multiple matches, generate **ONE** `--contact-sheet candidates.jpg` and inspect only that 1 image.
4. **Prefer `text:/regex/` over nested `"quotes"`** so shells (including Windows PowerShell) never strip inner quotes.

## Essential Commands

```bash
# 1. Exact counts, strict exclusions, OCR & frame anchors (default: `-l` for filenames)
picgrep -r -l '-dark text:/Error 500/ @top' ./screenshots
picgrep -r -l 'cat{2} on sofa -dog' ./photos

# 2. Structured JSONL or ONE Contact Sheet for visual reasoning (<=16 tiles)
picgrep -r --jsonl '-blur person text:/INV-\d+/' ./invoices
picgrep -r --limit 16 --contact-sheet candidates.jpg '-blur person text:/INV-\d+/' ./invoices

# 3. Segmentation, pose, attributes, depth & aesthetic quality
picgrep -r -l 'sky~0.3 hands_up smiling:person shallow_depth high_quality~0.8' ./photos

# 4. Open-vocabulary CLIP / Multilingual SigLIP 2 (EN, Thai, ZH, JA, KO) + strict filters
picgrep -r -l --top 10 '-blur clip:"wild animals in nature" -person' ./photos

# 5. Visual similarity / near-duplicates (0 ML weights, works 100% offline)
picgrep -r --similar ./ref.jpg --top 10 ./photos
```

## Discovering Model Packs & Offline Sandboxes

- **35 packs · 11 bundles · 11 native ONNX runners:** Run `picgrep pack list` or `picgrep pack info <id>` (shows `[COMMERCIAL-SAFE]` / `[NON-COMMERCIAL/RESTRICTED]` badges) or run `picgrep plan --json "<query>"` to find required packs before executing.
- **Bring your own ONNX model:** `picgrep pack add my/model --from hf://owner/repo/model.onnx --role detector --classes a,b`
- **Zero-ML offline filters (0 weights):** `-blur`, `-dark`, `overexposed`, `landscape`, `portrait`, `hd`, whole-image colors (`red`, `blue`, ...), and `--similar <img.jpg>`.
- **Air-gapped sandboxes:** Pass `--no-auto-install` (or `PICGREP_OFFLINE=1`). Preload weights once online via `picgrep setup --with-clip`.
- **Deep references (load only when needed):**
  - Full 35-pack, 11-bundle & license catalog: [`references/packs.md`](references/packs.md)
  - Full DSL grammar, error codes (`E003`/`E101`/`E102`/`E104`/`E105`) & 9 MCP tools: [`references/dsl-and-errors.md`](references/dsl-and-errors.md)
