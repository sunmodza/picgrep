---
name: picgrep
description: Search, count, and filter local images, screenshots, and photo folders with exact object counts, spatial relations, OCR regex, strict negation, duplicate/similar search, open-vocabulary CLIP, and labeled contact sheets — saves 3x-26x vision tokens and prevents >100-image VLM limits.
---

# `picgrep` — Vision Grep CLI for Coding Agents

Use `picgrep` whenever a user asks to search, count, filter, audit, or inspect local images or screenshots. Never open 20–100+ raw images individually or write ad-hoc Python/PIL loops when a single `picgrep` call answers the filter in milliseconds.

## Golden Rules (Maximum Accuracy, Minimum Tokens)

1. **Combine ALL constraints into ONE `picgrep` query** (e.g. `'-dark text:/Error 500/ @top'` or `'person -car -bus -truck'`) — never split filters into separate commands.
2. **Use `-l` whenever you only need matching filenames** (~30× fewer tokens than `--jsonl`). Only use `--jsonl` when you need OCR text, bounding boxes, or scores.
3. **Never double-check pure filter results by opening raw images.** When the user asks to describe or visually reason about multiple matches, generate **ONE** `--contact-sheet candidates.jpg` and inspect only that 1 image.
4. **Prefer `text:/regex/` over nested `"quotes"`** so shells (including Windows PowerShell) never strip inner quotes.

## Essential Commands

```bash
# 1. Filename-only filter (cheapest & fastest — default choice!)
picgrep -r -l '-dark text:/Error 500/ @top' ./images
picgrep -r -l 'person -car -bus -truck' ./photos
picgrep -r -l 'cat{2} on sofa -dog' ./photos

# 2. Structured JSONL (only when you need extracted OCR text, boxes, or scores)
picgrep -r --jsonl '-blur person text:/INV-\d+/' ./invoices

# 3. Hybrid visual reasoning: narrow 100s -> <=16 matches, then view ONE Contact Sheet!
picgrep -r --limit 16 --contact-sheet candidates.jpg '-blur person text:/INV-\d+/' ./invoices

# 4. Open-vocabulary CLIP + strict hybrid filters (requires `clip/open`)
picgrep -r -l --top 11 'clip:"wild animals in nature"' ./photos
picgrep -r -l --top 10 '-blur clip:"wild animals in nature" -person' ./photos

# 5. Visual similarity / near-duplicates (0 ML weights, works 100% offline!)
picgrep -r --similar ./ref.jpg --top 10 ./photos

# 6. Preload verified ONNX weights once before air-gapped/sandboxed sessions
picgrep setup --with-clip
```

## Offline & Sandbox Notes

- **Zero-ML filters work 100% offline with zero weights:** `-blur`, `-dark`, `overexposed`, `landscape`, `portrait`, `hd`, whole-image colors (`red`, `blue`, `green`, ...), and `--similar <img.jpg>`.
- **Air-gapped sandboxes:** Pass `--no-auto-install` (or `PICGREP_OFFLINE=1`). If a neural pack is missing, tell the user to run `picgrep setup` once online.
- **Full DSL syntax, frame anchors, spatial relations, error codes (`E003`/`E101`/`E102`/`E104`/`E105`), and MCP tools:** Read [`references/dsl-and-errors.md`](references/dsl-and-errors.md).
