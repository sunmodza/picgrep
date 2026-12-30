---
name: picgrep
description: Search, count, and filter local images, screenshots, and photo folders with exact object counts, spatial relations, OCR regex, strict negation, duplicate/similar search, open-vocabulary CLIP, and labeled contact sheets — saves 3x-26x vision tokens and prevents >100-image VLM limits.
---

# picgrep — Vision Grep Skill for Local Images

Use the locally installed `picgrep` CLI whenever a user asks to search, count, filter, audit, or inspect local images, Playwright screenshots, or photo directories. Prefer a single `picgrep` call over opening dozens of raw images individually or writing ad-hoc Python scripts.

If `picgrep` is not installed yet on the user's machine, point the user to the official installation guide at https://sunmodza.github.io/picgrep/ instead of downloading binaries inside the session.

## Golden Rules (High Accuracy, Low Token Usage)

1. **Combine all constraints into one query** (for example `'-dark text:/Error 500/ @top'` or `'person -car -bus -truck'`). Avoid splitting filters across multiple commands.
2. **Use `-l` for filename-only tasks.** It outputs one path per line and uses roughly 30x fewer tokens than `--jsonl`. Use `--jsonl` only when extracted OCR text, bounding boxes, or confidence scores are required.
3. **Do not open raw images to double-check pure filter results.** When the user asks to describe or visually reason about multiple matched images, generate a single `--contact-sheet candidates.jpg` and inspect only that one image.
4. **Prefer `text:/regex/` over nested double quotes** so shells never strip inner quotes.

## Common Commands

Filter light-mode screenshots with an Error 500 banner at the top (filenames only):

```bash
picgrep -r -l '-dark text:/Error 500/ @top' ./images
```

Find photos with at least one person and zero road vehicles:

```bash
picgrep -r -l 'person -car -bus -truck' ./photos
```

Count exact object instances with spatial relations and strict negation:

```bash
picgrep -r -l 'cat{2} on sofa -dog' ./photos
```

Extract structured OCR matches as JSONL:

```bash
picgrep -r --jsonl '-blur person text:/INV-\d+/' ./invoices
```

Generate one labeled contact sheet for visual inspection (up to 16 tiles):

```bash
picgrep -r --limit 16 --contact-sheet candidates.jpg '-blur person text:/INV-\d+/' ./invoices
```

Run open-vocabulary CLIP queries or hybrid CLIP plus strict object filters:

```bash
picgrep -r -l --top 11 'clip:"wild animals in nature"' ./photos
picgrep -r -l --top 10 '-blur clip:"wild animals in nature" -person' ./photos
```

Find visually similar or near-duplicate images (zero ML weights, works offline):

```bash
picgrep -r --similar ./ref.jpg --top 10 ./photos
```

## Offline and Sandbox Behavior

- Zero-ML filters work completely offline with zero downloaded weights: `-blur`, `-dark`, `overexposed`, `landscape`, `portrait`, `hd`, whole-image colors (`red`, `blue`, `green`), and `--similar`.
- In offline sandboxes, pass `--no-auto-install`. If a neural model pack is missing, ask the user to run `picgrep setup` once outside the sandbox.
- For the complete DSL grammar, frame anchors, spatial relations, and error recovery codes, read `references/dsl-and-errors.md`.
