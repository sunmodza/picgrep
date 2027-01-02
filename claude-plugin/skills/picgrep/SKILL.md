---
name: picgrep
description: Search, count, and filter local images, screenshots, and photo folders with object counting, spatial relations, OCR regex, negation, segmentation, pose, depth, emotion, CLIP and multilingual SigLIP 2, duplicate/similar search, and labeled contact sheets. Opened 13x fewer images than an agent without it in our benchmark and avoids opening more than 100 images in a VLM.
---

# `picgrep`: Vision Grep CLI for Coding Agents

Use `picgrep` whenever a user asks to search, count, filter, audit, or inspect local images or screenshots. Do not open 20-100+ raw images one by one or write ad-hoc Python/PIL loops when a single `picgrep` call answers the filter.

If `picgrep` is not installed on the user's machine, point the user to the installation guide at https://sunmodza.github.io/picgrep/ instead of downloading binaries inside the session.

## Golden Rules (Maximum Accuracy, Minimum Tokens)

1. **Combine ALL constraints into ONE `picgrep` query** (e.g. `'-dark text:/Error 500/ @top'` or `'person -car -bus -truck'`). Do not split filters across separate commands.
2. **Use `-l` whenever you only need matching filenames** (one path per line, a small fraction of the tokens of `--jsonl`). Use `--jsonl` only when you need OCR text, bounding boxes, or scores.
3. **Never double-check pure filter results by opening raw images.** When the user asks to describe or visually reason about multiple matches, generate **ONE** `--contact-sheet candidates.jpg` and inspect only that 1 image.
4. **Prefer `text:/regex/` over nested `"quotes"`** so shells (including Windows PowerShell) never strip inner quotes.
5. **Bare words are visible objects; `text:` reads printed words.** `person` matches a photo of someone, never a name on a page. For scanned invoices write `'-blur text:/INV-\d+/'` without `person`.
6. **Exit code `1` means no match, `2` means an error.** Read stderr when a result looks empty: it says when a word was only guessed by CLIP and which pack would detect it.

## Essential Commands

```bash
# 1. Object counts, exclusions, OCR & frame anchors (default: `-l` for filenames)
picgrep -r -l '-dark text:/Error 500/ @top' ./screenshots
picgrep -r -l 'cat{2} on sofa -dog' ./photos

# 2. Structured JSONL or ONE Contact Sheet for visual reasoning (<=16 tiles)
picgrep -r --jsonl '-blur text:/INV-\d+/' ./invoices
picgrep -r --limit 16 --contact-sheet candidates.jpg '-blur person text:/1042/' ./race-photos

# 3. Segmentation, pose, attributes, depth & image quality (needs the packs listed below)
picgrep -r -l 'sky~0.3 hands_up smiling:person shallow_depth high_quality~0.8' ./photos

# 4. Open-vocabulary CLIP + object/quality filters (needs `clip/open`; English prompts)
picgrep -r -l --top 10 '-blur clip:"wild animals in nature" -person' ./photos

# 5. Visual similarity / near-duplicates (0 ML weights, works offline)
picgrep -r --similar ./ref.jpg --top 10 ./photos

# 6. Check a query and the packs it needs without scanning anything
picgrep plan --json '-blur person near car'
```

Example 3 needs the packs `yolo/coco`, `seg/segformer` (non-commercial license), `pose/movenet`, `face/emotion`, `depth/anything-v2` and `score/image-quality`; `picgrep install` takes one pack or bundle at a time. If `tags/wd14` is installed too, write `seg:sky~0.3`, because both packs know `sky`.

To search paths from stdin, pipe one path per line, or use `--stdin0` for NUL-separated names (`find ./photos -name '*.jpg' -print0 | picgrep -l --stdin0 person`), which also reads names that contain a line break.

## Discovering Model Packs & Offline Sandboxes

- **35 packs · 11 bundles · 11 native ONNX runners:** Run `picgrep pack list` or `picgrep pack info <id>` (shows `[COMMERCIAL-SAFE]` / `[NON-COMMERCIAL/RESTRICTED]` badges), or `picgrep plan --json '<query>'` to find the packs a query needs.
- **Bring your own ONNX model:** `picgrep pack add my/model --from hf://owner/repo/model.onnx --role detector --classes a,b`
- **Zero-ML offline filters (0 weights):** `-blur`, `-dark`, `overexposed`, `landscape`, `portrait`, `hd`, whole-image colors (`red`, `blue`, ...), and `--similar <img.jpg>`.
- **Other languages:** `clip/open` understands English only. For Thai, Chinese, Japanese, Korean and others install `clip/siglip2`; if `clip/open` is installed as well, set `preferred_open_vocab = "clip/siglip2"` at the top of `config.toml`, above the first `[...]` line.
- **Offline sandboxes:** `PICGREP_OFFLINE=1` stops every download. `--no-auto-install` only stops the automatic install of starter packs on first use. Preload weights once online with `picgrep setup --with-clip`.
- **Long screenshots and pages:** `@top`, `@bottom` and all boxes are relative to the whole image, not to the visible viewport. Small text in long images is read in tiles, so a very long page can take several seconds the first time.
- **Formats:** JPEG, PNG, WebP, BMP, TIFF, PNM, GIF (first frame), HEIC/HEIF (through `sips` on macOS, or `heif-convert` from libheif on PATH on Linux and Windows), and camera RAW through the embedded JPEG preview.
- **Deep references (load only when needed):**
  - Full 35-pack, 11-bundle & license catalog: [`references/packs.md`](references/packs.md)
  - DSL grammar, matching rules, error codes (`E001`-`E007`, `E101`-`E107`) & 9 MCP tools: [`references/dsl-and-errors.md`](references/dsl-and-errors.md)
