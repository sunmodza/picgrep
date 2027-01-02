<div align="center">

<img src="docs/assets/logo.png" alt="picgrep logo" width="180" />

<h3><code>ripgrep</code> for local images — built for terminals, CI, and AI coding agents.</h3>

Count objects · Check spatial layout · Match OCR text · Filter exclusions · Find duplicates · Search with CLIP<br />
<b>100% local · Offline-ready · Read-only · Zero telemetry</b>

<br />

[![#1 on Show HN](https://img.shields.io/badge/Show%20HN-%231-ff6600?logo=ycombinator&logoColor=white)](https://news.ycombinator.com/item?id=51129845)
[![CI](https://github.com/sunmodza/picgrep/actions/workflows/ci.yml/badge.svg)](https://github.com/sunmodza/picgrep/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/sunmodza/picgrep?include_prereleases&label=release&color=0ea5e9)](https://github.com/sunmodza/picgrep/releases)
[![MCP Registry](https://img.shields.io/badge/MCP%20Registry-active-f59e0b)](https://registry.modelcontextprotocol.io/v0/servers?search=io.github.sunmodza/picgrep)
[![Website](https://img.shields.io/badge/website-Pack%20Hub%20%26%20Planner-8b5cf6)](https://sunmodza.github.io/picgrep/)
[![License: MIT](https://img.shields.io/badge/license-MIT-34d399.svg)](LICENSE)

<br />

<img src="docs/assets/demo_contact_sheet.jpg" alt="Detections from picgrep for cat{2} on sofa -dog showing 3 matched scenes and 3 filtered-out scenes (layout composed for illustration)" width="880" />

<sub>Detections from <code>picgrep -r "cat{2} on sofa -dog"</code> (layout composed for illustration): <b>3 matches kept</b> (top), <b>3 filtered out</b> because of <code>-dog</code>, only 1 cat, or no sofa (bottom).</sub>

</div>

---

## Install in 10 Seconds

One command installs `picgrep`, bundles ONNX Runtime, and sets up the starter models (blur/color, object detection, and OCR) on macOS, Linux, and Windows:

```bash
# macOS / Linux
curl -fsSL https://sunmodza.github.io/picgrep/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://sunmodza.github.io/picgrep/install.ps1 | iex
```

<details>
<summary>Other install & update options (Homebrew, Scoop, Cargo, Docker, self-update)</summary>

```bash
# Update anytime (verifies SHA-256 and safely swaps binaries even on Windows)
picgrep update              # update to latest release (or `picgrep update --check`)

# Package managers
brew tap sunmodza/picgrep https://github.com/sunmodza/picgrep
brew install sunmodza/picgrep/picgrep
scoop install https://raw.githubusercontent.com/sunmodza/picgrep/main/packaging/scoop/picgrep.json
cargo install --git https://github.com/sunmodza/picgrep picgrep-cli   # needs Rust 1.92+

# Docker: search the current folder, or start the MCP server over stdio
docker run --rm -v "$PWD:/data:ro" ghcr.io/sunmodza/picgrep:latest -r "-blur" /data
docker run -i --rm -v "$PWD:/data:ro" -v picgrep-cache:/var/cache/picgrep ghcr.io/sunmodza/picgrep:latest
```

- **Linux:** the prebuilt binary needs x86_64 and glibc 2.28 or newer.
- **Cargo:** brings no ONNX Runtime. Put the library into `~/.picgrep/runtime` or point `ORT_DYLIB_PATH` to it before you use model queries.
- **Docker:** paths start with `/data`. The `picgrep-cache` volume keeps downloaded models. `/data` is read-only here, so write contact sheets to another mounted folder.

</details>

Run your first queries immediately:

```bash
# Object counts, positions, and exclusions
picgrep -r "cat{2} on sofa -dog" ./photos

# QA screenshots: sharp, light-mode pages with "Error 500" near the top
picgrep -r -l '-dark text:/Error 500/ @top' ./screenshots

# Invoices: sharp scans with an invoice number printed on them
picgrep -r '-blur text:/INV-\d+/' ./invoices

# Race photos: a person is visible in the shot AND "1042" is readable (e.g. on a bib)
picgrep -r '-blur person text:/1042/' ./race-photos

# Open-ended CLIP search combined with object/quality filters
picgrep -r --top 10 '-blur clip:"wild animals in nature" -person' ./photos

# Find visually similar or near-duplicate photos (works offline, zero models needed)
picgrep -r --similar ./ref.jpg --top 10 ./photos

# Render matches into one labeled grid image (great for quick review or Vision LLMs)
picgrep -r --limit 16 --contact-sheet review.jpg '-blur person text:/1042/' ./race-photos
```

**Windows PowerShell 5.1** removes double quotes inside an argument. Write them as `\"` there (`'-blur clip:\"wild animals in nature\" -person'`), or use `text:/.../`, which needs none.

**How to read a query:** bare words like `person`, `cat`, and `sofa` are **things visible in the picture**, found by an object detector. Only `text:` reads **words written in the picture**. So `person` matches a photo of someone, never the word "person" or a name on an invoice. Run `picgrep vocab` to list the words you can use, or see [docs/PACKS.md](docs/PACKS.md) for what each model pack detects.

**Good to know before you trust a count:**

- **Counts are per image.** Burst shots are not grouped first, so 5 shots of the same 2 cats are 5 matches for `cat{2}`. `--similar` finds lookalikes but does not merge them.
- **Detectors make mistakes.** Add `--explain` to see the count and confidence threshold behind each result, or `--contact-sheet review.jpg` to see the boxes drawn on the matches.
- **Too many false positives?** Raise the threshold: `cat~0.7{2}` counts only cats detected with at least 70% confidence.
- **Missing a photo?** Lower the threshold of the object that is hard to recognize: `cat{2} on sofa~0.2 -dog`. In close-ups the sofa is often just a patch of fabric, which scores below the default of 0.35.
- **Long screenshots:** `@top`, `@bottom` and boxes are relative to the whole image, not to the visible screen. Small text in long pages is read in tiles, so a very long page takes several seconds the first time.

---

## Built for AI Coding Agents

Vision models hit image limits and burn millions of tokens when asked to inspect folders of screenshots, UI diffs, or photo datasets. `picgrep` lets your agent **filter locally in milliseconds**, return matching file paths or JSON, or hand back **one labeled contact sheet** instead of opening 50 raw images.

### Real Coding Agent Results (`AgenticBench-V1`)

Measured on unmodified **`@mariozechner/pi-coding-agent`** across **3 labs** (Claude Haiku 5.5, GPT-6 Luna, Qwen4 35B — **45 live trials, 1 run per model × arm × task** on blind shuffled folders with identical Python/PIL tools in every arm, using `picgrep v0.3.7` vs `rclip v5.1.6`). Read the full report in **[docs/AGENTIC_BENCHMARK.md](docs/AGENTIC_BENCHMARK.md)**.

<p align="center">
  <img src="docs/assets/agentic_benchmark.svg" alt="AgenticBench-V1: Unmodified Pi Coding Agent — Baseline vs rclip Skill vs picgrep Skill across 3 Labs" width="900" />
</p>

> **Early alpha:** `picgrep` is still in early alpha, so these scores may fluctuate between versions and between runs.

| Agent Setup (15 Trials / Arm) | Avg Accuracy (F1) | Pass Rate | Total Tokens | Images Opened | Total API Cost | Avg Speed |
|-------------------------------|-------------------|-----------|--------------|---------------|----------------|-----------|
| **Agent + `picgrep` Skill** | **`0.880`** | **`93.3%`** | **`2.27M`** (**1.4× fewer**) | **`27`** (**13× fewer**) | **`$0.084`** (**1.8× cheaper**) | **`38.1 s`** (**2.1× faster**) |
| **Agent + `rclip` Skill** | `0.829` | **`93.3%`** | `4.10M` | `446` | `$0.205` | `79.2 s` |
| **Vanilla Agent (Python/PIL)** | `0.715` | `73.3%` | `3.22M` | `357` | `$0.154` | `80.7 s` |

> `picgrep` is strongest on exclusion queries (*"people with no cars, buses, or trucks"*): F1 `0.946` with **12× fewer tokens** and **no images opened**, while the vanilla agent ran out of time on all three models. It is not better at everything: on open-ended wildlife searches it tied on accuracy and used more tokens, and it came last when people had to be excluded too, because one agent saved its answer in the wrong folder. With 1 run per cell, small differences mean little.

### Connect to Your Agent in One Command

**Option 1 — Agent Skill (best for agents with a terminal: Claude Code, Codex, Gemini CLI, Pi, Cursor, OpenCode):**
```bash
npx skills add sunmodza/picgrep                               # Works across 20+ coding agents
/plugin install picgrep --marketplace sunmodza/picgrep        # Claude Code (Skill + MCP)
gemini extensions install https://github.com/sunmodza/picgrep # Gemini CLI
pi install git:github.com/sunmodza/picgrep                    # Pi Coding Agent
# Codex CLI: $skill-installer https://github.com/sunmodza/picgrep
```

**Option 2 — MCP Server (best for apps without a terminal: Claude Desktop, Cursor, Windsurf, Cline):**

Published on the **[Official MCP Registry](https://registry.modelcontextprotocol.io/v0/servers?search=io.github.sunmodza/picgrep)** (`io.github.sunmodza/picgrep`) and listed on **[Glama MCP](https://glama.ai/mcp/servers/sunmodza/picgrep)** (browse tools, check server score, or test with [MCP Inspector](https://glama.ai/mcp/inspector)). Exposes 9 typed tools (`picgrep_search`, `picgrep_contact_sheet`, `picgrep_packs`, `picgrep_install`, `picgrep_add_pack`, `picgrep_plan`, `picgrep_explain`, `picgrep_models`, `picgrep_vocab`) over local stdio. `picgrep_install` takes pack and bundle names only, never external plugins:

```json
{
  "mcpServers": {
    "picgrep": { "command": "picgrep", "args": ["mcp"] }
  }
}
```

<sub>**Using an offline sandbox?** Run `picgrep setup --with-clip` once outside the sandbox to preload verified models, then set `PICGREP_OFFLINE=1` to stop every download. `--no-auto-install` stops only the automatic install on first use.</sub>

---

## Why `picgrep`?

| What you need | `picgrep` | CLIP search (`rclip`) | Sending images to a VLM | Dataset UIs (`FiftyOne`) |
|---------------|-----------|-----------------------|-------------------------|--------------------------|
| **Object counting (`cat{2}`)** | **Yes** | No | Often miscounts | Python script |
| **Positions & regions (`on`, `left-of`, `@top`)** | **Yes** | No | Slow & pricey | Python script |
| **Exclusions (`-dog`)** | **Yes (detector-based)** | Weak | Pricey | Python script |
| **OCR & regex (`text:/INV-\d+/`)** | **Yes (built-in)** | No | Slow & pricey | Extra plugin |
| **Open-ended concepts & duplicates** | **Yes (`clip:` + `--similar`)** | Yes | Yes | Plugin |
| **Custom `.onnx` models** | **Drop-in YAML (no Python)** | No | No | Python SDK |
| **Unix pipes, CI exit codes & Agents** | **Single binary + Skill + MCP** | Partial | Custom glue code | Heavy web server |

---

## Fast by Design: Cheapest Checks First

`picgrep` never wastes time running heavy models on images that already fail cheap checks. Every query runs from cheapest to most expensive — stopping on an image the moment the result is decided — and caches detections locally so repeat queries and threshold tweaks finish in milliseconds.

<p align="center">
  <img src="docs/assets/funnel_shortcircuit.gif" alt="picgrep short-circuit pipeline skipping 50% of object detection and 75% of OCR calls" width="860" />
</p>

---

## Benchmarks

Tested on CPU-only **Intel Core Ultra 7 270K Plus**: head-to-head comparison vs `rclip v5.1.6` & `czkawka 12.0.2` ([docs/COMPARISON.md](docs/COMPARISON.md)), plus 5,000-image cache scaling and short-circuit speed ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)), all measured with **`picgrep v0.3.7`** (same-model YOLOX-S short-circuit yields `1.54×`–`2.48×`, while `3.58×` / `7.87×` swap to smaller YOLOX-Nano, which finds slightly less, and 72 of 120 street frames are blurry/dark). Explore interactively at **[sunmodza.github.io/picgrep/benchmarks.html](https://sunmodza.github.io/picgrep/benchmarks.html)**.

<p align="center">
  <img src="docs/assets/head_to_head.svg" alt="Head-to-head accuracy, speed, and memory comparison: picgrep vs rclip vs czkawka" width="900" />
</p>

> **Early alpha:** `picgrep` is still in early alpha, so these scores may fluctuate between versions and between runs.

| Benchmark | `picgrep` | `rclip` *(top-K)* | `czkawka` | Highlights |
|-----------|-----------|-------------------|-----------|------------|
| **Object Counting** (`person{2}`) | **F1 `0.667`** · `28 ms` cached | F1 `0.300` · `226 ms` | — | **2.2× higher F1**, **8.0× faster** cached |
| **Exclusion Filtering** (`person -car -bus -truck`) | **F1 `0.946`** · `29 ms` cached | F1 `0.630` · `261 ms` | — | **+50% F1**, **8.9× faster** cached |
| **UI Screenshot OCR + Position** (`-dark text:/Error 500/ @top`) | **F1 `1.000`** · `28 ms` cached | F1 `0.500` · `245 ms` | — | **F1 `1.000`** (ignores `@bottom` decoys) |
| **Invoice Regex + Object QA** (`-blur person text:/INV-\d+/`) | **F1 `1.000`** · `35 ms` cached | F1 `0.500` · `252 ms` | — | **2.0× higher F1**, **7.2× faster** cached |
| **Similar / Near-Duplicate Photos** (`--similar`) | **F1 `1.000`** · `43 ms` (`40 MB`) | F1 `0.833` · `1.95 s` (`480 MB`) | F1 `0.800` · `132 ms` (`44 MB`) | **45× faster & 12× less RAM** than `rclip` |
| **Open-Concept CLIP** (`clip:"wild animals..."`) | **F1 `1.000`** · `1.96 s` (`264 MB`) | F1 `0.909` · `2.48 s` (`480 MB`) | — | **1.8× less RAM**; `rclip` is faster on warm CLIP (`236 ms` vs `438 ms`) |
| **1,000 Images (CLIP vs CLIP)** | **`9.54 s`** cold (**`267 MB`**) | `14.14 s` cold (`490 MB`) | — | **1.5× faster** cold (quantized model), **1.8× less RAM**; `rclip` 2× faster warm |
| **1,000 Images (Fast Pre-Filter / YOLO-Nano)** | **`142 ms`** blur/dark · **`9.55 s`** YOLO-Nano (**`88 MB`**) | `14.14 s` (`490 MB`) | `340 ms` (`52 MB`) | **5.6× less RAM** than `rclip` |
| **5,000 Images (Cached Re-Query)** | **`110 ms`** (`45,455 img/s`, **`23 MB`** RAM) | — | — | Low memory + corrupt files skipped safely |

---

## Query Syntax

| Feature | Examples |
|---------|----------|
| **Object counts** | `cat?` (0–1) · `cat+` (1+) · `cat{2}` (2 detected) · `cat{1,3}` · `cat{2,}` |
| **Logic & exclusions** | `cat \| dog` (OR) · `cat dog` (AND) · `-dog` (exclude `dog`) · `-(cat \| dog)` |
| **Positions** | `on` · `in` · `inside` · `near` · `left-of` · `right-of` · `above` · `below` |
| **Frame regions** | `@top` · `@bottom` · `@left` · `@right` · `@center` · `@top-left` · `@bottom-right` |
| **Quality & color** | `-blur` · `-dark` · `overexposed` · `landscape` · `hd` · `red mug` |
| **OCR text & regex** | `text:"Error 500"` · `text:/INV-\d+/` · `text:"Sale" @top-right` |
| **Segmentation, Pose & Depth** | `sky~0.3` · `hands_up` · `smiling:person` · `shallow_depth` · `high_quality~0.8` (each needs its pack) |
| **Open-vocab CLIP / SigLIP 2** | `clip:"wild animals in nature"` · `clip:"แมวสองตัวนอนบนโซฟา"` (other languages need `clip/siglip2`) |
| **Model & confidence** | `yolo:orange` · `factory:box` · `person~0.75` |

`-` excludes the next word, or the relation that starts with it (`-cat on sofa`). With adjectives use parentheses: `-(red car)` excludes red cars, `-(cat on red sofa)` cats on a red sofa. If both `clip/open` (English only) and `clip/siglip2` are installed, `clip:` uses `clip/open`; set `preferred_open_vocab = "clip/siglip2"` in `~/.picgrep/config.toml` to change that (`preferred_ocr` does the same for OCR packs). The line must stand at the top of the file, above the first `[...]` line.

**Everyday CLI flags:** `-r` (recursive) · `-l` (paths only) · `-0` (`xargs -0`) · `--stdin0` (NUL-separated paths from stdin) · `-c` (count) · `-v` (invert) · `--json` / `--jsonl` · `--limit N` · `--top N` · `--similar <img.jpg>` · `--contact-sheet out.jpg` · `--explain` (plan, cache hits and per-image reasons while searching; `picgrep plan "<query>"` only plans) · `-p` (terminal image preview) · `-i` (interactive TUI in a terminal: `Tab` completes, `Enter` searches, `PgUp`/`PgDn` scroll, `Esc` quits) · Exit codes: `0` found, `1` none, `2` error.

**Paths on stdin:** pipe one image path per line, or add `--stdin0` for NUL-separated names, for example `find ./photos -name '*.jpg' -print0 | picgrep --stdin0 'person'`. With `--stdin0`, names that contain a line break are read correctly.

**Supported formats:** JPEG, PNG, WebP, BMP, TIFF, GIF (first frame), PNM, HEIC/HEIF (through `sips` on macOS, or `heif-convert` from libheif on PATH on Linux and Windows), plus **16 Camera RAW formats** through their embedded JPEG preview (`DNG`, `CR2`, `CR3`, `NEF`, `ARW`, `ORF`, `RAF`, `RW2`, etc.).

---

## Model Packs & Custom Models

`picgrep` ships with **31 runnable packs, 4 templates for external models, and 11 curated bundles** across **11 native Rust ONNX runners** — browse them in **[docs/PACKS.md](docs/PACKS.md)** (full license & commercial-safety matrix), the **[Pack Hub](https://sunmodza.github.io/picgrep/packs.html)**, or via `picgrep pack list` / `picgrep pack info <id>`:

| Category | Included Packs |
|----------|----------------|
| **Built-In (0 MB, instant)** | `core/quality` (blur, dark, aspect, resolution), `core/color` (whole-image & per-object colors) |
| **Object Detection (YOLO & DETR)** | `yolo/coco-nano` (3.5 MB) to `yolo/coco-l`, `detr/rtdetr-v2` (RT-DETR v2), `detr/rfdetr` (RF-DETR) |
| **Segmentation & MediaPipe** | `seg/mediapipe-selfie` (462 KB, Apache-2.0), `seg/segformer` (150 ADE20K classes, `sky~0.3`, NVIDIA-NonCommercial) |
| **Pose, Face & Attributes** | `pose/movenet` (8.9 MB, Apache-2.0, `hands_up`/`standing`), `pose/yolo` (AGPL-3.0), `face/yolo` (AGPL-3.0), `face/emotion` (`smiling:person`), `face/arcface` (Research-Only) |
| **Specialized Detection & OCR** | `plate/anpr`, `doc/layout`, `safety/fire-smoke` (all AGPL-3.0), `ocr/english`, `ocr/rapid`, `ocr/server` |
| **Quality, Depth & Taggers** | `depth/anything-v2` (`shallow_depth`, `close_subject`, `deep_scene`), `score/image-quality` (`high_quality~0.8`), `tags/wd14`, `embed/dinov2` |
| **Moderation & Forensics** | `safety/nsfw`, `forensics/ai-detect`, `forensics/deepfake` |
| **Open-Vocab & VLM Templates** | `clip/open` (CLIP ViT-B/32, MIT), `clip/siglip2` (Multilingual SigLIP 2: Thai/EN/ZH/JA/KO, Apache-2.0); `grounding/dino`, `ollama/vision`, `vllm/*` are protocol templates that need your own adapter |
| **11 One-Command Bundles** | Commercial-safe (MIT/Apache-2.0): `@bundle/starter`, `@bundle/lite`, `@bundle/qa`, `@bundle/ecommerce`, `@bundle/multilingual` · With AGPL/Non-Commercial packs: `@bundle/docs`, `@bundle/cctv`, `@bundle/moderation`, `@bundle/portraits`, `@bundle/pro`, `@bundle/vision-pro` |

> **License & Commercial Safety:** `picgrep pack list` and `picgrep pack info <id>` show the license safety of every pack and bundle: `[COMMERCIAL-SAFE]` or `[NON-COMMERCIAL/RESTRICTED]` for packs, and a warning that names the restricted packs for bundles. Pass `--commercial-only` to enforce MIT/Apache-2.0 models only. See **[docs/PACKS.md](docs/PACKS.md)** for full details (including `face/arcface` alignment notes).

**Bring your own model (Hugging Face or local `.onnx` — auto-validated, zero Python):**
```bash
# Add any ONNX model from Hugging Face (auto SHA-256, config.json id2label & live ONNX dry-run validation)
picgrep pack add my/helmet --from hf://owner/repo/helmet.onnx --role detector --classes helmet,vest

# Or add a local .onnx / manifest.yaml and validate anytime
picgrep pack add factory/defect --from ./defect.onnx --role detector --classes scratch,dent
picgrep pack validate --all
```
- Supports private Hugging Face repos via `HF_TOKEN`, custom Python/PyTorch/VLM plugins over JSON-RPC (approved with `picgrep trust <pkg>`, asked again when the version or command changes), and community submissions via the **[Web Pack Builder](https://sunmodza.github.io/picgrep/submit.html)** ([`registry/CONTRIBUTING.md`](registry/CONTRIBUTING.md)).
- Missing a model? **[Request a pack](https://github.com/sunmodza/picgrep/issues/new?template=pack-request.yml)**. Want to help? Read **[CONTRIBUTING.md](CONTRIBUTING.md)** and start with a **[good first issue](https://github.com/sunmodza/picgrep/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)**.

---

## Roadmap

The version number shows how mature `picgrep` is, not how many features it has. It rises by 0.1 when correct results, reliability, benchmarks, stability, safety or ease of use reach the next level, with evidence that anyone can check.

- **0.9:** every area is measured. **1.0:** every area is proven in real use.
- See the levels, where we are today, and where we are heading in **[docs/ROADMAP.md](docs/ROADMAP.md)**.

---

## Privacy, Docs & License

- **100% local & read-only:** Never modifies your image directories and sends zero telemetry ([`PRIVACY.md`](PRIVACY.md) · [`SECURITY.md`](SECURITY.md)).
- **Deep dives:** [`docs/PACKS.md`](docs/PACKS.md) · [`docs/AGENTIC_BENCHMARK.md`](docs/AGENTIC_BENCHMARK.md) · [`docs/COMPARISON.md`](docs/COMPARISON.md) · [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **License:** [MIT License](LICENSE)

---

### Listed On

[![Glama MCP](https://glama.ai/mcp/servers/sunmodza/picgrep/badges/score.svg)](https://glama.ai/mcp/servers/sunmodza/picgrep)
[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-sunmodza-picgrep-26dbd1c6/badge.svg)](https://www.tensorblock.co/mcp/servers/github-sunmodza-picgrep-26dbd1c6)
[![Listed in Awesome MCP Servers](https://sagargupta.online/awesome-mcp-servers/badge.svg)](https://github.com/Sagargupta16/awesome-mcp-servers)
