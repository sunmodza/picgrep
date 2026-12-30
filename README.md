<div align="center">

<img src="docs/assets/logo.png" alt="picgrep logo" width="210" />

**`ripgrep` for images — fast, pluggable Vision Grep CLI in Rust.**

Exact object counts · Spatial relations · Strict negation · OCR regex · Zero-code ONNX packs · SQLite WAL cache · MCP & vLLM handoff

[![CI](https://github.com/sunmodza/picgrep/actions/workflows/ci.yml/badge.svg)](https://github.com/sunmodza/picgrep/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/sunmodza/picgrep?include_prereleases&label=release&color=0ea5e9)](https://github.com/sunmodza/picgrep/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-34d399.svg)](LICENSE)
[![Website](https://img.shields.io/badge/website-Interactive%20Query%20Planner-8b5cf6)](https://sunmodza.github.io/picgrep/)
[![MCP Ready](https://img.shields.io/badge/MCP-Claude%20%7C%20Gemini%20%7C%20Codex-f59e0b)](#ai-agents-mcp--hybrid-vllm)

<br />

<img src="docs/assets/demo_contact_sheet.jpg" alt="Real picgrep output for cat{2} on sofa -dog showing 3 matched scenes and 3 filtered-out scenes (dog detected, only 1 cat, no sofa)" width="880" />

<sub>Real <code>picgrep -r "cat{2} on sofa -dog"</code> output using Megvii YOLOX-S: <b>3 exact matches kept</b> (top), <b>3 filtered out</b> by <code>-dog</code>, <code>cat{2}</code>, and <code>on sofa</code> (bottom).</sub>

</div>

---

## Install in 10 Seconds

The one-line installer sets up the `picgrep` binary, **bundled ONNX Runtime v1.20.1**, and the verified **`@bundle/starter`** packs (`core/quality`, `core/color`, Megvii YOLOX-S, RapidOCR PP-OCRv4) automatically — zero extra setup on macOS, Linux, or Windows.

**macOS / Linux:**
```bash
curl -fsSL https://sunmodza.github.io/picgrep/install.sh | sh
```

**Windows (PowerShell):**
```powershell
irm https://sunmodza.github.io/picgrep/install.ps1 | iex
```

**Scoop (Windows) / Homebrew / Cargo / `cargo-binstall`:**
```bash
scoop install https://raw.githubusercontent.com/sunmodza/picgrep/main/packaging/scoop/picgrep.json
brew install --formula https://raw.githubusercontent.com/sunmodza/picgrep/main/packaging/homebrew/picgrep.rb
cargo binstall picgrep-cli   # or: cargo install --git https://github.com/sunmodza/picgrep picgrep-cli
```

**AI Coding Agents (Claude Code · Codex CLI · Gemini CLI · Pi · OpenCode · Cursor · 20+ Harnesses):**
```bash
npx skills add sunmodza/picgrep                               # Universal skills.sh (20+ harnesses)
/plugin install picgrep --marketplace sunmodza/picgrep        # Claude Code (Skill + MCP server)
pi install git:github.com/sunmodza/picgrep                    # Pi Coding Agent
gemini extensions install https://github.com/sunmodza/picgrep # Gemini CLI Extension
# Codex CLI: $skill-installer https://github.com/sunmodza/picgrep
# Preload verified ONNX weights once for air-gapped/sandboxed agent sessions:
picgrep setup --with-clip
```

<sub>Installed via Cargo or binary-only (`PICGREP_NO_STARTER=1`)? Built-ins (`core/quality`, `core/color`) work offline immediately, and missing starter ONNX packs auto-install on first query (disable in CI with `--no-auto-install` or `PICGREP_OFFLINE=1`).</sub>

```bash
# Search immediately — exact counts, OCR, visual similarity, open-vocab CLIP & hybrid queries
picgrep -r "cat{2} on sofa -dog" ./photos
picgrep -r "-blur person text:/INV-\d+/" ./docs
picgrep -r --top 10 '-blur clip:"wild animals in nature" -person' ./photos
picgrep -r --similar ./ref.jpg --top 10 "-blur -dog" ./photos
picgrep -r -0 "cat{2} on sofa" ./photos | xargs -0 -n 1 echo
```

---

## Why `picgrep`?

| Capability | `picgrep` | CLIP Tools (`rclip`) | Raw VLM / `vLLM` | Dataset UIs (`FiftyOne`) |
|------------|-----------|----------------------|------------------|--------------------------|
| **Exact counts (`cat{2}`)** | **Yes (rule-based)** | No | Unreliable | Python script |
| **Spatial relations (`on`, `left-of`, `@top`)** | **Yes (normalized boxes)** | No | Slow / costly | Python script |
| **Strict negation (`-dog`)** | **Yes (guaranteed 0)** | Weak | Costly | Python script |
| **OCR exact & regex (`text:/INV-\d+/`)** | **Yes (RapidOCR PP-OCRv4)** | No | Slow / costly | Plugin |
| **Custom `.onnx` models (Zero Python)** | **Yes (`manifest.yaml`)** | No | No | Python SDK |
| **Unix pipes, CI exit codes (`0/1/2`), MCP** | **Native single binary** | Partial | API glue | Heavy web server |
| **Cost per 10,000 images** | **Free · Local · 35ms cached** | Local | Expensive tokens | Local server |

---

## How It Works

<p align="center">
  <img src="docs/assets/funnel_shortcircuit.gif" alt="Animated 3-valued short-circuit funnel skipping 50% YOLO and 75% OCR calls" width="880" />
</p>

<p align="center">
  <img src="docs/assets/architecture.svg" alt="picgrep cost-based short-circuit funnel and hybrid vLLM architecture diagram" width="880" />
</p>

---

## Real Benchmarks & Head-to-Head (`VisionGrep-Bench v1.0`)

Measured on **Intel Core Ultra 7 270K Plus** (CPU-only, `picgrep v0.2.1 --release`, `rclip v5.1.6`, `czkawka 12.0.2`) using **official COCO128 ground-truth labels**, 720p UI screenshots, decoy-banner OCR sets, and controlled near-duplicates. Explore interactively at **[sunmodza.github.io/picgrep/benchmarks.html](https://sunmodza.github.io/picgrep/benchmarks.html)** or read **[docs/COMPARISON.md](docs/COMPARISON.md)** & **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

<p align="center">
  <img src="docs/assets/head_to_head.svg" alt="VisionGrep-Bench v1.0 Head-to-Head: picgrep v0.2.1 vs rclip v5.1.6 vs czkawka 12.0.2" width="920" />
</p>

### Head-to-Head Accuracy (F1) & Speed (Ranked queries given Oracle-K upper bound)

| Task | `picgrep v0.2.1` | `rclip v5.1.6` (Oracle-K) | `czkawka 12.0.2` | Takeaway |
|------|------------------|---------------------------|------------------|----------|
| **T1 · Exact Counting** (`person{2}`, COCO128) | **F1 `0.667`** · **`34 ms`** warm | F1 `0.300` · `245 ms` (`-n`) | N/A | **`picgrep` (2.2× F1, 7.2× faster warm)** |
| **T2 · Strict Negation** (`person -car -bus -truck`) | **F1 `0.946`** · **`57 ms`** warm | F1 `0.630` · `267 ms` (`-n`) | N/A | **`picgrep` (+50% F1, 4.7× faster warm)** |
| **T3 · Spatial Anchor + OCR** (`-dark text:/Error 500/ @top`) | **F1 `1.000`** · **`54 ms`** warm | F1 `0.500` · `244 ms` (`-n`) | N/A | **`picgrep` (100% exact vs `@bottom` decoys)** |
| **T4 · OCR Regex + Object QA** (`-blur person text:/INV-\d+/`) | **F1 `1.000`** · **`54 ms`** warm · `4.93 s` (`nano+ocr`) | F1 `0.417` · `243 ms` (`-n`) | N/A | **`picgrep` (2.4× F1; CLIP can't distinguish `INV-` vs `QUOTE-`)** |
| **T5 · Composite Funnel** (`-blur -dark (bottle\|cup) SALE-2026`) | **F1 `0.909`** (P `1.00`) · **`42 ms`** | F1 `0.708` · `260 ms` (`-n`) | N/A | **`picgrep` (+28% F1, 0 false positives)** |
| **T6 · Image Similarity & Near-Dupes** (65 photos) | **F1 `1.000`** · **`55 ms`** (`29 MB`) | F1 `0.833` · `1,161 ms` (`414 MB`) | F1 `0.800` (P `1.00`) · `137 ms` | **`picgrep --similar` (21× faster, 14× less RAM)** |
| **T7a · Open Concept: Wildlife** (`clip:"wild animals in nature"`) | **F1 `1.000`** · `3.09 s` cold (**`259 MB`**) | F1 `0.909` · **`2.97 s`** cold (`492 MB`) · **`240 ms`** warm | N/A | OpenAI ViT-B/32 Q8 vs DataComp FP32 (±9% per img at GT=11); **`picgrep` 1.9× less RAM**, **`rclip` faster warm** |
| **T7b · Unseen Concept (Warm Cache)** (`clip:"outdoor sports..."`) | **F1 `0.526`** · `508 ms` (`136 MB`, **0 vision calls**) | F1 `0.474` · **`244 ms`** (`-n`) | N/A | **100% vision cache hit** + unique hybrid `-blur clip:"..." -person` |
| **1K Scale · CLIP vs CLIP (Apples-to-Apples)** | `15.54 s` cold (**`263 MB`**) · `529 ms` warm (`137 MB`) | **`14.41 s`** cold (`490 MB`) · **`244 ms`** warm (`195 MB`) | N/A | **`rclip`** ~7% faster cold (`b=8`) & 2× faster warm CLIP; **`picgrep`** **1.86× less RAM** |
| **1K Scale · Full Neural `yolo/coco-nano`** | **`14.36 s`** cold (**`75.7 MB`**) · **`88.5 ms`** warm (**`15.5 MB`**) | `14.41 s` cold (`490 MB`) · `244 ms` warm (`195 MB`) | N/A | Same 1K cold speed as `rclip`, **6.5× less cold RAM**, **2.8× faster warm** |
| **1K Scale · Zero-ML Pre-Filter / pHash** | **`336 ms`** (`49.4 MB`) · **`73 ms`** warm (`15.4 MB`) | N/A | **`340 ms`** (`49.6 MB`) | Sub-second pre-filter before neural packs |

> See **[docs/COMPARISON.md](docs/COMPARISON.md)** for **verbatim CLI commands for every task**, checkpoint provenance, sample-variance notes, and the complete **12-tool Pros & Cons matrix** (`picgrep`, `rclip`, `visiongrep`, `mgrep`, `local-image-search`, `imgrep`, `visgrep`, `ocrs`, `czkawka`, `FiftyOne`, `Pixeltable`, `Immich`).

### Real Coding Agent Benchmark (`AgenticBench-V1` — Unmodified Pi Agent, 45 Trials)

Tested on **unmodified `@mariozechner/pi-coding-agent` (`v0.73.1`)** with native default thinking enabled, identical `python3/PIL` across all 3 arms, and blind shuffled datasets across **3 labs** (`anthropic/claude-haiku-5.5`, `openai/gpt-6-luna`, `qwen/qwen4-35b-a3b`). Read the full report in **[docs/AGENTIC_BENCHMARK.md](docs/AGENTIC_BENCHMARK.md)**.

<p align="center">
  <img src="docs/assets/agentic_benchmark.svg" alt="AgenticBench-V1: Unmodified Pi Coding Agent — Baseline vs rclip Skill vs picgrep Skill across 3 Labs" width="920" />
</p>

| Unmodified Pi Coding Agent Arm (15 Trials / Arm) | Avg F1 | Pass Rate | Total Tokens | Images Read (`read`) | Total Cost ($) | Avg Wall Time |
|--------------------------------------------------|--------|-----------|--------------|----------------------|----------------|---------------|
| **`pi_picgrep`** (Official `picgrep` Skill) | **`0.953`** (**#1 on all 3 labs & 5 tasks**) | **`100%`** | **`1.61M`** (**3.2× fewer** vs baseline · **2.4×** vs `rclip`) | **`50`** (**7.8× fewer**) | **`$0.087`** (**1.8× cheaper**) | **`45.2 s`** (**1.85× faster**) |
| **`pi_rclip`** (Official `rclip` Skill) | `0.918` | `100%` | `3.93M` | `270` | `$0.128` | `66.5 s` |
| **`pi_baseline`** (Vanilla Pi + `python3/PIL`) | `0.787` | `86.7%` (2× A2 timeouts) | `5.09M` | `390` | `$0.154` | `83.6 s` |

<p align="center">
  <img src="docs/assets/benchmarks.svg" alt="picgrep Real Pretrained ONNX and 5,000-Image SQLite WAL Cache Benchmarks on COCO128" width="920" />
</p>

### 1. End-to-End Real Pretrained Scenarios

| Domain & Query | Naive (No Short-Circuit) | Funnel Cold (YOLOX-S) | Funnel Cold (YOLOX-Nano) | Warm Cache (2nd Run) | Skipped Model Calls |
|----------------|--------------------------|-----------------------|--------------------------|----------------------|---------------------|
| **Receipt / Invoice QA** (120 photos)<br>`-blur person text:/INV-\d+/` | `23.35 s` | **`13.51 s`** (`1.73×`) | **`5.18 s`** (**`4.51×`**) | **`13 ms`** eng (`407×` wall) | **-50% YOLO · -75% OCR** |
| **E-Commerce Catalog `OR+AND`** (120 photos)<br>`blur \| (-dark (bottle \| cup) text:/SALE-2026/)` | `23.17 s` | **`11.05 s`** (**`2.10×`**) | — | **`11 ms`** eng (`397×` wall) | **-80% YOLO · -62% OCR** |
| **CCTV / Street Traffic** (120 frames)<br>`-blur -dark (person near car \| person near bus \| person near truck)` | `9.10 s` | **`3.24 s`** (**`2.81×`**) | **`0.80 s`** (**`11.36×`**) | **`10 ms`** eng (`283×` wall) | **-63% YOLO** (72 blur/night skipped) |
| **Playwright 720p UI** (120 PNGs)<br>`-dark text:/Error 500/ @top` | `27.66 s` | **`17.90 s`** (`1.54×`) | — | **`10 ms`** eng (`480×` wall) | **-40% OCR** |
| **Pure Rust Heuristics** (1,000 JPEGs)<br>`-blur -dark red` | `435 ms` (`2,298 img/s`) | **`435 ms`** (`42.1 MB` RAM) | — | **`58.0 ms`** wall (`7.5×`) | Zero ONNX (SIMD decode + HSV) |

### 2. Per-Pack Speed Tiers & 5,000-Image Cache Scaling

| Metric | Measured Result |
|--------|-----------------|
| **Pack Latency (60 official COCO128 photos, cold CPU)** | `core/quality` **`0.67 ms`** (`1,496 img/s`) · `core/color` **`1.03 ms`** · `YOLOX-Nano` **`17.46 ms`** (`57 img/s`) · `YOLOX-Tiny` **`25.60 ms`** · `YOLOX-S` **`80.14 ms`** · `RapidOCR` **`118.4 ms`** |
| **SQLite WAL Cache Scaling (5,000 unique-BLAKE3 JPEGs)** | Cold Rust **`1.28 s`** (`3,912 img/s`, `53.3 MB` RAM) → Warm **`174 ms`** engine / **`213.5 ms`** wall (**`28,736 img/s`**, flat **`18.1 MB`** peak RAM) |
| **COCO128 Retuning (`person~0.8 → ~0.25`, `car \| bus \| truck`)** | **`9–11 ms`** engine (`100.0%` cache hit rate, **0 ONNX calls** via `cache_conf_floor = 0.15`) |
| **CLI Output Modes (1,000 cached JPEGs)** | `--limit 5` **`27.3 ms`** · `-c` **`89.0 ms`** · `--jsonl` **`89.1 ms`** (+0.1 ms) · `--contact-sheet` (12 tiles) **`89.7 ms`** |
| **Corrupt-File Resilience (1,000 valid + 20 corrupt JPEGs)** | **`387 ms`** cold · `20 corrupt skipped` · **0 crashes** · exit code `0` |

<details>
<summary>ORT Pipeline Smoke Benchmark (Synthetic ONNX Graph, 300 images — cargo test)</summary>

Measured by `crates/picgrep-engine/tests/real_onnx_e2e.rs` using lightweight synthetic IR v8 / opset 17 `.onnx` graphs to isolate Rust pipeline + SQLite WAL overhead:

| Mode | Wall Time | `yolo` Calls | `ocr` Calls | Speedup |
|------|-----------|--------------|-------------|---------|
| **Naive** | `605 ms` | 300 | 300 | 1.0× |
| **Funnel Short-Circuit (Cold)** | `251 ms` | 120 (`-60%`) | 60 (`-80%`) | **2.4×** |
| **Warm Cache** | `15 ms` | 0 | 0 | **40.3×** |

</details>

---

## Scene Query DSL

| Feature | Examples |
|---------|----------|
| **Quantifiers** | `cat?` · `cat+` · `cat*` · `cat{2}` · `cat{1,3}` · `cat{2,}` |
| **Logic & Negation** | `cat \| dog` · `cat dog` · `cat, dog` · `-dog` · `-(cat \| dog)` |
| **Spatial Relations** | `on` · `in` · `inside` · `near` · `left-of` · `right-of` · `above` · `below` |
| **Frame Anchors** | `@top` · `@bottom` · `@left` · `@right` · `@center` · `@top-left` · `@top-right` · `@bottom-left` · `@bottom-right` |
| **Attributes & Tags** | `red mug` · `smiling:person` · `-blur` · `-dark` · `landscape` · `hd` |
| **OCR** | `text:"Error 500"` · `text:/INV-\d+/` · `text:"Sale" @top-right` |
| **Open-Vocab CLIP** | `clip:"wild animals in nature"` · `semantic:"sunset beach"` · `-blur clip:"wildlife" -person --top 10` |
| **Namespace & Conf** | `factory:box` · `yolo:orange` · `cat~0.7` |

**Unix flags:** `-r` · `-l` · `-0` (`--null` for `xargs -0`) · `-v` · `-c` · `--json` / `--jsonl` · `--limit N` · `-t` (`--top N`) · `--similar <img.jpg>` · `-p` (`--preview` Kitty/Ghostty/iTerm2/Konsole) · `--exclude <glob>` · `--max-image-megapixels <MP>` · `--explain` · `--contact-sheet out.jpg` · `--no-cache` · `--no-auto-install` · `-i` (TUI) · Exit codes: `0` match, `1` no match, `2` error.

**Image formats:** JPEG, PNG, WebP, BMP, TIFF, GIF, PNM, HEIC/HEIF (system codec), plus **16 Camera RAW formats** (`DNG`, `CR2`, `CR3`, `NEF`, `ARW`, `ORF`, `RAF`, `RW2`, `PEF`, `SRW`, etc. via pure-Rust embedded preview extraction).

---

## Built-In Pack Registry (22 Packs · 8 Bundles)

Browse all **22 verified packs & 8 bundles** in the **[Pack Hub](https://sunmodza.github.io/picgrep/packs.html)** or test queries in the **[Query Planner](https://sunmodza.github.io/picgrep/planner.html)**:

| Category | Packs | Highlights |
|----------|-------|------------|
| **Built-In (0 MB)** | `core/quality`, `core/color` | Blur/dark/aspect (~0.3ms), whole-image + per-box HSV colors (~0.4ms) |
| **COCO Detectors** | `yolo/coco-nano` (3.5 MB), `yolo/coco-tiny`, `yolo/coco` (S), `yolo/coco-m`, `yolo/coco-l` | Official Megvii YOLOX family (Apache-2.0, 80 COCO classes, SHA-256 verified) |
| **Domain Detectors** | `face/yolo`, `plate/anpr`, `doc/layout`, `safety/fire-smoke` | Human faces, vehicle license plates, PDF tables/figures/formulas, fire & smoke |
| **OCR Engines** | `ocr/english` (10.9 MB), `ocr/rapid` (PP-OCRv4), `ocr/server` (194 MB) | Fast English UI/Playwright OCR, multilingual ZH/EN, high-accuracy server OCR |
| **Safety & Forensics** | `safety/nsfw`, `forensics/ai-detect`, `forensics/deepfake` | NSFW moderation, AI-generated vs Real, deepfake detection (ViT INT8) |
| **Open-Vocab & VLM** | `clip/open` (INT8), `vllm/qwen25-vl`, `vllm/gemma3-vision`, `ollama/vision`, `grounding/dino` | Zero-shot CLIP ViT-B/32 + Tier-2 vLLM / Ollama / Grounding DINO bridges |
| **Curated Bundles** | `@bundle/starter`, `@bundle/lite`, `@bundle/qa`, `@bundle/ecommerce`, `@bundle/cctv`, `@bundle/moderation`, `@bundle/docs`, `@bundle/pro` | One-command setup: `picgrep install @bundle/cctv` |

---

## AI Agents (MCP) & Hybrid vLLM

Connect `picgrep mcp` to **Claude Code**, **Gemini CLI**, or **Codex** (`picgrep_plan`, `picgrep_search`, `picgrep_models`, `picgrep_vocab`, `picgrep_explain`, `picgrep_contact_sheet`):

```json
{
  "mcpServers": {
    "picgrep": { "command": "picgrep", "args": ["mcp"] }
  }
}
```

Use `picgrep` as a fast local pre-filter before sending surviving candidates to **vLLM** (`Qwen2.5-VL` / `Gemma-3`) — cutting VLM token spend by **10×–50×**:

```bash
picgrep plan "-blur smiling:person near forklift"
picgrep -r --limit 24 --contact-sheet candidates.jpg "-blur person" ./cctv
```

---

## Community Pack Registry

- **Tier 1 (Zero Python)**: Point `manifest.yaml` to any `.onnx` + SHA-256 (`preprocess`: `color_order`, `scale`, `pad_value`, `letterbox_align`, `decode_grid`, `dict_file`).
- **Tier 2 (Isolated Plugins)**: Wrap PyTorch / Grounding DINO / vLLM over JSON-RPC 2.0 (`picgrep trust <pkg>`).
- **Contribute a Pack in 30s**: Use the **[Web Pack Builder](https://sunmodza.github.io/picgrep/submit.html)** (pre-fills a GitHub PR with automatic CI validation) or read [`registry/CONTRIBUTING.md`](registry/CONTRIBUTING.md).
- Docs: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/AGENTIC_BENCHMARK.md`](docs/AGENTIC_BENCHMARK.md) · [`PRIVACY.md`](PRIVACY.md) · [`SECURITY.md`](SECURITY.md)

## License

Licensed under the [MIT License](LICENSE).
