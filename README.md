<div align="center">

# picgrep

**`ripgrep` for images — deterministic, pluggable-model vision grep CLI in Rust.**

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

**macOS / Linux:**
```bash
curl -fsSL https://sunmodza.github.io/picgrep/install.sh | sh
```

**Windows (PowerShell):**
```powershell
irm https://sunmodza.github.io/picgrep/install.ps1 | iex
```

**From source (Rust / Cargo):**
```bash
cargo install --git https://github.com/sunmodza/picgrep picgrep-cli
```

**Install starter models (`core/quality`, `core/color`, YOLOX-S, RapidOCR PP-OCRv4 — SHA-256 verified):**
```bash
picgrep install @bundle/starter
picgrep doctor
```

---

## Why `picgrep`?

| Capability | `picgrep` | CLIP Tools (`rclip`) | Raw VLM / `vLLM` | Dataset UIs (`FiftyOne`) |
|------------|-----------|----------------------|------------------|--------------------------|
| **Exact counts (`cat{2}`)** | **Yes (deterministic)** | No | Unreliable | Python script |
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

## Real Benchmarks

### Real Pretrained Weights (Megvii YOLOX-S + RapidOCR PP-OCRv4)

- **Dataset**: 120 real 640×480 JPEG photos (60 blurry, 30 sharp street/bus, 18 sharp dog without invoice text, 12 sharp dog + `INV-2026xx` banner)
- **Query**: `-blur dog text:/INV-\d+/` · **Hardware**: Intel Core Ultra 7 270K Plus (Windows `onnxruntime.dll` v1.17 CPU EP)

| Mode | Wall Time | `yolo/coco` (YOLOX-S) | `ocr/rapid` (PP-OCRv4) | Speedup |
|------|-----------|-----------------------|------------------------|---------|
| **Naive (No Short-Circuit)** | `25.69 s` | 120 (`9.71 s`) | 120 (`15.93 s`) | 1.0× |
| **Funnel Short-Circuit (Cold)** | **`12.32 s`** | 60 (**`-50%`**) | 30 (**`-75%`**) | **2.1×** |
| **Warm SQLite WAL Cache** | **`35 ms`** (`15 ms` engine) | 0 | 0 | **734×** |

<details>
<summary>ORT Pipeline Smoke Benchmark (Synthetic ONNX Graph, 300 images)</summary>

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
| **Namespace & Conf** | `factory:box` · `yolo:orange` · `cat~0.7` |

**Unix flags:** `-r` · `-l` · `-v` · `-c` · `--json` / `--jsonl` · `--limit N` · `--explain` · `--contact-sheet out.jpg` · `--no-cache` · `-i` (TUI) · Exit codes: `0` match, `1` no match, `2` error.

---

## Built-In Pack Registry (22 Packs · 8 Bundles)

Browse all **22 verified packs & 8 bundles** in the **[Interactive Pack Hub & Query Planner](https://sunmodza.github.io/picgrep/#packs)** or search in your terminal (`picgrep search`):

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
- **Contribute a Pack in 30s**: Use the **[Web Pack Manifest Builder](https://sunmodza.github.io/picgrep/#contribute)** (pre-fills a GitHub PR with automatic CI validation) or read [`registry/CONTRIBUTING.md`](registry/CONTRIBUTING.md).
- Docs: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/SKILL.md`](docs/SKILL.md)

## License

Licensed under the [MIT License](LICENSE).
