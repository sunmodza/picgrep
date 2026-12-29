# picgrep

**Deterministic, pluggable-model vision grep CLI in Rust.**  
Exact object counts, spatial relations, OCR regex, zero-code ONNX packs, SQLite WAL caching, and hybrid **vLLM** handoff — in a single binary.

**[Live Website & Interactive Query Planner](https://sunmodza.github.io/picgrep/)** · **[CI Status](https://github.com/sunmodza/picgrep/actions)** · **MIT License**

<p align="center">
  <img src="docs/assets/demo_terminal.gif" alt="picgrep CLI demo: picgrep plan, real YOLOX-S + RapidOCR short-circuit run, and 35ms warm cache" width="880" />
</p>

<p align="center">
  <img src="docs/assets/demo_contact_sheet.jpg" alt="Real picgrep output for cat{2} on sofa -dog showing 3 matched scenes and 3 filtered-out scenes (dog detected, only 1 cat, no sofa)" width="880" />
  <br />
  <sub>Real <code>picgrep -r "cat{2} on sofa -dog"</code> results using Megvii YOLOX-S: 3 exact matches kept (top), 3 excluded by <code>-dog</code>, <code>cat{2}</code>, and <code>on sofa</code> (bottom).</sub>
</p>

---

## How It Works

<p align="center">
  <img src="docs/assets/funnel_shortcircuit.gif" alt="Animated 3-valued short-circuit funnel skipping 50% YOLO and 75% OCR calls" width="880" />
</p>

<p align="center">
  <img src="docs/assets/architecture.svg" alt="picgrep architecture and hybrid vLLM pipeline diagram" width="880" />
</p>

---

## Quickstart

```bash
# 1. Build release binary
cargo build --release -p picgrep-cli

# 2. Install verified starter pack (core/quality, core/color, YOLOX-S, RapidOCR PP-OCRv4)
picgrep install @bundle/starter
picgrep doctor

# 3. Plan any query first (shows required packs + where vLLM is needed)
picgrep plan "-blur dog text:/INV-\d+/ near forklift"

# 4. Run deterministic search + labeled contact sheet
picgrep -r --explain --contact-sheet review.jpg "-blur dog text:/INV-\d+/" ./photos
```

---

## Benchmarks

### 1. Real Pretrained Benchmark (Megvii YOLOX-S + RapidOCR PP-OCRv4)

- **Dataset**: 120 real 640×480 JPEG photos (60 blurry, 30 sharp bus/street, 18 sharp dog without invoice text, 12 sharp dog + `INV-2026xx` banner)
- **Query**: `-blur dog text:/INV-\d+/` (12/12 exact matches verified: `DOG 92%`, `TEXT:INV-2026xx 100%`)
- **Hardware / EP**: Intel Core Ultra 7 270K Plus · Windows `onnxruntime.dll` v1.17 (CPU EP)

| Mode | Wall Time | `core/quality` | `yolo/coco` (YOLOX-S) | `ocr/rapid` (PP-OCRv4) | Speedup vs Naive |
|------|-----------|----------------|-----------------------|------------------------|------------------|
| **Naive (No Short-Circuit)** | `25.69 s` | 120 (`52 ms`) | 120 (`9.71 s`) | 120 (`15.93 s`) | 1.0× |
| **Funnel Short-Circuit (Cold)** | **`12.32 s`** | 120 | 60 (**`-50%`**) | 30 (**`-75%`**) | **2.1×** |
| **Warm SQLite WAL Cache** | **`35 ms`** (`15 ms` engine) | 0 | 0 | 0 | **734×** |

### 2. ORT Pipeline Smoke Benchmark (Synthetic ONNX Graph)

Measured by `crates/picgrep-engine/tests/real_onnx_e2e.rs` over 300 images using lightweight synthetic IR v8 / opset 17 `.onnx` graphs to isolate Rust pipeline + SQLite WAL overhead:

| Mode | Wall Time | `yolo` Calls | `ocr` Calls | Speedup |
|------|-----------|--------------|-------------|---------|
| **Naive** | `605 ms` | 300 | 300 | 1.0× |
| **Funnel Short-Circuit (Cold)** | `251 ms` | 120 (`-60%`) | 60 (`-80%`) | **2.4×** |
| **Warm Cache** | `15 ms` | 0 | 0 | **40.3×** |

---

## Scene Query DSL

| Feature | Syntax |
|---------|--------|
| **Quantifiers** | `cat?` · `cat+` · `cat*` · `cat{2}` · `cat{1,3}` · `cat{2,}` |
| **Boolean & Negation** | `cat \| dog` · `cat dog` · `cat, dog` · `-dog` · `-(cat \| dog)` |
| **Spatial Relations** | `on` · `in` · `inside` · `near` · `left-of` · `right-of` · `above` · `below` |
| **Frame Anchors** | `@top` · `@bottom` · `@left` · `@right` · `@center` · `@top-left` · `@top-right` · `@bottom-left` · `@bottom-right` |
| **Attributes & Tags** | `red mug` · `smiling:person` · `-blur` · `-dark` · `landscape` · `hd` |
| **OCR Predicates** | `text:"Error 500"` · `text:/INV-\d+/` · `text:"Sale" @top-right` |
| **Namespace & Conf** | `factory:box` · `yolo:orange` · `cat~0.7` |

**Key flags:** `-r` (recursive) · `-l` (paths only) · `-v` (invert) · `-c` (count) · `--json` / `--jsonl` · `--limit N` · `--explain` · `--contact-sheet out.jpg` · `--no-cache` · `-i` (interactive TUI) · Exit codes: `0` match, `1` no match, `2` error.

---

## Built-In Packs & Bundles

| Pack / Bundle | Role | Cost | Size | License |
|---------------|------|------|------|---------|
| `core/quality` | `classifier` (`blur`, `sharp`, `dark`, `hd`, ...) | `very_low` (`~0.3ms`) | 0 MB | MIT |
| `core/color` | `enricher` (`red`, `blue`, ... whole image + box crops) | `very_low` (`~0.4ms`) | 0 MB | MIT |
| `yolo/coco` | `detector` (80 COCO classes · Megvii YOLOX-S) | `medium` | 34.2 MB | Apache-2.0 |
| `ocr/rapid` | `ocr` (RapidOCR PP-OCRv4 det+rec + 6,623-char dict) | `medium` | 14.9 MB | Apache-2.0 |
| `clip/open` | `open_vocab` (coarse scene matching) | `high` | Pointer | MIT |
| **`@bundle/starter`** | `core/quality` + `core/color` + `yolo/coco` + `ocr/rapid` | — | ~49 MB | MIT / Apache-2.0 |

Browse every class, alias, SHA-256 digest, and test queries live at **[sunmodza.github.io/picgrep](https://sunmodza.github.io/picgrep/)**.

---

## AI Agent (MCP) & Hybrid vLLM

```json
{
  "mcpServers": {
    "picgrep": { "command": "picgrep", "args": ["mcp"] }
  }
}
```

MCP tools: `picgrep_plan` · `picgrep_search` · `picgrep_models` · `picgrep_vocab` · `picgrep_explain` · `picgrep_contact_sheet`.

```bash
# 1. Check which terms need vLLM
picgrep plan "-blur smiling:person near forklift"

# 2. Pre-filter deterministically with picgrep -> 1 compact Contact Sheet
picgrep -r --limit 24 --contact-sheet candidates.jpg "-blur person" ./cctv

# 3. Send only surviving candidates to vLLM (Qwen2.5-VL / Gemma-3)
```

---

## Custom Models (Tier-1 ONNX & Tier-2 Plugins)

Drop a custom `.onnx` model with zero Python via `manifest.yaml` (supports configurable `preprocess`: `color_order`, `scale`, `pad_value`, `letterbox_align`, `decode_grid`, `dict_file`), or plug in PyTorch / Grounding DINO / vLLM via JSON-RPC 2.0 (`picgrep trust <pkg>`). See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`registry/packages/`](registry/packages/).

## License

Licensed under the [MIT License](LICENSE).
