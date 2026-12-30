# VisionGrep-Bench v1.0 — Head-to-Head Evaluation & Tool Comparison

**VisionGrep-Bench v1.0** is an open, reproducible evaluation suite comparing **`picgrep v0.2.0`** head-to-head against real compiled competitor binaries (**`rclip v5.1.6`**, **`czkawka 12.0.2`**) on the **exact same hardware and ground-truth datasets** — plus a full capability & trade-off matrix covering all **12 tools** in the Vision Grep ecosystem.

<p align="center">
  <img src="assets/head_to_head.svg" alt="VisionGrep-Bench v1.0 Head-to-Head Accuracy, Latency, and RAM Comparison" width="100%" />
</p>

## Test Environment & Fairness Rules

| Component | Specification |
|-----------|---------------|
| **Hardware** | Intel Core Ultra 7 270K Plus (24C/24T, 31.3 GB RAM, Windows 11 x64, CPU-only) |
| **Binaries Tested Live** | `picgrep v0.2.0 --release` (Rust), `rclip v5.1.6` (Rust, OpenCLIP ViT-B/32), `czkawka_cli v12.0.2` (Rust, Gradient pHash) |
| **Datasets** | Official **COCO128** (human-annotated YOLO ground-truth boxes), 120 Playwright 720p UI PNGs, 120 Decoy-Banner OCR Invoices, 120 Decoy-Banner E-Commerce Products, 65 Controlled Near-Duplicate Photos, 1,000 Unique-BLAKE3 JPEGs |
| **Oracle-K Fairness for `rclip`** | Because CLIP returns ranked lists instead of boolean sets, `rclip` was given **Oracle-K (`-t |GT|`)** — the exact ground-truth count — testing `rclip` at its theoretical best F1 ceiling. Model downloads were warmed up beforehand so network time never skews indexing latency. |
| **Honest Scope** | Task **T7** deliberately tests open-ended natural-language concepts (`"wild animals in nature"`) where `rclip` wins cleanly. |

---

## 1. Head-to-Head Accuracy (Precision / Recall / F1) & Latency (`T1–T7`)

| Task | Dataset & Ground Truth | `picgrep v0.2.0` | `rclip v5.1.6` (Oracle-K) | `czkawka 12.0.2` | Winner & Why |
|------|------------------------|------------------|---------------------------|------------------|--------------|
| **T1 · Exact Counting**<br>`person{2}` vs `"two people"` | 128 COCO128<br>(`GT = 10`) | **F1 `0.667`** (P `0.75`, R `0.60`)<br>Warm **`34.1 ms`** · Cold `10.09 s` (`138 MB`) | F1 `0.300` (3/10)<br>Warm `-n` `244.6 ms` · Cold **`2.50 s`** (`482 MB`) | N/A | **`picgrep`** (**+2.2× F1**, **7.2× faster warm**, **3.5× less RAM**). CLIP embeddings cannot count exact instances. |
| **T2 · Strict Negation**<br>`person -car -bus -truck` | 128 COCO128<br>(`GT = 54`) | **F1 `0.946`** (P `0.93`, R `0.96`)<br>Warm **`57.0 ms`** | F1 `0.630` (34/54)<br>Warm `-n` `267.0 ms` | N/A | **`picgrep`** (**+50% F1**, **4.7× faster warm**). CLIP vector subtraction drops true positives heavily. |
| **T3 · Spatial Layout + OCR**<br>`-dark text:/Error 500/ @top` | 120 720p UI PNGs<br>(`GT = 24`, 12 `@bottom` decoys) | **F1 `1.000`** (24/24)<br>Warm **`53.6 ms`** · Cold `18.14 s` | F1 `0.500` (12/24)<br>Warm `-n` `244.1 ms` · Cold **`2.45 s`** | N/A | **`picgrep`** (**+2.0× F1**, **100% exact**). CLIP cannot separate `@top` banners from `@bottom` footers. |
| **T4 · OCR Regex vs Decoy**<br>`INV-\d+` vs `QUOTE-2026` | 120 COCO128 + banners<br>(`GT = 12`, 18 `QUOTE-` decoys) | **F1 `1.000`** (12/12)<br>Warm **`54.4 ms`** · Nano **`4.93 s`** | F1 `0.417` (5/12)<br>Warm `-n` `242.6 ms` · Cold **`1.01 s`** | N/A | **`picgrep`** (**+2.4× F1**, **0 false positives**). CLIP sees white text boxes but cannot distinguish `INV-` from `QUOTE-`. |
| **T5 · Composite QA Funnel**<br>`-blur -dark (bottle\|cup) text:/SALE-2026/` | 120 E-Commerce photos<br>(`GT = 24`, 24 `SOLD-OUT` decoys) | **F1 `0.909`** (P `1.00`, 20/24)<br>Warm **`42.3 ms`** · Cold `11.40 s` | F1 `0.708` (17/24)<br>Warm `-n` `260.2 ms` · Cold **`1.10 s`** | N/A | **`picgrep`** (**+28% F1**, **100% precision**, **6.2× faster warm**). |
| **T6 · Image Similarity & Near-Dupes**<br>re-JPEG, resize, 6% crop, bright, watermark | 65 photos<br>(`GT = 6`) | **F1 `1.000`** (6/6)<br>Cold **`55.0 ms`** · **`29.1 MB`** | F1 `0.833` (5/6)<br>Cold `1,161 ms` · `414.3 MB` | F1 `0.800` (P `1.00`, 4/6)<br>Cold `136.5 ms` · `45.0 MB` | **`picgrep --similar`** (**F1 `1.000`**, **21× faster & 14× less RAM than `rclip`**, zero ML weights!). `czkawka` achieves 100% precision. |
| **T7 · Open-Ended Concept**<br>`"wild animals in nature"` | 128 COCO128<br>(`GT = 11`) | Closed-vocab only*<br>(explicit `elephant\|bear\|zebra\|giraffe` = `1.000`) | **F1 `0.909`** (10/11, 1 phrase!)<br>Warm `-n` `240.4 ms` | N/A | **`rclip` WINS!** Zero-shot free-form natural language without knowing class names upfront. |

---

## 2. Speed & Peak Memory Scaling (1,000 Unique JPEGs)

| Tool & Mode | Cold 1,000 Images | Cold Throughput | Cold Peak RAM | Warm Query | Warm Peak RAM |
|-------------|-------------------|-----------------|---------------|------------|---------------|
| **`picgrep v0.2.0`** (`-blur -dark`) | **`335.7 ms`** | **`2,979 img/s`** | **`49.4 MB`** | **`73.3 ms`** | **`15.4 MB`** |
| **`czkawka 12.0.2`** (Gradient pHash) | **`366.7 ms`** | **`2,727 img/s`** | **`51.2 MB`** | — (cache optional) | — |
| **`rclip v5.1.6`** (OpenCLIP ViT-B/32) | `14.41 s` | `69 img/s` | `489.5 MB` | `243.8 ms` (`-n`) / `275.7 ms` | `195.3 MB` |

> **Why is `picgrep`'s warm query 3.3×–7.2× faster than `rclip -n`?** On every query, `rclip` runs its CLIP text-encoder ONNX model (~200 ms + ~195 MB RAM) to embed the prompt. `picgrep` evaluates a pure-Rust AST over cached boxes/tags in SQLite WAL (`15 MB` RAM, zero neural net invocation on warm hits). Conversely, **`rclip`'s cold indexing on 128 images (`2.50 s`) is 4× faster than `picgrep` with `YOLOX-S` (`10.09 s`)** because ViT-B/32 runs at `224×224` whereas `YOLOX-S` runs at `640×640` (switching `picgrep` to `yolo/coco-nano` at `416×416` drops cold time to `~2.2 s`).

---

## 3. Complete 12-Tool Ecosystem Comparison (Pros, Cons & When to Use Which)

| Tool | Category & Stack | Pros | Cons | Best Used For |
|------|------------------|------|------|---------------|
| **`picgrep`** | Structured Pluggable Vision Grep · **Rust** | Exact counts (`cat{2}`), spatial (`on`, `@top`), strict `-dog`, OCR regex, 22 zero-code ONNX packs, 3-valued short-circuiting, `--similar`, `-p` Kitty preview, `-0`, RAW/HEIC, MCP + `vLLM` pre-filter, `15 MB` warm RAM | Needs `clip/open` or `vLLM` for abstract open-ended vibes; heavier cold pass on 640×640 YOLO + OCR than 224×224 CLIP | **ML/CV dataset filtering, QA/Playwright CI, e-commerce/CCTV audits, AI Agent MCP pre-filtering** |
| **`rclip`** | Semantic CLIP CLI · **Rust** | Best-in-class natural language photo search (`"moody sunset"`), weighted image+text algebra, Kitty Grid TUI, RAW/HEIC, Homebrew/Scoop/apt/MSI | Cannot count exact objects (`0.30 F1`), weak negation (`0.63 F1`), no spatial boxes, no OCR regex, ~244 ms / 195 MB warm floor, no custom `.onnx` | **Personal photo libraries & open-ended semantic search** |
| **`visiongrep`** | Agent CLIP CLI · **Rust** | Clean CLIP CLI tailored for Claude Code / Codex, fast local indexing | Same CLIP limits (no counts/spatial/OCR/custom packs), no Windows prebuilt binary (macOS ARM64 & Linux only) | **Quick semantic image lookup for Mac/Linux coding agents** |
| **`mgrep`** | Multimodal Semantic Grep · **Mixedbread CLI** | Searches code, text, PDFs, and images in one semantic index | Semantic-only (no bounding boxes, counting, spatial relations, or custom ONNX models) | **Unified semantic search across mixed repos (code + docs + images)** |
| **`local-image-search`** | Local MLX CLIP + MCP · **Python** | Fast on Apple Silicon (MLX), LanceDB storage, built-in MCP server | Python + Apple Silicon centric; CLIP-only (no counting/spatial/OCR) | **macOS Apple Silicon semantic MCP search** |
| **`imgrep`** | OCR Image Grep · **Go + Tesseract** | Classic Unix grep feel over OCR text, SQLite index, `-i`/`-x` | Requires system Tesseract + Leptonica, no prebuilt binaries, OCR-only (no objects/quality/spatial) | **Searching screenshots & memes by text only** |
| **`visgrep`** (`joey-zhou`) | Zero-OCR Visual Doc Grep | Strong on charts, slides, multi-column scanned PDFs without OCR | Document-specific; not for object counting, spatial rules, or photos | **Searching scanned PDFs, slide decks & financial charts** |
| **`ocrs`** | Neural OCR CLI · **Rust (RTen)** | Fast, pure-Rust OCR engine with clean text extraction | Single-file OCR extractor (no folder query DSL, caching, or object detection) | **Piping OCR text extraction in Rust/shell scripts** |
| **`czkawka`** | Duplicate & Similar Finder · **Rust** | Blazing-fast perceptual hashing (`367 ms` / 1K imgs), `1.00` precision, GUI+CLI, safe trash/hardlink deletion | Deduplication only (no text queries, objects, OCR, or spatial filters) | **Cleaning exact & near-duplicate photos from huge drives** |
| **`FiftyOne`** | Dataset Curation Platform · **Python + MongoDB + Web UI** | Rich visual explorer, label error analysis, full Python ML ecosystem | Heavy server/DB setup; unusable as a lightweight CLI, Unix pipe, or fast CI gate | **Deep interactive ML dataset exploration & model evaluation** |
| **`Pixeltable`** | Multimodal Table Engine · **Python** | Declarative incremental tables combining SQL, YOLO, CLIP, and VLMs | Python library/app framework — not a zero-setup terminal grep binary | **Production multimodal ETL pipelines in Python** |
| **`Immich` / `PhotoPrism`** | Self-Hosted Photo Apps · **Docker / Server** | Great mobile/web UX, face clustering, map view, CLIP search | Requires daemon/server + importing photos; not for CLI/CI/pipes | **Self-hosted Google Photos replacement** |

---

## 4. Reproduce `VisionGrep-Bench v1.0`

```powershell
# Run the full head-to-head harness on Windows (downloads COCO128 + rclip + czkawka automatically)
powershell -ExecutionPolicy Bypass -File benchmarks/run_visiongrep_bench.ps1
```
