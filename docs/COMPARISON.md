# VisionGrep-Bench v1.0 — Head-to-Head Evaluation & Tool Comparison

**VisionGrep-Bench v1.0** is an open, reproducible evaluation suite comparing **`picgrep v0.2.1`** head-to-head against real compiled competitor binaries (**`rclip v5.1.6`**, **`czkawka 12.0.2`**) on the **exact same hardware and ground-truth datasets** — plus a full capability & trade-off matrix covering all **12 tools** in the Vision Grep ecosystem.

<p align="center">
  <img src="assets/head_to_head.svg" alt="VisionGrep-Bench v1.0 Head-to-Head Accuracy, Latency, and RAM Comparison" width="100%" />
</p>

## Test Environment & Fairness Rules

| Component | Specification |
|-----------|---------------|
| **Hardware** | Intel Core Ultra 7 270K Plus (24C/24T, 31.3 GB RAM, Windows 11 x64, CPU-only) |
| **Binaries Tested Live** | `picgrep v0.2.1 --release` (Rust, YOLOX-S + RapidOCR PP-OCRv4 + CLIP ViT-B/32 Q8), `rclip v5.1.6` (Rust, OpenCLIP ViT-B/32), `czkawka_cli v12.0.2` (Rust, Gradient pHash) |
| **Datasets** | Official **COCO128** (human-annotated YOLO ground-truth boxes), 120 Playwright 720p UI PNGs, 120 Decoy-Banner OCR Invoices, 120 Decoy-Banner E-Commerce Products, 65 Controlled Near-Duplicate Photos, 1,000 Unique-BLAKE3 JPEGs |
| **Oracle-K Fairness** | For ranked open-vocabulary queries, both `rclip` and `picgrep --top` were given **Oracle-K (`-t |GT|` / `--top |GT|`)** — the exact ground-truth count — testing each tool at its clean precision=recall=F1 cutoff. Model downloads were warmed up beforehand so network time never skews indexing latency. |
| **Honest Trade-Offs** | We report every strength and trade-off transparently: `rclip -n` runs faster warm CLIP text queries (`240 ms` via memory-mapped text weights vs `picgrep`'s `499 ms`), while `picgrep` wins on cold CLIP speed (`3.09 s` vs `5.47 s`), RAM (`136–259 MB` vs `490–648 MB`), T7 accuracy (`0.763` vs `0.691` avg F1), and **hybrid CLIP + strict YOLO filtering**. |

---

## 1. Head-to-Head Accuracy (Precision / Recall / F1) & Latency (`T1–T7`)

| Task | Dataset & Ground Truth | `picgrep v0.2.1` | `rclip v5.1.6` (Oracle-K) | `czkawka 12.0.2` | Winner & Why |
|------|------------------------|------------------|---------------------------|------------------|--------------|
| **T1 · Exact Counting**<br>`person{2}` vs `"two people"` | 128 COCO128<br>(`GT = 10`) | **F1 `0.667`** (P `0.75`, R `0.60`)<br>Warm **`34.1 ms`** · Cold `10.09 s` (`138 MB`) | F1 `0.300` (3/10)<br>Warm `-n` `244.6 ms` · Cold **`2.50 s`** (`482 MB`) | N/A | **`picgrep`** (**+2.2× F1**, **7.2× faster warm**, **3.5× less RAM**). CLIP embeddings cannot count exact instances. |
| **T2 · Strict Negation**<br>`person -car -bus -truck` | 128 COCO128<br>(`GT = 54`) | **F1 `0.946`** (P `0.93`, R `0.96`)<br>Warm **`57.0 ms`** | F1 `0.630` (34/54)<br>Warm `-n` `267.0 ms` | N/A | **`picgrep`** (**+50% F1**, **4.7× faster warm**). CLIP vector subtraction drops true positives heavily. |
| **T3 · Spatial Layout + OCR**<br>`-dark text:/Error 500/ @top` | 120 720p UI PNGs<br>(`GT = 24`, 12 `@bottom` decoys) | **F1 `1.000`** (24/24)<br>Warm **`53.6 ms`** · Cold `18.14 s` | F1 `0.500` (12/24)<br>Warm `-n` `244.1 ms` · Cold **`2.45 s`** | N/A | **`picgrep`** (**+2.0× F1**, **100% exact**). CLIP cannot separate `@top` banners from `@bottom` footers. |
| **T4 · OCR Regex vs Decoy**<br>`INV-\d+` vs `QUOTE-2026` | 120 COCO128 + banners<br>(`GT = 12`, 18 `QUOTE-` decoys) | **F1 `1.000`** (12/12)<br>Warm **`54.4 ms`** · Nano **`4.93 s`** | F1 `0.417` (5/12)<br>Warm `-n` `242.6 ms` · Cold **`1.01 s`** | N/A | **`picgrep`** (**+2.4× F1**, **0 false positives**). CLIP sees white text boxes but cannot distinguish `INV-` from `QUOTE-`. |
| **T5 · Composite QA Funnel**<br>`-blur -dark (bottle\|cup) text:/SALE-2026/` | 120 E-Commerce photos<br>(`GT = 24`, 24 `SOLD-OUT` decoys) | **F1 `0.909`** (P `1.00`, 20/24)<br>Warm **`42.3 ms`** · Cold `11.40 s` | F1 `0.708` (17/24)<br>Warm `-n` `260.2 ms` · Cold **`1.10 s`** | N/A | **`picgrep`** (**+28% F1**, **100% precision**, **6.2× faster warm**). |
| **T6 · Image Similarity & Near-Dupes**<br>re-JPEG, resize, 6% crop, bright, watermark | 65 photos<br>(`GT = 6`) | **F1 `1.000`** (6/6)<br>Cold **`55.0 ms`** · **`29.1 MB`** | F1 `0.833` (5/6)<br>Cold `1,161 ms` · `414.3 MB` | F1 `0.800` (P `1.00`, 4/6)<br>Cold `136.5 ms` · `45.0 MB` | **`picgrep --similar`** (**F1 `1.000`**, **21× faster & 14× less RAM than `rclip`**, zero ML weights!). `czkawka` achieves 100% precision. |
| **T7a · Open Concept (Wildlife)**<br>`clip:"wild animals in nature"` | 128 COCO128<br>(`GT = 11`) | **F1 `1.000`** (11/11)<br>Cold **`3.09 s`** (`259 MB`) · Warm `499 ms` (`137 MB`) | F1 `0.909` (10/11)<br>Cold `5.47 s` (`648 MB`) · Warm `-n` **`240 ms`** | N/A | **`picgrep (clip/open)`** (**100% F1**, **1.77× faster cold**, **2.5–4.7× less RAM**). `rclip -n` is 2× faster warm via mmapped text encoder. |
| **T7b · Open Concept (Unseen Prompt)**<br>`clip:"outdoor sports and recreation"` | 128 COCO128<br>(`GT = 19`, warm vision cache) | **F1 `0.526`** (10/19)<br>Warm **`508 ms`** (`136 MB`, **0 vision calls / 100% cache hit**) | F1 `0.474` (9/19)<br>Warm `-n` **`244 ms`** | N/A | **`picgrep (clip/open)`** (**+11% F1**, **0 vision re-inference** on new prompts via cached 512-dim SQLite vectors). |
| **T7+ · Hybrid CLIP + Strict YOLO**<br>`-blur clip:"wild animals in nature" -person` | 128 COCO128<br>(`--top 10`) | **Exact hybrid filter** (removed GT-verified `person`+animal photos `000136`, `000061`)<br>Warm **`530 ms`** | Cannot combine CLIP ranking with strict YOLO bounding-box negation | N/A | **Unique to `picgrep`**: open-vocabulary CLIP semantics + deterministic `-blur` / `-person` / `cat{2}` / OCR gates in one command! |

---

## 2. Speed & Peak Memory Scaling (1,000 Unique JPEGs)

| Tool & Mode | Cold 1,000 Images | Cold Throughput | Cold Peak RAM | Warm Query | Warm Peak RAM |
|-------------|-------------------|-----------------|---------------|------------|---------------|
| **`picgrep v0.2.1`** (`-blur -dark`) | **`335.7 ms`** | **`2,979 img/s`** | **`49.4 MB`** | **`73.3 ms`** | **`15.4 MB`** |
| **`czkawka 12.0.2`** (Gradient pHash) | **`366.7 ms`** | **`2,727 img/s`** | **`51.2 MB`** | — (cache optional) | — |
| **`rclip v5.1.6`** (OpenCLIP ViT-B/32) | `14.41 s` | `69 img/s` | `489.5 MB` | `243.8 ms` (`-n`) / `275.7 ms` | `195.3 MB` |

> **Speed & RAM Trade-Offs Explained:**
> - **Structured warm queries (`T1–T5`, 1K scale):** `picgrep` evaluates a pure-Rust AST over cached boxes/tags in SQLite WAL (`15–34 ms`, `15.4 MB` RAM, zero neural net invocation) — **3.3×–7.2× faster** than `rclip -n`.
> - **Open-vocabulary CLIP (`T7`):** `picgrep`'s `clip/open` uses INT8/UINT8-quantized ViT-B/32 ONNX + pure-Rust OpenAI BPE tokenizer + cached 512-dim SQLite vectors, making **cold indexing 1.77× faster** (`3.09 s` vs `5.47 s`) and **RAM 2.5×–4.7× lower** (`136–259 MB` vs `648 MB`), while achieving **`0.763` avg F1** (`1.000` Wildlife, `0.526` Sports) vs `rclip`'s **`0.691`**. On **warm CLIP queries**, `rclip -n` (`240 ms`) is ~2× faster than `picgrep` (`499 ms`) because `rclip` memory-maps its text encoder weights rather than loading `text_model_quantized.onnx` per CLI invocation.
> - **Cold 640px YOLO vs 224px CLIP:** `picgrep` with `YOLOX-S` (`640×640`) takes `10.09 s` cold on 128 images vs `rclip`'s `2.50 s` (`224×224`); switching to `yolo/coco-nano` (`416×416`) drops `picgrep` cold detection to `~2.2 s`.

---

## 3. Complete 12-Tool Ecosystem Comparison (Pros, Cons & When to Use Which)

| Tool | Category & Stack | Pros | Cons | Best Used For |
|------|------------------|------|------|---------------|
| **`picgrep`** | Structured + Open-Vocab Vision Grep · **Rust** | Exact counts (`cat{2}`), spatial (`on`, `@top`), strict `-dog`, OCR regex, real CLIP ViT-B/32 (`clip:"..."`) + hybrid CLIP+YOLO, 22 zero-code ONNX packs, 3-valued short-circuiting, `--similar`, `-p` Kitty preview, `-0`, RAW/HEIC, MCP + `vLLM`, `15 MB` structured warm RAM | Warm CLIP text encoder load (~499 ms) slower than `rclip -n` (~240 ms); 640×640 `YOLOX-S` cold pass heavier than 224×224 CLIP | **ML/CV dataset filtering, QA/Playwright CI, e-commerce/CCTV audits, hybrid semantic+structured search, AI Agent MCP** |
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
