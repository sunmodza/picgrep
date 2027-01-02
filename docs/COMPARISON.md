# VisionGrep-Bench v1.0 — Head-to-Head Evaluation & Tool Comparison

**VisionGrep-Bench v1.0** is an open evaluation suite comparing **`picgrep v0.2.1`** head-to-head against real compiled competitor binaries (**`rclip v5.1.6`**, **`czkawka 12.0.2`**) on the **exact same hardware and ground-truth datasets** — plus a full capability & trade-off matrix covering all **12 tools** in the Vision Grep ecosystem. All `picgrep` numbers are from `v0.2.1`; later versions changed some matching rules and read long screenshots differently, so a new run can give other numbers. [Section 4](#4-reproduce-visiongrep-bench-v10) says what you need to repeat it.

<p align="center">
  <img src="assets/head_to_head.svg" alt="VisionGrep-Bench v1.0 Head-to-Head Accuracy, Latency, and RAM Comparison" width="100%" />
</p>

## Test Environment, Checkpoints & Fairness Rules

| Component | Specification |
|-----------|---------------|
| **Hardware** | Intel Core Ultra 7 270K Plus (24C/24T, 31.3 GB RAM, Windows 11 x64, CPU-only) |
| **Binaries & Model Checkpoints Tested Live** | • `picgrep v0.2.1 --release` (Rust): Megvii `YOLOX-S` (640px) / `YOLOX-Nano` (416px), `RapidOCR PP-OCRv4`, and OpenAI CLIP `ViT-B/32` (`Xenova/clip-vit-base-patch32`, UINT8/Q8 ONNX, 224px, WIT-400M)<br>• `rclip v5.1.6` (Rust): OpenCLIP `ViT-B-32-256-datacomp_s34b_b86k` (FP32 visual ONNX 352 MB + precompiled memory-mapped `.ort` textual encoder, 256px, DataComp-1B)<br>• `czkawka_cli v12.0.2` (Rust): Gradient pHash (`-c 16` default hash size, `-s 16` max-difference within the recommended `<=20` range; precision-first design to avoid accidental deletion) |
| **Datasets** | Official **COCO128** (human-annotated YOLO ground-truth boxes), 120 Playwright 720p UI PNGs, 120 Decoy-Banner OCR Invoices, 120 Decoy-Banner E-Commerce Products, 65 Controlled Near-Duplicate Photos, 1,000 Unique-BLAKE3 JPEGs |
| **Oracle-K Fairness** | For ranked retrieval (`rclip` across T1–T7, and `picgrep --top` on T6–T7), each tool was given **Oracle-K (`-t \|GT\|` / `--top \|GT\|`)** — the exact ground-truth count. **Oracle-K represents an optimistic upper bound for ranked retrieval** because real users do not know `\|GT\|` in advance. All model downloads were warmed up beforehand so network time never skews indexing latency. |
| **Honest Trade-Offs** | Every strength and trade-off is reported transparently: `rclip` edges out `picgrep (clip/open)` slightly on cold CLIP indexing (`2.97 s` vs `3.09 s` on 128 imgs; `14.41 s` vs `15.54 s` on 1,000 imgs via batched visual inference `-b 8`) and runs ~2× faster warm CLIP text queries (`240 ms` vs `499 ms` via memory-mapped `.ort` weights), while `picgrep` uses **1.4×–12.6× less RAM**, runs 2.8×–7.2× faster on structured warm queries, wins T1–T6 decisively, and uniquely combines CLIP with strict YOLO/OCR gates. |

---

## 1. Head-to-Head Accuracy (Precision / Recall / F1) & Latency (`T1–T7`)

| Task | Dataset & Ground Truth | `picgrep v0.2.1` | `rclip v5.1.6` (Oracle-K) | `czkawka 12.0.2` | Winner & Why |
|------|------------------------|------------------|---------------------------|------------------|--------------|
| **T1 · Object Counting**<br>`person{2}` vs `"two people"` | 128 COCO128<br>(`GT = 10`) | **F1 `0.667`** (P `0.75`, R `0.60`)<br>Warm **`34.1 ms`** · Cold `10.09 s` (`138 MB`) | F1 `0.300` (3/10)<br>Warm `-n` `244.6 ms` · Cold **`2.97 s`** (`492 MB`) | N/A | **`picgrep`** (**2.2× F1**, **7.2× faster warm**, **3.6× less RAM**). CLIP embeddings cannot count object instances. |
| **T2 · Strict Negation**<br>`person -car -bus -truck` | 128 COCO128<br>(`GT = 54`) | **F1 `0.946`** (P `0.93`, R `0.96`)<br>Warm **`57.0 ms`** | F1 `0.630` (34/54)<br>Warm `-n` `267.0 ms` | N/A | **`picgrep`** (**+50% F1**, **4.7× faster warm**). CLIP vector subtraction (`person - car - bus - truck`) drops true positives heavily. |
| **T3 · Spatial Layout + OCR**<br>`-dark text:/Error 500/ @top` | 120 720p UI PNGs<br>(`GT = 24`, 12 `@bottom` decoys) | **F1 `1.000`** (24/24)<br>Warm **`53.6 ms`** · Cold `18.14 s` | F1 `0.500` (12/24)<br>Warm `-n` `244.1 ms` · Cold **`2.45 s`** | N/A | **`picgrep`** (**2.0× F1**, **1.000 F1**). CLIP cannot separate `@top` banners from `@bottom` footers. |
| **T4 · OCR Regex + Object QA**<br>`-blur person text:/INV-\d+/` vs `QUOTE-2026` | 120 COCO128 + banners<br>(`GT = 12`, 18 `QUOTE-` decoys) | **F1 `1.000`** (12/12)<br>Warm **`54.4 ms`** · Cold **`4.93 s`** (`yolo/coco-nano` + `ocr/rapid`) | F1 `0.417` (5/12)<br>Warm `-n` `242.6 ms` · Cold **`1.01 s`** | N/A | **`picgrep`** (**2.4× F1**, **0 false positives**). CLIP sees white text boxes but cannot distinguish `INV-` from `QUOTE-`. |
| **T5 · Composite QA Funnel**<br>`-blur -dark (bottle\|cup) text:/SALE-2026/` | 120 E-Commerce photos<br>(`GT = 24`, 24 `SOLD-OUT` decoys) | **F1 `0.909`** (P `1.00`, 20/24)<br>Warm **`42.3 ms`** · Cold `11.40 s` | F1 `0.708` (17/24)<br>Warm `-n` `260.2 ms` · Cold **`1.10 s`** | N/A | **`picgrep`** (**+28% F1**, **100% precision**, **6.2× faster warm**). |
| **T6 · Image Similarity & Near-Dupes**<br>re-JPEG, resize, 6% crop, bright, watermark | 65 photos<br>(`GT = 6`) | **F1 `1.000`** (6/6)<br>Cold **`55.0 ms`** · **`29.1 MB`** | F1 `0.833` (5/6)<br>Cold `1,161 ms` · `414.3 MB` | F1 `0.800` (P `1.00`, 4/6)<br>Cold `136.5 ms` · `45.0 MB` | **`picgrep --similar`** (**F1 `1.000`**, **21× faster & 14× less RAM than `rclip`**). `czkawka` achieves 1.00 precision at `-s 16` (within its recommended `<=20` range). |
| **T7a · Open Concept (Wildlife)**<br>`clip:"wild animals in nature"` | 128 COCO128<br>(`GT = 11`) | **F1 `1.000`** (11/11)<br>Cold `3.09 s` (**`259 MB`**) · Warm `499 ms` (**`137 MB`**) | F1 `0.909` (10/11)<br>Cold **`2.97 s`** (`492 MB`) · Warm `-n` **`240 ms`** | N/A | Both ViT-B/32 checkpoints score >0.90 F1 (`picgrep` +1 img, **1.9× less cold RAM**; `rclip` ~4% faster cold & 2× faster warm). |
| **T7b · Open Concept (Unseen Prompt)**<br>`clip:"outdoor sports and recreation"` | 128 COCO128<br>(`GT = 19`, warm vision cache) | **F1 `0.526`** (10/19)<br>Warm **`508 ms`** (`136 MB`, **0 vision calls / 100% cache hit**) | F1 `0.474` (9/19)<br>Warm `-n` **`244 ms`** | N/A | `picgrep` +1 img with **0 vision re-inference** on new prompts via cached 512-dim SQLite vectors; `rclip -n` 2× faster warm. |
| **T7+ · Hybrid CLIP + YOLO**<br>`-blur clip:"wild animals in nature" -person` | 128 COCO128<br>(`--top 10`) | **Hybrid filter** (removed GT-verified `person`+animal photos `000136`, `000061`)<br>Warm **`530 ms`** | Cannot combine CLIP ranking with YOLO bounding-box negation | N/A | **Unique to `picgrep`**: open-vocabulary CLIP semantics + `-blur` / `-person` / `cat{2}` / OCR gates in one command! |

> **Note on T7 Checkpoint Provenance & Sample Variance:** Why did `picgrep`'s UINT8/Q8 `clip/open` score `0.763` avg F1 (`1.000` / `0.526`) vs `rclip`'s FP32 `0.691` (`0.909` / `0.474`)? They use **different pretrained ViT-B/32 checkpoints**: `picgrep` uses **OpenAI CLIP ViT-B/32** (WIT-400M, 224px, `Xenova/clip-vit-base-patch32`), while `rclip v5.1.6` uses **OpenCLIP `ViT-B-32-256-datacomp_s34b_b86k`** (DataComp-1B, 256px). Furthermore, on `N = 128` (`GT = 11` in T7a, `GT = 19` in T7b), a **single image shifts F1 by ±9.1% (T7a) or ±5.3% (T7b)**. Rather than claiming Q8 is inherently more accurate than FP32, T7 demonstrates that both achieve comparable zero-shot semantic accuracy while differing mainly in RAM footprint, warm text latency, and `picgrep`'s hybrid CLIP+YOLO/OCR composability.

<details>
<summary><strong>Exact CLI Commands Run for Every Tool & Task (Verbatim Reproducibility)</strong></summary>

```bash
# T1 — Object Counting (128 COCO128 images, GT = 10)
picgrep -r -l "person{2}" ./coco128
rclip --json -t 10 "two people"                                 # cold, then -n for warm

# T2 — Strict Negation (128 COCO128 images, GT = 54; note official spaced `-` syntax for rclip)
picgrep -r -l "person -car -bus -truck" ./coco128
rclip --json -n -t 54 person - car - bus - truck

# T3 — Spatial Anchor + OCR (120 720p UI PNGs, GT = 24 @top Error 500)
picgrep -r -l "-dark text:/Error 500/ @top" ./playwright_120
rclip --json -t 24 "light dashboard with Error 500 at the top" - "dark mode"

# T4 — OCR Regex + Object QA (120 COCO128 + INV/QUOTE decoy banners, GT = 12)
picgrep -r -l "-blur person text:/INV-\d+/" ./qa_invoice_120    # tested with yolo/coco (S) & yolo/coco-nano + ocr/rapid
rclip --json -t 12 "sharp photo of a person with INV-2026 text label" - "blurry"

# T5 — Composite Quality + Object + OCR Funnel (120 E-Commerce photos, GT = 24)
picgrep -r -l "-blur -dark (bottle | cup) text:/SALE-2026/" ./ecommerce_120
rclip --json -t 24 "sharp bright photo of bottle or cup with SALE-2026" - "blurry" - "dark"

# T6 — Image-to-Image Similarity & Near-Duplicates (65 photos, GT = 6)
picgrep --similar ./img_000.jpg --top 6 -l ./sim65
rclip --json -t 6 ./img_000.jpg                                 # run inside ./sim65
czkawka_cli image -d ./sim65 -m 1 -s 16 -H -C out.json          # v12: -s = max-difference (0-40, default 5; -c 16 default hash size), -H = disable cache

# T7a / T7b / T7+ — Open-Ended Concept & Hybrid CLIP+YOLO (128 COCO128)
picgrep --top 11 'clip:"wild animals in nature"' ./coco128
picgrep --top 19 'clip:"outdoor sports and recreation"' ./coco128
picgrep --top 10 '-blur clip:"wild animals in nature" -person' ./coco128
rclip --json -t 11 "wild animals in nature"                     # cold after deleting %APPDATA%\rclip\db.sqlite3 (2.97 s), then -n warm
rclip --json -n -t 19 "outdoor sports and recreation"

# 1,000 Unique-BLAKE3 JPEGs Scaling Suite (exact same folder for all 5 rows)
picgrep -r --top 10 'clip:"wild animals in nature"' ./scale_1000   # Apples-to-apples CLIP vs CLIP
rclip --json -t 10 "photo"                                         # Apples-to-apples CLIP (batch=8), then -n warm
picgrep -r -c "person" ./scale_1000                                # Full 1,000-image neural pass (yolo/coco-nano)
picgrep -r -c "-blur -dark" ./scale_1000                           # Zero-ML heuristic pre-filter
czkawka_cli image -d ./scale_1000 -m 1 -s 16 -H -C cz_1k.json      # Zero-ML Gradient pHash (same v12 flags as T6)
```

</details>

---

## 2. Speed & Peak Memory Scaling — Apples-to-Apples on 1,000 Unique JPEGs

To avoid apples-to-oranges comparisons between zero-ML heuristics and full neural inference, every workload tier was measured live on the **exact same 1,000 unique-BLAKE3 JPEGs** (`bench_suite/scale_1000`):

| Workload Tier & Tool | Cold 1,000 Images | Cold Throughput | Cold Peak RAM | Warm Query | Warm Peak RAM |
|----------------------|-------------------|-----------------|---------------|------------|---------------|
| **Neural CLIP vs CLIP (Apples-to-Apples)** | | | | | |
| **`rclip v5.1.6`** (`ViT-B-32-256-datacomp`, FP32, `batch=8`) | **`14.41 s`** | **`69.4 img/s`** | `489.5 MB` | **`243.8 ms`** (`-n`) / `275.7 ms` | `195.3 MB` |
| **`picgrep v0.2.1`** (`clip/open` OpenAI ViT-B/32 Q8, `batch=1`) | `15.54 s` | `64.3 img/s` | **`263.2 MB`** (**1.86× less**) | `528.6 ms` (same) / `600.3 ms` (new prompt) | **`135.3–136.9 MB`** (**1.44× less**) |
| **Neural Object Detection (Full 1,000-Image Pass)** | | | | | |
| **`picgrep v0.2.1`** (`yolo/coco-nano` 416px, full `person`) | **`14.36 s`** | **`69.6 img/s`** | **`75.7 MB`** (**6.5× less than `rclip`**) | **`88.5 ms`** (**2.8× faster than `rclip -n`**) | **`15.5 MB`** (**12.6× less**) |
| **Zero-ML Fast Pre-Filter / Perceptual Hash** | | | | | |
| **`picgrep v0.2.1`** (`core/quality`, `-blur -dark`) | **`335.7 ms`** | **`2,979 img/s`** | **`49.4 MB`** | **`73.3 ms`** | **`15.4 MB`** |
| **`czkawka 12.0.2`** (Gradient pHash, `-m 1 -s 16 -H`) | **`340.1 ms`** | **`2,940 img/s`** | **`49.6 MB`** | — (cache optional) | — |

> **Engineering Takeaway from Table 2:**
> - **CLIP vs CLIP (1,000 images):** `rclip` is ~7% faster on cold 1,000-image CLIP indexing (`14.41 s` vs `15.54 s` because `rclip` batches visual inference at `batch=8` while `picgrep` runs `batch=1`) and ~2× faster on warm CLIP text queries (`244 ms` vs `529 ms` via memory-mapped `.ort` text weights). `picgrep (clip/open)` uses **1.86× less cold RAM** (`263 MB` vs `490 MB`) and **1.44× less warm RAM** (`136 MB` vs `195 MB`), and lets you pre-filter with `-blur -dark` (`336 ms`) or `-person` before running CLIP.
> - **Neural Detection vs CLIP (1,000 images):** `picgrep` running **`yolo/coco-nano`** across all 1,000 images matches `rclip`'s exact cold throughput (`14.36 s` = `69.6 img/s`) while using **6.5× less cold RAM (`75.7 MB`)**, **12.6× less warm RAM (`15.5 MB`)**, and **2.8× faster warm queries (`88.5 ms`)** because warm structured queries run pure-Rust AST evaluation over SQLite WAL with zero neural network invocation.

---

## 3. Complete 12-Tool Ecosystem Comparison (Pros, Cons & When to Use Which)

| Tool | Category & Stack | Pros | Cons | Best Used For |
|------|------------------|------|------|---------------|
| **`picgrep` (`v0.2.1`)** | Structured + Open-Vocab Vision Grep · **Rust** | Object counts (`cat{2}`), spatial (`on`, `@top`), `-dog` negation, OCR regex, real CLIP ViT-B/32 (`clip:"..."`) + hybrid CLIP+YOLO, 22 zero-code ONNX packs (as of `v0.2.1`; 35 in `v0.3+`), 3-valued short-circuiting, `--similar`, `-p` Kitty preview, `-0`, RAW/HEIC, MCP + VLM pre-filter (e.g., `vLLM` / Qwen2.5-VL), `15 MB` structured warm RAM | Warm CLIP text encoder load (~500 ms) slower than `rclip -n` (~244 ms); `clip/open` visual `batch=1` is ~7% slower cold at 1K than `rclip` (`batch=8`); 640px `YOLOX-S` cold pass heavier than 224px CLIP | **ML/CV dataset filtering, QA/Playwright CI, e-commerce/CCTV audits, hybrid semantic+structured search, AI Agent MCP** |
| **`rclip`** | Semantic CLIP CLI · **Rust** | Best-in-class natural language photo search (`"moody sunset"`), weighted image+text algebra, Kitty Grid TUI, RAW/HEIC, Homebrew/Scoop/apt/MSI | Cannot count objects (`0.30 F1`), weak negation (`0.63 F1`), no spatial boxes, no OCR regex, ~244 ms / 195 MB warm floor, no custom `.onnx` | **Personal photo libraries & open-ended semantic search** |
| **`visiongrep`** | Agent CLIP CLI · **Rust** | Clean CLIP CLI tailored for Claude Code / Codex, fast local indexing | Same CLIP limits (no counts/spatial/OCR/custom packs), no Windows prebuilt binary (macOS ARM64 & Linux only) | **Quick semantic image lookup for Mac/Linux coding agents** |
| **`mgrep`** | Multimodal Semantic Grep · **Mixedbread CLI** | Searches code, text, PDFs, and images in one semantic index | Semantic-only (no bounding boxes, counting, spatial relations, or custom ONNX models) | **Unified semantic search across mixed repos (code + docs + images)** |
| **`local-image-search`** | Local MLX CLIP + MCP · **Python** | Fast on Apple Silicon (MLX), LanceDB storage, built-in MCP server | Python + Apple Silicon centric; CLIP-only (no counting/spatial/OCR) | **macOS Apple Silicon semantic MCP search** |
| **`imgrep`** | OCR Image Grep · **Go + Tesseract** | Classic Unix grep feel over OCR text, SQLite index, `-i`/`-x` | Requires system Tesseract + Leptonica, no prebuilt binaries, OCR-only (no objects/quality/spatial) | **Searching screenshots & memes by text only** |
| **`visgrep`** (`joey-zhou`) | Zero-OCR Visual Doc Grep | Strong on charts, slides, multi-column scanned PDFs without OCR | Document-specific; not for object counting, spatial rules, or photos | **Searching scanned PDFs, slide decks & financial charts** |
| **`ocrs`** | Neural OCR CLI · **Rust (RTen)** | Fast, pure-Rust OCR engine with clean text extraction | Single-file OCR extractor (no folder query DSL, caching, or object detection) | **Piping OCR text extraction in Rust/shell scripts** |
| **`czkawka`** | Duplicate & Similar Finder · **Rust** | Blazing-fast perceptual hashing (`340 ms` / 1K imgs), `1.00` precision, GUI+CLI, safe trash/hardlink deletion | Deduplication only (no text queries, objects, OCR, or spatial filters) | **Cleaning exact & near-duplicate photos from huge drives** |
| **`FiftyOne`** | Dataset Curation Platform · **Python + MongoDB + Web UI** | Rich visual explorer, label error analysis, full Python ML ecosystem | Heavy server/DB setup; unusable as a lightweight CLI, Unix pipe, or fast CI gate | **Deep interactive ML dataset exploration & model evaluation** |
| **`Pixeltable`** | Multimodal Table Engine · **Python** | Declarative incremental tables combining SQL, YOLO, CLIP, and VLMs | Python library/app framework — not a zero-setup terminal grep binary | **Production multimodal ETL pipelines in Python** |
| **`Immich` / `PhotoPrism`** | Self-Hosted Photo Apps · **Docker / Server** | Great mobile/web UX, face clustering, map view, CLIP search | Requires daemon/server + importing photos; not for CLI/CI/pipes | **Self-hosted Google Photos replacement** |

---

## 4. Reproduce `VisionGrep-Bench v1.0`

The script runs on Windows. It downloads no datasets and no competitor tools: COCO128, the 120-image test folders, `rclip` and `czkawka_cli` must be supplied. The top of the script lists the expected folders, and it names everything that is missing before it starts.

```powershell
powershell -ExecutionPolicy Bypass -File benchmarks/run_visiongrep_bench.ps1 -DataRoot D:\vgbench -Picgrep target\release\picgrep.exe -Rclip D:\tools\rclip.exe -Czkawka D:\tools\czkawka_cli.exe
```

- It uses its own picgrep folder under `-DataRoot` and installs the packs there. It deletes the index of `rclip`, which then indexes your own photos again.
- It covers T1 to T7+ and the `rclip`, `core/quality` and `czkawka` rows of the 1,000-image table. The 1,000-image rows for `picgrep` with `clip/open` and `yolo/coco-nano` are not in the script; use the commands above for them.
