# VisionGrep-Bench v1.0 — Head-to-Head Evaluation & Tool Comparison

**VisionGrep-Bench v1.0** is an open evaluation suite comparing **`picgrep v0.3.7`** head-to-head against real compiled competitor binaries (**`rclip v5.1.6`**, **`czkawka 12.0.2`**) on the **exact same hardware and ground-truth datasets** — plus a full capability & trade-off matrix covering all **12 tools** in the Vision Grep ecosystem. All numbers, `rclip` and `czkawka` included, were measured again with the released `v0.3.7` binary; each time is the median of 3 runs of the script. [Section 4](#4-reproduce-visiongrep-bench-v10) says what you need to repeat it.

<p align="center">
  <img src="assets/head_to_head.svg" alt="VisionGrep-Bench v1.0 Head-to-Head Accuracy, Latency, and RAM Comparison" width="100%" />
</p>

## Test Environment, Checkpoints & Fairness Rules

| Component | Specification |
|-----------|---------------|
| **Hardware** | Intel Core Ultra 7 270K Plus (24C/24T, 31.3 GB RAM, Windows 11 x64, CPU-only) |
| **Binaries & Model Checkpoints Tested Live** | • `picgrep v0.3.7` (Rust, GitHub release with ONNX Runtime 1.20.1): Megvii `YOLOX-S` (640px) / `YOLOX-Nano` (416px), `RapidOCR PP-OCRv4`, and OpenAI CLIP `ViT-B/32` (`Xenova/clip-vit-base-patch32`, UINT8/Q8 ONNX, 224px, WIT-400M)<br>• `rclip v5.1.6` (Rust): OpenCLIP `ViT-B-32-256-datacomp_s34b_b86k` (FP32 visual ONNX 352 MB + precompiled memory-mapped `.ort` textual encoder, 256px, DataComp-1B)<br>• `czkawka_cli v12.0.2` (Rust): Gradient pHash (`-c 16` default hash size, `-s 16` max-difference within the recommended `<=20` range; precision-first design to avoid accidental deletion) |
| **Datasets** | Official **COCO128** (human-annotated YOLO ground-truth boxes), 120 Playwright 720p UI PNGs, 120 Decoy-Banner OCR Invoices, 120 Decoy-Banner E-Commerce Products, 65 Controlled Near-Duplicate Photos, 1,000 Unique-BLAKE3 JPEGs |
| **Oracle-K Fairness** | For ranked retrieval (`rclip` across T1–T7, and `picgrep --top` on T6–T7), each tool was given **Oracle-K (`-t \|GT\|` / `--top \|GT\|`)** — the exact ground-truth count. **Oracle-K represents an optimistic upper bound for ranked retrieval** because real users do not know `\|GT\|` in advance. All model downloads were warmed up beforehand so network time never skews indexing latency. |
| **Honest Trade-Offs** | Every strength and trade-off is reported transparently: `rclip` runs ~1.9× faster warm CLIP text queries (`236 ms` vs `438 ms` via memory-mapped `.ort` weights) and finishes every first search of T1 and T3–T5 sooner, because one CLIP pass is lighter than a 640px detector or OCR (`2.4–2.5 s` vs `4.4–12.5 s`). `picgrep` is now faster on cold CLIP indexing (`1.96 s` vs `2.48 s` on 128 imgs; `9.54 s` vs `14.14 s` on 1,000 imgs), uses **1.4×–12× less RAM**, runs 7.2×–8.9× faster on structured warm queries, wins T1–T6 on F1, and uniquely combines CLIP with strict YOLO/OCR gates. |

> **Early alpha:** `picgrep` is still in early alpha, so these scores may fluctuate between versions and between runs.

---

## 1. Head-to-Head Accuracy (Precision / Recall / F1) & Latency (`T1–T7`)

| Task | Dataset & Ground Truth | `picgrep v0.3.7` | `rclip v5.1.6` (Oracle-K) | `czkawka 12.0.2` | Winner & Why |
|------|------------------------|------------------|---------------------------|------------------|--------------|
| **T1 · Object Counting**<br>`person{2}` vs `"two people"` | 128 COCO128<br>(`GT = 10`) | **F1 `0.667`** (P `0.75`, R `0.60`)<br>Warm **`28.1 ms`** · Cold `4.44 s` (`149 MB`) | F1 `0.300` (3/10)<br>Warm `-n` `225.9 ms` · Cold **`2.48 s`** (`480 MB`) | N/A | **`picgrep`** (**2.2× F1**, **8.0× faster warm**, **3.2× less RAM**). CLIP embeddings cannot count object instances. |
| **T2 · Strict Negation**<br>`person -car -bus -truck` | 128 COCO128<br>(`GT = 54`) | **F1 `0.946`** (P `0.93`, R `0.96`)<br>Warm **`29.2 ms`** · 3 vehicle photos left in | F1 `0.630` (34/54)<br>Warm `-n` `260.5 ms` · 1 vehicle photo left in | N/A | **`picgrep`** (**+50% F1**, **8.9× faster warm**). CLIP vector subtraction (`person - car - bus - truck`) drops true positives heavily. |
| **T3 · Spatial Layout + OCR**<br>`-dark text:/Error 500/ @top` | 120 720p UI PNGs<br>(`GT = 24`, 12 `@bottom` decoys) | **F1 `1.000`** (24/24)<br>Warm **`28.4 ms`** · Cold `12.55 s` | F1 `0.500` (12/24)<br>Warm `-n` `245.4 ms` · Cold **`2.47 s`** | N/A | **`picgrep`** (**2.0× F1**, **8.6× faster warm**). CLIP cannot separate `@top` banners from `@bottom` footers. |
| **T4 · OCR Regex + Object QA**<br>`-blur person text:/INV-\d+/` vs `QUOTE-2026` | 120 COCO128 + banners<br>(`GT = 12`, 18 `QUOTE-` decoys) | `yolo/coco`: **F1 `1.000`** (12/12)<br>Warm **`35.0 ms`** · Cold `10.98 s`<br>`yolo/coco-nano`: F1 `0.957` (11/12) · Cold `4.96 s` | F1 `0.500` (6/12)<br>Warm `-n` `252.3 ms` · Cold **`2.41 s`** | N/A | **`picgrep`** (**2.0× F1**, **7.2× faster warm**, **0 false positives**). CLIP sees white text boxes but cannot distinguish `INV-` from `QUOTE-`. |
| **T5 · Composite QA Funnel**<br>`-blur -dark (bottle\|cup) text:/SALE-2026/` | 120 E-Commerce photos<br>(`GT = 24`, 24 `SOLD-OUT` decoys) | **F1 `0.909`** (P `1.00`, 20/24)<br>Warm **`28.2 ms`** · Cold `8.08 s` | F1 `0.708` (17/24)<br>Warm `-n` `252.3 ms` · Cold **`2.42 s`** | N/A | **`picgrep`** (**+28% F1**, **100% precision**, **8.9× faster warm**). |
| **T6 · Image Similarity & Near-Dupes**<br>re-JPEG, resize, 6% crop, bright, watermark | 65 photos<br>(`GT = 6`) | **F1 `1.000`** (6/6)<br>Cold **`42.8 ms`** · **`39.5 MB`** | F1 `0.833` (5/6)<br>Cold `1,945 ms` · `480.1 MB` | F1 `0.800` (P `1.00`, 4/6)<br>Cold `132.2 ms` · `43.8 MB` | **`picgrep --similar`** (**F1 `1.000`**, **45× faster & 12× less RAM than `rclip`**). `czkawka` achieves 1.00 precision at `-s 16` (within its recommended `<=20` range). |
| **T7a · Open Concept (Wildlife)**<br>`clip:"wild animals in nature"` | 128 COCO128<br>(`GT = 11`) | **F1 `1.000`** (11/11)<br>Cold **`1.96 s`** (**`264 MB`**) · Warm `438 ms` (**`138 MB`**) | F1 `0.909` (10/11)<br>Cold `2.48 s` (`480 MB`) · Warm `-n` **`236 ms`** (`194 MB`) | N/A | Both ViT-B/32 checkpoints score >0.90 F1 (`picgrep` +1 img, **1.8× less cold RAM**, 1.3× faster cold; `rclip` 1.9× faster warm). |
| **T7b · Open Concept (Unseen Prompt)**<br>`clip:"outdoor sports and recreation"` | 128 COCO128<br>(`GT = 19`, warm vision cache) | **F1 `0.526`** (10/19)<br>Warm **`410 ms`** (`137 MB`, **0 vision calls / 100% cache hit**) | F1 `0.474` (9/19)<br>Warm `-n` **`235 ms`** | N/A | `picgrep` +1 img with **0 vision re-inference** on new prompts via cached 512-dim SQLite vectors; `rclip -n` 1.7× faster warm. |
| **T7+ · Hybrid CLIP + YOLO**<br>`-blur clip:"wild animals in nature" -person` | 128 COCO128<br>(`--top 10`) | **Hybrid filter** (removed GT-verified `person`+animal photos `000136`, `000061`)<br>Warm **`465 ms`** | Cannot combine CLIP ranking with YOLO bounding-box negation | N/A | **Unique to `picgrep`**: open-vocabulary CLIP semantics + `-blur` / `-person` / `cat{2}` / OCR gates in one command! |

> **Changes since the `v0.2.1` run:** The F1 scores of `picgrep` and `czkawka` are the same. `rclip` finds 6 instead of 5 of the 12 invoices in T4. Cold `picgrep` runs are faster, partly because the release now ships ONNX Runtime 1.20.1 instead of using the 1.17 of Windows. The earlier T4 row showed the F1 of `yolo/coco` next to the time of `yolo/coco-nano`; both models now have their own numbers. Short runs are no longer rounded up to the next Windows timer tick, for any of the tools, and every `picgrep` cold run starts without a cache file.
>
> **Note on warm T4:** The three warm `picgrep` runs took `2,889`, `31` and `35 ms`. `picgrep` orders packs of the same cost tier by their measured speed. When the first search changes that order, the second one has to run a model on images that were decided without it. Later searches come from the cache.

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
rclip --json -t 11 "wild animals in nature"                     # cold after deleting %APPDATA%\rclip\db.sqlite3 (2.48 s), then -n warm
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
| **`rclip v5.1.6`** (`ViT-B-32-256-datacomp`, FP32, `batch=8`) | `14.14 s` | `70.7 img/s` | `489.8 MB` | **`227.6 ms`** (`-n`) / `299.2 ms` | `194.7 MB` |
| **`picgrep v0.3.7`** (`clip/open` OpenAI ViT-B/32 Q8, `batch=1`) | **`9.54 s`** | **`104.8 img/s`** | **`266.7 MB`** (**1.84× less**) | `462.7 ms` (same) / `440.6 ms` (new prompt) | **`137.6 MB`** (**1.42× less**) |
| **Neural Object Detection (Full 1,000-Image Pass)** | | | | | |
| **`picgrep v0.3.7`** (`yolo/coco-nano` 416px, full `person`) | **`9.55 s`** | **`104.8 img/s`** | **`87.9 MB`** (**5.6× less than `rclip`**) | **`53.5 ms`** (**4.3× faster than `rclip -n`**) | **`16.0 MB`** (**12× less**) |
| **Zero-ML Fast Pre-Filter / Perceptual Hash** | | | | | |
| **`picgrep v0.3.7`** (`core/quality`, `-blur -dark`) | **`142.1 ms`** | **`7,037 img/s`** | `57.8 MB` | **`48.5 ms`** | **`17.2 MB`** |
| **`czkawka 12.0.2`** (Gradient pHash, `-m 1 -s 16 -H`) | `340.4 ms` | `2,938 img/s` | **`51.9 MB`** | — (cache optional) | — |

> **Engineering Takeaway from Table 2:**
> - **CLIP vs CLIP (1,000 images):** `picgrep (clip/open)` is 1.48× faster on cold 1,000-image CLIP indexing (`9.54 s` vs `14.14 s`); its model is quantized (Q8, 224px) while `rclip` runs a full-precision one (FP32, 256px). `rclip` stays ~2× faster on warm CLIP text queries (`228 ms` vs `463 ms` via memory-mapped `.ort` text weights). `picgrep` uses **1.84× less cold RAM** (`267 MB` vs `490 MB`) and **1.42× less warm RAM** (`138 MB` vs `195 MB`), and lets you pre-filter with `-blur -dark` (`142 ms`) or `-person` before running CLIP.
> - **Neural Detection vs CLIP (1,000 images):** `picgrep` running **`yolo/coco-nano`** across all 1,000 images is 1.48× faster than `rclip`'s cold pass (`9.55 s` = `104.8 img/s`) while using **5.6× less cold RAM (`87.9 MB`)**, **12× less warm RAM (`16.0 MB`)**, and **4.3× faster warm queries (`53.5 ms`)** because warm structured queries run pure-Rust AST evaluation over SQLite WAL with zero neural network invocation.

---

## 3. Complete 12-Tool Ecosystem Comparison (Pros, Cons & When to Use Which)

| Tool | Category & Stack | Pros | Cons | Best Used For |
|------|------------------|------|------|---------------|
| **`picgrep` (`v0.3.7`)** | Structured + Open-Vocab Vision Grep · **Rust** | Object counts (`cat{2}`), spatial (`on`, `@top`), `-dog` negation, OCR regex, real CLIP ViT-B/32 (`clip:"..."`) + hybrid CLIP+YOLO, 35 packs, 3-valued short-circuiting, `--similar`, `-p` Kitty preview, `-0`, RAW/HEIC, MCP + VLM pre-filter (e.g., `vLLM` / Qwen2.5-VL), `16 MB` structured warm RAM | Warm CLIP text encoder load (~440 ms) slower than `rclip -n` (~230 ms); a repeated query can run models again when the measured pack order changes; 640px `YOLOX-S` cold pass heavier than 224px CLIP | **ML/CV dataset filtering, QA/Playwright CI, e-commerce/CCTV audits, hybrid semantic+structured search, AI Agent MCP** |
| **`rclip`** | Semantic CLIP CLI · **Rust** | Best-in-class natural language photo search (`"moody sunset"`), weighted image+text algebra, Kitty Grid TUI, RAW/HEIC, Homebrew/Scoop/apt/MSI | Cannot count objects (`0.30 F1`), weak negation (`0.63 F1`), no spatial boxes, no OCR regex, ~230 ms / 195 MB warm floor, no custom `.onnx` | **Personal photo libraries & open-ended semantic search** |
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
- It covers T1 to T7+ and the 1,000-image table. The published numbers are the median of three runs of the script.
- `coco_bench_suite\qa_invoice_120` and `coco_bench_suite\ecommerce_120` must be the versions with `QUOTE-` and `SOLD-OUT` decoys for T4 and T5. The tables of [BENCHMARKS.md](BENCHMARKS.md) use versions without decoys.
