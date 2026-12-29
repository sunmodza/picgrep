# `picgrep` Real Pretrained & Engine Benchmarks

All numbers below are **real wall-clock and engine measurements** taken on local hardware using the compiled release binary (`picgrep v0.1.0 --release`) and **official pretrained ONNX weights** (`Megvii YOLOX-Nano`, `YOLOX-Tiny`, `YOLOX-S`, `RapidOCR PP-OCRv4`) — no mocked timings.

<p align="center">
  <img src="assets/benchmarks.svg" alt="picgrep Real Pretrained ONNX and SQLite WAL Cache Benchmarks" width="100%" />
</p>

## Test Environment

| Component | Specification |
|-----------|---------------|
| **CPU** | Intel Core Ultra 7 270K Plus (24 Cores / 24 Threads) |
| **Memory** | 31.3 GB RAM |
| **OS** | Windows 11 (x86_64) |
| **ONNX Runtime** | `onnxruntime.dll` v1.17 (Windows inbox **CPU EP** — GPU DirectML/CUDA will accelerate ONNX stages further) |
| **Binary** | `picgrep v0.1.0` (`cargo build --release`) |
| **Models** | `core/quality` (0 MB), `core/color` (0 MB), `yolo/coco-nano` (3.5 MB), `yolo/coco-tiny` (19.3 MB), `yolo/coco` YOLOX-S (35.4 MB), `ocr/rapid` PP-OCRv4 (15.1 MB) |

> **Methodology note:** Every cold run clears the SQLite cache (`picgrep cache clear`) beforehand. Scaling & output-mode warm times report the **median of 3 consecutive runs**. Both **CLI wall-clock** (full OS process spawn + teardown) and **Engine elapsed** (`--explain` internal pipeline timer) are reported.

---

## 1. End-to-End Real Pretrained Scenarios (Naive vs Funnel vs Warm Cache)

| Scenario & Dataset | Query | Naive (No Short-Circuit) | Funnel Cold (YOLOX-S) | Funnel Cold (YOLOX-Nano) | Warm Cache (2nd Run) | Skipped Calls |
|--------------------|-------|--------------------------|-----------------------|--------------------------|----------------------|---------------|
| **QA / Invoice Triage**<br>120 real 640×480 photos | `-blur dog text:/INV-\d+/` | `26.10 s` | **`14.07 s`** (`1.86×`) | **`5.97 s`** (**`4.37×`**) | **`14 ms`** engine / `58.7 ms` wall (`445×`) | **-50% YOLO · -75% OCR** (90/120 short-circuited) |
| **E-Commerce Dual (`OR` + `AND`)**<br>120 real 640×480 photos (blur, dark, sharp, `SALE-2026`) | `blur \| (-dark cat text:/SALE-2026/)` | `26.00 s` | **`13.24 s`** (`1.96×`) | — | **`58.6 ms`** wall (`444×`) | **-62.5% YOLO · -71.7% OCR** (86/120 short-circuited) |
| **Playwright 720p UI Regression**<br>120 1280×720 PNG dashboards | `-dark text:/Error 500/ @top` | `27.81 s` | **`17.86 s`** (`1.56×`) | — | **`58.2 ms`** wall (`478×`) | **-40.0% OCR** (48 dark screens skipped) |
| **Spatial Scene Filtering**<br>111 unedited CC living-room photos | `cat{2} on sofa -dog` | `8.06 s` | **`8.06 s`** (16 exact dupes auto-deduped via BLAKE3) | — | **`8 ms`** engine / `58.1 ms` wall (`139×`) | 14.4% intra-run BLAKE3 dedup hits |
| **Zero-ONNX Pure Rust Heuristics**<br>1,000 unique-BLAKE3 640×480 JPEGs | `-blur -dark red` | `435.2 ms` (`2,298 img/s`) | **`435.2 ms`** (`42.1 MB` peak RAM) | — | **`58.0 ms`** wall (`7.5×`) | Built-in SIMD decode + Laplacian + HSV |

---

## 2. Per-Pack Latency & Throughput Tiers (Cold CPU)

Measured on the **exact same 60 real 640×480 photos** with `--no-cache`:

| Pack ID | Model / Runner | Role | Cost Tier | Weight Size | Total (60 imgs) | Latency / Image | Throughput | Peak RAM |
|---------|----------------|------|-----------|-------------|-----------------|-----------------|------------|----------|
| `core/quality` | Built-in Laplacian / luma | `classifier` | `very_low` | `0 MB` | `41.0 ms` | **`0.68 ms`** | **`1,463.4 img/s`** | `2.5 MB` |
| `core/color` | Built-in HSV palette | `enricher` | `very_low` | `0 MB` | `58.5 ms` | **`0.98 ms`** | **`1,025.6 img/s`** | `36.5 MB` |
| `yolo/coco-nano` | Megvii YOLOX-Nano (416×416) | `detector` | `low` | `3.5 MB` | `1,011.1 ms` | **`16.85 ms`** | **`59.3 img/s`** | `71.8 MB` |
| `yolo/coco-tiny` | Megvii YOLOX-Tiny (416×416) | `detector` | `low` | `19.3 MB` | `1,659.8 ms` | **`27.66 ms`** | **`36.1 img/s`** | `92.4 MB` |
| `yolo/coco` | Megvii YOLOX-S (640×640) | `detector` | `medium` | `35.4 MB` | `4,600.4 ms` | **`76.67 ms`** | **`13.0 img/s`** | `132.4 MB` |
| `ocr/rapid` | RapidOCR PP-OCRv4 (Det+Rec) | `ocr` | `medium` | `15.1 MB` | `9,490.0 ms` | **`158.17 ms`** | **`6.3 img/s`** | `134.7 MB` |

> **Key takeaway:** `core/quality` is **112× faster** than `YOLOX-S` and **232× faster** than `RapidOCR` on CPU. That 2-order-of-magnitude spread is why `picgrep`'s cost-based 3-valued short-circuit funnel cuts cold runtime dramatically on real folders.

---

## 3. SQLite WAL Cache Scaling & Bounded Peak Memory

Tested on **100 → 5,000 distinct real 640×480 JPEGs**, every single file given a **unique BLAKE3 hash** (zero hash-deduplication cheating), running `-blur -dark`:

| Dataset Size | Cold Pure Rust | Cold Throughput | Cold Peak RAM | Warm Engine (`--explain`) | Warm CLI Wall (Med of 3) | Warm Throughput (Engine / Wall) | Warm Peak RAM |
|--------------|----------------|-----------------|---------------|---------------------------|--------------------------|----------------------------------|---------------|
| **100 images** | `84.0 ms` | `1,190 img/s` | `33.7 MB` | **`10 ms`** | `57.2 ms` | `10,000` / `1,748 img/s` | **`14.2 MB`** |
| **500 images** | `282.8 ms` | `1,768 img/s` | `38.9 MB` | **`29 ms`** | `58.5 ms` | `17,241` / `8,547 img/s` | **`14.9 MB`** |
| **1,000 images** | `376.3 ms` | `2,657 img/s` | `48.8 MB` | **`51 ms`** | `89.3 ms` | `19,608` / `11,198 img/s` | **`15.4 MB`** |
| **5,000 images** | **`1.28 s`** | **`3,912 img/s`** | **`53.3 MB`** | **`174 ms`** | **`213.5 ms`** | **`28,736`** / **`23,419 img/s`** | **`18.1 MB`** |

> **Bounded memory proof:** Scaling 50× from `100` to `5,000` images increases warm peak working set by only **+3.9 MB** (`14.2 MB → 18.1 MB`) because `picgrep` streams files through fixed-capacity bounded channels.

---

## 4. Interactive Threshold Retuning & Query Exploration (Zero ONNX Calls)

Because `picgrep` caches raw detections down to `cache_conf_floor = 0.15` (keyed by `(blake3, pkg_id, pkg_version, conf_floor)`), iterating on thresholds, quantifiers, or boolean logic after a single YOLOX-S scan triggers **0 ONNX inference calls**:

Dataset: **111 real Creative Commons photos** (`cats_pool`, already scanned once with `yolo/coco`):

| Follow-up Query | Matched | Cache Hit Rate | ONNX Calls | Engine Elapsed | CLI Wall |
|-----------------|---------|----------------|------------|----------------|----------|
| `cat~0.8` | 56 / 111 | **100.0%** (111 / 0) | **0** | **`7 ms`** | `58.7 ms` |
| `cat~0.5` | 83 / 111 | **100.0%** (111 / 0) | **0** | **`9 ms`** | `58.5 ms` |
| `cat~0.25` | 89 / 111 | **100.0%** (111 / 0) | **0** | **`10 ms`** | `58.6 ms` |
| `cat{2} on sofa -dog` | 5 / 111 | **100.0%** (111 / 0) | **0** | **`8 ms`** | `27.7 ms` |
| `dog \| cat{2}` | 35 / 111 | **100.0%** (111 / 0) | **0** | **`8 ms`** | `58.3 ms` |

---

## 5. CLI Output Modes & Early Exit (1,000 Cached Images)

Median of 3 consecutive CLI wall-clock runs on **1,000 unique-BLAKE3 cached JPEGs**:

| Output Mode | Command Flag | Median Wall Time | Notes |
|-------------|--------------|------------------|-------|
| **Early Exit** | `-l --limit 5` | **`27.3 ms`** | Stops pipeline immediately after 5th match |
| **Count Only** | `-c` | **`89.0 ms`** | Prints total match count |
| **Path Streaming** | `-l` | **`89.0 ms`** | Streams matching paths as found |
| **Structured JSONL** | `--jsonl` | **`89.1 ms`** | Full boxes, confs, tags (+0.1 ms vs `-c`) |
| **Contact Sheet** | `--limit 12 --contact-sheet out.jpg` | **`89.7 ms`** | Decodes, tiles 12 photos + draws labels/boxes |

---

## 6. Corrupt-File Resilience (1,020 Files = 1,000 Valid + 20 Truncated/Corrupt)

```bash
picgrep -r -c --no-cache --explain "-blur -dark" ./corrupt_1020
```

- **Scanned**: `1,020` files (`1,000` valid 640×480 JPEGs + `20` deliberately corrupted/truncated `.jpg` headers)
- **Result**: `916` valid matches, **`20` corrupt skipped cleanly** (logged to `stderr`), **`0` crashes**, exit code `0`, total cold time **`387 ms`**.

---

## 7. Reproducing on Your Machine

```bash
# 1. Install starter packs (YOLOX-S + RapidOCR PP-OCRv4 + Quality + Color)
picgrep install @bundle/starter
picgrep doctor

# 2. Measure cold funnel vs warm cache on any image folder
picgrep cache clear
picgrep -r -c --explain "-blur dog text:/INV-\d+/" ./your-images
picgrep -r -c --explain "-blur dog text:/INV-\d+/" ./your-images

# 3. Try lightweight YOLOX-Nano (3.5 MB, ~4.5x faster than YOLOX-S on CPU)
picgrep remove yolo/coco && picgrep install yolo/coco-nano
picgrep -r -c --explain "-blur dog" ./your-images

# 4. Run the built-in synthetic ORT pipeline smoke test (300 images)
cargo test --release -p picgrep-engine --test real_onnx_e2e -- --nocapture
```
