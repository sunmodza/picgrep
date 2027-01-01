# `picgrep` Real Pretrained & Engine Benchmarks

All numbers below are **real wall-clock and engine measurements** taken on local hardware using the compiled release binary (`picgrep v0.1.0 --release`), **official pretrained ONNX weights** (`Megvii YOLOX-Nano`, `YOLOX-Tiny`, `YOLOX-S`, `RapidOCR PP-OCRv4`), and the standard **COCO128** image set + 720p UI screenshots — no mocked timings. They have not been measured again since `v0.1.0`; later versions changed some matching rules, packs and the reading of long screenshots, so your numbers can differ.

<p align="center">
  <img src="assets/benchmarks.svg" alt="picgrep Real Pretrained ONNX and SQLite WAL Cache Benchmarks on COCO128" width="100%" />
</p>

## Test Environment

| Component | Specification |
|-----------|---------------|
| **CPU** | Intel Core Ultra 7 270K Plus (24 Cores / 24 Threads) |
| **Memory** | 31.3 GB RAM |
| **OS** | Windows 11 (x86_64) |
| **ONNX Runtime** | `onnxruntime.dll` v1.17 (Windows inbox **CPU EP**; released binaries run on the CPU only) |
| **Binary** | `picgrep v0.1.0` (`cargo build --release`) |
| **Datasets** | Official **COCO128** (real photos of people, vehicles, bottles, cups, street scenes) + 1280×720 Playwright UI PNGs |

> **Methodology note:** Every cold run clears the SQLite cache (`picgrep cache clear`) beforehand. Scaling & output-mode warm times report the **median of 3 consecutive runs**. Both **CLI wall-clock** (full OS process spawn + teardown) and **Engine elapsed** (`--explain` internal pipeline timer) are reported.

---

## 1. End-to-End Real Pretrained Scenarios (Naive vs Funnel vs Warm Cache)

| Domain & Dataset | Query | Naive (No Short-Circuit) | Funnel Cold (YOLOX-S) | Funnel Cold (YOLOX-Nano) | Warm Cache (2nd Run) | Skipped Model Calls |
|------------------|-------|--------------------------|-----------------------|--------------------------|----------------------|---------------------|
| **Receipt / Invoice QA**<br>120 COCO128 photos (60 blur, 30 no-person, 18 clean, 12 `INV-2026xx`) | `-blur person text:/INV-\d+/` | `23.35 s` | **`13.51 s`** (`1.73×`) | **`5.18 s`** (**`4.51×`**) | **`13 ms`** engine / `57.3 ms` wall (`407×`) | **-50% YOLO · -75% OCR** (90/120 short-circuited) |
| **E-Commerce Catalog Audit (`OR` + `AND`)**<br>120 COCO128 product photos (blur, dark, sharp, `SALE-2026`) | `blur \| (-dark (bottle \| cup) text:/SALE-2026/)` | `23.17 s` | **`11.05 s`** (**`2.10×`**) | — | **`11 ms`** engine / `58.4 ms` wall (`397×`) | **-80% YOLO · -62% OCR** (96/120 short-circuited) |
| **CCTV / Street Traffic Audit**<br>120 COCO128 street/vehicle frames (**72 of 120 blurry or dark**, skipped before YOLO) | `-blur -dark (person near car \| person near bus \| person near truck)` | `9.10 s` | **`3.24 s`** (**`2.81×`**) | **`0.80 s`** (**`11.36×`**) | **`10 ms`** engine / `32.1 ms` wall (`283×`) | **-63% YOLO** (72 blurry/night frames skipped) |
| **Playwright 720p UI Regression**<br>120 1280×720 PNG dashboards | `-dark text:/Error 500/ @top` | `27.66 s` | **`17.90 s`** (`1.54×`) | — | **`10 ms`** engine / `57.6 ms` wall (`480×`) | **-40% OCR** (48 dark dashboards skipped) |
| **Zero-ONNX Pure Rust Heuristics**<br>1,000 unique-BLAKE3 640×480 JPEGs | `-blur -dark red` | `435.2 ms` (`2,298 img/s`) | **`435.2 ms`** (`42.1 MB` peak RAM) | — | **`58.0 ms`** wall (`7.5×`) | Built-in SIMD decode + Laplacian + HSV |

> **Note:** The recorded -63% in the CCTV row and the 72/120 count (60%) do not agree; the original log is not available.

> **Conditions (`picgrep v0.1.0`):** The **`4.51×`** (Receipt QA) and **`11.36×`** (CCTV) speedups compare a smaller detector (**`YOLOX-Nano`**, 416px) against a naive **`YOLOX-S`** (640px) baseline. Holding the model constant (**`YOLOX-S` vs `YOLOX-S`**), short-circuiting alone achieves **`1.54×` to `2.81×`** (`1.54×` UI, `1.73×` Receipt, `2.10×` E-Commerce, `2.81×` CCTV). In the CCTV street dataset, **72 of 120 frames are blurry or dark**, allowing early cheap heuristics to skip them before YOLO runs.

---

## 2. Per-Pack Latency & Throughput Tiers (60 Official COCO128 Photos, Cold CPU)

Measured on the **exact same 60 official COCO128 photos** (`640×480`) with `--no-cache`:

| Pack ID | Model / Runner | Role | Cost Tier | Weight Size | Total (60 imgs) | Latency / Image | Throughput | Peak RAM |
|---------|----------------|------|-----------|-------------|-----------------|-----------------|------------|----------|
| `core/quality` | Built-in Laplacian / luma | `classifier` | `very_low` | `0 MB` | `40.1 ms` | **`0.67 ms`** | **`1,496.3 img/s`** | `2.5 MB` |
| `core/color` | Built-in HSV palette | `enricher` | `very_low` | `0 MB` | `62.1 ms` | **`1.03 ms`** | **`966.2 img/s`** | `2.5 MB` |
| `yolo/coco-nano` | Megvii YOLOX-Nano (416×416) | `detector` | `low` | `3.5 MB` | `1,047.4 ms` | **`17.46 ms`** | **`57.3 img/s`** | `72.1 MB` |
| `yolo/coco-tiny` | Megvii YOLOX-Tiny (416×416) | `detector` | `low` | `19.3 MB` | `1,535.9 ms` | **`25.60 ms`** | **`39.1 img/s`** | `93.2 MB` |
| `yolo/coco` | Megvii YOLOX-S (640×640) | `detector` | `medium` | `35.4 MB` | `4,808.6 ms` | **`80.14 ms`** | **`12.5 img/s`** | `133.5 MB` |
| `ocr/rapid` | RapidOCR PP-OCRv4 (Det+Rec) | `ocr` | `medium` | `15.1 MB` | `7,103.9 ms` | **`118.40 ms`** | **`8.4 img/s`** | `135.7 MB` |

> **Key takeaway:** `core/quality` is **120× faster** than `YOLOX-S` and **177× faster** than `RapidOCR` on CPU. That spread is why `picgrep`'s cost-based 3-valued short-circuit funnel cuts cold runtime dramatically on real folders.

---

## 3. SQLite WAL Cache Scaling & Bounded Peak Memory

Tested on **100 → 5,000 distinct 640×480 JPEGs**, every single file given a **unique BLAKE3 hash** (zero hash-deduplication cheating), running `-blur -dark`:

| Dataset Size | Cold Pure Rust | Cold Throughput | Cold Peak RAM | Warm Engine (`--explain`) | Warm CLI Wall (Med of 3) | Warm Throughput (Engine / Wall) | Warm Peak RAM |
|--------------|----------------|-----------------|---------------|---------------------------|--------------------------|----------------------------------|---------------|
| **100 images** | `84.0 ms` | `1,190 img/s` | `33.7 MB` | **`10 ms`** | `57.2 ms` | `10,000` / `1,748 img/s` | **`14.2 MB`** |
| **500 images** | `282.8 ms` | `1,768 img/s` | `38.9 MB` | **`29 ms`** | `58.5 ms` | `17,241` / `8,547 img/s` | **`14.9 MB`** |
| **1,000 images** | `376.3 ms` | `2,657 img/s` | `48.8 MB` | **`51 ms`** | `89.3 ms` | `19,608` / `11,198 img/s` | **`15.4 MB`** |
| **5,000 images** | **`1.28 s`** | **`3,912 img/s`** | **`53.3 MB`** | **`174 ms`** | **`213.5 ms`** | **`28,736`** / **`23,419 img/s`** | **`18.1 MB`** |

> **Bounded memory proof:** Scaling 50× from `100` to `5,000` images increases warm peak working set by only **+3.9 MB** (`14.2 MB → 18.1 MB`) because `picgrep` streams files through fixed-capacity bounded channels.

---

## 4. Interactive Dataset Exploration & Threshold Retuning (Official COCO128)

Because `picgrep` caches raw detections down to `cache_conf_floor = 0.15` (keyed by `(blake3, pkg_id, pkg_version, conf_floor)`), iterating on confidence thresholds, counts, or boolean queries after a single cold scan (`10.43 s` on all **128 unedited official COCO128 photos**) triggers **0 ONNX inference calls**:

| Follow-up Query | Matched | Cache Hit Rate | ONNX Calls | Engine Elapsed | CLI Wall |
|-----------------|---------|----------------|------------|----------------|----------|
| `person~0.8` | 46 / 128 | **100.0%** (128 / 0) | **0** | **`9 ms`** | `58.2 ms` |
| `person~0.5` | 58 / 128 | **100.0%** (128 / 0) | **0** | **`11 ms`** | `58.6 ms` |
| `person~0.25` | 60 / 128 | **100.0%** (128 / 0) | **0** | **`10 ms`** | `58.3 ms` |
| `person{2} -car` | 8 / 128 | **100.0%** (128 / 0) | **0** | **`9 ms`** | `58.4 ms` |
| `car \| bus \| truck` | 13 / 128 | **100.0%** (128 / 0) | **0** | **`11 ms`** | `58.2 ms` |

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

# 2. Measure cold funnel vs warm cache (this query needs photos of people with a printed INV- number;
#    for scanned invoices leave out `person`)
picgrep cache clear
picgrep -r -c --explain "-blur person text:/INV-\d+/" ./your-images
picgrep -r -c --explain "-blur person text:/INV-\d+/" ./your-images

# 3. Try lightweight YOLOX-Nano (3.5 MB, ~4.5x faster than YOLOX-S on CPU)
picgrep remove yolo/coco && picgrep install yolo/coco-nano
picgrep -r -c --explain "-blur -dark (person near car | person near bus | person near truck)" ./cctv

# 4. Run the built-in synthetic ORT pipeline smoke test (300 images)
cargo test --release -p picgrep-engine --test real_onnx_e2e -- --nocapture
```
