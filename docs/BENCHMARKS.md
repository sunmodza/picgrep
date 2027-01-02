# `picgrep` Real Pretrained & Engine Benchmarks

All numbers below are **real wall-clock and engine measurements** taken on local hardware using the released Windows binary (`picgrep v0.3.7`), **official pretrained ONNX weights** (`Megvii YOLOX-Nano`, `YOLOX-Tiny`, `YOLOX-S`, `RapidOCR PP-OCRv4`), and the standard **COCO128** image set + 720p UI screenshots — no mocked timings.

<p align="center">
  <img src="assets/benchmarks.svg" alt="picgrep Real Pretrained ONNX and SQLite WAL Cache Benchmarks on COCO128" width="100%" />
</p>

## Test Environment

| Component | Specification |
|-----------|---------------|
| **CPU** | Intel Core Ultra 7 270K Plus (24 Cores / 24 Threads) |
| **Memory** | 31.3 GB RAM |
| **OS** | Windows 11 (x86_64) |
| **ONNX Runtime** | `onnxruntime.dll` v1.20.1, shipped with the release (**CPU EP**; released binaries run on the CPU only) |
| **Binary** | `picgrep v0.3.7` (`picgrep-x86_64-pc-windows-msvc.zip` from the GitHub release) |
| **Datasets** | Official **COCO128** (real photos of people, vehicles, bottles, cups, street scenes) + 1280×720 Playwright UI PNGs |

> **Methodology note:** Every time is the **median of 3 runs** of [`benchmarks/run_engine_bench.ps1`](../benchmarks/run_engine_bench.ps1). Every cold run starts without a picgrep cache file, like the first search after an installation; the images themselves are already in the file cache of Windows. Both **CLI wall-clock** (full OS process spawn + teardown) and **Engine elapsed** (`--explain` internal pipeline timer) are reported.
>
> **Compared with the earlier `v0.1.0` tables:** `v0.1.0` ran on ONNX Runtime 1.17, so the faster model times come from picgrep and from the newer runtime together. The old script also rounded short runs up to the next Windows timer tick (about 15 ms) and could miss the memory peak of short runs. This one waits for the exit of the process and reads the peak from Windows, so the RAM values of the two versions cannot be compared.

> **Early alpha:** `picgrep` is still in early alpha, so these scores may fluctuate between versions and between runs.

---

## 1. End-to-End Real Pretrained Scenarios (Naive vs Funnel vs Warm Cache)

| Domain & Dataset | Query | Naive (No Short-Circuit) | Funnel Cold (YOLOX-S) | Funnel Cold (YOLOX-Nano) | Warm Cache (2nd Run) | Skipped Model Calls |
|------------------|-------|--------------------------|-----------------------|--------------------------|----------------------|---------------------|
| **Receipt / Invoice QA**<br>120 COCO128 photos (60 blur, 30 no-person, 18 clean, 12 `INV-2026xx`) | `-blur person text:/INV-\d+/` | `15.01 s` | **`9.43 s`** (`1.59×`) | **`4.19 s`** (**`3.58×`**, finds 11 of 12) | **`10 ms`** engine / `34.2 ms` wall (`439×`) | **-50% YOLO · -75% OCR** (90/120 short-circuited) |
| **E-Commerce Catalog Audit (`OR` + `AND`)**<br>120 COCO128 product photos (blur, dark, sharp, `SALE-2026`) | `blur \| (-dark (bottle \| cup) text:/SALE-2026/)` | `14.70 s` | **`8.17 s`** (**`1.80×`**) | — | **`5 ms`** engine / `28.8 ms` wall (`511×`) | **-62% YOLO · -83% OCR** (100/120 short-circuited) |
| **CCTV / Street Traffic Audit**<br>120 COCO128 street/vehicle frames (**72 of 120 blurry or dark**, skipped before YOLO) | `-blur -dark (person near car \| person near bus \| person near truck)` | `4.13 s` | **`1.66 s`** (**`2.48×`**) | **`0.52 s`** (**`7.87×`**, finds 5 where YOLOX-S finds 7) | **`5 ms`** engine / `28.6 ms` wall (`144×`) | **-60% YOLO** (72 blurry/night frames skipped) |
| **Playwright 720p UI Regression**<br>120 1280×720 PNG dashboards | `-dark text:/Error 500/ @top` | `20.04 s` | **`13.03 s`** (`1.54×`) | — | **`5 ms`** engine / `29.6 ms` wall (`678×`) | **-40% OCR** (48 dark dashboards skipped) |
| **Zero-ONNX Pure Rust Heuristics**<br>1,000 unique-BLAKE3 640×480 JPEGs | `-blur -dark red` | `125.9 ms` (`7,945 img/s`) | **`125.9 ms`** (`51.0 MB` peak RAM) | — | **`50.2 ms`** wall (`2.5×`) | Built-in SIMD decode + Laplacian + HSV |

> **Note:** Of the 48 CCTV frames that reach YOLO, 15 repeat another frame byte for byte. picgrep takes most of those from its cache, so YOLO really ran on 43 frames.
>
> **Note on repeated queries:** YOLO and OCR have the same cost tier, and picgrep runs the one that it measured as faster first. After a first search this order can change, and then the same query has to run a model on images that were decided without it. The warm times above are medians; in one of three runs of the same kind of query in [COMPARISON.md](COMPARISON.md) (T4) the second search took `2.9 s` for this reason, and later ones about `33 ms`.

> **Conditions (`picgrep v0.3.7`):** The **`3.58×`** (Receipt QA) and **`7.87×`** (CCTV) speedups compare a smaller detector (**`YOLOX-Nano`**, 416px) against a naive **`YOLOX-S`** (640px) baseline, and the smaller detector misses some matches. Holding the model constant (**`YOLOX-S` vs `YOLOX-S`**), short-circuiting alone achieves **`1.54×` to `2.48×`** (`1.54×` UI, `1.59×` Receipt, `1.80×` E-Commerce, `2.48×` CCTV). In the CCTV street dataset, **72 of 120 frames are blurry or dark**, allowing early cheap heuristics to skip them before YOLO runs.

---

## 2. Per-Pack Latency & Throughput Tiers (60 Official COCO128 Photos, Cold CPU)

Measured on the **exact same 60 official COCO128 photos** (`640×480`) with `--no-cache`:

| Pack ID | Model / Runner | Role | Cost Tier | Weight Size | Total (60 imgs) | Latency / Image | Throughput | Peak RAM |
|---------|----------------|------|-----------|-------------|-----------------|-----------------|------------|----------|
| `core/quality` | Built-in Laplacian / luma | `classifier` | `very_low` | `0 MB` | `30.5 ms` | **`0.51 ms`** | **`1,967.2 img/s`** | `49.4 MB` |
| `core/color` | Built-in HSV palette | `enricher` | `very_low` | `0 MB` | `29.6 ms` | **`0.49 ms`** | **`2,030.5 img/s`** | `38.9 MB` |
| `yolo/coco-nano` | Megvii YOLOX-Nano (416×416) | `detector` | `low` | `3.5 MB` | `655.8 ms` | **`10.93 ms`** | **`91.5 img/s`** | `84.5 MB` |
| `yolo/coco-tiny` | Megvii YOLOX-Tiny (416×416) | `detector` | `low` | `19.3 MB` | `861.6 ms` | **`14.36 ms`** | **`69.6 img/s`** | `103.0 MB` |
| `yolo/coco` | Megvii YOLOX-S (640×640) | `detector` | `medium` | `35.4 MB` | `2,213.6 ms` | **`36.89 ms`** | **`27.1 img/s`** | `131.9 MB` |
| `ocr/rapid` | RapidOCR PP-OCRv4 (Det+Rec) | `ocr` | `medium` | `15.1 MB` | `5,168.5 ms` | **`86.14 ms`** | **`11.6 img/s`** | `134.8 MB` |

> **Key takeaway:** `core/quality` is **73× faster** than `YOLOX-S` and **169× faster** than `RapidOCR` on CPU, process start included. That spread is why `picgrep`'s cost-based 3-valued short-circuit funnel cuts cold runtime dramatically on real folders.

---

## 3. SQLite WAL Cache Scaling & Bounded Peak Memory

Tested on **100 → 5,000 distinct 640×480 JPEGs**, every single file given a **unique BLAKE3 hash** (zero hash-deduplication cheating), running `-blur -dark`:

| Dataset Size | Cold Pure Rust | Cold Throughput | Cold Peak RAM | Warm Engine (`--explain`) | Warm CLI Wall (Med of 3) | Warm Throughput (Engine / Wall) | Warm Peak RAM |
|--------------|----------------|-----------------|---------------|---------------------------|--------------------------|----------------------------------|---------------|
| **100 images** | `58.9 ms` | `1,698 img/s` | `50.5 MB` | **`4 ms`** | `25.2 ms` | `25,000` / `3,975 img/s` | **`13.8 MB`** |
| **500 images** | `92.9 ms` | `5,383 img/s` | `54.9 MB` | **`17 ms`** | `36.5 ms` | `29,412` / `13,699 img/s` | **`15.2 MB`** |
| **1,000 images** | `135.8 ms` | `7,363 img/s` | `57.9 MB` | **`26 ms`** | `48.8 ms` | `38,462` / `20,483 img/s` | **`17.0 MB`** |
| **5,000 images** | **`0.43 s`** | **`11,585 img/s`** | **`63.8 MB`** | **`110 ms`** | **`138.9 ms`** | **`45,455`** / **`35,987 img/s`** | **`22.9 MB`** |

> **Bounded memory proof:** Scaling 50× from `100` to `5,000` images increases warm peak working set by only **+9.1 MB** (`13.8 MB → 22.9 MB`) because `picgrep` streams files through fixed-capacity bounded channels.

---

## 4. Interactive Dataset Exploration & Threshold Retuning (Official COCO128)

Because `picgrep` caches raw detections down to `cache_conf_floor = 0.15` (keyed by `(blake3, pkg_id, pkg_version, conf_floor)`), iterating on confidence thresholds, counts, or boolean queries after a single cold scan (`4.62 s` on all **128 unedited official COCO128 photos**) triggers **0 ONNX inference calls**:

| Follow-up Query | Matched | Cache Hit Rate | ONNX Calls | Engine Elapsed | CLI Wall |
|-----------------|---------|----------------|------------|----------------|----------|
| `person~0.8` | 46 / 128 | **100.0%** (128 / 0) | **0** | **`5 ms`** | `25.9 ms` |
| `person~0.5` | 58 / 128 | **100.0%** (128 / 0) | **0** | **`5 ms`** | `26.8 ms` |
| `person~0.25` | 60 / 128 | **100.0%** (128 / 0) | **0** | **`5 ms`** | `27.6 ms` |
| `person{2} -car` | 8 / 128 | **100.0%** (128 / 0) | **0** | **`6 ms`** | `27.8 ms` |
| `car \| bus \| truck` | 13 / 128 | **100.0%** (128 / 0) | **0** | **`6 ms`** | `26.8 ms` |

---

## 5. CLI Output Modes & Early Exit (1,000 Cached Images)

Median of 3 consecutive CLI wall-clock runs on **1,000 unique-BLAKE3 cached JPEGs**:

| Output Mode | Command Flag | Median Wall Time | Notes |
|-------------|--------------|------------------|-------|
| **Early Exit** | `-l --limit 5` | **`25.0 ms`** | Stops pipeline immediately after 5th match |
| **Count Only** | `-c` | **`48.1 ms`** | Prints total match count |
| **Path Streaming** | `-l` | **`50.3 ms`** | Streams matching paths as found |
| **Structured JSONL** | `--jsonl` | **`50.9 ms`** | Full boxes, confs, tags (+2.8 ms vs `-c`) |
| **Contact Sheet** | `--limit 12 --contact-sheet out.jpg` | **`55.5 ms`** | Decodes, tiles 12 photos + draws labels/boxes |

---

## 6. Corrupt-File Resilience (1,020 Files = 1,000 Valid + 20 Truncated/Corrupt)

```bash
picgrep -r -c --no-cache --explain "-blur -dark" ./corrupt_1020
```

- **Scanned**: `1,020` files (`1,000` valid 640×480 JPEGs + `20` deliberately corrupted/truncated `.jpg` headers)
- **Result**: `916` valid matches, **`20` corrupt skipped cleanly** (logged to `stderr`), **`0` crashes**, exit code `0`, total cold time **`102 ms`**.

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

# 3. Try lightweight YOLOX-Nano (3.5 MB, ~3.4x faster than YOLOX-S on CPU)
picgrep remove yolo/coco && picgrep install yolo/coco-nano
picgrep -r -c --explain "-blur -dark (person near car | person near bus | person near truck)" ./cctv

# 4. Run the built-in synthetic ORT pipeline smoke test (300 images)
cargo test --release -p picgrep-engine --test real_onnx_e2e -- --nocapture
```

The script behind the tables on this page runs on Windows. It downloads no datasets; the top of the script lists the folders that it needs, and it names the ones that are missing. It uses its own picgrep folder under `-DataRoot`.

```powershell
powershell -ExecutionPolicy Bypass -File benchmarks/run_engine_bench.ps1 -DataRoot D:\vgbench -Picgrep D:\tools\picgrep.exe
```
