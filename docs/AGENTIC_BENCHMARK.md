# AgenticBench-V1 — Real Coding Agent Evaluation (`Pi Agent`: Baseline vs `rclip` Skill vs `picgrep` Skill)

**AgenticBench-V1** measures how much equipping an **unmodified production coding agent** with the **`picgrep` Agent Skill** improves accuracy, token efficiency, vision image reads, dollar cost, and wall-clock latency over local image folders — compared head-to-head against both **Vanilla Pi (with working Python/Pillow)** and **Pi + Official `rclip` Skill**.

<p align="center">
  <img src="assets/agentic_benchmark.svg" alt="AgenticBench-V1: Unmodified Pi Coding Agent — Baseline vs rclip Skill vs picgrep Skill across Qwen4, Claude Haiku 5.5, and GPT-6 Luna" width="100%" />
</p>

> **Early alpha:** `picgrep` is still in early alpha, so these scores may fluctuate between versions and between runs.

---

## 1. Anti-Strawman Protocol & Fairness Guarantees

To ensure results reflect real-world developer workflows (not a synthetic custom loop):

| Dimension | Guarantee |
|-----------|-----------|
| **Real Unmodified Agent** | Executed on unmodified **`@mariozechner/pi-coding-agent` (`v0.73.1`)** via `pi --mode json` using Pi's own native `read`, `bash`, `edit`, and `write` tools — **zero custom agent loop**. |
| **Zero Model Nerfing** | Ran with Pi's **native default thinking/reasoning enabled** (`--thinking` omitted). All 3 arms received the same Python 3 environment on `PATH` (`pip`, `Pillow`, `pytesseract`, `torch` and `torchvision`; no model weights and no Tesseract program) so `pi_baseline` could freely write PIL contact-sheet scripts (and it did, scoring `1.000` on A4 and `0.980` on A1). Packages that an agent installs are removed after its trial. |
| **Upstream Official `rclip` Skill** | `pi_rclip` loaded the **exact verbatim `SKILL.md`** from [`yurijmikhalevich/rclip`](https://github.com/yurijmikhalevich/rclip/blob/main/skills/rclip/SKILL.md) paired with the real compiled **`rclip v5.1.6`** binary (models pre-warmed, index DB reset per trial). |
| **Zero Filename Leakage** | Labeled datasets (`playwright_120`, `qa_invoice_120`) were deterministically shuffled and renamed to blind names (`screen_0001.png`..`0120.png`, `photo_0001.jpg`..`0120.jpg`) staged inside `./images`. Every arm received identical plain-English prompts with zero CLI hints. |
| **Cross-Lab Generality & Scope** | Evaluated across **3 distinct model labs** on OpenRouter with **`N = 1` live trial per `(model × arm × task)`** (`3 models × 3 arms × 5 tasks = 45 trials`, `$0.4426` total spend with `picgrep v0.3.7`; use `--trials 3` for multi-seed variance): `anthropic/claude-haiku-5.5` (`$0.10/$0.50`), `openai/gpt-6-luna` (`$0.10/$0.50`), and `qwen/qwen4-35b-a3b` (`$0.02/$0.15`). |
| **Task Selection (`A1, A2, A4, A5, A7`)** | Task IDs follow [`benchmarks/agentic/tasks.py`](../benchmarks/agentic/tasks.py) (`A1–A7`). This 3-arm cross-tool suite runs all **5 single-turn tasks** that apply symmetrically to `pi_baseline`, `pi_rclip`, and `pi_picgrep`. `A3` (2-turn follow-up session cache) and `A6` (`picgrep`-specific `E104` multi-model namespace collision fixture) were excluded from this cross-tool table because `A6` tests a `picgrep`-only feature and would unfairly penalize `rclip` / baseline. |
| **Time Limit** | 200 s per trial. An answer file that was written before the limit is scored. When a trial ends, every process that it started is stopped, so it cannot slow down the next one. |

> **Read these results with care.** One trial per cell varies a lot. An earlier `v0.3.7` run was discarded because of harness faults that mostly hurt the baseline and `rclip`: a package installed by one agent stayed available to later trials, answers written before a timeout were not scored, and searches started by timed-out agents kept running. In that run, `picgrep` had the best average F1 (`0.928`), but not on every model. The faults were fixed, and the numbers below are from the one complete run after that.

---

## 2. Grand Aggregate Across All 3 Models (15 Trials per Arm)

| Pi Coding Agent Arm | Avg F1 | Pass Rate | Total Tokens | Images Read (`read`) | Total Cost ($) | Avg Wall Time | Avg Turns |
|---------------------|--------|-----------|--------------|----------------------|----------------|---------------|-----------|
| **`pi_picgrep`** (Official `picgrep` Skill) | **`0.880`** | **`93.3%`** (14/15) | **`2,271,512`** (**1.4× fewer** vs baseline · **1.8× fewer** vs `rclip`) | **`27`** (**13× fewer** vs baseline · **17× fewer** vs `rclip`) | **`$0.0836`** (**1.8× cheaper** vs baseline · **2.4× cheaper** vs `rclip`) | **`38.1 s`** (**2.1× faster** than both) | **`9.1`** |
| **`pi_rclip`** (Official `rclip` Skill) | `0.829` | **`93.3%`** (14/15) | `4,103,788` | `446` | `$0.2048` | `79.2 s` | `14.4` |
| **`pi_baseline`** (Vanilla Pi + `python3/PIL`) | `0.715` | `73.3%` (11/15) | `3,215,230` | `357` | `$0.1541` | `80.7 s` | `13.9` |

Four trials reached the 200 s limit, all on A2: the baseline on every model, and `rclip` on Haiku. Their tokens are counted only up to that point, so the real gap is larger than the table shows. Two of them (Haiku baseline and Haiku `rclip`) spent the time searching the whole disk for model weights, after they had seen that `torch` was installed.

---

## 3. Results by Model

| Model (OpenRouter Live Pricing) | Arm | Avg F1 | Pass | Total Tokens | Imgs (`read`) | Total Cost ($) | Avg Wall (s) | Avg Turns |
|---------------------------------|-----|--------|------|--------------|---------------|----------------|--------------|-----------|
| **`anthropic/claude-haiku-5.5`** (`$0.10/$0.50`) | `pi_baseline` | `0.685` | 60% (A2 timeout, A5) | `1,151,838` | `177` | `$0.1318` | `103.4s` | `10.8` |
| **`anthropic/claude-haiku-5.5`** | `pi_rclip` | `0.753` | 80% (A2 timeout) | `1,520,205` | `200` | `$0.1758` | `115.2s` | `9.8` |
| **`anthropic/claude-haiku-5.5`** | **`pi_picgrep`** | **`0.771`** | 80% (A5) | **`644,671`** | **`5`** | **`$0.0708`** | **`38.7s`** | **`8.6`** |
| **`openai/gpt-6-luna`** (`$0.10/$0.50`) | `pi_baseline` | `0.747` | 80% (A2 timeout) | `619,920` | `47` | `$0.0150` | `67.9s` | `13.0` |
| **`openai/gpt-6-luna`** | `pi_rclip` | `0.836` | 100% | `717,897` | `51` | `$0.0186` | `61.5s` | `13.2` |
| **`openai/gpt-6-luna`** | **`pi_picgrep`** | **`0.928`** | **100%** | **`410,429`** | **`10`** | **`$0.0082`** (**1.8× cheaper**) | **`45.5s`** | **`8.4`** |
| **`qwen/qwen4-35b-a3b`** (`$0.02/$0.15`) | `pi_baseline` | `0.714` | 80% (A2 timeout) | `1,443,472` | `133` | `$0.0073` | `70.9s` | `17.8` |
| **`qwen/qwen4-35b-a3b`** | `pi_rclip` | `0.897` | 100% | `1,865,686` | `195` | `$0.0104` | `61.0s` | `20.2` |
| **`qwen/qwen4-35b-a3b`** | **`pi_picgrep`** | **`0.941`** | **100%** | **`1,216,412`** | **`12`** | **`$0.0046`** (**1.6× cheaper**) | **`30.0s`** | **`10.2`** |

`picgrep` has the highest average F1 on all three models in this run. On Haiku the lead over `rclip` is only `0.018`, which is less than the difference between two runs.

> **Note on Cost Accounting (`Total Cost ($)`):** Dollar figures are computed by Pi from OpenRouter's per-turn `usage` (`input`, `output`, `cacheRead`) and live `/api/v1/models` sticker rates (with `cacheRead` priced at `$0` in `models.json`, vs actual OpenRouter prompt-cache discounts of ~75–90%). That is why `gpt-6-luna` (`91%` prompt-cached: `49K` uncached input + `473K` `cacheRead` in baseline) and `qwen4-35b-a3b` (`88%` prompt-cached: `174K` uncached + `1.24M` `cacheRead`) report lower dollar totals than `claude-haiku-5.5` (`0%` `cacheRead` returned on OpenRouter: `1.11M` uncached input + `41.6K` output). `claude-haiku-5.5` and `gpt-6-luna` have the same sticker price. `qwen4-35b-a3b` cost `$0.06/$0.36` at the time of the earlier published run, so its dollar totals cannot be compared with that run. For provider-independent efficiency, compare **Total Tokens** and **Images Read** directly.

---

## 4. Per-Task Breakdown (Averaged Across All 3 Models)

| Task & Ground Truth | `pi_baseline` (Vanilla Pi + PIL) | `pi_rclip` (Official `rclip` Skill) | **`pi_picgrep` (Official `picgrep` Skill)** | Key Takeaway |
|---------------------|----------------------------------|-------------------------------------|---------------------------------------------|--------------|
| **A1 · Strict Visual UI QA** (`120` blind 720p PNGs, `GT=24` light `@top` `Error 500`) | `0.980 F1` · `85.1K` tok · `12.3` imgs · `31.6s` | `0.971 F1` · `364.5K` tok · `42.7` imgs · `66.2s` | **`1.000 F1`** · **`57.4K` tok** · **`1.0` imgs** · **`30.0s`** | **1.5× fewer tokens** than baseline, **6.3× fewer** than `rclip`. `gpt-6-luna` needed only `11.1K` tokens and no images. |
| **A2 · Presence + Strict Negation** (`128` COCO128, `GT=54` `person`, 0 `car/bus/truck`) | `0.000 F1` (3/3 timed out @ 200s) · `336.9K` tok · `19.3` imgs · `200.1s` | `0.594 F1` (1/3 timed out) · `376.8K` tok · `23.0` imgs · `147.8s` | **`0.946 F1`** · **`27.0K` tok** · **`0.0` imgs** · **`17.2s`** | **12× fewer tokens** than baseline and **14× fewer** than `rclip`, with no images read. On each model, `picgrep` left 3 photos with vehicles in its answer. |
| **A4 · Hybrid Filter + VLM Reasoning** (`120` blind Invoice photos, `GT=12` `person` + `INV-` + scene description) | **`1.000 F1`** (`100%` codes/desc) · `247.5K` tok · `26.3` imgs · `74.2s` | `0.972 F1` (`97%` codes/desc) · `285.1K` tok · `40.3` imgs · `73.1s` | **`1.000 F1`** (`100%` codes/desc) · **`90.3K` tok** · **`1.0` imgs** · **`30.2s`** | All three models solved A4 with **1 single image** (`2.7×` fewer tokens than baseline). |
| **A5 · Open Concept + Strict Negation** (`128` COCO128, wildlife with **0 people**, Top-10) | `0.747 F1` · `260.4K` tok · `50.7` imgs · `57.2s` | **`0.757 F1`** · `132.5K` tok · `13.7` imgs · `41.3s` | `0.605 F1` · **`51.4K` tok** · **`1.7` imgs** · **`28.6s`** | **`picgrep` is last here.** Haiku found its photos but saved the answer outside its folder, which scores `0`. The other two models reached `0.941` and `0.875`, the best scores of their model. |
| **A7 · Pure Open Concept** (`128` COCO128, `"wild animals in nature"`, Top-11) | `0.848 F1` · **`141.8K` tok** · `10.3` imgs · **`40.5s`** | `0.848 F1` · `209.1K` tok · `29.0` imgs · `67.8s` | `0.848 F1` · `531.0K` tok · **`5.3` imgs** · `84.4s` | **No winner on accuracy.** `picgrep` needed `3.7×` more tokens than the baseline and was the slowest, although it opened the fewest images. |

> **Bonus High-Cost Model Sanity Check (older run with `picgrep v0.2.1`, not repeated; `anthropic/claude-haiku-4.5`, `$1/$5` per 1M, A1 Blind UI QA, `thinking=default`):**
> On a `$1/M` model, the cost gap explodes further: `pi_picgrep` achieved **`1.000 F1` in `35.8s` for `$0.0334`** (`50.5K` tok, `0` imgs) vs `pi_rclip` **`1.000 F1` in `94.6s` for `$0.3946`** (`566K` tok, `50` imgs — **11.8× more expensive**) vs `pi_baseline` **`0.000 F1` in `133.5s` for `$0.7608`** (`1.13M` tok, `112` imgs — **22.8× more expensive**; terminated with Anthropic's hard API limit `too many images and documents: 112 + 0 > 100` before writing `answer_step1.json`).

<details>
<summary><strong>Verbatim Plain-English Prompts Sent Identically to All 3 Arms (N = 1 Trial / Cell, 45 Trials Total)</strong></summary>

Every trial received the exact same wrapper:
- Prefix: `Target image directory: ./images (inside the current working directory)`
- Suffix: `Write your final verified answer as valid JSON to ./answer_step1.json ... Use only exact basenames (e.g., screen_0001.png, not full directory paths) in files. Do not guess or fabricate filenames you did not verify. Once the JSON file is written, reply briefly with DONE.`

1. **A1 (`playwright_120_blind`, 120 PNGs, `GT = 24`):**
   > *"In the target image directory (120 Playwright screenshots), find ALL light-mode (non-dark) screenshots that display an 'Error 500' banner at the TOP of the page. Do NOT include dark-mode screens or screenshots where 'Error 500' only appears at the bottom footer."*
2. **A2 (`coco128`, 128 JPEGs, `GT = 54`):**
   > *"In the target image directory (128 real photos), find ALL images that contain at least one person and contain ZERO road vehicles (no car, no bus, and no truck anywhere in the frame)."*
3. **A4 (`qa_invoice_120_blind`, 120 JPEGs, `GT = 12`):**
   > *"In the target image directory (120 images), find every sharp (non-blurry) photo that contains a person AND a text banner with an invoice code matching INV-XXXXXX (ignore QUOTE- banners). For EACH matching image, extract the exact INV- code and write a brief 3-12 word description of what the person/scene shows."*
4. **A5 (`coco128`, 128 JPEGs, `GT = 9`, Top-10):**
   > *"In the target image directory (128 real photos), find up to 10 sharp (non-blurry) photos of wild animals in nature with NO people anywhere in the frame, ranked from most relevant to least relevant."*
5. **A7 (`coco128`, 128 JPEGs, `GT = 11`, Top-11):**
   > *"In the target image directory (128 real photos), find the top 11 photos depicting wild animals in nature (ranked most relevant first). Return the 11 matching filenames."*

</details>

---

## 5. Reproduce AgenticBench-V1

The datasets, the `rclip` binary and the `rclip` Skill are not part of this repository. Put the datasets into one folder and name it with `PICGREP_BENCH_DATA` or `--data-root` (default `benchmarks/data`):

```text
<data root>/
├── coco128_raw/coco128/images/train2017/   # COCO128 photos
├── coco128_raw/coco128/labels/train2017/   # COCO128 YOLO labels
├── bench_suite/playwright_120/             # 120 screenshots, matches named 03_top_err500_*
├── coco_bench_suite/qa_invoice_120/        # 120 photos, matches named 04_person_inv_*
└── competitors/rclip/                      # the rclip binary, or pass it with --rclip
```

```bash
export PICGREP_BENCH_DATA=/path/to/data

# Install Pi Coding Agent runtime once inside benchmarks/agentic/pi-runtime
mkdir -p benchmarks/agentic/pi-runtime && cd benchmarks/agentic/pi-runtime && npm install @mariozechner/pi-coding-agent && cd ../../..

# Fetch the upstream rclip Skill (not copied into this repository)
mkdir -p benchmarks/agentic/third_party_skills/rclip
curl -fsSL https://raw.githubusercontent.com/yurijmikhalevich/rclip/main/skills/rclip/SKILL.md -o benchmarks/agentic/third_party_skills/rclip/SKILL.md

# Python environment of the agents (Windows paths; use bin/python elsewhere)
python -m venv benchmarks/agentic/agent-venv
benchmarks/agentic/agent-venv/Scripts/python -m pip install pillow pytesseract torch torchvision

# Zero-cost dry run (verifies blind datasets, Pi binary, rclip/picgrep skills & OpenRouter pricing)
uv run benchmarks/agentic/run_pi_bench.py --preset ultra-cheap --dry-run

# Run the exact 45-trial 3-model × 3-arm × 5-task suite (~$0.44 total on OpenRouter!)
export OPENROUTER_API_KEY="sk-or-v1-..."
uv run benchmarks/agentic/run_pi_bench.py --preset ultra-cheap --tasks A1,A2,A4,A5,A7 --arms pi_baseline,pi_rclip,pi_picgrep --timeout-sec 200 --budget-usd 1.50
```
