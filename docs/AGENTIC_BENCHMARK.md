# AgenticBench-V1 — Real Coding Agent Evaluation (`Pi Agent`: Baseline vs `rclip` Skill vs `picgrep` Skill)

**AgenticBench-V1** measures how much equipping an **unmodified production coding agent** with the **`picgrep` Agent Skill** improves accuracy, token efficiency, vision image reads, dollar cost, and wall-clock latency over local image folders — compared head-to-head against both **Vanilla Pi (with working Python/Pillow)** and **Pi + Official `rclip` Skill**.

<p align="center">
  <img src="assets/agentic_benchmark.svg" alt="AgenticBench-V1: Unmodified Pi Coding Agent — Baseline vs rclip Skill vs picgrep Skill across Qwen4, Claude Haiku 5.5, and GPT-6 Luna" width="100%" />
</p>

---

## 1. Anti-Strawman Protocol & Fairness Guarantees

To ensure results reflect real-world developer workflows (not a synthetic custom loop):

| Dimension | Guarantee |
|-----------|-----------|
| **Real Unmodified Agent** | Executed on unmodified **`@mariozechner/pi-coding-agent` (`v0.73.1`)** via `pi --mode json` using Pi's own native `read`, `bash`, `edit`, and `write` tools — **zero custom agent loop**. |
| **Zero Model Nerfing** | Ran with Pi's **native default thinking/reasoning enabled** (`--thinking` omitted). All 3 arms received an identical working **Python 3 + `pip` + `Pillow`** environment on `PATH` so `pi_baseline` could freely write PIL contact-sheet scripts (and it did — scoring `1.000` on A1 and A4!). |
| **Upstream Official `rclip` Skill** | `pi_rclip` loaded the **exact verbatim `SKILL.md`** from [`yurijmikhalevich/rclip`](https://github.com/yurijmikhalevich/rclip/blob/main/skills/rclip/SKILL.md) paired with the real compiled **`rclip v5.1.6`** binary (models pre-warmed, index DB reset per trial). |
| **Zero Filename Leakage** | Labeled datasets (`playwright_120`, `qa_invoice_120`) were deterministically shuffled and renamed to blind names (`screen_0001.png`..`0120.png`, `photo_0001.jpg`..`0120.jpg`) staged inside `./images`. Every arm received identical plain-English prompts with zero CLI hints. |
| **Cross-Lab Generality** | Evaluated across **3 distinct model labs** on OpenRouter (**45 real trials**, `$0.3684` total spend): `anthropic/claude-haiku-5.5` (`$0.10/$0.50`), `openai/gpt-6-luna` (`$0.10/$0.50`), and `qwen/qwen4-35b-a3b` (`$0.06/$0.36`). |

---

## 2. Grand Aggregate Across All 3 Models (15 Trials per Arm)

| Pi Coding Agent Arm | Avg F1 | Pass Rate | Total Tokens | Images Read (`read`) | Total Cost ($) | Avg Wall Time | Avg Turns |
|---------------------|--------|-----------|--------------|----------------------|----------------|---------------|-----------|
| **`pi_picgrep`** (Official `picgrep` Skill) | **`0.953`** | **`100.0%`** (15/15) | **`1,608,936`** (**3.2× fewer** vs baseline · **2.4× fewer** vs `rclip`) | **`50`** (**7.8× fewer** vs baseline · **5.4× fewer** vs `rclip`) | **`$0.0867`** (**1.8× cheaper** vs baseline · **1.5× cheaper** vs `rclip`) | **`45.2 s`** (**1.85× faster** vs baseline · **1.47× faster** vs `rclip`) | **`10.6`** |
| **`pi_rclip`** (Official `rclip` Skill) | `0.918` | `100.0%` (15/15) | `3,925,520` | `270` | `$0.1279` | `66.5 s` | `16.3` |
| **`pi_baseline`** (Vanilla Pi + `python3/PIL`) | `0.787` | `86.7%` (13/15) | `5,094,220` | `390` | `$0.1538` | `83.6 s` | `16.7` |

---

## 3. Results by Model (Unanimous #1 Across Anthropic, OpenAI & Qwen)

| Model (OpenRouter Live Pricing) | Arm | Avg F1 | Pass | Total Tokens | Imgs (`read`) | Total Cost ($) | Avg Wall (s) | Avg Turns |
|---------------------------------|-----|--------|------|--------------|---------------|----------------|--------------|-----------|
| **`anthropic/claude-haiku-5.5`** (`$0.10/$0.50`) | `pi_baseline` | `0.753` | 80% (A2 timeout) | `861,677` | `61` | `$0.0960` | `79.0s` | `8.8` |
| **`anthropic/claude-haiku-5.5`** | `pi_rclip` | `0.942` | 100% | `628,981` | `79` | `$0.0766` | **`52.8s`** | **`9.6`** |
| **`anthropic/claude-haiku-5.5`** | **`pi_picgrep`** | **`0.979`** | **100%** | **`579,765`** | **`20`** | **`$0.0672`** | `53.1s` | `11.0` |
| **`openai/gpt-6-luna`** (`$0.10/$0.50`) | `pi_baseline` | `0.707` | 80% (A2 timeout) | `1,543,659` | `84` | `$0.0227` | `89.8s` | `19.0` |
| **`openai/gpt-6-luna`** | `pi_rclip` | `0.915` | 100% | `1,080,784` | `28` | `$0.0230` | `72.7s` | `16.6` |
| **`openai/gpt-6-luna`** | **`pi_picgrep`** | **`0.954`** | **100%** | **`411,929`** (**3.7× less**) | **`10`** | **`$0.0084`** (**2.7× cheaper**) | **`42.5s`** | **`9.4`** |
| **`qwen/qwen4-35b-a3b`** (`$0.06/$0.36`) | `pi_baseline` | `0.902` | 100% | `2,688,884` | `245` | `$0.0351` | `81.9s` | `22.4` |
| **`qwen/qwen4-35b-a3b`** | `pi_rclip` | `0.897` | 100% | `2,215,755` | `163` | `$0.0283` | `74.1s` | `22.8` |
| **`qwen/qwen4-35b-a3b`** | **`pi_picgrep`** | **`0.928`** | **100%** | **`617,242`** (**4.4× less**) | **`20`** | **`$0.0110`** (**3.2× cheaper**) | **`40.1s`** | **`11.4`** |

---

## 4. Per-Task Breakdown (Averaged Across All 3 Models)

| Task & Ground Truth | `pi_baseline` (Vanilla Pi + PIL) | `pi_rclip` (Official `rclip` Skill) | **`pi_picgrep` (Official `picgrep` Skill)** | Key Takeaway |
|---------------------|----------------------------------|-------------------------------------|---------------------------------------------|--------------|
| **A1 · Strict Visual UI QA** (`120` blind 720p PNGs, `GT=24` light `@top` `Error 500`) | `1.000 F1` · `97.7K` tok · `5.3` imgs · `34.3s` | `0.986 F1` · `145.6K` tok · `7.0` imgs · `41.3s` | **`1.000 F1`** · **`34.0K` tok** · **`0.3` imgs** · **`32.2s`** | **2.9× fewer tokens** than baseline, **4.3× fewer** than `rclip` (`gpt-6-luna` finished in 1 call, `11.5K` tok, `0` imgs, `$0.0004`!) |
| **A2 · Presence + Strict Negation** (`128` COCO128, `GT=54` `person`, 0 `car/bus/truck`) | `0.297 F1` (2/3 timed out @ 200s) · `717.3K` tok · `194.1s` | `0.892 F1` · `489.3K` tok · `16.0` imgs · `97.7s` | **`0.946 F1`** · **`27.1K` tok** · **`0.0` imgs** · **`20.6s`** | **26.5× fewer tokens & 9.4× faster** than baseline; **18.1× fewer tokens & 4.7× faster** than `rclip`, zero image reads! |
| **A4 · Hybrid Filter + VLM Reasoning** (`120` blind Invoice photos, `GT=12` `person` + `INV-` + scene description) | `1.000 F1` (`100%` codes/desc) · `394.7K` tok · `24.7` imgs · `74.2s` | `1.000 F1` (`100%` codes/desc) · `177.9K` tok · `13.3` imgs · `65.9s` | **`1.000 F1`** (`100%` codes/desc) · **`109.7K` tok** · **`5.0` imgs** · **`45.6s`** | Both `qwen4` & `gpt-6-luna` solved A4 with **1 single Contact Sheet image** (`3.6×` fewer tokens than baseline)! |
| **A5 · Open Concept + Strict Negation** (`128` COCO128, wildlife with **0 people**, Top-10) | `0.821 F1` · `154.6K` tok · `32.3` imgs · **`40.6s`** | `0.832 F1` · **`123.9K`** tok · `15.7` imgs · `46.4s` | **`0.882 F1`** · `143.2K` tok · **`5.3` imgs** · `65.8s` | **Highest F1 (`0.882`)** with **6× fewer image reads** and **0 person leaks**. *(Honest note: `haiku-5.5` ran 12 exploratory `picgrep` commands here, pushing average wall time to `65.8s`.)* |
| **A7 · Pure Open Concept** (`128` COCO128, `"wild animals in nature"`, Top-11) | `0.818 F1` · `333.8K` tok · `49.7` imgs · `74.6s` | `0.879 F1` · `371.8K` tok · `38.0` imgs · `81.3s` | **`0.939 F1`** (`1.000` on Haiku & GPT-6!) · **`222.3K` tok** · **`6.0` imgs** · **`61.9s`** | Even on `rclip`'s home turf, `picgrep` (`clip/open`) led on F1, tokens, images read, and wall time! |

> **Bonus High-Cost Model Sanity Check (`anthropic/claude-haiku-4.5`, `$1/$5` per 1M, A1 Blind UI QA, `thinking=default`):**
> On a `$1/M` model, the cost gap explodes further: `pi_picgrep` achieved **`1.000 F1` in `35.8s` for `$0.0334`** (`50.5K` tok, `0` imgs) vs `pi_rclip` **`1.000 F1` in `94.6s` for `$0.3946`** (`566K` tok, `50` imgs — **11.8× more expensive**) vs `pi_baseline` **`0.000 F1` in `133.5s` for `$0.7608`** (`1.13M` tok, `112` imgs — **22.8× more expensive**).

---

## 5. Reproduce AgenticBench-V1

```bash
# Install Pi Coding Agent runtime once inside benchmarks/agentic/pi-runtime
cd benchmarks/agentic/pi-runtime && npm install @mariozechner/pi-coding-agent && cd ../../..

# Zero-cost dry run (verifies blind datasets, Pi binary, rclip/picgrep skills & OpenRouter pricing)
uv run benchmarks/agentic/run_pi_bench.py --preset ultra-cheap --dry-run

# Run the exact 45-trial 3-model × 3-arm × 5-task suite (~$0.37 total on OpenRouter!)
export OPENROUTER_API_KEY="sk-or-v1-..."
uv run benchmarks/agentic/run_pi_bench.py --preset ultra-cheap --tasks A1,A2,A4,A5,A7 --arms pi_baseline,pi_rclip,pi_picgrep --timeout-sec 200 --budget-usd 1.50
```
