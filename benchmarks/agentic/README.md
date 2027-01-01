# AgenticBench-V1 — Coding Agent Evaluation (`picgrep` Skill vs No Skill)

**AgenticBench-V1** measures how much giving an AI coding agent the **`picgrep` Skill** (`skills/picgrep/SKILL.md`) improves **accuracy (F1)**, **vision token burn**, **API dollar cost**, **wall-clock latency**, and **error self-recovery** over local image directories — using real multimodal tool-calling models on **OpenRouter**.

This folder has two harnesses that share the tasks in `tasks.py`:

- **`run_pi_bench.py`** drives the unmodified Pi Coding Agent with the arms `pi_baseline`, `pi_rclip` and `pi_picgrep`. It runs `A1,A2,A4,A5,A7` by default. The published results in [docs/AGENTIC_BENCHMARK.md](../../docs/AGENTIC_BENCHMARK.md) and the main README come from it; that page also explains the setup and the dataset folders (`PICGREP_BENCH_DATA` or `--data-root`).
- **`run_agentic_bench.py`** uses its own small agent loop with the three arms below. It runs `A1` to `A6` by default. Sections 1, 3 and 4 describe this one.

---

## 1. Three Fair Experimental Arms (No Strawman)

Every arm receives the **exact same plain-English user prompt** with zero `picgrep` hints, inside an isolated per-trial sandbox:

| Arm | Tools Available | What It Measures |
|-----|-----------------|------------------|
| **`vlm_direct` (Arm A)** | `list_files`, `read_images` (up to 8 resized images/call), `submit_answer` | Default VLM behavior when asked to inspect a folder of 120–128 images directly (vision token burn & counting/context limits). |
| **`python_diy` (Arm B)** | `list_files`, `read_images`, `run_shell` (OS shell + Python/`uv`, **`picgrep` hidden**), `submit_answer` | **Anti-strawman arm:** what a capable coding agent does without `picgrep` (writing ad-hoc PIL/OpenCV/OCR/YOLO scripts or installing packages). |
| **`picgrep_skill` (Arm C)** | `skills/picgrep/SKILL.md` in system prompt + `list_files`, `read_images`, `run_shell` (`picgrep` on PATH, clean per-trial SQLite cache), `submit_answer` | Real-world agent performance with `picgrep` (structured DSL, SQLite cache on follow-ups, `--contact-sheet` → VLM handoff, `E104` error recovery). |

---

## 2. Seven Agentic Tasks (`A1–A7`)

| ID | Task | Dataset & Ground Truth | Core Capability Tested |
|----|------|------------------------|------------------------|
| **A1** | **Strict Visual UI QA** | 120 Playwright 720p PNGs (`GT = 24` light-mode `@top` `Error 500`, `12` `@bottom` decoys) | Spatial anchor (`@top`) + OCR + `-dark` |
| **A2** | **Presence + Strict Multi-Class Negation** | 128 official COCO128 (`GT = 54` `person`, 0 `car/bus/truck`) | F1 + forbidden vehicle leak rate |
| **A3** | **Multi-Turn Follow-Up Retuning** | 128 COCO128 (Turn 1: `person` → Turn 2: sharp, `>=2 people`, 0 `car`) | SQLite WAL cache reuse across agent refinement turns |
| **A4** | **Hybrid Pre-Filter + VLM Reasoning** | 120 Invoice QA photos (`GT = 12` sharp `person` + `INV-XXXXXX`, `18` `QUOTE-` decoys) | Filtering 120→12 then reading codes + describing scenes via `--contact-sheet` (7.8× fewer images opened than the baseline over all tasks of the published Pi run) |
| **A5** | **Open Concept + Strict Negation (Top-10)** | 128 COCO128 (`GT` = wildlife with **0 people**) | Combining `clip:"..."` with strict `-blur -person` |
| **A6** | **Autonomous Error Recovery (`E104`)** | 128 COCO128 + injected colliding `warehouse/audit` manifest (`bottle`) | Reading `E104` diagnostic and self-correcting to `yolo:bottle` |
| **A7** | **Pure Open Concept (Top-11)** | 128 COCO128 (`GT = 11` wildlife) | Ranking with `clip:"..."` alone |

---

## 3. Recommended OpenRouter Model Lineup (Live Verified)

All models below support **native multimodal image input + tool calling + 1M context** on OpenRouter:

| Tier | OpenRouter Slug | Pricing (In / Out per 1M) | Why Benchmark It |
|------|-----------------|---------------------------|------------------|
| **Frontier Coding Agent** | `anthropic/claude-sonnet-5.6` | `$2.00 / $10.00` | Gold-standard coding-agent baseline (Claude Code class). |
| **Frontier Native Vision** | `google/gemini-4-hydrogen` | `$1.50 / $7.50` | Strongest native multimodal VLM competitor for Arm A (`vlm_direct`). |
| **Frontier OpenAI Agent** | `openai/gpt-6.2-sol` | `$2.00 / $10.00` | Balanced OpenAI agentic workhorse (`gpt-6.3-astra` optional). |
| **Fast Budget Anthropic** | `anthropic/claude-haiku-5.5` | `$0.10 / $0.50` | **Headline test:** Can `$0.10/M` Haiku + `picgrep` beat `$2/M` Sonnet WITHOUT `picgrep`? |
| **Fast Budget OpenAI** | `openai/gpt-6-luna` | `$0.10 / $0.50` | Low-cost OpenAI tool-calling & vision comparison. |
| **Open-Weight MoE** | `qwen/qwen4-35b-a3b` | `$0.06 / $0.36` | Ultra-cheap open-weight model proving `picgrep` elevates small models. |
| **Ultra-Budget DeepSeek** | `deepseek/deepseek-v4.1-flash` | `$0.05 / $0.24` | Lowest-cost vision + tool baseline. |

Built-in `--preset` options: `smoke`, `frontier-vs-budget`, `flagship`, `budget`, `all`.

---

## 4. Quick Start

### Step 1 — Zero-Cost Dry Run (Validates Datasets, `picgrep`, Sandboxes & Live OpenRouter Catalog)
```bash
uv run benchmarks/agentic/run_agentic_bench.py --preset frontier-vs-budget --dry-run
```

### Step 2 — Cheap Live Smoke Test (~$0.05)
```powershell
$env:OPENROUTER_API_KEY = "sk-or-v1-..."
uv run benchmarks/agentic/run_agentic_bench.py --preset smoke --tasks A1,A4 --arms vlm_direct,picgrep_skill --trials 1 --budget-usd 0.50
```

### Step 3 — Full Paper-Grade Run (Mean ± SD, 3 Trials, Hard Budget Cap)
```bash
export OPENROUTER_API_KEY="sk-or-v1-..."
uv run benchmarks/agentic/run_agentic_bench.py \
  --preset frontier-vs-budget \
  --arms vlm_direct,python_diy,picgrep_skill \
  --tasks A1,A2,A3,A4,A5,A6 \
  --trials 3 \
  --budget-usd 5.00
```

Outputs saved under `benchmarks/agentic/results/<timestamp>/`:
- `trajectories/*.jsonl` — Complete turn-by-turn tool calls, token usage, latency, and diagnostics for public auditing
- `summary.json` — Raw per-trial metrics
- `REPORT.md` — Auto-generated Markdown summary tables
