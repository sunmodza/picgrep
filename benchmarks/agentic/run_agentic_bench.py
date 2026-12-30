#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pillow>=10.0.0",
# ]
# ///
"""AgenticBench-V1 — Reproducible Benchmark Harness for Coding Agents WITH vs WITHOUT picgrep.

Compares 3 fair experimental arms on OpenRouter vision + tool-calling models:
  - Arm A (`vlm_direct`):    Native VLM inspecting images directly (no shell, no picgrep)
  - Arm B (`python_diy`):    Coding agent with Shell + Python/uv (anti-strawman baseline; no picgrep)
  - Arm C (`picgrep_skill`): Coding agent with `picgrep` + `skills/picgrep/SKILL.md`

Usage examples:
  # 1. Zero-cost dry run (validates datasets, ground truths, and live OpenRouter models/pricing)
  uv run benchmarks/agentic/run_agentic_bench.py --preset frontier-vs-budget --dry-run

  # 2. Low-cost smoke run (~$0.05) on Haiku 5.5 across A1 + A4
  $env:OPENROUTER_API_KEY="sk-or-..."
  uv run benchmarks/agentic/run_agentic_bench.py --preset smoke --tasks A1,A4 --arms vlm_direct,picgrep_skill --trials 1

  # 3. Full frontier-vs-budget paper run with hard $5 safety cap
  uv run benchmarks/agentic/run_agentic_bench.py --preset frontier-vs-budget --trials 3 --budget-usd 5.0
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

# Ensure local modules resolve cleanly whether run via `uv run` or `python`
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from openrouter_client import ModelPricing, OpenRouterClient  # noqa: E402
from tasks import (  # noqa: E402
    AgenticTask,
    discover_data_root,
    evaluate_submission,
    load_all_tasks,
)
from tools import VALID_ARMS, SandboxEnv  # noqa: E402

# Curated OpenRouter model presets (verified multimodal image + native tool calling, 1M context)
MODEL_PRESETS: dict[str, list[str]] = {
    # Ultra-cheap sanity check (~$0.05 total)
    "smoke": [
        "anthropic/claude-haiku-5.5",
    ],
    # Headline HN experiment: Does a $0.10/M model + picgrep beat a $2/M frontier model WITHOUT picgrep?
    "frontier-vs-budget": [
        "anthropic/claude-sonnet-5.6",
        "anthropic/claude-haiku-5.5",
        "google/gemini-4-hydrogen",
        "qwen/qwen4-35b-a3b",
    ],
    # Top 3 coding-agent workhorses across Anthropic, Google, and OpenAI
    "flagship": [
        "anthropic/claude-sonnet-5.6",
        "google/gemini-4-hydrogen",
        "openai/gpt-6.2-sol",
    ],
    # Ultra-cheap high-volume & open-weight models
    "budget": [
        "anthropic/claude-haiku-5.5",
        "openai/gpt-6-luna",
        "qwen/qwen4-35b-a3b",
        "deepseek/deepseek-v4.1-flash",
    ],
    # Full 6-model multi-provider matrix
    "all": [
        "anthropic/claude-sonnet-5.6",
        "anthropic/claude-haiku-5.5",
        "google/gemini-4-hydrogen",
        "openai/gpt-6.2-sol",
        "qwen/qwen4-35b-a3b",
        "deepseek/deepseek-v4.1-flash",
    ],
}


def find_picgrep_binary(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified --picgrep binary not found: {p}")

    ext = ".exe" if os.name == "nt" else ""
    candidates = [
        REPO_ROOT / "target" / "release" / f"picgrep{ext}",
        REPO_ROOT / "target" / "debug" / f"picgrep{ext}",
    ]
    for c in candidates:
        if c.is_file():
            return c
    import shutil

    on_path = shutil.which("picgrep")
    if on_path:
        return Path(on_path)
    raise FileNotFoundError(
        "Could not find `picgrep` binary. Build with `cargo build --release -p picgrep-cli` or pass --picgrep <path>."
    )


def run_single_trial(
    client: OpenRouterClient,
    model_id: str,
    arm: str,
    task: AgenticTask,
    trial_idx: int,
    picgrep_exe: Path,
    skill_md_text: str,
    max_turns: int,
    traj_path: Path,
) -> dict[str, Any]:
    """Runs one complete isolated trial (single-turn or multi-turn) and writes a JSONL trajectory."""
    env = SandboxEnv(
        arm=arm,
        dataset_dir=task.dataset_dir,
        picgrep_exe=picgrep_exe,
        collision_setup=task.requires_collision_setup,
    )
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    traj_events: list[dict[str, Any]] = []

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": env.system_prompt(skill_md_text)},
    ]
    tools = env.tool_schemas()

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cached_tokens = 0
    total_image_tokens = 0
    total_cost_usd = 0.0
    llm_turns = 0
    turn1_wall_ms = 0.0
    turn2_wall_ms = 0.0
    error_msg: str | None = None

    t_start = time.perf_counter()
    try:
        for step_idx, user_prompt in enumerate(task.prompts):
            step_t0 = time.perf_counter()
            messages.append({"role": "user", "content": user_prompt})
            traj_events.append({"event": "user_prompt", "step": step_idx + 1, "content": user_prompt})
            submissions_before = len(env.submitted_answers)

            for _ in range(max_turns):
                llm_turns += 1
                res = client.chat_completion(model=model_id, messages=messages, tools=tools)

                total_prompt_tokens += res.usage.prompt_tokens
                total_completion_tokens += res.usage.completion_tokens
                total_cached_tokens += res.usage.cached_tokens
                total_image_tokens += res.usage.image_tokens
                total_cost_usd += res.usage.cost_usd

                assistant_msg = res.message
                messages.append(assistant_msg)
                traj_events.append(
                    {
                        "event": "assistant_turn",
                        "turn": llm_turns,
                        "step": step_idx + 1,
                        "finish_reason": res.finish_reason,
                        "usage": res.usage.__dict__,
                        "content": assistant_msg.get("content"),
                        "tool_calls": assistant_msg.get("tool_calls"),
                    }
                )

                tool_calls = assistant_msg.get("tool_calls") or []
                if not tool_calls:
                    # Model finished without calling submit_answer -> nudge once if not yet submitted
                    if len(env.submitted_answers) == submissions_before:
                        messages.append(
                            {
                                "role": "user",
                                "content": "Please call the `submit_answer` tool now with your verified matching filenames.",
                            }
                        )
                        continue
                    break

                pending_image_blocks: list[dict[str, Any]] = []
                for tc in tool_calls:
                    tc_id = tc.get("id", f"call_{llm_turns}")
                    fn = tc.get("function") or {}
                    fn_name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = {}

                    tool_out, img_blocks = env.execute_tool(fn_name, parsed_args)
                    if img_blocks:
                        pending_image_blocks.extend(img_blocks)

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": fn_name,
                            "content": json.dumps(tool_out),
                        }
                    )
                    traj_events.append(
                        {
                            "event": "tool_result",
                            "turn": llm_turns,
                            "tool": fn_name,
                            "args": parsed_args,
                            "output": tool_out,
                            "attached_images": len(img_blocks) // 2,
                        }
                    )

                if pending_image_blocks:
                    # Attach multimodal images in a standard `user` turn (universally supported on OpenRouter)
                    messages.append({"role": "user", "content": pending_image_blocks})

                if len(env.submitted_answers) > submissions_before:
                    break

            step_elapsed = round((time.perf_counter() - step_t0) * 1000.0, 1)
            if step_idx == 0:
                turn1_wall_ms = step_elapsed
            else:
                turn2_wall_ms = step_elapsed
    except Exception as e:
        error_msg = str(e)
        traj_events.append({"event": "error", "message": error_msg})
    finally:
        total_wall_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        env.cleanup()

    # Extract final (and optional Turn-1) submissions
    final_sub = env.submitted_answers[-1] if env.submitted_answers else {"files": [], "details": {}}
    turn1_files = (
        env.submitted_answers[0]["files"]
        if len(task.prompts) > 1 and len(env.submitted_answers) >= 1
        else None
    )
    recovered: bool | None = None
    if task.requires_collision_setup and arm == "picgrep_skill":
        recovered = env.stats.recovered_after_diag

    score = evaluate_submission(
        task=task,
        pred_files=final_sub.get("files", []),
        details=final_sub.get("details"),
        turn1_pred_files=turn1_files,
        recovered_from_error=recovered,
    )

    record = {
        "model": model_id,
        "arm": arm,
        "task_id": task.task_id,
        "trial": trial_idx,
        "error": error_msg,
        "score": score.to_dict(),
        "tokens": {
            "prompt": total_prompt_tokens,
            "completion": total_completion_tokens,
            "total": total_prompt_tokens + total_completion_tokens,
            "cached": total_cached_tokens,
            "image": total_image_tokens,
        },
        "cost_usd": round(total_cost_usd, 6),
        "wall_ms": total_wall_ms,
        "turn1_wall_ms": turn1_wall_ms,
        "turn2_wall_ms": turn2_wall_ms,
        "llm_turns": llm_turns,
        "tool_stats": {
            "shell_calls": env.stats.shell_calls,
            "picgrep_calls": env.stats.picgrep_calls,
            "image_read_calls": env.stats.image_read_calls,
            "images_sent_to_vlm": env.stats.images_sent_to_vlm,
            "saw_picgrep_diag": sorted(set(env.stats.saw_picgrep_diag)),
            "recovered_after_diag": env.stats.recovered_after_diag,
            "total_tool_ms": round(env.stats.total_tool_ms, 1),
        },
    }

    with traj_path.open("w", encoding="utf-8") as fh:
        for ev in traj_events:
            fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
        fh.write(json.dumps({"event": "trial_summary", "summary": record}, ensure_ascii=False) + "\n")

    return record


def render_markdown_report(
    run_id: str,
    model_infos: list[ModelPricing],
    records: list[dict[str, Any]],
) -> str:
    """Aggregates trial records into a clean, publication-ready Markdown benchmark report."""
    lines: list[str] = [
        f"# AgenticBench-V1 Report (`{run_id}`)",
        "",
        "## Models Evaluated (Live OpenRouter Pricing)",
        "",
        "| OpenRouter Model | Context | Input $/1M | Output $/1M |",
        "|------------------|---------|------------|-------------|",
    ]
    for m in model_infos:
        lines.append(
            f"| `{m.model_id}` | {m.context_length // 1000}K | ${m.prompt_per_m:.3f} | ${m.completion_per_m:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Aggregated Results (Mean across Trials)",
            "",
            "| Model | Arm | Task | F1 (Mean ± SD) | Pass% | Tokens | Images→VLM | Cost ($) | Wall (s) | Turns |",
            "|-------|-----|------|----------------|-------|--------|------------|----------|----------|-------|",
        ]
    )

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in records:
        key = (r["model"], r["arm"], r["task_id"])
        groups.setdefault(key, []).append(r)

    for (model, arm, tid), items in sorted(groups.items()):
        f1s = [x["score"]["f1"] for x in items]
        mean_f1 = statistics.mean(f1s)
        sd_f1 = statistics.stdev(f1s) if len(f1s) > 1 else 0.0
        pass_pct = 100.0 * sum(1 for x in items if x["score"]["passed"]) / len(items)
        mean_tok = int(statistics.mean([x["tokens"]["total"] for x in items]))
        mean_imgs = statistics.mean([x["tool_stats"]["images_sent_to_vlm"] for x in items])
        mean_cost = statistics.mean([x["cost_usd"] for x in items])
        mean_sec = statistics.mean([x["wall_ms"] / 1000.0 for x in items])
        mean_turns = statistics.mean([x["llm_turns"] for x in items])

        lines.append(
            f"| `{model}` | `{arm}` | **{tid}** | `{mean_f1:.3f} ± {sd_f1:.3f}` | {pass_pct:.0f}% | "
            f"{mean_tok:,} | {mean_imgs:.1f} | ${mean_cost:.4f} | {mean_sec:.1f}s | {mean_turns:.1f} |"
        )

    # Overall summary by (model, arm)
    lines.extend(
        [
            "",
            "## Overall Summary by Model & Arm",
            "",
            "| Model | Arm | Avg F1 | Total Tokens | Total Images→VLM | Total Cost ($) | Avg Wall (s) |",
            "|-------|-----|--------|--------------|------------------|----------------|--------------|",
        ]
    )
    ma_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        ma_groups.setdefault((r["model"], r["arm"]), []).append(r)
    for (model, arm), items in sorted(ma_groups.items()):
        avg_f1 = statistics.mean([x["score"]["f1"] for x in items])
        tot_tok = sum(x["tokens"]["total"] for x in items)
        tot_img = sum(x["tool_stats"]["images_sent_to_vlm"] for x in items)
        tot_cost = sum(x["cost_usd"] for x in items)
        avg_sec = statistics.mean([x["wall_ms"] / 1000.0 for x in items])
        lines.append(
            f"| `{model}` | `{arm}` | **{avg_f1:.3f}** | {tot_tok:,} | {tot_img} | **${tot_cost:.4f}** | {avg_sec:.1f}s |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="AgenticBench-V1: Benchmark Coding Agents WITH vs WITHOUT picgrep via OpenRouter."
    )
    parser.add_argument(
        "--preset",
        choices=sorted(MODEL_PRESETS.keys()),
        default="frontier-vs-budget",
        help="Curated OpenRouter model preset (overridden if --models is passed).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Comma-separated OpenRouter model slugs (e.g. anthropic/claude-sonnet-5.6,qwen/qwen4-35b-a3b).",
    )
    parser.add_argument(
        "--arms",
        type=str,
        default="vlm_direct,python_diy,picgrep_skill",
        help=f"Comma-separated arms from: {','.join(VALID_ARMS)}",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="A1,A2,A3,A4,A5,A6",
        help="Comma-separated task IDs (A1..A6).",
    )
    parser.add_argument("--trials", type=int, default=1, help="Trials per (model, arm, task). Use 3 for Mean ± SD.")
    parser.add_argument("--max-turns", type=int, default=20, help="Max LLM turns per step.")
    parser.add_argument("--budget-usd", type=float, default=5.0, help="Hard spend cap in USD.")
    parser.add_argument("--data-root", type=str, default="", help="Path to VisionGrep-Bench dataset root.")
    parser.add_argument("--picgrep", type=str, default="", help="Explicit path to picgrep binary.")
    parser.add_argument("--dry-run", action="store_true", help="Validate datasets, binary & OpenRouter models at $0 cost.")
    args = parser.parse_args()

    model_ids = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models.strip()
        else MODEL_PRESETS[args.preset]
    )
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in VALID_ARMS:
            parser.error(f"Invalid arm '{a}'. Valid arms: {', '.join(VALID_ARMS)}")
    task_ids = [t.strip().upper() for t in args.tasks.split(",") if t.strip()]

    data_root = discover_data_root(args.data_root or None)
    all_tasks = load_all_tasks(data_root)
    selected_tasks: list[AgenticTask] = []
    for tid in task_ids:
        if tid not in all_tasks:
            parser.error(f"Unknown task '{tid}'. Valid tasks: {', '.join(sorted(all_tasks.keys()))}")
        selected_tasks.append(all_tasks[tid])

    picgrep_exe = find_picgrep_binary(args.picgrep or None)
    skill_md_path = REPO_ROOT / "skills" / "picgrep" / "SKILL.md"
    skill_md_text = skill_md_path.read_text(encoding="utf-8")

    client = OpenRouterClient()
    print("Validating OpenRouter models against live /api/v1/models catalog...")
    model_infos = client.validate_models(model_ids)
    for info in model_infos:
        print(
            f"  [OK] {info.model_id:32s} | ctx={info.context_length // 1000:4d}K | "
            f"in=${info.prompt_per_m:6.3f}/M | out=${info.completion_per_m:6.3f}/M | image+tools=YES"
        )

    print(f"\nDatasets verified at: {data_root}")
    print(f"picgrep binary     : {picgrep_exe}")
    print(f"SKILL.md           : {skill_md_path} ({len(skill_md_text)} bytes)")
    print(f"Selected Arms      : {', '.join(arms)}")
    print("Selected Tasks     :")
    for t in selected_tasks:
        print(
            f"  - {t.task_id}: {t.title} | dir={t.dataset_dir.name} | "
            f"GT={len(t.gt_files)} | steps={len(t.prompts)}"
        )

    total_runs = len(model_ids) * len(arms) * len(selected_tasks) * args.trials
    print(f"\nTotal planned trials: {total_runs} (budget cap: ${args.budget_usd:.2f})")

    if args.dry_run:
        # Also instantiate one SandboxEnv per arm to verify isolation & tool schemas at $0 cost
        for arm in arms:
            env = SandboxEnv(
                arm=arm,
                dataset_dir=selected_tasks[0].dataset_dir,
                picgrep_exe=picgrep_exe,
                collision_setup=(arm == "picgrep_skill"),
            )
            schemas = env.tool_schemas()
            lf, _ = env.execute_tool("list_files", {})
            env.cleanup()
            print(
                f"  [DRY-RUN SANDBOX OK] arm={arm:14s} | tools={len(schemas)} | "
                f"list_files={lf.get('count')} imgs"
            )
        print("\nDRY_RUN_PASSED ($0.00 spent). Set OPENROUTER_API_KEY and drop --dry-run to execute live.")
        return 0

    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = SCRIPT_DIR / "results" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    spent_usd = 0.0
    stopped_budget = False

    for model_id in model_ids:
        for task in selected_tasks:
            for arm in arms:
                for trial in range(1, args.trials + 1):
                    if spent_usd >= args.budget_usd:
                        print(f"\n[BUDGET STOP] Reached ${spent_usd:.4f} >= ${args.budget_usd:.2f} cap.")
                        stopped_budget = True
                        break
                    safe_model = model_id.replace("/", "__").replace(":", "_")
                    traj_path = out_dir / "trajectories" / f"{safe_model}__{arm}__{task.task_id}__t{trial}.jsonl"
                    print(
                        f"\n>>> Running [{model_id}] arm={arm} task={task.task_id} trial={trial}/{args.trials} "
                        f"(spent=${spent_usd:.4f}/${args.budget_usd:.2f})"
                    )
                    rec = run_single_trial(
                        client=client,
                        model_id=model_id,
                        arm=arm,
                        task=task,
                        trial_idx=trial,
                        picgrep_exe=picgrep_exe,
                        skill_md_text=skill_md_text,
                        max_turns=args.max_turns,
                        traj_path=traj_path,
                    )
                    records.append(rec)
                    spent_usd += rec["cost_usd"]
                    sc = rec["score"]
                    ts = rec["tool_stats"]
                    print(
                        f"    F1={sc['f1']:.3f} (TP={sc['tp']}/{sc['gt_count']} FP={sc['fp']} Leaks={sc['forbidden_leaks']}) | "
                        f"Tokens={rec['tokens']['total']:,} | Imgs->VLM={ts['images_sent_to_vlm']} | "
                        f"Cost=${rec['cost_usd']:.4f} | Wall={rec['wall_ms']/1000.0:.1f}s | Turns={rec['llm_turns']}"
                    )
                if stopped_budget:
                    break
            if stopped_budget:
                break
        if stopped_budget:
            break

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "total_cost_usd": round(spent_usd, 6),
                "budget_stopped": stopped_budget,
                "records": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    report_md = render_markdown_report(run_id, model_infos, records)
    report_path = out_dir / "REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")

    print(f"\nSaved summary : {summary_path}")
    print(f"Saved report  : {report_path}")
    print(f"Total spend   : ${spent_usd:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
