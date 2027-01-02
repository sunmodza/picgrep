#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Real-World Coding Agent Benchmark powered by UNMODIFIED Pi Coding Agent (`@mariozechner/pi-coding-agent`).

Runs the EXACT same real production coding agent (`pi --mode json --provider openrouter`) with ZERO
custom tool loop or modified system prompt across 3 strictly isolated arms:

  - Arm 1 (`pi_baseline`): Unmodified Pi (`--no-skills`), neither `rclip` nor `picgrep` on PATH
  - Arm 2 (`pi_rclip`):    Unmodified Pi + OFFICIAL `rclip` Skill (`yurijmikhalevich/rclip`) + `rclip v5.1.6`
  - Arm 3 (`pi_picgrep`):  Unmodified Pi + OFFICIAL `picgrep` Skill (`skills/picgrep/SKILL.md`) + `picgrep v0.3.7`

Usage:
  # 1. Zero-cost dry run (checks Pi binary, skills, rclip, picgrep, blind datasets)
  uv run benchmarks/agentic/run_pi_bench.py --dry-run

  # 2. Fast 3-arm smoke run on claude-haiku-4.5 (A1, A2, A4, A7)
  uv run benchmarks/agentic/run_pi_bench.py --models anthropic/claude-haiku-4.5 --tasks A1,A2,A4,A7 --budget-usd 2.00

  # 3. Full multi-model benchmark across Anthropic, Google, OpenAI, and Qwen
  uv run benchmarks/agentic/run_pi_bench.py --preset matrix --tasks A1,A2,A3,A4,A5,A7 --trials 1 --budget-usd 8.00
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from openrouter_client import ModelPricing, OpenRouterClient, _load_key_from_dotenv  # noqa: E402
from tasks import AgenticTask, discover_data_root, evaluate_submission, load_all_tasks  # noqa: E402

RCLIP_SKILL_URL = "https://raw.githubusercontent.com/yurijmikhalevich/rclip/main/skills/rclip/SKILL.md"

PI_ARMS = ("pi_baseline", "pi_rclip", "pi_picgrep")

# Latest 2026 OpenRouter vision+tool models (registered dynamically into Pi's models.json with live pricing!)
PI_MODEL_PRESETS: dict[str, list[str]] = {
    # Ultra-cheap 2026 lineup (~$0.08-$0.20 per model for 15 trials!)
    "ultra-cheap": [
        "qwen/qwen4-35b-a3b",
        "anthropic/claude-haiku-5.5",
        "openai/gpt-6-luna",
    ],
    "qwen4": [
        "qwen/qwen4-35b-a3b",
    ],
    "smoke": [
        "qwen/qwen4-35b-a3b",
    ],
    "frontier-vs-budget": [
        "anthropic/claude-sonnet-5.6",
        "anthropic/claude-haiku-5.5",
        "qwen/qwen4-35b-a3b",
        "openai/gpt-6-luna",
    ],
}


def find_pi_command() -> list[str]:
    """Returns direct `[node, dist/cli.js]` command (avoids Windows `.cmd` newline truncation!)."""
    cli_js = SCRIPT_DIR / "pi-runtime" / "node_modules" / "@mariozechner" / "pi-coding-agent" / "dist" / "cli.js"
    node_exe = shutil.which("node")
    if cli_js.is_file() and node_exe:
        return [node_exe, str(cli_js)]
    on_path = shutil.which("pi")
    if on_path:
        return [on_path]
    raise FileNotFoundError(
        "Pi Coding Agent not found. Install in benchmarks/agentic/pi-runtime via "
        "`npm install @mariozechner/pi-coding-agent`."
    )


def find_picgrep_binary(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"picgrep binary not found: {p}")
    ext = ".exe" if os.name == "nt" else ""
    for cand in (
        REPO_ROOT / "target" / "release" / f"picgrep{ext}",
        REPO_ROOT / "target" / "debug" / f"picgrep{ext}",
    ):
        if cand.is_file():
            return cand
    on_path = shutil.which("picgrep")
    if on_path:
        return Path(on_path)
    raise FileNotFoundError("picgrep binary not found.")


def find_rclip_binary(data_root: Path, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"rclip binary not found: {p}")
    ext = ".exe" if os.name == "nt" else ""
    candidates = [
        data_root / "competitors" / "rclip" / "rclip-x86_64-pc-windows-msvc" / f"rclip{ext}",
        data_root / "competitors" / "rclip" / f"rclip{ext}",
    ]
    for c in candidates:
        if c.is_file():
            return c
    on_path = shutil.which("rclip")
    if on_path:
        return Path(on_path)
    raise FileNotFoundError("rclip binary not found. Pass --rclip <path> or install rclip.")


def prepare_isolated_picgrep_home(workdir: Path, collision_setup: bool) -> Path:
    """Isolated per-trial PICGREP_HOME with empty SQLite cache, reusing downloaded weights."""
    home = workdir / "picgrep_home"
    home.mkdir(parents=True, exist_ok=True)
    src_home = Path(os.environ.get("PICGREP_HOME", str(Path.home() / ".picgrep")))
    for sub in ("weights", "runtime", "packages", "registry"):
        s = src_home / sub
        d = home / sub
        if s.is_dir():
            try:
                os.symlink(s, d, target_is_directory=True)
            except OSError:
                shutil.copytree(s, d)
    if (src_home / "config.toml").is_file():
        shutil.copy2(src_home / "config.toml", home / "config.toml")

    if collision_setup:
        pkg_dst = home / "packages"
        if pkg_dst.is_symlink():
            pkg_dst.unlink()
            if (src_home / "packages").is_dir():
                shutil.copytree(src_home / "packages", pkg_dst)
        wh_dir = pkg_dst / "warehouse" / "audit"
        wh_dir.mkdir(parents=True, exist_ok=True)
        yolo_manifest = pkg_dst / "yolo" / "coco" / "manifest.yaml"
        weights_block = "weights: []"
        if yolo_manifest.is_file():
            ym_text = yolo_manifest.read_text(encoding="utf-8")
            idx = ym_text.find("weights:")
            if idx != -1:
                weights_block = ym_text[idx:].strip()
        (wh_dir / "manifest.yaml").write_text(
            "\n".join(
                [
                    "id: warehouse/audit",
                    "version: 1.0.0",
                    "license: MIT",
                    "commercial_use: true",
                    "description: Custom warehouse bottle/pallet detector (collision fixture).",
                    "role: detector",
                    "cost: medium",
                    "runner: onnx-yolo",
                    "default_conf: 0.35",
                    "input_size: [640, 640]",
                    "classes:",
                    "  - bottle",
                    "  - pallet",
                    "  - box",
                    "aliases: {}",
                    weights_block,
                ]
            )
            + "\n",
            encoding="utf-8",
        )
    return home


def clear_rclip_db_preserve_model() -> None:
    """Deletes rclip's SQLite index DB so every trial starts cold, while preserving downloaded CLIP weights."""
    dirs = []
    if os.environ.get("APPDATA"):
        dirs.append(Path(os.environ["APPDATA"]) / "rclip")
    if os.environ.get("LOCALAPPDATA"):
        dirs.append(Path(os.environ["LOCALAPPDATA"]) / "rclip")
    dirs.append(Path.home() / ".local" / "share" / "rclip")
    for d in dirs:
        if d.is_dir():
            for f in d.glob("*.sqlite*"):
                try:
                    f.unlink()
                except OSError:
                    pass


def find_git_bash() -> str | None:
    """Finds Git Bash on Windows so Pi does not accidentally invoke WSL C:\\Windows\\System32\\bash.exe."""
    if os.name != "nt":
        return None
    candidates = [
        Path.home() / "AppData" / "Local" / "hermes" / "git" / "bin" / "bash.exe",
        Path("C:/Program Files/Git/bin/bash.exe"),
        Path("C:/Program Files/Git/usr/bin/bash.exe"),
        Path("C:/Program Files (x86)/Git/bin/bash.exe"),
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    for seg in os.environ.get("PATH", "").split(os.pathsep):
        cand = Path(seg) / "bash.exe"
        if cand.is_file() and "system32" not in str(cand).lower() and "windowsapps" not in str(cand).lower():
            return str(cand)
    return None


def stage_images_dir(src_dir: Path, dst_dir: Path) -> None:
    """Stages dataset images into `./images` inside Pi's cwd via zero-overhead hardlinks."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in src_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"):
            continue
        dst = dst_dir / p.name
        try:
            os.link(p, dst)
        except OSError:
            shutil.copy2(p, dst)


def build_pi_prompt(task: AgenticTask, step_idx: int, rel_images_dir: str, rel_answer_file: str) -> str:
    """Converts a task's natural-language prompt into a clean real-agent prompt (identical across all 3 arms)."""
    raw = task.prompts[step_idx]
    # Remove any mention of custom `submit_answer` tool so Pi uses its own native `write` tool cleanly
    cleaned = re.sub(
        r"Call submit_answer with[^.]*\.",
        "",
        raw,
        flags=re.IGNORECASE,
    ).strip()

    if task.requires_descriptions:
        schema_hint = (
            f'Write your final verified answer as valid JSON to `{rel_answer_file}` with exact format:\n'
            '```json\n'
            '{\n'
            '  "files": ["photo_0001.jpg", "..."],\n'
            '  "details": {\n'
            '    "photo_0001.jpg": {"code": "INV-202600", "description": "brief 3-12 word scene description"}\n'
            '  }\n'
            '}\n'
            '```'
        )
    else:
        schema_hint = (
            f'Write your final verified answer as valid JSON to `{rel_answer_file}` with exact format:\n'
            '```json\n'
            '{"files": ["filename1.jpg", "filename2.jpg"]}\n'
            '```'
        )

    return (
        f"Target image directory: `{rel_images_dir}` (inside the current working directory)\n"
        f"Task: {cleaned}\n\n"
        f"{schema_hint}\n"
        "Use only exact basenames (e.g., `screen_0001.png`, not full directory paths) in `files`. "
        "Do not guess or fabricate filenames you did not verify. Once the JSON file is written, reply briefly with DONE."
    )


def parse_pi_jsonl_metrics(raw_stdout: str) -> dict[str, Any]:
    """Parses Pi `--mode json` JSONL event stream for exact turns, tokens, cost, tool calls, and final text."""
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    cache_write_tokens = 0
    total_tokens = 0
    cost_usd = 0.0
    turns = 0
    tool_calls: dict[str, int] = {}
    bash_commands: list[str] = []
    images_read_via_read_tool = 0
    picgrep_calls = 0
    rclip_calls = 0
    saw_diags: list[str] = []
    recovered_after_diag = False
    final_assistant_text = ""

    for line in raw_stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue

        etype = ev.get("type")
        if etype == "turn_end":
            turns += 1
            msg = ev.get("message") or {}
            u = msg.get("usage") or {}
            input_tokens += int(u.get("input") or 0)
            output_tokens += int(u.get("output") or 0)
            cache_read_tokens += int(u.get("cacheRead") or 0)
            cache_write_tokens += int(u.get("cacheWrite") or 0)
            total_tokens += int(u.get("totalTokens") or 0)
            c = u.get("cost") or {}
            cost_usd += float(c.get("total") or 0.0)

            for part in msg.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "text":
                    final_assistant_text = str(part.get("text") or "")
                elif isinstance(part, dict) and part.get("type") == "toolCall":
                    tname = str(part.get("name") or "")
                    tool_calls[tname] = tool_calls.get(tname, 0) + 1
                    targs = part.get("arguments") or {}
                    if tname == "bash":
                        cmd = str(targs.get("command") or "")
                        bash_commands.append(cmd)
                        if re.search(r"\bpicgrep(\.exe)?\b", cmd, re.IGNORECASE):
                            picgrep_calls += 1
                        if re.search(r"\brclip(\.exe)?\b", cmd, re.IGNORECASE):
                            rclip_calls += 1
                    elif tname == "read":
                        p = str(targs.get("path") or "").lower()
                        if p.endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")):
                            images_read_via_read_tool += 1

        elif etype == "tool_execution_end":
            tname = str(ev.get("toolName") or "")
            res = ev.get("result") or {}
            is_err = bool(ev.get("isError"))
            if tname == "bash":
                text_out = ""
                for part in res.get("content") or []:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text_out += str(part.get("text") or "") + "\n"
                codes = re.findall(r"\bE(?:00[1-9]|10[1-9])\b", text_out)
                if codes:
                    saw_diags.extend(codes)
                elif not is_err and saw_diags:
                    recovered_after_diag = True

    return {
        "turns": turns,
        "tokens": {
            "input": input_tokens,
            "output": output_tokens,
            "cache_read": cache_read_tokens,
            "cache_write": cache_write_tokens,
            "total": total_tokens,
        },
        "cost_usd": round(cost_usd, 6),
        "tool_calls": tool_calls,
        "images_read": images_read_via_read_tool,
        "picgrep_calls": picgrep_calls,
        "rclip_calls": rclip_calls,
        "bash_count": len(bash_commands),
        "saw_diags": sorted(set(saw_diags)),
        "recovered_after_diag": recovered_after_diag,
        "final_assistant_text": final_assistant_text,
    }


def load_answer_json(answer_path: Path, fallback_text: str) -> tuple[list[str], dict[str, Any]]:
    """Loads submitted JSON from `answer.json`, falling back to fenced JSON in Pi's final reply."""
    candidates: list[str] = []
    if answer_path.is_file():
        try:
            candidates.append(answer_path.read_text(encoding="utf-8"))
        except OSError:
            pass
    if fallback_text:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", fallback_text, re.DOTALL)
        if m:
            candidates.append(m.group(1))
        m2 = re.search(r"(\{.*\"files\".*\})", fallback_text, re.DOTALL)
        if m2:
            candidates.append(m2.group(1))

    for raw in candidates:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                files = obj.get("files") if isinstance(obj.get("files"), list) else []
                details = obj.get("details") if isinstance(obj.get("details"), dict) else {}
                return files, details
        except json.JSONDecodeError:
            continue
    return [], {}


def write_pi_models_json(pi_agent_dir: Path, pricing: ModelPricing) -> str:
    """Registers any live OpenRouter model directly in Pi's `models.json` with exact live pricing."""
    provider_name = "openrouter-live"
    cfg = {
        "providers": {
            provider_name: {
                "baseUrl": "https://openrouter.ai/api/v1",
                "api": "openai-completions",
                "apiKey": "OPENROUTER_API_KEY",
                "headers": {
                    "HTTP-Referer": "https://github.com/sunmodza/picgrep",
                    "X-Title": "picgrep-PiBench",
                },
                "compat": {
                    "supportsDeveloperRole": False,
                },
                "models": [
                    {
                        "id": pricing.model_id,
                        "name": pricing.name,
                        "reasoning": True,
                        "input": ["text", "image"],
                        "contextWindow": pricing.context_length or 262144,
                        "maxTokens": 32768,
                        "cost": {
                            "input": pricing.prompt_per_m,
                            "output": pricing.completion_per_m,
                            "cacheRead": 0,
                            "cacheWrite": 0,
                        },
                    }
                ],
            }
        }
    }
    (pi_agent_dir / "models.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return provider_name


def run_process_tree(cmd: list[str], timeout_sec: int, **popen_args: Any) -> subprocess.CompletedProcess[str]:
    """Like `subprocess.run`, but also ends every process that the command started.

    Commands such as `find /` otherwise keep running after the agent and slow down the next trials.
    """
    job = kernel32 = None
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        job = kernel32.CreateJobObjectW(None, None)
    else:
        popen_args["start_new_session"] = True

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        **popen_args,
    )
    if job and not kernel32.AssignProcessToJobObject(job, int(proc._handle)):
        proc.kill()
        raise OSError("Could not put the agent into a job object")

    def end_tree() -> None:
        if job:
            kernel32.TerminateJobObject(job, 1)
        else:
            import signal

            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    try:
        out, err = proc.communicate(timeout=timeout_sec)
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    except subprocess.TimeoutExpired:
        end_tree()
        out, err = proc.communicate()
        raise subprocess.TimeoutExpired(cmd, timeout_sec, output=out, stderr=err) from None
    finally:
        end_tree()
        if job:
            kernel32.CloseHandle(job)


def run_pi_trial(
    pi_cmd: list[str],
    model_pricing: ModelPricing,
    arm: str,
    task: AgenticTask,
    trial_idx: int,
    picgrep_exe: Path,
    rclip_exe: Path,
    picgrep_skill_path: Path,
    rclip_skill_path: Path,
    api_key: str,
    thinking: str,
    timeout_sec: int,
    traj_path: Path,
) -> dict[str, Any]:
    """Runs one isolated trial of unmodified Pi Coding Agent across 1 or 2 steps."""
    model_id = model_pricing.model_id
    workdir = Path(tempfile.mkdtemp(prefix=f"pibench_{arm}_"))
    pi_agent_dir = workdir / "pi_agent_dir"
    pi_agent_dir.mkdir(parents=True, exist_ok=True)
    provider_name = write_pi_models_json(pi_agent_dir, model_pricing)
    git_bash = find_git_bash()
    if git_bash:
        (pi_agent_dir / "settings.json").write_text(
            json.dumps({"shellPath": git_bash}, indent=2),
            encoding="utf-8",
        )
    stage_images_dir(task.dataset_dir, workdir / "images")
    session_file = workdir / "session.jsonl"
    traj_path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.pop("PICGREP_HOME", None)  # Only the picgrep arm may know about picgrep.
    env["OPENROUTER_API_KEY"] = api_key
    env["PI_CODING_AGENT_DIR"] = str(pi_agent_dir)
    env["PI_OFFLINE"] = "1"
    env["PI_TELEMETRY"] = "0"

    # Strictly isolate PATH so each arm sees identical standard dev tools (Git Bash + python3/pip/pillow)
    # while seeing ONLY its designated vision CLI tool (and stripping broken WindowsApps python3 stub).
    raw_path_parts = env.get("PATH", "").split(os.pathsep)
    clean_parts = [
        p
        for p in raw_path_parts
        if "picgrep" not in p.lower()
        and "rclip" not in p.lower()
        and "windowsapps" not in p.lower()
    ]
    agent_venv_bin = SCRIPT_DIR / "agent-venv" / ("Scripts" if os.name == "nt" else "bin")
    if agent_venv_bin.is_dir():
        clean_parts.insert(0, str(agent_venv_bin))
    # Packages that an agent installs stay in its own trial, so that no later trial finds them.
    trial_site = workdir.with_name(workdir.name + "_site")
    env["PIP_TARGET"] = env["PYTHONPATH"] = str(trial_site)
    if git_bash:
        gb_bin = str(Path(git_bash).parent)
        gb_usr_bin = str(Path(git_bash).parent.parent / "usr" / "bin")
        clean_parts = [gb_bin, gb_usr_bin] + clean_parts
    if arm == "pi_picgrep":
        clean_parts.insert(0, str(picgrep_exe.parent))
        pg_home = prepare_isolated_picgrep_home(workdir, collision_setup=task.requires_collision_setup)
        env["PICGREP_HOME"] = str(pg_home)
        env["PICGREP_NO_AUTO_INSTALL"] = "1"
    elif arm == "pi_rclip":
        clean_parts.insert(0, str(rclip_exe.parent))
        clear_rclip_db_preserve_model()
    env["PATH"] = os.pathsep.join(clean_parts)

    skill_args: list[str] = ["--no-skills"]
    if arm == "pi_rclip":
        skill_args.extend(["--skill", str(rclip_skill_path)])
    elif arm == "pi_picgrep":
        skill_args.extend(["--skill", str(picgrep_skill_path)])

    combined_stdout_chunks: list[str] = []
    step_wall_ms: list[float] = []
    turn1_files: list[str] | None = None
    final_files: list[str] = []
    final_details: dict[str, Any] = {}
    error_msg: str | None = None

    t0_all = time.perf_counter()
    try:
        for step_idx in range(len(task.prompts)):
            rel_answer = f"./answer_step{step_idx + 1}.json"
            answer_path = workdir / f"answer_step{step_idx + 1}.json"
            prompt_text = build_pi_prompt(task, step_idx, "./images", rel_answer)

            cmd = [
                *pi_cmd,
                "--mode",
                "json",
                "--no-extensions",
                "--no-context-files",
                "--no-prompt-templates",
                "--no-themes",
                "--offline",
                "--provider",
                provider_name,
                "--model",
                model_id,
                *(["--thinking", thinking] if thinking and thinking != "default" else []),
                *skill_args,
            ]
            if len(task.prompts) > 1:
                cmd.extend(["--session", str(session_file)])
                if step_idx > 0:
                    cmd.append("--continue")
            else:
                cmd.append("--no-session")

            cmd.extend(["-p", prompt_text])

            t0_step = time.perf_counter()
            proc = run_process_tree(cmd, timeout_sec, cwd=str(workdir), env=env)
            step_wall_ms.append(round((time.perf_counter() - t0_step) * 1000.0, 1))
            combined_stdout_chunks.append(proc.stdout or "")

            if proc.returncode != 0 and not (proc.stdout or "").strip():
                error_msg = f"Pi exited with {proc.returncode}: {(proc.stderr or '')[:400]}"
                break

            step_parsed = parse_pi_jsonl_metrics(proc.stdout or "")
            f_list, det_map = load_answer_json(answer_path, step_parsed["final_assistant_text"])
            if step_idx == 0 and len(task.prompts) > 1:
                turn1_files = f_list
            final_files = f_list
            final_details = det_map
    except subprocess.TimeoutExpired as te:
        error_msg = f"Pi timed out after {timeout_sec}s"
        # An answer that was written before the timeout counts.
        final_files, final_details = load_answer_json(answer_path, "")
        if te.stdout:
            partial = te.stdout.decode("utf-8", errors="replace") if isinstance(te.stdout, bytes) else str(te.stdout)
            combined_stdout_chunks.append(partial)
    except Exception as e:
        error_msg = str(e)
    finally:
        total_wall_ms = round((time.perf_counter() - t0_all) * 1000.0, 1)
        shutil.rmtree(workdir, ignore_errors=True)
        shutil.rmtree(trial_site, ignore_errors=True)

    full_jsonl = "\n".join(combined_stdout_chunks)
    traj_path.write_text(full_jsonl, encoding="utf-8")

    metrics = parse_pi_jsonl_metrics(full_jsonl)
    recovered: bool | None = (
        metrics["recovered_after_diag"] if (task.requires_collision_setup and arm == "pi_picgrep") else None
    )
    score = evaluate_submission(
        task=task,
        pred_files=final_files,
        details=final_details,
        turn1_pred_files=turn1_files,
        recovered_from_error=recovered,
    )

    return {
        "runner": "pi-coding-agent",
        "model": model_id,
        "arm": arm,
        "task_id": task.task_id,
        "trial": trial_idx,
        "error": error_msg,
        "score": score.to_dict(),
        "tokens": metrics["tokens"],
        "cost_usd": metrics["cost_usd"],
        "wall_ms": total_wall_ms,
        "step_wall_ms": step_wall_ms,
        "turns": metrics["turns"],
        "tool_stats": {
            "tool_calls": metrics["tool_calls"],
            "images_read": metrics["images_read"],
            "picgrep_calls": metrics["picgrep_calls"],
            "rclip_calls": metrics["rclip_calls"],
            "bash_count": metrics["bash_count"],
            "saw_diags": metrics["saw_diags"],
            "recovered_after_diag": metrics["recovered_after_diag"],
        },
    }


def render_pi_report(run_id: str, records: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        f"# Pi Coding Agent Real-World Benchmark (`{run_id}`)",
        "",
        "Executed on **unmodified `@mariozechner/pi-coding-agent` (`pi --mode json --provider openrouter`)** "
        "over blind, shuffled ground-truth datasets (zero filename leakage, zero custom agent loop).",
        "",
        "- **Arm 1 · `pi_baseline`**: Vanilla Pi (`--no-skills`, no `rclip`, no `picgrep`)",
        "- **Arm 2 · `pi_rclip`**: Pi + official `yurijmikhalevich/rclip` `SKILL.md` + `rclip v5.1.6`",
        "- **Arm 3 · `pi_picgrep`**: Pi + official `picgrep` `SKILL.md` + `picgrep v0.3.7`",
        "",
        "## Per-Task Breakdown",
        "",
        "| Model | Task | Arm | F1 | Pass | Tokens | Imgs (`read`) | Tool Calls (picgrep/rclip/bash) | Cost ($) | Wall (s) | Turns |",
        "|-------|------|-----|----|------|--------|---------------|---------------------------------|----------|----------|-------|",
    ]

    for r in sorted(records, key=lambda x: (x["model"], x["task_id"], x["arm"], x["trial"])):
        sc = r["score"]
        ts = r["tool_stats"]
        pass_lbl = "PASS" if sc["passed"] else "FAIL"
        tc_str = f"{ts['picgrep_calls']} / {ts['rclip_calls']} / {ts['bash_count']}"
        lines.append(
            f"| `{r['model']}` | **{r['task_id']}** | `{r['arm']}` | `{sc['f1']:.3f}` | {pass_lbl} | "
            f"{r['tokens']['total']:,} | {ts['images_read']} | {tc_str} | "
            f"${r['cost_usd']:.4f} | {r['wall_ms']/1000.0:.1f}s | {r['turns']} |"
        )

    lines.extend(
        [
            "",
            "## Overall Summary by Model & Arm",
            "",
            "| Model | Arm | Avg F1 | Pass Rate | Total Tokens | Total Imgs (`read`) | Total Cost ($) | Avg Wall (s) | Avg Turns |",
            "|-------|-----|--------|-----------|--------------|---------------------|----------------|--------------|-----------|",
        ]
    )
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault((r["model"], r["arm"]), []).append(r)

    for (model, arm), items in sorted(groups.items()):
        avg_f1 = statistics.mean([x["score"]["f1"] for x in items])
        pass_rate = 100.0 * sum(1 for x in items if x["score"]["passed"]) / len(items)
        tot_tok = sum(x["tokens"]["total"] for x in items)
        tot_img = sum(x["tool_stats"]["images_read"] for x in items)
        tot_cost = sum(x["cost_usd"] for x in items)
        avg_sec = statistics.mean([x["wall_ms"] / 1000.0 for x in items])
        avg_turns = statistics.mean([x["turns"] for x in items])
        lines.append(
            f"| `{model}` | `{arm}` | **{avg_f1:.3f}** | {pass_rate:.0f}% | {tot_tok:,} | {tot_img} | "
            f"**${tot_cost:.4f}** | {avg_sec:.1f}s | {avg_turns:.1f} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark real unmodified Pi Coding Agent across Baseline vs rclip Skill vs picgrep Skill."
    )
    parser.add_argument("--preset", choices=sorted(PI_MODEL_PRESETS.keys()), default="smoke")
    parser.add_argument("--models", type=str, default="", help="Comma-separated Pi OpenRouter model IDs.")
    parser.add_argument(
        "--arms",
        type=str,
        default="pi_baseline,pi_rclip,pi_picgrep",
        help=f"Comma-separated arms from: {','.join(PI_ARMS)}",
    )
    parser.add_argument("--tasks", type=str, default="A1,A2,A4,A5,A7", help="Comma-separated tasks (A1..A7).")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument(
        "--thinking",
        type=str,
        default="default",
        choices=["default", "off", "minimal", "low", "medium", "high"],
        help="Pi thinking level (`default` omits --thinking so Pi uses its unmodified native default).",
    )
    parser.add_argument("--timeout-sec", type=int, default=300, help="Per-step Pi execution timeout in seconds.")
    parser.add_argument("--budget-usd", type=float, default=3.0)
    parser.add_argument("--data-root", type=str, default="")
    parser.add_argument("--picgrep", type=str, default="")
    parser.add_argument("--rclip", type=str, default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    model_ids = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models.strip()
        else PI_MODEL_PRESETS[args.preset]
    )
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in PI_ARMS:
            parser.error(f"Invalid arm '{a}'. Valid arms: {', '.join(PI_ARMS)}")
    task_ids = [t.strip().upper() for t in args.tasks.split(",") if t.strip()]

    data_root = discover_data_root(args.data_root or None)
    all_tasks = load_all_tasks(data_root)
    selected_tasks = []
    for tid in task_ids:
        if tid not in all_tasks:
            parser.error(f"Unknown task '{tid}'. Valid: {', '.join(sorted(all_tasks.keys()))}")
        selected_tasks.append(all_tasks[tid])

    pi_cmd = find_pi_command()
    picgrep_exe = find_picgrep_binary(args.picgrep or None)
    rclip_exe = find_rclip_binary(data_root, args.rclip or None)
    picgrep_skill = REPO_ROOT / "skills" / "picgrep" / "SKILL.md"
    rclip_skill = SCRIPT_DIR / "third_party_skills" / "rclip" / "SKILL.md"

    if not picgrep_skill.is_file():
        raise FileNotFoundError(f"Required SKILL.md missing: {picgrep_skill}")
    if not rclip_skill.is_file():
        raise FileNotFoundError(
            f"Required SKILL.md missing: {rclip_skill}\n"
            "It belongs to rclip and is not part of this repository. Download it from\n"
            f"{RCLIP_SKILL_URL}"
        )

    client = OpenRouterClient()
    model_infos = client.validate_models(model_ids)
    pricing_by_id = {m.model_id: m for m in model_infos}

    print(f"Pi command      : {' '.join(pi_cmd)}", flush=True)
    print(f"picgrep binary  : {picgrep_exe}", flush=True)
    print(f"rclip binary    : {rclip_exe}", flush=True)
    print(f"picgrep SKILL   : {picgrep_skill} ({picgrep_skill.stat().st_size} B)", flush=True)
    print(f"rclip SKILL     : {rclip_skill} ({rclip_skill.stat().st_size} B)", flush=True)
    print("Models (live OpenRouter pricing):", flush=True)
    for m in model_infos:
        print(f"  - {m.model_id:30s} | ctx={m.context_length // 1000:4d}K | in=${m.prompt_per_m:.3f}/M | out=${m.completion_per_m:.3f}/M", flush=True)
    print(f"Arms            : {', '.join(arms)}", flush=True)
    print(f"Tasks           : {', '.join(task_ids)} (thinking={args.thinking})", flush=True)
    for t in selected_tasks:
        print(f"  - {t.task_id}: {t.title} | dir={t.dataset_dir.name} | GT={len(t.gt_files)}", flush=True)

    if args.dry_run:
        print("\nPI_BENCH_DRY_RUN_PASSED ($0.00 spent).", flush=True)
        return 0

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip() or _load_key_from_dotenv()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not found in environment or .env")

    run_id = "pi_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S")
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
                        print(f"\n[BUDGET STOP] ${spent_usd:.4f} >= ${args.budget_usd:.2f}", flush=True)
                        stopped_budget = True
                        break
                    safe_m = model_id.replace("/", "__").replace(":", "_")
                    traj_path = out_dir / "trajectories" / f"{safe_m}__{arm}__{task.task_id}__t{trial}.jsonl"
                    print(
                        f"\n>>> [Pi] model={model_id} arm={arm} task={task.task_id} trial={trial}/{args.trials} "
                        f"(spent=${spent_usd:.4f}/${args.budget_usd:.2f})",
                        flush=True,
                    )
                    rec = run_pi_trial(
                        pi_cmd=pi_cmd,
                        model_pricing=pricing_by_id[model_id],
                        arm=arm,
                        task=task,
                        trial_idx=trial,
                        picgrep_exe=picgrep_exe,
                        rclip_exe=rclip_exe,
                        picgrep_skill_path=picgrep_skill,
                        rclip_skill_path=rclip_skill,
                        api_key=api_key,
                        thinking=args.thinking,
                        timeout_sec=args.timeout_sec,
                        traj_path=traj_path,
                    )
                    records.append(rec)
                    spent_usd += rec["cost_usd"]
                    # Save incrementally after every trial so partial results are always preserved
                    (out_dir / "summary.json").write_text(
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
                    (out_dir / "REPORT.md").write_text(render_pi_report(run_id, records), encoding="utf-8")
                    sc = rec["score"]
                    ts = rec["tool_stats"]
                    err_s = f" ERR={rec['error'][:80]}" if rec["error"] else ""
                    print(
                        f"    F1={sc['f1']:.3f} (TP={sc['tp']}/{sc['gt_count']} FP={sc['fp']} Leaks={sc['forbidden_leaks']}) | "
                        f"Tok={rec['tokens']['total']:,} | ReadImgs={ts['images_read']} | "
                        f"Calls(pg={ts['picgrep_calls']},rc={ts['rclip_calls']},sh={ts['bash_count']}) | "
                        f"Cost=${rec['cost_usd']:.4f} | Wall={rec['wall_ms']/1000.0:.1f}s | Turns={rec['turns']}{err_s}",
                        flush=True,
                    )
                if stopped_budget:
                    break
            if stopped_budget:
                break
        if stopped_budget:
            break

    (out_dir / "summary.json").write_text(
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
    report_md = render_pi_report(run_id, records)
    (out_dir / "REPORT.md").write_text(report_md, encoding="utf-8")
    print(f"\nSaved summary : {out_dir / 'summary.json'}", flush=True)
    print(f"Saved report  : {out_dir / 'REPORT.md'}", flush=True)
    print(f"Total spend   : ${spent_usd:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
