#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pillow>=10.0.0",
# ]
# ///
"""Offline zero-cost self-tests for AgenticBench-V1 harness, sandboxes, and evaluators."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from tasks import discover_data_root, evaluate_submission, load_all_tasks  # noqa: E402
from tools import SandboxEnv  # noqa: E402


def main() -> int:
    root = discover_data_root()
    tasks = load_all_tasks(root)
    ext = ".exe" if sys.platform.startswith("win") else ""
    pg = REPO_ROOT / "target" / "release" / f"picgrep{ext}"
    assert pg.is_file(), f"Release binary missing: {pg}"

    # 1. Arm A (`vlm_direct`) must NOT allow `run_shell`
    env_a = SandboxEnv("vlm_direct", tasks["A1"].dataset_dir, picgrep_exe=pg)
    try:
        res_a, _ = env_a.execute_tool("run_shell", {"command": "echo hi"})
        assert "error" in res_a, f"Expected error in vlm_direct run_shell, got {res_a}"
    finally:
        env_a.cleanup()
    print("[PASS] Arm A (`vlm_direct`) blocks run_shell")

    # 2. Arm B (`python_diy`) must block `picgrep`
    env_b = SandboxEnv("python_diy", tasks["A1"].dataset_dir, picgrep_exe=pg)
    try:
        res_b, _ = env_b.execute_tool("run_shell", {"command": "picgrep --version"})
        assert res_b["exit_code"] == 127, f"Expected blocked picgrep in Arm B, got {res_b}"
    finally:
        env_b.cleanup()
    print("[PASS] Arm B (`python_diy`) blocks picgrep cleanly")

    # 3. Arm C (`picgrep_skill`) A6 collision setup must emit E104 on `bottle` and track recovery
    env_c = SandboxEnv("picgrep_skill", tasks["A6"].dataset_dir, picgrep_exe=pg, collision_setup=True)
    try:
        cmd_collide = f'picgrep -r -c bottle "{tasks["A6"].dataset_dir}"'
        res_e104, _ = env_c.execute_tool("run_shell", {"command": cmd_collide})
        combined = res_e104.get("stderr", "") + "\n" + res_e104.get("stdout", "")
        assert res_e104["exit_code"] == 2 and "E104" in combined, f"Expected E104, got {res_e104}"

        res_ok, _ = env_c.execute_tool("run_shell", {"command": "picgrep --version"})
        assert res_ok["exit_code"] == 0, f"Expected picgrep --version to succeed, got {res_ok}"
        assert env_c.stats.saw_picgrep_diag == ["E104"], f"Unexpected diags: {env_c.stats.saw_picgrep_diag}"
        assert env_c.stats.recovered_after_diag, "Expected recovered_after_diag == True"

        # 4. Pillow image encoding + VLM image counter
        sample_img = next(p.name for p in sorted(tasks["A6"].dataset_dir.iterdir()) if p.is_file())
        ri_res, ri_imgs = env_c.execute_tool("read_images", {"paths": [sample_img], "max_dim": 384})
        assert ri_res["loaded"] == [sample_img]
        assert len(ri_imgs) == 2 and ri_imgs[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        assert env_c.stats.images_sent_to_vlm == 1
    finally:
        env_c.cleanup()
    print("[PASS] Arm C (`picgrep_skill`) E104 collision, recovery tracking, and Pillow base64 verified")

    # 5. Evaluator check on A4 (files + exact INV- code + description) and A5 (top-K + forbidden person leak)
    t4 = tasks["A4"]
    sc4 = evaluate_submission(
        t4,
        list(t4.gt_files),
        {k: {"code": v, "description": "person standing next to invoice banner"} for k, v in t4.gt_codes.items()},
    )
    assert sc4.f1 == 1.0 and sc4.code_exact_acc == 1.0 and sc4.description_coverage == 1.0 and sc4.passed

    t5 = tasks["A5"]
    sc5_clean = evaluate_submission(t5, sorted(t5.gt_files))
    assert sc5_clean.precision == 1.0 and sc5_clean.forbidden_leaks == 0 and sc5_clean.passed

    leak_sample = next(iter(t5.forbidden_files))
    sc5_leak = evaluate_submission(t5, sorted(t5.gt_files)[:8] + [leak_sample])
    assert sc5_leak.forbidden_leaks == 1 and not sc5_leak.passed
    print("[PASS] Evaluators for A4 (codes+descriptions) and A5 (forbidden person leaks) verified")

    print("\nALL_AGENTIC_HARNESS_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
