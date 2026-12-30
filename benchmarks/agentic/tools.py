"""Sandboxed tool environment for the 3 fair AgenticBench-V1 arms:

- Arm A (`vlm_direct`):    `list_files`, `read_images`, `submit_answer` (no shell, no picgrep)
- Arm B (`python_diy`):    `list_files`, `read_images`, `run_shell` (Python/uv/OS tools; picgrep hidden), `submit_answer`
- Arm C (`picgrep_skill`): `skills/picgrep/SKILL.md` in system prompt + `list_files`, `read_images`,
                           `run_shell` (with `picgrep` on PATH and isolated per-trial cache), `submit_answer`
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from PIL import Image

    HAS_PIL = True
except ImportError:
    HAS_PIL = False

VALID_ARMS = ("vlm_direct", "python_diy", "picgrep_skill")
MAX_SHELL_OUTPUT_CHARS = 16_000
MAX_IMAGES_PER_READ = 8


@dataclass
class ToolCallStats:
    shell_calls: int = 0
    picgrep_calls: int = 0
    image_read_calls: int = 0
    images_sent_to_vlm: int = 0
    saw_picgrep_diag: list[str] = field(default_factory=list)
    recovered_after_diag: bool = False
    total_tool_ms: float = 0.0


class SandboxEnv:
    """Per-trial isolated execution sandbox for one (model, arm, task, trial) run."""

    def __init__(
        self,
        arm: str,
        dataset_dir: Path,
        picgrep_exe: Path | None = None,
        collision_setup: bool = False,
        shell_timeout_sec: int = 120,
    ) -> None:
        if arm not in VALID_ARMS:
            raise ValueError(f"Unknown arm: {arm}. Expected one of {VALID_ARMS}")
        self.arm = arm
        self.dataset_dir = dataset_dir.resolve()
        self.picgrep_exe = picgrep_exe.resolve() if picgrep_exe else None
        self.collision_setup = collision_setup
        self.shell_timeout_sec = shell_timeout_sec
        self.stats = ToolCallStats()
        self.submitted_answers: list[dict[str, Any]] = []

        self.workdir = Path(tempfile.mkdtemp(prefix=f"agbench_{arm}_"))
        self.picgrep_home: Path | None = None
        if self.arm == "picgrep_skill":
            self._prepare_isolated_picgrep_home()

    def _prepare_isolated_picgrep_home(self) -> None:
        """Creates an isolated per-trial PICGREP_HOME with fresh empty SQLite cache.

        Reuses already-downloaded verified weights & runtime DLL/so from the user's `~/.picgrep`
        via directory copy/hardlinks so cold benchmark runs measure inference (not HuggingFace download)
        while guaranteeing an empty `cache.sqlite` at trial start!
        """
        home = self.workdir / "picgrep_home"
        home.mkdir(parents=True, exist_ok=True)
        src_home = Path(os.environ.get("PICGREP_HOME", str(Path.home() / ".picgrep")))

        for sub in ("weights", "runtime", "packages", "registry"):
            s = src_home / sub
            d = home / sub
            if s.is_dir():
                try:
                    # Symlink/junction avoids copying hundreds of MB of ONNX weights per trial
                    os.symlink(s, d, target_is_directory=True)
                except OSError:
                    shutil.copytree(s, d)

        if (src_home / "config.toml").is_file():
            shutil.copy2(src_home / "config.toml", home / "config.toml")

        if self.collision_setup:
            # Make packages writable copy so we can inject the colliding `warehouse/audit` manifest
            pkg_dst = home / "packages"
            if pkg_dst.is_symlink():
                pkg_dst.unlink()
                if (src_home / "packages").is_dir():
                    shutil.copytree(src_home / "packages", pkg_dst)
            wh_dir = pkg_dst / "warehouse" / "audit"
            wh_dir.mkdir(parents=True, exist_ok=True)
            # Reuse yolo/coco's verified ONNX weight spec so warehouse/audit is a valid runnable detector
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

        self.picgrep_home = home

    def cleanup(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)

    def system_prompt(self, skill_md_text: str) -> str:
        base = (
            "You are an autonomous software and visual analysis agent evaluated in a reproducible "
            "benchmark. You must solve the user's request accurately using ONLY the provided tools.\n"
            f"- Target image directory: `{self.dataset_dir}`\n"
            f"- Scratch working directory (for temporary outputs/scripts): `{self.workdir}`\n"
            "- Never fabricate filenames or contents you did not verify with tools.\n"
            "- When you have your verified final answer for the current step, ALWAYS call `submit_answer`.\n"
        )
        shell_note = (
            "Shell environment: Windows PowerShell 5.1 (use `;` instead of `&&`, and prefer single-quoted "
            "query arguments without nested double quotes).\n"
            if os.name == "nt"
            else "Shell environment: POSIX `sh`.\n"
        )
        if self.arm == "vlm_direct":
            return (
                base
                + "\nYou have `list_files`, `read_images` (up to 8 images per call), and `submit_answer`."
            )
        if self.arm == "python_diy":
            return (
                base
                + "\n"
                + shell_note
                + "You have `list_files`, `read_images`, `run_shell` (standard OS shell & Python/uv), "
                "and `submit_answer`. Feel free to inspect images or write scripts in the scratch directory."
            )
        # Arm C: picgrep_skill
        return (
            base
            + "\n"
            + shell_note
            + "You have `list_files`, `read_images`, `run_shell` (with `picgrep` pre-installed), "
            "and `submit_answer`.\n\n"
            "Below is the official `picgrep` Agent Skill documentation:\n\n"
            f"{skill_md_text}"
        )

    def tool_schemas(self) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List image files inside a directory (returns sorted filenames).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "directory": {
                                "type": "string",
                                "description": "Directory path to list (defaults to target image directory).",
                            }
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_images",
                    "description": (
                        "Load up to 8 images so you can visually inspect them. Accepts filenames relative to "
                        "the target image directory, or absolute paths (e.g., a generated contact sheet in scratch)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "paths": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "1 to 8 image filenames or absolute paths to inspect.",
                            },
                            "max_dim": {
                                "type": "integer",
                                "description": "Max width/height in pixels for resizing (default 512, max 1600).",
                            },
                        },
                        "required": ["paths"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "description": "Submit your final verified answer for the current step.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "files": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "List of matching image filenames (basenames, e.g. ['000000000009.jpg']).",
                            },
                            "details": {
                                "type": "object",
                                "description": (
                                    "Optional map of filename -> {code, description} when the prompt requests "
                                    "per-image extracted codes or visual descriptions."
                                ),
                            },
                            "summary": {
                                "type": "string",
                                "description": "Optional brief summary of how you verified the answer.",
                            },
                        },
                        "required": ["files"],
                    },
                },
            },
        ]

        if self.arm in ("python_diy", "picgrep_skill"):
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": "run_shell",
                        "description": (
                            "Execute a shell command inside the scratch working directory and return "
                            "exit_code, stdout, and stderr."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "command": {
                                    "type": "string",
                                    "description": "Shell command to execute.",
                                }
                            },
                            "required": ["command"],
                        },
                    },
                }
            )
        return schemas

    def execute_tool(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Executes a tool call.

        Returns `(json_payload_for_tool_message, attached_image_content_blocks)`.
        """
        t0 = time.perf_counter()
        images: list[dict[str, Any]] = []
        try:
            if name == "list_files":
                res = self._tool_list_files(args)
            elif name == "read_images":
                res, images = self._tool_read_images(args)
            elif name == "run_shell":
                if self.arm == "vlm_direct":
                    res = {"error": "run_shell is not available in vlm_direct arm"}
                else:
                    res = self._tool_run_shell(args)
            elif name == "submit_answer":
                res = self._tool_submit_answer(args)
            else:
                res = {"error": f"Unknown tool: {name}"}
        except Exception as e:
            res = {"error": f"Tool execution exception: {e}"}
        finally:
            self.stats.total_tool_ms += (time.perf_counter() - t0) * 1000.0
        return res, images

    def _tool_list_files(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_dir = args.get("directory")
        target = Path(raw_dir) if raw_dir else self.dataset_dir
        if not target.is_dir():
            return {"error": f"Directory not found: {target}"}
        files = sorted(
            p.name
            for p in target.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
        )
        return {"directory": str(target), "count": len(files), "files": files}

    def _tool_read_images(self, args: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        self.stats.image_read_calls += 1
        paths = args.get("paths") or []
        if not isinstance(paths, list) or not paths:
            return {"error": "paths must be a non-empty list of image filenames or paths"}, []
        max_dim = int(args.get("max_dim") or 512)
        max_dim = max(128, min(max_dim, 1600))

        loaded: list[str] = []
        errors: list[str] = []
        image_blocks: list[dict[str, Any]] = []

        for raw in paths[:MAX_IMAGES_PER_READ]:
            p = Path(str(raw))
            if not p.is_absolute():
                # Check dataset_dir first, then scratch workdir
                cand1 = self.dataset_dir / p
                cand2 = self.workdir / p
                p = cand1 if cand1.is_file() else cand2
            if not p.is_file():
                errors.append(f"Not found: {raw}")
                continue
            try:
                data_uri = _encode_image_data_uri(p, max_dim=max_dim)
                image_blocks.append({"type": "text", "text": f"[Image: {p.name}]"})
                image_blocks.append({"type": "image_url", "image_url": {"url": data_uri}})
                loaded.append(p.name)
                self.stats.images_sent_to_vlm += 1
            except Exception as e:
                errors.append(f"Failed to read {raw}: {e}")

        note = ""
        if len(paths) > MAX_IMAGES_PER_READ:
            note = f"Truncated to {MAX_IMAGES_PER_READ} images per call."
        return (
            {
                "loaded": loaded,
                "errors": errors,
                "note": note or "Attached images follow immediately in the next user message.",
            },
            image_blocks,
        )

    def _tool_run_shell(self, args: dict[str, Any]) -> dict[str, Any]:
        cmd = str(args.get("command") or "").strip()
        if not cmd:
            return {"error": "command must be non-empty"}

        self.stats.shell_calls += 1
        is_picgrep = bool(re.search(r"\bpicgrep(\.exe)?\b", cmd, re.IGNORECASE))
        if is_picgrep:
            if self.arm == "python_diy":
                return {
                    "exit_code": 127,
                    "stdout": "",
                    "stderr": "picgrep is not installed in this environment (python_diy baseline arm).",
                }
            self.stats.picgrep_calls += 1

        env = os.environ.copy()
        if self.arm == "picgrep_skill":
            if self.picgrep_exe and self.picgrep_exe.is_file():
                env["PATH"] = f"{self.picgrep_exe.parent}{os.pathsep}{env.get('PATH', '')}"
            if self.picgrep_home:
                env["PICGREP_HOME"] = str(self.picgrep_home)
            env["PICGREP_NO_AUTO_INSTALL"] = "1"
        elif self.arm == "python_diy":
            # Ensure picgrep target directory is never accidentally on PATH in Arm B
            filtered = [
                seg
                for seg in env.get("PATH", "").split(os.pathsep)
                if "picgrep" not in seg.lower()
            ]
            env["PATH"] = os.pathsep.join(filtered)

        t0 = time.perf_counter()
        try:
            if os.name == "nt":
                ps_cmd = f"{cmd}\nif ($null -ne $LASTEXITCODE) {{ exit $LASTEXITCODE }}"
                proc = subprocess.run(
                    ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
                    cwd=str(self.workdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.shell_timeout_sec,
                )
            else:
                proc = subprocess.run(
                    ["sh", "-c", cmd],
                    cwd=str(self.workdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.shell_timeout_sec,
                )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            stdout = _truncate(proc.stdout or "", MAX_SHELL_OUTPUT_CHARS)
            stderr = _truncate(proc.stderr or "", MAX_SHELL_OUTPUT_CHARS)

            if is_picgrep:
                diag_codes = re.findall(r"\bE(?:00[1-9]|10[1-9])\b", stderr + "\n" + stdout)
                if proc.returncode != 0 and diag_codes:
                    self.stats.saw_picgrep_diag.extend(diag_codes)
                elif proc.returncode in (0, 1) and self.stats.saw_picgrep_diag:
                    self.stats.recovered_after_diag = True

            return {
                "exit_code": proc.returncode,
                "elapsed_ms": elapsed_ms,
                "stdout": stdout,
                "stderr": stderr,
            }
        except subprocess.TimeoutExpired:
            return {
                "exit_code": 124,
                "elapsed_ms": self.shell_timeout_sec * 1000.0,
                "stdout": "",
                "stderr": f"Command timed out after {self.shell_timeout_sec}s",
            }

    def _tool_submit_answer(self, args: dict[str, Any]) -> dict[str, Any]:
        entry = {
            "files": args.get("files") if isinstance(args.get("files"), list) else [],
            "details": args.get("details") if isinstance(args.get("details"), dict) else {},
            "summary": str(args.get("summary") or ""),
        }
        self.submitted_answers.append(entry)
        return {"status": "accepted", "submitted_count": len(entry["files"])}


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def _encode_image_data_uri(path: Path, max_dim: int = 512) -> str:
    if HAS_PIL:
        with Image.open(path) as img:
            img = img.convert("RGB")
            w, h = img.size
            if max(w, h) > max_dim:
                scale = max_dim / float(max(w, h))
                img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=82)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"

    # Fallback without Pillow: send raw bytes
    ext = path.suffix.lower().lstrip(".")
    mime = "image/png" if ext == "png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"
