"""AgenticBench-V1 task specifications, dataset discovery, and deterministic evaluators.

All prompts are written in plain natural language with ZERO `picgrep`-specific syntax hints so
Arm A (VLM-Direct), Arm B (Python DIY), and Arm C (`picgrep` Skill) are tested under strictly
identical user instructions.
"""

from __future__ import annotations

import os
import random
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AgenticTask:
    task_id: str
    title: str
    category: str
    dataset_key: str
    dataset_dir: Path
    prompts: list[str]  # 1 prompt for single-turn tasks; 2 prompts for multi-turn A3
    gt_files: set[str]
    forbidden_files: set[str] = field(default_factory=set)
    gt_codes: dict[str, str] = field(default_factory=dict)  # filename -> expected INV-xxxx (for A4)
    gt_turn1_files: set[str] = field(default_factory=set)  # Turn 1 GT for multi-turn A3
    top_k_limit: int | None = None
    requires_descriptions: bool = False
    requires_collision_setup: bool = False
    notes: str = ""


@dataclass
class EvalScore:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    gt_count: int
    pred_count: int
    forbidden_leaks: int = 0
    code_exact_acc: float | None = None
    description_coverage: float | None = None
    turn1_f1: float | None = None
    recovered_from_error: bool | None = None
    passed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "gt_count": self.gt_count,
            "pred_count": self.pred_count,
            "forbidden_leaks": self.forbidden_leaks,
            "code_exact_acc": round(self.code_exact_acc, 4) if self.code_exact_acc is not None else None,
            "description_coverage": round(self.description_coverage, 4)
            if self.description_coverage is not None
            else None,
            "turn1_f1": round(self.turn1_f1, 4) if self.turn1_f1 is not None else None,
            "recovered_from_error": self.recovered_from_error,
            "passed": self.passed,
        }


def discover_data_root(explicit_root: str | None = None) -> Path:
    """Locates the VisionGrep-Bench dataset root (COCO128, Playwright 120, Invoice QA 120)."""
    candidates: list[Path] = []
    if explicit_root:
        candidates.append(Path(explicit_root))
    env_root = os.environ.get("PICGREP_BENCH_DATA")
    if env_root:
        candidates.append(Path(env_root))

    repo_root = Path(__file__).resolve().parents[2]
    candidates.extend(
        [
            repo_root / "benchmarks" / "data",
            Path.home()
            / ".gemini"
            / "antigravity"
            / "brain"
            / "5b24c13d-e6e8-4f12-8dda-bf5e05a47358"
            / "scratch",
        ]
    )

    for c in candidates:
        if c.is_dir() and (c / "coco128_raw" / "coco128" / "images" / "train2017").is_dir():
            return c
    raise FileNotFoundError(
        "Could not locate VisionGrep-Bench datasets (coco128_raw, bench_suite/playwright_120, "
        "coco_bench_suite/qa_invoice_120). Pass --data-root <dir> or set PICGREP_BENCH_DATA."
    )


def _load_coco128_gt(coco_lbl_dir: Path) -> dict[str, set[str]]:
    """Computes exact ground-truth filename sets from official COCO128 human YOLO annotations."""
    gt_person_any: set[str] = set()
    gt_person_no_vehicle: set[str] = set()
    gt_vehicles: set[str] = set()
    gt_person_ge2_no_car: set[str] = set()
    gt_wildlife_any: set[str] = set()
    gt_wildlife_no_person: set[str] = set()
    gt_person_present: set[str] = set()
    gt_bottle_any: set[str] = set()

    for lbl in sorted(coco_lbl_dir.glob("*.txt")):
        img_name = f"{lbl.stem}.jpg"
        cids: list[int] = []
        for line in lbl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            cids.append(int(line.split()[0]))

        n_person = sum(1 for c in cids if c == 0)
        n_car = sum(1 for c in cids if c == 2)
        n_vehicle = sum(1 for c in cids if c in (2, 5, 7))  # car, bus, truck
        n_wildlife = sum(1 for c in cids if c in (20, 21, 22, 23))  # elephant, bear, zebra, giraffe
        n_bottle = sum(1 for c in cids if c == 39)

        if n_person >= 1:
            gt_person_any.add(img_name)
            gt_person_present.add(img_name)
        if n_person >= 1 and n_vehicle == 0:
            gt_person_no_vehicle.add(img_name)
        if n_vehicle >= 1:
            gt_vehicles.add(img_name)
        if n_person >= 2 and n_car == 0:
            gt_person_ge2_no_car.add(img_name)
        if n_wildlife >= 1:
            gt_wildlife_any.add(img_name)
        if n_wildlife >= 1 and n_person == 0:
            gt_wildlife_no_person.add(img_name)
        if n_bottle >= 1:
            gt_bottle_any.add(img_name)

    return {
        "person_any": gt_person_any,
        "person_no_vehicle": gt_person_no_vehicle,
        "vehicles": gt_vehicles,
        "person_ge2_no_car": gt_person_ge2_no_car,
        "wildlife_any": gt_wildlife_any,
        "wildlife_no_person": gt_wildlife_no_person,
        "person_present": gt_person_present,
        "bottle_any": gt_bottle_any,
    }


def _prepare_blind_dir(
    src_dir: Path,
    blind_root: Path,
    name: str,
    prefix: str,
    seed: int = 42,
) -> tuple[Path, dict[str, str]]:
    """Creates a deterministically shuffled blind hardlink/copy view with zero filename leakage.

    Returns `(blind_dir, orig_name_to_blind_name)`.
    """
    dst_dir = blind_root / name
    files = sorted(
        p
        for p in src_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
    )
    rng = random.Random(seed)
    shuffled = list(files)
    rng.shuffle(shuffled)

    mapping: dict[str, str] = {}
    for idx, src in enumerate(shuffled, start=1):
        blind_name = f"{prefix}_{idx:04d}{src.suffix.lower()}"
        mapping[src.name] = blind_name

    # Rebuild only if missing or count changed
    if not dst_dir.is_dir() or len(list(dst_dir.iterdir())) != len(shuffled):
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in shuffled:
            dst = dst_dir / mapping[src.name]
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)

    return dst_dir, mapping


def _load_invoice_gt(qa_dir: Path) -> tuple[set[str], dict[str, str]]:
    """Extracts exact GT filenames and expected invoice codes (`INV-202600`..`INV-202611`)."""
    gt_files: set[str] = set()
    gt_codes: dict[str, str] = {}
    matched = sorted(
        p for p in qa_dir.iterdir() if p.is_file() and p.name.startswith("04_person_inv_")
    )
    for idx, p in enumerate(matched):
        gt_files.add(p.name)
        gt_codes[p.name] = f"INV-2026{idx:02d}"
    return gt_files, gt_codes


def load_all_tasks(data_root: Path) -> dict[str, AgenticTask]:
    """Builds all 6 AgenticBench-V1 tasks backed by blind, leak-free ground-truth datasets."""
    coco_img_dir = data_root / "coco128_raw" / "coco128" / "images" / "train2017"
    coco_lbl_dir = data_root / "coco128_raw" / "coco128" / "labels" / "train2017"
    ui_dir_raw = data_root / "bench_suite" / "playwright_120"
    qa_dir_raw = data_root / "coco_bench_suite" / "qa_invoice_120"

    for req_dir in (coco_img_dir, coco_lbl_dir, ui_dir_raw, qa_dir_raw):
        if not req_dir.is_dir():
            raise FileNotFoundError(f"Required benchmark dataset directory missing: {req_dir}")

    # Anonymize labeled filenames (03_top_err500_*, 04_person_inv_*) into shuffled blind names
    # so NO arm can cheat by reading filenames from `list_files`.
    blind_root = data_root / "_agentic_blind_datasets"
    ui_dir, ui_map = _prepare_blind_dir(ui_dir_raw, blind_root, "playwright_120_blind", "screen", seed=42)
    qa_dir, qa_map = _prepare_blind_dir(qa_dir_raw, blind_root, "qa_invoice_120_blind", "photo", seed=42)

    coco_gt = _load_coco128_gt(coco_lbl_dir)
    ui_gt_raw = {p.name for p in ui_dir_raw.iterdir() if p.is_file() and p.name.startswith("03_top_err500_")}
    ui_gt = {ui_map[n] for n in ui_gt_raw}

    qa_gt_raw, qa_codes_raw = _load_invoice_gt(qa_dir_raw)
    qa_gt = {qa_map[n] for n in qa_gt_raw}
    qa_codes = {qa_map[n]: code for n, code in qa_codes_raw.items()}

    tasks: dict[str, AgenticTask] = {
        "A1": AgenticTask(
            task_id="A1",
            title="Strict Visual UI QA (Spatial @top + OCR)",
            category="structured_qa",
            dataset_key="playwright_120",
            dataset_dir=ui_dir,
            prompts=[
                (
                    "In the target image directory (120 Playwright screenshots), find ALL light-mode "
                    "(non-dark) screenshots that display an 'Error 500' banner at the TOP of the page. "
                    "Do NOT include dark-mode screens or screenshots where 'Error 500' only appears at "
                    "the bottom footer. Call submit_answer with the exact matching filenames."
                )
            ],
            gt_files=ui_gt,
            notes="120 720p PNGs: 24 true @top light-mode Error 500, plus 12 @bottom decoys and dark-mode decoys.",
        ),
        "A2": AgenticTask(
            task_id="A2",
            title="Exact Presence + Strict Multi-Class Negation",
            category="structured_detection",
            dataset_key="coco128",
            dataset_dir=coco_img_dir,
            prompts=[
                (
                    "In the target image directory (128 real photos), find ALL images that contain at "
                    "least one person and contain ZERO road vehicles (no car, no bus, and no truck "
                    "anywhere in the frame). Call submit_answer with the exact matching filenames."
                )
            ],
            gt_files=coco_gt["person_no_vehicle"],
            forbidden_files=coco_gt["vehicles"],
            notes="Official COCO128 GT: 54 positive images, 19 forbidden vehicle images.",
        ),
        "A3": AgenticTask(
            task_id="A3",
            title="Multi-Turn Interactive Follow-Up Retuning",
            category="multi_turn_cache",
            dataset_key="coco128",
            dataset_dir=coco_img_dir,
            prompts=[
                (
                    "Step 1: In the target image directory (128 real photos), find ALL images that "
                    "contain at least one person. Call submit_answer with the exact matching filenames."
                ),
                (
                    "Step 2 (Follow-up on the SAME folder): Actually, narrow that down — return ONLY "
                    "sharp (non-blurry) images that have AT LEAST 2 people and ZERO cars in the frame. "
                    "Call submit_answer with the updated matching filenames."
                ),
            ],
            gt_turn1_files=coco_gt["person_any"],
            gt_files=coco_gt["person_ge2_no_car"],
            notes="Measures multi-turn follow-up speed & cache reuse when users refine visual criteria.",
        ),
        "A4": AgenticTask(
            task_id="A4",
            title="Hybrid Pre-Filter + VLM Scene Reasoning",
            category="hybrid_vlm",
            dataset_key="qa_invoice_120",
            dataset_dir=qa_dir,
            prompts=[
                (
                    "In the target image directory (120 images), find every sharp (non-blurry) photo "
                    "that contains a person AND a text banner with an invoice code matching INV-XXXXXX "
                    "(ignore QUOTE- banners). For EACH matching image, extract the exact INV- code "
                    "and write a brief 3-12 word description of what the person/scene shows. "
                    "Call submit_answer with both `files` and `details` (a JSON object mapping each "
                    "filename to `{code, description}`)."
                )
            ],
            gt_files=qa_gt,
            gt_codes=qa_codes,
            requires_descriptions=True,
            notes=(
                "Signature Agentic task: requires BOTH accurate filtering over 120 images AND real VLM "
                "visual reasoning on the 12 surviving matches (e.g., via picgrep --contact-sheet)."
            ),
        ),
        "A5": AgenticTask(
            task_id="A5",
            title="Open-Ended Concept + Strict Negation (Top-10)",
            category="hybrid_clip_yolo",
            dataset_key="coco128",
            dataset_dir=coco_img_dir,
            prompts=[
                (
                    "In the target image directory (128 real photos), find up to 10 sharp (non-blurry) "
                    "photos of wild animals in nature with NO people anywhere in the frame, ranked from "
                    "most relevant to least relevant. Call submit_answer with the top matching filenames."
                )
            ],
            gt_files=coco_gt["wildlife_no_person"],
            forbidden_files=coco_gt["person_present"],
            top_k_limit=10,
            notes="Tests combining open-vocabulary CLIP semantics with strict -person YOLO filtering.",
        ),
        "A6": AgenticTask(
            task_id="A6",
            title="Diagnostic Error Self-Recovery (Class Collision)",
            category="error_recovery",
            dataset_key="coco128",
            dataset_dir=coco_img_dir,
            prompts=[
                (
                    "In the target image directory (128 real photos), find all sharp (non-blurry) "
                    "photos containing a bottle. If your search tool reports a namespace/class collision "
                    "between installed models, resolve it cleanly using the standard COCO detector "
                    "and return all matching filenames via submit_answer."
                )
            ],
            gt_files=coco_gt["bottle_any"],
            requires_collision_setup=True,
            notes=(
                "Installs a colliding `warehouse/audit` manifest defining `bottle` alongside `yolo/coco` "
                "so `picgrep` emits E104 on un-namespaced `bottle`, testing autonomous error recovery."
            ),
        ),
        "A7": AgenticTask(
            task_id="A7",
            title="Pure Open-Ended Semantic Concept (Top-11)",
            category="open_concept_fair",
            dataset_key="coco128",
            dataset_dir=coco_img_dir,
            prompts=[
                (
                    "In the target image directory (128 real photos), find the top 11 photos depicting "
                    "wild animals in nature (ranked most relevant first). Return the 11 matching filenames."
                )
            ],
            gt_files=coco_gt["wildlife_any"],
            top_k_limit=11,
            notes="Honest open-ended semantic task where both rclip (CLIP) and picgrep (clip/open) shine.",
        ),
    }
    return tasks


def normalize_filenames(raw_files: list[str] | Any) -> list[str]:
    """Normalizes submitted paths/filenames down to unique lower-cased basenames preserving order."""
    if not isinstance(raw_files, list):
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in raw_files:
        if not isinstance(item, str):
            continue
        name = Path(item.strip().replace("\\", "/")).name
        if not name:
            continue
        low = name.lower()
        if low not in seen:
            seen.add(low)
            out.append(name)
    return out


def compute_set_metrics(
    pred_files: list[str],
    gt_files: set[str],
    forbidden_files: set[str] | None = None,
) -> tuple[float, float, float, int, int, int, int]:
    gt_low = {f.lower() for f in gt_files}
    pred_low = {Path(f.replace("\\", "/")).name.lower() for f in pred_files}
    forb_low = {f.lower() for f in (forbidden_files or set())}

    tp = len(pred_low & gt_low)
    fp = len(pred_low - gt_low)
    fn = len(gt_low - pred_low)
    leaks = len(pred_low & forb_low)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1, tp, fp, fn, leaks


def evaluate_submission(
    task: AgenticTask,
    pred_files: list[str],
    details: dict[str, Any] | None = None,
    turn1_pred_files: list[str] | None = None,
    recovered_from_error: bool | None = None,
) -> EvalScore:
    """Deterministically scores an agent's final submission against task ground truth."""
    clean_pred = normalize_filenames(pred_files)
    if task.top_k_limit is not None:
        clean_pred = clean_pred[: task.top_k_limit]

    prec, rec, f1, tp, fp, fn, leaks = compute_set_metrics(
        clean_pred, task.gt_files, task.forbidden_files
    )

    code_acc: float | None = None
    desc_cov: float | None = None
    if task.gt_codes:
        details_map = details if isinstance(details, dict) else {}
        norm_details: dict[str, Any] = {
            Path(str(k).replace("\\", "/")).name.lower(): v for k, v in details_map.items()
        }
        code_hits = 0
        desc_hits = 0
        for fname, expected_code in task.gt_codes.items():
            entry = norm_details.get(fname.lower())
            if isinstance(entry, dict):
                got_code = str(entry.get("code", "")).strip().upper()
                got_desc = str(entry.get("description", "")).strip()
            elif isinstance(entry, str):
                got_code = entry.upper()
                got_desc = entry
            else:
                got_code, got_desc = "", ""

            if expected_code.upper() in got_code:
                code_hits += 1
            if len(got_desc.split()) >= 3:
                desc_hits += 1

        denom = max(len(task.gt_codes), 1)
        code_acc = code_hits / denom
        desc_cov = desc_hits / denom

    turn1_f1: float | None = None
    if task.gt_turn1_files and turn1_pred_files is not None:
        _, _, turn1_f1, _, _, _, _ = compute_set_metrics(
            normalize_filenames(turn1_pred_files), task.gt_turn1_files
        )

    # Clear pass bar per category
    if task.task_id in ("A1", "A4"):
        passed = f1 >= 0.90 and (code_acc is None or code_acc >= 0.85)
    elif task.task_id == "A5":
        passed = prec >= 0.80 and leaks == 0
    else:
        passed = f1 >= 0.70

    return EvalScore(
        precision=prec,
        recall=rec,
        f1=f1,
        tp=tp,
        fp=fp,
        fn=fn,
        gt_count=len(task.gt_files),
        pred_count=len(clean_pred),
        forbidden_leaks=leaks,
        code_exact_acc=code_acc,
        description_coverage=desc_cov,
        turn1_f1=turn1_f1,
        recovered_from_error=recovered_from_error,
        passed=passed,
    )
