#!/usr/bin/env python3
"""
Full Real-Weight End-to-End Smoke Test for picgrep (all 35 packs, 11 ONNX runners, 11 bundles).

Usage:
    python scripts/smoke_all_packs.py --images <folder that holds coco128/>

Needs Pillow. Exit code: 0 when every tested pack and every bundle is fine, 1 when not, 2 for a wrong call.

Zero mocks: downloads real weights with SHA-256 verification, runs real ONNX inference on
real COCO128 photos + rendered UI/OCR PNGs + RGBA/extreme-aspect edge cases, checks
Cold vs Warm SQLite WAL cache, and writes a JSON evidence report.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def find_font(size: int) -> Any:
    from PIL import ImageFont

    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for c in candidates:
        if os.path.exists(c):
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    return ImageFont.load_default()


def stage_smoke_suite(base_dir: Path) -> Path:
    """Build a compact, reproducible real-image smoke suite (COCO128 + UI/OCR + edge cases)."""
    from PIL import Image, ImageDraw

    suite = base_dir / "suite"
    suite.mkdir(parents=True, exist_ok=True)

    coco_imgs = base_dir / "coco128" / "images" / "train2017"
    coco_lbls = base_dir / "coco128" / "labels" / "train2017"
    if not coco_imgs.is_dir():
        raise RuntimeError(f"COCO128 images not found at {coco_imgs}")

    def pick_coco(want_classes: set[int], avoid_classes: set[int] | None = None, min_boxes: int = 1) -> Path:
        avoid_classes = avoid_classes or set()
        best: tuple[int, Path] | None = None
        for lbl_path in sorted(coco_lbls.glob("*.txt")):
            classes = []
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if parts:
                    classes.append(int(parts[0]))
            cset = set(classes)
            if want_classes.issubset(cset) and not (cset & avoid_classes):
                img_path = coco_imgs / f"{lbl_path.stem}.jpg"
                if img_path.exists():
                    score = sum(1 for c in classes if c in want_classes)
                    if score >= min_boxes and (best is None or score > best[0]):
                        best = (score, img_path)
        if best is None:
            return sorted(coco_imgs.glob("*.jpg"))[0]
        return best[1]

    # 1. Portrait / person scene (class 0 = person, no car/bus/truck)
    p_person = pick_coco({0}, {2, 5, 7}, min_boxes=1)
    shutil.copy2(p_person, suite / "01_person.jpg")

    # 2. Street scene with person + car/bus (classes 0 & 2)
    p_street = pick_coco({0, 2})
    shutil.copy2(p_street, suite / "02_street_person_car.jpg")

    # 3. Wildlife scene (zebra=22 or elephant=20 or giraffe=23)
    p_wild = None
    for cid in (22, 20, 23, 21):
        cand = pick_coco({cid}, {0})
        if cand != sorted(coco_imgs.glob("*.jpg"))[0]:
            p_wild = cand
            break
    shutil.copy2(p_wild or sorted(coco_imgs.glob("*.jpg"))[1], suite / "03_wildlife.jpg")

    # 4. Indoor animal / furniture (cat=15 or dog=16 or couch=57 or cup=41)
    p_indoor = pick_coco({16})
    shutil.copy2(p_indoor, suite / "04_indoor_dog.jpg")

    # 5. Near-duplicate of 01_person (for embedding & similarity verification)
    with Image.open(suite / "01_person.jpg") as im:
        im_rgb = im.convert("RGB")
        w, h = im_rgb.size
        dup = im_rgb.resize((max(32, int(w * 0.92)), max(32, int(h * 0.92))), Image.Resampling.BILINEAR)
        dup.save(suite / "05_person_near_dup.jpg", quality=88)

        # 9. Extreme panoramic edge-case (1200x120 = 10:1 aspect ratio)
        pano = im_rgb.resize((1200, 120), Image.Resampling.BILINEAR)
        pano.save(suite / "09_panoramic_edge.jpg", quality=90)

    # 6. High-contrast UI Screenshot with Error 500 at @top + INV-202601
    ui = Image.new("RGB", (960, 540), (245, 247, 250))
    draw = ImageDraw.Draw(ui)
    draw.rectangle([0, 0, 960, 88], fill=(255, 240, 240))
    draw.text((40, 24), "Error 500 - Internal Server Error", fill=(20, 20, 20), font=find_font(38))
    draw.rectangle([40, 140, 920, 260], fill=(255, 255, 255), outline=(180, 190, 200), width=2)
    draw.text((70, 178), "INVOICE ID: INV-202601  TOTAL: $420.00", fill=(15, 23, 42), font=find_font(34))
    draw.text((70, 320), "Status: Approved for Automated Verification", fill=(30, 41, 59), font=find_font(28))
    ui.save(suite / "06_ui_error_invoice.png")

    # 7. Document page layout PNG
    doc = Image.new("RGB", (720, 960), (255, 255, 255))
    dd = ImageDraw.Draw(doc)
    dd.text((60, 50), "QUARTERLY ENGINEERING REPORT", fill=(10, 10, 10), font=find_font(30))
    dd.rectangle([60, 120, 660, 340], fill=(235, 242, 252), outline=(60, 90, 150), width=2)
    dd.text((90, 210), "Figure 1: Throughput Benchmark", fill=(20, 40, 80), font=find_font(24))
    for i in range(6):
        y = 390 + i * 38
        dd.text((60, y), f"Row {i+1}: Verified local ONNX inference pipeline OK", fill=(30, 30, 30), font=find_font(20))
    doc.save(suite / "07_document_page.png")

    # 8. Edge-case 32-bit RGBA transparent PNG
    rgba = Image.new("RGBA", (320, 240), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rgba)
    rd.ellipse([40, 30, 280, 210], fill=(220, 40, 40, 220))
    rd.rectangle([100, 90, 220, 150], fill=(255, 255, 255, 255))
    rgba.save(suite / "08_rgba_edge.png")

    # 10. Prominent single-person portrait from COCO128 (for single-pose MoveNet, Selfie Seg, Face Emotion)
    single_p = coco_imgs / "000000000474.jpg"
    if not single_p.exists():
        single_p = p_person
    shutil.copy2(single_p, suite / "10_single_person_pose.jpg")

    return suite


def run_cmd(cmd: list[str], env: dict[str, str], timeout: int = 300) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    ms = (time.perf_counter() - t0) * 1000.0
    return p.returncode, p.stdout, p.stderr, ms


def install_with_retry(bin_path: str, pack_id: str, env: dict[str, str], max_tries: int = 4) -> tuple[bool, str]:
    for attempt in range(1, max_tries + 1):
        code, out, err, _ = run_cmd([bin_path, "install", pack_id], env, timeout=600)
        if code == 0:
            return True, out.strip()
        combined = f"{out}\n{err}"
        if "429" in combined or "timeout" in combined.lower() or "connection" in combined.lower():
            wait = 5 * attempt
            print(f"    [retry {attempt}/{max_tries}] transient error on {pack_id}, sleeping {wait}s...", flush=True)
            time.sleep(wait)
            continue
        return False, combined.strip()
    return False, f"failed after {max_tries} attempts"


def pick_query_for_pack(pack_id: str, runner: str, role: str) -> tuple[str, list[str]]:
    """Choose a real, meaningful query & extra CLI flags for each pack."""
    if pack_id == "core/quality":
        return "-blur", []
    if pack_id == "core/color":
        return "red | blue | white", []
    if pack_id.startswith("yolo/coco") or pack_id.startswith("detr/"):
        return "person", []
    if pack_id == "face/yolo":
        return "face", []
    if pack_id == "plate/anpr":
        return "license_plate", []
    if pack_id == "doc/layout":
        return "doc_title | plain_text | figure | doc_table", []
    if pack_id == "safety/fire-smoke":
        return "fire | smoke", []
    if runner == "onnx-ocr":
        return "text:/Error 500|INV-202601/", []
    if pack_id == "safety/nsfw":
        return "sfw | nsfw", []
    if pack_id == "forensics/ai-detect":
        return "real_photo | artificial | deepfake", []
    if pack_id == "forensics/deepfake":
        return "realism | forged_face", []
    if pack_id == "clip/open":
        return 'clip:"wild animals in nature"', ["--top", "3"]
    if pack_id == "clip/siglip2":
        return 'clip:"wild animals in nature"', ["--top", "3"]
    if pack_id == "seg/segformer":
        return "person | sky | road | wall | building", []
    if pack_id == "seg/mediapipe-selfie":
        return "selfie_person | background", []
    if pack_id in ("pose/movenet", "pose/yolo"):
        return "person", []
    if pack_id == "embed/dinov2":
        return "dinov2_embedded", []
    if pack_id == "face/arcface":
        return "face_embedded", []
    if pack_id == "face/emotion":
        return "happy | neutral | sad | angry | surprise | fear | disgust", []
    if pack_id == "depth/anything-v2":
        return "close_subject | shallow_depth | deep_scene", []
    if pack_id == "score/image-quality":
        return "high_quality | low_quality", []
    if pack_id == "tags/wd14":
        return "general | sensitive | outdoors | sky | simple_background | white_background | monochrome", []
    # Tier-2 plugins
    return 'clip:"wild animals"', []


def parse_explain_stats(stderr_text: str) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    m_elapsed = re.search(r"elapsed:\s*([0-9.]+)\s*ms", stderr_text, re.IGNORECASE)
    if m_elapsed:
        stats["elapsed_ms"] = float(m_elapsed.group(1))
    m_cache = re.search(r"cache:\s*(\d+)\s*hits\s*/\s*(\d+)\s*misses", stderr_text, re.IGNORECASE)
    if m_cache:
        stats["cache_hits"] = int(m_cache.group(1))
        stats["cache_misses"] = int(m_cache.group(2))
    m_scan = re.search(r"scanned:\s*(\d+)\s*\|\s*matched:\s*(\d+)", stderr_text, re.IGNORECASE)
    if m_scan:
        stats["total_scanned"] = int(m_scan.group(1))
        stats["total_matched"] = int(m_scan.group(2))
    return stats


def summarize_output(pack_id: str, runner: str, matches: list[dict[str, Any]], scanned: int) -> tuple[str, list[str]]:
    """Extract real evidence sample & validate invariants (bbox bounds, finite confs, L2 norm)."""
    issues: list[str] = []
    samples: list[str] = []
    embeddings: dict[str, list[float]] = {}
    has_pose = False

    for m in matches:
        fname = Path(m.get("path", "")).name
        outputs = m.get("outputs") or {}
        pkg_out = outputs.get(pack_id) or {}
        dets = pkg_out.get("detections") or []
        tags = pkg_out.get("scene_tags") or []
        ocrs = pkg_out.get("ocr_spans") or []
        emb = pkg_out.get("embedding")

        for d in dets:
            has_pose = has_pose or bool(d.get("attrs"))
            b = d.get("box") or []
            c = d.get("conf", 0.0)
            if len(b) == 4:
                if any((not math.isfinite(x) or x < -1e-3 or x > 1.001) for x in b):
                    issues.append(f"out-of-range bbox {b} on {fname}")
                if b[2] < b[0] or b[3] < b[1]:
                    issues.append(f"inverted bbox {b} on {fname}")
            if not (0.0 <= c <= 1.001):
                issues.append(f"bad conf {c} on {fname}")

        if emb:
            norm = math.sqrt(sum(v * v for v in emb))
            if abs(norm - 1.0) > 0.02:
                issues.append(f"L2 norm={norm:.4f} != 1.0 on {fname}")
            embeddings[fname] = emb

        if len(samples) < 2:
            if ocrs:
                txt = " | ".join(f'"{o["text"]}" ({o["conf"]:.2f})' for o in ocrs[:2])
                samples.append(f"{fname}: {txt}")
            elif dets:
                top_d = sorted(dets, key=lambda x: x.get("conf", 0), reverse=True)[:2]
                ds = ", ".join(
                    f'{d["label"]}={d["conf"]:.2f}' + (f'[{",".join(d["attrs"][:2])}]' if d.get("attrs") else "")
                    for d in top_d
                )
                samples.append(f"{fname}: {ds}")
            elif tags:
                top_t = sorted(tags, key=lambda x: x.get("conf", 0), reverse=True)[:2]
                ts = ", ".join(f'{t["tag"]}={t["conf"]:.2f}' for t in top_t)
                samples.append(f"{fname}: {ts}")
            elif emb:
                norm = math.sqrt(sum(v * v for v in emb))
                samples.append(f"{fname}: dim={len(emb)} norm={norm:.4f}")

    # A wrong keypoint layout still finds people, but never a pose.
    if pack_id == "pose/yolo" and not has_pose:
        issues.append("no person has a pose attribute such as standing or close_up")

    # Cosine similarity check for embedding runners
    if embeddings and "01_person.jpg" in embeddings and "05_person_near_dup.jpg" in embeddings and "03_wildlife.jpg" in embeddings:
        def cos(a: list[float], b: list[float]) -> float:
            return sum(x * y for x, y in zip(a, b))
        c_sim = cos(embeddings["01_person.jpg"], embeddings["05_person_near_dup.jpg"])
        c_diff = cos(embeddings["01_person.jpg"], embeddings["03_wildlife.jpg"])
        samples.append(f"cos(dup)={c_sim:.3f} vs cos(diff)={c_diff:.3f}")
        if c_sim <= c_diff:
            issues.append(f"embedding ordering inverted: cos(dup)={c_sim:.3f} <= cos(diff)={c_diff:.3f}")

    summary = "; ".join(samples) if samples else f"0 matches (scanned={scanned})"
    return summary, issues


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    binary = ROOT / "target" / "release" / ("picgrep.exe" if os.name == "nt" else "picgrep")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(binary))
    ap.add_argument("--images", default=str(Path.home() / ".picgrep_smoke_imgs"))
    ap.add_argument("--home", default=str(Path.home() / ".picgrep_smoke_home"))
    ap.add_argument("--only", default="", help="Comma-separated subset of pack IDs to run")
    return ap.parse_args(argv)


def verdict(results: list[dict[str, Any]], bundles: list[dict[str, Any]]) -> tuple[int, list[str]]:
    """Exit code and the reasons when it is not 0."""
    problems = [f"pack {r['pack']}: {r['status']}" for r in results if not r["status"].startswith("PASS")]
    problems += [f"bundle {b['bundle']}: missing {', '.join(b['missing']) or 'information'}" for b in bundles if not b["ok"]]
    if not results:
        problems.append("no pack was tested")
    return (1 if problems else 0), problems


def main() -> int:
    args = parse_args()

    bin_path = str(Path(args.bin).resolve())
    base_dir = Path(args.images)
    smoke_home = Path(args.home)
    smoke_home.mkdir(parents=True, exist_ok=True)

    # Reuse existing ONNX Runtime DLL & already-downloaded weights from ~/.picgrep if present
    user_picgrep = Path.home() / ".picgrep"
    if (user_picgrep / "runtime").is_dir() and not (smoke_home / "runtime").exists():
        shutil.copytree(user_picgrep / "runtime", smoke_home / "runtime")
    (smoke_home / "weights").mkdir(parents=True, exist_ok=True)
    if (user_picgrep / "weights").is_dir():
        for wf in (user_picgrep / "weights").glob("*.onnx"):
            dest = smoke_home / "weights" / wf.name
            if not dest.exists():
                try:
                    os.link(wf, dest)
                except OSError:
                    shutil.copy2(wf, dest)

    suite = stage_smoke_suite(base_dir)
    base_env = os.environ.copy()
    base_env["PICGREP_HOME"] = str(smoke_home)

    # 1. Inspect pack list & 11 bundles
    code, out, err, _ = run_cmd([bin_path, "pack", "list", "--json"], base_env)
    if code != 0:
        print(f"FATAL: picgrep pack list failed: {err}", file=sys.stderr)
        return 2
    catalog = json.loads(out)
    packs = catalog["packs"]
    bundles = catalog["bundles"]
    print(f"Catalog loaded: {len(packs)} packs, {len(bundles)} bundles", flush=True)

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    unknown = sorted(only_set - {p["id"] for p in packs})
    if unknown:
        print(f"FATAL: --only names unknown packs: {', '.join(unknown)}", file=sys.stderr)
        return 2

    # Verify all 11 bundles resolve cleanly
    bundle_results = []
    for b in bundles:
        bid = b["id"]
        bc, bo, be, _ = run_cmd([bin_path, "pack", "info", bid, "--json"], base_env)
        binfo = json.loads(bo) if bc == 0 else {"error": be}
        missing = [m["id"] for m in binfo.get("members", []) if m.get("missing")]
        bundle_results.append({
            "bundle": bid,
            "members_count": len(binfo.get("members", [])),
            "missing": missing,
            "commercial_safe": binfo.get("commercial_safe", False),
            "non_commercial_members": binfo.get("non_commercial_members", []),
            "ok": bc == 0 and not missing,
        })

    results = []

    for idx, p in enumerate(packs, 1):
        pid = p["id"]
        if only_set and pid not in only_set:
            continue
        runner = p["runner"]
        role = p["role"]
        lic = p["license"]
        size_mb = p["size_bytes"] / (1024 * 1024)
        print(f"[{idx:02d}/{len(packs)}] Testing {pid} ({runner}, {size_mb:.1f} MB, {lic})...", flush=True)

        # Clean package dir & SQLite cache so each pack is tested in clean isolation (no cross-pack collisions!)
        pkg_root = smoke_home / "packages"
        if pkg_root.exists():
            shutil.rmtree(pkg_root)
        for cf in smoke_home.glob("cache.sqlite*"):
            cf.unlink(missing_ok=True)

        # Fetch manifest weight SHA-256s for evidence table
        ic, io, _, _ = run_cmd([bin_path, "pack", "info", pid, "--json"], base_env)
        pinfo = json.loads(io) if ic == 0 and io.strip() else {}
        manifest_meta = pinfo.get("manifest") or pinfo
        weights_meta = manifest_meta.get("weights") or []
        sha_list = [w.get("sha256", "")[:12] for w in weights_meta if w.get("sha256")]
        sha_label = ", ".join(sha_list) if sha_list else ("built-in" if runner.startswith("builtin") else "tier-2 (none)")
        comm_safe = p.get("commercial_safe", pinfo.get("commercial_safe", True))

        # Always keep core/quality & core/color for enricher/query baselines except when testing them directly
        is_tier2 = runner.startswith("plugin/")
        ok_inst, inst_msg = install_with_retry(bin_path, pid, base_env)
        if not ok_inst:
            print(f"    FAIL install: {inst_msg[:240]}", flush=True)
            results.append({
                "pack": pid, "runner": runner, "license": lic, "commercial_use": comm_safe,
                "size_mb": round(size_mb, 2), "sha256": sha_label,
                "sha256_ok": False, "cold_ms": None, "warm_ms": None,
                "sample": inst_msg[:200], "issues": [f"install failed: {inst_msg[:200]}"], "status": "FAIL",
            })
            continue

        # Tier-2 plugin check: confirm untrusted gate blocks execution safely
        if is_tier2:
            c2, o2, e2, ms2 = run_cmd(
                [bin_path, "-r", "--json", "--no-auto-install", 'semantic:"cat"', str(suite)],
                base_env,
            )
            blocked = (c2 != 0) and ("trust" in (o2 + e2).lower() or "untrusted" in (o2 + e2).lower())
            status = "PASS (Tier-2 trust-gated)" if blocked else "FAIL"
            results.append({
                "pack": pid, "runner": runner, "license": lic, "commercial_use": comm_safe,
                "size_mb": round(size_mb, 2), "sha256": sha_label,
                "sha256_ok": True, "cold_ms": round(ms2, 1), "warm_ms": None,
                "sample": f"Blocked by untrusted-plugin gate (exit={c2}) until `picgrep trust`",
                "issues": [] if blocked else [f"expected trust gate block, got code={c2}: {(o2 + e2)[:200]}"],
                "status": status,
            })
            print(f"    {status}", flush=True)
            continue

        query, extra = pick_query_for_pack(pid, runner, role)
        cmd_base = [bin_path, "-r", "--json", "--explain", "--no-auto-install"] + extra + [query, str(suite)]

        # Cold run
        c_cold, o_cold, e_cold, wall_cold = run_cmd(cmd_base, base_env, timeout=300)
        if c_cold not in (0, 1):
            print(f"    FAIL cold (exit={c_cold}): {e_cold[:260]}", flush=True)
            results.append({
                "pack": pid, "runner": runner, "license": lic, "commercial_use": comm_safe,
                "size_mb": round(size_mb, 2), "sha256": sha_label,
                "sha256_ok": True, "cold_ms": round(wall_cold, 1), "warm_ms": None,
                "sample": e_cold.strip()[:220], "issues": [f"cold exit {c_cold}: {e_cold.strip()[:220]}"], "status": "FAIL",
            })
            continue

        cold_matches = json.loads(o_cold) if o_cold.strip() else []
        cold_stats = parse_explain_stats(e_cold)
        cold_ms = round(cold_stats.get("elapsed_ms", wall_cold), 1)
        sample, issues = summarize_output(pid, runner, cold_matches, cold_stats.get("total_scanned", 9))

        # Warm run (2nd run hitting SQLite WAL cache)
        c_warm, o_warm, e_warm, wall_warm = run_cmd(cmd_base, base_env, timeout=120)
        warm_ms = None
        if c_warm in (0, 1):
            warm_stats = parse_explain_stats(e_warm)
            warm_ms = round(warm_stats.get("elapsed_ms", wall_warm), 1)
            if warm_stats.get("cache_misses", 0) > 0:
                issues.append(f"warm cache_misses={warm_stats.get('cache_misses')}")
        else:
            issues.append(f"warm exit {c_warm}: {e_warm[:160]}")

        # Extra CLIP / SigLIP2 checks: prompt contrast + zero vision calls on new prompt!
        if runner in ("onnx-clip", "onnx-siglip"):
            q2 = 'clip:"แมวสองตัวนอนบนโซฟา"' if runner == "onnx-siglip" else 'clip:"red sports car on highway"'
            c_new, o_new, e_new, _ = run_cmd(
                [bin_path, "-r", "--json", "--explain", "--no-auto-install", "--top", "3", q2, str(suite)],
                base_env,
                timeout=120,
            )
            if c_new in (0, 1):
                ns = parse_explain_stats(e_new)
                if ns.get("cache_hits", 0) == 0:
                    issues.append("2nd open-vocab prompt did not hit cached vision embeddings")
                sample += f" | 2nd-prompt cache_hits={ns.get('cache_hits', 0)}"
            else:
                issues.append(f"2nd prompt failed: {e_new[:160]}")

        # Extra face/emotion crop enricher check paired with yolo/coco (`happy:person` / `neutral:person`)
        if pid == "face/emotion":
            install_with_retry(bin_path, "yolo/coco", base_env)
            c_enr, o_enr, e_enr, _ = run_cmd(
                [bin_path, "-r", "--json", "--no-auto-install", "happy:person | neutral:person | sad:person | angry:person | surprise:person", str(suite)],
                base_env,
                timeout=180,
            )
            if c_enr not in (0, 1):
                issues.append(f"crop enricher query failed: {e_enr[:160]}")
            else:
                ed = json.loads(o_enr) if o_enr.strip() else []
                enr_attrs = []
                for m in ed[:2]:
                    fn = Path(m.get("path", "")).name
                    dets = (m.get("outputs") or {}).get("yolo/coco", {}).get("detections") or []
                    a = [f'{d["label"]}[{",".join(d.get("attrs", [])[:2])}]' for d in dets if d.get("attrs")][:2]
                    if a:
                        enr_attrs.append(f"{fn}: {', '.join(a)}")
                sample = f"crop-enrich matches={len(ed)}" + (f" ({'; '.join(enr_attrs)})" if enr_attrs else "")

        # OCR accuracy check: must actually read Error 500 or INV-202601 from 06_ui_error_invoice.png
        if runner == "onnx-ocr":
            if len(cold_matches) < 1:
                issues.append("OCR failed to match Error 500 / INV-202601 on rendered UI image")

        status = "PASS" if not issues else "WARN/FAIL"
        print(f"    {status} | cold={cold_ms}ms warm={warm_ms}ms | {sample[:140]}", flush=True)
        if issues:
            print(f"    ISSUES: {issues}", flush=True)

        results.append({
            "pack": pid,
            "runner": runner,
            "license": lic,
            "commercial_use": comm_safe,
            "size_mb": round(size_mb, 2),
            "sha256": sha_label,
            "sha256_ok": True,
            "cold_ms": cold_ms,
            "warm_ms": warm_ms,
            "sample": sample,
            "issues": issues,
            "status": status,
        })

    report = {
        "bundles": bundle_results,
        "packs": results,
        "passed": sum(1 for r in results if r["status"].startswith("PASS")),
        "total": len(results),
    }
    report_path = base_dir / "smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReport written to {report_path} ({report['passed']}/{report['total']} passed)")
    code, problems = verdict(results, bundle_results)
    for problem in problems:
        print(f"PROBLEM: {problem}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
