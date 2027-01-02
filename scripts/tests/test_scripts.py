"""Tests for the Python scripts and the rules that the release files must keep.

Run with: python3 -m unittest discover -s scripts/tests
"""

import contextlib
import hashlib
import importlib
import io
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

check_skills = importlib.import_module("check_skills")
package_release = importlib.import_module("package_release")
smoke_all_packs = importlib.import_module("smoke_all_packs")
smoke_mcp_container = importlib.import_module("smoke_mcp_container")
sync_version = importlib.import_module("sync_version")
update_packaging = importlib.import_module("update_packaging")

LICENCE = b"MIT License\n\nPermission is hereby granted, free of charge\n"


class TempDirTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = pathlib.Path(folder.name)

    def write(self, name, text):
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
        return path


class SyncVersion(TempDirTest):
    def setUp(self):
        super().setUp()
        paths = {path for path, _, _ in sync_version.targets(ROOT)} | {"Formula/picgrep.rb", "packaging/scoop/picgrep.json"}
        for path in paths:
            self.write(path, (ROOT / path).read_bytes())

    def test_set_changes_every_file(self):
        sync_version.set_version(self.dir, "7.8.9")
        self.assertEqual(sync_version.check(self.dir), [])
        lock = (self.dir / "Cargo.lock").read_text(encoding="utf-8")
        members = len(list((ROOT / "crates").iterdir()))
        self.assertEqual(len(re.findall(r'^name = "picgrep-[^"]+"\nversion = "7\.8\.9"', lock, re.M)), members)
        self.assertEqual(json.loads((self.dir / "server.json").read_text("utf-8"))["packages"][0]["identifier"], "ghcr.io/sunmodza/picgrep:7.8.9")

    def test_set_repairs_a_file_that_drifted(self):
        text = (self.dir / "CITATION.cff").read_text(encoding="utf-8")
        self.write("CITATION.cff", re.sub(r'^version: "[^"]+"', 'version: "0.0.1"', text, flags=re.M))
        self.assertIn("CITATION.cff: has 0.0.1", sync_version.check(self.dir)[0])
        sync_version.set_version(self.dir, "7.8.9")
        self.assertEqual(sync_version.check(self.dir), [])

    def test_a_missing_line_changes_nothing(self):
        self.write("package.json", "{}")
        before = (self.dir / "Cargo.toml").read_bytes()
        with self.assertRaises(SystemExit):
            sync_version.set_version(self.dir, "7.8.9")
        self.assertEqual((self.dir / "Cargo.toml").read_bytes(), before)

    def test_a_version_in_an_issue_form_is_reported(self):
        self.write(".github/ISSUE_TEMPLATE/bug.yml", "placeholder: picgrep 0.3.4\n")
        self.assertIn("X.Y.Z", sync_version.check(self.dir)[0])

    def test_formula_and_scoop_must_agree(self):
        text = (self.dir / "packaging/scoop/picgrep.json").read_text(encoding="utf-8")
        self.write("packaging/scoop/picgrep.json", re.sub(r"/v[0-9.]+/", "/v0.0.1/", text))
        self.assertIn("Formula/picgrep.rb", sync_version.check(self.dir)[0])


class UpdatePackaging(TempDirTest):
    def run_script(self, sums):
        formula = self.write("picgrep.rb", (ROOT / "Formula/picgrep.rb").read_bytes())
        scoop = self.write("picgrep.json", (ROOT / "packaging/scoop/picgrep.json").read_bytes())
        pkgbuild = self.write("PKGBUILD", re.sub(rb"\npkgrel=\d+", b"\npkgrel=3", (ROOT / "packaging/aur/PKGBUILD").read_bytes()))
        argv = ["update_packaging.py", "v7.8.9", str(self.write("SHA256SUMS.txt", sums))]
        with mock.patch.multiple(update_packaging, FORMULA=formula, SCOOP=scoop, PKGBUILD=pkgbuild), mock.patch.object(sys, "argv", argv):
            update_packaging.main()
        return formula.read_text(encoding="utf-8"), json.loads(scoop.read_text(encoding="utf-8")), pkgbuild.read_text(encoding="utf-8")

    def test_points_at_the_release(self):
        names = [package_release.archive_name(target) for target in package_release.TARGETS]
        digests = {name: hashlib.sha256(name.encode()).hexdigest() for name in names}
        formula, scoop, pkgbuild = self.run_script("".join(f"{digest}  {name}\n" for name, digest in digests.items()))
        found = dict(re.findall(r'url "[^"]+/v7\.8\.9/([^"/]+)"\s+sha256 "([0-9a-f]{64})"', formula))
        windows = scoop["architecture"]["64bit"]
        self.assertTrue(windows["url"].endswith("/v7.8.9/picgrep-x86_64-pc-windows-msvc.zip"))
        found["picgrep-x86_64-pc-windows-msvc.zip"] = windows["hash"]
        self.assertEqual(found, digests)
        self.assertEqual(scoop["version"], "7.8.9")
        self.assertIn("\npkgver=7.8.9\npkgrel=1\n", pkgbuild)
        self.assertIn(f"\nsha256sums=('{digests['picgrep-x86_64-unknown-linux-gnu.tar.gz']}')\n", pkgbuild)

    def test_a_missing_archive_is_an_error(self):
        with self.assertRaisesRegex(SystemExit, "no checksum for .*darwin"):
            self.run_script("0" * 64 + "  picgrep-x86_64-pc-windows-msvc.zip\n")

    def test_linux_formula_is_limited_to_x86_64(self):
        linux = re.search(r"on_linux do\n(.*?)\n  end", (ROOT / "Formula/picgrep.rb").read_text("utf-8"), re.S)[1]
        self.assertIn("depends_on arch: :x86_64", linux)


class PackageRelease(TempDirTest):
    def fake_runtime(self, target, licence=LICENCE):
        """An ONNX Runtime package with the real layout, and TARGETS changed to expect it."""
        package, _, libraries = package_release.TARGETS[target]
        top = re.sub(r"\.(tgz|zip)$", "", package)
        files = {f"{top}/lib/{name}": name.encode() for name in libraries}
        files.update({f"{top}/LICENSE": licence, f"{top}/ThirdPartyNotices.txt": b"notices"})
        files[f"{top}/lib/debug.dSYM/Contents/{next(iter(libraries))}"] = b"debug file"
        cache = self.dir / "cache"
        cache.mkdir(exist_ok=True)
        package_release.write_archive(cache / package, {name: (data, 0o644) for name, data in files.items()})
        entry = (package, package_release.sha256(cache / package), libraries)
        return cache, mock.patch.dict(package_release.TARGETS, {target: entry})

    def pack(self, target, **runtime):
        cache, patched = self.fake_runtime(target, **runtime)
        argv = ["package_release.py", "pack", "--target", target, "--out", str(self.dir / "dist"), "--cache", str(cache)]
        argv += ["--binary", str(self.write("built", b"binary"))]
        with patched, contextlib.chdir(ROOT), mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            with mock.patch.object(package_release, "crate_list", return_value=["- serde 1.0.0 (MIT)"]):
                package_release.main()
        return self.dir / "dist" / package_release.archive_name(target)

    def test_unix_archive(self):
        with tarfile.open(self.pack("aarch64-apple-darwin")) as bundle:
            self.assertEqual(bundle.extractfile("libonnxruntime.dylib").read(), b"libonnxruntime.1.20.1.dylib")
            self.assertEqual(bundle.getmember("picgrep").mode, 0o755)
            self.assert_notices(bundle.extractfile("THIRD_PARTY_NOTICES.txt").read())

    def test_windows_archive(self):
        with zipfile.ZipFile(self.pack("x86_64-pc-windows-msvc")) as bundle:
            expected = {"picgrep.exe", "onnxruntime.dll", "onnxruntime_providers_shared.dll", "LICENSE"}
            self.assertLessEqual(expected, set(bundle.namelist()))
            self.assert_notices(bundle.read("THIRD_PARTY_NOTICES.txt"))

    def assert_notices(self, text):
        self.assertIn(b"Permission is hereby granted", text)
        self.assertIn(b"- serde 1.0.0 (MIT)", text)

    def test_a_missing_licence_text_stops_the_build(self):
        with self.assertRaisesRegex(SystemExit, "licence"):
            self.pack("x86_64-unknown-linux-gnu", licence=b"see website")

    def test_a_changed_download_is_refused(self):
        target = "x86_64-unknown-linux-gnu"
        cache, _ = self.fake_runtime(target)
        with self.assertRaisesRegex(SystemExit, "SHA-256"):
            package_release.load_runtime(target, cache)

    def test_sums_need_exactly_the_four_archives(self):
        for target in package_release.TARGETS:
            self.write(f"artifacts/{package_release.archive_name(target)}", target)
        args = mock.Mock(dir=self.dir / "artifacts")
        with contextlib.redirect_stdout(io.StringIO()):
            package_release.sums(args)
            package_release.sums(args)
        lines = (args.dir / "SHA256SUMS.txt").read_text("ascii").splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(all(re.fullmatch(r"[0-9a-f]{64}  picgrep-\S+", line) for line in lines))
        alias = self.write("artifacts/linux.x64.picgrep.tar.gz", "alias")
        with self.assertRaises(SystemExit):
            package_release.sums(args)
        alias.unlink()
        (args.dir / "picgrep-x86_64-pc-windows-msvc.zip").unlink()
        with self.assertRaises(SystemExit):
            package_release.sums(args)


class SmokeAllPacks(unittest.TestCase):
    PASSED = {"pack": "a/b", "status": "PASS (Tier-2 trust-gated)"}
    BUNDLE = {"bundle": "bundle/x", "missing": [], "ok": True}

    def test_verdict(self):
        self.assertEqual(smoke_all_packs.verdict([self.PASSED], [self.BUNDLE]), (0, []))
        self.assertEqual(smoke_all_packs.verdict([], [self.BUNDLE])[0], 1)
        self.assertEqual(smoke_all_packs.verdict([self.PASSED, {"pack": "c/d", "status": "WARN/FAIL"}], [])[0], 1)
        code, problems = smoke_all_packs.verdict([self.PASSED], [{"bundle": "bundle/y", "missing": ["no/pack"], "ok": False}])
        self.assertEqual((code, problems), (1, ["bundle bundle/y: missing no/pack"]))

    def test_a_pose_pack_without_any_pose_attribute_is_a_problem(self):
        person = {"label": "person", "conf": 0.9, "box": [0.1, 0.1, 0.5, 0.9], "attrs": []}

        def issues(pack, *attrs):
            outputs = {pack: {"detections": [person, {**person, "attrs": list(attrs)}]}}
            return smoke_all_packs.summarize_output(pack, "", [{"path": "a.jpg", "outputs": outputs}], 1)[1]

        self.assertEqual(issues("pose/yolo", "standing"), [])
        self.assertEqual(issues("yolo/coco"), [])
        self.assertEqual(len(issues("pose/yolo")), 1)

    def test_defaults_are_not_one_developers_folders(self):
        args = smoke_all_packs.parse_args([])
        self.assertTrue(pathlib.Path(args.bin).is_relative_to(ROOT))
        for folder in (args.images, args.home):
            self.assertTrue(pathlib.Path(folder).is_relative_to(pathlib.Path.home()))
        for script in (ROOT / "scripts").glob("*"):
            if script.is_file():
                self.assertNotRegex(script.read_text("utf-8"), r"(?i)[a-z]:[\\/]users[\\/]")


class CheckSkills(TempDirTest):
    def test_reports_every_kind_of_difference(self):
        for folder in [check_skills.SOURCE, *check_skills.COPIES]:
            self.write(f"{folder}/SKILL.md", "text\n")
        self.assertEqual(check_skills.differences(self.dir), [])
        first, second = check_skills.COPIES
        self.write(f"{first}/SKILL.md", "text\r\n")
        self.assertEqual(check_skills.differences(self.dir), [])
        self.write(f"{first}/SKILL.md", "other\n")
        self.write(f"{second}/extra.md", "extra\n")
        self.assertEqual(len(check_skills.differences(self.dir)), 2)


class ReleaseFiles(unittest.TestCase):
    """Rules that are easy to lose in a later edit."""

    @staticmethod
    def workflow(name):
        return (ROOT / ".github/workflows" / name).read_text(encoding="utf-8")

    def test_actions_are_pinned_to_commits(self):
        for path in (ROOT / ".github/workflows").glob("*.yml"):
            for used in re.findall(r"uses:\s*(\S+)", path.read_text(encoding="utf-8")):
                self.assertRegex(used, r"^(\./|[\w./-]+@[0-9a-f]{40}$)", path.name)

    def test_only_push_runs_of_this_repository_release(self):
        prepare = self.workflow("release.yml").split("\n  prepare:")[1].split("\n  build:")[0]
        self.assertIn("workflow_run.event == 'push'", prepare)
        self.assertIn("workflow_run.head_repository.full_name == github.repository", prepare)

    def test_build_has_no_write_permission(self):
        self.assertNotIn(": write", self.workflow("build.yml"))
        self.assertNotIn(": write", self.workflow("release.yml").split("\njobs:")[0])

    def test_inputs_reach_scripts_through_the_environment(self):
        for path in (ROOT / ".github/workflows").glob("*.yml"):
            for block in re.findall(r"^( +)(?:- )?run: (.*(?:\n\1 +.*|\n(?=\n))*)", path.read_text(encoding="utf-8"), re.M):
                self.assertNotRegex(block[1], r"\$\{\{\s*(inputs|github\.event)\b", path.name)

    def test_image_checks_the_archive(self):
        self.assertIn("sha256sum -c", (ROOT / "Dockerfile").read_text("utf-8"))

    def test_server_json_mounts_images_and_model_store(self):
        server = json.loads((ROOT / "server.json").read_text("utf-8"))
        options = smoke_mcp_container.runtime_arguments(server, {"images_dir": "/home/me/photos"})
        image_mount, store_mount = options[1::2]
        self.assertEqual(options[::2], ["--mount", "--mount"])
        self.assertEqual(image_mount, "type=bind,src=/home/me/photos,dst=/data,readonly")
        store = re.search(r"PICGREP_HOME=(\S+)", (ROOT / "Dockerfile").read_text("utf-8"))[1]
        self.assertTrue(store_mount.startswith("type=volume,src=") and store_mount.endswith(f",dst={store}"))

    @unittest.skipUnless(shutil.which("git") and (ROOT / ".git").exists(), "needs a git checkout")
    def test_scripts_are_executable(self):
        listed = subprocess.run(["git", "ls-files", "-s", "scripts/*.sh"], cwd=ROOT, capture_output=True, text=True)
        if listed.returncode == 0:
            for line in listed.stdout.splitlines():
                self.assertTrue(line.startswith("100755"), line)


if __name__ == "__main__":
    unittest.main()
