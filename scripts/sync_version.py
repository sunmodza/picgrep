#!/usr/bin/env python3
"""Keep the release version identical in every file that repeats it.

Cargo.toml is the source of truth.

Usage:
    python3 scripts/sync_version.py --check         fail when a file disagrees with Cargo.toml
    python3 scripts/sync_version.py --set 1.2.3     write a new version everywhere

Both fail when a file no longer has the expected line, so a renamed field cannot drift unnoticed.
"""

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERSION = r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?"
# Every pattern captures the text around the version in groups 1 and 3.
JSON_FIELD = rf'("version":\s*")({VERSION})(")'

# path, pattern, every match instead of only the first
FILES = [
    ("Cargo.toml", rf'^(version = ")({VERSION})(")', False),
    ("Cargo.lock", rf'^(name = "picgrep-[^"]+"\nversion = ")({VERSION})(")', True),
    ("Dockerfile", rf"^(ARG VERSION=)({VERSION})()$", False),
    ("CITATION.cff", rf'^(version: ")({VERSION})(")', False),
    ("server.json", JSON_FIELD, False),
    ("server.json", rf"(ghcr\.io/sunmodza/picgrep:)({VERSION})()", True),
    ("package.json", JSON_FIELD, False),
    ("gemini-extension.json", JSON_FIELD, False),
    (".claude-plugin/plugin.json", JSON_FIELD, False),
    (".claude-plugin/marketplace.json", JSON_FIELD, False),
    ("claude-plugin/.claude-plugin/plugin.json", JSON_FIELD, False),
    ("website/data/catalog.js", JSON_FIELD, False),
    ("website/index.html", rf'("softwareVersion":\s*")({VERSION})(")', False),
]
# The website header: every page that has the badge must match.
BADGE = "brand-ver"
BADGE_PATTERN = rf'(class="brand-ver"[^>]*>\s*v)({VERSION})()'


def targets(root):
    yield from FILES
    for page in sorted((root / "website").glob("*.html")):
        if BADGE in page.read_text(encoding="utf-8"):
            yield page.relative_to(root).as_posix(), BADGE_PATTERN, False


def read_version(root):
    match = re.search(rf'^version = "({VERSION})"', (root / "Cargo.toml").read_text(encoding="utf-8"), re.M)
    if not match:
        raise SystemExit("error: no version found in Cargo.toml")
    return match[1]


def find(root, path, pattern, every):
    text = (root / path).read_text(encoding="utf-8")
    matches = list(re.finditer(pattern, text, re.M))
    return text, matches if every else matches[:1]


def check(root):
    """Returns a list of problems, empty when everything agrees."""
    version = read_version(root)
    problems = []
    for path, pattern, every in targets(root):
        if not (root / path).is_file():
            problems.append(f"{path}: file not found")
            continue
        _, matches = find(root, path, pattern, every)
        if not matches:
            problems.append(f"{path}: no version found with {pattern}")
        problems += [f"{path}: has {m[2]}, Cargo.toml has {version}" for m in matches if m[2] != version]

    # Homebrew and Scoop follow after a release, so they may lag behind Cargo.toml, but never differ.
    formula_text = (root / "Formula/picgrep.rb").read_text(encoding="utf-8")
    formula = set(re.findall(rf'^  version "({VERSION})"|/download/v({VERSION})/', formula_text, re.M))
    formula = {a or b for a, b in formula}
    scoop_text = (root / "packaging/scoop/picgrep.json").read_text(encoding="utf-8")
    scoop = {json.loads(scoop_text)["version"], *re.findall(rf"/download/v({VERSION})/", scoop_text)}
    if len(formula | scoop) != 1:
        problems.append(f"Formula/picgrep.rb has {sorted(formula)}, packaging/scoop/picgrep.json has {sorted(scoop)}")

    for form in sorted((root / ".github/ISSUE_TEMPLATE").glob("*.yml")):
        for number in re.findall(rf"picgrep v?({VERSION})", form.read_text(encoding="utf-8")):
            problems.append(f"{form.relative_to(root).as_posix()}: names version {number}, use X.Y.Z")
    return problems


def set_version(root, new):
    if not re.fullmatch(VERSION, new):
        raise SystemExit(f"error: not a version: {new}")
    missing = [path for path, pattern, every in targets(root) if not find(root, path, pattern, every)[1]]
    if missing:
        raise SystemExit(f"error: no version found in {', '.join(missing)}; nothing was changed")
    for path, pattern, every in targets(root):
        text, _ = find(root, path, pattern, every)
        updated = re.sub(pattern, rf"\g<1>{new}\g<3>", text, count=0 if every else 1, flags=re.M)
        # Bytes, so that Windows does not turn the line ends into CRLF.
        (root / path).write_bytes(updated.encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--set", metavar="VERSION")
    parser.add_argument("--root", type=pathlib.Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.set:
        set_version(args.root, args.set)
    problems = check(args.root)
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"All files agree on version {read_version(args.root)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
