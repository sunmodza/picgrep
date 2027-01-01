#!/usr/bin/env python3
"""Fail when the copies of the picgrep agent skill differ from each other.

skills/ is the source. The other folders exist because each agent looks in its own place.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = "skills/picgrep"
COPIES = [".agents/skills/picgrep", "claude-plugin/skills/picgrep"]


def read_tree(folder):
    return {
        path.relative_to(folder).as_posix(): path.read_bytes().replace(b"\r\n", b"\n")
        for path in folder.rglob("*")
        if path.is_file()
    }


def differences(root):
    source = read_tree(root / SOURCE)
    if "SKILL.md" not in source:
        return [f"{SOURCE}/SKILL.md is missing"]
    found = []
    for copy in COPIES:
        other = read_tree(root / copy)
        found += [
            f"{copy}/{name} differs from {SOURCE}/{name}"
            for name in sorted(source.keys() | other.keys())
            if source.get(name) != other.get(name)
        ]
    return found


def main():
    found = differences(ROOT)
    for line in found:
        print(f"error: {line}", file=sys.stderr)
    if found:
        print(f"Copy {SOURCE} over the other folders.", file=sys.stderr)
        return 1
    print("All skill copies are identical.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
