#!/usr/bin/env python3
"""Point the Homebrew formula, the Scoop manifest and the AUR PKGBUILD at a published release.

Usage: python3 scripts/update_packaging.py <version> <SHA256SUMS.txt>
"""

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
FORMULA = ROOT / "Formula" / "picgrep.rb"
SCOOP = ROOT / "packaging" / "scoop" / "picgrep.json"
PKGBUILD = ROOT / "packaging" / "aur" / "PKGBUILD"
RELEASES = "https://github.com/sunmodza/picgrep/releases/download"
ARCHIVE = "picgrep-x86_64-pc-windows-msvc.zip"
LINUX_ARCHIVE = "picgrep-x86_64-unknown-linux-gnu.tar.gz"


def main() -> None:
    version = sys.argv[1].removeprefix("v")
    lines = pathlib.Path(sys.argv[2]).read_text(encoding="utf-8").splitlines()
    sums = {name.lstrip("*"): digest for digest, name in (line.split() for line in lines if line.strip())}

    formula = FORMULA.read_text(encoding="utf-8")
    missing = [name for name in [*re.findall(r'url "[^"]+/(picgrep-[^"/]+)"', formula), ARCHIVE, LINUX_ARCHIVE] if name not in sums]
    if missing:
        sys.exit(f"no checksum for {', '.join(missing)}")
    formula = re.sub(r'^(  version )"[^"]+"', rf'\g<1>"{version}"', formula, flags=re.M)
    formula, count = re.subn(
        r'url "[^"]+/(picgrep-[^"/]+)"(\n\s*)sha256 "[^"]*"',
        lambda m: f'url "{RELEASES}/v{version}/{m[1]}"{m[2]}sha256 "{sums[m[1]]}"',
        formula,
    )
    if count != 3:
        sys.exit(f"expected 3 downloads in {FORMULA.name}, found {count}")
    FORMULA.write_text(formula, encoding="utf-8")

    scoop = json.loads(SCOOP.read_text(encoding="utf-8"))
    scoop["version"] = version
    scoop["architecture"]["64bit"] = {"url": f"{RELEASES}/v{version}/{ARCHIVE}", "hash": sums[ARCHIVE]}
    SCOOP.write_text(json.dumps(scoop, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    pkgbuild = PKGBUILD.read_text(encoding="utf-8")
    if f"\npkgver={version}\n" not in pkgbuild:  # pkgrel counts the changes within one version
        pkgbuild = re.sub(r"^pkgver=.*$", f"pkgver={version}", pkgbuild, flags=re.M)
        pkgbuild = re.sub(r"^pkgrel=.*$", "pkgrel=1", pkgbuild, flags=re.M)
    pkgbuild, pkg_count = re.subn(
        r"^(sha256sums=\(')[0-9a-f]{64}('\))$",
        rf"\g<1>{sums[LINUX_ARCHIVE]}\g<2>",
        pkgbuild,
        flags=re.M,
    )
    if pkg_count != 1:
        sys.exit(f"expected 1 sha256sums line in {PKGBUILD.name}, found {pkg_count}")
    PKGBUILD.write_text(pkgbuild, encoding="utf-8")


if __name__ == "__main__":
    main()
