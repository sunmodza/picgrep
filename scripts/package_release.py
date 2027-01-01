#!/usr/bin/env python3
"""Pack a built picgrep binary with ONNX Runtime and the licence notices.

Usage (from the root of the source tree):
    python3 scripts/package_release.py pack --target x86_64-unknown-linux-gnu --binary target/.../picgrep --out dist
    python3 scripts/package_release.py runtime --target x86_64-unknown-linux-gnu --out ort     (library only, for tests)
    python3 scripts/package_release.py sums dist     (after all archives are there: writes SHA256SUMS.txt)

Each command prints the path of what it wrote.
"""

import argparse
import hashlib
import io
import json
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile

ORT_VERSION = "1.20.1"
ORT_URL = "https://github.com/microsoft/onnxruntime/releases/download"
LICENSE_TEXT = "Permission is hereby granted"

# ORT package, its SHA-256, and the libraries to ship: name in the package -> name in our archive.
TARGETS = {
    "x86_64-unknown-linux-gnu": (
        "onnxruntime-linux-x64-1.20.1.tgz",
        "67db4dc1561f1e3fd42e619575c82c601ef89849afc7ea85a003abbac1a1a105",
        {"libonnxruntime.so.1.20.1": "libonnxruntime.so"},
    ),
    "aarch64-apple-darwin": (
        "onnxruntime-osx-arm64-1.20.1.tgz",
        "b678fc3c2354c771fea4fba420edeccfba205140088334df801e7fc40e83a57a",
        {"libonnxruntime.1.20.1.dylib": "libonnxruntime.dylib"},
    ),
    "x86_64-apple-darwin": (
        "onnxruntime-osx-x86_64-1.20.1.tgz",
        "0f73006813af2a1a5d1723ed7dfb694fc629d15037124081bb61b7bf7d99fc78",
        {"libonnxruntime.1.20.1.dylib": "libonnxruntime.dylib"},
    ),
    "x86_64-pc-windows-msvc": (
        "onnxruntime-win-x64-1.20.1.zip",
        "78d447051e48bd2e1e778bba378bec4ece11191c9e538cf7b2c4a4565e8f5581",
        {"onnxruntime.dll": "onnxruntime.dll", "onnxruntime_providers_shared.dll": "onnxruntime_providers_shared.dll"},
    ),
}


def archive_name(target):
    return f"picgrep-{target}.{'zip' if 'windows' in target else 'tar.gz'}"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_members(archive, names):
    """Returns the bytes of the named files. Only exact paths, so a debug copy elsewhere is never picked."""
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as bundle:
            return [bundle.read(name) for name in names]
    with tarfile.open(archive) as bundle:
        return [bundle.extractfile(name).read() for name in names]


def load_runtime(target, download_dir):
    """Downloads and verifies ONNX Runtime. Returns {file name in our archive: bytes}, licence, notices."""
    package, expected, libraries = TARGETS[target]
    archive = download_dir / package
    if not archive.is_file():
        url = f"{ORT_URL}/v{ORT_VERSION}/{package}"
        subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", str(archive), url], check=True)
    actual = sha256(archive)
    if actual != expected:
        raise SystemExit(f"error: {package} has SHA-256 {actual}, expected {expected}")
    top = package.replace(".tgz", "").replace(".zip", "")
    names = [f"{top}/lib/{name}" for name in libraries] + [f"{top}/LICENSE", f"{top}/ThirdPartyNotices.txt"]
    *data, licence, notices = read_members(archive, names)
    return dict(zip(libraries.values(), data)), licence.decode("utf-8-sig"), notices


def crate_list(source):
    metadata = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--locked"], cwd=source, check=True, stdout=subprocess.PIPE
    )
    packages = json.loads(metadata.stdout.decode("utf-8"))["packages"]
    return sorted({f"- {p['name']} {p['version']} ({p.get('license') or 'see repository'})" for p in packages})


def notices_text(licence, crates):
    if LICENSE_TEXT not in licence:
        raise SystemExit("error: the ONNX Runtime licence text is missing")
    lines = [
        "picgrep Third-Party Notices",
        "===========================",
        "",
        f"Bundled ONNX Runtime v{ORT_VERSION} (MIT License - Copyright (c) Microsoft Corporation)",
        "Components inside ONNX Runtime: see ONNXRUNTIME_THIRD_PARTY_NOTICES.txt",
        "",
        licence.strip(),
        "",
        "Rust Crate Dependencies:",
        *crates,
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def write_archive(path, files):
    """files: {name: (bytes, mode)}. Everything sits at the root of the archive."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as bundle:
            for name, (data, _) in files.items():
                bundle.writestr(name, data)
        return
    with tarfile.open(path, "w:gz") as bundle:
        for name, (data, mode) in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            entry.mode = mode
            entry.mtime = int(time.time())
            bundle.addfile(entry, io.BytesIO(data))


def pack(args):
    binary = "picgrep.exe" if "windows" in args.target else "picgrep"
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        libraries, licence, ort_notices = load_runtime(args.target, args.cache or pathlib.Path(tmp))
    files = {binary: (args.binary.read_bytes(), 0o755)}
    files.update({name: (data, 0o755) for name, data in libraries.items()})
    files.update({name: (pathlib.Path(name).read_bytes(), 0o644) for name in ("LICENSE", "README.md", "CITATION.cff")})
    files["THIRD_PARTY_NOTICES.txt"] = (notices_text(licence, crate_list(".")), 0o644)
    files["ONNXRUNTIME_THIRD_PARTY_NOTICES.txt"] = (ort_notices, 0o644)
    path = args.out / archive_name(args.target)
    write_archive(path, files)
    print(path)


def runtime(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        libraries, _, _ = load_runtime(args.target, args.cache or pathlib.Path(tmp))
    for name, data in libraries.items():
        (args.out / name).write_bytes(data)
    print((args.out / next(iter(libraries))).resolve())


def sums(args):
    expected = sorted(archive_name(target) for target in TARGETS)
    # Gemini CLI takes an asset named <platform>.<arch>.* as the whole extension, so an extra file can
    # break `gemini extensions install`. Without one it uses the source archive, which is complete.
    found = sorted(path.name for path in args.dir.iterdir() if path.name != "SHA256SUMS.txt")
    if found != expected:
        raise SystemExit(f"error: expected exactly {expected}, found {found}")
    path = args.dir / "SHA256SUMS.txt"
    path.write_bytes("".join(f"{sha256(args.dir / name)}  {name}\n" for name in expected).encode("ascii"))
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for function in (pack, runtime):
        command = commands.add_parser(function.__name__)
        command.add_argument("--target", required=True, choices=sorted(TARGETS))
        command.add_argument("--out", required=True, type=pathlib.Path)
        command.add_argument("--cache", type=pathlib.Path, help="folder that may already hold the ONNX Runtime package")
        command.set_defaults(run=function)
        if function is pack:
            command.add_argument("--binary", required=True, type=pathlib.Path)
    command = commands.add_parser("sums")
    command.add_argument("dir", type=pathlib.Path)
    command.set_defaults(run=sums)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
