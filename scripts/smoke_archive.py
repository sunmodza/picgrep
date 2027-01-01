#!/usr/bin/env python3
"""Start the picgrep from a release archive and run one real ONNX model with the bundled runtime.

Usage: python3 scripts/smoke_archive.py <archive> [--version 1.2.3]

Runs without the network. Must stay compatible with Python 3.6, the system Python of the old
Linux container in scripts/build_linux.sh.
"""

import argparse
import os
import pathlib
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile
import zlib

ORT_LIBRARIES = ("libonnxruntime.so", "libonnxruntime.dylib", "onnxruntime.dll")


def png(width, height, pixel):
    """A PNG file as bytes. pixel(x, y) returns (r, g, b)."""

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\0" + bytes(v for x in range(width) for v in pixel(x, y)) for y in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def checkerboard(light, dark):
    """A sharp 320x320 picture: `-blur` matches it."""
    return png(320, 320, lambda x, y: light if (x // 20 + y // 20) % 2 else dark)


def mean_color_model():
    """An ONNX classifier with one node: the mean of each color channel is the score of its tag."""

    def varint(number):
        out = b""
        while number > 127:
            out += bytes([number & 127 | 128])
            number >>= 7
        return out + bytes([number])

    def number(field, value):
        return varint(field << 3) + varint(value)

    def data(field, value):
        value = value.encode() if isinstance(value, str) else value
        return varint(field << 3 | 2) + varint(len(value)) + value

    def tensor(name, *dims):
        shape = b"".join(data(1, data(2, d) if isinstance(d, str) else number(1, d)) for d in dims)
        return data(1, name) + data(2, data(1, number(1, 1) + data(2, shape)))

    axes = data(1, "axes") + number(8, 2) + number(8, 3) + number(20, 7)
    keepdims = data(1, "keepdims") + number(3, 0) + number(20, 2)
    node = data(1, "image") + data(2, "scores") + data(4, "ReduceMean") + data(5, axes) + data(5, keepdims)
    image = tensor("image", 1, 3, "height", "width")
    graph = data(1, node) + data(2, "mean_color") + data(11, image) + data(12, tensor("scores", 1, 3))
    return number(1, 8) + data(7, graph) + data(8, data(1, "") + number(2, 13))


def show(text):
    """Prints without failing on a Windows console that cannot encode every character."""
    print(text.encode("ascii", "backslashreplace").decode(), flush=True)


def run(command, env, expected=(0,)):
    done = subprocess.run(
        [str(part) for part in command], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300
    )
    stdout, stderr = done.stdout.decode("utf-8", "replace"), done.stderr.decode("utf-8", "replace")
    show("$ picgrep " + " ".join(str(part) for part in command[1:]))
    show((stdout + stderr).rstrip())
    if done.returncode not in expected:
        raise SystemExit("error: exit code {}, expected {}".format(done.returncode, expected))
    return stdout


def extract(archive, folder):
    if archive.suffix == ".zip":
        with zipfile.ZipFile(str(archive)) as bundle:
            bundle.extractall(str(folder))
    else:
        with tarfile.open(str(archive)) as bundle:
            bundle.extractall(str(folder))


def smoke(archive, version):
    with tempfile.TemporaryDirectory(prefix="picgrep-smoke-") as tmp:
        root = pathlib.Path(tmp).resolve()
        app, photos = root / "app", root / "photos"
        photos.mkdir()
        extract(archive, app)
        binary = app / ("picgrep.exe" if (app / "picgrep.exe").is_file() else "picgrep")
        env = {k: v for k, v in os.environ.items() if k != "ORT_DYLIB_PATH" and not k.startswith("PICGREP_")}
        env["PICGREP_HOME"] = str(root / "home")

        reported = run([binary, "--version"], env).split()
        if version and reported[-1] != version:
            raise SystemExit("error: the binary reports {}, expected {}".format(reported, version))

        # The library next to the binary must be the one that loads, not one installed on the machine.
        library = [name for name in ORT_LIBRARIES if (app / name).is_file()]
        doctor = run([binary, "doctor"], env)
        if len(library) != 1 or os.path.join("app", library[0]) not in doctor:
            raise SystemExit("error: picgrep does not use the bundled ONNX Runtime")

        (photos / "red.png").write_bytes(checkerboard((250, 20, 20), (190, 10, 10)))
        (photos / "blue.png").write_bytes(checkerboard((20, 20, 250), (10, 10, 190)))
        model = root / "mean_color.onnx"
        model.write_bytes(mean_color_model())
        run(
            [binary, "pack", "add", "smoke/mean-color", "--from", model, "--role", "classifier"]
            + ["--runner", "onnx-classifier", "--tags", "reddish,greenish,bluish", "--license", "MIT"],
            env,
        )
        found = run([binary, "-l", "-r", "--no-auto-install", "reddish", photos], env).split("\n")
        if [pathlib.Path(line.strip()).name for line in found if line.strip()] != ["red.png"]:
            raise SystemExit("error: the model must match red.png only")
    print("OK: {}".format(archive.name))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive", type=pathlib.Path)
    parser.add_argument("--version", default="", help="version that `picgrep --version` must report")
    args = parser.parse_args()
    smoke(args.archive, args.version)


if __name__ == "__main__":
    sys.exit(main())
