#!/usr/bin/env python3
"""Run a picgrep image the way an MCP client does: with the arguments from server.json.

Usage: python3 scripts/smoke_mcp_container.py <image>

Mounts a folder with one picture, asks the server over stdio to search it, and expects one result.
"""

import json
import pathlib
import subprocess
import sys
import tempfile

from smoke_archive import checkerboard

ROOT = pathlib.Path(__file__).resolve().parent.parent


def runtime_arguments(server, values):
    """Turns runtimeArguments into docker options, as an MCP client does."""
    out = []
    for argument in server["packages"][0]["runtimeArguments"]:
        value = argument["value"]
        for name, variable in argument.get("variables", {}).items():
            if variable.get("isRequired") and name not in values:
                raise SystemExit(f"error: no test value for {name}")
            value = value.replace("{" + name + "}", values.get(name, ""))
        out += [argument["name"], value]
    return out


def main():
    image = sys.argv[1]
    server = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    requests = [
        {
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "picgrep-smoke", "version": "1"},
            },
        },
        {"method": "notifications/initialized"},
        {
            "id": 2,
            "method": "tools/call",
            # Needs no model, so the container may stay offline.
            "params": {"name": "picgrep_search", "arguments": {"query": "-blur", "paths": ["/data"]}},
        },
    ]
    with tempfile.TemporaryDirectory() as images:
        folder = pathlib.Path(images)
        folder.chmod(0o755)
        (folder / "sharp.png").write_bytes(checkerboard((240, 240, 240), (20, 20, 20)))
        command = ["docker", "run", "-i", "--rm", "--network", "none"]
        command += [*runtime_arguments(server, {"images_dir": images}), image]
        print("$", *command, flush=True)
        done = subprocess.run(
            command,
            input="".join(json.dumps({"jsonrpc": "2.0", **request}) + "\n" for request in requests),
            stdout=subprocess.PIPE,
            text=True,
            timeout=120,
        )
    print(done.stdout)
    replies = {reply.get("id"): reply for reply in map(json.loads, done.stdout.splitlines())}
    result = replies[2]["result"]
    found = json.loads(result["content"][0]["text"])
    if result.get("isError") or found["total_scanned"] != 1 or found["total_matched"] != 1:
        raise SystemExit("error: the server did not find the one picture in the mounted folder")
    print("OK: the server sees the mounted folder.")


if __name__ == "__main__":
    main()
