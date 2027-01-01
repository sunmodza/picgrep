# Privacy & Data Handling

`picgrep` is designed from the ground up for **100% local, offline, read-only** visual search — suitable for sensitive codebases, QA screenshots, private datasets, and enterprise CI pipelines.

## Summary Guarantees

| Property | Guarantee |
|----------|-----------|
| **Data Leaves Your Machine?** | **Never.** All image decoding, quality/color heuristics, ONNX inference (YOLO, RapidOCR, CLIP), perceptual hashing, and SQLite WAL caching execute 100% locally on your CPU. |
| **Telemetry / Analytics** | **Zero.** `picgrep` contains no telemetry, crash reporting, analytics, or phone-home beacons. |
| **Filesystem Access** | **Strictly Read-Only on target image directories.** `picgrep` only writes to its own state directory (`PICGREP_HOME`, default `~/.picgrep/`) and any explicit output file you pass (e.g., `--contact-sheet out.jpg`). A contact sheet never replaces one of the searched photos. |
| **Network Access** | Only when you run `setup`, `install`, `pack add`, `update` or `registry add` with a Git URL, when a query installs a missing starter pack on first use, or when an agent calls the MCP tools `picgrep_install` or `picgrep_add_pack`. `PICGREP_OFFLINE=1` stops all of these downloads. `--no-auto-install` stops only the automatic install on first use. Installed packs work without a network. A Tier-2 plugin that you installed and trusted is your own program, and picgrep sends it the image paths at the address you gave, also when `PICGREP_OFFLINE` is set. |
| **Third-Party AI Services** | None by default. When invoked by an AI coding agent (Claude Code, Codex, Gemini CLI, Pi, Cursor) over CLI or `picgrep mcp`, only the tool outputs (`stdout` paths/JSON or an optional contact sheet you read) enter that agent's context under your agent provider's privacy policy. |
