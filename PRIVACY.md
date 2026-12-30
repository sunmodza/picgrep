# Privacy & Data Handling

`picgrep` is designed from the ground up for **100% local, offline, read-only** visual search — suitable for sensitive codebases, QA screenshots, private datasets, and enterprise CI pipelines.

## Summary Guarantees

| Property | Guarantee |
|----------|-----------|
| **Data Leaves Your Machine?** | **Never.** All image decoding, quality/color heuristics, ONNX inference (YOLO, RapidOCR, CLIP), perceptual hashing, and SQLite WAL caching execute 100% locally on your CPU/GPU. |
| **Telemetry / Analytics** | **Zero.** `picgrep` contains no telemetry, crash reporting, analytics, or phone-home beacons. |
| **Filesystem Access** | **Strictly Read-Only on target image directories.** `picgrep` only writes to its own state directory (`PICGREP_HOME`, default `~/.picgrep/`) and any explicit output file you pass (e.g., `--contact-sheet out.jpg`). |
| **Network Access** | Only used when explicitly installing/updating model weights (`picgrep setup`, `picgrep install`, or first-run starter auto-install). Set `PICGREP_OFFLINE=1` or `--no-auto-install` to enforce **zero network traffic** in air-gapped sandboxes. |
| **Third-Party AI Services** | None by default. When invoked by an AI coding agent (Claude Code, Codex, Gemini CLI, Pi, Cursor) over CLI or `picgrep mcp`, only the tool outputs (`stdout` paths/JSON or an optional contact sheet you read) enter that agent's context under your agent provider's privacy policy. |
