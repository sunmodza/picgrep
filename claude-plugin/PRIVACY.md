# Privacy & Data Handling

`picgrep` is designed from the ground up for **100% local, offline, read-only** visual search — suitable for sensitive codebases, QA screenshots, private datasets, and enterprise CI pipelines.

## Summary Guarantees

| Property | Guarantee |
|----------|-----------|
| **Data Leaves Your Machine?** | **Never.** All image decoding, quality/color heuristics, ONNX inference (YOLO, RapidOCR, CLIP), perceptual hashing, and SQLite WAL caching execute 100% locally on your CPU/GPU. |
| **Telemetry / Analytics** | **Zero.** `picgrep` contains no telemetry, crash reporting, analytics, or phone-home beacons. |
| **Filesystem Access** | **Strictly Read-Only on target image directories.** `picgrep` only writes to its own state directory (`PICGREP_HOME`, default `~/.picgrep/`) and any explicit output file you pass (e.g., `--contact-sheet out.jpg`). |
| **Network Access** | Only used when you explicitly preload model weights with `picgrep setup`. Pass `--no-auto-install` to enforce **zero network traffic** in air-gapped sandboxes. |
| **Third-Party AI Services** | None by default. When invoked by Claude Code over the local CLI, only the command output (matching paths, optional JSONL, or an optional contact sheet) enters the conversation under Anthropic's privacy policy. |
