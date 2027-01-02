# picgrep Plugin for Claude

`picgrep` is a fast, local, read-only Vision Grep CLI in Rust that helps Claude search, count, and filter local image folders, Playwright screenshots, and photo datasets using object counts, spatial relations, exclusions, OCR regex, visual similarity, open-vocabulary CLIP/SigLIP 2, and labeled contact sheets.

## Prerequisites

Install the `picgrep` CLI on your computer by following the official installation guide at:

- Website & Documentation: https://sunmodza.github.io/picgrep/
- Source Repository: https://github.com/sunmodza/picgrep

Once installed, run `picgrep setup` (or `picgrep setup --with-clip`) to preload SHA-256 verified ONNX model packs for offline use. Without it, the first query that needs a starter pack downloads it.

## Privacy & Security

- **100% Local & Offline:** All image decoding, ONNX inference, and SQLite caching run locally on your machine. Only model downloads use the network; `PICGREP_OFFLINE=1` stops them.
- **Strictly Read-Only:** Never modifies target image directories.
- **Zero Telemetry:** Sends no analytics, crash reports, or image data to external servers.

See [PRIVACY.md](PRIVACY.md) and [LICENSE](LICENSE) for details.
