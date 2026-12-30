# Security & Supply Chain Policy

## Supply Chain Guarantees

1. **Zero-Code Tier-1 ONNX Packs:** All built-in and starter packs (`core/quality`, `core/color`, `yolo/coco*`, `ocr/*`, `clip/open`, `face/yolo`, `plate/anpr`, `doc/layout`, `safety/*`, `forensics/*`) execute **pure Rust + ONNX Runtime** — zero Python scripts or arbitrary code are executed when installing or running Tier-1 packs.
2. **Mandatory SHA-256 Weight Pinning:** Every remote `.onnx` weight and tokenizer/dictionary asset declared in `manifest.yaml` is streamed through SHA-256 verification before entering the content-addressed store (`~/.picgrep/weights/<sha256>`). Checksum mismatches are rejected and deleted immediately.
3. **Explicit Opt-In for Tier-2 External Plugins:** External JSON-RPC plugins (e.g., custom PyTorch / vLLM / Grounding DINO bridges) are **blocked by default** until the user explicitly approves the exact package version via `picgrep trust <pkg>@<version>` (recorded in `~/.picgrep/config.toml`).
4. **Permissive Commercial Licensing:** `picgrep` itself is MIT-licensed. All starter and bundled models use permissive **MIT / Apache-2.0** licenses, and `--commercial-only` enforces commercial-safe filtering at install and query time.
5. **Memory & Safety Bounds:** All Rust workspace crates forbid `unsafe` code (`#![forbid(unsafe_code)]`), enforce `--max-image-megapixels` decoding guards against decompression bombs, and use bounded channels to cap peak RAM.
6. **Release Checksums:** Every GitHub Release includes `SHA256SUMS.txt` and `THIRD_PARTY_NOTICES.txt`.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories at https://github.com/sunmodza/picgrep/security/advisories/new.
