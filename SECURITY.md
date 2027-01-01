# Security & Supply Chain Policy

## Supply Chain Guarantees

1. **Zero-Code Tier-1 ONNX Packs:** All packs except the four Tier-2 templates (`grounding/dino`, `ollama/vision`, `vllm/*`) execute **pure Rust + ONNX Runtime** — zero Python scripts or arbitrary code are executed when installing or running Tier-1 packs.
2. **Mandatory SHA-256 Weight Pinning:** Every remote `.onnx` weight and tokenizer/dictionary asset declared in `manifest.yaml` is streamed through SHA-256 verification before entering the content-addressed store (`~/.picgrep/weights/<sha256>`). Checksum mismatches are rejected and deleted immediately. Files are checked when they are downloaded or installed, not on every run; `picgrep doctor` checks the stored files again.
3. **Explicit Opt-In for Tier-2 External Plugins:** External JSON-RPC plugins (e.g., custom PyTorch / vLLM / Grounding DINO bridges) are **blocked by default** until the user explicitly approves the installed package with `picgrep trust <pkg>` or `picgrep trust <pkg>@<version>` (recorded in `~/.picgrep/config.toml`). The approval covers the version, transport, command and endpoint, so a changed command asks again. It does not cover the contents of scripts that the command starts. Approvals made with v0.3.6 or older are asked for once more.
4. **Licensing:** `picgrep` itself is MIT-licensed. The `starter`, `lite`, `qa`, `ecommerce` and `multilingual` bundles contain only **MIT / Apache-2.0** packs. `docs`, `cctv`, `moderation`, `portraits`, `pro` and `vision-pro` include AGPL-3.0 or non-commercial packs, which `--commercial-only` refuses at install and query time.
5. **Memory & Safety Bounds:** All Rust workspace crates forbid `unsafe` code (`unsafe_code = "forbid"` in `Cargo.toml`), enforce `--max-image-megapixels` decoding guards against decompression bombs (for HEIC when the file states its size), and use bounded channels to cap peak RAM.
6. **Release Checksums:** Every GitHub Release includes `SHA256SUMS.txt`, and every binary archive contains `THIRD_PARTY_NOTICES.txt`. `picgrep update` refuses an archive that does not match its entry in `SHA256SUMS.txt`.
7. **MCP Server:** `picgrep_install` takes only pack and bundle names and refuses Tier-2 plugins and manifest files. It does not replace a pack that the user added from a file or with `picgrep pack add`. `picgrep_add_pack` tests a model before installing it, unless the call sets `skip_validate`. A search never replaces a file; `picgrep_contact_sheet` can replace an image at `output_path`, but never a searched photo, and is marked destructive so that clients can ask first.
8. **Credentials:** Passwords and tokens in a URL given to `registry add` or `pack add` are not printed, also not in error messages, JSON output or MCP results. `pack add` stores the full URL in the pack's `manifest.yaml`, so use `HF_TOKEN` for private Hugging Face models instead.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories at https://github.com/sunmodza/picgrep/security/advisories/new.
