# picgrep

**Deterministic, Pluggable-Model Vision Grep in Rust.**

`picgrep` is a single-binary, Unix-first CLI for searching and filtering local image collections using a concise regex-like scene query DSL, deterministic bounding-box evaluation, a manifest-driven model package manager (Zero-Code ONNX + Isolated Plugins), smart version-pinned caching, interactive TUI autocomplete, contact sheets, and an MCP server for AI coding agents.

## Why picgrep?

- **Exact counts & negation**: `cat{2} on sofa -dog` guarantees `count(cat on sofa) == 2` and `count(dog) == 0`.
- **Spatial reasoning & frame anchors**: `red mug left-of laptop @center`, `person inside car`, `text:/INV-\d+/ @top-right`.
- **Pluggable models (Tier 1 & Tier 2)**: Zero-code YAML + `.onnx` packages plus isolated JSON-RPC plugins for custom PyTorch / Grounding DINO / SAM workflows.
- **Cost-based short-circuiting & fast cache**: Runs cheap metadata/heuristics first, caches inference outputs in SQLite (WAL) keyed by `(blake3_hash, package_id, package_version, conf_floor)`, targeting `< 20 ms` cold start on cache hits.
- **Unix & Agent native**: Standard `grep` exit codes (`0` match, `1` no match, `2` error), streaming stdout, stdin piping, `--json`/`--jsonl`, `--explain`, `--contact-sheet`, and `picgrep mcp`.

## Workspace Layout

```text
picgrep/
├── Cargo.toml                  # Cargo workspace definition
├── docs/
│   ├── PRD.md                  # Full functional & non-functional requirements
│   ├── ARCHITECTURE.md         # System architecture, data contracts & protocols
│   └── ROADMAP.md              # Verifiable milestone checklist (M1–M10)
├── registry/                   # Built-in starter package manifests & bundles
│   ├── packages/
│   │   ├── core/quality/manifest.yaml
│   │   ├── core/color/manifest.yaml
│   │   ├── yolo/coco/manifest.yaml
│   │   ├── ocr/rapid/manifest.yaml
│   │   └── clip/open/manifest.yaml
│   └── bundles/
│       └── starter.yaml
└── crates/
    ├── picgrep-core/           # Core data contracts, bbox geometry, manifest & config types
    ├── picgrep-dsl/            # Lexer, AST parser, diagnostics, static checker, evaluator
    ├── picgrep-cache/          # Version-pinned SQLite (WAL) + postcard binary cache
    ├── picgrep-registry/       # Model package manager, pointer registry, SHA-256 verification
    ├── picgrep-runners/        # Builtin heuristics, ONNX Runtime runners, Tier-2 JSON-RPC plugin runner
    ├── picgrep-engine/         # Cost-based query planner, parallel pipeline, explain, contact sheet
    ├── picgrep-tui/            # Manifest-driven interactive TUI (`picgrep -i`)
    ├── picgrep-mcp/            # MCP stdio server (`picgrep mcp`) for AI coding agents
    └── picgrep-cli/            # `picgrep` binary entrypoint & CLI flags
```

## Quick Start (Development)

```powershell
# Build entire workspace
cargo build --workspace

# Run all unit & integration tests
cargo test --workspace

# Run clippy lints
cargo clippy --workspace --all-targets
```

## License

Dual-licensed under MIT or Apache-2.0.
