# Rules for working on picgrep

For AI agents and people who change this repository. To *use* picgrep, read [skills/picgrep/SKILL.md](skills/picgrep/SKILL.md) instead.

picgrep is a Rust command-line tool that searches local images. It is in an early phase: read [docs/ROADMAP.md](docs/ROADMAP.md) for what the version numbers mean.

## Before you start

1. **Look for an announcement.** Someone may already be building the same thing:
   ```bash
   gh issue list --repo sunmodza/picgrep --label building
   gh issue list --repo sunmodza/picgrep --label experimental
   gh issue list --repo sunmodza/picgrep --state all --search "<topic>"
   gh pr list --repo sunmodza/picgrep --search "<topic>"
   ```
   Without `gh`, open https://github.com/sunmodza/picgrep/issues.
2. **New feature?** Open one short issue that says what is being built and who builds it, if there is none. You can start without waiting for a reply, except in the cases under "Please ask first" in [CONTRIBUTING.md](CONTRIBUTING.md). Fixes, docs, tests and refactoring need no issue. Maintainers set the labels.
3. **Ask the person you work for before you post.** Issues, comments and pull requests are public. Show the text first. If nobody can answer, leave the text as a draft and say so.

## Rules

- **Features do not change the version by 0.1.** Never put `[minor]` into a commit or pull request title, and never edit version numbers by hand. Only a maintainer does this, when an area in the roadmap reaches the next level.
- **Merging to `main` can publish a release.** When `crates/`, `registry/`, `Cargo.toml` or `Cargo.lock` changed and CI passes, a new build goes out to users. Never push to `main`; use a branch and a pull request, from a fork if you have no write access.
- **A new feature is experimental.** Write `(experimental)` in its `--help` text and docs, and in the MCP description if it has one. Maintainers add it where it is missing.
- **Do not break scripts.** Query syntax, JSON fields, exit codes, the manifest format and MCP tools keep working as they do, unless a maintainer agreed in the issue. Adding an optional field, option or MCP argument is fine.
- **Local and read-only.** No telemetry. Never change, move or delete a user's images. New network access needs an agreement in the issue and a change in `PRIVACY.md`.
- **Same input, same result.** The same query, images and packs always give the same answer.
- **Do not claim what you did not measure.** Numbers in docs need a script or command that produces them. Say which checks you did not run.
- **Check licenses.** Look into the model file, not only at the model page. AGPL and non-commercial packs must be marked.

## Where things are

| Path | What |
|------|------|
| `crates/picgrep-core` | Shared types, geometry, manifest, config |
| `crates/picgrep-dsl` | Query language: parser, checks, evaluation |
| `crates/picgrep-cache` | SQLite cache of model results |
| `crates/picgrep-registry` | Installing packs, registries, checksums |
| `crates/picgrep-runners` | Image decoding, ONNX models, plugins |
| `crates/picgrep-engine` | Planning and running a search, contact sheets |
| `crates/picgrep-cli`, `-tui`, `-mcp` | Command line, interactive mode, MCP server |
| `registry/` | Official packs and bundles, compiled into the program |
| `website/`, `docs/`, `scripts/` | Website, documentation, release and check scripts |

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how they work together.

## Checks before a pull request

Commit titles look like `fix(engine): keep dark screenshots`, with `feat`, `fix`, `docs`, `test`, `ci` or `chore`.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

The ONNX test passes without running when it finds no ONNX Runtime. Set `PICGREP_REQUIRE_ORT=1` and `ORT_DYLIB_PATH` to run it for certain, as CI does. Without Python, `uv run --no-project python` can replace `python3`.

Also, when you changed:

| Changed | Do this |
|---------|---------|
| `skills/picgrep/` | Copy it to `.agents/skills/picgrep/` and `claude-plugin/skills/picgrep/`, then run `python3 scripts/check_skills.py` |
| `registry/` | Follow [registry/CONTRIBUTING.md](registry/CONTRIBUTING.md), then run `node scripts/sync_catalog.mjs --check` |
| `website/` or the query planner | `node --test website/tests/` |
| A command, option or query | Update the README or docs, and the skill. Test the example that you wrote |

Add a test that fails without your change, where that is possible. If a check cannot run on this machine, say so in the pull request; CI runs it too.
