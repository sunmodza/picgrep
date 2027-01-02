# Contributing to picgrep

Thank you for helping! The short version:

1. Fork the repository and make your change.
2. Open a pull request and say what it does.

That is all. The automatic checks run by themselves, and we help with whatever is missing. **You do not need to think about version numbers, labels or releases. We do that.**

| You want to | Do this |
|-------------|---------|
| Fix a bug, the docs or a test | Open a pull request |
| Report a problem | [Open a bug report](https://github.com/sunmodza/picgrep/issues/new?template=bug-report.yml) |
| Build or suggest a feature | [Tell us in an issue](https://github.com/sunmodza/picgrep/issues/new?template=feature.yml), so that two people do not build the same thing |
| Add a model pack | See [registry/CONTRIBUTING.md](registry/CONTRIBUTING.md) |
| Ask something | [Start a discussion](https://github.com/sunmodza/picgrep/discussions) |
| Find something to do | [Good first issues](https://github.com/sunmodza/picgrep/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) |

**Please ask first** if your change makes something work differently for current users, uses the network, or adds a large dependency. It saves you work if we need another way.

**Using an AI agent?** Welcome. It finds the technical rules in [AGENTS.md](AGENTS.md). Please look at the result yourself before you send it.

To run the main checks on your machine (optional):

```bash
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

---

## For maintainers

Each feature has one issue. It announces what is being built and by whom, and promises no date or version.

| Label | Meaning |
|-------|---------|
| `idea` | New, or nobody is building it yet |
| `building` | Someone is working on it now |
| `experimental` | Released, can be tried, may still change |
| *(closed)* | Stable: it meets the [maturity levels](docs/ROADMAP.md#maturity-levels) that picgrep has reached |

- We set the labels, add `(experimental)` and docs where they are missing, and keep the issue open until the feature is stable.
- After 30 quiet days in `building`, ask kindly. Without an answer it becomes an `idea` again.
- Only maintainers use `[minor]`. The release script reads the titles of the commits on `main`, and the normal merge button writes "Merge pull request #…" there. So use "Squash and merge" for a +0.1, or put `[minor]` into the title of the merge commit. See [what each version step means](docs/ROADMAP.md#what-each-step-means).
