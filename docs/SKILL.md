---
name: picgrep
description: Deterministic, pluggable-model vision grep CLI & MCP server for filtering local image datasets with exact counts, spatial geometry, negation, OCR, attributes, and contact sheets before passing narrowed candidates to a VLM.
---

# Using `picgrep` as an AI Coding Agent

## 1. Workflow Pattern
Always follow this 3-step loop when filtering image directories:
1. **Discover vocabulary first**: Call `picgrep_vocab` (or `picgrep vocab --json`) to see installed classes, tags, aliases, and any `[COLLISION]` names.
2. **Validate & inspect plan**: Call `picgrep_explain` (or `picgrep --explain "<query>"`) before scanning large directories to catch static errors (`E101`..`E107`) immediately.
3. **Filter & render Contact Sheet**: Call `picgrep_search` (with `--limit` / `contact_sheet`) or `picgrep_contact_sheet` to condense hundreds/thousands of images into a single labeled grid image for VLM inspection.

## 2. Scene Query DSL Rules (Exact Semantics)
- **Quantifiers**: `?` (0–1), `+` (≥1, no leading space), `*` (≥0), `{n}` (exact), `{m,n}` (inclusive), `{m,}` (≥m).
- **Boolean Logic**:
  - OR: `a | b` (lowest precedence)
  - AND: whitespace (`a b`), comma (`a, b`), or spaced plus (`a + b`)
  - Strict Negation: `-dog`, `-(cat | dog)` (guarantees count == 0)
- **Spatial Relations**: `on`, `in`, `inside`, `near`, `left-of`, `right-of`, `above`, `below` (valid only on `detector` or `ocr` terms, never `classifier` tags).
- **`@region` Binding Precedence**:
  - A trailing `@region` binds strictly to the **immediately preceding term**.
  - Example: `red mug~0.8 left-of laptop @center` constrains `laptop` to `@center`, NOT `red mug`.
  - To constrain `red mug`, write `red mug~0.8 @center left-of laptop` or `@center red mug~0.8 left-of laptop`.
- **Per-Clause Co-Reference**:
  - Separate clauses in an `AND` conjunction evaluate independently (existential per clause, no bound object variables across clauses).
  - Example: `(warehouse:bottle{2} near person) (text:"FRAGILE" above warehouse:bottle)` passes if ≥2 bottles are near a person AND ≥1 bottle has `"FRAGILE"` above it.
- **Confidence Tuning & Cache Reuse**:
  - Detections are cached at a low `cache_conf_floor` (default `0.15`) with superset lookup (`conf_floor <= requested`).
  - Adjusting `~0.8 → ~0.6 → ~0.35` incurs **0 cache misses**.

## 3. Self-Healing Compiler Diagnostics
When `picgrep` returns exit code `2` (or MCP `isError: true`), read the error code and `= help:` line to fix automatically:
- **`E101`** (`classifier` used in spatial relation, e.g. `blur on sofa`): replace spatial relation with AND (`-blur sofa`).
- **`E102`** (`text:` used without OCR package): install `ocr/rapid` or remove the `text:` predicate.
- **`E104`** (ambiguous class collision across packages, e.g. `orange` or `bottle`): prefix with the namespace suggested in `= help:` (e.g. `yolo:orange`, `warehouse:bottle`).
- **`E105`** (unknown term with no `open_vocab` package installed): check `picgrep_vocab` for exact class names/aliases or install `clip/open`.
- **`E106`** (`@anchor` placed on a `classifier` tag): remove the `@anchor` or attach it to a `detector` / `ocr` term.
