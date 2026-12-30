# picgrep DSL Syntax and Error Recovery Reference

## Scene Query DSL

| Feature | Examples | Notes |
|---------|----------|-------|
| Quantifiers | `cat?` (0-1), `cat+` (1+), `cat*` (0+), `cat{2}`, `cat{1,3}`, `cat{2,}` | Exact instance count over detector or OCR boxes |
| Logic and Negation | `a \| b` (OR), `a b` (AND), `-dog` (strict 0), `-(a \| b)` | Evaluated with 3-valued short-circuiting |
| Spatial Relations | `on`, `in`, `inside`, `near`, `left-of`, `right-of`, `above`, `below` | Applies only to detector or OCR boxes; right-hand side must be a single term |
| Frame Anchors | `@top`, `@bottom`, `@left`, `@right`, `@center`, `@top-left`, `@top-right`, `@bottom-left`, `@bottom-right` | In `A rel B @anchor`, the anchor binds to `B` unless parenthesized |
| Zero-ML Tags and Color | `red mug`, `smiling:person`, `-blur`, `-dark`, `overexposed`, `landscape`, `portrait`, `hd` | Built-in quality and color work offline with zero weights; `face/emotion` enriches object crops |
| Segmentation, Pose, and Depth | `sky~0.3`, `selfie_person~0.2`, `hands_up`, `standing`, `shallow_depth`, `high_quality~0.8` | Area-ratio masks, 17-keypoint pose geometry, monocular depth, and aesthetic quality |
| OCR | `text:/Error 500/`, `text:/INV-\d+/`, `text:/Total/ @bottom-right` | Prefer slash regex over nested double quotes |
| Open-Vocab CLIP and SigLIP 2 | `clip:"wild animals in nature"`, `semantic:"moody sunset"~0.24` | Pair with `--top N`; supports 100+ languages via `clip/siglip2` and caches vectors in SQLite WAL |
| Namespace and Confidence | `yolo:bottle`, `warehouse:box`, `person~0.75` | Caches down to 0.15 so threshold retuning hits cache |

## Error Recovery (Exit Code 2)

| Code | Cause | Fix |
|------|-------|-----|
| `E003` | Invalid spatial right-hand side such as `a near (b \| c)` | Rewrite as `(a near b \| a near c)` |
| `E005` | Missing quotes or regex after `text:` | Rewrite using slash regex: `text:/Error 500/` |
| `E101` | Whole-image tag used in a spatial relation such as `blur on sofa` | Move the tag out as an AND predicate: `-blur cat on sofa` |
| `E102` | `text:` used with no OCR pack installed | Ask the user to run `picgrep setup` outside the sandbox |
| `E104` | Class name collision across multiple installed packs | Disambiguate with the namespace shown in the diagnostic (for example `yolo:bottle`) |
| `E105` | Term not recognized by installed packs | Run `picgrep plan --json '<query>'` or use `clip:"..."` |

## Exit Codes and Hygiene Flags

- Exit codes: `0` matches found, `1` no matches, `2` syntax, scope, or runtime error.
- Standard output contains only machine-readable results; diagnostics and `--explain` go to standard error.
- Useful flags: `-r` (recursive), `-l` (paths only), `-c` (count), `-v` (invert), `--limit N`, `--top N`, `--exclude '*.png'`, `--max-image-megapixels 100`, `--commercial-only`, `--no-auto-install`, `--explain`.
