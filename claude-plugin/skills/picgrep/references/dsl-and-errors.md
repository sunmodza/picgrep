# `picgrep` DSL Syntax, Error Recovery & MCP Reference

## Scene Query DSL

| Feature | Syntax & Examples | Notes |
|---------|-------------------|-------|
| **Quantifiers** | `cat?` (0-1), `cat+` (1+), `cat*` (0+), `cat{2}`, `cat{1,3}`, `cat{2,}` | Instance count over detected/OCR boxes. Not for whole-image tags. |
| **Logic & Negation** | `a \| b` (OR), `a b` / `a, b` (AND), `-dog` (exclude `dog`), `-(a \| b)` | `-` covers the next term or relation, see the matching rules. |
| **Spatial Relations** | `on`, `in`, `inside`, `near`, `left-of`, `right-of`, `above`, `below` | Only on detector/OCR boxes (NOT whole-image tags). The right side must be a single object: write `(person near car \| person near truck)`, not `person near (car \| truck)`. |
| **Frame Anchors** | `@top`, `@bottom`, `@left`, `@right`, `@center`, `@top-left`, `@top-right`, `@bottom-left`, `@bottom-right` | Relative to the whole image. In `A rel B @anchor` the anchor binds to `B`; in `(A rel B) @anchor` it binds to `A`. |
| **Attributes & Zero-ML Tags** | `red mug`, `red:mug`, `smiling:person`, `smiling yolo:person`, `-blur`, `-dark`, `overexposed`, `landscape`, `portrait`, `hd` | Quality & color work 100% offline; `face/emotion` checks object crops |
| **Segmentation, Pose & Depth** | `sky~0.3`, `selfie_person~0.2`, `hands_up`, `standing`, `shallow_depth`, `high_quality~0.8` | Area-ratio masks (`onnx-seg`), 17-keypoint geometry (`onnx-pose`), depth & image quality (`onnx-score`) |
| **OCR** | `text:/Error 500/`, `text:/INV-\d+/`, `text:/Total/ @bottom-right` | Prefer `/regex/` over nested double quotes in shell commands |
| **Open-Vocab CLIP / SigLIP 2** | `clip:"wild animals in nature"`, `semantic:"moody sunset"~0.24`, `clip:"แมวสองตัวนอนบนโซฟา"` | `clip/open` is English only; the Thai example needs `clip/siglip2` (100+ languages). Pair with `--top N`. Image vectors are cached, so a new prompt does not run the image model again. |
| **Namespace & Confidence** | `yolo:bottle`, `warehouse:box`, `person~0.75` | Results are cached down to confidence 0.15, so changing `~0.8` to `~0.5` runs no model again |

## Matching Rules

- **Words next to each other:** adjectives join the object that follows, on both sides of a relation: `gray pink cat` is one cat that is gray and pink, `cat on red sofa` is a cat on a red sofa. A comma keeps clauses apart: `gray, pink, cat` tests the whole image for gray and for pink.
- **Negation:** `-` applies to the next term, or to the whole relation that starts there: `-cat on sofa` means `-(cat on sofa)`. It does not reach past an adjective: `-red person` means "not a red image, and a person". To exclude red people write `-(red person)` or `-red:person`, and with a namespace `-(smiling yolo:person)`. A negated relation with an adjective on its right side needs parentheses too: `-(cat on red sofa)`, because `-cat on red sofa` gives `E101`.
- **Anchors on groups:** `(cat | dog) @right` applies to every object in the group. An anchored group may not contain whole-image tags: write `cat @top -blur`, not `(cat -blur) @top`.
- **Counts in relations:** `cat{2} on sofa` needs 2 cats on sofas. `cat on sofa{2}` counts the sofas that have a cat on them (all sofas if no cat is on one). `(cat on sofa){2}` counts the cats.
- **Separate clauses are independent:** `(person near car) (person near dog)` can be satisfied by two different people.
- **Colors that are also classes:** write `orange:sofa` or `orange:cat`. Bare `orange` is the fruit or the color, so it gives `E104`. Write `core:orange` for the color or `yolo:orange` for the fruit.
- **Shared words:** with `plate/anpr` installed, bare `plate` is a license plate; `seg:plate` is the dish from `seg/segformer`.
- **Default model:** the cheapest installed OCR or open-vocabulary pack is used (`ocr/english` before `ocr/rapid` before `ocr/server`, `clip/open` before `clip/siglip2`). Set `preferred_ocr` or `preferred_open_vocab` at the top of `config.toml`, above the first `[...]` line, to choose another.

## Error Recovery Table (Exit Code `2`)

| Code | Cause | Immediate Fix |
|------|-------|---------------|
| `E001`, `E002`, `E004`, `E006`, `E007` | Syntax: unclosed quote or bracket, more than 32 nested parentheses, unknown `@anchor`, bad `~confidence` or `{count}` | Read the caret and the `= help:` line |
| `E003` | Invalid spatial operand (e.g. `a near (b \| c)`) | Expand to `(a near b \| a near c)` |
| `E005` | Missing quotes or `/regex/` after `text:` (often the shell stripped the quotes) | Rewrite using slash regex: `text:/Error 500/` |
| `E101` | Whole-image tag used in a spatial relation (e.g. `blur on sofa`) | Use AND: `blur sofa` (write `-blur sofa` only to exclude blurry photos). For `-cat on red sofa` write `-(cat on red sofa)` |
| `E102` | `text:` used with no OCR pack installed | Run `picgrep setup` or `picgrep install ocr/rapid` (or `ocr/english`) |
| `E103` | Unknown namespace or attribute (e.g. `factory:box`), or a quoted prompt after a prefix that is not open-vocabulary (e.g. `yolo:"cat"`) | Run `picgrep vocab`, install the pack, or use `clip:"..."` |
| `E104` | Name known to several installed packs | Use the prefix from the error hint, e.g. `yolo:bottle`; with an attribute `smiling yolo:person` |
| `E105` | Term not known to any installed pack | Run `picgrep plan --json '<query>'` to find the right pack or use `clip:"..."` |
| `E106` | `@anchor` or a count on a whole-image tag (e.g. `blur @top`, `landscape{2}`) | Remove it or attach it to an object or `text:` |
| `E107` | Attribute on something that is not a detected object (e.g. `red:landscape`) | Put the attribute on an object class, or use AND |

With an open-vocabulary pack installed, an unknown word gives no `E105`: the pack guesses it, and stderr has one note saying so, plus `picgrep install <pack>` if a pack knows the word.

## Safety, Hygiene & Exit Codes

- **Read-only & zero telemetry:** `picgrep` never changes the searched images and sends no telemetry. `--contact-sheet` refuses to replace a searched photo.
- **Exit codes:** `0` = matches found, `1` = no matches, `2` = syntax/scope/runtime error, or one of the given paths does not exist (the others are still searched).
- **Streams:** `stdout` has only results; progress, warnings and `--explain` go to `stderr`.
- **Flags:** `-0` (`--null` for `xargs -0`), `--exclude <glob>`, `--max-image-megapixels <MP>`, `--commercial-only`, `--no-auto-install`, `--explain` (plan, cache hits and per-image reasons while the search runs), `-c` (count), `-v` (invert).

## MCP Server (`picgrep mcp`)

Stdio JSON-RPC 2.0 server exposing 9 typed tools:
- `picgrep_plan`: dry-run query planner that also names missing packs
- `picgrep_search`: structured search returning JSON boxes/tags/OCR (supports `limit`, `top`, `similar`, `paths_only`, `exclude`, `invert_match`, `no_cache`, `contact_sheet`); read `notes` and `missing_paths` in the result
- `picgrep_models`: list installed models, roles, costs & licenses
- `picgrep_packs`: browse/search all 35 built-in packs, 11 bundles & commercial-safety status
- `picgrep_install`: install a pack or `@bundle/...` with SHA-256 verification (no Tier-2 plugins, no manifest files)
- `picgrep_add_pack`: register custom Hugging Face (`hf://`) or local `.onnx` packs
- `picgrep_vocab`: inspect queryable classes, tags, aliases & collisions
- `picgrep_explain`: validate a query against the installed packs and show the cost-ordered plan (scans no images)
- `picgrep_contact_sheet`: generate a single labeled visual grid (supports inline base64 `return_image`)
