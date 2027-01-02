# Contributing a Pack to the `picgrep` Registry

Adding a **Tier-1 Zero-Code ONNX Pack** or **Tier-2 Plugin** takes less than 2 minutes — **zero Rust or Python code required for Tier-1**.

> **Fastest path:** Use the **[Interactive Pack Builder on the Website](https://sunmodza.github.io/picgrep/submit.html)** to fill a form, validate your schema + SHA-256 live, and open a pre-filled GitHub PR directly in your browser. That PR contains only the manifest, so its CI checks fail until you or a maintainer add the changes from [step 3](#3-embed-the-pack-in-the-binary) to it.

---

## Manual PR Guide

### 1. Compute SHA-256 of your `.onnx` weight
```bash
# macOS / Linux
sha256sum model.onnx

# Windows (PowerShell)
(Get-FileHash model.onnx -Algorithm SHA256).Hash.ToLowerInvariant()
```

### 2. Add `registry/packages/<namespace>/<name>/manifest.yaml`
```yaml
id: safety/ppe-v1
version: 1.0.0
license: Apache-2.0
commercial_use: true
description: Hard-hat, safety-vest, and forklift detector via zero-code ONNX Runtime.
role: detector            # detector | classifier | enricher | ocr | open_vocab
cost: medium              # very_low | low | medium | high
# ONNX runners: onnx-yolo | onnx-detr | onnx-classifier | onnx-enricher | onnx-seg | onnx-pose | onnx-score
#               onnx-embed | onnx-ocr | onnx-clip | onnx-siglip
# Plugins:      plugin/stdio | plugin/http
runner: onnx-yolo
default_conf: 0.40
cache_conf_floor: 0.15
est_ms: 14.0
input_size: [640, 640]
preprocess:
  color_order: rgb        # rgb | bgr
  scale: unit             # unit | raw255 | symmetric | imagenet
  pad_value: 114
  letterbox_align: center # center | top_left
  decode_grid: false      # true for raw YOLOX stride heads
classes:
  - hard_hat
  - safety_vest
  - forklift
aliases:
  helmet: hard_hat
  vest: safety_vest
weights:
  - name: ppe_v1.onnx
    url: https://huggingface.co/<org>/<repo>/resolve/main/ppe_v1.onnx
    sha256: "<64-char-lowercase-hex-sha256>"
    size_bytes: 24000000
```

#### OCR packs
An `onnx-ocr` pack needs a text detector, a recogniser (in this order) and the dictionary of the recogniser as an asset. `ocr/rapid` is a working example:

```yaml
id: ocr/my-language
version: 1.0.0
license: Apache-2.0
commercial_use: true
description: PP-OCRv4 text detector and recogniser for my language.
role: ocr
cost: medium
runner: onnx-ocr
default_conf: 0.5
cache_conf_floor: 0.15
est_ms: 35.0
preprocess:
  color_order: bgr
  scale: symmetric
  dict_file: my_dict.txt  # one character per line, must match the name of the asset
  use_space_char: true
classes: []
tags: []
aliases: {}
weights:
  - name: my_det.onnx     # detector first
    url: https://huggingface.co/<org>/<repo>/resolve/main/my_det.onnx
    sha256: "<64-char-lowercase-hex-sha256>"
    size_bytes: 4745517
  - name: my_rec.onnx     # then the recogniser
    url: https://huggingface.co/<org>/<repo>/resolve/main/my_rec.onnx
    sha256: "<64-char-lowercase-hex-sha256>"
    size_bytes: 10857958
assets:
  - name: my_dict.txt
    url: https://huggingface.co/<org>/<repo>/resolve/main/my_dict.txt
    sha256: "<64-char-lowercase-hex-sha256>"
    size_bytes: 26250
```

### 3. Embed the pack in the binary
`picgrep install <id>` only knows packs that are compiled in, so a manifest file alone is not enough:

1. Add the manifest to `EMBEDDED_MANIFESTS` in `crates/picgrep-registry/src/starter.rs` (a new bundle goes into `EMBEDDED_BUNDLES`).
2. Update the pack or bundle count in the test `the_built_in_registry_is_complete` in `crates/picgrep-registry/src/lib.rs`.
3. Regenerate the website copy with `node scripts/sync_catalog.mjs`. Then you can add example queries under `examples` in `website/data/catalog.js`; later runs keep them.

The pack becomes available to users with the next `picgrep` release. A merged registry change publishes a patch release by itself, unless `Cargo.toml` names a pre-release that is already published. To use it before that, install the file directly: `picgrep install ./registry/packages/<namespace>/<name>/manifest.yaml`.

### 4. Validate locally (CI runs the same checks)
```bash
cargo test -p picgrep-registry
node --test registry/tests/registry.test.mjs
node scripts/sync_catalog.mjs --check
node scripts/sync_catalog.mjs --verify-sources   # optional: compares sizes and hashes with the servers
```

## Pack Guidelines
- **Pointer-only:** Never commit `.onnx` binaries into git — point `url` to Hugging Face, GitHub Releases, or Zenodo with an exact 64-char `sha256`.
- **Clear license:** Declare an SPDX license (`MIT`, `Apache-2.0`, `BSD-3-Clause`, etc.) and accurate `commercial_use` flag.
- **Check the weight file itself:** A license notice inside the file counts, even when the model card says something else. Ultralytics exports carry AGPL-3.0.
- **Exact class alignment:** Ensure `classes` indices (`0..N-1`) match your model's output tensor order. Use real names, not placeholders.
- **Input size:** `input_size` must be the size the model was exported with. Leave it out for OCR packs.
- **Aliases:** An alias must point to a class or tag of the same pack and must not repeat the name of one. Users of v0.3.6 and older cannot type a term that starts with a digit, so give it an alias (`one_girl: 1girl`).
- **Versions:** Raise `version` whenever classes, tags, weights, preprocessing or a plugin command change. Cached results and trust decisions are tied to it.
- **Tier-2 plugins:** Must include a `plugin:` block (`transport`, `command`/`endpoint`) so `picgrep trust` protects users before execution. Say in the description where the adapter comes from. The command runs in the folder that the user searches, so it must not load code from there: start Python with `-I`, and use `uv tool run --no-config`, because `uv run` takes packages from a `.venv` in that folder or above it.
