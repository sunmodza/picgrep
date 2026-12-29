# Contributing a Pack to the `picgrep` Registry

Adding a **Tier-1 Zero-Code ONNX Pack** or **Tier-2 Plugin** takes less than 2 minutes — **zero Rust or Python code required for Tier-1**.

> **Fastest path:** Use the **[Interactive Pack Builder on the Website](https://sunmodza.github.io/picgrep/submit.html)** to fill a form, validate your schema + SHA-256 live, and open a pre-filled GitHub PR directly in your browser.

---

## Manual 3-Step PR Guide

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
runner: onnx-yolo         # onnx-yolo | onnx-classifier | onnx-ocr | onnx-clip | plugin/stdio | plugin/http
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

### 3. Validate Locally (or open a PR — CI validates automatically)
```bash
cargo test -p picgrep-registry all_repo_registry_manifests_and_bundles_validate
```

## Pack Guidelines
- **Pointer-only:** Never commit `.onnx` binaries into git — point `url` to Hugging Face, GitHub Releases, or Zenodo with an exact 64-char `sha256`.
- **Clear license:** Declare an SPDX license (`MIT`, `Apache-2.0`, `BSD-3-Clause`, etc.) and accurate `commercial_use` flag.
- **Exact class alignment:** Ensure `classes` indices (`0..N-1`) match your model's output tensor order.
- **Tier-2 plugins:** Must include a `plugin:` block (`transport`, `command`/`endpoint`) so `picgrep trust` protects users before execution.
