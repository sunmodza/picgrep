# `picgrep` Model Packs, Bundles & License Matrix

`picgrep` ships with **31 runnable packs** (29 ONNX packs across **11 native Rust ONNX runners**, plus 2 zero-weight built-ins), **4 Tier-2 protocol templates** that need your own adapter, and **11 curated bundles**.

Every Tier-1 ONNX weight is pinned by **SHA-256 checksum** and verified when it is downloaded or installed; `picgrep doctor` checks the stored files again. Inspect packs, licenses, and bundle safety anytime from the CLI:

```bash
picgrep pack list                    # All 35 packs and 11 bundles; restricted ones are marked with a badge or a warning
picgrep pack info @bundle/vision-pro # Members, total size, and commercial-safety audit
picgrep pack info clip/siglip2       # Runner, classes/tags, weight URLs, SHA-256, and license
```

---

## Commercial-Safety Summary (11 Bundles)

| Bundle | Members | Total Size | Commercial-Safe? | Notes / Restricted Packs |
|--------|---------|------------|------------------|--------------------------|
| `@bundle/starter` | `core/quality`, `core/color`, `yolo/coco`, `ocr/rapid` | ~49.1 MB | **Yes** (MIT / Apache-2.0) | Default everyday bundle (objects + OCR + quality + color) |
| `@bundle/lite` | `core/quality`, `core/color`, `yolo/coco-nano` | ~3.5 MB | **Yes** (MIT / Apache-2.0) | Ultra-fast edge/laptop bundle |
| `@bundle/qa` | `core/quality`, `core/color`, `ocr/english` | ~10.9 MB | **Yes** (MIT / Apache-2.0) | Playwright/CI UI screenshot & error verification |
| `@bundle/ecommerce` | `core/quality`, `core/color`, `yolo/coco`, `ocr/english` | ~45.1 MB | **Yes** (MIT / Apache-2.0) | Product photo sharpness, colors, objects & promo OCR |
| `@bundle/docs` | `core/quality`, `doc/layout`, `ocr/rapid`, `ocr/english` | ~97.6 MB | **No (AGPL-3.0)** | PDF/scan layout (`doc_title`, `doc_table`, `figure`) + OCR. Contains `doc/layout` (`AGPL-3.0`) |
| `@bundle/multilingual` | `core/quality`, `core/color`, `yolo/coco`, `ocr/rapid`, `clip/siglip2` | ~442.4 MB | **Yes** (MIT / Apache-2.0) | 100+ language open-vocab search (Thai, EN, ZH, JA, KO) |
| `@bundle/cctv` | `core/quality`, `core/color`, `yolo/coco-nano`, `face/yolo`, `plate/anpr`, `safety/fire-smoke` | ~62.9 MB | **No (AGPL-3.0)** | Contains `face/yolo`, `plate/anpr`, `safety/fire-smoke` (all `AGPL-3.0`) |
| `@bundle/moderation` | `core/quality`, `safety/nsfw`, `forensics/ai-detect`, `face/yolo` | ~178.2 MB | **No (AGPL-3.0)** | Contains `face/yolo` (`AGPL-3.0`) |
| `@bundle/portraits` | `core/quality`, `core/color`, `face/yolo`, `seg/mediapipe-selfie`, `pose/movenet`, `face/emotion`, `score/image-quality` | ~134.3 MB | **No (AGPL-3.0)** | Contains `face/yolo` (`AGPL-3.0`) |
| `@bundle/pro` | `core/quality`, `core/color`, `yolo/coco-m`, `ocr/server`, `face/yolo`, `clip/open` | ~450.4 MB | **No (AGPL-3.0)** | Contains `face/yolo` (`AGPL-3.0`) |
| `@bundle/vision-pro` | `core/quality`, `core/color`, `detr/rtdetr-v2`, `seg/segformer`, `pose/movenet`, `depth/anything-v2`, `embed/dinov2`, `score/image-quality`, `ocr/rapid` | ~184.5 MB | **No (Non-Commercial)** | Contains `seg/segformer` (`NVIDIA-NonCommercial`) |

> Use `--commercial-only` at search or install time, or install individual MIT / Apache-2.0 packs, when strict commercial licensing is required.
>
> `doc/layout` and `plate/anpr` were listed as Apache-2.0 and MIT up to v0.3.6. Their model cards still say so, but the model files carry an Ultralytics AGPL-3.0 notice, so picgrep now treats them as AGPL-3.0.

---

## All 35 Model Packs

### Built-In Zero-ML Packs (0 MB, 100% Offline)

| Pack ID | Runner | Size | License | Commercial-Safe | Capabilities / Tags |
|---------|--------|------|---------|-----------------|---------------------|
| `core/quality` | `builtin/quality` | 0 MB | MIT | Yes | `blur`, `sharp`, `dark`, `bright`, `overexposed`, `underexposed`, `portrait`, `landscape`, `square`, `lowres`, `hd` |
| `core/color` | `builtin/color` | 0 MB | MIT | Yes | Whole-image & crop-level colors (`red`, `orange`, `yellow`, `green`, `cyan`, `blue`, `purple`, `pink`, `brown`, `black`, `white`, `gray`) |

Their words work in every home and offline, also when the two packs are not installed. A word that an installed pack knows keeps that meaning: with only `yolo/coco` installed, `orange` is the fruit and `core:orange` the color. `picgrep` installs the two packs itself only into an empty home.

### Object Detection (YOLO & Transformer DETR)

| Pack ID | Runner | Size | License | Commercial-Safe | Capabilities / Notes |
|---------|--------|------|---------|-----------------|----------------------|
| `yolo/coco-nano` | `onnx-yolo` | 3.5 MB | Apache-2.0 | Yes | YOLOX-Nano 80 COCO classes (`416×416`) |
| `yolo/coco-tiny` | `onnx-yolo` | 19.3 MB | Apache-2.0 | Yes | YOLOX-Tiny 80 COCO classes (`416×416`) |
| `yolo/coco` | `onnx-yolo` | 34.2 MB | Apache-2.0 | Yes | YOLOX-S 80 COCO classes (`640×640`, default starter detector) |
| `yolo/coco-m` | `onnx-yolo` | 96.6 MB | Apache-2.0 | Yes | YOLOX-M 80 COCO classes (`640×640`) |
| `yolo/coco-l` | `onnx-yolo` | 206.7 MB | Apache-2.0 | Yes | YOLOX-L 80 COCO classes (`640×640`, high accuracy) |
| `detr/rtdetr-v2` | `onnx-detr` | 77.3 MB | Apache-2.0 | Yes | RT-DETR v2 R18VD transformer detector (80 COCO classes, NMS-free) |
| `detr/rfdetr` | `onnx-detr` | 102.8 MB | Apache-2.0 | Yes | RF-DETR Base DINOv2-backbone transformer detector (91-slot COCO `id2label`, FP32) |

### Specialized Detectors & OCR

| Pack ID | Runner | Size | License | Commercial-Safe | Capabilities / Notes |
|---------|--------|------|---------|-----------------|----------------------|
| `doc/layout` | `onnx-yolo` | 71.8 MB | **AGPL-3.0** | **No** | DocLayout-YOLO (`doc_title`, `plain_text`, `figure`, `doc_table`, `isolate_formula`, captions) |
| `plate/anpr` | `onnx-yolo` | 36.1 MB | **AGPL-3.0** | **No** | Vehicle license plate detector (`license_plate`, also `plate`; the dish from `seg/segformer` is `seg:plate`) |
| `face/yolo` | `onnx-yolo` | 11.6 MB | **AGPL-3.0** | **No** | Human face detector (`face`, YOLOv8-face upstream) |
| `safety/fire-smoke` | `onnx-yolo` | 11.7 MB | **AGPL-3.0** | **No** | Fire & smoke detector (`fire`, `smoke`, Ultralytics upstream) |
| `ocr/english` | `onnx-ocr` | 10.9 MB | Apache-2.0 | Yes | Fast English PP-OCRv3/v4 (`en_dict.txt`, 95 ASCII chars + space) |
| `ocr/rapid` | `onnx-ocr` | 14.9 MB | Apache-2.0 | Yes | RapidOCR PP-OCRv4 mobile ZH/EN (`ppocr_keys_v1.txt`) |
| `ocr/server` | `onnx-ocr` | 194.5 MB | Apache-2.0 | Yes | PP-OCRv4 Server high-accuracy dense document/table OCR |

### Semantic Segmentation & MediaPipe

| Pack ID | Runner | Size | License | Commercial-Safe | Capabilities / Notes |
|---------|--------|------|---------|-----------------|----------------------|
| `seg/mediapipe-selfie` | `onnx-seg` | 0.4 MB | Apache-2.0 | Yes | MediaPipe Selfie Segmentation (`selfie_person~0.2`, `background`; 462 KB salient-foreground segmenter calibrated for close/medium portraits — large centered non-human subjects can also trigger foreground salience) |
| `seg/segformer` | `onnx-seg` | 4.2 MB | **NVIDIA-NonCommercial** | **No** | SegFormer-B0 ADE20K 150 classes (`sky~0.3`, `road`, `grass`, `building`, `person`, `water`) |

### Human Pose, Facial Emotion & Embeddings

| Pack ID | Runner | Size | License | Commercial-Safe | Capabilities / Notes |
|---------|--------|------|---------|-----------------|----------------------|
| `pose/movenet` | `onnx-pose` | 8.9 MB | Apache-2.0 | Yes | MoveNet Lightning FP32 single-person 17-keypoint pose (`hands_up`, `arms_raised`, `standing`, `sitting`, `lying`, `facing_camera`, `full_body`, `close_up`) |
| `pose/yolo` | `onnx-pose` | 11.5 MB | **AGPL-3.0** | **No** | Multi-person YOLO26n-Pose (`[1, 300, 57]` NMS-free, same 8 geometric pose attributes) |
| `face/emotion` | `onnx-enricher` | 83.4 MB | Apache-2.0 | Yes | Crop enricher (`smiling:face`, `happy:face`, `neutral`, `sad`, `angry`, `surprise`, `fear`, `disgust`; **tip:** pair with `face/yolo` for tight face crops — whole-body `yolo/coco` `person` crops dilute facial features; emits top-1 emotion above `default_conf=0.40`) |
| `embed/dinov2` | `onnx-embed` | 23.3 MB | Apache-2.0 | Yes | Meta DINOv2-Small 384-dim self-supervised visual embeddings (cached and returned by `--json`; `--similar` does not use them) |
| `face/arcface` | `onnx-embed` | 13.0 MB | **Research-Only** | **No** | InsightFace `buffalo_s` (`w600k_mbf.onnx`) 512-dim face embeddings (**Limitation:** currently resizes without 5-point landmark alignment; for strict identity verification, pre-crop/align faces first; the vectors are returned by `--json`, `--similar` does not use them) |

### Depth, Image Quality, Multi-Label Taggers, Moderation & Forensics

| Pack ID | Runner | Size | License | Commercial-Safe | Capabilities / Notes |
|---------|--------|------|---------|-----------------|----------------------|
| `depth/anything-v2` | `onnx-score` | 26.0 MB | Apache-2.0 | Yes | Depth Anything V2 Small (`close_subject`, `shallow_depth`, `deep_scene` = no near subject in the centre) |
| `score/image-quality` | `onnx-score` | 29.9 MB | Apache-2.0 | Yes | Swin-Tiny Image Quality Assessment (`high_quality~0.8`, `low_quality`) |
| `tags/wd14` | `onnx-classifier` | 361.0 MB | Apache-2.0 | Yes | WD14 ViT Tagger v3 multi-label tagger (`general`, `outdoors`, `sky`, `monochrome`, `smile`, etc.) |
| `safety/nsfw` | `onnx-classifier` | 83.3 MB | Apache-2.0 | Yes | ViT Q8 NSFW content moderation (`safe_content`/`sfw`, `nsfw`) |
| `forensics/ai-detect` | `onnx-classifier` | 83.3 MB | Apache-2.0 | Yes | 3-class ViT AI-generated / deepfake / real classifier (`artificial`, `deepfake`, `real_photo`) |
| `forensics/deepfake` | `onnx-classifier` | 83.3 MB | Apache-2.0 | Yes | Binary ViT deepfake face detector (`realism` index 0, `forged_face` index 1; calibrated on cropped/portrait human faces — full-frame non-face scenes are out-of-distribution) |

### Open-Vocabulary CLIP, Multilingual SigLIP 2 & Tier-2 Templates

| Pack ID | Runner | Size | License | Commercial-Safe | Capabilities / Notes |
|---------|--------|------|---------|-----------------|----------------------|
| `clip/open` | `onnx-clip` | 147.8 MB | MIT | Yes | OpenAI CLIP ViT-B/32 Q8 (`clip:"wild animals in nature"`, English prompts only), 512-dim vectors cached in SQLite |
| `clip/siglip2` | `onnx-siglip` | 393.3 MB | Apache-2.0 | Yes | Google SigLIP 2 Base (`onnx-siglip`, Pure-Rust Gemma BPE `tokenizer.json` with UTF-8 byte fallback — Thai, EN, ZH, JA, KO & 100+ languages), 768-dim vectors cached in SQLite |
| `grounding/dino` | `plugin/stdio` | 0 MB | Apache-2.0 | Yes | Protocol template: needs your own adapter. Runs a Python module that is not part of picgrep; whole-image answers, no boxes |
| `ollama/vision` | `plugin/http` | 0 MB | MIT | Yes | Protocol template: needs your own HTTP adapter in front of Ollama |
| `vllm/qwen25-vl` | `plugin/http` | 0 MB | Apache-2.0 | Yes | Protocol template: needs your own HTTP adapter in front of vLLM (Qwen2.5-VL) |
| `vllm/gemma3-vision` | `plugin/http` | 0 MB | Apache-2.0 | Yes | Protocol template: needs your own HTTP adapter in front of vLLM (Gemma 3). The license covers the template; the Gemma 3 model is under the Gemma Terms of Use |

The four templates contain no model and do not talk to a stock Ollama or vLLM server. Write an adapter that speaks the JSON-RPC protocol in [ARCHITECTURE.md, section 3](ARCHITECTURE.md), copy the manifest, and connect it there: `--with <absolute path>` in the command of `grounding/dino`, or the address of your adapter in `endpoint` for the HTTP templates. Then run `picgrep install ./manifest.yaml` and `picgrep trust <pack>`.

### Which OCR or Open-Vocabulary Pack Is Used

When several are installed, `picgrep` uses the cheapest one: `ocr/english` before `ocr/rapid` before `ocr/server`, and `clip/open` before `clip/siglip2`. `clip/open` understands English only, and SigLIP 2 is not chosen automatically for other languages. Choose another installed pack in `config.toml` in the picgrep folder (`~/.picgrep`, or `PICGREP_HOME`). The lines must stand at the top of the file, above the first `[...]` line:

```toml
preferred_ocr = "ocr/server"
preferred_open_vocab = "clip/siglip2"
```

The setting also decides which model scores a word that no detector knows, such as `night`. An explicit prefix of another namespace, such as `vllm:"..."`, still wins. `picgrep doctor`, and a search that would use the setting, warn when it has no effect.

---

## Bring Your Own Model & Permanent Compatibility Validation (Zero Python)

`picgrep pack add` automatically runs a **live ONNX Runtime compatibility & synthetic dry-run check** before accepting any model (unless you pass `--skip-validate`), and immediately rejects unsupported ONNX operators (such as `ConvInteger(10)`), unsupported input dtypes (`float16`), or broken output dimensions instead of failing silently later:

```bash
# Add any ONNX model directly from Hugging Face (auto SHA-256 + config.json id2label + live ONNX validation)
picgrep pack add my/helmet --from hf://owner/repo/helmet.onnx --role detector --classes helmet,vest

# Add a local .onnx weight or manifest.yaml
picgrep pack add factory/defect --from ./defect.onnx --role detector --classes scratch,dent
picgrep install ./my-custom-pack.yaml             # OCR packs with two models and open-vocabulary packs need a manifest.yaml

# Re-validate any installed pack (or all installed packs) anytime
picgrep pack validate my/helmet
picgrep pack validate --all --json
```

- A model that fails the check is not installed, and nothing is changed. `--skip-validate` installs it unchecked and is meant for debugging only.
- `--role` takes `detector`, `classifier`, `enricher`, or `ocr`. `--input-size` takes 1 to 8192.
- Class names are stored in lower case with underscores, so `Hard Hat` becomes `hard_hat`.
- With `PICGREP_OFFLINE=1` only local files can be added.

### Packs From Another Registry

`picgrep registry add <name> <folder or git URL>` copies a registry once into the picgrep folder. Manifests from a Git URL may name only web addresses and files inside that registry, no other local paths. If it offers a different pack under the id of an official one, `picgrep install` stops and asks for `--registry <name>` (`official` is the built-in registry). A pack installed from a file or another registry keeps its own manifest until you install that id again: `picgrep install <id>`, a bundle that contains it, or `picgrep setup` replaces it. Use your own id to keep both. `picgrep` prints a note before it replaces a pack that came from a file or `picgrep pack add`; the MCP tool `picgrep_install` refuses to do so. Versions up to v0.3.6 did not record where a pack came from. Of those packs, only the ones with a model file on your computer or the license `custom` are recognised; add the others again.
