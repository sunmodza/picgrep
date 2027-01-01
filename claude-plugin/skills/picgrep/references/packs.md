# `picgrep` Model Packs & Bundles Reference (35 Packs · 11 Bundles)

Run `picgrep pack list` or `picgrep pack info <id>` anytime to inspect installed status, weight sizes, SHA-256 hashes, and `[COMMERCIAL-SAFE]` / `[NON-COMMERCIAL/RESTRICTED]` badges.

## 11 Curated Bundles

| Bundle | Commercial-Safe? | Members |
|--------|------------------|---------|
| `@bundle/starter` | Yes (MIT / Apache-2.0) | `core/quality`, `core/color`, `yolo/coco`, `ocr/rapid` |
| `@bundle/lite` | Yes (MIT / Apache-2.0) | `core/quality`, `core/color`, `yolo/coco-nano` |
| `@bundle/qa` | Yes (MIT / Apache-2.0) | `core/quality`, `core/color`, `ocr/english` |
| `@bundle/ecommerce` | Yes (MIT / Apache-2.0) | `core/quality`, `core/color`, `yolo/coco`, `ocr/english` |
| `@bundle/docs` | No (`AGPL-3.0`) | `core/quality`, `doc/layout` (`AGPL-3.0`), `ocr/rapid`, `ocr/english` |
| `@bundle/multilingual` | Yes (MIT / Apache-2.0) | `core/quality`, `core/color`, `yolo/coco`, `ocr/rapid`, `clip/siglip2` |
| `@bundle/cctv` | No (`AGPL-3.0`) | `core/quality`, `core/color`, `yolo/coco-nano`, `face/yolo` (`AGPL-3.0`), `plate/anpr` (`AGPL-3.0`), `safety/fire-smoke` (`AGPL-3.0`) |
| `@bundle/moderation` | No (`AGPL-3.0`) | `core/quality`, `safety/nsfw`, `forensics/ai-detect`, `face/yolo` (`AGPL-3.0`) |
| `@bundle/portraits` | No (`AGPL-3.0`) | `core/quality`, `core/color`, `face/yolo` (`AGPL-3.0`), `seg/mediapipe-selfie`, `pose/movenet`, `face/emotion`, `score/image-quality` |
| `@bundle/pro` | No (`AGPL-3.0`) | `core/quality`, `core/color`, `yolo/coco-m`, `ocr/server`, `face/yolo` (`AGPL-3.0`), `clip/open` |
| `@bundle/vision-pro` | No (`NVIDIA-NonCommercial`) | `core/quality`, `core/color`, `detr/rtdetr-v2`, `seg/segformer` (`NVIDIA-NonCommercial`), `pose/movenet`, `depth/anything-v2`, `embed/dinov2`, `score/image-quality`, `ocr/rapid` |

## All 35 Packs by Runner & License

| Pack ID | Runner | Size | License | Commercial-Safe | Primary Terms / Notes |
|---------|--------|------|---------|-----------------|-----------------------|
| `core/quality` | `builtin/quality` | 0 MB | MIT | Yes | `blur`, `sharp`, `dark`, `bright`, `overexposed`, `underexposed`, `portrait`, `landscape`, `square`, `lowres`, `hd` |
| `core/color` | `builtin/color` | 0 MB | MIT | Yes | Whole-image & crop colors (`red`, `orange`, `yellow`, `green`, `cyan`, `blue`, `purple`, `pink`, `white`, `gray`, `black`, `brown`) |
| `yolo/coco-nano` | `onnx-yolo` | 3.5 MB | Apache-2.0 | Yes | 80 COCO classes (YOLOX-Nano) |
| `yolo/coco-tiny` | `onnx-yolo` | 19.3 MB | Apache-2.0 | Yes | 80 COCO classes (YOLOX-Tiny) |
| `yolo/coco` | `onnx-yolo` | 34.2 MB | Apache-2.0 | Yes | 80 COCO classes (YOLOX-S, default) |
| `yolo/coco-m` | `onnx-yolo` | 96.6 MB | Apache-2.0 | Yes | 80 COCO classes (YOLOX-M) |
| `yolo/coco-l` | `onnx-yolo` | 206.7 MB | Apache-2.0 | Yes | 80 COCO classes (YOLOX-L) |
| `detr/rtdetr-v2` | `onnx-detr` | 77.3 MB | Apache-2.0 | Yes | RT-DETR v2 80 COCO classes |
| `detr/rfdetr` | `onnx-detr` | 102.8 MB | Apache-2.0 | Yes | RF-DETR Base 91-slot COCO `id2label` |
| `doc/layout` | `onnx-yolo` | 71.8 MB | AGPL-3.0 | No | `doc_title`, `plain_text`, `figure`, `doc_table`, `isolate_formula` |
| `plate/anpr` | `onnx-yolo` | 36.1 MB | AGPL-3.0 | No | `license_plate` (also `plate`) |
| `face/yolo` | `onnx-yolo` | 11.6 MB | AGPL-3.0 | No | `face` (YOLOv8-face upstream) |
| `safety/fire-smoke` | `onnx-yolo` | 11.7 MB | AGPL-3.0 | No | `fire`, `smoke` |
| `ocr/english` | `onnx-ocr` | 10.9 MB | Apache-2.0 | Yes | Fast English OCR (`en_dict.txt`) |
| `ocr/rapid` | `onnx-ocr` | 14.9 MB | Apache-2.0 | Yes | RapidOCR PP-OCRv4 ZH/EN |
| `ocr/server` | `onnx-ocr` | 194.5 MB | Apache-2.0 | Yes | Dense document/table PP-OCRv4 Server |
| `seg/mediapipe-selfie` | `onnx-seg` | 0.4 MB | Apache-2.0 | Yes | `selfie_person~0.2`, `background` |
| `seg/segformer` | `onnx-seg` | 4.2 MB | NVIDIA-NonCommercial | No | 150 ADE20K classes (`sky~0.3`, `road`, `grass`, `building`, `person`) |
| `pose/movenet` | `onnx-pose` | 8.9 MB | Apache-2.0 | Yes | Single-person pose (`hands_up`, `arms_raised`, `standing`, `sitting`, `lying`, `facing_camera`, `full_body`, `close_up`) |
| `pose/yolo` | `onnx-pose` | 11.5 MB | AGPL-3.0 | No | Multi-person YOLO26n-Pose (same 8 geometric pose attributes) |
| `face/emotion` | `onnx-enricher` | 83.4 MB | Apache-2.0 | Yes | Crop attributes (`smiling:person`, `happy`, `neutral`, `sad`, `angry`, `surprise`, `fear`, `disgust`) |
| `embed/dinov2` | `onnx-embed` | 23.3 MB | Apache-2.0 | Yes | 384-dim DINOv2-Small visual embeddings, returned by `--json` (`--similar` does not use them) |
| `face/arcface` | `onnx-embed` | 13.0 MB | Research-Only | No | 512-dim InsightFace embeddings, returned by `--json` (`--similar` does not use them; faces are not aligned first) |
| `depth/anything-v2` | `onnx-score` | 26.0 MB | Apache-2.0 | Yes | `close_subject`, `shallow_depth`, `deep_scene` (no near subject in the centre) |
| `score/image-quality` | `onnx-score` | 29.9 MB | Apache-2.0 | Yes | `high_quality~0.8`, `low_quality` |
| `tags/wd14` | `onnx-classifier` | 361.0 MB | Apache-2.0 | Yes | Multi-label visual/scene tags (`general`, `outdoors`, `sky`, `monochrome`, `smile`) |
| `safety/nsfw` | `onnx-classifier` | 83.3 MB | Apache-2.0 | Yes | `safe_content`/`sfw`, `nsfw` |
| `forensics/ai-detect` | `onnx-classifier` | 83.3 MB | Apache-2.0 | Yes | `artificial`, `deepfake`, `real_photo` |
| `forensics/deepfake` | `onnx-classifier` | 83.3 MB | Apache-2.0 | Yes | `realism`, `forged_face` |
| `clip/open` | `onnx-clip` | 147.8 MB | MIT | Yes | CLIP ViT-B/32 Q8 open-vocab, English prompts (`clip:"..."`) |
| `clip/siglip2` | `onnx-siglip` | 393.3 MB | Apache-2.0 | Yes | Multilingual SigLIP 2 (Thai/EN/ZH/JA/KO, 100+ languages); set `preferred_open_vocab` if `clip/open` is installed too |
| `grounding/dino` | `plugin/stdio` | 0 MB | Apache-2.0 | Yes | Protocol template, needs your own adapter; whole-image answers, no boxes |
| `ollama/vision` | `plugin/http` | 0 MB | MIT | Yes | Protocol template, needs your own adapter in front of Ollama |
| `vllm/qwen25-vl` | `plugin/http` | 0 MB | Apache-2.0 | Yes | Protocol template, needs your own adapter in front of vLLM |
| `vllm/gemma3-vision` | `plugin/http` | 0 MB | Apache-2.0 | Yes | Protocol template, needs your own adapter in front of vLLM; the Gemma 3 model has its own terms of use |

The last four packs (Tier-2) contain no model. They show how to connect an external program and do nothing until you write an adapter that speaks picgrep's JSON-RPC protocol (`docs/ARCHITECTURE.md`, section 3, in the picgrep repository), put its address or path into a copy of the manifest, and approve it with `picgrep trust <pack>`.
