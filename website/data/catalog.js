// Synced with `registry/packages/` & `registry/bundles/`.
window.PICGREP_CATALOG = {
  version: "0.1.0",
  packs: [
    {
      id: "core/quality",
      namespace: "core",
      version: "1.0.0",
      tier: "Built-in",
      role: "classifier",
      cost: "very_low",
      est_ms: 0.3,
      license: "MIT",
      commercial: true,
      runner: "builtin/quality",
      download_mb: 0,
      summary: "Laplacian blur/sharpness, exposure, aspect ratio & resolution.",
      tags: ["blur", "sharp", "dark", "bright", "overexposed", "underexposed", "portrait", "landscape", "square", "lowres", "hd"],
      classes: [],
      aliases: { blurry: "blur", out_of_focus: "blur", dim: "dark", highres: "hd" },
      weights: [],
      assets: [],
      preprocess: null,
      examples: ["-blur sharp", "-dark landscape hd", "blurry | underexposed"]
    },
    {
      id: "core/color",
      namespace: "core",
      version: "1.0.0",
      tier: "Built-in",
      role: "enricher",
      cost: "very_low",
      est_ms: 0.4,
      license: "MIT",
      commercial: true,
      runner: "builtin/color",
      download_mb: 0,
      summary: "HSV color tagger for whole images and per-object bounding-box crops.",
      tags: ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "white", "gray", "black", "brown"],
      classes: [],
      aliases: { grey: "gray", crimson: "red", navy: "blue", emerald: "green", violet: "purple" },
      weights: [],
      assets: [],
      preprocess: null,
      examples: ["red mug", "-blur blue car", "core:orange"]
    },
    {
      id: "yolo/coco",
      namespace: "yolo",
      version: "1.0.0",
      tier: "Tier-1 ONNX",
      role: "detector",
      cost: "medium",
      est_ms: 12.0,
      license: "Apache-2.0",
      commercial: true,
      runner: "onnx-yolo",
      download_mb: 34.2,
      summary: "80-class COCO detector (Megvii YOLOX-S) with exact counts, spatial ops & anchors.",
      tags: [],
      classes: [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic_light",
        "fire_hydrant", "stop_sign", "parking_meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports_ball", "kite", "baseball_bat", "baseball_glove", "skateboard", "surfboard", "tennis_racket", "bottle",
        "wine_glass", "cup", "fork", "coco_class_43", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot_dog", "pizza", "donut", "cake", "chair", "sofa", "potted_plant", "bed",
        "dining_table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell_phone", "microwave", "oven",
        "toaster", "sink", "refrigerator", "book", "clock", "vase", "coco_class_76", "teddy_bear", "hair_drier", "toothbrush"
      ],
      aliases: {
        couch: "sofa", mug: "cup", phone: "cell_phone", smartphone: "cell_phone",
        monitor: "tv", screen: "tv", table: "dining_table", plant: "potted_plant",
        bike: "bicycle", motorbike: "motorcycle", human: "person"
      },
      weights: [
        {
          name: "yolox_s.onnx",
          url: "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
          sha256: "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
          size_mb: 34.2
        }
      ],
      assets: [],
      preprocess: {
        color_order: "bgr",
        scale: "raw255",
        pad_value: 114,
        letterbox_align: "top_left",
        decode_grid: true
      },
      examples: ["cat{2} on sofa -dog", "red mug~0.8 left-of laptop @center", "person{1,3} near car"]
    },
    {
      id: "ocr/rapid",
      namespace: "ocr",
      version: "1.0.0",
      tier: "Tier-1 ONNX",
      role: "ocr",
      cost: "medium",
      est_ms: 35.0,
      license: "Apache-2.0",
      commercial: true,
      runner: "onnx-ocr",
      download_mb: 14.9,
      summary: "RapidOCR PP-OCRv4 (DBNet + CTC + 6,623-char dict) for exact text & regex.",
      tags: [],
      classes: [],
      aliases: {},
      weights: [
        {
          name: "ch_PP-OCRv4_det_infer.onnx",
          url: "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
          sha256: "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9",
          size_mb: 4.5
        },
        {
          name: "ch_PP-OCRv4_rec_infer.onnx",
          url: "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx",
          sha256: "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b",
          size_mb: 10.4
        }
      ],
      assets: [
        {
          name: "ppocr_keys_v1.txt",
          url: "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/ppocr_keys_v1.txt",
          sha256: "a1c84d9bdb9ab29043c58896224d32941783eb821629618416dcb08f12886492",
          size_mb: 0.03
        }
      ],
      preprocess: {
        color_order: "bgr",
        scale: "symmetric",
        dict_file: "ppocr_keys_v1.txt",
        use_space_char: true
      },
      examples: ['text:"Error 500"', 'text:/INV-\\d+/ @top-right', 'text:"FRAGILE" above bottle']
    },
    {
      id: "clip/open",
      namespace: "clip",
      version: "1.0.0",
      tier: "Tier-1 Open-Vocab",
      role: "open_vocab",
      cost: "high",
      est_ms: 80.0,
      license: "MIT",
      commercial: true,
      runner: "onnx-clip",
      download_mb: 289.0,
      summary: "Zero-shot whole-image vibe/scene matcher (runs last after short-circuit).",
      tags: ["indoor", "outdoor", "night", "daytime", "screenshot", "document", "product_photo"],
      classes: [],
      aliases: {},
      weights: [
        { name: "clip_vit_b32_visual.onnx", sha256: "registry-pointer", size_mb: 167.0 },
        { name: "clip_vit_b32_text.onnx", sha256: "registry-pointer", size_mb: 122.0 }
      ],
      assets: [],
      preprocess: null,
      examples: ["-blur indoor", "night car", "-dark product_photo"]
    },
    {
      id: "vllm/vision-handoff",
      namespace: "vllm",
      version: "Tier-2 / Hybrid",
      tier: "vLLM / VLM Stage",
      role: "vlm",
      cost: "very_high",
      est_ms: 450.0,
      license: "Apache-2.0 (Qwen2.5-VL / Gemma-3)",
      commercial: true,
      runner: "plugin/http (OpenAI-compatible vLLM)",
      download_mb: 0,
      is_ecosystem: true,
      summary: "Complex reasoning, PPE/actions, fine-grained defects & open-world grounding after picgrep pre-filtering.",
      tags: ["semantic_reasoning", "fine_grained_attrs", "ppe_compliance", "defect_reasoning", "open_grounding"],
      classes: [],
      aliases: {},
      weights: [],
      assets: [],
      preprocess: null,
      examples: ["-blur smiling:person near forklift", "-blur person wearing_helmet", "sharp cracked_screen laptop"]
    }
  ],

  bundles: [
    {
      name: "starter",
      install_cmd: "picgrep install @bundle/starter",
      description: "Full starter pack: quality + color + YOLOX-S + RapidOCR PP-OCRv4 (~49 MB).",
      packages: ["core/quality", "core/color", "yolo/coco", "ocr/rapid"]
    },
    {
      name: "qa",
      install_cmd: "picgrep install @bundle/qa",
      description: "Playwright/CI screenshots, UI regressions & OCR error checks (~15 MB).",
      packages: ["core/quality", "core/color", "ocr/rapid"]
    },
    {
      name: "ecommerce",
      install_cmd: "picgrep install @bundle/ecommerce",
      description: "Product photo QA: sharpness, crop colors & COCO object detection (~34 MB).",
      packages: ["core/quality", "core/color", "yolo/coco"]
    }
  ],

  useCases: [
    {
      id: "qa-playwright",
      category: "deterministic",
      title: "Playwright / CI Screenshot Errors",
      keywords: ["playwright", "qa", "ci", "screenshot", "error", "500", "ui", "ocr", "text"],
      support: "full",
      support_label: "100% Deterministic",
      packs: ["core/quality", "ocr/rapid"],
      install_cmd: "picgrep install @bundle/qa",
      query: '-blur text:"Error 500" | text:/50[0-9] Bad Gateway/',
      note: "No vLLM needed. Deterministic OCR + standard grep exit codes (0/1/2) for CI."
    },
    {
      id: "dataset-curation",
      category: "deterministic",
      title: "ML Dataset Curation & Exact Counting",
      keywords: ["dataset", "ml", "cv", "blur", "dark", "count", "cat", "dog", "sofa"],
      support: "full",
      support_label: "100% Deterministic",
      packs: ["core/quality", "yolo/coco"],
      install_cmd: "picgrep install @bundle/ecommerce",
      query: "-blur -dark cat{2} on sofa -dog",
      note: "Skips blurry/dark images at ~0.3ms before YOLOX-S runs."
    },
    {
      id: "ecommerce-color-spatial",
      category: "deterministic",
      title: "E-Commerce Color + Spatial + Banner",
      keywords: ["ecommerce", "product", "color", "red", "mug", "laptop", "sale", "banner"],
      support: "full",
      support_label: "100% Deterministic",
      packs: ["core/quality", "core/color", "yolo/coco", "ocr/rapid"],
      install_cmd: "picgrep install @bundle/starter",
      query: '-blur red mug~0.8 left-of laptop @center text:/SALE|OFF/',
      note: "Cross-modality join: Quality + YOLOX-S + Crop Color + OCR in one query."
    },
    {
      id: "invoice-receipts",
      category: "deterministic",
      title: "Invoice / Receipt Regex & Anchor",
      keywords: ["invoice", "receipt", "regex", "ocr", "document", "anchor"],
      support: "full",
      support_label: "100% Deterministic",
      packs: ["core/quality", "ocr/rapid"],
      install_cmd: "picgrep install @bundle/qa",
      query: '-blur text:/INV-\\d{4,}/ @top-right',
      note: "Exact regex + spatial anchor verification with zero LLM tokens."
    },
    {
      id: "ppe-safety-vllm",
      category: "hybrid",
      title: "Safety / PPE Compliance (Helmet + Forklift)",
      keywords: ["ppe", "helmet", "safety", "forklift", "factory", "vllm", "vlm"],
      support: "hybrid",
      support_label: "Hybrid: picgrep + vLLM",
      packs: ["core/quality", "yolo/coco", "vllm/vision-handoff"],
      install_cmd: "picgrep install @bundle/ecommerce",
      query: "-blur person wearing_helmet near forklift",
      note: "picgrep filters sharp frames with `person` first; vLLM checks `wearing_helmet` & `forklift`."
    },
    {
      id: "emotion-action-vllm",
      category: "hybrid",
      title: "Expressions & Fine-Grained Actions",
      keywords: ["smiling", "emotion", "happy", "action", "holding", "vllm", "vlm"],
      support: "hybrid",
      support_label: "Hybrid: picgrep + vLLM",
      packs: ["core/quality", "yolo/coco", "vllm/vision-handoff"],
      install_cmd: "picgrep install @bundle/ecommerce",
      query: "-blur smiling:person near mug",
      note: "YOLOX-S finds `person` + `mug`; vLLM verifies `smiling` on the contact sheet."
    },
    {
      id: "damaged-product-vllm",
      category: "hybrid",
      title: "Visual Defect / Cracked Screen QA",
      keywords: ["defect", "damage", "cracked", "scratch", "broken", "vllm", "vlm"],
      support: "hybrid",
      support_label: "Hybrid: picgrep + vLLM",
      packs: ["core/quality", "yolo/coco", "vllm/vision-handoff"],
      install_cmd: "picgrep install @bundle/ecommerce",
      query: "-blur cracked_screen laptop",
      note: "Pre-filter sharp `laptop` frames with picgrep, inspect survivors with vLLM."
    },
    {
      id: "custom-onnx-factory",
      category: "custom",
      title: "Custom Team-Trained ONNX Detector",
      keywords: ["custom", "onnx", "train", "pcb", "warehouse", "private", "registry"],
      support: "custom",
      support_label: "Tier-1 Custom ONNX",
      packs: ["core/quality", "yolo/coco"],
      install_cmd: "picgrep registry add corp ./my-registry && picgrep install factory/defect",
      query: "-blur factory:solder_bridge{1,} -dark",
      note: "Zero Python: write one `manifest.yaml` pointing to your `.onnx` + SHA-256."
    }
  ]
};
