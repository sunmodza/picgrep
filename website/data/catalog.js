// Synced directly with `registry/packages/` & `registry/bundles/` in the picgrep repository.
window.PICGREP_CATALOG = {
  version: "0.1.0",
  packs: [
    {
      id: "core/quality",
      namespace: "core",
      version: "1.0.0",
      tier: "Tier 1 · Built-in",
      role: "classifier",
      cost: "very_low",
      est_ms: 0.5,
      license: "MIT",
      commercial: true,
      runner: "builtin/quality",
      download_mb: 0,
      default_installed: true,
      summary: "Deterministic Laplacian sharpness, exposure, resolution, and aspect-ratio heuristics.",
      summary_th: "ตรวจภาพเบลอ/คมชัด, แสงมืด/สว่าง, สัดส่วนภาพ และความละเอียดแบบ Zero-Dependency (~0.5ms)",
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
      tier: "Tier 1 · Built-in",
      role: "enricher",
      cost: "very_low",
      est_ms: 0.4,
      license: "MIT",
      commercial: true,
      runner: "builtin/color",
      download_mb: 0,
      default_installed: true,
      summary: "HSV dominant color classifier for whole images AND per-bounding-box object crops.",
      summary_th: "แยกสีหลักทั้งภาพและสีเฉพาะกรอบวัตถุ (เช่น red mug, blue car) ด้วย HSV (~0.4ms)",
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
      tier: "Tier 1 · Zero-Code ONNX",
      role: "detector",
      cost: "medium",
      est_ms: 12.0,
      license: "Apache-2.0",
      commercial: true,
      runner: "onnx-yolo",
      download_mb: 34.2,
      default_installed: false,
      summary: "80-class COCO object detector (Official Megvii YOLOX-S) with exact counts, spatial relations & @anchors.",
      summary_th: "ตรวจจับวัตถุ 80 คลาสมาตรฐาน COCO (YOLOX-S) รองรับการนับจำนวนเป๊ะ ๆ และความสัมพันธ์เชิงพื้นที่",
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
      tier: "Tier 1 · Zero-Code ONNX",
      role: "ocr",
      cost: "medium",
      est_ms: 35.0,
      license: "Apache-2.0",
      commercial: true,
      runner: "onnx-ocr",
      download_mb: 14.9,
      default_installed: false,
      summary: "2-stage RapidOCR PP-OCRv4 (DBNet detector + CTC recognizer + 6,623-char dictionary) for exact text & regex.",
      summary_th: "อ่านข้อความจากภาพหน้าจอ ใบเสร็จ และป้ายสินค้า (PP-OCRv4 det+rec) รองรับทั้งข้อความตรงตัว, Regex และ @anchor",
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
          sha256: "28b2362ad4ab2dc38769aa72feb535e3a9ddb3fd2a7585a05920e6393b1dc7f7",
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
      tier: "Tier 1 · Open-Vocab ONNX",
      role: "open_vocab",
      cost: "high",
      est_ms: 80.0,
      license: "MIT",
      commercial: true,
      runner: "onnx-clip",
      download_mb: 289.0,
      default_installed: false,
      summary: "Open-vocabulary zero-shot whole-image matcher for coarse scene vibes (indoor/outdoor/night/custom concepts).",
      summary_th: "คัดกรองแนวภาพกว้าง ๆ แบบ Open-Vocab (เช่น indoor, night, screenshot) — ใช้เป็นด่านหลังสุดหลัง short-circuit",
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
      tier: "Tier 2 · vLLM / VLM Plugin",
      role: "vlm",
      cost: "very_high",
      est_ms: 450.0,
      license: "Apache-2.0 (Qwen2.5-VL / Gemma-3)",
      commercial: true,
      runner: "plugin/http (OpenAI-compatible vLLM)",
      download_mb: 0,
      default_installed: false,
      is_ecosystem: true,
      summary: "High-precision Vision-Language reasoning, fine-grained actions/PPE/defect checks, and open-world grounding via vLLM.",
      summary_th: "ใช้เมื่อต้องเข้าใจบริบทซับซ้อน กิริยา อารมณ์ PPE รอยตำหนิเฉพาะทาง หรือวัตถุนอก COCO — แนะนำให้ picgrep คัดภาพทิ้งก่อนแล้วส่งเฉพาะตัวที่รอดเข้า vLLM",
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
      description: "Complete ready-to-run pack: quality heuristics + color enricher + YOLOX-S COCO + RapidOCR PP-OCRv4 (~49 MB total).",
      description_th: "ชุดเริ่มต้นครบเครื่องพร้อมใช้จริงทันที: ตรวจภาพเบลอ/สี + ตรวจวัตถุ 80 คลาส + อ่านข้อความ OCR (~49 MB)",
      packages: ["core/quality", "core/color", "yolo/coco", "ocr/rapid"]
    },
    {
      name: "qa",
      install_cmd: "picgrep install @bundle/qa",
      description: "Lightweight bundle for Playwright/CI screenshots, UI regressions, and OCR error detection (~15 MB).",
      description_th: "ชุดเบาสำหรับ QA/CI ตรวจสกรีนช็อต Playwright หาข้อความ Error / เลขบิล (~15 MB)",
      packages: ["core/quality", "core/color", "ocr/rapid"]
    },
    {
      name: "ecommerce",
      install_cmd: "picgrep install @bundle/ecommerce",
      description: "Product photo QA: sharpness, exposure, crop color enrichment, and COCO object detection (~34 MB).",
      description_th: "ชุดคัดคุณภาพภาพสินค้า E-commerce: เช็กคมชัด + สีวัตถุ + ตรวจจับสินค้า (~34 MB)",
      packages: ["core/quality", "core/color", "yolo/coco"]
    }
  ],

  useCases: [
    {
      id: "qa-playwright",
      category: "deterministic",
      title: "Playwright / CI Screenshot Error Check",
      title_th: "ตรวจ Playwright / UI Screenshot หา Error 500 หรือป้ายเตือน",
      keywords: ["playwright", "qa", "ci", "screenshot", "error", "500", "ui", "ocr", "text", "สกรีนช็อต", "ทดสอบเว็บ", "ข้อความ"],
      support: "full",
      support_label: "100% Deterministic (No vLLM)",
      packs: ["core/quality", "ocr/rapid"],
      install_cmd: "picgrep install @bundle/qa",
      query: '-blur text:"Error 500" | text:/50[0-9] Bad Gateway/',
      why_vlm: "ไม่ต้องใช้ vLLM — `core/quality` ตัดภาพเสียทิ้งก่อน แล้ว `ocr/rapid` จับข้อความ/Regex แม่นยำและคืน Exit Code 0/1 ให้ CI ทันที"
    },
    {
      id: "dataset-curation",
      category: "deterministic",
      title: "ML Dataset Curation (Remove Blurry/Dark + Exact Object Count)",
      title_th: "คัดกรอง Dataset ภาพหมื่นรูป (ตัดภาพเบลอ/มืด + นับวัตถุเป๊ะ ๆ)",
      keywords: ["dataset", "ml", "cv", "blur", "dark", "count", "cat", "dog", "sofa", "คัดภาพ", "เบลอ", "นับจำนวน", "แมว", "หมา"],
      support: "full",
      support_label: "100% Deterministic (No vLLM)",
      packs: ["core/quality", "yolo/coco"],
      install_cmd: "picgrep install @bundle/ecommerce",
      query: "-blur -dark cat{2} on sofa -dog",
      why_vlm: "ไม่ต้องใช้ vLLM — 3-Valued Short-Circuit ตัดภาพเบลอและมืดทิ้งตั้งแต่ Stage 1 (~0.5ms) ก่อนถึง YOLO ทำให้ประหยัดเวลาจริงมหาศาล"
    },
    {
      id: "ecommerce-color-spatial",
      category: "deterministic",
      title: "E-Commerce Product Color + Spatial + Promo Banner",
      title_th: "คัดภาพสินค้า E-commerce (แก้วสีแดงข้างโน้ตบุ๊ก + ป้ายโปรโมชัน)",
      keywords: ["ecommerce", "product", "color", "red", "mug", "laptop", "sale", "banner", "สินค้า", "สีแดง", "แก้ว", "โปรโมชัน"],
      support: "full",
      support_label: "100% Deterministic (No vLLM)",
      packs: ["core/quality", "core/color", "yolo/coco", "ocr/rapid"],
      install_cmd: "picgrep install @bundle/starter",
      query: '-blur red mug~0.8 left-of laptop @center text:/SALE|OFF/',
      why_vlm: "ไม่ต้องใช้ vLLM — รวม Cross-Modality ทั้ง Quality + YOLO + Crop Color Enricher + OCR ในคิวรีเดียว พร้อมออก Contact Sheet"
    },
    {
      id: "invoice-receipts",
      category: "deterministic",
      title: "Receipt / Invoice Regex & Frame Anchor Search",
      title_th: "ค้นหาใบเสร็จ / ใบแจ้งหนี้ด้วยเลข INV มุมขวาบน",
      keywords: ["invoice", "receipt", "regex", "ocr", "document", "anchor", "ใบเสร็จ", "ใบแจ้งหนี้", "เอกสาร", "เลขที่"],
      support: "full",
      support_label: "100% Deterministic (No vLLM)",
      packs: ["core/quality", "ocr/rapid"],
      install_cmd: "picgrep install @bundle/qa",
      query: '-blur text:/INV-\\d{4,}/ @top-right',
      why_vlm: "ไม่ต้องใช้ vLLM — จับข้อความด้วย Regex และตรวจพิกัด `@top-right` แบบ Deterministic 100%"
    },
    {
      id: "cctv-filtering",
      category: "deterministic",
      title: "CCTV Frame Filtering (People/Cars in Frame Zone)",
      title_th: "กรองเฟรมกล้องวงจรปิด (หารถหรือคนในโซนล่างซ้าย + ตัดเฟรมมืด)",
      keywords: ["cctv", "camera", "car", "person", "truck", "surveillance", "กล้องวงจรปิด", "รถ", "คน", "โซน"],
      support: "full",
      support_label: "100% Deterministic (No vLLM)",
      packs: ["core/quality", "yolo/coco"],
      install_cmd: "picgrep install @bundle/ecommerce",
      query: "-dark (person+ | car+) @bottom-left",
      why_vlm: "ไม่ต้องใช้ vLLM — สแกนสตรีมมิ่งด้วย Bounded Channel คุม RAM คงที่แม้สแกน 100,000+ เฟรม"
    },
    {
      id: "ppe-safety-vllm",
      category: "hybrid",
      title: "Factory Safety / PPE Compliance (Helmet + Forklift)",
      title_th: "ตรวจความปลอดภัยโรงงาน (คนใส่หมวกนิรภัยใกล้รถโฟล์คลิฟต์)",
      keywords: ["ppe", "helmet", "safety", "forklift", "factory", "vllm", "vlm", "โรงงาน", "หมวกนิรภัย", "โฟล์คลิฟต์", "ความปลอดภัย"],
      support: "hybrid",
      support_label: "Hybrid: picgrep Pre-Filter + vLLM",
      packs: ["core/quality", "yolo/coco", "vllm/vision-handoff"],
      install_cmd: "picgrep install @bundle/ecommerce",
      query: "-blur person wearing_helmet near forklift",
      why_vlm: "ต้องใช้ vLLM (หรือ Custom ONNX) สำหรับ `wearing_helmet` และ `forklift` ที่อยู่นอก 80 คลาส COCO — ใช้ `picgrep` คัดเฉพาะภาพคมชัดที่มี `person` ก่อน ลดจำนวนภาพที่ต้องส่งเข้า vLLM ได้ 70–95%"
    },
    {
      id: "emotion-action-vllm",
      category: "hybrid",
      title: "Human Expression / Action Verification (Smiling, Holding)",
      title_th: "คัดภาพคนยิ้ม / กิริยาเฉพาะทาง (เช่น คนกำลังยิ้มข้างแก้วกาแฟ)",
      keywords: ["smiling", "emotion", "happy", "action", "holding", "vllm", "vlm", "ยิ้ม", "อารมณ์", "กิริยา", "ท่าทาง"],
      support: "hybrid",
      support_label: "Hybrid: picgrep Pre-Filter + vLLM",
      packs: ["core/quality", "yolo/coco", "vllm/vision-handoff"],
      install_cmd: "picgrep install @bundle/ecommerce",
      query: "-blur smiling:person near mug",
      why_vlm: "`person` และ `mug` (alias `cup`) ตรวจจับได้ด้วย `yolo/coco` ส่วนคุณลักษณะ `smiling` ใช้ vLLM (เช่น Qwen2.5-VL) ตรวจเฉพาะภาพ/Contact Sheet ที่ผ่านด่านแรก"
    },
    {
      id: "damaged-product-vllm",
      category: "hybrid",
      title: "Visual Defect / Scratched / Cracked Product QA",
      title_th: "ตรวจสภาพสินค้าชำรุด / หน้าจอแตก / กล่องบุบ",
      keywords: ["defect", "damage", "cracked", "scratch", "broken", "pcb", "vllm", "vlm", "ชำรุด", "แตก", "รอยขีดข่วน", "บุบ"],
      support: "hybrid",
      support_label: "Hybrid: picgrep + vLLM (or Custom ONNX)",
      packs: ["core/quality", "yolo/coco", "vllm/vision-handoff"],
      install_cmd: "picgrep install @bundle/ecommerce",
      query: "-blur cracked_screen laptop",
      why_vlm: "ใช้ `picgrep` คัดภาพคมชัดที่มี `laptop` ออกมาเป็น Contact Sheet แล้วให้ vLLM วินิจฉัย `cracked_screen` (หรือถ้ามี Dataset เอง สามารถเทรน YOLO `.onnx` เสียบเป็น Tier-1 ได้เลย)"
    },
    {
      id: "custom-onnx-factory",
      category: "custom",
      title: "Custom Team-Trained ONNX Detector (Zero Python Code)",
      title_th: "เสียบโมเดล .onnx ที่ทีมเทรนเอง (เช่น ตรวจจุดบัดกรี PCB / กล่องคลังสินค้า)",
      keywords: ["custom", "onnx", "train", "pcb", "warehouse", "private", "registry", "เทรนเอง", "โมเดลเฉพาะทาง", "คลังสินค้า"],
      support: "custom",
      support_label: "Tier-1 Zero-Code Custom ONNX",
      packs: ["core/quality", "yolo/coco"],
      install_cmd: "picgrep registry add corp ./my-registry && picgrep install factory/defect",
      query: '-blur factory:solder_bridge{1,} -dark',
      why_vlm: "ไม่ต้องใช้ vLLM และไม่ต้องเขียนโค้ด Python — เขียนแค่ `manifest.yaml` ชี้ไฟล์ `.onnx` พร้อมตั้งค่า `preprocess` แล้วใช้ namespace `factory:class` ได้ทันที"
    },
    {
      id: "agent-mcp-triage",
      category: "deterministic",
      title: "AI Coding Agent Vision Triage via MCP + Contact Sheet",
      title_th: "ให้ AI Agent (Claude Code / Gemini CLI / Codex) ค้นภาพผ่าน MCP",
      keywords: ["mcp", "agent", "claude", "gemini", "codex", "contact sheet", "เอเจนต์", "vlm"],
      support: "full",
      support_label: "Native MCP Server (`picgrep mcp`)",
      packs: ["core/quality", "core/color", "yolo/coco", "ocr/rapid"],
      install_cmd: "picgrep install @bundle/starter",
      query: '-blur red mug left-of laptop text:"MEGA SALE"',
      why_vlm: "Agent เรียก `picgrep_plan` เช็กแพ็กเกจก่อน แล้วเรียก `picgrep_contact_sheet` รวมภาพที่ผ่านเป็นตารางเดียวพร้อมกรอบสี — ประหยัด token VLM ได้ 10x–50x"
    }
  ]
};
