// Auto-synced with all 22 verified manifests in registry/packages/ & 8 bundles in registry/bundles/
window.PICGREP_CATALOG = {
    "version":  "0.1.0",
    "packs":  [
                  {
                      "id":  "core/quality",
                      "namespace":  "core",
                      "version":  "1.0.0",
                      "tier":  "Built-in",
                      "role":  "classifier",
                      "raw_role":  "classifier",
                      "cost":  "very_low",
                      "est_ms":  0.5,
                      "license":  "MIT",
                      "commercial":  true,
                      "runner":  "builtin/quality",
                      "download_mb":  0,
                      "is_ecosystem":  false,
                      "summary":  "Built-in deterministic image quality, sharpness, exposure, and aspect-ratio heuristics.",
                      "tags":  [
                                   "blur",
                                   "sharp",
                                   "dark",
                                   "bright",
                                   "overexposed",
                                   "underexposed",
                                   "portrait",
                                   "landscape",
                                   "square",
                                   "lowres",
                                   "hd"
                               ],
                      "classes":  [

                                  ],
                      "aliases":  {
                                      "blurry":  "blur",
                                      "dim":  "dark",
                                      "highres":  "hd",
                                      "out_of_focus":  "blur"
                                  },
                      "weights":  [

                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "rgb",
                                         "scale":  "unit",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "-blur sharp",
                                       "-dark landscape hd",
                                       "blurry | underexposed"
                                   ]
                  },
                  {
                      "id":  "core/color",
                      "namespace":  "core",
                      "version":  "1.0.0",
                      "tier":  "Built-in",
                      "role":  "enricher",
                      "raw_role":  "enricher",
                      "cost":  "very_low",
                      "est_ms":  0.4,
                      "license":  "MIT",
                      "commercial":  true,
                      "runner":  "builtin/color",
                      "download_mb":  0,
                      "is_ecosystem":  false,
                      "summary":  "Built-in HSV dominant color enricher and scene color tagger.",
                      "tags":  [
                                   "red",
                                   "orange",
                                   "yellow",
                                   "green",
                                   "cyan",
                                   "blue",
                                   "purple",
                                   "pink",
                                   "white",
                                   "gray",
                                   "black",
                                   "brown"
                               ],
                      "classes":  [

                                  ],
                      "aliases":  {
                                      "crimson":  "red",
                                      "emerald":  "green",
                                      "grey":  "gray",
                                      "navy":  "blue",
                                      "violet":  "purple"
                                  },
                      "weights":  [

                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "rgb",
                                         "scale":  "unit",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "red mug",
                                       "-blur blue car",
                                       "core:orange"
                                   ]
                  },
                  {
                      "id":  "yolo/coco",
                      "namespace":  "yolo",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "detector",
                      "raw_role":  "detector",
                      "cost":  "medium",
                      "est_ms":  12.0,
                      "license":  "Apache-2.0",
                      "commercial":  true,
                      "runner":  "onnx-yolo",
                      "download_mb":  34.2,
                      "is_ecosystem":  false,
                      "summary":  "General-purpose 80-class COCO object detector (Megvii YOLOX-S) running via zero-code ONNX Runtime.",
                      "tags":  [

                               ],
                      "classes":  [
                                      "person",
                                      "bicycle",
                                      "car",
                                      "motorcycle",
                                      "airplane",
                                      "bus",
                                      "train",
                                      "truck",
                                      "boat",
                                      "traffic_light",
                                      "fire_hydrant",
                                      "stop_sign",
                                      "parking_meter",
                                      "bench",
                                      "bird",
                                      "cat",
                                      "dog",
                                      "horse",
                                      "sheep",
                                      "cow",
                                      "elephant",
                                      "bear",
                                      "zebra",
                                      "giraffe",
                                      "backpack",
                                      "umbrella",
                                      "handbag",
                                      "tie",
                                      "suitcase",
                                      "frisbee",
                                      "skis",
                                      "snowboard",
                                      "sports_ball",
                                      "kite",
                                      "baseball_bat",
                                      "baseball_glove",
                                      "skateboard",
                                      "surfboard",
                                      "tennis_racket",
                                      "bottle",
                                      "wine_glass",
                                      "cup",
                                      "fork",
                                      "coco_class_43",
                                      "spoon",
                                      "bowl",
                                      "banana",
                                      "apple",
                                      "sandwich",
                                      "orange",
                                      "broccoli",
                                      "carrot",
                                      "hot_dog",
                                      "pizza",
                                      "donut",
                                      "cake",
                                      "chair",
                                      "sofa",
                                      "potted_plant",
                                      "bed",
                                      "dining_table",
                                      "toilet",
                                      "tv",
                                      "laptop",
                                      "mouse",
                                      "remote",
                                      "keyboard",
                                      "cell_phone",
                                      "microwave",
                                      "oven",
                                      "toaster",
                                      "sink",
                                      "refrigerator",
                                      "book",
                                      "clock",
                                      "vase",
                                      "coco_class_76",
                                      "teddy_bear",
                                      "hair_drier",
                                      "toothbrush"
                                  ],
                      "aliases":  {
                                      "bike":  "bicycle",
                                      "couch":  "sofa",
                                      "human":  "person",
                                      "monitor":  "tv",
                                      "motorbike":  "motorcycle",
                                      "mug":  "cup",
                                      "phone":  "cell_phone",
                                      "plant":  "potted_plant",
                                      "screen":  "tv",
                                      "smartphone":  "cell_phone",
                                      "table":  "dining_table"
                                  },
                      "weights":  [
                                      {
                                          "size_mb":  34.2,
                                          "url":  "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
                                          "name":  "yolox_s.onnx",
                                          "sha256":  "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
                                      }
                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "bgr",
                                         "scale":  "raw255",
                                         "pad_value":  114,
                                         "letterbox_align":  "top_left",
                                         "decode_grid":  true,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "cat{2} on sofa -dog",
                                       "red mug~0.8 left-of laptop @center",
                                       "person{1,3} near car"
                                   ]
                  },
                  {
                      "id":  "yolo/coco-nano",
                      "namespace":  "yolo",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "detector",
                      "raw_role":  "detector",
                      "cost":  "low",
                      "est_ms":  4.5,
                      "license":  "Apache-2.0",
                      "commercial":  true,
                      "runner":  "onnx-yolo",
                      "download_mb":  3.5,
                      "is_ecosystem":  false,
                      "summary":  "Ultra-lightweight 80-class COCO detector (Megvii YOLOX-Nano, 3.5 MB) for laptops, edge, and CCTV.",
                      "tags":  [

                               ],
                      "classes":  [
                                      "person",
                                      "bicycle",
                                      "car",
                                      "motorcycle",
                                      "airplane",
                                      "bus",
                                      "train",
                                      "truck",
                                      "boat",
                                      "traffic_light",
                                      "fire_hydrant",
                                      "stop_sign",
                                      "parking_meter",
                                      "bench",
                                      "bird",
                                      "cat",
                                      "dog",
                                      "horse",
                                      "sheep",
                                      "cow",
                                      "elephant",
                                      "bear",
                                      "zebra",
                                      "giraffe",
                                      "backpack",
                                      "umbrella",
                                      "handbag",
                                      "tie",
                                      "suitcase",
                                      "frisbee",
                                      "skis",
                                      "snowboard",
                                      "sports_ball",
                                      "kite",
                                      "baseball_bat",
                                      "baseball_glove",
                                      "skateboard",
                                      "surfboard",
                                      "tennis_racket",
                                      "bottle",
                                      "wine_glass",
                                      "cup",
                                      "fork",
                                      "coco_class_43",
                                      "spoon",
                                      "bowl",
                                      "banana",
                                      "apple",
                                      "sandwich",
                                      "orange",
                                      "broccoli",
                                      "carrot",
                                      "hot_dog",
                                      "pizza",
                                      "donut",
                                      "cake",
                                      "chair",
                                      "sofa",
                                      "potted_plant",
                                      "bed",
                                      "dining_table",
                                      "toilet",
                                      "tv",
                                      "laptop",
                                      "mouse",
                                      "remote",
                                      "keyboard",
                                      "cell_phone",
                                      "microwave",
                                      "oven",
                                      "toaster",
                                      "sink",
                                      "refrigerator",
                                      "book",
                                      "clock",
                                      "vase",
                                      "coco_class_76",
                                      "teddy_bear",
                                      "hair_drier",
                                      "toothbrush"
                                  ],
                      "aliases":  {
                                      "bike":  "bicycle",
                                      "couch":  "sofa",
                                      "human":  "person",
                                      "monitor":  "tv",
                                      "motorbike":  "motorcycle",
                                      "mug":  "cup",
                                      "phone":  "cell_phone",
                                      "plant":  "potted_plant",
                                      "screen":  "tv",
                                      "smartphone":  "cell_phone",
                                      "table":  "dining_table"
                                  },
                      "weights":  [
                                      {
                                          "size_mb":  3.5,
                                          "url":  "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx",
                                          "name":  "yolox_nano.onnx",
                                          "sha256":  "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"
                                      }
                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "bgr",
                                         "scale":  "raw255",
                                         "pad_value":  114,
                                         "letterbox_align":  "top_left",
                                         "decode_grid":  true,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "-blur car+ @bottom-left",
                                       "person{2,} -dark"
                                   ]
                  },
                  {
                      "id":  "yolo/coco-tiny",
                      "namespace":  "yolo",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "detector",
                      "raw_role":  "detector",
                      "cost":  "low",
                      "est_ms":  7.5,
                      "license":  "Apache-2.0",
                      "commercial":  true,
                      "runner":  "onnx-yolo",
                      "download_mb":  19.3,
                      "is_ecosystem":  false,
                      "summary":  "Fast 80-class COCO detector (Megvii YOLOX-Tiny, 19.3 MB) balancing speed and accuracy.",
                      "tags":  [

                               ],
                      "classes":  [
                                      "person",
                                      "bicycle",
                                      "car",
                                      "motorcycle",
                                      "airplane",
                                      "bus",
                                      "train",
                                      "truck",
                                      "boat",
                                      "traffic_light",
                                      "fire_hydrant",
                                      "stop_sign",
                                      "parking_meter",
                                      "bench",
                                      "bird",
                                      "cat",
                                      "dog",
                                      "horse",
                                      "sheep",
                                      "cow",
                                      "elephant",
                                      "bear",
                                      "zebra",
                                      "giraffe",
                                      "backpack",
                                      "umbrella",
                                      "handbag",
                                      "tie",
                                      "suitcase",
                                      "frisbee",
                                      "skis",
                                      "snowboard",
                                      "sports_ball",
                                      "kite",
                                      "baseball_bat",
                                      "baseball_glove",
                                      "skateboard",
                                      "surfboard",
                                      "tennis_racket",
                                      "bottle",
                                      "wine_glass",
                                      "cup",
                                      "fork",
                                      "coco_class_43",
                                      "spoon",
                                      "bowl",
                                      "banana",
                                      "apple",
                                      "sandwich",
                                      "orange",
                                      "broccoli",
                                      "carrot",
                                      "hot_dog",
                                      "pizza",
                                      "donut",
                                      "cake",
                                      "chair",
                                      "sofa",
                                      "potted_plant",
                                      "bed",
                                      "dining_table",
                                      "toilet",
                                      "tv",
                                      "laptop",
                                      "mouse",
                                      "remote",
                                      "keyboard",
                                      "cell_phone",
                                      "microwave",
                                      "oven",
                                      "toaster",
                                      "sink",
                                      "refrigerator",
                                      "book",
                                      "clock",
                                      "vase",
                                      "coco_class_76",
                                      "teddy_bear",
                                      "hair_drier",
                                      "toothbrush"
                                  ],
                      "aliases":  {
                                      "bike":  "bicycle",
                                      "couch":  "sofa",
                                      "human":  "person",
                                      "monitor":  "tv",
                                      "motorbike":  "motorcycle",
                                      "mug":  "cup",
                                      "phone":  "cell_phone",
                                      "plant":  "potted_plant",
                                      "screen":  "tv",
                                      "smartphone":  "cell_phone",
                                      "table":  "dining_table"
                                  },
                      "weights":  [
                                      {
                                          "size_mb":  19.3,
                                          "url":  "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
                                          "name":  "yolox_tiny.onnx",
                                          "sha256":  "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"
                                      }
                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "bgr",
                                         "scale":  "raw255",
                                         "pad_value":  114,
                                         "letterbox_align":  "top_left",
                                         "decode_grid":  true,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "dog on sofa",
                                       "-blur person near bicycle"
                                   ]
                  },
                  {
                      "id":  "yolo/coco-m",
                      "namespace":  "yolo",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "detector",
                      "raw_role":  "detector",
                      "cost":  "medium",
                      "est_ms":  28.0,
                      "license":  "Apache-2.0",
                      "commercial":  true,
                      "runner":  "onnx-yolo",
                      "download_mb":  96.6,
                      "is_ecosystem":  false,
                      "summary":  "High-accuracy 80-class COCO detector (Megvii YOLOX-M, 96.6 MB) for dense scenes and small objects.",
                      "tags":  [

                               ],
                      "classes":  [
                                      "person",
                                      "bicycle",
                                      "car",
                                      "motorcycle",
                                      "airplane",
                                      "bus",
                                      "train",
                                      "truck",
                                      "boat",
                                      "traffic_light",
                                      "fire_hydrant",
                                      "stop_sign",
                                      "parking_meter",
                                      "bench",
                                      "bird",
                                      "cat",
                                      "dog",
                                      "horse",
                                      "sheep",
                                      "cow",
                                      "elephant",
                                      "bear",
                                      "zebra",
                                      "giraffe",
                                      "backpack",
                                      "umbrella",
                                      "handbag",
                                      "tie",
                                      "suitcase",
                                      "frisbee",
                                      "skis",
                                      "snowboard",
                                      "sports_ball",
                                      "kite",
                                      "baseball_bat",
                                      "baseball_glove",
                                      "skateboard",
                                      "surfboard",
                                      "tennis_racket",
                                      "bottle",
                                      "wine_glass",
                                      "cup",
                                      "fork",
                                      "coco_class_43",
                                      "spoon",
                                      "bowl",
                                      "banana",
                                      "apple",
                                      "sandwich",
                                      "orange",
                                      "broccoli",
                                      "carrot",
                                      "hot_dog",
                                      "pizza",
                                      "donut",
                                      "cake",
                                      "chair",
                                      "sofa",
                                      "potted_plant",
                                      "bed",
                                      "dining_table",
                                      "toilet",
                                      "tv",
                                      "laptop",
                                      "mouse",
                                      "remote",
                                      "keyboard",
                                      "cell_phone",
                                      "microwave",
                                      "oven",
                                      "toaster",
                                      "sink",
                                      "refrigerator",
                                      "book",
                                      "clock",
                                      "vase",
                                      "coco_class_76",
                                      "teddy_bear",
                                      "hair_drier",
                                      "toothbrush"
                                  ],
                      "aliases":  {
                                      "bike":  "bicycle",
                                      "couch":  "sofa",
                                      "human":  "person",
                                      "monitor":  "tv",
                                      "motorbike":  "motorcycle",
                                      "mug":  "cup",
                                      "phone":  "cell_phone",
                                      "plant":  "potted_plant",
                                      "screen":  "tv",
                                      "smartphone":  "cell_phone",
                                      "table":  "dining_table"
                                  },
                      "weights":  [
                                      {
                                          "size_mb":  96.6,
                                          "url":  "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx",
                                          "name":  "yolox_m.onnx",
                                          "sha256":  "21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f"
                                      }
                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "bgr",
                                         "scale":  "raw255",
                                         "pad_value":  114,
                                         "letterbox_align":  "top_left",
                                         "decode_grid":  true,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "-blur bottle{3,} on dining_table",
                                       "cat{2} on sofa -dog"
                                   ]
                  },
                  {
                      "id":  "yolo/coco-l",
                      "namespace":  "yolo",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "detector",
                      "raw_role":  "detector",
                      "cost":  "high",
                      "est_ms":  55.0,
                      "license":  "Apache-2.0",
                      "commercial":  true,
                      "runner":  "onnx-yolo",
                      "download_mb":  206.7,
                      "is_ecosystem":  false,
                      "summary":  "Flagship high-precision 80-class COCO detector (Megvii YOLOX-L, 206.7 MB) for dataset auditing.",
                      "tags":  [

                               ],
                      "classes":  [
                                      "person",
                                      "bicycle",
                                      "car",
                                      "motorcycle",
                                      "airplane",
                                      "bus",
                                      "train",
                                      "truck",
                                      "boat",
                                      "traffic_light",
                                      "fire_hydrant",
                                      "stop_sign",
                                      "parking_meter",
                                      "bench",
                                      "bird",
                                      "cat",
                                      "dog",
                                      "horse",
                                      "sheep",
                                      "cow",
                                      "elephant",
                                      "bear",
                                      "zebra",
                                      "giraffe",
                                      "backpack",
                                      "umbrella",
                                      "handbag",
                                      "tie",
                                      "suitcase",
                                      "frisbee",
                                      "skis",
                                      "snowboard",
                                      "sports_ball",
                                      "kite",
                                      "baseball_bat",
                                      "baseball_glove",
                                      "skateboard",
                                      "surfboard",
                                      "tennis_racket",
                                      "bottle",
                                      "wine_glass",
                                      "cup",
                                      "fork",
                                      "coco_class_43",
                                      "spoon",
                                      "bowl",
                                      "banana",
                                      "apple",
                                      "sandwich",
                                      "orange",
                                      "broccoli",
                                      "carrot",
                                      "hot_dog",
                                      "pizza",
                                      "donut",
                                      "cake",
                                      "chair",
                                      "sofa",
                                      "potted_plant",
                                      "bed",
                                      "dining_table",
                                      "toilet",
                                      "tv",
                                      "laptop",
                                      "mouse",
                                      "remote",
                                      "keyboard",
                                      "cell_phone",
                                      "microwave",
                                      "oven",
                                      "toaster",
                                      "sink",
                                      "refrigerator",
                                      "book",
                                      "clock",
                                      "vase",
                                      "coco_class_76",
                                      "teddy_bear",
                                      "hair_drier",
                                      "toothbrush"
                                  ],
                      "aliases":  {
                                      "bike":  "bicycle",
                                      "couch":  "sofa",
                                      "human":  "person",
                                      "monitor":  "tv",
                                      "motorbike":  "motorcycle",
                                      "mug":  "cup",
                                      "phone":  "cell_phone",
                                      "plant":  "potted_plant",
                                      "screen":  "tv",
                                      "smartphone":  "cell_phone",
                                      "table":  "dining_table"
                                  },
                      "weights":  [
                                      {
                                          "size_mb":  206.7,
                                          "url":  "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.onnx",
                                          "name":  "yolox_l.onnx",
                                          "sha256":  "7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411"
                                      }
                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "bgr",
                                         "scale":  "raw255",
                                         "pad_value":  114,
                                         "letterbox_align":  "top_left",
                                         "decode_grid":  true,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "-blur cell_phone near laptop",
                                       "cat{2} on sofa -dog"
                                   ]
                  },
                  {
                      "id":  "face/yolo",
                      "namespace":  "face",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "detector",
                      "raw_role":  "detector",
                      "cost":  "low",
                      "est_ms":  8.0,
                      "license":  "MIT",
                      "commercial":  true,
                      "runner":  "onnx-yolo",
                      "download_mb":  11.6,
                      "is_ecosystem":  false,
                      "summary":  "Fast human face detector (YOLOv8n-Face) for portrait counting, group photos, and privacy filtering.",
                      "tags":  [

                               ],
                      "classes":  [
                                      "face"
                                  ],
                      "aliases":  {
                                      "faces":  "face",
                                      "headshot":  "face"
                                  },
                      "weights":  [
                                      {
                                          "size_mb":  11.6,
                                          "url":  "https://huggingface.co/deepghs/yolo-face/resolve/main/yolov8n-face/model.onnx",
                                          "name":  "yolov8n_face.onnx",
                                          "sha256":  "fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046"
                                      }
                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "rgb",
                                         "scale":  "unit",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "-blur face{2,} @center",
                                       "face{1} portrait -blur"
                                   ]
                  },
                  {
                      "id":  "plate/anpr",
                      "namespace":  "plate",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "detector",
                      "raw_role":  "detector",
                      "cost":  "medium",
                      "est_ms":  14.0,
                      "license":  "Apache-2.0",
                      "commercial":  true,
                      "runner":  "onnx-yolo",
                      "download_mb":  36.1,
                      "is_ecosystem":  false,
                      "summary":  "Vehicle license plate detector (YOLOv11 ONNX) for traffic, parking, and CCTV ANPR workflows.",
                      "tags":  [

                               ],
                      "classes":  [
                                      "license_plate"
                                  ],
                      "aliases":  {
                                      "car_plate":  "license_plate",
                                      "number_plate":  "license_plate",
                                      "plate":  "license_plate"
                                  },
                      "weights":  [
                                      {
                                          "size_mb":  36.1,
                                          "url":  "https://huggingface.co/wesleyerick/brazilian-license-plate-detector-yolov11-onnx/resolve/main/best.onnx",
                                          "name":  "license_plate_yolov11.onnx",
                                          "sha256":  "db04699e99517db252e0fa4a992c330b3d8ab365f9045fe9fc00d7489b265a07"
                                      }
                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "rgb",
                                         "scale":  "unit",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "-blur car license_plate text:/[A-Z]{2,3}/",
                                       "license_plate @bottom"
                                   ]
                  },
                  {
                      "id":  "doc/layout",
                      "namespace":  "doc",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "detector",
                      "raw_role":  "detector",
                      "cost":  "high",
                      "est_ms":  42.0,
                      "license":  "MIT",
                      "commercial":  true,
                      "runner":  "onnx-yolo",
                      "download_mb":  71.8,
                      "is_ecosystem":  false,
                      "summary":  "Document layout detector (DocLayout-YOLO) finding titles, tables, figures, formulas, and captions in PDFs/scans.",
                      "tags":  [

                               ],
                      "classes":  [
                                      "doc_title",
                                      "plain_text",
                                      "abandon",
                                      "figure",
                                      "figure_caption",
                                      "doc_table",
                                      "table_caption",
                                      "table_footnote",
                                      "isolate_formula",
                                      "formula_caption"
                                  ],
                      "aliases":  {
                                      "chart":  "figure",
                                      "diagram":  "figure",
                                      "equation":  "isolate_formula",
                                      "formula":  "isolate_formula",
                                      "heading":  "doc_title"
                                  },
                      "weights":  [
                                      {
                                          "size_mb":  71.8,
                                          "url":  "https://huggingface.co/wybxc/DocLayout-YOLO-DocStructBench-onnx/resolve/main/doclayout_yolo_docstructbench_imgsz1024.onnx",
                                          "name":  "doclayout_yolo_docstructbench_imgsz1024.onnx",
                                          "sha256":  "fece9af02f618b603ff7921ccec6861d13e7e1f9830e091dfb7e8ad9311e5b21"
                                      }
                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "rgb",
                                         "scale":  "unit",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "-blur doc_table text:/Total|USD/",
                                       "figure above figure_caption",
                                       "isolate_formula"
                                   ]
                  },
                  {
                      "id":  "safety/fire-smoke",
                      "namespace":  "safety",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "detector",
                      "raw_role":  "detector",
                      "cost":  "low",
                      "est_ms":  8.5,
                      "license":  "MIT",
                      "commercial":  true,
                      "runner":  "onnx-yolo",
                      "download_mb":  11.7,
                      "is_ecosystem":  false,
                      "summary":  "CCTV fire and smoke hazard detector (YOLOv8n ONNX) for warehouse, industrial, and drone monitoring.",
                      "tags":  [

                               ],
                      "classes":  [
                                      "fire",
                                      "smoke"
                                  ],
                      "aliases":  {
                                      "flame":  "fire",
                                      "wildfire":  "fire"
                                  },
                      "weights":  [
                                      {
                                          "size_mb":  11.7,
                                          "url":  "https://huggingface.co/tanzfisch/fire-smoke-yolov8n-onnx/resolve/main/fire-smoke-yolov8n.onnx",
                                          "name":  "fire_smoke_yolov8n.onnx",
                                          "sha256":  "e0f424ebecedd80ba9be95e06d22a68015098762ceecade0eebfd3029a35f48c"
                                      }
                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "rgb",
                                         "scale":  "unit",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "-blur fire | smoke",
                                       "smoke near car"
                                   ]
                  },
                  {
                      "id":  "ocr/rapid",
                      "namespace":  "ocr",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "ocr",
                      "raw_role":  "ocr",
                      "cost":  "medium",
                      "est_ms":  35.0,
                      "license":  "Apache-2.0",
                      "commercial":  true,
                      "runner":  "onnx-ocr",
                      "download_mb":  14.9,
                      "is_ecosystem":  false,
                      "summary":  "Lightweight ONNX OCR text detector and recognizer for screenshots, receipts, and signs.",
                      "tags":  [

                               ],
                      "classes":  [

                                  ],
                      "aliases":  {

                                  },
                      "weights":  [
                                      {
                                          "size_mb":  4.5,
                                          "url":  "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
                                          "name":  "ch_PP-OCRv4_det_infer.onnx",
                                          "sha256":  "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"
                                      },
                                      {
                                          "size_mb":  10.4,
                                          "url":  "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx",
                                          "name":  "ch_PP-OCRv4_rec_infer.onnx",
                                          "sha256":  "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b"
                                      }
                                  ],
                      "assets":  [
                                     {
                                         "size_mb":  0.03,
                                         "url":  "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/ppocr_keys_v1.txt",
                                         "name":  "ppocr_keys_v1.txt",
                                         "sha256":  "a1c84d9bdb9ab29043c58896224d32941783eb821629618416dcb08f12886492"
                                     }
                                 ],
                      "preprocess":  {
                                         "color_order":  "bgr",
                                         "scale":  "symmetric",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  "ppocr_keys_v1.txt",
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "text:\"Error 500\"",
                                       "text:/INV-\\d+/ @top-right",
                                       "text:\"FRAGILE\" above bottle"
                                   ]
                  },
                  {
                      "id":  "ocr/english",
                      "namespace":  "ocr",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "ocr",
                      "raw_role":  "ocr",
                      "cost":  "low",
                      "est_ms":  22.0,
                      "license":  "Apache-2.0",
                      "commercial":  true,
                      "runner":  "onnx-ocr",
                      "download_mb":  10.9,
                      "is_ecosystem":  false,
                      "summary":  "Fast English-optimized RapidOCR (10.9 MB) for Playwright UI screenshots, logs, invoices, and signs.",
                      "tags":  [

                               ],
                      "classes":  [

                                  ],
                      "aliases":  {

                                  },
                      "weights":  [
                                      {
                                          "size_mb":  2.3,
                                          "url":  "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/en_PP-OCRv3_det_infer.onnx",
                                          "name":  "en_PP-OCRv3_det_infer.onnx",
                                          "sha256":  "f139598bc2af4e4b6fe98dec11574e30edfdd91fc94ac1425c18ace3bd5a866b"
                                      },
                                      {
                                          "size_mb":  8.6,
                                          "url":  "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv3/en_PP-OCRv3_rec_infer.onnx",
                                          "name":  "en_PP-OCRv3_rec_infer.onnx",
                                          "sha256":  "ef7abd8bd3629ae57ea2c28b425c1bd258a871b93fd2fe7c433946ade9b5d9ea"
                                      }
                                  ],
                      "assets":  [
                                     {
                                         "size_mb":  0,
                                         "url":  "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/dict/en_dict.txt",
                                         "name":  "en_dict.txt",
                                         "sha256":  "e1f9b09d757e60b89b6c5c701b40e4da62e44f9ff556b73959c50edda12cd530"
                                     }
                                 ],
                      "preprocess":  {
                                         "color_order":  "bgr",
                                         "scale":  "symmetric",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  "en_dict.txt",
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "text:\"Error 500\"",
                                       "text:/INV-\\d+/ @top-right"
                                   ]
                  },
                  {
                      "id":  "ocr/server",
                      "namespace":  "ocr",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "ocr",
                      "raw_role":  "ocr",
                      "cost":  "high",
                      "est_ms":  85.0,
                      "license":  "Apache-2.0",
                      "commercial":  true,
                      "runner":  "onnx-ocr",
                      "download_mb":  194.5,
                      "is_ecosystem":  false,
                      "summary":  "High-accuracy RapidOCR PP-OCRv4 Server (194 MB) for dense scanned documents, receipts, and tiny text.",
                      "tags":  [

                               ],
                      "classes":  [

                                  ],
                      "aliases":  {

                                  },
                      "weights":  [
                                      {
                                          "size_mb":  108.1,
                                          "url":  "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_server_infer.onnx",
                                          "name":  "ch_PP-OCRv4_det_server_infer.onnx",
                                          "sha256":  "cfa39a3f298f6d3fc71789834d15da36d11a6c59b489fc16ea4733728012f786"
                                      },
                                      {
                                          "size_mb":  86.3,
                                          "url":  "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_rec_server_infer.onnx",
                                          "name":  "ch_PP-OCRv4_rec_server_infer.onnx",
                                          "sha256":  "6a2676219be9907c7fc9cf61ebaa843bf2898777def567925b78886fcd90c07a"
                                      }
                                  ],
                      "assets":  [
                                     {
                                         "size_mb":  0.03,
                                         "url":  "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/ppocr_keys_v1.txt",
                                         "name":  "ppocr_keys_v1.txt",
                                         "sha256":  "a1c84d9bdb9ab29043c58896224d32941783eb821629618416dcb08f12886492"
                                     }
                                 ],
                      "preprocess":  {
                                         "color_order":  "bgr",
                                         "scale":  "symmetric",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  "ppocr_keys_v1.txt",
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "-blur text:/TOTAL\\s+\\$?\\d+/",
                                       "text:/Contract #\\d+/"
                                   ]
                  },
                  {
                      "id":  "safety/nsfw",
                      "namespace":  "safety",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "classifier",
                      "raw_role":  "classifier",
                      "cost":  "medium",
                      "est_ms":  18.0,
                      "license":  "Apache-2.0",
                      "commercial":  true,
                      "runner":  "onnx-classifier",
                      "download_mb":  83.3,
                      "is_ecosystem":  false,
                      "summary":  "Content moderation classifier (ViT INT8) to filter NSFW images from UGC, e-commerce, and ML datasets.",
                      "tags":  [
                                   "safe_content",
                                   "nsfw"
                               ],
                      "classes":  [

                                  ],
                      "aliases":  {
                                      "explicit":  "nsfw",
                                      "sfw":  "safe_content"
                                  },
                      "weights":  [
                                      {
                                          "size_mb":  83.3,
                                          "url":  "https://huggingface.co/onnx-community/nsfw_image_detection-ONNX/resolve/main/onnx/model_int8.onnx",
                                          "name":  "nsfw_vit_int8.onnx",
                                          "sha256":  "bdc941491cd09ae57a5f40b038a5cd64482fa4e2b5297747323c5cda31303920"
                                      }
                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "rgb",
                                         "scale":  "imagenet",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "-blur -nsfw safe_content",
                                       "nsfw"
                                   ]
                  },
                  {
                      "id":  "forensics/ai-detect",
                      "namespace":  "forensics",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "classifier",
                      "raw_role":  "classifier",
                      "cost":  "medium",
                      "est_ms":  18.0,
                      "license":  "Apache-2.0",
                      "commercial":  true,
                      "runner":  "onnx-classifier",
                      "download_mb":  83.3,
                      "is_ecosystem":  false,
                      "summary":  "Detect AI-generated images and deepfakes vs real photos (ViT INT8) for dataset hygiene and media verification.",
                      "tags":  [
                                   "artificial",
                                   "deepfake",
                                   "real_photo"
                               ],
                      "classes":  [

                                  ],
                      "aliases":  {
                                      "ai_generated":  "artificial",
                                      "authentic":  "real_photo",
                                      "synthetic":  "artificial"
                                  },
                      "weights":  [
                                      {
                                          "size_mb":  83.3,
                                          "url":  "https://huggingface.co/prithivMLmods/AI-vs-Deepfake-vs-Real-ONNX/resolve/main/onnx/model_int8.onnx",
                                          "name":  "ai_vs_deepfake_int8.onnx",
                                          "sha256":  "89efecdef6620470864559508b3016a1387eee0192f74a82b1f512fe067f0d6c"
                                      }
                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "rgb",
                                         "scale":  "imagenet",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "-blur real_photo -artificial -deepfake",
                                       "artificial | deepfake"
                                   ]
                  },
                  {
                      "id":  "forensics/deepfake",
                      "namespace":  "forensics",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "classifier",
                      "raw_role":  "classifier",
                      "cost":  "medium",
                      "est_ms":  18.0,
                      "license":  "Apache-2.0",
                      "commercial":  true,
                      "runner":  "onnx-classifier",
                      "download_mb":  83.3,
                      "is_ecosystem":  false,
                      "summary":  "Binary deepfake vs real-face classifier (ViT INT8) for media authenticity screening.",
                      "tags":  [
                                   "realism",
                                   "forged_face"
                               ],
                      "classes":  [

                                  ],
                      "aliases":  {
                                      "manipulated":  "forged_face",
                                      "real_face":  "realism"
                                  },
                      "weights":  [
                                      {
                                          "size_mb":  83.3,
                                          "url":  "https://huggingface.co/onnx-community/Deep-Fake-Detector-v2-Model-ONNX/resolve/main/onnx/model_int8.onnx",
                                          "name":  "deepfake_v2_int8.onnx",
                                          "sha256":  "d8238e449fc640c2f0959e36e8aa778bd006065c0a8af4c7f6f54c8be9c9d9e4"
                                      }
                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "rgb",
                                         "scale":  "imagenet",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "-blur face -forged_face",
                                       "forged_face"
                                   ]
                  },
                  {
                      "id":  "clip/open",
                      "namespace":  "clip",
                      "version":  "1.0.0",
                      "tier":  "Tier-1 ONNX",
                      "role":  "open_vocab",
                      "raw_role":  "open_vocab",
                      "cost":  "high",
                      "est_ms":  80.0,
                      "license":  "MIT",
                      "commercial":  true,
                      "runner":  "onnx-clip",
                      "download_mb":  145.6,
                      "is_ecosystem":  false,
                      "summary":  "Open-vocabulary zero-shot visual matcher via ONNX CLIP ViT-B/32 (INT8 quantized, SHA-256 verified).",
                      "tags":  [
                                   "indoor",
                                   "outdoor",
                                   "night",
                                   "daytime",
                                   "screenshot",
                                   "document",
                                   "product_photo"
                               ],
                      "classes":  [

                                  ],
                      "aliases":  {

                                  },
                      "weights":  [
                                      {
                                          "size_mb":  84.5,
                                          "url":  "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_int8.onnx",
                                          "name":  "clip_vit_b32_vision_int8.onnx",
                                          "sha256":  "0ab0c1b3ace708e539633af1744d5a95247fe4e14d3e08ff197ef82a6cb9bd93"
                                      },
                                      {
                                          "size_mb":  61.1,
                                          "url":  "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/text_model_int8.onnx",
                                          "name":  "clip_vit_b32_text_int8.onnx",
                                          "sha256":  "18845f2ccc35223bb7fec403383a131154b11ac0918df25cf51986df5efd3a21"
                                      }
                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "rgb",
                                         "scale":  "imagenet",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  null,
                      "examples":  [
                                       "-blur indoor",
                                       "night car",
                                       "-dark product_photo"
                                   ]
                  },
                  {
                      "id":  "vllm/qwen25-vl",
                      "namespace":  "vllm",
                      "version":  "0.1.0",
                      "tier":  "Tier-2 Plugin",
                      "role":  "vlm",
                      "raw_role":  "open_vocab",
                      "cost":  "high",
                      "est_ms":  420.0,
                      "license":  "Apache-2.0",
                      "commercial":  true,
                      "runner":  "plugin/http",
                      "download_mb":  0,
                      "is_ecosystem":  true,
                      "summary":  "Tier-2 HTTP bridge for local vLLM serving Qwen2.5-VL (grounding, complex attributes, PPE, and reasoning).",
                      "tags":  [
                                   "vlm_reasoning",
                                   "ppe_check",
                                   "defect_check",
                                   "emotion_check"
                               ],
                      "classes":  [

                                  ],
                      "aliases":  {

                                  },
                      "weights":  [

                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "rgb",
                                         "scale":  "unit",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  {
                                     "transport":  "http",
                                     "command":  [

                                                 ],
                                     "endpoint":  "http://127.0.0.1:8000/v1/picgrep/infer",
                                     "env_type":  "local_http"
                                 },
                      "examples":  [
                                       "-blur smiling:person near forklift",
                                       "-blur person wearing_helmet"
                                   ]
                  },
                  {
                      "id":  "vllm/gemma3-vision",
                      "namespace":  "vllm",
                      "version":  "0.1.0",
                      "tier":  "Tier-2 Plugin",
                      "role":  "vlm",
                      "raw_role":  "open_vocab",
                      "cost":  "high",
                      "est_ms":  350.0,
                      "license":  "Apache-2.0",
                      "commercial":  true,
                      "runner":  "plugin/http",
                      "download_mb":  0,
                      "is_ecosystem":  true,
                      "summary":  "Tier-2 HTTP bridge for local vLLM serving Gemma-3 Vision for fast semantic verification after picgrep pre-filtering.",
                      "tags":  [
                                   "gemma_vlm",
                                   "visual_qa"
                               ],
                      "classes":  [

                                  ],
                      "aliases":  {

                                  },
                      "weights":  [

                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "rgb",
                                         "scale":  "unit",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  {
                                     "transport":  "http",
                                     "command":  [

                                                 ],
                                     "endpoint":  "http://127.0.0.1:8000/v1/picgrep/infer",
                                     "env_type":  "local_http"
                                 },
                      "examples":  [
                                       "-blur cracked_screen laptop",
                                       "sharp messy_desk"
                                   ]
                  },
                  {
                      "id":  "ollama/vision",
                      "namespace":  "ollama",
                      "version":  "0.1.0",
                      "tier":  "Tier-2 Plugin",
                      "role":  "vlm",
                      "raw_role":  "open_vocab",
                      "cost":  "high",
                      "est_ms":  500.0,
                      "license":  "MIT",
                      "commercial":  true,
                      "runner":  "plugin/http",
                      "download_mb":  0,
                      "is_ecosystem":  true,
                      "summary":  "Tier-2 HTTP bridge for local Ollama vision models (qwen2.5vl / llama3.2-vision) on port 11434.",
                      "tags":  [
                                   "ollama_vlm"
                               ],
                      "classes":  [

                                  ],
                      "aliases":  {

                                  },
                      "weights":  [

                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "rgb",
                                         "scale":  "unit",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  {
                                     "transport":  "http",
                                     "command":  [

                                                 ],
                                     "endpoint":  "http://127.0.0.1:11434/api/picgrep",
                                     "env_type":  "local_http"
                                 },
                      "examples":  "-blur person holding_umbrella"
                  },
                  {
                      "id":  "grounding/dino",
                      "namespace":  "grounding",
                      "version":  "0.1.0",
                      "tier":  "Tier-2 Plugin",
                      "role":  "open_vocab",
                      "raw_role":  "open_vocab",
                      "cost":  "high",
                      "est_ms":  280.0,
                      "license":  "Apache-2.0",
                      "commercial":  true,
                      "runner":  "plugin/stdio",
                      "download_mb":  0,
                      "is_ecosystem":  true,
                      "summary":  "Tier-2 isolated uv plugin for Grounding DINO open-vocabulary bounding-box detection of arbitrary objects.",
                      "tags":  [
                                   "open_grounding"
                               ],
                      "classes":  [

                                  ],
                      "aliases":  {

                                  },
                      "weights":  [

                                  ],
                      "assets":  [

                                 ],
                      "preprocess":  {
                                         "color_order":  "rgb",
                                         "scale":  "unit",
                                         "pad_value":  114,
                                         "letterbox_align":  "center",
                                         "decode_grid":  false,
                                         "dict_file":  null,
                                         "use_space_char":  true
                                     },
                      "plugin":  {
                                     "transport":  "stdio",
                                     "command":  [
                                                     "uv",
                                                     "run",
                                                     "--with",
                                                     "transformers",
                                                     "python",
                                                     "-m",
                                                     "picgrep_grounding_dino"
                                                 ],
                                     "endpoint":  null,
                                     "env_type":  "uv_venv"
                                 },
                      "examples":  "-blur pallet{2,} near forklift"
                  }
              ],
    "bundles":  [
                    {
                        "install_cmd":  "picgrep install @bundle/starter",
                        "description":  "Default all-rounder: quality, color, YOLOX-S COCO, RapidOCR PP-OCRv4 (~49 MB).",
                        "name":  "starter",
                        "packages":  [
                                         "core/quality",
                                         "core/color",
                                         "yolo/coco",
                                         "ocr/rapid"
                                     ]
                    },
                    {
                        "install_cmd":  "picgrep install @bundle/lite",
                        "description":  "Ultra-light 3.5 MB pack for laptops \u0026 edge: quality, color, YOLOX-Nano.",
                        "name":  "lite",
                        "packages":  [
                                         "core/quality",
                                         "core/color",
                                         "yolo/coco-nano"
                                     ]
                    },
                    {
                        "install_cmd":  "picgrep install @bundle/qa",
                        "description":  "Playwright \u0026 CI English screenshot verification (~11 MB).",
                        "name":  "qa",
                        "packages":  [
                                         "core/quality",
                                         "core/color",
                                         "ocr/english"
                                     ]
                    },
                    {
                        "install_cmd":  "picgrep install @bundle/ecommerce",
                        "description":  "Product QA: sharpness, crop colors, YOLOX-S \u0026 English promo banner OCR (~45 MB).",
                        "name":  "ecommerce",
                        "packages":  [
                                         "core/quality",
                                         "core/color",
                                         "yolo/coco",
                                         "ocr/english"
                                     ]
                    },
                    {
                        "install_cmd":  "picgrep install @bundle/cctv",
                        "description":  "Surveillance \u0026 safety: YOLOX-Nano, face, license plates (ANPR) \u0026 fire/smoke (~63 MB).",
                        "name":  "cctv",
                        "packages":  [
                                         "core/quality",
                                         "core/color",
                                         "yolo/coco-nano",
                                         "face/yolo",
                                         "plate/anpr",
                                         "safety/fire-smoke"
                                     ]
                    },
                    {
                        "install_cmd":  "picgrep install @bundle/moderation",
                        "description":  "Dataset hygiene \u0026 UGC trust: blur, NSFW guard, AI/deepfake detector \u0026 face (~178 MB).",
                        "name":  "moderation",
                        "packages":  [
                                         "core/quality",
                                         "safety/nsfw",
                                         "forensics/ai-detect",
                                         "face/yolo"
                                     ]
                    },
                    {
                        "install_cmd":  "picgrep install @bundle/docs",
                        "description":  "PDF \u0026 scan intelligence: DocLayout tables/figures/titles + RapidOCR (~98 MB).",
                        "name":  "docs",
                        "packages":  [
                                         "core/quality",
                                         "doc/layout",
                                         "ocr/rapid",
                                         "ocr/english"
                                     ]
                    },
                    {
                        "install_cmd":  "picgrep install @bundle/pro",
                        "description":  "High-precision audit: YOLOX-M, PP-OCRv4 Server, face \u0026 CLIP ViT-B/32 INT8.",
                        "name":  "pro",
                        "packages":  [
                                         "core/quality",
                                         "core/color",
                                         "yolo/coco-m",
                                         "ocr/server",
                                         "face/yolo",
                                         "clip/open"
                                     ]
                    }
                ],
    "useCases":  [
                     {
                         "support_label":  "100% Deterministic",
                         "id":  "qa-playwright",
                         "category":  "deterministic",
                         "query":  "-blur text:\"Error 500\" | text:/50[0-9] Bad Gateway/",
                         "support":  "full",
                         "keywords":  [
                                          "playwright",
                                          "qa",
                                          "ci",
                                          "screenshot",
                                          "error",
                                          "500",
                                          "ui",
                                          "ocr",
                                          "text"
                                      ],
                         "note":  "11 MB bundle. Deterministic English OCR + standard grep exit codes (0/1/2) for CI.",
                         "title":  "Playwright / CI Screenshot Errors",
                         "install_cmd":  "picgrep install @bundle/qa",
                         "packs":  [
                                       "core/quality",
                                       "ocr/english"
                                   ]
                     },
                     {
                         "support_label":  "100% Deterministic",
                         "id":  "dataset-curation",
                         "category":  "deterministic",
                         "query":  "-blur -dark cat{2} on sofa -dog",
                         "support":  "full",
                         "keywords":  [
                                          "dataset",
                                          "ml",
                                          "cv",
                                          "blur",
                                          "dark",
                                          "count",
                                          "cat",
                                          "dog",
                                          "sofa"
                                      ],
                         "note":  "Skips blurry/dark images at ~0.3ms before YOLOX-S runs.",
                         "title":  "ML Dataset Curation \u0026 Exact Counting",
                         "install_cmd":  "picgrep install @bundle/starter",
                         "packs":  [
                                       "core/quality",
                                       "yolo/coco"
                                   ]
                     },
                     {
                         "support_label":  "100% Deterministic",
                         "id":  "dataset-hygiene",
                         "category":  "deterministic",
                         "query":  "-blur -nsfw real_photo -artificial -deepfake",
                         "support":  "full",
                         "keywords":  [
                                          "nsfw",
                                          "moderation",
                                          "ugc",
                                          "ai",
                                          "deepfake",
                                          "synthetic",
                                          "clean",
                                          "dataset",
                                          "safety"
                                      ],
                         "note":  "Purge blurry, NSFW, and AI-generated/deepfake images locally with zero API cost.",
                         "title":  "UGC Moderation \u0026 AI-Slop / Deepfake Filter",
                         "install_cmd":  "picgrep install @bundle/moderation",
                         "packs":  [
                                       "core/quality",
                                       "safety/nsfw",
                                       "forensics/ai-detect"
                                   ]
                     },
                     {
                         "support_label":  "100% Deterministic",
                         "id":  "cctv-anpr-fire",
                         "category":  "deterministic",
                         "query":  "-dark (fire | smoke) | (car license_plate text:/[A-Z]{2,3}/)",
                         "support":  "full",
                         "keywords":  [
                                          "cctv",
                                          "camera",
                                          "plate",
                                          "anpr",
                                          "car",
                                          "fire",
                                          "smoke",
                                          "surveillance",
                                          "traffic"
                                      ],
                         "note":  "Fast 3.5 MB YOLOX-Nano + ANPR plate box + fire/smoke detector.",
                         "title":  "CCTV License Plates (ANPR) + Fire/Smoke Alerts",
                         "install_cmd":  "picgrep install @bundle/cctv",
                         "packs":  [
                                       "core/quality",
                                       "yolo/coco-nano",
                                       "plate/anpr",
                                       "safety/fire-smoke",
                                       "ocr/english"
                                   ]
                     },
                     {
                         "support_label":  "100% Deterministic",
                         "id":  "doc-layout-tables",
                         "category":  "deterministic",
                         "query":  "-blur doc_table text:/Total|Invoice|USD/",
                         "support":  "full",
                         "keywords":  [
                                          "pdf",
                                          "document",
                                          "doc",
                                          "table",
                                          "figure",
                                          "formula",
                                          "invoice",
                                          "ocr",
                                          "layout"
                                      ],
                         "note":  "DocLayout-YOLO locates tables/figures/equations + RapidOCR verifies exact text.",
                         "title":  "PDF / Document Table, Figure \u0026 Formula Extraction",
                         "install_cmd":  "picgrep install @bundle/docs",
                         "packs":  [
                                       "core/quality",
                                       "doc/layout",
                                       "ocr/rapid"
                                   ]
                     },
                     {
                         "support_label":  "100% Deterministic",
                         "id":  "portrait-faces",
                         "category":  "deterministic",
                         "query":  "-blur face{2,4} @center",
                         "support":  "full",
                         "keywords":  [
                                          "face",
                                          "portrait",
                                          "selfie",
                                          "headshot",
                                          "group",
                                          "people",
                                          "photo"
                                      ],
                         "note":  "Exact face count + frame anchor check using 11.6 MB YOLOv8n-Face.",
                         "title":  "Portrait / Group Photo Face Counting \u0026 Framing",
                         "install_cmd":  "picgrep install face/yolo",
                         "packs":  [
                                       "core/quality",
                                       "face/yolo"
                                   ]
                     },
                     {
                         "support_label":  "100% Deterministic",
                         "id":  "ecommerce-color-spatial",
                         "category":  "deterministic",
                         "query":  "-blur red mug~0.8 left-of laptop @center text:/SALE|OFF/",
                         "support":  "full",
                         "keywords":  [
                                          "ecommerce",
                                          "product",
                                          "color",
                                          "red",
                                          "mug",
                                          "laptop",
                                          "sale",
                                          "banner"
                                      ],
                         "note":  "Cross-modality join: Quality + YOLOX-S + Crop Color + OCR in one query.",
                         "title":  "E-Commerce Color + Spatial + Promo Banner",
                         "install_cmd":  "picgrep install @bundle/ecommerce",
                         "packs":  [
                                       "core/quality",
                                       "core/color",
                                       "yolo/coco",
                                       "ocr/english"
                                   ]
                     },
                     {
                         "support_label":  "Hybrid: picgrep + vLLM",
                         "id":  "ppe-safety-vllm",
                         "category":  "hybrid",
                         "query":  "-blur person wearing_helmet near forklift",
                         "support":  "hybrid",
                         "keywords":  [
                                          "ppe",
                                          "helmet",
                                          "safety",
                                          "forklift",
                                          "factory",
                                          "vllm",
                                          "vlm"
                                      ],
                         "note":  "picgrep filters sharp frames with person first; vLLM Qwen2.5-VL checks PPE \u0026 forklift.",
                         "title":  "Safety / PPE Compliance (Helmet + Forklift)",
                         "install_cmd":  "picgrep install @bundle/starter",
                         "packs":  [
                                       "core/quality",
                                       "yolo/coco",
                                       "vllm/qwen25-vl"
                                   ]
                     },
                     {
                         "support_label":  "Hybrid: picgrep + vLLM",
                         "id":  "emotion-action-vllm",
                         "category":  "hybrid",
                         "query":  "-blur smiling:person near mug",
                         "support":  "hybrid",
                         "keywords":  [
                                          "smiling",
                                          "emotion",
                                          "happy",
                                          "action",
                                          "holding",
                                          "vllm",
                                          "vlm",
                                          "ollama"
                                      ],
                         "note":  "Locate sharp faces/mugs locally; verify smiling on surviving contact sheets via vLLM.",
                         "title":  "Expressions \u0026 Fine-Grained Actions",
                         "install_cmd":  "picgrep install face/yolo \u0026\u0026 picgrep install yolo/coco",
                         "packs":  [
                                       "core/quality",
                                       "face/yolo",
                                       "yolo/coco",
                                       "vllm/gemma3-vision"
                                   ]
                     },
                     {
                         "support_label":  "Tier-1 Custom ONNX",
                         "id":  "custom-onnx-factory",
                         "category":  "custom",
                         "query":  "-blur factory:solder_bridge{1,} -dark",
                         "support":  "custom",
                         "keywords":  [
                                          "custom",
                                          "onnx",
                                          "train",
                                          "pcb",
                                          "warehouse",
                                          "private",
                                          "registry"
                                      ],
                         "note":  "Zero Python: write one manifest.yaml or generate it with the Pack Builder below.",
                         "title":  "Custom Team-Trained ONNX Detector",
                         "install_cmd":  "picgrep registry add corp ./my-registry \u0026\u0026 picgrep install factory/defect",
                         "packs":  [
                                       "core/quality",
                                       "yolo/coco"
                                   ]
                     }
                 ]
};
