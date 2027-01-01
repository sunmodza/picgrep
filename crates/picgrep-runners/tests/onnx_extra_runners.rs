//! Runs the extra ONNX runners and the pack validator on tiny models through the real ONNX Runtime.

mod common;

use common::{
    detection, manifest, ort_available, red_blue_image, Home, Onnx, DYN, FLOAT, INT64, UINT8,
};
use picgrep_core::{InferenceOutput, InputScale, Manifest, Role};
use picgrep_runners::{build_runner, validate_pack_live, DecodedImage, PackValidationReport};

fn infer(home: &Home, m: &Manifest, img: &DecodedImage, prompts: &[String]) -> InferenceOutput {
    let runner = build_runner(m, &home.paths, &home.config).unwrap();
    let mut out = runner.infer_batch(&[img], 0.15, prompts).unwrap();
    assert_eq!(out.len(), 1);
    out.pop().unwrap()
}

fn validate(home: &Home, m: &Manifest) -> PackValidationReport {
    validate_pack_live(m, &home.paths, &home.config)
}

fn mentions(messages: &[String], text: &str) -> bool {
    messages.iter().any(|m| m.contains(text))
}

/// Class scores = mean red, green and blue of each crop, shaped `[B, 3, 1, 1]` like a CNN head
/// without a flatten layer.
fn mean_colour_enricher(home: &mut Home, batch_dim: i64) -> Manifest {
    let model = Onnx::new()
        .input("images", FLOAT, &[batch_dim, 3, 64, 64])
        .node("GlobalAveragePool", &["images"], "scores")
        .output("scores", FLOAT, &[batch_dim, 3, 1, 1]);
    let mut m = manifest(
        "onnx-enricher",
        Role::Enricher,
        [64, 64],
        &["red", "green", "blue"],
    );
    m.weights = vec![home.weight("enricher.onnx", model)];
    m
}

#[test]
fn enricher_labels_every_box_with_dynamic_and_static_batch_size() {
    if !ort_available() {
        return;
    }
    let img = red_blue_image(200, 100);
    for batch_dim in [DYN, 1] {
        for batch_size in [1, 2, 16] {
            let mut home = Home::new();
            home.config.batch_size = batch_size;
            let m = mean_colour_enricher(&mut home, batch_dim);
            let runner = build_runner(&m, &home.paths, &home.config).unwrap();
            let mut dets = [
                detection(0.05, 0.45),
                detection(0.55, 0.95),
                detection(0.10, 0.40),
            ];
            runner.enrich_detections(&img, &mut dets, 0.15).unwrap();
            let attrs: Vec<_> = dets.iter().map(|d| d.attrs.join(",")).collect();
            assert_eq!(
                attrs,
                ["red", "blue", "red"],
                "batch dimension {batch_dim}, batch size {batch_size}"
            );
            let rep = validate(&home, &m);
            assert!(rep.supported, "{:?}", rep.errors);
        }
    }
}

#[test]
fn enricher_model_that_answers_one_row_per_call_does_not_panic() {
    if !ort_available() {
        return;
    }
    let mut home = Home::new();
    let model = Onnx::new()
        .input("images", FLOAT, &[DYN, 3, 64, 64])
        .const_output("scores", &[1, 3], &[0.0, 0.0, 9.0]);
    let mut m = manifest(
        "onnx-enricher",
        Role::Enricher,
        [64, 64],
        &["alpha", "beta", "gamma"],
    );
    m.weights = vec![home.weight("enricher.onnx", model)];
    let runner = build_runner(&m, &home.paths, &home.config).unwrap();
    let mut dets = [detection(0.1, 0.4), detection(0.5, 0.9)];
    runner
        .enrich_detections(&red_blue_image(64, 64), &mut dets, 0.15)
        .unwrap();
    assert!(dets.iter().all(|d| d.attrs == ["gamma"]), "{dets:?}");
}

#[test]
fn validate_checks_label_count_of_an_unflattened_head() {
    if !ort_available() {
        return;
    }
    let mut home = Home::new();
    let mut m = mean_colour_enricher(&mut home, 1);
    m.tags.push("fourth".into());
    let rep = validate(&home, &m);
    assert!(
        mentions(&rep.errors, "exceeding model output size 3"),
        "{:?}",
        rep.errors
    );
}

#[test]
fn embedding_model_returns_unit_vector_and_rejects_missing_rows() {
    if !ort_available() {
        return;
    }
    let mut home = Home::new();
    let model = Onnx::new()
        .input("images", FLOAT, &[DYN, 3, 32, 32])
        .const_output("pooled", &[1, 2], &[3.0, 4.0]);
    let mut m = manifest("onnx-embed", Role::Classifier, [32, 32], &["embedded"]);
    m.weights = vec![home.weight("embed.onnx", model)];
    let img = red_blue_image(40, 20);
    let emb = infer(&home, &m, &img, &[]).embedding.unwrap();
    assert!((emb[0] - 0.6).abs() < 1e-5 && (emb[1] - 0.8).abs() < 1e-5);

    let runner = build_runner(&m, &home.paths, &home.config).unwrap();
    let err = runner.infer_batch(&[&img, &img], 0.15, &[]).unwrap_err();
    assert!(err.to_string().contains("[1, 2]"), "{err}");
}

#[test]
fn rtdetr_post_processor_gets_width_before_height() {
    if !ort_available() {
        return;
    }
    let mut home = Home::new();
    // boxes = relative box * sizes.repeat(1, 2), as in the official post-processor.
    let model = Onnx::new()
        .input("images", FLOAT, &[DYN, 3, 64, 64])
        .input("orig_target_sizes", INT64, &[DYN, 2])
        .ints("label", &[1, 1], &[1])
        .floats("rel", &[1, 1, 4], &[0.5, 0.5, 0.9, 0.9])
        .ints("box_shape", &[3], &[-1, 1, 4])
        .node("Identity", &["label"], "labels")
        .node("Cast", &["orig_target_sizes"], "sizes")
        .node("Concat", &["sizes", "sizes"], "sizes4")
        .node("Reshape", &["sizes4", "box_shape"], "sizes_b14")
        .node("Mul", &["rel", "sizes_b14"], "boxes")
        .output("labels", INT64, &[1, 1])
        .output("boxes", FLOAT, &[DYN, 1, 4])
        .const_output("scores", &[1, 1], &[0.9]);
    let mut m = manifest("onnx-detr", Role::Detector, [64, 64], &["cat", "dog"]);
    m.weights = vec![home.weight("rtdetr.onnx", model)];
    let out = infer(&home, &m, &red_blue_image(640, 480), &[]);
    assert_eq!(out.detections.len(), 1);
    let (d, b) = (&out.detections[0], out.detections[0].bbox);
    assert_eq!(d.label, "dog");
    for (got, want) in [(b.x1, 0.5), (b.y1, 0.5), (b.x2, 0.9), (b.y2, 0.9)] {
        assert!((got - want).abs() < 1e-3, "{b:?}");
    }
}

#[test]
fn detr_with_four_classes_finds_logits_by_output_name() {
    if !ort_available() {
        return;
    }
    let boxes = [0.5, 0.5, 0.4, 0.4];
    let logits = [-9.0, -9.0, -9.0, 9.0];
    for names in [["pred_boxes", "logits"], ["logits", "pred_boxes"]] {
        let mut home = Home::new();
        let mut model = Onnx::new().input("images", FLOAT, &[1, 3, 64, 64]);
        for name in names {
            let values = if name == "logits" { &logits } else { &boxes };
            model = model.const_output(name, &[1, 1, 4], values);
        }
        let mut m = manifest("onnx-detr", Role::Detector, [64, 64], &["a", "b", "c", "d"]);
        m.weights = vec![home.weight("detr.onnx", model)];
        let out = infer(&home, &m, &red_blue_image(64, 64), &[]);
        assert_eq!(out.detections.len(), 1, "{names:?}");
        assert_eq!(out.detections[0].label, "d");
        assert!((out.detections[0].bbox.x1 - 0.3).abs() < 1e-4);
    }
}

#[test]
fn segmentation_runner_reports_area_per_class() {
    if !ort_available() {
        return;
    }
    let mut home = Home::new();
    let mut map = vec![0.0_f32; 2 * 16];
    map[..4].fill(5.0); // class 0: top row
    map[16 + 4..].fill(5.0); // class 1: the other three rows
    let model = Onnx::new()
        .input("images", FLOAT, &[1, 3, 32, 32])
        .const_output("logits", &[1, 2, 4, 4], &map);
    let mut m = manifest("onnx-seg", Role::Detector, [32, 32], &["sky", "road"]);
    m.weights = vec![home.weight("seg.onnx", model)];
    let out = infer(&home, &m, &red_blue_image(64, 32), &[]);
    let tags: Vec<_> = out
        .scene_tags
        .iter()
        .map(|t| (t.tag.as_str(), t.conf))
        .collect();
    assert_eq!(tags, [("road", 0.75), ("sky", 0.25)]);
}

/// Head-and-arms keypoints `(index, x, y)` of a person facing the camera with both hands up.
const HANDS_UP: [(usize, f32, f32); 7] = [
    (0, 0.50, 0.45),
    (1, 0.47, 0.43),
    (2, 0.53, 0.43),
    (5, 0.42, 0.55),
    (6, 0.58, 0.55),
    (9, 0.38, 0.35),
    (10, 0.62, 0.35),
];

#[test]
fn yolo_pose_export_with_visibility_divided_by_input_size_gives_attributes() {
    if !ort_available() {
        return;
    }
    let mut home = Home::new();
    let mut row = vec![0.0_f32; 57];
    row[..6].copy_from_slice(&[0.3, 0.3, 0.7, 0.7, 0.9, 0.0]);
    for (k, x, y) in HANDS_UP {
        row[6 + k * 3..9 + k * 3].copy_from_slice(&[x, y, 0.95 / 640.0]);
    }
    let model = Onnx::new()
        .input("images", FLOAT, &[1, 3, 640, 640])
        .const_output("output0", &[1, 1, 57], &row);
    let mut m = manifest("onnx-pose", Role::Detector, [640, 640], &["person"]);
    m.weights = vec![home.weight("pose.onnx", model)];
    let out = infer(&home, &m, &red_blue_image(200, 100), &[]);
    assert_eq!(out.detections.len(), 1);
    let attrs = &out.detections[0].attrs;
    for want in ["facing_camera", "hands_up", "arms_raised"] {
        assert!(attrs.iter().any(|a| a == want), "{want} not in {attrs:?}");
    }
}

#[test]
fn movenet_runs_on_uint8_input() {
    if !ort_available() {
        return;
    }
    let mut home = Home::new();
    let mut kps = vec![0.0_f32; 51];
    for (k, x, y) in HANDS_UP {
        kps[k * 3..k * 3 + 3].copy_from_slice(&[y, x, 0.9]);
    }
    let model = Onnx::new()
        .input("images", UINT8, &[1, 192, 192, 3])
        .const_output("output0", &[1, 1, 17, 3], &kps);
    let mut m = manifest("onnx-pose", Role::Detector, [192, 192], &["person"]);
    m.weights = vec![home.weight("movenet.onnx", model)];
    let out = infer(&home, &m, &red_blue_image(200, 100), &[]);
    assert_eq!(out.detections.len(), 1);
    assert!(out.detections[0].attrs.iter().any(|a| a == "hands_up"));
    assert!((out.detections[0].bbox.x1 - 0.35).abs() < 1e-4);
    // In a fixed order, so that two runs can be compared.
    for _ in 0..8 {
        let tags = infer(&home, &m, &red_blue_image(200, 100), &[]).scene_tags;
        let tags: Vec<_> = tags.iter().map(|t| t.tag.as_str()).collect();
        assert!(tags.len() >= 3 && tags.is_sorted(), "{tags:?}");
    }
}

#[test]
fn classifiers_and_enrichers_accept_the_same_output_shapes() {
    if !ort_available() {
        return;
    }
    let img = red_blue_image(64, 64);
    for shape in [&[1, 3][..], &[1, 1, 3], &[1, 1, 1, 3], &[3], &[1, 3, 1, 1]] {
        let mut home = Home::new();
        let model = Onnx::new()
            .input("images", FLOAT, &[1, 3, 64, 64])
            .const_output("scores", shape, &[0.0, 9.0, 0.0]);
        let labels = ["foo", "bar", "baz"];
        let mut m = manifest("onnx-classifier", Role::Classifier, [64, 64], &labels);
        m.weights = vec![home.weight("model.onnx", model)];
        let rep = validate(&home, &m);
        assert!(rep.supported, "{shape:?}: {:?}", rep.errors);
        let tags = infer(&home, &m, &img, &[]).scene_tags;
        assert_eq!(tags.len(), 1, "{shape:?}: {tags:?}");
        assert_eq!(tags[0].tag, "bar");

        m.runner = "onnx-enricher".into();
        m.role = Role::Enricher;
        let runner = build_runner(&m, &home.paths, &home.config).unwrap();
        let mut dets = [detection(0.1, 0.4)];
        runner.enrich_detections(&img, &mut dets, 0.15).unwrap();
        assert_eq!(dets[0].attrs, ["bar"], "{shape:?}");
    }
}

fn score_pack(home: &mut Home, raw: f32) -> Manifest {
    let model = Onnx::new()
        .input("images", FLOAT, &[1, 3, 32, 32])
        .const_output("score", &[1, 1], &[raw]);
    let mut m = manifest("onnx-score", Role::Classifier, [32, 32], &["hi", "lo"]);
    m.weights = vec![home.weight("score.onnx", model)];
    m
}

#[test]
fn score_runner_honours_activation_and_validate_warns_when_it_is_unset() {
    if !ort_available() {
        return;
    }
    let mut home = Home::new();
    let img = red_blue_image(32, 32);
    let mut m = score_pack(&mut home, 1.1);
    let hi = |out: InferenceOutput| out.scene_tags.iter().find(|t| t.tag == "hi").unwrap().conf;
    assert_eq!(hi(infer(&home, &m, &img, &[])), 1.0);
    assert!(mentions(&validate(&home, &m).warnings, "score_scale"));

    m.preprocess.activation = Some("sigmoid".into());
    assert!((hi(infer(&home, &m, &img, &[])) - 0.7503).abs() < 1e-3);
    assert!(!mentions(&validate(&home, &m).warnings, "score_scale"));
}

#[test]
fn validate_notes_the_default_input_scale() {
    if !ort_available() {
        return;
    }
    let mut home = Home::new();
    let mut m = score_pack(&mut home, 0.5);
    m.runner = "onnx-classifier".into();
    m.tags.truncate(1);
    let rep = validate(&home, &m);
    assert!(rep.supported, "{:?}", rep.errors);
    assert!(mentions(&rep.notes, "scaled to 0..1"));
    // `unit` may well be right, as in seg/mediapipe-selfie, so it is no warning.
    assert!(rep.warnings.is_empty(), "{:?}", rep.warnings);
    m.preprocess.scale = InputScale::Imagenet;
    assert!(validate(&home, &m).notes.is_empty());
}

#[test]
fn siglip_runs_both_encoders_and_validate_requires_them() {
    if !ort_available() {
        return;
    }
    let mut home = Home::new();
    let vision = home.weight(
        "vision_model.onnx",
        Onnx::new()
            .input("pixel_values", FLOAT, &[1, 3, 32, 32])
            .const_output("pooler_output", &[1, 2], &[1.0, 0.0]),
    );
    let text = home.weight(
        "text_model.onnx",
        Onnx::new()
            .input("input_ids", INT64, &[1, 64])
            .const_output("pooler_output", &[1, 2], &[1.0, 0.0]),
    );
    let mut m = manifest("onnx-siglip", Role::OpenVocab, [32, 32], &[]);
    m.weights = vec![vision];

    let rep = validate(&home, &m);
    assert!(!rep.supported);
    assert!(mentions(&rep.errors, "text model"), "{:?}", rep.errors);
    assert!(mentions(&rep.errors, "tokenizer.json"), "{:?}", rep.errors);

    m.weights.push(text);
    home.package_file(
        &m,
        "tokenizer.json",
        r#"{"model":{"type":"Unigram","vocab":[["<pad>",0],["</s>",0],["▁cat",-1]]}}"#,
    );
    let rep = validate(&home, &m);
    assert!(rep.supported, "{:?}", rep.errors);
    let out = infer(&home, &m, &red_blue_image(64, 32), &["A Cat".into()]);
    assert_eq!(out.scene_tags.len(), 1);
    assert_eq!(
        out.scene_tags[0].tag, "A Cat",
        "the prompt is kept as typed"
    );
}

#[test]
fn validate_rejects_clip_pack_without_text_model() {
    if !ort_available() {
        return;
    }
    let mut home = Home::new();
    let model = Onnx::new()
        .input("pixel_values", FLOAT, &[1, 3, 32, 32])
        .const_output("image_embeds", &[1, 64], &[1.0; 64]);
    let mut m = manifest("onnx-clip", Role::OpenVocab, [32, 32], &[]);
    m.weights = vec![home.weight("vision_model.onnx", model)];
    let rep = validate(&home, &m);
    assert!(!rep.supported);
    for part in ["text model", "vocab.json", "merges.txt"] {
        assert!(mentions(&rep.errors, part), "{part}: {:?}", rep.errors);
    }
}

fn ocr_pack(home: &mut Home, vocab: usize, best: usize) -> Manifest {
    let mut probs = vec![0.0_f32; vocab];
    probs[best] = 0.9;
    let model = Onnx::new()
        .input("images", FLOAT, &[1, 3, 48, 320])
        .const_output("probs", &[1, 1, vocab as i64], &probs);
    let mut m = manifest("onnx-ocr", Role::Ocr, [320, 48], &[]);
    m.weights = vec![home.weight("rec.onnx", model)];
    m
}

#[test]
fn validate_rejects_ocr_model_that_does_not_fit_the_builtin_alphabet() {
    if !ort_available() {
        return;
    }
    let mut home = Home::new();
    // 72 = blank + built-in alphabet: the last entry must decode, so the two sizes cannot drift apart.
    let fits = ocr_pack(&mut home, 72, 71);
    let rep = validate(&home, &fits);
    assert!(rep.supported, "{:?}", rep.errors);
    let out = infer(&home, &fits, &red_blue_image(320, 48), &[]);
    assert_eq!(out.ocr_spans.len(), 1);
    assert_eq!(out.ocr_spans[0].text, ",");

    let mut other = ocr_pack(&mut home, 6625, 1);
    let rep = validate(&home, &other);
    assert!(!rep.supported);
    assert!(mentions(&rep.errors, "6625"), "{:?}", rep.errors);

    other.preprocess.dict_file = Some("keys.txt".into());
    let rep = validate(&home, &other);
    assert!(mentions(&rep.errors, "keys.txt"), "{:?}", rep.errors);

    // A dictionary that loads but is off by a few entries stays a warning.
    home.package_file(&other, "keys.txt", "A\nB\n");
    let rep = validate(&home, &other);
    assert!(rep.supported, "{:?}", rep.errors);
    assert!(mentions(&rep.warnings, "keys.txt"), "{:?}", rep.warnings);
}

#[test]
fn validate_rejects_yolo_output_that_does_not_fit_the_class_list() {
    if !ort_available() {
        return;
    }
    let mut home = Home::new();
    let model = Onnx::new()
        .input("images", FLOAT, &[1, 3, 64, 64])
        .const_output("output0", &[1, 84, 100], &[0.0; 8400]);
    let mut m = manifest("onnx-yolo", Role::Detector, [64, 64], &["a", "b", "c"]);
    m.weights = vec![home.weight("yolo.onnx", model)];
    let rep = validate(&home, &m);
    assert!(!rep.supported);
    assert!(mentions(&rep.errors, "84"), "{:?}", rep.errors);
}
