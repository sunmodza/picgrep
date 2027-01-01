//! Small manifests and outputs shared by the integration tests.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use picgrep_core::{BoundingBox, Detection, InferenceOutput, Manifest, OcrSpan, SceneTag};
use picgrep_dsl::{
    compile_query, evaluate, evaluate_partial, EvalContext, ResolvedQuery, ResolvedTerm, TriBool,
};

/// `vocab` is a YAML line such as `classes: [cat, dog]`.
pub fn manifest(
    id: &str,
    role: &str,
    cost: &str,
    runner: &str,
    conf: f32,
    vocab: &str,
) -> Manifest {
    Manifest::from_yaml(&format!(
        "id: {id}\nversion: 1.0.0\nlicense: MIT\nrole: {role}\ncost: {cost}\nrunner: {runner}\ndefault_conf: {conf}\n{vocab}\n"
    ))
    .unwrap()
}

pub fn starter() -> Vec<Manifest> {
    vec![
        manifest(
            "core/color",
            "enricher",
            "very_low",
            "builtin/color",
            0.25,
            "tags: [red, blue, gray, pink, orange]",
        ),
        manifest(
            "core/quality",
            "classifier",
            "very_low",
            "builtin/quality",
            0.5,
            "tags: [blur, dark, landscape]",
        ),
        manifest(
            "ocr/rapid",
            "ocr",
            "medium",
            "onnx-ocr",
            0.5,
            "tags: []",
        ),
        manifest(
            "yolo/coco",
            "detector",
            "medium",
            "onnx-yolo",
            0.35,
            "classes: [cat, dog, sofa, cup, laptop, person, car, orange]\naliases: {couch: sofa, mug: cup}",
        ),
    ]
}

pub fn clip(id: &str) -> Manifest {
    manifest(
        id,
        "open_vocab",
        "high",
        "onnx-clip",
        0.25,
        "tags: [outdoor]",
    )
}

pub fn starter_with_clip() -> Vec<Manifest> {
    let mut all = starter();
    all.push(clip("clip/open"));
    all
}

/// Every manifest of the built-in registry, cheapest first like `list_installed()`.
pub fn registry() -> Vec<Manifest> {
    let mut all: Vec<Manifest> = manifest_files(&repo_root().join("registry/packages"))
        .iter()
        .map(|f| Manifest::from_yaml(&std::fs::read_to_string(f).unwrap()).unwrap())
        .collect();
    assert!(all.len() > 30, "registry not found");
    all.sort_by(|a, b| a.cost.cmp(&b.cost).then_with(|| a.id.cmp(&b.id)));
    all
}

pub fn registry_packs(ids: &[&str]) -> Vec<Manifest> {
    let packs: Vec<Manifest> = registry()
        .into_iter()
        .filter(|m| ids.contains(&m.id.as_str()))
        .collect();
    assert_eq!(packs.len(), ids.len(), "unknown pack in {ids:?}");
    packs
}

pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn manifest_files(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(manifest_files(&path));
        } else if path.file_name().is_some_and(|n| n == "manifest.yaml") {
            found.push(path);
        }
    }
    found
}

pub fn det(label: &str, [x1, y1, x2, y2]: [f32; 4], attrs: &[&str]) -> Detection {
    Detection {
        label: label.into(),
        bbox: BoundingBox::new(x1, y1, x2, y2),
        conf: 0.9,
        attrs: attrs.iter().map(|s| (*s).to_string()).collect(),
    }
}

pub fn dets(detections: Vec<Detection>) -> InferenceOutput {
    InferenceOutput {
        detections,
        ..Default::default()
    }
}

pub fn tags(tags: &[(&str, f32)]) -> InferenceOutput {
    InferenceOutput {
        scene_tags: tags
            .iter()
            .map(|(tag, conf)| SceneTag {
                tag: (*tag).into(),
                conf: *conf,
            })
            .collect(),
        ..Default::default()
    }
}

pub fn text(text: &str, [x1, y1, x2, y2]: [f32; 4]) -> OcrSpan {
    OcrSpan {
        text: text.into(),
        bbox: BoundingBox::new(x1, y1, x2, y2),
        conf: 0.9,
    }
}

pub fn spans(ocr_spans: Vec<OcrSpan>) -> InferenceOutput {
    InferenceOutput {
        ocr_spans,
        ..Default::default()
    }
}

/// One image with the output of every starter pack.
#[derive(Clone, Default)]
pub struct Image {
    pub outputs: Vec<(String, InferenceOutput)>,
}

impl Image {
    pub fn new(detections: Vec<Detection>) -> Self {
        Self::default()
            .with("core/color", InferenceOutput::default())
            .with("core/quality", InferenceOutput::default())
            .with("ocr/rapid", InferenceOutput::default())
            .with("yolo/coco", dets(detections))
    }

    pub fn with(mut self, package: &str, output: InferenceOutput) -> Self {
        self.outputs.retain(|(id, _)| id != package);
        self.outputs.push((package.into(), output));
        self
    }

    pub fn context(&self) -> EvalContext {
        let mut ctx = EvalContext::new();
        for (id, output) in &self.outputs {
            ctx.insert(id.clone(), output.clone());
        }
        ctx
    }

    pub fn matches(&self, query: &str) -> bool {
        evaluate(&compile(query).expr, &self.context()).0
    }

    /// Labels of the matched boxes, sorted.
    pub fn labels(&self, query: &str) -> Vec<String> {
        let result = evaluate_partial(&compile(query).expr, &self.context());
        let mut labels: Vec<String> = result.matched_boxes.into_iter().map(|b| b.label).collect();
        labels.sort();
        labels
    }

    /// Checks `(query, expected)` pairs and names every query that is wrong.
    pub fn assert_all(&self, cases: &[(&str, bool)]) {
        let wrong: Vec<&str> = cases
            .iter()
            .filter(|(query, expected)| self.matches(query) != *expected)
            .map(|(query, _)| *query)
            .collect();
        assert!(wrong.is_empty(), "wrong result for {wrong:#?}");
    }
}

pub fn compile(query: &str) -> ResolvedQuery {
    compile_query(query, &starter()).unwrap_or_else(|err| panic!("`{query}`: {err}"))
}

pub fn error(query: &str) -> String {
    match compile_query(query, &starter()) {
        Ok(_) => panic!("`{query}` should not compile"),
        Err(err) => err.to_string(),
    }
}

pub fn attr_names(term: &ResolvedTerm) -> Vec<&str> {
    term.attrs
        .iter()
        .map(|a| a.canonical_name.as_str())
        .collect()
}

pub fn verdict(query: &str, ctx: &EvalContext) -> TriBool {
    evaluate_partial(&compile(query).expr, ctx).verdict
}
