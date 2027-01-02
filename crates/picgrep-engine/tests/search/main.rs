//! Searches with small stand-in models: what is searched, what is cached, and how results are ranked.

mod caching;
mod discovery;
mod ranking;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use picgrep_cache::CacheStore;
use picgrep_core::{BoundingBox, CostTier, Detection, InferenceOutput, Manifest, SceneTag};
use picgrep_engine::{
    EngineError, MatchRecord, RunSummary, SearchEngine, SearchInput, SearchOptions, Warnings,
};
use picgrep_runners::{DecodedImage, Runner, RunnerError};

type Infer = dyn Fn(&str, f32, &[String]) -> InferenceOutput + Send + Sync;
type Enrich = dyn Fn(&mut Detection) -> Result<(), RunnerError> + Send + Sync;

/// A model whose answer depends on the file name.
struct FakeRunner {
    id: String,
    calls: Arc<AtomicUsize>,
    infer: Box<Infer>,
    enrich: Box<Enrich>,
    /// Scores a prompt against a saved embedding, like CLIP.
    rescores: bool,
}

impl Runner for FakeRunner {
    fn package_id(&self) -> &str {
        &self.id
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        self.calls.fetch_add(batch.len(), Ordering::SeqCst);
        let answer = |img: &&DecodedImage| {
            let stem = img.path.file_stem().unwrap().to_string_lossy();
            (self.infer)(&stem, conf_floor, prompts)
        };
        Ok(batch.iter().map(answer).collect())
    }

    fn enrich_detections(
        &self,
        _img: &DecodedImage,
        detections: &mut [Detection],
        _conf_floor: f32,
    ) -> Result<(), RunnerError> {
        detections.iter_mut().try_for_each(|d| (self.enrich)(d))
    }

    fn score_cached_embedding(
        &self,
        embedding: &[f32],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<SceneTag>, RunnerError> {
        assert!(self.rescores, "{} cannot score embeddings", self.id);
        Ok(clip_tags(embedding, conf_floor, prompts))
    }
}

/// The stand-in for CLIP: an embedding is `[dog, beach]`.
fn clip_tags(embedding: &[f32], conf_floor: f32, prompts: &[String]) -> Vec<SceneTag> {
    let score = |prompt: &String| embedding[usize::from(!prompt.contains("dog"))];
    let tags = prompts.iter().map(|prompt| SceneTag {
        tag: prompt.clone(),
        conf: score(prompt),
    });
    tags.filter(|tag| tag.conf >= conf_floor).collect()
}

fn object(label: &str) -> Detection {
    Detection {
        label: label.into(),
        bbox: BoundingBox::new(0.1, 0.1, 0.9, 0.9),
        conf: 0.9,
        attrs: vec![],
    }
}

fn manifest(id: &str, role: &str, runner: &str, terms: &[&str]) -> Manifest {
    let list = if role == "detector" {
        "classes"
    } else {
        "tags"
    };
    serde_json::from_value(serde_json::json!({
        "id": id, "version": "1.0.0", "license": "MIT", "role": role, "cost": "medium",
        "runner": runner, "default_conf": 0.5, list: terms,
    }))
    .unwrap()
}

/// Packages with their stand-in models.
#[derive(Default)]
struct Packs {
    manifests: Vec<Manifest>,
    runners: BTreeMap<String, Arc<dyn Runner>>,
    calls: Arc<AtomicUsize>,
}

impl Packs {
    fn add(mut self, manifest: Manifest, infer: Box<Infer>, enrich: Box<Enrich>) -> Self {
        let runner = FakeRunner {
            id: manifest.id.clone(),
            calls: Arc::clone(&self.calls),
            infer,
            enrich,
            rescores: manifest.runner == "onnx-clip",
        };
        self.runners.insert(manifest.id.clone(), Arc::new(runner));
        self.manifests.push(manifest);
        self
    }

    /// Finds a `cat` in every image whose name contains `cat`.
    fn cats(self) -> Self {
        let infer = |name: &str, _: f32, _: &[String]| InferenceOutput {
            detections: name
                .contains("cat")
                .then(|| object("cat"))
                .into_iter()
                .collect(),
            ..Default::default()
        };
        let pack = manifest("yolo/coco", "detector", "onnx-yolo", &["cat"]);
        self.add(pack, Box::new(infer), Box::new(|_| Ok(())))
    }

    /// Scores the prompts `a dog` and `a beach` with the numbers in the name: `dog30_beach10`.
    fn clip(self) -> Self {
        let infer = |name: &str, conf_floor: f32, prompts: &[String]| {
            let number = |word: &str| {
                let digits: String = name
                    .split(word)
                    .nth(1)
                    .unwrap_or("0")
                    .chars()
                    .take_while(char::is_ascii_digit)
                    .collect();
                digits.parse().unwrap_or(0.0) / 100.0
            };
            let embedding = vec![number("dog"), number("beach")];
            InferenceOutput {
                scene_tags: clip_tags(&embedding, conf_floor, prompts),
                embedding: Some(embedding),
                ..Default::default()
            }
        };
        let mut pack = manifest("clip/open", "open_vocab", "onnx-clip", &[]);
        // Runs after the detector, as the real one does.
        pack.cost = CostTier::High;
        self.add(pack, Box::new(infer), Box::new(|_| Ok(())))
    }

    fn engine(&self, db: &Path) -> SearchEngine {
        let cache = Arc::new(CacheStore::open(db).unwrap());
        SearchEngine::with_runners(self.manifests.clone(), self.runners.clone(), cache)
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

/// Options whose warnings stay out of the test output.
fn quiet() -> SearchOptions {
    SearchOptions {
        recursive: true,
        warnings: Warnings::silent(),
        ..Default::default()
    }
}

fn search(
    engine: &SearchEngine,
    query: &str,
    input: SearchInput,
    opts: &SearchOptions,
) -> Result<(Vec<MatchRecord>, RunSummary), EngineError> {
    let mut found = Vec::new();
    let summary = engine.execute(query, input, opts, |rec| found.push(rec.clone()))?;
    Ok((found, summary))
}

fn names(records: &[MatchRecord]) -> Vec<String> {
    let name = |r: &MatchRecord| r.path.file_stem().unwrap().to_string_lossy().into_owned();
    records.iter().map(name).collect()
}

/// Writes a small image with its own content, creating the folders on the way.
fn write_photo(folder: &Path, name: &str) -> PathBuf {
    let path = folder.join(name);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let seed = blake3::hash(name.as_bytes()).as_bytes()[0];
    let pixel = |x: u32, y: u32| image::Rgb([(x * 30) as u8, (y * 30) as u8, seed]);
    let image = image::RgbImage::from_fn(8, 8, pixel);
    image
        .save_with_format(&path, image::ImageFormat::Png)
        .unwrap();
    path
}
