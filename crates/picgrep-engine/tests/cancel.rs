//! A caller that no longer wants the result can end a search early.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use picgrep_cache::CacheStore;
use picgrep_core::{InferenceOutput, Manifest};
use picgrep_engine::{EngineError, SearchEngine, SearchInput, SearchOptions};
use picgrep_runners::{DecodedImage, Runner, RunnerError};

/// Cancels the search at its first image.
struct Cancels {
    cancel: Arc<AtomicBool>,
    inferred: AtomicUsize,
}

impl Runner for Cancels {
    fn package_id(&self) -> &str {
        "core/quality"
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        _: f32,
        _: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        self.inferred.fetch_add(1, Ordering::Relaxed);
        self.cancel.store(true, Ordering::Relaxed);
        Ok(vec![InferenceOutput::default(); batch.len()])
    }
}

#[test]
fn a_cancelled_search_ends_after_the_images_in_work() {
    const IMAGES: usize = 400;
    let tmp = tempfile::tempdir().unwrap();
    for i in 0..IMAGES {
        let name = tmp.path().join(format!("{i}.png"));
        image::RgbImage::from_pixel(4, 4, image::Rgb([i as u8, (i / 256) as u8, 0]))
            .save(name)
            .unwrap();
    }
    let manifest: Manifest = serde_json::from_value(serde_json::json!({
        "id": "core/quality", "version": "1.0.0", "license": "MIT", "role": "classifier",
        "cost": "very_low", "runner": "builtin/quality", "default_conf": 0.5, "tags": ["blur"],
    }))
    .unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let runner = Arc::new(Cancels {
        cancel: Arc::clone(&cancel),
        inferred: AtomicUsize::new(0),
    });
    let runners = BTreeMap::from([(
        "core/quality".to_string(),
        runner.clone() as Arc<dyn Runner>,
    )]);
    let cache = Arc::new(CacheStore::open_in_memory().unwrap());
    let engine = SearchEngine::with_runners(vec![manifest], runners, cache);
    let opts = SearchOptions {
        chunk_size: IMAGES,
        cancel: Some(cancel),
        ..Default::default()
    };
    let input = || SearchInput::Paths(vec![tmp.path().to_path_buf()]);

    let result = engine.execute("blur", input(), &opts, |_| panic!("nothing matches"));
    assert!(matches!(result, Err(EngineError::Cancelled)), "{result:?}");
    // Every thread can be inside its own image when the flag is set.
    let inferred = runner.inferred.load(Ordering::Relaxed);
    assert!(inferred <= rayon::current_num_threads(), "{inferred}");

    let result = engine.execute_similarity_only(&[1.0], input(), &opts);
    assert!(matches!(result, Err(EngineError::Cancelled)));
}
