//! Comprehensive multi-use-case stress tests covering all 5 Starter Pack models:
//! `core/quality`, `core/color`, `yolo/coco`, `ocr/rapid`, and `clip/open`.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use image::{ImageBuffer, Rgb};
use picgrep_cache::CacheStore;
use picgrep_core::{BoundingBox, Detection, InferenceOutput, OcrSpan, SceneTag};
use picgrep_engine::{
    generate_contact_sheet, ContactSheetOptions, MatchRecord, SearchEngine, SearchInput,
    SearchOptions,
};
use picgrep_registry::starter::load_embedded_manifests;
use picgrep_runners::{ColorRunner, DecodedImage, QualityRunner, Runner, RunnerError};

/// Deterministic synthetic YOLO/COCO runner keyed by filename scenario tokens.
struct StressYoloRunner {
    calls: Arc<AtomicUsize>,
}

impl Runner for StressYoloRunner {
    fn package_id(&self) -> &str {
        "yolo/coco"
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        _conf_floor: f32,
        _prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        self.calls.fetch_add(batch.len(), Ordering::SeqCst);
        Ok(batch
            .iter()
            .map(|img| {
                let name = img.path.file_name().unwrap().to_string_lossy();
                let mut detections = Vec::new();

                if name.contains("2cats_sofa_clean") {
                    detections.push(Detection {
                        label: "sofa".into(),
                        bbox: BoundingBox::new(0.1, 0.5, 0.9, 0.92),
                        conf: 0.94,
                        attrs: vec![],
                    });
                    detections.push(Detection {
                        label: "cat".into(),
                        bbox: BoundingBox::new(0.2, 0.3, 0.42, 0.55),
                        conf: 0.89,
                        attrs: vec![],
                    });
                    detections.push(Detection {
                        label: "cat".into(),
                        bbox: BoundingBox::new(0.55, 0.32, 0.78, 0.56),
                        conf: 0.86,
                        attrs: vec![],
                    });
                } else if name.contains("2cats_sofa_dog") {
                    detections.push(Detection {
                        label: "sofa".into(),
                        bbox: BoundingBox::new(0.1, 0.5, 0.9, 0.92),
                        conf: 0.94,
                        attrs: vec![],
                    });
                    detections.push(Detection {
                        label: "cat".into(),
                        bbox: BoundingBox::new(0.2, 0.3, 0.42, 0.55),
                        conf: 0.89,
                        attrs: vec![],
                    });
                    detections.push(Detection {
                        label: "cat".into(),
                        bbox: BoundingBox::new(0.55, 0.32, 0.78, 0.56),
                        conf: 0.86,
                        attrs: vec![],
                    });
                    detections.push(Detection {
                        label: "dog".into(),
                        bbox: BoundingBox::new(0.02, 0.7, 0.25, 0.95),
                        conf: 0.78,
                        attrs: vec![],
                    });
                } else if name.contains("3cats_sofa") {
                    detections.push(Detection {
                        label: "sofa".into(),
                        bbox: BoundingBox::new(0.05, 0.5, 0.95, 0.92),
                        conf: 0.94,
                        attrs: vec![],
                    });
                    for x in [0.10, 0.40, 0.70] {
                        detections.push(Detection {
                            label: "cat".into(),
                            bbox: BoundingBox::new(x, 0.3, x + 0.18, 0.55),
                            conf: 0.88,
                            attrs: vec![],
                        });
                    }
                } else if name.contains("desk_scene") {
                    // Cup on the left (`x: 0.10..0.35`), Laptop centered-right (`x: 0.45..0.85`)
                    detections.push(Detection {
                        label: "cup".into(),
                        bbox: BoundingBox::new(0.10, 0.35, 0.35, 0.65),
                        conf: 0.91,
                        attrs: vec![],
                    });
                    detections.push(Detection {
                        label: "laptop".into(),
                        bbox: BoundingBox::new(0.45, 0.30, 0.85, 0.70),
                        conf: 0.95,
                        attrs: vec![],
                    });
                }

                InferenceOutput {
                    detections,
                    ..Default::default()
                }
            })
            .collect())
    }

    /// A fixed time, because the real time of this stand-in would reorder the plan of the next run at random.
    fn infer_batch_timed(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<(Vec<InferenceOutput>, f32), RunnerError> {
        Ok((self.infer_batch(batch, conf_floor, prompts)?, 12.0))
    }
}

/// Deterministic synthetic OCR runner for QA/Playwright screenshot stress testing.
struct StressOcrRunner {
    calls: Arc<AtomicUsize>,
}

impl Runner for StressOcrRunner {
    fn package_id(&self) -> &str {
        "ocr/rapid"
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        _conf_floor: f32,
        _prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        self.calls.fetch_add(batch.len(), Ordering::SeqCst);
        Ok(batch
            .iter()
            .map(|img| {
                let name = img.path.file_name().unwrap().to_string_lossy();
                let mut ocr_spans = Vec::new();
                if name.contains("err500_tr") {
                    ocr_spans.push(OcrSpan {
                        text: "HTTP ERR-500 Internal Server Error".into(),
                        bbox: BoundingBox::new(0.65, 0.05, 0.95, 0.18),
                        conf: 0.96,
                    });
                } else if name.contains("err500_bl") {
                    // Wrong anchor (@bottom-left instead of @top-right)
                    ocr_spans.push(OcrSpan {
                        text: "HTTP ERR-500 Internal Server Error".into(),
                        bbox: BoundingBox::new(0.05, 0.80, 0.35, 0.92),
                        conf: 0.96,
                    });
                } else if name.contains("ok200_tr") {
                    ocr_spans.push(OcrSpan {
                        text: "Status ERR-200 OK".into(),
                        bbox: BoundingBox::new(0.65, 0.05, 0.95, 0.18),
                        conf: 0.96,
                    });
                }
                InferenceOutput {
                    ocr_spans,
                    ..Default::default()
                }
            })
            .collect())
    }

    /// A fixed time, because the real time of this stand-in would reorder the plan of the next run at random.
    fn infer_batch_timed(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<(Vec<InferenceOutput>, f32), RunnerError> {
        Ok((self.infer_batch(batch, conf_floor, prompts)?, 35.0))
    }
}

/// Deterministic synthetic CLIP open-vocab runner.
struct StressClipRunner {
    calls: Arc<AtomicUsize>,
}

impl Runner for StressClipRunner {
    fn package_id(&self) -> &str {
        "clip/open"
    }

    fn infer_batch(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<InferenceOutput>, RunnerError> {
        self.calls.fetch_add(batch.len(), Ordering::SeqCst);
        let output = |img: &&DecodedImage| {
            let name = img.path.file_name().unwrap().to_string_lossy();
            let embedding = vec![if name.contains("cyberpunk") {
                0.84
            } else {
                0.08
            }];
            Ok(InferenceOutput {
                scene_tags: self.score_cached_embedding(&embedding, conf_floor, prompts)?,
                embedding: Some(embedding),
                ..Default::default()
            })
        };
        batch.iter().map(output).collect()
    }

    /// Like the real model, the answer for any prompt follows from the saved embedding.
    fn score_cached_embedding(
        &self,
        embedding: &[f32],
        _conf_floor: f32,
        prompts: &[String],
    ) -> Result<Vec<SceneTag>, RunnerError> {
        let score = |prompt: &String| SceneTag {
            tag: prompt.clone(),
            conf: if prompt == "cyberpunk_neon" {
                embedding[0]
            } else {
                0.08
            },
        };
        Ok(prompts.iter().map(score).collect())
    }

    /// A fixed time, because the real time of this stand-in would reorder the plan of the next run at random.
    fn infer_batch_timed(
        &self,
        batch: &[&DecodedImage],
        conf_floor: f32,
        prompts: &[String],
    ) -> Result<(Vec<InferenceOutput>, f32), RunnerError> {
        Ok((self.infer_batch(batch, conf_floor, prompts)?, 80.0))
    }
}

fn build_starter_engine(
    cache: Arc<CacheStore>,
) -> (
    SearchEngine,
    Arc<AtomicUsize>,
    Arc<AtomicUsize>,
    Arc<AtomicUsize>,
) {
    let starter_five = [
        "core/quality",
        "core/color",
        "yolo/coco",
        "ocr/rapid",
        "clip/open",
    ];
    let manifests: Vec<_> = load_embedded_manifests()
        .into_iter()
        .filter(|m| starter_five.contains(&m.id.as_str()))
        .collect();
    let yolo_calls = Arc::new(AtomicUsize::new(0));
    let ocr_calls = Arc::new(AtomicUsize::new(0));
    let clip_calls = Arc::new(AtomicUsize::new(0));

    let mut runners: BTreeMap<String, Arc<dyn Runner>> = BTreeMap::new();
    runners.insert(
        "core/quality".into(),
        Arc::new(QualityRunner::new("core/quality")),
    );
    runners.insert(
        "core/color".into(),
        Arc::new(ColorRunner::new("core/color")),
    );
    runners.insert(
        "yolo/coco".into(),
        Arc::new(StressYoloRunner {
            calls: Arc::clone(&yolo_calls),
        }),
    );
    runners.insert(
        "ocr/rapid".into(),
        Arc::new(StressOcrRunner {
            calls: Arc::clone(&ocr_calls),
        }),
    );
    runners.insert(
        "clip/open".into(),
        Arc::new(StressClipRunner {
            calls: Arc::clone(&clip_calls),
        }),
    );

    (
        SearchEngine::with_runners(manifests, runners, cache),
        yolo_calls,
        ocr_calls,
        clip_calls,
    )
}

fn sharp_template(rgb_a: [u8; 3], rgb_b: [u8; 3]) -> ImageBuffer<Rgb<u8>, Vec<u8>> {
    ImageBuffer::from_fn(24, 24, |x, y| {
        if ((x / 3) + (y / 3)) % 2 == 0 {
            Rgb(rgb_a)
        } else {
            Rgb(rgb_b)
        }
    })
}

fn save_unique_bmp(template: &ImageBuffer<Rgb<u8>, Vec<u8>>, idx: u32, path: PathBuf) {
    let mut img = template.clone();
    // Encode full `idx` across pixels (0,0) and (1,0) so every image has a strictly unique blake3 hash
    // without distorting sharpness or dominant color statistics.
    let p0 = img.get_pixel(0, 0).0;
    let p1 = img.get_pixel(1, 0).0;
    img.put_pixel(
        0,
        0,
        Rgb([
            p0[0].wrapping_add((idx & 0x0F) as u8),
            p0[1].wrapping_add(((idx >> 4) & 0x0F) as u8),
            p0[2].wrapping_add(((idx >> 8) & 0x0F) as u8),
        ]),
    );
    img.put_pixel(
        1,
        0,
        Rgb([
            p1[0].wrapping_add(((idx >> 12) & 0x0F) as u8),
            p1[1].wrapping_add(((idx >> 16) & 0x0F) as u8),
            p1[2].wrapping_add(((idx >> 20) & 0x0F) as u8),
        ]),
    );
    img.save(path).unwrap();
}

#[test]
fn stress_usecase1_ml_dataset_curation_2000_images_short_circuit_and_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let ds = tmp.path().join("ml_dataset");
    fs::create_dir_all(&ds).unwrap();

    let blurry_tpl = ImageBuffer::from_pixel(24, 24, Rgb([110u8, 110, 110]));
    let sharp_tpl = sharp_template([210, 210, 210], [60, 60, 60]);

    // 1,200 blurry images (should short-circuit BEFORE yolo/coco!)
    for i in 0..1200u32 {
        save_unique_bmp(
            &blurry_tpl,
            i,
            ds.join(format!("b_{i:04}_2cats_sofa_clean.bmp")),
        );
    }
    // 200 sharp matching images: 2 cats on sofa, no dog
    for i in 0..200u32 {
        save_unique_bmp(
            &sharp_tpl,
            i,
            ds.join(format!("s1_{i:04}_2cats_sofa_clean.bmp")),
        );
    }
    // 200 sharp rejected by strict negation `-dog`
    for i in 0..200u32 {
        save_unique_bmp(
            &sharp_tpl,
            200 + i,
            ds.join(format!("s2_{i:04}_2cats_sofa_dog.bmp")),
        );
    }
    // 200 sharp rejected by exact quantifier `{2}` (has 3 cats)
    for i in 0..200u32 {
        save_unique_bmp(
            &sharp_tpl,
            400 + i,
            ds.join(format!("s3_{i:04}_3cats_sofa.bmp")),
        );
    }
    // 180 sharp empty scenes + 20 corrupted files
    for i in 0..180u32 {
        save_unique_bmp(&sharp_tpl, 600 + i, ds.join(format!("s4_{i:04}_empty.bmp")));
    }
    for i in 0..20u32 {
        fs::write(
            ds.join(format!("corrupt_{i:02}.jpg")),
            format!("bad-img-{i}"),
        )
        .unwrap();
    }

    let cache = Arc::new(CacheStore::open(&tmp.path().join("cache.sqlite")).unwrap());
    let (engine, yolo_calls, _, _) = build_starter_engine(cache);

    let query = "-blur cat{2} on couch -dog"; // tests alias `couch -> sofa` + quantifier + spatial + negation!
    let opts = SearchOptions {
        recursive: true,
        ..Default::default()
    };

    let t0 = Instant::now();
    let mut run1_paths = Vec::new();
    let s1 = engine
        .execute(query, SearchInput::Paths(vec![ds.clone()]), &opts, |m| {
            run1_paths.push(m.path.clone());
        })
        .unwrap();
    let cold_ms = t0.elapsed().as_millis();

    assert_eq!(s1.total_scanned, 2000);
    assert_eq!(s1.corrupt_skipped, 20);
    assert_eq!(s1.total_matched, 200);
    assert_eq!(s1.short_circuited, 1200);
    // Proof of FR-4.1: YOLO ran ONLY on the 780 non-blurry valid images, skipping all 1,200 blurry images!
    assert_eq!(yolo_calls.load(Ordering::SeqCst), 780);

    // Run 2 (warm cache): ZERO new YOLO invocations, 100% deterministic identical results!
    let t1 = Instant::now();
    let mut run2_paths = Vec::new();
    let s2 = engine
        .execute(query, SearchInput::Paths(vec![ds]), &opts, |m| {
            run2_paths.push(m.path.clone());
        })
        .unwrap();
    let warm_ms = t1.elapsed().as_millis();

    assert_eq!(yolo_calls.load(Ordering::SeqCst), 780);
    assert_eq!(run1_paths, run2_paths);
    assert_eq!(s2.total_matched, 200);
    assert_eq!(s2.cache_hits, 2760); // 1,980 quality + 780 yolo cache hits!
    eprintln!(
        "[UseCase 1: ML Curation 2000 imgs] cold={}ms, warm={}ms, short_circuited={}/1980, yolo_calls=780 (60.6% saved)",
        cold_ms, warm_ms, s1.short_circuited
    );
}

#[test]
fn stress_usecase2_qa_playwright_ocr_regex_and_anchor_1000_screenshots() {
    let tmp = tempfile::tempdir().unwrap();
    let ds = tmp.path().join("qa_screenshots");
    fs::create_dir_all(&ds).unwrap();

    let dark_tpl = ImageBuffer::from_pixel(24, 24, Rgb([12u8, 12, 12]));
    let light_tpl = sharp_template([240, 240, 240], [180, 180, 180]);

    // 400 dark blank screenshots (short-circuited BEFORE OCR!)
    for i in 0..400u32 {
        save_unique_bmp(&dark_tpl, i, ds.join(format!("d_{i:04}_err500_tr.bmp")));
    }
    // 150 light screenshots with ERR-500 at @top-right -> MATCH
    for i in 0..150u32 {
        save_unique_bmp(&light_tpl, i, ds.join(format!("l1_{i:04}_err500_tr.bmp")));
    }
    // 200 light screenshots with ERR-500 at @bottom-left -> NO MATCH (wrong anchor)
    for i in 0..200u32 {
        save_unique_bmp(
            &light_tpl,
            150 + i,
            ds.join(format!("l2_{i:04}_err500_bl.bmp")),
        );
    }
    // 250 light screenshots with ERR-200 at @top-right -> NO MATCH (regex rejects 2xx)
    for i in 0..250u32 {
        save_unique_bmp(
            &light_tpl,
            350 + i,
            ds.join(format!("l3_{i:04}_ok200_tr.bmp")),
        );
    }

    let cache = Arc::new(CacheStore::open(&tmp.path().join("cache.sqlite")).unwrap());
    let (engine, _, ocr_calls, _) = build_starter_engine(cache);

    let query = r#"-dark text:/ERR-[45]\d\d/ @top-right"#;
    let mut matches = Vec::new();
    let t0 = Instant::now();
    let s = engine
        .execute(
            query,
            SearchInput::Paths(vec![ds]),
            &SearchOptions::default(),
            |m| {
                matches.push(m.clone());
            },
        )
        .unwrap();
    let elapsed = t0.elapsed().as_millis();

    assert_eq!(s.total_scanned, 1000);
    assert_eq!(s.total_matched, 150);
    assert_eq!(s.short_circuited, 400);
    // OCR ran ONLY on the 600 non-dark screenshots!
    assert_eq!(ocr_calls.load(Ordering::SeqCst), 600);
    eprintln!(
        "[UseCase 2: QA OCR 1000 screenshots] elapsed={}ms, matched=150, ocr_calls=600 (40% skipped)",
        elapsed
    );
}

#[test]
fn stress_usecase3_ecommerce_crop_color_enriched_spatial_and_contact_sheet_500_images() {
    let tmp = tempfile::tempdir().unwrap();
    let ds = tmp.path().join("ecommerce");
    fs::create_dir_all(&ds).unwrap();

    // Paint left cup box region (`x: 0.10..0.35`, `y: 0.35..0.65`) RED vs BLUE, rest neutral gray!
    let make_desk = |cup_rgb: [u8; 3]| {
        ImageBuffer::from_fn(40, 40, |x, y| {
            if (4..=14).contains(&x) && (14..=26).contains(&y) {
                Rgb(cup_rgb)
            } else if ((x / 2) + (y / 2)) % 2 == 0 {
                Rgb([210u8, 210, 210])
            } else {
                Rgb([170u8, 170, 170])
            }
        })
    };

    let red_mug_desk = make_desk([230, 20, 20]);
    let blue_mug_desk = make_desk([20, 40, 230]);

    // 100 red mugs left-of laptop -> MATCH; 400 blue mugs left-of laptop -> NO MATCH
    for i in 0..100u32 {
        save_unique_bmp(
            &red_mug_desk,
            i,
            ds.join(format!("p1_{i:04}_desk_scene.bmp")),
        );
    }
    for i in 0..400u32 {
        save_unique_bmp(
            &blue_mug_desk,
            i,
            ds.join(format!("p2_{i:04}_desk_scene.bmp")),
        );
    }

    let cache = Arc::new(CacheStore::open(&tmp.path().join("cache.sqlite")).unwrap());
    let (engine, _, _, _) = build_starter_engine(cache);

    let query = "red mug left-of laptop";
    let mut matches: Vec<MatchRecord> = Vec::new();
    let t0 = Instant::now();
    let s = engine
        .execute(
            query,
            SearchInput::Paths(vec![ds]),
            &SearchOptions::default(),
            |m| {
                matches.push(m.clone());
            },
        )
        .unwrap();
    let elapsed = t0.elapsed().as_millis();

    assert_eq!(s.total_scanned, 500);
    assert_eq!(s.total_matched, 100);
    assert!(matches
        .iter()
        .all(|m| m.path.to_string_lossy().contains("p1_")));

    // Render a 36-tile (6x6) contact sheet with bounding boxes & labels
    let sheet_path = tmp.path().join("ecommerce_sheet.jpg");
    let t_sheet = Instant::now();
    generate_contact_sheet(&matches[..36], &sheet_path, &ContactSheetOptions::default()).unwrap();
    let sheet_ms = t_sheet.elapsed().as_millis();
    let decoded = picgrep_runners::decode_image_file(&sheet_path).unwrap();
    assert!(decoded.width >= 320 * 6);
    assert!(decoded.height >= 240 * 6);
    eprintln!(
        "[UseCase 3: E-commerce Crop Color + Spatial 500 imgs] elapsed={}ms, matched=100, 36-tile sheet={}ms ({}x{})",
        elapsed, sheet_ms, decoded.width, decoded.height
    );
}

#[test]
fn stress_usecase4_open_vocab_clip_fallback_and_concurrent_wal_readers_1000_images() {
    let tmp = tempfile::tempdir().unwrap();
    let ds = tmp.path().join("openvocab");
    fs::create_dir_all(&ds).unwrap();

    let blurry_dark = ImageBuffer::from_pixel(24, 24, Rgb([15u8, 15, 15]));
    let sharp_bright = sharp_template([220, 80, 220], [50, 200, 240]);

    // 700 blurry/dark images (short-circuited BEFORE expensive High-cost `clip/open`!)
    for i in 0..700u32 {
        save_unique_bmp(&blurry_dark, i, ds.join(format!("x_{i:04}_cyberpunk.bmp")));
    }
    // 100 sharp cyberpunk images -> MATCH
    for i in 0..100u32 {
        save_unique_bmp(
            &sharp_bright,
            i,
            ds.join(format!("y1_{i:04}_cyberpunk.bmp")),
        );
    }
    // 200 sharp non-cyberpunk images -> NO MATCH
    for i in 0..200u32 {
        save_unique_bmp(
            &sharp_bright,
            100 + i,
            ds.join(format!("y2_{i:04}_plain.bmp")),
        );
    }

    let db_path = tmp.path().join("shared_cache.sqlite");
    let cache = Arc::new(CacheStore::open(&db_path).unwrap());
    let (engine, _, _, clip_calls) = build_starter_engine(cache);
    let engine = Arc::new(engine);

    let query = "-blur -dark cyberpunk_neon";
    let mut baseline = Vec::new();
    let s = engine
        .execute(
            query,
            SearchInput::Paths(vec![ds.clone()]),
            &SearchOptions::default(),
            |m| {
                baseline.push(m.path.clone());
            },
        )
        .unwrap();

    assert_eq!(s.total_scanned, 1000);
    assert_eq!(s.total_matched, 100);
    assert_eq!(s.short_circuited, 700);
    // Expensive CLIP model skipped 70% of images!
    assert_eq!(clip_calls.load(Ordering::SeqCst), 300);

    // Concurrency stress: 4 parallel threads executing cached queries against the SAME SQLite WAL store!
    let t_conc = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..4 {
        let eng = Arc::clone(&engine);
        let dir = ds.clone();
        let expected = baseline.clone();
        handles.push(thread::spawn(move || {
            let mut got = Vec::new();
            let sum = eng
                .execute(
                    query,
                    SearchInput::Paths(vec![dir]),
                    &SearchOptions::default(),
                    |m| {
                        got.push(m.path.clone());
                    },
                )
                .unwrap();
            assert_eq!(sum.total_matched, 100);
            assert_eq!(got, expected);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    // Zero extra CLIP invocations across all 4 concurrent threads!
    assert_eq!(clip_calls.load(Ordering::SeqCst), 300);
    eprintln!(
        "[UseCase 4: Open-Vocab CLIP + 4-Thread Concurrent WAL 1000 imgs] clip_calls=300 (70% skipped), 4x parallel cached runs={}ms",
        t_conc.elapsed().as_millis()
    );
}
