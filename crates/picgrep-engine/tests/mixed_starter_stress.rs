//! Mixed multi-model stress tests combining 3 to 6 packages in single complex queries:
//! - Use Case A: All 5 Starter Pack models in one query (`core/quality` + `yolo/coco` + `core/color` + `ocr/rapid` + `clip/open`)
//! - Use Case B: Dual OR/AND short-circuiting (`overexposed | (person{2,} near car @bottom text:/PLATE-[A-Z0-9]+/)`)
//! - Use Case C: Cross-model & cross-modality spatial + namespace collision + negated crop color
//!   (`-blur (warehouse:bottle{2}~0.75 near person) (text:"FRAGILE" above warehouse:bottle) -(red warehouse:bottle)`)

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use image::{ImageBuffer, Rgb};
use picgrep_cache::CacheStore;
use picgrep_core::{
    BoundingBox, CostTier, Detection, InferenceOutput, Manifest, OcrSpan, Role, SceneTag,
};
use picgrep_engine::{
    generate_contact_sheet, ContactSheetOptions, MatchRecord, SearchEngine, SearchInput,
    SearchOptions,
};
use picgrep_registry::starter::load_embedded_manifests;
use picgrep_runners::{ColorRunner, DecodedImage, QualityRunner, Runner, RunnerError};

// ---- Deterministic Synthetic Multi-Scenario Runners ----

struct MixedYoloRunner {
    calls: Arc<AtomicUsize>,
}

impl Runner for MixedYoloRunner {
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

                // Use Case A scenarios: desk (`cup` left-of `laptop` @center)
                if name.contains("desk_ok") {
                    detections.push(Detection {
                        label: "cup".into(),
                        bbox: BoundingBox::new(0.10, 0.35, 0.35, 0.65),
                        conf: 0.91,
                        attrs: vec![],
                    });
                    detections.push(Detection {
                        label: "laptop".into(),
                        bbox: BoundingBox::new(0.42, 0.35, 0.72, 0.65), // center=(0.57, 0.50) -> @center!
                        conf: 0.95,
                        attrs: vec![],
                    });
                } else if name.contains("desk_lowconf") {
                    detections.push(Detection {
                        label: "cup".into(),
                        bbox: BoundingBox::new(0.10, 0.35, 0.35, 0.65),
                        conf: 0.65, // fails `mug~0.8`
                        attrs: vec![],
                    });
                    detections.push(Detection {
                        label: "laptop".into(),
                        bbox: BoundingBox::new(0.42, 0.35, 0.72, 0.65),
                        conf: 0.95,
                        attrs: vec![],
                    });
                } else if name.contains("desk_with_dog") {
                    detections.push(Detection {
                        label: "cup".into(),
                        bbox: BoundingBox::new(0.10, 0.35, 0.35, 0.65),
                        conf: 0.91,
                        attrs: vec![],
                    });
                    detections.push(Detection {
                        label: "laptop".into(),
                        bbox: BoundingBox::new(0.42, 0.35, 0.72, 0.65),
                        conf: 0.95,
                        attrs: vec![],
                    });
                    detections.push(Detection {
                        label: "dog".into(),
                        bbox: BoundingBox::new(0.75, 0.70, 0.95, 0.95),
                        conf: 0.85,
                        attrs: vec![],
                    });
                }

                // Use Case B scenarios: CCTV (`person{2,} near car @bottom`)
                if name.contains("cctv_2p_car") {
                    detections.push(Detection {
                        label: "car".into(),
                        bbox: BoundingBox::new(0.25, 0.60, 0.75, 0.92), // center y=0.76 -> @bottom
                        conf: 0.94,
                        attrs: vec![],
                    });
                    detections.push(Detection {
                        label: "person".into(),
                        bbox: BoundingBox::new(0.12, 0.55, 0.24, 0.90), // edge dist 0.01 -> near car
                        conf: 0.88,
                        attrs: vec![],
                    });
                    detections.push(Detection {
                        label: "person".into(),
                        bbox: BoundingBox::new(0.76, 0.55, 0.88, 0.90), // edge dist 0.01 -> near car
                        conf: 0.87,
                        attrs: vec![],
                    });
                } else if name.contains("cctv_1p_car") {
                    detections.push(Detection {
                        label: "car".into(),
                        bbox: BoundingBox::new(0.25, 0.60, 0.75, 0.92),
                        conf: 0.94,
                        attrs: vec![],
                    });
                    detections.push(Detection {
                        label: "person".into(),
                        bbox: BoundingBox::new(0.12, 0.55, 0.24, 0.90),
                        conf: 0.88,
                        attrs: vec![],
                    });
                }

                // Use Case C scenarios: Warehouse worker (`person` near boxes)
                if name.contains("wh_worker") {
                    detections.push(Detection {
                        label: "person".into(),
                        bbox: BoundingBox::new(0.68, 0.40, 0.90, 0.88),
                        conf: 0.92,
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

struct MixedWarehouseRunner {
    calls: Arc<AtomicUsize>,
}

impl Runner for MixedWarehouseRunner {
    fn package_id(&self) -> &str {
        "warehouse/audit"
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
                if name.contains("wh_2boxes") {
                    // Two bottles near worker (x=0.68..0.90), within edge dist <= 0.15
                    detections.push(Detection {
                        label: "bottle".into(),
                        bbox: BoundingBox::new(0.54, 0.48, 0.66, 0.66),
                        conf: 0.90,
                        attrs: vec![],
                    });
                    detections.push(Detection {
                        label: "bottle".into(),
                        bbox: BoundingBox::new(0.54, 0.68, 0.66, 0.86),
                        conf: 0.86,
                        attrs: vec![],
                    });
                } else if name.contains("wh_1box") {
                    detections.push(Detection {
                        label: "bottle".into(),
                        bbox: BoundingBox::new(0.54, 0.48, 0.66, 0.66),
                        conf: 0.90,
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
        Ok((self.infer_batch(batch, conf_floor, prompts)?, 6.0))
    }
}

struct MixedOcrRunner {
    calls: Arc<AtomicUsize>,
}

impl Runner for MixedOcrRunner {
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

                if name.contains("sale_tr") {
                    ocr_spans.push(OcrSpan {
                        text: "MEGA SALE-2026".into(),
                        bbox: BoundingBox::new(0.65, 0.05, 0.95, 0.18), // @top-right
                        conf: 0.95,
                    });
                } else if name.contains("sale_bl") {
                    ocr_spans.push(OcrSpan {
                        text: "MEGA SALE-2026".into(),
                        bbox: BoundingBox::new(0.05, 0.80, 0.35, 0.95), // @bottom-left (fails @top-right)
                        conf: 0.95,
                    });
                }

                if name.contains("plate_ok") {
                    ocr_spans.push(OcrSpan {
                        text: "PLATE-AB1234".into(),
                        bbox: BoundingBox::new(0.40, 0.78, 0.60, 0.86),
                        conf: 0.93,
                    });
                }

                if name.contains("fragile_above") {
                    // Positioned directly ABOVE the warehouse box (`x: 0.54..0.66, y: 0.48..0.66`)
                    ocr_spans.push(OcrSpan {
                        text: "HANDLE FRAGILE".into(),
                        bbox: BoundingBox::new(0.52, 0.25, 0.68, 0.42),
                        conf: 0.94,
                    });
                } else if name.contains("fragile_below") {
                    // Positioned BELOW boxes (fails `above`)
                    ocr_spans.push(OcrSpan {
                        text: "HANDLE FRAGILE".into(),
                        bbox: BoundingBox::new(0.52, 0.88, 0.68, 0.98),
                        conf: 0.94,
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

struct MixedClipRunner {
    calls: Arc<AtomicUsize>,
}

impl Runner for MixedClipRunner {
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
            let embedding = vec![if name.contains("neon_yes") {
                0.88
            } else {
                0.05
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
                0.05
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

fn warehouse_manifest() -> Manifest {
    Manifest {
        id: "warehouse/audit".into(),
        version: "1.0.0".into(),
        license: "MIT".into(),
        commercial_use: Some(true),
        description:
            "Warehouse parcel & bottle detector (intentionally collides with yolo/coco `bottle`)"
                .into(),
        role: Role::Detector,
        cost: CostTier::Low,
        runner: "onnx-yolo".into(),
        default_conf: 0.4,
        cache_conf_floor: Some(0.15),
        est_ms: Some(6.0),
        input_size: Some([640, 640]),
        classes: vec!["bottle".into(), "pallet".into()],
        tags: vec![],
        aliases: BTreeMap::new(),
        weights: vec![],
        assets: vec![],
        plugin: None,
        preprocess: Default::default(),
    }
}

struct MixedTestHarness {
    engine: SearchEngine,
    yolo_calls: Arc<AtomicUsize>,
    wh_calls: Arc<AtomicUsize>,
    ocr_calls: Arc<AtomicUsize>,
    clip_calls: Arc<AtomicUsize>,
}

const STARTER_FIVE: &[&str] = &[
    "core/quality",
    "core/color",
    "yolo/coco",
    "ocr/rapid",
    "clip/open",
];

fn starter_five_manifests() -> Vec<Manifest> {
    load_embedded_manifests()
        .into_iter()
        .filter(|m| STARTER_FIVE.contains(&m.id.as_str()))
        .collect()
}

fn build_mixed_harness(cache: Arc<CacheStore>, include_warehouse: bool) -> MixedTestHarness {
    let mut manifests = starter_five_manifests();
    if include_warehouse {
        manifests.push(warehouse_manifest());
    }
    let yolo_calls = Arc::new(AtomicUsize::new(0));
    let wh_calls = Arc::new(AtomicUsize::new(0));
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
        Arc::new(MixedYoloRunner {
            calls: Arc::clone(&yolo_calls),
        }),
    );
    runners.insert(
        "ocr/rapid".into(),
        Arc::new(MixedOcrRunner {
            calls: Arc::clone(&ocr_calls),
        }),
    );
    runners.insert(
        "clip/open".into(),
        Arc::new(MixedClipRunner {
            calls: Arc::clone(&clip_calls),
        }),
    );
    if include_warehouse {
        runners.insert(
            "warehouse/audit".into(),
            Arc::new(MixedWarehouseRunner {
                calls: Arc::clone(&wh_calls),
            }),
        );
    }

    MixedTestHarness {
        engine: SearchEngine::with_runners(manifests, runners, cache),
        yolo_calls,
        wh_calls,
        ocr_calls,
        clip_calls,
    }
}

fn save_unique_bmp(template: &ImageBuffer<Rgb<u8>, Vec<u8>>, idx: u32, path: PathBuf) {
    let mut img = template.clone();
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

/// Mixed Use Case A: ALL 5 Starter Pack models combined in a single query!
/// Query: `-blur -dark red mug~0.8 left-of laptop @center text:/SALE-\d+/ @top-right cyberpunk_neon -(dog | cat)`
#[test]
fn mixed_usecase_a_all_five_starter_models_in_one_query_1500_images() {
    let tmp = tempfile::tempdir().unwrap();
    let ds = tmp.path().join("all5_funnel");
    fs::create_dir_all(&ds).unwrap();

    // Paint the cup crop (`x: 0.10..0.35`, `y: 0.35..0.65` on 40x40 = x:4..14, y:14..26) RED vs BLUE
    let make_desk = |cup_rgb: [u8; 3]| {
        ImageBuffer::from_fn(40, 40, |x, y| {
            if (4..=14).contains(&x) && (14..=26).contains(&y) {
                Rgb(cup_rgb)
            } else if ((x / 2) + (y / 2)) % 2 == 0 {
                Rgb([215u8, 215, 215])
            } else {
                Rgb([155u8, 155, 155])
            }
        })
    };
    let blurry_dark = ImageBuffer::from_pixel(40, 40, Rgb([14u8, 14, 14]));
    let red_desk = make_desk([232, 18, 18]);
    let blue_desk = make_desk([18, 35, 232]);

    // 1) 600 blurry/dark -> killed immediately at Stage 1 (`core/quality`, VeryLow)
    for i in 0..600u32 {
        save_unique_bmp(
            &blurry_dark,
            i,
            ds.join(format!("a1_{i:04}_desk_ok_sale_tr_neon_yes.bmp")),
        );
    }
    // 2) 150 sharp red desk, low cup conf (0.65 < 0.8) -> rejected by `mug~0.8`
    for i in 0..150u32 {
        save_unique_bmp(
            &red_desk,
            600 + i,
            ds.join(format!("a2_{i:04}_desk_lowconf_sale_tr_neon_yes.bmp")),
        );
    }
    // 3) 150 sharp red desk with dog -> rejected by `-(dog | cat)`
    for i in 0..150u32 {
        save_unique_bmp(
            &red_desk,
            750 + i,
            ds.join(format!("a3_{i:04}_desk_with_dog_sale_tr_neon_yes.bmp")),
        );
    }
    // 4) 200 sharp BLUE mug desk -> rejected by `core/color` crop enricher (`red mug`)
    for i in 0..200u32 {
        save_unique_bmp(
            &blue_desk,
            900 + i,
            ds.join(format!("a4_{i:04}_desk_ok_sale_tr_neon_yes.bmp")),
        );
    }
    // 5) 200 sharp red mug desk, SALE banner in wrong corner (@bottom-left) -> rejected by `ocr/rapid`
    for i in 0..200u32 {
        save_unique_bmp(
            &red_desk,
            1100 + i,
            ds.join(format!("a5_{i:04}_desk_ok_sale_bl_neon_yes.bmp")),
        );
    }
    // 6) 100 pass quality + YOLO + color + OCR, fail CLIP `cyberpunk_neon`
    for i in 0..100u32 {
        save_unique_bmp(
            &red_desk,
            1300 + i,
            ds.join(format!("a6_{i:04}_desk_ok_sale_tr_neon_no.bmp")),
        );
    }
    // 7) 100 pass ALL 5 Starter Pack models -> MATCH!
    for i in 0..100u32 {
        save_unique_bmp(
            &red_desk,
            1400 + i,
            ds.join(format!("a7_{i:04}_desk_ok_sale_tr_neon_yes.bmp")),
        );
    }

    let cache = Arc::new(CacheStore::open(&tmp.path().join("all5.sqlite")).unwrap());
    let h = build_mixed_harness(cache, false);

    let query = r#"-blur -dark red mug~0.8 left-of laptop @center text:/SALE-\d+/ @top-right cyberpunk_neon -(dog | cat)"#;

    let mut matches: Vec<MatchRecord> = Vec::new();
    let t0 = Instant::now();
    let s1 = h
        .engine
        .execute(
            query,
            SearchInput::Paths(vec![ds.clone()]),
            &SearchOptions::default(),
            |m| {
                matches.push(m.clone());
            },
        )
        .unwrap();
    let cold_ms = t0.elapsed().as_millis();

    assert_eq!(s1.total_scanned, 1500);
    assert_eq!(s1.total_matched, 100);
    assert!(matches
        .iter()
        .all(|m| m.path.to_string_lossy().contains("a7_")));

    // Verify dependency-aware funnel short-circuiting (`yolo/coco` 12ms -> `core/color` 12.4ms -> `ocr/rapid` 35ms -> `clip/open` 80ms):
    // - 600 blurry/dark killed at `core/quality` (0.5ms) -> 900 reach `yolo/coco` (12ms)
    // - 150 lowconf + 150 with_dog killed at `yolo/coco` -> 600 reach `core/color` crop enricher (12.4ms)
    // - 200 BLUE mug killed at `core/color` BEFORE slow `ocr/rapid` (35ms)! -> only 400 reach OCR (73.3% OCR saved!)
    // - 200 wrong-corner SALE killed at `ocr/rapid` -> only 200 reach `clip/open` (80ms) (86.7% CLIP saved!)
    assert_eq!(h.yolo_calls.load(Ordering::SeqCst), 900);
    assert_eq!(h.ocr_calls.load(Ordering::SeqCst), 400);
    assert_eq!(h.clip_calls.load(Ordering::SeqCst), 200);
    assert_eq!(s1.short_circuited, 1300);

    // Every matched record must include BOTH YOLO boxes (`cup`, `laptop`) and OCR box (`text:MEGA SALE-2026`)
    assert_eq!(matches[0].matched_boxes.len(), 3);

    // Render 16-tile contact sheet combining detector + OCR bounding boxes
    let sheet_path = tmp.path().join("all5_sheet.jpg");
    generate_contact_sheet(&matches[..16], &sheet_path, &ContactSheetOptions::default()).unwrap();
    assert!(sheet_path.exists());

    // Warm cached re-run: ZERO new inferences, 100% deterministic identical results!
    let t1 = Instant::now();
    let mut matches2 = Vec::new();
    let s2 = h
        .engine
        .execute(
            query,
            SearchInput::Paths(vec![ds]),
            &SearchOptions::default(),
            |m| {
                matches2.push(m.path.clone());
            },
        )
        .unwrap();
    let warm_ms = t1.elapsed().as_millis();

    assert_eq!(h.clip_calls.load(Ordering::SeqCst), 200);
    assert_eq!(s2.cache_misses, 0);
    assert_eq!(
        matches.iter().map(|m| m.path.clone()).collect::<Vec<_>>(),
        matches2
    );

    eprintln!(
        "[Mixed A — All 5 Starter Models (1,500 imgs)] cold={}ms, warm={}ms, short_circuited=1300/1500 | calls: yolo=900, ocr=400 (73.3% OCR saved), clip=200 (86.7% CLIP saved)",
        cold_ms, warm_ms
    );
}

/// Mixed Use Case B: Dual OR fast-path (`True OR Unknown == True`) + AND fallback (`False AND Unknown == False`)!
/// Query: `overexposed | (person{2,} near car @bottom text:/PLATE-[A-Z0-9]+/)`
#[test]
fn mixed_usecase_b_or_fastpath_plus_spatial_and_ocr_1200_images() {
    let tmp = tempfile::tempdir().unwrap();
    let ds = tmp.path().join("cctv_or");
    fs::create_dir_all(&ds).unwrap();

    let overexposed_tpl = ImageBuffer::from_pixel(24, 24, Rgb([248u8, 248, 248]));
    let normal_tpl = ImageBuffer::from_fn(24, 24, |x, y| {
        if ((x / 3) + (y / 3)) % 2 == 0 {
            Rgb([160u8, 160, 160])
        } else {
            Rgb([90u8, 90, 90])
        }
    });

    // 500 overexposed frames -> immediately TRUE at `core/quality`, skipping BOTH OCR & YOLO!
    for i in 0..500u32 {
        save_unique_bmp(&overexposed_tpl, i, ds.join(format!("b1_{i:04}_empty.bmp")));
    }
    // 200 normal frames with 2 persons near car @bottom + valid license plate -> TRUE via right branch!
    for i in 0..200u32 {
        save_unique_bmp(
            &normal_tpl,
            500 + i,
            ds.join(format!("b2_{i:04}_cctv_2p_car_plate_ok.bmp")),
        );
    }
    // 250 normal frames with plate BUT only 1 person (fails `person{2,}`) -> FALSE
    for i in 0..250u32 {
        save_unique_bmp(
            &normal_tpl,
            700 + i,
            ds.join(format!("b3_{i:04}_cctv_1p_car_plate_ok.bmp")),
        );
    }
    // 250 normal frames with NO plate -> killed at OCR BEFORE YOLO!
    for i in 0..250u32 {
        save_unique_bmp(
            &normal_tpl,
            950 + i,
            ds.join(format!("b4_{i:04}_cctv_2p_car_noplate.bmp")),
        );
    }

    let cache = Arc::new(CacheStore::open(&tmp.path().join("cctv.sqlite")).unwrap());
    let h = build_mixed_harness(cache, false);

    let query = r#"overexposed | (person{2,} near car @bottom text:/PLATE-[A-Z0-9]+/)"#;
    let t0 = Instant::now();
    let s = h
        .engine
        .execute(
            query,
            SearchInput::Paths(vec![ds]),
            &SearchOptions::default(),
            |_| {},
        )
        .unwrap();
    let elapsed = t0.elapsed().as_millis();

    assert_eq!(s.total_scanned, 1200);
    assert_eq!(s.total_matched, 700); // 500 overexposed + 200 valid CCTV captures
                                      // 500 overexposed frames skipped BOTH YOLO & OCR (True OR Unknown == True)!
                                      // On the 700 normal frames, `yolo/coco` (12ms) runs BEFORE `ocr/rapid` (35ms),
                                      // eliminating the 250 1-person frames BEFORE OCR!
    assert_eq!(h.yolo_calls.load(Ordering::SeqCst), 700);
    assert_eq!(h.ocr_calls.load(Ordering::SeqCst), 450);
    assert_eq!(s.short_circuited, 750);

    eprintln!(
        "[Mixed B — OR Fast-Path + Spatial + OCR (1,200 imgs)] elapsed={}ms, matched=700 | yolo=700 (41.7% saved), ocr=450 (62.5% saved)",
        elapsed
    );
}

/// Mixed Use Case C: Namespace Collision + Cross-Model Spatial (`warehouse:box` near `yolo:person`)
///                   + Cross-Modality Spatial (`text:"FRAGILE"` above `warehouse:box`)
///                   + Negated Crop-Enriched Object (`-(red warehouse:box)`)
#[test]
fn mixed_usecase_c_cross_model_cross_modality_namespace_and_negated_color_1000_images() {
    let tmp = tempfile::tempdir().unwrap();
    let ds = tmp.path().join("warehouse_mix");
    fs::create_dir_all(&ds).unwrap();

    // Paint the warehouse box crop (`x: 0.54..0.66, y: 0.48..0.66` on 50x50 = x:27..33, y:24..33)
    // either clean brown/gray cardboard OR red-tagged damaged box!
    let make_wh = |box_rgb: [u8; 3]| {
        ImageBuffer::from_fn(50, 50, |x, y| {
            if (27..=33).contains(&x) && (24..=43).contains(&y) {
                Rgb(box_rgb)
            } else if ((x / 2) + (y / 2)) % 2 == 0 {
                Rgb([210u8, 210, 210])
            } else {
                Rgb([140u8, 140, 140])
            }
        })
    };
    let blurry = ImageBuffer::from_pixel(50, 50, Rgb([120u8, 120, 120]));
    let clean_box = make_wh([130, 130, 130]); // neutral gray cardboard (NOT red)
    let red_damaged_box = make_wh([235, 15, 15]); // red hazard/damage label (rejected by `-(red warehouse:box)`)

    // 300 blurry -> skipped immediately at `core/quality`
    for i in 0..300u32 {
        save_unique_bmp(
            &blurry,
            i,
            ds.join(format!("c1_{i:04}_wh_2boxes_wh_worker_fragile_above.bmp")),
        );
    }
    // 200 sharp, only 1 box (fails `warehouse:box{2}`)
    for i in 0..200u32 {
        save_unique_bmp(
            &clean_box,
            300 + i,
            ds.join(format!("c2_{i:04}_wh_1box_wh_worker_fragile_above.bmp")),
        );
    }
    // 150 sharp, 2 clean boxes + worker, BUT FRAGILE label is BELOW boxes (fails `above`)
    for i in 0..150u32 {
        save_unique_bmp(
            &clean_box,
            500 + i,
            ds.join(format!("c3_{i:04}_wh_2boxes_wh_worker_fragile_below.bmp")),
        );
    }
    // 150 sharp, 2 RED damaged boxes + worker + FRAGILE above -> rejected by `-(red warehouse:box)`!
    for i in 0..150u32 {
        save_unique_bmp(
            &red_damaged_box,
            650 + i,
            ds.join(format!("c4_{i:04}_wh_2boxes_wh_worker_fragile_above.bmp")),
        );
    }
    // 200 sharp, 2 clean boxes near worker + FRAGILE above + no red box -> MATCH!
    for i in 0..200u32 {
        save_unique_bmp(
            &clean_box,
            800 + i,
            ds.join(format!("c5_{i:04}_wh_2boxes_wh_worker_fragile_above.bmp")),
        );
    }

    let cache = Arc::new(CacheStore::open(&tmp.path().join("wh.sqlite")).unwrap());
    let h = build_mixed_harness(cache, true);

    // First verify bare `bottle` fails static scope checking with collision error E104!
    let err = h.engine.plan_query("bottle").unwrap_err();
    assert!(err.to_string().contains("E104"));

    let query = r#"-blur (warehouse:bottle{2}~0.75 near person) (text:"FRAGILE" above warehouse:bottle) -(red warehouse:bottle)"#;
    let mut matched = Vec::new();
    let t0 = Instant::now();
    let s = h
        .engine
        .execute(
            query,
            SearchInput::Paths(vec![ds]),
            &SearchOptions::default(),
            |m| {
                matched.push(m.path.clone());
            },
        )
        .unwrap();
    let elapsed = t0.elapsed().as_millis();

    assert_eq!(s.total_scanned, 1000);
    assert_eq!(s.total_matched, 200);
    assert!(matched.iter().all(|p| p.to_string_lossy().contains("c5_")));
    // Multi-stage funnel short-circuiting (`warehouse/audit` 6ms -> `core/color` 6.4ms -> `yolo/coco` 12ms -> `ocr/rapid` 35ms):
    // - `warehouse/audit` (Low, 6ms): 700 calls (300 blurry skipped at `core/quality`)
    // - `core/color` (Low enricher, 6.4ms): kills 150 red-damaged boxes BEFORE YOLO & OCR!
    // - `yolo/coco` (Medium, 12ms): 550 calls (kills 200 1-box images BEFORE slow `ocr/rapid`!)
    // - `ocr/rapid` (Medium, 35ms): 350 calls (65% of slow OCR calls eliminated!)
    assert_eq!(h.wh_calls.load(Ordering::SeqCst), 700);
    assert_eq!(h.yolo_calls.load(Ordering::SeqCst), 550);
    assert_eq!(h.ocr_calls.load(Ordering::SeqCst), 350);

    eprintln!(
        "[Mixed C — Cross-Model + Cross-Modality + Collision + Negated Color (1,000 imgs)] elapsed={}ms, matched=200 | wh=700 (30% saved), yolo=550 (45% saved), ocr=350 (65% saved)",
        elapsed
    );
}

/// Mixed Use Case D: Verifies BOTH:
/// 1. Threshold tuning (`mug~0.8` -> `mug~0.6` -> `mug~0.35`) gets **0 cache misses** via low `cache_conf_floor` (0.15).
/// 2. Adaptive hardware EMA timings dynamically reorder `ExecutionPlan` when measured speeds reverse!
#[test]
fn mixed_usecase_d_threshold_tuning_zero_cache_miss_and_adaptive_planner_flip() {
    let tmp = tempfile::tempdir().unwrap();
    let ds = tmp.path().join("tuning");
    fs::create_dir_all(&ds).unwrap();

    let sharp = ImageBuffer::from_fn(24, 24, |x, y| {
        if ((x / 3) + (y / 3)) % 2 == 0 {
            Rgb([220u8, 220, 220])
        } else {
            Rgb([60u8, 60, 60])
        }
    });
    // 10 high-conf cups (0.91) + 10 mid-conf cups (0.65)
    for i in 0..10u32 {
        save_unique_bmp(&sharp, i, ds.join(format!("hi_{i:02}_desk_ok.bmp")));
        save_unique_bmp(
            &sharp,
            10 + i,
            ds.join(format!("mid_{i:02}_desk_lowconf.bmp")),
        );
    }

    let cache = Arc::new(CacheStore::open(&tmp.path().join("adaptive.sqlite")).unwrap());
    let h = build_mixed_harness(Arc::clone(&cache), false);

    // 1. Default plan puts `yolo/coco` (est 12ms) BEFORE `ocr/rapid` (est 35ms)
    let (_, plan_default) = h.engine.plan_query(r#"mug~0.8 text:"SALE""#).unwrap();
    assert_eq!(plan_default.stages[0].package_id, "yolo/coco");
    assert_eq!(plan_default.stages[1].package_id, "ocr/rapid");

    // 2. Run at high threshold `mug~0.8` -> matches ONLY the 10 high-conf images (0.91 >= 0.80)
    let s_high = h
        .engine
        .execute(
            "mug~0.8",
            SearchInput::Paths(vec![ds.clone()]),
            &SearchOptions::default(),
            |_| {},
        )
        .unwrap();
    assert_eq!(s_high.total_matched, 10);
    assert_eq!(h.yolo_calls.load(Ordering::SeqCst), 20);

    // 3. Agent lowers threshold to `mug~0.6` -> matches ALL 20 images (0.91 & 0.65 >= 0.60)
    //    with **ZERO cache misses and ZERO extra YOLO invocations**!
    let s_mid = h
        .engine
        .execute(
            "mug~0.6",
            SearchInput::Paths(vec![ds.clone()]),
            &SearchOptions::default(),
            |_| {},
        )
        .unwrap();
    assert_eq!(s_mid.total_matched, 20);
    assert_eq!(s_mid.cache_misses, 0);
    assert_eq!(s_mid.cache_hits, 20);
    assert_eq!(h.yolo_calls.load(Ordering::SeqCst), 20);

    // 4. Lowering BELOW `cache_conf_floor` (0.15) to `mug~0.05` safely misses, re-runs,
    //    AND prunes the superseded 0.15 rows so DB stays at 20 rows (zero bloat!).
    let s_ultra = h
        .engine
        .execute(
            "mug~0.05",
            SearchInput::Paths(vec![ds.clone()]),
            &SearchOptions::default(),
            |_| {},
        )
        .unwrap();
    assert_eq!(s_ultra.total_matched, 20);
    assert_eq!(s_ultra.cache_misses, 20);
    assert_eq!(h.yolo_calls.load(Ordering::SeqCst), 40);
    assert_eq!(cache.stats().unwrap().total_entries, 20);

    // 5. Going BACK UP (`mug~0.05` -> `mug~0.8`) hits the 0.05 superset cache with ZERO misses & ZERO extra YOLO calls!
    let s_back_up = h
        .engine
        .execute(
            "mug~0.8",
            SearchInput::Paths(vec![ds]),
            &SearchOptions::default(),
            |_| {},
        )
        .unwrap();
    assert_eq!(s_back_up.total_matched, 10);
    assert_eq!(s_back_up.cache_misses, 0);
    assert_eq!(s_back_up.cache_hits, 20);
    assert_eq!(h.yolo_calls.load(Ordering::SeqCst), 40);

    // 6. Provider-Scoped Adaptive Cost Flip:
    //    Record slow CPU timings (`yolo/coco` 55ms, `ocr/rapid` 7ms) under `"cpu"`,
    //    and fast GPU timings (`yolo/coco` 4ms, `ocr/rapid` 22ms) under `"cuda"` ->
    //    verify `"cpu"` flips to `ocr -> yolo`, while `"cuda"` stays `yolo -> ocr` without CPU pollution!
    let manifests = starter_five_manifests();
    let record = |id: &str, provider: &str, ms: f32| {
        let manifest = manifests.iter().find(|m| m.id == id).unwrap();
        let version = manifest.cache_version();
        cache.record_timing(id, &version, provider, ms).unwrap();
    };
    for _ in 0..10 {
        record("yolo/coco", "cpu", 55.0);
        record("ocr/rapid", "cpu", 7.0);
        record("yolo/coco", "cuda", 4.0);
        record("ocr/rapid", "cuda", 22.0);
    }
    let (_, plan_cpu) = h.engine.plan_query(r#"mug~0.8 text:"SALE""#).unwrap();
    assert_eq!(plan_cpu.stages[0].package_id, "ocr/rapid");
    assert!(plan_cpu.stages[0].adaptive_timing);
    assert_eq!(plan_cpu.stages[1].package_id, "yolo/coco");

    let cuda_engine = SearchEngine::with_runners_and_provider(
        starter_five_manifests(),
        BTreeMap::new(),
        Arc::clone(&cache),
        "cuda",
    );
    let (_, plan_cuda) = cuda_engine.plan_query(r#"mug~0.8 text:"SALE""#).unwrap();
    assert_eq!(plan_cuda.stages[0].package_id, "yolo/coco");
    assert!(plan_cuda.stages[0].adaptive_timing);
    assert_eq!(plan_cuda.stages[1].package_id, "ocr/rapid");

    eprintln!(
        "[Mixed D — Superset Cache + Zero Bloat + Provider-Scoped Adaptive Flip] ~0.8->~0.6->~0.05->~0.8: 0 misses on superset (20 rows total) | cpu={}->{}, cuda={}->{}",
        plan_cpu.stages[0].package_id,
        plan_cpu.stages[1].package_id,
        plan_cuda.stages[0].package_id,
        plan_cuda.stages[1].package_id
    );
}
