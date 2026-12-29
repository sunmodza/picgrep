//! Real ONNX Runtime (`ort` + live `onnxruntime.dll` / `libonnxruntime.so`) End-to-End Test & Benchmark.
//!
//! Generates spec-compliant binary `.onnx` graphs (IR v8, opset 17) containing real `GlobalAveragePool`,
//! `Reshape`, and `Gemm` layers, loads them through the REAL ONNX Runtime shared library on this host,
//! and benchmarks:
//!   1. Naive execution (no short-circuiting, `--no-cache`): runs YOLO + OCR on all 300 images
//!   2. Funnel Short-Circuit (`-blur cat on sofa text:"ERR50"`): skips blurry/non-matching images before ONNX
//!   3. Warm Cache (SQLite WAL): 100% cache hit on repeated query
//!
//! Plus generates a real Contact Sheet JPEG with both real ONNX YOLO & ONNX OCR boxes.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use image::{ImageBuffer, Rgb};
use picgrep_cache::CacheStore;
use picgrep_core::{CostTier, ExecutionProviderPref, Manifest, PicgrepPaths, Role, WeightSource};
use picgrep_engine::{
    generate_contact_sheet, ContactSheetOptions, MatchRecord, SearchEngine, SearchInput,
    SearchOptions,
};
use picgrep_runners::{detect_runtime_info, OnnxOcrRunner, OnnxYoloRunner, QualityRunner, Runner};

// ---- Minimal Spec-Compliant ONNX Protobuf Builder (IR v8, Opset 17) ----

fn push_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        buf.push(b);
        if v == 0 {
            break;
        }
    }
}

fn push_tag(buf: &mut Vec<u8>, field: u32, wire_type: u32) {
    push_varint(buf, u64::from((field << 3) | wire_type));
}

fn push_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
    push_tag(buf, field, 2);
    push_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn push_string(buf: &mut Vec<u8>, field: u32, s: &str) {
    push_bytes(buf, field, s.as_bytes());
}

fn push_int64(buf: &mut Vec<u8>, field: u32, v: i64) {
    push_tag(buf, field, 0);
    push_varint(buf, v as u64);
}

fn encode_value_info(name: &str, elem_type: i64, dims: &[i64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim = Vec::new();
        push_int64(&mut dim, 1, d); // dim_value
        push_bytes(&mut shape, 1, &dim);
    }
    let mut tensor_type = Vec::new();
    push_int64(&mut tensor_type, 1, elem_type); // 1 = FLOAT
    push_bytes(&mut tensor_type, 2, &shape);

    let mut type_proto = Vec::new();
    push_bytes(&mut type_proto, 1, &tensor_type);

    let mut vi = Vec::new();
    push_string(&mut vi, 1, name);
    push_bytes(&mut vi, 2, &type_proto);
    vi
}

fn encode_tensor_f32(name: &str, dims: &[i64], values: &[f32]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let mut t = Vec::new();
    for &d in dims {
        push_int64(&mut t, 1, d); // dims
    }
    push_int64(&mut t, 2, 1); // data_type = FLOAT (1)
    push_string(&mut t, 8, name);
    push_bytes(&mut t, 9, &raw); // raw_data
    t
}

fn encode_tensor_i64(name: &str, dims: &[i64], values: &[i64]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(values.len() * 8);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let mut t = Vec::new();
    for &d in dims {
        push_int64(&mut t, 1, d);
    }
    push_int64(&mut t, 2, 7); // data_type = INT64 (7)
    push_string(&mut t, 8, name);
    push_bytes(&mut t, 9, &raw);
    t
}

fn encode_node(op_type: &str, inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
    let mut n = Vec::new();
    for i in inputs {
        push_string(&mut n, 1, i);
    }
    for o in outputs {
        push_string(&mut n, 2, o);
    }
    push_string(&mut n, 4, op_type);
    n
}

fn build_gap_gemm_reshape_onnx(
    in_h: i64,
    in_w: i64,
    out_dims: &[i64],
    weight_3_by_out: &[f32],
    bias_out: &[f32],
) -> Vec<u8> {
    let out_flat: i64 = out_dims.iter().product();
    assert_eq!(weight_3_by_out.len(), (3 * out_flat) as usize);
    assert_eq!(bias_out.len(), out_flat as usize);

    let mut graph = Vec::new();
    // Nodes: GlobalAveragePool -> Reshape([1,3]) -> Gemm([1,out_flat]) -> Reshape(out_dims)
    push_bytes(
        &mut graph,
        1,
        &encode_node("GlobalAveragePool", &["images"], &["gap"]),
    );
    push_bytes(
        &mut graph,
        1,
        &encode_node("Reshape", &["gap", "shape_1x3"], &["rgb_mean"]),
    );
    push_bytes(
        &mut graph,
        1,
        &encode_node("Gemm", &["rgb_mean", "W", "B"], &["flat_out"]),
    );
    push_bytes(
        &mut graph,
        1,
        &encode_node("Reshape", &["flat_out", "shape_out"], &["output0"]),
    );

    push_string(&mut graph, 2, "picgrep_real_onnx_graph");

    // Initializers
    push_bytes(
        &mut graph,
        5,
        &encode_tensor_i64("shape_1x3", &[2], &[1, 3]),
    );
    push_bytes(
        &mut graph,
        5,
        &encode_tensor_f32("W", &[3, out_flat], weight_3_by_out),
    );
    push_bytes(
        &mut graph,
        5,
        &encode_tensor_f32("B", &[out_flat], bias_out),
    );
    push_bytes(
        &mut graph,
        5,
        &encode_tensor_i64("shape_out", &[out_dims.len() as i64], out_dims),
    );

    // Input & Output ValueInfo
    push_bytes(
        &mut graph,
        11,
        &encode_value_info("images", 1, &[1, 3, in_h, in_w]),
    );
    push_bytes(&mut graph, 12, &encode_value_info("output0", 1, out_dims));

    // Opset import (version 17)
    let mut opset = Vec::new();
    push_string(&mut opset, 1, "");
    push_int64(&mut opset, 2, 17);

    // ModelProto
    let mut model = Vec::new();
    push_int64(&mut model, 1, 8); // ir_version = 8
    push_bytes(&mut model, 7, &graph);
    push_bytes(&mut model, 8, &opset);
    model
}

/// Builds a REAL `.onnx` YOLO model `[1, 3, 640, 640] -> [1, 7, 2]` (classes: `cat`, `dog`, `sofa`).
/// - Candidate 0 (`cat` box at `[cx=260, cy=270, w=180, h=160]`): score = `0.95 * mean_R`
/// - Candidate 1 (`sofa` box at `[cx=320, cy=440, w=480, h=240]`): score = `0.95 * mean_R`
///   When image has high Red (sharp red scene), BOTH `cat` and `sofa` fire with `cat on sofa`!
///   When image has high Blue, `dog` fires at candidate 0 instead!
fn write_real_yolo_onnx(path: &Path) {
    // Output shape [1, 7, 2] -> 14 floats:
    // row 0 (cx): [260, 320]
    // row 1 (cy): [270, 440]
    // row 2 (w):  [180, 480]
    // row 3 (h):  [160, 240]
    // row 4 (cat):  [1.2*R - 0.5*B, 0.0]
    // row 5 (dog):  [1.2*B - 0.5*R, 0.0]
    // row 6 (sofa): [0.0, 1.2*R - 0.5*B]
    let mut w = vec![0.0_f32; 3 * 14];
    let mut b = vec![0.0_f32; 14];

    // Fixed box coordinates via bias
    b[0] = 260.0; // cx[0]
    b[1] = 320.0; // cx[1]
    b[2] = 270.0; // cy[0]
    b[3] = 440.0; // cy[1]
    b[4] = 180.0; // w[0]
    b[5] = 480.0; // w[1]
    b[6] = 160.0; // h[0]
    b[7] = 240.0; // h[1]

    // Channel weights (W is [3, 14], row-major: r=0, g=1, b=2)
    // cat at candidate 0 (index 8): +1.25 * R - 0.6 * B
    w[8] = 1.25;
    w[2 * 14 + 8] = -0.60;
    // dog at candidate 0 (index 10): +1.25 * B - 0.6 * R
    w[2 * 14 + 10] = 1.25;
    w[10] = -0.60;
    // sofa at candidate 1 (index 13): +1.25 * R - 0.6 * B
    w[13] = 1.25;
    w[2 * 14 + 13] = -0.60;

    let bytes = build_gap_gemm_reshape_onnx(640, 640, &[1, 7, 2], &w, &b);
    fs::write(path, bytes).unwrap();
}

/// Builds a REAL `.onnx` OCR CTC model `[1, 3, 48, 320] -> [1, 5, 72]`.
/// Alphabet in `onnx.rs`: `" 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ..."`
/// Indices (1-based since 0 = blank):
/// 'E' = 16, 'R' = 29, '5' = 7, '0' = 2
/// When green channel is high (`mean_G > 0.35`), emits `"ERR50"` via CTC steps `[E, R, blank, R, 5]` -> wait:
/// steps `[E, R, blank, R, 5]` decodes `"ERR5"`! Let's use 6 steps `[E, R, blank, R, 5, 0]` -> `"ERR50"`!
fn write_real_ocr_onnx(path: &Path) {
    let steps = 6usize;
    let vocab = 72usize;
    let out_flat = steps * vocab;
    let mut w = vec![0.0_f32; 3 * out_flat];
    let mut b = vec![0.0_f32; out_flat];

    // Step 0 -> 'E' (16), Step 1 -> 'R' (29), Step 2 -> blank (0), Step 3 -> 'R' (29), Step 4 -> '5' (7), Step 5 -> '0' (2)
    let targets = [16usize, 29, 0, 29, 7, 2];
    for (t, &tok) in targets.iter().enumerate() {
        let base = t * vocab;
        // Default blank token baseline = 0.45
        b[base] = 0.45;
        if tok != 0 {
            // Driven by mean_G channel (`G > 0.4` => score > 0.85, beating blank 0.45!)
            w[out_flat + base + tok] = 2.0;
        } else {
            b[base] = 0.95;
        }
    }

    let bytes = build_gap_gemm_reshape_onnx(48, 320, &[1, steps as i64, vocab as i64], &w, &b);
    fs::write(path, bytes).unwrap();
}

fn save_unique_bmp(template: &ImageBuffer<Rgb<u8>, Vec<u8>>, idx: u32, path: &Path) {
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

#[test]
fn real_onnx_runtime_e2e_naive_vs_short_circuit_vs_warm_cache_benchmark() {
    let rt_info = detect_runtime_info(None, ExecutionProviderPref::Cpu);
    if rt_info.dylib_path.is_none() {
        if std::env::var("PICGREP_REQUIRE_ORT").is_ok() {
            panic!(
                "expected an ONNX Runtime shared library to be found; searched: {:?}",
                rt_info.searched_paths
            );
        }
        eprintln!(
            "Skipping real_onnx_e2e test: no ONNX Runtime shared library found on host (set PICGREP_REQUIRE_ORT=1 to require)."
        );
        return;
    }

    let tmp = tempfile::tempdir().unwrap();
    let paths = PicgrepPaths::from_root(tmp.path().join("home"));
    paths.ensure_dirs().unwrap();

    // Generate REAL binary `.onnx` files and verify they execute through real `onnxruntime.dll`!
    let yolo_onnx = tmp.path().join("yolo_real.onnx");
    let ocr_onnx = tmp.path().join("ocr_real.onnx");
    write_real_yolo_onnx(&yolo_onnx);
    write_real_ocr_onnx(&ocr_onnx);

    let quality_manifest = Manifest {
        id: "core/quality".into(),
        version: "1.0.0".into(),
        license: "MIT".into(),
        commercial_use: Some(true),
        description: "quality".into(),
        role: Role::Classifier,
        cost: CostTier::VeryLow,
        runner: "builtin/quality".into(),
        default_conf: 0.5,
        cache_conf_floor: Some(0.15),
        est_ms: Some(0.5),
        input_size: None,
        classes: vec![],
        tags: vec!["blur".into(), "sharp".into(), "dark".into()],
        aliases: BTreeMap::new(),
        weights: vec![],
        assets: vec![],
        plugin: None,
        preprocess: Default::default(),
    };
    let yolo_manifest = Manifest {
        id: "yolo/coco".into(),
        version: "1.0.0".into(),
        license: "Apache-2.0".into(),
        commercial_use: Some(true),
        description: "Real ONNX YOLO".into(),
        role: Role::Detector,
        cost: CostTier::Medium,
        runner: "onnx-yolo".into(),
        default_conf: 0.35,
        cache_conf_floor: Some(0.15),
        est_ms: Some(12.0),
        input_size: Some([640, 640]),
        classes: vec!["cat".into(), "dog".into(), "sofa".into()],
        tags: vec![],
        aliases: BTreeMap::new(),
        weights: vec![WeightSource {
            name: "yolo_real.onnx".into(),
            url: yolo_onnx.display().to_string(),
            sha256: "0".repeat(64),
            size_bytes: None,
        }],
        assets: vec![],
        plugin: None,
        preprocess: Default::default(),
    };
    let ocr_manifest = Manifest {
        id: "ocr/rapid".into(),
        version: "1.0.0".into(),
        license: "Apache-2.0".into(),
        commercial_use: Some(true),
        description: "Real ONNX OCR".into(),
        role: Role::Ocr,
        cost: CostTier::Medium,
        runner: "onnx-ocr".into(),
        default_conf: 0.5,
        cache_conf_floor: Some(0.15),
        est_ms: Some(35.0),
        input_size: None,
        classes: vec![],
        tags: vec![],
        aliases: BTreeMap::new(),
        weights: vec![WeightSource {
            name: "ocr_real.onnx".into(),
            url: ocr_onnx.display().to_string(),
            sha256: "0".repeat(64),
            size_bytes: None,
        }],
        assets: vec![],
        plugin: None,
        preprocess: Default::default(),
    };

    // Build 300 real images:
    // - 180 blurry warm images (killed by `-blur` BEFORE real 640x640 ONNX YOLO & OCR!)
    // - 60 sharp blue images (YOLO detects `dog`, NOT `cat on sofa` -> killed BEFORE real ONNX OCR!)
    // - 30 sharp pure-red images (YOLO detects `cat on sofa`, low green -> OCR returns blank -> rejected at OCR!)
    // - 30 sharp red+green (yellowish) images (YOLO detects `cat on sofa`, high green -> OCR decodes `"ERR50"` -> MATCH!)
    let ds = tmp.path().join("dataset_300");
    fs::create_dir_all(&ds).unwrap();

    let blurry_warm = ImageBuffer::from_pixel(64, 64, Rgb([230u8, 180, 10]));
    let sharp_blue = ImageBuffer::from_fn(64, 64, |x, y| {
        if ((x / 4) + (y / 4)) % 2 == 0 {
            Rgb([15u8, 30, 240])
        } else {
            Rgb([10u8, 20, 180])
        }
    });
    let sharp_red_only = ImageBuffer::from_fn(64, 64, |x, y| {
        if ((x / 4) + (y / 4)) % 2 == 0 {
            Rgb([245u8, 20, 15])
        } else {
            Rgb([185u8, 10, 10])
        }
    });
    let sharp_match = ImageBuffer::from_fn(64, 64, |x, y| {
        if ((x / 4) + (y / 4)) % 2 == 0 {
            Rgb([245u8, 210, 15])
        } else {
            Rgb([185u8, 150, 10])
        }
    });

    for i in 0..180u32 {
        save_unique_bmp(&blurry_warm, i, &ds.join(format!("01_blur_{i:03}.bmp")));
    }
    for i in 0..60u32 {
        save_unique_bmp(
            &sharp_blue,
            180 + i,
            &ds.join(format!("02_blue_{i:03}.bmp")),
        );
    }
    for i in 0..30u32 {
        save_unique_bmp(
            &sharp_red_only,
            240 + i,
            &ds.join(format!("03_red_{i:03}.bmp")),
        );
    }
    for i in 0..30u32 {
        save_unique_bmp(
            &sharp_match,
            270 + i,
            &ds.join(format!("04_match_{i:03}.bmp")),
        );
    }

    let manifests = vec![
        quality_manifest,
        yolo_manifest.clone(),
        ocr_manifest.clone(),
    ];
    let mut runners: BTreeMap<String, Arc<dyn Runner>> = BTreeMap::new();
    runners.insert(
        "core/quality".into(),
        Arc::new(QualityRunner::new("core/quality")),
    );
    runners.insert(
        "yolo/coco".into(),
        Arc::new(
            OnnxYoloRunner::new(yolo_manifest, yolo_onnx, ExecutionProviderPref::Cpu, 1)
                .with_paths(paths.clone()),
        ),
    );
    runners.insert(
        "ocr/rapid".into(),
        Arc::new(
            OnnxOcrRunner::new(ocr_manifest, vec![ocr_onnx], ExecutionProviderPref::Cpu)
                .with_paths(paths.clone()),
        ),
    );

    // Warm up ONNX sessions once (so benchmark measures steady-state inference, not DLL load)
    let warm_cache = Arc::new(CacheStore::open_in_memory().unwrap());
    let warm_engine = SearchEngine::with_runners(manifests.clone(), runners.clone(), warm_cache);
    let _ = warm_engine
        .execute(
            r#"cat on sofa text:"ERR50""#,
            SearchInput::Paths(vec![ds.join("04_match_000.bmp")]),
            &SearchOptions {
                no_cache: true,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();

    // 1. NAIVE BASELINE (no `-blur` short-circuit, `--no-cache`): runs real ONNX YOLO on all 300 images!
    let naive_cache = Arc::new(CacheStore::open_in_memory().unwrap());
    let naive_engine = SearchEngine::with_runners(manifests.clone(), runners.clone(), naive_cache);
    let t_naive = Instant::now();
    let s_naive = naive_engine
        .execute(
            r#"cat on sofa text:"ERR50""#,
            SearchInput::Paths(vec![ds.clone()]),
            &SearchOptions {
                no_cache: true,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
    let naive_ms = t_naive.elapsed().as_millis();
    assert_eq!(s_naive.total_scanned, 300);

    // 2. FUNNEL SHORT-CIRCUIT COLD (real ONNX + `-blur` pre-filter + SQLite WAL write)
    let cache = Arc::new(CacheStore::open(&paths.cache_db()).unwrap());
    let engine = SearchEngine::with_runners(manifests, runners, Arc::clone(&cache));
    let query = r#"-blur cat on sofa text:"ERR50""#;

    let mut funnel_matches: Vec<MatchRecord> = Vec::new();
    let t_funnel = Instant::now();
    let s_funnel = engine
        .execute(
            query,
            SearchInput::Paths(vec![ds.clone()]),
            &SearchOptions::default(),
            |m| {
                funnel_matches.push(m.clone());
            },
        )
        .unwrap();
    let funnel_ms = t_funnel.elapsed().as_millis();

    assert_eq!(s_funnel.total_scanned, 300);
    assert_eq!(s_funnel.total_matched, 30);
    assert_eq!(s_funnel.short_circuited, 240); // 180 blurry + 60 blue (no cat on sofa)!
    assert!(funnel_matches
        .iter()
        .all(|m| m.path.to_string_lossy().contains("04_match_")));
    // Each matched image carries 2 real ONNX YOLO boxes (`cat`, `sofa`) + 1 real ONNX OCR box (`text:ERR50`)
    assert_eq!(funnel_matches[0].matched_boxes.len(), 3);

    // 3. ADAPTIVE RE-OPTIMIZATION CHECK + WARM CACHE (SQLite WAL)
    // Because `ocr_real.onnx` (320x48) genuinely executes faster in `onnxruntime.dll` than `yolo_real.onnx` (640x640),
    // the adaptive planner may dynamically flip Run 2 to `ocr -> yolo` (filling any newly-ordered stage once),
    // after which stabilized warm runs achieve 0 cache misses!
    let _ = engine
        .execute(
            query,
            SearchInput::Paths(vec![ds.clone()]),
            &SearchOptions::default(),
            |_| {},
        )
        .unwrap();

    let mut warm_matches = Vec::new();
    let t_warm = Instant::now();
    let s_warm = engine
        .execute(
            query,
            SearchInput::Paths(vec![ds]),
            &SearchOptions::default(),
            |m| {
                warm_matches.push(m.path.clone());
            },
        )
        .unwrap();
    let warm_ms = t_warm.elapsed().as_millis();

    assert_eq!(s_warm.total_matched, 30);
    assert_eq!(s_warm.cache_misses, 0);
    assert_eq!(
        funnel_matches
            .iter()
            .map(|m| m.path.clone())
            .collect::<Vec<_>>(),
        warm_matches
    );

    // 4. Generate Real Contact Sheet JPEG with both ONNX YOLO boxes (`cat`, `sofa`) & ONNX OCR box (`text:ERR50`)
    let sheet_path = tmp.path().join("real_onnx_contact_sheet.jpg");
    generate_contact_sheet(
        &funnel_matches[..12],
        &sheet_path,
        &ContactSheetOptions::default(),
    )
    .unwrap();
    let decoded_sheet = picgrep_runners::decode_image_file(&sheet_path).unwrap();
    assert!(decoded_sheet.width >= 320 * 4);

    // Also write a demo contact sheet artifact under `docs/assets/demo_contact_sheet.jpg` for README inspection.
    let demo_asset =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/assets/demo_contact_sheet.jpg");
    let _ = generate_contact_sheet(
        &funnel_matches[..8],
        &demo_asset,
        &ContactSheetOptions::default(),
    );

    let timings = cache.get_timings_for_provider("cpu").unwrap();
    eprintln!(
        "[REAL ONNX E2E — {} | 300 imgs (640x640 YOLO + 320x48 OCR)]\n  Naive (no -blur, --no-cache): {}ms\n  Funnel Short-Circuit (cold):  {}ms ({:.1}% faster, skipped 240/300 ONNX calls)\n  Warm Cache (SQLite WAL):      {}ms ({:.1}x faster than naive, 0 misses)\n  Measured ONNX EMA (cpu):      {:?}\n  Contact Sheet:                {}x{} JPEG",
        rt_info.dylib_path.unwrap().display(),
        naive_ms,
        funnel_ms,
        (1.0 - (funnel_ms as f64 / naive_ms.max(1) as f64)) * 100.0,
        warm_ms,
        (naive_ms.max(1) as f64) / (warm_ms.max(1) as f64),
        timings,
        decoded_sheet.width,
        decoded_sheet.height
    );
}
