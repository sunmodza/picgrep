//! Shared helpers of the runner tests: tiny hand-written ONNX models and a throwaway picgrep home.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use picgrep_core::{
    BoundingBox, CostTier, Detection, ExecutionProviderPref, Manifest, PicgrepConfig, PicgrepPaths,
    Role, WeightSource,
};
use picgrep_runners::{detect_runtime_info, DecodedImage};

/// ONNX Runtime is not installed everywhere. Same rule as the engine's real_onnx_e2e test: skip without
/// it, unless PICGREP_REQUIRE_ORT is set.
pub fn ort_available() -> bool {
    let info = detect_runtime_info(None, ExecutionProviderPref::Cpu);
    if info.dylib_path.is_some() {
        return true;
    }
    assert!(
        std::env::var("PICGREP_REQUIRE_ORT").is_err(),
        "expected an ONNX Runtime shared library; searched: {:?}",
        info.searched_paths
    );
    eprintln!("skipped: no ONNX Runtime shared library found");
    false
}

// ---- Minimal ONNX protobuf writer (IR 8, opset 17) ----

pub const FLOAT: i64 = 1;
pub const UINT8: i64 = 2;
pub const INT64: i64 = 7;
/// A dimension without a fixed size.
pub const DYN: i64 = -1;

fn varint(buf: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        buf.push((v as u8 & 0x7F) | 0x80);
        v >>= 7;
    }
    buf.push(v as u8);
}

fn bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
    varint(buf, u64::from(field << 3 | 2));
    varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn int(buf: &mut Vec<u8>, field: u32, v: i64) {
    varint(buf, u64::from(field << 3));
    varint(buf, v as u64);
}

fn value_info(name: &str, elem: i64, dims: &[i64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for (i, &d) in dims.iter().enumerate() {
        let mut dim = Vec::new();
        if d == DYN {
            bytes(&mut dim, 2, format!("{name}_{i}").as_bytes());
        } else {
            int(&mut dim, 1, d);
        }
        bytes(&mut shape, 1, &dim);
    }
    let mut tensor = Vec::new();
    int(&mut tensor, 1, elem);
    bytes(&mut tensor, 2, &shape);
    let mut ty = Vec::new();
    bytes(&mut ty, 1, &tensor);
    let mut vi = Vec::new();
    bytes(&mut vi, 1, name.as_bytes());
    bytes(&mut vi, 2, &ty);
    vi
}

#[derive(Default)]
pub struct Onnx {
    graph: Vec<u8>,
}

impl Onnx {
    pub fn new() -> Self {
        let mut graph = Vec::new();
        bytes(&mut graph, 2, b"picgrep_test");
        Self { graph }
    }

    pub fn input(mut self, name: &str, elem: i64, dims: &[i64]) -> Self {
        bytes(&mut self.graph, 11, &value_info(name, elem, dims));
        self
    }

    pub fn output(mut self, name: &str, elem: i64, dims: &[i64]) -> Self {
        bytes(&mut self.graph, 12, &value_info(name, elem, dims));
        self
    }

    pub fn node(mut self, op: &str, inputs: &[&str], output: &str) -> Self {
        let mut n = Vec::new();
        for i in inputs {
            bytes(&mut n, 1, i.as_bytes());
        }
        bytes(&mut n, 2, output.as_bytes());
        bytes(&mut n, 4, op.as_bytes());
        // The only attributes these tests need.
        let attr = match op {
            "Cast" => Some(("to", FLOAT)),
            "Concat" => Some(("axis", 1)),
            _ => None,
        };
        if let Some((name, v)) = attr {
            let mut a = Vec::new();
            bytes(&mut a, 1, name.as_bytes());
            int(&mut a, 3, v);
            int(&mut a, 20, 2); // type = INT
            bytes(&mut n, 5, &a);
        }
        bytes(&mut self.graph, 1, &n);
        self
    }

    fn init(mut self, name: &str, elem: i64, dims: &[i64], raw: &[u8]) -> Self {
        let mut t = Vec::new();
        for &d in dims {
            int(&mut t, 1, d);
        }
        int(&mut t, 2, elem);
        bytes(&mut t, 8, name.as_bytes());
        bytes(&mut t, 9, raw);
        bytes(&mut self.graph, 5, &t);
        self
    }

    pub fn floats(self, name: &str, dims: &[i64], values: &[f32]) -> Self {
        assert_eq!(dims.iter().product::<i64>() as usize, values.len());
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.init(name, FLOAT, dims, &raw)
    }

    pub fn ints(self, name: &str, dims: &[i64], values: &[i64]) -> Self {
        assert_eq!(dims.iter().product::<i64>() as usize, values.len());
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.init(name, INT64, dims, &raw)
    }

    /// An output that always has the given value.
    pub fn const_output(self, name: &str, dims: &[i64], values: &[f32]) -> Self {
        let c = format!("{name}_const");
        self.floats(&c, dims, values)
            .node("Identity", &[&c], name)
            .output(name, FLOAT, dims)
    }

    pub fn build(self) -> Vec<u8> {
        let mut opset = Vec::new();
        bytes(&mut opset, 1, b"");
        int(&mut opset, 2, 17);
        let mut model = Vec::new();
        int(&mut model, 1, 8);
        bytes(&mut model, 7, &self.graph);
        bytes(&mut model, 8, &opset);
        model
    }
}

// ---- Throwaway home, manifests and images ----

pub struct Home {
    _dir: tempfile::TempDir,
    pub paths: PicgrepPaths,
    pub config: PicgrepConfig,
    models: usize,
}

impl Home {
    pub fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let paths = PicgrepPaths::from_root(dir.path().join("home"));
        paths.ensure_dirs().unwrap();
        Self {
            _dir: dir,
            paths,
            config: PicgrepConfig {
                execution_provider: ExecutionProviderPref::Cpu,
                ..Default::default()
            },
            models: 0,
        }
    }

    /// Stores a model as an installed weight.
    pub fn weight(&mut self, name: &str, model: Onnx) -> WeightSource {
        self.models += 1;
        let sha256 = format!("{:064x}", self.models);
        let path: PathBuf = self.paths.weight_file(&sha256);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, model.build()).unwrap();
        WeightSource {
            name: name.into(),
            url: format!("https://example.invalid/{name}"),
            sha256,
            size_bytes: None,
        }
    }

    pub fn package_file(&self, manifest: &Manifest, name: &str, text: &str) {
        let dir = self.paths.package_dir(&manifest.id);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(name), text).unwrap();
    }
}

pub fn manifest(runner: &str, role: Role, size: [u32; 2], labels: &[&str]) -> Manifest {
    let labels: Vec<String> = labels.iter().map(|s| s.to_string()).collect();
    let (classes, tags) = if role == Role::Detector {
        (labels, vec![])
    } else {
        (vec![], labels)
    };
    Manifest {
        id: "test/pack".into(),
        version: "1.0.0".into(),
        license: "MIT".into(),
        commercial_use: Some(true),
        description: "test".into(),
        role,
        cost: CostTier::Medium,
        runner: runner.into(),
        default_conf: 0.3,
        cache_conf_floor: Some(0.15),
        est_ms: None,
        input_size: Some(size),
        classes,
        tags,
        aliases: BTreeMap::new(),
        weights: vec![],
        assets: vec![],
        plugin: None,
        preprocess: Default::default(),
    }
}

/// Left half red, right half blue.
pub fn red_blue_image(w: u32, h: u32) -> DecodedImage {
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for _ in 0..h {
        for x in 0..w {
            rgb.extend_from_slice(if x < w / 2 {
                &[255, 0, 0]
            } else {
                &[0, 0, 255]
            });
        }
    }
    DecodedImage {
        path: PathBuf::from("red_blue.png"),
        width: w,
        height: h,
        rgb,
    }
}

pub fn detection(x1: f32, x2: f32) -> Detection {
    Detection {
        label: "box".into(),
        bbox: BoundingBox::new(x1, 0.1, x2, 0.9),
        conf: 0.9,
        attrs: vec![],
    }
}
