//! `PICGREP_OFFLINE` belongs to the whole process, so each value is tested in a process of its own.

use std::net::TcpListener;
use std::process::Command;

use picgrep_core::{Manifest, PicgrepPaths, PreprocessSpec, Role};
use picgrep_registry::{fetch_hf_labels, CustomPackSpec, InstallOptions, PackageManager};

const PORT: &str = "PICGREP_TEST_PORT";

#[test]
fn offline_mode_makes_no_connection() {
    for (value, is_offline) in [("1", true), ("true", true), ("yes", true), ("0", false)] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "use_the_network"])
            .env("PICGREP_OFFLINE", value)
            .env(PORT, port.to_string())
            .output()
            .unwrap();
        assert!(output.status.success(), "{value}: {output:?}");
        assert_eq!(listener.accept().is_err(), is_offline, "{value}");
    }
}

#[test]
#[ignore = "started by offline_mode_makes_no_connection"]
fn use_the_network() {
    let Ok(port) = std::env::var(PORT) else {
        return;
    };
    let base = format!("http://127.0.0.1:{port}");
    if !picgrep_core::offline_mode() {
        // Nobody answers, so only connect.
        std::net::TcpStream::connect(base.trim_start_matches("http://")).unwrap();
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let pm = PackageManager::new(PicgrepPaths::from_root(tmp.path().join("home"))).unwrap();
    let opts = InstallOptions::default();
    let yaml = format!(
        "id: a/b\nversion: 1.0.0\nlicense: MIT\nrole: detector\ncost: low\nrunner: onnx-yolo\n\
         classes: [x]\nweights:\n  - {{ name: w.onnx, url: '{base}/w.onnx', sha256: {} }}\n",
        // SHA-256 of `w`.
        "50e721e49c013f00c62cf59f2163542a9d8df02464efeb615d31051b0fddc326"
    );
    let manifest = Manifest::from_yaml(&yaml).unwrap();
    let spec = CustomPackSpec {
        id: "my/pack".into(),
        from: format!("{base}/w.onnx"),
        role: Role::Detector,
        runner: None,
        classes: vec!["x".into()],
        tags: Vec::new(),
        sha256: None,
        license: None,
        description: None,
        default_conf: None,
        input_size: None,
        cost: None,
        preprocess: PreprocessSpec::default(),
        commercial_only: false,
    };
    let unlabelled = CustomPackSpec {
        from: "hf://owner/repo/w.onnx".into(),
        classes: Vec::new(),
        ..spec.clone()
    };
    for error in [
        pm.install_manifest(&manifest, &opts).map(|_| ()),
        pm.add_custom_pack(&spec).map(|_| ()),
        pm.add_custom_pack(&unlabelled).map(|_| ()),
        pm.add_registry("corp", &format!("{base}/r.git"))
            .map(|_| ()),
        fetch_hf_labels(&format!("{base}/config.json")).map(|_| ()),
    ] {
        let message = error.unwrap_err().to_string();
        assert!(message.contains("PICGREP_OFFLINE"), "{message}");
    }
    let error = pm.add_registry("corp", &format!("{base}/r.git"));
    let message = error.unwrap_err().to_string();
    assert!(message.contains(&format!("{base}/r.git")), "{message}");
    assert!(!message.contains("weight"), "{message}");

    // What needs no download still works.
    pm.install("core/quality", &opts).unwrap();
    pm.install(
        "yolo/coco",
        &InstallOptions {
            manifest_only: true,
            ..opts.clone()
        },
    )
    .unwrap();
    std::fs::write(pm.paths().weight_file(&manifest.weights[0].sha256), "w").unwrap();
    assert_eq!(
        pm.install_manifest(&manifest, &opts)
            .unwrap()
            .weights_reused_from_store,
        1
    );
}
