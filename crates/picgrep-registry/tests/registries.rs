//! `picgrep registry add`: an earlier copy and the configuration must survive every error.

use std::fs;
use std::path::{Path, PathBuf};

use picgrep_core::PicgrepPaths;
use picgrep_registry::{sha256_file, InstallOptions, PackageManager, RegistryError};

fn home() -> (tempfile::TempDir, PackageManager) {
    let tmp = tempfile::tempdir().unwrap();
    let pm = PackageManager::new(PicgrepPaths::from_root(tmp.path().join("home"))).unwrap();
    (tmp, pm)
}

fn write(path: PathBuf, content: &str) -> PathBuf {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, content).unwrap();
    path
}

/// A registry with the layout of the picgrep repository and with relative file paths.
fn write_source(root: &Path, id: &str) -> String {
    let package = root.join("registry/packages").join(id);
    let weight = write(package.join("w.onnx"), "weight");
    let yaml = format!(
        "id: {id}\nversion: 1.0.0\nlicense: MIT\nrole: detector\ncost: low\nrunner: onnx-yolo\n\
         classes: [box]\n\
         weights:\n  - {{ name: w.onnx, url: ./w.onnx, sha256: {sha} }}\n\
         assets:\n  - {{ name: w.txt, url: w.onnx, sha256: {sha} }}\n",
        sha = sha256_file(&weight).unwrap()
    );
    write(package.join("manifest.yaml"), &yaml);
    write(
        root.join("registry/bundles/kit.yaml"),
        &format!("name: kit\npackages: [{id}]\n"),
    );
    root.display().to_string()
}

fn manifest_ids(pm: &PackageManager) -> Vec<String> {
    let all = pm.available_manifests().unwrap();
    all.into_iter()
        .map(|m| m.id)
        .filter(|id| id.starts_with("acme/"))
        .collect()
}

#[test]
fn a_failed_add_changes_nothing() {
    let (tmp, pm) = home();
    pm.install("core/quality", &InstallOptions::default())
        .unwrap();
    let source = write_source(&tmp.path().join("src"), "acme/box");
    assert_eq!(pm.add_registry("corp", &source).unwrap(), 1);
    let config = || fs::read_to_string(pm.paths().config_file()).unwrap();
    let before = config();

    let broken = tmp.path().join("broken");
    write(broken.join("packages/a/b/manifest.yaml"), "id: [");
    let missing = tmp.path().join("missing").display().to_string();
    for bad_source in [
        missing.as_str(),
        "ftp://example.com/x",
        "http://127.0.0.1:9/x.git",
        broken.to_str().unwrap(),
    ] {
        assert!(pm.add_registry("corp", bad_source).is_err(), "{bad_source}");
        if !bad_source.starts_with("http") {
            assert!(pm.add_registry("new", bad_source).is_err(), "{bad_source}");
        }
    }
    for bad_name in [
        "..", ".", "...", "", " ", "a:b", "a/b", "official", "OFFICIAL",
    ] {
        assert!(pm.add_registry(bad_name, &source).is_err(), "{bad_name}");
    }

    assert_eq!(config(), before);
    assert_eq!(manifest_ids(&pm), ["acme/box"]);
    assert_eq!(pm.list_installed().unwrap().len(), 1);
    let registries: Vec<_> = fs::read_dir(pm.paths().registry_dir())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(registries, ["corp"]);
}

#[test]
fn adding_again_replaces_the_copy_and_skips_invalid_manifests() {
    let (tmp, pm) = home();
    let old = write_source(&tmp.path().join("old"), "acme/old");
    pm.add_registry("corp", &old).unwrap();
    let root = tmp.path().join("new");
    let new = write_source(&root, "acme/new");
    write(root.join("packages/acme/bad/manifest.yaml"), "id: nonsense");
    assert_eq!(pm.add_registry("corp", &new).unwrap(), 1);
    assert_eq!(manifest_ids(&pm), ["acme/new"]);
    let cfg = pm.load_config().unwrap();
    assert_eq!(
        cfg.registries.iter().filter(|r| r.name == "corp").count(),
        1
    );

    // A registry may consist of bundles only, or be empty.
    let bundles = tmp.path().join("only-bundles");
    write(
        bundles.join("bundles/mini.yaml"),
        "name: mini\npackages: [core/color]\n",
    );
    assert_eq!(
        pm.add_registry("mini", bundles.to_str().unwrap()).unwrap(),
        0
    );
    assert!(pm
        .install("@bundle/mini", &InstallOptions::default())
        .is_ok());
}

#[test]
fn relative_files_and_deep_bundles_work_from_any_folder() {
    let (tmp, pm) = home();
    let source = write_source(&tmp.path().join("src"), "acme/box");
    for source in [source.clone(), format!("file://{source}")] {
        pm.add_registry("corp", &source).unwrap();
        let reports = pm
            .install("@bundle/kit", &InstallOptions::default())
            .unwrap();
        assert_eq!(reports[0].package_id, "acme/box");
        assert_eq!(reports[0].weights_verified, 2);
    }
}

/// Releases up to v0.3.6 stored the token that was part of the URL.
#[test]
fn stored_credentials_are_not_shown() {
    let (_tmp, pm) = home();
    write(
        pm.paths().config_file(),
        "[[registries]]\nname = \"corp\"\nurl = \"https://me:SECRET@example.com/r.git\"\n",
    );
    let cfg = pm.load_config().unwrap();
    assert_eq!(cfg.registries[0].url, "https://example.com/r.git");

    let error = pm.add_registry("x", "https://me:SECRET@127.0.0.1:9/a.git");
    let message = error.unwrap_err().to_string();
    assert!(!message.contains("SECRET"), "{message}");
}

#[test]
fn a_downloaded_registry_cannot_name_files_outside_of_it() {
    let (tmp, pm) = home();
    let source = write_source(&tmp.path().join("src"), "acme/box");
    pm.add_registry("corp", &source).unwrap();
    let opts = InstallOptions::default();
    pm.install("acme/box", &opts).unwrap();
    pm.remove("acme/box").unwrap();

    // The same manifest, but as if the registry had been cloned.
    let mut cfg = pm.load_config().unwrap();
    for registry in &mut cfg.registries {
        registry.url = "https://example.com/corp.git".into();
    }
    pm.save_config(&cfg).unwrap();
    for result in [
        pm.install("acme/box", &opts).map(|_| ()),
        pm.install_single("acme/box", &opts).map(|_| ()),
    ] {
        assert!(matches!(result, Err(RegistryError::Registry(_))));
    }
    assert!(pm.list_installed().unwrap().is_empty());
}
