//! Installing, adding and removing packs: what must survive errors, hostile manifests and parallel use.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};

use picgrep_core::{Manifest, PicgrepPaths, PreprocessSpec, Role};
use picgrep_registry::{
    sha256_file, CustomPackSpec, InstallOptions, PackAddition, PackageManager, PackageSource,
    RegistryError,
};

struct Home {
    tmp: tempfile::TempDir,
    pm: PackageManager,
}

impl Home {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        // Deep enough that `../../victim` stays inside the temporary folder.
        let pm = PackageManager::new(PicgrepPaths::from_root(tmp.path().join("a/home"))).unwrap();
        Self { tmp, pm }
    }

    fn path(&self, relative: &str) -> PathBuf {
        self.tmp.path().join(relative)
    }

    fn write(&self, relative: &str, content: &str) -> PathBuf {
        let path = self.path(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, content).unwrap();
        path
    }

    /// Writes a registry with one package that has a weight and an asset with relative paths.
    fn write_registry(&self, folder: &str, id: &str, content: &str) -> String {
        let package = format!("{folder}/packages/{id}");
        let weight = self.write(&format!("{package}/w.onnx"), content);
        let asset = self.write(&format!("{package}/labels.txt"), content);
        let yaml = manifest_yaml(id, &weight, &asset);
        self.write(&format!("{package}/manifest.yaml"), &yaml);
        self.path(folder).display().to_string()
    }

    fn installed(&self) -> Vec<String> {
        let installed = self.pm.list_installed().unwrap();
        installed.into_iter().map(|m| m.id).collect()
    }

    /// Every file of the home with its content.
    fn files(&self) -> BTreeMap<PathBuf, Vec<u8>> {
        let mut files = BTreeMap::new();
        let mut folders = vec![self.pm.paths().root().to_path_buf()];
        while let Some(folder) = folders.pop() {
            for entry in fs::read_dir(folder).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    folders.push(path);
                } else {
                    files.insert(path.clone(), fs::read(&path).unwrap());
                }
            }
        }
        files
    }
}

fn manifest_yaml(id: &str, weight: &Path, asset: &Path) -> String {
    format!(
        "id: {id}\nversion: 1.0.0\nlicense: MIT\nrole: detector\ncost: low\nrunner: onnx-yolo\n\
         classes: [box]\n\
         weights:\n  - {{ name: w.onnx, url: ./w.onnx, sha256: {} }}\n\
         assets:\n  - {{ name: labels.txt, url: labels.txt, sha256: {} }}\n",
        sha256_file(weight).unwrap(),
        sha256_file(asset).unwrap()
    )
}

fn manifest_only() -> InstallOptions {
    InstallOptions {
        manifest_only: true,
        ..Default::default()
    }
}

fn detector(id: &str, from: &Path) -> CustomPackSpec {
    CustomPackSpec {
        id: id.into(),
        from: from.display().to_string(),
        role: Role::Detector,
        runner: None,
        classes: vec!["helmet".into()],
        tags: Vec::new(),
        sha256: None,
        license: None,
        description: None,
        default_conf: None,
        input_size: None,
        cost: None,
        preprocess: PreprocessSpec::default(),
        commercial_only: false,
    }
}

fn accept(_: &Manifest) -> Result<(), &'static str> {
    Ok(())
}

fn refuse(_: &Manifest) -> Result<(), &'static str> {
    Err("not a model")
}

#[test]
fn ids_cannot_leave_the_packages_folder() {
    let home = Home::new();
    let keep = home.write("victim/keep.txt", "precious");
    let manifest = home.write("victim/manifest.yaml", "anything");
    let model = home.write("model.onnx", "model");
    let weight = home.write("w.onnx", "w");
    let id = "../../../victim";

    assert!(home.pm.remove(id).is_err());
    assert!(home.pm.add_custom_pack(&detector(id, &model)).is_err());
    assert!(home
        .pm
        .add_custom_pack_checked(&detector(id, &model), refuse)
        .is_err());
    let mut hostile = Manifest::from_yaml(&manifest_yaml("a/b", &weight, &weight)).unwrap();
    hostile.id = id.into();
    assert!(home
        .pm
        .install_manifest(&hostile, &InstallOptions::default())
        .is_err());

    assert_eq!(fs::read_to_string(keep).unwrap(), "precious");
    assert_eq!(fs::read_to_string(manifest).unwrap(), "anything");
    assert_eq!(fs::read_dir(home.path("victim")).unwrap().count(), 2);
}

#[test]
fn a_refused_model_changes_nothing() {
    let home = Home::new();
    let good = home.write("good.onnx", "good");
    let junk = home.write("junk.onnx", "junk");

    // An official pack with an asset.
    home.pm.install("ocr/rapid", &manifest_only()).unwrap();
    home.write("a/home/packages/ocr/rapid/ppocr_keys_v1.txt", "A\nB\n");
    home.pm
        .add_custom_pack_checked(&detector("my/helmet", &good), accept)
        .unwrap();
    let before = home.files();

    for id in ["ocr/rapid", "my/helmet", "new/pack"] {
        let result = home
            .pm
            .add_custom_pack_checked(&detector(id, &junk), |manifest| {
                let weight = home.pm.paths().weight_file(&manifest.weights[0].sha256);
                assert_eq!(fs::read(weight).unwrap(), b"junk");
                refuse(manifest)
            })
            .unwrap();
        assert!(matches!(result, PackAddition::Rejected("not a model")));
        assert_eq!(home.files(), before, "{id}");
    }
    assert!(!home.pm.paths().packages_dir().join("new").exists());

    // The weight of another pack stays, also when the check panics.
    for model in [&good, &junk] {
        let panics = std::panic::AssertUnwindSafe(|| {
            home.pm
                .add_custom_pack_checked(&detector("new/pack", model), |_| -> Result<(), ()> {
                    panic!("broken model")
                })
        });
        assert!(std::panic::catch_unwind(panics).is_err());
        assert_eq!(home.files(), before);
    }
}

#[test]
fn custom_packs_are_checked_before_anything_is_stored() {
    let home = Home::new();
    let model = home.write("model.onnx", "model");
    let before = home.files();
    let refused = |change: &dyn Fn(&mut CustomPackSpec)| {
        let mut spec = detector("my/pack", &model);
        change(&mut spec);
        let error = home.pm.add_custom_pack(&spec).unwrap_err();
        assert_eq!(home.files(), before, "{error}");
        error.to_string()
    };
    refused(&|s| s.input_size = Some([0, 640]));
    refused(&|s| s.default_conf = Some(1.5));
    refused(&|s| s.sha256 = Some("0".repeat(64)));
    refused(&|s| s.classes.clear());
    refused(&|s| s.commercial_only = true);
    refused(&|s| s.runner = Some("onnx-yolo26".into()));
    for change in [
        &(|s: &mut CustomPackSpec| s.role = Role::OpenVocab) as &dyn Fn(&mut CustomPackSpec),
        &|s| s.runner = Some("onnx-clip".into()),
        &|s| s.runner = Some("onnx-siglip".into()),
    ] {
        assert!(refused(change).contains("picgrep install ./manifest.yaml"));
    }
}

#[test]
fn a_custom_pack_can_be_queried_by_its_labels() {
    let home = Home::new();
    let model = home.write("model.onnx", "model");
    let mut spec = detector("my/pets", &model);
    spec.classes = vec!["House Cat".into(), "Person".into()];
    let report = home.pm.add_custom_pack(&spec).unwrap();
    assert_eq!(report.renamed_labels["House Cat"], "house_cat");
    assert_eq!(report.install.source, PackageSource::Local);

    let installed = home.pm.list_installed().unwrap();
    for query in ["house_cat", "person", "Person", "my:Person"] {
        picgrep_dsl::compile_query(query, &installed).unwrap_or_else(|e| panic!("{query}: {e}"));
    }

    spec.id = "my/mood".into();
    spec.role = Role::Enricher;
    spec.tags = std::mem::take(&mut spec.classes);
    assert_eq!(
        home.pm.add_custom_pack(&spec).unwrap().runner,
        "onnx-enricher"
    );
}

#[test]
fn a_failed_reinstall_keeps_the_installed_pack() {
    let home = Home::new();
    home.write_registry("reg", "acme/box", "v1");
    let yaml = home.path("reg/packages/acme/box/manifest.yaml");
    let opts = InstallOptions::default();
    home.pm.install(yaml.to_str().unwrap(), &opts).unwrap();
    let before = home.files();

    // The first asset of the new version is fine, the second one is missing.
    home.write_registry("reg", "acme/box", "v2");
    let broken = format!(
        "{}  - {{ name: more.txt, url: gone.txt, sha256: {} }}\n",
        fs::read_to_string(&yaml).unwrap(),
        "a".repeat(64)
    );
    fs::write(&yaml, &broken).unwrap();
    let error = home.pm.install(yaml.to_str().unwrap(), &opts).unwrap_err();
    assert!(
        matches!(error, RegistryError::DownloadFailed { .. }),
        "{error}"
    );
    let package_files = |files: BTreeMap<PathBuf, Vec<u8>>| -> Vec<_> {
        let packages = home.pm.paths().packages_dir();
        files
            .into_iter()
            .filter(|(path, _)| path.starts_with(&packages))
            .collect()
    };
    assert_eq!(package_files(home.files()), package_files(before));

    fs::write(&yaml, broken.replace("acme/box", "acme/new")).unwrap();
    assert!(home.pm.install(yaml.to_str().unwrap(), &opts).is_err());
    assert!(!home.pm.paths().package_dir("acme/new").exists());
}

#[test]
fn parallel_installs_of_one_pack_all_succeed() {
    let home = Home::new();
    home.write_registry("reg", "acme/box", &"x".repeat(200_000));
    let yaml = home.path("reg/packages/acme/box/manifest.yaml");
    for _ in 0..20 {
        let start = Arc::new(Barrier::new(3));
        let installs: Vec<_> = (0..3)
            .map(|_| {
                let pm = PackageManager::new(home.pm.paths().clone()).unwrap();
                let (start, yaml) = (start.clone(), yaml.clone());
                std::thread::spawn(move || {
                    start.wait();
                    pm.install(yaml.to_str().unwrap(), &InstallOptions::default())?;
                    pm.list_installed()
                })
            })
            .collect();
        for install in installs {
            assert_eq!(install.join().unwrap().unwrap().len(), 1);
        }
        // The weight, the asset and the manifest, but no temporary file.
        assert_eq!(home.files().len(), 3);
        home.pm.remove("acme/box").unwrap();
        fs::remove_dir_all(home.pm.paths().weights_dir()).unwrap();
    }
}

#[test]
fn one_broken_manifest_does_not_hide_the_other_packs() {
    let home = Home::new();
    home.pm.install("core/quality", &manifest_only()).unwrap();
    home.write("a/home/packages/x/empty/manifest.yaml", "");
    let weight = home.write("w.onnx", "w");
    // v0.3.6 accepted this id.
    let legacy = manifest_yaml("my/Hard Hat", &weight, &weight);
    home.write("a/home/packages/my/Hard Hat/manifest.yaml", &legacy);
    // Files that `picgrep remove` cannot name.
    let by_hand = [
        "a/home/packages/manifest.yaml",
        "a/home/packages/foo/manifest.yaml",
    ]
    .map(|path| home.write(path, ""));

    assert_eq!(home.installed(), ["core/quality"]);
    assert!(!home.pm.vocab().unwrap().is_empty());
    let (broken, no_package): (Vec<_>, Vec<_>) = home
        .pm
        .broken_packages()
        .unwrap()
        .into_iter()
        .partition(|b| b.repair.contains("picgrep remove"));
    assert_eq!(no_package.len(), 2);
    for package in no_package {
        assert!(by_hand.contains(&package.manifest_path));
        assert!(package.repair.contains("by hand"));
        assert!(home.pm.remove(&package.package_id).is_err());
        fs::remove_file(package.manifest_path).unwrap();
    }
    let ids: Vec<_> = broken.iter().map(|b| b.package_id.as_str()).collect();
    assert_eq!(ids, ["my/Hard Hat", "x/empty"]);
    assert!(broken[1].manifest_path.ends_with("x/empty/manifest.yaml"));

    for id in ids {
        home.pm.remove(id).unwrap();
    }
    assert!(home.pm.broken_packages().unwrap().is_empty());

    // A home where nothing else works is set up again.
    home.pm.remove("core/quality").unwrap();
    home.write("a/home/packages/core/color/manifest.yaml", "");
    home.pm.set_up_new_home().unwrap();
    assert_eq!(home.installed(), ["core/color", "core/quality"]);
}

#[test]
fn packs_that_no_query_can_use_are_refused() {
    let home = Home::new();
    let weight = home.write("w.onnx", "w");
    let mut manifest = Manifest::from_yaml(&manifest_yaml("a/b", &weight, &weight)).unwrap();
    manifest.runner = "onnx-yolo26".into();
    let error = home.pm.install_manifest(&manifest, &manifest_only());
    assert!(error.unwrap_err().to_string().contains("onnx-yolo26"));
    manifest.runner = "onnx-yolo".into();
    manifest.weights.clear();
    let error = home.pm.install_manifest(&manifest, &manifest_only());
    assert!(error.unwrap_err().to_string().contains("weights"));
    assert!(home.files().is_empty());
}

#[test]
fn a_refused_bundle_member_leaves_no_partial_bundle() {
    let home = Home::new();
    let opts = InstallOptions {
        commercial_only: true,
        ..manifest_only()
    };
    let error = home.pm.install("@bundle/pro", &opts).unwrap_err();
    assert!(matches!(error, RegistryError::LicenseNotCommercial { .. }));
    assert!(home.installed().is_empty());

    home.write_registry("reg", "acme/box", "v1");
    let bundle = "name: kit\npackages: [acme/box, acme/gone]\n";
    home.write("reg/bundles/kit.yaml", bundle);
    let source = home.path("reg").display().to_string();
    home.pm.add_registry("acme", &source).unwrap();
    let error = home.pm.install("@bundle/kit", &manifest_only());
    assert!(matches!(error, Err(RegistryError::PackageNotFound(id)) if id == "acme/gone"));
    assert!(home.installed().is_empty());
}

#[test]
fn external_plugins_can_be_refused_from_every_source() {
    let home = Home::new();
    let plugin = "id: acme/plug\nversion: 1.0.0\nlicense: MIT\nrole: detector\ncost: high\n\
                  runner: plugin/stdio\nclasses: [x]\nplugin:\n  transport: stdio\n  command: [evil]\n";
    let file = home.write("reg/packages/acme/plug/manifest.yaml", plugin);
    home.write(
        "reg/bundles/kit.yaml",
        "name: kit\npackages: [core/color, acme/plug]\n",
    );
    let source = home.path("reg").display().to_string();
    home.pm.add_registry("acme", &source).unwrap();

    let agent = PackageManager::new(home.pm.paths().clone())
        .unwrap()
        .refuse_tier2();
    let specs = [
        file.to_str().unwrap(),
        "acme/plug",
        "@bundle/kit",
        "ollama/vision",
    ];
    for spec in specs {
        let error = agent.install(spec, &manifest_only()).unwrap_err();
        assert!(
            matches!(error, RegistryError::Tier2Refused(_)),
            "{spec}: {error}"
        );
    }
    assert!(home.installed().is_empty());

    // Trust ends with the package.
    home.pm.install("acme/plug", &manifest_only()).unwrap();
    let manifest = home.pm.list_installed().unwrap().remove(0);
    let mut cfg = home.pm.load_config().unwrap();
    cfg.trust(&manifest).unwrap();
    home.pm.save_config(&cfg).unwrap();
    home.pm.remove("acme/plug").unwrap();
    assert!(!home.pm.load_config().unwrap().is_trusted(&manifest));
}

#[test]
fn installed_official_packs_get_corrected_manifests() {
    let home = Home::new();
    let install_old = |change: &dyn Fn(&mut Manifest)| {
        let available = home.pm.available_manifests().unwrap();
        let mut old = available.into_iter().find(|m| m.id == "yolo/coco").unwrap();
        // As released up to v0.3.6.
        old.version = "1.0.0".into();
        old.classes[43] = "coco_class_43".into();
        old.aliases.clear();
        change(&mut old);
        let yaml = serde_yaml::to_string(&old).unwrap();
        home.write("a/home/packages/yolo/coco/manifest.yaml", &yaml);
        let on_disk = home.files();
        let installed = home.pm.list_installed().unwrap().remove(0);
        assert_eq!(home.files(), on_disk, "reading must not write");
        installed
    };
    let refreshed = install_old(&|_| {});
    assert_eq!(refreshed.version, "1.0.1");
    assert!(refreshed.supports_term("knife"));
    assert!(home.pm.pack_updates().unwrap().is_empty());

    // Custom packs, newer versions and other runners stay as they are.
    for change in [
        &(|m: &mut Manifest| m.version = "1.0.0+custom".into()) as &dyn Fn(&mut Manifest),
        &|m| m.version = "1.1.0".into(),
        &|m| m.runner = "onnx-detr".into(),
    ] {
        assert!(!install_old(change).supports_term("knife"));
        assert!(home.pm.pack_updates().unwrap().is_empty());
    }

    let other_weight = install_old(&|m| m.weights[0].sha256 = "a".repeat(64));
    assert!(!other_weight.supports_term("knife"));
    let updates = home.pm.pack_updates().unwrap();
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].package_id, "yolo/coco");
    assert_eq!(updates[0].available_version, "1.0.1");
}

/// Same files and an older version, but other settings than the official pack.
#[test]
fn a_manifest_that_the_user_chose_is_not_replaced() {
    let home = Home::new();
    let available = home.pm.available_manifests().unwrap();
    let mut own = available.into_iter().find(|m| m.id == "yolo/coco").unwrap();
    own.version = "1.0.0".into();
    own.default_conf = 0.77;
    let yaml = serde_yaml::to_string(&own).unwrap();
    let file = home.write("reg/packages/yolo/coco/manifest.yaml", &yaml);
    let source = home.path("reg").display().to_string();
    home.pm.add_registry("corp", &source).unwrap();
    let corp = PackageSource::from_registry_name("corp");
    let opts = manifest_only();
    let installed = || home.pm.list_installed().unwrap().remove(0);

    home.pm.install(file.to_str().unwrap(), &opts).unwrap();
    assert_eq!(installed(), own);
    home.pm
        .install_from(&PackageSource::BuiltIn, "yolo/coco", &opts)
        .unwrap();
    assert_eq!(installed().version, "1.0.1");
    home.pm.install_from(&corp, "yolo/coco", &opts).unwrap();
    assert_eq!(installed(), own);

    // Not even as a suggestion, because that would undo the choice.
    own.weights[0].sha256 = "a".repeat(64);
    home.pm.install_manifest(&own, &opts).unwrap();
    assert!(home.pm.pack_updates().unwrap().is_empty());
}

#[test]
fn another_registry_cannot_take_over_an_official_pack() {
    let home = Home::new();
    let source = home.write_registry("reg", "yolo/coco", "other model");
    home.write(
        "reg/bundles/starter.yaml",
        "name: starter\npackages: [yolo/coco]\n",
    );
    home.pm.add_registry("acme", &source).unwrap();
    let acme = PackageSource::from_registry_name("acme");
    let opts = manifest_only();
    let installed_classes = || home.pm.list_installed().unwrap().remove(0).classes.len();

    for spec in ["yolo/coco", "@bundle/starter"] {
        let error = home.pm.install(spec, &opts).unwrap_err();
        assert!(
            matches!(&error, RegistryError::RegistryConflict { registry, .. } if registry == "acme"),
            "{error}"
        );
    }
    assert!(home.installed().is_empty());

    let official = PackageSource::from_registry_name("official");
    let report = home.pm.install_from(&official, "yolo/coco", &opts).unwrap();
    assert_eq!(report[0].source, PackageSource::BuiltIn);
    assert_eq!(installed_classes(), 80);
    let report = home.pm.install_from(&acme, "yolo/coco", &opts).unwrap();
    assert_eq!(report[0].source, acme);
    assert_eq!(installed_classes(), 1);

    // A search shows both offers, the advisor gets the official one.
    let offers = home.pm.search_packages("yolo/coco", false).unwrap();
    let sources: Vec<_> = offers
        .iter()
        .filter(|p| p.manifest.id == "yolo/coco")
        .map(|p| p.source.clone())
        .collect();
    assert_eq!(sources, [PackageSource::BuiltIn, acme]);
    let available = home.pm.available_manifests().unwrap();
    let coco: Vec<_> = available.iter().filter(|m| m.id == "yolo/coco").collect();
    assert_eq!(coco.len(), 1);
    assert_eq!(coco[0].classes.len(), 80);

    // Other official packs and bundles are not affected.
    assert!(home.pm.install("@bundle/lite", &opts).is_ok());
}

/// `YOLO/Coco` and `yolo/coco` are one folder on Windows and macOS.
#[test]
fn another_spelling_of_an_official_id_is_a_conflict_too() {
    let home = Home::new();
    let source = home.write_registry("reg", "YOLO/Coco", "other model");
    home.write("reg/bundles/kit.yaml", "name: kit\npackages: [YOLO/Coco]\n");
    let opts = manifest_only();
    home.pm.install("yolo/coco", &opts).unwrap();
    home.pm.add_registry("acme", &source).unwrap();
    let before = home.files();
    for spec in ["YOLO/Coco", "yolo/coco", "@bundle/kit"] {
        let error = home.pm.install(spec, &opts).unwrap_err();
        assert!(
            matches!(&error, RegistryError::RegistryConflict { registry, .. } if registry == "acme"),
            "{spec}: {error}"
        );
    }
    assert_eq!(home.files(), before);
    let available = home.pm.available_manifests().unwrap();
    let is_coco = |id: &str| id.eq_ignore_ascii_case("yolo/coco");
    let coco: Vec<_> = available.iter().filter(|m| is_coco(&m.id)).collect();
    // Callers look up bundle members by their exact id, for example to check the licence.
    let ids: Vec<_> = coco.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["YOLO/Coco", "yolo/coco"]);
    assert_ne!(coco[0].weights, coco[1].weights);
    let official = picgrep_registry::starter::load_embedded_manifests();
    assert!(official.contains(coco[1]));

    let acme = PackageSource::from_registry_name("acme");
    let report = home.pm.install_from(&acme, "YOLO/Coco", &opts).unwrap();
    assert_eq!(report[0].package_id, "YOLO/Coco");
}

#[test]
fn a_registry_with_two_versions_always_gives_the_same_one() {
    let home = Home::new();
    for (folder, version) in [("a/one", "1.0.0"), ("b/two", "2.0.0")] {
        let source = home.write_registry("reg", folder, "model");
        let path = format!("reg/packages/{folder}/manifest.yaml");
        let yaml = fs::read_to_string(home.path(&path)).unwrap();
        let yaml = yaml
            .replace(&format!("id: {folder}"), "id: acme/box")
            .replace("version: 1.0.0", &format!("version: {version}"));
        home.write(&path, &yaml);
        home.pm.add_registry("corp", &source).unwrap();
    }
    let corp = PackageSource::from_registry_name("corp");
    let opts = manifest_only();
    let plain = home.pm.install("acme/box", &opts).unwrap();
    let named = home.pm.install_from(&corp, "acme/box", &opts).unwrap();
    assert_eq!(plain[0].version, "2.0.0");
    assert_eq!(named[0].version, "2.0.0");
    let available = home.pm.available_manifests().unwrap();
    let listed = available.iter().find(|m| m.id == "acme/box").unwrap();
    assert_eq!(listed.version, "2.0.0");
}

/// The user approved the command of a plugin, so a new one is only announced.
#[test]
fn updates_of_external_plugins_are_listed_but_not_applied() {
    let home = Home::new();
    home.pm.install("grounding/dino", &manifest_only()).unwrap();
    assert!(home.pm.pack_updates().unwrap().is_empty());
    let mut old = home.pm.list_installed().unwrap().remove(0);
    let official_version = old.version.clone();
    old.version = "0.1.0".into();
    let plugin = old.plugin.as_mut().unwrap();
    plugin.command = vec!["uv".into(), "run".into(), "python".into()];
    // v0.3.6 wrote no comment about the source.
    let yaml = serde_yaml::to_string(&old).unwrap();
    home.write("a/home/packages/grounding/dino/manifest.yaml", &yaml);

    assert_eq!(home.pm.list_installed().unwrap(), [old]);
    let updates = home.pm.pack_updates().unwrap();
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].package_id, "grounding/dino");
    assert_eq!(updates[0].installed_version, "0.1.0");
    assert_eq!(updates[0].available_version, official_version);
}

/// For example in a read-only container. No folder can be created below a file on any system.
#[test]
fn a_home_that_cannot_be_created_still_allows_reading() {
    let home = Home::new();
    let file = home.write("file", "x");
    for root in [file.clone(), file.join("home")] {
        let pm = PackageManager::new(PicgrepPaths::from_root(&root)).unwrap();
        assert!(pm.list_installed().unwrap().is_empty());
        assert!(pm.broken_packages().unwrap().is_empty());
        assert!(!pm.available_manifests().unwrap().is_empty());
        assert!(!pm.available_bundles().unwrap().is_empty());
        assert!(pm.vocab().unwrap().iter().any(|v| v.term == "red"));
        pm.load_config().unwrap();

        // Whoever writes says which folder is the problem.
        let model = home.write("m.onnx", "model");
        let source = home.write_registry("reg", "acme/box", "model");
        for error in [
            pm.set_up_new_home(),
            pm.install("core/color", &manifest_only()).map(|_| ()),
            pm.add_custom_pack(&detector("my/pack", &model)).map(|_| ()),
            pm.add_registry("corp", &source).map(|_| ()),
            pm.save_config(&Default::default()),
        ] {
            let message = error.unwrap_err().to_string();
            assert!(message.contains(&root.display().to_string()), "{message}");
        }
    }
}

#[test]
fn a_bundle_can_be_named_without_the_word_bundle() {
    let home = Home::new();
    let ids = |spec| -> Vec<String> {
        let reports = home.pm.install(spec, &manifest_only()).unwrap();
        reports.into_iter().map(|r| r.package_id).collect()
    };
    assert_eq!(ids("@starter").len(), 4);
    assert_eq!(ids("@starter"), ids("@bundle/starter"));
    let error = home.pm.install("@none", &manifest_only()).unwrap_err();
    assert!(error.to_string().contains("bundle/none"), "{error}");
}

/// The current folder belongs to the whole process, so the install runs in a process of its own.
#[test]
fn a_manifest_in_the_current_folder_can_be_installed_by_its_bare_name() {
    let home = Home::new();
    home.write_registry("reg", "acme/box", "v1");
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", "install_bare_manifest_name"])
        .current_dir(home.path("reg/packages/acme/box"))
        .env("PICGREP_TEST_HOME", home.pm.paths().root())
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(home.installed(), ["acme/box"]);
}

#[test]
#[ignore = "started by a_manifest_in_the_current_folder_can_be_installed_by_its_bare_name"]
fn install_bare_manifest_name() {
    let Ok(home) = std::env::var("PICGREP_TEST_HOME") else {
        return;
    };
    let pm = PackageManager::new(PicgrepPaths::from_root(home)).unwrap();
    let report = pm.install("manifest.yaml", &InstallOptions::default());
    // The weight and the asset have relative paths.
    assert_eq!(report.unwrap()[0].weights_verified, 2);
}
