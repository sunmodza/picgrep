//! `picgrep doctor`: ONNX Runtime, execution providers, configuration and the files of every installed pack.

use std::collections::BTreeSet;
use std::io::ErrorKind;

use picgrep_core::{ExecutionProviderPref, Manifest, PicgrepConfig, PicgrepPaths};
use picgrep_engine::ExitCode;
use picgrep_mcp::advice::ignored_preferences;
use picgrep_registry::{sha256_file, PackageManager};
use picgrep_runners::SUPPORTED_ONNX_RUNNERS;

use crate::output::{errln, one_line, outln};

/// Ends with exit code 2 if something is damaged. Missing files are no error, since `--manifest-only` leaves them out.
pub fn run(paths: &PicgrepPaths) -> ExitCode {
    let pm = match PackageManager::new(paths.clone()) {
        Ok(pm) => pm,
        Err(e) => {
            errln!("picgrep: {e}");
            return ExitCode::Error;
        }
    };
    let (cfg, config_error) = match pm.load_config() {
        Ok(cfg) => (cfg, None),
        Err(e) => (PicgrepConfig::default(), Some(e.to_string())),
    };
    let mut is_damaged = config_error.is_some();
    let diag = picgrep_runners::probe_runtime_diagnostics(Some(paths), cfg.execution_provider);
    outln!("picgrep doctor (v{})", env!("CARGO_PKG_VERSION"));
    outln!("  PICGREP_HOME: {}", paths.root().display());
    if let Some(e) = config_error {
        outln!(
            "  Configuration: ERROR, searches fail until it is fixed ({})",
            one_line(&e)
        );
    }
    if let Err(e) = paths.ensure_dirs() {
        is_damaged = true;
        outln!("  Home folder: ERROR, nothing can be installed or cached ({e})");
    }
    outln!(
        "  Execution provider pref: {}",
        cfg.execution_provider.as_str()
    );
    if let Some(warning) = missing_provider_warning(cfg.execution_provider) {
        outln!("  WARNING: {warning}");
    }
    match &diag.info.dylib_path {
        Some(p) => outln!("  ONNX Runtime library: FOUND ({})", p.display()),
        None => outln!(
            "  ONNX Runtime library: NOT FOUND (place `{}` in `{}` or set ORT_DYLIB_PATH)",
            picgrep_runners::onnxruntime_lib_name(),
            paths.root().join("runtime").display()
        ),
    }
    if diag.init_ok {
        outln!("  ONNX Runtime init: OK");
    } else {
        outln!(
            "  ONNX Runtime init: FAILED ({})",
            diag.init_error.as_deref().unwrap_or("unknown error")
        );
    }
    if let Some(ver) = &diag.ort_version {
        outln!("  ONNX Runtime version: {ver}");
    }
    if let Some(info) = &diag.ort_build_info {
        outln!("  ONNX Runtime build: {info}");
    }
    if !diag.available_providers.is_empty() {
        outln!(
            "  Available execution providers: {}",
            diag.available_providers.join(", ")
        );
    }
    if diag.is_windows_system_v17 {
        outln!(
            "  Note: Using Windows inbox `C:\\Windows\\System32\\onnxruntime.dll` (v1.17), which supports ONNX opset <= 17. For packs with opset 18+, place a newer `onnxruntime.dll` in `{}` or set `ORT_DYLIB_PATH`.",
            paths.root().join("runtime").display()
        );
    }

    match pm.list_installed() {
        Ok(packs) => {
            for ignored in ignored_preferences(paths, &cfg, &packs, false) {
                outln!("  WARNING: {}", one_line(&ignored.message));
            }
            let in_registry: BTreeSet<String> = pm
                .available_manifests()
                .unwrap_or_default()
                .into_iter()
                .map(|m| m.id)
                .collect();
            outln!("  Installed models: {}", packs.len());
            for m in packs {
                let status = pack_status(&m, paths, &cfg, in_registry.contains(&m.id));
                is_damaged |= status.is_damaged;
                outln!(
                    "    - {}@{} [{} · {}]: {}",
                    m.id,
                    one_line(&m.version),
                    m.role,
                    m.cost,
                    status.text
                );
            }
        }
        Err(e) => {
            is_damaged = true;
            outln!("  Installed models: ERROR ({e})");
        }
    }
    for broken in pm.broken_packages().unwrap_or_default() {
        is_damaged = true;
        outln!(
            "    - {}: cannot be used: {}. {}",
            broken.manifest_path.display(),
            one_line(&broken.problem),
            broken.repair
        );
    }
    for update in pm.pack_updates().unwrap_or_default() {
        outln!(
            "  Update: {0} {1} -> {2} (`picgrep install {0}`)",
            update.package_id,
            one_line(&update.installed_version),
            update.available_version
        );
    }
    if is_damaged {
        ExitCode::Error
    } else {
        ExitCode::Match
    }
}

/// Release binaries contain no GPU providers, and a provider that is not compiled in is skipped without a message.
fn missing_provider_warning(pref: ExecutionProviderPref) -> Option<String> {
    let is_compiled_in = match pref {
        ExecutionProviderPref::Auto | ExecutionProviderPref::Cpu => true,
        ExecutionProviderPref::Cuda => cfg!(feature = "cuda"),
        ExecutionProviderPref::CoreMl => cfg!(feature = "coreml"),
        ExecutionProviderPref::DirectMl => cfg!(feature = "directml"),
    };
    let name = pref.as_str();
    (!is_compiled_in).then(|| {
        format!(
            "`execution_provider = \"{name}\"` has no effect: this picgrep was built without {name}, as all release binaries are, and runs on the CPU. Build from source with `--features {name}` to use it."
        )
    })
}

struct PackStatus {
    text: String,
    is_damaged: bool,
}

fn pack_status(
    pack: &Manifest,
    paths: &PicgrepPaths,
    cfg: &PicgrepConfig,
    is_in_registry: bool,
) -> PackStatus {
    let fine = |text: String| PackStatus {
        text,
        is_damaged: false,
    };
    if pack.is_tier2() {
        return fine(if cfg.is_trusted(pack) {
            "plugin (trusted)".into()
        } else {
            format!(
                "plugin (not trusted; run `picgrep trust {}` after checking what it starts)",
                pack.id
            )
        });
    }
    if pack.runner.starts_with("builtin/") {
        return fine("ready (built-in)".into());
    }
    if !SUPPORTED_ONNX_RUNNERS.contains(&pack.runner.as_str()) {
        return fine(format!(
            "cannot be used: this version has no runner `{}`",
            one_line(&pack.runner)
        ));
    }
    if pack.weights.is_empty() {
        return fine("cannot be used: the manifest names no weights".into());
    }

    let folder = paths.package_dir(&pack.id);
    let weights = pack
        .weights
        .iter()
        .map(|w| (w, paths.weight_file(&w.sha256)));
    let assets = pack.assets.iter().map(|a| (a, folder.join(&a.name)));
    let (mut missing, mut corrupt) = (Vec::new(), Vec::new());
    for (source, path) in weights.chain(assets) {
        match sha256_file(&path) {
            Ok(actual) if actual.eq_ignore_ascii_case(&source.sha256) => {}
            Ok(_) => corrupt.push(format!("checksum mismatch of `{}`", source.name)),
            Err(e) if e.kind() == ErrorKind::NotFound => missing.push(format!("`{}`", source.name)),
            Err(e) => corrupt.push(format!("cannot read `{}` ({e})", source.name)),
        }
    }
    // Packs installed by v0.3.6 or older can name a dictionary that is no asset.
    if let Some(dict) = &pack.preprocess.dict_file {
        if !pack.assets.iter().any(|a| a.name == *dict) && !folder.join(dict).exists() {
            missing.push(format!("dict `{dict}`"));
        }
    }

    if missing.is_empty() && corrupt.is_empty() {
        let assets = match pack.assets.len() {
            0 => String::new(),
            n => format!(", {n} other file(s) verified"),
        };
        return fine(format!(
            "ready ({} weight(s) verified{assets})",
            pack.weights.len()
        ));
    }
    let is_damaged = !corrupt.is_empty();
    let mut problems = corrupt;
    if !missing.is_empty() {
        problems.push(format!("missing {}", missing.join(", ")));
    }
    let repair = if is_in_registry {
        format!("run `picgrep install {}`", pack.id)
    } else {
        format!(
            "add `{}` again with `picgrep pack add` or from its manifest.yaml",
            pack.id
        )
    };
    PackStatus {
        text: format!("{}; {repair}", problems.join(", ")),
        is_damaged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_provider_that_is_missing_from_the_binary_gives_a_warning() {
        assert_eq!(missing_provider_warning(ExecutionProviderPref::Auto), None);
        assert_eq!(missing_provider_warning(ExecutionProviderPref::Cpu), None);
        let warning = missing_provider_warning(ExecutionProviderPref::Cuda);
        assert_eq!(warning.is_none(), cfg!(feature = "cuda"));
        if let Some(warning) = warning {
            assert!(
                warning.contains("cuda") && warning.contains("CPU"),
                "{warning}"
            );
        }
    }
}
