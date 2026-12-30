//! Self-update command (`picgrep update` / `picgrep self-update`).
//!
//! Fetches the latest GitHub Release for the current platform, verifies its
//! SHA-256 checksum against `SHA256SUMS.txt`, and atomically swaps both the
//! `picgrep` binary and bundled ONNX Runtime library (including Windows
//! in-use `.old` rename fallback).

use std::cmp::Ordering;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use picgrep_core::PicgrepPaths;
use serde_json::json;
use sha2::{Digest, Sha256};

const REPO: &str = "sunmodza/picgrep";

#[derive(Debug, Clone)]
pub struct UpdateOptions {
    pub check: bool,
    pub force: bool,
    pub version: Option<String>,
    pub json: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManagedBy {
    Homebrew,
    Scoop,
}

impl ManagedBy {
    pub fn upgrade_hint(&self) -> &'static str {
        match self {
            ManagedBy::Homebrew => "brew upgrade picgrep",
            ManagedBy::Scoop => "scoop update picgrep",
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            ManagedBy::Homebrew => "Homebrew",
            ManagedBy::Scoop => "Scoop",
        }
    }
}

pub fn run_update(paths: &PicgrepPaths, opts: &UpdateOptions) -> Result<(), String> {
    let current = env!("CARGO_PKG_VERSION");
    let exe_path = std::env::current_exe()
        .map_err(|e| format!("failed to locate current picgrep executable: {e}"))?;
    let runtime_dir = paths.root().join("runtime");

    // Clean up any stale .old files left behind by a previous Windows update.
    cleanup_stale_old_files(&exe_path);
    cleanup_stale_dir_old_files(&runtime_dir);

    if !opts.check && !opts.force {
        if let Some(mgr) = detect_package_manager(&exe_path) {
            let msg = format!(
                "picgrep appears to be managed by {} ({}). Run `{}` to update, or pass `--force` to self-update anyway.",
                mgr.name(),
                exe_path.display(),
                mgr.upgrade_hint()
            );
            if opts.json {
                println!(
                    "{}",
                    json!({
                        "status": "managed_externally",
                        "manager": mgr.name(),
                        "upgrade_command": mgr.upgrade_hint(),
                        "current_version": current,
                        "message": msg
                    })
                );
                return Ok(());
            }
            println!("{msg}");
            return Ok(());
        }
    }

    let target_tag = match &opts.version {
        Some(v) => normalize_tag(v),
        None => fetch_latest_tag()?,
    };
    let target_ver = target_tag.trim_start_matches('v');
    let is_newer = compare_semver(current, target_ver) == Ordering::Less;
    let is_same = compare_semver(current, target_ver) == Ordering::Equal;

    if opts.check {
        if opts.json {
            println!(
                "{}",
                json!({
                    "current_version": current,
                    "latest_version": target_ver,
                    "latest_tag": target_tag,
                    "update_available": is_newer,
                    "up_to_date": !is_newer
                })
            );
        } else if is_newer {
            println!("Update available: picgrep {current} -> {target_ver}");
            println!("Run `picgrep update` to install.");
        } else {
            println!("picgrep {current} is up to date (latest: {target_ver}).");
        }
        return Ok(());
    }

    if is_same && !opts.force {
        if opts.json {
            println!(
                "{}",
                json!({
                    "status": "up_to_date",
                    "current_version": current,
                    "latest_version": target_ver
                })
            );
        } else {
            println!("picgrep {current} is already up to date.");
        }
        return Ok(());
    }

    let (triple, ext) = current_target_triple()?;
    let archive_name = format!("picgrep-{triple}.{ext}");
    let archive_url =
        format!("https://github.com/{REPO}/releases/download/{target_tag}/{archive_name}");
    let sums_url =
        format!("https://github.com/{REPO}/releases/download/{target_tag}/SHA256SUMS.txt");

    if !opts.json {
        println!("Updating picgrep {current} -> {target_ver} ({triple})...");
    }

    let tmp_dir = tempfile::tempdir().map_err(|e| format!("failed to create temp dir: {e}"))?;
    let archive_path = tmp_dir.path().join(&archive_name);

    download_to_file(&archive_url, &archive_path)?;

    // Verify SHA-256 against SHA256SUMS.txt (strict when published).
    let mut sha_verified = false;
    if let Ok(sums_body) = download_to_string(&sums_url) {
        if let Some(expected) = parse_sha256sums(&sums_body, &archive_name) {
            let actual = sha256_file(&archive_path)?;
            if actual != expected {
                return Err(format!(
                    "SHA-256 checksum mismatch for {archive_name}: expected {expected}, got {actual}"
                ));
            }
            sha_verified = true;
        }
    }

    let extract_dir = tmp_dir.path().join("extracted");
    fs::create_dir_all(&extract_dir)
        .map_err(|e| format!("failed to create extract directory: {e}"))?;
    extract_archive(&archive_path, &extract_dir, ext)?;

    let bin_name = if cfg!(windows) {
        "picgrep.exe"
    } else {
        "picgrep"
    };
    let new_bin = find_file_recursive(&extract_dir, |p| {
        p.file_name().and_then(|n| n.to_str()) == Some(bin_name)
    })
    .ok_or_else(|| format!("`{bin_name}` not found inside downloaded archive `{archive_name}`"))?;

    replace_file_atomic(&new_bin, &exe_path, true)?;

    // Also update bundled ONNX Runtime shared library when present in the archive.
    let mut updated_ort_libs = Vec::new();
    let ort_libs = find_all_files_recursive(&extract_dir, is_ort_library_file);
    if !ort_libs.is_empty() {
        fs::create_dir_all(&runtime_dir)
            .map_err(|e| format!("failed to create runtime dir: {e}"))?;
        let exe_dir = exe_path.parent().map(Path::to_path_buf);
        for lib in ort_libs {
            if let Some(fname) = lib.file_name() {
                let runtime_dest = runtime_dir.join(fname);
                replace_file_atomic(&lib, &runtime_dest, false)?;
                if cfg!(windows) {
                    if let Some(ref dir) = exe_dir {
                        let _ = replace_file_atomic(&lib, &dir.join(fname), false);
                    }
                }
                updated_ort_libs.push(fname.to_string_lossy().into_owned());
            }
        }
    }

    if opts.json {
        println!(
            "{}",
            json!({
                "status": "updated",
                "previous_version": current,
                "version": target_ver,
                "tag": target_tag,
                "executable": exe_path.display().to_string(),
                "sha256_verified": sha_verified,
                "ort_libraries_updated": updated_ort_libs
            })
        );
    } else {
        println!(
            "Updated picgrep: {current} -> {target_ver} ({})",
            exe_path.display()
        );
        if sha_verified {
            println!("  SHA-256 checksum verified.");
        }
        if !updated_ort_libs.is_empty() {
            println!("  Updated ONNX Runtime: {}", updated_ort_libs.join(", "));
        }
    }
    Ok(())
}

pub fn normalize_tag(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with('v') {
        trimmed.to_string()
    } else {
        format!("v{trimmed}")
    }
}

pub fn detect_package_manager(exe_path: &Path) -> Option<ManagedBy> {
    let lower = exe_path.to_string_lossy().to_ascii_lowercase();
    if lower.contains("/cellar/picgrep/")
        || lower.contains("/opt/homebrew/")
        || lower.contains("/linuxbrew/")
    {
        return Some(ManagedBy::Homebrew);
    }
    if lower.contains("\\scoop\\apps\\picgrep\\") || lower.contains("/scoop/apps/picgrep/") {
        return Some(ManagedBy::Scoop);
    }
    None
}

pub fn compare_semver(a: &str, b: &str) -> Ordering {
    let parse = |s: &str| -> (u64, u64, u64, String) {
        let s = s.trim().trim_start_matches('v');
        let (core, pre) = match s.split_once('-') {
            Some((c, p)) => (c, p.to_string()),
            None => (s, String::new()),
        };
        let mut parts = core.split('.').map(|p| p.parse::<u64>().unwrap_or(0));
        let major = parts.next().unwrap_or(0);
        let minor = parts.next().unwrap_or(0);
        let patch = parts.next().unwrap_or(0);
        (major, minor, patch, pre)
    };
    let (ma, mia, pa, prea) = parse(a);
    let (mb, mib, pb, preb) = parse(b);
    match (ma, mia, pa).cmp(&(mb, mib, pb)) {
        Ordering::Equal => match (prea.is_empty(), preb.is_empty()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => prea.cmp(&preb),
        },
        other => other,
    }
}

pub fn parse_sha256sums(content: &str, filename: &str) -> Option<String> {
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let hash = parts.next()?;
        let name = parts.next()?.trim_start_matches('*');
        if name == filename && hash.len() == 64 && hash.chars().all(|c| c.is_ascii_hexdigit()) {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

fn current_target_triple() -> Result<(&'static str, &'static str), String> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => Ok(("x86_64-pc-windows-msvc", "zip")),
        ("linux", "x86_64") => Ok(("x86_64-unknown-linux-gnu", "tar.gz")),
        ("macos", "aarch64") => Ok(("aarch64-apple-darwin", "tar.gz")),
        ("macos", "x86_64") => Ok(("x86_64-apple-darwin", "tar.gz")),
        (os, arch) => Err(format!(
            "no prebuilt release binary for {os}/{arch}; update via `cargo install --git https://github.com/{REPO} picgrep-cli`"
        )),
    }
}

fn fetch_latest_tag() -> Result<String, String> {
    let url = format!("https://api.github.com/repos/{REPO}/releases/latest");
    let body = download_to_string(&url)?;
    let val: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("invalid GitHub release JSON: {e}"))?;
    val.get("tag_name")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| "GitHub release response missing `tag_name`".to_string())
}

fn user_agent() -> String {
    format!("picgrep/{}", env!("CARGO_PKG_VERSION"))
}

fn download_to_string(url: &str) -> Result<String, String> {
    let resp = ureq::get(url)
        .set("User-Agent", &user_agent())
        .call()
        .map_err(|e| format!("HTTP request failed for {url}: {e}"))?;
    resp.into_string()
        .map_err(|e| format!("failed to read response from {url}: {e}"))
}

fn download_to_file(url: &str, dest: &Path) -> Result<(), String> {
    let resp = ureq::get(url)
        .set("User-Agent", &user_agent())
        .call()
        .map_err(|e| format!("download failed for {url}: {e}"))?;
    let mut reader = resp.into_reader();
    let mut out =
        File::create(dest).map_err(|e| format!("failed to create {}: {e}", dest.display()))?;
    io::copy(&mut reader, &mut out)
        .map_err(|e| format!("failed to write {}: {e}", dest.display()))?;
    out.flush()
        .map_err(|e| format!("failed to flush {}: {e}", dest.display()))?;
    Ok(())
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("failed to open {} for hashing: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("failed to read {} for hashing: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn extract_archive(archive_path: &Path, dest_dir: &Path, ext: &str) -> Result<(), String> {
    if ext == "zip" {
        // Windows 10/11 includes bsdtar (`tar -xf`) which extracts .zip cleanly; fall back to PowerShell.
        let tar_ok = Command::new("tar")
            .arg("-xf")
            .arg(archive_path)
            .arg("-C")
            .arg(dest_dir)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if tar_ok {
            return Ok(());
        }
        let status = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                &format!(
                    "Expand-Archive -Path '{}' -DestinationPath '{}' -Force",
                    archive_path.display(),
                    dest_dir.display()
                ),
            ])
            .status()
            .map_err(|e| format!("failed to extract zip archive: {e}"))?;
        if !status.success() {
            return Err("failed to extract downloaded zip archive".to_string());
        }
        Ok(())
    } else {
        let status = Command::new("tar")
            .arg("-xzf")
            .arg(archive_path)
            .arg("-C")
            .arg(dest_dir)
            .status()
            .map_err(|e| format!("failed to invoke `tar` to extract archive: {e}"))?;
        if !status.success() {
            return Err("`tar -xzf` failed to extract downloaded archive".to_string());
        }
        Ok(())
    }
}

fn is_ort_library_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    (lower.starts_with("onnxruntime") && lower.ends_with(".dll"))
        || (lower.starts_with("libonnxruntime")
            && (lower.contains(".so") || lower.ends_with(".dylib")))
}

fn find_file_recursive<F>(dir: &Path, pred: F) -> Option<PathBuf>
where
    F: Fn(&Path) -> bool + Copy,
{
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(found) = find_file_recursive(&path, pred) {
                return Some(found);
            }
        } else if pred(&path) {
            return Some(path);
        }
    }
    None
}

fn find_all_files_recursive<F>(dir: &Path, pred: F) -> Vec<PathBuf>
where
    F: Fn(&Path) -> bool + Copy,
{
    let mut out = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                out.extend(find_all_files_recursive(&path, pred));
            } else if pred(&path) {
                out.push(path);
            }
        }
    }
    out
}

pub fn replace_file_atomic(src: &Path, dest: &Path, executable: bool) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
    }
    let pid = std::process::id();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let staged = dest.with_file_name(format!(
            "{}.new.{pid}",
            dest.file_name().unwrap_or_default().to_string_lossy()
        ));
        fs::copy(src, &staged)
            .map_err(|e| format!("failed to stage update at {}: {e}", staged.display()))?;
        if executable {
            let _ = fs::set_permissions(&staged, fs::Permissions::from_mode(0o755));
        }
        fs::rename(&staged, dest).map_err(|e| {
            let _ = fs::remove_file(&staged);
            format!("failed to replace {}: {e}", dest.display())
        })?;
        Ok(())
    }

    #[cfg(not(unix))]
    {
        let _ = executable;
        if dest.exists() {
            // On Windows, overwriting a running .exe or loaded .dll fails, but renaming it succeeds.
            let backup = dest.with_file_name(format!(
                "{}.old.{pid}",
                dest.file_name().unwrap_or_default().to_string_lossy()
            ));
            let _ = fs::remove_file(&backup);
            fs::rename(dest, &backup)
                .map_err(|e| format!("failed to move existing {} aside: {e}", dest.display()))?;
            if let Err(e) = fs::copy(src, dest) {
                let _ = fs::rename(&backup, dest);
                return Err(format!(
                    "failed to copy new file to {}: {e}",
                    dest.display()
                ));
            }
            // Best-effort cleanup; if still locked by the running process, next launch removes it.
            let _ = fs::remove_file(&backup);
            Ok(())
        } else {
            fs::copy(src, dest)
                .map_err(|e| format!("failed to copy new file to {}: {e}", dest.display()))?;
            Ok(())
        }
    }
}

fn cleanup_stale_old_files(exe_path: &Path) {
    if let Some(dir) = exe_path.parent() {
        cleanup_stale_dir_old_files(dir);
    }
}

fn cleanup_stale_dir_old_files(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if name.contains(".old.") || name.ends_with(".old") {
                let _ = fs::remove_file(&path);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_ordering_handles_tags_and_prereleases() {
        assert_eq!(compare_semver("0.2.1", "0.2.2"), Ordering::Less);
        assert_eq!(compare_semver("v0.2.1", "0.2.1"), Ordering::Equal);
        assert_eq!(compare_semver("0.10.0", "0.2.9"), Ordering::Greater);
        assert_eq!(compare_semver("0.2.1-rc.1", "0.2.1"), Ordering::Less);
        assert_eq!(compare_semver("0.2.1", "0.2.1-rc.1"), Ordering::Greater);
    }

    #[test]
    fn sha256sums_parser_matches_exact_filename() {
        let sums = "\
aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  picgrep-x86_64-unknown-linux-gnu.tar.gz
bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb *picgrep-x86_64-pc-windows-msvc.zip
";
        assert_eq!(
            parse_sha256sums(sums, "picgrep-x86_64-pc-windows-msvc.zip").as_deref(),
            Some("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
        );
        assert_eq!(parse_sha256sums(sums, "missing.zip"), None);
    }

    #[test]
    fn detects_homebrew_and_scoop_installs() {
        assert_eq!(
            detect_package_manager(Path::new("/opt/homebrew/Cellar/picgrep/0.2.1/bin/picgrep")),
            Some(ManagedBy::Homebrew)
        );
        assert_eq!(
            detect_package_manager(Path::new(
                r"C:\Users\alice\scoop\apps\picgrep\current\picgrep.exe"
            )),
            Some(ManagedBy::Scoop)
        );
        assert_eq!(
            detect_package_manager(Path::new(
                r"C:\Users\alice\AppData\Local\picgrep\bin\picgrep.exe"
            )),
            None
        );
    }

    #[test]
    fn replace_file_atomic_swaps_existing_file() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("new.bin");
        let dest = tmp.path().join("picgrep.bin");
        fs::write(&dest, b"old-binary").unwrap();
        fs::write(&src, b"new-binary").unwrap();

        replace_file_atomic(&src, &dest, false).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b"new-binary");
    }
}
