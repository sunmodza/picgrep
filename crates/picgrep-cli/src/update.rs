//! Self-update command (`picgrep update` / `picgrep self-update`).
//!
//! Fetches the latest GitHub Release for the current platform, verifies its
//! SHA-256 checksum against `SHA256SUMS.txt`, and atomically swaps both the
//! `picgrep` binary and bundled ONNX Runtime library (including Windows
//! in-use `.old` rename fallback). An archive that cannot be verified is never installed.

use std::cmp::Ordering;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use picgrep_core::{offline_mode, PicgrepPaths};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::output::outln;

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
    let requested = opts.version.as_deref().map(release_tag).transpose()?;
    let exe_path = std::env::current_exe()
        .map_err(|e| format!("failed to locate current picgrep executable: {e}"))?;
    let exe_path = resolve_links(exe_path);
    let runtime_dir = paths.root().join("runtime");

    if !opts.check && !opts.force {
        if let Some(mgr) = detect_package_manager(&exe_path) {
            let msg = format!(
                "picgrep appears to be managed by {} ({}). Run `{}` to update, or pass `--force` to self-update anyway.",
                mgr.name(),
                exe_path.display(),
                mgr.upgrade_hint()
            );
            if opts.json {
                outln!(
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
            outln!("{msg}");
            return Ok(());
        }
    }

    let target_tag = match &requested {
        Some(tag) => tag.clone(),
        None => release_tag(&fetch_latest_tag()?)?,
    };
    let target_ver = target_tag.trim_start_matches('v');
    let order = compare_semver(current, target_ver);
    let is_newer = order == Ordering::Less;

    if opts.check {
        if opts.json {
            let mut report = json!({
                "current_version": current,
                "latest_version": target_ver,
                "latest_tag": target_tag,
                "update_available": is_newer,
                "up_to_date": !is_newer
            });
            if requested.is_some() {
                report["requested_version"] = json!(target_ver);
            }
            outln!("{report}");
        } else {
            outln!(
                "{}",
                check_message(current, target_ver, requested.is_some())
            );
        }
        return Ok(());
    }

    // Delete what a previous update on Windows had to leave behind. Other systems replace files in use.
    if cfg!(windows) {
        remove_own_backups(&exe_path, &runtime_dir);
    }

    if !must_install(order, requested.is_some(), opts.force) {
        if opts.json {
            outln!(
                "{}",
                json!({
                    "status": "up_to_date",
                    "current_version": current,
                    "latest_version": target_ver
                })
            );
        } else if order == Ordering::Greater {
            outln!(
                "picgrep {current} is newer than the latest release {target_ver}; pass `--force` to install that one."
            );
        } else {
            outln!("picgrep {current} is already up to date.");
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
        outln!("Updating picgrep {current} -> {target_ver} ({triple})...");
    }

    let tmp_dir = tempfile::tempdir().map_err(|e| format!("failed to create temp dir: {e}"))?;
    let archive_path = tmp_dir.path().join(&archive_name);

    // The checksum comes first: without it the archive is not even downloaded.
    let sums = download_to_string(&sums_url)?;
    let expected = expected_sha256(&sums, &archive_name)?;
    download_to_file(&archive_url, &archive_path)?;
    verify_archive(&archive_path, &expected)?;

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
        outln!(
            "{}",
            json!({
                "status": "updated",
                "previous_version": current,
                "version": target_ver,
                "tag": target_tag,
                "executable": exe_path.display().to_string(),
                "sha256_verified": true,
                "ort_libraries_updated": updated_ort_libs
            })
        );
    } else {
        outln!(
            "Updated picgrep: {current} -> {target_ver} ({})",
            exe_path.display()
        );
        outln!("  SHA-256 checksum verified.");
        if !updated_ort_libs.is_empty() {
            outln!("  Updated ONNX Runtime: {}", updated_ort_libs.join(", "));
        }
    }
    Ok(())
}

/// The release tag for `1.2.3`, `v1.2.3` or `1.2.3-rc.1`. Anything else would end up in a download URL.
pub fn release_tag(raw: &str) -> Result<String, String> {
    let version = raw.trim();
    let version = version.strip_prefix('v').unwrap_or(version);
    let (core, pre) = match version.split_once('-') {
        Some((core, pre)) => (core, Some(pre)),
        None => (version, None),
    };
    let numbers: Vec<&str> = core.split('.').collect();
    let is_number = |n: &&str| n.bytes().all(|b| b.is_ascii_digit()) && n.parse::<u64>().is_ok();
    let is_label =
        |l: &str| !l.is_empty() && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-');
    if numbers.len() == 3
        && numbers.iter().all(is_number)
        && pre.map_or(true, |pre| pre.split('.').all(is_label))
    {
        Ok(format!("v{version}"))
    } else {
        Err(format!(
            "`{raw}` is not a version; expected MAJOR.MINOR.PATCH, e.g. v0.3.6"
        ))
    }
}

/// Whether to install the release, given how the running version compares to it. Only a version that the user
/// names can be older than the running one.
fn must_install(current_to_target: Ordering, is_requested: bool, force: bool) -> bool {
    force
        || match current_to_target {
            Ordering::Less => true,
            Ordering::Equal => false,
            Ordering::Greater => is_requested,
        }
}

fn check_message(current: &str, target: &str, is_requested: bool) -> String {
    let order = compare_semver(current, target);
    if !is_requested {
        return if order == Ordering::Less {
            format!(
                "Update available: picgrep {current} -> {target}\nRun `picgrep update` to install."
            )
        } else {
            format!("picgrep {current} is up to date (latest: {target}).")
        };
    }
    match order {
        Ordering::Less => format!(
            "picgrep {current} is older than the requested {target}\nRun `picgrep update --version {target}` to install it."
        ),
        Ordering::Equal => format!("picgrep {current} is the requested version."),
        Ordering::Greater => format!("picgrep {current} is newer than the requested {target}."),
    }
}

/// A package manager such as Homebrew on Intel Macs links to its binary from a shared folder. Replacing the link
/// would break it. Windows keeps the path: the resolved one looks odd in messages (`\\?\C:\`).
fn resolve_links(exe_path: PathBuf) -> PathBuf {
    if cfg!(unix) {
        fs::canonicalize(&exe_path).unwrap_or(exe_path)
    } else {
        exe_path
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
            (false, false) => compare_prerelease(&prea, &preb),
        },
        other => other,
    }
}

/// Numbers count as numbers, so that `rc.10` comes after `rc.9`, and a number comes before a word.
fn compare_prerelease(a: &str, b: &str) -> Ordering {
    let key = |part: &str| match part.parse::<u64>() {
        Ok(number) => (0, number, String::new()),
        Err(_) => (1, 0, part.to_string()),
    };
    a.split('.').map(key).cmp(b.split('.').map(key))
}

pub fn parse_sha256sums(content: &str, filename: &str) -> Option<String> {
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(hash), Some(name)) = (parts.next(), parts.next()) else {
            continue;
        };
        let name = name.trim_start_matches('*');
        if name == filename && hash.len() == 64 && hash.chars().all(|c| c.is_ascii_hexdigit()) {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

fn expected_sha256(sums: &str, archive_name: &str) -> Result<String, String> {
    parse_sha256sums(sums, archive_name).ok_or_else(|| {
        format!("SHA256SUMS.txt has no checksum for {archive_name}, so it cannot be verified; nothing was installed")
    })
}

fn verify_archive(archive_path: &Path, expected: &str) -> Result<(), String> {
    let actual = sha256_file(archive_path)?;
    if actual == expected {
        return Ok(());
    }
    let name = archive_path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy();
    Err(format!(
        "SHA-256 checksum mismatch for {name}: expected {expected}, got {actual}; nothing was installed"
    ))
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

/// Every request of this module.
fn http_get(url: &str) -> Result<ureq::Response, String> {
    if offline_mode() {
        return Err("PICGREP_OFFLINE is set, so network access is disabled".into());
    }
    ureq::AgentBuilder::new()
        .user_agent(&user_agent())
        .timeout_connect(Duration::from_secs(30))
        // For each read, not for the whole file, so slow connections are fine.
        .timeout_read(Duration::from_secs(60))
        .build()
        .get(url)
        .call()
        .map_err(|e| format!("HTTP request failed for {url}: {e}"))
}

fn download_to_string(url: &str) -> Result<String, String> {
    let resp = http_get(url)?;
    resp.into_string()
        .map_err(|e| format!("failed to read response from {url}: {e}"))
}

fn download_to_file(url: &str, dest: &Path) -> Result<(), String> {
    let mut reader = http_get(url)?.into_reader();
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
        let tar_ok = Command::new(windows_tar())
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
                    "$ErrorActionPreference = 'Stop'; Expand-Archive -LiteralPath '{}' -DestinationPath '{}' -Force",
                    archive_path.display().to_string().replace('\'', "''"),
                    dest_dir.display().to_string().replace('\'', "''")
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

/// The `tar` of Windows. Another one in `PATH`, such as that of Git, takes `C:` for a host name.
fn windows_tar() -> PathBuf {
    let system = std::env::var_os("SystemRoot")
        .map(|root| Path::new(&root).join("System32").join("tar.exe"));
    system
        .filter(|tar| tar.is_file())
        .unwrap_or_else(|| PathBuf::from("tar"))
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

/// Deletes the backups that [`replace_file_atomic`] and `install.ps1` leave behind while a file is in use. The
/// folder of the executable is often shared, so nothing else may be touched.
fn remove_own_backups(exe_path: &Path, runtime_dir: &Path) {
    let exe_name = exe_path.file_name().and_then(|n| n.to_str());
    for (dir, exe_name) in [(exe_path.parent(), exe_name), (Some(runtime_dir), None)] {
        let Some(entries) = dir.and_then(|dir| fs::read_dir(dir).ok()) else {
            continue;
        };
        for entry in entries.flatten() {
            let is_own = entry
                .file_name()
                .to_str()
                .is_some_and(|name| is_own_backup(name, exe_name));
            if is_own && entry.file_type().is_ok_and(|t| t.is_file()) {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

/// `<executable or ONNX Runtime library>.old.<process id or 8 hex digits>`.
fn is_own_backup(name: &str, exe_name: Option<&str>) -> bool {
    let Some((original, suffix)) = name.rsplit_once(".old.") else {
        return false;
    };
    let is_process_id = !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit());
    let is_installer_id = suffix.len() == 8 && suffix.bytes().all(|b| b.is_ascii_hexdigit());
    (is_process_id || is_installer_id)
        && (exe_name.is_some_and(|exe| exe.eq_ignore_ascii_case(original))
            || is_ort_library_file(Path::new(original)))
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
        assert_eq!(compare_semver("0.4.0-rc.9", "0.4.0-rc.10"), Ordering::Less);
        assert_eq!(compare_semver("0.4.0-rc", "0.4.0-rc.1"), Ordering::Less);
        assert_eq!(compare_semver("0.4.0-1", "0.4.0-beta"), Ordering::Less);
    }

    #[test]
    fn only_versions_become_release_tags() {
        assert_eq!(release_tag("0.2.1").unwrap(), "v0.2.1");
        assert_eq!(release_tag(" v0.4.0-rc.2 ").unwrap(), "v0.4.0-rc.2");
        for bad in [
            "bogus",
            "vbogus",
            "",
            "v",
            "1.2",
            "1.2.3.4",
            "1.2.x",
            "1.2.3-",
            "1.2.+3",
            "vv1.2.3",
            "1.2.3/../x",
        ] {
            assert!(release_tag(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn an_update_never_downgrades_unless_asked() {
        use Ordering::{Equal, Greater, Less};
        let cases = [
            (Less, false, false, true),
            (Equal, false, false, false),
            (Greater, false, false, false),
            (Greater, true, false, true),
            (Equal, true, false, false),
            (Equal, false, true, true),
            (Greater, false, true, true),
        ];
        for (order, is_requested, force, expected) in cases {
            assert_eq!(
                must_install(order, is_requested, force),
                expected,
                "{order:?} {is_requested} {force}"
            );
        }
    }

    #[test]
    fn a_requested_version_is_not_called_the_latest() {
        assert_eq!(
            check_message("0.3.6", "0.3.6", false),
            "picgrep 0.3.6 is up to date (latest: 0.3.6)."
        );
        for target in ["0.1.0", "0.3.6", "9.0.0"] {
            let message = check_message("0.3.6", target, true);
            assert!(
                message.contains("requested") && !message.contains("latest"),
                "{message}"
            );
        }
    }

    #[test]
    fn only_backups_made_by_picgrep_are_deleted() {
        let tmp = tempfile::tempdir().unwrap();
        let (bin, runtime) = (tmp.path().join("bin"), tmp.path().join("runtime"));
        fs::create_dir_all(bin.join("picgrep.exe.old.99")).unwrap();
        fs::create_dir_all(&runtime).unwrap();
        let own = [
            bin.join("picgrep.exe.old.1234"),
            bin.join("picgrep.exe.old.0a1b2c3d"),
            bin.join("onnxruntime.dll.old.7"),
            runtime.join("onnxruntime_providers_shared.dll.old.7"),
        ];
        let foreign = [
            "picgrep.exe",
            "picgrep.exe.old",
            "picgrep.exe.old.txt",
            "picgrep.exe.old.",
            "notes.old",
            "report.old.txt",
            "db.old.sqlite",
            "tool.exe.old.1234",
            "onnxruntime.dll",
        ];
        let foreign: Vec<_> = foreign.iter().map(|name| bin.join(name)).collect();
        for file in own.iter().chain(&foreign) {
            fs::write(file, b"x").unwrap();
        }
        remove_own_backups(&bin.join("picgrep.exe"), &runtime);
        for file in &own {
            assert!(!file.exists(), "{}", file.display());
        }
        for file in &foreign {
            assert!(file.exists(), "{}", file.display());
        }
        assert!(bin.join("picgrep.exe.old.99").is_dir());
    }

    #[test]
    fn an_archive_without_a_matching_checksum_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let archive = tmp.path().join("picgrep-x.zip");
        fs::write(&archive, b"abc").unwrap();
        let right = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let sums = format!(
            "broken-line\n{}  other.zip\n{right}  picgrep-x.zip\n",
            "a".repeat(64)
        );

        let expected = expected_sha256(&sums, "picgrep-x.zip").unwrap();
        assert_eq!(verify_archive(&archive, &expected), Ok(()));
        fs::write(&archive, b"abd").unwrap();
        let error = verify_archive(&archive, &expected).unwrap_err();
        assert!(
            error.contains("mismatch") && error.contains("picgrep-x.zip"),
            "{error}"
        );
        for sums in ["", "not found", "1234  picgrep-x.zip"] {
            assert!(expected_sha256(sums, "picgrep-x.zip").is_err(), "{sums}");
        }
    }

    #[test]
    fn extracts_an_archive_below_a_folder_with_an_apostrophe() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("O'Brien");
        let (files, dest) = (root.join("files"), root.join("out"));
        fs::create_dir_all(files.join("sub")).unwrap();
        fs::create_dir_all(&dest).unwrap();
        fs::write(files.join("sub/picgrep"), b"binary").unwrap();
        let (ext, flags, tar) = if cfg!(windows) {
            ("zip", "-acf", windows_tar())
        } else {
            ("tar.gz", "-czf", PathBuf::from("tar"))
        };
        let archive = root.join(format!("picgrep.{ext}"));
        let packed = Command::new(tar)
            .arg(flags)
            .arg(&archive)
            .arg("-C")
            .arg(&files)
            .arg("sub")
            .status();
        assert!(packed.unwrap().success());
        extract_archive(&archive, &dest, ext).unwrap();
        let found = find_file_recursive(&dest, |p| p.ends_with("picgrep")).unwrap();
        assert_eq!(fs::read(found).unwrap(), b"binary");
        fs::write(&archive, b"no archive").unwrap();
        assert!(extract_archive(&archive, &dest, ext).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn a_homebrew_link_in_a_shared_folder_is_recognised() {
        let tmp = tempfile::tempdir().unwrap();
        let cellar = tmp.path().join("Cellar/picgrep/0.3.6/bin");
        fs::create_dir_all(&cellar).unwrap();
        fs::write(cellar.join("picgrep"), b"").unwrap();
        let link = tmp.path().join("picgrep");
        std::os::unix::fs::symlink(cellar.join("picgrep"), &link).unwrap();
        assert_eq!(detect_package_manager(&link), None);
        let resolved = resolve_links(link);
        assert_eq!(detect_package_manager(&resolved), Some(ManagedBy::Homebrew));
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
