//! Private and third-party registries in `~/.picgrep/registry/<name>/`.

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

use picgrep_core::{
    config::default_registries, offline_mode, one_line, validate_name_segment, BundleManifest,
    Manifest, RegistrySource,
};

use crate::store::{self, is_http_url, local_path, TempDir};
use crate::{PackageManager, RegistryError};

/// Name of the registry that is built into picgrep.
pub(crate) const OFFICIAL_REGISTRY: &str = "official";

/// Backstop for folder trees that never end. Packages lie at most a few folders deep.
const MAX_DEPTH: usize = 16;

/// Finds files below `root`, sorted by path. Folders whose name starts with a dot are skipped
/// (`.git`, unfinished syncs). Links to folders are followed down to `link_depth` only, because links
/// that point back to a parent folder would never end.
pub(crate) fn find_files(
    root: &Path,
    link_depth: usize,
    accept: impl Fn(&Path) -> bool,
) -> io::Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    // A home that cannot be created has none of its folders.
    if !root.exists() {
        return Ok(found);
    }
    let mut folders = vec![(root.to_path_buf(), 1)];
    while let Some((folder, depth)) = folders.pop() {
        let entries = match fs::read_dir(&folder) {
            Ok(entries) => entries,
            // Another process may have removed it.
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            let file_type = entry.file_type()?;
            let is_folder = file_type.is_dir()
                || (file_type.is_symlink() && depth <= link_depth && path.is_dir());
            if is_folder {
                let is_hidden = entry.file_name().to_string_lossy().starts_with('.');
                if !is_hidden && depth < MAX_DEPTH {
                    folders.push((path, depth + 1));
                }
            } else if accept(&path) && path.is_file() {
                found.push(path);
            }
        }
    }
    found.sort();
    Ok(found)
}

pub(crate) fn is_manifest_file(path: &Path) -> bool {
    path.file_name().is_some_and(|name| name == "manifest.yaml")
}

/// `bundles/*.yaml` at any depth: this repository keeps them in `registry/bundles/`.
pub(crate) fn is_bundle_file(path: &Path) -> bool {
    path.extension().is_some_and(|ext| ext == "yaml")
        && path
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|folder| folder == "bundles")
}

pub(crate) fn read_manifest(path: &Path) -> Result<Manifest, RegistryError> {
    Ok(Manifest::from_yaml(&fs::read_to_string(path)?)?)
}

pub(crate) fn read_bundle(path: &Path) -> Option<BundleManifest> {
    serde_yaml::from_str(&fs::read_to_string(path).ok()?).ok()
}

/// Makes relative weight and asset paths independent of the current folder: they are relative to the
/// folder of their manifest.
pub(crate) fn resolve_relative_sources(manifest: &mut Manifest, folder: &Path) -> io::Result<()> {
    // The parent of a bare file name such as `manifest.yaml` is empty, not `.`.
    let folder = if folder.as_os_str().is_empty() {
        std::env::current_dir()?
    } else {
        std::path::absolute(folder)?
    };
    for file in manifest.weights.iter_mut().chain(&mut manifest.assets) {
        let is_url = is_http_url(&file.url) || file.url.starts_with("file://");
        if !is_url && !Path::new(&file.url).is_absolute() {
            file.url = folder.join(&file.url).to_string_lossy().into_owned();
        }
    }
    Ok(())
}

/// Checks that a manifest from a downloaded registry only names web addresses and files of that
/// registry. Opening `\\server\share` alone sends the Windows login of the user to that server.
pub(crate) fn check_downloaded_sources(
    manifest: &Manifest,
    registry_folder: &Path,
) -> Result<(), RegistryError> {
    let registry_folder = std::path::absolute(registry_folder)?;
    for file in manifest.weights.iter().chain(&manifest.assets) {
        if !is_http_url(&file.url) && !is_inside(local_path(&file.url), &registry_folder) {
            return Err(RegistryError::Registry(format!(
                "package `{}` comes from a downloaded registry and must not use the local path `{}`; \
                 only http(s) addresses and files inside that registry are allowed",
                manifest.id,
                redact_url(&file.url)
            )));
        }
    }
    Ok(())
}

fn is_inside(path: &Path, folder: &Path) -> bool {
    let Ok(rest) = path.strip_prefix(folder) else {
        return false;
    };
    let mut depth = 0;
    rest.components().all(|part| {
        depth += match part {
            Component::Normal(_) => 1,
            Component::CurDir => 0,
            _ => -1,
        };
        depth >= 0
    })
}

/// Returns `true` for addresses that are downloaded with `git clone`.
pub(crate) fn is_git_url(url: &str) -> bool {
    ["http://", "https://", "ssh://", "git://", "git@"]
        .iter()
        .any(|prefix| url.starts_with(prefix))
}

pub(crate) fn is_official_url(url: &str) -> bool {
    let plain = |url: &str| {
        let url = url.trim_end_matches('/');
        url.strip_suffix(".git").unwrap_or(url).to_ascii_lowercase()
    };
    default_registries()
        .iter()
        .any(|official| plain(&official.url) == plain(url))
}

/// What follows the scheme of a URL. `None` for local files: `file://C:\me@home\x` is a folder with an `@`.
fn without_scheme(url: &str) -> Option<&str> {
    let (scheme, rest) = url.split_once("://")?;
    (!scheme.eq_ignore_ascii_case("file")).then_some(rest)
}

/// The `user:password@` of a URL.
fn credentials(url: &str) -> Option<&str> {
    let rest = without_scheme(url)?;
    let host_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let at = rest[..host_end].rfind('@')?;
    Some(&rest[..=at])
}

/// The query string and fragment of a URL, which can hold a token such as `?token=...` or a signature.
fn query(url: &str) -> Option<&str> {
    let rest = without_scheme(url)?;
    Some(&rest[rest.find(['?', '#'])?..]).filter(|query| query.len() > 1)
}

/// Shown instead of a query string.
const HIDDEN_QUERY: &str = "?...";

/// Removes the credentials of `url` from a message of git. Git quotes an address in part and without the password:
/// `could not read Password for 'https://TOKEN@host'`.
fn without_credentials(message: &str, url: &str) -> String {
    let message = match query(url) {
        Some(query) => message.replace(query, HIDDEN_QUERY),
        None => message.to_string(),
    };
    let Some(secret) = credentials(url) else {
        return message;
    };
    let user = secret
        .split(':')
        .next()
        .unwrap_or(secret)
        .trim_end_matches('@');
    let message = message.replace(secret, "");
    if user.is_empty() {
        return message;
    }
    message.replace(&format!("{user}@"), "")
}

/// Removes user name, password and query string from a URL, for messages and for `config.toml`.
pub fn redact_url(url: &str) -> String {
    let (url, hidden) = match query(url) {
        Some(query) => (&url[..url.len() - query.len()], HIDDEN_QUERY),
        None => (url, ""),
    };
    let shown = match credentials(url) {
        Some(secret) => url.replacen(secret, "", 1),
        None => url.to_string(),
    };
    shown + hidden
}

/// Removes the credentials from the model addresses of a manifest that is about to be shown.
pub fn redact_manifest(manifest: &mut Manifest) {
    for file in manifest.weights.iter_mut().chain(&mut manifest.assets) {
        file.url = redact_url(&file.url);
    }
}

/// Clones into `dest`, which must not exist yet.
fn git_clone(url: &str, dest: &Path) -> Result<(), RegistryError> {
    let shown = redact_url(url);
    let failed = |reason: String| RegistryError::DownloadFailed {
        url: shown.clone(),
        reason,
    };
    if offline_mode() {
        return Err(failed(store::OFFLINE_REASON.into()));
    }
    eprintln!("  Cloning {} ...", one_line(&shown));
    let output = Command::new("git")
        // Links in a foreign repository could lead to any file or server.
        .args(["clone", "--depth", "1", "-c", "core.symlinks=false", "--"])
        .arg(url)
        .arg(dest)
        .stdin(Stdio::inherit())
        .output()
        .map_err(|e| failed(format!("could not run git: {e}")))?;
    if !output.status.success() {
        let stderr = without_credentials(&String::from_utf8_lossy(&output.stderr), url);
        let reason = stderr
            .lines()
            .find(|line| line.starts_with("fatal:"))
            .or_else(|| stderr.lines().last())
            .unwrap_or("no message");
        return Err(failed(format!("git clone failed: {reason}")));
    }
    // Nothing pulls from it, and its config holds the URL with any token.
    fs::remove_dir_all(dest.join(".git"))?;
    Ok(())
}

/// What a registry folder contains.
struct RegistryContent {
    usable: usize,
    invalid: usize,
    bundles: usize,
}

/// Checks the registry in `src`, warns about invalid manifests, and copies the rest to `dest` if given.
/// The weights stay where they are.
fn read_registry(src: &Path, dest: Option<&Path>) -> Result<RegistryContent, RegistryError> {
    let target = |path: &Path, dest: &Path| -> io::Result<PathBuf> {
        let target = dest.join(path.strip_prefix(src).unwrap_or(path));
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        Ok(target)
    };
    if let Some(dest) = dest {
        fs::create_dir_all(dest)?;
    }
    let mut content = RegistryContent {
        usable: 0,
        invalid: 0,
        bundles: 0,
    };
    for path in find_files(src, 1, is_manifest_file)? {
        let mut manifest = match read_manifest(&path) {
            Ok(manifest) => manifest,
            Err(e) => {
                let warning = format!("skipping invalid manifest {}: {e}", path.display());
                eprintln!("picgrep: warning: {}", one_line(&warning));
                content.invalid += 1;
                continue;
            }
        };
        if let Some(dest) = dest {
            resolve_relative_sources(&mut manifest, path.parent().unwrap_or(src))?;
            fs::write(target(&path, dest)?, serde_yaml::to_string(&manifest)?)?;
        }
        content.usable += 1;
    }
    for path in find_files(src, 1, is_bundle_file)? {
        if let Some(dest) = dest {
            fs::copy(&path, target(&path, dest)?)?;
        }
        content.bundles += 1;
    }
    Ok(content)
}

impl PackageManager {
    /// Registers a private or third-party registry (local folder, `file://` folder, or Git URL) and
    /// copies it to `~/.picgrep/registry/<name>/`. Returns the number of usable manifests.
    ///
    /// Invalid manifests are skipped with a warning. On any error the configuration and an earlier
    /// copy of the registry stay as they were.
    pub fn add_registry(&self, name: &str, url_or_path: &str) -> Result<usize, RegistryError> {
        self.add_registry_with(name, url_or_path, git_clone)
    }

    fn add_registry_with(
        &self,
        name: &str,
        url_or_path: &str,
        clone: impl FnOnce(&str, &Path) -> Result<(), RegistryError>,
    ) -> Result<usize, RegistryError> {
        validate_name_segment(name)?;
        if name.eq_ignore_ascii_case(OFFICIAL_REGISTRY) && !is_official_url(url_or_path) {
            return Err(RegistryError::Registry(format!(
                "the name `{name}` is reserved for the registry built into picgrep; choose another name"
            )));
        }
        // Only to report a broken file before the download.
        self.load_config()?;
        let registry_dir = self.paths().registry_dir();
        self.paths().ensure_dirs()?;
        store::remove_stale_temp_files(&registry_dir);

        let work = TempDir::create_in(&registry_dir)?;
        let synced = work.path.join("new");
        let src = local_path(url_or_path);
        let content = if is_git_url(url_or_path) {
            clone(url_or_path, &synced)?;
            read_registry(&synced, None)?
        } else if src.is_dir() {
            read_registry(src, Some(&synced))?
        } else {
            return Err(RegistryError::Registry(format!(
                "registry source `{}` is neither a folder nor a Git URL \
                 (https://, http://, ssh://, git:// or git@)",
                redact_url(url_or_path)
            )));
        };
        if content.usable == 0 && content.invalid > 0 {
            return Err(RegistryError::Registry(format!(
                "registry `{name}` contains no valid manifest"
            )));
        }
        if content.usable + content.bundles == 0 {
            eprintln!("picgrep: warning: registry `{name}` contains no packages or bundles");
        }

        // Read only now, because other commands may have changed it during a long download.
        let mut cfg = self.load_config()?;
        cfg.registries.retain(|r| r.name != name);
        cfg.registries.push(RegistrySource {
            name: name.to_string(),
            url: redact_url(url_or_path),
        });
        let dest = registry_dir.join(name);
        let previous = work.path.join("previous");
        // Not `exists()`: a link to a missing folder is in the way, too.
        let had_previous = fs::symlink_metadata(&dest).is_ok();
        if had_previous {
            store::rename_over(&dest, &previous)?;
        }
        let replaced = store::rename_over(&synced, &dest)
            .map_err(RegistryError::from)
            .and_then(|()| self.save_config(&cfg));
        if let Err(e) = replaced {
            let _ = fs::remove_dir_all(&dest);
            if had_previous && store::rename_over(&previous, &dest).is_err() {
                // Better a folder with an odd name than no copy at all. The name of the temporary
                // folder would not do, because a later cleanup deletes that.
                let kept = registry_dir.join(format!(".kept-{name}"));
                if store::rename_over(&previous, &kept).is_err() {
                    std::mem::forget(work);
                }
            }
            return Err(e);
        }
        Ok(content.usable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_of_git_do_not_show_credentials() {
        let message = "fatal: could not read Password for 'https://T0KEN@host': no terminal";
        for url in [
            "https://T0KEN@host/a.git",
            "https://T0KEN:x-oauth-basic@host/a.git",
        ] {
            let shown = without_credentials(message, url);
            assert!(shown.contains("for 'https://host'"), "{shown}");
            let quoted = without_credentials(&format!("repository '{url}' not found"), url);
            assert_eq!(quoted, "repository 'https://host/a.git' not found");
        }
        for url in [
            "https://host/a.git?private_token=T0KEN",
            "https://me:T0KEN@host/a.git?x=T0KEN#T0KEN",
        ] {
            // Git adds a slash.
            let quoted = without_credentials(&format!("unable to access '{url}/': 403"), url);
            assert_eq!(quoted, "unable to access 'https://host/a.git?.../': 403");
        }
        let plain = "repository 'https://host/a.git' not found";
        assert_eq!(without_credentials(plain, "https://host/a.git"), plain);
    }

    #[test]
    fn credentials_are_removed_from_urls() {
        for (url, clean) in [
            ("https://user:SECRET@host/a.git", "https://host/a.git"),
            ("https://SECRET@host", "https://host"),
            ("https://u:p@ss@host:8080/a@b", "https://host:8080/a@b"),
            ("https://host/a@b", "https://host/a@b"),
            ("git@github.com:a/b.git", "git@github.com:a/b.git"),
            (
                "https://host/m.onnx?token=SECRET",
                "https://host/m.onnx?...",
            ),
            (
                "HTTPS://me:SECRET@host/a/m.onnx?X-Amz-Expires=9&X-Amz-Signature=SECRET#m",
                "HTTPS://host/a/m.onnx?...",
            ),
            ("https://host/m.onnx#SECRET", "https://host/m.onnx?..."),
            ("https://host/m.onnx?...", "https://host/m.onnx?..."),
            ("C:\\packs\\a#b", "C:\\packs\\a#b"),
            ("file:///srv/a#b?c.onnx", "file:///srv/a#b?c.onnx"),
            ("C:\\packs\\a@b", "C:\\packs\\a@b"),
            (r"file://C:\me@home\x.onnx", r"file://C:\me@home\x.onnx"),
            ("file://me@home/x.onnx", "file://me@home/x.onnx"),
        ] {
            assert_eq!(redact_url(url), clean);
        }
    }

    /// A clone can take minutes, in which the user may run other commands.
    #[test]
    fn changes_during_a_clone_are_kept() {
        let tmp = tempfile::tempdir().unwrap();
        let new_manager = || {
            let paths = picgrep_core::PicgrepPaths::from_root(tmp.path().join("home"));
            PackageManager::new(paths).unwrap()
        };
        let plugin = "id: demo/plug\nversion: 1.0.0\nlicense: MIT\nrole: detector\ncost: high\n\
                      runner: plugin/stdio\nplugin:\n  transport: stdio\n  command: [run]\n";
        let mine = tmp.path().join("mine");
        fs::create_dir(&mine).unwrap();
        fs::write(mine.join("manifest.yaml"), plugin).unwrap();
        let pm = new_manager();
        let plugin = Manifest::from_yaml(plugin).unwrap();
        pm.install_manifest(&plugin, &Default::default()).unwrap();
        let mut cfg = pm.load_config().unwrap();
        cfg.trust(&plugin).unwrap();
        pm.save_config(&cfg).unwrap();

        let slow_clone = |_: &str, dest: &Path| {
            let other = new_manager();
            other.remove("demo/plug")?;
            other.add_registry("mine", mine.to_str().unwrap())?;
            fs::create_dir(dest)?;
            Ok(())
        };
        pm.add_registry_with("slow", "git://host/r", slow_clone)
            .unwrap();

        let cfg = pm.load_config().unwrap();
        assert!(cfg.trusted_plugins.is_empty(), "{cfg:?}");
        let names: Vec<_> = cfg.registries.iter().map(|r| r.name.as_str()).collect();
        assert_eq!(names, ["official", "mine", "slow"]);
    }

    #[test]
    fn official_urls() {
        let official = &default_registries()[0].url;
        assert!(is_official_url(official));
        assert!(is_official_url(&format!("{official}.git")));
        assert!(is_official_url(&format!("{official}/")));
        assert!(!is_official_url(&format!("{official}-fork")));
        assert!(!is_official_url("./registry"));
    }

    #[test]
    fn sources_of_a_bare_manifest_name_are_in_the_current_folder() {
        let yaml = format!(
            "id: a/b\nversion: 1.0.0\nlicense: MIT\nrole: detector\ncost: low\nrunner: onnx-yolo\nclasses: [x]\nweights:\n  - {{ name: w.onnx, url: w.onnx, sha256: {} }}\n",
            "a".repeat(64)
        );
        let here = std::env::current_dir().unwrap();
        for manifest_path in ["manifest.yaml", "./manifest.yaml"] {
            let mut manifest = Manifest::from_yaml(&yaml).unwrap();
            let folder = Path::new(manifest_path).parent().unwrap();
            resolve_relative_sources(&mut manifest, folder).unwrap();
            assert_eq!(
                Path::new(&manifest.weights[0].url),
                here.join("w.onnx"),
                "{manifest_path}"
            );
        }
    }

    fn link_folder(target: &Path, link: &Path) -> bool {
        #[cfg(unix)]
        return std::os::unix::fs::symlink(target, link).is_ok();
        // Unlike a symbolic link, a junction needs no special rights.
        #[cfg(windows)]
        return Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .args([link, target])
            .output()
            .is_ok_and(|o| o.status.success());
    }

    #[test]
    fn links_to_a_parent_folder_end() {
        let tmp = tempfile::tempdir().unwrap();
        // One part at a time, because `mklink` only accepts backslashes.
        let registry = tmp.path().join("root").join("loop");
        fs::create_dir_all(registry.join("packages/.git")).unwrap();
        fs::write(registry.join("packages/manifest.yaml"), "").unwrap();
        fs::write(registry.join("packages/.git/manifest.yaml"), "").unwrap();
        assert!(link_folder(&registry, &registry.join("a")));
        assert!(link_folder(&registry, &registry.join("b")));

        let found = find_files(&tmp.path().join("root"), 1, is_manifest_file).unwrap();
        assert_eq!(found, [registry.join("packages/manifest.yaml")]);
        // The user may link a whole registry.
        let linked = tmp.path().join("linked");
        fs::create_dir(&linked).unwrap();
        assert!(link_folder(&registry, &linked.join("mine")));
        assert_eq!(find_files(&linked, 1, is_manifest_file).unwrap().len(), 1);
        assert_eq!(find_files(&linked, 0, is_manifest_file).unwrap().len(), 0);
    }

    #[test]
    fn downloaded_registries_may_only_use_their_own_files() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("corp");
        let folder = root.join("packages/a/b");
        let check = |url: &str| {
            let yaml = format!(
                "id: a/b\nversion: 1.0.0\nlicense: MIT\nrole: detector\ncost: low\nrunner: onnx-yolo\nclasses: [x]\nweights:\n  - {{ name: w.onnx, url: '{url}', sha256: {} }}\n",
                "a".repeat(64)
            );
            let mut manifest = Manifest::from_yaml(&yaml).unwrap();
            resolve_relative_sources(&mut manifest, &folder).unwrap();
            check_downloaded_sources(&manifest, &root)
        };
        for good in [
            "https://example.com/w.onnx",
            "w.onnx",
            "./w.onnx",
            "../../../weights/w.onnx",
        ] {
            check(good).unwrap_or_else(|e| panic!("{good}: {e}"));
        }
        let mut bad = vec![
            "../../../../secret.onnx",
            "file:///etc/passwd",
            "/etc/passwd",
        ];
        if cfg!(windows) {
            bad.extend([
                r"\\127.0.0.1\share\w.onnx",
                "//127.0.0.1/share/w.onnx",
                "C:w.onnx",
            ]);
            bad.extend(["file://127.0.0.1/share/w.onnx", r"\w.onnx"]);
        }
        for bad in bad {
            assert!(check(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_clone_keeps_neither_git_folder_nor_links() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().join("repo");
        fs::create_dir_all(repo.join("packages/a/b")).unwrap();
        fs::write(repo.join("packages/a/b/manifest.yaml"), "x").unwrap();
        let git = |args: &[&str]| {
            Command::new("git")
                .args(["-c", "user.name=t", "-c", "user.email=t@localhost"])
                .arg("-C")
                .arg(&repo)
                .args(args)
                .output()
        };
        if git(&["init", "-q"]).is_err() {
            eprintln!("skipped: git is not installed");
            return;
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink("/etc", repo.join("link")).unwrap();
        for args in [
            &["add", "."][..],
            &["commit", "-q", "--no-gpg-sign", "-m", "x"],
        ] {
            let output = git(args).unwrap();
            assert!(output.status.success(), "{output:?}");
        }
        let dest = tmp.path().join("clone");
        git_clone(&format!("file://{}", repo.display()), &dest).unwrap();
        assert!(dest.join("packages/a/b/manifest.yaml").is_file());
        assert!(!dest.join(".git").exists());
        #[cfg(unix)]
        assert!(!fs::symlink_metadata(dest.join("link"))
            .unwrap()
            .is_symlink());
        assert!(git_clone("file:///no/such/repo", &tmp.path().join("none")).is_err());
    }
}
