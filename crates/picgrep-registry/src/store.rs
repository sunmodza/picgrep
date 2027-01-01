//! Downloads and file writes that stay correct when they fail or when several processes run at once.

use std::collections::hash_map::RandomState;
use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use picgrep_core::{offline_mode, one_line, WeightSource};
use sha2::{Digest, Sha256};

use crate::{redact_url, RegistryError};

/// Age after which a temporary file must come from a process that was killed.
const STALE_AFTER: Duration = Duration::from_secs(24 * 60 * 60);
const TEMP_DIR_PREFIX: &str = ".tmp-";

/// Random name parts for temporary files. The process id would not do: in containers that share a
/// volume every picgrep has the same one.
fn random_suffixes() -> impl Iterator<Item = String> {
    std::iter::repeat_with(|| format!("{:016x}", RandomState::new().build_hasher().finish()))
        .take(16)
}

/// Calls `create` with one suffix after the other until the name is not taken.
fn create_unique<T>(
    suffixes: impl IntoIterator<Item = String>,
    create: impl Fn(&str) -> io::Result<T>,
) -> io::Result<T> {
    let mut result = Err(io::ErrorKind::AlreadyExists.into());
    for suffix in suffixes {
        result = create(&suffix);
        if !matches!(&result, Err(e) if e.kind() == io::ErrorKind::AlreadyExists) {
            break;
        }
    }
    result
}

/// A file next to its final place. It is deleted when dropped, unless it was moved there.
pub(crate) struct TempFile {
    path: PathBuf,
}

impl TempFile {
    fn create_beside(dest: &Path) -> io::Result<(Self, File)> {
        Self::create_with(dest, random_suffixes())
    }

    fn create_with(
        dest: &Path,
        suffixes: impl IntoIterator<Item = String>,
    ) -> io::Result<(Self, File)> {
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        create_unique(suffixes, |suffix| {
            let mut name = dest.file_name().unwrap_or_default().to_os_string();
            name.push(format!(".{suffix}.part"));
            let path = dest.with_file_name(name);
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)?;
            Ok((Self { path }, file))
        })
    }

    /// Moves the file to `dest`. A correct file that another process put there first is kept, also
    /// because Windows cannot replace a model that is in use.
    pub(crate) fn store_as(self, dest: &Path, sha256: &str) -> io::Result<()> {
        if has_sha256(dest, sha256)? {
            return Ok(());
        }
        match rename_over(&self.path, dest) {
            Err(_) if has_sha256(dest, sha256).unwrap_or(false) => Ok(()),
            result => result,
        }
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// A new folder that is deleted with its content when dropped.
pub(crate) struct TempDir {
    pub(crate) path: PathBuf,
}

impl TempDir {
    /// Directory scans skip the folder, because its name starts with a dot.
    pub(crate) fn create_in(parent: &Path) -> io::Result<Self> {
        Self::create_with(parent, random_suffixes())
    }

    fn create_with(parent: &Path, suffixes: impl IntoIterator<Item = String>) -> io::Result<Self> {
        create_unique(suffixes, |suffix| {
            let path = parent.join(format!("{TEMP_DIR_PREFIX}{suffix}"));
            fs::create_dir(&path)?;
            Ok(Self { path })
        })
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Returns `true` for names that picgrep gives to unfinished files. A pack may have an asset with
/// another name that ends in `.part`.
fn is_temp_file_name(name: &str) -> bool {
    let is_hex = |text: &str, len: usize| {
        text.len() == len && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    };
    let Some(name) = name.strip_suffix(".part") else {
        return false;
    };
    // The last two come from releases up to v0.3.6.
    name.rsplit_once('.')
        .is_some_and(|(_, suffix)| is_hex(suffix, 16))
        || is_hex(name, 64)
        || name
            .strip_prefix("custom-")
            .is_some_and(|pid| !pid.is_empty() && pid.bytes().all(|b| b.is_ascii_digit()))
}

/// Deletes what killed processes left in `dir`. Younger files may belong to a running download.
pub(crate) fn remove_stale_temp_files(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let is_folder = entry.file_type().is_ok_and(|t| t.is_dir());
        let is_temp = if is_folder {
            name.starts_with(TEMP_DIR_PREFIX)
        } else {
            is_temp_file_name(&name)
        };
        let is_stale = || {
            let modified = entry.metadata().and_then(|m| m.modified()).ok();
            modified
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age > STALE_AFTER)
        };
        if is_temp && is_stale() {
            let _ = if is_folder {
                fs::remove_dir_all(entry.path())
            } else {
                fs::remove_file(entry.path())
            };
        }
    }
}

/// Like [`fs::rename`], but waits a moment when Windows reports that a file is in use. Virus
/// scanners and other picgrep processes open new files for a short time.
pub(crate) fn rename_over(from: &Path, to: &Path) -> io::Result<()> {
    const SHARING_VIOLATION: i32 = 32;
    let mut attempts_left = if cfg!(windows) { 25 } else { 0 };
    loop {
        match fs::rename(from, to) {
            Err(e)
                if attempts_left > 0
                    && (e.kind() == io::ErrorKind::PermissionDenied
                        || e.raw_os_error() == Some(SHARING_VIOLATION)) =>
            {
                attempts_left -= 1;
                std::thread::sleep(Duration::from_millis(20));
            }
            result => return result,
        }
    }
}

/// Writes a file so that readers see either the old or the new content, never a part of it.
pub(crate) fn write_atomically(dest: &Path, content: &[u8]) -> io::Result<()> {
    let (temp, mut file) = TempFile::create_beside(dest)?;
    file.write_all(content)?;
    file.sync_all()?;
    drop(file);
    rename_over(&temp.path, dest)
}

/// Computes lowercase hex SHA-256 of a file using streaming I/O.
pub fn sha256_file(path: &Path) -> Result<String, io::Error> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Returns `false` if the file does not exist or has other content.
pub(crate) fn has_sha256(path: &Path, sha256: &str) -> io::Result<bool> {
    match sha256_file(path) {
        Ok(actual) => Ok(actual.eq_ignore_ascii_case(sha256)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

/// A complete download in a temporary file.
pub(crate) struct Fetched {
    pub(crate) file: TempFile,
    pub(crate) sha256: String,
    pub(crate) size_bytes: u64,
}

/// Downloads or copies `url` into a temporary file next to `dest`.
pub(crate) fn fetch(
    url: &str,
    name: &str,
    size_bytes: Option<u64>,
    dest: &Path,
) -> Result<Fetched, RegistryError> {
    let failed = |e: io::Error| download_failed(url, e.to_string());
    // The source comes first, so that a missing one leaves no temporary file.
    let mut source: Box<dyn Read> = if is_http_url(url) {
        let size_hint = size_bytes
            .map(|b| format!(" ({:.1} MB)", b as f64 / (1024.0 * 1024.0)))
            .unwrap_or_default();
        if !offline_mode() {
            eprintln!("  Downloading {}{size_hint} ...", one_line(name));
        }
        let response = http_get(url, Duration::from_secs(300))?;
        Box::new(response.into_reader())
    } else {
        Box::new(File::open(local_path(url)).map_err(failed)?)
    };

    let (file, mut out) = TempFile::create_beside(dest)?;
    let mut hasher = Sha256::new();
    let mut size_bytes = 0u64;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = match source.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(failed(e)),
        };
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n])?;
        size_bytes += n as u64;
    }
    out.flush()?;
    Ok(Fetched {
        file,
        sha256: hex::encode(hasher.finalize()),
        size_bytes,
    })
}

/// Like [`fetch`], but refuses content that does not match the manifest.
pub(crate) fn fetch_verified(
    source: &WeightSource,
    dest: &Path,
) -> Result<TempFile, RegistryError> {
    let fetched = fetch(&source.url, &source.name, source.size_bytes, dest)?;
    if !fetched.sha256.eq_ignore_ascii_case(&source.sha256) {
        return Err(RegistryError::ChecksumMismatch {
            weight: source.name.clone(),
            expected: source.sha256.clone(),
            actual: fetched.sha256,
        });
    }
    Ok(fetched.file)
}

pub(crate) fn is_http_url(url: &str) -> bool {
    url.starts_with("http://") || url.starts_with("https://")
}

/// The file behind a plain path or a `file://` URL. `file:///C:/x` and `file://C:/x` both work.
pub(crate) fn local_path(url: &str) -> &Path {
    let path = url.strip_prefix("file://").unwrap_or(url);
    let drive = path.strip_prefix('/').filter(|rest| {
        cfg!(windows) && url.len() != path.len() && rest.as_bytes().get(1) == Some(&b':')
    });
    Path::new(drive.unwrap_or(path))
}

/// The reason in every error about network access that `PICGREP_OFFLINE` forbids.
pub(crate) const OFFLINE_REASON: &str = "PICGREP_OFFLINE is set, so network access is disabled";

/// The user's Hugging Face token (`HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`), if set.
fn hf_token_from_env() -> Option<String> {
    ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"]
        .iter()
        .find_map(|key| std::env::var(key).ok())
        .map(|token| token.trim().to_string())
        .filter(|token| !token.is_empty())
}

pub(crate) fn http_get(url: &str, read_timeout: Duration) -> Result<ureq::Response, RegistryError> {
    http_get_if_exists(url, read_timeout)?
        .ok_or_else(|| download_failed(url, "the server answered 404 Not Found"))
}

/// The address can hold a password or token, which must not end up in a terminal or a log.
fn download_failed(url: &str, reason: impl Into<String>) -> RegistryError {
    RegistryError::DownloadFailed {
        url: redact_url(url),
        reason: reason.into(),
    }
}

/// What went wrong, without the address that the text of a [`ureq::Error`] begins with.
fn describe(err: &ureq::Error) -> String {
    match err {
        ureq::Error::Status(status, response) => {
            format!("the server answered {status} {}", response.status_text())
        }
        ureq::Error::Transport(err) => {
            let source = err.source().map(ToString::to_string);
            let details = err.message().map(str::to_string).into_iter().chain(source);
            details.fold(err.kind().to_string(), |text, more| {
                format!("{text}: {more}")
            })
        }
    }
}

/// Returns `None` if the server answers 404. Every HTTP request of this crate starts here.
pub(crate) fn http_get_if_exists(
    url: &str,
    read_timeout: Duration,
) -> Result<Option<ureq::Response>, RegistryError> {
    let failed = |reason: String| download_failed(url, reason);
    if offline_mode() {
        return Err(failed(OFFLINE_REASON.into()));
    }
    let is_hugging_face = url.starts_with("https://huggingface.co/");
    let token = if is_hugging_face {
        hf_token_from_env()
    } else {
        None
    };
    match request(url, token.as_deref(), read_timeout).call() {
        Ok(response) => Ok(Some(response)),
        Err(ureq::Error::Status(404, _)) => Ok(None),
        Err(ureq::Error::Status(status @ (401 | 403), _)) if is_hugging_face => {
            Err(failed(format!(
                "Hugging Face answered {status}: the repository does not exist, or it is private or \
                 gated and HF_TOKEN must hold a token with access to it"
            )))
        }
        Err(e) => Err(failed(describe(&e))),
    }
}

fn request(url: &str, token: Option<&str>, read_timeout: Duration) -> ureq::Request {
    let request = ureq::AgentBuilder::new()
        .user_agent(concat!("picgrep/", env!("CARGO_PKG_VERSION")))
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(read_timeout)
        // Hugging Face redirects small files to another path on the same host, which needs the token
        // again. Other hosts never get it.
        .redirect_auth_headers(ureq::RedirectAuthHeaders::SameHost)
        .build()
        .get(url);
    match token {
        Some(token) => request.set("Authorization", &format!("Bearer {token}")),
        None => request,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::{BufRead, BufReader};
    use std::net::{TcpListener, TcpStream};
    use std::sync::{mpsc, Arc, Barrier};

    use super::*;

    /// Serves fixed answers on 127.0.0.1 and reports the head of each request.
    pub(crate) fn serve(
        answer: impl Fn(&str) -> Vec<u8> + Send + 'static,
    ) -> (u16, mpsc::Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (sender, requests) = mpsc::channel();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream: TcpStream = stream.unwrap();
                let mut head = String::new();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                while reader.read_line(&mut head).unwrap_or(0) > 2 {}
                let path = head.split(' ').nth(1).unwrap_or("").to_string();
                let _ = sender.send(head);
                let _ = stream.write_all(&answer(&path));
            }
        });
        (port, requests)
    }

    pub(crate) fn http_ok(body: &[u8]) -> Vec<u8> {
        let mut answer = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        answer.extend_from_slice(body);
        answer
    }

    fn source(url: String, content: &[u8]) -> WeightSource {
        WeightSource {
            name: "m.onnx".into(),
            url,
            sha256: hex::encode(Sha256::digest(content)),
            size_bytes: None,
        }
    }

    fn file_count(dir: &Path) -> usize {
        fs::read_dir(dir).unwrap().count()
    }

    #[test]
    fn failed_downloads_leave_nothing_behind() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("weight.onnx");
        let (port, _requests) = serve(|path| match path {
            "/good" => http_ok(b"good"),
            "/short" => {
                b"HTTP/1.1 200 OK\r\nContent-Length: 400\r\nConnection: close\r\n\r\ngood".to_vec()
            }
            _ => {
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec()
            }
        });
        let http = |path: &str| source(format!("http://127.0.0.1:{port}{path}"), b"good");

        for bad in [
            http("/missing"),
            http("/short"),
            source(tmp.path().join("missing").display().to_string(), b"good"),
        ] {
            let result = fetch_verified(&bad, &dest);
            assert!(
                matches!(result, Err(RegistryError::DownloadFailed { .. })),
                "{}",
                bad.url
            );
            assert_eq!(file_count(tmp.path()), 0, "{}", bad.url);
        }
        let mut wrong_hash = http("/good");
        wrong_hash.sha256 = "0".repeat(64);
        assert!(matches!(
            fetch_verified(&wrong_hash, &dest),
            Err(RegistryError::ChecksumMismatch { .. })
        ));
        assert_eq!(file_count(tmp.path()), 0);

        let good = http("/good");
        fetch_verified(&good, &dest)
            .unwrap()
            .store_as(&dest, &good.sha256)
            .unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b"good");
        assert_eq!(file_count(tmp.path()), 1);
    }

    #[test]
    fn errors_do_not_show_credentials() {
        let (port, _requests) = serve(|path| {
            let answer = match path.split('?').next().unwrap() {
                "/moved" => "HTTP/1.1 302 Found\r\nLocation: /refused\r\nContent-Length: 0",
                "/refused" => "HTTP/1.1 403 Forbidden\r\nContent-Length: 0",
                "/cut" => "HTTP/1.1 200 OK\r\nContent-Length: 9",
                _ => "no HTTP",
            };
            format!("{answer}\r\nConnection: close\r\n\r\n").into_bytes()
        });
        // Nothing listens on a port that was just given back.
        let closed = TcpListener::bind("127.0.0.1:0").unwrap().local_addr();
        let closed = closed.unwrap().port();
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("m.onnx");
        for (port, path) in [
            (port, "moved"),
            (port, "refused"),
            (port, "cut"),
            (port, "odd"),
            (closed, "x"),
        ] {
            for (url, shown) in [
                // The HTTP library writes the `@` in the password as `%40`.
                (format!("me:s3cr@et@127.0.0.1:{port}/{path}"), ""),
                (format!("127.0.0.1:{port}/{path}?token=s3cr"), "?..."),
            ] {
                let error = fetch(&format!("http://{url}"), "m.onnx", None, &dest);
                let text = error.err().unwrap().to_string();
                assert!(!text.contains("s3cr") && !text.contains("me:"), "{text}");
                let shown = format!("`http://127.0.0.1:{port}/{path}{shown}`");
                assert!(text.contains(&shown), "{text}");
                assert!(path != "moved" || text.contains("403"), "{text}");
            }
        }
    }

    #[test]
    fn the_token_follows_redirects_on_the_same_host_only() {
        let (port, requests) = serve(|path| {
            match path {
            "/same" => b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /end\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(),
            "/end" => http_ok(b"ok"),
            other => format!(
                "HTTP/1.1 302 Found\r\nLocation: http://localhost{}/end\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                other.trim_start_matches("/other")
            )
            .into_bytes(),
        }
        });
        let sent_tokens = |path: &str| -> Vec<bool> {
            let url = format!("http://127.0.0.1:{port}{path}");
            request(&url, Some("secret"), Duration::from_secs(20))
                .call()
                .unwrap();
            requests
                .try_iter()
                .map(|head| head.contains("Bearer secret"))
                .collect()
        };
        assert_eq!(sent_tokens("/same"), [true, true]);
        assert_eq!(sent_tokens(&format!("/other:{port}")), [true, false]);
    }

    #[test]
    fn parallel_writers_agree_on_one_file() {
        let tmp = tempfile::tempdir().unwrap();
        let origin = tmp.path().join("origin");
        let content = vec![7u8; 300_000];
        fs::write(&origin, &content).unwrap();
        let store = tmp.path().join("store");
        let dest = store.join("weight.onnx");
        let weight = source(origin.display().to_string(), &content);
        for _ in 0..50 {
            let start = Arc::new(Barrier::new(2));
            let writers: Vec<_> = (0..2)
                .map(|_| {
                    let (start, dest, weight) = (start.clone(), dest.clone(), weight.clone());
                    std::thread::spawn(move || {
                        start.wait();
                        fetch_verified(&weight, &dest)?.store_as(&dest, &weight.sha256)?;
                        Ok::<(), RegistryError>(())
                    })
                })
                .collect();
            for writer in writers {
                writer.join().unwrap().unwrap();
            }
            assert!(has_sha256(&dest, &weight.sha256).unwrap());
            assert_eq!(file_count(&store), 1);
            fs::remove_file(&dest).unwrap();
        }
    }

    /// Two containers with a shared volume may pick the same name.
    #[test]
    fn temporary_names_of_others_are_not_touched() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("custom");
        let other_file = tmp.path().join("custom.a.part");
        fs::write(&other_file, "download of another process").unwrap();
        let other_folder = tmp.path().join(".tmp-a");
        fs::create_dir(&other_folder).unwrap();
        let suffixes = || ["a", "b"].map(String::from);

        let (file, _) = TempFile::create_with(&dest, suffixes()).unwrap();
        assert_eq!(file.path, tmp.path().join("custom.b.part"));
        let folder = TempDir::create_with(tmp.path(), suffixes()).unwrap();
        assert_eq!(folder.path, tmp.path().join(".tmp-b"));
        // Nothing is free any more.
        assert!(TempFile::create_with(&dest, suffixes()).is_err());
        assert!(TempDir::create_with(tmp.path(), suffixes()).is_err());

        drop((file, folder));
        assert_eq!(file_count(tmp.path()), 2);
        assert_eq!(
            fs::read_to_string(other_file).unwrap(),
            "download of another process"
        );
        assert!(other_folder.is_dir());
        let names: std::collections::BTreeSet<_> = random_suffixes().collect();
        assert_eq!(names.len(), 16);
    }

    fn make_old(path: &Path) {
        let mut options = OpenOptions::new();
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
            // Folders can only be opened with this flag.
            options.write(true).custom_flags(FILE_FLAG_BACKUP_SEMANTICS);
        }
        #[cfg(not(windows))]
        options.read(true);
        let two_days_ago = std::time::SystemTime::now() - 2 * STALE_AFTER;
        let file = options.open(path).unwrap();
        file.set_modified(two_days_ago).unwrap();
    }

    #[test]
    fn only_old_temporary_files_are_removed() {
        let tmp = tempfile::tempdir().unwrap();
        let v036_weight = format!("{}.part", "a".repeat(64));
        for (name, is_old) in [
            ("w.onnx.0123456789abcdef.part", true),
            ("custom-4711.part", true),
            (v036_weight.as_str(), true),
            ("new.onnx.0123456789abcdef.part", false),
            ("old.onnx", true),
            // An asset may have such a name.
            ("vocab.part", true),
            ("custom-x.part", true),
            ("x.onnx.0123456789ABCDEF.part", true),
        ] {
            let path = tmp.path().join(name);
            fs::write(&path, "x").unwrap();
            if is_old {
                make_old(&path);
            }
        }
        // And so may a registry.
        for (name, is_old) in [
            (".tmp-old", true),
            (".tmp-new", false),
            ("spare.part", true),
            ("spare.0123456789abcdef.part", true),
        ] {
            let folder = tmp.path().join(name);
            fs::create_dir(&folder).unwrap();
            fs::write(folder.join("manifest.yaml"), "x").unwrap();
            if is_old {
                make_old(&folder);
            }
        }
        remove_stale_temp_files(tmp.path());
        assert!(tmp.path().join("spare.part/manifest.yaml").exists());
        let mut left: Vec<_> = fs::read_dir(tmp.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(
            left,
            [
                ".tmp-new",
                "custom-x.part",
                "new.onnx.0123456789abcdef.part",
                "old.onnx",
                "spare.0123456789abcdef.part",
                "spare.part",
                "vocab.part",
                "x.onnx.0123456789ABCDEF.part",
            ]
        );
    }

    #[test]
    fn file_urls() {
        assert_eq!(local_path("file:///srv/m.onnx"), Path::new("/srv/m.onnx"));
        assert_eq!(local_path("models/m.onnx"), Path::new("models/m.onnx"));
        let drive = if cfg!(windows) {
            "C:/m.onnx"
        } else {
            "/C:/m.onnx"
        };
        assert_eq!(local_path("file:///C:/m.onnx"), Path::new(drive));
        assert_eq!(local_path("file://C:/m.onnx"), Path::new("C:/m.onnx"));
    }
}
