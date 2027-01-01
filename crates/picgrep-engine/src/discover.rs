//! Finds the images to search and hands them over in a stable order.

use std::ffi::{OsStr, OsString};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, Receiver, Sender};
use ignore::{DirEntry, WalkBuilder};
use picgrep_runners::{is_raw_extension, is_supported_image_extension};

use crate::contact_sheet::is_contact_sheet;
use crate::excludes::{Excludes, FolderExcludes, Verdict};
use crate::warnings::{WarningKind, Warnings};
use crate::{EngineError, SearchInput, SearchOptions};

/// Default noisy system, dependency, and photo-library cache directories skipped during recursive scans.
const DEFAULT_EXCLUDED_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "bower_components",
    "site-packages",
    "dist-packages",
    "__pycache__",
    "$RECYCLE.BIN",
    "System Volume Information",
    "@eaDir",
    "#recycle",
    "#snapshot",
    "@Recycle",
    "@Recently-Snapshot",
];

fn is_default_excluded_dir(name: &str) -> bool {
    if DEFAULT_EXCLUDED_DIRS
        .iter()
        .any(|d| d.eq_ignore_ascii_case(name))
    {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".lrdata")
        || lower.ends_with(".lrlibrary")
        || lower.ends_with(".photoslibrary")
        || lower.starts_with("appdata_")
}

/// The paths that do not exist. A path that cannot be checked is not one of them.
pub fn missing_paths(paths: &[PathBuf]) -> Vec<PathBuf> {
    let missing = paths.iter().filter(|path| is_missing(path));
    missing.cloned().collect()
}

/// Also true for a name that no file can have, such as `*.jpg` or `file:///C:/a.jpg` on Windows.
fn is_missing(path: &Path) -> bool {
    match path.try_exists() {
        Ok(exists) => !exists,
        Err(err) => matches!(
            err.kind(),
            io::ErrorKind::InvalidFilename | io::ErrorKind::NotADirectory
        ),
    }
}

/// One part of the input, checked before the search starts.
enum Target {
    Folder(PathBuf, FolderExcludes),
    File(PathBuf),
}

/// Walks `input` on its own thread. The bounded channel keeps memory constant over huge trees.
/// Fails before anything is searched for an invalid exclude pattern or an output file that would replace a photo.
pub(crate) fn spawn(
    input: SearchInput,
    opts: &SearchOptions,
) -> Result<(Receiver<PathBuf>, JoinHandle<()>), EngineError> {
    let excludes = Excludes::new(&opts.exclude_patterns)?;
    let named = excludes.for_named_files()?;
    let output = opts.output_path.as_deref().and_then(ExistingFile::find);
    let warnings = opts.warnings.clone();
    let mut targets = Vec::new();
    match input {
        SearchInput::StdinPaths(paths) => {
            targets.extend(paths.into_iter().map(Target::File));
        }
        SearchInput::Paths(roots) => {
            for path in missing_paths(&roots) {
                let message = format!("{}: No such file or directory", path.display());
                warnings.add(WarningKind::MissingPath, Some(&path), message);
            }
            let current = vec![PathBuf::from(".")];
            for root in if roots.is_empty() { current } else { roots } {
                if root.is_file() {
                    targets.push(Target::File(root));
                } else if !is_missing(&root) {
                    let inside = excludes.inside(&root)?;
                    targets.push(Target::Folder(root, inside));
                }
            }
        }
    }
    let count_files = |targets: &[Target]| {
        let files = targets.iter().filter(|t| matches!(t, Target::File(_)));
        files.count()
    };
    let named_files = count_files(&targets);
    targets.retain(|t| !matches!(t, Target::File(path) if named.excludes_file(path)));
    if named_files > 0 && count_files(&targets) == 0 {
        // A pattern can match a folder far above the photos (`tmp`), and the shell names every photo for `*.jpg`.
        let message = format!(
            "the exclude patterns leave out every file that was named ({named_files}), by its own name or that of a folder in its path"
        );
        warnings.add(WarningKind::AllFilesExcluded, None, message);
    }
    if let Some(output) = &output {
        let searched = targets.iter().any(|t| t.covers(output, opts.recursive));
        if searched && !is_contact_sheet(&output.path) {
            return Err(EngineError::ContactSheet(format!(
                "`{}` is one of the searched images and does not look like a contact sheet; choose another output file",
                output.path.display()
            )));
        }
    }

    let (tx, rx) = bounded::<PathBuf>(512);
    let (recursive, limits) = (opts.recursive, opts.clone());
    let walker = thread::spawn(move || {
        let is_cancelled = || limits.check_cancelled().is_err();
        // An earlier sheet at the output path is not one of the user's photos.
        let wanted = |path: &Path| !output.as_ref().is_some_and(|o| o.is(path));
        for target in targets {
            #[cfg(test)]
            if matches!(&target, Target::File(path) if path.ends_with(PANICS)) {
                panic!("no more files");
            }
            let goes_on = match target {
                Target::File(path) => {
                    if is_folder_from_stdin(&path) {
                        let message = format!(
                            "`{}` is a folder; pass it as an argument to search it",
                            path.display()
                        );
                        warnings.add(WarningKind::FolderOnStdin, Some(&path), message);
                        true
                    } else {
                        !wanted(&path) || tx.send(path).is_ok()
                    }
                }
                Target::Folder(root, excludes) => send_images(
                    &root,
                    recursive,
                    excludes,
                    &wanted,
                    &is_cancelled,
                    &warnings,
                    &tx,
                ),
            };
            // A failed send means the search has stopped early.
            if !goes_on || is_cancelled() {
                return;
            }
        }
    });
    Ok((rx, walker))
}

/// A file name that makes the walker of a unit test panic.
#[cfg(test)]
pub(crate) const PANICS: &str = "panics.png";

/// Waits for the walker. After a panic in it files are missing from the result, which must not look complete.
pub(crate) fn finish(walker: JoinHandle<()>) -> Result<(), EngineError> {
    walker.join().map_err(|panic| {
        let text = panic.downcast_ref::<&str>().copied();
        let text = text.or_else(|| panic.downcast_ref::<String>().map(String::as_str));
        EngineError::WalkFailed(text.unwrap_or("unknown reason").to_string())
    })
}

/// Folders named as arguments never get here. Asks the filesystem only if the name is not that of an image.
fn is_folder_from_stdin(path: &Path) -> bool {
    !is_supported_image_extension(path) && path.is_dir()
}

impl Target {
    /// Whether the search would look at `file`.
    fn covers(&self, file: &ExistingFile, recursive: bool) -> bool {
        match self {
            Self::File(path) => file.is(path),
            Self::Folder(root, excludes) => {
                let Ok(root) = root.canonicalize() else {
                    return false;
                };
                let Ok(inner) = file.canonical.strip_prefix(root) else {
                    return false;
                };
                let folders: Vec<&Path> = inner
                    .ancestors()
                    .skip(1)
                    .filter(|folder| !folder.as_os_str().is_empty())
                    .collect();
                is_supported_image_extension(inner)
                    && (recursive || folders.is_empty())
                    && folders.iter().all(|folder| is_entered(excludes, folder))
                    && excludes.judge(inner, false) != Verdict::Excluded
            }
        }
    }
}

/// A file to recognise under any spelling of its path.
struct ExistingFile {
    path: PathBuf,
    name: OsString,
    canonical: PathBuf,
}

impl ExistingFile {
    fn find(path: &Path) -> Option<Self> {
        let canonical = path.canonicalize().ok().filter(|file| file.is_file())?;
        Some(Self {
            path: path.to_path_buf(),
            name: canonical.file_name()?.to_os_string(),
            canonical,
        })
    }

    /// Compares the names first, so a large scan does not resolve every path. A link has another name than its target.
    fn is(&self, path: &Path) -> bool {
        let has_name = |own: &OsStr| {
            path.file_name()
                .is_some_and(|name| name.eq_ignore_ascii_case(own))
        };
        (has_name(&self.name) || self.path.file_name().is_some_and(has_name))
            && path.canonicalize().is_ok_and(|file| file == self.canonical)
    }
}

/// Hands out the images in chunks, at whose end all threads wait for the slowest one.
pub(crate) struct Chunks {
    images: Receiver<PathBuf>,
    size: usize,
    may_grow: bool,
    handed_out: Option<Instant>,
}

impl Chunks {
    pub(crate) fn new(images: Receiver<PathBuf>, opts: &SearchOptions) -> Self {
        Self {
            images,
            size: opts.chunk_size.max(1),
            // With a limit, larger chunks would search more images than needed.
            may_grow: opts.limit.is_none(),
            handed_out: None,
        }
    }
}

impl Iterator for Chunks {
    type Item = Vec<PathBuf>;

    /// Grows only while chunks finish quickly, so slow models still report matches as often.
    fn next(&mut self) -> Option<Self::Item> {
        let quick = |start: Instant| start.elapsed() < Duration::from_millis(250);
        if self.may_grow && self.handed_out.is_some_and(quick) {
            self.size = (self.size * 2).min(1024);
        }
        let chunk: Vec<PathBuf> = self.images.iter().take(self.size).collect();
        self.handed_out = Some(Instant::now());
        (!chunk.is_empty()).then_some(chunk)
    }
}

/// Returns `false` once the receiver is gone or the search is cancelled.
fn send_images(
    root: &Path,
    recursive: bool,
    excludes: FolderExcludes,
    wanted: &dyn Fn(&Path) -> bool,
    is_cancelled: &dyn Fn() -> bool,
    warnings: &Warnings,
    tx: &Sender<PathBuf>,
) -> bool {
    let excludes = Arc::new(excludes);
    let mut siblings = JpegSiblings::default();
    let mut wb = WalkBuilder::new(root);
    wb.standard_filters(false)
        .hidden(false)
        .sort_by_file_name(OsStr::cmp);
    if !recursive {
        wb.max_depth(Some(1));
    }
    wb.filter_entry({
        let (root, excludes) = (root.to_path_buf(), Arc::clone(&excludes));
        move |entry| {
            let inner = inner_path(&root, entry.path());
            // The folder that the user asked for is always searched.
            if entry.depth() == 0 {
                true
            } else if entry.file_type().is_some_and(|ft| ft.is_dir()) {
                is_entered(&excludes, inner)
            } else {
                excludes.judge(inner, false) != Verdict::Excluded
            }
        }
    });
    for entry in wb.build() {
        // Here and not only per image, because a large tree may hold none.
        if is_cancelled() {
            return false;
        }
        let entry = match entry {
            Ok(entry) => entry,
            Err(err) => {
                let (path, reason) = describe_walk_error(&err);
                let shown = path.unwrap_or(root);
                let message = format!("cannot read `{}`: {reason}", shown.display());
                warnings.add(WarningKind::UnreadableFolder, Some(shown), message);
                continue;
            }
        };
        let path = entry.path();
        let is_image = is_supported_image_extension(path)
            && is_file(&entry)
            && !(is_raw_extension(path) && siblings.has_searched_jpeg(path, root, &excludes))
            && wanted(path);
        if is_image && tx.send(entry.into_path()).is_err() {
            return false;
        }
    }
    true
}

/// The path of an entry as seen from the searched folder.
fn inner_path<'p>(root: &Path, path: &'p Path) -> &'p Path {
    path.strip_prefix(root).unwrap_or(path)
}

/// Whether the walk goes into a folder. `!pattern` opens one that is skipped by default.
fn is_entered(excludes: &FolderExcludes, folder: &Path) -> bool {
    match excludes.judge(folder, true) {
        Verdict::Excluded => false,
        Verdict::Included => true,
        Verdict::Unmentioned => {
            let name = folder.file_name().unwrap_or_default().to_string_lossy();
            !is_default_excluded_dir(&name)
        }
    }
}

fn describe_walk_error(err: &ignore::Error) -> (Option<&Path>, String) {
    match err {
        ignore::Error::WithPath { path, err } => (Some(path), describe_walk_error(err).1),
        ignore::Error::WithDepth { err, .. } | ignore::Error::WithLineNumber { err, .. } => {
            describe_walk_error(err)
        }
        other => (None, other.to_string()),
    }
}

/// Finds out whether a camera RAW file is the other half of a RAW+JPEG pair, so each photo counts once.
#[derive(Default)]
struct JpegSiblings {
    folder: PathBuf,
    jpegs: Vec<OsString>,
}

impl JpegSiblings {
    /// A JPEG that is excluded itself does not stand in for its RAW file.
    fn has_searched_jpeg(&mut self, raw: &Path, root: &Path, excludes: &FolderExcludes) -> bool {
        let (Some(stem), Some(folder)) = (raw.file_stem(), raw.parent()) else {
            return false;
        };
        if excludes.is_empty() {
            return ["jpg", "jpeg", "JPG", "JPEG"].iter().any(|ext| {
                let mut name = stem.to_os_string();
                name.push(".");
                name.push(ext);
                folder.join(name).is_file()
            });
        }
        // Patterns have to see the real name: on Windows and macOS `a.JPG` also opens `a.jpg`.
        if self.folder != folder {
            self.jpegs = jpeg_names(folder).unwrap_or_default();
            self.folder = folder.to_path_buf();
        }
        self.jpegs.iter().any(|name| {
            let jpeg = folder.join(name);
            Path::new(name).file_stem() == Some(stem)
                && excludes.judge(inner_path(root, &jpeg), false) != Verdict::Excluded
                && jpeg.is_file()
        })
    }
}

fn jpeg_names(folder: &Path) -> io::Result<Vec<OsString>> {
    let is_jpeg = |name: &OsString| {
        let ext = Path::new(name).extension();
        ext.is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
    };
    let names = folder.read_dir()?.flatten().map(|entry| entry.file_name());
    Ok(names.filter(is_jpeg).collect())
}

/// Asks the filesystem only about symlinks; the directory listing already gave the other types.
fn is_file(entry: &DirEntry) -> bool {
    match entry.file_type() {
        Some(kind) if !kind.is_symlink() => kind.is_file(),
        _ => entry.path().is_file(),
    }
}
