//! Finds the images to search and hands them over in a stable order.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, Receiver, Sender};
use ignore::overrides::OverrideBuilder;
use ignore::{DirEntry, WalkBuilder};
use picgrep_runners::{is_raw_extension, is_supported_image_extension};

use crate::{SearchInput, SearchOptions};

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

/// Skips a camera RAW file when a sibling JPEG with the exact same stem exists in the same folder
/// (prevents double-counting RAW+JPEG camera pairs unless `.jpg` files are excluded).
fn has_sibling_jpeg(path: &Path, skip_jpg: bool) -> bool {
    if skip_jpg || !is_raw_extension(path) {
        return false;
    }
    let Some(stem) = path.file_stem() else {
        return false;
    };
    let Some(parent) = path.parent() else {
        return false;
    };
    for ext in ["jpg", "jpeg", "JPG", "JPEG"] {
        let mut candidate = stem.to_os_string();
        candidate.push(".");
        candidate.push(ext);
        if parent.join(candidate).is_file() {
            return true;
        }
    }
    false
}

/// Walks `input` on its own thread. The bounded channel keeps memory constant over huge trees.
pub(crate) fn spawn(
    input: SearchInput,
    opts: &SearchOptions,
) -> (Receiver<PathBuf>, JoinHandle<()>) {
    let (tx, rx) = bounded::<PathBuf>(512);
    let recursive = opts.recursive;
    let exclude_patterns = opts.exclude_patterns.clone();
    let walker = thread::spawn(move || match input {
        SearchInput::StdinPaths(paths) => {
            // A failed send means the search has stopped early.
            let _ = paths.into_iter().try_for_each(|p| tx.send(p));
        }
        SearchInput::Paths(roots) => {
            let targets = if roots.is_empty() {
                vec![PathBuf::from(".")]
            } else {
                roots
            };
            for root in targets {
                if !send_images(root, recursive, &exclude_patterns, &tx) {
                    return;
                }
            }
        }
    });
    (rx, walker)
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

/// Returns `false` once the receiver is gone.
fn send_images(root: PathBuf, recursive: bool, exclude: &[String], tx: &Sender<PathBuf>) -> bool {
    if root.is_file() {
        return tx.send(root).is_ok();
    }
    let skip_jpg = exclude
        .iter()
        .any(|p| p.to_ascii_lowercase().contains("*.jpg"));
    let reinclude_hidden = exclude.iter().any(|p| p.starts_with('!'));
    let mut wb = WalkBuilder::new(&root);
    wb.standard_filters(false)
        .hidden(false)
        .sort_by_file_name(OsStr::cmp);
    if !recursive {
        wb.max_depth(Some(1));
    }
    if !exclude.is_empty() {
        let mut ob = OverrideBuilder::new(&root);
        for pat in exclude {
            if let Some(stripped) = pat.strip_prefix('!') {
                let _ = ob.add(stripped);
            } else {
                let _ = ob.add(&format!("!{pat}"));
            }
        }
        if let Ok(ov) = ob.build() {
            wb.overrides(ov);
        }
    }
    if !reinclude_hidden {
        wb.filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            if e.file_type().is_some_and(|ft| ft.is_dir()) {
                let name = e.file_name().to_string_lossy();
                return !is_default_excluded_dir(&name);
            }
            true
        });
    }
    wb.build()
        .flatten()
        .filter(|entry| {
            let path = entry.path();
            is_supported_image_extension(path)
                && is_file(entry)
                && !has_sibling_jpeg(path, skip_jpg)
        })
        .all(|entry| tx.send(entry.into_path()).is_ok())
}

/// Asks the filesystem only about symlinks; the directory listing already gave the other types.
fn is_file(entry: &DirEntry) -> bool {
    match entry.file_type() {
        Some(kind) if !kind.is_symlink() => kind.is_file(),
        _ => entry.path().is_file(),
    }
}
