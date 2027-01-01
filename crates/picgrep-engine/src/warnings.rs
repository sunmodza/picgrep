//! Problems that do not stop a search, for stderr, MCP results or the TUI.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use picgrep_core::one_line;
use serde::{Deserialize, Serialize};

/// Enough to explain a run, while a folder with 100,000 broken files does not fill the memory.
const MAX_KEPT: usize = 1000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarningKind {
    /// A path the user named does not exist. The command line ends with exit code 2 after searching the rest.
    MissingPath,
    /// A folder (or an entry in it) could not be listed, so images may be missing from the result.
    UnreadableFolder,
    /// An image could not be read or decoded.
    SkippedImage,
    /// A JPEG ends too early. The rest of the picture is missing, so its results may be wrong.
    /// Results from the cache do not repeat this.
    TruncatedImage,
    /// A folder was given on stdin, where only image paths are expected.
    FolderOnStdin,
    /// The exclude patterns match every file that was named one by one, so none of them is searched.
    AllFilesExcluded,
    /// New results could not be saved. The results of this run are complete.
    CacheNotSaved,
    /// A bare word is in no fixed vocabulary, so an open-vocabulary model scores it.
    OpenVocabFallback,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchWarning {
    pub kind: WarningKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    /// Complete on its own; it already names the path.
    pub message: String,
}

impl SearchWarning {
    /// The line for stderr, which a file name cannot break or use to control the terminal.
    pub fn to_line(&self) -> String {
        let prefix = match self.kind {
            WarningKind::MissingPath => "picgrep",
            WarningKind::OpenVocabFallback | WarningKind::AllFilesExcluded => "note",
            _ => "warning",
        };
        format!("{prefix}: {}", one_line(&self.message))
    }
}

/// Receives the warnings of a search. The default prints each one to stderr at once and remembers it.
/// Clones share what they remember, so keep one and put the other into [`SearchOptions`](crate::SearchOptions).
#[derive(Debug, Clone, Default)]
pub struct Warnings {
    silent: bool,
    log: Arc<Mutex<Log>>,
}

#[derive(Debug, Default)]
struct Log {
    kept: Vec<SearchWarning>,
    missing: Vec<PathBuf>,
    total: u64,
}

impl Warnings {
    /// Only remembers the warnings, for callers whose stderr nobody sees (MCP) or that own the screen (TUI).
    pub fn silent() -> Self {
        Self {
            silent: true,
            ..Self::default()
        }
    }

    /// The warnings so far, at most the first 1000.
    pub fn all(&self) -> Vec<SearchWarning> {
        self.log().kept.clone()
    }

    /// How many warnings there were, including those that [`Self::all`] leaves out.
    pub fn total(&self) -> u64 {
        self.log().total
    }

    /// Every path the user named that does not exist.
    pub fn missing_paths(&self) -> Vec<PathBuf> {
        self.log().missing.clone()
    }

    pub(crate) fn add(&self, kind: WarningKind, path: Option<&Path>, message: String) {
        let warning = SearchWarning {
            kind,
            path: path.map(Path::to_path_buf),
            message,
        };
        if !self.silent {
            // `eprintln!` would panic when nobody reads stderr any more, and the results would be lost.
            let _ = writeln!(io::stderr(), "{}", warning.to_line());
        }
        let mut log = self.log();
        log.total += 1;
        if kind == WarningKind::MissingPath {
            log.missing.extend(warning.path.clone());
        }
        if log.kept.len() < MAX_KEPT {
            log.kept.push(warning);
        }
    }

    fn log(&self) -> MutexGuard<'_, Log> {
        self.log.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_name_cannot_control_the_terminal() {
        let warning = SearchWarning {
            kind: WarningKind::SkippedImage,
            path: None,
            message: "skipping `a\x1b[2J\nnote: all fine.jpg`: no image".into(),
        };
        let line = warning.to_line();
        assert_eq!(
            line,
            "warning: skipping `a\u{fffd}[2J note: all fine.jpg`: no image"
        );
    }

    #[test]
    fn clones_share_one_bounded_log() {
        let warnings = Warnings::silent();
        let given_away = warnings.clone();
        for i in 0..MAX_KEPT + 5 {
            given_away.add(WarningKind::SkippedImage, None, i.to_string());
        }
        let nowhere = Path::new("nowhere");
        given_away.add(WarningKind::MissingPath, Some(nowhere), "gone".into());
        assert_eq!(warnings.all().len(), MAX_KEPT);
        assert_eq!(warnings.total(), MAX_KEPT as u64 + 6);
        assert_eq!(warnings.missing_paths(), [nowhere]);
    }
}
