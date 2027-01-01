//! `--exclude` patterns with the rules of a `.gitignore` file: the last match wins, and `!pattern` takes a file
//! back in. A pattern is relative to the searched folder, and also to the current folder if it repeats the path
//! that was given on the command line (`picgrep cat photos --exclude photos/private`).

use std::path::{Path, PathBuf};

use ignore::gitignore::{Gitignore, GitignoreBuilder};
use ignore::Match;

use crate::EngineError;

pub(crate) struct Excludes<'a> {
    patterns: &'a [String],
}

/// The patterns as they apply inside one searched folder.
pub(crate) struct FolderExcludes {
    rules: Gitignore,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    Excluded,
    /// Taken back in with `!pattern`, which also overrules the folders skipped by default.
    Included,
    Unmentioned,
}

impl<'a> Excludes<'a> {
    /// Fails for a pattern that is not a valid glob. Ignoring it would search files the user wanted to leave out.
    pub(crate) fn new(patterns: &'a [String]) -> Result<Self, EngineError> {
        build(patterns, &[])?;
        Ok(Self { patterns })
    }

    /// The rules for files inside the searched folder `root`.
    pub(crate) fn inside(&self, root: &Path) -> Result<FolderExcludes, EngineError> {
        let absolute = std::path::absolute(root).ok();
        let names: Vec<String> = std::iter::once(slash_path(root))
            .chain(absolute.map(|path| slash_path(&path)))
            .collect();
        build(self.patterns, &names).map(|rules| FolderExcludes { rules })
    }

    /// The rules for image files that the user names one by one.
    pub(crate) fn for_named_files(&self) -> Result<FolderExcludes, EngineError> {
        self.inside(Path::new("."))
    }
}

impl FolderExcludes {
    pub(crate) fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Judges one entry by its path inside the folder. Its parent folders are not considered.
    pub(crate) fn judge(&self, inner: &Path, is_dir: bool) -> Verdict {
        match self.rules.matched(inner, is_dir) {
            Match::Ignore(_) => Verdict::Excluded,
            Match::Whitelist(_) => Verdict::Included,
            Match::None => Verdict::Unmentioned,
        }
    }

    /// Returns `true` if a file, or a folder on the way to it, is excluded. For a file outside the current folder
    /// that is every folder in its path, as it was given.
    pub(crate) fn excludes_file(&self, path: &Path) -> bool {
        if self.is_empty() {
            return false;
        }
        let current = std::env::current_dir().ok();
        let inner = current
            .and_then(|folder| path.strip_prefix(folder).ok())
            .unwrap_or(path);
        let inner = slash_path(inner);
        let folders = inner.match_indices('/').map(|(end, _)| &inner[..end]);
        folders
            // `..` is not a name that a pattern such as `.*` could mean.
            .filter(|folder| !matches!(folder.rsplit('/').next(), Some("" | "..")))
            .any(|folder| self.judge(Path::new(folder), true) == Verdict::Excluded)
            || self.judge(Path::new(&inner), false) == Verdict::Excluded
    }
}

/// `names` are the ways to write the searched folder. The name of the current folder is empty.
fn build(patterns: &[String], names: &[String]) -> Result<Gitignore, EngineError> {
    let mut builder = GitignoreBuilder::new("");
    // Otherwise `p[1` would silently stand for a file with exactly this name.
    builder.allow_unclosed_class(false);
    for pattern in patterns {
        let invalid = |err: ignore::Error| EngineError::InvalidExclude {
            pattern: pattern.clone(),
            reason: match err {
                ignore::Error::Glob { err, .. } => err,
                other => other.to_string(),
            },
        };
        for line in gitignore_lines(pattern, names) {
            builder.add_line(None, &line).map_err(invalid)?;
        }
    }
    builder.build().map_err(|err| EngineError::InvalidExclude {
        pattern: patterns.join(" "),
        reason: err.to_string(),
    })
}

fn gitignore_lines(pattern: &str, names: &[String]) -> Vec<String> {
    let (bang, body) = match pattern.strip_prefix('!') {
        Some(body) => ("!", body),
        None => ("", pattern),
    };
    let body = if cfg!(windows) {
        slash_pattern(body)
    } else {
        body.to_string()
    };
    let mut lines = Vec::new();
    let from_current_folder = body.strip_prefix("./");
    match from_current_folder {
        // `.gitignore` itself has no `./`.
        Some(rest) => lines.push(format!("{bang}/{rest}")),
        // Without the backslash a line that starts with `#` is a comment, but `#recycle` is a folder.
        None if bang.is_empty() && body.starts_with('#') => lines.push(format!("\\{body}")),
        None => lines.push(format!("{bang}{body}")),
    }
    let typed = from_current_folder.unwrap_or(&body);
    for name in names.iter().filter(|name| !name.is_empty()) {
        if let Some(rest) = inside_folder(typed, name) {
            lines.push(format!("{bang}{rest}"));
        }
    }
    lines
}

/// The part of `pattern` after the folder `name`, starting with a slash so that it stays anchored.
fn inside_folder<'p>(pattern: &'p str, name: &str) -> Option<&'p str> {
    let start = pattern.get(..name.len())?;
    let same = if cfg!(windows) {
        start.eq_ignore_ascii_case(name)
    } else {
        start == name
    };
    let rest = &pattern[name.len()..];
    (same && rest.starts_with('/') && !rest.trim_matches('/').is_empty()).then_some(rest)
}

/// Turns Windows separators into slashes. Before a special character the backslash is a glob escape.
fn slash_pattern(pattern: &str) -> String {
    let mut chars = pattern.chars().peekable();
    let mut out = String::with_capacity(pattern.len());
    while let Some(c) = chars.next() {
        let escapes = matches!(chars.peek(), Some('[' | ']' | '{' | '}' | '!' | '#'));
        out.push(if c == '\\' && !escapes { '/' } else { c });
    }
    out
}

/// `path` with slashes and without `./` in front or `/` at the end. The current folder gives an empty text.
fn slash_path(path: &Path) -> String {
    let path: PathBuf = path.components().collect();
    let mut text = path.to_string_lossy().into_owned();
    if cfg!(windows) {
        text = text.replace('\\', "/");
    }
    let text = text.strip_prefix("./").unwrap_or(&text);
    if text == "." {
        String::new()
    } else {
        text.trim_end_matches('/').to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dots_in_a_path_are_not_folder_names() {
        let excludes = |pattern: &str, path: &str| {
            let patterns = [pattern.to_string()];
            let rules = Excludes::new(&patterns).unwrap().for_named_files().unwrap();
            rules.excludes_file(Path::new(path))
        };
        for path in ["../a.jpg", "../../photos/a.jpg", "./a.jpg", "/x/../a.jpg"] {
            assert!(!excludes(".*", path), "{path}");
        }
        for path in ["../.hidden/a.jpg", "../photos/.a.jpg", ".hidden/../a.jpg"] {
            assert!(excludes(".*", path), "{path}");
        }
        assert!(excludes("photos", "../photos/a.jpg"));
        assert!(excludes("../photos/private", "../photos/private/a.jpg"));
        assert!(!excludes("../photos/private", "../photos/a.jpg"));
    }
}
