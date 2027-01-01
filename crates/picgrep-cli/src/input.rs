//! Which images to search: paths from stdin, and the first argument of `--similar`, which can be a query or a path.

use std::io::{self, BufRead, IsTerminal};
use std::path::{Path, PathBuf};

use picgrep_engine::SearchInput;
use picgrep_runners::is_supported_image_extension;

use crate::output::errln;

/// Reads the paths from stdin if it is piped or the only path is `-`.
pub fn search_input(paths: &[PathBuf]) -> Result<SearchInput, String> {
    if !reads_stdin(paths) {
        return Ok(SearchInput::Paths(paths.to_vec()));
    }
    read_paths(io::stdin().lock())
        .map(SearchInput::StdinPaths)
        .map_err(|e| format!("cannot read paths from stdin: {e}"))
}

pub fn reads_stdin(paths: &[PathBuf]) -> bool {
    match paths {
        [] => !io::stdin().is_terminal(),
        [only] => only.as_os_str() == "-",
        _ => false,
    }
}

/// One path per line. A line that is no valid path on this system is skipped with a warning.
fn read_paths(mut input: impl BufRead) -> io::Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    let mut line = Vec::new();
    let mut is_first = true;
    loop {
        line.clear();
        if input.read_until(b'\n', &mut line)? == 0 {
            return Ok(paths);
        }
        let mut name = line.strip_suffix(b"\n").unwrap_or(&line);
        name = name.strip_suffix(b"\r").unwrap_or(name);
        if std::mem::take(&mut is_first) {
            // PowerShell can send one.
            name = name.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(name);
        }
        if name.trim_ascii().is_empty() {
            continue;
        }
        match path_from_bytes(name) {
            Some(path) => paths.push(existing_spelling(path)),
            None => errln!(
                "warning: skipping a path from stdin that is not valid UTF-8: `{}`",
                String::from_utf8_lossy(name)
            ),
        }
    }
}

/// Spaces around a name can belong to it. They are dropped only if that is what makes the path exist.
fn existing_spelling(path: PathBuf) -> PathBuf {
    match path.to_str().map(str::trim) {
        Some(trimmed)
            if Path::new(trimmed) != path && !path.exists() && Path::new(trimmed).exists() =>
        {
            PathBuf::from(trimmed)
        }
        _ => path,
    }
}

#[cfg(unix)]
fn path_from_bytes(name: &[u8]) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    Some(PathBuf::from(std::ffi::OsStr::from_bytes(name)))
}

#[cfg(not(unix))]
fn path_from_bytes(name: &[u8]) -> Option<PathBuf> {
    std::str::from_utf8(name).ok().map(PathBuf::from)
}

/// What the first argument after `--similar <image>` is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirstArgument {
    Query,
    Path,
}

/// `is_known_query` tells whether a search for the text would have packs that know it. It is asked only for a word
/// that is also the name of an existing file or folder.
pub fn classify_first_argument(
    text: &str,
    more_paths_follow: bool,
    is_known_query: impl FnOnce() -> bool,
) -> FirstArgument {
    let exists = Path::new(text).exists();
    if text == "-" || (exists && (!more_paths_follow || looks_like_path(text))) {
        return FirstArgument::Path;
    }
    let parses = picgrep_dsl::parse_query(text).is_ok();
    let is_unknown_name = exists && !(parses && is_known_query());
    // The search reports that it is missing, which helps more than a syntax error.
    let is_missing_path = !parses && looks_like_path(text);
    if is_unknown_name || is_missing_path {
        FirstArgument::Path
    } else {
        FirstArgument::Query
    }
}

fn looks_like_path(text: &str) -> bool {
    // A mistyped `text:/a\/b` deserves the message of the query parser.
    let has_query_syntax = text.contains('"') || text.contains("text:");
    !has_query_syntax
        && (text.contains(['/', '\\'])
            || text.starts_with('.')
            || Path::new(text).is_absolute()
            || is_supported_image_extension(Path::new(text)))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Cursor;

    use super::*;

    #[test]
    fn stdin_paths_keep_going_after_a_bad_line() {
        let input = b"\xEF\xBB\xBFfirst.jpg\r\n\r\n  \nbad\xff.jpg\n in the middle \nlast.jpg";
        let paths = read_paths(Cursor::new(input)).unwrap();
        let mut expected = vec!["first.jpg", " in the middle ", "last.jpg"];
        if cfg!(unix) {
            expected.insert(1, "bad\u{fffd}.jpg");
        }
        let shown: Vec<_> = paths.iter().map(|p| p.to_string_lossy()).collect();
        assert_eq!(shown, expected);
    }

    #[test]
    fn stdin_paths_lose_outer_spaces_only_if_that_finds_the_file() {
        let tmp = tempfile::tempdir().unwrap();
        let plain = tmp.path().join("plain.jpg");
        fs::write(&plain, b"").unwrap();
        let spaced = format!("  {}  \n", plain.display());
        assert_eq!(read_paths(Cursor::new(spaced)).unwrap(), [plain]);
        // Windows has no names with a trailing space.
        let leading = tmp.path().join(" lead.jpg");
        fs::write(&leading, b"").unwrap();
        let line = format!("{}\n", leading.display());
        assert_eq!(read_paths(Cursor::new(line)).unwrap(), [leading]);
    }

    #[test]
    fn a_read_error_is_reported() {
        struct Broken;
        impl io::Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                Err(io::Error::other("gone"))
            }
        }
        assert!(read_paths(io::BufReader::new(Broken)).is_err());
    }

    #[test]
    fn the_first_argument_of_similar_is_a_path_or_a_query() {
        use FirstArgument::*;
        let tmp = tempfile::tempdir().unwrap();
        let folder = tmp.path().join("photos").display().to_string();
        fs::create_dir(&folder).unwrap();
        let classify = |text: &str, more| classify_first_argument(text, more, || true);

        assert_eq!(classify("-", false), Path);
        assert_eq!(classify(&folder, false), Path);
        assert_eq!(classify(&folder, true), Path);
        assert_eq!(classify(&format!("{folder}-typo"), true), Path);
        assert_eq!(classify(&format!("{folder}-typo"), false), Path);
        assert_eq!(classify("nowhere/photos", true), Path);
        for query in [
            "cat",
            "-blur -dog",
            r"text:/a\/b/",
            "text:/unfinished",
            r#"clip:"a/b""#,
            "cat{",
        ] {
            assert_eq!(classify(query, true), Query, "{query}");
            assert_eq!(classify(query, false), Query, "{query}");
        }
    }

    #[test]
    fn a_bare_name_that_exists_is_a_path_only_if_no_pack_knows_the_word() {
        // `src` exists in the folder of this crate, where cargo runs the tests.
        let classify = |more, known| classify_first_argument("src", more, || known);
        assert_eq!(classify(false, true), FirstArgument::Path);
        assert_eq!(classify(true, true), FirstArgument::Query);
        assert_eq!(classify(true, false), FirstArgument::Path);
    }
}
