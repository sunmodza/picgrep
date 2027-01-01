//! Writing to stdout and stderr: a closed pipe is no error, a full disk is one, and text from third-party
//! manifests cannot control the terminal.

use std::borrow::Cow;
use std::fmt;
use std::io::{self, ErrorKind, StdoutLock, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};

use picgrep_engine::{ExitCode, MatchRecord};
use serde::Serialize;

const OPEN: u8 = 0;
/// The reader has gone away (`picgrep ... | head -1`), which is a normal end.
const CLOSED: u8 = 1;
const FAILED: u8 = 2;

static STDOUT: AtomicU8 = AtomicU8::new(OPEN);

/// `println!` for people: no panic on a closed pipe, and no control characters.
macro_rules! outln {
    ($($arg:tt)*) => { $crate::output::print_line(format_args!($($arg)*)) };
}

/// `eprintln!` without control characters.
macro_rules! errln {
    ($($arg:tt)*) => { $crate::output::print_error(format_args!($($arg)*)) };
}

pub(crate) use {errln, outln};

pub fn print_line(text: fmt::Arguments) {
    print_with(|out| writeln!(out, "{}", without_controls(&text.to_string())));
}

pub fn print_error(text: fmt::Arguments) {
    let text = text.to_string();
    let _ = writeln!(io::stderr(), "{}", without_controls(&text));
}

/// Prints `value` as it is, for scripts.
pub fn print_json(value: &(impl Serialize + ?Sized)) {
    print_with(|out| {
        // In one piece, because stdout writes every line on its own.
        let mut text = serde_json::to_string_pretty(value)?;
        text.push('\n');
        out.write_all(text.as_bytes())
    });
}

/// Writes to stdout and remembers the first error. After that nothing more is written.
pub fn print_with(write: impl FnOnce(&mut StdoutLock) -> io::Result<()>) {
    if !is_open() {
        return;
    }
    let mut out = io::stdout().lock();
    if let Err(e) = write(&mut out).and_then(|()| out.flush()) {
        let state = if e.kind() == ErrorKind::BrokenPipe {
            CLOSED
        } else {
            errln!("picgrep: cannot write to stdout: {e}");
            FAILED
        };
        STDOUT.store(state, Ordering::Relaxed);
    }
}

/// `false` once stdout accepts nothing more, so that a search can stop.
pub fn is_open() -> bool {
    STDOUT.load(Ordering::Relaxed) == OPEN
}

/// The exit code of a command that would end with `code`, now that its output is written.
pub fn exit_code(code: ExitCode) -> ExitCode {
    if STDOUT.load(Ordering::Relaxed) == FAILED {
        ExitCode::Error
    } else {
        code
    }
}

/// Replaces characters that could move the cursor, change colors or hide lines. Keeps line breaks.
fn without_controls(text: &str) -> Cow<'_, str> {
    replace_controls(text, |c| c == '\n')
}

/// Text from a manifest on one line, so that it cannot pretend to be the next entry of a list.
pub fn one_line(text: &str) -> Cow<'_, str> {
    replace_controls(text.trim_end(), |_| false)
}

fn replace_controls(text: &str, keep: impl Fn(char) -> bool) -> Cow<'_, str> {
    if !text.chars().any(|c| c.is_control() && !keep(c)) {
        return Cow::Borrowed(text);
    }
    let replace = |c: char| match c {
        c if !c.is_control() || keep(c) => c,
        '\n' | '\r' | '\t' => ' ',
        _ => char::REPLACEMENT_CHARACTER,
    };
    Cow::Owned(text.chars().map(replace).collect())
}

/// Writes a path so that another program can open it. Only a terminal gets a safe text instead.
pub fn write_path(out: &mut impl Write, path: &Path, for_terminal: bool) -> io::Result<()> {
    if for_terminal {
        return write!(out, "{}", one_line(&path.display().to_string()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        out.write_all(path.as_os_str().as_bytes())
    }
    #[cfg(not(unix))]
    {
        write!(out, "{}", path.display())
    }
}

/// JSON holds only Unicode, so other file names get replacement characters. Such a path cannot be opened again,
/// but without this one of them would cost the whole output.
pub fn json_record(record: &MatchRecord) -> Cow<'_, MatchRecord> {
    match record.path.to_str() {
        Some(_) => Cow::Borrowed(record),
        None => Cow::Owned(MatchRecord {
            path: record.path.to_string_lossy().into_owned().into(),
            ..record.clone()
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn manifest_text_cannot_control_the_terminal() {
        let hostile = "red\x1b]0;TITLE\x07\x1b[31m\u{9b}2J\x7f\nfake/pack v1.0.0\n";
        let shown = one_line(hostile);
        assert!(!shown.chars().any(char::is_control), "{shown:?}");
        assert!(shown.starts_with("red\u{fffd}]0;TITLE"));
        assert!(shown.ends_with("fake/pack v1.0.0"));
        assert_eq!(without_controls("a\x1b[2J\nb"), "a\u{fffd}[2J\nb");
        assert!(matches!(one_line("Grün und blau"), Cow::Borrowed(_)));
    }

    #[cfg(any(unix, windows))]
    fn path_that_is_not_unicode() -> PathBuf {
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            std::ffi::OsString::from_vec(b"bad\xff.jpg".to_vec()).into()
        }
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStringExt;
            let name: Vec<u16> = "bad".encode_utf16().chain([0xD800]).collect();
            std::ffi::OsString::from_wide(&name).into()
        }
    }

    #[test]
    fn a_path_that_is_not_unicode_still_gives_valid_json() {
        let record = MatchRecord {
            path: path_that_is_not_unicode(),
            blake3: "00".into(),
            similarity_score: None,
            matched_boxes: Vec::new(),
            outputs: Default::default(),
        };
        assert!(serde_json::to_string(&record).is_err());
        let json = serde_json::to_value(json_record(&record)).unwrap();
        assert!(json["path"].as_str().unwrap().starts_with("bad\u{fffd}"));
    }

    #[test]
    fn piped_paths_stay_exact_and_terminal_paths_are_safe() {
        let write = |path: &Path, for_terminal| {
            let mut out = Vec::new();
            write_path(&mut out, path, for_terminal).unwrap();
            out
        };
        let odd = Path::new("a\x1b[31m.jpg");
        assert_eq!(write(odd, false), b"a\x1b[31m.jpg");
        assert_eq!(write(odd, true), "a\u{fffd}[31m.jpg".as_bytes());
        #[cfg(unix)]
        assert_eq!(write(&path_that_is_not_unicode(), false), b"bad\xff.jpg");
    }
}
