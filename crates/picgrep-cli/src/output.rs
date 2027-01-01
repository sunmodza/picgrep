//! Writing to stdout and stderr: a closed pipe is no error, a full disk is one, and text from third-party
//! manifests cannot control the terminal.

use std::fmt;
use std::io::{self, ErrorKind, StdoutLock, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};

pub use picgrep_core::one_line;
use picgrep_core::without_controls;
use picgrep_engine::ExitCode;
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

#[cfg(test)]
mod tests {
    use super::*;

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
        {
            use std::os::unix::ffi::OsStrExt;
            let name = std::ffi::OsStr::from_bytes(b"bad\xff.jpg");
            assert_eq!(write(Path::new(name), false), b"bad\xff.jpg");
        }
    }
}
