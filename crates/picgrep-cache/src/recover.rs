//! Replaces a damaged cache file. Everything in it can be computed again, so damage must cost time
//! and a warning, never a search.

use std::ffi::OsString;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use rusqlite::{Connection, ErrorCode};

use crate::{memory_connection, open_connection, CacheError, CacheStore};

impl CacheError {
    /// Returns `true` if the cache file itself is broken, rather than busy or not writable.
    pub fn is_damaged(&self) -> bool {
        match self {
            Self::Damaged { .. } => true,
            Self::Sqlite(err) => matches!(
                err.sqlite_error_code(),
                Some(ErrorCode::DatabaseCorrupt | ErrorCode::NotADatabase)
            ),
            _ => false,
        }
    }

    /// Returns `true` if another process is using the file right now.
    pub(crate) fn is_busy(&self) -> bool {
        matches!(self, Self::Sqlite(err) if matches!(
            err.sqlite_error_code(),
            Some(ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked)
        ))
    }
}

impl CacheStore {
    /// Opens the cache at `path` and keeps going when that fails, with one warning on stderr.
    /// A damaged file is moved to `<path>.corrupt` and a new one is started. If that is impossible,
    /// or the file cannot be opened for another reason, results are kept in memory for this run.
    ///
    /// Only for searches: commands about the cache itself would then report on an empty one. They use
    /// [`Self::open`] and [`Self::clear_file`].
    pub fn open_or_recreate(path: &Path) -> Result<Self, CacheError> {
        let mut err = match Self::open_file(path) {
            Ok(store) => return Ok(store),
            Err(err) => err,
        };
        if err.is_damaged() {
            let replaced = set_aside(path)
                .map_err(CacheError::from)
                .and_then(|kept| Ok((Self::open_file(path)?, kept)));
            match replaced {
                Ok((store, kept)) => {
                    warn(&format!(
                        "the cache `{}` was damaged ({err}); it was moved to `{}` and a new one was started",
                        path.display(),
                        kept.display()
                    ));
                    return Ok(store);
                }
                Err(e) => err = e,
            }
        }
        warn(&format!(
            "cannot use the cache `{}` ({err}); results of this run are not saved",
            path.display()
        ));
        Self::open_in_memory()
    }

    /// Empties the cache at `path` and returns how many entries it had. A damaged file is deleted
    /// and started again. `Ok` means that the file on disk is empty now: one that is locked or cannot
    /// be replaced gives an error.
    pub fn clear_file(path: &Path) -> Result<u64, CacheError> {
        match Self::open_file(path) {
            Ok(store) => store.clear_all(),
            Err(err) if err.is_damaged() => {
                remove_database(path)?;
                Self::open_file(path)?.clear_all()
            }
            Err(err) => Err(err),
        }
    }
}

/// Unlike `eprintln!` this does not panic when nobody reads stderr any more.
fn warn(message: &str) {
    let _ = writeln!(io::stderr(), "warning: {message}");
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = OsString::from(path);
    name.push(suffix);
    PathBuf::from(name)
}

/// SQLite would replay a leftover `-wal` file into a new database, so it goes first: if it cannot be
/// moved, the old files stay together.
const DB_FILE_SUFFIXES: [&str; 3] = ["-wal", "-shm", ""];

/// Moves the database next to itself and returns its new path. An older copy is replaced.
fn set_aside(path: &Path) -> io::Result<PathBuf> {
    let kept = with_suffix(path, ".corrupt");
    for suffix in DB_FILE_SUFFIXES {
        let to = with_suffix(&kept, suffix);
        match fs::rename(with_suffix(path, suffix), &to) {
            Err(e) if e.kind() == io::ErrorKind::NotFound && !suffix.is_empty() => {
                remove_if_present(&to)?;
            }
            moved => moved?,
        }
    }
    Ok(kept)
}

fn remove_if_present(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

fn remove_database(path: &Path) -> io::Result<()> {
    DB_FILE_SUFFIXES.iter().try_for_each(|suffix| {
        let file = with_suffix(path, suffix);
        remove_if_present(&file).map_err(|e| {
            let message = format!("cannot delete the damaged cache `{}`: {e}", file.display());
            io::Error::new(e.kind(), message)
        })
    })
}

/// Deletes the copy that [`CacheStore::open_or_recreate`] may have left behind.
pub(crate) fn remove_set_aside_copy(path: &Path) {
    let _ = remove_database(&with_suffix(path, ".corrupt"));
}

/// Deletes the file behind `conn` and starts an empty one in its place.
pub(crate) fn start_over(conn: &mut Connection, path: &Path) -> Result<(), CacheError> {
    // Windows cannot delete a file that is still open, and this closes it.
    *conn = memory_connection()?;
    let removed = remove_database(path);
    let reopened = open_connection(path).map(|new| *conn = new);
    // The reason why the file is still there says more than the damage found again.
    removed?;
    reopened
}

#[cfg(test)]
mod tests {
    use std::io::{Seek, SeekFrom, Write};

    use picgrep_core::{InferenceOutput, SceneTag};

    use super::*;
    use crate::CacheKey;

    fn key(i: usize) -> CacheKey {
        CacheKey::new(format!("hash{i:04}"), "core/quality", "1.0.0", 0.5)
    }

    fn output() -> InferenceOutput {
        InferenceOutput {
            scene_tags: vec![SceneTag {
                tag: "sharp".into(),
                conf: 0.9,
            }],
            ..Default::default()
        }
    }

    /// Writes a database of many pages, without a `-wal` file next to it.
    fn filled_database(path: &Path) {
        let store = CacheStore::open(path).unwrap();
        for i in 0..600 {
            store.put_soon(key(i), &output(), None).unwrap();
        }
        store.flush(&[]).unwrap();
        drop(store);
        assert!(fs::metadata(path).unwrap().len() > 40_000);
        assert!(!with_suffix(path, "-wal").exists());
    }

    fn overwrite(path: &Path, from: u64, len: usize) {
        let mut file = fs::OpenOptions::new().write(true).open(path).unwrap();
        file.seek(SeekFrom::Start(from)).unwrap();
        file.write_all(&vec![0xA5; len]).unwrap();
    }

    fn assert_works(store: &CacheStore) {
        assert_eq!(store.stats().unwrap().total_entries, 0);
        store.put(&key(1), &output()).unwrap();
        assert_eq!(store.get(&key(1)).unwrap(), Some(output()));
    }

    #[test]
    fn a_damaged_file_is_set_aside() {
        let tmp = tempfile::tempdir().unwrap();
        let garbage = vec![0x5A; 20_000];
        for case in ["garbage", "truncated"] {
            let path = tmp.path().join(case).join("cache.sqlite");
            filled_database_in(&path);
            if case == "garbage" {
                fs::write(&path, &garbage).unwrap();
            } else {
                let half = fs::metadata(&path).unwrap().len() / 2;
                let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
                file.set_len(half).unwrap();
            }
            let damaged = fs::read(&path).unwrap();
            let Err(err) = CacheStore::open(&path) else {
                panic!("{case}: opened");
            };
            assert!(err.is_damaged(), "{case}: {err}");
            assert!(err.to_string().contains("picgrep cache clear"), "{err}");

            let store = CacheStore::open_or_recreate(&path).unwrap();
            assert_works(&store);
            assert_eq!(store.stats().unwrap().db_path.as_deref(), Some(&*path));
            let kept = with_suffix(&path, ".corrupt");
            assert_eq!(fs::read(&kept).unwrap(), damaged, "{case}");
            drop(store);

            // The next run finds the new file, and clearing also frees the old one.
            let store = CacheStore::open(&path).unwrap();
            assert_eq!(store.stats().unwrap().total_entries, 1);
            store.clear_all().unwrap();
            assert!(!kept.exists(), "{case}");
        }
    }

    fn filled_database_in(path: &Path) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        filled_database(path);
    }

    #[test]
    fn only_one_damaged_copy_is_kept() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("cache.sqlite");
        for fill in [1u8, 2] {
            fs::write(&path, vec![fill; 5_000]).unwrap();
            drop(CacheStore::open_or_recreate(&path).unwrap());
        }
        let kept = with_suffix(&path, ".corrupt");
        assert_eq!(fs::read(kept).unwrap(), vec![2; 5_000]);
        let files = fs::read_dir(tmp.path()).unwrap().count();
        assert_eq!(files, 2);
    }

    #[test]
    fn clearing_replaces_a_file_with_a_damaged_page() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("cache.sqlite");
        filled_database(&path);
        // The first page stays intact, so the file still opens.
        overwrite(&path, 4096, 36_000);
        let store = CacheStore::open(&path).unwrap();

        let err = store.stats().unwrap_err();
        assert!(err.is_damaged(), "{err}");
        let message = err.to_string();
        assert!(message.contains("cache.sqlite"), "{message}");
        assert!(message.contains("picgrep cache clear"), "{message}");

        store.clear_all().unwrap();
        assert_works(&store);
        drop(store);
        let store = CacheStore::open(&path).unwrap();
        assert_eq!(store.stats().unwrap().total_entries, 1);
    }

    #[test]
    fn clearing_works_on_healthy_and_damaged_files() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("cache.sqlite");
        filled_database(&path);
        assert_eq!(CacheStore::clear_file(&path).unwrap(), 600);
        assert_works(&CacheStore::open(&path).unwrap());

        fs::write(&path, vec![0x5A; 9_000]).unwrap();
        fs::write(with_suffix(&path, ".corrupt"), "older copy").unwrap();
        assert_eq!(CacheStore::clear_file(&path).unwrap(), 0);
        assert_works(&CacheStore::open(&path).unwrap());
        assert!(!with_suffix(&path, ".corrupt").exists());
    }

    #[test]
    fn clearing_never_reports_success_for_an_untouched_file() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("cache.sqlite");
        let garbage = vec![0x5A; 9_000];
        fs::write(&path, &garbage).unwrap();
        // A folder in the place of the `-shm` file cannot be deleted as a file on any platform.
        let blocker = with_suffix(&path, "-shm");
        fs::create_dir(&blocker).unwrap();
        let err = CacheStore::clear_file(&path).unwrap_err().to_string();
        assert!(err.contains("cache.sqlite"), "{err}");
        assert_eq!(fs::read(&path).unwrap(), garbage);
        fs::remove_dir(&blocker).unwrap();

        // Not damaged, but it cannot be opened either.
        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();
        assert!(CacheStore::clear_file(&path).is_err());
        assert!(CacheStore::open(&path).is_err());
    }

    /// Windows refuses to move or delete a file that another program holds open.
    #[cfg(windows)]
    #[test]
    fn a_damaged_file_held_by_another_program() {
        use std::os::windows::fs::OpenOptionsExt;

        const SHARE_READ_AND_WRITE: u32 = 3;
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("cache.sqlite");
        fs::write(&path, vec![0x5A; 9_000]).unwrap();
        let holder = fs::OpenOptions::new()
            .read(true)
            .share_mode(SHARE_READ_AND_WRITE)
            .open(&path)
            .unwrap();

        // A search goes on in memory, but clearing must not claim success.
        let store = CacheStore::open_or_recreate(&path).unwrap();
        assert_eq!(store.stats().unwrap().db_path, None);
        let err = CacheStore::clear_file(&path).unwrap_err().to_string();
        assert!(err.contains("cache.sqlite"), "{err}");
        assert_eq!(fs::metadata(&path).unwrap().len(), 9_000);

        drop(holder);
        CacheStore::clear_file(&path).unwrap();
        assert_works(&CacheStore::open(&path).unwrap());
    }

    #[test]
    fn a_file_that_cannot_be_opened_is_not_replaced() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("cache.sqlite");
        fs::create_dir(&path).unwrap();
        let store = CacheStore::open_or_recreate(&path).unwrap();
        assert_works(&store);
        assert_eq!(store.stats().unwrap().db_path, None);
        assert!(path.is_dir());
        assert!(!with_suffix(&path, ".corrupt").exists());
    }

    #[test]
    fn a_healthy_file_is_left_alone() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("cache.sqlite");
        filled_database(&path);
        let store = CacheStore::open_or_recreate(&path).unwrap();
        assert_eq!(store.stats().unwrap().total_entries, 600);
        assert!(!with_suffix(&path, ".corrupt").exists());
    }
}
