//! Remembers the content hash of files that have not changed, so a repeat scan can skip reading them.

use std::fs::Metadata;

use rusqlite::{params, Connection, OptionalExtension};

use crate::{CacheError, CacheStore};

/// Identity and change times of a file, as reported by the filesystem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileStamp {
    device: i64,
    inode: i64,
    size: i64,
    modified_ns: i64,
    /// Inode change time. Unlike the modified time, `touch -r` and `cp -p` cannot set it back.
    changed_ns: i64,
}

impl FileStamp {
    /// Returns `None` where the platform has no inode change time, and for files changed in the
    /// last two seconds: another write within the clock's resolution would leave the stamp as is.
    #[cfg(unix)]
    pub fn from_metadata(meta: &Metadata) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;
        use std::time::{SystemTime, UNIX_EPOCH};

        const SETTLE_NS: i64 = 2_000_000_000;
        let ns = |secs: i64, nanos: i64| secs.checked_mul(1_000_000_000)?.checked_add(nanos);
        let modified_ns = ns(meta.mtime(), meta.mtime_nsec())?;
        let changed_ns = ns(meta.ctime(), meta.ctime_nsec())?;
        let now = SystemTime::now().duration_since(UNIX_EPOCH).ok()?;
        let now_ns = i64::try_from(now.as_nanos()).ok()?;
        if modified_ns.max(changed_ns) > now_ns - SETTLE_NS {
            return None;
        }
        Some(Self {
            device: meta.dev() as i64,
            inode: meta.ino() as i64,
            size: meta.size() as i64,
            modified_ns,
            changed_ns,
        })
    }

    #[cfg(not(unix))]
    pub fn from_metadata(_meta: &Metadata) -> Option<Self> {
        None
    }
}

impl CacheStore {
    /// Returns the hash recorded for `stamp`, or `None` if the file is new or has changed since.
    pub fn hash_for_stamp(&self, stamp: &FileStamp) -> Result<Option<String>, CacheError> {
        let conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        find_hash(&conn, stamp)
    }
}

pub(crate) fn find_hash(
    conn: &Connection,
    stamp: &FileStamp,
) -> Result<Option<String>, CacheError> {
    let mut stmt = conn.prepare_cached(
        "SELECT blake3_hash FROM file_stamps
         WHERE device = ?1 AND inode = ?2
           AND size = ?3 AND modified_ns = ?4 AND changed_ns = ?5",
    )?;
    let params = params![
        stamp.device,
        stamp.inode,
        stamp.size,
        stamp.modified_ns,
        stamp.changed_ns
    ];
    Ok(stmt.query_row(params, |row| row.get(0)).optional()?)
}

/// Records the content hash of a file, replacing any older stamp for the same file.
pub(crate) fn write_stamp(
    conn: &Connection,
    stamp: &FileStamp,
    blake3_hash: &str,
) -> Result<(), CacheError> {
    conn.prepare_cached(
        "INSERT OR REPLACE INTO file_stamps
         (device, inode, size, modified_ns, changed_ns, blake3_hash)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
    )?
    .execute(params![
        stamp.device,
        stamp.inode,
        stamp.size,
        stamp.modified_ns,
        stamp.changed_ns,
        blake3_hash
    ])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    /// Without an inode change time, an edit that keeps size and modified time would go unnoticed.
    #[cfg(not(unix))]
    #[test]
    fn platforms_without_a_change_time_have_no_stamp() {
        let meta = std::fs::metadata(env!("CARGO_MANIFEST_DIR")).unwrap();
        assert_eq!(FileStamp::from_metadata(&meta), None);
    }

    #[test]
    fn stamps_never_wait_for_another_writer() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("cache.sqlite");
        let store = CacheStore::open(&path).unwrap();
        let stamps: Vec<_> = (0..20)
            .map(|inode| {
                let stamp = FileStamp {
                    device: 1,
                    inode,
                    size: 1,
                    modified_ns: 1,
                    changed_ns: 1,
                };
                (stamp, format!("hash{inode}"))
            })
            .collect();

        let other = Connection::open(&path).unwrap();
        other.execute_batch("BEGIN IMMEDIATE").unwrap();
        let start = Instant::now();
        store.flush(&stamps).unwrap();
        assert!(start.elapsed() < Duration::from_secs(2));
        other.execute_batch("ROLLBACK").unwrap();
        assert_eq!(store.hash_for_stamp(&stamps[0].0).unwrap(), None);

        store.flush(&stamps).unwrap();
        let hash = store.hash_for_stamp(&stamps[19].0).unwrap();
        assert_eq!(hash.as_deref(), Some("hash19"));
    }
}
