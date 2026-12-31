//! Remembers the content hash of files that have not changed, so a repeat scan can skip reading them.

use std::fs::Metadata;

use rusqlite::{params, OptionalExtension};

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
        let mut stmt = conn.prepare_cached(
            "SELECT blake3_hash FROM file_stamps
             WHERE device = ?1 AND inode = ?2
               AND size = ?3 AND modified_ns = ?4 AND changed_ns = ?5",
        )?;
        let hash = stmt
            .query_row(
                params![
                    stamp.device,
                    stamp.inode,
                    stamp.size,
                    stamp.modified_ns,
                    stamp.changed_ns
                ],
                |row| row.get(0),
            )
            .optional()?;
        Ok(hash)
    }

    /// Records the content hash of each file, replacing any older stamp for the same file.
    pub fn put_stamps(&self, stamps: &[(FileStamp, String)]) -> Result<(), CacheError> {
        if stamps.is_empty() {
            return Ok(());
        }
        let mut conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        let tx = conn.transaction()?;
        {
            let mut stmt = tx.prepare_cached(
                "INSERT OR REPLACE INTO file_stamps
                 (device, inode, size, modified_ns, changed_ns, blake3_hash)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )?;
            for (stamp, blake3_hash) in stamps {
                stmt.execute(params![
                    stamp.device,
                    stamp.inode,
                    stamp.size,
                    stamp.modified_ns,
                    stamp.changed_ns,
                    blake3_hash
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }
}
