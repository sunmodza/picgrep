//! Version-pinned local inference cache (`~/.picgrep/cache.sqlite`) using SQLite WAL + LZ4-compressed postcard blobs.

mod batch;
mod recover;
mod rows;
mod stamp;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

pub use batch::{KnownFile, Payload};
pub use picgrep_core::InferenceOutput;
use rows::{decode_payload, encode_payload, find_payload, write_payload, write_timing};
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
pub use stamp::FileStamp;
use thiserror::Error;

/// The image of a row without the megapixel limit that the engine appends to some hashes (`:max50mp`, `:nomax`).
/// A result saved under two limits is one result for the user, so statistics count it once.
const IMAGE: &str = "substr(blake3_hash, 1, min(
    instr(blake3_hash || ':max', ':max'), instr(blake3_hash || ':nomax', ':nomax')) - 1)";

/// How long a write waits for another program that is writing to the cache.
pub(crate) const BUSY_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Error)]
pub enum CacheError {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Postcard(#[from] postcard::Error),
    #[error("decompression error: {0}")]
    Decompress(String),
    #[error("cache mutex poisoned")]
    LockPoisoned,
    #[error("the cache `{}` is damaged ({reason}); run `picgrep cache clear` to start a new one", path.display())]
    Damaged { path: PathBuf, reason: String },
}

/// Composite cache key pinned to file content hash, package ID/version, and confidence floor.
///
/// For a model result, `package_version` is [`Manifest::cache_version`](picgrep_core::Manifest::cache_version)
/// (`<version>+<revision>`). Saving such a result deletes the results that other revisions of the
/// same version left for the image, so use `+` for nothing else.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CacheKey {
    pub blake3_hash: String,
    pub package_id: String,
    pub package_version: String,
    /// Confidence floor stored in basis points (`0..=10_000`) for exact deterministic matching.
    pub conf_floor_bp: u32,
}

impl CacheKey {
    pub fn new(
        blake3_hash: impl Into<String>,
        package_id: impl Into<String>,
        package_version: impl Into<String>,
        conf_floor: f32,
    ) -> Self {
        Self {
            blake3_hash: blake3_hash.into(),
            package_id: package_id.into(),
            package_version: package_version.into(),
            conf_floor_bp: Self::conf_to_bp(conf_floor),
        }
    }

    pub fn conf_to_bp(conf: f32) -> u32 {
        (conf.clamp(0.0, 1.0) * 10_000.0).round() as u32
    }
}

/// Per-package cache breakdown for `picgrep cache stats`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackageCacheStats {
    pub package_id: String,
    pub package_version: String,
    /// Cached results: one per image, and one per set of prompts for a model that cannot score them later.
    pub entries: u64,
    pub payload_bytes: u64,
}

/// Summary statistics for `picgrep cache stats`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheStats {
    pub db_path: Option<PathBuf>,
    pub db_file_bytes: u64,
    pub total_entries: u64,
    pub total_payload_bytes: u64,
    pub packages: Vec<PackageCacheStats>,
}

/// Thread-safe, version-pinned local SQLite WAL cache store.
pub struct CacheStore {
    conn: Mutex<Connection>,
    queue: Mutex<batch::WriteQueue>,
    db_path: Option<PathBuf>,
}

impl CacheStore {
    /// Opens (or creates) the SQLite WAL cache at `path`. A damaged file gives
    /// [`CacheError::Damaged`] and is left as it is.
    pub fn open(path: &Path) -> Result<Self, CacheError> {
        Self::open_file(path).map_err(|e| explain_damage(path, e))
    }

    fn open_file(path: &Path) -> Result<Self, CacheError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        Ok(Self {
            conn: Mutex::new(open_connection(path)?),
            queue: Mutex::new(batch::WriteQueue::new()),
            db_path: Some(path.to_path_buf()),
        })
    }

    /// Opens an ephemeral in-memory cache store (useful for `--no-cache` or tests).
    pub fn open_in_memory() -> Result<Self, CacheError> {
        Ok(Self {
            conn: Mutex::new(memory_connection()?),
            queue: Mutex::new(batch::WriteQueue::new()),
            db_path: None,
        })
    }

    /// Looks up a cached `InferenceOutput` for `(blake3_hash, package_id, package_version)`
    /// using superset floor semantics (`conf_floor_bp <= requested`).
    /// For example, an entry cached at `0.05` satisfies queries needing `0.15` or `0.80` with 0 misses,
    /// while an entry cached at `0.35` safely misses a query needing `0.15`.
    /// An entry that cannot be decoded is a miss too; saving the new result replaces it.
    pub fn get(&self, key: &CacheKey) -> Result<Option<InferenceOutput>, CacheError> {
        let payload = {
            let conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
            find_payload(&conn, key)?
        };
        Ok(payload.and_then(|payload| decode_payload(&payload).ok()))
    }

    /// Inserts or replaces an `InferenceOutput` in the cache, pruning any redundant higher-floor
    /// rows for the same `(blake3_hash, package_id, package_version)` so the DB never bloats
    /// with duplicate entries when a lower confidence floor is requested.
    pub fn put(&self, key: &CacheKey, output: &InferenceOutput) -> Result<(), CacheError> {
        let payload = encode_payload(output)?;
        let mut conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        let tx = conn.transaction()?;
        write_payload(&tx, key, &payload)?;
        tx.commit()?;
        Ok(())
    }

    /// Computes aggregate and per-package cache statistics.
    pub fn stats(&self) -> Result<CacheStats, CacheError> {
        self.read_stats().map_err(|e| self.explain_damage(e))
    }

    fn explain_damage(&self, err: CacheError) -> CacheError {
        match &self.db_path {
            Some(path) => explain_damage(path, err),
            None => err,
        }
    }

    fn read_stats(&self) -> Result<CacheStats, CacheError> {
        let conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        let mut stmt = conn.prepare(&format!(
            "SELECT package_id, package_version, COUNT(DISTINCT {IMAGE}), SUM(LENGTH(payload))
             FROM inference_cache
             GROUP BY package_id, package_version
             ORDER BY package_id ASC, package_version ASC",
        ))?;
        let rows = stmt.query_map([], |row| {
            Ok(PackageCacheStats {
                package_id: row.get(0)?,
                package_version: row.get(1)?,
                entries: row.get::<_, i64>(2)? as u64,
                payload_bytes: row.get::<_, i64>(3)? as u64,
            })
        })?;

        let mut packages = Vec::new();
        for r in rows {
            packages.push(r?);
        }

        let db_file_bytes = self
            .db_path
            .as_ref()
            .and_then(|p| fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);

        Ok(CacheStats {
            db_path: self.db_path.clone(),
            db_file_bytes,
            total_entries: packages.iter().map(|p| p.entries).sum(),
            total_payload_bytes: packages.iter().map(|p| p.payload_bytes).sum(),
            packages,
        })
    }

    /// Clears all entries from the cache and returns how many there were.
    /// A damaged file is replaced, and a damaged copy kept by [`Self::open_or_recreate`] is deleted.
    /// For `picgrep cache clear` use [`Self::clear_file`], which also handles a file that does not open.
    pub fn clear_all(&self) -> Result<u64, CacheError> {
        let mut conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        let count = count_entries(&conn, None).unwrap_or(0);
        match (delete_all_rows(&conn), &self.db_path) {
            (Err(err), Some(path)) if err.is_damaged() => recover::start_over(&mut conn, path)?,
            (result, _) => result?,
        }
        if let Some(path) = &self.db_path {
            recover::remove_set_aside_copy(path);
        }
        Ok(count)
    }

    /// Clears cached entries belonging to a specific `package_id` and returns how many there were.
    pub fn clear_package(&self, package_id: &str) -> Result<u64, CacheError> {
        let conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        let clear = || {
            let count = count_entries(&conn, Some(package_id))?;
            conn.execute(
                "DELETE FROM inference_cache WHERE package_id = ?1",
                params![package_id],
            )?;
            Ok(count)
        };
        clear().map_err(|e| self.explain_damage(e))
    }

    /// Deletes the results of `package_id` that were saved under another version than `version`, for a
    /// package where those can never be used again. Does nothing while another program is writing.
    pub fn drop_other_versions(&self, package_id: &str, version: &str) -> Result<(), CacheError> {
        // Two ranges, because the index cannot find `<>`.
        const OTHERS: &str = "FROM inference_cache
             WHERE package_id = ?1 AND (package_version < ?2 OR package_version > ?2)";
        let conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        let params = params![package_id, version];
        // A DELETE locks the file even when it finds nothing.
        let has_others: bool = conn.query_row(
            &format!("SELECT EXISTS (SELECT 1 {OTHERS})"),
            params,
            |row| row.get(0),
        )?;
        if has_others {
            conn.busy_timeout(Duration::ZERO)?;
            let _ = conn.execute(&format!("DELETE {OTHERS}"), params);
            conn.busy_timeout(BUSY_TIMEOUT)?;
        }
        Ok(())
    }

    /// Records an observed per-image inference latency (in ms) using an exponential moving average (EMA),
    /// scoped by `(package_id, package_version, provider)` so CPU timings never pollute GPU/DirectML/CoreML plans.
    /// Must ONLY be called on actual inference cache misses (`batch_elapsed_ms / batch_size`).
    pub fn record_timing(
        &self,
        package_id: &str,
        package_version: &str,
        provider: &str,
        per_image_ms: f32,
    ) -> Result<(), CacheError> {
        let conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        write_timing(&conn, package_id, package_version, provider, per_image_ms)
    }

    /// Returns recorded adaptive EMA latencies for a specific `provider` keyed by `(package_id, package_version)`.
    pub fn get_timings_for_provider(
        &self,
        provider: &str,
    ) -> Result<BTreeMap<(String, String), f32>, CacheError> {
        let conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            "SELECT package_id, package_version, ema_ms
             FROM model_timings_v2
             WHERE provider = ?1",
        )?;
        let rows = stmt.query_map(params![provider], |row| {
            Ok((
                (row.get::<_, String>(0)?, row.get::<_, String>(1)?),
                row.get::<_, f64>(2)? as f32,
            ))
        })?;
        let mut map = BTreeMap::new();
        for r in rows {
            let (k, v) = r?;
            map.insert(k, v);
        }
        Ok(map)
    }

    /// Verifies SQLite journal mode (for diagnostics/tests).
    pub fn journal_mode(&self) -> Result<String, CacheError> {
        let conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        let mode: String = conn.query_row("PRAGMA journal_mode;", [], |r| r.get(0))?;
        Ok(mode)
    }
}

/// Tells the user which file is damaged and what to do about it.
fn explain_damage(path: &Path, err: CacheError) -> CacheError {
    if err.is_damaged() {
        CacheError::Damaged {
            path: path.to_path_buf(),
            reason: err.to_string(),
        }
    } else {
        err
    }
}

/// Counts like [`CacheStore::stats`], in one package or in all.
fn count_entries(conn: &Connection, package_id: Option<&str>) -> Result<u64, CacheError> {
    let count: i64 = conn.query_row(
        &format!(
            "SELECT COUNT(*) FROM (SELECT DISTINCT {IMAGE}, package_id, package_version
             FROM inference_cache WHERE ?1 IS NULL OR package_id = ?1)"
        ),
        params![package_id],
        |row| row.get(0),
    )?;
    Ok(count as u64)
}

fn delete_all_rows(conn: &Connection) -> Result<(), CacheError> {
    conn.execute("DELETE FROM inference_cache", [])?;
    conn.execute("DELETE FROM file_stamps", [])?;
    // Only frees disk space, so a busy database is fine here. Damage that only shows up now is not.
    match conn.execute_batch("VACUUM;").map_err(CacheError::from) {
        Err(err) if err.is_damaged() => Err(err),
        _ => Ok(()),
    }
}

/// Waits while another process creates the file. SQLite refuses the switch to WAL at once then, without
/// waiting for the busy timeout.
fn open_connection(path: &Path) -> Result<Connection, CacheError> {
    let start = Instant::now();
    loop {
        match try_open_connection(path) {
            Err(err) if err.is_busy() && start.elapsed() < BUSY_TIMEOUT => {
                thread::sleep(Duration::from_millis(10));
            }
            result => return result,
        }
    }
}

fn try_open_connection(path: &Path) -> Result<Connection, CacheError> {
    let conn = Connection::open(path)?;
    configure_connection(&conn, true)?;
    init_schema(&conn)?;
    Ok(conn)
}

fn memory_connection() -> Result<Connection, CacheError> {
    let conn = Connection::open_in_memory()?;
    configure_connection(&conn, false)?;
    init_schema(&conn)?;
    Ok(conn)
}

fn configure_connection(conn: &Connection, enable_wal: bool) -> Result<(), CacheError> {
    if enable_wal {
        conn.pragma_update(None, "journal_mode", "WAL")?;
    }
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    conn.busy_timeout(BUSY_TIMEOUT)?;
    conn.pragma_update(None, "temp_store", "MEMORY")?;
    Ok(())
}

fn init_schema(conn: &Connection) -> Result<(), CacheError> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS inference_cache (
            blake3_hash TEXT NOT NULL,
            package_id TEXT NOT NULL,
            package_version TEXT NOT NULL,
            conf_floor_bp INTEGER NOT NULL,
            payload BLOB NOT NULL,
            created_at INTEGER NOT NULL,
            PRIMARY KEY (blake3_hash, package_id, package_version, conf_floor_bp)
        );
        CREATE INDEX IF NOT EXISTS idx_cache_package
            ON inference_cache (package_id, package_version);
        CREATE TABLE IF NOT EXISTS model_timings_v2 (
            package_id TEXT NOT NULL,
            package_version TEXT NOT NULL,
            provider TEXT NOT NULL,
            ema_ms REAL NOT NULL,
            samples INTEGER NOT NULL,
            PRIMARY KEY (package_id, package_version, provider)
        );
        CREATE TABLE IF NOT EXISTS file_stamps (
            device INTEGER NOT NULL,
            inode INTEGER NOT NULL,
            size INTEGER NOT NULL,
            modified_ns INTEGER NOT NULL,
            changed_ns INTEGER NOT NULL,
            blake3_hash TEXT NOT NULL,
            PRIMARY KEY (device, inode)
        );",
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use picgrep_core::{BoundingBox, Detection, OcrSpan, SceneTag};

    use super::*;

    fn sample_output(label: &str) -> InferenceOutput {
        InferenceOutput {
            detections: vec![Detection {
                label: label.into(),
                bbox: BoundingBox::new(0.1, 0.2, 0.5, 0.8),
                conf: 0.91,
                attrs: vec!["orange".into()],
            }],
            scene_tags: vec![SceneTag {
                tag: "sharp".into(),
                conf: 0.95,
            }],
            ocr_spans: vec![OcrSpan {
                text: "INV-100".into(),
                bbox: BoundingBox::new(0.05, 0.05, 0.3, 0.1),
                conf: 0.88,
            }],
            embedding: None,
        }
    }

    #[test]
    fn conf_basis_points_conversion() {
        assert_eq!(CacheKey::conf_to_bp(0.35), 3500);
        assert_eq!(CacheKey::conf_to_bp(1.2), 10_000);
        assert_eq!(CacheKey::conf_to_bp(-0.5), 0);
    }

    #[test]
    fn many_processes_can_start_one_new_cache_together() {
        let tmp = tempfile::tempdir().unwrap();
        for round in 0..20 {
            let db = tmp.path().join(format!("{round}.sqlite"));
            let start = Barrier::new(12);
            let open = || {
                start.wait();
                CacheStore::open(&db).map(|_| ()).map_err(|e| e.to_string())
            };
            thread::scope(|scope| {
                let opened: Vec<_> = (0..12).map(|_| scope.spawn(open)).collect();
                for result in opened {
                    assert_eq!(result.join().unwrap(), Ok(()), "round {round}");
                }
            });
        }
    }

    #[test]
    fn wal_mode_put_get_and_persistence() {
        let tmp = tempfile::tempdir().unwrap();
        let db = tmp.path().join("cache.sqlite");
        let key = CacheKey::new("hash_abc", "yolo/coco", "1.0.0", 0.35);
        let expected = sample_output("cat");

        {
            let store = CacheStore::open(&db).unwrap();
            assert_eq!(store.journal_mode().unwrap().to_ascii_lowercase(), "wal");
            assert_eq!(store.get(&key).unwrap(), None);
            store.put(&key, &expected).unwrap();
            assert_eq!(store.get(&key).unwrap(), Some(expected.clone()));
        }

        // Re-open from disk and verify persistence
        let store2 = CacheStore::open(&db).unwrap();
        assert_eq!(store2.get(&key).unwrap(), Some(expected));
    }

    #[test]
    fn version_and_conf_floor_pinning_superset_lookup_and_no_bloat() {
        let store = CacheStore::open_in_memory().unwrap();
        let k_v1 = CacheKey::new("img1", "yolo/coco", "1.0.0", 0.35);
        let k_v2 = CacheKey::new("img1", "yolo/coco", "1.1.0", 0.35);
        let k_high_conf = CacheKey::new("img1", "yolo/coco", "1.0.0", 0.70);
        let k_low_conf = CacheKey::new("img1", "yolo/coco", "1.0.0", 0.05);

        store.put(&k_v1, &sample_output("cat")).unwrap();
        assert!(store.get(&k_v1).unwrap().is_some());
        // Higher threshold (`0.70 >= 0.35`) hits via superset range lookup!
        assert!(store.get(&k_high_conf).unwrap().is_some());
        // Upgraded version ALWAYS misses!
        assert!(store.get(&k_v2).unwrap().is_none());
        // Strictly lower floor (`0.05 < 0.35`) safely misses!
        assert!(store.get(&k_low_conf).unwrap().is_none());

        // Storing the lower floor (`0.05`) prunes the superseded `0.35` row -> zero bloat (still 1 row for v1)!
        store.put(&k_low_conf, &sample_output("cat_full")).unwrap();
        assert_eq!(store.stats().unwrap().total_entries, 1);
        assert_eq!(
            store.get(&k_high_conf).unwrap().unwrap().detections[0].label,
            "cat_full"
        );
        assert_eq!(
            store.get(&k_v1).unwrap().unwrap().detections[0].label,
            "cat_full"
        );
        assert_eq!(
            store.get(&k_low_conf).unwrap().unwrap().detections[0].label,
            "cat_full"
        );

        // Version 1.1.0 stays cleanly isolated
        store.put(&k_v2, &sample_output("dog")).unwrap();
        assert_eq!(store.stats().unwrap().total_entries, 2);
        assert_eq!(
            store.get(&k_v1).unwrap().unwrap().detections[0].label,
            "cat_full"
        );
        assert_eq!(
            store.get(&k_v2).unwrap().unwrap().detections[0].label,
            "dog"
        );
    }

    #[test]
    fn provider_scoped_adaptive_timings_are_isolated() {
        let store = CacheStore::open_in_memory().unwrap();
        store
            .record_timing("yolo/coco", "1.0.0", "cpu", 45.0)
            .unwrap();
        store
            .record_timing("yolo/coco", "1.0.0", "cuda", 4.0)
            .unwrap();

        let cpu_map = store.get_timings_for_provider("cpu").unwrap();
        let cuda_map = store.get_timings_for_provider("cuda").unwrap();
        assert!((cpu_map[&("yolo/coco".into(), "1.0.0".into())] - 45.0).abs() < 0.01);
        assert!((cuda_map[&("yolo/coco".into(), "1.0.0".into())] - 4.0).abs() < 0.01);
    }

    fn set_payload(store: &CacheStore, payload: impl rusqlite::ToSql) {
        let conn = store.conn.lock().unwrap();
        let sql = "UPDATE inference_cache SET payload = ?1";
        assert_eq!(conn.execute(sql, [payload]).unwrap(), 1);
    }

    #[test]
    fn an_unreadable_row_is_a_miss_and_gets_replaced() {
        let store = CacheStore::open_in_memory().unwrap();
        let key = CacheKey::new("h1", "core/quality", "1.0.0", 0.5);
        let huge_size = [0xFF, 0xFF, 0xFF, 0xFF, 0x00].as_slice();
        for payload in [&[0x00, 0x11][..], &[1, 2, 3], &[], huge_size] {
            store.put(&key, &sample_output("old")).unwrap();
            set_payload(&store, payload);
            assert_eq!(store.get(&key).unwrap(), None, "{payload:?}");

            store.put(&key, &sample_output("new")).unwrap();
            assert_eq!(store.get(&key).unwrap(), Some(sample_output("new")));
            assert_eq!(store.stats().unwrap().total_entries, 1);
        }

        set_payload(&store, "text");
        assert_eq!(store.get(&key).unwrap(), None);
    }

    #[test]
    fn a_new_revision_replaces_the_rows_of_the_old_one() {
        let store = CacheStore::open_in_memory().unwrap();
        let key =
            |hash: &str, package: &str, version: &str| CacheKey::new(hash, package, version, 0.35);
        let kept = [
            key("other image", "my/det", "1.0.0+aaa"),
            key("img", "my/other", "1.0.0+aaa"),
            key("img", "my/det", "1.0.1+aaa"),
            key("img", "my/det", "1.0.01"),
        ];
        // The plain version is how releases up to v0.3.6 saved it.
        let outdated = [
            key("img", "my/det", "1.0.0"),
            key("img", "my/det", "1.0.0+aaa"),
        ];
        for k in kept.iter().chain(&outdated) {
            store.put(k, &sample_output("old")).unwrap();
        }
        let current = key("img", "my/det", "1.0.0+bbb");
        assert_eq!(store.get(&current).unwrap(), None);
        store.put(&current, &sample_output("new")).unwrap();

        assert_eq!(store.get(&current).unwrap(), Some(sample_output("new")));
        for k in &kept {
            assert!(store.get(k).unwrap().is_some(), "{k:?}");
        }
        for k in &outdated {
            assert!(store.get(k).unwrap().is_none(), "{k:?}");
        }
    }

    #[test]
    fn stats_and_clear_operations() {
        let tmp = tempfile::tempdir().unwrap();
        let db = tmp.path().join("cache.sqlite");
        let store = CacheStore::open(&db).unwrap();

        store
            .put(
                &CacheKey::new("h1", "core/quality", "1.0.0", 0.5),
                &sample_output("a"),
            )
            .unwrap();
        store
            .put(
                &CacheKey::new("h2", "core/quality", "1.0.0", 0.5),
                &sample_output("b"),
            )
            .unwrap();
        store
            .put(
                &CacheKey::new("h1", "yolo/coco", "1.0.0", 0.35),
                &sample_output("cat"),
            )
            .unwrap();

        let stats = store.stats().unwrap();
        assert_eq!(stats.total_entries, 3);
        assert!(stats.total_payload_bytes > 0);
        assert!(stats.db_file_bytes > 0);
        assert_eq!(stats.packages.len(), 2);
        assert_eq!(stats.packages[0].package_id, "core/quality");
        assert_eq!(stats.packages[0].entries, 2);

        let removed_pkg = store.clear_package("core/quality").unwrap();
        assert_eq!(removed_pkg, 2);
        assert_eq!(store.stats().unwrap().total_entries, 1);

        let removed_all = store.clear_all().unwrap();
        assert_eq!(removed_all, 1);
        assert_eq!(store.stats().unwrap().total_entries, 0);
    }

    #[test]
    fn a_result_saved_under_two_megapixel_limits_counts_once() {
        let store = CacheStore::open_in_memory().unwrap();
        let hashes = [
            "h1",
            "h1:max50mp",
            "h1:max0.5mp",
            "h1:nomax",
            "h2:max50mp",
            "h1:p0a1b",
            "h1:p0a1b:nomax",
        ];
        let fill = || {
            for (hash, package) in hashes.iter().flat_map(|h| [(h, "a/a"), (h, "b/b")]) {
                let key = CacheKey::new(*hash, package, "1.0.0", 0.5);
                store.put(&key, &sample_output("x")).unwrap();
            }
        };
        fill();
        let stats = store.stats().unwrap();
        let entries: Vec<u64> = stats.packages.iter().map(|p| p.entries).collect();
        assert_eq!((entries, stats.total_entries), (vec![3, 3], 6));
        let bytes: u64 = stats.packages.iter().map(|p| p.payload_bytes).sum();
        assert_eq!(stats.total_payload_bytes, bytes);

        assert_eq!(store.clear_package("a/a").unwrap(), 3);
        assert_eq!(store.stats().unwrap().total_entries, 3);
        fill();
        assert_eq!(store.clear_all().unwrap(), 6);
        assert!(store.stats().unwrap().packages.is_empty());
    }

    #[test]
    fn other_versions_of_one_package_are_dropped_unless_the_file_is_busy() {
        let tmp = tempfile::tempdir().unwrap();
        let db = tmp.path().join("cache.sqlite");
        let store = CacheStore::open(&db).unwrap();
        for version in ["1", "1-max100mp", "r1-1", "s"] {
            for package in ["a/a", "a/b"] {
                let key = CacheKey::new("h1", package, version, 0.0);
                store.put(&key, &sample_output("x")).unwrap();
            }
        }
        let versions = |package: &str| {
            let stats = store.stats().unwrap().packages.into_iter();
            let of_package = stats.filter(|p| p.package_id == package);
            of_package.map(|p| p.package_version).collect::<Vec<_>>()
        };

        let other = Connection::open(&db).unwrap();
        other.execute_batch("BEGIN IMMEDIATE").unwrap();
        store.drop_other_versions("a/a", "r1-1").unwrap();
        assert_eq!(versions("a/a").len(), 4);
        other.execute_batch("COMMIT").unwrap();

        store.drop_other_versions("a/a", "r1-1").unwrap();
        assert_eq!(versions("a/a"), ["r1-1"]);
        assert_eq!(versions("a/b").len(), 4);
    }

    #[test]
    fn concurrent_reads_and_writes_under_wal() {
        let tmp = tempfile::tempdir().unwrap();
        let db = tmp.path().join("cache.sqlite");
        let store = Arc::new(CacheStore::open(&db).unwrap());

        let mut handles = Vec::new();
        for t in 0..8 {
            let s = Arc::clone(&store);
            handles.push(thread::spawn(move || {
                for i in 0..25 {
                    let key = CacheKey::new(format!("h_{t}_{i}"), "yolo/coco", "1.0.0", 0.35);
                    let out = sample_output(&format!("cls_{t}_{i}"));
                    s.put(&key, &out).unwrap();
                    let got = s.get(&key).unwrap().unwrap();
                    assert_eq!(got, out);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(store.stats().unwrap().total_entries, 200);
    }
}
