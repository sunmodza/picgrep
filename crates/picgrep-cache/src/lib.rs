//! Version-pinned local inference cache (`~/.picgrep/cache.sqlite`) using SQLite WAL + LZ4-compressed postcard blobs.

mod stamp;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

pub use picgrep_core::InferenceOutput;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
pub use stamp::FileStamp;
use thiserror::Error;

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
}

/// Composite cache key pinned to file content hash, package ID/version, and confidence floor.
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
    db_path: Option<PathBuf>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl CacheStore {
    /// Opens (or creates) the SQLite WAL cache at `path`.
    pub fn open(path: &Path) -> Result<Self, CacheError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        configure_connection(&conn, true)?;
        init_schema(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
            db_path: Some(path.to_path_buf()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    /// Opens an ephemeral in-memory cache store (useful for `--no-cache` or tests).
    pub fn open_in_memory() -> Result<Self, CacheError> {
        let conn = Connection::open_in_memory()?;
        configure_connection(&conn, false)?;
        init_schema(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
            db_path: None,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    /// Looks up a cached `InferenceOutput` for `(blake3_hash, package_id, package_version)`
    /// using superset floor semantics (`conf_floor_bp <= requested`).
    /// For example, an entry cached at `0.05` satisfies queries needing `0.15` or `0.80` with 0 misses,
    /// while an entry cached at `0.35` safely misses a query needing `0.15`.
    pub fn get(&self, key: &CacheKey) -> Result<Option<InferenceOutput>, CacheError> {
        let conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        let blob: Option<Vec<u8>> = conn
            .prepare_cached(
                "SELECT payload FROM inference_cache
                 WHERE blake3_hash = ?1
                   AND package_id = ?2
                   AND package_version = ?3
                   AND conf_floor_bp <= ?4
                 ORDER BY conf_floor_bp DESC
                 LIMIT 1",
            )?
            .query_row(
                params![
                    key.blake3_hash,
                    key.package_id,
                    key.package_version,
                    key.conf_floor_bp
                ],
                |row| row.get(0),
            )
            .optional()?;

        match blob {
            Some(compressed) => {
                let raw = lz4_flex::decompress_size_prepended(&compressed)
                    .map_err(|e| CacheError::Decompress(e.to_string()))?;
                let output: InferenceOutput = postcard::from_bytes(&raw)?;
                self.hits.fetch_add(1, Ordering::Relaxed);
                Ok(Some(output))
            }
            None => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                Ok(None)
            }
        }
    }

    /// Inserts or replaces an `InferenceOutput` in the cache, pruning any redundant higher-floor
    /// rows for the same `(blake3_hash, package_id, package_version)` so the DB never bloats
    /// with duplicate entries when a lower confidence floor is requested.
    pub fn put(&self, key: &CacheKey, output: &InferenceOutput) -> Result<(), CacheError> {
        let raw = postcard::to_allocvec(output)?;
        let compressed = lz4_flex::compress_prepend_size(&raw);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        let mut conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM inference_cache
             WHERE blake3_hash = ?1
               AND package_id = ?2
               AND package_version = ?3
               AND conf_floor_bp >= ?4",
            params![
                key.blake3_hash,
                key.package_id,
                key.package_version,
                key.conf_floor_bp
            ],
        )?;
        tx.execute(
            "INSERT OR REPLACE INTO inference_cache
             (blake3_hash, package_id, package_version, conf_floor_bp, payload, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                key.blake3_hash,
                key.package_id,
                key.package_version,
                key.conf_floor_bp,
                compressed,
                now
            ],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Computes aggregate and per-package cache statistics.
    pub fn stats(&self) -> Result<CacheStats, CacheError> {
        let conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        let (total_entries, total_payload_bytes): (i64, i64) = conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(LENGTH(payload)), 0) FROM inference_cache",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;

        let mut stmt = conn.prepare(
            "SELECT package_id, package_version, COUNT(*), COALESCE(SUM(LENGTH(payload)), 0)
             FROM inference_cache
             GROUP BY package_id, package_version
             ORDER BY package_id ASC, package_version ASC",
        )?;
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
            total_entries: total_entries as u64,
            total_payload_bytes: total_payload_bytes as u64,
            packages,
        })
    }

    /// Clears all entries from the cache and returns the number of deleted rows.
    pub fn clear_all(&self) -> Result<u64, CacheError> {
        let conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        let deleted = conn.execute("DELETE FROM inference_cache", [])?;
        conn.execute("DELETE FROM file_stamps", [])?;
        let _ = conn.execute_batch("VACUUM;");
        Ok(deleted as u64)
    }

    /// Clears cached entries belonging to a specific `package_id` and returns deleted rows.
    pub fn clear_package(&self, package_id: &str) -> Result<u64, CacheError> {
        let conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        let deleted = conn.execute(
            "DELETE FROM inference_cache WHERE package_id = ?1",
            params![package_id],
        )?;
        Ok(deleted as u64)
    }

    /// Returns `(hits, misses)` recorded during this `CacheStore` instance's lifetime.
    pub fn session_counters(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }

    /// Resets session hit/miss counters.
    pub fn reset_session_counters(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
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
        let ms = per_image_ms.max(0.01) as f64;
        let conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        let existing: Option<(f64, i64)> = conn
            .query_row(
                "SELECT ema_ms, samples FROM model_timings_v2
                 WHERE package_id = ?1 AND package_version = ?2 AND provider = ?3",
                params![package_id, package_version, provider],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;

        let (new_ema, new_samples) = match existing {
            Some((prev, n)) => (prev * 0.8 + ms * 0.2, n + 1),
            None => (ms, 1),
        };
        conn.execute(
            "INSERT OR REPLACE INTO model_timings_v2 (package_id, package_version, provider, ema_ms, samples)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![package_id, package_version, provider, new_ema, new_samples],
        )?;
        Ok(())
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

fn configure_connection(conn: &Connection, enable_wal: bool) -> Result<(), CacheError> {
    if enable_wal {
        conn.pragma_update(None, "journal_mode", "WAL")?;
    }
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    conn.pragma_update(None, "busy_timeout", 5000)?;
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
    use std::sync::Arc;
    use std::thread;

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
            assert_eq!(store.session_counters(), (1, 1));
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
