//! Groups cache reads and writes, so that parallel workers do not queue for the one connection.

use std::sync::atomic::Ordering;
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};

use picgrep_core::InferenceOutput;
use rusqlite::Connection;

use crate::rows::{decode_payload, encode_payload, find_payload, write_payload, write_timing};
use crate::stamp::{find_hash, write_stamp};
use crate::{CacheError, CacheKey, CacheStore, FileStamp, BUSY_TIMEOUT};

/// Finished results wait at most this long for the next write, so slow models are saved at once.
const WRITE_INTERVAL: Duration = Duration::from_millis(50);

/// A cached result that has been fetched but not decompressed yet.
pub struct Payload(Vec<u8>);

/// What the cache knows about an unchanged file.
pub struct KnownFile {
    pub blake3_hash: String,
    /// One entry per requested key; `None` where nothing usable is cached.
    pub payloads: Vec<Option<Payload>>,
}

struct Finished {
    key: CacheKey,
    payload: Vec<u8>,
    timing: Option<(String, f32)>,
}

pub(crate) struct WriteQueue {
    finished: Vec<Finished>,
    /// Cheap to compute again, so these never wait for another program to release the cache.
    optional: Vec<Finished>,
    last_write: Option<Instant>,
}

impl WriteQueue {
    pub(crate) const fn new() -> Self {
        Self {
            finished: Vec::new(),
            optional: Vec::new(),
            last_write: None,
        }
    }
}

impl CacheStore {
    /// Looks up many files in one read transaction. `keys` lists the entries wanted for a hash.
    pub fn known_files(
        &self,
        stamps: &[Option<FileStamp>],
        keys: impl Fn(&str) -> Vec<CacheKey>,
    ) -> Result<Vec<Option<KnownFile>>, CacheError> {
        let conn = lock(&self.conn)?;
        let tx = conn.unchecked_transaction()?;
        let look_up = |stamp: &FileStamp| -> Result<Option<KnownFile>, CacheError> {
            let Some(blake3_hash) = find_hash(&tx, stamp)? else {
                return Ok(None);
            };
            let payloads = keys(&blake3_hash)
                .iter()
                .map(|key| Ok(find_payload(&tx, key)?.map(Payload)))
                .collect::<Result<_, CacheError>>()?;
            Ok(Some(KnownFile {
                blake3_hash,
                payloads,
            }))
        };
        stamps
            .iter()
            .map(|stamp| stamp.as_ref().map_or(Ok(None), look_up))
            .collect()
    }

    /// Decompresses a fetched result and counts it as a cache hit.
    pub fn open_payload(&self, payload: &Payload) -> Result<InferenceOutput, CacheError> {
        let output = decode_payload(&payload.0)?;
        self.hits.fetch_add(1, Ordering::Relaxed);
        Ok(output)
    }

    /// Saves a new result soon, with its `(provider, ms per image)` if a model produced it.
    /// Call [`CacheStore::flush`] when done.
    pub fn put_soon(
        &self,
        key: CacheKey,
        output: &InferenceOutput,
        timing: Option<(&str, f32)>,
    ) -> Result<(), CacheError> {
        let finished = Finished {
            key,
            payload: encode_payload(output)?,
            timing: timing.map(|(provider, ms)| (provider.to_string(), ms)),
        };
        let mut queue = lock(&self.queue)?;
        queue.finished.push(finished);
        if queue
            .last_write
            .is_some_and(|t| t.elapsed() < WRITE_INTERVAL)
        {
            return Ok(());
        }
        // If another worker holds the connection, a later call or the flush writes this one.
        let mut conn = match self.conn.try_lock() {
            Ok(conn) => conn,
            Err(TryLockError::WouldBlock) => return Ok(()),
            Err(TryLockError::Poisoned(_)) => return Err(CacheError::LockPoisoned),
        };
        queue.last_write = Some(Instant::now());
        let batch = std::mem::take(&mut queue.finished);
        drop(queue);
        write_batch(&mut conn, &batch, &[])
    }

    /// Saves a result that is cheap to compute again. The next [`CacheStore::flush`] writes it,
    /// or drops it if another program is writing to the cache.
    pub fn put_if_free(&self, key: CacheKey, output: &InferenceOutput) -> Result<(), CacheError> {
        let finished = Finished {
            key,
            payload: encode_payload(output)?,
            timing: None,
        };
        lock(&self.queue)?.optional.push(finished);
        Ok(())
    }

    /// Writes every waiting result, along with the hashes of files that had to be read.
    pub fn flush(&self, stamps: &[(FileStamp, String)]) -> Result<(), CacheError> {
        let (finished, optional) = {
            let mut queue = lock(&self.queue)?;
            (
                std::mem::take(&mut queue.finished),
                std::mem::take(&mut queue.optional),
            )
        };
        let mut conn = lock(&self.conn)?;
        if !finished.is_empty() {
            write_batch(&mut conn, &finished, &[])?;
        }
        if !optional.is_empty() || !stamps.is_empty() {
            conn.busy_timeout(Duration::ZERO)?;
            // Without these the next search only has to read or decode the files again.
            let _ = write_batch(&mut conn, &optional, stamps);
            conn.busy_timeout(BUSY_TIMEOUT)?;
        }
        Ok(())
    }
}

fn lock<T>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>, CacheError> {
    mutex.lock().map_err(|_| CacheError::LockPoisoned)
}

fn write_batch(
    conn: &mut Connection,
    batch: &[Finished],
    stamps: &[(FileStamp, String)],
) -> Result<(), CacheError> {
    let tx = conn.transaction()?;
    for item in batch {
        write_payload(&tx, &item.key, &item.payload)?;
        if let Some((provider, ms)) = &item.timing {
            let key = &item.key;
            write_timing(&tx, &key.package_id, &key.package_version, provider, *ms)?;
        }
    }
    for (stamp, blake3_hash) in stamps {
        write_stamp(&tx, stamp, blake3_hash)?;
    }
    tx.commit()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use picgrep_core::SceneTag;

    use super::*;

    fn tagged(tag: &str) -> InferenceOutput {
        InferenceOutput {
            scene_tags: vec![SceneTag {
                tag: tag.into(),
                conf: 0.9,
            }],
            ..Default::default()
        }
    }

    #[test]
    fn queued_results_are_all_saved_by_the_flush() {
        let store = CacheStore::open_in_memory().unwrap();
        let key = |i: usize| CacheKey::new(format!("hash{i}"), "core/quality", "1.0.0", 0.5);
        std::thread::scope(|scope| {
            for worker in 0..8 {
                let store = &store;
                scope.spawn(move || {
                    for i in (worker..400).step_by(8) {
                        let output = tagged(&i.to_string());
                        store.put_soon(key(i), &output, Some(("cpu", 4.0))).unwrap();
                    }
                });
            }
        });
        store.flush(&[]).unwrap();
        for i in 0..400 {
            assert_eq!(store.get(&key(i)).unwrap(), Some(tagged(&i.to_string())));
        }
        let timings = store.get_timings_for_provider("cpu").unwrap();
        assert_eq!(timings.values().copied().collect::<Vec<_>>(), [4.0]);
    }

    #[test]
    fn optional_results_are_saved_but_never_wait_for_another_writer() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("cache.sqlite");
        let store = CacheStore::open(&path).unwrap();
        let key = |i: usize| CacheKey::new(format!("hash{i}"), "builtin/similarity", "1", 0.0);
        let put = |i| store.put_if_free(key(i), &tagged("x")).unwrap();

        let other = Connection::open(&path).unwrap();
        other.execute_batch("BEGIN IMMEDIATE").unwrap();
        let start = Instant::now();
        (0..20).for_each(put);
        store.flush(&[]).unwrap();
        assert!(start.elapsed() < BUSY_TIMEOUT / 2);
        other.execute_batch("ROLLBACK").unwrap();
        assert_eq!(store.stats().unwrap().total_entries, 0);

        (0..20).for_each(put);
        store.flush(&[]).unwrap();
        assert_eq!(store.stats().unwrap().total_entries, 20);
    }

    #[test]
    fn a_slow_result_is_saved_without_waiting_for_the_flush() {
        let store = CacheStore::open_in_memory().unwrap();
        for hash in ["a", "b"] {
            let key = CacheKey::new(hash, "ocr/rapid", "1.0.0", 0.5);
            store
                .put_soon(key.clone(), &tagged(hash), Some(("cpu", 900.0)))
                .unwrap();
            assert_eq!(store.get(&key).unwrap(), Some(tagged(hash)));
            std::thread::sleep(WRITE_INTERVAL);
        }
    }
}
