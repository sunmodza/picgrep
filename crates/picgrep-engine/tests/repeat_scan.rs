//! A repeat search may skip reading unchanged files, but must notice every changed one.
//! Windows offers no change time, so a file gets no stamp there and is read every time.

use std::collections::BTreeMap;
use std::fs::{self, File, FileTimes};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::sleep;
use std::time::Duration;

use picgrep_cache::{CacheStore, FileStamp};
use picgrep_core::Manifest;
use picgrep_engine::{RunSummary, SearchEngine, SearchInput, SearchOptions};
use picgrep_runners::{QualityRunner, Runner};

/// Longer than the period during which a freshly written file gets no stamp.
const SETTLED: Duration = Duration::from_millis(if cfg!(unix) { 2100 } else { 0 });
const FLAT: [u8; 3] = [100, 100, 100];

fn engine(db: &Path) -> SearchEngine {
    let manifest: Manifest = serde_json::from_value(serde_json::json!({
        "id": "core/quality", "version": "1.0.0", "license": "MIT", "role": "classifier",
        "cost": "very_low", "runner": "builtin/quality", "default_conf": 0.5,
        "tags": ["blur", "sharp", "dark"],
    }))
    .unwrap();
    let runner: Arc<dyn Runner> = Arc::new(QualityRunner::new("core/quality"));
    let runners = BTreeMap::from([("core/quality".to_string(), runner)]);
    let cache = Arc::new(CacheStore::open(db).unwrap());
    SearchEngine::with_runners(vec![manifest], runners, cache)
}

fn search_blur(db: &Path, image: &Path) -> (Vec<PathBuf>, RunSummary) {
    let mut found = Vec::new();
    let summary = engine(db)
        .execute(
            "blur",
            SearchInput::StdinPaths(vec![image.to_path_buf()]),
            &SearchOptions::default(),
            |m| found.push(m.path.clone()),
        )
        .unwrap();
    (found, summary)
}

/// BMP is uncompressed, so every image of one size has the same file size.
fn write_bmp(path: &Path, pixel: impl Fn(u32, u32) -> [u8; 3]) {
    image::RgbImage::from_fn(64, 64, |x, y| image::Rgb(pixel(x, y)))
        .save(path)
        .unwrap();
}

fn checkerboard(x: u32, y: u32) -> [u8; 3] {
    [if (x / 4 + y / 4).is_multiple_of(2) {
        255
    } else {
        0
    }; 3]
}

#[test]
fn an_edit_that_keeps_size_and_modified_time_is_noticed() {
    let tmp = tempfile::tempdir().unwrap();
    let (db, image) = (tmp.path().join("c.sqlite"), tmp.path().join("a.bmp"));
    write_bmp(&image, |_, _| FLAT);
    let before = fs::metadata(&image).unwrap();
    sleep(SETTLED);
    assert_eq!(search_blur(&db, &image).0, vec![image.clone()]);

    write_bmp(&image, checkerboard);
    let times = FileTimes::new().set_modified(before.modified().unwrap());
    let file = File::options().write(true).open(&image).unwrap();
    file.set_times(times).unwrap();
    let after = fs::metadata(&image).unwrap();
    assert_eq!(after.len(), before.len());
    assert_eq!(after.modified().unwrap(), before.modified().unwrap());
    sleep(SETTLED);
    assert_eq!(FileStamp::from_metadata(&after).is_some(), cfg!(unix));

    let (found, summary) = search_blur(&db, &image);
    assert!(found.is_empty());
    assert_eq!(summary.cache_misses, 1);
}

#[cfg(unix)]
#[test]
fn an_unchanged_file_is_found_by_its_stamp_and_gives_the_same_result() {
    let tmp = tempfile::tempdir().unwrap();
    let (db, image) = (tmp.path().join("c.sqlite"), tmp.path().join("a.bmp"));
    write_bmp(&image, |_, _| FLAT);
    sleep(SETTLED);
    let first = search_blur(&db, &image);

    let stamp = FileStamp::from_metadata(&fs::metadata(&image).unwrap()).unwrap();
    let store = CacheStore::open(&db).unwrap();
    let hash = blake3::hash(&fs::read(&image).unwrap())
        .to_hex()
        .to_string();
    assert_eq!(store.hash_for_stamp(&stamp).unwrap(), Some(hash));

    let second = search_blur(&db, &image);
    assert_eq!(second.0, first.0);
    assert_eq!((second.1.cache_hits, second.1.cache_misses), (1, 0));

    store.clear_all().unwrap();
    assert_eq!(store.hash_for_stamp(&stamp).unwrap(), None);
}

#[test]
fn an_unchanged_file_gives_the_same_result_from_the_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let (db, image) = (tmp.path().join("c.sqlite"), tmp.path().join("a.bmp"));
    write_bmp(&image, |_, _| FLAT);
    let first = search_blur(&db, &image);
    let second = search_blur(&db, &image);
    assert_eq!(first.0, std::slice::from_ref(&image));
    assert_eq!(second.0, first.0);
    assert_eq!((second.1.cache_hits, second.1.cache_misses), (1, 0));
}

#[test]
fn a_file_written_moments_ago_gets_no_stamp() {
    let tmp = tempfile::tempdir().unwrap();
    let image = tmp.path().join("a.bmp");
    write_bmp(&image, |_, _| FLAT);
    assert_eq!(
        FileStamp::from_metadata(&fs::metadata(&image).unwrap()),
        None
    );
}

#[cfg(unix)]
#[test]
fn a_stale_stamp_never_caches_new_pixels_under_the_old_hash() {
    let tmp = tempfile::tempdir().unwrap();
    let (db, image) = (tmp.path().join("c.sqlite"), tmp.path().join("a.bmp"));
    write_bmp(&image, |_, _| FLAT);
    sleep(SETTLED);
    let stamp = FileStamp::from_metadata(&fs::metadata(&image).unwrap()).unwrap();
    let store = CacheStore::open(&db).unwrap();
    store
        .flush(&[(stamp, "hash of an earlier version".into())])
        .unwrap();

    let (found, summary) = search_blur(&db, &image);
    assert!(found.is_empty());
    assert_eq!(summary.corrupt_skipped, 1);
    assert_eq!(store.stats().unwrap().total_entries, 0);
}

#[cfg(unix)]
#[test]
fn a_damaged_result_of_a_known_file_is_computed_again() {
    let tmp = tempfile::tempdir().unwrap();
    let (db, image) = (tmp.path().join("c.sqlite"), tmp.path().join("a.bmp"));
    write_bmp(&image, |_, _| FLAT);
    sleep(SETTLED);
    let first = search_blur(&db, &image);
    rusqlite::Connection::open(&db)
        .unwrap()
        .execute("UPDATE inference_cache SET payload = x'0011'", [])
        .unwrap();
    for misses in [1, 0] {
        let (found, summary) = search_blur(&db, &image);
        assert_eq!(found, first.0);
        assert_eq!(summary.cache_misses, misses);
    }
}
