//! A repeat `--similar` search reuses saved fingerprints and must rank exactly as the first did.

use std::fs;
use std::path::{Path, PathBuf};

use picgrep_cache::{CacheKey, CacheStore};
use picgrep_core::PicgrepPaths;
use picgrep_engine::{SearchEngine, SearchInput, SearchOptions};
use picgrep_runners::{compute_visual_embedding, decode_image_file};

fn write_image(path: &Path, seed: u32) {
    let pixel = |x: u32, y: u32| image::Rgb([(x * seed) as u8, (y * 3) as u8, (seed * 40) as u8]);
    image::RgbImage::from_fn(200, 150, pixel)
        .save(path)
        .unwrap();
}

fn rank(paths: &PicgrepPaths, photos: &Path, no_cache: bool) -> Vec<(PathBuf, u32)> {
    rank_under(paths, photos, no_cache, 100.0)
}

fn rank_under(
    paths: &PicgrepPaths,
    photos: &Path,
    no_cache: bool,
    max_megapixels: f64,
) -> Vec<(PathBuf, u32)> {
    let reference = decode_image_file(&photos.join("1.png")).unwrap();
    let engine = SearchEngine::for_similarity(paths, no_cache).unwrap();
    let opts = SearchOptions {
        no_cache,
        max_megapixels: Some(max_megapixels),
        ..Default::default()
    };
    let input = SearchInput::Paths(vec![photos.to_path_buf()]);
    let (records, ..) = engine
        .execute_similarity_only(&compute_visual_embedding(&reference), input, &opts)
        .unwrap();
    let scored = records.into_iter();
    scored
        .map(|r| (r.path, r.similarity_score.unwrap().to_bits()))
        .collect()
}

#[test]
fn a_saved_fingerprint_does_not_bypass_a_lower_megapixel_limit() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = PicgrepPaths::from_root(tmp.path().join("home"));
    let photo = tmp.path().join("1.png");
    write_image(&photo, 1); // 0.03 megapixels
    let reference = compute_visual_embedding(&decode_image_file(&photo).unwrap());
    let engine = SearchEngine::for_similarity(&paths, false).unwrap();
    let search = |max_megapixels| {
        let opts = SearchOptions {
            max_megapixels,
            ..Default::default()
        };
        let input = SearchInput::Paths(vec![photo.clone()]);
        let (records, _, skipped) = engine
            .execute_similarity_only(&reference, input, &opts)
            .unwrap();
        (records.len(), skipped)
    };
    for _ in 0..2 {
        assert_eq!(search(None), (1, 0));
        assert_eq!(search(Some(0.01)), (0, 1));
        assert_eq!(search(Some(1.0)), (1, 0));
    }
}

#[test]
fn saved_fingerprints_give_the_same_scores_and_follow_edits() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = PicgrepPaths::from_root(tmp.path().join("home"));
    let photos = tmp.path().join("photos");
    fs::create_dir(&photos).unwrap();
    for i in 1..=5 {
        write_image(&photos.join(format!("{i}.png")), i);
    }

    let uncached = rank(&paths, &photos, true);
    assert_eq!(uncached.len(), 5);
    assert!(!paths.cache_db().exists());

    assert_eq!(rank(&paths, &photos, false), uncached);
    let saved = || {
        let store = CacheStore::open(&paths.cache_db()).unwrap();
        store.stats().unwrap().total_entries
    };
    assert_eq!(saved(), 5);
    assert_eq!(rank(&paths, &photos, false), uncached);
    assert_eq!(saved(), 5);
    // The same photos under another megapixel limit are not five more.
    assert_eq!(rank_under(&paths, &photos, false, 50.0), uncached);
    assert_eq!(saved(), 5);

    // No search can use the fingerprints of v0.3.6, so the next one removes them.
    for version in ["1", "1-max100mp"] {
        let store = CacheStore::open(&paths.cache_db()).unwrap();
        let old = CacheKey::new("hash", "builtin/similarity", version, 0.0);
        store.put(&old, &Default::default()).unwrap();
    }
    assert_eq!(saved(), 7);
    assert_eq!(rank(&paths, &photos, false), uncached);
    assert_eq!(saved(), 5);

    write_image(&photos.join("5.png"), 1);
    let edited = rank(&paths, &photos, false);
    assert_ne!(edited, uncached);
    assert_eq!(edited, rank(&paths, &photos, true));
}
