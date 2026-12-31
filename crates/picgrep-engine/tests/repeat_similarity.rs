//! A repeat `--similar` search reuses saved fingerprints and must rank exactly as the first did.

use std::fs;
use std::path::{Path, PathBuf};

use picgrep_cache::CacheStore;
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
    let reference = decode_image_file(&photos.join("1.png")).unwrap();
    let engine = SearchEngine::for_similarity(paths, no_cache).unwrap();
    let opts = SearchOptions {
        no_cache,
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

    write_image(&photos.join("5.png"), 1);
    let edited = rank(&paths, &photos, false);
    assert_ne!(edited, uncached);
    assert_eq!(edited, rank(&paths, &photos, true));
}
