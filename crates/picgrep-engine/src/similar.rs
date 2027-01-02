//! Visual similarity search (`--similar <image>`), ranked by a small colour and layout fingerprint.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use picgrep_cache::{CacheKey, CacheStore, Payload};
use picgrep_core::{InferenceOutput, PicgrepPaths, PIPELINE_REV};
use picgrep_runners::decode::{decode_image_bytes_with_limit, jpeg_is_truncated};
use picgrep_runners::{compute_visual_embedding, cosine_similarity, RunnerError};
use rayon::prelude::*;

use crate::discover::{self, Chunks};
use crate::rank::rank_records;
use crate::result_cache::{FileToSearch, NewStamp, ResultCache};
use crate::source::{PixelPool, SourceImage};
use crate::{
    warn_skipped, warn_truncated, EngineError, MatchRecord, SearchEngine, SearchInput,
    SearchOptions, Warnings,
};

const PACKAGE_ID: &str = "builtin/similarity";

/// Raise the `1` whenever `compute_visual_embedding` changes its result.
fn cache_version() -> String {
    format!("r{PIPELINE_REV}-1")
}

/// The key includes the megapixel limit, because a saved fingerprint skips the decoding that would enforce it.
pub(crate) fn cache_key(blake3_hash: &str, max_megapixels: Option<f64>) -> CacheKey {
    let image = match max_megapixels {
        Some(limit) if limit > 0.0 => format!("{blake3_hash}:max{limit}mp"),
        _ => format!("{blake3_hash}:nomax"),
    };
    CacheKey::new(image, PACKAGE_ID, cache_version(), 0.0)
}

/// Removes the fingerprints of an older picgrep. Saving a new one does not replace them, because up to
/// v0.3.6 the megapixel limit was part of their version.
pub(crate) fn drop_outdated(cache: &ResultCache) {
    cache.drop_other_versions(PACKAGE_ID, &cache_version());
}

/// The value for [`SearchOptions::similarity_ref`]. A cut JPEG is reported to `warnings`, because a reference that
/// misses a part changes every score.
pub fn reference_embedding(
    path: &Path,
    max_megapixels: Option<f64>,
    warnings: &Warnings,
) -> Result<Vec<f32>, RunnerError> {
    let bytes = fs::read(path).map_err(|e| RunnerError::ImageDecode {
        path: path.to_path_buf(),
        reason: e.to_string(),
    })?;
    let image = decode_image_bytes_with_limit(path, &bytes, max_megapixels)?;
    if jpeg_is_truncated(&bytes) {
        warn_truncated(warnings, path);
    }
    Ok(compute_visual_embedding(&image))
}

impl SearchEngine {
    /// Creates an engine for [`SearchEngine::execute_similarity_only`], which needs no models.
    /// It works without the cache file if that cannot be opened.
    pub fn for_similarity(paths: &PicgrepPaths, no_cache: bool) -> Result<Self, EngineError> {
        let saved = (!no_cache).then(|| CacheStore::open_or_recreate(&paths.cache_db()).ok());
        let cache = match saved.flatten() {
            Some(cache) => cache,
            None => CacheStore::open_in_memory()?,
        };
        Ok(Self::with_runners(
            Vec::new(),
            BTreeMap::new(),
            Arc::new(cache),
        ))
    }

    /// Standalone visual similarity search (`--similar <image>` without a DSL filter):
    /// walks `input`, decodes images with the megapixel guard, scores every valid image against
    /// `ref_embedding` via cosine similarity, and returns all scored `MatchRecord`s sorted descending.
    pub fn execute_similarity_only(
        &self,
        ref_embedding: &[f32],
        input: SearchInput,
        opts: &SearchOptions,
    ) -> Result<(Vec<MatchRecord>, u64, u64), EngineError> {
        let (rx, walker_handle) = discover::spawn(input, opts)?;
        let cache = ResultCache::new(&self.cache, opts);
        let pool = PixelPool::default();
        let mut total_scanned = 0u64;
        let corrupt_skipped = AtomicU64::new(0);
        let mut records: Vec<MatchRecord> = Vec::new();

        let chunks = (opts.limit != Some(0)).then(|| Chunks::new(rx, opts));
        for batch_paths in chunks.into_iter().flatten() {
            total_scanned += batch_paths.len() as u64;
            let files = cache.look_up(batch_paths, |hash| {
                vec![cache_key(hash, opts.max_megapixels)]
            });
            let scored: Vec<_> = files
                .into_par_iter()
                .map(|file| {
                    opts.check_cancelled()?;
                    let scored = score_file(file, &cache, &pool, ref_embedding, opts);
                    if scored.is_none() {
                        corrupt_skipped.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(scored)
                })
                .collect::<Result<_, EngineError>>()?;
            let (found, stamps): (Vec<_>, Vec<_>) = scored.into_iter().flatten().unzip();
            records.extend(found);
            cache.flush(&stamps.into_iter().flatten().collect::<Vec<_>>());
        }

        discover::finish(walker_handle)?;
        opts.check_cancelled()?;
        drop_outdated(&cache);

        rank_records(&mut records, usize::MAX);

        Ok((
            records,
            total_scanned,
            corrupt_skipped.load(Ordering::Relaxed),
        ))
    }
}

/// Returns `None`, after a warning, for a file that cannot be read or decoded.
fn score_file(
    file: FileToSearch,
    cache: &ResultCache,
    pool: &PixelPool,
    ref_embedding: &[f32],
    opts: &SearchOptions,
) -> Option<(MatchRecord, Option<NewStamp>)> {
    let path = file.path.as_path();
    let (known_hash, fetched) = match file.known {
        Some(known) => (Some(known.blake3_hash), known.payloads),
        None => (None, Vec::new()),
    };
    let max_megapixels = opts.max_megapixels;
    let mut source = SourceImage::open(pool, path, known_hash, file.stamp, max_megapixels)
        .map_err(|err| warn_skipped(&opts.warnings, path, &err))
        .ok()?;
    let embedding = visual_embedding(cache, &mut source, &fetched, max_megapixels)
        .map_err(|err| warn_skipped(&opts.warnings, path, &err))
        .ok()?;
    if source.is_truncated() {
        warn_truncated(&opts.warnings, path);
    }
    let record = MatchRecord {
        path: path.to_path_buf(),
        blake3: source.blake3().to_string(),
        similarity_score: Some(cosine_similarity(ref_embedding, &embedding)),
        matched_boxes: Vec::new(),
        outputs: BTreeMap::new(),
    };
    Some((record, source.new_stamp()))
}

/// Uses the cached fingerprint of an image if there is one.
pub(crate) fn visual_embedding(
    cache: &ResultCache,
    source: &mut SourceImage,
    fetched: &[Option<Payload>],
    max_megapixels: Option<f64>,
) -> Result<Vec<f32>, RunnerError> {
    let key = cache_key(source.blake3(), max_megapixels);
    let cached = cache.get(std::slice::from_ref(&key), fetched);
    if let Some(embedding) = cached.and_then(|output| output.embedding) {
        return Ok(embedding);
    }
    let output = InferenceOutput {
        embedding: Some(compute_visual_embedding(source.decoded()?)),
        ..Default::default()
    };
    cache.save_if_free(key, &output);
    Ok(output.embedding.unwrap_or_default())
}
