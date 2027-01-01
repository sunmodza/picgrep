//! Visual similarity search (`--similar <image>`), ranked by a small colour and layout fingerprint.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use picgrep_cache::{CacheError, CacheKey, CacheStore, Payload};
use picgrep_core::{InferenceOutput, PicgrepPaths};
use picgrep_runners::{compute_visual_embedding, cosine_similarity, RunnerError};
use rayon::prelude::*;

use crate::discover::{self, Chunks};
use crate::source::{PixelPool, SourceImage};
use crate::{
    EngineError, FileToSearch, MatchRecord, NewStamp, SearchEngine, SearchInput, SearchOptions,
};

/// Raise the version whenever `compute_visual_embedding` changes its result. The key includes the
/// megapixel limit, because a saved fingerprint skips the decoding that would enforce it.
pub(crate) fn cache_key(blake3_hash: &str, max_megapixels: Option<f64>) -> CacheKey {
    let version = match max_megapixels {
        Some(limit) if limit > 0.0 => format!("1-max{limit}mp"),
        _ => "1".to_string(),
    };
    CacheKey::new(blake3_hash, "builtin/similarity", version, 0.0)
}

impl SearchEngine {
    /// Creates an engine for [`SearchEngine::execute_similarity_only`], which needs no models.
    /// It works without the cache file if that cannot be opened.
    pub fn for_similarity(paths: &PicgrepPaths, no_cache: bool) -> Result<Self, EngineError> {
        let saved = (!no_cache).then(|| CacheStore::open(&paths.cache_db()).ok());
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
        let (rx, walker_handle) = discover::spawn(input, opts);
        let pool = PixelPool::default();
        let mut total_scanned = 0u64;
        let corrupt_skipped = AtomicU64::new(0);
        let mut records: Vec<MatchRecord> = Vec::new();

        for batch_paths in Chunks::new(rx, opts) {
            total_scanned += batch_paths.len() as u64;
            let files = self.look_up(batch_paths, opts.no_cache, |hash| {
                vec![cache_key(hash, opts.max_megapixels)]
            })?;
            let scored: Vec<_> = files
                .into_par_iter()
                .map(|file| {
                    let scored = self.score_file(file, &pool, ref_embedding, opts);
                    if scored.is_none() {
                        corrupt_skipped.fetch_add(1, Ordering::Relaxed);
                    }
                    scored
                })
                .collect();
            let (found, stamps): (Vec<_>, Vec<_>) = scored.into_iter().flatten().unzip();
            records.extend(found);
            // Best effort: without it the next search only has to compute these again.
            let _ = self
                .cache
                .flush(&stamps.into_iter().flatten().collect::<Vec<_>>());
        }

        let _ = walker_handle.join();

        records.sort_by(|a, b| {
            let sb = b.similarity_score.unwrap_or(f32::NEG_INFINITY);
            let sa = a.similarity_score.unwrap_or(f32::NEG_INFINITY);
            sb.total_cmp(&sa).then_with(|| a.path.cmp(&b.path))
        });

        Ok((
            records,
            total_scanned,
            corrupt_skipped.load(Ordering::Relaxed),
        ))
    }

    /// Returns `None`, after a warning, for a file that cannot be read or decoded.
    fn score_file(
        &self,
        file: FileToSearch,
        pool: &PixelPool,
        ref_embedding: &[f32],
        opts: &SearchOptions,
    ) -> Option<(MatchRecord, Option<NewStamp>)> {
        let path = file.path.as_path();
        let (known_hash, fetched) = match file.known {
            Some(known) => (Some(known.blake3_hash), known.payloads),
            None => (None, Vec::new()),
        };
        let opened = SourceImage::open(pool, path, known_hash, file.stamp, opts.max_megapixels);
        let mut source = opened
            .map_err(|err| {
                eprintln!(
                    "warning: skipping unreadable file `{}`: {err}",
                    path.display()
                );
            })
            .ok()?;
        let fetched = fetched.first().and_then(Option::as_ref);
        let embedding = self
            .visual_embedding(&mut source, fetched, opts)
            .map_err(|err| eprintln!("warning: skipping image `{}`: {err}", path.display()))
            .ok()?;
        let record = MatchRecord {
            path: path.to_path_buf(),
            blake3: source.blake3().to_string(),
            similarity_score: Some(cosine_similarity(ref_embedding, &embedding)),
            matched_boxes: Vec::new(),
            outputs: BTreeMap::new(),
        };
        Some((record, source.new_stamp()))
    }

    /// Uses the cached fingerprint of an image if there is one. A cache failure never loses a result.
    pub(crate) fn visual_embedding(
        &self,
        source: &mut SourceImage,
        fetched: Option<&Payload>,
        opts: &SearchOptions,
    ) -> Result<Vec<f32>, RunnerError> {
        let key = cache_key(source.blake3(), opts.max_megapixels);
        let cached: Result<Option<InferenceOutput>, CacheError> = match fetched {
            Some(payload) => self.cache.open_payload(payload).map(Some),
            None if opts.no_cache => Ok(None),
            None => self.cache.get(&key),
        };
        if let Ok(Some(InferenceOutput {
            embedding: Some(embedding),
            ..
        })) = cached
        {
            return Ok(embedding);
        }
        let embedding = compute_visual_embedding(source.decoded()?);
        if opts.no_cache {
            return Ok(embedding);
        }
        let output = InferenceOutput {
            embedding: Some(embedding),
            ..Default::default()
        };
        let _ = self.cache.put_if_free(key, &output);
        Ok(output.embedding.unwrap_or_default())
    }
}
