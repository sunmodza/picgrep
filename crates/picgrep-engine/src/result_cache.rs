//! The result cache as one search uses it. A problem with the cache costs time, never a result.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use picgrep_cache::{CacheError, CacheKey, CacheStore, FileStamp, KnownFile, Payload};
use picgrep_core::{InferenceOutput, Manifest};
use rayon::prelude::*;

use crate::planner::PlanStage;

use crate::warnings::{WarningKind, Warnings};
use crate::SearchOptions;

/// The megapixel limit of [`SearchOptions::default`].
pub(crate) const DEFAULT_MAX_MEGAPIXELS: f64 = 100.0;

/// An image to search, with what the cache already knows about it.
pub(crate) struct FileToSearch {
    pub(crate) path: PathBuf,
    pub(crate) stamp: Option<FileStamp>,
    pub(crate) known: Option<KnownFile>,
}

/// The stamp and content hash of a file that had to be read.
pub(crate) type NewStamp = (FileStamp, String);

pub(crate) struct ResultCache<'a> {
    store: &'a CacheStore,
    no_cache: bool,
    warnings: &'a Warnings,
    /// Set by the first failed write. Each further one could wait seconds for a lock.
    write_failed: AtomicBool,
}

impl<'a> ResultCache<'a> {
    pub(crate) fn new(store: &'a CacheStore, opts: &'a SearchOptions) -> Self {
        Self {
            store,
            no_cache: opts.no_cache,
            warnings: &opts.warnings,
            write_failed: AtomicBool::new(false),
        }
    }

    /// Fetches everything already cached for a chunk of files, without reading the files.
    /// `keys` lists the entries wanted for a content hash.
    pub(crate) fn look_up(
        &self,
        paths: Vec<PathBuf>,
        keys: impl Fn(&str) -> Vec<CacheKey>,
    ) -> Vec<FileToSearch> {
        let stamps: Vec<Option<FileStamp>> = if self.no_cache {
            vec![None; paths.len()]
        } else {
            // Taken before reading, so a write during the read leaves a stamp that no longer matches.
            let stamp = |path: &PathBuf| FileStamp::from_metadata(&fs::metadata(path).ok()?);
            paths.par_iter().map(stamp).collect()
        };
        let known = self
            .store
            .known_files(&stamps, keys)
            .unwrap_or_else(|_| stamps.iter().map(|_| None).collect());
        let files = paths.into_iter().zip(stamps).zip(known);
        files
            .map(|((path, stamp), known)| FileToSearch { path, stamp, known })
            .collect()
    }

    /// The first usable result among `keys`. `fetched` are the payloads that [`Self::look_up`] found for them.
    /// An unreadable entry counts as missing, and the new result replaces it.
    pub(crate) fn get(
        &self,
        keys: &[CacheKey],
        fetched: &[Option<Payload>],
    ) -> Option<InferenceOutput> {
        if self.no_cache {
            return None;
        }
        keys.iter()
            .enumerate()
            .find_map(|(i, key)| match fetched.get(i).and_then(Option::as_ref) {
                Some(payload) => self.store.open_payload(payload).ok(),
                None => self.store.get(key).ok().flatten(),
            })
    }

    /// Saves a model result with its `(provider, ms per image)`.
    pub(crate) fn save(&self, key: CacheKey, output: &InferenceOutput, timing: (&str, f32)) {
        if self.is_writable() {
            self.check(self.store.put_soon(key, output, Some(timing)));
        }
    }

    /// Saves a result that is quick to compute again, unless another process is writing.
    pub(crate) fn save_if_free(&self, key: CacheKey, output: &InferenceOutput) {
        if self.is_writable() {
            self.check(self.store.put_if_free(key, output));
        }
    }

    pub(crate) fn flush(&self, stamps: &[NewStamp]) {
        if self.is_writable() {
            self.check(self.store.flush(stamps));
        }
    }

    /// Removes results of `package_id` that only an older picgrep could use.
    pub(crate) fn drop_other_versions(&self, package_id: &str, version: &str) {
        if self.is_writable() {
            self.check(self.store.drop_other_versions(package_id, version));
        }
    }

    fn is_writable(&self) -> bool {
        !self.no_cache && !self.write_failed.load(Ordering::Relaxed)
    }

    fn check(&self, written: Result<(), CacheError>) {
        let Err(err) = written else {
            return;
        };
        if self.write_failed.swap(true, Ordering::Relaxed) {
            return;
        }
        let advice = if err.is_damaged() {
            "; `picgrep cache clear` starts a new cache"
        } else {
            ""
        };
        let message = format!("cannot save results for the next search: {err}{advice}");
        self.warnings.add(WarningKind::CacheNotSaved, None, message);
    }
}

/// Where the results of one stage are cached.
pub(crate) struct StageKeys {
    package_id: String,
    version: String,
    floor: f32,
    /// Prompts that the cached result was made for, if the model cannot score other ones later.
    prompts: Option<String>,
    limit: Option<f64>,
}

impl StageKeys {
    /// `rescores` tells whether the model saves an image embedding that can be compared with any prompt later.
    pub(crate) fn new(stage: &PlanStage, floor: f32, rescores: bool, opts: &SearchOptions) -> Self {
        let is_open_vocab = !stage.open_vocab_prompts.is_empty();
        Self {
            package_id: stage.package_id.clone(),
            version: stage.cache_version.clone(),
            floor: if is_open_vocab && rescores {
                0.0
            } else {
                floor
            },
            prompts: (is_open_vocab && !rescores).then(|| prompts_id(&stage.open_vocab_prompts)),
            limit: opts.max_megapixels.filter(|&limit| limit > 0.0),
        }
    }

    /// How many keys [`Self::to_read`] gives.
    pub(crate) fn count(&self) -> usize {
        1 + usize::from(self.allows_more_than_default())
    }

    /// The entries that may answer for an image, best first. An image that passed the default limit also passes
    /// a higher one.
    pub(crate) fn to_read(&self, blake3_hash: &str) -> Vec<CacheKey> {
        let mut keys = Vec::with_capacity(2);
        if self.allows_more_than_default() {
            keys.push(self.key(blake3_hash, false));
        }
        keys.push(self.key(blake3_hash, self.limit != Some(DEFAULT_MAX_MEGAPIXELS)));
        keys
    }

    /// The entry for a new result. A cached result skips the decoding that enforces the megapixel limit, so a
    /// search with the default limit must not find the result of a larger image, nor one with a lower limit any.
    pub(crate) fn to_write(&self, blake3_hash: &str, megapixels: Option<f64>) -> CacheKey {
        let passes_default = self.allows_more_than_default()
            && megapixels.is_some_and(|mp| mp <= DEFAULT_MAX_MEGAPIXELS);
        let is_default = self.limit == Some(DEFAULT_MAX_MEGAPIXELS);
        self.key(blake3_hash, !(passes_default || is_default))
    }

    fn allows_more_than_default(&self) -> bool {
        self.limit
            .is_none_or(|limit| limit > DEFAULT_MAX_MEGAPIXELS)
    }

    /// The suffixes belong to the image, because the cache drops results of other versions of a package.
    fn key(&self, blake3_hash: &str, with_limit: bool) -> CacheKey {
        let mut image = blake3_hash.to_string();
        if let Some(prompts) = &self.prompts {
            image.push_str(&format!(":p{prompts}"));
        }
        if with_limit {
            match self.limit {
                Some(limit) => image.push_str(&format!(":max{limit}mp")),
                None => image.push_str(":nomax"),
            }
        }
        CacheKey::new(image, &self.package_id, &self.version, self.floor)
    }
}

/// The same for any order of the prompts.
fn prompts_id(prompts: &[String]) -> String {
    let mut prompts: Vec<&str> = prompts.iter().map(String::as_str).collect();
    prompts.sort_unstable();
    let mut hasher = blake3::Hasher::new();
    for prompt in prompts {
        // The length keeps `["ab", "c"]` and `["a", "bc"]` apart.
        hasher.update(&(prompt.len() as u64).to_le_bytes());
        hasher.update(prompt.as_bytes());
    }
    hasher.finalize().to_hex()[..16].to_string()
}

/// CLIP models save the embedding of an image and can compare it with a new prompt. Plugins save their answer.
pub(crate) fn rescores_embeddings(manifest: &Manifest) -> bool {
    matches!(manifest.runner.as_str(), "onnx-clip" | "onnx-siglip")
}

#[cfg(test)]
mod tests {
    use picgrep_core::{CostTier, Role};

    use super::*;

    fn keys(prompts: &[&str], rescores: bool, max_megapixels: Option<f64>) -> StageKeys {
        let stage = PlanStage {
            order: 1,
            package_id: "a/b".into(),
            package_version: "1.0.0".into(),
            cache_version: "1.0.0+r1".into(),
            role: Role::OpenVocab,
            cost: CostTier::High,
            est_ms: 1.0,
            adaptive_timing: false,
            conf_floor: 0.15,
            open_vocab_prompts: prompts.iter().map(|p| p.to_string()).collect(),
            enrich_targets: Vec::new(),
        };
        let opts = SearchOptions {
            max_megapixels,
            ..Default::default()
        };
        StageKeys::new(&stage, stage.conf_floor, rescores, &opts)
    }

    #[test]
    fn a_result_is_only_found_under_a_limit_that_its_image_passes() {
        let limits = [Some(10.0), Some(100.0), Some(200.0), Some(500.0), None];
        for (megapixels, saved_under) in [5.0, 50.0, 150.0, 300.0]
            .iter()
            .flat_map(|mp| limits.map(|limit| (*mp, limit)))
        {
            let passes = |limit: Option<f64>| megapixels <= limit.unwrap_or(f64::INFINITY);
            if !passes(saved_under) {
                continue;
            }
            let key = keys(&[], false, saved_under).to_write("hash", Some(megapixels));
            assert!(keys(&[], false, saved_under).to_read("hash").contains(&key));
            for limit in limits {
                let reads = keys(&[], false, limit);
                assert_eq!(reads.to_read("hash").len(), reads.count());
                if reads.to_read("hash").contains(&key) {
                    assert!(
                        passes(limit),
                        "{megapixels} MP from {saved_under:?} at {limit:?}"
                    );
                }
            }
        }
        // The usual results stay usable with a higher limit, which would otherwise run every model again.
        let usual = keys(&[], false, Some(100.0)).to_write("hash", Some(50.0));
        assert_eq!(usual.blake3_hash, "hash");
        assert!(keys(&[], false, None).to_read("hash").contains(&usual));
    }

    #[test]
    fn only_models_that_cannot_rescore_have_the_prompts_in_their_key() {
        let key = |prompts: &[&str], rescores| {
            keys(prompts, rescores, Some(100.0)).to_write("hash", None)
        };
        assert_eq!(key(&["a", "b"], true), key(&["c"], true));
        assert_eq!(key(&["a", "b"], false), key(&["b", "a"], false));
        assert_ne!(key(&["a", "b"], false), key(&["a"], false));
        assert_ne!(key(&["ab", "c"], false), key(&["a", "bc"], false));
    }
}
