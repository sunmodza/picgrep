//! One image being searched. Reads and decodes the file only when a stage needs its pixels.

use std::fs;
use std::path::Path;

use picgrep_cache::{CacheStore, FileStamp};
use picgrep_runners::{decode_image_bytes_with_limit, DecodedImage, RunnerError};

use crate::EngineError;

pub(crate) struct SourceImage<'a> {
    path: &'a Path,
    max_megapixels: Option<f64>,
    blake3: String,
    new_stamp: Option<FileStamp>,
    bytes: Option<Vec<u8>>,
    decoded: Option<DecodedImage>,
}

impl<'a> SourceImage<'a> {
    /// Identifies the file by content hash. With a `cache`, an unchanged file is not read again.
    pub(crate) fn open(
        path: &'a Path,
        cache: Option<&CacheStore>,
        max_megapixels: Option<f64>,
    ) -> Result<Self, EngineError> {
        // Taken before reading, so a write during the read leaves a stamp that no longer matches.
        let stamp = match cache {
            Some(_) => FileStamp::from_metadata(&fs::metadata(path)?),
            None => None,
        };
        let known = match (cache, &stamp) {
            (Some(cache), Some(stamp)) => cache.hash_for_stamp(stamp)?,
            _ => None,
        };
        let (blake3, new_stamp, bytes) = match known {
            Some(hash) => (hash, None, None),
            None => {
                let bytes = fs::read(path)?;
                let hash = blake3::hash(&bytes).to_hex().to_string();
                (hash, stamp, Some(bytes))
            }
        };
        Ok(Self {
            path,
            max_megapixels,
            blake3,
            new_stamp,
            bytes,
            decoded: None,
        })
    }

    pub(crate) fn blake3(&self) -> &str {
        &self.blake3
    }

    /// The stamp and hash to record when this file had to be read to identify it.
    pub(crate) fn new_stamp(&self) -> Option<(FileStamp, String)> {
        self.new_stamp.map(|stamp| (stamp, self.blake3.clone()))
    }

    pub(crate) fn decoded(&mut self) -> Result<&DecodedImage, RunnerError> {
        if self.decoded.is_none() {
            let bytes = match self.bytes.take() {
                Some(bytes) => bytes,
                None => self.read_unchanged()?,
            };
            let image = decode_image_bytes_with_limit(self.path, &bytes, self.max_megapixels)?;
            self.decoded = Some(image);
        }
        Ok(self.decoded.as_ref().expect("decoded above"))
    }

    /// Results are cached under `self.blake3`, so bytes with any other hash must not be used.
    fn read_unchanged(&self) -> Result<Vec<u8>, RunnerError> {
        let failed = |reason: String| RunnerError::ImageDecode {
            path: self.path.to_path_buf(),
            reason,
        };
        let bytes = fs::read(self.path).map_err(|e| failed(e.to_string()))?;
        if blake3::hash(&bytes).to_hex().as_str() != self.blake3 {
            return Err(failed("the file changed during the search".into()));
        }
        Ok(bytes)
    }
}
