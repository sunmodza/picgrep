//! One image being searched. Reads and decodes the file only when a stage needs its pixels.

use std::path::Path;
use std::sync::Mutex;
use std::{fs, io, mem};

use picgrep_cache::FileStamp;
use picgrep_runners::decode::{decode_image_bytes_reusing, jpeg_is_truncated};
use picgrep_runners::{DecodedImage, RunnerError};

/// Larger pixel buffers are freed at once, so one huge photo does not hold memory all search long.
const MAX_POOLED_BYTES: usize = 64 << 20;

/// Pixel buffers of finished images. Allocating them anew for every photo is slow.
#[derive(Default)]
pub(crate) struct PixelPool(Mutex<Vec<Vec<u8>>>);

impl PixelPool {
    fn take(&self) -> Vec<u8> {
        let buffer = self.0.lock().ok().and_then(|mut pool| pool.pop());
        buffer.unwrap_or_default()
    }

    fn give_back(&self, buffer: Vec<u8>) {
        if buffer.capacity() <= MAX_POOLED_BYTES {
            if let Ok(mut pool) = self.0.lock() {
                pool.push(buffer);
            }
        }
    }
}

pub(crate) struct SourceImage<'a> {
    pool: &'a PixelPool,
    path: &'a Path,
    max_megapixels: Option<f64>,
    blake3: String,
    new_stamp: Option<FileStamp>,
    bytes: Option<Vec<u8>>,
    decoded: Option<DecodedImage>,
    is_truncated: bool,
}

impl<'a> SourceImage<'a> {
    /// Identifies the file by content hash. A file with a `known_hash` is not read again.
    pub(crate) fn open(
        pool: &'a PixelPool,
        path: &'a Path,
        known_hash: Option<String>,
        stamp: Option<FileStamp>,
        max_megapixels: Option<f64>,
    ) -> io::Result<Self> {
        let (blake3, new_stamp, bytes) = match known_hash {
            Some(hash) => (hash, None, None),
            None => {
                let bytes = fs::read(path)?;
                let hash = blake3::hash(&bytes).to_hex().to_string();
                (hash, stamp, Some(bytes))
            }
        };
        Ok(Self {
            pool,
            path,
            max_megapixels,
            blake3,
            new_stamp,
            bytes,
            decoded: None,
            is_truncated: false,
        })
    }

    pub(crate) fn blake3(&self) -> &str {
        &self.blake3
    }

    /// The size of the image, once it has been decoded.
    pub(crate) fn megapixels(&self) -> Option<f64> {
        let image = self.decoded.as_ref()?;
        Some(f64::from(image.width) * f64::from(image.height) / 1_000_000.0)
    }

    /// Whether the image was decoded, but a part of it is missing.
    pub(crate) fn is_truncated(&self) -> bool {
        self.is_truncated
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
            let limit = self.max_megapixels;
            let image = decode_image_bytes_reusing(self.path, &bytes, limit, self.pool.take())?;
            self.is_truncated = jpeg_is_truncated(&bytes);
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

impl Drop for SourceImage<'_> {
    fn drop(&mut self) {
        if let Some(image) = &mut self.decoded {
            self.pool.give_back(mem::take(&mut image.rgb));
        }
    }
}
