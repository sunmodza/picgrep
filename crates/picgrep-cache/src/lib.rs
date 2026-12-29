//! Version-pinned local inference cache (`~/.picgrep/cache.sqlite`).

pub use picgrep_core::InferenceOutput;

/// Composite cache key pinned to file content hash, package ID/version, and confidence floor.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub blake3_hash: String,
    pub package_id: String,
    pub package_version: String,
    /// Confidence floor stored in basis points (`0..=10_000`) for exact equality.
    pub conf_floor_bp: u32,
}

impl CacheKey {
    pub fn conf_to_bp(conf: f32) -> u32 {
        (conf.clamp(0.0, 1.0) * 10_000.0).round() as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conf_basis_points_conversion() {
        assert_eq!(CacheKey::conf_to_bp(0.35), 3500);
        assert_eq!(CacheKey::conf_to_bp(1.2), 10_000);
        assert_eq!(CacheKey::conf_to_bp(-0.5), 0);
    }
}
