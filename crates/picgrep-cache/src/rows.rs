//! Reads and writes single rows. Callers choose the transaction.

use std::time::{SystemTime, UNIX_EPOCH};

use picgrep_core::InferenceOutput;
use rusqlite::{params, Connection, OptionalExtension};

use crate::{CacheError, CacheKey};

pub(crate) fn encode_payload(output: &InferenceOutput) -> Result<Vec<u8>, CacheError> {
    Ok(lz4_flex::compress_prepend_size(&postcard::to_allocvec(
        output,
    )?))
}

pub(crate) fn decode_payload(compressed: &[u8]) -> Result<InferenceOutput, CacheError> {
    // The size comes first. LZ4 shrinks data at most 255 times, so a larger one is damage and must
    // not decide how much memory is allocated.
    let size = compressed
        .first_chunk()
        .map_or(0, |size| u32::from_le_bytes(*size) as usize);
    if size > compressed.len().saturating_mul(255) {
        return Err(CacheError::Decompress(format!("impossible size {size}")));
    }
    let raw = lz4_flex::decompress_size_prepended(compressed)
        .map_err(|e| CacheError::Decompress(e.to_string()))?;
    Ok(postcard::from_bytes(&raw)?)
}

pub(crate) fn find_payload(
    conn: &Connection,
    key: &CacheKey,
) -> Result<Option<Vec<u8>>, CacheError> {
    let mut stmt = conn.prepare_cached(
        "SELECT payload FROM inference_cache
         WHERE blake3_hash = ?1
           AND package_id = ?2
           AND package_version = ?3
           AND conf_floor_bp <= ?4
         ORDER BY conf_floor_bp DESC
         LIMIT 1",
    )?;
    let params = params![
        key.blake3_hash,
        key.package_id,
        key.package_version,
        key.conf_floor_bp
    ];
    match stmt.query_row(params, |row| row.get(0)).optional() {
        // Not a blob, so nothing this program saved.
        Err(rusqlite::Error::InvalidColumnType(..)) => Ok(None),
        payload => Ok(payload?),
    }
}

pub(crate) fn write_payload(
    conn: &Connection,
    key: &CacheKey,
    payload: &[u8],
) -> Result<(), CacheError> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    conn.prepare_cached(
        "DELETE FROM inference_cache
         WHERE blake3_hash = ?1
           AND package_id = ?2
           AND package_version = ?3
           AND conf_floor_bp >= ?4",
    )?
    .execute(params![
        key.blake3_hash,
        key.package_id,
        key.package_version,
        key.conf_floor_bp
    ])?;
    // Results of an earlier revision of the package can never be used again.
    if let Some((version, _)) = key.package_version.rsplit_once('+') {
        conn.prepare_cached(
            "DELETE FROM inference_cache
             WHERE blake3_hash = ?1
               AND package_id = ?2
               AND package_version <> ?3
               AND (package_version = ?4
                    OR substr(package_version, 1, length(?4) + 1) = ?4 || '+')",
        )?
        .execute(params![
            key.blake3_hash,
            key.package_id,
            key.package_version,
            version
        ])?;
    }
    conn.prepare_cached(
        "INSERT OR REPLACE INTO inference_cache
         (blake3_hash, package_id, package_version, conf_floor_bp, payload, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
    )?
    .execute(params![
        key.blake3_hash,
        key.package_id,
        key.package_version,
        key.conf_floor_bp,
        payload,
        now
    ])?;
    Ok(())
}

pub(crate) fn write_timing(
    conn: &Connection,
    package_id: &str,
    package_version: &str,
    provider: &str,
    per_image_ms: f32,
) -> Result<(), CacheError> {
    let ms = per_image_ms.max(0.01) as f64;
    let existing: Option<(f64, i64)> = conn
        .prepare_cached(
            "SELECT ema_ms, samples FROM model_timings_v2
             WHERE package_id = ?1 AND package_version = ?2 AND provider = ?3",
        )?
        .query_row(params![package_id, package_version, provider], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })
        .optional()?;
    let (new_ema, new_samples) = match existing {
        Some((prev, n)) => (prev * 0.8 + ms * 0.2, n + 1),
        None => (ms, 1),
    };
    conn.prepare_cached(
        "INSERT OR REPLACE INTO model_timings_v2 (package_id, package_version, provider, ema_ms, samples)
         VALUES (?1, ?2, ?3, ?4, ?5)",
    )?
    .execute(params![
        package_id,
        package_version,
        provider,
        new_ema,
        new_samples
    ])?;
    Ok(())
}
