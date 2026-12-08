//! Deterministic non-zero patterned payloads, offset streams, destination poisoning,
//! and exact byte-by-byte + SHA-256 verification for RemoteArena G0 trials.
//!
//! No synthetic zero-filled fixtures are permitted: every byte is a deterministic function
//! of `(payload_seed, rank, remote_offset, byte_index)`, and landing/target buffers are
//! explicitly poisoned with `expected ^ 0xFF` before every trial so stale or untransferred
//! bytes can never pass verification falsely.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use thiserror::Error;

/// Strict per-trial operation cap enforced before allocating offset/payload vectors.
/// Covers 11,008 Engram rows and 1,024 KV ops with ample headroom while preventing
/// wire-driven memory exhaustion or capacity panics in `PrepareTrial` / `FinishTrial`.
pub const MAX_TRIAL_BATCH_OPS: usize = 65_536;

/// Typed errors for payload/offset generation and verification.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PayloadError {
    #[error("payload_bytes ({payload_bytes}) and batch ({batch}) must be nonzero")]
    ZeroGeometry { payload_bytes: usize, batch: usize },
    #[error("batch ({batch}) exceeds maximum per-trial operation limit ({limit})")]
    BatchTooLarge { batch: usize, limit: usize },
    #[error("failed to reserve capacity for {count} trial items: {detail}")]
    AllocationFailed { count: usize, detail: String },
    #[error("arena_bytes ({arena_bytes}) is smaller than payload_bytes ({payload_bytes})")]
    ArenaTooSmall {
        arena_bytes: u64,
        payload_bytes: usize,
    },
    #[error(
        "arena_bytes ({arena_bytes}) cannot hold {batch} non-overlapping slots of {payload_bytes} B (available slots: {available_slots})"
    )]
    InsufficientUniqueSlots {
        arena_bytes: u64,
        payload_bytes: usize,
        batch: usize,
        available_slots: u64,
    },
    #[error("buffer length {actual} does not match expected {expected}")]
    BufferLengthMismatch { expected: usize, actual: usize },
    #[error("offset {offset} + {len} exceeds backing length {backing_len}")]
    OffsetOutOfBounds {
        offset: u64,
        len: usize,
        backing_len: usize,
    },
}

/// Exact byte-level and SHA-256 integrity verdict for one trial on one rank.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteVerifyReport {
    pub passed: bool,
    pub verified_bytes: u64,
    pub mismatched_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_mismatch_offset: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_expected_byte: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_actual_byte: Option<u8>,
    pub sha256_hex: String,
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn mix_slice_seed(payload_seed: u64, rank: usize, remote_offset: u64) -> u64 {
    let mut s = payload_seed
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ ((rank as u64).wrapping_add(1).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        ^ remote_offset.rotate_left(17)
        ^ 0xa076_1d64_78bd_642f;
    splitmix64(&mut s)
}

/// Fills `buf` with a deterministic non-zero patterned stream uniquely keyed by
/// `(payload_seed, rank, remote_offset)`. Fast 8-byte word generation with tail handling.
pub fn fill_pattern(buf: &mut [u8], payload_seed: u64, rank: usize, remote_offset: u64) {
    let mut state = mix_slice_seed(payload_seed, rank, remote_offset);
    let mut chunks = buf.chunks_exact_mut(8);
    for chunk in &mut chunks {
        let word = splitmix64(&mut state) | 0x0101_0101_0101_0101;
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    let rem = chunks.into_remainder();
    if !rem.is_empty() {
        let word = (splitmix64(&mut state) | 0x0101_0101_0101_0101).to_le_bytes();
        rem.copy_from_slice(&word[..rem.len()]);
    }
}

/// Fills `buf` with the bitwise complement (`expected ^ 0xFF`) of [`fill_pattern`] so any
/// untransferred or partially transferred byte fails verification deterministically.
pub fn fill_poison(buf: &mut [u8], payload_seed: u64, rank: usize, remote_offset: u64) {
    fill_pattern(buf, payload_seed, rank, remote_offset);
    for byte in buf.iter_mut() {
        *byte ^= 0xff;
    }
}

/// Generates `batch` deterministic offsets within `[0, arena_bytes)` aligned to `payload_bytes`.
///
/// When `unique_non_overlapping` is `true` (mandatory for RDMA_WRITE so concurrent QPs never
/// race on overlapping remote slices), every returned offset is strictly unique.
pub fn generate_offsets(
    arena_bytes: u64,
    payload_bytes: usize,
    batch: usize,
    rank: usize,
    index_seed: u64,
    unique_non_overlapping: bool,
) -> Result<Vec<u64>, PayloadError> {
    if payload_bytes == 0 || batch == 0 {
        return Err(PayloadError::ZeroGeometry {
            payload_bytes,
            batch,
        });
    }
    if batch > MAX_TRIAL_BATCH_OPS {
        return Err(PayloadError::BatchTooLarge {
            batch,
            limit: MAX_TRIAL_BATCH_OPS,
        });
    }
    let payload_u64 = payload_bytes as u64;
    if arena_bytes < payload_u64 {
        return Err(PayloadError::ArenaTooSmall {
            arena_bytes,
            payload_bytes,
        });
    }
    let slots = arena_bytes / payload_u64;
    if unique_non_overlapping && (batch as u64) > slots {
        return Err(PayloadError::InsufficientUniqueSlots {
            arena_bytes,
            payload_bytes,
            batch,
            available_slots: slots,
        });
    }

    let mut state = ((rank as u64) << 40) ^ index_seed.wrapping_mul(0x517c_c1b7_2722_0a95) ^ 0xd6e8_feb8_6659_fd93;
    let threshold = slots.wrapping_neg() % slots;
    let mut offsets = Vec::new();
    offsets
        .try_reserve_exact(batch)
        .map_err(|err| PayloadError::AllocationFailed {
            count: batch,
            detail: err.to_string(),
        })?;

    if unique_non_overlapping {
        // When density exceeds 50% of slots, deterministically pick via Fisher-Yates prefix
        // over slot indices so rejection sampling never slows down on compact test arenas.
        if (batch as u64) * 2 >= slots {
            let slots_usize = usize::try_from(slots).map_err(|err| PayloadError::AllocationFailed {
                count: batch,
                detail: err.to_string(),
            })?;
            let mut pool = Vec::new();
            pool.try_reserve_exact(slots_usize)
                .map_err(|err| PayloadError::AllocationFailed {
                    count: slots_usize,
                    detail: err.to_string(),
                })?;
            pool.extend(0..slots);
            for i in 0..batch {
                let remaining = (pool.len() - i) as u64;
                let rem_thresh = remaining.wrapping_neg() % remaining;
                let draw = loop {
                    let v = splitmix64(&mut state);
                    if v >= rem_thresh {
                        break v % remaining;
                    }
                };
                pool.swap(i, i + draw as usize);
                offsets.push(pool[i] * payload_u64);
            }
        } else {
            let mut seen = HashSet::new();
            seen.try_reserve(batch)
                .map_err(|err| PayloadError::AllocationFailed {
                    count: batch,
                    detail: err.to_string(),
                })?;
            while offsets.len() < batch {
                let draw = splitmix64(&mut state);
                if draw < threshold {
                    continue;
                }
                let slot = draw % slots;
                if seen.insert(slot) {
                    offsets.push(slot * payload_u64);
                }
            }
        }
    } else {
        while offsets.len() < batch {
            let draw = splitmix64(&mut state);
            if draw < threshold {
                continue;
            }
            let slot = draw % slots;
            offsets.push(slot * payload_u64);
        }
    }

    Ok(offsets)
}

fn hex_digest(digest: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(digest.len() * 2);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Builds the contiguous expected local buffer (`batch * payload_bytes` bytes) matching
/// `offsets` and returns `(bytes, sha256_hex)`.
pub fn build_expected_contiguous(
    offsets: &[u64],
    payload_bytes: usize,
    payload_seed: u64,
    rank: usize,
) -> (Vec<u8>, String) {
    let total = offsets.len().saturating_mul(payload_bytes);
    let mut buf = vec![0u8; total];
    for (idx, &remote_offset) in offsets.iter().enumerate() {
        let start = idx * payload_bytes;
        fill_pattern(
            &mut buf[start..start + payload_bytes],
            payload_seed,
            rank,
            remote_offset,
        );
    }
    let hash = Sha256::digest(&buf);
    (buf, hex_digest(&hash))
}

/// Builds the contiguous poisoned local buffer (`expected ^ 0xFF`) matching `offsets`.
pub fn build_poisoned_contiguous(
    offsets: &[u64],
    payload_bytes: usize,
    payload_seed: u64,
    rank: usize,
) -> Vec<u8> {
    let (mut buf, _) = build_expected_contiguous(offsets, payload_bytes, payload_seed, rank);
    for byte in &mut buf {
        *byte ^= 0xff;
    }
    buf
}

/// Prepares slices in a target arena at `offsets`: writes expected pattern when `poison == false`
/// (before RDMA_READ) or poisoned pattern `expected ^ 0xFF` when `poison == true` (before RDMA_WRITE).
pub fn prepare_arena_slices(
    arena: &mut [u8],
    offsets: &[u64],
    payload_bytes: usize,
    payload_seed: u64,
    rank: usize,
    poison: bool,
) -> Result<(), PayloadError> {
    let backing_len = arena.len();
    for &offset in offsets {
        let start = usize::try_from(offset).map_err(|_| PayloadError::OffsetOutOfBounds {
            offset,
            len: payload_bytes,
            backing_len,
        })?;
        let end = start
            .checked_add(payload_bytes)
            .filter(|&e| e <= backing_len)
            .ok_or(PayloadError::OffsetOutOfBounds {
                offset,
                len: payload_bytes,
                backing_len,
            })?;
        if poison {
            fill_poison(&mut arena[start..end], payload_seed, rank, offset);
        } else {
            fill_pattern(&mut arena[start..end], payload_seed, rank, offset);
        }
    }
    Ok(())
}

/// Verifies a contiguous local landing buffer (`batch * payload_bytes`) byte-for-byte against
/// the deterministic pattern for `offsets`, returning exact mismatch telemetry and SHA-256.
pub fn verify_contiguous_buffer(
    actual: &[u8],
    offsets: &[u64],
    payload_bytes: usize,
    payload_seed: u64,
    rank: usize,
) -> Result<ByteVerifyReport, PayloadError> {
    let expected_len = offsets.len().saturating_mul(payload_bytes);
    if actual.len() != expected_len {
        return Err(PayloadError::BufferLengthMismatch {
            expected: expected_len,
            actual: actual.len(),
        });
    }
    let mut expected_slice = vec![0u8; payload_bytes];
    let mut mismatched_bytes = 0u64;
    let mut first_mismatch_offset = None;
    let mut first_expected_byte = None;
    let mut first_actual_byte = None;
    let mut hasher = Sha256::new();

    for (idx, &remote_offset) in offsets.iter().enumerate() {
        fill_pattern(&mut expected_slice, payload_seed, rank, remote_offset);
        let start = idx * payload_bytes;
        let got = &actual[start..start + payload_bytes];
        hasher.update(got);
        if got != expected_slice.as_slice() {
            for (b_idx, (&e, &a)) in expected_slice.iter().zip(got.iter()).enumerate() {
                if e != a {
                    mismatched_bytes += 1;
                    if first_mismatch_offset.is_none() {
                        first_mismatch_offset = Some((start + b_idx) as u64);
                        first_expected_byte = Some(e);
                        first_actual_byte = Some(a);
                    }
                }
            }
        }
    }

    let sha256_hex = hex_digest(&hasher.finalize());
    Ok(ByteVerifyReport {
        passed: mismatched_bytes == 0,
        verified_bytes: expected_len as u64,
        mismatched_bytes,
        first_mismatch_offset,
        first_expected_byte,
        first_actual_byte,
        sha256_hex,
    })
}

/// Verifies scattered slices at `offsets` inside a target arena byte-for-byte after RDMA_WRITE.
pub fn verify_arena_slices(
    arena: &[u8],
    offsets: &[u64],
    payload_bytes: usize,
    payload_seed: u64,
    rank: usize,
) -> Result<ByteVerifyReport, PayloadError> {
    let backing_len = arena.len();
    let mut expected_slice = vec![0u8; payload_bytes];
    let mut mismatched_bytes = 0u64;
    let mut first_mismatch_offset = None;
    let mut first_expected_byte = None;
    let mut first_actual_byte = None;
    let mut verified_bytes = 0u64;
    let mut hasher = Sha256::new();

    for &remote_offset in offsets {
        let start =
            usize::try_from(remote_offset).map_err(|_| PayloadError::OffsetOutOfBounds {
                offset: remote_offset,
                len: payload_bytes,
                backing_len,
            })?;
        let end = start
            .checked_add(payload_bytes)
            .filter(|&e| e <= backing_len)
            .ok_or(PayloadError::OffsetOutOfBounds {
                offset: remote_offset,
                len: payload_bytes,
                backing_len,
            })?;
        fill_pattern(&mut expected_slice, payload_seed, rank, remote_offset);
        let got = &arena[start..end];
        hasher.update(got);
        verified_bytes += payload_bytes as u64;
        if got != expected_slice.as_slice() {
            for (b_idx, (&e, &a)) in expected_slice.iter().zip(got.iter()).enumerate() {
                if e != a {
                    mismatched_bytes += 1;
                    if first_mismatch_offset.is_none() {
                        first_mismatch_offset = Some(remote_offset + b_idx as u64);
                        first_expected_byte = Some(e);
                        first_actual_byte = Some(a);
                    }
                }
            }
        }
    }

    let sha256_hex = hex_digest(&hasher.finalize());
    Ok(ByteVerifyReport {
        passed: mismatched_bytes == 0,
        verified_bytes,
        mismatched_bytes,
        first_mismatch_offset,
        first_expected_byte,
        first_actual_byte,
        sha256_hex,
    })
}

/// Verifies that a poisoned buffer remained 100% untouched (negative control check).
pub fn verify_poison_intact(
    actual: &[u8],
    offsets: &[u64],
    payload_bytes: usize,
    payload_seed: u64,
    rank: usize,
) -> Result<bool, PayloadError> {
    let expected_poison = build_poisoned_contiguous(offsets, payload_bytes, payload_seed, rank);
    if actual.len() != expected_poison.len() {
        return Err(PayloadError::BufferLengthMismatch {
            expected: expected_poison.len(),
            actual: actual.len(),
        });
    }
    Ok(actual == expected_poison.as_slice())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_are_deterministic_rank_distinct_and_non_overlapping_for_writes() {
        let arena = 63u64 * (1u64 << 29); // 31.5 GiB
        let r0 = generate_offsets(arena, 264, 11_008, 0, 42, false).unwrap();
        let r0_again = generate_offsets(arena, 264, 11_008, 0, 42, false).unwrap();
        let r1 = generate_offsets(arena, 264, 11_008, 1, 42, false).unwrap();
        assert_eq!(r0, r0_again);
        assert_ne!(r0, r1);
        assert!(r0.iter().all(|&o| o % 264 == 0 && o + 264 <= arena));

        // Unique non-overlapping WRITE offsets on both large and dense arenas.
        let kv_large = generate_offsets(1u64 << 30, 91_136, 1024, 3, 99, true).unwrap();
        assert_eq!(kv_large.len(), 1024);
        let uniq: HashSet<u64> = kv_large.iter().copied().collect();
        assert_eq!(uniq.len(), 1024);
        assert!(kv_large.iter().all(|&o| o % 91_136 == 0 && o + 91_136 <= (1u64 << 30)));

        // Dense arena (>= 50% full) hits Fisher-Yates path without slowing down.
        let dense = generate_offsets(16 * 4096, 4096, 16, 0, 7, true).unwrap();
        let dense_set: HashSet<u64> = dense.iter().copied().collect();
        assert_eq!(dense_set.len(), 16);

        // Insufficient unique slots fails closed.
        assert!(matches!(
            generate_offsets(8 * 4096, 4096, 9, 0, 7, true),
            Err(PayloadError::InsufficientUniqueSlots { .. })
        ));
    }

    #[test]
    fn pattern_is_nonzero_and_single_bit_corruption_is_caught() {
        let offsets = generate_offsets(16 * 1024 * 1024, 264, 64, 2, 123, true).unwrap();
        let (mut buf, expected_sha) = build_expected_contiguous(&offsets, 264, 9001, 2);
        // No all-zero bytes anywhere (every byte has bit 0 set in expected pattern).
        assert!(buf.iter().all(|&b| b != 0));

        let ok = verify_contiguous_buffer(&buf, &offsets, 264, 9001, 2).unwrap();
        assert!(ok.passed);
        assert_eq!(ok.mismatched_bytes, 0);
        assert_eq!(ok.verified_bytes, (64 * 264) as u64);
        assert_eq!(ok.sha256_hex, expected_sha);

        // Poisoned buffer fails every single byte and verifies intact via verify_poison_intact.
        let poison = build_poisoned_contiguous(&offsets, 264, 9001, 2);
        assert!(verify_poison_intact(&poison, &offsets, 264, 9001, 2).unwrap());
        let poison_ver = verify_contiguous_buffer(&poison, &offsets, 264, 9001, 2).unwrap();
        assert!(!poison_ver.passed);
        assert_eq!(poison_ver.mismatched_bytes, (64 * 264) as u64);
        assert_eq!(poison_ver.first_mismatch_offset, Some(0));

        // Flipping a single bit at an arbitrary tail offset is detected with exact location.
        let flip_idx = 53 * 264 + 199;
        let orig = buf[flip_idx];
        buf[flip_idx] ^= 0x04;
        let bad = verify_contiguous_buffer(&buf, &offsets, 264, 9001, 2).unwrap();
        assert!(!bad.passed);
        assert_eq!(bad.mismatched_bytes, 1);
        assert_eq!(bad.first_mismatch_offset, Some(flip_idx as u64));
        assert_eq!(bad.first_expected_byte, Some(orig));
        assert_eq!(bad.first_actual_byte, Some(orig ^ 0x04));
        assert_ne!(bad.sha256_hex, expected_sha);
    }

    #[test]
    fn arena_prepare_and_verify_match_contiguous_sha256() {
        let mut arena = vec![0u8; 4 * 1024 * 1024];
        let offsets = generate_offsets(arena.len() as u64, 41_984, 32, 4, 555, true).unwrap();
        prepare_arena_slices(&mut arena, &offsets, 41_984, 777, 4, true).unwrap();
        let poisoned_check = verify_arena_slices(&arena, &offsets, 41_984, 777, 4).unwrap();
        assert!(!poisoned_check.passed);

        prepare_arena_slices(&mut arena, &offsets, 41_984, 777, 4, false).unwrap();
        let (_, expected_sha) = build_expected_contiguous(&offsets, 41_984, 777, 4);
        let ok = verify_arena_slices(&arena, &offsets, 41_984, 777, 4).unwrap();
        assert!(ok.passed);
        assert_eq!(ok.sha256_hex, expected_sha);

        // Corrupt 1 byte inside the 10th slice.
        let corrupt_off = offsets[10] as usize + 1234;
        arena[corrupt_off] ^= 0x80;
        let bad = verify_arena_slices(&arena, &offsets, 41_984, 777, 4).unwrap();
        assert!(!bad.passed);
        assert_eq!(bad.mismatched_bytes, 1);
        assert_eq!(bad.first_mismatch_offset, Some(corrupt_off as u64));
    }

    #[test]
    fn rejects_oversized_batch_before_allocating() {
        let arena = 1u64 << 30;
        // Repeated-offset READ path must reject oversized batch fail-closed instead of OOM/panicking.
        assert_eq!(
            generate_offsets(arena, 264, MAX_TRIAL_BATCH_OPS + 1, 0, 1, false),
            Err(PayloadError::BatchTooLarge {
                batch: MAX_TRIAL_BATCH_OPS + 1,
                limit: MAX_TRIAL_BATCH_OPS,
            })
        );
        assert_eq!(
            generate_offsets(arena, 264, usize::MAX, 0, 1, false),
            Err(PayloadError::BatchTooLarge {
                batch: usize::MAX,
                limit: MAX_TRIAL_BATCH_OPS,
            })
        );
        assert_eq!(
            generate_offsets(arena, 264, MAX_TRIAL_BATCH_OPS + 1, 0, 1, true),
            Err(PayloadError::BatchTooLarge {
                batch: MAX_TRIAL_BATCH_OPS + 1,
                limit: MAX_TRIAL_BATCH_OPS,
            })
        );
        // Exact boundary succeeds cleanly.
        let ok = generate_offsets(arena, 264, MAX_TRIAL_BATCH_OPS, 0, 1, false).unwrap();
        assert_eq!(ok.len(), MAX_TRIAL_BATCH_OPS);
    }
}
