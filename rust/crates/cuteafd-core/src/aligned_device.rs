//! Ledger-exact 64 KiB device buffer alignment primitives (#898 / #28352, #29156).
//!
//! SM120 decode kernels (`trellis_linear` and EXL3 GEMVs at 13-16 rows) show a 9-16% runtime
//! shift depending on the input activation buffer's address offset modulo 64 KiB. Raw
//! `cudaMalloc` only guarantees 256-byte alignment (and sub-1 MiB or non-2-MiB-multiple
//! allocations can land at arbitrary 256-byte/512-byte offsets).
//!
//! Real GPU probe evidence (`#29156`, 960 mixed-size `cudaMalloc` calls across 6 rounds on
//! `raptor` GPU 1) confirmed that exact non-zero multiples of CUDA's 2 MiB block size
//! (`2_097_152` B) are natively 2 MiB-aligned (0/359 misaligned), whereas non-2-MiB multiples
//! `> 1 MiB` can still be only 512-byte aligned (1/189). Accordingly:
//!
//! - Exact non-zero 2 MiB multiples (`bytes > 0 && bytes % 2 MiB == 0`) allocate `bytes` with
//!   zero over-allocation pad (avoiding crossing a 2 MiB CUDA block boundary for `+64 KiB`) and
//!   fail closed at runtime if the driver ever returns a pointer with `ptr % 65_536 != 0`.
//! - All other sizes over-allocate by one 64 KiB stride (`DEVICE_ALIGN_64K_PAD = 65_536`),
//!   guaranteeing an interior slice `[interior_ptr, interior_ptr + logical_bytes)` with
//!   `interior_ptr % 65_536 == 0` strictly inside the raw allocation regardless of the underlying
//!   allocator's base alignment.
//!
//! Every allocated byte (including alignment padding) is charged once to the named owner in
//! `memory_ledger` (`other_bytes == 0`), and `Drop` frees the full raw backing.

use thiserror::Error;

/// Required 64 KiB device pointer alignment for SM120 decode hot activation/workspace buffers.
pub const DEVICE_ALIGN_64K: usize = 65_536;
/// Same 64 KiB alignment constant as `u64` for planner/admission byte math.
pub const DEVICE_ALIGN_64K_U64: u64 = DEVICE_ALIGN_64K as u64;
/// Over-allocation padding added to non-2-MiB-multiple standalone 64 KiB-aligned device buffers.
///
/// Using a full 64 KiB stride guarantees `[align_up(raw_ptr, 64 KiB), +logical_bytes)` fits
/// strictly inside `[raw_ptr, +logical_bytes + 64 KiB)` for any non-null raw pointer alignment.
pub const DEVICE_ALIGN_64K_PAD: usize = DEVICE_ALIGN_64K;
/// Same over-allocation padding as `u64` for planner/admission byte math.
pub const DEVICE_ALIGN_64K_PAD_U64: u64 = DEVICE_ALIGN_64K_PAD as u64;
/// CUDA 2 MiB physical block granularity (`2_097_152` B). Exact non-zero multiples of this size
/// skip the `+64 KiB` pad and verify `raw_ptr % 65_536 == 0` fail-closed at runtime.
pub const DEVICE_ALIGN_2M_BLOCK: usize = 2 * 1024 * 1024;
/// Same 2 MiB block granularity as `u64` for planner/admission byte math.
pub const DEVICE_ALIGN_2M_BLOCK_U64: u64 = DEVICE_ALIGN_2M_BLOCK as u64;

const _: () = assert!(DEVICE_ALIGN_64K.is_power_of_two() && DEVICE_ALIGN_64K >= 256);
const _: () = assert!(
    DEVICE_ALIGN_2M_BLOCK.is_power_of_two() && DEVICE_ALIGN_2M_BLOCK % DEVICE_ALIGN_64K == 0
);

/// Checked errors for 64 KiB interior device alignment arithmetic.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AlignedDeviceError {
    #[error("64 KiB aligned device allocation requires a non-null raw pointer")]
    NullPointer,
    #[error("64 KiB aligned device allocation requires a non-zero byte length")]
    ZeroLength,
    #[error("64 KiB aligned device allocation byte arithmetic overflow")]
    Overflow,
    #[error(
        "64 KiB zero-pad device allocation of {logical_bytes} bytes returned unaligned pointer {raw_ptr:#x} (offset {offset:#x}, required {required_align}-byte alignment)"
    )]
    UnalignedZeroPad {
        raw_ptr: usize,
        logical_bytes: usize,
        offset: usize,
        required_align: usize,
    },
    #[error(
        "64 KiB aligned interior [{aligned_ptr:#x}, +{logical_bytes}) (offset {offset}) exceeds raw backing [{raw_ptr:#x}, +{raw_bytes})"
    )]
    InsufficientSlack {
        raw_ptr: usize,
        raw_bytes: usize,
        aligned_ptr: usize,
        logical_bytes: usize,
        offset: usize,
    },
}

/// Verified 64 KiB-aligned interior range strictly inside a raw physical device backing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlignedDeviceInterior {
    pub raw_ptr: usize,
    pub raw_bytes: usize,
    pub interior_ptr: usize,
    pub interior_offset: usize,
    pub logical_bytes: usize,
}

fn align_up_usize(value: usize, align: usize) -> Result<usize, AlignedDeviceError> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(AlignedDeviceError::Overflow)
}

/// Whether `logical_bytes` is a non-zero exact multiple of CUDA's 2 MiB block size.
pub const fn is_exact_2m_multiple(logical_bytes: usize) -> bool {
    logical_bytes > 0 && logical_bytes % DEVICE_ALIGN_2M_BLOCK == 0
}

/// Same exact 2 MiB multiple predicate as `u64`.
pub const fn is_exact_2m_multiple_u64(logical_bytes: u64) -> bool {
    logical_bytes > 0 && logical_bytes % DEVICE_ALIGN_2M_BLOCK_U64 == 0
}

/// Exact over-allocation padding (`0` for non-zero exact multiples of 2 MiB, `65_536` otherwise).
pub const fn aligned_64k_pad(logical_bytes: usize) -> usize {
    if is_exact_2m_multiple(logical_bytes) {
        0
    } else {
        DEVICE_ALIGN_64K_PAD
    }
}

/// Exact over-allocation padding as `u64` (`0` for non-zero exact multiples of 2 MiB, `65_536` otherwise).
pub const fn aligned_64k_pad_u64(logical_bytes: u64) -> u64 {
    if is_exact_2m_multiple_u64(logical_bytes) {
        0
    } else {
        DEVICE_ALIGN_64K_PAD_U64
    }
}

/// Infallible raw backing size (`logical_bytes + aligned_64k_pad(logical_bytes)`) for validated
/// non-overflowing planner/runtime formulas. Drops `+64 KiB` only when
/// `logical_bytes > 0 && logical_bytes % 2 MiB == 0`.
pub const fn aligned_64k_backing_bytes(logical_bytes: usize) -> usize {
    logical_bytes + aligned_64k_pad(logical_bytes)
}

/// Same infallible raw backing size helper as `u64`.
pub const fn aligned_64k_backing_bytes_u64(logical_bytes: u64) -> u64 {
    logical_bytes + aligned_64k_pad_u64(logical_bytes)
}

/// Exact raw physical allocation bytes (`logical_bytes` for non-zero exact 2 MiB multiples,
/// `logical_bytes + 65_536` for all other non-zero sizes) charged to the owner for one
/// standalone 64 KiB-aligned device buffer.
pub fn aligned_64k_raw_bytes(logical_bytes: usize) -> Result<usize, AlignedDeviceError> {
    if logical_bytes == 0 {
        return Err(AlignedDeviceError::ZeroLength);
    }
    logical_bytes
        .checked_add(aligned_64k_pad(logical_bytes))
        .ok_or(AlignedDeviceError::Overflow)
}

/// Exact raw physical allocation bytes as `u64` for planner/admission calculations.
pub fn aligned_64k_raw_bytes_u64(logical_bytes: u64) -> Result<u64, AlignedDeviceError> {
    if logical_bytes == 0 {
        return Err(AlignedDeviceError::ZeroLength);
    }
    logical_bytes
        .checked_add(aligned_64k_pad_u64(logical_bytes))
        .ok_or(AlignedDeviceError::Overflow)
}

/// Computes the 64 KiB-aligned interior range `[interior_ptr, interior_ptr + logical_bytes)`
/// strictly contained inside `[raw_ptr, raw_ptr + raw_bytes)`.
///
/// Fails closed with [`AlignedDeviceError::UnalignedZeroPad`] when a zero-pad allocation
/// (`raw_bytes == logical_bytes`) receives a raw pointer with `raw_ptr % 65_536 != 0`.
pub fn aligned_64k_interior(
    raw_ptr: usize,
    raw_bytes: usize,
    logical_bytes: usize,
) -> Result<AlignedDeviceInterior, AlignedDeviceError> {
    if raw_ptr == 0 {
        return Err(AlignedDeviceError::NullPointer);
    }
    if logical_bytes == 0 || raw_bytes == 0 {
        return Err(AlignedDeviceError::ZeroLength);
    }
    if raw_bytes == logical_bytes && raw_ptr % DEVICE_ALIGN_64K != 0 {
        return Err(AlignedDeviceError::UnalignedZeroPad {
            raw_ptr,
            logical_bytes,
            offset: raw_ptr % DEVICE_ALIGN_64K,
            required_align: DEVICE_ALIGN_64K,
        });
    }
    let interior_ptr = align_up_usize(raw_ptr, DEVICE_ALIGN_64K)?;
    let interior_offset = interior_ptr - raw_ptr;
    let end_offset = interior_offset
        .checked_add(logical_bytes)
        .ok_or(AlignedDeviceError::Overflow)?;
    if end_offset > raw_bytes {
        return Err(AlignedDeviceError::InsufficientSlack {
            raw_ptr,
            raw_bytes,
            aligned_ptr: interior_ptr,
            logical_bytes,
            offset: interior_offset,
        });
    }
    interior_ptr
        .checked_add(logical_bytes)
        .ok_or(AlignedDeviceError::Overflow)?;
    Ok(AlignedDeviceInterior {
        raw_ptr,
        raw_bytes,
        interior_ptr,
        interior_offset,
        logical_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_bytes_skips_pad_only_for_nonzero_exact_2m_multiples() {
        const MIB: usize = 1024 * 1024;
        for exact_2m in [2 * MIB, 4 * MIB, 16 * MIB, 120 * MIB] {
            assert!(is_exact_2m_multiple(exact_2m));
            assert_eq!(aligned_64k_pad(exact_2m), 0);
            assert_eq!(aligned_64k_backing_bytes(exact_2m), exact_2m);
            assert_eq!(aligned_64k_raw_bytes(exact_2m).unwrap(), exact_2m);
            assert_eq!(aligned_64k_pad_u64(exact_2m as u64), 0);
            assert_eq!(aligned_64k_backing_bytes_u64(exact_2m as u64), exact_2m as u64);
            assert_eq!(aligned_64k_raw_bytes_u64(exact_2m as u64).unwrap(), exact_2m as u64);
        }
        for non_2m in [
            1usize,
            4096,
            65_536,
            655_360,
            MIB,
            2 * MIB + 65_536,
            3 * MIB,
        ] {
            assert!(!is_exact_2m_multiple(non_2m));
            assert_eq!(aligned_64k_pad(non_2m), DEVICE_ALIGN_64K_PAD);
            assert_eq!(aligned_64k_backing_bytes(non_2m), non_2m + DEVICE_ALIGN_64K_PAD);
            assert_eq!(aligned_64k_raw_bytes(non_2m).unwrap(), non_2m + DEVICE_ALIGN_64K_PAD);
            assert_eq!(aligned_64k_pad_u64(non_2m as u64), DEVICE_ALIGN_64K_PAD_U64);
            assert_eq!(
                aligned_64k_backing_bytes_u64(non_2m as u64),
                non_2m as u64 + DEVICE_ALIGN_64K_PAD_U64
            );
            assert_eq!(
                aligned_64k_raw_bytes_u64(non_2m as u64).unwrap(),
                non_2m as u64 + DEVICE_ALIGN_64K_PAD_U64
            );
        }
        // Zero is never treated as a 2 MiB multiple.
        assert!(!is_exact_2m_multiple(0));
        assert!(!is_exact_2m_multiple_u64(0));
        assert_eq!(aligned_64k_pad(0), DEVICE_ALIGN_64K_PAD);
        assert_eq!(aligned_64k_pad_u64(0), DEVICE_ALIGN_64K_PAD_U64);
        assert_eq!(aligned_64k_backing_bytes(0), DEVICE_ALIGN_64K_PAD);
        assert_eq!(aligned_64k_backing_bytes_u64(0), DEVICE_ALIGN_64K_PAD_U64);
        assert_eq!(aligned_64k_raw_bytes(0), Err(AlignedDeviceError::ZeroLength));
        assert_eq!(
            aligned_64k_raw_bytes_u64(0),
            Err(AlignedDeviceError::ZeroLength)
        );
        assert_eq!(
            aligned_64k_raw_bytes(usize::MAX),
            Err(AlignedDeviceError::Overflow)
        );
        assert_eq!(
            aligned_64k_raw_bytes_u64(u64::MAX),
            Err(AlignedDeviceError::Overflow)
        );
    }

    #[test]
    fn interior_is_64k_aligned_for_every_raw_offset_and_rejects_short_backing() {
        let base = 0x10_0000usize;
        for logical in [1usize, 256, 10_240, 65_536, 655_360, 1024 * 1024, 3 * 1024 * 1024] {
            let raw_bytes = aligned_64k_raw_bytes(logical).unwrap();
            assert_eq!(raw_bytes, logical + DEVICE_ALIGN_64K_PAD);
            for offset in [0usize, 1, 16, 256, 4096, 32_768, 65_280, 65_535] {
                let raw_ptr = base + offset;
                let interior = aligned_64k_interior(raw_ptr, raw_bytes, logical).unwrap();
                assert_eq!(interior.interior_ptr % DEVICE_ALIGN_64K, 0);
                assert_eq!(interior.logical_bytes, logical);
                assert_eq!(interior.interior_offset, interior.interior_ptr - raw_ptr);
                assert!(interior.interior_offset < DEVICE_ALIGN_64K);
                assert!(interior.interior_ptr >= raw_ptr);
                assert!(interior.interior_ptr + logical <= raw_ptr + raw_bytes);
            }
        }
        assert_eq!(
            aligned_64k_interior(0, 65_536 + 256, 256),
            Err(AlignedDeviceError::NullPointer)
        );
        assert_eq!(
            aligned_64k_interior(base + 256, 65_536 + 256, 0),
            Err(AlignedDeviceError::ZeroLength)
        );
        assert_eq!(
            aligned_64k_interior(base + 256, 0, 256),
            Err(AlignedDeviceError::ZeroLength)
        );
        assert!(matches!(
            aligned_64k_interior(base + 256, 65_280, 256),
            Err(AlignedDeviceError::InsufficientSlack { .. })
        ));
    }

    #[test]
    fn zero_pad_2m_multiple_accepts_aligned_shift_zero_and_fails_closed_when_unaligned() {
        const MIB: usize = 1024 * 1024;
        let base = 0x20_0000usize;
        for logical in [2 * MIB, 4 * MIB, 16 * MIB, 120 * MIB] {
            let raw_bytes = aligned_64k_raw_bytes(logical).unwrap();
            assert_eq!(raw_bytes, logical);
            for aligned_ptr in [base, base + DEVICE_ALIGN_64K, base + 2 * MIB] {
                let interior = aligned_64k_interior(aligned_ptr, raw_bytes, logical).unwrap();
                assert_eq!(interior.interior_ptr, aligned_ptr);
                assert_eq!(interior.interior_offset, 0);
                assert_eq!(interior.raw_bytes, logical);
                assert_eq!(interior.logical_bytes, logical);
            }
            for bad_offset in [1usize, 256, 512, 4096, 32_768, 65_280] {
                let err = aligned_64k_interior(base + bad_offset, raw_bytes, logical).unwrap_err();
                assert_eq!(
                    err,
                    AlignedDeviceError::UnalignedZeroPad {
                        raw_ptr: base + bad_offset,
                        logical_bytes: logical,
                        offset: bad_offset,
                        required_align: DEVICE_ALIGN_64K,
                    }
                );
            }
        }
    }
}
