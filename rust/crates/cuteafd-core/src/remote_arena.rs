//! Core RemoteArena contracts shared across FFI, transport, and admission (RFC #425 R2).
//!
//! Covers:
//! - Protocol & geometry constants (2 MiB THP, 2 MiB stripe, 4 QPs, 256/16 window/chain).
//! - Named memory-ledger owners (`remote-arena/kv`, `remote-arena/engram`,
//!   `remote-arena/registration`, strictly zero `other_bytes`).
//! - 4 KiB dma-buf over-allocation and interior alignment math (RFC B2).
//! - Two-phase allocation -> commit/abort decision contracts (RFC §2, B4).

use crate::memory_layout::{MemoryKind, Tag};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use thiserror::Error;

/// Strict Spark arena transparent huge page backing size (2 MiB; no 4 KiB fallback, RFC I4).
pub const REMOTE_ARENA_THP_BYTES: usize = 2 * 1024 * 1024;
/// Virtual stripe unit across Spark ranks (2 MiB, RFC §4a, N3).
pub const REMOTE_ARENA_STRIPE_BYTES: usize = 2 * 1024 * 1024;
/// Default RC QP count per RemoteArena set (`engram-decode`, `engram-prefill`, `kv`).
pub const REMOTE_ARENA_DEFAULT_QPS: u32 = 4;
/// Default send-queue WR window per QP (RFC §1). Native SQ allocates `window + 1` for drain marker.
pub const REMOTE_ARENA_DEFAULT_WINDOW: u32 = 256;
/// Maximum WRs posted in one single-opcode doorbell chain (RFC §1).
pub const REMOTE_ARENA_MAX_CHAIN: usize = 16;
/// Maximum CQEs polled in one FFI call (RFC §1).
pub const REMOTE_ARENA_MAX_POLL: usize = 32;
/// Required host-page alignment for GPUDirect dma-buf exports (RFC B2).
pub const REMOTE_ARENA_DMABUF_ALIGN: usize = 4096;
/// Upper bound on RC QP error-drain wait (milliseconds, RFC §3).
pub const REMOTE_ARENA_DRAIN_BOUND_MS: u64 = 500;
/// Maximum census discrepancy allowed between `grant + registration` and measured delta (16 MiB, RFC §2).
pub const REMOTE_ARENA_CENSUS_TOLERANCE_BYTES: u64 = 16 * 1024 * 1024;

/// Named owner label for Spark prefix KV arena storage (`MemoryKind::Prefix`).
pub const OWNER_REMOTE_ARENA_KV: &str = "remote-arena/kv";
/// Named owner label for Spark Remote Engram arena storage (`MemoryKind::Tables`).
pub const OWNER_REMOTE_ARENA_ENGRAM: &str = "remote-arena/engram";
/// Named owner label for NIC/kernel `ib_umem` + MTT registration overhead (`MemoryKind::Transport`).
pub const OWNER_REMOTE_ARENA_REGISTRATION: &str = "remote-arena/registration";

/// Logical owner of a Spark-side RemoteArena backing (RFC §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemoteArenaOwner {
    Kv,
    Engram,
}

impl RemoteArenaOwner {
    pub const fn owner_name(self) -> &'static str {
        match self {
            Self::Kv => OWNER_REMOTE_ARENA_KV,
            Self::Engram => OWNER_REMOTE_ARENA_ENGRAM,
        }
    }

    pub const fn memory_kind(self) -> MemoryKind {
        match self {
            Self::Kv => MemoryKind::Prefix,
            Self::Engram => MemoryKind::Tables,
        }
    }

    pub const fn tag(self) -> Tag {
        Tag::new(self.memory_kind(), self.owner_name())
    }
}

/// Tag for kernel/HCA registration overhead (`remote-arena/registration`).
pub const fn registration_owner_tag() -> Tag {
    Tag::new(MemoryKind::Transport, OWNER_REMOTE_ARENA_REGISTRATION)
}

/// Typed errors for RemoteArena geometry, registration overhead, and alignment math.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RemoteArenaContractError {
    #[error("RemoteArena byte size {bytes} must be nonzero and a multiple of 2 MiB ({thp_bytes})")]
    UnalignedArenaSize { bytes: u64, thp_bytes: u64 },
    #[error("RemoteArena requires 2 MiB THP backing ({expected} B), refusing {actual} B page size (no 4 KiB fallback)")]
    UnsupportedHugePageSize { expected: u64, actual: u64 },
    #[error("invalid host base page size {page_bytes}")]
    InvalidBasePageSize { page_bytes: u64 },
    #[error("RemoteArena arithmetic overflow")]
    Overflow,
}

/// Models NIC/kernel registration metadata overhead (`remote-arena/registration`) strictly as
/// a function of `(arena_bytes, 2 MiB)` (RFC I4; refuses any non-2 MiB huge-page size).
///
/// Under 2 MiB THP, each 2 MiB huge page is charged a flat 136 B:
/// - 8 B mlx5 MTT entry,
/// - 64 B kernel `ib_umem`/`sg_table` scatterlist entry, and
/// - 64 B kernel xarray/page-tracking overhead.
///
/// The total (`(arena_bytes / 2 MiB) * 136 B`) is then rounded up to `base_page_bytes` so
/// every non-empty registration reports at least one host base page. For 31.5 GiB (16,128
/// 2 MiB huge pages) this yields 2,195,456 B (~2.1 MiB, matching the RFC §2 / I4 "few MiB"
/// budget under 2 MiB THP, vs ~126 MiB under 4 KiB fallback).
pub fn registration_overhead_bytes(
    arena_bytes: u64,
    base_page_bytes: u64,
    huge_page_bytes: u64,
) -> Result<u64, RemoteArenaContractError> {
    let thp = REMOTE_ARENA_THP_BYTES as u64;
    if huge_page_bytes != thp {
        return Err(RemoteArenaContractError::UnsupportedHugePageSize {
            expected: thp,
            actual: huge_page_bytes,
        });
    }
    if base_page_bytes == 0 || !base_page_bytes.is_power_of_two() || base_page_bytes > thp {
        return Err(RemoteArenaContractError::InvalidBasePageSize {
            page_bytes: base_page_bytes,
        });
    }
    if arena_bytes == 0 || arena_bytes % thp != 0 {
        return Err(RemoteArenaContractError::UnalignedArenaSize {
            bytes: arena_bytes,
            thp_bytes: thp,
        });
    }
    let huge_pages = arena_bytes / thp;
    // Per 2 MiB huge page: 8 B mlx5 MTT entry + 64 B kernel sg/umem entry + 64 B xarray/page overhead.
    const PER_HUGE_PAGE_BYTES: u64 = 136;
    let raw = huge_pages
        .checked_mul(PER_HUGE_PAGE_BYTES)
        .ok_or(RemoteArenaContractError::Overflow)?;
    // Round up to base_page_bytes so every non-empty registration reports at least one page.
    let rem = raw % base_page_bytes;
    if rem == 0 {
        Ok(raw)
    } else {
        raw.checked_add(base_page_bytes - rem)
            .ok_or(RemoteArenaContractError::Overflow)
    }
}

/// Named-owner accounting snapshot for one or more RemoteArenas. Every byte belongs to
/// `remote-arena/kv`, `remote-arena/engram`, or `remote-arena/registration`; `other_bytes`
/// is structurally guaranteed to be zero (RFC §2, G6).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteArenaAccounting {
    pub kv_bytes: u64,
    pub engram_bytes: u64,
    pub registration_bytes: u64,
}

impl RemoteArenaAccounting {
    pub fn for_arena(owner: RemoteArenaOwner, arena_bytes: u64, registration_bytes: u64) -> Self {
        match owner {
            RemoteArenaOwner::Kv => Self {
                kv_bytes: arena_bytes,
                engram_bytes: 0,
                registration_bytes,
            },
            RemoteArenaOwner::Engram => Self {
                kv_bytes: 0,
                engram_bytes: arena_bytes,
                registration_bytes,
            },
        }
    }

    pub const fn other_bytes(&self) -> u64 {
        0
    }

    pub fn total_bytes(&self) -> u64 {
        self.kv_bytes
            .saturating_add(self.engram_bytes)
            .saturating_add(self.registration_bytes)
    }

    pub fn named_entries(&self) -> Vec<(&'static str, MemoryKind, u64)> {
        let mut entries = Vec::with_capacity(3);
        if self.kv_bytes > 0 {
            entries.push((OWNER_REMOTE_ARENA_KV, MemoryKind::Prefix, self.kv_bytes));
        }
        if self.engram_bytes > 0 {
            entries.push((OWNER_REMOTE_ARENA_ENGRAM, MemoryKind::Tables, self.engram_bytes));
        }
        if self.registration_bytes > 0 {
            entries.push((
                OWNER_REMOTE_ARENA_REGISTRATION,
                MemoryKind::Transport,
                self.registration_bytes,
            ));
        }
        entries
    }

    pub fn add_assign(&mut self, other: Self) {
        self.kv_bytes = self.kv_bytes.saturating_add(other.kv_bytes);
        self.engram_bytes = self.engram_bytes.saturating_add(other.engram_bytes);
        self.registration_bytes = self.registration_bytes.saturating_add(other.registration_bytes);
    }
}

/// Typed errors for GPUDirect dma-buf 4 KiB over-allocation and interior alignment math (RFC B2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum DmabufAlignmentError {
    #[error("dma-buf logical byte size must be nonzero")]
    ZeroLength,
    #[error("dma-buf raw pointer must be non-null")]
    NullPointer,
    #[error("dma-buf page alignment {page_bytes} must be a power of two >= 4096")]
    InvalidPageSize { page_bytes: usize },
    #[error("dma-buf alignment arithmetic overflow")]
    Overflow,
    #[error(
        "raw buffer [{raw_ptr:#x}, +{raw_bytes}) lacks slack for aligned interior [{aligned_ptr:#x}, +{aligned_bytes}) (offset {offset})"
    )]
    InsufficientSlack {
        raw_ptr: usize,
        raw_bytes: usize,
        aligned_ptr: usize,
        aligned_bytes: usize,
        offset: usize,
    },
}

/// Validated host-page-aligned interior range inside a raw GPU allocation (RFC B2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmabufInterior {
    pub raw_ptr: usize,
    pub raw_bytes: usize,
    pub interior_ptr: usize,
    pub interior_offset: usize,
    pub interior_bytes: usize,
    pub logical_bytes: usize,
}

fn validate_dmabuf_page(page_bytes: usize) -> Result<(), DmabufAlignmentError> {
    if page_bytes < REMOTE_ARENA_DMABUF_ALIGN || !page_bytes.is_power_of_two() {
        return Err(DmabufAlignmentError::InvalidPageSize { page_bytes });
    }
    Ok(())
}

fn align_up_usize(value: usize, align: usize) -> Result<usize, DmabufAlignmentError> {
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(DmabufAlignmentError::Overflow)
}

/// Aligned export length for `logical_bytes` (e.g. 256 B scratch -> 4 KiB,
/// V4.1 BackboneMark 2,720,064 B -> 2,723,840 B, DraftMark 202,752 B -> 204,800 B).
pub fn dmabuf_aligned_export_bytes(
    logical_bytes: usize,
    page_bytes: usize,
) -> Result<usize, DmabufAlignmentError> {
    validate_dmabuf_page(page_bytes)?;
    if logical_bytes == 0 {
        return Err(DmabufAlignmentError::ZeroLength);
    }
    align_up_usize(logical_bytes, page_bytes)
}

/// Raw device allocation size required so ANY sub-page raw base (e.g. 256 B `cudaMalloc`)
/// contains a host-page-aligned interior of `align_up(logical_bytes, page_bytes)` (RFC B2).
pub fn dmabuf_overalloc_bytes(
    logical_bytes: usize,
    page_bytes: usize,
) -> Result<usize, DmabufAlignmentError> {
    let aligned = dmabuf_aligned_export_bytes(logical_bytes, page_bytes)?;
    aligned
        .checked_add(page_bytes)
        .ok_or(DmabufAlignmentError::Overflow)
}

/// Computes the host-page-aligned interior range `[interior_ptr, interior_ptr + interior_bytes)`
/// strictly contained inside `[raw_ptr, raw_ptr + raw_bytes)` (RFC B2). Never exports padding
/// beyond the caller's allocation or into a neighbor's allocation.
pub fn dmabuf_interior_range(
    raw_ptr: usize,
    raw_bytes: usize,
    logical_bytes: usize,
    page_bytes: usize,
) -> Result<DmabufInterior, DmabufAlignmentError> {
    validate_dmabuf_page(page_bytes)?;
    if raw_ptr == 0 {
        return Err(DmabufAlignmentError::NullPointer);
    }
    if logical_bytes == 0 || raw_bytes == 0 {
        return Err(DmabufAlignmentError::ZeroLength);
    }
    let interior_bytes = align_up_usize(logical_bytes, page_bytes)?;
    let interior_ptr = align_up_usize(raw_ptr, page_bytes)?;
    let interior_offset = interior_ptr - raw_ptr;
    let end_offset = interior_offset
        .checked_add(interior_bytes)
        .ok_or(DmabufAlignmentError::Overflow)?;
    if end_offset > raw_bytes {
        return Err(DmabufAlignmentError::InsufficientSlack {
            raw_ptr,
            raw_bytes,
            aligned_ptr: interior_ptr,
            aligned_bytes: interior_bytes,
            offset: interior_offset,
        });
    }
    interior_ptr
        .checked_add(interior_bytes)
        .ok_or(DmabufAlignmentError::Overflow)?;
    Ok(DmabufInterior {
        raw_ptr,
        raw_bytes,
        interior_ptr,
        interior_offset,
        interior_bytes,
        logical_bytes,
    })
}

/// Planner grant for one Spark-resident RemoteArena owner (RFC §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteArenaGrant {
    pub owner: RemoteArenaOwner,
    pub bytes: usize,
}

/// Typed refusal reasons returned by Phase 1 allocation/registration (RFC §2, B4, I4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RemoteArenaRefusal {
    #[error("arena byte size {bytes} must be nonzero and 2 MiB-aligned")]
    InvalidSize { bytes: usize },
    #[error("2 MiB THP is unavailable on host: {detail}")]
    ThpUnavailable { detail: String },
    #[error("2 MiB THP smaps verification failed (no 4 KiB fallback): {detail}")]
    ThpVerificationFailed { detail: String },
    #[error("insufficient measured memory headroom: required {required_bytes} B, admissible {admissible_bytes} B")]
    InsufficientHeadroom {
        required_bytes: u64,
        admissible_bytes: u64,
    },
    #[error(
        "RLIMIT_MEMLOCK ({limit_bytes} B) below required pinned bytes ({total} B = {already_pinned_bytes} B already pinned + {arena_bytes} B arena)",
        total = already_pinned_bytes.saturating_add(*arena_bytes)
    )]
    MemlockInsufficient {
        limit_bytes: u64,
        already_pinned_bytes: u64,
        arena_bytes: u64,
    },
    #[error("RDMA memory registration failed: {detail}")]
    RegistrationFailed { detail: String },
}

/// Per-rank Phase 1 outcome reported to the coordinator (RFC §2, B4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum RemoteArenaPhase1Outcome {
    Allocated {
        rkey: u32,
        registration_bytes: u64,
    },
    Refused {
        reason: RemoteArenaRefusal,
    },
}

/// Full Phase 1 admission report from one Spark rank for one owner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteArenaPhase1Report {
    pub rank: usize,
    pub owner: RemoteArenaOwner,
    pub bytes: usize,
    pub outcome: RemoteArenaPhase1Outcome,
}

/// Coordinator two-phase decision across all participating ranks (RFC §2, B4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteArenaDecision {
    Commit,
    Abort {
        failed_ranks: Vec<(usize, RemoteArenaRefusal)>,
        missing_ranks: Vec<usize>,
        duplicate_ranks: Vec<usize>,
        mismatched_ranks: Vec<usize>,
    },
}

/// Pure two-phase commit/abort rule (RFC §2, B4): commit if and only if EVERY expected rank
/// `0..expected_ranks` reported `Allocated` matching `grant` with no duplicates or gaps.
pub fn decide_two_phase(
    grant: RemoteArenaGrant,
    expected_ranks: usize,
    reports: &[RemoteArenaPhase1Report],
) -> RemoteArenaDecision {
    if expected_ranks == 0 {
        return RemoteArenaDecision::Abort {
            failed_ranks: Vec::new(),
            missing_ranks: Vec::new(),
            duplicate_ranks: Vec::new(),
            mismatched_ranks: Vec::new(),
        };
    }
    let mut seen = BTreeSet::new();
    let mut failed_ranks = Vec::new();
    let mut duplicate_ranks = Vec::new();
    let mut mismatched_ranks = Vec::new();

    for report in reports {
        if report.rank >= expected_ranks {
            mismatched_ranks.push(report.rank);
            continue;
        }
        if !seen.insert(report.rank) {
            duplicate_ranks.push(report.rank);
        }
        if report.owner != grant.owner || report.bytes != grant.bytes {
            mismatched_ranks.push(report.rank);
            continue;
        }
        if let RemoteArenaPhase1Outcome::Refused { reason } = &report.outcome {
            failed_ranks.push((report.rank, reason.clone()));
        }
    }

    let missing_ranks: Vec<usize> = (0..expected_ranks)
        .filter(|rank| !seen.contains(rank))
        .collect();

    if failed_ranks.is_empty()
        && missing_ranks.is_empty()
        && duplicate_ranks.is_empty()
        && mismatched_ranks.is_empty()
    {
        RemoteArenaDecision::Commit
    } else {
        RemoteArenaDecision::Abort {
            failed_ranks,
            missing_ranks,
            duplicate_ranks,
            mismatched_ranks,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dmabuf_interior_matches_rfc_b2_examples() {
        // V4.1 BackboneMark: 2,720,064 B (% 4096 = 320) -> 2,723,840 B aligned, +4096 raw.
        let backbone_logical = 2_720_064;
        let backbone_raw = dmabuf_overalloc_bytes(backbone_logical, 4096).unwrap();
        assert_eq!(backbone_raw, 2_723_840 + 4096);
        for sub_page_offset in [0usize, 256, 512, 3840, 4095] {
            let base = 0x10_0000 + sub_page_offset;
            let interior =
                dmabuf_interior_range(base, backbone_raw, backbone_logical, 4096).unwrap();
            assert_eq!(interior.interior_ptr % 4096, 0);
            assert_eq!(interior.interior_bytes, 2_723_840);
            assert!(interior.interior_ptr >= base);
            assert!(interior.interior_offset + interior.interior_bytes <= backbone_raw);
        }

        // V4.1 DRAFT_MARK_BYTES: 202,752 B (% 4096 = 2048) -> 204,800 B aligned.
        let draft_raw = dmabuf_overalloc_bytes(202_752, 4096).unwrap();
        assert_eq!(draft_raw, 204_800 + 4096);
        let draft = dmabuf_interior_range(0x20_0100, draft_raw, 202_752, 4096).unwrap();
        assert_eq!(draft.interior_ptr, 0x20_1000);
        assert_eq!(draft.interior_bytes, 204_800);

        // GLM-5 / MiniMax 256 B scratch -> 4096 B interior, 8192 B raw.
        let scratch_raw = dmabuf_overalloc_bytes(256, 4096).unwrap();
        assert_eq!(scratch_raw, 8192);
        let scratch = dmabuf_interior_range(0x30_0100, scratch_raw, 256, 4096).unwrap();
        assert_eq!(scratch.interior_ptr, 0x30_1000);
        assert_eq!(scratch.interior_bytes, 4096);
        assert_eq!(scratch.interior_offset, 3840);
    }

    #[test]
    fn dmabuf_interior_rejects_undersized_unaligned_and_overflow() {
        // Sub-page pointer without slack fails closed.
        let err = dmabuf_interior_range(0x10_0100, 4096, 256, 4096).unwrap_err();
        assert!(matches!(err, DmabufAlignmentError::InsufficientSlack { .. }));

        // Exact page-aligned base with exact aligned length succeeds without slack.
        let exact = dmabuf_interior_range(0x10_0000, 4096, 256, 4096).unwrap();
        assert_eq!(exact.interior_ptr, 0x10_0000);
        assert_eq!(exact.interior_offset, 0);
        assert_eq!(exact.interior_bytes, 4096);

        // Edge refusals.
        assert_eq!(
            dmabuf_interior_range(0, 8192, 256, 4096),
            Err(DmabufAlignmentError::NullPointer)
        );
        assert_eq!(
            dmabuf_interior_range(0x10_0000, 8192, 0, 4096),
            Err(DmabufAlignmentError::ZeroLength)
        );
        assert_eq!(
            dmabuf_overalloc_bytes(256, 2048),
            Err(DmabufAlignmentError::InvalidPageSize { page_bytes: 2048 })
        );
        assert_eq!(
            dmabuf_overalloc_bytes(usize::MAX, 4096),
            Err(DmabufAlignmentError::Overflow)
        );
    }

    #[test]
    fn registration_overhead_enforces_strict_2mib_thp() {
        // 31.5 GiB Engram shard under 2 MiB THP -> 2,195,456 B (~2.1 MiB, well under 16 MiB census tolerance).
        let engram_31_5g = 63u64 * (1u64 << 29);
        let reg = registration_overhead_bytes(engram_31_5g, 4096, REMOTE_ARENA_THP_BYTES as u64)
            .unwrap();
        assert_eq!(reg, 2_195_456);
        assert!(reg > 0 && reg < REMOTE_ARENA_CENSUS_TOLERANCE_BYTES);
        assert_eq!(reg % 4096, 0);

        // 4 KiB fallback is strictly refused (RFC I4).
        let err = registration_overhead_bytes(engram_31_5g, 4096, 4096).unwrap_err();
        assert!(matches!(
            err,
            RemoteArenaContractError::UnsupportedHugePageSize { .. }
        ));

        // Non-2 MiB aligned arena size refused.
        let err = registration_overhead_bytes(4096, 4096, REMOTE_ARENA_THP_BYTES as u64)
            .unwrap_err();
        assert!(matches!(
            err,
            RemoteArenaContractError::UnalignedArenaSize { .. }
        ));
    }

    #[test]
    fn accounting_has_named_owners_and_zero_other_bytes() {
        let mut acc = RemoteArenaAccounting::for_arena(RemoteArenaOwner::Kv, 1 << 30, 81_920);
        acc.add_assign(RemoteArenaAccounting::for_arena(
            RemoteArenaOwner::Engram,
            63 << 29,
            2_195_456,
        ));
        assert_eq!(acc.other_bytes(), 0);
        assert_eq!(acc.total_bytes(), (1 << 30) + (63 << 29) + 81_920 + 2_195_456);
        let names: Vec<&str> = acc.named_entries().into_iter().map(|(n, _, _)| n).collect();
        assert_eq!(
            names,
            vec![
                OWNER_REMOTE_ARENA_KV,
                OWNER_REMOTE_ARENA_ENGRAM,
                OWNER_REMOTE_ARENA_REGISTRATION,
            ]
        );
    }

    #[test]
    fn two_phase_commits_only_when_all_ranks_succeed() {
        let grant = RemoteArenaGrant {
            owner: RemoteArenaOwner::Engram,
            bytes: 63 << 29,
        };
        let all_ok: Vec<_> = (0..6)
            .map(|rank| RemoteArenaPhase1Report {
                rank,
                owner: grant.owner,
                bytes: grant.bytes,
                outcome: RemoteArenaPhase1Outcome::Allocated {
                    rkey: 100 + rank as u32,
                    registration_bytes: 2_195_456,
                },
            })
            .collect();
        assert_eq!(decide_two_phase(grant, 6, &all_ok), RemoteArenaDecision::Commit);

        // One rank refused -> abort all 6 (RFC B4).
        let mut partial = all_ok.clone();
        partial[5].outcome = RemoteArenaPhase1Outcome::Refused {
            reason: RemoteArenaRefusal::ThpUnavailable {
                detail: "enabled=[never]".into(),
            },
        };
        match decide_two_phase(grant, 6, &partial) {
            RemoteArenaDecision::Abort {
                failed_ranks,
                missing_ranks,
                ..
            } => {
                assert_eq!(failed_ranks.len(), 1);
                assert_eq!(failed_ranks[0].0, 5);
                assert!(missing_ranks.is_empty());
            }
            RemoteArenaDecision::Commit => panic!("partial refusal must abort"),
        }

        // Missing rank -> abort.
        match decide_two_phase(grant, 6, &all_ok[..5]) {
            RemoteArenaDecision::Abort { missing_ranks, .. } => {
                assert_eq!(missing_ranks, vec![5]);
            }
            RemoteArenaDecision::Commit => panic!("missing rank must abort"),
        }
    }

    #[test]
    fn memlock_insufficient_refusal_reports_distinct_pinned_and_arena_bytes() {
        let refusal = RemoteArenaRefusal::MemlockInsufficient {
            limit_bytes: 4 * 1024 * 1024,
            already_pinned_bytes: 3 * 1024 * 1024,
            arena_bytes: 2 * 1024 * 1024,
        };
        let msg = refusal.to_string();
        assert!(msg.contains("4194304 B"), "missing limit_bytes in `{msg}`");
        assert!(msg.contains("5242880 B"), "missing total required bytes in `{msg}`");
        assert!(
            msg.contains("3145728 B already pinned"),
            "missing already_pinned_bytes in `{msg}`"
        );
        assert!(
            msg.contains("2097152 B arena"),
            "missing arena_bytes in `{msg}`"
        );
        let json = serde_json::to_string(&refusal).unwrap();
        let parsed: RemoteArenaRefusal = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, refusal);
    }
}
