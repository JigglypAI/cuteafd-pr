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
/// Named owner label for V4.1 coordinator pinned Engram RowCache (data + metadata, RFC §2, I6).
pub const OWNER_V41_ENGRAM_ROW_CACHE: &str = "v41/engram-row-cache";
/// Named owner label for V4.1 per-lane registered Uncached Engram scratch (RFC §4c, I6).
pub const OWNER_V41_ENGRAM_UNCACHED_SCRATCH: &str = "v41/engram-uncached-scratch";
/// Byte-exact spot-check row count per Engram column after RDMA fill (RFC §4b).
pub const ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN: usize = 1024;
/// Packed `[weight|scale]` byte width of one FP8 Engram row (256 weight + 8 scale).
pub const ENGRAM_FP8_ROW_BYTES: usize = 264;
/// Packed `[weight|scale]` byte width of one NVFP4 Engram row (128 weight + 16 scale).
pub const ENGRAM_NVFP4_ROW_BYTES: usize = 144;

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

/// Tag for V4.1 coordinator pinned Engram RowCache (`v41/engram-row-cache`).
pub const fn engram_row_cache_owner_tag() -> Tag {
    Tag::new(MemoryKind::Workspace, OWNER_V41_ENGRAM_ROW_CACHE)
}

/// Tag for V4.1 per-lane registered Uncached Engram scratch (`v41/engram-uncached-scratch`).
pub const fn engram_uncached_scratch_owner_tag() -> Tag {
    Tag::new(MemoryKind::Staging, OWNER_V41_ENGRAM_UNCACHED_SCRATCH)
}

/// Requested V4.1 Engram table placement (`ENGRAM_PLACEMENT`, RFC #425 R2 §5).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngramPlacementMode {
    #[default]
    Auto,
    Local,
    Spark,
}

impl EngramPlacementMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Local => "local",
            Self::Spark => "spark",
        }
    }
}

impl std::fmt::Display for EngramPlacementMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for EngramPlacementMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "auto" => Ok(Self::Auto),
            "local" => Ok(Self::Local),
            "spark" => Ok(Self::Spark),
            other => Err(format!(
                "invalid ENGRAM_PLACEMENT `{other}`: must be auto, local, or spark"
            )),
        }
    }
}

/// Effective runtime V4.1 Engram placement after admission resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ResolvedEngramPlacement {
    Local,
    Spark,
}

impl ResolvedEngramPlacement {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Spark => "spark",
        }
    }
}

impl std::fmt::Display for ResolvedEngramPlacement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed resolution outcome for `ENGRAM_PLACEMENT` with one human-readable reason (RFC §5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngramPlacementDecision {
    pub requested: EngramPlacementMode,
    pub resolved: ResolvedEngramPlacement,
    pub reason: String,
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
    #[error("invalid RemoteArena Engram column layout: {detail}")]
    InvalidColumnLayout { detail: String },
    #[error("RemoteArena Engram row {row} out of range for layer {layer} ({rows} rows)")]
    RowOutOfRange { layer: usize, row: u64, rows: u64 },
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

/// Byte-balanced assignment of one Engram `(layer, column)` into a Spark rank's RemoteArena
/// (RFC #425 R2 §4b). All offsets are 64-bit byte offsets from the rank's IOVA-0 arena base.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngramColumnAssignment {
    pub layer: usize,
    pub column: usize,
    pub row_start: u64,
    pub row_count: u64,
    pub rank: usize,
    pub remote_base_offset: u64,
    pub byte_len: u64,
}

/// Resolved 64-bit RemoteArena byte address for one Engram row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteRowLocation {
    pub rank: usize,
    pub column: usize,
    pub row_in_column: u64,
    pub remote_offset: u64,
    pub row_bytes: u32,
}

/// Deterministic column-to-Spark rank byte map covering all Engram layers (RFC §4b).
///
/// Supports both FP8 (`264 B/row = 256 weight + 8 scale`) and NVFP4 (`144 B/row = 128 weight + 16 scale`)
/// packed `[weight|scale]` rows. Columns are assigned greedily by byte length (LPT, tie-broken
/// deterministically by `(layer, column)`) to the least-loaded Spark rank, and every rank receives
/// the same 2 MiB THP-aligned [`Self::per_rank_arena_bytes`] grant for two-phase admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramColumnMap {
    row_bytes: usize,
    num_ranks: usize,
    layers: Vec<Vec<EngramColumnAssignment>>,
    layer_rows: Vec<u64>,
    rank_used_bytes: Vec<u64>,
    per_rank_arena_bytes: usize,
}

impl EngramColumnMap {
    /// Builds the official DeepSeek V4.1 column map over layers 1 and 14 (`engram.rs:64-75`)
    /// for `row_bytes` (`ENGRAM_FP8_ROW_BYTES = 264` or `ENGRAM_NVFP4_ROW_BYTES = 144`).
    pub fn for_v41(row_bytes: usize, num_ranks: usize) -> Result<Self, RemoteArenaContractError> {
        let primes = crate::engram_column_primes();
        let layer_slices: [&[u64]; 2] = [&primes[0][..], &primes[1][..]];
        Self::from_layer_columns(&layer_slices, row_bytes, num_ranks)
    }

    /// Builds a column-to-Spark rank byte map for arbitrary per-layer column row counts
    /// (used directly by both official V4.1 and compact deterministic CPU tests).
    pub fn from_layer_columns(
        layer_columns: &[&[u64]],
        row_bytes: usize,
        num_ranks: usize,
    ) -> Result<Self, RemoteArenaContractError> {
        if layer_columns.is_empty() {
            return Err(RemoteArenaContractError::InvalidColumnLayout {
                detail: "at least one Engram layer is required".into(),
            });
        }
        if num_ranks == 0 {
            return Err(RemoteArenaContractError::InvalidColumnLayout {
                detail: "at least one Spark rank is required".into(),
            });
        }
        if row_bytes == 0 || u32::try_from(row_bytes).is_err() {
            return Err(RemoteArenaContractError::InvalidColumnLayout {
                detail: format!("invalid Engram row_bytes {row_bytes}"),
            });
        }

        #[derive(Clone, Copy)]
        struct PendingCol {
            layer: usize,
            column: usize,
            row_start: u64,
            row_count: u64,
            byte_len: u64,
        }

        let mut pending = Vec::new();
        let mut layer_rows = Vec::with_capacity(layer_columns.len());
        let mut layer_col_counts = Vec::with_capacity(layer_columns.len());
        for (layer, cols) in layer_columns.iter().enumerate() {
            if cols.is_empty() {
                return Err(RemoteArenaContractError::InvalidColumnLayout {
                    detail: format!("Engram layer {layer} has zero columns"),
                });
            }
            let mut row_cursor = 0u64;
            for (column, &row_count) in cols.iter().enumerate() {
                if row_count == 0 {
                    return Err(RemoteArenaContractError::InvalidColumnLayout {
                        detail: format!("Engram layer {layer} column {column} has zero rows"),
                    });
                }
                let byte_len = row_count
                    .checked_mul(row_bytes as u64)
                    .ok_or(RemoteArenaContractError::Overflow)?;
                pending.push(PendingCol {
                    layer,
                    column,
                    row_start: row_cursor,
                    row_count,
                    byte_len,
                });
                row_cursor = row_cursor
                    .checked_add(row_count)
                    .ok_or(RemoteArenaContractError::Overflow)?;
            }
            layer_rows.push(row_cursor);
            layer_col_counts.push(cols.len());
        }

        // LPT greedy assignment by byte length (descending), tie-broken by `(layer, column)` ascending.
        pending.sort_by(|a, b| {
            b.byte_len
                .cmp(&a.byte_len)
                .then_with(|| a.layer.cmp(&b.layer))
                .then_with(|| a.column.cmp(&b.column))
        });

        let mut rank_used_bytes = vec![0u64; num_ranks];
        let mut assigned: Vec<Vec<Option<EngramColumnAssignment>>> = layer_col_counts
            .iter()
            .map(|&n| vec![None; n])
            .collect();

        for col in pending {
            let (best_rank, &base_offset) = rank_used_bytes
                .iter()
                .enumerate()
                .min_by_key(|&(rank, &bytes)| (bytes, rank))
                .expect("num_ranks > 0");
            let new_used = base_offset
                .checked_add(col.byte_len)
                .ok_or(RemoteArenaContractError::Overflow)?;
            rank_used_bytes[best_rank] = new_used;
            assigned[col.layer][col.column] = Some(EngramColumnAssignment {
                layer: col.layer,
                column: col.column,
                row_start: col.row_start,
                row_count: col.row_count,
                rank: best_rank,
                remote_base_offset: base_offset,
                byte_len: col.byte_len,
            });
        }

        let layers: Vec<Vec<EngramColumnAssignment>> = assigned
            .into_iter()
            .map(|cols| cols.into_iter().map(|c| c.expect("assigned")).collect())
            .collect();

        let max_used = rank_used_bytes.iter().copied().max().unwrap_or(0);
        let thp = REMOTE_ARENA_THP_BYTES as u64;
        let rem = max_used % thp;
        let aligned_u64 = if rem == 0 {
            max_used
        } else {
            max_used
                .checked_add(thp - rem)
                .ok_or(RemoteArenaContractError::Overflow)?
        };
        let per_rank_arena_bytes =
            usize::try_from(aligned_u64).map_err(|_| RemoteArenaContractError::Overflow)?;

        Ok(Self {
            row_bytes,
            num_ranks,
            layers,
            layer_rows,
            rank_used_bytes,
            per_rank_arena_bytes,
        })
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn num_ranks(&self) -> usize {
        self.num_ranks
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn layer_rows(&self, layer: usize) -> Option<u64> {
        self.layer_rows.get(layer).copied()
    }

    pub fn layer_columns(&self, layer: usize) -> Option<&[EngramColumnAssignment]> {
        self.layers.get(layer).map(Vec::as_slice)
    }

    pub fn all_columns(&self) -> impl Iterator<Item = &EngramColumnAssignment> {
        self.layers.iter().flat_map(|cols| cols.iter())
    }

    pub fn rank_used_bytes(&self, rank: usize) -> Option<u64> {
        self.rank_used_bytes.get(rank).copied()
    }

    pub fn total_payload_bytes(&self) -> u64 {
        self.rank_used_bytes.iter().copied().sum()
    }

    /// Uniform 2 MiB THP-aligned arena size allocated on every Spark rank.
    pub fn per_rank_arena_bytes(&self) -> usize {
        self.per_rank_arena_bytes
    }

    /// Two-phase `RemoteArenaGrant` for `remote-arena/engram` on every Spark rank.
    pub fn per_rank_grant(&self) -> RemoteArenaGrant {
        RemoteArenaGrant {
            owner: RemoteArenaOwner::Engram,
            bytes: self.per_rank_arena_bytes,
        }
    }

    /// Per-rank named Spark ledger accounting (`remote-arena/engram` + `remote-arena/registration`,
    /// `other_bytes == 0`).
    pub fn per_rank_accounting(
        &self,
        base_page_bytes: u64,
    ) -> Result<RemoteArenaAccounting, RemoteArenaContractError> {
        let arena_bytes = self.per_rank_arena_bytes as u64;
        let reg = registration_overhead_bytes(
            arena_bytes,
            base_page_bytes,
            REMOTE_ARENA_THP_BYTES as u64,
        )?;
        Ok(RemoteArenaAccounting::for_arena(
            RemoteArenaOwner::Engram,
            arena_bytes,
            reg,
        ))
    }

    /// Resolves `(layer, row)` to its exact 64-bit `(rank, remote_offset)` inside the Spark arena.
    pub fn locate(&self, layer: usize, row: u64) -> Result<RemoteRowLocation, RemoteArenaContractError> {
        let cols = self.layers.get(layer).ok_or_else(|| {
            RemoteArenaContractError::InvalidColumnLayout {
                detail: format!("Engram layer {layer} out of range (layers={})", self.layers.len()),
            }
        })?;
        let rows = self.layer_rows[layer];
        if row >= rows {
            return Err(RemoteArenaContractError::RowOutOfRange { layer, row, rows });
        }
        let idx = cols.partition_point(|c| c.row_start <= row);
        debug_assert!(idx > 0);
        let col = &cols[idx - 1];
        let row_in_column = row - col.row_start;
        debug_assert!(row_in_column < col.row_count);
        let byte_delta = row_in_column
            .checked_mul(self.row_bytes as u64)
            .ok_or(RemoteArenaContractError::Overflow)?;
        let remote_offset = col
            .remote_base_offset
            .checked_add(byte_delta)
            .ok_or(RemoteArenaContractError::Overflow)?;
        Ok(RemoteRowLocation {
            rank: col.rank,
            column: col.column,
            row_in_column,
            remote_offset,
            row_bytes: self.row_bytes as u32,
        })
    }

    /// Deterministic `min(row_count, 1024)` distinct global row IDs spanning `col`, always
    /// including both endpoints (`row_start` and `row_start + row_count - 1`) plus uniform
    /// interior coverage for the post-fill byte-exact spot-check (RFC §4b).
    pub fn spot_check_rows(col: &EngramColumnAssignment) -> Vec<u64> {
        let count = col.row_count.min(ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN as u64) as usize;
        if count == 0 {
            return Vec::new();
        }
        if col.row_count <= ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN as u64 {
            return (col.row_start..col.row_start + col.row_count).collect();
        }
        let span = u128::from(col.row_count - 1);
        let denom = (ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN - 1) as u128;
        let mut out = Vec::with_capacity(ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN);
        for i in 0..ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN {
            let local = ((i as u128 * span) / denom) as u64;
            out.push(col.row_start + local);
        }
        out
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

    #[test]
    fn engram_column_map_balances_fp8_and_nvfp4_across_6_ranks_with_64bit_offsets() {
        for (row_bytes, expected_total) in [
            (
                ENGRAM_FP8_ROW_BYTES,
                (crate::ENGRAM_ROWS[0] + crate::ENGRAM_ROWS[1]) * 264,
            ),
            (
                ENGRAM_NVFP4_ROW_BYTES,
                (crate::ENGRAM_ROWS[0] + crate::ENGRAM_ROWS[1]) * 144,
            ),
        ] {
            let map = EngramColumnMap::for_v41(row_bytes, 6).unwrap();
            assert_eq!(map.num_layers(), 2);
            assert_eq!(map.num_ranks(), 6);
            assert_eq!(map.row_bytes(), row_bytes);
            assert_eq!(map.total_payload_bytes(), expected_total);
            assert_eq!(map.per_rank_arena_bytes() % REMOTE_ARENA_THP_BYTES, 0);

            // Every rank holds exactly 8 of the 48 official columns.
            let mut per_rank_cols = [0usize; 6];
            for col in map.all_columns() {
                per_rank_cols[col.rank] += 1;
                assert!(
                    col.remote_base_offset + col.byte_len <= map.per_rank_arena_bytes() as u64
                );
            }
            assert_eq!(per_rank_cols, [8; 6]);

            // 64-bit locate checks: first and last row of every column, including offsets > 2^31.
            let mut saw_above_2gib = false;
            for col in map.all_columns() {
                let first = map.locate(col.layer, col.row_start).unwrap();
                assert_eq!(first.rank, col.rank);
                assert_eq!(first.column, col.column);
                assert_eq!(first.row_in_column, 0);
                assert_eq!(first.remote_offset, col.remote_base_offset);
                assert_eq!(first.row_bytes as usize, row_bytes);

                let last_row = col.row_start + col.row_count - 1;
                let last = map.locate(col.layer, last_row).unwrap();
                assert_eq!(last.rank, col.rank);
                assert_eq!(
                    last.remote_offset,
                    col.remote_base_offset + (col.row_count - 1) * row_bytes as u64
                );
                if last.remote_offset > (1u64 << 31) {
                    saw_above_2gib = true;
                }

                // Spot-check sample returns exact 1,024 strictly increasing distinct rows covering endpoints.
                let sample = EngramColumnMap::spot_check_rows(col);
                assert_eq!(sample.len(), ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN);
                assert_eq!(sample[0], col.row_start);
                assert_eq!(*sample.last().unwrap(), last_row);
                assert!(sample.windows(2).all(|w| w[0] < w[1]));
            }
            assert!(saw_above_2gib, "official 31.5 GiB arena must exercise >2 GiB 64-bit offsets");

            // Accounting has zero other_bytes and named remote-arena/engram + registration owners.
            let acc = map.per_rank_accounting(4096).unwrap();
            assert_eq!(acc.other_bytes(), 0);
            assert_eq!(acc.engram_bytes, map.per_rank_arena_bytes() as u64);
            assert_eq!(acc.kv_bytes, 0);
            assert!(acc.registration_bytes > 0);
            assert!(acc.registration_bytes < REMOTE_ARENA_CENSUS_TOLERANCE_BYTES);

            // Out-of-range row fails closed.
            assert!(matches!(
                map.locate(0, crate::ENGRAM_ROWS[0]),
                Err(RemoteArenaContractError::RowOutOfRange { layer: 0, .. })
            ));
        }
    }

    #[test]
    fn engram_placement_mode_parses_strict_values() {
        use std::str::FromStr;
        assert_eq!(EngramPlacementMode::default(), EngramPlacementMode::Auto);
        assert_eq!(EngramPlacementMode::from_str("auto").unwrap(), EngramPlacementMode::Auto);
        assert_eq!(EngramPlacementMode::from_str("local").unwrap(), EngramPlacementMode::Local);
        assert_eq!(EngramPlacementMode::from_str("spark").unwrap(), EngramPlacementMode::Spark);
        assert!(EngramPlacementMode::from_str("AUTO").is_err());
        assert!(EngramPlacementMode::from_str("remote").is_err());
    }
}
