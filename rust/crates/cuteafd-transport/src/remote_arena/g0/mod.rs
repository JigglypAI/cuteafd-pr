//! Production RemoteArena M2a-HW G0 diagnosis & decisive-cell harness (RFC #425 R2 §§6–7).
//!
//! Exercises the real landed M2a stack (`cuteafd_remote_arena_*` FFI + `NativeRemoteArenaBackend`
//! + `RemoteArenaEngine` + `StagedRemoteArena`/`CommittedRemoteArena`/`ThpHostArena` +
//! GPUDirect dmabuf `dmabuf_interior_range`/`remote_arena_register_device`) across all 4 G0 suites:
//! 1. **Suite 1 — Decisive cells:** Engram 264 B READs (`4`, `256`, `11,008` rows/Spark against
//!    2 MiB THP `ThpHostArena`) + KV READ/WRITE (`41,984 B`, `91,136 B` over GPUDirect dmabuf).
//! 2. **Suite 2 — 1/2/6-rank 400G -> 100G WRITE congestion diagnosis:** per-trial sysfs IB/RoCE
//!    + PFC/ECN/OOS/retransmit counter deltas on both initiator and target ranks.
//! 3. **Suite 3 — Matched interleaved A/B of `EngineConfig.max_inflight_write_bytes`:**
//!    `1 MiB` (`1_048_576`), `2 MiB` (`2_097_152`), and `unbounded` (`None`) on 1/2/6 ranks.
//! 4. **Suite 4 — `gpu0` `RO=0` vs `RO=1` (`relaxed_read_source`) GPUDirect dmabuf source MR A/B:**
//!    matched interleaved KV WRITE A/B + KV READ `RO=0` + explicit `RO=1` RDMA_READ fail-closed check.

pub mod loopback;
pub mod payload;
pub mod protocol;
pub mod report;
pub mod runner;

use crate::remote_arena::counters::CounterError;
use crate::remote_arena::error::RemoteArenaError;
use crate::remote_arena::g0::payload::{PayloadError, MAX_TRIAL_BATCH_OPS};
use crate::remote_arena::g0::protocol::ProtocolError;
use cuteafd_core::remote_arena::{
    DmabufAlignmentError, RemoteArenaRefusal, REMOTE_ARENA_DEFAULT_QPS,
    REMOTE_ARENA_DEFAULT_WINDOW,
};
use cuteafd_ffi::remote_arena::RemoteArenaOpcode;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Canonical G0 constants (RFC #425 R2 §§0, 6–7 & `#409`).
pub const G0_ENGRAM_ROW_BYTES: usize = 264;
pub const G0_ENGRAM_BATCHES: [usize; 3] = [4, 256, 11_008];
/// Full V4.1 Engram shard size per Spark (`31.5 GiB` = `63 * 512 MiB`, exact 2 MiB multiple).
pub const G0_ENGRAM_ARENA_BYTES_FULL: usize = 63 * (1 << 29);
/// Default compact KV arena size (`1 GiB`, exact 2 MiB multiple).
pub const G0_KV_ARENA_BYTES_DEFAULT: usize = 1 << 30;
pub const G0_KV_PAYLOAD_SIZES: [usize; 2] = [41_984, 91_136];
pub const G0_KV_BATCH_DEFAULT: usize = 1024;
pub const G0_CONGESTION_RANK_COUNTS: [usize; 3] = [1, 2, 6];
pub const G0_WRITE_INFLIGHT_LIMITS: [Option<usize>; 3] =
    [Some(1_048_576), Some(2_097_152), None];
pub const G0_KV_THROUGHPUT_BAR_GB_S: f64 = 25.0;

/// G0 latency bar in µs for canonical Engram batch sizes.
pub const fn engram_latency_bar_us(batch_per_rank: usize) -> Option<f64> {
    match batch_per_rank {
        4 => Some(50.0),
        256 => Some(150.0),
        11_008 => Some(5_000.0),
        _ => None,
    }
}

/// Canonical arm label for an optional `max_inflight_write_bytes` cap.
pub fn write_limit_label(limit: Option<usize>) -> String {
    match limit {
        None => "unbounded".into(),
        Some(1_048_576) => "1_mib".into(),
        Some(2_097_152) => "2_mib".into(),
        Some(n) if n % (1024 * 1024) == 0 => format!("{}_mib", n / (1024 * 1024)),
        Some(n) => format!("{n}_b"),
    }
}

/// Typed errors for the RemoteArena G0 harness.
#[derive(Debug, Error)]
pub enum G0Error {
    #[error("invalid G0 harness configuration: {0}")]
    InvalidConfig(String),
    #[error(transparent)]
    Payload(#[from] PayloadError),
    #[error(transparent)]
    Protocol(#[from] ProtocolError),
    #[error(transparent)]
    Counter(#[from] CounterError),
    #[error(transparent)]
    Engine(#[from] RemoteArenaError),
    #[error(transparent)]
    Refusal(#[from] RemoteArenaRefusal),
    #[error(transparent)]
    Dmabuf(#[from] DmabufAlignmentError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("native/RDMA runtime error: {0}")]
    Runtime(String),
}

/// Individual G0 measurement suites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum G0Suite {
    Decisive,
    WriteCongestion,
    WriteInflightAb,
    GpuRoAb,
}

impl G0Suite {
    pub const ALL: [Self; 4] = [
        Self::Decisive,
        Self::WriteCongestion,
        Self::WriteInflightAb,
        Self::GpuRoAb,
    ];

    pub fn parse_list(spec: &str) -> Result<Vec<Self>, G0Error> {
        let trimmed = spec.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
            return Ok(Self::ALL.to_vec());
        }
        let mut out = Vec::new();
        for tok in trimmed.split(',') {
            let suite = match tok.trim().to_ascii_lowercase().as_str() {
                "1" | "suite1" | "decisive" => Self::Decisive,
                "2" | "suite2" | "congestion" | "write-congestion" => Self::WriteCongestion,
                "3" | "suite3" | "inflight" | "write-inflight-ab" => Self::WriteInflightAb,
                "4" | "suite4" | "ro" | "gpu-ro-ab" => Self::GpuRoAb,
                other => {
                    return Err(G0Error::InvalidConfig(format!(
                        "unknown G0 suite `{other}` (expected all, decisive, write-congestion, write-inflight-ab, gpu-ro-ab)"
                    )));
                }
            };
            if !out.contains(&suite) {
                out.push(suite);
            }
        }
        if out.is_empty() {
            return Err(G0Error::InvalidConfig(
                "suite selection must not be empty".into(),
            ));
        }
        Ok(out)
    }
}

/// Memory backing used on the RTX initiator side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InitiatorMemory {
    HostPinned,
    GpuDmabuf,
}

impl InitiatorMemory {
    pub const fn label(self) -> &'static str {
        match self {
            Self::HostPinned => "host_pinned",
            Self::GpuDmabuf => "gpu_dmabuf",
        }
    }
}

/// Planned execution specification for a single benchmark cell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedCell {
    pub cell_id: String,
    pub suite: G0Suite,
    pub opcode: RemoteArenaOpcode,
    pub memory: InitiatorMemory,
    pub payload_bytes: usize,
    pub batch_per_rank: usize,
    pub rank_count: usize,
    pub max_inflight_write_bytes: Option<usize>,
    pub relaxed_read_source: bool,
}

/// Configurable geometry for building the 4-suite G0 benchmark matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct G0MatrixConfig {
    pub suites: Vec<G0Suite>,
    pub qps_per_rank: u32,
    pub window_per_qp: u32,
    pub warmup_trials: usize,
    pub timed_trials: usize,
    pub engram_batches: Vec<usize>,
    pub kv_sizes: Vec<usize>,
    pub kv_batch: usize,
    pub rank_counts: Vec<usize>,
    pub write_inflight_limits: Vec<Option<usize>>,
}

impl Default for G0MatrixConfig {
    fn default() -> Self {
        Self {
            suites: G0Suite::ALL.to_vec(),
            qps_per_rank: REMOTE_ARENA_DEFAULT_QPS,
            window_per_qp: REMOTE_ARENA_DEFAULT_WINDOW,
            warmup_trials: 1,
            timed_trials: 5,
            engram_batches: G0_ENGRAM_BATCHES.to_vec(),
            kv_sizes: G0_KV_PAYLOAD_SIZES.to_vec(),
            kv_batch: G0_KV_BATCH_DEFAULT,
            rank_counts: G0_CONGESTION_RANK_COUNTS.to_vec(),
            write_inflight_limits: G0_WRITE_INFLIGHT_LIMITS.to_vec(),
        }
    }
}

impl G0MatrixConfig {
    pub fn validate(&self, available_ranks: usize) -> Result<(), G0Error> {
        if available_ranks == 0 {
            return Err(G0Error::InvalidConfig(
                "at least one Spark rank is required".into(),
            ));
        }
        if self.suites.is_empty() {
            return Err(G0Error::InvalidConfig(
                "at least one G0 suite must be selected".into(),
            ));
        }
        if self.qps_per_rank == 0 || self.qps_per_rank > 16 {
            return Err(G0Error::InvalidConfig(format!(
                "qps_per_rank {} must be in 1..=16",
                self.qps_per_rank
            )));
        }
        if self.window_per_qp == 0 {
            return Err(G0Error::InvalidConfig(
                "window_per_qp must be nonzero".into(),
            ));
        }
        if self.timed_trials == 0 {
            return Err(G0Error::InvalidConfig(
                "timed_trials must be nonzero".into(),
            ));
        }
        if self.engram_batches.is_empty() || self.engram_batches.contains(&0) {
            return Err(G0Error::InvalidConfig(
                "engram_batches must contain nonzero batch counts".into(),
            ));
        }
        if let Some(&bad) = self
            .engram_batches
            .iter()
            .find(|&&b| b > MAX_TRIAL_BATCH_OPS)
        {
            return Err(G0Error::InvalidConfig(format!(
                "engram batch {bad} exceeds per-trial op limit {MAX_TRIAL_BATCH_OPS}"
            )));
        }
        if self.kv_sizes.is_empty() || self.kv_sizes.contains(&0) || self.kv_batch == 0 {
            return Err(G0Error::InvalidConfig(
                "kv_sizes and kv_batch must be nonzero".into(),
            ));
        }
        if self.kv_batch > MAX_TRIAL_BATCH_OPS {
            return Err(G0Error::InvalidConfig(format!(
                "kv_batch {} exceeds per-trial op limit {MAX_TRIAL_BATCH_OPS}",
                self.kv_batch
            )));
        }
        if self.rank_counts.is_empty() || self.rank_counts.contains(&0) {
            return Err(G0Error::InvalidConfig(
                "rank_counts must contain nonzero rank counts".into(),
            ));
        }
        if self.write_inflight_limits.is_empty() {
            return Err(G0Error::InvalidConfig(
                "write_inflight_limits must not be empty".into(),
            ));
        }
        let mut seen_limits = std::collections::HashSet::new();
        for &lim in &self.write_inflight_limits {
            if matches!(lim, Some(0)) {
                return Err(G0Error::InvalidConfig(
                    "max_inflight_write_bytes cannot be 0 (use None for unbounded)".into(),
                ));
            }
            if !seen_limits.insert(lim) {
                return Err(G0Error::InvalidConfig(format!(
                    "duplicate entry `{}` in write_inflight_limits; each cap must be unique",
                    write_limit_label(lim)
                )));
            }
        }
        Ok(())
    }

    /// Resolves active rank counts filtered to `<= available_ranks`, preserving deduplicated order.
    /// Fails closed if NO requested rank count fits inside `available_ranks`.
    pub fn resolved_rank_counts(&self, available_ranks: usize) -> Result<Vec<usize>, G0Error> {
        let mut counts = Vec::new();
        for &c in &self.rank_counts {
            if c <= available_ranks && !counts.contains(&c) {
                counts.push(c);
            }
        }
        if counts.is_empty() {
            return Err(G0Error::InvalidConfig(format!(
                "none of requested rank_counts {:?} fit within {available_ranks} connected ranks",
                self.rank_counts
            )));
        }
        Ok(counts)
    }
}

/// Deterministic balanced cyclic rotation of arm indices `[0..arm_count]` for repetition `rep`,
/// ensuring no arm systematically runs first or last across interleaved matched A/B trials.
pub fn interleaved_arm_order(arm_count: usize, rep: usize) -> Vec<usize> {
    if arm_count == 0 {
        return Vec::new();
    }
    if arm_count == 2 {
        // Classic ABBA alternation across repetitions: [0, 1], [1, 0], [0, 1], ...
        return if rep % 2 == 0 { vec![0, 1] } else { vec![1, 0] };
    }
    let shift = rep % arm_count;
    (0..arm_count).map(|i| (i + shift) % arm_count).collect()
}

/// Plans all Suite 1 decisive cells for `connected_ranks`.
pub fn plan_suite1_cells(cfg: &G0MatrixConfig, connected_ranks: usize) -> (Vec<PlannedCell>, Vec<PlannedCell>) {
    let engram = cfg
        .engram_batches
        .iter()
        .map(|&batch| PlannedCell {
            cell_id: format!("s1_engram_read_264b_{batch}rows_{connected_ranks}r"),
            suite: G0Suite::Decisive,
            opcode: RemoteArenaOpcode::Read,
            memory: InitiatorMemory::HostPinned,
            payload_bytes: G0_ENGRAM_ROW_BYTES,
            batch_per_rank: batch,
            rank_count: connected_ranks,
            max_inflight_write_bytes: None,
            relaxed_read_source: false,
        })
        .collect();

    let mut kv = Vec::new();
    for &size in &cfg.kv_sizes {
        for (op, name) in [
            (RemoteArenaOpcode::Read, "read"),
            (RemoteArenaOpcode::Write, "write"),
        ] {
            kv.push(PlannedCell {
                cell_id: format!("s1_kv_{name}_{size}b_{}ops_{connected_ranks}r", cfg.kv_batch),
                suite: G0Suite::Decisive,
                opcode: op,
                memory: InitiatorMemory::GpuDmabuf,
                payload_bytes: size,
                batch_per_rank: cfg.kv_batch,
                rank_count: connected_ranks,
                max_inflight_write_bytes: None,
                relaxed_read_source: false,
            });
        }
    }
    (engram, kv)
}

/// Plans all Suite 2 1/2/6-rank 400G -> 100G WRITE congestion diagnosis cells.
pub fn plan_suite2_cells(
    cfg: &G0MatrixConfig,
    connected_ranks: usize,
) -> Result<Vec<PlannedCell>, G0Error> {
    let counts = cfg.resolved_rank_counts(connected_ranks)?;
    let mut cells = Vec::new();
    for &ranks in &counts {
        for &size in &cfg.kv_sizes {
            cells.push(PlannedCell {
                cell_id: format!("s2_write_congestion_{ranks}r_{size}b_{}ops", cfg.kv_batch),
                suite: G0Suite::WriteCongestion,
                opcode: RemoteArenaOpcode::Write,
                memory: InitiatorMemory::GpuDmabuf,
                payload_bytes: size,
                batch_per_rank: cfg.kv_batch,
                rank_count: ranks,
                max_inflight_write_bytes: None,
                relaxed_read_source: false,
            });
        }
    }
    Ok(cells)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suite_parser_and_interleaved_order_are_balanced() {
        assert_eq!(G0Suite::parse_list("all").unwrap(), G0Suite::ALL.to_vec());
        assert_eq!(
            G0Suite::parse_list("decisive,write-inflight-ab,gpu-ro-ab").unwrap(),
            vec![
                G0Suite::Decisive,
                G0Suite::WriteInflightAb,
                G0Suite::GpuRoAb
            ]
        );
        assert!(G0Suite::parse_list("bogus").is_err());

        // 2-arm ABBA alternation
        assert_eq!(interleaved_arm_order(2, 0), vec![0, 1]);
        assert_eq!(interleaved_arm_order(2, 1), vec![1, 0]);
        assert_eq!(interleaved_arm_order(2, 2), vec![0, 1]);

        // 3-arm Latin-square cyclic rotation: each arm starts once every 3 reps.
        assert_eq!(interleaved_arm_order(3, 0), vec![0, 1, 2]);
        assert_eq!(interleaved_arm_order(3, 1), vec![1, 2, 0]);
        assert_eq!(interleaved_arm_order(3, 2), vec![2, 0, 1]);
    }

    #[test]
    fn matrix_planning_covers_all_decisive_and_congestion_cells() {
        let cfg = G0MatrixConfig::default();
        cfg.validate(6).unwrap();

        let (engram, kv) = plan_suite1_cells(&cfg, 6);
        assert_eq!(engram.len(), 3);
        assert_eq!(
            engram.iter().map(|c| c.batch_per_rank).collect::<Vec<_>>(),
            vec![4, 256, 11_008]
        );
        assert!(engram.iter().all(|c| c.payload_bytes == 264));

        assert_eq!(kv.len(), 4);
        assert_eq!(
            kv.iter()
                .map(|c| (c.payload_bytes, c.opcode))
                .collect::<Vec<_>>(),
            vec![
                (41_984, RemoteArenaOpcode::Read),
                (41_984, RemoteArenaOpcode::Write),
                (91_136, RemoteArenaOpcode::Read),
                (91_136, RemoteArenaOpcode::Write),
            ]
        );

        let s2 = plan_suite2_cells(&cfg, 6).unwrap();
        assert_eq!(s2.len(), 6); // 3 rank counts (1, 2, 6) * 2 KV sizes (41_984, 91_136)
        assert_eq!(
            s2.iter()
                .map(|c| (c.rank_count, c.payload_bytes))
                .collect::<Vec<_>>(),
            vec![
                (1, 41_984),
                (1, 91_136),
                (2, 41_984),
                (2, 91_136),
                (6, 41_984),
                (6, 91_136),
            ]
        );
    }

    #[test]
    fn validate_rejects_duplicate_write_inflight_limits_and_oversized_batches() {
        let mut dup_cap = G0MatrixConfig::default();
        dup_cap.write_inflight_limits = vec![Some(1_048_576), Some(2_097_152), Some(1_048_576)];
        let err = dup_cap.validate(6).unwrap_err();
        assert!(
            err.to_string().contains("duplicate entry `1_mib`"),
            "unexpected error: {err}"
        );

        let mut dup_unbounded = G0MatrixConfig::default();
        dup_unbounded.write_inflight_limits = vec![None, Some(1_048_576), None];
        let err2 = dup_unbounded.validate(6).unwrap_err();
        assert!(
            err2.to_string().contains("duplicate entry `unbounded`"),
            "unexpected error: {err2}"
        );

        let mut huge_batch = G0MatrixConfig::default();
        huge_batch.kv_batch = MAX_TRIAL_BATCH_OPS + 1;
        assert!(matches!(
            huge_batch.validate(6),
            Err(G0Error::InvalidConfig(_))
        ));
    }
}
