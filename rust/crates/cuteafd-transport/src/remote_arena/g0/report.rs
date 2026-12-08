//! Structured JSON (`results.json`) and Markdown (`REPORT.md`) reporting, latency percentiles,
//! paired A/B ratios, and production default recommendation for RemoteArena G0.

use crate::remote_arena::counters::{aggregate_highlights, G0CounterHighlights, PortCounterDelta};
use crate::remote_arena::g0::payload::ByteVerifyReport;
use crate::remote_arena::g0::protocol::{ThpVerificationStats, WireArenaCaps};
use crate::remote_arena::g0::G0_KV_THROUGHPUT_BAR_GB_S;
use crate::GpuLandingProbe;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

pub const G0_REPORT_SCHEMA_VERSION: u32 = 1;

/// Execution mode label so mock/CPU runs can never be confused with real RDMA hardware runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum G0RunMode {
    Rdma,
    Mock,
}

/// Captured `EngineConfig` and QP geometry for one cell.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasuredEngineConfig {
    pub qps_per_rank: u32,
    pub window_per_qp: u32,
    pub max_chain: usize,
    pub negotiated_read_depth: u32,
    pub drain_timeout_ms: u64,
    pub max_inflight_write_bytes: Option<usize>,
    pub relaxed_read_source: bool,
}

/// One Spark rank's metadata and verified 2 MiB THP backing stats.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankInfoReport {
    pub rank: usize,
    pub hostname: String,
    pub peer_addr: String,
    pub rdma_device: String,
    pub rdma_port: u32,
    pub gid_index: u32,
    pub rkey: u32,
    pub arena_bytes: u64,
    pub caps: WireArenaCaps,
    pub thp_stats: ThpVerificationStats,
}

/// Serializable subset of `GpuLandingProbe` recorded in provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuProbeReport {
    pub rdma_device: String,
    pub cuda_device: i32,
    pub usable: bool,
    pub dma_buf: bool,
    pub gpudirect_rdma: bool,
    pub writes_ordering: i32,
    pub can_flush_remote_writes: bool,
    pub same_root_complex: bool,
    pub rdma_root_bus: String,
    pub gpu_root_bus: String,
    pub registered: bool,
    pub gpu_gbps: f64,
    pub host_gbps: f64,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl From<&GpuLandingProbe> for GpuProbeReport {
    fn from(p: &GpuLandingProbe) -> Self {
        Self {
            rdma_device: p.rdma_device.clone(),
            cuda_device: p.cuda_device,
            usable: p.usable(),
            dma_buf: p.dma_buf,
            gpudirect_rdma: p.gpudirect_rdma,
            writes_ordering: p.writes_ordering,
            can_flush_remote_writes: p.can_flush_remote_writes,
            same_root_complex: p.same_root_complex,
            rdma_root_bus: p.rdma_root_bus.clone(),
            gpu_root_bus: p.gpu_root_bus.clone(),
            registered: p.registered,
            gpu_gbps: p.gpu_gbps,
            host_gbps: p.host_gbps,
            status: p.status.clone(),
            error: p.error.clone(),
        }
    }
}

/// Environment, hardware, and build provenance recorded at the top of `results.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct G0Metadata {
    pub schema_version: u32,
    pub mode: G0RunMode,
    pub git_sha: String,
    pub session_id: String,
    pub hostname: String,
    pub cuda_device: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_pci_bus_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_landing_probe: Option<GpuProbeReport>,
    pub rdma_device: String,
    pub rdma_port: u32,
    pub gid_index: u32,
    pub caps: WireArenaCaps,
    pub qps_per_rank: u32,
    pub window_per_qp: u32,
    pub negotiated_read_depth: u32,
    pub warmup_trials: usize,
    pub timed_trials: usize,
    pub ranks: Vec<RankInfoReport>,
}

/// Per-rank timing, byte verification, CPU usage, and NIC counter delta for one timed trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankTrialSample {
    pub rank: usize,
    pub hostname: String,
    pub start_ns: u64,
    pub end_ns: u64,
    pub duration_us: f64,
    pub effective_gb_s: f64,
    pub ops_per_sec: f64,
    pub byte_verify: ByteVerifyReport,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spark_cpu_ns: Option<u64>,
    pub spark_wall_ns: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spark_process_cpu_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counter_delta: Option<PortCounterDelta>,
}

/// One warm timed trial across `active_ranks` concurrent Spark ranks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrialSample {
    pub trial_id: String,
    pub repetition: usize,
    pub payload_seed: u64,
    pub index_seed: u64,
    pub active_ranks: usize,
    pub total_bytes: u64,
    pub total_ops: u64,
    pub fleet_span_us: f64,
    pub start_skew_us: f64,
    pub overlap_us: f64,
    pub all_ranks_overlap: bool,
    pub effective_gb_s: f64,
    pub ops_per_sec: f64,
    pub mops_per_sec: f64,
    pub all_bytes_verified: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initiator_counter_delta: Option<PortCounterDelta>,
    pub ranks: Vec<RankTrialSample>,
}

/// Nearest-rank latency percentiles in microseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencyPercentilesUs {
    pub min_us: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub max_us: f64,
    pub mean_us: f64,
}

/// Computes nearest-rank percentiles (`min`, `p50`, `p95`, `p99`, `max`, `mean`) over non-empty samples.
pub fn compute_percentiles(values: &[f64]) -> LatencyPercentilesUs {
    if values.is_empty() {
        return LatencyPercentilesUs::default();
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let quantile = |pct: usize| -> f64 {
        let idx = (n * pct).div_ceil(100).saturating_sub(1).min(n - 1);
        sorted[idx]
    };
    let mean_us = sorted.iter().sum::<f64>() / n as f64;
    LatencyPercentilesUs {
        min_us: sorted[0],
        p50_us: quantile(50),
        p95_us: quantile(95),
        p99_us: quantile(99),
        max_us: sorted[n - 1],
        mean_us,
    }
}

/// Median of a slice of f64 values (0.0 if empty).
pub fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

/// Aggregated statistics and hardware counter totals across all warm trials of one cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CellSummary {
    pub timed_trials: usize,
    pub warmup_excluded: usize,
    pub fleet_latency_us: LatencyPercentilesUs,
    /// Worst (maximum) per-rank p50 latency across participating ranks.
    pub max_rank_p50_us: f64,
    pub start_skew_us: LatencyPercentilesUs,
    pub all_trials_overlap: bool,
    pub median_gb_s: f64,
    pub mean_gb_s: f64,
    pub median_ops_s: f64,
    pub median_mops_s: f64,
    pub all_bytes_verified: bool,
    pub total_mismatched_bytes: u64,
    pub initiator_counter_totals: G0CounterHighlights,
    pub target_counter_totals: G0CounterHighlights,
}

/// Complete report for one measured benchmark cell (used in Suite 1, Suite 2, and A/B arms).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CellReport {
    pub cell_id: String,
    pub suite: String,
    pub op: String,
    pub memory_kind: String,
    pub payload_bytes: usize,
    pub batch_per_rank: usize,
    pub rank_count: usize,
    pub engine_config: MeasuredEngineConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bar_description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bar_passed: Option<bool>,
    pub summary: CellSummary,
    pub samples: Vec<TrialSample>,
}

/// Builds a [`CellSummary`] from warm [`TrialSample`] records.
pub fn summarize_cell(warmup_excluded: usize, samples: &[TrialSample]) -> CellSummary {
    let spans: Vec<f64> = samples.iter().map(|s| s.fleet_span_us).collect();
    let skews: Vec<f64> = samples.iter().map(|s| s.start_skew_us).collect();
    let gbps: Vec<f64> = samples.iter().map(|s| s.effective_gb_s).collect();
    let ops: Vec<f64> = samples.iter().map(|s| s.ops_per_sec).collect();
    let mops: Vec<f64> = samples.iter().map(|s| s.mops_per_sec).collect();

    let mut per_rank_durations: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for s in samples {
        for r in &s.ranks {
            per_rank_durations
                .entry(r.rank)
                .or_default()
                .push(r.duration_us);
        }
    }
    let max_rank_p50_us = per_rank_durations
        .values()
        .map(|durs| compute_percentiles(durs).p50_us)
        .fold(0.0_f64, f64::max);

    let all_bytes_verified = !samples.is_empty() && samples.iter().all(|s| s.all_bytes_verified);
    let total_mismatched_bytes = samples
        .iter()
        .flat_map(|s| s.ranks.iter())
        .map(|r| r.byte_verify.mismatched_bytes)
        .sum();
    let all_trials_overlap = samples.iter().all(|s| s.all_ranks_overlap);

    let initiator_counter_totals = aggregate_highlights(
        samples
            .iter()
            .filter_map(|s| s.initiator_counter_delta.as_ref().map(|d| &d.highlights)),
    );
    let target_counter_totals = aggregate_highlights(
        samples
            .iter()
            .flat_map(|s| s.ranks.iter())
            .filter_map(|r| r.counter_delta.as_ref().map(|d| &d.highlights)),
    );

    let mean_gb_s = if gbps.is_empty() {
        0.0
    } else {
        gbps.iter().sum::<f64>() / gbps.len() as f64
    };

    CellSummary {
        timed_trials: samples.len(),
        warmup_excluded,
        fleet_latency_us: compute_percentiles(&spans),
        max_rank_p50_us,
        start_skew_us: compute_percentiles(&skews),
        all_trials_overlap,
        median_gb_s: median_f64(&gbps),
        mean_gb_s,
        median_ops_s: median_f64(&ops),
        median_mops_s: median_f64(&mops),
        all_bytes_verified,
        total_mismatched_bytes,
        initiator_counter_totals,
        target_counter_totals,
    }
}

/// Paired ratio between two matched interleaved arms (`numerator / denominator`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedArmRatio {
    pub numerator_arm: String,
    pub denominator_arm: String,
    pub paired_samples: usize,
    /// Median across repetitions of `(num.effective_gb_s / den.effective_gb_s)`.
    pub throughput_ratio_median: f64,
    /// Median across repetitions of `(num.fleet_span_us / den.fleet_span_us)`.
    pub latency_ratio_median: f64,
    /// Ratio of arm p50 latencies (`num.p50 / den.p50`).
    pub p50_latency_ratio: f64,
    /// Ratio of arm p99 latencies (`num.p99 / den.p99`).
    pub p99_latency_ratio: f64,
}

/// Computes exact paired ratios across matched repetitions of two arms.
pub fn compute_paired_ratio(
    numerator_arm: &str,
    num: &CellReport,
    denominator_arm: &str,
    den: &CellReport,
) -> PairedArmRatio {
    let pairs = num.samples.len().min(den.samples.len());
    let mut tp_ratios = Vec::with_capacity(pairs);
    let mut lat_ratios = Vec::with_capacity(pairs);
    for i in 0..pairs {
        let n_gb = num.samples[i].effective_gb_s;
        let d_gb = den.samples[i].effective_gb_s;
        if d_gb > 0.0 {
            tp_ratios.push(n_gb / d_gb);
        }
        let n_us = num.samples[i].fleet_span_us;
        let d_us = den.samples[i].fleet_span_us;
        if d_us > 0.0 {
            lat_ratios.push(n_us / d_us);
        }
    }
    let p50_ratio = if den.summary.fleet_latency_us.p50_us > 0.0 {
        num.summary.fleet_latency_us.p50_us / den.summary.fleet_latency_us.p50_us
    } else {
        0.0
    };
    let p99_ratio = if den.summary.fleet_latency_us.p99_us > 0.0 {
        num.summary.fleet_latency_us.p99_us / den.summary.fleet_latency_us.p99_us
    } else {
        0.0
    };
    PairedArmRatio {
        numerator_arm: numerator_arm.to_owned(),
        denominator_arm: denominator_arm.to_owned(),
        paired_samples: pairs,
        throughput_ratio_median: median_f64(&tp_ratios),
        latency_ratio_median: median_f64(&lat_ratios),
        p50_latency_ratio: p50_ratio,
        p99_latency_ratio: p99_ratio,
    }
}

/// Suite 1: Production decisive cells (Engram 264 B READs + KV READ/WRITE over GPUDirect dmabuf).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Suite1DecisiveReport {
    pub engram_cells: Vec<CellReport>,
    pub kv_cells: Vec<CellReport>,
}

/// Suite 2: 1-rank, 2-rank, and 6-rank 400G -> 100G WRITE congestion diagnosis with IB/RoCE/PFC counters.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Suite2WriteCongestionReport {
    pub cells: Vec<CellReport>,
}

/// One matched interleaved A/B comparison across `max_inflight_write_bytes` limits for a
/// fixed `(rank_count, payload_bytes)` geometry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WriteInflightCellAb {
    pub rank_count: usize,
    pub payload_bytes: usize,
    pub batch_per_rank: usize,
    /// Map from arm label (`"1_mib"`, `"2_mib"`, `"unbounded"`) to its measured [`CellReport`].
    pub arms: BTreeMap<String, CellReport>,
    pub paired_ratios: Vec<PairedArmRatio>,
}

/// Suite 3: Matched interleaved A/B of `EngineConfig.max_inflight_write_bytes`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Suite3WriteInflightAbReport {
    pub comparisons: Vec<WriteInflightCellAb>,
    /// Recommended production default (`Some(1_048_576)`, `Some(2_097_152)`, or `None` unbounded).
    pub recommended_max_inflight_write_bytes: Option<usize>,
    pub recommended_arm_label: String,
    pub recommendation_rationale: String,
}

/// Selects the recommended `max_inflight_write_bytes` default across Suite 3 comparisons.
///
/// Ranking criteria:
/// 1. Byte integrity across all cells (disqualify any arm with byte mismatch or missing cells).
/// 2. Six-rank `>= 25 GB/s` bar preference: when 6-rank cells are present and at least one
///    verified arm sustains `>= 25 GB/s` on every 6-rank cell, restrict candidates to those arms.
/// 3. Worst-cell throughput (`min_gb_s`): keep arms within 3% of the best worst-cell `min_gb_s`
///    (and within 3% of the best mean throughput among those survivors).
/// 4. Tie-breakers among surviving near-best arms: lowest congestion/retransmit/pause events,
///    lowest max p99 latency, highest worst-cell `min_gb_s`, then highest `mean_gb_s`.
pub fn recommend_write_inflight_limit(
    comparisons: &[WriteInflightCellAb],
) -> (Option<usize>, String, String) {
    if comparisons.is_empty() {
        return (
            None,
            "unbounded".into(),
            "no Suite 3 comparisons executed".into(),
        );
    }
    let mut candidate_labels: Vec<String> = comparisons[0].arms.keys().cloned().collect();
    candidate_labels.sort();
    let has_six_rank_cells = comparisons.iter().any(|c| c.rank_count >= 6);

    struct ArmScore {
        label: String,
        limit: Option<usize>,
        all_verified: bool,
        meets_6r_bar: bool,
        min_6r_gb_s: Option<f64>,
        min_gb_s: f64,
        mean_gb_s: f64,
        max_p99_us: f64,
        congestion_events: u64,
    }

    let mut scores = Vec::new();
    for label in candidate_labels {
        let mut all_verified = true;
        let mut min_gb_s = f64::INFINITY;
        let mut min_6r_gb_s: Option<f64> = None;
        let mut sum_gb_s = 0.0;
        let mut count = 0usize;
        let mut max_p99_us = 0.0_f64;
        let mut congestion_events = 0u64;
        let mut limit = None;
        for cmp in comparisons {
            let Some(arm) = cmp.arms.get(&label) else {
                all_verified = false;
                continue;
            };
            limit = arm.engine_config.max_inflight_write_bytes;
            all_verified &= arm.summary.all_bytes_verified;
            let gb = arm.summary.median_gb_s;
            min_gb_s = min_gb_s.min(gb);
            if cmp.rank_count >= 6 {
                min_6r_gb_s = Some(min_6r_gb_s.map_or(gb, |cur| cur.min(gb)));
            }
            sum_gb_s += gb;
            count += 1;
            max_p99_us = max_p99_us.max(arm.summary.fleet_latency_us.p99_us);
            let h_init = &arm.summary.initiator_counter_totals;
            let h_tgt = &arm.summary.target_counter_totals;
            for h in [h_init, h_tgt] {
                congestion_events = congestion_events
                    .saturating_add(h.out_of_sequence.unwrap_or(0))
                    .saturating_add(h.packet_seq_err.unwrap_or(0))
                    .saturating_add(h.rnr_nak_retry_err.unwrap_or(0))
                    .saturating_add(h.local_ack_timeout_err.unwrap_or(0))
                    .saturating_add(h.pfc_rx_pause_total.unwrap_or(0))
                    .saturating_add(h.pfc_tx_pause_total.unwrap_or(0));
            }
        }
        if count > 0 {
            let meets_6r_bar = min_6r_gb_s.is_some_and(|v| v >= G0_KV_THROUGHPUT_BAR_GB_S);
            scores.push(ArmScore {
                label,
                limit,
                all_verified: all_verified && count == comparisons.len(),
                meets_6r_bar,
                min_6r_gb_s,
                min_gb_s,
                mean_gb_s: sum_gb_s / count as f64,
                max_p99_us,
                congestion_events,
            });
        }
    }

    // 1. Byte-verified arms only.
    let verified: Vec<&ArmScore> = scores.iter().filter(|s| s.all_verified).collect();
    if verified.is_empty() {
        return (
            None,
            "none".into(),
            "all Suite 3 arms failed byte verification; refusing to recommend a default".into(),
        );
    }

    // 2. Prefer arms meeting the 6-rank >= 25 GB/s bar whenever any verified arm meets it.
    let eligible: Vec<&ArmScore> = if has_six_rank_cells {
        let passing_6r: Vec<&ArmScore> = verified
            .iter()
            .copied()
            .filter(|s| s.meets_6r_bar)
            .collect();
        if !passing_6r.is_empty() {
            passing_6r
        } else {
            verified
        }
    } else {
        verified
    };

    // 3. Compare worst-cell `min_gb_s` first (within a 3% band of best worst-cell), then
    //    keep arms within 3% of the best mean among those worst-cell survivors.
    let best_min = eligible
        .iter()
        .map(|s| s.min_gb_s)
        .fold(0.0_f64, f64::max);
    let near_best_min: Vec<&ArmScore> = eligible
        .iter()
        .copied()
        .filter(|s| s.min_gb_s >= best_min * 0.97)
        .collect();

    let best_mean = near_best_min
        .iter()
        .map(|s| s.mean_gb_s)
        .fold(0.0_f64, f64::max);
    let near_best: Vec<&ArmScore> = near_best_min
        .into_iter()
        .filter(|s| s.mean_gb_s >= best_mean * 0.97)
        .collect();

    // 4. Tie-breakers: congestion events, p99 latency, worst-cell `min_gb_s`, then `mean_gb_s`.
    let winner = near_best
        .into_iter()
        .min_by(|a, b| {
            a.congestion_events
                .cmp(&b.congestion_events)
                .then_with(|| a.max_p99_us.total_cmp(&b.max_p99_us))
                .then_with(|| b.min_gb_s.total_cmp(&a.min_gb_s))
                .then_with(|| b.mean_gb_s.total_cmp(&a.mean_gb_s))
        })
        .expect("verified non-empty");

    let six_rank_note = match winner.min_6r_gb_s {
        Some(v) => format!(
            "6-rank min {:.2} GB/s ({})",
            v,
            if winner.meets_6r_bar {
                ">= 25 GB/s bar MET"
            } else {
                "< 25 GB/s bar MISSED"
            }
        ),
        None => "6-rank n/a".into(),
    };
    let rationale = format!(
        "selected `{}` ({six_rank_note}, worst-cell {:.2} GB/s, mean {:.2} GB/s, max p99 {:.1} us, congestion/retransmit/pause events={})",
        winner.label, winner.min_gb_s, winner.mean_gb_s, winner.max_p99_us, winner.congestion_events
    );
    (winner.limit, winner.label.clone(), rationale)
}

/// Fail-closed verification result for attempting `RDMA_READ` landing on an `RO=1`
/// (`relaxed_read_source = true`) GPUDirect dmabuf device MR.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ro1ReadFailClosedCheck {
    pub attempted: bool,
    /// True iff `RemoteArenaEngine::submit(Read)` rejected the `RO=1` MR with `posted == 0`.
    pub rejected_fail_closed: bool,
    /// True iff the probe engine cleanly entered `EngineState::Terminal` via `#408` drain.
    pub probe_engine_drained_terminal: bool,
    /// True iff the diagnostic failure sink fired on rejection.
    pub failure_sink_invoked: bool,
    /// True iff the poisoned GPU landing buffer remained 100% unmodified after rejection.
    pub poison_buffer_intact: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection_error: Option<String>,
}

/// Paired `RO=0` vs `RO=1` comparison for one KV payload size.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuRoWriteComparison {
    pub payload_bytes: usize,
    pub batch_per_rank: usize,
    pub rank_count: usize,
    pub ro0: CellReport,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ro1: Option<CellReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ro1_over_ro0: Option<PairedArmRatio>,
}

/// Suite 4: `gpu0` `RO=0` vs `RO=1` (`relaxed_read_source`) GPUDirect dmabuf source MR A/B.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Suite4GpuRoAbReport {
    pub cuda_device: i32,
    pub ro1_registration_supported: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ro1_registration_error: Option<String>,
    pub write_comparisons: Vec<GpuRoWriteComparison>,
    pub kv_read_ro0_cells: Vec<CellReport>,
    pub ro1_read_fail_closed: Ro1ReadFailClosedCheck,
    pub ro1_write_data_integrity_passed: bool,
    pub ro1_safe_for_write_source: bool,
    pub verdict_summary: String,
}

/// Overall G0 harness verdict.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct G0OverallVerdict {
    pub all_bytes_verified: bool,
    pub all_thp_verified: bool,
    pub ro1_fail_closed_verified: bool,
    pub passed: bool,
    pub notes: Vec<String>,
}

/// Top-level `results.json` document emitted by the RemoteArena G0 harness.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct G0Results {
    pub metadata: G0Metadata,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suite1_decisive: Option<Suite1DecisiveReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suite2_write_congestion: Option<Suite2WriteCongestionReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suite3_write_inflight_ab: Option<Suite3WriteInflightAbReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suite4_gpu_ro_ab: Option<Suite4GpuRoAbReport>,
    pub overall_verdict: G0OverallVerdict,
}

/// Atomically writes `results.json` and `REPORT.md` inside `output_dir`.
pub fn write_reports(output_dir: &Path, results: &G0Results) -> std::io::Result<()> {
    fs::create_dir_all(output_dir)?;

    let json_path = output_dir.join("results.json");
    let json_tmp = output_dir.join("results.json.tmp");
    let json_bytes = serde_json::to_vec_pretty(results)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    fs::write(&json_tmp, json_bytes)?;
    fs::rename(&json_tmp, &json_path)?;

    let md_path = output_dir.join("REPORT.md");
    let md_tmp = output_dir.join("REPORT.md.tmp");
    let md = render_markdown_report(results);
    fs::write(&md_tmp, md.as_bytes())?;
    fs::rename(&md_tmp, &md_path)?;

    Ok(())
}

fn fmt_opt_u64(v: Option<u64>) -> String {
    v.map_or_else(|| "n/a".into(), |n| n.to_string())
}

fn fmt_limit(limit: Option<usize>) -> String {
    match limit {
        None => "unbounded".into(),
        Some(1_048_576) => "1 MiB".into(),
        Some(2_097_152) => "2 MiB".into(),
        Some(n) => format!("{n} B"),
    }
}

/// Renders a clean, self-contained Markdown report (`REPORT.md`) from [`G0Results`].
pub fn render_markdown_report(results: &G0Results) -> String {
    let mut out = String::new();
    let meta = &results.metadata;

    let _ = writeln!(out, "# RemoteArena M2a-HW G0 Diagnosis & Decisive-Cell Report\n");
    let _ = writeln!(
        out,
        "- **Mode:** `{}`",
        match meta.mode {
            G0RunMode::Rdma => "rdma (production FFI/RemoteArenaEngine)",
            G0RunMode::Mock => "mock (CPU loopback over real RemoteArenaEngine)",
        }
    );
    let _ = writeln!(out, "- **Git SHA:** `{}`", meta.git_sha);
    let _ = writeln!(out, "- **Session:** `{}`", meta.session_id);
    let _ = writeln!(
        out,
        "- **Initiator:** `{}` | NIC `{}:{}` (GID {}) | CUDA device `{}` (PCI `{}`)",
        meta.hostname,
        meta.rdma_device,
        meta.rdma_port,
        meta.gid_index,
        meta.cuda_device,
        meta.gpu_pci_bus_id.as_deref().unwrap_or("n/a")
    );
    let _ = writeln!(
        out,
        "- **QP Geometry:** `{} QPs/rank`, `window = {}`, `negotiated_read_depth = {}`, `warmup = {}`, `timed = {}`",
        meta.qps_per_rank,
        meta.window_per_qp,
        meta.negotiated_read_depth,
        meta.warmup_trials,
        meta.timed_trials
    );
    if let Some(probe) = &meta.gpu_landing_probe {
        let _ = writeln!(
            out,
            "- **GPU Landing Probe (`gpu{}`):** `usable={}`, `writes_ordering={}`, `same_root_complex={}` (`rdma={}`, `gpu={}`), loopback GPU `{:.2} GB/s` / host `{:.2} GB/s`",
            probe.cuda_device,
            probe.usable,
            probe.writes_ordering,
            probe.same_root_complex,
            probe.rdma_root_bus,
            probe.gpu_root_bus,
            probe.gpu_gbps,
            probe.host_gbps
        );
    }
    let _ = writeln!(
        out,
        "- **Overall Verdict:** `{}` (bytes_verified={}, thp_verified={}, ro1_fail_closed={})\n",
        if results.overall_verdict.passed {
            "PASS"
        } else {
            "FAIL"
        },
        results.overall_verdict.all_bytes_verified,
        results.overall_verdict.all_thp_verified,
        results.overall_verdict.ro1_fail_closed_verified
    );
    for note in &results.overall_verdict.notes {
        let _ = writeln!(out, "  - {note}");
    }
    if !results.overall_verdict.notes.is_empty() {
        out.push('\n');
    }

    // Spark Ranks & 2 MiB THP Verification Table
    let _ = writeln!(out, "## Spark Ranks & 2 MiB THP Arena Verification\n");
    let _ = writeln!(
        out,
        "| Rank | Host | NIC | Arena (MiB) | Rss (KiB) | AnonHugePages (KiB) | nohuge | Reg Est (KiB) | 2 MiB THP Verified |"
    );
    let _ = writeln!(out, "|---:|---|---|---:|---:|---:|---|---:|---|");
    for r in &meta.ranks {
        let _ = writeln!(
            out,
            "| {} | `{}` | `{}:{}` (GID {}) | {:.1} | {} | {} | {} | {:.1} | {} |",
            r.rank,
            r.hostname,
            r.rdma_device,
            r.rdma_port,
            r.gid_index,
            r.arena_bytes as f64 / (1024.0 * 1024.0),
            r.thp_stats.rss_kib,
            r.thp_stats.anon_huge_kib,
            r.thp_stats.nohuge_flag,
            r.thp_stats.registration_estimate_bytes as f64 / 1024.0,
            if r.thp_stats.verified_2mib_thp {
                "PASS"
            } else {
                "FAIL"
            }
        );
    }
    out.push('\n');

    // Suite 1: Decisive Cells
    if let Some(s1) = &results.suite1_decisive {
        let _ = writeln!(out, "## Suite 1 — Production Decisive Cells\n");
        let _ = writeln!(
            out,
            "| Cell | Op | Mem | Ranks | Payload | Batch/Rank | p50 (µs) | p95 (µs) | p99 (µs) | Max Rank p50 (µs) | Median GB/s | Ops/s | Mops/s | Bytes OK | Bar |"
        );
        let _ = writeln!(
            out,
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"
        );
        for cell in s1.engram_cells.iter().chain(s1.kv_cells.iter()) {
            let bar = match (&cell.bar_description, cell.bar_passed) {
                (Some(desc), Some(true)) => format!("PASS ({desc})"),
                (Some(desc), Some(false)) => format!("MISS ({desc})"),
                _ => "n/a".into(),
            };
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | {} | {} B | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.0} | {:.3} | {} | {} |",
                cell.cell_id,
                cell.op,
                cell.memory_kind,
                cell.rank_count,
                cell.payload_bytes,
                cell.batch_per_rank,
                cell.summary.fleet_latency_us.p50_us,
                cell.summary.fleet_latency_us.p95_us,
                cell.summary.fleet_latency_us.p99_us,
                cell.summary.max_rank_p50_us,
                cell.summary.median_gb_s,
                cell.summary.median_ops_s,
                cell.summary.median_mops_s,
                if cell.summary.all_bytes_verified { "PASS" } else { "FAIL" },
                bar
            );
        }
        out.push('\n');
    }

    // Suite 2: 1/2/6-rank WRITE Congestion Diagnosis
    if let Some(s2) = &results.suite2_write_congestion {
        let _ = writeln!(
            out,
            "## Suite 2 — 1/2/6-Rank 400G -> 100G WRITE Congestion & Hardware Counters\n"
        );
        let _ = writeln!(
            out,
            "| Cell | Ranks | Payload | p50 (µs) | p99 (µs) | Median GB/s | Bytes OK | Init xmit_wait | Init PFC RX/TX | Init ECN / CNP_h / CNP_s | Init OOS / SeqErr / RNR | Tgt OOS / Dup / RxWr |"
        );
        let _ = writeln!(
            out,
            "|---|---:|---:|---:|---:|---:|---|---:|---|---|---|---|"
        );
        for c in &s2.cells {
            let hi = &c.summary.initiator_counter_totals;
            let ht = &c.summary.target_counter_totals;
            let _ = writeln!(
                out,
                "| `{}` | {} | {} B | {:.2} | {:.2} | {:.2} | {} | {} | {} / {} | {} / {} / {} | {} / {} / {} | {} / {} / {} |",
                c.cell_id,
                c.rank_count,
                c.payload_bytes,
                c.summary.fleet_latency_us.p50_us,
                c.summary.fleet_latency_us.p99_us,
                c.summary.median_gb_s,
                if c.summary.all_bytes_verified { "PASS" } else { "FAIL" },
                fmt_opt_u64(hi.port_xmit_wait),
                fmt_opt_u64(hi.pfc_rx_pause_total),
                fmt_opt_u64(hi.pfc_tx_pause_total),
                fmt_opt_u64(hi.np_ecn_marked_roce_packets),
                fmt_opt_u64(hi.rp_cnp_handled),
                fmt_opt_u64(hi.np_cnp_sent),
                fmt_opt_u64(hi.out_of_sequence),
                fmt_opt_u64(hi.packet_seq_err),
                fmt_opt_u64(hi.rnr_nak_retry_err),
                fmt_opt_u64(ht.out_of_sequence),
                fmt_opt_u64(ht.duplicate_request),
                fmt_opt_u64(ht.rx_write_requests),
            );
        }
        out.push('\n');
    }

    // Suite 3: Matched Interleaved max_inflight_write_bytes A/B
    if let Some(s3) = &results.suite3_write_inflight_ab {
        let _ = writeln!(
            out,
            "## Suite 3 — Matched Interleaved A/B: `EngineConfig.max_inflight_write_bytes`\n"
        );
        let _ = writeln!(
            out,
            "- **Recommended Production Default:** `{}` (`{}`)",
            s3.recommended_arm_label,
            fmt_limit(s3.recommended_max_inflight_write_bytes)
        );
        let _ = writeln!(out, "- **Rationale:** {}\n", s3.recommendation_rationale);
        let _ = writeln!(
            out,
            "| Ranks | Payload | Arm | Limit | p50 (µs) | p95 (µs) | p99 (µs) | Median GB/s | Bytes OK | Init xmit_wait | Init PFC RX/TX | Init ECN/CNP | OOS/SeqErr |"
        );
        let _ = writeln!(
            out,
            "|---:|---:|---|---|---:|---:|---:|---:|---|---:|---|---|---|"
        );
        for cmp in &s3.comparisons {
            for (arm_label, cell) in &cmp.arms {
                let hi = &cell.summary.initiator_counter_totals;
                let _ = writeln!(
                    out,
                    "| {} | {} B | `{}` | {} | {:.2} | {:.2} | {:.2} | {:.2} | {} | {} | {}/{} | {}/{} | {}/{} |",
                    cmp.rank_count,
                    cmp.payload_bytes,
                    arm_label,
                    fmt_limit(cell.engine_config.max_inflight_write_bytes),
                    cell.summary.fleet_latency_us.p50_us,
                    cell.summary.fleet_latency_us.p95_us,
                    cell.summary.fleet_latency_us.p99_us,
                    cell.summary.median_gb_s,
                    if cell.summary.all_bytes_verified { "PASS" } else { "FAIL" },
                    fmt_opt_u64(hi.port_xmit_wait),
                    fmt_opt_u64(hi.pfc_rx_pause_total),
                    fmt_opt_u64(hi.pfc_tx_pause_total),
                    fmt_opt_u64(hi.np_ecn_marked_roce_packets),
                    fmt_opt_u64(hi.rp_cnp_handled),
                    fmt_opt_u64(hi.out_of_sequence),
                    fmt_opt_u64(hi.packet_seq_err),
                );
            }
        }
        out.push('\n');
        let _ = writeln!(out, "### Suite 3 Paired Ratios (Numerator / Denominator)\n");
        let _ = writeln!(
            out,
            "| Ranks | Payload | Comparison | Pairs | Throughput Ratio (med) | Latency Ratio (med) | p50 Ratio | p99 Ratio |"
        );
        let _ = writeln!(out, "|---:|---:|---|---:|---:|---:|---:|---:|");
        for cmp in &s3.comparisons {
            for r in &cmp.paired_ratios {
                let _ = writeln!(
                    out,
                    "| {} | {} B | `{}` / `{}` | {} | {:.4}x | {:.4}x | {:.4}x | {:.4}x |",
                    cmp.rank_count,
                    cmp.payload_bytes,
                    r.numerator_arm,
                    r.denominator_arm,
                    r.paired_samples,
                    r.throughput_ratio_median,
                    r.latency_ratio_median,
                    r.p50_latency_ratio,
                    r.p99_latency_ratio,
                );
            }
        }
        out.push('\n');
    }

    // Suite 4: gpu0 RO=0 vs RO=1 A/B
    if let Some(s4) = &results.suite4_gpu_ro_ab {
        let _ = writeln!(
            out,
            "## Suite 4 — `gpu{}` `RO=0` vs `RO=1` (`relaxed_read_source`) GPUDirect dmabuf A/B\n",
            s4.cuda_device
        );
        let _ = writeln!(
            out,
            "- **RO=1 Registration Supported:** `{}`{}",
            s4.ro1_registration_supported,
            s4.ro1_registration_error
                .as_ref()
                .map_or(String::new(), |e| format!(" (`{e}`)"))
        );
        let _ = writeln!(
            out,
            "- **RO=1 WRITE Byte Integrity:** `{}`",
            s4.ro1_write_data_integrity_passed
        );
        let _ = writeln!(
            out,
            "- **RO=1 RDMA_READ Fail-Closed Check:** `attempted={}`, `rejected_fail_closed={}`, `drained_terminal={}`, `poison_intact={}`{}",
            s4.ro1_read_fail_closed.attempted,
            s4.ro1_read_fail_closed.rejected_fail_closed,
            s4.ro1_read_fail_closed.probe_engine_drained_terminal,
            s4.ro1_read_fail_closed.poison_buffer_intact,
            s4.ro1_read_fail_closed
                .rejection_error
                .as_ref()
                .map_or(String::new(), |e| format!(" (`{e}`)"))
        );
        let _ = writeln!(out, "- **Verdict:** {}\n", s4.verdict_summary);

        let _ = writeln!(
            out,
            "| Op | Payload | Ranks | RO=0 p50 (µs) | RO=0 GB/s | RO=0 OK | RO=1 p50 (µs) | RO=1 GB/s | RO=1 OK | RO=1/RO=0 GB/s | RO=1/RO=0 p50 |"
        );
        let _ = writeln!(
            out,
            "|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|"
        );
        for cmp in &s4.write_comparisons {
            let (r1_p50, r1_gb, r1_ok) = match &cmp.ro1 {
                Some(c) => (
                    format!("{:.2}", c.summary.fleet_latency_us.p50_us),
                    format!("{:.2}", c.summary.median_gb_s),
                    if c.summary.all_bytes_verified {
                        "PASS"
                    } else {
                        "FAIL"
                    }
                    .to_string(),
                ),
                None => ("n/a".into(), "n/a".into(), "UNSUPPORTED".into()),
            };
            let (tp_ratio, lat_ratio) = match &cmp.ro1_over_ro0 {
                Some(r) => (
                    format!("{:.4}x", r.throughput_ratio_median),
                    format!("{:.4}x", r.p50_latency_ratio),
                ),
                None => ("n/a".into(), "n/a".into()),
            };
            let _ = writeln!(
                out,
                "| `kv_write` | {} B | {} | {:.2} | {:.2} | {} | {} | {} | {} | {} | {} |",
                cmp.payload_bytes,
                cmp.rank_count,
                cmp.ro0.summary.fleet_latency_us.p50_us,
                cmp.ro0.summary.median_gb_s,
                if cmp.ro0.summary.all_bytes_verified {
                    "PASS"
                } else {
                    "FAIL"
                },
                r1_p50,
                r1_gb,
                r1_ok,
                tp_ratio,
                lat_ratio,
            );
        }
        for rd in &s4.kv_read_ro0_cells {
            let _ = writeln!(
                out,
                "| `kv_read` | {} B | {} | {:.2} | {:.2} | {} | fail-closed | fail-closed | {} | n/a | n/a |",
                rd.payload_bytes,
                rd.rank_count,
                rd.summary.fleet_latency_us.p50_us,
                rd.summary.median_gb_s,
                if rd.summary.all_bytes_verified {
                    "PASS"
                } else {
                    "FAIL"
                },
                if s4.ro1_read_fail_closed.rejected_fail_closed {
                    "REJECTED (OK)"
                } else {
                    "FAIL"
                },
            );
        }
        out.push('\n');
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_and_medians_match_nearest_rank() {
        let p = compute_percentiles(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]);
        assert_eq!(p.min_us, 10.0);
        assert_eq!(p.p50_us, 50.0);
        assert_eq!(p.p95_us, 100.0);
        assert_eq!(p.p99_us, 100.0);
        assert_eq!(p.max_us, 100.0);
        assert!((p.mean_us - 55.0).abs() < 1e-9);
        assert!((median_f64(&[10.0, 30.0, 20.0]) - 20.0).abs() < 1e-9);
        assert!((median_f64(&[10.0, 40.0, 20.0, 30.0]) - 25.0).abs() < 1e-9);
    }

    #[test]
    fn recommend_write_inflight_picks_clean_low_congestion_winner() {
        let mk_cell = |limit: Option<usize>, gb: f64, p99: f64, oos: u64, ok: bool| CellReport {
            cell_id: "c".into(),
            suite: "suite3".into(),
            op: "write".into(),
            memory_kind: "gpu_dmabuf".into(),
            payload_bytes: 41_984,
            batch_per_rank: 1024,
            rank_count: 6,
            engine_config: MeasuredEngineConfig {
                qps_per_rank: 4,
                window_per_qp: 256,
                max_chain: 16,
                negotiated_read_depth: 16,
                drain_timeout_ms: 500,
                max_inflight_write_bytes: limit,
                relaxed_read_source: false,
            },
            bar_description: None,
            bar_passed: None,
            summary: CellSummary {
                timed_trials: 3,
                warmup_excluded: 1,
                fleet_latency_us: LatencyPercentilesUs {
                    min_us: p99 * 0.8,
                    p50_us: p99 * 0.9,
                    p95_us: p99,
                    p99_us: p99,
                    max_us: p99,
                    mean_us: p99 * 0.9,
                },
                max_rank_p50_us: p99 * 0.9,
                start_skew_us: LatencyPercentilesUs::default(),
                all_trials_overlap: true,
                median_gb_s: gb,
                mean_gb_s: gb,
                median_ops_s: 1000.0,
                median_mops_s: 0.001,
                all_bytes_verified: ok,
                total_mismatched_bytes: u64::from(!ok),
                initiator_counter_totals: G0CounterHighlights {
                    out_of_sequence: Some(oos),
                    ..Default::default()
                },
                target_counter_totals: G0CounterHighlights::default(),
            },
            samples: Vec::new(),
        };

        let mut arms = BTreeMap::new();
        arms.insert("1_mib".into(), mk_cell(Some(1_048_576), 47.0, 5400.0, 2, true));
        arms.insert("2_mib".into(), mk_cell(Some(2_097_152), 47.5, 5200.0, 0, true));
        arms.insert("unbounded".into(), mk_cell(None, 47.8, 18000.0, 450, true));

        let cmp = WriteInflightCellAb {
            rank_count: 6,
            payload_bytes: 41_984,
            batch_per_rank: 1024,
            arms,
            paired_ratios: Vec::new(),
        };
        let (limit, label, _) = recommend_write_inflight_limit(&[cmp]);
        assert_eq!(limit, Some(2_097_152));
        assert_eq!(label, "2_mib");
    }

    #[test]
    fn recommend_write_inflight_prefers_six_rank_bar_and_worst_cell_over_mean() {
        let mk_cell = |rank_count: usize, limit: Option<usize>, gb: f64, p99: f64, oos: u64| {
            CellReport {
                cell_id: format!("c_{rank_count}r"),
                suite: "suite3".into(),
                op: "write".into(),
                memory_kind: "gpu_dmabuf".into(),
                payload_bytes: 41_984,
                batch_per_rank: 1024,
                rank_count,
                engine_config: MeasuredEngineConfig {
                    qps_per_rank: 4,
                    window_per_qp: 256,
                    max_chain: 16,
                    negotiated_read_depth: 16,
                    drain_timeout_ms: 500,
                    max_inflight_write_bytes: limit,
                    relaxed_read_source: false,
                },
                bar_description: None,
                bar_passed: None,
                summary: CellSummary {
                    timed_trials: 3,
                    warmup_excluded: 1,
                    fleet_latency_us: LatencyPercentilesUs {
                        min_us: p99 * 0.8,
                        p50_us: p99 * 0.9,
                        p95_us: p99,
                        p99_us: p99,
                        max_us: p99,
                        mean_us: p99 * 0.9,
                    },
                    max_rank_p50_us: p99 * 0.9,
                    start_skew_us: LatencyPercentilesUs::default(),
                    all_trials_overlap: true,
                    median_gb_s: gb,
                    mean_gb_s: gb,
                    median_ops_s: 1000.0,
                    median_mops_s: 0.001,
                    all_bytes_verified: true,
                    total_mismatched_bytes: 0,
                    initiator_counter_totals: G0CounterHighlights {
                        out_of_sequence: Some(oos),
                        ..Default::default()
                    },
                    target_counter_totals: G0CounterHighlights::default(),
                },
                samples: Vec::new(),
            }
        };

        // Case 1: `unbounded` has HIGHER mean GB/s (35.0 vs 27.5) because 2-rank is 48 GB/s,
        // but misses the 6-rank >= 25 GB/s bar (22.0 GB/s), whereas `2_mib` meets the 6-rank bar
        // (27.0 GB/s). `2_mib` MUST win.
        let mut arms_2r = BTreeMap::new();
        arms_2r.insert("unbounded".into(), mk_cell(2, None, 48.0, 2000.0, 0));
        arms_2r.insert("2_mib".into(), mk_cell(2, Some(2_097_152), 28.0, 3000.0, 5));
        let mut arms_6r = BTreeMap::new();
        arms_6r.insert("unbounded".into(), mk_cell(6, None, 22.0, 4000.0, 0));
        arms_6r.insert("2_mib".into(), mk_cell(6, Some(2_097_152), 27.0, 3500.0, 5));

        let (limit, label, rationale) = recommend_write_inflight_limit(&[
            WriteInflightCellAb {
                rank_count: 2,
                payload_bytes: 41_984,
                batch_per_rank: 1024,
                arms: arms_2r,
                paired_ratios: Vec::new(),
            },
            WriteInflightCellAb {
                rank_count: 6,
                payload_bytes: 41_984,
                batch_per_rank: 1024,
                arms: arms_6r,
                paired_ratios: Vec::new(),
            },
        ]);
        assert_eq!(limit, Some(2_097_152));
        assert_eq!(label, "2_mib");
        assert!(rationale.contains(">= 25 GB/s bar MET"), "{rationale}");

        // Case 2: Both arms meet the 6-rank >= 25 GB/s bar, `unbounded` has higher mean (38.0 vs
        // 35.5) and zero congestion, but suffers a worst-cell cliff (26.0 GB/s vs `1_mib`'s 35.0
        // GB/s). Worst-cell `min_gb_s` ranks before congestion/p99/mean, so `1_mib` MUST win.
        let mut c1 = BTreeMap::new();
        c1.insert("unbounded".into(), mk_cell(6, None, 50.0, 2000.0, 0));
        c1.insert("1_mib".into(), mk_cell(6, Some(1_048_576), 36.0, 3000.0, 5));
        let mut c2 = BTreeMap::new();
        c2.insert("unbounded".into(), mk_cell(6, None, 26.0, 2500.0, 0));
        c2.insert("1_mib".into(), mk_cell(6, Some(1_048_576), 35.0, 3100.0, 5));

        let (limit2, label2, _) = recommend_write_inflight_limit(&[
            WriteInflightCellAb {
                rank_count: 6,
                payload_bytes: 41_984,
                batch_per_rank: 1024,
                arms: c1,
                paired_ratios: Vec::new(),
            },
            WriteInflightCellAb {
                rank_count: 6,
                payload_bytes: 91_136,
                batch_per_rank: 1024,
                arms: c2,
                paired_ratios: Vec::new(),
            },
        ]);
        assert_eq!(limit2, Some(1_048_576));
        assert_eq!(label2, "1_mib");
    }
}
