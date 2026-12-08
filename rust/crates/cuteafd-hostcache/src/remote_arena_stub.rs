//! Deterministic in-memory RemoteArena stub for G1 hostcache simulation & fault-injection suites
//! (RFC #425 R2 §§ 3, 4a, 6 G1, I1, I2, I7, N3).
//!
//! Models a multi-rank Spark prefix tier over virtual time:
//! - Flat virtual chunks mapped across `N` Spark ranks in 2 MiB round-robin stripes using
//!   [`cuteafd_core::remote_arena::split_striped_extent`].
//! - Dual-boundary extent splitting: device region boundaries AND 2 MiB stripe boundaries
//!   (plus `max_msg_bytes`).
//! - Per-rank in-flight RDMA_WRITE byte pacing (`max_inflight_write_bytes`, RFC I7).
//! - Direct-CQ progress inside `completed`, `wait`, and `release_barrier` without `tick()` (RFC I1).
//! - Full 5-step `#408` terminal drain across all ranks with programmable fault injection
//!   (rank crash, partial post, mid-chain CQE error, slow rank, drain timeout, cancel-then-drain).

use crate::cache::{
    DeviceSnapshot, EvictDecision, HostCache, RestoreOutcome, RestoreTarget, StoreOutcome,
    StoreTicket, TickReport,
};
use crate::config::Config;
use crate::copy::{CopyEngine, DeviceRange, Event, Stream};
use crate::pool::{HostChunk, HostRange, Layout, PinnedMemory};
use crate::sim::clocked::POLL_QUANTUM_NS;
use crate::sim::CacheOps;
use crate::snapshot::{DevicePageId, EvictionOrder, Hit, Key};
use anyhow::{anyhow, bail, ensure, Result};
use cuteafd_core::prefix::ReuseRule;
use cuteafd_core::remote_arena::{
    split_striped_extent, StripeSlice, REMOTE_ARENA_STRIPE_BYTES, REMOTE_ARENA_THP_BYTES,
};
use std::collections::{BTreeMap, VecDeque};

/// One registered contiguous device allocation inside [`StubRemoteArena`]'s fake device memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StubDeviceRegion {
    pub base: u64,
    pub bytes: usize,
    pub device_id: i32,
}

/// Performance, stripe, and capacity model for [`StubRemoteArena`].
#[derive(Clone, Debug, PartialEq)]
pub struct RemoteArenaModel {
    /// Number of Spark ranks (`>= 1`).
    pub num_ranks: usize,
    /// Per-rank Spark arena capacity in bytes (nonzero multiple of 2 MiB).
    pub rank_arena_bytes: usize,
    /// Maximum single RDMA message size in bytes.
    pub max_msg_bytes: usize,
    /// Per-rank RDMA_WRITE bandwidth in bytes/ns.
    pub write_bytes_per_ns: f64,
    /// Per-rank RDMA_READ bandwidth in bytes/ns.
    pub read_bytes_per_ns: f64,
    /// Fixed latency per submitted RDMA op chain on a rank, in virtual nanoseconds.
    pub per_op_latency_ns: u64,
    /// Optional per-rank in-flight RDMA_WRITE byte bound (RFC I7 pacing).
    pub max_inflight_write_bytes: Option<usize>,
    /// Optional explicit device regions (must partition/cover device ranges); when empty, a
    /// single device region `[0, device_bytes)` on GPU 0 is registered.
    pub device_regions: Vec<StubDeviceRegion>,
}

impl RemoteArenaModel {
    /// Builds a balanced model over `num_ranks` Spark ranks holding at least `total_host_bytes`,
    /// rounding each rank's arena up to a 2 MiB THP multiple.
    pub fn for_cluster(num_ranks: usize, total_host_bytes: usize) -> Self {
        let ranks = num_ranks.max(1);
        let per_rank_raw = total_host_bytes.div_ceil(ranks).max(REMOTE_ARENA_THP_BYTES);
        let rank_arena_bytes = per_rank_raw.div_ceil(REMOTE_ARENA_THP_BYTES) * REMOTE_ARENA_THP_BYTES;
        Self {
            num_ranks: ranks,
            rank_arena_bytes,
            max_msg_bytes: 64 * 1024 * 1024,
            write_bytes_per_ns: 25.0,
            read_bytes_per_ns: 25.0,
            per_op_latency_ns: 10_000,
            max_inflight_write_bytes: None,
            device_regions: Vec::new(),
        }
    }

    pub fn total_arena_bytes(&self) -> usize {
        self.num_ranks.saturating_mul(self.rank_arena_bytes)
    }
}

/// Programmable fault injected into [`StubRemoteArena`] for RFC §6 G1 testing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RemoteArenaFault {
    /// Kills `rank` on the next poll or submission touching it, triggering `#408` drain across
    /// all ranks and transitioning the engine to terminal failure.
    RankCrash { rank: usize },
    /// Causes the next `d2h_many`/`h2d_many` touching `rank` to accept only `accepted_ops` ops
    /// before failing, triggering `#408` drain across all ranks.
    PartialPost { rank: usize, accepted_ops: usize },
    /// Executes `0..fail_op_index` ops on `rank` (leaving partial remote/device writes), then
    /// delivers a non-SUCCESS CQE on `fail_op_index`, flushes trailing ops, and runs `#408` drain.
    MidChainCqeError { rank: usize, fail_op_index: usize },
    /// Adds extra virtual latency to every future op on `rank` (models RFC I7 straggler rank).
    SlowRank { rank: usize, extra_latency_ns: u64 },
    /// Drops the `ib_drain_sq` marker flush on `rank` when `#408` drain runs, leaving DMA
    /// quiescence unproven (`release_barrier` fails closed so `HostCache` keeps storage held).
    DrainTimeout { rank: usize },
}

/// Terminal health / drain state of [`StubRemoteArena`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StubTerminalState {
    Active,
    /// `#408` drain proved DMA quiescence across every rank (all QPs ERR, all markers flushed,
    /// all QP sets destroyed).
    TerminalQuiescent { reason: String },
    /// `#408` drain failed to prove quiescence (e.g. marker timeout); storage must stay held.
    TerminalUnproven { reason: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Direction {
    Write,
    Read,
}

#[derive(Clone, Copy, Debug)]
struct RdmaOp {
    stream: Stream,
    issue_seq: u64,
    direction: Direction,
    device_addr: usize,
    remote_offset: usize,
    bytes: usize,
    fail_with_cqe_error: bool,
}

#[derive(Clone, Copy, Debug)]
struct PendingOp {
    op: RdmaOp,
    completion_ns: u64,
}

#[derive(Clone, Copy, Debug)]
struct VirtualChunk {
    base_flat_offset: u64,
    bytes: usize,
}

struct StubRank {
    arena: Vec<u8>,
    pending: BTreeMap<(u64, u64), PendingOp>,
    paced_writes: VecDeque<RdmaOp>,
    inflight_write_bytes: usize,
    last_completion_ns: u64,
    extra_latency_ns: u64,
    errored: bool,
    set_destroyed: bool,
    drop_drain_marker: bool,
    crash_armed: bool,
    partial_post: Option<usize>,
    mid_chain_error: Option<usize>,
    writes_completed: u64,
    reads_completed: u64,
    bytes_written: u64,
    bytes_read: u64,
}

impl StubRank {
    fn new(arena_bytes: usize) -> Self {
        Self {
            arena: vec![0u8; arena_bytes],
            pending: BTreeMap::new(),
            paced_writes: VecDeque::new(),
            inflight_write_bytes: 0,
            last_completion_ns: 0,
            extra_latency_ns: 0,
            errored: false,
            set_destroyed: false,
            drop_drain_marker: false,
            crash_armed: false,
            partial_post: None,
            mid_chain_error: None,
            writes_completed: 0,
            reads_completed: 0,
            bytes_written: 0,
            bytes_read: 0,
        }
    }

    fn has_pending_for(&self, stream: Stream, up_to_seq: u64) -> bool {
        self.pending
            .values()
            .any(|p| p.op.stream == stream && p.op.issue_seq <= up_to_seq)
            || self
                .paced_writes
                .iter()
                .any(|op| op.stream == stream && op.issue_seq <= up_to_seq)
    }

    fn earliest_due_for(&self, stream: Stream, up_to_seq: u64) -> Option<u64> {
        self.pending
            .values()
            .filter(|p| p.op.stream == stream && p.op.issue_seq <= up_to_seq)
            .map(|p| p.completion_ns)
            .min()
    }

    fn max_completion_for(&self, stream: Stream) -> Option<u64> {
        self.pending
            .values()
            .filter(|p| p.op.stream == stream)
            .map(|p| p.completion_ns)
            .max()
    }
}

/// Deterministic per-rank telemetry snapshot for verifying balanced 2 MiB striping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StubRankStats {
    pub rank: usize,
    pub writes_completed: u64,
    pub reads_completed: u64,
    pub bytes_written: u64,
    pub bytes_read: u64,
    pub set_destroyed: bool,
}

#[derive(Clone, Copy, Debug)]
struct RecordedEvent {
    stream: Stream,
    up_to_seq: u64,
}

/// In-memory virtual-clock RemoteArena copy engine driving [`HostCache`] and [`crate::sim::Simulator`].
pub struct StubRemoteArena {
    model: RemoteArenaModel,
    device: Vec<u8>,
    regions: Vec<StubDeviceRegion>,
    ranks: Vec<StubRank>,
    chunks: Vec<Option<VirtualChunk>>,
    chunk_stride: u64,
    next_flat_offset: u64,
    now_ns: u64,
    op_seq: u64,
    issue_seq: u64,
    stream_last_seq: [u64; 2],
    events: Vec<RecordedEvent>,
    submissions: u64,
    stripe_splits: u64,
    region_splits: u64,
    terminal: StubTerminalState,
    drain_trace: Vec<String>,
    failure_records: Vec<String>,
    /// Active holds representing live landing/source DMA lifetimes for `#408` cancel-then-drain tests.
    active_holds: Vec<Box<dyn FnOnce() + Send>>,
    retained_holds_after_unproven_drain: usize,
}

impl StubRemoteArena {
    pub fn new(model: RemoteArenaModel, device_bytes: usize) -> Result<Self> {
        ensure!(model.num_ranks > 0, "StubRemoteArena requires at least one rank");
        ensure!(
            model.rank_arena_bytes > 0 && model.rank_arena_bytes % REMOTE_ARENA_STRIPE_BYTES == 0,
            "rank_arena_bytes ({}) must be a positive multiple of 2 MiB",
            model.rank_arena_bytes
        );
        ensure!(model.max_msg_bytes > 0, "max_msg_bytes must be positive");
        let mut regions = if model.device_regions.is_empty() {
            vec![StubDeviceRegion {
                base: 0,
                bytes: device_bytes,
                device_id: 0,
            }]
        } else {
            model.device_regions.clone()
        };
        regions.sort_unstable_by_key(|r| r.base);
        let mut prev_end = 0u64;
        for region in &regions {
            ensure!(region.bytes > 0, "device region must be non-empty");
            let end = region
                .base
                .checked_add(region.bytes as u64)
                .ok_or_else(|| anyhow!("device region overflow"))?;
            ensure!(
                region.base >= prev_end && (end as usize) <= device_bytes,
                "overlapping or out-of-bounds device region {:?} in {device_bytes} B device",
                region
            );
            prev_end = end;
        }
        let ranks = (0..model.num_ranks)
            .map(|_| StubRank::new(model.rank_arena_bytes))
            .collect();
        Ok(Self {
            model,
            device: vec![0u8; device_bytes],
            regions,
            ranks,
            chunks: Vec::new(),
            chunk_stride: 0,
            next_flat_offset: 0,
            now_ns: 0,
            op_seq: 0,
            issue_seq: 0,
            stream_last_seq: [0; 2],
            events: Vec::new(),
            submissions: 0,
            stripe_splits: 0,
            region_splits: 0,
            terminal: StubTerminalState::Active,
            drain_trace: Vec::new(),
            failure_records: Vec::new(),
            active_holds: Vec::new(),
            retained_holds_after_unproven_drain: 0,
        })
    }

    pub fn model(&self) -> &RemoteArenaModel {
        &self.model
    }

    pub fn terminal_state(&self) -> &StubTerminalState {
        &self.terminal
    }

    pub fn is_terminal(&self) -> bool {
        !matches!(self.terminal, StubTerminalState::Active)
    }

    pub fn drain_trace(&self) -> &[String] {
        &self.drain_trace
    }

    pub fn failure_records(&self) -> &[String] {
        &self.failure_records
    }

    pub fn stripe_splits(&self) -> u64 {
        self.stripe_splits
    }

    pub fn region_splits(&self) -> u64 {
        self.region_splits
    }

    pub fn retained_holds_after_unproven_drain(&self) -> usize {
        self.retained_holds_after_unproven_drain
    }

    /// Attaches a DMA lifetime callback fired strictly after all in-flight work completes or
    /// `#408` drain proves quiescence (never fired if drain quiescence is unproven).
    pub fn attach_dma_hold(&mut self, on_release: impl FnOnce() + Send + 'static) {
        self.active_holds.push(Box::new(on_release));
    }

    pub fn active_holds_len(&self) -> usize {
        self.active_holds.len()
    }

    pub fn rank_stats(&self) -> Vec<StubRankStats> {
        self.ranks
            .iter()
            .enumerate()
            .map(|(rank, r)| StubRankStats {
                rank,
                writes_completed: r.writes_completed,
                reads_completed: r.reads_completed,
                bytes_written: r.bytes_written,
                bytes_read: r.bytes_read,
                set_destroyed: r.set_destroyed,
            })
            .collect()
    }

    pub fn rank_arena(&self, rank: usize) -> &[u8] {
        &self.ranks[rank].arena
    }

    pub fn write_device(&mut self, range: DeviceRange, bytes: &[u8]) {
        assert_eq!(range.bytes, bytes.len(), "device write length mismatch");
        let start = range.addr as usize;
        let end = start.checked_add(range.bytes).expect("device write overflow");
        assert!(end <= self.device.len(), "device write out of bounds");
        self.device[start..end].copy_from_slice(bytes);
    }

    pub fn read_device(&self, range: DeviceRange) -> Vec<u8> {
        let start = range.addr as usize;
        let end = start.checked_add(range.bytes).expect("device read overflow");
        assert!(end <= self.device.len(), "device read out of bounds");
        self.device[start..end].to_vec()
    }

    pub fn inject(&mut self, fault: RemoteArenaFault) {
        match fault {
            RemoteArenaFault::RankCrash { rank } => {
                if let Some(r) = self.ranks.get_mut(rank) {
                    r.crash_armed = true;
                }
            }
            RemoteArenaFault::PartialPost { rank, accepted_ops } => {
                if let Some(r) = self.ranks.get_mut(rank) {
                    r.partial_post = Some(accepted_ops);
                }
            }
            RemoteArenaFault::MidChainCqeError {
                rank,
                fail_op_index,
            } => {
                if let Some(r) = self.ranks.get_mut(rank) {
                    r.mid_chain_error = Some(fail_op_index);
                }
            }
            RemoteArenaFault::SlowRank {
                rank,
                extra_latency_ns,
            } => {
                if let Some(r) = self.ranks.get_mut(rank) {
                    r.extra_latency_ns = extra_latency_ns;
                }
            }
            RemoteArenaFault::DrainTimeout { rank } => {
                if let Some(r) = self.ranks.get_mut(rank) {
                    r.drop_drain_marker = true;
                }
            }
        }
    }

    /// Explicitly triggers `#408` cancel-then-drain across all ranks (e.g. peer death / teardown).
    pub fn trigger_terminal_drain(&mut self, reason: impl Into<String>) {
        self.fail_and_drain_all(reason.into());
    }

    /// Advances virtual clock by `nanos` and executes due CQEs across all ranks.
    pub fn advance(&mut self, nanos: u64) {
        self.now_ns = self.now_ns.saturating_add(nanos);
        let _ = self.poll_all_ranks();
    }

    fn ensure_active(&self) -> Result<()> {
        match &self.terminal {
            StubTerminalState::Active => Ok(()),
            StubTerminalState::TerminalQuiescent { reason }
            | StubTerminalState::TerminalUnproven { reason } => {
                bail!("StubRemoteArena is terminal: {reason}")
            }
        }
    }

    fn resolve_flat_offset(&self, host: HostRange) -> Result<u64> {
        let chunk = self
            .chunks
            .get(host.chunk as usize)
            .and_then(Option::as_ref)
            .ok_or_else(|| anyhow!("remote host chunk {} is not allocated", host.chunk))?;
        let end = host
            .offset
            .checked_add(host.bytes)
            .ok_or_else(|| anyhow!("host range offset overflow"))?;
        ensure!(
            end <= chunk.bytes,
            "host range {}..{} exceeds chunk {} ({} B)",
            host.offset,
            end,
            host.chunk,
            chunk.bytes
        );
        chunk
            .base_flat_offset
            .checked_add(host.offset as u64)
            .ok_or_else(|| anyhow!("flat virtual offset overflow"))
    }

    /// Splits `(device, host)` across registered device regions first, then across 2 MiB stripes
    /// and `max_msg_bytes`, appending per-rank ops without mutating engine state on validation error.
    fn plan_extents(
        &self,
        stream: Stream,
        direction: Direction,
        copies: &[(DeviceRange, HostRange)],
    ) -> Result<(Vec<Vec<RdmaOp>>, u64, u64)> {
        let mut per_rank: Vec<Vec<RdmaOp>> = (0..self.model.num_ranks).map(|_| Vec::new()).collect();
        let mut stripes_out = Vec::new();
        let mut region_splits = 0u64;
        let mut stripe_splits = 0u64;
        let next_issue = self.issue_seq + 1;

        for &(device, host) in copies {
            ensure!(
                device.bytes == host.bytes,
                "copy length mismatch: device {} B vs host {} B",
                device.bytes,
                host.bytes
            );
            let base_flat = self.resolve_flat_offset(host)?;
            let dev_end = device
                .addr
                .checked_add(device.bytes as u64)
                .ok_or_else(|| anyhow!("device range overflows u64"))?;
            ensure!(
                (dev_end as usize) <= self.device.len(),
                "device range {}..{} exceeds {} B",
                device.addr,
                dev_end,
                self.device.len()
            );
            if device.bytes == 0 {
                continue;
            }

            // Step 1: split at registered device region boundaries.
            let mut addr = device.addr;
            let mut parts_for_extent = 0u64;
            while addr < dev_end {
                let idx = self.regions.partition_point(|r| r.base <= addr);
                let region = idx
                    .checked_sub(1)
                    .and_then(|i| self.regions.get(i))
                    .ok_or_else(|| anyhow!("device address {addr:#x} is not registered"))?;
                let limit = region.base + region.bytes as u64;
                ensure!(
                    addr < limit,
                    "device range crosses unregistered gap at {addr:#x}"
                );
                let piece_bytes = (dev_end.min(limit) - addr) as usize;
                let piece_offset = (addr - device.addr) as usize;
                let piece_flat = base_flat
                    .checked_add(piece_offset as u64)
                    .ok_or_else(|| anyhow!("piece flat offset overflow"))?;
                parts_for_extent += 1;

                // Step 2: split at 2 MiB stripe boundaries & max_msg_bytes (RFC §4a, N3).
                stripes_out.clear();
                split_striped_extent(
                    piece_flat,
                    piece_bytes,
                    self.model.num_ranks,
                    self.model.rank_arena_bytes as u64,
                    self.model.max_msg_bytes,
                    &mut stripes_out,
                )
                .map_err(|e| anyhow!("{e}"))?;
                if stripes_out.len() > 1 {
                    stripe_splits += (stripes_out.len() - 1) as u64;
                }
                for slice in &stripes_out {
                    let StripeSlice {
                        rank,
                        remote_offset,
                        offset_in_extent,
                        bytes,
                    } = *slice;
                    per_rank[rank].push(RdmaOp {
                        stream,
                        issue_seq: next_issue,
                        direction,
                        device_addr: (addr as usize) + offset_in_extent,
                        remote_offset: remote_offset as usize,
                        bytes,
                        fail_with_cqe_error: false,
                    });
                }
                addr += piece_bytes as u64;
            }
            if parts_for_extent > 1 {
                region_splits += parts_for_extent - 1;
            }
        }
        Ok((per_rank, region_splits, stripe_splits))
    }

    fn enqueue_on_rank(&mut self, rank_idx: usize, op: RdmaOp) {
        if op.direction == Direction::Write {
            if let Some(limit) = self.model.max_inflight_write_bytes {
                let rank = &mut self.ranks[rank_idx];
                let projected = rank.inflight_write_bytes.saturating_add(op.bytes);
                if projected > limit && rank.inflight_write_bytes > 0 {
                    rank.paced_writes.push_back(op);
                    return;
                }
            }
        }
        self.schedule_op_now(rank_idx, op);
    }

    fn schedule_op_now(&mut self, rank_idx: usize, op: RdmaOp) {
        let rate = match op.direction {
            Direction::Write => self.model.write_bytes_per_ns,
            Direction::Read => self.model.read_bytes_per_ns,
        };
        let rank = &mut self.ranks[rank_idx];
        let start = rank.last_completion_ns.max(self.now_ns);
        let xfer = (op.bytes as f64 / rate).ceil() as u64;
        let completion_ns = start
            .saturating_add(self.model.per_op_latency_ns)
            .saturating_add(rank.extra_latency_ns)
            .saturating_add(xfer);
        rank.last_completion_ns = completion_ns;
        if op.direction == Direction::Write {
            rank.inflight_write_bytes = rank.inflight_write_bytes.saturating_add(op.bytes);
        }
        self.op_seq += 1;
        rank.pending
            .insert((completion_ns, self.op_seq), PendingOp { op, completion_ns });
    }

    fn pump_paced_writes(&mut self, rank_idx: usize) {
        let Some(limit) = self.model.max_inflight_write_bytes else {
            return;
        };
        loop {
            let next_bytes = match self.ranks[rank_idx].paced_writes.front() {
                Some(op) => op.bytes,
                None => break,
            };
            let cur = self.ranks[rank_idx].inflight_write_bytes;
            if cur > 0 && cur.saturating_add(next_bytes) > limit {
                break;
            }
            let op = self.ranks[rank_idx].paced_writes.pop_front().unwrap();
            self.schedule_op_now(rank_idx, op);
        }
    }

    fn submit_many(
        &mut self,
        stream: Stream,
        direction: Direction,
        copies: &[(DeviceRange, HostRange)],
    ) -> Result<()> {
        self.ensure_active()?;
        if copies.is_empty() {
            return Ok(());
        }
        let (mut per_rank, reg_splits, str_splits) = self.plan_extents(stream, direction, copies)?;
        if per_rank.iter().all(Vec::is_empty) {
            return Ok(());
        }
        self.issue_seq += 1;
        self.stream_last_seq[stream_idx(stream)] = self.issue_seq;
        self.submissions += 1;
        self.region_splits += reg_splits;
        self.stripe_splits += str_splits;

        for (rank_idx, ops) in per_rank.iter_mut().enumerate() {
            if ops.is_empty() {
                continue;
            }
            if self.ranks[rank_idx].crash_armed {
                self.ranks[rank_idx].crash_armed = false;
                let reason = format!("injected rank {rank_idx} crash during {direction:?} post");
                self.fail_and_drain_all(reason.clone());
                bail!("{reason}");
            }
            if let Some(accepted) = self.ranks[rank_idx].partial_post.take() {
                let prefix = accepted.min(ops.len());
                for &op in &ops[..prefix] {
                    self.enqueue_on_rank(rank_idx, op);
                }
                let reason = format!(
                    "injected partial post on rank {rank_idx}: posted {prefix}/{} ops",
                    ops.len()
                );
                self.fail_and_drain_all(reason.clone());
                bail!("{reason}");
            }
            if let Some(fail_idx) = self.ranks[rank_idx].mid_chain_error.take() {
                let target_idx = fail_idx.min(ops.len().saturating_sub(1));
                for (i, op) in ops.iter_mut().enumerate() {
                    if i == target_idx {
                        op.fail_with_cqe_error = true;
                    }
                    self.enqueue_on_rank(rank_idx, *op);
                }
                continue;
            }
            for &op in ops.iter() {
                self.enqueue_on_rank(rank_idx, op);
            }
        }
        Ok(())
    }

    fn poll_all_ranks(&mut self) -> Result<()> {
        if self.is_terminal() {
            return self.ensure_active();
        }
        let num_ranks = self.ranks.len();
        for rank_idx in 0..num_ranks {
            if self.ranks[rank_idx].crash_armed
                && (!self.ranks[rank_idx].pending.is_empty()
                    || !self.ranks[rank_idx].paced_writes.is_empty())
            {
                self.ranks[rank_idx].crash_armed = false;
                let reason = format!("injected rank {rank_idx} crash during CQ poll");
                self.fail_and_drain_all(reason.clone());
                bail!("{reason}");
            }
            loop {
                let due = self.ranks[rank_idx]
                    .pending
                    .first_key_value()
                    .is_some_and(|(_, p)| p.completion_ns <= self.now_ns);
                if !due {
                    break;
                }
                let (_, pending) = self.ranks[rank_idx].pending.pop_first().unwrap();
                let op = pending.op;
                if op.direction == Direction::Write {
                    self.ranks[rank_idx].inflight_write_bytes = self.ranks[rank_idx]
                        .inflight_write_bytes
                        .saturating_sub(op.bytes);
                }
                if op.fail_with_cqe_error {
                    let reason = format!(
                        "injected mid-chain CQE error on rank {rank_idx} during {:?}",
                        op.direction
                    );
                    self.fail_and_drain_all(reason.clone());
                    bail!("{reason}");
                }
                match op.direction {
                    Direction::Write => {
                        let dst = &mut self.ranks[rank_idx].arena
                            [op.remote_offset..op.remote_offset + op.bytes];
                        dst.copy_from_slice(&self.device[op.device_addr..op.device_addr + op.bytes]);
                        self.ranks[rank_idx].writes_completed += 1;
                        self.ranks[rank_idx].bytes_written += op.bytes as u64;
                    }
                    Direction::Read => {
                        let src = &self.ranks[rank_idx].arena
                            [op.remote_offset..op.remote_offset + op.bytes];
                        self.device[op.device_addr..op.device_addr + op.bytes].copy_from_slice(src);
                        self.ranks[rank_idx].reads_completed += 1;
                        self.ranks[rank_idx].bytes_read += op.bytes as u64;
                    }
                }
                self.pump_paced_writes(rank_idx);
            }
        }
        // Release completed DMA holds once all ranks are idle.
        if self
            .ranks
            .iter()
            .all(|r| r.pending.is_empty() && r.paced_writes.is_empty())
        {
            for release in self.active_holds.drain(..) {
                release();
            }
        }
        Ok(())
    }

    /// Executes the 5-step `#408` terminal drain across every Spark rank (RFC §3, B3, I2).
    fn fail_and_drain_all(&mut self, reason: String) {
        if self.is_terminal() {
            return;
        }
        self.drain_trace.push(format!("gate_closed:{reason}"));
        let mut quiescent = true;
        for (rank_idx, rank) in self.ranks.iter_mut().enumerate() {
            rank.errored = true;
            rank.paced_writes.clear();
            self.drain_trace.push(format!("drain_qp(rank={rank_idx})"));
            if rank.drop_drain_marker {
                quiescent = false;
                self.drain_trace
                    .push(format!("drain_marker_timeout(rank={rank_idx})"));
            } else {
                rank.pending.clear();
                rank.inflight_write_bytes = 0;
                self.drain_trace
                    .push(format!("drain_marker_flushed(rank={rank_idx})"));
            }
            rank.set_destroyed = true;
            self.drain_trace
                .push(format!("destroy_set(rank={rank_idx})"));
        }
        if quiescent {
            self.drain_trace.push("release_holds_quiescent".into());
            for release in self.active_holds.drain(..) {
                release();
            }
            self.terminal = StubTerminalState::TerminalQuiescent {
                reason: reason.clone(),
            };
        } else {
            self.retained_holds_after_unproven_drain += self.active_holds.len();
            self.drain_trace.push(format!(
                "retain_holds_unproven(count={})",
                self.active_holds.len()
            ));
            // Do NOT fire holds when DMA quiescence is unproven.
            for hold in self.active_holds.drain(..) {
                std::mem::forget(hold);
            }
            self.terminal = StubTerminalState::TerminalUnproven {
                reason: reason.clone(),
            };
        }
        self.drain_trace
            .push(format!("health_record_failure:{reason}"));
        self.failure_records.push(reason);
    }

    fn event_complete_now(&self, recorded: RecordedEvent) -> bool {
        self.ranks
            .iter()
            .all(|r| !r.has_pending_for(recorded.stream, recorded.up_to_seq))
    }

    fn lookup_event(&self, event: Event) -> Result<RecordedEvent> {
        let idx = event
            .0
            .checked_sub(1)
            .ok_or_else(|| anyhow!("invalid RemoteArena event 0"))? as usize;
        self.events
            .get(idx)
            .copied()
            .ok_or_else(|| anyhow!("unknown RemoteArena event {}", event.0))
    }
}

impl PinnedMemory for StubRemoteArena {
    fn allocate_chunk(&mut self, bytes: usize) -> Result<HostChunk> {
        ensure!(bytes > 0, "remote arena chunk size must be positive");
        let id = u32::try_from(self.chunks.len()).map_err(|_| anyhow!("too many chunks"))?;
        let base_flat_offset = if self.chunk_stride == 0 {
            self.chunk_stride = bytes as u64;
            0
        } else if bytes as u64 == self.chunk_stride {
            (id as u64)
                .checked_mul(self.chunk_stride)
                .ok_or_else(|| anyhow!("virtual chunk offset overflow"))?
        } else {
            self.next_flat_offset
        };
        let end_flat = base_flat_offset
            .checked_add(bytes as u64)
            .ok_or_else(|| anyhow!("virtual chunk end overflow"))?;
        let total_cluster = self.model.total_arena_bytes() as u64;
        ensure!(
            end_flat <= total_cluster,
            "remote arena exhausted: chunk [{base_flat_offset}, {end_flat}) exceeds cluster capacity {total_cluster} B"
        );
        // Verify every 2 MiB stripe in this chunk lands inside its owning rank's arena.
        let mut check = Vec::new();
        split_striped_extent(
            base_flat_offset,
            bytes,
            self.model.num_ranks,
            self.model.rank_arena_bytes as u64,
            self.model.max_msg_bytes,
            &mut check,
        )
        .map_err(|e| anyhow!("{e}"))?;
        self.next_flat_offset = self.next_flat_offset.max(end_flat);
        self.chunks.push(Some(VirtualChunk {
            base_flat_offset,
            bytes,
        }));
        Ok(HostChunk { id, bytes })
    }

    fn release_chunk(&mut self, chunk: HostChunk) -> Result<()> {
        let slot = self
            .chunks
            .get_mut(chunk.id as usize)
            .ok_or_else(|| anyhow!("unknown remote host chunk {}", chunk.id))?;
        ensure!(
            slot.take().is_some(),
            "remote host chunk {} already released",
            chunk.id
        );
        Ok(())
    }
}

impl CopyEngine for StubRemoteArena {
    fn d2h(&mut self, stream: Stream, src: DeviceRange, dst: HostRange) -> Result<()> {
        self.submit_many(stream, Direction::Write, &[(src, dst)])
    }

    fn h2d(&mut self, stream: Stream, src: HostRange, dst: DeviceRange) -> Result<()> {
        self.submit_many(stream, Direction::Read, &[(dst, src)])
    }

    fn d2h_many(&mut self, stream: Stream, copies: &[(DeviceRange, HostRange)]) -> Result<()> {
        self.submit_many(stream, Direction::Write, copies)
    }

    fn h2d_many(&mut self, stream: Stream, copies: &[(HostRange, DeviceRange)]) -> Result<()> {
        let flipped: Vec<(DeviceRange, HostRange)> = copies.iter().map(|&(h, d)| (d, h)).collect();
        self.submit_many(stream, Direction::Read, &flipped)
    }

    fn submission_count(&self) -> u64 {
        self.submissions
    }

    fn record(&mut self, stream: Stream) -> Result<Event> {
        self.ensure_active()?;
        let up_to_seq = self.stream_last_seq[stream_idx(stream)];
        self.events.push(RecordedEvent { stream, up_to_seq });
        Ok(Event(self.events.len() as u64))
    }

    fn completed(&mut self, event: Event) -> Result<bool> {
        let recorded = self.lookup_event(event)?;
        self.poll_all_ranks()?;
        Ok(self.event_complete_now(recorded))
    }

    fn wait(&mut self, event: Event, budget_ns: u64) -> Result<bool> {
        let recorded = self.lookup_event(event)?;
        let deadline = self.now_ns.saturating_add(budget_ns);
        loop {
            self.poll_all_ranks()?;
            if self.event_complete_now(recorded) {
                return Ok(true);
            }
            let next_due = self
                .ranks
                .iter()
                .filter_map(|r| r.earliest_due_for(recorded.stream, recorded.up_to_seq))
                .min();
            match next_due {
                Some(t) if t <= deadline => {
                    self.now_ns = self.now_ns.max(t);
                }
                _ => {
                    self.now_ns = self.now_ns.max(deadline);
                    self.poll_all_ranks()?;
                    return Ok(self.event_complete_now(recorded));
                }
            }
        }
    }

    fn release_barrier(&mut self, stream: Stream) -> Result<()> {
        match &self.terminal {
            StubTerminalState::TerminalQuiescent { .. } => return Ok(()),
            StubTerminalState::TerminalUnproven { reason } => {
                bail!("RemoteArena DMA quiescence unproven; storage must remain held ({reason})")
            }
            StubTerminalState::Active => {}
        }
        loop {
            if let Err(err) = self.poll_all_ranks() {
                return match &self.terminal {
                    StubTerminalState::TerminalQuiescent { .. } => Ok(()),
                    StubTerminalState::TerminalUnproven { .. } | StubTerminalState::Active => {
                        Err(err)
                    }
                };
            }
            let still_pending = self
                .ranks
                .iter()
                .any(|r| r.has_pending_for(stream, u64::MAX));
            if !still_pending {
                return Ok(());
            }
            let next_t = self
                .ranks
                .iter()
                .filter_map(|r| r.max_completion_for(stream))
                .max()
                .unwrap_or(self.now_ns);
            self.now_ns = self.now_ns.max(next_t);
        }
    }

    fn now_ns(&self) -> u64 {
        self.now_ns
    }
}

fn stream_idx(stream: Stream) -> usize {
    match stream {
        Stream::Store => 0,
        Stream::Restore => 1,
    }
}

/// Bridge driving [`HostCache<StubRemoteArena, ()>`] through [`crate::sim::Simulator`] (RFC §6 G1).
pub struct ClockedRemoteCache {
    cache: HostCache<StubRemoteArena, ()>,
}

impl ClockedRemoteCache {
    pub fn new(config: Config, engine: StubRemoteArena) -> Result<Self> {
        Self::with_order(config, engine, EvictionOrder::LeastRecent)
    }

    pub fn with_order(
        config: Config,
        engine: StubRemoteArena,
        order: EvictionOrder,
    ) -> Result<Self> {
        Ok(Self {
            cache: HostCache::with_rule(config, Layout::engine(0), engine, ReuseRule::V41, order)?,
        })
    }

    pub fn cache(&self) -> &HostCache<StubRemoteArena, ()> {
        &self.cache
    }

    pub fn cache_mut(&mut self) -> &mut HostCache<StubRemoteArena, ()> {
        &mut self.cache
    }
}

impl CacheOps for ClockedRemoteCache {
    type Payload = ();

    fn store(&mut self, snapshot: &DeviceSnapshot, (): ()) -> StoreOutcome {
        self.cache.store(snapshot, ())
    }

    fn tick(&mut self) -> TickReport {
        self.cache.engine_mut().advance(POLL_QUANTUM_NS);
        self.cache.tick()
    }

    fn before_device_evict(&mut self, ticket: Option<StoreTicket>) -> EvictDecision {
        self.cache.before_device_evict(ticket)
    }

    fn lookup(&mut self, tokens: &[u32]) -> Option<Hit> {
        self.cache.lookup(tokens)
    }

    fn restore(&mut self, key: Key, target: &RestoreTarget) -> RestoreOutcome {
        self.cache.restore(key, target)
    }

    fn device_page_freed(&mut self, id: DevicePageId) {
        self.cache.device_page_freed(id);
    }
}
