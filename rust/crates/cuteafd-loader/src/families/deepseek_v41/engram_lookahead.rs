//! The V4.1 Engram look-ahead: the shared token-table look-ahead
//! ([`crate::formats::mapped_table::lookahead`]) over layers 1 and 14. Each
//! request's rows come from a forked Engram history (nothing is committed),
//! hashed once per piece for both layers; layer 14 of a unit is read once layer
//! 1 has landed through the units in flight (the shared N-layer deadline rule).
//!
//! The look-ahead's rows can also come from the hosts that hold the engram
//! columns in RAM (the remote arm, ported from the
//! v4 line's `engram_remote.rs`): see [`EngramRemote`]. With
//! `CUTEAFD_ENGRAM_RDMA` unset nothing below the remote seam is built and no
//! other `CUTEAFD_ENGRAM_*` key is read.
use super::engram_prefetch::{RowRead, ENGRAM_ROW_BYTES};
use crate::formats::mapped_table::lookahead::{self, LookaheadTable, RowLanding, RowSource};
use crate::formats::mapped_table::row_cache::RowCache;
use crate::formats::mapped_table::{placement::Placement, GatherMode, ReadPriority, TableStats};
use crate::EngramTable;
use anyhow::{bail, Context, Result};
use cuteafd_core::{EngramColumnMap, EngramHistory};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub use lookahead::{window_units, LookaheadHandle, UnitPlan};

/// A V4.1 table read for the look-ahead: one reactor buffer per plane, never waited for.
struct EngramLanding { read: RowRead, table: Arc<EngramTable> }
impl RowLanding for EngramLanding {
    fn poll(&mut self) -> Result<bool> { self.read.poll(&self.table) }
    fn row(&self, index: usize) -> [&[u8]; 2] { self.read.row(index) }
}

/// The shared remote row source both layers' look-aheads call.
pub type SharedRemoteRows = Arc<Mutex<Box<dyn RemoteEngramRows>>>;

/// One Engram layer as a look-ahead table.
struct EngramLayer {
    table: Arc<EngramTable>,
    /// The model layer this table serves (1 or 14); the remote fetch keys on it.
    layer: u8,
    /// The coordinator's remote row source; `None` (the knob off) = local reads only.
    remote: Option<SharedRemoteRows>,
}

/// A remote read: rows the owners served are in memory; rows whose owner
/// failed (holes) are read from the local table by a local read started with it and
/// filled in when that read lands, so a dead owner costs only its own rows.
/// `poll` never blocks.
struct RemoteLanding {
    read: RemoteRowRead,
    table: Arc<EngramTable>,
    holes: Option<RowRead>,
}
impl RowLanding for RemoteLanding {
    fn poll(&mut self) -> Result<bool> {
        if let Some(local) = self.holes.as_mut() {
            if !local.poll(&self.table)? { return Ok(false); }
            let filled = (0..self.read.misses()).map(|index| local.row(index).concat()).collect();
            self.read.fill(filled).map_err(|error| anyhow::anyhow!("{error}"))?;
            self.holes = None;
        }
        Ok(true)
    }
    fn row(&self, index: usize) -> [&[u8]; 2] { self.read.row(index) }
}

impl LookaheadTable for EngramLayer {
    fn cache(&self) -> &Arc<RowCache> { self.table.cache() }
    fn start_read(&self, rows: &[u64], priority: ReadPriority) -> Result<Box<dyn RowLanding>> {
        if let Some(read) = self.table.start_read_window_remote(rows, self.layer, self.remote.as_deref())? {
            let missing = read.missing();
            let holes = if missing.is_empty() { None } else {
                let hole_rows: Vec<u64> = missing.iter().map(|&index| rows[index]).collect();
                Some(self.table.start_read_window(&hole_rows, priority, 1, GatherMode { no_wait: true })?)
            };
            return Ok(Box::new(RemoteLanding { read, table: Arc::clone(&self.table), holes }));
        }
        let read = self.table.start_read_window(rows, priority, 1, GatherMode { no_wait: true })?;
        Ok(Box::new(EngramLanding { read, table: Arc::clone(&self.table) }))
    }
    fn stats(&self) -> &TableStats { self.table.weights().stats() }
    fn rows_per_token(&self) -> usize { 24 }
    fn placement(&self) -> Placement {
        // With a remote row source the rows come
        // from the Sparks' RAM through this table's own `start_read`
        // (`start_read_window_remote`), so the table is NOT a local-only
        // remote table. Reporting `Remote` here made the look-ahead skip every
        // running prefill call's tokens (`mapped_table/lookahead.rs`
        // `start_piece`: `plan.remote && running`), handing them straight to
        // the local demand gather — the exact bypass this change fixes.
        if self.remote.is_some() { return Placement::Local; }
        let weights = self.table.weights().placement();
        let scales = self.table.scales().map_or(Placement::Local, |scales| scales.placement());
        if weights == Placement::Local && scales == Placement::Local { Placement::Local } else { Placement::Remote }
    }
}

/// A prompt's Engram rows: compressed ids (None for image rows) after a forked history.
struct EngramSource { history: EngramHistory, tokens: Vec<Option<u32>> }
impl RowSource for EngramSource {
    fn tokens(&self) -> usize { self.tokens.len() }
    fn rows(&mut self, tokens: Range<usize>) -> Result<Vec<Vec<u64>>> {
        let count = tokens.len();
        let batch = self.history.prepare(self.history.position(), &self.tokens[tokens], count.max(1))?;
        self.history.commit(&batch, count)?;
        Ok(vec![batch.prefetch_rows(0)?, batch.prefetch_rows(1)?])
    }
}

/// The planner over both Engram layers; dropping it stops the look-ahead.
pub struct EngramLookahead(lookahead::Lookahead);

impl EngramLookahead {
    pub fn new(tables: [Arc<EngramTable>; 2], decode_lanes: u8) -> Result<Self> {
        Self::with_remote(tables, decode_lanes, None)
    }

    /// [`Self::new`] with the coordinator's remote row source
    /// ([`EngramRemote::rows`]). `None` (the knob off) is exactly [`Self::new`]:
    /// every read takes the local read path.
    pub fn with_remote(tables: [Arc<EngramTable>; 2], decode_lanes: u8, remote: Option<SharedRemoteRows>) -> Result<Self> {
        if remote.is_some() {
            for table in &tables {
                anyhow::ensure!(table.row_width() == ENGRAM_ROW_BYTES,
                    "the remote engram arm serves {ENGRAM_ROW_BYTES} B FP8 rows; this table's rows are {} B",
                    table.row_width());
            }
        }
        let tables = tables.into_iter().zip(cuteafd_core::ENGRAM_LAYERS)
            .map(|(table, layer)| Arc::new(EngramLayer { table, layer: layer as u8, remote: remote.clone() })
                as Arc<dyn LookaheadTable>)
            .collect();
        Ok(Self(lookahead::Lookahead::new("engram", tables, usize::from(decode_lanes))?))
    }

    /// Read a decode round's drafted rows (per layer) into the decode share the
    /// moment the drafter emits them. Never blocks.
    pub fn decode(&self, lane: usize, rows: [Vec<u64>; 2]) { self.0.decode(lane, rows.into()) }

    /// Read ahead `tokens` (compressed ids, None for image rows) that follow
    /// `history`'s frontier. `history` is a fork: its batches are never committed.
    pub fn start(&self, history: EngramHistory, tokens: Vec<Option<u32>>, units: UnitPlan) -> LookaheadHandle {
        self.start_tagged(0, history, tokens, units)
    }
    /// [`Self::start`] with the caller's request id for the per-request summary.
    pub fn start_tagged(&self, tag: u64, history: EngramHistory, tokens: Vec<Option<u32>>, units: UnitPlan)
        -> LookaheadHandle {
        let start = history.position();
        self.0.start(tag, start, Box::new(EngramSource { history, tokens }), units)
    }
}

// ---- The remote (Spark RAM) row source -------------------------------------
//
// Tiering: **L0** the layer's `RowCache` -> **L1** the hosts that hold the
// engram columns in RAM (`EngramShard`, fetched with a kind-5 request on the
// existing expert connection) -> **L2** the local table. A host that misses its deadline
// leaves its rows as holes that are read from the local table for that batch; the tables
// are immutable, so that is always safe.
//
// Every limit below (deadline, queue wait, queue depth, frame rows, breaker
// failures and cooldown, idle poll) has NO accepted basis yet.
// So none has a compiled value: each is a
// required config key, read only when `CUTEAFD_ENGRAM_RDMA` is on, and a
// missing key refuses to start ([`EngramRdmaConfig::from_env`]).

/// The knob that selects the remote row source. Unset/`0` = local reads only.
pub const ENGRAM_RDMA_ENV: &str = "CUTEAFD_ENGRAM_RDMA";
/// Which host owns each of the 48 columns ([`EngramColumnMap::parse`]).
pub const ENGRAM_COLUMN_MAP_ENV: &str = "CUTEAFD_ENGRAM_COLUMN_MAP";
/// Wire deadline per fetch, from the moment the serving loop posts it (us).
pub const ENGRAM_FETCH_DEADLINE_ENV: &str = "CUTEAFD_ENGRAM_FETCH_DEADLINE_US";
/// How long a fetch may wait for the serving loop to post it (us).
pub const ENGRAM_QUEUE_WAIT_ENV: &str = "CUTEAFD_ENGRAM_QUEUE_WAIT_US";
/// Fetch jobs the queue holds at once.
pub const ENGRAM_FETCH_QUEUE_DEPTH_ENV: &str = "CUTEAFD_ENGRAM_FETCH_QUEUE_DEPTH";
/// Row ids per fetch job (one reply frame).
pub const ENGRAM_FRAME_ROWS_ENV: &str = "CUTEAFD_ENGRAM_FRAME_ROWS";
/// Consecutive failed batches that open the breaker.
pub const ENGRAM_BREAKER_FAILURES_ENV: &str = "CUTEAFD_ENGRAM_BREAKER_FAILURES";
/// How long an open breaker skips the remote arm before one batch probes it (ms).
pub const ENGRAM_BREAKER_COOLDOWN_ENV: &str = "CUTEAFD_ENGRAM_BREAKER_COOLDOWN_MS";
/// The serving loop's idle wake to drain the queue (us); read here, used by the daemon.
pub const ENGRAM_IDLE_POLL_ENV: &str = "CUTEAFD_ENGRAM_IDLE_POLL_US";
/// `ENGRAM_POST_INFLIGHT`: `1` lets the exchange worker post
/// ready fetches while MoE waves are in flight on the link (only on a transport
/// with the dedicated host-landing Engram session set). Optional: unset or `0`
/// is off, today's wave-boundary-only drain.
pub const ENGRAM_POST_INFLIGHT_ENV: &str = "CUTEAFD_ENGRAM_POST_INFLIGHT";

/// The first request id an Engram fetch may use.
///
/// Basis: wave request ids come from
/// `v41_backbone_router.rs::next_request_id`, one process-wide sequence from 1.
/// Replies on an expert connection are attributed by their `request_id`
/// (`verbs.rs::demux_index`), so a late fetch reply lands
/// in its own pending entry; that holds only while a fetch id can never equal a
/// wave id. Fetches take the top half of the u64 space: the wave sequence would
/// need 2^63 ids (292,471 years at 1e6 waves/s) to reach it.
pub const ENGRAM_FETCH_REQUEST_ID_BASE: u64 = 1 << 63;

/// The remote arm's configuration: built only when the knob is on, every value
/// read from config (no compiled defaults; see the section comment).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramRdmaConfig {
    pub column_map: EngramColumnMap,
    pub fetch_deadline: Duration,
    pub queue_wait: Duration,
    pub queue_depth: usize,
    pub frame_rows: usize,
    pub breaker_failures: u32,
    pub breaker_cooldown: Duration,
    pub idle_poll: Duration,
    /// Post fetches alongside in-flight MoE waves
    /// ([`ENGRAM_POST_INFLIGHT_ENV`]; off unless set to `1`).
    pub post_inflight: bool,
}

impl EngramRdmaConfig {
    /// `Ok(None)` when `CUTEAFD_ENGRAM_RDMA` is unset or off — and then no other
    /// key is read. With the knob on, every key is required: a missing or
    /// malformed one is an error naming the key (refuse to start).
    pub fn from_env() -> Result<Option<Self>> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// [`Self::from_env`] over any key lookup (tests inject one).
    pub fn from_lookup(mut get: impl FnMut(&str) -> Option<String>) -> Result<Option<Self>> {
        match get(ENGRAM_RDMA_ENV).as_deref().map(str::trim) {
            None | Some("" | "0" | "false" | "off" | "no") => return Ok(None),
            Some("1" | "true" | "on" | "yes") => {}
            Some(other) => bail!("{ENGRAM_RDMA_ENV}={other} is neither on (1) nor off (0)"),
        }
        let mut required = |key: &str| -> Result<String> {
            get(key).filter(|value| !value.trim().is_empty())
                .with_context(|| format!("{ENGRAM_RDMA_ENV}=1 requires {key} (no compiled default: the value has no basis yet)"))
        };
        let mut positive = |key: &str| -> Result<u64> {
            let value = required(key)?;
            let number = value.trim().parse::<u64>()
                .with_context(|| format!("{key}={value} is not a non-negative integer"))?;
            anyhow::ensure!(number > 0, "{key}=0 would never fetch");
            Ok(number)
        };
        let fetch_deadline = Duration::from_micros(positive(ENGRAM_FETCH_DEADLINE_ENV)?);
        let queue_wait = Duration::from_micros(positive(ENGRAM_QUEUE_WAIT_ENV)?);
        let queue_depth = usize::try_from(positive(ENGRAM_FETCH_QUEUE_DEPTH_ENV)?)?;
        let frame_rows = usize::try_from(positive(ENGRAM_FRAME_ROWS_ENV)?)?;
        let breaker_failures = u32::try_from(positive(ENGRAM_BREAKER_FAILURES_ENV)?)
            .with_context(|| format!("{ENGRAM_BREAKER_FAILURES_ENV} does not fit u32"))?;
        let breaker_cooldown = Duration::from_millis(positive(ENGRAM_BREAKER_COOLDOWN_ENV)?);
        let idle_poll = Duration::from_micros(positive(ENGRAM_IDLE_POLL_ENV)?);
        let map = required(ENGRAM_COLUMN_MAP_ENV)?;
        let column_map = EngramColumnMap::parse(&map).with_context(|| format!("{ENGRAM_COLUMN_MAP_ENV}={map}"))?;
        // The one optional key (off = today's behaviour).
        let post_inflight = match get(ENGRAM_POST_INFLIGHT_ENV).as_deref().map(str::trim) {
            None | Some("") | Some("0") => false,
            Some("1") => true,
            Some(other) => bail!("{ENGRAM_POST_INFLIGHT_ENV}={other} is neither on (1) nor off (0)"),
        };
        Ok(Some(Self { column_map, fetch_deadline, queue_wait, queue_depth, frame_rows, breaker_failures,
            breaker_cooldown, idle_poll, post_inflight }))
    }
}

impl EngramRdmaConfig {
    /// Fetch jobs ONE batch of `tokens` tokens enqueues for one Engram layer:
    /// every token reads one row per column of the layer, so an owner holding
    /// `c` of the layer's columns is asked for `tokens x c` rows, split into
    /// frames of `frame_rows`. The worst layer is returned.
    pub fn jobs_per_batch(&self, tokens: usize) -> usize {
        // Column `layer x ENGRAM_HEADS + head` (`cuteafd_core::engram_column_for_row`).
        (0..cuteafd_core::ENGRAM_LAYERS.len()).map(|layer| (0..self.column_map.hosts()).map(|host| {
            let owned = self.column_map.columns_of(host).into_iter()
                .filter(|column| column / cuteafd_core::ENGRAM_HEADS == layer).count();
            (tokens * owned).div_ceil(self.frame_rows)
        }).sum::<usize>()).max().unwrap_or(0)
    }

    /// The fetch queue must hold one whole batch of the
    /// largest gather the pipeline stages (`tokens` = the staging shape's
    /// rows: one prefill unit). A batch enqueues every (owner, frame) job
    /// before it waits for any, and batches are serialised by the shared row
    /// source's lock, so the queue's high-water mark is exactly one batch.
    /// A queue shallower than that refuses the batch's tail as `QueueFull`
    /// on EVERY prefill gather, which fails those owners and opens their
    /// breakers for every later batch (an early production run: depth 12
    /// against 72 jobs for a 2,752-token unit at 992-row frames on six
    /// hosts). Refused at start, naming the arithmetic.
    pub fn ensure_queue_holds_batch(&self, tokens: usize) -> Result<()> {
        let jobs = self.jobs_per_batch(tokens);
        anyhow::ensure!(jobs <= self.queue_depth,
            "{ENGRAM_FETCH_QUEUE_DEPTH_ENV}={} cannot hold one Engram batch: a gather of {tokens} tokens enqueues \
            {jobs} fetch jobs ({} hosts, {ENGRAM_FRAME_ROWS_ENV}={} rows per frame, one row per token and owned \
            column); set {ENGRAM_FETCH_QUEUE_DEPTH_ENV} to at least {jobs}",
            self.queue_depth, self.column_map.hosts(), self.frame_rows);
        Ok(())
    }
}

/// Engram layer index (0/1) of model layer `layer` (1/14).
fn engram_layer_index(layer: u8) -> Option<usize> {
    cuteafd_core::ENGRAM_LAYERS.iter().position(|&candidate| candidate == u32::from(layer))
}

/// A fetch missed its deadline on the wire. The transport returns this (inside
/// its `anyhow::Error`) so the drain can count it as `failed_deadline`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramDeadlineMissed;
impl std::fmt::Display for EngramDeadlineMissed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "engram fetch missed its deadline") }
}
impl std::error::Error for EngramDeadlineMissed {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngramRemoteError {
    /// The fetch was posted but its reply missed the wire deadline.
    Deadline,
    /// The serving loop did not post the fetch within the queue wait.
    QueueWait,
    /// The bounded fetch queue was full.
    QueueFull,
    /// The remote arm refused without a wire attempt (closed queue, open
    /// breaker, poisoned lock, a reply that never came).
    Degraded,
    /// The owner answered with an error status or a malformed reply.
    Protocol(String),
    /// The owner answered with the wrong number of rows.
    RowCount { expected: usize, got: usize },
    /// The local-read fallback itself failed.
    LocalRead(String),
}

impl EngramRemoteError {
    /// Classify a transport fetch error: a wire deadline miss
    /// ([`EngramDeadlineMissed`]) is [`Self::Deadline`]; an
    /// `EngramRemoteError` passes through; anything else is a protocol error.
    pub fn from_fetch_error(error: &anyhow::Error) -> Self {
        if error.downcast_ref::<EngramDeadlineMissed>().is_some() {
            return Self::Deadline;
        }
        if let Some(remote) = error.downcast_ref::<EngramRemoteError>() {
            return remote.clone();
        }
        Self::Protocol(format!("{error:#}"))
    }

    /// Whether this error is evidence the owning host is DEAD, as opposed to a
    /// timing event. A deadline miss means the owner answered late; a queue-wait
    /// miss is the local serving loop's scheduling; a full queue is local
    /// backpressure. None of them says the owner is gone, so none may open the
    /// breaker (a slow owner is not a dead one). A
    /// disconnected reply, a protocol error or a wrong row count is evidence.
    pub fn is_owner_dead_evidence(&self) -> bool {
        match self {
            Self::Deadline | Self::QueueWait | Self::QueueFull => false,
            Self::Degraded | Self::Protocol(_) | Self::RowCount { .. } => true,
            // The local-read fallback failing is not a fetch outcome and never
            // reaches the breaker (`record_failed`'s doc says so).
            Self::LocalRead(_) => false,
        }
    }
}

impl std::fmt::Display for EngramRemoteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Deadline => write!(f, "engram fetch missed its deadline"),
            Self::QueueWait => write!(f, "engram fetch was not posted within the queue wait"),
            Self::QueueFull => write!(f, "engram fetch queue is full"),
            Self::Degraded => write!(f, "engram remote arm is degraded"),
            Self::Protocol(why) => write!(f, "engram fetch protocol error: {why}"),
            Self::RowCount { expected, got } => write!(f, "engram owner returned {got} rows, expected {expected}"),
            Self::LocalRead(why) => write!(f, "engram local read fallback failed: {why}"),
        }
    }
}
impl std::error::Error for EngramRemoteError {}

/// The Engram tier counters the daemon publishes under `engram` in `/v1/stats`.
/// Every fetch job has exactly one outcome:
/// `submitted == served + failed` and `failed == sum(failed_*)` by construction
/// (each bucket recorder bumps `failed`; there is no bare `record_failed`).
#[derive(Debug, Default)]
pub struct EngramCounters {
    submitted: AtomicU64,
    served: AtomicU64,
    failed: AtomicU64,
    failed_deadline: AtomicU64,
    failed_queue_wait: AtomicU64,
    failed_queue_full: AtomicU64,
    failed_degraded: AtomicU64,
    failed_protocol: AtomicU64,
    l1_hits: AtomicU64,
    l2_hits: AtomicU64,
    remote_fetch_ns: AtomicU64,
    queue_depth: AtomicU64,
    breaker_opens: AtomicU64,
}

/// A point-in-time copy of [`EngramCounters`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct EngramCountersSnapshot {
    /// Fetch jobs submitted (one per owner and frame of a batch).
    pub submitted: u64,
    pub served: u64,
    pub failed: u64,
    pub failed_deadline: u64,
    pub failed_queue_wait: u64,
    pub failed_queue_full: u64,
    pub failed_degraded: u64,
    pub failed_protocol: u64,
    /// Rows served from the hosts' RAM (L1).
    pub l1_hits: u64,
    /// Rows the remote arm handed to the local table (L2): holes and whole fallbacks.
    pub l2_hits: u64,
    /// Wall time of remote batches (enqueue to last reply).
    pub remote_fetch_ns: u64,
    /// Jobs waiting in the queue (a gauge).
    pub queue_depth: u64,
    pub breaker_opens: u64,
}

impl EngramCounters {
    pub fn new() -> Arc<Self> { Arc::new(Self::default()) }
    fn record_submitted(&self) { self.submitted.fetch_add(1, Ordering::Relaxed); }
    fn record_served(&self) { self.served.fetch_add(1, Ordering::Relaxed); }
    /// Exactly one bucket per failed job. A local-read failure is not a fetch
    /// failure (it is the fallback failing) and is never passed here.
    fn record_failed(&self, error: &EngramRemoteError) {
        let bucket = match error {
            EngramRemoteError::Deadline => &self.failed_deadline,
            EngramRemoteError::QueueWait => &self.failed_queue_wait,
            EngramRemoteError::QueueFull => &self.failed_queue_full,
            EngramRemoteError::Degraded | EngramRemoteError::LocalRead(_) => &self.failed_degraded,
            EngramRemoteError::Protocol(_) | EngramRemoteError::RowCount { .. } => &self.failed_protocol,
        };
        bucket.fetch_add(1, Ordering::Relaxed);
        self.failed.fetch_add(1, Ordering::Relaxed);
    }
    pub fn record_l1(&self, rows: usize, elapsed: Duration) {
        self.l1_hits.fetch_add(rows as u64, Ordering::Relaxed);
        self.remote_fetch_ns.fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
    }
    pub fn record_l2(&self, rows: usize) { self.l2_hits.fetch_add(rows as u64, Ordering::Relaxed); }
    fn record_queue_depth(&self, depth: usize) { self.queue_depth.store(depth as u64, Ordering::Relaxed); }
    fn record_breaker_open(&self) { self.breaker_opens.fetch_add(1, Ordering::Relaxed); }

    pub fn snapshot(&self) -> EngramCountersSnapshot {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        EngramCountersSnapshot {
            submitted: load(&self.submitted), served: load(&self.served), failed: load(&self.failed),
            failed_deadline: load(&self.failed_deadline), failed_queue_wait: load(&self.failed_queue_wait),
            failed_queue_full: load(&self.failed_queue_full), failed_degraded: load(&self.failed_degraded),
            failed_protocol: load(&self.failed_protocol), l1_hits: load(&self.l1_hits), l2_hits: load(&self.l2_hits),
            remote_fetch_ns: load(&self.remote_fetch_ns), queue_depth: load(&self.queue_depth),
            breaker_opens: load(&self.breaker_opens),
        }
    }
}

/// The process-wide counters the daemon publishes (one per process).
pub fn counters() -> &'static Arc<EngramCounters> {
    static COUNTERS: std::sync::OnceLock<Arc<EngramCounters>> = std::sync::OnceLock::new();
    COUNTERS.get_or_init(EngramCounters::new)
}
/// The snapshot `/v1/stats` publishes under `engram`.
pub fn counters_snapshot() -> EngramCountersSnapshot { counters().snapshot() }

/// A completed (or partial) remote read: one row per requested id, weight
/// bytes then scale bytes as the local `RowRead` lands them. A row is a hole
/// (`None`) when its owner failed; the look-ahead reads the holes from the local table
/// and [`fill`](Self::fill)s them.
pub struct RemoteRowRead {
    rows: Vec<Option<Vec<u8>>>,
    /// Weight and scale bytes of one row (the table's planes).
    widths: [usize; 2],
}

impl RemoteRowRead {
    pub fn new(rows: Vec<Vec<u8>>, widths: [usize; 2]) -> Result<Self, EngramRemoteError> {
        Self::with_holes(rows.into_iter().map(Some).collect(), widths)
    }
    /// A read with per-owner holes. Every present row must be `widths[0] + widths[1]` bytes.
    pub fn with_holes(rows: Vec<Option<Vec<u8>>>, widths: [usize; 2]) -> Result<Self, EngramRemoteError> {
        let width = widths[0] + widths[1];
        if let Some(bad) = rows.iter().flatten().find(|row| row.len() != width) {
            return Err(EngramRemoteError::Protocol(format!("engram row is {} B, expected {width}", bad.len())));
        }
        Ok(Self { rows, widths })
    }
    pub fn poll(&mut self) -> bool { self.missing().is_empty() }
    /// Rows still to be read from the local table.
    pub fn misses(&self) -> usize { self.rows.iter().filter(|row| row.is_none()).count() }
    pub fn len(&self) -> usize { self.rows.len() }
    pub fn is_empty(&self) -> bool { self.rows.is_empty() }
    /// The positions whose row is still a hole, in caller order.
    pub fn missing(&self) -> Vec<usize> {
        self.rows.iter().enumerate().filter(|(_, row)| row.is_none()).map(|(index, _)| index).collect()
    }
    /// Fill the holes from a local read of exactly [`Self::missing`]'s rows.
    pub fn fill(&mut self, rows: Vec<Vec<u8>>) -> Result<(), EngramRemoteError> {
        let holes = self.missing();
        if rows.len() != holes.len() {
            return Err(EngramRemoteError::RowCount { expected: holes.len(), got: rows.len() });
        }
        let width = self.widths[0] + self.widths[1];
        if let Some(bad) = rows.iter().find(|row| row.len() != width) {
            return Err(EngramRemoteError::Protocol(format!("filled engram row is {} B, expected {width}", bad.len())));
        }
        for (position, row) in holes.into_iter().zip(rows) {
            self.rows[position] = Some(row);
        }
        Ok(())
    }
    /// Row `index` as `[weight, scale]`, matching `RowRead::row`. A hole is empty.
    pub fn row(&self, index: usize) -> [&[u8]; 2] {
        match self.rows[index].as_deref() {
            Some(row) => { let (weight, scale) = row.split_at(self.widths[0]); [weight, scale] }
            None => [&[], &[]],
        }
    }
}

/// The coordinator's remote row seam: returns one 264 B row per id of `layer`
/// (model layer 1 or 14).
pub trait RemoteEngramRows: Send {
    fn fetch_rows(&mut self, ids: &[u32], layer: u8) -> Result<Vec<Vec<u8>>, EngramRemoteError>;

    /// [`Self::fetch_rows`] with per-owner holes: one `Option` row
    /// per id, `None` where that id's owner failed. The default is the
    /// all-or-nothing read.
    fn fetch_rows_partial(&mut self, ids: &[u32], layer: u8) -> Result<Vec<Option<Vec<u8>>>, EngramRemoteError> {
        Ok(self.fetch_rows(ids, layer)?.into_iter().map(Some).collect())
    }

    /// The counters this source reports into (the remote arm records its L2
    /// rows there); `None` = the process-wide [`counters`].
    fn counters(&self) -> Option<&Arc<EngramCounters>> { None }
}

/// A remote shard answering one layer's `ids` synchronously (the per-rank seam).
pub trait EngramRowSource {
    fn fetch_rows(&self, ids: &[u32], layer: u8, deadline: Duration) -> Result<Vec<Vec<u8>>, EngramRemoteError>;
}

/// Per-instance tier counters of a [`RemoteEngramSource`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct EngramTierCounters {
    pub l1_hits: u64,
    pub l2_hits: u64,
    pub remote_fetch_ns: u64,
    /// Batches that fell back because a shard failed.
    pub degraded_batches: u64,
}

/// Which owners are currently degraded (one flag per host of the column map).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DegradedShards { degraded: Vec<bool> }

impl DegradedShards {
    pub fn new(hosts: usize) -> Self { Self { degraded: vec![false; hosts] } }
    /// An unknown owner counts as degraded.
    pub fn is_degraded(&self, shard: usize) -> bool { self.degraded.get(shard).copied().unwrap_or(true) }
    pub fn mark_degraded(&mut self, shard: usize) { if let Some(slot) = self.degraded.get_mut(shard) { *slot = true; } }
    pub fn mark_healthy(&mut self, shard: usize) { if let Some(slot) = self.degraded.get_mut(shard) { *slot = false; } }
    pub fn degraded_count(&self) -> usize { self.degraded.iter().filter(|d| **d).count() }
    pub fn all_healthy(&self) -> bool { self.degraded_count() == 0 }
}

/// A synchronous L1 source with a per-batch local-read fallback and degraded-owner
/// accounting. The deadline is the caller's (config, never a compiled value).
pub struct RemoteEngramSource<S, F> {
    source: S,
    local: F,
    deadline: Duration,
    shards: DegradedShards,
    counters: EngramTierCounters,
}

impl<S, F> RemoteEngramSource<S, F>
where
    S: EngramRowSource,
    F: Fn(&[u32], u8) -> Result<Vec<Vec<u8>>, String>,
{
    pub fn new(source: S, local: F, hosts: usize, deadline: Duration) -> Self {
        Self { source, local, deadline, shards: DegradedShards::new(hosts), counters: EngramTierCounters::default() }
    }
    pub fn counters(&self) -> EngramTierCounters { self.counters }
    pub fn shards(&self) -> &DegradedShards { &self.shards }
    pub fn deadline(&self) -> Duration { self.deadline }

    /// Fetch `ids` from `shard`. A degraded shard, a failure or a short reply
    /// falls back to the local table **for this batch only**.
    pub fn fetch(&mut self, shard: usize, ids: &[u32], layer: u8) -> Result<Vec<Vec<u8>>, EngramRemoteError> {
        if ids.is_empty() { return Ok(Vec::new()); }
        if self.shards.is_degraded(shard) { return self.local_fallback(ids, layer); }
        let started = Instant::now();
        let result = self.source.fetch_rows(ids, layer, self.deadline);
        self.counters.remote_fetch_ns += started.elapsed().as_nanos() as u64;
        match result {
            Ok(rows) if rows.len() == ids.len() => {
                self.shards.mark_healthy(shard);
                self.counters.l1_hits += rows.len() as u64;
                Ok(rows)
            }
            _ => {
                self.shards.mark_degraded(shard);
                self.counters.degraded_batches += 1;
                self.local_fallback(ids, layer)
            }
        }
    }

    /// Fetch one batch from every shard, falling back per shard.
    pub fn fetch_batch(&mut self, ids_per_shard: &[Vec<u32>], layer: u8) -> Result<Vec<Vec<Vec<u8>>>, EngramRemoteError> {
        ids_per_shard.iter().enumerate().map(|(shard, ids)| self.fetch(shard, ids, layer)).collect()
    }

    fn local_fallback(&mut self, ids: &[u32], layer: u8) -> Result<Vec<Vec<u8>>, EngramRemoteError> {
        let rows = (self.local)(ids, layer).map_err(EngramRemoteError::LocalRead)?;
        self.counters.l2_hits += rows.len() as u64;
        Ok(rows)
    }
}

/// One shard behind the [`RemoteEngramRows`] seam.
pub struct SingleShardRows<S, F> { inner: RemoteEngramSource<S, F>, shard: usize }

impl<S, F> SingleShardRows<S, F>
where
    S: EngramRowSource + Send,
    F: Fn(&[u32], u8) -> Result<Vec<Vec<u8>>, String> + Send,
{
    pub fn new(inner: RemoteEngramSource<S, F>, shard: usize) -> Self { Self { inner, shard } }
    pub fn counters(&self) -> EngramTierCounters { self.inner.counters() }
}

impl<S, F> RemoteEngramRows for SingleShardRows<S, F>
where
    S: EngramRowSource + Send,
    F: Fn(&[u32], u8) -> Result<Vec<Vec<u8>>, String> + Send,
{
    fn fetch_rows(&mut self, ids: &[u32], layer: u8) -> Result<Vec<Vec<u8>>, EngramRemoteError> {
        self.inner.fetch(self.shard, ids, layer)
    }
}

/// One queued fetch: the ids one owner holds (at most one frame), one layer.
/// The serving loop marks it posted when the wire send starts and completes it
/// with the rows (or the error).
pub struct EngramFetchJob {
    pub request_id: u64,
    /// Model layer (1 or 14).
    pub layer: u8,
    /// Host index in the column map.
    pub owner: usize,
    pub ids: Vec<u32>,
    /// When the submitter enqueued the job (the queue wait runs from its
    /// batch's start, at most this instant).
    pub queued: Instant,
    reply: SyncSender<Result<Vec<Vec<u8>>, EngramRemoteError>>,
    posted: SyncSender<Instant>,
    abandoned: Arc<AtomicBool>,
}

impl EngramFetchJob {
    /// The submitter stopped waiting (queue wait or deadline passed): the
    /// serving loop skips the job instead of spending wire time on it.
    pub fn is_abandoned(&self) -> bool { self.abandoned.load(Ordering::Acquire) }
    /// The wire send starts now: the deadline runs from here, not from enqueue
    /// (the wire budget is never spent waiting for a wave boundary).
    pub fn mark_posted(&self) { let _ = self.posted.try_send(Instant::now()); }
    /// Hand the rows (or the error) back to the submitter. Never blocks.
    pub fn complete(self, result: Result<Vec<Vec<u8>>, EngramRemoteError>) { let _ = self.reply.try_send(result); }
}

/// A submitted job's receiving half.
struct PendingFetch {
    ids: usize,
    reply: Receiver<Result<Vec<Vec<u8>>, EngramRemoteError>>,
    posted: Receiver<Instant>,
    abandoned: Arc<AtomicBool>,
}

/// The bounded hand-off between the look-ahead thread and the serving loop that
/// owns the expert connections. The look-ahead
/// enqueues one job per owner and frame and waits — first up to the queue wait
/// for the serving loop to post it, then up to the wire deadline for the reply;
/// the serving loop drains jobs at its wave boundary ([`Self::drain_ready`]). A
/// full queue, a queue-wait or deadline miss is an error the caller turns into a
/// local read. The serving loop is never blocked by the look-ahead.
pub struct EngramFetchQueue {
    jobs: Mutex<std::collections::VecDeque<EngramFetchJob>>,
    capacity: usize,
    closed: AtomicBool,
    next_request_id: AtomicU64,
    deadline: Duration,
    queue_wait: Duration,
    counters: Arc<EngramCounters>,
}

impl EngramFetchQueue {
    /// The queue for the knob-on path (`config` exists only then).
    pub fn new(config: &EngramRdmaConfig, counters: Arc<EngramCounters>) -> Arc<Self> {
        Arc::new(Self {
            jobs: Mutex::new(std::collections::VecDeque::new()),
            capacity: config.queue_depth,
            closed: AtomicBool::new(false),
            next_request_id: AtomicU64::new(ENGRAM_FETCH_REQUEST_ID_BASE),
            deadline: config.fetch_deadline,
            queue_wait: config.queue_wait,
            counters,
        })
    }

    pub fn deadline(&self) -> Duration { self.deadline }
    pub fn queue_wait(&self) -> Duration { self.queue_wait }
    pub fn capacity(&self) -> usize { self.capacity }
    pub fn counters(&self) -> &Arc<EngramCounters> { &self.counters }
    pub fn len(&self) -> usize { self.jobs.lock().map(|jobs| jobs.len()).unwrap_or(0) }
    pub fn is_empty(&self) -> bool { self.len() == 0 }

    /// Stop accepting fetches (the link is going away): queued jobs are dropped
    /// (their submitters see `Degraded`) and every later submit falls back.
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        if let Ok(mut jobs) = self.jobs.lock() { jobs.clear(); self.counters.record_queue_depth(0); }
    }
    pub fn is_closed(&self) -> bool { self.closed.load(Ordering::Acquire) }

    /// The serving loop's side: the oldest live job whose owner `ready` accepts.
    /// Abandoned jobs are discarded on the way. Never blocks.
    pub fn try_pop_ready(&self, mut ready: impl FnMut(usize) -> bool) -> Option<EngramFetchJob> {
        let mut jobs = self.jobs.lock().ok()?;
        jobs.retain(|job| !job.is_abandoned());
        // The gauge is the LIVE depth: the retain above may have dropped jobs
        // whose submitter gave up, and that must be published even when no job
        // is ready to post.
        self.counters.record_queue_depth(jobs.len());
        let index = jobs.iter().position(|job| ready(job.owner))?;
        let job = jobs.remove(index);
        self.counters.record_queue_depth(jobs.len());
        job
    }
    pub fn try_pop(&self) -> Option<EngramFetchJob> { self.try_pop_ready(|_| true) }

    /// Drain every job whose owner `ready` accepts: post it, run `fetch` (the
    /// transport's kind-5 round trip on the connection the caller owns) and
    /// complete it. Returns the jobs completed.
    pub fn drain_ready(&self, mut ready: impl FnMut(usize) -> bool,
        mut fetch: impl FnMut(&EngramFetchJob) -> Result<Vec<Vec<u8>>>) -> usize {
        let mut drained = 0;
        while let Some(job) = self.try_pop_ready(&mut ready) {
            job.mark_posted();
            // A wire deadline miss is `Deadline` (failed_deadline), never `Protocol`.
            let result = fetch(&job).map_err(|error| EngramRemoteError::from_fetch_error(&error));
            job.complete(result);
            drained += 1;
        }
        drained
    }

    /// Drain every job whose owner `ready` accepts, POSTING them all before
    /// reaping any: `fetch_batch` receives the whole batch and returns one
    /// result per job, in order. This is the shape the doc comment on
    /// [`QueueEngramRows`] promises — "owners are fetched in parallel, so a
    /// batch costs the slowest owner, not the sum" — and the shape
    /// [`Self::drain_ready`] does NOT deliver, because it fetches one job at a
    /// time (that serial drain was the 3.2x decode cost).
    /// Returns the jobs completed.
    pub fn drain_ready_batched(&self, mut ready: impl FnMut(usize) -> bool,
        mut fetch_batch: impl FnMut(&[EngramFetchJob]) -> Vec<Result<Vec<Vec<u8>>>>) -> usize {
        let mut jobs: Vec<EngramFetchJob> = Vec::new();
        while let Some(job) = self.try_pop_ready(&mut ready) {
            job.mark_posted();
            jobs.push(job);
        }
        if jobs.is_empty() { return 0; }
        let count = jobs.len();
        let mut results = fetch_batch(&jobs);
        results.resize_with(count, || Err(anyhow::anyhow!("engram batch returned no result for a job")));
        for (job, result) in jobs.into_iter().zip(results) {
            job.complete(result.map_err(|error| EngramRemoteError::from_fetch_error(&error)));
        }
        count
    }

    /// Queue `ids` (one owner, at most one frame) of `layer`. Counts the
    /// submission; a refusal is counted and returned.
    fn enqueue(&self, ids: &[u32], layer: u8, owner: usize) -> Result<PendingFetch, EngramRemoteError> {
        self.counters.record_submitted();
        let refuse = |error: EngramRemoteError| { self.counters.record_failed(&error); Err(error) };
        if self.is_closed() { return refuse(EngramRemoteError::Degraded); }
        let (reply, reply_rx) = sync_channel(1);
        let (posted, posted_rx) = sync_channel(1);
        let abandoned = Arc::new(AtomicBool::new(false));
        let Ok(mut jobs) = self.jobs.lock() else { return refuse(EngramRemoteError::Degraded) };
        jobs.retain(|job| !job.is_abandoned());
        if jobs.len() >= self.capacity { return refuse(EngramRemoteError::QueueFull); }
        let request_id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        jobs.push_back(EngramFetchJob { request_id, layer, owner, ids: ids.to_vec(), queued: Instant::now(), reply, posted,
            abandoned: Arc::clone(&abandoned) });
        self.counters.record_queue_depth(jobs.len());
        Ok(PendingFetch { ids: ids.len(), reply: reply_rx, posted: posted_rx, abandoned })
    }

    /// Wait for one job: posted within the queue wait from `batch_start`, then
    /// the reply within the deadline from the post. Records the job's one outcome.
    fn wait(&self, pending: PendingFetch, batch_start: Instant) -> Result<Vec<Vec<u8>>, EngramRemoteError> {
        let outcome = (|| {
            let posted_at = match pending.posted.recv_timeout(
                (batch_start + self.queue_wait).saturating_duration_since(Instant::now())) {
                Ok(at) => at,
                Err(RecvTimeoutError::Timeout) => return Err(EngramRemoteError::QueueWait),
                Err(RecvTimeoutError::Disconnected) => return Err(EngramRemoteError::Degraded),
            };
            let rows = match pending.reply.recv_timeout(
                (posted_at + self.deadline).saturating_duration_since(Instant::now())) {
                Ok(result) => result?,
                Err(RecvTimeoutError::Timeout) => return Err(EngramRemoteError::Deadline),
                Err(RecvTimeoutError::Disconnected) => return Err(EngramRemoteError::Degraded),
            };
            if rows.len() != pending.ids {
                return Err(EngramRemoteError::RowCount { expected: pending.ids, got: rows.len() });
            }
            if let Some(bad) = rows.iter().find(|row| row.len() != ENGRAM_ROW_BYTES) {
                return Err(EngramRemoteError::Protocol(format!("engram row is {} B, expected {ENGRAM_ROW_BYTES}", bad.len())));
            }
            Ok(rows)
        })();
        match &outcome {
            Ok(_) => self.counters.record_served(),
            Err(error) => {
                pending.abandoned.store(true, Ordering::Release);
                self.counters.record_failed(error);
            }
        }
        outcome
    }
}

/// What one owner's batch outcome means for its breaker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OwnerOutcome {
    /// Every row the owner was asked for arrived.
    Served,
    /// Rows are missing, but only because of a timing event: a wire deadline
    /// miss (the owner answered late) or a queue-wait miss (the local serving
    /// loop posted late). Not evidence the owner is dead.
    TimingMiss,
    /// Rows are missing because the owner's session failed: a disconnected
    /// reply, a protocol error or a wrong row count. Evidence the owner is dead.
    Dead,
}

/// The coordinator's [`RemoteEngramRows`] over the serving-loop queue: split a
/// layer's ids by owning host ([`EngramColumnMap`]) and by frame, submit every
/// job, then join the replies in the caller's id order — owners are fetched in
/// parallel, so a batch costs the slowest owner, not the sum.
pub struct QueueEngramRows {
    queue: Arc<EngramFetchQueue>,
    map: EngramColumnMap,
    frame_rows: usize,
    breaker_failures: u32,
    breaker_cooldown: Duration,
    /// One breaker per owning host, not one for
    /// the fleet. A single slow or dead Spark used to open the breaker for all
    /// six, sending every owner's rows to the local table (a transient error
    /// must not become sticky state, and one peer's fault is not the fleet's).
    consecutive_failures: Vec<AtomicU32>,
    open_until: Mutex<Vec<Option<Instant>>>,
}

impl QueueEngramRows {
    pub fn new(queue: Arc<EngramFetchQueue>, config: &EngramRdmaConfig) -> Self {
        let hosts = config.column_map.hosts();
        Self { queue, map: config.column_map.clone(), frame_rows: config.frame_rows,
            breaker_failures: config.breaker_failures, breaker_cooldown: config.breaker_cooldown,
            consecutive_failures: (0..hosts).map(|_| AtomicU32::new(0)).collect(),
            open_until: Mutex::new(vec![None; hosts]) }
    }
    pub fn queue(&self) -> &Arc<EngramFetchQueue> { &self.queue }

    /// Whether `owner`'s breaker is open right now (that owner's rows are
    /// skipped without waiting). A batch after the cooldown probes it again.
    pub fn breaker_open(&self, owner: usize) -> bool {
        self.open_until.lock().ok()
            .and_then(|until| until.get(owner).copied().flatten())
            .is_some_and(|until| Instant::now() < until)
    }

    /// Whether every owner's breaker is open (nothing can be fetched).
    pub fn all_breakers_open(&self) -> bool {
        (0..self.map.hosts()).all(|owner| self.breaker_open(owner))
    }

    /// One outcome for `owner`'s breaker. `Served` closes it; `Dead` counts
    /// toward the configured limit and opens it for the configured cooldown;
    /// `TimingMiss` is neutral — it neither advances nor resets the run, because
    /// a late reply is not evidence either way.
    fn record_outcome(&self, owner: usize, outcome: OwnerOutcome) {
        let Some(failures) = self.consecutive_failures.get(owner) else { return };
        match outcome {
            OwnerOutcome::Served => {
                failures.store(0, Ordering::Relaxed);
                if let Ok(mut until) = self.open_until.lock() {
                    if let Some(slot) = until.get_mut(owner) { *slot = None; }
                }
            }
            OwnerOutcome::TimingMiss => {}
            OwnerOutcome::Dead => {
                let count = failures.fetch_add(1, Ordering::Relaxed) + 1;
                if count >= self.breaker_failures {
                    if let Ok(mut until) = self.open_until.lock() {
                        if let Some(slot) = until.get_mut(owner) {
                            *slot = Instant::now().checked_add(self.breaker_cooldown);
                            self.queue.counters.record_breaker_open();
                        }
                    }
                }
            }
        }
    }

    /// The owner of every id, in caller order.
    fn owners(&self, ids: &[u32], layer: u8) -> Result<Vec<usize>, EngramRemoteError> {
        let index = engram_layer_index(layer)
            .ok_or_else(|| EngramRemoteError::Protocol(format!("layer {layer} has no engram table")))?;
        ids.iter().map(|&id| self.map.owner_of_row(index, u64::from(id))
            .ok_or_else(|| EngramRemoteError::Protocol(format!("row id {id} is outside engram layer {layer}"))))
            .collect()
    }
}

impl RemoteEngramRows for QueueEngramRows {
    /// All-or-nothing: any hole fails the batch.
    fn fetch_rows(&mut self, ids: &[u32], layer: u8) -> Result<Vec<Vec<u8>>, EngramRemoteError> {
        self.fetch_rows_partial(ids, layer)?.into_iter()
            .map(|row| row.ok_or(EngramRemoteError::Degraded)).collect()
    }

    /// Per-owner partial landing: an owner that fails leaves its
    /// rows as holes instead of discarding the rows the others served.
    ///
    /// The breaker is PER OWNER. One dead Spark
    /// opens only its own breaker; the other owners keep being fetched. Before
    /// this, one dead owner opened a fleet-wide breaker and sent every owner's
    /// rows to the local table.
    fn fetch_rows_partial(&mut self, ids: &[u32], layer: u8) -> Result<Vec<Option<Vec<u8>>>, EngramRemoteError> {
        if ids.is_empty() { return Ok(Vec::new()); }
        if self.all_breakers_open() {
            self.queue.counters.record_submitted();
            self.queue.counters.record_failed(&EngramRemoteError::Degraded);
            return Err(EngramRemoteError::Degraded);
        }
        let owners = self.owners(ids, layer)?;
        let mut per_owner: Vec<Vec<usize>> = vec![Vec::new(); self.map.hosts()];
        for (position, &owner) in owners.iter().enumerate() { per_owner[owner].push(position); }
        let started = Instant::now();
        // Enqueue every (owner, frame) job first, then wait: owners run in parallel.
        let mut submitted = Vec::new();
        // The breaker's evidence is per owner and per
        // batch. A missing row is only owner-dead evidence when the error says
        // the session failed; a deadline or queue-wait miss is timing.
        let mut owner_outcome = vec![OwnerOutcome::Served; self.map.hosts()];
        let note = |owner: usize, error: &EngramRemoteError, outcomes: &mut Vec<OwnerOutcome>| {
            let outcome = if error.is_owner_dead_evidence() { OwnerOutcome::Dead } else { OwnerOutcome::TimingMiss };
            // Dead wins over TimingMiss for the same owner in one batch.
            if outcome == OwnerOutcome::Dead || outcomes[owner] == OwnerOutcome::Served {
                outcomes[owner] = outcome;
            }
        };
        for (owner, positions) in per_owner.iter().enumerate() {
            if positions.is_empty() { continue; }
            if self.breaker_open(owner) {
                // This owner is skipped without touching the wire; its rows are holes.
                self.queue.counters.record_submitted();
                self.queue.counters.record_failed(&EngramRemoteError::Degraded);
                continue;
            }
            for frame in positions.chunks(self.frame_rows) {
                let frame_ids: Vec<u32> = frame.iter().map(|&position| ids[position]).collect();
                match self.queue.enqueue(&frame_ids, layer, owner) {
                    Ok(pending) => submitted.push((owner, frame, pending)),
                    Err(error) => note(owner, &error, &mut owner_outcome),
                }
            }
        }
        let mut out: Vec<Option<Vec<u8>>> = vec![None; ids.len()];
        let mut served = 0usize;
        let mut owner_served = vec![0usize; self.map.hosts()];
        for (owner, frame, pending) in submitted {
            match self.queue.wait(pending, started) {
                Ok(rows) => {
                    for (&position, row) in frame.iter().zip(rows) { out[position] = Some(row); }
                    served += frame.len();
                    owner_served[owner] += frame.len();
                }
                Err(error) => note(owner, &error, &mut owner_outcome),
            }
        }
        if served > 0 { self.queue.counters.record_l1(served, started.elapsed()); }
        for (owner, positions) in per_owner.iter().enumerate() {
            if positions.is_empty() || self.breaker_open(owner) { continue; }
            let outcome = if owner_served[owner] == positions.len() { OwnerOutcome::Served } else { owner_outcome[owner] };
            self.record_outcome(owner, outcome);
        }
        Ok(out)
    }

    fn counters(&self) -> Option<&Arc<EngramCounters>> { Some(&self.queue.counters) }
}

/// The remote arm, built once at startup: `None` when the knob is off.
pub struct EngramRemote {
    config: EngramRdmaConfig,
    queue: Arc<EngramFetchQueue>,
    rows: SharedRemoteRows,
}

impl EngramRemote {
    /// Read [`EngramRdmaConfig::from_env`]; `Ok(None)` with the knob off (no
    /// queue, no other key read), an error naming the key when one is missing.
    pub fn from_env() -> Result<Option<Self>> {
        Ok(EngramRdmaConfig::from_env()?.map(|config| Self::new(config, Arc::clone(counters()))))
    }
    pub fn new(config: EngramRdmaConfig, counters: Arc<EngramCounters>) -> Self {
        let queue = EngramFetchQueue::new(&config, counters);
        let rows: SharedRemoteRows = Arc::new(Mutex::new(Box::new(QueueEngramRows::new(Arc::clone(&queue), &config))));
        Self { config, queue, rows }
    }
    pub fn config(&self) -> &EngramRdmaConfig { &self.config }
    /// The queue the serving loop drains ([`EngramFetchQueue::drain_ready`]).
    pub fn queue(&self) -> &Arc<EngramFetchQueue> { &self.queue }
    /// The row source to install with `EngramPipeline::with_remote(Some(..))`.
    pub fn rows(&self) -> SharedRemoteRows { Arc::clone(&self.rows) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::mapped_table::row_cache::{Lookup, RowClass};
    use std::sync::mpsc;
    /// A V4.1 piece: one reactor batch of 24-row tokens (2048 / 24, in 64-token steps).
    const PIECE_TOKENS: usize = 64;
    use std::os::unix::fs::FileExt;

    /// The queue holds one whole batch or the start refuses.
    /// Numbers are from an early production run: six hosts (`even:6`, 4 of a
    /// layer's 24 columns each), 992-row frames, `PREFILL_ROWS=2752`, and the
    /// measured look-ahead piece (64 tokens). Its depth of 12 held a piece
    /// (6 jobs) but not a prefill gather (2,752 x 4 = 11,008 rows per owner =
    /// 12 frames, x 6 owners = 72 jobs): `failed_queue_full` 1,186 / 3,868.
    #[test]
    fn the_fetch_queue_must_hold_one_whole_batch() -> Result<()> {
        let config = |depth: &str| EngramRdmaConfig::from_lookup(|key| Some(match key {
            ENGRAM_RDMA_ENV => "on", ENGRAM_COLUMN_MAP_ENV => "even:6", ENGRAM_FETCH_QUEUE_DEPTH_ENV => depth,
            ENGRAM_FRAME_ROWS_ENV => "992", ENGRAM_POST_INFLIGHT_ENV => "0", _ => "500" }.to_owned())).map(|config| config.expect("knob on"));
        let depth12 = config("12")?;
        assert_eq!(depth12.jobs_per_batch(64), 6, "one look-ahead piece: one frame per owner");
        assert_eq!(depth12.jobs_per_batch(2752), 72, "one prefill unit: 12 frames per owner");
        depth12.ensure_queue_holds_batch(64)?;
        let refused = format!("{:#}", depth12.ensure_queue_holds_batch(2752).expect_err("12 < 72"));
        assert!(refused.contains("CUTEAFD_ENGRAM_FETCH_QUEUE_DEPTH=12") && refused.contains("72 fetch jobs"), "{refused}");
        config("72")?.ensure_queue_holds_batch(2752)?;
        assert!(config("71")?.ensure_queue_holds_batch(2752).is_err());
        Ok(())
    }

    fn table(layer: usize, rows: &[u64]) -> Result<Arc<EngramTable>> {
        let weights = tempfile::NamedTempFile::new()?;
        let scales = tempfile::NamedTempFile::new()?;
        let count = cuteafd_core::ENGRAM_ROWS[layer];
        weights.as_file().set_len(count * 256)?;
        scales.as_file().set_len(count * 8)?;
        for &row in rows {
            weights.as_file().write_all_at(&[(row % 251) as u8; 256], row * 256)?;
            scales.as_file().write_all_at(&[(row % 13) as u8; 8], row * 8)?;
        }
        let map = |file: &tempfile::NamedTempFile, width| unsafe {
            // SAFETY: the fixture files outlive the mapping (unlinked names keep their inode).
            crate::MappedTable::single(file.path(), 0, count,
                crate::RowFormat { dtype: cuteafd_core::DType::U8, width, row_bytes: width })
        };
        let mut table = EngramTable::new(map(&weights, 256)?, map(&scales, 8)?)?;
        table.set_cache_shares([16384, 1024])?;
        Ok(Arc::new(table))
    }

    #[test]
    fn look_ahead_fills_both_caches_and_releases_at_commit() -> Result<()> {
        let tokens: Vec<Option<u32>> = (0..300).map(|i| Some(i * 7 % 99_000)).collect();
        let history = EngramHistory::new(2)?;
        let batch = history.prepare(0, &tokens, 300)?;
        let rows = [batch.prefetch_rows(0)?, batch.prefetch_rows(1)?];
        let tables = [table(0, &rows[0])?, table(1, &rows[1])?];
        let ahead = EngramLookahead::new(tables.clone(), 1)?;
        let units = || UnitPlan::new(vec![128, 256, 300], 3);
        let handle = ahead.start(history.fork()?, tokens.clone(), units());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        // Pieces of 64 tokens (one reactor batch of 24-row tokens): 0-64, 64-128, 128-192, 192-256, 256-300.
        while tables.iter().any(|t| t.weights().stats().snapshot().lookahead_pieces < 5) {
            assert!(std::time::Instant::now() < deadline, "look-ahead did not finish");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        for (layer, table) in tables.iter().enumerate() {
            let mut distinct = rows[layer].clone();
            distinct.sort_unstable();
            distinct.dedup();
            let (pins, lookups) = table.cache().acquire(&distinct, RowClass::Decode);
            for (lookup, &row) in lookups.iter().zip(&distinct) {
                let Lookup::Ready(slot) = *lookup else { panic!("row {row} not cached: {lookup:?}") };
                assert_eq!(pins.row(slot)[0], (row % 251) as u8);
                assert_eq!(pins.row(slot)[256], (row % 13) as u8);
            }
        }
        // A second request over the same prompt pins the cached rows, reading none
        // (its pieces complete without a read).
        let read = tables[0].weights().stats().snapshot().lookahead_rows;
        let stale = ahead.start(history.fork()?, tokens.clone(), units());
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(tables[0].weights().stats().snapshot().lookahead_rows, read);
        assert_eq!(tables[0].weights().stats().snapshot().lookahead_pieces, 10);
        // Commits past the end release every piece; the handle reports the end.
        assert!(!handle.commit(300));
        drop(handle);
        // A handle outliving the look-ahead must not keep its planner alive.
        drop(ahead);
        drop(stale);
        for table in &tables {
            assert_eq!(table.cache().room(RowClass::Prefill), 16384);
        }
        Ok(())
    }

    #[test]
    fn layer_14_of_a_unit_waits_for_layer_1_of_the_units_in_flight() -> Result<()> {
        // Five units of 256 tokens at depth 3: unit 0's layer 14 is read only
        // after layer 1 of units 0, 1 and 2 has landed, and before unit 3's
        // layer 1 (whose deadline comes after unit 0 commits).
        let tokens: Vec<Option<u32>> = (0..1280u32).map(|i| Some(i % 90_000)).collect();
        let history = EngramHistory::new(2)?;
        let mut owned = [table(0, &[])?, table(1, &[])?].map(|t| Arc::try_unwrap(t).ok().expect("sole owner"));
        for table in &mut owned { table.set_cache_shares([2 * 3 * 256 * 24, 1024])?; }
        let tables = owned.map(Arc::new);
        let ahead = EngramLookahead::new(tables.clone(), 1)?;
        let _handle = ahead.start(history.fork()?, tokens, UnitPlan::new(vec![256, 512, 768, 1024, 1280], 3));
        let snapshot = |layer: usize| tables[layer].weights().stats().snapshot();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while snapshot(1).lookahead_rows == 0 {
            assert!(std::time::Instant::now() < deadline, "layer 14 never started");
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        // Six layer-1 pieces (units 0-2, two pieces each) precede any layer-14 read.
        assert!(snapshot(0).lookahead_pieces >= 6, "{}", snapshot(0).lookahead_pieces);
        // Every unit eventually lands in both layers (the window is 2 d = 6 units).
        while snapshot(0).lookahead_pieces < 10 || snapshot(1).lookahead_pieces < 10 {
            assert!(std::time::Instant::now() < deadline, "look-ahead did not finish");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        Ok(())
    }

    #[test]
    fn units_bound_the_window_to_two_full_prefills() -> Result<()> {
        // Depth 1, units of 128: the window is 2 units past the committed one.
        let tokens: Vec<Option<u32>> = (0..640u32).map(|i| Some(i + 9)).collect();
        let history = EngramHistory::new(2)?;
        let tables = [table(0, &[])?, table(1, &[])?];
        let ahead = EngramLookahead::new(tables.clone(), 1)?;
        let handle = ahead.start(history.fork()?, tokens, UnitPlan::new(vec![128, 256, 384, 512, 640], 1));
        let pieces = || tables[0].weights().stats().snapshot().lookahead_pieces;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        // Two units of 128 tokens are four 64-token pieces.
        while pieces() < 4 { assert!(std::time::Instant::now() < deadline); std::thread::sleep(std::time::Duration::from_millis(2)); }
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(pieces(), 4, "two units past the frontier, no more");
        assert!(handle.commit(128));
        while pieces() < 6 { assert!(std::time::Instant::now() < deadline); std::thread::sleep(std::time::Duration::from_millis(2)); }
        Ok(())
    }

    #[test]
    fn drafted_rows_land_in_the_decode_share_and_stay_cached() -> Result<()> {
        let history = EngramHistory::new(2)?;
        let batch = history.prepare(0, &[Some(11), Some(12), Some(13)], 3)?;
        let rows = [batch.prefetch_rows(0)?, batch.prefetch_rows(1)?];
        let tables = [table(0, &rows[0])?, table(1, &rows[1])?];
        let ahead = EngramLookahead::new(tables.clone(), 1)?;
        ahead.decode(0, rows.clone());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while tables.iter().any(|t| t.weights().stats().snapshot().lookahead_pieces < 1) {
            assert!(std::time::Instant::now() < deadline, "draft look-ahead did not land");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        for (layer, table) in tables.iter().enumerate() {
            let (pins, lookups) = table.cache().acquire(&rows[layer][..1], RowClass::Decode);
            let Lookup::Ready(slot) = lookups[0] else { panic!("drafted row not cached: {:?}", lookups[0]) };
            assert_eq!(pins.row(slot)[0], (rows[layer][0] % 251) as u8);
        }
        Ok(())
    }

    #[test]
    fn look_ahead_stays_inside_the_cache_and_window() -> Result<()> {
        // A prefill share of two pieces: the planner needs room for both layers
        // of a piece, so the second piece waits for the first to commit.
        let tokens: Vec<Option<u32>> = (0..256).map(|i| Some(i + 5)).collect();
        let history = EngramHistory::new(2)?;
        let tables = [table(0, &[])?, table(1, &[])?];
        let mut owned = tables.map(|t| Arc::try_unwrap(t).ok().expect("sole owner"));
        for table in &mut owned { table.set_cache_shares([2 * PIECE_TOKENS * 24, 64])?; }
        let tables = owned.map(Arc::new);
        let ahead = EngramLookahead::new(tables.clone(), 1)?;
        let handle = ahead.start(history.fork()?, tokens, UnitPlan::new(vec![128, 256], 3));
        let pieces = || tables[0].weights().stats().snapshot().lookahead_pieces;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while pieces() < 1 { assert!(std::time::Instant::now() < deadline); std::thread::sleep(std::time::Duration::from_millis(5)); }
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(pieces(), 1, "no room until the first piece commits");
        assert!(handle.commit(PIECE_TOKENS as u64));
        while pieces() < 2 { assert!(std::time::Instant::now() < deadline); std::thread::sleep(std::time::Duration::from_millis(5)); }
        Ok(())
    }

    /// The cand4 hang shape: a flood of decode commands whose rows all miss
    /// the page cache must not leave the planner holding reactor buffers while
    /// it blocks for more, so a gather that needs a buffer still finishes.
    #[test]
    fn decode_flood_never_starves_a_gather_of_reactor_buffers() -> Result<()> {
        let history = EngramHistory::new(2)?;
        let tables = [table(0, &[])?, table(1, &[])?];
        let ahead = EngramLookahead::new(tables.clone(), 1)?;
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        // Far more pieces than the reactor has buffers, every row cold.
        for _ in 0..64 {
            let rows = [0, 1].map(|layer| (0..24).map(|_| next() % cuteafd_core::ENGRAM_ROWS[layer]).collect::<Vec<_>>());
            ahead.decode(0, rows);
        }
        let batch = std::sync::Arc::new(history.prepare(0, &[Some(41), Some(42), Some(43)], 3)?);
        let gather_tables = tables.clone();
        let (send, receive) = mpsc::channel();
        std::thread::spawn(move || {
            let mut staging = crate::EngramBatchStaging::new(3).expect("staging");
            let result = [0, 1].into_iter().try_for_each(|layer| {
                let prepared = staging.prepare(&gather_tables[layer], &[batch.as_ref()], layer, ReadPriority::Decode)?;
                staging.finish(&gather_tables[layer], prepared)
            });
            let _ = send.send(result.map_err(|error| error.to_string()));
        });
        let Ok(outcome) = receive.recv_timeout(std::time::Duration::from_secs(20)) else {
            // A starved planner never stops: fail without joining it.
            std::mem::forget(ahead);
            anyhow::bail!("a decode gather starved behind the look-ahead's reactor buffers");
        };
        outcome.map_err(anyhow::Error::msg)?;
        drop(ahead);
        Ok(())
    }

    // ---- the remote arm (from the v4 line's engram_remote.rs) ----

    /// Every knob-on key with a value (tests only; production has no defaults).
    fn knob_on(key: &str) -> Option<String> {
        Some(match key {
            ENGRAM_RDMA_ENV => "1",
            ENGRAM_COLUMN_MAP_ENV => "even:2",
            ENGRAM_FETCH_DEADLINE_ENV => "3000",
            ENGRAM_QUEUE_WAIT_ENV => "50000",
            ENGRAM_FETCH_QUEUE_DEPTH_ENV => "4",
            ENGRAM_FRAME_ROWS_ENV => "992",
            ENGRAM_BREAKER_FAILURES_ENV => "4",
            ENGRAM_BREAKER_COOLDOWN_ENV => "250",
            ENGRAM_IDLE_POLL_ENV => "1000",
            _ => return None,
        }.to_string())
    }

    fn config(map: &str, deadline: Duration, queue_wait: Duration, depth: usize, frame_rows: usize) -> EngramRdmaConfig {
        EngramRdmaConfig { column_map: EngramColumnMap::parse(map).unwrap(), fetch_deadline: deadline, queue_wait,
            queue_depth: depth, frame_rows, breaker_failures: 4, breaker_cooldown: Duration::from_millis(250),
            idle_poll: Duration::from_millis(1), post_inflight: false }
    }

    fn row_bytes(row: u64) -> Vec<u8> { [vec![(row % 251) as u8; 256], vec![(row % 13) as u8; 8]].concat() }

    /// A serving loop on its own thread: drains every job with `answer` until dropped.
    struct ServingLoop { stop: Arc<AtomicBool>, thread: Option<std::thread::JoinHandle<()>> }
    impl ServingLoop {
        fn start(queue: Arc<EngramFetchQueue>,
            answer: impl Fn(&EngramFetchJob) -> Result<Vec<Vec<u8>>> + Send + 'static) -> Self {
            let stop = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&stop);
            let thread = std::thread::spawn(move || while !flag.load(Ordering::Acquire) {
                if queue.drain_ready_batched(|_| true, |jobs| jobs.iter().map(|job| answer(job)).collect()) == 0 {
                    std::thread::sleep(Duration::from_micros(200));
                }
            });
            Self { stop, thread: Some(thread) }
        }
    }
    impl Drop for ServingLoop {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            if let Some(thread) = self.thread.take() { let _ = thread.join(); }
        }
    }

    fn serve_all(job: &EngramFetchJob) -> Result<Vec<Vec<u8>>> {
        Ok(job.ids.iter().map(|&id| row_bytes(u64::from(id))).collect())
    }

    fn head_start(layer: usize, head: usize) -> u32 { cuteafd_core::engram_column_range(layer, head).unwrap().0 as u32 }

    #[test]
    fn knob_off_builds_nothing_and_reads_no_other_engram_key() -> Result<()> {
        for off in [None, Some("0"), Some(""), Some("off")] {
            let mut read = Vec::new();
            let config = EngramRdmaConfig::from_lookup(|key| {
                read.push(key.to_string());
                if key == ENGRAM_RDMA_ENV { off.map(str::to_string) } else { knob_on(key) }
            })?;
            assert!(config.is_none(), "{off:?} must be off");
            assert_eq!(read, vec![ENGRAM_RDMA_ENV.to_string()], "knob off read only the knob");
        }
        assert!(EngramRdmaConfig::from_lookup(|key| if key == ENGRAM_RDMA_ENV { Some("maybe".into()) } else { None })
            .is_err(), "a garbled knob refuses to start");
        // The remote arm with no source installed is inert: the local path runs.
        let table = table(0, &[1, 2, 3])?;
        assert!(table.start_read_window_remote(&[1, 2, 3], 1, None)?.is_none());
        Ok(())
    }

    /// `CUTEAFD_ENGRAM_POST_INFLIGHT` is the one optional
    /// key: unset or 0 is off (today's drain), 1 is on, anything else refuses.
    #[test]
    fn the_post_inflight_key_is_optional_and_off_unless_one() {
        let with = |value: Option<&'static str>| EngramRdmaConfig::from_lookup(|key| match key {
            ENGRAM_POST_INFLIGHT_ENV => value.map(str::to_owned),
            ENGRAM_RDMA_ENV => Some("1".into()),
            ENGRAM_COLUMN_MAP_ENV => Some("even:2".into()),
            _ => Some("1000".into()),
        });
        assert!(!with(None).unwrap().expect("knob on").post_inflight, "unset is off");
        assert!(!with(Some("0")).unwrap().expect("knob on").post_inflight);
        assert!(with(Some("1")).unwrap().expect("knob on").post_inflight);
        let error = format!("{:#}", with(Some("on")).unwrap_err());
        assert!(error.contains(ENGRAM_POST_INFLIGHT_ENV), "{error}");
    }

    #[test]
    fn knob_on_requires_every_basis_less_limit_and_names_the_missing_key() -> Result<()> {
        let config = EngramRdmaConfig::from_lookup(knob_on)?.expect("knob on");
        assert_eq!(config.fetch_deadline, Duration::from_micros(3000));
        assert_eq!(config.queue_wait, Duration::from_micros(50_000));
        assert_eq!((config.queue_depth, config.frame_rows, config.breaker_failures), (4, 992, 4));
        assert_eq!(config.breaker_cooldown, Duration::from_millis(250));
        assert_eq!(config.idle_poll, Duration::from_micros(1000));
        assert_eq!(config.column_map.hosts(), 2);
        for key in [ENGRAM_COLUMN_MAP_ENV, ENGRAM_FETCH_DEADLINE_ENV, ENGRAM_QUEUE_WAIT_ENV,
            ENGRAM_FETCH_QUEUE_DEPTH_ENV, ENGRAM_FRAME_ROWS_ENV, ENGRAM_BREAKER_FAILURES_ENV,
            ENGRAM_BREAKER_COOLDOWN_ENV, ENGRAM_IDLE_POLL_ENV] {
            let missing = EngramRdmaConfig::from_lookup(|asked| if asked == key { None } else { knob_on(asked) })
                .expect_err("a missing limit must refuse to start");
            assert!(format!("{missing:#}").contains(key), "{key}: {missing:#}");
            let zero = EngramRdmaConfig::from_lookup(|asked| if asked == key { Some("0".into()) } else { knob_on(asked) });
            assert!(zero.is_err(), "{key}=0 must be refused");
        }
        Ok(())
    }

    /// Knob off is today's path: a look-ahead built `with_remote(None)` reads the
    /// same rows, bytes and counters as `new` for the same input.
    #[test]
    fn a_remote_engram_table_is_local_for_the_lookahead_so_running_prefill_is_not_skipped() -> Result<()> {
        // With a remote row source the rows come
        // from the Sparks' RAM through this table's own `start_read`
        // (`start_read_window_remote`), so the table must report `Local`.
        // Reporting `Remote` made the look-ahead skip every running prefill
        // call's tokens (`mapped_table/lookahead.rs` `start_piece`:
        // `plan.remote && running`), handing them to the local demand gather.
        //
        // The container has no Engram table mount, so a `Remote` table cannot be
        // built here (`MappedTable::placement` reads the part's file placement);
        // the rule is pinned on the source, and the invariant is asserted on a
        // real table below.
        let source = include_str!("engram_lookahead.rs");
        let start = source.find("fn placement(&self) -> Placement {").expect("EngramLayer::placement exists");
        let body = &source[start..];
        let end = body.find("\n    }\n").expect("placement ends");
        let body = &body[..end];
        assert!(body.contains("if self.remote.is_some() { return Placement::Local; }"),
            "a remote row source must report Local, or the look-ahead skips running prefill");
        let rows: Vec<u64> = (0..8).collect();
        let table = table(0, &rows)?;
        let remote = EngramRemote::new(config("even:2", Duration::from_secs(2), Duration::from_secs(2), 8, 992),
            EngramCounters::new());
        let with_remote = EngramLayer { table: Arc::clone(&table), layer: 1, remote: Some(remote.rows()) };
        assert_eq!(with_remote.placement(), Placement::Local,
            "a remote row source is not a local-only table");
        let local = EngramLayer { table, layer: 1, remote: None };
        assert_eq!(local.placement(), Placement::Local);
        Ok(())
    }

    #[test]
    fn with_remote_none_reads_exactly_what_new_reads() -> Result<()> {
        let tokens: Vec<Option<u32>> = (0..200).map(|i| Some(i * 13 % 99_000)).collect();
        let history = EngramHistory::new(2)?;
        let batch = history.prepare(0, &tokens, 200)?;
        let rows = [batch.prefetch_rows(0)?, batch.prefetch_rows(1)?];
        let run = |remote: bool| -> Result<Vec<(TableStatsCounts, Vec<Vec<u8>>)>> {
            let tables = [table(0, &rows[0])?, table(1, &rows[1])?];
            let ahead = if remote { EngramLookahead::with_remote(tables.clone(), 1, None)? }
                else { EngramLookahead::new(tables.clone(), 1)? };
            let _handle = ahead.start(history.fork()?, tokens.clone(), UnitPlan::new(vec![128, 200], 3));
            let deadline = Instant::now() + Duration::from_secs(10);
            while tables.iter().any(|t| t.weights().stats().snapshot().lookahead_pieces < 4) {
                assert!(Instant::now() < deadline, "look-ahead did not finish");
                std::thread::sleep(Duration::from_millis(5));
            }
            tables.iter().enumerate().map(|(layer, table)| {
                let mut distinct = rows[layer].clone();
                distinct.sort_unstable();
                distinct.dedup();
                let (pins, lookups) = table.cache().acquire(&distinct, RowClass::Decode);
                let bytes = lookups.iter().map(|lookup| match *lookup {
                    Lookup::Ready(slot) => Ok(pins.row(slot).to_vec()),
                    other => anyhow::bail!("row not cached: {other:?}"),
                }).collect::<Result<Vec<_>>>()?;
                Ok((TableStatsCounts::of(table), bytes))
            }).collect()
        };
        assert_eq!(run(false)?, run(true)?);
        Ok(())
    }

    #[derive(Debug, PartialEq, Eq)]
    struct TableStatsCounts { lookahead_rows: u64, lookahead_pieces: u64, gathers: u64, rows: u64, bytes: u64 }
    impl TableStatsCounts {
        fn of(table: &EngramTable) -> Self {
            let s = table.weights().stats().snapshot();
            Self { lookahead_rows: s.lookahead_rows, lookahead_pieces: s.lookahead_pieces, gathers: s.gathers,
                rows: s.rows, bytes: s.bytes }
        }
    }

    #[test]
    fn a_queued_fetch_returns_the_serving_loops_rows_in_caller_order() -> Result<()> {
        let counters = EngramCounters::new();
        let config = config("even:2", Duration::from_secs(2), Duration::from_secs(2), 8, 992);
        let remote = EngramRemote::new(config, Arc::clone(&counters));
        let _serving = ServingLoop::start(Arc::clone(remote.queue()), serve_all);
        // Head 0 is host 0's, head 23 host 1's: one batch, two owners, mixed order.
        let ids = vec![head_start(0, 23), head_start(0, 0), head_start(0, 23) + 1, head_start(0, 0) + 1];
        let fetched = remote.rows().lock().unwrap().fetch_rows(&ids, 1).map_err(anyhow::Error::msg)?;
        assert_eq!(fetched, ids.iter().map(|&id| row_bytes(u64::from(id))).collect::<Vec<_>>());
        let snapshot = counters.snapshot();
        assert_eq!((snapshot.submitted, snapshot.served, snapshot.failed, snapshot.l1_hits), (2, 2, 0, 4));
        Ok(())
    }

    #[test]
    fn jobs_are_split_by_owning_host_and_by_frame() -> Result<()> {
        let config = config("even:2", Duration::from_secs(2), Duration::from_secs(2), 16, 2);
        let remote = EngramRemote::new(config, EngramCounters::new());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let _serving = ServingLoop::start(Arc::clone(remote.queue()), move |job| {
            log.lock().unwrap().push((job.owner, job.ids.len(), job.request_id));
            serve_all(job)
        });
        let ids: Vec<u32> = (0..5).map(|i| head_start(1, 0) + i).chain([head_start(1, 23)]).collect();
        remote.rows().lock().unwrap().fetch_rows(&ids, 14).map_err(anyhow::Error::msg)?;
        let mut jobs = seen.lock().unwrap().clone();
        assert!(jobs.iter().all(|job| job.2 >= ENGRAM_FETCH_REQUEST_ID_BASE), "fetch ids live above the wave ids");
        jobs.sort();
        let shape: Vec<(usize, usize)> = jobs.iter().map(|job| (job.0, job.1)).collect();
        assert_eq!(shape, vec![(0, 1), (0, 2), (0, 2), (1, 1)], "5 rows of host 0 in frames of 2, 1 row of host 1");
        Ok(())
    }

    #[test]
    fn an_unposted_fetch_is_a_queue_wait_and_a_silent_owner_is_a_deadline() -> Result<()> {
        // Nobody drains: the job is never posted.
        let counters = EngramCounters::new();
        let remote = EngramRemote::new(config("even:1", Duration::from_millis(2), Duration::from_millis(2), 8, 992),
            Arc::clone(&counters));
        let error = remote.rows().lock().unwrap().fetch_rows(&[head_start(0, 0)], 1).expect_err("never posted");
        assert_eq!(error, EngramRemoteError::Degraded, "a hole fails the all-or-nothing read");
        assert_eq!(counters.snapshot().failed_queue_wait, 1);
        assert!(remote.queue().try_pop().is_none(), "the abandoned job is discarded, not fetched");
        // Posted, never answered: the wire deadline.
        let counters = EngramCounters::new();
        let remote = EngramRemote::new(config("even:1", Duration::from_millis(2), Duration::from_secs(2), 8, 992),
            Arc::clone(&counters));
        let queue = Arc::clone(remote.queue());
        let (keep, kept) = std::sync::mpsc::channel();
        let poster = std::thread::spawn(move || loop {
            if let Some(job) = queue.try_pop() { job.mark_posted(); let _ = keep.send(job); break; }
            std::thread::sleep(Duration::from_micros(100));
        });
        let partial = remote.rows().lock().unwrap().fetch_rows_partial(&[head_start(0, 0)], 1).map_err(anyhow::Error::msg)?;
        poster.join().unwrap();
        drop(kept);
        assert_eq!(partial, vec![None]);
        let snapshot = counters.snapshot();
        assert_eq!((snapshot.failed_deadline, snapshot.failed_queue_wait, snapshot.served), (1, 0, 0));
        Ok(())
    }

    #[test]
    fn a_full_queue_refuses_without_blocking() -> Result<()> {
        let counters = EngramCounters::new();
        let config = config("even:1", Duration::from_millis(50), Duration::from_millis(50), 1, 1);
        let remote = EngramRemote::new(config, Arc::clone(&counters));
        // Two frames of one row each into a queue of one: the second is refused at once.
        let started = Instant::now();
        let partial = remote.rows().lock().unwrap()
            .fetch_rows_partial(&[head_start(0, 0), head_start(0, 0) + 1], 1).map_err(anyhow::Error::msg)?;
        assert_eq!(partial, vec![None, None]);
        assert!(started.elapsed() < Duration::from_secs(1));
        let snapshot = counters.snapshot();
        assert_eq!((snapshot.failed_queue_full, snapshot.failed_queue_wait), (1, 1));
        Ok(())
    }

    /// Per-owner holes, one outcome per job: a dead owner leaves holes only at its own
    /// rows; every job has exactly one outcome.
    #[test]
    fn a_dead_owner_costs_only_its_own_rows_and_every_job_has_one_outcome() -> Result<()> {
        let counters = EngramCounters::new();
        let remote = EngramRemote::new(config("even:2", Duration::from_secs(2), Duration::from_secs(2), 8, 992),
            Arc::clone(&counters));
        let _serving = ServingLoop::start(Arc::clone(remote.queue()), |job| {
            if job.owner == 1 { anyhow::bail!("endpoint 1 rejects the fetch") } else { serve_all(job) }
        });
        let ids = vec![head_start(0, 0), head_start(0, 23), head_start(0, 1)];
        let partial = remote.rows().lock().unwrap().fetch_rows_partial(&ids, 1).map_err(anyhow::Error::msg)?;
        assert_eq!(partial, vec![Some(row_bytes(u64::from(ids[0]))), None, Some(row_bytes(u64::from(ids[2])))]);
        let s = counters.snapshot();
        assert_eq!(s.submitted, s.served + s.failed);
        assert_eq!(s.failed, s.failed_deadline + s.failed_queue_wait + s.failed_queue_full + s.failed_degraded
            + s.failed_protocol);
        assert_eq!((s.served, s.failed_protocol, s.l1_hits), (1, 1, 2));
        Ok(())
    }

    #[test]
    fn remote_row_reads_split_planes_and_fill_only_their_holes() {
        let mut read = RemoteRowRead::with_holes(vec![Some(row_bytes(1)), None, Some(row_bytes(3)), None], [256, 8]).unwrap();
        assert_eq!((read.missing(), read.misses(), read.len()), (vec![1, 3], 2, 4));
        assert!(!read.poll());
        let [weight, scale] = read.row(0);
        assert_eq!((weight.len(), scale.len(), weight[0], scale[0]), (256, 8, 1, 1));
        read.fill(vec![row_bytes(2), row_bytes(4)]).unwrap();
        assert!(read.poll());
        assert_eq!(read.row(3)[0][0], 4);
        assert!(RemoteRowRead::with_holes(vec![None, None], [256, 8]).unwrap().fill(vec![row_bytes(0)]).is_err());
        assert!(RemoteRowRead::new(vec![vec![0; 100]], [256, 8]).is_err(), "a wrong-width row is refused");
    }

    struct FakeSource { fail: bool, calls: std::cell::Cell<usize> }
    impl EngramRowSource for FakeSource {
        fn fetch_rows(&self, ids: &[u32], _layer: u8, _deadline: Duration) -> Result<Vec<Vec<u8>>, EngramRemoteError> {
            self.calls.set(self.calls.get() + 1);
            if self.fail { return Err(EngramRemoteError::Deadline); }
            Ok(ids.iter().map(|&id| vec![id as u8 ^ 0xff; 264]).collect())
        }
    }
    fn local(ids: &[u32], _layer: u8) -> std::result::Result<Vec<Vec<u8>>, String> {
        Ok(ids.iter().map(|&id| vec![id as u8; 264]).collect())
    }
    fn source(fail: bool) -> RemoteEngramSource<FakeSource, fn(&[u32], u8) -> std::result::Result<Vec<Vec<u8>>, String>> {
        RemoteEngramSource::new(FakeSource { fail, calls: Default::default() }, local, 6, Duration::from_millis(3))
    }

    #[test]
    fn the_synchronous_source_serves_l1_and_falls_back_per_shard() {
        let mut healthy = source(false);
        assert_eq!(healthy.fetch(0, &[1, 2], 1).unwrap()[0][0], 1 ^ 0xff);
        assert_eq!(healthy.counters().l1_hits, 2);
        assert_eq!(healthy.fetch_batch(&[vec![1], vec![2, 3]], 1).unwrap().len(), 2);
        let mut failing = source(true);
        assert_eq!(failing.fetch(2, &[9, 10], 1).unwrap()[0][0], 9, "the rows came from the local table");
        assert!(failing.shards().is_degraded(2));
        failing.fetch(2, &[11], 1).unwrap();
        assert_eq!(failing.counters().degraded_batches, 1, "a degraded shard is not retried");
        assert_eq!(failing.counters().l2_hits, 3);
        assert!(failing.shards().is_degraded(6), "an unknown shard counts as degraded");
        let mut single = SingleShardRows::new(source(true), 4);
        assert_eq!(single.fetch_rows(&[5], 1).unwrap()[0][0], 5);
        assert_eq!(single.counters().l2_hits, 1);
    }

    /// The landing end to end: the owner serves even ids, odd ids are holes the
    /// look-ahead reads from the local table; both land the same bytes in the cache.
    #[test]
    fn a_remote_landing_fills_its_holes_from_the_local_table() -> Result<()> {
        struct HalfOwner { calls: Arc<AtomicU64> }
        impl RemoteEngramRows for HalfOwner {
            fn fetch_rows(&mut self, _ids: &[u32], _layer: u8) -> Result<Vec<Vec<u8>>, EngramRemoteError> {
                unreachable!("the look-ahead takes the partial read")
            }
            fn fetch_rows_partial(&mut self, ids: &[u32], _layer: u8) -> Result<Vec<Option<Vec<u8>>>, EngramRemoteError> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                Ok(ids.iter().map(|&id| (id % 2 == 0).then(|| row_bytes(u64::from(id)))).collect())
            }
        }
        let history = EngramHistory::new(2)?;
        let batch = history.prepare(0, &[Some(21), Some(22), Some(23)], 3)?;
        let rows = [batch.prefetch_rows(0)?, batch.prefetch_rows(1)?];
        let tables = [table(0, &rows[0])?, table(1, &rows[1])?];
        let calls = Arc::new(AtomicU64::new(0));
        let remote: SharedRemoteRows = Arc::new(Mutex::new(Box::new(HalfOwner { calls: Arc::clone(&calls) })));
        let ahead = EngramLookahead::with_remote(tables.clone(), 1, Some(remote))?;
        ahead.decode(0, rows.clone());
        let deadline = Instant::now() + Duration::from_secs(10);
        while tables.iter().any(|t| t.weights().stats().snapshot().lookahead_pieces < 1) {
            assert!(Instant::now() < deadline, "remote look-ahead did not land");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(calls.load(Ordering::Relaxed) >= 2, "both layers asked the remote source");
        for (layer, table) in tables.iter().enumerate() {
            let (pins, lookups) = table.cache().acquire(&rows[layer], RowClass::Decode);
            for (lookup, &row) in lookups.iter().zip(&rows[layer]) {
                let Lookup::Ready(slot) = *lookup else { panic!("row {row} not cached: {lookup:?}") };
                assert_eq!(pins.row(slot), &row_bytes(row)[..], "row {row} (even = remote, odd = local)");
            }
        }
        Ok(())
    }

    // ---- defects 1, 2, 4: failing-first on the v4-line behaviour ----

    /// Defect 1: a deadline miss on the wire must be counted as `failed_deadline`
    /// (the v4 drain mapped every fetch error to `Protocol`).
    #[test]
    fn a_wire_deadline_miss_is_counted_as_failed_deadline_not_protocol() -> Result<()> {
        let counters = EngramCounters::new();
        let remote = EngramRemote::new(config("even:1", Duration::from_secs(2), Duration::from_secs(2), 8, 992),
            Arc::clone(&counters));
        let _serving = ServingLoop::start(Arc::clone(remote.queue()),
            |_job| Err(anyhow::Error::new(EngramDeadlineMissed).context("rank 0 kind-5 fetch")));
        let partial = remote.rows().lock().unwrap().fetch_rows_partial(&[head_start(0, 0)], 1).map_err(anyhow::Error::msg)?;
        assert_eq!(partial, vec![None]);
        let s = counters.snapshot();
        assert_eq!((s.failed_deadline, s.failed_protocol), (1, 0), "a wire deadline miss is a deadline, not a protocol error");
        // Any other wire error is still a protocol error.
        assert_eq!(EngramRemoteError::from_fetch_error(&anyhow::anyhow!("endpoint rejects Fp8Debug ingress")),
            EngramRemoteError::Protocol("endpoint rejects Fp8Debug ingress".into()));
        Ok(())
    }

    /// The breaker is PER OWNER. One dead Spark
    /// opens only its own breaker; the other owners keep being fetched. Before
    /// the fix a single dead owner opened a fleet-wide breaker and sent every
    /// owner's rows to the local table (one peer's fault is not the fleet's).
    #[test]
    fn one_dead_owner_opens_only_its_own_breaker() -> Result<()> {
        let counters = EngramCounters::new();
        let mut config = config("even:2", Duration::from_secs(2), Duration::from_secs(2), 8, 992);
        config.breaker_failures = 3;
        config.breaker_cooldown = Duration::from_secs(60);
        let queue = EngramFetchQueue::new(&config, Arc::clone(&counters));
        let mut rows = QueueEngramRows::new(Arc::clone(&queue), &config);
        let _serving = ServingLoop::start(Arc::clone(&queue), |job| {
            if job.owner == 1 { anyhow::bail!("host 1 is down") } else { serve_all(job) }
        });
        let ids = [head_start(0, 0), head_start(0, 23)];
        for batch in 0..3 {
            assert!(!rows.breaker_open(1), "owner 1 open before batch {batch}");
            let partial = rows.fetch_rows_partial(&ids, 1).map_err(anyhow::Error::msg)?;
            assert!(partial[0].is_some() && partial[1].is_none());
        }
        assert!(rows.breaker_open(1), "3 failed batches must open owner 1's breaker");
        assert!(!rows.breaker_open(0), "owner 0 served every batch: its breaker must stay closed");
        assert!(!rows.all_breakers_open(), "one dead owner is not the whole fleet");
        // Owner 1 is skipped without touching the wire; owner 0 is still fetched.
        let before = counters.snapshot();
        let partial = rows.fetch_rows_partial(&ids, 1).map_err(anyhow::Error::msg)?;
        assert!(partial[0].is_some(), "owner 0 must still be served while owner 1's breaker is open");
        assert!(partial[1].is_none());
        let after = counters.snapshot();
        assert!(after.served > before.served, "owner 0's rows still come from the wire");
        assert_eq!(after.breaker_opens, 1);
        Ok(())
    }

    /// A serving loop that answers every job, but makes `slow_owner`'s reply
    /// take `delay` — longer than the fetch deadline. That is a wire deadline
    /// miss (the owner answered late), not evidence the owner is dead.
    struct SlowOwnerLoop { stop: Arc<AtomicBool>, thread: Option<std::thread::JoinHandle<()>> }
    impl SlowOwnerLoop {
        fn start(queue: Arc<EngramFetchQueue>, slow_owner: usize, delay: Duration) -> Self {
            let stop = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&stop);
            let thread = std::thread::spawn(move || while !flag.load(Ordering::Acquire) {
                if queue.drain_ready(|_| true, |job| {
                    if job.owner == slow_owner { std::thread::sleep(delay); }
                    serve_all(job)
                }) == 0 {
                    std::thread::sleep(Duration::from_micros(200));
                }
            });
            Self { stop, thread: Some(thread) }
        }
    }
    impl Drop for SlowOwnerLoop {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            if let Some(thread) = self.thread.take() { let _ = thread.join(); }
        }
    }

    /// A deadline miss or a queue-wait miss is a TIMING
    /// event, not evidence the owner is dead. It must fall back its rows and
    /// leave `consecutive_failures` alone, so the breaker never opens on it.
    /// A genuine owner-dead failure (a protocol error / disconnected reply)
    /// still opens the breaker — `one_dead_owner_opens_only_its_own_breaker`
    /// is that half of the proof.
    ///
    /// Failing-first: before this change `record_outcome` takes a bare `ok` bool, so
    /// every missing row counts as a failure and `breaker_failures + 1` deadline
    /// misses open the breaker; the `breaker_opens == 0` assertion fails.
    #[test]
    fn a_deadline_miss_falls_back_its_rows_without_opening_the_breaker() -> Result<()> {
        // Phase 1: a wire deadline miss on owner 1, owner 0 healthy.
        let counters = EngramCounters::new();
        let mut cfg = config("even:2", Duration::from_millis(5), Duration::from_secs(2), 8, 992);
        cfg.breaker_failures = 3;
        cfg.breaker_cooldown = Duration::from_secs(60);
        let queue = EngramFetchQueue::new(&cfg, Arc::clone(&counters));
        let mut rows = QueueEngramRows::new(Arc::clone(&queue), &cfg);
        let _serving = SlowOwnerLoop::start(Arc::clone(&queue), 1, Duration::from_millis(40));
        let ids = [head_start(0, 0), head_start(0, 23)];
        for batch in 0..4 {
            assert!(!rows.breaker_open(1), "owner 1 open before batch {batch}");
            let partial = rows.fetch_rows_partial(&ids, 1).map_err(anyhow::Error::msg)?;
            assert!(partial[0].is_some(), "owner 0 is served on batch {batch}");
            assert!(partial[1].is_none(), "owner 1's rows are holes on batch {batch}");
        }
        let after = counters.snapshot();
        assert_eq!(after.breaker_opens, 0, "4 deadline misses must not open the breaker");
        assert!(!rows.breaker_open(1), "a slow owner is not a dead owner");
        assert_eq!(after.failed_deadline, 4, "each miss is counted as failed_deadline");
        assert_eq!(after.failed_protocol, 0, "a deadline miss is not a protocol error");

        // Phase 2: a queue-wait miss (nothing drains the queue) is also timing.
        let counters = EngramCounters::new();
        let mut config2 = config("even:2", Duration::from_secs(2), Duration::from_millis(5), 8, 992);
        config2.breaker_failures = 3;
        config2.breaker_cooldown = Duration::from_secs(60);
        let queue = EngramFetchQueue::new(&config2, Arc::clone(&counters));
        let mut rows = QueueEngramRows::new(Arc::clone(&queue), &config2);
        for batch in 0..4 {
            assert!(!rows.breaker_open(1), "owner 1 open before queue-wait batch {batch}");
            let partial = rows.fetch_rows_partial(&ids, 1).map_err(anyhow::Error::msg)?;
            assert!(partial.iter().all(Option::is_none), "every row is a hole on batch {batch}");
        }
        let after = counters.snapshot();
        assert_eq!(after.breaker_opens, 0, "4 queue-wait misses must not open the breaker");
        assert!(!rows.breaker_open(1), "a queue-wait miss is the local loop's scheduling");
        assert_eq!(after.failed_queue_wait, 8, "both owners' jobs missed the queue wait each batch");
        Ok(())
    }

    /// The drain must POST every ready job before reaping any,
    /// so a batch costs the slowest owner's round trip, not the sum of every
    /// owner's. This is the contract `QueueEngramRows`'s doc comment already
    /// claimed and `drain_ready` did not deliver (it fetched one job at a time).
    ///
    /// Failing-first note: this test cannot fail before this change by running,
    /// because `drain_ready_batched` does not exist there (it would not
    /// compile). Its proof is a MUTATION: change `drain_ready_batched` to call
    /// `fetch_batch` once per job (the old serial shape) and this test fails
    /// with `[1, 1, 1]` instead of `[3]`.
    #[test]
    fn the_drain_posts_every_ready_job_before_reaping_any() -> Result<()> {
        let counters = EngramCounters::new();
        let config = config("even:3", Duration::from_secs(2), Duration::from_secs(2), 8, 992);
        let queue = EngramFetchQueue::new(&config, Arc::clone(&counters));
        let mut pending = Vec::new();
        for owner in 0..3 {
            pending.push(queue.enqueue(&[head_start(0, owner)], 1, owner).map_err(anyhow::Error::msg)?);
        }
        let batch_sizes = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&batch_sizes);
        let drained = queue.drain_ready_batched(|_| true, move |jobs| {
            seen.lock().unwrap().push(jobs.len());
            jobs.iter().map(|job| Ok(job.ids.iter().map(|&id| row_bytes(u64::from(id))).collect())).collect()
        });
        assert_eq!(drained, 3);
        assert_eq!(*batch_sizes.lock().unwrap(), vec![3],
            "one batch of all three owners, not three batches of one");
        for job in pending {
            assert!(job.reply.recv_timeout(Duration::from_secs(1)).is_ok(), "every job is completed");
        }
        Ok(())
    }

    /// The queue's published depth is the LIVE depth. A job
    /// whose submitter gave up on the queue wait is dropped by the drain's
    /// retain; the gauge must follow it even when no job is ready to post,
    /// because the fallback rig reads that gauge as the queue's occupancy.
    #[test]
    fn the_queue_depth_gauge_drops_abandoned_jobs_even_when_nothing_is_ready() -> Result<()> {
        let counters = EngramCounters::new();
        let config = config("even:2", Duration::from_secs(2), Duration::from_millis(1), 8, 992);
        let queue = EngramFetchQueue::new(&config, Arc::clone(&counters));
        // Two jobs in the queue: one whose submitter will give up, one live.
        // Both are enqueued BEFORE the give-up, because `enqueue`'s own retain
        // would otherwise drop the abandoned job and the drain's retain (the
        // path under test) would never see it.
        let abandoned = queue.enqueue(&[head_start(0, 0)], 1, 0)?;
        let _live = queue.enqueue(&[head_start(0, 23)], 1, 1)?;
        assert_eq!(counters.snapshot().queue_depth, 2, "both jobs are in the queue");
        // The first submitter gives up on the queue wait (nothing drains it).
        assert!(matches!(queue.wait(abandoned, Instant::now()), Err(EngramRemoteError::QueueWait)));
        // Nothing is ready: the drain drops the abandoned job and must publish the live depth.
        assert!(queue.try_pop_ready(|_| false).is_none());
        assert_eq!(counters.snapshot().queue_depth, 1,
            "the abandoned job is gone; the gauge must not keep counting it");
        Ok(())
    }

    /// Defect 4: the request-id base's comment states its real basis (wave ids
    /// are `v41_backbone_router.rs::next_request_id`, a sequence from 1) and
    /// cites only reply attribution that exists. At first replies were FIFO and the
    /// comment had to cite no demux; a later change added the request-id demux
    /// (`verbs.rs::demux_index`), so the comment must now name that function.
    #[test]
    fn the_request_id_base_comment_names_its_real_basis() {
        let source = include_str!("engram_lookahead.rs");
        let at = source.find("pub const ENGRAM_FETCH_REQUEST_ID_BASE").expect("the constant");
        let doc: Vec<&str> = source[..at].lines().rev().take_while(|line| line.trim_start().starts_with("///")).collect();
        let doc = doc.into_iter().rev().collect::<Vec<_>>().join("\n");
        assert!(doc.contains("demux_index"), "the comment must name the attribution that exists:\n{doc}");
        assert!(doc.contains("next_request_id"), "the comment must name the wave-id sequence it avoids:\n{doc}");
        assert!(ENGRAM_FETCH_REQUEST_ID_BASE > u64::MAX / 2);
    }
}
