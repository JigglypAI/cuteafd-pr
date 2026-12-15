//! Multi-transfer credit table and per-QP posted-sequence FIFO (RFC #425 R2 §1, B3).
//!
//! Contracts enforced:
//! - `wr_id = (seq40 << 24) | op24` with `seq40` in `1..=(2^40 - 1)` and live-table check
//!   rejecting unknown, duplicate, wrong-QP, wrong-op24, or wrong-opcode completions.
//! - Drain marker `wr_id`s reserve `seq40 == 0` with bit 23 set (`DRAIN_MARKER_FLAG | qp_idx`),
//!   making them mathematically disjoint from every valid data `wr_id`.
//! - Each QP holds a posted-sequence FIFO; a SUCCESS CQE at sequence `s` retires every WR
//!   up to and including `s` in post order (RC in-order completion, covering both unsignaled
//!   WRITE chain prefixes and coalesced completions).
//! - Error/flush CQE handling NEVER inspects `wc.opcode` (RFC B3) and accepts unsignaled WRs.
//! - A drain marker flush retires every remaining entry in that QP's FIFO cleanly.

use crate::remote_arena::error::RemoteArenaError;
use cuteafd_ffi::remote_arena::{
    CuteafdRemoteArenaWc, RemoteArenaOpcode, CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
};
use std::collections::{HashMap, VecDeque};

/// Maximum valid 40-bit WR sequence (`(1 << 40) - 1`). `0` is reserved for drain markers.
pub const SEQ40_MAX: u64 = (1u64 << 40) - 1;
/// Maximum 24-bit transfer-local operation index (`(1 << 24) - 1`).
pub const OP24_MAX: u32 = (1u32 << 24) - 1;
const OP24_MASK: u64 = OP24_MAX as u64;
const DRAIN_MARKER_FLAG: u64 = 1u64 << 23;
const DRAIN_MARKER_QP_MASK: u64 = (1u64 << 23) - 1;

/// Unique identifier for one logical transfer submitted to a RemoteArena QP set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TransferId(pub u64);

/// Packs `(seq40, op24)` into a 64-bit RDMA `wr_id` (`(seq40 << 24) | op24`).
/// Rejects `seq40 == 0` (reserved for drain markers) and values exceeding 40/24 bits.
pub fn pack_wr_id(seq40: u64, op24: u32) -> Result<u64, RemoteArenaError> {
    if seq40 == 0 || seq40 > SEQ40_MAX {
        return Err(RemoteArenaError::InvalidArgument(format!(
            "wr_id seq40 {seq40} must be in 1..={SEQ40_MAX}"
        )));
    }
    if op24 > OP24_MAX {
        return Err(RemoteArenaError::InvalidArgument(format!(
            "wr_id op24 {op24} exceeds 24-bit limit {OP24_MAX}"
        )));
    }
    Ok((seq40 << 24) | u64::from(op24))
}

/// Unpacks a data `wr_id` into `(seq40, op24)`.
pub const fn unpack_wr_id(wr_id: u64) -> (u64, u32) {
    (wr_id >> 24, (wr_id & OP24_MASK) as u32)
}

/// Encodes the signaled 0-byte `ib_drain_sq` marker `wr_id` for QP `qp_idx`.
/// Disjoint from all data `wr_id`s because its top 40 bits (`seq40`) are zero.
pub fn drain_marker_wr_id(qp_idx: usize) -> u64 {
    debug_assert!((qp_idx as u64) <= DRAIN_MARKER_QP_MASK);
    DRAIN_MARKER_FLAG | ((qp_idx as u64) & DRAIN_MARKER_QP_MASK)
}

/// Returns `Some(qp_idx)` if `wr_id` is a drain marker encoded by [`drain_marker_wr_id`].
pub const fn parse_drain_marker_wr_id(wr_id: u64) -> Option<usize> {
    if (wr_id >> 24) == 0 && (wr_id & DRAIN_MARKER_FLAG) != 0 {
        Some((wr_id & DRAIN_MARKER_QP_MASK) as usize)
    } else {
        None
    }
}

/// Metadata for one WR that has actually entered the hardware SQ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostedWr {
    pub seq: u64,
    pub op24: u32,
    pub transfer_id: TransferId,
    pub opcode: RemoteArenaOpcode,
    pub bytes: u32,
    pub signaled: bool,
}

/// Summary of one retired WR returned by completion or drain retirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetiredWr {
    pub seq: u64,
    pub op24: u32,
    pub transfer_id: TransferId,
    pub opcode: RemoteArenaOpcode,
    pub bytes: u32,
}

#[derive(Debug, Clone, Copy)]
struct LiveEntry {
    qp_idx: usize,
    op24: u32,
    opcode: RemoteArenaOpcode,
    signaled: bool,
}

#[derive(Debug)]
struct QpFifo {
    qp_num: u32,
    fifo: VecDeque<PostedWr>,
    marker_posted: bool,
    marker_flushed: bool,
}

/// Outcome of processing a non-SUCCESS completion (error CQE, `WR_FLUSH_ERR`, or drain marker).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ErrorCqeOutcome {
    /// Drain marker for `qp_idx` flushed, retiring every remaining WR in its FIFO.
    MarkerFlushed {
        qp_idx: usize,
        flushed_wrs: Vec<RetiredWr>,
    },
    /// A data WR (possibly unsignaled, e.g. mid-WRITE-chain) completed with error/flush,
    /// retiring `0..=pos` in `qp_idx`'s FIFO.
    WrFailed {
        qp_idx: usize,
        failed_seq: u64,
        retired_wrs: Vec<RetiredWr>,
    },
    /// Error CQE referred to a sequence already retired (e.g. during drain after an earlier error).
    AlreadyRetired { wr_id: u64 },
}

/// Multi-transfer SQ credit table and per-QP posted-sequence FIFO for one RemoteArena QP set.
#[derive(Debug)]
pub struct CreditWindow {
    window_per_qp: usize,
    qps: Vec<QpFifo>,
    live_table: HashMap<u64, LiveEntry>,
    next_seq: u64,
    in_flight_wrs: usize,
    in_flight_write_bytes: usize,
    in_flight_read_bytes: usize,
}

impl CreditWindow {
    pub fn new(qp_nums: &[u32], window_per_qp: usize) -> Result<Self, RemoteArenaError> {
        if qp_nums.is_empty() {
            return Err(RemoteArenaError::InvalidArgument(
                "CreditWindow requires at least one QP".into(),
            ));
        }
        if window_per_qp == 0 {
            return Err(RemoteArenaError::InvalidArgument(
                "CreditWindow requires nonzero window_per_qp".into(),
            ));
        }
        let mut seen = std::collections::HashSet::with_capacity(qp_nums.len());
        let mut qps = Vec::with_capacity(qp_nums.len());
        for &qp_num in qp_nums {
            if !seen.insert(qp_num) {
                return Err(RemoteArenaError::InvalidArgument(format!(
                    "duplicate QP number {qp_num} in CreditWindow"
                )));
            }
            qps.push(QpFifo {
                qp_num,
                fifo: VecDeque::with_capacity(window_per_qp),
                marker_posted: false,
                marker_flushed: false,
            });
        }
        Ok(Self {
            window_per_qp,
            qps,
            live_table: HashMap::with_capacity(qp_nums.len().saturating_mul(window_per_qp)),
            next_seq: 1,
            in_flight_wrs: 0,
            in_flight_write_bytes: 0,
            in_flight_read_bytes: 0,
        })
    }

    pub fn num_qps(&self) -> usize {
        self.qps.len()
    }

    pub fn window_per_qp(&self) -> usize {
        self.window_per_qp
    }

    pub fn qp_in_flight(&self, qp_idx: usize) -> usize {
        self.qps.get(qp_idx).map_or(0, |q| q.fifo.len())
    }

    pub fn qp_available_credits(&self, qp_idx: usize) -> usize {
        self.qps
            .get(qp_idx)
            .map_or(0, |q| self.window_per_qp.saturating_sub(q.fifo.len()))
    }

    pub fn in_flight_wrs(&self) -> usize {
        self.in_flight_wrs
    }

    pub fn in_flight_write_bytes(&self) -> usize {
        self.in_flight_write_bytes
    }

    pub fn in_flight_read_bytes(&self) -> usize {
        self.in_flight_read_bytes
    }

    pub fn live_table_len(&self) -> usize {
        self.live_table.len()
    }

    pub fn contains_live_seq(&self, seq: u64) -> bool {
        self.live_table.contains_key(&seq)
    }

    /// Sets the next sequence cursor explicitly (for wrap-around testing).
    #[cfg(test)]
    pub(crate) fn set_next_seq_for_test(&mut self, seq: u64) {
        assert!(seq >= 1 && seq <= SEQ40_MAX);
        self.next_seq = seq;
    }

    /// Allocates `count` distinct 40-bit sequences guaranteed absent from `live_table`.
    /// Does not insert them until [`Self::record_posted`] commits the actually-posted prefix.
    pub fn reserve_sequences(&mut self, count: usize) -> Result<Vec<u64>, RemoteArenaError> {
        let mut seqs = Vec::with_capacity(count);
        for _ in 0..count {
            let mut candidate = self.next_seq;
            let mut probes = 0usize;
            let max_probes = self.live_table.len().saturating_add(count).saturating_add(1);
            loop {
                if candidate == 0 || candidate > SEQ40_MAX {
                    candidate = 1;
                }
                if !self.live_table.contains_key(&candidate) && !seqs.contains(&candidate) {
                    seqs.push(candidate);
                    self.next_seq = if candidate == SEQ40_MAX { 1 } else { candidate + 1 };
                    break;
                }
                probes += 1;
                if probes > max_probes {
                    return Err(RemoteArenaError::SequenceSpaceExhausted);
                }
                candidate = if candidate == SEQ40_MAX { 1 } else { candidate + 1 };
            }
        }
        Ok(seqs)
    }

    /// Records the exact prefix of WRs that entered `qp_idx`'s hardware SQ (including partial
    /// posts `0..posted`, RFC B3).
    pub fn record_posted(
        &mut self,
        qp_idx: usize,
        entries: &[PostedWr],
    ) -> Result<(), RemoteArenaError> {
        let qp = self.qps.get_mut(qp_idx).ok_or_else(|| {
            RemoteArenaError::InvalidArgument(format!("qp_idx {qp_idx} out of range"))
        })?;
        if qp.fifo.len() + entries.len() > self.window_per_qp {
            return Err(RemoteArenaError::ProtocolViolation {
                detail: format!(
                    "posting {} WRs on qp {qp_idx} exceeds window {} (in_flight={})",
                    entries.len(),
                    self.window_per_qp,
                    qp.fifo.len()
                ),
            });
        }
        for &entry in entries {
            if entry.seq == 0 || entry.seq > SEQ40_MAX || entry.op24 > OP24_MAX {
                return Err(RemoteArenaError::InvalidArgument(format!(
                    "invalid PostedWr seq={} op24={}",
                    entry.seq, entry.op24
                )));
            }
            if self.live_table.contains_key(&entry.seq) {
                return Err(RemoteArenaError::ProtocolViolation {
                    detail: format!("duplicate live sequence {}", entry.seq),
                });
            }
        }
        for &entry in entries {
            self.live_table.insert(
                entry.seq,
                LiveEntry {
                    qp_idx,
                    op24: entry.op24,
                    opcode: entry.opcode,
                    signaled: entry.signaled,
                },
            );
            qp.fifo.push_back(entry);
            self.in_flight_wrs += 1;
            match entry.opcode {
                RemoteArenaOpcode::Write => {
                    self.in_flight_write_bytes = self
                        .in_flight_write_bytes
                        .saturating_add(entry.bytes as usize);
                }
                RemoteArenaOpcode::Read => {
                    self.in_flight_read_bytes = self
                        .in_flight_read_bytes
                        .saturating_add(entry.bytes as usize);
                }
            }
        }
        Ok(())
    }

    /// Retires a SUCCESS CQE at sequence `s` on its QP, retiring EVERY WR `<= s` in that QP's
    /// posted-sequence FIFO (RFC §1 & B3: RC completes in order).
    ///
    /// Rejects unknown/duplicate `seq`, mismatched `op24`, mismatched `qp_num`, mismatched
    /// `opcode`, or drain-marker `wr_id`s.
    pub fn retire_success_cqe(
        &mut self,
        wc: &CuteafdRemoteArenaWc,
    ) -> Result<Vec<RetiredWr>, RemoteArenaError> {
        if wc.status != CUTEAFD_REMOTE_ARENA_WC_SUCCESS {
            return Err(RemoteArenaError::InvalidArgument(
                "retire_success_cqe called with non-SUCCESS completion".into(),
            ));
        }
        let (seq, op24) = unpack_wr_id(wc.wr_id);
        if seq == 0 {
            return Err(RemoteArenaError::ProtocolViolation {
                detail: format!(
                    "unexpected SUCCESS completion with reserved seq=0 (wr_id={:#x})",
                    wc.wr_id
                ),
            });
        }
        let live = *self.live_table.get(&seq).ok_or_else(|| {
            RemoteArenaError::ProtocolViolation {
                detail: format!(
                    "unknown or duplicate CQE seq={seq} op24={op24} (wr_id={:#x})",
                    wc.wr_id
                ),
            }
        })?;
        if live.op24 != op24 {
            return Err(RemoteArenaError::ProtocolViolation {
                detail: format!(
                    "CQE op24 mismatch for seq={seq}: expected {}, got {op24}",
                    live.op24
                ),
            });
        }
        let expected_qp_num = self.qps[live.qp_idx].qp_num;
        if wc.qp_num != expected_qp_num {
            return Err(RemoteArenaError::ProtocolViolation {
                detail: format!(
                    "CQE qp_num mismatch for seq={seq}: expected {expected_qp_num}, got {}",
                    wc.qp_num
                ),
            });
        }
        let wc_opcode = RemoteArenaOpcode::from_raw(wc.opcode).ok_or_else(|| {
            RemoteArenaError::ProtocolViolation {
                detail: format!("unknown SUCCESS CQE opcode {} for seq={seq}", wc.opcode),
            }
        })?;
        if wc_opcode != live.opcode {
            return Err(RemoteArenaError::ProtocolViolation {
                detail: format!(
                    "CQE opcode mismatch for seq={seq}: expected {:?}, got {:?}",
                    live.opcode, wc_opcode
                ),
            });
        }
        if !live.signaled {
            return Err(RemoteArenaError::ProtocolViolation {
                detail: format!(
                    "unexpected SUCCESS CQE for unsignaled WR seq={seq} on qp {}",
                    live.qp_idx
                ),
            });
        }

        let qp_idx = live.qp_idx;
        let pos = self.qps[qp_idx]
            .fifo
            .iter()
            .position(|entry| entry.seq == seq)
            .ok_or_else(|| RemoteArenaError::ProtocolViolation {
                detail: format!("live seq={seq} missing from qp {qp_idx} FIFO"),
            })?;

        Ok(self.drain_qp_prefix(qp_idx, pos + 1))
    }

    /// Marks that a 0-byte drain marker was posted on `qp_idx`.
    pub fn mark_drain_marker_posted(&mut self, qp_idx: usize) {
        if let Some(qp) = self.qps.get_mut(qp_idx) {
            qp.marker_posted = true;
        }
    }

    /// Returns whether every QP with a posted drain marker has received its marker flush CQE.
    pub fn all_posted_markers_flushed(&self) -> bool {
        self.qps
            .iter()
            .all(|qp| !qp.marker_posted || qp.marker_flushed)
    }

    pub fn pending_marker_count(&self) -> usize {
        self.qps
            .iter()
            .filter(|qp| qp.marker_posted && !qp.marker_flushed)
            .count()
    }

    /// Retires a non-SUCCESS completion (error CQE, `WR_FLUSH_ERR`, or drain marker flush).
    ///
    /// **RFC B3 invariant:** `wc.opcode` is NEVER inspected here because verbs leaves `wc.opcode`
    /// undefined whenever `wc.status != IBV_WC_SUCCESS`. Unsignaled WRs (e.g. mid-chain WRITE
    /// failure) are accepted and retire `0..=pos` in that QP's FIFO.
    pub fn retire_error_cqe(&mut self, wc: &CuteafdRemoteArenaWc) -> ErrorCqeOutcome {
        debug_assert_ne!(wc.status, CUTEAFD_REMOTE_ARENA_WC_SUCCESS);
        if let Some(qp_idx) = parse_drain_marker_wr_id(wc.wr_id) {
            if qp_idx < self.qps.len() {
                self.qps[qp_idx].marker_flushed = true;
                let count = self.qps[qp_idx].fifo.len();
                let flushed_wrs = self.drain_qp_prefix(qp_idx, count);
                return ErrorCqeOutcome::MarkerFlushed {
                    qp_idx,
                    flushed_wrs,
                };
            }
        }
        let (seq, _op24) = unpack_wr_id(wc.wr_id);
        let Some(&live) = self.live_table.get(&seq) else {
            return ErrorCqeOutcome::AlreadyRetired { wr_id: wc.wr_id };
        };
        let qp_idx = live.qp_idx;
        if let Some(pos) = self.qps[qp_idx].fifo.iter().position(|e| e.seq == seq) {
            let retired_wrs = self.drain_qp_prefix(qp_idx, pos + 1);
            ErrorCqeOutcome::WrFailed {
                qp_idx,
                failed_seq: seq,
                retired_wrs,
            }
        } else {
            self.live_table.remove(&seq);
            ErrorCqeOutcome::AlreadyRetired { wr_id: wc.wr_id }
        }
    }

    /// Retires every remaining entry across all QPs (used only when drain times out after
    /// exhausting the bounded wait, right before releasing holds and terminating).
    pub fn force_flush_all(&mut self) -> Vec<RetiredWr> {
        let mut all = Vec::with_capacity(self.in_flight_wrs);
        for qp_idx in 0..self.qps.len() {
            let len = self.qps[qp_idx].fifo.len();
            if len > 0 {
                all.extend(self.drain_qp_prefix(qp_idx, len));
            }
        }
        debug_assert!(self.live_table.is_empty());
        debug_assert_eq!(self.in_flight_wrs, 0);
        debug_assert_eq!(self.in_flight_write_bytes, 0);
        debug_assert_eq!(self.in_flight_read_bytes, 0);
        all
    }

    fn drain_qp_prefix(&mut self, qp_idx: usize, count: usize) -> Vec<RetiredWr> {
        let mut retired = Vec::with_capacity(count);
        for entry in self.qps[qp_idx].fifo.drain(..count) {
            let removed = self.live_table.remove(&entry.seq);
            debug_assert!(removed.is_some());
            self.in_flight_wrs = self.in_flight_wrs.saturating_sub(1);
            match entry.opcode {
                RemoteArenaOpcode::Write => {
                    self.in_flight_write_bytes = self
                        .in_flight_write_bytes
                        .saturating_sub(entry.bytes as usize);
                }
                RemoteArenaOpcode::Read => {
                    self.in_flight_read_bytes = self
                        .in_flight_read_bytes
                        .saturating_sub(entry.bytes as usize);
                }
            }
            retired.push(RetiredWr {
                seq: entry.seq,
                op24: entry.op24,
                transfer_id: entry.transfer_id,
                opcode: entry.opcode,
                bytes: entry.bytes,
            });
        }
        retired
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_ffi::remote_arena::{
        CUTEAFD_REMOTE_ARENA_OP_READ, CUTEAFD_REMOTE_ARENA_OP_WRITE,
        CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
    };

    #[test]
    fn wr_id_40_24_packing_and_drain_marker_disjointness() {
        let id = pack_wr_id(1, 0).unwrap();
        assert_eq!(unpack_wr_id(id), (1, 0));
        assert_eq!(parse_drain_marker_wr_id(id), None);

        let max = pack_wr_id(SEQ40_MAX, OP24_MAX).unwrap();
        assert_eq!(unpack_wr_id(max), (SEQ40_MAX, OP24_MAX));
        assert_eq!(parse_drain_marker_wr_id(max), None);

        // seq=0 is rejected for data WRs and strictly reserved for drain markers.
        assert!(pack_wr_id(0, 1).is_err());
        assert!(pack_wr_id(SEQ40_MAX + 1, 0).is_err());
        assert!(pack_wr_id(1, OP24_MAX + 1).is_err());

        for qp in 0..16 {
            let marker = drain_marker_wr_id(qp);
            assert_eq!(unpack_wr_id(marker).0, 0);
            assert_eq!(parse_drain_marker_wr_id(marker), Some(qp));
        }
    }

    #[test]
    fn sequence_wraparound_skips_live_entries_and_retires_in_fifo_order() {
        let mut win = CreditWindow::new(&[100], 8).unwrap();
        win.set_next_seq_for_test(SEQ40_MAX - 1);
        let seqs = win.reserve_sequences(4).unwrap();
        assert_eq!(seqs, vec![SEQ40_MAX - 1, SEQ40_MAX, 1, 2]);

        let entries: Vec<PostedWr> = seqs
            .iter()
            .enumerate()
            .map(|(i, &seq)| PostedWr {
                seq,
                op24: i as u32,
                transfer_id: TransferId(1),
                opcode: RemoteArenaOpcode::Write,
                bytes: 4096,
                signaled: i == 3,
            })
            .collect();
        win.record_posted(0, &entries).unwrap();
        assert_eq!(win.in_flight_wrs(), 4);
        assert_eq!(win.in_flight_write_bytes(), 4 * 4096);
        assert_eq!(win.live_table_len(), 4);

        // Success CQE at tail sequence `2` retires all 4 WRs (including SEQ40_MAX-1, SEQ40_MAX, 1, 2).
        let tail_wc = CuteafdRemoteArenaWc {
            wr_id: pack_wr_id(2, 3).unwrap(),
            status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
            opcode: CUTEAFD_REMOTE_ARENA_OP_WRITE,
            qp_num: 100,
            vendor_err: 0,
        };
        let retired = win.retire_success_cqe(&tail_wc).unwrap();
        assert_eq!(retired.len(), 4);
        assert_eq!(
            retired.iter().map(|r| r.seq).collect::<Vec<_>>(),
            vec![SEQ40_MAX - 1, SEQ40_MAX, 1, 2]
        );
        assert_eq!(win.in_flight_wrs(), 0);
        assert_eq!(win.in_flight_write_bytes(), 0);
        assert_eq!(win.live_table_len(), 0);

        // Replaying any already-retired sequence is rejected by live-table check.
        assert!(matches!(
            win.retire_success_cqe(&tail_wc),
            Err(RemoteArenaError::ProtocolViolation { .. })
        ));
    }

    #[test]
    fn live_table_rejects_wrong_op24_wrong_qp_wrong_opcode_and_unsignaled_success() {
        let mut win = CreditWindow::new(&[10, 20], 8).unwrap();
        let seqs = win.reserve_sequences(2).unwrap();
        win.record_posted(
            0,
            &[
                PostedWr {
                    seq: seqs[0],
                    op24: 7,
                    transfer_id: TransferId(1),
                    opcode: RemoteArenaOpcode::Write,
                    bytes: 1024,
                    signaled: false,
                },
                PostedWr {
                    seq: seqs[1],
                    op24: 8,
                    transfer_id: TransferId(1),
                    opcode: RemoteArenaOpcode::Write,
                    bytes: 1024,
                    signaled: true,
                },
            ],
        )
        .unwrap();

        // Unsignaled WR emitting SUCCESS CQE is rejected.
        let unsignaled_wc = CuteafdRemoteArenaWc {
            wr_id: pack_wr_id(seqs[0], 7).unwrap(),
            status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
            opcode: CUTEAFD_REMOTE_ARENA_OP_WRITE,
            qp_num: 10,
            vendor_err: 0,
        };
        assert!(matches!(
            win.retire_success_cqe(&unsignaled_wc),
            Err(RemoteArenaError::ProtocolViolation { .. })
        ));

        // Wrong op24 rejected.
        let wrong_op24 = CuteafdRemoteArenaWc {
            wr_id: pack_wr_id(seqs[1], 99).unwrap(),
            status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
            opcode: CUTEAFD_REMOTE_ARENA_OP_WRITE,
            qp_num: 10,
            vendor_err: 0,
        };
        assert!(matches!(
            win.retire_success_cqe(&wrong_op24),
            Err(RemoteArenaError::ProtocolViolation { .. })
        ));

        // Wrong QP num rejected.
        let wrong_qp = CuteafdRemoteArenaWc {
            wr_id: pack_wr_id(seqs[1], 8).unwrap(),
            status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
            opcode: CUTEAFD_REMOTE_ARENA_OP_WRITE,
            qp_num: 20,
            vendor_err: 0,
        };
        assert!(matches!(
            win.retire_success_cqe(&wrong_qp),
            Err(RemoteArenaError::ProtocolViolation { .. })
        ));

        // Wrong opcode on SUCCESS rejected.
        let wrong_op = CuteafdRemoteArenaWc {
            wr_id: pack_wr_id(seqs[1], 8).unwrap(),
            status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
            opcode: CUTEAFD_REMOTE_ARENA_OP_READ,
            qp_num: 10,
            vendor_err: 0,
        };
        assert!(matches!(
            win.retire_success_cqe(&wrong_op),
            Err(RemoteArenaError::ProtocolViolation { .. })
        ));

        // Exact error CQE with garbage opcode on unsignaled WR is accepted cleanly (RFC B3).
        let err_wc = CuteafdRemoteArenaWc {
            wr_id: pack_wr_id(seqs[0], 7).unwrap(),
            status: CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
            opcode: 0xdead_beef,
            qp_num: 10,
            vendor_err: 0x12,
        };
        assert!(matches!(
            win.retire_error_cqe(&err_wc),
            ErrorCqeOutcome::WrFailed {
                qp_idx: 0,
                failed_seq,
                ref retired_wrs,
            } if failed_seq == seqs[0] && retired_wrs.len() == 1
        ));
    }

    #[test]
    fn tracks_in_flight_read_bytes_separately_from_write_bytes() {
        let mut win = CreditWindow::new(&[10, 20], 8).unwrap();
        let seqs = win.reserve_sequences(3).unwrap();
        win.record_posted(
            0,
            &[
                PostedWr {
                    seq: seqs[0],
                    op24: 0,
                    transfer_id: TransferId(1),
                    opcode: RemoteArenaOpcode::Write,
                    bytes: 4096,
                    signaled: true,
                },
                PostedWr {
                    seq: seqs[1],
                    op24: 1,
                    transfer_id: TransferId(2),
                    opcode: RemoteArenaOpcode::Read,
                    bytes: 8192,
                    signaled: true,
                },
            ],
        )
        .unwrap();
        win.record_posted(
            1,
            &[PostedWr {
                seq: seqs[2],
                op24: 0,
                transfer_id: TransferId(3),
                opcode: RemoteArenaOpcode::Read,
                bytes: 16384,
                signaled: true,
            }],
        )
        .unwrap();
        assert_eq!(win.in_flight_write_bytes(), 4096);
        assert_eq!(win.in_flight_read_bytes(), 8192 + 16384);

        let wc_read_qp1 = CuteafdRemoteArenaWc {
            wr_id: pack_wr_id(seqs[2], 0).unwrap(),
            status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
            opcode: CUTEAFD_REMOTE_ARENA_OP_READ,
            qp_num: 20,
            vendor_err: 0,
        };
        win.retire_success_cqe(&wc_read_qp1).unwrap();
        assert_eq!(win.in_flight_write_bytes(), 4096);
        assert_eq!(win.in_flight_read_bytes(), 8192);

        let flushed = win.force_flush_all();
        assert_eq!(flushed.len(), 2);
        assert_eq!(win.in_flight_write_bytes(), 0);
        assert_eq!(win.in_flight_read_bytes(), 0);
    }
}
