//! Strictly opt-in CPU loopback/mock backend for exercising the real [`RemoteArenaEngine`]
//! end-to-end across all 4 G0 suites on hosts without RDMA/CUDA hardware (`--mock` mode).
//!
//! Enforces the same production FFI contracts as `native/shared/src/remote_arena.cc`:
//! - Single-opcode `1..=16` WR chains; every READ signaled; WRITE chains signal only the tail.
//! - Local region bounds checks and `max_msg_sz` checks.
//! - Fail-closed `RDMA_READ` rejection on `relaxed_read_source = true` (`RO=1`) regions
//!   (matching `remote_arena.cc:773`), triggering real `RemoteArenaEngine::fail_and_drain`.
//! - Real byte movement between shared initiator local buffers and per-rank remote arena buffers
//!   so exact poison + byte-by-byte + SHA-256 verification executes end-to-end.

use crate::remote_arena::engine::RemoteArenaBackend;
use crate::remote_arena::error::{BackendPostError, RemoteArenaError};
use cuteafd_core::remote_arena::REMOTE_ARENA_MAX_CHAIN;
use cuteafd_ffi::remote_arena::{
    CuteafdRemoteArenaOp, CuteafdRemoteArenaWc, RemoteArenaOpcode, CUTEAFD_REMOTE_ARENA_OP_READ,
    CUTEAFD_REMOTE_ARENA_OP_WRITE, CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
    CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

/// Shared in-memory local region owned by the mock initiator (representing either the host
/// landing buffer or the GPU dmabuf interior buffer).
#[derive(Debug, Clone)]
pub struct LoopbackLocalRegion {
    pub bytes: Arc<Mutex<Vec<u8>>>,
    pub local_write: bool,
    pub relaxed_read_source: bool,
    /// Optional test-only fault flag simulating data corruption during RO=1 DMA reads.
    pub inject_write_corruption: bool,
}

#[derive(Debug)]
struct LoopbackQp {
    qp_num: u32,
    errored: bool,
    marker_posted: bool,
}

/// Real-bytes loopback [`RemoteArenaBackend`] connected to one simulated Spark rank's arena.
pub struct LoopbackRemoteArenaBackend {
    qps: Vec<LoopbackQp>,
    window_per_qp: usize,
    max_msg_sz: u32,
    local_regions: Arc<Mutex<BTreeMap<u32, LoopbackLocalRegion>>>,
    remote_arena: Arc<Mutex<Vec<u8>>>,
    expected_rkey: u32,
    cq: VecDeque<CuteafdRemoteArenaWc>,
    destroyed: bool,
    drop_marker_flush: bool,
}

impl LoopbackRemoteArenaBackend {
    pub fn new(
        rank: usize,
        num_qps: usize,
        window_per_qp: usize,
        local_regions: Arc<Mutex<BTreeMap<u32, LoopbackLocalRegion>>>,
        remote_arena: Arc<Mutex<Vec<u8>>>,
        expected_rkey: u32,
    ) -> Self {
        let base_qpn = 0x1000u32 + (rank as u32).saturating_mul(64);
        let qps = (0..num_qps)
            .map(|i| LoopbackQp {
                qp_num: base_qpn + i as u32,
                errored: false,
                marker_posted: false,
            })
            .collect();
        Self {
            qps,
            window_per_qp,
            max_msg_sz: 64 * 1024 * 1024,
            local_regions,
            remote_arena,
            expected_rkey,
            cq: VecDeque::new(),
            destroyed: false,
            drop_marker_flush: false,
        }
    }

    pub fn set_drop_marker_flush(&mut self, drop: bool) {
        self.drop_marker_flush = drop;
    }

    pub fn is_destroyed(&self) -> bool {
        self.destroyed
    }
}

impl RemoteArenaBackend for LoopbackRemoteArenaBackend {
    fn num_qps(&self) -> usize {
        self.qps.len()
    }

    fn qp_nums(&self) -> Vec<u32> {
        self.qps.iter().map(|q| q.qp_num).collect()
    }

    fn window_per_qp(&self) -> usize {
        self.window_per_qp
    }

    fn max_msg_sz(&self) -> u32 {
        self.max_msg_sz
    }

    fn post(
        &mut self,
        qp_idx: usize,
        opcode: RemoteArenaOpcode,
        ops: &[CuteafdRemoteArenaOp],
    ) -> Result<u32, BackendPostError> {
        let requested = u32::try_from(ops.len()).unwrap_or(u32::MAX);
        if self.destroyed {
            return Err(BackendPostError {
                posted: 0,
                requested,
                detail: "loopback QP set already destroyed".into(),
            });
        }
        if ops.is_empty() || ops.len() > REMOTE_ARENA_MAX_CHAIN {
            return Err(BackendPostError {
                posted: 0,
                requested,
                detail: format!("chain length {} out of 1..={REMOTE_ARENA_MAX_CHAIN}", ops.len()),
            });
        }
        let Some(qp) = self.qps.get(qp_idx) else {
            return Err(BackendPostError {
                posted: 0,
                requested,
                detail: format!("qp_idx {qp_idx} out of range"),
            });
        };
        if qp.errored {
            return Err(BackendPostError {
                posted: 0,
                requested,
                detail: format!("qp {qp_idx} is in ERR state"),
            });
        }
        let qp_num = qp.qp_num;
        let is_write = opcode == RemoteArenaOpcode::Write;

        let regions_guard = self.local_regions.lock().unwrap_or_else(|e| e.into_inner());
        let mut remote_guard = self.remote_arena.lock().unwrap_or_else(|e| e.into_inner());

        // Validate every op before executing any copy (matches native pre-post validation loop).
        for op in ops {
            if op.rkey != self.expected_rkey {
                return Err(BackendPostError {
                    posted: 0,
                    requested,
                    detail: format!(
                        "remote rkey mismatch: expected {:#x}, got {:#x}",
                        self.expected_rkey, op.rkey
                    ),
                });
            }
            if op.bytes == 0 || op.bytes > self.max_msg_sz {
                return Err(BackendPostError {
                    posted: 0,
                    requested,
                    detail: "op bytes zero or exceeds max_msg_sz".into(),
                });
            }
            let Some(reg) = regions_guard.get(&op.local_region) else {
                return Err(BackendPostError {
                    posted: 0,
                    requested,
                    detail: format!("unregistered local_region {}", op.local_region),
                });
            };
            // Mirror `native/shared/src/remote_arena.cc:773`: RO=1 read-source regions refuse RDMA_READ!
            if !is_write && (reg.relaxed_read_source || !reg.local_write) {
                return Err(BackendPostError {
                    posted: 0,
                    requested,
                    detail:
                        "RemoteArena RDMA_READ landing requires a strict LOCAL_WRITE region (RO=0)"
                            .into(),
                });
            }
            let local_len = reg.bytes.lock().unwrap_or_else(|e| e.into_inner()).len();
            let local_end = (op.local_offset as usize).checked_add(op.bytes as usize);
            if local_end.is_none_or(|e| e > local_len) {
                return Err(BackendPostError {
                    posted: 0,
                    requested,
                    detail: "local slice out of bounds".into(),
                });
            }
            let remote_end = (op.remote_offset as usize).checked_add(op.bytes as usize);
            if remote_end.is_none_or(|e| e > remote_guard.len()) {
                return Err(BackendPostError {
                    posted: 0,
                    requested,
                    detail: "remote slice out of bounds".into(),
                });
            }
        }

        // Execute copies and emit RC completions (every READ signaled, WRITE tail-only signaled).
        for (idx, op) in ops.iter().enumerate() {
            let reg = regions_guard
                .get(&op.local_region)
                .expect("validated region");
            let mut local_guard = reg.bytes.lock().unwrap_or_else(|e| e.into_inner());
            let l_start = op.local_offset as usize;
            let l_end = l_start + op.bytes as usize;
            let r_start = op.remote_offset as usize;
            let r_end = r_start + op.bytes as usize;
            if is_write {
                remote_guard[r_start..r_end].copy_from_slice(&local_guard[l_start..l_end]);
                if reg.inject_write_corruption && idx == 0 && r_end > r_start {
                    remote_guard[r_start] ^= 0x01;
                }
            } else {
                local_guard[l_start..l_end].copy_from_slice(&remote_guard[r_start..r_end]);
            }
            let signaled = !is_write || (idx + 1 == ops.len());
            if signaled {
                self.cq.push_back(CuteafdRemoteArenaWc {
                    wr_id: op.wr_id,
                    status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
                    opcode: if is_write {
                        CUTEAFD_REMOTE_ARENA_OP_WRITE
                    } else {
                        CUTEAFD_REMOTE_ARENA_OP_READ
                    },
                    qp_num,
                    vendor_err: 0,
                });
            }
        }

        Ok(requested)
    }

    fn poll(&mut self, out: &mut [CuteafdRemoteArenaWc]) -> Result<usize, RemoteArenaError> {
        if self.destroyed {
            return Err(RemoteArenaError::Backend(
                "loopback QP set already destroyed".into(),
            ));
        }
        let mut count = 0usize;
        while count < out.len() {
            let Some(wc) = self.cq.pop_front() else {
                break;
            };
            out[count] = wc;
            count += 1;
        }
        Ok(count)
    }

    fn drain_qp(&mut self, qp_idx: usize, marker_wr_id: u64) -> Result<(), RemoteArenaError> {
        if self.destroyed {
            return Err(RemoteArenaError::Backend(
                "loopback QP set already destroyed".into(),
            ));
        }
        let qp = self.qps.get_mut(qp_idx).ok_or_else(|| {
            RemoteArenaError::InvalidArgument(format!("qp_idx {qp_idx} out of range"))
        })?;
        if qp.marker_posted {
            return Err(RemoteArenaError::InvalidArgument(format!(
                "drain marker already posted on qp {qp_idx}"
            )));
        }
        qp.errored = true;
        qp.marker_posted = true;
        if !self.drop_marker_flush {
            self.cq.push_back(CuteafdRemoteArenaWc {
                wr_id: marker_wr_id,
                status: CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
                opcode: 0,
                qp_num: qp.qp_num,
                vendor_err: 0,
            });
        }
        Ok(())
    }

    fn destroy_set(&mut self) -> Result<(), RemoteArenaError> {
        self.destroyed = true;
        self.cq.clear();
        Ok(())
    }
}
