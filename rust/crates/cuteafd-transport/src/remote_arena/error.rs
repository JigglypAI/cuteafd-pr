//! Typed errors for the RemoteArena verbs engine and lifecycle (RFC #425 R2).

use crate::remote_arena::window::TransferId;
use cuteafd_ffi::thp_arena::ThpArenaError;
use thiserror::Error;

/// Error returned by `RemoteArenaBackend::post`, carrying the exact `posted` prefix
/// count that entered the hardware SQ before `bad_wr` (RFC B3).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("RemoteArena post failed after {posted}/{requested} WRs: {detail}")]
pub struct BackendPostError {
    pub posted: u32,
    pub requested: u32,
    pub detail: String,
}

/// Typed domain errors inside the RemoteArena verbs engine and two-phase lifecycle.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RemoteArenaError {
    #[error("invalid RemoteArena argument: {0}")]
    InvalidArgument(String),
    #[error("RemoteArena QP set is permanently terminal after drain: {reason}")]
    Terminal { reason: String },
    #[error("unknown RemoteArena transfer {0:?}")]
    UnknownTransfer(TransferId),
    #[error("RemoteArena transfer {transfer_id:?} failed: {reason}")]
    TransferFailed {
        transfer_id: TransferId,
        reason: String,
    },
    #[error("RemoteArena {operation} timed out after {timeout_ms} ms")]
    Timeout {
        operation: &'static str,
        timeout_ms: u64,
    },
    #[error("RemoteArena 40-bit sequence space exhausted against live credit table")]
    SequenceSpaceExhausted,
    #[error("RemoteArena completion protocol violation: {detail}")]
    ProtocolViolation { detail: String },
    #[error(
        "RemoteArena work completion error on qp_num={qp_num} wr_id={wr_id:#x} status={status} vendor_err={vendor_err:#x}"
    )]
    CompletionError {
        qp_num: u32,
        wr_id: u64,
        status: u32,
        vendor_err: u32,
    },
    #[error("RemoteArena post on qp {qp_idx} failed after posting {posted}/{requested} WRs: {detail}")]
    PostFailed {
        qp_idx: usize,
        posted: u32,
        requested: u32,
        detail: String,
    },
    #[error(
        "RemoteArena ib_drain_sq incomplete ({pending_markers} QP markers unflushed, {failed_drain_qps} QPs failed drain_qp): {detail}"
    )]
    DrainIncomplete {
        pending_markers: usize,
        failed_drain_qps: usize,
        detail: String,
    },
    #[error("RemoteArena backend error: {0}")]
    Backend(String),
    #[error("RemoteArena MR deregistration failed (backing retained to preserve DMA safety): {detail}")]
    DeregisterFailed { detail: String },
    #[error(transparent)]
    Thp(#[from] ThpArenaError),
}
