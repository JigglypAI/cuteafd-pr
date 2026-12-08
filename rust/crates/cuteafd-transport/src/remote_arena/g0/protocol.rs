//! Bounded JSON-line TCP control protocol for RemoteArena G0 Spark responder <-> RTX initiator
//! QP+MR handshake, per-trial preparation/verification, counter capture, and clean shutdown.

use crate::remote_arena::counters::{PortCounterDelta, PortCounterSnapshot};
use crate::remote_arena::g0::payload::ByteVerifyReport;
use cuteafd_core::remote_arena::RemoteArenaAccounting;
use cuteafd_ffi::remote_arena::{CuteafdRemoteArenaCaps, CuteafdRemoteArenaQp, RemoteArenaOpcode};
use cuteafd_ffi::thp_arena::{SmapsVmaCheck, ThpAdmissionReport};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Duration;
use thiserror::Error;

/// Control protocol version for RemoteArena G0 harness handshakes.
pub const G0_PROTOCOL_VERSION: u32 = 1;
/// Maximum JSON control frame size (1 MiB, strictly bounded against runaway reads).
pub const MAX_CONTROL_FRAME_BYTES: usize = 1024 * 1024;

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("control socket I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("control frame JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("control frame exceeded {MAX_CONTROL_FRAME_BYTES} byte limit")]
    FrameTooLarge,
    #[error("control connection closed unexpectedly")]
    UnexpectedEof,
    #[error("control protocol version mismatch: expected {expected}, got {actual}")]
    VersionMismatch { expected: u32, actual: u32 },
    #[error("control session mismatch: expected `{expected}`, got `{actual}`")]
    SessionMismatch { expected: String, actual: String },
    #[error("control authentication failed")]
    Unauthorized,
    #[error("remote rank error: {0}")]
    RemoteError(String),
}

/// Constant-time authentication token verification using fixed-width SHA-256 digests so
/// neither byte-position nor length early-exit leaks timing information.
pub fn verify_auth_token(expected: &str, provided: Option<&str>) -> bool {
    let Some(provided) = provided else {
        return false;
    };
    let expected_hash = Sha256::digest(expected.as_bytes());
    let provided_hash = Sha256::digest(provided.as_bytes());
    let mut diff = 0u8;
    for (&a, &b) in expected_hash.iter().zip(provided_hash.iter()) {
        diff |= a ^ b;
    }
    std::hint::black_box(diff) == 0
}

/// Serializable wire form of `CuteafdRemoteArenaCaps`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireArenaCaps {
    pub max_qp_rd_atom: u32,
    pub max_qp_init_rd_atom: u32,
    pub max_qp_wr: u32,
    pub max_cqe: u32,
    pub active_mtu: u32,
    pub max_msg_sz: u32,
    pub max_mr_size: u64,
}

impl From<CuteafdRemoteArenaCaps> for WireArenaCaps {
    fn from(c: CuteafdRemoteArenaCaps) -> Self {
        Self {
            max_qp_rd_atom: c.max_qp_rd_atom,
            max_qp_init_rd_atom: c.max_qp_init_rd_atom,
            max_qp_wr: c.max_qp_wr,
            max_cqe: c.max_cqe,
            active_mtu: c.active_mtu,
            max_msg_sz: c.max_msg_sz,
            max_mr_size: c.max_mr_size,
        }
    }
}

/// Serializable wire form of `CuteafdRemoteArenaQp`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireQpDesc {
    pub qpn: u32,
    pub psn: u32,
    pub mtu: u32,
    pub cap: u32,
    pub gid: [u8; 16],
    pub lid: u16,
}

impl From<CuteafdRemoteArenaQp> for WireQpDesc {
    fn from(q: CuteafdRemoteArenaQp) -> Self {
        Self {
            qpn: q.qpn,
            psn: q.psn,
            mtu: q.mtu,
            cap: q.cap,
            gid: q.gid,
            lid: q.lid,
        }
    }
}

impl From<WireQpDesc> for CuteafdRemoteArenaQp {
    fn from(w: WireQpDesc) -> Self {
        Self {
            qpn: w.qpn,
            psn: w.psn,
            mtu: w.mtu,
            cap: w.cap,
            gid: w.gid,
            lid: w.lid,
            reserved: 0,
        }
    }
}

/// Serializable THP `/proc/self/smaps` verification snapshot for one Spark arena.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThpVerificationStats {
    pub verified_2mib_thp: bool,
    pub arena_bytes: u64,
    pub rss_kib: u64,
    pub anon_huge_kib: u64,
    pub kernel_page_kib: u64,
    pub mmu_page_kib: u64,
    pub nohuge_flag: bool,
    pub base_page_bytes: u64,
    pub registration_estimate_bytes: u64,
    pub accounting: RemoteArenaAccounting,
}

impl ThpVerificationStats {
    pub fn from_arena(
        arena_bytes: u64,
        smaps: SmapsVmaCheck,
        admission: ThpAdmissionReport,
        accounting: RemoteArenaAccounting,
    ) -> Self {
        let expected_kib = arena_bytes / 1024;
        let verified_2mib_thp =
            !smaps.nohuge_flag && smaps.rss_kib == expected_kib && smaps.anon_huge_kib == expected_kib;
        Self {
            verified_2mib_thp,
            arena_bytes,
            rss_kib: smaps.rss_kib,
            anon_huge_kib: smaps.anon_huge_kib,
            kernel_page_kib: smaps.kernel_page_kib,
            mmu_page_kib: smaps.mmu_page_kib,
            nohuge_flag: smaps.nohuge_flag,
            base_page_bytes: admission.base_page_bytes,
            registration_estimate_bytes: admission.registration_estimate_bytes,
            accounting,
        }
    }
}

/// Wire opcode tag for trial control messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireOp {
    Read,
    Write,
}

impl From<RemoteArenaOpcode> for WireOp {
    fn from(op: RemoteArenaOpcode) -> Self {
        match op {
            RemoteArenaOpcode::Read => Self::Read,
            RemoteArenaOpcode::Write => Self::Write,
        }
    }
}

/// Requests sent from the RTX initiator to one Spark responder over the TCP control socket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ControlRequest {
    /// Initial handshake requesting responder capabilities, MR rkey, THP stats, and QP descriptors.
    Hello {
        protocol_version: u32,
        session_id: String,
        expected_rank: usize,
        qps: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        auth_token: Option<String>,
    },
    /// Initiator's QP descriptors and negotiated read depth for transitioning responder QPs to RTS.
    Connect {
        session_id: String,
        set_name: String,
        initiator_qps: Vec<WireQpDesc>,
        negotiated_depth: u32,
    },
    /// Opens an auxiliary responder QP set (used for the Suite 4 RO=1 RDMA_READ fail-closed probe
    /// without disrupting the main timed QP set).
    CreateProbeSet {
        session_id: String,
        qps: u32,
    },
    /// Prepares arena slices (fill for READ, poison for WRITE) and snapshots BEFORE NIC counters.
    PrepareTrial {
        trial_id: String,
        op: WireOp,
        payload_bytes: usize,
        batch: usize,
        payload_seed: u64,
        index_seed: u64,
    },
    /// Snapshots AFTER NIC counters + CPU ns and verifies written bytes for WRITE trials.
    FinishTrial {
        trial_id: String,
        op: WireOp,
        payload_bytes: usize,
        batch: usize,
        payload_seed: u64,
        index_seed: u64,
    },
    /// Graceful teardown: destroy QP sets, deregister MR, release THP arena, close context, exit.
    Shutdown { session_id: String },
}

/// Responses sent from a Spark responder back to the RTX initiator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ControlResponse {
    HelloAck {
        protocol_version: u32,
        session_id: String,
        rank: usize,
        hostname: String,
        rdma_device: String,
        rdma_port: u32,
        gid_index: u32,
        caps: WireArenaCaps,
        arena_bytes: u64,
        rkey: u32,
        thp_stats: ThpVerificationStats,
        responder_qps: Vec<WireQpDesc>,
    },
    ProbeSetReady {
        session_id: String,
        responder_qps: Vec<WireQpDesc>,
    },
    Connected {
        session_id: String,
        set_name: String,
        negotiated_depth: u32,
    },
    Prepared {
        trial_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        counters_before: Option<PortCounterSnapshot>,
    },
    Finished {
        trial_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        counter_delta: Option<PortCounterDelta>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        write_verify: Option<ByteVerifyReport>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spark_cpu_ns: Option<u64>,
        spark_wall_ns: u64,
    },
    ShutdownAck { session_id: String },
    Error { message: String },
}

/// Writes one bounded newline-delimited JSON control message.
pub fn write_frame<T: Serialize>(stream: &mut TcpStream, msg: &T) -> Result<(), ProtocolError> {
    let mut encoded = serde_json::to_vec(msg)?;
    if encoded.len() + 1 > MAX_CONTROL_FRAME_BYTES {
        return Err(ProtocolError::FrameTooLarge);
    }
    encoded.push(b'\n');
    stream.write_all(&encoded)?;
    stream.flush()?;
    Ok(())
}

/// Reads one bounded newline-delimited JSON control message.
pub fn read_frame<T: for<'de> Deserialize<'de>>(
    reader: &mut BufReader<TcpStream>,
) -> Result<T, ProtocolError> {
    let mut buf = Vec::new();
    let max_plus_one = (MAX_CONTROL_FRAME_BYTES + 1) as u64;
    let mut limited = reader.take(max_plus_one);
    let n = limited.read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Err(ProtocolError::UnexpectedEof);
    }
    if buf.len() > MAX_CONTROL_FRAME_BYTES || !buf.ends_with(b"\n") {
        return Err(ProtocolError::FrameTooLarge);
    }
    Ok(serde_json::from_slice(&buf)?)
}

/// Configures TCP nodelay and read/write timeouts on a control stream.
pub fn configure_control_stream(stream: &TcpStream, timeout: Duration) -> Result<(), ProtocolError> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn control_frames_roundtrip_over_tcp_loopback() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            configure_control_stream(&sock, Duration::from_secs(5)).unwrap();
            let mut reader = BufReader::new(sock.try_clone().unwrap());
            let req: ControlRequest = read_frame(&mut reader).unwrap();
            assert!(matches!(req, ControlRequest::Hello { expected_rank: 2, .. }));
            write_frame(
                &mut sock,
                &ControlResponse::ShutdownAck {
                    session_id: "sess-1".into(),
                },
            )
            .unwrap();
        });

        let mut client = TcpStream::connect(addr).unwrap();
        configure_control_stream(&client, Duration::from_secs(5)).unwrap();
        let mut reader = BufReader::new(client.try_clone().unwrap());
        write_frame(
            &mut client,
            &ControlRequest::Hello {
                protocol_version: G0_PROTOCOL_VERSION,
                session_id: "sess-1".into(),
                expected_rank: 2,
                qps: 4,
                auth_token: Some("per-run-secret".into()),
            },
        )
        .unwrap();
        let resp: ControlResponse = read_frame(&mut reader).unwrap();
        assert_eq!(
            resp,
            ControlResponse::ShutdownAck {
                session_id: "sess-1".into(),
            }
        );
        server.join().unwrap();
    }

    #[test]
    fn verify_auth_token_matches_exact_secret_only() {
        assert!(verify_auth_token("s3cr3t-token", Some("s3cr3t-token")));
        assert!(!verify_auth_token("s3cr3t-token", None));
        assert!(!verify_auth_token("s3cr3t-token", Some("")));
        assert!(!verify_auth_token("s3cr3t-token", Some("s3cr3t-tokeN")));
        assert!(!verify_auth_token("s3cr3t-token", Some("s3cr3t-token-extra")));
    }
}
