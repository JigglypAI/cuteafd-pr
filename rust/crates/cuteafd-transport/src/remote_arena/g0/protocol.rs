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

/// Domain separation prefix for the one-shot G0 control-channel `Hello` HMAC-SHA256 proof.
pub const G0_HELLO_AUTH_DOMAIN: &[u8] = b"cuteafd-g0-hello-v1:";

const SHA256_BLOCK_BYTES: usize = 64;

/// Standard RFC 2104 HMAC-SHA256 implemented over `sha2::Sha256`.
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut block_key = [0u8; SHA256_BLOCK_BYTES];
    if key.len() > SHA256_BLOCK_BYTES {
        let digest = Sha256::digest(key);
        block_key[..32].copy_from_slice(&digest);
    } else {
        block_key[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; SHA256_BLOCK_BYTES];
    let mut opad = [0x5cu8; SHA256_BLOCK_BYTES];
    for i in 0..SHA256_BLOCK_BYTES {
        ipad[i] ^= block_key[i];
        opad[i] ^= block_key[i];
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let outer_hash = outer.finalize();

    let mut out = [0u8; 32];
    out.copy_from_slice(&outer_hash);
    out
}

/// Encodes arbitrary bytes as lowercase hexadecimal.
pub fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Decodes an exact 64-character hexadecimal string into 32 raw bytes.
pub fn decode_hex_32(hex: &str) -> Option<[u8; 32]> {
    let raw = hex.as_bytes();
    if raw.len() != 64 {
        return None;
    }
    fn nibble(b: u8) -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = nibble(raw[2 * i])?;
        let lo = nibble(raw[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

/// Generates a fresh 32-byte random per-connection server challenge nonce from `/dev/urandom`.
pub fn generate_challenge_nonce() -> Result<[u8; 32], ProtocolError> {
    let mut nonce = [0u8; 32];
    let mut urandom = std::fs::File::open("/dev/urandom")?;
    urandom.read_exact(&mut nonce)?;
    Ok(nonce)
}

fn hello_auth_message(challenge_nonce: &[u8; 32], session_id: &str, expected_rank: usize) -> Vec<u8> {
    let rank_str = expected_rank.to_string();
    let mut msg = Vec::with_capacity(
        G0_HELLO_AUTH_DOMAIN.len() + challenge_nonce.len() + 1 + session_id.len() + 1 + rank_str.len(),
    );
    msg.extend_from_slice(G0_HELLO_AUTH_DOMAIN);
    msg.extend_from_slice(challenge_nonce);
    msg.push(b':');
    msg.extend_from_slice(session_id.as_bytes());
    msg.push(b':');
    msg.extend_from_slice(rank_str.as_bytes());
    msg
}

fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    std::hint::black_box(diff) == 0
}

/// Computes the hex-encoded one-shot HMAC-SHA256 `Hello` authentication proof binding `auth_token`
/// to the server's fresh random 32-byte `challenge_nonce`, `session_id`, and `expected_rank`.
/// The raw `auth_token` is never transmitted on the wire.
pub fn compute_hello_auth_proof(
    auth_token: &str,
    challenge_nonce: &[u8; 32],
    session_id: &str,
    expected_rank: usize,
) -> String {
    let msg = hello_auth_message(challenge_nonce, session_id, expected_rank);
    encode_hex(&hmac_sha256(auth_token.as_bytes(), &msg))
}

/// Constant-time verification of a client's hex-encoded HMAC-SHA256 `Hello` proof against the
/// server's freshly generated per-connection 32-byte `challenge_nonce`.
pub fn verify_hello_auth_proof(
    expected_auth_token: &str,
    challenge_nonce: &[u8; 32],
    session_id: &str,
    expected_rank: usize,
    provided_proof_hex: Option<&str>,
) -> bool {
    let Some(provided_hex) = provided_proof_hex else {
        return false;
    };
    let Some(provided_mac) = decode_hex_32(provided_hex) else {
        return false;
    };
    let msg = hello_auth_message(challenge_nonce, session_id, expected_rank);
    let expected_mac = hmac_sha256(expected_auth_token.as_bytes(), &msg);
    constant_time_eq_32(&expected_mac, &provided_mac)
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
    /// Carries an HMAC-SHA256 `auth_proof` derived from the server's one-shot `Challenge` nonce
    /// rather than ever transmitting the raw bearer token.
    Hello {
        protocol_version: u32,
        session_id: String,
        expected_rank: usize,
        qps: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        auth_proof: Option<String>,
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
    /// One-shot per-connection server challenge sent immediately after TCP accept so the
    /// initiator proves possession of `auth_token` via HMAC-SHA256 without sending it on the wire.
    Challenge {
        protocol_version: u32,
        challenge_nonce_hex: String,
    },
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
        let nonce = generate_challenge_nonce().unwrap();
        let nonce_hex = encode_hex(&nonce);
        let secret = "per-run-secret";

        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            configure_control_stream(&sock, Duration::from_secs(5)).unwrap();
            let mut reader = BufReader::new(sock.try_clone().unwrap());
            write_frame(
                &mut sock,
                &ControlResponse::Challenge {
                    protocol_version: G0_PROTOCOL_VERSION,
                    challenge_nonce_hex: nonce_hex,
                },
            )
            .unwrap();
            let req: ControlRequest = read_frame(&mut reader).unwrap();
            match req {
                ControlRequest::Hello {
                    expected_rank,
                    session_id,
                    auth_proof,
                    ..
                } => {
                    assert_eq!(expected_rank, 2);
                    assert!(verify_hello_auth_proof(
                        secret,
                        &nonce,
                        &session_id,
                        expected_rank,
                        auth_proof.as_deref(),
                    ));
                }
                other => panic!("expected Hello, got {other:?}"),
            }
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
        let challenge: ControlResponse = read_frame(&mut reader).unwrap();
        let rx_nonce = match challenge {
            ControlResponse::Challenge {
                protocol_version,
                challenge_nonce_hex,
            } => {
                assert_eq!(protocol_version, G0_PROTOCOL_VERSION);
                decode_hex_32(&challenge_nonce_hex).unwrap()
            }
            other => panic!("expected Challenge, got {other:?}"),
        };
        let proof = compute_hello_auth_proof(secret, &rx_nonce, "sess-1", 2);
        assert_ne!(proof, secret);
        write_frame(
            &mut client,
            &ControlRequest::Hello {
                protocol_version: G0_PROTOCOL_VERSION,
                session_id: "sess-1".into(),
                expected_rank: 2,
                qps: 4,
                auth_proof: Some(proof),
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
    fn hmac_sha256_matches_rfc4231_test_vectors() {
        // RFC 4231 Test Case 1: 20-byte key of 0x0b, data = "Hi There".
        let tc1 = hmac_sha256(&[0x0b; 20], b"Hi There");
        assert_eq!(
            encode_hex(&tc1),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );

        // RFC 4231 Test Case 2: key = "Jefe", data = "what do ya want for nothing?".
        let tc2 = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            encode_hex(&tc2),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );

        // RFC 4231 Test Case 6: key > 64-byte SHA-256 block size (131 bytes of 0xaa).
        let tc6 = hmac_sha256(
            &[0xaa; 131],
            b"Test Using Larger Than Block-Size Key - Hash Key First",
        );
        assert_eq!(
            encode_hex(&tc6),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn hello_auth_proof_verifies_exact_binding_and_rejects_replay_across_nonces() {
        let secret = "s3cr3t-token-0123456789abcdef";
        let nonce_a = generate_challenge_nonce().unwrap();
        let nonce_b = generate_challenge_nonce().unwrap();
        assert_ne!(nonce_a, [0u8; 32]);
        assert_ne!(nonce_a, nonce_b);

        let proof_a = compute_hello_auth_proof(secret, &nonce_a, "sess-alpha", 3);
        assert_eq!(proof_a.len(), 64);
        assert!(!proof_a.contains(secret));

        // Exact match succeeds.
        assert!(verify_hello_auth_proof(
            secret,
            &nonce_a,
            "sess-alpha",
            3,
            Some(&proof_a)
        ));
        // Replay on a different challenge nonce MUST fail.
        assert!(!verify_hello_auth_proof(
            secret,
            &nonce_b,
            "sess-alpha",
            3,
            Some(&proof_a)
        ));
        // Binding to session_id, rank, and secret MUST all be enforced.
        assert!(!verify_hello_auth_proof(
            secret,
            &nonce_a,
            "sess-beta",
            3,
            Some(&proof_a)
        ));
        assert!(!verify_hello_auth_proof(
            secret,
            &nonce_a,
            "sess-alpha",
            4,
            Some(&proof_a)
        ));
        assert!(!verify_hello_auth_proof(
            "wrong-secret",
            &nonce_a,
            "sess-alpha",
            3,
            Some(&proof_a)
        ));
        // Missing, raw-token, truncated, or non-hex proofs MUST fail.
        assert!(!verify_hello_auth_proof(secret, &nonce_a, "sess-alpha", 3, None));
        assert!(!verify_hello_auth_proof(secret, &nonce_a, "sess-alpha", 3, Some("")));
        assert!(!verify_hello_auth_proof(
            secret,
            &nonce_a,
            "sess-alpha",
            3,
            Some(secret)
        ));
        assert!(!verify_hello_auth_proof(
            secret,
            &nonce_a,
            "sess-alpha",
            3,
            Some(&proof_a[..62])
        ));
        assert!(!verify_hello_auth_proof(
            secret,
            &nonce_a,
            "sess-alpha",
            3,
            Some(&format!("{}zz", &proof_a[..62]))
        ));
    }
}
