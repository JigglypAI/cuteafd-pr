//! Startup transport contract for the reply-wire reference table (#573 PR5, R3 §6).
//!
//! Each Spark rank derives its canonical BF16 direction table `q[Ls][256][8192]` for the
//! Spark-served routed layers `first_served..first_served + Ls` and serves it once over a
//! `REMOTE_READ`-only RemoteArena (`remote-arena/reply-ref`). The coordinator reads every rank's
//! table into one pinned, device-mapped, rank-major host table `host[R][Ls][256][8192]`
//! (`reply-ref/q-host`): rank `r`'s slice is the contiguous extent at `r * table_bytes`.
//!
//! [`TableDigest`] travels in the RemoteArena `Ready` frame. The coordinator predicts every field
//! except `table_sha256` from its own admission and checkpoint view
//! ([`TableDigest::check_against_prediction`]), then hashes the landed slice in place
//! ([`TableDigest::verify_table_bytes`]). Any mismatch is fatal at startup.

use crate::memory_layout::{MemoryKind, Tag};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Wire version of the reply-ref startup transport (`RemoteArenaReady` digest + table layout).
pub const REPLY_REF_TRANSPORT_VERSION: u32 = 1;
/// Routed experts per layer in a reply-ref table.
pub const REPLY_REF_EXPERTS: usize = 256;
/// Hidden width of one direction row.
pub const REPLY_REF_HIDDEN: usize = 8192;
/// The only direction dtype (`q_dtype`).
pub const REPLY_REF_Q_DTYPE: &str = "bf16";
/// Bytes of one BF16 direction row (16 KiB).
pub const REPLY_REF_ROW_BYTES: usize = REPLY_REF_HIDDEN * 2;
/// Named owner of the coordinator's pinned, device-mapped rank-major host table.
pub const OWNER_REPLY_REF_Q_HOST: &str = "reply-ref/q-host";

/// Ledger tag of the coordinator host table (`reply-ref/q-host`, `MemoryKind::Tables`).
pub const fn reply_ref_q_host_owner_tag() -> Tag {
    Tag::new(MemoryKind::Tables, OWNER_REPLY_REF_Q_HOST)
}

/// Bytes of one rank's table: `layers * experts * hidden * 2` (BF16).
pub fn reply_ref_table_bytes(layers: usize, experts: usize, hidden: usize) -> Option<u64> {
    (layers as u64)
        .checked_mul(experts as u64)?
        .checked_mul(hidden as u64)?
        .checked_mul(2)
}

/// Lowercase hex sha256 of a landed table slice.
pub fn table_sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Typed refusals of a received or predicted [`TableDigest`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TableDigestError {
    #[error("reply-ref digest field `{field}` differs: predicted {predicted}, received {received}")]
    FieldMismatch {
        field: &'static str,
        predicted: String,
        received: String,
    },
    #[error("reply-ref digest is invalid: {detail}")]
    Invalid { detail: String },
    #[error("reply-ref table slice is {actual} B, digest binds {expected} B")]
    TableLength { expected: u64, actual: u64 },
    #[error("reply-ref table sha256 differs: digest {expected}, landed {actual}")]
    TableSha256 { expected: String, actual: String },
}

fn invalid(detail: impl Into<String>) -> TableDigestError {
    TableDigestError::Invalid {
        detail: detail.into(),
    }
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Identity and content digest of one Spark rank's reply-ref table, carried in the RemoteArena
/// `Ready` frame for `remote-arena/reply-ref`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableDigest {
    /// [`REPLY_REF_TRANSPORT_VERSION`].
    pub transport_version: u32,
    /// Version of the Spark-side `q` derivation.
    pub derivation_version: u32,
    /// Reply transform route that derived `q` (`mean` in PR5).
    pub mode: String,
    /// Minimum calibration rows a direction needs.
    pub min_rows: u32,
    /// Direction dtype, always [`REPLY_REF_Q_DTYPE`].
    pub q_dtype: String,
    /// sha256 of the reply-ref sidecar payload opened on the Spark.
    pub sidecar_sha256: String,
    pub source_repo: String,
    pub source_revision: String,
    /// Verified weight identity of the rank's down tensors (R3 §6).
    pub weight_identity: String,
    /// Identity mode (`content-addressed`, or `header-length-test` for tests and dev).
    pub identity_mode: String,
    pub rank: usize,
    pub world: usize,
    /// First Spark-served routed layer; the table covers `first_served..first_served + layers`.
    pub first_served: usize,
    /// Spark-served routed layers (`Ls`).
    pub layers: usize,
    pub experts: usize,
    pub hidden: usize,
    /// `RankUnits::fingerprint()` of every served layer, in layer order.
    pub rank_units_fingerprints: Vec<String>,
    /// Bytes of the rank's table (`layers * experts * hidden * 2`).
    pub table_bytes: u64,
    /// Lowercase hex sha256 of the table bytes.
    pub table_sha256: String,
}

impl TableDigest {
    /// Checks the digest's own geometry and encoding: BF16, 256 experts, 8192 hidden, one
    /// fingerprint per served layer, `table_bytes` matching the geometry, `rank < world`, and a
    /// lowercase hex `table_sha256` and `sidecar_sha256`.
    pub fn validate(&self) -> Result<(), TableDigestError> {
        if self.transport_version != REPLY_REF_TRANSPORT_VERSION {
            return Err(invalid(format!(
                "transport_version {} (this build speaks {REPLY_REF_TRANSPORT_VERSION})",
                self.transport_version
            )));
        }
        if self.q_dtype != REPLY_REF_Q_DTYPE {
            return Err(invalid(format!("q_dtype `{}` is not `{REPLY_REF_Q_DTYPE}`", self.q_dtype)));
        }
        if self.mode.is_empty() {
            return Err(invalid("mode is empty"));
        }
        if self.experts != REPLY_REF_EXPERTS || self.hidden != REPLY_REF_HIDDEN {
            return Err(invalid(format!(
                "geometry [{}][{}] is not [{REPLY_REF_EXPERTS}][{REPLY_REF_HIDDEN}]",
                self.experts, self.hidden
            )));
        }
        if self.layers == 0 {
            return Err(invalid("layers is 0"));
        }
        if self.world == 0 || self.rank >= self.world {
            return Err(invalid(format!("rank {} outside world {}", self.rank, self.world)));
        }
        if self.rank_units_fingerprints.len() != self.layers {
            return Err(invalid(format!(
                "{} rank_units_fingerprints for {} served layers",
                self.rank_units_fingerprints.len(),
                self.layers
            )));
        }
        let expected = reply_ref_table_bytes(self.layers, self.experts, self.hidden)
            .ok_or_else(|| invalid("table byte size overflows"))?;
        if self.table_bytes != expected {
            return Err(invalid(format!(
                "table_bytes {} differs from geometry {expected}",
                self.table_bytes
            )));
        }
        if !is_sha256_hex(&self.table_sha256) {
            return Err(invalid("table_sha256 is not 64 lowercase hex digits"));
        }
        if !is_sha256_hex(&self.sidecar_sha256) {
            return Err(invalid("sidecar_sha256 is not 64 lowercase hex digits"));
        }
        Ok(())
    }

    /// Compares every coordinator-predictable field of this received digest against `predicted`
    /// (everything except `table_sha256`, which [`Self::verify_table_bytes`] checks on the landed
    /// slice), after validating both. Returns the first differing field by name.
    pub fn check_against_prediction(&self, predicted: &TableDigest) -> Result<(), TableDigestError> {
        predicted.validate().map_err(|err| invalid(format!("predicted digest: {err}")))?;
        let Self {
            transport_version,
            derivation_version,
            mode,
            min_rows,
            q_dtype,
            sidecar_sha256,
            source_repo,
            source_revision,
            weight_identity,
            identity_mode,
            rank,
            world,
            first_served,
            layers,
            experts,
            hidden,
            rank_units_fingerprints,
            table_bytes,
            table_sha256: _,
        } = self;
        fn field<T: PartialEq + std::fmt::Debug>(
            name: &'static str,
            predicted: &T,
            received: &T,
        ) -> Result<(), TableDigestError> {
            if predicted == received {
                Ok(())
            } else {
                Err(TableDigestError::FieldMismatch {
                    field: name,
                    predicted: format!("{predicted:?}"),
                    received: format!("{received:?}"),
                })
            }
        }
        field("transport_version", &predicted.transport_version, transport_version)?;
        field("derivation_version", &predicted.derivation_version, derivation_version)?;
        field("mode", &predicted.mode, mode)?;
        field("min_rows", &predicted.min_rows, min_rows)?;
        field("q_dtype", &predicted.q_dtype, q_dtype)?;
        field("sidecar_sha256", &predicted.sidecar_sha256, sidecar_sha256)?;
        field("source_repo", &predicted.source_repo, source_repo)?;
        field("source_revision", &predicted.source_revision, source_revision)?;
        field("weight_identity", &predicted.weight_identity, weight_identity)?;
        field("identity_mode", &predicted.identity_mode, identity_mode)?;
        field("rank", &predicted.rank, rank)?;
        field("world", &predicted.world, world)?;
        field("first_served", &predicted.first_served, first_served)?;
        field("layers", &predicted.layers, layers)?;
        field("experts", &predicted.experts, experts)?;
        field("hidden", &predicted.hidden, hidden)?;
        if let Some(layer) = predicted
            .rank_units_fingerprints
            .iter()
            .zip(rank_units_fingerprints)
            .position(|(p, r)| p != r)
        {
            return Err(TableDigestError::FieldMismatch {
                field: "rank_units_fingerprints",
                predicted: format!(
                    "layer {} {}",
                    predicted.first_served + layer,
                    predicted.rank_units_fingerprints[layer]
                ),
                received: rank_units_fingerprints[layer].clone(),
            });
        }
        field("table_bytes", &predicted.table_bytes, table_bytes)?;
        self.validate()
    }

    /// Verifies a landed table slice: exact length `table_bytes` and sha256 `table_sha256`.
    pub fn verify_table_bytes(&self, bytes: &[u8]) -> Result<(), TableDigestError> {
        if bytes.len() as u64 != self.table_bytes {
            return Err(TableDigestError::TableLength {
                expected: self.table_bytes,
                actual: bytes.len() as u64,
            });
        }
        let actual = table_sha256_hex(bytes);
        if actual != self.table_sha256 {
            return Err(TableDigestError::TableSha256 {
                expected: self.table_sha256.clone(),
                actual,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(rank: usize, layers: usize, table: &[u8]) -> TableDigest {
        TableDigest {
            transport_version: REPLY_REF_TRANSPORT_VERSION,
            derivation_version: 1,
            mode: "mean".into(),
            min_rows: 64,
            q_dtype: REPLY_REF_Q_DTYPE.into(),
            sidecar_sha256: "ab".repeat(32),
            source_repo: "Amazon-FMR/Ergo".into(),
            source_revision: "0123456789abcdef0123456789abcdef01234567".into(),
            weight_identity: "cd".repeat(32),
            identity_mode: "content-addressed".into(),
            rank,
            world: 6,
            first_served: 1,
            layers,
            experts: REPLY_REF_EXPERTS,
            hidden: REPLY_REF_HIDDEN,
            rank_units_fingerprints: (0..layers).map(|l| format!("{:064x}", l + 1)).collect(),
            table_bytes: reply_ref_table_bytes(layers, REPLY_REF_EXPERTS, REPLY_REF_HIDDEN).unwrap(),
            table_sha256: table_sha256_hex(table),
        }
    }

    #[test]
    fn table_bytes_match_rfc_geometry() {
        // 63 Spark-served layers: 252 MiB per rank, 126 2 MiB stripes.
        let bytes = reply_ref_table_bytes(63, REPLY_REF_EXPERTS, REPLY_REF_HIDDEN).unwrap();
        assert_eq!(bytes, 252 << 20);
        assert_eq!(bytes % (2 << 20), 0);
        assert_eq!(REPLY_REF_ROW_BYTES, 16 << 10);
        assert_eq!(reply_ref_q_host_owner_tag(), Tag::new(MemoryKind::Tables, "reply-ref/q-host"));
    }

    #[test]
    fn valid_digest_matches_itself_and_its_table() {
        let table = vec![0x5au8; reply_ref_table_bytes(1, 256, 8192).unwrap() as usize];
        let d = digest(2, 1, &table);
        d.validate().unwrap();
        d.check_against_prediction(&d).unwrap();
        d.verify_table_bytes(&table).unwrap();
        // table_sha256 is never predicted.
        let mut predicted = d.clone();
        predicted.table_sha256 = "00".repeat(32);
        d.check_against_prediction(&predicted).unwrap();
        // Round-trips through the Ready frame JSON.
        let wire = serde_json::to_string(&d).unwrap();
        assert_eq!(serde_json::from_str::<TableDigest>(&wire).unwrap(), d);
    }

    #[test]
    fn every_predictable_field_mismatch_names_its_field() {
        let table = vec![1u8; 16];
        let predicted = digest(1, 2, &table);
        type Mutate = fn(&mut TableDigest);
        let cases: Vec<(&str, Mutate)> = vec![
            ("transport_version", |d| d.transport_version += 1),
            ("derivation_version", |d| d.derivation_version += 1),
            ("mode", |d| d.mode = "svd".into()),
            ("min_rows", |d| d.min_rows += 1),
            ("q_dtype", |d| d.q_dtype = "f32".into()),
            ("sidecar_sha256", |d| d.sidecar_sha256 = "ef".repeat(32)),
            ("source_repo", |d| d.source_repo = "other/repo".into()),
            ("source_revision", |d| d.source_revision = "main".into()),
            ("weight_identity", |d| d.weight_identity = "00".repeat(32)),
            ("identity_mode", |d| d.identity_mode = "header-length-test".into()),
            ("rank", |d| d.rank = 0),
            ("world", |d| d.world = 4),
            ("first_served", |d| d.first_served = 0),
            ("layers", |d| d.layers = 3),
            ("experts", |d| d.experts = 128),
            ("hidden", |d| d.hidden = 4096),
            ("rank_units_fingerprints", |d| d.rank_units_fingerprints[1] = "ff".repeat(32)),
            ("table_bytes", |d| d.table_bytes += 2 << 20),
        ];
        for (name, mutate) in cases {
            let mut received = predicted.clone();
            mutate(&mut received);
            match received.check_against_prediction(&predicted) {
                Err(TableDigestError::FieldMismatch { field, .. }) => assert_eq!(field, name),
                other => panic!("{name}: expected FieldMismatch, got {other:?}"),
            }
        }
        let mut received = predicted.clone();
        received.rank_units_fingerprints[1] = "ff".repeat(32);
        let err = received.check_against_prediction(&predicted).unwrap_err().to_string();
        assert!(err.contains("layer 2"), "{err}");
    }

    #[test]
    fn invalid_digests_and_landed_tables_are_refused() {
        let table = vec![7u8; reply_ref_table_bytes(1, 256, 8192).unwrap() as usize];
        let good = digest(0, 1, &table);
        type Mutate = fn(&mut TableDigest);
        let invalid_cases: Vec<Mutate> = vec![
            |d| d.q_dtype = "fp8".into(),
            |d| d.layers = 0,
            |d| d.rank = d.world,
            |d| {
                d.rank_units_fingerprints.pop();
            },
            |d| d.table_bytes -= 1,
            |d| d.table_sha256 = "AB".repeat(32),
            |d| d.sidecar_sha256 = "short".into(),
            |d| d.transport_version = 0,
            |d| d.mode.clear(),
        ];
        for mutate in invalid_cases {
            let mut d = good.clone();
            mutate(&mut d);
            assert!(matches!(d.validate(), Err(TableDigestError::Invalid { .. })), "{d:?}");
            // An invalid prediction is refused as well, never treated as a wildcard.
            assert!(good.check_against_prediction(&d).is_err());
        }
        let mut corrupt = table.clone();
        corrupt[12345] ^= 1;
        assert!(matches!(
            good.verify_table_bytes(&corrupt),
            Err(TableDigestError::TableSha256 { .. })
        ));
        assert!(matches!(
            good.verify_table_bytes(&table[1..]),
            Err(TableDigestError::TableLength { .. })
        ));
        // Unknown wire fields fail closed.
        let mut json = serde_json::to_value(&good).unwrap();
        json["extra"] = serde_json::json!(1);
        assert!(serde_json::from_value::<TableDigest>(json).is_err());
    }
}
