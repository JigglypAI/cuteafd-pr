//! Native EXLR8 v4 Kimi K3.1 loader: manifest validation, direct `dense/` BF16
//! inventory, and `SharedPmulK2Layout` packed weight layout.
//!
//! Zero repack, zero side files, zero persistent dequantized caches. Dense BF16
//! matrices map directly onto Kimi K3.1's standard HF logical names pointing at
//! the `.bf16` payload offsets in `dense/exlr8-vocab.safetensors` and
//! `dense/exlr8-dense-000..092.safetensors`, while routed K1.5 and shared K2
//! experts stay in their native `pmul1x-f16` packed representations.

use crate::{
    catalog::MAX_JSON_BYTES,
    plan::checkpoint::{unique_map, Checkpoint, CheckpointTensor, CheckpointView},
    SafetensorsTensorMetadata,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{Read, Seek, SeekFrom},
    ops::Range,
    path::{Path, PathBuf},
};

pub const FORMAT: &str = "exlr8-v4";
pub const SCHEME: &str = "exlr8-trellis-v4";
pub const MODEL: &str = "KimiK31ForConditionalGeneration";
pub const MANIFEST_FORMAT: &str = "exlr8-v4-manifest";
pub const SHARED_PMUL_FORMAT: &str = "exlr8-v4/k2/pmul1x-f16";
pub const TENSOR_PREFIX: &str = "language_model.model.layers.";
pub const LAYERS: usize = 93;
pub const FIRST_MOE_LAYER: usize = 1;
pub const MOE_LAYERS: usize = 92;
pub const DATA_START: u64 = 65_536;
pub const RECORD_CODE_BF16: i64 = 6;
pub const RECORD_SIDE_REPLICATED: i64 = 0;

pub const SHARED_HIDDEN: usize = cuteafd_ffi::pmul_k2::HIDDEN;
pub const SHARED_INTERMEDIATE: usize = cuteafd_ffi::pmul_k2::INTERMEDIATE;
pub const SHARED_UNITS: usize = cuteafd_ffi::pmul_k2::UNITS;
pub const SHARED_UNIT_BYTES: usize = cuteafd_ffi::pmul_k2::UNIT_BYTES;
pub const SHARED_PROJECTION_BYTES: u64 = (SHARED_UNITS * SHARED_UNIT_BYTES) as u64;
pub const SHARED_SIGN_BYTES: usize = cuteafd_ffi::pmul_k2::SIGN_BYTES;
pub const SHARED_BLOCK_SCALE_BYTES: usize = cuteafd_ffi::pmul_k2::BLOCK_SCALE_BYTES;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct V4ManifestIdentity {
    pub name: String,
    pub sha256: String,
    pub source: String,
}

#[derive(Deserialize)]
struct RawHeader {
    #[serde(rename = "__metadata__", default)]
    metadata: BTreeMap<String, String>,
    #[serde(flatten, deserialize_with = "unique_map")]
    tensors: BTreeMap<String, RawTensor>,
}

#[derive(Deserialize)]
struct RawTensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MatrixMeta {
    format: String,
    side: String,
    solve: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct V4Manifest {
    format: String,
    name: String,
    version: String,
    source: String,
    requires: V4Requires,
    layers: BTreeMap<String, V4LayerSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct V4Requires {
    trellis: Vec<String>,
    stores: Vec<String>,
    mixing: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct V4LayerSpec {
    gate: Vec<Vec<f64>>,
    up: Vec<Vec<f64>>,
    down: Vec<f64>,
    shared: V4SharedSpec,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct V4SharedSpec {
    gate: Vec<f64>,
    up: Vec<f64>,
    down: f64,
}

struct OpenedSafetensors {
    header: RawHeader,
    data_start: u64,
    payload_len: u64,
    file_len: u64,
    file: File,
}

impl OpenedSafetensors {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let file_len = file.metadata()?.len();
        let mut prefix = [0u8; 8];
        file.read_exact(&mut prefix)?;
        let header_len = u64::from_le_bytes(prefix);
        ensure!(
            (2..=64 << 20).contains(&header_len),
            "{}: invalid safetensors header size {header_len}",
            path.display()
        );
        let data_start = header_len.checked_add(8).context("header size overflow")?;
        let payload_len = file_len
            .checked_sub(data_start)
            .with_context(|| format!("{}: truncated safetensors payload", path.display()))?;
        let mut bytes = vec![0u8; usize::try_from(header_len)?];
        file.read_exact(&mut bytes)?;
        let header: RawHeader = serde_json::from_slice(&bytes)
            .with_context(|| format!("decoding safetensors header {}", path.display()))?;
        Ok(Self {
            header,
            data_start,
            payload_len,
            file_len,
            file,
        })
    }

    fn read_range(&mut self, start: u64, end: u64) -> Result<Vec<u8>> {
        ensure!(start <= end && end <= self.payload_len, "safetensors read outside payload");
        let len = usize::try_from(end - start)?;
        self.file.seek(SeekFrom::Start(self.data_start + start))?;
        let mut buf = vec![0u8; len];
        self.file.read_exact(&mut buf)?;
        Ok(buf)
    }
}

fn parse_dtype(dtype: &str) -> Result<DType> {
    match dtype {
        "BF16" => Ok(DType::Bf16),
        "F16" => Ok(DType::F16),
        "F32" => Ok(DType::F32),
        "F8_E4M3" => Ok(DType::F8E4M3),
        "U8" => Ok(DType::U8),
        "I8" => Ok(DType::I8),
        "I16" => Ok(DType::I16),
        "I32" => Ok(DType::I32),
        "I64" => Ok(DType::I64),
        "U64" => Ok(DType::Unknown("U64".to_owned())),
        other => anyhow::bail!("unsupported EXLR8 v4 safetensors dtype {other:?}"),
    }
}

fn dtype_bytes(dtype: &DType) -> Result<u64> {
    match dtype {
        DType::U8 | DType::I8 | DType::F8E4M3 => Ok(1),
        DType::Bf16 | DType::F16 | DType::I16 => Ok(2),
        DType::F32 | DType::I32 => Ok(4),
        DType::I64 => Ok(8),
        DType::Unknown(tag) if tag == "U64" => Ok(8),
        other => anyhow::bail!("unsupported EXLR8 v4 element size for {other:?}"),
    }
}

fn check_tensor_extent(name: &str, raw: &RawTensor, payload_len: u64) -> Result<(DType, u64)> {
    let dtype = parse_dtype(&raw.dtype)?;
    let elem = dtype_bytes(&dtype)?;
    let expected = raw
        .shape
        .iter()
        .try_fold(elem, |acc, &dim| acc.checked_mul(u64::try_from(dim).ok()?))
        .with_context(|| format!("{name}: tensor byte length overflow"))?;
    let [start, end] = raw.data_offsets;
    ensure!(
        start.checked_add(expected) == Some(end) && end <= payload_len,
        "{name}: invalid safetensors extent [{start}, {end}) for {:?} {:?} (payload {payload_len})",
        dtype,
        raw.shape
    );
    Ok((dtype, expected))
}

fn check_non_overlapping(tensors: &BTreeMap<String, RawTensor>, payload_len: u64) -> Result<()> {
    let mut ranges: Vec<(u64, u64, &str)> = tensors
        .iter()
        .map(|(name, raw)| (raw.data_offsets[0], raw.data_offsets[1], name.as_str()))
        .collect();
    ranges.sort_unstable_by_key(|&(start, end, _)| (start, end));
    let mut cursor = 0u64;
    for (start, end, name) in ranges {
        ensure!(
            start >= cursor && end <= payload_len,
            "EXLR8 v4 safetensors extent overlap or truncation at {name}: [{start}, {end}) vs cursor {cursor}"
        );
        cursor = end;
    }
    Ok(())
}

/// Returns `true` when `snapshot` is a native EXLR8 v4 Kimi K3.1 checkpoint
/// (`experts/exlr8-layer-*.index.safetensors` with `format == "exlr8-v4"`,
/// `scheme == "exlr8-trellis-v4"`, `model == "KimiK31ForConditionalGeneration"`).
pub fn recognizes(snapshot: &Path) -> Result<bool> {
    let experts = snapshot.join("experts");
    if !experts.is_dir() {
        return Ok(false);
    }
    let mut candidates = Vec::new();
    for entry in std::fs::read_dir(&experts)? {
        let entry = entry?;
        let name = entry.file_name();
        let text = name.to_string_lossy();
        if text.starts_with("exlr8-layer-") && text.ends_with(".index.safetensors") {
            candidates.push(entry.path());
        }
    }
    candidates.sort();
    let Some(first) = candidates.first() else {
        return Ok(false);
    };
    let shard = OpenedSafetensors::open(first)?;
    let meta = &shard.header.metadata;
    Ok(meta.get("format").map(String::as_str) == Some(FORMAT)
        && meta.get("scheme").map(String::as_str) == Some(SCHEME)
        && meta.get("model").map(String::as_str) == Some(MODEL))
}

impl V4ManifestIdentity {
    /// Pinned upstream source repository without `@<revision>` suffix (for drafter pairing).
    pub fn source_repo(&self) -> &str {
        self.source.split('@').next().unwrap_or(self.source.as_str())
    }
}

/// Validates `--exlr8-manifest <selected>` and returns its pinned source repository.
pub fn manifest_source_repo(snapshot: &Path, selected: &str) -> Result<String> {
    Ok(validate_manifest(snapshot, selected)?.source_repo().to_owned())
}

/// Validates `--exlr8-manifest <selected>` against `manifests/exlr8-manifest-<selected>.json`.
pub fn validate_manifest(snapshot: &Path, selected: &str) -> Result<V4ManifestIdentity> {
    ensure!(
        !selected.is_empty()
            && selected
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_'),
        "EXLR8 manifest must be a published name, not a path"
    );
    let rel = format!("manifests/exlr8-manifest-{selected}.json");
    let path = snapshot.join(&rel);
    let file = File::open(&path)
        .with_context(|| format!("EXLR8 v4 manifest {selected:?} not found at {}", path.display()))?;
    let len = file.metadata()?.len();
    ensure!(
        len <= MAX_JSON_BYTES,
        "EXLR8 v4 manifest {} exceeds metadata limit",
        path.display()
    );
    let mut bytes = Vec::with_capacity(usize::try_from(len)?);
    file.take(MAX_JSON_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= MAX_JSON_BYTES,
        "EXLR8 v4 manifest {} exceeds metadata limit",
        path.display()
    );
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    let parsed: V4Manifest = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing EXLR8 v4 manifest {}", path.display()))?;
    ensure!(
        parsed.format == MANIFEST_FORMAT,
        "EXLR8 v4 manifest format {:?} differs from expected {MANIFEST_FORMAT:?}",
        parsed.format
    );
    ensure!(
        parsed.name == selected,
        "EXLR8 v4 manifest name {:?} differs from selected {selected:?}",
        parsed.name
    );
    ensure!(
        parsed.version == "1",
        "unsupported EXLR8 v4 manifest version {:?}",
        parsed.version
    );
    ensure!(
        !parsed.source.is_empty(),
        "EXLR8 v4 manifest missing source provenance"
    );
    ensure!(
        parsed.requires.trellis == ["k1p5 pmul1x-f16", "k2 pmul1x-f16"]
            && parsed.requires.stores.is_empty()
            && parsed.requires.mixing == "none",
        "unsupported EXLR8 v4 manifest requirements: trellis={:?} stores={:?} mixing={:?}",
        parsed.requires.trellis,
        parsed.requires.stores,
        parsed.requires.mixing
    );
    ensure!(
        parsed.layers.len() == MOE_LAYERS,
        "EXLR8 v4 manifest must describe {MOE_LAYERS} MoE layers (1..=92), found {}",
        parsed.layers.len()
    );
    for layer in FIRST_MOE_LAYER..LAYERS {
        let key = layer.to_string();
        let spec = parsed
            .layers
            .get(&key)
            .with_context(|| format!("EXLR8 v4 manifest missing MoE layer {layer}"))?;
        ensure!(
            spec.gate.len() == super::pmul1x::EXPERTS
                && spec
                    .gate
                    .iter()
                    .all(|units| units.len() == super::pmul1x::UNITS && units.iter().all(|&w| w == 1.5)),
            "EXLR8 v4 manifest layer {layer} routed gate widths must be uniform 1.5 across 896x24"
        );
        ensure!(
            spec.up.len() == super::pmul1x::EXPERTS
                && spec
                    .up
                    .iter()
                    .all(|units| units.len() == super::pmul1x::UNITS && units.iter().all(|&w| w == 1.5)),
            "EXLR8 v4 manifest layer {layer} routed up widths must be uniform 1.5 across 896x24"
        );
        ensure!(
            spec.down.len() == super::pmul1x::EXPERTS && spec.down.iter().all(|&w| w == 1.5),
            "EXLR8 v4 manifest layer {layer} routed down widths must be uniform 1.5 across 896 experts"
        );
        ensure!(
            spec.shared.gate.len() == SHARED_UNITS
                && spec.shared.gate.iter().all(|&w| w == 2.0)
                && spec.shared.up.len() == SHARED_UNITS
                && spec.shared.up.iter().all(|&w| w == 2.0)
                && spec.shared.down == 2.0,
            "EXLR8 v4 manifest layer {layer} shared expert widths must be uniform K2 across 48 units"
        );
    }
    Ok(V4ManifestIdentity {
        name: parsed.name,
        sha256,
        source: parsed.source,
    })
}

/// Deterministic ordered list of all 94 native EXLR8 v4 dense safetensors paths.
pub fn dense_shard_paths() -> Vec<String> {
    let mut paths = Vec::with_capacity(LAYERS + 1);
    paths.push("dense/exlr8-vocab.safetensors".into());
    for layer in 0..LAYERS {
        paths.push(format!("dense/exlr8-dense-{layer:03}.safetensors"));
    }
    paths
}

/// Deterministic ordered list of all native EXLR8 v4 header files for identity hashing
/// (dense headers; routed & shared expert headers are bound by `Pmul1xCatalog::identity`).
pub fn identity_dense_headers() -> Vec<String> {
    dense_shard_paths()
}

fn validate_dense_meta(meta: &BTreeMap<String, String>, shard: &str, contents: &str) -> Result<()> {
    for (key, expected) in [
        ("format", FORMAT),
        ("scheme", SCHEME),
        ("model", MODEL),
        ("contents", contents),
    ] {
        ensure!(
            meta.get(key).map(String::as_str) == Some(expected),
            "{shard}: EXLR8 v4 metadata {key} must equal {expected:?}"
        );
    }
    Ok(())
}

fn read_dense_shard(
    snapshot: &Path,
    shard: &str,
    expected_layer: Option<usize>,
    needed: &impl Fn(&str) -> bool,
    weight_map: &mut BTreeMap<String, String>,
    tensors: &mut Vec<CheckpointTensor>,
) -> Result<u64> {
    let path = snapshot.join(shard);
    let mut opened = OpenedSafetensors::open(&path)?;
    ensure!(
        opened.data_start == DATA_START,
        "{shard}: expected EXLR8 v4 data_start {DATA_START}, found {}",
        opened.data_start
    );
    let contents = if expected_layer.is_some() { "dense" } else { "vocab" };
    validate_dense_meta(&opened.header.metadata, shard, contents)?;
    check_non_overlapping(&opened.header.tensors, opened.payload_len)?;

    let matrices: BTreeMap<String, MatrixMeta> = serde_json::from_str(
        opened
            .header
            .metadata
            .get("matrices")
            .with_context(|| format!("{shard}: missing matrices metadata"))?,
    )
    .with_context(|| format!("{shard}: parsing matrices metadata"))?;

    let hf_names: Option<BTreeMap<String, String>> = if expected_layer.is_none() {
        Some(
            serde_json::from_str(
                opened
                    .header
                    .metadata
                    .get("hf_names")
                    .with_context(|| format!("{shard}: missing hf_names metadata"))?,
            )
            .with_context(|| format!("{shard}: parsing hf_names metadata"))?,
        )
    } else {
        let layer = expected_layer.unwrap();
        ensure!(
            opened.header.metadata.get("layer").map(String::as_str) == Some(layer.to_string().as_str())
                && opened.header.metadata.get("tensor_prefix").map(String::as_str) == Some(TENSOR_PREFIX),
            "{shard}: EXLR8 v4 dense layer or tensor_prefix mismatch"
        );
        None
    };

    let mut consumed = BTreeSet::new();
    let mut selected_any = false;

    for (stem, spec) in &matrices {
        ensure!(
            spec.format == "bf16" && spec.side == "replicated" && spec.solve == "copy",
            "{shard}: unsupported EXLR8 v4 matrix {stem} spec ({}/{}/{})",
            spec.format,
            spec.side,
            spec.solve
        );
        let bf16_key = format!("{stem}.bf16");
        let rec_key = format!("{stem}.record");
        let cs_key = format!("{stem}.checksum");
        let bf16 = opened
            .header
            .tensors
            .get(&bf16_key)
            .with_context(|| format!("{shard}: missing {bf16_key}"))?;
        let (dtype, byte_length) = check_tensor_extent(&bf16_key, bf16, opened.payload_len)?;
        ensure!(
            dtype == DType::Bf16 && bf16.shape.len() == 2 && bf16.shape[0] > 0 && bf16.shape[1] > 0,
            "{shard}: {bf16_key} must be 2D BF16, found {dtype:?} {:?}",
            bf16.shape
        );
        let [n, k] = [bf16.shape[0], bf16.shape[1]];

        let rec = opened
            .header
            .tensors
            .get(&rec_key)
            .with_context(|| format!("{shard}: missing {rec_key}"))?;
        let (rec_dtype, _) = check_tensor_extent(&rec_key, rec, opened.payload_len)?;
        ensure!(
            rec_dtype == DType::I64 && rec.shape == [8],
            "{shard}: {rec_key} must be I64 [8]"
        );
        let rec_offsets = rec.data_offsets;

        let cs = opened
            .header
            .tensors
            .get(&cs_key)
            .with_context(|| format!("{shard}: missing {cs_key}"))?;
        let (cs_dtype, _) = check_tensor_extent(&cs_key, cs, opened.payload_len)?;
        ensure!(
            matches!(&cs_dtype, DType::Unknown(tag) if tag == "U64") && cs.shape == [n.div_ceil(128)],
            "{shard}: {cs_key} must be U64 [{}], found {cs_dtype:?} {:?}",
            n.div_ceil(128),
            cs.shape
        );

        let logical = if let Some(map) = &hf_names {
            let mapped = map
                .get(stem)
                .with_context(|| format!("{shard}: vocab matrix {stem} missing from hf_names"))?;
            format!("{mapped}.weight")
        } else {
            format!("{TENSOR_PREFIX}{}.{stem}.weight", expected_layer.unwrap())
        };
        let byte_offset = opened
            .data_start
            .checked_add(bf16.data_offsets[0])
            .context("dense tensor offset overflow")?;
        let shape = bf16.shape.clone();

        // Validate the 64-byte `.record` payload against the header shape and BF16 copy contract.
        let rec_bytes = opened.read_range(rec_offsets[0], rec_offsets[1])?;
        let mut words = [0i64; 8];
        for (slot, chunk) in words.iter_mut().zip(rec_bytes.chunks_exact(8)) {
            *slot = i64::from_le_bytes(chunk.try_into()?);
        }
        ensure!(
            words == [RECORD_CODE_BF16, i64::try_from(n)?, i64::try_from(k)?, RECORD_SIDE_REPLICATED, 0, 0, 0, 0],
            "{shard}: {rec_key} record {words:?} disagrees with BF16 [{n}, {k}] replicated"
        );

        ensure!(
            weight_map.insert(logical.clone(), shard.to_owned()).is_none(),
            "duplicate EXLR8 v4 logical tensor {logical}"
        );
        if needed(&logical) {
            selected_any = true;
            tensors.push(CheckpointTensor {
                shard: shard.to_owned(),
                meta: SafetensorsTensorMetadata {
                    name: logical,
                    dtype: DType::Bf16,
                    shape,
                    byte_offset,
                    byte_length,
                },
            });
        }
        consumed.insert(bf16_key);
        consumed.insert(rec_key);
        consumed.insert(cs_key);
    }

    for (raw_name, raw) in &opened.header.tensors {
        if consumed.contains(raw_name) {
            continue;
        }
        if raw_name.starts_with("__pad.") {
            let (dtype, _) = check_tensor_extent(raw_name, raw, opened.payload_len)?;
            ensure!(
                dtype == DType::U8 && raw.shape.len() == 1,
                "{shard}: invalid padding tensor {raw_name}"
            );
            continue;
        }
        ensure!(
            !raw_name.ends_with(".bf16")
                && !raw_name.ends_with(".record")
                && !raw_name.ends_with(".checksum"),
            "{shard}: undeclared matrix record tensor {raw_name}"
        );
        let (dtype, byte_length) = check_tensor_extent(raw_name, raw, opened.payload_len)?;
        let logical = if let Some(map) = &hf_names {
            map.get(raw_name)
                .with_context(|| format!("{shard}: plain vocab tensor {raw_name} missing from hf_names"))?
                .clone()
        } else {
            format!("{TENSOR_PREFIX}{}.{raw_name}", expected_layer.unwrap())
        };
        let byte_offset = opened
            .data_start
            .checked_add(raw.data_offsets[0])
            .context("dense plain tensor offset overflow")?;
        ensure!(
            weight_map.insert(logical.clone(), shard.to_owned()).is_none(),
            "duplicate EXLR8 v4 logical tensor {logical}"
        );
        if needed(&logical) {
            selected_any = true;
            tensors.push(CheckpointTensor {
                shard: shard.to_owned(),
                meta: SafetensorsTensorMetadata {
                    name: logical,
                    dtype,
                    shape: raw.shape.clone(),
                    byte_offset,
                    byte_length,
                },
            });
        }
    }

    Ok(if selected_any { opened.file_len } else { 0 })
}

fn read_expert_headers(
    snapshot: &Path,
    layer: usize,
    role: Option<&str>,
    needed: &impl Fn(&str) -> bool,
    weight_map: &mut BTreeMap<String, String>,
    tensors: &mut Vec<CheckpointTensor>,
    missing_shards: &mut Vec<String>,
) -> Result<u64> {
    let index_shard = format!("experts/exlr8-layer-{layer:03}.index.safetensors");
    let k1p5_shard = format!("experts/exlr8-layer-{layer:03}.k1p5.safetensors");
    let k2_shard = format!("experts/exlr8-layer-{layer:03}.k2.safetensors");
    let routed_ns = format!("{TENSOR_PREFIX}{layer}.block_sparse_moe.experts.exlr8.");
    let shared_ns = format!("{TENSOR_PREFIX}{layer}.block_sparse_moe.shared_experts.exlr8.");

    let mut total_bytes = 0u64;
    for (shard, mode) in [(&index_shard, 0u8), (&k1p5_shard, 1u8), (&k2_shard, 2u8)] {
        let path = snapshot.join(shard);
        if !path.is_file() {
            let required = match mode {
                0 => needed(&format!("{routed_ns}k1p5.index")) || needed(&format!("{shared_ns}shared.k2.index")),
                1 => needed(&format!("{routed_ns}trellis.gate.pmul1x-f16")),
                _ => needed(&format!("{shared_ns}shared.trellis.gate.pmul1x-f16")),
            };
            ensure!(
                role.is_none() || !required,
                "role {} needs EXLR8 v4 shard {shard} at snapshot {}",
                role.unwrap_or("planner"),
                snapshot.display()
            );
            missing_shards.push(shard.clone());
            continue;
        }
        let opened = OpenedSafetensors::open(&path)?;
        check_non_overlapping(&opened.header.tensors, opened.payload_len)?;
        let mut selected_any = false;
        for (raw_name, raw) in &opened.header.tensors {
            if raw_name.starts_with("__pad.") {
                continue;
            }
            let (dtype, byte_length) = check_tensor_extent(raw_name, raw, opened.payload_len)?;
            let logical = match mode {
                0 if raw_name.starts_with("shared.") => format!("{shared_ns}{raw_name}"),
                0 => format!("{routed_ns}{raw_name}"),
                1 => format!("{routed_ns}{raw_name}"),
                _ => format!("{shared_ns}{raw_name}"),
            };
            let byte_offset = opened
                .data_start
                .checked_add(raw.data_offsets[0])
                .context("expert header offset overflow")?;
            ensure!(
                weight_map.insert(logical.clone(), shard.clone()).is_none(),
                "duplicate EXLR8 v4 expert tensor {logical}"
            );
            if needed(&logical) {
                selected_any = true;
                tensors.push(CheckpointTensor {
                    shard: shard.clone(),
                    meta: SafetensorsTensorMetadata {
                        name: logical,
                        dtype,
                        shape: raw.shape.clone(),
                        byte_offset,
                        byte_length,
                    },
                });
            }
        }
        if selected_any {
            total_bytes = total_bytes
                .checked_add(opened.file_len)
                .context("EXLR8 v4 shard byte total overflow")?;
        }
    }
    Ok(total_bytes)
}

/// Open a native EXLR8 v4 Kimi K3.1 checkpoint into the standard [`Checkpoint`]
/// inventory. Dense BF16 matrices and plain weights appear under their exact
/// standard Kimi K3.1 HF logical names; routed K1.5 and shared K2 tensors appear
/// under `*.experts.exlr8.*` and `*.shared_experts.exlr8.*`.
pub(crate) fn open_checkpoint(
    view: &CheckpointView,
    role: Option<&str>,
    needed: impl Fn(&str) -> bool,
) -> Result<Checkpoint> {
    ensure!(
        view.is_native_exlr8_v4(),
        "open_checkpoint requires a selected native EXLR8 v4 view"
    );
    let snapshot = view.snapshot();
    let config: Value = view.config()?;
    let mut weight_map = BTreeMap::new();
    let mut tensors = Vec::new();
    let mut missing_shards = Vec::new();
    let mut shard_bytes = 0u64;

    for (index, shard) in dense_shard_paths().into_iter().enumerate() {
        let expected_layer = if index == 0 { None } else { Some(index - 1) };
        let path = snapshot.join(&shard);
        if !path.is_file() {
            ensure!(
                role.is_none(),
                "role {} needs EXLR8 v4 dense shard {shard} at snapshot {}",
                role.unwrap_or("planner"),
                snapshot.display()
            );
            missing_shards.push(shard);
            continue;
        }
        let bytes = read_dense_shard(
            snapshot,
            &shard,
            expected_layer,
            &needed,
            &mut weight_map,
            &mut tensors,
        )?;
        shard_bytes = shard_bytes
            .checked_add(bytes)
            .context("EXLR8 v4 dense shard bytes overflow")?;
    }

    for layer in FIRST_MOE_LAYER..LAYERS {
        let bytes = read_expert_headers(
            snapshot,
            layer,
            role,
            &needed,
            &mut weight_map,
            &mut tensors,
            &mut missing_shards,
        )?;
        shard_bytes = shard_bytes
            .checked_add(bytes)
            .context("EXLR8 v4 expert shard bytes overflow")?;
    }

    tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
    missing_shards.sort();
    missing_shards.dedup();
    Ok(Checkpoint {
        view: Some(view.clone()),
        snapshot: snapshot.to_path_buf(),
        config,
        quantize_config: None,
        weight_map,
        tensors,
        missing_shards,
        shard_bytes,
    })
}

/// Verify one 128-row BF16 matrix block checksum (`xxh64` seed 0) inside a
/// native EXLR8 v4 `dense/` shard.
pub fn verify_dense_block_checksum(
    snapshot: &Path,
    shard: &str,
    stem: &str,
    block_index: usize,
) -> Result<()> {
    let mut opened = OpenedSafetensors::open(&snapshot.join(shard))?;
    let bf16_key = format!("{stem}.bf16");
    let cs_key = format!("{stem}.checksum");
    let (bf16_offsets, n, k) = {
        let bf16 = opened
            .header
            .tensors
            .get(&bf16_key)
            .with_context(|| format!("{shard}: missing {bf16_key}"))?;
        let (dtype, _) = check_tensor_extent(&bf16_key, bf16, opened.payload_len)?;
        ensure!(dtype == DType::Bf16 && bf16.shape.len() == 2, "{shard}: {bf16_key} not 2D BF16");
        (bf16.data_offsets, bf16.shape[0], bf16.shape[1])
    };
    let cs_offsets = {
        let cs = opened
            .header
            .tensors
            .get(&cs_key)
            .with_context(|| format!("{shard}: missing {cs_key}"))?;
        let (dtype, _) = check_tensor_extent(&cs_key, cs, opened.payload_len)?;
        let blocks = n.div_ceil(128);
        ensure!(
            matches!(&dtype, DType::Unknown(tag) if tag == "U64") && cs.shape == [blocks],
            "{shard}: invalid {cs_key} shape"
        );
        ensure!(block_index < blocks, "{shard}: block {block_index} out of range 0..{blocks}");
        cs.data_offsets
    };
    let cs_pos = cs_offsets[0] + (block_index as u64) * 8;
    let cs_bytes = opened.read_range(cs_pos, cs_pos + 8)?;
    let expected = u64::from_le_bytes(
        cs_bytes
            .try_into()
            .map_err(|_| anyhow::anyhow!("{shard}: {cs_key} short u64 read"))?,
    );

    let row_start = block_index * 128;
    let row_end = (row_start + 128).min(n);
    let row_bytes = (k as u64).checked_mul(2).context("row byte width overflow")?;
    let start = bf16_offsets[0] + (row_start as u64) * row_bytes;
    let end = bf16_offsets[0] + (row_end as u64) * row_bytes;
    let block = opened.read_range(start, end)?;
    let actual = xxhash_rust::xxh64::xxh64(&block, 0);
    ensure!(
        actual == expected,
        "{shard}:{stem} block {block_index} xxh64 mismatch: actual 0x{actual:016x} != expected 0x{expected:016x}"
    );
    Ok(())
}

/// Exact quantized persistent device layout for one layer's native K2 `pmul1x-f16`
/// shared experts on one coordinator rank (`ranks = 1` or `ranks = 2`).
///
/// Weights remain in their native `2.0 bpw` packed `K2` format (`229,376 B/unit`,
/// `48` units full / `24` contiguous units per TP2 rank) alongside tiny F16 scales
/// and I8 signs — zero dequantized or expanded persistent cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedPmulK2Layout {
    pub rank: usize,
    pub ranks: usize,
    pub width: usize,
    pub units: Range<usize>,
}

impl SharedPmulK2Layout {
    pub fn for_rank(rank: usize, ranks: usize) -> Result<Self> {
        ensure!(
            matches!(ranks, 1 | 2) && rank < ranks,
            "SharedPmulK2 requires TP1 or TP2 and rank < ranks, got rank={rank} ranks={ranks}"
        );
        let units_per_rank = SHARED_UNITS / ranks;
        let start = rank * units_per_rank;
        Ok(Self {
            rank,
            ranks,
            width: SHARED_INTERMEDIATE / ranks,
            units: start..start + units_per_rank,
        })
    }

    pub const fn packed_bytes(&self) -> usize {
        self.width * SHARED_HIDDEN / 4
    }

    pub const fn channel_scale_bytes(&self) -> usize {
        self.width * 2
    }

    pub const fn block_scale_bytes(&self) -> usize {
        SHARED_BLOCK_SCALE_BYTES
    }

    pub const fn sign_bytes(&self) -> usize {
        SHARED_SIGN_BYTES
    }

    /// The 11 packed operands stored inside `kimi/coordinator/{rank}` for one MoE layer.
    /// Order is deterministic and matches `KimiRecords::shared_k2` verbatim.
    pub fn operands(&self) -> [(&'static str, usize); 11] {
        let packed = self.packed_bytes();
        let channel = self.channel_scale_bytes();
        let block = self.block_scale_bytes();
        let signs = self.sign_bytes();
        [
            ("signs_in", signs),
            ("signs_out", signs),
            ("gate.packed", packed),
            ("gate.svh", channel),
            ("gate.su_block", block),
            ("up.packed", packed),
            ("up.svh", channel),
            ("up.su_block", block),
            ("down.packed", packed),
            ("down.suh", channel),
            ("down.sv_block", block),
        ]
    }

    pub fn arena_tensors(&self, prefix: &str) -> Vec<(String, usize)> {
        self.operands()
            .into_iter()
            .map(|(name, bytes)| (format!("{prefix}.{name}"), bytes))
            .collect()
    }

    pub fn allocation_extents(&self) -> Vec<u64> {
        self.operands()
            .into_iter()
            .map(|(_, bytes)| bytes as u64)
            .collect()
    }

    pub fn bytes(&self) -> usize {
        self.operands().into_iter().map(|(_, bytes)| bytes).sum()
    }
}

/// Exact byte range for one shared K2 projection's contiguous rank slice inside
/// `experts/exlr8-layer-{layer:03}.k2.safetensors` (`data_start == 65_536`).
pub fn shared_k2_trellis_file_range(projection: usize, rank: usize, ranks: usize) -> Result<Range<u64>> {
    ensure!(projection < 3, "invalid shared K2 projection index {projection}");
    let layout = SharedPmulK2Layout::for_rank(rank, ranks)?;
    let proj_base = DATA_START
        .checked_add(projection as u64 * SHARED_PROJECTION_BYTES)
        .context("shared K2 projection offset overflow")?;
    let start = proj_base
        .checked_add(layout.units.start as u64 * SHARED_UNIT_BYTES as u64)
        .context("shared K2 slice start overflow")?;
    let end = start
        .checked_add(layout.packed_bytes() as u64)
        .context("shared K2 slice end overflow")?;
    Ok(start..end)
}

/// Source path of `experts/exlr8-layer-{layer:03}.k2.safetensors`.
pub fn shared_k2_trellis_path(snapshot: &Path, layer: usize) -> PathBuf {
    snapshot.join(format!("experts/exlr8-layer-{layer:03}.k2.safetensors"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::checkpoint::{
        identity::CheckpointIdentity, CheckpointView, CoreView, Exlr8Codec,
    };
    use crate::plan::{family, PlanInput};

    fn write_safetensors(
        path: &Path,
        metadata: BTreeMap<String, String>,
        tensors: &[(&str, &str, &[usize], &[u8])],
    ) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut header = serde_json::Map::new();
        let mut meta = serde_json::Map::new();
        for (k, v) in metadata {
            meta.insert(k, serde_json::Value::String(v));
        }
        header.insert("__metadata__".into(), serde_json::Value::Object(meta));
        let mut offset = 0u64;
        let mut body = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let start = offset;
            let end = start + bytes.len() as u64;
            header.insert(
                name.into(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
            body.extend_from_slice(bytes);
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut out = Vec::with_capacity(8 + header_bytes.len() + body.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&body);
        std::fs::write(path, out)?;
        Ok(())
    }

    fn write_synthetic_manifest(snapshot: &Path, name: &str, routed_w: f64, shared_w: f64) -> Result<()> {
        let dir = snapshot.join("manifests");
        std::fs::create_dir_all(&dir)?;
        let routed_row = vec![routed_w; super::super::pmul1x::UNITS];
        let gate_up = vec![routed_row; super::super::pmul1x::EXPERTS];
        let down = vec![routed_w; super::super::pmul1x::EXPERTS];
        let shared_gu = vec![shared_w; SHARED_UNITS];
        let mut layers = serde_json::Map::new();
        for layer in FIRST_MOE_LAYER..LAYERS {
            layers.insert(
                layer.to_string(),
                serde_json::json!({
                    "gate": &gate_up,
                    "up": &gate_up,
                    "down": &down,
                    "shared": {
                        "gate": &shared_gu,
                        "up": &shared_gu,
                        "down": shared_w,
                    },
                }),
            );
        }
        let manifest = serde_json::json!({
            "format": MANIFEST_FORMAT,
            "name": name,
            "version": "1",
            "source": "moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
            "requires": {
                "trellis": ["k1p5 pmul1x-f16", "k2 pmul1x-f16"],
                "stores": [],
                "mixing": "none",
            },
            "layers": layers,
        });
        std::fs::write(
            dir.join(format!("exlr8-manifest-{name}.json")),
            serde_json::to_vec(&manifest)?,
        )?;
        Ok(())
    }

    fn seed_v4_marker(snapshot: &Path) -> Result<()> {
        let mut cfg = crate::plan::testing::kimi_k3_config();
        cfg["architectures"] = serde_json::json!(["KimiK31ForConditionalGeneration"]);
        let full_attn = cfg["text_config"]["linear_attn_config"]["full_attn_layers"].clone();
        cfg["text_config"]["dsa_config"] = serde_json::json!({
            "dsa_layers": full_attn,
            "index_num_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1,
        });
        std::fs::write(snapshot.join("config.json"), serde_json::to_vec(&cfg)?)?;
        let mut meta = BTreeMap::new();
        meta.insert("format".into(), FORMAT.into());
        meta.insert("scheme".into(), SCHEME.into());
        meta.insert("model".into(), MODEL.into());
        write_safetensors(
            &snapshot.join("experts/exlr8-layer-001.index.safetensors"),
            meta,
            &[],
        )?;
        Ok(())
    }

    #[test]
    fn shared_pmul_k2_layout_tp1_and_tp2_exact_bytes_and_zero_expansion() -> Result<()> {
        let tp1 = SharedPmulK2Layout::for_rank(0, 1)?;
        assert_eq!(tp1.units, 0..48);
        assert_eq!(tp1.packed_bytes(), 48 * 229_376);
        assert_eq!(tp1.channel_scale_bytes(), 48 * 256);
        assert_eq!(tp1.block_scale_bytes(), 112);
        assert_eq!(tp1.sign_bytes(), 7168);
        assert_eq!(tp1.operands().len(), 11);
        assert_eq!(tp1.bytes(), 33_081_680);
        assert!(tp1.operands().iter().all(|(_, b)| b % 16 == 0));

        for rank in 0..2 {
            let tp2 = SharedPmulK2Layout::for_rank(rank, 2)?;
            assert_eq!(tp2.units, if rank == 0 { 0..24 } else { 24..48 });
            assert_eq!(tp2.packed_bytes(), 24 * 229_376);
            assert_eq!(tp2.bytes(), 16_548_176);
            assert_eq!(tp2.operands().len(), 11);
            assert!(tp2.operands().iter().all(|(_, b)| b % 16 == 0));
            // Verify zero BF16 expansion: 92 layers packed K2 = 1.418 GiB/rank vs 11.32 GiB/rank BF16.
            assert_eq!(tp2.bytes() * MOE_LAYERS, 1_522_432_192);
        }
        assert_eq!(shared_k2_trellis_file_range(0, 0, 2)?, 65_536..65_536 + 24 * 229_376);
        assert_eq!(
            shared_k2_trellis_file_range(0, 1, 2)?,
            65_536 + 24 * 229_376..65_536 + 48 * 229_376
        );
        assert_eq!(
            shared_k2_trellis_file_range(2, 1, 2)?,
            65_536 + 2 * SHARED_PROJECTION_BYTES + 24 * 229_376
                ..65_536 + 3 * SHARED_PROJECTION_BYTES
        );
        for (rank, ranks) in [(0, 0), (1, 1), (2, 2), (0, 3)] {
            assert!(SharedPmulK2Layout::for_rank(rank, ranks).is_err());
        }
        Ok(())
    }

    #[test]
    fn validate_manifest_accepts_valid_and_rejects_tamper_and_traversal() -> Result<()> {
        let dir = tempfile::tempdir()?;
        write_synthetic_manifest(dir.path(), "k1p5", 1.5, 2.0)?;
        let id = validate_manifest(dir.path(), "k1p5")?;
        assert_eq!(id.name, "k1p5");
        assert_eq!(id.source_repo(), "moonshotai/Kimi-K3.1-Pro");
        assert_eq!(id.sha256.len(), 64);

        for bad in ["", "../k1p5", "a/b", "k1p5.json", "k1p5;true", "missing"] {
            assert!(validate_manifest(dir.path(), bad).is_err(), "accepted {bad:?}");
        }
        // Tampered routed width must fail closed.
        let bad_routed = tempfile::tempdir()?;
        write_synthetic_manifest(bad_routed.path(), "k1p5", 2.0, 2.0)?;
        assert!(validate_manifest(bad_routed.path(), "k1p5").is_err());
        // Tampered shared width must fail closed.
        let bad_shared = tempfile::tempdir()?;
        write_synthetic_manifest(bad_shared.path(), "k1p5", 1.5, 3.0)?;
        assert!(validate_manifest(bad_shared.path(), "k1p5").is_err());
        // Tampered requirements must fail closed.
        let path = dir.path().join("manifests/exlr8-manifest-k1p5.json");
        let mut raw: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        raw["requires"]["mixing"] = serde_json::json!("mixed");
        std::fs::write(&path, serde_json::to_vec(&raw)?)?;
        assert!(validate_manifest(dir.path(), "k1p5").is_err());
        Ok(())
    }

    #[test]
    fn checkpoint_view_exlr8_v4_requires_manifest_and_original_view() -> Result<()> {
        let dir = tempfile::tempdir()?;
        seed_v4_marker(dir.path())?;
        write_synthetic_manifest(dir.path(), "k1p5", 1.5, 2.0)?;
        assert!(recognizes(dir.path())?);
        assert!(
            CheckpointView::select(dir.path(), CoreView::Original)
                .unwrap_err()
                .to_string()
                .contains("--exlr8-manifest k1p5")
        );
        assert!(
            CheckpointView::select_with_manifest(dir.path(), CoreView::K8Compact, Some("k1p5"))
                .is_err()
        );
        let view = CheckpointView::select_with_manifest(dir.path(), CoreView::Original, Some("k1p5"))?;
        assert!(view.is_native_exlr8_v4());
        assert_eq!(view.hybrid_codec(), Some(Exlr8Codec::Pmul1xF16K1p5));
        assert_eq!(view.exlr8_v4_manifest().map(|m| m.name.as_str()), Some("k1p5"));

        // Non-EXLR8 checkpoint refuses --exlr8-manifest.
        let plain = tempfile::tempdir()?;
        std::fs::write(
            plain.path().join("config.json"),
            serde_json::to_vec(&crate::plan::testing::kimi_k3_config())?,
        )?;
        assert!(!recognizes(plain.path())?);
        assert!(
            CheckpointView::select_with_manifest(plain.path(), CoreView::Original, Some("k1p5"))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn dense_block_checksum_verifies_real_xxh64_and_rejects_corrupted_byte() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let rows = 128usize;
        let cols = 64usize;
        let mut payload = Vec::with_capacity(rows * cols * 2);
        for i in 0..(rows * cols) {
            let bits = (0x3c00u16).wrapping_add((i as u16).wrapping_mul(17));
            payload.extend_from_slice(&bits.to_le_bytes());
        }
        let expected_hash = xxhash_rust::xxh64::xxh64(&payload, 0);
        let record: [i64; 8] = [RECORD_CODE_BF16, rows as i64, cols as i64, 0, 0, 0, 0, 0];
        let mut record_bytes = Vec::with_capacity(64);
        for word in record {
            record_bytes.extend_from_slice(&word.to_le_bytes());
        }
        let shard = "dense/exlr8-dense-000.safetensors";
        write_safetensors(
            &dir.path().join(shard),
            BTreeMap::new(),
            &[
                ("self_attn.q_proj.bf16", "BF16", &[rows, cols], &payload),
                ("self_attn.q_proj.record", "I64", &[8], &record_bytes),
                (
                    "self_attn.q_proj.checksum",
                    "U64",
                    &[1],
                    &expected_hash.to_le_bytes(),
                ),
            ],
        )?;
        verify_dense_block_checksum(dir.path(), shard, "self_attn.q_proj", 0)?;

        // Flip one bit in the BF16 payload and confirm fail-closed xxh64 mismatch.
        let mut corrupted = payload;
        corrupted[13] ^= 0x01;
        write_safetensors(
            &dir.path().join(shard),
            BTreeMap::new(),
            &[
                ("self_attn.q_proj.bf16", "BF16", &[rows, cols], &corrupted),
                ("self_attn.q_proj.record", "I64", &[8], &record_bytes),
                (
                    "self_attn.q_proj.checksum",
                    "U64",
                    &[1],
                    &expected_hash.to_le_bytes(),
                ),
            ],
        )?;
        assert!(
            verify_dense_block_checksum(dir.path(), shard, "self_attn.q_proj", 0)
                .unwrap_err()
                .to_string()
                .contains("xxh64 mismatch")
        );
        Ok(())
    }

    #[test]
    fn real_kimi_exlr8_k1p5_discovery_checksums_and_plan_input() -> Result<()> {
        let snapshot = Path::new(
            "/mnt/sparknest/hf-home/hub/models--kindlingai--Kimi-K3.1-Pro-exlr8-k1p5/snapshots/84b2e312cd722750104c1730ec89d468ef56760b",
        );
        if !snapshot.is_dir() {
            return Ok(());
        }
        assert!(recognizes(snapshot)?);
        assert!(CheckpointView::select(snapshot, CoreView::Original).is_err());
        assert!(CheckpointView::select_with_manifest(snapshot, CoreView::Original, Some("bogus")).is_err());

        let view = CheckpointView::select_with_manifest(snapshot, CoreView::Original, Some("k1p5"))?;
        assert!(view.is_native_exlr8_v4());
        assert_eq!(view.hybrid_codec(), Some(Exlr8Codec::Pmul1xF16K1p5));
        assert_eq!(view.exlr8_v4_manifest().map(|m| m.name.as_str()), Some("k1p5"));
        assert_eq!(
            view.exlr8_v4_manifest().unwrap().source_repo(),
            "moonshotai/Kimi-K3.1-Pro"
        );

        // Deterministic CheckpointIdentity binding both manifest and pmul1x catalog.
        let id1 = CheckpointIdentity::from_view(&view, Some("k1p5"))?;
        let id2 = CheckpointIdentity::from_view(&view, Some("k1p5"))?;
        assert_eq!(id1, id2);
        assert!(id1.manifest.is_some());
        assert!(id1.pmul1x_sha256.is_some());
        assert!(CheckpointIdentity::from_view(&view, None).is_err());

        // Real xxh64 checksum verification on dense BF16 shards.
        verify_dense_block_checksum(snapshot, "dense/exlr8-vocab.safetensors", "embed_tokens", 0)?;
        verify_dense_block_checksum(snapshot, "dense/exlr8-vocab.safetensors", "lm_head", 0)?;
        verify_dense_block_checksum(snapshot, "dense/exlr8-dense-000.safetensors", "self_attn.q_proj", 0)?;
        verify_dense_block_checksum(snapshot, "dense/exlr8-dense-000.safetensors", "mlp.gate_proj", 0)?;
        verify_dense_block_checksum(snapshot, "dense/exlr8-dense-001.safetensors", "block_sparse_moe.gate", 0)?;
        verify_dense_block_checksum(snapshot, "dense/exlr8-dense-003.safetensors", "self_attn.indexer.wk", 0)?;

        // Real xxh64 checksum verification on all 48 shared K2 units (x3 projections) for layers 1 and 92.
        let catalog = view.pmul1x_catalog()?;
        for layer in FIRST_MOE_LAYER..LAYERS {
            catalog.layer(layer)?;
        }
        catalog.layer(1)?.verify_shared_k2(0..SHARED_UNITS)?;
        catalog.layer(92)?.verify_shared_k2(0..SHARED_UNITS)?;

        // Full PlanInput open & census check.
        let input = PlanInput::open_view(&view)?;
        assert_eq!(
            family::detect(input.checkpoint()).map(|f| f.id()),
            Some("kimi_k3")
        );
        let cfg = crate::families::kimi_k3::config::KimiK3Config::from_hf(&input.checkpoint().config)?;
        let core = crate::families::kimi_k3::core::CoreInventory::from_checkpoint(
            &cfg,
            input.checkpoint(),
            &BTreeMap::new(),
        )?;
        assert!(core.shared_pmul_k2);
        assert!(core.needs_f32_peer_receive(2));
        Ok(())
    }
}
