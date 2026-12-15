//! EXLR8 v2 inventory, weight-only fit and narrow native WIP admission.
//! Unit payloads are range-readable; a selected projection's block scales are
//! charged once per expert/width/rank, not once per owned unit.
use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use super::checkpoint::read_json;
use super::format::{
    BlockScale, Encoding, RowTiling, ScaleDirection, ScaleEncoding, TrellisCodebook,
};

pub mod residency;
pub mod pmul1x;
pub mod v4;
pub mod dense;
pub mod native;
pub mod workspace;
pub use workspace::{execution_workspace_from_manifest, execution_workspace, routed_workspace, shared_execution_workspace, shared_workspace, ExecutionVariant, ExecutionWorkspace};

/// Native selection is distinct from the ordinary GLM launch description.
#[derive(Debug, Clone, Serialize)]
pub struct NativeSelection {
    pub manifest: String,
    pub set_id: String,
}

/// Native EXLR8 trellis prefill activations: BF16 (A16, default) or MXFP8 with
/// per-row per-K32 E8M0 scales (A8, ABI version 2 lane records). Decode and
/// verify always keep A16. Shared by the engine launch flag and `cuteafd plan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PrefillActivations {
    #[default]
    A16,
    A8,
}

impl PrefillActivations {
    pub const fn label(self) -> &'static str {
        match self { Self::A16 => "a16", Self::A8 => "a8" }
    }
}

impl std::fmt::Display for PrefillActivations {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(self.label()) }
}

#[derive(Debug, thiserror::Error)]
#[error("unsupported EXLR8 prefill activations {0:?}: expected a16 or a8")]
pub struct PrefillActivationsError(String);

impl std::str::FromStr for PrefillActivations {
    type Err = PrefillActivationsError;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value { "a16" => Ok(Self::A16), "a8" => Ok(Self::A8), _ => Err(PrefillActivationsError(value.into())) }
    }
}

#[derive(Debug, Serialize)]
pub struct SparkRequirements {
    pub resident_bytes_per_rank: Vec<u64>,
    pub k1_workspace: &'static str,
}

pub const FORMAT: &str = "exlr8-v2";
pub const SCHEME: &str = "exlr8-e4m3-v2";

pub struct Header {
    value: Value,
    start: u64,
    bytes: u64,
}
impl Header {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut size = [0; 8];
        file.read_exact(&mut size)?;
        let size = u64::from_le_bytes(size);
        ensure!(size <= 64 << 20, "oversized EXLR8 header");
        let mut data = vec![0; size as usize];
        file.read_exact(&mut data)?;
        Ok(Self {
            value: serde_json::from_slice(&data)?,
            start: size + 8,
            bytes: file.metadata()?.len(),
        })
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.value["__metadata__"]["format"] == FORMAT,
            "unsupported EXLR8 format {}",
            self.value["__metadata__"]["format"]
        );
        ensure!(
            self.value["__metadata__"]["scheme"] == SCHEME,
            "unsupported EXLR8 scheme {}: add its decoder",
            self.value["__metadata__"]["scheme"]
        );
        Ok(())
    }
    fn extent(&self, name: &str) -> Result<(u64, u64)> {
        let v = &self.value[name];
        let a = v["data_offsets"][0]
            .as_u64()
            .context("missing data offset")?;
        let b = v["data_offsets"][1].as_u64().context("missing data end")?;
        ensure!(
            b >= a && b <= self.bytes.saturating_sub(self.start),
            "invalid EXLR8 tensor extent {name}"
        );
        Ok((self.start + a, b - a))
    }
    fn read(&self, path: &Path, name: &str) -> Result<Vec<u8>> {
        let (offset, length) = self.extent(name)?;
        ensure!(
            length <= 64 << 20,
            "EXLR8 metadata tensor too large: {name}"
        );
        let mut file = File::open(path)?;
        file.seek(SeekFrom::Start(offset))?;
        let mut bytes = vec![0; length as usize];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}

pub fn recognizes(snapshot: &Path) -> Result<bool> {
    let directory = snapshot.join("experts");
    if !directory.is_dir() {
        return Ok(false);
    }
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        if entry
            .file_name()
            .to_string_lossy()
            .starts_with("exlr8-layer-")
            && entry
                .file_name()
                .to_string_lossy()
                .ends_with(".index.safetensors")
        {
            let header = Header::open(&entry.path())?;
            // A recognized container with a new scheme gets a named refusal in inspect.
            return Ok(header.value["__metadata__"]["format"] == FORMAT);
        }
    }
    Ok(false)
}

/// Native header sources; payload shards are deliberately not scanned.
pub fn catalog_headers(snapshot: &Path) -> Result<Vec<PathBuf>> {
    let mut headers = dense::inventory_headers(snapshot)?.into_iter()
        .map(|(path, _, _)| path).collect::<Vec<_>>();
    ensure!(!headers.is_empty(), "EXLR8 dense inventory is empty");
    let indices = files(snapshot, "experts")?.into_iter().filter(|path|
        path.file_name().and_then(|name| name.to_str()).is_some_and(|name|
            name.starts_with("exlr8-layer-") && name.ends_with(".index.safetensors")))
        .collect::<Vec<_>>();
    ensure!(!indices.is_empty(), "EXLR8 expert index inventory is empty");
    for path in &indices { Header::open(path)?.validate()?; }
    headers.extend(indices);
    headers.sort();
    Ok(headers)
}

pub fn inventory(snapshot: &Path, config: Value, needed: impl Fn(&str) -> bool)
    -> Result<super::checkpoint::Checkpoint> {
    use super::checkpoint::{Checkpoint, CheckpointTensor};
    let mut weight_map = BTreeMap::new();
    let mut tensors = Vec::new();
    let mut shard_bytes = 0u64;
    for path in catalog_headers(snapshot)? {
        let shard = path.strip_prefix(snapshot)?.to_str().context("non-UTF8 native shard")?.to_owned();
        shard_bytes = shard_bytes.checked_add(path.metadata()?.len()).context("native inventory overflow")?;
        let native = Header::open(&path)?.value["__metadata__"]["format"] == FORMAT;
        for mut meta in cuteafd_loader_io::read_safetensors_metadata(&path)? {
            // Local native names repeat across shards; bundled plain vision
            // keeps its qualified HF names for the shared encoder loader.
            let name = if native { format!("{shard}::{}", meta.name) } else { meta.name.clone() };
            ensure!(weight_map.insert(name.clone(), shard.clone()).is_none(),
                "duplicate tensor {name} in native shard {shard}");
            if needed(&name) {
                meta.name = name;
                tensors.push(CheckpointTensor { shard: shard.clone(), meta });
            }
        }
    }
    tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
    Ok(Checkpoint { view: None, snapshot: snapshot.to_path_buf(), config, quantize_config: None,
        weight_map, tensors, missing_shards: Vec::new(), shard_bytes })
}

/// Bundled draft layers come from native index headers, not HF name inference.
pub fn draft_layers(snapshot: &Path, config: &Value) -> Result<Vec<usize>> {
    let config = config.get("text_config").unwrap_or(config);
    let backbone = number(config, "num_hidden_layers")?;
    let stages = usize::try_from(config["num_nextn_predict_layers"].as_u64().unwrap_or(0))?;
    let first = number(config, "first_k_dense_replace")?;
    let end = backbone.checked_add(stages).context("EXLR8 draft layer overflow")?;
    let mut layers = Vec::new();
    for path in files(snapshot, "experts")?.into_iter().filter(|path|
        path.to_string_lossy().ends_with(".index.safetensors")) {
        let header = Header::open(&path)?;
        header.validate()?;
        let layer: usize = header.value["__metadata__"]["layer"].as_str()
            .context("EXLR8 expert index missing layer")?.parse()?;
        ensure!(path.file_name().and_then(|name| name.to_str()) ==
            Some(format!("exlr8-layer-{layer:03}.index.safetensors").as_str()),
            "EXLR8 native layer filename disagrees with header");
        layers.push(layer);
    }
    layers.sort_unstable();
    ensure!(layers.iter().copied().eq(first..end),
        "EXLR8 native backbone/MTP layer inventory disagrees with config");
    Ok(layers.into_iter().filter(|&layer| layer >= backbone).collect())
}

#[derive(Debug, Clone, Serialize)]
pub struct DenseOperand {
    pub tensor: String,
    pub shard: String,
    pub encoding: Encoding,
    pub scale: Option<BlockScale>,
    pub shape: Vec<usize>,
    pub bytes: u64,
    pub sharded_side: usize,
    pub channels_per_shard: usize,
    pub rotation: Option<String>,
    pub kernel: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RankBytes {
    pub trellis: u64,
    pub channels: u64,
    pub blocks: u64,
    pub signs: u64,
    pub total: u64,
}
impl RankBytes {
    fn empty() -> Self {
        Self {
            trellis: 0,
            channels: 0,
            blocks: 0,
            signs: 0,
            total: 0,
        }
    }
    fn finish(&mut self) {
        self.total = self.trellis + self.channels + self.blocks + self.signs;
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ManifestPlan {
    pub name: String,
    pub version: String,
    pub set_id: String,
    pub routed_bpw: f64,
    pub widths: BTreeMap<usize, u64>,
    pub ranks: BTreeMap<usize, Vec<RankBytes>>,
    pub shared_bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct Fit {
    pub manifest: String,
    pub rtx: usize,
    pub sparks: usize,
    pub rank_bytes: Vec<u64>,
    pub coordinator_bytes: u64,
    pub coordinator_per_gpu_upper_bound: u64,
    pub weights_fit: bool,
}

#[derive(Debug, Serialize)]
pub struct Exlr8Plan {
    pub format: String,
    pub scheme: String,
    pub selected_manifest: String,
    pub manifest_choice: String,
    pub dense_source: String,
    pub dense: Vec<DenseOperand>,
    pub dense_bytes: u64,
    pub manifests: Vec<ManifestPlan>,
    pub fit: Vec<Fit>,
    pub selected_weights_fit: bool,
    pub missing_kernels: Vec<String>,
    pub supported: bool,
    pub notes: Vec<String>,
}
impl Exlr8Plan {
    pub fn render(&self) -> String {
        let mut text = format!("EXLR8 {} / {}: unsupported (planner only)\nManifest: {}\n{}\nCoordinator dense: {} bytes ({})\n",
            self.format, self.scheme, self.selected_manifest, self.manifest_choice, self.dense_bytes, self.dense_source);
        for operand in &self.dense {
            text.push_str(&format!(
                "  {} {:?} {:?} scale={:?}: {} bytes{}\n",
                operand.tensor,
                operand.shape,
                operand.encoding,
                operand.scale,
                operand.bytes,
                operand
                    .kernel
                    .as_ref()
                    .map(|k| format!("; add kernel {k}"))
                    .unwrap_or_default()
            ));
        }
        text.push_str("Weight-only fit (no KV/workspace/drafter admission; 2 RTX conservatively replicates dense):\n");
        for fit in &self.fit {
            text.push_str(&format!("  {} {} RTX + {} Sparks: ranks {:?} bytes; coordinator {} bytes/GPU upper bound; {}\n",
                fit.manifest, fit.rtx, fit.sparks, fit.rank_bytes, fit.coordinator_per_gpu_upper_bound,
                if fit.weights_fit { "weights fit" } else { "does not fit" }));
        }
        for kernel in &self.missing_kernels {
            text.push_str(&format!("unsupported: add kernel {kernel}\n"));
        }
        for note in &self.notes {
            text.push_str(&format!("note: {note}\n"));
        }
        text
    }
}

/// Expert geometry from the family's typed HF configuration reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertGeometry {
    pub hidden: usize,
    pub intermediate: usize,
    pub experts: usize,
    /// Served backbone extent; MTP is validated separately, not charged to DFlash2.
    pub layers: usize,
    pub first: usize,
    pub mtp_layers: usize,
}

impl ExpertGeometry {
    pub fn from_hf(config: &Value) -> Result<Self> {
        match architecture(config)? {
            "glm5" => {
                let text = config.get("text_config").unwrap_or(config);
                let layers = number(text, "num_hidden_layers")?;
                let first = text.get("mlp_layer_types").and_then(Value::as_array)
                    .and_then(|types| types.iter().position(|t| t.as_str() == Some("sparse")))
                    .unwrap_or_else(|| text.get("first_k_dense_replace").and_then(Value::as_u64).unwrap_or(0) as usize);
                let mtp_layers = text.get("num_nextn_predict_layers")
                    .map(|_| number(text, "num_nextn_predict_layers")).transpose()?.unwrap_or(0);
                Ok(Self {
                    hidden: number(text, "hidden_size")?,
                    intermediate: number(text, "moe_intermediate_size")?,
                    experts: number(text, "n_routed_experts")?,
                    layers,
                    first,
                    mtp_layers,
                })
            }
            _ => {
                let text = config.get("text_config").unwrap_or(config);
                let layers = number(text, "num_hidden_layers")?;
                let layer_types = text.get("layer_types").and_then(Value::as_array)
                    .context("glm5_next config lacks layer_types")?;
                ensure!(layer_types.len() == layers, "glm5_next layer_types length mismatch");
                let mlp_types = text.get("mlp_layer_types").and_then(Value::as_array)
                    .context("glm5_next config lacks mlp_layer_types")?;
                ensure!(mlp_types.len() == layers, "glm5_next mlp_layer_types length mismatch");
                let dense: Vec<bool> = mlp_types.iter().map(|v| match v.as_str() {
                    Some("dense") => Ok(true),
                    Some("sparse") => Ok(false),
                    other => bail!("unknown glm5_next mlp_layer_types entry {other:?}"),
                }).collect::<Result<_>>()?;
                let first = dense.iter().position(|&d| !d).context("EXLR8 requires routed layers")?;
                ensure!(dense[first..].iter().all(|&d| !d),
                    "EXLR8 routed layers must follow the dense prefix");
                let mtp_layers = text.get("num_nextn_predict_layers")
                    .map(|_| number(text, "num_nextn_predict_layers")).transpose()?.unwrap_or(0);
                Ok(Self {
                    hidden: number(text, "hidden_size")?,
                    intermediate: number(text, "moe_intermediate_size")?,
                    experts: number(text, "n_routed_experts")?,
                    layers,
                    first,
                    mtp_layers,
                })
            }
        }
    }
}

/// Resolve the native EXLR8 family from its checkpoint configuration without tensor reads.
pub fn architecture(config: &Value) -> Result<&'static str> {
    match config["architectures"].as_array().and_then(|a| {
        (a.len() == 1).then(|| a[0].as_str()).flatten()
    }) {
        Some("GlmMoeDsaForCausalLM") => Ok("glm5"),
        Some("Glm5NextForConditionalGeneration") => Ok("glm5_flash"),
        _ => bail!("unsupported EXLR8 architecture {}", config["architectures"]),
    }
}

fn number(config: &Value, key: &str) -> Result<usize> {
    usize::try_from(
        config[key]
            .as_u64()
            .with_context(|| format!("missing geometry {key}"))?,
    )
    .context("geometry overflow")
}

fn files(snapshot: &Path, directory: &str) -> Result<Vec<PathBuf>> {
    let mut files = std::fs::read_dir(snapshot.join(directory))?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    files.retain(|path| path.extension().is_some_and(|ext| ext == "safetensors"));
    files.sort();
    Ok(files)
}

pub fn source_names(metadata: &Value) -> Result<Option<BTreeMap<String, String>>> {
    metadata.get("source_names").map(|names| {
        let names: BTreeMap<String, String> = serde_json::from_str(
            names.as_str().context("EXLR8 source_names must be JSON text")?)?;
        ensure!(names.values().all(|name| !name.is_empty()), "empty EXLR8 source name");
        Ok(names)
    }).transpose()
}

pub fn logical_name(metadata: &Value, sources: Option<&BTreeMap<String, String>>,
    layer: Option<usize>, stem: &str, weight: bool) -> Result<String> {
    if let Some(sources) = sources {
        return sources.get(stem).cloned()
            .with_context(|| format!("EXLR8 source_names lacks {stem}"));
    }
    let tail = if weight { format!("{stem}.weight") } else { stem.into() };
    if tail.starts_with("model.") || tail == "lm_head.weight" { return Ok(tail); }
    Ok(match layer {
        Some(layer) => format!("{}{layer}.{tail}",
            metadata["tensor_prefix"].as_str().unwrap_or("model.layers.")),
        None => format!("model.{tail}"),
    })
}

pub fn dense_operands(snapshot: &Path, layers: usize) -> Result<Vec<DenseOperand>> {
    let mut operands = Vec::new();
    for path in files(snapshot, "dense")? {
        let header = Header::open(&path)?;
        header.validate()?;
        let metadata = &header.value["__metadata__"];
        let layer = metadata["layer"]
            .as_str()
            .map(str::parse::<usize>)
            .transpose()?;
        if layer.is_some_and(|layer| layer >= layers) {
            continue;
        }
        let entries = header
            .value
            .as_object()
            .context("header must be an object")?;
        let sources = source_names(metadata)?;
        let rotations = metadata["rotations"]
            .as_str()
            .unwrap_or("attn_in,q_resid,mlp_in")
            .split(',')
            .collect::<Vec<_>>();
        let mut claimed = BTreeSet::new();
        for name in entries.keys().filter(|name| name.ends_with(".record")) {
            ensure!(
                entries[name]["dtype"] == "I64" && entries[name]["shape"] == serde_json::json!([8]),
                "invalid dense record {name}"
            );
            let data = header.read(&path, name)?;
            ensure!(data.len() == 64, "invalid dense record length {name}");
            let r = data
                .chunks_exact(8)
                .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
                .collect::<Vec<_>>();
            ensure!(
                r.iter().all(|v| *v >= 0) && r[1] > 0 && r[2] > 0 && r[4] <= 2,
                "invalid dense record fields {name}: {r:?}"
            );
            let (encoding, suffixes, kernel): (Encoding, &[&str], Option<&str>) = match r[0] {
                1 => {
                    ensure!(
                        (2..=4).contains(&r[3]) && r[6] as usize <= rotations.len(),
                        "invalid dense trellis width/rotation {name}"
                    );
                    (
                        Encoding::Trellis {
                            k: r[3] as usize,
                            codebook: TrellisCodebook::E4M3,
                            rotation: r[6] as usize,
                        },
                        &["trellis", "suh", "svh"],
                        Some("trellis_linear_e4m3_sm120_with_rotation_ids"),
                    )
                }
                2 => (
                    Encoding::Int4 { group: 32 },
                    &["q4", "s4"],
                    Some("int4_g32_linear_sm120"),
                ),
                3 => (
                    Encoding::E4m3,
                    &["fp8", "e8m0"],
                    Some("mxfp8_linear_e8m0_k32_sm120"),
                ),
                4 => (Encoding::E4m3, &["fp8", "scale"], None),
                5 => (
                    Encoding::E4m3,
                    &["fp8", "scale"],
                    Some("fp8_row_embedding_lm_head_sm120"),
                ),
                6 => (Encoding::Bf16, &["bf16"], None),
                7 => (Encoding::F32, &["fp32"], None),
                other => {
                    bail!("unsupported dense encoding {other} in {name}: add its native kernel")
                }
            };
            let stem = name.trim_end_matches(".record");
            let mut bytes = 0;
            for suffix in suffixes {
                let member = format!("{stem}.{suffix}");
                bytes += header.extent(&member)?.1;
                claimed.insert(member);
            }
            let scale = if matches!(r[0], 2..=5) {
                let (suffix, encoding, rows, cols) = match r[0] {
                    2 => ("s4", ScaleEncoding::F16, 1, 32),
                    3 => ("e8m0", ScaleEncoding::Ue8m0, 1, 32),
                    4 => ("scale", ScaleEncoding::F32, 128, 128),
                    _ => ("scale", ScaleEncoding::F32, 1, r[2] as usize),
                };
                Some(BlockScale {
                    tensor: suffix.into(),
                    encoding,
                    direction: ScaleDirection::Multiply,
                    rows: RowTiling::Uniform { rows },
                    cols,
                    grid: serde_json::from_value(
                        entries[&format!("{stem}.{suffix}")]["shape"].clone(),
                    )?,
                })
            } else {
                None
            };
            let tensor = logical_name(metadata, sources.as_ref(), layer, stem, true)?;
            operands.push(DenseOperand {
                tensor,
                shard: path.strip_prefix(snapshot)?.display().to_string(),
                encoding,
                scale,
                shape: vec![r[1] as usize, r[2] as usize],
                bytes,
                sharded_side: r[4] as usize,
                channels_per_shard: r[5] as usize,
                rotation: if r[6] == 0 {
                    None
                } else {
                    Some(rotations[r[6] as usize - 1].trim().to_string())
                },
                kernel: kernel.map(str::to_string),
            });
            claimed.insert(name.clone());
            claimed.insert(format!("{stem}.checksum"));
        }
        for (name, value) in entries {
            if name.starts_with("__") || claimed.contains(name) {
                continue;
            }
            let encoding = match value["dtype"].as_str() {
                Some("BF16") => Encoding::Bf16,
                Some("F32") => Encoding::F32,
                Some("F16") => Encoding::F16,
                other => bail!("unsupported unrecorded dense tensor {name}: {other:?}"),
            };
            let tensor = logical_name(metadata, sources.as_ref(), layer, name, false)?;
            let shape = serde_json::from_value(value["shape"].clone())?;
            operands.push(DenseOperand {
                tensor,
                shard: path.strip_prefix(snapshot)?.display().to_string(),
                encoding,
                scale: None,
                shape,
                bytes: header.extent(name)?.1,
                sharded_side: 0,
                channels_per_shard: 0,
                rotation: None,
                kernel: None,
            });
        }
    }
    Ok(operands)
}

fn width(value: &Value, stored: &BTreeSet<usize>, context: &str) -> Result<usize> {
    let k = value.as_u64().context("manifest width must be unsigned")? as usize;
    ensure!(
        stored.contains(&k) && (2..=4).contains(&k),
        "{context}: manifest requests absent K{k}"
    );
    Ok(k)
}

pub struct Layer {
    pub id: usize,
    pub widths: BTreeSet<usize>,
    pub shared_widths: BTreeSet<usize>,
}
/// Discover published manifest names; widths and TP1..8 byte inventory come from `inspect`.
pub fn manifest_names(snapshot: &Path) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(snapshot.join("manifests"))? {
        let entry = entry?;
        let filename = entry.file_name();
        let Some(name) = filename.to_str().and_then(|name| name.strip_prefix("exlr8-manifest-"))
            .and_then(|name| name.strip_suffix(".json")) else { continue; };
        manifest_identity(snapshot, name)?;
        names.push(name.to_owned());
    }
    names.sort();
    ensure!(!names.is_empty(), "EXLR8 checkpoint has no published manifests");
    Ok(names)
}

pub fn manifest_identity(snapshot: &Path, name: &str) -> Result<(Value, String)> {
    use sha2::{Digest, Sha256};
    ensure!(!name.is_empty() && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_'),
        "manifest must be a published name, not a path");
    let mut bytes = Vec::new();
    File::open(snapshot.join(format!("manifests/exlr8-manifest-{name}.json")))?
        .take((64 << 20) + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 64 << 20, "oversized EXLR8 manifest");
    let value: Value = serde_json::from_slice(&bytes)?;
    ensure!(value["format"] == "exlr8-v2-manifest" && value["name"] == name,
        "invalid EXLR8 manifest identity");
    let set_id = value["set_id"].as_str().context("missing manifest set_id")?;
    ensure!(set_id.len() == 64 && set_id.bytes().all(|c| c.is_ascii_hexdigit()), "invalid EXLR8 set_id");
    Ok((value, format!("{:x}", Sha256::digest(&bytes))))
}

pub fn manifest(
    snapshot: &Path,
    name: &str,
    hidden: usize,
    units: usize,
    experts: usize,
    layers: &[Layer],
) -> Result<ManifestPlan> {
    let value = manifest_identity(snapshot, name)?.0;
    let set_id = value["set_id"]
        .as_str()
        .context("missing manifest set_id")?
        .to_owned();
    ensure!(
        set_id.len() == 64 && set_id.bytes().all(|c| c.is_ascii_hexdigit()),
        "invalid EXLR8 set_id"
    );
    let mut ranks = (1..=8)
        .map(|n| (n, vec![RankBytes::empty(); n]))
        .collect::<BTreeMap<_, _>>();
    let mut widths = BTreeMap::new();
    let mut shared_bytes = 0;
    for layer in layers {
        let l = &value["layers"][layer.id.to_string()];
        let mut selected = Vec::new();
        for projection in ["gate", "up", "down"] {
            let rows = l[projection]
                .as_array()
                .with_context(|| format!("missing {projection} layer {}", layer.id))?;
            ensure!(rows.len() == experts, "manifest expert count mismatch");
            for (e, row) in rows.iter().enumerate() {
                if projection != "down" {
                    ensure!(
                        row.as_array().is_some_and(|r| r.len() == units),
                        "manifest unit count mismatch"
                    );
                }
                for u in 0..units {
                    let k = width(
                        if projection == "down" { row } else { &row[u] },
                        &layer.widths,
                        projection,
                    )?;
                    *widths.entry(k).or_insert(0) += 1;
                    selected.push((e, u, projection, k));
                }
            }
            let shared = &l["shared"][projection];
            if projection != "down" {
                ensure!(
                    shared.as_array().is_some_and(|r| r.len() == units),
                    "manifest shared unit count mismatch"
                );
            }
            let mut tiers = BTreeSet::new();
            for u in 0..units {
                let k = width(
                    if projection == "down" {
                        shared
                    } else {
                        &shared[u]
                    },
                    &layer.shared_widths,
                    "shared",
                )?;
                shared_bytes += (hidden * 16 * k + 128 * 2) as u64;
                tiers.insert(k);
            }
            shared_bytes += (tiers.len() * (hidden / 128) * 2) as u64;
        }
        shared_bytes += (2 * hidden) as u64;
        for (&n, sizes) in &mut ranks {
            let mut blocks = BTreeSet::new();
            for &(e, u, projection, k) in &selected {
                let rank = owner(units, e, u, layer.id, n);
                sizes[rank].trellis += (hidden * 16 * k) as u64;
                sizes[rank].channels += 128 * 2;
                if blocks.insert((rank, e, projection, k)) {
                    sizes[rank].blocks += (hidden / 128 * 2) as u64;
                }
            }
            for size in sizes {
                size.signs += (2 * hidden) as u64;
                size.finish();
            }
        }
    }
    let count = widths.values().sum::<u64>();
    ensure!(count > 0, "empty EXLR8 manifest");
    let routed_bpw = widths
        .iter()
        .map(|(k, count)| (*k as u64 * count) as f64)
        .sum::<f64>()
        / count as f64;
    Ok(ManifestPlan {
        name: name.into(),
        version: value["version"]
            .as_str()
            .context("missing manifest version")?
            .into(),
        set_id,
        routed_bpw,
        widths,
        ranks,
        shared_bytes,
    })
}

/// EXLR8 FORMAT.md unit ownership, independent of any precomputed index slice.
pub fn owner(units: usize, expert: usize, unit: usize, layer: usize, ranks: usize) -> usize {
    cuteafd_core::tp_units::unit_owner(cuteafd_core::tp_units::UnitRule::Rotated,
        units, expert, unit, layer, ranks).expect("validated EXLR8 unit geometry")
}

fn geometry(
    snapshot: &Path,
    config: &Value,
    hidden: usize,
    units: usize,
    experts: usize,
    count: usize,
    first: usize,
) -> Result<Vec<Layer>> {
    let mut layers = Vec::new();
    for layer in first..count {
        let path = snapshot.join(format!("experts/exlr8-layer-{layer:03}.index.safetensors"));
        let header = Header::open(&path)?;
        header.validate()?;
        let metadata = &header.value["__metadata__"];
        let text = config.get("text_config").unwrap_or(config);
        for (key, expected) in [
            ("hidden_size", hidden),
            ("moe_intermediate_size", units * 128),
            ("n_routed_experts", experts),
            ("num_hidden_layers", number(text, "num_hidden_layers")?),
            ("first_moe_layer", first),
        ] {
            if let Some(declared) = metadata.get(key) {
                let declared = declared.as_str().context("EXLR8 geometry metadata must be a string")?
                    .parse::<usize>()?;
                ensure!(declared == expected,
                    "EXLR8 geometry {key}: metadata {declared} != config {expected}");
            }
        }
        ensure!(
            header.value["signs.in"]["shape"] == serde_json::json!([hidden])
                && header.value["signs.out"]["shape"] == serde_json::json!([hidden]),
            "EXLR8 hidden signs mismatch"
        );
        let parse_widths = |name: &str| -> Result<BTreeSet<usize>> {
            metadata[name]
                .as_str()
                .context("missing width list")?
                .split(',')
                .map(|k| k.parse::<usize>().context("invalid width"))
                .collect()
        };
        let widths = parse_widths("widths")?;
        let shared_widths = parse_widths("shared_widths")?;
        for (prefix, es, ks) in [("", experts, &widths), ("shared.", 1, &shared_widths)] {
            for &k in ks {
                ensure!((2..=4).contains(&k), "unsupported EXLR8 K{k}: add decoder");
                let index = format!("{prefix}k{k}.index");
                ensure!(
                    header.value[&index]["shape"] == serde_json::json!([es, 3, units, 2]),
                    "EXLR8 index geometry mismatch {index}"
                );
                for (projection, channel, block) in [
                    ("gate", "svh", "su_block"),
                    ("up", "svh", "su_block"),
                    ("down", "suh", "sv_block"),
                ] {
                    ensure!(
                        header.value[format!("{prefix}k{k}.{projection}.{channel}")]["shape"]
                            == serde_json::json!([es, units * 128]),
                        "EXLR8 channel geometry mismatch"
                    );
                    ensure!(
                        header.value[format!("{prefix}k{k}.{projection}.{block}")]["shape"]
                            == serde_json::json!([es, hidden / 128]),
                        "EXLR8 block geometry mismatch"
                    );
                }
                let raw = header.read(&path, &index)?;
                ensure!(
                    raw.len() == es * 3 * units * 2 * 8,
                    "EXLR8 index length mismatch"
                );
                let weight_path =
                    snapshot.join(format!("experts/exlr8-layer-{layer:03}.k{k}.safetensors"));
                let weight = Header::open(&weight_path)?;
                weight.validate()?;
                let bytes = (hidden * 16 * k) as u64;
                let stride = if weight.value["__metadata__"]["pad_halves"] == "true" {
                    bytes.div_ceil(65536) * 65536
                } else {
                    bytes
                };
                for e in 0..es {
                    for p in 0..3 {
                        for u in 0..units {
                            let start = ((e * 3 + p) * units + u) * 16;
                            let offset =
                                u64::from_le_bytes(raw[start..start + 8].try_into().unwrap());
                            let length =
                                u64::from_le_bytes(raw[start + 8..start + 16].try_into().unwrap());
                            let stem = ["gate", "up", "down"][p];
                            let (base, extent) =
                                weight.extent(&format!("{prefix}trellis.{stem}"))?;
                            ensure!(
                                offset == base + (e * units + u) as u64 * stride
                                    && length == bytes
                                    && offset + length <= base + extent,
                                "EXLR8 index range mismatch layer {layer} K{k} e{e} u{u} {stem}"
                            );
                        }
                    }
                }
            }
        }
        layers.push(Layer {
            id: layer,
            widths,
            shared_widths,
        });
    }
    Ok(layers)
}

pub fn inspect(
    snapshot: &Path,
    selected: &str,
    sparks: usize,
    rtx: usize,
    spark_budgets: &[u64],
    coordinator_budget: u64,
) -> Result<Exlr8Plan> {
    ensure!(
        (1..=2).contains(&rtx) && sparks <= 8,
        "EXLR8 layout needs 1-2 RTX and 0-8 Sparks"
    );
    let config = read_json(&snapshot.join("config.json"))?;
    let cfg = ExpertGeometry::from_hf(&config)?;
    let ExpertGeometry { hidden, intermediate, experts, layers: count, first, .. } = cfg;
    ensure!(
        hidden > 0
            && hidden % 128 == 0
            && intermediate > 0
            && intermediate % 128 == 0
            && experts > 0
            && count > first,
        "invalid EXLR8 geometry"
    );
    let layers = geometry(
        snapshot,
        &config,
        hidden,
        intermediate / 128,
        experts,
        count.checked_add(cfg.mtp_layers).context("EXLR8 layer extent overflow")?,
        first,
    )?;
    // Validate checkpoint MTP records, but retain backbone-only serving fit bytes.
    let layers = layers.into_iter().filter(|layer| layer.id < count).collect::<Vec<_>>();
    let dense = dense_operands(snapshot, count)?;
    let dense_source = "checkpoint native EXLR8 records (no BF16 conversion)".to_owned();
    let names = manifest_names(snapshot)?;
    ensure!(names.iter().any(|name| name == selected),
        "EXLR8 selected manifest {selected:?} is absent; published manifests: {}", names.join(", "));
    let mut manifests = Vec::new();
    for name in names {
        manifests.push(manifest(
            snapshot,
            &name,
            hidden,
            intermediate / 128,
            experts,
            &layers,
        )?);
    }
    ensure!(
        manifests.iter().all(|m| m.set_id == manifests[0].set_id),
        "manifest weight set_id mismatch"
    );
    let dense_bytes = dense.iter().map(|d| d.bytes).sum::<u64>();
    let mut fit = Vec::new();
    for manifest in &manifests {
        for rtx in 1..=2 {
            for sparks in 0..=8 {
                let coordinator_bytes = dense_bytes + manifest.shared_bytes;
                let rank_bytes = if sparks == 0 {
                    vec![]
                } else {
                    manifest.ranks[&sparks].iter().map(|r| r.total).collect()
                };
                let local = if sparks == 0 {
                    manifest.ranks[&rtx].iter().map(|r| r.total).max().unwrap()
                } else {
                    0
                };
                let per_gpu = dense_bytes + manifest.shared_bytes.div_ceil(rtx as u64) + local;
                fit.push(Fit {
                    manifest: manifest.name.clone(),
                    rtx,
                    sparks,
                    rank_bytes: rank_bytes.clone(),
                    coordinator_bytes,
                    coordinator_per_gpu_upper_bound: per_gpu,
                    weights_fit: per_gpu <= coordinator_budget
                        && rank_bytes.iter().enumerate().all(|(rank, bytes)| spark_budgets.get(rank).is_some_and(|cap| *bytes <= *cap)),
                });
            }
        }
    }
    let selected_weights_fit = fit
        .iter()
        .find(|f| f.manifest == selected && f.rtx == rtx && f.sparks == sparks)
        .unwrap()
        .weights_fit;
    let mut missing = dense
        .iter()
        .filter_map(|d| d.kernel.clone())
        .collect::<BTreeSet<_>>();
    for manifest in &manifests {
        for k in manifest.widths.keys() {
            missing.insert(format!("exlr8_unit_experts_k{k}_a16_sm121_and_sm120"));
        }
    }
    Ok(Exlr8Plan { format:FORMAT.into(), scheme:SCHEME.into(), selected_manifest:selected.into(),
        manifest_choice:"Published checkpoint manifests are independent width selections; no alias or synthesized mixed-width profile is applied.".into(),
        dense_source, dense, dense_bytes, manifests, fit, selected_weights_fit,
        missing_kernels:missing.into_iter().collect(), supported:false,
        notes:vec![format!("{count} backbone layers and {} checkpoint MTP layers inventoried; DFlash2 serving does not execute MTP. Shared experts remain on coordinator.", cfg.mtp_layers),
            "Rank bytes = selected unit payloads + selected channel vectors + deduplicated projection/width block scales + signs. Index/checksum/error-table staging is not resident weight storage.".into(),
            "Fit is weight-only, not serving admission: no kernels, descriptors, KV, workspaces, graphs or drafter charged. Two-RTX coordinator bound replicates dense and splits shared experts.".into(),
            "TP1..8 inventory is supported; serving admission additionally requires native family adapters and published kernels.".into()] })
}

