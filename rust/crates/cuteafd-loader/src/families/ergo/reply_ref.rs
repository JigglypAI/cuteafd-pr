//! The reply-reference sidecar reader and the Spark rank's slice of it (RFC #573 section 3).
//!
//! A Spark rank derives its canonical directions `q_r = bf16(normalize(W_r m_h[U_r]))` at
//! startup from the package's sidecar means and its own resident down weights. This module
//! owns the checkpoint side of that: opening the sidecar against the manifest's `reply_ref`
//! entry (payload sha256, metadata and geometry; refusals `SidecarDigest`, `UnknownSchema`,
//! `SourceMismatch`), reading one layer's means and row counts, cutting a rank's input
//! `m_h[U_r]` in ascending source-column order, and the content-addressed identity of the
//! down weights the directions come from (`IdentityUnverified`).
use crate::plan::checkpoint::{mc::ReplyRef, CheckpointView};
use anyhow::{ensure, Context, Result};
use cuteafd_core::spark_reply::ReplyTransformRefusal as Refusal;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

/// The identity mode of weights named by their published sha256 (RFC #573 R3 section 6).
pub const IDENTITY_CONTENT_ADDRESSED: &str = "content-addressed";

/// The package's own inventory of its shards (`quantization/repack_layout.py`).
const LAYOUT_FILE: &str = "layout-repack.json";
const LAYOUT_SCHEMA: &str = "cuteafd-quant-layout-repack-v1";

/// One tensor's validated position in the sidecar file.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Extent {
    /// Absolute file offset.
    start: u64,
    bytes: u64,
}

impl Extent {
    /// The file extent of header `data_offsets`, or `None` unless they span exactly `bytes`
    /// inside the file.
    fn checked(data_start: u64, offsets: &[u64], bytes: u64, file_bytes: u64) -> Option<Self> {
        let &[first, last] = offsets else { return None };
        (last.checked_sub(first)? == bytes && data_start.checked_add(last)? <= file_bytes)
            .then_some(Self { start: data_start.checked_add(first)?, bytes })
    }
}

/// An opened, verified sidecar.
#[derive(Debug)]
pub struct Sidecar {
    path: PathBuf,
    entry: ReplyRef,
    tensors: BTreeMap<String, Extent>,
}

/// One routed layer's source down-input means `[experts, intermediate]` and natural row
/// counts `[experts]`.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerMeans {
    pub experts: usize,
    pub intermediate: usize,
    pub mean: Vec<f32>,
    pub rows: Vec<i32>,
}

fn refuse(refusal: Refusal, detail: impl std::fmt::Display) -> anyhow::Error {
    anyhow::Error::new(refusal).context(detail.to_string())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

impl Sidecar {
    /// Opens the view's sidecar. `Ok(None)` when the manifest has no `reply_ref` entry.
    pub fn open_view(view: &CheckpointView) -> Result<Option<Self>> {
        view.reply_ref().map(|entry| Self::open(view.snapshot(), entry)).transpose()
    }

    /// Opens and verifies `snapshot/entry.file`: the whole payload's sha256 against the
    /// manifest, the `__metadata__` schema and source, and every covered layer's two
    /// tensors at their exact dtype and shape.
    pub fn open(snapshot: &Path, entry: &ReplyRef) -> Result<Self> {
        let path = snapshot.join(&entry.file);
        let mut file = File::open(&path).with_context(|| format!("opening reply_ref sidecar {}", path.display()))?;
        let mut hash = Sha256::new();
        std::io::copy(&mut file, &mut hash).with_context(|| format!("hashing {}", path.display()))?;
        let digest = hex(&hash.finalize());
        if digest != entry.sha256 {
            return Err(refuse(Refusal::SidecarDigest,
                format!("reply_ref sidecar sha256 {digest} differs from the manifest's {}", entry.sha256)));
        }
        file.seek(SeekFrom::Start(0))?;
        let mut size = [0u8; 8];
        file.read_exact(&mut size)?;
        let header_bytes = u64::from_le_bytes(size);
        ensure!(header_bytes <= 64 << 20, "reply_ref sidecar header of {header_bytes} B is implausible");
        let mut header = vec![0u8; header_bytes as usize];
        file.read_exact(&mut header)?;
        let header: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&header).context("decoding the reply_ref sidecar header")?;
        let metadata = header.get("__metadata__").and_then(|v| v.as_object())
            .ok_or_else(|| refuse(Refusal::UnknownSchema, "reply_ref sidecar has no __metadata__"))?;
        let field = |name: &str| metadata.get(name).and_then(|v| v.as_str()).unwrap_or_default();
        if field("schema") != entry.schema {
            return Err(refuse(Refusal::UnknownSchema, format!("reply_ref sidecar schema {:?}", field("schema"))));
        }
        if field("source_repo") != entry.source.repo || field("source_revision") != entry.source.revision {
            return Err(refuse(Refusal::SourceMismatch, format!("reply_ref sidecar source {}@{}",
                field("source_repo"), field("source_revision"))));
        }
        let data_start = 8 + header_bytes;
        let file_bytes = file.metadata()?.len();
        let mut tensors = BTreeMap::new();
        for &layer in &entry.layers {
            let (mean, rows) = ReplyRef::tensor_names(layer);
            for (name, dtype, shape) in [(mean, "F32", vec![entry.experts, entry.intermediate]),
                (rows, "I32", vec![entry.experts])] {
                let tensor = header.get(&name).ok_or_else(|| refuse(Refusal::SidecarDigest,
                    format!("reply_ref sidecar lacks {name}")))?;
                let actual_shape: Vec<usize> = serde_json::from_value(tensor["shape"].clone()).unwrap_or_default();
                let offsets: Vec<u64> = serde_json::from_value(tensor["data_offsets"].clone()).unwrap_or_default();
                let extent = shape.iter().try_fold(4u64, |bytes, &n| bytes.checked_mul(n as u64))
                    .and_then(|bytes| Extent::checked(data_start, &offsets, bytes, file_bytes));
                let Some(extent) = extent.filter(|_| tensor["dtype"] == dtype && actual_shape == shape) else {
                    return Err(refuse(Refusal::SidecarDigest, format!("reply_ref sidecar tensor {name} differs from \
                        {dtype} {shape:?} (dtype {}, shape {actual_shape:?}, offsets {offsets:?})", tensor["dtype"])));
                };
                tensors.insert(name, extent);
            }
        }
        Ok(Self { path, entry: entry.clone(), tensors })
    }

    pub fn entry(&self) -> &ReplyRef { &self.entry }

    fn read(&self, name: &str) -> Result<Vec<u8>> {
        let extent = self.tensors.get(name).with_context(|| format!("reply_ref sidecar has no {name}"))?;
        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(extent.start))?;
        let mut bytes = vec![0u8; extent.bytes as usize];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    /// One covered layer's means and row counts.
    pub fn layer(&self, layer: usize) -> Result<LayerMeans> {
        ensure!(self.entry.covers(layer), "reply_ref sidecar does not cover layer {layer}");
        let (mean, rows) = ReplyRef::tensor_names(layer);
        let words = |bytes: Vec<u8>| bytes.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect::<Vec<_>>();
        Ok(LayerMeans {
            experts: self.entry.experts,
            intermediate: self.entry.intermediate,
            mean: words(self.read(&mean)?).into_iter().map(f32::from_le_bytes).collect(),
            rows: words(self.read(&rows)?).into_iter().map(i32::from_le_bytes).collect(),
        })
    }
}

impl LayerMeans {
    /// The rank's input `m_h[U_r]` for `expert`: the source columns of every owned unit
    /// (`units`, unit indices of `unit_columns` columns, ascending), or the whole row when
    /// the rank owns the expert outright (`None`).
    pub fn rank_input(&self, expert: usize, units: Option<&[usize]>, unit_columns: usize) -> Result<Vec<f32>> {
        ensure!(expert < self.experts, "reply_ref expert {expert} outside {}", self.experts);
        let row = &self.mean[expert * self.intermediate..(expert + 1) * self.intermediate];
        let Some(units) = units else { return Ok(row.to_vec()) };
        ensure!(unit_columns > 0 && units.windows(2).all(|w| w[0] < w[1]), "reply_ref rank units must ascend");
        let mut out = Vec::with_capacity(units.len() * unit_columns);
        for &unit in units {
            let columns = unit * unit_columns..(unit + 1) * unit_columns;
            ensure!(columns.end <= self.intermediate, "reply_ref unit {unit} outside the intermediate width");
            out.extend_from_slice(&row[columns]);
        }
        Ok(out)
    }

    /// Experts with fewer natural rows than `min_rows` (they need the weights-only fallback).
    pub fn sparse(&self, min_rows: u32) -> Vec<usize> {
        self.rows.iter().enumerate().filter(|(_, &r)| i64::from(r) < i64::from(min_rows)).map(|(e, _)| e).collect()
    }
}

/// The sha256 the package declares for each shard whose file here has the declared size.
fn declared_digests(snapshot: &Path) -> Result<BTreeMap<String, String>> {
    #[derive(serde::Deserialize)]
    struct Shard { bytes: u64, sha256: String }
    #[derive(serde::Deserialize)]
    struct Layout { schema: String, files: BTreeMap<String, Shard> }
    let path = snapshot.join(LAYOUT_FILE);
    let layout: Layout = serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?)
        .with_context(|| format!("decoding {}", path.display()))?;
    ensure!(layout.schema == LAYOUT_SCHEMA, "{LAYOUT_FILE} has schema {:?}", layout.schema);
    Ok(layout.files.into_iter()
        .filter(|(name, shard)| std::fs::metadata(snapshot.join(name)).is_ok_and(|m| m.is_file() && m.len() == shard.bytes))
        .map(|(name, shard)| (name, shard.sha256)).collect())
}

/// Each shard's published sha256: the name of its blob in the snapshot's own immutable store
/// ([`crate::published_blob`], the HF and SparkNest cache layout), or in a plain copy the
/// digest the package declares for a file of that size. Both name the same payload, so a
/// copy and a cache snapshot agree; neither is rehashed here.
fn published_digests(snapshot: &Path, shards: &std::collections::BTreeSet<String>) -> Result<Vec<String>> {
    let mut declared = None;
    shards.iter().map(|shard| {
        let store = match crate::published_blob::published_payload_sha256(snapshot, shard) {
            Ok(oid) => return Ok(oid),
            Err(error) => error,
        };
        if declared.is_none() { declared = Some(declared_digests(snapshot)); }
        match declared.as_ref().expect("just read") {
            Ok(digests) => digests.get(shard).cloned().ok_or_else(|| refuse(Refusal::IdentityUnverified,
                format!("{shard}: {store:#}; {LAYOUT_FILE} declares no such file of this size"))),
            Err(error) => Err(refuse(Refusal::IdentityUnverified, format!("{shard}: {store:#}; {error:#}"))),
        }
    }).collect()
}

/// What `view`'s location offers `mean`: the manifest's entry, the sidecar file and the
/// identity of every covered layer's down weights. A snapshot without any of those shards is
/// metadata for a plan, and is judged by its entry alone. The payload is verified when a
/// Spark opens it.
pub fn sidecar(view: &CheckpointView) -> super::replies::SidecarState {
    use super::replies::SidecarState as State;
    let Some(entry) = view.reply_ref() else { return State::Absent };
    let snapshot = view.snapshot();
    let Ok(shards) = down_shards(view, &entry.layers) else { return State::Unverified };
    if !shards.iter().any(|shard| snapshot.join(shard).exists()) {
        return State::Ready;
    }
    if snapshot.join(&entry.file).is_file() && published_digests(snapshot, &shards).is_ok() {
        State::Ready
    } else {
        State::Unverified
    }
}

/// The expert shards holding `layers`' routed down projections.
fn down_shards(view: &CheckpointView, layers: &[usize]) -> Result<std::collections::BTreeSet<String>> {
    let weights = view.weight_map().ok_or_else(|| refuse(Refusal::IdentityUnverified, "the view has no weight index"))?;
    let mut shards = std::collections::BTreeSet::new();
    for &layer in layers {
        let prefix = format!("layers.{layer}.feed_forward.experts.");
        let down: Vec<&String> = weights.iter()
            .filter(|(name, _)| name.strip_prefix(&prefix).is_some_and(|rest| rest.contains(".down_proj.")))
            .map(|(_, shard)| shard).collect();
        ensure!(!down.is_empty(), "layer {layer} has no routed down projection in the view index");
        shards.extend(down.into_iter().cloned());
    }
    Ok(shards)
}

/// The content-addressed identity of the expert shards holding `layers`' routed down
/// projections. The digest binds the view fingerprint, the snapshot revision directory name,
/// the EXL3 codebook and every `(shard, published sha256)` in name order. A shard without a
/// published digest raises `IdentityUnverified`.
pub fn weight_identity(view: &CheckpointView, layers: &[usize], codebook: &str) -> Result<String> {
    let shards = down_shards(view, layers)?;
    let snapshot = view.snapshot();
    let revision = snapshot.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let mut hash = Sha256::new();
    for part in ["cuteafd-reply-ref-weight-identity-v1", view.fingerprint(), revision, codebook] {
        hash.update(part.as_bytes());
        hash.update([0]);
    }
    for (shard, oid) in shards.iter().zip(published_digests(snapshot, &shards)?) {
        for part in [shard.as_str(), oid.as_str()] {
            hash.update(part.as_bytes());
            hash.update([0]);
        }
    }
    Ok(hex(&hash.finalize()))
}

/// The unit-ownership fingerprint a rank's resident layer has (contract with the residency
/// planner): an even H128 split is the contiguous slice `rank * width .. + width`; an uneven one
/// is the compact `balanced_rule` unit map.
pub fn rank_unit_fingerprint(experts: usize, intermediate: usize, layer: usize, world: usize, rank: usize) -> Result<String> {
    use cuteafd_core::tp_units::{balanced_rule, RankUnits};
    let units = intermediate / 128;
    ensure!(units > 0 && world > 0 && rank < world, "reply-ref unit geometry invalid");
    if units % world == 0 {
        let width = intermediate / world;
        return Ok(contiguous_fingerprint(rank * width, width));
    }
    Ok(RankUnits::new(balanced_rule(128, units, world), experts, intermediate, 128, layer, world, rank)
        .map_err(|e| anyhow::anyhow!("reply-ref rank units: {e:?}"))?.fingerprint())
}

/// The fingerprint of a contiguous `start..start + width` column slice.
pub fn contiguous_fingerprint(start: usize, width: usize) -> String {
    format!("contiguous:{start}+{width}")
}

/// The digest the coordinator predicts for `rank` (every field but `table_sha256`, which it
/// verifies by hashing the landed slice). `layers` are the Spark-served routed layers, a
/// contiguous ascending suffix.
pub fn predicted_digest(
    view: &CheckpointView,
    codebook: &str,
    rank: usize,
    world: usize,
    layers: &[usize],
) -> Result<cuteafd_core::reply_ref_table::TableDigest> {
    use cuteafd_core::reply_ref_table as table;
    let entry = view.reply_ref().ok_or_else(|| refuse(Refusal::NoSidecar, "the package has no reply_ref entry"))?;
    ensure!(!layers.is_empty() && layers.windows(2).all(|w| w[1] == w[0] + 1),
        "reply-ref Spark layers must be a contiguous ascending suffix: {layers:?}");
    Ok(table::TableDigest {
        transport_version: table::REPLY_REF_TRANSPORT_VERSION,
        derivation_version: cuteafd_core::reply_ref::DERIVATION_VERSION,
        mode: cuteafd_core::spark_reply::SparkReplyTransform::Mean.to_string(),
        min_rows: entry.min_rows,
        q_dtype: table::REPLY_REF_Q_DTYPE.into(),
        sidecar_sha256: entry.sha256.clone(),
        source_repo: entry.source.repo.clone(),
        source_revision: entry.source.revision.clone(),
        weight_identity: weight_identity(view, layers, codebook)?,
        identity_mode: IDENTITY_CONTENT_ADDRESSED.into(),
        rank,
        world,
        first_served: layers[0],
        layers: layers.len(),
        experts: table::REPLY_REF_EXPERTS,
        hidden: table::REPLY_REF_HIDDEN,
        rank_units_fingerprints: layers.iter()
            .map(|&layer| rank_unit_fingerprint(entry.experts, entry.intermediate, layer, world, rank))
            .collect::<Result<_>>()?,
        table_bytes: table::reply_ref_table_bytes(layers.len(), table::REPLY_REF_EXPERTS, table::REPLY_REF_HIDDEN)
            .context("reply-ref table size overflow")?,
        table_sha256: "0".repeat(64),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer_means() -> LayerMeans {
        LayerMeans { experts: 2, intermediate: 8, mean: (0..16).map(|v| v as f32).collect(), rows: vec![9, 3] }
    }

    #[test]
    fn rank_input_takes_owned_units_in_source_column_order() -> Result<()> {
        let means = layer_means();
        assert_eq!(means.rank_input(1, None, 2)?, (8..16).map(|v| v as f32).collect::<Vec<_>>());
        assert_eq!(means.rank_input(1, Some(&[0, 3]), 2)?, vec![8.0, 9.0, 14.0, 15.0]);
        assert!(means.rank_input(1, Some(&[3, 0]), 2).is_err());
        assert!(means.rank_input(1, Some(&[4]), 2).is_err());
        assert!(means.rank_input(2, None, 2).is_err());
        assert_eq!(means.sparse(8), vec![1]);
        assert_eq!(means.sparse(3), Vec::<usize>::new(), "exactly min_rows is enough");
        // A threshold above i32::MAX must not wrap negative and admit every expert.
        assert_eq!(means.sparse(u32::MAX), vec![0, 1]);
        Ok(())
    }

    /// A complete copy in any folder has the cache snapshot's identity, so hosts may mix them.
    /// What cannot be identified is `Unverified`, which the omitted keys answer with `i8`.
    #[test]
    fn a_complete_copy_has_the_cache_snapshots_identity_and_others_are_unverified() -> Result<()> {
        use crate::{families::ergo::replies::SidecarState, plan::{checkpoint::CoreView, testing}};
        use std::fs;
        let root = tempfile::tempdir()?;
        let cached = root.path().join("hub/models--a--b/snapshots/rev");
        fs::create_dir_all(&cached)?;
        testing::write_ergo_mc_snapshot(&cached);
        let select = |dir: &Path| CheckpointView::select(dir, CoreView::Original);
        assert_eq!(sidecar(&select(&cached)?), SidecarState::Absent);
        let layers = [1, 2];
        testing::publish_ergo_reply_ref(&cached, &layers);
        let view = select(&cached)?;
        assert_eq!(sidecar(&view), SidecarState::Ready);
        let identity = weight_identity(&view, &layers, "mul1")?;

        let copy = root.path().join("my-models/rev");
        fs::create_dir_all(&copy)?;
        for entry in fs::read_dir(&cached)? {
            let path = entry?.path();
            if path.is_file() { fs::copy(&path, copy.join(path.file_name().unwrap()))?; }
        }
        testing::declare_ergo_layout(&copy);
        let view = select(&copy)?;
        assert_eq!(sidecar(&view), SidecarState::Ready);
        assert_eq!(weight_identity(&view, &layers, "mul1")?, identity);

        let unverified = |what: &str| -> Result<()> {
            let view = select(&copy)?;
            assert_eq!(sidecar(&view), SidecarState::Unverified, "{what}");
            let error = weight_identity(&view, &layers, "mul1").unwrap_err();
            assert_eq!(error.downcast_ref::<Refusal>(), Some(&Refusal::IdentityUnverified), "{what}");
            Ok(())
        };
        let layout = copy.join(LAYOUT_FILE);
        let declared = fs::read(&layout)?;
        let text = String::from_utf8(declared.clone())?;
        fs::write(&layout, text.replace(LAYOUT_SCHEMA, "other"))?;
        unverified("another layout schema")?;
        fs::remove_file(&layout)?;
        unverified("no declared digests")?;
        fs::write(&layout, &declared)?;
        let shard = copy.join("experts-00002.safetensors");
        let payload = fs::read(&shard)?;
        fs::write(&shard, [&payload[..], b"x"].concat())?;
        unverified("a shard of another size")?;
        fs::write(&shard, &payload)?;

        let file = copy.join(&select(&copy)?.reply_ref().unwrap().file);
        let held = fs::read(&file)?;
        fs::remove_file(&file)?;
        assert_eq!(sidecar(&select(&copy)?), SidecarState::Unverified, "no sidecar file");
        fs::write(&file, held)?;
        assert_eq!(sidecar(&select(&copy)?), SidecarState::Ready);
        Ok(())
    }

    /// Header offsets are untrusted: an extent that wraps, inverts or leaves the file is refused.
    #[test]
    fn sidecar_extents_are_checked() {
        assert_eq!(Extent::checked(100, &[8, 24], 16, 124), Some(Extent { start: 108, bytes: 16 }));
        for (offsets, file) in [(vec![8, 24], 123), (vec![24, 8], 1000), (vec![8, 25], 1000), (vec![8], 1000),
            (vec![u64::MAX - 16, u64::MAX], 1000)] {
            assert_eq!(Extent::checked(100, &offsets, 16, file), None, "{offsets:?} in {file}");
        }
    }

    /// Linearity of the unit split: concatenating every rank's input over a world recovers
    /// the full mean row for each expert exactly once.
    #[test]
    fn rank_inputs_partition_each_expert_row() -> Result<()> {
        use cuteafd_core::tp_units::{RankUnits, UnitRule};
        let intermediate = 4096;
        let means = LayerMeans { experts: 4, intermediate, mean: (0..4 * intermediate).map(|v| v as f32).collect(), rows: vec![8; 4] };
        for world in [1, 2, 4, 6, 7, 8] {
            for layer in [1, 2, 63] {
                let mut seen = vec![0u8; 4 * intermediate];
                for rank in 0..world {
                    let units = RankUnits::new(UnitRule::Rotated, 4, intermediate, 128, layer, world, rank).unwrap();
                    for expert in 0..4 {
                        for v in means.rank_input(expert, Some(&units.experts[expert]), 128)? {
                            seen[v as usize] += 1;
                        }
                    }
                }
                assert!(seen.iter().all(|&n| n == 1), "TP{world} layer {layer}");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod installed_tests {
    use super::*;
    use crate::plan::checkpoint::CoreView;

    /// The pinned Ergo EXL3 K4 MC sidecar opens against its manifest on every view, every
    /// expert of every layer has at least `min_rows` natural rows (so this cut's mean path
    /// never needs the weights-only fallback), and the expert shards are content-addressed.
    #[test]
    fn installed_ergo_sidecar_opens_dense_and_content_addressed() -> Result<()> {
        const REVISION: &str = "d3406adb334406347a1360670d5501c3f89fb84d";
        let home = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").context("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required")?;
        let snapshot = crate::model_cache_dir(Path::new(&home), "wrldsuksgo2mars/Ergo-EXL3-K4-MC")
            .join("snapshots").join(REVISION);
        let view = CheckpointView::select(&snapshot, CoreView::Original)?;
        let sidecar = Sidecar::open_view(&view)?.context("no reply_ref")?;
        let min_rows = sidecar.entry().min_rows;
        for layer in [1, 19, 32, 63] {
            let means = sidecar.layer(layer)?;
            assert_eq!((means.mean.len(), means.rows.len()), (256 * 4096, 256));
            assert!(means.sparse(min_rows).is_empty(), "layer {layer}");
            assert!(means.mean.iter().all(|v| v.is_finite()));
        }
        let layers: Vec<usize> = (1..=63).collect();
        let identity = weight_identity(&view, &layers, "mul1")?;
        assert_eq!(identity, weight_identity(&view, &layers, "mul1")?);
        assert_ne!(identity, weight_identity(&view, &layers[1..], "mul1")?);
        Ok(())
    }
}
