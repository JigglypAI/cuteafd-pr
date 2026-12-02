//! ERNIE 5.5 Flash CPU placement: what each coordinator GPU and Spark rank
//! holds for a layout, from the selected view's own headers and the KV
//! admission terms.
//!
//! Layouts: two coordinator GPUs with every routed layer TP2-split on them
//! (0 Sparks), or one GPU with N Spark ranks (TP-N slices of every routed
//! layer the GPU does not onboard, the Hy4-flash convention). The pool target
//! is reserved first; onboarding takes whole routed layers from what is left;
//! the pool grows into the remainder up to the policy maximum.
//!
//! On a pair, MLA-DSA attention and indexer layers are whole-owned (they
//! alternate GPUs) while HCA attention splits heads and keeps its compressed
//! pool, SWA rings and pending planes replicated (attention placement
//! `layers`). The selected checkpoint and native layouts determine target
//! weights and workspaces. The decode graph allowance remains estimated.
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, ItemLifetime};
use cuteafd_core::tp_units::LayerShard;

use super::config::Ernie55FlashConfig;
use super::kv::{KvAdmission, KvFormats, SLOT_CAPACITY, UNIT_TOKENS};
use super::weights::{fp8_role, share, Share};
use crate::placement::Onboard;
use crate::plan::checkpoint::Checkpoint;

/// Routed-expert ownership unit: whole 128-row intermediate blocks.
pub const EXPERT_BLOCK: usize = 128;
/// Largest Spark world (`MAX_SPARK_WORLD`).
pub const MAX_SPARKS: usize = cuteafd_core::MAX_SPARK_WORLD;
/// Decode graph allowance per GPU (RFC v2.1 §4); an estimate until E3 measures
/// its graph cache.
pub const DECODE_GRAPH_BYTES: u64 = 5 << 29;

/// Routed bytes of one layer: what TP slices and what every rank repeats.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayerExperts {
    /// Intermediate-sliced members (`w1`/`w3` outputs, `w2` inputs: trellises and their side vectors).
    pub sliced: u64,
    /// Members on the latent side, repeated whole on every rank.
    pub replicated: u64,
}

impl LayerExperts {
    pub fn whole(self) -> u64 { self.sliced + self.replicated }

    /// One rank's bytes of a `width`-row slice of `intermediate`.
    pub fn rank_bytes(self, width: usize, intermediate: usize) -> Result<u64> {
        let scaled = self.sliced.checked_mul(width as u64).context("expert slice overflow")?;
        ensure!(scaled % intermediate as u64 == 0, "expert slice of {width}/{intermediate} rows is not byte-exact");
        Ok(scaled / intermediate as u64 + self.replicated)
    }
}

/// Header bytes of every routed expert, per layer (`model.layers.L`) and per dSpark stage.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExpertInventory {
    pub target: std::collections::BTreeMap<usize, LayerExperts>,
    pub draft: std::collections::BTreeMap<usize, LayerExperts>,
}

impl ExpertInventory {
    pub fn read(checkpoint: &Checkpoint) -> Result<Self> {
        let mut out = Self::default();
        for tensor in &checkpoint.tensors {
            let name = tensor.meta.name.as_str();
            let Some((index, draft, rest)) = expert_member(name) else { continue };
            let (projection, suffix) = rest.rsplit_once('.').unwrap_or((rest, ""));
            if suffix == "mul1" { continue; } // the four-byte codebook marker stays on host
            // w1/w3 output and w2 input are the intermediate side.
            let sliced = match (projection, suffix) {
                (_, "trellis" | "weight") => true,
                ("w1" | "w3", "svh") | ("w2", "suh") => true,
                ("w1" | "w3", "suh") | ("w2", "svh") => false,
                _ => anyhow::bail!("{name}: unknown ERNIE routed-expert member"),
            };
            let layer = if draft { out.draft.entry(index) } else { out.target.entry(index) }.or_default();
            if sliced { layer.sliced += tensor.meta.byte_length } else { layer.replicated += tensor.meta.byte_length }
        }
        Ok(out)
    }

    pub fn target_bytes(&self) -> u64 { self.target.values().map(|l| l.whole()).sum() }
    pub fn draft_bytes(&self) -> u64 { self.draft.values().map(|l| l.whole()).sum() }
}

/// `(index, is_draft, projection.suffix)` of a routed expert member.
fn expert_member(name: &str) -> Option<(usize, bool, &str)> {
    for (prefix, draft) in [("model.layers.", false), (super::weights::MTP_PREFIX, true)] {
        if let Some((index, rest)) = crate::plan::names::indexed(name, prefix) {
            let (_, rest) = crate::plan::names::indexed(rest.strip_prefix("block_sparse_moe.")?, "experts.")?;
            return Some((index, draft, rest));
        }
    }
    None
}

/// One Spark rank's intermediate shard of `layer` (whole 128-row blocks,
/// rotated by layer when the blocks do not divide evenly).
pub fn spark_shard(cfg: &Ernie55FlashConfig, layer: usize, world: usize, rank: usize) -> Result<LayerShard> {
    LayerShard::new(cfg.moe_intermediate, EXPERT_BLOCK, layer, world, rank)
        .map_err(|error| anyhow::anyhow!("ERNIE TP{world} rank {rank} layer {layer}: {error}"))
}

/// Resident bytes of one non-expert tensor in the selected view.
fn resident_bytes(checkpoint: &Checkpoint, name: &str, bytes: u64) -> Result<u64> {
    if name.ends_with(".mul1") { return Ok(0); }
    if !checkpoint.converts_to_fp8(name) { return Ok(bytes); }
    let header = checkpoint.header(name).with_context(|| format!("{name}: fp8-compact header missing"))?;
    let [n, k] = fp8_role(name).stored_shape([header.shape[0], header.shape[1]])?;
    Ok((n * k + 4 * n.div_ceil(128) * k.div_ceil(128)) as u64)
}

/// One coordinator GPU's resident non-expert weights and MLA layout.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CoordinatorWeights {
    pub embedding: u64,
    pub target: u64,
    pub drafter: u64,
    /// Header-derived projected KV-A row stride for this rank.
    pub mla_stride: usize,
    pub projection_scratch: usize,
}

/// One non-expert tensor's resident bytes on each of `gpus` coordinator GPUs in
/// the selected view (opt-in FlashIndexer tensors charge nothing).
pub fn tensor_charges(cfg: &Ernie55FlashConfig, checkpoint: &Checkpoint, name: &str, stored: u64, gpus: usize)
    -> Result<Vec<u64>> {
    let bytes = resident_bytes(checkpoint, name, stored)?;
    let mut out = vec![0u64; gpus];
    match share(cfg, name, gpus) {
        Share::Optional => {}
        Share::Owner(gpu) => out[gpu] = bytes,
        Share::Replicated => out.iter_mut().for_each(|b| *b = bytes),
        Share::Split => {
            ensure!(bytes % gpus as u64 == 0, "{name}: {bytes} B does not split evenly over {gpus} GPUs");
            out.iter_mut().for_each(|b| *b = bytes / gpus as u64);
        }
    }
    Ok(out)
}

/// Non-expert weights of each coordinator GPU.
pub fn coordinator_weights(cfg: &Ernie55FlashConfig, checkpoint: &Checkpoint, gpus: usize, drafter: bool, rows: usize)
    -> Result<Vec<CoordinatorWeights>> {
    let mut out = vec![CoordinatorWeights::default(); gpus];
    for (rank, slot) in out.iter_mut().enumerate() {
        let plan = super::projections::TargetWeightPlan::read(cfg, checkpoint, rank, gpus)?;
        slot.projection_scratch = plan.projection_scratch(rows)?.map(|s| s.packed_bytes()).transpose()?.unwrap_or(0);
        // Embedding is a view of this backing, not a second device allocation.
        slot.embedding = plan.tensors.get("model.embed_tokens.weight").map_or(0, |t| t.bytes() as u64);
        slot.target = plan.arena.bytes() as u64 - slot.embedding;
        let mut strides = plan.linears.iter()
            .filter(|(name, _)| name.ends_with(".self_attn.kv_a_proj_with_mqa"))
            .map(|(_, l)| l.shape[0]);
        slot.mla_stride = strides.next().context("ERNIE target rank lacks MLA KV-A")?;
        ensure!(matches!(slot.mla_stride,576|640) && strides.all(|stride| stride == slot.mla_stride),
            "ERNIE target rank has inconsistent native KV-A stride");
    }
    if drafter {
        for tensor in &checkpoint.tensors {
            let name = tensor.meta.name.as_str();
            if !name.starts_with(super::weights::MTP_PREFIX) || expert_member(name).is_some() { continue; }
            for (slot, bytes) in out.iter_mut().zip(tensor_charges(cfg, checkpoint, name, tensor.meta.byte_length, gpus)?) {
                slot.drafter += bytes;
            }
        }
    }
    Ok(out)
}

/// A layout request.
#[derive(Debug, Clone)]
pub struct FitRequest {
    /// CUDA-reported bytes of each coordinator GPU (1 or 2).
    pub gpu_bytes: Vec<u64>,
    /// Allocation ceiling of each Spark rank (0 or 1..=8 ranks).
    pub spark_bytes: Vec<u64>,
    pub drafter: bool,
    pub formats: KvFormats,
    /// Context and operator pool inputs (`POOL_TOKENS`, `KV_*_TOKENS`); the
    /// solver supplies each GPU's memory to the shared pool policy.
    pub pool: crate::placement::PoolFacts,
    pub onboard: Onboard,
    /// Verify rows the F32 head scores per step.
    pub decode_rows: u32,
    /// None for the standalone scoring pilot, otherwise the serving selection policy.
    pub device_sampling: Option<bool>,
    /// Simultaneously held ordinary unit slots. Compute scratch is serialized.
    pub prefill_waves: u64,
    /// Maximum rows in one ordinary unit or decode batch; HCA writes the
    /// new SWA rows to disjoint staging records before committing its ring.
    pub stage_rows: usize,
    /// Device mark slots (the shared prefix cache controls retention).
    pub prefix_mark_slots: usize,
    /// Named per-GPU reserve items (`FAMILY_RESERVE`, release padding).
    pub reserve: Vec<Item>,
}

/// The startup contract for one locally resident native target expert lane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidentExpertRank {
    pub rank: usize,
    pub ranks: usize,
    pub rows: usize,
    pub layers: Vec<usize>,
    pub weights: u64,
    pub workspace: Vec<(String, u64)>,
}

impl ResidentExpertRank {
    pub fn budget(&self) -> Result<usize> {
        let total = self.workspace.iter().try_fold(self.weights, |sum, (_, bytes)| sum.checked_add(*bytes))
            .context("ERNIE expert resident budget overflow")?;
        Ok(usize::try_from(total)?)
    }
}

/// Each resident rank loads the physical owners selected by the fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetRank {
    pub static_weights: usize,
    pub context: usize,
    pub cache: super::execution::TargetCacheGeometry,
    pub workspace: super::execution::WorkspaceAdmission,
}

/// The remote worker selection and transport geometry used by this fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetSpark {
    pub working: crate::placement::SparkWorkingSet,
    pub executions: cuteafd_core::SparkExecutions,
}

impl TargetSpark {
    pub fn link(&self) -> Result<crate::placement::PreparedSparkLink> {
        Ok(super::spark::link(self.working.spark_ranks, self.executions.capacity(),
            usize::from(self.executions.prefill.buffered_units))?)
    }
}

/// A solved layout.
#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    pub spark: Option<TargetSpark>,
    pub spark_pinned: Vec<crate::placement::planner::Allocation>,
    pub selector: Vec<crate::placement::planner::Allocation>,
    pub target_ranks: Vec<TargetRank>,
    pub transport: Option<super::execution::PairTransportAdmission>,
    pub resident_experts: Vec<ResidentExpertRank>,
    pub devices: Vec<DeviceLayout>,
    pub pool_tokens: u64,
    pub onboarded: usize,
    pub notes: Vec<String>,
}

const GIB: f64 = (1u64 << 30) as f64;

/// Solve one layout, or the reason it cannot be placed.
pub fn solve(cfg: &Ernie55FlashConfig, input: &crate::plan::PlanInput, experts: &ExpertInventory, request: &FitRequest,
    manifest: Option<&std::path::Path>)
    -> Result<Fit, String> {
    solve_inner(cfg, input, experts, request, manifest).map_err(|error| format!("{error:#}"))
}

fn solve_inner(cfg: &Ernie55FlashConfig, input: &crate::plan::PlanInput, experts: &ExpertInventory, request: &FitRequest,
    manifest: Option<&std::path::Path>)
    -> Result<Fit> {
    let checkpoint = input.checkpoint();
    let gpus = request.gpu_bytes.len();
    let ranks = request.spark_bytes.len();
    ensure!(matches!(gpus, 1 | 2), "ERNIE 5.5 Flash needs one or two coordinator GPUs, not {gpus}");
    ensure!(ranks <= MAX_SPARKS, "ERNIE 5.5 Flash solver geometry supports at most {MAX_SPARKS} Spark ranks, not {ranks}");
    ensure!(!(gpus == 2 && ranks > 0),
        "ERNIE 5.5 Flash layouts are 2 RTX with every routed layer on the pair (0 Sparks) or 1 RTX + Sparks; \
         2 RTX + {ranks} Sparks has no TP2-coordinator Spark executor plan yet");
    ensure!(gpus == 2 || ranks > 0,
        "one RTX cannot hold the {:.2} GiB of routed experts; add Spark ranks or a second RTX",
        experts.target_bytes() as f64 / GIB);
    let routed = cfg.routed_layers();
    ensure!(routed.iter().all(|layer| experts.target.contains_key(layer)) && experts.target.len() == routed.len(),
        "checkpoint routed-expert layers {:?} differ from the configured routed layers {}..{}",
        experts.target.keys().collect::<Vec<_>>(), cfg.first_dense, cfg.layers);
    let intermediate = cfg.moe_intermediate;

    let weights = coordinator_weights(cfg, checkpoint, gpus, request.drafter, request.stage_rows)?;
    let kv: Vec<KvAdmission> = (0..gpus).map(|gpu| KvAdmission::new(cfg, gpu, gpus, request.drafter, request.formats)).collect();
    let mut devices = Vec::new();
    let mut target_ranks = Vec::with_capacity(gpus);
    let transport = (gpus == 2).then(|| super::execution::PairTransportAdmission::new(request.stage_rows,
        request.decode_rows as usize, crate::serving_capacity::peer_wait_diagnostics())).transpose()?;
    use crate::placement::planner::{Lifetime, Location, serving::SelectorOwners};
    let selector = request.device_sampling.map(|device_sampling| SelectorOwners {
        location: Location::coordinator(0), capacity: request.decode_rows as usize,
        vocab: cfg.vocab, device_sampling,
    }.allocations("selector.next", Lifetime::RESIDENT)).transpose()?.unwrap_or_default();
    let mut spark = if ranks == 0 { None } else {
        let executions = super::spark::admit_executions(request.decode_rows, request.stage_rows as u64, request.prefill_waves)?;
        Some(TargetSpark { working: crate::placement::SparkWorkingSet {
            spark_ranks: ranks, prefill_lanes: request.prefill_waves, ..Default::default()
        }, executions })
    };
    let mut fixed = Vec::new();
    for gpu in 0..gpus {
        let arch = crate::placement::ArchContext::coordinator(request.gpu_bytes[gpu], None);
        let w = weights[gpu];
        let draft_experts: u64 = if !request.drafter { 0 } else if gpus == 1 {
            experts.draft_bytes()
        } else {
            experts.draft.values().map(|l| l.rank_bytes(intermediate / 2, intermediate)).sum::<Result<u64>>()?
        };
        let context = usize::try_from(if request.pool.context.required() == 0 {
            request.pool.context.maximum
        } else { request.pool.context.required() })?;
        let work = super::execution::WorkspaceAdmission::new(request.stage_rows, request.decode_rows as usize,
            gpu, gpus, context, w.mla_stride, w.projection_scratch, usize::try_from(request.prefill_waves)?)?;
        let ordinary = (work.ordinary as u64).checked_mul(work.ordinary_slots as u64)
            .context("ERNIE ordinary slot extent overflow")?;
        let target_cache = super::execution::TargetCacheGeometry::new(cfg, gpu, gpus,
            1, SLOT_CAPACITY as usize, request.prefix_mark_slots, request.formats)?;
        target_ranks.push(TargetRank {
            static_weights: usize::try_from(w.target.checked_add(w.embedding).context("ERNIE target arena extent")?)?,
            context, cache: target_cache, workspace: work,
        });
        let mut items = vec![
            Item::new(Category::Embedding, "embedding", "bf16", w.embedding, Basis::Exact),
            Item::new(Category::Weights, "target core", checkpoint.core_view().name(), w.target, Basis::Exact),
            Item::new(Category::Drafter, "dSpark drafter core", checkpoint.core_view().name(), w.drafter, Basis::Exact),
            Item::new(Category::Drafter, "dSpark drafter experts", "exl3-k45-mul1", draft_experts, Basis::Exact),
            Item::new(Category::Kv, "HCA SWA-128 rings", "584 B records", SLOT_CAPACITY * kv[gpu].swa_ring_bytes(), Basis::Formula),
            Item::new(Category::Kv, "HCA compressor pending planes", "f32", SLOT_CAPACITY * kv[gpu].pending_bytes(), Basis::Formula),
            Item::new(Category::Kv, "HCA SWA unit staging", "584 B records", target_cache.swa_stage_bytes(request.stage_rows), Basis::Formula),
            Item::new(Category::Kv, "exact prefix marks", "SWA + both pending planes", target_cache.snapshot_bytes(), Basis::Formula),
            Item::new(Category::Kv, "dSpark context rings", request.formats.draft.label(), SLOT_CAPACITY * kv[gpu].dspark_ring_bytes(), Basis::Formula),
            Item::new(Category::Runtime, "CUDA context + cuBLAS", "", arch.context_bytes + arch.cublas_bytes, Basis::Calibrated),
            Item::new(Category::Workspace, "target section workspace", "serialized MLA/HCA/FFN + metadata", work.attention as u64, Basis::Exact),
            Item::new(Category::Workspace, "target phase tables", "plain MLA + target YaRN", work.phases as u64, Basis::Exact),
            Item::new(Category::Workspace, "target selected head rows", "rank-local packed features and logits", work.head as u64, Basis::Exact),
            Item::new(Category::Workspace, "target vocabulary projection", "native head workspace", work.vocabulary_workspace as u64, Basis::Exact),
            Item::new(Category::Workspace, "target ordinary units", "rank-local packed activations per slot", ordinary, Basis::Exact),
            Item::new(Category::Workspace, "target projection scratch", "packed native route planes", work.projection as u64, Basis::Exact),
            Item::new(Category::Runtime, "decode graphs (estimate)", "", DECODE_GRAPH_BYTES, Basis::Estimated)
                .with_lifetime(ItemLifetime::PostReadyReserve),
        ];
        // The endpoint and receive envelope belong to coordinator rank 0.
        if let (Some(spark), 0) = (&spark, gpu) {
            let link = spark.link()?;
            let bytes = *link.envelope().get(&Location::coordinator(0))
                .context("missing ERNIE SparkLink coordinator envelope")?;
            items.push(Item::new(Category::Transport, "target SparkLink", "probed receive candidates",
                bytes, Basis::Formula));
        }
        if let Some(peer) = transport {
            items.push(Item::new(Category::Transport, "target TP2 peer exchange",
                "three receive planes + abortable control", peer.bytes_per_rank() as u64, Basis::Exact));
        }
        if gpu == 0 {
            for owner in selector.iter().filter(|owner| owner.location == Location::coordinator(0)) {
                items.push(Item::new(owner.category, &owner.id, "", owner.bytes, Basis::Exact));
            }
        }
        items.extend(request.reserve.iter().cloned());
        items.retain(|item| item.bytes > 0);
        fixed.push(items.iter().map(|i| i.bytes).sum::<u64>());
        devices.push(DeviceLayout { kind: DeviceKind::Rtx, index: gpu as u32, capacity_bytes: request.gpu_bytes[gpu],
            worker_budget_bytes: 0, items, kv_tokens: 0 });
    }

    // Routed layers resident on the coordinator(s).
    let include_rtx = ranks == 0 || !matches!(request.onboard, Onboard::Layers(0));
    let (resident, expert_workspace) = if include_rtx {
        let catalog = input.expert_catalog()?;
        ensure!(catalog.routed_experts().geometry()? == cuteafd_core::ExpertGeometry::ERNIE55_FLASH,
            "ERNIE resident expert catalog differs from target geometry");
        let exl3 = catalog.exl3().context("ERNIE resident experts need EXL3")?;
        // Each native layer region ends on a 2 MiB boundary in the rank's
        // packed weight arena. This includes both tiers' vectors and descriptors.
        let resident = routed.iter().map(|&layer| exl3.resident_arena_bytes_all_ranks(
            crate::V41Exl3Layer::Backbone(layer), gpus, false)).collect::<Result<Vec<_>>>()?;
        let workspace = crate::placement::rtx_onboard::exl3_workspace(catalog, manifest,
            request.stage_rows as u64, gpus)?;
        (resident, workspace)
    } else { (Vec::new(), Vec::new()) };
    let workspace_bytes = expert_workspace.iter().map(|(_, bytes)| *bytes).sum::<u64>();
    let free = |gpu: usize, used: u64| request.gpu_bytes[gpu] as i128 - used as i128;
    // The one shared pool policy (`placement::prepare_pool`) over each GPU's free bytes.
    let policy = |memory: Vec<crate::placement::PoolMemory>| crate::placement::prepare_pool(
        crate::placement::PoolFacts { memory, unit_rows: UNIT_TOKENS, ..request.pool.clone() })
        .map_err(|error| anyhow::anyhow!("KV pool policy: {error}"));
    let memory = |fixed: &[u64]| (0..gpus).map(|gpu| crate::placement::PoolMemory {
        available_bytes: u64::try_from(free(gpu, fixed[gpu]).max(0)).unwrap_or(0),
        bytes_per_unit: kv[gpu].unit_bytes() }).collect::<Vec<_>>();
    // Onboarding reserves the pool the layout is sized for: an explicit pool, else the target.
    let sized = policy(memory(&fixed))?;
    let target = sized.requested().unwrap_or(sized.target());
    let onboarded = if ranks == 0 { routed.len() } else {
        match request.onboard {
            Onboard::Layers(n) => {
                ensure!(n <= routed.len(), "RTX_EXPERT_LAYERS={n} exceeds the {} routed layers", routed.len());
                n
            }
            Onboard::Auto => {
                // The admission guard above refuses TP2 + Sparks; with Sparks
                // there is exactly one coordinator. The resident TP2 case
                // takes every layer and checks the pool floor on both devices.
                let mut remaining = free(0, fixed[0] + kv[0].pool_bytes(target)) - i128::from(workspace_bytes);
                resident.iter().take_while(|bytes| {
                    remaining -= i128::from(bytes[0]);
                    remaining >= 0
                }).count()
            }
        }
    };
    if onboarded == routed.len() && spark.is_some() {
        spark = None;
        devices[0].items.retain(|item| {
            if item.group == "target SparkLink" {
                fixed[0] -= item.bytes;
                false
            } else { true }
        });
    }
    if let Some(spark) = &mut spark {
        let (local, remote) = routed.split_at(onboarded);
        spark.working.rtx_layers.extend_from_slice(local);
        spark.working.spark_layers.extend_from_slice(remote);
    }
    let mut resident_experts = Vec::new();
    if onboarded > 0 {
        for (gpu, device) in devices.iter_mut().enumerate() {
            let weights = resident[..onboarded].iter().map(|bytes| bytes[gpu]).sum::<u64>();
            resident_experts.push(ResidentExpertRank {
                rank: gpu, ranks: gpus, rows: request.stage_rows, layers: routed[..onboarded].to_vec(),
                weights, workspace: expert_workspace.clone(),
            });
            fixed[gpu] += weights + workspace_bytes;
            device.items.push(Item::new(Category::Experts, format!("routed experts ({onboarded} layers{})",
                if gpus == 2 { ", TP2" } else { "" }), "EXL3 K4 MUL1 weight arena", weights, Basis::Exact));
            for (name, bytes) in &expert_workspace {
                device.items.push(Item::new(Category::Workspace, format!("target EXL3 {name}"),
                    "resident native BF16 input / FP32 sum", *bytes, Basis::Exact));
            }
        }
    }
    // The pool grows into what the fixed layout leaves, up to the policy maximum.
    let pool = policy(memory(&fixed))?;
    let available = pool.ceiling();
    let pool_tokens = pool.max().map_or(available, |max| available.min(max));
    ensure!(pool.floor() <= pool_tokens,
        "{} holds a {available}-token pool after weights, {onboarded} onboarded routed layers and reserves; \
         the layout needs at least {}",
        if gpus == 2 { "each coordinator GPU" } else { "the coordinator GPU" }, pool.floor());

    ensure!(pool_tokens > 0 && pool_tokens % UNIT_TOKENS == 0, "ERNIE target pool needs complete pages");
    for (gpu, device) in devices.iter_mut().enumerate() {
        target_ranks[gpu].cache.pages = usize::try_from(pool_tokens / UNIT_TOKENS)?;
        let k = &kv[gpu];
        device.items.push(Item::new(Category::Kv, "MLA-DSA records", request.formats.mla.label(), k.mla_bytes(pool_tokens), Basis::Formula));
        device.items.push(Item::new(Category::Kv, "DSA indexer keys", "fp8 132 B", k.indexer_bytes(pool_tokens), Basis::Formula));
        device.items.push(Item::new(Category::Kv, "HCA compressed pages", "1,728 B / 256 tokens", k.hca_bytes(pool_tokens), Basis::Formula));
        device.items.retain(|item| item.bytes > 0);
        device.kv_tokens = pool_tokens;
    }

    // Spark ranks: TP-N slices of every routed layer the coordinator does not hold.
    for rank in 0..ranks {
        let mut device = DeviceLayout { kind: DeviceKind::Spark, index: rank as u32,
            capacity_bytes: request.spark_bytes[rank], worker_budget_bytes: request.spark_bytes[rank],
            kv_tokens: 0, items: Vec::new() };
        if let Some(spark) = &spark {
            let catalog = input.expert_catalog()?;
            let regions = spark.working.spark_layers.iter().map(|&layer| -> Result<usize> {
                Ok(usize::try_from(catalog.exl3_spark_arena_bytes(layer, ranks)?[rank])?)
            }).collect::<Result<Vec<_>>>()?;
            let bytes = crate::serving_capacity::PackedWeightRegions::new(regions)?.bytes;
            device.items.push(Item::new(Category::Experts, format!("routed experts TP{ranks} rank {rank}"),
                "exl3-k45-mul1", u64::try_from(bytes)?, Basis::Exact));
            crate::plan::layout::charge_spark_io(&mut device, &spark.working,
                cuteafd_core::ExpertGeometry::ERNIE55_FLASH, spark.executions.capacity(), true,
                crate::plan::layout::spark_ring_geometry(1), 0)?;
            // The retained typed execution owners include worker input, route and output
            // buffers. The independent host exchange, rings and prefixes remain charged.
            device.items.retain(|item| item.group != "expert intake");
            super::spark::charge_worker(&mut device, &spark.executions, ranks)?;
            device.items.retain(|item| item.bytes > 0);
        }
        devices.push(device);
    }

    let mut notes = vec![format!(
        "ERNIE 5.5 Flash {}: {} GPU{} + {ranks} Spark{}; pool {pool_tokens} tokens ({} MLA_KV, HCA fixed, DRAFT_KV {}); \
         {onboarded} of {} routed layers on RTX; per-slot state charged for {SLOT_CAPACITY} slots",
        checkpoint.core_view(), gpus, if gpus == 1 { "" } else { "s" }, if ranks == 1 { "" } else { "s" },
        request.formats.mla.label(), request.formats.draft.label(), routed.len())];
    if gpus == 2 {
        notes.push("attention layers: MLA-DSA records and indexer keys owned per layer (3 per GPU), \
            HCA heads split with replicated compressed pages, SWA rings and pending planes".into());
    }
    for device in &devices {
        notes.push(format!("{}: {:.2} GiB of {:.2} GiB", device.name(), device.used_bytes() as f64 / GIB,
            device.capacity_bytes as f64 / GIB));
    }
    let mut spark_pinned = Vec::new();
    if let Some(spark) = &spark {
        let link = spark.link()?;
        let maximum = link.envelope().get(&Location::PINNED).context("missing ERNIE pinned link envelope")?;
        for candidate in link.candidates() {
            let owners = candidate.owners.iter().filter(|owner| owner.location == Location::PINNED && owner.view.is_none());
            if owners.clone().map(|a| a.bytes).sum::<u64>() == *maximum {
                spark_pinned.extend(owners.cloned());
                break;
            }
        }
        ensure!(!spark_pinned.is_empty(), "missing ERNIE pinned candidate");
    }
    Ok(Fit { spark, spark_pinned, selector, target_ranks, transport, resident_experts, devices, pool_tokens, onboarded, notes })
}
