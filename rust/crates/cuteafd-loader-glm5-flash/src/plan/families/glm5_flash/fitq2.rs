//! Native FITQ staging before per-device placement. The inventory describes one
//! dense slice and one routed shard, which may belong to different devices.
use super::{GlmNextAttention, GlmNextConfig, Hint, RuntimeStatus};
use crate::families::glm5_flash::core::{self, CoreSplit};
use anyhow::{Context, Result, ensure};
use cuteafd_core::DType;
use cuteafd_loader_io::formats::exl3_storage::FITQ_FQ_TIERS;
use cuteafd_loader_placement::kda::{KdaError, KdaOperand};
use cuteafd_loader_placement::{
    formats::fitq2::{
        DenseProjectionStaging, ExactTensorStaging, ExpertTileOrder, plan_dense_staging,
        plan_exact_staging, plan_routed_staging, resident_accounting,
    },
    placement::AttentionPlacement,
    plan::checkpoint::CheckpointView,
    plan::fitq_prefill::Request,
    serving_capacity::WeightArenaLayout,
};
use cuteafd_loader_plan::plan::fitq2::{ExecutablePlan, Fitq2PlanContext};
use std::collections::BTreeMap;

pub fn layer_leaf(stem: &str) -> Option<(usize, &str)> {
    let (layer, leaf) = stem
        .strip_prefix("model.language_model.layers.")?
        .split_once('.')?;
    Some((layer.parse().ok()?, leaf))
}

fn attention_layer(stem: &str) -> Option<usize> {
    let (layer, leaf) = layer_leaf(stem)?;
    leaf.starts_with("self_attn.").then_some(layer)
}

pub(super) fn split(
    cfg: &GlmNextConfig,
    stem: &str,
    attention: AttentionPlacement,
) -> Option<CoreSplit> {
    let split = core::split(cfg, stem)?;
    // In layer placement MLA stays whole. KDA and FFNs retain TP.
    let layer = attention_layer(stem);
    if attention == AttentionPlacement::Layers
        && layer.is_some_and(|i| cfg.attention[i] == GlmNextAttention::Mla)
    {
        return Some(CoreSplit::Whole);
    }
    Some(split)
}

fn dense_slices(
    cfg: &GlmNextConfig,
    view: &CheckpointView,
    rank: usize,
    ranks: usize,
    attention: AttentionPlacement,
) -> Result<Vec<DenseProjectionStaging>> {
    plan_dense_staging(view, &core::expected(cfg), rank, ranks, |stem| {
        // An unsplit input projection has no cross-rank reduction before egress.
        if ranks == 1 {
            core::split(cfg, stem).map(|_| CoreSplit::Whole)
        } else {
            split(cfg, stem, attention)
        }
    })
}

/// Only whole-row pieces occur in native KDA exact operands.
pub struct KdaPart {
    pub source: ExactTensorStaging,
    pub offset: usize,
    pub bytes: usize,
    pub widen: bool,
    pub heads: Option<usize>,
}

impl KdaPart {
    pub fn scratch(&self) -> usize {
        if self.heads.is_some() {
            self.source.part.byte_length as usize
        } else if self.widen {
            self.bytes + self.bytes / 2
        } else {
            self.bytes
        }
    }
}

pub struct KdaView {
    pub name: String,
    pub parts: Vec<KdaPart>,
    pub bytes: usize,
}

fn prepare_kda(
    cfg: &GlmNextConfig,
    rank: usize,
    ranks: usize,
    exact: &mut Vec<ExactTensorStaging>,
) -> Result<Vec<KdaView>> {
    use KdaOperand as Op;
    let mut remaining: BTreeMap<_, _> = exact
        .drain(..)
        .map(|t| (t.record_name.clone(), t))
        .collect();
    let geometry = core::kda_geometry(cfg);
    let mut views = Vec::new();
    for (layer, kind) in cfg.attention.iter().enumerate() {
        if *kind != GlmNextAttention::Kda {
            continue;
        }
        let prefix = format!("model.language_model.layers.{layer}");
        for op in [
            Op::WAux,
            Op::WFg,
            Op::ConvW,
            Op::ALog,
            Op::DtBias,
            Op::ONorm,
        ] {
            let name = format!("{prefix}.{}", op.name());
            let plan = geometry
                .plan(op, ranks, |role| {
                    let key = core::kda_name(&prefix, role);
                    let source = remaining.get(&key).ok_or_else(|| KdaError::Source(key))?;
                    Ok((source.dtype.clone(), source.shape.clone()))
                })
                .with_context(|| name.clone())?;
            let width = if plan.dtype == DType::F32 { 4 } else { 2 };
            let mut parts = Vec::new();
            let mut bytes = 0;
            for piece in &plan.ranks[rank] {
                let source = remaining
                    .remove(&core::kda_name(&prefix, piece.role))
                    .context("missing KDA exact source")?;
                ensure!(
                    piece.window == (0..piece.cols) && piece.at * width == bytes,
                    "{name}: noncontiguous KDA piece"
                );
                let input = if source.dtype == DType::F32 { 4 } else { 2 };
                let size = piece.elements() * width;
                parts.push(KdaPart {
                    source,
                    offset: piece.rows.start * piece.cols * input,
                    bytes: size,
                    widen: input != width,
                    heads: plan.a_log,
                });
                bytes += size;
            }
            views.push(KdaView { name, parts, bytes });
        }
    }
    exact.extend(remaining.into_values());
    Ok(views)
}

/// Native dense owners after placement. Only ranks with local tensors need an arena.
pub struct DenseRank<'a> {
    snapshot: &'a std::path::Path,
    projections: Vec<DenseProjectionStaging>,
    exact: Vec<ExactTensorStaging>,
    kda: Vec<KdaView>,
    layout: WeightArenaLayout,
    peak: u64,
}

impl<'a> DenseRank<'a> {
    /// Use the same per-layer MLA owner vector as CoreCharges. Head and context
    /// placements omit it and replicate only the unsplit attention projections.
    pub fn new(
        view: &'a CheckpointView,
        rank: usize,
        ranks: usize,
        mla_owners: Option<&[u8]>,
    ) -> Result<Option<Self>> {
        Self::with_embedding(view, rank, ranks, mla_owners, 0)
    }

    /// Mount the active exact records verbatim alongside the trellises. This
    /// describes raw staging, before KDA packing and MLA absorption for serving.
    pub fn with_embedding(
        view: &'a CheckpointView,
        rank: usize,
        ranks: usize,
        mla_owners: Option<&[u8]>,
        embedding_rank: usize,
    ) -> Result<Option<Self>> {
        Self::placed(view, rank, ranks, mla_owners, embedding_rank, false)
    }

    /// Substitute the native recurrent operands for their raw exact sources.
    pub fn with_kda(
        view: &'a CheckpointView,
        rank: usize,
        ranks: usize,
        mla_owners: Option<&[u8]>,
        embedding_rank: usize,
    ) -> Result<Option<Self>> {
        Self::placed(view, rank, ranks, mla_owners, embedding_rank, true)
    }

    fn placed(
        view: &'a CheckpointView,
        rank: usize,
        ranks: usize,
        mla_owners: Option<&[u8]>,
        embedding_rank: usize,
        pack_kda: bool,
    ) -> Result<Option<Self>> {
        ensure!(
            rank < ranks && embedding_rank < ranks,
            "invalid GLM Flash FITQ rank"
        );
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        let attention = if let Some(owners) = mla_owners {
            ensure!(
                ranks == 2
                    && owners.len() == cfg.layers
                    && cfg
                        .attention
                        .iter()
                        .zip(owners)
                        .all(|(kind, &owner)| *kind != GlmNextAttention::Mla
                            || usize::from(owner) < ranks),
                "invalid GLM Flash FITQ MLA owners"
            );
            AttentionPlacement::Layers
        } else {
            AttentionPlacement::Heads
        };
        let mut exact = Vec::new();
        for tensor in plan_exact_staging(view)? {
            let name = tensor.record_name.as_str();
            let local = if let Some((layer, leaf)) = layer_leaf(name) {
                ensure!(
                    layer < cfg.layers && tensor.layer == layer as i64,
                    "{name}: invalid GLM Flash exact layer"
                );
                !leaf.starts_with("self_attn.")
                    || cfg.attention[layer] != GlmNextAttention::Mla
                    || mla_owners.is_none_or(|owners| usize::from(owners[layer]) == rank)
            } else {
                ensure!(
                    tensor.layer == -1,
                    "{name}: invalid GLM Flash global tensor"
                );
                if name == "model.language_model.embed_tokens.weight" {
                    rank == embedding_rank
                } else {
                    rank == 0
                }
            };
            if local {
                exact.push(tensor);
            }
        }
        let projections = Self::placed_projections(&cfg, view, rank, ranks, attention, mla_owners)?;
        if projections.is_empty() && exact.is_empty() {
            return Ok(None);
        }
        let kda = if pack_kda {
            prepare_kda(&cfg, rank, ranks, &mut exact)?
        } else {
            Vec::new()
        };
        let kda_peak = kda
            .iter()
            .flat_map(|v| &v.parts)
            .map(KdaPart::scratch)
            .max()
            .unwrap_or(0);
        let kda_bytes = kda.iter().map(|v| v.bytes as u64).sum::<u64>();
        let exact_views = exact
            .iter()
            .map(|t| Ok((t.record_name.clone(), usize::try_from(t.part.byte_length)?)))
            .collect::<Result<Vec<_>>>()?;
        let layout = WeightArenaLayout::new(
            format!("glmf/fitq2/dense/{rank}"),
            projections
                .iter()
                .flat_map(DenseProjectionStaging::arena_regions)
                .chain(exact_views)
                .chain(kda.iter().map(|v| (v.name.clone(), v.bytes))),
        )?;
        let accounting = resident_accounting(&exact, &projections, &[])?;
        ensure!(
            layout.payload_bytes() as u64
                == accounting.dense_matrix_bytes.total()? + accounting.exact_bytes + kda_bytes,
            "GLM Flash FITQ mount payload disagrees with inventory"
        );
        Ok(Some(Self {
            snapshot: view.snapshot(),
            projections,
            exact,
            kda,
            layout,
            peak: accounting.peak_transient_staging_bytes.max(kda_peak as u64),
        }))
    }

    // Before placement, Layers counts each whole MLA once in the aggregate
    // inventory. Only a solved owner vector can produce a mountable Layers plan.
    fn placed_projections(
        cfg: &GlmNextConfig,
        view: &'a CheckpointView,
        rank: usize,
        ranks: usize,
        attention: AttentionPlacement,
        mla_owners: Option<&[u8]>,
    ) -> Result<Vec<DenseProjectionStaging>> {
        let mut projections = dense_slices(cfg, view, rank, ranks, attention)?;
        projections.retain(|p| {
            if p.stem == "lm_head" {
                return rank == 0;
            }
            let Some(owners) = mla_owners else {
                return true;
            };
            // Only validated layer stems reach here. KDA and FFNs stay split.
            let Some(layer) = attention_layer(&p.stem) else {
                return true;
            };
            cfg.attention[layer] != GlmNextAttention::Mla || usize::from(owners[layer]) == rank
        });
        Ok(projections)
    }

    pub fn kda(&self) -> &[KdaView] {
        &self.kda
    }

    pub fn exact(&self) -> &[ExactTensorStaging] {
        &self.exact
    }

    pub fn layout(&self) -> &WeightArenaLayout {
        &self.layout
    }
    pub fn snapshot(&self) -> &std::path::Path {
        self.snapshot
    }
    pub fn projections(&self) -> &[DenseProjectionStaging] {
        &self.projections
    }
    pub fn peak_transient_bytes(&self) -> u64 {
        self.peak
    }
}

pub(super) fn plan(ctx: &Fitq2PlanContext<'_>) -> Result<Option<ExecutablePlan>> {
    let inv = ctx.inventory;
    if !ctx.input.checkpoint().missing_shards.is_empty() || inv.routed_per_rank.is_empty() {
        return Ok(None);
    }
    let cfg = GlmNextConfig::from_hf(&ctx.view.config()?)?;
    let exact = plan_exact_staging(ctx.view)?;
    let dense = DenseRank::placed_projections(
        &cfg,
        ctx.view,
        0,
        ctx.rtx_gpus,
        ctx.attention_placement,
        None,
    )?;

    let slices = inv
        .dense_slices
        .as_ref()
        .context("missing GLM Flash dense slices")?;
    ensure!(
        slices.len() == dense.len()
            && dense.iter().all(|d| {
                slices.get(&d.stem).is_some_and(|s| {
                    s.tp == d.ranks && s.shape == d.local_shape && s.bytes == d.matrix_bytes()
                })
            }),
        "GLM Flash FITQ dense staging disagrees with inventory"
    );

    let order = ExpertTileOrder::InputMajor;
    let prefill = ctx
        .options
        .layout
        .as_ref()
        .map_or(ctx.options.fitq_prefill, |l| l.fitq_prefill);
    let routed = plan_routed_staging(
        ctx.view,
        inv.routed_tp,
        0,
        ctx.options.placement.spark_ranks() != 0,
        prefill == Request::Int8,
        order,
    )?;
    ensure!(
        routed.keys().eq(inv.routed_per_rank.keys()),
        "GLM Flash FITQ routed layer mismatch"
    );
    let mut layers = Vec::new();
    for (i, &is_dense) in cfg.dense.iter().enumerate() {
        if is_dense {
            continue;
        }
        let short = format!("model.layers.{i}.mlp");
        let long = format!("model.language_model.layers.{i}.mlp");
        let Some(layer) = routed.get(&short).or_else(|| routed.get(&long)) else {
            return Ok(None);
        };
        ensure!(
            layer.hidden == cfg.hidden
                && layer.experts == cfg.experts
                && layer.global_intermediate == cfg.moe_intermediate
                && layer.gated,
            "invalid GLM Flash FITQ expert geometry at layer {i}"
        );
        if !layer
            .tiers
            .iter()
            .map(|t| t.marker as usize)
            .eq(FITQ_FQ_TIERS)
        {
            return Ok(None);
        }
        ensure!(
            layer.matrix_bytes == inv.routed_per_rank[&layer.layer_prefix],
            "GLM Flash FITQ routed staging disagrees with inventory at layer {i}"
        );
        layers.push(layer);
    }
    ensure!(
        layers.len() == routed.len(),
        "unexpected or ambiguous GLM Flash routed layer"
    );
    let mut accounting = resident_accounting(&exact, &dense, &layers)?;
    ensure!(
        accounting.exact_bytes == inv.exact_bytes,
        "GLM Flash FITQ exact tensor bytes mismatch"
    );

    // The executor mounts one arena in numeric layer order. Per-layer layouts
    // omit padding from the final view to the next layer's first view.
    let arena = WeightArenaLayout::new(
        "glmf/fitq2/routed",
        layers.iter().flat_map(|layer| {
            layer
                .arena_regions
                .iter()
                .map(move |(name, bytes)| (format!("{}.{name}", layer.layer_prefix), *bytes))
        }),
    )?;
    let padding = arena.padding_bytes() as u64;
    accounting.total_resident_bytes = accounting
        .total_resident_bytes
        .checked_sub(accounting.routed_arena_alignment_bytes)
        .and_then(|v| v.checked_add(padding))
        .context("GLM Flash FITQ rank arena overflow")?;
    accounting.routed_arena_alignment_bytes = padding;
    accounting.validate()?;

    Ok(Some(ExecutablePlan {
        runtime: RuntimeStatus::Planned,
        accounting,
        expert_tile_order: order,
        memory_layout: None,
        placement_supported: false,
        fits: false,
        hints: vec![Hint {
            what: "GLM Flash FITQ staging covers active exact tensors, one dense slice and one routed shard before placement".into(),
            how: "Serving requires the native dense arena, validated kernel packages and a solved device layout".into(),
        }],
    }))
}

#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub fn generate_dense_checkpoint(dir: &std::path::Path) -> Result<()> {
    use cuteafd_loader_io::formats::fitq2::fixture::{
        FixtureLinearSpec, generate_custom_checkpoint,
    };
    use serde_json::json;
    let mut linears = Vec::new();
    let mut add = |layer, stem: String, code: &str| {
        linears.push(FixtureLinearSpec {
            record_name: format!("{stem}.weight"),
            layer,
            role: "proj".into(),
            shape: [256, 256],
            code: code.into(),
            sign_in: "input".into(),
            shard: 0,
        });
    };
    add(
        0,
        "model.language_model.layers.0.self_attn.q_proj".into(),
        "fq6",
    );
    add(
        0,
        "model.language_model.layers.0.self_attn.o_proj".into(),
        "fq6",
    );
    add(
        1,
        "model.language_model.layers.1.self_attn.q_b_proj".into(),
        "fq6",
    );
    add(-1, "lm_head".into(), "fq6");
    for (layer, root) in [(0, "model"), (1, "model.language_model")] {
        for (expert, code) in [(0, "fq2"), (1, "fq3")] {
            for leaf in ["gate_proj", "up_proj", "down_proj"] {
                add(
                    layer,
                    format!("{root}.layers.{layer}.mlp.experts.{expert}.{leaf}"),
                    code,
                );
            }
        }
    }
    linears[0].shape = [2048, 256];
    linears[1].shape = [256, 2048];
    linears[1].sign_in = "out".into();
    generate_custom_checkpoint(
        dir,
        1,
        2,
        Some(Some(128)),
        &[("input", 256, 0, 0), ("out", 2048, 0, 0)],
        &linears,
        &[
            (
                "model.language_model.norm.weight",
                "BF16",
                vec![256],
                -1,
                "norm",
                0,
            ),
            (
                "model.language_model.embed_tokens.weight",
                "BF16",
                vec![256, 256],
                -1,
                "embedding",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.f_a_proj.weight",
                "BF16",
                vec![128, 256],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.g_a_proj.weight",
                "BF16",
                vec![128, 256],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.b_proj.weight",
                "BF16",
                vec![16, 256],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.f_b_proj.weight",
                "BF16",
                vec![2048, 128],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.g_b_proj.weight",
                "BF16",
                vec![2048, 128],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.q_conv1d.weight",
                "BF16",
                vec![2048, 1, 4],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.k_conv1d.weight",
                "BF16",
                vec![2048, 1, 4],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.v_conv1d.weight",
                "BF16",
                vec![2048, 1, 4],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.dt_bias",
                "F32",
                vec![2048],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.A_log",
                "F32",
                vec![16],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.o_norm.weight",
                "BF16",
                vec![128],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.1.self_attn.q_a_layernorm.weight",
                "BF16",
                vec![256],
                1,
                "norm",
                0,
            ),
            (
                "model.language_model.layers.1.input_layernorm.weight",
                "BF16",
                vec![256],
                1,
                "norm",
                0,
            ),
        ],
    );
    let path = dir.join("config.json");
    let generated: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let config = json!({
        "architectures": ["Glm5NextForConditionalGeneration"], "model_type": "glm5_next",
        "quantization_config": generated["quantization_config"], "num_hidden_layers": 2,
        "vocab_size": 256, "hidden_size": 256, "layer_types": ["linear_attention","deepseek_sparse_attention"],
        "intermediate_size": 256, "n_routed_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 256,
        "hc_mult": 4, "mla_use_nope": true, "num_attention_heads": 2, "q_lora_rank": 256,
        "kv_lora_rank": 256, "qk_nope_head_dim": 128, "v_head_dim": 128, "index_topk": 64,
        "linear_attn_config": {"num_heads": 16, "head_dim": 128, "short_conv_kernel_size": 4, "gate_lower_bound": -5.0}
    });
    std::fs::write(path, serde_json::to_vec(&config)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_plan::plan::{PlanInput, PlanOptions, render};

    #[test]
    fn glmf_fitq2_staging_before_placement() -> Result<()> {
        let dir = tempfile::tempdir()?;
        generate_dense_checkpoint(dir.path())?;
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let cfg = GlmNextConfig::from_hf(&input.checkpoint().view.as_ref().unwrap().config()?)?;
        let view = input.checkpoint().view.as_ref().unwrap();
        let original = plan_dense_staging(view, &core::expected(&cfg), 0, 1, |stem| {
            core::split(&cfg, stem)
        })?;
        let whole = dense_slices(&cfg, view, 0, 1, AttentionPlacement::Heads)?;
        use cuteafd_loader_placement::formats::fitq2::dense_staging_arena_layout;
        assert_eq!(
            dense_staging_arena_layout("tp1", &original)?.bytes(),
            dense_staging_arena_layout("tp1", &whole)?.bytes()
        );
        let mla = "model.language_model.layers.1.self_attn.q_b_proj";
        assert_eq!(
            split(&cfg, mla, AttentionPlacement::Heads),
            Some(CoreSplit::Output)
        );
        assert_eq!(
            split(&cfg, mla, AttentionPlacement::Layers),
            Some(CoreSplit::Whole)
        );
        let opts = PlanOptions {
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };
        for sparks in [0, 2] {
            let report = input.plan_spark_count(&opts, 2, Some(sparks))?;
            assert!(
                !report.fits
                    && !report.placement_supported
                    && !report.executable()
                    && !report.wip_launchable()
            );
            assert_eq!(report.runtime, Some(RuntimeStatus::Planned));
            assert!(report.memory_layout.is_none());
            assert!(render(&report).contains("native FITQ staging only"));
            let inv = report.fitq2.unwrap();
            assert_eq!(inv.expert_tile_order, Some(ExpertTileOrder::InputMajor));
            let a = inv.resident_accounting.as_ref().unwrap();
            a.validate()?;
            assert_eq!(a.other_bytes, 0);
            assert_eq!(
                a.exact_bytes,
                3 * 512
                    + 256 * 256 * 2
                    + 2 * (2 * 128 * 256 + 16 * 256 + 2 * 2048 * 128 + 3 * 2048 * 4 + 128)
                    + 4 * (2048 + 16)
            );
            let first = cuteafd_loader_placement::formats::fitq2::plan_routed_layer_staging(
                input.checkpoint().view.as_ref().unwrap(),
                "model.layers.0.mlp",
                inv.routed_tp,
                0,
                sparks != 0,
                false,
                ExpertTileOrder::InputMajor,
            )?;
            // Identical layers end on a 16-byte row-scale header offset. Only the
            // first one needs 240 bytes of trailing padding in the mounted arena.
            assert_eq!(first.arena_bytes % 256, 16);
            assert_eq!(
                a.routed_arena_alignment_bytes,
                2 * first.arena_alignment_bytes + 240
            );
            assert_eq!(a.routed_matrix_bytes.total()?, inv.per_rank_routed_bytes()?);
            assert!(a.dense_matrix_bytes.total()? > 0 && a.peak_transient_staging_bytes > 0);
        }
        Ok(())
    }
}
