//! Native FITQ staging before per-device placement. The inventory describes one
//! dense slice and one routed shard, which may belong to different devices.
use super::{GlmNextAttention, GlmNextConfig, Hint, RuntimeStatus};
use crate::families::glm5_flash::core::{self, CoreSplit};
use anyhow::{Context, Result, ensure};
use cuteafd_loader_io::formats::exl3_storage::FITQ_FQ_TIERS;
use cuteafd_loader_placement::{
    formats::fitq2::{
        ExpertTileOrder, plan_dense_staging, plan_exact_staging, plan_routed_staging,
        resident_accounting,
    },
    placement::AttentionPlacement,
    plan::fitq_prefill::Request,
    serving_capacity::WeightArenaLayout,
};
use cuteafd_loader_plan::plan::fitq2::{ExecutablePlan, Fitq2PlanContext};

pub(super) fn split(
    cfg: &GlmNextConfig,
    stem: &str,
    attention: AttentionPlacement,
) -> Option<CoreSplit> {
    let split = core::split(cfg, stem)?;
    // In layer placement MLA stays whole. KDA and FFNs retain TP.
    let layer = stem
        .strip_prefix("model.language_model.layers.")
        .and_then(|s| s.split_once(".self_attn."))
        .and_then(|(index, _)| index.parse::<usize>().ok());
    if attention == AttentionPlacement::Layers
        && layer.is_some_and(|i| cfg.attention[i] == GlmNextAttention::Mla)
    {
        return Some(CoreSplit::Whole);
    }
    Some(split)
}

pub(super) fn plan(ctx: &Fitq2PlanContext<'_>) -> Result<Option<ExecutablePlan>> {
    let inv = ctx.inventory;
    if !ctx.input.checkpoint().missing_shards.is_empty() || inv.routed_per_rank.is_empty() {
        return Ok(None);
    }
    let cfg = GlmNextConfig::from_hf(&ctx.view.config()?)?;
    let exact = plan_exact_staging(ctx.view)?;
    let dense = plan_dense_staging(ctx.view, &core::expected(&cfg), 0, ctx.rtx_gpus, |stem| {
        split(&cfg, stem, ctx.attention_placement)
    })?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::formats::fitq2::fixture::{
        FixtureLinearSpec, generate_custom_checkpoint,
    };
    use cuteafd_loader_plan::plan::{PlanInput, PlanOptions, render};
    use serde_json::json;

    #[test]
    fn glmf_fitq2_staging_before_placement() -> Result<()> {
        let dir = tempfile::tempdir()?;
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
        generate_custom_checkpoint(
            dir.path(),
            1,
            2,
            Some(Some(128)),
            &[("input", 256, 0, 0)],
            &linears,
            &[("model.norm.weight", "BF16", vec![256], -1, "norm", 0)],
        );
        let path = dir.path().join("config.json");
        let generated: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let config = json!({
            "architectures": ["Glm5NextForConditionalGeneration"], "model_type": "glm5_next",
            "quantization_config": generated["quantization_config"], "num_hidden_layers": 2,
            "vocab_size": 256, "hidden_size": 256, "layer_types": ["linear_attention","deepseek_sparse_attention"],
            "intermediate_size": 256, "n_routed_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 256,
            "hc_mult": 4, "mla_use_nope": true, "num_attention_heads": 2, "q_lora_rank": 256,
            "kv_lora_rank": 256, "qk_nope_head_dim": 128, "v_head_dim": 128, "index_topk": 64,
            "linear_attn_config": {"num_heads": 2, "head_dim": 128, "short_conv_kernel_size": 4, "gate_lower_bound": -5.0}
        });
        std::fs::write(path, serde_json::to_vec(&config)?)?;
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let cfg = GlmNextConfig::from_hf(&config)?;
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
            assert_eq!(a.exact_bytes, 512);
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
