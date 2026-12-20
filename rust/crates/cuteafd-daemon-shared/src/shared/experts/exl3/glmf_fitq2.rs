//! Bind the native GLM Flash Q2/Q3 planes to the existing routed executor.
//! No legacy tensor catalog, weight repacking or layer-local CUDA allocations.
use super::{ArenaOwner, Exl3Weights, ExpertLoadBudget, V41Exl3Layer, V41Exl3Residency, WeightBuffer};
use crate::shared::{
    experts::weight_layout,
    fitq2_staging::{DeviceWeightArenaSink, Fitq2ArenaSink, routed_initial_words, stage_routed_layer},
    memory::{device::Device, weight_arena::DeviceWeightArena},
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::{ExpertGeometry, memory_layout::ArenaTag};
use cuteafd_loader_io::{Exl3Codebook, formats::exl3_storage::FITQ_FQ_TIERS};
use cuteafd_loader_placement::{
    V41Exl3ResidentBuffer,
    formats::fitq2::{ExpertTileOrder, RoutedLayerStaging, plan_routed_layer_staging},
    plan::checkpoint::CheckpointView,
};

fn residency(layer: usize, plan: &RoutedLayerStaging) -> Result<V41Exl3Residency> {
    plan.verify_accounting()?;
    ensure!(
        plan.gated
            && plan.tile_order == ExpertTileOrder::InputMajor
            && plan.tiers.iter().map(|t| t.marker as usize).eq(FITQ_FQ_TIERS),
        "{}: expected gated input-major FITQ 2.0 fq2/fq3 experts",
        plan.layer_prefix
    );
    let mut buffers = plan
        .arena_regions
        .iter()
        .map(|(name, bytes)| V41Exl3ResidentBuffer {
            name: name.clone(),
            bytes: *bytes,
            initial_words: Vec::new(),
        })
        .collect::<Vec<_>>();
    routed_initial_words(plan, |name, words| {
        let buffer = buffers
            .iter_mut()
            .find(|buffer| buffer.name == name)
            .with_context(|| format!("missing FITQ 2.0 region {name}"))?;
        ensure!(
            std::mem::size_of_val(words) <= buffer.bytes,
            "oversized FITQ 2.0 header {name}"
        );
        buffer.initial_words.extend_from_slice(words);
        Ok(())
    })?;
    Ok(V41Exl3Residency {
        layer: V41Exl3Layer::Backbone(layer),
        world: plan.world,
        rank: plan.rank,
        codebook: Exl3Codebook::FitqF32,
        ergo_unit_major: false,
        ling_slice: None,
        ergo_spark_grouped: false,
        intermediate_start: plan.intermediate_start,
        experts: plan.experts,
        intermediate: plan.local_intermediate,
        tiers: FITQ_FQ_TIERS.to_vec(),
        projection_counts: plan
            .tiers
            .iter()
            .map(|t| [t.gate_count, t.up_count, t.down_count])
            .collect(),
        unit_map: None,
        buffers,
        loads: Vec::new(),
    })
}

// The shared staging sink expects layer-local names. Qualify them within
// one rank-wide arena, so its coverage check spans every selected layer.
struct LayerSink<'a> {
    prefix: &'a str,
    rank: &'a mut dyn Fitq2ArenaSink,
}
impl Fitq2ArenaSink for LayerSink<'_> {
    fn write_view(&mut self, name: &str, offset: usize, bytes: &[u8]) -> Result<()> {
        self.rank.write_view(&format!("{}.{name}", self.prefix), offset, bytes)
    }
    fn zero_view(&mut self, name: &str, offset: usize, len: usize) -> Result<()> {
        self.rank.zero_view(&format!("{}.{name}", self.prefix), offset, len)
    }
}

pub(in crate::shared::experts) fn plan(
    view: &CheckpointView,
    layer: usize,
    world: usize,
    rank: usize,
    a8: bool,
) -> Result<(RoutedLayerStaging, V41Exl3Residency)> {
    let geometry = ExpertGeometry::GLM5_FLASH;
    let records = &view.fitq2().context("missing FITQ 2.0 manifest")?.records;
    let short = format!("model.layers.{layer}.mlp");
    let long = format!("model.language_model.layers.{layer}.mlp");
    let mut names = [short, long].into_iter().filter(|name| {
        let prefix = format!("{name}.experts.");
        records
            .range(prefix.clone()..)
            .next()
            .is_some_and(|(key, _)| key.starts_with(&prefix))
    });
    let prefix = names.next().context("missing GLM Flash routed layer")?;
    ensure!(names.next().is_none(), "ambiguous GLM Flash layer {layer}");
    let plan = plan_routed_layer_staging(view, &prefix, world, rank, false, a8, ExpertTileOrder::InputMajor)?;
    ensure!(
        plan.hidden == geometry.hidden as usize
            && plan.experts == geometry.experts as usize
            && plan.global_intermediate == geometry.intermediate as usize,
        "{prefix}: incorrect GLM Flash geometry"
    );
    let layout = residency(layer, &plan)?;
    Ok((plan, layout))
}

pub(in crate::shared::experts) fn mount<'a>(
    device: Device<'a>,
    view: &CheckpointView,
    plans: Vec<(RoutedLayerStaging, V41Exl3Residency)>,
    workspace: usize,
    budget: usize,
) -> Result<Vec<Exl3Weights<'a>>> {
    let regions = plans.iter().flat_map(|(p, _)| {
        p.arena_regions
            .iter()
            .map(move |(name, bytes)| (format!("{}.{name}", p.layer_prefix), *bytes))
    });
    let layout = weight_layout::layout(device.id, "glmf-fitq2", regions)?;
    weight_layout::admit(&layout, 0, workspace, budget)?;
    let arena = DeviceWeightArena::new(device, layout, ArenaTag::experts("experts/rtx-onboard"))?;
    let mut sink = DeviceWeightArenaSink::new(device, &arena)?;
    for (p, _) in &plans {
        stage_routed_layer(
            view.snapshot(),
            p,
            &mut LayerSink {
                prefix: &p.layer_prefix,
                rank: &mut sink,
            },
        )?;
    }
    // Verify the complete upload, then reopen views that retain the arena
    // independently of the short-lived staging borrow.
    drop(sink.into_allocations()?);
    let mut end = 0;
    let mut weights = Vec::new();
    for (p, layout) in plans {
        let start = end;
        let mut views = Vec::new();
        let mut buffers = Vec::new();
        for spec in &layout.buffers {
            let key = format!("{}.{}", p.layer_prefix, spec.name);
            let view = arena.view(&key, spec.bytes)?;
            let region = arena.layout().view(&key).context("missing FITQ 2.0 region")?;
            ensure!(
                region.offset() >= end && region.bytes() == spec.bytes,
                "misplaced FITQ 2.0 plane"
            );
            end = region.offset() + spec.bytes;
            buffers.push(WeightBuffer { buffer: view.buffer });
            views.push(view);
        }
        // Charge inter-layer alignment once, to the layer following the gap.
        weights.push(Exl3Weights {
            buffers,
            layout,
            _arena: ArenaOwner::GlmfFitq2(views),
            budget: ExpertLoadBudget {
                resident_bytes: end - start,
                device_staging_bytes: 0,
                pinned_host_bytes: 0,
                read_scratch_bytes: 0,
            },
            fitq_ws_a8_bound: Default::default(),
            fitq_ws_a8_shared_suh: Default::default(),
        });
    }
    ensure!(end == arena.layout().bytes(), "unbound FITQ 2.0 arena bytes");
    Ok(weights)
}
