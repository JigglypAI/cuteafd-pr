//! Mount a placed native dense shard independently of serving qualification.
use super::head::GlmfHead;
use crate::shared::{
    dense_trellis::CoreWeights,
    fitq2_staging::{
        DeviceWeightArenaSink, Fitq2ArenaSink, StagingStats, stage_dense_projections,
        stage_exact_tensors, take_dense_weights,
    },
    memory::{
        device::{Allocation, Device},
        weight_arena::DeviceWeightArena,
    },
};
use anyhow::{Context, Result, ensure};
use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::{DenseRank, layer_leaf};
use std::collections::BTreeMap;

/// Keys inside each layer match GlmfLayer::core. Exact views retain logical
/// checkpoint names and source shapes until the serving transforms are bound.
pub struct DenseWeights<'a> {
    pub head: Option<GlmfHead<'a>>,
    pub layers: BTreeMap<usize, BTreeMap<String, CoreWeights<'a>>>,
    pub exact: BTreeMap<String, Allocation<'a>>,
    pub stats: StagingStats,
}

pub fn load_dense<'a>(
    plan: &DenseRank<'_>,
    device: Device<'a>,
    arena: &'a DeviceWeightArena<'a>,
) -> Result<DenseWeights<'a>> {
    ensure!(
        arena.layout() == plan.layout(),
        "GLM Flash FITQ dense arena differs from admission"
    );
    let mut sink = DeviceWeightArenaSink::new(device, arena)?;
    let stats = stage(plan, &mut sink)?;
    let mut exact = sink.into_allocations()?;
    let weights = take_dense_weights(plan.projections(), &mut exact)?;
    ensure!(
        exact.keys().eq(plan.exact().iter().map(|t| &t.record_name)),
        "GLM Flash FITQ exact views differ from plan"
    );
    let (head, layers) = bind(plan, weights, stats)?;
    Ok(DenseWeights {
        head: head.map(GlmfHead::K6),
        layers,
        exact,
        stats,
    })
}

fn stage(plan: &DenseRank<'_>, sink: &mut dyn Fitq2ArenaSink) -> Result<StagingStats> {
    let peak = stage_exact_tensors(plan.snapshot(), plan.exact(), sink)?;
    let mut stats = stage_dense_projections(plan.snapshot(), plan.projections(), sink)?;
    stats.peak_transient_bytes = stats.peak_transient_bytes.max(peak);
    Ok(stats)
}

type Layers<T> = BTreeMap<usize, BTreeMap<String, T>>;

fn bind<T>(
    plan: &DenseRank<'_>,
    mut weights: BTreeMap<String, T>,
    stats: StagingStats,
) -> Result<(Option<T>, Layers<T>)> {
    ensure!(
        stats.peak_transient_bytes as u64 <= plan.peak_transient_bytes(),
        "GLM Flash FITQ dense scratch exceeded its planned peak"
    );
    ensure!(
        weights
            .keys()
            .map(String::as_str)
            .eq(plan.projections().iter().map(|p| p.stem.as_str())),
        "GLM Flash FITQ dense weights differ from planned stems"
    );
    let head = weights.remove("lm_head");
    let mut layers = Layers::new();
    for (stem, weight) in weights {
        let (layer, leaf) = layer_leaf(&stem).context("invalid GLM Flash FITQ projection")?;
        layers.entry(layer).or_default().insert(leaf.into(), weight);
    }
    Ok((head, layers))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::fitq2_staging::HostArenaSink;
    use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::generate_dense_checkpoint;
    use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
    use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};

    #[test]
    fn glmf_fitq2_dense_mount() -> Result<()> {
        let dir = tempfile::tempdir()?;
        generate_dense_checkpoint(dir.path())?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        assert!(DenseRank::new(&view, 1, 2, Some(&[0, 2])).is_err());
        for (rank, ranks, owners) in [
            (0, 1, None),
            (0, 2, Some([0, 1])),
            (1, 2, Some([0, 1])),
            (1, 2, None),
        ] {
            let plan = DenseRank::with_embedding(
                &view,
                rank,
                ranks,
                owners.as_ref().map(|o| o.as_slice()),
                ranks - 1,
            )?
            .unwrap();
            let mut sink = HostArenaSink::new(plan.layout().clone());
            let stats = stage(&plan, &mut sink)?;
            let has = |name: &str| {
                plan.layout()
                    .view(&format!("model.language_model.{name}"))
                    .is_some()
            };
            assert_eq!(has("norm.weight"), rank == 0);
            assert_eq!(has("embed_tokens.weight"), rank == ranks - 1);
            assert!(has("layers.0.self_attn.dt_bias") && has("layers.1.input_layernorm.weight"));
            assert_eq!(
                has("layers.1.self_attn.q_a_layernorm.weight"),
                owners.is_none() || rank == 1
            );
            for t in plan.exact() {
                use std::os::unix::fs::FileExt;
                let mut bytes = vec![0; t.part.byte_length as usize];
                std::fs::File::open(dir.path().join(&t.part.shard))?
                    .read_exact_at(&mut bytes, t.part.byte_offset)?;
                assert_eq!(sink.view_bytes(&t.record_name)?, bytes);
            }
            assert_eq!(
                stats.peak_transient_bytes as u64,
                plan.peak_transient_bytes()
            );
            sink.verify_complete()?;
            assert_eq!(stats.unique_sign_unpacks, 1);
            assert_eq!(stats.sign_cache_hits + 1, plan.projections().len());
            let mut views = BTreeMap::new();
            for p in plan.projections() {
                for (name, bytes) in p.arena_regions() {
                    assert_eq!(sink.view_bytes(&name)?.len(), bytes);
                    assert_eq!(plan.layout().view(&name).unwrap().offset() % 256, 0);
                }
                views.insert(p.stem.clone(), p);
            }
            let (head, layers) = bind(&plan, views, stats)?;
            assert_eq!(head.is_some(), rank == 0);
            let kda = &layers[&0];
            assert_eq!(kda["self_attn.q_proj"].local_shape, [256 / ranks, 256]);
            let out = kda["self_attn.o_proj"];
            assert_eq!(
                out.input_range,
                rank * 256 / ranks..(rank + 1) * 256 / ranks
            );
            assert_eq!(out.side == TrellisSide::Input, ranks == 2);
            assert_eq!(layers.contains_key(&1), owners.is_none() || rank == 1);
            if let Some(mla) = layers.get(&1) {
                assert_eq!(
                    mla["self_attn.q_b_proj"].ranks,
                    if owners.is_some() { 1 } else { ranks }
                );
            }
        }
        Ok(())
    }
}
