//! Mount a placed native dense shard independently of serving qualification.
use super::head::GlmfHead;
use crate::shared::{
    dense_trellis::CoreWeights,
    fitq2_staging::{StagingStats, stage_dense_projections_to_device_arena},
    memory::{device::Device, weight_arena::DeviceWeightArena},
};
use anyhow::{Context, Result, ensure};
use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::DenseRank;
use std::collections::BTreeMap;

/// Keys inside each layer match GlmfLayer::core. Native (exact) operands
/// belong to the separate exact-tensor pass.
pub struct DenseWeights<'a> {
    pub head: Option<GlmfHead<'a>>,
    pub layers: BTreeMap<usize, BTreeMap<String, CoreWeights<'a>>>,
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
    let (weights, stats) = stage_dense_projections_to_device_arena(
        device,
        plan.snapshot(),
        arena,
        plan.projections(),
    )?;
    let (head, layers) = bind(plan, weights, stats)?;
    Ok(DenseWeights {
        head: head.map(GlmfHead::K6),
        layers,
        stats,
    })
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
        let (layer, leaf) = stem
            .strip_prefix("model.language_model.layers.")
            .and_then(|s| s.split_once('.'))
            .context("invalid GLM Flash FITQ projection")?;
        layers
            .entry(layer.parse()?)
            .or_default()
            .insert(leaf.into(), weight);
    }
    Ok((head, layers))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::fitq2_staging::{HostArenaSink, stage_dense_projections};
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
            let plan =
                DenseRank::new(&view, rank, ranks, owners.as_ref().map(|o| o.as_slice()))?.unwrap();
            let mut sink = HostArenaSink::new(plan.layout().clone());
            let stats = stage_dense_projections(plan.snapshot(), plan.projections(), &mut sink)?;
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
