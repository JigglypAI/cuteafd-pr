//! Mount a placed native dense shard independently of serving qualification.
use super::head::GlmfHead;
use crate::shared::{
    dense_trellis::CoreWeights,
    fitq2_staging::{
        DeviceWeightArenaSink, Fitq2ArenaSink, Fitq2SourceReader, StagingStats,
        stage_dense_projections, stage_exact_tensors, take_dense_weights,
    },
    memory::{
        device::{Allocation, Device},
        weight_arena::DeviceWeightArena,
    },
};
use anyhow::{Context, Result, ensure};
use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::{DenseRank, layer_leaf};
use std::collections::BTreeMap;

/// Keys inside each layer match GlmfLayer::core. The exact map holds raw
/// checkpoint views and any prepared KDA views under their native arena keys.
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
        exact.len() == plan.exact().len() + plan.kda().len()
            && plan
                .exact()
                .iter()
                .all(|t| exact.contains_key(&t.record_name))
            && plan.kda().iter().all(|v| exact.contains_key(&v.name)),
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
    let mut peak = stage_exact_tensors(plan.snapshot(), plan.exact(), sink)?;
    let mut reader = Fitq2SourceReader::new(plan.snapshot());
    for view in plan.kda() {
        let mut dst = 0;
        for part in &view.parts {
            let mut scratch = vec![0; part.scratch()];
            peak = peak.max(scratch.capacity());
            let source = &part.source.part;
            let bytes = if let Some(heads) = part.heads {
                reader.read_exact_at(source, 0, &mut scratch)?;
                cuteafd_loader_placement::kda::validate_a_log(&scratch, heads)?;
                &scratch[part.offset..part.offset + part.bytes]
            } else if part.widen {
                let (raw, out) = scratch.split_at_mut(part.bytes / 2);
                reader.read_exact_at(source, part.offset as u64, raw)?;
                for (src, dst) in raw.chunks_exact(2).zip(out.chunks_exact_mut(4)) {
                    dst[2..].copy_from_slice(src);
                }
                &*out
            } else {
                reader.read_exact_at(source, part.offset as u64, &mut scratch)?;
                &scratch[..]
            };
            sink.write_view(&view.name, dst, bytes)?;
            dst += bytes.len();
        }
    }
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
            assert_eq!(stats.unique_sign_unpacks, 2);
            assert_eq!(stats.sign_cache_hits + 2, plan.projections().len());
            let prepared = DenseRank::with_kda(
                &view,
                rank,
                ranks,
                owners.as_ref().map(|o| o.as_slice()),
                ranks - 1,
            )?
            .unwrap();
            let mut packed = HostArenaSink::new(prepared.layout().clone());
            let stats_kda = stage(&prepared, &mut packed)?;
            packed.verify_complete()?;
            assert_eq!(
                stats_kda.peak_transient_bytes as u64,
                prepared.peak_transient_bytes()
            );
            assert_eq!(prepared.exact().len() + 11, plan.exact().len());
            assert_eq!(prepared.kda().len(), 6);
            let prefix = "model.language_model.layers.0";
            for (name, leaves) in [
                (
                    "w_aux",
                    &["f_a_proj.weight", "g_a_proj.weight", "b_proj.weight"][..],
                ),
                ("w_fg", &["f_b_proj.weight", "g_b_proj.weight"]),
                (
                    "conv_w",
                    &["q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"],
                ),
                ("a_log", &["A_log"]),
                ("dt_bias", &["dt_bias"]),
                ("o_norm", &["o_norm.weight"]),
            ] {
                let mut expected = vec![];
                for leaf in leaves {
                    let key = format!("{prefix}.self_attn.{leaf}");
                    assert!(prepared.layout().view(&key).is_none());
                    let raw = sink.view_bytes(&key)?;
                    let local = if matches!(
                        *leaf,
                        "f_a_proj.weight" | "g_a_proj.weight" | "o_norm.weight"
                    ) {
                        raw
                    } else {
                        &raw[rank * raw.len() / ranks..(rank + 1) * raw.len() / ranks]
                    };
                    if name == "conv_w" {
                        for word in local.chunks_exact(2) {
                            expected.extend([0, 0, word[0], word[1]]);
                        }
                    } else {
                        expected.extend_from_slice(local);
                    }
                }
                assert_eq!(packed.view_bytes(&format!("{prefix}.{name}"))?, expected);
            }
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
            assert_eq!(kda["self_attn.q_proj"].local_shape, [2048 / ranks, 256]);
            let out = kda["self_attn.o_proj"];
            assert_eq!(
                out.input_range,
                rank * 2048 / ranks..(rank + 1) * 2048 / ranks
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
