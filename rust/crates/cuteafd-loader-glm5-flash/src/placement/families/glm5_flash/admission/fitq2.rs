//! Dense FITQ target alternatives for the GLM Flash physical solver.
use super::*;
use crate::plan::families::glm5_flash::fitq2::{DenseRank, EMBEDDING};
use anyhow::{Context, Result, ensure};
use cuteafd_loader_placement::{
    plan::checkpoint::CheckpointView, serving_capacity::WeightArenaLayout,
};

pub(super) struct Profile<'a> {
    modes: Vec<LayerMode>,
    homes: Vec<Vec<DenseRank<'a>>>,
}

impl<'a> Profile<'a> {
    fn new(view: &'a CheckpointView, input: &GlmfInputs<'_>) -> Result<Self> {
        let ranks = input.gpus.len();
        let modes = modes(input);
        let owners = (input.attention.mode == AttentionPlacement::Layers).then(|| {
            modes
                .iter()
                .map(|mode| match mode {
                    LayerMode::Whole { gpu, .. } => *gpu,
                    _ => 0, // KDA stays split.
                })
                .collect::<Vec<_>>()
        });
        let mut homes = Vec::new();
        for home in 0..ranks {
            let mut plans = Vec::new();
            for rank in 0..ranks {
                let plan = DenseRank::prepared(view, rank, ranks, owners.as_deref(), home)?
                    .context("missing GLM Flash FITQ dense rank")?;
                ensure!(
                    plan.layout().view(EMBEDDING).is_some() == (home == rank),
                    "missing or misplaced GLM Flash FITQ embedding"
                );
                plans.push(plan);
            }
            homes.push(plans);
        }
        Ok(Self { modes, homes })
    }

    fn layouts(&self) -> Vec<Vec<WeightArenaLayout>> {
        self.homes
            .iter()
            .map(|plans| plans.iter().map(|plan| plan.layout().clone()).collect())
            .collect()
    }

    // This inventory declares the movable embedding. Only the solver's selected
    // arena backings charge device memory, including their internal padding.
    fn resident(&self) -> Vec<GlmfResidentRank> {
        self.homes[0]
            .iter()
            .map(|plan| {
                let layout = plan.layout();
                let embedding = layout.view(EMBEDDING).map_or(0, |v| v.bytes() as u64);
                GlmfResidentRank {
                    embedding,
                    weights: layout.bytes() as u64 - embedding,
                }
            })
            .collect()
    }

    // The serial mount reuses host RAM across ranks and between ordinary
    // transform scratch and the pinned MLA reader. Charge only the highest use.
    pub(super) fn staging<'b>(
        &self,
        home: usize,
        maximum: u64,
        activation: &'b p::Activation,
    ) -> impl Iterator<Item = p::Component> + 'b {
        let plans = &self.homes[home];
        let bytes = plans
            .iter()
            .map(DenseRank::peak_transient_bytes)
            .max()
            .unwrap();
        let pinned = plans
            .iter()
            .flat_map(|plan| plan.absorptions())
            .map(|a| a.pinned as u64)
            .max()
            .unwrap_or(0);
        // The shared host budget counts both pieces. Only the pinned extent
        // creates portable mappings on every GPU. The pageable portion is
        // the excess of the serial peak, never a second full scratch request.
        [
            ("glmf.fitq2.dense.mla", p::Location::PINNED, pinned),
            ("glmf.fitq2.dense.load", p::Location::HOST, bytes - pinned),
        ]
        .into_iter()
        .filter(|(_, _, size)| *size != 0)
        .map(move |(id, location, size)| {
            let owner = p::Allocation::buffer(
                id,
                location,
                size,
                p::Lifetime {
                    first: p::Phase::Load,
                    last: p::Phase::Load,
                },
                Category::Staging,
                "FITQ dense reader",
            );
            let mut component =
                p::Component::allocation(owner, p::ByteCurve::fixed(size, maximum), false, maximum);
            component.activation = activation.clone();
            component
        })
    }
}

/// Solve with caller-provided expert and workspace facts. Mount the returned
/// dense ranks sequentially, in rank order. This does not qualify serving.
pub fn admit_dense<'a>(
    view: &'a CheckpointView,
    mut input: GlmfInputs<'_>,
    sms: usize,
    rtx_experts: bool,
    mut process: ProcessOwners,
) -> Result<(AdmittedGlmf, Vec<DenseRank<'a>>)> {
    let ranks = input.gpus.len();
    let mut cfg = GlmNextConfig::from_hf(&view.config()?)?;
    cfg.kv_cache = input.cfg.kv_cache;
    ensure!(
        (1..=2).contains(&ranks) && input.layers == input.cfg.layers && *input.cfg == cfg,
        "invalid GLM Flash FITQ target geometry"
    );
    ensure!(
        process.target_arenas.is_empty()
            && process.alternate_target_arenas.is_empty()
            && process.alternate_resident.is_none()
            && process.shared_arenas.is_empty()
            && process.native_load.is_none()
            && process.mount_load.is_none()
            && !process.push_required,
        "conflicting GLM Flash target owners"
    );
    ensure!(
        !input.representation.kda_fp8
            && !input.representation.output_shard
            && input.representation.head
                == cuteafd_loader_placement::family_options::GlmfHeadFormat::Auto
            && !input.blas_head.bf16(),
        "GLM Flash FITQ dense admission requires the native core and vocabulary head"
    );
    // Apply the same two-GPU contract as the launch planner before building
    // either whole-MLA profile. TP1 uses Heads with whole tensors.
    resolve_attention(Some(input.attention.mode), ranks, Some(input.attention))?;
    let primary = Profile::new(view, &input)?;
    input.resident = primary.resident();
    process.target_arenas = primary.layouts();
    let mut profiles = vec![primary];
    if input.attention.mode == AttentionPlacement::Layers
        && input.cfg.attention.contains(&GlmNextAttention::Mla)
    {
        let mut alternate = input.clone();
        alternate.attention.first_owner ^= 1;
        let profile = Profile::new(view, &alternate)?;
        process.alternate_resident = Some(profile.resident());
        process.alternate_target_arenas = profile.layouts();
        profiles.push(profile);
    }
    let admitted = prepare_targets(&input, sms, rtx_experts, process, Some(&profiles))?.admit()?;
    let placement = &admitted.placement;
    let home = usize::from(embedding_home(placement));
    let profile = profiles
        .into_iter()
        .find(|profile| {
            profile
                .modes
                .iter()
                .copied()
                .eq(placement.layers.iter().map(|layer| layer.mode))
        })
        .context("unsolved GLM Flash FITQ layer ownership")?;
    let plans = profile
        .homes
        .into_iter()
        .nth(home)
        .context("invalid solved embedding rank")?;
    ensure!(
        admitted.solved.decisions.embedding == Some(p::EmbeddingHome::Device(home as u8)),
        "GLM Flash FITQ embedding alias disagrees with solver"
    );
    Ok((admitted, plans))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        placement::families::glm5_flash::tests::inputs,
        plan::families::glm5_flash::fitq2::generate_with_geometry,
    };
    use cuteafd_loader_plan::plan::PlanInput;

    #[test]
    fn glmf_fitq2_tp1_layers_requires_two_coordinators() -> Result<()> {
        let dir = tempfile::tempdir()?;
        generate_with_geometry(dir.path(), 512, 256)?;
        let source = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let view = source.checkpoint().view.as_ref().unwrap();
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        let mut input = inputs(&cfg, 1, inventory::PRO_TOTAL_BYTES);
        input.attention.mode = AttentionPlacement::Layers;
        let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
        let err = admit_dense(view, input, 188, true, process)
            .err()
            .context("accepted TP1 Layers")?;
        assert!(matches!(
            err.downcast_ref::<PlacementError>(),
            Some(PlacementError::AttentionPlacement {
                mode: AttentionPlacement::Layers,
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn glmf_fitq2_dense_admission() -> Result<()> {
        let dir = tempfile::tempdir()?;
        generate_with_geometry(dir.path(), 512, 8192)?;
        let source = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let view = source.checkpoint().view.as_ref().unwrap();
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        for (ranks, mode, expected) in [
            (1, AttentionPlacement::Heads, 0),
            (2, AttentionPlacement::Heads, 1),
            (2, AttentionPlacement::Layers, 0),
            (2, AttentionPlacement::Layers, 1),
        ] {
            let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
            input.attention.mode = mode;
            if ranks == 2 {
                let Baseline::Planned { loaded_bytes, .. } = &mut input.gpus[1 - expected].1 else {
                    unreachable!()
                };
                *loaded_bytes += 8 << 30;
            }
            input.spark_ranks = 0;
            input.prefill_lanes = 1;
            input.drafter_bytes = 0;
            input.drafter_weights = ResidentWeights(0);
            let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
            let (admitted, plans) = admit_dense(view, input, 188, true, process)?;
            let home = usize::from(embedding_home(&admitted.placement));
            assert_eq!(home, expected);
            let facts = &admitted.solved.facts;
            let aliases = facts
                .allocations
                .iter()
                .filter(|a| a.category == Category::Embedding)
                .collect::<Vec<_>>();
            assert_eq!(aliases.len(), 1);
            assert_eq!(
                aliases[0].view.as_ref().unwrap().backing,
                plans[home].layout().id()
            );
            assert!(
                admitted
                    .placement
                    .items
                    .iter()
                    .flatten()
                    .all(|item| item.category != Category::Embedding || item.bytes == 0)
            );
            let staging = facts
                .allocations
                .iter()
                .filter(|a| a.group == "FITQ dense reader")
                .collect::<Vec<_>>();
            let peak = plans
                .iter()
                .map(DenseRank::peak_transient_bytes)
                .max()
                .unwrap();
            let pinned = plans
                .iter()
                .flat_map(|plan| plan.absorptions())
                .map(|a| a.pinned as u64)
                .max()
                .unwrap();
            assert!(pinned > 0 && pinned < peak);
            assert_eq!(staging.len(), 2);
            assert_eq!(staging.iter().map(|a| a.bytes).sum::<u64>(), peak);
            let load = p::Lifetime {
                first: p::Phase::Load,
                last: p::Phase::Load,
            };
            assert!(staging.iter().all(|a| a.lifetime == load));
            let reader = staging
                .iter()
                .find(|a| a.location == p::Location::PINNED)
                .unwrap();
            assert_eq!(reader.bytes, pinned);
            let mappings = facts
                .driver_page_tables
                .iter()
                .filter(|m| m.backing == reader.id)
                .collect::<Vec<_>>();
            assert_eq!(mappings.len(), ranks);
            for rank in 0..ranks {
                assert!(
                    mappings
                        .iter()
                        .any(|m| m.location == p::Location::coordinator(rank as u8)
                            && m.mapped_bytes == pinned
                            && m.lifetime == load)
                );
            }
            assert!(
                !facts.allocations.iter().any(|a| a.group == "target weights"
                    || a.group
                        == cuteafd_loader_placement::shared::dense_read::DEVICE_STAGING_OWNER)
            );
            for (rank, plan) in plans.iter().enumerate() {
                let layout = plan.layout();
                let roots = facts
                    .allocations
                    .iter()
                    .filter(|a| a.id == layout.id())
                    .collect::<Vec<_>>();
                assert_eq!(roots.len(), 1);
                assert_eq!(roots[0].bytes, layout.bytes() as u64);
                assert_eq!(roots[0].location, p::Location::coordinator(rank as u8));
                assert_eq!(layout.view(EMBEDDING).is_some(), rank == home);
                let owns_mla = match admitted.placement.layers[1].mode {
                    LayerMode::Whole { gpu, .. } => usize::from(gpu) == rank,
                    _ => true,
                };
                assert_eq!(plan.absorptions().len(), usize::from(owns_mla));
            }
        }
        Ok(())
    }
}
