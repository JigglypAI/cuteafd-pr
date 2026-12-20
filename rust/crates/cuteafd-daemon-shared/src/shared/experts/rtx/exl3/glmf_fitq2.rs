//! Native GLM Flash FITQ 2.0 coordinator rank. The caller supplies the admitted
//! rank and explicit routed policy. Public launch selection is unchanged.
use super::{Exl3Tp2, Exl3Tp2Weights, RtxSelectionPolicy, RtxShard, validate_layers};
use crate::shared::{
    experts::exl3::{
        execution::{Exl3Execution, Exl3Prefill, Exl3ReductionPlan, Exl3RowPolicy, Exl3WorkspaceAlign},
        glmf_fitq2 as staging,
    },
    memory::device::Device,
};
use anyhow::{Result, ensure};
use cuteafd_core::{ExpertGeometry, expert_geometry};
use cuteafd_loader_io::Exl3Codebook;
use cuteafd_loader_placement::{
    placement::rtx_onboard::routed_capacity_manifest,
    plan::{checkpoint::CheckpointView, fitq_prefill::Policy},
};
use std::{path::Path, rc::Rc};

fn workspace(package: &Path, tp: usize, rows: usize, policy: Policy) -> Result<usize> {
    let geometry = ExpertGeometry::GLM5_FLASH;
    let row_policy = Exl3RowPolicy::for_geometry(geometry);
    let prefill = Exl3Prefill::from(policy);
    let mut paths = Vec::new();
    for capacity in row_policy.capacities(rows)? {
        let meta = routed_capacity_manifest(package, Exl3Codebook::FitqF32, capacity, policy)?;
        Exl3Execution::validate_glmf_fitq2(meta, capacity, tp)?;
        paths.push(prefill.directory(package, capacity));
    }
    Exl3ReductionPlan::new(&paths)?;
    Exl3Tp2::workspace_bytes_for_selection_aligned(
        package,
        geometry.hidden as usize,
        rows,
        row_policy,
        RtxSelectionPolicy::CanonicalDecode,
        Exl3Tp2::input_format_for(geometry),
        prefill,
        Exl3WorkspaceAlign::for_rtx_geometry(geometry),
    )
}

impl<'a> Exl3Tp2Weights<'a> {
    /// Load a selected rank directly from the manifest. The returned owner uses
    /// the ordinary canonical decode lane and certifies the FC2 bound and SUH
    /// uniformity from the staged buffers on the first A8 execution bind.
    pub fn load_glmf_fitq2(
        device: Device<'a>,
        view: &CheckpointView,
        package: &Path,
        shard: RtxShard,
        layers: Vec<usize>,
        max_rows: usize,
        budget: usize,
        policy: Policy,
    ) -> Result<Self> {
        let geometry = ExpertGeometry::GLM5_FLASH;
        ensure!(
            geometry == expert_geometry(),
            "native GLM Flash expert geometry required"
        );
        let (world, rank) = match shard {
            RtxShard::Whole => (1, 0),
            RtxShard::Tp2 { rank } => (2, rank),
        };
        validate_layers(&layers, rank)?;
        let row_policy = Exl3RowPolicy::for_geometry(geometry);
        let prefill = Exl3Prefill::from(policy);
        let workspace_bytes = workspace(package, world, max_rows, policy)?;
        let plans = layers
            .iter()
            .map(|&layer| staging::plan(view, layer, world, rank as usize, policy.routed()))
            .collect::<Result<Vec<_>>>()?;
        // All layers have the same geometry, tier order and descriptor extent.
        // Execution rechecks each mounted layer, including empty-tier guards.
        for capacity in row_policy.capacities(max_rows)? {
            Exl3Execution::validate_planned_residency(&prefill.directory(package, capacity), &plans[0].1, geometry)?;
        }
        let weights = device.own(|| Ok(Rc::new(staging::mount(device, view, plans, workspace_bytes, budget)?)))?;
        Ok(Self {
            device,
            rank,
            shard,
            layers,
            geometry,
            row_policy,
            selection: RtxSelectionPolicy::CanonicalDecode,
            package: package.to_owned(),
            prefill,
            max_rows,
            workspace_bytes,
            weights: Rc::new(weights),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a real native GLM Flash C6 Q2/Q3 coordinator package"]
    fn glmf_fitq2_sm120_package() -> Result<()> {
        let root = std::path::PathBuf::from(std::env::var("CUTEAFD_TEST_GLMF_FITQ2_PACKAGE")?);
        for tp in [1, 2] {
            let rank = root.join(format!("rtx-tp{tp}"));
            assert_eq!(
                workspace(&rank, tp, 128, Policy::Exact)?,
                workspace(&rank, tp, 128, Policy::Int8)?
            );
            for policy in [Policy::Exact, Policy::Int8] {
                assert!(workspace(&rank, tp, 1024, policy)? > 0);
                assert!(workspace(&rank, 3 - tp, 1024, policy).is_err());
                // A pre-C6 manifest can otherwise have identical tier IDs and scale width.
                let mut unmarked = routed_capacity_manifest(&rank, Exl3Codebook::FitqF32, 1024, policy)?;
                unmarked.as_object_mut().unwrap().remove("fitq2_routed_layout");
                assert!(
                    Exl3Execution::validate_glmf_fitq2(unmarked, 1024, tp)
                        .unwrap_err()
                        .to_string()
                        .contains("Option-C")
                );
            }
        }
        Ok(())
    }
}
