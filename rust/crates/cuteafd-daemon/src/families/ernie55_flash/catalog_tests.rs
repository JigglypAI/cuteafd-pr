//! Inspect the compiled coordinator table and its installed checkpoint plans
//! on the host, without loading CUDA modules or allocating device memory.
use std::{collections::BTreeSet, path::PathBuf};

use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{
    NativeLibrary,
    dense_trellis::{self, TrellisDType},
    draft_projection::{self, ProjectionOutput},
    native_attention,
};
use cuteafd_loader::{
    families::ernie55_flash::{
        Ernie55FlashConfig,
        projections::{LinearStorage, TargetWeightPlan},
    },
    plan::checkpoint::{Checkpoint, CheckpointView, CoreView},
};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum WeightFormat {
    Bf16,
    BlockFp8,
    Mul1(usize),
}

#[test]
#[ignore = "reads the installed ERNIE checkpoint and a linked, source-locked SM120 coordinator package"]
fn linked_catalog_admits_every_installed_target_view_and_rank() -> Result<()> {
    let rows = 4096;
    let context = 1048576;
    let snapshot = PathBuf::from(std::env::var("CUTEAFD_SNAPSHOT")?);
    let path = PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?);
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    super::programs::validate_coordinator_source(&manifest)?;
    for (field, value) in [
        ("sparkinfer_revision", serde_json::json!("invalid-revision")),
        ("capability", serde_json::json!([12, 1])),
    ] {
        let mut wrong = manifest.clone();
        wrong[field] = value;
        assert!(super::programs::validate_coordinator_source(&wrong).is_err(), "accepted changed {field}");
    }
    // SAFETY: this opt-in test receives the trusted native build. Static table
    // count/info and symbol lookup do not invoke CUDA device initialization.
    let library = unsafe {
        NativeLibrary::load_for_experts(
            std::env::var("CUTEAFD_NATIVE_LIB")?,
            cuteafd_core::ExpertGeometry::ERNIE55_FLASH,
        )?
    };
    library.ernie_target_ops()?;
    let programs = library.programs()?.with_manifest_for_sms(&path, 188)?;
    for c in super::programs::TARGET_CONTRACTS {
        c.validate(
            programs.spec(c.name)?,
            if c.name == "ernie55f_phase_target" {
                context
            } else {
                rows
            },
        )?;
    }
    super::mla::check_all_programs(&programs, rows, context)?;
    for heads in [32, 64] {
        let spec = programs.spec(&format!("ernie55_hca_query_h{heads}"))?;
        ensure!(
            spec.pointers == ["raw", "positions", "phase", "query"]
                && spec.scalar_kinds == b"i"
                && spec.capacity_rows as usize >= rows
                && spec.scratch.is_empty()
                && spec.geometry["heads"] == heads
                && spec.geometry["dim"] == 512
                && spec.geometry["rope"] == 64
                && spec.geometry["eps"] == 1e-6,
            "ERNIE HCA query h{heads} ABI differs"
        );
    }
    for view in [
        CoreView::Original,
        CoreView::K8Compact,
        CoreView::K6Compact,
        CoreView::Fp8Compact,
    ] {
        let checkpoint = Checkpoint::open_view(&CheckpointView::select(&snapshot, view)?)?;
        let cfg = Ernie55FlashConfig::from_hf(&checkpoint.config)?;
        for (ranks, rank) in [(1, 0), (2, 0), (2, 1)] {
            let plan = TargetWeightPlan::read(&cfg, &checkpoint, rank, ranks)?;
            let mut shapes = BTreeSet::new();
            for linear in plan.linears.values() {
                let [n, k] = linear.shape;
                let format = match &linear.storage {
                    LinearStorage::Bf16(_) => WeightFormat::Bf16,
                    LinearStorage::Fp8 { .. } => WeightFormat::BlockFp8,
                    LinearStorage::Trellis(w) => {
                        ensure!(
                            matches!(
                                w.codebook,
                                cuteafd_loader::formats::exl3_storage::Exl3Codebook::Mul1
                            ),
                            "ERNIE target core codebook"
                        );
                        WeightFormat::Mul1(w.bits)
                    }
                };
                shapes.insert((format, k, n, linear.partial));
            }
            let mut names = BTreeSet::new();
            for &(format, k, n, partial) in &shapes {
                let output = if partial {
                    ProjectionOutput::F32
                } else {
                    ProjectionOutput::Bf16
                };
                match format {
                    WeightFormat::Bf16 => {
                        names.insert(draft_projection::validate_package_geometry_with_output(
                            &manifest, k, n, rows, output,
                        )?);
                    }
                    WeightFormat::BlockFp8 => {
                        for live_rows in [64, rows] {
                            let (name, scratch) = native_attention::validate_package_geometry(
                                &manifest, k, n, live_rows, output,
                            )?;
                            ensure!(
                                scratch == 256,
                                "ERNIE native FP8 projection scratch differs"
                            );
                            names.insert(name);
                        }
                    }
                    WeightFormat::Mul1(bits) => {
                        names.extend(dense_trellis::validate_package_geometry_bits(
                            &manifest,
                            k,
                            n,
                            if partial { 2 } else { 1 },
                            bits,
                            "mul1",
                            rows,
                            TrellisDType::Bf16,
                        )?);
                    }
                }
            }
            for name in &names {
                programs
                    .spec(name)
                    .with_context(|| format!("{view} TP{ranks} rank {rank} {name}"))?;
            }
            eprintln!(
                "ERNIE linked {view} TP{ranks} rank {rank}: {} real layer linears, {} geometries, {} selected programs",
                plan.linears.len(),
                shapes.len(),
                names.len()
            );
        }
    }
    eprintln!(
        "ERNIE checked {} linked coordinator programs, 22 E2 target, 12 MLA/DSA, 2 HCA query, 12 selected view/rank plans",
        programs.names().count()
    );
    Ok(())
}
