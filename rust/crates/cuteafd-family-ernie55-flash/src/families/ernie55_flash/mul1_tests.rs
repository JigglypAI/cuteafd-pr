//! Private TP1 device check. Generated-row fidelity still gates serving.
use super::{StepPhase, projections::RankProjections};
use crate::shared::memory::{
    Tag,
    device::{Allocation, Device, Stream},
};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_ernie55_flash::families::ernie55_flash::{
    Ernie55FlashConfig,
    programs::validate_coordinator_source,
    projections::{LinearStorage, TargetPrefill, WeightPlan},
};
use cuteafd_loader_placement::{
    formats::mul1_prefill::Precision,
    placement::AttentionPlacement,
    plan::checkpoint::{Checkpoint, CheckpointView, CoreView},
    serving_capacity::WeightArenaLayout,
};
use std::{env, path::Path};

const EMBED: &str = "model.embed_tokens.weight";
const STEMS: [&str; 2] = [
    "model.layers.0.self_attn.linear_q_down_proj",
    "model.layers.0.mlp.gate_proj",
];
const MAX: usize = 2049;
const DECODE: usize = 64;

// Keep the real rank-local layout and load only the two projections and their input rows.
fn case(view: CoreView) -> Result<(Checkpoint, WeightPlan)> {
    let snapshot = env::var("CUTEAFD_SNAPSHOT")?;
    let checkpoint = Checkpoint::open_view(&CheckpointView::select(Path::new(&snapshot), view)?)?;
    let cfg = Ernie55FlashConfig::from_hf(&checkpoint.config)?;
    let mut plan = WeightPlan::target(&cfg, &checkpoint, 0, 1, AttentionPlacement::Layers)?;
    plan.linears
        .retain(|stem, _| STEMS.contains(&stem.as_str()));
    plan.tensors.retain(|name, _| name == EMBED);
    plan.context_sinks.clear();
    plan.mhc_scales.clear();
    plan.absorbed.clear();
    let table = plan.tensors.get_mut(EMBED).context(EMBED)?;
    ensure!(table.rows.len() >= MAX, "short embedding table");
    table.rows.end = table.rows.start + MAX;
    let mut members = vec![(EMBED.to_owned(), table.bytes())];
    for stem in STEMS {
        let linear = plan.linears.get(stem).context(stem)?;
        ensure!(
            linear.shape[1] * 2 == table.cols.len(),
            "{stem}: input width"
        );
        let LinearStorage::Trellis(w) = &linear.storage else {
            anyhow::bail!("{stem}: expected MUL1")
        };
        members.extend(w.arena_tensors(stem)?);
    }
    plan.arena = WeightArenaLayout::new("test/ernie-mul1", members)?;
    Ok((checkpoint, plan))
}

fn programs(
    plan: &WeightPlan,
    manifest: &serde_json::Value,
    target: TargetPrefill,
) -> Result<std::collections::BTreeSet<String>> {
    let layout = plan.prefill_layout(target, MAX)?;
    let mut names = plan.selected_projection_programs(manifest, layout.chain_rows(DECODE))?;
    names.extend(layout.program_names(manifest)?);
    Ok(names)
}

fn manifest() -> Result<serde_json::Value> {
    let value = serde_json::from_slice(&std::fs::read(env::var(
        "CUTEAFD_DEPLOYMENT_TEST_PROGRAMS",
    )?)?)?;
    validate_coordinator_source(&value)?;
    Ok(value)
}

#[test]
#[ignore = "requires ERNIE MC CUTEAFD_SNAPSHOT and SM120 CUTEAFD_DEPLOYMENT_TEST_PROGRAMS"]
fn checkpoint_a8_plan() -> Result<()> {
    let package = manifest()?;
    for view in [CoreView::K6Compact, CoreView::K8Compact] {
        let (_, plan) = case(view)?;
        for sms in [170, 188] {
            programs(
                &plan,
                &package,
                TargetPrefill {
                    sms,
                    precision: Precision::A8,
                },
            )?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires SM120, CUTEAFD_NATIVE_LIB, CUTEAFD_DEPLOYMENT_TEST_PROGRAMS and ERNIE MC CUTEAFD_SNAPSHOT"]
fn checkpoint_a8_matches_decode() -> Result<()> {
    let package = manifest()?;
    // SAFETY: operator-supplied linked ERNIE test build.
    let library = unsafe {
        NativeLibrary::load_for_experts(
            env::var("CUTEAFD_NATIVE_LIB")?,
            cuteafd_core::ExpertGeometry::ERNIE55_FLASH,
        )?
    };
    library.cuda_set_device(0)?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let target = TargetPrefill {
        sms: library.sm_count()?,
        precision: Precision::A8,
    };
    let linked = library
        .programs()?
        .with_manifest_value_for_sms(package.clone(), target.sms)?;
    for view in [CoreView::K6Compact, CoreView::K8Compact] {
        let (checkpoint, plan) = case(view)?;
        let names = programs(&plan, &package, target)?;
        ensure!(
            linked.load_matching(|name| names.contains(name))?.0 == names.len(),
            "missing ERNIE programs"
        );
        let rank = RankProjections::load(
            device,
            &linked,
            &checkpoint,
            &plan,
            MAX,
            DECODE,
            plan.arena.bytes(),
            Some(target),
        )?;
        let scratch = rank.scratch()?.context("missing projection scratch")?;
        let input = rank.tensor(EMBED)?;
        for stem in STEMS {
            let [n, k] = rank.layout(stem)?.shape;
            let stride = n * 2;
            let output = Allocation::new(
                device,
                (MAX + 1) * stride,
                Tag::workspace("test/ernie-mul1"),
            )?;
            let stream = Stream::new(device)?;
            let run = |rows: usize, phase: StepPhase| -> Result<Vec<u8>> {
                let mut bytes = vec![0xff; (rows + 1) * stride];
                library.copy_h2d(output.buffer, &bytes)?;
                let chunk = if phase == StepPhase::Decode {
                    DECODE
                } else {
                    rows
                };
                for start in (0..rows).step_by(chunk) {
                    let count = chunk.min(rows - start);
                    let src = crate::shared::prefix::view(input, start * k * 2, count * k * 2)?;
                    let dst =
                        crate::shared::prefix::view(output.buffer, start * stride, count * stride)?;
                    // SAFETY: disjoint device views and one serialized lane, with stream dropped first.
                    unsafe { rank.project(stem, count, phase, src, dst, Some(&scratch), &stream)? };
                }
                stream.copy_d2h(&mut bytes, output.buffer)?;
                ensure!(
                    bytes[rows * stride..].iter().all(|&b| b == 0xff),
                    "{stem}: overrun at {rows}"
                );
                bytes.truncate(rows * stride);
                Ok(bytes)
            };
            let reference = run(MAX, StepPhase::Decode)?;
            for rows in [1, 127, 128, 129, 1024, 1025, MAX] {
                let actual = run(rows, StepPhase::Prefill)?;
                ensure!(
                    run(rows, StepPhase::Prefill)? == actual,
                    "{stem}: A8 changed on repeat at {rows}"
                );
                let bf16 = |b: &[u8]| {
                    f64::from(f32::from_bits(
                        u32::from(u16::from_le_bytes([b[0], b[1]])) << 16,
                    ))
                };
                for (row, (a, b)) in actual
                    .chunks_exact(stride)
                    .zip(reference.chunks_exact(stride))
                    .enumerate()
                {
                    let (mut err, mut norm) = (0., 0.);
                    for (x, y) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
                        err += (bf16(x) - bf16(y)).powi(2);
                        norm += bf16(y).powi(2);
                    }
                    let relative = (err / norm).sqrt();
                    ensure!(
                        relative < 0.02,
                        "{view:?} {stem}: A8 row {row}/{rows} relative L2 {relative}"
                    );
                }
            }
            ensure!(
                run(MAX, StepPhase::Decode)? == reference,
                "{stem}: A8 changed subsequent decode"
            );
        }
    }
    Ok(())
}
