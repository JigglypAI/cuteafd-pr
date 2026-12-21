//! Private TP1 device regression for Hy4 and Hy4 Flash. Run once per MC snapshot
//! with its matching family kit. Generated-row fidelity still gates serving.
use super::{
    StepPhase,
    golden::qualify_prefill,
    native::{
        HY4_FLASH_NATIVE_TAGS, HY4_NATIVE_TAGS, Hy4NativeCore, Hy4NativeScratch, Hy4NativeTags,
    },
};
use crate::shared::{
    experts::rtx::dense::Rect,
    memory::{
        Tag,
        device::{Allocation, Device, Stream},
        weight_arena::DeviceWeightArena,
    },
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::{DType, ExpertGeometry, memory_layout::ArenaTag};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_hy4::{families, placement, plan};
use cuteafd_loader_placement::{
    formats::{mul1_prefill::Precision, trellis_core::CoreWeightLayout},
    placement::AttentionPlacement,
    plan::checkpoint::{Checkpoint, CheckpointView, CoreView},
    serving_capacity::WeightArenaLayout,
};
use std::{collections::BTreeMap, env, path::Path};

const EMBED: &str = "model.embed_tokens.weight";
const STEMS: [&str; 2] = [
    "model.layers.0.self_attn.q_a_proj",
    "model.layers.0.mlp.gate_proj",
];
const MAX: usize = 2049;
const DECODE: usize = 64;

struct Case {
    checkpoint: Checkpoint,
    tags: Hy4NativeTags,
    geometry: ExpertGeometry,
    core: BTreeMap<String, CoreWeightLayout>,
    arena: WeightArenaLayout,
    input: Vec<u8>,
}

fn case(view: CoreView) -> Result<Case> {
    let snapshot = env::var("CUTEAFD_SNAPSHOT")?;
    let cp = Checkpoint::open_view(&CheckpointView::select(Path::new(&snapshot), view)?)?;
    let (tags, geometry, mut core) = match cp.model_type() {
        Some("hy_v4_vl") => {
            let model = plan::families::hy4::Model::open(&cp)?;
            let modes =
                placement::families::hy4::layer_modes(&model.cfg, 1, AttentionPlacement::Context);
            let rank = families::hy4::weight_layout::target_arenas(
                &cp,
                &model.cfg,
                &model.core,
                &modes,
                1,
            )?
            .pop()
            .context("Hy4 rank")?;
            (HY4_NATIVE_TAGS, ExpertGeometry::HY4, rank.core)
        }
        Some("hy_v4_flash") => {
            let model = plan::families::hy4_flash::Model::open(&cp)?;
            let modes = placement::families::hy4_flash::layer_modes(
                &model.cfg,
                1,
                AttentionPlacement::Context,
            );
            let rank = families::hy4_flash::weight_layout::target_arenas(
                &cp,
                &model.cfg,
                &model.core,
                &modes,
                1,
            )?
            .pop()
            .context("Hy4 Flash rank")?;
            (HY4_FLASH_NATIVE_TAGS, ExpertGeometry::HY4_FLASH, rank.core)
        }
        other => anyhow::bail!("expected Hy4 or Hy4 Flash, got {other:?}"),
    };
    core.retain(|stem, _| STEMS.contains(&stem.as_str()));
    ensure!(
        cp.header(EMBED).context(EMBED)?.dtype == DType::Bf16,
        "expected BF16 embeddings"
    );
    let rows = Rect::tensor(&cp, EMBED, Some(0..MAX), None)?;
    let mut input = vec![0; rows.bytes()];
    rows.read(&mut input)?;
    let mut members = vec![(EMBED.to_owned(), input.len())];
    for stem in STEMS {
        let w = core.get(stem).context(stem)?;
        ensure!(w.shape[1] * 2 * MAX == input.len(), "{stem}: input width");
        members.extend(w.arena_tensors(stem)?);
    }
    let arena = WeightArenaLayout::new(tags.target_arena, members)?;
    Ok(Case {
        checkpoint: cp,
        tags,
        geometry,
        core,
        arena,
        input,
    })
}

#[test]
#[ignore = "requires Hy4 or Hy4 Flash MC CUTEAFD_SNAPSHOT"]
fn checkpoint_inputs() -> Result<()> {
    for view in [CoreView::K6Compact, CoreView::K8Compact] {
        let case = case(view)?;
        for w in case.core.values() {
            ensure!(
                w.width() == if view == CoreView::K6Compact { 6 } else { 8 },
                "wrong compact width"
            );
        }
        for row in case.input.chunks_exact(case.input.len() / MAX) {
            ensure!(
                row.chunks_exact(2).any(|v| bf16(v) != 0.)
                    && row.chunks_exact(2).all(|v| bf16(v).is_finite()),
                "empty or nonfinite embedding"
            );
        }
    }
    Ok(())
}

fn bf16(b: &[u8]) -> f64 {
    f64::from(f32::from_bits(
        u32::from(u16::from_le_bytes([b[0], b[1]])) << 16,
    ))
}

#[test]
#[ignore = "requires SM120, CUTEAFD_NATIVE_LIB, CUTEAFD_DEPLOYMENT_TEST_PROGRAMS and Hy4 or Hy4 Flash MC CUTEAFD_SNAPSHOT"]
fn checkpoint_a8_matches_decode() -> Result<()> {
    let manifest = env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?;
    for view in [CoreView::K6Compact, CoreView::K8Compact] {
        let Case {
            checkpoint,
            tags,
            geometry,
            core,
            arena,
            input,
        } = case(view)?;
        // SAFETY: operator-supplied linked test build for the selected family.
        let library =
            unsafe { NativeLibrary::load_for_experts(env::var("CUTEAFD_NATIVE_LIB")?, geometry)? };
        library.cuda_set_device(0)?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let linked = library.programs()?.with_manifest_value_for_sms(
            serde_json::from_slice(&std::fs::read(&manifest)?)?,
            library.sm_count()?,
        )?;
        let plan = qualify_prefill(
            &library,
            &[0],
            &linked,
            Path::new(&manifest),
            Precision::A8,
            MAX,
            DECODE,
            MAX,
            std::iter::once((&core, false)),
        )?;
        let chain = plan.chain_rows(1, MAX, DECODE)?;
        let arena = DeviceWeightArena::new(device, arena, ArenaTag::weights(tags.target_arena))?;
        let embeddings = arena.view(EMBED, input.len())?;
        library.copy_h2d(embeddings.buffer, &input)?;
        let fp8_role = if tags.family == HY4_NATIVE_TAGS.family {
            families::hy4::weight_layout::fp8_role
        } else {
            families::hy4_flash::weight_layout::fp8_role
        };
        let rank = Hy4NativeCore::load_with(
            device,
            &linked,
            &checkpoint,
            &core,
            &BTreeMap::new(),
            fp8_role,
            tags,
            chain,
            DECODE,
            &arena,
        )?;
        let mut scratch = Hy4NativeScratch::allocate_with(
            device,
            tags,
            rank.scratch_layout(chain)?.as_ref(),
            None,
        )?;
        scratch.bind_prefill(device, &linked, &rank, &plan)?;
        for stem in STEMS {
            let linear = rank.get(stem).context(stem)?;
            let [n, k] = linear.shape();
            let stride = n * 2;
            let output =
                Allocation::new(device, (MAX + 1) * stride, Tag::workspace("test/hy4-mul1"))?;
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
                    let src = crate::shared::prefix::view(
                        embeddings.buffer,
                        start * k * 2,
                        count * k * 2,
                    )?;
                    let dst =
                        crate::shared::prefix::view(output.buffer, start * stride, count * stride)?;
                    scratch.launch_target(linear, count, phase, src, dst, stream.raw)?;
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
