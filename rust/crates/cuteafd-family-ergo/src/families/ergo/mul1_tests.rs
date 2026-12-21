//! Private TP1 component check. Generated-row fidelity still gates serving.
use super::{
    super::core::{ProjectionId, RankCore},
    *,
};
use crate::shared::memory::{Tag, device::Stream};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_ergo::families::ergo::{
    cache::ErgoKvFormats,
    core::CoreInventory,
    weight_layout::{RankProjections, TargetPrefill, projections_for_target},
};
use cuteafd_loader_placement::{
    formats::mul1_prefill::Precision,
    placement::inventory::ProgramsManifest,
    plan::checkpoint::{CheckpointView, CoreView},
    serving_capacity::WeightArenaLayout,
};
use cuteafd_transport::ExpertV2SourceKind::{self as Phase, Decode, Prefill};
use std::{env, path::Path};

const MAX: usize = 2049;
const DECODE: usize = 64;
const EMBED: &str = "tok_embeddings.weight";
const BODY: [(&str, ProjectionId); 2] = [
    ("attn.wqkv", ProjectionId::Qkv),
    ("ffn.up", ProjectionId::DenseUp),
];

struct Case {
    checkpoint: Checkpoint,
    cfg: ErgoConfig,
    global: GlobalLayout,
    layer: LayerLayout,
    arena: WeightArenaLayout,
    plan: RankProjections,
}

fn case(view: CoreView, package: &serde_json::Value, sms: usize) -> Result<Case> {
    let snapshot = env::var("CUTEAFD_SNAPSHOT")?;
    let checkpoint = Checkpoint::open_view(&CheckpointView::select(Path::new(&snapshot), view)?)?;
    let cfg = ErgoConfig::from_hf(&checkpoint.config)?;
    let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
    let global = GlobalLayout::new(&cfg, &core)?;
    let layer = LayerLayout::ranks(&cfg, 0, 1, &core)?.remove(0);
    let manifest = ProgramsManifest::from_manifest(package)?;
    let plan = projections_for_target(
        &cfg,
        &core,
        1,
        MAX,
        DECODE,
        Some(&manifest),
        Some(TargetPrefill {
            sms,
            precision: Precision::A8,
            package,
        }),
    )?
    .remove(0);
    ensure!(
        plan.prefill().is_some() && plan.chain_rows() == DECODE,
        "missing TP1 A8 owner"
    );
    exact_rect(
        &checkpoint,
        EMBED,
        DType::F32,
        &[cfg.vocab_size, cfg.hidden],
    )?;
    let table = Rect::tensor(&checkpoint, EMBED, Some(0..MAX), None)?;
    let mut members = vec![
        (EMBED.to_owned(), table.bytes()),
        ("global.final_norm".to_owned(), global.final_norm),
    ];
    for (stem, _) in BODY {
        let w = layer.core.get(stem).context(stem)?;
        let bits = if view == CoreView::K6Compact { 6 } else { 8 };
        ensure!(
            w.shape[1] == cfg.hidden && w.bits == bits,
            "{stem}: unexpected K or bitrate"
        );
        members.extend(w.arena_tensors(&w.stem)?);
    }
    let arena = WeightArenaLayout::new("test/ergo-mul1", members)?;
    Ok(Case {
        checkpoint,
        cfg,
        global,
        layer,
        arena,
        plan,
    })
}

fn manifest() -> Result<serde_json::Value> {
    Ok(serde_json::from_slice(&std::fs::read(env::var(
        "CUTEAFD_DEPLOYMENT_TEST_PROGRAMS",
    )?)?)?)
}

#[test]
#[ignore = "requires Ergo MC CUTEAFD_SNAPSHOT and SM120 Ergo CUTEAFD_DEPLOYMENT_TEST_PROGRAMS"]
fn checkpoint_a8_plan() -> Result<()> {
    let package = manifest()?;
    for view in [CoreView::K6Compact, CoreView::K8Compact] {
        for sms in [170, 188] {
            case(view, &package, sms)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires SM120, CUTEAFD_NATIVE_LIB, CUTEAFD_DEPLOYMENT_TEST_PROGRAMS and Ergo MC CUTEAFD_SNAPSHOT"]
fn checkpoint_a8_matches_decode() -> Result<()> {
    let package = manifest()?;
    // SAFETY: operator-supplied linked Ergo test build.
    let library = unsafe {
        NativeLibrary::load_for_experts(
            env::var("CUTEAFD_NATIVE_LIB")?,
            cuteafd_core::ExpertGeometry::ERGO,
        )?
    };
    library.cuda_set_device(0)?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let sms = library.sm_count()?;
    let linked = library
        .programs()?
        .with_manifest_value_for_sms(package.clone(), sms)?;
    let kv = ErgoKvFormats::DEFAULT;
    for view in [CoreView::K6Compact, CoreView::K8Compact] {
        let Case {
            checkpoint,
            cfg,
            global,
            layer,
            arena,
            plan,
        } = case(view, &package, sms)?;
        RankCore::preload(
            &linked, device, &cfg, &global, 0, 1, &plan, kv.full, kv.sliding,
        )?;
        let arena = DeviceWeightArena::new(device, arena, ArenaTag::weights("test/ergo-mul1"))?;
        let dense = DenseLoad::mount(&library);
        let input = Allocation::new(
            device,
            MAX * cfg.hidden * 2,
            Tag::workspace("test/ergo-input"),
        )?;
        let stream = Stream::new(device)?;
        let mount = Mount {
            cfg: &cfg,
            checkpoint: &checkpoint,
            device,
            rank: 0,
            ranks: 1,
            arena: &arena,
            dense: &dense,
            stream: stream.raw,
        };
        let embedding = mount.land(EMBED, Rect::tensor(&checkpoint, EMBED, Some(0..MAX), None)?)?;
        // SAFETY: the FP32 and BF16 buffers contain exactly MAX rows and survive the drain.
        unsafe {
            library.f32_bf16_narrow()?.launch(
                embedding.buffer.ptr,
                input.buffer.ptr,
                MAX * cfg.hidden,
                stream.raw,
            )?
        };
        let mut matrices = BTreeMap::new();
        for (stem, _) in BODY {
            matrices.insert(stem, mount.trellis(&layer.core[stem])?);
        }
        let weights = RankWeights {
            embedding: None,
            head: None,
            final_norm: mount.land(
                "global.final_norm",
                exact_rect(&checkpoint, "norm.weight", DType::F32, &[cfg.hidden])?,
            )?,
            layers: vec![Layer {
                operands: BTreeMap::new(),
                matrices,
            }],
        };
        stream.drain()?;
        let rank = RankCore::load(
            &linked, device, &cfg, &global, 0, 1, &plan, kv.full, kv.sliding, stream.raw,
        )?;
        for (stem, id) in BODY {
            let [n, k] = layer.core[stem].shape;
            let stride = n * 2;
            let output = Allocation::new(
                device,
                (MAX + 1) * stride,
                Tag::workspace("test/ergo-output"),
            )?;
            let mut guard = stream.cancellation_guard("Ergo MUL1 projection check");
            let short = crate::shared::prefix::view(output.buffer, 0, stride - 2)?;
            ensure!(
                rank.project(Prefill, &weights, 0, id, 1, input.buffer, short, stream.raw)
                    .is_err(),
                "{stem}: accepted a short output"
            );
            let run = |rows: usize, phase: Phase| -> Result<Vec<u8>> {
                let mut bytes = vec![0xff; (rows + 1) * stride];
                library.copy_h2d(output.buffer, &bytes)?;
                let chunk = if phase == Decode { DECODE } else { rows };
                for start in (0..rows).step_by(chunk) {
                    let count = chunk.min(rows - start);
                    let src =
                        crate::shared::prefix::view(input.buffer, start * k * 2, count * k * 2)?;
                    let dst =
                        crate::shared::prefix::view(output.buffer, start * stride, count * stride)?;
                    rank.project(phase, &weights, 0, id, count, src, dst, stream.raw)?;
                }
                stream.copy_d2h(&mut bytes, output.buffer)?;
                ensure!(
                    bytes[rows * stride..].iter().all(|&b| b == 0xff),
                    "{stem}: overrun at {rows}"
                );
                bytes.truncate(rows * stride);
                Ok(bytes)
            };
            let reference = run(MAX, Decode)?;
            for rows in [1, 127, 128, 129, 1024, 1025, MAX] {
                let actual = run(rows, Prefill)?;
                ensure!(
                    run(rows, Prefill)? == actual,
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
                run(MAX, Decode)? == reference,
                "{stem}: A8 changed subsequent decode"
            );
            guard.complete = true;
        }
    }
    Ok(())
}
