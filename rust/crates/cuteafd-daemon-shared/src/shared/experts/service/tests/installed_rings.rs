//! Compare the selected checkpoint's planner owners with the service admission
//! and the transport allocator. Run each family alone (global expert geometry).
use super::*;
use cuteafd_loader::plan::testing::BudgetedPlanInput;
use cuteafd_core::{memory_layout::DeviceKind, ExpertGeometry, SparkEndpoint, SparkIngress};
use cuteafd_loader_plan::plan::{layout::LayoutOptions, spec::DraftOwnership,
    ExpertPlacement, MediaMode, PlanOptions};
use cuteafd_loader_placement::placement::{SparkAssignment, SparkWorkingSet};
use cuteafd_loader_plan::plan::{layout::planned_spark_executions_for_world, spark_executions::SparkBackend};
use cuteafd_transport::worker_selection::ModelAdmission;

#[test]
#[ignore = "requires installed GLM Flash FP8 or Qwen FlashNext NVFP4 and the matched deployment manifest"]
fn installed_small_worker_rings() -> Result<()> { compare_small_worker_rings(true) }

#[test]
#[ignore = "requires installed GLM Flash FP8 or Qwen FlashNext NVFP4"]
fn installed_endpoint_rings() -> Result<()> { compare_small_worker_rings(false) }

fn compare_small_worker_rings(full: bool) -> Result<()> {
    let (family, geometry, bf16, snapshot, world) = match std::env::var("CUTEAFD_TEST_RING_FAMILY")?.as_str() {
        "glm5_flash" => ("glm5_flash", ExpertGeometry::GLM5_FLASH, false,
            "models--zai-org--GLM-5.3-Flash/snapshots/eb9eb208eb0d988989d07a6a12d0fdeb5f52574a", 4),
        "qwen4" => ("qwen4", ExpertGeometry::QWEN4, true,
            "models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/2061e0b0c5d92bdf7c8fbd4241bbc2af239d7e2d", 1),
        other => anyhow::bail!("unknown installed ring case {other}"),
    };
    let hub = PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?).join("hub");
    let input = BudgetedPlanInput::open(&hub.join(snapshot))?;
    assert_eq!(input.expert_catalog()?.routed_experts().geometry()?, geometry);
    assert_eq!(input.checkpoint().spark_input_is_bf16(), bf16);
    cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("run alone"))?;
    let shape = input.expert_catalog()?.routed_experts();
    let working = SparkWorkingSet { spark_ranks: world, prefill_lanes: 1,
        spark_layers: (shape.first_layer..shape.layers).collect(), ..Default::default() };
    let backend = SparkBackend::for_catalog(input.expert_catalog()?)?;
    let rings = crate::shared::placement::spark_rings(64 << 20)?;
    for (unit, decode, capacity) in [(64, 64, 64), (64, 96, 128), (64, 128, 128), (128, 64, 128), (256, 128, 256)] {
        let options = LayoutOptions {
            decode_rows: decode, spark_capacity_rows: unit, prefill_unit_rows: Some(unit),
            prefill_rows: unit, prefill_waves: 1, prefill_lanes: 1, decode_lanes: 1,
            ..Default::default()
        };
        let devices = if full {
            let report = input.plan(&PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(world), decode_rows: Some(decode),
                vision: MediaMode::Off, audio: MediaMode::Off, draft_ownership: Some(DraftOwnership::None),
                layout: Some(LayoutOptions {
                    workspace_manifest: Some(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?.into()),
                    glmf_drafter_disabled: true,
                    onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
                    rtx_bytes: vec![96 << 30], spark_rank_bytes: vec![110 << 30; world],
                    pool_tokens: Some(262_144), context_tokens: 262_144,
                    // FlashNext admits four verify rows per concurrent request.
                    concurrency: if family == "qwen4" { 32 } else { 16 },
                    host_cache_bytes: Some(0), ..options.clone()
                }), ..Default::default()
            })?;
            ensure!(report.wip_launchable(), "{family} {unit}/{decode}: {:?}", report.hints);
            assert_eq!((report.prefill_unit_rows, report.decode_rows), (Some(unit), decode));
            let layout = report.memory_layout.context("missing installed layout")?;
            let devices = layout.devices.into_iter().filter(|d| d.kind == DeviceKind::Spark).collect::<Vec<_>>();
            assert_eq!(devices.len(), world);
            devices
        } else { vec![] };
        let ingress = if bf16 { SparkIngress::Bf16 } else { SparkIngress::Fp8K32 };
        let endpoint = SparkEndpoint { capacity, ingress, ring_depth: None, partial_reply_bytes: None };
        let execution = planned_spark_executions_for_world(family, backend, Some(decode), &options, world, bf16)?;
        let model = ModelAdmission::for_clients(geometry, endpoint, rings, 1, execution)?;
        let (request, reply) = cuteafd_transport::protocol_v2::compact_expert_wire_bytes(geometry, capacity, bf16)?;
        let span = cuteafd_transport::verbs_host_persistent_ring_bytes(rings.max_frame_bytes,
            request, reply, rings.slot_bytes, rings.alignment, rings.depth)?;
        for rank in 0..world {
            let io = working.rank_endpoints_io(rank, geometry, &[endpoint], rings)?;
            let mut worker = config(world, rank);
            worker.model_admission = Some(model.clone());
            worker.capacity = capacity;
            worker.rdma_endpoints = 1;
            worker.bf16_ingress = bf16;
            let budget = worker_ring_budget(&worker, geometry)?;
            assert_eq!(budget.limit(), span);
            assert!(budget.reserve(span + 1).is_err());
            let lease = budget.reserve(span)?;
            assert!(budget.reserve(1).is_err());
            drop(lease);
            assert_eq!((budget.used(), budget.peak()), (0, span));
            let (exchange, indices) = worker_host_exchange(&worker)?;
            let host = (exchange.ids.capacity() + exchange.routing.capacity()) * 4 + exchange.partials.capacity();
            let prefix = endpoint.response_prefix_bytes().unwrap();
            assert_eq!((io.mapped_rings, io.row_indices, io.host_exchange, io.endpoint_staging),
                (span as u64, (indices.capacity() * 4) as u64, host as u64, prefix as u64));
            if full {
                let device = devices.iter().find(|d| d.index as usize == rank).context("missing Spark rank")?;
                for (name, bytes) in [("rdma rings", span), ("expert row indices", indices.capacity() * 4),
                    ("host expert exchange", host), ("endpoint response prefixes", prefix)] {
                    let owners = device.items.iter().filter(|i| i.group == name).map(|i| i.bytes).collect::<Vec<_>>();
                    assert_eq!(owners, [bytes as u64], "{family} {unit}/{decode} {name}");
                }
                assert!(device.items.iter().all(|i| i.group != "expert intake"));
            }
            println!("{family} {ingress:?} rank={rank} unit={unit} decode={decode} capacity={capacity} request={request} reply={reply} span={span}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires installed Kimi K3.1 MC and native SM121 PMUL worker PROGRAMS.json"]
fn installed_pmul_worker_rings() -> Result<()> {
    use cuteafd_ffi::pmul1x::Role;
    use cuteafd_loader_kimi_k3::families::kimi_k3::{pmul, spark};
    use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
    let snapshot = PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?)
        .join("hub/models--wrldsuksgo2mars--Kimi-K3.1-Pro-MC-EXLR8-K1P5-PMUL1X-F16/snapshots/958dfca181066f3e63873bba2b96c2e8b70cb2c2");
    let view = CheckpointView::select(&snapshot, CoreView::K8Compact)?;
    let catalog = cuteafd_loader::read_expert_catalog_view(&view)?;
    let source = catalog.pmul1x().context("missing PMUL source")?;
    let manifest = PathBuf::from(std::env::var("CUTEAFD_TEST_PMUL_WORKER")?);
    let programs = pmul::programs(&manifest, Role::Spark)?;
    assert!(pmul::programs(&manifest, Role::Rtx).is_err());
    let geometry = catalog.routed_experts().geometry()?;
    assert_eq!(geometry, ExpertGeometry::KIMI_K3);
    cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("run alone"))?;
    let layers = (catalog.routed_experts().first_layer..catalog.routed_experts().layers).collect::<Vec<_>>();
    let rings = crate::shared::placement::spark_rings(64 << 20)?;
    println!("PMUL worker seal={}", programs.seal());
    for world in [5, 6] {
        let working = SparkWorkingSet { spark_ranks: world, prefill_lanes: 1,
            spark_layers: layers.clone(), ..Default::default() };
        for rank in 0..world {
            let selected = pmul::spark_rank_source(source, &programs, &layers, world, rank, pmul::uses_push(&snapshot)?)?;
            for (unit, waves) in [(64, 1), (128, 1), (2752, 3)] {
                let executions = spark::pmul_executions(waves, unit, 128)?;
                let capacity = unit as u32;
                let endpoint = SparkEndpoint { capacity, ingress: SparkIngress::Fp8K32,
                    ring_depth: None, partial_reply_bytes: None };
                let assignment = SparkAssignment::from_pmul1x(source, &working, world, rank, &[endpoint], rings, &programs)?;
                let options = LayoutOptions { decode_lanes: 1, prefill_waves: waves,
                    prefill_unit_rows: Some(unit), ..Default::default() };
                assert_eq!(executions, planned_spark_executions_for_world("kimi_k3",
                    SparkBackend::for_catalog(&catalog)?, Some(128), &options, world, false)?);
                let model = ModelAdmission::for_clients(geometry, endpoint, rings, 1, executions)?;
                model.validate_pmul1x()?;
                let mut wrong = model.clone();
                wrong.endpoints[0].ingress = SparkIngress::Bf16;
                assert!(wrong.validate_pmul1x().is_err());
                let bytes = model.executions.workspace_bytes(|extent|
                    spark::pmul_owner_bytes(extent, selected.unit_limit))?.context("workspace overflow")?;
                let mut worker = config(world, rank);
                worker.capacity = capacity;
                worker.rdma_endpoints = 1;
                worker.model_admission = Some(model);
                let (request, reply) = cuteafd_transport::protocol_v2::compact_expert_wire_bytes(geometry, capacity, false)?;
                let span = cuteafd_transport::verbs_host_persistent_ring_bytes(rings.max_frame_bytes,
                    request, reply, rings.slot_bytes, rings.alignment, rings.depth)?;
                let budget = worker_ring_budget(&worker, geometry)?;
                assert_eq!(assignment.io.mapped_rings, span as u64);
                assert_eq!(budget.limit(), span);
                assert!(budget.reserve(span + 1).is_err());
                drop(budget.reserve(span)?);
                println!("PMUL world={world} rank={rank} unit={unit} waves={waves} request={request} reply={reply} span={span} execution={} staging={}",
                    bytes.device_bytes, bytes.pinned_bytes);
            }
        }
    }
    Ok(())
}
