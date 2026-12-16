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

/// Use the real CLI solve for this card and ring setting. Run in a dedicated
/// process per solve because the transport caches its immutable settings.
#[test]
#[ignore = "requires installed GLM, MiMo or Step-5, CLI deployment JSON and matching ring environment"]
fn installed_profiled_deployment_rings() -> Result<()> {
    let reserve = std::env::var("CUTEAFD_TEST_RING_RESERVE").ok().map(|s| s.parse()).transpose()?;
    cuteafd_core::memory_policy::MemoryPolicy { spark_reserve: reserve, ..Default::default() }
        .scoped(check_profiled_deployment)
}

fn check_profiled_deployment() -> Result<()> {
    let path = std::env::var("CUTEAFD_TEST_RING_DEPLOYMENT")?;
    use sha2::{Digest, Sha256};
    let payload = std::fs::read(path)?;
    let plan: serde_json::Value = serde_json::from_slice(&payload)?;
    let programs = PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?);
    let coordinator = std::fs::read(&programs)?;
    let spark = std::fs::read(programs.with_file_name("PROGRAMS.spark.json"))?;
    let target: serde_json::Value = serde_json::from_slice(&coordinator)?;
    let worker_programs: serde_json::Value = serde_json::from_slice(&spark)?;
    assert_eq!(target["capability"], serde_json::json!([12, 0]));
    assert_eq!(worker_programs["capability"], serde_json::json!([12, 1]));
    assert_eq!(target["sparkinfer_revision"], worker_programs["sparkinfer_revision"]);
    assert_eq!(plan["wip_launchable"], true);
    let family = plan["family"].as_str().context("family")?;
    let unit = u32::try_from(plan["prefill_unit_rows"].as_u64().context("prefill")?)?;
    let (geometry, world, capacities) = match family {
        "glm5" => (ExpertGeometry::GLM5, 4, vec![64, unit]),
        "glm5_flash" => (ExpertGeometry::GLM5_FLASH, 2, vec![unit]),
        "mimo_v2" => (ExpertGeometry::MIMO_V2_FLASH, 2, vec![64, 2752]),
        "step5" => (ExpertGeometry::STEP5, 3, vec![2752]),
        _ => anyhow::bail!("unexpected deployment {family}"),
    };
    let snapshot = PathBuf::from(plan["snapshot"].as_str().context("snapshot")?);
    let input = BudgetedPlanInput::open(&snapshot)?;
    let catalog = input.expert_catalog()?;
    assert_eq!(catalog.routed_experts().geometry()?, geometry);
    assert!(!input.checkpoint().spark_input_is_bf16());
    cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("run alone"))?;
    assert_eq!(plan["spark_expert_world"], world);
    assert_eq!(plan["decode_lanes"], 1);
    assert!(unit == 2752 || (unit == 64 && matches!(family, "glm5" | "glm5_flash")));
    let decode = u32::try_from(plan["decode_rows"].as_u64().context("decode")?)?;
    assert_eq!(decode, 64);
    let options = LayoutOptions {
        prefill_unit_rows: Some(u64::from(unit)), decode_lanes: 1,
        prefill_waves: plan["prefill_waves"].as_u64().context("waves")?.try_into()?,
        ..Default::default()
    };
    let backend = SparkBackend::for_catalog(catalog)?;
    match family {
        "mimo_v2" => assert_eq!(backend, SparkBackend::Fp8),
        _ => assert!(matches!(backend, SparkBackend::Exl3(_))),
    }
    let executions = if matches!(family, "mimo_v2" | "step5") {
        // Both serve paths take the decode owner from the family policy.
        cuteafd_loader_plan::plan::spark_executions::admit_family(
            family, &backend.exports(), None, 2752, options.prefill_waves)?
    } else {
        planned_spark_executions_for_world(family, backend, Some(decode), &options, world, false)?
    };
    let rings = crate::shared::placement::spark_rings(64 << 20)?;
    let endpoints = if family == "mimo_v2" {
        use cuteafd_loader_mimo_v2::families::mimo_v2::admission::{spark_endpoints, MimoDecodeCapacity};
        spark_endpoints(2752, options.mimo_expert_input, MimoDecodeCapacity::for_rows(decode as usize)?)?.to_vec()
    } else {
        capacities.into_iter().map(|capacity| SparkEndpoint {
            capacity, ingress: SparkIngress::Fp8K32, ring_depth: None, partial_reply_bytes: None,
        }).collect::<Vec<_>>()
    };
    let model = ModelAdmission::new(endpoints, rings, executions)?;
    model.validate(geometry)?;
    let per = model.ring_bytes(geometry)?;
    let sparks = plan["memory_layout"]["devices"].as_array().context("devices")?
        .iter().filter(|device| device["kind"] == "spark").collect::<Vec<_>>();
    assert_eq!(sparks.len(), world);
    let mut peaks = Vec::new();
    let mut arenas = Vec::new();
    for (rank, device) in sparks.iter().enumerate() {
        assert_eq!(device["index"], rank);
        let owners = device["items"].as_array().context("items")?.iter()
            .filter(|item| item["group"] == "rdma rings").map(|item| item["bytes"].as_u64())
            .collect::<Vec<_>>();
        assert_eq!(owners, [Some(per as u64)]);
        let mut worker = config(world, rank);
        worker.snapshot = snapshot.clone();
        worker.model_admission = Some(model.clone());
        worker.capacity = model.capacity();
        worker.rdma_endpoints = model.endpoints.len();
        worker.bf16_ingress = false;
        {
            let working = SparkWorkingSet { spark_ranks: world, prefill_lanes: 3,
                spark_layers: serde_json::from_value(plan["spark_roles"][rank]["layers"].clone())?,
                ..Default::default() };
            let bytes = model.executions.workspace_bytes(|extent|
                cuteafd_loader_plan::plan::layout::spark_slots::catalog_owner_bytes(
                    catalog, family, &working, rank, extent))?.context("workspace overflow")?;
            let io = selected_spark_io(&worker, geometry, worker_ring_geometry(&worker)?)?;
            let items = device["items"].as_array().context("items")?;
            assert!(items.iter().all(|i| i["group"] != "expert intake" && i["group"] != "expert waves"));
            for (name, expected) in [("execution owners", bytes.device_bytes), ("execution staging", bytes.pinned_bytes),
                ("host expert exchange", io.host_exchange), ("expert row indices", io.row_indices),
                ("endpoint response prefixes", io.endpoint_staging)] {
                assert_eq!(items.iter().filter(|i| i["group"] == name)
                    .map(|i| i["bytes"].as_u64().unwrap()).collect::<Vec<_>>(), [expected], "{name}");
            }

            // Header-only mount load, using the same per-layer plans and
            // maximum staging lifetimes as load_fp8 and load_exl3.
            let (mut staging, mut pinned, mut scratch) = (0, 0, 0);
            let mut resident = 0;
            if let Some(tensors) = catalog.fp8() {
                let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe(
                    "mimof:fp8", geometry.intermediate as usize, world)?;
                for &layer in &working.spark_layers {
                    let load = tensors.for_layer_metadata(layer)?.layer_load(layer, world, rank, recipe.slicing)?;
                    resident += load.resident;
                    pinned = pinned.max(load.pinned);
                    scratch = scratch.max(load.host);
                }
            } else {
                for &layer in &working.spark_layers {
                    let load = crate::shared::experts::exl3::Exl3Weights::plan(catalog, worker.exl3_selection(layer)?)?;
                    resident += load.resident_bytes;
                    staging = staging.max(load.device_staging_bytes);
                    pinned = pinned.max(load.pinned_host_bytes);
                    scratch = scratch.max(load.read_scratch_bytes);
                }
            }
            let weights = items.iter().filter(|i| i["group"] == "routed_expert" || i["group"] == "routed expert arena")
                .map(|i| i["bytes"].as_u64().unwrap()).sum::<u64>();
            assert_eq!(weights, resident as u64);
            let peak = spark_admission_budget_for_geometry(&worker, geometry, resident, staging, pinned, scratch,
                bytes.total().context("workspace total")?.try_into()?)?;
            assert_eq!(peak.serve_owners as u64, io.serve_owners(bytes)?);
            let exact = peak.load_peak.max(peak.serve_peak);
            check_worker_peaks(rank, LoadPath::Mount, peak.load_peak, peak.serve_peak, exact)?;
            assert!(check_worker_peaks(rank, LoadPath::Mount, peak.load_peak, peak.serve_peak, exact - 1).is_err());
            // Only the default census was already paid before the worker
            // sampled availability. An explicit reserve stays in both peaks.
            use cuteafd_core::memory_layout::{spark_runtime_reserve_group, SPARK_WORKER_PROCESS_RESIDENT_BYTES,
                SPARK_WORKER_PROCESS_RESIDENT_GROUP};
            let reserve = cuteafd_core::memory_policy::MemoryPolicy::current().spark_reserve;
            let process = if reserve.is_none() { SPARK_WORKER_PROCESS_RESIDENT_BYTES } else { 0 };
            let runtime = items.iter().filter(|i| i["group"] == SPARK_WORKER_PROCESS_RESIDENT_GROUP
                || i["group"] == "SPARK_RESERVE" || i["group"] == "context+modules")
                .map(|i| (i["group"].as_str().unwrap(), i["bytes"].as_u64().unwrap())).collect::<Vec<_>>();
            assert_eq!(runtime, [(spark_runtime_reserve_group(), reserve.unwrap_or(process))]);
            let total = items.iter().map(|i| i["bytes"].as_u64().unwrap()).sum::<u64>();
            assert!(total <= device["worker_budget_bytes"].as_u64().context("worker budget")?);
            let planned = total.checked_sub(process).context("missing process owner")?;
            let excess = items.iter().filter(|i| i["group"] == "MiMo mount staging above serve"
                || i["group"] == "GLM mount staging above serve")
                .map(|i| i["bytes"].as_u64().unwrap()).sum::<u64>();
            assert_eq!(excess, peak.load_peak.saturating_sub(peak.serve_peak) as u64);
            if unit == 64 { assert!(excess > 0, "small GLM mount must dominate serve"); }
            assert_eq!(planned - excess, peak.serve_peak as u64);
            assert_eq!(planned, exact as u64, "{family} rank={rank} load={} serve={} staging={staging} pinned={pinned} scratch={scratch}",
                peak.load_peak, peak.serve_peak);
            if family == "step5" {
                use crate::shared::{experts::{exl3, weight_layout}, memory::push_exl3::RankPlan};
                // Follow load_exl3 through its final rank allocation, then compare
                // the alternative push plan. A matching sum can hide swapped views.
                assert_eq!(plan["spark_roles"][rank]["rank"], rank);
                worker.selected_layers = Some(working.spark_layers.clone());
                let layers = worker.resident_layers(catalog.routed_experts().layers)?;
                let selected = layers.iter().map(|&layer| worker.exl3_selection(layer)).collect::<Result<Vec<_>>>()?;
                let regions = exl3::regions(catalog, selected)?;
                let layout = weight_layout::layout(0, "exl3", regions.clone())?;
                assert_eq!(layout.bytes(), resident);
                assert_eq!(layout.views().len(), layers.len());
                weight_layout::admit(&layout, 0, 0, resident)?;
                assert!(weight_layout::admit(&layout, 0, 0, resident - 1).is_err());

                let push_plan = RankPlan::new(catalog, &layers, world, rank, resident)?;
                assert_eq!(push_plan.layout.backing_bytes(), resident);
                for (index, (name, size)) in regions.iter().enumerate() {
                    let view = layout.view(name).context("missing mounted layer")?;
                    let pushed = push_plan.layout.region(index)?;
                    assert_eq!((view.offset(), view.bytes()), (pushed.start, pushed.len()));
                    assert_eq!(*size, pushed.len());
                }
                let validation = push_plan.validation.bytes();
                let headroom = spark_runtime_headroom(&worker, geometry, push_plan.layout.bytes())?;
                let push_load = push::load_peak(resident, validation, scratch, headroom)?
                    .max(peak.startup_peak_for(resident, headroom)?);
                let push_serve = peak.serve_peak_for(resident, headroom)?;
                assert_eq!(push_serve, peak.serve_peak);
                check_worker_peaks(rank, LoadPath::Push, push_load, push_serve, planned.try_into()?)?;
                let required = push_load.max(push_serve);
                assert!(check_worker_peaks(rank, LoadPath::Push, push_load, push_serve, required - 1).is_err());
                arenas.push(serde_json::json!({"rank":rank,"id":layout.id(),"regions":regions,
                    "backing":push_plan.layout.backing_bytes(),"validation":validation,"push_load":push_load}));
            }
            peaks.push(serde_json::json!({"rank":rank, "process":process, "load":peak.load_peak, "serve":peak.serve_peak,
                "resident":resident, "staging":staging, "pinned":pinned, "scratch":scratch, "headroom":peak.headroom}));
        }
        let budget = worker_ring_budget(&worker, geometry)?;
        assert_eq!(budget.limit(), per);
        assert!(budget.reserve(per + 1).is_err());
        let all = budget.reserve(per)?;
        assert!(budget.reserve(1).is_err());
        drop(all);
        assert_eq!((budget.used(), budget.peak()), (0, per));
    }
    println!("installed_profiled_worker {}", serde_json::json!({
        "family": family, "world": world, "model": model, "per_rank": per, "peaks": peaks, "arenas": arenas,
        "deployment": format!("{:x}", Sha256::digest(payload)),
        "coordinator_programs": format!("{:x}", Sha256::digest(coordinator)),
        "spark_programs": format!("{:x}", Sha256::digest(spark)),
    }));
    Ok(())
}
