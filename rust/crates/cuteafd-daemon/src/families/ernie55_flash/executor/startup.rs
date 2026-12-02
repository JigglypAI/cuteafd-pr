//! Construct a complete ordinary resident pair from the selected checkpoint and
//! the exact fit. The caller's session borrows it while every owner is alive.
use super::{PairExecutor, RankExecutor, RankWeights};
use crate::families::ernie55_flash::experts;
use crate::shared::memory::device::Device;
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader::{
    families::ernie55_flash::{Ernie55FlashConfig, fit},
    placement::rtx_onboard::exl3_rank_package,
    plan::PlanInput,
};
use std::path::Path;

/// # Safety
/// The native library, program manifest and linked packages are trusted
/// artifacts. The session must finish its borrowed GPU consumers before it
/// returns. Pair teardown drains both streams before weights are released.
pub(crate) unsafe fn with_resident_pair<T>(
    input: &PlanInput,
    request: &fit::FitRequest,
    devices: [i32; 2],
    native_library: &Path,
    program_manifest: &Path,
    session: impl FnOnce(&mut PairExecutor<'_, '_>, &fit::Fit) -> Result<T>,
) -> Result<T> {
    super::super::native::require_target_route()?;
    ensure!(devices[0] >= 0 && devices[1] >= 0 && devices[0] != devices[1]
        && request.gpu_bytes.len() == 2 && request.spark_bytes.is_empty(),
        "ERNIE ordinary resident pair requires two distinct RTX devices and resident target placement");
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(program_manifest)
        .with_context(|| format!("reading ERNIE coordinator manifest {}", program_manifest.display()))?)?;
    crate::families::ernie55_flash::programs::validate_coordinator_source(&manifest)?;
    let checkpoint = input.checkpoint();
    let cfg = Ernie55FlashConfig::from_hf(&checkpoint.config)?;
    let catalog = input.expert_catalog()?;
    let inventory = fit::ExpertInventory::read(checkpoint)?;
    let solved = fit::solve(&cfg, input, &inventory, request, Some(program_manifest))
        .map_err(anyhow::Error::msg)?;
    let [left, right] = solved.target_ranks.as_slice() else {
        anyhow::bail!("ERNIE resident fit must describe both target ranks");
    };
    let [expert_left, expert_right] = solved.resident_experts.as_slice() else {
        anyhow::bail!("ERNIE resident fit must describe both expert halves");
    };
    ensure!(left.cache.pages == right.cache.pages && solved.onboarded == cfg.routed_layers().len(),
        "ERNIE resident fit requires a shared logical page pool and all routed layers");
    let transport = solved.transport.context("ERNIE resident fit has no peer ownership")?;
    let package = exl3_rank_package(catalog, Some(program_manifest), 2)?;
    // SAFETY: the caller supplies trusted native artifacts and the family fixes the expert geometry.
    let library = unsafe { NativeLibrary::load_for_experts(native_library, cuteafd_core::ExpertGeometry::ERNIE55_FLASH)? };
    let devices = devices.map(|id| Device { id, library: &library });
    let programs = [
        devices[0].run(|| library.programs()?.with_manifest_value(manifest.clone()))?,
        devices[1].run(|| library.programs()?.with_manifest_value(manifest))?,
    ];
    let rows = request.stage_rows;
    let head_rows = request.decode_rows as usize;
    let expert_modules = experts::PreparedPairExperts::new(devices, catalog, [&package; 2], [expert_left, expert_right])?;
    let weights = [
        RankWeights::load(devices[0], &programs[0], checkpoint, &cfg, 0, 2, rows, left.context, left.static_weights)?,
        RankWeights::load(devices[1], &programs[1], checkpoint, &cfg, 1, 2, rows, right.context, right.static_weights)?,
    ];
    let mut ranks = [
        RankExecutor::new(&weights[0], &programs[0], &cfg, left.cache, head_rows, left.workspace)?,
        RankExecutor::new(&weights[1], &programs[1], &cfg, right.cache, head_rows, right.workspace)?,
    ];
    if request.drafter {
        ensure!(solved.draft_ranks.len() == 2, "ERNIE resident draft rank count");
        for (i, rank) in ranks.iter_mut().enumerate() {
            rank.draft = Some(super::dspark::DraftLane::load(rank, &programs[i], input, &package, &solved.draft_ranks[i])?);
        }
    }
    let lanes = expert_modules.load()?;
    let mut pair = PairExecutor::new(ranks, lanes, head_rows, transport)?;
    session(&mut pair, &solved)
}

/// Compare the shared scheduler's selector with the allocating fit before it
/// publishes readiness. Pinned landing buffers are accounted on the host.
pub(crate) fn selector_ready(
    selector: &mut crate::shared::token_io::TokenSelector<'_>,
    physical: &[i32],
    planned: &[cuteafd_loader::placement::planner::Allocation],
) -> Result<()> {
    use crate::shared::memory::receipts::Inventory;
    use cuteafd_loader::placement::planner::{CoordinatorDevices, Lifetime, Location};
    ensure!(!planned.is_empty(), "ERNIE serving requires selector admission");
    selector.reserve_sampler()?;
    let mut inventory = Inventory::new(CoordinatorDevices::new(physical)?, "selector",
        Lifetime::RESIDENT, cuteafd_core::memory_layout::Category::Workspace, "ERNIE selector");
    selector.allocation_receipts(&mut inventory, "next")?;
    let mut actual = std::collections::BTreeMap::new();
    for receipt in inventory.receipts.iter().filter(|r| r.allocation.location != Location::HOST) {
        ensure!(actual.insert(receipt.allocation.id.as_str(), receipt).is_none(),
            "duplicate ERNIE selector receipt {}", receipt.allocation.id);
    }
    for owner in planned {
        let id = match owner.id.strip_prefix("selector.next.sampler.") {
            Some(key) => format!("selector.next.sampler.{}", cuteafd_core::target_sampler_receipt_key(key)
                .with_context(|| format!("unmapped ERNIE sampler owner {key}"))?),
            None => owner.id.clone(),
        };
        let receipt = actual.remove(id.as_str()).with_context(|| format!("missing ERNIE selector {id}"))?;
        ensure!(receipt.address != 0 && receipt.allocation.location == owner.location
            && receipt.allocation.bytes == owner.bytes && receipt.allocation.lifetime == owner.lifetime,
            "ERNIE selector ownership differs for {id}");
    }
    ensure!(actual.is_empty(), "unexpected ERNIE selector owners");
    Ok(())
}

pub(crate) fn serving_cache<'a>(
    family: &super::super::cache::TargetPrefix<'a>, fit: &fit::Fit, entries: usize, min_tokens: usize,
) -> Result<cuteafd_engine::prefix::PrefixCache<crate::shared::prefix::cuda_copy::CudaCopyEngine<'a>>> {
    use cuteafd_engine::prefix::{PrefixCache, PrefixConfig, PrefixFamily};
    let layout = family.layout();
    let admitted = fit.target_ranks.first().context("missing ERNIE cache rank")?.cache;
    ensure!(fit.target_ranks.len() == family.rank_count() && fit.target_ranks.iter().all(|r|
        r.cache.pages == layout.pages && r.cache.marks == admitted.marks),
        "ERNIE scheduler cache differs from allocating fit");
    Ok(PrefixCache::new(layout, PrefixConfig { entries, min_tokens,
        mark_slots: admitted.marks, keep_logits: true }, None)?)
}

/// Execute the scheduler session with its allocating fit and rank zero current.
/// The scheduler creates its sole cache and selector through the backend hooks.
///
/// # Safety
/// The library, manifest and expert payloads must be trusted and compatible.
pub(crate) unsafe fn with_resident_backend<T>(
    input: &PlanInput, request: &fit::FitRequest, devices: [i32; 2],
    native_library: &Path, program_manifest: &Path,
    session: impl FnOnce(&super::backend::TargetBackend<'_, '_, '_>) -> Result<T>,
) -> Result<T> {
    ensure!(request.device_sampling.is_some(), "ERNIE scheduler requires selection admission");
    // SAFETY: caller supplies trusted packages. The backend and rank guard
    // drop before the executor drains and releases any device storage.
    unsafe { with_resident_pair(input, request, devices, native_library, program_manifest, |pair, fit| {
        let device = pair.ranks[0].stream.device;
        let _current = device.enter()?;
        session(&super::backend::TargetBackend::new(pair, fit))
    }) }
}

#[test]
fn resident_selector_reconciles_exact_owners_and_detects_wrong_size() -> Result<()> {
    use crate::shared::token_io::{SelectPlacement, TokenSelector};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader::placement::planner::{Lifetime, Location, serving::SelectorOwners};
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 1, 1 << 30)?;
    library.cuda_set_device(1)?;
    for rows in [1, 64] {
        for (mode, device_sampling) in [(SelectPlacement::Device, true), (SelectPlacement::Host, false)] {
            let mut selector = TokenSelector::new(&library, mode, 201216, rows)?;
            let mut planned = SelectorOwners { location: Location::coordinator(0), capacity: rows,
                vocab: 201216, device_sampling }.allocations("selector.next", Lifetime::RESIDENT)?;
            selector_ready(&mut selector, &[1, 0], &planned)?;
            planned[0].bytes += 4;
            assert!(selector_ready(&mut selector, &[1, 0], &planned).is_err());
        }
    }
    Ok(())
}

/// Run the private ordinary TP2 target on the daemon request channel. Startup
/// sizes the resident cache and selector from the same settings the loop uses.
///
/// # Safety
/// The native library and coordinator and expert packages must be trusted.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn serve_resident(
    input: &PlanInput, request: fit::FitRequest, devices: [i32; 2],
    native_library: &Path, program_manifest: &Path,
    receive: &mut tokio::sync::mpsc::Receiver<cuteafd_api::openai::NativeRequest>,
    stats: &std::sync::Mutex<serde_json::Value>, max_sequences: usize, eos: Vec<u32>,
    decode_share: crate::shared::prefill_share::DecodeShareArgs,
    prefix: crate::shared::prefix::PrefixArgs, loop_abort: crate::shared::loop_abort::LoopAbortConfig,
    select: crate::shared::token_io::SelectPlacement, initialized: impl FnOnce() -> Result<()>,
) -> Result<()> {
    unsafe { serve_target(input, request, Topology::Pair(devices), native_library, program_manifest, receive, stats,
        max_sequences, eos, decode_share, prefix, loop_abort, select, initialized) }
}

pub(crate) enum Topology<'p> { Pair([i32; 2]), Spark { coordinator: i32, peers: &'p [std::net::SocketAddr] } }

/// # Safety
/// Each private topology retains its native owners for the entire shared scheduler session.
pub(crate) unsafe fn serve_target(
    input: &PlanInput, mut request: fit::FitRequest, topology: Topology<'_>,
    native_library: &Path, program_manifest: &Path,
    receive: &mut tokio::sync::mpsc::Receiver<cuteafd_api::openai::NativeRequest>,
    stats: &std::sync::Mutex<serde_json::Value>, max_sequences: usize, eos: Vec<u32>,
    decode_share: crate::shared::prefill_share::DecodeShareArgs,
    mut prefix: crate::shared::prefix::PrefixArgs, loop_abort: crate::shared::loop_abort::LoopAbortConfig,
    select: crate::shared::token_io::SelectPlacement, initialized: impl FnOnce() -> Result<()>,
) -> Result<()> {
    use crate::shared::{draft::length::DraftLength, prefix::Toggle, qwen::{Encoder, scheduler}, token_io::SelectPlacement};
    use cuteafd_engine::media::{EmbeddingCache, MediaAdmission};
    use cuteafd_loader::families::ernie55_flash::{execution::TargetCacheGeometry, kv::SLOT_CAPACITY};

    ensure!(max_sequences > 0 && max_sequences <= SLOT_CAPACITY as usize
        && max_sequences <= request.decode_rows as usize, "ERNIE resident sequence capacity");
    ensure!(prefix.prefix_partial == Toggle::Off && !prefix.host_cache_bytes.enabled(),
        "ERNIE resident target requires exact device prefix caching");
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    prefix.resolve_entries(max_sequences);
    let mark_bytes = TargetCacheGeometry::total_mark_bytes(&cfg, request.gpu_bytes.len(), request.drafter, request.formats);
    request.prefix_mark_slots = prefix.mark_rule(max_sequences).slots(usize::try_from(mark_bytes)?);
    request.device_sampling = Some(matches!(select, SelectPlacement::Device));
    // SAFETY: the caller supplies trusted artifacts. The blocking scheduler
    // releases the selector and all request placements before pair teardown.
    let run = |engine: &super::backend::TargetBackend<'_, '_, '_>| {
        let mut media = MediaAdmission::new(EmbeddingCache::new(0), Encoder::Off, max_sequences);
        let draft = if request.drafter { scheduler::Drafts::Neural { depth: cfg.dspark_block } } else { scheduler::Drafts::None };
        scheduler::schedule(engine, &input.checkpoint().snapshot, receive, stats, max_sequences,
            draft, DraftLength::default(), eos, decode_share, &prefix,
            loop_abort, select, &mut media, None, initialized)
    };
    match topology {
        Topology::Pair(devices) => unsafe { with_resident_backend(input, &request, devices, native_library, program_manifest, run) },
        Topology::Spark { coordinator, peers } => unsafe {
            with_spark_target(input, &request, coordinator, peers, native_library, program_manifest, |spark, fit| {
                let device = spark.rank.stream.device;
                let _current = device.enter()?;
                run(&super::backend::TargetBackend::for_spark(spark, fit))
            })
        }
    }
}

/// # Safety
/// The caller supplies trusted private artifacts and retains the session's
/// borrowed cache and GPU consumers until each pass has drained.
pub(crate) unsafe fn with_spark_target<T>(input: &PlanInput, request: &fit::FitRequest,
    gpu: i32, peers: &[std::net::SocketAddr], native_library: &Path, program_manifest: &Path,
    session: impl FnOnce(&mut super::spark::SparkExecutor<'_, '_>, &fit::Fit) -> Result<T>) -> Result<T> {
    super::super::native::require_target_route()?;
    ensure!(gpu >= 0 && request.gpu_bytes.len() == 1 && request.spark_bytes.len() == peers.len()
        && (1..=8).contains(&peers.len()), "ERNIE eager Spark target topology");
    let manifest = serde_json::from_slice(&std::fs::read(program_manifest)?)?;
    crate::families::ernie55_flash::programs::validate_coordinator_source(&manifest)?;
    let checkpoint = input.checkpoint();
    let cfg = Ernie55FlashConfig::from_hf(&checkpoint.config)?;
    let inventory = fit::ExpertInventory::read(checkpoint)?;
    let library = std::sync::Arc::new(unsafe { NativeLibrary::load_for_experts(native_library,
        cuteafd_core::ExpertGeometry::ERNIE55_FLASH)? });
    let device = Device { id: gpu, library: &library };
    let programs = device.run(|| library.programs()?.with_manifest_value(manifest))?;
    // Run the shared native preload inside its measured pre-weight window.
    // Fit uses total GPU capacity, so the module delta has one named runtime charge.
    use crate::shared::inventory::{InventoryPhase, RuntimeInventory};
    use cuteafd_core::memory_layout::{Basis, Category, Item};
    let measured = device.run(|| RuntimeInventory::measure(&library, &[gpu], InventoryPhase::PreWeight, |_| Ok(())))?;
    let [sample] = measured.gpus.as_slice() else { anyhow::bail!("ERNIE Spark coordinator sample count") };
    let mut request = request.clone();
    request.reserve.push(Item::new(Category::Runtime, "native Spark coordinator modules",
        "measured pre-weight preload", sample.module_bytes, Basis::Exact));
    let solved = fit::solve(&cfg, input, &inventory, &request, Some(program_manifest)).map_err(anyhow::Error::msg)?;
    let [target] = solved.target_ranks.as_slice() else { anyhow::bail!("ERNIE Spark target rank count") };
    let remote = &solved.spark.as_ref().context("ERNIE fit requires remote experts")?.working.spark_layers;
    let link = experts::open(&library, gpu, peers, input, &solved)?;
    let weights = RankWeights::load(device, &programs, checkpoint, &cfg, 0, 1, request.stage_rows,
        target.context, target.static_weights)?;
    let mut rank = RankExecutor::new(&weights, &programs, &cfg, target.cache, request.decode_rows as usize, target.workspace)?;
    if request.drafter {
        let [admitted] = solved.draft_ranks.as_slice() else { anyhow::bail!("ERNIE Spark draft rank count") };
        let catalog = input.expert_catalog()?;
        let package = exl3_rank_package(catalog, Some(program_manifest), 1)?;
        rank.draft = Some(super::dspark::DraftLane::load(&rank, &programs, input, &package, admitted)?);
    }
    let local = match solved.resident_experts.as_slice() {
        [] => None,
        [owner] => {
            let catalog = input.expert_catalog()?;
            let package = exl3_rank_package(catalog, Some(program_manifest), 1)?;
            Some(device.run(|| experts::load_resident(device, catalog, &package, owner))?)
        }
        _ => anyhow::bail!("ERNIE Spark target resident expert count"),
    };
    let mut executor = super::spark::SparkExecutor::new(rank, local, link, remote)?;
    session(&mut executor, &solved)
}

#[test]
fn ernie55_flash_measures_native_preload_before_admitting_workers() {
    // Exercise the startup wiring without starting a worker or loading CUDA.
    // The shared PreWeight window owns tp2_native_initialize on the selected GPU.
    let startup = include_str!("startup.rs").split_once("pub(crate) unsafe fn with_spark_target<").unwrap().1
        .split_once("#[test]").unwrap().0;
    let mut next = startup;
    for stage in ["NativeLibrary::load_for_experts", "Device { id: gpu", "device.run(|| RuntimeInventory::measure",
        "&[gpu], InventoryPhase::PreWeight", "sample.module_bytes", "fit::solve(", "experts::open(", "RankWeights::load("] {
        next = next.split_once(stage).unwrap_or_else(|| panic!("missing or out-of-order Spark startup step {stage}")).1;
    }
    assert_eq!(startup.matches("RuntimeInventory::measure").count(), 1);
    assert_eq!(startup.matches("sample.module_bytes").count(), 1);
    let inventory = include_str!("../../../shared/inventory.rs");
    assert!(inventory.contains("if phase == InventoryPhase::PreWeight { preload_native_modules(library)?; }"));
}
