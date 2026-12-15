//! Native EXLR8 plan-option validation and single-family admission (Layer 1C).
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::plan::exlr8::{
    residency, NativeSelection, PrefillActivations, SparkRequirements,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

pub struct NativePlan {
    pub report: super::PlanReport,
    pub selection: NativeSelection,
    pub sparks: SparkRequirements,
}

pub fn native_request(selected: &str, options: &super::PlanOptions, speculator: &str)
    -> Result<(usize, usize, super::layout::LayoutOptions)> {
    use super::ExpertPlacement;
    ensure!(!selected.is_empty() && selected.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_'),
        "EXLR8 manifest must be a published name, not a path");
    let world = match options.placement {
        ExpertPlacement::Sparks { ranks } if (1..=8).contains(&ranks) => ranks,
        ExpertPlacement::Local => 0,
        _ => anyhow::bail!("EXLR8 native deployment requires canonical Sparks with 1..=8 ranks or local experts"),
    };
    ensure!(matches!(speculator, "off" | "dflash2"), "EXLR8 native deployment supports off or dflash2 speculation");
    let mut layout = options.layout.clone().context("EXLR8 native deployment requires --layout")?;
    // Both native families have the same explicit capacity; defaults resolve after detection.
    if layout.concurrency != 0 { cuteafd_core::concurrency::validate("EXLR8", layout.concurrency)?; }
    let gpu_count = layout.rtx_bytes.len();
    ensure!((1..=2).contains(&gpu_count), "EXLR8 native deployment requires 1..=2 RTX GPUs");
    ensure!(!layout.host_embedding, "EXLR8 requires GPU embedding");
    layout.force_gpu_embedding = true;
    Ok((world, gpu_count, layout))
}

pub fn native_options(selected: &str, options: &super::PlanOptions, speculator: &str, family: &str)
    -> Result<(usize, usize, cuteafd_loader_placement::placement::AttentionPlacement, super::layout::LayoutOptions)> {
    let (world, gpu_count, mut layout) = native_request(selected, options, speculator)?;
    ensure!(matches!(family, "glm5" | "glm5_flash"), "unsupported EXLR8 native family {family}");
    let concurrency = layout.resolved_concurrency(family);
    cuteafd_core::concurrency::validate(family, concurrency)?;
    if layout.mimo_prefix_entries == u64::MAX {
        layout.mimo_prefix_entries = cuteafd_core::concurrency::prefix_entries(concurrency);
    }
    layout.glm5_drafter_disabled = speculator == "off";
    layout.glmf_drafter_disabled = speculator == "off";
    let default_attention = if gpu_count == 2 { cuteafd_loader_placement::placement::AttentionPlacement::Context }
        else { cuteafd_loader_placement::placement::AttentionPlacement::Heads };
    let attention = options.attention_placement.unwrap_or(default_attention);
    if family == "glm5" {
        ensure!(world > 0, "GLM EXLR8 native deployment requires canonical Sparks with 1..=8 ranks");
        ensure!(attention == cuteafd_loader_placement::placement::AttentionPlacement::Heads
            || (gpu_count == 2 && matches!(attention, cuteafd_loader_placement::placement::AttentionPlacement::Context | cuteafd_loader_placement::placement::AttentionPlacement::Layers)),
            "GLM EXLR8 native deployment requires heads or two-GPU context/layers attention");
    } else {
        ensure!(gpu_count == 2 || attention == cuteafd_loader_placement::placement::AttentionPlacement::Heads,
            "Flash EXLR8 {attention} attention requires two RTX GPUs");
    }
    Ok((world, gpu_count, attention, layout))
}

/// Candidate-local Spark costs consumed by both native solvers. Weights are
/// suffix-dependent; execution arenas are charged only while a rank is used.
pub fn spark_candidate_bytes(metadata: &residency::MetadataInput, programs: &Value,
    geometry: cuteafd_core::ExpertGeometry, executions: &cuteafd_core::SparkExecutions,
    world: usize, layers: &[usize], activations: PrefillActivations) -> Result<Vec<Vec<u64>>> {
    let mut costs = vec![vec![0; world]; layers.len() + 1];
    let mut weights = vec![0u64; world];
    let mut units = vec![0; world];
    let mut workspaces = BTreeMap::new();
    // Each suffix adds one layer. Execution arenas depend on its widest unit
    // count, not the onboarding count or rank, so validate each width only once.
    for count in (0..layers.len()).rev() {
        for rank in 0..world {
            let (bytes, width) = metadata.admission_geometry(layers[count], world, rank,
                residency::ExpertSet::Routed)?;
            weights[rank] = weights[rank].checked_add(bytes as u64)
                .context("EXLR8 candidate weight sum overflow")?;
            units[rank] = units[rank].max(width);
            let workspace = match workspaces.entry(units[rank]) {
                std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::btree_map::Entry::Vacant(entry) => *entry.insert(
                    cuteafd_loader_placement::serving_capacity::spark_waves::exlr8_worker_bytes(programs, executions,
                        geometry, units[rank], activations)?),
            };
            costs[count][rank] = weights[rank].checked_add(workspace).and_then(|bytes| bytes.checked_add(
                cuteafd_core::memory_layout::spark_runtime_reserve_bytes(weights[rank])?))
                .context("EXLR8 candidate total overflow")?;
        }
    }
    Ok(costs)
}


pub fn bundled_vision_component(checkpoint: &super::Checkpoint) -> Result<Option<super::ComponentPlan>> {
    let mut tensors = 0usize;
    let mut bytes = 0u64;
    let mut formats = BTreeMap::new();
    for tensor in &checkpoint.tensors {
        if !tensor.meta.name.starts_with("model.visual.") { continue; }
        tensors += 1;
        bytes = bytes.checked_add(tensor.meta.byte_length).context("EXLR8 vision bytes overflow")?;
        *formats.entry(serde_json::to_value(&tensor.meta.dtype)?.as_str()
            .context("EXLR8 vision dtype is not a scalar format")?.to_owned()).or_default() += 1;
    }
    Ok((tensors > 0).then_some(super::ComponentPlan {
        component: super::Component::Vision, owner: super::Owner::Rtx, tensors, bytes, formats,
        status: super::Status::Ready, rejected: 0, rejections: Vec::new(),
    }))
}

pub fn append_spark_devices(memory: &mut cuteafd_core::memory_layout::MemoryLayout,
    layout: &super::layout::LayoutOptions, residents: &[u64]) -> Result<()> {
    use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item};
    for (rank, &bytes) in residents.iter().enumerate() {
        if !memory.devices.iter().any(|device| device.kind == DeviceKind::Spark && device.index as usize == rank) {
            memory.devices.push(DeviceLayout { kind: DeviceKind::Spark, index: rank as u32,
                capacity_bytes: layout.spark_capacity(rank), worker_budget_bytes: layout.spark_capacity(rank),
                items: Vec::new(), kv_tokens: 0 });
        }
        let device = memory.devices.iter_mut().find(|device|
            device.kind == DeviceKind::Spark && device.index as usize == rank).expect("Spark ledger exists");
        device.items.push(Item::new(Category::Experts, "routed_expert", "exlr8", bytes, Basis::Exact));
        cuteafd_core::memory_layout::charge_spark_runtime(device)
            .context("EXLR8 Spark arena reserve overflow")?;
    }
    Ok(())
}

pub fn append_spark_encoder(memory: &mut cuteafd_core::memory_layout::MemoryLayout,
    encoder: Option<&super::encoder::EncoderPlacement>) -> Result<()> {
    use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, Item};
    if let Some(encoder) = encoder {
        for rank in encoder.spark_ranks() {
            let device = memory.devices.iter_mut().find(|device|
                device.kind == DeviceKind::Spark && device.index as usize == rank)
                .with_context(|| format!("EXLR8 vision owner Spark{rank} has no device ledger"))?;
            // Flash's joint admission already publishes its tower ledger; GLM's
            // native adapter leaves these charges to this shared finalization.
            for (category, group, bytes, basis) in [
                (Category::Weights, cuteafd_loader_placement::media::still_tower::vision_weight_arena_label(), encoder.weights, Basis::Exact),
                (Category::Workspace, "vision scratch", encoder.scratch, Basis::Formula),
            ] {
                let existing = device.items.iter().filter(|item| item.category == category && item.group == group)
                    .collect::<Vec<_>>();
                ensure!(existing.is_empty() || (existing.len() == 1 && existing[0].bytes == bytes),
                    "EXLR8 vision owner Spark{rank} has inconsistent {group} charges");
                if existing.is_empty() {
                    device.items.push(Item::new(category, group, "bundled encoder", bytes, basis));
                }
            }
        }
    }
    Ok(())
}

fn number(config: &Value, key: &str) -> Result<usize> {
    Ok(usize::try_from(config[key].as_u64().with_context(|| format!("EXLR8 missing {key}"))?)?)
}

fn served_routed_layers(input: &residency::MetadataInput, layers: &[usize]) -> Result<()> {
    let config = input.config.get("text_config").unwrap_or(&input.config);
    let first = number(config, "first_k_dense_replace")?;
    let end = number(config, "num_hidden_layers")?;
    ensure!(layers.iter().all(|&layer| (first..end).contains(&layer))
        && layers.windows(2).all(|pair| pair[0] < pair[1]),
        "EXLR8 target routed layers must be ordered backbone layers, excluding MTP");
    Ok(())
}

/// Format-level native costs. Router ownership is a family fact, not part of an expert arena.
pub fn routed_expert_costs(input: &residency::MetadataInput, layers: &[usize])
    -> Result<Vec<cuteafd_loader_placement::placement::ExpertCost>> {
    use cuteafd_loader_placement::{placement::Bytes2, placement::ExpertCost};
    use residency::ExpertSet;
    served_routed_layers(input, layers)?;
    layers.iter().map(|&layer| {
        let resident = |world, rank| -> Result<Bytes2> {
            Ok(Bytes2 { resident: u64::try_from(input.resident_bytes(layer, world, rank, ExpertSet::Routed)?)?,
                staging: 0 })
        };
        Ok(ExpertCost { whole: resident(1, 0)?, half: [resident(2, 0)?, resident(2, 1)?],
            tp2: true, whole_supported: true, spark_ok: true })
    }).collect()
}

/// Shared-expert arenas summed once per admitted target rank; never include native MTP.
pub fn shared_expert_resident(input: &residency::MetadataInput, layers: &[usize], world: usize) -> Result<Vec<u64>> {
    served_routed_layers(input, layers)?;
    ensure!(matches!(world, 1 | 2), "EXLR8 shared experts require one/two target ranks");
    (0..world).map(|rank| layers.iter().try_fold(0u64, |sum, &layer| {
        let bytes = u64::try_from(input.resident_bytes(layer, world, rank, residency::ExpertSet::Shared)?)?;
        sum.checked_add(bytes).context("EXLR8 shared residency overflow")
    })).collect()
}

/// Physical native residency for precisely the admitted Spark suffix.
pub fn spark_resident_bytes(snapshot: &Path, selected: &str, layers: &[usize], world: usize) -> Result<Vec<u64>> {
    if layers.is_empty() {
        ensure!(world == 0, "EXLR8 empty Spark suffix must select zero ranks");
        return Ok(Vec::new());
    }
    spark_resident_bytes_of(&residency::MetadataInput::open(snapshot, selected)?, layers, world)
}

pub fn spark_resident_bytes_of(input: &residency::MetadataInput, layers: &[usize], world: usize) -> Result<Vec<u64>> {
    if layers.is_empty() {
        ensure!(world == 0, "EXLR8 empty Spark suffix must select zero ranks");
        return Ok(Vec::new());
    }
    let config = input.config.get("text_config").unwrap_or(&input.config);
    let extent = usize::try_from(config["num_hidden_layers"].as_u64().context("EXLR8 layer extent missing")?)?;
    let first = usize::try_from(config["first_k_dense_replace"].as_u64().context("EXLR8 routed layer start missing")?)?;
    ensure!((1..=8).contains(&world) && layers.first().is_some_and(|&layer| layer >= first)
        && layers.last().copied() == extent.checked_sub(1)
        && layers.windows(2).all(|pair| pair[0] + 1 == pair[1]), "EXLR8 selected Spark suffix/rank geometry");
    (0..world).map(|rank| layers.iter().try_fold(0u64, |sum, &layer| {
        let bytes = input.resident_bytes(layer, world, rank, residency::ExpertSet::Routed)? as u64;
        sum.checked_add(bytes).context("EXLR8 Spark suffix residency overflow")
    })).collect()
}

