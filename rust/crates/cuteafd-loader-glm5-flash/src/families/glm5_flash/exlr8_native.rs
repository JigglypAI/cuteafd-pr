//! GLM 5.3 Flash EXLR8 native stage and routed workspace admission.
use crate::{families::glm5_flash::core_admission::route_stage_names, families::glm5_flash::core_admission::CoreStageLayout, families::glm5_flash::GlmNextConfig};
use cuteafd_loader_placement::{plan::exlr8::dense::programs::select_manifest, plan::exlr8::dense::scratch::LinearScratchLayout, plan::exlr8::dense::DensePlan, plan::exlr8::native::DenseFacts, plan::exlr8::residency::ExpertSet, plan::exlr8::residency::MetadataInput, plan::exlr8::routed_workspace, plan::exlr8::shared_workspace, plan::exlr8::workspace::program_spec, plan::exlr8::PrefillActivations};
use cuteafd_loader_placement::serving_capacity::GlmfIndexCache;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::exlr8::KernelFamily;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlashStageLayout {
    pub extents: BTreeMap<&'static str, usize>,
}

impl FlashStageLayout {
    pub fn new(
        cfg: &GlmNextConfig,
        rows: usize,
        ranks: usize,
        owned_mla: bool,
        auxiliary_width: usize,
        scratch: usize,
    ) -> Result<Self> {
        let mut extents = CoreStageLayout::new(cfg, rows, ranks, owned_mla, scratch)?.extents;
        let width = cfg
            .kda_heads
            .checked_mul(cfg.kda_head_dim)
            .context("native KDA width overflow")?
            / ranks;
        let bytes = |n: usize| {
            rows.checked_mul(n)
                .and_then(|n| n.checked_mul(2))
                .context("native KDA stage overflow")
        };
        extents.insert("decay", bytes(width)?.max(256));
        extents.insert("output_gate", bytes(width)?.max(256));
        extents.insert("beta", bytes(cfg.kda_heads / ranks)?.max(256));
        extents.insert("aux", bytes(auxiliary_width)?.max(256));
        extents.insert(
            "index_query",
            bytes(cuteafd_ffi::projected_index::HEADS * 128)?.max(256),
        );
        extents.insert(
            "index_packed",
            bytes(256 + cuteafd_ffi::projected_index::HEADS)?.max(256),
        );
        Ok(Self { extents })
    }

    pub fn bytes(&self) -> Result<usize> {
        self.extents.values().try_fold(0usize, |sum, &bytes| {
            sum.checked_add(bytes)
                .context("native Flash stage sum overflow")
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlashRankLayout {
    pub linear: [LinearScratchLayout; 2],
    pub stages: [FlashStageLayout; 2],
    pub shared_workspace: u64,
}

impl FlashRankLayout {
    pub fn bytes(&self) -> Result<u64> {
        let mut bytes = self.shared_workspace;
        for layout in &self.linear {
            bytes = bytes
                .checked_add(layout.bytes()? as u64)
                .context("native Flash linear total")?;
        }
        for layout in &self.stages {
            bytes = bytes
                .checked_add(layout.bytes()? as u64)
                .context("native Flash stage total")?;
        }
        Ok(bytes)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlashCharges {
    pub ranks: Vec<FlashRankLayout>,
    pub programs: BTreeSet<String>,
}

impl FlashCharges {
    #[allow(clippy::too_many_arguments)]
    pub fn from_manifest(
        facts: &DenseFacts,
        cfg: &GlmNextConfig,
        whole_mla: &BTreeMap<usize, usize>,
        rows: usize,
        waves: usize,
        decode: usize,
        index_cache: GlmfIndexCache,
        manifest: &Value,
    ) -> Result<Self> {
        ensure!(
            facts.layers == cfg.layers && (1..=4).contains(&waves) && matches!(decode, 64 | 128),
            "native Flash execution geometry"
        );
        let ranks = facts.shared_bytes.len();
        ensure!(
            ranks == 1 || decode == 64,
            "native Flash split requires decode capacity 64"
        );
        let backbone = facts.selection.backbone(&facts.records, cfg.layers)?;
        let plans = (0..ranks)
            .map(|rank| DensePlan::for_rank_owned(&backbone, ranks, rank, whole_mla))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let owned = !whole_mla.is_empty();
        let auxiliary_width = backbone
            .iter()
            .filter(|record| {
                record.tensor.ends_with(".self_attn.f_a_proj.weight")
                    || record.tensor.ends_with(".self_attn.g_a_proj.weight")
            })
            .map(|record| record.shape[0])
            .max()
            .context("native Flash low-rank KDA projections missing")?;
        let mut programs = BTreeSet::new();
        let mut stage_scratch = [0; 2];
        let entries = manifest["programs"]
            .as_array()
            .context("native Flash manifest programs")?;
        for (index, is_decode) in [true, false].into_iter().enumerate() {
            for name in route_stage_names(cfg, ranks, owned, is_decode, decode) {
                let name = name
                    .replace("_kda_core_", "_kda_projected_")
                    .replace("_absorb_m", "_absorb_fp8_m")
                    .replace("_values_m", "_values_fp8_m");
                let spec = program_spec(manifest, &name)?;
                let entry = entries
                    .iter()
                    .find(|e| e["name"] == name)
                    .context("native Flash stage entry")?;
                if name.contains("_kda_projected_") {
                    cuteafd_ffi::projected_kda::validate_entry(&spec, entry)?;
                } else if name.contains("_absorb_fp8_") || name.contains("_values_fp8_") {
                    cuteafd_ffi::glm_stage::validate_entry(&spec, entry)?;
                }
                stage_scratch[index] = stage_scratch[index]
                    .max(usize::try_from(spec.scratch.get("scratch").copied().unwrap_or(0))?);
                programs.insert(name);
            }
            let prefix = if ranks == 1 {
                "glmf_stage"
            } else {
                "glmf2_stage"
            };
            let capacities = if !is_decode {
                vec![4096]
            } else if decode == 128 {
                vec![64, 128]
            } else {
                vec![64]
            };
            for capacity in capacities {
                let (name, scratch) = flash_index_stage(manifest, prefix, capacity, index_cache)?;
                stage_scratch[index] = stage_scratch[index].max(scratch);
                programs.insert(name);
            }
        }
        let shared = shared_workspace(manifest, KernelFamily::GlmFlash)?;
        let mut layouts = Vec::new();
        for plan in &plans {
            programs.extend(select_manifest(
                manifest,
                &facts.selection,
                &backbone,
                cfg.layers,
                plan,
                false,
            )?);
            layouts.push(FlashRankLayout {
                linear: [
                    LinearScratchLayout::from_manifest(
                        manifest,
                        &facts.selection,
                        &backbone,
                        cfg.layers,
                        plan,
                        decode,
                        false,
                    )?,
                    LinearScratchLayout::from_manifest(
                        manifest,
                        &facts.selection,
                        &backbone,
                        cfg.layers,
                        plan,
                        rows,
                        false,
                    )?,
                ],
                stages: [
                    FlashStageLayout::new(cfg, decode, ranks, owned, auxiliary_width, stage_scratch[0])?,
                    FlashStageLayout::new(cfg, rows, ranks, owned, auxiliary_width, stage_scratch[1])?,
                ],
                shared_workspace: shared,
            });
        }
        Ok(Self {
            ranks: layouts,
            programs,
        })
    }

    pub fn bytes(&self) -> Result<Vec<u64>> {
        self.ranks.iter().map(FlashRankLayout::bytes).collect()
    }
}

pub fn flash_index_stage(
    manifest: &Value,
    prefix: &str,
    capacity: usize,
    cache: GlmfIndexCache,
) -> Result<(String, usize)> {
    let kind = match cache {
        GlmfIndexCache::Compact => "c",
        GlmfIndexCache::Keys => "keys",
    };
    let name = format!("{prefix}_index_projected_{kind}_m{capacity}");
    let spec = program_spec(manifest, &name)?;
    let entry = manifest["programs"]
        .as_array()
        .context("native Flash programs")?
        .iter()
        .find(|entry| entry["name"] == name)
        .context("native Flash index stage entry")?;
    let scratch = match cache {
        GlmfIndexCache::Compact => cuteafd_ffi::projected_index::validate_entry(&spec, entry)?.scratch,
        GlmfIndexCache::Keys => {
            cuteafd_ffi::projected_index::validate_keys_entry(&spec, entry)?;
            0
        }
    };
    Ok((name, scratch))
}

/// Both ranks execute one stream-serialized routed arena; pair lane payloads are separate.
pub fn flash_routed_workspace(
    metadata: &MetadataInput,
    cfg: &GlmNextConfig,
    manifest: &Value,
    ranks: usize,
    rows: u64,
) -> Result<u64> {
    let first = cfg
        .dense
        .iter()
        .position(|&dense| !dense)
        .context("Flash routed suffix")?;
    let mut units = 0;
    for layer in first..cfg.layers {
        for rank in 0..ranks {
            units = units.max(metadata.admission_geometry(layer, ranks, rank, ExpertSet::Routed)?.1);
        }
    }
    routed_workspace(manifest, KernelFamily::GlmFlash, rows, units, PrefillActivations::A16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::plan::exlr8::ExecutionVariant;
    use serde_json::json;

    fn flash_entry(variant: ExecutionVariant) -> Value {
        let prefill = variant == ExecutionVariant::Prefill;
        let grouped = matches!(
            variant,
            ExecutionVariant::DecodeGrouped | ExecutionVariant::Prefill | ExecutionVariant::Segments
        );
        let (rows, groups) = if prefill { (4096u64, 4096u64) } else { (64, 512) };
        let mut pointers = vec![
            "x", "pointers", "bits", "group_expert", "route_slots", "route_group_lane",
            "route_weights", "fc1", "intermediate", "fc2", "signs_out", "output", "group_count",
        ];
        if grouped {
            pointers.extend(["unit_count", "unit_map"]);
        }
        let mut value = json!({
            "name": variant.program(KernelFamily::GlmFlash, PrefillActivations::A16),
            "capacity_rows": rows,
            "pointers": pointers.iter().map(|name| json!({"name": name})).collect::<Vec<_>>(),
            "scalars": (0..if grouped { 4 } else { 2 }).map(|_| json!({"type": "int32"})).collect::<Vec<_>>(),
            "geometry": {
                "abi_version": 3,
                "hidden": 4096,
                "units": 16,
                "top_k": 8,
                "max_groups": groups,
                "max_rows": rows,
                "group_rows": 16,
                "split_k_blocks": 8,
                "fc1_splits": 4,
                "ctas_per_sm": 4,
                "swiglu_limit": 10.0
            },
            "scratch_bytes_at_capacity": {
                "fc1": groups * 16 * 2 * 4 * 16 * 128 * 4,
                "intermediate": groups * 16 * 16 * 128 * 2,
                "fc2": groups * 16 * 4096 * 4
            }
        });
        if variant == ExecutionVariant::DecodeCompact {
            value["geometry"].as_object_mut().unwrap().remove("group_rows");
            value["geometry"]["serving_variant"] = json!("k1_k23_coalesced");
        }
        if variant == ExecutionVariant::DecodeGrouped {
            value["geometry"]["fc2_partials"] = json!("f32");
        }
        value
    }

    #[test]
    fn flash_workspace_reuses_validated_census_without_rebuilding_loads() -> Result<()> {
        use crate::plan::testing;
        let mut cfg = GlmNextConfig::from_hf(&testing::glm5_flash_config(4))?;
        cfg.dense = vec![true, true, true, false];
        let entries = [
            ExecutionVariant::DecodeCompact,
            ExecutionVariant::DecodeGrouped,
            ExecutionVariant::Prefill,
        ]
        .map(flash_entry);
        let programs = json!({"programs": entries});
        for padded in [false, true] {
            let root = tempfile::tempdir()?;
            testing::exlr8::fixture(root.path(), padded);
            let metadata = MetadataInput::open(root.path(), "mixed")?;
            let mut expected = Vec::new();
            for ranks in 1..=8 {
                let units = (0..ranks)
                    .map(|rank| {
                        metadata
                            .plan(3, ranks, rank, ExpertSet::Routed)
                            .map(|plan| plan.compact_unit_limit())
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?
                    .into_iter()
                    .max()
                    .unwrap();
                for rows in [1, 64, 65, 2752, 4096] {
                    let bytes =
                        routed_workspace(&programs, KernelFamily::GlmFlash, rows, units, PrefillActivations::A16)?;
                    assert_eq!(flash_routed_workspace(&metadata, &cfg, &programs, ranks, rows)?, bytes);
                    expected.push((ranks, rows, bytes));
                }
            }
            let path = root.path().join("experts/exlr8-layer-003.k2.safetensors");
            std::fs::OpenOptions::new().write(true).open(path)?.set_len(8)?;
            for (ranks, rows, bytes) in expected {
                assert_eq!(flash_routed_workspace(&metadata, &cfg, &programs, ranks, rows)?, bytes);
            }
            assert!(metadata.plan(3, 2, 0, ExpertSet::Routed).is_err());
            let fresh = MetadataInput::open(root.path(), "mixed")?;
            assert!(flash_routed_workspace(&fresh, &cfg, &programs, 2, 4096).is_err());
            assert!(flash_routed_workspace(&metadata, &cfg, &programs, 9, 4096).is_err());
        }
        Ok(())
    }
}
