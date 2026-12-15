//! GLM 5.3 Flash FP8 prefill route reporting, moved from `plan::fp8_prefill`.
use crate::{families::glm5_flash::core::CoreInventory, families::glm5_flash::core_admission::fp8_projection_name, families::glm5_flash::core_admission::fp8_projection_prefix, families::glm5_flash::GlmNextAttention, families::glm5_flash::GlmNextConfig};
use cuteafd_loader_placement::family_options::GlmfRepresentation;
use cuteafd_loader_placement::plan::Checkpoint;
use cuteafd_loader_plan::{plan::fp8_prefill::resolve, plan::fp8_prefill::Group, plan::fp8_prefill::Policy, plan::fp8_prefill::Resolution};

/// Report the effective Flash groups using its admitted native stage inventory and
/// the same fused-program scratch metadata that admission consumes.
pub fn flash_report(
    checkpoint: &Checkpoint,
    cfg: &GlmNextConfig,
    policy: &Policy,
    groups: &[Group],
    manifest: Option<&serde_json::Value>,
    ranks: usize,
    representation: GlmfRepresentation,
) -> anyhow::Result<Vec<Resolution>> {
    let core = CoreInventory::from_checkpoint(cfg, checkpoint)?;
    let has = |name: &str| {
        manifest
            .and_then(|m| m["programs"].as_array())
            .is_some_and(|programs| programs.iter().any(|program| program["name"] == name))
    };
    let group_of = |name: &str| -> Option<&str> {
        let rest = name.strip_prefix("model.language_model.layers.")?;
        let (layer, leaf) = rest.split_once('.')?;
        let layer = layer.parse::<usize>().ok()?;
        if layer >= cfg.layers {
            return None;
        }
        if leaf.starts_with("mlp.shared_experts.") || cfg.dense[layer] && leaf.starts_with("mlp.") {
            return Some("ffn");
        }
        if !leaf.starts_with("self_attn.") {
            return None;
        }
        Some(if cfg.attention[layer] == GlmNextAttention::Kda {
            if leaf.starts_with("self_attn.o_proj.") {
                "kda-o"
            } else {
                "kda-in"
            }
        } else {
            "mla"
        })
    };
    let mut result = Vec::new();
    for &group in groups.iter().filter(|group| group.name != "experts") {
        let resident = checkpoint.tensors.iter().any(|tensor| {
            tensor.meta.name.ends_with(".weight")
                && group_of(&tensor.meta.name) == Some(group.name)
                && (tensor.meta.dtype == cuteafd_core::DType::F8E4M3
                    || checkpoint.converts_to_fp8(&tensor.meta.name))
        }) || representation.kda_fp8 && matches!(group.name, "kda-in" | "kda-o");
        let mut available = true;
        let mut native = false;
        for layer in 0..cfg.layers {
            for rank in 0..ranks {
                for (name, layout) in core
                    .layer_native(cfg, layer, ranks, None)?[rank]
                    .iter()
                    .filter(|(_, layout)| layout.fp8)
                {
                    let full = format!("model.language_model.layers.{layer}.{name}.weight");
                    if group_of(&full) != Some(group.name) {
                        continue;
                    }
                    native = true;
                    available &= has(&fp8_projection_name(
                        fp8_projection_prefix(layout),
                        layout.shape,
                        4096,
                    ));
                }
            }
        }
        if !native {
            let prefix = if ranks == 2 { "glmf2" } else { "glmf" };
            available = match group.name {
                "mla" => {
                    has(&format!("{prefix}_mla_producer_m4096"))
                        && has(&format!("{prefix}_o_m4096"))
                }
                "ffn" => [cfg.moe_intermediate, cfg.dense_intermediate]
                    .into_iter()
                    .all(|inter| has(&format!("{prefix}_ffn_i{}_m4096", inter / ranks))),
                "kda-in" | "kda-o" => has(&format!("{prefix}_kda_w8_m4096")),
                _ => false,
            };
        }
        result.push(resolve(
            policy,
            group,
            resident,
            available,
            Some(if native {
                "selected native core: prefill stage scratch"
            } else {
                "steps: prefill program scratch"
            }),
        ));
    }
    Ok(result)
}
