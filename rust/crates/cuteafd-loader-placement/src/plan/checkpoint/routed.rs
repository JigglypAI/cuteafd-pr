//! Routed arithmetic belongs to the selected core view, independent of its HF envelope.
use super::{CoreView, mc::Manifest};
use anyhow::{Result, ensure};
use serde_json::Value;
use std::collections::BTreeMap;

pub(super) const PMUL_FEATURE: &str = "exlr8-pmul1x-f16-k1p5";
const NAMESPACE: &str = "language_model.model.layers.{layer}.block_sparse_moe.experts.exlr8.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exlr8Codec {
    E4m3V2,
    Pmul1xF16K1p5,
}

pub(super) fn select(
    config: &Value,
    mode: CoreView,
    manifest: Option<&Manifest>,
) -> Result<Option<Exlr8Codec>> {
    let feature = manifest.is_some_and(|mc| mc.required_features.iter().any(|f| f == PMUL_FEATURE));
    let declared = |q: &Value| {
        q["checkpoint_format"] == "exlr8-v4"
            || q["format"] == "exlr8-v4"
            || q.get("routed_experts").is_some_and(|r| {
                r["format"] == "exlr8-v4" || r["codebook"] == "pmul1x-f16" || r["width"] == "k1p5"
            })
    };
    let declarations = [
        config.get("quantization_config"),
        config.pointer("/text_config/quantization_config"),
    ];
    let marked = declarations.iter().flatten().any(|q| declared(q));
    if !feature && !marked {
        return Ok(None);
    }
    ensure!(
        feature && marked,
        "EXLR8-v4 requires agreement between {PMUL_FEATURE} and selected quantization_config.routed_experts"
    );
    let core_bits = match mode {
        CoreView::Original | CoreView::Fp8Compact => 16,
        CoreView::K6Compact => 6,
        CoreView::K8Compact => 8,
    };
    for q in declarations.into_iter().flatten() {
        let routed = &q["routed_experts"];
        ensure!(
            q["quant_method"] == "exlr8"
                && q["checkpoint_format"] == "exlr8-v4"
                && q["format"] == "exlr8-v4"
                && q.get("bits").is_none_or(|bits| bits == &routed["bits"])
                && routed["format"] == "exlr8-v4"
                && routed["bits"].as_f64() == Some(1.5)
                && routed["width"] == "k1p5"
                && routed["codebook"] == "pmul1x-f16"
                && routed["layout"] == "native-unit"
                && routed["tensor_namespace"] == NAMESPACE,
            "unsupported EXLR8-v4 routed codec, width, or layout in selected config"
        );
        let core = &q["core_quantization"];
        ensure!(
            q["core_bits"].as_u64() == Some(core_bits)
                && (if core_bits == 16 {
                    core["format"] == "bf16"
                } else {
                    core["format"] == "exl3"
                        && core["bits"].as_u64() == Some(core_bits)
                        && core["codebook"] == "mcg"
                }),
            "EXLR8-v4 core declaration disagrees with selected view {mode}"
        );
    }
    require_kimi_k31_release_geometry(config, "PMUL1x K1.5 requires the Kimi K3.1 architecture")?;
    Ok(Some(Exlr8Codec::Pmul1xF16K1p5))
}

/// Config-only Kimi K3.1 release geometry validation for PMUL1x / EXLR8-v4 views
/// without depending on Layer-2 `cuteafd-loader-kimi-k3`.
pub(super) fn require_kimi_k31_release_geometry(root: &Value, non_k31_msg: &str) -> Result<()> {
    use anyhow::Context;
    let v = root.get("text_config").filter(|v| v.is_object()).unwrap_or(root);
    ensure!(
        v["model_type"] == "kimi_linear",
        "Kimi K3 requires text_config.model_type=kimi_linear, found {}",
        v["model_type"]
    );
    let int = |obj: &Value, key: &str| -> Result<usize> {
        let n = obj[key].as_u64().with_context(|| format!("Kimi K3 config lacks {key}"))?;
        ensure!(n > 0 && n <= 1 << 24, "invalid Kimi K3 {key}: {n}");
        Ok(n as usize)
    };
    let float = |obj: &Value, key: &str| -> Result<f64> {
        obj[key].as_f64().filter(|x| x.is_finite()).with_context(|| format!("Kimi K3 config lacks {key}"))
    };
    let layers = int(v, "num_hidden_layers")?;
    ensure!(layers == 93, "unsupported Kimi K3 num_hidden_layers: {layers}, the release geometry is 93");
    let linear = &v["linear_attn_config"];
    ensure!(linear.is_object(), "Kimi K3 config lacks linear_attn_config");
    let mut seen = vec![false; layers];
    for key in ["kda_layers", "full_attn_layers"] {
        let list = linear[key].as_array().with_context(|| format!("Kimi K3 linear_attn_config lacks {key}"))?;
        for x in list {
            let layer = x.as_u64().with_context(|| format!("invalid {key} entry {x}"))? as usize;
            ensure!((1..=layers).contains(&layer), "{key} entry {layer} outside 1..={layers} (the list is 1-based)");
            ensure!(!seen[layer - 1], "layer {layer} (1-based) is listed twice in linear_attn_config");
            seen[layer - 1] = true;
        }
    }
    ensure!(seen.iter().all(|&ok| ok), "Kimi K3 linear_attn_config does not cover every layer");
    let k31 = root["model_type"] == "kimi_k31"
        || root["architectures"]
            .as_array()
            .is_some_and(|names| names.iter().any(|name| name == "KimiK31ForConditionalGeneration"));
    ensure!(k31 || v.get("dsa_config").is_some(), "{non_k31_msg}");
    let index = &v["dsa_config"];
    ensure!(index.is_object(), "Kimi K3.1 requires dsa_config");
    ensure!(index["dsa_layers"] == linear["full_attn_layers"],
        "Kimi K3.1 dsa_layers must equal the 1-based full_attn_layers schedule");
    ensure!(index["index_rope_dim"].as_u64() == Some(0)
        && index["index_k_norm_type"] == "layernorm"
        && index["index_topk_freq"].as_u64() == Some(1)
        && index["index_skip_topk_offset"].as_u64() == Some(1),
        "unsupported Kimi K3.1 DSA semantics");
    ensure!((int(index, "index_num_heads")?, int(index, "index_head_dim")?, int(index, "index_topk")?) == (32, 128, 2048),
        "unsupported Kimi K3.1 indexer geometry");
    let first_k = v["first_k_dense_replace"].as_u64().unwrap_or(0) as usize;
    let freq = v["moe_layer_freq"].as_u64().unwrap_or(1) as usize;
    ensure!(first_k == 1 && freq == 1, "Kimi K3 release has exactly layer 0 dense");
    ensure!(v["hidden_act"] == "situ"
        && v["mla_use_nope"].as_bool() == Some(true)
        && v["mla_use_output_gate"].as_bool() == Some(true)
        && linear["use_full_rank_gate"].as_bool() == Some(true)
        && v["moe_router_activation_func"] == "sigmoid"
        && v["moe_renormalize"].as_bool() == Some(true)
        && v["topk_method"].as_str().unwrap_or("noaux_tc") == "noaux_tc"
        && v["latent_moe_use_norm"].as_bool() == Some(true)
        && v["num_nextn_predict_layers"].as_u64().unwrap_or(0) == 0,
        "unsupported Kimi K3 release semantics");
    let num_expert_group = cuteafd_loader_io::shared::router::parse_optional_router_group(v, "Kimi K3", "num_expert_group")?;
    let topk_group = cuteafd_loader_io::shared::router::parse_optional_router_group(v, "Kimi K3", "topk_group")?;
    ensure!(num_expert_group == 1 && topk_group == 1, "Kimi K3 routing has one expert group");
    for (obj, key, wanted) in [
        (v, "hidden_size", 7168), (v, "vocab_size", 163840), (v, "intermediate_size", 33792),
        (v, "num_experts", 896), (v, "num_experts_per_token", 16), (v, "moe_intermediate_size", 3072),
        (v, "routed_expert_hidden_size", 3584), (v, "attn_res_block_size", 12),
        (linear, "num_heads", 96), (linear, "head_dim", 128), (linear, "short_conv_kernel_size", 4),
        (v, "num_attention_heads", 96), (v, "num_key_value_heads", 96),
        (v, "q_lora_rank", 1536), (v, "kv_lora_rank", 512),
        (v, "qk_nope_head_dim", 128), (v, "qk_rope_head_dim", 64), (v, "v_head_dim", 128),
    ] {
        let actual = int(obj, key)?;
        ensure!(actual == wanted, "unsupported Kimi K3 {key}: {actual}, the release geometry is {wanted}");
    }
    ensure!(v["num_shared_experts"].as_u64().unwrap_or(0) == 2, "unsupported Kimi K3 num_shared_experts");
    ensure!(float(linear, "gate_lower_bound")? == -5.0, "unsupported KDA gate lower bound");
    ensure!(float(v, "routed_scaling_factor")? == 1.0, "unsupported routed_scaling_factor");
    ensure!(float(v, "activation_situ_beta")? == 4.0 && float(v, "activation_situ_linear_beta")? == 25.0,
        "unsupported Situ betas");
    ensure!(float(v, "rms_norm_eps")? > 0.0, "Kimi normalization epsilon must be positive");
    ensure!(v["tie_word_embeddings"].as_bool() != Some(true) && root["tie_word_embeddings"].as_bool() != Some(true),
        "Kimi K3 is untied (tie_word_embeddings=false)");
    Ok(())
}

pub(super) fn check_index(codec: Option<Exlr8Codec>, map: &BTreeMap<String, String>) -> Result<()> {
    if codec == Some(Exlr8Codec::Pmul1xF16K1p5) {
        return crate::plan::exlr8::pmul1x::validate_mapping(map);
    }
    ensure!(
        !map.iter().any(
            |(name, shard)| name.contains(".block_sparse_moe.experts.exlr8.")
                || shard.starts_with("pmul1x-k1p5-layer-")
        ),
        "unmarked EXLR8-v4 routed index"
    );
    Ok(())
}
