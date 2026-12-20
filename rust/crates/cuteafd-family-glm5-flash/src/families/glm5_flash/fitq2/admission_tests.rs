//! Native expert geometry, one routed layer and sparse extents only. No weight reads.
use super::*;
use cuteafd_loader_glm5_flash::{
    families::glm5_flash::GlmNextConfig, placement::families::glm5_flash::fixture::inputs,
};
use cuteafd_loader_io::formats::fitq2::fixture::{FixtureLinearSpec, generate_sparse_checkpoint};
use cuteafd_loader_placement::{placement::inventory, plan::checkpoint::CoreView};
use serde_json::json;
use std::path::Path;

fn checkpoint(dir: &Path) -> Result<()> {
    let mut linears = vec![FixtureLinearSpec {
        record_name: "lm_head.weight".into(),
        layer: -1,
        role: "proj".into(),
        shape: [8192, 4096],
        code: "fq6".into(),
        sign_in: "hidden".into(),
        shard: 0,
    }];
    for expert in 0..288 {
        for (leaf, shape, sign) in [
            ("gate_proj", [2048, 4096], "hidden"),
            ("up_proj", [2048, 4096], "hidden"),
            ("down_proj", [4096, 2048], "intermediate"),
        ] {
            linears.push(FixtureLinearSpec {
                record_name: format!("model.layers.44.mlp.experts.{expert}.{leaf}.weight"),
                layer: 44,
                role: "proj".into(),
                shape,
                code: if expert % 2 == 0 { "fq2" } else { "fq3" }.into(),
                sign_in: sign.into(),
                shard: 0,
            });
        }
    }
    let mut tensors = Vec::new();
    for layer in 0..44 {
        for (leaf, dtype, shape) in [
            ("f_a_proj.weight", "BF16", vec![128, 4096]),
            ("g_a_proj.weight", "BF16", vec![128, 4096]),
            ("b_proj.weight", "BF16", vec![16, 4096]),
            ("f_b_proj.weight", "BF16", vec![2048, 128]),
            ("g_b_proj.weight", "BF16", vec![2048, 128]),
            ("q_conv1d.weight", "BF16", vec![2048, 1, 4]),
            ("k_conv1d.weight", "BF16", vec![2048, 1, 4]),
            ("v_conv1d.weight", "BF16", vec![2048, 1, 4]),
            ("dt_bias", "F32", vec![2048]),
            ("A_log", "F32", vec![16]),
            ("o_norm.weight", "BF16", vec![128]),
        ] {
            tensors.push((
                format!("model.language_model.layers.{layer}.self_attn.{leaf}"),
                dtype,
                shape,
                layer,
            ));
        }
    }
    for (leaf, shape) in [
        ("q_a_layernorm.weight", vec![256]),
        ("kv_a_layernorm.weight", vec![512]),
        ("kv_b_proj.weight", vec![512, 512]),
        ("indexer.wq_b.weight", vec![256, 256]),
        ("indexer.wk.weight", vec![128, 4096]),
        ("indexer.weights_proj.weight", vec![2, 4096]),
        ("indexer.index_kpool_compress_gate", vec![128, 4096]),
        ("indexer.k_norm.weight", vec![128]),
        ("indexer.k_norm.bias", vec![128]),
        ("indexer.index_kpool_compress_ape", vec![4, 128]),
    ] {
        tensors.push((
            format!("model.language_model.layers.44.self_attn.{leaf}"),
            "BF16",
            shape,
            44,
        ));
    }
    let mut exact: Vec<_> = tensors
        .iter()
        .map(|(name, dtype, shape, layer)| {
            (name.as_str(), *dtype, shape.clone(), *layer, "native", 0)
        })
        .collect();
    exact.push((
        "model.language_model.embed_tokens.weight",
        "BF16",
        vec![8192, 4096],
        -1,
        "embedding",
        0,
    ));
    generate_sparse_checkpoint(
        dir,
        1,
        45,
        Some(Some(128)),
        &[("hidden", 4096, 44, 0), ("intermediate", 2048, 44, 0)],
        &linears,
        &exact,
    );
    let path = dir.join("config.json");
    let generated: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let mut attention = vec!["linear_attention"; 44];
    attention.push("deepseek_sparse_attention");
    let config = json!({
        "model_type":"glm5_next","quantization_config":generated["quantization_config"],
        "num_hidden_layers":45,"first_k_dense_replace":44,"layer_types":attention,
        "hidden_size":4096,"vocab_size":8192,"intermediate_size":2048,"n_routed_experts":288,
        "num_experts_per_tok":8,"moe_intermediate_size":2048,"swiglu_limit":10.0,
        "hc_mult":4,"mla_use_nope":true,"num_attention_heads":2,"q_lora_rank":256,
        "kv_lora_rank":512,"qk_nope_head_dim":128,"v_head_dim":128,"index_topk":64,
        "index_head_dim":128,"index_n_heads":2,"index_kpool":4,
        "linear_attn_config":{"num_heads":16,"head_dim":128,"short_conv_kernel_size":4,"gate_lower_bound":-5.0}
    });
    std::fs::write(path, serde_json::to_vec(&config)?)?;
    Ok(())
}

#[test]
#[ignore = "requires the native GLM Flash C6 Q2/Q3 coordinator package"]
fn glmf_fitq2_admit_local() -> Result<()> {
    let root = std::path::PathBuf::from(std::env::var("CUTEAFD_TEST_GLMF_FITQ2_PACKAGE")?);
    let dir = tempfile::tempdir()?;
    checkpoint(dir.path())?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let cfg = GlmNextConfig::from_hf(&view.config()?)?;
    for tp in [1, 2] {
        let package = root.join(format!("rtx-tp{tp}"));
        for policy in [Policy::Exact, Policy::Int8] {
            let mut input = inputs(&cfg, tp, inventory::PRO_TOTAL_BYTES);
            input.spark_ranks = 0;
            input.prefill_lanes = 1;
            input.prefill_rows = 1024;
            input.drafter_bytes = 0;
            input.drafter_weights.0 = 0;
            input.expert_workspace = 0;
            input.tp2_workspace = [0; 2];
            let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
            let (admitted, plans) =
                admit_local(&view, input, 188, &[3, 1][..tp], &package, policy, process)?;
            let workspace = admitted.fitq2_workspace.unwrap();
            assert_eq!(workspace.rows, 1024);
            assert_eq!(workspace.policy, policy);
            // Independently retain the five C6 specializations and sum physical
            // owners from the binding layout, excluding aliases.
            use cuteafd_loader_placement::serving_capacity::{Exl3Epilogue, Exl3WorkspaceLayout};
            let manifests = [1, 80, 128, 256, 1024].map(|rows| {
                let suffix = if policy == Policy::Int8 && rows > 128 {
                    "-a8"
                } else {
                    ""
                };
                let file = package.join(format!("m{rows}{suffix}/v41_exl3.json"));
                serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap()
            });
            let layout = Exl3WorkspaceLayout::from_manifests(&manifests, true, Exl3Epilogue::Sum)?;
            let scratch = layout
                .owners
                .iter()
                .map(|owner| owner.bytes as usize)
                .sum::<usize>();
            assert_eq!(workspace.requests, [scratch, 1024 * 4096 * 4]);
            assert_eq!(plans.len(), tp);
            eprintln!("TP{tp} {policy:?} {workspace:?}");
            let facts = &admitted.solved.facts;
            let charges: Vec<_> = facts
                .allocations
                .iter()
                .filter(|a| a.group == "FITQ RTX workspace")
                .collect();
            assert_eq!(charges.len(), tp);
            for charge in charges {
                assert_eq!(
                    charge.bytes,
                    workspace.requests.iter().sum::<usize>() as u64
                );
                let requests: Vec<_> = facts
                    .allocation_granularity
                    .iter()
                    .flat_map(|tail| &tail.backings)
                    .filter(|b| b.backing == charge.id)
                    .flat_map(|b| b.requests.iter().copied())
                    .collect();
                assert_eq!(requests, workspace.requests.map(|n| n as u64));
            }
        }
    }
    Ok(())
}
