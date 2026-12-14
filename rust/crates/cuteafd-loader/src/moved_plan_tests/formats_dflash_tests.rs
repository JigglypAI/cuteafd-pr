use cuteafd_core::MlaKvLayout;
    fn config() -> serde_json::Value {
        json!({"architectures":["DFlash2DraftModel"], "hidden_size":7168,
            "intermediate_size":14336, "num_hidden_layers":5, "num_attention_heads":64,
            "num_key_value_heads":64, "q_lora_rank":1536, "kv_lora_rank":512,
            "qk_nope_head_dim":128, "qk_rope_head_dim":64, "v_head_dim":128,
            "rms_norm_eps":1e-5, "vocab_size":163840, "draft_vocab_size":163840,
            "max_position_embeddings":1048576, "num_target_layers":93,
            "layer_types":["sliding_attention","sliding_attention","sliding_attention",
                "sliding_attention","full_attention"], "sliding_window":4096,
            "use_sliding_window":true, "is_causal":false, "mla_use_output_gate":false,
            "attention_bias":false, "hidden_act":"silu", "fc_norm":false,
            "rope_parameters":{"rope_type":"yarn", "rope_theta":50000.0, "factor":32.0,
                "original_max_position_embeddings":32768, "beta_fast":32, "beta_slow":1,
                "mscale":1.0, "mscale_all_dim":1.0},
            "dflash_config":{"attention_mode":"mla", "block_size":8,
                "conv_kernel_size":2, "conv_group_size":16, "selector_rank":256,
                "selector_top_k":16, "target_layer_ids":[19,37,66,78,90], "mask_token_id":163592}})
    }

    fn causal_config() -> serde_json::Value {
        let mut raw = config();
        raw["num_attention_heads"] = 96.into();
        raw["num_key_value_heads"] = 96.into();
        raw["is_causal"] = true.into();
        raw["mla_use_nope"] = false.into();
        raw["rope_interleave"] = true.into();
        raw["sliding_window"] = 1024.into();
        raw["layer_types"] = json!(vec!["sliding_attention"; 5]);
        raw["dflash_config"]["block_size"] = 5.into();
        raw["dflash_config"]["selector_top_k"] = 32.into();
        raw["dflash_config"]["mask_token_id"] = 163824.into();
        raw["dflash_config"]["aux_hidden_stream"] = "attn_res".into();
        raw["dflash_config"]["target_layer_ids"] = json!([7,23,51,67,83,91]);
        raw.as_object_mut().unwrap().remove("fc_norm");
        raw.as_object_mut().unwrap().remove("mla_use_output_gate");
        raw
    }

use cuteafd_loader_plan::formats::dflash::*;
use serde_json::json;

    #[test]
    fn structural_context_split_auto_preserves_h64_and_avoids_missing_h96_kernel() {
        use cuteafd_loader_kimi_k3::families::kimi_k3::draft::resolve_context_split;
        let root = tempfile::tempdir().unwrap();
        for (raw, supported) in [(config(), true), (causal_config(), false)] {
            std::fs::write(root.path().join("config.json"), serde_json::to_vec(&raw).unwrap()).unwrap();
            assert_eq!(resolve_context_split(root.path(), None, true).unwrap(), supported);
            assert!(!resolve_context_split(root.path(), None, false).unwrap());
            assert!(!resolve_context_split(root.path(), Some(false), true).unwrap());
            assert!(resolve_context_split(root.path(), Some(true), false).is_err());
            let explicit = resolve_context_split(root.path(), Some(true), true);
            if supported { assert!(explicit.unwrap()); }
            else { assert!(explicit.unwrap_err().to_string().contains("kimik31_mla_draft_partial_causal_w1024_h96_m64")); }
        }
    }
    #[test]
    fn context_draft_recipe_charges_physical_cache_and_exchange_owners() {
        use cuteafd_loader_plan::{draft_representation::GlmDraftCapacity, draft_representation::GlmDraftRepresentation};
        let cfg = MlaDflashConfig::from_json(&config()).unwrap();
        for format in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
            let base = cfg.runtime_layout(GlmDraftRepresentation::Fp8Only,
                GlmDraftCapacity::new(16, 8, 8).unwrap(), 8192, 4096, 188, 0, format).unwrap();
            assert!(!base.context_split());
            let layout = base.clone().with_context_split(true).unwrap();
            let context = layout.context_layout().unwrap();
            let bytes = |rank: usize, name: &str| context.buffers[rank].iter()
                .find(|buffer| buffer.name == name).unwrap().bytes;
            assert_eq!(bytes(1, "producer_cache"), 64 * format.record_bytes());
            assert_eq!(bytes(0, "query"), 64 * 64 * 576 * 2);
            assert!(!context.buffers[0].iter().any(|b| b.name == "producer_cache"));
            assert!(!layout.common_device_buffers().iter().any(|b| b.name.ends_with(".cache")));
            for (index, &original) in layout.paged_cache().layer_bytes.iter().enumerate() {
                assert_eq!(bytes(0, &format!("layer.{index}.cache"))
                    + bytes(1, &format!("layer.{index}.cache")), original);
            }
            let (demand, peak) = layout.demands(1).unwrap();
            let common: u64 = layout.common_device_buffers().iter().map(|b| b.bytes as u64).sum();
            let extra: u64 = context.buffers.iter().flatten().map(|b| b.bytes as u64).sum();
            assert_eq!(demand.owned.iter().map(|d| d.bytes).sum::<u64>(), common + extra + layout.weights().resident_bytes().unwrap());
            assert_eq!(peak.bytes, common + extra + layout.weights().resident_bytes().unwrap() + layout.weights().max_load_staging);
            assert!(layout.demands(0).is_err());
            for page_rows in [64, 128] {
                let facts = cuteafd_loader_kimi_k3::placement::families::kimi::draft_facts(&layout, page_rows, 16, 1).unwrap();
                assert!(facts.context_split);
                assert_eq!(facts.arenas.len(),1);
                let (gpu, arena) = &facts.arenas[0];
                assert_eq!(*gpu, 1);
                assert_eq!(arena.id(), "kimi/draft/1");
                assert_eq!(arena.payload_bytes() as u64, layout.weights().resident_bytes().unwrap());
                assert_eq!(arena.views().iter().map(|(name, view)| (name.clone(), view.bytes()))
                    .collect::<std::collections::BTreeMap<_, _>>(),
                    layout.weight_arena_requests().into_iter().collect());
                assert!(facts.owners.iter().all(|owner| owner.group != "MLA DFlash owned weights"
                    && owner.weights_at_first == 0 && owner.weights_per_page == 0));
                use cuteafd_loader_placement::{placement::planner::ComponentKind, placement::planner::Lifetime, placement::planner::Location, placement::planner::weight_arena_components};
                let components = weight_arena_components(arena, Location::coordinator(*gpu), Lifetime::RESIDENT, 16, cuteafd_core::memory_layout::MemoryKind::DrafterWeights).unwrap();
                let ComponentKind::Allocation { template: root, .. } = &components[0].kind else { panic!("arena root") };
                let ComponentKind::AllocationGranularity(tail) = &components[2].kind else { panic!("arena tail") };
                assert_eq!(root.bytes, arena.bytes() as u64);
                assert!(root.view.is_none());
                assert_eq!(tail.backings.len(), 1);
                assert_eq!(tail.backings[0].backing, root.id);
                assert_eq!(tail.requests(), [root.bytes]);
                assert_eq!(root.bytes + tail.bytes().unwrap(), root.bytes.div_ceil(2 << 20) * (2 << 20));
                for pages in (2..=16).step_by(2) {
                    let physical = layout.with_pool_tokens(pages * page_rows as usize).unwrap().demands(1).unwrap().0;
                    let retired = physical.owned.iter().filter(|owner| owner.group == "MLA DFlash owned weights")
                        .collect::<Vec<_>>();
                    assert_eq!(retired.len(), 1);
                    assert_eq!(retired[0].bytes, arena.payload_bytes() as u64);
                    let mutable = physical.owned.iter().filter(|owner| owner.group != "MLA DFlash owned weights")
                        .collect::<Vec<_>>();
                    assert_eq!(facts.owners.len(), mutable.len());
                    for (owner, actual) in facts.owners.iter().zip(mutable) {
                        assert_eq!(owner.gpu, actual.gpu);
                        assert_eq!(owner.group, actual.group);
                        assert_eq!(owner.category, actual.category);
                        assert_eq!(owner.bytes_at_first + owner.bytes_per_page * (pages - 1) as u64, actual.bytes);
                    }
                    let admitted = facts.owners.iter().map(|owner|
                        owner.bytes_at_first + owner.bytes_per_page * (pages - 1) as u64).sum::<u64>()
                        + root.bytes + tail.bytes().unwrap();
                    assert_eq!(admitted, physical.owned.iter().map(|owner| owner.bytes).sum::<u64>()
                        - retired[0].bytes + root.bytes + tail.bytes().unwrap());
                }
            }
        }
    }
    #[test]
    fn runtime_layout_allocates_exact_admitted_bytes_at_both_contexts_and_sm_counts() {
        use cuteafd_loader_plan::{draft_representation::GlmDraftCapacity, draft_representation::GlmDraftRepresentation::*};
        let cfg = MlaDflashConfig::from_json(&config()).unwrap();
        for context in [262144, 1048576] {
            for sms in [170, 188] {
                for mode in [Bf16Only, Fp8Only] {
                    let capacity = GlmDraftCapacity::new(8, 8, 8).unwrap();
                    let layout = cfg.runtime_layout(mode, capacity, context, context, sms, 2, MlaKvLayout::Bf16).unwrap();
                    let bridge = cuteafd_loader_kimi_k3::families::kimi_k3::draft_bridge_demands(&layout, 4096).unwrap();
                    assert_eq!(bridge.len(), 5);
                    assert_eq!(bridge.iter().find(|d| d.group == "DFlash bridge taps").unwrap().bytes,
                        (4096 * 5 * 7168 * 2) as u64);
                    assert!(bridge.iter().filter(|d| d.group != "DFlash bridge exchange").all(|d| d.gpu == 0));
                    assert!(!bridge.iter().any(|d| d.group.contains("head scratch") || d.group.contains("logits")));

                    let allocated = layout.allocate_with(|b| Ok::<_, ()>((b.name.clone(), b.bytes))).unwrap();
                    let bytes = |name: &str| allocated.iter().find(|(n, _)| n == name).unwrap().1;
                    assert_eq!(bytes("query"), 64 * 64 * 576 * 2);
                    assert_eq!(bytes("q_residual"), 64 * 1536 * 2);
                    assert_eq!(bytes("attention"), 64 * 64 * 512 * 2);
                    assert_eq!(bytes("native_scratch"), 67_371_008);
                    assert_eq!(bytes("taps"), 2048 * 5 * 7168 * 2);
                    assert_eq!(bytes("logits"), 64 * 163840 * 4);
                    assert_eq!(bytes("layer.0.cache"), 8 * 4160 * 1152);
                    assert_eq!(bytes("layer.4.cache"), context * 1152);
                    assert_eq!(bytes("layer.4.page_table"), 8 * context / 64 * 4);
                    assert_eq!(bytes("topk_workspace"), 56 * 64 * 16 * 8);
                    assert_eq!(bytes("topk_workspace"), layout.selector_workspace_bytes().unwrap());
                    assert_eq!(allocated.iter().map(|(_, b)| *b as u64).sum::<u64>(), layout.buffer_bytes().unwrap());
                    assert_eq!(allocated.iter().map(|(n, _)| n).collect::<std::collections::BTreeSet<_>>().len(), allocated.len());
                    assert!(!allocated.iter().any(|(n, _)| n.contains("embed") || n == "mask_row" || n == "head_weights"));
                    let (demand, startup) = layout.demands(1).unwrap();
                    let movable = demand.movable(2).unwrap();
                    assert_eq!(movable.allowed, [1]);
                    assert_eq!(movable.conditional[0].demands.iter().map(|d| d.bytes).sum::<u64>(),
                        layout.resident_bytes().unwrap());
                    assert_eq!(startup.bytes, layout.resident_bytes().unwrap() + layout.weights.max_load_staging);
                    assert_eq!(layout.fp8_scratch.is_some(), mode == Fp8Only);
                    let cache_sum = allocated.iter().filter(|(n, _)| n.ends_with(".cache"))
                        .map(|(_, n)| *n as u64).sum::<u64>();
                    assert_eq!(cache_sum, layout.paged_cache.cache_bytes().unwrap());
                }
            }
        }
    }
