use cuteafd_loader_plan::plan::layout::*;

    #[test]
    fn kimi_host_snapshots_use_serve_context_and_selected_draft_record() -> anyhow::Result<()> {
        use crate::plan::testing;
        use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanOptions};
        let target = tempfile::tempdir()?;
        testing::write_kimi_snapshot(target.path(), true);
        let input = crate::plan::open(target.path())?;
        let checkpoint = input.checkpoint();
        let model = input.family_model()?;
        let draft = tempfile::tempdir()?;
        let config = serde_json::json!({"architectures":["DFlash2DraftModel"], "hidden_size":7168,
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
                "selector_top_k":16, "target_layer_ids":[0,1], "mask_token_id":163592}});
        std::fs::write(draft.path().join("config.json"), config.to_string())?;
        // The drafter's window marks retain its own records, independent of the target's.
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I8};
        for (format, draft_format) in [(Bf16, Bf16), (Fp8, Fp8), (Bf16, Fp8), (Fp8, Bf16), (Fp8, I8)] {
            let mut options = LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2], concurrency: 2,
                mla_kv: format, kimi_mla_draft_kv: draft_format, prefix_slots: Some(2), host_cache_bytes: Some(0),
                onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(5)), ..Default::default() };
            let mut report = input.plan(&PlanOptions {
                placement: ExpertPlacement::Sparks { ranks: 6 }, layout: Some(options.clone()),
                // This record-geometry fixture does not require Context's native programs.
                attention_placement: Some(cuteafd_loader_placement::placement::AttentionPlacement::Layers),
                ..Default::default()
            })?;
            assert!(report.fits && report.placement_supported, "{:?}", report.hints);
            assert!(report.memory_layout.as_ref().unwrap().pool_tokens > 0);
            let (base, context, concurrency) = selected_host_geometry(&mut report, &options, checkpoint, model, &input)?;
            assert_eq!(context, (cuteafd_loader_kimi_k3::families::kimi_k3::COMPILED_CONTEXT as u64).min(report.memory_layout.as_ref().unwrap().pool_tokens));
            assert_eq!(concurrency, 2);
            assert_eq!(base.page_bytes, 24 * 64 * format.record_bytes() as u64);
            options.kimi_drafter_snapshot = Some(draft.path().to_path_buf());
            let (with_draft, _, _) = selected_host_geometry(&mut report, &options, checkpoint, model, &input)?;
            assert_eq!(with_draft.mark_bytes - base.mark_bytes, 4 * 4160 * draft_format.record_bytes() as u64);
            assert_eq!(with_draft.page_bytes, base.page_bytes);
            for context in [262_144, 524_288, 1_048_576] {
                options.context_tokens = context;
                let (_, selected, _) = selected_host_geometry(&mut report, &options, checkpoint, model, &input)?;
                assert_eq!(selected, context);
            }
        }
        Ok(())
    }
