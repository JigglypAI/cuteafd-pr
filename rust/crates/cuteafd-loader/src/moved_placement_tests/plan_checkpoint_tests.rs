use std::collections::BTreeMap;
use std::path::Path;
use cuteafd_loader_placement::plan::testing::t;

    #[test]
    #[ignore = "requires explicit installed-checkpoint input"]
    fn real_nvidia_configs_select_declared_module_numerics() {
        // Optional local inventory gate: no tensor payload reads or GPU needed.
        let root = std::env::var_os("CUTEAFD_NVFP4_CONFIG_ROOT").expect("set CUTEAFD_NVFP4_CONFIG_ROOT for this installed test");
        let root = Path::new(&root);
        for (model, routed, preserved, a8) in [
            ("GLM-5.3-NVFP4", "model.layers.3.mlp.experts.0.gate_proj", "model.layers.3.mlp.shared_experts.gate_proj", Some("model.layers.0.mlp.gate_proj")),
            ("GLM-5.3-Flash-NVFP4", "model.language_model.layers.3.mlp.experts.0.gate_proj", "model.language_model.layers.3.mlp.shared_experts.gate_proj", None),
            ("DeepSeek-V4.1-Flash-NVFP4", "layers.0.ffn.experts.0.w1", "layers.0.ffn.shared_experts.w1", None),
            ("Qwen3.8-Flash-Next-NVFP4", "model.language_model.layers.0.mlp.experts.0.gate_proj", "model.language_model.layers.0.mlp.shared_expert.gate_proj", Some("mtp.layers.0.mlp.experts.0.gate_proj")),
        ] {
            let snapshots = root.join(format!("models--nvidia--{model}/snapshots"));
            let path = std::fs::read_dir(snapshots).unwrap().map(|entry| entry.unwrap().path())
                .find(|path| path.join("config.json").is_file()).unwrap();
            let checkpoint = Checkpoint::inventory(&path).unwrap();
            assert_eq!(checkpoint.module_numerics(routed).unwrap(), ModuleNumerics::W4A4, "{model}");
            assert_eq!(checkpoint.module_numerics(preserved).unwrap(), ModuleNumerics::CheckpointPrecision, "{model}");
            if let Some(module) = a8 {
                assert_eq!(checkpoint.module_numerics(module).unwrap(), ModuleNumerics::W8A8, "{model}");
            }
            if model == "GLM-5.3-Flash-NVFP4" {
                let nextn = "model.language_model.layers.45.mlp.experts.65.gate_proj";
                assert_eq!(checkpoint.module_numerics(nextn).unwrap(), ModuleNumerics::CheckpointPrecision);
                let header = checkpoint.tensors.iter().find(|t| t.meta.name == format!("{nextn}.weight")).unwrap();
                assert_eq!(header.meta.dtype, cuteafd_core::DType::Bf16);
                assert_eq!(header.meta.shape, [2048,4096]);
            }
            assert!(checkpoint.spark_input_is_bf16(), "{model}");
            let numerics = checkpoint.declared_module_numerics().unwrap();
            assert!(numerics.values().any(|value| *value == ModuleNumerics::W4A4), "{model}");
            // Compare every indexed weight, not just representative modules:
            // legacy per-expert exports must keep exactly the same ignore and
            // quantized sets under module ownership resolution.
            for module in numerics.keys() {
                assert_eq!(checkpoint.declared_numerics(module).unwrap(),
                    checkpoint.declared_numerics_for_owner(module, module).unwrap(),
                    "changed legacy declaration for {model}/{module}");
            }
            let report = super::super::plan(&path, &super::super::PlanOptions {
                placement: cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: 6 },
                layout: Some(Default::default()), ..Default::default()
            }).unwrap();
            assert!(report.config_error.is_none(), "{model}: {:?}", report.config_error);
            eprintln!("{model}: {} numerics entries unchanged; live planner accepted config", numerics.len());
        }
    }

    #[test]
    fn inventory_view_defers_truncated_classification_shard_to_role_open() {
        use crate::plan::files::open_role_view;
        use cuteafd_loader_plan::plan::files::ReadRole;

        let dir = tempfile::tempdir().unwrap();
        let config = cuteafd_loader_placement::plan::testing::ergo_config();
        let mut experts = Vec::new();
        for layer in 1..64 {
            let b = format!("layers.{layer}.feed_forward");
            experts.push(t(format!("{b}.up_proj"), "U8", &[256, 4096, 4096]));
            experts.push(t(format!("{b}.up_proj_scale"), "U8", &[256, 4096, 256]));
            experts.push(t(format!("{b}.down_proj"), "U8", &[256, 8192, 2048]));
            experts.push(t(format!("{b}.down_proj_scale"), "U8", &[256, 8192, 128]));
        }
        let shared = cuteafd_loader_placement::plan::testing::ergo_common_and_core_tensors();
        let mut weight_map = BTreeMap::new();
        for (name, ..) in &experts {
            weight_map.insert(name.clone(), "experts.safetensors".to_string());
        }
        for (name, ..) in &shared {
            weight_map.insert(name.clone(), "shared.safetensors".to_string());
        }
        cuteafd_loader_placement::plan::testing::write_safetensors(&dir.path().join("experts.safetensors"), &experts);
        std::fs::write(dir.path().join("shared.safetensors"), b"TRUNCATED").unwrap();
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&json!({ "weight_map": weight_map })).unwrap(),
        )
        .unwrap();

        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let inv = Checkpoint::inventory_view(&view).unwrap();
        assert_eq!(inv.missing_shards, vec!["shared.safetensors".to_string()]);

        // Spark role only needs complete routed-expert shards and opens cleanly.
        let spark_cp = open_role_view(&view, ReadRole::Spark { rank: 0, world: 4 }).unwrap();
        assert!(!spark_cp.tensors.is_empty());

        // Coordinator role requires shared.safetensors and still fails closed.
        let err = open_role_view(
            &view,
            ReadRole::Coordinator { local_experts: false, speculator: false },
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("shared.safetensors"), "{err}");

        // A valid safetensors classification shard missing an indexed tensor also defers for Spark.
        cuteafd_loader_placement::plan::testing::write_safetensors(
            &dir.path().join("shared.safetensors"),
            &[t("unrelated.tensor", "BF16", &[2])],
        );
        let inv_missing_header = Checkpoint::inventory_view(&view).unwrap();
        assert_eq!(inv_missing_header.missing_shards, vec!["shared.safetensors".to_string()]);
        assert!(!open_role_view(&view, ReadRole::Spark { rank: 0, world: 4 }).unwrap().tensors.is_empty());
        let coord_err = open_role_view(
            &view,
            ReadRole::Coordinator { local_experts: false, speculator: false },
        )
        .unwrap_err()
        .to_string();
        assert!(coord_err.contains("shared.safetensors"), "{coord_err}");
    }

