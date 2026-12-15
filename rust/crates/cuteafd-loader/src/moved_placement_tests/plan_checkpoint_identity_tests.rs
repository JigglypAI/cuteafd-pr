use std::path::Path;
use cuteafd_loader_placement::plan::checkpoint::CheckpointFormat;
use std::fs::File;
use std::io::Write;
    fn header(path: &Path, layer: &str) {
        let bytes = serde_json::to_vec(&json!({"__metadata__": {
            "format":"exlr8-v2", "scheme":"exlr8-e4m3-v2", "layer":layer},
            "signs.in":{"dtype":"I8", "shape":[1], "data_offsets":[0,1]}}))
        .unwrap();
        let mut file = File::create(path).unwrap();
        file.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&bytes).unwrap();
        file.write_all(&[1]).unwrap();
    }

    fn native(root: &Path, reverse: bool) {
        std::fs::create_dir_all(root.join("dense")).unwrap();
        std::fs::create_dir_all(root.join("experts")).unwrap();
        std::fs::create_dir_all(root.join("manifests")).unwrap();
        std::fs::write(root.join("config.json"),
            serde_json::to_vec(&crate::plan::testing::glm5_config()).unwrap()).unwrap();
        let mut names = [
            "dense/exlr8-dense-000.safetensors",
            "experts/exlr8-layer-003.index.safetensors",
        ];
        if reverse {
            names.reverse();
        }
        for name in names {
            header(&root.join(name), "3");
        }
        for name in ["up1", "bit325"] {
            std::fs::write(
                root.join(format!("manifests/exlr8-manifest-{name}.json")),
                serde_json::to_vec(
                    &json!({"format":"exlr8-v2-manifest", "name":name, "set_id":"a".repeat(64)}),
                )
                .unwrap(),
            )
            .unwrap();
        }
    }


    #[test]
    fn exlr8_catalog_detects_mtp_storage_and_requires_external_drafter() {
        use cuteafd_loader_plan::plan::spec::DraftOwnership;
        let root = tempfile::tempdir().unwrap();
        native(root.path(), false);
        let mut config = cuteafd_loader_placement::plan::testing::glm5_config();
        config["num_nextn_predict_layers"] = json!(1);
        config["num_hidden_layers"] = json!(78);
        config["first_k_dense_replace"] = json!(3);
        config["indexer_types"] = json!(vec!["full"; 78]);
        config["mlp_layer_types"] = json!((0..78).map(|layer| if layer < 3 { "dense" } else { "sparse" }).collect::<Vec<_>>());
        config
            .as_object_mut()
            .unwrap()
            .remove("quantization_config");
        std::fs::write(
            root.path().join("config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        for layer in 3..=78 {
            header(&root.path().join(format!("experts/exlr8-layer-{layer:03}.index.safetensors")),
                &layer.to_string());
        }
        let mut catalog = crate::read_expert_catalog(root.path()).unwrap();
        assert_eq!(catalog.format(), CheckpointFormat::Exlr8);
        assert_eq!(catalog.routed_experts().draft_stages, 1);
        assert_eq!(catalog.routed_experts().draft_experts, 256);
        assert_eq!(
            crate::expert_catalog_dispatch::select_catalog_draft(&mut catalog, DraftOwnership::NativeMtp)
                .unwrap_err()
                .to_string(),
            "EXLR8 MTP drafter not wired; use the default GLM DFlash2 external drafter"
        );
        crate::expert_catalog_dispatch::select_catalog_draft(
            &mut catalog,
            DraftOwnership::selected("glm5", "dflash2"),
        )
        .unwrap();
        assert_eq!(catalog.routed_experts().draft_stages, 0);
        assert_eq!(catalog.routed_experts().draft_experts, 0);
        std::fs::remove_file(
            root.path()
                .join("experts/exlr8-layer-078.index.safetensors"),
        )
        .unwrap();
        assert!(crate::read_expert_catalog(root.path()).is_err());
    }

    #[test]
    #[ignore = "requires explicit installed-checkpoint input"]
    fn exlr8_native_bootstrap_mounted_checkpoint_when_supplied() {
        let snapshot = std::env::var_os("CUTEAFD_EXLR8_TEST_SNAPSHOT").expect("set CUTEAFD_EXLR8_TEST_SNAPSHOT for this installed test");
        let root = Path::new(&snapshot);
        let mut catalog = crate::read_expert_catalog(root).unwrap();
        assert_eq!(catalog.format(), CheckpointFormat::Exlr8);
        assert_eq!(catalog.routed_experts().layers, 78);
        assert_eq!(catalog.routed_experts().draft_stages, 1);
        assert_eq!(catalog.routed_experts().draft_experts, 256);
        crate::expert_catalog_dispatch::select_catalog_draft(
            &mut catalog,
            cuteafd_loader_plan::plan::spec::DraftOwnership::None,
        )
        .unwrap();
        assert_eq!(catalog.routed_experts().draft_stages, 0);
        let up1 = CheckpointIdentity::from_snapshot(root, Some("up1")).unwrap();
        for name in ["bit325", "home"] {
            let other = CheckpointIdentity::from_snapshot(root, Some(name)).unwrap();
            assert_eq!(up1.fingerprint, other.fingerprint);
            assert_ne!(up1.manifest, other.manifest);
        }
    }

