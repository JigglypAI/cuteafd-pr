use std::path::Path;

    #[test]
    #[ignore = "requires CUTEAFD_DSV4_EXL3_SNAPSHOT pointing to a DeepSeek V4 EXL3 publication"]
    fn deepseek_v4_publication_checkpoint_catalog() {
        let path = std::env::var_os("CUTEAFD_DSV4_EXL3_SNAPSHOT").expect("CUTEAFD_DSV4_EXL3_SNAPSHOT");
        let catalog = crate::read_expert_catalog(Path::new(&path)).unwrap();
        let manifest = catalog.exl3().unwrap();
        let shape = catalog.routed_experts();
        assert_eq!(manifest.decoder_tiers(), &[2, 3]);
        assert_eq!(
            manifest.projections.len(),
            3 * (shape.layers * shape.experts + shape.draft_stages * shape.draft_experts)
        );
        println!(
            "{} projections, {} layers x {} experts + {} draft stages; geometry {:?}",
            manifest.projections.len(),
            shape.layers,
            shape.experts,
            shape.draft_stages,
            shape.geometry().unwrap()
        );
    }

