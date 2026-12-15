
    #[test]
    fn ergo_spark_grouped_tp6_residency_uses_ordinary_k16n16_and_two_tier_descriptors() -> anyhow::Result<()> {
        use cuteafd_core::ErgoSparkExl3Mode;
        let dir = tempfile::tempdir()?;
        cuteafd_loader_ergo::plan::testing::write_ergo_mc_snapshot(dir.path());
        let catalog = crate::read_expert_catalog(dir.path())?;
        let exl3 = catalog.exl3().expect("Ergo EXL3 catalog");
        let layer = V41Exl3Layer::Backbone(1);

        // Grouped TP6 uses ordinary K16/N16 packed words + two-decoder K45 descriptor ABI.
        for rank in 0..6 {
            let grouped = exl3.balanced_residency_with_mode(layer, 6, rank, ErgoSparkExl3Mode::Grouped)?;
            assert!(grouped.ergo_spark_grouped);
            assert!(!grouped.ergo_unit_major);
            assert_eq!(grouped.codebook, cuteafd_loader_io::Exl3Codebook::Mul1);
            assert_eq!(grouped.tiers, vec![4, 5]);
            assert_eq!(grouped.projection_counts, vec![[0, 256, 256], [0, 0, 0]]);
            assert_eq!(grouped.intermediate, 768);
            assert_eq!(grouped.aot_layout(), format!("tp6-compact-rank{rank}"));
            assert_eq!(grouped.packing_scratch_bytes(), 0);
            assert!(grouped.packing_jobs()?.is_empty());
            assert!(grouped.buffers.iter().all(|b| b.name != "gate_suh"));
            assert_eq!(grouped.loads.len(), 256 * 6);
            // Tier 1 (K5) carries zero weight payload bytes; K4 stored once.
            assert_eq!(grouped.buffers.iter().find(|b| b.name == "tier1_w13").unwrap().bytes, 0);
            assert_eq!(grouped.buffers.iter().find(|b| b.name == "tier1_w2").unwrap().bytes, 0);
            assert!(grouped.buffers.iter().find(|b| b.name == "tier0_w13").unwrap().bytes > 0);
            assert!(grouped.buffers.iter().find(|b| b.name == "tier0_w2").unwrap().bytes > 0);
            // 7-row descriptor map at 2*E stride and 2-slot intermediate rotations across both tier slots.
            let desc = grouped.buffers.iter().find(|b| b.name == "descriptor_map").unwrap();
            assert_eq!(desc.bytes, 7 * 256 * 2 * 4);
            assert_eq!(desc.initial_words.len(), 7 * 256 * 2);
            let rot = grouped.buffers.iter().find(|b| b.name == "intermediate_rotations").unwrap();
            assert_eq!(rot.bytes, 2 * 256 * 2 * 768 * 2);
            // Rotated mixed widths (640 and 768 across experts) preserved faithfully.
            let unit_map = grouped.unit_map.as_ref().expect("TP6 compact unit map");
            let widths: std::collections::BTreeSet<usize> = unit_map.width_classes().keys().copied().collect();
            assert_eq!(widths, std::collections::BTreeSet::from([640, 768]));

            // Default Rank mode stays unit-major and unchanged.
            let legacy = exl3.balanced_residency_with_mode(layer, 6, rank, ErgoSparkExl3Mode::Rank)?;
            assert!(legacy.ergo_unit_major);
            assert!(!legacy.ergo_spark_grouped);
            assert_eq!(legacy.tiers, vec![4]);
            assert!(legacy.packing_scratch_bytes() > 0);
        }

        // RTX local residency stays unit-major regardless of mode.
        let rtx = exl3.residency(layer, 1, 0)?;
        assert!(rtx.ergo_unit_major);
        assert!(!rtx.ergo_spark_grouped);

        // Grouped mode refuses non-TP6 Spark worlds.
        for bad_world in [1, 2, 4, 7, 8] {
            assert!(exl3.balanced_residency_with_mode(layer, bad_world, 0, ErgoSparkExl3Mode::Grouped).is_err());
        }

        // Cached resident arena bytes distinguish Rank vs Grouped cleanly.
        let rank_bytes = exl3.resident_arena_bytes_all_ranks_with_mode(layer, 6, true, ErgoSparkExl3Mode::Rank)?;
        let grouped_bytes = exl3.resident_arena_bytes_all_ranks_with_mode(layer, 6, true, ErgoSparkExl3Mode::Grouped)?;
        assert_eq!(rank_bytes.len(), 6);
        assert_eq!(grouped_bytes.len(), 6);
        assert_ne!(rank_bytes, grouped_bytes);

        // Omitted ERGO_SPARK_EXL3 defaults to Grouped on TP6 and Rank on non-TP6.
        assert_eq!(exl3.resident_arena_bytes_all_ranks(layer, 6, true)?, grouped_bytes);
        let default_tp6 = exl3.balanced_residency(layer, 6, 0)?;
        assert!(default_tp6.ergo_spark_grouped && !default_tp6.ergo_unit_major);
        let default_tp4 = exl3.balanced_residency(layer, 4, 0)?;
        assert!(!default_tp4.ergo_spark_grouped && default_tp4.ergo_unit_major);
        Ok(())
    }

