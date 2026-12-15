use cuteafd_loader_plan::plan::spark_range::*;
#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_plan::plan::{Component, ExpertPlacement, PlanOptions};
    use std::collections::BTreeMap;

    #[test]
    fn disabled_draft_rejections_do_not_invalidate_a_complete_witness() {
        use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, MemoryLayout};
        use cuteafd_loader_placement::plan::testing;
        use cuteafd_loader_plan::plan::Status;
        let dir = tempfile::tempdir().unwrap();
        testing::write_snapshot(dir.path(), &testing::qwen4_config(1), &[], None);
        let mut report = crate::plan::open(dir.path()).unwrap().plan(&PlanOptions::default()).unwrap();
        report.fits = true;
        report.spark_ranks = 0;
        report.placement = ExpertPlacement::Local;
        report.placement_supported = true;
        report.runtime = Some(cuteafd_loader_plan::plan::family::RuntimeStatus::Serving);
        report.config_error = None;
        report.unclassified.clear();
        report.missing_shards.clear();
        report.role_readiness.clear();
        report.components.clear();
        report.memory_layout = Some(MemoryLayout {
            devices: vec![DeviceLayout { kind: DeviceKind::Rtx, index: 0, capacity_bytes: 1024, worker_budget_bytes: 0,
                items: vec![Item::new(Category::Experts, "routed", "", 512, Basis::Estimated)], kv_tokens: 0 }],
            pool_tokens: 0, waste: vec![], notes: vec![],
        });
        report.components.push(cuteafd_loader_plan::plan::ComponentPlan { component: Component::Speculator,
            owner: cuteafd_loader_plan::plan::Owner::Rtx, tensors: 1, bytes: 0, formats: BTreeMap::new(),
            status: Status::Disabled, rejected: 1, rejections: vec![] });
        for status in [Status::Disabled, Status::Unused] {
            report.components[0].status = status;
            assert!(geometric_fit(&report));
        }
        report.components[0].status = Status::MissingKernel;
        assert!(!geometric_fit(&report));
        report.components[0].status = Status::Disabled;
        report.memory_layout.as_mut().unwrap().devices[0].capacity_bytes = 511;
        assert!(!geometric_fit(&report));
        report.memory_layout.as_mut().unwrap().devices[0].items.clear();
        assert!(!geometric_fit(&report));
    }

    #[test]
    fn planner_accepts_seven_and_eight_but_not_nine() {
        for ranks in [7, 8] {
            PlanOptions { placement: ExpertPlacement::Sparks { ranks }, ..Default::default() }.validate().unwrap();
        }
        assert!(PlanOptions { placement: ExpertPlacement::Sparks { ranks: 9 }, ..Default::default() }.validate().is_err());
    }

    #[test]
    fn policy_thresholds_and_minimum_override() {
        for (bytes, intermediate, minimum, maximum) in [
            (1 << 30, 2048, 0, 4), (128 << 30, 2048, 2, 8),
            (128 << 30, 1536, 2, 6), (16 << 30, 640, 1, 2),
            (16 << 30, 640, 3, 3), (127 << 30, 2048, 0, 7),
        ] {
            let range = SparkRange::new(minimum, bytes, intermediate, 128, 0).unwrap();
            assert_eq!(range.maximum, maximum);
            for count in minimum..=maximum { range.admit(count).unwrap(); }
            assert!(matches!(range.admit(maximum + 1), Err(RangeRefusal::Unsupported { .. })));
        }
    }

    #[test]
    fn size_cap_boundaries_at_112_and_128_gib() {
        for (bytes, maximum) in [(112 * (1u64 << 30) - 1, 6), (112 << 30, 7), (112 * (1u64 << 30) + 1, 7),
            (128 * (1u64 << 30) - 1, 7), (128 << 30, 8), (128 * (1u64 << 30) + 1, 8)] {
            let range = SparkRange::new(0, bytes, 2048, 128, 0).unwrap();
            assert_eq!(range.maximum, maximum, "{bytes}");
            range.admit(maximum).unwrap();
            if maximum < MAX_SPARKS {
                assert_eq!(range.admit(maximum + 1), Err(RangeRefusal::Unsupported {
                    requested: maximum + 1, minimum: 0, maximum, binding: vec![BindingCap::Size],
                }));
            }
        }
    }

    #[test]
    fn qualified_counts_preserve_release_support_without_extending_the_exception() {
        for (package, expected) in [("qwen4:exl3-k45", 4), ("qwen4:nvfp4", 6)] {
            let shipped = shipped_worlds(package).into_iter().max().unwrap();
            let range = SparkRange::new(0, 16 << 30, 640, 128, shipped).unwrap();
            assert_eq!((range.width_cap, range.formula_maximum, range.maximum), (2, 2, expected));
            assert_eq!(range.binding, [BindingCap::Shipped]);
            range.admit(expected).unwrap();
            for count in expected + 1..=MAX_SPARKS {
                assert!(matches!(range.admit(count), Err(RangeRefusal::Unsupported { .. })));
            }
        }
        let unqualified = SparkRange::new(0, 16 << 30, 640, 128, 0).unwrap();
        assert_eq!(unqualified.maximum, 2);
        assert_eq!(unqualified.binding, [BindingCap::Width]);
    }

    #[test]
    fn padded_native_source_units_are_not_kernel_alignment() {
        use cuteafd_core::tp_units::RankUnits;
        for (package, intermediate, world, logical) in [
            ("v41:mxfp4 (expertd-native)", 2304, 8, 288),
            ("dsv4p:mxfp4 (expertd-native)", 3072, 3, 1024),
        ] {
            let recipe = super::super::experts::spark_recipe(package, intermediate, world).unwrap();
            let block = source_block_columns(package, true, 128, 128);
            assert_eq!(block, 32);
            assert_eq!(recipe.widths, vec![logical; world]);
            assert_eq!(recipe.native_artifacts[0].logical, logical);
            assert_eq!(recipe.native_artifacts[0].stored, logical);
            for rank in 0..world {
                let map = RankUnits::new(recipe.rule, 1, intermediate, block, 0, world, rank).unwrap();
                assert_eq!(map.resident_units() * block, intermediate / world);
            }
        }
        assert_eq!(source_block_columns("qwen4:nvfp4", true, 128, 16), 16);
        assert_eq!(source_block_columns("mimop:fp8", false, 32, 128), 32);
        assert_eq!(source_block_columns("glm:exl3-k45", false, 128, 128), 128);
    }

    fn direct_layout_is_independent_of_range_source_units(case: usize) {
        use cuteafd_loader_deepseek::plan::testing::write_v4_pro_mxfp4_snapshot;
        use cuteafd_loader_placement::plan::testing;
        use cuteafd_loader_plan::plan::layout::LayoutOptions;
        let dir = tempfile::tempdir().unwrap();
        let world = match case {
            0 => { testing::write_v41_snapshot(dir.path()); 8 },
            1 => { write_v4_pro_mxfp4_snapshot(dir.path()); 3 },
            2 => {
                testing::write_snapshot(dir.path(), &testing::glm5_config(),
                    &testing::glm5_tensors(|stem, n, k| testing::exl3(stem, n, k, 4)), None);
                5
            },
            3 => {
                testing::write_snapshot(dir.path(), &testing::mimo_flash_config(),
                    &testing::mimo_flash_tensors(), None);
                5
            },
            _ => unreachable!(),
        };
        let options = PlanOptions {
            placement: ExpertPlacement::from_spark_ranks(world),
            mapped_scale_host_budget_bytes: Some(64 << 30),
            layout: Some(LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                host_cache_bytes: Some(0), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
                pool_tokens: Some(262_144), prefill_rows: 256, ..Default::default() }),
            ..Default::default()
        };
        let input = crate::plan::open(dir.path()).unwrap();
        // Deliberately substitute the display contract's H128 block for the
        // native source unit; a range annotation must not alter direct admission.
        let old_ranges = input.spark_ranges_with_source_units(&options,
            |_, _, _, contract_block| contract_block).unwrap();
        let direct = input.plan(&options).unwrap();
        let package = &direct.experts.as_ref().unwrap().package;
        assert!(package.starts_with(match case {
            0 => "v41:mxfp4", 1 => "dsv4p:mxfp4", 2 => "glm:exl3", 3 => "mimo:fp8",
            _ => unreachable!(),
        }), "case {case}: wrong fixture package {package}");
        let old_direct = serde_json::to_vec(&direct).unwrap();
        let corrected_ranges = input.spark_ranges(&options).unwrap();
        let corrected_direct = serde_json::to_vec(&input.plan(&options).unwrap()).unwrap();
        assert_eq!(old_direct, corrected_direct, "case {case}: direct-layout JSON changed");
        let mut old = serde_json::to_value(old_ranges).unwrap();
        let corrected = serde_json::to_value(corrected_ranges).unwrap();
        let mut changes = 0;
        for (before, after) in old.as_array_mut().unwrap().iter_mut().zip(corrected.as_array().unwrap()) {
            for (before, after) in before["counts"].as_array_mut().unwrap().iter_mut()
                .zip(after["counts"].as_array().unwrap()) {
                if before["source_block_columns"] != after["source_block_columns"] {
                    assert!(case <= 1);
                    assert_eq!(after["padded"], false);
                    assert_eq!(before["source_block_columns"], 128);
                    let intermediate = if case == 0 { 2304 } else { 3072 };
                    let world = after["sparks"].as_u64().unwrap() as usize;
                    let unit = cuteafd_core::mxfp4_layouts::ownership_unit(intermediate, world);
                    assert_eq!(after["source_block_columns"], unit);
                    before["source_block_columns"] = after["source_block_columns"].clone();
                    changes += 1;
                }
            }
        }
        assert_eq!(old, corrected, "case {case}: non-source-unit range metadata changed");
        assert_eq!(changes > 0, case <= 1);
    }

    #[test]
    fn native_tp8_direct_layout_is_independent_of_range_source_units() {
        direct_layout_is_independent_of_range_source_units(0);
    }

    #[test]
    fn pro_tp3_direct_layout_is_independent_of_range_source_units() {
        direct_layout_is_independent_of_range_source_units(1);
    }

    #[test]
    fn exl3_direct_layout_is_independent_of_range_source_units() {
        direct_layout_is_independent_of_range_source_units(2);
    }

    #[test]
    fn fp8_direct_layout_is_independent_of_range_source_units() {
        direct_layout_is_independent_of_range_source_units(3);
    }

    #[test]
    fn resolved_matrix_recipes_never_have_empty_rank_slices() {
        for (package, intermediate) in [
            ("v41:mxfp4", 2304), ("dsv4f:mxfp4", 2048), ("dsv4p:exl3-k23", 3072),
            ("glmf:exl3-k34", 2048), ("glmf:nvfp4", 2048), ("mimof:fp8", 2048),
            ("mimop:fp8", 2048), ("qwen4:exl3-k45", 640), ("qwen4:nvfp4", 640),
            ("glm:exl3-k45", 2048), ("glm:nvfp4", 2048), ("kimik3:exl3-k2", 3072),
            ("step5:fp8", 1536), ("step5:bf16", 1536),
        ] {
            for world in 1..=MAX_SPARKS {
                if let Ok(recipe) = super::super::experts::spark_recipe(package, intermediate, world) {
                    assert_eq!(recipe.widths.len(), world, "{package} TP{world}");
                    assert!(recipe.widths.iter().all(|width| *width > 0), "{package} TP{world}");
                }
            }
        }
    }

    #[test]
    fn whole_range_classes_cover_seven_and_eight_without_new_exports() {
        let range = SparkRange::new(1, 128 << 30, 2048, 128, 0).unwrap();
        assert_eq!(range.width_classes(2048, 128).unwrap(), [2, 3, 4, 5, 6, 8, 16]);
        let through_six = SparkRange { maximum: 6, ..range.clone() };
        assert_eq!(range.width_classes(2048, 128), through_six.width_classes(2048, 128));
        for intermediate in [640, 1536, 2048, 3072] {
            for unit in [32, 128] {
                let range = SparkRange::new(1, 128 << 30, intermediate, unit, 0).unwrap();
                let packaged = range.width_classes(intermediate, unit).unwrap();
                for world in range.counts() {
                    let rule = balanced_rule(intermediate, unit, world);
                    for layer in [0, 3, 77] {
                        for rank in 0..world {
                            let map = cuteafd_core::tp_units::RankUnits::new(rule, 7, intermediate, unit, layer, world, rank).unwrap();
                            for width in map.width_classes().keys() { assert!(packaged.contains(&(width / unit))); }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn balanced_ownership_covers_every_checkpoint_column_once_through_eight() {
        use cuteafd_core::tp_units::RankUnits;
        for (intermediate, unit) in [(640, 128), (1536, 128), (2048, 128),
            (2304, 128), (3072, 128), (2048, 32), (2304, 32), (2048, 16)] {
            for world in 1..=MAX_SPARKS.min(intermediate / unit) {
                let rule = balanced_rule(intermediate, unit, world);
                let classes = width_classes(intermediate, unit, world).unwrap();
                for layer in [0, 3, 77] {
                    let maps = (0..world).map(|rank| RankUnits::new(rule, 7,
                        intermediate, unit, layer, world, rank).unwrap()).collect::<Vec<_>>();
                    for expert in 0..7 {
                        let mut covered = vec![0usize; intermediate];
                        let mut widths = Vec::new();
                        for map in &maps {
                            let ranges = map.column_ranges(expert).unwrap();
                            let width = ranges.iter().map(|range| range.len()).sum::<usize>();
                            widths.push(width / unit);
                            assert!(classes.contains(&(width / unit)));
                            for range in ranges { for column in range { covered[column] += 1; } }
                        }
                        assert!(covered.iter().all(|owners| *owners == 1));
                        assert!(widths.iter().max().unwrap() - widths.iter().min().unwrap() <= 1);
                    }
                }
            }
        }
    }

}
