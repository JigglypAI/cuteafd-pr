use cuteafd_loader_plan::plan::spark_executions::*;
#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::plan::checkpoint::Exlr8Codec;
    use cuteafd_core::ExecutionAdmissionError;
    use cuteafd_core::{DecodeExecution, PrefillExecution};

    #[test]
    fn native_census_covers_both_native_capacity_ladders() {
        for backend in [SparkBackend::Native, SparkBackend::V41] {
            assert!(backend.is_native_census());
        }
        for backend in [SparkBackend::Fp8, SparkBackend::Exlr8,
            SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::Nearest)] {
            assert!(!backend.is_native_census());
        }
    }

    #[test]
    fn v41_wide_exports_require_native_mxfp4_and_explicit_world() {
        let backend = SparkBackend::V41;
        let legacy = cuteafd_core::V41_TARGET_CAPACITIES.map(|n| n as u32).to_vec();
        assert_eq!(backend.exports(), legacy);
        for world in 2..=8 {
            for nvfp4 in [false, true] {
                let exports = backend.exports_for_world(world, nvfp4, 256).unwrap();
                if !nvfp4 && matches!(world, 4 | 6 | 8) {
                    assert_eq!(exports, [1, 16, 64, 128, 256, 1024, 4096]);
                    assert!(backend.exports_for_world(world, nvfp4, 257).is_err());
                } else {
                    assert_eq!(exports, legacy);
                }
            }
        }
    }

    #[test]
    fn artifact_format_precedes_v41_native_geometry() {
        let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V41;
        assert_eq!(SparkBackend::for_formats(geometry, None, true, false), SparkBackend::Fp8);
        assert_eq!(SparkBackend::for_formats(geometry, None, false, true),
            SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::for_geometry(geometry)));
        assert_eq!(SparkBackend::for_formats(geometry, Some(Exlr8Codec::E4m3V2), true, true), SparkBackend::Exlr8);
        assert_eq!(SparkBackend::for_formats(geometry, None, false, false), SparkBackend::V41);
    }

    #[test]
    fn hybrid_codec_selects_its_own_owner_and_caps_decode_handoff() {
        let kimi = cuteafd_core::ExpertGeometry::KIMI_K3;
        let backend = SparkBackend::for_formats(kimi, Some(Exlr8Codec::Pmul1xF16K1p5), false, true);
        assert_eq!(backend, SparkBackend::Pmul1xF16K1p5);
        let glmf_exlr8 = SparkBackend::for_formats(
            cuteafd_core::ExpertGeometry::GLM5_FLASH, Some(Exlr8Codec::E4m3V2), false, true);
        assert_eq!(glmf_exlr8, SparkBackend::Exlr8);
        for rows in [1, 63, 64, 65, 127, 128] {
            assert_eq!(backend.decode_handoff_rows(rows), rows.min(64));
            assert_eq!(glmf_exlr8.decode_handoff_rows(rows), rows.min(64));
            assert_eq!(SparkBackend::for_formats(kimi, None, false, true).decode_handoff_rows(rows), rows);
            assert_eq!(SparkBackend::Fp8.decode_handoff_rows(rows), rows);
        }
    }

    #[test]
    fn every_descriptor_admits_one_prefill_owner_at_the_selected_unit_export() {
        for family in crate::plan::family_registry::registry().iter().filter(|family| family.spark_decode().is_some()) {
            for waves in 1..=cuteafd_loader_placement::serving_capacity::prefill_waves::MAX_WAVES {
                let unit = cuteafd_loader_placement::serving_capacity::prefill_waves::unit_rows(waves);
                for backend in [SparkBackend::Fp8, SparkBackend::Native, SparkBackend::Exlr8,
                    SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::Nearest),
                    SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::GlmFlashK64)] {
                    let lanes = family.decode_lanes().max_lanes();
                    let plan = admit(*family, &backend.exports(), None, PrefillUnits::ladder(unit, waves), lanes).unwrap();
                    assert_eq!(plan.prefill, PrefillExecution { capacity: unit as u32,
                        compiled_capacity: cuteafd_core::covering_export(&backend.exports(), unit as u32).unwrap(),
                        unit_rows: unit as u32, buffered_units: waves as u8 }, "{} {backend:?}", family.id());
                    assert_eq!(plan.decode.len(), usize::from(family.decode_lanes().max_lanes()));
                }
            }
        }
    }

    #[test]
    fn static_prefill_owner_preserves_default_exports_and_shrinks_narrow_pins() {
        for backend in [SparkBackend::Fp8, SparkBackend::Native,
            SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::Nearest)] {
            for (unit, waves) in [(4096, 2), (2752, 3), (256, 3)] {
                let compiled = match backend {
                    SparkBackend::Exl3(_) => unit as u32,
                    _ if unit == 256 => 256,
                    _ => 4096,
                };
                let plan = admit_family("glm5", &backend.exports(), None, unit, waves).unwrap();
                assert_eq!(plan.prefill, PrefillExecution { capacity: unit as u32,
                    compiled_capacity: compiled, unit_rows: unit as u32, buffered_units: waves as u8 });
                let owner = plan.owners().last().unwrap();
                assert_eq!((owner.capacity, owner.compiled, owner.staging_rows, owner.buffered_units),
                    (unit as u32, compiled, unit as u32, waves as u8));
            }
        }
    }

    #[test]
    fn decode_compiled_capacity_follows_the_backend_ladder() {
        let glm = &cuteafd_loader_glm5::plan::families::glm::GLM5;
        let k64 = SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::GlmFlashK64);
        for (backend, rows, compiled) in [(SparkBackend::Fp8, 64, 80), (SparkBackend::Native, 64, 80),
            (SparkBackend::Exlr8, 64, 64), (k64, 16, 80), (k64, 80, 80), (k64, 128, 128),
            (SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::Nearest), 16, 16),
            (SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::Nearest), 128, 128),
            (SparkBackend::Fp8, 128, 128), (SparkBackend::Native, 128, 256)] {
            let plan = admit(glm, &backend.exports(), Some(rows), PrefillUnits::ladder(2752, 3), 1).unwrap();
            assert_eq!(plan.decode, [DecodeExecution { capacity: rows, compiled_capacity: compiled }], "{backend:?}");
        }
        // V4.1's unit selects its covering native main.
        let v41 = admit(&cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41, &SparkBackend::V41.exports(), None,
            PrefillUnits { unit_rows: 256, waves: 2 }, 2).unwrap();
        assert_eq!(v41.decode, [DecodeExecution { capacity: 64, compiled_capacity: 64 }; 2]);
        // One resolved lane admits one decode execution; a one-lane family never two.
        let one = admit(&cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41, &SparkBackend::V41.exports(), None,
            PrefillUnits { unit_rows: 256, waves: 2 }, 1).unwrap();
        assert_eq!(one.decode, [DecodeExecution { capacity: 64, compiled_capacity: 64 }]);
        assert_eq!(one.prefill, v41.prefill);
        assert_eq!(admit(glm, &SparkBackend::Fp8.exports(), None, PrefillUnits::ladder(2752, 3), 2).unwrap().decode.len(), 1);
        assert_eq!(v41.prefill, PrefillExecution { capacity: 256, compiled_capacity: 256, unit_rows: 256, buffered_units: 2 });
    }

    #[test]
    fn uncovered_decode_capacity_and_over_capacity_pins_are_typed_refusals() {
        let glm = &cuteafd_loader_glm5::plan::families::glm::GLM5;
        let ladder = PrefillUnits::ladder;
        // A decode extent beyond the package's largest export is refused.
        assert_eq!(admit(glm, &[1, 80, 4096], Some(4097), ladder(4096, 1), 1).unwrap_err(),
            ExecutionAdmissionError::Uncovered { owner: "decode", rows: 4097, exports: vec![1, 80, 4096] });
        // EXLR8 covers a wider decode extent only with its 4096-row arena.
        assert_eq!(admit(glm, &SparkBackend::Exlr8.exports(), Some(80), ladder(4096, 1), 1).unwrap().decode[0].compiled_capacity, 4096);
        // Only the selected unit needs a covering export, not unused larger shapes.
        assert_eq!(admit(glm, &[1, 80, 2048], None, ladder(2048, 4), 1).unwrap().prefill.compiled_capacity, 2048);
        assert!(matches!(admit(glm, &[1, 80, 2048], None, ladder(2752, 3), 1),
            Err(ExecutionAdmissionError::Uncovered { owner: "prefill", rows: 2752, .. })));
        // An over-capacity unit pin needs an export beyond the ladder.
        assert!(matches!(admit(glm, &SparkBackend::Fp8.exports(), None, ladder(4160, 2), 1),
            Err(ExecutionAdmissionError::Uncovered { owner: "prefill", rows: 4160, .. })));
        assert!(matches!(admit(glm, &SparkBackend::Fp8.exports(), None, ladder(2048, 5), 1),
            Err(ExecutionAdmissionError::BufferedUnits { units: 5, .. })));
        assert!(admit_family("unknown", &SparkBackend::Fp8.exports(), None, 4096, 1).is_err());
        assert!(matches!(admit(&cuteafd_loader_plan::plan::families::dflash::DFLASH2, &SparkBackend::Fp8.exports(), None, ladder(4096, 1), 1),
            Err(ExecutionAdmissionError::DecodeLanes { lanes: 0, .. })));
    }
}
