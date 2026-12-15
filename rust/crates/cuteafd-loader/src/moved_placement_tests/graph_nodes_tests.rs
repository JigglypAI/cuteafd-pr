#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::placement::inventory::DeclaredGraphSet;
    use cuteafd_loader_glm5::{serving_capacity::glm_graph_nodes::GLM_SM120_NODE_RATES, serving_capacity::glm_graph_nodes::GLMF_SM120_NODE_RATES};
    fn counts(nodes: u64, executables: u64) -> GraphNodeCounts { GraphNodeCounts { nodes, executables } }

    #[test]
    fn glm_full_calibration_and_independent_small_context() {
        // #1615 sealed same-build captures. The small capture is independent,
        // not the old 404,160-node prefix of the full-context warm order.
        let calibration = charge("glm5", "sm_120", &counts(463350, 16827), &GLM_SM120_NODE_RATES,
            "0".parse().unwrap()).unwrap();
        assert_eq!(calibration.packed_bytes, 2984247296);
        assert_eq!(calibration.rank().executables, 16827);
        let independent = charge("glm5", "sm_120", &counts(402240, 15168), &GLM_SM120_NODE_RATES,
            "0".parse().unwrap()).unwrap();
        // Whole-byte coefficients overpredict this independent capture by one chunk.
        assert!(independent.packed_bytes.abs_diff(2648702976) <= DRIVER_CHUNK);
        assert_eq!(independent.rank().executables, 15168);
    }

    #[test]
    fn flash_archived_block_fit_is_within_one_chunk() {
        let charge = charge("glm5_flash", "sm_120", &counts(328880, 13800), &GLMF_SM120_NODE_RATES,
            "0".parse().unwrap()).unwrap();
        // Same ordered-256-graph-block fit as GLM; retain its measured residual.
        assert_eq!(charge.packed_bytes, 2313158656 + DRIVER_CHUNK);
    }

    #[test]
    fn padding_applies_to_both_terms_and_survives_reserve_override() {
        use cuteafd_core::memory_policy::MemoryPolicy;
        let counts = counts(463350, 16827);
        let policy = MemoryPolicy { graph_node_padding: "rtx=350,spark=22".parse().unwrap(), ..Default::default() };
        let calculate = || charge("glm5", "sm_120", &counts, &GLM_SM120_NODE_RATES,
            MemoryPolicy::current().graph_node_padding).unwrap();
        let expected = policy.scoped(calculate);
        assert_eq!(expected.padding_bytes, (counts.nodes + counts.executables) * 350);
        assert_eq!(MemoryPolicy { gpu_reserve: Some(0), ..policy }.scoped(calculate), expected);
        let spark_rates = GLM_SM120_NODE_RATES.map(|rate| GraphNodeRate { architecture: "sm_121", ..rate });
        let spark = charge("glm5", "sm_121", &self::counts(3, 2), &spark_rates, policy.graph_node_padding).unwrap();
        assert_eq!(spark.padding_bytes, 5 * 22);
        assert_eq!(spark.packed_bytes, DRIVER_CHUNK);
    }

    #[test]
    fn percentage_padding_uses_node_and_executable_rates() {
        let glm = charge("glm5", "sm_120", &counts(463350, 16827), &GLM_SM120_NODE_RATES, Default::default()).unwrap();
        assert_eq!(glm.padding_bytes, 463350 * 67 + 16827 * 2592);
        let flash = charge("glm5_flash", "sm_120", &counts(328880, 13800), &GLMF_SM120_NODE_RATES, Default::default()).unwrap();
        assert_eq!(flash.padding_bytes, 328880 * 44 + 13800 * 3132);
    }

    #[test]
    fn declared_banks_are_combined_before_one_pack() {
        let keys = DeclaredGraphSet::new(&[1u64, 2]).unwrap();
        let bank = GraphNodeCounts::declared(&keys, |&key| Ok(key)).unwrap();
        assert_eq!(bank, counts(3, 2));
        let mut total = bank;
        total.add(bank).unwrap();
        let priced = charge("glm5", "sm_120", &total, &GLM_SM120_NODE_RATES, "0".parse().unwrap()).unwrap();
        assert_eq!(priced.executables, 4);
        assert_eq!(priced.packed_bytes, DRIVER_CHUNK);
        assert_eq!(charge("glm5", "sm_120", &GraphNodeCounts::default(), &[], Default::default()).unwrap().packed_bytes, 0);
        // Even a zero-node executable retains its executable overhead.
        assert_eq!(charge("glm5", "sm_120", &counts(0, 1), &GLM_SM120_NODE_RATES,
            "0".parse().unwrap()).unwrap().rate_bytes, 103662);
    }

    #[test]
    fn unknown_rates_invalid_inputs_and_overflow_are_typed() {
        for (family, arch) in [("glm5", "sm_121"), ("glm5", "sm_999"), ("glm5_flash", "sm_120")] {
            assert!(matches!(charge(family, arch, &counts(1, 1), &GLM_SM120_NODE_RATES, Default::default()),
                Err(GraphNodeError::MissingRate { .. })));
        }
        for counts in [counts(u64::MAX, 1), counts(1, u64::MAX)] {
            assert!(matches!(charge("glm5", "sm_120", &counts, &GLM_SM120_NODE_RATES, Default::default()),
                Err(GraphNodeError::Overflow(_))));
        }
        assert!(matches!(charge("glm5", "sm_120", &counts(1, 0), &GLM_SM120_NODE_RATES, Default::default()),
            Err(GraphNodeError::Nodes(_))));
        let duplicate = [GLM_SM120_NODE_RATES[0]; 2];
        assert!(matches!(charge("glm5", "sm_120", &counts(1, 1), &duplicate, Default::default()),
            Err(GraphNodeError::InvalidRate(_))));
    }

    #[test]
    fn successful_capture_overrun_is_only_a_warning() {
        assert_eq!(reconcile("fixture", 0, 10, 1000), 990);
        assert_eq!(reconcile("fixture", 0, 1000, 10), 0);
    }
}
