use cuteafd_loader_plan::plan::attention_precision::*;
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_family_defaults_to_bf16_regardless_of_checkpoint_view() {
        for family in crate::plan::family_registry::registry() {
            let resolved = resolve(*family, AttentionPrecision::default()).unwrap();
            assert_eq!(resolved.mode, AttentionPrecision::Bf16, "{}", family.id());
        }
    }

    #[test]
    fn unsupported_fp8_is_refused_not_silently_replaced() {
        for family in crate::plan::family_registry::registry() {
            let result = resolve(*family, AttentionPrecision::Fp8);
            if family.attention_precision().modes.contains(&AttentionPrecision::Fp8) {
                let support = family.attention_precision();
                let expected = if support != MLA { AttentionPrecision::Bf16 } else { AttentionPrecision::Fp8 };
                assert_eq!(result.unwrap().mode, expected);
            } else {
                let error = result.unwrap_err().to_string();
                assert!(error.contains(OPTION) && error.contains("fp8") && error.contains(family.id()), "{error}");
            }
        }
    }
}
