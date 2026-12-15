
    #[test]
    fn v41_decode_reduction_ceiling_matches_admitted_decode_rows_and_leaves_prefill_untouched() {
        use cuteafd_loader_plan::plan::family::Family;
        let support = cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41.decode_rows();
        let max_1gpu = u64::from(support.max_for_gpus(1));
        let max_2gpu = u64::from(support.max_for_gpus(2));
        // The uniform split-K coverage ceiling must never drift below the true
        // V4.1 admitted decode/verify row maximum on either 1x or 2x RTX.
        assert_eq!(ProgramSet::V41_DECODE_REDUCTION_CEILING, max_1gpu);
        assert_eq!(ProgramSet::V41_DECODE_REDUCTION_CEILING, max_2gpu);
        assert_eq!(ProgramSet::V41_DECODE_REDUCTION_CEILING, cuteafd_core::V41_VOCAB_ROWS as u64);
        let top_cover = cuteafd_core::V41_TARGET_CAPACITIES.into_iter()
            .find(|&cap| cap >= max_1gpu.max(max_2gpu))
            .expect("target capacities must cover admitted decode max");
        assert!(top_cover <= ProgramSet::V41_DECODE_REDUCTION_CEILING,
            "covering capacity {top_cover} exceeds V41_DECODE_REDUCTION_CEILING");

        for (k, n) in [(5120u64, 1280u64), (5120, 512)] {
            let mut variants = Vec::new();
            for capacity in [1u64, 16, 64, 80, 256, 1024, 4096] {
                let is_decode_only_pair = matches!(capacity, 64 | 256);
                let is_single_decode = matches!(capacity, 1 | 16 | 80);
                variants.push(json!({
                    "capacity": capacity, "plan_sms": 0, "input_dim": k, "output_dim": n,
                    "label": format!("v41_narrow_{k}_{n}_m{capacity}"),
                    "scratch_bytes": capacity * 257,
                    "expected_m": if is_single_decode { 16 } else { capacity },
                    "split_k_slices": if is_single_decode { 4 } else { 1 },
                    "all_rows": is_single_decode,
                    "decode_only": false,
                }));
                if is_decode_only_pair {
                    variants.push(json!({
                        "capacity": capacity, "plan_sms": 0, "input_dim": k, "output_dim": n,
                        "label": format!("v41_narrow_{k}_{n}_m{capacity}_decode"),
                        "scratch_bytes": capacity * 257 + 4096,
                        "expected_m": 16, "split_k_slices": 4, "all_rows": true,
                        "decode_only": true,
                    }));
                }
            }
            let manifest = json!({"variants": variants});
            for sms in [170, 188] {
                // Every admitted decode width up to max_1gpu/max_2gpu uses the
                // uniform split-K decode variants and validates cleanly.
                for rows in [1, 16, 40, 64, 80, 128, max_1gpu, max_2gpu] {
                    let dec = ProgramSet::v41_fp8_decode(&manifest, &[(k, n)], rows, sms).unwrap();
                    if rows > 16 && rows != 40 && rows != 80 {
                        assert!(dec.names.iter().any(|name| name.ends_with("_decode")),
                            "{k}x{n} rows={rows} must select decode_only variant: {:?}", dec.names);
                    }
                    if rows > 64 && rows != 80 {
                        assert!(dec.names.iter().any(|name| name.ends_with("m256_decode")),
                            "{k}x{n} rows={rows} must cover top bucket with m256_decode: {:?}", dec.names);
                    }
                }
                // Prefill keeps the untouched unsplit m64/m256 variants.
                for prefill_rows in [64, 256, 1024, 4096] {
                    let pre = ProgramSet::v41_fp8(&manifest, &[(k, n)], prefill_rows, sms).unwrap();
                    assert!(pre.names.iter().all(|name| !name.ends_with("_decode")),
                        "prefill rows={prefill_rows} must never select decode_only variants: {:?}", pre.names);
                }
            }
            // Any drift on m64_decode or m256_decode is rejected by decode admission.
            for target_label in [format!("v41_narrow_{k}_{n}_m64_decode"), format!("v41_narrow_{k}_{n}_m256_decode")] {
                for (field, value) in [("expected_m", json!(64)), ("split_k_slices", json!(1)),
                    ("all_rows", json!(false)), ("plan_sms", json!(188))] {
                    let mut drifted = manifest.clone();
                    let entry = drifted["variants"].as_array_mut().unwrap().iter_mut()
                        .find(|v| v["label"].as_str() == Some(target_label.as_str())).unwrap();
                    entry[field] = value;
                    assert!(ProgramSet::v41_fp8_decode(&drifted, &[(k, n)], max_1gpu, 188).is_err(),
                        "{target_label} {field} drift must fail");
                }
            }
            // Removing m256_decode falls back to unsplit prefill m256 and MUST fail decode validation.
            let mut missing_decode = manifest.clone();
            missing_decode["variants"].as_array_mut().unwrap()
                .retain(|v| v["label"].as_str() != Some(&format!("v41_narrow_{k}_{n}_m256_decode")));
            assert!(ProgramSet::v41_fp8_decode(&missing_decode, &[(k, n)], max_1gpu, 188).is_err());
        }
    }

