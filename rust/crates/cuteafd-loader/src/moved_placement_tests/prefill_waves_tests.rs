
    #[test]
    fn qwen_token_tables_follow_explicit_shared_depth() {
        let limits = cuteafd_loader_qwen4::families::qwen4::prefill_limits(false);
        assert_eq!(prefill_shape(6, limits, Default::default()).unwrap(),
            PrefillPlan { unit_rows: 2752, waves: 3, span_rows: 8256 });
        for waves in 2..=4 {
            assert_eq!(prefill_shape(6, limits, PrefillOverrides { waves: Some(waves), ..Default::default() }).unwrap().waves, waves);
        }
        assert_eq!(prefill_shape(0, cuteafd_loader_qwen4::families::qwen4::prefill_limits(true), Default::default()).unwrap().waves, 1);
    }

