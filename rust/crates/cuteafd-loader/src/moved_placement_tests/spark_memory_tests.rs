
    #[test]
    fn runtime_unknown_hosts_and_short_rank_inventory_fail_closed() {
        assert!(runtime_bytes(&["unknown:19441".into()]).is_err());
        assert!(runtime_physical_bytes(&["rhea:19441".into()], 2).is_err());
        let mut budgets = vec![cuteafd_loader_muse_spark::placement::families::muse_spark::spark_budget(1, 100)];
        assert!(apply_rank_budgets(&mut budgets, &[123]).is_err());
        apply_rank_budgets(&mut budgets, &[123, 456]).unwrap();
        assert_eq!(budgets[0].physical_bytes, 456);
    }

