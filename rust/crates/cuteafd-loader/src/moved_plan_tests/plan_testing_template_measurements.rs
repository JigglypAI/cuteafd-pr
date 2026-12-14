#[cfg(test)]
mod template_measurements {
    use super::*;

    #[test]
    #[ignore = "explicit fixture-generation vs planner phase measurement"]
    fn complete_header_template_clones_preserve_plans_and_private_mutations() {
        for (name, build, options) in [
            ("muse", write_muse_spark_complete_headers as fn(&Path),
                SimCluster::two_rtx_256g_host(6).plan_options()),
            ("step5", write_step5_complete_headers as fn(&Path),
                SimCluster::rtx_pro(2, 6).host_gib(128, 128).plan_options()),
            ("kimi", write_kimi_complete_headers as fn(&Path),
                SimCluster::two_rtx_256g_host(6).plan_options()),
        ] {
            let first = tempfile::tempdir().unwrap();
            let second = tempfile::tempdir().unwrap();
            let started = std::time::Instant::now();
            build(first.path());
            let generated = started.elapsed();
            let started = std::time::Instant::now();
            build(second.path());
            let cloned = started.elapsed();
            assert_eq!(std::fs::read(first.path().join("config.json")).unwrap(),
                std::fs::read(second.path().join("config.json")).unwrap());
            let started = std::time::Instant::now();
            let input = BudgetedPlanInput::open(first.path()).unwrap();
            let open = started.elapsed();
            assert!(input.checkpoint().missing_shards.is_empty());
            let mut options = options;
            if name == "muse" {
                options.layout.as_mut().unwrap().workspace_manifest = Some(write_muse_exl3_capacities(&first.path().join("image")));
            } else if name == "step5" {
                let manifest = step5_native_manifest(first.path());
                install_step5_exl3_rtx_package(&manifest);
                options.layout.as_mut().unwrap().workspace_manifest = Some(manifest);
            } else {
                options.layout.as_mut().unwrap().workspace_manifest = Some(write_kimi_installed_inventory(first.path(), false));
            }
            let started = std::time::Instant::now();
            let report = input.plan(&options).unwrap();
            let plan = started.elapsed();
            assert!(report.missing_shards.is_empty());
            eprintln!("complete-header-fixture {name}: initial={generated:?} clone={cloned:?} open={open:?} plan={plan:?}");
            std::fs::write(first.path().join("config.json"), "changed").unwrap();
            assert!(serde_json::from_slice::<Value>(&std::fs::read(second.path().join("config.json")).unwrap()).is_ok());
        }
    }
}
