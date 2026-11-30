//! Isolated integration test: the CLI live samples and carveout policy are process-wide.
use cuteafd_core::memory_policy::MemoryPolicy;
use cuteafd_loader::serving_capacity::spark_memory::{
    install_samples, live_bytes_for, runtime_bytes, runtime_physical_bytes, sample_bytes_for,
    sample_parts, set_carveout_enabled,
};

#[test]
fn live_capacity_obeys_the_resolved_carveout_policy() -> anyhow::Result<()> {
    let hosts = vec!["ostrich".to_owned(), "dodo".to_owned()];
    let samples = r#"[{"bytes":1073741824,"boot_id":"first","age_seconds":0,"carveout_bytes":4194304},
                      {"bytes":2147483648,"boot_id":"second","age_seconds":0,"carveout_bytes":2097152}]"#;
    let ordinary = [1 << 30, 2 << 30];
    let both_experts = [(1 << 30) + (4 << 20), (2 << 30) + (2 << 20)];
    let expert_and_media = [both_experts[0], ordinary[1]];

    install_samples(samples)?;
    set_carveout_enabled(false);
    assert_eq!(runtime_bytes(&hosts)?, ordinary);
    assert_eq!(runtime_physical_bytes(&hosts[..1], 2)?, ordinary);
    assert_eq!(sample_bytes_for(samples, 2)?, ordinary);
    assert_eq!(sample_parts(samples)?, [(ordinary[0], 0), (ordinary[1], 0)]);
    install_samples(samples)?;

    set_carveout_enabled(true);
    assert_eq!(runtime_bytes(&hosts)?, both_experts);
    assert_eq!(runtime_physical_bytes(&hosts[..1], 2)?, expert_and_media);
    assert_eq!(sample_bytes_for(samples, 1)?, expert_and_media);
    assert_eq!(live_bytes_for(2, 0)?, Some(ordinary.to_vec()));
    MemoryPolicy { spark_cap: Some(512 << 20), ..Default::default() }.scoped(|| {
        assert_eq!(runtime_bytes(&hosts)?, [512 << 20; 2]);
        anyhow::Ok(())
    })?;
    Ok(())
}
