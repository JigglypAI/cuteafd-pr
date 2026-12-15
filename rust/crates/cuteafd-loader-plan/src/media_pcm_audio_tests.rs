use cuteafd_loader_io::media::audio_tower::AudioTowerError;
use cuteafd_loader_io::media::pcm_audio::{
    scratch_bytes, tensor_shapes, PcmAudioPlan, PATCHES, PREFIX, WIDTHS,
};

#[test]
fn header_only_snapshot_admission_matches_native_ledger() {
    use std::io::Write;
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let config = serde_json::json!({"model_type":"muse_spark", "audio_token_id":200038,
        "text_config":{"hidden_size":8192,"rms_norm_eps":1e-5}, "audio_config":{
            "model_type":"muse_spark_audio", "hidden_sizes":WIDTHS, "patch_sizes":PATCHES,
            "depths":[2,2,2,2], "num_hidden_layers":4, "conv_kernel_size":7,
            "mlp_ratio":4, "rms_norm_eps":1e-6, "hidden_act":"gelu", "out_hidden_size":8192}});
    let processor = serde_json::json!({"feature_extractor":{"sampling_rate":24000,
        "samples_per_token":1920, "feature_size":1, "padding_value":0, "padding_side":"right"}});
    std::fs::write(root.join("config.json"), config.to_string()).unwrap();
    std::fs::write(root.join("processor_config.json"), processor.to_string()).unwrap();
    let mut header = serde_json::Map::new();
    let mut cursor = 0u64;
    for (name, shape) in tensor_shapes() {
        let bytes = shape.iter().product::<usize>() as u64 * 2;
        header.insert(format!("{PREFIX}{name}"), serde_json::json!({
            "dtype":"BF16", "shape":shape, "data_offsets":[cursor,cursor+bytes]}));
        cursor += bytes;
    }
    let mut encoded = serde_json::to_vec(&header).unwrap();
    encoded.resize(encoded.len().div_ceil(8) * 8, b' ');
    let mut file = std::fs::File::create(root.join("model.safetensors")).unwrap();
    file.write_all(&(encoded.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&encoded).unwrap();
    file.set_len(8 + encoded.len() as u64 + cursor).unwrap();
    let plan = PcmAudioPlan::from_snapshot(root).unwrap();
    assert_eq!(plan.reads().len(), 72);
    assert_eq!(plan.audio_token, 200038);
    assert_eq!(plan.weight_bytes(), 235_680_768);
    assert_eq!(scratch_bytes(7_200_000).unwrap(), 10_905_600);
    assert_eq!(plan.required_bytes(7_200_000).unwrap(), 246_586_368);
    assert_eq!(
        crate::plan::resolve_audio(crate::plan::MediaMode::Auto, root).unwrap(),
        crate::plan::MediaMode::Auto
    );
    let identity = plan.encoder_id("snapshot-revision", 121);
    assert_eq!(identity, plan.encoder_id("snapshot-revision", 121));
    assert_ne!(identity, plan.encoder_id("different-revision", 121));
    assert_ne!(identity, plan.encoder_id("snapshot-revision", 120));
    assert!(matches!(
        plan.read_weights(plan.weight_bytes() - 1),
        Err(AudioTowerError::Admission { .. })
    ));
    let mut changed_epsilon = config.clone();
    changed_epsilon["text_config"]["rms_norm_eps"] = serde_json::json!(2e-4);
    std::fs::write(root.join("config.json"), changed_epsilon.to_string()).unwrap();
    let changed = PcmAudioPlan::from_snapshot(root).unwrap();
    assert_eq!(changed.feature_norm_eps(), 2e-4f32);
    assert_ne!(identity, changed.encoder_id("snapshot-revision", 121));
    changed_epsilon["text_config"]["rms_norm_eps"] = serde_json::Value::Null;
    std::fs::write(root.join("config.json"), changed_epsilon.to_string()).unwrap();
    assert!(PcmAudioPlan::from_snapshot(root).is_err());
    let mut unsupported_config = config;
    unsupported_config["audio_config"]["conv_kernel_size"] = serde_json::json!(9);
    std::fs::write(root.join("config.json"), unsupported_config.to_string()).unwrap();
    assert!(crate::plan::resolve_audio(crate::plan::MediaMode::Auto, root).is_err());
    assert!(crate::plan::resolve_audio(crate::plan::MediaMode::Rtx(None), root).is_err());
    std::fs::write(root.join("config.json"), "{invalid").unwrap();
    assert!(crate::plan::resolve_audio(crate::plan::MediaMode::Auto, root).is_err());
    std::fs::remove_file(root.join("config.json")).unwrap();
    assert!(crate::plan::resolve_audio(crate::plan::MediaMode::Auto, root).is_err());
}
