//! Muse Spark (`muse_spark` wrapping `text_config.model_type=muse_spark_text`) checkpoint readers.
pub mod config;
pub mod cache;
pub mod core;
pub mod reference;
pub mod weight_layout;
pub mod lane;
pub mod replies;
pub mod tp2;

pub use config::{MuseAttention, MuseSparkConfig};

/// The checkpoint's compiled context (max_position_embeddings).
pub const COMPILED_CONTEXT: usize = 1 << 20;

#[cfg(test)]
mod publication_tests {
    use cuteafd_loader_placement::families::deepseek_v41::v41_exl3::read_deepseek_v4_exl3_manifest;
    use cuteafd_loader_io::formats::exl3_storage::derive_storage_map;
    use cuteafd_loader_io::SafetensorsTensorMetadata;
    use anyhow::{ensure, Context, Result};
    use cuteafd_core::DType;
    use serde_json::Value;
    use std::collections::BTreeSet;

    fn read_publication(
        config: &Value,
        maps: &[(&str, &Value)],
        shape: cuteafd_loader_io::RoutedExpertShape,
        headers: &[SafetensorsTensorMetadata],
        tiers: &[usize],
    ) -> Result<cuteafd_loader_placement::V41Exl3Manifest> {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(config).unwrap()).unwrap();
        for (file, map) in maps {
            std::fs::write(dir.path().join(file), serde_json::to_vec(map).unwrap()).unwrap();
        }
        read_deepseek_v4_exl3_manifest(dir.path(), shape, headers, tiers)
    }

    #[test]
    fn published_muse_manifest_key_set_and_native_inventory() -> Result<()> {
        use sha2::{Digest, Sha256};
        let bytes = include_bytes!("../../../../cuteafd-loader/tests/fixtures/muse-89998fb1.json");
        assert_eq!(format!("{:x}", Sha256::digest(bytes)),
            "caa8a76058b998e39b70da07c17be8428c4d6344d61eea55f77c964fa0e16715");
        let fixture: Value = serde_json::from_slice(bytes)?;
        assert_eq!(fixture["source"]["revision"], "89998fb177acd9a862ac8bd4fb79bfd50e940c97");
        assert_eq!(fixture["source"]["manifest_sha256"],
            "e6b88ef785c5d579cd6ade2ea4cd1cf66f887d18082f76e6591593ac336f6655");
        assert_eq!(fixture["source"]["headers_sha256"],
            "35f099e6221c3f3fbc46be6dba25478e5766eaae478deceedf138d72c1b1c1ba");
        assert_eq!(fixture["source"]["config_sha256"],
            "7cd07bfb249688d1af42216fdf4a934e5e5c50d45d1f655ec9f7eda491666d8a");
        let manifest = &fixture["manifest"];
        assert_eq!(manifest.as_object().unwrap().keys().map(String::as_str).collect::<Vec<_>>(),
            ["bits", "calibration", "checkpoint_format", "codebook", "core_bits", "desc_act", "format",
             "fused_expert_layout", "group_size", "head_bits", "lm_head", "meta", "method", "module_include",
             "out_scales", "per_module_metadata", "quant_method", "retained_native_tensors", "sym", "tensor_storage"]);
        let headers = fixture["headers"].as_object().unwrap().iter().map(|(name, h)| {
            let start = h["data_offsets"][0].as_u64().unwrap();
            SafetensorsTensorMetadata { name: name.clone(), dtype: DType::from_safetensors(h["dtype"].as_str().unwrap()),
                shape: serde_json::from_value(h["shape"].clone()).unwrap(), byte_offset: start,
                byte_length: h["data_offsets"][1].as_u64().unwrap() - start }
        }).collect::<Vec<_>>();
        assert_eq!(headers.len(), 161);
        let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(&fixture["config"])?;
        // Miniature routing matches its config; projection geometry, padded K6
        // vocabulary, MCG markers and audio/vision classes retain source shapes.
        assert_eq!((cfg.layers, cfg.experts, cfg.topk), (2, 2, 2));
        let shape = cuteafd_loader_io::RoutedExpertShape { layers: cfg.layers, first_layer: 0, experts: cfg.experts, topk: cfg.topk,
            hidden: cfg.expert_hidden, intermediate: cfg.moe_intermediate, draft_stages: 0, draft_experts: 0,
            activation: cuteafd_core::ExpertActivation::SiluUnclamped };
        for layer in 0..cfg.layers {
            for (leaf, wanted) in [("weight", vec![cfg.experts, cfg.hidden]),
                ("e_score_correction_bias", vec![cfg.experts])] {
                let name = format!("model.language_model.layers.{layer}.mlp.gate.{leaf}");
                assert_eq!(headers.iter().find(|h| h.name == name).unwrap().shape, wanted);
            }
        }
        let parsed = read_publication(&fixture["config"], &[("quantize_config.json", manifest)], shape, &headers, &[4,5])?;
        assert_eq!(parsed.storage, cuteafd_loader_io::formats::exl3_storage::Exl3StorageSource::GptqModel);
        assert_eq!(parsed.projections.len(), 12);
        assert!(parsed.projections.values().all(|p| p.bits == 4));
        let derived = derive_storage_map(&headers)?;
        assert_eq!(derived.len(), 25);
        assert_eq!(derived["lm_head"].bits, 6);
        assert_eq!(derived["lm_head"].output_features, 202112);
        let check_native = |value: &Value, headers: &[SafetensorsTensorMetadata]| {
            cuteafd_loader_io::formats::exl3_contract::check_retained_native_tensors(value, &derived,
                &headers.iter().collect::<Vec<_>>())
        };
        let native = "model.language_model.layers.0.mlp.gate.weight";
        for (key, wrong) in [("dtype", serde_json::json!("BF16")), ("shape", serde_json::json!([256,4096])),
            ("extra", serde_json::json!(true))] {
            let mut bad = manifest.clone(); bad["retained_native_tensors"][native][key] = wrong;
            assert!(format!("{:#}", check_native(&bad, &headers).unwrap_err()).contains("retained_native_tensors"));
        }
        let mut missing = manifest.clone(); missing["retained_native_tensors"].as_object_mut().unwrap().remove(native);
        assert!(check_native(&missing, &headers).unwrap_err().to_string().contains(native));
        let mut extra = manifest.clone();
        extra["retained_native_tensors"]["absent.weight"] = serde_json::json!({"dtype":"BF16", "shape":[1]});
        assert!(check_native(&extra, &headers).unwrap_err().to_string().contains("absent.weight"));
        let mut quantized = manifest.clone();
        quantized["retained_native_tensors"]["lm_head.mcg"] = serde_json::json!({"dtype":"I32", "shape":[]});
        assert!(check_native(&quantized, &headers).unwrap_err().to_string().contains("EXL3 storage member"));
        let mut short = headers.clone(); short.iter_mut().find(|h| h.name == native).unwrap().byte_length -= 1;
        assert!(check_native(manifest, &short).unwrap_err().to_string().contains(native));
        let mut unknown = manifest.clone(); unknown["future_storage_key"] = Value::Bool(true);
        assert!(format!("{:#}", read_publication(&fixture["config"], &[("quantize_config.json", &unknown)],
            shape, &headers, &[4,5]).unwrap_err()).contains("unexpected key future_storage_key"));
        let mut wrong_storage = manifest.clone();
        wrong_storage["tensor_storage"]["lm_head"]["stored_tensors"]["lm_head.svh"]["shape"] = serde_json::json!([202048]);
        assert!(format!("{:#}", read_publication(&fixture["config"], &[("quantize_config.json", &wrong_storage)],
            shape, &headers, &[4,5]).unwrap_err()).contains("lm_head"));
        Ok(())
    }

    #[test]
    #[ignore = "requires the mounted pinned Muse publication index"]
    fn pinned_muse_publication_index_has_all_routed_modules() -> Result<()> {
        use sha2::{Digest, Sha256};
        let revision = "89998fb177acd9a862ac8bd4fb79bfd50e940c97";
        let snapshot = std::env::var_os("CUTEAFD_MUSE_PUBLICATION_SNAPSHOT").map(std::path::PathBuf::from)
            .context("set CUTEAFD_MUSE_PUBLICATION_SNAPSHOT to the pinned Muse snapshot")?;
        ensure!(snapshot.file_name().and_then(|n| n.to_str()) == Some(revision),
            "Muse publication snapshot must be pinned to {revision}");
        let config_bytes = std::fs::read(snapshot.join("config.json"))?;
        assert_eq!(format!("{:x}", Sha256::digest(&config_bytes)),
            "7cd07bfb249688d1af42216fdf4a934e5e5c50d45d1f655ec9f7eda491666d8a");
        let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(&serde_json::from_slice(&config_bytes)?)?;
        cfg.release_geometry()?;
        assert_eq!((cfg.layers, cfg.experts), (62, 256));
        let index_bytes = std::fs::read(snapshot.join("model.safetensors.index.json"))?;
        assert_eq!(format!("{:x}", Sha256::digest(&index_bytes)),
            "bb8683b0966c2fcb2a0ff7264bf4c306e227dfd06f2bbce356110c793132183c");
        let index: Value = serde_json::from_slice(&index_bytes)?;
        let weights = index["weight_map"].as_object().context("pinned Muse index lacks weight_map")?;
        let actual = weights.keys().filter(|name| name.contains(".experts.") && name.ends_with(".trellis"))
            .cloned().collect::<BTreeSet<_>>();
        let mut expected = BTreeSet::new();
        for layer in 0..cfg.layers {
            for expert in 0..cfg.experts {
                for projection in ["gate_proj", "up_proj", "down_proj"] {
                    expected.insert(format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{projection}.trellis"));
                }
            }
        }
        assert_eq!(expected.len(), 47_616);
        assert_eq!(actual.len(), cfg.layers * cfg.experts * 3);
        assert!(actual == expected, "pinned Muse index routed layer/expert/projection set disagrees with config");
        Ok(())
    }

}
