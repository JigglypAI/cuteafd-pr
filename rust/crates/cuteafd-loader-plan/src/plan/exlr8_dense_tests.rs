//! Extracted from `cuteafd-loader-placement/src/plan/exlr8/dense.rs` because it checks
//! `plan::exlr8_native_plan::bundled_vision_component` and `plan::Component` (Layer 1C).

#[cfg(test)]
mod tests {
    use crate::plan::exlr8_native_plan::bundled_vision_component;
    use cuteafd_loader_placement::plan::exlr8::{
        self,
        dense::{inventory_candidates, DenseError, DenseRecord},
    };
    use serde_json::json;
    use std::fs::File;
    use std::io::Write;

    #[test]
    fn vision_shards_require_family_spec_and_mixed_shards_are_refused() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("dense")).unwrap();
        let mut config = cuteafd_loader_placement::plan::testing::glm5_flash_config(2);
        config["vision_config"] = json!({"hidden_size": 1024});
        let path = root.path().join("dense/auxiliary.safetensors");
        let write = |names: &[&str]| {
            let mut header = serde_json::Map::from_iter([("__metadata__".into(), json!({"format":"pt"}))]);
            for (i, name) in names.iter().enumerate() {
                header.insert((*name).into(), json!({"dtype":"BF16","shape":[1],"data_offsets":[i*2,i*2+2]}));
            }
            let bytes = serde_json::to_vec(&header).unwrap();
            let mut file = File::create(&path).unwrap();
            file.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
            file.write_all(&bytes).unwrap();
            file.write_all(&vec![0; names.len()*2]).unwrap();
        };
        std::fs::write(root.path().join("config.json"), config.to_string()).unwrap();
        write(&["model.visual.patch_embed.proj.weight"]);
        assert!(inventory_candidates(root.path()).unwrap().is_empty());
        std::fs::create_dir(root.path().join("experts")).unwrap();
        let index = serde_json::to_vec(&json!({"__metadata__": {"format": "exlr8-v2", "scheme": "exlr8-e4m3-v2"}})).unwrap();
        let mut file = File::create(root.path().join("experts/exlr8-layer-000.index.safetensors")).unwrap();
        file.write_all(&(index.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&index).unwrap();
        let catalog = exlr8::catalog_headers(root.path()).unwrap();
        assert!(catalog.contains(&path));
        let checkpoint = exlr8::inventory(root.path(), config.clone(), |_| true).unwrap();
        assert_eq!(checkpoint.tensors.len(), 1);
        assert_eq!(checkpoint.tensors[0].meta.name, "model.visual.patch_embed.proj.weight");
        let vision = bundled_vision_component(&checkpoint).unwrap().unwrap();
        assert_eq!(vision.component, crate::plan::Component::Vision);
        assert_eq!((vision.tensors, vision.bytes), (1, 2));
        assert_eq!(vision.formats.values().sum::<usize>(), 1);
        let text_only = exlr8::inventory(root.path(), config.clone(), |_| false).unwrap();
        assert!(bundled_vision_component(&text_only).unwrap().is_none());
        let duplicate = root.path().join("dense/vision-copy.safetensors");
        std::fs::copy(&path, &duplicate).unwrap();
        for selected in [false, true] {
            let error = exlr8::inventory(root.path(), config.clone(), |_| selected)
                .unwrap_err().to_string();
            assert!(error.contains("duplicate tensor model.visual.patch_embed.proj.weight"), "{error}");
        }
        std::fs::remove_file(duplicate).unwrap();
        write(&["model.visual.patch_embed.proj.weight", "model.language_model.norm.weight"]);
        assert!(matches!(DenseRecord::inventory(root.path()), Err(DenseError::NativeMetadata { path: p, .. }) if p == path));
        assert!(exlr8::catalog_headers(root.path()).is_err());
        write(&["model.visual.patch_embed.proj.weight"]);
        config.as_object_mut().unwrap().remove("vision_config");
        std::fs::write(root.path().join("config.json"), config.to_string()).unwrap();
        assert!(matches!(DenseRecord::inventory(root.path()), Err(DenseError::NativeMetadata { path: p, .. }) if p == path));
        assert!(exlr8::catalog_headers(root.path()).is_err());
    }
}
