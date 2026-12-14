//! GLM 5.3 native EXLR8 snapshot & program manifest fixtures.
use std::{fs::File, io::Write, path::Path};
use serde_json::{json, Value};
use cuteafd_loader_placement::plan::testing::exlr8::write;

/// Ordinary attention exports plus the native shared expert's validated ABI.
pub fn glm_admission_programs() -> Value {
    let mut manifest = super::glm5_native_programs();
    let pointers = ["x", "pointers", "bits", "group_expert", "route_slots", "route_group_lane",
        "route_weights", "fc1", "intermediate", "fc2", "signs_out", "output", "group_count"];
    manifest["programs"].as_array_mut().unwrap().extend([
        json!({"name":"exlr8_shared_a16_serving", "capacity_rows":64,
            "pointers":pointers.iter().map(|name| json!({"name":name})).collect::<Vec<_>>(),
            "scalars":[{"type":"int32"},{"type":"int32"}],
            "geometry":{"abi_version":3,"hidden":6144,"units":16,"top_k":1,
                "max_groups":4,"max_rows":64,"group_rows":16,"split_k_blocks":8,"fc1_splits":6,"ctas_per_sm":4},
            "scratch_bytes_at_capacity":{"fc1":4*16*2*6*16*128*4,
                "intermediate":4*16*16*128*2,"fc2":4*16*6144*4}}),
        json!({"name":"exlr8_shared_group", "capacity_rows":64,
            "geometry":{"abi_version":2,"experts":1,"top_k":1,"max_groups":4,"max_rows":64,
                "hidden":6144,"input_format":"bf16","input_row_bytes":12288,"ctas_per_sm":4,"ingress_warps":8},
            "pointers":([("ids","int32","[rows,1]","in"), ("x","bfloat16","[rows,6144]","in"),
                ("signs_in","int8","[6144]","in"), ("group_expert","int32","[4]","out"),
                ("route_slots","int32","[4,16]","out"), ("route_group_lane","int32","[rows,1]","out"),
                ("group_count","int32","[1]","out"), ("activation","float16","[rows,6144]","out")]
                .into_iter().map(|(name,dtype,shape,role)| json!({"name":name,"dtype":dtype,"shape":shape,"role":role})).collect::<Vec<_>>()),
            "scalars":[{"type":"int32"},{"type":"int32"}],"scratch_bytes_at_capacity":{}}),
    ]);
    let entries = manifest["programs"].as_array_mut().unwrap();
    for (suffix, capacity, tile, groups) in [("a16_serving", 64u64, 16u64, 512u64),
        ("a16_grouped64", 64, 16, 512), ("a16_grouped", 4096, 64, 768),
        ("a8_grouped", 4096, 64, 768), ("a16_grouped_segments", 8192, 64, 1280),
        ("a8_grouped_segments", 8192, 64, 1280)] {
        let grouped = suffix != "a16_serving";
        let segments = suffix.ends_with("_segments");
        let mut names = pointers.to_vec();
        if segments { names[11] = "output_rows"; }
        if grouped { names.extend(["unit_count", "unit_map"]); }
        let mut geometry = json!({"abi_version":3,"hidden":6144,"units":16,"top_k":8,
            "max_groups":groups,"max_rows":capacity,"split_k_blocks":8,"fc1_splits":6,"ctas_per_sm":2});
        if grouped { geometry["group_rows"] = tile.into(); }
        else { geometry["serving_variant"] = "k1_k23_coalesced".into(); }
        if suffix == "a16_grouped64" { geometry["fc2_partials"] = "f32".into(); }
        if suffix.starts_with("a8_") { geometry["activations"] = "a8".into(); }
        if segments { geometry["row_addresses"] = true.into(); }
        entries.push(json!({"name":format!("exlr8_{suffix}"),"capacity_rows":capacity,"geometry":geometry,
            "pointers":names.iter().map(|name|json!({"name":name})).collect::<Vec<_>>(),
            "scalars":(0..if grouped {4} else {2}).map(|_|json!({"type":"int32"})).collect::<Vec<_>>(),
            "scratch_bytes_at_capacity":{"fc1":groups*16*2*6*tile*128*4,
                "intermediate":groups*16*tile*128*2,"fc2":groups*tile*6144*4}}));
    }
    manifest
}

/// Selected shared-expert headers plus vocabulary for physical GLM admission.
pub fn glm_admission_snapshot(root: &Path) {
    glm_snapshot(root);
    std::fs::create_dir(root.join("manifests")).unwrap();
    std::fs::write(root.join("manifests/exlr8-manifest-k4.json"), json!({
        "format":"exlr8-v2-manifest", "name":"k4", "version":"test", "set_id":"b".repeat(64),
        "layers":{"1":{"gate":vec![vec![4;16];256], "up":vec![vec![4;16];256],
            "down":vec![4;256], "shared":{"gate":vec![4;16], "up":vec![4;16], "down":4}}}
    }).to_string()).unwrap();
    let metadata = json!({"format":"exlr8-v2", "scheme":"exlr8-e4m3-v2", "layer":"1",
        "gate_up_order":"grouped", "down_order":"item128", "widths":"4", "shared_widths":"4"});
    let unit = 6144 * 16 * 4;
    let mut index = Vec::new();
    for projection in 0..3 {
        for u in 0..16 {
            index.extend_from_slice(&((65536 + (3 * 256 * 16 + projection * 16 + u) * unit) as i64).to_le_bytes());
            index.extend_from_slice(&(unit as i64).to_le_bytes());
        }
    }
    let mut tensors = vec![
        ("signs.in".into(), "I8", vec![6144], vec![1;6144]),
        ("signs.out".into(), "I8", vec![6144], vec![255;6144]),
        ("shared.k4.index".into(), "I64", vec![1,3,16,2], index),
        ("shared.k4.checksum".into(), "U64", vec![1,3,16], vec![0;3*16*8]),
    ];
    for (projection, channel, block) in [("gate","svh","su_block"), ("up","svh","su_block"), ("down","suh","sv_block")] {
        tensors.push((format!("shared.k4.{projection}.{channel}"), "F16", vec![1,2048], vec![0;4096]));
        tensors.push((format!("shared.k4.{projection}.{block}"), "F16", vec![1,48], vec![0;96]));
        tensors.push((format!("k4.{projection}.{channel}"), "F16", vec![256,2048], vec![0;256*4096]));
        tensors.push((format!("k4.{projection}.{block}"), "F16", vec![256,48], vec![0;256*96]));
    }
    let mut routed_index = Vec::new();
    for expert in 0..256 { for projection in 0..3 { for u in 0..16 {
        routed_index.extend_from_slice(&((65536 + ((projection * 256 + expert) * 16 + u) * unit) as i64).to_le_bytes());
        routed_index.extend_from_slice(&(unit as i64).to_le_bytes());
    }}}
    tensors.push(("k4.index".into(), "I64", vec![256,3,16,2], routed_index));
    tensors.push(("k4.checksum".into(), "U64", vec![256,3,16], vec![0;256*3*16*8]));
    write(&root.join("experts/exlr8-layer-001.index.safetensors"), metadata.clone(), tensors);
    let mut weight_metadata = metadata;
    weight_metadata["k"] = json!("4");
    weight_metadata["pad_halves"] = json!("false");
    let payloads = ["gate","up","down"].into_iter().map(|projection|
        (format!("trellis.{projection}"), "U8", vec![256*16*unit])).chain(
        ["gate","up","down"].into_iter().map(|projection|
            (format!("shared.trellis.{projection}"), "U8", vec![16*unit]))).collect::<Vec<_>>();
    let mut offset = 0usize;
    let mut header = serde_json::Map::from_iter([("__metadata__".into(), weight_metadata)]);
    for (name, dtype, shape) in &payloads {
        let bytes = shape.iter().product::<usize>();
        header.insert(name.clone(), json!({"dtype":dtype,"shape":shape,"data_offsets":[offset,offset+bytes]}));
        offset += bytes;
    }
    let bytes = serde_json::to_vec(&header).unwrap();
    let mut file = File::create(root.join("experts/exlr8-layer-001.k4.safetensors")).unwrap();
    file.write_all(&65528u64.to_le_bytes()).unwrap(); file.write_all(&bytes).unwrap();
    file.write_all(&vec![b' ';65528-bytes.len()]).unwrap(); file.set_len((65536+offset) as u64).unwrap();
    write(&root.join("dense/exlr8-vocabulary.safetensors"),
        json!({"format":"exlr8-v2", "scheme":"exlr8-e4m3-v2"}), vec![
            ("model.embed_tokens.weight".into(), "BF16", vec![64,6144], vec![0;64*6144*2]),
            ("lm_head.weight".into(), "BF16", vec![64,6144], vec![0;64*6144*2]),
        ]);
}

/// A GLM 5.3-geometry native snapshot, headers only.
pub fn glm_snapshot(root: &Path) {
    std::fs::create_dir(root.join("dense")).unwrap();
    std::fs::create_dir(root.join("experts")).unwrap();
    std::fs::write(root.join("config.json"), super::glm5_config().to_string()).unwrap();
    let metadata = |layer: &str| json!({"format":"exlr8-v2","scheme":"exlr8-e4m3-v2","layer":layer});
    let record: Vec<u8> = [1i64, 256, 128, 4, 1, 128, 0, 1].into_iter().flat_map(i64::to_le_bytes).collect();
    write(&root.join("dense/exlr8-dense-000.safetensors"), metadata("0"), vec![
        ("mlp.gate_proj.record".into(), "I64", vec![8], record),
        ("mlp.gate_proj.trellis".into(), "U8", vec![2, 8192], vec![0; 16384]),
        ("mlp.gate_proj.suh".into(), "F16", vec![128], vec![0; 256]),
        ("mlp.gate_proj.svh".into(), "F16", vec![256], vec![0; 512]),
        ("mlp.gate_proj.checksum".into(), "U64", vec![2], vec![0; 16]),
    ]);
    write(&root.join("experts/exlr8-layer-001.index.safetensors"), metadata("1"),
        vec![("k4.index".into(), "I64", vec![1], vec![0; 8])]);
}
