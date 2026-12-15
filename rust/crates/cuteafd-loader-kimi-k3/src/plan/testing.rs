//! Family-specific test fixtures for `cuteafd-loader-kimi-k3`.
use serde_json::{json, Value};
use std::fs;
use std::path::Path;
pub use cuteafd_loader_plan::plan::testing::*;

/// `published` without and with every Kimi integer-record program, for tests that BF16 and FP8
/// launches ignore them. The names come from the Rust list, never from the exporter's table, and
/// only those exact names are removed or added, so a program on neither side still counts. A
/// publication with only some of them is refused. One with none (before they are published) gets
/// labelled copies of each program's FP8 counterpart.
pub fn kimi_record_manifests(published: &Value) -> (Value, Value) {
    use crate::{families::kimi_k3::records::excluded_bms_candidates, families::kimi_k3::records::integer_record_programs, families::kimi_k3::records::record_programs};
    use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};
    let integer = integer_record_programs();
    let bms = excluded_bms_candidates();
    assert_eq!(integer.len(), 161, "unique Kimi integer-record programs");
    let entries = published["programs"].as_array().expect("published program inventory");
    let found = entries.iter().filter_map(|entry| entry["name"].as_str()).filter(|name| integer.contains(*name))
        .collect::<Vec<_>>();
    let unique = found.iter().copied().collect::<std::collections::BTreeSet<_>>();
    assert_eq!(found.len(), unique.len(), "an integer-record program is published twice");
    assert!(unique.is_empty() || unique.len() == integer.len(),
        "{} of {} integer-record programs are published", unique.len(), integer.len());
    let mut baseline = published.clone();
    baseline["programs"].as_array_mut().unwrap().retain(|entry| {
        !entry["name"].as_str().is_some_and(|name| {
            integer.contains(name)
                || bms.contains(name)
                || name.strip_suffix("_live").is_some_and(|base| integer.contains(base) || bms.contains(base))
        })
    });
    if !unique.is_empty() { return (baseline, published.clone()); }
    let mut full = baseline.clone();
    let programs = full["programs"].as_array_mut().unwrap();
    for record in MlaKvLayout::ALL.iter().filter(|record| record.int().is_some()) {
        // Every record's list is in one order; only i8 has the drafters' at its end.
        for (fp8, name) in record_programs(MlaKvLayout::Fp8).into_iter().zip(record_programs(*record)) {
            let mut entry = entries.iter().find(|entry| entry["name"] == fp8.as_str())
                .unwrap_or_else(|| panic!("published FP8 counterpart {fp8} of {name}")).clone();
            entry["name"] = name.into();
            entry["test_data"] = json!(format!("unpublished integer-record program, copied from {fp8}"));
            entry["scratch_bytes_at_capacity"] = json!({"scratch": 1u64 << 30});
            programs.push(entry);
        }
    }
    let live_integer: Vec<Value> = entries.iter()
        .filter(|entry| {
            entry["name"].as_str()
                .and_then(|name| name.strip_suffix("_live"))
                .is_some_and(|base| integer.contains(base))
        })
        .cloned()
        .collect();
    let live_integer_count = live_integer.len();
    programs.extend(live_integer);
    assert_eq!(
        full["programs"].as_array().unwrap().len(),
        baseline["programs"].as_array().unwrap().len() + integer.len() + live_integer_count,
    );
    (baseline, full)
}


/// Real Kimi geometry with one sparse shard per layer, below the header limit.
pub fn write_kimi_snapshot(dir: &Path, all: bool) {
    cuteafd_loader_placement::plan::testing::header_templates::snapshot(dir, &format!("kimi-headers-v2-{all}"), |root| write_kimi_tensors(root, kimi_k3_tensors(all)));
}


/// Sparse K6 header fixture only, not a numerically quantized checkpoint.
/// The payload is intentionally unsuitable for layer-forward qualification.
pub fn write_kimi_core_snapshot(dir: &Path, all: bool) {
    cuteafd_loader_placement::plan::testing::header_templates::snapshot(dir, &format!("kimi-core-headers-v2-{all}"), |root| write_kimi_core_snapshot_uncached(root, all));
}


fn write_kimi_core_snapshot_uncached(dir: &Path, all: bool) {
    let mut tensors = Vec::new();
    for tensor in kimi_k3_tensors(all) {
        if let Some(stem) = tensor.0.strip_suffix(".weight").filter(|stem|
            crate::families::kimi_k3::core::split(stem).is_some()) {
            let n = if stem.ends_with(".kv_a_proj_with_mqa") { tensor.2[0].next_multiple_of(128) } else { tensor.2[0] };
            tensors.extend(exl3(stem, n, tensor.2[1], 6));
        } else { tensors.push(tensor); }
    }
    write_kimi_tensors(dir, tensors);
}


fn write_kimi_tensors(dir: &Path, tensors: Vec<Tensor>) {
    let mut shards = std::collections::BTreeMap::<usize, Vec<Tensor>>::new();
    for tensor in tensors {
        let shard = tensor.0.split(".layers.").nth(1)
            .and_then(|tail| tail.split('.').next())
            .and_then(|layer| layer.parse::<usize>().ok()).map_or(0, |layer| layer + 1);
        shards.entry(shard).or_default().push(tensor);
    }
    let mut weight_map = serde_json::Map::new();
    for (index, tensors) in shards {
        let file = format!("model-{index:05}.safetensors");
        write_safetensors(&dir.join(&file), &tensors);
        for (name, ..) in tensors { weight_map.insert(name, Value::String(file.clone())); }
    }
    fs::write(dir.join("config.json"), kimi_k3_config().to_string()).unwrap();
    fs::write(dir.join("model.safetensors.index.json"), json!({"weight_map":weight_map}).to_string()).unwrap();
}


/// CPU-only installed package fixture; no native objects are executed.
pub fn write_kimi_installed_inventory(root: &std::path::Path, spark: bool) -> std::path::PathBuf {
    use serde_json::json;
    let lock: serde_json::Value = serde_json::from_str(include_str!("../../../../../third_party/sparkinfer.lock.json")).unwrap();
    let revision = lock["revision"].as_str().unwrap();
    let mut programs = Vec::new();
    for (name, geometry) in [
        ("kimik3_router_scores", json!({"hidden":7168,"experts":896,"top_k":16})),
        ("kimik3_expert_input_quant", json!({"hidden":3584})),
        ("kimik3_latent_down", json!({"width":7168,"outputs":3584})),
        ("kimik3_latent_up", json!({"width":3584,"outputs":7168})),
        ("kimik3_rmsnorm_h3584", json!({"hidden":3584})),
    ] {
        if !spark { programs.push(json!({"name":name,"geometry":geometry,"object_sha256":"b".repeat(64)})); }
    }
    if !spark {
        for (name, bytes) in [("kimik3_kda_m64", 8_673_280), ("kimik3_kda_m4096", 629_464_064),
            ("kda_fused_h96_m64", 17_330_176), ("kda_fused_h96_m4096", 1_182_153_728)] {
            programs.push(json!({"name":name,"scratch_bytes_at_capacity":{"scratch":bytes}}));
        }
        for name in ["kda_output_h96", "kda_commit_h96", "kda_commit_h96_m128"] {
            programs.push(json!({"name":name,"scratch_bytes_at_capacity":{}}));
        }
        for (heads, suffix, producer, output, attention) in [(48,"",92_798_976,100_663_296,50_528_256),
            (96,"_h96",168_296_448,201_326_592,101_056_512)] {
            for rows in [64,4096] {
                programs.push(json!({"name":format!("kimik3_mla_stock_query_h{heads}_m{rows}"),
                    "scratch_bytes_at_capacity":{"scratch":producer}}));
                programs.push(json!({"name":format!("kimik3_mla_output{suffix}_m{rows}"),
                    "scratch_bytes_at_capacity":{"scratch":output}}));
            }
            for (mode, rows, bytes) in [("decode",64,attention),("verify",64,attention),("extend",4096,0)] {
                programs.push(json!({"name":format!("kimik3_dense_mla_{mode}{suffix}_m{rows}"),
                    "scratch_bytes_at_capacity":{"scratch":bytes}}));
            }
        }
    }
    std::fs::create_dir_all(root.join("share")).unwrap();
    let path = root.join("share/PROGRAMS.json");
    std::fs::write(&path, json!({"schema":1,"sparkinfer_revision":revision,"programs":programs}).to_string()).unwrap();
    let package = root.join("lib/exl3/exl3-kimik3-k23");
    let layouts = if spark {
        cuteafd_loader_placement::plan::experts_core::spark_worlds("kimik3:exl3-k23", 3072).into_iter().flat_map(|world| {
            let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe("kimik3:exl3-k23", 3072, world).unwrap();
            recipe.required_layouts.into_iter().zip(recipe.widths)
        }).collect::<Vec<_>>()
    } else { vec![("rtx-tp1".into(), 3072), ("rtx-tp2".into(), 1536)] };
    let mut variants = Vec::new();
    for (layout, intermediate) in layouts {
        for capacity in [1, 80, 128, 256, 1024, 2048, 2752, 4096] {
            let directory = format!("{layout}/m{capacity}");
            let meta = json!({"directory":directory,"capacity":capacity,"intermediate":intermediate,
                "experts":896,"top_k":16,"bits":[2,3],"output_dtype":if spark {"bf16"} else {"fp32"},
                "hidden":3584,"activation":"situ","descriptor_bits":10,"sparkinfer_revision":revision,
                "descriptor_rows":if layout.contains("-compact-") {7} else {3},
                "native_info_version":if layout.contains("-compact-") {3} else {2},
                "trellis_lut":{"bytes":4096},"buffers":{"scratch":{"allocation":"scratch",
                    "bytes":capacity * 4096,"dtype":"f32","zero_on_create":false}}});
            let target = package.join(&directory);
            std::fs::create_dir_all(target.join("routes")).unwrap();
            std::fs::write(target.join("v41_exl3.json"), meta.to_string()).unwrap();
            for file in ["libcuteafd_exl3.so", "routes/libv41_exl3_routes.so", "trellis_lut.bin"] {
                std::fs::write(target.join(file), []).unwrap();
            }
            variants.push(meta);
        }
    }
    std::fs::write(package.join("manifest.json"), json!({"schema":"cuteafd.exl3-package.v1",
        "geometry":"kimik3","role":if spark {"spark"} else {"coordinator"},
        "sparkinfer_revision":revision,"variants":variants}).to_string()).unwrap();
    path
}


/// Full publication headers, with sparse payloads instead of real model resources.
pub fn write_kimi_complete_headers(dir: &Path) { write_kimi_snapshot(dir, true); }

