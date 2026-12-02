//! E2 target-only native AOT table. Pointer order, scalar kinds, geometry and
//! scratch follow the reviewed SM120 export (fork 947a93e4, E2 004f98d145).
//! This table intentionally does not claim to provide the missing MLA-DSA path.
use anyhow::{ensure, Result};
use cuteafd_ffi::programs::{BoundProgram, ProgramSpec, Programs};

/// The native core table and the native expert modules must match the engine's
/// pinned source. Family and shape checks follow during individual binding.
pub(super) fn validate_coordinator_source(manifest: &serde_json::Value) -> Result<()> {
    let lock: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"), "/../../../third_party/sparkinfer.lock.json")))?;
    ensure!(manifest["sparkinfer_revision"] == lock["revision"], "ERNIE program/source mismatch");
    ensure!(manifest["capability"] == serde_json::json!([12, 0]), "ERNIE coordinator programs require SM120");
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct Contract {
    pub name: &'static str,
    pub pointers: &'static [&'static str],
    pub scalars: &'static [u8],
    pub geometry: &'static str,
    pub scratch_per_row: u64,
}

impl Contract {
    pub fn validate(self, spec: &ProgramSpec, rows: usize) -> Result<()> {
        ensure!(spec.name == self.name && spec.pointers.iter().map(String::as_str).eq(self.pointers.iter().copied())
            && spec.scalar_kinds == self.scalars && rows > 0 && rows <= spec.capacity_rows as usize,
            "{}: target program ABI/capacity differs from E2", self.name);
        let expected: serde_json::Value = serde_json::from_str(self.geometry)?;
        ensure!(expected.as_object().unwrap().iter().all(|(key, value)| &spec.geometry[key] == value),
            "{}: target program geometry differs from E2", self.name);
        let scratch = self.scratch_per_row * u64::from(spec.capacity_rows);
        ensure!(if scratch == 0 { spec.scratch.is_empty() } else {
            spec.scratch.len() == 1 && spec.scratch.get("scratch") == Some(&scratch)
        }, "{}: target program scratch differs from E2", self.name);
        Ok(())
    }

    pub fn load<'a>(self, programs: &Programs<'a>, rows: usize) -> Result<BoundProgram<'a>> {
        self.validate(programs.spec(self.name)?, rows)?;
        programs.bound(self.name, self.pointers)
    }
}

pub(crate) const TARGET_CONTRACTS: &[Contract] = &[
    Contract { name: "ernie55f_mhc_pre",
        pointers: &["residual", "fn", "scale", "base", "norm", "post", "comb", "y", "scratch"],
        scalars: b"i", geometry: r#"{"hidden":4096,"eps_outside_sqrt":true,"eps":1e-06,"sinkhorn_iters":20}"#, scratch_per_row: 6400 },
    Contract { name: "ernie55f_mhc_post",
        pointers: &["x", "residual", "prev_post", "prev_comb", "out"],
        scalars: b"i", geometry: r#"{"hidden":4096}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_mhc_head",
        pointers: &["residual", "fn", "scale", "base", "norm", "collapsed", "out"],
        scalars: b"i", geometry: r#"{"hidden":4096,"eps_outside_sqrt":false,"eps":1e-06}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_swa",
        pointers: &["kv", "norm", "phase", "positions", "slots", "records"],
        scalars: b"i", geometry: r#"{"width":512,"ratio":128}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_pool",
        pointers: &["kv", "gate", "ape", "norm", "phase", "meta", "kv_state", "score_state", "records"],
        scalars: b"i", geometry: r#"{"width":512,"ratio":128}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_commit",
        pointers: &["kv", "gate", "ape", "meta", "kv_state", "score_state"],
        scalars: b"i", geometry: r#"{"width":512,"ratio":128}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_phase_target",
        pointers: &["phase"],
        scalars: b"i", geometry: r#"{"mode":"target"}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_router",
        pointers: &["x", "w0", "w1", "bias", "scale", "ids", "weights", "scratch"],
        scalars: b"i", geometry: r#"{"experts":512,"topk":10}"#, scratch_per_row: 4096 },
    Contract { name: "ernie55f_multimax",
        pointers: &["logits", "ranges", "ts", "out"],
        scalars: b"i", geometry: r#"{"vocab_size":201216}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_hca64",
        pointers: &["q", "positions", "sequence_ids", "compressed_pages", "compressed_cache", "swa_slots", "swa_cache", "sink", "out", "lse", "scratch"],
        scalars: b"ii",
        geometry: r#"{"heads":64,"compress_ratio":128,"window":128,"max_splits":4,"split_chunk":64,"partial_fmt":"fp16","runtime_sm_count":true}"#,
        scratch_per_row: cuteafd_loader::families::ernie55_flash::execution::HCA_ATTENTION_SCRATCH_PER_ROW_TP1 as u64 },
    Contract { name: "ernie55f_vha_partial_64_512",
        pointers: &["o", "u", "z"],
        scalars: b"i", geometry: r#"{"heads":64,"dim":512}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_vha_apply_64_512",
        pointers: &["o", "v", "z", "positions", "phase", "out"],
        scalars: b"i", geometry: r#"{"heads":64,"dim":512}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_vha_partial_64_256",
        pointers: &["o", "u", "z"],
        scalars: b"i", geometry: r#"{"heads":64,"dim":256}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_vha_apply_64_256",
        pointers: &["o", "v", "z", "out"],
        scalars: b"i", geometry: r#"{"heads":64,"dim":256}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_hca32",
        pointers: &["q", "positions", "sequence_ids", "compressed_pages", "compressed_cache", "swa_slots", "swa_cache", "sink", "out", "lse", "scratch"],
        scalars: b"ii",
        geometry: r#"{"heads":32,"compress_ratio":128,"window":128,"max_splits":4,"split_chunk":64,"partial_fmt":"fp16","runtime_sm_count":true}"#,
        scratch_per_row: cuteafd_loader::families::ernie55_flash::execution::HCA_ATTENTION_SCRATCH_PER_ROW_TP2 as u64 },
    Contract { name: "ernie55f_vha_partial_32_512",
        pointers: &["o", "u", "z"],
        scalars: b"i", geometry: r#"{"heads":32,"dim":512}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_vha_apply_32_512",
        pointers: &["o", "v", "z", "positions", "phase", "out"],
        scalars: b"i", geometry: r#"{"heads":32,"dim":512}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_vha_partial_32_256",
        pointers: &["o", "u", "z"],
        scalars: b"i", geometry: r#"{"heads":32,"dim":256}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_vha_apply_32_256",
        pointers: &["o", "v", "z", "out"],
        scalars: b"i", geometry: r#"{"heads":32,"dim":256}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_gate4096",
        pointers: &["z", "logits", "out"],
        scalars: b"i", geometry: r#"{"width":4096}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_gate8192",
        pointers: &["z", "logits", "out"],
        scalars: b"i", geometry: r#"{"width":8192}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_gate16384",
        pointers: &["z", "logits", "out"],
        scalars: b"i", geometry: r#"{"width":16384}"#, scratch_per_row: 0 },
];

/// Select only the actual head geometries of this rank. MLA layers are whole
/// owned on TP2, so their VHA uses 64 heads and never the 32-head variant.
pub(crate) fn rank_contracts(tp: usize) -> Result<Vec<Contract>> {
    ensure!(matches!(tp, 1 | 2), "ERNIE target requires TP1 or TP2");
    let heads = 64 / tp;
    Ok(TARGET_CONTRACTS.iter().copied().filter(|c| {
        let name = c.name;
        if name.starts_with("ernie55f_hca") { return name == format!("ernie55f_hca{heads}"); }
        if name.starts_with("ernie55f_vha_") {
            return name.ends_with(&format!("_{heads}_512")) || name.ends_with("_64_256");
        }
        // HCA group output is 8192/TP, MLA output is 16384.
        if name.starts_with("ernie55f_gate") {
            return name == format!("ernie55f_gate{}", 8192 / tp) || name == "ernie55f_gate16384";
        }
        true
    }).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;
    #[test]
    fn whole_owned_mla_and_split_hca_select_distinct_vha_geometry() {
        let one = rank_contracts(1).unwrap();
        let two = rank_contracts(2).unwrap();
        for (rank, heads) in [(one, 64), (two, 32)] {
            assert!(rank.iter().any(|c| c.name == format!("ernie55f_hca{heads}")));
            assert!(rank.iter().any(|c| c.name == format!("ernie55f_vha_apply_{heads}_512")
                && c.pointers.contains(&"phase")));
            assert!(rank.iter().any(|c| c.name == "ernie55f_vha_apply_64_256"
                && !c.pointers.contains(&"phase")));
        }
    }

    #[test]
    fn hca_contracts_require_split_scratch_and_runtime_sm_count() {
        for (name, heads, per_row) in [("ernie55f_hca64", 64usize, 264_192u64), ("ernie55f_hca32", 32usize, 132_096u64)] {
            let contract = TARGET_CONTRACTS.iter().copied().find(|c| c.name == name).unwrap();
            let capacity = 128u32;
            let mut spec = ProgramSpec {
                name: name.into(),
                pointers: contract.pointers.iter().map(|s| (*s).to_owned()).collect(),
                scalar_kinds: b"ii".to_vec(),
                scratch: [("scratch".into(), per_row * u64::from(capacity))].into(),
                capacity_rows: capacity,
                geometry: serde_json::json!({
                    "heads": heads,
                    "compress_ratio": 128,
                    "window": 128,
                    "max_splits": 4,
                    "split_chunk": 64,
                    "partial_fmt": "fp16",
                    "runtime_sm_count": true,
                }),
            };
            contract.validate(&spec, 64).unwrap();
            spec.scratch.insert("scratch".into(), per_row * u64::from(capacity) - 1);
            assert!(contract.validate(&spec, 64).is_err());
            spec.scratch = [("scratch".into(), per_row * u64::from(capacity))].into();
            spec.geometry["runtime_sm_count"] = serde_json::json!(false);
            assert!(contract.validate(&spec, 64).is_err());
        }
    }

    #[test]
    #[ignore = "reads the approved E2 CPU export manifest"]
    fn approved_manifest_matches_runtime_contracts() -> Result<()> {
        let path = std::env::var("CUTEAFD_ERNIE_E2_MANIFEST")?;
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let entries = manifest["programs"].as_array().unwrap();
        for c in TARGET_CONTRACTS {
            let entry = entries.iter().find(|e| e["name"] == c.name).context(c.name)?;
            let spec = ProgramSpec {
                name: c.name.into(),
                pointers: entry["pointers"].as_array().unwrap().iter()
                    .map(|p| p["name"].as_str().unwrap().to_owned()).collect(),
                scalar_kinds: entry["scalars"].as_array().unwrap().iter()
                    .map(|s| { assert_eq!(s["type"], "int32"); b'i' }).collect(),
                scratch: serde_json::from_value(entry["scratch_bytes_at_capacity"].clone())?,
                capacity_rows: u32::try_from(entry["capacity_rows"].as_u64().unwrap())?,
                geometry: entry["geometry"].clone(),
            };
            c.validate(&spec, spec.capacity_rows as usize)?;
        }
        Ok(())
    }
}
