//! Which programs the real Kimi startup loader loads, on a CPU fixture that records each load.
//! Nothing is launched and no kernel is on a GPU. Original cores only: the drafters and the
//! compact cores' `kimi_split` programs load elsewhere.

use super::device::{resolve_native_programs, NativePrograms};
use crate::shared::memory::device::Device;
use anyhow::{Context, Result};
use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};
use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, KimiFfnMode};
use cuteafd_loader::families::kimi_k3::{config::KimiK3Config, core::CoreInventory,
    records::{integer_record_programs, record_programs}};
use serde_json::{json, Value};
use std::collections::BTreeSet;

/// The names `NativePrograms::load_resolved_rows` loads for one launch, as startup calls it.
fn loaded(manifest: &Value, cfg: &KimiK3Config, format: MlaKvLayout, ranks: usize) -> Result<BTreeSet<String>> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let entries = manifest["programs"].as_array().context("program inventory")?;
    fixture.register_programs(&library, entries)?;
    let path = fixture.directory().join("PROGRAMS.json");
    std::fs::write(&path, serde_json::to_vec(manifest)?)?;
    fixture.record_program_loads(&library)?;
    let programs = library.programs()?.with_manifest_for_sms(&path, 188)?;
    let core = CoreInventory::default();
    let native = resolve_native_programs(&programs, &core, 4096, ranks)?;
    for device in 0..ranks {
        NativePrograms::load_resolved_rows(Device { library: &library, id: i32::try_from(device)? }, cfg, &programs,
            KimiFfnMode::default(), format, &core, 4096, ranks, &native, 64)?;
    }
    fixture.loaded_programs(&library, entries)
}

fn configs() -> Result<[(&'static str, KimiK3Config); 2]> {
    let k3 = cuteafd_loader::plan::testing::kimi_k3_config();
    let mut k31 = k3.clone();
    k31["model_type"] = json!("kimi_k31");
    k31["text_config"]["dsa_config"] = json!({
        "dsa_layers": k31["text_config"]["linear_attn_config"]["full_attn_layers"],
        "index_num_heads": 32, "index_head_dim": 128, "index_topk": 2048, "index_rope_dim": 0,
        "index_k_norm_type": "layernorm", "index_topk_freq": 1, "index_skip_topk_offset": 1});
    Ok([("K3", KimiK3Config::from_hf(&k3)?), ("K3.1", KimiK3Config::from_hf(&k31)?)])
}

#[test]
fn installed_bf16_and_fp8_startups_load_exactly_todays_programs() -> Result<()> {
    let path = cuteafd_core::paths::placement_inputs_manifest().context("CuteAFD builds root unavailable")?;
    let published: Value = serde_json::from_slice(&std::fs::read(&path)
        .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?;
    let (baseline, full) = cuteafd_loader::plan::testing::kimi_record_manifests(&published);
    let integer = integer_record_programs();
    let records = |format: MlaKvLayout| record_programs(format).into_iter().collect::<BTreeSet<_>>();
    for (model, cfg) in configs()? {
        for ranks in [1, 2] {
            for format in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
                let launch = format!("{model} {} {ranks} GPUs", format.label());
                let today = loaded(&baseline, &cfg, format, ranks).with_context(|| format!("{launch}: baseline"))?;
                // The launch loads its own record, so the comparison covers record programs.
                assert!(today.intersection(&records(format)).next().is_some(), "{launch}: no program of its record");
                let mixed = loaded(&full, &cfg, format, ranks).with_context(|| format!("{launch}: full set"))?;
                assert_eq!(mixed, today, "{launch}: the full set changed the programs startup loads");
                assert!(mixed.is_disjoint(&integer), "{launch}: startup loaded an integer-record program");
                let other = if format == MlaKvLayout::Bf16 { MlaKvLayout::Fp8 } else { MlaKvLayout::Bf16 };
                let stray = mixed.intersection(&records(other)).collect::<Vec<_>>();
                assert!(stray.is_empty(), "{launch}: startup loaded {} programs: {stray:?}", other.label());
            }
        }
    }
    Ok(())
}
