//! The programs of each MLA record of Kimi K3 / K3.1, by full export name.
use std::collections::BTreeSet;

use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};

use crate::placement::ProgramSet;

/// Every Kimi K3 / K3.1 program that reads or writes `record` pages, by full name: readers,
/// context partials, gathers, writers, and the MLA DFlash2 drafters' windowed rings (no `i4` and
/// no `i8` RoPE there). A name has the record's [`MlaKvLayout::program_suffix`] in a fixed place,
/// often mid-name, so no prefix or suffix rule finds it: `_fp8_weights` names a weight format and
/// `_kv576`/`_kv640` a stride.
pub fn record_programs(record: MlaKvLayout) -> Vec<String> {
    let tag = record.program_suffix();
    let mut names = Vec::new();
    for heads in ["", "_h96"] {
        for rows in [64, 128] {
            names.extend(["decode", "verify"].map(|mode| format!("kimik3_dense_mla_{mode}{heads}{tag}_m{rows}")));
        }
        names.push(format!("kimik3_dense_mla_extend{heads}{tag}_m4096"));
        names.extend([64, 128, 4096].map(|rows| format!("kimik31_sparse_mla{heads}{tag}_m{rows}")));
    }
    for begin in [0, 48] {
        for rows in [64, 128] {
            names.extend([8, 16].map(|tile| format!("kimik3_mla_partial{tag}_h{begin}_t{tile}_m{rows}")));
        }
        names.extend([64, 128, 4096].map(|rows| format!("kimik31_sparse_mla_partial{tag}_h{begin}_m{rows}")));
    }
    for family in ["kimik3", "kimik31"] {
        names.push(format!("{family}_paged_staging_gather{tag}"));
        names.push(format!("{family}_mla_packed_rank_norm{tag}_m4096"));
    }
    for prefix in ["", "kimik31_"] {
        names.extend([576, 640].map(|stride| format!("{prefix}mla_rank_norm_kv{stride}{tag}_m4096")));
    }
    if matches!(record, MlaKvLayout::Bf16 | MlaKvLayout::Fp8 | MlaKvLayout::I8) {
        for weights in ["", "_fp8_weights"] {
            names.push(format!("kimik3_mla_draft_producer{weights}{tag}_m64"));
            names.push(format!("kimik31_mla_draft_producer{weights}_causal_h96{tag}_m64"));
        }
        for window in ["full", "w4096"] {
            names.extend(["attention", "partial"].map(|op| format!("kimik3_mla_draft_{op}_{window}{tag}_m64")));
        }
        names.push(format!("kimik31_mla_draft_attention_causal_w1024{tag}_m64"));
    }
    names
}

/// The [`record_programs`] of every integer record. BF16 and FP8 launches, the only ones served
/// ([`cuteafd_core::KIMI_K2_MLA_KV_SERVING`]), neither classify nor are charged for them.
pub fn integer_record_programs() -> BTreeSet<String> {
    MlaKvLayout::ALL.iter().filter(|record| record.int().is_some())
        .flat_map(|record| record_programs(*record)).collect()
}

/// `set` without the [`integer_record_programs`]: the module charge of a BF16 or FP8 launch,
/// the same for the planner and serve.
pub fn launch_programs(mut set: ProgramSet) -> ProgramSet {
    let integer = integer_record_programs();
    set.names.retain(|name| !integer.contains(name));
    set.scratch.retain(|(name, _)| !integer.contains(name));
    set
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::{Context, Result};

    /// The published all-family manifest of the placement inputs (`cpu-gate`'s).
    fn installed_manifest() -> Result<serde_json::Value> {
        let path = cuteafd_core::paths::placement_inputs_manifest().context("CuteAFD builds root unavailable")?;
        Ok(serde_json::from_slice(&std::fs::read(&path)
            .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?)
    }

    const FAMILIES: [&[&str]; 4] = [&["kimik3"], &["kimik3", "kimi"], &["kimik3", "kimik31"],
        &["kimik3", "kimik31", "kimi"]];

    #[test]
    fn installed_kimi_record_programs_are_exactly_the_listed_ones() -> Result<()> {
        let manifest = installed_manifest()?;
        let programs = manifest["programs"].as_array().context("installed program inventory")?;
        let published: BTreeSet<&str> = programs.iter().filter_map(|p| p["name"].as_str()).collect();
        let fp8_pages: BTreeSet<&str> = programs.iter().filter(|p| {
            let geometry = &p["geometry"];
            geometry["kv_cache"] == "fp8" || (p["op"] == "paged_staging_gather"
                && geometry["row_bytes"] == MlaKvLayout::Fp8.record_bytes())
        }).filter_map(|p| p["name"].as_str())
            .filter(|name| ["kimik3_", "kimik31_", "mla_"].iter().any(|prefix| name.starts_with(prefix))).collect();
        let listed = record_programs(MlaKvLayout::Fp8);
        assert_eq!(listed.iter().map(String::as_str).collect::<BTreeSet<_>>(), fp8_pages, "listed vs published FP8");
        assert_eq!(listed.len(), fp8_pages.len(), "a name is listed twice");
        for name in record_programs(MlaKvLayout::Bf16) {
            assert!(published.contains(name.as_str()), "{name} is not published");
        }
        // Every integer record is published, each program once. The names are this file's, not the
        // exporter's table, so a name missing or changed on either side fails.
        let integer = integer_record_programs();
        assert_eq!(integer.len(), 161, "unique integer-record programs");
        let exported = programs.iter().filter_map(|p| p["name"].as_str()).filter(|name| integer.contains(*name))
            .collect::<Vec<_>>();
        assert_eq!(exported.len(), integer.len(), "integer-record programs published");
        assert_eq!(exported.into_iter().collect::<BTreeSet<_>>(), integer.iter().map(String::as_str).collect());
        // Nor does the publication have a Kimi integer record this list does not.
        let unlisted = programs.iter().filter(|p| p["geometry"]["kv_cache"].as_str().is_some_and(|kv| kv.starts_with('i')))
            .filter_map(|p| p["name"].as_str()).filter(|name| ["kimik3_", "kimik31_", "mla_"].iter()
                .any(|prefix| name.starts_with(prefix)) && !integer.contains(*name)).collect::<Vec<_>>();
        assert!(unlisted.is_empty(), "unlisted Kimi integer-record programs: {unlisted:?}");
        Ok(())
    }

    #[test]
    fn installed_kimi_launches_are_charged_the_same_with_integer_records_added() -> Result<()> {
        let (manifest, mixed) = crate::plan::testing::kimi_record_manifests(&installed_manifest()?);
        for families in FAMILIES {
            let published = ProgramSet::from_manifest(&manifest, families);
            assert_eq!(launch_programs(published.clone()), published, "{families:?}: today's set changed");
            let launch = launch_programs(ProgramSet::from_manifest(&mixed, families));
            assert_eq!(launch, published, "{families:?}: an integer record joined the set");
            assert_eq!(launch.module_bytes(), published.module_bytes(), "{families:?}: module charge");
            // Serve builds its set from the program table's names.
            let names = mixed["programs"].as_array().unwrap().iter().map(|p| p["name"].as_str().unwrap());
            let serve = launch_programs(ProgramSet::from_names(families, names));
            assert_eq!(serve.names, launch.names, "{families:?}: planner and serve differ");
        }
        // Unfiltered, the records do change the charge, so the filter is what keeps it.
        for families in FAMILIES {
            assert!(ProgramSet::from_manifest(&mixed, families).module_bytes()
                > ProgramSet::from_manifest(&manifest, families).module_bytes(), "{families:?}");
        }
        Ok(())
    }
}
