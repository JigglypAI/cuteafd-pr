//! The Hy4 programs that read or write KV records, by launch. The daemon loads exactly these
//! for the launch's record.

use crate::families::hy4_records::{RecordPrograms, RecordScope};
use cuteafd_core::MlaKvLayout;

fn prefix(tp: usize) -> &'static str { if tp == 1 { "hy4" } else { "hy42" } }

/// Every KV program of `layout` that a launch of `scope` loads.
pub fn record_programs(layout: MlaKvLayout, scope: RecordScope) -> RecordPrograms {
    let tag = layout.program_tag();
    let target = prefix(scope.gpus);
    let mut names = vec![format!("{target}_mla_rank_norm_pack_{tag}"), format!("{target}_mla_dsa_decode_{tag}")];
    if scope.context_split {
        names.extend([0, 32].map(|head| format!("{target}_mla_dsa_partial_{tag}_h{head}")));
        names.push(format!("{target}_paged_staging_gather_kv_{tag}"));
    }
    if let Some(tp) = scope.draft_tp {
        let draft = prefix(tp);
        names.push(format!("{draft}_mla_rank_norm_pack_{tag}"));
        names.push(format!("{draft}_draft_attention_{tag}"));
        // Recall gathers run once per rank from the TP1 set.
        names.push(format!("hy4_draft_gather_{tag}"));
    }
    names.into_iter().map(|name| (name, layout)).collect()
}

/// Every program of `layout` in any launch.
#[cfg(test)]
pub(crate) fn all_record_programs(layout: MlaKvLayout) -> RecordPrograms {
    [(1, false), (2, true)].into_iter().flat_map(|(gpus, context_split)|
        record_programs(layout, RecordScope { gpus, context_split, draft_tp: Some(gpus) })).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::hy4_records::{assert_each_program_is_required, exported_manifest, require_installed};
    use cuteafd_core::PhysicalKvLayout;
    use std::collections::BTreeSet;

    const SCOPES: [RecordScope; 6] = [
        RecordScope { gpus: 1, context_split: false, draft_tp: None },
        RecordScope { gpus: 1, context_split: false, draft_tp: Some(1) },
        RecordScope { gpus: 2, context_split: false, draft_tp: Some(1) },
        RecordScope { gpus: 2, context_split: false, draft_tp: Some(2) },
        RecordScope { gpus: 2, context_split: true, draft_tp: Some(1) },
        RecordScope { gpus: 2, context_split: true, draft_tp: Some(2) },
    ];

    #[test]
    fn record_programs_are_the_exporters_names() {
        // `export_b12x_hy4_aot.kv_builders` for hy4 and hy42: ten stems per integer record, 40 in all.
        let mut all = BTreeSet::new();
        for tag in ["i8", "i8_i8", "i4", "i4_i8"] {
            for stem in ["hy4_mla_rank_norm_pack_T", "hy4_mla_dsa_decode_T", "hy4_draft_attention_T", "hy4_draft_gather_T",
                "hy42_mla_rank_norm_pack_T", "hy42_mla_dsa_decode_T", "hy42_draft_attention_T", "hy42_mla_dsa_partial_T_h0",
                "hy42_mla_dsa_partial_T_h32", "hy42_paged_staging_gather_kv_T"] {
                all.insert(stem.replace('T', tag));
            }
        }
        assert_eq!(all.len(), 40);
        let integer = || MlaKvLayout::ALL.iter().copied().filter(|layout| layout.int().is_some());
        assert_eq!(integer().flat_map(|layout| SCOPES.map(|scope| record_programs(layout, scope)))
            .flat_map(|programs| programs.into_keys()).collect::<BTreeSet<_>>(), all);
        assert_eq!(integer().flat_map(|layout| all_record_programs(layout).into_keys()).collect::<BTreeSet<_>>(), all);
        // Two records never share a program, so a launch cannot load another record's.
        for &a in MlaKvLayout::ALL {
            for &b in MlaKvLayout::ALL.iter().filter(|b| **b != a) {
                for scope in SCOPES {
                    let other = record_programs(b, scope);
                    assert!(record_programs(a, scope).keys().all(|name| !other.contains_key(name)), "{a:?} {b:?}");
                }
            }
        }
    }

    #[test]
    fn an_integer_record_needs_every_program_compiled_for_it() {
        for &layout in MlaKvLayout::ALL.iter().filter(|layout| layout.int().is_some()) {
            for scope in SCOPES { assert_each_program_is_required("Hy4", &record_programs(layout, scope)); }
        }
    }

    #[test]
    fn installed_bf16_and_fp8_programs_record_their_formats() {
        // Today's BF16 and FP8 launches must keep starting under the daemon's record check.
        let mut checked = BTreeSet::new();
        for layout in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
            for scope in SCOPES.into_iter().chain([
                RecordScope { gpus: 2, context_split: false, draft_tp: None },
                RecordScope { gpus: 2, context_split: true, draft_tp: None }]) {
                let programs = record_programs(layout, scope);
                crate::families::hy4_records::assert_published(&programs).unwrap_or_else(|error| panic!("{layout:?} {scope:?}: {error:#}"));
                checked.extend(programs.into_keys());
            }
        }
        assert_eq!(checked.len(), 20, "{checked:?}");
    }

    #[test]
    fn only_integer_records_need_the_installed_manifest_at_admission() {
        let programs = |layout| record_programs(layout, SCOPES[5]);
        for layout in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] { require_installed("Hy4", None, &programs(layout)).unwrap(); }
        let error = require_installed("Hy4", None, &programs(MlaKvLayout::I8)).unwrap_err().to_string();
        assert!(error.contains("PROGRAMS.json"), "{error}");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("PROGRAMS.json");
        // Today's builds: FP8 programs only.
        std::fs::write(&path, exported_manifest(&programs(MlaKvLayout::Fp8)).to_string()).unwrap();
        let error = require_installed("Hy4", Some(&path), &programs(MlaKvLayout::I4)).unwrap_err().to_string();
        assert!(error.contains("no Hy4 programs") && error.contains("hy42_mla_dsa_decode_i4"), "{error}");
        std::fs::write(&path, exported_manifest(&programs(MlaKvLayout::I4)).to_string()).unwrap();
        require_installed("Hy4", Some(&path), &programs(MlaKvLayout::I4)).unwrap();
    }
}
