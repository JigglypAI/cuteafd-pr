//! Hy4-flash's two MLA record choices and the programs that read or write them, by launch.
//! DSA layers (and the DFly2 drafter, which recalls only DSA layers) use one record, the
//! SWA-512 rings and their prefix marks the other, and each layer kind has its own writer.

use crate::families::hy4_records::{RecordPrograms, RecordScope};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{KvPrecision, MlaKvFormat, MlaKvLayout, PhysicalKvLayout, HY4_FLASH_K2_MLA_KV_SERVING};

/// The records one launch stores: `dsa` on full-history layers, `swa` on the SWA-512 rings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvFormats {
    pub dsa: MlaKvLayout,
    pub swa: MlaKvLayout,
}

impl KvFormats {
    /// `MLA_KV_CACHE=dsa` with `SWA_KV_CACHE=swa` (`default`: the family's, not named by the
    /// launch). The ring keeps the DSA records' RoPE key. It takes `bf16` or `i8` (a window has
    /// no `i4` record); `fp8` only as the DSA layers' own FP8 record. Until this build serves
    /// Hy4-flash's integer records (`serving`) both kinds store one BF16 or FP8 record.
    pub fn resolve(dsa: MlaKvLayout, swa: KvPrecision, default: bool, serving: bool) -> Result<Self> {
        let rope = dsa.format().rope;
        let dsa = dsa.k2_int_with("hy4_flash", serving)?;
        ensure!(swa != KvPrecision::I4, "hy4_flash SWA-512 rings have no i4 record \
            (SWA_KV_CACHE: bf16, i8; fp8 with MLA_KV_CACHE=fp8)");
        let ring = MlaKvLayout::resolve(MlaKvFormat { content: swa, rope })
            .with_context(|| format!("hy4_flash SWA_KV_CACHE={swa} keeps MLA_KV_CACHE={dsa}'s {rope} RoPE key"))?
            .k2_int_with("hy4_flash SWA-512", serving)?;
        if ring != dsa {
            ensure!(serving, "hy4_flash sliding-window layers store the MLA_KV_CACHE format today: \
                SWA_KV_CACHE={swa}{} and MLA_KV_CACHE={} must match", if default { " (default)" } else { "" },
                dsa.format().content);
            ensure!(swa != KvPrecision::Fp8, "hy4_flash SWA_KV_CACHE=fp8 is only the MLA layers' own FP8 \
                record (SWA rings take bf16 or i8 with MLA_KV_CACHE={dsa})");
        }
        Ok(Self { dsa, swa: ring })
    }

    /// The records of a serve or golden command line: without `--swa-kv-cache` the rings store
    /// the DSA record, so an `i4` DSA record has to name the ring's.
    pub fn launch(dsa: MlaKvLayout, swa: Option<KvPrecision>) -> Result<Self> {
        Self::resolve(dsa, swa.unwrap_or(dsa.format().content), false, HY4_FLASH_K2_MLA_KV_SERVING)
    }
}

fn prefix(tp: usize) -> &'static str { if tp == 1 { "hy4f" } else { "hy4f2" } }

/// Every KV program that a launch of `formats` and `scope` loads, with its record.
pub fn record_programs(formats: KvFormats, scope: RecordScope) -> RecordPrograms {
    let KvFormats { dsa, swa } = formats;
    let (tag, ring) = (dsa.program_tag(), swa.program_tag());
    let target = prefix(scope.gpus);
    let mut names = vec![
        (format!("{target}_mla_rank_norm_pack_{tag}"), dsa),
        (format!("{target}_mla_rank_norm_pack_{ring}"), swa),
        (format!("{target}_mla_dsa_decode_{tag}"), dsa),
        (format!("{target}_mla_swa_decode_{ring}"), swa),
        (format!("{target}_mla_swa_extend_{ring}"), swa),
    ];
    if scope.context_split {
        names.extend([0, 16].map(|head| (format!("{target}_mla_dsa_partial_{tag}_h{head}"), dsa)));
        names.push((format!("{target}_paged_staging_gather_kv_{tag}"), dsa));
    }
    if let Some(tp) = scope.draft_tp {
        names.extend(draft_record_programs(dsa, tp));
    }
    names.into_iter().collect()
}

/// The DFly2 drafter's KV programs over `tp` ranks: it recalls, gathers and extends DSA records.
pub fn draft_record_programs(dsa: MlaKvLayout, tp: usize) -> RecordPrograms {
    let (draft, tag) = (prefix(tp), dsa.program_tag());
    // Recall gathers run once per rank from the TP1 set.
    [format!("{draft}_mla_rank_norm_pack_{tag}"), format!("{draft}_draft_attention_{tag}"),
        format!("hy4f_draft_gather_{tag}")].into_iter().map(|name| (name, dsa)).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::families::hy4_records::{assert_each_program_is_required, assert_published};
    use std::collections::BTreeSet;

    /// Every pair this family can store.
    pub(crate) fn pairs() -> Vec<KvFormats> {
        MlaKvLayout::ALL.iter().flat_map(|&dsa| KvPrecision::ALL.into_iter()
            .filter_map(move |swa| KvFormats::resolve(dsa, swa, false, true).ok())).collect()
    }

    fn scopes() -> Vec<RecordScope> {
        [(1, false, 1), (2, false, 1), (2, false, 2), (2, true, 1), (2, true, 2)].into_iter()
            .flat_map(|(gpus, context_split, tp)| [None, Some(tp)].map(|draft_tp| RecordScope { gpus, context_split, draft_tp }))
            .collect()
    }

    /// Every integer program that some launch of this family needs.
    pub(crate) fn integer_programs() -> RecordPrograms {
        pairs().into_iter().flat_map(|formats| scopes().into_iter().flat_map(move |scope| record_programs(formats, scope)))
            .filter(|(_, layout)| layout.int().is_some()).collect()
    }

    #[test]
    fn installed_bf16_and_fp8_programs_record_their_formats() {
        // Today's BF16 and FP8 launches must keep starting under the daemon's record check.
        let mut checked = BTreeSet::new();
        for layout in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
            for scope in scopes() {
                let programs = record_programs(KvFormats { dsa: layout, swa: layout }, scope);
                assert_published(&programs).unwrap_or_else(|error| panic!("{layout:?} {scope:?}: {error:#}"));
                checked.extend(programs.into_keys());
            }
        }
        assert_eq!(checked.len(), 28, "{checked:?}");
    }

    #[test]
    fn only_storable_dsa_and_swa_pairs_resolve() {
        use MlaKvLayout::*;
        let expected = [(Bf16, Bf16), (Bf16, I8), (Fp8, Bf16), (Fp8, Fp8), (Fp8, I8), (I8, Bf16), (I8, I8),
            (I8RopeI8, I8RopeI8), (I4, Bf16), (I4, I8), (I4RopeI8, I8RopeI8)];
        let found = pairs().iter().map(|pair| (pair.dsa, pair.swa)).collect::<Vec<_>>();
        assert_eq!(found, expected);
        // Off: one BF16 or FP8 record for both kinds, exactly as before.
        for &dsa in MlaKvLayout::ALL {
            for swa in KvPrecision::ALL {
                let pair = KvFormats::resolve(dsa, swa, false, false).ok().map(|pair| (pair.dsa, pair.swa));
                assert_eq!(pair, (dsa.int().is_none() && dsa.format().content == swa).then_some((dsa, dsa)), "{dsa:?} {swa:?}");
            }
        }
        // A command line that names only the DSA record keeps one record for both.
        for dsa in [Bf16, Fp8] { assert_eq!(KvFormats::launch(dsa, None).unwrap(), KvFormats { dsa, swa: dsa }); }
        assert_eq!(KvFormats::launch(I8, None).is_ok(), HY4_FLASH_K2_MLA_KV_SERVING);
        assert!(KvFormats::resolve(I4, I4.format().content, false, true).unwrap_err().to_string().contains("no i4 record"));
    }

    #[test]
    fn record_programs_are_the_exporters_names_and_follow_each_layer_kind() {
        // `export_b12x_hy4_aot.kv_builders` for hy4f and hy4f2: 48 integer programs.
        let mut all = BTreeSet::new();
        for tag in ["i8", "i8_i8", "i4", "i4_i8"] {
            for stem in ["hy4f_mla_rank_norm_pack_T", "hy4f_mla_dsa_decode_T", "hy4f_draft_attention_T", "hy4f_draft_gather_T",
                "hy4f2_mla_rank_norm_pack_T", "hy4f2_mla_dsa_decode_T", "hy4f2_draft_attention_T", "hy4f2_mla_dsa_partial_T_h0",
                "hy4f2_mla_dsa_partial_T_h16", "hy4f2_paged_staging_gather_kv_T"] {
                all.insert(stem.replace('T', tag));
            }
        }
        for tag in ["i8", "i8_i8"] {
            for tp in ["hy4f", "hy4f2"] {
                for mode in ["decode", "extend"] { all.insert(format!("{tp}_mla_swa_{mode}_{tag}")); }
            }
        }
        assert_eq!(all.len(), 48);
        let mut used = BTreeSet::new();
        for formats in pairs() {
            for scope in scopes() {
                let programs = record_programs(formats, scope);
                for (name, &layout) in &programs {
                    // SWA readers take the ring's record; every other reader and gather the DSA one.
                    if name.contains("_swa_") { assert_eq!(layout, formats.swa, "{name}"); }
                    else if !name.contains("rank_norm_pack") { assert_eq!(layout, formats.dsa, "{name}"); }
                    assert!(name.contains(&format!("_{}", layout.program_tag())), "{name} {layout:?}");
                    if layout.int().is_some() { used.insert(name.clone()); }
                }
                // Both layer kinds have a writer of their own record.
                let target = prefix(scope.gpus);
                for layout in [formats.dsa, formats.swa] {
                    assert_eq!(programs.get(&format!("{target}_mla_rank_norm_pack_{}", layout.program_tag())), Some(&layout));
                }
            }
        }
        assert_eq!(used, all);
    }

    #[test]
    fn every_integer_program_of_a_pair_is_required() {
        for formats in pairs() {
            for scope in scopes() { assert_each_program_is_required("Hy4-flash", &record_programs(formats, scope)); }
        }
    }
}
