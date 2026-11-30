use super::{program_families, runtime_charge, Basis, MIB};
use crate::families::mimo_v2::MimoKvFormats;
use crate::placement::{inventory::loaded_code_allowance, ArchContext, ProgramSet};
use crate::placement::families::mimo_v2::admission::FLASH_MIN_BASELINE_BYTES;
use cuteafd_core::{GqaRowIntKvLayout as Int, MimoKvLayout as Legacy, MimoServingKvLayout as Record};

// Actual whole and head-split names shared by the published Flash and Pro exports.
const LEGACY: &[&str] = &[
    "ffn_m4096", "ffn_m64", "full_attention_decode_m64", "full_attention_kvint8_decode_m64",
    "full_attention_kvint8_prefill_m4096", "full_attention_prefill_m4096", "full_qkv_post",
    "full_qkv_post_kvint8", "full_qkv_projection_m4096", "full_qkv_projection_m64", "o_m4096",
    "o_m64", "o_w8_m4096", "o_w8_m64", "swa_attention_decode_m64", "swa_attention_kvfp8_decode_m64",
    "swa_attention_kvfp8_prefill_m4096", "swa_attention_kvint8_decode_m64", "swa_attention_kvint8_prefill_m4096",
    "swa_attention_prefill_m4096", "swa_qkv_post", "swa_qkv_post_kvfp8", "swa_qkv_post_kvint8",
    "swa_qkv_projection_m4096", "swa_qkv_projection_m64",
];
const WHOLE_ONLY: &[&str] = &["expert_input_quant", "head_fp8", "norm", "norm_head_split", "router_scores"];

// Tags here describe the exported ABIs independently of the runtime selector.
const FULL: &[(Record, Option<&str>)] = &[
    (Record::Legacy(Legacy::Bf16), None), (Record::Legacy(Legacy::I8), None),
    (Record::Legacy(Legacy::Fp8), Some("kvfp8")), (Record::Integer(Int::I8), Some("kv_i8")),
    (Record::Integer(Int::I8I4), Some("kv_i8_i4")), (Record::Integer(Int::I4), Some("kv_i4")),
];
const SWA: &[(Record, Option<&str>)] = &[
    (Record::Legacy(Legacy::Bf16), None), (Record::Legacy(Legacy::I8), None),
    (Record::Legacy(Legacy::Fp8), None), (Record::Integer(Int::I8), Some("kv_i8")),
];

fn expected_names(base: &str, split: bool, full: &[&str], swa: &[&str]) -> Vec<String> {
    let mut names = Vec::new();
    for peer in 0..=usize::from(split) {
        let prefix = if peer == 0 { base.to_owned() } else { format!("{base}2") };
        names.extend(LEGACY.iter().map(|stem| format!("{prefix}_{stem}")));
        if peer == 0 {
            names.extend(WHOLE_ONLY.iter().map(|stem| format!("{prefix}_{stem}")));
        }
        for (role, tags) in [("full", full), ("swa", swa)] {
            for tag in tags {
                names.extend([format!("{prefix}_{role}_qkv_post_{tag}"),
                    format!("{prefix}_{role}_attention_{tag}_decode_m64"),
                    format!("{prefix}_{role}_attention_{tag}_prefill_m4096")]);
            }
        }
    }
    names.sort();
    names
}

fn expected_bytes(count: usize) -> u64 {
    32 * MIB + 2 * MIB * (count as u64).div_ceil(16)
}

#[test]
fn flash_and_pro_code_totals_match_their_rank_and_record_inventory() {
    let capacity = 96 << 30;
    let arch = ArchContext::coordinator(capacity, None);
    for base in ["mimof", "mimop"] {
        for table_has_split in [false, true] {
            let available = expected_names(base, table_has_split, &["kvfp8", "kv_i8", "kv_i8_i4", "kv_i4"], &["kv_i8"]);
            let entries = available.iter().map(|name| serde_json::json!({"name": name})).collect::<Vec<_>>();
            let manifest = serde_json::json!({"programs": entries});
            for ranks in [1, 2] {
                let namespace_storage = program_families(base, ranks == 2);
                let namespaces = namespace_storage.iter().map(String::as_str).collect::<Vec<_>>();
                let selected_split = table_has_split && ranks == 2;
                let legacy = expected_names(base, selected_split, &[], &[]);
                for &(full, full_tag) in FULL {
                    for &(sliding, swa_tag) in SWA {
                        let formats = MimoKvFormats { full, sliding };
                        let native = full_tag.is_some() || swa_tag.is_some();
                        let selected = expected_names(base, selected_split, full_tag.as_slice(), swa_tag.as_slice());
                        let offline = ProgramSet::from_manifest_filtered(&manifest, &namespaces, |name| formats.program_enabled(name));
                        assert_eq!(offline.names, selected, "{base} TP{ranks} {formats:?} offline");

                        // Existing TP1 pending forecasts include available split names for legacy only (#106).
                        let startup_expected = if native { selected.clone() }
                            else { expected_names(base, table_has_split, &[], &[]) };
                        let startup = formats.pending_programs(base, ranks == 2, available.iter().map(String::as_str));
                        assert_eq!(startup.names, startup_expected, "{base} TP{ranks} {formats:?} startup");
                        let code_bytes = expected_bytes(selected.len());
                        assert_eq!(offline.module_bytes(), code_bytes);
                        let (bytes, basis) = if base == "mimof" && ranks == 1 {
                            (FLASH_MIN_BASELINE_BYTES + code_bytes - expected_bytes(legacy.len()),
                                if native { Basis::Estimated } else { Basis::Calibrated })
                        } else { (arch.context_bytes + code_bytes, Basis::Estimated) };
                        for rank in 0..ranks {
                            let item = runtime_charge(Some(&manifest), base, ranks, rank, capacity, formats);
                            assert_eq!((item.bytes, item.basis), (bytes, basis), "{base} TP{ranks} {formats:?} offline charge");
                            let live = loaded_code_allowance(base, "*", ranks == 2, rank as u8, &arch, Some(&startup));
                            assert_eq!((live.bytes, live.basis), (expected_bytes(startup_expected.len()), Basis::Estimated));
                            if native { assert_eq!(live.bytes, code_bytes); }
                            assert_eq!(live.pending(arch.context_bytes + live.bytes, arch.context_bytes), 0);
                        }
                    }
                }
            }
        }
    }
}
