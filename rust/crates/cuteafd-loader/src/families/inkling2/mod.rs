//! Inkling 2 Small checkpoint facts. Execution uses the shared engine contracts.
pub mod admission;
pub mod config;
pub mod experts;
pub mod execution;
pub mod weight_layout;
pub mod verify;
pub mod conv;
pub mod draft;
pub use config::{Inkling2Config, Inkling2MtpConfig, Inkling2VisionConfig};

/// Global KV records for Inkling 2 Small and Inkling 2 Mini when a launch names none (`GQA_KV_CACHE=i8`).
pub const DEFAULT_KV: cuteafd_core::GqaRowServingLayout = cuteafd_core::GqaRowServingLayout::I8;
/// Sliding-window ring records for Inkling 2 Small and Inkling 2 Mini when a launch names none (`SWA_KV_CACHE=i8`).
pub const DEFAULT_SWA_KV: cuteafd_core::GqaRowServingLayout = cuteafd_core::GqaRowServingLayout::I8;

/// Record-dependent target exports must agree with the selected global
/// format, independently selected local ring, head partition and bound decode capacities.
/// Other target operations retain the existing offline code-estimate policy.
pub fn selected_target_program(name: &str, mini: bool, parts: usize, decode_rows: usize,
    global: cuteafd_core::GqaRowServingLayout, swa: cuteafd_core::GqaRowServingLayout) -> bool {
    use cuteafd_core::GqaRowServingLayout as Layout;
    let family = if mini { "inkling2_mini" } else { "inkling2" };
    if cuteafd_core::coordinator_programs::program_namespace(name) != Some(family) {
        return false;
    }
    let Some(op) = name.strip_prefix(family).and_then(|name| name.strip_prefix('_')) else {
        return false;
    };
    let tp = if parts == 2 { "_tp2" } else { "" };
    if op.starts_with("kv_pack_") {
        return [swa, global].into_iter().any(|format|
            ["bf16", "f32"].into_iter().any(|precision|
                op == format!("kv_pack_{}_{}_v2{tp}", format.program_tag(), precision)));
    }
    if op.starts_with("global_attention_") || op.starts_with("local_attention_") {
        let cap = if decode_rows > 64 { 128 } else { 64 };
        return [("local", swa), ("global", global)].into_iter().any(|(kind, format)| {
            let tag = format.program_tag();
            op == format!("{kind}_attention_prefill_{tag}_v2_m4096{tp}")
                || op == format!("{kind}_attention_decode_{tag}_v2_m{cap}{tp}")
                || (mini && cap == 128 && op == format!("{kind}_attention_decode_{tag}_v2_m64{tp}"))
        });
    }
    if mini && op.starts_with("attn_prep_") {
        return ["replay", "strided"].into_iter().any(|route|
            (swa == Layout::Bf16 && op == format!("attn_prep_local_bf16_{route}"))
                || (global.legacy().is_some() && op == format!("attn_prep_global_{}_{route}", global.program_tag())));
    }
    true
}

/// Require the exact native writers and readers the rank will bind before charging their code.
pub fn validate_integer_target_records(manifest: Option<&serde_json::Value>, mini: bool,
    parts: usize, decode_rows: usize, global: cuteafd_core::GqaRowServingLayout,
    swa: cuteafd_core::GqaRowServingLayout) -> anyhow::Result<()> {
    execution::validate_global_format(global)?;
    execution::validate_swa_format(swa)?;
    if global.legacy().is_some() && swa.legacy().is_some() {
        return Ok(());
    }
    let family = if mini { "inkling2_mini" } else { "inkling2" };
    let suffix = if parts == 2 { "_tp2" } else { "" };
    let capacity = if decode_rows > 64 { 128 } else { 64 };
    let mut required = std::collections::BTreeSet::new();
    for (kind, record) in [("local", swa), ("global", global)] {
        if record.legacy().is_some() { continue; }
        let tag = record.program_tag();
        for precision in ["bf16", "f32"] {
            required.insert(format!("{family}_kv_pack_{tag}_{precision}_v2{suffix}"));
        }
        required.insert(format!("{family}_{kind}_attention_prefill_{tag}_v2_m4096{suffix}"));
        required.insert(format!("{family}_{kind}_attention_decode_{tag}_v2_m{capacity}{suffix}"));
        if mini && capacity == 128 {
            required.insert(format!("{family}_{kind}_attention_decode_{tag}_v2_m64"));
        }
    }
    let entries = manifest.and_then(|m| m["programs"].as_array())
        .ok_or_else(|| anyhow::anyhow!("{family}: integer target requires a native program manifest"))?;
    let mut seen = std::collections::BTreeSet::new();
    for entry in entries {
        let Some(name) = entry["name"].as_str().filter(|n| required.contains(*n)) else { continue; };
        anyhow::ensure!(seen.insert(name), "{family}: duplicate selected integer target export {name}");
        cuteafd_ffi::inkling2::records::validate_entry(name, entry)?;
    }
    for name in required {
        anyhow::ensure!(seen.contains(name.as_str()), "{family}: missing selected integer target export {name}");
    }
    Ok(())
}

/// Existing recurrent stores have exactly two physical ABIs on the frozen
/// pin. Reject other store stems rather than loading a neighboring variant.
/// The portable draft projection family is format-independent.
pub fn selected_draft_program(name: &str, recurrent: Option<(cuteafd_core::GqaPlaneKvLayout, usize)>) -> bool {
    use cuteafd_ffi::recurrent_draft::Op;
    let Some((format, heads)) = recurrent else { return false; };
    if !name.starts_with("inkling_draft_") { return false; }
    if name.starts_with("inkling_draft_kv_store_") {
        // The integer writer consumes the same BF16 projections directly in the native library.
        if format == cuteafd_core::GqaPlaneKvLayout::I8 { return false; }
        return Op::Store { kv_heads: heads, fp8: format == cuteafd_core::GqaPlaneKvLayout::Fp8 }
            .name().is_ok_and(|selected| name == selected);
    }
    true
}

#[cfg(test)]
mod program_selection_tests {
    use super::*;
    use cuteafd_core::{GqaPlaneKvLayout, GqaRowServingLayout as Layout, PhysicalKvLayout};

    #[test]
    fn bms_targets_are_not_admitted_by_existing_k1_exports() -> anyhow::Result<()> {
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/inkling2_integer_records.json"))?;
        assert_eq!((DEFAULT_KV, DEFAULT_SWA_KV), (Layout::I8, Layout::I8));
        for &layout in Layout::BMS {
            assert!(matches!(Layout::resolve(layout.format()),
                Err(cuteafd_core::KvFormatError::NeedsBmsRollout { .. })));
            for mini in [false, true] {
                for parts in if mini { vec![1] } else { vec![1, 2] } {
                    for rows in [64, 128] {
                        assert!(validate_integer_target_records(Some(&manifest), mini, parts,
                            rows, layout, Layout::I8).unwrap_err().to_string().contains("BMS"));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn installed_integer_target_set_requires_the_exact_selected_writers_and_readers() -> anyhow::Result<()> {
        use cuteafd_core::GqaRowServingLayout as Layout;
        // Actual Pin 54 compiler records, including the unrelated Small TP2 local-ring reader.
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/inkling2_integer_records.json"))?;
        let validate = |m: &serde_json::Value| super::validate_integer_target_records(
            Some(m), true, 1, 128, Layout::I8I4, Layout::Bf16);
        validate(&manifest)?;
        let entries = manifest["programs"].as_array().unwrap();
        for (index, entry) in entries.iter().enumerate() {
            let name = entry["name"].as_str().unwrap();
            let mut missing = manifest.clone();
            missing["programs"].as_array_mut().unwrap().remove(index);
            if !name.starts_with("inkling2_mini_") {
                validate(&missing)?;
                cuteafd_ffi::inkling2::records::validate_entry(name, entry)?;
                let mut bad_ring = entry.clone();
                bad_ring["pointers"][2]["shape"] = "[rings*1088,2144]".into();
                assert!(cuteafd_ffi::inkling2::records::validate_entry(name, &bad_ring).is_err());
                continue;
            }
            assert!(validate(&missing).unwrap_err().to_string().contains(name));
            let mut duplicate = manifest.clone();
            duplicate["programs"].as_array_mut().unwrap().push(entry.clone());
            assert!(validate(&duplicate).is_err());
            for (field, value) in [("role", "out"), ("shape", "[bad]"), ("dtype", "int64")] {
                let mut corrupt = manifest.clone();
                corrupt["programs"][index]["pointers"][0][field] = value.into();
                assert!(validate(&corrupt).is_err(), "{name} {field}");
            }
            let mut corrupt = manifest.clone();
            corrupt["programs"][index]["geometry"]["record_bytes"] = 2144.into();
            assert!(validate(&corrupt).is_err(), "{name} record geometry");
        }
        assert!(super::validate_integer_target_records(None, true, 1, 64, Layout::I8I4, Layout::Bf16).is_err());
        super::validate_integer_target_records(None, true, 1, 64, Layout::Fp8, Layout::Bf16)?;
        Ok(())
    }

    #[test]
    fn target_record_inventory_keeps_only_bound_global_ring_and_capacity() {
        for mini in [false, true] {
            for parts in if mini { vec![1] } else { vec![1, 2] } {
                let family = if mini { "inkling2_mini" } else { "inkling2" };
                let tp = if parts == 2 { "_tp2" } else { "" };
                for &format in Layout::ALL {
                    for swa in [Layout::Bf16, Layout::I8] {
                        let keep = |op: &str| selected_target_program(&format!("{family}_{op}"), mini, parts, 128, format, swa);
                        for &variant in Layout::ALL {
                            let tag = variant.program_tag();
                            assert_eq!(keep(&format!("kv_pack_{tag}_f32_v2{tp}")), variant == swa || variant == format);
                            assert_eq!(keep(&format!("local_attention_decode_{tag}_v2_m128{tp}")), variant == swa);
                            assert_eq!(keep(&format!("global_attention_decode_{tag}_v2_m128{tp}")), variant == format);
                            assert_eq!(keep(&format!("global_attention_decode_{tag}_v2_m64{tp}")), mini && variant == format);
                            assert_eq!(keep(&format!("global_attention_prefill_{tag}_v2_m4096{tp}")), variant == format);
                        }
                        assert!(!keep(&format!("global_attention_decode_{}_v2_m256{tp}", format.program_tag())));
                        if mini {
                            assert_eq!(keep("attn_prep_local_bf16_replay"), swa == Layout::Bf16);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn recurrent_inventory_cannot_load_a_second_record_or_wrong_head_partition() {
        for heads in [4, 8] {
            for format in [GqaPlaneKvLayout::Bf16, GqaPlaneKvLayout::Fp8, GqaPlaneKvLayout::I8] {
                let keep = |name: &str| selected_draft_program(name, Some((format, heads)));
                for candidate_heads in [4, 8] {
                    for candidate in ["bf16", "fp8", "i8", "i4"] {
                        let name = format!("inkling_draft_kv_store_k{candidate_heads}_{candidate}");
                        assert_eq!(keep(&name), format != GqaPlaneKvLayout::I8 && heads == candidate_heads && candidate == format.to_string());
                    }
                }
                assert!(keep("inkling_draft_recurrent_gate"));
                assert!(!keep("inkling2_mini_global_attention_decode_fp8_v2_m64"));
            }
        }
        assert!(!selected_draft_program("inkling_draft_kv_store_k8_bf16", None));
    }
}
