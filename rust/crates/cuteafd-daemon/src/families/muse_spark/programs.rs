//! The Muse Spark coordinator programs the engine binds, by exported name and
//! checked pointer order (fork `b12x/integration/cuteafd/muse.py` and
//! `_muse_attention.py` at the pinned revision; exported by
//! `python/tools/aot/export_b12x_muse_aot.py`). `muse_*` serve 128 query heads
//! (one RTX), `muse2_*` 64 per GPU (head-split TP2); geometry-free programs
//! (norms, gate, router, softcap) exist once per prefix. K6 core projections
//! are bound by package geometry (`shared/dense_trellis.rs`), not here.
use anyhow::{ensure, Result};
use cuteafd_core::{GqaRowKvLayout, GqaRowServingLayout};
use cuteafd_ffi::programs::{Program, Programs};

/// The shared rotary-table builder the sliding layers' tables come from
/// (`rope_tables_bf16` at span 64; `shared/rope.rs`).
pub(crate) const ROPE_TABLES: &str = "muse_rope_s64_plain";

/// (stem without prefix, pointer order). Head-dependent programs exist per prefix.
pub(crate) const POINTWISE: &[(&str, &[&str])] = &[
    ("embed_norm", &["x", "out"]),
    ("input_norm", &["x", "weight", "out"]),
    ("pre_ffn_norm", &["x", "weight", "out"]),
    ("pre_expert_norm", &["x", "weight", "out"]),
    ("post_attn_norm", &["x", "out"]),
    ("post_ffn_norm", &["x", "weight", "out"]),
    ("final_norm", &["x", "weight", "out"]),
    ("residual_gate", &["residual", "x", "alpha", "beta", "out"]),
    ("route_select", &["logits", "bias", "ids", "weights"]),
    ("softcap", &["logits", "out"]),
    ("router", &["x", "weight", "out"]),
    // Expert-width rows -> the shared FP8 K32 Spark wire (E 4096).
    ("expert_input_quant", &["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr"]),
    // Partials -> combined expert rows (rank sum, post-expert norm, weight, top-k sum), per reply format;
    // `rank_regions` is an i64 device table of each rank's region base (contract addendum 2026-11-01).
    ("tp_combine_bf16", &["rank_regions", "row_map", "weights", "norm", "out"]),
    ("tp_combine_nvfp4", &["rank_regions", "row_map", "weights", "norm", "out"]),
    ("tp_combine_fp8", &["rank_regions", "row_map", "weights", "norm", "out"]),
];

pub(crate) const PER_HEADS: &[(&str, &[&str])] = &[
    // q plus each row's K|V record at kv_dst + kv_slots[row] * R (contract addendum 2026-10-31).
    // cos/sin: the shared half-width table [P, 32] (contract addendum, rotary tables).
    ("qk_norm_rope_swa", &["q_raw", "k_raw", "v", "positions", "cos", "sin", "kv_slots", "q", "kv_dst"]),
    ("qk_norm_nope_full", &["q_raw", "k_raw", "v", "positions", "cos", "sin", "kv_slots", "q", "kv_dst"]),
    ("attention_output", &["attn", "gate", "out"]),
    // The shared BF16 projection exporter names its weight `w`.
    ("gate_proj", &["x", "w", "out"]),
    ("attention_full_prefill", &["q", "kv_cache", "positions", "page_table", "out", "scratch"]),
    ("attention_full_decode", &["q", "kv_cache", "positions", "page_table", "out", "scratch"]),
    ("attention_swa_prefill", &["q", "kv_step", "ring", "positions", "ring_slots", "seq_first", "out", "scratch"]),
    ("attention_swa_decode", &["q", "kv_step", "ring", "positions", "ring_slots", "seq_first", "out", "scratch"]),
    ("swa_commit", &["kv_step", "ring", "ring_slots", "seq_first"]),
];

/// The program prefix of a coordinator layout: whole heads on one RTX or a TP2 half.
pub(crate) fn prefix(ranks: usize) -> Result<&'static str> {
    match ranks {
        1 => Ok("muse"),
        2 => Ok("muse2"),
        other => anyhow::bail!("Muse Spark coordinators run one RTX or a head-split pair, not {other}"),
    }
}

/// Every program a coordinator rank binds, as (exported name, pointer order).
pub(crate) fn required(ranks: usize) -> Result<Vec<(String, &'static [&'static str])>> {
    required_with_format(ranks, cuteafd_core::GqaRowKvLayout::Bf16)
}

pub(crate) fn required_with_format(ranks: usize,
    format: cuteafd_core::GqaRowKvLayout) -> Result<Vec<(String, &'static [&'static str])>> {
    required_with_formats(ranks, format.into(), format.into())
}

pub(crate) fn required_with_formats(ranks: usize, full: GqaRowServingLayout,
    sliding: GqaRowServingLayout) -> Result<Vec<(String, &'static [&'static str])>> {
    ensure!(!matches!(sliding, GqaRowServingLayout::I4 | GqaRowServingLayout::I8I4),
        "Muse SWA may not contain i4");
    let head = prefix(ranks)?;
    Ok(POINTWISE.iter().map(|(stem, pointers)| (format!("muse_{stem}"), *pointers))
        .chain(PER_HEADS.iter().map(|(stem, pointers)| {
            (name_for_formats(head, stem, full, sliding).expect("catalogued per-heads program"), *pointers)
        })).collect())
}

/// Exact lookup, using the same catalogue and KV suffix as startup binding.
pub(crate) fn name_for(prefix: &str, stem: &str, format: GqaRowKvLayout) -> Option<String> {
    name_for_formats(prefix, stem, format.into(), format.into())
}

pub(crate) fn name_for_formats(prefix: &str, stem: &str, full: GqaRowServingLayout,
    sliding: GqaRowServingLayout) -> Option<String> {
    if POINTWISE.iter().any(|(name, _)| *name == stem) {
        Some(format!("muse_{stem}"))
    } else if PER_HEADS.iter().any(|(name, _)| *name == stem) {
        let suffix = match cuteafd_core::coordinator_programs::muse_kv_stem_is_swa(stem) {
            Some(true) => sliding.program_suffix(),
            Some(false) => full.program_suffix(),
            None => "",
        };
        Some(format!("{prefix}_{stem}{suffix}"))
    } else { None }
}

/// Per-row split-K geometry read from a Muse attention program's manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttentionSplitContract {
    pub max_splits: usize,
    pub split_chunk: usize,
}

impl Default for AttentionSplitContract {
    fn default() -> Self { Self { max_splits: 1, split_chunk: 0 } }
}

/// Validate and extract the per-row split-K contract from a Muse attention
/// program's exported `geometry`. Prefill stays single-split; decode allows
/// `max_splits == 1` (unsplit) or `2..=32` with positive `split_chunk` and
/// `per_row_splits == true` (clamped to `ceil(window / split_chunk)` for SWA).
pub(crate) fn validate_attention_splits(name: &str, stem: &str, geometry: &serde_json::Value)
    -> Result<AttentionSplitContract> {
    use cuteafd_loader::families::muse_spark::lane::ATTENTION_DECODE_MAX_SPLITS;
    let max_splits = match geometry.get("max_splits") {
        None | Some(serde_json::Value::Null) => 1usize,
        Some(value) => value.as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| anyhow::anyhow!("{name}: geometry.max_splits must be a positive integer"))?,
    };
    let split_chunk = match geometry.get("split_chunk") {
        None | Some(serde_json::Value::Null) => 0usize,
        Some(value) => value.as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| anyhow::anyhow!("{name}: geometry.split_chunk must be a non-negative integer"))?,
    };
    let per_row = match geometry.get("per_row_splits") {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(flag)) => *flag,
        Some(other) => anyhow::bail!("{name}: geometry.per_row_splits must be boolean, found {other}"),
    };
    let is_decode = matches!(stem, "attention_full_decode" | "attention_swa_decode");
    if !is_decode {
        ensure!(max_splits == 1 && split_chunk == 0 && !per_row,
            "{name}: Muse prefill attention must stay single-split (max_splits={max_splits}, split_chunk={split_chunk}, per_row_splits={per_row})");
        return Ok(AttentionSplitContract::default());
    }
    if max_splits == 1 {
        ensure!(split_chunk == 0 && !per_row,
            "{name}: single-split Muse decode attention cannot set split_chunk={split_chunk} or per_row_splits={per_row}");
        return Ok(AttentionSplitContract::default());
    }
    ensure!((2..=ATTENTION_DECODE_MAX_SPLITS).contains(&max_splits) && split_chunk > 0 && per_row,
        "{name}: split Muse decode attention requires max_splits in 2..={ATTENTION_DECODE_MAX_SPLITS}, split_chunk > 0, and per_row_splits=true (found max_splits={max_splits}, split_chunk={split_chunk}, per_row_splits={per_row})");
    if stem == "attention_swa_decode" {
        if let Some(window) = geometry.get("window").and_then(serde_json::Value::as_u64).filter(|&w| w > 0) {
            let cap = usize::try_from(window)?.div_ceil(split_chunk);
            ensure!(max_splits <= cap,
                "{name}: Muse SWA decode max_splits={max_splits} exceeds ceil(window={window} / split_chunk={split_chunk})={cap}");
        }
    }
    Ok(AttentionSplitContract { max_splits, split_chunk })
}

/// Resolve every required program on the current device: a missing program or
/// a drifted pointer order fails startup before any allocation.
pub(crate) fn bind<'a>(programs: &'a Programs<'a>, ranks: usize) -> Result<Vec<(String, Program<'a>)>> {
    bind_with_format(programs, ranks, cuteafd_core::GqaRowKvLayout::Bf16)
}

pub(crate) fn bind_with_format<'a>(programs: &'a Programs<'a>, ranks: usize,
    format: cuteafd_core::GqaRowKvLayout) -> Result<Vec<(String, Program<'a>)>> {
    bind_with_formats(programs, ranks, format.into(), format.into())
}

pub(crate) fn bind_with_formats<'a>(programs: &'a Programs<'a>, ranks: usize,
    full: GqaRowServingLayout, sliding: GqaRowServingLayout) -> Result<Vec<(String, Program<'a>)>> {
    prefix(ranks)?;
    let heads = 128 / ranks;
    let kv_heads = 16 / ranks;
    required_with_formats(ranks, full, sliding)?.into_iter().map(|(name, pointers)| {
        // The exported K3 pointer ABI is identical to legacy, but integer
        // geometry names its version, grouping and K/V code widths.
        let stem = name.split_once('_').map(|(_, stem)| stem).unwrap_or_default();
        for base in cuteafd_core::coordinator_programs::MUSE_KV_STEMS {
            if stem == *base || stem.strip_prefix(*base).is_some_and(|suffix| suffix.starts_with("_kv_")) {
                let is_swa = cuteafd_core::coordinator_programs::muse_kv_stem_is_swa(base) == Some(true);
                let format = if is_swa { sliding } else { full };
                if let Some(layout) = format.integer() {
                    let g = &programs.spec(&name)?.geometry;
                    ensure!(g["heads"] == heads && g["kv_heads"] == kv_heads
                        && g["kv_cache"] == layout.label()
                        && g["record_bytes"] == format.record_bytes(kv_heads, 64)
                        && g["kv_layout_version"] == cuteafd_core::KV_INT_LAYOUT_VERSION
                        && g["kv_group"] == cuteafd_core::KV_INT_GROUP
                        && g["k_format"] == layout.k().label() && g["v_format"] == layout.v().label(),
                        "{name}: Muse integer KV geometry differs from retained layout");
                }
                break;
            }
        }
        let program = programs.program(&name, pointers)?;
        Ok((name, program))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exported() -> serde_json::Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/families/muse_spark/fixtures/exported_abi.json");
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    #[test]
    fn scaled_kv_replaces_only_producers_attention_and_commit() {
        use cuteafd_core::GqaRowKvLayout;
        for ranks in [1, 2] {
            let bf16 = required_with_format(ranks, GqaRowKvLayout::Bf16).unwrap();
            let fp8 = required_with_format(ranks, GqaRowKvLayout::Fp8).unwrap();
            assert_eq!(bf16.len(), fp8.len());
            let mut replaced = 0;
            for ((old, old_pointers), (new, new_pointers)) in bf16.iter().zip(&fp8) {
                assert_eq!(old_pointers, new_pointers);
                if old != new {
                    replaced += 1;
                    assert_eq!(new, &format!("{old}_kv_fp8"));
                }
            }
            assert_eq!(replaced, 7);
        }
    }

    #[test]
    fn rank_lookup_never_falls_back_to_bf16_or_unsplit_attention() {
        use cuteafd_core::GqaRowKvLayout::{Bf16, Fp8};
        assert_eq!(name_for("muse2", "attention_full_decode", Fp8).as_deref(),
            Some("muse2_attention_full_decode_kv_fp8"));
        assert_eq!(name_for("muse2", "attention_full_decode", Bf16).as_deref(),
            Some("muse2_attention_full_decode"));
        assert_eq!(name_for("muse2", "router", Fp8).as_deref(), Some("muse_router"));
        assert!(name_for("muse2", "attention_full_decode_kv_i8", Bf16).is_none());
    }

    #[test]
    fn independent_full_and_swa_formats_select_exact_native_names() {
        for ranks in [1, 2] {
            let prefix = prefix(ranks).unwrap();
            for slide in [GqaRowServingLayout::Bf16, GqaRowServingLayout::Fp8, GqaRowServingLayout::I8] {
                let required = required_with_formats(ranks, GqaRowServingLayout::I8I4, slide).unwrap();
                let selected = |stem: &str| name_for_formats(prefix, stem, GqaRowServingLayout::I8I4, slide).unwrap();
                assert_eq!(selected("qk_norm_nope_full"), format!("{prefix}_qk_norm_nope_full_kv_i8_i4"));
                assert_eq!(selected("attention_full_decode"), format!("{prefix}_attention_full_decode_kv_i8_i4"));
                assert_eq!(selected("qk_norm_rope_swa"), format!("{prefix}_qk_norm_rope_swa{}", slide.program_suffix()));
                assert_eq!(selected("swa_commit"), format!("{prefix}_swa_commit{}", slide.program_suffix()));
                for (name, _) in required { assert!(cuteafd_core::coordinator_programs::muse_kv_program(&name, GqaRowServingLayout::I8I4, slide)); }
            }
            assert!(required_with_formats(ranks, GqaRowServingLayout::I8I4, GqaRowServingLayout::I4).is_err());
            assert!(required_with_formats(ranks, GqaRowServingLayout::I8I4, GqaRowServingLayout::I8I4).is_err());
        }
    }

    #[test]
    fn missing_p3c_program_isolates_only_the_affected_format_and_default_loads_none() {
        for ranks in [1, 2] {
            let pfx = prefix(ranks).unwrap();
            // Build an explicit published set containing all BF16 and FP8 programs while
            // omitting all P3-C integer (`_kv_i8`, `_kv_i8_i4`, `_kv_i4`) exports, so this test
            // never depends on whether `fixtures/exported_abi.json` includes P3-C programs.
            let bf16 = required_with_formats(ranks, GqaRowServingLayout::Bf16, GqaRowServingLayout::Bf16).unwrap();
            let fp8 = required_with_formats(ranks, GqaRowServingLayout::Fp8, GqaRowServingLayout::Fp8).unwrap();
            let published: std::collections::BTreeSet<String> = bf16
                .iter()
                .chain(&fp8)
                .map(|(name, _)| name.clone())
                .filter(|name| !name.contains("_kv_i8") && !name.contains("_kv_i4"))
                .collect();
            // Both BF16 (default) and FP8 resolve completely with zero missing programs,
            // and neither enables any P3-C integer program.
            for (label, req, fmt) in [
                ("bf16", &bf16, GqaRowServingLayout::Bf16),
                ("fp8", &fp8, GqaRowServingLayout::Fp8),
            ] {
                let missing: Vec<&str> = req
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .filter(|name| !published.contains(*name))
                    .collect();
                assert!(missing.is_empty(), "Muse TP{ranks} {label} missing programs: {missing:?}");
                for suffix in ["_kv_i8", "_kv_i8_i4", "_kv_i4"] {
                    assert!(!cuteafd_core::coordinator_programs::muse_kv_program(
                        &format!("{pfx}_attention_full_decode{suffix}"),
                        fmt,
                        fmt,
                    ));
                }
            }
            // Requesting P3-C integer formats (`i8`/`i8` and `i8:i4`/`i8`) against the same
            // published set fails closed naming the exact missing P3-C programs.
            for (full, slide, expected_full) in [
                (GqaRowServingLayout::I8, GqaRowServingLayout::I8, format!("{pfx}_attention_full_decode_kv_i8")),
                (GqaRowServingLayout::I8I4, GqaRowServingLayout::I8, format!("{pfx}_attention_full_decode_kv_i8_i4")),
            ] {
                let p3c = required_with_formats(ranks, full, slide).unwrap();
                let missing: Vec<&str> = p3c
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .filter(|name| !published.contains(*name))
                    .collect();
                assert!(missing.contains(&expected_full.as_str()), "missing {expected_full}: {missing:?}");
                assert!(missing.contains(&format!("{pfx}_attention_swa_decode_kv_i8").as_str()), "{missing:?}");
            }
        }
    }

    /// The pinned fixture matches pin `54c8f281ca0b` BF16 ABI and attention split
    /// geometry; scaled programs keep identical pointer order under distinct names.
    #[test]
    fn bound_pointers_match_the_exported_manifests() {
        let abi = exported();
        for ranks in [1, 2] {
            for (name, pointers) in required(ranks).unwrap() {
                let program = &abi["programs"][&name];
                assert!(program.is_object(), "{name} was not exported");
                let names: Vec<&str> = program["pointers"].as_array().unwrap().iter().map(|p| p.as_str().unwrap()).collect();
                assert_eq!(names, pointers, "{name} pointer order");
                let stem = name.split_once('_').map(|(_, s)| s).unwrap_or_default();
                if matches!(stem, "attention_full_decode" | "attention_full_prefill"
                    | "attention_swa_decode" | "attention_swa_prefill") {
                    let splits = validate_attention_splits(&name, stem, &program["geometry"]).unwrap();
                    let expected = match stem {
                        "attention_full_decode" => AttentionSplitContract { max_splits: 32, split_chunk: 1024 },
                        "attention_swa_decode" => AttentionSplitContract { max_splits: 2, split_chunk: 1024 },
                        _ => AttentionSplitContract { max_splits: 1, split_chunk: 0 },
                    };
                    assert_eq!(splits, expected, "{name} split contract");
                }
            }
        }
    }

    /// The binding table lists every program the pinned exporter builds, with no
    /// extras: parsed from `export_b12x_muse_aot.py` and the fork's NORMS table.
    #[test]
    fn binding_table_matches_the_exporter() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let exporter = std::fs::read_to_string(root.join("python/tools/aot/export_b12x_muse_aot.py")).unwrap();
        let muse = std::fs::read_to_string(root.join("third_party/sparkinfer/b12x/integration/cuteafd/muse.py")).unwrap();
        let norms: Vec<&str> = muse.split("NORMS = {").nth(1).unwrap().split('}').next().unwrap()
            .lines().filter_map(|line| line.trim().strip_prefix('"').and_then(|l| l.split('"').next())).collect();
        assert_eq!(norms.len(), 7, "{norms:?}");
        let mut table: Vec<&str> = POINTWISE.iter().map(|(stem, _)| *stem).collect();
        table.extend(PER_HEADS.iter().map(|(stem, _)| *stem));
        for stem in &table {
            let named = exporter.contains(&format!("{stem}=")) || exporter.contains(&format!("\"{stem}\""))
                || norms.contains(stem) || (stem.starts_with("attention_") && exporter.contains("attention_{kind}_{route}"))
                || (stem.starts_with("tp_combine_") && exporter.contains("tp_combine_{format}")
                    && exporter.contains(&format!("\"{}\"", stem.trim_start_matches("tp_combine_"))));
            assert!(named, "{stem} is not built by the exporter");
        }
        for norm in &norms { assert!(table.contains(norm), "exporter norm {norm} is not bound"); }
        assert_eq!(required(1).unwrap().len(), POINTWISE.len() + PER_HEADS.len());
        assert!(required(2).unwrap().iter().any(|(name, _)| name == "muse2_attention_swa_decode"));
        assert!(required(2).unwrap().iter().any(|(name, _)| name == "muse_route_select"));
        assert!(prefix(3).is_err());
    }

    #[test]
    fn attention_split_geometry_contract_enforces_decode_bounds_and_rejects_prefill_splits() -> Result<()> {
        use serde_json::json;
        // Legacy/unsplit geometry remains valid with defaults.
        assert_eq!(validate_attention_splits("muse_attention_full_decode", "attention_full_decode", &json!({}))?,
            AttentionSplitContract { max_splits: 1, split_chunk: 0 });
        // Split full decode (32 splits, chunk 1024).
        assert_eq!(validate_attention_splits("muse_attention_full_decode", "attention_full_decode",
            &json!({"max_splits": 32, "split_chunk": 1024, "per_row_splits": true}))?,
            AttentionSplitContract { max_splits: 32, split_chunk: 1024 });
        // SWA window=2048 -> 2 splits, window=4096 -> 4 splits, window=512 -> 1 split.
        assert_eq!(validate_attention_splits("muse_attention_swa_decode", "attention_swa_decode",
            &json!({"window": 2048, "max_splits": 2, "split_chunk": 1024, "per_row_splits": true}))?,
            AttentionSplitContract { max_splits: 2, split_chunk: 1024 });
        assert_eq!(validate_attention_splits("muse_attention_swa_decode", "attention_swa_decode",
            &json!({"window": 4096, "max_splits": 4, "split_chunk": 1024, "per_row_splits": true}))?,
            AttentionSplitContract { max_splits: 4, split_chunk: 1024 });
        assert_eq!(validate_attention_splits("muse_attention_swa_decode", "attention_swa_decode",
            &json!({"window": 512, "max_splits": 1, "split_chunk": 0, "per_row_splits": false}))?,
            AttentionSplitContract { max_splits: 1, split_chunk: 0 });
        // Fail-closed cases: prefill splits, missing per_row_splits/chunk, out-of-range splits, SWA > ceil(window/chunk).
        for (stem, geo) in [
            ("attention_full_prefill", json!({"max_splits": 2, "split_chunk": 1024, "per_row_splits": true})),
            ("attention_swa_prefill", json!({"max_splits": 2, "split_chunk": 1024, "per_row_splits": true})),
            ("attention_full_decode", json!({"max_splits": 0, "split_chunk": 0, "per_row_splits": false})),
            ("attention_full_decode", json!({"max_splits": 33, "split_chunk": 1024, "per_row_splits": true})),
            ("attention_full_decode", json!({"max_splits": 32, "split_chunk": 0, "per_row_splits": true})),
            ("attention_full_decode", json!({"max_splits": 32, "split_chunk": 1024, "per_row_splits": false})),
            ("attention_full_decode", json!({"max_splits": 1, "split_chunk": 1024, "per_row_splits": true})),
            ("attention_swa_decode", json!({"window": 2048, "max_splits": 3, "split_chunk": 1024, "per_row_splits": true})),
        ] {
            assert!(validate_attention_splits("test_prog", stem, &geo).is_err(), "{stem} {geo}");
        }
        Ok(())
    }
}
