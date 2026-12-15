//! MiMo V2 persistent cache geometry.
use cuteafd_loader_placement::{serving_capacity::product, serving_capacity::selected, serving_capacity::sum, serving_capacity::CacheGeometryError, serving_capacity::FamilyCacheGeometry, serving_capacity::KvPlacement, serving_capacity::RankCacheGeometry};
use crate::{families::mimo_v2::MimoAttention, families::mimo_v2::MimoKvFormats, families::mimo_v2::MimoV2Config};

pub const MIMO_RING_ROWS: u64 = 256;

pub fn mimo_cache_geometry(
    cfg: &MimoV2Config,
    layers: usize,
    ranks: usize,
    kv: MimoKvFormats,
    mtp_stages: usize,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    mimo_cache_geometry_for(cfg, layers, ranks, kv, mtp_stages, Default::default())
}

/// [`mimo_cache_geometry`] at a boot decode capacity (#438): the SWA window must leave the
/// capacity's rows free in each 256-row ring (as `MimoEngine::new` checks), and the MTP
/// drafter's per-row scratch, ids and index buffers are as wide as the capacity.
pub fn mimo_cache_geometry_for(
    cfg: &MimoV2Config,
    layers: usize,
    ranks: usize,
    kv: MimoKvFormats,
    mtp_stages: usize,
    decode: crate::families::mimo_v2::decode_graph::MimoDecodeCapacity,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    selected("mimo_v2", cfg.layers, layers)?;
    let decode_rows = decode.rows() as u64;
    if cfg.window as u64 > MIMO_RING_ROWS - decode_rows {
        return Err(CacheGeometryError::Unsupported { family: "mimo_v2",
            what: "sliding window leaves fewer than DECODE_ROWS free rows in its 256-row ring" });
    }
    if ![1, 2].contains(&ranks)
        || cfg.attention.len() != cfg.layers
        || cfg.head_dim != 192
        || cfg.v_head_dim != 128
        || cfg.rope_dim != 64
        || cfg.program_family().is_err()
    {
        return Err(CacheGeometryError::Unsupported {
            family: "mimo_v2",
            what: "attention or coordinator rank geometry",
        });
    }
    if !kv.sliding.allowed_in_sliding() {
        return Err(CacheGeometryError::Unsupported { family: "mimo_v2",
            what: "sliding-window records may not contain i4" });
    }
    let share = cfg
        .head_split(ranks)
        .map_err(|_| CacheGeometryError::Unsupported {
            family: "mimo_v2",
            what: "KV/query heads or dense MLP cannot be partitioned over selected ranks",
        })?;
    let full = cfg.attention[..layers]
        .iter()
        .filter(|&&a| a == MimoAttention::Full)
        .count() as u64;
    let swa = layers as u64 - full;
    let swa_record = share.record_bytes(MimoAttention::Sliding, kv) as u64;
    // A page holds 64 records, plus its block-mean headers when the records are BMS pages.
    let full_page = kv.full.page_bytes(share.full_kv_heads, share.head_dim, share.v_head_dim, 64) as u64;
    let base = RankCacheGeometry {
        persistent_unit_bytes: product("MiMo full KV pages", &[full, full_page])?,
        active_state_per_sequence_bytes: product("MiMo SWA rings", &[swa, MIMO_RING_ROWS, swa_record])?,
        retained_mark_bytes: product("MiMo SWA marks", &[swa, cfg.window as u64, swa_record])?,
        context_table_bytes_per_token: 0,
        speculative_replay_bytes: 0,
        ..Default::default()
    };
    let mut costs = vec![base; ranks];
    if mtp_stages > 0 {
        let mtp_rows = cfg
            .window
            .checked_add(mtp_stages)
            .and_then(|v| v.checked_add(1))
            .filter(|&v| v <= 256)
            .ok_or(CacheGeometryError::Unsupported {
                family: "mimo_v2",
                what: "MTP hidden history exceeds its 256-row ring",
            })?;
        let stage_ring = product(
            "MiMo MTP stage rings",
            &[
                mtp_stages as u64,
                MIMO_RING_ROWS,
                cfg.record_bytes(MimoAttention::Sliding, kv) as u64,
            ],
        )?;
        let hidden_ring = product("MiMo MTP hidden ring", &[MIMO_RING_ROWS, cfg.hidden as u64, 2])?;
        costs[0].active_state_per_sequence_bytes = sum(
            "MiMo MTP active state",
            &[
                costs[0].active_state_per_sequence_bytes,
                stage_ring,
                hidden_ring,
            ],
        )?;
        costs[0].retained_mark_bytes = sum(
            "MiMo MTP hidden mark",
            &[
                costs[0].retained_mark_bytes,
                product(
                    "MiMo MTP kept hidden rows",
                    &[mtp_rows as u64, cfg.hidden as u64, 2],
                )?,
            ],
        )?;
        // Four [rows,H] BF16 buffers and one [rows,2H], plus the ids/index allocations,
        // each at the decode capacity's rows (every allocation at least 256 bytes).
        costs[0].fixed_state_bytes = sum(
            "MiMo MTP scratch",
            &[
                product("MiMo MTP hidden scratch", &[12, decode_rows, cfg.hidden as u64])?,
                product("MiMo MTP ids", &[mtp_stages as u64 + 1, decode_rows, 4])?.max(256),
                product("MiMo MTP index", &[decode_rows, 4])?.max(256),
            ],
        )?;
    }
    // BMS pages: every rank's mark also carries its open-page segment (RFC #402 C6), after the
    // ring rows, before any drafter state.
    if let Some(bms) = crate::families::mimo_v2::bms::MimoBmsRank::new(&share, kv, layers) {
        for rank in &mut costs { rank.retained_mark_bytes = bms.mark_bytes(rank.retained_mark_bytes)?; }
    }
    Ok(FamilyCacheGeometry {
        logical_unit_rows: 64,
        placement: if ranks == 1 {
            KvPlacement::SingleDevice
        } else {
            KvPlacement::PartitionedHeads
        },
        ranks: costs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_plan::{plan::testing::mimo_flash_config, plan::testing::mimo_pro_config};
    use cuteafd_core::MimoKvLayout;
    use serde_json::{json, Value};

    fn full_mimo(mut config: Value, full: usize, swa: usize) -> MimoV2Config {
        config["num_hidden_layers"] = json!(full + swa);
        config["hybrid_layer_pattern"] = json!((0..full + swa)
            .map(|i| usize::from(i >= full))
            .collect::<Vec<_>>());
        config["moe_layer_freq"] = json!((0..full + swa)
            .map(|i| usize::from(i > 0))
            .collect::<Vec<_>>());
        MimoV2Config::from_hf(&config).unwrap()
    }

    #[test]
    fn mimo_native_full_records_keep_legacy_swa_and_mtp_owner_bytes() {
        use cuteafd_core::{GqaRowIntKvLayout, MimoServingKvLayout::Integer};
        let cfg = full_mimo(mimo_pro_config(), 10, 60);
        let old = MimoKvFormats::default();
        for ranks in [1, 2] {
            let legacy = mimo_cache_geometry(&cfg, 70, ranks, old, 1).unwrap();
            let mixed = MimoKvFormats { full: Integer(GqaRowIntKvLayout::I8I4), sliding: old.sliding };
            let native = mimo_cache_geometry(&cfg, 70, ranks, mixed, 1).unwrap();
            let record = mixed.full.record_bytes(cfg.full_kv_heads / ranks, 192, 128) as u64;
            for rank in 0..ranks {
                assert_eq!(native.ranks[rank].persistent_unit_bytes, 10 * 64 * record);
                assert!(native.ranks[rank].persistent_unit_bytes < legacy.ranks[rank].persistent_unit_bytes);
                assert_eq!(native.ranks[rank].active_state_per_sequence_bytes, legacy.ranks[rank].active_state_per_sequence_bytes);
                assert_eq!(native.ranks[rank].retained_mark_bytes, legacy.ranks[rank].retained_mark_bytes);
            }
            assert_ne!(crate::families::mimo_v2::config::mimo_prefix_identity(mixed, &cfg, ranks, Some(1), None), crate::families::mimo_v2::config::mimo_prefix_identity(old, &cfg, ranks, Some(1), None));
            let invalid = MimoKvFormats { sliding: Integer(GqaRowIntKvLayout::I4), ..mixed };
            assert!(mimo_cache_geometry(&cfg, 70, ranks, invalid, 1).is_err());
        }
    }

    #[test]
    fn mimo_bms_pages_add_headers_and_marks_carry_the_open_page_segment() {
        use cuteafd_core::{BmsPageLayout, GqaBmsKvLayout, MimoServingKvLayout::Bms};
        let cfg = full_mimo(mimo_pro_config(), 10, 60);
        let old = MimoKvFormats::default();
        for ranks in [1, 2] {
            let legacy = mimo_cache_geometry(&cfg, 70, ranks, old, 1).unwrap();
            let heads = cfg.full_kv_heads / ranks;
            for layout in [GqaBmsKvLayout::I4m, GqaBmsKvLayout::I8I4m, GqaBmsKvLayout::I8I4mr] {
                let kv = MimoKvFormats { full: Bms(layout), sliding: old.sliding };
                let bms = mimo_cache_geometry(&cfg, 70, ranks, kv, 1).unwrap();
                let page = BmsPageLayout::gqa_rows(layout, heads, 192, 128, 64);
                let segment = 10 * 64 * 2 * layout.channels(heads, 192, 128) as u64;
                for rank in 0..ranks {
                    // Pool slope: the page stride (records + 4 headers) per BMS layer, per 64 rows.
                    assert_eq!(bms.ranks[rank].persistent_unit_bytes, 10 * page.stride() as u64);
                    assert_eq!(bms.ranks[rank].active_state_per_sequence_bytes, legacy.ranks[rank].active_state_per_sequence_bytes);
                    // Ring rows are 16 B records: the segment follows them with no padding.
                    assert_eq!(bms.ranks[rank].retained_mark_bytes, legacy.ranks[rank].retained_mark_bytes + segment);
                }
                assert_ne!(crate::families::mimo_v2::config::mimo_prefix_identity(kv, &cfg, ranks, Some(1), None), crate::families::mimo_v2::config::mimo_prefix_identity(old, &cfg, ranks, Some(1), None));
                let swa = MimoKvFormats { sliding: Bms(layout), ..kv };
                assert!(mimo_cache_geometry(&cfg, 70, ranks, swa, 1).is_err(), "sliding rings never hold BMS pages");
                // The split is per layer: BMS pages on the 10 full layers only, every ring in its own
                // format, charged exactly as with that ring beside a K1 full record.
                for sliding in [MimoKvLayout::Bf16, MimoKvLayout::Fp8, MimoKvLayout::I8] {
                    let ring = |full| mimo_cache_geometry(&cfg, 70, ranks, MimoKvFormats { full, sliding: sliding.into() }, 1).unwrap();
                    let (bms, k1) = (ring(Bms(layout)), ring(cuteafd_core::MimoServingKvLayout::Integer(layout.token_rows())));
                    for rank in 0..ranks {
                        assert_eq!(bms.ranks[rank].active_state_per_sequence_bytes, k1.ranks[rank].active_state_per_sequence_bytes,
                            "{sliding:?} rings");
                        assert_eq!(bms.ranks[rank].persistent_unit_bytes, 10 * page.stride() as u64, "full layers only");
                        assert_eq!(k1.ranks[rank].persistent_unit_bytes, 10 * 64 * page.record as u64);
                    }
                }
            }
        }
    }

    #[test]
    fn mimo_pro_records_partition_heads_while_rings_and_marks_keep_the_exact_window() {
        let cfg = full_mimo(mimo_pro_config(), 10, 60);
        for (sliding, record) in [(MimoKvLayout::Bf16, 5120u64),
            (MimoKvLayout::I8, 2880), (MimoKvLayout::Fp8, 2720)] {
            let kv = MimoKvFormats::legacy(MimoKvLayout::I8, sliding);
            let one = mimo_cache_geometry(&cfg, 70, 1, kv, 0).unwrap();
            let split = mimo_cache_geometry(&cfg, 70, 2, kv, 0).unwrap();
            assert_eq!(one.ranks[0].persistent_unit_bytes / 64, 28800);
            assert_eq!(split.placement, KvPlacement::PartitionedHeads);
            assert_eq!(
                split
                    .ranks
                    .iter()
                    .map(|r| r.persistent_unit_bytes)
                    .sum::<u64>(),
                one.ranks[0].persistent_unit_bytes
            );
            assert_eq!(one.ranks[0].active_state_per_sequence_bytes, 60 * 256 * record);
            assert_eq!(one.ranks[0].retained_mark_bytes, 60 * 128 * record);
            assert_eq!(
                mimo_cache_geometry(&cfg, 70, 1, MimoKvFormats::legacy(MimoKvLayout::Bf16, MimoKvLayout::Bf16), 0)
                    .unwrap()
                    .ranks[0]
                    .persistent_unit_bytes
                    / 64,
                51200
            );
        }
    }

    /// #438: the MTP drafter's per-row scratch, ids and index follow the boot decode capacity
    /// (as `MimoEngine` allocates them), and the SWA window must leave the capacity's rows free
    /// in its 256-row ring before any weight loads.
    #[test]
    fn mimo_mtp_owners_and_window_follow_the_decode_capacity() {
        use crate::{families::mimo_v2::decode_graph::MimoDecodeCapacity::M128, families::mimo_v2::decode_graph::MimoDecodeCapacity::M64};
        let cfg = full_mimo(mimo_flash_config(), 9, 39);
        let kv = MimoKvFormats::legacy(MimoKvLayout::I8, MimoKvLayout::I8);
        let h = cfg.hidden as u64;
        for (decode, rows) in [(M64, 64u64), (M128, 128)] {
            let plain = mimo_cache_geometry_for(&cfg, 48, 2, kv, 0, decode).unwrap();
            let mtp = mimo_cache_geometry_for(&cfg, 48, 2, kv, 3, decode).unwrap();
            assert_eq!(mtp.ranks[0].fixed_state_bytes - plain.ranks[0].fixed_state_bytes,
                12 * rows * h + (4 * rows * 4).max(256) + (rows * 4).max(256), "{rows}");
            // Only the drafter's fixed scratch widens; rings, marks and pages do not.
            let narrow = mimo_cache_geometry_for(&cfg, 48, 2, kv, 3, M64).unwrap();
            assert_eq!(mtp.ranks[0].active_state_per_sequence_bytes, narrow.ranks[0].active_state_per_sequence_bytes);
            assert_eq!(mtp.ranks[0].retained_mark_bytes, narrow.ranks[0].retained_mark_bytes);
            assert_eq!(mtp.ranks[1], narrow.ranks[1]);
        }
        assert_eq!(mimo_cache_geometry(&cfg, 48, 2, kv, 3).unwrap(), mimo_cache_geometry_for(&cfg, 48, 2, kv, 3, M64).unwrap());
        // MiMo's programs fix a 128-row window, which leaves exactly 128 ring rows free: any
        // wider window is refused at planning time under `_m128` for its ring, before the
        // generic program-geometry check that `_m64` reports.
        assert_eq!(cfg.window, 128);
        let mut wide_window = cfg.clone();
        wide_window.window = 129;
        let narrow = mimo_cache_geometry_for(&wide_window, 48, 2, kv, 0, M64).unwrap_err();
        assert!(!narrow.to_string().contains("DECODE_ROWS"), "{narrow}");
        let error = mimo_cache_geometry_for(&wide_window, 48, 2, kv, 0, M128).unwrap_err();
        assert!(error.to_string().contains("DECODE_ROWS free rows"), "{error}");
    }

    #[test]
    fn mimo_flash_and_native_mtp_keep_lead_rank_only_history_costs() {
        let cfg = full_mimo(mimo_flash_config(), 9, 39);
        for (sliding, record) in [(MimoKvLayout::Bf16, 5120u64),
            (MimoKvLayout::I8, 2880), (MimoKvLayout::Fp8, 2720)] {
            let kv = MimoKvFormats::legacy(MimoKvLayout::I8, sliding);
            let plain = mimo_cache_geometry(&cfg, 48, 2, kv, 0).unwrap();
            let mtp = mimo_cache_geometry(&cfg, 48, 2, kv, 3).unwrap();
            assert_eq!(
                plain
                    .ranks
                    .iter()
                    .map(|r| r.persistent_unit_bytes)
                    .sum::<u64>()
                    / 64,
                12960
            );
            assert!(
                mtp.ranks[0].active_state_per_sequence_bytes
                    > plain.ranks[0].active_state_per_sequence_bytes
            );
            assert_eq!(mtp.ranks[1], plain.ranks[1]);
            assert_eq!(
                mtp.ranks[0].retained_mark_bytes - plain.ranks[0].retained_mark_bytes,
                (128 + 3 + 1) * cfg.hidden as u64 * 2
            );
            assert_eq!(
                mtp.ranks[0].active_state_per_sequence_bytes
                    - plain.ranks[0].active_state_per_sequence_bytes,
                3 * 256 * record + 256 * cfg.hidden as u64 * 2
            );
            assert_eq!(mtp.ranks[0].fixed_state_bytes, (3 << 20) + 1280);
        }
    }

    #[test]
    fn mimo_compact_swa_and_mtp_keep_hidden_history_bf16() {
        for config in [mimo_flash_config(), mimo_pro_config()] {
            let cfg = full_mimo(config, 2, 3);
            let mut identities = std::collections::HashSet::new();
            for (sliding, record) in [(MimoKvLayout::Bf16, 5120u64),
                (MimoKvLayout::I8, 2880), (MimoKvLayout::Fp8, 2720)] {
                let kv = MimoKvFormats::legacy(MimoKvLayout::I8, sliding);
                assert!(identities.insert(crate::families::mimo_v2::config::mimo_prefix_identity(kv, &cfg, 1, None, None)));
                for ranks in [1, 2] {
                    let target = mimo_cache_geometry(&cfg, cfg.layers, ranks, kv, 0).unwrap();
                    let mtp = mimo_cache_geometry(&cfg, cfg.layers, ranks, kv, 3).unwrap();
                    let rank_record = record / ranks as u64;
                    for rank in 0..ranks {
                        let a = target.ranks[rank];
                        assert_eq!(a.persistent_unit_bytes, 2 * 64 * cfg.full_kv_heads as u64 * 360 / ranks as u64);
                        assert_eq!(a.active_state_per_sequence_bytes, 3 * 256 * rank_record);
                        assert_eq!(a.retained_mark_bytes, 3 * 128 * rank_record);
                        if rank == 0 {
                            assert_eq!(mtp.ranks[rank].active_state_per_sequence_bytes - a.active_state_per_sequence_bytes,
                                3 * 256 * record + 256 * cfg.hidden as u64 * 2);
                            assert_eq!(mtp.ranks[rank].retained_mark_bytes - a.retained_mark_bytes,
                                (128 + 3 + 1) * cfg.hidden as u64 * 2);
                            assert_eq!(mtp.ranks[rank].fixed_state_bytes, 12 * 64 * cfg.hidden as u64 + 1280);
                        } else { assert_eq!(mtp.ranks[rank], a); }
                    }
                }
            }
        }
    }

}
