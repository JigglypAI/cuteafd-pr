//! GLM 5.3 and Mistral Large 4 persistent cache geometry.
use cuteafd_loader_placement::{serving_capacity::product, serving_capacity::selected, serving_capacity::sum, serving_capacity::CacheGeometryError, serving_capacity::FamilyCacheGeometry, serving_capacity::KvPlacement, serving_capacity::RankCacheGeometry};
use crate::{families::glm5::GlmDsaConfig, families::glm5::GlmIndexer};

/// GLM keeps the complete latent/index pools on every head-split GPU.
pub fn glm_cache_geometry(
    cfg: &GlmDsaConfig,
    layers: usize,
    ranks: usize,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    selected("glm5", cfg.layers, layers)?;
    if ![1, 2].contains(&ranks)
        || cfg.kv_lora_rank != 512
        || cfg.qk_rope_head_dim != 64
        || cfg.index_head_dim != 128
        || cfg.indexers.len() != cfg.layers
    {
        return Err(CacheGeometryError::Unsupported {
            family: "glm5",
            what: "record/index or coordinator rank geometry",
        });
    }
    let indexers = cfg.indexers[..layers]
        .iter()
        .filter(|&&kind| kind == GlmIndexer::Full)
        .count() as u64;
    let page_bytes = sum(
        "GLM pages",
        &[
            product("GLM latent pages", &[layers as u64, cfg.page_bytes(0) as u64])?,
            product("GLM index pages", &[indexers, 64 * 132])?,
        ],
    )?;
    let cost = RankCacheGeometry {
        persistent_unit_bytes: page_bytes,
        context_table_bytes_per_token: product(
            "GLM RoPE table",
            &[cfg.qk_rope_head_dim as u64, 4],
        )?,
        ..Default::default()
    };
    Ok(FamilyCacheGeometry {
        logical_unit_rows: 64,
        placement: if ranks == 1 {
            KvPlacement::SingleDevice
        } else {
            KvPlacement::Replicated
        },
        ranks: vec![cost; ranks],
    })
}

/// Mistral Large 4: the GLM record layout per latent-cache owner in `kv` (`MLA_KV_CACHE`).
/// FP8 RoPE owners hold E4M3 latent + 4 FP32 group scales + BF16 RoPE key (656 B), NoPE
/// owners the latent part only (528 B); the K1 integer records are RoPE `i8` 672 / `i8:i8`
/// 608 / `i4` 416 / `i4:i8` 352 and NoPE `i8` 544 / `i4` 288. Shared-KV readers
/// (39..71 <- 35) hold none. Every full indexer layer keeps its own 132-byte FP8 index key record.
pub fn mistral_large4_cache_geometry(
    cfg: &crate::families::mistral_large4::Ml4Config,
    kv: cuteafd_core::MlaKvLayout,
    ranks: usize,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    use crate::families::mistral_large4::Ml4Indexer;
    if ![1, 2].contains(&ranks) || cfg.kv_lora_rank != 512 || cfg.qk_rope_head_dim != 64 || cfg.index_head_dim != 128 {
        return Err(CacheGeometryError::Unsupported {
            family: "mistral_large4",
            what: "record/index or coordinator rank geometry",
        });
    }
    let owners = |rope: bool| cfg.kv_owners().filter(|&layer| cfg.rope[layer] == rope).count() as u64;
    let indexers = cfg.indexers.iter().filter(|&&kind| kind == Ml4Indexer::Full).count() as u64;
    let page = |rope: usize| kv.page_bytes(rope, 64) as u64;
    let page_bytes = sum("Mistral Large 4 pages", &[
        product("Mistral Large 4 RoPE latent pages", &[owners(true), page(64)])?,
        product("Mistral Large 4 NoPE latent pages", &[owners(false), page(0)])?,
        product("Mistral Large 4 index pages", &[indexers, 64 * 132])?,
    ])?;
    let cost = RankCacheGeometry {
        persistent_unit_bytes: page_bytes,
        context_table_bytes_per_token: product("Mistral Large 4 RoPE table", &[cfg.qk_rope_head_dim as u64, 4])?,
        ..Default::default()
    };
    Ok(FamilyCacheGeometry {
        logical_unit_rows: 64,
        placement: if ranks == 1 { KvPlacement::SingleDevice } else { KvPlacement::Replicated },
        ranks: vec![cost; ranks],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::testing::glm5_config;
    use serde_json::json;

    #[test]
    fn real_glm_indexer_schedule_and_replica_cost_are_exact() {
        let mut config = glm5_config();
        config["num_hidden_layers"] = json!(78);
        config["indexer_types"] = json!((0..78)
            .map(|i| if i < 21 { "full" } else { "shared" })
            .collect::<Vec<_>>());
        config["mlp_layer_types"] = json!((0..78)
            .map(|i| if i == 0 { "dense" } else { "sparse" })
            .collect::<Vec<_>>());
        let cfg = GlmDsaConfig::from_hf(&config).unwrap();
        let geometry = glm_cache_geometry(&cfg, 78, 2).unwrap();
        assert_eq!(geometry.placement, KvPlacement::Replicated);
        assert_eq!(geometry.ranks[0], geometry.ranks[1]);
        assert_eq!(geometry.ranks[0].persistent_unit_bytes / 64, 53940);
        assert_eq!(geometry.ranks[0].context_table_bytes_per_token, 256);
    }

}
