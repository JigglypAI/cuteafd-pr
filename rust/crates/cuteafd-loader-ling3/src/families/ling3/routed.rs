//! Exact layer-local routed slices and immutable package identities. This is
//! a planning contract, not registry or installed-package authorization.
use super::Ling3Config;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{FfnActivation, tp_units::LayerShard};
use serde::Serialize;

pub use cuteafd_loader_placement::{family_options::LingBankKey, family_options::LingLayerSlice, family_options::LingRoutedClass, family_options::LingRoutedFormat, family_options::LingRoutedRole};

/// Target layers only: the local native FP8 NextN owner is independent.
pub fn layer_slice(cfg: &Ling3Config, layer: usize, world: usize, rank: usize) -> Result<LingLayerSlice> {
    LingLayerSlice::from_meta(&cfg.routed_meta(), layer, world, rank)
}

/// The NextN layer whole on the coordinator: its experts are FP8 whatever the backbone's format.
pub fn nextn_slice(cfg: &Ling3Config) -> Result<LingLayerSlice> {
    ensure!(matches!(cfg.activation(cfg.mtp_layer(), false, true), Some(FfnActivation::SiluFp32Once)),
        "unsupported Ling NextN routed activation");
    Ok(LingLayerSlice { layer: cfg.mtp_layer(), world: 1, rank: 0, first: 0, width: cfg.moe_intermediate,
        class: LingRoutedClass::Once0 })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn official_layers_partition_every_world_and_class() {
        let cfg = Ling3Config::from_hf(&serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/ling3/fixtures/config.json")).unwrap()).unwrap();
        let mut keys = std::collections::BTreeSet::new();
        for world in 1..=8 {
            for layer in cfg.first_dense..cfg.layers {
                let mut slices = (0..world).map(|rank| layer_slice(&cfg, layer, world, rank).unwrap())
                    .collect::<Vec<_>>();
                slices.sort_by_key(|s| s.first);
                assert_eq!(slices.iter().flat_map(|s| s.range()).collect::<Vec<_>>(),
                    (0..cfg.moe_intermediate).collect::<Vec<_>>());
                for s in slices {
                    assert_eq!(s.class, if layer >= 64 { LingRoutedClass::Post10 } else { LingRoutedClass::Once0 });
                    keys.insert(LingBankKey::new(s, LingRoutedRole::Spark, LingRoutedFormat::Exl3K45Mul1));
                }
            }
        }
        assert_eq!(keys.len(), 26); // world-qualified aliases
        assert_eq!(keys.iter().map(|k| (k.width(), k.class())).collect::<std::collections::BTreeSet<_>>().len(), 12);
        assert_eq!(keys.iter().map(|k| k.directory()).collect::<std::collections::BTreeSet<_>>().len(), keys.len());
        // Same width and class across two worlds must remain distinct keys/paths.
        let slice = (0..6).map(|rank| layer_slice(&cfg, 64, 6, rank).unwrap())
            .find(|slice| slice.width == 256).unwrap();
        let tp5 = layer_slice(&cfg, 64, 5, 0).unwrap();
        let a = LingBankKey::new(slice, LingRoutedRole::Spark, LingRoutedFormat::Exl3K45Mul1);
        let b = LingBankKey::new(tp5, LingRoutedRole::Spark, LingRoutedFormat::Exl3K45Mul1);
        assert_ne!(a, b);
        assert_ne!(a.directory(), b.directory());
        assert!(a.directory().contains("/tp6-w256-post10-v1"));
        assert!(b.directory().contains("/tp5-w256-post10-v1"));
        assert_eq!(keys.iter().map(|k| k.width()).collect::<std::collections::BTreeSet<_>>(),
            [128, 256, 384, 512, 640, 1280].into_iter().collect());
        assert!(layer_slice(&cfg, 3, 1, 0).is_err());
        assert!(layer_slice(&cfg, cfg.layers, 1, 0).is_err());
        assert!(layer_slice(&cfg, 4, 10, 0).is_err());
    }
}
