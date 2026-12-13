//! Ling routed class banks: which immutable native package serves a bank key
//! and what that package must implement. [`BankPackage`] is the only place an
//! owner opens bank code or reads bank metadata; today packages come from an
//! installed tree (`<root>/<LingBankKey::directory()>`), and the authenticated
//! role kit replaces that variant without touching the owners.
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::fp8_moe::{Fp8MoeActivation, Fp8MoeInfo, Fp8MoeMetadata, Fp8MoeModule, Fp8MoeWeights};
use cuteafd_loader::families::ling3::routed::{LingBankKey, LingLayerSlice, LingRoutedClass, LingRoutedFormat,
    LingRoutedRole};
use std::path::{Path, PathBuf};

/// Fixed official package dimensions (`checkpoint_ling_bank_recipe` admits only these).
pub(crate) const HIDDEN: usize = 4096;
pub(crate) const EXPERTS: usize = 512;
pub(crate) const TOPK: usize = 8;
pub(crate) const INTERMEDIATE: usize = 1280;

#[derive(Debug, thiserror::Error)]
pub(crate) enum LingBankError {
    #[error("Ling bank {0:?} is not a package of the requested format")]
    Format(LingBankKey),
    #[error("Ling FP8 package activation {activation:?} with limit {limit} is neither once0 (FP32-once, +0) \
        nor post10 (post-SiLU FP32 clamp 10)")]
    Fp8Class { activation: Fp8MoeActivation, limit: f32 },
    #[error("Ling EXL3 package activation {activation:?} with limit {limit:?} is neither once0 (silu, no limit) \
        nor post10 (silu_post_clamp, 10)")]
    Exl3Class { activation: Option<String>, limit: Option<f64> },
    #[error("Ling {role:?} bank packages differ in weight layout; only the activation class may differ")]
    Layout { role: LingRoutedRole },
    #[error("Ling {format:?} package does not implement the official Ling expert geometry: {detail}")]
    Geometry { format: LingRoutedFormat, detail: String },
}

/// Installed Ling class packages.
#[derive(Debug, Clone)]
pub(crate) struct LingBankStore {
    root: PathBuf,
}

impl LingBankStore {
    pub(crate) fn new(root: impl Into<PathBuf>) -> Self { Self { root: root.into() } }

    pub(crate) fn fp8(&self, key: LingBankKey) -> Result<BankPackage> {
        ensure!(key.format() == LingRoutedFormat::Fp8, LingBankError::Format(key));
        Ok(BankPackage::Directory(self.root.join(key.directory())))
    }

    /// The bank's fixed-capacity decode export (`m<capacity>`); no capacity ladder.
    pub(crate) fn exl3(&self, key: LingBankKey, capacity: usize) -> Result<BankPackage> {
        ensure!(key.format() == LingRoutedFormat::Exl3K45Mul1, LingBankError::Format(key));
        Ok(BankPackage::Directory(self.root.join(key.directory()).join(format!("m{capacity}"))))
    }
}

/// One bank's immutable package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BankPackage {
    Directory(PathBuf),
}

impl BankPackage {
    /// Where the package's manifests and assets are read.
    pub(crate) fn directory(&self) -> &Path {
        match self { Self::Directory(directory) => directory }
    }

    /// Static FP8 ABI metadata; never creates CUDA state.
    pub(crate) fn fp8_metadata(&self) -> Result<Fp8MoeMetadata> {
        match self {
            // SAFETY: Ling bank packages are trusted generated native code.
            Self::Directory(directory) => unsafe { Fp8MoeMetadata::read(directory) }
                .with_context(|| format!("Ling FP8 bank {}", directory.display())),
        }
    }

    /// # Safety
    /// As `Fp8MoeModule::load`: the owner's device is current and every stream
    /// using the module drains before it drops.
    pub(crate) unsafe fn fp8_module(&self) -> Result<Fp8MoeModule> {
        match self {
            // SAFETY: forwarded caller contract.
            Self::Directory(directory) => unsafe { Fp8MoeModule::load(directory) }
                .with_context(|| format!("Ling FP8 bank {}", directory.display())),
        }
    }

    /// The installed EXL3 export manifest.
    #[allow(dead_code)]
    pub(crate) fn exl3_manifest(&self) -> Result<serde_json::Value> {
        let directory = self.directory();
        Ok(serde_json::from_slice(&super::exl3::read_export_manifest_bytes(directory, None)
            .with_context(|| format!("Ling EXL3 bank {}", directory.display()))?)?)
    }
}

/// The bank an installed FP8 package actually implements, from its static ABI
/// (TP degree, slice and activation class), never from its path.
pub(crate) fn fp8_bank_key(info: &Fp8MoeInfo, role: LingRoutedRole) -> Result<LingBankKey> {
    let class = match (info.activation, info.swiglu_limit) {
        (Fp8MoeActivation::SiluFp32Once, limit) if limit.to_bits() == 0 => LingRoutedClass::Once0,
        (Fp8MoeActivation::SiluPostClampFp32Product, limit) if limit == 10.0 => LingRoutedClass::Post10,
        (activation, limit) => return Err(LingBankError::Fp8Class { activation, limit }.into()),
    };
    ensure!((info.hidden, info.experts, info.topk, info.intermediate) == (HIDDEN, EXPERTS, TOPK, INTERMEDIATE)
        && info.weights == Fp8MoeWeights::Fp8 && !info.nvfp4_input
        && info.swiglu_alpha == 1.0 && info.swiglu_beta == 0.0,
        LingBankError::Geometry { format: LingRoutedFormat::Fp8, detail: format!("{info:?}") });
    Ok(bank_key(info.tp, info.slice, class, role, LingRoutedFormat::Fp8))
}

/// Check the opened packages against the rank's required bank table before
/// allocating: same order, same keys, one weight layout.
pub(crate) fn verify_fp8_banks(required: &[LingBankKey], infos: &[&Fp8MoeInfo], role: LingRoutedRole)
    -> Result<()> {
    let bound = infos.iter().map(|info| fp8_bank_key(info, role)).collect::<Result<Vec<_>>>()?;
    ensure!(bound == required, "Ling FP8 banks {bound:?} differ from the rank's required banks {required:?}");
    let first = infos.first().context("Ling rank has no FP8 banks")?;
    for info in infos {
        ensure!(info.hidden == first.hidden && info.slice == first.slice && info.experts == first.experts
            && info.topk == first.topk && info.intermediate == first.intermediate && info.tp == first.tp
            && info.wire_input == first.wire_input && info.nvfp4_input == first.nvfp4_input
            && info.weights == first.weights && info.projection == first.projection
            && info.scale_convention == first.scale_convention,
            LingBankError::Layout { role });
    }
    Ok(())
}

/// The EXL3 activation name and limit a class export must record: once0 runs
/// the plain `silu` W4A16 epilogue, post10 `silu_post_clamp` at 10.
pub(crate) fn exl3_class_activation(class: LingRoutedClass) -> (&'static str, Option<f32>) {
    match class {
        LingRoutedClass::Once0 => ("silu", None),
        LingRoutedClass::Post10 => ("silu_post_clamp", Some(10.0)),
    }
}

/// The bank an installed EXL3 decode export implements, from its manifest.
/// `world` comes from the installed layout: EXL3 manifests record width only.
pub(crate) fn exl3_bank_key(manifest: &serde_json::Value, world: usize, capacity: usize) -> Result<LingBankKey> {
    let activation = manifest.get("activation").and_then(|value| value.as_str());
    let limit = manifest.get("swiglu_limit").and_then(|value| value.as_f64());
    let class = match (activation, limit) {
        (Some("silu") | None, None) => LingRoutedClass::Once0,
        (Some("silu_post_clamp"), Some(limit)) if limit == 10.0 => LingRoutedClass::Post10,
        (activation, limit) => return Err(LingBankError::Exl3Class {
            activation: activation.map(str::to_owned), limit }.into()),
    };
    let field = |name: &str| manifest.get(name).and_then(|value| value.as_u64()).map(|value| value as usize);
    let geometry = (field("hidden"), field("experts"), field("top_k"), field("capacity"));
    ensure!(geometry == (Some(HIDDEN), Some(EXPERTS), Some(TOPK), Some(capacity))
        && manifest.get("decode_capacity").and_then(|value| value.as_bool()) == Some(true)
        && matches!(manifest.get("input_format").and_then(|value| value.as_str()), None | Some("bf16"))
        && manifest.get("output_dtype").and_then(|value| value.as_str()) == Some("bf16")
        && manifest.get("row_addresses").and_then(|value| value.as_bool()) != Some(true),
        LingBankError::Geometry { format: LingRoutedFormat::Exl3K45Mul1,
            detail: format!("{geometry:?} (fixed m{capacity} BF16 decode export required)") });
    let width = field("intermediate").context("Ling EXL3 export lacks its width")?;
    Ok(bank_key(world, width, class, LingRoutedRole::Spark, LingRoutedFormat::Exl3K45Mul1))
}

fn bank_key(world: usize, width: usize, class: LingRoutedClass, role: LingRoutedRole, format: LingRoutedFormat)
    -> LingBankKey {
    LingBankKey::new(LingLayerSlice { layer: 0, world, rank: 0, first: 0, width, class }, role, format)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use cuteafd_ffi::fp8_moe::{Fp8MoeProjection, Fp8MoeScaleConvention};
    use cuteafd_loader::{families::ling3::Ling3Config,
        plan::experts::{ling_bank_recipe, LingHome, LingRankBanks}};

    pub(crate) fn official() -> Ling3Config {
        Ling3Config::from_hf(&serde_json::from_str(include_str!(concat!(env!("CARGO_MANIFEST_DIR"),
            "/../cuteafd-loader/src/families/ling3/fixtures/config.json"))).unwrap()).unwrap()
    }

    /// The rank-0 bank table of a home that owns every routed layer.
    pub(crate) fn all_layers(role: LingRoutedRole, format: LingRoutedFormat, world: usize) -> LingRankBanks {
        let cfg = official();
        let layers = cfg.routed_layers();
        let home = LingHome { world, layers: &layers };
        let recipe = match role {
            LingRoutedRole::Rtx => ling_bank_recipe(&cfg, format, home, LingHome::default()),
            LingRoutedRole::Spark => ling_bank_recipe(&cfg, format, LingHome::default(), home),
        }.unwrap();
        recipe.ranks(role)[0].clone()
    }

    pub(crate) fn fp8_info(class: LingRoutedClass, tp: usize, slice: usize) -> Fp8MoeInfo {
        let (activation, limit) = match class {
            LingRoutedClass::Once0 => (Fp8MoeActivation::SiluFp32Once, 0.0),
            LingRoutedClass::Post10 => (Fp8MoeActivation::SiluPostClampFp32Product, 10.0),
        };
        Fp8MoeInfo { hidden: HIDDEN, slice, experts: EXPERTS, topk: TOPK, intermediate: INTERMEDIATE, tp,
            wire_input: false, nvfp4_input: false, swiglu_limit: limit, swiglu_alpha: 1.0, swiglu_beta: 0.0,
            activation, projection: Fp8MoeProjection::Bf16, capacities: vec![1, 64],
            weights: Fp8MoeWeights::Fp8, scale_convention: Fp8MoeScaleConvention::Multiplier }
    }

    #[test]
    fn fp8_banks_bind_both_classes_in_table_order_and_refuse_aliases() {
        use LingRoutedClass::{Once0, Post10};
        let banks = all_layers(LingRoutedRole::Rtx, LingRoutedFormat::Fp8, 1);
        let (once, post) = (fp8_info(Once0, 1, 1280), fp8_info(Post10, 1, 1280));
        verify_fp8_banks(banks.required(), &[&once, &post], LingRoutedRole::Rtx).unwrap();
        // Swapped classes, a missing class, a duplicated class.
        for infos in [vec![&post, &once], vec![&once], vec![&post], vec![&once, &once]] {
            assert!(verify_fp8_banks(banks.required(), &infos, LingRoutedRole::Rtx).is_err());
        }
        // A TP2 width alias of the same class, a Spark-role table, a wrong limit sign or value.
        let half = fp8_info(Post10, 2, 640);
        assert!(verify_fp8_banks(banks.required(), &[&once, &half], LingRoutedRole::Rtx).is_err());
        assert!(verify_fp8_banks(banks.required(), &[&once, &post], LingRoutedRole::Spark).is_err());
        let mut negative = once.clone();
        negative.swiglu_limit = -0.0;
        assert!(matches!(fp8_bank_key(&negative, LingRoutedRole::Rtx).unwrap_err().downcast_ref(),
            Some(LingBankError::Fp8Class { .. })));
        let mut seven = post.clone();
        seven.swiglu_limit = 7.0;
        assert!(fp8_bank_key(&seven, LingRoutedRole::Rtx).is_err());
        // Pre-SiLU BF16 clamp masquerading as post10.
        let mut pre = post.clone();
        pre.activation = Fp8MoeActivation::SiluBf16Product;
        assert!(fp8_bank_key(&pre, LingRoutedRole::Rtx).is_err());
        // Packages of one rank share one weight layout.
        let mut wire = post.clone();
        wire.wire_input = true;
        assert!(matches!(verify_fp8_banks(banks.required(), &[&once, &wire], LingRoutedRole::Rtx)
            .unwrap_err().downcast_ref(), Some(LingBankError::Layout { .. })));
        let mut experts = post;
        experts.experts = 256;
        assert!(matches!(fp8_bank_key(&experts, LingRoutedRole::Rtx).unwrap_err().downcast_ref(),
            Some(LingBankError::Geometry { .. })));
    }

    pub(crate) fn exl3_manifest(class: LingRoutedClass, width: usize) -> serde_json::Value {
        let (activation, limit) = exl3_class_activation(class);
        serde_json::json!({"hidden": HIDDEN, "experts": EXPERTS, "top_k": TOPK, "capacity": 80,
            "decode_capacity": true, "input_format": "bf16", "output_dtype": "bf16", "intermediate": width,
            "activation": activation, "swiglu_limit": limit})
    }

    #[test]
    fn exl3_bank_keys_come_from_the_installed_fixed_m80_manifest() {
        use LingRoutedClass::{Once0, Post10};
        let banks = all_layers(LingRoutedRole::Spark, LingRoutedFormat::Exl3K45Mul1, 6);
        let keys = banks.required().iter().map(|key| exl3_bank_key(
            &exl3_manifest(key.class(), key.width()), 6, 80).unwrap()).collect::<Vec<_>>();
        assert_eq!(keys, banks.required());
        assert_eq!(exl3_bank_key(&exl3_manifest(Once0, 256), 6, 80).unwrap().class(), Once0);
        assert_eq!(exl3_bank_key(&exl3_manifest(Post10, 256), 6, 80).unwrap().class(), Post10);
        // once0 must not carry a limit; post10 must; neither may be pre-clamp or a ladder export.
        for (key, value) in [("swiglu_limit", serde_json::json!(10.0)), ("activation", serde_json::json!("silu_clamp")),
            ("capacity", serde_json::json!(128)), ("decode_capacity", serde_json::json!(false)),
            ("input_format", serde_json::json!("fp8_e4m3_ue8m0_k32")), ("output_dtype", serde_json::json!("fp32")),
            ("row_addresses", serde_json::json!(true)), ("hidden", serde_json::json!(5120))] {
            let mut manifest = exl3_manifest(Once0, 256);
            manifest[key] = value;
            assert!(exl3_bank_key(&manifest, 6, 80).is_err(), "{key}");
        }
        let mut unlimited = exl3_manifest(Post10, 256);
        unlimited["swiglu_limit"] = serde_json::Value::Null;
        assert!(exl3_bank_key(&unlimited, 6, 80).is_err());
    }

    #[test]
    fn stores_refuse_the_other_format_and_name_fixed_capacity_exports() {
        let fp8 = all_layers(LingRoutedRole::Rtx, LingRoutedFormat::Fp8, 1).required()[0];
        let exl3 = all_layers(LingRoutedRole::Spark, LingRoutedFormat::Exl3K45Mul1, 1).required()[0];
        let store = LingBankStore::new("/opt/ling");
        assert_eq!(store.fp8(fp8).unwrap().directory(), Path::new("/opt/ling/fp8-ling3/rtx/tp1-w1280-once0-v1"));
        assert_eq!(store.exl3(exl3, 80).unwrap().directory(),
            Path::new("/opt/ling/exl3-ling3-k45-mul1/spark/tp1-w1280-once0-v1/m80"));
        assert!(store.fp8(exl3).is_err() && store.exl3(fp8, 80).is_err());
    }
}
