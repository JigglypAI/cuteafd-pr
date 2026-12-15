//! Shared attention quality tier, independent of core and KV storage.
use super::PlanError;
pub use cuteafd_core::attention::AttentionPrecision;

pub const OPTION: &str = "--attention-precision";

/// The attention quality tiers provided by a family's programs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrecisionSupport {
    pub modes: &'static [AttentionPrecision],
    pub source: &'static str,
}

pub const BF16_ONLY: PrecisionSupport = PrecisionSupport {
    modes: &[AttentionPrecision::Bf16, AttentionPrecision::Fp8],
    source: "no qualified FP8 attention tier; both settings retain native attention (#2146)",
};
/// The key is accepted, but this MLA family has no qualified lower tier.
pub const MLA_BF16_ONLY: PrecisionSupport = PrecisionSupport {
    modes: &[AttentionPrecision::Bf16, AttentionPrecision::Fp8],
    source: "no qualified lower attention tier; both settings use BF16-tier attention (#2146)",
};
pub const MLA: PrecisionSupport = PrecisionSupport {
    modes: &[AttentionPrecision::Bf16, AttentionPrecision::Fp8],
    source: "shared MLA BF16-tier default; faster, lower-quality FP8 attention is opt-in (#2146)",
};

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Resolved {
    pub mode: AttentionPrecision,
    pub reason: String,
}

pub fn resolve(family: &dyn super::Family, requested: AttentionPrecision) -> Result<Resolved, PlanError> {
    let support = family.attention_precision();
    if support.modes.contains(&requested) {
        let mode = if support != MLA { AttentionPrecision::Bf16 } else { requested };
        Ok(Resolved { mode, reason: support.source.into() })
    } else {
        Err(PlanError::UnsupportedValue {
            option: OPTION, value: requested.name().into(), family: family.id().into(),
            reason: format!("no {} attention program is exported (available: {}); {}", requested.name(),
                support.modes.iter().map(|mode| mode.name()).collect::<Vec<_>>().join(", "), support.source),
        })
    }
}
