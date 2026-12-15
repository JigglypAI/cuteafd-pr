//! Independent Spark prefill and decode/verify reply selections.
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt, str::FromStr};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SparkReplyFormat {
    #[default]
    Bf16,
    Fp8,
    Nvfp4,
    /// K1 v1 asymmetric per-64 `i8` groups. Only families whose partial replies are
    /// normalized after the reply (Ergo) produce it.
    I8,
    /// The row-scaled signed 6-bit record (`crate::i6_row`). Ergo EXL3 experts only.
    I6,
}

/// Explicit selections remain optional so omission retains each family's defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparkReplyFormats {
    pub prefill: Option<SparkReplyFormat>,
    pub decode: Option<SparkReplyFormat>,
}

static REQUESTED: std::sync::OnceLock<SparkReplyFormats> = std::sync::OnceLock::new();

/// Common CLI selections, fixed before model planning or allocation.
pub fn set_requested(formats: SparkReplyFormats) -> Result<(), &'static str> {
    REQUESTED.set(formats).map_err(|_| "Spark reply formats were already initialized")
}
pub fn requested() -> SparkReplyFormats {
    REQUESTED.get().copied().unwrap_or_default()
}

/// Refusal of an `i8` or `i6` selection outside the families that produce it. Every other
/// family's reply code may treat `SparkReplyFormat::I8` and `I6` as unreachable behind it.
pub const ERGO_FORMATS: &str = "SPARK_PREFILL_REPLY_FORMAT / SPARK_DECODE_REPLY_FORMAT = i8 or i6 is an Ergo reply format";

impl SparkReplyFormats {
    /// Whether either phase selects a format only Ergo's per-expert partial replies produce.
    pub fn selects_ergo_format(self) -> bool {
        [self.prefill, self.decode].iter().any(|f| f.is_some_and(SparkReplyFormat::ergo_only))
    }

    /// `i8` and `i6` replies exist only where partials are normalized after the reply (Ergo).
    pub fn require_family(self, family: &str) -> Result<(), &'static str> {
        if self.selects_ergo_format() && family != "ergo" { Err(ERGO_FORMATS) } else { Ok(()) }
    }

    pub fn prefill(self, partial: bool) -> SparkReplyFormat {
        SparkReplyFormat::resolve(self.prefill, partial)
    }

    pub fn decode(self) -> SparkReplyFormat {
        self.decode.unwrap_or_default()
    }

    pub fn can_compress(self) -> bool {
        self.prefill(false) != SparkReplyFormat::Bf16 || self.decode() != SparkReplyFormat::Bf16
    }

    /// `(request id, is prefill)` per row. A mixed unit uses the decode
    /// selection without changing scheduler packing. Only omitted prefill
    /// selections retain the per-request small-row BF16 fallback.
    pub fn combined(self, rows: impl IntoIterator<Item = (u64, bool)>) -> ReplyDecision {
        let mut counts = BTreeMap::<u64, usize>::new();
        let mut prefill_rows = 0;
        let mut non_prefill = false;
        for (id, prefill) in rows {
            prefill_rows += usize::from(prefill);
            non_prefill |= !prefill;
            *counts.entry(id).or_default() += 1;
        }
        let format = if counts.is_empty() {
            SparkReplyFormat::Bf16
        } else if non_prefill {
            self.decode()
        } else if self.prefill.is_none() && counts.values().any(|&n| n <= 64) {
            SparkReplyFormat::Bf16
        } else {
            self.prefill(false)
        };
        ReplyDecision { format, prefill_rows, mixed: non_prefill && prefill_rows > 0 }
    }
}

impl SparkReplyFormat {
    /// `i8` and `i6`: records only Ergo's per-expert partial replies produce.
    pub const fn ergo_only(self) -> bool {
        matches!(self, Self::I8 | Self::I6)
    }

    pub fn row_bytes(self, hidden: usize) -> Option<usize> {
        if hidden == 0 || hidden % 32 != 0 {
            return None;
        }
        match self {
            Self::Bf16 => hidden.checked_mul(2),
            Self::Fp8 => hidden.checked_add(hidden / 32),
            Self::Nvfp4 => (hidden / 2).checked_add(hidden / 16),
            Self::I8 => hidden.checked_add(hidden / 32)?.checked_add(hidden / 64),
            Self::I6 => crate::i6_row::record_bytes(hidden),
        }
    }

    /// The one source of omission defaults: Muse preserves its split-wire
    /// NVFP4 prefill; all combined-reply families preserve BF16.
    pub fn resolve(requested: Option<Self>, partial_replies: bool) -> Self {
        requested.unwrap_or(if partial_replies {
            Self::Nvfp4
        } else {
            Self::Bf16
        })
    }

}

/// `SPARK_REPLY_TRANSFORM`: the reference transform on compressed Spark partial replies
/// (`crate::reply_ref`). `mean` sends each record against its rank's mean direction (the
/// weights' top singular vector where calibration is too thin), `svd` against the weights'
/// top singular vector only. BF16 phases stay plain by definition.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SparkReplyTransform {
    #[default]
    Off,
    Mean,
    Svd,
}

static TRANSFORM: std::sync::OnceLock<Option<SparkReplyTransform>> = std::sync::OnceLock::new();

/// The common CLI selection, fixed before model planning or allocation.
pub fn set_requested_transform(transform: Option<SparkReplyTransform>) -> Result<(), &'static str> {
    TRANSFORM.set(transform).map_err(|_| "Spark reply transform was already initialized")
}
/// `None` when unset: Ergo then follows its prefill format, every other family serves `off`.
pub fn requested_transform() -> Option<SparkReplyTransform> {
    TRANSFORM.get().copied().unwrap_or_default()
}

/// Why a reply transform selection is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplyTransformRefusal {
    /// `mean` without the package's `reply_ref` sidecar.
    NoSidecar,
    /// The sidecar's source identity differs from the package's.
    SourceMismatch,
    /// A family whose Sparks combine their own replies.
    NoPartialReplies,
    /// No Spark expert ranks (`spark_ranks == 0`).
    NoSparkWire,
    /// Plain NVFP4 replies: the E4M3 scale floor loses the residual.
    FormatFloor,
    /// MXFP4 tiled experts have no row-wide referenced writer.
    ExpertsUnsupported,
    /// The transform is set and no phase resolves to a qualified referenced format
    /// (EXL3 `i6` or `i8` prefill).
    PhaseFormat,
    /// `i6` replies on MXFP4 experts: the tiled epilogue has no row maximum.
    I6ExpertsUnsupported,
    /// `ERGO_SPARK_EXL3=grouped`: only i6 prefill has a referenced writer.
    GroupedReplies,
    /// An unknown sidecar schema.
    UnknownSchema,
    /// The package here is a copy outside the Hub cache, or its sidecar file is missing or incomplete.
    IdentityUnverified,
    /// The sidecar payload, metadata or shape differs from the manifest's `reply_ref`.
    SidecarDigest,
    /// No referenced writer or combine is bound in this build.
    KernelsNotBound,
}

impl fmt::Display for ReplyTransformRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoSidecar => "SPARK_REPLY_TRANSFORM=mean needs the package's reply_ref sidecar (made by the reply_ref tool); SPARK_REPLY_TRANSFORM=off serves without it",
            Self::SourceMismatch => "SPARK_REPLY_TRANSFORM refused: the reply_ref sidecar was computed from a different source checkpoint than this package's",
            Self::NoPartialReplies => "SPARK_REPLY_TRANSFORM applies to per-expert partial replies; this family's Sparks combine their replies",
            Self::NoSparkWire => "SPARK_REPLY_TRANSFORM needs Spark expert ranks; this layout has none",
            Self::FormatFloor => "SPARK_REPLY_TRANSFORM refuses plain NVFP4 replies (the E4M3 scale floor loses the residual); use a row-scaled, i6, i8 or fp8 reply",
            Self::ExpertsUnsupported => "SPARK_REPLY_TRANSFORM has no MXFP4 tiled-expert writer; serve EXL3 experts or leave it off",
            Self::PhaseFormat => "SPARK_REPLY_TRANSFORM applies to EXL3 i6 or i8 prefill replies; set SPARK_PREFILL_REPLY_FORMAT=i6 or i8, or leave it off",
            Self::I6ExpertsUnsupported => "SPARK_PREFILL_REPLY_FORMAT / SPARK_DECODE_REPLY_FORMAT = i6 needs EXL3 experts: the MXFP4 tiled epilogue has no row maximum",
            Self::GroupedReplies => "ERGO_SPARK_EXL3=grouped with mean requires SPARK_PREFILL_REPLY_FORMAT=i6",
            Self::UnknownSchema => "SPARK_REPLY_TRANSFORM refused: unknown reply_ref sidecar schema",
            Self::IdentityUnverified => "SPARK_REPLY_TRANSFORM needs the package in the Hub or SparkNest cache with its complete reply_ref sidecar file: this one is a copy elsewhere, or the file is missing or incomplete; SPARK_REPLY_TRANSFORM=off serves without it",
            Self::SidecarDigest => "SPARK_REPLY_TRANSFORM refused: the reply_ref sidecar payload, metadata or shape differs from the manifest's reply_ref",
            Self::KernelsNotBound => "SPARK_REPLY_TRANSFORM=mean or svd is refused: the reply-transform kernels are not bound in this build; leave it off",
        })
    }
}

impl std::error::Error for ReplyTransformRefusal {}

impl SparkReplyTransform {
    /// The checks possible before a checkpoint opens. `family` is the planner's family id,
    /// or `None` for a command that serves no Ergo partial replies and does not know its
    /// family. Ergo defers every value to its one per-phase resolver
    /// (`cuteafd_loader::families::ergo::replies::ErgoPartialPolicy::resolve`), run once
    /// its checkpoint opens; every other selection than `off` ends here.
    pub fn admit(self, family: Option<&str>, formats: SparkReplyFormats) -> Result<(), ReplyTransformRefusal> {
        if self == Self::Off {
            return Ok(());
        }
        match family {
            Some("ergo") => Ok(()),
            // Muse's partial replies are plain NVFP4 unless a phase asks otherwise.
            Some("muse_spark") if [formats.prefill(true), formats.decode()].contains(&SparkReplyFormat::Nvfp4) =>
                Err(ReplyTransformRefusal::FormatFloor),
            None | Some("muse_spark") => Err(ReplyTransformRefusal::KernelsNotBound),
            Some(_) => Err(ReplyTransformRefusal::NoPartialReplies),
        }
    }
}

impl fmt::Display for SparkReplyTransform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Off => "off",
            Self::Mean => "mean",
            Self::Svd => "svd",
        })
    }
}

impl FromStr for SparkReplyTransform {
    type Err = &'static str;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "off" => Ok(Self::Off),
            "mean" => Ok(Self::Mean),
            "svd" => Ok(Self::Svd),
            _ => Err("Spark reply transform must be off, mean or svd"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplyDecision {
    pub format: SparkReplyFormat,
    pub prefill_rows: usize,
    pub mixed: bool,
}

impl fmt::Display for SparkReplyFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
            Self::I8 => "i8",
            Self::I6 => "i6",
        })
    }
}
impl FromStr for SparkReplyFormat {
    type Err = &'static str;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            "nvfp4" => Ok(Self::Nvfp4),
            "i8" => Ok(Self::I8),
            "i6" => Ok(Self::I6),
            _ => Err("Spark reply format must be bf16, fp8, nvfp4, i8 or i6"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_nine_pairs_follow_the_unit_phase_at_every_width() {
        use SparkReplyFormat::*;
        for prefill in [Bf16, Fp8, Nvfp4] {
            for decode in [Bf16, Fp8, Nvfp4] {
                let policy = SparkReplyFormats { prefill: Some(prefill), decode: Some(decode) };
                for n in [1, 8, 64, 65, 2752] {
                    assert_eq!(policy.combined((0..n).map(|_| (1, true))).format, prefill);
                    assert_eq!(policy.combined((0..n).map(|_| (1, false))).format, decode);
                }
                let mixed = policy.combined([(1, true), (2, false)]);
                assert_eq!(mixed.format, decode);
                assert!(mixed.mixed);
                assert_eq!(mixed.prefill_rows, 1);
                assert_eq!(policy.combined([(1, true), (2, true)]).format, prefill);
                assert!(!policy.combined([(1, false)]).mixed);
                assert_eq!(policy.combined([]).format, Bf16);
            }
        }
    }

    #[test]
    fn omitted_phase_defaults_do_not_leak_between_selections() {
        use SparkReplyFormat::*;
        let omitted = SparkReplyFormats::default();
        assert_eq!((omitted.prefill(false), omitted.prefill(true), omitted.decode()), (Bf16, Nvfp4, Bf16));
        for n in [1, 64, 65] {
            assert_eq!(omitted.combined((0..n).map(|_| (1, true))).format, Bf16);
            assert_eq!(SparkReplyFormats { decode: Some(Fp8), ..omitted }
                .combined((0..n).map(|_| (1, true))).format, Bf16);
            assert_eq!(SparkReplyFormats { prefill: Some(Fp8), ..omitted }
                .combined((0..n).map(|_| (1, false))).format, Bf16);
        }
    }
    #[test]
    fn reply_transform_defaults_off_and_only_ergo_defers_other_values() {
        use ReplyTransformRefusal::*;
        assert_eq!(SparkReplyTransform::default(), SparkReplyTransform::Off);
        for (text, value) in [("off", SparkReplyTransform::Off), ("mean", SparkReplyTransform::Mean),
            ("svd", SparkReplyTransform::Svd)] {
            assert_eq!(text.parse::<SparkReplyTransform>(), Ok(value));
            assert_eq!(value.to_string(), text);
        }
        assert!("on".parse::<SparkReplyTransform>().is_err());
        let omitted = SparkReplyFormats::default();
        let i8 = SparkReplyFormats { prefill: Some(SparkReplyFormat::I8), decode: Some(SparkReplyFormat::I8) };
        for family in [None, Some("ergo"), Some("muse_spark"), Some("glm5_flash")] {
            assert_eq!(SparkReplyTransform::Off.admit(family, omitted), Ok(()));
        }
        for transform in [SparkReplyTransform::Mean, SparkReplyTransform::Svd] {
            assert_eq!(transform.admit(None, omitted), Err(KernelsNotBound));
            // Ergo defers to its per-phase resolver once the checkpoint opens.
            assert_eq!(transform.admit(Some("ergo"), i8), Ok(()));
            assert_eq!(transform.admit(Some("ergo"), omitted), Ok(()));
            assert_eq!(transform.admit(Some("glm5_flash"), omitted), Err(NoPartialReplies));
            assert_eq!(transform.admit(Some("muse_spark"), omitted), Err(FormatFloor));
            assert_eq!(transform.admit(Some("muse_spark"), SparkReplyFormats {
                prefill: Some(SparkReplyFormat::Fp8), decode: Some(SparkReplyFormat::Fp8) }), Err(KernelsNotBound));
            assert!(KernelsNotBound.to_string().contains("not bound"));
        }
    }

    #[test]
    fn layouts_and_omission_defaults() {
        assert_eq!(SparkReplyFormat::Bf16.row_bytes(5120), Some(10240));
        assert_eq!(SparkReplyFormat::Fp8.row_bytes(5120), Some(5280));
        assert_eq!(SparkReplyFormat::Nvfp4.row_bytes(5120), Some(2880));
        assert_eq!(
            SparkReplyFormat::resolve(None, false),
            SparkReplyFormat::Bf16
        );
        assert_eq!(
            SparkReplyFormat::resolve(None, true),
            SparkReplyFormat::Nvfp4
        );
        assert_eq!(
            SparkReplyFormat::resolve(Some(SparkReplyFormat::Bf16), true),
            SparkReplyFormat::Bf16
        );
    }
}
