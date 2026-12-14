//! Explicit phase-static Ergo Spark partial-reply policy and wire bounds.
//!
//! Every prefill step selects the prefill phase wire format and every
//! decode/verify step selects the decode phase wire format. Omitted, EXL3 prefill is
//! `I6` with the `mean` reference when the package carries its `reply_ref` sidecar and its
//! weights can be identified ([`SidecarState`], operator decision 2026-12-15) and `I8` otherwise; MXFP4 prefill is `I8`; decode is
//! `Bf16`. EXL3 `i8` passes the extra-optimization gate against BF16 replies. MXFP4 `i8` fails it (prefill
//! ΔKL +0.0041, KL upper95 0.0084) and is the default anyway by operator
//! decision #214 for its 1.50x 8K prefill; `bf16` opts out. Ergo normalizes
//! each expert after the reply, so its
//! NVFP4 reply is the row-scaled record (`cuteafd_core::nvfp4_row`), never plain
//! NVFP4.
//! Format choice never depends on per-request segment
//! length, batch composition, or batch row count, preserving strict
//! decode/speculative invariance and exact prefix-cache restores.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartialFormat {
    Bf16,
    Nvfp4,
    Fp8,
    /// K1 v1 per-64 `i8` groups (`cuteafd_core::i8_row`).
    I8,
    /// Row-scaled signed 6-bit codes (`cuteafd_core::i6_row`). EXL3 experts only.
    I6,
}

impl PartialFormat {
    /// Bytes of one `width`-element partial record (`8192` -> BF16 `16384`, FP8 `8448`,
    /// `i8` `8576`, row-scaled NVFP4 `4624`).
    pub const fn row_bytes(self, width: usize) -> usize {
        match self {
            Self::Bf16 => width * 2,
            Self::Nvfp4 => width / 2 + width / 16 + cuteafd_core::nvfp4_row::ROW_SCALE_BYTES,
            Self::Fp8 => width + width / 32,
            Self::I8 => width + width / 32 + width / 64,
            Self::I6 => width * 6 / 8 + width / 32 + cuteafd_core::i6_row::TRAILER_BYTES,
        }
    }
}

impl From<cuteafd_core::SparkReplyFormat> for PartialFormat {
    fn from(format: cuteafd_core::SparkReplyFormat) -> Self {
        match format {
            cuteafd_core::SparkReplyFormat::Bf16 => Self::Bf16,
            cuteafd_core::SparkReplyFormat::Fp8 => Self::Fp8,
            cuteafd_core::SparkReplyFormat::Nvfp4 => Self::Nvfp4,
            cuteafd_core::SparkReplyFormat::I8 => Self::I8,
            cuteafd_core::SparkReplyFormat::I6 => Self::I6,
        }
    }
}

impl From<PartialFormat> for cuteafd_core::SparkReplyFormat {
    fn from(format: PartialFormat) -> Self {
        match format {
            PartialFormat::Bf16 => Self::Bf16,
            PartialFormat::Nvfp4 => Self::Nvfp4,
            PartialFormat::Fp8 => Self::Fp8,
            PartialFormat::I8 => Self::I8,
            PartialFormat::I6 => Self::I6,
        }
    }
}

impl PartialFormat {
    /// Bytes of one record at `width`, with or without the reference transform: FP8 and
    /// `i8` append the 16-byte gain trailer (`cuteafd_core::reply_ref::TRAILER_BYTES`);
    /// row-scaled NVFP4 and `i6` carry the gain in their own trailer.
    pub const fn record_bytes(self, width: usize, reference: bool) -> usize {
        let appended = if reference && matches!(self, Self::Fp8 | Self::I8) {
            cuteafd_core::reply_ref::TRAILER_BYTES
        } else {
            0
        };
        self.row_bytes(width) + appended
    }

    /// The record codec a referenced phase writes (`cuteafd_core::reply_ref`); BF16 never
    /// carries a reference, and Ergo's NVFP4 is the row-scaled record.
    pub const fn reference_format(self) -> Option<cuteafd_core::reply_ref::ReferenceFormat> {
        use cuteafd_core::reply_ref::ReferenceFormat;
        match self {
            Self::Bf16 => None,
            Self::Nvfp4 => Some(ReferenceFormat::Nvfp4Row),
            Self::Fp8 => Some(ReferenceFormat::Fp8),
            Self::I8 => Some(ReferenceFormat::I8),
            Self::I6 => Some(ReferenceFormat::I6),
        }
    }
}

/// One phase's resolved reply wire: the record format and whether its records carry the
/// reference transform (request flag `PARTIAL_REFERENCE`, RFC #573 §1a).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhaseWire {
    pub format: PartialFormat,
    pub reference: bool,
}

impl PhaseWire {
    pub const fn plain(format: PartialFormat) -> Self {
        Self { format, reference: false }
    }

    pub const fn record_bytes(self, width: usize) -> usize {
        self.format.record_bytes(width, self.reference)
    }
}

impl std::fmt::Display for PhaseWire {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{}", cuteafd_core::SparkReplyFormat::from(self.format), if self.reference { " with mean" } else { "" })
    }
}

/// The one resolution of `(format, transform)` per phase (RFC #573 §1a, contract C1). Score
/// steps take the prefill wire; decode and MtpVerify take the decode wire. Admission, stride,
/// the request flag, the worker check, the writer and the inverse all read this value and
/// never the raw keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErgoPhases {
    pub prefill: PhaseWire,
    pub decode: PhaseWire,
}

impl ErgoPhases {
    /// Both phases plain: what [`ErgoPartialPolicy::resolve`] returns with the transform off.
    pub const fn plain(prefill: PartialFormat, decode: PartialFormat) -> Self {
        Self { prefill: PhaseWire::plain(prefill), decode: PhaseWire::plain(decode) }
    }

    /// The served formats, as the admission request pins them: an omitted or replaced key is
    /// not what a candidate serves.
    pub fn formats(self) -> cuteafd_core::spark_reply::SparkReplyFormats {
        cuteafd_core::spark_reply::SparkReplyFormats {
            prefill: Some(self.prefill.format.into()), decode: Some(self.decode.format.into()) }
    }

    pub const fn phase(self, prefill: bool) -> PhaseWire {
        if prefill { self.prefill } else { self.decode }
    }

    /// Whether any phase carries the reference: only then do the direction tables, the
    /// staging and the gather exist (contract C5: fail closed, allocate nothing otherwise).
    pub const fn reference(self) -> bool {
        self.prefill.reference || self.decode.reference
    }

    /// Maximum single-rank partial reply payload across both phases, trailers included.
    /// `decode_rows` bounds the decode/verify step rows.
    pub fn max_rank_bytes(self, unit_rows: usize, decode_rows: usize, topk: usize, width: usize) -> usize {
        let prefill = topk * unit_rows * self.prefill.record_bytes(width);
        let decode = topk * unit_rows.min(decode_rows) * self.decode.record_bytes(width);
        prefill.max(decode)
    }

    /// 16-byte-aligned per-row intake plane width covering `max_rank_bytes` over `unit_rows`.
    pub fn intake_row_bytes(self, unit_rows: usize, decode_rows: usize, topk: usize, width: usize) -> usize {
        self.max_rank_bytes(unit_rows, decode_rows, topk, width)
            .div_ceil(unit_rows.max(1))
            .next_multiple_of(16)
    }
}

/// What `mean` finds at a checkpoint's location ([`super::reply_ref::sidecar`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidecarState {
    /// The manifest has no `reply_ref` entry.
    Absent,
    /// The entry exists, but its file is missing or the weights have no published identity.
    Unverified,
    Ready,
}

/// The inputs of [`ErgoPartialPolicy::resolve`], forwarded identically to main, plan, the
/// launcher dry-run and every Spark worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplyInputs {
    pub formats: cuteafd_core::spark_reply::SparkReplyFormats,
    /// `None` when `SPARK_REPLY_TRANSFORM` is unset.
    pub transform: Option<cuteafd_core::spark_reply::SparkReplyTransform>,
    pub experts: super::NativeSparkFormat,
    pub sidecar: SidecarState,
    /// The EXL3 Spark backend that serves this world ([`spark_backend`]): it owns the reply writers.
    pub spark_exl3: cuteafd_core::ErgoSparkExl3Mode,
}

impl ReplyInputs {
    /// The process's forwarded selection (`SPARK_PREFILL_REPLY_FORMAT`,
    /// `SPARK_DECODE_REPLY_FORMAT`, `SPARK_REPLY_TRANSFORM`) for a checkpoint whose
    /// experts are `experts`; `sidecar` is what its opened view offers `mean`.
    pub fn requested(experts: super::NativeSparkFormat, sidecar: SidecarState, world: usize) -> Self {
        Self {
            formats: cuteafd_core::spark_reply::requested(),
            transform: cuteafd_core::spark_reply::requested_transform(),
            experts,
            sidecar,
            spark_exl3: spark_backend(cuteafd_core::ergo_spark_exl3_mode(), experts, world),
        }
    }

    /// The same checkpoint and backend with every reply key unset: resolves to the defaults.
    pub fn omitted(self) -> Self {
        Self { formats: Default::default(), transform: None, ..self }
    }
}

/// The backend that writes the replies of `world` Spark ranks when `ERGO_SPARK_EXL3` is
/// `selected`: grouped serves EXL3 TP6 only, so anything else replies from the rank path (an
/// explicit grouped selection there is refused as such by `ErgoSparkExl3Mode::validate_ergo`).
pub fn spark_backend(selected: cuteafd_core::ErgoSparkExl3Mode, experts: super::NativeSparkFormat, world: usize)
    -> cuteafd_core::ErgoSparkExl3Mode {
    match selected.validate_ergo(experts == super::NativeSparkFormat::Exl3, world) {
        Ok(()) => selected,
        Err(_) => cuteafd_core::ErgoSparkExl3Mode::Rank,
    }
}

/// What an opened checkpoint offers `mean` (#573).
pub fn sidecar(checkpoint: &crate::plan::Checkpoint) -> SidecarState {
    checkpoint.view.as_ref().map_or(SidecarState::Absent, super::reply_ref::sidecar)
}

/// The namespace of the one Ergo partial-reply resolver ([`Self::resolve`]).
pub enum ErgoPartialPolicy {}

impl ErgoPartialPolicy {
    /// The prefill format and transform with omitted keys filled in. `mean` is EXL3's default
    /// with a usable sidecar, and what `i6` prefill means unless the transform is set to `off`.
    /// An omitted transform never refuses EXL3: where `mean` cannot run, `i8` serves.
    fn prefill(inputs: ReplyInputs) -> (PartialFormat, cuteafd_core::spark_reply::SparkReplyTransform) {
        use cuteafd_core::{spark_reply::SparkReplyTransform as Transform, SparkReplyFormat};
        let exl3 = inputs.experts == super::NativeSparkFormat::Exl3;
        let ready = inputs.sidecar == SidecarState::Ready;
        if exl3 && !ready && inputs.transform.is_none() && inputs.formats.prefill == Some(SparkReplyFormat::I6) {
            return (PartialFormat::I8, Transform::Off);
        }
        let transform = inputs.transform.unwrap_or(match inputs.formats.prefill {
            None if exl3 && ready => Transform::Mean,
            Some(SparkReplyFormat::I6) => Transform::Mean,
            _ => Transform::Off,
        });
        let default = if exl3 && transform == Transform::Mean { PartialFormat::I6 } else { PartialFormat::I8 };
        (inputs.formats.prefill.map_or(default, Into::into), transform)
    }

    /// Why [`Self::resolve`] serves the prefill wire it does, for the startup log and the plan.
    pub fn prefill_reason(inputs: ReplyInputs) -> &'static str {
        use super::NativeSparkFormat::{Exl3, Mxfp4};
        use cuteafd_core::SparkReplyFormat::I6;
        use SidecarState::{Absent, Ready, Unverified};
        match (inputs.formats.prefill, inputs.transform, inputs.experts) {
            (None, None, Mxfp4) => "default for MXFP4 experts",
            (None | Some(I6), None, Exl3) => match (inputs.sidecar, inputs.formats.prefill) {
                (Ready, None) => "default: the package carries the reply_ref sidecar",
                (Ready, Some(_)) => "SPARK_PREFILL_REPLY_FORMAT=i6 uses mean unless SPARK_REPLY_TRANSFORM=off",
                (Absent, None) => "default: the package has no reply_ref sidecar",
                (Absent, Some(_)) =>
                    "instead of i6 with mean: the package has no reply_ref sidecar. SPARK_REPLY_TRANSFORM=off serves plain i6",
                (Unverified, _) =>
                    "instead of i6 with mean: this copy of the package lacks the reply_ref sidecar file or the published \
                     sha256 of its expert shards. Use the Hub cache snapshot, or a complete copy with layout-repack.json",
            },
            (Some(_), None, _) => "SPARK_PREFILL_REPLY_FORMAT",
            (None, Some(_), _) => "SPARK_REPLY_TRANSFORM",
            (Some(_), Some(_), _) => "SPARK_PREFILL_REPLY_FORMAT and SPARK_REPLY_TRANSFORM",
        }
    }

    /// Resolves both phases once (RFC #573 §1a). With the transform `off`, every
    /// combination keeps its plain behaviour, except that `i6` needs EXL3 experts. With
    /// `mean` (PR5), only EXL3 `i6`/`i8` prefill carries the reference; decode and MtpVerify
    /// stay plain in their own format.
    pub fn resolve(inputs: ReplyInputs) -> Result<ErgoPhases, cuteafd_core::spark_reply::ReplyTransformRefusal> {
        use super::NativeSparkFormat;
        use cuteafd_core::spark_reply::{ReplyTransformRefusal as Refusal, SparkReplyTransform as Transform};
        let (prefill, transform) = Self::prefill(inputs);
        let decode = PartialFormat::from(inputs.formats.decode());
        if inputs.experts == NativeSparkFormat::Mxfp4 && (prefill == PartialFormat::I6 || decode == PartialFormat::I6) {
            return Err(Refusal::I6ExpertsUnsupported);
        }
        let grouped = inputs.experts == NativeSparkFormat::Exl3
            && inputs.spark_exl3 == cuteafd_core::ErgoSparkExl3Mode::Grouped;
        let plain = ErgoPhases::plain(prefill, decode);
        match transform {
            Transform::Off => return Ok(plain),
            // The weights-only direction (RFC §7 step 2) has no derivation bound yet.
            Transform::Svd => return Err(Refusal::KernelsNotBound),
            Transform::Mean => {}
        }
        if inputs.experts == NativeSparkFormat::Mxfp4 {
            return Err(Refusal::ExpertsUnsupported);
        }
        if grouped && prefill != PartialFormat::I6 {
            return Err(Refusal::GroupedReplies);
        }
        match inputs.sidecar {
            SidecarState::Absent => return Err(Refusal::NoSidecar),
            SidecarState::Unverified => return Err(Refusal::IdentityUnverified),
            SidecarState::Ready => {}
        }
        if !matches!(prefill, PartialFormat::I8 | PartialFormat::I6) {
            return Err(Refusal::PhaseFormat);
        }
        Ok(ErgoPhases { prefill: PhaseWire { format: prefill, reference: true }, ..plain })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::ergo::NativeSparkFormat;
    use cuteafd_core::{spark_reply::SparkReplyFormats, SparkReplyFormat};

    /// The plain (transform `off`) resolution of `formats` on `experts`.
    fn plain(formats: SparkReplyFormats, experts: NativeSparkFormat) -> (PartialFormat, PartialFormat) {
        let phases = ErgoPartialPolicy::resolve(ReplyInputs {
            formats, transform: Some(cuteafd_core::spark_reply::SparkReplyTransform::Off), experts, sidecar: SidecarState::Absent, spark_exl3: cuteafd_core::ErgoSparkExl3Mode::Rank,
        }).unwrap();
        assert!(!phases.reference());
        (phases.prefill.format, phases.decode.format)
    }

    /// With the transform off, omitted prefill replies are `i8` and decode is BF16 on both
    /// expert formats. An explicit selection always wins.
    #[test]
    fn omitted_prefill_follows_the_experts_and_explicit_formats_override() {
        let unset = SparkReplyFormats::default();
        assert_eq!(plain(unset, NativeSparkFormat::Exl3), (PartialFormat::I8, PartialFormat::Bf16));
        assert_eq!(plain(unset, NativeSparkFormat::Mxfp4), (PartialFormat::I8, PartialFormat::Bf16));
        // Decision #214's opt-out: an explicit bf16 restores BF16 MXFP4 prefill replies.
        assert_eq!(plain(SparkReplyFormats { prefill: Some(SparkReplyFormat::Bf16), decode: None },
            NativeSparkFormat::Mxfp4), (PartialFormat::Bf16, PartialFormat::Bf16));
        for experts in [NativeSparkFormat::Exl3, NativeSparkFormat::Mxfp4] {
            for prefill in [SparkReplyFormat::Bf16, SparkReplyFormat::Fp8, SparkReplyFormat::Nvfp4, SparkReplyFormat::I8] {
                assert_eq!(plain(SparkReplyFormats { prefill: Some(prefill), decode: None }, experts),
                    (PartialFormat::from(prefill), PartialFormat::Bf16));
            }
            assert_eq!(plain(SparkReplyFormats { prefill: None, decode: Some(SparkReplyFormat::I8) }, experts),
                (PartialFormat::I8, PartialFormat::I8));
        }
    }

    /// Operator decision 2026-12-15: every case of an omitted transform, on both backends.
    #[test]
    fn omitted_transform_is_mean_for_exl3_i6_prefill_and_i6_with_mean_is_the_default_with_a_sidecar() {
        use cuteafd_core::{spark_reply::{ReplyTransformRefusal as R, SparkReplyTransform as T}, ErgoSparkExl3Mode::{Grouped, Rank}};
        use NativeSparkFormat::{Exl3, Mxfp4};
        use SparkReplyFormat::*;
        for (experts, sidecar, prefill, transform, served) in [
            (Exl3, true, None, None, Ok("i6 with mean")),
            (Exl3, false, None, None, Ok("i8")),
            (Exl3, true, Some(I6), None, Ok("i6 with mean")),
            // An unset transform never refuses EXL3: no plain i6 in place of i6 with mean.
            (Exl3, false, Some(I6), None, Ok("i8")),
            (Exl3, true, Some(I8), None, Ok("i8")),
            (Exl3, true, Some(Bf16), None, Ok("bf16")),
            (Exl3, true, Some(Fp8), None, Ok("fp8")),
            (Exl3, true, Some(Nvfp4), None, Ok("nvfp4")),
            (Exl3, true, None, Some(T::Off), Ok("i8")),
            (Exl3, true, Some(I6), Some(T::Off), Ok("i6")),
            (Exl3, true, None, Some(T::Mean), Ok("i6 with mean")),
            (Exl3, false, None, Some(T::Mean), Err(R::NoSidecar)),
            (Mxfp4, true, None, None, Ok("i8")),
            (Mxfp4, false, None, None, Ok("i8")),
            (Mxfp4, true, Some(I6), None, Err(R::I6ExpertsUnsupported)),
        ] {
            for spark_exl3 in [Grouped, Rank] {
                // An i6 decode selection never turns the reference on.
                for decode in [None, Some(I8), Some(I6)] {
                    if experts == Mxfp4 && decode == Some(I6) { continue; }
                    let at = |sidecar| ReplyInputs { formats: SparkReplyFormats { prefill, decode }, transform, experts, sidecar, spark_exl3 };
                    let inputs = at(if sidecar { SidecarState::Ready } else { SidecarState::Absent });
                    let phases = ErgoPartialPolicy::resolve(inputs);
                    assert_eq!(phases.map(|p| p.prefill.to_string()), served.map(str::to_owned), "{inputs:?}");
                    if !sidecar {
                        // A sidecar that cannot be used here serves the same, and only an explicit mean fails.
                        assert_eq!(ErgoPartialPolicy::resolve(at(SidecarState::Unverified)), phases.map_err(|e| match e {
                            R::NoSidecar => R::IdentityUnverified,
                            other => other,
                        }), "{inputs:?}");
                    }
                    if let Ok(phases) = phases {
                        assert_eq!(phases.decode, PhaseWire::plain(decode.unwrap_or_default().into()));
                    }
                }
            }
        }
        let reason = |experts, sidecar, prefill| ErgoPartialPolicy::prefill_reason(ReplyInputs {
            formats: SparkReplyFormats { prefill, decode: None }, transform: None, experts, sidecar, spark_exl3: Grouped });
        use SidecarState::{Absent, Ready, Unverified};
        assert_eq!(reason(Exl3, Ready, None), "default: the package carries the reply_ref sidecar");
        assert_eq!(reason(Exl3, Absent, None), "default: the package has no reply_ref sidecar");
        assert_eq!(reason(Mxfp4, Absent, None), "default for MXFP4 experts");
        for sidecar in [Ready, Absent, Unverified] {
            assert_eq!(reason(Exl3, sidecar, Some(I8)), "SPARK_PREFILL_REPLY_FORMAT");
        }
        for (sidecar, prefill, fix) in [(Unverified, None, "Hub cache snapshot"), (Unverified, Some(I6), "Hub cache snapshot"),
            (Absent, Some(I6), "SPARK_REPLY_TRANSFORM=off")] {
            let why = reason(Exl3, sidecar, prefill);
            assert!(why.starts_with("instead of i6 with mean: ") && why.contains(fix), "{why}");
        }
    }

    #[test]
    fn phase_static_policy_ignores_segment_lengths_and_covers_all_pairs() {
        assert_eq!(PartialFormat::Bf16.row_bytes(8192), 16384);
        assert_eq!(PartialFormat::Fp8.row_bytes(8192), 8448);
        assert_eq!(PartialFormat::Nvfp4.row_bytes(8192), 4624);
        assert_eq!(Some(PartialFormat::I8.row_bytes(8192)), cuteafd_core::i8_row::record_bytes(8192));
        assert_eq!(PartialFormat::from(SparkReplyFormat::I8), PartialFormat::I8);
        assert_eq!(cuteafd_core::nvfp4_row::record_bytes(8192), Some(4624));

        for prefill in [SparkReplyFormat::Bf16, SparkReplyFormat::Fp8, SparkReplyFormat::Nvfp4, SparkReplyFormat::I6] {
            for decode in [SparkReplyFormat::Bf16, SparkReplyFormat::Fp8, SparkReplyFormat::Nvfp4, SparkReplyFormat::I6] {
                let (p, d) = plain(SparkReplyFormats { prefill: Some(prefill), decode: Some(decode) },
                    NativeSparkFormat::Exl3);
                assert_eq!((p, d), (PartialFormat::from(prefill), PartialFormat::from(decode)));
                let phases = ErgoPhases { prefill: PhaseWire::plain(p), decode: PhaseWire::plain(d) };
                assert_eq!((phases.phase(true), phases.phase(false)), (phases.prefill, phases.decode));
                let bound = phases.max_rank_bytes(2752, 1024, 8, 8192);
                let expected = (8 * 2752 * p.row_bytes(8192)).max(8 * 1024 * d.row_bytes(8192));
                assert_eq!(bound, expected);
                let row = phases.intake_row_bytes(2752, 1024, 8, 8192);
                assert!(row * 2752 >= bound && row % 16 == 0);
            }
        }
    }

    /// RFC #573 §1a combinations table, every row.
    #[test]
    fn resolve_covers_every_row_of_the_combinations_table() {
        use cuteafd_core::spark_reply::{ReplyTransformRefusal as R, SparkReplyTransform as T};
        use SparkReplyFormat::*;
        let at = |prefill: Option<SparkReplyFormat>, decode: Option<SparkReplyFormat>, transform, experts, sidecar: bool| {
            let sidecar = if sidecar { SidecarState::Ready } else { SidecarState::Absent };
            ErgoPartialPolicy::resolve(ReplyInputs { formats: SparkReplyFormats { prefill, decode }, transform: Some(transform), experts, sidecar, spark_exl3: cuteafd_core::ErgoSparkExl3Mode::Rank })
        };
        let (exl3, mxfp4) = (NativeSparkFormat::Exl3, NativeSparkFormat::Mxfp4);
        // off: today's plain behaviour everywhere, plain i6 on EXL3 in both phases.
        for experts in [exl3, mxfp4] {
            for prefill in [None, Some(Bf16), Some(Fp8), Some(Nvfp4), Some(I8)] {
                for decode in [None, Some(Bf16), Some(Fp8), Some(Nvfp4), Some(I8)] {
                    let phases = at(prefill, decode, T::Off, experts, false).unwrap();
                    assert!(!phases.reference());
                    assert_eq!((phases.prefill.format, phases.decode.format),
                        (prefill.map_or(PartialFormat::I8, Into::into), decode.unwrap_or_default().into()));
                }
            }
        }
        let i6 = at(Some(I6), Some(I6), T::Off, exl3, false).unwrap();
        assert_eq!(i6, ErgoPhases { prefill: PhaseWire::plain(PartialFormat::I6), decode: PhaseWire::plain(PartialFormat::I6) });
        // MXFP4 i6, even with off.
        for transform in [T::Off, T::Mean, T::Svd] {
            assert_eq!(at(Some(I6), None, transform, mxfp4, true), Err(R::I6ExpertsUnsupported));
            assert_eq!(at(None, Some(I6), transform, mxfp4, true), Err(R::I6ExpertsUnsupported));
        }
        // EXL3 i8/i6 prefill under mean: transformed prefill, decode plain in its own format.
        for prefill in [I8, I6] {
            for decode in [None, Some(Bf16), Some(I8), Some(I6), Some(Fp8)] {
                let phases = at(Some(prefill), decode, T::Mean, exl3, true).unwrap();
                assert_eq!(phases.prefill, PhaseWire { format: prefill.into(), reference: true });
                assert_eq!(phases.decode, PhaseWire::plain(decode.unwrap_or_default().into()));
            }
        }
        // EXL3 bf16 / fp8 / nvfp4 prefill: PhaseFormat.
        for prefill in [Bf16, Fp8, Nvfp4] {
            assert_eq!(at(Some(prefill), Some(I8), T::Mean, exl3, true), Err(R::PhaseFormat));
        }
        // No sidecar: NoSidecar; MXFP4: ExpertsUnsupported; svd: not bound in this build.
        assert_eq!(at(Some(I8), None, T::Mean, exl3, false), Err(R::NoSidecar));
        assert_eq!(at(Some(I8), None, T::Mean, mxfp4, false), Err(R::ExpertsUnsupported));
        // svd never resolves, whatever the phase formats or sidecar (agy #22610 condition 1).
        for prefill in [None, Some(Bf16), Some(Fp8), Some(Nvfp4), Some(I8), Some(I6)] {
            for sidecar in [false, true] {
                assert_eq!(at(prefill, None, T::Svd, exl3, sidecar), Err(R::KernelsNotBound), "{prefill:?} {sidecar}");
            }
        }
    }

    /// Grouped serves EXL3 TP6 only: every other world, and MXFP4, keeps the rank writers.
    #[test]
    fn only_exl3_tp6_replies_come_from_the_grouped_backend() {
        use cuteafd_core::ErgoSparkExl3Mode::{Grouped, Rank};
        for world in 0..=8 {
            let grouped = if world == 6 { Grouped } else { Rank };
            assert_eq!(spark_backend(Grouped, NativeSparkFormat::Exl3, world), grouped, "TP{world}");
            assert_eq!(spark_backend(Grouped, NativeSparkFormat::Mxfp4, world), Rank, "TP{world}");
            assert_eq!(spark_backend(Rank, NativeSparkFormat::Exl3, world), Rank, "TP{world}");
        }
    }

    #[test]
    fn grouped_exl3_matches_plain_rank_formats_and_supports_mean_only_on_i6_prefill() {
        use cuteafd_core::{spark_reply::{ReplyTransformRefusal as R, SparkReplyTransform as T}, ErgoSparkExl3Mode::{Grouped, Rank}};
        use SparkReplyFormat::*;
        let at = |prefill, decode, transform, spark_exl3, experts| ErgoPartialPolicy::resolve(ReplyInputs {
            formats: SparkReplyFormats { prefill, decode }, transform: Some(transform), experts, sidecar: SidecarState::Ready, spark_exl3 });
        let exl3 = NativeSparkFormat::Exl3;
        for prefill in [None, Some(Bf16), Some(Fp8), Some(Nvfp4), Some(I8), Some(I6)] {
            for decode in [None, Some(Bf16), Some(Fp8), Some(Nvfp4), Some(I8), Some(I6)] {
                assert_eq!(at(prefill, decode, T::Off, Grouped, exl3), at(prefill, decode, T::Off, Rank, exl3));
                let mean = at(prefill, decode, T::Mean, Grouped, exl3);
                if matches!(prefill, None | Some(I6)) {
                    assert_eq!(mean, at(prefill, decode, T::Mean, Rank, exl3));
                    let phases = mean.unwrap();
                    assert!(phases.prefill.reference && !phases.decode.reference);
                } else {
                    assert_eq!(mean, Err(R::GroupedReplies));
                }
                assert_eq!(at(prefill, decode, T::Svd, Grouped, exl3), Err(R::KernelsNotBound));
            }
        }
        assert!(at(Some(I8), None, T::Mean, Rank, exl3).unwrap().reference());
        let mxfp4 = NativeSparkFormat::Mxfp4;
        assert_eq!(at(None, None, T::Mean, Grouped, mxfp4), Err(R::ExpertsUnsupported));
    }

    /// Same-format i8 in both phases with mean: +16 B on prefill only; the intake plane is the
    /// max over the two phases; i6 is 6416 B with or without the reference.
    #[test]
    fn same_format_i8_carries_the_trailer_on_prefill_only() {
        use cuteafd_core::spark_reply::SparkReplyTransform as T;
        let i8 = SparkReplyFormats { prefill: Some(SparkReplyFormat::I8), decode: Some(SparkReplyFormat::I8) };
        let phases = ErgoPartialPolicy::resolve(ReplyInputs {
            formats: i8, transform: Some(T::Mean), experts: NativeSparkFormat::Exl3, sidecar: SidecarState::Ready,
            spark_exl3: cuteafd_core::ErgoSparkExl3Mode::Rank }).unwrap();
        assert_eq!((phases.phase(true).record_bytes(8192), phases.phase(false).record_bytes(8192)), (8592, 8576));
        assert_eq!(PhaseWire { format: PartialFormat::I6, reference: true }.record_bytes(8192), 6416);
        assert_eq!(PhaseWire::plain(PartialFormat::I6).record_bytes(8192), 6416);
        assert_eq!(Some(PartialFormat::I6.row_bytes(8192)), cuteafd_core::i6_row::record_bytes(8192));
        let bound = phases.max_rank_bytes(2752, 1024, 8, 8192);
        assert_eq!(bound, 8 * 2752 * 8592);
        let decode_heavy = ErgoPhases { prefill: PhaseWire::plain(PartialFormat::Nvfp4), decode: PhaseWire::plain(PartialFormat::Bf16) };
        assert_eq!(decode_heavy.max_rank_bytes(2752, 1024, 8, 8192), 8 * 1024 * 16384);
        let row = phases.intake_row_bytes(2752, 1024, 8, 8192);
        assert!(row * 2752 >= bound && row % 16 == 0);
        for format in [PartialFormat::Fp8, PartialFormat::I8, PartialFormat::Nvfp4, PartialFormat::I6] {
            let core = format.reference_format().unwrap();
            assert_eq!(core.record_bytes(8192, true), Some(format.record_bytes(8192, true)));
            assert_eq!(core.record_bytes(8192, false), Some(format.record_bytes(8192, false)));
        }
    }

}
