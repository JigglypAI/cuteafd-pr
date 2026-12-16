//! What has been measured on hardware for Ergo. Every feasible cell runs; one without a result
//! warns and names it. A new result is a new value or row here.
use crate::families::ergo::{replies::{spark_backend, ErgoPhases, PhaseWire}, NativeSparkFormat};
use cuteafd_core::unqualified_work::{checkpoint_label, unmeasured, MeasuredCells, Measurement, UnqualifiedWorkWarning};
use cuteafd_core::{ErgoExpertInput, ErgoSparkExl3Mode};
use cuteafd_ffi::ergo::ExpertActivations;
use cuteafd_loader_placement::{family_options::ErgoKvFormats, plan::checkpoint::CoreView};

const CHECKPOINT: &str = "checkpoint";
const CORE: &str = "core";
const LAYOUT: &str = "layout";
const KV: &str = "kv";
const REPLIES: &str = "prefill-replies";
const DECODE_REPLIES: &str = "decode-replies";
/// MXFP4 experts only.
const ACTIVATIONS: &str = "expert-activations";
/// EXL3 experts only.
const INPUT: &str = "expert-input";
const BACKEND: &str = "spark-exl3";

const R1S6: &str = "1xRTX+6xSpark";
const R2S6: &str = "2xRTX+6xSpark";
const ALL_CORES: &[&str] = &["original", "k8-compact", "k6-compact", "fp8-compact"];

/// Fidelity, ten prompts where dSpark's tokens equal plain decoding's, and byte-identical
/// prefix-cache restores.
const CARD: &[Measurement] = &[Measurement::Fidelity, Measurement::LosslessSpeculation, Measurement::PrefixCache];
/// A card whose reply after the prompt-end restore had one row, so no decode step was compared.
const NO_PREFIX: &[Measurement] = &[Measurement::Fidelity, Measurement::LosslessSpeculation];

const MEASURED: &[MeasuredCells] = &[
    MeasuredCells(CARD, &[
        (CHECKPOINT, &["mxfp4"]), (LAYOUT, &[R1S6, R2S6]), (KV, &["i8"]), (REPLIES, &["i8"]), (DECODE_REPLIES, &["bf16"]),
        (ACTIVATIONS, &["a8"]),
    ]),
    MeasuredCells(CARD, &[
        (CHECKPOINT, &["mul1-k4"]), (CORE, &["k6-compact"]), (LAYOUT, &[R1S6]), (KV, &["i8"]),
        (REPLIES, &["i6+mean"]), (DECODE_REPLIES, &["bf16"]), (INPUT, &["fp8"]), (BACKEND, &["grouped"]),
    ]),
    MeasuredCells(NO_PREFIX, &[
        (CHECKPOINT, &["mul1-k4"]), (CORE, &["k6-compact"]), (LAYOUT, &[R2S6]), (KV, &["i8"]),
        (REPLIES, &["i6+mean"]), (DECODE_REPLIES, &["bf16"]), (INPUT, &["fp8"]), (BACKEND, &["grouped"]),
    ]),
    MeasuredCells(CARD, &[
        (CHECKPOINT, &["mxfp4"]), (LAYOUT, &[R1S6, R2S6]), (KV, &["fp8"]), (REPLIES, &["i8"]), (DECODE_REPLIES, &["bf16"]),
        (ACTIVATIONS, &["a8"]),
    ]),
    MeasuredCells(&[Measurement::Fidelity], &[
        (CHECKPOINT, &["mxfp4"]), (LAYOUT, &[R1S6]), (KV, &["fp8"]), (REPLIES, &["bf16"]), (DECODE_REPLIES, &["bf16"]),
        (ACTIVATIONS, &["a8"]),
    ]),
    MeasuredCells(CARD, &[
        (CHECKPOINT, &["mxfp4"]), (LAYOUT, &[R1S6]), (KV, &["fp8"]), (REPLIES, &["bf16"]), (DECODE_REPLIES, &["bf16"]),
        (ACTIVATIONS, &["a4"]),
    ]),
    MeasuredCells(CARD, &[
        (CHECKPOINT, &["mul1-k4"]), (CORE, &["k8-compact"]), (LAYOUT, &[R1S6]), (KV, &["fp8"]),
        (REPLIES, &["i8"]), (DECODE_REPLIES, &["bf16"]), (INPUT, &["fp8"]), (BACKEND, &["grouped"]),
    ]),
    MeasuredCells(&[Measurement::Fidelity, Measurement::PrefixCache], &[
        (CHECKPOINT, &["mul1-k4"]), (CORE, &["k8-compact"]), (LAYOUT, &[R1S6]), (KV, &["fp8"]),
        (REPLIES, &["bf16"]), (DECODE_REPLIES, &["bf16"]), (INPUT, &["fp8"]), (BACKEND, &["grouped"]),
    ]),
    MeasuredCells(CARD, &[
        (CHECKPOINT, &["mul1-k4"]), (CORE, &["k8-compact", "k6-compact", "fp8-compact"]), (LAYOUT, &[R2S6]), (KV, &["fp8"]),
        (REPLIES, &["i8"]), (DECODE_REPLIES, &["bf16"]), (INPUT, &["fp8"]), (BACKEND, &["grouped"]),
    ]),
    MeasuredCells(NO_PREFIX, &[
        (CHECKPOINT, &["mul1-k4"]), (CORE, &["original"]), (LAYOUT, &[R2S6]), (KV, &["fp8"]),
        (REPLIES, &["i8"]), (DECODE_REPLIES, &["bf16"]), (INPUT, &["fp8"]), (BACKEND, &["grouped"]),
    ]),
    MeasuredCells(&[Measurement::Fidelity], &[
        (CHECKPOINT, &["mul1-k4"]), (CORE, &["k8-compact", "k6-compact"]), (LAYOUT, &[R1S6]), (KV, &["fp8"]),
        (REPLIES, &["i6+mean"]), (DECODE_REPLIES, &["bf16"]), (INPUT, &["fp8"]), (BACKEND, &["grouped"]),
    ]),
    MeasuredCells(NO_PREFIX, &[
        (CHECKPOINT, &["mul1-k4"]), (CORE, &["k8-compact"]), (LAYOUT, &[R1S6]), (KV, &["fp8"]),
        (REPLIES, &["i8", "bf16"]), (DECODE_REPLIES, &["bf16"]), (INPUT, &["fp8"]), (BACKEND, &["rank"]),
    ]),
    MeasuredCells(CARD, &[
        (CHECKPOINT, &["mul1-k4"]), (CORE, &["k8-compact"]), (LAYOUT, &[R2S6]), (KV, &["fp8"]),
        (REPLIES, &["i8", "bf16"]), (DECODE_REPLIES, &["bf16"]), (INPUT, &["fp8"]), (BACKEND, &["rank"]),
    ]),
];

/// How the Sparks compute the routed experts.
#[derive(Debug, Clone, Copy)]
pub enum ExpertMath {
    Mxfp4(ExpertActivations),
    Exl3 { input: ErgoExpertInput, backend: ErgoSparkExl3Mode },
}

impl ExpertMath {
    /// What this process selected for `world` Spark ranks.
    pub fn selected(experts: NativeSparkFormat, world: usize) -> Self {
        match experts {
            NativeSparkFormat::Mxfp4 => Self::Mxfp4(cuteafd_ffi::ergo::expert_activations()),
            NativeSparkFormat::Exl3 => Self::Exl3 {
                input: cuteafd_core::ergo_expert_input(),
                backend: spark_backend(cuteafd_core::ergo_spark_exl3_mode(), experts, world),
            },
        }
    }
}

/// The settings an Ergo result depends on.
#[derive(Debug, Clone, Copy)]
pub struct ServingCell<'a> {
    /// The checkpoint's `config.json`.
    pub config: &'a serde_json::Value,
    pub core: CoreView,
    pub rtx: usize,
    pub sparks: usize,
    pub drafted: bool,
    pub kv: ErgoKvFormats,
    pub replies: ErgoPhases,
    pub experts: ExpertMath,
}

impl ServingCell<'_> {
    fn settings(&self) -> Vec<(&'static str, String)> {
        let checkpoint = checkpoint_label(&self.config["quantization_config"]);
        let (full, sliding) = (self.kv.full.label(), self.kv.sliding.label());
        let wire = |replies: PhaseWire| replies.to_string().replace(" with ", "+");
        let mut settings = vec![(CHECKPOINT, checkpoint), (CORE, self.core.name().into()),
            (LAYOUT, format!("{}xRTX+{}xSpark", self.rtx, self.sparks)),
            (KV, if full == sliding { full.into() } else { format!("{full}+swa-{sliding}") }),
            (REPLIES, wire(self.replies.prefill)), (DECODE_REPLIES, wire(self.replies.decode))];
        match self.experts {
            ExpertMath::Mxfp4(activations) => settings.push((ACTIVATIONS, activations.label().into())),
            ExpertMath::Exl3 { input, backend } => {
                settings.extend([(INPUT, input.label().into()), (BACKEND, backend.label().into())]);
            }
        }
        settings
    }

    /// One warning for each result this cell has none of.
    pub fn unmeasured(&self) -> Vec<UnqualifiedWorkWarning> {
        let wanted: &[Measurement] = if self.drafted { CARD } else { &[Measurement::Fidelity, Measurement::PrefixCache] };
        unmeasured("ergo", &self.settings(), wanted, MEASURED)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::ergo::replies::PartialFormat;
    use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout as _, SparkReplyFormat};
    use serde_json::json;

    const GROUPED: ExpertMath = ExpertMath::Exl3 { input: ErgoExpertInput::Fp8, backend: ErgoSparkExl3Mode::Grouped };
    const RANK: ExpertMath = ExpertMath::Exl3 { input: ErgoExpertInput::Fp8, backend: ErgoSparkExl3Mode::Rank };
    const ALL: [&str; 3] = ["fidelity", "lossless_speculation", "prefix_cache"];

    fn areas(cell: ServingCell<'_>) -> Vec<&'static str> {
        cell.unmeasured().iter().map(|w| w.area).collect()
    }

    /// `k6-compact` on 1 RTX at today's defaults.
    fn mul1(config: &serde_json::Value) -> ServingCell<'_> {
        ServingCell { config, core: CoreView::K6Compact, rtx: 1, sparks: 6, drafted: true, kv: ErgoKvFormats::DEFAULT,
            replies: ErgoPhases { prefill: PhaseWire { format: PartialFormat::I6, reference: true },
                decode: PhaseWire::plain(PartialFormat::Bf16) },
            experts: GROUPED }
    }

    /// MXFP4 on 1 RTX at today's defaults.
    fn vendor(config: &serde_json::Value) -> ServingCell<'_> {
        ServingCell { core: CoreView::Original, replies: ErgoPhases::plain(PartialFormat::I8, PartialFormat::Bf16),
            experts: ExpertMath::Mxfp4(ExpertActivations::A8), ..mul1(config) }
    }

    fn mul1_config() -> serde_json::Value {
        json!({"quantization_config": {"quant_method": "exl3", "codebook": "mul1", "bits": 4}})
    }

    fn vendor_config() -> serde_json::Value {
        json!({"quantization_config": {"quant_method": "mxfp4"}})
    }

    #[test]
    fn measured_settings_are_silent_and_others_name_what_is_missing() {
        let (config, mxfp4) = (mul1_config(), vendor_config());
        let (today, fp8) = (mul1(&config), cuteafd_core::GqaRowKvLayout::Fp8.into());
        let i8 = ErgoPhases::plain(PartialFormat::I8, PartialFormat::Bf16);
        let card = ServingCell { rtx: 2, kv: fp8, replies: i8, ..today };
        assert!(areas(today).is_empty() && areas(card).is_empty());
        assert_eq!(areas(ServingCell { rtx: 2, ..today }), ["prefix_cache"]);
        assert_eq!(areas(ServingCell { core: CoreView::Original, ..card }), ["prefix_cache"]);
        assert_eq!(areas(ServingCell { core: CoreView::K8Compact, ..today }), ALL);
        assert_eq!(areas(ServingCell { core: CoreView::K8Compact, drafted: false, ..today }), ["fidelity", "prefix_cache"]);
        for rtx in [1, 2] {
            for kv in [fp8, ErgoKvFormats::DEFAULT] {
                assert!(areas(ServingCell { rtx, kv, ..vendor(&mxfp4) }).is_empty());
            }
        }
        // Without a method, bits or codebook it is no measured checkpoint.
        for quant in [json!({}), json!({"quant_method": "exl3", "codebook": "mul1"}), json!({"quant_method": "exl3", "bits": 4})] {
            assert_eq!(areas(ServingCell { config: &json!({"quantization_config": quant}), ..card }), ALL);
        }
    }

    #[test]
    fn every_expert_setting_that_is_not_the_default_warns() {
        let (config, mxfp4) = (mul1_config(), vendor_config());
        for cell in [mul1(&config), vendor(&mxfp4)] {
            for format in [PartialFormat::I8, PartialFormat::I6, PartialFormat::Fp8, PartialFormat::Nvfp4] {
                let replies = ErgoPhases { decode: PhaseWire::plain(format), ..cell.replies };
                assert_eq!(areas(ServingCell { replies, ..cell }), ALL, "{format:?}");
            }
        }
        let a4 = ServingCell { experts: ExpertMath::Mxfp4(ExpertActivations::A4), ..vendor(&mxfp4) };
        assert_eq!(areas(a4), ALL);
        let bf16 = ExpertMath::Exl3 { input: ErgoExpertInput::Bf16, backend: ErgoSparkExl3Mode::Grouped };
        for experts in [RANK, bf16] {
            let warnings = ServingCell { experts, ..mul1(&config) }.unmeasured();
            assert_eq!(warnings.len(), 3, "{experts:?}");
        }
    }

    /// Results from before W4A8 and the grouped backend were the defaults stay with what ran then.
    #[test]
    fn older_results_keep_the_settings_they_ran_with() {
        let (config, mxfp4) = (mul1_config(), vendor_config());
        let (kv, replies) = (cuteafd_core::GqaRowKvLayout::Fp8.into(), ErgoPhases::plain(PartialFormat::Bf16, PartialFormat::Bf16));
        let a8 = ServingCell { kv, replies, ..vendor(&mxfp4) };
        assert_eq!(areas(a8), ["lossless_speculation", "prefix_cache"]);
        assert!(areas(ServingCell { experts: ExpertMath::Mxfp4(ExpertActivations::A4), ..a8 }).is_empty());
        let k8 = ServingCell { core: CoreView::K8Compact, kv, replies, ..mul1(&config) };
        assert_eq!(areas(k8), ["lossless_speculation"]);
        assert_eq!(areas(ServingCell { experts: RANK, ..k8 }), ["prefix_cache"]);
        assert!(areas(ServingCell { experts: RANK, rtx: 2, ..k8 }).is_empty());
    }

    /// A misspelled key or value would silently never match.
    #[test]
    fn every_row_uses_settings_a_cell_can_have() {
        for (key, value) in MEASURED.iter().flat_map(|row| row.1).flat_map(|(key, values)| values.iter().map(move |v| (*key, *v))) {
            let known = match key {
                CHECKPOINT => ["mxfp4", "mul1-k4"].contains(&value),
                CORE => ALL_CORES.contains(&value),
                LAYOUT => [R1S6, R2S6].contains(&value),
                KV => GqaRowServingLayout::ALL.iter().any(|kv| kv.label() == value),
                REPLIES | DECODE_REPLIES => value.trim_end_matches("+mean").parse::<SparkReplyFormat>().is_ok(),
                ACTIVATIONS => value.parse::<ExpertActivations>().is_ok(),
                INPUT => value.parse::<ErgoExpertInput>().is_ok(),
                BACKEND => value.parse::<ErgoSparkExl3Mode>().is_ok(),
                _ => false,
            };
            assert!(known, "{key}={value}");
        }
    }
}
