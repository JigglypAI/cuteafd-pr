//! What has been measured on hardware for Ergo. Every feasible cell runs; one without a result
//! warns and names it. A new result is a new value or row here.
use crate::families::ergo::replies::PhaseWire;
use cuteafd_core::unqualified_work::{checkpoint_label, unmeasured, MeasuredCells, Measurement, UnqualifiedWorkWarning};
use cuteafd_loader_placement::{family_options::ErgoKvFormats, plan::checkpoint::CoreView};

const CHECKPOINT: &str = "checkpoint";
const CORE: &str = "core";
const LAYOUT: &str = "layout";
const KV: &str = "kv";
const REPLIES: &str = "prefill-replies";

const R1S6: &str = "1xRTX+6xSpark";
const R2S6: &str = "2xRTX+6xSpark";
const ALL_CORES: &[&str] = &["original", "k8-compact", "k6-compact", "fp8-compact"];

/// Fidelity, ten prompts where dSpark's tokens equal plain decoding's, and byte-identical
/// prefix-cache restores.
const CARD: &[Measurement] = &[Measurement::Fidelity, Measurement::LosslessSpeculation, Measurement::PrefixCache];
/// A card whose reply after the prompt-end restore had one row, so no decode step was compared.
const NO_PREFIX: &[Measurement] = &[Measurement::Fidelity, Measurement::LosslessSpeculation];

const MEASURED: &[MeasuredCells] = &[
    MeasuredCells(CARD, &[(CHECKPOINT, &["mxfp4"]), (LAYOUT, &[R1S6, R2S6]), (KV, &["i8"]), (REPLIES, &["i8"])]),
    MeasuredCells(CARD, &[
        (CHECKPOINT, &["mul1-k4"]), (CORE, &["k6-compact"]), (LAYOUT, &[R1S6]), (KV, &["i8"]), (REPLIES, &["i6+mean"]),
    ]),
    MeasuredCells(NO_PREFIX, &[
        (CHECKPOINT, &["mul1-k4"]), (CORE, &["k6-compact"]), (LAYOUT, &[R2S6]), (KV, &["i8"]), (REPLIES, &["i6+mean"]),
    ]),
    MeasuredCells(CARD, &[(CHECKPOINT, &["mxfp4"]), (LAYOUT, &[R1S6]), (KV, &["fp8"]), (REPLIES, &["i8", "bf16"])]),
    MeasuredCells(CARD, &[(CHECKPOINT, &["mxfp4"]), (LAYOUT, &[R2S6]), (KV, &["fp8"]), (REPLIES, &["i8"])]),
    MeasuredCells(CARD, &[
        (CHECKPOINT, &["mul1-k4"]), (CORE, &["k8-compact"]), (LAYOUT, &[R1S6]), (KV, &["fp8"]), (REPLIES, &["i8", "bf16"]),
    ]),
    MeasuredCells(CARD, &[
        (CHECKPOINT, &["mul1-k4"]), (CORE, &["k8-compact", "k6-compact", "fp8-compact"]), (LAYOUT, &[R2S6]),
        (KV, &["fp8"]), (REPLIES, &["i8"]),
    ]),
    MeasuredCells(NO_PREFIX, &[
        (CHECKPOINT, &["mul1-k4"]), (CORE, &["original"]), (LAYOUT, &[R2S6]), (KV, &["fp8"]), (REPLIES, &["i8"]),
    ]),
    MeasuredCells(&[Measurement::Fidelity], &[
        (CHECKPOINT, &["mul1-k4"]), (CORE, &["k8-compact", "k6-compact"]), (LAYOUT, &[R1S6]), (KV, &["fp8"]),
        (REPLIES, &["i6+mean"]),
    ]),
];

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
    pub prefill_replies: PhaseWire,
}

impl ServingCell<'_> {
    fn settings(&self) -> Vec<(&'static str, String)> {
        let checkpoint = checkpoint_label(&self.config["quantization_config"]);
        let (full, sliding) = (self.kv.full.label(), self.kv.sliding.label());
        vec![(CHECKPOINT, checkpoint), (CORE, self.core.name().into()),
            (LAYOUT, format!("{}xRTX+{}xSpark", self.rtx, self.sparks)),
            (KV, if full == sliding { full.into() } else { format!("{full}+swa-{sliding}") }),
            (REPLIES, self.prefill_replies.to_string().replace(" with ", "+"))]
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

    #[test]
    fn measured_settings_are_silent_and_others_name_what_is_missing() {
        let config = json!({"quantization_config": {"quant_method": "exl3", "codebook": "mul1", "bits": 4}});
        let card = ServingCell { config: &config, core: CoreView::K6Compact, rtx: 2, sparks: 6, drafted: true,
            kv: cuteafd_core::GqaRowKvLayout::Fp8.into(), prefill_replies: PhaseWire::plain(PartialFormat::I8) };
        assert!(card.unmeasured().is_empty(), "{:?}", card.unmeasured());
        let areas = |cell: ServingCell<'_>| cell.unmeasured().iter().map(|w| w.area).collect::<Vec<_>>();
        let today = ServingCell { rtx: 1, kv: ErgoKvFormats::DEFAULT,
            prefill_replies: PhaseWire { format: PartialFormat::I6, reference: true }, ..card };
        assert!(areas(today).is_empty());
        assert_eq!(areas(ServingCell { rtx: 2, ..today }), ["prefix_cache"]);
        assert_eq!(areas(ServingCell { core: CoreView::Original, ..card }), ["prefix_cache"]);
        assert_eq!(areas(ServingCell { core: CoreView::K8Compact, ..today }).len(), 3);
        assert_eq!(areas(ServingCell { core: CoreView::K8Compact, drafted: false, ..today }), ["fidelity", "prefix_cache"]);
        let vendor = json!({"quantization_config": {"quant_method": "mxfp4"}});
        for kv in [card.kv, today.kv] {
            assert!(areas(ServingCell { config: &vendor, core: CoreView::Original, kv, ..card }).is_empty());
        }
        // Without a method, bits or codebook it is no measured checkpoint.
        for quant in [json!({}), json!({"quant_method": "exl3", "codebook": "mul1"}), json!({"quant_method": "exl3", "bits": 4})] {
            assert_eq!(areas(ServingCell { config: &json!({"quantization_config": quant}), ..card }).len(), 3);
        }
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
                REPLIES => value.trim_end_matches("+mean").parse::<SparkReplyFormat>().is_ok(),
                _ => false,
            };
            assert!(known, "{key}={value}");
        }
    }
}
