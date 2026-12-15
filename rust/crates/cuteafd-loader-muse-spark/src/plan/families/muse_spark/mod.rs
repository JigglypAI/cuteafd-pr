//! Muse Spark (`MuseSparkForConditionalGeneration`, text `muse_spark_text`):
//! GQA with 3 sliding (RoPE, window 2048) : 1 full (NoPE) layers, an output
//! gate and residual gates; every layer is a 256-expert top-8 MoE whose experts
//! run at the 4096-wide `pre_expert_proj` stream and normalize each expert's
//! output before its routing weight. The planner reads only the checkpoint's
//! own config, quantization metadata and tensor headers.
//!
//! Routed experts are served from an EXL3 publication (K4 experts split per
//! expert, K6 MCG core), intermediate-sliced across Spark ranks like every
//! EXL3 family. The per-expert output norm needs each expert's complete
//! output, so ranks reply per-expert partials (BF16 or NVFP4 by the
//! per-request row cutoff) and the coordinator sums, norms and weights them.
use std::collections::BTreeMap;

use anyhow::{ensure, Result};
use cuteafd_core::{DType, FfnActivation};

use crate::{families::muse_spark::core::CoreInventory, families::muse_spark::MuseAttention, families::muse_spark::MuseSparkConfig};
use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::format, plan::format::QuantOperand, plan::names::indexed};
use cuteafd_loader_plan::{plan::family::*, plan::spec::*};

mod placement;
#[cfg(test)]
mod tests;

pub struct MuseSpark;
pub static MUSE_SPARK: MuseSpark = MuseSpark;

const TEXT: &str = "model.language_model.";
const HEAD: &str = "lm_head.";

/// The EXL3 expert package: H4096/I4096 experts (256, top-8), K4 with
/// the adjacent empty K5 tier, intermediate-sliced across TP ranks.
pub const PACKAGE: &str = "muse:exl3-k45";

#[derive(Clone)]
struct Tensor {
    shape: Vec<usize>,
    dtype: DType,
}

pub(super) struct Model {
    cfg: MuseSparkConfig,
    spec: ModelSpec,
    /// Non-core, non-expert text tensors and their release contract.
    tensors: BTreeMap<String, Tensor>,
    /// Header byte counts by component.
    bytes: BTreeMap<Component, u64>,
    /// Every expected text tensor has a readable header.
    complete: bool,
    /// Routed formats observed (`exl3-k4`, `bf16-fused`, ...).
    expert_formats: Vec<String>,
    expert_codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook,
    core: CoreInventory,
}

fn text(name: &str) -> Option<&str> { name.strip_prefix(TEXT) }

pub fn is_routed_expert_tensor(name: &str) -> bool {
    let Some(rest) = text(name) else { return false };
    let Some((_, rest)) = indexed(rest, "layers.") else { return false };
    if rest == "mlp.experts.post_expert_norm.weight" {
        return false;
    }
    rest.strip_prefix("mlp.experts.")
        .and_then(|tail| tail.split_once('.'))
        .is_some_and(|(expert, proj)| !proj.is_empty() && expert.parse::<usize>().is_ok())
}

pub fn classify_routed_codebook(checkpoint: &Checkpoint) -> Result<Option<cuteafd_loader_io::formats::exl3_storage::Exl3Codebook>> {
    cuteafd_loader_io::formats::exl3_storage::refuse_routed_fitq("Muse Spark", cuteafd_loader_placement::formats::exl3_classify::classify_routed_exl3_codebook(
        checkpoint, "Muse Spark", is_routed_expert_tensor,
    )?)
}

impl Model {
    fn open(checkpoint: &Checkpoint) -> Result<Self> {
        let cfg = MuseSparkConfig::from_hf(&checkpoint.config)?;
        cfg.release_geometry()?;
        let (h, v, e) = (cfg.hidden, cfg.vocab_size, cfg.expert_hidden);
        let (q, kv) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
        let mut tensors = BTreeMap::new();
        let mut add = |name: String, shape: Vec<usize>, dtype| { tensors.insert(name, Tensor { shape, dtype }); };
        add(format!("{TEXT}embed_tokens.weight"), vec![v, h], DType::Bf16);
        add(format!("{TEXT}norm.weight"), vec![h], DType::Bf16);
        add(format!("{HEAD}weight"), vec![v, h], DType::Bf16);
        for layer in 0..cfg.layers {
            let b = format!("{TEXT}layers.{layer}");
            for norm in ["input_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
                add(format!("{b}.{norm}.weight"), vec![h], DType::Bf16);
            }
            for gate in ["post_attention_residual_gate", "post_feedforward_residual_gate"] {
                add(format!("{b}.{gate}.gate"), vec![h], DType::Bf16);
            }
            for (proj, n, k) in [("q_proj", q, h), ("k_proj", kv, h), ("v_proj", kv, h), ("o_proj", h, q), ("gate_proj", q, h)] {
                add(format!("{b}.self_attn.{proj}.weight"), vec![n, k], DType::Bf16);
            }
            add(format!("{b}.mlp.pre_expert_proj.weight"), vec![e, h], DType::Bf16);
            add(format!("{b}.mlp.post_expert_proj.weight"), vec![h, e], DType::Bf16);
            add(format!("{b}.mlp.pre_expert_norm.weight"), vec![e], DType::Bf16);
            add(format!("{b}.mlp.experts.post_expert_norm.weight"), vec![e], DType::Bf16);
            // The official module keeps the router and its bias in FP32.
            add(format!("{b}.mlp.gate.weight"), vec![cfg.experts, h], DType::F32);
            add(format!("{b}.mlp.gate.e_score_correction_bias"), vec![cfg.experts], DType::F32);
        }
        let spec = spec(&cfg, checkpoint);
        let core = CoreInventory::from_checkpoint(&cfg, checkpoint)?;
        let mut headers = BTreeMap::new();
        for tensor in &checkpoint.tensors { headers.insert(tensor.meta.name.as_str(), &tensor.meta); }
        let mut complete = checkpoint.missing_shards.is_empty();
        for (name, expected) in &tensors {
            if core.get_weight(name).is_some()
                || core.native.contains_key(name.strip_suffix(".weight").unwrap_or(name)) { continue; }
            let Some(meta) = headers.get(name.as_str()) else {
                ensure!(checkpoint.contains_tensor(name), "Muse Spark checkpoint lacks {name}");
                complete = false;
                continue;
            };
            ensure!(meta.shape == expected.shape, "{name}: header shape {:?}, the release contract is {:?}", meta.shape, expected.shape);
            ensure!(meta.dtype == expected.dtype, "{name}: header dtype {:?}, the release contract is {:?}", meta.dtype, expected.dtype);
        }
        let mut bytes = BTreeMap::new();
        let mut formats = std::collections::BTreeSet::new();
        for tensor in &checkpoint.tensors {
            if let Some(role) = MUSE_SPARK.classify(&spec, &tensor.meta.name) {
                *bytes.entry(role.component).or_default() += tensor.meta.byte_length;
            }
            let name = tensor.meta.name.as_str();
            if let Some(stem) = name.strip_suffix(".trellis").filter(|_| is_routed_expert_tensor(name)) {
                let bits = tensor.meta.shape.get(2).map_or(0, |packed| packed / 16);
                ensure!(stem.ends_with("_proj"), "{name}: unexpected routed trellis tensor");
                formats.insert(format!("exl3-k{bits}"));
            } else if name.ends_with(".mlp.experts.gate_up_proj") || name.ends_with(".mlp.experts.down_proj") {
                formats.insert("bf16-fused".to_string());
            }
        }
        let expert_codebook = classify_routed_codebook(checkpoint)?
            .unwrap_or(cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg);
        Ok(Self {
            cfg, spec, tensors, bytes, complete,
            expert_formats: formats.into_iter().collect(),
            expert_codebook,
            core,
        })
    }

    pub(super) fn cfg(&self) -> &MuseSparkConfig { &self.cfg }
}

fn spec(cfg: &MuseSparkConfig, checkpoint: &Checkpoint) -> ModelSpec {
    let layers = (0..cfg.layers).map(|layer| match cfg.attention[layer] {
        MuseAttention::Full => LayerSpec {
            attention: AttentionKind::Gqa { heads: cfg.heads, kv_heads: cfg.kv_heads, head_dim: cfg.head_dim },
            ffn: FfnKind::Moe, rope: None },
        MuseAttention::Sliding => LayerSpec {
            attention: AttentionKind::SlidingGqa { heads: cfg.heads, kv_heads: cfg.kv_heads, head_dim: cfg.head_dim,
                window: cfg.window, sinks: false },
            ffn: FfnKind::Moe, rope: Some(RopeSpec { dims: cfg.head_dim, theta: cfg.rope_theta }) },
    }).collect();
    ModelSpec {
        family: "muse_spark",
        architecture: checkpoint.architectures().first().cloned().unwrap_or_default(),
        hidden: cfg.hidden,
        vocab: cfg.vocab_size,
        layers,
        moe: Some(MoeSpec {
            experts: cfg.experts,
            top_k: cfg.topk,
            intermediate: cfg.moe_intermediate,
            shared_experts: 0,
            shared_intermediate: 0,
            scoring: "sigmoid of FP32 logits x output_multiplier; bias selects only; renormalize (eps 1e-15)".into(),
            routed_scaling: Some(cfg.routed_scale),
            groups: None,
        }),
        speculator: None,
        tables: Vec::new(),
        vision: checkpoint.config.get("vision_config").is_some(),
        notes: vec![
            format!("{} layers: {} sliding GQA (window {}, RoPE {}) + {} full GQA (NoPE); {} Q / {} KV heads x {}; \
                q/k/o weightless per-head RMSNorm, q x {:.4}; sigmoid output gate", cfg.layers, cfg.sliding_layers(),
                cfg.window, cfg.rope_theta, cfg.full_layers(), cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.qk_scale),
            format!("MoE every layer: pre_expert_proj {}->{} + centered RMSNorm, {} experts top-{} (I {}), \
                per-expert input-scaled RMSNorm before the routing weight, post_expert_proj back; no shared expert",
                cfg.hidden, cfg.expert_hidden, cfg.experts, cfg.topk, cfg.moe_intermediate),
            format!("residual gates (temperature {}); head {} * tanh(logits * {:.4} / {})", cfg.residual_gate_temperature,
                cfg.softcap, cfg.output_multiplier, cfg.softcap),
            "Spark experts: intermediate slices (TP); per-expert partials (BF16 at decode/verify, NVFP4 for prefill \
                segments) normed and combined on the coordinator".into(),
            "no native MTP; external DFlash2 drafters (nvidia, RadixArk)".into(),
        ],
    }
}

impl Family for MuseSpark {
    fn launch_description(&self, config: &serde_json::Value) -> anyhow::Result<cuteafd_loader_plan::plan::spec::LaunchDescription> {
        let model_type = config.get("model_type").and_then(serde_json::Value::as_str).unwrap_or("?");
        if model_type != "muse_spark" { anyhow::bail!("not muse_spark"); }
        let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(config)?;
        Ok(cuteafd_loader_plan::plan::spec::LaunchDescription {
            family: "muse_spark", model_type: model_type.to_owned(), first_expert_layer: 0, last_expert_layer: Some(cfg.layers - 1),
        })
    }

    fn eager_native_core_headers(&self) -> bool { true }
    fn decode_lanes(&self) -> cuteafd_loader_plan::plan::decode_lanes::LaneSupport {
        cuteafd_loader_plan::plan::decode_lanes::LaneSupport::One {
            reason: "new family on the shared lane structure; a second lane waits for a measured two-lane A/B (#744)" }
    }
    fn decode_rows(&self) -> cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport {
        cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport::fixed(
            crate::families::muse_spark::lane::MAX_DECODE_ROWS as u32,
            7,
            "Muse Spark decode runtime caps verify rows at 128 (missing wider decode admission)",
        )
    }
    fn spark_decode(&self) -> Option<cuteafd_loader_plan::plan::spark_executions::SparkDecode> {
        // Decode/verify steps send at most 64 rows, as Kimi and Step-5.
        Some(cuteafd_loader_plan::plan::spark_executions::SparkDecode { rows: 64 })
    }
    fn id(&self) -> &'static str { "muse_spark" }
    fn media_cache_headroom(&self) -> bool { true }
    fn runtime(&self) -> RuntimeStatus { RuntimeStatus::Serving }
    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        MuseSparkConfig::is_muse_spark(&checkpoint.config)
    }
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        Ok(Box::new(Model::open(checkpoint).map_err(ConfigError::from_anyhow)?))
    }
    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        if name.starts_with("model.vision_tower.") || name.starts_with("model.vision_adapter.")
            || name.starts_with("model.vision_projection.") {
            return Some(TensorRole::new(Component::Vision));
        }
        if name.starts_with("model.audio_tower.") { return Some(TensorRole::new(Component::Audio)); }
        if name.starts_with(HEAD) { return Some(TensorRole::new(Component::LmHead)); }
        let rest = text(name)?;
        if rest.starts_with("embed_tokens.") { return Some(TensorRole::new(Component::Embedding)); }
        if rest.starts_with("norm.") { return Some(TensorRole::new(Component::Norm)); }
        let (layer, rest) = indexed(rest, "layers.")?;
        if layer >= spec.layers.len() { return None; }
        // The combine runs on the coordinator after summing Spark partials;
        // this retained-native norm is not routed expert payload.
        if rest == "mlp.experts.post_expert_norm.weight" {
            return Some(TensorRole::layer(Component::Norm, layer));
        }
        if let Some(tail) = rest.strip_prefix("mlp.experts.") {
            // Split EXL3 experts carry their id; fused BF16 stacks belong
            // to every expert of the layer.
            return Some(match tail.split_once('.').and_then(|(e, _)| e.parse().ok()) {
                Some(expert) => TensorRole::expert(Component::RoutedExpert, layer, expert),
                None => TensorRole::layer(Component::RoutedExpert, layer),
            });
        }
        let component = if rest.starts_with("mlp.gate.") { Component::Router }
            else if rest.starts_with("mlp.") { Component::LatentProjection }
            else if rest.starts_with("self_attn.") { Component::Attention }
            else if rest.ends_with("_residual_gate.gate") { Component::ResidualMix }
            else if rest.ends_with("layernorm.weight") { Component::Norm }
            else { return None; };
        Some(TensorRole::layer(component, layer))
    }
    fn component_hint(&self, _component: Component) -> Option<Hint> { None }
    fn component_hint_for(&self, _spec: &ModelSpec, component: Component, formats: &[String]) -> Option<Hint> {
        // An EXL3 publication's routed component also carries the BF16 post-expert norm.
        if component == Component::RoutedExpert && !formats.iter().any(|f| f.starts_with("exl3")) {
            return Some(Hint {
                what: "Muse Spark routed experts need the EXL3 publication (K4 experts split per expert + K6 core)".into(),
                how: "The BF16 release fuses each layer's 256 experts into one tensor with no expert package; \
                    quantize with GPTQModel's EXL3 K4 + Core-K6 recipe and serve that snapshot".into(),
            });
        }
        self.component_hint(component)
    }
    fn optional(&self, component: Component) -> bool {
        matches!(component, Component::Vision | Component::Audio)
    }
    fn expert_catalog(&self) -> bool { true }
    fn host_spark_transport(
        &self,
        _report: &cuteafd_loader_plan::plan::PlanReport,
        options: &cuteafd_loader_plan::plan::layout::LayoutOptions,
        checkpoint: &Checkpoint,
        ranks: usize,
    ) -> Option<anyhow::Result<[u64; 3]>> {
        use anyhow::Context;
        Some((|| {
            let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(&checkpoint.config)?;
            let unit_rows = options.prefill_unit_rows.context("Muse host transport without a unit")?;
            let prefill = cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan {
                unit_rows,
                waves: options.prefill_waves,
                span_rows: unit_rows * options.prefill_waves,
            };
            let cutoff = crate::families::muse_spark::replies::Cutoff::with_formats(
                options.muse_partial_bf16_max_rows,
                cuteafd_loader_placement::family_options::MUSE_DEFAULT_BF16_MAX_ROWS,
                options.spark_reply_formats,
            )?;
            let sequences = usize::try_from(options.resolved_state_slots("muse_spark"))?;
            let host = crate::placement::families::muse_spark::host_transport(&cfg, prefill, cutoff, sequences, ranks)?;
            Ok([host.rings, host.egress, host.intake])
        })())
    }


    fn matches_expert_catalog_config(&self, config: &serde_json::Value) -> bool {
        crate::families::muse_spark::MuseSparkConfig::is_muse_spark(config)
    }
    fn read_expert_catalog(
        &self,
        snapshot: &std::path::Path,
        config: &serde_json::Value,
        checkpoint: Option<&Checkpoint>,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog>> {
        Some((|| {
            let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(config)?;
            anyhow::ensure!(config["quantization_config"]["quant_method"] == "exl3",
                "Muse Spark routed experts serve from an EXL3 publication (K4 experts + K6 core);                  the BF16 release's fused [256, ...] expert tensors have no expert package");
            let shape = cuteafd_loader_io::RoutedExpertShape {
                layers: cfg.layers, first_layer: 0, experts: cfg.experts,
                topk: cfg.topk, hidden: cfg.expert_hidden, intermediate: cfg.moe_intermediate,
                draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::SiluUnclamped,
            };
            cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3_catalog_or_read(snapshot, shape, &[4, 5], checkpoint)
        })())
    }
}

impl FamilyModel for Model {
    fn contract_admission(&self) -> bool { true }
    fn spec(&self) -> &ModelSpec { &self.spec }
    fn native_serving_admission(&self) -> bool { true }
    fn cache_geometry(&self, options: cuteafd_loader_placement::serving_capacity::CacheOptions)
        -> Result<Option<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry>, cuteafd_loader_placement::serving_capacity::CacheGeometryError> {
        crate::families::muse_spark::cache::MuseCacheLayout::with_formats(&self.cfg, options.coordinator_ranks, options.muse_kv.full, options.muse_kv.sliding)
            .map(|layout| Some(layout.geometry))
    }
    fn activation(&self, layer: usize, _shared: bool) -> Option<FfnActivation> {
        (layer < self.cfg.layers).then_some(FfnActivation::SiluBf16Product { limit: None })
    }
    fn accepts(&self, role: &TensorRole, stem: &str, operand: &mut QuantOperand) -> Result<(), String> {
        if matches!(role.component, Component::Vision | Component::Audio) {
            let shapes = if role.component == Component::Vision {
                cuteafd_loader_io::media::muse_vision::tensor_shapes()
            } else { cuteafd_loader_io::media::pcm_audio::tensor_shapes().into_iter()
                .map(|(name, shape)| (format!("model.audio_tower.{name}"), shape)).collect() };
            let shape = shapes.iter().find(|(name, _)| name.strip_suffix(".weight").unwrap_or(name) == stem)
                .map(|(_, shape)| shape).ok_or_else(|| format!("{stem}: outside bundled Muse tower contract"))?;
            return cuteafd_loader_plan::plan::families::require(operand.is_plain(&[format::Encoding::Bf16]) && operand.logical == *shape
                && operand.input_scale.is_none() && operand.companions.iter().all(|name| name == "bias"), ||
                format!("{stem}: bundled Muse tower needs plain BF16 {shape:?}, found {}", cuteafd_loader_plan::plan::families::describe(operand)));
        }
        if let Some(projection) = self.core.projections.get(stem) {
            cuteafd_loader_plan::plan::families::require(matches!(projection.bits, 6 | 8)
                && operand.exl3_bits() == Some(projection.bits)
                && operand.logical == [projection.stored_outputs, projection.shape[1]],
                || format!("{stem}: expected header-native K{} {:?} (stored N {}; supported widths K6/K8)",
                    projection.bits, projection.shape, projection.stored_outputs))?;
            // Report the logical extent; the head's stored N128 padding stays the loader's.
            operand.logical = projection.shape.to_vec();
            return Ok(());
        }
        if let Some(projection) = self.core.native.get(stem) {
            let expected = if stem == crate::families::muse_spark::core::HEAD {
                vec![self.cfg.vocab_size, self.cfg.hidden]
            } else { projection.shape.to_vec() };
            return cuteafd_loader_plan::plan::families::require(operand.logical == expected
                && (operand.is_plain(&[format::Encoding::Bf16])
                    || operand.is_fp8_block(128, &[format::ScaleEncoding::F32]))
                && operand.input_scale.is_none() && operand.global_scale.is_none()
                && operand.companions.is_empty(), ||
                format!("{stem}: expected selected native BF16 or E4M3/F32 block128 {:?}, found {}",
                    projection.shape, cuteafd_loader_plan::plan::families::describe(operand)));
        }
        if role.component == Component::RoutedExpert && role.expert.is_some() {
            let expected = match cuteafd_loader_plan::plan::families::leaf(stem) {
                "gate_proj" | "up_proj" => [self.cfg.moe_intermediate, self.cfg.expert_hidden],
                "down_proj" => [self.cfg.expert_hidden, self.cfg.moe_intermediate],
                _ => return Err(format!("{stem}: unknown Muse Spark routed projection")),
            };
            if let Some((_, codebook)) = operand.exl3_routed() {
                if codebook != self.expert_codebook {
                    return Err(format!("{stem}: Muse Spark routed EXL3 codebook {} differs from {}",
                        codebook.marker(), self.expert_codebook.marker()));
                }
            }
            return cuteafd_loader_plan::plan::families::require(operand.exl3_routed().is_some_and(|(bits, _)| (4..=5).contains(&bits))
                && operand.logical == expected, ||
                format!("{stem}: Muse Spark experts run EXL3 K4/K5 {expected:?}, found {}", cuteafd_loader_plan::plan::families::describe(operand)));
        }
        if stem.ends_with(".mlp.experts.gate_up_proj") || stem.ends_with(".mlp.experts.down_proj") {
            return Err(format!("{stem}: fused BF16 expert stacks have no expert package; serve the EXL3 publication"));
        }
        let expected = self.tensors.get(stem).or_else(|| self.tensors.get(&format!("{stem}.weight")))
            .ok_or_else(|| format!("{stem}: outside the Muse Spark text tensor contract ({})", cuteafd_loader_plan::plan::families::describe(operand)))?;
        let encoding = match expected.dtype {
            DType::Bf16 => format::Encoding::Bf16,
            DType::F32 => format::Encoding::F32,
            _ => return Err(format!("{stem}: unsupported Muse Spark text dtype {:?}", expected.dtype)),
        };
        cuteafd_loader_plan::plan::families::require(operand.logical == expected.shape && operand.is_plain(&[encoding])
            && operand.input_scale.is_none() && operand.companions.is_empty(), ||
            format!("{stem}: expected plain {:?} {:?}, found {}", expected.dtype, expected.shape, cuteafd_loader_plan::plan::families::describe(operand)))
    }
    fn experts(&self, operand: &QuantOperand) -> Option<ExpertContract> {
        // The per-expert output norm (BF16 [moe_hidden]) ships with the package.
        let norm = operand.is_plain(&[format::Encoding::Bf16]) && operand.logical == [self.cfg.expert_hidden];
        let codebook = match operand.exl3_routed() {
            Some((4..=5, codebook)) if codebook == self.expert_codebook => codebook,
            _ if norm => self.expert_codebook,
            _ => return None,
        };
        let package = format!("{PACKAGE}{}", codebook.package_suffix());
        Some(ExpertContract {
            spark_worlds: cuteafd_loader_placement::plan::experts_core::spark_worlds(&package, self.cfg.moe_intermediate),
            package,
            block: 128,
            local: Ok("Muse EXL3 RTX expert onboarding package".into()),
        })
    }
    fn placement(&self, input: &cuteafd_loader_plan::plan::PlanInput, report: &mut cuteafd_loader_plan::plan::PlanReport,
        options: &mut cuteafd_loader_plan::plan::layout::LayoutOptions, requested: cuteafd_loader_plan::plan::ExpertPlacement)
        -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(Ok(placement::layout(self, input, report, options, requested)))
    }
}
