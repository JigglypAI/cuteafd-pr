//! Native dense facts and geometry validation, independent of family crates.
use super::dense::{DensePlan, DenseRecord, DenseRole, DenseSelection};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::exlr8::KernelFamily;
use serde_json::Value;
use std::collections::BTreeMap;


pub fn family_geometry(config: &Value) -> Result<(usize, usize, KernelFamily)> {
    let text = config.get("text_config").unwrap_or(config);
    let usize_field = |key: &str| -> Result<usize> {
        usize::try_from(
            text.get(key)
                .and_then(Value::as_u64)
                .with_context(|| format!("EXLR8 config missing {key}"))?,
        )
        .context("EXLR8 geometry overflow")
    };
    match text["model_type"].as_str() {
        Some("glm_moe_dsa") => {
            let hidden = usize_field("hidden_size")?;
            let layers = usize_field("num_hidden_layers")?;
            let first_moe_layer = text
                .get("mlp_layer_types")
                .and_then(Value::as_array)
                .and_then(|types| types.iter().position(|t| t.as_str() == Some("sparse")))
                .unwrap_or_else(|| text["first_k_dense_replace"].as_u64().unwrap_or(0) as usize);
            ensure!(
                hidden == 6144 && layers == 78 && first_moe_layer == 3,
                "EXLR8 native full-forward requires GLM-5.3 78 layers/hidden6144/first routed3"
            );
            Ok((layers, first_moe_layer, KernelFamily::Glm))
        }
        Some("glm5_next_text") => {
            let hidden = usize_field("hidden_size")?;
            let layers = usize_field("num_hidden_layers")?;
            let moe_intermediate = usize_field("moe_intermediate_size")?;
            let experts = usize_field("n_routed_experts")?;
            let topk = usize_field("num_experts_per_tok")?;
            let mlp_types = text
                .get("mlp_layer_types")
                .and_then(Value::as_array)
                .context("glm5_next config lacks mlp_layer_types")?;
            ensure!(mlp_types.len() == layers, "glm5_next mlp_layer_types length mismatch");
            let dense: Vec<bool> = mlp_types
                .iter()
                .map(|v| match v.as_str() {
                    Some("dense") => Ok(true),
                    Some("sparse") => Ok(false),
                    other => anyhow::bail!("unknown glm5_next mlp_layer_types entry {other:?}"),
                })
                .collect::<Result<_>>()?;
            let first = dense
                .iter()
                .position(|&dense| !dense)
                .context("Flash lacks routed backbone layers")?;
            ensure!(
                dense[first..].iter().all(|&dense| !dense),
                "EXLR8 requires a contiguous routed suffix"
            );
            let kernels =
                KernelFamily::from_geometry(hidden, moe_intermediate / 128, topk, experts)?;
            ensure!(
                kernels == KernelFamily::GlmFlash && moe_intermediate % 128 == 0,
                "Flash EXLR8 geometry lacks native expert exports"
            );
            Ok((layers, first, kernels))
        }
        other => anyhow::bail!("unsupported EXLR8 native model_type {other:?}"),
    }
}

/// Format facts feed ordinary family solver fields; ownership decisions stay external.
pub struct DenseFacts {
    pub records: Vec<DenseRecord>,
    pub selection: DenseSelection,
    pub layers: usize,
    pub shared_bytes: Vec<u64>,
}

impl DenseFacts {
    pub fn new(
        records: Vec<DenseRecord>,
        selection: DenseSelection,
        layers: usize,
        shared_bytes: Vec<u64>,
    ) -> Result<Self> {
        ensure!(
            matches!(shared_bytes.len(), 1 | 2),
            "native shared expert owner count"
        );
        selection.backbone(&records, layers)?;
        Ok(Self {
            records,
            selection,
            layers,
            shared_bytes,
        })
    }

    pub fn plans(&self, whole_mla: &BTreeMap<usize, usize>) -> Result<Vec<DensePlan>> {
        let records = self
            .records
            .iter()
            .filter_map(|record| match self.selection.role(&record.tensor, self.layers) {
                Ok(DenseRole::Excluded) => None,
                Ok(_) => Some(Ok(record.clone())),
                Err(error) => Some(Err(error)),
            })
            .collect::<Result<Vec<_>>>()?;
        (0..self.shared_bytes.len())
            .map(|rank| {
                DensePlan::for_rank_owned(&records, self.shared_bytes.len(), rank, whole_mla)
                    .map_err(Into::into)
            })
            .collect()
    }
}
