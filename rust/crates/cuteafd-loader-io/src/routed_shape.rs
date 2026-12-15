//! Routed-expert shape extents shared across storage formats, catalogs, and planners.
use anyhow::{Context, Result};

/// Routed-expert extents every expert path reads, independent of the model
/// family's full configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutedExpertShape {
    /// Layer id bound; routed experts live in `first_layer..layers` (earlier
    /// layers are dense).
    pub layers: usize,
    pub first_layer: usize,
    pub experts: usize,
    pub topk: usize,
    pub hidden: usize,
    pub intermediate: usize,
    /// MTP draft stages and their routed experts (0 when the draft is dense).
    pub draft_stages: usize,
    pub draft_experts: usize,
    /// Routed-expert activation / SwiGLU clamp class.
    pub activation: cuteafd_core::ExpertActivation,
}

impl RoutedExpertShape {
    /// Routed-expert layers of the target model (`RTX_EXPERT_LAYERS=all`).
    /// Drafter and MTP stages are not part of this extent.
    pub fn routed_layers(&self) -> usize {
        self.layers.saturating_sub(self.first_layer)
    }

    pub fn geometry(&self) -> Result<cuteafd_core::ExpertGeometry> {
        let narrow = |value: usize| u32::try_from(value).context("routed expert extent overflow");
        Ok(cuteafd_core::ExpertGeometry {
            hidden: narrow(self.hidden)?,
            experts: narrow(self.experts)?,
            topk: narrow(self.topk)?,
            intermediate: narrow(self.intermediate)?,
            layers: narrow(self.layers)?,
            activation: self.activation,
        })
    }
}
