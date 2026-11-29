//! GLM 5.3 Flash (glm5_next) family: configuration for the generic engine.

/// NoPE latent records of the MLA layers: FP8 only until the BF16 MLA programs exist (#2942 K2);
/// every record size derives from it.
pub const KV_LAYOUT: cuteafd_core::MlaKvLayout = cuteafd_core::MlaKvLayout::Fp8;
pub mod config;
pub mod core;
pub mod core_admission;
pub mod resident;
pub mod weight_layout;
pub use config::{GlmNextAttention, GlmNextConfig};
