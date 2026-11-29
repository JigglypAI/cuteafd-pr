//! Inkling 2 Small checkpoint facts. Execution uses the shared engine contracts.
pub mod admission;
pub mod config;
pub mod experts;
pub mod execution;
pub mod weight_layout;
pub mod verify;
pub mod conv;
pub mod draft;
pub use config::{Inkling2Config, Inkling2MtpConfig, Inkling2VisionConfig};

/// Global KV records when a launch names none.
pub const DEFAULT_KV: cuteafd_core::GqaRowKvLayout = cuteafd_core::GqaRowKvLayout::Fp8;

/// Prefix-cache identity of the global KV records; local rings and convolution
/// marks retain their native precision.
pub fn record_format(kv: cuteafd_core::GqaRowKvLayout) -> &'static str {
    match kv {
        cuteafd_core::GqaRowKvLayout::Bf16 => "inkling2_bf16_kv_f32_conv_contiguous_v3",
        cuteafd_core::GqaRowKvLayout::Fp8 => "inkling2_fp8_head_scales_kv_f32_conv_contiguous_v3",
    }
}
