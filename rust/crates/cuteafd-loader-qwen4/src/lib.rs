//! Layer-2 family crate `cuteafd-loader-qwen4`.
pub mod families;
pub mod placement;
pub mod plan;
pub mod serving_capacity;

/// All `Family` implementations owned by this crate.
pub const FAMILIES: &[&'static dyn cuteafd_loader_plan::plan::Family] = &[&crate::plan::families::qwen::QWEN4, &crate::plan::families::qwen4_moe::QWEN4_MOE];
