//! Layer-2 family crate `cuteafd-loader-step5`.
pub mod placement;
pub mod plan;
pub mod serving_capacity;

/// All `Family` implementations owned by this crate.
pub const FAMILIES: &[&'static dyn cuteafd_loader_plan::plan::Family] = &[&crate::plan::families::step5::STEP5];
