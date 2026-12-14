//! Layer-2 family crate `cuteafd-loader-inkling2`.
pub mod families;
pub mod placement;
pub mod plan;
pub mod serving_capacity;

/// All `Family` implementations owned by this crate.
pub const FAMILIES: &[&'static dyn cuteafd_loader_plan::plan::Family] = &[&crate::plan::families::inkling2::INKLING2, &crate::plan::families::inkling2_mini::INKLING2_MINI];
