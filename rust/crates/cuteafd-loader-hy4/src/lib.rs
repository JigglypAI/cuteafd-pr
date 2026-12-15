//! Layer-2 family crate `cuteafd-loader-hy4`.
pub mod families;
pub mod placement;
pub mod plan;
pub mod serving_capacity;

/// All `Family` implementations owned by this crate.
pub const FAMILIES: &[&'static dyn cuteafd_loader_plan::plan::Family] = &[&crate::plan::families::hy4::HY4, &crate::plan::families::hy4_flash::HY4_FLASH];
