//! Layer-2 family crate `cuteafd-loader-glm5-flash`.
pub mod families;
pub mod placement;
pub mod plan;
pub mod serving_capacity;

/// All `Family` implementations owned by this crate.
pub const FAMILIES: &[&'static dyn cuteafd_loader_plan::plan::Family] = &[&crate::plan::families::glm5_flash::GLM5_FLASH];
