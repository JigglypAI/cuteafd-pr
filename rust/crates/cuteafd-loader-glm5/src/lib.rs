//! Layer-2 family crate `cuteafd-loader-glm5`.
pub mod families;
pub mod placement;
pub mod plan;
pub mod serving_capacity;

/// All `Family` implementations owned by this crate.
pub const FAMILIES: &[&'static dyn cuteafd_loader_plan::plan::Family] = &[&crate::plan::families::glm::GLM5, &crate::plan::families::mistral_large4::MISTRAL_LARGE4];
