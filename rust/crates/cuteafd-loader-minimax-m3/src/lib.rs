//! Layer-2 family crate `cuteafd-loader-minimax-m3`.
pub mod families;
pub mod placement;
pub mod plan;

/// All `Family` implementations owned by this crate.
pub const FAMILIES: &[&'static dyn cuteafd_loader_plan::plan::Family] = &[&crate::plan::families::minimax::MINIMAX_M3];
