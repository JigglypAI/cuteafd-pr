//! Ling-3.2-flash (`bailing_moe_v3_vl`) daemon engine: 72 layers of Kimi Delta
//! Attention with gated MLA at every eighth layer, 4 dense then 68 group-routed
//! MoE layers with a shared expert (item L8).
//!
//! Shared pieces it drives, never copies: the request scheduler and lanes
//! (`qwen::scheduler`), the multi-wave prefill pipeline (`prefill_pipeline`),
//! the prefix cache (`PrefixFamily`), device memory owners, and the loader's
//! config, cache geometry and placement owners (`cuteafd_loader::families::ling3`).
//! This stage holds the CPU-testable core: launch options, RoPE operands,
//! program naming, the scheduler seam, and KDA/MLA state and prefix owners.
//! No serve registration until the execution (layers, graphs) binds them.
#[allow(dead_code)]
pub(crate) mod options;
#[allow(dead_code)]
pub(crate) mod prefix;
#[allow(dead_code)]
pub(crate) mod programs;
#[allow(dead_code)]
pub(crate) mod rope;
#[allow(dead_code)]
pub(crate) mod scheduler;
#[allow(dead_code)]
pub(crate) mod state;
