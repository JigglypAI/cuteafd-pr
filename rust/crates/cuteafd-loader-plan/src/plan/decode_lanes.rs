//! The decode-lane contract every family shares (PLAN "Two decode lanes").
//!
//! A decode lane is an independent decode batch with its own attention step,
//! its own expert exchange on its own decode link, and its own mutable
//! workspaces, graphs, drafter scratch and sampler. Weights, KV pools and
//! request-indexed rings stay shared. Every byte a second lane owns is a
//! family planner charge made before allocation.
use super::PlanError;

/// Most decode lanes one coordinator runs.
pub use cuteafd_loader_placement::family_options::MAX_DECODE_LANES;

/// The reason of a descriptor with no decode loop of its own (a drafter
/// checkpoint, which drafts inside its target family's lane).
pub const DRAFTER: &str = "a drafter has no decode loop of its own: it drafts inside its target family's lane";

/// What a family's executor supports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneSupport {
    /// One decode batch only; `reason` records why a second lane is not
    /// wired (a measurement or the predicted cost), and the planner reports it.
    One { reason: &'static str },
    /// One or two lanes; defaults by coordinator RTX GPU count (`single_rtx` on
    /// 1× RTX, `dual_rtx` on 2× RTX) until an explicit override is passed.
    OneOrTwo { single_rtx: u8, dual_rtx: u8 },
}

impl LaneSupport {
    /// Most lanes the executor can run (each owns a Spark decode execution).
    pub fn max_lanes(self) -> u8 {
        match self { Self::One { .. } => 1, Self::OneOrTwo { .. } => MAX_DECODE_LANES }
    }
    /// Lanes a launch without `--decode-lanes` requests for `rtx_gpus` coordinator GPUs.
    pub fn default_lanes(self, rtx_gpus: usize) -> u8 {
        match self {
            Self::One { .. } => 1,
            Self::OneOrTwo { single_rtx, dual_rtx } => if rtx_gpus >= 2 { dual_rtx } else { single_rtx },
        }
    }
}

/// Resolve the decode-lane count before layout or any CUDA allocation.
///
/// A family that admits one or two resolves its layout default (`rtx_gpus`),
/// honors an explicit override
/// (`requested`), and resolves one lane at configured concurrency one: an idle
/// second lane would cost memory for nothing.
pub fn resolve(family: &dyn super::Family, requested: Option<u8>, concurrency: u64, rtx_gpus: usize) -> Result<u8, PlanError> {
    resolve_support(family.id(), family.decode_lanes(), requested, concurrency, rtx_gpus)
}

pub fn resolve_support(family: &str, support: LaneSupport, requested: Option<u8>, concurrency: u64, rtx_gpus: usize) -> Result<u8, PlanError> {
    let default = support.default_lanes(rtx_gpus);
    let lanes = requested.unwrap_or(default);
    if !(1..=MAX_DECODE_LANES).contains(&lanes) {
        return Err(PlanError::InvalidOption { option: "--decode-lanes", reason: "must be 1 or 2".into() });
    }
    let refusal = match (support, lanes) {
        (LaneSupport::One { reason }, 2) => Some(reason),
        _ => None,
    };
    if let Some(reason) = refusal {
        return Err(PlanError::UnsupportedOption { option: "--decode-lanes", value: lanes, family: family.into(), reason });
    }
    Ok(match support {
        LaneSupport::OneOrTwo { .. } if concurrency <= 1 => 1,
        _ => lanes,
    })
}

/// The lane a newly admitted request joins among `lanes`: the lighter one,
/// lane zero on a tie (always lane zero with one lane). A drained cohort is
/// then rebalanced to within one request.
pub fn assign(loads: [usize; MAX_DECODE_LANES as usize], lanes: u8) -> usize {
    usize::from(lanes > 1 && loads[1] < loads[0])
}
