//! Hooks shared by schedulers with a recurrent target and a native NextN drafter.
use super::driver::Propose;
use crate::shared::{
    decode_graph::{census::LaunchCoverage, device::Cycle},
    prefill_pipeline::{FfnRoute, Unit},
    token_io::{DeviceLogits, TokenSelector},
};
use anyhow::{bail, Result};
use cuteafd_ffi::NativeLibrary;
use std::{ops::Range, rc::Rc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyMode {
    Decode,
    Verify,
    /// Teacher-forced scoring: eager, never a serving graph.
    Score,
}

impl VerifyMode {
    /// Scoring never participates in a serving cycle, even if its exact
    /// shape already has a prewarmed decode or verify executable.
    pub fn graph_cycle(self, attached: bool) -> Option<Cycle> {
        if !attached {
            return None;
        }
        match self {
            Self::Score => None,
            Self::Decode => Some(Cycle::Decode),
            Self::Verify => Some(Cycle::Verify),
        }
    }

    pub fn source_kind(self) -> cuteafd_transport::ExpertV2SourceKind {
        use cuteafd_transport::ExpertV2SourceKind::*;
        // Scored decode steps are decode waves (#838).
        match self {
            Self::Decode | Self::Score => Decode,
            Self::Verify => MtpVerify,
        }
    }
}

/// One decode/verify step as the execution receives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    pub mode: VerifyMode,
    /// Live rows over every sequence.
    pub rows: usize,
    /// Program capacity: the resolved `DECODE_ROWS`, never `rows`.
    pub capacity: usize,
}

/// One verified sequence's replay commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kept {
    pub slot: usize,
    /// The sequence's first row in the verify step.
    pub first_row: usize,
    /// Rows verified for it.
    pub rows: usize,
    /// Input rows to commit (`None`: discard the replay).
    pub kept: Option<usize>,
}

/// Rank-local execution and replay hooks. Each family extends this with its own
/// packing, media, verify, and catch-up input contracts.
pub trait Execution<'a, Placement> {
    type Ticket;
    fn library(&self) -> &'a NativeLibrary;
    fn require_live(&self) -> Result<()>;
    fn shutdown(&mut self) -> Result<()>;
    fn selector_ready(&mut self, selector: &mut TokenSelector<'a>) -> Result<()>;
    /// `Local` for dense and RTX-onboarded routed layers, `Spark` for Spark-hosted ones.
    fn route(&self, layer: usize) -> FfnRoute;
    fn verify_bucket_rows(&self, rows: usize) -> usize;
    fn verify_explore_bucket(&self, rows: usize) -> Option<usize>;
    fn coverage(&self) -> Option<Rc<LaunchCoverage>>;
    /// Graph sections replayed from an earlier capture so far.
    fn replayed(&self) -> u64 {
        0
    }
    fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()>;
    fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()>;
    fn send_experts(&mut self, layer: usize, unit: &Unit) -> Result<Self::Ticket>;
    fn land_experts(&mut self, layer: usize, unit: &Unit, ticket: Self::Ticket) -> Result<()>;
    fn end_unit(&mut self, unit: &Unit) -> Result<()>;
    /// Final norm and LM head of `rows` (unit-local, at most `DECODE_ROWS`).
    fn head(&mut self, unit: &Unit, rows: Range<usize>) -> Result<DeviceLogits>;
    fn commit_unit(&mut self, unit: &Unit) -> Result<()>;
    /// Commit (or discard) each sequence's replay of the last speculative verify.
    fn accept(&mut self, kept: &[Kept]) -> Result<()>;
    /// Drop `p`'s unaccepted replay before its storage is released.
    fn cancel(&mut self, p: &Placement) -> Result<()>;
    fn complete(&mut self) -> Result<()>;
    /// Native NextN drafts per round; 0 without a drafter.
    fn drafter(&self) -> usize {
        0
    }
    /// Every proposal's chain, step by step across sequences; `select` turns one step's logits
    /// (a row per live chain, with its draw position) into tokens. Leaves no draft row behind.
    fn mtp_draft(
        &mut self,
        _: &[Propose],
        _: &mut dyn FnMut(&DeviceLogits, &[u64]) -> Result<Vec<u32>>,
    ) -> Result<Vec<Vec<u32>>> {
        bail!("no admitted NextN drafter")
    }
    /// Drop `slot`'s NextN cache before its storage is released.
    fn mtp_discard(&mut self, _: usize) -> Result<()> {
        Ok(())
    }
}
