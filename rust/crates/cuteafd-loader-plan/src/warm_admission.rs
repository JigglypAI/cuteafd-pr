//! Warm DFlash2 prefix-mark identity and layout types shared between `LayoutOptions`
//! (`cuteafd-loader-plan`) and `cuteafd-loader-qwen4`.
use crate::{draft_physical::GlmDflashConfig, draft_physical::RING};
use cuteafd_loader_placement::plan::checkpoint::CoreView;
use anyhow::{ensure, Context, Result};
use cuteafd_core::prefix::{mark_slots_with_host, HostCacheGeometry};
use cuteafd_core::{DraftRecords, DraftSpecies, GqaPlaneKvLayout, KvRecords, PrefixIdentity};
use std::ops::Range;

const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmRingLayout {
    pub kv: GqaPlaneKvLayout,
    plane_rows: usize,
    plane_bytes: usize,
    planes: usize,
    mark_bytes: u64,
}

impl WarmRingLayout {
    pub fn new(cfg: &GlmDflashConfig, kv: GqaPlaneKvLayout) -> Result<Self> {
        ensure!(
            cfg.layers == 5
                && cfg.window == RING
                && cfg.kv_heads == KV_HEADS
                && cfg.head_dim == HEAD_DIM
                && cfg.taps == [19, 23, 27, 31, 35]
                && cfg.causal
                && !cfg.sample_from_anchor,
            "unsupported warm Qwen4 DFlash2 ring/tap geometry"
        );
        let record = kv.plane_record_bytes(cfg.kv_heads, cfg.head_dim);
        let plane_bytes = record
            .checked_mul(cfg.window)
            .context("warm DFlash2 plane extent overflow")?;
        let planes = cfg
            .layers
            .checked_mul(2)
            .context("warm DFlash2 plane count overflow")?;
        let mark_bytes = u64::try_from(
            plane_bytes
                .checked_mul(planes)
                .context("warm DFlash2 mark extent overflow")?,
        )?;
        Ok(Self {
            kv,
            plane_rows: cfg.window,
            plane_bytes,
            planes,
            mark_bytes,
        })
    }

    pub fn kv(self) -> GqaPlaneKvLayout {
        self.kv
    }

    pub fn plane_bytes(self) -> usize {
        self.plane_bytes
    }

    pub fn planes(self) -> usize {
        self.planes
    }

    pub fn mark_bytes(self) -> u64 {
        self.mark_bytes
    }

    pub fn records(self) -> DraftRecords {
        DraftRecords::new(
            DraftSpecies::Dflash,
            KvRecords::gqa_planes(self.kv, KV_HEADS, HEAD_DIM),
        )
    }

    pub fn prefix_identity(self, target: PrefixIdentity) -> Result<PrefixIdentity> {
        ensure!(
            target.draft.is_none(),
            "warm DFlash2 target already has draft records"
        );
        Ok(target.with_draft(Some(self.records())).with_geometry(&[
            target.geometry,
            1,
            self.plane_rows as u64,
            self.planes as u64,
            self.plane_bytes as u64,
        ]))
    }

    pub fn host_geometry(self, target: HostCacheGeometry) -> Result<HostCacheGeometry> {
        ensure!(
            target.mark_bytes > 0 && target.draft_bytes == 0 && target.draft_page_bytes == 0,
            "warm DFlash2 requires the target-only positional mark class"
        );
        let mark_bytes = target
            .mark_bytes
            .checked_add(self.mark_bytes())
            .context("combined mark extent overflow")?;
        Ok(HostCacheGeometry {
            mark_bytes,
            ..target
        })
    }

    pub fn combined_marks(
        self,
        target_mark_bytes: u64,
        lanes: u64,
        entries: u64,
        budget_bytes: u64,
        host: bool,
        explicit_slots: Option<u64>,
    ) -> Result<CombinedMarks> {
        ensure!(target_mark_bytes > 0, "warm DFlash2 needs a target mark");
        let mark_bytes = target_mark_bytes
            .checked_add(self.mark_bytes())
            .context("combined mark extent overflow")?;
        let slots = if entries == 0 {
            0
        } else {
            explicit_slots.unwrap_or_else(|| {
                mark_slots_with_host(lanes, entries, mark_bytes, budget_bytes, host)
            })
        };
        let owner_bytes = mark_bytes
            .checked_mul(slots)
            .context("combined mark arena extent overflow")?;
        Ok(CombinedMarks {
            mark_bytes,
            slots,
            owner_bytes,
        })
    }

    pub fn copy_plan(self, valid: Option<CommittedInterval>) -> PlaneCopyPlan {
        let record = self.plane_bytes / self.plane_rows;
        let Some(valid) = valid else {
            return PlaneCopyPlan {
                copy: Vec::new(),
                zero: vec![0..self.plane_bytes],
            };
        };
        let rows = valid.end - valid.start;
        if rows == self.plane_rows {
            return PlaneCopyPlan {
                copy: vec![0..self.plane_bytes],
                zero: Vec::new(),
            };
        }
        let slot = valid.start % self.plane_rows;
        let first = rows.min(self.plane_rows - slot);
        let low = slot * record;
        let high = (slot + first) * record;
        if first < rows {
            let wrap = (rows - first) * record;
            PlaneCopyPlan {
                copy: vec![0..wrap, low..high],
                zero: vec![wrap..low],
            }
        } else {
            PlaneCopyPlan {
                copy: vec![low..high],
                zero: [0..low, high..self.plane_bytes]
                    .into_iter()
                    .filter(|r| !r.is_empty())
                    .collect(),
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CombinedMarks {
    pub mark_bytes: u64,
    pub slots: u64,
    pub owner_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaneCopyPlan {
    pub copy: Vec<Range<usize>>,
    pub zero: Vec<Range<usize>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmTargetIdentity {
    pub checkpoint: [u8; 32],
    pub core_view: CoreView,
    pub records: PrefixIdentity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmAdmission {
    pub identity: WarmRingIdentity,
    pub marks: CombinedMarks,
}

#[derive(Debug, Clone, Copy)]
pub struct WarmMarkRule {
    pub lanes: u64,
    pub entries: u64,
    pub budget_bytes: u64,
    pub host: bool,
    pub explicit_slots: Option<u64>,
}

impl WarmAdmission {
    pub fn layout(self) -> WarmRingLayout {
        self.identity.layout()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmRingIdentity {
    pub checkpoint: [u8; 32],
    pub layout: WarmRingLayout,
    pub target: WarmTargetIdentity,
}

impl WarmRingIdentity {
    pub fn layout(self) -> WarmRingLayout {
        self.layout
    }

    pub fn target_records(self) -> PrefixIdentity {
        self.target.records
    }

    pub fn target(self) -> WarmTargetIdentity {
        self.target
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmDflashContext {
    identity: WarmRingIdentity,
    interval: CommittedInterval,
}

impl WarmDflashContext {
    pub fn capture(
        identity: WarmRingIdentity,
        valid: Option<CommittedInterval>,
        frontier: usize,
    ) -> Option<Self> {
        let interval = valid.filter(|interval| interval.end == frontier)?;
        Some(Self { identity, interval })
    }

    pub fn restore(self, expected: WarmRingIdentity, frontier: usize) -> Option<CommittedInterval> {
        (self.identity == expected && self.interval.end == frontier).then_some(self.interval)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommittedInterval {
    start: usize,
    end: usize,
}

impl CommittedInterval {
    pub fn bounds(self) -> Range<usize> {
        self.start..self.end
    }

    pub fn covers(self, first: usize, end: usize) -> bool {
        first < end && self.start <= first && end <= self.end
    }

    pub fn append(previous: Option<Self>, first: usize, rows: usize) -> Result<Option<Self>> {
        if rows == 0 {
            return Ok(previous);
        }
        let end = first
            .checked_add(rows)
            .context("DFlash2 context frontier overflow")?;
        let start = previous
            .filter(|old| old.end == first)
            .map_or(first, |old| old.start);
        Ok(Some(Self {
            start: start.max(end.saturating_sub(RING)),
            end,
        }))
    }
}
