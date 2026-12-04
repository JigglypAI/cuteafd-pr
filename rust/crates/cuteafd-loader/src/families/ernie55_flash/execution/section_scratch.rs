//! Ordered uses of rank-local scratch in Forward::mla_attention and the HCA
//! producer/meet/finish path. Every input and output of a launch overlaps.
//! The peer exchange pushes on the rank stream before the local FP32 meet.

use anyhow::{ensure, Context, Result};
use std::{collections::BTreeMap, ops::Range};

pub(super) const MLA: &[&[&str]] = &[
    &["q_a"], &["kv_a"], &["q_a", "kv_a", "q_c"], &["q_c", "q_b"],
    &["q_b", "query"],
    &["q_c", "iq", "ik", "iw"], &["iq", "ik", "iw", "index_query", "index_weights"],
    &["index_query", "index_weights", "logits", "prefix", "values", "indices",
      "values_alt", "indices_alt", "selected", "lengths"],
    &["query", "selected", "lengths", "latent", "lse", "attn_scratch"], &["latent", "uv"],
    &["uv", "vha"], &["uv", "vha", "mixed"], &["q_c", "gate_logits"],
    &["mixed", "gate_logits", "gated"], &["gated"],
];

// Both ranks use the same arena plan. During the global fold peer score CTAs
// write disjoint cells in the owner's banks. The partition and combine each
// require separate live input and output, including when the owner is rank 1.
pub(super) const CONTEXT_MLA: &[&[&str]] = &[
    MLA[0], MLA[1], &["q_a", "kv_a", "q_c", "packed_mla"], MLA[3], MLA[4], MLA[5],
    &["iq", "ik", "iw", "index_query", "index_weights", "packed_index"],
    &["packed_mla", "packed_index"], &["query", "index_query", "index_weights"],
    MLA[7], &["selected", "lengths", "local_selected", "local_lengths"],
    &["query", "local_selected", "local_lengths", "latent", "lse", "attn_scratch"],
    &["latent", "lse", "merged"], &["merged", "uv"],
    MLA[10], MLA[11], MLA[12], MLA[13], MLA[14],
];

pub(super) const HCA: &[&[&str]] = &[
    &["q_down"], &["q_down", "q_latent"], &["q_latent", "q_raw"], &["q_raw", "query"],
    &["kv"], &["compress_kv"], &["compress_gate"],
    &["query", "kv", "compress_kv", "compress_gate", "attention", "lse", "attn_scratch"],
    &["attention", "vha_partial"],
    &["vha_partial", "vha_sum"],
    // TP1 reads the local partial directly, TP2 reads the complete sum.
    &["attention", "vha_partial", "vha_sum", "mixed"],
    // Each group iteration reads mixed and writes into the accumulated grouped result.
    &["mixed", "group_in", "group_out", "grouped"],
    &["q_latent", "gate_logits"], &["grouped", "gate_logits", "gated"], &["gated"],
];

pub struct SectionScratch {
    views: BTreeMap<&'static str, Range<usize>>,
    bytes: usize,
}

impl SectionScratch {
    pub(super) fn new(planes: impl IntoIterator<Item = (&'static str, usize)>, uses: &[&[&str]]) -> Result<Self> {
        let mut planes = planes.into_iter().map(|(name, bytes)| {
            let start = uses.iter().position(|op| op.contains(&name)).context("unused ERNIE operand")?;
            let end = uses.iter().rposition(|op| op.contains(&name)).context("unused ERNIE operand")?;
            Ok((name, bytes, start..=end))
        }).collect::<Result<Vec<_>>>()?;
        // Place wide operands first. A new range only excludes allocations
        // whose producer-to-last-consumer window intersects its own.
        planes.sort_by_key(|(_, bytes, _)| std::cmp::Reverse(*bytes));
        let mut assigned = Vec::<(std::ops::RangeInclusive<usize>, Range<usize>)>::new();
        let mut views = BTreeMap::new();
        let mut extent = 0;
        for (name, bytes, life) in planes {
            let mut offset = 0usize;
            for (_, span) in assigned.iter().filter(|(other, _)|
                life.start() <= other.end() && other.start() <= life.end()) {
                if offset.checked_add(bytes).context("ERNIE operand extent")? <= span.start {
                    break;
                }
                let align = crate::serving_capacity::WeightArenaLayout::ALIGNMENT;
                offset = offset.max(span.end.checked_add(align - 1).context("ERNIE operand alignment")? & !(align - 1));
            }
            let end = offset.checked_add(bytes).context("ERNIE operand extent")?;
            extent = extent.max(end);
            let span = offset..end;
            ensure!(views.insert(name, span.clone()).is_none(), "duplicate ERNIE section operand {name}");
            let index = assigned.partition_point(|(_, previous)| previous.start <= offset);
            assigned.insert(index, (life, span));
        }
        ensure!(uses.iter().flat_map(|op| op.iter()).all(|name| views.contains_key(name)),
            "ERNIE section operation has an unallocated operand");
        Ok(Self { views, bytes: extent })
    }

    pub fn bytes(&self) -> usize { self.bytes }
    pub fn view(&self, name: &str) -> Option<Range<usize>> { self.views.get(name).cloned() }
}
