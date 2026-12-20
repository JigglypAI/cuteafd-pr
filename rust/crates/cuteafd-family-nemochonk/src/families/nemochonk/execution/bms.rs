//! Host side of the native open-page target protocol. The target's GDP slots
//! identify the BF16 staging rows. MTP is a separate row cache and never seals.
use super::super::bms::TargetDecode;
use super::{Kept, PackedSegmentRef, Rank, PAGE};
use crate::shared::bms_seal::{commit_seals, BmsSeal, PrefillSealer};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{max_verify_drafts, prefill_stages, KV_BMS_SEAL_ROWS};
use std::collections::HashSet;

const _: () = assert!(PAGE == KV_BMS_SEAL_ROWS);

struct Member {
    slot: usize,
    first: usize,
    start: usize,
    rows: usize,
    seal_end: usize,
    // The last page seals only when every input row survives acceptance.
    completion: Option<BmsSeal>,
}

enum Scope {
    Decode,
    Packed,
    Singleton { call_end: usize },
}

pub(super) struct Batch {
    members: Vec<Member>,
    interior: PrefillSealer,
}

/// The packed reader and indexer use the decode workspace's table, while
/// the writer uses the unit's physical slots. Prove both came from exactly
/// the same members before uploading any unit data.
pub(super) struct Packed {
    batch: Batch,
    table: Vec<i32>,
    offsets: Vec<usize>,
}

impl Packed {
    pub(super) fn new(batch: Batch, table: Vec<i32>, offsets: Vec<usize>) -> Self {
        Self {
            batch,
            table,
            offsets,
        }
    }

    pub(super) fn consume(self, segments: &[PackedSegmentRef<'_>]) -> Result<Batch> {
        ensure!(
            segments.len() == self.batch.members.len(),
            "BMS packed prefill requires a single unit"
        );
        for (i, (seg, member)) in segments.iter().zip(&self.batch.members).enumerate() {
            let offset = *self.offsets.get(i).context("missing BMS packed offset")?;
            let end = self.offsets.get(i + 1).copied().unwrap_or(self.table.len());
            let pages = self
                .table
                .get(offset..end)
                .context("invalid BMS packed offset")?;
            ensure!(
                (seg.slot, seg.start, seg.rows, seg.page_table_offset)
                    == (member.slot, member.start, member.rows, offset)
                    && seg
                        .pages
                        .iter()
                        .take(end - offset)
                        .copied()
                        .map(i64::from)
                        .eq(pages.iter().copied().map(i64::from)),
                "BMS packed member differs from uploaded page table"
            );
        }
        Ok(self.batch)
    }
}

impl Batch {
    /// Run before any table upload. Keep only the completion descriptors,
    /// independent of placement mutations between verify and acceptance.
    pub(super) fn prepare(
        sequences: &[(usize, usize, &[u32], usize)],
        slots: usize,
        pool: usize,
    ) -> Result<Self> {
        Self::plan(sequences, slots, pool, Scope::Decode)
    }

    pub(super) fn prefill(
        sequences: &[(usize, usize, &[u32], usize)],
        slots: usize,
        pool: usize,
    ) -> Result<Self> {
        Self::plan(sequences, slots, pool, Scope::Packed)
    }

    pub(super) fn singleton(
        sequence: (usize, usize, &[u32], usize),
        call_end: usize,
        slots: usize,
        pool: usize,
    ) -> Result<Self> {
        Self::plan(&[sequence], slots, pool, Scope::Singleton { call_end })
    }

    fn plan(
        sequences: &[(usize, usize, &[u32], usize)],
        slots: usize,
        pool: usize,
        scope: Scope,
    ) -> Result<Self> {
        let mut interior = PrefillSealer::default();
        let mut writers = HashSet::new();
        let mut staging = HashSet::new();
        let mut members = Vec::with_capacity(sequences.len());
        let mut first = 0usize;
        for &(slot, start, pages, rows) in sequences {
            ensure!(
                slot < slots && staging.insert(slot),
                "invalid or repeated BMS staging slot"
            );
            ensure!(rows > 0, "empty BMS member");
            let end = start.checked_add(rows).context("BMS frontier overflow")?;
            let last = (end - 1) / PAGE;
            let writable = pages
                .get(start / PAGE..=last)
                .context("missing BMS write page")?;
            ensure!(
                writable
                    .iter()
                    .all(|&p| (p as usize) < pool && writers.insert(p)),
                "invalid or shared BMS write page"
            );
            let seal_end = match scope {
                Scope::Decode => {
                    ensure!(rows <= 1 + max_verify_drafts(start), "BMS target crosses page");
                    end
                }
                Scope::Packed => end,
                Scope::Singleton { call_end } if start % PAGE != 0 => {
                    // A resumed page retains its own seal scope: its staged
                    // BF16 prefix must survive attention until end_unit.
                    cuteafd_core::prefill_seals(start..end, call_end)?;
                    end
                }
                Scope::Singleton { call_end } => call_end,
            };
            if !matches!(scope, Scope::Decode) {
                // Every aligned nonterminal unit seals *all* of its pages
                // from launch rows before attention. Only the call's tail
                // can need the open-page slot and a post-attention commit.
                let before = cuteafd_core::prefill_seals(start..end, seal_end)?.before;
                if !before.is_empty() {
                    interior.member(
                        i32::try_from(slot)?,
                        pages,
                        PAGE,
                        start..before.end * PAGE,
                        seal_end,
                        first,
                    )?;
                }
            }
            members.push(Member {
                slot,
                first,
                start,
                rows,
                seal_end,
                completion: if end == seal_end {
                    commit_seals(i32::try_from(slot)?, pages, PAGE, start.max(last * PAGE), end)?.pop()
                } else {
                    None
                },
            });
            first = first
                .checked_add(rows)
                .context("BMS verify batch overflow")?;
        }
        // Read-only prefixes may be shared. A writer may never alias one,
        // including a sealed prefix of its own request after a restore.
        for &(_, start, pages, _) in sequences {
            ensure!(
                pages[..start / PAGE]
                    .iter()
                    .all(|p| (*p as usize) < pool && !writers.contains(p)),
                "invalid or writable BMS prefix page"
            );
        }
        Ok(Self { members, interior })
    }

    fn staging_slots(&self) -> Result<Vec<i32>> {
        let mut slots = Vec::new();
        for m in &self.members {
            let unit = m.start..m.start + m.rows;
            let slot = i32::try_from(m.slot)?;
            slots.extend(unit.clone().map(|pos| {
                if prefill_stages(pos, &unit, m.seal_end) {
                    slot
                } else {
                    -1
                }
            }));
        }
        Ok(slots)
    }

    /// Token ids are dead after embedding. The idle decode map is disjoint
    /// from the packed page table and can hold 4096 / 64 compact entries.
    pub(super) fn upload_interior(&self, ranks: &[Rank<'_>], unit: usize) -> Result<()> {
        if self.interior.is_empty() {
            return Ok(());
        }
        let slots = self.staging_slots()?;
        for rank in ranks {
            let target = rank.bms_decode.as_ref().context("missing BMS target")?;
            // SAFETY: embedding and all prior consumers have issued.
            // Reuse is ordered on this rank stream and both workspaces
            // remain live through drain, including on terminal failure.
            unsafe {
                target.prepare_interior(
                    &rank.units[unit],
                    &rank.decode_ws,
                    &self.interior,
                    &slots,
                )?;
            }
        }
        Ok(())
    }

    /// Eager scoring commits every input. Scheduled decode and verify use
    /// the exact GDP replay decision, excluding any newly sampled token.
    fn completions(self, kept: Option<&[Kept]>) -> Result<Vec<BmsSeal>> {
        ensure!(
            kept.is_none_or(|k| k.len() == self.members.len()),
            "BMS accept batch mismatch"
        );
        let mut seals = Vec::new();
        for (i, member) in self.members.into_iter().enumerate() {
            if let Some(kept) = kept {
                let k = kept[i];
                ensure!(
                    (k.slot, k.first_row, k.rows) == (member.slot, member.first, member.rows)
                        && k.kept.is_none_or(|n| n <= member.rows),
                    "BMS accept differs from staged verify"
                );
                if k.kept != Some(member.rows) {
                    continue;
                }
            }
            seals.extend(member.completion);
        }
        Ok(seals)
    }

    /// Inside the terminal submission guard, after target writes and before
    /// the next producer, graph completion or prefix publication. One ordered
    /// commit upload per rank covers all accepted members on its stream.
    pub(super) fn commit(
        self,
        ranks: &[Rank<'_>],
        kept: Option<&[Kept]>,
        unit: Option<usize>,
    ) -> Result<()> {
        let seals = self.completions(kept)?;
        if !seals.is_empty() {
            let owners = ranks
                .iter()
                .map(|rank| {
                    Ok((
                        rank.bms_decode.as_ref().context("missing BMS target")?,
                        rank.ws(unit.is_none(), unit.unwrap_or_default()),
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            // SAFETY: acceptance runs after all eager DSA readers and before
            // the next step on these rank streams. Execution retains the
            // reserved workspaces and banks through terminal shutdown.
            unsafe { TargetDecode::commit(&owners, &seals)? };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::bms_seal::FROM_STAGING;

    fn batch() -> Result<Batch> {
        // Restored shared page 7 remains read-only. Each member uses its own
        // physical destination, unrelated to its staging slot or batch order.
        Batch::prepare(
            &[(3, 126, &[7, 4], 2), (0, 63, &[2], 1), (1, 125, &[7, 5], 2)],
            4,
            8,
        )
    }

    fn seal(slot: i32, unit: u32) -> BmsSeal {
        BmsSeal {
            slot,
            unit,
            row: 0,
            start: FROM_STAGING,
        }
    }

    #[test]
    fn bms_packed_tables_match_the_writer_and_seal_only_completed_members() -> Result<()> {
        let (table, offsets) = super::super::encode_packed_page_tables(
            &[(&[7, 4], 128), (&[2], 64), (&[7, 5], 127)],
            5,
        )?;
        let prepared =
            || -> Result<Packed> { Ok(Packed::new(batch()?, table.clone(), offsets.clone())) };
        let mut segments = [
            PackedSegmentRef {
                slot: 3,
                start: 126,
                pages: &[7, 4],
                rows: 2,
                page_table_offset: offsets[0],
            },
            PackedSegmentRef {
                slot: 0,
                start: 63,
                pages: &[2],
                rows: 1,
                page_table_offset: offsets[1],
            },
            PackedSegmentRef {
                slot: 1,
                start: 125,
                pages: &[7, 5],
                rows: 2,
                page_table_offset: offsets[2],
            },
        ];
        assert_eq!(
            prepared()?.consume(&segments)?.completions(None)?,
            [seal(3, 4), seal(0, 2)]
        );
        assert!(prepared()?.consume(&segments[..2]).is_err());
        segments[1].page_table_offset = offsets[2];
        assert!(prepared()?.consume(&segments).is_err());
        segments[1].page_table_offset = offsets[1];
        segments[2].pages = &[7, 4];
        assert!(prepared()?.consume(&segments).is_err());
        Ok(())
    }

    #[test]
    fn bms_decode_seals_only_retained_input_pages() -> Result<()> {
        assert_eq!(batch()?.completions(None)?, [seal(3, 4), seal(0, 2)]);
        let mut kept = [
            Kept {
                slot: 3,
                first_row: 0,
                rows: 2,
                kept: Some(1),
            },
            Kept {
                slot: 0,
                first_row: 2,
                rows: 1,
                kept: Some(1),
            },
            Kept {
                slot: 1,
                first_row: 3,
                rows: 2,
                kept: Some(2),
            },
        ];
        assert_eq!(batch()?.completions(Some(&kept))?, [seal(0, 2)]);
        kept[1].kept = None;
        assert!(batch()?.completions(Some(&kept))?.is_empty());
        kept[0].kept = Some(2);
        assert_eq!(batch()?.completions(Some(&kept))?, [seal(3, 4)]);
        assert!(batch()?.completions(Some(&kept[..2])).is_err());
        kept[0].kept = Some(3);
        assert!(batch()?.completions(Some(&kept)).is_err());
        kept[0].kept = Some(2);
        kept.swap(0, 1);
        assert!(batch()?.completions(Some(&kept)).is_err());
        Ok(())
    }

    #[test]
    fn bms_singleton_intermediate_units_seal_all_launch_rows_once() -> Result<()> {
        let pages = [4, 3, 2, 1, 0];
        let unit = |start, rows| Batch::singleton((0, start, &pages, rows), 320, 1, 5);
        let resumed = unit(63, 1)?;
        assert!(resumed.interior.is_empty());
        assert_eq!(resumed.completions(None)?, [seal(0, 4)]);
        for (start, rows) in [(64, 128), (192, 64)] {
            let batch = unit(start, rows)?;
            let [before, after] = batch.interior.lists();
            assert!(after.is_empty());
            assert_eq!(before.len(), rows / PAGE);
            for (i, &entry) in before.iter().enumerate() {
                assert_eq!(entry, BmsSeal {
                    start: i32::try_from(i * PAGE)?,
                    ..seal(0, pages[start / PAGE + i])
                });
            }
            assert_eq!(batch.staging_slots()?, vec![-1; rows]);
            assert!(batch.completions(None)?.is_empty());
        }
        let tail = unit(256, 64)?;
        assert_eq!(tail.staging_slots()?, vec![0; PAGE]);
        assert_eq!(tail.completions(None)?, [seal(0, 0)]);
        assert!(unit(64, 127).is_err());
        assert!(unit(63, 65).is_err());
        Ok(())
    }

    #[test]
    fn bms_prefill_seals_interior_from_packed_offsets_and_only_stages_tails() -> Result<()> {
        let batch = Batch::prefill(
            &[
                (0, 61, &[7], 3),
                (2, 64, &[6, 3, 5], 128),
                (1, 0, &[1, 0], 65),
            ],
            3,
            8,
        )?;
        let [before, after] = batch.interior.lists();
        assert_eq!(
            before,
            [
                BmsSeal {
                    start: 3,
                    ..seal(2, 3)
                },
                BmsSeal {
                    start: 131,
                    ..seal(1, 1)
                },
            ]
        );
        assert!(after.is_empty());
        assert_eq!(
            batch.staging_slots()?,
            [vec![0; 3], vec![-1; 64], vec![2; 64], vec![-1; 64], vec![1]].concat()
        );
        assert_eq!(batch.completions(None)?, [seal(0, 7), seal(2, 5)]);
        // Reject crossing a restored open page, aliases between interior and
        // final pages, and interiors aliasing another member's prefix.
        assert!(Batch::prefill(&[(0, 63, &[1, 2], 2)], 1, 3).is_err());
        assert!(Batch::prefill(&[(0, 0, &[1, 1], 65)], 1, 3).is_err());
        assert!(Batch::prefill(&[(0, 0, &[1, 2], 65), (1, 64, &[1, 0], 1)], 2, 3).is_err());
        assert!(Batch::prefill(&[(0, 0, &[1, 3], 65)], 1, 3).is_err());
        Ok(())
    }

    #[test]
    fn bms_decode_open_slot_cannot_wrap_or_overwrite_prefix() -> Result<()> {
        for before in 64..128 {
            let rows = 128 - before;
            let prepare = |count| Batch::prepare(&[(1, before, &[0, 2, 3], count)], 2, 4);
            assert_eq!(prepare(rows)?.completions(None)?, [seal(1, 2)]);
            assert!(prepare(rows + 1).is_err());
        }
        assert!(Batch::prepare(&[(1, 0, &[1], 1), (1, 0, &[0], 1)], 2, 2).is_err());
        assert!(Batch::prepare(&[(1, 0, &[1], 1), (0, 0, &[1], 1)], 2, 2).is_err());
        assert!(Batch::prepare(&[(1, 64, &[1, 0], 1), (0, 0, &[1], 1)], 2, 2).is_err());
        assert!(Batch::prepare(&[(1, 64, &[1], 1)], 2, 2).is_err());
        assert!(Batch::prepare(&[(1, 64, &[0, 2], 1)], 2, 2).is_err());
        Ok(())
    }
}
