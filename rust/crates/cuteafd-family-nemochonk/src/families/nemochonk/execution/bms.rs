//! Host side of the native open-page target protocol. The target's GDP slots
//! identify the BF16 staging rows. MTP is a separate row cache and never seals.
use super::super::bms::TargetDecode;
use super::{Kept, PackedSegmentRef, Rank, PAGE};
use crate::shared::bms_seal::{commit_seals, BmsSeal};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{max_verify_drafts, KV_BMS_SEAL_ROWS};
use std::collections::HashSet;

const _: () = assert!(PAGE == KV_BMS_SEAL_ROWS);

struct Member {
    slot: usize,
    first: usize,
    start: usize,
    rows: usize,
    // With the anchor included the window can only finish its current
    // page, and only if every input row survives acceptance.
    completion: Option<BmsSeal>,
}

pub(super) struct Batch(Vec<Member>);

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
            segments.len() == self.batch.0.len(),
            "BMS packed prefill requires a single unit"
        );
        for (i, (seg, member)) in segments.iter().zip(&self.batch.0).enumerate() {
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
        let mut writers = HashSet::new();
        let mut staging = HashSet::new();
        let mut members = Vec::with_capacity(sequences.len());
        let mut first = 0usize;
        for &(slot, start, pages, rows) in sequences {
            ensure!(
                slot < slots && staging.insert(slot),
                "invalid or repeated BMS staging slot"
            );
            ensure!(
                (1..=1 + max_verify_drafts(start)).contains(&rows),
                "BMS target crosses page"
            );
            let end = start
                .checked_add(rows)
                .context("BMS verify frontier overflow")?;
            let page = start / PAGE;
            let unit = *pages.get(page).context("missing BMS write page")?;
            ensure!(
                (unit as usize) < pool && writers.insert(unit),
                "invalid or shared BMS write page"
            );
            members.push(Member {
                slot,
                first,
                start,
                rows,
                completion: commit_seals(i32::try_from(slot)?, pages, PAGE, start, end)?.pop(),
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
        Ok(Self(members))
    }

    /// Eager scoring commits every input. Scheduled decode and verify use
    /// the exact GDP replay decision, excluding any newly sampled token.
    fn completions(self, kept: Option<&[Kept]>) -> Result<Vec<BmsSeal>> {
        ensure!(
            kept.is_none_or(|k| k.len() == self.0.len()),
            "BMS accept batch mismatch"
        );
        let mut seals = Vec::new();
        for (i, member) in self.0.into_iter().enumerate() {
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
