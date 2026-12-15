//! Exact candidate owners for Inkling global pages. Local rings and FIR state
//! retain their original allocation/mark contracts. These candidate owners
//! use the approved shared GQA staged/launch-row seal ABI, but are not yet
//! enabled in the serving admission and cache constructors.
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsLaunchRows, BmsMarkSegment, BmsSealList, BmsStaging, GqaBmsKvLayout};
use cuteafd_ffi::inkling2::records::BmsGeometry;

#[derive(Debug, Clone, Copy)]
pub struct BmsOwners {
    pub geometry: BmsGeometry,
    pub staging: BmsStaging,
    pub launch_rows: BmsLaunchRows,
    /// Number of positions in each of the native source and destination arrays.
    pub seal_list: BmsSealList,
}

impl BmsOwners {
    pub fn new(mini: bool, parts: usize, layout: GqaBmsKvLayout,
        global_layers: usize, slots: usize, launch_rows: usize, decode_rows: usize) -> Result<Self> {
        let geometry = BmsGeometry::new(mini, parts, layout)?;
        ensure!(global_layers == 8, "Inkling BMS requires the eight released full-attention cache visits");
        ensure!(slots > 0 && (1..=4096).contains(&launch_rows) && (1..=64).contains(&decode_rows),
            "Inkling BMS requires live slots, 1..=4096 launch rows and a <=64-row decode unit");
        let staging = BmsStaging::new(slots, global_layers, geometry.channels, decode_rows)?;
        let launch_rows = BmsLaunchRows { rows: launch_rows, channels: geometry.channels };
        let seal_list = BmsSealList::new(slots, launch_rows.rows)?;
        Ok(Self { geometry, staging, launch_rows, seal_list })
    }

    /// All eight global pages on one rank for each physical page index.
    pub fn page_bytes(self) -> Result<usize> {
        self.geometry.page.stride().checked_mul(self.staging.layers).context("Inkling global page extent overflow")
    }

    /// Native staging-slot stride is in BF16 elements, including all layers in one request slot.
    pub fn staging_slot_stride(self) -> Result<i64> {
        Ok(i64::try_from(self.staging.slot_bytes()? / 2)?)
    }

    /// The r5 seal owner charges four i32 arrays of identical capacity,
    /// not separate padded two-array allocations.
    pub fn seal_list_bytes(self) -> Result<usize> {
        Ok(usize::try_from(self.seal_list.bytes()?)?)
    }

    /// The exact byte view of one global layer's staging at slot zero,
    /// covering that layer in every admitted request slot (interleaved by slot).
    pub fn layer_staging(self, layer: usize) -> Result<std::ops::Range<usize>> {
        let start = self.staging.offset(0, layer).context("Inkling BMS layer outside staging")?;
        let end = self.staging.offset(self.staging.slots - 1, layer)
            .and_then(|last| last.checked_add(self.staging.layer_bytes().ok()?))
            .context("Inkling BMS staging layer extent")?;
        Ok(start..end)
    }

    /// The mark segment of one committed request slot, contiguous across layers.
    pub fn staging_slot(self, slot: usize) -> Result<std::ops::Range<usize>> {
        let start = self.staging.offset(slot, 0).context("Inkling BMS request slot outside staging")?;
        Ok(start..start.checked_add(self.staging.slot_bytes()?).context("Inkling BMS slot extent")?)
    }

    pub fn mark(self) -> BmsMarkSegment { self.staging.mark_segment() }
}

/// The source and destination ranges of a prefix fork/tail copy within a
/// single global page. Native BMS headers are a separate suffix, not per-row
/// bytes. Preserve the entire header region alongside even a partial row copy.
pub fn copy_page_spans(format: cuteafd_core::GqaRowServingLayout, kv_heads: usize,
    head_dim: usize, page_bytes: usize, rows: usize) -> Result<Vec<std::ops::Range<usize>>> {
    ensure!((1..=64).contains(&rows) && page_bytes > 0, "Inkling page copy geometry");
    if format.bms_layout().is_none() {
        ensure!(page_bytes % 64 == 0, "Inkling K1 page has non-integral records");
        return Ok(vec![0..page_bytes / 64 * rows]);
    }
    ensure!(matches!(kv_heads, 4 | 8) && head_dim == 128, "Inkling BMS page copy geometry");
    let record = format.record_bytes(kv_heads, head_dim);
    let records = record.checked_mul(64).context("Inkling record page overflow")?;
    ensure!(page_bytes == format.page_bytes(kv_heads, head_dim, 64)
        && page_bytes >= records, "Inkling page copy stride differs from physical layout");
    let mut spans = vec![0..rows*record];
    if page_bytes > records {
        spans.push(records..page_bytes);
    }
    Ok(spans)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inkling_bms_exact_owners() -> Result<()> {
        use GqaBmsKvLayout::{I4m, I8I4m};
        for (mini, parts, fmt, page, slot) in [
            (false,1,I4m,599040,2097152), (false,1,I8I4m,852480,1048576),
            (false,2,I4m,304128,1048576), (false,2,I8I4m,426496,524288),
            (true,1,I4m,599040,2097152), (true,1,I8I4m,852480,1048576),
        ] {
            let owners = BmsOwners::new(mini, parts, fmt, 8, 3, 4096, 64)?;
            assert_eq!(owners.page_bytes()?, page);
            assert_eq!(owners.staging.slot_bytes()?, slot);
            assert_eq!(owners.staging.bytes()?, (slot*3) as u64);
            assert_eq!(owners.staging_slot_stride()?, (slot/2) as i64);
            assert_eq!(owners.mark().extend(17), Some((32,32+slot)));
            assert_eq!(owners.launch_rows.bytes()?, (owners.geometry.channels*4096*2) as u64);
            assert_eq!(owners.seal_list.entries, 67);
            assert_eq!(owners.seal_list_bytes()?, 1072);
            assert_eq!(owners.staging_slot(2)?, 2*slot..3*slot);
            assert_eq!(owners.layer_staging(7)?, 7*slot/8..3*slot);
            assert!(BmsOwners::new(mini, parts, fmt, 8, 3, 4096, 128).is_err());
        }
        assert!(BmsOwners::new(true, 2, I4m, 8, 3, 4096, 64).is_err());
        Ok(())
    }

    #[test]
    fn inkling_bms_plan_open_page_lifecycle() -> Result<()> {
        use cuteafd_core::{prefill_seals, prefill_seal_rows, prefill_stages,
            committed_seals, max_verify_drafts};
        let owners = BmsOwners::new(true, 1, GqaBmsKvLayout::I4m, 8, 1, 256, 64)?;
        // The resumed leading partial, interior whole page, and trailing final
        // page have separate sources. A single request never stages two pages.
        let leading = 31..64;
        let interior = 64..192;
        let end = 192;
        assert_eq!(prefill_seals(leading.clone(),end)?.before, 0..1);
        assert_eq!(prefill_seal_rows(0,&leading,end),None);
        assert!(leading.clone().all(|pos| prefill_stages(pos,&leading,end)));
        let seals = prefill_seals(interior.clone(),end)?;
        assert_eq!((seals.before,seals.after),(1..2,Some(2)));
        assert_eq!(prefill_seal_rows(1,&interior,end),Some(0));
        assert_eq!(prefill_seal_rows(2,&interior,end),None);
        assert!(!prefill_stages(64,&interior,end));
        assert!(prefill_stages(128,&interior,end));
        assert!(prefill_seals(31..128,end).is_err());
        assert_eq!(max_verify_drafts(191),0);
        assert_eq!(committed_seals(191,192),2..3);
        assert!(committed_seals(191,191).is_empty()); // rejected verify row never seals
        let mark = owners.mark();
        let layer_bytes = owners.staging.layer_bytes()?;
        let row_bytes = owners.geometry.channels*2;
        let stale: Vec<_> = mark.stale(191).collect();
        assert_eq!(stale.len(),8);
        for (layer, span) in stale.iter().enumerate() {
            assert_eq!(*span,layer*layer_bytes+63*row_bytes..(layer+1)*layer_bytes);
        }
        assert_eq!(mark.stale(192).map(|r|r.len()).sum::<usize>(),mark.bytes());
        // Shared r5 ABI uses four i32 arrays of the same entry count.
        assert_eq!(owners.seal_list.entries,5);
        assert_eq!(owners.seal_list_bytes()?,80);
        Ok(())
    }

    #[test]
    fn inkling_bms_cow_copies_open_prefix_records_and_all_headers() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout as Layout;
        for (format, heads, stride, record) in [
            (Layout::I4m,8,74880,1104), (Layout::I8I4m,8,106560,1632),
            (Layout::I4m,4,38016,560), (Layout::I8I4m,4,53312,816),
            (Layout::I8,8,64*2144,2144),
        ] {
            let spans = copy_page_spans(format,heads,128,stride,31)?;
            assert_eq!(spans[0],0..31*record);
            if format.bms_layout().is_some() {
                assert_eq!(spans[1],64*record..stride);
                assert!(copy_page_spans(format,heads,128,64*record,31).is_err());
            } else { assert_eq!(spans.len(),1); }
            let full = copy_page_spans(format,heads,128,stride,64)?;
            assert_eq!(full.iter().map(|r|r.len()).sum::<usize>(),stride);
        }
        Ok(())
    }
}
