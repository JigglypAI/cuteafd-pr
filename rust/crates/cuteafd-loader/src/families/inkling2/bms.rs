//! Exact candidate owners for Inkling global pages. Local rings and FIR state
//! retain their original allocation/mark contracts; this is not yet a serving
//! layout, since the native seal programs take two arrays rather than the
//! shared packed-list ABI.
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsLaunchRows, BmsMarkSegment, BmsSealList, BmsStaging, GqaBmsKvLayout};
use cuteafd_ffi::inkling2::records::BmsGeometry;

#[derive(Debug, Clone, Copy)]
pub struct BmsOwners {
    pub geometry: BmsGeometry,
    pub staging: BmsStaging,
    pub launch_rows: BmsLaunchRows,
    /// Number of positions in each of the native source and destination arrays.
    pub seal_entries: usize,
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
        let seal_entries = BmsSealList::new(slots, launch_rows.rows)?.entries;
        Ok(Self { geometry, staging, launch_rows, seal_entries })
    }

    /// All eight global pages on one rank for each physical page index.
    pub fn page_bytes(self) -> Result<usize> {
        self.geometry.page.stride().checked_mul(self.staging.layers).context("Inkling global page extent overflow")
    }

    /// Native staging-slot stride is in BF16 elements, including all layers in one request slot.
    pub fn staging_slot_stride(self) -> Result<i64> {
        Ok(i64::try_from(self.staging.slot_bytes()? / 2)?)
    }

    /// ABI consumes two i32 arrays, each bound at a 16-byte-aligned offset
    /// within one stream-ordered seal-list upload.
    pub fn seal_array_bytes(self) -> Result<usize> {
        self.seal_entries.div_ceil(4).checked_mul(16).context("Inkling seal array extent overflow")
    }

    pub fn seal_list_bytes(self) -> Result<usize> {
        self.seal_array_bytes()?.checked_mul(2).context("Inkling seal list overflow")
    }

    pub fn mark(self) -> BmsMarkSegment { self.staging.mark_segment() }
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
            assert_eq!(owners.seal_entries, 67);
            assert_eq!(owners.seal_array_bytes()?, 272);
            assert_eq!(owners.seal_list_bytes()?, 544);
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
        // Both array bases stay aligned even when the list entry count is odd.
        assert_eq!(owners.seal_entries,5);
        assert_eq!(owners.seal_array_bytes()?,32);
        assert_eq!(owners.seal_list_bytes()?,64);
        Ok(())
    }
}
