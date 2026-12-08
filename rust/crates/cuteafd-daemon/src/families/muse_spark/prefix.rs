//! Muse Spark as a prefix-cache family (`cuteafd_engine::prefix`).
//!
//! Paged state: the full (NoPE) layers' K|V records, 64 rows per page; one
//! page index spans every full layer (on each GPU its own KV heads). Full
//! pages are shared by reference (every sequence appends past its own
//! length), so only a partial tail page is copied.
//!
//! Mark: the sliding layers keep an append ring per sequence (`window + 64`
//! rows, `cache::swa_ring`); a sequence continuing at `P` reads ring rows
//! `P - window .. P`, so a mark keeps each sliding layer's visible window in
//! position order (`MuseStateLayout::capture`), and a restore puts the rows
//! back into the same ring slots a prefill to `P` writes
//! (`MuseStateLayout::restore`; its host model proves restore == fresh
//! prefill on the visible window). Restores are exact (`ReuseRule::EXACT`).
//! The ring holds exactly the window plus one rollback step, so a mark is
//! taken at the committed frontier (`capture_reach` 0).
//!
//! Every copy runs on the prefix copy stream of its rank, fenced against that
//! rank's engine stream.
use super::engine::RankResources;
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::memory::Tag;
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PrefixFamily, ReuseRule, TailCopy};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader::families::muse_spark::{cache::{MuseCacheLayout, MuseStateLayout, StateAt, PAGE_ROWS},
    MuseAttention, MuseSparkConfig};
use std::rc::Rc;

/// A sequence's placement: its slot (rings), pages and committed length.
#[derive(Debug, Clone, Default)]
pub(crate) struct Placement {
    pub slot: usize,
    pub pages: Vec<u32>,
    pub len: usize,
    pub media: Option<cuteafd_engine::media::RequestMedia>,
}

impl Placement {
    fn extend_pages(&mut self, pages: &[u32]) { self.pages.extend_from_slice(pages); }
}

impl crate::shared::qwen::scheduler::Placement for Placement {
    fn len(&self) -> usize { self.len }
    fn set_len(&mut self, len: usize) { self.len = len; }
    fn units(&self) -> &[u32] { &self.pages }
    fn slot(&self) -> i32 { self.slot as i32 }
    fn spans(&self) -> &[cuteafd_core::MediaSpan] { self.media.as_ref().map_or(&[], |media| media.spans()) }
}

/// Bytes of one mark summed over the coordinator ranks (each keeps its KV heads).
pub(crate) fn mark_bytes(cfg: &MuseSparkConfig, ranks: usize) -> Result<usize> {
    mark_bytes_with_sliding_format(cfg, ranks, cuteafd_loader::families::muse_spark::cache::DEFAULT_KV)
}

pub(crate) fn mark_bytes_with_format(cfg: &MuseSparkConfig, ranks: usize,
    format: cuteafd_core::GqaRowKvLayout) -> Result<usize> {
    let cache = MuseCacheLayout::with_format(cfg, ranks, format)?;
    Ok(usize::try_from(MuseStateLayout::new(cfg, &cache, 1)?.mark_bytes())? * ranks)
}

pub(crate) fn mark_bytes_with_sliding_format(cfg: &MuseSparkConfig, ranks: usize,
    format: cuteafd_core::GqaRowServingLayout) -> Result<usize> {
    let cache = MuseCacheLayout::with_formats(cfg, ranks, format, format)?;
    Ok(usize::try_from(MuseStateLayout::new(cfg, &cache, 1)?.mark_bytes())? * ranks)
}

pub(crate) struct MusePrefix<'r, 'a> {
    library: &'a cuteafd_ffi::NativeLibrary,
    ranks: &'r [RankResources<'a>],
    states: Vec<MuseStateLayout>,
    /// Per rank: the full layers' record pools and the record bytes.
    full: Vec<(usize, CuteafdDeviceBuffer, usize)>,
    arenas: Vec<Rc<Allocation<'a>>>,
    slots: usize,
    pages: usize,
    copies: crate::shared::prefix::PrefixCopies<'a>,
    identity: cuteafd_core::PrefixIdentity,
}

fn view(buffer: CuteafdDeviceBuffer, offset: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> {
    crate::shared::prefix::view(buffer, offset, bytes)
}

impl<'r, 'a> MusePrefix<'r, 'a> {
    /// Checked logical byte request passed to `Allocation::dmabuf_exportable` for one rank's
    /// mark arena (matches loader admission's `checked_mul` + 256 B floor).
    pub(crate) fn arena_logical_bytes(slots: usize, mark: usize) -> Result<usize> {
        if slots == 0 {
            return Ok(0);
        }
        Ok(slots
            .checked_mul(mark)
            .context("Muse mark arena size overflow")?
            .max(256))
    }

    /// Physical raw device allocation bytes for one rank's `Allocation::dmabuf_exportable` mark
    /// arena on a `<= 4 KiB`-page coordinator host (delegates to the same
    /// `shared::memory::dmabuf_raw_bytes` helper used by `Allocation::dmabuf_exportable`).
    #[cfg(test)]
    pub(crate) fn arena_physical_bytes(slots: usize, mark: usize) -> Result<usize> {
        if slots == 0 {
            return Ok(0);
        }
        let logical = Self::arena_logical_bytes(slots, mark)?;
        crate::shared::memory::dmabuf_raw_bytes(logical)
            .context("Muse mark arena dma-buf size overflow")
    }

    /// `slots`: device mark slots (the shared prefix rule; admission charges
    /// `dmabuf_overalloc_bytes((slots * mark).max(256), REMOTE_ARENA_DMABUF_ALIGN)` per GPU);
    /// `sequences`: the ring slots; `pages`: the pool.
    pub(crate) fn new(cfg: &MuseSparkConfig, ranks: &'r [RankResources<'a>], streams: &[*mut std::ffi::c_void],
        sequences: u64, pages: usize, slots: usize) -> Result<Self> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("prefix");
        ensure!(!ranks.is_empty() && streams.len() == ranks.len(), "Muse prefix ranks and streams");
        let library = ranks[0].device.library;
        let (full_format, sliding_format) = (ranks[0].kv.full_format, ranks[0].kv.sliding_format);
        ensure!(ranks.iter().all(|rank| rank.kv.full_format == full_format
            && rank.kv.sliding_format == sliding_format), "Muse prefix KV formats differ");
        let cache = MuseCacheLayout::with_formats(cfg, ranks.len(), full_format, sliding_format)?;
        let state = MuseStateLayout::new(cfg, &cache, sequences)?;
        let record = usize::try_from(cache.record_bytes)?;
        let mut full = Vec::new();
        for (rank, resources) in ranks.iter().enumerate() {
            for (layer, kind) in cfg.attention.iter().enumerate() {
                if *kind == MuseAttention::Full {
                    if let super::device::LayerKv::Paged { cache } = resources.kv.layers[layer] { full.push((rank, cache, record)); }
                }
            }
        }
        let mark = usize::try_from(state.mark_bytes())?;
        let arenas = if slots > 0 {
            let logical = Self::arena_logical_bytes(slots, mark)?;
            ranks.iter().map(|r| Allocation::dmabuf_exportable(Device { library, id: r.device.id },
                logical, Tag::prefix("muse/prefix-marks")).map(Rc::new))
                .collect::<Result<Vec<_>>>()?
        } else { Vec::new() };
        let copies = crate::shared::prefix::PrefixCopies::new(library, ranks.iter().zip(streams).map(|(r, &stream)|
            Ok(vec![crate::shared::prefix::Reader { device: r.device.id, stream }])).collect::<Result<_>>()?)?;
        Ok(Self { library, ranks, states: vec![state; ranks.len()], full, arenas, slots, pages, copies,
            identity: cache.prefix_identity(cfg) })
    }

    /// Mark copies of `placement` at `len` into or out of `slot`, on every rank.
    fn move_mark(&self, slot: MarkSlot, placement: &Placement, len: usize, capture: bool) -> Result<()> {
        ensure!(!self.arenas.is_empty() && (slot.0 as usize) < self.slots, "Muse mark slot {} of {}", slot.0, self.slots);
        let mut copies = Vec::new();
        for (rank, state) in self.states.iter().enumerate() {
            let plan = if capture { state.capture(placement.slot as u64, len as u64, slot.0 as u64)? }
                else { state.restore(placement.slot as u64, len as u64, slot.0 as u64)? };
            let (rings, arena) = (self.ranks[rank].kv.rings.buffer, self.arenas[rank].buffer);
            let at = |place: StateAt, bytes: u64| -> Result<CuteafdDeviceBuffer> {
                match place {
                    StateAt::Ring(offset) => view(rings, usize::try_from(offset)?, usize::try_from(bytes)?),
                    StateAt::Mark(offset) => view(arena, usize::try_from(offset)?, usize::try_from(bytes)?),
                }
            };
            for copy in plan { copies.push((rank, at(copy.destination, copy.bytes)?, at(copy.source, copy.bytes)?)); }
        }
        // SAFETY: every view lies inside a live allocation of its rank; the cache drains
        // the copy streams before it hands any of that storage to someone else.
        unsafe { self.copies.copy_d2d(&copies) }
    }

    pub(crate) fn slots(&self) -> usize { if self.arenas.is_empty() { 0 } else { self.slots } }

    pub(crate) fn page_bytes(&self) -> usize { self.full.iter().map(|(_, _, record)| PAGE_ROWS as usize * record).sum() }

    /// Stable allocations the host snapshot tier may copy: every rank's record
    /// pool and mark arena.
    pub(crate) fn snapshot_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.ranks.iter().map(|rank| Rc::clone(&rank.kv.pool)).chain(self.arenas.iter().cloned()).collect()
    }
}

impl PrefixFamily for MusePrefix<'_, '_> {
    type Placement = Placement;

    fn record_format(&self) -> cuteafd_core::PrefixIdentity { self.identity }

    fn layout(&self) -> FamilyLayout {
        FamilyLayout { page_rows: PAGE_ROWS as usize, pages: self.pages, page_bytes: self.page_bytes(),
            mark_bytes: self.states.iter().map(|s| s.mark_bytes() as usize).sum(), draft_bytes: 0,
            rule: ReuseRule::EXACT, mark_store: MarkStore::Arena, page_owners: Default::default(), draft_page_bytes: 0 }
    }

    fn capture_reach(&self) -> usize { 0 }

    fn pages<'p>(&self, placement: &'p Placement) -> &'p [u32] { &placement.pages }

    fn extend_pages(&self, placement: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        // Each rank rebuilds its full-attention page table before the next step.
        // SWA and DFlash2 use fixed per-slot rings, not reservation-sized pages.
        placement.extend_pages(pages);
        Ok(())
    }

    fn commit_point(&self, placement: &Placement) -> usize { placement.len }

    fn capture(&self, slot: MarkSlot, placement: &Placement, len: usize) -> Result<(), BoxError> {
        if len != placement.len {
            return Err(format!("Muse marks are taken at the committed frontier {}, not {len}", placement.len).into());
        }
        Ok(self.move_mark(slot, placement, len, true)?)
    }

    fn restore(&self, mark: Option<MarkSlot>, placement: &mut Placement, len: usize) -> Result<(), BoxError> {
        if len.div_ceil(PAGE_ROWS as usize) > placement.pages.len() {
            return Err(format!("restore of {len} rows into {} pages", placement.pages.len()).into());
        }
        match mark {
            Some(slot) => self.move_mark(slot, placement, len, false)?,
            None if len == 0 => {}
            None => return Err("Muse restores exact snapshots with their positional mark".into()),
        }
        placement.len = len;
        Ok(())
    }

    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        let page = PAGE_ROWS as usize;
        let copies = self.full.iter().map(|&(rank, buffer, record)| Ok((rank,
            view(buffer, copy.to as usize * page * record, copy.rows * record)?,
            view(buffer, copy.from as usize * page * record, copy.rows * record)?))).collect::<Result<Vec<_>>>()?;
        // SAFETY: as `move_mark`.
        Ok(unsafe { self.copies.copy_d2d(&copies) }?)
    }

    fn drain(&self) -> Result<(), BoxError> { Ok(self.copies.drain()?) }

    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        self.full.iter().map(|&(_, buffer, record)| {
            let bytes = PAGE_ROWS as usize * record;
            DeviceRange { addr: buffer.ptr as u64 + (page as usize * bytes) as u64, bytes }
        }).collect()
    }

    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
        self.arenas.iter().zip(&self.states).map(|(arena, state)| {
            let bytes = state.mark_bytes() as usize;
            DeviceRange { addr: arena.buffer.ptr as u64 + (slot.0 as usize * bytes) as u64, bytes }
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::kv_reserve::{Reserve, Reserving};
    use cuteafd_engine::{prefix::{PrefixCache, PrefixConfig}, reserve::{Lease, ReserveConfig}};
    use cuteafd_hostcache::copy::StubCopyEngine;

    /// CPU adapter over the live placement's page growth; device metadata is rebuilt
    /// with the production StepMetadata below, without constructing CUDA owners.
    struct Paged;
    impl PrefixFamily for Paged {
        type Placement = Placement;
        fn layout(&self) -> FamilyLayout {
            FamilyLayout { page_rows: PAGE_ROWS as usize, pages: 84, page_bytes: 64, mark_bytes: 0,
                draft_bytes: 0, rule: ReuseRule::EXACT, mark_store: MarkStore::Arena, page_owners: Default::default(), draft_page_bytes: 0 }
        }
        fn pages<'p>(&self, p: &'p Placement) -> &'p [u32] { &p.pages }
        fn extend_pages(&self, p: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
            p.extend_pages(pages);
            Ok(())
        }
        fn commit_point(&self, p: &Placement) -> usize { p.len }
        fn capture(&self, _: MarkSlot, _: &Placement, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn restore(&self, _: Option<MarkSlot>, _: &mut Placement, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
        fn drain(&self) -> Result<(), BoxError> { Ok(()) }
        fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
        fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
    }

    struct Request { placement: Placement, lease: Lease, produced: usize, initial_rows: usize }
    impl Reserving for Request {
        type Placement = Placement;
        fn lease(&self) -> &Lease { &self.lease }
        fn committed(&self) -> usize { self.placement.len }
        fn produced(&self) -> usize { self.produced }
        fn placement(&self) -> &Placement { &self.placement }
        fn placement_mut(&mut self) -> &mut Placement { &mut self.placement }
        fn closed(&self) -> bool { false }
    }

    #[test]
    fn reservation_top_up_writes_full_and_sliding_layers_then_stalls_and_resumes() -> Result<()> {
        use super::super::step::{StepMetadata, StepSequence};
        let cfg = MuseSparkConfig::from_hf(&cuteafd_loader::plan::testing::muse_spark_config())?;
        assert!(cfg.attention.contains(&MuseAttention::Full) && cfg.attention.contains(&MuseAttention::Sliding));
        let ring = cuteafd_loader::families::muse_spark::cache::swa_ring(&cfg)?.rows as usize;
        let family = Paged;
        let mut cache = PrefixCache::<StubCopyEngine>::new(family.layout(), PrefixConfig {
            entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 64 }, None)?;
        let mut reserve = Reserve::new(ReserveConfig::new(640, 0, -1, 1 << 20)?, PAGE_ROWS as usize);
        let (mut active, mut stalled) = (Vec::<Request>::new(), Vec::<Request>::new());
        for slot in 0..3 {
            let lease = reserve.lease(64, 3000, 4, Reserve::limit(&cache, &family, 1 << 20))?;
            let rows = reserve.admit(&cache, &family, &active, &stalled, &[], &lease).unwrap();
            let placement = cache.admit_cold(&family, 64, rows, |pages| Placement { slot, pages, len: 64, media: None })?.placement;
            let initial_rows = placement.pages.len() * PAGE_ROWS as usize;
            active.push(Request { placement, lease, produced: 1, initial_rows });
        }
        let mut full = vec![vec![usize::MAX; 84 * PAGE_ROWS as usize]; 2];
        let mut sliding = vec![vec![usize::MAX; 3 * ring]; 2];
        let (mut saw_stall, mut saw_resume, mut wrote_past_end) = (false, false, false);
        let mut waited = std::collections::HashSet::new();
        for _ in 0..4000 {
            reserve.round(&mut cache, &family, &mut active, &mut stalled, &[], |_, _| panic!("no early end"))?;
            for request in &stalled { waited.insert(request.placement.slot); }
            saw_stall |= !stalled.is_empty();
            for request in &mut active {
                saw_resume |= waited.contains(&request.placement.slot);
                let p = &request.placement;
                let meta = StepMetadata::build(&[StepSequence { slot: p.slot, start: p.len, rows: 4,
                    pages: &p.pages }], ring, 3, 64, false)?;
                // Both TP2 ranks receive the rebuilt tables and write the new pages;
                // SWA remains a fixed ring even once generation wraps its window.
                for rank in 0..2 {
                    for row in 0..4 {
                        let position = meta.positions[row] as usize;
                        let page_slot = meta.page_slots[row] as usize;
                        let ring_slot = meta.ring_slots[row] as usize;
                        full[rank][page_slot] = position;
                        sliding[rank][ring_slot] = position;
                        let key_slot = meta.page_table[row * meta.table_stride + position / PAGE_ROWS as usize]
                            as usize * PAGE_ROWS as usize + position % PAGE_ROWS as usize;
                        assert_eq!(full[rank][key_slot], position);
                        assert_eq!(sliding[rank][p.slot * ring + position % ring], position);
                        wrote_past_end |= position >= request.initial_rows;
                    }
                }
                request.placement.len += 4;
                request.produced += 4;
            }
            let (done, running): (Vec<_>, Vec<_>) = active.drain(..)
                .partition(|request| request.placement.len >= request.lease.end());
            active = running;
            for request in done { cache.release(&family, &request.placement.pages)?; }
            if active.is_empty() && stalled.is_empty() { break; }
        }
        assert!(active.is_empty() && stalled.is_empty());
        assert!(wrote_past_end && saw_stall && saw_resume);
        assert!(reserve.stats().top_ups > 0 && reserve.stats().stalls > 0);
        assert_eq!(cache.pool().free(), 84);
        Ok(())
    }

    /// Each rank's logical mark matches `total_mark_bytes / ranks`, and `MusePrefix`'s
    /// dma-buf exportable mark arena sizing (`shared::memory::dmabuf_raw_bytes`, called directly
    /// by `Allocation::dmabuf_exportable`) matches loader admission's `mark_arena_bytes`
    /// byte-for-byte (including zero slots, tiny `< 256` B floor, and overflow refusal).
    ///
    /// Requires a `<= 4 KiB`-page coordinator host (`dmabuf_export_align` fails closed on `> 4 KiB`
    /// kernels).
    #[test]
    fn mark_arena_equals_the_charge() -> anyhow::Result<()> {
        use cuteafd_loader::families::muse_spark::{cache::{MuseCacheLayout, MuseStateLayout}, MuseSparkConfig};
        use cuteafd_loader::placement::families::muse_spark as muse_admission;
        use cuteafd_core::GqaRowServingLayout::{Bf16, Fp8, I8};
        let mut cfg = MuseSparkConfig::from_hf(&cuteafd_loader::plan::testing::muse_spark_config())?;
        for (heads, formats) in [(cfg.kv_heads, &[Bf16, Fp8, I8][..]), (6, &[I8][..])] {
            cfg.kv_heads = heads;
            for ranks in [1, 2] {
                for &format in formats {
                    let cache = MuseCacheLayout::with_formats(&cfg, ranks, format, format)?;
                    let state = MuseStateLayout::new(&cfg, &cache, 1)?;
                    let aggregate = muse_admission::total_mark_bytes(&cfg, ranks, format);
                    assert_eq!(state.mark_bytes() * ranks as u64, aggregate, "{ranks} ranks, {heads} heads, {format:?}");
                    assert_eq!(super::mark_bytes_with_sliding_format(&cfg, ranks, format)? as u64, aggregate);
                    for slots in [0usize, 1, 3] {
                        let daemon_physical = MusePrefix::arena_physical_bytes(slots, usize::try_from(state.mark_bytes())?)? as u64;
                        let admission_charge = muse_admission::mark_arena_bytes(state.mark_bytes(), slots as u64)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                        assert_eq!(
                            daemon_physical, admission_charge,
                            "{ranks} ranks, {heads} heads, {format:?}, {slots} slots: daemon physical != admission charge"
                        );
                    }
                }
            }
        }
        // Tiny < 256 B geometry applies the exact same 256 B floor on both sides.
        assert_eq!(
            MusePrefix::arena_physical_bytes(1, 32)? as u64,
            muse_admission::mark_arena_bytes(32, 1).map_err(|e| anyhow::anyhow!("{e}"))?
        );
        // Overflow refuses cleanly on both daemon and loader admission paths.
        assert!(MusePrefix::arena_logical_bytes(usize::MAX, 2).is_err());
        assert!(MusePrefix::arena_physical_bytes(usize::MAX, 2).is_err());
        assert!(muse_admission::mark_arena_bytes(u64::MAX, 2).is_err());
        // Three FP8 heads on a rank lack the required 16-byte record alignment.
        let error = MuseCacheLayout::with_formats(&cfg, 2, Fp8, Fp8).unwrap_err();
        assert!(error.to_string().contains("16-byte aligned"));
        Ok(())
    }
}
