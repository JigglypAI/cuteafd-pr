//! Coordinator half of the reply-reference transform (RFC #573 R5 section 5a; contracts C5, C7).
//!
//! The Spark ranks' directions live in one pinned, device-mapped, rank-major host table
//! `[ranks][layers][256][8192]` BF16 (read once at startup). For each referenced unit the
//! staging gather copies the directions of the experts the unit routes to into the staging slot
//! of the unit's transport return slot, `staging[slot][256][ranks][8192]`, which the referenced
//! combine reads. Order for (layer, unit in return slot `s`):
//!
//! 1. `route_ready` is recorded on the lane right after RouteQuant (before the send);
//! 2. the non-blocking send picks `s` (`Sent::slot`, the transport's authority);
//! 3. on the side stream: wait `route_ready`, wait `combine_done[s]` (the slot's previous
//!    generation), gather the **live** rows' experts into `staging[s]`, record `gather_done[s]`;
//! 4. the lane waits `gather_done[s]` before the referenced combine, then records
//!    `combine_done[s]` after it.
//!
//! The side stream never waits on the send's stream, so the copy overlaps the Spark wave. A
//! combine whose copy is late waits; it never skips (a skip is wrong output). The executor never
//! has more than `waves` units in flight, the bound the Exchange's own slot tables rely on.
use crate::shared::memory::{
    device::{Allocation, Device, Event, Stream},
    Tag,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    ergo::{ReplyRefGather, ReplyRefGatherBatch, EXPERTS, HIDDEN},
    programs::Programs,
    CuteafdDeviceBuffer as Buffer,
};
use std::ffi::c_void;

/// CTAs of the staging gather: mapped-host Gen5 reads saturate near 32-64 blocks.
const GATHER_CTAS: usize = 32;

/// Ledger owner of the staging slots on the intake-home GPU.
pub(crate) const STAGING_OWNER: &str = "reply-ref/staging";

/// Staging bytes for `waves` return slots and `ranks` Spark ranks (the planner's charge).
pub(crate) const fn staging_bytes(waves: usize, ranks: usize) -> usize {
    waves * EXPERTS * ranks * HIDDEN * 2
}

/// The host table index of routed `layer` (the Spark-served suffix starts at `first_served`).
fn table_layer(layer: usize, first_served: usize, layers: usize) -> Result<usize> {
    layer.checked_sub(first_served).filter(|&i| i < layers)
        .with_context(|| format!("layer {layer} is not Spark-served in the reply-ref table"))
}

pub(crate) struct ReplyRefCombine<'a> {
    device: Device<'a>,
    gather: ReplyRefGather<'a>,
    host: Buffer,
    /// The pinned mapped host table (`reply-ref/q-host`) behind `host`.
    _table: crate::shared::remote_arena_session::ReplyRefHostTable<'a>,
    staging: Allocation<'a>,
    side: Stream<'a>,
    route_ready: Event<'a>,
    gather_done: Vec<Event<'a>>,
    combine_done: Vec<Event<'a>>,
    ranks: usize,
    first_served: usize,
    layers: usize,
}

impl<'a> ReplyRefCombine<'a> {
    /// `table` holds every rank's directions for the Spark-served routed layers
    /// `first_served..first_served + layers`.
    pub(crate) fn new(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        table: crate::shared::remote_arena_session::ReplyRefHostTable<'a>,
        ranks: usize,
        first_served: usize,
        layers: usize,
        waves: usize,
    ) -> Result<Self> {
        ensure!((1..=3).contains(&waves) && ranks > 0 && layers > 0 && table.ranks() == ranks,
            "reply-ref staging geometry invalid");
        let host = table.device_buffer();
        ensure!(host.bytes >= ReplyRefGather::host_bytes(ranks, layers)?, "reply-ref host table is short");
        let gather = device.run(|| ReplyRefGather::load(programs))?;
        let staging = Allocation::new(device, staging_bytes(waves, ranks), Tag::workspace(STAGING_OWNER))?;
        let events = |n: usize| (0..n).map(|_| Event::new(device)).collect::<Result<Vec<_>>>();
        Ok(Self {
            device,
            gather,
            host,
            _table: table,
            staging,
            side: Stream::new_named(device, "ergo-reply-ref-gather")?,
            route_ready: Event::new(device)?,
            gather_done: events(waves)?,
            combine_done: events(waves)?,
            ranks,
            first_served,
            layers,
        })
    }

    /// Startup (RFC #573 section 6): reads every Spark rank's derived table into the pinned
    /// host table on the intake-home device, checking each against the digest this coordinator
    /// predicts from its own view, then builds the staging. Any mismatch is fatal.
    pub(crate) fn open(
        library: &'a std::sync::Arc<cuteafd_ffi::NativeLibrary>,
        device: Device<'a>,
        programs: &'a Programs<'a>,
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        peers: &[std::net::SocketAddr],
        served: std::ops::Range<usize>,
        waves: usize,
    ) -> Result<Self> {
        use cuteafd_loader_ergo::families::ergo::reply_ref::predicted_digest;
        let world = peers.len();
        let layers: Vec<usize> = served.clone().collect();
        let codebook = view.exl3_codebook().map(|c| c.name.clone()).context("reply-ref needs the EXL3 codebook")?;
        let predicted = (0..world).map(|rank| predicted_digest(view, &codebook, rank, world, &layers))
            .collect::<Result<Vec<_>>>()?;
        let slice_bytes = layers.len() * EXPERTS * HIDDEN * 2;
        let started = std::time::Instant::now();
        let mut table = device.run(|| crate::shared::remote_arena_session::ReplyRefHostTable::allocate_for_peers(
            library, peers, slice_bytes))?;
        crate::shared::remote_arena_session::read_reply_ref_tables(peers, &mut table, &predicted)?;
        tracing::info!(ranks = world, layers = layers.len(), bytes = table.bytes(),
            seconds = started.elapsed().as_secs_f64(), "reply-ref tables read from the Sparks");
        Self::new(device, programs, table, world, served.start, layers.len(), waves)
    }

    fn slot_view(&self, slot: usize) -> Result<Buffer> {
        ensure!(slot < self.gather_done.len(), "reply-ref staging slot {slot} outside the admitted waves");
        let bytes = staging_bytes(1, self.ranks);
        let mut view = self.staging.buffer;
        view.ptr = unsafe { view.ptr.cast::<u8>().add(slot * bytes).cast() };
        view.bytes = bytes;
        Ok(view)
    }

    /// Waits for every gather on the side stream. Lanes only wait for a gather at its combine,
    /// so a unit that fails in between leaves one reading the route IDs and the host table and
    /// writing the staging. Drain the lanes first: the gathers wait on their events.
    pub(crate) fn drain(&self) -> Result<()> {
        self.side.drain()
    }

    /// Step 1: on the lane, right after RouteQuant and before the send.
    ///
    /// # Safety
    /// `lane` is the unit's live stream on this device.
    pub(crate) unsafe fn route_ready(&mut self, lane: *mut c_void) -> Result<()> {
        let library = self.device.library;
        self.device.run(|| unsafe { library.cuda_event_record(self.route_ready.raw, lane) })
    }

    /// Step 3: the gather into `staging[slot]` on the side stream, for the `live` rows of `ids`.
    ///
    /// # Safety
    /// `ids` stays unmodified until the lane's combine of this unit (the next RouteQuant into it
    /// is ordered after that combine).
    pub(crate) unsafe fn gather(&mut self, slot: usize, ids: Buffer, live: usize, layer: usize) -> Result<()> {
        let index = table_layer(layer, self.first_served, self.layers)?;
        ensure!(live > 0, "reply-ref gather needs live rows");
        let staging = self.slot_view(slot)?;
        let library = self.device.library;
        let side = self.side.raw;
        self.device.run(|| unsafe {
            library.cuda_stream_wait_event(side, self.route_ready.raw)?;
            library.cuda_stream_wait_event(side, self.combine_done[slot].raw)?;
            self.gather.launch(&ReplyRefGatherBatch {
                rows: live,
                ranks: self.ranks,
                layer: index,
                layers: self.layers,
                cta_limit: GATHER_CTAS,
                host: self.host,
                ids,
                staging,
            }, side)?;
            library.cuda_event_record(self.gather_done[slot].raw, side)
        })
    }

    /// Step 4a: the lane waits for `staging[slot]`; returns it for the referenced combine.
    ///
    /// # Safety
    /// `lane` is the combine's stream on this device.
    pub(crate) unsafe fn before_combine(&self, lane: *mut c_void, slot: usize) -> Result<Buffer> {
        let staging = self.slot_view(slot)?;
        let library = self.device.library;
        self.device.run(|| unsafe { library.cuda_stream_wait_event(lane, self.gather_done[slot].raw) })?;
        Ok(staging)
    }

    /// Step 4b: the slot's generation ends with its combine.
    ///
    /// # Safety
    /// `lane` is the stream the referenced combine was enqueued on.
    pub(crate) unsafe fn after_combine(&mut self, lane: *mut c_void, slot: usize) -> Result<()> {
        ensure!(slot < self.combine_done.len(), "reply-ref combine slot outside the admitted waves");
        let library = self.device.library;
        self.device.run(|| unsafe { library.cuda_event_record(self.combine_done[slot].raw, lane) })
    }
}

impl Drop for ReplyRefCombine<'_> {
    fn drop(&mut self) {
        // The table and the staging drop before the side stream's own drain.
        self.side.drain_or_abort("ergo reply-ref gather");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Review #3020 I2: a unit that fails between its gather and its combine leaves the gather on
    /// the side stream, which must finish before the host table and the staging are freed. And B1:
    /// a quarantined host table is never deregistered or freed.
    #[test]
    fn an_unwaited_gather_drains_before_its_buffers_are_freed() -> Result<()> {
        use cuteafd_ffi::{ergo::{MAX_ROWS, REPLY_REF_MAX_CTAS, REPLY_REF_MAX_RANKS, TOPK},
            native_library_lifetime_fixture::Fixture};
        use cuteafd_transport::remote_arena::{control::test_fabric::MockControlFabric, ReplyRefLanding};
        let names = |names: &[&str]| names.iter().map(|n| serde_json::json!({"name": n})).collect::<Vec<_>>();
        let scalars = ["rows", "ranks", "layer", "layers", "cta_limit"]
            .map(|n| serde_json::json!({"name": n, "type": "int32"}));
        let gather = serde_json::json!({"name": ReplyRefGather::PROGRAM, "op": "reply_ref_gather", "family": "ergo_tp",
            "params": {}, "pointers": names(&["host", "ids", "staging"]),
            "scalars": scalars,
            "geometry": {"width": HIDDEN, "topk": TOPK, "experts": EXPERTS, "max_rows": MAX_ROWS,
                "max_ranks": REPLY_REF_MAX_RANKS, "max_ctas": REPLY_REF_MAX_CTAS,
                "host_layout": "rank_major", "staging_layout": "expert_rank"},
            "scratch_bytes_at_capacity": {}, "capacity_rows": MAX_ROWS});
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        fixture.configure_memory(&library, 0, 8 << 30)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.register_programs(&library, std::slice::from_ref(&gather))?;
        fixture.accept_program_launches(&library)?;
        fixture.record_program_launches(&library)?;
        let programs = library.programs()?.with_manifest_value(serde_json::json!({"schema": 1, "programs": [gather]}))?;
        let device = Device { library: &library, id: 0 };
        let fabric = MockControlFabric::new();
        let (ranks, layers) = (2, 1);
        let table = || crate::shared::remote_arena_session::ReplyRefHostTable::for_tests(
            &library, fabric.initiator_driver(), ranks, ReplyRefGather::host_bytes(1, layers)?);

        let mut combine = ReplyRefCombine::new(device, &programs, table()?, ranks, 1, layers, 1)?;
        let lane = Stream::new(device)?;
        let ids = Allocation::new(device, 5 * TOPK * 4, Tag::workspace("ergo/test-ids"))?;
        // SAFETY: the lane and the IDs outlive the combine, whose drop drains the gather.
        unsafe {
            combine.route_ready(lane.raw)?;
            combine.gather(0, ids.buffer, 5, 1)?;
        }
        ensure!(fixture.program_launches(&library)?.len() == 1, "the gather launched");
        // The unit fails here: no lane ever waits for the gather.
        let before = fixture.events()?.len();
        drop(combine);
        let events = fixture.events()?.split_off(before);
        let at = |event: char| events.find(event).with_context(|| format!("no {event} in {events}"));
        ensure!(at('S')? < at('F')?, "the pinned host table was freed before the side stream drained: {events}");
        ensure!(fabric.live_local_mr_count() == 0);

        let before = fixture.events()?.len();
        let mut quarantined = table()?;
        quarantined.quarantine();
        drop(quarantined);
        ensure!(!fixture.events()?.split_off(before).contains('F') && fabric.live_local_mr_count() == 1,
            "a quarantined host table must stay allocated and registered");
        Ok(())
    }

    #[test]
    fn staging_matches_the_rfc_charges() {
        // TP6 with three waves: 72 MiB (RFC #573 section 6).
        assert_eq!(staging_bytes(3, 6), 72 << 20);
        assert_eq!(staging_bytes(3, 4), 48 << 20);
        assert_eq!(staging_bytes(3, 8), 96 << 20);
    }

    #[test]
    fn table_layers_are_the_spark_served_suffix() {
        // Ergo: layer 0 dense, 1..=onboarded on the RTX, the rest Spark-served.
        assert_eq!(table_layer(1, 1, 63).unwrap(), 0);
        assert_eq!(table_layer(63, 1, 63).unwrap(), 62);
        assert_eq!(table_layer(9, 9, 55).unwrap(), 0);
        assert!(table_layer(8, 9, 55).is_err(), "an onboarded layer has no directions");
        assert!(table_layer(64, 9, 55).is_err());
    }
}
