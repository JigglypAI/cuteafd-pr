//! Rank-local target decode sections on the shared bounded ARC controller.
//! Only persistent, already-uploaded operands may be captured; Spark and P2P
//! collectives, CPU metadata staging and prefix publication remain outside.
use crate::shared::{decode_graph::{self, device::{self, Basis, Cycle, Preference, Site},
    GraphBank, GraphOwner}, memory::device::Stream};
use anyhow::{ensure, Result};
use std::{cell::{Cell, RefCell}, collections::HashSet, rc::Rc};

const SITES: &decode_graph::sites::Table = &[
    ("ernie55_flash.target_section", decode_graph::sites::Scope::Local,
        "forward.rs: rank-local FFN route/land only; peer/Spark exchange, experts and commits stay eager"),
];
fn spans() -> bool {
    decode_graph::sites::spans(SITES, "ernie55_flash.target_section", false)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Section {
    FfnRoute,
    FfnLand,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub layer: usize,
    pub rows: usize,
    pub section: Section,
    pub slot: usize,
    pub flipped: bool,
}

pub(crate) struct TargetGraphs<'a> {
    bank: RefCell<GraphBank<Key, GraphOwner<'a, ()>>>,
    stream: Rc<Stream<'a>>,
    touched: RefCell<HashSet<Key>>,
    eager: RefCell<HashSet<Key>>,
    cycle: Cell<Cycle>,
    first_touch_pending: Cell<bool>,
    rank: usize,
}

impl<'a> TargetGraphs<'a> {
    pub fn new(stream: Rc<Stream<'a>>, rank: usize) -> Self {
        Self { bank: RefCell::new(GraphBank::with_family("ernie55_flash")),
            stream, touched: RefCell::new(HashSet::new()), eager: RefCell::new(HashSet::new()),
            cycle: Cell::new(Cycle::Other), first_touch_pending: Cell::new(false), rank }
    }

    pub fn attach(&self, policy: cuteafd_loader::placement::graph_reserve::Resolved) -> Result<()> {
        let d = self.stream.device;
        self.bank.borrow_mut().attach_device(d.library, d.id, policy.bytes, Site {
            name: "ernie55_flash.target_section", cycle: Cycle::Other,
            preference: Preference::Adaptive, bootstrap: 2 << 20, basis: Basis::Bytes,
            spans_devices: spans(),
        })?;
        device::set_reserve_policy(d.id, policy)
    }

    pub fn cycle(&self, cycle: Cycle) {
        self.cycle.set(cycle);
        self.bank.borrow_mut().cache_cycle(cycle);
    }
    pub fn first_touch_pending(&self) -> bool { self.first_touch_pending.get() }
    pub fn needs_boundary(&self) -> bool { self.bank.borrow().cache_needs_boundary() }
    pub fn observed(&self) { self.first_touch_pending.set(false); }
    pub fn tick(&self) { self.bank.borrow_mut().cache_tick(); }
    pub fn visit(&self, visit: &mut device::GraphVisitor<'_>) -> Result<()> {
        visit(self.stream.device.id, "ernie55_flash.target_section", spans(), &mut *self.bank.borrow_mut())
    }

    /// Enqueue one section against the admitted ARC controller. First touch
    /// is eager (modules and cuBLAS workspace are initialized before capture).
    ///
    /// # Safety
    /// The enclosing target owner pins all captured buffers until its graph
    /// owner drains and drops. Work enqueues only rank-local operations on the
    /// same stream, with identical pointer identity and scalar geometry for
    /// a given key. No host state or externally visible commit during capture.
    pub unsafe fn run(&self, key: Key, mut work: impl FnMut() -> Result<()>) -> Result<()> {
        // Prefill/teacher scoring use the same retained buffers but never
        // change the decode bank or its first-touch state.
        if !matches!(self.cycle.get(), Cycle::Decode | Cycle::Verify) { return work(); }
        ensure!(key.rows > 0 && key.rows <= 64 && key.layer <= 43 && key.slot == 0,
            "ERNIE graph section geometry");
        let stream = &self.stream;
        if !self.bank.borrow().cache_attached() || self.eager.borrow().contains(&key) {
            return work();
        }
        if self.touched.borrow_mut().insert(key) {
            self.first_touch_pending.set(true);
            return work();
        }
        let cached = self.bank.borrow_mut().cached_launch(&key).map(|g| g.raw);
        if let Some(raw) = cached {
            // SAFETY: caller retains persistent operand identity and stream.
            return stream.device.run(|| unsafe {
                decode_graph::launch(stream.device.library, raw, stream.raw, self.bank.borrow().launch_tally())
            });
        }
        let Some(mut ticket) = self.bank.borrow_mut().cache_ticket(&key, false, None) else {
            return work();
        };
        stream.device.run(|| {
            let lib = stream.device.library;
            // SAFETY: the caller guarantees a rank-local ordered section.
            if let Err(error) = unsafe { decode_graph::begin_capture(lib, stream.raw, &ticket) } {
                self.bank.borrow_mut().cache_ticket_failed(ticket, &error);
                return work();
            }
            let result = work();
            // End and inspect the source BEFORE a donor can be re-keyed.
            // SAFETY: this scope owns the capture on the retained stream.
            let source = unsafe { lib.cuda_graph_capture_source(stream.raw) };
            if let Err(error) = result {
                self.bank.borrow_mut().cache_ticket_failed(ticket, source.as_ref().err().unwrap_or(&error));
                return Err(error);
            }
            let captured = source.and_then(|source| {
                if source.spans_devices || source.inspection_error.is_some() {
                    self.eager.borrow_mut().insert(key);
                    anyhow::bail!("ERNIE graph must have inspected rank-local topology");
                }
                ticket.complete_source(lib, source, stream.raw)
            });
            let (raw, nodes, width, spans, inspection_error) = match captured {
                Ok(topology) => topology,
                Err(error) => {
                    self.bank.borrow_mut().cache_ticket_failed(ticket, &error);
                    return work();
                }
            };
            // SAFETY: containing target keeps captured allocations alive.
            let graph = unsafe { GraphOwner::new(lib, stream.device.id, raw, ())? };
            if nodes < 2 || spans || inspection_error.is_some() {
                self.eager.borrow_mut().insert(key);
                drop(graph);
                drop(ticket);
                return work();
            }
            self.bank.borrow().census_capture_key("target_section", self.rank as i32, None, &key, raw);
            self.bank.borrow_mut().cache_commit(key, graph, ticket, nodes as u64, width, spans);
            // SAFETY: the graph was admitted and retained with its live operands.
            unsafe { decode_graph::launch(lib, raw, stream.raw, self.bank.borrow().launch_tally()) }
        })
    }

    pub fn drain(&self) -> Result<()> {
        self.stream.drain()?;
        self.bank.borrow_mut().cache_clear_drained();
        Ok(())
    }
}

impl Drop for TargetGraphs<'_> {
    fn drop(&mut self) {
        decode_graph::fatal_drain(self.drain(), "ERNIE target graph owner teardown");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_site_is_rank_local_and_not_prewarmed() {
        decode_graph::sites::testing::assert_classified("ernie55_flash", SITES);
        assert!(!decode_graph::sites::testing::assert_off_transitions(SITES, "ernie55_flash.target_section", false));
    }

    #[test]
    fn graph_key_distinguishes_retained_operands() {
        let k = Key { layer: 5, rows: 7, section: Section::FfnRoute, slot: 0, flipped: true };
        let variants = [Key { layer: 6, ..k }, Key { rows: 8, ..k },
            Key { section: Section::FfnLand, ..k }, Key { slot: 1, ..k },
            Key { flipped: false, ..k }];
        assert!(variants.into_iter().all(|other| other != k));
        assert_eq!(HashSet::<Key>::from_iter(variants.into_iter().chain([k])).len(), 6);
    }
}
