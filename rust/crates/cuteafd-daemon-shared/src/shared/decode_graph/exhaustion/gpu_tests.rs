//! Real GPUs for #894: when the GPU has no memory for a capture, the step runs once without a
//! graph. Each test fills whole cards: hold their locks, and never run one under WSL.
use super::ExhaustedGpu;
use crate::shared::decode_graph::{capture, launch, GraphBank, GraphOwner};
use crate::shared::decode_graph::device::{observe_device, Basis, Cycle, Preference, Site};
use crate::shared::memory::{device::{Allocation, Device, Event, Stream}, TEST};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::{test_support::load_sealed_library, DeviceRowCopy, F32Add, NativeLibrary};

const VALUES: usize = 1024;
/// On each GPU. Even, so that the sums end where they began, and far more than a filling graph has.
const ADDITIONS: usize = 2048;
const RESERVE: u64 = 1 << 30;
/// Enough lookups for a key that ran out of memory: it runs without a graph for at most 256.
const COOLDOWN: usize = 300;

type Bank<'a> = GraphBank<u32, GraphOwner<'a, ()>>;

/// One GPU's part of the step.
struct Lane<'a> { stream: Stream<'a>, done: Event<'a>, values: [Allocation<'a>; 2], one: Allocation<'a> }

/// Adds one to every value `ADDITIONS` times on each GPU in turn, and returns the result to the
/// first GPU. The step changes its own input, so one that ran twice gives another output.
struct Step<'a> { add: F32Add<'a>, copy: Option<DeviceRowCopy<'a>>, lanes: Vec<Lane<'a>> }

impl Drop for Step<'_> {
    /// Either stream may still use the other GPU's buffers.
    fn drop(&mut self) { for lane in &self.lanes { lane.stream.drain_or_abort("exhaustion test step"); } }
}

impl<'a> Step<'a> {
    fn new(library: &'a NativeLibrary, gpus: i32) -> Result<Self> {
        let devices: Vec<_> = (0..gpus).map(|id| Device { library, id }).collect();
        // Streams and copies need each GPU's context, so bind them before any capture.
        for device in &devices {
            for peer in (0..gpus).filter(|&peer| peer != device.id) { device.run(|| library.cuda_enable_peer(peer))?; }
        }
        let mut copy = None;
        if gpus > 1 { for device in &devices { copy = Some(device.run(|| library.device_row_copy())?); } }
        let lanes = devices.into_iter().map(|device| {
            let allocate = || Allocation::new(device, VALUES * 4, TEST);
            let lane = Lane { stream: Stream::new(device)?, done: Event::new(device)?,
                values: [allocate()?, allocate()?], one: allocate()? };
            device.run(|| library.copy_h2d(lane.one.buffer, &bytes(|_| 1.0)))?;
            Ok(lane)
        }).collect::<Result<_>>()?;
        Ok(Self { add: library.f32_add()?, copy, lanes })
    }

    fn device(&self) -> Device<'a> { self.lanes[0].stream.device }
    fn input(&self) -> Vec<u8> { bytes(|index| index as f32) }
    fn expected(&self) -> Vec<u8> { bytes(|index| (index + ADDITIONS * self.lanes.len()) as f32) }

    /// Puts the input back. Every other buffer gets a pattern that no correct step leaves.
    fn reset(&self) -> Result<()> {
        for lane in &self.lanes {
            lane.stream.drain()?;
            lane.stream.device.run(|| lane.values.iter()
                .try_for_each(|values| lane.stream.device.library.copy_h2d(values.buffer, &bytes(|_| -7.0))))?;
        }
        self.device().run(|| self.device().library.copy_h2d(self.lanes[0].values[0].buffer, &self.input()))
    }

    fn output(&self) -> Result<Vec<u8>> {
        for lane in &self.lanes { lane.stream.drain()?; }
        let mut values = vec![0; VALUES * 4];
        self.lanes[0].stream.copy_d2h(&mut values, self.lanes[0].values[0].buffer)?;
        Ok(values)
    }

    fn enqueue(&mut self) -> Result<()> {
        for index in 0..self.lanes.len() {
            if index > 0 { self.hand_over(index - 1, index)?; }
            let lane = &self.lanes[index];
            lane.stream.device.run(|| (0..ADDITIONS).try_for_each(|turn| {
                let (from, to) = (&lane.values[turn % 2], &lane.values[1 - turn % 2]);
                // SAFETY: distinct live buffers on this stream's device, used by this stream alone here.
                unsafe { self.add.launch(from.buffer, lane.one.buffer, to.buffer, VALUES, lane.stream.raw) }
            }))?;
        }
        if self.lanes.len() > 1 { self.hand_over(self.lanes.len() - 1, 0)?; }
        Ok(())
    }

    /// Copies one GPU's values to the other, after the first GPU has finished with them.
    fn hand_over(&mut self, from: usize, to: usize) -> Result<()> {
        let producer = &mut self.lanes[from];
        producer.done.record(&producer.stream)?;
        let (producer, consumer) = (&self.lanes[from], &self.lanes[to]);
        let copy = self.copy.as_ref().context("a step on one GPU copies nothing")?;
        consumer.stream.device.run(|| {
            // SAFETY: live event, streams and buffers; the wait orders this copy after its producer.
            unsafe {
                consumer.stream.device.library.cuda_stream_wait_event(consumer.stream.raw, producer.done.raw)?;
                copy.launch(consumer.values[0].buffer, producer.values[0].buffer, VALUES * 4, consumer.stream.raw)
            }
        })
    }

    fn stopped(&self) -> Result<bool> {
        for lane in &self.lanes {
            let device = lane.stream.device;
            // SAFETY: a live stream on its own device.
            if !device.run(|| unsafe { device.library.cuda_graph_capture_stopped(lane.stream.raw) })? { return Ok(false); }
        }
        Ok(true)
    }

    /// Captures the step under `key` through production's ticket and capture, if the cache and
    /// the GPU allow it, and checks that the graph gives the step's output.
    fn captured(&mut self, bank: &mut Bank<'a>, key: u32) -> Result<bool> {
        let Some(mut ticket) = bank.cache_ticket(&key, false, None) else { return Ok(false) };
        self.reset()?;
        let (library, stream) = (self.device().library, self.lanes[0].stream.raw);
        // SAFETY: this step owns its streams, and its buffers outlive the bank.
        let graph = unsafe { capture(library, stream, &mut ticket, || self.enqueue()) }?;
        let Some((raw, nodes, width, spans, _)) = graph else { return Ok(false) };
        // SAFETY: the graph is new, and its buffers outlive the bank.
        let owner = unsafe { GraphOwner::new(library, 0, raw, ())? };
        bank.cache_commit(key, owner, ticket, nodes as u64, width, spans);
        assert_eq!(self.output()?, self.input(), "recording runs nothing");
        // SAFETY: the bank owns this graph, and `output` drains it.
        unsafe { launch(library, raw, stream, None)?; }
        assert_eq!(self.output()?, self.expected(), "graph {key} gives the step's output");
        Ok(true)
    }
}

fn bytes(value: impl Fn(usize) -> f32) -> Vec<u8> { (0..VALUES).flat_map(|index| value(index).to_le_bytes()).collect() }

fn native() -> Result<NativeLibrary> {
    let path = std::env::var_os("CUTEAFD_NATIVE_LIB").context("CUTEAFD_NATIVE_LIB is not set; this test needs a real GPU")?;
    let library = load_sealed_library(std::path::Path::new(&path))?;
    library.cuda_set_device(0).context("this test needs a CUDA GPU")?;
    Ok(library)
}

/// Runs out of memory on `victim` during a capture of `step`, then gives the memory back.
fn check<'a>(step: &mut Step<'a>, bank: &mut Bank<'a>, victim: i32, first_key: u32) -> Result<()> {
    let device = step.device();
    let library = device.library;
    step.reset()?;
    step.enqueue()?;
    assert_eq!(step.output()?, step.expected(), "the step without a graph");
    assert!(step.captured(bank, first_key)?, "a GPU with free memory captures this step");
    observe_device(library, 0)?;

    // The cache admits the capture while there is room, and then something else takes the memory.
    // With the memory gone first, the cache would not even try.
    let refused = first_key + 1;
    let mut ticket = bank.cache_ticket(&refused, false, None).context("the cache did not admit the capture")?;
    let full = ExhaustedGpu::fill(Device { library, id: victim })?;
    step.reset()?;
    let mut recordings = 0;
    // SAFETY: the step owns its streams, and its buffers outlive this call.
    let graph = unsafe { capture(library, step.lanes[0].stream.raw, &mut ticket, || {
        recordings += 1;
        step.enqueue()
    }) }.context("a capture without memory must leave a step without a graph")?;
    if let Some((raw, ..)) = graph {
        // SAFETY: this test alone owns the graph, and it never launched.
        unsafe { library.cuda_graph_exec_destroy(raw)?; }
        bail!("the capture found memory on a full GPU {victim}, so this run proves nothing");
    }
    drop(ticket);
    assert_eq!(recordings, 1, "the capture began and recorded the step");
    assert!(step.stopped()?, "no stream still records");
    assert_eq!(step.output()?, step.input(), "the refused capture ran nothing");
    step.enqueue().context("the step without a graph on a full GPU")?;
    assert_eq!(step.output()?, step.expected(), "the step ran exactly once");
    assert!(bank.cache_ticket(&refused, false, None).is_none(), "the refused key waits");

    drop(full);
    observe_device(library, 0)?;
    assert!(step.captured(bank, first_key + 2)?, "the next capture works once the memory is free");
    let mut lookups = 1;
    while !step.captured(bank, refused)? {
        lookups += 1;
        ensure!(lookups <= COOLDOWN, "the refused key was never captured again");
        observe_device(library, 0)?;
    }
    println!("PASS GPU {victim} full: refused, ran once without a graph, captured again after {lookups} lookups");
    Ok(())
}

fn exhaust_each(gpus: i32) -> Result<()> {
    let library = native()?;
    let mut step = Step::new(&library, gpus)?;
    // Declared after the step: its graphs are destroyed before the buffers that they use.
    let mut bank: Bank = GraphBank::new();
    bank.attach_device(&library, 0, RESERVE, Site { name: "exhaustion-gpu-test", cycle: Cycle::Decode,
        preference: Preference::Capture, bootstrap: 4 << 20, basis: Basis::Bytes, spans_devices: gpus > 1 })?;
    for victim in 0..gpus { check(&mut step, &mut bank, victim, 3 * victim as u32)?; }
    Ok(())
}

#[test]
#[ignore = "fills one whole CUDA GPU; requires CUTEAFD_NATIVE_LIB and the card's lock"]
fn a_capture_without_gpu_memory_runs_the_step_once_without_a_graph() -> Result<()> { exhaust_each(1) }

#[test]
#[ignore = "fills two whole CUDA GPUs in turn; requires CUTEAFD_NATIVE_LIB and both cards' locks"]
fn a_capture_across_two_gpus_survives_either_one_running_out_of_memory() -> Result<()> { exhaust_each(2) }

/// What `cuteafd_cuda_graph_capture_stopped` says about a real stream at each stage.
#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB and one CUDA GPU"]
fn the_capture_query_follows_a_real_stream() -> Result<()> {
    let library = native()?;
    let mut step = Step::new(&library, 1)?;
    let stream = step.lanes[0].stream.raw;
    step.reset()?;
    assert!(step.stopped()?, "before any capture");

    // SAFETY: this test owns the stream, and ends the capture below.
    unsafe { library.cuda_graph_begin_capture(stream)?; }
    assert!(!step.stopped()?, "an open capture still records");
    step.enqueue()?;
    // SAFETY: the capture began above, and its graph never runs.
    drop(unsafe { library.cuda_graph_capture_source(stream)? });
    assert!(step.stopped()?, "an ended capture");

    // SAFETY: as above.
    unsafe { library.cuda_graph_begin_capture(stream)?; }
    step.enqueue()?;
    // SAFETY: a live stream. CUDA refuses to wait for one that records, and invalidates its capture.
    let refused = unsafe { library.cuda_stream_synchronize(stream) };
    let open = step.stopped();
    // SAFETY: ends the invalid capture, so that the stream can drain on every path from here.
    let ended = unsafe { library.cuda_graph_capture_source(stream) }.map(drop);
    assert!(refused.is_err(), "a recording stream cannot be waited for");
    assert!(!open?, "an invalid capture has not stopped until it is ended");
    assert!(ended.is_err(), "an invalid capture gives no graph");
    assert!(step.stopped()?, "an invalid capture stops once it is ended");

    // Neither a recorded launch ran, nor does an old error reach the next one.
    assert_eq!(step.output()?, step.input(), "recording runs nothing");
    step.enqueue()?;
    assert_eq!(step.output()?, step.expected(), "the next launch runs");
    Ok(())
}
