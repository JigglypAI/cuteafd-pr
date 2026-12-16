//! Takes up one GPU's memory so that the next graph capture really runs out of it.
//! For ignored hardware tests that hold the whole card: every other user of it would run out too.

use crate::shared::memory::{device::{Allocation, Device, Stream}, TEST};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{is_gpu_memory_refusal, F32Add};
use std::ffi::c_void;

#[cfg(test)]
mod gpu_tests;

/// This process uses less, so more in use means that someone else is on the card.
const IN_USE: usize = 2 << 30;
const BLOCK: usize = 1 << 30;
/// cudaMalloc takes smaller requests from slabs of 2 MiB, so nothing is gained below this.
const SMALLEST_BLOCK: usize = 1 << 20;
/// The driver keeps graph memory in pools of its own. Large graphs take what is left there,
/// then graphs just above the size that a cache refuses take the rest.
const GRAPH_NODES: [usize; 2] = [256, 3];
const MOST_GRAPHS: usize = 20_000;
const VALUES: usize = 256;

/// A GPU with no memory left for the smallest graph a cache keeps. Dropping it, also while a
/// failing test unwinds, frees everything it took.
pub struct ExhaustedGpu<'a> {
    graphs: Vec<Graph<'a>>,
    blocks: Vec<Allocation<'a>>,
    stream: Stream<'a>,
    operands: [Allocation<'a>; 3],
}

/// A graph that only occupies memory and never runs.
struct Graph<'a> { device: Device<'a>, raw: *mut c_void }

impl Drop for Graph<'_> {
    fn drop(&mut self) {
        // SAFETY: this value alone owns the graph, and it never launched.
        if let Err(error) = self.device.run(|| unsafe { self.device.library.cuda_graph_exec_destroy(self.raw) }) {
            tracing::error!(%error, "destroying a memory-filling graph");
        }
    }
}

impl<'a> ExhaustedGpu<'a> {
    pub fn fill(device: Device<'a>) -> Result<Self> {
        ensure!(cfg!(target_arch = "x86_64"), "a Spark's GPU memory is its host's memory: filling it would starve the host");
        let (free, total) = device.run(|| device.library.cuda_physical_memory_info())?;
        ensure!(total - free <= IN_USE, "GPU {} is in use: {} MiB are taken", device.id, (total - free) >> 20);
        let allocate = |bytes| Allocation::new(device, bytes, TEST);
        let operands = [allocate(VALUES * 4)?, allocate(VALUES * 4)?, allocate(VALUES * 4)?];
        let mut full = Self { graphs: Vec::new(), blocks: Vec::new(), stream: Stream::new(device)?, operands };
        let add = device.library.f32_add()?;
        // Load the kernel and prove that it runs, before there is no memory for either.
        device.run(|| full.enqueue(&add))?;
        full.stream.drain()?;

        let (mut bytes, mut taken) = (BLOCK, 0);
        while bytes >= SMALLEST_BLOCK {
            match allocate(bytes) {
                Ok(block) => { full.blocks.push(block); taken += bytes; }
                Err(error) if is_gpu_memory_refusal(&error) => bytes /= 2,
                Err(error) => return Err(error),
            }
            // A driver that moves GPU memory to the host, as under WSL, never refuses.
            ensure!(taken <= free, "GPU {} gave more memory than it had free, so it cannot be filled", device.id);
        }
        for nodes in GRAPH_NODES {
            while let Some(graph) = full.graph(&add, nodes)? {
                full.graphs.push(graph);
                ensure!(full.graphs.len() < MOST_GRAPHS, "GPU {} still has room after {MOST_GRAPHS} graphs", device.id);
            }
        }
        println!("GPU {}: filled {} MiB in {} blocks and {} graphs", device.id, taken >> 20,
            full.blocks.len(), full.graphs.len());
        Ok(full)
    }

    fn enqueue(&self, add: &F32Add) -> Result<()> {
        let [a, b, out] = &self.operands;
        // SAFETY: the operands are distinct, on this stream's device, and outlive it and every graph.
        unsafe { add.launch(a.buffer, b.buffer, out.buffer, VALUES, self.stream.raw) }
    }

    /// One more graph, or `None` when the GPU has no memory for it.
    fn graph(&self, add: &F32Add, nodes: usize) -> Result<Option<Graph<'a>>> {
        let device = self.stream.device;
        device.run(|| {
            // SAFETY: this value owns the stream, and the capture ends below on every path.
            let built = unsafe { device.library.cuda_graph_begin_capture(self.stream.raw) }.and_then(|()| {
                let recorded = (0..nodes).try_for_each(|_| self.enqueue(add));
                // SAFETY: this capture began above, and its operands outlive the graph.
                let source = unsafe { device.library.cuda_graph_capture_source(self.stream.raw) };
                recorded?;
                source?.instantiate(self.stream.raw)
            });
            match built {
                Ok(raw) => Ok(Some(Graph { device, raw })),
                Err(error) if is_gpu_memory_refusal(&error) => {
                    // SAFETY: the stream is live on the current device.
                    ensure!(unsafe { device.library.cuda_graph_capture_stopped(self.stream.raw)? },
                        "the stream still records after a refused graph");
                    Ok(None)
                }
                Err(error) => Err(error.context("filling GPU memory with graphs")),
            }
        }).with_context(|| format!("GPU {}, {nodes} nodes", device.id))
    }
}
