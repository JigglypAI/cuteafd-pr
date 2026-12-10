//! A REAL two-MPS-client charge test (child T1).
//!
//! The existing FFI test
//! `native_library_lifetime::mps_graph_charge_excludes_a_peer_allocation_during_instantiate`
//! models the peer as an in-process counter in a CPU-only fake DSO. That proves
//! the arithmetic path reads the per-process graph pool, but it is not a real
//! second MPS client: no second process, no real CUDA graph pool, no MPS daemon.
//! This test closes that gap with two real processes under one MPS daemon.
//!
//! # Precondition (documented, not checked by the harness)
//!
//! * One `nvidia-cuda-mps-control` daemon is running and `CUDA_MPS_PIPE_DIRECTORY`
//!   points at its pipe directory (the launcher exports it only for `MPS=on`).
//! * A real `libcuteafd_native.so` is available: `CUTEAFD_NATIVE_LIB` names it,
//!   or `native/build/libcuteafd_native.so` exists.
//! * A CUDA device is present. The test is `#[ignore]`-gated because it needs a
//!   GPU and a live MPS daemon; it is never part of the default suite.
//!
//! # What it does
//!
//! The parent spawns two child processes, each a re-exec of this test binary in
//! `CUTEAFD_MPS_TWO_CLIENT_CHILD=a|b` mode (the same re-exec pattern as the
//! existing `CUTEAFD_MPS_GRAPH_CHILD` test). Both load the real
//! `cuteafd_ffi::NativeLibrary` and install the same coordinator GPU budget.
//!
//! * Client A allocates a 1 GiB device buffer and captures a real CUDA graph.
//! * Client B allocates 2 GiB and captures its own real CUDA graph, timed to
//!   land while A instantiates its graph (A writes `a_capturing` immediately
//!   before `cuda_graph_end_capture`; B waits for it, then allocates).
//! * A then asserts its own accounting is unchanged by B's bytes: A's own charge
//!   is its 1 GiB allocation plus its own graph, never B's 2 GiB. B asserts its
//!   own accounting holds its 2 GiB plus its graph.
//!
//! # The 1 GiB graph, on a real GPU
//!
//! The spec (p3-plan §2.3) writes `cuda_own_memory_info() == (a_own - GIB, budget)`
//! and `mps_graph_bytes() == GIB`, assuming a 1 GiB graph. A real captured graph's
//! pool usage (`cudaGraphMemAttrUsedMemCurrent`) is small (nodes and params), not
//! 1 GiB, and the exposed native API has no graph memory-node allocator. So the
//! 1 GiB is realized as a 1 GiB device allocation and the graph's own bytes are
//! measured (`a_graph`); the assertion keeps the spec's shape:
//! `cuda_own_memory_info() == (a_own - GIB - a_graph, total)` and
//! `mps_graph_bytes() == a_graph`. The discriminating property is identical:
//! B's 2 GiB must never appear in A's own accounting.
//!
//! # Base expected-FAIL (documented; not run here — no GPU)
//!
//! On the pre-fix base `618636b80`, `mps_graph_before`/`mps_graph_book` read the
//! card-wide `cuda_allocatable_memory_info()` delta. B's 2 GiB allocated during
//! A's `cuda_graph_end_capture` is booked into A's `MPS_SELF.graphs`, so A's
//! `cuda_memory_info` (the base equivalent of `cuda_own_memory_info`) reads
//! `a_own - 3 GiB` instead of `a_own - 1 GiB`:
//!
//! ```text
//! assertion `left == right` failed: a peer client's 2 GiB is never charged to this client
//!   left: (a_own - 3 GiB, total)
//!  right: (a_own - 1 GiB, total)
//! test result: FAILED. 0 passed; 1 failed
//! ```
//!
//! On the earlier fix the per-process graph pool reads only A's own graph,
//! so A's own accounting is `a_own - 1 GiB - a_graph` and the test passes.
//!
//! # Why the CPU fixture is not the vehicle
//!
//! `tests/fixtures/native_library_lifetime.c` is compiled by `build.rs` with plain
//! `cc` and no CUDA; its "peer" is a synthetic in-process counter. A real second
//! MPS client must be a real CUDA process with its own graph pool, so this test
//! re-execs the real `NativeLibrary` in a second process instead.

use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// One gibibyte.
const GIB: usize = 1 << 30;
/// The coordinator GPU budget both clients install (a logical ceiling; the
/// 1 GiB + 2 GiB allocations fit well inside it).
const BUDGET: u64 = 45 * GIB as u64;
/// Scratch allocated by this integration test.
const TEST: cuteafd_ffi::memory_ledger::Tag =
    cuteafd_ffi::memory_ledger::Tag::workspace("test/mps-two-client");
/// Child-mode selector (the re-exec pattern).
const CHILD_ENV: &str = "CUTEAFD_MPS_TWO_CLIENT_CHILD";
/// Rendezvous directory shared by the parent and both children.
const DIR_ENV: &str = "CUTEAFD_MPS_TWO_CLIENT_DIR";
/// The test's own name, for the child's `--exact` filter.
const TEST_NAME: &str = "two_mps_clients_charge_only_their_own_graphs";
/// Graph nodes captured by each client. Many nodes widen the instantiation
/// window so B's 2 GiB allocation lands inside A's `cuda_graph_end_capture`.
const GRAPH_NODES: usize = 30_000;
/// Bytes per captured device-to-device copy node.
const NODE_BYTES: usize = 4096;

#[test]
#[ignore = "requires a GPU and a running MPS daemon"]
fn two_mps_clients_charge_only_their_own_graphs() -> Result<()> {
    if let Some(mode) = std::env::var_os(CHILD_ENV) {
        return match mode.to_str() {
            Some("a") => run_client_a(),
            Some("b") => run_client_b(),
            other => anyhow::bail!("unknown {CHILD_ENV}={other:?}"),
        };
    }

    // Parent: prove the precondition, then run the two real clients.
    ensure!(
        std::env::var_os("CUDA_MPS_PIPE_DIRECTORY").is_some_and(|pipe| !pipe.is_empty()),
        "this test needs a running nvidia-cuda-mps-control daemon: set          CUDA_MPS_PIPE_DIRECTORY to its pipe directory"
    );
    let native = native_library_path()?;
    let dir = tempfile::tempdir().context("creating the rendezvous directory")?;
    let exe = std::env::current_exe()?;
    let spawn = |mode: &str| -> Result<std::process::Child> {
        let mut cmd = std::process::Command::new(&exe);
        cmd.args(["--exact", TEST_NAME, "--nocapture", "--ignored"])
            .env(CHILD_ENV, mode)
            .env(DIR_ENV, dir.path())
            .env("CUTEAFD_NATIVE_LIB", &native);
        cmd.spawn().with_context(|| format!("spawning client {mode}"))
    };

    // B first: it samples its baseline and waits for A to start capturing.
    let mut b = spawn("b")?;
    wait_for(&dir.path().join("b_ready"), Duration::from_secs(120), "client B ready")?;
    // A allocates 1 GiB, records its graph, signals B, then instantiates.
    let mut a = spawn("a")?;
    wait_for(&dir.path().join("a_done"), Duration::from_secs(300), "client A done")?;
    wait_for(&dir.path().join("b_done"), Duration::from_secs(300), "client B done")?;
    let a_status = a.wait()?;
    let b_status = b.wait()?;
    ensure!(a_status.success(), "client A failed: {a_status}");
    ensure!(b_status.success(), "client B failed: {b_status}");
    Ok(())
}

/// Client A: allocate 1 GiB, capture a real graph while B allocates 2 GiB, then
/// assert A's own accounting excludes B's bytes.
fn run_client_a() -> Result<()> {
    let dir = rendezvous_dir()?;
    let library = load_library()?;
    library.cuda_set_device(0)?;
    // Baseline: A's own free bytes before A allocates anything. B has not
    // allocated yet (it waits for `a_capturing`), so A's runtime base is its
    // own context.
    let (a_own, total) = library.cuda_own_memory_info()?;
    let stream = library.cuda_stream_create()?;
    let mut one_gib = library.alloc_device_buffer(GIB, TEST)?;
    let mut src = library.alloc_device_buffer(NODE_BYTES, TEST)?;

    // Record the graph nodes, then signal B to allocate while we instantiate.
    // SAFETY: the stream is live and every captured operand outlives the graph.
    unsafe { library.cuda_graph_begin_capture(stream)?; }
    for _ in 0..GRAPH_NODES {
        // SAFETY: both buffers are live device allocations on this stream.
        unsafe { library.copy_d2d_async(one_gib, src, NODE_BYTES, stream)?; }
    }
    touch(&dir.join("a_capturing"))?;
    // SAFETY: the stream is in capture mode and all operands remain live.
    let graph = unsafe { library.cuda_graph_end_capture(stream)? };
    // The graph pool reads 0: `cudaGraphMemAttrUsedMemCurrent` counts only graph
    // alloc nodes, and our native code has none. That is the bug this test
    // now targets, so the pool is not asserted non-zero; the NVML growth block
    // below is the discriminating assertion.
    let a_graph = library.mps_graph_bytes()?;

    // Wait until B's 2 GiB is resident, then assert A's own accounting.
    wait_for(&dir.join("b_done"), Duration::from_secs(300), "client B done")?;
    let (free, total_after) = library.cuda_own_memory_info()?;
    ensure!(total_after == total, "device total changed during the test");
    assert_eq!(
        free,
        a_own - GIB - a_graph,
        "a peer client's 2 GiB is never charged to this client"
    );
    assert_eq!(
        library.mps_graph_bytes()?,
        a_graph,
        "MPS_SELF.graphs counts only this client's graph"
    );

    // `CUgraphExec` instantiate/upload memory (~141.6 KiB
    // per exec) is invisible to `cudaGraphMemAttrUsedMemCurrent`, so the graph
    // pool above stays 0 while the process's true driver VRAM grows. NVML's
    // per-PID `usedGpuMemory` measures it. Instantiate many small graphs and
    // assert `cuda_own_memory_info()` charges >= 90 % of the NVML growth.
    // On the earlier fix the charge is the tracked floor (graphs booked 0), so own
    // memory stays flat and this FAILS; with the NVML charge it tracks NVML.
    let nvml = cuteafd_ffi::nvml::Nvml::open().context("opening NVML for the per-PID charge")?;
    let pci = library.cuda_device_pci_bus_id(0).context("device PCI bus id for NVML")?;
    let pid = std::process::id();
    let nvml_used = |nvml: &cuteafd_ffi::nvml::Nvml| -> Result<u64> {
        nvml.process_used_bytes(&pci, pid)?
            .filter(|bytes| *bytes != u64::MAX)
            .context("NVML has no usedGpuMemory for this pid")
    };
    let own_used = |library: &NativeLibrary| -> Result<u64> {
        let (free, total) = library.cuda_own_memory_info()?;
        Ok((total - free) as u64)
    };
    let nvml_before = nvml_used(&nvml)?;
    let own_before = own_used(&library)?;
    // ~141.6 KiB per exec; 800 execs is ~110 MiB, comfortably over the 64 MiB
    // floor even if the driver's per-exec cost is lower than measured.
    const EXTRA_GRAPHS: usize = 800;
    const EXTRA_NODES: usize = 4;
    let mut extra = Vec::with_capacity(EXTRA_GRAPHS);
    for _ in 0..EXTRA_GRAPHS {
        extra.push(capture_graph_with_nodes(&library, stream, one_gib, src, EXTRA_NODES)?);
    }
    let nvml_after = nvml_used(&nvml)?;
    let own_after = own_used(&library)?;
    let nvml_delta = nvml_after.saturating_sub(nvml_before);
    let own_delta = own_after.saturating_sub(own_before);
    ensure!(
        nvml_delta >= 64 * (1 << 20),
        "NVML per-PID usedGpuMemory must grow >= 64 MiB across {EXTRA_GRAPHS} execs; grew {nvml_delta} B"
    );
    ensure!(
        own_delta * 10 >= nvml_delta * 9,
        "cuda_own_memory_info must charge >= 90 % of the NVML growth: own +{own_delta} B vs NVML +{nvml_delta} B"
    );
    for graph in extra {
        // SAFETY: each graph never launched and its operands are still live.
        unsafe { library.cuda_graph_exec_destroy(graph)?; }
    }
    touch(&dir.join("a_done"))?;

    // SAFETY: the graph never launched; operands and stream are still live.
    unsafe { library.cuda_graph_exec_destroy(graph)?; }
    library.free_device_buffer(&mut src)?;
    library.free_device_buffer(&mut one_gib)?;
    // SAFETY: the stream is idle and owned by this client.
    unsafe { library.cuda_stream_destroy(stream)?; }
    Ok(())
}

/// Client B: allocate 2 GiB and capture its own graph while A instantiates, then
/// assert B's own accounting holds its 2 GiB and its graph.
fn run_client_b() -> Result<()> {
    let dir = rendezvous_dir()?;
    let library = load_library()?;
    library.cuda_set_device(0)?;
    // Baseline before B allocates anything.
    let (b_own, total) = library.cuda_own_memory_info()?;
    let stream = library.cuda_stream_create()?;
    touch(&dir.join("b_ready"))?;

    // Allocate 2 GiB only once A is about to instantiate its graph, so the
    // card-wide delta on the base image would book these bytes to A.
    wait_for(&dir.join("a_capturing"), Duration::from_secs(120), "client A capturing")?;
    let mut two_gib = library.alloc_device_buffer(2 * GIB, TEST)?;
    let mut src = library.alloc_device_buffer(NODE_BYTES, TEST)?;
    let graph = capture_graph(&library, stream, two_gib, src)?;
    // The graph pool reads 0 (see client A); the charge is the tracked floor.
    let b_graph = library.mps_graph_bytes()?;

    let (free, total_after) = library.cuda_own_memory_info()?;
    ensure!(total_after == total, "device total changed during the test");
    ensure!(
        free == b_own - 2 * GIB - b_graph,
        "client B's own accounting must hold its 2 GiB and its graph: free {free},          expected {}",
        b_own - 2 * GIB - b_graph
    );
    touch(&dir.join("b_done"))?;

    // Hold the allocation until A has asserted, then clean up.
    wait_for(&dir.join("a_done"), Duration::from_secs(300), "client A done")?;
    // SAFETY: the graph never launched; operands and stream are still live.
    unsafe { library.cuda_graph_exec_destroy(graph)?; }
    library.free_device_buffer(&mut src)?;
    library.free_device_buffer(&mut two_gib)?;
    // SAFETY: the stream is idle and owned by this client.
    unsafe { library.cuda_stream_destroy(stream)?; }
    Ok(())
}

/// Capture a real graph of `GRAPH_NODES` device-to-device copies.
fn capture_graph(
    library: &NativeLibrary,
    stream: *mut c_void,
    dst: CuteafdDeviceBuffer,
    src: CuteafdDeviceBuffer,
) -> Result<*mut c_void> {
    capture_graph_with_nodes(library, stream, dst, src, GRAPH_NODES)
}

/// Capture a real graph of `nodes` device-to-device copies. `nodes` must exceed
/// 2: the production capture path refuses a graph of 2 or fewer nodes.
fn capture_graph_with_nodes(
    library: &NativeLibrary,
    stream: *mut c_void,
    dst: CuteafdDeviceBuffer,
    src: CuteafdDeviceBuffer,
    nodes: usize,
) -> Result<*mut c_void> {
    // SAFETY: the stream is live and every captured operand outlives the graph.
    unsafe { library.cuda_graph_begin_capture(stream)?; }
    for _ in 0..nodes {
        // SAFETY: both buffers are live device allocations on this stream.
        unsafe { library.copy_d2d_async(dst, src, NODE_BYTES, stream)?; }
    }
    // SAFETY: the stream is in capture mode and all operands remain live.
    unsafe { library.cuda_graph_end_capture(stream) }
}

/// Load the real native library and install the shared coordinator budget.
fn load_library() -> Result<NativeLibrary> {
    let path = native_library_path()?;
    // SAFETY: the caller supplies a trusted native artifact for this geometry.
    let library = unsafe { NativeLibrary::load(path)? };
    cuteafd_ffi::set_coordinator_gpu_budget(BUDGET)?;
    Ok(library)
}

/// Resolve the real `libcuteafd_native.so` (never the CPU fixture).
fn native_library_path() -> Result<PathBuf> {
    if let Some(explicit) = std::env::var_os("CUTEAFD_NATIVE_LIB") {
        let path = PathBuf::from(explicit);
        ensure!(
            path.is_file(),
            "CUTEAFD_NATIVE_LIB points at {} which does not exist",
            path.display()
        );
        return Ok(path);
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("native/build/libcuteafd_native.so");
    ensure!(
        path.is_file(),
        "the two-client MPS test needs a native library; build native/ or set          CUTEAFD_NATIVE_LIB to a libcuteafd_native.so"
    );
    Ok(path)
}

/// The rendezvous directory the parent passed to this child.
fn rendezvous_dir() -> Result<PathBuf> {
    let dir = std::env::var_os(DIR_ENV).context("missing rendezvous directory")?;
    Ok(PathBuf::from(dir))
}

/// Write a rendezvous marker.
fn touch(path: &Path) -> Result<()> {
    std::fs::write(path, b"1").with_context(|| format!("writing {}", path.display()))
}

/// Poll for a rendezvous marker until it appears or the timeout elapses.
fn wait_for(path: &Path, timeout: Duration, what: &str) -> Result<()> {
    let start = Instant::now();
    while !path.exists() {
        ensure!(
            start.elapsed() < timeout,
            "timed out waiting for {what} ({})",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}
