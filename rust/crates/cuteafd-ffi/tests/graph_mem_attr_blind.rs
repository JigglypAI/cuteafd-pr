//! `cudaGraphMemAttrUsedMemCurrent` is blind to
//! `CUgraphExec` instantiate/upload memory.
//!
//! An earlier fix charged graph executables from
//! `cudaDeviceGetGraphMemAttribute(..., cudaGraphMemAttrUsedMemCurrent)`, which
//! tracks only CUDA stream-ordered graph memory-alloc nodes
//! (`cudaGraphAddMemAllocNode` / `cudaMallocAsync`). Our native code adds none,
//! so the attribute reads 0 while `cudaGraphInstantiate` + `cudaGraphUpload`
//! allocate real driver VRAM per executable (~141.6 KiB/exec measured on SM120).
//! This test proves the blindness directly against the real
//! `libcuteafd_native.so`: capture/instantiate/upload many graphs, assert the
//! attribute delta is 0 while the process's NVML per-PID `usedGpuMemory` rises.
//!
//! `#[ignore]`-gated: it needs a real CUDA device and a real native library
//! (`CUTEAFD_NATIVE_LIB`, or `native/build/libcuteafd_native.so`). It is never
//! part of the default suite.

use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use std::ffi::c_void;
use std::path::PathBuf;

/// Bytes per captured device-to-device copy node.
const NODE_BYTES: usize = 4096;
/// Nodes per captured graph. The production capture path refuses a graph of 2
/// or fewer nodes, so this must exceed 2.
const NODES: usize = 4;
/// Graphs instantiated. ~141.6 KiB/exec makes 800 execs ~110 MiB, comfortably
/// over the 64 MiB floor even if the driver's per-exec cost is lower.
const GRAPHS: usize = 800;
/// Scratch allocated by this test.
const TEST: cuteafd_ffi::memory_ledger::Tag =
    cuteafd_ffi::memory_ledger::Tag::workspace("test/graph-mem-attr-blind");

#[test]
#[ignore = "requires a real CUDA device and libcuteafd_native.so"]
fn graph_mem_attr_is_blind_to_exec_instantiate_memory() -> Result<()> {
    let library = load_library()?;
    library.cuda_set_device(0)?;
    let stream = library.cuda_stream_create()?;
    let mut dst = library.alloc_device_buffer(NODE_BYTES, TEST)?;
    let mut src = library.alloc_device_buffer(NODE_BYTES, TEST)?;

    let nvml = cuteafd_ffi::nvml::Nvml::open().context("opening NVML for the per-PID read")?;
    let pci = library.cuda_device_pci_bus_id(0).context("device PCI bus id for NVML")?;
    let pid = std::process::id();
    let nvml_used = |nvml: &cuteafd_ffi::nvml::Nvml| -> Result<u64> {
        nvml.process_used_bytes(&pci, pid)?
            .filter(|bytes| *bytes != u64::MAX)
            .context("NVML has no usedGpuMemory for this pid")
    };

    let attr_before = library.cuda_graph_mem_used(0)?;
    let nvml_before = nvml_used(&nvml)?;

    let mut graphs = Vec::with_capacity(GRAPHS);
    for _ in 0..GRAPHS {
        graphs.push(capture_graph(&library, stream, dst, src)?);
    }

    let attr_after = library.cuda_graph_mem_used(0)?;
    let nvml_after = nvml_used(&nvml)?;
    let nvml_delta = nvml_after.saturating_sub(nvml_before);

    assert_eq!(
        attr_after, attr_before,
        "cudaGraphMemAttrUsedMemCurrent must not see CUgraphExec instantiate/upload memory"
    );
    ensure!(
        nvml_delta >= 64 * (1 << 20),
        "process NVML usedGpuMemory must rise >= 64 MiB across {GRAPHS} captures; rose {nvml_delta} B"
    );

    for graph in graphs {
        // SAFETY: each graph never launched and its operands are still live.
        unsafe { library.cuda_graph_exec_destroy(graph)?; }
    }
    library.free_device_buffer(&mut src)?;
    library.free_device_buffer(&mut dst)?;
    // SAFETY: the stream is idle and owned by this client.
    unsafe { library.cuda_stream_destroy(stream)?; }
    Ok(())
}

/// Capture/instantiate/upload a real graph of `NODES` device-to-device copies.
fn capture_graph(
    library: &NativeLibrary,
    stream: *mut c_void,
    dst: CuteafdDeviceBuffer,
    src: CuteafdDeviceBuffer,
) -> Result<*mut c_void> {
    // SAFETY: the stream is live and every captured operand outlives the graph.
    unsafe { library.cuda_graph_begin_capture(stream)?; }
    for _ in 0..NODES {
        // SAFETY: both buffers are live device allocations on this stream.
        unsafe { library.copy_d2d_async(dst, src, NODE_BYTES, stream)?; }
    }
    // SAFETY: the stream is in capture mode and all operands remain live.
    unsafe { library.cuda_graph_end_capture(stream) }
}

/// Load the real native library.
fn load_library() -> Result<NativeLibrary> {
    let path = native_library_path()?;
    // SAFETY: the caller supplies a trusted native artifact for this geometry.
    unsafe { NativeLibrary::load(path) }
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
        "this test needs a native library; build native/ or set CUTEAFD_NATIVE_LIB to a libcuteafd_native.so"
    );
    Ok(path)
}
