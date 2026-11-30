//! CUDA gates for testing cancellation against genuinely queued work.
use crate::NativeLibrary;
use anyhow::{ensure, Result};
use libloading::Library;
use std::ffi::c_void;
use std::sync::{atomic::{AtomicBool, Ordering}, Arc};

/// Open the matching native library supplied by the sealed-slot test runner.
/// This helper exists only with the `test-support` feature.
pub fn load_sealed_library(path: &std::path::Path) -> Result<NativeLibrary> {
    ensure!(path.is_absolute() && path.is_file(), "sealed native test library must be an existing absolute path");
    // SAFETY: the test harness supplies our ABI-matched, checksum-verified WIP
    // artifact. NativeLibrary retains the DSO for every borrowed native owner.
    unsafe { NativeLibrary::load(path) }
}

/// Holds one CUDA stream until a separate thread releases it. Drop also
/// releases and drains, so an assertion failure cannot strand the callback.
pub struct CudaStreamGate<'a> {
    native: &'a NativeLibrary,
    stream: *mut c_void,
    release: Arc<AtomicBool>,
    _runtime: Library,
}
impl<'a> CudaStreamGate<'a> {
    /// # Safety
    /// `stream` belongs to the loaded CUDA runtime and remains live until this
    /// gate is dropped. The caller must not synchronize it before releasing the
    /// gate, except when an independent thread will release it.
    pub unsafe fn new(native: &'a NativeLibrary, stream: *mut c_void) -> Result<Self> {
        // SAFETY: load the matching runtime; it remains loaded through callback
        // completion, and the symbol uses CUDA's declared C ABI.
        let runtime = unsafe { Library::new("libcudart.so.13")? };
        type Launch = unsafe extern "C" fn(*mut c_void, unsafe extern "C" fn(*mut c_void), *mut c_void) -> i32;
        // SAFETY: cudaLaunchHostFunc has the signature above.
        let launch = unsafe { *runtime.get::<Launch>(b"cudaLaunchHostFunc\0")? };
        let release = Arc::new(AtomicBool::new(false));
        let data = Arc::into_raw(release.clone()).cast_mut().cast();
        // SAFETY: the callback owns this Arc reference; it uses no CUDA APIs.
        let status = unsafe { launch(stream, hold, data) };
        if status != 0 {
            // SAFETY: failed submission never acquired the callback reference.
            drop(unsafe { Arc::from_raw(data.cast::<AtomicBool>()) });
        }
        ensure!(status == 0, "cudaLaunchHostFunc failed: {status}");
        Ok(Self { native, stream, release, _runtime: runtime })
    }

    pub fn release_handle(&self) -> Arc<AtomicBool> { self.release.clone() }
}
impl Drop for CudaStreamGate<'_> {
    fn drop(&mut self) {
        self.release.store(true, Ordering::Release);
        // SAFETY: the constructor requires the stream to outlive the gate.
        if let Err(error) = unsafe { self.native.cuda_stream_synchronize(self.stream) } {
            eprintln!("draining CUDA test gate: {error:#}");
        }
    }
}

unsafe extern "C" fn hold(data: *mut c_void) {
    // SAFETY: successful submission transferred exactly one Arc reference here.
    let release = unsafe { Arc::from_raw(data.cast::<AtomicBool>()) };
    while !release.load(Ordering::Acquire) { std::thread::yield_now(); }
}

/// One kernel parameter as laid out by its function, with the value the
/// captured node holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelParameter { pub offset: usize, pub size: usize, pub value: Vec<u8> }

/// Everything the driver exposes about one captured kernel launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelNode {
    pub function: usize,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared_bytes: u32,
    pub context: usize,
    pub parameters: Vec<KernelParameter>,
    /// `(CUkernelNodeAttrID, CUresult, value)`; the value is zero on an error.
    pub attributes: Vec<(i32, i32, [u8; 64])>,
}

/// Nodes in the order `cuGraphGetNodes` returns them, and each edge as node
/// indices plus its raw `CUgraphEdgeData`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedGraph {
    pub kernels: Vec<KernelNode>,
    pub edges: Vec<(usize, usize, [u8; 8])>,
}

/// Read-only driver view of the graph a stream is capturing. It is read between
/// the last captured launch and production's end-capture, so it describes the
/// graph that production then signs. Only kernel nodes are supported.
pub struct CaptureInspector { driver: Library }

#[repr(C)]
#[derive(Clone, Copy)]
struct KernelNodeParams {
    func: *mut c_void,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    params: *mut *mut c_void,
    extra: *mut *mut c_void,
    kern: *mut c_void,
    ctx: *mut c_void,
}

impl CaptureInspector {
    pub fn new() -> Result<Self> {
        // SAFETY: loads the driver already mapped by the CUDA runtime.
        Ok(Self { driver: unsafe { Library::new("libcuda.so.1")? } })
    }

    /// # Safety
    /// `stream` is live, is being captured by this thread, and no other thread
    /// touches its capture while this runs.
    pub unsafe fn capturing(&self, stream: *mut c_void) -> Result<CapturedGraph> {
        type Info = unsafe extern "C" fn(*mut c_void, *mut i32, *mut u64, *mut *mut c_void,
            *mut *const *mut c_void, *mut *const [u8; 8], *mut usize) -> i32;
        type Nodes = unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut usize) -> i32;
        type Edges = unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut *mut c_void,
            *mut [u8; 8], *mut usize) -> i32;
        type Kind = unsafe extern "C" fn(*mut c_void, *mut i32) -> i32;
        type Params = unsafe extern "C" fn(*mut c_void, *mut KernelNodeParams) -> i32;
        type Count = unsafe extern "C" fn(*mut c_void, *mut usize) -> i32;
        type Layout = unsafe extern "C" fn(*mut c_void, usize, *mut usize, *mut usize) -> i32;
        type Attribute = unsafe extern "C" fn(*mut c_void, i32, *mut [u8; 64]) -> i32;
        let check = |name: &str, status: i32| { ensure!(status == 0, "{name} returned CUresult {status}"); Ok(()) };
        // SAFETY: each symbol uses the signature CUDA 13 declares in cuda.h. The
        // capture's graph and nodes stay live until the caller ends capture, and
        // CUDA permits queries on them while capture is open. Parameter values
        // are host memory owned by the node and are only read here.
        unsafe {
            let (mut status, mut graph) = (-1, std::ptr::null_mut());
            check("cuStreamGetCaptureInfo", self.driver.get::<Info>(b"cuStreamGetCaptureInfo_v3\0")?(stream,
                &mut status, std::ptr::null_mut(), &mut graph, std::ptr::null_mut(), std::ptr::null_mut(),
                std::ptr::null_mut()))?;
            ensure!(status == 1 && !graph.is_null(), "stream is not capturing (status {status})");
            let get_nodes = self.driver.get::<Nodes>(b"cuGraphGetNodes\0")?;
            let mut count = 0;
            check("cuGraphGetNodes", get_nodes(graph, std::ptr::null_mut(), &mut count))?;
            let mut nodes = vec![std::ptr::null_mut(); count];
            check("cuGraphGetNodes", get_nodes(graph, nodes.as_mut_ptr(), &mut count))?;
            ensure!(count == nodes.len(), "graph node count changed while it was read");
            let kind = self.driver.get::<Kind>(b"cuGraphNodeGetType\0")?;
            let params = self.driver.get::<Params>(b"cuGraphKernelNodeGetParams_v2\0")?;
            let parameter_count = self.driver.get::<Count>(b"cuFuncGetParamCount\0")?;
            let layout = self.driver.get::<Layout>(b"cuFuncGetParamInfo\0")?;
            let attribute = self.driver.get::<Attribute>(b"cuGraphKernelNodeGetAttribute\0")?;
            let mut kernels = Vec::with_capacity(count);
            for &node in &nodes {
                let mut ty = -1;
                check("cuGraphNodeGetType", kind(node, &mut ty))?;
                ensure!(ty == 0, "captured node type {ty} is not a kernel");
                let mut raw = std::mem::zeroed::<KernelNodeParams>();
                check("cuGraphKernelNodeGetParams", params(node, &mut raw))?;
                ensure!(!raw.func.is_null(), "captured kernel node has no function handle");
                ensure!(raw.extra.is_null(), "kernel arguments are in an opaque buffer and cannot be compared");
                let mut arguments = 0;
                check("cuFuncGetParamCount", parameter_count(raw.func, &mut arguments))?;
                ensure!(arguments == 0 || !raw.params.is_null(), "kernel arguments are not readable");
                let parameters = (0..arguments).map(|index| {
                    let (mut offset, mut size) = (0, 0);
                    check("cuFuncGetParamInfo", layout(raw.func, index, &mut offset, &mut size))?;
                    let value = *raw.params.add(index);
                    ensure!(!value.is_null(), "kernel argument {index} is not readable");
                    Ok(KernelParameter { offset, size,
                        value: std::slice::from_raw_parts(value.cast::<u8>(), size).to_vec() })
                }).collect::<Result<Vec<_>>>()?;
                // Every launch attribute ID in CUDA 13.2; ones a node cannot hold report an error.
                let attributes = (1..=18).map(|id| {
                    let mut value = [0; 64];
                    let status = attribute(node, id, &mut value);
                    (id, status, if status == 0 { value } else { [0; 64] })
                }).collect();
                kernels.push(KernelNode { function: raw.func as usize, grid: raw.grid, block: raw.block,
                    dynamic_shared_bytes: raw.shared, context: raw.ctx as usize, parameters, attributes });
            }
            let get_edges = self.driver.get::<Edges>(b"cuGraphGetEdges_v2\0")?;
            let mut count = 0;
            check("cuGraphGetEdges", get_edges(graph, std::ptr::null_mut(), std::ptr::null_mut(),
                std::ptr::null_mut(), &mut count))?;
            let (mut from, mut to, mut data) = (vec![std::ptr::null_mut(); count],
                vec![std::ptr::null_mut(); count], vec![[0u8; 8]; count]);
            if count > 0 {
                check("cuGraphGetEdges", get_edges(graph, from.as_mut_ptr(), to.as_mut_ptr(),
                    data.as_mut_ptr(), &mut count))?;
            }
            let index = |node: *mut c_void| nodes.iter().position(|&other| other == node)
                .ok_or_else(|| anyhow::anyhow!("edge endpoint is not a graph node"));
            let mut edges = from.into_iter().zip(to).zip(data)
                .map(|((from, to), data)| Ok((index(from)?, index(to)?, data)))
                .collect::<Result<Vec<_>>>()?;
            edges.sort_unstable();
            Ok(CapturedGraph { kernels, edges })
        }
    }
}
