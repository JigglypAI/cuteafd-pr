//! Zero-dynamic-dispatch host prefix copy engine (`HostCopyEngine`, RFC #425 R2 I5, §7 M2b).
//!
//! Wraps the existing local pinned-RAM [`CudaCopyEngine`] and the one-sided RDMA Spark-tier
//! [`RemoteArenaCopyEngine`] behind one concrete enum implementing [`PinnedMemory`] and
//! [`CopyEngine`], preserving every concrete CUDA hook (`adopt`, `synchronize`,
//! `allocation_receipts`, and registered constructors) cleanly.

use crate::shared::memory::device::Allocation;
use crate::shared::prefix::cuda_copy::{CudaCopyEngine, SnapshotOwner, StagedChunks};
use crate::shared::prefix::remote_copy::RemoteArenaCopyEngine;
use anyhow::{bail, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_hostcache::copy::{CopyEngine, DeviceRange, Event, Stream};
use cuteafd_hostcache::pool::{HostChunk, HostRange, PinnedMemory};
use std::rc::Rc;

/// Zero-dynamic-dispatch copy engine backing every family's retained-prefix host tier.
pub(crate) enum HostCopyEngine<'a> {
    Cuda(CudaCopyEngine<'a>),
    Remote(RemoteArenaCopyEngine<'a>),
}

impl<'a> HostCopyEngine<'a> {
    pub(crate) fn registered(
        library: &'a NativeLibrary,
        buffers: &[CuteafdDeviceBuffer],
    ) -> Result<Self> {
        Ok(Self::Cuda(CudaCopyEngine::registered(library, buffers)?))
    }

    pub(crate) fn registered_owned(
        library: &'a NativeLibrary,
        owners: Vec<Rc<Allocation<'a>>>,
    ) -> Result<Self> {
        Ok(Self::Cuda(CudaCopyEngine::registered_owned(library, owners)?))
    }

    pub(crate) fn registered_with_owners(
        library: &'a NativeLibrary,
        buffers: &[CuteafdDeviceBuffer],
        owners: Vec<Rc<Allocation<'a>>>,
    ) -> Result<Self> {
        Ok(Self::Cuda(CudaCopyEngine::registered_with_owners(
            library, buffers, owners,
        )?))
    }

    pub(crate) fn registered_retained(
        library: &'a NativeLibrary,
        owners: Vec<Rc<Allocation<'a>>>,
        retained: Vec<Rc<dyn SnapshotOwner + 'a>>,
    ) -> Result<Self> {
        Ok(Self::Cuda(CudaCopyEngine::registered_retained(
            library, owners, retained,
        )?))
    }

    pub(crate) fn remote(engine: RemoteArenaCopyEngine<'a>) -> Self {
        Self::Remote(engine)
    }

    pub(crate) fn is_remote(&self) -> bool {
        matches!(self, Self::Remote(_))
    }

    pub(crate) fn as_cuda(&self) -> Option<&CudaCopyEngine<'a>> {
        match self {
            Self::Cuda(engine) => Some(engine),
            Self::Remote(_) => None,
        }
    }

    pub(crate) fn as_cuda_mut(&mut self) -> Option<&mut CudaCopyEngine<'a>> {
        match self {
            Self::Cuda(engine) => Some(engine),
            Self::Remote(_) => None,
        }
    }

    pub(crate) fn as_remote(&self) -> Option<&RemoteArenaCopyEngine<'a>> {
        match self {
            Self::Remote(engine) => Some(engine),
            Self::Cuda(_) => None,
        }
    }

    pub(crate) fn as_remote_mut(&mut self) -> Option<&mut RemoteArenaCopyEngine<'a>> {
        match self {
            Self::Remote(engine) => Some(engine),
            Self::Cuda(_) => None,
        }
    }

    /// Adopts pre-staged local pinned host slabs (ERNIE). Refused under the Spark RemoteArena
    /// tier (RFC #425 R2 I5: ERNIE skips `StagedChunks` under `spark`).
    pub(crate) fn adopt(&mut self, staged: StagedChunks) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.adopt(staged),
            Self::Remote(_) => {
                bail!("staged local host slabs are incompatible with the RemoteArena Spark prefix tier")
            }
        }
    }

    /// Drains every queued copy on `stream` before reusing source or destination storage.
    pub(crate) fn synchronize(&mut self, stream: Stream) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.synchronize(stream),
            Self::Remote(engine) => engine.synchronize(stream),
        }
    }

    /// Passive allocation receipts for startup memory reconciliation.
    pub(crate) fn allocation_receipts(
        &self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str,
    ) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.allocation_receipts(inventory, name),
            Self::Remote(engine) => engine.allocation_receipts(inventory, name),
        }
    }

    #[cfg(test)]
    pub(crate) fn terminal_fixture_streams(&self) -> Vec<(i32, *mut std::ffi::c_void)> {
        match self {
            Self::Cuda(engine) => engine.terminal_fixture_streams(),
            Self::Remote(_) => Vec::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn terminal_fixture_wait(&self, events: &[(i32, *mut std::ffi::c_void)]) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.terminal_fixture_wait(events),
            Self::Remote(_) => bail!("RemoteArenaCopyEngine has no CUDA fixture streams"),
        }
    }
}

impl<'a> From<CudaCopyEngine<'a>> for HostCopyEngine<'a> {
    fn from(engine: CudaCopyEngine<'a>) -> Self {
        Self::Cuda(engine)
    }
}

impl<'a> From<RemoteArenaCopyEngine<'a>> for HostCopyEngine<'a> {
    fn from(engine: RemoteArenaCopyEngine<'a>) -> Self {
        Self::Remote(engine)
    }
}

impl PinnedMemory for HostCopyEngine<'_> {
    fn allocate_chunk(&mut self, bytes: usize) -> Result<HostChunk> {
        match self {
            Self::Cuda(engine) => engine.allocate_chunk(bytes),
            Self::Remote(engine) => engine.allocate_chunk(bytes),
        }
    }

    fn release_chunk(&mut self, chunk: HostChunk) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.release_chunk(chunk),
            Self::Remote(engine) => engine.release_chunk(chunk),
        }
    }

    fn chunks_reserved(&mut self, count: usize) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.chunks_reserved(count),
            Self::Remote(engine) => engine.chunks_reserved(count),
        }
    }
}

impl CopyEngine for HostCopyEngine<'_> {
    fn d2h(&mut self, stream: Stream, src: DeviceRange, dst: HostRange) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.d2h(stream, src, dst),
            Self::Remote(engine) => engine.d2h(stream, src, dst),
        }
    }

    fn h2d(&mut self, stream: Stream, src: HostRange, dst: DeviceRange) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.h2d(stream, src, dst),
            Self::Remote(engine) => engine.h2d(stream, src, dst),
        }
    }

    fn d2h_many(&mut self, stream: Stream, copies: &[(DeviceRange, HostRange)]) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.d2h_many(stream, copies),
            Self::Remote(engine) => engine.d2h_many(stream, copies),
        }
    }

    fn h2d_many(&mut self, stream: Stream, copies: &[(HostRange, DeviceRange)]) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.h2d_many(stream, copies),
            Self::Remote(engine) => engine.h2d_many(stream, copies),
        }
    }

    fn submission_count(&self) -> u64 {
        match self {
            Self::Cuda(engine) => engine.submission_count(),
            Self::Remote(engine) => engine.submission_count(),
        }
    }

    fn record(&mut self, stream: Stream) -> Result<Event> {
        match self {
            Self::Cuda(engine) => engine.record(stream),
            Self::Remote(engine) => engine.record(stream),
        }
    }

    fn completed(&mut self, event: Event) -> Result<bool> {
        match self {
            Self::Cuda(engine) => engine.completed(event),
            Self::Remote(engine) => engine.completed(event),
        }
    }

    fn wait(&mut self, event: Event, budget_ns: u64) -> Result<bool> {
        match self {
            Self::Cuda(engine) => engine.wait(event, budget_ns),
            Self::Remote(engine) => engine.wait(event, budget_ns),
        }
    }

    fn release_barrier(&mut self, stream: Stream) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.release_barrier(stream),
            Self::Remote(engine) => engine.release_barrier(stream),
        }
    }

    fn now_ns(&self) -> u64 {
        match self {
            Self::Cuda(engine) => engine.now_ns(),
            Self::Remote(engine) => engine.now_ns(),
        }
    }
}
