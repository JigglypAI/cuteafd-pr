//! Pinned prefix slabs whose device mapping cost is known before device admission.
use super::*;
use std::sync::Arc;

pub(crate) struct StagedChunks {
    library: Arc<NativeLibrary>,
    before: Vec<(i32, usize)>,
    pub(super) buffers: VecDeque<CuteafdHostBuffer>,
    pub(super) chunk_bytes: usize,
    pub(super) mapping: Option<HostMapping>,
}

impl StagedChunks {
    pub(crate) fn new(library: Arc<NativeLibrary>, devices: &[i32]) -> Result<Self> {
        ensure!(!devices.is_empty(), "prefix staging needs a CUDA device");
        let before = devices.iter().map(|&id| {
            Device { library: &library, id }.run(|| Ok((id, library.cuda_physical_memory_info()?.0)))
        }).collect::<Result<_>>()?;
        Ok(Self { library, before, buffers: VecDeque::new(), chunk_bytes: 0, mapping: None })
    }

    pub(crate) fn bytes(&self) -> u64 { (self.buffers.len() * self.chunk_bytes) as u64 }

    pub(crate) fn matches(&self, chunk_bytes: usize, count: usize) -> bool {
        self.chunk_bytes == chunk_bytes && self.buffers.len() == count
    }

    /// Release an unused suffix before host admission counts the remaining physical backings.
    pub(crate) fn retain_compatible(&mut self, chunk_bytes: usize, count: usize) -> Result<()> {
        ensure!(chunk_bytes > 0 && count > 0 && self.mapping.is_none(), "invalid staged prefix extent");
        let _lead = Device { library: &self.library, id: self.before[0].0 }.enter()?;
        // Reuse every compatible backing. A sub-chunk explicit quota has exactly one chunk.
        let keep = if self.chunk_bytes == chunk_bytes { count } else { 0 };
        while self.buffers.len() > keep {
            let buffer = self.buffers.back_mut().context("missing staged prefix backing")?;
            self.library.free_host_buffer(buffer)?;
            self.buffers.pop_back();
        }
        self.chunk_bytes = chunk_bytes;
        Ok(())
    }

    pub(crate) fn fill(&mut self, count: usize) -> Result<Vec<(u64, Vec<u64>)>> {
        let _lead = Device { library: &self.library, id: self.before[0].0 }.enter()?;
        let chunk_bytes = self.chunk_bytes;
        ensure!(self.mapping.is_none() && chunk_bytes > 0 && count >= self.buffers.len(), "invalid staged prefix growth");
        let mut costs = Vec::new();
        while self.buffers.len() < count {
            let buffer = self.library.alloc_host_buffer(chunk_bytes, Tag::prefix("shared/prefix-host"))?;
            self.buffers.push_back(buffer);
            costs.push((self.bytes(), self.mapping_bytes()?));
        }
        if costs.is_empty() { costs.push((self.bytes(), self.mapping_bytes()?)); }
        Ok(costs)
    }

    /// These samples decide physical placement. A missing ordinal or rising
    /// free count cannot establish the slab's cost, so admission must stop.
    fn mapping_bytes(&self) -> Result<Vec<u64>> {
        self.before.iter().map(|&(id, before)| {
            let now = Device { library: &self.library, id }.run(|| self.library.cuda_physical_memory_info())?.0;
            u64::try_from(before.checked_sub(now).context("device free increased during pinned mapping measurement")?)
                .context("prefix mapping size overflow")
        }).collect()
    }

    pub(crate) fn seal(&mut self, costs: &[u64]) -> Result<()> {
        let count = self.buffers.len();
        ensure!(count > 0 && self.mapping.is_none() && costs.len() == self.before.len(), "invalid prefix mapping sample");
        let bytes = costs.iter().copied().map(usize::try_from).collect::<Result<Vec<_>, _>>()?;
        let owner = MeasuredOwner::PinnedHostMapping { chunks: count };
        for (&(device, _), bytes) in self.before.iter().zip(bytes) {
            memory_ledger::record_unclaimed(Space::Device, device, owner, bytes);
            tracing::info!(target: "cuteafd::memory", device, bytes, chunks = count, "pinned host mapping device cost");
        }
        self.mapping = Some(HostMapping { before: self.before.clone(), owner: Some(owner) });
        Ok(())
    }
}

impl Drop for StagedChunks {
    fn drop(&mut self) {
        let lead = Device { library: &self.library, id: self.before[0].0 };
        for buffer in &mut self.buffers {
            if let Err(error) = lead.run(|| self.library.free_host_buffer(buffer)) {
                tracing::error!(%error, "freeing staged prefix slab");
            }
        }
        if let Some(HostMapping { before, owner: Some(owner) }) = self.mapping.take() {
            for (device, _) in before { memory_ledger::release_unclaimed(Space::Device, device, owner); }
        }
    }
}

impl CudaCopyEngine<'_> {
    pub(crate) fn adopt(&mut self, staged: StagedChunks) -> Result<()> {
        ensure!(staged.mapping.is_some() && self.chunks.is_empty() && self.mapping.is_none()
            && self.staged.is_none() && std::ptr::eq(self.library, staged.library.as_ref()),
            "prefix slab adoption requires a fresh copy engine on the allocating library");
        let registered = self.streams.iter().map(|rank| rank[0].device.id).collect::<std::collections::BTreeSet<_>>();
        let sampled = staged.before.iter().map(|(device, _)| *device).collect::<std::collections::BTreeSet<_>>();
        ensure!(sampled == registered, "staged host mapping and cache devices differ");
        self.staged_device = Some(Device { library: self.library, id: staged.before[0].0 });
        self.staged = Some(staged);
        Ok(())
    }
}
