//! Pinned prefix slabs whose device mapping cost is known before device admission.
use super::*;
use std::sync::Arc;

pub(crate) struct StagedChunks {
    library: Arc<NativeLibrary>,
    before: Vec<(i32, usize)>,
    costs: Vec<u64>,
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
        Ok(Self { library, before, costs: vec![0; devices.len()], buffers: VecDeque::new(), chunk_bytes: 0, mapping: None })
    }

    pub(crate) fn bytes(&self) -> u64 { (self.buffers.len() * self.chunk_bytes) as u64 }

    pub(crate) fn matches(&self, chunk_bytes: usize, count: usize) -> bool {
        self.chunk_bytes == chunk_bytes && self.buffers.len() == count
    }

    /// Release an unused suffix before host admission counts the remaining physical backings.
    pub(crate) fn retain_compatible(&mut self, chunk_bytes: usize, count: usize) -> Result<()> {
        ensure!(chunk_bytes > 0 && count > 0 && self.mapping.is_none(), "invalid staged prefix extent");
        let library = self.library.clone();
        let _lead = Device { library: &library, id: self.before[0].0 }.enter()?;
        // Reuse every compatible backing. A sub-chunk explicit quota has exactly one chunk.
        let keep = if self.chunk_bytes == chunk_bytes { count } else { 0 };
        while self.buffers.len() > keep {
            let before = self.free_bytes()?;
            let buffer = self.buffers.back_mut().context("missing staged prefix backing")?;
            self.library.free_host_buffer(buffer)?;
            self.buffers.pop_back();
            self.update_costs(before, false)?;
        }
        self.chunk_bytes = chunk_bytes;
        Ok(())
    }

    pub(crate) fn fill(&mut self, count: usize) -> Result<Vec<(u64, Vec<u64>)>> {
        let library = self.library.clone();
        let _lead = Device { library: &library, id: self.before[0].0 }.enter()?;
        let chunk_bytes = self.chunk_bytes;
        ensure!(self.mapping.is_none() && chunk_bytes > 0 && count >= self.buffers.len(), "invalid staged prefix growth");
        let mut costs = Vec::new();
        while self.buffers.len() < count {
            let before = self.free_bytes()?;
            let buffer = self.library.alloc_host_buffer(chunk_bytes, Tag::prefix("shared/prefix-host"))?;
            self.buffers.push_back(buffer);
            self.update_costs(before, true)?;
            costs.push((self.bytes(), self.costs.clone()));
        }
        if costs.is_empty() { costs.push((self.bytes(), self.costs.clone())); }
        Ok(costs)
    }

    fn free_bytes(&self) -> Result<Vec<usize>> {
        self.before.iter().map(|&(id, _)| {
            Device { library: &self.library, id }.run(|| Ok(self.library.cuda_physical_memory_info()?.0))
        }).collect()
    }

    /// Bracket each individual native pin/free. CUDA reports device-wide free
    /// memory, so exclude time spent solving, host admission, and other slabs.
    /// Unexpected opposite-direction movement cannot establish this cost.
    fn update_costs(&mut self, before: Vec<usize>, allocating: bool) -> Result<()> {
        let after = self.free_bytes()?;
        for ((cost, before), after) in self.costs.iter_mut().zip(before).zip(after) {
            *cost = if allocating {
                let change = before.checked_sub(after).context("device free increased during prefix pin")?;
                cost.checked_add(u64::try_from(change)?).context("prefix mapping size overflow")?
            } else {
                let change = after.checked_sub(before).context("device free decreased during prefix unpin")?;
                cost.checked_sub(u64::try_from(change)?).context("released prefix mapping exceeds its owner")?
            };
        }
        Ok(())
    }

    pub(crate) fn seal(&mut self, costs: &[u64]) -> Result<()> {
        let count = self.buffers.len();
        ensure!(count > 0 && self.mapping.is_none() && costs == self.costs, "prefix mapping sample differs from held slab ownership");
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
