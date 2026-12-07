//! Coordinator dense operands as push-group ranks, for any family.
//!
//! A loader in push mode allocates every operand exactly as the mount does and
//! records how its bytes arrive instead of reading them:
//! - an [`Operand`] (class 2) is checkpoint rectangles landing unchanged in its
//!   allocation;
//! - a [`Step`] (class 3) is rectangles staged in pinned host memory, then GPU
//!   [`Job`]s (FP8 quantization, BF16 widening, MLA absorption, checked copies)
//!   that write their operands on the step's GPU. Steps hold at most
//!   [`STEP_BYTES`] (whole scale units), so staging stays bounded.
//!
//! The mount runs the same records: rectangles read into the operand, or into a
//! pinned buffer the same jobs read. A rank's logical space is its operands in
//! `[0, base)` (device) and its steps in `[base, base + host_bytes)`, delivered
//! through the consumer's host path; a step's jobs run once its bytes are
//! complete, and its staging returns to a small pool.
#[path = "dense/records.rs"]
mod records;
pub(crate) use records::*;
use crate::shared::memory::Tag;
use crate::shared::memory::{device::Device, push_consumer::PushDestination,
    weight_arena::{Coverage, ExpectedCoverage}, HostAllocation};
use crate::shared::fp8_load_quant::LoadKernels;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader::push_load::builder::{Builder, CheckedPlan, Destination, Source};
use std::ffi::c_void;

/// `rect`'s rows as plan entries landing at `offset` of rank `rank`.
pub(crate) fn append(rect: &Rect, builder: &mut Builder, rank: u32, offset: u64) -> Result<()> {
    let source = Source { path: rect.path.clone(), offset: rect.base,
        bytes: (rect.rows.end * rect.row_bytes) as u64 };
    builder.rows(&source, (rect.rows.start * rect.row_bytes + rect.cols.start) as u64,
        u32::try_from(rect.rows.len())?, u32::try_from(rect.width())?, rect.row_bytes as u64, rect.width() as u64,
        Destination { rank, offset, bytes: rect.bytes() as u64 })?;
    Ok(())
}


/// Independent pinned owners retained by one DenseArena through Done/drop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HostStaging {
    pub staging_bytes: usize,
    pub largest_step: usize,
    pub table_bytes: usize,
}

impl HostStaging {
    /// Bound open transforms and their reusable pool from the receiver ring.
    /// Overlapping source windows multiply the ring/frontier bound by their
    /// simultaneous fanout, not the footprint of a transitively overlapping chain.
    /// Cross-file transforms still charge their entire footprint separately.
    pub fn for_steps<'s>(steps: impl IntoIterator<Item = &'s [Rect]>, table_bytes: usize) -> Result<Self> {
        use std::collections::BTreeMap;
        let mut extents = BTreeMap::<std::path::PathBuf, Vec<(u64, u64, usize)>>::new();
        let (mut total, mut fallback, mut largest) = (0usize, 0usize, 0usize);
        for rects in steps {
            let bytes = rects.iter().try_fold(0usize, |sum, rect| sum.checked_add(rect.bytes())
                .context("dense step size overflow"))?;
            total = total.checked_add(bytes).context("dense staging footprint overflow")?;
            largest = largest.max(bytes);
            let mut same_file = !rects.is_empty();
            let mut start = u64::MAX;
            let mut end = 0;
            for (i, rect) in rects.iter().enumerate() {
                ensure!(!rect.rows.is_empty() && !rect.cols.is_empty() && rect.cols.end <= rect.row_bytes,
                    "invalid staged rectangle");
                let first = rect.base.checked_add((rect.rows.start * rect.row_bytes + rect.cols.start) as u64)
                    .context("dense source start overflow")?;
                if i > 0 && rect.path != rects[0].path { same_file = false; }
                start = start.min(first);
                end = end.max(rect.base.checked_add(((rect.rows.end - 1) * rect.row_bytes + rect.cols.end) as u64)
                    .context("dense source end overflow")?);
            }
            if same_file {
                // A strided or multi-rectangle transform stays open throughout
                // its source envelope; holes can only make this bound larger.
                extents.entry(rects[0].path.clone()).or_default().push((start, end, bytes));
            } else {
                fallback = fallback.checked_add(bytes).context("dense fallback staging overflow")?;
            }
        }
        let (mut fanout, mut frontiers) = (0usize, 0usize);
        for entries in extents.values() {
            // End events precede starts: touching half-open windows do not overlap.
            let mut events = Vec::with_capacity(entries.len() * 2);
            for &(first, last, bytes) in entries {
                events.push((first, true, bytes));
                events.push((last, false, bytes));
            }
            events.sort_unstable();
            let (mut active, mut bytes, mut peak) = (0usize, 0usize, 0usize);
            for (_, start, size) in events {
                if start {
                    active += 1;
                    bytes = bytes.checked_add(size).context("dense overlap staging overflow")?;
                    fanout = fanout.max(active);
                    peak = peak.max(bytes);
                } else { active -= 1; bytes -= size; }
            }
            frontiers = frontiers.checked_add(peak).context("dense frontier staging overflow")?;
        }
        // A delayed ring slot can strand windows on either side of its source
        // interval for each overlapping recipe. Completed buffers stay in the
        // pool only while the same bound has room; allocation evicts them first.
        let window = cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES.checked_add(largest.checked_mul(2)
            .context("dense boundary staging overflow")?).and_then(|bytes|
                bytes.checked_mul(cuteafd_ffi::push_ring::DEFAULT_SLOTS)).and_then(|bytes|
                bytes.checked_mul(fanout)).context("dense ring staging overflow")?;
        let staging_bytes = fallback.checked_add(window).and_then(|bytes| bytes.checked_add(frontiers))
            .context("dense pinned staging overflow")?.min(total);
        let bound = Self { staging_bytes, largest_step: largest, table_bytes };
        bound.bytes()?;
        Ok(bound)
    }
    pub fn bytes(self) -> Result<usize> {
        self.staging_bytes.checked_add(self.table_bytes).context("dense pinned staging overflow")
    }
}

/// One GPU's operands and steps in its rank's logical space.
pub(crate) struct RankLayout {
    pub device: i32,
    /// (logical start, operand), ascending, device space `[0, base)`.
    pub operands: Vec<(u64, Operand)>,
    pub host_operands: Vec<(u64, HostOperand)>,
    /// (start relative to `base`, step), ascending.
    pub steps: Vec<(u64, Step)>,
    pub base: u64,
    pub host_bytes: u64,
    /// Device-to-device transforms of this GPU's landed operands, run at Done.
    pub finishes: Vec<Finish>,
    /// Final views generated by typed load finishes, not network destinations.
    pub generated: Vec<CuteafdDeviceBuffer>,
    pub host_staging: HostStaging,
}

impl RankLayout {
    /// `device`'s records in loader order: 256-byte aligned with a gap byte
    /// between neighbours, so no slot fragment spans two of them.
    pub fn new(operands: Vec<Operand>, steps: Vec<Step>, device: i32) -> Result<Self> {
        let mut operands = operands;
        let mut transformed = Vec::new();
        for step in steps.into_iter().filter(|s| s.device == device) {
            if step.jobs.iter().all(|job| matches!(job, Job::Upload { .. })) && !step.jobs.is_empty() {
                for job in &step.jobs {
                    let Job::Upload { at, bytes, dst } = *job else { unreachable!() };
                    ensure!(bytes <= dst.bytes && at.checked_add(bytes).is_some_and(|end| end <= step.bytes()),
                        "direct upload outside its step");
                    let (mut source_at, mut lands) = (0usize, Vec::new());
                    for rect in &step.rects {
                        let (lo, hi) = (at.max(source_at), (at + bytes).min(source_at + rect.bytes()));
                        if lo < hi {
                            let (lo, hi) = (lo - source_at, hi - source_at);
                            if lo % rect.width() == 0 && hi % rect.width() == 0 {
                                lands.push((rect.sub(lo / rect.width()..hi / rect.width()), source_at + lo - at));
                                source_at += rect.bytes();
                                continue;
                            }
                            let mut cursor = lo;
                            while cursor < hi {
                                let row = cursor / rect.width();
                                let column = cursor % rect.width();
                                let end = hi.min((row + 1) * rect.width());
                                let piece = Rect { cols: rect.cols.start + column..rect.cols.start + column + end - cursor,
                                    ..rect.sub(row..row + 1) };
                                lands.push((piece, source_at + cursor - at));
                                cursor = end;
                            }
                        }
                        source_at += rect.bytes();
                    }
                    operands.push(Operand { device, buffer: dst, lands, bytes });
                }
            } else { transformed.push(step); }
        }
        let mut placed = Vec::new();
        let mut cursor = 0u64;
        for operand in operands.into_iter().filter(|o| o.device == device) {
            ensure!(operand.bytes > 0, "empty pushed operand");
            let start = cursor.next_multiple_of(256);
            cursor = start + operand.bytes as u64 + 1;
            placed.push((start, operand));
        }
        let base = cursor.next_multiple_of(256);
        let mut staged = Vec::new();
        let mut cursor = 0u64;
        for step in transformed {
            let start = cursor.next_multiple_of(256);
            cursor = start + step.bytes() as u64 + 1;
            staged.push((start, step));
        }
        let mut table_bytes = 0;
        for (_, step) in &staged {
            ensure!(step.bytes() > 0 && step.bytes() <= STEP_BYTES, "dense step exceeds bounded staging");
            for job in &step.jobs {
                let bytes = match job {
                    Job::Quant { rows, layout, .. } =>
                        crate::shared::fp8_load_quant::quant_table_bytes(rows.len(), *layout)?,
                    // BF16 -> F32 input, coefficient pairs, then two output vectors.
                    Job::ResidualGate { .. } => step.bytes().checked_mul(10)
                        .context("residual coefficient host scratch overflow")?,
                    Job::NarrowI64I32 { .. } => 4,
                    Job::ScaleCodes { .. } => crate::shared::fp8_load_quant::scale_code_table_bytes(1)?,
                    _ => 0,
                };
                table_bytes = table_bytes.max(bytes);
            }
        }
        let host_staging = HostStaging::for_steps(staged.iter().map(|(_, step)| step.rects.as_slice()), table_bytes)?;
        host_staging.bytes()?;
        Ok(Self { device, host_operands: Vec::new(), operands: placed, steps: staged, base, host_bytes: if cursor == 0 { 0 } else { cursor },
            finishes: Vec::new(), generated: Vec::new(), host_staging })
    }

    pub fn with_hosts(mut self, hosts: Vec<HostOperand>) -> Result<Self> {
        for host in hosts {
            ensure!(host.device == self.device, "host operand belongs to another receiver");
            let at = self.host_bytes.next_multiple_of(256);
            self.host_bytes = at.checked_add(host.rect.bytes() as u64 + 1).context("host landing overflow")?;
            self.host_operands.push((at, host));
        }
        Ok(self)
    }

    /// [`Self::new`] with `device`'s finishes from `finishes`.
    pub fn with_finishes(mut self, finishes: &[Finish]) -> Self {
        self.finishes = finishes.iter().filter(|f| f.device() == self.device).cloned().collect();
        self.generated = self.finishes.iter().filter_map(|finish| match finish {
            Finish::PaddedTranspose { output, .. } => Some(*output), _ => None,
        }).collect();
        self
    }

    /// The rank's entries as a device-free plan: operands from 0, steps from
    /// the `host_base` the group driver passes (`base` when alone).
    pub fn plan(&self) -> super::push::DensePlan {
        let operands: Vec<(u64, Vec<(Rect, usize)>)> = self.operands.iter()
            .map(|(start, o)| (*start, o.lands.clone())).collect();
        let steps: Vec<(u64, Vec<Rect>)> = self.steps.iter().map(|(start, s)| (*start, s.rects.clone())).collect();
        let hosts = self.host_operands.iter().map(|(at, host)| (*at, host.rect.clone())).collect::<Vec<_>>();
        super::push::DensePlan { base: self.base, host_bytes: self.host_bytes, host_staging: self.host_staging, peer_copies: Vec::new(),
            append: Box::new(move |builder, rank, host_base| {
                for (start, lands) in &operands {
                    for (rect, at) in lands { append(rect, builder, rank, start + *at as u64)?; }
                }
                for (at, rect) in &hosts { append(rect, builder, rank, host_base + at)?; }
                for (start, rects) in &steps {
                    let mut at = host_base + start;
                    for rect in rects { append(rect, builder, rank, at)?; at += rect.bytes() as u64; }
                }
                Ok(())
            }) }
    }

    /// This rank's checked entries alone, in a group of `world` ranks.
    pub fn checked(&self, root: &std::path::Path, world: usize, rank: usize) -> Result<CheckedPlan> {
        let mut arenas = vec![0; world];
        *arenas.get_mut(rank).context("coordinator rank outside group")? = self.base + self.host_bytes;
        let mut builder = Builder::new(root, arenas);
        (self.plan().append)(&mut builder, u32::try_from(rank)?, self.base)?;
        Ok(builder.finish()?)
    }
}

struct VerifiedPushBlock {
    logical_start: u64,
    logical_end: u64,
    device_buffer: CuteafdDeviceBuffer,
    device_offset: usize,
    checksums: std::sync::Arc<cuteafd_loader::plan::exlr8::v4::DenseBlockChecksums>,
    block_index: usize,
    state: PushBlockState,
}

enum PushBlockState {
    Pending,
    Streaming {
        next_offset: u64,
        hasher: cuteafd_loader::plan::exlr8::v4::DenseBlockByteHasher,
    },
    DeferredD2h,
    Verified,
}

/// Inline push-ring `xxh64` verifier for full-width block-aligned native EXLR8 v4
/// `dense/` BF16 operands. Sequential ring fragments hash zero-copy in host RAM;
/// out-of-order fragments fall back to bounded per-block D2H verification before `Done`.
struct PushBlockVerifier {
    blocks: Vec<VerifiedPushBlock>,
}

impl PushBlockVerifier {
    fn new(
        layout: &RankLayout,
        index: &cuteafd_loader::plan::exlr8::v4::DenseChecksumIndex,
        allow_split_rects: bool,
    ) -> Result<Self> {
        use cuteafd_loader::plan::exlr8::v4::{DENSE_BLOCK_ROWS};
        let mut blocks = Vec::new();
        for (operand_start, operand) in &layout.operands {
            for (rect, at) in &operand.lands {
                let Some(cs) = index.get(&rect.path, rect.base) else { continue; };
                ensure!(
                    rect.row_bytes == cs.row_bytes
                        && !rect.rows.is_empty()
                        && !rect.cols.is_empty()
                        && rect.rows.end <= cs.total_rows
                        && rect.cols.end <= rect.row_bytes,
                    "{}: dense push rectangle outside matrix bounds",
                    rect.name
                );
                if rect.width() == cs.row_bytes && cs.is_block_aligned(rect.rows.clone()) {
                    let first_block = rect.rows.start / DENSE_BLOCK_ROWS;
                    let last_block = (rect.rows.end - 1) / DENSE_BLOCK_ROWS;
                    let mut rel_bytes = 0usize;
                    for block_index in first_block..=last_block {
                        let block_bytes = cs.block_byte_len(block_index)?;
                        let device_offset = at
                            .checked_add(rel_bytes)
                            .context("push dense block device offset overflow")?;
                        let logical_start = operand_start
                            .checked_add(device_offset as u64)
                            .context("push dense block logical start overflow")?;
                        let logical_end = logical_start
                            .checked_add(block_bytes as u64)
                            .context("push dense block logical end overflow")?;
                        blocks.push(VerifiedPushBlock {
                            logical_start,
                            logical_end,
                            device_buffer: operand.buffer,
                            device_offset,
                            checksums: cs.clone(),
                            block_index,
                            state: PushBlockState::Pending,
                        });
                        rel_bytes = rel_bytes
                            .checked_add(block_bytes)
                            .context("push dense block span overflow")?;
                    }
                    ensure!(
                        rel_bytes == rect.bytes(),
                        "{}: dense push block coverage {} differs from rect bytes {}",
                        rect.name,
                        rel_bytes,
                        rect.bytes()
                    );
                } else {
                    ensure!(
                        allow_split_rects,
                        "single-rank dense push cannot defer split/unaligned block verification for {}",
                        rect.name
                    );
                }
            }
        }
        blocks.sort_unstable_by_key(|b| b.logical_start);
        for pair in blocks.windows(2) {
            ensure!(
                pair[0].logical_end <= pair[1].logical_start,
                "overlapping dense push verification blocks"
            );
        }
        Ok(Self { blocks })
    }

    fn inspect(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        use cuteafd_loader::plan::exlr8::v4::DenseBlockByteHasher;
        let frag_end = offset
            .checked_add(bytes.len() as u64)
            .context("push dense fragment end overflow")?;
        let mut idx = self.blocks.partition_point(|b| b.logical_end <= offset);
        while idx < self.blocks.len() && self.blocks[idx].logical_start < frag_end {
            let block = &mut self.blocks[idx];
            let lo = offset.max(block.logical_start);
            let hi = frag_end.min(block.logical_end);
            let slice = &bytes[usize::try_from(lo - offset)?..usize::try_from(hi - offset)?];
            match &mut block.state {
                PushBlockState::Pending => {
                    if lo == block.logical_start {
                        let mut hasher =
                            DenseBlockByteHasher::new(block.checksums.clone(), block.block_index)?;
                        if hasher.update(slice)? {
                            block.state = PushBlockState::Verified;
                        } else {
                            block.state = PushBlockState::Streaming {
                                next_offset: hi,
                                hasher,
                            };
                        }
                    } else {
                        block.state = PushBlockState::DeferredD2h;
                    }
                }
                PushBlockState::Streaming { next_offset, hasher } => {
                    if lo == *next_offset {
                        if hasher.update(slice)? {
                            block.state = PushBlockState::Verified;
                        } else {
                            *next_offset = hi;
                        }
                    } else {
                        block.state = PushBlockState::DeferredD2h;
                    }
                }
                PushBlockState::DeferredD2h => {}
                PushBlockState::Verified => {
                    anyhow::bail!(
                        "duplicate push fragment overlapped already-verified block {} of {}:{}",
                        block.block_index,
                        block.checksums.shard,
                        block.checksums.stem
                    );
                }
            }
            idx += 1;
        }
        Ok(())
    }

    fn finish(self, device: Device<'_>) -> Result<()> {
        let mut readback = Vec::new();
        for block in self.blocks {
            match block.state {
                PushBlockState::Verified => {}
                PushBlockState::DeferredD2h => {
                    let len = usize::try_from(block.logical_end - block.logical_start)?;
                    readback.resize(len, 0);
                    // SAFETY: `device_offset + len` lies inside the live drained operand buffer.
                    let slice_buf = CuteafdDeviceBuffer {
                        ptr: unsafe { block.device_buffer.ptr.cast::<u8>().add(block.device_offset) }.cast(),
                        bytes: len,
                        ..block.device_buffer
                    };
                    device.run(|| device.library.copy_d2h_quiescent(&mut readback[..len], slice_buf))?;
                    block.checksums.verify_block(block.block_index, &readback[..len])?;
                }
                PushBlockState::Pending | PushBlockState::Streaming { .. } => {
                    anyhow::bail!(
                        "dense push block {} of {}:{} was not completely verified before Done",
                        block.block_index,
                        block.checksums.shard,
                        block.checksums.stem
                    );
                }
            }
        }
        Ok(())
    }
}

/// A rank's operands as a push destination: device fragments land in the
/// operand allocations, host fragments fill their step's staging (taken from
/// a pool on its first fragment); a complete step runs its jobs at once and
/// returns its staging. Done requires exactly the planned footprint and every
/// step run; nothing reads these operands before commit.
pub(crate) struct DenseArena<'a> {
    device: Device<'a>,
    layout: RankLayout,
    expected: ExpectedCoverage,
    coverage: Coverage,
    kernels: LoadKernels<'a>,
    stream: *mut c_void,
    dense_checksums: Option<std::sync::Arc<cuteafd_loader::plan::exlr8::v4::DenseChecksumIndex>>,
    push_verifier: Option<PushBlockVerifier>,
    /// Open steps: index -> (staging, delivered bytes).
    open: std::collections::HashMap<usize, (HostAllocation<'a>, u64)>,
    pool: Vec<HostAllocation<'a>>,
    scratch: Option<crate::shared::memory::DeviceAllocation<'a>>,
    run: usize,
    /// Bytes of staging held by open steps now, and their peak.
    staged: u64,
    peak: u64,
    /// Bytes of staging allocated (open steps and the pool), and their peak.
    held: u64,
    peak_held: u64,
}

impl<'a> DenseArena<'a> {
    pub fn new(device: Device<'a>, layout: RankLayout, expected: ExpectedCoverage) -> Result<Self> {
        Self::new_with_checksums(device, layout, expected, None, false)
    }

    pub fn new_with_checksums(
        device: Device<'a>,
        layout: RankLayout,
        expected: ExpectedCoverage,
        dense_checksums: Option<std::sync::Arc<cuteafd_loader::plan::exlr8::v4::DenseChecksumIndex>>,
        allow_split_rects: bool,
    ) -> Result<Self> {
        ensure!(layout.device == device.id, "operand layout belongs to another GPU");
        let push_verifier = dense_checksums
            .as_ref()
            .map(|index| PushBlockVerifier::new(&layout, index, allow_split_rects))
            .transpose()?;
        for (index, output) in layout.generated.iter().enumerate() {
            let start = output.ptr as usize;
            let end = start.checked_add(output.bytes).context("generated load view pointer overflow")?;
            ensure!(output.device_id == device.id && output.bytes > 0 && !output.ptr.is_null()
                && layout.operands.iter().all(|(_, operand)| {
                    let from = operand.buffer.ptr as usize;
                    from.checked_add(operand.bytes).is_some_and(|until| end <= from || until <= start)
                }) && layout.generated[..index].iter().all(|prior| {
                    let from = prior.ptr as usize;
                    from.checked_add(prior.bytes).is_some_and(|until| end <= from || until <= start)
                }), "generated load view overlaps delivery or another finish destination");
        }
        let stream = device.run(|| device.library.cuda_stream_create_named("shared/coordinator-dense-upload"))?;
        let kernels = match LoadKernels::for_push(device.library, device.id) {
            Ok(kernels) => kernels,
            Err(error) => {
                // SAFETY: the stream was just created and has no work.
                device.run(|| unsafe { device.library.cuda_stream_destroy(stream) })?;
                return Err(error);
            }
        };
        Ok(Self { device, layout, expected, coverage: Coverage::default(), kernels, stream,
            dense_checksums, push_verifier,
            open: Default::default(), pool: Vec::new(), scratch: None, run: 0, staged: 0, peak: 0, held: 0, peak_held: 0 })
    }

    fn operand(&self, offset: u64, bytes: u64) -> Result<(CuteafdDeviceBuffer, usize)> {
        let index = self.layout.operands.partition_point(|(start, _)| *start <= offset).checked_sub(1)
            .context("fragment before the first operand")?;
        let (start, operand) = &self.layout.operands[index];
        let at = usize::try_from(offset - start)?;
        ensure!(at.checked_add(usize::try_from(bytes)?).is_some_and(|end| end <= operand.bytes),
            "fragment crosses an operand boundary");
        Ok((operand.buffer, at))
    }

    fn host(&self, offset: u64, bytes: u64) -> Option<(&HostOperand, usize)> {
        let relative = offset.checked_sub(self.layout.base)?;
        let index = self.layout.host_operands.partition_point(|(start, _)| *start <= relative).checked_sub(1)?;
        let (start, host) = &self.layout.host_operands[index];
        let at = usize::try_from(relative - start).ok()?;
        at.checked_add(usize::try_from(bytes).ok()?).filter(|&end| end <= host.rect.bytes())?;
        Some((host, at))
    }

    fn step(&self, offset: u64, bytes: u64) -> Result<(usize, usize)> {
        let relative = offset.checked_sub(self.layout.base).context("host fragment below the steps")?;
        let index = self.layout.steps.partition_point(|(start, _)| *start <= relative).checked_sub(1)
            .context("fragment before the first step")?;
        let (start, step) = &self.layout.steps[index];
        let at = usize::try_from(relative - start)?;
        ensure!(at.checked_add(usize::try_from(bytes)?).is_some_and(|end| end <= step.bytes()),
            "fragment crosses a step boundary");
        Ok((index, at))
    }
}

impl Drop for DenseArena<'_> {
    fn drop(&mut self) {
        let library = self.device.library;
        let stream = self.stream;
        // SAFETY: every job drains its stream before returning; this owner's
        // stream has no other users.
        let _ = self.device.run(|| unsafe {
            library.cuda_stream_synchronize(stream)?;
            library.cuda_stream_destroy(stream)
        }).map_err(|error| tracing::error!(%error, "coordinator dense stream teardown"));
    }
}

impl PushDestination for DenseArena<'_> {
    fn host_ready(&self) -> Vec<std::sync::Arc<std::sync::atomic::AtomicBool>> {
        self.layout.host_operands.iter().map(|(_, host)| host.landing.ready.clone()).collect()
    }
    type Delivered = ();
    fn belongs_to(&self, device: Device<'_>) -> bool {
        self.device.id == device.id && std::ptr::eq(self.device.library, device.library)
    }
    fn logical_bytes(&self) -> usize { (self.layout.base + self.layout.host_bytes) as usize }
    fn device_bytes(&self) -> usize { self.layout.base as usize }
    fn check_fragment(&self, offset: u64, bytes: u64) -> Result<()> {
        ensure!(bytes > 0 && self.expected.contains(offset, bytes), "fragment outside checked footprint");
        if offset < self.layout.base { self.operand(offset, bytes).map(|_| ()) } else if self.host(offset, bytes).is_some() { Ok(()) } else { self.step(offset, bytes).map(|_| ()) }
    }
    fn destination(&self, offset: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> {
        let (buffer, at) = self.operand(offset as u64, bytes as u64)?;
        // SAFETY: `at + bytes` lies inside this live operand allocation (checked above).
        Ok(CuteafdDeviceBuffer { ptr: unsafe { buffer.ptr.cast::<u8>().add(at).cast() }, bytes, ..buffer })
    }
    fn inspect_device_fragment(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        if let Some(verifier) = &mut self.push_verifier {
            verifier.inspect(offset, bytes)?;
        }
        Ok(())
    }
    fn copy_validation(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        let length = bytes.len() as u64;
        ensure!(self.expected.contains(offset, length), "staged fragment outside checked footprint");
        if let Some((host, at)) = self.host(offset, length) {
            crate::shared::memory::load_timing::push(bytes.len(), || host.landing.copy(at, bytes))?;
            return self.expected.record(&mut self.coverage, offset, length);
        }
        let (index, at) = self.step(offset, length)?;
        let need = self.layout.steps[index].1.bytes();
        if !self.open.contains_key(&index) {
            let staging = match self.pool.iter().position(|s| s.buffer.bytes == need) {
                Some(found) => self.pool.swap_remove(found),
                None => {
                    // Keep reusable buffers up to the open-window high water, not the
                    // theoretical frontier. An arriving step can always grow the pool.
                    let cache_ceiling = self.peak.max(self.staged + need as u64);
                    while self.held + need as u64 > cache_ceiling {
                        let Some(unused) = self.pool.pop() else { break; };
                        self.held -= unused.buffer.bytes as u64;
                        drop(unused);
                    }
                    let allocation = HostAllocation::new(self.device.library, need,
                        crate::shared::memory::tag(crate::shared::memory::MemoryKind::Staging, "staging/coordinator-dense"))
                        .map_err(|source| super::push::PushStartupError::StagingAllocation {
                            device: self.device.id, bytes: need, owner: "dense transform", source: source.into(),
                        })?;
                    self.held += need as u64;
                    self.peak_held = self.peak_held.max(self.held);
                    allocation
                }
            };
            self.staged += staging.buffer.bytes as u64;
            self.peak = self.peak.max(self.staged);
            self.open.insert(index, (staging, 0));
        }
        let (staging, delivered) = self.open.get_mut(&index).context("open step")?;
        crate::shared::memory::load_timing::push(bytes.len(), ||
            staging.bytes_mut()[at..at + bytes.len()].copy_from_slice(bytes));
        *delivered += length;
        self.expected.record(&mut self.coverage, offset, length)?;
        if *delivered == need as u64 {
            let (staging, _) = self.open.remove(&index).context("complete step")?;
            let (library, stream, step) = (self.device.library, self.stream, &self.layout.steps[index].1);
            if let Some(checksums) = &self.dense_checksums {
                let mut rect_at = 0usize;
                for rect in &step.rects {
                    let rect_end = rect_at + rect.bytes();
                    if let Some(cs) = checksums.get(&rect.path, rect.base) {
                        ensure!(
                            rect.width() == cs.row_bytes && cs.is_block_aligned(rect.rows.clone()),
                            "dense push step {} must stage full block-aligned rows for xxh64 verification",
                            rect.name
                        );
                        cs.verify_rows(rect.rows.start, &staging.bytes()[rect_at..rect_end])?;
                    }
                    rect_at = rect_end;
                }
            }
            let (kernels, scratch) = (&mut self.kernels, &mut self.scratch);
            self.device.run(|| step.run(kernels, library, &staging.bytes()[..need], stream, scratch))?;
            self.run += 1;
            self.staged -= staging.buffer.bytes as u64;
            self.pool.push(staging);
        }
        Ok(())
    }
    fn copied(&mut self, offset: u64, bytes: u64) -> Result<()> {
        ensure!(offset + bytes <= self.layout.base && self.expected.contains(offset, bytes),
            "completed fragment is outside checked plan footprint");
        self.expected.record(&mut self.coverage, offset, bytes)
    }
    fn done(mut self) -> Result<()> {
        ensure!(self.expected.complete(&self.coverage), "rank Done before all planned operand bytes completed");
        ensure!(self.open.is_empty() && self.run == self.layout.steps.len(), "rank Done before every staged step ran");
        if let Some(verifier) = self.push_verifier.take() {
            verifier.finish(self.device)?;
        }
        let (library, stream) = (self.device.library, self.stream);
        let finished = std::time::Instant::now();
        self.device.run(|| {
            for finish in &self.layout.finishes { finish.run(library, stream)?; }
            // SAFETY: the finishes' buffers are this rank's live operand allocations.
            unsafe { library.cuda_stream_synchronize(stream) }
        })?;
        let finish_ms = finished.elapsed().as_secs_f64() * 1e3;
        tracing::info!(device = self.device.id, operands = self.layout.operands.len(), steps = self.run,
            host_operands = self.layout.host_operands.len(),
            host_operand_bytes = self.layout.host_operands.iter().map(|(_, h)| h.rect.bytes() as u64).sum::<u64>(),
            finishes = self.layout.finishes.len(), finish_ms,
            peak_staged_bytes = self.peak, peak_pinned_bytes = self.peak_held,
            peak_staged_mib = self.peak as f64 / (1u64 << 20) as f64,
            peak_pinned_mib = self.peak_held as f64 / (1u64 << 20) as f64, "coordinator dense rank delivered");
        #[cfg(test)]
        testing::PEAKS.with(|p| p.borrow_mut().push((self.peak, self.peak_held)));
        Ok(())
    }
}

/// Both of `devices`' (one or two GPUs) plans and destinations, as ranks
/// `sparks..`.
#[allow(clippy::type_complexity)]
pub(crate) fn plan_ranks<'a>(snapshot: &std::path::Path, operands: Vec<Operand>, steps: Vec<Step>,
    devices: &[Device<'a>], sparks: usize)
    -> Result<(Vec<super::push::DensePlan>, Vec<DenseArena<'a>>)> {
    plan_records(snapshot, Records { operands, steps, ..Default::default() }, devices, sparks)
}

/// [`plan_ranks`] for a whole record set (each GPU's finishes run at its Done).
#[allow(clippy::type_complexity)]
pub(crate) fn plan_records<'a>(snapshot: &std::path::Path, records: Records,
    devices: &[Device<'a>], sparks: usize)
    -> Result<(Vec<super::push::DensePlan>, Vec<DenseArena<'a>>)> {
    plan_records_with_checksums(snapshot, records, devices, sparks, None)
}

/// [`plan_records`] with optional native EXLR8 v4 `dense/` BF16 block `xxh64` verification.
#[allow(clippy::type_complexity)]
pub(crate) fn plan_records_with_checksums<'a>(snapshot: &std::path::Path, records: Records,
    devices: &[Device<'a>], sparks: usize,
    dense_checksums: Option<std::sync::Arc<cuteafd_loader::plan::exlr8::v4::DenseChecksumIndex>>)
    -> Result<(Vec<super::push::DensePlan>, Vec<DenseArena<'a>>)> {
    let Records { operands, host_operands, steps, finishes, peer_copies } = records;
    ensure!(peer_copies.iter().all(|copy| devices.iter().any(|d| d.id == copy.source_device)
        && devices.iter().any(|d| d.id == copy.destination_device)), "peer load copy outside the push group");
    ensure!(finishes.iter().all(|f| devices.iter().any(|d| d.id == f.device())),
        "dense finish on a GPU outside the push group");
    let (root, _) = cuteafd_loader::push_load::namespace(snapshot)?;
    let world = sparks + devices.len();
    let allow_split_rects = devices.len() > 1;
    let mut operands = operands;
    let mut hosts = host_operands;
    let mut steps = steps;
    let mut out = (Vec::new(), Vec::new());
    for (gpu, device) in devices.iter().enumerate() {
        let (mine, rest): (Vec<_>, Vec<_>) = operands.into_iter().partition(|o| o.device == device.id);
        operands = rest;
        let (my_steps, rest): (Vec<_>, Vec<_>) = steps.into_iter().partition(|s| s.device == device.id);
        steps = rest;
        let (my_hosts, rest): (Vec<_>, Vec<_>) = hosts.into_iter().partition(|h| h.device == device.id);
        hosts = rest;
        let layout = RankLayout::new(mine, my_steps, device.id)?.with_finishes(&finishes).with_hosts(my_hosts)?;
        let checked = layout.checked(&root, world, sparks + gpu)?;
        ensure!(checked.plan.files.iter().all(|f| cuteafd_loader::push_load::is_push_shard(&root.join(f))),
            "coordinator dense source is not a SparkNest shard");
        let expected = ExpectedCoverage::from_plan(&checked, u32::try_from(sparks + gpu)?)?;
        let mut plan = layout.plan();
        plan.peer_copies = peer_copies.iter().filter(|copy| copy.destination_device == device.id).cloned().collect();
        out.0.push(plan);
        out.1.push(DenseArena::new_with_checksums(
            *device,
            layout,
            expected,
            dense_checksums.clone(),
            allow_split_rects,
        )?);
    }
    ensure!(operands.is_empty() && steps.is_empty() && hosts.is_empty(), "dense records on a GPU outside the push group");
    Ok(out)
}

/// Verify TP2 split-within-block native EXLR8 v4 `dense/` BF16 matrices (e.g.,
/// column-sharded `o_proj`/`mlp.down_proj` and sub-block `b_proj`) directly from the
/// pushed GPU allocations before weights are published — zero mount/disk re-reads.
pub(crate) fn verify_split_pushed_dense_blocks(
    devices: &[Device<'_>],
    records: &Records,
    index: &cuteafd_loader::plan::exlr8::v4::DenseChecksumIndex,
) -> Result<()> {
    use cuteafd_loader::plan::exlr8::v4::{DenseBlockChecksums, DENSE_BLOCK_ROWS};
    use std::collections::{BTreeMap, BTreeSet};

    struct SplitPiece<'r> {
        device_id: i32,
        buffer: CuteafdDeviceBuffer,
        land_offset: usize,
        rect: &'r Rect,
    }

    for host in &records.host_operands {
        if let Some(cs) = index.get(&host.rect.path, host.rect.base) {
            ensure!(
                host.rect.width() == cs.row_bytes && cs.is_block_aligned(host.rect.rows.clone()),
                "unsupported split dense host operand {}",
                host.rect.name
            );
        }
    }

    let mut grouped: BTreeMap<
        (std::path::PathBuf, u64),
        (std::sync::Arc<DenseBlockChecksums>, Vec<SplitPiece<'_>>),
    > = BTreeMap::new();

    for operand in &records.operands {
        for (rect, at) in &operand.lands {
            let Some(cs) = index.get(&rect.path, rect.base) else { continue; };
            if rect.width() == cs.row_bytes && cs.is_block_aligned(rect.rows.clone()) {
                // Already verified inline per rank by `DenseArena::PushBlockVerifier`.
                continue;
            }
            grouped
                .entry((rect.path.clone(), rect.base))
                .or_insert_with(|| (cs.clone(), Vec::new()))
                .1
                .push(SplitPiece {
                    device_id: operand.device,
                    buffer: operand.buffer,
                    land_offset: *at,
                    rect,
                });
        }
    }

    let mut full_block = Vec::<u8>::new();
    let mut piece_buf = Vec::<u8>::new();
    for (_, (cs, pieces)) in grouped {
        let mut touched_blocks = BTreeSet::new();
        for piece in &pieces {
            let enclosing = cs.enclosing_row_range(piece.rect.rows.clone())?;
            let first = enclosing.start / DENSE_BLOCK_ROWS;
            let last = (enclosing.end - 1) / DENSE_BLOCK_ROWS;
            for b in first..=last {
                touched_blocks.insert(b);
            }
        }
        for block_index in touched_blocks {
            let block_rows = cs.block_row_range(block_index)?;
            let block_bytes = block_rows
                .len()
                .checked_mul(cs.row_bytes)
                .context("split dense block extent overflow")?;
            full_block.resize(block_bytes, 0);
            let mut row_intervals: Vec<Vec<std::ops::Range<usize>>> =
                vec![Vec::new(); block_rows.len()];

            for piece in &pieces {
                let r_lo = block_rows.start.max(piece.rect.rows.start);
                let r_hi = block_rows.end.min(piece.rect.rows.end);
                if r_lo >= r_hi {
                    continue;
                }
                let rows_n = r_hi - r_lo;
                let width = piece.rect.width();
                let byte_len = rows_n
                    .checked_mul(width)
                    .context("split dense piece byte extent overflow")?;
                let dev_offset = piece
                    .land_offset
                    .checked_add((r_lo - piece.rect.rows.start) * width)
                    .context("split dense piece device offset overflow")?;
                ensure!(
                    dev_offset + byte_len <= piece.buffer.bytes,
                    "split dense verification slice outside device buffer"
                );
                piece_buf.resize(byte_len, 0);
                let device = devices
                    .iter()
                    .find(|d| d.id == piece.device_id)
                    .with_context(|| format!("missing device {} for split dense verification", piece.device_id))?;
                // SAFETY: `dev_offset + byte_len` lies inside the live drained GPU allocation.
                let slice_buf = CuteafdDeviceBuffer {
                    ptr: unsafe { piece.buffer.ptr.cast::<u8>().add(dev_offset) }.cast(),
                    bytes: byte_len,
                    ..piece.buffer
                };
                device.run(|| device.library.copy_d2h_quiescent(&mut piece_buf[..byte_len], slice_buf))?;
                for r in 0..rows_n {
                    let rel_row = r_lo - block_rows.start + r;
                    let dst_off = rel_row * cs.row_bytes + piece.rect.cols.start;
                    full_block[dst_off..dst_off + width]
                        .copy_from_slice(&piece_buf[r * width..(r + 1) * width]);
                    row_intervals[rel_row].push(piece.rect.cols.clone());
                }
            }

            for (rel_row, intervals) in row_intervals.iter_mut().enumerate() {
                intervals.sort_unstable_by_key(|range| range.start);
                let mut cursor = 0usize;
                for range in intervals.iter() {
                    ensure!(
                        range.start == cursor && range.start < range.end,
                        "{}:{} split push block {block_index} row {} has gap/overlap at byte {cursor} (got {:?})",
                        cs.shard,
                        cs.stem,
                        block_rows.start + rel_row,
                        range
                    );
                    cursor = range.end;
                }
                ensure!(
                    cursor == cs.row_bytes,
                    "{}:{} split push block {block_index} row {} incomplete ({cursor}/{} B)",
                    cs.shard,
                    cs.stem,
                    block_rows.start + rel_row,
                    cs.row_bytes
                );
            }

            cs.verify_block(block_index, &full_block[..block_bytes])?;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod testing {
    use anyhow::Result;

    thread_local! {
        /// (peak staged, peak pinned) bytes of each delivered dense rank on this thread.
        pub(crate) static PEAKS: std::cell::RefCell<Vec<(u64, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    use std::os::unix::fs::FileExt;

    #[test]
    fn streamed_overlap_reverse_and_random_slots_keep_real_arena_within_charge() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.quiet_events(&library, true)?;
        let source = tempfile::tempdir_in(fixture.directory())?;
        let path = source.path().join("overlapping-k6");
        let file = std::fs::File::create(&path)?;
        let (count, bytes, stride) = (1024usize, 2usize << 20, 1usize << 20);
        file.set_len((count * stride + 2 * bytes) as u64)?;
        for (random, multi, strided) in [(false, false, false), (true, false, false),
            (false, true, false), (true, true, false), (false, true, true), (true, false, true)] {
            let steps = (0..count).map(|i| super::Step { device: 0,
                rects: if multi { (0..2).map(|half| super::Rect { name: format!("K6-{i}-{half}"),
                    path: path.clone(), base: (i * stride) as u64,
                    row_bytes: if strided { bytes } else { bytes / 2 },
                    rows: half..half + 1, cols: 0..bytes / 2 }).collect() }
                else { vec![super::Rect { name: format!("K6-{i}"), path: path.clone(),
                    base: (i * stride) as u64, row_bytes: if strided { bytes } else { bytes / 2 },
                    rows: 0..2, cols: 0..bytes / 2 }] },
                jobs: Vec::new() }).collect();
            let layout = super::RankLayout::new(Vec::new(), steps, 0)?;
            let charged = layout.host_staging.staging_bytes as u64;
            assert!(charged < (count * bytes) as u64);
            let checked = layout.checked(source.path(), 1, 0)?;
            let expected = super::ExpectedCoverage::from_plan(&checked, 0)?;
            let mut fragments = Vec::new();
            for (i, (offset, _)) in layout.steps.iter().enumerate() {
                for half in 0..2 {
                    fragments.push((i * stride + half * if strided { bytes } else { bytes / 2 },
                        layout.base + offset + (half * bytes / 2) as u64));
                }
            }
            fragments.sort_unstable();
            let device = super::Device { library: &library, id: 0 };
            let mut arena = super::DenseArena::new(device, layout, expected)?;
            let payload = vec![0u8; bytes / 2];
            let mut state = 0x517cc1b727220a95u64;
            let per_slot = cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES / payload.len();
            let slots = fragments.chunks(per_slot).collect::<Vec<_>>();
            let deliver = |arena: &mut super::DenseArena<'_>, slot: usize| -> Result<()> {
                for &(_, offset) in slots[slot] {
                    super::PushDestination::copy_validation(arena, offset, &payload)?;
                    assert_eq!(arena.held, arena.staged + arena.pool.iter().map(|p| p.buffer.bytes as u64).sum::<u64>());
                    assert!(arena.held <= charged, "open plus reusable pool exceeds admitted charge");
                }
                Ok(())
            };
            // Delay one actual 1 MiB slot across every refill. The remaining
            // 127 slots keep cycling; the hole's partial windows stay open.
            let delayed = 1;
            let mut pending = (0..slots.len()).filter(|&i| i != delayed).collect::<Vec<_>>();
            for batch in pending.chunks_mut(cuteafd_ffi::push_ring::DEFAULT_SLOTS - 1) {
                if random {
                    for i in (1..batch.len()).rev() {
                        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                        batch.swap(i, state as usize % (i + 1));
                    }
                } else { batch.reverse(); }
                for &slot in batch.iter() { deliver(&mut arena, slot)?; }
                assert!(!arena.open.is_empty() && arena.staged >= bytes as u64,
                    "delayed slot must retain partial windows through every refill");
            }
            let minimum_peak = if random { 32 * bytes } else { 2 * bytes };
            assert!(arena.peak >= minimum_peak as u64, "reordered slots must open a meaningful window");
            deliver(&mut arena, delayed)?;
            assert_eq!(arena.run, count);
            super::PushDestination::done(arena)?;
            PEAKS.with(|p| { p.take(); });
        }
        Ok(())
    }

    #[test]
    fn strided_and_multi_rect_staging_use_source_window_bounds() -> Result<()> {
        use crate::shared::experts::rtx::dense::{HostStaging, Rect};
        let make = |path: &str, base, rows, cols| Rect { name: "slice".into(), path: path.into(),
            base, row_bytes: 4096, rows, cols };
        let strided = (0..65536).map(|i| vec![make("shard", 0, i * 8..i * 8 + 8, 0..2048)])
            .collect::<Vec<_>>();
        let bound = HostStaging::for_steps(strided.iter().map(Vec::as_slice), 0)?;
        assert!(bound.staging_bytes < strided.len() * 16384 / 2);
        let multi = (0..65536).map(|i| vec![make("shard", 0, i * 8..i * 8 + 4, 0..1024),
            make("shard", 0, i * 8 + 4..i * 8 + 8, 2048..3072)]).collect::<Vec<_>>();
        let bound = HostStaging::for_steps(multi.iter().map(Vec::as_slice), 0)?;
        assert!(bound.staging_bytes < multi.len() * 8192 / 2);
        let cross = (0..8192).map(|i| vec![make("first", 0, i..i + 1, 0..1024),
            make("second", 0, i..i + 1, 0..1024)]).collect::<Vec<_>>();
        assert_eq!(HostStaging::for_steps(cross.iter().map(Vec::as_slice), 0)?.staging_bytes,
            cross.len() * 2048, "independent files keep the safe complete-footprint fallback");
        Ok(())
    }

    /// A one-source fake SparkNest for one rank: packs the rank's planned runs
    /// into ring slots in plan order, Filled per slot (each written only after its
    /// previous use was released), then Done.
    pub(crate) struct FakeRank {
        ring: std::fs::File,
        slot_bytes: usize,
        slots: Vec<Vec<u8>>,
        next: std::cell::Cell<usize>,
        released: std::cell::RefCell<std::collections::BTreeSet<u32>>,
        capacity: usize,
    }

    impl FakeRank {
        pub(crate) fn new(plan: &cuteafd_loader::push_load::builder::CheckedPlan, mount: &std::path::Path, rank: u32,
            ring: &cuteafd_ffi::push_ring::RegisteredRing<'_>) -> Result<Self> {
            use cuteafd_loader::push_load::slot;
            let slot_bytes = ring.slot_bytes();
            let sources = plan.plan.files.iter().map(|f| std::fs::File::open(mount.join(f))).collect::<std::io::Result<Vec<_>>>()?;
            let (mut slots, mut packer) = (Vec::new(), slot::Packer::new(vec![0; slot_bytes]));
            for entry in plan.plan.entries.iter().filter(|e| e.rank == rank) {
                let pattern = &plan.plan.patterns[entry.pattern as usize];
                for (src, dst) in pattern.runs() {
                    let mut run = vec![0u8; pattern.run as usize];
                    sources[entry.file as usize].read_exact_at(&mut run, entry.src_base + src)?;
                    let mut bytes = &run[..];
                    let mut at = entry.dst_base + dst;
                    while !bytes.is_empty() {
                        let n = packer.push(at, bytes);
                        if n == 0 { slots.push(packer.finish().0); packer = slot::Packer::new(vec![0; slot_bytes]); continue; }
                        at += n as u64;
                        bytes = &bytes[n..];
                    }
                }
            }
            if !packer.is_empty() { slots.push(packer.finish().0); }
            use std::os::fd::AsFd;
            Ok(Self { ring: std::fs::File::from(ring.fd().as_fd().try_clone_to_owned()?), slot_bytes, slots,
                next: std::cell::Cell::new(0), released: Default::default(), capacity: ring.slots() })
        }
    }

    impl crate::shared::memory::push_consumer::RankEvents for FakeRank {
        fn next(&self) -> std::io::Result<cuteafd_loader::push_load::proto::Event> {
            use cuteafd_loader::push_load::proto::Event;
            let i = self.next.get();
            let Some(bytes) = self.slots.get(i) else { return Ok(Event::Done) };
            let slot = (i % self.capacity) as u32;
            if i >= self.capacity && !self.released.borrow_mut().remove(&slot) {
                return Err(std::io::Error::other("fake source reused an unreleased slot"));
            }
            self.ring.write_all_at(bytes, slot as u64 * self.slot_bytes as u64)?;
            self.next.set(i + 1);
            Ok(Event::Filled { slot, len: bytes.len() as u32 })
        }
        fn try_next(&self) -> std::io::Result<cuteafd_loader::push_load::Poll> {
            // Slots fill only after releases: report empty while every slot is in flight.
            let i = self.next.get();
            if i < self.slots.len() && i >= self.capacity && !self.released.borrow().contains(&((i % self.capacity) as u32)) {
                return Ok(cuteafd_loader::push_load::Poll::Empty);
            }
            self.next().map(cuteafd_loader::push_load::Poll::Ready)
        }
        fn release(&self, slot: u32) -> std::io::Result<()> {
            self.released.borrow_mut().insert(slot);
            Ok(())
        }
    }

    /// Replays `layout`'s checked plan for group rank `rank` (of `world`)
    /// through a ring into a [`super::DenseArena`] on `device`, reading the
    /// sources under `root`.
    pub(crate) fn replay(device: crate::shared::memory::device::Device<'_>, layout: super::RankLayout,
        root: &std::path::Path, world: usize, rank: usize) -> Result<()> {
        let checked = layout.checked(root, world, rank)?;
        let expected = crate::shared::memory::weight_arena::ExpectedCoverage::from_plan(&checked, rank as u32)?;
        device.run(|| -> Result<()> {
            let ring = cuteafd_ffi::push_ring::RegisteredRing::new(device.library, 8,
                cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES, crate::shared::memory::TEST)?;
            let fake = FakeRank::new(&checked, root, rank as u32, &ring)?;
            let arena = super::DenseArena::new(device, layout, expected)?;
            crate::shared::memory::push_consumer::consume(device, arena, ring, fake, 8)
        })
    }

    fn write_padded_v4_dense_shard(
        path: &std::path::Path,
        metadata: std::collections::BTreeMap<String, String>,
        matrices: &[(&str, usize, usize, &[u8])],
    ) -> Result<()> {
        use cuteafd_loader::plan::exlr8::v4::{
            dense_block_xxh64, DATA_START, DENSE_BLOCK_ROWS, RECORD_CODE_BF16,
            RECORD_SIDE_REPLICATED,
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut mat_meta = serde_json::Map::new();
        for &(stem, _, _, _) in matrices {
            mat_meta.insert(
                stem.into(),
                serde_json::json!({"format": "bf16", "side": "replicated", "solve": "copy"}),
            );
        }
        let mut meta = serde_json::Map::new();
        for (k, v) in metadata {
            meta.insert(k, serde_json::Value::String(v));
        }
        meta.insert(
            "matrices".into(),
            serde_json::Value::String(serde_json::to_string(&mat_meta)?),
        );
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".into(), serde_json::Value::Object(meta));
        let mut offset = 0u64;
        let mut body = Vec::new();
        let mut add = |name: String, dtype: &str, shape: &[usize], bytes: &[u8]| {
            let start = offset;
            let end = start + bytes.len() as u64;
            header.insert(
                name,
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
            body.extend_from_slice(bytes);
            offset = end;
        };
        for &(stem, rows, cols, payload) in matrices {
            let row_bytes = cols * 2;
            assert_eq!(payload.len(), rows * row_bytes);
            add(format!("{stem}.bf16"), "BF16", &[rows, cols], payload);
            let record: [i64; 8] = [
                RECORD_CODE_BF16,
                rows as i64,
                cols as i64,
                RECORD_SIDE_REPLICATED,
                0,
                0,
                0,
                0,
            ];
            let rec_bytes: Vec<u8> = record.iter().flat_map(|w| w.to_le_bytes()).collect();
            add(format!("{stem}.record"), "I64", &[8], &rec_bytes);
            let blocks = rows.div_ceil(DENSE_BLOCK_ROWS);
            let mut cs_bytes = Vec::with_capacity(blocks * 8);
            for b in 0..blocks {
                let lo = b * DENSE_BLOCK_ROWS * row_bytes;
                let hi = ((b + 1) * DENSE_BLOCK_ROWS).min(rows) * row_bytes;
                cs_bytes.extend_from_slice(&dense_block_xxh64(&payload[lo..hi]).to_le_bytes());
            }
            add(format!("{stem}.checksum"), "U64", &[blocks], &cs_bytes);
        }
        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let target_header = (DATA_START as usize) - 8;
        assert!(header_bytes.len() <= target_header);
        header_bytes.resize(target_header, b' ');
        let mut out = Vec::with_capacity(DATA_START as usize + body.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&body);
        std::fs::write(path, out)?;
        Ok(())
    }

    #[test]
    fn native_exlr8_v4_dense_loader_verifies_xxh64_inline_and_fails_closed_on_1byte_flip() -> Result<()> {
        use crate::shared::memory::device::Allocation;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader::plan::{
            checkpoint::{Checkpoint, CheckpointView, CoreView},
            exlr8::v4::{FORMAT, MODEL, SCHEME, TENSOR_PREFIX},
        };
        use std::collections::BTreeMap;

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        for id in 0..2 {
            fixture.configure_memory(&library, id, 128 << 20)?;
        }

        let dir = tempfile::tempdir_in(fixture.directory())?;
        crate::commands::family::tests::seed_synthetic_kimi_exlr8_v4(dir.path())?;

        let pattern = |seed: u16, rows: usize, cols: usize| -> Vec<u8> {
            (0..rows * cols)
                .flat_map(|i| seed.wrapping_add((i as u16).wrapping_mul(31)).to_le_bytes())
                .collect()
        };
        let embed = pattern(0x3c00, 160, 32); // whole + 32-row tail block
        let res_proj = pattern(0x3d00, 1, 32); // Step (Job::Upload)
        let q_proj = pattern(0x3e00, 256, 32); // TP2 row-sharded (0..128 / 128..256)
        let o_proj = pattern(0x3f00, 256, 64); // TP2 column-sharded (cols 0..64 / 64..128)
        let b_proj = pattern(0x4000, 96, 32); // TP2 sub-block row-sharded (0..48 / 48..96)

        let mut vocab_meta = BTreeMap::from([
            ("format".into(), FORMAT.into()),
            ("scheme".into(), SCHEME.into()),
            ("model".into(), MODEL.into()),
            ("contents".into(), "vocab".into()),
            (
                "hf_names".into(),
                serde_json::json!({
                    "embed_tokens": "language_model.model.embed_tokens",
                    "output_attn_res_proj": "language_model.model.output_attn_res_proj",
                })
                .to_string(),
            ),
        ]);
        write_padded_v4_dense_shard(
            &dir.path().join("dense/exlr8-vocab.safetensors"),
            vocab_meta.clone(),
            &[
                ("embed_tokens", 160, 32, &embed),
                ("output_attn_res_proj", 1, 32, &res_proj),
            ],
        )?;
        let dense0_meta = BTreeMap::from([
            ("format".into(), FORMAT.into()),
            ("scheme".into(), SCHEME.into()),
            ("model".into(), MODEL.into()),
            ("contents".into(), "dense".into()),
            ("layer".into(), "0".into()),
            ("tensor_prefix".into(), TENSOR_PREFIX.into()),
        ]);
        write_padded_v4_dense_shard(
            &dir.path().join("dense/exlr8-dense-000.safetensors"),
            dense0_meta,
            &[
                ("self_attn.q_proj", 256, 32, &q_proj),
                ("self_attn.o_proj", 256, 64, &o_proj),
                ("self_attn.b_proj", 96, 32, &b_proj),
            ],
        )?;
        let _ = &mut vocab_meta;

        let view = CheckpointView::select_with_manifest(dir.path(), CoreView::Original, Some("k1p5"))?;
        let checkpoint = Checkpoint::open_view(&view)?;
        let checksum_index = checkpoint
            .dense_checksum_index()?
            .expect("native EXLR8 v4 checksum index");
        assert_eq!(checksum_index.len(), 5);

        let dev0 = super::Device { library: &library, id: 0 };
        let dev1 = super::Device { library: &library, id: 1 };
        let devices = [dev0, dev1];
        fn alloc<'a>(dev: super::Device<'a>, bytes: usize) -> Result<Allocation<'a>> {
            Allocation::new(dev, bytes, crate::shared::memory::TEST)
        }

        let embed_name = "language_model.model.embed_tokens.weight";
        let res_name = "language_model.model.output_attn_res_proj.weight";
        let q_name = "language_model.model.layers.0.self_attn.q_proj.weight";
        let o_name = "language_model.model.layers.0.self_attn.o_proj.weight";
        let b_name = "language_model.model.layers.0.self_attn.b_proj.weight";

        let build_records = |load: &super::DenseLoad<'_>| -> Result<Vec<Allocation<'_>>> {
            let mut owners = Vec::new();
            // Whole matrix with partial tail block.
            let r_embed = super::Rect::tensor(&checkpoint, embed_name, None, None)?;
            let a_embed = alloc(dev0, r_embed.bytes())?;
            load.operand(super::Operand {
                device: 0,
                buffer: a_embed.buffer,
                lands: vec![(r_embed, 0)],
                bytes: a_embed.buffer.bytes,
            })?;
            owners.push(a_embed);
            // Step matrix (stays class-3 in RankLayout::new so DenseArena::copy_validation runs).
            let r_res = super::Rect::tensor(&checkpoint, res_name, None, None)?;
            let a_res = alloc(dev0, r_res.bytes())?;
            load.step(
                super::Step {
                    device: 0,
                    rects: vec![r_res],
                    jobs: vec![
                        super::Job::Equal { at: 0, with: 0, bytes: a_res.buffer.bytes },
                        super::Job::Upload { at: 0, bytes: a_res.buffer.bytes, dst: a_res.buffer },
                    ],
                },
                std::ptr::null_mut(),
            )?;
            owners.push(a_res);
            // TP2 row-sharded q_proj.
            for (rank, dev) in devices.iter().enumerate() {
                let r_q = super::Rect::tensor(&checkpoint, q_name, Some(rank * 128..(rank + 1) * 128), None)?;
                let a_q = alloc(*dev, r_q.bytes())?;
                load.operand(super::Operand {
                    device: dev.id,
                    buffer: a_q.buffer,
                    lands: vec![(r_q, 0)],
                    bytes: a_q.buffer.bytes,
                })?;
                owners.push(a_q);
            }
            // TP2 column-sharded o_proj.
            for (rank, dev) in devices.iter().enumerate() {
                let r_o = super::Rect::tensor(&checkpoint, o_name, None, Some(rank * 64..(rank + 1) * 64))?;
                let a_o = alloc(*dev, r_o.bytes())?;
                load.operand(super::Operand {
                    device: dev.id,
                    buffer: a_o.buffer,
                    lands: vec![(r_o, 0)],
                    bytes: a_o.buffer.bytes,
                })?;
                owners.push(a_o);
            }
            // TP2 sub-block row-sharded b_proj (0..48 on rank 0, 48..96 on rank 1).
            for (rank, dev) in devices.iter().enumerate() {
                let r_b = super::Rect::tensor(&checkpoint, b_name, Some(rank * 48..(rank + 1) * 48), None)?;
                let a_b = alloc(*dev, r_b.bytes())?;
                load.operand(super::Operand {
                    device: dev.id,
                    buffer: a_b.buffer,
                    lands: vec![(r_b, 0)],
                    bytes: a_b.buffer.bytes,
                })?;
                owners.push(a_b);
            }
            Ok(owners)
        };

        // Helper to replay a recorded push plan through DenseArena + FakeRank + split verifier.
        let run_push = |reverse_slots: bool| -> Result<()> {
            let load = super::DenseLoad::push(&library).with_dense_checksums(&checkpoint)?;
            let _owners = build_records(&load)?;
            let records = load.sink.as_ref().unwrap().take_all();
            let mut operands = records.operands.clone();
            let mut steps = records.steps.clone();
            for (rank, dev) in devices.iter().enumerate() {
                let (mine, rest): (Vec<_>, Vec<_>) = operands.into_iter().partition(|o| o.device == dev.id);
                operands = rest;
                let (my_steps, rest): (Vec<_>, Vec<_>) = steps.into_iter().partition(|s| s.device == dev.id);
                steps = rest;
                let layout = super::RankLayout::new(mine, my_steps, dev.id)?;
                let checked = layout.checked(dir.path(), 2, rank)?;
                let expected = super::ExpectedCoverage::from_plan(&checked, rank as u32)?;
                dev.run(|| -> Result<()> {
                    let ring = cuteafd_ffi::push_ring::RegisteredRing::new(
                        dev.library,
                        8,
                        cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES,
                        crate::shared::memory::TEST,
                    )?;
                    let mut fake = FakeRank::new(&checked, dir.path(), rank as u32, &ring)?;
                    if reverse_slots {
                        fake.slots.reverse();
                    }
                    let arena = super::DenseArena::new_with_checksums(
                        *dev,
                        layout,
                        expected,
                        Some(checksum_index.clone()),
                        true,
                    )?;
                    crate::shared::memory::push_consumer::consume(*dev, arena, ring, fake, 8)
                })?;
            }
            super::verify_split_pushed_dense_blocks(&devices, &records, &checksum_index)
        };

        // 1. Clean payloads pass on Mount, direct read_tensor, Push (in-order), and Push (reversed).
        {
            let load = super::DenseLoad::mount(&library).with_dense_checksums(&checkpoint)?;
            let owners = build_records(&load)?;
            let mut got_embed = vec![0u8; embed.len()];
            dev0.run(|| library.copy_d2h_quiescent(&mut got_embed, owners[0].buffer))?;
            assert_eq!(got_embed, embed);
            let mut got_b1 = vec![0u8; 48 * 64];
            dev1.run(|| library.copy_d2h_quiescent(&mut got_b1, owners[7].buffer))?;
            assert_eq!(got_b1, &b_proj[48 * 64..]);
        }
        assert_eq!(
            crate::shared::checkpoint_read::read_tensor(&checkpoint, embed_name)?.bytes,
            embed
        );
        run_push(false)?;
        run_push(true)?;

        // 2. Flip 1 byte in each matrix payload (leaving all headers & checksums intact)
        //    and assert EVERY production loader fails closed with `xxh64 mismatch`.
        let flip_byte_at = |path: &std::path::Path, file_offset: u64| -> Result<u8> {
            use std::io::{Read, Seek, SeekFrom, Write};
            let mut file = std::fs::OpenOptions::new().read(true).write(true).open(path)?;
            file.seek(SeekFrom::Start(file_offset))?;
            let mut b = [0u8; 1];
            file.read_exact(&mut b)?;
            let orig = b[0];
            b[0] ^= 0x01;
            file.seek(SeekFrom::Start(file_offset))?;
            file.write_all(&b)?;
            Ok(orig)
        };
        let restore_byte_at = |path: &std::path::Path, file_offset: u64, orig: u8| -> Result<()> {
            use std::io::{Seek, SeekFrom, Write};
            let mut file = std::fs::OpenOptions::new().write(true).open(path)?;
            file.seek(SeekFrom::Start(file_offset))?;
            file.write_all(&[orig])?;
            Ok(())
        };

        let cases = [
            // Whole matrix tail block (block 1, row 135)
            (embed_name, 135 * 64 + 7),
            // Step matrix (row 0)
            (res_name, 11),
            // Row-sharded rank 1 block (row 200)
            (q_name, 200 * 64 + 5),
            // Column-sharded rank 1 column half (row 140, col byte 90 inside cols 64..128)
            (o_name, 140 * 128 + 90),
            // Sub-block row-sharded rank 1 slice (row 70 inside 48..96)
            (b_name, 70 * 64 + 13),
        ];
        for (tensor_name, rel_offset) in cases {
            let cs = checkpoint.dense_block_checksums(tensor_name)?.unwrap();
            let shard_path = dir.path().join(&cs.shard);
            let abs_offset = cs.byte_offset + rel_offset as u64;
            let orig = flip_byte_at(&shard_path, abs_offset)?;

            // Production Mount path must fail closed.
            let mount_res = (|| -> Result<()> {
                let load = super::DenseLoad::mount(&library).with_dense_checksums(&checkpoint)?;
                let _owners = build_records(&load)?;
                Ok(())
            })();
            let mount_err = mount_res.unwrap_err();
            assert!(
                format!("{mount_err:#}").contains("xxh64 mismatch"),
                "mount {tensor_name}: {mount_err:#}"
            );

            // Production Push path (both in-order and reversed slots) must fail closed.
            for reverse in [false, true] {
                let push_err = run_push(reverse).unwrap_err();
                assert!(
                    format!("{push_err:#}").contains("xxh64 mismatch"),
                    "push(reverse={reverse}) {tensor_name}: {push_err:#}"
                );
            }

            // Direct checkpoint_read::read_tensor must fail closed.
            let read_err = crate::shared::checkpoint_read::read_tensor(&checkpoint, tensor_name).unwrap_err();
            assert!(
                format!("{read_err:#}").contains("xxh64 mismatch"),
                "read_tensor {tensor_name}: {read_err:#}"
            );

            restore_byte_at(&shard_path, abs_offset, orig)?;
        }

        // Clean again after restoring all bytes.
        run_push(false)?;

        // Fail closed if a native EXLR8 v4 Kimi load forgets `.with_dense_checksums(&checkpoint)`.
        let cfg = cuteafd_loader::families::kimi_k3::config::KimiK3Config::from_hf(&checkpoint.config)?;
        let core = cuteafd_loader::families::kimi_k3::core::CoreInventory {
            shared_pmul_k2: true,
            ..Default::default()
        };
        let globals = crate::families::kimi_k3::weights::GlobalLayout::ranks_with_core(&cfg, &core, 2)?;
        let unchecked_load = super::DenseLoad::mount(&library);
        let unchecked_records = crate::families::kimi_k3::weights::records::KimiRecords::new(
            &checkpoint,
            &cfg,
            &core,
            &unchecked_load,
            vec![(0, std::ptr::null_mut()), (1, std::ptr::null_mut())],
        );
        let err = unchecked_records
            .global(dev0, &globals[0])
            .err()
            .expect("native v4 KimiRecords without dense checksums must fail closed");
        assert!(
            err.to_string().contains("dense block checksum verification"),
            "{err:#}"
        );
        Ok(())
    }
}
