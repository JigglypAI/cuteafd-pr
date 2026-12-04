//! Native paired or row-interleaved engram tables on the shared mapped-table
//! infrastructure (`formats::mapped_table`): mapping, the layer's bounded row
//! cache, row reads through the shared read reactor, and per-table stats; the
//! remote arm of a table read; and the expert-side RAM-resident row store
//! ([`EngramShard`]) the remote arm fetches from.
use super::engram_lookahead::{counters, RemoteEngramRows, RemoteRowRead};
use crate::formats::mapped_table::row_cache::RowCache;
use crate::formats::mapped_table::{GatherMode, PreparedTableGather, ReadPriority};
use crate::{MappedTable, RowFormat};
use anyhow::{ensure, Context, Result};
use cuteafd_core::EngramColumnMap;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngramEncoding { Fp8, Nvfp4 }
impl EngramEncoding {
    pub fn weight_bytes(self) -> usize { match self { Self::Fp8 => 256, Self::Nvfp4 => 128 } }
    pub fn scale_bytes(self) -> usize { match self { Self::Fp8 => 8, Self::Nvfp4 => 16 } }
}

pub struct EngramTable {
    weights: MappedTable,
    scales: Option<MappedTable>,
    encoding: EngramEncoding,
    global_scale: f32,
    /// The layer's bounded row cache: every gather and look-ahead read lands here.
    cache: Arc<RowCache>,
}

/// A small cache for tables built outside the serving pipeline (tests, tools);
/// [`EngramTable::set_cache_shares`] sizes the serving one.
const DEFAULT_SHARES: [usize; 2] = [4096, 1024];

/// Rows of one table read into private buffers through the mapped-table hybrid
/// (resident rows copied now, misses on the shared read reactor).
pub(crate) struct RowRead {
    weight: PreparedTableGather,
    scale: Option<PreparedTableGather>,
    weights: Vec<u8>,
    scales: Vec<u8>,
    widths: [usize; 2],
    /// Rows not resident when the read started (a device read for each).
    misses: usize,
}

impl RowRead {
    /// Block until every row has landed.
    pub(crate) fn finish(&mut self, table: &EngramTable) -> Result<()> {
        let (mut weight_done, mut scale_done) = (false, self.scale.is_none());
        while !weight_done || !scale_done {
            if !weight_done { weight_done = self.weight.step(&table.weights, &mut self.weights)?; }
            if !scale_done {
                let scales = table.scales.as_ref().context("paired engram has no scale table")?;
                scale_done = self.scale.as_mut().expect("paired read").step(scales, &mut self.scales)?;
            }
        }
        Ok(())
    }
    /// Row `index` as the cache stores it: weight bytes, then scale bytes.
    pub(crate) fn row(&self, index: usize) -> [&[u8]; 2] {
        let [w, s] = self.widths;
        [&self.weights[index * w..(index + 1) * w], &self.scales[index * s..(index + 1) * s]]
    }
    pub(crate) fn misses(&self) -> usize { self.misses }
    /// Land whatever has completed without waiting; true once every row is here.
    pub(crate) fn poll(&mut self, table: &EngramTable) -> Result<bool> {
        let weight_done = self.weight.poll(&table.weights, &mut self.weights)?;
        let scale_done = match self.scale.as_mut() {
            None => true,
            Some(scale) => scale.poll(table.scales.as_ref().context("paired engram has no scale table")?, &mut self.scales)?,
        };
        Ok(weight_done && scale_done)
    }
}

impl EngramTable {
    fn assemble(weights: MappedTable, scales: Option<MappedTable>, encoding: EngramEncoding, global_scale: f32)
        -> Result<Self> {
        let width = weights.row_bytes() + scales.as_ref().map_or(0, MappedTable::row_bytes);
        let cache = RowCache::new(width, DEFAULT_SHARES, weights.shared_stats())?;
        Ok(Self { weights, scales, encoding, global_scale, cache })
    }
    /// Replace the row cache with one of `shares` (prefill, decode) rows, before
    /// the table is shared.
    pub fn set_cache_shares(&mut self, shares: [usize; 2]) -> Result<()> {
        self.cache = RowCache::new(self.cache.width(), shares, self.weights.shared_stats())?;
        Ok(())
    }
    pub(crate) fn cache(&self) -> &Arc<RowCache> { &self.cache }
    /// Bytes of one cached row: weight then scale.
    pub fn row_width(&self) -> usize { self.cache.width() }

    /// Start reading `rows` (distinct) into private buffers; resident rows are
    /// copied on this thread, misses go to the shared read reactor.
    pub(crate) fn start_read(&self, rows: &[u64], priority: ReadPriority, mode: GatherMode) -> Result<RowRead> {
        self.start_read_window(rows, priority, 2, mode)
    }
    /// [`Self::start_read`] holding at most `window` reactor buffers per plane
    /// (a paired table reads two planes, each with its own buffer).
    pub(crate) fn start_read_window(&self, rows: &[u64], priority: ReadPriority, window: usize, mode: GatherMode)
        -> Result<RowRead> {
        let slots: Vec<usize> = (0..rows.len()).collect();
        let weight_width = self.weights.row_bytes();
        let mut weights = vec![0; rows.len() * weight_width];
        match &self.scales {
            None => {
                let weight = self.weights.prepare_gather(rows, &slots, &mut weights, priority, window.clamp(1, 2), mode)?;
                let misses = weight.misses();
                Ok(RowRead { weight, scale: None, weights, scales: Vec::new(), widths: [weight_width, 0], misses })
            }
            Some(table) => {
                let mut scales = vec![0; rows.len() * table.row_bytes()];
                // Both tables start before either is waited for; one buffer window each.
                let weight = self.weights.prepare_gather(rows, &slots, &mut weights, priority, 1, mode)?;
                let scale = table.prepare_gather(rows, &slots, &mut scales, priority, 1, mode)?;
                let misses = weight.misses().max(scale.misses());
                Ok(RowRead { weight, scale: Some(scale), weights, scales, widths: [weight_width, table.row_bytes()],
                    misses })
            }
        }
    }
    /// The remote arm of [`Self::start_read_window`]:
    /// `None` when no remote source is installed (the knob off), so the caller
    /// takes the byte-identical local read path. With a source, the rows the
    /// owners served come back in memory and a failed owner's rows are holes.
    ///
    /// A failed batch is **not** an error: the fetch is abandoned, its rows
    /// are counted as L2 and `None` is returned, so the batch is read from
    /// the local table exactly as without the knob. This is the one place L2 rows are
    /// counted (holes and whole fallbacks alike).
    pub(crate) fn start_read_window_remote(&self, rows: &[u64], layer: u8,
        remote: Option<&Mutex<Box<dyn RemoteEngramRows>>>) -> Result<Option<RemoteRowRead>> {
        let Some(remote) = remote else { return Ok(None) };
        if rows.is_empty() { return Ok(None); }
        let ids = rows.iter().map(|&row| u32::try_from(row).context("engram row id exceeds u32"))
            .collect::<Result<Vec<u32>>>()?;
        let mut source = remote.lock().map_err(|_| anyhow::anyhow!("engram remote row source poisoned"))?;
        let sink = Arc::clone(source.counters().unwrap_or_else(|| counters()));
        let widths = [self.weights.row_bytes(), self.scales.as_ref().map_or(0, MappedTable::row_bytes)];
        let fetched = source.fetch_rows_partial(&ids, layer)
            .and_then(|fetched| RemoteRowRead::with_holes(fetched, widths));
        drop(source);
        match fetched {
            Ok(read) if read.misses() < read.len() => {
                sink.record_l2(read.misses());
                Ok(Some(read))
            }
            Ok(read) => { sink.record_l2(read.len()); Ok(None) }
            Err(error) => {
                sink.record_l2(ids.len());
                tracing::debug!(target: "cuteafd::engram", layer, rows = ids.len(), %error,
                    "engram fetch fell back to the local table for this batch");
                Ok(None)
            }
        }
    }
    pub fn encoding(&self) -> EngramEncoding { self.encoding }
    pub fn global_scale(&self) -> f32 { self.global_scale }
    pub fn new_nvfp4(weights: MappedTable, scales: MappedTable, global_scale: f32) -> Result<Self> {
        ensure!(weights.rows() == scales.rows() && weights.row_bytes() == 128 && scales.row_bytes() == 16,
            "NVFP4 engram requires paired 128-byte weight and 16-byte scale rows");
        ensure!(global_scale.is_finite() && global_scale > 0.0, "invalid NVFP4 engram global scale");
        Self::assemble(weights, Some(scales), EngramEncoding::Nvfp4, global_scale)
    }
    pub fn weights(&self) -> &MappedTable {
        &self.weights
    }
    /// Row storage and optional separate scales, before the tables are shared.
    pub(crate) fn tables_mut(&mut self) -> (&mut MappedTable, Option<&mut MappedTable>) {
        (&mut self.weights, self.scales.as_mut())
    }
    pub fn scales(&self) -> Option<&MappedTable> { self.scales.as_ref() }
    pub fn is_strided(&self) -> bool { self.scales.is_none() }
    pub fn new_strided(rows: MappedTable) -> Result<Self> {
        ensure!(rows.row_bytes() == 264 && rows.format().dtype == cuteafd_core::DType::U8,
            "strided engram requires opaque U8 rows of 264 bytes");
        Self::assemble(rows, None, EngramEncoding::Fp8, 1.0)
    }
    /// Gather stats are kept on the weight table (scales share its rows).
    pub fn stats(&self) -> crate::TableStatsSnapshot {
        self.weights.stats().snapshot()
    }

    /// Map the official embedding and per-row scale tensors for one engram layer.
    ///
    /// # Safety
    /// All referenced checkpoint files must remain immutable until this table is dropped.
    pub unsafe fn from_catalog(catalog: &cuteafd_core::TensorCatalog, layer: u32) -> Result<Self> {
        use cuteafd_core::DType;
        use std::path::{Component, Path};
        let rows = match layer {
            1 => 384_006_168_usize,
            14 => 384_016_682_usize,
            _ => anyhow::bail!("V4.1 Flash has no engram table at layer {layer}"),
        };
        let map = |suffix: &str, dtype: DType, width: usize| -> Result<MappedTable> {
            let name = format!("layers.{layer}.engram.embed.{suffix}");
            let mut matching = catalog.tensors.iter().filter(|tensor| tensor.name == name);
            let tensor = matching
                .next()
                .with_context(|| format!("missing engram tensor {name}"))?;
            ensure!(matching.next().is_none(), "duplicate engram tensor {name}");
            ensure!(
                tensor.dtype == dtype && tensor.shape == [rows, width],
                "invalid native engram representation for {name}"
            );
            ensure!(
                tensor.byte_length == rows as u64 * width as u64,
                "invalid engram payload length for {name}"
            );
            ensure!(
                !tensor.file.is_empty()
                    && Path::new(&tensor.file)
                        .components()
                        .all(|part| matches!(part, Component::Normal(_))),
                "invalid engram checkpoint shard path"
            );
            // SAFETY: forwarded from this function's contract.
            let table = unsafe {
                MappedTable::single(
                    &Path::new(&catalog.snapshot_path).join(&tensor.file),
                    tensor.byte_offset,
                    rows as u64,
                    RowFormat::of(dtype, width)?,
                )?
            };
            table.name_stats(format!("engram.{layer}.{suffix}"));
            Ok(table)
        };
        let config_path = std::path::Path::new(&catalog.snapshot_path).join("config.json");
        if config_path.exists() {
            let config = crate::read_official_v41_config(Path::new(&catalog.snapshot_path))?;
            if config.strided_engram() {
                let prefix = format!("layers.{layer}.engram.embed.");
                let declared = config.engram_parts(layer as usize);
                let matching: Vec<_> = catalog.tensors.iter().filter(|t| t.name.starts_with(&prefix)).collect();
                ensure!(matching.len() == declared.len(), "mixed or missing strided engram parts");
                let parts = declared.iter().map(|part| {
                    let tensor = matching.iter().find(|t| t.name == part.tensor)
                        .with_context(|| format!("missing strided part {}", part.tensor))?;
                    ensure!(tensor.dtype == DType::U8 && tensor.shape == [part.rows, 264]
                        && tensor.byte_length == part.rows as u64 * 264, "invalid strided part {}", part.tensor);
                    ensure!(!tensor.file.is_empty() && Path::new(&tensor.file).components()
                        .all(|part| matches!(part, Component::Normal(_))), "invalid strided shard path");
                    Ok(crate::TablePart { path: Path::new(&catalog.snapshot_path).join(&tensor.file),
                        offset: tensor.byte_offset, rows: part.rows as u64 })
                }).collect::<Result<Vec<_>>>()?;
                // SAFETY: forwarded from this function's immutable checkpoint contract.
                let table = unsafe { MappedTable::open(&parts, RowFormat::of(DType::U8, 264)?)? };
                table.name_stats(format!("engram.{layer}.strided"));
                return Self::new_strided(table);
            }
        }
        Self::new(
            map("weight", DType::F8E4M3, 256)?,
            map("scale", DType::F8E8M0, 8)?,
        )
    }
    pub fn new(weights: MappedTable, scales: MappedTable) -> Result<Self> {
        ensure!(
            weights.rows() == scales.rows(),
            "engram weight/scale row counts differ"
        );
        ensure!(
            weights.row_bytes() == 256 && scales.row_bytes() == 8,
            "native engram rows require 256 FP8 bytes and eight UE8M0 scale bytes"
        );
        Self::assemble(weights, Some(scales), EngramEncoding::Fp8, 1.0)
    }
}

// ---- The expert-side RAM-resident row store (EngramShard) -------------------
//
// Ported from the v4 line's `engram_shard.rs`. A
// host owns the columns the column map ([`EngramColumnMap`]) gives it; each
// column is a contiguous row range, so it is a byte range of the checkpoint
// (`row_id * row_bytes`). The ranges are mapped read-only, 2 MiB aligned, with
// `MADV_HUGEPAGE` (advice only, never `mlock`), and a row is served by id. The
// owned bytes are checked against `/proc/meminfo` MemAvailable before anything
// is mapped: a shard that does not fit is refused, never warned about.

/// Bytes of one engram row: 256 B FP8 weight + 8 B UE8M0 scale (the format).
pub const ENGRAM_ROW_BYTES: usize = 264;
/// The alignment a mapping needs before the kernel can back it with huge pages.
const HUGE_PAGE_BYTES: u64 = 2 * 1024 * 1024;
/// Rows in one 2 MiB transparent huge page at 264 B/row (7,943 rows).
pub const ENGRAM_ROWS_PER_HUGE_PAGE: u64 = HUGE_PAGE_BYTES / ENGRAM_ROW_BYTES as u64;

/// One contiguous byte range of a checkpoint file holding `rows` rows of one
/// plane (`row_bytes` = 264 strided, 256 weight or 8 scale in the paired
/// layout). Parts are concatenated in row-id order; `offset` is the absolute
/// byte offset of the part's first row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramShardPart {
    pub path: std::path::PathBuf,
    pub offset: u64,
    pub rows: u64,
    pub row_bytes: usize,
}

/// The head-table geometry a shard maps: rows per head table, per layer.
/// Production is the checkpoint's ([`ShardGeometry::official`]); tests use a
/// small one so a fixture is kilobytes, not a sparse 100 GB file.
#[derive(Debug, Clone)]
struct ShardGeometry { heads: [[u64; cuteafd_core::ENGRAM_HEADS]; 2] }

impl ShardGeometry {
    fn official() -> Self {
        let mut heads = [[0u64; cuteafd_core::ENGRAM_HEADS]; 2];
        for (layer, sizes) in heads.iter_mut().enumerate() {
            for (head, size) in sizes.iter_mut().enumerate() {
                let (start, end) = cuteafd_core::engram_column_range(layer, head).expect("24 heads x 2 layers");
                *size = end - start;
            }
        }
        Self { heads }
    }
    fn rows(&self, layer: usize) -> u64 { self.heads[layer].iter().sum() }
    /// Row range of column `column` (`layer * 24 + head`).
    fn range(&self, column: usize) -> (u64, u64) {
        let (layer, head) = (column / cuteafd_core::ENGRAM_HEADS, column % cuteafd_core::ENGRAM_HEADS);
        let start = self.heads[layer][..head].iter().sum::<u64>();
        (start, start + self.heads[layer][head])
    }
}

/// The bytes `host` holds under `map`: its columns' rows x 264 B.
fn shard_bytes(geometry: &ShardGeometry, map: &EngramColumnMap, host: usize) -> u64 {
    map.columns_of(host).into_iter().map(|column| {
        let (start, end) = geometry.range(column);
        (end - start) * ENGRAM_ROW_BYTES as u64
    }).sum()
}

/// Headroom a shard must leave in `MemAvailable` before it is mapped.
///
/// Basis: the mapping is `MAP_POPULATE`d, so the
/// kernel must be able to make every page resident at open. `MemAvailable`
/// does not account for the mapping's own page tables (94 GiB at 2 MiB pages
/// is 48,128 PTEs = 385 KiB) nor for the process's resident growth while it
/// serves, and a shard that exactly equals `MemAvailable` leaves the kernel no
/// room to fault its last page in — the old check had 0 B margin. 1 GiB is the
/// margin an earlier review recommended and is
/// ~2,700x the page tables it must cover.
pub const ENGRAM_SHARD_MARGIN_BYTES: u64 = 1 << 30;

/// Refuse a shard of `shard_bytes` when it exceeds `mem_available` bytes less
/// [`ENGRAM_SHARD_MARGIN_BYTES`].
fn check_shard_fits(host: usize, shard_bytes: u64, mem_available: u64) -> Result<()> {
    let budget = mem_available.saturating_sub(ENGRAM_SHARD_MARGIN_BYTES);
    ensure!(shard_bytes <= budget,
        "engram shard for host {host} is {shard_bytes} B ({:.1} GiB) but MemAvailable is {mem_available} B ({:.1} GiB) \
        less the {:.1} GiB margin = {budget} B ({:.1} GiB): refusing to load",
        shard_bytes as f64 / (1u64 << 30) as f64, mem_available as f64 / (1u64 << 30) as f64,
        ENGRAM_SHARD_MARGIN_BYTES as f64 / (1u64 << 30) as f64, budget as f64 / (1u64 << 30) as f64);
    Ok(())
}

/// MemAvailable from `/proc/meminfo`, in bytes.
fn mem_available_bytes() -> Result<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").context("reading /proc/meminfo")?;
    parse_mem_available(&meminfo)
}
fn parse_mem_available(meminfo: &str) -> Result<u64> {
    let line = meminfo.lines().find(|line| line.starts_with("MemAvailable:"))
        .context("/proc/meminfo has no MemAvailable line")?;
    let kib = line.split_whitespace().nth(1).and_then(|value| value.parse::<u64>().ok())
        .with_context(|| format!("malformed meminfo line `{line}`"))?;
    ensure!(line.trim_end().ends_with("kB"), "meminfo line `{line}` is not in kB");
    kib.checked_mul(1024).context("MemAvailable overflows u64")
}

/// One read-only mapping of a contiguous run of rows of one plane.
struct MappedSegment {
    start: u64,
    rows: u64,
    row_bytes: usize,
    base: std::ptr::NonNull<u8>,
    mapped_len: usize,
    data_offset: usize,
    map_offset: u64,
    _file: Arc<std::fs::File>,
}

// SAFETY: the mapping is read-only and immutable for its lifetime; readers only copy bytes out.
unsafe impl Send for MappedSegment {}
// SAFETY: as above.
unsafe impl Sync for MappedSegment {}

impl MappedSegment {
    fn open(path: &std::path::Path, file_offset: u64, rows: u64, start: u64, row_bytes: usize) -> Result<Self> {
        ensure!(rows > 0 && row_bytes > 0, "empty engram shard segment");
        let payload = rows.checked_mul(row_bytes as u64).context("engram shard segment size overflow")?;
        let end = file_offset.checked_add(payload).context("engram shard segment end overflow")?;
        let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let length = file.metadata().with_context(|| format!("reading {}", path.display()))?.len();
        ensure!(end <= length, "engram shard segment ends at {end}, past {} ({length} bytes)", path.display());
        let (base, data_offset, mapped_len, map_offset) = map_aligned(&file, file_offset, payload)?;
        Ok(Self { start, rows, row_bytes, base, mapped_len, data_offset, map_offset, _file: Arc::new(file) })
    }
    fn contains(&self, row: u64) -> bool { row >= self.start && row < self.start + self.rows }
    fn row(&self, row: u64) -> Result<&[u8]> {
        ensure!(self.contains(row), "row {row} is outside this engram shard segment");
        let offset = self.data_offset + usize::try_from(row - self.start).context("engram row offset overflow")? * self.row_bytes;
        // SAFETY: `offset..offset + row_bytes` lies inside the live read-only
        // mapping, validated against the file length when it was mapped.
        Ok(unsafe { std::slice::from_raw_parts(self.base.as_ptr().add(offset), self.row_bytes) })
    }
}

impl Drop for MappedSegment {
    fn drop(&mut self) {
        // SAFETY: base/mapped_len describe the mapping this value owns.
        unsafe { libc::munmap(self.base.as_ptr().cast(), self.mapped_len); }
    }
}

/// `ENGRAM_SHARD_MLOCK` (default ON): lock the shard's file-backed pages in RAM after
/// `MADV_POPULATE_READ`, so global reclaim cannot evict them. Measured:
/// an unconfined `--gpus all` cargo test on a worker reclaimed 20.2 GB of page cache and
/// evicted the 31.6 GiB shard, so rank 5 page-faulted from the local table past the 20 ms deadline.
/// `0`/`off`/`false`/`no` turns it off (the off-switch is tested). A refused `mlock` is
/// logged and the shard still serves: protection, never a launch gate.
pub const ENGRAM_SHARD_MLOCK_ENV: &str = "ENGRAM_SHARD_MLOCK";

fn shard_mlock_enabled_from_lookup(get: impl Fn(&str) -> Option<String>) -> bool {
    match get(ENGRAM_SHARD_MLOCK_ENV).as_deref().map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        None | Some("") => true,
        Some("0") | Some("off") | Some("false") | Some("no") => false,
        Some(_) => true,
    }
}

fn shard_mlock_enabled() -> bool {
    shard_mlock_enabled_from_lookup(|key| std::env::var(key).ok())
}

/// Map `[offset, offset + len)` read-only at a 2 MiB-aligned address and file
/// offset so the kernel can back it with huge pages. Returns `(base,
/// data_offset, mapped_len, map_offset)`.
fn map_aligned(file: &std::fs::File, offset: u64, len: u64) -> Result<(std::ptr::NonNull<u8>, usize, usize, u64)> {
    map_aligned_with(file, offset, len, shard_mlock_enabled())
}

fn map_aligned_with(file: &std::fs::File, offset: u64, len: u64, mlock: bool) -> Result<(std::ptr::NonNull<u8>, usize, usize, u64)> {
    use std::os::fd::AsRawFd;
    let map_offset = offset / HUGE_PAGE_BYTES * HUGE_PAGE_BYTES;
    let data_offset = usize::try_from(offset - map_offset).context("engram mapping offset overflow")?;
    let end = offset.checked_add(len).context("engram mapping end overflow")?;
    let map_end = end.checked_add(HUGE_PAGE_BYTES - 1).context("engram mapping end overflow")? / HUGE_PAGE_BYTES * HUGE_PAGE_BYTES;
    let mapped_len = usize::try_from(map_end - map_offset).context("engram mapping length overflow")?;
    ensure!(mapped_len <= isize::MAX as usize, "engram mapping exceeds addressable size");
    let file_offset = libc::off_t::try_from(map_offset).context("engram mapping offset overflow")?;
    // Reserve an address range with one huge page of slack, then map the file
    // at the 2 MiB-aligned address inside it with `MAP_FIXED`.
    //
    // The old code mapped the file at a NULL hint and then
    // `munmap`ped the unaligned head, which left the surviving mapping starting
    // at file offset `map_offset + head` while `data_offset` still assumed
    // `map_offset` — correct only when the kernel happened to return a 2 MiB
    // aligned address (head == 0). Reserving first and mapping with `MAP_FIXED`
    // makes the base 2 MiB aligned AND the file offset exactly `map_offset`, so
    // `data_offset` is right for every address the kernel returns.
    let reserve = mapped_len.checked_add(HUGE_PAGE_BYTES as usize).context("engram mapping reserve overflow")?;
    // SAFETY: a fresh anonymous reservation; nothing else owns this range.
    let raw = unsafe { libc::mmap(std::ptr::null_mut(), reserve, libc::PROT_NONE,
        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
    if raw == libc::MAP_FAILED {
        return Err(std::io::Error::last_os_error()).context("reserving engram shard address range");
    }
    let addr = raw as usize;
    let aligned = (addr + HUGE_PAGE_BYTES as usize - 1) & !(HUGE_PAGE_BYTES as usize - 1);
    let (head, tail) = (aligned - addr, addr + reserve - (aligned + mapped_len));
    // SAFETY: head/tail are the unaligned ends of the reservation just created.
    unsafe {
        if head > 0 { libc::munmap(raw.cast(), head); }
        if tail > 0 { libc::munmap((aligned + mapped_len) as *mut libc::c_void, tail); }
    }
    // SAFETY: `[aligned, aligned + mapped_len)` is our own reservation, so
    // MAP_FIXED replaces it and cannot clobber anyone else's mapping.
    let mapped = unsafe { libc::mmap(aligned as *mut libc::c_void, mapped_len, libc::PROT_READ,
        libc::MAP_PRIVATE | libc::MAP_FIXED, file.as_raw_fd(), file_offset) };
    if mapped == libc::MAP_FAILED {
        let error = std::io::Error::last_os_error();
        unsafe { libc::munmap(aligned as *mut libc::c_void, mapped_len); }
        return Err(error).context("mapping engram shard");
    }
    let base = std::ptr::NonNull::new(aligned as *mut u8).context("engram mapping returned null")?;
    // Make every file-backed page resident NOW, at
    // open, so the first `serve_rows` on the Spark's single-threaded expert
    // loop takes no major storage fault. Without this the mapping was
    // empty after startup and the first access per 4 KiB page blocked the whole
    // rank's MoE decode and prefill waves for 1-10+ ms.
    //
    // `MADV_POPULATE_READ` (not `MAP_POPULATE`) because the mapping is rounded
    // up to a 2 MiB boundary and may extend past EOF: populating a page with no
    // file backing is a SIGBUS, while `MADV_POPULATE_READ` reports it. Only the
    // file-backed prefix is populated; the padding is never read.
    let file_len = file.metadata().context("reading engram shard length")?.len();
    let backed = mapped_len.min(usize::try_from(file_len.saturating_sub(map_offset)).unwrap_or(usize::MAX));
    // SAFETY: base/mapped_len describe the live mapping. Advice only, never fatal.
    unsafe {
        // Populate BEFORE advising huge pages: on a huge-page-capable backing
        // (tmpfs/shmem) a 2 MiB fault that crosses EOF is a SIGBUS, which
        // `MADV_POPULATE_READ` reports as EFAULT. Populating first faults 4 KiB
        // pages; `MADV_HUGEPAGE` then lets khugepaged collapse them.
        if backed > 0 {
            let rc = libc::madvise(base.as_ptr().cast(), backed, libc::MADV_POPULATE_READ);
            if rc != 0 {
                let error = std::io::Error::last_os_error();
                libc::munmap(base.as_ptr().cast(), mapped_len);
                return Err(error).context("populating engram shard mapping");
            }
            // Lock the populated pages so global reclaim cannot evict
            // them. A refusal (RLIMIT_MEMLOCK, a cgroup limit) is logged, never fatal: the shard
            // still serves, it is just reclaimable again.
            if mlock {
                let rc = libc::mlock(base.as_ptr().cast(), backed);
                if rc != 0 {
                    let error = std::io::Error::last_os_error();
                    tracing::warn!(target: "cuteafd::engram", %error, bytes = backed,
                        "mlock of the Engram shard was refused; the shard stays reclaimable");
                }
            }
        }
        libc::madvise(base.as_ptr().cast(), mapped_len, libc::MADV_HUGEPAGE);
        libc::madvise(base.as_ptr().cast(), mapped_len, libc::MADV_RANDOM);
    }
    Ok((base, data_offset, mapped_len, map_offset))
}

/// One owned column: its row range and the mapped segments of each plane
/// (one plane for the strided 264 B layout; weight then scale for the paired one).
struct ShardColumn {
    column: usize,
    start: u64,
    end: u64,
    planes: Vec<Vec<MappedSegment>>,
}

/// A host's slice of the engram tables: the columns the column map gives it,
/// mapped from the checkpoint and served from RAM.
/// [`EngramShard::disabled`] is the inert value: it maps nothing and every
/// lookup fails.
pub struct EngramShard {
    host: Option<usize>,
    columns: Vec<ShardColumn>,
}

impl Default for EngramShard {
    fn default() -> Self { Self::disabled() }
}

impl EngramShard {
    /// The inert loader: no mapping, no memory, every lookup fails.
    pub fn disabled() -> Self { Self { host: None, columns: Vec::new() } }
    pub fn is_enabled(&self) -> bool { self.host.is_some() }
    /// The host index this shard serves, if any.
    pub fn host(&self) -> Option<usize> { self.host }
    /// The columns this shard serves, ascending.
    pub fn columns(&self) -> Vec<usize> { self.columns.iter().map(|column| column.column).collect() }

    /// Map `host`'s columns under `map` from the checkpoint planes of both
    /// layers: `planes[l]` is one part list (strided 264 B rows) or two
    /// (paired: 256 B weights, then 8 B scales), each covering every row of
    /// engram layer index `l`. Refuses when the owned bytes exceed MemAvailable.
    pub fn open(host: usize, map: &EngramColumnMap, planes: [&[Vec<EngramShardPart>]; 2]) -> Result<Self> {
        Self::open_with(&ShardGeometry::official(), host, map, planes, mem_available_bytes()?)
    }

    fn open_with(geometry: &ShardGeometry, host: usize, map: &EngramColumnMap,
        planes: [&[Vec<EngramShardPart>]; 2], mem_available: u64) -> Result<Self> {
        ensure!(host < map.hosts(), "engram host index {host} is outside the column map's 0..{}", map.hosts());
        for (layer, layer_planes) in planes.iter().enumerate() {
            ensure!(!layer_planes.is_empty(), "engram layer index {layer} has no checkpoint planes");
            ensure!(layer_planes.iter().map(|parts| parts.first().map_or(0, |part| part.row_bytes)).sum::<usize>()
                == ENGRAM_ROW_BYTES, "engram layer index {layer} planes do not add up to {ENGRAM_ROW_BYTES} B rows");
            for parts in layer_planes.iter() {
                let mut total = 0u64;
                for part in parts {
                    ensure!(part.rows > 0 && part.row_bytes == parts[0].row_bytes,
                        "engram layer index {layer} has an empty or mixed-width part");
                    total = total.checked_add(part.rows).context("engram part row count overflow")?;
                }
                ensure!(total == geometry.rows(layer),
                    "engram layer index {layer} parts cover {total} rows, expected {}", geometry.rows(layer));
            }
        }
        check_shard_fits(host, shard_bytes(geometry, map, host), mem_available)?;
        let mut columns = Vec::new();
        for column in map.columns_of(host) {
            let (start, end) = geometry.range(column);
            let layer = column / cuteafd_core::ENGRAM_HEADS;
            let mut mapped = Vec::with_capacity(planes[layer].len());
            for parts in planes[layer].iter() {
                let mut segments = Vec::new();
                let mut part_start = 0u64;
                for part in parts {
                    let part_end = part_start + part.rows;
                    let (from, to) = (start.max(part_start), end.min(part_end));
                    if from < to {
                        let offset = part.offset + (from - part_start) * part.row_bytes as u64;
                        segments.push(MappedSegment::open(&part.path, offset, to - from, from, part.row_bytes)?);
                    }
                    part_start = part_end;
                }
                ensure!(!segments.is_empty(), "engram column {column} has no mapped rows");
                mapped.push(segments);
            }
            columns.push(ShardColumn { column, start, end, planes: mapped });
        }
        Ok(Self { host: Some(host), columns })
    }

    /// Build `host`'s shard from the checkpoint at `snapshot` (strided or the
    /// deployed paired layout), reading the engram tensors from the catalog.
    pub fn open_from_snapshot(snapshot: &std::path::Path, host: usize, map: &EngramColumnMap) -> Result<Self> {
        let catalog = crate::read_official_v41_role_catalog(snapshot, "engram shard",
            |name| name.starts_with("layers.") && name.contains(".engram.embed."))?;
        let config = catalog.config();
        let find = |name: &str| catalog.tensors().iter().find(|tensor| tensor.metadata.name == name)
            .with_context(|| format!("missing engram tensor {name}"));
        let mut planes: [Vec<Vec<EngramShardPart>>; 2] = [Vec::new(), Vec::new()];
        for (index, layer) in cuteafd_core::ENGRAM_LAYERS.iter().enumerate() {
            if config.strided_engram() {
                let parts = config.engram_parts(*layer as usize).iter().map(|declared| {
                    let tensor = find(&declared.tensor)?;
                    Ok(EngramShardPart { path: snapshot.join(&tensor.shard), offset: tensor.metadata.byte_offset,
                        rows: declared.rows as u64, row_bytes: ENGRAM_ROW_BYTES })
                }).collect::<Result<Vec<_>>>()?;
                planes[index].push(parts);
            } else {
                for (suffix, row_bytes) in [("weight", 256usize), ("scale", 8usize)] {
                    let tensor = find(&format!("layers.{layer}.engram.embed.{suffix}"))?;
                    planes[index].push(vec![EngramShardPart { path: snapshot.join(&tensor.shard),
                        offset: tensor.metadata.byte_offset, rows: cuteafd_core::ENGRAM_ROWS[index], row_bytes }]);
                }
            }
        }
        Self::open(host, map, [&planes[0], &planes[1]])
    }

    /// Copy the 264-byte row `row_id` of model layer `layer` (1 or 14) into `out`.
    pub fn lookup_row(&self, row_id: u32, layer: u8, out: &mut [u8; ENGRAM_ROW_BYTES]) -> Result<()> {
        let host = self.host.context("engram shard loader is disabled")?;
        let index = cuteafd_core::ENGRAM_LAYERS.iter().position(|&candidate| candidate == u32::from(layer))
            .with_context(|| format!("layer {layer} has no engram table"))?;
        let row = u64::from(row_id);
        let column = self.columns.iter()
            .find(|column| column.column / cuteafd_core::ENGRAM_HEADS == index && row >= column.start && row < column.end)
            .with_context(|| format!("row {row_id} of layer {layer} is not in host {host}'s shard"))?;
        let mut written = 0;
        for segments in &column.planes {
            let segment = segments.iter().find(|segment| segment.contains(row))
                .with_context(|| format!("row {row_id} has no mapped engram segment"))?;
            let bytes = segment.row(row)?;
            out[written..written + bytes.len()].copy_from_slice(bytes);
            written += bytes.len();
        }
        ensure!(written == ENGRAM_ROW_BYTES, "engram row assembled {written} B, expected {ENGRAM_ROW_BYTES}");
        Ok(())
    }

    /// Append the rows of `ids` (model layer `layer`) to `payload`, 264 B each:
    /// the kind-5 reply body. Any id this shard does not hold is an error (the
    /// reply must then be an error status, never a short body).
    pub fn serve_rows(&self, ids: &[u32], layer: u8, payload: &mut Vec<u8>) -> Result<()> {
        payload.reserve(ids.len() * ENGRAM_ROW_BYTES);
        let mut row = [0u8; ENGRAM_ROW_BYTES];
        for &id in ids {
            self.lookup_row(id, layer, &mut row)?;
            payload.extend_from_slice(&row);
        }
        Ok(())
    }

    /// Payload bytes mapped by this shard (both planes, every owned column).
    pub fn mapped_bytes(&self) -> u64 {
        self.columns.iter().flat_map(|column| column.planes.iter().flatten())
            .map(|segment| segment.rows * segment.row_bytes as u64).sum()
    }

    /// True when every mapping is 2 MiB aligned in address and file offset.
    pub fn huge_page_aligned(&self) -> bool {
        self.columns.iter().flat_map(|column| column.planes.iter().flatten()).all(|segment|
            segment.map_offset % HUGE_PAGE_BYTES == 0 && (segment.base.as_ptr() as usize) % HUGE_PAGE_BYTES as usize == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn official_size_catalog_maps_sparse_shard_and_rejects_eager_loading() -> Result<()> {
        use cuteafd_core::{DType, ModelFacts, TensorCatalog, TensorInfo, TensorRole};
        use std::io::{Seek, SeekFrom};
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("engram.safetensors");
        let mut shard = std::fs::File::create(&path)?;
        let rows = 384_006_168_usize;
        let weight_offset = 13_u64;
        let scale_offset = weight_offset + rows as u64 * 256;
        shard.set_len(scale_offset + rows as u64 * 8)?;
        shard.seek(SeekFrom::Start(scale_offset - 256))?;
        shard.write_all(&[0x38; 256])?;
        shard.seek(SeekFrom::Start(scale_offset + (rows as u64 - 1) * 8))?;
        shard.write_all(&[127; 8])?;
        let mut catalog = TensorCatalog {
            model_id: "deepseek-ai/DeepSeek-V4.1-Flash".into(),
            snapshot_path: directory.path().to_str().unwrap().into(),
            facts: ModelFacts::default(),
            tensors: [
                ("weight", DType::F8E4M3, 256, weight_offset),
                ("scale", DType::F8E8M0, 8, scale_offset),
            ]
            .into_iter()
            .map(|(suffix, dtype, width, offset)| TensorInfo {
                name: format!("layers.1.engram.embed.{suffix}"),
                file: "engram.safetensors".into(),
                dtype,
                shape: vec![rows, width],
                byte_offset: offset,
                byte_length: rows as u64 * width as u64,
                role: TensorRole::Other,
                layer_id: Some(1),
                expert_id: None,
                is_quantization_metadata: suffix == "scale",
            })
            .collect(),
        };
        let table = unsafe { EngramTable::from_catalog(&catalog, 1)? };
        let mut weights = [0; 256];
        let mut scales = [0; 8];
        table
            .weights()
            .gather_into(&[rows as u64 - 1], &mut weights)?;
        table
            .scales().unwrap()
            .gather_into(&[rows as u64 - 1], &mut scales)?;
        assert_eq!(weights, [0x38; 256]);
        assert_eq!(scales, [127; 8]);
        assert!(crate::load_tensor_bytes(&catalog, "layers.1.engram.embed.weight").is_err());
        assert!(
            crate::read_tensor_bytes_into(&catalog, "layers.1.engram.embed.scale", &mut [])
                .is_err()
        );
        assert!(unsafe { EngramTable::from_catalog(&catalog, 2) }.is_err());
        catalog.tensors[1].dtype = DType::U8;
        assert!(unsafe { EngramTable::from_catalog(&catalog, 1) }.is_err());
        Ok(())
    }

    // ---- EngramShard (ported from the v4 line's engram_shard.rs; small fixtures) ----

    /// A small geometry: head `h` of layer `l` has `7 + 3h + l` rows, so the
    /// head tables are uneven like the official primes but a fixture is kilobytes.
    fn small() -> ShardGeometry {
        let mut heads = [[0u64; cuteafd_core::ENGRAM_HEADS]; 2];
        for (layer, sizes) in heads.iter_mut().enumerate() {
            for (head, size) in sizes.iter_mut().enumerate() { *size = 7 + 3 * head as u64 + layer as u64; }
        }
        ShardGeometry { heads }
    }

    fn pattern(layer: usize, row: u64) -> [u8; ENGRAM_ROW_BYTES] {
        let mut bytes = [0u8; ENGRAM_ROW_BYTES];
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = ((layer as u64 * 131 + row * 17 + index as u64) % 251) as u8;
        }
        bytes
    }

    const HEADER: u64 = 8;

    /// Every row of both layers written, strided (one 264 B plane) or paired
    /// (256 B weight + 8 B scale planes), behind an 8-byte pretend header.
    fn fixture(geometry: &ShardGeometry, paired: bool) -> Result<(tempfile::TempDir, [Vec<Vec<EngramShardPart>>; 2])> {
        let dir = tempfile::tempdir()?;
        let mut planes: [Vec<Vec<EngramShardPart>>; 2] = [Vec::new(), Vec::new()];
        for layer in 0..2 {
            let widths: &[(usize, usize)] = if paired { &[(0, 256), (256, 8)] } else { &[(0, 264)] };
            for &(from, width) in widths {
                let path = dir.path().join(format!("l{layer}-{from}.safetensors"));
                let mut bytes = vec![0u8; HEADER as usize];
                for row in 0..geometry.rows(layer) { bytes.extend_from_slice(&pattern(layer, row)[from..from + width]); }
                std::fs::write(&path, bytes)?;
                planes[layer].push(vec![EngramShardPart { path, offset: HEADER, rows: geometry.rows(layer), row_bytes: width }]);
            }
        }
        Ok((dir, planes))
    }

    fn open(geometry: &ShardGeometry, host: usize, map: &EngramColumnMap, planes: &[Vec<Vec<EngramShardPart>>; 2])
        -> Result<EngramShard> {
        EngramShard::open_with(geometry, host, map, [&planes[0], &planes[1]], u64::MAX)
    }

    #[test]
    fn a_shard_serves_exactly_its_hosts_columns_in_both_layouts() -> Result<()> {
        let geometry = small();
        for paired in [false, true] {
            let (_dir, planes) = fixture(&geometry, paired)?;
            for map in ["even:1", "even:2", "even:6"] {
                let map = EngramColumnMap::parse(map).unwrap();
                for host in 0..map.hosts() {
                    let shard = open(&geometry, host, &map, &planes)?;
                    assert_eq!(shard.host(), Some(host));
                    assert_eq!(shard.columns(), map.columns_of(host));
                    assert_eq!(shard.mapped_bytes(), shard_bytes(&geometry, &map, host));
                    for column in 0..cuteafd_core::ENGRAM_COLUMNS {
                        let (start, end) = geometry.range(column);
                        let layer = column / cuteafd_core::ENGRAM_HEADS;
                        let model_layer = cuteafd_core::ENGRAM_LAYERS[layer] as u8;
                        for row in [start, start + 1, (start + end) / 2, end - 1] {
                            let mut out = [0u8; ENGRAM_ROW_BYTES];
                            let served = shard.lookup_row(row as u32, model_layer, &mut out);
                            if map.owner(column) == Some(host) {
                                served?;
                                assert_eq!(out, pattern(layer, row), "paired={paired} column {column} row {row}");
                            } else {
                                assert!(served.is_err(), "host {host} must not serve column {column}");
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn serve_rows_is_the_kind_five_body_and_refuses_a_foreign_row() -> Result<()> {
        let geometry = small();
        let (_dir, planes) = fixture(&geometry, true)?;
        let map = EngramColumnMap::even(2).unwrap();
        let shard = open(&geometry, 0, &map, &planes)?;
        let (start, _) = geometry.range(0);
        let mut body = Vec::new();
        shard.serve_rows(&[start as u32, start as u32 + 2], 1, &mut body)?;
        assert_eq!(body, [pattern(0, start), pattern(0, start + 2)].concat());
        let (foreign, _) = geometry.range(23);
        assert!(shard.serve_rows(&[foreign as u32], 1, &mut Vec::new()).is_err());
        assert!(shard.serve_rows(&[start as u32], 7, &mut Vec::new()).is_err(), "layer 7 has no engram table");
        Ok(())
    }

    #[test]
    fn a_shard_that_does_not_fit_mem_available_is_refused() -> Result<()> {
        let geometry = small();
        let (_dir, planes) = fixture(&geometry, false)?;
        let map = EngramColumnMap::even(2).unwrap();
        let bytes = shard_bytes(&geometry, &map, 1);
        // The shard must leave ENGRAM_SHARD_MARGIN_BYTES.
        let fits = bytes + ENGRAM_SHARD_MARGIN_BYTES;
        assert!(EngramShard::open_with(&geometry, 1, &map, [&planes[0], &planes[1]], fits).is_ok(), "exactly fits");
        let refused = EngramShard::open_with(&geometry, 1, &map, [&planes[0], &planes[1]], fits - 1)
            .err().expect("one byte short must refuse");
        assert!(format!("{refused:#}").contains("refusing to load"), "{refused:#}");
        // The arithmetic at the official geometry: 2 hosts x 24 columns, 4 hosts x 12.
        let official = ShardGeometry::official();
        let total: u64 = cuteafd_core::ENGRAM_ROWS.iter().sum::<u64>() * ENGRAM_ROW_BYTES as u64;
        for hosts in [1, 2, 4, 6] {
            let map = EngramColumnMap::even(hosts).unwrap();
            let per_host: Vec<u64> = (0..hosts).map(|host| shard_bytes(&official, &map, host)).collect();
            assert_eq!(per_host.iter().sum::<u64>(), total);
        }
        let two = EngramColumnMap::even(2).unwrap();
        let host_bytes = shard_bytes(&official, &two, 0);
        // An idle Spark's measured 102 GiB MemAvailable holds half the table...
        assert!(check_shard_fits(0, host_bytes, 102 << 30).is_ok());
        // ...and a serving Spark's measured 55 GiB does not.
        assert!(check_shard_fits(0, host_bytes, 55 << 30).is_err());
        assert_eq!(parse_mem_available("MemTotal: 10 kB\nMemAvailable:   2048 kB\n")?, 2 << 20);
        assert!(parse_mem_available("MemTotal: 10 kB\n").is_err());
        Ok(())
    }

    #[test]
    fn a_shard_that_leaves_no_margin_is_refused() -> Result<()> {
        // The old check had 0 B margin, so a shard
        // exactly equal to MemAvailable was admitted and the kernel had no room
        // to fault its last page in.
        let official = ShardGeometry::official();
        let map = EngramColumnMap::even(2).unwrap();
        let host_bytes = shard_bytes(&official, &map, 0);
        assert!(check_shard_fits(0, host_bytes, host_bytes).is_err(), "0 B margin must refuse");
        assert!(check_shard_fits(0, host_bytes, host_bytes + ENGRAM_SHARD_MARGIN_BYTES).is_ok(),
            "shard + margin exactly fits");
        assert!(check_shard_fits(0, host_bytes, host_bytes + ENGRAM_SHARD_MARGIN_BYTES - 1).is_err(),
            "one byte short of the margin must refuse");
        Ok(())
    }

    /// Resident pages of this process (`/proc/self/statm` field 2).
    fn resident_pages() -> u64 {
        let statm = std::fs::read_to_string("/proc/self/statm").expect("/proc/self/statm");
        statm.split_whitespace().nth(1).and_then(|value| value.parse().ok()).expect("statm resident field")
    }

    /// Serializes the tests that measure process-wide RSS/VmLck: a concurrent mapping in another
    /// test would move the number between the before/after reads.
    static MAPPING_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn a_mapped_segment_is_populated_at_open_so_serving_takes_no_major_faults() -> Result<()> {
        let _serial = MAPPING_TEST_LOCK.lock().unwrap();
        // Without MADV_POPULATE_READ the mapping was
        // empty after startup and the first serve_rows took a major fault per
        // 4 KiB page on the Spark's single-threaded expert loop.
        //
        // The proof is the process's resident set, not `mincore`: mincore counts
        // page-cache residency, which a just-written fixture already has, so it
        // cannot tell a populated mapping from an untouched one. RSS only grows
        // when the mapping's pages have PTEs, which is exactly what populating
        // does at open.
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("rows.bin");
        let len = 8u64 << 20; // exactly 2 MiB-aligned: no padding past EOF
        std::fs::write(&path, vec![0x5au8; len as usize])?;
        let file = std::fs::File::open(&path)?;
        let before = resident_pages();
        let (base, _data_offset, mapped_len, _map_offset) = map_aligned(&file, 0, len)?;
        let after = resident_pages();
        // SAFETY: the mapping this test created.
        unsafe { libc::munmap(base.as_ptr().cast(), mapped_len); }
        let grew = after.saturating_sub(before) * 4096;
        assert!(grew >= len,
            "the mapping must be resident at open: RSS grew {grew} B, expected at least {len} B");
        Ok(())
    }

    /// Locked pages of this process (`/proc/self/status` `VmLck`, in kB).
    fn locked_kib() -> u64 {
        let status = std::fs::read_to_string("/proc/self/status").expect("/proc/self/status");
        status.lines().find(|line| line.starts_with("VmLck:"))
            .and_then(|line| line.split_whitespace().nth(1)).and_then(|value| value.parse().ok())
            .expect("VmLck field")
    }

    #[test]
    fn a_mapped_segment_is_mlocked_at_open() -> Result<()> {
        let _serial = MAPPING_TEST_LOCK.lock().unwrap();
        // After MADV_POPULATE_READ the backed range is mlocked, so global
        // reclaim cannot evict the shard. VmLck is the direct proof:
        // it counts exactly the pages mlock pinned. 4 MiB fits the build container's default
        // 8 MiB RLIMIT_MEMLOCK; the production container sets memlock=-1.
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("rows.bin");
        let len = 4u64 << 20; // exactly 2 MiB-aligned: no padding past EOF
        std::fs::write(&path, vec![0x5au8; len as usize])?;
        let file = std::fs::File::open(&path)?;
        let before = locked_kib();
        let (base, _data_offset, mapped_len, _map_offset) = map_aligned(&file, 0, len)?;
        let after = locked_kib();
        // SAFETY: the mapping this test created.
        unsafe { libc::munmap(base.as_ptr().cast(), mapped_len); }
        let grew = after.saturating_sub(before);
        assert!(grew >= len / 1024,
            "the mapping must be mlocked at open: VmLck grew {grew} kB, expected at least {} kB", len / 1024);
        Ok(())
    }

    #[test]
    fn the_mlock_off_switch_leaves_the_mapping_unlocked() -> Result<()> {
        let _serial = MAPPING_TEST_LOCK.lock().unwrap();
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("rows.bin");
        let len = 4u64 << 20;
        std::fs::write(&path, vec![0x5au8; len as usize])?;
        let file = std::fs::File::open(&path)?;
        let before = locked_kib();
        let (base, _data_offset, mapped_len, _map_offset) = map_aligned_with(&file, 0, len, false)?;
        let after = locked_kib();
        // SAFETY: the mapping this test created.
        unsafe { libc::munmap(base.as_ptr().cast(), mapped_len); }
        let grew = after.saturating_sub(before);
        assert!(grew < len / 1024,
            "the off-switch must leave the mapping unlocked: VmLck grew {grew} kB");
        Ok(())
    }

    #[test]
    fn the_mlock_key_defaults_on_and_accepts_off() {
        // ENGRAM_SHARD_MLOCK: unset/empty = ON (the ship default); 0/off/false/no = OFF.
        assert!(shard_mlock_enabled_from_lookup(|_| None));
        assert!(shard_mlock_enabled_from_lookup(|_| Some(String::new())));
        assert!(shard_mlock_enabled_from_lookup(|_| Some("1".into())));
        assert!(shard_mlock_enabled_from_lookup(|_| Some("on".into())));
        for off in ["0", "off", "false", "no", " OFF "] {
            assert!(!shard_mlock_enabled_from_lookup(|_| Some(off.into())), "{off} must be off");
        }
    }

    #[test]
    fn shard_mappings_are_huge_page_aligned_across_a_page_boundary() -> Result<()> {
        assert_eq!(ENGRAM_ROWS_PER_HUGE_PAGE, 7_943);
        // One head big enough to cross a 2 MiB page: 8,000 rows x 264 B.
        let mut geometry = small();
        geometry.heads[0][0] = 8_000;
        let (_dir, planes) = fixture(&geometry, false)?;
        let shard = open(&geometry, 0, &EngramColumnMap::even(1).unwrap(), &planes)?;
        assert!(shard.huge_page_aligned());
        for row in [0, ENGRAM_ROWS_PER_HUGE_PAGE - 1, ENGRAM_ROWS_PER_HUGE_PAGE, 7_999] {
            let mut out = [0u8; ENGRAM_ROW_BYTES];
            shard.lookup_row(row as u32, 1, &mut out)?;
            assert_eq!(out, pattern(0, row));
        }
        Ok(())
    }

    #[test]
    fn a_disabled_shard_is_inert_and_bad_inputs_are_refused() -> Result<()> {
        let shard = EngramShard::disabled();
        assert!(!shard.is_enabled() && !EngramShard::default().is_enabled());
        assert_eq!((shard.host(), shard.mapped_bytes()), (None, 0));
        assert!(shard.lookup_row(0, 1, &mut [0u8; ENGRAM_ROW_BYTES]).is_err());
        let geometry = small();
        let (_dir, planes) = fixture(&geometry, false)?;
        let map = EngramColumnMap::even(2).unwrap();
        assert!(open(&geometry, 2, &map, &planes).is_err(), "host 2 is outside even:2");
        let mut short = planes.clone();
        short[0][0][0].rows -= 1;
        assert!(open(&geometry, 0, &map, &short).is_err(), "a part that misses a row is refused");
        let mut wide = planes.clone();
        wide[1][0][0].row_bytes = 256;
        assert!(open(&geometry, 0, &map, &wide).is_err(), "planes must add up to 264 B rows");
        Ok(())
    }
}
