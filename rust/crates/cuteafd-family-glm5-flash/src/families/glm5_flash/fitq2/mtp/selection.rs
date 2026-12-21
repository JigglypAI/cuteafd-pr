//! Single-sequence DSA selection. Pool pages are logical and contiguous.
//! Only the record page map can differ from identity.
use super::super::super::engine::{KPOOL, PAGE_ROWS, SPARSE_TOPK, UNIT_ROWS};
use super::*;
use cuteafd_ffi::programs::{Program, Scalar};

struct Layout {
    topk: usize,
    selected: usize,
    tables: usize,
    bytes: usize,
}

impl Layout {
    fn new(rows: usize, capacity: usize, pools: usize, topk: usize) -> Result<Self> {
        ensure!(topk > 0, "empty MTP top-k scratch");
        let selected = rows
            .checked_mul(pools)
            .and_then(|n| n.checked_mul(4))
            .context("MTP pool selection overflow")?;
        // Per-row complete pool counts, one identity pool map (both
        // directions), then one shared MLA page table.
        let tables = rows
            .checked_add(capacity.div_ceil(UNIT_ROWS))
            .and_then(|n| n.checked_add(capacity.div_ceil(PAGE_ROWS)))
            .and_then(|n| n.checked_mul(4))
            .context("MTP index tables overflow")?;
        let topk = topk
            .checked_next_multiple_of(4)
            .context("MTP top-k alignment overflow")?;
        let bytes = topk
            .checked_add(selected)
            .and_then(|n| n.checked_add(tables))
            .context("MTP selection workspace overflow")?;
        Ok(Self {
            topk,
            selected,
            tables,
            bytes,
        })
    }

    fn views(&self, scratch: Buffer) -> Result<[Buffer; 3]> {
        Ok([
            view(scratch, 0, self.topk)?,
            view(scratch, self.topk, self.selected)?,
            view(scratch, self.topk + self.selected, self.tables)?,
        ])
    }
}

// A later row can complete a pool, or rollback can leave its old key in
// memory. Its last token must be strictly before this row's causal length.
fn tables(dst: &mut [i32], retained: &[i32], writes: &[i64], dense: usize) -> Result<bool> {
    let count = retained.len() + writes.len();
    let (lengths, rest) = dst.split_at_mut(writes.len());
    let (identity, pages) = rest.split_at_mut(count.div_ceil(UNIT_ROWS));
    for (i, slot) in retained
        .iter()
        .copied()
        .chain(writes.iter().map(|&s| s as i32))
        .enumerate()
    {
        let page = &mut pages[i / PAGE_ROWS];
        if i % PAGE_ROWS == 0 {
            *page = slot / PAGE_ROWS as i32;
        }
        if slot != *page * PAGE_ROWS as i32 + (i % PAGE_ROWS) as i32 {
            ensure!(count <= dense, "sparse MTP needs page-aligned record slots");
            return Ok(false);
        }
    }
    for (page, dst) in identity.iter_mut().enumerate() {
        *dst = page as i32;
    }
    for (row, dst) in lengths.iter_mut().enumerate() {
        *dst = ((retained.len() + row + 1) / KPOOL) as i32;
    }
    Ok(true)
}

// A row first needs scoring at the completion of pool k+1. Reuse
// exactly the same table width when that row runs by itself.
fn score_rows(lengths: &[i32], pools: usize) -> impl Iterator<Item = (usize, i32)> + '_ {
    lengths
        .iter()
        .enumerate()
        .filter_map(move |(row, &length)| {
            let complete = length as usize;
            (complete > pools).then_some((row, complete.div_ceil(PAGE_ROWS) as i32))
        })
}

pub(super) struct Selection<'a> {
    pools: usize,
    topk: Program<'a>,
    expand: Program<'a>,
    layout: Layout,
    dense: usize,
    upload: Vec<i32>,
}

impl<'a> Selection<'a> {
    pub fn load(
        programs: &'a Programs<'a>,
        cfg: &GlmNextConfig,
        heads: usize,
        rows: usize,
        capacity: usize,
        cap: &str,
    ) -> Result<Self> {
        let name = format!("glmf_index_topk_decode_{cap}");
        let topk = programs.program(
            &name,
            &[
                "q_fp8",
                "weights",
                "index_k_cache",
                "page_table",
                "cache_lengths",
                "output_indices",
                "scratch",
            ],
        )?;
        let spec = topk.spec();
        let g = &spec.geometry;
        let pools = cfg.index_topk / KPOOL;
        ensure!(
            spec.capacity_rows as usize >= rows
                && spec.scalar_kinds == *b"iii"
                && g["max_rows"] == spec.capacity_rows
                && g["mode"] == "decode"
                && g["heads"] == heads
                && g["topk"] == pools
                && cfg.index_kpool == KPOOL
                && cfg.index_topk.is_multiple_of(KPOOL)
                && g["max_pages"]
                    .as_u64()
                    .is_some_and(|n| n >= capacity.div_ceil(UNIT_ROWS) as u64),
            "incompatible MTP {name} geometry"
        );
        let scratch = usize::try_from(
            *spec
                .scratch
                .get("scratch")
                .context("missing MTP top-k scratch")?,
        )?;
        let layout = Layout::new(rows, capacity, pools, scratch)?;
        let expand = programs.program(
            "glmf_index_expand",
            &[
                "positions",
                "pools",
                "pool_logical",
                "page_table",
                "indices",
                "lengths",
            ],
        )?;
        let spec = expand.spec();
        let g = &spec.geometry;
        let dense = cfg.dense_context();
        ensure!(
            spec.scalar_kinds == *b"ii"
                && g["pools"] == pools
                && g["width"] == SPARSE_TOPK
                && g["dense_limit"] == dense,
            "incompatible MTP index expansion"
        );
        Ok(Self {
            pools,
            topk,
            expand,
            dense,
            upload: vec![0; layout.tables / 4],
            layout,
        })
    }

    pub fn bytes(&self) -> usize {
        self.layout.bytes
    }

    pub fn upload_buffer(&self, scratch: Buffer) -> Result<Buffer> {
        Ok(self.layout.views(scratch)?[2])
    }

    // SAFETY: caller has validated physical slots and launched the producer
    // on this stream. Its outputs and positions stay live until expansion.
    pub unsafe fn launch(
        &mut self,
        stream: &Stream<'_>,
        retained: &[i32],
        writes: &[i64],
        positions: Buffer,
        cache: Buffer,
        iq: Buffer,
        weights: Buffer,
        scratch: Buffer,
        indices: Buffer,
        lengths: Buffer,
    ) -> Result<bool> {
        let rows = writes.len();
        let count = retained.len() + rows;
        let pool_pages = count.div_ceil(UNIT_ROWS);
        let words = rows + pool_pages + count.div_ceil(PAGE_ROWS);
        let upload = &mut self.upload[..words];
        if !tables(upload, retained, writes, self.dense)? {
            return Ok(false);
        }
        let [workspace, selected, dst] = self.layout.views(scratch)?;
        let identity = view(dst, rows * 4, pool_pages * 4)?;
        let pages = view(dst, (rows + pool_pages) * 4, count.div_ceil(PAGE_ROWS) * 4)?;
        let library = stream.device.library;
        // SAFETY: initialized i32 table, pre-reserved destination. The top-k
        // export requires initially zero scratch, shared here with the
        // retired producer. Each launch uses a single identity table row.
        unsafe {
            library.copy_h2d_reserved(
                dst,
                std::slice::from_raw_parts(upload.as_ptr().cast(), size_of_val(upload)),
                stream.raw,
            )?;
            if count > self.dense {
                library.cuda_zero_bytes_async(workspace, workspace.bytes, stream.raw)?;
            }
            let pitch = self.pools * 4;
            for (row, width) in score_rows(&upload[..rows], self.pools) {
                let width = Scalar::I32(width);
                let at = |b: Buffer| view(b, row * (b.bytes / rows), b.bytes / rows);
                self.topk.launch(
                    &[
                        at(iq)?.ptr,
                        at(weights)?.ptr,
                        cache.ptr,
                        identity.ptr,
                        view(dst, row * 4, 4)?.ptr,
                        view(selected, row * pitch, pitch)?.ptr,
                        workspace.ptr,
                    ],
                    &[Scalar::I32(1), width, width],
                    stream.raw,
                )?;
            }
            // Dense rows ignore selected. Sparse rows read exactly the top-k
            // just written and append the open tail, on the same stream.
            self.expand.launch(
                &[
                    positions.ptr,
                    selected.ptr,
                    identity.ptr,
                    pages.ptr,
                    indices.ptr,
                    lengths.ptr,
                ],
                &[Scalar::I32(rows as i32), Scalar::I32(0)],
                stream.raw,
            )?;
        }
        Ok(true)
    }
}

#[test]
fn glmf_fitq2_selection_rollback() -> Result<()> {
    // Complete pool 513, then reject its last two tokens. A replacement
    // token must not make that pool visible until the next completion.
    let history: Vec<i32> = (0..2056).collect();
    let mut upload = [0; 3 + 9 + 33];
    assert!(tables(&mut upload, &history[..2055], &[2055], 2051)?);
    assert_eq!(upload[0], 514);
    assert!(tables(&mut upload, &history[..2054], &[2054], 2051)?);
    assert_eq!(upload[0], 513);
    assert!(score_rows(&upload[..1], 512).eq([(0, 9)]));
    assert!(tables(
        &mut upload,
        &history[..2054],
        &[2054, 2055, 2056],
        2051
    )?);
    assert_eq!(&upload[..3], &[513, 514, 514]);
    assert_eq!(&upload[3..12], &[0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(upload[44], 32);
    assert!(tables(
        &mut upload,
        &history[..2050],
        &[2050, 2051, 2052],
        2051
    )?);
    assert_eq!(&upload[..3], &[512, 513, 513]);
    assert!(score_rows(&upload[..3], 512).eq([(1, 9), (2, 9)]));
    assert!(score_rows(&upload[..1], 512).next().is_none());
    assert!(tables(&mut upload, &history[..2051], &[2053], 2051).is_err());
    assert!(!tables(&mut upload, &history[..2050], &[2053], 2051)?);
    // MLA page order can differ from logical pool order.
    assert!(tables(&mut upload, &history[64..128], &[0, 1], 2051)?);
    assert_eq!(&upload[..5], &[16, 16, 0, 1, 0]);
    Ok(())
}

#[test]
fn glmf_fitq2_selection_layout() -> Result<()> {
    let layout = Layout::new(3, 2112, 512, 8_653_824)?;
    assert_eq!(layout.bytes, 8_653_824 + (3 * 512 + 3 + 9 + 33) * 4);
    assert!(Layout::new(3, 2112, 512, 0).is_err());
    assert!(Layout::new(usize::MAX, 2112, 512, 1).is_err());
    assert!(Layout::new(3, 2112, 512, usize::MAX).is_err());
    Ok(())
}
