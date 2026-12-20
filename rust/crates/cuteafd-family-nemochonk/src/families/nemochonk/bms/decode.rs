//! Eager target decode/verify only. Open pages remain tentative until the
//! existing acceptance path commits the kept rows.
use super::super::{
    layers::{carve_dsa_stage, DsaBatch, DsaKv},
    state::DsaBank,
    workspace::Workspace,
};
use super::{bind_target_reader, WriterPackage};
use crate::shared::{
    bms_kernels::{staging_slot_stride, CommitSeals, SealPlane},
    bms_seal::BmsSeal,
    memory::device::Stream,
    prefix::view,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    nemochonk::{
        NemoChonkMqaMode, NemoChonkSparseMqa, SparseMqaBatch, DECODE_ROWS, INDEX_TOPK,
        MQA_HEAD_DIM, MQA_KV_HEADS,
    },
    programs::{Programs, Scalar},
    CuteafdDeviceBuffer as Buffer,
};
use cuteafd_loader_nemochonk::families::nemochonk::{
    cache::dsa_owner,
    config::{BlockMixer, NemoChonkConfig},
    workspace::Phase,
};
use std::rc::Rc;

pub struct TargetDecode<'a> {
    bank: Rc<DsaBank<'a>>,
    stream: Rc<Stream<'a>>,
    cfg: NemoChonkConfig,
    writer: WriterPackage<'a>,
    reader: NemoChonkSparseMqa<'a>,
    layers: Vec<Vec<SealPlane>>,
}

impl<'a> TargetDecode<'a> {
    pub fn bind(
        bank: Rc<DsaBank<'a>>,
        stream: Rc<Stream<'a>>,
        cfg: &NemoChonkConfig,
        programs: &'a Programs<'a>,
        rank: usize,
        ranks: usize,
    ) -> Result<Self> {
        let pages = bank.layout();
        let device = stream.device;
        let open = bank.open.as_ref().context("missing BMS staging")?;
        ensure!(
            cfg.n_heads == pages.target_q_heads
                && cfg.head_dim == MQA_HEAD_DIM
                && cfg.n_kv_heads == MQA_KV_HEADS
                && cfg.dsa.topk == INDEX_TOPK,
            "BMS target geometry mismatch"
        );
        let writer = WriterPackage::bind(device, programs, pages)?;
        let reader = bind_target_reader(device, programs, pages, NemoChonkMqaMode::Decode, false)?;
        ensure!(
            open.layout.channels == writer.seals.owner.channels()
                && open.layout.layers == pages.owned_kv_blocks().count()
                && !open.failed.get(),
            "unavailable BMS staging"
        );
        // Use the same owner map as the eager plan. No row-KV fallback is
        // possible, even for shared-indexer blocks.
        ensure!(rank < ranks && matches!(ranks, 1 | 2), "unknown BMS rank");
        let mut layers = Vec::with_capacity(open.layout.layers);
        for (block, spec) in cfg.blocks.iter().enumerate() {
            let owned = dsa_owner(cfg, block, ranks) == Some(rank);
            ensure!(
                pages.owns_kv(block) == owned
                    && pages.owns_indexer(block) == (owned && spec.has_indexer()),
                "BMS block {block} ownership mismatch on rank {rank}"
            );
            if owned {
                let (pool, staging) = bank.bms_layer(block)?;
                ensure!(
                    [pool, staging]
                        .iter()
                        .all(|b| b.device_id == device.id && b.flags == 0 && !b.ptr.is_null()),
                    "BMS commit layer on wrong device"
                );
                // CommitSeals can only read staging, never prefill launch rows.
                layers.push(writer.seals.owner.layer_planes(
                    staging.ptr,
                    std::ptr::null_mut(),
                    &[pool],
                )?);
            }
        }
        ensure!(
            !layers.is_empty() && layers.len() == open.layout.layers,
            "incomplete BMS commit layers"
        );
        Ok(Self {
            layers,
            bank,
            stream,
            cfg: cfg.clone(),
            writer,
            reader,
        })
    }

    /// One ordered upload per rank after the last attention reader. The
    /// decode slot map is dead until the next table upload. Each completed
    /// page uses two i32s, and at most one page completes per input row.
    ///
    /// # Safety
    /// Each workspace belongs to its target and has reserved its uploads on
    /// that stream. All producers have issued, and all owners live through
    /// drain, including terminal retirement on any error.
    pub(in crate::families::nemochonk) unsafe fn commit(
        ranks: &[(&Self, &Workspace<'_>)],
        seals: &[BmsSeal],
    ) -> Result<()> {
        ensure!(!ranks.is_empty(), "no BMS commit owners");
        let mut plans = Vec::with_capacity(ranks.len());
        for &(target, ws) in ranks {
            let open = target.bank.open.as_ref().context("missing BMS staging")?;
            let table = ws.plane("dsa.slots")?;
            ensure!(
                !open.failed.get()
                    && ws.phase == Phase::Decode
                    && table.device_id == target.stream.device.id
                    && table.flags == 0,
                "invalid BMS commit owner"
            );
            let (plan, bytes) =
                CommitSeals::prepare(seals, table, open.layout.slots, target.pages())?;
            plans.push((plan, bytes, staging_slot_stride(open.layout)?, &open.failed));
        }
        // A partial issue retires the entire TP group, including ranks that
        // already succeeded and ranks that did not launch yet.
        for (_, _, _, failed) in &plans {
            failed.set(true);
        }
        for (&(target, ws), (plan, bytes, stride, _)) in ranks.iter().zip(plans) {
            let stream = &target.stream;
            stream.device.run(|| {
                // SAFETY: prepared on this exact ordered plane. The rank owns
                // all bound staging and pool allocations through terminal drain.
                unsafe {
                    ws.upload(stream.device.library, "dsa.slots", &bytes, stream.raw)?;
                    plan.launch(&target.writer.seals, &target.layers, stride, stream.raw)
                }
            })?;
        }
        for &(target, _) in ranks {
            target
                .bank
                .open
                .as_ref()
                .expect("checked BMS staging")
                .failed
                .set(false);
        }
        Ok(())
    }

    pub fn retire(&self) {
        if let Some(open) = &self.bank.open {
            open.failed.set(true);
        }
    }

    pub fn pages(&self) -> usize {
        self.bank.layout().pages()
    }

    pub fn batch(&self, block: usize, rows: usize, width: usize) -> Result<DsaBatch<'_>> {
        let Some(BlockMixer::Dsa { has_indexer, .. }) =
            self.cfg.blocks.get(block).map(|b| &b.mixer)
        else {
            anyhow::bail!("expected DSA block {block}")
        };
        self.bank.bms_layer(block)?;
        Ok(DsaBatch {
            kv: DsaKv::Bms(self),
            indexer_cache: has_indexer
                .then(|| self.bank.indexer_layer(block))
                .transpose()?,
            table_batch: rows,
            table_width: width,
            table_stride: width,
            segments: &[],
        })
    }

    pub fn check_workspace(&self, ws: &Workspace<'_>, stream: *mut std::ffi::c_void) -> Result<()> {
        ensure!(
            self.stream.raw == stream && ws.phase == Phase::Decode,
            "BMS requires rank decode stream"
        );
        let table = ws.plane("dsa.slots")?;
        ensure!(
            table.device_id == self.stream.device.id
                && table.bytes >= DECODE_ROWS * cuteafd_core::KV_BMS_PREPARED_SEAL_ENTRY_BYTES,
            "BMS commit table is not admitted on the rank"
        );
        ws.require_scratch("sparse_mqa", self.reader.layout.scratch_bytes)
    }

    /// Run after this step's Q/K/V projections and FP8 index selection.
    ///
    /// # Safety
    /// Retain bank, programs, stream and workspace through drain, including errors.
    /// The workspace must contain this step's projections, indices and uploaded
    /// decode tables on this stream. Physical pages and GDP slot IDs must have
    /// passed the decode batch checks for this bank. Retire the step on error.
    /// Only synchronous dispatch failures are detected here. If drain reports
    /// an asynchronous error, retire the step and discard the failed bank too.
    pub unsafe fn launch(
        &self,
        ws: &Workspace<'_>,
        block: usize,
        rows: usize,
        table_width: usize,
    ) -> Result<Buffer> {
        let open = self.bank.open.as_ref().context("missing BMS staging")?;
        ensure!(!open.failed.get(), "BMS bank failed during prior dispatch");
        ensure!(
            ws.phase == Phase::Decode
                && (1..=DECODE_ROWS).contains(&rows)
                && rows <= ws.rows
                && (1..=i32::MAX as usize).contains(&table_width),
            "invalid BMS decode shape"
        );
        let Some(BlockMixer::Dsa {
            indexer_source_block,
            ..
        }) = self.cfg.blocks.get(block).map(|b| &b.mixer)
        else {
            anyhow::bail!("expected DSA block {block}")
        };
        ensure!(
            ws.last_indexer_block() == Some(*indexer_source_block),
            "missing BMS top-k indices"
        );
        let (pool, staging) = self.bank.bms_layer(block)?;
        let pages = self.bank.layout().pages();
        ensure!(table_width <= pages, "BMS table width exceeds the KV pool");
        ws.require_scratch("sparse_mqa", self.reader.layout.scratch_bytes)?;
        let stage = carve_dsa_stage(ws, &self.cfg, self.cfg.dsa.n_heads, rows)?;
        let physical = ws.rows("dsa.slots", 0, rows, 1, 8)?;
        let slots = ws.rows("gdp.slots", 0, rows, 1, 4)?;
        let device = self.stream.device;
        ensure!(
            [pool, staging, physical, slots, stage[1], stage[2]]
                .iter()
                .all(|b| b.device_id == device.id && b.flags == 0 && !b.ptr.is_null()),
            "invalid BMS decode device buffer"
        );
        let batch = SparseMqaBatch {
            rows,
            num_cache_pages: pages,
            table_batch: rows,
            table_width,
            topk_width: INDEX_TOPK,
            sm_scale: NemoChonkSparseMqa::default_sm_scale(),
            query: stage[0],
            kv_cache: pool,
            block_table: view(ws.plane("page_table")?, 0, rows * table_width * 4)?,
            request_ids: ws.rows("request_ids", 0, rows, 1, 4)?,
            topk_indices: Some(ws.rows("topk_indices", 0, rows, INDEX_TOPK, 4)?),
            cache_seqlens: ws.rows("seqlens", 0, rows, 1, 4)?,
            output: stage[3],
            lse_out: None,
            scratch: ws.plane("scratch")?,
        };
        let args = [
            Scalar::I64(staging_slot_stride(open.layout)?),
            Scalar::I64(i64::try_from(pages)?),
            Scalar::I32(i32::try_from(rows)?),
        ];
        // A failed writer or reader may leave partial writes. Rebinding a new
        // reader must not make the underlying bank reusable.
        device.run(|| {
            open.failed.set(true);
            // SAFETY: checked owned layer and workspace extents above. The caller
            // maintains index bounds, stream ordering and allocation lifetimes.
            unsafe {
                self.writer.open.launch(
                    &[
                        stage[1].ptr,
                        stage[2].ptr,
                        pool.ptr,
                        staging.ptr,
                        physical.ptr,
                        slots.ptr,
                    ],
                    &args,
                    self.stream.raw,
                )?;
                self.reader.launch(batch, self.stream.raw)?;
            }
            Ok(())
        })?;
        open.failed.set(false);
        Ok(batch.output)
    }
}
