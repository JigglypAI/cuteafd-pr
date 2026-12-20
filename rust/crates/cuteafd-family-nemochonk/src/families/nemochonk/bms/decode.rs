//! Eager target attention. Interior prefill pages seal before attention.
//! Commit after prefill attention or after decode/verify acceptance.
use super::super::{
    layers::{carve_dsa_stage, validate_dsa_segments, DsaBatch, DsaKv, DsaSegment},
    state::DsaBank,
    workspace::{BmsSingleton, Workspace},
};
use super::{bind_target_reader, WriterPackage};
use crate::shared::{
    bms_kernels::{staging_slot_stride, CommitSeals, SealPlane, WaveSeals},
    bms_seal::{BmsSeal, PrefillSealer},
    memory::device::Stream,
    prefix::view,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    nemochonk::{
        NemoChonkMqaMode, NemoChonkSparseMqa, SparseMqaBatch, DECODE_ROWS, INDEX_TOPK,
        MQA_HEAD_DIM, MQA_KV_HEADS, PREFILL_ROWS,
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

fn check_interior(
    phase: Phase,
    rows: usize,
    packed_max: Option<usize>,
    singleton: Option<BmsSingleton>,
    present: bool,
) -> Result<()> {
    let page = cuteafd_core::KV_BMS_SEAL_ROWS;
    let required = match (phase, packed_max, singleton) {
        (Phase::Decode, None, None) => false,
        (Phase::Prefill, Some(widest), None) => widest > page,
        (Phase::Prefill, None, Some(scope)) => {
            ensure!(
                rows == scope.rows,
                "BMS singleton launch has {rows} rows, expected {}", scope.rows
            );
            let BmsSingleton { start, rows, call_end } = scope;
            let end = start.checked_add(rows).context("BMS singleton frontier overflow")?;
            ensure!(end <= call_end, "BMS singleton end {end} exceeds call end {call_end}");
            let seals = cuteafd_core::prefill_seals(start..end, call_end)
                .context("invalid BMS singleton unit")?;
            // A resumed page seals from staging only after attention.
            start % page == 0 && !seals.before.is_empty()
        }
        _ => anyhow::bail!("invalid BMS launch scope"),
    };
    ensure!(present == required, "missing or misplaced BMS interior seals");
    Ok(())
}

pub struct TargetDecode<'a> {
    bank: Rc<DsaBank<'a>>,
    stream: Rc<Stream<'a>>,
    cfg: NemoChonkConfig,
    writer: WriterPackage<'a>,
    reader: NemoChonkSparseMqa<'a>,
    prefill: NemoChonkSparseMqa<'a>,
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
        let prefill =
            bind_target_reader(device, programs, pages, NemoChonkMqaMode::Prefill, false)?;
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
            prefill,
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
                    ws.upload_seals(stream.device.library, &bytes, stream.raw)?;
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

    fn reader(&self, phase: Phase) -> &NemoChonkSparseMqa<'a> {
        match phase {
            Phase::Decode => &self.reader,
            Phase::Prefill => &self.prefill,
        }
    }

    pub fn check_workspace(&self, ws: &Workspace<'_>, stream: *mut std::ffi::c_void) -> Result<()> {
        ensure!(self.stream.raw == stream, "BMS requires rank stream");
        let table = ws.plane("dsa.slots")?;
        ensure!(
            table.device_id == self.stream.device.id
                && table.bytes >= ws.rows * cuteafd_core::KV_BMS_PREPARED_SEAL_ENTRY_BYTES,
            "BMS commit table is not admitted on the rank"
        );
        ws.require_scratch("sparse_mqa", self.reader(ws.phase).layout.scratch_bytes)
    }

    /// # Safety
    /// Embedding on this stream has consumed the token ids. The idle decode
    /// map and unit workspace are reserved on this stream and remain live
    /// and exclusive through the last prefill layer, including on error.
    pub(in crate::families::nemochonk) unsafe fn prepare_interior(
        &self,
        unit: &Workspace<'_>,
        decode: &Workspace<'_>,
        plan: &PrefillSealer,
        slots: &[i32],
    ) -> Result<()> {
        let open = self.bank.open.as_ref().context("missing BMS staging")?;
        let stream = &self.stream;
        let bank = decode.plane("dsa.slots")?;
        ensure!(
            unit.phase == Phase::Prefill
                && decode.phase == Phase::Decode
                && bank.device_id == stream.device.id
                && unit.plane("tokens")?.device_id == stream.device.id
                && unit.interior.borrow().is_none()
                && !open.failed.get(),
            "invalid BMS prefill workspaces"
        );
        unit.require_dsa_mapping(slots.len())?;
        let [before, after] = plan.lists();
        ensure!(
            !before.is_empty() && after.is_empty() && !plan.resumes_page(),
            "expected only complete BMS launch pages"
        );
        let (wave, bytes) =
            WaveSeals::prepare(plan, bank, open.layout.slots, self.pages(), slots.len())?;
        let mask = slots
            .iter()
            .flat_map(|slot| slot.to_le_bytes())
            .collect::<Vec<_>>();
        stream.device.run(|| {
            // SAFETY: both prior readers have issued on this stream. Invalidate
            // the decode map until a new decode table upload restores it.
            unsafe {
                unit.upload(stream.device.library, "tokens", &mask, stream.raw)?;
                decode.upload_seals(stream.device.library, &bytes, stream.raw)
            }
        })?;
        unit.interior.replace(Some(wave));
        Ok(())
    }

    /// Run after this step's Q/K/V projections and FP8 index selection.
    ///
    /// # Safety
    /// Retain bank, programs, stream and workspace through drain, including errors.
    /// The workspace must contain this step's projections, indices and uploaded
    /// target tables on this stream. Physical pages, segment tables and GDP
    /// slots must match a validated batch and any prepared interior seals. Retire on error.
    /// Only synchronous dispatch failures are detected here. If drain reports
    /// an asynchronous error, retire the step and discard the failed bank too.
    pub unsafe fn launch(
        &self,
        ws: &Workspace<'_>,
        block: usize,
        rows: usize,
        table_width: usize,
        segments: &[DsaSegment],
    ) -> Result<Buffer> {
        let open = self.bank.open.as_ref().context("missing BMS staging")?;
        ensure!(!open.failed.get(), "BMS bank failed during prior dispatch");
        let decode = ws.phase == Phase::Decode;
        let capacity = if decode { DECODE_ROWS } else { PREFILL_ROWS };
        ensure!(
            (1..=capacity).contains(&rows) && rows <= ws.rows,
            "invalid BMS target rows"
        );
        ws.require_dsa_mapping(rows)?;
        if !segments.is_empty() {
            ensure!(!decode, "packed BMS requires prefill");
            validate_dsa_segments(segments, rows)?;
        }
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
        if segments.is_empty() {
            ensure!(
                (1..=pages).contains(&table_width),
                "invalid BMS table width"
            );
        } else {
            ensure!(
                segments
                    .iter()
                    .all(|s| s.table_width <= pages
                        && s.page_table.device_id == self.stream.device.id),
                "invalid packed BMS table"
            );
        }
        ws.require_scratch("sparse_mqa", self.reader(ws.phase).layout.scratch_bytes)?;
        let stage = carve_dsa_stage(ws, &self.cfg, self.cfg.dsa.n_heads, rows)?;
        let physical = ws.rows("dsa.slots", 0, rows, 1, 8)?;
        let interior = ws.interior.borrow();
        check_interior(
            ws.phase,
            rows,
            segments.iter().map(|s| s.rows).max(),
            ws.bms_singleton.get(),
            interior.is_some(),
        )?;
        let slot_plane = if interior.is_some() {
            "tokens"
        } else {
            "gdp.slots"
        };
        let slots = ws.rows(slot_plane, 0, rows, 1, 4)?;
        let device = self.stream.device;
        ensure!(
            [pool, staging, physical, slots, stage[1], stage[2]]
                .iter()
                .all(|b| b.device_id == device.id && b.flags == 0 && !b.ptr.is_null()),
            "invalid BMS target device buffer"
        );
        let row_bytes = self.cfg.n_heads * self.cfg.head_dim * 2;
        let batch = |first: usize, count: usize, width, table| -> Result<SparseMqaBatch> {
            Ok(SparseMqaBatch {
                rows: count,
                num_cache_pages: pages,
                table_batch: if decode { count } else { 1 },
                table_width: width,
                topk_width: INDEX_TOPK,
                sm_scale: NemoChonkSparseMqa::default_sm_scale(),
                query: view(stage[0], first * row_bytes, count * row_bytes)?,
                kv_cache: pool,
                block_table: table,
                request_ids: ws.rows("request_ids", first, count, 1, 4)?,
                topk_indices: Some(ws.rows("topk_indices", first, count, INDEX_TOPK, 4)?),
                cache_seqlens: ws.rows("seqlens", first, count, 1, 4)?,
                output: view(stage[3], first * row_bytes, count * row_bytes)?,
                lse_out: None,
                scratch: ws.plane("scratch")?,
            })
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
                let attention = || -> Result<()> {
                    let reader = self.reader(ws.phase);
                    if segments.is_empty() {
                        let tables = if decode { rows } else { 1 };
                        let table = view(ws.plane("page_table")?, 0, tables * table_width * 4)?;
                        reader.launch(batch(0, rows, table_width, table)?, self.stream.raw)?;
                    } else {
                        for seg in segments {
                            reader.launch(
                                batch(seg.first, seg.rows, seg.table_width, seg.page_table)?,
                                self.stream.raw,
                            )?;
                        }
                    }
                    Ok(())
                };
                if let Some(wave) = interior.as_ref() {
                    // The output plane is untouched until sparse MQA. Its
                    // first bytes can hold [K | V] or just [V] until the
                    // launch-row seal consumes them on this same stream.
                    let width = MQA_KV_HEADS * MQA_HEAD_DIM * 2;
                    let pitch = open.layout.channels * 2;
                    ensure!(
                        pitch == width || pitch == 2 * width,
                        "invalid BMS launch pitch"
                    );
                    let dst = view(stage[3], 0, rows * pitch)?;
                    let offset = pitch - width;
                    let v = view(dst, offset, dst.bytes - offset)?;
                    if offset != 0 {
                        device.library.copy_d2d_2d_async(
                            dst,
                            pitch,
                            stage[1],
                            width,
                            width,
                            rows,
                            self.stream.raw,
                        )?;
                    }
                    device.library.copy_d2d_2d_async(
                        v,
                        pitch,
                        stage[2],
                        width,
                        width,
                        rows,
                        self.stream.raw,
                    )?;
                    let planes =
                        self.writer
                            .seals
                            .owner
                            .layer_planes(staging.ptr, dst.ptr, &[pool])?;
                    wave.around_attention(
                        &self.writer.seals,
                        planes,
                        staging_slot_stride(open.layout)?,
                        self.stream.raw,
                        attention,
                    )?;
                } else {
                    attention()?;
                }
            }
            Ok(())
        })?;
        open.failed.set(false);
        Ok(stage[3])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bms_launch_rejects_inconsistent_singleton_scope_even_with_seals() {
        let page = cuteafd_core::KV_BMS_SEAL_ROWS;
        let scope = BmsSingleton { start: 0, rows: page, call_end: 3 * page };
        let launch = |rows, scope| check_interior(Phase::Prefill, rows, None, Some(scope), true);
        // Both widths would require seals, but only one matches the planned member.
        assert!(launch(2 * page, scope).is_err());
        let short_call = BmsSingleton { call_end: page - 1, ..scope };
        assert!(launch(page, short_call).unwrap_err().to_string().contains("exceeds call end"));
        assert!(launch(page, BmsSingleton { start: usize::MAX, ..scope }).is_err());
    }

    #[test]
    fn bms_launch_requires_exact_interior_seal_presence() -> Result<()> {
        let page = cuteafd_core::KV_BMS_SEAL_ROWS;
        let check = |start, rows, call_end, present| {
            let scope = BmsSingleton { start, rows, call_end };
            check_interior(Phase::Prefill, rows, None, Some(scope), present)
        };
        // Equal launch widths on opposite sides of a call boundary.
        check(page, page, 3 * page, true)?;
        assert!(check(page, page, 3 * page, false).is_err());
        check(2 * page, page, 3 * page, false)?;
        assert!(check(2 * page, page, 3 * page, true).is_err());
        check(1, page - 1, 3 * page, false)?;
        assert!(check(1, page - 1, 3 * page, true).is_err());
        assert!(check_interior(Phase::Prefill, page, None, None, false).is_err());
        check_interior(Phase::Prefill, 2 * page, Some(page), None, false)?;
        assert!(check_interior(Phase::Prefill, 2 * page, Some(page), None, true).is_err());
        assert!(check_interior(Phase::Prefill, 2 * page, Some(page + 1), None, false).is_err());
        assert!(check_interior(Phase::Decode, page, None, None, true).is_err());
        Ok(())
    }
}
