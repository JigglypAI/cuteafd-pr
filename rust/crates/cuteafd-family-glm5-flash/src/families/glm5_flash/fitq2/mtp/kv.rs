//! Single-rank NoPE draft records. The target's slot and record arenas are never borrowed.
use super::*;
use crate::shared::memory::weight_arena::DeviceArena;
use cuteafd_core::PhysicalKvLayout;
use cuteafd_ffi::programs::{Program, Scalar};

const KV: &str = "glmf/draft/mtp/records";
const WORK: &str = "glmf/draft/mtp/rank-norm";

struct Storage {
    kv: WeightArenaLayout,
    work: WeightArenaLayout,
    capacity: usize,
    records: usize,
    slots: usize,
    q: usize,
    scratch: usize,
    query: usize,
    pitches: [usize; 2],
}

impl Storage {
    fn plan(cfg: &GlmNextConfig, capacity: usize, rows: usize, scratch: usize) -> Result<Self> {
        cfg.kv_cache.format().nope()?;
        ensure!(
            !cfg.kv_cache.is_bms(),
            "MTP BMS needs a staging and seal owner"
        );
        ensure!(
            cfg.kv_lora_rank == cuteafd_core::MLA_LATENT_DIMS,
            "invalid MTP NoPE latent width"
        );
        let page = cuteafd_core::KV_BMS_SEAL_ROWS;
        ensure!(
            rows > 0
                && capacity >= rows
                && capacity.is_multiple_of(page)
                && i64::try_from(capacity).is_ok(),
            "invalid MTP record capacity"
        );
        let records = (capacity / page)
            .checked_mul(cfg.records_bytes(page))
            .context("MTP KV overflow")?;
        let slots = rows
            .checked_mul(size_of::<i64>())
            .context("MTP slot overflow")?;
        let q = rows
            .checked_mul(cfg.q_lora_rank)
            .and_then(|n| n.checked_mul(2))
            .context("MTP query overflow")?;
        ensure!(
            q.checked_add(
                rows.checked_mul(cfg.kv_lora_rank * 2)
                    .context("MTP KV rank overflow")?
            )
            .is_some_and(|n| n <= scratch),
            "short MTP rank scratch"
        );
        let pitch = |width: usize| {
            cfg.heads
                .checked_mul(width)
                .and_then(|n| n.checked_mul(2))
                .filter(|&n| n > 0)
                .context("invalid MTP head width")
        };
        let pitches = [pitch(cfg.qk_nope_dim)?, pitch(cfg.kv_lora_rank)?];
        // Rank normalization retires its scratch before Q-B writes on this stream.
        let scratch = scratch.max(rows.checked_mul(pitches[0]).context("MTP Q-B overflow")?);
        let query = rows
            .checked_mul(pitches[1])
            .context("MTP absorbed query overflow")?;
        Ok(Self {
            pitches,
            query,
            kv: WeightArenaLayout::new(KV, [("records".into(), records)])?,
            work: WeightArenaLayout::new(
                WORK,
                [
                    ("slots".into(), slots),
                    ("q_resid".into(), q),
                    ("scratch".into(), scratch),
                    ("query".into(), query),
                ],
            )?,
            capacity,
            records,
            slots,
            q,
            scratch,
        })
    }

    fn bind<'a>(self, device: Device<'a>, kv: usize, work: usize) -> Result<Buffers<'a>> {
        ensure!(
            self.kv.bytes() == kv && self.work.bytes() == work,
            "MTP writer admission mismatch"
        );
        device.run(|| {
            let records = DeviceArena::new(device, self.kv, ArenaTag::drafter_kv(KV))?;
            let arena =
                workspace_arena(device.library, self.work, ArenaTag::drafter_workspace(WORK))?;
            Ok(Buffers {
                capacity: self.capacity,
                pitches: self.pitches,
                query: arena.view("query", self.query)?,
                records: records.view("records", self.records)?,
                slots: arena.view("slots", self.slots)?,
                q: arena.view("q_resid", self.q)?,
                scratch: arena.view("scratch", self.scratch)?,
            })
        })
    }
}

struct Buffers<'a> {
    capacity: usize,
    records: Allocation<'a>,
    slots: Allocation<'a>,
    q: Allocation<'a>,
    scratch: Allocation<'a>,
    query: Allocation<'a>,
    pitches: [usize; 2],
}

impl Buffers<'_> {
    fn query_views(&self, rows: usize) -> Result<[Buffer; 2]> {
        let active = |buffer, pitch| {
            view(
                buffer,
                0,
                rows.checked_mul(pitch).context("MTP query size overflow")?,
            )
        };
        Ok([
            active(self.scratch.buffer, self.pitches[0])?,
            active(self.query.buffer, self.pitches[1])?,
        ])
    }

    fn check_slots(&self, slots: &[i64]) -> Result<()> {
        ensure!(
            !slots.is_empty() && size_of_val(slots) <= self.slots.buffer.bytes,
            "MTP slot table length"
        );
        for (i, &slot) in slots.iter().enumerate() {
            ensure!(
                slot >= 0 && (slot as u64) < self.capacity as u64 && !slots[..i].contains(&slot),
                "invalid or repeated MTP write slot {slot}"
            );
        }
        Ok(())
    }
}

/// Exact physical charges for three independently named backings.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MlaBytes {
    pub input: usize,
    pub records: usize,
    pub writer: usize,
}

pub struct MlaProjection<'w, 'a> {
    input: InputProjection<'w, 'a>,
    writer: Program<'a>,
    absorb: Program<'a>,
    storage: Storage,
}

impl<'w, 'a> MlaProjection<'w, 'a> {
    /// Bind the same fused rank norms and latent writer as core_mla_producer.
    pub fn load(
        weights: &'w DenseWeights<'a>,
        cfg: &GlmNextConfig,
        programs: &'a Programs<'a>,
        rows: usize,
        capacity: usize,
    ) -> Result<Self> {
        let input = InputProjection::load(weights, cfg, programs, rows)?;
        ensure!(
            cfg.kv_cache == programs.mla_record() && !cfg.kv_cache.is_bms(),
            "MTP requires matching non-BMS MLA programs"
        );
        let cap = super::super::super::engine::decode_cap(rows);
        let name = format!("glmf_stage_rank_norm_{cap}");
        let device = input.weights.input_norm.device;
        let writer = device.run(|| {
            programs.program(
                &name,
                &[
                    "q_a",
                    "kv_a",
                    "q_a_norm",
                    "kv_a_norm",
                    "kv_slots",
                    "q_resid",
                    "kv_cache",
                    "scratch",
                ],
            )
        })?;
        let spec = writer.spec();
        let g = &spec.geometry;
        ensure!(
            spec.capacity_rows as usize >= rows
                && g["max_rows"] == spec.capacity_rows
                && spec.scalar_kinds == [b'i']
                && g["q_lora_rank"] == cfg.q_lora_rank
                && g["kv_lora_rank"] == cfg.kv_lora_rank
                && g["norm_eps"].as_f64() == Some(cfg.rms_norm_eps)
                && g["page_rows"] == cuteafd_core::KV_BMS_SEAL_ROWS,
            "incompatible MTP {name} geometry"
        );
        let scratch = usize::try_from(
            *spec
                .scratch
                .get("scratch")
                .context("missing MTP rank scratch")?,
        )?;
        let storage = Storage::plan(cfg, capacity, rows, scratch)?;
        let name = format!("glmf_stage_absorb_{cap}");
        let absorb = device.run(|| programs.program(&name, &["a", "w", "out"]))?;
        let spec = absorb.spec();
        let g = &spec.geometry;
        ensure!(
            spec.capacity_rows as usize >= rows
                && spec.scalar_kinds == [b'i']
                && g["max_rows"] == spec.capacity_rows
                && g["stage"] == "absorb"
                && g["heads"] == cfg.heads
                && g["kv_lora_rank"] == cfg.kv_lora_rank
                && g["qk_nope_dim"] == cfg.qk_nope_dim,
            "incompatible MTP {name} geometry"
        );
        Ok(Self {
            absorb,
            input,
            writer,
            storage,
        })
    }

    pub fn bytes(&self) -> MlaBytes {
        MlaBytes {
            input: self.input.workspace_bytes(),
            records: self.storage.kv.bytes(),
            writer: self.storage.work.bytes(),
        }
    }

    /// Reserve the slot uploader outside capture, before any queued lane work.
    pub fn bind<'s>(
        self,
        admitted: MlaBytes,
        stream: &'s Stream<'a>,
    ) -> Result<MlaLane<'s, 'w, 'a>> {
        ensure!(admitted == self.bytes(), "MTP MLA admission mismatch");
        let device = self.input.weights.input_norm.device;
        ensure!(
            device.id == stream.device.id && std::ptr::eq(device.library, stream.device.library),
            "MTP upload stream device mismatch"
        );
        let input = self.input.bind(admitted.input)?;
        let buffers = self
            .storage
            .bind(device, admitted.records, admitted.writer)?;
        // SAFETY: fresh destination on this device, no queued users. The lane
        // borrows this stream for every upload and writer launch.
        device.run(|| unsafe {
            device
                .library
                .reserve_h2d_ordered(buffers.slots.buffer, stream.raw)
        })?;
        Ok(MlaLane {
            stream,
            absorb: self.absorb,
            input,
            writer: self.writer,
            buffers,
        })
    }
}

pub struct MlaLane<'s, 'w, 'a> {
    stream: &'s Stream<'a>,
    input: InputLane<'w, 'a>,
    writer: Program<'a>,
    absorb: Program<'a>,
    buffers: Buffers<'a>,
}

/// Active rows for the residual, indexer input and Q-B projection.
pub struct WrittenRows {
    pub residual: Buffer,
    pub normalized: Buffer,
    pub q_resid: Buffer,
    /// BF16 [rows, heads, kv_lora_rank] for the NoPE attention reader.
    pub query: Buffer,
}

impl MlaLane<'_, '_, '_> {
    /// Only slots successfully written on this lane are initialized.
    pub fn records(&self) -> Buffer {
        self.buffers.records.buffer
    }

    /// Write one private physical record per row. Consume the returned views before reuse.
    ///
    /// # Safety
    /// As for [InputLane::launch]. Use one serialized stream outside capture. Keep
    /// the lane and inputs alive through completion even on partial launch errors.
    /// The caller owns slot retirement and must order all readers before overwrite.
    pub unsafe fn launch(
        &mut self,
        slots: &[i64],
        embedding: Buffer,
        target: Buffer,
    ) -> Result<WrittenRows> {
        let stream = self.stream;
        let b = &self.buffers;
        b.check_slots(slots)?;
        let rows = slots.len();
        let [q_b, query] = b.query_views(rows)?;
        let count = Scalar::I32(i32::try_from(rows)?);
        // SAFETY: same inputs and stream, with lifetime guaranteed by caller.
        let inputs = unsafe {
            self.input
                .launch_mla_inputs(stream, rows, embedding, target)?
        };
        let w = &self.input.weights;
        let device = b.records.device;
        let q_resid = view(b.q.buffer, 0, inputs.q_a.bytes)?;
        let normalized = view(self.input.planes.joined.buffer, 0, inputs.residual.bytes)?;
        device.run(|| {
            // SAFETY: initialized i64 elements have no padding. The ordered
            // uploader stages the slice before returning and uses the full
            // admitted destination. All writer operands share this stream.
            unsafe {
                let bytes = std::slice::from_raw_parts(slots.as_ptr().cast(), size_of_val(slots));
                device
                    .library
                    .copy_h2d_reserved(b.slots.buffer, bytes, stream.raw)?;
                self.writer.launch(
                    &[
                        inputs.q_a.ptr,
                        inputs.kv_a.ptr,
                        w.rank_norms[0].buffer.ptr,
                        w.rank_norms[1].buffer.ptr,
                        b.slots.buffer.ptr,
                        q_resid.ptr,
                        b.records.buffer.ptr,
                        b.scratch.buffer.ptr,
                    ],
                    &[count],
                    stream.raw,
                )?;
            }
            self.input
                .q_b
                .local(rows, q_resid, w.q_b, &self.input.scratch, q_b, stream.raw)?;
            // SAFETY: Q-B consumed q_resid and wrote the full active head rows
            // on this stream. UK and the disjoint query match the bound geometry.
            unsafe {
                self.absorb
                    .launch(&[q_b.ptr, w.uk.buffer.ptr, query.ptr], &[count], stream.raw)?;
            }
            Ok(WrittenRows {
                query,
                residual: inputs.residual,
                normalized,
                q_resid,
            })
        })
    }
}

#[cfg(test)]
pub(super) fn check_storage(device: Device<'_>, cfg: &GlmNextConfig) -> Result<()> {
    // The reduced-width checkpoint exercises weight mounting. The family
    // writer requires the native 512-channel NoPE record.
    assert!(Storage::plan(cfg, 128, 3, 8192).is_err());
    let mut cfg = cfg.clone();
    cfg.kv_lora_rank = cuteafd_core::MLA_LATENT_DIMS;
    let page = cuteafd_core::KV_BMS_SEAL_ROWS;
    let scratch = 3 * (cfg.q_lora_rank + cfg.kv_lora_rank) * 2;
    let mut bms = cfg.clone();
    bms.kv_cache = cuteafd_core::MlaKvLayout::I4m;
    assert!(Storage::plan(&bms, page, 3, scratch).is_err());
    let plan = || Storage::plan(&cfg, 2 * page, 3, scratch);
    assert!(Storage::plan(&cfg, page - 1, 3, scratch).is_err());
    assert!(Storage::plan(&cfg, 2 * page, 3, scratch - 1).is_err());
    assert!(Storage::plan(&cfg, (usize::MAX / 2 / page) * page, 3, scratch).is_err());
    let storage = plan()?;
    let (kv, work) = (storage.kv.bytes(), storage.work.bytes());
    assert!(plan()?.bind(device, kv - 1, work).is_err());
    assert!(plan()?.bind(device, kv, work - 1).is_err());
    let b = storage.bind(device, kv, work)?;
    assert_eq!(b.records.buffer.bytes, cfg.records_bytes(2 * page));
    assert_eq!(b.q.buffer.bytes, 3 * cfg.q_lora_rank * 2);
    assert_eq!(
        b.scratch.buffer.bytes,
        scratch.max(3 * cfg.heads * cfg.qk_nope_dim * 2)
    );
    for rows in [1, 3] {
        let [qb, query] = b.query_views(rows)?;
        assert_eq!(qb.bytes, rows * cfg.heads * cfg.qk_nope_dim * 2);
        assert_eq!(query.bytes, rows * cfg.heads * cfg.kv_lora_rank * 2);
        assert!(b.q.buffer.ptr as usize + b.q.buffer.bytes <= qb.ptr as usize);
        assert!(qb.ptr as usize + qb.bytes <= query.ptr as usize);
    }
    assert!(b.query_views(4).is_err());
    assert!(b.query_views(usize::MAX).is_err());
    assert_eq!(b.slots.buffer.bytes, 3 * size_of::<i64>());
    let end = (2 * page) as i64;
    b.check_slots(&[end - 1])?;
    b.check_slots(&[end - 1, 0, page as i64])?;
    for slots in [&[][..], &[-1], &[end], &[0, 1, 0], &[0, 1, 2, 3]] {
        assert!(b.check_slots(slots).is_err());
    }
    Ok(())
}
