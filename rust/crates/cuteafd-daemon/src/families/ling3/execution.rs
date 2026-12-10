//! The device [`Execution`] of one Ling coordinator (TP1): the scheduler
//! adapter's hooks enqueue each layer's launches on the rank's lane stream.
//!
//! Prefill units each own a wave-slot workspace (`ling3.r0.unit.{w}`) and run
//! on the one lane stream in hook order, so unit `u + 1` attends layer `l`
//! after unit `u` wrote layer `l`'s KDA state and MLA records while a Spark
//! wave of unit `u` is still out; no hook waits on the host (a Spark landing
//! is a device wait). Decode, verify and scoring run every layer at the
//! resolved `DECODE_ROWS` capacity on the decode workspace. A speculative
//! verify writes KDA replay records and leaves the recurrent state; `accept`
//! commits each sequence's kept rows (`ling3*_kda_commit_m*`).
//!
//! Refused here with a typed error, for stage 3: two coordinator GPUs (the
//! TP2 peer exchange) and BMS MLA records (the BMS page writers). Decode
//! graphs are stage 3 too: this execution is eager and binds no `*_live` twin.
use super::{
    experts::{RoutedExperts, Wave},
    layers::{self, Ffn, KdaBatch, Kernels, Layer, MlaBatch, Norm, Steps},
    options::Resolved,
    programs,
    prefix::Placement,
    rope,
    scheduler::{Execution, Kept, Step, VerifyMode},
    state::{KdaBank, MlaBank},
    weights::RankWeights,
    workspace::{self, Workspace},
};
use crate::shared::{
    decode_graph::census::LaunchCoverage,
    memory::{device::{Allocation, Stream}, Tag},
    prefill_pipeline::{FfnRoute, Unit},
    target_head::{self, TargetHead},
    token_io::{DeviceLogits, TokenSelector},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_ffi::{
    programs::{Programs, VocabularyHead},
    projected_kda::{CommitBatch, ProjectedKdaCommit},
    NativeLibrary,
};
use cuteafd_loader::families::ling3::{
    cache::{KdaLayout, PAGE_ROWS},
    workspace::{Phase, RankStep},
    Ling3Attention, Ling3Config,
};
use std::rc::Rc;

const PAGE: usize = PAGE_ROWS as usize;

#[derive(Debug, thiserror::Error)]
pub(crate) enum ExecutionError {
    #[error("Ling on two coordinator GPUs needs the TP2 peer exchange (KDA head-split and dense/shared FFN \
        split reduces through peer_split), which stage 3 of the engine wires")]
    PeerExchange,
    #[error("Ling MLA_KV_CACHE {0} (BMS) needs the BMS page writers (latent staging, open-write, seal) wired \
        into the MLA step, which stage 3 of the engine adds")]
    BmsWriters(MlaKvLayout),
    #[error("Ling speculative verify needs KDA replay records, which only an admitted drafter allocates \
        (native MTP, L10a)")]
    NoReplay,
}

/// Refuse, before any owner is built, a launch this execution does not run yet.
pub(crate) fn check_launch(resolved: &Resolved) -> Result<(), ExecutionError> {
    if resolved.ranks() != 1 { return Err(ExecutionError::PeerExchange); }
    if resolved.record.is_bms() { return Err(ExecutionError::BmsWriters(resolved.record)); }
    Ok(())
}

/// Everything the serve startup mounts for one coordinator rank.
pub(crate) struct Mount<'a> {
    pub programs: &'a Programs<'a>,
    pub weights: RankWeights<'a>,
    pub kda: Rc<KdaBank<'a>>,
    pub mla: Rc<MlaBank<'a>>,
    /// The lane stream every hook enqueues on; one of the KDA bank's prefix readers.
    pub stream: Rc<Stream<'a>>,
    pub experts: RoutedExperts<'a>,
}

/// One prefill unit's rows, as `begin_prefill_unit` placed them.
#[derive(Debug, Clone, Copy)]
struct UnitRows {
    rows: usize,
    pages: usize,
}

/// One Spark wave in flight, sent for one unit slot.
pub(crate) struct Ticket {
    slot: usize,
    wave: Wave,
}

/// The host tables of one step: per row and per sequence.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Tables {
    pub kda_slots: Vec<i32>,
    pub kda_first: Vec<i32>,
    pub mla_slots: Vec<i64>,
    pub positions: Vec<i64>,
    /// `[batch, width]` page ids, zero-padded.
    pub page_table: Vec<i32>,
    pub width: usize,
    pub seqlens: Vec<i32>,
    pub cu_seqlens: Vec<i32>,
    /// Sequences whose state slot starts from zero (frontier 0).
    pub fresh: Vec<usize>,
}

impl Tables {
    /// Tables of `sequences` (`(slot, frontier, pages, rows)`), rows packed in order.
    pub(crate) fn build(sequences: &[(usize, usize, &[u32], usize)]) -> Result<Self> {
        let mut t = Self::default();
        let mut tables = Vec::new();
        let mut first = 0usize;
        t.cu_seqlens.push(0);
        for &(slot, start, pages, rows) in sequences {
            ensure!(rows > 0, "Ling step sequence without rows");
            let end = start.checked_add(rows).context("Ling frontier overflow")?;
            let used = end.div_ceil(PAGE);
            ensure!(used <= pages.len(), "Ling rows {start}..{end} past the sequence's {} pages", pages.len());
            for position in start..end {
                t.kda_slots.push(i32::try_from(slot)?);
                t.kda_first.push(i32::try_from(first)?);
                t.mla_slots.push(i64::from(pages[position / PAGE]) * PAGE as i64 + (position % PAGE) as i64);
            }
            t.positions.extend(rope::text_positions(start, rows)?);
            t.seqlens.push(i32::try_from(end)?);
            first += rows;
            t.cu_seqlens.push(i32::try_from(first)?);
            if start == 0 { t.fresh.push(slot); }
            tables.push(&pages[..used]);
            t.width = t.width.max(used);
        }
        for pages in tables {
            t.page_table.extend(pages.iter().map(|&page| page as i32));
            t.page_table.extend(std::iter::repeat_n(0, t.width - pages.len()));
        }
        Ok(t)
    }

    fn rows(&self) -> usize { self.kda_slots.len() }
    fn batch(&self) -> usize { self.seqlens.len() }
}

fn bytes<T: Copy>(values: &[T], encode: impl Fn(T) -> Vec<u8>) -> Vec<u8> {
    values.iter().flat_map(|&v| encode(v)).collect()
}

/// The read-only device side of the execution: weights, kernels, owners, workspaces, head.
struct Core<'a> {
    cfg: Ling3Config,
    resolved: Resolved,
    library: &'a NativeLibrary,
    stream: Rc<Stream<'a>>,
    weights: RankWeights<'a>,
    decode: Kernels<'a>,
    prefill: Kernels<'a>,
    kda: Rc<KdaBank<'a>>,
    mla: Rc<MlaBank<'a>>,
    decode_ws: Workspace<'a>,
    units: Vec<Workspace<'a>>,
    kda_scratch: Allocation<'a>,
    head: VocabularyHead<'a>,
    _head_workspace: Allocation<'a>,
    logits: Allocation<'a>,
}

pub(crate) struct LingExecution<'a> {
    core: Core<'a>,
    experts: RoutedExperts<'a>,
    commit: Option<ProjectedKdaCommit<'a>>,
    unit_rows: Vec<Option<UnitRows>>,
    /// Rows of the last speculative verify awaiting `accept`.
    verified: Option<usize>,
    retired: bool,
}

impl<'a> LingExecution<'a> {
    pub(crate) fn new(cfg: &Ling3Config, resolved: &Resolved, mount: Mount<'a>) -> Result<Self> {
        check_launch(resolved)?;
        let Mount { programs, weights, kda, mla, stream, experts } = mount;
        let device = stream.device;
        let library = device.library;
        ensure!(kda.readers().iter().any(|reader| Rc::ptr_eq(reader, &stream)),
            "Ling lane stream is not one of the KDA bank's prefix readers");
        let names = programs::programs(resolved, cfg)?;
        programs::require_exported(&names, programs)?;
        experts.validate(cfg.routed_layers())?;
        let decode_rows = resolved.decode_rows;
        let decode = Kernels::bind(programs, cfg, &names.decode, decode_rows, true)?;
        let prefill = Kernels::bind(programs, cfg, &names.prefill, cuteafd_ffi::ling3::MAX_PREFILL_ROWS, false)?;
        let drafter = kda.commit_operands().is_ok();
        let commit = drafter.then(|| ProjectedKdaCommit::bind(programs, names.kda_commit.name())).transpose()?;
        let step = RankStep { cfg, kda: KdaLayout::new(cfg, 1, resolved.kda_state)?, ranks: 1, mla: true,
            context: resolved.context as u64, drafter };
        let decode_ws = Workspace::allocate(device, 0, "decode", &step, Phase::Decode, decode_rows)?;
        let unit_rows = usize::try_from(resolved.prefill.unit_rows)?;
        let units = (0..usize::try_from(resolved.prefill.waves)?).map(|wave|
            Workspace::allocate(device, 0, &format!("unit.{wave}"), &step, Phase::Prefill, unit_rows))
            .collect::<Result<Vec<_>>>()?;
        for (name, needed) in decode.scratch_needs(cfg)? { decode_ws.require_scratch(&name, needed)?; }
        for (name, needed) in prefill.scratch_needs(cfg)? {
            for unit in &units { unit.require_scratch(&name, needed)?; }
        }
        let kda_scratch = workspace::kda_scratch(device, 0, &step, decode_rows, decode.kda.layout.scratch)?;
        let inv_freq = bytes(&resolved.rope.inv_freq(cfg)?, |v: f32| v.to_le_bytes().to_vec());
        device.run(|| {
            for ws in std::iter::once(&decode_ws).chain(&units) { library.copy_h2d(ws.plane("inv_freq")?, &inv_freq)?; }
            Ok(())
        })?;
        let head_workspace = Allocation::new(device, cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE,
            Tag::workspace("ling3.head.blas"))?;
        // SAFETY: the workspace outlives the head (both owned by `Core`, the head declared first).
        let head = device.run(|| unsafe { library.vocabulary_head_rows(head_workspace.buffer.ptr, cfg.hidden as u32,
            decode_rows as u32, cfg.vocab as u32, TargetHead::configured().native_mode()) })?;
        let logits = Allocation::new(device, decode_rows * cfg.vocab * 4, Tag::workspace("ling3.head.logits"))?;
        let waves = units.len();
        let core = Core { cfg: cfg.clone(), resolved: resolved.clone(), library, stream, weights, decode, prefill, kda,
            mla, decode_ws, units, kda_scratch, head, _head_workspace: head_workspace, logits };
        Ok(Self { core, experts, commit, unit_rows: vec![None; waves], verified: None, retired: false })
    }

    fn unit(&self, unit: &Unit) -> Result<UnitRows> {
        let rows = self.unit_rows.get(unit.slot).copied().flatten()
            .with_context(|| format!("Ling unit {} slot {} was not begun", unit.index, unit.slot))?;
        ensure!(rows.rows == unit.rows.len(), "Ling unit {} rows differ from its beginning", unit.index);
        Ok(rows)
    }

    /// The steps of `layer` over unit `unit`'s workspace.
    fn unit_ops(&mut self, unit: &Unit, layer: usize) -> Result<Ops<'_, 'a>> {
        let rows = self.unit(unit)?;
        let ws = self.core.units.get(unit.slot).context("Ling unit slot outside the admitted waves")?;
        Ok(Ops { layer: self.core.layer(ws, rows.rows, 1, rows.pages, false, layer)?, experts: &mut self.experts })
    }
}

impl<'a> Core<'a> {
    fn ffn_route(&self, experts: &RoutedExperts<'_>, layer: usize) -> Ffn {
        if layer < self.cfg.first_dense { Ffn::Dense }
        else if experts.onboarded(layer) { Ffn::Local } else { Ffn::Spark }
    }

    /// Upload `tables` into `ws` on the lane stream and zero fresh sequences' KDA slots.
    fn upload(&self, ws: &Workspace<'a>, tables: &Tables) -> Result<()> {
        let s = self.stream.raw;
        let lib = self.library;
        let put = |plane: &'static str, data: Vec<u8>| -> Result<()> {
            let dst = crate::shared::prefix::view(ws.plane(plane)?, 0, data.len())?;
            // SAFETY: the plane is this workspace's, ordered on the lane stream behind its readers.
            unsafe { lib.copy_h2d_ordered(dst, &data, s) }
        };
        let i32s = |v: &[i32]| bytes(v, |x: i32| x.to_le_bytes().to_vec());
        let i64s = |v: &[i64]| bytes(v, |x: i64| x.to_le_bytes().to_vec());
        self.stream.device.run(|| {
            put("kda.slots", i32s(&tables.kda_slots))?;
            put("kda.first", i32s(&tables.kda_first))?;
            put("mla.slots", i64s(&tables.mla_slots))?;
            put("positions", i64s(&tables.positions))?;
            put("page_table", i32s(&tables.page_table))?;
            put("seqlens", i32s(&tables.seqlens))?;
            put("cu_seqlens", i32s(&tables.cu_seqlens))?;
            for &slot in &tables.fresh {
                for layer in self.cfg.kda_layers() {
                    for view in self.kda.slot(layer, slot)? {
                        // SAFETY: a fresh request's own slot, ordered on the lane stream.
                        unsafe { lib.cuda_zero_bytes_async(view, view.bytes, s)? };
                    }
                }
            }
            Ok(())
        })
    }

    fn embed(&self, ws: &Workspace<'a>, tokens: &[u32]) -> Result<()> {
        let embedding = self.weights.embedding.as_ref().context("Ling rank 0 holds the embedding")?;
        let ids = ws.rows("tokens", 0, tokens.len(), 1, 4)?;
        let out = ws.rows("hidden", 0, tokens.len(), self.cfg.hidden, 2)?;
        self.stream.device.run(|| embedding.embed(tokens, ids, 1, out, self.stream.raw))
    }

    /// The layer step over `ws` at `rows` rows and `batch` sequences (`width` page columns).
    fn layer<'s>(&'s self, ws: &'s Workspace<'a>, rows: usize, batch: usize, width: usize, speculative: bool,
        layer: usize) -> Result<Layer<'s, 'a>> {
        let decode = ws.phase == Phase::Decode;
        let (kda, mla) = match self.cfg.attention.get(layer).context("Ling layer outside the model")? {
            Ling3Attention::Kda => {
                let state = self.kda.layer(layer)?;
                // Decode writes the bank's replay records when a drafter allocated them (the
                // step workspace then charges none); prefill units always use their own plane.
                let replay = match (decode, state.replay) {
                    (true, Some(replay)) => replay,
                    (true, None) if speculative => return Err(ExecutionError::NoReplay.into()),
                    _ => ws.plane("kda.replay")?,
                };
                let scratch = if decode { self.kda_scratch.buffer } else { ws.plane("scratch")? };
                (Some(KdaBatch { state: state.state, conv: state.conv, replay, scratch, sequences: batch,
                    state_slots: self.kda.layout().slots(), speculative }), None)
            }
            Ling3Attention::Mla => (None, Some(MlaBatch { cache: self.mla.layer(layer)?,
                cache_pages: self.mla.layout().pages(), batch, page_table_width: width,
                rope_mscale: self.resolved.rope.mscale()? })),
        };
        Ok(Layer { cfg: &self.cfg, k: if decode { &self.decode } else { &self.prefill }, w: &self.weights, ws,
            library: self.library, stream: self.stream.raw, rows, kda, mla })
    }

    /// The final norm of `ws` rows `0..rows.end` and the vocabulary head of `rows`.
    fn head(&self, ws: &Workspace<'a>, rows: std::ops::Range<usize>) -> Result<DeviceLogits> {
        ensure!(!rows.is_empty() && rows.len() <= self.resolved.decode_rows,
            "Ling head of {} rows exceeds DECODE_ROWS", rows.len());
        let norm = Layer { cfg: &self.cfg, k: if ws.phase == Phase::Decode { &self.decode } else { &self.prefill },
            w: &self.weights, ws, library: self.library, stream: self.stream.raw, rows: rows.end, kda: None, mla: None };
        let x = ws.rows("x", rows.start, rows.len(), self.cfg.hidden, 2)?;
        let weight = self.weights.head()?;
        self.stream.device.run(|| {
            norm.norm(Norm::Final)?;
            // SAFETY: normalized rows, the arena head and the logits owner outlive the lane stream.
            unsafe { target_head::launch(TargetHead::configured(), &self.head, x.ptr, weight.ptr,
                self.logits.buffer.ptr.cast(), rows.len(), self.stream.raw) }
        })?;
        Ok(DeviceLogits { ptr: self.logits.buffer.ptr, rows: rows.len(), vocab: self.cfg.vocab, stride: self.cfg.vocab,
            stream: self.stream.raw, greedy: None })
    }
}

/// [`Steps`] over one rank's device layer and its routed-expert owner.
struct Ops<'s, 'a> {
    layer: Layer<'s, 'a>,
    experts: &'s mut RoutedExperts<'a>,
}

impl Steps for Ops<'_, '_> {
    fn norm(&mut self, norm: Norm) -> Result<()> { self.layer.norm(norm) }
    fn kda(&mut self, layer: usize) -> Result<()> { self.layer.kda(layer) }
    fn mla(&mut self, layer: usize) -> Result<()> { self.layer.mla(layer) }
    fn residual(&mut self, after_ffn: bool) -> Result<()> { self.layer.residual(after_ffn) }
    fn dense(&mut self, layer: usize) -> Result<()> { self.layer.dense(layer) }
    fn shared(&mut self, layer: usize) -> Result<()> { self.layer.shared(layer) }
    fn router(&mut self, layer: usize) -> Result<()> { self.layer.router(layer) }
    fn local_experts(&mut self, layer: usize) -> Result<()> {
        let l = &self.layer;
        let input = l.input()?;
        // SAFETY: input, routes and the shared output were written on this stream; `x` is
        // free as the F32 narrowing target once the owner read its rows (stream order).
        unsafe { self.experts.local(l.library, &l.k.add, layer, l.rows, input, l.routes()?, l.shared_output()?,
            l.delta()?, input, l.cfg.hidden, l.stream) }
    }
}

impl Ops<'_, '_> {
    /// Router, Spark send and shared expert: the wave is out when this returns.
    fn send(&mut self, layer: usize, kind: cuteafd_transport::ExpertV2SourceKind) -> Result<Wave> {
        self.layer.router(layer)?;
        let l = &self.layer;
        // SAFETY: the normalized rows and routes were written on this stream, which the
        // staging copies follow; the workspace outlives the wave.
        let wave = unsafe { self.experts.send(layer, l.rows, kind, l.input()?, l.routes()?, l.stream)? };
        self.layer.shared(layer)?;
        Ok(wave)
    }

    /// Device wait for the wave, `delta = shared + routed`, then the FFN residual.
    fn land(&mut self, wave: Wave) -> Result<()> {
        let (shared, delta, stream) = (self.layer.shared_output()?, self.layer.delta()?, self.layer.stream);
        // SAFETY: the shared output and delta are this workspace's planes on the landing stream.
        unsafe { self.experts.land(wave, shared, delta, stream)? };
        self.layer.residual(true)
    }
}

impl<'a> Execution<'a> for LingExecution<'a> {
    type Ticket = Ticket;

    fn library(&self) -> &'a NativeLibrary { self.core.library }

    fn require_live(&self) -> Result<()> {
        ensure!(!self.retired, "Ling engine retired");
        if self.experts.spark.is_some() { crate::shared::spark_waves::healthy()?; }
        Ok(())
    }

    fn shutdown(&mut self) -> Result<()> {
        if self.retired { return Ok(()); }
        self.retired = true;
        self.core.stream.drain()?;
        if let Some(spark) = self.experts.spark.as_mut() {
            let link = spark.link();
            self.core.stream.device.run(|| {
                link.terminal_quiesce()?;
                link.terminal_drain_copies()?;
                link.terminal_release()
            })?;
        }
        Ok(())
    }

    fn selector_ready(&mut self, selector: &mut TokenSelector<'a>) -> Result<()> {
        // Placement receipt reconciliation joins the serve startup (stage 3).
        selector.reserve_sampler()
    }

    fn route(&self, layer: usize) -> FfnRoute {
        match self.core.ffn_route(&self.experts, layer) {
            Ffn::Dense | Ffn::Local => FfnRoute::Local,
            Ffn::Spark => FfnRoute::Spark,
        }
    }

    fn verify_bucket_rows(&self, rows: usize) -> usize { rows }
    fn verify_explore_bucket(&self, _: usize) -> Option<usize> { None }
    fn coverage(&self) -> Option<Rc<LaunchCoverage>> { None }

    fn begin_prefill_unit(&mut self, unit: &Unit, p: &Placement, tokens: &[u32]) -> Result<()> {
        let ws = self.core.units.get(unit.slot).context("Ling unit slot outside the admitted waves")?;
        ensure!(tokens.len() == unit.rows.len() && !tokens.is_empty() && tokens.len() <= ws.rows,
            "Ling unit of {} rows exceeds its {}-row workspace", tokens.len(), ws.rows);
        let start = p.len.checked_add(unit.rows.start).context("Ling unit frontier overflow")?;
        let tables = Tables::build(&[(p.slot, start, &p.pages, tokens.len())])?;
        self.core.upload(ws, &tables)?;
        self.core.embed(ws, tokens)?;
        self.unit_rows[unit.slot] = Some(UnitRows { rows: tokens.len(), pages: tables.width });
        Ok(())
    }

    fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        let device = self.core.stream.device;
        let mut ops = self.unit_ops(unit, layer)?;
        let cfg = ops.layer.cfg;
        device.run(|| layers::attention_block(&mut ops, cfg, layer))
    }

    fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        let route = self.core.ffn_route(&self.experts, layer);
        let device = self.core.stream.device;
        let mut ops = self.unit_ops(unit, layer)?;
        device.run(|| layers::ffn_block(&mut ops, layer, route))
    }

    fn send_experts(&mut self, layer: usize, unit: &Unit) -> Result<Ticket> {
        let device = self.core.stream.device;
        let slot = unit.slot;
        let mut ops = self.unit_ops(unit, layer)?;
        let wave = device.run(|| ops.send(layer, cuteafd_transport::ExpertV2SourceKind::Prefill))?;
        Ok(Ticket { slot, wave })
    }

    fn land_experts(&mut self, layer: usize, unit: &Unit, ticket: Ticket) -> Result<()> {
        ensure!(ticket.slot == unit.slot && ticket.wave.layer == layer, "Ling wave lands on another unit or layer");
        let device = self.core.stream.device;
        let mut ops = self.unit_ops(unit, layer)?;
        device.run(|| ops.land(ticket.wave))
    }

    fn end_unit(&mut self, unit: &Unit) -> Result<()> { self.unit(unit).map(|_| ()) }

    fn head(&mut self, unit: &Unit, rows: std::ops::Range<usize>) -> Result<DeviceLogits> {
        let state = self.unit(unit)?;
        ensure!(rows.end <= state.rows, "Ling head rows outside the unit");
        self.core.head(&self.core.units[unit.slot], rows)
    }

    fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
        self.unit(unit)?;
        self.unit_rows[unit.slot] = None;
        Ok(())
    }

    fn verify(&mut self, sequences: &[(&mut Placement, &[u32])], step: Step) -> Result<DeviceLogits> {
        ensure!(step.capacity == self.core.resolved.decode_rows && step.rows <= step.capacity,
            "Ling verify capacity differs from DECODE_ROWS");
        let speculative = step.mode == VerifyMode::Verify;
        ensure!(!speculative || self.commit.is_some(), ExecutionError::NoReplay);
        let rows: Vec<(usize, usize, &[u32], usize)> = sequences.iter()
            .map(|(p, tokens)| (p.slot, p.len, p.pages.as_slice(), tokens.len())).collect();
        let tables = Tables::build(&rows)?;
        ensure!(tables.rows() == step.rows, "Ling verify rows differ from the step");
        let tokens: Vec<u32> = sequences.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect();
        let core = &self.core;
        core.upload(&core.decode_ws, &tables)?;
        core.embed(&core.decode_ws, &tokens)?;
        let kind = step.mode.source_kind();
        for layer in 0..core.cfg.layers {
            let route = core.ffn_route(&self.experts, layer);
            let mut ops = Ops { layer: core.layer(&core.decode_ws, step.rows, tables.batch(), tables.width,
                speculative, layer)?, experts: &mut self.experts };
            core.stream.device.run(|| {
                layers::attention_block(&mut ops, &core.cfg, layer)?;
                if route != Ffn::Spark { return layers::ffn_block(&mut ops, layer, route); }
                let wave = ops.send(layer, kind)?;
                ops.land(wave)
            })?;
        }
        self.verified = speculative.then_some(step.rows);
        core.head(&core.decode_ws, 0..step.rows)
    }

    fn accept(&mut self, kept: &[Kept]) -> Result<()> {
        let rows = self.verified.take().context("Ling accept without a speculative verify")?;
        let commit = self.commit.as_ref().ok_or(ExecutionError::NoReplay)?;
        let kept: Vec<&Kept> = kept.iter().filter(|k| k.kept.is_some()).collect();
        ensure!(kept.iter().all(|k| k.first_row + k.rows <= rows), "Ling accept outside its verify rows");
        if kept.is_empty() { return Ok(()); }
        let data = bytes(&commit_tables(&kept)?, |x: i32| x.to_le_bytes().to_vec());
        let core = &self.core;
        let dst = crate::shared::prefix::view(core.decode_ws.plane("kda.tables")?, 0, data.len())?;
        let [state, conv, replay] = core.kda.commit_operands()?;
        let batch = CommitBatch { sequences: kept.len(), layers: core.cfg.kda_layers().len(),
            slots: core.kda.layout().slots(), state, conv_state: conv, replay, tables: dst };
        let (lib, s) = (core.library, core.stream.raw);
        core.stream.device.run(|| {
            // SAFETY: the tables follow the verify on this stream; the pools are the bank's.
            unsafe {
                lib.copy_h2d_ordered(dst, &data, s)?;
                commit.launch(batch, s)?;
            }
            Ok(())
        })
    }

    fn cancel(&mut self, _: &Placement) -> Result<()> {
        // Replay is per-step scratch: an unaccepted verify left the recurrent state unchanged.
        self.verified = None;
        Ok(())
    }

    fn complete(&mut self) -> Result<()> {
        ensure!(self.unit_rows.iter().all(Option::is_none), "Ling step completes with a unit still open");
        Ok(())
    }
}

/// The commit's `[3, sequences]` I32 tables: slots, first rows, accepted rows.
fn commit_tables(kept: &[&Kept]) -> Result<Vec<i32>> {
    let mut tables = Vec::with_capacity(3 * kept.len());
    for column in [|k: &Kept| k.slot, |k: &Kept| k.first_row, |k: &Kept| k.kept.unwrap_or(0)] {
        for k in kept { tables.push(i32::try_from(column(k))?); }
    }
    Ok(tables)
}

impl Drop for Core<'_> {
    fn drop(&mut self) {
        self.stream.drain_or_abort("Ling execution owners");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Per-row KDA slots and first rows, physical MLA record slots, M-RoPE positions,
    /// zero-padded page tables and cumulative query lengths of a two-sequence step.
    #[test]
    fn step_tables_address_rows_records_and_pages() -> Result<()> {
        let (a, b) = ([7u32, 9, 11], [3u32]);
        let t = Tables::build(&[(2, 126, &a, 3), (5, 0, &b, 1)])?;
        assert_eq!(t.kda_slots, [2, 2, 2, 5]);
        assert_eq!(t.kda_first, [0, 0, 0, 3]);
        // Rows 126, 127 on page 9 (logical 1), 128 on page 11 (logical 2); row 0 on page 3.
        assert_eq!(t.mla_slots, [9 * 64 + 62, 9 * 64 + 63, 11 * 64, 3 * 64]);
        assert_eq!(t.positions, [126, 126, 126, 127, 127, 127, 128, 128, 128, 0, 0, 0]);
        assert_eq!((t.width, t.page_table.as_slice()), (3, &[7, 9, 11, 3, 0, 0][..]));
        assert_eq!((t.seqlens.as_slice(), t.cu_seqlens.as_slice()), (&[129, 1][..], &[0, 3, 4][..]));
        assert_eq!(t.fresh, [5]);
        assert!(Tables::build(&[(0, 120, &a[..1], 10)]).is_err(), "rows past the admitted pages");
        assert!(Tables::build(&[(0, 0, &a, 0)]).is_err());
        Ok(())
    }

    #[test]
    fn commit_tables_are_slot_first_row_and_kept_columns() -> Result<()> {
        let kept = [Kept { slot: 2, first_row: 0, rows: 4, kept: Some(3) }, Kept { slot: 7, first_row: 4, rows: 2,
            kept: Some(1) }];
        assert_eq!(commit_tables(&kept.iter().collect::<Vec<_>>())?, [2, 7, 0, 4, 3, 1]);
        Ok(())
    }

    #[test]
    fn refusals_name_what_stage_three_adds() {
        let tp2 = ExecutionError::PeerExchange.to_string();
        assert!(tp2.contains("peer_split") && tp2.contains("stage 3"));
        let bms = ExecutionError::BmsWriters(MlaKvLayout::I4m).to_string();
        assert!(bms.contains("BMS page writers") && bms.contains("stage 3"));
        assert!(ExecutionError::NoReplay.to_string().contains("L10a"));
    }
}
