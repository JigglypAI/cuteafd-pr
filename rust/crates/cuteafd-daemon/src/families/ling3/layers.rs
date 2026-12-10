//! One Ling decoder layer on one coordinator rank, in the frozen reference
//! order (`python/reference/families/ling3/model.py::block_forward`; ARCH
//! sections 2-5): input RMSNorm -> KDA or gated MLA -> residual add -> post
//! RMSNorm -> dense FFN or MoE (routed + shared) -> residual add; the final
//! norm feeds the head. The residual stays BF16 like the reference; adds never
//! alias (`hidden + delta -> update`, then `update + delta -> hidden`).
//!
//! [`attention_block`] and [`ffn_block`] fix the order over [`Steps`]; the
//! device implementation is [`Layer`] over [`Kernels`] bound by name through
//! [`super::programs`]. Kernel choice depends only on the phase capacity
//! (`DECODE_ROWS` or the 4096-row prefill programs), never on live rows.
use super::{programs::Phase as Names, weights::{Fp8, FfnWeights, KdaWeights, MlaWeights, RankWeights,
    RouterWeights}, workspace::Workspace};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    draft_projection::ProjectionOutput,
    ling3::{DenseMlaBatch, GateUvFp8Batch, LingDenseMla, LingMlaGateUvFp8, LingMlaQAbsorbFp8, LingMlaRankNormPack,
        LingQkvAFp8, QAbsorbFp8Batch, QkvAFp8Batch, RankNormPackBatch},
    native_attention::Fp8Projections,
    programs::{Program, Programs, Scalar},
    projected_kda::{self, ProjectedKda},
    CuteafdDeviceBuffer as Buffer, NativeLibrary,
};
use cuteafd_loader::families::ling3::{Ling3Attention, Ling3Config};
use std::{collections::BTreeMap, ffi::c_void};

/// MLA heads (whole-owned layers) and the fused `qkv_a` row stride.
const MLA_HEADS: usize = 64;
const QKV_A_STRIDE: usize = cuteafd_ffi::ling3::QKV_A_STRIDE;
const NORM: &[&str] = &["x", "weight", "bias", "cos", "sin", "positions", "out"];
const PROJECTION: &[&str] = &["x", "w", "out"];

/// Which RMSNorm of a layer (or the final norm).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Norm {
    Input(usize),
    Post(usize),
    Final,
}

/// Where one layer's FFN runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ffn {
    /// Dense SwiGLU (`0..first_dense`).
    Dense,
    /// Routed experts on this coordinator (RTX-onboarded) plus the shared expert.
    Local,
    /// Routed experts on the Spark ranks plus the shared expert.
    Spark,
}

/// The primitive steps of one layer; `delta` is the sub-step output plane.
pub(crate) trait Steps {
    fn norm(&mut self, norm: Norm) -> Result<()>;
    fn kda(&mut self, layer: usize) -> Result<()>;
    fn mla(&mut self, layer: usize) -> Result<()>;
    /// `update = hidden + delta` after attention; `hidden = update + delta` after the FFN.
    fn residual(&mut self, after_ffn: bool) -> Result<()>;
    /// Dense FFN, or the shared expert into the stage's shared plane.
    fn dense(&mut self, layer: usize) -> Result<()>;
    fn shared(&mut self, layer: usize) -> Result<()>;
    fn router(&mut self, layer: usize) -> Result<()>;
    /// RTX-onboarded experts: `delta = routed + shared`.
    fn local_experts(&mut self, layer: usize) -> Result<()>;
}

/// Input norm, token mixer, residual, post norm: the `attention` hook.
pub(crate) fn attention_block(s: &mut impl Steps, cfg: &Ling3Config, layer: usize) -> Result<()> {
    s.norm(Norm::Input(layer))?;
    match cfg.attention.get(layer).with_context(|| format!("Ling layer {layer} outside the model"))? {
        Ling3Attention::Kda => s.kda(layer)?,
        Ling3Attention::Mla => s.mla(layer)?,
    }
    s.residual(false)?;
    s.norm(Norm::Post(layer))
}

/// A coordinator-local FFN (dense or RTX-onboarded) and its residual: the `local_ffn` hook.
/// Spark layers split it: [`Steps::router`] and [`Steps::shared`] around the send, the
/// reduce (`delta = shared + routed`) and [`Steps::residual`] at the landing.
pub(crate) fn ffn_block(s: &mut impl Steps, layer: usize, ffn: Ffn) -> Result<()> {
    match ffn {
        Ffn::Dense => s.dense(layer)?,
        Ffn::Local => {
            s.router(layer)?;
            s.shared(layer)?;
            s.local_experts(layer)?;
        }
        Ffn::Spark => anyhow::bail!("Ling Spark layer {layer} runs through send/land, not the local FFN"),
    }
    s.residual(true)
}

/// Row byte widths of the KDA stage: q, k, v, f, g, the core output (`[rows, d]`) and beta.
pub(crate) fn kda_stage(cfg: &Ling3Config, ranks: usize) -> Vec<usize> {
    let d = cfg.kda_width() / ranks;
    let mut widths = vec![d * 2; 6];
    widths.push(cfg.heads / ranks * 2);
    widths
}

/// Row byte widths of the MLA stage: qkv_a, q_resid, q, query, attn, lse, gate logits, uv.
pub(crate) fn mla_stage(cfg: &Ling3Config) -> Vec<usize> {
    let h = MLA_HEADS;
    vec![QKV_A_STRIDE * 2, cfg.q_lora_rank * 2, h * cfg.q_head_dim() * 2, h * cuteafd_ffi::ling3::LATENT_DIM * 2,
        h * cfg.kv_lora_rank * 2, h * 4, h * 2, h * cfg.v_head_dim * 2]
}

/// The widest dense/shared FFN width on a rank (the loader's `RankStep::ffn_width`).
pub(crate) fn ffn_width(cfg: &Ling3Config, ranks: usize) -> usize {
    let dense = if cfg.first_dense > 0 { cfg.dense_intermediate } else { 0 };
    cfg.shared_intermediate.max(dense) / ranks
}

/// Row byte widths of the FFN stage: gate, up, act, shared output, router logits, ids, weights.
pub(crate) fn ffn_stage(cfg: &Ling3Config, ranks: usize) -> Vec<usize> {
    let w = ffn_width(cfg, ranks);
    vec![w * 2, w * 2, w * 2, cfg.hidden * 2, cfg.experts * 4, cfg.topk * 4, cfg.topk * 4]
}

/// Indices into [`ffn_stage`].
pub(crate) const SHARED: usize = 3;
pub(crate) const IDS: usize = 5;
pub(crate) const WEIGHTS: usize = 6;

/// Every program one phase of one rank launches, bound once by name.
pub(crate) struct Kernels<'a> {
    pub capacity: usize,
    pub decode: bool,
    norm: Program<'a>,
    projections: Fp8Projections<'a>,
    pub kda: ProjectedKda<'a>,
    beta: Program<'a>,
    qkv_a: LingQkvAFp8<'a>,
    pack: LingMlaRankNormPack<'a>,
    absorb: LingMlaQAbsorbFp8<'a>,
    pub attention: LingDenseMla<'a>,
    gate: Program<'a>,
    gate_uv: LingMlaGateUvFp8<'a>,
    router: Program<'a>,
    /// The distinct dense FFN / shared expert SwiGLU programs and, per decoder layer, its index.
    activations: Vec<Program<'a>>,
    activation_of: Vec<usize>,
    pub add: cuteafd_ffi::Bf16Add<'a>,
}

impl<'a> Kernels<'a> {
    /// Bind `names` (one phase of [`super::programs::programs`]) for a single coordinator rank.
    pub(crate) fn bind(programs: &'a Programs<'a>, cfg: &Ling3Config, names: &Names, capacity: usize, decode: bool)
        -> Result<Self> {
        let (h, d) = (cfg.hidden, cfg.kda_width());
        let mut shapes = vec![(h, d), (d, h), (cfg.q_lora_rank, MLA_HEADS * cfg.q_head_dim()),
            (MLA_HEADS * cfg.v_head_dim, h), (h, cfg.shared_intermediate), (cfg.shared_intermediate, h)];
        if cfg.first_dense > 0 {
            shapes.extend([(h, cfg.dense_intermediate), (cfg.dense_intermediate, h)]);
        }
        let projections = if decode {
            Fp8Projections::load_decode_base_only(programs, &shapes, capacity, ProjectionOutput::Bf16)?
        } else {
            Fp8Projections::load_base_only(programs, &shapes, capacity, ProjectionOutput::Bf16)?
        };
        let qkv_a = if decode { LingQkvAFp8::load_decode(programs, capacity)? } else { LingQkvAFp8::load_prefill(programs)? };
        ensure!(qkv_a_name(capacity) == names.mla_qkv_a.name(), "Ling qkv_a binding differs from its program name");
        let mut bound: BTreeMap<String, usize> = BTreeMap::new();
        let mut distinct = Vec::new();
        let mut activations = Vec::new();
        for program in &names.ffn_activation {
            let index = *bound.entry(program.name().to_owned()).or_insert_with(|| {
                distinct.push(program.name().to_owned());
                distinct.len() - 1
            });
            activations.push(index);
        }
        let distinct = distinct.iter().map(|name| {
            let pointers: &[&str] = if name.contains("_post_silu_split_") { &["gate", "up", "out"] }
                else { &["gate", "up", "hidden"] };
            programs.program(name, pointers)
        }).collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            capacity,
            decode,
            norm: programs.program(names.norm.name(), NORM)?,
            projections,
            kda: ProjectedKda::bind(programs, names.kda_core.name())?,
            beta: programs.program(names.kda_beta.name(), PROJECTION)?,
            qkv_a,
            pack: LingMlaRankNormPack::bind(programs, names.mla_rank_norm_pack.name())?,
            absorb: LingMlaQAbsorbFp8::bind(programs, names.mla_q_absorb.name())?,
            attention: LingDenseMla::bind(programs, names.mla_attention.name())?,
            gate: programs.program(names.mla_gate.name(), PROJECTION)?,
            gate_uv: LingMlaGateUvFp8::bind(programs, names.mla_gate_uv.name())?,
            router: programs.program(names.router.name(), PROJECTION)?,
            activations: distinct,
            activation_of: activations,
            add: programs.library().bf16_add()?,
        })
    }

    /// The widest manifest scratch the phase workspace's shared plane serves.
    pub(crate) fn scratch_needs(&self, cfg: &Ling3Config) -> Result<Vec<(String, usize)>> {
        let mut needs = Vec::new();
        let (h, d) = (cfg.hidden, cfg.kda_width());
        for (k, n) in [(h, d), (d, h), (cfg.q_lora_rank, MLA_HEADS * cfg.q_head_dim()), (h, cfg.shared_intermediate),
            (cfg.shared_intermediate, h)] {
            needs.push((format!("native FP8 n{n} k{k}"), self.projections.scratch_bytes(k, n)?));
        }
        if cfg.first_dense > 0 {
            for (k, n) in [(h, cfg.dense_intermediate), (cfg.dense_intermediate, h)] {
                needs.push((format!("native FP8 n{n} k{k}"), self.projections.scratch_bytes(k, n)?));
            }
        }
        needs.push(("qkv_a".into(), self.qkv_a.scratch_bytes()?));
        needs.push(("dense MLA".into(), self.attention.layout.scratch));
        if !self.decode {
            needs.push(("chunked KDA core".into(), self.kda.layout.scratch));
        }
        Ok(needs)
    }
}

fn qkv_a_name(capacity: usize) -> String { LingQkvAFp8::program_name(capacity, false) }

/// KDA recurrent operands of one layer and the step's sequence tables.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KdaBatch {
    pub state: Buffer,
    pub conv: Buffer,
    pub replay: Buffer,
    /// Decode core scratch (`kda.scratch`); prefill uses the unit's scratch plane.
    pub scratch: Buffer,
    pub sequences: usize,
    pub state_slots: usize,
    pub speculative: bool,
}

/// MLA page backing and the step's attention tables.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MlaBatch {
    pub cache: Buffer,
    pub cache_pages: usize,
    pub batch: usize,
    pub page_table_width: usize,
    /// Single validated `rope_mscale` scalar shared by both `pack` (K) and `absorb` (Q).
    pub rope_mscale: f32,
}

/// One layer step on one rank: kernels, weights, the workspace and its stream.
pub(crate) struct Layer<'s, 'a> {
    pub cfg: &'s Ling3Config,
    pub k: &'s Kernels<'a>,
    pub w: &'s RankWeights<'a>,
    pub ws: &'s Workspace<'a>,
    pub library: &'a NativeLibrary,
    pub stream: *mut c_void,
    /// Rows of the step (or unit).
    pub rows: usize,
    pub kda: Option<KdaBatch>,
    pub mla: Option<MlaBatch>,
}

impl<'a> Layer<'_, 'a> {
    fn plane(&self, name: &'static str, width: usize, element: usize) -> Result<Buffer> {
        self.ws.rows(name, 0, self.rows, width, element)
    }

    fn hidden(&self, name: &'static str) -> Result<Buffer> { self.plane(name, self.cfg.hidden, 2) }

    fn scratch(&self) -> Result<Buffer> { self.ws.plane("scratch") }

    fn rows_of(&self, buffer: Buffer, width: usize, element: usize) -> Result<Buffer> {
        crate::shared::prefix::view(buffer, 0, self.rows * width * element)
    }

    /// `out [rows, n] = x [rows, k] @ w^T` through the native FP8 projection.
    fn project(&self, x: Buffer, w: Fp8, out: Buffer, k: usize, n: usize) -> Result<()> {
        let (x, out) = (self.rows_of(x, k, 2)?, self.rows_of(out, n, 2)?);
        // SAFETY: the arena weights and the step workspace outlive the stream's queued work;
        // input and output are disjoint planes of this rank's device.
        unsafe { self.k.projections.launch(x.ptr, w.values.ptr, w.scales.ptr, out, self.scratch()?, self.rows, k, n,
            self.stream)? };
        Ok(())
    }

    /// A BF16 projection program (`[x, w, out]`).
    fn bf16_projection(&self, program: &Program<'a>, x: Buffer, w: Buffer, out: Buffer) -> Result<()> {
        // SAFETY: as `project`; the program's manifest fixes the operand shapes.
        unsafe { program.launch(&[x.ptr, w.ptr, out.ptr], &[Scalar::I32(i32::try_from(self.rows)?)], self.stream)? };
        Ok(())
    }

    fn add(&self, a: Buffer, b: Buffer, out: Buffer) -> Result<()> {
        // SAFETY: three disjoint `[rows, hidden]` planes ordered on this stream.
        unsafe { self.k.add.launch(a, b, out, self.rows * self.cfg.hidden, self.stream) }
    }

    fn ffn(&self, layer: usize, w: FfnWeights, width: usize, out: Buffer) -> Result<()> {
        let s = self.ws.stage(self.rows, &ffn_stage(self.cfg, 1))?;
        let h = self.cfg.hidden;
        let x = self.hidden("x")?;
        self.project(x, w.gate, s[0], h, width)?;
        self.project(x, w.up, s[1], h, width)?;
        let activation = self.k.activation_of.get(layer).and_then(|&index| self.k.activations.get(index))
            .context("Ling FFN activation program")?;
        let [gate, up, act] = [s[0], s[1], s[2]].map(|b| self.rows_of(b, width, 2));
        // SAFETY: gate/up/act are disjoint stage sub-planes of `rows x width` BF16.
        unsafe { activation.launch(&[gate?.ptr, up?.ptr, act?.ptr], &[Scalar::I32(i32::try_from(self.rows)?)],
            self.stream)? };
        self.project(s[2], w.down, out, width, h)
    }

    /// The routed selection of this step's rows: `ids [rows, topk]` U32 and F32 weights.
    pub(crate) fn routes(&self) -> Result<(Buffer, Buffer)> {
        let s = self.ws.stage(self.rows, &ffn_stage(self.cfg, 1))?;
        Ok((self.rows_of(s[IDS], self.cfg.topk, 4)?, self.rows_of(s[WEIGHTS], self.cfg.topk, 4)?))
    }

    /// The shared expert's output rows (BF16 `[rows, hidden]`).
    pub(crate) fn shared_output(&self) -> Result<Buffer> {
        let s = self.ws.stage(self.rows, &ffn_stage(self.cfg, 1))?;
        self.rows_of(s[SHARED], self.cfg.hidden, 2)
    }

    pub(crate) fn input(&self) -> Result<Buffer> { self.hidden("x") }
    pub(crate) fn delta(&self) -> Result<Buffer> { self.hidden("delta") }
}

/// The device steps of [`Steps`] (the routed experts' owner adds `local_experts`).
impl Layer<'_, '_> {
    pub(crate) fn norm(&self, norm: Norm) -> Result<()> {
        let (input, weight) = match norm {
            Norm::Input(layer) => (self.hidden("hidden")?, self.w.input_norm(layer)?),
            Norm::Post(layer) => (self.hidden("update")?, self.w.post_norm(layer)?),
            Norm::Final => (self.hidden("hidden")?, self.w.final_norm()?),
        };
        let out = self.hidden("x")?;
        // SAFETY: disjoint `[rows, hidden]` planes; the ignored operands take the weight pointer.
        unsafe { self.k.norm.launch(&[input.ptr, weight.ptr, weight.ptr, weight.ptr, weight.ptr, weight.ptr, out.ptr],
            &[Scalar::I32(i32::try_from(self.rows)?)], self.stream)? };
        Ok(())
    }

    pub(crate) fn kda(&self, layer: usize) -> Result<()> {
        let KdaWeights { members, o, beta, conv, a_log, dt_bias, norm } = self.w.kda(self.cfg, layer)?;
        let batch = self.kda.context("Ling KDA step lacks its state tables")?;
        let (h, d) = (self.cfg.hidden, self.cfg.kda_width());
        let s = self.ws.stage(self.rows, &kda_stage(self.cfg, 1))?;
        let x = self.hidden("x")?;
        for (member, out) in members.into_iter().zip(&s[..5]) {
            self.project(x, member, *out, h, d)?;
        }
        self.bf16_projection(&self.k.beta, x, beta, s[6])?;
        let view = |b: Buffer, width: usize| self.rows_of(b, width, 2);
        let core = projected_kda::Batch { rows: self.rows, sequences: batch.sequences, state_slots: batch.state_slots,
            speculative: batch.speculative, q: view(s[0], d)?, k: view(s[1], d)?, v: view(s[2], d)?,
            decay: view(s[3], d)?, gate: view(s[4], d)?, beta: view(s[6], self.cfg.heads)?, conv_state: batch.conv,
            state: batch.state, slots: self.plane("kda.slots", 1, 4)?, first: self.plane("kda.first", 1, 4)?,
            output: view(s[5], d)?, replay: batch.replay, scratch: batch.scratch };
        let weights = projected_kda::Weights { convolution: conv, a_log, dt_bias, norm };
        // SAFETY: the step's slot/first tables address admitted, disjoint state slots of this
        // rank's bank; every operand outlives the stream's queued work.
        unsafe { self.k.kda.launch(weights, core, self.stream)? };
        self.project(s[5], o, self.hidden("delta")?, d, h)
    }

    pub(crate) fn mla(&self, layer: usize) -> Result<()> {
        let MlaWeights { qkv_a, q_norm, kv_norm, q_b, uk, uv, gate, dense } = self.w.mla(self.cfg, layer)?;
        let batch = self.mla.context("Ling MLA step lacks its page tables")?;
        let cfg = self.cfg;
        let rows = self.rows;
        let s = self.ws.stage(rows, &mla_stage(cfg))?;
        let widths = mla_stage(cfg);
        let v = |i: usize| crate::shared::prefix::view(s[i], 0, rows * widths[i]);
        let x = self.hidden("x")?;
        let scratch = self.scratch()?;
        let (positions, inv_freq) = (self.plane("positions", 3, 8)?, self.ws.plane("inv_freq")?);
        // SAFETY (every launch below): weights, page backing and workspace planes are live
        // owners of this rank's device and outlive the stream; outputs are disjoint planes.
        unsafe {
            self.k.qkv_a.launch(QkvAFp8Batch { rows, x, w_qkv_a: qkv_a.values, s_qkv_a: qkv_a.scales, qkv_a: v(0)?,
                scratch: crate::shared::prefix::view(scratch, 0, self.k.qkv_a.scratch_bytes()?)? }, self.stream)?;
            self.k.pack.launch(RankNormPackBatch { rows, cache_pages: batch.cache_pages, qkv_a: v(0)?, q_norm, kv_norm,
                slots: self.plane("mla.slots", 1, 8)?, positions, inv_freq, q_resid: v(1)?, kv_cache: batch.cache,
                rope_mscale: batch.rope_mscale },
                self.stream)?;
        }
        self.project(s[1], q_b, s[2], cfg.q_lora_rank, MLA_HEADS * cfg.q_head_dim())?;
        let attention = self.k.attention.layout;
        unsafe {
            self.k.absorb.launch(QAbsorbFp8Batch { rows, q_raw: v(2)?, w_uk: uk.values, s_uk: uk.scales, positions,
                inv_freq, query: v(3)?, rope_mscale: batch.rope_mscale }, self.stream)?;
            self.k.attention.launch(DenseMlaBatch { rows, batch: batch.batch, cache_pages: batch.cache_pages,
                page_table_width: batch.page_table_width,
                // Every split of the program: the reduction depends on the program, never the batch.
                active_splits: attention.num_splits, query: v(3)?, kv_cache: batch.cache,
                page_table: crate::shared::prefix::view(self.ws.plane("page_table")?, 0,
                    batch.batch * batch.page_table_width * 4)?,
                cache_seqlens: crate::shared::prefix::view(self.ws.plane("seqlens")?, 0, batch.batch * 4)?,
                cu_seqlens_q: crate::shared::prefix::view(self.ws.plane("cu_seqlens")?, 0, (batch.batch + 1) * 4)?,
                attn: v(4)?, lse: v(5)?, scratch }, self.stream)?;
        }
        self.bf16_projection(&self.k.gate, x, gate, s[6])?;
        unsafe {
            self.k.gate_uv.launch(GateUvFp8Batch { rows, attn: v(4)?, w_uv: uv.values, s_uv: uv.scales,
                g_logits: v(6)?, out: v(7)? }, self.stream)?;
        }
        self.project(s[7], dense, self.hidden("delta")?, MLA_HEADS * cfg.v_head_dim, cfg.hidden)
    }

    pub(crate) fn residual(&self, after_ffn: bool) -> Result<()> {
        let (from, to) = if after_ffn { ("update", "hidden") } else { ("hidden", "update") };
        self.add(self.hidden(from)?, self.hidden("delta")?, self.hidden(to)?)
    }

    pub(crate) fn dense(&self, layer: usize) -> Result<()> {
        ensure!(layer < self.cfg.first_dense, "Ling layer {layer} is MoE");
        self.ffn(layer, self.w.ffn(self.cfg, layer)?, self.cfg.dense_intermediate, self.hidden("delta")?)
    }

    pub(crate) fn shared(&self, layer: usize) -> Result<()> {
        ensure!(self.cfg.is_moe(layer), "Ling layer {layer} has no shared expert");
        let out = self.shared_output()?;
        self.ffn(layer, self.w.ffn(self.cfg, layer)?, self.cfg.shared_intermediate, out)
    }

    pub(crate) fn router(&self, layer: usize) -> Result<()> {
        let RouterWeights { weight, bias } = self.w.router(layer)?;
        let cfg = self.cfg;
        let s = self.ws.stage(self.rows, &ffn_stage(cfg, 1))?;
        let logits = self.rows_of(s[4], cfg.experts, 4)?;
        self.bf16_projection(&self.k.router, self.hidden("x")?, weight, logits)?;
        let (ids, weights) = self.routes()?;
        // SAFETY: F32 logits (rewritten in place), the F32 bias and the U32/F32 route planes are
        // disjoint, 4-byte aligned owners of this device, live until the stream drains.
        unsafe { self.library.router_select_grouped(logits.ptr, bias.ptr, ids.ptr, weights.ptr, self.rows, cfg.experts,
            cfg.topk, cfg.n_group, cfg.topk_group, cfg.routed_scaling as f32, true, self.stream)? };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Call { Norm(Norm), Kda(usize), Mla(usize), Residual(bool), Dense(usize), Shared(usize), Router(usize),
        Local(usize) }

    #[derive(Default)]
    struct Recorder(Vec<Call>);

    impl Steps for Recorder {
        fn norm(&mut self, norm: Norm) -> Result<()> { self.0.push(Call::Norm(norm)); Ok(()) }
        fn kda(&mut self, layer: usize) -> Result<()> { self.0.push(Call::Kda(layer)); Ok(()) }
        fn mla(&mut self, layer: usize) -> Result<()> { self.0.push(Call::Mla(layer)); Ok(()) }
        fn residual(&mut self, after_ffn: bool) -> Result<()> { self.0.push(Call::Residual(after_ffn)); Ok(()) }
        fn dense(&mut self, layer: usize) -> Result<()> { self.0.push(Call::Dense(layer)); Ok(()) }
        fn shared(&mut self, layer: usize) -> Result<()> { self.0.push(Call::Shared(layer)); Ok(()) }
        fn router(&mut self, layer: usize) -> Result<()> { self.0.push(Call::Router(layer)); Ok(()) }
        fn local_experts(&mut self, layer: usize) -> Result<()> { self.0.push(Call::Local(layer)); Ok(()) }
    }

    /// The reference block order: input norm, mixer by layer kind, residual, post norm,
    /// then the FFN by route and the second residual.
    #[test]
    fn blocks_follow_the_reference_pre_norm_order() -> Result<()> {
        let cfg = super::super::options::tests::config();
        let mut r = Recorder::default();
        attention_block(&mut r, &cfg, 3)?;
        ffn_block(&mut r, 3, Ffn::Dense)?;
        attention_block(&mut r, &cfg, 7)?;
        ffn_block(&mut r, 7, Ffn::Local)?;
        assert_eq!(r.0, [Call::Norm(Norm::Input(3)), Call::Kda(3), Call::Residual(false), Call::Norm(Norm::Post(3)),
            Call::Dense(3), Call::Residual(true),
            Call::Norm(Norm::Input(7)), Call::Mla(7), Call::Residual(false), Call::Norm(Norm::Post(7)),
            Call::Router(7), Call::Shared(7), Call::Local(7), Call::Residual(true)]);
        assert!(ffn_block(&mut r, 9, Ffn::Spark).is_err());
        assert!(attention_block(&mut Recorder::default(), &cfg, 72).is_err());
        Ok(())
    }

    #[test]
    fn stage_widths_match_the_kernel_operands() {
        let cfg = super::super::options::tests::config();
        assert_eq!(kda_stage(&cfg, 1), [16384, 16384, 16384, 16384, 16384, 16384, 128]);
        assert_eq!(mla_stage(&cfg), [4352, 3072, 64 * 192 * 2, 64 * 576 * 2, 64 * 512 * 2, 256, 128, 64 * 128 * 2]);
        assert_eq!(ffn_stage(&cfg, 1), [20480, 20480, 20480, 8192, 2048, 32, 32]);
        assert_eq!(ffn_width(&cfg, 2), 5120);
    }
}
