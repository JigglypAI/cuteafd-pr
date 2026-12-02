//! Native HCA, mHC and latent-MoE producers shared by target layers and bundled draft stages.
use super::{forward::{FfnBuffers, HcaOutput, view}, native::NativeTarget, projections::RankProjections};
use crate::shared::{dense_trellis::ProjectionScratch, memory::device::{Device, Stream}};
use anyhow::{Result, ensure};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, ernie55_flash::ErnieTargetOps, programs::{BoundProgram, Programs}};

pub(super) fn load_query<'a>(device: Device<'a>, programs: &Programs<'a>, ranks: usize, rows: usize) -> Result<BoundProgram<'a>> {
        let heads = 64 / ranks;
        let name = format!("ernie55_hca_query_h{heads}");
        let pointers = ["raw", "positions", "phase", "query"];
        let spec = programs.spec(&name)?;
        ensure!(
            spec.capacity_rows as usize >= rows
                && spec.scalar_kinds == b"i"
                && spec.scratch.is_empty()
                && spec.geometry["heads"] == heads
                && spec.geometry["dim"] == 512
                && spec.geometry["eps"] == 1e-6
                && spec.geometry["rope"] == 64,
            "ERNIE candidate HCA query ABI"
        );
        device.run(|| programs.bound(&name, &pointers))
}

pub(super) struct BlockOps<'r, 'a> {
    pub weights: &'r RankProjections<'a>,
    pub native: &'r NativeTarget<'a>,
    pub device: Device<'a>,
    pub rowwise: &'r ErnieTargetOps<'a>,
    pub add: &'r cuteafd_ffi::Bf16Add<'a>,
    pub query: &'r BoundProgram<'a>,
    pub rank: usize,
    pub ranks: usize,
    pub rows: usize,
    pub namespace: &'static str,
}
impl BlockOps<'_, '_> {
    /// # Safety
    /// Positions are within the supplied phase table and all rank-local planes are live on the stream.
    pub unsafe fn query(&self, layer: usize, rows: usize, context: usize, x: Buffer, down: Buffer,
        latent: Buffer, raw: Buffer, output: Buffer, positions: Buffer, phase: Buffer,
        scratch: Option<&ProjectionScratch<'_>>, stream: &Stream<'_>) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.rows
                && [x, down, latent, raw, output, positions, phase].iter().all(|b| b.device_id == self.device.id)
                && stream.device.id == self.device.id && x.bytes >= rows * 4096 * 2
                && down.bytes >= rows * 1024 * 2 && latent.bytes >= rows * 1024 * 2
                && raw.bytes >= rows * (64 / self.ranks) * 512 * 2
                && positions.bytes >= rows * 4 && phase.bytes >= context * 64 * 4
                && output.bytes >= rows * (64 / self.ranks) * 512 * 2,
            "ERNIE HCA query extent or device"
        );
        let a = format!("{}.{layer}.self_attn", self.namespace);
        let norm = self.weights.tensor(&format!("{a}.q_layernorm.weight"))?;
        ensure!(
            self.weights
                .layout(&format!("{a}.linear_q_down_proj"))?
                .shape
                == [1024, 4096],
            "HCA query down shape"
        );
        self.device.run(|| unsafe {
            self.weights.project(
                &format!("{a}.linear_q_down_proj"),
                rows,
                x,
                down,
                scratch,
                stream,
            )?;
            self.device.library.cuda_ds4_rmsnorm_bf16_rne_async(
                down,
                norm,
                latent,
                rows as i32,
                1024,
                1e-6,
                stream.raw,
            )?;
            self.weights.project(
                &format!("{a}.linear_q_up_proj"),
                rows,
                latent,
                raw,
                scratch,
                stream,
            )?;
            self.query.launch(
                &[raw.ptr, positions.ptr, phase.ptr, output.ptr],
                &[cuteafd_ffi::programs::Scalar::I32(i32::try_from(rows)?)],
                stream.raw,
            )?;
            Ok(())
        })
    }
    /// # Safety
    /// Caller retains admitted mHC buffers. Alpha weights are packed in the
    /// exact E2 order during arena loading, not recomputed per row.
    pub unsafe fn mhc_pre(
        &self,
        layer: usize,
        ffn: bool,
        rows: usize,
        residual: Buffer,
        post: Buffer,
        comb: Buffer,
        y: Buffer,
        scratch: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let namespace = self.namespace;
        let tag = if ffn {
            "mlp_hyper_connection"
        } else {
            "self_attention_hyper_connection"
        };
        let p = format!("{namespace}.{layer}.{tag}");
        let norm = format!(
            "{namespace}.{layer}.{}.weight",
            if ffn {
                "post_attention_layernorm"
            } else {
                "input_layernorm"
            }
        );
        self.device.run(|| unsafe {
            self.native.mhc_pre(
                [
                    residual,
                    self.weights.tensor(&format!("{p}.mapping_proj.weight"))?,
                    self.weights.tensor(&format!("{p}.scale"))?,
                    self.weights.tensor(&format!("{p}.bias"))?,
                    self.weights.tensor(&norm)?,
                    post,
                    comb,
                    y,
                    scratch,
                ],
                rows,
                stream,
            )
        })
    }

    /// # Safety
    /// Ordinary complete output, not a partial rank output. The existing E2
    /// post mixer owns the residual combination arithmetic.
    pub unsafe fn mhc_post(
        &self,
        rows: usize,
        x: Buffer,
        residual: Buffer,
        post: Buffer,
        comb: Buffer,
        out: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        self.device.run(|| unsafe {
            self.native
                .mhc_post([x, residual, post, comb, out], rows, stream)
        })
    }

    /// # Safety
    /// The E2 low-rank output is F32 and remains owned through the TP2 meet.
    pub unsafe fn hca_vha_partial(
        &self,
        layer: usize,
        rows: usize,
        o: Buffer,
        z: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let namespace = self.namespace;
        let u = self
            .weights
            .tensor(&format!("{namespace}.{layer}.self_attn.vha_postmix_U"))?;
        self.device
            .run(|| unsafe { self.native.vha_partial(false, o, u, z, rows, stream) })
    }

    /// # Safety
    /// `z` is complete across all heads, with phase and position views retained.
    pub unsafe fn hca_vha_apply(
        &self,
        layer: usize,
        rows: usize,
        o: Buffer,
        z: Buffer,
        positions: Buffer,
        phase: Buffer,
        out: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let namespace = self.namespace;
        let v = self
            .weights
            .tensor(&format!("{namespace}.{layer}.self_attn.vha_postmix_V"))?;
        self.device.run(|| unsafe {
            self.native
                .hca_vha_apply([o, v, z, positions, phase, out], rows, stream)
        })
    }

    /// # Safety
    /// `mixed` is the E2 HCA apply result with the complete FP32 VHA meet.
    /// Group planes are independent, nonaliasing scratch; input/output rows
    /// and lane storage survive until this stream drains.
    pub unsafe fn hca_output(
        &self,
        layer: usize,
        rows: usize,
        b: &HcaOutput,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let namespace = self.namespace;
        let a = format!("{namespace}.{layer}.self_attn");
        let count = 8 / self.ranks;
        ensure!(
            rows > 0
                && rows <= 4096
                && stream.device.id == self.device.id
                && b.mixed.bytes >= rows * count * 4096 * 2
                && b.group_in.bytes >= rows * 4096 * 2
                && b.group_out.bytes >= rows * 1024 * 2
                && b.grouped.bytes >= rows * count * 1024 * 2,
            "ERNIE HCA group views"
        );
        self.device.run(|| unsafe {
            for local in 0..count {
                let g = self.rank * count + local;
                let stem = format!("{a}.linear_o_group_proj.groups.{g}");
                ensure!(
                    self.weights.layout(&stem)?.shape == [1024, 4096],
                    "HCA group geometry"
                );
                self.device.library.copy_d2d_2d_async(
                    b.group_in,
                    8192,
                    view(b.mixed, local * 8192)?,
                    count * 8192,
                    8192,
                    rows,
                    stream.raw,
                )?;
                self.weights
                    .project(&stem, rows, b.group_in, b.group_out, scratch, stream)?;
                self.device.library.copy_d2d_2d_async(
                    view(b.grouped, local * 2048)?,
                    count * 2048,
                    b.group_out,
                    2048,
                    2048,
                    rows,
                    stream.raw,
                )?;
            }
            self.weights.project(
                &format!("{a}.gate_proj"),
                rows,
                b.q_latent,
                b.gate_logits,
                scratch,
                stream,
            )?;
            self.native
                .output_gate(false, [b.grouped, b.gate_logits, b.gated], rows, stream)?;
            self.weights.project(
                &format!("{a}.o_proj"),
                rows,
                b.gated,
                b.output,
                scratch,
                stream,
            )
        })
    }

    /// # Safety
    /// Scratch is lane-local and all views are retained; TP2 downstream
    /// completes the F32 partial and applies one egress before residual use.
    pub unsafe fn ffn(
        &self,
        layer: usize,
        shared: bool,
        rows: usize,
        x: Buffer,
        b: &FfnBuffers,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let namespace = self.namespace;
        let (base, gate, up, down) = if shared {
            (
                format!("{namespace}.{layer}.block_sparse_moe.shared_experts"),
                "w1",
                "w3",
                "w2",
            )
        } else {
            (
                format!("{namespace}.{layer}.mlp"),
                "gate_proj",
                "up_proj",
                "down_proj",
            )
        };
        let width = self.weights.layout(&format!("{base}.{gate}"))?.shape[0];
        self.device.run(|| unsafe {
            self.weights
                .project(&format!("{base}.{gate}"), rows, x, b.gate, scratch, stream)?;
            self.weights
                .project(&format!("{base}.{up}"), rows, x, b.up, scratch, stream)?;
            self.rowwise
                .situ(b.gate, b.up, b.activated, rows, width, stream.raw)?;
            self.weights.project(
                &format!("{base}.{down}"),
                rows,
                b.activated,
                b.output,
                scratch,
                stream,
            )
        })
    }

    /// # Safety
    /// The expert execution owner consumes the retained BF16 latent and route
    /// views. Routing weights are F32 and only the E2 router selects IDs.
    pub unsafe fn latent_route(
        &self,
        layer: usize,
        rows: usize,
        x: Buffer,
        latent: Buffer,
        ids: Buffer,
        probs: Buffer,
        router_scratch: Buffer,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let namespace = self.namespace;
        let p = format!("{namespace}.{layer}.block_sparse_moe");
        self.device.run(|| unsafe {
            self.native.router(
                [
                    x,
                    self.weights.tensor(&format!("{p}.gate.weight"))?,
                    self.weights.tensor(&format!("{p}.gate.weight_1"))?,
                    self.weights
                        .tensor(&format!("{p}.e_score_correction_bias"))?,
                    self.weights
                        .tensor(&format!("{p}.gate.routed_scaling_factor_param"))?,
                    ids,
                    probs,
                    router_scratch,
                ],
                rows,
                stream,
            )?;
            self.weights.project(
                &format!("{p}.fc1_latent_proj"),
                rows,
                x,
                latent,
                scratch,
                stream,
            )
        })
    }

    /// # Safety
    /// Both outputs are complete (shared K-split egress and replicated latent
    /// expansion), with disjoint output retained through the E2 mHC post.
    pub unsafe fn join_moe(
        &self,
        rows: usize,
        routed: Buffer,
        shared: Buffer,
        out: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        ensure!(
            rows > 0 && rows <= 4096 && stream.device.id == self.device.id,
            "ERNIE MoE join geometry"
        );
        self.device.run(|| unsafe {
            self.add
                .launch(routed, shared, out, rows * 4096, stream.raw)
        })
    }

    /// # Safety
    /// `routed_sum` is the complete F32 weighted sum across workers/devices.
    /// In particular no rank-local `latent_norm` is allowed before the meet.
    pub unsafe fn latent_finish(
        &self,
        layer: usize,
        rows: usize,
        routed_sum: Buffer,
        normalized: Buffer,
        output: Buffer,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let namespace = self.namespace;
        let p = format!("{namespace}.{layer}.block_sparse_moe");
        let weight = self.weights.tensor(&format!("{p}.latent_norm.weight"))?;
        self.device.run(|| unsafe {
            self.rowwise
                .latent_norm(routed_sum, weight, normalized, rows, stream.raw)?;
            self.weights.project(
                &format!("{p}.fc2_latent_proj"),
                rows,
                normalized,
                output,
                scratch,
                stream,
            )
        })
    }
}
