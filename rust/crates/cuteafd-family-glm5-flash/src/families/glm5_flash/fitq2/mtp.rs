//! The single-rank FITQ2 NextN input step. The caller supplies aligned
//! next-token embeddings and target hidden rows, both BF16.
mod index;
pub mod kv;
mod router;
mod selection;
#[cfg(test)]
mod sparse_device;
use super::super::GlmNextConfig;
use super::{Allocation, DenseWeights, GlmfHead};
use crate::shared::{
    dense_trellis::{CoreWeights, Projection, ProjectionLayout, ProjectionScratch, codebook},
    memory::{
        device::{Device, Stream},
        weight_arena::workspace_arena,
    },
    prefix::view,
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::draft_projection::DraftProjections;
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, dense_trellis::TrellisDType, programs::Programs};
use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::EMBEDDING;
use cuteafd_loader_io::formats::{
    dense_trellis::TrellisSide,
    exl3_storage::{Exl3Codebook, FITQ_Q4K6},
};
use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;

enum Eh<'w, 'a, T, N = DraftProjections<'a>> {
    Native(&'w Allocation<'a>, N),
    Fq6(&'w CoreWeights<'a>, T),
}

struct InputWeights<'w, 'a> {
    hidden: usize,
    norms: [&'w Allocation<'a>; 2],
    rank_norms: [&'w Allocation<'a>; 2],
    eps: f32,
    input_norm: &'w Allocation<'a>,
    mla: [&'w CoreWeights<'a>; 2],
    index: [&'w Allocation<'a>; 5],
    index_heads: usize,
    q_b: &'w CoreWeights<'a>,
    uk: &'w Allocation<'a>,
    uv: &'w Allocation<'a>,
    o: &'w CoreWeights<'a>,
    post_norm: &'w Allocation<'a>,
    embedding: &'w Allocation<'a>,
    head_norm: &'w Allocation<'a>,
    head: &'w CoreWeights<'a>,
    gate: &'w Allocation<'a>,
    bias: &'w Allocation<'a>,
    shared: [&'w CoreWeights<'a>; 3],
}

impl<'w, 'a> InputWeights<'w, 'a> {
    fn new(
        weights: &'w DenseWeights<'a>,
        target: &'w DenseWeights<'a>,
        cfg: &GlmNextConfig,
    ) -> Result<(Self, Eh<'w, 'a, (), ()>)> {
        let root = format!("model.language_model.layers.{}", cfg.layers);
        ensure!(
            weights
                .mtp_routed
                .as_ref()
                .is_some_and(|r| r.layer() == cfg.layers),
            "expected GLM Flash FITQ draft weights"
        );
        let packed = weights
            .layers
            .get(&cfg.layers)
            .and_then(|layer| layer.get("eh_proj"));
        let native = weights.exact.get(&format!("{root}.eh_proj.weight"));
        let inputs = cfg.hidden.checked_mul(2).context("MTP row overflow")?;
        let row_bytes = cfg
            .hidden
            .checked_mul(size_of::<u16>())
            .context("MTP row overflow")?;
        let (eh, device) = match (native, packed) {
            (Some(w), None) => {
                ensure!(
                    inputs.checked_mul(row_bytes) == Some(w.buffer.bytes),
                    "invalid BF16 GLM Flash eh_proj"
                );
                (Eh::Native(w, ()), w.device)
            }
            (None, Some(w)) => {
                ensure!(
                    w.side == TrellisSide::Output
                        && w.bits == FITQ_Q4K6
                        && w.codebook == Exl3Codebook::FitqF32
                        && w.shape == [cfg.hidden, inputs],
                    "expected whole fq6 GLM Flash eh_proj"
                );
                (Eh::Fq6(w, ()), w.payload.device)
            }
            _ => anyhow::bail!("missing or ambiguous GLM Flash MTP eh_proj"),
        };
        let exact = |name: &str, width: usize, bytes: usize| -> Result<_> {
            let weight = weights
                .exact
                .get(&format!("{root}.{name}"))
                .with_context(|| format!("missing MTP {name}"))?;
            ensure!(
                width.checked_mul(bytes) == Some(weight.buffer.bytes)
                    && weight.device.id == device.id
                    && std::ptr::eq(weight.device.library, device.library),
                "invalid MTP {name}"
            );
            Ok(weight)
        };
        let bf16 = |name: &str, width| exact(name, width, 2);
        let core = |name: &str, width: usize, inputs: usize| -> Result<_> {
            let w = weights
                .layers
                .get(&cfg.layers)
                .and_then(|layer| layer.get(name))
                .with_context(|| format!("missing MTP {name}"))?;
            ensure!(
                width > 0
                    && w.shape == [width, inputs]
                    && w.side == TrellisSide::Output
                    && w.bits == FITQ_Q4K6
                    && w.codebook == Exl3Codebook::FitqF32
                    && [&w.payload, &w.suh, &w.svh]
                        .iter()
                        .all(|a| a.device.id == device.id
                            && std::ptr::eq(a.device.library, device.library)),
                "expected whole fq6 GLM Flash MTP {name}"
            );
            Ok(w)
        };
        // DenseRank checked the BF16 source shapes and concatenated
        // wk | weights_proj | gate without changing dtype. Recover the head
        // count from the mounted query since GlmNextConfig omits it.
        let dim = index::DIM;
        let query_head = cfg
            .q_lora_rank
            .checked_mul(dim)
            .filter(|&n| n > 0)
            .context("invalid MTP index query width")?;
        let index_heads = weights
            .exact
            .get(&format!("{root}.w_iq"))
            .map(|w| w.buffer.bytes / 2 / query_head)
            .filter(|&n| n > 0)
            .context("missing MTP index query")?;
        let index = [
            bf16("w_iq", index_heads * query_head)?,
            bf16(
                "w_ik",
                (2 * dim + index_heads)
                    .checked_mul(cfg.hidden)
                    .context("MTP index key width overflow")?,
            )?,
            bf16("k_norm_w", dim)?,
            bf16("k_norm_b", dim)?,
            bf16(
                "ape",
                cfg.index_kpool
                    .checked_mul(dim)
                    .context("MTP index APE overflow")?,
            )?,
        ];
        // NextN owns only the final norm. The vocabulary projection
        // lives in the lead target arena, even for a BF16 eh_proj.
        let Some(GlmfHead::K6(head)) = &target.head else {
            anyhow::bail!("missing GLM Flash FITQ target lm_head");
        };
        ensure!(
            cfg.vocab_size > 0
                && head.shape == [cfg.vocab_size, cfg.hidden]
                && head.side == TrellisSide::Output
                && head.bits == FITQ_Q4K6
                && head.codebook == Exl3Codebook::FitqF32
                && [&head.payload, &head.suh, &head.svh]
                    .iter()
                    .all(|a| a.device.id == device.id
                        && std::ptr::eq(a.device.library, device.library)),
            "expected whole fq6 GLM Flash target lm_head"
        );
        // DenseRank validates the exact BF16 shape before discarding metadata.
        // The single-rank lane cannot gather a table placed on another rank.
        let embedding = target
            .exact
            .get(EMBEDDING)
            .context("missing local MTP target embedding")?;
        ensure!(
            embedding.device.id == device.id
                && std::ptr::eq(embedding.device.library, device.library)
                && embedding.buffer.device_id == device.id
                && !embedding.buffer.ptr.is_null()
                && cfg.vocab_size.checked_mul(row_bytes) == Some(embedding.buffer.bytes),
            "invalid MTP target embedding"
        );
        let width = cfg
            .heads
            .checked_mul(cfg.qk_nope_dim)
            .context("MTP Q-B width overflow")?;
        let values = cfg
            .heads
            .checked_mul(cfg.v_head_dim)
            .filter(|&n| n > 0)
            .context("invalid MTP values width")?;
        Ok((
            Self {
                head,
                index,
                index_heads,
                embedding,
                head_norm: bf16("shared_head.norm.weight", cfg.hidden)?,
                gate: bf16(
                    "mlp.gate.weight",
                    cfg.experts
                        .checked_mul(cfg.hidden)
                        .context("MTP router width overflow")?,
                )?,
                bias: exact("mlp.gate.e_score_correction_bias", cfg.experts, 4)?,
                post_norm: bf16("post_attention_layernorm.weight", cfg.hidden)?,
                shared: [
                    core(
                        "mlp.shared_experts.gate_proj",
                        cfg.moe_intermediate,
                        cfg.hidden,
                    )?,
                    core(
                        "mlp.shared_experts.up_proj",
                        cfg.moe_intermediate,
                        cfg.hidden,
                    )?,
                    core(
                        "mlp.shared_experts.down_proj",
                        cfg.hidden,
                        cfg.moe_intermediate,
                    )?,
                ],
                uv: bf16(
                    "w_uv",
                    values
                        .checked_mul(cfg.kv_lora_rank)
                        .context("MTP UV overflow")?,
                )?,
                o: core("self_attn.o_proj", cfg.hidden, values)?,
                q_b: core("self_attn.q_b_proj", width, cfg.q_lora_rank)?,
                uk: bf16(
                    "w_uk",
                    width
                        .checked_mul(cfg.kv_lora_rank)
                        .context("MTP UK overflow")?,
                )?,
                input_norm: bf16("input_layernorm.weight", cfg.hidden)?,
                rank_norms: [
                    bf16("q_a_norm", cfg.q_lora_rank)?,
                    bf16("kv_a_norm", cfg.kv_lora_rank)?,
                ],
                mla: [
                    core("self_attn.q_a_proj", cfg.q_lora_rank, cfg.hidden)?,
                    core("self_attn.kv_a_proj_with_mqa", cfg.kv_lora_rank, cfg.hidden)?,
                ],
                hidden: cfg.hidden,
                norms: [
                    bf16("enorm.weight", cfg.hidden)?,
                    bf16("hnorm.weight", cfg.hidden)?,
                ],
                eps: cfg.rms_norm_eps as f32,
            },
            eh,
        ))
    }

    fn embedding_view(&self, rows: usize, ids: Buffer, query: Buffer) -> Result<Buffer> {
        let device = self.embedding.device.id;
        ensure!(
            rows > 0
                && ids.bytes / size_of::<u32>() >= rows
                && ids.device_id == device
                && !ids.ptr.is_null()
                && ids.ptr.cast::<u32>().is_aligned()
                && query.device_id == device
                && !query.ptr.is_null(),
            "invalid MTP token ids or embedding destination"
        );
        view(query, 0, self.mla_sizes(rows)?[0])
    }

    // The two BF16 destinations share a [rows, 2H] plane. The right half
    // starts H elements into the first row and uses the same full row stride.
    fn check_planes(
        &self,
        rows: usize,
        embedding: Buffer,
        target: Buffer,
        joined: Buffer,
        residual: Buffer,
    ) -> Result<(usize, Buffer)> {
        // Each residual row holds H BF16 values, i.e. 2H bytes.
        let pitch = self
            .hidden
            .checked_mul(size_of::<u16>())
            .context("MTP row overflow")?;
        let bytes = rows.checked_mul(pitch).context("MTP input size overflow")?;
        ensure!(
            rows > 0
                && [embedding, target, residual, joined]
                    .iter()
                    .all(|b| b.device_id == self.norms[0].device.id
                        && b.bytes >= bytes
                        && !b.ptr.is_null())
                && joined.bytes / 2 >= bytes,
            "GLM Flash MTP plane extent or device mismatch"
        );
        Ok((pitch, view(joined, pitch, 2 * bytes - pitch)?))
    }
}

const OWNER: &str = "glmf/draft/mtp/input";

struct InputWorkspace {
    layout: WeightArenaLayout,
    residual: usize,
    joined: usize,
    logits: usize,
    scratch: usize,
}

struct Planes<'a> {
    joined: Allocation<'a>,
    logits: Allocation<'a>,
    residual: Allocation<'a>,
}

/// Active BF16 rows before the MLA rank normalization and KV writer.
pub struct MlaInputs {
    pub residual: Buffer,
    pub q_a: Buffer,
    pub kv_a: Buffer,
}

impl InputWeights<'_, '_> {
    fn logits_bytes(&self, rows: usize) -> Result<usize> {
        rows.checked_mul(self.head.shape[0])
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .context("MTP logits size overflow")
    }

    fn mla_sizes(&self, rows: usize) -> Result<[usize; 3]> {
        let bytes = |width: usize| {
            rows.checked_mul(width)
                .and_then(|n| n.checked_mul(size_of::<u16>()))
                .context("MTP plane size overflow")
        };
        Ok([
            bytes(self.hidden)?,
            bytes(self.mla[0].shape[0])?,
            bytes(self.mla[1].shape[0])?,
        ])
    }

    fn mla_views(&self, rows: usize, joined: Buffer) -> Result<[Buffer; 3]> {
        let [x, q, k] = self.mla_sizes(rows)?;
        Ok([
            view(joined, 0, x)?,
            view(joined, x, q)?,
            view(joined, x.checked_add(q).context("MTP offset overflow")?, k)?,
        ])
    }
}

impl InputWorkspace {
    fn plan(
        weights: &InputWeights<'_, '_>,
        rows: usize,
        projection: &ProjectionLayout,
    ) -> Result<Self> {
        let [residual, q, k] = weights.mla_sizes(rows)?;
        // After eh_proj reads the join, reuse it for contiguous normalized
        // rows and both rank projections. Keep the residual for the skip.
        let joined = q
            .checked_add(k)
            .and_then(|n| residual.checked_add(n.max(residual)))
            .context("MTP join size overflow")?;
        ensure!(
            rows > 0 && projection.rows == rows,
            "MTP scratch capacity differs"
        );
        let scratch = ProjectionScratchLayout {
            rows,
            extents: projection.extents.clone(),
        }
        .packed_bytes()?;
        let logits = weights.logits_bytes(rows)?;
        let views = [
            ("joined".into(), joined),
            ("residual".into(), residual),
            ("logits".into(), logits),
            ("trellis".into(), scratch),
        ];
        Ok(Self {
            layout: WeightArenaLayout::new(OWNER, views)?,
            residual,
            joined,
            logits,
            scratch,
        })
    }

    fn allocate<'a>(
        self,
        device: Device<'a>,
        admitted_bytes: usize,
    ) -> Result<(Planes<'a>, Allocation<'a>)> {
        ensure!(
            self.layout.bytes() == admitted_bytes,
            "MTP input workspace admission mismatch"
        );
        let arena = device.run(|| {
            workspace_arena(
                device.library,
                self.layout,
                ArenaTag::drafter_workspace(OWNER),
            )
        })?;
        // All views retain the single charged backing, including packed scratch.
        let planes = Planes {
            logits: arena.view("logits", self.logits)?,
            joined: arena.view("joined", self.joined)?,
            residual: arena.view("residual", self.residual)?,
        };
        Ok((planes, arena.view("trellis", self.scratch)?))
    }
}

/// Bind the exact-row decode programs before accepting any workspace.
/// The caller owns the draft arena independently of the target.
pub struct InputProjection<'w, 'a> {
    weights: InputWeights<'w, 'a>,
    rows: usize,
    workspace: InputWorkspace,
    eh: Eh<'w, 'a, Projection<'a>>,
    mla: [Projection<'a>; 2],
    q_b: Projection<'a>,
    o: Projection<'a>,
    shared: [Projection<'a>; 3],
    head: Projection<'a>,
    layout: ProjectionLayout,
}

impl<'w, 'a> InputProjection<'w, 'a> {
    pub fn load(
        weights: &'w DenseWeights<'a>,
        target: &'w DenseWeights<'a>,
        cfg: &GlmNextConfig,
        programs: &'a Programs<'a>,
        rows: usize,
    ) -> Result<Self> {
        let (weights, eh) = InputWeights::new(weights, target, cfg)?;
        let device = weights.norms[0].device;
        ensure!(rows > 0, "empty MTP projection capacity");
        ensure!(
            std::ptr::eq(device.library, programs.library()),
            "MTP program library mismatch"
        );
        let project = |w: &CoreWeights<'_>, dtype| {
            device.run(|| {
                Projection::load_geometry_bits_base_only(
                    programs,
                    w.shape[1],
                    w.shape[0],
                    1,
                    w.width(),
                    codebook(w),
                    rows,
                    dtype,
                )
            })
        };
        let load = |w: &CoreWeights<'_>| project(w, TrellisDType::Bf16);
        let eh = match eh {
            Eh::Native(w, ()) => {
                // The shared GLM Flash export uses ordered K16 accumulation and
                // no workspace. Require its full row capacity before binding.
                let shape = (2 * weights.hidden, weights.hidden);
                let projection = device
                    .run(|| Ok(DraftProjections::load_base_only(programs, &[shape], rows)?))?;
                Eh::Native(w, projection)
            }
            Eh::Fq6(w, ()) => Eh::Fq6(w, load(w)?),
        };
        let mla = [load(weights.mla[0])?, load(weights.mla[1])?];
        let q_b = load(weights.q_b)?;
        let o = load(weights.o)?;
        let [gate, up, down] = weights.shared;
        let shared = [load(gate)?, load(up)?, load(down)?];
        let head = project(weights.head, TrellisDType::F32)?;
        let mut layout = ProjectionLayout::new(&mla[0].program, rows)?;
        layout.merge(&ProjectionLayout::new(&mla[1].program, rows)?)?;
        layout.merge(&ProjectionLayout::new(&q_b.program, rows)?)?;
        layout.merge(&ProjectionLayout::new(&o.program, rows)?)?;
        for program in shared.iter().chain([&head]) {
            layout.merge(&ProjectionLayout::new(&program.program, rows)?)?;
        }
        if let Eh::Fq6(_, projection) = &eh {
            layout.merge(&ProjectionLayout::new(&projection.program, rows)?)?;
        }
        let workspace = InputWorkspace::plan(&weights, rows, &layout)?;
        Ok(Self {
            weights,
            rows,
            eh,
            mla,
            q_b,
            o,
            shared,
            head,
            layout,
            workspace,
        })
    }

    /// Admit this one physical drafter workspace, including alignment padding.
    pub fn workspace_bytes(&self) -> usize {
        self.workspace.layout.bytes()
    }

    pub fn bind(self, admitted_bytes: usize) -> Result<InputLane<'w, 'a>> {
        let (planes, backing) = self
            .workspace
            .allocate(self.weights.norms[0].device, admitted_bytes)?;
        let scratch = self
            .layout
            .bind_packed(self.weights.norms[0].device, backing)?;
        Ok(InputLane {
            planes,
            weights: self.weights,
            rows: self.rows,
            eh: self.eh,
            mla: self.mla,
            q_b: self.q_b,
            o: self.o,
            shared: self.shared,
            head: self.head,
            scratch,
        })
    }
}

pub struct InputLane<'w, 'a> {
    planes: Planes<'a>,
    weights: InputWeights<'w, 'a>,
    rows: usize,
    eh: Eh<'w, 'a, Projection<'a>>,
    mla: [Projection<'a>; 2],
    q_b: Projection<'a>,
    o: Projection<'a>,
    shared: [Projection<'a>; 3],
    head: Projection<'a>,
    scratch: ProjectionScratch<'a>,
}

impl InputLane<'_, '_> {
    /// Enqueue on one serialized draft lane. Keep all storage live until
    /// stream completion, including on errors after partial submission.
    /// The next launch overwrites the returned view. Consume or copy it
    /// on this stream before reusing or dropping the lane.
    ///
    /// # Safety
    /// Supply live inputs disjoint from the lane's workspace and weights.
    /// Order all reuse on this stream, including across successive calls.
    pub unsafe fn launch(
        &mut self,
        stream: &Stream<'_>,
        rows: usize,
        embedding: Buffer,
        target: Buffer,
    ) -> Result<Buffer> {
        let joined = self.planes.joined.buffer;
        let residual = self.planes.residual.buffer;
        let w = &self.weights;
        let device = w.norms[0].device;
        ensure!(
            stream.device.id == device.id && std::ptr::eq(stream.device.library, device.library),
            "GLM Flash MTP stream device mismatch"
        );
        ensure!(
            (1..=self.rows).contains(&rows),
            "MTP rows exceed projection capacity"
        );
        let hidden = w.hidden;
        let (pitch, right) = w.check_planes(rows, embedding, target, joined, residual)?;
        device.run(|| {
            // MCQ _mtp_envelope order. Reuse the residual after each pitched
            // copy so no extra normalized plane survives into the projection.
            for ((src, dst), norm) in [(embedding, joined), (target, right)]
                .into_iter()
                .zip(w.norms)
            {
                // SAFETY: caller guarantees disjoint live planes. Both copies
                // write only their half of each checked BF16 [2H] row.
                unsafe {
                    device.library.glm_dflash_rmsnorm(
                        src.ptr,
                        norm.buffer.ptr,
                        residual.ptr,
                        rows,
                        hidden,
                        w.eps,
                        stream.raw,
                    )?;
                    device.library.copy_d2d_2d_async(
                        dst,
                        2 * pitch,
                        residual,
                        pitch,
                        pitch,
                        rows,
                        stream.raw,
                    )?;
                }
            }
            match &self.eh {
                Eh::Native(weight, projection) => {
                    // SAFETY: the checked join and residual are disjoint, live
                    // BF16 planes. Admission verified [H, 2H] row-major weights.
                    unsafe {
                        projection.launch_checked(
                            joined.ptr,
                            weight.buffer.ptr,
                            residual,
                            rows,
                            2 * hidden,
                            hidden,
                            stream.raw,
                        )?;
                    }
                    Ok(())
                }
                Eh::Fq6(eh, projection) => {
                    projection.local(rows, joined, eh, &self.scratch, residual, stream.raw)
                }
            }
        })?;
        // Only the active prefix is initialized. The next launch reuses it.
        view(residual, 0, rows * pitch)
    }

    /// Run the NextN envelope and the non-mHC MLA input projections.
    /// Consume or copy every returned view on this stream before lane reuse
    /// or drop. The next launch overwrites them.
    ///
    /// # Safety
    /// The input, ordering and lifetime requirements of [Self::launch] apply.
    pub unsafe fn launch_mla_inputs(
        &mut self,
        stream: &Stream<'_>,
        rows: usize,
        embedding: Buffer,
        target: Buffer,
    ) -> Result<MlaInputs> {
        // SAFETY: the caller supplies the same disjoint live inputs as launch.
        let residual = unsafe { self.launch(stream, rows, embedding, target)? };
        let w = &self.weights;
        let [x, q_a, kv_a] = w.mla_views(rows, self.planes.joined.buffer)?;
        let device = w.input_norm.device;
        device.run(|| {
            // SAFETY: eh_proj has consumed the join on this stream. The
            // active normalized plane is disjoint from the residual.
            unsafe {
                device.library.glm_dflash_rmsnorm(
                    residual.ptr,
                    w.input_norm.buffer.ptr,
                    x.ptr,
                    rows,
                    w.hidden,
                    w.eps,
                    stream.raw,
                )?;
            }
            for ((program, weight), dst) in self.mla.iter().zip(w.mla).zip([q_a, kv_a]) {
                program.local(rows, x, weight, &self.scratch, dst, stream.raw)?;
            }
            Ok(MlaInputs {
                residual,
                q_a,
                kv_a,
            })
        })
    }
}

#[cfg(test)]
pub(super) fn check_mounted_input(
    weights: &DenseWeights<'_>,
    target: &DenseWeights<'_>,
    cfg: &GlmNextConfig,
) -> Result<()> {
    let (input, eh) = InputWeights::new(weights, target, cfg)?;
    for (allocation, name) in input
        .index
        .into_iter()
        .zip(["w_iq", "w_ik", "k_norm_w", "k_norm_b", "ape"])
    {
        assert!(std::ptr::eq(
            allocation,
            &weights.exact[&format!("model.language_model.layers.{}.{name}", cfg.layers)]
        ));
    }
    let scratch = |w: &CoreWeights<'_>| -> Result<_> {
        let s = ProjectionScratchLayout::for_exact_core(
            w.shape[1],
            w.shape[0],
            3,
            false,
            codebook(w),
            w.width(),
        )?;
        Ok(ProjectionLayout {
            rows: s.rows,
            extents: s.extents,
        })
    };
    let (payload, layout) = match eh {
        Eh::Native(w, ()) => {
            assert!(std::ptr::eq(
                w,
                &weights.exact
                    [&format!("model.language_model.layers.{}.eh_proj.weight", cfg.layers)]
            ));
            (w.buffer, None)
        }
        Eh::Fq6(w, ()) => {
            assert!(std::ptr::eq(w, &weights.layers[&cfg.layers]["eh_proj"]));
            (w.payload.buffer, Some(scratch(w)?))
        }
    };
    for (norm, name) in input.norms.into_iter().zip(["enorm", "hnorm"]) {
        assert!(std::ptr::eq(
            norm,
            &weights.exact[&format!("model.language_model.layers.{}.{name}.weight", cfg.layers)]
        ));
    }
    assert!(std::ptr::eq(
        input.input_norm,
        &weights.exact[&format!(
            "model.language_model.layers.{}.input_layernorm.weight",
            cfg.layers
        )]
    ));
    for (core, name) in input
        .mla
        .into_iter()
        .zip(["self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa"])
    {
        assert!(std::ptr::eq(core, &weights.layers[&cfg.layers][name]));
    }
    let row = cfg.hidden * size_of::<u16>();
    let mut merged = scratch(input.mla[0])?;
    merged.merge(&scratch(input.mla[1])?)?;
    assert!(std::ptr::eq(
        input.q_b,
        &weights.layers[&cfg.layers]["self_attn.q_b_proj"]
    ));
    assert!(std::ptr::eq(
        input.uk,
        &weights.exact[&format!("model.language_model.layers.{}.w_uk", cfg.layers)]
    ));
    assert!(std::ptr::eq(
        input.uv,
        &weights.exact[&format!("model.language_model.layers.{}.w_uv", cfg.layers)]
    ));
    assert!(std::ptr::eq(
        input.o,
        &weights.layers[&cfg.layers]["self_attn.o_proj"]
    ));
    merged.merge(&scratch(input.q_b)?)?;
    merged.merge(&scratch(input.o)?)?;
    merged.merge(&scratch(input.head)?)?;
    assert!(matches!(&target.head, Some(GlmfHead::K6(head)) if std::ptr::eq(head, input.head)));
    assert!(std::ptr::eq(
        input.head_norm,
        &weights.exact[&format!(
            "model.language_model.layers.{}.shared_head.norm.weight",
            cfg.layers
        )]
    ));
    assert!(InputWeights::new(weights, weights, cfg).is_err());
    let mut wrong = cfg.clone();
    wrong.vocab_size += 1;
    assert!(InputWeights::new(weights, target, &wrong).is_err());
    assert!(input.logits_bytes(usize::MAX).is_err());
    assert!(std::ptr::eq(
        input.post_norm,
        &weights.exact[&format!(
            "model.language_model.layers.{}.post_attention_layernorm.weight",
            cfg.layers
        )]
    ));
    for (w, leaf) in input.shared.into_iter().zip(["gate", "up", "down"]) {
        assert!(std::ptr::eq(
            w,
            &weights.layers[&cfg.layers][&format!("mlp.shared_experts.{leaf}_proj")]
        ));
        merged.merge(&scratch(w)?)?;
    }
    for (tensor, leaf) in [
        (input.gate, "weight"),
        (input.bias, "e_score_correction_bias"),
    ] {
        assert!(std::ptr::eq(
            tensor,
            &weights.exact[&format!("model.language_model.layers.{}.mlp.gate.{leaf}", cfg.layers)]
        ));
    }
    let mut wrong = cfg.clone();
    wrong.experts += 1;
    assert!(InputWeights::new(weights, target, &wrong).is_err());
    let mut wrong = cfg.clone();
    wrong.moe_intermediate *= 2;
    assert!(InputWeights::new(weights, target, &wrong).is_err());
    if let Some(layout) = layout {
        merged.merge(&layout)?;
    }
    let plan = || InputWorkspace::plan(&input, 3, &merged);
    let workspace = plan()?;
    let bytes = workspace.layout.bytes();
    let device = input.norms[0].device;
    for (norm, name) in input.rank_norms.into_iter().zip(["q_a_norm", "kv_a_norm"]) {
        assert!(std::ptr::eq(
            norm,
            &weights.exact[&format!("model.language_model.layers.{}.{name}", cfg.layers)]
        ));
    }
    assert!(plan()?.allocate(device, bytes - 1).is_err());
    assert!(InputWorkspace::plan(&input, usize::MAX, &merged).is_err());
    assert!(InputWorkspace::plan(&input, 2, &merged).is_err());
    let (planes, backing) = workspace.allocate(device, bytes)?;
    let joined = planes.joined.buffer;
    let residual = planes.residual.buffer;
    let [iq, head_weights] = index::outputs(residual, 3, input.index_heads)?;
    assert_eq!(iq.bytes, 3 * input.index_heads * index::DIM);
    assert_eq!(head_weights.bytes, 3 * input.index_heads * size_of::<f32>());
    assert_eq!(head_weights.ptr as usize, iq.ptr as usize + iq.bytes);
    assert!(index::outputs(iq, 3, input.index_heads).is_err());
    kv::check_storage(device, cfg, residual)?;
    assert!(std::ptr::eq(input.embedding, &target.exact[EMBEDDING]));
    assert!(!weights.exact.contains_key(EMBEDDING));
    // Borrow mounted buffers for extent checks only. No kernel reads them.
    let ids = view(payload, 0, 3 * size_of::<u32>())?;
    for rows in [1, 3] {
        let dst = input.embedding_view(rows, ids, joined)?;
        assert_eq!(dst.ptr, joined.ptr);
        assert_eq!(dst.bytes, rows * row);
    }
    assert!(
        input
            .embedding_view(3, view(ids, 0, ids.bytes - 1)?, joined)
            .is_err()
    );
    assert!(input.embedding_view(1, view(ids, 1, 4)?, joined).is_err());
    assert!(
        input
            .embedding_view(
                1,
                Buffer {
                    device_id: device.id + 1,
                    ..ids
                },
                joined
            )
            .is_err()
    );
    assert!(
        input
            .embedding_view(3, ids, view(joined, 0, 3 * row - 1)?)
            .is_err()
    );
    assert_eq!(
        joined.bytes,
        3 * (row + row.max(2 * (cfg.q_lora_rank + cfg.kv_lora_rank)))
    );
    assert_eq!(residual.bytes, 3 * row);
    assert_eq!(joined.ptr as usize + joined.bytes, residual.ptr as usize);
    assert_eq!(
        residual.ptr as usize + residual.bytes,
        planes.logits.buffer.ptr as usize
    );
    let logits = planes.logits.buffer;
    assert_eq!(logits.bytes, 3 * cfg.vocab_size * 4);
    assert_eq!(
        logits.ptr as usize + logits.bytes,
        backing.buffer.ptr as usize
    );
    assert_eq!(
        bytes,
        joined.bytes + residual.bytes + logits.bytes + backing.buffer.bytes
    );
    merged.bind_packed(device, backing)?;
    for rows in [1, 3] {
        let [x, q, k] = input.mla_views(rows, joined)?;
        assert_eq!(x.bytes, rows * row);
        let delta = view(joined, x.bytes, x.bytes)?;
        assert_eq!(delta.ptr, q.ptr);
        assert_eq!(delta.bytes, rows * row);
        assert_eq!(q.bytes, rows * cfg.q_lora_rank * 2);
        assert_eq!(k.bytes, rows * cfg.kv_lora_rank * 2);
        assert_eq!(x.ptr as usize + x.bytes, q.ptr as usize);
        assert_eq!(q.ptr as usize + q.bytes, k.ptr as usize);
        assert!(
            input
                .mla_views(rows, view(joined, 0, x.bytes + q.bytes + k.bytes - 1)?)
                .is_err()
        );
    }
    let mut wrong = cfg.clone();
    wrong.heads *= 2;
    assert!(InputWeights::new(weights, target, &wrong).is_err());
    wrong.heads = usize::MAX;
    assert!(InputWeights::new(weights, target, &wrong).is_err());
    let mut wrong = cfg.clone();
    wrong.kv_lora_rank *= 2;
    assert!(InputWeights::new(weights, target, &wrong).is_err());
    // Use mounted storage only for input bounds checks, without reading it.
    let embedding = view(payload, 0, 3 * row)?;
    let target_rows = view(payload, 3 * row, 3 * row)?;
    let (pitch, right) = input.check_planes(3, embedding, target_rows, joined, residual)?;
    assert_eq!(pitch, row);
    assert_eq!(right.ptr as usize, joined.ptr as usize + row);
    assert_eq!(right.bytes, 5 * row);
    assert!(
        input
            .check_planes(
                3,
                embedding,
                target_rows,
                view(joined, 0, 5 * row)?,
                residual
            )
            .is_err()
    );
    assert!(
        input
            .check_planes(
                3,
                embedding,
                target_rows,
                joined,
                view(residual, 0, 3 * row - 1)?
            )
            .is_err()
    );
    let mut wrong = cfg.clone();
    wrong.v_head_dim *= 2;
    assert!(InputWeights::new(weights, target, &wrong).is_err());
    wrong = cfg.clone();
    wrong.hidden *= 2;
    assert!(InputWeights::new(weights, target, &wrong).is_err());
    Ok(())
}
