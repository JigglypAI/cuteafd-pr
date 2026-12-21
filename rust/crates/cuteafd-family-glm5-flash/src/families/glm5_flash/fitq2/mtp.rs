//! The single-rank FITQ2 NextN input step. The caller supplies aligned
//! next-token embeddings and target hidden rows, both BF16.
use super::super::GlmNextConfig;
use super::{Allocation, DenseWeights};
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
    eps: f32,
}

impl<'w, 'a> InputWeights<'w, 'a> {
    fn new(
        weights: &'w DenseWeights<'a>,
        cfg: &GlmNextConfig,
    ) -> Result<(Self, Eh<'w, 'a, (), ()>)> {
        let root = format!("model.language_model.layers.{}", cfg.layers);
        ensure!(
            weights
                .mtp_routed
                .as_ref()
                .is_some_and(|r| r.layer_prefix == format!("{root}.mlp")),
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
        let norm = |name: &str| -> Result<_> {
            let weight = weights
                .exact
                .get(&format!("{root}.{name}.weight"))
                .with_context(|| format!("missing MTP {name}"))?;
            ensure!(
                weight.buffer.bytes == row_bytes
                    && weight.device.id == device.id
                    && std::ptr::eq(weight.device.library, device.library),
                "invalid MTP {name}"
            );
            Ok(weight)
        };
        Ok((
            Self {
                hidden: cfg.hidden,
                norms: [norm("enorm")?, norm("hnorm")?],
                eps: cfg.rms_norm_eps as f32,
            },
            eh,
        ))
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
    scratch: Option<usize>,
}

struct Planes<'a> {
    joined: Allocation<'a>,
    residual: Allocation<'a>,
}

impl InputWorkspace {
    fn plan(hidden: usize, rows: usize, projection: Option<&ProjectionLayout>) -> Result<Self> {
        let residual = hidden
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(size_of::<u16>()))
            .context("MTP residual size overflow")?;
        let joined = residual.checked_mul(2).context("MTP join size overflow")?;
        let mut views = vec![("joined".into(), joined), ("residual".into(), residual)];
        let scratch = if let Some(layout) = projection {
            ensure!(layout.rows == rows, "MTP scratch capacity differs");
            let bytes = ProjectionScratchLayout {
                rows,
                extents: layout.extents.clone(),
            }
            .packed_bytes()?;
            views.push(("eh_proj".into(), bytes));
            Some(bytes)
        } else {
            None
        };
        Ok(Self {
            layout: WeightArenaLayout::new(OWNER, views)?,
            residual,
            scratch,
        })
    }

    fn allocate<'a>(
        self,
        device: Device<'a>,
        admitted_bytes: usize,
    ) -> Result<(Planes<'a>, Option<Allocation<'a>>)> {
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
            joined: arena.view("joined", 2 * self.residual)?,
            residual: arena.view("residual", self.residual)?,
        };
        Ok((
            planes,
            self.scratch
                .map(|bytes| arena.view("eh_proj", bytes))
                .transpose()?,
        ))
    }
}

/// Bind the exact-row decode programs before accepting any workspace.
/// The caller owns the draft arena independently of the target.
pub struct InputProjection<'w, 'a> {
    weights: InputWeights<'w, 'a>,
    rows: usize,
    workspace: InputWorkspace,
    eh: Eh<'w, 'a, (Projection<'a>, ProjectionLayout)>,
}

impl<'w, 'a> InputProjection<'w, 'a> {
    pub fn load(
        weights: &'w DenseWeights<'a>,
        cfg: &GlmNextConfig,
        programs: &'a Programs<'a>,
        rows: usize,
    ) -> Result<Self> {
        let (weights, eh) = InputWeights::new(weights, cfg)?;
        let device = weights.norms[0].device;
        ensure!(rows > 0, "empty MTP projection capacity");
        ensure!(
            std::ptr::eq(device.library, programs.library()),
            "MTP program library mismatch"
        );
        let eh = match eh {
            Eh::Native(w, ()) => {
                // The shared GLM Flash export uses ordered K16 accumulation and
                // no workspace. Require its full row capacity before binding.
                let shape = (2 * weights.hidden, weights.hidden);
                let projection = device
                    .run(|| Ok(DraftProjections::load_base_only(programs, &[shape], rows)?))?;
                Eh::Native(w, projection)
            }
            Eh::Fq6(w, ()) => {
                let projection = device.run(|| {
                    Projection::load_geometry_bits_base_only(
                        programs,
                        w.shape[1],
                        w.shape[0],
                        1,
                        w.width(),
                        codebook(w),
                        rows,
                        TrellisDType::Bf16,
                    )
                })?;
                let layout = ProjectionLayout::new(&projection.program, rows)?;
                Eh::Fq6(w, (projection, layout))
            }
        };
        let workspace = InputWorkspace::plan(
            weights.hidden,
            rows,
            match &eh {
                Eh::Native(..) => None,
                Eh::Fq6(_, (_, layout)) => Some(layout),
            },
        )?;
        Ok(Self {
            weights,
            rows,
            eh,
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
        let eh = match (self.eh, backing) {
            (Eh::Native(w, projection), None) => Eh::Native(w, projection),
            (Eh::Fq6(w, (projection, layout)), Some(backing)) => {
                let scratch = layout.bind_packed(w.payload.device, backing)?;
                Eh::Fq6(w, (projection, scratch))
            }
            _ => anyhow::bail!("MTP scratch backing differs from eh_proj format"),
        };
        Ok(InputLane {
            planes,
            weights: self.weights,
            rows: self.rows,
            eh,
        })
    }
}

pub struct InputLane<'w, 'a> {
    planes: Planes<'a>,
    weights: InputWeights<'w, 'a>,
    rows: usize,
    eh: Eh<'w, 'a, (Projection<'a>, ProjectionScratch<'a>)>,
}

impl InputLane<'_, '_> {
    /// Enqueue on one serialized draft lane. Keep all storage live until
    /// stream completion, including on errors after partial submission.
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
                Eh::Fq6(eh, (projection, scratch)) => {
                    projection.local(rows, joined, eh, scratch, residual, stream.raw)
                }
            }
        })?;
        // Only the active prefix is initialized. The next launch reuses it.
        view(residual, 0, rows * pitch)
    }
}

#[cfg(test)]
pub(super) fn check_mounted_input(weights: &DenseWeights<'_>, cfg: &GlmNextConfig) -> Result<()> {
    let (input, eh) = InputWeights::new(weights, cfg)?;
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
            let scratch = ProjectionScratchLayout::for_exact_core(
                w.shape[1],
                w.shape[0],
                3,
                false,
                codebook(w),
                w.width(),
            )?;
            (
                w.payload.buffer,
                Some(ProjectionLayout {
                    rows: scratch.rows,
                    extents: scratch.extents,
                }),
            )
        }
    };
    for (norm, name) in input.norms.into_iter().zip(["enorm", "hnorm"]) {
        assert!(std::ptr::eq(
            norm,
            &weights.exact[&format!("model.language_model.layers.{}.{name}.weight", cfg.layers)]
        ));
    }
    let row = cfg.hidden * size_of::<u16>();
    let plan = || InputWorkspace::plan(cfg.hidden, 3, layout.as_ref());
    let workspace = plan()?;
    let bytes = workspace.layout.bytes();
    let device = input.norms[0].device;
    assert!(plan()?.allocate(device, bytes - 1).is_err());
    assert!(InputWorkspace::plan(cfg.hidden, usize::MAX, None).is_err());
    let (planes, backing) = workspace.allocate(device, bytes)?;
    let joined = planes.joined.buffer;
    let residual = planes.residual.buffer;
    assert_eq!(joined.bytes, 6 * row);
    assert_eq!(residual.bytes, 3 * row);
    assert_eq!(joined.ptr as usize + joined.bytes, residual.ptr as usize);
    match (layout, backing) {
        (None, None) => assert_eq!(bytes, 9 * row),
        (Some(layout), Some(backing)) => {
            assert_eq!(
                residual.ptr as usize + residual.bytes,
                backing.buffer.ptr as usize
            );
            assert_eq!(bytes, 9 * row + backing.buffer.bytes);
            layout.bind_packed(device, backing)?;
        }
        _ => panic!("scratch differs from mounted format"),
    }
    // Use mounted storage only for input bounds checks, without reading it.
    let embedding = view(payload, 0, 3 * row)?;
    let target = view(payload, 3 * row, 3 * row)?;
    let (pitch, right) = input.check_planes(3, embedding, target, joined, residual)?;
    assert_eq!(pitch, row);
    assert_eq!(right.ptr as usize, joined.ptr as usize + row);
    assert_eq!(right.bytes, 5 * row);
    assert!(
        input
            .check_planes(3, embedding, target, view(joined, 0, 5 * row)?, residual)
            .is_err()
    );
    assert!(
        input
            .check_planes(
                3,
                embedding,
                target,
                joined,
                view(residual, 0, 3 * row - 1)?
            )
            .is_err()
    );
    let mut wrong = cfg.clone();
    wrong.hidden *= 2;
    assert!(InputWeights::new(weights, &wrong).is_err());
    Ok(())
}
