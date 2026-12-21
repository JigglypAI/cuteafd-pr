//! The single-rank FITQ2 NextN input step. The caller supplies aligned
//! next-token embeddings and target hidden rows, both BF16.
use super::super::GlmNextConfig;
use super::{Allocation, DenseWeights};
use crate::shared::{
    dense_trellis::{CoreWeights, Projection, ProjectionLayout, ProjectionScratch, codebook},
    memory::device::Stream,
    prefix::view,
};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, dense_trellis::TrellisDType, programs::Programs};
use cuteafd_loader_io::formats::{
    dense_trellis::TrellisSide,
    exl3_storage::{Exl3Codebook, FITQ_Q4K6},
};
use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;

struct InputWeights<'w, 'a> {
    eh: &'w CoreWeights<'a>,
    norms: [&'w Allocation<'a>; 2],
    eps: f32,
}

impl<'w, 'a> InputWeights<'w, 'a> {
    fn new(weights: &'w DenseWeights<'a>, cfg: &GlmNextConfig) -> Result<Self> {
        let root = format!("model.language_model.layers.{}", cfg.layers);
        ensure!(
            weights
                .mtp_routed
                .as_ref()
                .is_some_and(|r| r.layer_prefix == format!("{root}.mlp")),
            "expected GLM Flash FITQ draft weights"
        );
        let eh = weights
            .layers
            .get(&cfg.layers)
            .and_then(|layer| layer.get("eh_proj"))
            .context("missing GLM Flash MTP eh_proj")?;
        let pitch = cfg.hidden.checked_mul(2).context("MTP row overflow")?;
        ensure!(
            eh.side == TrellisSide::Output
                && eh.bits == FITQ_Q4K6
                && eh.codebook == Exl3Codebook::FitqF32
                && eh.shape == [cfg.hidden, pitch],
            "expected whole fq6 GLM Flash eh_proj"
        );
        let norm = |name: &str| -> Result<_> {
            let weight = weights
                .exact
                .get(&format!("{root}.{name}.weight"))
                .with_context(|| format!("missing MTP {name}"))?;
            ensure!(
                weight.buffer.bytes == pitch && weight.device.id == eh.payload.device.id,
                "invalid MTP {name}"
            );
            Ok(weight)
        };
        Ok(Self {
            eh,
            norms: [norm("enorm")?, norm("hnorm")?],
            eps: cfg.rms_norm_eps as f32,
        })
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
        let pitch = self.eh.shape[0]
            .checked_mul(2)
            .context("MTP row overflow")?;
        let bytes = rows.checked_mul(pitch).context("MTP input size overflow")?;
        ensure!(
            rows > 0
                && [embedding, target, residual, joined]
                    .iter()
                    .all(|b| b.device_id == self.eh.payload.device.id
                        && b.bytes >= bytes
                        && !b.ptr.is_null())
                && joined.bytes / 2 >= bytes,
            "GLM Flash MTP plane extent or device mismatch"
        );
        Ok((pitch, view(joined, pitch, 2 * bytes - pitch)?))
    }
}

/// Bind the exact-row decode programs before accepting any workspace.
/// The caller owns the draft arena independently of the target.
pub struct InputProjection<'w, 'a> {
    weights: InputWeights<'w, 'a>,
    projection: Projection<'a>,
    layout: ProjectionLayout,
}

impl<'w, 'a> InputProjection<'w, 'a> {
    pub fn load(
        weights: &'w DenseWeights<'a>,
        cfg: &GlmNextConfig,
        programs: &'a Programs<'a>,
        rows: usize,
    ) -> Result<Self> {
        let weights = InputWeights::new(weights, cfg)?;
        let eh = weights.eh;
        let device = eh.payload.device;
        ensure!(
            std::ptr::eq(device.library, programs.library()),
            "MTP program library mismatch"
        );
        let projection = device.run(|| {
            Projection::load_geometry_bits_base_only(
                programs,
                eh.shape[1],
                eh.shape[0],
                1,
                eh.width(),
                codebook(eh),
                rows,
                TrellisDType::Bf16,
            )
        })?;
        let layout = ProjectionLayout::new(&projection.program, rows)?;
        Ok(Self {
            weights,
            projection,
            layout,
        })
    }

    /// Packed trellis scratch only. The caller separately supplies a BF16
    /// [rows, 2H] join plane and [rows, H] residual (also used for norms).
    pub fn scratch_bytes(&self) -> Result<usize> {
        ProjectionScratchLayout {
            rows: self.layout.rows,
            extents: self.layout.extents.clone(),
        }
        .packed_bytes()
    }

    pub fn bind(self, backing: Allocation<'a>) -> Result<InputLane<'w, 'a>> {
        let scratch = self
            .layout
            .bind_packed(self.weights.eh.payload.device, backing)?;
        Ok(InputLane {
            input: self,
            scratch,
        })
    }
}

pub struct InputLane<'w, 'a> {
    input: InputProjection<'w, 'a>,
    scratch: ProjectionScratch<'a>,
}

impl InputLane<'_, '_> {
    /// Enqueue on one serialized draft lane. Keep all storage live until
    /// stream completion, including on errors after partial submission.
    ///
    /// # Safety
    /// Supply disjoint live device planes, separate from weights and scratch.
    /// Order all reuse on this stream, including across successive calls.
    pub unsafe fn launch(
        &mut self,
        stream: &Stream<'_>,
        rows: usize,
        embedding: Buffer,
        target: Buffer,
        joined: Buffer,
        residual: Buffer,
    ) -> Result<()> {
        let w = &self.input.weights;
        let device = w.eh.payload.device;
        ensure!(
            stream.device.id == device.id && std::ptr::eq(stream.device.library, device.library),
            "GLM Flash MTP stream device mismatch"
        );
        ensure!(
            (1..=self.input.layout.rows).contains(&rows),
            "MTP rows exceed projection capacity"
        );
        let hidden = w.eh.shape[0];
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
            self.input
                .projection
                .local(rows, joined, w.eh, &self.scratch, residual, stream.raw)
        })
    }
}

#[cfg(test)]
pub(super) fn check_mounted_input(weights: &DenseWeights<'_>, cfg: &GlmNextConfig) -> Result<()> {
    let input = InputWeights::new(weights, cfg)?;
    assert!(std::ptr::eq(
        input.eh,
        &weights.layers[&cfg.layers]["eh_proj"]
    ));
    for (norm, name) in input.norms.into_iter().zip(["enorm", "hnorm"]) {
        assert!(std::ptr::eq(
            norm,
            &weights.exact[&format!("model.language_model.layers.{}.{name}.weight", cfg.layers)]
        ));
    }
    // Carve three rows from the fixture device arena to check bounds only.
    // No data in the mounted projection is read or modified here.
    let row = cfg.hidden * 2;
    let plane =
        |first: usize, count: usize| view(input.eh.payload.buffer, first * row, count * row);
    let (embedding, target, residual) = (plane(0, 3)?, plane(3, 3)?, plane(6, 3)?);
    let joined = plane(9, 6)?;
    let (pitch, right) = input.check_planes(3, embedding, target, joined, residual)?;
    assert_eq!(pitch, row);
    assert_eq!(right.ptr as usize, joined.ptr as usize + row);
    assert_eq!(right.bytes, 5 * row);
    assert!(
        input
            .check_planes(3, embedding, target, plane(9, 5)?, residual)
            .is_err()
    );
    assert!(
        input
            .check_planes(3, embedding, target, joined, plane(6, 2)?)
            .is_err()
    );
    let mut wrong = cfg.clone();
    wrong.hidden *= 2;
    assert!(InputWeights::new(weights, &wrong).is_err());
    Ok(())
}
