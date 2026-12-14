//! A Spark rank's reply-reference direction table (RFC #573 R3 section 2, R5 section 6).
//!
//! At startup, after its EXL3 down weights are resident, the rank derives for every served
//! layer `l` and expert `e` the canonical BF16 direction
//! `q_r = bf16(normalize(2^k * W_r (2^-k * m_h[U_r])))` from the package's sidecar mean
//! `m_h`, where `W_r` is the rank's exact down map (rank or grouped K16/N16, the production
//! `down_in -> down -> down_out` chain) and `k` puts `max|x|` in `[1, 2)` for the F16
//! rotation. The table `[layers][256][8192]` BF16 is uploaded once for the referenced writer
//! and copied into a REMOTE_READ arena the coordinator reads once.
//!
//! The weights-only fallback (`svd`) is not bound in this build: a sidecar expert below
//! `min_rows`, or a degenerate rank mean, refuses startup rather than sending against a
//! direction the design does not define.
use super::{ergo::{down_planes, sub, widths}, Exl3Weights};
use crate::shared::memory::{DeviceAllocation, LoadStream, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_core::ErgoSparkExl3Mode;
use cuteafd_core::reply_ref::{direction, prescale_exponent, scale_pow2};
use cuteafd_ffi::{
    ergo::{exl3_down_workspace, Exl3Down, Exl3DownBatch, EXPERTS, HIDDEN},
    programs::Programs,
    NativeLibrary,
};
use cuteafd_loader::families::ergo::reply_ref::{LayerMeans, Sidecar};
use sha2::{Digest, Sha256};

/// H128 units: one EXL3 rotation block per unit (`UnitRule::Rotated`).
pub(crate) const UNIT_COLUMNS: usize = 128;

/// One layer's prescaled down inputs, packed per expert at a fixed `stride`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LayerInputs {
    pub stride: usize,
    pub widths: Vec<usize>,
    pub exponents: Vec<i32>,
    pub x: Vec<f32>,
}

/// Cuts and prescales every expert's `m_h[U_r]` for one layer. `units` is the rank's unit
/// map (`None`: the rank owns every column). Refuses an expert below `min_rows`.
pub(crate) fn layer_inputs(
    means: &LayerMeans,
    units: Option<&[Vec<usize>]>,
    min_rows: u32,
    stride: usize,
) -> Result<LayerInputs> {
    let sparse = means.sparse(min_rows);
    ensure!(
        sparse.is_empty(),
        "SPARK_REPLY_TRANSFORM=mean: experts {sparse:?} have fewer than {min_rows} calibrated rows and need the \
         weights-only fallback, which this build does not bind"
    );
    ensure!(units.is_none_or(|u| u.len() == means.experts), "reply-ref unit map differs from the expert inventory");
    let mut out = LayerInputs { stride, widths: Vec::new(), exponents: Vec::new(), x: vec![0.0; means.experts * stride] };
    for expert in 0..means.experts {
        let mut x = means.rank_input(expert, units.map(|u| u[expert].as_slice()), UNIT_COLUMNS)?;
        ensure!(x.len() <= stride, "reply-ref rank width {} exceeds the staging stride {stride}", x.len());
        let k = prescale_exponent(&x);
        scale_pow2(&mut x, -k);
        out.x[expert * stride..expert * stride + x.len()].copy_from_slice(&x);
        out.widths.push(x.len());
        out.exponents.push(k);
    }
    Ok(out)
}

/// Undoes each expert's prescale on the down outputs `[experts][hidden]` and writes the
/// canonical directions into `table` (`[experts][hidden]` BF16 bits). Refuses a degenerate
/// rank mean.
pub(crate) fn finish_layer(layer: usize, outputs: &mut [f32], exponents: &[i32], table: &mut [u16]) -> Result<()> {
    let experts = exponents.len();
    ensure!(experts > 0 && outputs.len() % experts == 0 && table.len() == outputs.len(), "reply-ref layer extents differ");
    let hidden = outputs.len() / experts;
    for (expert, (m, q)) in outputs.chunks_exact_mut(hidden).zip(table.chunks_exact_mut(hidden)).enumerate() {
        scale_pow2(m, exponents[expert]);
        let direction = direction(m).ok_or_else(|| anyhow::anyhow!(
            "SPARK_REPLY_TRANSFORM=mean: layer {layer} expert {expert} has a degenerate rank mean and needs the \
             weights-only fallback, which this build does not bind"))?;
        q.copy_from_slice(&direction);
    }
    Ok(())
}

/// A rank's derived directions: `[layers][256][8192]` BF16 on the device (`reply-ref/q`,
/// the referenced writer's operand). [`derive`] also writes the same bytes into the caller's
/// host buffer (the coordinator's one-shot REMOTE_READ arena).
pub(crate) struct DirectionTable<'a> {
    pub device: DeviceAllocation<'a>,
    /// Served routed layer ids, in table order.
    pub layers: Vec<usize>,
    /// Each layer's unit-ownership fingerprint, from its resident layout.
    pub fingerprints: Vec<String>,
    pub sha256: String,
}

impl DirectionTable<'_> {
    pub(crate) const LAYER_BYTES: usize = EXPERTS * HIDDEN * 2;

    /// The `[256][8192]` BF16 directions of table layer `index`.
    pub(crate) fn layer(&self, index: usize) -> Result<cuteafd_ffi::CuteafdDeviceBuffer> {
        ensure!(index < self.layers.len(), "reply-ref table has no layer index {index}");
        sub(self.device.buffer, index * Self::LAYER_BYTES, Self::LAYER_BYTES)
    }
}

/// Derives every resident layer's directions with the rank's own down programs. Runs once at
/// startup, after the weights are resident and before any request; synchronous.
pub(crate) fn derive<'a>(
    programs: &'a Programs<'a>,
    library: &'a NativeLibrary,
    weights: &[Exl3Weights<'a>],
    sidecar: &Sidecar,
    world: usize,
    host: &mut [u8],
) -> Result<DirectionTable<'a>> {
    ensure!(!weights.is_empty(), "reply-ref derivation needs resident layers");
    ensure!(host.len() == weights.len() * DirectionTable::LAYER_BYTES, "reply-ref host table extent differs");
    let grouped = weights[0].layout.ergo_spark_grouped;
    ensure!(weights.iter().all(|w| w.layout.world == world && w.layout.ergo_spark_grouped == grouped),
        "reply-ref resident layers disagree on the Spark world or down layout");
    let mode = if grouped { ErgoSparkExl3Mode::Grouped } else { ErgoSparkExl3Mode::Rank };
    let widths = widths(world)?;
    let stride = *widths.last().context("Ergo rank widths empty")?;
    let downs = widths.iter().map(|&w| Exl3Down::load(programs, w, mode)).collect::<Result<Vec<_>>>()?;
    let (offsets, scratch_bytes) = exl3_down_workspace(&widths, 1)?;
    let derive_tag = Tag::workspace("reply-ref/derive");
    let scratch = DeviceAllocation::new(library, scratch_bytes, derive_tag)?;
    let x = DeviceAllocation::new(library, EXPERTS * stride * 4, derive_tag)?;
    let out = DeviceAllocation::new(library, EXPERTS * HIDDEN * 4, derive_tag)?;
    let stream = LoadStream { library, raw: library.cuda_stream_create()? };
    let cta_limit = library.sm_count()?.checked_mul(4).context("Ergo CTA limit overflow")?;
    let extents = cuteafd_ffi::ergo::exl3_down_scratch_extents(stride, 1)?;
    let region = |i: usize| sub(scratch.buffer, offsets[i], extents[i]);
    let min_rows = sidecar.entry().min_rows;
    let mut layers = Vec::with_capacity(weights.len());
    let mut fingerprints = Vec::with_capacity(weights.len());
    let mut outputs = vec![0f32; EXPERTS * HIDDEN];
    let mut table = vec![0u16; EXPERTS * HIDDEN];
    for (index, resident) in weights.iter().enumerate() {
        let cuteafd_loader::V41Exl3Layer::Backbone(layer) = resident.layout.layer else {
            anyhow::bail!("reply-ref derivation covers routed backbone layers only");
        };
        let planes = down_planes(resident, mode)?;
        // A compact layout carries its unit map; an even split owns one contiguous column slice.
        let layout = &resident.layout;
        let contiguous;
        let (units, fingerprint) = match &layout.unit_map {
            Some(map) => (map.experts.as_slice(), map.fingerprint()),
            None => {
                ensure!(layout.intermediate_start % UNIT_COLUMNS == 0 && layout.intermediate % UNIT_COLUMNS == 0,
                    "reply-ref contiguous slice is not H128-aligned");
                let first = layout.intermediate_start / UNIT_COLUMNS;
                contiguous = vec![(first..first + layout.intermediate / UNIT_COLUMNS).collect::<Vec<_>>(); EXPERTS];
                (contiguous.as_slice(), cuteafd_loader::families::ergo::reply_ref::contiguous_fingerprint(
                    layout.intermediate_start, layout.intermediate))
            }
        };
        let inputs = layer_inputs(&sidecar.layer(layer)?, Some(units), min_rows, stride)?;
        library.copy_h2d(x.buffer, bytemuck_f32(&inputs.x))?;
        for (expert, (planes, &width)) in planes.zip(&inputs.widths).enumerate() {
            ensure!(planes.width == width, "layer {layer} expert {expert}: unit map width {width} differs from its packed width {}", planes.width);
            let down = downs.iter().find(|d| d.width() == width).context("reply-ref down width not exported")?;
            // SAFETY: every operand is a live owner on this device; launches are ordered on one stream.
            unsafe {
                down.launch(&Exl3DownBatch {
                    rows: 1,
                    cta_limit,
                    x: sub(x.buffer, expert * stride * 4, width * 4)?,
                    down_trellis: planes.down_trellis,
                    down_suh: planes.down_suh,
                    down_svh: planes.down_svh,
                    down_rotated: region(0)?,
                    rotation_table: region(1)?,
                    down_scales: region(2)?,
                    partial: region(3)?,
                    down_accum: region(4)?,
                    output: sub(out.buffer, expert * HIDDEN * 4, HIDDEN * 4)?,
                }, stream.raw)?;
            }
        }
        // SAFETY: the stream owns every producer of `out`; the copy waits for them.
        unsafe { library.copy_d2h(bytemuck_f32_mut(&mut outputs), out.buffer, stream.raw)?; }
        finish_layer(layer, &mut outputs, &inputs.exponents, &mut table)?;
        let at = index * DirectionTable::LAYER_BYTES;
        for (dst, q) in host[at..at + DirectionTable::LAYER_BYTES].chunks_exact_mut(2).zip(&table) {
            dst.copy_from_slice(&q.to_le_bytes());
        }
        layers.push(layer);
        fingerprints.push(fingerprint);
    }
    // The upload regrows the library's pinned window to 32 MiB. Free the derivation's buffers
    // first and the window right after, so neither overlaps the other or the execution owners
    // (`ReplyRefOwners::mean_slice` charges the larger one).
    drop((stream, x, out, scratch, outputs, table));
    library.release_sync_h2d_staging()?;
    let device = DeviceAllocation::new(library, host.len(), Tag::workspace("reply-ref/q"))?;
    library.copy_h2d(device.buffer, host)?;
    library.release_sync_h2d_staging()?;
    let sha256 = Sha256::digest(&*host).iter().map(|b| format!("{b:02x}")).collect();
    tracing::info!(layers = layers.len(), bytes = host.len(), %sha256, "reply-ref directions derived");
    Ok(DirectionTable { device, layers, fingerprints, sha256 })
}

fn bytemuck_f32(values: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding or invalid bit patterns; the byte view covers the same slice.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn bytemuck_f32_mut(values: &mut [f32]) -> &mut [u8] {
    // SAFETY: as above; every byte pattern is a valid f32.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), std::mem::size_of_val(values)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn means(experts: usize, intermediate: usize) -> LayerMeans {
        LayerMeans {
            experts,
            intermediate,
            mean: (0..experts * intermediate).map(|i| ((i * 37 % 101) as f32 - 50.0) * 1e-3).collect(),
            rows: vec![100; experts],
        }
    }

    #[test]
    fn inputs_are_prescaled_into_one_to_two_and_packed_per_expert() -> Result<()> {
        let m = means(4, 512);
        let units = vec![vec![0, 2], vec![1], vec![3], vec![0, 1, 2, 3]];
        let inputs = layer_inputs(&m, Some(&units), 8, 512)?;
        assert_eq!(inputs.widths, vec![256, 128, 128, 512]);
        for expert in 0..4 {
            let x = &inputs.x[expert * 512..expert * 512 + inputs.widths[expert]];
            let top = x.iter().fold(0f32, |a, v| a.max(v.abs()));
            assert!((1.0..2.0).contains(&top));
            let mut back = x.to_vec();
            scale_pow2(&mut back, inputs.exponents[expert]);
            assert_eq!(back, m.rank_input(expert, Some(&units[expert]), UNIT_COLUMNS)?);
            assert!(inputs.x[expert * 512 + inputs.widths[expert]..(expert + 1) * 512].iter().all(|&v| v == 0.0));
        }
        let mut sparse = m.clone();
        sparse.rows[2] = 7;
        assert!(layer_inputs(&sparse, Some(&units), 8, 512).is_err());
        assert!(layer_inputs(&m, Some(&units), 8, 256).is_err(), "stride narrower than a rank width");
        Ok(())
    }

    /// No weights-only fallback is bound, so one expert below `min_rows` refuses the layer, and
    /// with it Spark startup (agy #22610 condition 1).
    #[test]
    fn one_sparse_expert_refuses_the_layer() {
        let mut m = means(4, 512);
        m.rows = vec![8; 4];
        assert!(layer_inputs(&m, None, 8, 512).is_ok(), "exactly min_rows is enough");
        for rows in [7, 0, -1] {
            m.rows[2] = rows;
            let error = layer_inputs(&m, None, 8, 512).unwrap_err().to_string();
            assert!(error.contains("experts [2] have fewer than 8 calibrated rows"), "{error}");
            assert!(error.contains("does not bind"), "{error}");
        }
    }

    /// One zero or non-finite rank mean refuses the layer and names the expert; the other
    /// experts are valid (agy #22610 condition 1).
    #[test]
    fn one_degenerate_rank_mean_refuses_the_layer() {
        let (experts, hidden) = (3, 256);
        let good: Vec<f32> = (0..experts * hidden).map(|i| (i % 17) as f32 - 8.0).collect();
        let mut table = vec![0u16; experts * hidden];
        assert!(finish_layer(5, &mut good.clone(), &[0; 3], &mut table).is_ok());
        for bad in [0.0, f32::NAN, f32::INFINITY] {
            let mut outputs = good.clone();
            outputs[hidden..2 * hidden].fill(bad);
            let error = finish_layer(5, &mut outputs, &[0; 3], &mut table).unwrap_err().to_string();
            assert!(error.contains("layer 5 expert 1 has a degenerate rank mean"), "{bad}: {error}");
            assert!(error.contains("does not bind"), "{bad}: {error}");
        }
    }

    /// A linear map applied to the prescaled input, then finished, gives the direction of the
    /// map applied to the unscaled mean: the prescale is exact and scale invariant.
    #[test]
    fn finished_directions_are_those_of_the_unscaled_mean() -> Result<()> {
        let (experts, width, hidden) = (3, 128, 256);
        let m = means(experts, width);
        let inputs = layer_inputs(&m, None, 8, width)?;
        let map = |x: &[f32]| -> Vec<f32> {
            (0..hidden).map(|h| x.iter().enumerate().map(|(i, v)| v * (((h * 7 + i * 3) % 13) as f32 - 6.0)).sum()).collect()
        };
        let mut outputs: Vec<f32> = (0..experts).flat_map(|e| map(&inputs.x[e * width..(e + 1) * width])).collect();
        let mut table = vec![0u16; experts * hidden];
        finish_layer(5, &mut outputs, &inputs.exponents, &mut table)?;
        for e in 0..experts {
            let reference = direction(&map(&m.mean[e * width..(e + 1) * width])).unwrap();
            // Power-of-two scaling is exact through the linear map, so the bits are identical.
            assert_eq!(&table[e * hidden..(e + 1) * hidden], reference.as_slice(), "expert {e}");
        }
        let mut zeros = vec![0.0; experts * hidden];
        assert!(finish_layer(5, &mut zeros, &inputs.exponents, &mut table).is_err());
        Ok(())
    }
}
