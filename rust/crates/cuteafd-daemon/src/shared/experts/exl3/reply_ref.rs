//! A Spark rank's reply-reference direction table (RFC #573 R3 section 2, R5 section 6).
//!
//! At startup, after its EXL3 down weights are resident, the rank derives for every served
//! layer `l` and expert `e` the canonical BF16 direction
//! `q_r = bf16(normalize(2^k * W_r (2^-k * m_h[U_r])))` from the package's sidecar mean
//! `m_h`, where `W_r` is the rank's exact down map (`ergo_exl3_down_{width}`, the production
//! `down_in -> down -> down_out` chain) and `k` puts `max|x|` in `[1, 2)` for the F16
//! rotation. The table `[layers][256][8192]` BF16 is uploaded once for the referenced writer
//! and copied into a REMOTE_READ arena the coordinator reads once.
//!
//! The weights-only fallback (`svd`) is not bound in this build: a sidecar expert below
//! `min_rows`, or a degenerate rank mean, refuses startup rather than sending against a
//! direction the design does not define.
use anyhow::{ensure, Result};
use cuteafd_core::reply_ref::{direction, prescale_exponent, scale_pow2};
use cuteafd_loader::families::ergo::reply_ref::LayerMeans;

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
