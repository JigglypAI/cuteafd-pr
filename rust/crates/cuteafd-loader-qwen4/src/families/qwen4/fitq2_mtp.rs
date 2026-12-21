//! Quantized operands of the optional, whole-rank-zero Qwen4 FITQ drafter.
//! The backbone plan must never include these records. The draft uses its own
//! expert tier distribution, independent of the target's active code pair.
use super::{Qwen4Config, resolve_routed_pair};
use crate::families::qwen4::core::mtp_expected;
use anyhow::{Context, Result, ensure};
use cuteafd_loader_io::formats::{
    dense_trellis::TrellisSide, exl3_contract::routed, exl3_storage::FITQ_Q4K6, fitq2::Kind,
};
use cuteafd_loader_placement::{
    formats::fitq2::{
        DenseProjectionStaging, ExpertTileOrder, RoutedLayerStaging, plan_dense_projection,
        plan_routed_layer_staging,
    },
    plan::checkpoint::CheckpointView,
};

/// Source descriptors for the native trellis and expert stagers. Exact norms,
/// routers and hyper-connections are separate operands.
#[derive(Debug)]
pub struct MtpQuantized {
    pub dense: Vec<DenseProjectionStaging>,
    pub routed: RoutedLayerStaging,
    pub routed_pair: [usize; 2],
}

impl MtpQuantized {
    pub fn plan(view: &CheckpointView, cfg: &Qwen4Config, order: ExpertTileOrder) -> Result<Self> {
        ensure!(cfg.mtp_layers == 1, "Qwen4 FITQ requires one MTP layer");
        let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
        let mut expected = mtp_expected(cfg);
        let mut dense = Vec::with_capacity(expected.len());
        for (name, record) in &manifest.records {
            if !name.starts_with("mtp.") || !matches!(record.kind, Kind::Linear { .. }) {
                continue;
            }
            if routed(name) {
                ensure!(
                    name.starts_with("mtp.layers.0.mlp.experts."),
                    "{name}: unexpected MTP expert"
                );
                continue;
            }
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            let shape = expected
                .remove(&format!("{stem}.weight"))
                .with_context(|| format!("{name}: unexpected or duplicate MTP projection"))?;
            let plan = plan_dense_projection(manifest, name, TrellisSide::Output, 0, 1, None)?;
            ensure!(
                plan.marker != 8,
                "{name}: core_code=plain8 is unsupported for native Qwen4 FITQ MTP, which requires fq6"
            );
            ensure!(
                plan.marker as usize == FITQ_Q4K6 && plan.global_shape == shape.as_slice(),
                "{name}: Qwen4 FITQ MTP requires fq6 {shape:?}"
            );
            dense.push(plan);
        }
        if let Some(name) = expected.keys().next() {
            anyhow::bail!(
                "{name}: missing fq6 MTP projection (legacy BF16 drafters are unsupported)"
            );
        }
        let routed =
            plan_routed_layer_staging(view, "mtp.layers.0.mlp", 1, 0, false, false, order)?;
        ensure!(
            routed.gated
                && routed.experts == cfg.experts
                && routed.hidden == cfg.hidden
                && routed.global_intermediate == cfg.moe_intermediate,
            "Qwen4 FITQ MTP routed geometry differs from the configured gated expert bank"
        );
        let routed_pair = resolve_routed_pair(
            &routed
                .projections
                .iter()
                .map(|p| p.marker as usize)
                .collect(),
        )?;
        routed.verify_accounting()?;
        Ok(Self {
            dense,
            routed,
            routed_pair,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::qwen4::fitq2::{
        QWEN4_FITQ2_3BPW_PAIR, test_fixture::qwen4_moe_fitq2_config,
    };
    use cuteafd_loader_io::formats::fitq2::fixture::{
        FixtureLinearSpec, generate_sparse_checkpoint,
    };
    use cuteafd_loader_placement::{
        formats::fitq2::{plan_dense_staging, plan_routed_staging},
        plan::checkpoint::CoreView,
    };

    #[test]
    fn fitq2_bundled_mtp_stages_fq6_and_mixed_experts_only_when_selected() -> Result<()> {
        let cfg = Qwen4Config::from_moe_hf(&qwen4_moe_fitq2_config())?;
        let layer = cfg.layers as i64;
        let mut linears = Vec::new();
        let mut add = |record_name: String, shape: [usize; 2], code: &str| {
            linears.push(FixtureLinearSpec {
                record_name,
                layer,
                shape,
                code: code.into(),
                shard: 0,
                role: "linear".into(),
                sign_in: format!("signs.{}", shape[1]),
            });
        };
        for (name, shape) in mtp_expected(&cfg) {
            add(name, [shape[0], shape[1]], "fq6");
        }
        for expert in 0..cfg.experts {
            let code = ["fq2p5", "fq3p5"][expert % 2];
            for proj in ["gate", "up", "down"] {
                let mut shape = [cfg.moe_intermediate, cfg.hidden];
                if proj == "down" {
                    shape.reverse();
                }
                add(
                    format!("mtp.layers.0.mlp.experts.{expert}.{proj}_proj.weight"),
                    shape,
                    code,
                );
            }
        }
        let signs = [
            ("signs.2048", 2048, layer, 0),
            ("signs.4096", 4096, layer, 0),
            ("signs.512", 512, layer, 0),
        ];
        let dir = tempfile::tempdir()?;
        let order = ExpertTileOrder::InputMajor;
        for code in ["fq6", "plain8", "BF16"] {
            let fc = "mtp.fc_hidden.weight";
            let mut exact = Vec::new();
            if code == "plain8" {
                linears
                    .iter_mut()
                    .find(|p| p.record_name == fc)
                    .unwrap()
                    .code = code.into();
            } else if code == "BF16" {
                linears.retain(|p| p.record_name != fc);
                exact.push((
                    fc,
                    "BF16",
                    vec![cfg.hidden, cfg.hidden],
                    layer,
                    "fc_hidden",
                    0,
                ));
            }
            generate_sparse_checkpoint(dir.path(), 1, cfg.layers, None, &signs, &linears, &exact);
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            assert!(plan_dense_staging(&view, &Default::default(), 0, 1, |_| None)?.is_empty());
            assert!(plan_routed_staging(&view, 1, 0, false, false, order)?.is_empty());
            let plan = MtpQuantized::plan(&view, &cfg, order);
            if code != "fq6" {
                let message = plan.unwrap_err().to_string();
                assert!(message.contains(fc) && message.contains(code), "{message}");
            } else {
                let plan = plan?;
                assert_eq!(plan.dense.len(), 10);
                assert_eq!(plan.routed_pair, QWEN4_FITQ2_3BPW_PAIR);
                assert_eq!(plan.routed.projections.len(), 3 * cfg.experts);
            }
        }
        Ok(())
    }
}
