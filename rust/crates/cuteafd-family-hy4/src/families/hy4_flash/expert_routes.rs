use anyhow::Result;

/// One decision per graph key across all ranks. Never use the m80 twin
/// for a rung containing any canonical m1/m16/m128 selection. In particular
/// a 96-row rung must keep 65..80 on exact m80 and 81..96 on exact m128.
#[derive(Clone, Copy, Default)]
pub(super) struct LiveExperts(u128);

impl LiveExperts {
    pub(super) fn plan(
        width: usize,
        mut available: impl FnMut(usize) -> Result<bool>,
    ) -> Result<Self> {
        let mut result = Self::default();
        let mut first = 1;
        for bucket in super::super::hy4_common::live::ladder(width) {
            if bucket > 80 {
                break;
            }
            let mut fold = first > 1;
            for n in first..=bucket {
                fold &= available(n)?;
            }
            if fold {
                result.0 |= 1u128 << bucket;
            }
            first = bucket + 1;
        }
        Ok(result)
    }

    pub(super) fn folds(self, bucket: usize) -> bool {
        bucket <= 80 && self.0 & (1u128 << bucket) != 0
    }
}

#[test]
fn a_missing_width_keeps_its_entire_graph_key_exact() -> Result<()> {
    let plan = LiveExperts::plan(64, |rows| Ok(rows != 17))?;
    assert!(!plan.folds(1));
    assert!(plan.folds(16));
    assert!(!plan.folds(32));
    assert!(plan.folds(48));
    assert!(plan.folds(64));
    assert!(!plan.folds(96));
    assert!(!plan.folds(128));
    assert!(!LiveExperts::default().folds(64));
    Ok(())
}

#[test]
fn one_ineligible_rank_keeps_all_local_experts_exact() -> Result<()> {
    for rank_support in [[true, false], [false, true], [false, false]] {
        let plan = LiveExperts::plan(64, |_| Ok(rank_support.into_iter().all(|ok| ok)))?;
        assert!((1..=64).all(|rows| !plan.folds(rows)));
    }
    Ok(())
}
