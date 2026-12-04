//! Startup-only physical deltas. These are diagnostic observations, not fit
//! inputs or additional ledger rows. A raw CUDA delta can include driver
//! state, other processes and asynchronous work; never turn its unexplained
//! remainder into a named allocation or a reserve.
use anyhow::Result;
use crate::shared::inventory::InitializedDevices;
use cuteafd_ffi::memory_ledger::{self, Granularity, Snapshot, Space};
use serde::Serialize;
use std::collections::BTreeMap;

type Owners = BTreeMap<&'static str, usize>;

/// A subphase is contained within an outer startup phase (not additive).
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(tag = "site", rename_all = "snake_case")]
pub(super) enum Site {
    SparkTransport,
    TargetWeights { rank: usize },
    TargetExecution { rank: usize },
    DraftExecution { rank: usize },
    ResidentExperts,
    PairPeerExchange,
    SparkExecutor,
    RetainedPrefix,
    RetainedSlabAdmission,
    SelectorAndRequestSetup,
    TargetVocabularyHandle,
    DraftVocabularyHandle,
}

impl Site {
    fn subphase(self) -> bool {
        matches!(
            self,
            Self::TargetVocabularyHandle | Self::DraftVocabularyHandle
        )
    }
}

#[derive(Clone, Debug, Serialize)]
struct Raw {
    free: usize,
    total: usize,
    used: usize,
}

impl Raw {
    fn new(free: usize, total: usize) -> Option<Self> {
        (total > 0).then_some(())?;
        Some(Self {
            free,
            total,
            used: total.checked_sub(free)?,
        })
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
struct Tails {
    independent: usize,
    pooled_small: usize,
}

fn tails(g: Granularity) -> Option<Tails> {
    // Match the ledger's shared small backing (one rounding per device, not
    // one per small request). These are ledger-derived, not measured deltas.
    let pooled_small = g.pooled_small_tail();
    Some(Tails {
        independent: g.tail.checked_sub(pooled_small)?,
        pooled_small,
    })
}

fn tagged(s: &Snapshot, space: Space, device: i32) -> Owners {
    let mut owners = Owners::new();
    for row in s
        .rows
        .iter()
        .filter(|r| r.key.space == space && r.key.device == device)
    {
        *owners.entry(row.key.tag.owner).or_default() += row.bytes;
    }
    owners
}

#[derive(Clone, Debug, Serialize)]
struct DeviceSample {
    device: i32,
    raw: Option<Raw>,
    query_error: Option<String>,
    tracked: usize,
    device_by_owner: Owners,
    managed_by_owner: Owners,
    tails: Option<Tails>,
    // Existing measured unclaimed owners (currently retained host mapping).
    // They are already inside raw usage, never additionally charged here.
    measured_unclaimed: Owners,
}

impl DeviceSample {
    fn from_snapshot(device: i32, s: &Snapshot, sample: Result<(usize, usize)>) -> Self {
        let (raw, query_error) = match sample {
            Ok((free, total)) => match Raw::new(free, total) {
                Some(raw) => (Some(raw), None),
                None => (None, Some("invalid free/total".into())),
            },
            Err(error) => (None, Some(error.to_string())),
        };
        Self {
            device,
            raw,
            query_error,
            tracked: s.total(Space::Device, device) + s.total(Space::Managed, device),
            device_by_owner: tagged(s, Space::Device, device),
            managed_by_owner: tagged(s, Space::Managed, device),
            tails: tails(
                s.granularity
                    .get(&(Space::Device, device))
                    .copied()
                    .unwrap_or_default(),
            ),
            measured_unclaimed: s.by_unclaimed(Space::Device, device),
        }
    }
}

/// The same global host census is recorded once per phase, never once per rank.
#[derive(Clone, Debug, Serialize)]
pub(super) struct PhaseSample {
    ranks: Vec<DeviceSample>,
    pinned_by_owner: Owners,
    registered_host_by_owner: Owners,
}

impl PhaseSample {
    fn from_snapshot(
        s: &Snapshot,
        devices: impl IntoIterator<Item = (i32, Result<(usize, usize)>)>,
    ) -> Self {
        Self {
            ranks: devices
                .into_iter()
                .map(|(id, result)| DeviceSample::from_snapshot(id, s, result))
                .collect(),
            pinned_by_owner: tagged(s, Space::Pinned, -1),
            registered_host_by_owner: tagged(s, Space::Host, -1),
        }
    }

    /// Missing/wrong-device witnesses are unknown observations. The witness
    /// refuses to select or restore an ordinal outside successful PreWeight
    /// inventory; no drain, lazy allocation, or new context is authorized.
    pub(super) fn capture(initialized: &InitializedDevices, devices: &[i32]) -> Self {
        let ledger = memory_ledger::snapshot();
        let samples = devices.iter().map(|&id| (id, initialized.physical_sample(id)));
        Self::from_snapshot(&ledger, samples)
    }
}

fn differences(before: &Owners, after: &Owners) -> BTreeMap<&'static str, i128> {
    let mut changed = BTreeMap::new();
    for &owner in before.keys().chain(after.keys()) {
        let delta = after.get(owner).copied().unwrap_or(0) as i128
            - before.get(owner).copied().unwrap_or(0) as i128;
        if delta != 0 {
            changed.insert(owner, delta);
        }
    }
    changed
}

#[derive(Debug, Serialize)]
struct DeviceDelta {
    device: i32,
    physical_used_delta: Option<i128>,
    tracked_delta: i128,
    device_owner_deltas: BTreeMap<&'static str, i128>,
    managed_owner_deltas: BTreeMap<&'static str, i128>,
    independent_tail_delta: Option<i128>,
    pooled_small_tail_delta: Option<i128>,
    measured_unclaimed_deltas: BTreeMap<&'static str, i128>,
    /// Not an owner: may be driver/module/BLAS/mapping/other-process growth.
    /// Never subtract a calibrated BLAS charge or forecast mapping here.
    unknown_untracked_delta: Option<i128>,
}

fn device_delta(before: &DeviceSample, after: &DeviceSample) -> DeviceDelta {
    let physical_used_delta = match (&before.raw, &after.raw) {
        (Some(a), Some(b)) if a.total == b.total => Some(b.used as i128 - a.used as i128),
        _ => None,
    };
    let tracked_delta = after.tracked as i128 - before.tracked as i128;
    let (independent_tail_delta, pooled_small_tail_delta) = match (before.tails, after.tails) {
        (Some(a), Some(b)) => (
            Some(b.independent as i128 - a.independent as i128),
            Some(b.pooled_small as i128 - a.pooled_small as i128),
        ),
        _ => (None, None),
    };
    let measured_unclaimed_deltas =
        differences(&before.measured_unclaimed, &after.measured_unclaimed);
    let unknown_untracked_delta = physical_used_delta
        .zip(independent_tail_delta)
        .zip(pooled_small_tail_delta)
        .map(|((used, independent), pooled)| {
            used - tracked_delta
                - independent
                - pooled
                - measured_unclaimed_deltas.values().sum::<i128>()
        });
    DeviceDelta {
        device: after.device,
        physical_used_delta,
        tracked_delta,
        device_owner_deltas: differences(&before.device_by_owner, &after.device_by_owner),
        managed_owner_deltas: differences(&before.managed_by_owner, &after.managed_by_owner),
        independent_tail_delta,
        pooled_small_tail_delta,
        measured_unclaimed_deltas,
        unknown_untracked_delta,
    }
}

pub(super) fn emit(site: Site, before: &PhaseSample, after: &PhaseSample, succeeded: bool) {
    // Do not pair mismatched ranks or invent zeros for unavailable samples.
    let deltas: Vec<_> = after
        .ranks
        .iter()
        .filter_map(|b| {
            before
                .ranks
                .iter()
                .find(|a| a.device == b.device)
                .map(|a| device_delta(a, b))
        })
        .collect();
    tracing::info!(target: "cuteafd::memory", receipt = %serde_json::json!({
        "phase": site, "nested_non_additive": site.subphase(), "succeeded": succeeded,
        "before": before, "after": after, "deltas": deltas,
        "pinned_owner_deltas": differences(&before.pinned_by_owner, &after.pinned_by_owner),
        "registered_host_owner_deltas": differences(&before.registered_host_by_owner, &after.registered_host_by_owner),
        "physical_scope": "raw CUDA used delta across the named operation, not a new ledger owner",
        "unknown_policy": "no forecast or calibrated allowance subtracted; noncache mapping/opaque handle cost remains phase-scoped",
    }), "ERNIE startup physical attribution");
}

/// Reuse the already admitted preweight sample and ledger. On RTX the shared
/// inventory's free/total is its effective admission sample (observer or
/// logical cap may differ from physical); unequal totals across the first phase
/// remain incomparable, not corrected by guesswork. Live witness must run
/// without an external CUDA observer or logical cap. Module bytes use the
/// existing measured window, not a second sample.
pub(super) fn preweight(inventory: &crate::shared::inventory::RuntimeInventory, ledger: &Snapshot) {
    let samples = inventory.gpus.iter().map(|g| {
        (
            g.device,
            Ok((g.free_bytes as usize, g.total_bytes as usize)),
        )
    });
    let snapshot = PhaseSample::from_snapshot(ledger, samples);
    tracing::info!(target: "cuteafd::memory", receipt = %serde_json::json!({
        "phase": "preweight", "sample": snapshot,
        "module_bytes": inventory.gpus.iter().map(|g| (g.device, g.module_bytes)).collect::<BTreeMap<_,_>>(),
        "source": "existing RuntimeInventory effective PreWeight and same-boundary ledger; compare only when physical total agrees",
    }), "ERNIE startup physical attribution baseline");
}

pub(super) fn observe<T>(
    initialized: &InitializedDevices,
    devices: &[i32],
    site: Site,
    work: impl FnOnce() -> Result<T>,
) -> Result<T> {
    observe_capture(initialized, devices, site, work).map(|(value, _)| value)
}

pub(super) fn observe_capture<T>(
    initialized: &InitializedDevices,
    devices: &[i32],
    site: Site,
    work: impl FnOnce() -> Result<T>,
) -> Result<(T, PhaseSample)> {
    let before = PhaseSample::capture(initialized, devices);
    let result = work();
    // After an allocation error CUDA may no longer be live. Preserve the
    // original Err without sampling/creating a context during unwind.
    match result {
        Ok(value) => {
            let after = PhaseSample::capture(initialized, devices);
            emit(site, &before, &after, true);
            Ok((value, after))
        }
        Err(error) => {
            tracing::warn!(target: "cuteafd::memory", receipt = %serde_json::json!({
                "phase": site, "nested_non_additive": site.subphase(), "succeeded": false,
                "before": before, "after": null, "deltas": null,
                "unknown_policy": "failed phase not sampled after error",
            }), "ERNIE startup physical attribution incomplete");
            Err(error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Arithmetic fixtures only; not hardware measurements, no native loader.
    fn sample(used: Option<usize>, tracked: usize, tail: Tails, map: usize) -> DeviceSample {
        DeviceSample {
            device: 1,
            raw: used.map(|used| Raw::new(100_000_000 - used, 100_000_000).unwrap()),
            query_error: used.is_none().then(|| "unavailable".into()),
            tracked,
            device_by_owner: Owners::from([("transport/peer", tracked)]),
            managed_by_owner: Owners::new(),
            tails: Some(tail),
            measured_unclaimed: Owners::from([("pinned host mapping: 128 chunks", map)]),
        }
    }

    #[test]
    fn independent_and_pooled_are_subtracted_once() {
        let before = sample(
            Some(1000),
            800,
            Tails {
                independent: 10,
                pooled_small: 20,
            },
            0,
        );
        let after = sample(
            Some(2000),
            1000,
            Tails {
                independent: 110,
                pooled_small: 0,
            },
            500,
        );
        let delta = device_delta(&before, &after);
        assert_eq!(delta.physical_used_delta, Some(1000));
        assert_eq!(delta.tracked_delta, 200);
        assert_eq!(delta.independent_tail_delta, Some(100));
        assert_eq!(delta.pooled_small_tail_delta, Some(-20));
        assert_eq!(delta.unknown_untracked_delta, Some(220));
        assert_eq!(
            delta.measured_unclaimed_deltas["pinned host mapping: 128 chunks"],
            500
        );
        assert_eq!(delta.device_owner_deltas["transport/peer"], 200);
        assert_eq!(
            device_delta(&after, &before).unknown_untracked_delta,
            Some(-220)
        );
    }

    #[test]
    fn missing_or_changed_physical_census_is_unknown() {
        let before = sample(
            None,
            0,
            Tails {
                independent: 0,
                pooled_small: 0,
            },
            0,
        );
        let after = sample(
            Some(2000),
            1000,
            Tails {
                independent: 110,
                pooled_small: 0,
            },
            0,
        );
        assert_eq!(device_delta(&before, &after).unknown_untracked_delta, None);
        let mut changed = after.clone();
        changed.raw.as_mut().unwrap().total += 1;
        assert_eq!(device_delta(&after, &changed).physical_used_delta, None);
        changed = after.clone();
        changed.tails = None;
        assert_eq!(device_delta(&after, &changed).unknown_untracked_delta, None);
    }

    #[test]
    fn observed_four_ready_does_not_subtract_calibrated_blas() {
        // #4717 four r0, actual Ready witness. It observed a conditional
        // 4 MiB residual only after subtracting an *unmeasured* BLAS forecast.
        // This diagnostic preserves the entire remaining physical delta.
        let total = 101_970_345_984;
        let mut before = sample(
            None,
            0,
            Tails {
                independent: 0,
                pooled_small: 0,
            },
            0,
        );
        before.raw = Raw::new(total - 687_079_424, total);
        let mut after = sample(
            None,
            101_009_667_920,
            Tails {
                independent: 31_533_296,
                pooled_small: 1_679_296,
            },
            67_108_864,
        );
        after.raw = Raw::new(total - 101_870_469_120, total);
        let delta = device_delta(&before, &after);
        assert_eq!(delta.unknown_untracked_delta, Some(73_400_320));
        assert_eq!(
            delta.unknown_untracked_delta.unwrap() - 69_206_016,
            4_194_304
        );
    }

    #[test]
    fn ernie_attribution_witness_never_queries_unmeasured_device_or_restore() -> Result<()> {
        use crate::shared::inventory::RuntimeInventory;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use std::sync::Arc;

        // CPU-only private native ABI fixture, not a hardware memory reference.
        let fixture = Fixture::build_for_tests()?;
        let library = Arc::new(fixture.load()?);
        for device in [0, 1, 2] {
            fixture.configure_memory(&library, device, 96 << 30)?;
        }
        library.cuda_set_device(0)?;
        let (inventory, initialized) =
            RuntimeInventory::measure_preweight_initialized(&library, &[0, 1], |_| Ok(()))?;
        assert_eq!(inventory.gpus.iter().map(|s| s.device).collect::<Vec<_>>(), [0, 1]);
        let before = fixture.memory_queries(&library)?;
        assert!(PhaseSample::capture(&initialized, &[1]).ranks[0].raw.is_some());
        assert_eq!(library.cuda_get_device()?, 0);
        let after = fixture.memory_queries(&library)?;
        assert!(after > before);

        // A configured but unmeasured destination is not an initialized
        // witness. The error is reported as unknown, before any native query.
        let denied = PhaseSample::capture(&initialized, &[2]);
        assert!(denied.ranks[0].raw.is_none());
        assert!(denied.ranks[0].query_error.as_ref().unwrap().contains("no successful preweight"));
        assert_eq!(fixture.memory_queries(&library)?, after);
        assert_eq!(library.cuda_get_device()?, 0);

        // Likewise never switch away and attempt restoring an unwitnessed
        // current device. Explicitly change only this hermetic fixture here.
        library.cuda_set_device(2)?;
        let denied = PhaseSample::capture(&initialized, &[0]);
        assert!(denied.ranks[0].raw.is_none());
        assert!(denied.ranks[0].query_error.as_ref().unwrap().contains("cannot restore device 2"));
        assert_eq!(fixture.memory_queries(&library)?, after);
        assert_eq!(library.cuda_get_device()?, 2);
        library.cuda_set_device(0)?;
        Ok(())
    }

    #[test]
    fn staged_mapping_admission_is_outer_and_owner_delta_is_not_double_counted() {
        assert!(!Site::RetainedSlabAdmission.subphase());
        assert!(!Site::RetainedPrefix.subphase());
        assert!(Site::TargetVocabularyHandle.subphase());
        // #5646 max Context r0, actual observer-excluded Ready and preweight
        // figures. Test only the arithmetic (same effective total), not a raw
        // CUDA witness or attribution to a particular opaque handle.
        let total = 101_396_774_912;
        let mut before = sample(None, 0, Tails { independent: 0, pooled_small: 0 }, 0);
        before.raw = Raw::new(total - 699_006_976, total);
        let mut after = sample(None, 100_147_426_176,
            Tails { independent: 23_521_200, pooled_small: 1_615_056 }, 0);
        after.raw = Raw::new(total - 100_999_495_680, total);
        after.measured_unclaimed = Owners::from([("pinned host mapping: 110 chunks", 56_623_104)]);
        let delta = device_delta(&before, &after);
        assert_eq!(delta.unknown_untracked_delta, Some(71_303_168));
        assert_eq!(delta.measured_unclaimed_deltas["pinned host mapping: 110 chunks"], 56_623_104);
        assert_eq!(delta.unknown_untracked_delta.unwrap() - 69_206_016, 2_097_152);
    }

    #[test]
    fn pooled_tail_and_signed_retired_owner() {
        let g = Granularity {
            tail: 3 * 1024 * 1024,
            large_requests: 2,
            small_bytes: 1024 * 1024,
        };
        let t = tails(g).unwrap();
        assert_eq!(t.pooled_small, 1024 * 1024);
        assert_eq!(t.independent, 2 * 1024 * 1024);
        assert!(tails(Granularity { tail: 1, ..g }).is_none());
        let retired = differences(&Owners::from([("transport/egress", 99)]), &Owners::new());
        assert_eq!(retired["transport/egress"], -99);
    }
}
