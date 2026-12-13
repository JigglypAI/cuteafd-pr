"""Exercise the private reuse planner and fleet guard with a CPU-only submitter."""
import pytest

from scripts.lib.placement_groups import preflight, store
from scripts.lib.placement_seed import dispatch_rebuilds
from scripts.tests.test_kernel_records import generic_job
from scripts.tests.test_placement_groups import _produce, pair
from scripts.tests.test_placement_seed_preflight import fleet, seed_inputs


@pytest.fixture
def mixed(tmp_path, pair):
    _, workers = pair
    groups = _produce(tmp_path, workers)
    pins = {g.job.identity(): g.receipt_xxh128 for g in groups}
    for index, job in enumerate(list(workers)[1:]):
        (tmp_path / "placement-groups" / job.owner / job.identity()).rename(tmp_path / f"away-{index}")
    return tmp_path, workers, pins


@pytest.mark.parametrize("change", ["missing", "policy", "duplicate", "expired"])
def test_mixed_dispatch_rechecks_between_jobs_and_on_resume(mixed, seed_inputs, monkeypatch, change):
    root, workers, pins = mixed
    hit, first, last = workers
    policy, _, _, reports = seed_inputs
    target = policy if change == "policy" else reports[-1]
    original = target.read_bytes()
    calls = []

    def submit(job, *, verify):
        calls.append((job, verify))
        group = store.produce(root, job, workers.__getitem__, verify=verify)
        if job == first:
            if change == "missing":
                target.unlink()
            elif change == "policy":
                target.write_bytes(original + b"\n")
            elif change == "duplicate":
                target.write_bytes(reports[0].read_bytes())
            else:
                monkeypatch.setattr(preflight.time, "time", lambda: 1301)
        return group.receipt_xxh128

    assert store.plan_reuse(*mixed)["reusable"] == {hit.identity(): pins[hit.identity()]}
    for _ in range(2):
        with pytest.raises((FileNotFoundError, ValueError)):
            dispatch_rebuilds(*mixed, *seed_inputs, submit=submit)
        assert calls == [(first, False)]
        # Even while dispatch is blocked, a read-only preview sees the completed job.
        assert store.plan_reuse(*mixed)["counts"] == dict(build=1, reuse=2, verify=0, blocked=0)

    target.write_bytes(original)
    monkeypatch.setattr(preflight.time, "time", lambda: 1000)
    assert dispatch_rebuilds(*mixed, *seed_inputs, submit=submit) == {last.identity(): pins[last.identity()]}
    assert calls == [(first, False), (last, False)]
    assert store.plan_reuse(*mixed)["reusable"] == pins
    policy.unlink()
    assert dispatch_rebuilds(*mixed, *seed_inputs, submit=submit) == {}
    with pytest.raises(FileNotFoundError):
        dispatch_rebuilds(*mixed, *seed_inputs, verify_skips=True, submit=submit)
    assert len(calls) == 2


def test_failed_comparison_requires_evidence_again(mixed, seed_inputs):
    _, workers, pins = mixed
    first = next(iter(workers))
    del pins[first.identity()]  # Unpinned winner requires a comparison.
    calls = []

    def fail(job, *, verify):
        calls.append((job, verify))
        seed_inputs[-1][0].unlink()
        raise RuntimeError("worker unavailable")

    with pytest.raises(RuntimeError, match="worker unavailable"):
        dispatch_rebuilds(*mixed, *seed_inputs, submit=fail)
    with pytest.raises(FileNotFoundError):
        dispatch_rebuilds(*mixed, *seed_inputs, submit=fail)
    assert calls == [(first, True)]


def test_blocked_or_duplicate_groups_prevent_partial_dispatch(mixed, seed_inputs):
    root, workers, pins = mixed
    hit, first, last = workers

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected submission")

    with pytest.raises(ValueError, match="duplicate"):
        dispatch_rebuilds(root, [first, first], pins, *seed_inputs, submit=unexpected)
    pins[hit.identity()] = "0" * 32
    with pytest.raises(ValueError, match="blocked"):
        dispatch_rebuilds(root, [first, last, hit], pins, *seed_inputs, submit=unexpected)
