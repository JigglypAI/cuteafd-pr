"""GC evidence boundary for grouped seeding, independent of private offline assembly.

The CLI reports readiness only. A grouped seed runner must call
dispatch_grouped_seed at each actual submission, after waiting for admission.
Neither a successful preview nor an earlier submission authorizes another.
"""
from .placement_groups import preflight


def check_seed_gc(policy_path, policy_sha256, attempt, report_paths):
    raw = policy_path.read_bytes()
    if preflight.digest(raw) != policy_sha256:
        raise ValueError("policy differs from the reviewed SHA256")
    policy = preflight.load(raw)
    reports = [preflight.load(path.read_bytes()) for path in report_paths]
    for report in reports:
        if not isinstance(report, dict) or report.get("offline") or report.get("recorded"):
            raise ValueError("expected live fleet observations")
    preflight.verify(policy, attempt, reports)
    return dict(action="check-seed-gc", gc_ready=True, attempt=attempt, policy_sha256=policy_sha256,
                hosts=sorted(policy), oldest_started=min(report["started"] for report in reports))


def dispatch_grouped_seed(policy_path, policy_sha256, attempt, report_paths, *, submit):
    """Reopen all evidence immediately before a synchronous grouped submission.

    Pass the operation itself, including any store creation, as a zero-argument
    callable. Never queue a verified result for delayed execution. The caller
    is responsible for the other cutover prerequisites and any retry.
    """
    check_seed_gc(policy_path, policy_sha256, attempt, report_paths)
    return submit()
