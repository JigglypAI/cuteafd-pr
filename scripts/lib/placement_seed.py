"""GC evidence boundary for grouped seeding, independent of private offline assembly.

The CLI reports readiness only. A grouped seed runner must call
dispatch_grouped_seed at each actual submission, after waiting for admission.
Neither a successful preview nor an earlier submission authorizes another.
"""
from functools import partial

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


def dispatch_rebuilds(root, jobs, receipts, policy_path, policy_sha256, attempt, report_paths,
                      *, submit, verify_skips=False):
    """Submit one synchronous operation per miss or required comparison.

    Call only after admission. The injected operation must immediately submit
    one job, honoring verify under the build lease, without internal retries.
    Re-enter here on retry to replan from disk. No live submitter is provided.
    """
    from .placement_groups import store

    jobs = tuple(jobs)
    reports = tuple(report_paths)
    plan = store.plan_reuse(root, jobs, receipts, verify_skips=verify_skips)
    decisions = plan["decisions"]
    if len({row["job_xxh128"] for row in decisions}) != len(jobs):
        raise ValueError("duplicate placement group")
    if any(row["action"] not in {"reuse", "build", "verify"} for row in decisions):
        raise ValueError("blocked placement group")

    submitted = {}
    for job, row in zip(jobs, decisions, strict=True):
        if row["action"] != "reuse":
            submitted[row["job_xxh128"]] = dispatch_grouped_seed(
                policy_path, policy_sha256, attempt, reports,
                submit=partial(submit, job, verify=row["action"] == "verify"),
            )
    return submitted
