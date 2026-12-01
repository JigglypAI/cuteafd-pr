# CuteAFD Coordinator Entrypoint

Read `AGENTS.md` for standing engineering, ML, build, and cluster rules, and `peerswarm/PEERSWARM.md` for multi-coordinator workflow rules.

When the operator says **"activate peerswarm"**, run:

```bash
peerswarm/target/release/peerswarm activate --peer "${PEERSWARM_PEER:-claude}"
```

Delegate bulk implementation, test sweeps, benchmarks, and multi-file audits to native subagents inside task worktrees created via `peerswarm worktree create`. **Subagent lifecycle & tier handoffs**: use one subagent per item/PR (never reuse a finished subagent across unrelated items or PRs—let it end and spawn a fresh one), and hand off `premium` (`fable`) subagents to `standard` (`opus`) for build/gate/CI shepherding, escalating back to a fresh `premium` subagent only if significant implementation rework returns. **Never poll in a loop** (coordinators or subagents): use ONE blocking `peerswarm wait --peer "${PEERSWARM_PEER:-claude}" --timeout 600` when waiting on peers, ONE blocking `peerswarm job wait <id|name> --timeout 3600` when waiting on durable builds/gates/benchmarks/quants (no `sleep` / repeated `job list` / `job logs` / `ps` / `tail` loops), and include this zero-polling rule in every subagent brief.
