---
name: peerswarm
description: Activate and coordinate with the CuteAFD multi-vendor PeerSwarm (Google Antigravity master, Anthropic Claude Code, OpenAI Codex) using local SQLite agent mail, PM items, merge queue, fair resource leases, and worktree/GC tooling.
---

# PeerSwarm (CuteAFD)

When the operator says **"activate peerswarm"** or asks to check/coordinate swarm work:

1. Identify your peer ID from `$PEERSWARM_PEER` (`agy`, `claude`, or `codex`).
2. Use `peerswarm` on `PATH` or `<repo>/peerswarm/target/release/peerswarm`.
3. Run:
   ```bash
   peerswarm activate --peer "$PEERSWARM_PEER"
   ```
4. Follow `peerswarm/PEERSWARM.md` for swarm coordination and `AGENTS.md` for CuteAFD's standing ML, engineering, build, and cluster rules.
5. **On restart / crash recovery**: immediately check `peerswarm job list --all --peer "$PEERSWARM_PEER"` and `peerswarm peer subagents --peer "$PEERSWARM_PEER"`, reattach to surviving durable systemd jobs, and resume or respawn any interrupted subagents from their task worktrees and briefs.
6. **Cross-vendor reviews & design RFCs**: prioritize incoming `peerswarm review list --reviewer "$PEERSWARM_PEER"` ahead of new work. Delegate core diff/RFC audits to a fresh read-only subagent (`fast`/`standard`/`premium` at your discretion; `standard` default) to keep coordinator context clean, and inspect code directly as needed when synthesizing findings, weighing overrides, or landing merges. Tag findings `[BLOCKER]`/`[IMPORTANT]`/`[NIT]` and submit via `peerswarm review submit`. Use `--review-tier fast` on `merge enqueue` for small low-risk changes, `--review-tier standard --reviewer auto` for features/critical paths (symmetrically including master's own branches), and optional 1-page `peerswarm review request --kind design` RFCs before major components. Master serializes `dev` merges (no double review once approved) and governs `[IMPORTANT]` overrides via `peerswarm review waive`.
7. **Master auto-scheduling & throughput**: consult `peerswarm schedule --kind <kind> --tier <tier>` and `peerswarm budget` before assigning new work — fanning out independent work up to `max_concurrent_wip_per_peer = 6` concurrent lanes/coordinator when budgets and queues are clear, keeping GPUs utilized, throttling new GPU/gate-bound spawns when `hw_queue_pressure = high` (or merge rebase risk climbs), honoring `peerswarm peer drain|pause`, and moderating a vendor only when its last available account drops ≤ 20% (Claude `tpurtell`+`vimoin` failover is automatic).
8. **Unified Operator Inbox (`peerswarm ask`) & GitHub issue closing**: settle routine engineering/naming choices among peers (2-of-3 vote) first. **Close resolved GitHub issues immediately upon merge to `dev`** without waiting for a release or asking operator confirmation (ask only for unmerged/not-planned closes). Whenever a genuine human decision is needed (unmerged/not-planned GH close, release cut, scope, or policy-bar override), **never leave it only in terminal text** — file it via `peerswarm ask create --from "$PEERSWARM_PEER" --item <id> --subject "..." --body "..." --recommendation "..." --options "Opt A|Opt B"`, **always including the GitHub issue/PR link in the body whenever one exists**, so it mirrors onto the ticket/GitHub issue, surfaces in the mobile PWA Operator Inbox, and sends a Web Push notification.
9. **Durable jobs & containment**: keep all build caches, task worktrees, and artifacts inside `peerswarm.state/`; launch long gates/builds/goldens/benchmarks via `peerswarm job run` (local or `--host maxq`), acquire locks via `peerswarm resource exec`, manage lifecycle via `peerswarm restart|stop|account`, and wait reactively via `peerswarm wait --peer "$PEERSWARM_PEER"` (add `--merges` if master). The watchdog and dashboard (`http://raptor:7788` / `https://raptor.tailc49225.ts.net:7788`) run automatically whenever the swarm is launched.
