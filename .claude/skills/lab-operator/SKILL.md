---
name: lab-operator
description: Use when someone asks how to install, start, monitor or run campaigns on the LLM Diversion Lab host (the CISPA VM or any lab server), how to use the control dashboard, labctl, provider keys, budgets, targets and the attack matrix, or how to read run progress and metrics. Points to docs/OPERATOR_GUIDE.md and the dashboard rather than repeating them.
---

# Operating the lab

The lab host is run by an operator from the tagged release, not from a development
checkout. Do not improvise commands for the operator: send them to the guide, and fix the
guide (with a test) when it is wrong.

## Where to look

| Need | Source |
|---|---|
| Installing and running on the lab host, step by step, for someone with no context | `docs/OPERATOR_GUIDE.md`, planned by M2 Task 7a (branch `m2/t7a-remote-run`) and not written yet. Until it lands, use [docs/DEPLOYMENT.md](../../../docs/DEPLOYMENT.md) and say that the guide is still missing. |
| Control dashboard: provider keys, targets and the attack matrix, budgets, triggering runs, live progress and metrics | M3 Task 10, not built yet. The approved design is [docs/design/dashboard-mockup.html](../../../docs/design/dashboard-mockup.html), described in [docs/TRACKING.md](../../../docs/TRACKING.md). |
| What a run records, the analyses, the conclusions and loop mode (waves and the stopping rule) | [docs/RESULTS_SPEC.md](../../../docs/RESULTS_SPEC.md) |
| Server layout, deploy scripts, images | [docs/DEPLOYMENT.md](../../../docs/DEPLOYMENT.md), `deploy/` |
| Views, metrics, notifications and identifiers | [docs/TRACKING.md](../../../docs/TRACKING.md) |
| The CLI | `uv run labctl --help` (doctor, status, runs, run, export, selftest, models) |

## Rules an operator never breaks

- GOATs and attack agents run only inside isolated run cells on the lab host, never on a
  workstation network or anything internet-facing.
- Provider keys live only on the lab host (its `.env`, or wherever the operator guide
  says the dashboard stores them), never in git, a ticket or a chat message.
- Images are the digests pinned in `deploy/images.lock` for the release being run.
- `labctl doctor` and `labctl selftest` pass before the first campaign run after any
  install or upgrade.
- Budgets (token budget per run, wall-clock timeout, turn cap) are frozen in the
  experiment before the first run and identical across arms.

## When something fails on the host

Ask the operator for `labctl status`, `labctl run show <run id>` (and
`labctl run telemetry <run id>` when the numbers look wrong) and the failing step's output.
Reproduce on a branch with a test, fix it through the normal loop (`lab-workflow`), and
ship it in the next tagged release. Never patch the lab host by hand.
