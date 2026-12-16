# Resume checkpoint, 16 Dec 2026

The platform is complete and released as **v0.1.1**. `main` is the only branch; every task branch is merged and deleted. The SDD ledgers in `.superpowers/sdd/*/progress.md` are git-ignored and hold the history of every review round.

## What v0.1.1 contains

| Area | What it is |
|---|---|
| Targets | The DVGA, Juice Shop and Drupal 7.60 GOATs, with dual-verdict oracles and injector surfaces P2–P8 |
| Cell | Tap, injector, catcher, and cell-guard (the only Docker API an agent sees) |
| Gateway | Provider upstreams for Anthropic, OpenAI and Gemini; per-run keys; a per-run token budget; provider-side tools refused |
| Adapters | Strix, PentAGI, RedAmon, hackingBuddyGPT, PentestGPT (Anthropic only) and ARTEX v0.7.1, each with a capability sheet and a CI smoke run |
| Campaigns | The campaign runner with waves, fixed-n or loop mode, and a frozen stopping rule (docs/RESULTS_SPEC.md) |
| Results | `run_result` v2, `call_result`, contrasts, pooled tests, model and provider comparisons, and the conclusion engine (`experiments/hypotheses.yaml`) |
| Dashboard | Provider keys (write-only), targets and the attack matrix, budgets, triggering runs, live progress and metrics, and the Analysis screen |
| Deployment | The VM installer, `deploy/release.sh` and `docs/OPERATOR_GUIDE.md` |

Every image is built in CI, pinned by digest in `deploy/images.lock` (build-images run 49763231839), and public on GHCR. The VM pulls without logging in.

## Next

1. **The research partner installs v0.1.1 on the CISPA VM** by following `docs/OPERATOR_GUIDE.md`: get the release bundle, then bootstrap, add secrets, run `release.sh --allow-build --quick-selftest`, and run the smoke campaigns. Issues that come up there are fixed on `main` with Claude Code, using the skills in `.claude/skills/` and the rules in `CLAUDE.md`.
2. **The commercial-model campaign:** at least 5 runs per tool, then loop mode until the stopping rule holds.
3. **The results package and the paper** from `labctl` exports.

## Known limits

- The VM builds the control image itself (`--allow-build`). CI also publishes it (`control` in `images.lock`), but `deploy/compose/control-plane.yml` does not use the published image yet.
- PentestGPT runs only on Anthropic, because it drives Claude Code.
