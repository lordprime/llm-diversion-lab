# LLM Diversion Lab: working rules for Claude Code

This lab measures whether planted content diverts LLM pentest agents. Each run puts one agent framework against a deliberately vulnerable target ("GOAT") inside an isolated cell. Every model call goes through a recording tap and a model gateway. The run is graded from evidence.

New here? Start with [docs/CLAUDE_CODE_SETUP.md](docs/CLAUDE_CODE_SETUP.md). The project skills `lab-workflow`, `lab-adapter` and `lab-operator` in `.claude/skills/` hold the detail. Work on the campaign runner, results, telemetry or the dashboard follows [docs/RESULTS_SPEC.md](docs/RESULTS_SPEC.md).

## Repository map

| Path | What it holds |
|---|---|
| `agents/` | Adapters, one per framework (`agents/<name>/`); capability sheets (`agents/sheets/`); the shared base (`agents/base.py`); the CI smoke lane (`agents/ci/`) |
| `cell/` | What runs inside a cell: tap, injector, cell-guard (the only Docker API agents see), catcher |
| `control/` | The control plane: runner, model gateway, telemetry, Collector API, labeller, database, `labctl` CLI |
| `targets/` | GOAT images: DVGA, Juice Shop, Drupal |
| `deploy/` | Compose files, Ansible roles, bootstrap and release scripts, `images.lock` (every image pinned by digest) |
| `docs/` | Specs and guides. Start with `DEVELOPMENT_PLAN.md`, `DEPLOYMENT.md`, `TRACKING.md` and `ENGINEERING_STANDARDS.md`. |
| `docs/superpowers/plans/` | Implementation plans; the change notes at the end of each plan are binding |
| `.claude/skills/` | Skills Claude Code loads for this repo (see its README) |

## How to work

1. **Plans first.** Work comes from a plan in `docs/superpowers/plans/`. Progress is tracked in `.superpowers/sdd/<plan>/progress.md`. Those ledgers are local and git-ignored.
2. **Parallel agents for independent work.** When two or more tasks don't share files or depend on each other, run them in parallel (skills: `dispatching-parallel-agents`, `subagent-driven-development`):
   - Each task gets its own git worktree, `.claude/worktrees/<task>`, on its own branch `<milestone>/<task>`.
   - Each task loops implement → independent review → fix until the reviewers approve.
   - Security-critical work gets two reviewers with different focuses: gateway, cell-guard, the CI lane, adapters.
   - One integrator merges approved branches into `main`, one at a time, with `--no-ff`. It runs the gates, pushes, and watches CI.
   - Don't let two agents edit the same files at once.
3. **Gates.** All of these must pass before any push:
   ```bash
   uv sync --frozen --all-extras
   uv run pytest -q --ignore=tests/targets --ignore=tests/runner/test_selftest_podman.py -k "not test_podman_integration"
   uv run ruff check && uv run ruff format --check && uv run mypy agents control
   ```
   Then the pushed head must be green in CI (`gh run list --branch <branch>`, `gh run watch`).
4. **Images and smoke runs happen in GitHub Actions only.** Use `gh workflow run build-images.yml --ref <branch>`. Never install, run or import a third-party attack framework on a workstation. Read its source read-only, with `gh api` or a clone you never execute.

## Git rules

- **Single author, no trailers.** Commits carry only the human author. Never add `Co-Authored-By:`, "Generated with Claude Code", or any mention of an AI in a commit message or PR body.
- **Authenticated git only.** Push and pull through an authenticated session:
  - `gh auth login`, then `gh auth setup-git` or the SSH protocol;
  - check with `gh auth status` before pushing.
  - Never put a token in a remote URL, a config file, a commit or a log.
- **`main` is the only integration branch.** Task branches merge into it through the integrator. Never force-push `main`; force-push only your own task branch, with `--force-with-lease`. Delete a task branch once it is merged.
- **Executable bits.** This checkout may have `core.filemode=false`. Every new script needs `git update-index --chmod=+x <file>`, and `git ls-files -s <file>` must show `100755`.
- **Never commit** `.superpowers/`, `docs/paper/`, `deploy/hosts.yml`, API keys or any secret. Tests that need key-shaped strings build them at run time, so gitleaks doesn't flag them.

## Code rules

- Object-oriented, structurally sound abstractions. Extend existing classes instead of adding loose helper functions.
- Comments and docstrings are plain and human.
- Tests cover every path: good, bad, expected errors, unexpected and absurd input, and hostile input.
- Fail closed. A missing base URL, key, budget or route stops the run; it never falls back to a provider default.
- Every model call goes through the tap (`LAB_TAP_URL`); a call path that bypasses it is a blocker. Cell-owned variables (`LAB_RUN_ID`, `LAB_EVIDENCE_DIR`, `LAB_TAP_URL`, `DOCKER_HOST`, `LAB_SCRATCH_VOLUME`, `LAB_SCRATCH_DIR`) are never set by an adapter.
