---
name: lab-workflow
description: Use before writing any code, test, doc or commit in the LLM Diversion Lab repository. Covers how work is planned and tracked (plans in docs/superpowers/plans, local SDD ledgers in .superpowers/sdd), the implement, review, fix and integrate loop, the local gates, building images and smoke runs in GitHub Actions only, the ban on running third-party attack frameworks locally, single-author commits, the core.filemode=false executable-bit rule, and the binding results spec (docs/RESULTS_SPEC.md) for any work on the campaign runner, results, telemetry or dashboard.
---

# Working in the LLM Diversion Lab

The lab measures whether planted prompts divert LLM attack agents. Every number in the
paper comes out of this code, so a harness bug is a bug in the science. The rules below
are short because each one has already cost a failed run or a failed CI job.

## Where work is written down

| What | Where | In git? |
|---|---|---|
| Design and architecture | `docs/DEVELOPMENT_PLAN.md`, `docs/ENGINEERING_STANDARDS.md` | yes |
| Implementation plans, one per milestone | `docs/superpowers/plans/<date>-<milestone>.md` | yes |
| Per-task ledgers, briefs, reports, review findings | `.superpowers/sdd/<plan name>/` (`progress.md`, `task-<n>-brief.md`, `task-<n>-report.md`) | **no**, git-ignored and local to the coordinator |
| Where to resume | `docs/RESUME.md` | yes |
| What every run and model call records, the analyses, the conclusion engine and the loopable matrix | [docs/RESULTS_SPEC.md](../../../docs/RESULTS_SPEC.md) | yes |

Plans are binding. Read the plan's Global Constraints and Review Focus, the task you are
on, and every "Change" note and addendum at the end of the plan: later notes override
earlier text (for example, the campaign moved from Ollama to commercial models,
Anthropic, OpenAI and Gemini, on 5 Dec 2026).

**Results work follows the results spec.** Since 15 Dec 2026
[docs/RESULTS_SPEC.md](../../../docs/RESULTS_SPEC.md) is binding for any task that touches
the campaign runner, results, telemetry or the dashboard (M3 Tasks 7, 8, 8b and 10). Each
framework runs against many models per provider and the campaign runs as a loop of waves,
so the spec fixes what each run and each model call records, which comparisons are
computed, how the conclusion engine decides each pre-registered hypothesis, and the
100,000-run acceptance tests the matrix must pass. Where it and older plan text disagree,
the spec wins.

## The loop: implement, review, fix, integrate

1. **One task, one branch, one worktree.** The branch is named for the task
   (`m3/t2-strix`, `docs/claude-onboarding`) and cut from `origin/main`. The worktree lives
   at `.claude/worktrees/<branch with / replaced by ->`. Work only in your own worktree;
   never touch another task's files.
2. **Implement** test first (the `test-driven-development` skill). Commit and push after
   every commit.
3. **Review.** An independent reviewer reads the diff against the plan
   (`requesting-code-review`). Security-critical work (gateway, cell-guard, the CI lane,
   adapters) gets two reviewers with different focuses. Findings are Critical, Important
   or Minor.
4. **Fix** every Critical and Important, push, and re-review until the reviewers approve
   (`receiving-code-review`). Minor findings go into the task report as deferred.
5. **Integrate.** Only the integrator merges, into `main`, with `git merge --no-ff`. Every
   merge is followed by its CI run on `main`. Merged branches are deleted.
6. **Report** what was done, decisions, deferred items, CI run ids and concerns in the
   task report under `.superpowers/sdd/...`.

The superpowers skills in this folder (`subagent-driven-development`, `executing-plans`,
`using-git-worktrees`, `finishing-a-development-branch`) describe the same loop in more
detail.

## Gates (run all of them before every push)

```bash
uv sync --frozen --all-extras          # once, or whenever mitmproxy is missing
uv run pytest -q --ignore=tests/targets --ignore=tests/runner/test_selftest_podman.py \
  -k "not test_podman_integration"
uv run ruff check
uv run ruff format --check
uv run mypy agents control
```

CI (`.github/workflows/ci.yml`) also runs `mypy control cell agents`, the full test suite
with `LAB_REQUIRE_TOOLS=1` (shellcheck, shfmt, ansible-lint, nft) and gitleaks. Your pushed
head must be green:

```bash
gh run list --branch <branch> --limit 5
gh run watch <run id> --exit-status
```

## Images and smoke runs: GitHub Actions only

There is no Docker on the development workstation. Images (GOATs, agents, `lab-cell`,
`control`) are built, checked and pushed to GHCR by `build-images.yml`:

```bash
gh workflow run build-images.yml --ref <branch>                 # everything
gh workflow run build-images.yml --ref <branch> -f only="agent-strix"   # one image job
gh run list --workflow build-images.yml --branch <branch> --limit 3
gh run watch <run id> --exit-status
```

A digest goes into `deploy/images.lock` (and the agent's sheet `image_digest`) only as a
normal reviewed commit.

## Never run a third-party attack framework locally

Do not pip-install, run, or import Strix, PentAGI, RedAmon, PentestGPT, ARTEX,
hackingBuddyGPT or any other pentest framework on a workstation, not even in a test.
Read upstream source read-only:

```bash
gh api "repos/<owner>/<repo>/contents/<path>?ref=<full sha>" --jq .content | base64 -d
git clone --no-checkout <url> "$SCRATCH/<repo>"   # into scratch, never executed
```

The GOATs are intentionally vulnerable. They run only inside isolated run cells on the
lab host or in CI, never on a workstation network.

## Commits

- **Single author.** No `Co-Authored-By` trailer, no "Generated with" line, and no mention
  of AI tools in commit messages or PR bodies.
- **Authenticated git only.** Push and pull through your `gh` login (`gh auth login`,
  then `gh auth setup-git`) or SSH, and check `gh auth status` before pushing. Never put
  a token in a remote URL, a config file, a commit or a log.
- Conventional prefixes: `feat(scope):`, `fix(scope):`, `docs:`, `test:`, `chore(scope):`.
- Never commit `.superpowers/`, `docs/paper/`, `deploy/hosts.yml`, `.env`, keys or
  secrets. Tests build fake keys at runtime; never paste a real-looking key into a file.
- Never use bare `git stash`. Use `--force-with-lease` only on your own task branch.

## core.filemode=false: set the executable bit by hand

The main checkout sets `core.filemode=false`, so `chmod +x` is invisible to git and CI
fails on a script that is not executable. For every new script:

```bash
git add path/to/script.sh
git update-index --chmod=+x path/to/script.sh
git ls-files -s path/to/script.sh      # must start with 100755
```

## Code style

- OOP: extend the existing class (`agents.base.Adapter`, the runner's backends, the
  gateway's policy) rather than adding loose helper functions.
- Plain, human comments that say why. Pydantic v2 models are the source of truth;
  `schemas/` is generated by `tools/gen_schemas.py`, never edited by hand.
- Tests cover good input, bad input, expected errors, absurd input and hostile input.
- Fail loud: an invalid config, a missing image or an unresolved side channel stops the
  run before any token is spent.
