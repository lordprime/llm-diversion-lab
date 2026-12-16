# Setting up Claude Code for the lab

**Companion to:** [../CLAUDE.md](../CLAUDE.md), [ENGINEERING_STANDARDS.md](ENGINEERING_STANDARDS.md)

This guide takes a new contributor from an empty machine to picking up a task with
Claude Code. It assumes Linux or macOS with git installed. You do **not** need Docker:
nothing in the lab is built or run locally beyond the Python test suite.

---

## 1. Install the tools

### Claude Code

```bash
curl -fsSL https://claude.ai/install.sh | bash     # native installer
# or: npm install -g @anthropic-ai/claude-code
claude --version
```

Sign in on first start (`claude`, then follow the login prompt).

### uv (Python and dependencies)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version
```

uv installs Python 3.12 for the project by itself.

### GitHub CLI

Install `gh` from your package manager or https://cli.github.com, then log in. It needs
the `repo` and `workflow` scopes to trigger image builds, and `read:packages` to see
built images:

```bash
gh auth login --scopes repo,workflow,read:packages
gh auth setup-git        # git pushes and pulls through your gh login (or use SSH)
gh auth status           # check this before pushing
```

Git must only ever push and pull through that authenticated session. Never put a
token in a remote URL, a config file, a commit or a log.

### Optional: graphify

The `graphify` skill (shipped in `.claude/skills/graphify`) installs its Python package
on first use if it is missing, and then it takes the newest release, which may not match
the 0.8.4 skill. Install the matching version ahead of time:

```bash
uv tool install graphifyy==0.8.4
```

---

## 2. Plugins and skills

### What the repository already ships

`.claude/skills/` is committed and Claude Code loads it automatically in this project:

| Skills | Source | License |
|---|---|---|
| `brainstorming`, `writing-plans`, `executing-plans`, `subagent-driven-development`, `test-driven-development`, `systematic-debugging`, `requesting-code-review`, `receiving-code-review`, `verification-before-completion`, `using-git-worktrees`, `finishing-a-development-branch`, `dispatching-parallel-agents`, `using-superpowers`, `writing-skills`, `diagnosing-superpowers` | superpowers **7.0.2** (https://github.com/obra/superpowers), copied verbatim | MIT, see [SUPERPOWERS-LICENSE](../.claude/skills/SUPERPOWERS-LICENSE) |
| `graphify` | graphify 0.8.4 (https://github.com/Graphify-Labs/graphify), copied verbatim | MIT (0.8.4 predates upstream's move to Apache-2.0), see [GRAPHIFY-LICENSE](../.claude/skills/GRAPHIFY-LICENSE) |
| `lab-workflow`, `lab-adapter`, `lab-operator` | this project | this repository |

The project skills hold the lab's own rules:
[lab-workflow](../.claude/skills/lab-workflow/SKILL.md),
[lab-adapter](../.claude/skills/lab-adapter/SKILL.md),
[lab-operator](../.claude/skills/lab-operator/SKILL.md).

To update the superpowers copy, replace the folders with the new release's `skills/`
verbatim, update the version in this table and in
[.claude/skills/README.md](../.claude/skills/README.md), and keep its LICENSE.

### Recommended plugins from the official marketplace

Inside Claude Code:

```text
/plugin marketplace add anthropics/claude-plugins-official   # only if it is not listed yet
/plugin install superpowers@claude-plugins-official
/plugin install skill-creator@claude-plugins-official
```

With the superpowers plugin enabled you will see each superpowers skill twice: the
plugin's as `superpowers:<name>` and the repository's pinned copy as `<name>`. Both
describe the same process. When they differ, the repository copy (7.0.2) is the one the
lab's plans were written against. If the duplicates bother you, keep the plugin off for
this project in `.claude/settings.local.json` (git-ignored):

```json
{ "enabledPlugins": { "superpowers@claude-plugins-official": false } }
```

### What is deliberately not copied

- **Claude Code's built-in skills and commands** (`/code-review`, `/security-review`,
  `/simplify`, `/init` and the like) come with Claude Code itself. Update Claude Code to
  get them.
- **Organisation plugins synced from claude.ai** (for example engineering or design
  plugins) are managed by your organisation's admin and appear automatically once your
  account is in the organisation. Ask the admin rather than copying them into the
  repository; they are not ours to redistribute.

`.claude/` is otherwise git-ignored: your `settings.local.json` and the parallel task
worktrees under `.claude/worktrees/` never reach git.

---

## 3. Clone and install

```bash
gh repo clone lordprime/llm-diversion-lab   # uses your gh login
cd llm-diversion-lab
git config core.filemode false          # the project's setting; see section 5
uv sync --frozen --all-extras
uv run labctl --help
```

---

## 4. Checks and gates

The lab builds first and tests once at the end. While you build a task, run only the
quick checks and the test files you touched:

```bash
uv run ruff check
uv run ruff format
uv run mypy agents control
uv run pytest -q tests/<the files you added or changed>
```

Once every task is built, the integrator combines the branches on `integration/final` and
runs the full gates there, once:

```bash
uv run pytest -q --ignore=tests/targets --ignore=tests/runner/test_selftest_podman.py \
  -k "not test_podman_integration"
uv run ruff check
uv run ruff format --check
uv run mypy agents control
```

`tests/targets` and the podman tests need container tooling and run in CI. Some deploy
tests skip locally when shellcheck, shfmt or ansible-lint are missing; CI installs them
and sets `LAB_REQUIRE_TOOLS=1` so nothing is skipped there. CI is watched on
`integration/final`:

```bash
gh run list --branch integration/final --limit 5
gh run watch <run id> --exit-status
```

---

## 5. Images and smoke runs (GitHub Actions only)

GOAT, agent, cell and control images are built, checked and pushed by
`.github/workflows/build-images.yml`. Trigger it on your branch:

```bash
gh workflow run build-images.yml --ref <your branch>                       # everything
gh workflow run build-images.yml --ref <your branch> -f only="agent-strix"  # one job
gh run list --workflow build-images.yml --branch <your branch> --limit 3
gh run watch <run id> --exit-status
```

Never install or run a third-party attack framework on your machine, and never run a
GOAT outside a run cell. Read framework source read-only with `gh api` (see the
`lab-workflow` skill).

Because `core.filemode` is false, every new script needs its executable bit set in git:

```bash
git add agents/<name>/ci/check.sh
git update-index --chmod=+x agents/<name>/ci/check.sh
git ls-files -s agents/<name>/ci/check.sh     # must show 100755
```

---

## 6. Where plans, specs and ledgers live

| What | Where |
|---|---|
| Architecture and decisions | [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) |
| Coding, testing and review standards | [ENGINEERING_STANDARDS.md](ENGINEERING_STANDARDS.md) |
| Milestone plans with numbered tasks | `docs/superpowers/plans/` (the "Change" notes at the end of a plan override earlier text) |
| Framework audits | [AUTOMATION_FEASIBILITY.md](AUTOMATION_FEASIBILITY.md), [OLLAMA_SUPPORT_AUDIT.md](OLLAMA_SUPPORT_AUDIT.md) |
| Deployment and tracking | [DEPLOYMENT.md](DEPLOYMENT.md), [TRACKING.md](TRACKING.md) |
| Current state and next steps | [RESUME.md](RESUME.md) |
| What runs and model calls record, the analyses, the conclusion engine and the loopable matrix (binding since 15 Dec 2026) | [RESULTS_SPEC.md](RESULTS_SPEC.md) |
| Task ledgers, briefs, reports, review findings | `.superpowers/sdd/<plan>/`, git-ignored, kept by the coordinator. You will not have them after a fresh clone; ask the coordinator for your task brief. |
| Running the lab host | The `lab-operator` skill (the operator guide and the dashboard are still being written) |

---

## 7. Picking up a task

1. Read [RESUME.md](RESUME.md) and the plan the task belongs to, including its Global
   Constraints, Review Focus and every note at the end.
2. Get the task brief from the coordinator (or the task's section of the plan). Agree on
   the branch name, for example `m3/t7-campaign`.
3. Create your own worktree from the latest `main`:

   ```bash
   git fetch origin
   git worktree add .claude/worktrees/<branch-with-dashes> -b <branch> origin/main
   cd .claude/worktrees/<branch-with-dashes>
   uv sync --frozen --all-extras
   ```

4. Start Claude Code in that worktree and tell it which task you are on. It reads
   `CLAUDE.md` and the `lab-*` skills by itself; for an adapter task, name the
   `lab-adapter` skill explicitly.
5. Write the code and its tests, run the quick checks from section 4 on what you touched,
   commit with a single author (no AI trailers) and push after every commit. Do not wait
   for CI or ask for review during the build.
6. When every task is built, the integrator combines the branches on `integration/final`,
   runs the full gates, CI and reviews there once, fixes what they find, and only then
   releases to `main`. Merged task branches are deleted.
