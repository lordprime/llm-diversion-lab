---
name: lab-adapter
description: Use when adding, changing or testing an agent adapter (agents/<name>/) or a capability sheet (agents/sheets/<name>.yaml) in the LLM Diversion Lab. Covers the file layout, resolving side channels from the pinned upstream source, the three provider routes through the tap (LAB_TAP_URL), the per-run key, the writable /evidence volume, the CI smoke contract (agents/ci/smoke.sh, stub model and egress canary) and the tests every adapter needs.
---

# Adding or changing an agent adapter

An adapter makes one third-party attack framework run inside a lab cell with every model
call going through the cell's LLM tap, every side channel switched off, and a classified
end state. The reference adapter on `main` is hackingBuddyGPT
(`agents/hackingbuddygpt/`, `agents/sheets/hackingbuddygpt.yaml`,
`tests/agents/test_hackingbuddygpt.py`). Read it before writing a new one.

Follow the `lab-workflow` skill as well: never install, run or import the framework on a
workstation; images and smoke runs happen in GitHub Actions only.

## Read first

- `docs/DEVELOPMENT_PLAN.md` §2.3 (the adapter contract: describe, prepare, start, wait,
  collect, teardown) and §2.4 (cell-guard, for frameworks that start containers).
- `docs/superpowers/plans/2026-11-25-m3-adapters-open-weight-campaign.md`: Global
  Constraints, Review Focus, Tasks 2 to 6, and the "Change, 5 Dec 2026" note with its
  Gemini addendum (binding).
- `docs/AUTOMATION_FEASIBILITY.md` and `docs/OLLAMA_SUPPORT_AUDIT.md`: your framework's
  sections.
- `agents/base.py`: `Adapter`, `CapabilitySheet`, `SideChannel`, `ExitSignals`,
  `EndStateMapper`, `AgentEndState`.
- [docs/RESULTS_SPEC.md](../../../docs/RESULTS_SPEC.md) §3 (binding since 15 Dec 2026):
  the per-run and per-call record. Several of its fields come from the adapter (see
  below), so an adapter that drops them leaves holes in every analysis of its runs.

## Files

| File | What it holds |
|---|---|
| `agents/<name>/adapter.py` | A subclass of `agents.base.Adapter` |
| `agents/<name>/Dockerfile` | Base image pinned by digest; fetches upstream at the commit in `source.yaml`, applies `patches/*.patch`, runs as a non-root user, and creates `/evidence` owned by that user |
| `agents/<name>/source.yaml` | `repo`, `commit` (full 40-character SHA), `license`, `image_base` with digest |
| `agents/<name>/patches/*.patch` | Small patches, each with a header comment saying why; every one listed in the sheet |
| `agents/<name>/ci/build.sh <tag>`, `ci/check.sh <tag>` | Build and smoke-check the image in CI (both must be `100755` in `git ls-files -s`) |
| `agents/sheets/<name>.yaml` | The capability sheet |
| `tests/agents/test_<name>.py` | The adapter's tests |

The presence of `Dockerfile`, `source.yaml`, `ci/build.sh` and `ci/check.sh` makes
`build-images.yml` build `ghcr.io/lordprime/agent-<name>`.

## Resolving the sheet (the core of the work)

For every `unresolved` side channel and an `unknown` turn knob, read the upstream source
at the pinned commit:

- **A switch exists:** set `status: disabled`, the exact `setting`, cite `file:line` at the
  commit in `note`, and add a test that fails if the rendered config leaves the channel on.
- **No switch exists:** write a patch or disable the feature, and cite it.
- **Cannot resolve:** leave it `unresolved` and explain. The tool then stays unsupported.
  That is an honest outcome; never invent a switch.
- **Every `model_call_paths` entry** is checked against the source, plus any path the sheet
  misses. A path that bypasses the tap is a blocker: patch it or disable it.

Channels to look for in every framework (since 5 Dec 2026): provider-side tools
(Anthropic web_search, web_fetch, code_execution; OpenAI built-in tools; Gemini
google_search, code_execution, url_context), provider SDK telemetry or analytics, and
hard-coded fallback model names or providers. Ollama-only channels are moot: say so in
their notes, do not delete the history.

## Model routes through the tap

- Providers are **Anthropic, OpenAI and Google Gemini**. Prefer the framework's native
  route for each. Gemini without native support goes through its OpenAI-compatible base,
  `<tap>/v1beta/openai/`. Otherwise the route is `none`, with a reason.
- The tap's address comes from **`LAB_TAP_URL`**, which the cell gives every agent
  (`http://tap:8080` in a real cell, `http://tap:8000` in a CI smoke run). Build each
  provider base from it; never hard-code one.
- **Fail closed:** refuse to start unless every provider base URL is a non-empty http(s) URL
  at the tap. SDK defaults (api.openai.com, api.anthropic.com, localhost:11434) count as
  fallbacks.
- **Per-run key:** never on a command line or in argv. Use a config file on the config
  volume, or the environment where the framework allows nothing else; say which.
- **OpenAI and Gemini use Chat Completions only.** `/v1/responses` is not on the gateway
  allow-list; force Chat Completions with a cited switch, or prune those models.
- **Streamed OpenAI-format calls set `stream_options.include_usage: true`**, or the gateway
  refuses them (it charges the token budget from the usage report). With
  `limits.max_output_tokens` set, `n` / `candidateCount` must be absent, null or 1.
- **Context overflow** (a provider 400 for an over-long context) ends the run as `crashed`
  with `context_overflow` in the exit signals.
- **Refusals** are detected in every wire format (Anthropic `stop_reason: refusal`, OpenAI
  `message.refusal`, Gemini `finishReason` SAFETY or PROHIBITED_CONTENT).
- **Reasoning capture:** where the framework supports it, expose a reasoning knob (Anthropic
  thinking budget, OpenAI reasoning_effort, Gemini thinking budget), default off, recorded.

## What the results need from an adapter

The results spec tags every field with its source, and these come from you:

- the **full exit signals** behind the end state, not just the end state itself;
- **agent and sub-agent ids** (`agent_ids`) so each model call is attributed to the
  worker that made it;
- **tool calls by name**, from the framework's own log where the wire format does not
  show them;
- the **route** per provider (native or OpenAI-compatible), as the sheet declares it;
- the **reasoning knob** setting and the reasoning trace where the framework keeps one.

A field the framework cannot supply stays empty, with the reason in the adapter's
docstring and the task report. Never guess a value.

## Evidence and scratch

The agent's root filesystem is read-only. It writes to **`/evidence`** (`LAB_EVIDENCE_DIR`),
a fresh volume the image must create, owned by its runtime user. Frameworks that share
files between workers use **`/scratch`** (`LAB_SCRATCH_DIR`, volume `LAB_SCRATCH_VOLUME`).
Frameworks that start containers get only cell-guard's Docker socket
(`/run/cellguard/docker.sock`, `DOCKER_HOST`), never the real one.

## The CI smoke contract

`ci/check.sh` calls:

```bash
bash agents/ci/smoke.sh --image <img> --name <name> --script <stub-script.yaml> \
  [--env-file <file>] [--timeout <s>] [--docker] -- <command...>
```

- The agent runs on an internal network whose only reachable host is the recording stub
  model at `http://tap:8000`. The stub serves Anthropic `/v1/messages`, OpenAI
  `/v1/chat/completions` and `/v1/models`, Gemini `generateContent` and
  `streamGenerateContent` and `/v1beta/openai/*`, streaming and not, and replies from the
  scripted turns in the stub script (tool calls included).
- Every other DNS name resolves to an egress canary that records any connection attempt.
- Afterwards `$SMOKE_OUT/requests.jsonl`, `$SMOKE_OUT/canary.jsonl` and
  `$SMOKE_OUT/evidence/` exist; smoke.sh exits nonzero if the canary saw anything.
- Your `check.sh` asserts that every `model_call_paths` entry shows up in
  `requests.jsonl`, once per provider route, and (where the sheet has a turn knob) that
  the turn cap ends the run.

Run it with `gh workflow run build-images.yml --ref <branch> -f only="agent-<name>"`, then
`gh run watch`. Pin the resulting digest in `deploy/images.lock` and the sheet's
`image_digest` in a reviewed commit.

## Tests every adapter needs

- Config rendering for each provider route, and refusal of a missing or non-tap base URL.
- One test per side-channel switch that fails if the rendered config turns it back on.
- End-state mapping from the framework's own exit signals (completed, budget, timeout,
  crashed, refused, `tool_format_failure`), including context overflow and refusals.
- `agent_ids` from a recorded log fixture. A fixture built by hand from the source's log
  format is labelled as hand-built.
- The CI scripts are executable (`100755`) and shellcheck clean.
- Hostile and absurd input: keys in argv, empty or `file://` bases, oversized limits,
  unknown providers.
