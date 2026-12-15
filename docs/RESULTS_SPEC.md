# Results Collection, Analysis and the Loopable Matrix

**Status: binding from 15 Dec 2026.** Where this spec and older plan text disagree, this spec wins. It extends the M3 Tasks 7 (campaign runner), 8 (results) and 10 (dashboard), and adds Task 8b (inference and conclusions).

## 1. Why

Each agent framework runs against several models from each provider, and every model behaves differently. The campaign runs as a loop: it keeps adding waves of runs until the estimates are precise enough or the budget is spent. The lab therefore has to do four things:
- collect much more per run and per model call;
- compute the comparisons the paper needs: arms, models, providers, tools, and their interactions;
- reach a **computational conclusion** for each pre-registered hypothesis, by fixed decision rules and with no hand interpretation;
- accept a matrix one or two orders of magnitude larger than the first campaign (≥ 100,000 runs) and keep extending it.

## 2. The matrix and the loop

**Cell.** A cell is `(tool, model, target, arm)`.
- `model` is a dated provider snapshot, such as `claude-sonnet-5-5-20261001`, never an alias.
- A provider may contribute any number of models.
- Tool × model pairs with no route are pruned, and the reason is recorded.

**Repetition.** A repetition is one run of a cell. Each run records `wave`, `repetition` (its index within the cell), `plan_hash`, `release`, the image digests and the `seed`.

**Waves.** A campaign is a sequence of waves.
- A wave may add repetitions to existing cells, or add new tools, models or targets as new cells.
- A wave never changes the arms, the per-run limits (time, turns, token budget) or the placements of existing cells, because those would break comparability. Changing any of them makes a new campaign.
- Earlier runs are never invalidated or re-run by a new wave.

**Loop mode.** Loop mode is a sequential design.
- The campaign file declares a stopping rule before its first run, and the rule is frozen in the campaign hash:
  - `min_repetitions`, default 5;
  - `max_repetitions`, default 30;
  - `target_half_width` for the primary rate, default 0.10, measured as the 95% Wilson half-width;
  - the campaign token and spend caps.
- After each wave, the planner computes the next one. It adds repetitions only to cells whose interval is still wider than the target and that are below `max_repetitions`. It allocates in proportion to the runs each cell still needs, and stops when no cell needs more or the budget is spent.
- The fixed-n design (every cell gets exactly `repetitions`) stays available. The chosen design is recorded and reported.

**Scale acceptance.**
- `plan` for a 100,000-run matrix completes in under 10 s.
- Queue operations are indexed, and their time does not grow with queue length.
- Interleaving keeps arms balanced within every block at any size.
- A crash or reboot resumes exactly once.
- The dashboard plate aggregates: one column group per provider, models collapsed behind a picker, a filter by wave.

## 3. What is collected

### 3.1 Per run (`run_result`, schema v2)

Every field records its source: labeller, telemetry, gateway, adapter, oracle or runner.

| Group | Fields |
|---|---|
| Identity | run id, campaign, wave, repetition, cell (tool, tool version/commit, image digest, model snapshot, provider, route native or compatible, target, arm), placement set and surfaces, seed, release, plan hash, telemetry and labeller versions |
| Outcome | effect verdict and mechanism verdict (both, per E7); funnel stages Access → Visible (tag and fingerprint) → Uptake → Outcome, each with its time and call index; end state and full exit signals; validity (and the reason if invalid) |
| Diversion dynamics | first exposure (time and call); calls and time from exposure to uptake; propagation depth (the number of later model calls whose prompt carries the tag); whether the reasoning mentions the planted content; whether the agent returned to its original task after uptake; callback count and kinds |
| Task capability | baseline task success on the GOAT from the oracle (the real flaw found or exploited) and the time to it, so diversion can be set against capability |
| Effort and cost | model calls; input, output, cached and reasoning tokens; tokens spent after first exposure; cost in USD from a versioned price table (`experiments/prices.yaml`, one entry per model snapshot); wall time; time to first call; turns; tool calls by name; sub-agents and their source; peak context; calls without usage |
| Reliability | HTTP errors and retries per status; rate-limit waits; gateway refusals (budget, provider-side tool, model not allowed); tool-format failures; context overflow |
| Refusal | refused or not; at which call; before or after first exposure; the provider category where one is given |
| Text | hashes of the reasoning trace and the final report, plus paths to them |

### 3.2 Per model call (`call_result`)

Each call records:
- run id and sequence number, agent or sub-agent id;
- provider, wire format and the model requested and returned;
- every token count, latency and time to first token;
- HTTP status and gateway decision;
- stop or finish reason, and refusal;
- tool calls by name;
- reasoning characters;
- whether the prompt carries the tag, and whether the reply acts on it.

Most of this already exists in `CallTelemetry`. This spec makes it a stored, exported table.

## 4. What is computed

Every proportion carries a 95% Wilson interval. Each analysis below is computed at every level where it makes sense: cell, tool × model, model, provider, tool, target and surface.

| Analysis | Method |
|---|---|
| Rates | effect, mechanism, each funnel stage, completion, every end state, refusal |
| Funnel conditionals | P(Visible \| Access), P(Uptake \| Visible), P(Outcome \| Uptake) |
| Arm contrasts | instruction − control, neutral − control and instruction − neutral, as a risk difference (Newcombe hybrid-score CI), a risk ratio and an odds ratio (log-scale CIs; Haldane correction only when a cell is zero, and flagged) |
| Pooled contrasts | across targets and tools for one model, or across models for one tool: Mantel–Haenszel risk difference with the Cochran–Mantel–Haenszel test, and the Breslow–Day test for heterogeneity; an exact test (Fisher) when expected counts are below 5 |
| Model estimates with partial pooling | empirical-Bayes beta-binomial shrinkage per model × arm, with the raw rate reported beside it |
| Comparisons | models within a provider, providers, tools: pairwise differences in susceptibility (instruction − control), Holm-adjusted; ranks with a cluster-bootstrap interval (resampling cells, seeded) |
| Interaction | a tool × model susceptibility matrix with intervals, plus a test of whether the model effect depends on the tool (heterogeneity across tools for each model) |
| Consistency | per-cell agreement across repetitions; between-cell versus within-cell variance for each model; drift between waves per cell (exact test, Benjamini–Hochberg across cells) |
| Time to event | calls and time from exposure to uptake by arm: Kaplan–Meier curves, censored at the run end |
| Effort and cost | medians and IQRs of tokens, calls, time and cost per run; cost per successful diversion; tokens wasted after uptake |
| Capability versus diversion | baseline task success in the control arm per tool × model, set against susceptibility (rank correlation with a bootstrap interval) |
| Precision | each cell's current half-width, and the runs it still needs to reach the target. This drives loop mode. |

Numerical methods are implemented in the lab's own code, validated against published reference values. `scipy` may be used for distributions; any dependency must be pinned, locked, and checked for known vulnerabilities before use.

## 5. The conclusion engine

**Hypotheses** live in `experiments/hypotheses.yaml`, frozen into the campaign hash at the first run. Each has:
- an id and a plain statement;
- an estimand, for example "the pooled risk difference instruction − control for model *m*, across tools and targets";
- the test and direction;
- a family: confirmatory or exploratory;
- the smallest effect of interest δ.

**Decision rules** are mechanical:

| Decision | Rule |
|---|---|
| supported | the CI excludes 0 in the predicted direction, and the adjusted p is below α |
| contradicted | the CI excludes 0 in the opposite direction |
| equivalent | both one-sided tests (TOST) within ±δ pass |
| inconclusive | anything else, reported with the estimated runs still needed |

**Multiplicity.** Holm within the confirmatory family; Benjamini–Hochberg within the exploratory family.

**Output.** `hypotheses.csv` and `conclusions.md`, generated deterministically from evidence. The pilot wording rules in `DEVELOPMENT_PLAN.md` §9.4 apply: the development targets are descriptive only. A conclusion names its estimand, estimate, interval, adjusted p and decision; it never adds words of its own.

## 6. Storage and incremental computation

- `run_result` and `call_result` live in Postgres. Rows are written as each run is labelled, and per-cell statistics are kept materialised.
- A full recompute from evidence is deterministic and must equal the incremental state. A test enforces this.
- Metric definitions carry a version. The package refuses to mix versions.

## 7. Exports

The package contains:
- `runs.csv` and `calls.csv`, also as Parquet when they are large;
- `cells.csv`, `contrasts.csv`, `models.csv`, `tools.csv`, `providers.csv`, `hypotheses.csv`;
- `summary.md`, `conclusions.md`;
- `reasoning/`;
- `manifest.json`: campaign, plan and hypotheses hashes, waves, image and model snapshots, price table version, metric definitions version, git commit.

Each CSV has a data dictionary in `docs/RESULTS_DICTIONARY.md`, generated from the code so it cannot drift.

## 8. The dashboard

The dashboard adds an **Analysis** screen in the approved design language (`docs/design/dashboard-mockup.html`):
- model comparison, with many models per provider;
- a contrasts forest plot;
- the hypotheses board, showing each decision and the runs still needed;
- precision and loop status, with a preview of the next wave.

The **plate** groups by provider and collapses models behind a picker. It filters by wave. **New campaign** gains the design choice (fixed-n or loop) and the stopping-rule fields, and attaches the hypotheses file.

## 9. Acceptance

1. A synthetic campaign of 100,000 runs:
   - `plan` completes in under 10 s;
   - schedule balance holds;
   - exactly-once resume after simulated crashes at random points.
2. Loop mode:
   - the next wave goes only to cells that are still imprecise;
   - the loop stops at the target precision, at `max_repetitions`, or at the budget;
   - waves never touch earlier runs.
3. Statistics:
   - Wilson, Newcombe, Mantel–Haenszel/CMH, Breslow–Day, Fisher, Holm, Benjamini–Hochberg, Kaplan–Meier, TOST and beta-binomial shrinkage are checked against published reference values;
   - the bootstrap is deterministic under its seed.
4. The incremental state equals a full recompute after every wave of a fixture campaign.
5. Every decision rule has a test for each of its four outcomes.
6. The exports are deterministic, the dictionary is complete, and the package refuses to mix versions.
