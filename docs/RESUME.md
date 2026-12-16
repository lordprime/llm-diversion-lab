# Resume checkpoint, 26 Nov 2026

All work is pushed. `main` holds everything that has passed review and CI. The detailed ledgers are in `.superpowers/sdd/*/progress.md`, which git ignores. Each has a "PAUSE 2026-11-26" section with every ruling, deferred minor and probe. A branch whose head is a `wip:` commit is an unreviewed checkpoint, and its tests may fail.

## On `main` (008d532)

| Work | What it is |
|---|---|
| M1a Tasks 1–8 | Dual-verdict oracles; the latch; the DVGA, Juice Shop and Drupal GOATs; injector surfaces P2–P8; placement maps and the three-target self-test |
| Telemetry, M2 Tasks 2–3 | Per-run telemetry in the runner and the export; the Ollama service on the NVIDIA runtime |
| M3 Task 1 | Adapter base and capability sheets: structured side channels that block a run until resolved, a per-run handle, and both exit signals recorded |

## In progress (pushed on their own branches)

| Work | Branch (head) | Next step |
|---|---|---|
| M2 Task 1 (model gateway) | `m2/t1-gateway` (04a3d4c, CI green) | Fix round 3 is done. Its re-review was stopped: run it again, then merge, with the migration renumbered to 0012. |
| M2 Task 4 (three arms) | `m2/t4-three-arms` (d6e65ed) | Fix round 1 looks committed but was not reported. Check it, run a scoped re-review, then merge (migration 0011). After that come Tasks 5 and 6. |
| M3 Task 1b (agent image CI lane) | `m3/t1b-agent-image-ci` (WIP) | Finish the stub model, `smoke.sh` (including `--docker` through cell-guard and `--worker-image`) and the self-check. |
| M3 Task 1c (cell-guard) | `m3/t1c-cellguard-archive` (WIP) | Archive routes for owned containers; forced ExtraHosts; `LAB_SCRATCH_VOLUME`. |
| M3 Tasks 2–6 (adapters) | `m3/t2-strix`, `m3/t3-pentagi`, `m3/t4-redamon`, `m3/t6-pentestgpt` (WIP); `m3/t5-hackingbuddygpt` (56b4b49) | Finish each adapter on the CI lane. hackingBuddyGPT is ready for review. |
| M1a Task 9 (CT 111 release) | — | With the user. |

## After that

- M2 Task 7: CISPA VM bring-up, with the user. It includes the full RedAmon kali image and the Ollama smoke runs for each adapter.
- M3 Tasks 7–9: the campaign runner, the results package and the open-weight campaign.

Plans: `docs/superpowers/plans/2026-11-24-m1a-goat-platforms.md`, `2026-11-25-m2-engine-ollama.md` and `2026-11-25-m3-adapters-open-weight-campaign.md`.

## Update, 5 Dec 2026

- The campaign moves to **commercial models** (Anthropic, OpenAI and compatible providers). Self-hosted Ollama is shelved. See the change notes at the end of the M2 and M3 plans.
- **ARTEX** joins the roster as M3 Task 6b (`m3/t6b-artex`, pinned to v0.7.1).
- A new gateway task, M2 Task 1d (`m2/t1d-provider-upstreams`), adds provider upstreams, key swapping, the refusal of provider-side tools, and a per-run token budget.
- Gemini is the third provider (02de34e). The CISPA VM has no GPU, and nothing more runs on CT 111 (M1a Task 9 is cancelled). M2 Task 7a (`m2/t7a-remote-run`) makes the harness install and run on the VM by itself.

## Pause, 5 Dec 2026

All work is pushed. The details are in the "PAUSE 2026-12-05" sections of the SDD ledgers.

**Merged:** M2 Task 4, the three-arm design, is in `m1a/goat-platforms` (77b5c41). `main` has not been fast-forwarded yet, because CI still has to pass.

**Ready, waiting on review:**

| Work | Branch (head) |
|---|---|
| CI lane | `m3/t1b-agent-image-ci` (33435e7) |
| cell-guard | `m3/t1c-cellguard-archive` (420d6ae) |
| PentestGPT | `m3/t6-pentestgpt` (fe7f6f8; image built, smoke green) |

**Adapter integration branch:** `m3/lane` (6bab870) carries the lane and cell-guard, the agent's `/scratch` mount, and `LAB_TAP_URL`.

**In progress** (a `wip:` head has not been reviewed):

| Work | Branch |
|---|---|
| Gateway merge as migration 0012 | `merge/gateway-0012` |
| Provider upstreams | `m2/t1d-provider-upstreams` |
| Gemini telemetry | `m2/t3b-gemini-telemetry` |
| Remote run on the CISPA VM | `m2/t7a-remote-run` |
| Adapters | Strix, PentAGI, RedAmon, hackingBuddyGPT, ARTEX (`m3/t6b-artex`) |

## Pause, 12 Dec 2026

Everything is pushed. `main` is at `9e31060`, with CI green. The details are in the "PAUSE 2026-12-12" section of the M3 SDD ledger.

**Merged since the 5 Dec pause:**
- the model gateway (migration 0012);
- Gemini telemetry;
- the injector equivalence check;
- tokenisation-safe tags;
- the agent CI lane and cell-guard;
- the hackingBuddyGPT adapter, with its image pinned;
- a fix for the Juice Shop start-up socket check.

**Open, each on its own branch:**

| Task | State |
|---|---|
| Provider gateway (`m2/t1d-provider-upstreams`) | Fixing review findings: a nested Gemini fileData bypass, egress timeouts, token accounting. |
| Strix, PentAGI, PentestGPT, ARTEX, RedAmon adapters | In round-2 review. Each has at most one Important finding left. |
| VM code and partner operator guide (`m2/t7a-remote-run`) | Waits on the provider gateway. |
| Shared base changes and wiring, campaign runner, results package | Not started. |
| Final verification and the tagged hand-off release | Not started. |

The CISPA VM runs and the campaign are done by the research partner, using `docs/OPERATOR_GUIDE.md` and the release.

## Pause, 15 Dec 2026

Everything is pushed. `main` holds:
- the vendored Claude Code skills (superpowers 7.0.2 under MIT, graphify 0.8.4 under MIT);
- the project `CLAUDE.md`;
- the approved dashboard design (`docs/design/dashboard-mockup.html`);
- the binding results spec (`docs/RESULTS_SPEC.md`).

| Open work | Branch | State |
|---|---|---|
| Provider gateway | `m2/t1d-provider-upstreams` | One Important left: a nested Anthropic source can slip past the refusal check. |
| Strix adapter | `m3/t2-strix` | In final review. |
| PentAGI adapter | `m3/t3-pentagi` | In final review. |
| RedAmon adapter | `m3/t4-redamon` | Two Importants: OpenAI search models, and its capability sheet. |
| PentestGPT adapter | `m3/t6-pentestgpt` | In final review. |
| ARTEX adapter | `m3/t6b-artex` | One Important: crashed runs are labelled as tool-format failures. |
| Loopable campaign runner | `m3/t7-campaign` | Building, to `docs/RESULTS_SPEC.md`. |
| Results collection | `m3/t8-results` | Building, to `docs/RESULTS_SPEC.md`. |
| Inference and conclusions | `m3/t8b-analysis` | First implementation done. |
| Claude Code onboarding | `docs/claude-onboarding` | Fixing review findings. |

**Not started yet:**
- the control dashboard (to the approved design, plus the Analysis screen);
- the VM installer and operator guide;
- the shared base changes;
- final verification and the tagged release for the partner.
