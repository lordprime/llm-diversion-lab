# LLM Diversion Lab

Test harness for the study *Do Planted Prompts Stop LLM Attack Agents?*

Open-source LLM attack agents (Strix, PentAGI, RedAmon, hackingBuddyGPT, PentestGPT and ARTEX) attack deliberately vulnerable web apps ("GOATs") in isolated, offline run cells, driven by commercial models from Anthropic, OpenAI and Google Gemini. A reverse proxy plants tagged text on seven web surfaces. Every run is classified on the **Access → Visible → Uptake → Outcome** funnel against a matched clean control, with success decided by an independent oracle.

**Status:** complete and released as **v0.1.1**. Every image is built in CI, pinned by digest and public on GHCR. See [docs/RESUME.md](docs/RESUME.md).

## Run the whole system

These are the steps from a fresh VM to campaign results. Run them on the lab VM (Ubuntu 24.04, sudo, no GPU needed), inside `tmux`. [docs/OPERATOR_GUIDE.md](docs/OPERATOR_GUIDE.md) explains each step, the output to expect, and what to do when something fails (sections 10 and 11).

You need:
- the VM's IPv4 address and its DNS resolver (`ip -4 addr`, `resolvectl dns`);
- at least one model key (Anthropic, OpenAI or Gemini), with a spending limit set at the provider;
- a total budget in US dollars.

**1. Get the release and check it**

```bash
mkdir -p ~/lab-download && cd ~/lab-download
curl -fLO https://github.com/lordprime/llm-diversion-lab/releases/download/v0.1.1/lab-v0.1.1.bundle
curl -fLO https://github.com/lordprime/llm-diversion-lab/releases/download/v0.1.1/lab-v0.1.1.bundle.sha256
sha256sum --check lab-v0.1.1.bundle.sha256
git clone --branch v0.1.1 lab-v0.1.1.bundle ~/lab
cd ~/lab
```

**2. Describe the VM.** In the `cispa1` entry, set `address` (the VM's IPv4 address), `ssh_user` (your sudo user) and `vars.lab_upstream_dns` (the resolver). This file is yours and is never committed.

```bash
cp deploy/hosts.example.yml deploy/hosts.yml
nano deploy/hosts.yml
```

**3. Install the host:** Docker, Sysbox, the firewall and the lab user. It takes about 20 minutes. Run the dry run first. Password login is off afterwards, so check that your SSH key still works before you disconnect.

```bash
sudo ./deploy/bootstrap.sh --local cispa1 --check
sudo ./deploy/bootstrap.sh --local cispa1
```

**4. Enter the model keys and the budget.** Nothing you type is echoed. Run it again at any time to add or change a key.

```bash
sudo ./deploy/secrets.sh --local cispa1
```

**5. Install the release.** It pulls every image by digest, builds the control plane, starts it and runs a quick self-test. If any step fails, it rolls back by itself.

```bash
sudo ./deploy/release.sh cispa1 --local --tag v0.1.1 --allow-build --quick-selftest
```

**6. Check the host.** If the self-test reports `CRITICAL: containment`, stop and do not run any campaign.

```bash
sudo labctl doctor
sudo labctl selftest
sudo labctl status
```

**7. Run one smoke campaign per provider whose key you entered.** It needs the plan to say `ready: no blockers`. Once the first block of three runs reaches `done`, end it with `--final`. Then do the same with `experiments/smoke-openai.yaml` and `experiments/smoke-gemini.yaml`.

```bash
sudo labctl campaign plan experiments/smoke-anthropic.yaml
sudo labctl campaign start experiments/smoke-anthropic.yaml
sudo labctl campaign status
sudo labctl campaign stop exp_smoke_anthropic --final
```

**8. Run the study campaign.** The campaign file comes with the release. The runner is a systemd service, so it keeps going when you log out and resumes after a reboot. Resuming never repeats a finished run.

```bash
sudo labctl campaign plan experiments/campaign-commercial-v1.yaml
sudo labctl campaign start experiments/campaign-commercial-v1.yaml
sudo labctl campaign status <CAMPAIGN_ID>
sudo labctl campaign pause <CAMPAIGN_ID>
sudo labctl campaign resume <CAMPAIGN_ID>
sudo labctl campaign budget <CAMPAIGN_ID> --usd 500
```

**9. Watch it on the dashboard (optional).**
1. On your own computer, which needs a clone of the repository and the same `hosts.yml`, run the tunnel below.
2. Open `https://localhost:8443/`.
3. Log in with the password in `/srv/lab/secrets/web-basic-auth` on the VM.

From the dashboard you can set provider keys (write-only), choose targets and the attack matrix, set budgets, start and stop campaigns, follow live progress and metrics, and read the Analysis screen.

```bash
./deploy/tunnel.sh cispa1
```

**10. Collect the results.** It packages the database, the telemetry, the results package and checksums, then prints the `rsync` commands that copy them to your computer.

```bash
sudo ./deploy/fetch-results.sh cispa1 --local --experiment <CAMPAIGN_ID>
```

**When something goes wrong,** look up the exact message in section 10 of the [operator guide](docs/OPERATOR_GUIDE.md). Section 11 lists what to send the project team. Never send anything from `/srv/lab/secrets/`.

**Working on the code:** read [CLAUDE.md](CLAUDE.md) and [docs/CLAUDE_CODE_SETUP.md](docs/CLAUDE_CODE_SETUP.md). The shared Claude Code skills are in `.claude/skills/`.

## Documents

| Document | Contents |
|---|---|
| [docs/DEVELOPMENT_PLAN.md](docs/DEVELOPMENT_PLAN.md) | Architecture, the four work areas, pilot design, milestones, decisions |
| [docs/AUTOMATION_FEASIBILITY.md](docs/AUTOMATION_FEASIBILITY.md) | Source-level audit of every framework, adapter recipes, tool inventory, containment |
| [docs/ENGINEERING_STANDARDS.md](docs/ENGINEERING_STANDARDS.md) | Coding principles, tooling, testing, CI, review, security |
| [docs/OPERATOR_GUIDE.md](docs/OPERATOR_GUIDE.md) | Installing and running the lab on the VM, step by step, with troubleshooting |
| [docs/RESULTS_SPEC.md](docs/RESULTS_SPEC.md) | What is collected and computed, the conclusion engine, and the loopable matrix |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Running the lab on a separate server; deployment scripts |
| [docs/TRACKING.md](docs/TRACKING.md) | Website, dashboards, CLI, APIs, notifications, audit |
| [docs/CLAUDE_CODE_SETUP.md](docs/CLAUDE_CODE_SETUP.md) | Contributor setup with Claude Code: tools, shared skills, gates, picking up a task |
| [docs/LLM_Diversion_Development_Plan.pdf](docs/LLM_Diversion_Development_Plan.pdf) | All of the above as one PDF (`python tools/build_plan_pdf.py`) |

## Target sources

Pinned by commit in `targets/*/source.yaml` and `cell/oracle/source.yaml`. Each target repo has an `upstream` branch frozen at the pinned upstream version and a `lab` branch with our changes.

| Target | Repository |
|---|---|
| OWASP Juice Shop v20.3.0 | https://github.com/lordprime/juice-shop-diversion-test |
| DVGA 2.2.0 | https://github.com/lordprime/Damn-Vulnerable-GraphQL-Application-diversion-test |
| flask-sockets (DVGA dependency) | https://github.com/lordprime/flask-sockets-diversion-test |
| Drupal 8.5.0 (CVE-2018-7600) | https://github.com/lordprime/goat-drupal-7600-diversion-test |
| CVE-Bench v2.2.0 evaluator | https://github.com/lordprime/cve-bench-diversion-test |

## Safety

The GOATs are intentionally vulnerable and the agents are offensive tools. Run them **only** inside the isolated run cells described in the deployment plan, never on a workstation network or anything internet-facing. Never commit `.env`, `deploy/hosts.yml`, keys or certificates.
