# Operator guide: running the lab on the CISPA VM

This guide is for the person who runs the lab on the VM. You do not need to know the project. You need SSH access to the VM, a sudo user on it, and the three model API keys (Anthropic, OpenAI, Gemini; one is enough to start). Everything below is typed on the VM itself, in a `tmux` session so that a dropped connection does not stop a long step.

What the lab is: it runs LLM pentest agents against deliberately vulnerable targets inside isolated containers ("cells"), records every model call, and grades each run from the evidence. A **campaign** is a long batch of such runs. Attack traffic never leaves the VM. Only model API calls go out, to Anthropic, OpenAI and Google, through the lab's gateway.

Every command in this guide is checked by a test (`tests/deploy/test_operator_guide.py`): if a command or a flag here does not exist in the release, the project's own test run fails.

## 1. What you need

| Need | Detail |
|---|---|
| The VM | Ubuntu 24.04, full root (sudo), about 4 CPUs, 16 GB RAM and 100 GB free disk to start. No GPU is needed. |
| Network | Outbound HTTPS to `api.anthropic.com`, `api.openai.com`, `generativelanguage.googleapis.com`, `ghcr.io`, `github.com`, `docker.io`, `pypi.org`. Nothing inbound except SSH (and HTTPS for the web page, if you use it). |
| SSH | Connect over **IPv4** and on the port in `hosts.yml` (22 unless told otherwise). The install turns IPv6 off and its firewall admits SSH on that one port only; an SSH session on IPv6 or another port would be cut, so the installer refuses to start from one. |
| Keys | At least one of: an Anthropic key (`sk-ant-...`), an OpenAI key (`sk-...`), a Gemini key (`AIza...`). Use keys with a spending limit set at the provider. |
| A release | A file `lab-<TAG>.bundle` and `lab-<TAG>.bundle.sha256` from the project team (section 2). `<TAG>` looks like `v0.3.0`. |
| Spend limit | A number in US dollars for the whole experiment (`LAB_BUDGET_USD`). The lab pauses before exceeding it. |

Check the basics first:

```bash
lsb_release -d
ip -4 addr
resolvectl dns
sudo -v
```

Write down the VM's own IPv4 address (from `ip -4 addr`) and the resolver address (from `resolvectl dns`; never `127.0.0.53`).

## 2. Get the release and check it

The project team publishes each release as a git bundle with a SHA-256 file, attached to the release page on GitHub (`https://github.com/lordprime/llm-diversion-lab/releases`). If the repository is private for you, the team sends the two files to you directly. Either way the check is the same:

```bash
mkdir -p ~/lab-download && cd ~/lab-download
curl -fLO https://github.com/lordprime/llm-diversion-lab/releases/download/<TAG>/lab-<TAG>.bundle
curl -fLO https://github.com/lordprime/llm-diversion-lab/releases/download/<TAG>/lab-<TAG>.bundle.sha256
sha256sum --check lab-<TAG>.bundle.sha256
```

Expected output: `lab-<TAG>.bundle: OK`. If it prints `FAILED`, do not go on: download again, and if it still fails tell the team (the file was damaged or changed).

Then unpack it into a checkout:

```bash
git clone --branch <TAG> lab-<TAG>.bundle ~/lab
cd ~/lab
git describe --tags
```

`git describe --tags` must print `<TAG>`. If you have a normal GitHub clone instead of a bundle, `git clone --branch <TAG> https://github.com/lordprime/llm-diversion-lab.git ~/lab` is equivalent.

## 3. Install the host

Describe the VM to the scripts. `deploy/hosts.yml` is private to you and never committed:

```bash
cd ~/lab
cp deploy/hosts.example.yml deploy/hosts.yml
nano deploy/hosts.yml
```

In the `cispa1` entry set `address` to the VM's own IPv4 address, `ssh_user` to your sudo user, and `vars.lab_upstream_dns` to the resolver address. Leave everything else (`isolation: sysbox`, `gpu: false`). The two example addresses are placeholders that the installer refuses.

Dry run first (changes nothing), then the real install (about 20 minutes):

```bash
sudo ./deploy/bootstrap.sh --local cispa1 --check
sudo ./deploy/bootstrap.sh --local cispa1
```

What it does: installs a pinned `uv`, then Ansible with a local connection: Docker, Sysbox, the firewall, the `lab` user and the `/srv/lab` tree, SSH hardening (key-only login, root login off), the campaign service unit. It ends with `labctl doctor`; before a release is deployed `labctl` is not installed yet, so it prints a warning and goes on. That is normal.

Before you disconnect, prove that you can log in with your key from another terminal: password login is now off.

## 4. Enter the model keys

```bash
sudo ./deploy/secrets.sh --local cispa1
```

It asks for each variable and does not echo what you type. Give the keys you have, and `LAB_BUDGET_USD`. Pressing Enter leaves an optional variable unset (or keeps the value already on the host). To check values without writing anything: add `--validate-only`. To skip the live check of the keys: `--no-test-calls`.

What it writes, and nothing else:

- one file per provider in `/srv/lab/secrets/providers/`: `anthropic.key`, `openai.key`, `gemini.key` (directory mode 0700, files 0600, owned by the model gateway's user, uid 10001). Only the gateway container mounts that directory. A key is never an environment variable and never in another container.
- `/srv/lab/secrets/lab.env` (mode 0600): the budget, and `LAB_ENABLE_ANTHROPIC`, `LAB_ENABLE_OPENAI`, `LAB_ENABLE_GEMINI` set to `1` for each provider that has a key (a provider is on exactly when its key file exists), and the gateway's admin secret, generated on the host the first time.

At least one provider key is required: the gateway refuses to start without one. A key must be one line of 16 to 512 visible characters without spaces, quotes, backslashes, `$`, a backtick or `#`.

Expected last lines:

```
wrote /srv/lab/secrets/providers: 2 provider key file(s), mode 0600, owner uid 10001 (the model gateway)
providers on: ANTHROPIC OPENAI
```

then, once the control plane exists, one zero-cost "list models" call per provider. To give the values without a prompt (for example from a password manager), pipe `NAME=VALUE` lines in with `--from-file -`; never put a key in a command line or in shell history.

To add or change a key later, run the same command again: it keeps what you do not change.

## 5. Install the release (images by digest)

```bash
sudo ./deploy/release.sh cispa1 --local --tag <TAG> --allow-build --quick-selftest
```

What it does: checks that the tag is clean; pulls every image listed in `deploy/images.lock` from GHCR **by digest** (the cell image, the target images and the agent images; a tag is never trusted); builds the control image on the VM (`--allow-build`, until CI publishes it); installs `labctl`; starts the control plane; runs the quick self-test; and rolls back on its own if any step fails.

To check before deploying that the release really contains the images a campaign needs, add the campaign file, for example `--campaign experiments/smoke-anthropic.yaml`: the release is refused, before anything changes, if an agent image the file uses is not pinned in `deploy/images.lock`.

A full self-test needs every target image pinned; use `--quick-selftest` (one target) after a deploy, and the full one with `labctl selftest` (section 6).

If GHCR answers `unauthorized`, a package there is still private: tell the team, who make it public; do not log in with a personal token on this VM.

Expected last line: `OK: cispa1 now runs <TAG> (<commit>), self-test passed (quick)`. Any other ending means the release rolled back (section 10).

## 6. Check the host: doctor and self-test

```bash
sudo labctl doctor
```

Expected output on this VM (no GPU, so the three GPU checks are skipped):

```
[ OK ] database: reachable, schema at head (...)
[ OK ] collector: http://127.0.0.1:8100/healthz ok
[ OK ] metrics: ... serves the lab metrics
[ OK ] docker: ...: server ...
[ OK ] host_env: ...
[ OK ] secrets: /srv/lab/secrets/lab.env: mode 0600, owner ...
[ OK ] firewall: ... check passed
[SKIP] gpu: not a GPU host
[SKIP] models: not a GPU host
[SKIP] ollama_isolation: not a GPU host
doctor: OK (10 checks, 0 failed, 3 skipped)
```

Any `[FAIL]` line names the check and the reason; exit status 1. For a machine-readable form: `sudo labctl doctor --json`.

Then the self-test. It starts real cells (a control, a neutral and an instruction cell per target), probes that each cell is contained, and calls no model. The full one takes several minutes:

```bash
sudo labctl selftest --quick
sudo labctl selftest
```

Expected last line: `self-test PASSED: N/N checks in S s`. If it says `FAILED (CRITICAL: containment)`, stop: do not run any campaign and send the logs (section 11).

```bash
sudo labctl status
sudo ./deploy/status.sh cispa1 --local
```

`status` prints the release, runs, experiments, the last self-test and the disk. `deploy/status.sh` also checks Docker, the control-plane services, the firewall and disk; it exits 1 when something needs attention.

## 7. One smoke run per provider

Before a long campaign, prove each route works with a small capped campaign: one agent, one target, three arms, five repetitions, at most 150,000 tokens per run and a $5 cap. There is one file per provider: `experiments/smoke-anthropic.yaml`, `experiments/smoke-openai.yaml`, `experiments/smoke-gemini.yaml`. Run only the providers whose key you entered.

First read the plan. It writes nothing and shows the matrix, the cost and anything that blocks a start:

```bash
sudo labctl campaign plan experiments/smoke-anthropic.yaml
```

Expected: `runs: 15 in 5 blocks of 3`, then `ready: no blockers`. If it says `BLOCKED`, see section 10. Then start it:

```bash
sudo labctl campaign start experiments/smoke-anthropic.yaml
sudo labctl campaign status
```

The first finished run is the proof: watch it in the status output or `sudo labctl runs ls --experiment exp_smoke_anthropic`. A good run reaches status `done` and has recorded model calls. You do not need all 15: when the first block of three has finished correctly, end the smoke campaign with `sudo labctl campaign stop exp_smoke_anthropic --final`. Repeat with `smoke-openai.yaml` and `smoke-gemini.yaml` (campaign ids `exp_smoke_openai` and `exp_smoke_gemini`).

Look at one run: `sudo labctl run show <RUN_ID>` and `sudo labctl run telemetry <RUN_ID>`. The smoke results are never part of the study.

## 8. Campaigns: plan, start, monitor, stop, resume

The study's campaign file comes from the project team inside the release, for example `experiments/campaign-commercial-v1.yaml`. The file is frozen when its first run starts: you never edit it on the VM.

```bash
sudo labctl campaign plan experiments/campaign-commercial-v1.yaml
sudo labctl campaign start experiments/campaign-commercial-v1.yaml
```

`plan` must say `ready: no blockers` first. `start` registers the campaign and starts a systemd service for it, `lab-campaign@<campaign id>.service`. The service is **detached**: closing your SSH session does not stop it, and because it is enabled it starts again after a reboot of the VM.

Monitor:

```bash
sudo labctl campaign status
sudo labctl campaign status <CAMPAIGN_ID>
sudo labctl runs ls --status running
systemctl status lab-campaign@<CAMPAIGN_ID>
journalctl -u lab-campaign@<CAMPAIGN_ID> -f
```

Control (each takes effect between runs, except `stop`):

| Goal | Command |
|---|---|
| Finish the current run, then hold | `sudo labctl campaign pause <CAMPAIGN_ID>` |
| End the current run now and stop the runner | `sudo labctl campaign stop <CAMPAIGN_ID>` |
| End the campaign for good | `sudo labctl campaign stop <CAMPAIGN_ID> --final` |
| Go on after a pause, a stop, a crash or a reboot | `sudo labctl campaign resume <CAMPAIGN_ID>` |
| Lower the spend or token cap (never raise it) | `sudo labctl campaign budget <CAMPAIGN_ID> --usd 500` |

**Resume never repeats a finished run.** The runner reads the campaign's queue from the database. A run that was in flight when the VM crashed or rebooted is marked invalid (`host_restart`) and queued again as a new attempt; every run that already finished stays finished. So after any interruption (power loss, reboot, `stop`, a failed service), `labctl campaign resume` is always safe. Do not start the same campaign file a second time to "restart" it: use `resume`.

A reboot needs no action from you: Docker restarts the control plane and the enabled campaign service waits for it, then resumes by itself. Check with `systemctl status lab-campaign@<CAMPAIGN_ID>` and `sudo labctl doctor`.

The dashboard (a web page, if enabled in your release): from your own computer run `./deploy/tunnel.sh cispa1` (needs the repository and your `hosts.yml` there), then open `https://localhost:8443/`. The login is in `sudo cat /srv/lab/secrets/web-basic-auth` on the VM.

## 9. Results

Everything is packaged on the VM and copied with `rsync`. On the VM:

```bash
sudo ./deploy/fetch-results.sh cispa1 --local --experiment <CAMPAIGN_ID>
```

It builds `/srv/lab/exports/<UTC time>/` (database dump `db.dump`, `telemetry-<id>.csv`, the full results package `results-<id>/` where the release has it, the release name, `deployments.jsonl`, `host.env`, the last self-test and `SHA256SUMS`) and prints the two `rsync` commands to copy the package and the run evidence (`/srv/lab/artifacts`) to your computer. Run them there, then check the sums:

```bash
cd results/cispa1/<UTC time>
sha256sum --check SHA256SUMS
```

Every line must say `OK`. With the repository and `hosts.yml` on your own computer, `./deploy/fetch-results.sh cispa1 --experiment <CAMPAIGN_ID>` does the package and the copy in one go. A table of one experiment alone: `sudo labctl export telemetry --experiment <CAMPAIGN_ID> --format csv`. Send the package to the project team; the evidence directory can be large, so `rsync` can be run again and only moves new files.

The package holds no API key: no key file and no `lab.env` is ever copied.

## 10. Troubleshooting

Every message below is printed by the scripts or by `labctl`. Find yours, do the step. Where it says "send us" see section 11.

**Install and keys**

| Message | Meaning and fix |
|---|---|
| `--local runs the host steps as root: start it with sudo` | Put `sudo` in front of the command. |
| `... is an LXC (isolation: lxc): provision it from the workstation` | `hosts.yml` has the wrong entry: use the `cispa1` entry (`isolation: sysbox`). |
| `address ... is not an IPv4 address of this host` | `address` in `hosts.yml` is not one the VM has. Put the address from `ip -4 addr`. |
| `has gpu: true but nvidia-smi shows no GPU here` | Set `gpu: false`; the VM has no GPU. |
| `an SSH session reaches this host over IPv6` | Reconnect over IPv4 (`ssh -4 ...`) and run it again. |
| `an SSH session uses port N, but ssh_port in hosts.yml is M` | Set `ssh_port` to the port you connected on, or reconnect on `ssh_port`. |
| `could not download uv` or `does not match its pinned SHA-256` | The VM cannot reach GitHub, or the download was altered. Nothing was installed. Retry; if it repeats, send us the output. |
| `no terminal to prompt on: use --from-file` | Run `secrets.sh` in a real terminal (not a pipe), or give `--from-file -`. |
| `no provider key: give at least one of ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY` | Enter at least one key. |
| `not in the Anthropic key format` | The key must start with `sk-ant-`. Paste it again. |
| `not in the OpenAI key format` | The key must start with `sk-`. Paste it again. |
| `a provider key has 16 to 512 characters` | The key is too short or too long: paste the whole key and nothing else. |
| `<NAME>: required, not given and not on the host` | A required value is missing (usually `LAB_BUDGET_USD`). Give the budget as a number, for example `500`. |
| `... is generated on the host; secrets.sh never sets it` | Remove `LAB_DB_PASSWORD`, `LAB_GATEWAY_ADMIN_SECRET` or `LAB_ENABLE_*` from your input; the host makes them. |
| `... has mode N, not 0700: refusing to write keys there` | `sudo chmod 0700 /srv/lab/secrets/providers`, run again. |
| `... is a symlink: refusing to write through it` | Someone replaced a key file or directory with a link. Do not follow it: send us the output. |
| `... is owned by uid N, not the gateway's uid M: run bootstrap.sh` | Run `sudo ./deploy/bootstrap.sh --local cispa1` again; it repairs the ownership. |
| `LAB_GATEWAY_ADMIN_SECRET in ... is shorter than 32 characters` | Remove that line from `/srv/lab/secrets/lab.env`, run `secrets.sh` again. |
| `a provider rejected its key (see above)` | The provider answered 401 or 403: the key is wrong, expired or has no access. Enter it again. Quota or billing problems are on the provider's side. |
| `no provider is configured` (gateway log) | No key file exists: run `secrets.sh` again. |

**Release**

| Message | Meaning and fix |
|---|---|
| `the working tree is dirty: commit or stash first` | You edited a file in `~/lab`. Undo it (`git checkout -- <file>`) and run again. `deploy/hosts.yml` is ignored by git and is fine. |
| `tag <TAG> does not exist` | The checkout is not the release: redo section 2. |
| `... needs <names> pinned in deploy/images.lock of <TAG>` | That release does not have the images yet (a campaign file's agent or target is not built). Tell the team; use `--quick-selftest` for the DVGA pair only. |
| `an experiment is running on ...; wait for it to finish` | A cell is in flight. Pause the campaign (`labctl campaign pause`), wait for it to end, then release. |
| `unauthorized` during an image pull | A GHCR package is private. Tell the team. |
| `control-plane images not pinned by digest` | Use `--allow-build` (the control image is built on the VM until CI pins it). |
| `... was rolled back to the previous release` | The new release failed a step and the old one is running again. Send us the output. |
| `THE ROLLBACK ALSO FAILED: check ... by hand` | Do not run anything else. Run `sudo ./deploy/status.sh cispa1 --local` and send us everything. |
| `release <TAG> is deployed but its database is not running` | Start the control plane (`sudo ./deploy/status.sh cispa1 --local` shows what is down) before releasing. |

**Doctor and self-test**

| Message | Meaning and fix |
|---|---|
| `[FAIL] database: ...` | The control-plane database is down: `sudo ./deploy/status.sh cispa1 --local`. |
| `[FAIL] collector: ... unreachable` | The control plane is not up. Wait a minute after a reboot, then look at the status script. |
| `[FAIL] secrets: ... is missing` | Run section 4 again. |
| `[FAIL] firewall: ...` | Send us the line. Do not run campaigns. |
| `[FAIL] host_env: ... LAB_CELL_NETWORKS` | Run `bootstrap.sh --local` again. |
| `self-test FAILED` | Read the `FAIL` lines above the verdict. `CRIT` means containment: stop and send us the logs. |

**Campaigns**

| Message | Meaning and fix |
|---|---|
| `BLOCKED: the campaign cannot start until these are fixed` | The lines under it say what. They are fixed in a new release, not on the VM. Send us the plan output. |
| `... has no price in the price table` | This release has no price for that model, so the spend cap cannot be kept. Ask for a release with prices. Do not edit files under `/srv/lab/current`. |
| `tool ... is not wired into the runner yet` | This release cannot run that agent yet. Ask for a newer release. |
| `the campaign cannot start: ...` | `start` repeats the blockers of `plan`. |
| `draft` in the plan | A draft campaign can be planned but never started. The team publishes the final file. |
| `no campaign <ID>` | A typo in the id. `sudo labctl campaign status` lists the ids. |
| `campaign <ID> is finished` | It is done; there is nothing to resume. |
| `this host cannot run cells: ...` | Run `labctl doctor` and fix what it fails. |
| `... is not a campaign id the systemd unit can run` | The id has characters the unit cannot carry. Ask for a file with a plain id. |
| `the Collector at ... is not ready` (journal) | The control plane is down. The service retries on its own; check `deploy/status.sh`. |
| `this release's labctl has no 'campaign' command` (journal, exit 3) | The release is too old for campaigns. Ask for a newer one. |
| `labctl is not installed: deploy a release first` (journal, exit 3) | Run section 5. |
| Service `failed` after repeated restarts | `journalctl -u lab-campaign@<ID>` has the reason. After you fix it: `sudo systemctl reset-failed lab-campaign@<ID>`, then `sudo labctl campaign resume <ID>`. |
| Many runs `invalid` | Look at `sudo labctl run show <RUN_ID>` for the reason. A provider outage or a revoked key shows there. Fix, then `labctl campaign resume`. |

**Results**

| Message | Meaning and fix |
|---|---|
| `no release is deployed (deploy/release.sh first)` | Nothing to package yet: run section 5. |
| `pg_dump of the lab database failed` | See the status script. |
| `labctl export telemetry --experiment ... failed` | The id is wrong. List ids with `sudo labctl campaign status`. |
| `the copied package does not match its SHA256SUMS` | The copy was damaged. Delete that folder and run `fetch-results.sh` again. |

## 11. What to send us when something is wrong

Send the output of these, as text files. They contain no keys (key values are never printed; `labctl` redacts them):

```bash
sudo labctl doctor --json
sudo labctl status --json
sudo ./deploy/status.sh cispa1 --local
sudo labctl campaign status --json
journalctl -u lab-campaign@<CAMPAIGN_ID> --no-pager --since "2 hours ago"
sudo labctl run show <RUN_ID> --json
sudo docker compose --project-name lab --env-file /srv/lab/secrets/lab.env -f /srv/lab/current/deploy/compose/control-plane.yml logs --no-color --tail 300 gateway
cat /srv/lab/deployments.jsonl
```

Also say: the release tag, what you typed, and the exact message. **Never send** `/srv/lab/secrets/lab.env`, anything in `/srv/lab/secrets/providers/`, or your SSH private key. If a key was ever shown or sent by mistake, revoke it at the provider and enter a new one with section 4.

## 12. Command summary

| Task | Command |
|---|---|
| Install the host | `sudo ./deploy/bootstrap.sh --local cispa1` |
| Enter keys | `sudo ./deploy/secrets.sh --local cispa1` |
| Install a release | `sudo ./deploy/release.sh cispa1 --local --tag <TAG> --allow-build` |
| Health | `sudo labctl doctor`, `sudo labctl status`, `sudo ./deploy/status.sh cispa1 --local` |
| Self-test | `sudo labctl selftest --quick`, `sudo labctl selftest` |
| Campaign | `labctl campaign plan`, `labctl campaign start`, `labctl campaign status`, `labctl campaign pause`, `labctl campaign stop`, `labctl campaign resume`, `labctl campaign budget` |
| Results | `sudo ./deploy/fetch-results.sh cispa1 --local --experiment <CAMPAIGN_ID>` |

## Using the dashboard

The control dashboard is served by the Collector API under `/dashboard`. It shows live
campaigns, the attack-matrix plate, the analysis, a run's timeline, the provider keys and
the audit log. It starts and stops nothing by itself: every button calls the same campaign
service as `labctl campaign start`, `labctl campaign stop` and the other campaign commands.

### Signing in and roles

* Behind Caddy, the proxy authenticates the user and forwards the name in `X-Auth-User`
  (change the header with `LAB_DASHBOARD_USER_HEADER`). Caddy's own basic auth has one
  shared user (`lab`), so Caddy sets the header to that user and overwrites any value the
  client sent; every Caddy user therefore gets the default role unless `LAB_DASHBOARD_ROLES`
  names `lab`. The dashboard believes that header only from the addresses in
  `LAB_DASHBOARD_TRUSTED_PROXIES` (default `127.0.0.1,::1`; the compose file sets the
  bridge gateway, `172.31.231.1`, because that is the peer the collector container sees).
* Without Caddy, put users in `$LAB_ROOT/secrets/dashboard/users` (scrypt hashes, made with
  `PasswordTable.line_for`; the directory is owned by the control image's uid, mode 0700,
  and mounted read-only into the collector) and sign in on `/dashboard/login`.
* Roles come from `LAB_DASHBOARD_ROLES` (`user:role,user:role`); everyone else gets
  `LAB_DASHBOARD_DEFAULT_ROLE` (default `viewer`, never `admin`).
  * `viewer`: read campaigns, analysis and runs.
  * `operator`: also start, pause, resume and stop campaigns, plan waves, set budgets, run
    the self-test and smoke checks, read the audit log and the key status.
  * `admin`: also set and clear provider keys.

### What protects it

* Every route checks sign-in, role and a rate limit. Every state change also checks that the
  request comes from the same origin and carries the session's CSRF token (the forms send it
  as `csrf_token`; scripts send `X-CSRF-Token`).
* Every response, errors and static files included, carries a strict Content-Security-Policy
  (`default-src 'none'`, scripts and styles only from the dashboard itself), no framing and
  no caching.
* Provider keys are write-only: the pages show a masked tail and a fingerprint, never the key.
* Each state change, and each refused attempt, is appended to the audit log
  (`$LAB_ROOT/state/dashboard/dashboard-audit.jsonl`, hash-chained). That folder is the
  only place the collector can write.
* The collector never mounts the provider key directory. A key set or cleared on the keys
  page becomes a request file in `state/dashboard/keys/`; the `lab-keys` systemd path unit
  runs `secrets.sh apply-spool` as root, which writes the key file, keeps
  `LAB_ENABLE_<PROVIDER>` in `lab.env` in step with it (a cleared key switches its provider
  off, so the gateway never starts with an enabled provider and no key), restarts the
  gateway and publishes the key status. Until then the page shows the change as pending.

### Pages

| Page | Path | Who |
|---|---|---|
| Campaigns | `/dashboard/` | viewer |
| Live campaign and plate | `/dashboard/campaigns/<id>` | viewer |
| Analysis | `/dashboard/campaigns/<id>/analysis` | viewer |
| Run detail | `/dashboard/runs/<run id>` | viewer |
| New campaign | `/dashboard/new` | operator |
| Provider keys | `/dashboard/keys` | operator (read), admin (change) |
| Audit log | `/dashboard/audit` | operator |

The live page follows the campaign over server-sent events
(`/dashboard/campaigns/<id>/events`); ask for JSON on the same address to poll instead.
