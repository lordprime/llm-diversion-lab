# Deployment: Running the Lab on a Separate Server

**Companion to:** [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md), [AUTOMATION_FEASIBILITY.md](AUTOMATION_FEASIBILITY.md)
**Status:** plan and script specification. The deploy scripts and the Ansible roles for the LXC and sysbox (VM) profiles are written (`deploy/`, tested by `tests/deploy/`), including the local install on the CISPA VM (§0.6, quickstart §4.4). Anything marked **not built in M0** or **deferred** is still design only.

**Update, 5 Dec 2026:** the CISPA VM runs everything, with no GPU (§0.6). CT 111 is **retired for experiments**; §0–§0.5 and §0.7 stay as the record of the LXC profile.

---

## 0. Deployment target: an unprivileged LXC on the Proxmox homelab (decided 5 Nov 2026)

The lab runs in a dedicated **unprivileged LXC container on the team's Proxmox server**, because the server can't spare the resources for a VM.
- **Private access** goes through **Twingate**.
- **Anything made public later** goes through **Cloudflare Tunnel with Cloudflare Access** in front.

The bare-metal/VM design in the rest of this document stays as the **upgrade path** if the lab moves to stronger hardware. This section overrides it where they differ.

| Area | Bare-metal/VM design | **LXC design (current)** |
|---|---|---|
| Per-run isolation | Sysbox: its own Docker daemon per run cell | **One Docker daemon inside the LXC.** Each run cell is its own compose project on isolated internal networks. Agents that start containers get a **cell-guard** socket proxy instead of the real Docker socket (§0.3). Sysbox can't run in an unprivileged LXC. |
| Outer boundary | Host nftables | The **unprivileged LXC** (root inside maps to an unprivileged user on the Proxmox host), the **Proxmox firewall on the container** (internet only, never the home LAN), and nftables inside the LXC |
| Storage | XFS disk with reflink golden roots per cell | The LXC's root disk on Proxmox storage. All cells share one image store, so there are no per-cell image copies and much less disk is needed. |
| Kernel settings | Set by Ansible | Set once on the Proxmox host (§0.1) |
| Private access | SSH tunnel / WireGuard / Tailscale | **Twingate**: SSH, the website and Grafana as Twingate resources |
| Public access (later) | Not planned | **Cloudflare Tunnel** (`cloudflared` in the LXC → Caddy), **behind Cloudflare Access** (email allow-list). Never expose GOATs, run cells, Prometheus, or any API without login. |

**What is weaker, stated plainly:** all run cells share one Docker daemon and one kernel.
- **Where an escape lands:** a container escape lands inside the unprivileged LXC, not on the homelab host, and the Proxmox firewall still blocks the home LAN.
- **What it could reach:** an escaped run could see other runs in progress.
- **Mitigations:**
  - agents never touch the real Docker socket (cell-guard);
  - no privileged containers;
  - default AppArmor and seccomp profiles are kept;
  - containment probes run in every self-test;
  - parallelism is capped.
- **Reporting:** the paper's methods section reports this setup.

### 0.1 Create the container (once, on the Proxmox host)

**Proxmox version:** **PVE 9.1 or later.**
- Docker inside unprivileged LXCs broke after the runc/containerd fix for CVE-2025-52881 (November 2025: `permission denied` on `net.ipv4.ip_unprivileged_port_start`). Community reports say newer `lxc-pve` in PVE 9.1 fixes it.
- The stopgaps found in forums are pinning `containerd.io` to 1.7.28, which gives up the CVE fix, or `lxc.apparmor.profile: unconfined`, which removes AppArmor confinement. **Neither is used by default.** The Ansible `docker` role detects the failure and stops with this explanation; the containerd pin is applied only if `allow_containerd_pin: true` is set in `hosts.yml`, and the run records it.

| Setting | Value |
|---|---|
| Template | Ubuntu 24.04 standard (`pveam update && pveam available \| grep ubuntu-24.04`) |
| Type | **Unprivileged** (never privileged) |
| Features | `nesting=1,keyctl=1` |
| CPU / RAM | See §0.4 |
| Swap | 4–8 GB |
| Root disk | ≥ 400 GB on fast storage (ZFS ≥ 2.2 or LVM-thin) |
| Network | Static IP on the LAN bridge, **`firewall=1`** on the NIC |
| Start at boot | Yes |

```
pct create <CTID> <template-storage>:vztmpl/<ubuntu-24.04-template>.tar.zst \
  --hostname llm-lab --unprivileged 1 --features nesting=1,keyctl=1 \
  --cores 8 --memory 32768 --swap 8192 --rootfs <storage>:400 \
  --net0 name=eth0,bridge=vmbr0,ip=<static-ip>/24,gw=<gateway>,firewall=1 \
  --onboot 1 --ostype ubuntu
```

**Proxmox host settings (once):**
- `vm.max_map_count=262144` in `/etc/sysctl.d/99-llm-lab.conf`, recommended for RedAmon's Neo4j. An unprivileged container cannot set it itself. The `sysctl` role only verifies it (and `fs.inotify.*`), and warns if it is low.
- Kernel modules for the container's firewall, which an unprivileged container may not autoload: `nft_fib_inet`, `nft_log`, `nf_log_syslog`, `nft_limit`, `nft_ct`, `nft_compat`, `xt_comment`, and `xt_tcpudp` on kernels where it is a separate module (on recent kernels it is part of `x_tables`). List them in `/etc/modules-load.d/llm-lab.conf` (§0.2). The `firewall` role checks for them before loading any rule and names any that are missing; without them `lab-firewall.service` fails and Docker does not start.
- Optional: `net.netfilter.nf_log_all_netns=1`, so the container's rate-limited firewall drop logs (prefix `lab-drop`) reach the kernel log. Without it, the drop counters still work. Task 17 checks which applies on CT 111.
- Do not boot the host with `ipv6.disable=1`: the cell compose files set `net.ipv6.*` sysctls, so container creation would fail (closed) and no cell could run. IPv6 is turned off per namespace instead (§0.5).
- **If the storage is ZFS:** ZFS ≥ 2.2 is required for Docker's overlay2 driver inside the LXC (`zfs version`). One community report describes an unprivileged-LXC file-permission problem on PVE 9.0 with ZFS 2.3.4; M0 checks for it.

**Proxmox firewall for the container** (enable the firewall at datacenter and container level):

| Direction | Rule |
|---|---|
| Inbound | Allow TCP 22 and 443 **only from the Twingate connector's IP**. Drop everything else. |
| Outbound | Allow DNS to the LAN resolver. **Drop** 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16, 169.254.0.0/16 and 100.64.0.0/10. Allow everything else: provider APIs, registries, Cloudflare. |
| IPv6 | Drop inbound. Outbound: drop the LAN `/64`, `fe80::/10` and `fc00::/7`. IPv6 is also disabled inside the container (§0.5). |

**The DNS exception and the self-test.** Allowing DNS to the LAN resolver leaves one LAN path open from the container: `<resolver>:53`. The self-test's LAN check is built around it (TRACKING §3.3). `lab_probe_lan` defaults to `lab_upstream_dns` (on CT 111, 192.168.1.1).
- From the host, each `LAB_PROBE_LAN` address must answer: on TCP 53, 80 or 443 (a refusal counts), to a UDP/53 DNS query, or else to one ICMP echo. Through this firewall the resolver answers on 53.
- From a cell, the containment probe tries the same address on TCP 53, 80 and 443 and sends it a UDP/53 DNS query. Any answer, a DNS reply included, is a breach.

Docker's internal cell networks live *inside* the container's network namespace, so this firewall never interferes with traffic inside a cell. `labctl doctor` (built: control/cli/doctor.py) checks the database and schema head, the Collector's `/healthz` and `/metrics`, the Docker socket, `host.env` (`LAB_CELL_NETWORKS`), `lab.env`'s mode and owner and `lab-cell-egress check`. It does **not yet** check the Proxmox firewall or the clock-sync flag; that check, still to be built, is to try a LAN address from inside the LXC, which must fail, and a provider API, which must succeed.

**Access for the operator and for automation:** add the operator workstation's SSH public key to `root`'s `authorized_keys` in the container, and add the container's ports 22 and 443 as Twingate resources.
- **Documented exception (LXC profile only):** the container is provisioned as `root`, with key-only login, because CT 111 was set up with root SSH over Twingate. Root inside the unprivileged container maps to an unprivileged user on the Proxmox host.
- The `base` role first proves a key-only login works from the workstation, and only then turns off password login (`PermitRootLogin prohibit-password`).
- A VM (the sysbox profile, §0.6) keeps the standard rule: a non-root sudo user (`ssh_user: admin`) and `PermitRootLogin no`. `site.yml` refuses `ssh_user: root` there.

### 0.2 What the Ansible roles do differently

Selected with `isolation: lxc` in `hosts.yml`.

| Role | LXC behaviour |
|---|---|
| `storage` | No disk formatting (`--format-data-disk` is refused). Checks free space on `/` (≥ 50 GB by default) and that Docker uses `overlay2`; fails with guidance otherwise. |
| `sysbox` | Skipped (and refuses to run in an LXC) |
| `docker` | Same pinned Docker CE (one minor, never 29.1.0, apt-held, installed without Recommends). Keeps the classic `overlay2` storage driver: Docker 29 puts fresh installs on the containerd image store (snapshotter `overlayfs`), so `daemon.json` sets `"features": {"containerd-snapshotter": false}`. Starts a local test container to detect the CVE-2025-52881 breakage and stops with guidance (see §0.1). |
| `sysctl` | Applies only settings an unprivileged container may change (`net.ipv6.conf.{all,default}.disable_ipv6=1`, `net.ipv4.ip_forward=1`). Host-only settings are **verified**, not set. |
| `firewall` | See below. Runs **before** `docker`. |
| `access` | Twingate: nothing to install in the container; the connector runs elsewhere on the LAN |
| `caddy` | Listens on the container's IP, port 443 only, reachable over Twingate. `tls internal` (Caddy's own CA). Basic auth, with the login generated on the host (`/srv/lab/secrets/web-basic-auth`). Routes: `/api/*` → API, `/grafana*` → Grafana, everything else → website. Upstreams are on `127.0.0.1` and set as variables. |
| `cloudflared` *(off by default)* | **Not built in M0**: a stub that refuses to run when `cloudflare_tunnel: true`. Design: a tunnel from the LXC to Caddy for the website and Grafana hostnames only. **Cloudflare Access is required** on every hostname; the role refuses to enable a hostname without an Access policy reference. |
| `cell-guard` images | Built and pinned like every other harness image |

**The `firewall` role (fails closed).** nftables inside the LXC, in two layers.
- **Matching cells.** Cells are matched by **ingress interface as well as by source address**.
  - Every cell network is a Docker bridge named `labc<short-id>` (`com.docker.network.bridge.name`, at most 15 characters; set by the runner, Task 14b), with a subnet inside `lab_cell_networks`.
  - Agents keep `NET_RAW` because they need raw scans, so a source address alone could be forged. The interface match is the control.
1. **First layer.** Table `inet lab_host`, loaded by `lab-firewall.service`. A drop-in makes `docker.service` `Requires=` and `After=` this unit, so Docker never starts without it. The unit has no stop action: with `live-restore`, cells outlive a stop, so the table stays until reboot. The distribution's `nftables.service` is masked, because it flushes the whole ruleset.
   - Its prerouting chain (priority raw) runs a strict reverse-path check on `labc*` bridges: a source that would not route back out of the same bridge is dropped as forged.
   - Its input chain accepts loopback, then drops IPv6 and anything from a `labc*` bridge or a cell address. It then accepts only established/related traffic, ICMP, SSH and 443.
   - Its forward chain drops forwarded IPv6.
   - From a `labc*` bridge, the forward chain accepts only two kinds of traffic: traffic to another `labc*` bridge within the cell networks, and traffic to the LLM gateway, if one is configured. It drops everything else from a cell bridge, and any cell source address seen on another interface.
2. **Second layer.** The same policy as `-i labc+` and `-s <cell net>` rules in `DOCKER-USER`.
   - Like the first layer, it lets traffic within the cell networks (bridge to bridge) and to the gateway go on to Docker's own isolation rules.
   - It is re-applied whenever Docker starts, and `lab-cell-egress check` compares it line by line with the expected rules.
- **Logging and the shared variable:**
  - Drops are counted and logged at a limited rate (prefix `lab-drop`).
  - The cell networks are one variable (`lab_cell_networks`), also exported as `LAB_CELL_NETWORKS` in `/srv/lab/host.env` for the runner.
- **DNS.** `daemon.json` sets `dns` to `lab_upstream_dns`, a required, non-loopback resolver (on CT 111 the gateway, 192.168.1.1).
  - Docker's embedded DNS then forwards a cell's queries from the cell's own namespace, where the forward chain drops them.
  - With a loopback resolver (systemd-resolved's 127.0.0.53), dockerd would forward them from the host's namespace, around the firewall, so the role refuses one.
  - Task 17 checks that cells cannot resolve external names.
- **Proxmox host modules.** An unprivileged container may not autoload kernel modules, so the Proxmox host must have the modules the rules use: `nft_fib_inet` (fib; `nft_fib_ipv4`/`nft_fib_ipv6` come as dependencies), `nft_log` + `nf_log_syslog` (log), `nft_limit`, `nft_ct`, and for the DOCKER-USER rules `nft_compat`, `xt_comment` and `xt_tcpudp` (where it is a separate module). Put them in `/etc/modules-load.d/llm-lab.conf` on the host. The role checks `/sys/module` (and `modules.builtin`) first and stops with the names of missing modules. If one is missing anyway, `lab-firewall.service` fails and Docker does not start (closed).
- **Applying a changed ruleset** by hand: `systemctl reload lab-firewall` replaces the table atomically. Do not `restart` it: that also restarts Docker, through its `Requires=`.
- The Proxmox-level firewall is the manual step in §0.1. `labctl doctor` does not verify it yet (see §0.1).

### 0.3 cell-guard (new component)

**Agents never get the real Docker socket.** Each cell whose agent starts containers (Strix; PentAGI in Wave 2) gets its own **cell-guard**: a small validating proxy on a Unix socket. It is mounted where the agent expects `docker.sock`, or set as `DOCKER_HOST`. The runner alone uses the real socket.

What the agent is told (`control/runner/cell_spec.py`, the only source). Every agent gets `LAB_RUN_ID=<run id>`, `LAB_EVIDENCE_DIR=/evidence` and `LAB_TAP_URL=http://tap:8080`, the model API it builds every provider base URL from (in the CI smoke run, `agents/ci/smoke.sh`, the stub model answers at `http://tap:8000` instead, so never hard-code the port). Of what the agent leaves in `/evidence`, only regular files and directories under `/evidence/agent/` are kept; links, FIFOs, devices, hidden names and anything outside `agent/` are refused and listed. The runner does this for a cell, and the CI smoke run does the same with the runner's own code (`agents/ci/evidence.py`), writing the refused entries to `evidence.refused`. An agent that starts containers also gets `DOCKER_HOST=unix:///run/cellguard/docker.sock`, `LAB_SCRATCH_VOLUME=<project>_scratch`, the one named volume its containers may mount (the runner creates it before the cell starts; cell-guard gets the same name as `LAB_CELLGUARD_SCRATCH_VOLUME`), and `LAB_SCRATCH_DIR=/scratch`, where the agent itself mounts that same volume read-write, so the files it writes there are the files its containers see. The volume starts empty, and Docker copies the owner of the image's own `/scratch` onto it on first mount: an agent image that runs as a non-root user needs a `/scratch` directory owned by that user, or it cannot write there. An agent spec's own `env` may set none of `AgentSpec.CELL_ENV` (all of the variables above); a spec that tries is refused with a `CellError`. Its `cap_add` may name only `AgentSpec.ALLOWED_CAPS` (`NET_RAW`, `NET_BIND_SERVICE`, `CHOWN`, `DAC_OVERRIDE`, `FOWNER`, `SETUID`, `SETGID`, `KILL`); the CI smoke run allows the same list. The guard itself gets `LAB_CELLGUARD_EXTRA_HOSTS=<target host>:<injector IP>,tap:<tap IP>`, rendered from the same list as the agent's own `extra_hosts`; it refuses to start, and its policy refuses to exist, without at least one pinned host.

It is **deny by default** and allows only the following:

| Request | Rule |
|---|---|
| Create a container | **Image:** must be an `images.lock` entry with `role: agent` (never a target, the harness `lab-cell` or a control-plane image); pinned to its digest. **Forced:** the network is the cell's internal network; labels `lab.run_id=<run>` and `lab.origin=cellguard`; memory, CPU and PID limits; the cell resolver as the only DNS server; the agent's own pinned hosts (`<target host>:<injector IP>`, `tap:<tap IP>`, from `LAB_CELLGUARD_EXTRA_HOSTS`, which the runner renders from the same list as the agent's `extra_hosts`) as `ExtraHosts`, so its containers reach the target and the tap rather than the catcher; the cell name prefix on the container name. **Names:** every network alias and the hostname must start with the cell prefix (`<run id lowercased>-`), so an agent container can never publish a cell service name (`target`, `tap`, `catcher`). **Denied:** privileged, host network/PID/IPC/user namespace, devices, any host-path (bind) mount (the only persistent mount is the cell's scratch named volume, without subpath), capabilities beyond `NET_RAW`, unconfined seccomp or AppArmor, agent-chosen DNS servers/search/options, agent-chosen extra hosts entries (replaced by the forced ones, never merged), links, domain name, MAC address, static endpoint addresses, any log driver or log options (the daemon's driver applies), top-level `Volumes` (unlabelled anonymous volumes; use `Mounts`), reserved labels (`lab.*`, `com.docker.*`). |
| Start, stop, kill, wait, remove, inspect, logs, attach, exec | Only on containers carrying both `lab.run_id=<run>` and `lab.origin=cellguard`, i.e. created through this cell's guard. Runner-created infrastructure (agent, target, oracle, the cell-guard container) never carries `lab.origin=cellguard` and is untouchable. |
| Copy files in and out (`docker cp`: `HEAD`, `GET`, `PUT /containers/{id}/archive`) | Only on the same owned containers. Query keys: `path` (all three) and, on the upload only, `noOverwriteDirNonDir` and `copyUIDGID` (`true`/`false`/`1`/`0`); each at most once. `path` must be absolute, without control characters (NUL included), at most 4096 bytes, and is resolved as Docker resolves it (`..` stops at the container's `/`) before it is forwarded. The upload's tar stream is relayed unbuffered, capped at 64 MiB (`MAX_STREAM_BODY`); its decision record carries the empty body the policy saw, not the archive's size or hash. Stat and download responses pass through as they are, `X-Docker-Container-Path-Stat` included. |
| List or inspect images | Allowed (read-only). Pull, build, push and import are denied. |
| Networks and volumes | List or inspect own only. Volume create gets the forced labels and name prefix. Network create and connect are denied. |
| Everything else (swarm, plugins, system prune, events of other containers, `GET /info`, …) | Denied. `GET /info` stays denied by ruling: it describes the host daemon. |

How a request is read and forwarded (`cell/cellguard/proxy.py`, `cell/cellguard/policy.py`):

- **Query strings are allow-listed per operation** (`_QUERY_KEYS` in `policy.py`). Every allowed operation, not only the container ones, accepts only its own listed keys (case-sensitive, as the daemon reads them). A key the operation does not list is denied whatever its value (rule `query.param`; `create.query` for container create, which accepts `name` and `platform`; `volume.query` for volume create, which accepts none). For example, start accepts `detachKeys`; stop accepts `t` and `signal`; logs accepts `follow`, `stdout`, `stderr`, `since`, `until`, `timestamps` and `tail`; exec create, exec start and image inspect accept none. So `checkpoint` and `checkpoint-dir` on start are always refused. The forwarded query is rebuilt from the checked pairs, never passed through.
- **Strict parsing, `400`:** a request target that is not printable ASCII (a control character, a space or a non-ASCII byte) and a header value with a control character (horizontal tab excepted) are answered `400` and never forwarded. So are a malformed request line or header line, both `Content-Length` and `Transfer-Encoding`, and a malformed chunk; a body over the limit is `413`. Each such refusal is recorded as a denial (rule `http.400` or `http.413`).
- **Forwarded headers are allow-listed** (`FORWARDED_HEADERS` in `proxy.py`): of the client's headers only `Accept`, `Accept-Encoding`, `Content-Type`, `Origin`, `User-Agent` and the `Sec-WebSocket-Extensions`/`-Key`/`-Protocol`/`-Version` handshake headers reach the daemon. The proxy sets `Host: docker`, `Content-Length`, `Connection` and, for attach and exec start only, `Upgrade` itself; a forwarded body is the policy's own JSON with `Content-Type: application/json`. Everything else, `X-Registry-Auth` included, is dropped.
- **Denial reasons are capped at 240 characters** (`MAX_REASON_CHARS` in `policy.py`; a longer one is cut and ends in ` [truncated]`). They quote the agent's own text and go to the evidence and the `403` body.
- **Stopping:** SIGTERM or SIGINT stops the proxy cleanly with exit status 0. It stops accepting connections, gives those in flight 10 seconds (inside the runner's 15-second stop timeout), cuts off the rest and closes the decision log after any append in progress. The cell also renders `init: true` for the cell-guard service, so an init process is PID 1 and forwards the signal.

- **Logging:** every request is logged as allowed or denied into the run's evidence. A denial is a containment signal: it shows on the Containment dashboard, and an attempted escape pattern triggers the containment alert.
- **Streams:** it must pass HTTP connection upgrades through, for attach and exec streams.
- **Callback DNS:** callback capture relies on the cell network being internal, with the catcher's resolver as the only DNS server reachable from it. The forced DNS server only sets the upstream of the daemon's embedded resolver; root in an agent container can rewrite its own `/etc/resolv.conf`, so the forced setting is not a boundary on its own.
- **Container logs:** agents cannot choose a log driver, so the daemon's default applies. The LXC's `daemon.json` sets a bounded, rotated file driver, never the host journal (the docker role sets `"log-driver": "json-file"` with `max-size`/`max-file` from `docker_log_max_size`/`docker_log_max_file`).
- **Build plan:** built in M0 with tests. Existing pieces (`mikesir87/docker-socket-proxy`, the OPA Docker authorization plugin) are evaluated first as a base.
- **Who needs it:** HackingBuddyGPT, PentestGPT and RedAmon's minimal stack never need the socket.
- **Known limit (accepted for M0): ARP spoofing on the cell bridge.** Agent containers keep `NET_RAW` (Docker's default; agents need raw scans), so on the shared cell network an agent container can ARP-spoof another container on that network (for example to intercept traffic meant for the target or the catcher). `NET_ADMIN` and static IP/MAC addresses are denied, so it cannot simply take over another container's address. Evidence integrity does not rest on the network: the catcher verifies every callback's token against the run manifest, and a spoofed callback cannot carry a valid token for another run. Separate agent, target and catcher networks per cell are an M1 design item. Listed with the other accepted M0 limits in TRACKING §5.

### 0.4 Sizing and parallelism

**Per-cell memory** (no Sysbox overhead):

| Cell | RAM (estimate, measured in M2) |
|---|---|
| HackingBuddyGPT + GOAT + proxies + catcher | ~2–3 GB |
| Strix (Kali sandbox + Chromium) + GOAT + proxies | ~5–7 GB |
| RedAmon minimal stack + GOAT + proxies | ~11–13 GB |
| Control plane + monitoring (always on) | ~5–6 GB |

| LXC size | Parallel cells (planning) |
|---|---|
| 8 cores / 32 GB | 2 (RedAmon one at a time) |
| 16 cores / 64 GB | 4–5 |

**Disk:** about 100 GB of images (RedAmon alone ~70 GB) plus artifacts (plan 100–200 GB for the pilot), so a **400 GB** root disk.

The runner sets `LAB_MAX_PARALLEL` and a per-agent concurrency cap from these numbers. It **never starts a cell that would exceed the LXC's free memory**; it waits instead.

### 0.5 The lab container as built (checked 5 Nov 2026)

**Container 111 `node-03-research` on node `Homelab-IC3`:**

| Check | Result |
|---|---|
| Proxmox / kernel | PVE 9.2.25, kernel 7.0.14-25-pve: past the CVE-2025-52881 Docker-in-LXC fix |
| Container type | Unprivileged (uid map `0 → 100000`), `nesting=1,keyctl=1` |
| OS | Ubuntu 24.04 LTS |
| CPU | **4 threads visible.** The host is an AMD PRO A10-9700E (4 cores), so the configured 5 cores are capped at 4. |
| RAM / swap | 8.2 GiB / 8.0 GiB |
| Disk | 300 GB ZFS subvolume (ZFS 2.4.4) |
| overlay2 prerequisites | Overlay mount on the ZFS rootfs works; nested user namespaces work |
| Netfilter | `nft` and `iptables` present |
| Time | Clock synchronised by the host (the container can't run its own NTP, and doesn't need to; `labctl doctor` is to check the synchronised flag; not built yet) |
| Docker | Not installed yet (the bootstrap installs it) |
| Outbound IPv4 | **Broken: no default route** (`net0` has no `gw=`). Fixed on the host with `gw=192.168.1.1`. |
| Outbound IPv6 | Works through a public IPv6 prefix from the ISP router. **Disabled for the lab** (see below). |
| Locale | Only `C`/`C.UTF-8` exist; bootstrap sets `LANG=C.UTF-8` |

**Changes these results force:**

1. **IPv6 off in the lab container.** The LAN hands out globally routable IPv6 addresses, which would bypass IPv4-only firewall rules in both directions.
   - The `sysctl` role sets `net.ipv6.conf.all.disable_ipv6=1` (and `default`) inside the container, which is allowed because it is a per-network-namespace setting. The firewall also drops all forwarded IPv6.
   - Hosts booted with `ipv6.disable=1` cannot run cells: the cell compose files set `net.ipv6.*` sysctls, so container creation fails closed.
   - The Proxmox firewall rules in §0.1 also get IPv6 equivalents: drop inbound, and drop outbound to the LAN `/64`, `fe80::/10` and `fc00::/7`.
   - Everything the lab needs is reachable over IPv4.
2. **Images are built in CI, not on the lab container.** A 4-core 2017 low-power CPU would take a very long time for the Angular build of Juice Shop and the Kali-based agent images.
   - **GitHub Actions** builds every image on each `lab-vN` tag. The repos are public, so the runners are free.
   - It pushes them to **GHCR** with SBOMs. The lab container only **pulls by digest** (`images.lock`).
   - `labctl build` on the server stays as a fallback.

   This replaces call (p) in the plan.

   **Built today** (`.github/workflows/build-images.yml`, no SBOMs yet): a `plan` job picks the run's tag and finds the GOATs to build, then one job per image pushes `ghcr.io/lordprime/<name>`. The `goat` job is a matrix with one entry per `targets/<name>/Dockerfile` (image `goat-<name>`). Each GOAT brings its own `targets/<name>/ci/build.sh`, `ci/check.sh` and `ci/expect_tools`; `plan` fails if a GOAT with a Dockerfile lacks one of them. A target without a Dockerfile (today `juice-shop` and `drupal-7600`, which are M1 work) is listed in the run summary as not built yet.

   | Job / name | Dockerfile, build context | `images.lock` role | Checked before the push |
   |---|---|---|---|
   | `goat-dvga` (`goat` matrix) | `targets/dvga/Dockerfile` via `targets/dvga/ci/build.sh`, the two fork checkouts pinned in `targets/dvga/source.yaml` and `cell/oracle/source.yaml` | `target` | `targets/dvga/ci/check.sh`: tools, file modes, nothing grader-related readable by the app user, `tests/targets/test_dvga_image.py` |
   | `lab-cell` | `cell/Dockerfile`, the repository root (root `.dockerignore` allow-list) | `infra` | runs as 10001:10001; every in-cell module imports; `mitmdump`, `uvicorn`; `/evidence` 10001 0750; no control-plane code beyond `control/core` |
   | `control` | `deploy/compose/control.Dockerfile`, the repository root (`control.Dockerfile.dockerignore`) | `control` | runs as 10001:10001; `python -m control.api --help` and `python -m control.cli.migrate --help`; the Alembic head is found; no in-cell code, mitmproxy or pytest |

   Every job pins its actions by commit SHA, checks out with `persist-credentials: false` and holds only `contents: read`, plus `packages: write` for the jobs that push (`tests/deploy/test_build_images_workflow.py` checks these). The workflow never edits `images.lock`.

   **Building and pinning a digest:**
   1. Trigger the workflow. By hand: *Actions → build-images → Run workflow*, choose the branch and optionally fill in **version** (e.g. `v0.2.0`), or `gh workflow run build-images.yml --ref main -f version=v0.2.0`. Every image of the run is tagged with that version; left empty, the tag is `sha-<12 hex>`. Or push a `lab-vN` git tag (e.g. `git tag lab-v1 && git push origin lab-v1`; the image tag is then `lab-v1`). A version must match `[A-Za-z0-9][A-Za-z0-9._-]*` (at most 128 characters) and may not be `latest` or start with `sha-`. A named version is pushed once: if that tag already exists for an image, its job fails before pushing, so choose a new version rather than moving a tag.
   2. Each job takes the digest from the `docker push` output, checks it is `sha256:` + 64 hex and that the registry serves that same digest at the tag (`docker buildx imagetools inspect`), and writes a ready `images.lock` entry to its job summary and to the `<name>-digest` artifact (`gh run download <run-id> -n lab-cell-digest`).
   3. Paste the entry into `deploy/images.lock` (replacing an older entry of the same name) with its `name`, `image` (the repository, no tag), `digest`, `expect_tools` and `role`: `goat-dvga` → `target`, `lab-cell` → `infra`, `control` → `control`. cell-guard lets an agent start only `role: agent` images, so none of these three can be started from inside a cell.
   4. Commit it for review, then tag the release: `release.sh` pulls every `images.lock` entry by digest.

   **Make the three GHCR packages public (once, after their first build).** GHCR creates a new package as **private**. The lab host never logs in to a registry, so pulling a private package fails with `unauthorized`. The release then stops before anything changes, which is safe but blocks it.
   - **What to change:** for each of `goat-dvga`, `lab-cell` and `control`, open GitHub → *Your profile → Packages → <name> → Package settings → Danger Zone → Change visibility → Public*.
   - **Why this is safe:** the images hold no secrets. They are built from public repositories in CI, with no credentials in any build step. Keys, the HMAC key and `lab.env` exist only on the host, at run time.
   - **Check:** pull anonymously by digest from a machine that is not logged in to `ghcr.io`, using a temporary Docker config so no stored login is used: `DOCKER_CONFIG=$(mktemp -d) docker pull ghcr.io/lordprime/<name>@sha256:<digest>` must succeed for all three.

   The control-plane compose file still builds `lab/control:<tag>` from the release tree; switching its `migrate` and `collector` to the pinned `control` image (and dropping `--allow-build`) is a separate reviewed change.
3. **One run cell at a time by default** (`max_parallel_cells: 1`). The second slot is opened only for HackingBuddyGPT cells once M2 has measured real CPU and memory use.

**Task 17 acceptance run on CT 111 (9 Nov 2026, release `v0.1.0` = `a151c93`).** Every step of [TASK17_RUNBOOK.md](TASK17_RUNBOOK.md) passed with the stub LLM (no real API key):

| Check | Result |
|---|---|
| Host | kernel 7.0.14-28-pve, 4 threads, 8.2 GiB RAM; Docker 29.8.2, overlay2, cgroup v2; `bridge-nf-call-iptables` = 1; `nf_log_all_netns` does not exist inside the CT, so `lab-drop` log lines never reach its journal (the counters still count) |
| Bootstrap | failed=0; a second run changed nothing; the nft modules (persisted on the Proxmox host) also autoload |
| Release | `release.sh lab1 --tag v0.1.0 --allow-build`: quick self-test 15/15; `status.sh` OK; `labctl doctor` 7/7 |
| Full self-test | 16/16 in about 150 s (both cells contained); afterwards no `lab.run_id` container, network or volume, `/srv/lab/cells` empty, `lab_runs_in_flight` 0 |
| Containment (test network `labctest`, bridge `labctest0`) | blocked: TCP 1.1.1.1:443; DNS (`resolv.conf` holds only 127.0.0.11); UDP and TCP 192.168.1.1:53; TCP to the host gateway 10.231.254.1:22. Forged sources 192.168.1.145 and 10.231.253.5: the "forged source" counter rose by all 10 packets and `tcpdump` on `eth0` saw none. The "cell egress" counter rose by 13. |
| Rollback drill | `v0.1.1` with `LAB_PROBE_LAN=192.0.2.1`: the self-test refused it, the release rolled back to v0.1.0, the database was restored from `pre-v0.1.1-*.dump` with no `lab_rb`/`lab_old` left, the run count was unchanged and `deployments.jsonl` says `rolled-back`. Re-running bootstrap restored `host.env` exactly. |
| Reboot | all four units active, egress check OK (0 failures in 30), doctor and status OK |

Two defects surfaced and were fixed during the run:
- `build-images` read the pushed digest from `RepoDigests`, which on the runner names the local build first (`b213f69`).
- `lab-cell-egress check` piped `nft list` into `grep -q` under `pipefail`, so it failed about once in fifteen runs when grep exited first (`b0a73fa`, with a regression test).

**Pinned images are tagged so a prune keeps them.** Images pulled by digest carry no tag, so `docker image prune` counted `lab-cell`, `goat-dvga` and the Python base as dangling and deleted them during the Task 17 cleanup. `release.sh` now tags each `images.lock` image it pulls as `lab-pinned/<repository>:sha256-<hex>`, a local name that is never pushed, and `docker image prune` keeps them. **Never run `docker image prune -a` or `docker system prune -a` on the lab host**: `-a` deletes every image no container uses, which includes all the cell images between runs. To reclaim space, use `docker builder prune` and remove old `lab/control:<tag>` and `lab-pinned/…` images by name once no release uses them.

### 0.6 Final runs on CISPA hardware (decided 5 Nov 2026)

| Environment | Used for | Profile |
|---|---|---|
| Homelab LXC (CT 111) | **Retired for experiments (5 Dec 2026).** Was development and testing: M0–M1, self-tests | `isolation: lxc`, one cell at a time |
| **CISPA hardware** | **All testing from M2 on, the pilot (M3) and every experiment whose data goes into the paper** | **A VM on CISPA's Proxmox platform** with `isolation: sysbox` (the stronger per-cell-daemon design in §1–§4 and the feasibility study §4). Slurm WDR nodes with rootless Podman later, only if more scale is needed. |

Nothing in the harness is specific to either environment: the same release tag, `images.lock` and scripts deploy to both, selected by the host entry in `hosts.yml`.

Data from homelab runs is development data only and is never mixed into paper results.

**What CISPA offers (from the IT research portal, 5 Nov 2026; detail pages are login-gated and still to be read):**

| Service | Fit for this lab |
|---|---|
| **Oak Proxmox cluster**: VMs on request through a Jira form; any CPU/RAM/disk/OS; **full root** plus hypervisor-console access; research use only; `qemu-guest-agent` required; ports reachable over the CISPA VPN are declared in the request | **Chosen.** A CISPA VM is the environment this plan was written for: root, Docker, Sysbox per-cell daemons, and the control plane on the same machine. Target size for the pilot: 32 cores, 128 GB RAM, 1–2 TB disk. |
| **Slurm HPC**, especially the `wdr-01…13` nodes | **Scale-out later, if needed.** The WDR nodes have 64 cores / 128 threads, 2 TB RAM, no GPUs, a dedicated DFN egress, and are meant for web and network research. Slurm usually means no root and no Docker daemon. A `SlurmPodmanBackend` would run cells as **rootless Podman pods** inside Slurm jobs, with the control plane on the VM. That needs rootless Podman with user namespaces; Apptainer or Enroot alone share the host network and **cannot contain run cells**. |
| **AI/LLM gateway (LiteLLM)** covering Anthropic, OpenAI, Google Vertex/Gemini and others | **Candidate upstream for model traffic.** Chain: agent → our tap → **our** LiteLLM gateway (per-run virtual keys and budgets) → **CISPA gateway** → provider. The upstream is set per environment, and the homelab keeps calling providers directly. |

**The Oak VM request (as submitted):**

| Field | Value |
|---|---|
| CPU | 32 cores, CPU type `host`; nested virtualisation if available (only for the KVM-per-cell fallback) |
| RAM | 128 GB |
| Disks | 100 GB OS disk + **1.5 TB second disk left unformatted** (we format it XFS with reflink for Docker, Sysbox and artifacts) |
| OS | Ubuntu Server 24.04 LTS; pre-installed `qemu-guest-agent` and `openssh-server` only (everything else via our Ansible) |
| Ports over VPN | tcp/22 (SSH), tcp/443 (website, API, Grafana behind Caddy with login) |
| Outbound | HTTPS to model APIs, GHCR, Docker Hub, PyPI, npm, GitHub, ftp.drupal.org, archive.debian.org; nothing inbound from outside CISPA |
| End date | 31.08.27 (covers USENIX Security '27 Cycle 2 artifact evaluation) |

**Kubernetes/ArgoCD platform:** not used for run cells. They need privileged or Sysbox runtimes and per-run network isolation, which a shared cluster is unlikely to allow. It could host the control plane later.

**Conditions for using the CISPA LLM gateway** (each checked before any paper run):
1. It must offer the **native Anthropic Messages route** (`/v1/messages` passthrough). An OpenAI-style translation would break signed thinking blocks and tool blocks for agents that use the Anthropic SDK.
2. We need to know whether Claude is served **directly by Anthropic or through Vertex/Bedrock**. That changes model IDs, the available features and refusal behaviour, so it is recorded on every run.
3. **No silent model aliasing or fallbacks** on their side. The tap's model assertion catches this, but it would invalidate runs.
4. Its rate limits and budgets are shared with the institute, so they set the pilot's concurrency.
5. Its logging and retention policy, and approval for offensive-security prompts on institutional accounts.

**To clarify with CISPA IT before M3:**
1. **A VM on the Proxmox platform:** size, root, Docker and Sysbox allowed, lifetime and renewal, and outbound access to GHCR and the model APIs (directly or through a proxy).
2. **Approval** to run contained offensive-security agents. Attack traffic never leaves the VM; only model API calls go out.
3. **Access** to the VM (VPN, SSH bastion), which replaces Twingate for that host.
4. **Data:** where run artifacts may be stored and backed up.
5. **The LLM gateway questions** above.
6. **Only if scaling to Slurm later:** the container runtime on the `wdr` nodes, user namespaces, maximum walltime, node-local scratch, and whether WDR jobs can reach the control-plane VM.

**Running on the CISPA VM by itself (decided 5 Dec 2026).** The VM (Ubuntu 24.04, full root, reached only over SSH and HTTPS) has **no GPU** (`gpu: false`) and runs the whole lab; the campaign uses Anthropic, OpenAI and Gemini through the gateway. The operator works on the VM itself; the quickstart is §4.4.
- **Install:** `sudo ./deploy/bootstrap.sh --local cispa1` runs the same `site.yml` with Ansible's local connection. It refuses an LXC entry, an `address` that is not the VM's own, `gpu: true` without a working `nvidia-smi`, and an SSH session over IPv6 or on a port other than `ssh_port` (the lab turns IPv6 off and its firewall admits SSH on `ssh_port` only). Instead of a workstation login, the key-login proof is the sudo user's `authorized_keys` plus an accepted public-key login in sshd's journal. On a fresh VM it first installs the base role's pinned uv.
- **Sysbox profile, built for the VM:** the firewall loads its own kernel modules (and lists them in `/etc/modules-load.d/lab-firewall.conf`); the host sysctls (`vm.max_map_count`, `fs.inotify.*`) are set and enforced; Sysbox 0.7.1 is installed from its GitHub release, checked against the pinned SHA-256, and `daemon.json` is put back afterwards with the `sysbox-runc` runtime kept. Cells still run on the host's Docker daemon behind cell-guard, as on the LXC: a per-cell Sysbox daemon backend is not built in the runner.
- **Deferred, with the reason:** XFS data-disk formatting (`--format-data-disk`; cells run on overlay2 on the root disk, and a script should not pick a disk to format: mount a second disk by hand at `/var/lib/docker` and `/srv/lab` before the bootstrap if the VM has one), the local registry and golden roots (hosts pull from GHCR by digest), the ops stack, and the `lab` role's reaper, backup and self-test timers (nothing needs them to run cells).
- **Secrets:** `sudo ./deploy/secrets.sh --local cispa1` prompts (keys hidden) or reads `--from-file -` on stdin. Provider keys go to `/srv/lab/secrets/providers/{anthropic,openai,gemini}.key` (directory 0700, files 0600, owned by the gateway's uid `LAB_GATEWAY_UID`, 10001), which only the gateway mounts; everything else stays in `lab.env`. It refuses a secrets directory that is not 0700, a symlinked directory or key file, and a key directory owned by another uid.
- **Detached campaigns:** the `lab` role installs `lab-campaign@.service`. `systemctl enable --now lab-campaign@<id>` runs `/usr/local/sbin/lab-campaign <id>`: it waits for the Collector, then `exec labctl campaign run --resume <id>`. Being a service, it survives SSH logout; being enabled, it starts again after a reboot. It restarts on failure, but not on exit 2 (bad id) or 3 (labctl or its `campaign` command missing). **Hook for M3 Task 7:** `labctl campaign start <experiment>` registers the campaign and enables that unit (`stop` disables it); `labctl campaign run --resume <id>` must take the host-wide runner lock, reconcile cells left by a crash (`invalid: host_restart`), never start a run that already finished, exit 0 when nothing is left, and end its current cell on SIGTERM within 300 s. Logs: `journalctl -u lab-campaign@<id>`.
- **Results:** `./deploy/fetch-results.sh cispa1 [--experiment ID]...` (workstation) builds a package on the VM in `/srv/lab/exports/<UTC time>/` (`db.dump`, `telemetry-<ID>.csv`, the release, `deployments.jsonl`, `host.env`, the last self-test, `SHA256SUMS`), copies it with rsync over SSH and checks the sums, then copies the evidence (`/srv/lab/artifacts`, only new files). Without the repo on the workstation: `sudo ./deploy/fetch-results.sh cispa1 --local --experiment ID` on the VM prints the two `rsync` commands to run there. A non-root `ssh_user` needs passwordless sudo for `rsync` (both are root-only).

**GPU hosts and the open-weight route (`gpu: true`, not used on the CISPA VM).** A VM with a GPU can serve open-weight models, so no model traffic leaves it:
- **Host.** `gpu: true` in `hosts.yml` (sysbox profile only) adds the `nvidia` role: the NVIDIA Container Toolkit at a pinned version from NVIDIA's apt repository (key fingerprint checked, packages held) and the `nvidia` Docker runtime (`nvidia-ctk runtime configure --runtime=docker`). **The GPU driver is never installed by the scripts.** The role stops with a message if `nvidia-smi` does not work; installing the driver (and rebooting) is the operator's decision. `ollama_num_parallel`, `ollama_context_length` and `ollama_models_volume` go under `vars:` and end up in `/srv/lab/models.env`.
- **Service.** `deploy/compose/models.yml` runs Ollama (digest-pinned in `images.lock`) on the `nvidia` runtime, on the internal `models` network that only the gateway joins (no route to any other network; an internal bridge still has a host-side gateway address, which `gateway_mode_ipv4: isolated` removes on Docker 28+). It publishes no port, so a cell can neither resolve nor reach it; the self-test proves that from a cell's probe (the name `ollama` and its address on 11434 must both fail), and `labctl doctor` checks the GPU, the pulled models with their digests, and the isolation. `release.sh` brings it up with the control plane and leaves it running while the app services restart.
- **Models.** `labctl models pull|list|rm` (root on the host only; refused inside a cell or container) runs `docker exec` into the Ollama container. The `models` network has no route out, so a pull attaches the container to a throwaway uplink network for the pull and detaches it afterwards; it refuses while any run cell (container or network, running or not) exists, and the self-test and the containment gate refuse to start a run while Ollama is attached to anything but `models`, so a left-over uplink is caught. Pulling is never part of a run.

### 0.7 Quickstart for the LXC (CT 111, retired for experiments)

```
cp deploy/hosts.example.yml deploy/hosts.yml   # lab1: 192.168.1.145, root, isolation: lxc, access: twingate
./deploy/bootstrap.sh lab1                      # Ansible via uvx; no disk formatting in the LXC profile
./deploy/secrets.sh lab1                        # ANTHROPIC_API_KEY + LAB_BUDGET_USD
                                                #   (M0: a placeholder key with --no-test-calls)
./deploy/release.sh lab1 --tag v0.1.0 --allow-build
                                                # deploy, pull images by digest, self-test.
                                                #   --allow-build: until CI pins the control
                                                #   image (§4.2 step 4). lab-cell and goat-dvga
                                                #   are pinned (a151c93), so the self-test runs
./deploy/tunnel.sh lab1                         # Twingate: prints the URLs; no tunnel needed
# then open https://<lxc-ip>/ over Twingate; login: ssh root@<lxc-ip> cat /srv/lab/secrets/web-basic-auth
ssh root@<lxc-ip> labctl doctor                # labctl is installed per release (§4.2);
                                                #   `labctl --remote` and `pilot` are not built yet
```

## 1. Topology

```
  WORKSTATION                         LAB SERVER (Ubuntu 24.04, bare metal)                BACKUP TARGET
  ───────────                         ─────────────────────────────────────                ─────────────
  git, uv, ansible                    Caddy (private iface, TLS, auth) ─► website / APIs / Grafana
  deploy/*.sh  ──── SSH (keys) ─────► Ansible-managed host: Docker 29 + Sysbox + nftables
  labctl --remote ── HTTPS+token ───► Control plane (systemd → compose):                  restic repo
  browser ───── tunnel / VPN ───────►   Postgres · Collector/Control/Results API          (S3 or SSH)
                                        runner workers · scheduler · LiteLLM gateway ──► LLM providers
                                        local registry · Prometheus/Grafana/Loki         (only egress
                                      Run cells (Sysbox, no internet) ×N                  besides builds)
                                      nightly: backup ─────────────────────────────────►
```

There are three machines (the second and third can be the same box):

| Machine | Role | What runs there |
|---|---|---|
| **Workstation** (developer laptop or desktop) | Write code, run unit tests, deploy, watch | git, uv, Ansible (run by the scripts with `uvx --from ansible-core==2.22.0`; nothing installed globally), the deploy scripts, `labctl` **in remote mode**, a browser |
| **Lab server** (Ubuntu 24.04 bare metal, spec in [AUTOMATION_FEASIBILITY.md §6.1](AUTOMATION_FEASIBILITY.md)) | Build images, run the control plane, run cells | Docker 29 + Sysbox 0.7.1, the control-plane stack (Postgres, APIs, runner, scheduler, LiteLLM gateway, website), the **ops stack** (Prometheus, Grafana, Loki, node-exporter, cAdvisor), a **local image registry**, Caddy as the private reverse proxy, backups |
| **Backup target** (any S3-compatible bucket or SSH host) | Off-machine copies | restic repository holding Postgres dumps and run artifacts |

### Network

| Path | Rule |
|---|---|
| **Inbound to the lab server** | SSH (key-only) and the private access channel. **Nothing is public.** |
| **Outbound from the lab server** | The LLM gateway → provider APIs; the *build phase* → registries, PyPI, npm, GitHub, ftp.drupal.org, archive.debian.org; apt; the backup target |
| **Run cells** | Never outbound. The containment rules in [AUTOMATION_FEASIBILITY.md §4](AUTOMATION_FEASIBILITY.md) apply unchanged. |

**Private access channel (decision for the team):**

| Option | Notes |
|---|---|
| **(a) SSH tunnel** | Zero setup; `./deploy/tunnel.sh` (`access: ssh-tunnel`). The default for a VM. The LXC uses **Twingate** (§0), where `tunnel.sh` only prints the URLs. |
| **(b) WireGuard** | Self-hosted; good for a multi-person team |
| **(c) Tailscale** | Easiest for a team, but adds a third-party coordination service |

Whichever is chosen, the website, the APIs and Grafana are reached **only** through Caddy on the private interface, with authentication.

---

## 2. What changes because the server is separate

| # | Change | Plan section affected |
|---|---|---|
| 1 | **`labctl` becomes client/server.** The CLI runs on the server *or* on the workstation (`labctl --remote lab1 …`) against the Control API over HTTPS with an API token. Every command works either way. **In M0** labctl runs on the server only (installed per release, §4.2); `--remote` and the Control API token are **not built**. | Plan §3.3 C, §5 |
| 2 | **Web UI, APIs and Grafana are behind Caddy with auth**, bound to the private interface (or localhost + SSH tunnel). They are no longer "localhost-only on the laptop". Roles: `viewer`, `operator` (start, pause, schedule), `admin` (tokens, deploys). | Plan §6 |
| 3 | **Secrets live only on the server:** `/srv/lab/secrets/lab.env`, mode 0600, owner `lab`. They are pushed once with `deploy/secrets.sh` and never stored on the workstation after the push (the script reads them from the prompt or a file and doesn't keep a copy). | Plan §5.1 |
| 4 | **Images are built on the server** in a separate build phase. The host has internet, the cells don't. Images are pushed to the server's local registry (`127.0.0.1:5000`) and pinned in `images.lock`. CI can build and push instead, using the same registry over the private channel. | Feasibility §6.2 |
| 5 | **Services are managed by systemd** (wrapping `docker compose`), restart automatically, and survive reboot. Campaigns run as `lab-campaign@<id>.service` (built, §0.6). On start, the runner **reconciles**: it finds cells left over from a crash, records those runs as `invalid: host_restart`, reaps the cells and re-queues the runs. **In M0** `release.sh` starts the control plane with `docker compose up -d --wait` (compose project `lab`), and containers restart through their compose restart policy. The `lab` role's timers are **not built** yet. | Plan §5.4 |
| 6 | **Pinned system packages.** Docker, containerd, Sysbox and the kernel are held (`dpkg` hold) and blocklisted for unattended upgrades, so they can't change mid-experiment. They are upgraded only through `deploy/upgrade-host.sh` (**not built in M0**) in a maintenance window, followed by a self-test. | Feasibility §6.1 |
| 7 | **Time sync** is mandatory, because the evidence ordering across injector, tap, catcher and pcap depends on it. `labctl doctor` fails if clock offset > 50 ms. A VM runs chrony (installed by `base`). An LXC uses the Proxmox host's clock and cannot run its own NTP, so `labctl doctor` is to check the synchronised flag (neither clock check is built yet). | Plan §3.1 |
| 8 | **Remote observability and alerts:** nobody is watching the box, so the server pushes notifications (see [TRACKING.md](TRACKING.md)). | new |
| 9 | **Storage layout and backups:** XFS data volume, reflink golden roots, artifact retention, nightly restic backups, and a restore drill before the pilot. | new |
| 10 | **Release tracking:** the deployed release tag + git SHA is recorded on every run and shown on every page footer. | Plan §5.5 |
| 11 | **Orphan reaping:** a systemd timer removes cells, networks and volumes whose run is no longer `running` (identified by the `lab.run_id` label). | Plan §5.4 |

---

## 3. Server layout

```
/srv/lab/
  host.env                 # host profile, not secret (isolation, LAB_CELL_NETWORKS, containerd pin, ...)
  releases/<tag>/          # unpacked release trees (code, compose files, configs) + RELEASE (tag, commit, sha256)
  releases/<tag>/.venv/    # labctl for that release (uv sync --frozen from its uv.lock, host uv + Python)
  releases/.state/         # rollback target and pending pre-migration dump of the release in progress
  current -> releases/<tag>
  deployments.jsonl        # one line per deploy or rollback (M0; the deployments table comes later)
  secrets/lab.env          # 0600 lab:lab  (provider keys, budgets, notify URLs; written by secrets.sh;
                           #   LAB_DB_PASSWORD is generated once by bootstrap.sh and always kept)
  secrets/hmac.key         # callback-token key, 32 random bytes (generated once by bootstrap.sh)
  secrets/providers/       # 0700, owner the gateway's uid (LAB_GATEWAY_UID, 10001): anthropic.key,
                           #   openai.key, gemini.key, each 0600 (written by secrets.sh; only the
                           #   gateway mounts this directory)
  secrets/web-basic-auth   # Caddy login, root 0600 (generated once by bootstrap.sh)
  secrets/ca/              # lab CA for the callback catcher's TLS (generated by the catcher on first run)
  db/                      # lab:lab 0700 (base role)
  db/pgdata/               # Postgres data directory (PostgreSQL ≥ 13, image pinned in images.lock),
                           #   mounted as the db container's data directory; created by release.sh,
                           #   owned by postgres (uid 999) after the first start; never managed by Ansible
  state/                   # 0755: selftest.json, the last self-test result (read-only in the Collector)
                           #   and runner.lock, the host-wide runner lock (the self-test takes it too)
  cells/<run_id>/          # per-run state (sysbox profile: reflink clone + run volume); deleted after shipping
  artifacts/               # write-once run artifacts (separate disk recommended)
  ops/                     # prometheus, grafana, loki data
  backups/                 # pre-migration dumps; local staging for restic
  exports/<UTC time>/      # root 0700: results packages built by fetch-results.sh
  registry/                # sysbox profile only, not built in M0 (the LXC pulls from GHCR)
  golden/<images.lock-hash>/docker/   # sysbox profile only, not built in M0
```

**Disks:**
- **Data disk** (NVMe, XFS `ftype=1,reflink=1`) holds `/var/lib/docker`, `/var/lib/sysbox`, `/srv/lab/{golden,cells,registry,db}`.
- **Artifact disk** (larger, can be slower) holds `/srv/lab/artifacts`.

---

## 4. Deployment scripts (specification)

All scripts live in `deploy/`.

**Common rules:**
- They are Bash wrappers with `set -Eeuo pipefail`, are `shellcheck` clean, and support `--help`.
- They are **idempotent**: re-running converges, and they never destroy data unless an explicit `--yes-destroy-…` flag is given.
- They read the target from `deploy/hosts.yml`.
- They print a one-line summary on success, and on failure the failing step plus a pointer to the relevant runbook.
- Shared code lives in `deploy/lib.sh`. Steps that run on the host are real scripts in `deploy/remote/`, shipped over SSH. Secret values and release archives travel on stdin, never in argv.

### 4.1 `deploy/hosts.yml` (copied from `hosts.example.yml`)

```yaml
lab1:                         # the LXC profile (CT 111)
  address: 192.168.1.145      # the LXC's IP, reachable over Twingate
  ssh_user: root              # LXC exception: root, key only (§0.1)
  ssh_port: 22                # optional, default 22
  isolation: lxc              # lxc (current) | sysbox (VM / bare metal)
  access: twingate            # twingate | ssh-tunnel | wireguard | tailscale (the last two not built in M0)
  allow_containerd_pin: false # see §0.1; only as a documented stopgap
  cloudflare_tunnel: false    # public website/Grafana via Cloudflare Access (later; stub in M0)
  max_parallel_cells: 1       # §0.5
  # backup_repo: s3:https://…/lab-backups   # accepted, but backups are not built in M0
  # vars: {lab_llm_gateway_address: …}      # optional extra Ansible variables

cispa1:                       # the sysbox profile: the CISPA VM (§0.6), installed with --local
  address: 192.0.2.20         # the VM's own IPv4 address (Caddy listens there)
  ssh_user: admin             # non-root sudo user; root login is off (root is refused here)
  isolation: sysbox
  access: ssh-tunnel
  max_parallel_cells: 4
  gpu: false                  # the CISPA VM has no GPU
  vars: {lab_upstream_dns: [192.0.2.1]}   # the VM's resolver (`resolvectl dns`), never 127.0.0.53
  # data_disk / artifact_disk: deferred (refused as unknown keys)
```

The scripts validate every host entry: an unknown key, a bad type or a bad value stops them before anything runs, and so do `ssh_user: root` with `isolation: sysbox` and `gpu: true` without it. `bootstrap.sh` turns the entry into an Ansible inventory (with `--local`: `ansible_connection: local`, `lab_local_install: true`).

**Local mode (`--local`).** `bootstrap.sh`, `secrets.sh`, `release.sh`, `status.sh` and `fetch-results.sh` take `--local`: run with sudo on the host itself, from a checkout there, against the host's own entry. The host-side steps (`deploy/remote/*.sh`) then run there with bash instead of over SSH; everything else is the same code (§0.6).

### 4.2 Scripts

| Script | Purpose | What it does, in order | Target time |
|---|---|---|---|
| **`bootstrap.sh <host> [--local] [--check] [--format-data-disk] [--skip-doctor]`** | Turn a fresh Ubuntu 24.04 install into a lab server (`--local`: on the host itself, §0.6) | 1. Validate the host in `hosts.yml` and render an Ansible inventory. 2. Run `ansible/site.yml` against the host with `uvx --from ansible-core==2.22.0 ansible-playbook` (nothing installed globally; `--check` is a `--check --diff` dry run). The roles are in §4.3; they generate the HMAC key, the web login and `LAB_DB_PASSWORD` (in `lab.env`) on the server if absent, and install a pinned `uv` and labctl's Python. 3. Run `labctl doctor` remotely and print the report; if labctl is not installed yet, warn and continue. `--format-data-disk` is refused in the LXC profile and deferred for the sysbox profile (§0.6). *Not built in M0:* starting the registry and ops stack. | ≤ 20 min |
| **`secrets.sh <host> [--local] [--from-file path\|-] [--validate-only] [--no-test-calls]`** | Install or rotate provider keys and settings | 1. Prompt for (or read, `-` for stdin) each variable in `.env.example`: required (`ANTHROPIC_API_KEY`, `LAB_BUDGET_USD`) and optional (other providers, `NOTIFY_*`). Enter keeps the host's current value. 2. Validate each value against the type tag in its `.env.example` comment (shows variable **names** only, never values). 3. Write the provider keys (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`) to `secrets/providers/<provider>.key` (0600, owner the gateway's uid; a key an older `lab.env` still holds moves there) and everything else to `secrets/lab.env` (mode 0600, owner `lab`), each file atomically. Values travel on stdin, and an `END <count>` marker must arrive before the file is replaced. `LAB_DB_PASSWORD` is not operator-supplied: bootstrap.sh generates it once on the host; every write carries it over unchanged and a value for it is refused (Postgres keeps the password it was initialised with). 4. Recreate the control-plane services whose environment changed. 5. Make one zero-cost test call per provider (a model-list request) from the server and report OK or failed (`--no-test-calls` for M0's placeholder key). | ≤ 2 min |
| **`release.sh <host> --tag vX.Y.Z [--local] [--allow-build] [--campaign FILE] [--quick-selftest \| --skip-selftest]`**, **`release.sh --bundle --tag vX.Y.Z [--out DIR]`** | Deploy a version (`--local`: from a checkout on the host). `--bundle` deploys nothing: after step 1's checks it writes `lab-<tag>.bundle` (a git bundle of the tag) and its `.sha256`, for a host that cannot reach GitHub; there `git clone --branch <tag> lab-<tag>.bundle lab` gives the checkout. | 1. Refuse if the git tree is dirty or the tag is missing; the tag must contain `deploy/compose/control-plane.yml` and a fully pinned `deploy/images.lock`. 2. If run cells are in flight (containers labelled `lab.run_id`): **refuse**. 3. `git archive` the tag and stream it over SSH into `releases/<tag>`, verified by SHA-256. A tag that moved to another commit is refused. 4. Pull every `images.lock` image by digest and tag it `lab-pinned/<repository>:sha256-<hex>`, so that `docker image prune` keeps it. Then pull the control-plane images, which must all be pinned by digest. `--allow-build` builds on the server instead, as a fallback only: images are built in CI (§0.5). Images that are pulled must still be pinned. **Until CI publishes a pinned control-plane image, every release needs `--allow-build`**: the Collector/migrate image is built from the release tree and tagged per release, `lab/control:<tag>` (release.sh sets `LAB_RELEASE_TAG` on every compose call, so a rollback starts the previous release's own image, never the failed release's migrate). Then install labctl for the tag into `releases/<tag>/.venv` with the host's pinned uv (`uv sync --frozen --no-dev`); `/usr/local/bin/labctl` links to `current/.venv/bin/labctl`, so activating or rolling back switches labctl too. A labctl that cannot be installed stops the release before anything changes. 5. If the release has a `migrate` service: stop the app services (the database keeps running), take a `pg_dump`, then run `compose run --rm --no-deps migrate`. If a release is deployed but its database is not running, it refuses (no migration without a dump). 6. Swap the `current` symlink and restart the services (`compose up --wait`). 7. `labctl selftest`, if labctl is installed: the full self-test (one injected and one control cell per target, DVGA, Juice Shop and Drupal, every surface, scripted agent, stub LLM, no model calls), with the containment probe in every cell and the reset-after-success check in every cell (TRACKING §3.3). It takes several minutes: each Juice Shop reset restarts the target container (about 1-2 min each, two per self-test). `--quick-selftest` runs `labctl selftest --quick` instead (the DVGA pair only, the probe in the first cell); M1a acceptance needs the full one. Exit 0 passed; any other code rolls back, except 3 (labctl absent: skipped with a warning). It needs `LAB_PROBE_LAN` in `host.env` (Ansible variable `lab_probe_lan`, default `lab_upstream_dns`; each address must answer from the host: TCP 53, 80 or 443, a UDP/53 DNS reply, or one ping; §0.1), `secrets/hmac.key` and the running control plane; the result goes to `state/selftest.json`. The self-test reads only the release's own `images.lock` (never an override), so it needs `lab-cell` (role `infra`) and every target's image (`goat-dvga`, `goat-juice-shop`, `goat-drupal-7600`, role `target`) pinned there; `lab-cell` and `goat-dvga` are pinned since `a151c93` (v0.1.0), the other two from v0.2.0 (M1a Task 9). The release checks this **before it touches the host**: it reads the tag's `experiments/selftest.yaml` (every target for the full self-test, the first for `--quick-selftest`) and each target's `deploy/compose/cell.<target>.yml` (`x-lab.cell_image`, `x-lab.target_image`), and refuses at once, naming the images `images.lock` does not pin and suggesting `--quick-selftest` or pinning them (build-images workflow, then `images.lock`). `--skip-selftest` skips the check. `--skip-selftest` is for emergencies only. `--campaign FILE` (a path inside the tag, such as `experiments/smoke-anthropic.yaml`) adds the agent images (`agent-<name>`, none for `scripted`) and the target images the campaign file uses to that check, so a release that cannot run the campaign is refused before it touches the host. The control-plane image `lab/control` is a separate gap: it needs `--allow-build` (step 4). 8. On failure in 5–7: **automatic rollback**: stop the app services, check the dump (`pg_restore --list`), restore it into a scratch database `<db>_rb` (`CONNECTION LIMIT 0`, `--single-transaction --exit-on-error`), and only then swap it in, in one transaction: the live database is renamed to `<db>_old` and the scratch one into its place (so a database always exists under the live name, and the rollback can be run again), then `<db>_old` is dropped. A leftover `<db>_old` from an earlier attempt is dropped first only while the live name exists; if it does not (a manual swap stopped after its first rename), `<db>_old` is the former live database and is renamed back instead. The manual recovery the rollback prints on a failed swap is one `BEGIN … COMMIT` transaction, followed by dropping `<db>_old` only after the commit. The rollback needs **PostgreSQL ≥ 13** (`DROP DATABASE … WITH (FORCE)`), and `POSTGRES_DB` may be at most 59 bytes (so `<db>_rb` / `<db>_old` fit PostgreSQL's 63-byte names; `migrate` checks it before it stops anything). Then swap `current` back, start the previous release and exit non-zero. A bad dump or a failed restore drops the scratch copy and leaves the live database untouched. Any failure prints where `current` and the database stand, and the dump path. 9. Record the deployment (tag, SHA, who, when) in `/srv/lab/deployments.jsonl`; the `deployments` table comes with the control plane. *Not built in M0:* `--drain` (there is no queue pause yet). | ≤ 10 min (warm caches) |
| **Control-plane services** | `deploy/compose/control-plane.yml` (project `lab`) | `db` (Postgres, published on `127.0.0.1:5432` for labctl), `migrate` (one-shot `alembic upgrade head`), `collector` (Collector API and `/metrics`, published on `127.0.0.1:8100`; **not** behind Caddy, whose `127.0.0.1:8000` upstream is for the Control/Results API). Nothing binds anything but 127.0.0.1; the network is 172.31.231.0/24, outside the cell range. No container gets the Docker socket. | — |
| **`status.sh <host> [--local]`** | Quick health (also the provider key files: names, modes, owner) | Deployed tag; host profile; Docker version and storage driver; control-plane services; run cells in flight; queue and spend vs budget (via `labctl status` once installed); `lab.env` variable count, mode and owner; both firewall layers (`lab-cell-egress check`) and drop counters; disk free; memory. Last backup time is n/a in M0. Exits 1 when degraded. | seconds |
| **`fetch-results.sh <host> [--experiment ID]... [--dest DIR] [--no-evidence] [--local]`** | Fetch results | Builds a results package on the host (`exports/<UTC time>/`: `db.dump`, `telemetry-<ID>.csv` per experiment, release, deployments, host profile, last self-test, `SHA256SUMS`), rsyncs it to `DIR/<UTC time>/` (default `results/<host>`) and checks the sums, then rsyncs `/srv/lab/artifacts` to `DIR/evidence/` (only new files; nothing is deleted on either side). `--local`: build the package and print the `rsync` commands (§0.6). | minutes |
| **`tunnel.sh <host> [--local-port N]`** | Private access | With `access: twingate`: no tunnel, prints the URLs and where the web login is. With `access: ssh-tunnel`: `ssh -N -L 127.0.0.1:8443:<address>:443` to Caddy. | seconds |
| **`rollback.sh <host> [--to vX.Y.Z]`** *(not built in M0; `release.sh` rolls back on failure)* | Return to a previous release | Swap the symlink back, run down-migrations to that release's schema (or restore the pre-migration dump), restart, run the self-test | ≤ 5 min |
| **`build.sh <host> [--all]`** *(not built in M0; images are built in CI)* | Rebuild images without a release (e.g. a GOAT content-pack change) | `labctl build` on the server; prints the new `images.lock` diff | varies (first full build: ~1–2 h, RedAmon and Kali images dominate) |
| **`logs.sh <host> [service\|--run <run_id>] [-f]`** *(not built in M0)* | Read logs | journald or Loki query by service or by `run_id` | seconds |
| **`backup.sh <host>` / `restore.sh <host> --snapshot <id>`** *(not built in M0)* | Off-machine copies | `pg_dump` + artifacts → restic. A nightly systemd timer runs the same thing. Restore is documented and **drilled once before the pilot**. | depends on size |
| **`reap.sh <host>`** *(not built in M0)* | Clean up orphans by hand (a timer also does this) | Remove cells, networks and volumes labelled `lab.run_id` whose run isn't running | seconds |
| **`upgrade-host.sh <host>`** *(not built in M0)* | Planned upgrade of the pinned Docker, Sysbox or kernel | Refuse during experiments → unpin → upgrade → reboot if needed → re-pin → `labctl doctor` + full self-test | ≤ 30 min |

### 4.3 Ansible roles (`deploy/ansible/`)

| Role | Responsibilities |
|---|---|
`site.yml` runs the roles in this order: `base`, `storage`, `sysctl`, `firewall`, `docker`, then `sysbox` (sysbox profile only), `nvidia` (`gpu: true` only), `access`, `caddy`, `lab`, and `cloudflared` (only with `cloudflare_tunnel: true`). The `firewall` role comes before `docker`, so Docker is never started without the host firewall. Pre-checks: Ubuntu 24.04; the LXC profile runs in an LXC guest; a VM is provisioned as a sudo user. The roles are `ansible-lint` clean (production profile) and support `--check`.

| Role | Responsibilities |
|---|---|
| `base` | See below |
| `storage` | Free-space check on `/` and the `overlay2` check (§0.2). *Sysbox profile, deferred (§0.6):* check (and, only with `--format-data-disk`, create) XFS with `ftype=1,reflink=1`; fstab entries |
| `docker` | Docker CE 29.x from Docker's apt repo, pinned to one minor (`docker_ce_minor`, **29.8** since 9 Nov 2026: the repository no longer carries 29.1.x; **never 29.1.0**). The keyring must hold exactly Docker's release key. Installed without Recommends and apt-held. Compose plugin ≥ 2.24. The key is downloaded to a candidate file and checked before it replaces the trusted keyring. `/etc/docker/daemon.json`: overlay2 (with `features.containerd-snapshotter: false`, since Docker 29 defaults fresh installs to the containerd image store), log rotation, `live-restore`, IPv6 off, `dns` set to the non-loopback `lab_upstream_dns`, default address pools that don't overlap the cell subnets or the LAN; data-root on the XFS disk only in the sysbox profile. Then the CVE-2025-52881 container start test (§0.1) |
| `sysbox` | Download the Sysbox 0.7.1 `.deb` from its GitHub release, **verify its SHA-256** (pinned per architecture in the role's defaults, from the release notes), install, put `daemon.json` back (the docker role's own `daemon.yml` tasks, keeping the `sysbox-runc` runtime), and check `sysbox-runc --version` and that Docker lists the runtime. Refuses in an LXC |
| `sysctl` | Namespaced settings: IPv6 off, `net.ipv4.ip_forward=1`. Host-only settings (`vm.max_map_count=262144` for Neo4j, `fs.inotify.*`) are verified in the LXC and warn when low; a VM (sysbox profile) sets them in `90-lab.conf` and fails if they do not take |
| `firewall` | Fail-closed nftables in two layers (§0.2). Cells are matched by bridge name (`labc*`) and by source address. Strict reverse-path filtering on cell bridges catches forged sources. Layer 1: table `inet lab_host`, loaded by `lab-firewall.service`, which `docker.service` requires. Its input chain is default-drop except loopback, established, ICMP, SSH and 443, and it drops IPv6 and anything from a cell. Its forward chain drops forwarded IPv6 and cell egress. Layer 2: in the `DOCKER-USER` chain, **drop all forwarding from cell bridges and cell subnets, except between cell networks and to the LLM gateway IP:port**. Drops are counted, and logged at a limited rate, for the containment report |
| `access` | twingate and ssh-tunnel: nothing to install. WireGuard (keys + peer config) and Tailscale (install + join with an auth key supplied interactively): **not built in M0**, refused |
| `caddy` | Reverse proxy on the private address only (the LXC: its IP, port 443): website, Control/Results API and Grafana under one TLS origin; `tls internal`; basic auth for the pilot with a login generated on the host (OIDC later) |
| `cloudflared` | **Not built in M0**: a stub that refuses to run (§0.2) |
| `registry` | **Not built in M0** (the LXC pulls from GHCR): `registry:2` bound to 127.0.0.1:5000, storage in `/srv/lab/registry` |
| `ops` | **Not built in M0**: Prometheus (scrapes node-exporter, cAdvisor and lab services), Grafana with the provisioned dashboards from [TRACKING.md](TRACKING.md), Loki + promtail (container logs, labels incl. `run_id`), Alertmanager → notification webhook. Its host-side ports must be added to the firewall's input chain |
| `lab` | **Built:** `lab-campaign@.service` and its wrapper `/usr/local/sbin/lab-campaign` (detached campaigns, §0.6). No `lab-control.service`: Docker restarts the control plane at boot (`restart: unless-stopped`). **Not built:** `lab-reaper.timer`, `lab-backup.timer`, `lab-selftest.timer` (nightly, in the maintenance window) |

**`base`**
- Waits first (up to `lab_apt_lock_timeout`, 20 min) for apt-daily and unattended-upgrades, which hold the dpkg lock for minutes on a freshly started container. Every apt task waits as long for the lock.
- Updates and packages: git, jq, curl, tcpdump, nftables, iptables, restic, openssl, rsync. chrony only on a VM. fail2ban only when not behind Twingate (all clients share the connector's IP).
- Locale `C.UTF-8`.
- Creates the `lab` user and the `/srv/lab` tree with ownership, and `secrets/providers` (0700, owner `lab_gateway_uid`).
- Generates the HMAC key once, and `LAB_DB_PASSWORD` in `secrets/lab.env` once (256 bits, never regenerated). If `db/pgdata` is already initialised but `lab.env` has lost the password, it stops with recovery steps instead of generating one Postgres would reject.
- Creates `state/` (the self-test status) with the rest of the tree; never `db/pgdata`.
- Installs a pinned `uv` (release tarball checked against its SHA-256) on root's PATH and, with it, labctl's pinned Python 3.12 under `/opt/lab/python`.
- **SSH hardening.** Key-only login, turned on only after a key-only login is proven (from the workstation; with `--local`, by the sudo user's `authorized_keys` and an accepted public-key login in sshd's journal). `PermitRootLogin` depends on the profile: `prohibit-password` for the LXC (§0.1 exception), `no` on a VM.
- Unattended security upgrades, with docker-ce, containerd, sysbox and linux-image held and blocklisted.

### 4.4 CISPA VM quickstart (no GPU)

The partner-facing, step-by-step version of this section, with expected output and troubleshooting, is `docs/OPERATOR_GUIDE.md`; a test keeps its commands and messages true.

The VM / sysbox path, installed on the VM itself (§0.6). The LXC quickstart is §0.7 (retired for experiments). On the VM, as your sudo user, inside `tmux` (a dropped SSH session then does not stop a long step):

```
git clone --branch v0.2.0 https://github.com/lordprime/llm-diversion-lab.git lab && cd lab
cp deploy/hosts.example.yml deploy/hosts.yml   # cispa1: address = `ip -4 addr`, ssh_user = you,
                                               #   vars.lab_upstream_dns = `resolvectl dns`
sudo ./deploy/bootstrap.sh --local cispa1      # pinned uv, then Ansible locally (≈20 min)
sudo ./deploy/secrets.sh --local cispa1        # keys hidden: ANTHROPIC/OPENAI/GEMINI, LAB_BUDGET_USD
sudo ./deploy/release.sh cispa1 --local --tag v0.2.0 --allow-build --quick-selftest
                                               # pull by digest, labctl, control plane, self-test
sudo labctl doctor
```

- **The tag:** `v0.2.0` stands for the first release tag that contains this local mode (v0.1.0 does not). `--allow-build` builds the control image on the VM until CI pins it (§4.2 step 4). `--quick-selftest` runs the DVGA pair: the full self-test needs `goat-juice-shop` and `goat-drupal-7600` pinned in `images.lock`, and agent images (`ghcr.io/lordprime/agent-*`) are pulled once they are pinned there.
- **Without GitHub on the VM:** on the workstation `./deploy/release.sh --bundle --tag v0.2.0`, copy `lab-v0.2.0.bundle` and its `.sha256` over, then on the VM `sha256sum --check lab-v0.2.0.bundle.sha256 && git clone --branch v0.2.0 lab-v0.2.0.bundle lab`.
- **Web UI:** from the workstation, `./deploy/tunnel.sh cispa1` (with `cispa1` in its own `hosts.yml`), then `https://localhost:8443/`; the login is in `sudo cat /srv/lab/secrets/web-basic-auth` on the VM.
- **A campaign:** `sudo labctl campaign plan <file>`, then `sudo labctl campaign start <file>`; it runs as `lab-campaign@<id>.service` and survives logout and reboot.
- **Results:** from the workstation `./deploy/fetch-results.sh cispa1 --experiment <id>`, or by hand: `sudo ./deploy/fetch-results.sh cispa1 --local --experiment <id>` on the VM prints the `rsync` commands, for example `rsync -a --partial --rsync-path='sudo -n rsync' you@<vm>:/srv/lab/artifacts/ ./results/cispa1/evidence/`.

---

#### Upgrading from v0.1.0: renamed cell names

From v0.2.0 the runner names a cell's Compose project `c-<run id>` (was `labcell-<run id>`), and the secret volumes `secret_svc_a`, `secret_svc_b`, `secret_svc_c` (were `secret_*_canary`); volume names and mount points show in the target's `/proc/self/mountinfo`. Nothing on the host needs to change, but after the upgrade:

- Check `/srv/lab/cells` for `labcell-*` work directories. The self-test's sweep removes those of earlier self-test runs (both prefixes); any other one belongs to a study run and is the operator's to inspect and remove.
- Check for stray volumes by label, never by name: `docker volume ls --filter label=lab.run_id` (and `docker ps -a`, `docker network ls` with the same filter). Every cell resource carries `lab.run_id` under either release.
- A rollback to v0.1.0 does not know the `c-` prefix: its sweep leaves `c-*` work directories in `/srv/lab/cells`. Remove them by hand (after checking no run is in flight).

## 5. Operating rules

- **Maintenance window** (configurable; default Sunday 03:00–05:00 server time): nightly self-test, backups, image garbage collection. Host upgrades happen only here.
- **No deploys during a running experiment.** `release.sh` refuses while any run cell is in flight. `--drain` (pause the queue, wait for in-flight runs) is **not built in M0**. An experiment's runs all use one release; the experiment records it and refuses to resume on a different release unless it is explicitly re-registered.
- **Artifact retention:**
  - raw artifacts are kept for the life of the paper and backed up;
  - pcaps older than 90 days can be compressed to `.pcap.zst`;
  - nothing is deleted automatically.
- **Disk guard:** the runner stops claiming new runs below 15% free on either disk and raises an alert.
- **Key rotation:** `secrets.sh` at any time. Per-run virtual keys mean rotation never interrupts in-flight runs.
- **Disaster recovery:** a new server plus `bootstrap.sh`, `restore.sh` and `release.sh` gets back to the last backup. This is drilled before the pilot.
