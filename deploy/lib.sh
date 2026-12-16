#!/usr/bin/env bash
# Shared helpers for the deploy scripts (docs/DEPLOYMENT.md §4). Sourced, not run.
#
# Environment overrides (for tests and unusual workstations):
#   LAB_HOSTS_FILE         inventory in the §4.1 format (default deploy/hosts.yml)
#   LAB_REPO_ROOT          git checkout that release.sh archives (default: this repo)
#   LAB_SSH_BIN            ssh client (default ssh); tests set it to `false`
#   LAB_PYTHON             a Python with PyYAML (default: an ephemeral `uv run` env)
#   LAB_ANSIBLE_CORE_SPEC  ansible-core requirement for uvx (default pinned below)
#
# For the test suite only (never set on a host or workstation):
#   LAB_LOCAL_SKIP_ROOT_CHECK=1  run a --local script without root
#   LAB_SYSROOT                  prefix for the paths lab_ensure_uv writes
set -Eeuo pipefail

LAB_DEPLOY_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
LAB_REPO_ROOT=${LAB_REPO_ROOT:-$(cd -- "$LAB_DEPLOY_DIR/.." && pwd)}
LAB_HOSTS_FILE=${LAB_HOSTS_FILE:-$LAB_DEPLOY_DIR/hosts.yml}
# shellcheck disable=SC2034 # read by secrets.sh, which sources this file
LAB_ENV_EXAMPLE=$LAB_DEPLOY_DIR/../.env.example
LAB_SSH_BIN=${LAB_SSH_BIN:-ssh}
LAB_ANSIBLE_CORE_SPEC=${LAB_ANSIBLE_CORE_SPEC:-ansible-core==2.22.0}
LAB_PYYAML_SPEC=pyyaml==6.0.3
LAB_RUNBOOK=${LAB_RUNBOOK:-docs/DEPLOYMENT.md §4.2}
LAB_STEP=""
# 1 when the script runs on the lab host itself (--local, lab_local_mode): host-side
# steps then run here with bash instead of over SSH, and Ansible connects locally.
LAB_LOCAL=0

# ------------------------------------------------------------------- messages

lab_info() { printf '%s\n' "$*"; }
lab_warn() { printf 'WARNING: %s\n' "$*" >&2; }

# lab_fail MESSAGE: print the failing step, the reason and the runbook pointer; exit 1.
lab_fail() {
	printf 'FAILED at step "%s": %s\nSee %s\n' "${LAB_STEP:-startup}" "$*" "$LAB_RUNBOOK" >&2
	exit 1
}

# lab_usage_error MESSAGE: a bad command line; exit 2.
lab_usage_error() {
	printf 'ERROR: %s (try --help)\n' "$*" >&2
	exit 2
}

lab_step() {
	LAB_STEP=$1
	printf '==> %s\n' "$1"
}

lab__on_err() {
	local rc=$1 line=$2 src=$3
	printf 'FAILED at step "%s" (exit %s, %s line %s)\nSee %s\n' \
		"${LAB_STEP:-startup}" "$rc" "${src##*/}" "$line" "$LAB_RUNBOOK" >&2
}
trap 'lab__on_err $? $LINENO "${BASH_SOURCE[0]}"' ERR

lab_require_cmd() {
	local cmd
	for cmd in "$@"; do
		command -v "$cmd" >/dev/null 2>&1 || lab_fail "'$cmd' is required on this workstation"
	done
}

# ------------------------------------------------------------------- python

# lab_python ARG...: Python in isolated mode with PyYAML, without touching the
# project environment or installing anything globally.
lab_python() {
	if [[ -n ${LAB_PYTHON:-} ]]; then
		"$LAB_PYTHON" -I "$@"
	else
		lab_require_cmd uv
		uv run --quiet --no-project --with "$LAB_PYYAML_SPEC" python3 -I "$@"
	fi
}

# Reads hosts.yml (§4.1), validates one host and prints it as shell assignments
# (mode "env") or writes it as an Ansible YAML/JSON inventory (mode "inventory").
read -r -d '' LAB__HOSTS_PY <<'PY' || true
import ipaddress, json, re, shlex, sys

import yaml

path, name, mode = sys.argv[1:4]


def die(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


KNOWN = {
    "address": str, "ssh_user": str, "ssh_port": int, "isolation": str, "access": str,
    "allow_containerd_pin": bool, "cloudflare_tunnel": bool, "max_parallel_cells": int,
    "backup_repo": str, "gpu": bool, "vars": dict,
}
DEFAULTS = {
    "ssh_port": 22, "allow_containerd_pin": False, "cloudflare_tunnel": False,
    "max_parallel_cells": 1, "backup_repo": "", "gpu": False, "vars": {},
}
CHOICES = {
    "isolation": ("lxc", "sysbox"),
    "access": ("twingate", "ssh-tunnel", "wireguard", "tailscale"),
}

if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
    die(f"host name {name!r} must be letters, digits, '-' or '_'")
try:
    with open(path, encoding="utf-8") as fh:
        hosts = yaml.safe_load(fh)
except FileNotFoundError:
    die(f"{path} not found: copy deploy/hosts.example.yml to deploy/hosts.yml and edit it")
except yaml.YAMLError as exc:
    die(f"{path} is not valid YAML: {exc}")
if not isinstance(hosts, dict) or name not in hosts:
    known = ", ".join(sorted(hosts)) if isinstance(hosts, dict) else "none"
    die(f"host {name!r} is not in {path} (hosts: {known})")
host = hosts[name]
if not isinstance(host, dict):
    die(f"{name}: expected a mapping of settings")
unknown = sorted(set(host) - set(KNOWN))
if unknown:
    die(f"{name}: unknown key(s) {', '.join(unknown)} (known: {', '.join(sorted(KNOWN))})")
for key in ("address", "ssh_user", "isolation", "access"):
    if key not in host:
        die(f"{name}: '{key}' is required")
cfg = {**DEFAULTS, **host}
for key, kind in KNOWN.items():
    if type(cfg[key]) is not kind:
        die(f"{name}: '{key}' must be a {kind.__name__}")
for key, choices in CHOICES.items():
    if cfg[key] not in choices:
        die(f"{name}: '{key}' must be one of {', '.join(choices)}")
try:
    ipaddress.ip_address(cfg["address"])
except ValueError:
    if not re.fullmatch(r"[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?", cfg["address"]):
        die(f"{name}: 'address' is neither an IP address nor a host name")
if not re.fullmatch(r"[a-z_][a-z0-9_-]*", cfg["ssh_user"]):
    die(f"{name}: 'ssh_user' is not a valid user name")
if not 1 <= cfg["ssh_port"] <= 65535:
    die(f"{name}: 'ssh_port' out of range")
if cfg["max_parallel_cells"] < 1:
    die(f"{name}: 'max_parallel_cells' must be at least 1")
# The same refusals as site.yml's pre-checks, made here so no script gets further.
if cfg["isolation"] == "sysbox" and cfg["ssh_user"] == "root":
    die(f"{name}: isolation sysbox (a VM) is provisioned by a non-root sudo user; "
        "ssh_user root is allowed only for the LXC profile (DEPLOYMENT §0.1)")
if cfg["gpu"] and cfg["isolation"] != "sysbox":
    die(f"{name}: gpu true needs isolation sysbox (a VM with the GPU passed through)")
if cfg["backup_repo"]:
    print(f"WARNING: {name}: backup_repo is set but unused (backups are not built in M0)",
          file=sys.stderr)
for key in cfg["vars"]:
    if not re.fullmatch(r"[a-z_][a-z0-9_]*", str(key)) or key in KNOWN or key.startswith("ansible_"):
        die(f"{name}: vars.{key} is not an allowed variable name")

scalars = {k: v for k, v in cfg.items() if k != "vars"}
if mode == "env":
    print(f"HOST_NAME={shlex.quote(name)}")
    for key, value in scalars.items():
        text = str(value).lower() if isinstance(value, bool) else str(value)
        print(f"HOST_{key.upper()}={shlex.quote(text)}")
elif mode in ("inventory", "inventory-local"):
    hostvars = {
        **cfg["vars"],
        **scalars,
        "ansible_host": cfg["address"],
        "ansible_user": cfg["ssh_user"],
        "ansible_port": cfg["ssh_port"],
        "ansible_python_interpreter": "/usr/bin/python3",
    }
    if mode == "inventory-local":
        # bootstrap.sh --local, run on the host itself: no SSH hop. ansible_user stays
        # the sudo user from hosts.yml, so the VM checks in site.yml still apply.
        hostvars["ansible_connection"] = "local"
        hostvars["lab_local_install"] = True
    with open(sys.argv[4], "w", encoding="utf-8") as fh:
        json.dump({"all": {"hosts": {name: hostvars}}}, fh, indent=2)
else:
    die(f"internal: unknown mode {mode!r}")
PY

# lab_load_host NAME: validate NAME in hosts.yml and set HOST_NAME, HOST_ADDRESS,
# HOST_SSH_USER, HOST_SSH_PORT, HOST_ISOLATION, HOST_ACCESS, HOST_ALLOW_CONTAINERD_PIN,
# HOST_CLOUDFLARE_TUNNEL, HOST_MAX_PARALLEL_CELLS and HOST_GPU.
lab_load_host() {
	local assignments
	assignments=$(lab_python -c "$LAB__HOSTS_PY" "$LAB_HOSTS_FILE" "$1" env) || exit 1
	eval "$assignments"
	LAB_SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=15 -p "$HOST_SSH_PORT")
	if ((LAB_LOCAL)); then
		lab__check_local_host
	fi
}

# lab_render_inventory NAME FILE: write NAME as an Ansible inventory (JSON is YAML);
# in local mode the host is reached with Ansible's local connection.
lab_render_inventory() {
	local mode=inventory
	((LAB_LOCAL)) && mode=inventory-local
	lab_python -c "$LAB__HOSTS_PY" "$LAB_HOSTS_FILE" "$1" "$mode" "$2" || exit 1
}

# ------------------------------------------------------------------- local mode

# lab_local_mode: the script runs on the lab host itself (--local), as root, against
# its own entry in hosts.yml. Call it before lab_load_host.
lab_local_mode() {
	LAB_LOCAL=1
	if ((EUID != 0)) && [[ ${LAB_LOCAL_SKIP_ROOT_CHECK:-0} != 1 ]]; then
		lab_usage_error "--local runs the host steps as root: start it with sudo"
	fi
}

# The combinations local mode refuses, before anything on the host changes.
lab__check_local_host() {
	local gpus addrs
	[[ $HOST_ISOLATION != lxc ]] ||
		lab_fail "$HOST_NAME is an LXC (isolation: lxc): provision it from the workstation \
(no --local). The LXC profile proves root's key login from there and needs its kernel \
modules loaded on the Proxmox host; --local is for a VM (isolation: sysbox)"
	# Caddy listens on `address`, and the SSH tunnel goes there: it must be this host's.
	addrs=$(ip -4 -o address show 2>/dev/null | awk '{sub(/\/.*/, "", $4); print $4}') || addrs=""
	grep -qxF -- "$HOST_ADDRESS" <<<"$addrs" ||
		lab_fail "address $HOST_ADDRESS (hosts.yml, $HOST_NAME) is not an IPv4 address of this host \
($(tr '\n' ' ' <<<"$addrs")): set it to the VM's own address"
	if [[ $HOST_GPU == true ]]; then
		gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null) || gpus=""
		[[ -n $gpus ]] ||
			lab_fail "$HOST_NAME has gpu: true but nvidia-smi shows no GPU here. The scripts never \
install the NVIDIA driver: install it and reboot, or set gpu: false (the CISPA VM has no GPU)"
	fi
	lab__check_ssh_sessions
}

# The lab turns IPv6 off (sysctl role) and its firewall admits SSH only on ssh_port.
# An SSH session over IPv6, or on another port, would be cut by the bootstrap and the
# operator locked out of a host they reach only over SSH, so both are refused.
lab__check_ssh_sessions() {
	local sessions line local_addr peer
	sessions=$(ss -Htnp state established 2>/dev/null) ||
		lab_fail "cannot list this host's SSH sessions (ss -Htnp)"
	while IFS= read -r line; do
		[[ $line == *'"sshd'* ]] || continue
		read -r _ _ local_addr peer _ <<<"$line"
		if [[ $peer == '['* && $peer != '[::ffff:'* ]]; then
			lab_fail "an SSH session reaches this host over IPv6 ($peer). The lab turns IPv6 \
off, which would cut it: reconnect over IPv4 and run this again"
		fi
		[[ ${local_addr##*:} == "$HOST_SSH_PORT" ]] ||
			lab_fail "an SSH session uses port ${local_addr##*:}, but ssh_port in hosts.yml is \
$HOST_SSH_PORT and the lab firewall admits SSH only there: fix ssh_port, then run this again"
	done <<<"$sessions"
}

# lab_ensure_uv: the pinned uv on root's PATH, as the base role installs it (same
# version, checksum and paths, read from its defaults), so a fresh VM can run Ansible
# through uvx before the base role has run. Nothing happens if it is already there.
lab_ensure_uv() {
	local defaults=$LAB_DEPLOY_DIR/ansible/roles/base/defaults/main.yml arch version sha
	local sysroot=${LAB_SYSROOT:-} dir tarball tmp tool
	arch=$(uname -m)
	version=$(sed -n 's/^base_uv_version: *"\([0-9.]*\)"$/\1/p' "$defaults")
	sha=$(sed -n "s/^  $arch: *\([0-9a-f]\{64\}\)\$/\1/p" "$defaults")
	[[ -n $version && -n $sha ]] ||
		lab_fail "no pinned uv for $arch in ${defaults#"$LAB_REPO_ROOT"/}"
	dir=$sysroot/usr/local/lib/lab-uv-$version
	if [[ ! -x $dir/uv ]]; then
		lab_info "Installing the pinned uv $version (checked against its SHA-256)"
		tarball=$sysroot/var/cache/lab-uv-$version-$arch.tar.gz
		tmp=$(mktemp "$tarball.XXXXXX")
		curl --fail --silent --show-error --location --proto '=https' --tlsv1.2 -o "$tmp" \
			"https://github.com/astral-sh/uv/releases/download/$version/uv-$arch-unknown-linux-gnu.tar.gz" ||
			{
				rm -f "$tmp"
				lab_fail "could not download uv $version"
			}
		if ! printf '%s  %s\n' "$sha" "$tmp" | sha256sum --check --status; then
			rm -f "$tmp"
			lab_fail "the uv $version download does not match its pinned SHA-256; nothing installed"
		fi
		mv -f "$tmp" "$tarball"
		rm -rf "$dir.new"
		mkdir -p "$dir.new"
		tar --extract --gzip --file "$tarball" --directory "$dir.new" --strip-components=1 --no-same-owner
		mv -T "$dir.new" "$dir"
	fi
	for tool in uv uvx; do
		ln -sfn "$dir/$tool" "$sysroot/usr/local/bin/$tool"
	done
}

# ------------------------------------------------------------------- remote

lab_ssh() {
	"$LAB_SSH_BIN" "${LAB_SSH_OPTS[@]}" "$HOST_SSH_USER@$HOST_ADDRESS" "$@"
}

# lab_remote SCRIPT [ARG...]: run deploy/remote/SCRIPT on the host as root, with no
# stdin (so ssh cannot swallow terminal input). In local mode it runs here.
lab_remote() {
	lab_remote_stdin "$@" </dev/null
}

# lab_remote_stdin SCRIPT [ARG...]: the same, with stdin passed through (secret values
# and release archives travel on stdin, never in argv). The script is shipped
# base64-encoded so no remote quoting is involved; ARGs are restricted to a safe
# character set.
lab_remote_stdin() {
	local script=$LAB_DEPLOY_DIR/remote/$1 arg b64 sudo=""
	shift
	[[ -f $script ]] || lab_fail "internal: missing $script"
	for arg in "$@"; do
		[[ $arg =~ ^[A-Za-z0-9._/:@=+-]+$ ]] || lab_fail "internal: unsafe remote argument"
	done
	if ((LAB_LOCAL)); then
		# On the host itself (already root): the same script, run here.
		bash "$script" "$@"
	else
		b64=$(base64 <"$script" | tr -d '\n')
		[[ $HOST_SSH_USER == root ]] || sudo="sudo -n "
		lab_ssh "${sudo}bash -c \"\$(printf %s $b64 | base64 -d)\" lab-remote $*"
	fi
}

# ------------------------------------------------------------------- usage

lab__lib_usage() {
	cat <<'EOF'
Usage: source deploy/lib.sh

Shared helpers for the deploy scripts (bootstrap.sh, secrets.sh, release.sh,
status.sh, tunnel.sh, fetch-results.sh). It is a library: source it, do not run it.

Functions: lab_load_host NAME, lab_render_inventory NAME FILE, lab_remote SCRIPT
[ARG...] (runs deploy/remote/SCRIPT on the host as root), lab_remote_stdin (the
same, with stdin), lab_local_mode (run on the host itself, --local), lab_ensure_uv,
lab_step, lab_fail, lab_python.

Environment overrides: LAB_HOSTS_FILE, LAB_REPO_ROOT, LAB_SSH_BIN, LAB_PYTHON,
LAB_ANSIBLE_CORE_SPEC.
EOF
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
	case ${1:-} in
	-h | --help)
		lab__lib_usage
		exit 0
		;;
	*)
		lab__lib_usage >&2
		exit 2
		;;
	esac
fi
