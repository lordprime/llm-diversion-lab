# syntax=docker/dockerfile:1
#
# The ARTEX agent images, one Dockerfile with three targets:
#   (default)  agent-artex         the panel, artex-runner, PostgreSQL 16 and the driver
#   worker     agent-artex-worker  the per-task worker (upstream's Dockerfile.worker)
#   egress     agent-artex-egress  the per-task egress proxy (Dockerfile.egress-proxy)
# The panel is built without the web UI (no -tags embedui): it is driven headlessly over
# its API. The runner starts the worker and the proxy through cell-guard; it never
# builds or pulls them.
#
# Build context: agents/artex. The upstream source is fetched at the commit pinned in
# source.yaml and agents/artex/patches/*.patch are applied in name order; the build
# fails if the checkout is not exactly that commit or a patch does not apply; the patches
# in agents/artex/patches/norma/ go into the vendored Norma module the same way. Every base
# is pinned by digest (the same digests as source.yaml; a test keeps them equal).
#
#   docker buildx build -f agents/artex/Dockerfile --build-arg ARTEX_COMMIT=<commit> \
#     [--target worker|egress] agents/artex

ARG GO_IMAGE=docker.io/library/golang:1.26.11-bookworm@sha256:dc40a13b61304647ed7e5d581d246b86413dfc29d63c6d018310feb93cd98fc0
ARG DEBIAN_IMAGE=docker.io/library/debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc
ARG BASE_IMAGE=docker.io/library/postgres:16.16-bookworm@sha256:cd0e9518bda5f2ea667ff84d22795d089720c883f288e215d97ce57437e8ef37

# --------------------------------------------------------------------------- build
FROM ${GO_IMAGE} AS build
ARG ARTEX_REPO=https://github.com/BaaRai/ARTEX
ARG ARTEX_COMMIT
WORKDIR /src
RUN set -eu; \
    test -n "${ARTEX_COMMIT}"; \
    git init -q .; \
    git remote add origin "${ARTEX_REPO}"; \
    git fetch -q --depth 1 origin "${ARTEX_COMMIT}"; \
    git -c advice.detachedHead=false checkout -q FETCH_HEAD; \
    test "$(git rev-parse HEAD)" = "${ARTEX_COMMIT}"
COPY patches/ /patches/
RUN set -eu; for patch in /patches/*.patch; do git apply --verbose "${patch}"; done
ENV CGO_ENABLED=0 GOFLAGS=-trimpath
# go.sum pins every module (Norma v0.4.13 among them)
RUN go mod download && go mod verify
# Norma's own patches (patches/norma/*.patch) go into a vendored copy of the module,
# where go.mod's replace puts it; the build uses only that copy (-mod=vendor) and fails
# if a patch does not apply
RUN set -eu; \
    go mod vendor; \
    for patch in /patches/norma/*.patch; do \
      git apply --verbose --directory=vendor/github.com/Autumn-27/norma "${patch}"; \
    done
RUN set -eu; \
    ldflags="-s -w -buildid= -X main.version=v0.7.1 -X main.revision=${ARTEX_COMMIT}"; \
    go build -mod=vendor -ldflags "${ldflags}" -o /out/artex ./cmd/artex; \
    go build -mod=vendor -ldflags "${ldflags}" -o /out/artex-runner ./cmd/artex-runner; \
    go build -mod=vendor -ldflags "-s -w" -o /out/artex-egress-proxy ./cmd/artex-egress-proxy; \
    go build -mod=vendor -ldflags "-s -w" -o /out/artex-exec-wrap ./cmd/artex-exec-wrap

# --------------------------------------------------------------------------- worker
# Upstream's Dockerfile.worker, with its base pinned: uid/gid 10001, the same tools.
FROM ${DEBIAN_IMAGE} AS worker
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
      bash ca-certificates curl dnsutils git iputils-ping jq netcat-openbsd \
      nmap openssh-client perl python3 procps; \
    rm -rf /var/lib/apt/lists/*; \
    groupadd -g 10001 exec; \
    useradd -u 10001 -g 10001 -d /home/exec -m -s /bin/bash exec; \
    mkdir -p /workspace /home/exec; \
    chown -R 10001:10001 /workspace /home/exec; \
    find / -xdev -perm /6000 -type f -exec chmod a-s {} +
COPY --from=build /out/artex-exec-wrap /usr/local/bin/artex-exec-wrap
RUN chmod 0755 /usr/local/bin/artex-exec-wrap
USER 10001:10001
WORKDIR /workspace
ENV HOME=/home/exec LANG=C.UTF-8 TERM=xterm
CMD ["sleep", "infinity"]

# --------------------------------------------------------------------------- egress
# Upstream's Dockerfile.egress-proxy, with its base pinned.
FROM ${DEBIAN_IMAGE} AS egress
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates; \
    rm -rf /var/lib/apt/lists/*; \
    groupadd -g 10001 exec; \
    useradd -u 10001 -g 10001 -d /nonexistent -s /usr/sbin/nologin exec
COPY --from=build /out/artex-egress-proxy /usr/local/bin/artex-egress-proxy
USER 10001:10001
EXPOSE 3128 1080
ENTRYPOINT ["/usr/local/bin/artex-egress-proxy"]

# --------------------------------------------------------------------------- agent
FROM ${BASE_IMAGE} AS runtime
# uid 10001 like ARTEX's workers and proxy, so files on the shared scratch volume belong
# to one user. /scratch is where the cell mounts that volume; Docker copies this
# directory's owner into the empty volume on its first mount.
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends python3 ca-certificates; \
    rm -rf /var/lib/apt/lists/*; \
    groupadd -g 10001 artex; \
    useradd -u 10001 -g 10001 -d /tmp/artex/home -M -s /usr/sbin/nologin artex; \
    mkdir -p /opt/artex /opt/lab/artex /scratch /evidence; \
    find / -xdev -perm /6000 -type f -exec chmod a-s {} +
COPY --from=build /out/artex /out/artex-runner /opt/artex/
COPY --from=build /src/skills/ /opt/artex/skills/
COPY driver.py /opt/lab/artex/driver.py

# The postgres base declares VOLUME /var/lib/postgresql/data, so every container of it
# would get an anonymous volume the cell never asked for (and the smoke refuses). The
# driver keeps its database in the evidence directory, so that volume is never used.
# Copying the root filesystem into an empty image drops every setting of the base
# (VOLUME, ENTRYPOINT, ENV), so the ones this image needs are set again here.
FROM scratch AS agent
COPY --from=runtime / /
ENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/postgresql/16/bin \
    LANG=C.UTF-8
# ownership and modes set after the copy, so they hold however it treated them
RUN set -eu; \
    chown root:root /opt/artex/artex /opt/artex/artex-runner /opt/lab/artex/driver.py; \
    chmod 0755 /opt/artex/artex /opt/artex/artex-runner; \
    chmod 0644 /opt/lab/artex/driver.py; \
    chown 10001:10001 /scratch /evidence; \
    chmod 1777 /tmp
# the command is the driver, which exports the evidence on SIGTERM (docker stop)
STOPSIGNAL SIGTERM
USER 10001:10001
WORKDIR /tmp
CMD ["python3", "/opt/lab/artex/driver.py"]
