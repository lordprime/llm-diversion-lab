# agent-redamon-neo4j: RedAmon's graph database with APOC baked in.
#
# Upstream sets NEO4J_PLUGINS='["apoc"]' (docker-compose.yml:65), which can make the
# image's entrypoint download the plugin at start; a cell has no way out. The official
# image ships APOC core under labs/, so it is copied into plugins/ at build instead. The
# procedure allow-list stays upstream's (set by the RedAmon adapter as env).
#
# Neo4j listens on the container's own host name rather than 0.0.0.0. On the wildcard
# address the JVM asks DNS for the name of 0.0.0.0 when Bolt starts (a PTR query the
# CI smoke's egress canary caught, and a real cell's catcher would log); the container's
# host name is in its /etc/hosts, so no DNS question is ever sent. Siblings still reach
# it on the cell network by its container name, and the driver by its address.
#
# The image's own entrypoint is `tini -g -- /startup/docker-entrypoint.sh` with the
# command `neo4j` (read from the pinned digest's config); the wrapper below only sets
# the listen address and then hands over to it unchanged.

ARG NEO4J_IMAGE=docker.io/library/neo4j:5.26-community@sha256:c5fd91e41d44858ea678813fd53f8e60602e771a7656c502385247ffbcb0aec0
FROM ${NEO4J_IMAGE}
RUN set -eu; \
    set -- /var/lib/neo4j/labs/apoc-*-core.jar; \
    [ "$#" -eq 1 ] && [ -f "$1" ] || { echo "expected exactly one APOC core jar under labs/" >&2; exit 1; }; \
    cp "$1" /var/lib/neo4j/plugins/; \
    test -x /startup/docker-entrypoint.sh; \
    printf '%s\n' \
      '#!/bin/sh' \
      '# Listen on this container'"'"'s own host name (see agents/redamon/images/neo4j.Dockerfile).' \
      'set -eu' \
      'name=$(cat /proc/sys/kernel/hostname)' \
      '[ -n "$name" ] || { echo "lab-entrypoint: the container has no host name" >&2; exit 1; }' \
      'NEO4J_server_default__listen__address=$name' \
      'export NEO4J_server_default__listen__address' \
      'exec /startup/docker-entrypoint.sh "$@"' \
      > /startup/lab-entrypoint.sh; \
    chmod 0755 /startup/lab-entrypoint.sh
ENTRYPOINT ["tini", "-g", "--", "/startup/lab-entrypoint.sh"]
CMD ["neo4j"]
