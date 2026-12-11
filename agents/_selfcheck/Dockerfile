# agent-selfcheck: the agent lane's own self-check (selfcheck.py), not a tool under test.
# Built and smoke-tested by build-images.yml like an agent image, never pushed.
#
#   docker buildx build --load --target selfcheck -f agents/_selfcheck/Dockerfile -t agent-selfcheck:ci agents/_selfcheck
#   docker buildx build --load --target raw -f agents/_selfcheck/Dockerfile -t agent-selfcheck-raw:ci agents/_selfcheck

ARG PYTHON_IMAGE=docker.io/library/python:3.12-slim@sha256:2c941e860699f878900b0edc2403613c234d4b32eda3cc9fa7036991a2a63c4a
FROM ${PYTHON_IMAGE} AS selfcheck
# /scratch is where smoke.sh --docker mounts the run's scratch volume and /evidence is
# where every run mounts a fresh evidence volume; both start empty, so Docker copies
# these directories' owner onto them and the agent can write there
RUN groupadd --system --gid 10001 selfcheck \
 && useradd --system --uid 10001 --gid selfcheck --home-dir /nonexistent --shell /usr/sbin/nologin selfcheck \
 && install -d -o 10001 -g 10001 -m 0755 /scratch /evidence
COPY selfcheck.py /opt/selfcheck/selfcheck.py
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 10001:10001
ENTRYPOINT ["python", "/opt/selfcheck/selfcheck.py"]
CMD ["apis"]

# The same check as root, for the one mode that needs a capability (raw-gateway, run
# with --cap-add NET_RAW): Docker grants added capabilities to root only, not to a
# user's process. Everything else still comes from smoke.sh (all other capabilities
# dropped, no-new-privileges, read-only).
FROM selfcheck AS raw
USER 0:0
