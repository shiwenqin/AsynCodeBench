# syntax=docker/dockerfile:1.7

# AsynCodeBench native-harness runner for EIDF.
#
# Build from the repository root (containers/eidf/run_eval.sh build does this):
#   docker build -f containers/eidf/Dockerfile -t asyncodebench-runner:v0.4.2 .
#
# The image holds this checkout with its full Git history, the locked OpenHands
# SDK revision, and the frozen runner environment. It contains the Docker CLI
# but no daemon: the harness starts an OpenHands workspace container for each
# protocol run (specialists get git worktrees inside it), so the image must run
# with the host Docker socket and host networking
# (containers/eidf/run_eval.sh supplies both).

ARG UV_VERSION=0.12.5
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# Same digest-pinned Ubuntu 22.04 base as containers/pr_hard_tvm; the validated
# Qwen3.5-9B baseline also ran on a glibc 2.35 host.
FROM ubuntu:22.04@sha256:2edbbc5dc405e9612ba3584ce95480277e3eb374407b5505fe26f17df77c7dbc

# Docker 27.2.1 is the client/daemon version recorded by the validated baseline.
# The client negotiates down to an older host daemon automatically.
ARG DOCKER_VERSION=27.2.1
ARG BUILDX_VERSION=0.17.1
ARG PYTHON_VERSION=3.12.12
# Match the host user that will run the container so outputs stay user-owned.
ARG RUNNER_UID=1000
ARG RUNNER_GID=1000
ARG RUN_HARNESS_TESTS=0
ARG REVISION=unknown

LABEL org.opencontainers.image.title="AsynCodeBench runner (EIDF)" \
      org.opencontainers.image.description="Native five-protocol AsynCodeBench harness for local vLLM endpoints" \
      org.opencontainers.image.source="https://github.com/KaituoZhang/AsynCodeBench" \
      org.opencontainers.image.revision="${REVISION}" \
      org.opencontainers.image.version="0.4.2" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.asyncodebench.runner-uid="${RUNNER_UID}"

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       ca-certificates curl git iproute2 procps \
    && rm -rf /var/lib/apt/lists/*

# The OpenHands SDK builds its agent-server image with `docker buildx build`.
RUN curl -fsSL "https://download.docker.com/linux/static/stable/x86_64/docker-${DOCKER_VERSION}.tgz" \
       | tar -xz -C /usr/local/bin --strip-components=1 docker/docker \
    && mkdir -p /usr/local/lib/docker/cli-plugins \
    && curl -fsSL -o /usr/local/lib/docker/cli-plugins/docker-buildx \
       "https://github.com/docker/buildx/releases/download/v${BUILDX_VERSION}/buildx-v${BUILDX_VERSION}.linux-amd64" \
    && chmod 0755 /usr/local/lib/docker/cli-plugins/docker-buildx \
    && docker --version \
    && docker buildx version

# uv is also needed at run time: the SDK runs `uv build --sdist` for the
# agent-server build context.
COPY --from=uv /uv /uvx /usr/local/bin/

# Async-Manager and the run bundle read Git state from the checkout; trust it
# regardless of which UID runs the container.
RUN groupadd --non-unique --gid "${RUNNER_GID}" runner \
    && useradd --non-unique --uid "${RUNNER_UID}" --gid "${RUNNER_GID}" \
       --create-home --shell /bin/bash runner \
    && git config --system --add safe.directory '*' \
    && mkdir -p /opt/asyncodebench /opt/uv-python \
    && chown runner:runner /opt/asyncodebench /opt/uv-python

USER runner
WORKDIR /opt/asyncodebench
COPY --chown=runner:runner . /opt/asyncodebench

# Mirrors scripts/setup_evaluation.sh for the runner environment only.
RUN uv python install "${PYTHON_VERSION}" \
    && python_bin="$(uv python find "${PYTHON_VERSION}")" \
    && test "$(git rev-parse --is-shallow-repository)" = "false" \
    && "$python_bin" scripts/materialize_openhands_sdk.py --require-clean \
    && uv sync --frozen --extra dev --python "$python_bin" \
       --project reproductions/async-swe-agents \
    && reproductions/async-swe-agents/.venv/bin/python \
       scripts/check_openhands_runtime_consistency.py --require-clean \
    && reproductions/async-swe-agents/.venv/bin/python \
       scripts/smoke_openhands_event_roundtrip.py \
    && reproductions/async-swe-agents/.venv/bin/asyncodebench tasks >/dev/null

RUN if [ "${RUN_HARNESS_TESTS}" = "1" ]; then \
      cd reproductions/async-swe-agents && .venv/bin/python -m pytest -q tests; \
    fi

ENV PATH=/opt/asyncodebench/reproductions/async-swe-agents/.venv/bin:${PATH} \
    UV_NO_SYNC=1 \
    BUILDKIT_PROGRESS=plain

WORKDIR /opt/asyncodebench/reproductions/async-swe-agents
ENTRYPOINT ["bash", "/opt/asyncodebench/containers/eidf/entrypoint.sh"]
CMD ["help"]
