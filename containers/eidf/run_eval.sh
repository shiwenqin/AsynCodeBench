#!/usr/bin/env bash
# Host-side launcher for the AsynCodeBench EIDF runner image.
#
#   containers/eidf/run_eval.sh build
#   containers/eidf/run_eval.sh check
#   containers/eidf/run_eval.sh smoke [task]
#   RUN_VERSION=official-v01 containers/eidf/run_eval.sh run <task|core|tvm|all>...
#   containers/eidf/run_eval.sh validate <run-version>
#   containers/eidf/run_eval.sh report <run-version>...
#   containers/eidf/run_eval.sh shell
#
# Environment:
#   ENV_FILE      host model profile
#                 (default: reproductions/async-swe-agents/.env.qwen35-9b)
#   DATA_ROOT     host directory for outputs, logs, reports, and TVM build caches
#                 (default: $HOME/asyncodebench-data)
#   RUNNER_IMAGE  runner image tag (default: asyncodebench-runner:v0.4.2)
# RUN_VERSION, MODEL_TAG, RUN_SINGLE/RUN_SERIAL/RUN_ASYNC_PRIVATE/RUN_CAID/
# RUN_ASYNC_MANAGER, CONTINUE_ON_ERROR, CLEAN_IMAGES_AFTER_TASK,
# REPORT_ALLOW_INVALID, and REPORT_PROTOCOLS are passed through to the
# container when set. MODEL_TAG set in ENV_FILE takes precedence, so use one
# ENV_FILE per model.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
image="${RUNNER_IMAGE:-asyncodebench-runner:v0.4.2}"
env_file="${ENV_FILE:-$repo_root/reproductions/async-swe-agents/.env.qwen35-9b}"
data_root="${DATA_ROOT:-$HOME/asyncodebench-data}"
docker_socket="${DOCKER_SOCKET:-/var/run/docker.sock}"
runner_outputs=/opt/asyncodebench/reproductions/async-swe-agents/outputs
passthrough_env=(
  RUN_VERSION MODEL_TAG CONTINUE_ON_ERROR CLEAN_IMAGES_AFTER_TASK
  RUN_SINGLE RUN_SERIAL RUN_ASYNC_PRIVATE RUN_CAID RUN_ASYNC_MANAGER
  REPORT_ALLOW_INVALID REPORT_PROTOCOLS
)

build_image() {
  if [[ "$(git -C "$repo_root" rev-parse --is-shallow-repository)" == "true" ]]; then
    echo "Shallow clone detected; Async-Manager needs full history: git fetch --unshallow" >&2
    exit 1
  fi
  DOCKER_BUILDKIT=1 docker build \
    -f "$repo_root/containers/eidf/Dockerfile" \
    --build-arg RUNNER_UID="$(id -u)" \
    --build-arg RUNNER_GID="$(id -g)" \
    --build-arg REVISION="$(git -C "$repo_root" rev-parse HEAD)" \
    -t "$image" \
    "$@" \
    "$repo_root"
}

run_container() {
  if [[ ! -f "$env_file" ]]; then
    echo "Missing model profile: $env_file" >&2
    echo "Create it with:" >&2
    echo "  cp $repo_root/reproductions/async-swe-agents/configs/model_profiles/qwen35-9b.env.example $env_file" >&2
    exit 1
  fi
  [[ -S "$docker_socket" ]] || { echo "Docker socket not found: $docker_socket" >&2; exit 1; }
  local image_uid
  if ! image_uid="$(docker image inspect -f '{{ index .Config.Labels "org.asyncodebench.runner-uid" }}' "$image" 2>/dev/null)"; then
    echo "Runner image $image not found; run: $0 build" >&2
    exit 1
  fi
  if [[ "$image_uid" != "$(id -u)" ]]; then
    echo "Runner image $image was built for UID $image_uid, not $(id -u); rebuild it with: $0 build" >&2
    exit 1
  fi

  mkdir -p "$data_root/outputs" "$data_root/pr_hard_builds" "$data_root/logs"
  data_root="$(cd "$data_root" && pwd -P)"
  env_file="$(readlink -f "$env_file")"

  local args=(
    --rm --init
    --name "asyncodebench-runner-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    # Workspaces bind host ports and reach vLLM on 127.0.0.1, like the
    # validated Linux setup in docs/LOCAL_VLLM_EXPERIMENT_RUNBOOK.md.
    --network host
    --user "$(id -u):$(id -g)"
    --group-add "$(stat -c %g "$docker_socket")"
    -v "$docker_socket:/var/run/docker.sock"
    -v "$env_file:/run/asyncodebench/model.env:ro"
    # The TVM build cache is bind-mounted into sibling workspace containers by
    # the host daemon, so it must have the same path inside and outside.
    -v "$data_root:$data_root"
    -v "$data_root/outputs:$runner_outputs"
    -e ENV_FILE=/run/asyncodebench/model.env
    -e ASYNCODEBENCH_EIDF_DATA_ROOT="$data_root"
    -e ASYNCODEBENCH_PR_HARD_BUILD_CACHE_ROOT="$data_root/pr_hard_builds"
    -e PR_HARD_BUILD_CACHE_ROOT="$data_root/pr_hard_builds"
  )
  local name
  for name in "${passthrough_env[@]}"; do
    if [[ -n "${!name+x}" ]]; then
      args+=(-e "$name")
    fi
  done
  if [[ -t 0 && -t 1 ]]; then
    args+=(-it)
  fi
  exec docker run "${args[@]}" "$image" "$@"
}

command="${1:-help}"
case "$command" in
  build)
    shift
    build_image "$@"
    ;;
  help|-h|--help)
    sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    ;;
  *)
    run_container "$@"
    ;;
esac
