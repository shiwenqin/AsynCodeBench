#!/usr/bin/env bash
# Keeps 127.0.0.1:<port> on this VM forwarded to the vLLM pod of the GPU
# Service Job. kubectl port-forward can keep running after its tunnel to the
# pod has died, so this also requests /v1/models through the tunnel and
# restarts the forward after two failed checks. Run it in its own tmux window
# for the whole campaign.
#
#   containers/eidf/k8s/port_forward.sh <namespace> [port]
#
# Environment: POD_SELECTOR (default app=asyncodebench-vllm-qwen35-9b),
# CHECK_INTERVAL in seconds (default 10).
set -uo pipefail

ns="${1:?usage: port_forward.sh <namespace> [port]}"
port="${2:-8007}"
selector="${POD_SELECTOR:-app=asyncodebench-vllm-qwen35-9b}"
interval="${CHECK_INTERVAL:-10}"

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

pf=""
trap '[[ -n "$pf" ]] && kill "$pf" 2>/dev/null; exit 0' INT TERM

while true; do
  pod="$(kubectl -n "$ns" get pod -l "$selector" --field-selector=status.phase=Running \
    -o name 2>/dev/null | head -n 1)"
  if [[ -z "$pod" ]] || ! kubectl -n "$ns" wait --for=condition=ready "$pod" --timeout=10m >/dev/null 2>&1; then
    log "waiting for a ready pod with $selector"
    sleep 10
    continue
  fi

  log "forwarding 127.0.0.1:$port -> ${pod#pod/}:$port"
  # Drop the per-connection lines; the health checks would print one every interval.
  kubectl -n "$ns" port-forward "$pod" "$port:$port" \
    > >(grep --line-buffered -v '^Handling connection') 2>&1 &
  pf=$!
  sleep 3

  failures=0
  while kill -0 "$pf" 2>/dev/null; do
    if curl -fsS -m 10 -o /dev/null "http://127.0.0.1:$port/v1/models" 2>/dev/null; then
      failures=0
    elif (( ++failures >= 2 )); then
      log "two failed checks through the tunnel; restarting it"
      kill "$pf" 2>/dev/null
      break
    fi
    sleep "$interval"
  done
  wait "$pf" 2>/dev/null
  pf=""
  log "forward stopped; restarting"
  sleep 2
done
