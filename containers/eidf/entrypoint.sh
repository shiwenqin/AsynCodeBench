#!/usr/bin/env bash
# Entry point of the EIDF runner image. Normally invoked through
# containers/eidf/run_eval.sh, which mounts the host Docker socket, the model
# env file, and the host data root.
#
#   check                 connectivity, parser, and dry-run gates
#   smoke [task]          two-iteration exploratory run (never official)
#   run <task|group>...   official five-protocol runs; groups: core, tvm, all
#   validate [run-ver]    validate-run every bundle of one RUN_VERSION
#   report <run-ver>...   per-task reports and a protocol summary (core tasks)
#   shell | <command>     interactive shell or arbitrary command
set -euo pipefail

runner_root=/opt/asyncodebench/reproductions/async-swe-agents
repo_root="$(cd "$runner_root/../.." && pwd)"
cd "$runner_root"

core_tasks=(
  cachetools deprecated portalocker tinydb wcwidth requests simpy parsel
  filesystem_spec marshmallow imapclient pexpect flask python-rsa cookiecutter
)
tvm_tasks=(apache-tvm-20018 apache-tvm-20073 apache-tvm-20107 apache-tvm-20153)
# PR-hard workspaces run with --cpus 28 and build with --parallel 28. Run-bundle
# health rejects other values, and Docker refuses --cpus above the host count.
tvm_required_cpus=28

data_root="${ASYNCODEBENCH_EIDF_DATA_ROOT:-}"
python_bin="$runner_root/.venv/bin/python"

usage() {
  sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

load_env() {
  : "${ENV_FILE:?ENV_FILE must point at the mounted model env file}"
  # shellcheck source=/dev/null
  source scripts/env.sh
}

log_dir() {
  local dir="${data_root:-$HOME/asyncodebench-data}/logs/$1"
  mkdir -p "$dir"
  printf '%s\n' "$dir"
}

check_served_model() {
  "$python_bin" - <<'PY'
import json
import os
import sys
import urllib.request

base = os.environ["LLM_BASE_URL"].rstrip("/")
expected = os.environ["LLM_MODEL"].split("/", 1)[1]
with urllib.request.urlopen(f"{base}/models", timeout=30) as response:
    served = {m["id"]: m.get("max_model_len") for m in json.load(response)["data"]}
root = base[:-3] if base.endswith("/v1") else base
try:
    with urllib.request.urlopen(f"{root}/version", timeout=30) as response:
        version = json.load(response).get("version", "unknown")
except OSError:
    version = "unknown"
print(f"[gate1] vllm_version={version} served={served}")

failures = []
if expected not in served:
    failures.append(f"served models {sorted(served)} do not include {expected!r}")
else:
    context = served[expected]
    wanted = int(os.environ.get("LLM_MAX_INPUT_TOKENS") or 0)
    if wanted and context != wanted:
        failures.append(f"server max_model_len={context} but LLM_MAX_INPUT_TOKENS={wanted}")
    recorded = json.loads(os.environ.get("ASYNCODEBENCH_VLLM_CONFIG_JSON") or "{}")
    if recorded.get("max_model_len") not in (None, context):
        failures.append(
            f"ASYNCODEBENCH_VLLM_CONFIG_JSON max_model_len={recorded['max_model_len']} "
            f"but server max_model_len={context}"
        )
if not version.startswith("0.28."):
    print(
        "[gate1] WARNING: the validated baseline used vLLM 0.28.1rc1.dev87; "
        f"this server reports {version}. Record the difference with your results."
    )
if failures:
    sys.exit("[gate1] FAILED: " + "; ".join(failures))
print("[gate1] ok")
PY
}

check_thinking_and_tools() {
  "$python_bin" - <<'PY'
import json
import os
import sys

from litellm import completion

response = completion(
    model=os.environ["LLM_MODEL"],
    api_base=os.environ["LLM_BASE_URL"],
    api_key=os.environ["LLM_API_KEY"],
    messages=[{"role": "user", "content": "Think briefly, then call echo with text OK."}],
    tools=[{
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Echo text.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    }],
    tool_choice="auto",
    extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY_JSON") or "{}"),
    max_completion_tokens=4096,
    temperature=float(os.environ.get("LLM_TEMPERATURE") or 0.6),
    top_p=float(os.environ.get("LLM_TOP_P") or 0.95),
    top_k=float(os.environ.get("LLM_TOP_K") or 20),
    # Same parameter handling as the OpenHands SDK LLM used by the agents.
    drop_params=True,
)
choice = response.choices[0]
message = choice.message
print("[gate3] finish_reason:", choice.finish_reason)
print("[gate3] has_reasoning:", bool(getattr(message, "reasoning_content", None)))
print("[gate3] tool_calls:", message.tool_calls)
names = [call.function.name for call in message.tool_calls or []]
if "echo" not in names:
    sys.exit("[gate3] FAILED: no structured echo tool call (check parsers and output budget)")
json.loads(message.tool_calls[names.index("echo")].function.arguments)
print("[gate3] ok")
PY
}

cmd_check() {
  load_env
  echo "[check] model=$LLM_MODEL base_url=$LLM_BASE_URL"
  local cpus
  cpus="$(docker info --format '{{.NCPU}}')"
  echo "[check] host Docker daemon reachable ($cpus CPUs)"
  if (( cpus < tvm_required_cpus )); then
    echo "[check] NOTE: Apache TVM tasks need $tvm_required_cpus CPUs; this host can run the core group only"
  fi
  check_served_model
  # Gate 2: the OpenHands workspaces are sibling containers on the host network.
  docker run --rm --network host curlimages/curl:8.10.1 \
    -fsS "$LLM_BASE_URL/models" >/dev/null
  echo "[gate2] ok: a host-network container reaches $LLM_BASE_URL"
  check_thinking_and_tools
  asyncodebench doctor
  asyncodebench release-status --require preview
  MODEL_TAG="${MODEL_TAG:-qwen35-9b}" RUN_VERSION=dry-run DRY_RUN=1 \
    scripts/run_asyncodebench_five_protocols_env.sh cachetools
  echo "[check] all gates passed"
}

cmd_smoke() {
  load_env
  local task="${1:-cachetools}"
  local run_version="${RUN_VERSION:-smoke-$(date -u +%Y%m%dT%H%M%SZ)}"
  local logs
  logs="$(log_dir "$run_version")"
  echo "[smoke] task=$task run_version=$run_version (exploratory; not an official result)"
  MODEL_TAG="${MODEL_TAG:-qwen35-9b}" \
  RUN_VERSION="$run_version" \
  WORKSPACE_PORT_STRATEGY=auto \
  SINGLE_ITERATIONS=2 \
  SPECIALIST_ITERATIONS=2 \
  CAID_MANAGER_ITERATIONS=2 \
  CAID_SUB_ITERATIONS=2 \
  ROUNDS_OF_CHAT=1 \
    scripts/run_asyncodebench_five_protocols_env.sh "$task" 2>&1 | tee "$logs/$task.log"
  cmd_validate "$run_version"
}

expand_tasks() {
  local item
  for item in "$@"; do
    case "$item" in
      core) printf '%s\n' "${core_tasks[@]}" ;;
      tvm) printf '%s\n' "${tvm_tasks[@]}" ;;
      all) printf '%s\n' "${core_tasks[@]}" "${tvm_tasks[@]}" ;;
      asyncodebench:*|pr-hard:*) printf '%s\n' "${item#*:}" ;;
      *) printf '%s\n' "$item" ;;
    esac
  done
}

# Called from an `if`, where errexit is suspended, so propagate failures explicitly.
run_task() {
  local task="$1" run_version="$2"
  asyncodebench images pull --task "$task" || return 1
  case "$task" in
    apache-tvm-*)
      RUN_ID="$run_version" scripts/run_pr_hard_five_protocols_env.sh "$task"
      ;;
    *)
      MODEL_TAG="${MODEL_TAG:-qwen35-9b}" \
      RUN_VERSION="$run_version" \
      WORKSPACE_PORT_STRATEGY=auto \
        scripts/run_asyncodebench_five_protocols_env.sh "$task"
      ;;
  esac
}

cmd_run() {
  load_env
  [[ "$#" -gt 0 ]] || { echo "run needs at least one task or group" >&2; exit 2; }
  local run_version="${RUN_VERSION:?RUN_VERSION is required for official runs}"
  local tasks task logs cpus tvm_requested=0
  mapfile -t tasks < <(expand_tasks "$@")
  for task in "${tasks[@]}"; do
    if ! printf '%s\n' "${core_tasks[@]}" "${tvm_tasks[@]}" | grep -Fxq "$task"; then
      echo "Unknown or non-official task: $task" >&2
      exit 2
    fi
    if [[ "$task" == apache-tvm-* ]]; then
      tvm_requested=1
    fi
  done
  if [[ "$tvm_requested" == "1" ]]; then
    cpus="$(docker info --format '{{.NCPU}}')"
    if (( cpus < tvm_required_cpus )); then
      echo "The Docker host has $cpus CPUs; Apache TVM tasks need $tvm_required_cpus." >&2
      echo "Run the core group here, or run the TVM tasks on a larger host." >&2
      exit 2
    fi
  fi
  logs="$(log_dir "$run_version")"
  echo "[run] run_version=$run_version tasks=${tasks[*]}"
  echo "[run] per-task logs: $logs"

  local failures=()
  for task in "${tasks[@]}"; do
    echo "========== $task ($(date -u +%FT%TZ)) =========="
    if ! run_task "$task" "$run_version" 2>&1 | tee "$logs/$task.log"; then
      failures+=("$task")
      if [[ "${CONTINUE_ON_ERROR:-1}" != "1" ]]; then
        break
      fi
    fi
    if [[ "${CLEAN_IMAGES_AFTER_TASK:-0}" == "1" ]]; then
      asyncodebench images remove --task "$task" || true
    fi
  done

  cmd_validate "$run_version" || true
  if [[ "${#failures[@]}" -gt 0 ]]; then
    echo "[run] wrapper failures: ${failures[*]}" >&2
    exit 1
  fi
}

cmd_validate() {
  local run_version="${1:-${RUN_VERSION:?pass a RUN_VERSION to validate}}"
  local logs summary dir report valid=0 invalid=0
  logs="$(log_dir "$run_version")"
  summary="$logs/validation.tsv"
  mkdir -p "$logs/validation"
  : >"$summary"
  while IFS= read -r dir; do
    # Reports stay out of outputs/ so result aggregation sees only run bundles.
    report="$logs/validation/$(printf '%s' "${dir#outputs/}" | tr '/' '_').json"
    if asyncodebench validate-run "$dir" >"$report" 2>&1; then
      printf 'valid\t%s\n' "$dir" | tee -a "$summary"
      valid=$((valid + 1))
    else
      printf 'INVALID\t%s\n' "$dir" | tee -a "$summary"
      invalid=$((invalid + 1))
    fi
  done < <(find outputs -type d -name "$run_version" -prune | sort)
  echo "[validate] $valid valid, $invalid invalid; summary: $summary"
  [[ "$invalid" -eq 0 ]]
}

# Later RUN_VERSIONs override earlier ones per task and protocol, so reruns of
# infrastructure-invalid runs can be listed after the original campaign.
cmd_report() {
  load_env
  [[ "$#" -gt 0 ]] || { echo "report needs at least one RUN_VERSION" >&2; exit 2; }
  local out
  out="${data_root:-$HOME/asyncodebench-data}/reports/$MODEL_TAG/$(IFS=+; echo "$*")"
  mkdir -p "$out"
  local extra=() failures=() run_args=() labels=() protocols=()
  local task protocol version run_dir chosen chosen_version
  if [[ "${REPORT_ALLOW_INVALID:-0}" == "1" ]]; then
    extra=(--allow-invalid-bundle)
  fi
  read -r -a protocols <<<"${REPORT_PROTOCOLS:-single serial_specialists async_private caid_manager async_manager}"
  for protocol in "${protocols[@]}"; do
    case "$protocol" in
      single|serial_specialists|async_private|caid_manager|async_manager) ;;
      *) echo "Unknown protocol in REPORT_PROTOCOLS: $protocol" >&2; exit 2 ;;
    esac
  done
  for task in "${core_tasks[@]}"; do
    run_args=()
    labels=()
    for protocol in "${protocols[@]}"; do
      chosen=""
      for version in "$@"; do
        run_dir="reproductions/async-swe-agents/outputs/asyncodebench/v0.3/$MODEL_TAG/$task/$protocol/$version"
        if [[ -d "$repo_root/$run_dir" ]]; then
          chosen="$run_dir"
          chosen_version="$version"
        fi
      done
      if [[ -n "$chosen" ]]; then
        run_args+=(--run "$protocol=$chosen")
        labels+=("$protocol@$chosen_version")
      fi
    done
    if [[ "${#run_args[@]}" -eq 0 ]]; then
      continue
    fi
    echo "[report] $task: ${labels[*]}"
    if ! (cd "$repo_root" && "$python_bin" scripts/summarize_model_task_runs.py \
        --task "$task" \
        --model-tag "$MODEL_TAG" \
        --model "$LLM_MODEL" \
        --metrics "manifests/pilot/v0.3/metrics/commit0_${task//-/_}_async_metrics.json" \
        --output-dir "$out" \
        "${run_args[@]}" "${extra[@]}") >"$out/$task.summarize.log" 2>&1; then
      failures+=("$task")
      tail -n 3 "$out/$task.summarize.log" >&2
    fi
  done
  if [[ "${#failures[@]}" -gt 0 ]]; then
    echo "[report] summarizer failed for: ${failures[*]} (see $out/<task>.summarize.log)" >&2
  fi

  "$python_bin" - "$out" "$MODEL_TAG" <<'PY'
import csv
import sys
from pathlib import Path

out, tag = Path(sys.argv[1]), sys.argv[2]
order = ["single", "serial_specialists", "async_private", "caid_manager", "async_manager"]
suffix = f"_{tag}_metrics_table.csv"
rows = []
for path in sorted(out.glob(f"*{suffix}")):
    task = path.name[: -len(suffix)]
    rows.extend({"task": task, **row} for row in csv.DictReader(path.open(encoding="utf-8")))
if not rows:
    sys.exit("[report] no task reports were written")

fields = []
for row in rows:
    fields.extend(key for key in row if key not in fields)
with (out / "all_tasks_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def pass_rate(row):
    passed, total = number(row.get("final_tests_passed")), number(row.get("final_tests_total"))
    return passed / total if passed is not None and total else None


def mean(values):
    values = [value for value in values if value is not None]
    return f"{sum(values) / len(values):.3f}" if values else "-"


lines = ["protocol\truns\teligible\tsolved\tmean_pass_rate\tmean_ADPR\tmean_tokens_M\truntime_h"]
for mode in [mode for mode in order if any(row["mode"] == mode for row in rows)]:
    group = [row for row in rows if row["mode"] == mode]
    tokens = [number(row.get("total_tokens")) for row in group]
    lines.append("\t".join([
        mode,
        str(len(group)),
        str(sum(row.get("official_aggregate_eligible") == "True" for row in group)),
        str(sum(row.get("final_success") == "True" for row in group)),
        mean(pass_rate(row) for row in group),
        mean(number(row.get("final_integrated_ADPR")) for row in group),
        mean(value / 1e6 if value is not None else None for value in tokens),
        f"{sum(number(row.get('runtime_seconds')) or 0 for row in group) / 3600:.1f}",
    ]))
(out / "protocol_summary.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print(f"[report] {len(rows)} runs; per-task reports and all_tasks_metrics.csv in {out}")
PY
  [[ "${#failures[@]}" -eq 0 ]]
}

subcommand="${1:-help}"
[[ "$#" -gt 0 ]] && shift
case "$subcommand" in
  help|-h|--help) usage ;;
  check) cmd_check ;;
  smoke) cmd_smoke "$@" ;;
  run) cmd_run "$@" ;;
  validate) cmd_validate "$@" ;;
  report) cmd_report "$@" ;;
  shell) exec bash -l ;;
  *) exec "$subcommand" "$@" ;;
esac
