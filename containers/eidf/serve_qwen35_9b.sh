#!/usr/bin/env bash
# Serve Qwen/Qwen3.5-9B on this host in a vLLM container, using the server
# profile of the registered v0.4 baseline
# (manifests/release/v0.4/baselines/qwen35-9b-wcwidth-single-v01).
#
#   containers/eidf/serve_qwen35_9b.sh [gpu-id] [port]     defaults: 0 8007
#
# The flags below are recorded verbatim in ASYNCODEBENCH_VLLM_CONFIG_JSON of
# reproductions/async-swe-agents/configs/model_profiles/qwen35-9b.env.example;
# change both together. Keep one server profile for all five protocols.
set -euo pipefail

gpu_id="${1:-0}"
port="${2:-8007}"
[[ "$gpu_id" =~ ^[0-9]+$ ]] || { echo "gpu-id must be one GPU index" >&2; exit 1; }
[[ "$port" =~ ^[1-9][0-9]*$ ]] || { echo "port must be a positive integer" >&2; exit 1; }

# The baseline ran vLLM 0.28.1rc1.dev87 (CUDA 12.9 build). v0.28.0 is the
# nearest published release image; set VLLM_IMAGE to use another one.
image="${VLLM_IMAGE:-vllm/vllm-openai:v0.28.0-x86_64-cu129}"
model="${QWEN35_MODEL:-Qwen/Qwen3.5-9B}"
revision="${QWEN35_REVISION:-c202236235762e1c871ad0ccb60c8ee5ba337b9a}"
max_model_len="${QWEN35_MAX_MODEL_LEN:-131072}"
max_num_seqs="${QWEN35_MAX_NUM_SEQS:-4}"
max_batched_tokens="${QWEN35_MAX_BATCHED_TOKENS:-32768}"
gpu_memory_utilization="${QWEN35_GPU_MEMORY_UTILIZATION:-0.90}"
# Bind to loopback: host-network workspaces reach it, other machines do not.
host="${VLLM_HOST:-127.0.0.1}"
hf_cache="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"
container="${VLLM_CONTAINER_NAME:-asyncodebench-vllm-qwen35-9b-$port}"
ready_timeout="${VLLM_READY_TIMEOUT:-3600}"

if docker container inspect "$container" >/dev/null 2>&1; then
  echo "Container $container already exists. Inspect it with: docker logs $container" >&2
  echo "Remove it first to restart: docker rm -f $container" >&2
  exit 1
fi
mkdir -p "$hf_cache"

hf_token_args=()
if [[ -n "${HF_TOKEN:-}" ]]; then
  hf_token_args=(-e HF_TOKEN)
fi

echo "[Qwen3.5-9B] image=$image gpu=$gpu_id port=$port max_model_len=$max_model_len max_num_seqs=$max_num_seqs"
docker run -d \
  --name "$container" \
  --gpus "device=$gpu_id" \
  --network host \
  --ipc host \
  -v "$hf_cache:/root/.cache/huggingface" \
  "${hf_token_args[@]}" \
  -e VLLM_USE_FLASHINFER_SAMPLER=0 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --entrypoint vllm \
  "$image" serve "$model" \
    --revision "$revision" \
    --served-model-name "$model" \
    --host "$host" \
    --port "$port" \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --max-model-len "$max_model_len" \
    --gpu-memory-utilization "$gpu_memory_utilization" \
    --max-num-seqs "$max_num_seqs" \
    --max-num-batched-tokens "$max_batched_tokens" \
    --seed 1 \
    --generation-config auto \
    --language-model-only \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 >/dev/null

echo "[Qwen3.5-9B] waiting for http://127.0.0.1:$port/v1/models (first start downloads ~20 GB)"
waited=0
until curl -fsS "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; do
  if [[ "$(docker container inspect -f '{{.State.Running}}' "$container" 2>/dev/null)" != "true" ]]; then
    echo "vLLM container exited during startup:" >&2
    docker logs --tail 80 "$container" >&2 || true
    exit 1
  fi
  if (( waited >= ready_timeout )); then
    echo "vLLM not ready after ${ready_timeout}s; check: docker logs $container" >&2
    exit 1
  fi
  sleep 10
  waited=$((waited + 10))
done

echo "[Qwen3.5-9B] ready: $(curl -fsS "http://127.0.0.1:$port/version")"
docker logs "$container" 2>&1 | grep -iE 'maximum concurrency|KV cache' | tail -n 3 || true
echo "[Qwen3.5-9B] logs: docker logs -f $container    stop: docker rm -f $container"
