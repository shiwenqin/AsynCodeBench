# AsynCodeBench on EIDF with Qwen3.5-9B

These files package the native five-protocol harness as a Docker image and
serve `Qwen/Qwen3.5-9B` with vLLM. They use the same model, sampling, and
server settings as the registered v0.4 baseline
[`qwen35-9b-wcwidth-single-v01`](../../manifests/release/v0.4/baselines/qwen35-9b-wcwidth-single-v01/run_metadata.json).

| File | Purpose |
| --- | --- |
| `Dockerfile` | Runner image: this checkout with full Git history, the locked OpenHands SDK, and the frozen `uv` environment |
| `run_eval.sh` | Host launcher: builds the image and runs it with the Docker socket, host networking, and data mounts |
| `entrypoint.sh` | In-image commands: `check`, `smoke`, `run`, `validate`, `report`, `shell` |
| `status.py` | Campaign progress table, run on the VM with `python3` |
| `merge_lora.py` | Merges a PEFT LoRA adapter into a copy of the base checkpoint, run in the vLLM pod |
| `compare.py` | Side-by-side comparison of model versions, run on the VM with `python3` |
| `serve_qwen35_9b.sh` | vLLM server container on a GPU VM |
| `k8s/vllm-qwen35-9b.yaml` | Alternative vLLM server on the EIDF GPU Service (a Job) |
| `k8s/hf-cache-pvc.yaml` | Model cache volume for that Job, created once |
| `k8s/port_forward.sh` | Health-checked `kubectl port-forward` from the VM to that Job |
| `../../reproductions/async-swe-agents/configs/model_profiles/qwen35-9b.env.example` | Model profile |

## How it fits together

```text
EIDF VM with Docker
  asyncodebench-runner container   (--network host, host Docker socket)
    |  docker run / docker buildx  (host daemon)
    v
  OpenHands workspace container    (host network, one per protocol run;
    |                                specialists use git worktrees inside it)
    |  OpenAI-compatible requests to http://127.0.0.1:8007/v1
    v
  vLLM serving Qwen/Qwen3.5-9B
    A. container on the same GPU VM            serve_qwen35_9b.sh
    B. GPU Service Job + kubectl port-forward  k8s/vllm-qwen35-9b.yaml
```

The harness starts its own Docker containers. It cannot run inside a GPU
Service pod, so it always runs on a VM. Option A matches the topology of the
validated baseline and is preferred. Option B is for projects whose GPUs come
only from the GPU Service.

## Host requirements

- Linux `x86_64` VM with Docker Engine, and your user in the `docker` group.
  The runner gets the Docker socket, which is root-equivalent on that VM.
- Option A only: a GPU VM flavour (requested through the EIDF helpdesk), an
  NVIDIA driver, and the NVIDIA Container Toolkit.
- Option B only: `kubectl` access to your GPU Service namespace from the VM.
- Disk for Docker: 150 GB or more free on the partition that holds Docker's
  data root (`docker info --format '{{.DockerRootDir}}'`, usually
  `/var/lib/docker`), not just in your home directory. This holds the vLLM
  image, 19 task images (the four TVM images are about 9 GB), and the derived
  OpenHands images. The model cache needs about 20 GB more.
- CPU: the four TVM tasks run each workspace with `--cpus 28` and build with
  `--parallel 28`, and validation rejects other values. They need a Docker
  host with at least 28 CPUs and, as an estimate, 64 GB of RAM. The 15 core
  tasks run on a small VM. `run` refuses TVM tasks on a host with fewer CPUs.
- Outbound access to Docker Hub, ghcr.io, GitHub, PyPI, and Hugging Face.

## 1. Check out on EIDF

```bash
git clone https://github.com/KaituoZhang/AsynCodeBench.git
cd AsynCodeBench
```

Use a full clone. Async-Manager compares its sources against a frozen
revision, so `--depth 1` does not work. Bring these files over with Git (for
example, through a fork). Do not copy a Windows working tree, because its
CRLF line endings break the shell scripts.

## 2. Build the runner image

```bash
bash containers/eidf/run_eval.sh build
```

The image is built for your UID so that outputs stay owned by you. Rebuild it
after you pull new commits; the checkout is baked into the image.

## 3. Start the model server

Option A, on the GPU VM:

```bash
bash containers/eidf/serve_qwen35_9b.sh 0 8007
```

The script waits until `/v1/models` responds, then prints the vLLM version and
the KV-cache lines from the startup log. Check that the reported maximum
concurrency at 131,072 tokens is at least 1 (ideally about 4). The baseline
ran on an A100 80GB; EIDF GPU VMs list A100 40GB.

Option B, from the VM. First fill in `<namespace>` and `<vm-username>` and
verify the EIDF-specific fields in the manifest, then:

```bash
kubectl -n <namespace> apply -f containers/eidf/k8s/hf-cache-pvc.yaml   # once
# EIDF requires generateName for Jobs, so use create, not apply.
kubectl -n <namespace> create -f containers/eidf/k8s/vllm-qwen35-9b.yaml
kubectl -n <namespace> get pods -l app=asyncodebench-vllm-qwen35-9b -w

# Keep this running in its own tmux window for the whole campaign.
bash containers/eidf/k8s/port_forward.sh <namespace>
```

`kubectl port-forward` can keep running after its tunnel to the pod has died,
and every model request then fails with `Connection error`. `port_forward.sh`
requests `/v1/models` through the tunnel every 10 seconds and restarts the
forward after two failed checks. It also waits for the pod to be ready. The
Job sets `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=3600`: with vLLM's 5-second default,
the server closes pooled connections that clients still reuse, and each such
close tears down the whole forward.

## 4. Create the model profile

```bash
cp reproductions/async-swe-agents/configs/model_profiles/qwen35-9b.env.example \
   reproductions/async-swe-agents/.env.qwen35-9b
```

This is the default `ENV_FILE`. It is ignored by Git and excluded from the
image. It is mounted at run time.

## 5. Run the gates

```bash
bash containers/eidf/run_eval.sh check
```

This checks that the served model and context length match the profile, that
a host-network container can reach vLLM, and that thinking plus structured
tool calls parse correctly. It then runs `asyncodebench doctor` and a
five-protocol dry-run.

## 6. Smoke test

```bash
bash containers/eidf/run_eval.sh smoke cachetools
```

The smoke runs all five protocols on a two-iteration budget and validates the
bundles. Smoke runs deviate from the official profile and never enter results.

## 7. Official runs

Run inside `tmux`, because a full campaign takes days:

```bash
RUN_VERSION=official-v01 bash containers/eidf/run_eval.sh run all
```

`run` accepts task names and the groups `core` (15 tasks), `tvm` (4), and
`all` (19). Tasks run one after another, and each task runs its five protocols
in sequence. To run a single protocol, set the wrapper flags, for example
`RUN_SINGLE=1 RUN_SERIAL=0 RUN_ASYNC_PRIVATE=0 RUN_CAID=0 RUN_ASYNC_MANAGER=0`.
On a small disk, set `CLEAN_IMAGES_AFTER_TASK=1` to remove each task image
after its run.

Never reuse a `RUN_VERSION`. After an interruption or an infrastructure
failure, keep the old directories and rerun the affected tasks with a new
version.

To follow progress, in any window and while runs continue:

```bash
python3 containers/eidf/status.py --protocols "single serial_specialists async_private" \
  official-v01 official-v01-rerun1
```

It prints one row per task and protocol for the last listed version that has
the run: the state (`valid`, `invalid`, `review_required`, `running`,
`stalled` for a run without writes for 15 minutes while a runner container is
up, `no_bundle` for a run that stopped without a bundle, or `not_started`), final
tests passed out of collected, whether the task was solved, and the hard
failures or the agents' stop reasons. A per-protocol summary follows. The
state is the one the harness recorded; `validate` is the authoritative check.

## 8. Reports

```bash
bash containers/eidf/run_eval.sh report official-v01
```

`report` runs `scripts/summarize_model_task_runs.py` for every core task that
has runs under the given versions. It writes the per-task Markdown, CSV, and
artifact index files, `all_tasks_metrics.csv`, and `protocol_summary.tsv`. List
rerun versions after the original, for example `report official-v01
official-v01-rerun1`; for each task and protocol the last existing version is
used. Invalid bundles fail the task's report. `REPORT_ALLOW_INVALID=1` admits
them for diagnosis only. `REPORT_PROTOCOLS` limits the report to some
protocols, for example `REPORT_PROTOCOLS="single serial_specialists async_private"`.

`scripts/aggregate_model_task_results.py` builds the official aggregate. It
requires all 19 tasks with the four- or five-protocol set, so it does not apply
to a subset campaign.

## Another checkpoint or a LoRA adapter

Use one model profile, one `MODEL_TAG`, and a `RUN_VERSION` of its own per
checkpoint; logs are grouped by `RUN_VERSION` only. A checkpoint must keep the
Qwen3.5 chat template, because the `qwen3_coder` and `qwen3` parsers depend on
it (`check` tests this).

A PEFT LoRA adapter (`adapter_config.json` and `adapter_model.safetensors`) is
merged into a full copy of the base model with `merge_lora.py`, which keeps the
base files and shard layout so the merge is served with the base model's
flags. Serving adapters through vLLM's LoRA path instead would change the
kernels and throughput that the runtime metrics compare. Run the merge in a
running vLLM pod, which has torch, the base weights, and the memory:

```bash
ns=<namespace>; a=ft1; ft=qwen35-9b-$a        # adapter files in ~/adapters/$a on the VM
pod=$(kubectl -n $ns get pod -l app=asyncodebench-vllm-qwen35-9b \
  --field-selector=status.phase=Running -o name | head -n 1)
kubectl -n $ns exec "$pod" -- mkdir -p /cache/adapters /cache/checkpoints
kubectl -n $ns exec "$pod" -- df -h /cache    # each merged checkpoint needs about 20 GB
kubectl -n $ns cp containers/eidf/merge_lora.py "${pod#pod/}:/cache/adapters/merge_lora.py"
kubectl -n $ns cp ~/adapters/$a "${pod#pod/}:/cache/adapters/$a"
kubectl -n $ns exec "$pod" -- python3 /cache/adapters/merge_lora.py \
  --base /cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --adapter /cache/adapters/$a --out /cache/checkpoints/$ft
ckpt_id=lora-$(sha256sum ~/adapters/$a/adapter_model.safetensors | cut -c1-16)
```

The merged checkpoint records the adapter's hashes in `merge_info.json`. For a
full checkpoint, copy it instead with
`kubectl -n $ns cp /path/to/checkpoint "${pod#pod/}:/cache/checkpoints/$ft"`
and set `ckpt_id` to its training run or weights hash. Then serve it under its
own name:

```bash
kubectl -n $ns delete job -l app=asyncodebench-vllm-qwen35-9b

sed -e "s/<namespace>/$ns/g" -e "s/<vm-username>/$USER/g" \
    -e "s#\"serve\", \"Qwen/Qwen3.5-9B\"#\"serve\", \"/cache/checkpoints/$ft\"#" \
    -e '/--revision=/d' \
    -e "s#--served-model-name=Qwen/Qwen3.5-9B#--served-model-name=$ft#" \
    containers/eidf/k8s/vllm-qwen35-9b.yaml > ~/vllm-$ft.yaml
kubectl -n $ns create -f ~/vllm-$ft.yaml

sed -e "s#openai/Qwen/Qwen3.5-9B#openai/$ft#g" \
    -e "s#\"model\":\"Qwen/Qwen3.5-9B\",\"revision\":\"[0-9a-f]*\"#\"model\":\"/cache/checkpoints/$ft\",\"revision\":\"$ckpt_id\"#" \
    -e "s#^MODEL_TAG=.*#MODEL_TAG=$ft#" \
    reproductions/async-swe-agents/.env.qwen35-9b > reproductions/async-swe-agents/.env.$ft
```

Then run `check`, `run`, and `report` with
`ENV_FILE=reproductions/async-swe-agents/.env.$ft`, and `status.py` with
`--model-tag $ft`. The new Job keeps the `app` label, so `port_forward.sh`
switches to the new pod by itself. The 60 GiB cache volume holds the base model
and about two full-weight checkpoints. To make room, delete a checkpoint after
its campaign; an adapter can be merged again.

### Comparing checkpoints

`compare.py` reads the run bundles of several models and pairs their runs by
task and protocol. Give each model as `LABEL=MODEL_TAG:VERSION[,VERSION...]`,
the reference model first and reruns after the version they replace:

```bash
python3 containers/eidf/compare.py --protocols "single serial_specialists async_private" \
  --csv ~/asyncodebench-data/reports/compare.csv \
  base=qwen35-9b:base-v01,base-v01-r2 \
  ft1=qwen35-9b-ft1:ft1-v01
```

It prints four things:
- one line per model with its served model name, to confirm which checkpoint
  each campaign ran against;
- the pass rate of every task and protocol with the difference to the
  reference;
- a per-protocol summary of solved tasks, mean pass rate, final-integrated
  ADPR, tokens, model calls, and runtime;
- the paired differences to the reference, with a 95% bootstrap interval
  that resamples tasks, and counts of tasks that did better, the same, or worse.

Only valid bundles count. The summaries use the tasks for which every model has
a valid run and name the tasks they leave out. A run whose tests failed to
collect or timed out is scored against the task's full test count, as in
`report`. With one run per task and protocol, the interval covers task
variation and sampling noise together; an interval that includes 0 is not
evidence of a difference.

## Outputs

Under `DATA_ROOT` (default `~/asyncodebench-data`):

```text
outputs/asyncodebench/v0.3/qwen35-9b/<task>/<protocol>/<run-version>/
outputs/pr_hard/v0.4/<model>/<apache-tvm-task>/<protocol>/<run-version>/
logs/<run-version>/<task>.log
logs/<run-version>/validation.tsv
reports/<model-tag>/<run-version>/protocol_summary.tsv
```

To revalidate later, run `bash containers/eidf/run_eval.sh validate <run-version>`.
For metric aggregation, see
[`docs/MODEL_EXPERIMENT_RUNBOOK.md`](../../docs/MODEL_EXPERIMENT_RUNBOOK.md).

## Comparability notes

- The baseline server ran vLLM `0.28.1rc1.dev87`. The default image is the
  nearest published release, `v0.28.0`. `check` prints the version in use, and
  `run_metadata.json` records it. Report it with your results.
- Lowering `--max-model-len` or `--max-num-seqs` to fit a smaller GPU changes
  the serving profile. Update the profile JSON and `LLM_MAX_INPUT_TOKENS`
  together, and report the result separately from the baseline profile.
- GPU Service pods have a default active deadline of 5 days. Split a long
  campaign into task subsets that use the same `RUN_VERSION`. A dropped
  port-forward during a run is an infrastructure failure, and that run must
  be repeated.
