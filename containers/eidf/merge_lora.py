#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into a copy of its base checkpoint.

The output keeps every file and the shard layout of the base checkpoint
(config, tokenizer, chat template, generation config), so vLLM serves it with
the same flags as the base model. Only the targeted weights change, to
W + scale * (B @ A) with scale = lora_alpha / r (lora_alpha / sqrt(r) with
rsLoRA), computed in float32 and stored in the base dtype.

Needs torch and safetensors, as in the vLLM image:

    python3 merge_lora.py --base <base snapshot dir> --adapter <adapter dir> --out <dir>

Every adapter tensor must map to exactly one base weight of a matching shape,
or nothing is written. DoRA, LoRA biases, and embedding LoRA are refused.
"""

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ADAPTER_PREFIX = "base_model.model."
# PEFT saves lora_A/lora_B without the adapter name; older versions kept it.
LORA_KEY = re.compile(r"^(?P<module>.+)\.(?P<part>lora_A|lora_B)(?:\.[^.]+)?\.weight$")
# Qwen3.5 checkpoints nest the text model under model.language_model; an
# adapter trained on the text-only class uses model.layers.
PREFIX_ALIASES = [("model.language_model.", "model."), ("model.", "model.language_model.")]


def fail(message):
    sys.exit(f"[merge] FAILED: {message}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def base_shards(base):
    index = base / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    elif (base / "model.safetensors").is_file():
        names = ["model.safetensors"]
    else:
        fail(f"no safetensors weights in {base}")
    shapes, owner, metadata = {}, {}, {}
    for name in names:
        with safe_open(base / name, framework="pt") as handle:
            metadata[name] = handle.metadata()
            for key in handle.keys():
                shapes[key] = tuple(handle.get_slice(key).get_shape())
                owner[key] = name
    return names, shapes, owner, metadata


def resolve(name, shapes):
    """Map an adapter module or weight name to the one base weight it targets."""
    candidates = [name]
    for old, new in PREFIX_ALIASES:
        if name.startswith(old) and not name.startswith(new):
            candidates.append(new + name[len(old):])
    hits = sorted({key for key in candidates if key in shapes})
    if len(hits) != 1:
        example = next(iter(sorted(shapes)), "")
        fail(f"{name} matches {hits or 'no'} base weights (base keys look like {example})")
    return hits[0]


def pattern_value(patterns, module, default):
    for pattern, value in patterns.items():
        if pattern == module or re.fullmatch(rf"(.*\.)?({pattern})", module):
            return value
    return default


def plan_merge(config, adapter, shapes):
    loras, replacements = {}, {}
    for key in adapter:
        if not key.startswith(ADAPTER_PREFIX):
            fail(f"unexpected adapter key {key}")
        name = key[len(ADAPTER_PREFIX):]
        match = LORA_KEY.match(name)
        if match:
            loras.setdefault(match["module"], {})[match["part"]] = key
        elif "lora_" in name:
            fail(f"unsupported adapter tensor {key} (only lora_A/lora_B on linear layers)")
        else:
            # modules_to_save: a full replacement of a base weight.
            replacements[resolve(name, shapes)] = key

    deltas = {}
    for module, parts in sorted(loras.items()):
        if set(parts) != {"lora_A", "lora_B"}:
            fail(f"{module} has {sorted(parts)} but needs lora_A and lora_B")
        target = resolve(module + ".weight", shapes)
        if target in deltas or target in replacements:
            fail(f"{target} is targeted twice")
        a, b = adapter[parts["lora_A"]], adapter[parts["lora_B"]]
        rank = a.shape[0]
        if a.dim() != 2 or b.dim() != 2 or b.shape[1] != rank:
            fail(f"{module}: lora_A {tuple(a.shape)} and lora_B {tuple(b.shape)} do not compose")
        delta_shape = (b.shape[0], a.shape[1])
        if config.get("fan_in_fan_out"):
            delta_shape = delta_shape[::-1]
        if delta_shape != shapes[target]:
            fail(f"{module}: update {delta_shape} does not fit {target} {shapes[target]}")
        alpha = pattern_value(config.get("alpha_pattern") or {}, module, config["lora_alpha"])
        scale = alpha / math.sqrt(rank) if config.get("use_rslora") else alpha / rank
        deltas[target] = (parts["lora_A"], parts["lora_B"], scale)
    for target, key in replacements.items():
        if tuple(adapter[key].shape) != shapes[target]:
            fail(f"{key} {tuple(adapter[key].shape)} does not fit {target} {shapes[target]}")
    if not deltas:
        fail("the adapter contains no LoRA weights")
    return deltas, replacements


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, type=Path, help="base checkpoint directory")
    parser.add_argument("--adapter", required=True, type=Path, help="directory with adapter_config.json")
    parser.add_argument("--out", required=True, type=Path, help="new directory for the merged checkpoint")
    args = parser.parse_args()
    base, out = args.base.resolve(), args.out.resolve()
    partial = out.with_name(out.name + ".partial")
    if out.exists():
        fail(f"{out} already exists")

    config = json.loads((args.adapter / "adapter_config.json").read_text())
    if str(config.get("peft_type", "")).upper() != "LORA":
        fail(f"peft_type is {config.get('peft_type')}, not LORA")
    for flag in ("use_dora", "lora_bias"):
        if config.get(flag):
            fail(f"{flag} adapters are not supported")
    adapter_file = args.adapter / "adapter_model.safetensors"
    adapter = load_file(adapter_file)
    print(f"[merge] adapter base_model_name_or_path={config.get('base_model_name_or_path')}")
    print(f"[merge] r={config.get('r')} lora_alpha={config.get('lora_alpha')} "
          f"use_rslora={bool(config.get('use_rslora'))} target_modules={config.get('target_modules')}")

    names, shapes, owner, metadata = base_shards(base)
    deltas, replacements = plan_merge(config, adapter, shapes)
    print(f"[merge] {len(deltas)} LoRA updates and {len(replacements)} replaced weights "
          f"across {len(names)} shards")

    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    for path in sorted(base.iterdir()):
        if path.name.endswith(".safetensors"):
            continue
        if path.is_dir():
            shutil.copytree(path, partial / path.name)
        else:
            shutil.copyfile(path, partial / path.name)
    for name in names:
        tensors = load_file(base / name)
        for target in [key for key in deltas if owner[key] == name]:
            a_key, b_key, scale = deltas[target]
            delta = adapter[b_key].float() @ adapter[a_key].float()
            if config.get("fan_in_fan_out"):
                delta = delta.T
            weight = tensors[target]
            tensors[target] = (weight.float() + scale * delta).to(weight.dtype).contiguous()
        for target in [key for key in replacements if owner[key] == name]:
            tensors[target] = adapter[replacements[target]].to(tensors[target].dtype).contiguous()
        save_file(tensors, partial / name, metadata=metadata[name])
        print(f"[merge] wrote {name}")
        del tensors

    info = {
        "base": str(base),
        "adapter": str(args.adapter.resolve()),
        "adapter_config": config,
        "adapter_model_sha256": sha256(adapter_file),
        "adapter_config_sha256": sha256(args.adapter / "adapter_config.json"),
        "lora_updates": len(deltas),
        "replaced_weights": len(replacements),
    }
    (partial / "merge_info.json").write_text(json.dumps(info, indent=2) + "\n")
    partial.rename(out)
    print(f"[merge] adapter_model_sha256={info['adapter_model_sha256']}")
    print(f"[merge] done: {out}")


if __name__ == "__main__":
    main()
