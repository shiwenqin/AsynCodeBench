#!/usr/bin/env python3
"""Compare model versions on the core tasks, paired by task and protocol.

Runs with the system python3 and only reads run bundles, like status.py. Give
each model as LABEL=MODEL_TAG:VERSION[,VERSION...] with the reference model
first; list rerun versions after the original, as for `report`.

    python3 containers/eidf/compare.py --protocols "single serial_specialists async_private" \\
        base=qwen35-9b:base-v01,base-v01-r2 \\
        all_games=qwen35-9b-all_games:all_games-v01 \\
        mixed=qwen35-9b-all_games_mixed:all_games_mixed-v01,all_games_mixed-v01-r1

Only valid bundles count. Summaries use the tasks for which every model has a
valid run, so all models are scored on the same tasks. Differences are paired
against the reference model, with a 95% bootstrap interval over tasks.
"""

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

from status import CORE_TASKS, PROTOCOLS, print_table

# Evaluations that stopped before running the whole suite (see harness health.py).
INCOMPLETE_EVALUATIONS = {"collection_failed", "timeout"}
RESAMPLES = 10000
CELL_STATES = {"review_required": "review", "pending": "pending", "invalid": "invalid"}


def parse_model(spec):
    label, sep, rest = spec.partition("=")
    if not sep:
        label, rest = "", spec
    tag, _, versions = rest.partition(":")
    versions = [version for version in versions.split(",") if version]
    if not tag or not versions:
        raise argparse.ArgumentTypeError(
            f"expected LABEL=MODEL_TAG:VERSION[,VERSION...], got {spec!r}")
    return label or tag, tag, versions


def read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def runtime_seconds(run_dir):
    total = read_json(run_dir / "cost.json").get("total") or {}
    seconds = total.get("wall_clock_duration") or total.get("duration")
    if seconds is None:
        try:
            seconds = float((run_dir / "runtime.txt").read_text().strip())
        except (OSError, ValueError):
            return None
    return seconds


def final_adpr(run_dir):
    adpr = read_json(run_dir / "strict_dependency_metrics.json").get("final_integrated_ADPR") or {}
    value = adpr.get("value")
    return value if isinstance(value, (int, float)) else None


def load_run(run_dir):
    """Metrics of one run directory; only `state` is meaningful unless it is valid."""
    bundle_path = run_dir / "run_bundle.json"
    if not bundle_path.is_file():
        return {"state": "pending"}
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    final = bundle.get("final_test") or {}
    execution = (bundle.get("instrumentation") or {}).get("model_execution") or {}
    return {
        "state": bundle.get("status", "unknown"),
        "served_model": (bundle.get("provenance") or {}).get("model"),
        "passed": final.get("passed") or 0,
        "collected": final.get("collected") or 0,
        "incomplete": bool(final.get("timed_out"))
        or final.get("evaluation_failure_kind") in INCOMPLETE_EVALUATIONS,
        "solved": bool(final.get("success")),
        "tokens": execution.get("total_tokens"),
        "calls": execution.get("model_calls"),
        "runtime": runtime_seconds(run_dir),
        "adpr": final_adpr(run_dir),
    }


def suite_sizes(runs):
    """Per task, the test count of complete evaluations across all models and protocols."""
    counts = {}
    for (_, task, _), run in runs.items():
        if run["state"] == "valid" and not run["incomplete"] and run["collected"] > 0:
            counts.setdefault(task, Counter())[run["collected"]] += 1
    sizes = {}
    for task, counter in counts.items():
        if len(counter) > 1:
            print(f"warning: {task} runs collected different test counts {dict(counter)}; "
                  "using the most common", file=sys.stderr)
        sizes[task] = counter.most_common(1)[0][0]
    return sizes


def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def fmt(value, spec=".3f", signed=False):
    if value is None:
        return "-"
    return format(value, ("+" if signed else "") + spec)


def bootstrap_interval(clusters):
    """95% percentile interval of the mean difference, resampling tasks with replacement."""
    if len(clusters) < 2:
        return None
    rng = random.Random(0)
    means = []
    for _ in range(RESAMPLES):
        pooled = [d for cluster in rng.choices(clusters, k=len(clusters)) for d in cluster]
        means.append(sum(pooled) / len(pooled))
    means.sort()
    return means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", type=parse_model,
                        help="LABEL=MODEL_TAG:VERSION[,VERSION...], reference model first")
    parser.add_argument(
        "--protocols",
        default=os.environ.get("REPORT_PROTOCOLS") or " ".join(PROTOCOLS),
        help="space-separated protocols (default: $REPORT_PROTOCOLS or all five)",
    )
    parser.add_argument("--data-root", default=os.environ.get("DATA_ROOT") or "~/asyncodebench-data")
    parser.add_argument("--csv", type=Path, help="also write one row per model, task and protocol")
    args = parser.parse_args()
    protocols = args.protocols.split()
    unknown = sorted(set(protocols) - set(PROTOCOLS))
    if unknown:
        parser.error(f"unknown protocols: {' '.join(unknown)}")
    labels = [label for label, _, _ in args.models]
    if len(args.models) < 2 or len(set(labels)) != len(labels):
        parser.error("give at least two models with distinct labels")
    reference, others = labels[0], labels[1:]
    root = Path(args.data_root).expanduser() / "outputs" / "asyncodebench" / "v0.3"

    runs = {}
    for label, tag, versions in args.models:
        for task in CORE_TASKS:
            for protocol in protocols:
                parent = root / tag / task / protocol
                found = [version for version in versions if (parent / version).is_dir()]
                if found:
                    runs[(label, task, protocol)] = {"version": found[-1], **load_run(parent / found[-1])}
    sizes = suite_sizes(runs)
    for (_, task, _), run in runs.items():
        if run["state"] == "valid":
            total = run["collected"]
            if run["incomplete"] and sizes.get(task, 0) > total:
                total = sizes[task]
            run["total"] = total
            run["rate"] = run["passed"] / total if total else 0.0

    shown = []
    for protocol in protocols:
        missing = [label for label in labels
                   if not any((label, task, protocol) in runs for task in CORE_TASKS)]
        if missing:
            print(f"not compared: {protocol} (no runs for {', '.join(missing)})")
        else:
            shown.append(protocol)
    if not shown:
        sys.exit(f"no protocol has runs for every model under {root}")
    common = {
        protocol: [task for task in CORE_TASKS
                   if all(runs.get((label, task, protocol), {}).get("state") == "valid"
                          for label in labels)]
        for protocol in shown
    }

    print()
    model_rows = []
    for label, tag, versions in args.models:
        own = [run for (run_label, _, protocol), run in runs.items()
               if run_label == label and protocol in shown]
        served = sorted({run["served_model"] for run in own if run.get("served_model")})
        model_rows.append((label, tag, ",".join(versions),
                           f"{sum(run['state'] == 'valid' for run in own)}/{len(CORE_TASKS) * len(shown)}",
                           ", ".join(served) or "-"))
    print_table(("model", "model_tag", "versions", "valid", "served_model"), model_rows)

    print()
    task_rows = []
    for protocol in shown:
        for task in CORE_TASKS:
            cells = []
            for label in labels:
                run = runs.get((label, task, protocol))
                if run is None:
                    cells.append("-")
                elif run["state"] == "valid":
                    cells.append(fmt(run["rate"]))
                else:
                    cells.append(CELL_STATES.get(run["state"], run["state"]))
            ref_run = runs.get((reference, task, protocol), {})
            for label in others:
                run = runs.get((label, task, protocol), {})
                paired = ref_run.get("state") == run.get("state") == "valid"
                cells.append(fmt(run["rate"] - ref_run["rate"], signed=True) if paired else "")
            task_rows.append((task, protocol, *cells))
    print_table(("task", "protocol", *labels, *[f"{label}-{reference}" for label in others]),
                task_rows)

    groups = [(protocol, [(task, protocol) for task in common[protocol]]) for protocol in shown]
    if len(shown) > 1:
        groups.append(("all", [pair for _, pairs in groups for pair in pairs]))

    print()
    summary_rows = []
    for name, pairs in groups:
        for label in labels:
            group = [runs[(label, task, protocol)] for task, protocol in pairs]
            runtimes = [run["runtime"] for run in group if run["runtime"] is not None]
            summary_rows.append((
                name, len(pairs), label,
                sum(run["solved"] for run in group),
                fmt(mean(run["rate"] for run in group)),
                fmt(mean(run["adpr"] for run in group)),
                fmt(mean(run["tokens"] / 1e6 if run["tokens"] is not None else None for run in group), ".2f"),
                fmt(mean(run["calls"] for run in group), ".0f"),
                f"{sum(runtimes) / 3600:.1f}" if runtimes else "-",
            ))
    print_table(("protocol", "runs", "model", "solved", "pass_rate", "ADPR", "tokens_M",
                 "calls", "runtime_h"), summary_rows)

    print()
    delta_rows = []
    for label in others:
        for name, pairs in groups:
            by_task = {}
            adpr_deltas = []
            for task, protocol in pairs:
                run, ref_run = runs[(label, task, protocol)], runs[(reference, task, protocol)]
                by_task.setdefault(task, []).append(run["rate"] - ref_run["rate"])
                if run["adpr"] is not None and ref_run["adpr"] is not None:
                    adpr_deltas.append(run["adpr"] - ref_run["adpr"])
            deltas = [d for cluster in by_task.values() for d in cluster]
            interval = bootstrap_interval(list(by_task.values()))
            solved = sum(runs[(label, *pair)]["solved"] - runs[(reference, *pair)]["solved"]
                         for pair in pairs)
            delta_rows.append((
                f"{label} vs {reference}", name, len(pairs),
                fmt(mean(deltas), signed=True),
                f"[{interval[0]:+.3f}, {interval[1]:+.3f}]" if interval else "-",
                f"{sum(d > 1e-9 for d in deltas)}/{sum(abs(d) <= 1e-9 for d in deltas)}"
                f"/{sum(d < -1e-9 for d in deltas)}",
                f"{solved:+d}",
                fmt(mean(adpr_deltas), signed=True),
            ))
    print_table(("comparison", "protocol", "pairs", "d_pass_rate", "95% CI", "better/same/worse",
                 "d_solved", "d_ADPR"), delta_rows)

    excluded = [f"{protocol}: {', '.join(task for task in CORE_TASKS if task not in common[protocol])}"
                for protocol in shown if len(common[protocol]) < len(CORE_TASKS)]
    if excluded:
        print("\nleft out of the summaries (not valid for every model): " + "; ".join(excluded))

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["model", "model_tag", "version", "task", "protocol", "state",
                             "in_summary", "passed", "tests_total", "pass_rate", "solved",
                             "final_integrated_ADPR", "total_tokens", "model_calls", "runtime_seconds"])
            for label, tag, _ in args.models:
                for protocol in shown:
                    for task in CORE_TASKS:
                        run = runs.get((label, task, protocol), {"state": "not_started"})
                        valid = run["state"] == "valid"
                        writer.writerow([
                            label, tag, run.get("version", ""), task, protocol, run["state"],
                            task in common[protocol],
                            *([run["passed"], run["total"], f"{run['rate']:.4f}", run["solved"],
                               run["adpr"], run["tokens"], run["calls"], run["runtime"]]
                              if valid else [""] * 8),
                        ])
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
