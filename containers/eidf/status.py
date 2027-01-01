#!/usr/bin/env python3
"""Campaign progress on the VM: one row per core task and protocol.

Runs with the system python3 and only reads run directories, so it is safe
while a campaign is running. List rerun versions after the original; for each
task and protocol the last version that exists is shown, as in `report`.

    python3 containers/eidf/status.py base-v01 base-v01-r2
    python3 containers/eidf/status.py --protocols "single serial_specialists async_private" base-v01

States come from the run bundle that the harness writes when a run ends.
`run_eval.sh validate <run-version>` remains the authoritative check.
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

CORE_TASKS = [
    "cachetools", "deprecated", "portalocker", "tinydb", "wcwidth", "requests",
    "simpy", "parsel", "filesystem_spec", "marshmallow", "imapclient", "pexpect",
    "flask", "python-rsa", "cookiecutter",
]
PROTOCOLS = ["single", "serial_specialists", "async_private", "caid_manager", "async_manager"]
STATES = ["valid", "review_required", "invalid", "running", "stalled", "no_bundle", "not_started"]
# A run directory without a bundle counts as running while it is still being written.
RUNNING_WINDOW_SECONDS = 15 * 60


def runner_active():
    """True or False when Docker can tell whether a runner container is up, else None."""
    try:
        result = subprocess.run(
            ["docker", "ps", "--filter", "name=asyncodebench-runner-", "--format", "{{.Names}}"],
            capture_output=True, text=True, timeout=20, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(result.stdout.strip())


def last_write(run_dir):
    paths = [run_dir, *run_dir.iterdir()]
    events = run_dir / "agent_events"
    if events.is_dir():
        paths.extend(events.iterdir())
    return max(path.stat().st_mtime for path in paths)


def termination_reasons(run_dir):
    reasons = set()
    path = run_dir / "outputs.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                reason = json.loads(line).get("content", {}).get("termination_reason")
            except (ValueError, AttributeError):
                continue
            if reason:
                reasons.add(reason)
    return sorted(reasons)


def inspect(run_dir):
    """Return (state, passed, collected, solved, note) for one run directory."""
    bundle_path = run_dir / "run_bundle.json"
    if not bundle_path.is_file():
        idle = time.time() - last_write(run_dir)
        if idle < RUNNING_WINDOW_SECONDS:
            return "running", None, None, False, f"last write {idle / 60:.0f} min ago"
        if runner_active():
            return ("stalled", None, None, False,
                    f"no writes for {idle / 60:.0f} min while a runner is up; check vLLM")
        return "no_bundle", None, None, False, f"crashed or stopped; last write {idle / 3600:.1f} h ago"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    final = bundle.get("final_test") or {}
    instrumentation = bundle.get("instrumentation") or {}
    problems = instrumentation.get("hard_failures", []) + instrumentation.get("review_flags", [])
    note = ", ".join(problems) if problems else ", ".join(termination_reasons(run_dir))
    return (
        bundle.get("status", "unknown"),
        final.get("passed"),
        final.get("collected"),
        bool(final.get("success")),
        note,
    )


def print_table(header, rows):
    widths = [max(len(str(row[i])) for row in [header, *rows]) for i in range(len(header) - 1)]
    for row in [header, *rows]:
        cells = [str(cell).ljust(width) for cell, width in zip(row, widths)]
        print("  ".join(cells + [str(row[-1])]).rstrip())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("versions", nargs="+", help="RUN_VERSIONs, reruns last")
    parser.add_argument(
        "--protocols",
        default=os.environ.get("REPORT_PROTOCOLS") or " ".join(PROTOCOLS),
        help="space-separated protocols (default: $REPORT_PROTOCOLS or all five)",
    )
    parser.add_argument("--model-tag", default=os.environ.get("MODEL_TAG") or "qwen35-9b")
    parser.add_argument("--data-root", default=os.environ.get("DATA_ROOT") or "~/asyncodebench-data")
    args = parser.parse_args()
    protocols = args.protocols.split()
    unknown = sorted(set(protocols) - set(PROTOCOLS))
    if unknown:
        parser.error(f"unknown protocols: {' '.join(unknown)}")
    root = Path(args.data_root).expanduser() / "outputs" / "asyncodebench" / "v0.3" / args.model_tag

    runs = []
    for task in CORE_TASKS:
        for protocol in protocols:
            found = [v for v in args.versions if (root / task / protocol / v).is_dir()]
            if not found:
                runs.append((task, protocol, "-", "not_started", None, None, False, ""))
            else:
                runs.append((task, protocol, found[-1], *inspect(root / task / protocol / found[-1])))

    print_table(
        ("task", "protocol", "version", "state", "tests", "solved", "note"),
        [
            (task, protocol, version, state,
             "-" if collected is None else f"{passed}/{collected}",
             "yes" if solved else "", note)
            for task, protocol, version, state, passed, collected, solved, note in runs
        ],
    )

    print()
    summary = []
    for protocol in protocols:
        group = [run for run in runs if run[1] == protocol]
        valid = [run for run in group if run[3] == "valid"]
        rates = [run[4] / run[5] for run in valid if run[4] is not None and run[5]]
        summary.append((
            protocol,
            *(sum(run[3] == state for run in group) for state in STATES),
            sum(run[6] for run in valid),
            f"{sum(rates) / len(rates):.3f}" if rates else "-",
        ))
    print_table(("protocol", *STATES, "solved", "mean_pass_rate"), summary)
    finished = sum(run[3] in ("valid", "review_required", "invalid") for run in runs)
    print(f"\n{finished}/{len(runs)} runs finished under {root}")


if __name__ == "__main__":
    main()
