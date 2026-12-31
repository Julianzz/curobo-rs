#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare two ``cargo bench -p curobo-bench`` reports and flag regressions.

The comparison is per adapter, using the median of the per-problem medians so
one noisy problem cannot dominate a workload.  It never invents a number: a
workload missing from either report is reported as incomparable, and a blocked
gate in the new report is repeated as blocked rather than counted as a pass.

Usage:
    compare_bench_reports.py OLD.json NEW.json [--threshold 2.0]
        [--summary $GITHUB_STEP_SUMMARY]

Exit codes: 0 no regression, 1 regression, 2 usage or schema failure.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path


def load_report(path: Path) -> dict:
    """Load and sanity-check one report."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"cannot read {path}: {error}") from error
    if report.get("schema_version") != 1:
        raise SystemExit(f"{path}: unexpected schema_version {report.get('schema_version')!r}")
    if not isinstance(report.get("measurements"), list):
        raise SystemExit(f"{path}: missing measurements")
    return report


def per_workload(report: dict) -> tuple[dict[str, float], dict[str, int]]:
    """Median of per-problem medians and total failures per adapter."""
    medians: dict[str, list[float]] = {}
    failures: dict[str, int] = {}
    for row in report["measurements"]:
        adapter = row["adapter"]
        medians.setdefault(adapter, []).append(float(row["median_ns"]))
        failures[adapter] = failures.get(adapter, 0) + int(row.get("failures", 0))
    return ({key: statistics.median(values) for key, values in medians.items()}, failures)


def blocked_gates(report: dict) -> list[tuple[str, str]]:
    """Gate name and reason for every non-pass gate in the report."""
    blocked = []
    gates = report.get("gates")
    if isinstance(gates, dict):
        pairs = [(name, gate) for name, gate in gates.items()]
    elif isinstance(gates, list):
        pairs = [(gate.get("name", "?"), gate) for gate in gates if isinstance(gate, dict)]
    else:
        pairs = []
    for name, gate in pairs:
        if not isinstance(gate, dict):
            continue
        status = gate.get("status")
        if status != "pass":
            blocked.append((name, f"{status}: {gate.get('reason', '')}".strip()))
    return blocked


def format_ms(value: float) -> str:
    """Nanoseconds as a millisecond figure with stable precision."""
    return f"{value / 1e6:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path, help="baseline report")
    parser.add_argument("new", type=Path, help="candidate report")
    parser.add_argument(
        "--threshold",
        type=float,
        default=2.0,
        help="fail when a workload median exceeds baseline × this ratio",
    )
    parser.add_argument("--summary", type=Path, help="append a markdown table here")
    args = parser.parse_args()
    if args.threshold <= 1.0:
        print("--threshold must be greater than 1.0", file=sys.stderr)
        return 2

    old = load_report(args.old)
    new = load_report(args.new)
    old_medians, old_failures = per_workload(old)
    new_medians, new_failures = per_workload(new)

    lines = [
        f"baseline: `{args.old}` (hardware `{old.get('hardware_id')}`)",
        f"candidate: `{args.new}` (hardware `{new.get('hardware_id')}`)",
        "",
        "| workload | baseline ms | candidate ms | ratio | failures | verdict |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    regressions: list[str] = []
    incomparable: list[str] = []
    shared = sorted(set(old_medians) & set(new_medians))
    for adapter in shared:
        ratio = new_medians[adapter] / old_medians[adapter] if old_medians[adapter] else 0.0
        failure_delta = new_failures[adapter] - old_failures.get(adapter, 0)
        if failure_delta > 0:
            verdict = "REGRESSION: new failures"
            regressions.append(f"{adapter}: {failure_delta} new failing sample(s)")
        elif ratio > args.threshold:
            verdict = f"REGRESSION: ratio > {args.threshold:.2f}"
            regressions.append(f"{adapter}: {ratio:.2f}x baseline")
        else:
            verdict = "ok"
        lines.append(
            f"| {adapter} | {format_ms(old_medians[adapter])} | "
            f"{format_ms(new_medians[adapter])} | {ratio:.2f} | {failure_delta:+d} | {verdict} |"
        )
    for adapter in sorted(set(old_medians) - set(new_medians)):
        incomparable.append(f"{adapter}: missing from candidate")
    for adapter in sorted(set(new_medians) - set(old_medians)):
        incomparable.append(f"{adapter}: missing from baseline")

    blocked = blocked_gates(new)
    if blocked:
        lines += ["", "Blocked gates in the candidate report (not counted as pass):"]
        lines += [f"- `{name}` {reason}" for name, reason in blocked]
    if incomparable:
        lines += ["", "Incomparable workloads:"]
        lines += [f"- {entry}" for entry in incomparable]
    lines += [
        "",
        "Gate evidence is in the report JSON; a blocked hardware gate stays blocked.",
    ]

    text = "\n".join(lines)
    print(text)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")

    if regressions:
        print("\nregressions:", file=sys.stderr)
        for entry in regressions:
            print(f"- {entry}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
