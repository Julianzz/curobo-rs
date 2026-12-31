#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render the markdown workload table from one or more `curobo-bench` reports.

Every workload figure is the median of that adapter's per-problem medians, in
milliseconds with four decimals, so one noisy problem cannot move the row. The
report JSON is the authority: this script prints what the file recorded, plus
the hardware id and the gate statuses it carries. It never fills in a missing
workload and never turns a blocked gate into a pass.

The ``measured/`` convention keeps one report JSON per host (for example
``measured/report-native_cpu-warm-x86.json``); pass a directory and every
``*.json`` inside it is read, which is what the README comparison table is
regenerated from.

Usage:
    render_bench_table.py REPORT.json [MORE.json | measured/ ...]

Exit codes: 0 rendered, 2 usage or schema failure.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import NoReturn


def die(message: str) -> NoReturn:
    """Usage or schema failure: exit 2, never 1."""
    print(message, file=sys.stderr)
    raise SystemExit(2)


def expand(paths: list[Path]) -> list[Path]:
    """Expand directories into their report JSONs, in name order."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(entry for entry in path.glob("*.json") if entry.is_file()))
        else:
            files.append(path)
    if not files:
        die("no report JSONs given")
    return files


def load_report(path: Path) -> dict:
    """Load and sanity-check one report."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        die(f"cannot read {path}: {error}")
    if report.get("schema_version") != 1:
        die(f"{path}: unexpected schema_version {report.get('schema_version')!r}")
    if not isinstance(report.get("measurements"), list):
        die(f"{path}: missing measurements")
    return report


def per_workload(report: dict) -> tuple[dict[str, float], dict[str, int], dict[str, int]]:
    """Median of per-problem medians, total failures, and problem count per adapter."""
    medians: dict[str, list[float]] = {}
    failures: dict[str, int] = {}
    problems: dict[str, int] = {}
    for row in report["measurements"]:
        adapter = row["adapter"]
        medians.setdefault(adapter, []).append(float(row["median_ns"]))
        failures[adapter] = failures.get(adapter, 0) + int(row.get("failures", 0))
        problems[adapter] = problems.get(adapter, 0) + 1
    return (
        {key: statistics.median(values) for key, values in medians.items()},
        failures,
        problems,
    )


def format_ms(value: float) -> str:
    """Nanoseconds as a millisecond figure with four decimals."""
    return f"{value / 1e6:.4f}"


def gate_line(report: dict) -> str:
    """One compact line of gate statuses, with reasons for anything not passed."""
    entries = []
    for gate in report.get("gates") or []:
        if not isinstance(gate, dict):
            continue
        status = gate.get("status", "?")
        reason = gate.get("reason", "")
        if status == "pass":
            entries.append(f"`{gate.get('name', '?')}` pass")
        else:
            entries.append(f"`{gate.get('name', '?')}` {status}: {reason}".rstrip(": "))
    return "; ".join(entries) if entries else "(no gates recorded)"


def render(path: Path, report: dict) -> list[str]:
    """Header plus the workload table for one report."""
    medians, failures, problems = per_workload(report)
    lines = [
        f"report: `{path}`",
        f"hardware_id: `{report.get('hardware_id')}`  "
        f"backend: `{report.get('backend')}`  mode: `{report.get('mode')}`  "
        f"cold: {report.get('cold')}",
        f"gates: {gate_line(report)}",
        "",
        "| workload | problems | median ms | failures |",
        "| --- | --- | --- | --- |",
    ]
    for adapter, median in medians.items():
        lines.append(
            f"| `{adapter}` | {problems[adapter]} | {format_ms(median)} | {failures[adapter]} |"
        )
    return lines


def render_merged(loaded: list[tuple[Path, dict]]) -> list[str]:
    """One column per report, for the hand-written cross-host comparison table."""
    columns = [(path.stem, per_workload(report)[0]) for path, report in loaded]
    adapters = list(columns[0][1])
    for _, medians in columns[1:]:
        adapters.extend(adapter for adapter in medians if adapter not in adapters)
    header = "| workload | " + " | ".join(name for name, _ in columns) + " |"
    lines = [header, "| --- |" + " --- |" * len(columns)]
    for adapter in adapters:
        cells = [
            format_ms(medians[adapter]) if adapter in medians else "not measured"
            for _, medians in columns
        ]
        lines.append(f"| `{adapter}` | " + " | ".join(cells) + " |")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reports",
        nargs="+",
        type=Path,
        help="report JSON files, or directories holding them (the measured/ convention)",
    )
    args = parser.parse_args()

    loaded = [(path, load_report(path)) for path in expand(args.reports)]
    sections: list[list[str]] = []
    for path, report in loaded:
        sections.append(render(path, report))
    text = "\n\n".join("\n".join(section) for section in sections)
    if len(loaded) > 1:
        text += "\n\n" + "\n".join(render_merged(loaded))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
