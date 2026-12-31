#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One command that reproduces a benchmark run and files it under `measured/`.

Steps, in order:

1. assert the working tree's `git rev-parse HEAD` matches `--expect-sha` (a
   prefix match; the measured revision is part of the file name), or print the
   actual SHA when no expectation is given;
2. run `cargo bench -p curobo-bench -- --test` with the pinned environment
   (`CUROBO_BENCH_BACKEND/MODE/SAMPLES/PORTABLE/HARDWARE_ID/REPORT`);
   exit code 2 is tolerated only when every non-pass gate is `Blocked` and no
   gate is `Fail` — a real failure is never forgiven;
3. wrap the report in the measured superset (`implementation`,
   `probe_repeat_policy`, `host_fingerprint`) and write it as
   `<impl>-<sha7>-<hw>-<backend>-<mode>.json` into `--out-dir`;
4. optionally merge a `probe_python.py` report's measurements into the same file;
5. print the workload table with `render_bench_table.py`.

No network, no secrets: host and hardware identity come only from environment
variables (`CUROBO_HOST_GPU`, `CUROBO_HOST_DRIVER`, `CUROBO_HOST_CPUS`,
`CUROBO_HOST_OS`, `CUROBO_BENCH_HARDWARE_ID`).

Usage:
    bench_reproduce.py --hw m1max --backend cpu --mode warm --samples 10 \
        --portable 0
    bench_reproduce.py --skip-run \
        --rust-report rust/target/curobo-bench/report-native_cpu-warm.json \
        --implementation rust --hw local --out-dir /tmp/measured

Exit codes: 0 reproduced and written; 1 SHA mismatch, missing report, schema
refusal, or a merge whose aggregate status cannot be recomputed; 2 the
benchmark failed (a `Fail` gate, or exit 2 with no `Blocked` gate to explain
it); 3 cargo could not run at all.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
RUST_ROOT = TOOLS_DIR.parent
REPO_ROOT = RUST_ROOT.parent
RENDER = TOOLS_DIR / "render_bench_table.py"
GATE_LINE = re.compile(r"^(?P<name>[a-z0-9_]+): (?P<status>Pass|Fail|Blocked) - (?P<reason>.*)$")
WGPU_BATCH_ADAPTER = "wgpu_self_collision_batch"

sys.path.insert(0, str(TOOLS_DIR))
import probe_python  # noqa: E402 - sibling tool, imported for the shared map

GATE_STATUSES = ("pass", "fail", "blocked")


def git_sha(repo_root: Path) -> str:
    """Current HEAD, or a clear error when git is unavailable."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"cannot run git: {error}") from error
    sha = result.stdout.strip()
    if result.returncode != 0 or not sha:
        raise SystemExit(f"git rev-parse HEAD failed: {result.stderr.strip()}")
    return sha


def pin_env(args: argparse.Namespace, report: Path) -> dict[str, str]:
    """Pinned benchmark environment; nothing is inherited implicitly."""
    env = dict(os.environ)
    env["CUROBO_BENCH_BACKEND"] = args.backend
    env["CUROBO_BENCH_MODE"] = args.mode
    env["CUROBO_BENCH_SAMPLES"] = str(args.samples)
    env["CUROBO_BENCH_PORTABLE"] = str(args.portable)
    env["CUROBO_BENCH_HARDWARE_ID"] = args.hardware_id or args.hw
    env["CUROBO_BENCH_REPORT"] = str(report)
    return env


def parse_gates(stdout: str) -> list[tuple[str, str, str]]:
    """(name, status, reason) for every gate line the bench printed."""
    gates = []
    for line in stdout.splitlines():
        match = GATE_LINE.match(line.strip())
        if match:
            gates.append((match["name"], match["status"], match["reason"]))
    return gates


def verify_gates(gates: list[tuple[str, str, str]]) -> list[str]:
    """Problems with a tolerated exit code 2 run; empty means acceptable."""
    if not gates:
        return ["bench exited 2 without printing any gate"]
    problems = []
    for name, status, _reason in gates:
        if status == "Fail":
            problems.append(f"gate `{name}` failed")
    return problems


def run_bench(args: argparse.Namespace, report: Path) -> tuple[Path | None, int]:
    """Run the Rust harness with pinned env; returns (report, exit code)."""
    report.unlink(missing_ok=True)
    command = ["cargo", "bench", "-p", "curobo-bench", "--", "--test"]
    print(f"run: {' '.join(command)}  (cwd {RUST_ROOT})")
    try:
        completed = subprocess.run(
            command,
            cwd=str(RUST_ROOT),
            env=pin_env(args, report),
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        print(f"cargo could not run: {error}", file=sys.stderr)
        return None, 3
    gates = parse_gates(completed.stdout + completed.stderr)
    for name, status, reason in gates:
        print(f"gate: {name}: {status} - {reason}")
    if completed.returncode == 0:
        if report.is_file():
            return report, 0
        print("bench exited 0 but wrote no report", file=sys.stderr)
        return None, 1
    if completed.returncode == 2:
        problems = verify_gates(gates)
        blocked = [gate for gate in gates if gate[1] == "Blocked"]
        if problems:
            for problem in problems:
                print(f"benchmark failed: {problem}", file=sys.stderr)
            return None, 2
        if not blocked:
            print("bench exited 2 with no Blocked gate to explain it", file=sys.stderr)
            return None, 2
        if not report.is_file():
            print("bench exited 2 but wrote no report", file=sys.stderr)
            return None, 2
        print("exit 2 accepted: every non-pass gate is Blocked, none is Fail")
        return report, 0
    print(f"cargo bench exited {completed.returncode}", file=sys.stderr)
    return None, 2


def host_fingerprint(args: argparse.Namespace) -> dict:
    """Host identity from the environment only; unknown stays unknown."""
    return {
        "gpu": os.environ.get("CUROBO_HOST_GPU", "unknown"),
        "driver": os.environ.get("CUROBO_HOST_DRIVER", "unknown"),
        "cpus": os.environ.get("CUROBO_HOST_CPUS", "unknown"),
        "os": os.environ.get("CUROBO_HOST_OS", "unknown"),
        "source": "environment only (CUROBO_HOST_GPU/DRIVER/CPUS/OS)",
        "hardware_id": args.hardware_id or args.hw,
    }


def workload_for(adapter: str) -> str:
    """Workload key for an adapter; unknown adapters keep their own name."""
    return probe_python.ADAPTER_WORKLOAD.get(adapter, adapter)


def repeat_policy(measurements: list[dict]) -> dict[str, int]:
    """Repetitions actually recorded per workload (`warm`, `fk`, `ik`, `plan`).

    The policy is keyed by workload, not by adapter: several adapters share one
    repeat budget, which is what the measured README and schema describe.
    """
    policy: dict[str, int] = {}
    for row in measurements:
        adapter = row.get("adapter", "")
        samples = int(row.get("samples", 0))
        if not adapter or samples <= 0:
            continue
        workload = workload_for(adapter)
        policy[workload] = max(policy.get(workload, 0), samples)
    return policy


def aggregate_status(document: dict) -> str | None:
    """Fail > Blocked > Pass over the report's gates, or None when undecidable."""
    gates = document.get("gates")
    if not isinstance(gates, list) or not gates:
        return None
    statuses: list[str] = []
    for gate in gates:
        if not isinstance(gate, dict):
            return None
        status = gate.get("status")
        if status not in GATE_STATUSES:
            return None
        statuses.append(status)
    if "fail" in statuses:
        return "fail"
    if "blocked" in statuses:
        return "blocked"
    return "pass"


def load_report(path: Path) -> dict:
    """Load a report JSON with a readable failure."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"cannot read report {path}: {error}") from error
    if report.get("schema_version") != 1:
        raise SystemExit(f"{path}: unexpected schema_version {report.get('schema_version')!r}")
    if not isinstance(report.get("measurements"), list):
        raise SystemExit(f"{path}: no measurements")
    return report


def merge_probe(document: dict, probe_path: Path) -> None:
    """Append the Python probe's measurements without dropping the Rust rows."""
    probe = load_report(probe_path)
    document["measurements"].extend(probe["measurements"])
    document["adapters"] = list(document.get("adapters") or [])
    for row in probe["measurements"]:
        adapter = row.get("adapter", "")
        if adapter and adapter != WGPU_BATCH_ADAPTER and adapter not in document["adapters"]:
            document["adapters"].append(adapter)
    policy = repeat_policy(document["measurements"])
    document["probe_repeat_policy"] = policy
    merged = document.setdefault("merged_sources", [])
    merged.append(str(probe_path))
    probe_failures = sum(int(row.get("failures", 0)) for row in probe["measurements"])
    document["gates"].append(
        {
            "name": "probe_failures_visible",
            "status": "pass" if probe_failures == 0 else "fail",
            "reason": f"merged probe reported {probe_failures} failed samples",
            "evidence": str(probe_path),
        }
    )
    # A merged Fail gate must never hide behind a Pass status: rerun the same
    # Fail > Blocked > Pass aggregate the report itself uses.
    status = aggregate_status(document)
    if status is None:
        raise ValueError(
            "cannot recompute the report status after merging: "
            "the gate list is empty, malformed, or carries an unknown status"
        )
    document["status"] = status


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="repository root")
    parser.add_argument("--expect-sha", default="", help="required HEAD prefix")
    parser.add_argument("--implementation", choices=("rust", "python"), default="rust")
    parser.add_argument("--hw", default="local", help="short host label for the file name")
    parser.add_argument("--hardware-id", default="", help="report hardware_id override")
    parser.add_argument("--backend", default="cpu", help="CUROBO_BENCH_BACKEND")
    parser.add_argument("--mode", default="warm", help="CUROBO_BENCH_MODE")
    parser.add_argument("--samples", type=int, default=10, help="CUROBO_BENCH_SAMPLES")
    parser.add_argument("--portable", type=int, choices=(0, 1), default=0, help="wgpu route")
    parser.add_argument(
        "--skip-run", action="store_true", help="use an existing --rust-report"
    )
    parser.add_argument("--rust-report", type=Path, help="existing report to file")
    parser.add_argument("--probe-report", type=Path, help="probe_python.py output to merge")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "rust/fixtures/bench/measured",
        help="destination directory for the measured file",
    )
    parser.add_argument("--no-table", action="store_true", help="skip the workload table")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    sha = git_sha(args.repo_root)
    sha7 = sha[:7]
    if args.expect_sha:
        if not sha.startswith(args.expect_sha):
            print(
                f"tree mismatch: HEAD is {sha}, expected {args.expect_sha}",
                file=sys.stderr,
            )
            return 1
        print(f"sha: {sha} (matches expected {args.expect_sha})")
    else:
        print(f"sha: {sha}")

    report = args.rust_report or (
        args.repo_root / "rust/target/curobo-bench" / f"report-{args.backend}-{args.mode}.json"
    )
    if args.skip_run:
        if not report.is_file():
            print(f"--skip-run needs an existing report, missing {report}", file=sys.stderr)
            return 1
        print(f"skip-run: using {report}")
    else:
        report, code = run_bench(args, report)
        if report is None:
            return code

    document = load_report(report)
    document["implementation"] = args.implementation
    document["host_fingerprint"] = host_fingerprint(args)
    document["probe_repeat_policy"] = repeat_policy(document["measurements"])
    document.setdefault("measured_revision", sha)
    if args.probe_report:
        if not args.probe_report.is_file():
            print(f"--probe-report missing: {args.probe_report}", file=sys.stderr)
            return 1
        try:
            merge_probe(document, args.probe_report)
        except ValueError as error:
            print(f"refusing to merge: {error}", file=sys.stderr)
            return 1

    problems = probe_python.validate_document(document)
    if problems:
        print("refusing to write a malformed measured file:", file=sys.stderr)
        for problem in problems:
            print(f"- {problem}", file=sys.stderr)
        return 1

    backend = document.get("backend", args.backend)
    mode = document.get("mode", args.mode)
    destination = args.out_dir / f"{args.implementation}-{sha7}-{args.hw}-{backend}-{mode}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"measured: {destination}")

    if not args.no_table:
        sys.stdout.flush()
        try:
            subprocess.run(
                [sys.executable, str(RENDER), str(destination)],
                check=True,
                timeout=120,
            )
        except (OSError, subprocess.SubprocessError) as error:
            print(f"cannot render the table: {error}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
