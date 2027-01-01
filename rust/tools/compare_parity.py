#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the Rust and Python parity dumps for the same problem corpus.

This is a *behavioural* parity check, not a bitwise one: the two
implementations use different optimizers, so joint-space solutions may differ
on a redundant arm. What must agree is the observable outcome — FK, IK/plan
success, and the endpoint residual to the requested tool pose.

Usage:
    compare_parity.py RUST.json PYTHON.json [--summary PATH]

Exit codes: 0 within tolerance, 1 outside tolerance, 2 usage/schema failure.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

# Tolerances are explicit so a reader can judge them, and deliberately loose
# enough for two different optimizers on the same model (see the module doc).
FK_POS_TOL = 1e-3  # metres
FK_QUAT_TOL = 1e-3  # quaternion component
IK_POS_TOL = 5e-3  # metres, endpoint residual to the requested pose
IK_ROT_TOL = 5e-2  # radians
PLAN_POS_TOL = 5e-2  # metres
PLAN_ROT_TOL = 1e-1  # radians
TRAJ_POS_TOL = 1e-1  # metres
TRAJ_ROT_TOL = 2e-1  # radians


def load(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"cannot read {path}: {error}") from error
    problems = data.get("problems")
    if not isinstance(problems, list) or not problems:
        raise SystemExit(f"{path}: missing problems")
    return data


def quat_delta(a: list[float], b: list[float]) -> float:
    """Component distance that treats q and -q as the same rotation."""
    direct = max(abs(x - y) for x, y in zip(a, b))
    negated = max(abs(x + y) for x, y in zip(a, b))
    return min(direct, negated)


def position_delta(a: list[float], b: list[float]) -> float:
    return math.dist(a, b)


def endpoint_deltas(a: dict | None, b: dict | None) -> tuple[float, float] | None:
    """Endpoint distance between two `{position, quaternion}` records."""
    if a is None or b is None:
        return None
    return (
        position_delta(a["position"], b["position"]),
        quat_delta(a["quaternion"], b["quaternion"]),
    )


def summarize(rows: list[dict], implementation: str) -> dict:
    return {
        "implementation": implementation,
        "problems": len(rows),
        "ik_success": sum(1 for row in rows if row["ik"]["success"]),
        "planning_success": sum(1 for row in rows if row["planning"]["success"]),
        "trajopt_success": sum(1 for row in rows if row["trajopt"]["success"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rust", type=Path)
    parser.add_argument("python", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()

    rust = load(args.rust)
    python = load(args.python)
    rust_rows = {row["id"]: row for row in rust["problems"]}
    python_rows = {row["id"]: row for row in python["problems"]}
    shared = sorted(set(rust_rows) & set(python_rows))
    missing = sorted(set(rust_rows) ^ set(python_rows))

    lines = [
        f"rust:   `{args.rust}` ({summarize(rust['problems'], 'rust')})",
        f"python: `{args.python}` ({summarize(python['problems'], 'python')})",
        f"rust config: `{json.dumps(rust.get('config'))}`",
        f"python config: `{json.dumps(python.get('config'))}`",
        "",
        "| problem | fk pos m | fk quat | ik pos err (r/p) | plan pos/quat | traj pos/quat | success r/p |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    failures: list[str] = []
    worst = {"fk_pos": 0.0, "fk_quat": 0.0, "ik_pos": 0.0, "ik_rot": 0.0,
             "plan_pos": 0.0, "plan_quat": 0.0, "traj_pos": 0.0, "traj_quat": 0.0}
    for pid in shared:
        r = rust_rows[pid]
        p = python_rows[pid]
        fk_pos = position_delta(r["fk_goal"]["position"], p["fk_goal"]["position"])
        fk_quat = quat_delta(r["fk_goal"]["quaternion"], p["fk_goal"]["quaternion"])
        ik_pos_r = r["ik"]["position_error"]
        ik_pos_p = p["ik"]["position_error"]
        ik_rot_r = r["ik"]["rotation_error"]
        ik_rot_p = p["ik"]["rotation_error"]
        plan = endpoint_deltas(
            r["planning"]["endpoint_position"], p["planning"]["endpoint_position"]
        )
        traj = endpoint_deltas(
            r["trajopt"]["endpoint_position"], p["trajopt"]["endpoint_position"]
        )
        plan_pos, plan_quat = plan if plan is not None else (float("nan"), float("nan"))
        traj_pos, traj_quat = traj if traj is not None else (float("nan"), float("nan"))
        worst["fk_pos"] = max(worst["fk_pos"], fk_pos)
        worst["fk_quat"] = max(worst["fk_quat"], fk_quat)
        if ik_pos_r is not None and ik_pos_p is not None:
            worst["ik_pos"] = max(worst["ik_pos"], abs(ik_pos_r - ik_pos_p))
            worst["ik_rot"] = max(worst["ik_rot"], abs(ik_rot_r - ik_rot_p))
        elif (ik_pos_r is None) != (ik_pos_p is None):
            failures.append(f"{pid}: IK residual present on only one side")
        if plan is not None:
            worst["plan_pos"] = max(worst["plan_pos"], plan_pos)
            worst["plan_quat"] = max(worst["plan_quat"], plan_quat)
        elif r["planning"]["success"] and p["planning"]["success"]:
            failures.append(f"{pid}: planning endpoint missing on a successful solve")
        if traj is not None:
            worst["traj_pos"] = max(worst["traj_pos"], traj_pos)
            worst["traj_quat"] = max(worst["traj_quat"], traj_quat)
        elif r["trajopt"]["success"] and p["trajopt"]["success"]:
            failures.append(f"{pid}: trajopt endpoint missing on a successful solve")
        success = (
            f"{int(r['ik']['success'])}/{int(p['ik']['success'])} ik "
            f"{int(r['planning']['success'])}/{int(p['planning']['success'])} plan "
            f"{int(r['trajopt']['success'])}/{int(p['trajopt']['success'])} traj"
        )
        def fmt(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.2e}"

        lines.append(
            f"| {pid} | {fk_pos:.2e} | {fk_quat:.2e} | {fmt(ik_pos_r)}/{fmt(ik_pos_p)} "
            f"({fmt(ik_rot_r)}/{fmt(ik_rot_p)}) | {fmt(plan_pos)}/{fmt(plan_quat)} | "
            f"{fmt(traj_pos)}/{fmt(traj_quat)} | {success} |"
        )
        if r["ik"]["success"] != p["ik"]["success"]:
            failures.append(f"{pid}: IK success differs")
        if r["planning"]["success"] != p["planning"]["success"]:
            failures.append(f"{pid}: planning success differs")
        if r["trajopt"]["success"] != p["trajopt"]["success"]:
            failures.append(f"{pid}: trajopt success differs")

    checks = [
        ("fk position", worst["fk_pos"], FK_POS_TOL),
        ("fk quaternion", worst["fk_quat"], FK_QUAT_TOL),
        ("ik residual position", worst["ik_pos"], IK_POS_TOL),
        ("ik residual rotation", worst["ik_rot"], IK_ROT_TOL),
        ("planning endpoint position", worst["plan_pos"], PLAN_POS_TOL),
        ("planning endpoint quaternion", worst["plan_quat"], PLAN_ROT_TOL),
        ("trajopt endpoint position", worst["traj_pos"], TRAJ_POS_TOL),
        ("trajopt endpoint quaternion", worst["traj_quat"], TRAJ_ROT_TOL),
    ]
    lines += ["", "| check | worst | tolerance | verdict |", "| --- | --- | --- | --- |"]
    for name, value, tol in checks:
        verdict = "ok" if value <= tol else "FAIL"
        lines.append(f"| {name} | {value:.2e} | {tol:.0e} | {verdict} |")
        if verdict == "FAIL":
            failures.append(f"{name}: {value:.3e} > {tol:.0e}")
    if missing:
        failures.append(f"corpus mismatch: {missing}")

    worst_line = ", ".join(f"{k}={v:.2e}" for k, v in worst.items())
    lines += ["", f"worst: {worst_line}"]
    text = "\n".join(lines)
    print(text)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")
    if failures:
        print("\nfailures:", file=sys.stderr)
        for entry in failures:
            print(f"- {entry}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
