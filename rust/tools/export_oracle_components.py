#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export component golden tensors from the upstream Python cuRobo runtime.

This is the *oracle* half of the component-level parity evidence: it runs on an
authorized CUDA host with a real `curobo` checkout, evaluates forward
kinematics for a fixed list of joint configurations, and writes the tool
poses, tool Jacobians and collision spheres the CUDA kernel produced. The Rust
test `crates/curobo-kinematics/tests/oracle_components.rs` reads that document
and asserts its CPU f32 pass lands within the recorded tolerances.

The point of comparing *components* rather than end-to-end trajectories is that
the two implementations share the model and the kernel contract on these
quantities, while the trajectory optimizers legitimately differ.

Exit codes: 0 exported, 2 usage, 3 this host cannot produce real numbers.

Usage::

    PYTHONPATH=/tmp/cu-src python rust/tools/export_oracle_components.py \\
        --out rust/fixtures/golden/oracle/franka_kinematics.json
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import pathlib
import subprocess
import sys
from typing import Any

# Configurations are fixed literals so the fixture is reproducible without a
# random number generator on either side. They cover the ready pose, joint
# limits of the first joints in both directions and a mixed asymmetric pose.
SAMPLES: list[dict[str, Any]] = [
    {"name": "zeros", "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
    {"name": "ready", "q": [0.0, -0.7853982, 0.0, -2.3561945, 0.0, 1.5707963, 0.7853982]},
    {"name": "mixed", "q": [0.3, -0.2, 0.15, -1.1, 0.4, 1.4, -0.6]},
    {"name": "near_limit_low", "q": [-1.2, 0.9, -0.7, -2.5, 0.8, 0.3, -1.4]},
    {"name": "near_limit_high", "q": [1.1, -0.6, 0.9, -0.4, -1.3, 2.2, 1.5]},
]

# Tolerance contract recorded in the document. The CUDA kernel and the Rust CPU
# pass evaluate the same float32 model with different reduction orders, so the
# bound is a cross-backend numerical floor, not a fit to the observed error.
TOLERANCE: dict[str, float] = {
    "position_abs": 1.0e-5,
    "quaternion_abs": 1.0e-5,
    "jacobian_abs": 1.0e-5,
    "sphere_abs": 1.0e-5,
}


def to_nested(tensor: Any) -> Any:
    """Dense nested lists of the exact float32 values, JSON-encodable."""
    return tensor.detach().to("cpu", dtype=None).numpy().astype("float32").tolist()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="destination JSON document")
    parser.add_argument("--robot", default="franka.yml", help="robot config passed to KinematicsCfg")
    parser.add_argument(
        "--tool-frames",
        nargs="+",
        default=["panda_hand"],
        help="tool frames to evaluate (must match the Rust model tool frames)",
    )
    parser.add_argument("--device", default="cuda:0", help="CUDA device")
    args = parser.parse_args()

    try:
        import torch
    except Exception as error:  # noqa: BLE001 - the reason is the message
        print(f"export_oracle_components: torch is not importable: {error}", file=sys.stderr)
        return 3
    if not torch.cuda.is_available():
        print("export_oracle_components: torch.cuda.is_available() is False", file=sys.stderr)
        return 3
    try:
        import curobo
        from curobo.kinematics import Kinematics, KinematicsCfg
        from curobo.types import DeviceCfg, JointState
    except Exception as error:  # noqa: BLE001
        print(f"export_oracle_components: curobo is not importable: {error}", file=sys.stderr)
        return 3

    import warp  # type: ignore # noqa: PLC0415

    device = torch.device(args.device)
    if device.type != "cuda" or device.index >= torch.cuda.device_count():
        print(f"export_oracle_components: device {args.device} is not available", file=sys.stderr)
        return 3

    cfg = KinematicsCfg.from_robot_yaml_file(
        args.robot,
        tool_frames=list(args.tool_frames),
        device_cfg=DeviceCfg(device=args.device),
    )
    kinematics = Kinematics(cfg, compute_jacobian=True, compute_spheres=True)
    joint_names = list(kinematics.joint_names)
    dof = len(joint_names)

    rows: list[dict[str, Any]] = []
    for sample in SAMPLES:
        q = sample["q"]
        if len(q) != dof:
            print(
                f"export_oracle_components: sample {sample['name']} has {len(q)} joints, model has {dof}",
                file=sys.stderr,
            )
            return 2
        position = torch.tensor(q, dtype=torch.float32, device=device).view(1, 1, dof)
        state = kinematics.compute_kinematics(
            JointState.from_position(position, joint_names=joint_names)
        )
        rows.append(
            {
                "name": sample["name"],
                "q": q,
                "tool_position": to_nested(state.tool_poses.position),
                "tool_quaternion": to_nested(state.tool_poses.quaternion),
                "tool_jacobian": to_nested(state.tool_jacobians),
                "robot_spheres": to_nested(state.robot_spheres),
            }
        )

    source_sha = "unknown"
    curobo_module = pathlib.Path(curobo.__file__).resolve()
    for candidate in [curobo_module.parent.parent, pathlib.Path(curobo_module).parent]:
        try:
            result = subprocess.run(
                ["git", "-C", str(candidate), "rev-parse", "--short=8", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except OSError:
            break
        if result.returncode == 0:
            source_sha = result.stdout.strip()
            break

    def version(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return "unknown"

    curobo_version = "unknown"
    try:
        from curobo._version import __version__ as curobo_version  # type: ignore # noqa: PLC0415
    except Exception:  # noqa: BLE001 - version metadata is optional provenance
        pass

    document = {
        "schema": "curobo-oracle-components/1",
        "provenance": {
            "curobo_sha": source_sha,
            "curobo_version": curobo_version,
            "torch": torch.__version__,
            "warp": getattr(warp, "__version__", version("warp-lang")),
            "device": args.device,
            "device_name": torch.cuda.get_device_name(device),
            "robot": args.robot,
            "tool_frames": list(args.tool_frames),
            "joint_names": joint_names,
            "dof": dof,
        },
        "tolerance": TOLERANCE,
        "notes": [
            "tool_quaternion is unit norm in wxyz order.",
            "tool_jacobian shape is [1, 1, tools, 6, dof] with linear xyz before angular xyz.",
            "robot_spheres shape is [1, 1, spheres, 4] as x, y, z, radius.",
            "robot_com is omitted: the Rust KinematicsState has no robot_com field.",
        ],
        "samples": rows,
    }

    payload = json.dumps(document, indent=1) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload, encoding="utf-8")
    print(
        f"export_oracle_components: wrote {args.out} "
        f"({len(rows)} samples, dof {dof}, tools {len(args.tool_frames)}, "
        f"spheres {len(rows[0]['robot_spheres'][0][0])}, "
        f"curobo {curobo_version} {source_sha})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
