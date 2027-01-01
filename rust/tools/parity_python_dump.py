#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Behaviour-parity dump for the Python cuRobo reference.

The counterpart of `rust/crates/curobo-bench/src/bin/parity_dump.rs`: it runs
the same 20-problem corpus through forward kinematics, inverse kinematics,
joint-space planning and trajectory optimization with the Python runtime and
records the same JSON contract, so `rust/tools/compare_parity.py` can compare
the two documents.

Residual definitions (both sides):

* position error is the Euclidean distance in metres between the FK tool
  position of the returned configuration and the goal tool position;
* rotation error is the geodesic angle ``2 * acos(|dot(q1, q2)|)`` in radians.

Budgets: 16 IK seeds (`num_seeds`), `max_attempts=1`, planner and trajectory
optimizer configured like `probe_python.py` (PRM graph, `always_run_trajopt`,
CUDA graph on). Exit codes: 0 wrote the document, 2 usage, 3 this host cannot
produce real numbers.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

DEFAULT_CORPUS = pathlib.Path(__file__).resolve().parents[1] / "fixtures/bench/corpus-subset-20.json"


def abort(code: int, message: str) -> None:
    print(f"parity_python_dump: {message}", file=sys.stderr)
    raise SystemExit(code)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="destination JSON document")
    parser.add_argument("--corpus", type=pathlib.Path, default=DEFAULT_CORPUS)
    parser.add_argument("--robot", default="franka.yml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tool-frame", default="panda_hand")
    args = parser.parse_args()

    try:
        import torch
    except Exception as error:  # noqa: BLE001 - the reason is the message
        abort(3, f"torch is not importable: {error}")
    if not torch.cuda.is_available():
        abort(3, "torch.cuda.is_available() is False")
    try:
        import curobo  # noqa: F401
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        from curobo.kinematics import Kinematics, KinematicsCfg
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.trajectory_optimizer import TrajectoryOptimizer, TrajectoryOptimizerCfg
        from curobo.types import DeviceCfg, JointState
    except Exception as error:  # noqa: BLE001
        abort(3, f"curobo is not importable: {error}")

    device = torch.device(args.device)
    if device.type != "cuda" or device.index >= torch.cuda.device_count():
        abort(3, f"device {args.device} is not available")
    try:
        corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        abort(2, f"cannot read {args.corpus}: {error}")
    problems = corpus.get("problems")
    if not isinstance(problems, list) or not problems:
        abort(2, f"{args.corpus}: no problems")
    if not pathlib.Path(args.out).parent.exists():
        args.out.parent.mkdir(parents=True, exist_ok=True)

    device_cfg = DeviceCfg(device=args.device)
    torch.manual_seed(123)
    planner = MotionPlanner(
        MotionPlannerCfg.create(
            robot=args.robot,
            graph_planner_algorithm="prm",
            always_run_trajopt=True,
            use_cuda_graph=True,
            device_cfg=device_cfg,
        )
    )
    planner.warmup(enable_graph=True, num_warmup_iterations=5)
    ik = InverseKinematics(
        InverseKinematicsCfg.create(
            robot=args.robot,
            num_seeds=16,
            use_cuda_graph=True,
            device_cfg=device_cfg,
        )
    )
    trajopt = TrajectoryOptimizer(
        TrajectoryOptimizerCfg.create(
            robot=args.robot,
            num_seeds=16,
            use_cuda_graph=True,
            device_cfg=device_cfg,
        )
    )
    kinematics = Kinematics(
        KinematicsCfg.from_robot_yaml_file(
            args.robot,
            tool_frames=[args.tool_frame],
            device_cfg=device_cfg,
        )
    )

    joint_names = list(planner.joint_names)
    default_position = planner.default_joint_state.position.reshape(1, -1)

    def tool_pose(values: list[float]) -> tuple[list[float], list[float]]:
        tensor = torch.tensor([values], dtype=torch.float32, device=device).reshape(1, 1, -1)
        state = JointState.from_position(tensor, joint_names=joint_names)
        forward = kinematics.compute_kinematics(state)
        position = forward.tool_poses.position.reshape(-1)[:3].tolist()
        quaternion = forward.tool_poses.quaternion.reshape(-1)[:4].tolist()
        return position, quaternion

    def residual(pose: tuple[list[float], list[float]], goal: tuple[list[float], list[float]]):
        position = math.dist(pose[0], goal[0])
        dot = min(1.0, abs(sum(a * b for a, b in zip(pose[1], goal[1]))))
        rotation = 2.0 * math.acos(dot)
        return position, rotation

    def last_arm_state(trajectory, last_tstep) -> list[float] | None:
        """Row `last_tstep - 1` of an interpolated plan, in planner joint order."""
        if trajectory is None:
            return None
        names = list(trajectory.joint_names or [])
        step = int(last_tstep) - 1
        if step < 0:
            return None
        row = trajectory.position[0, 0, step]
        columns = [names.index(name) for name in joint_names]
        return [float(row[index].item()) for index in columns]

    rows = []
    for problem in problems:
        goal = default_position.clone()
        for index, value in enumerate(problem["delta"]):
            if index < goal.shape[1]:
                goal[0, index] += float(value)
        start_state = JointState.from_position(default_position, joint_names=joint_names)
        goal_state = JointState.from_position(goal, joint_names=joint_names)

        goal_pose_tensor = kinematics.compute_kinematics(goal_state).tool_poses
        fk_goal = (
            goal_pose_tensor.position.reshape(-1)[:3].tolist(),
            goal_pose_tensor.quaternion.reshape(-1)[:4].tolist(),
        )

        # Inverse kinematics.
        ik_result = ik.solve_pose(
            goal_pose_tensor.as_goal(), current_state=start_state, return_seeds=1
        )
        ik_success = bool(ik_result is not None and bool(ik_result.success.any()))
        ik_position_error = None
        ik_rotation_error = None
        if ik_result is not None:
            ik_solution = ik_result.solution.reshape(-1, len(joint_names))[0].tolist()
            ik_position_error, ik_rotation_error = residual(
                tool_pose(ik_solution), fk_goal
            )

        # Joint-space planning.
        planned = planner.plan_cspace(goal_state, start_state, max_attempts=1)
        plan_success = bool(planned is not None and bool(planned.success.any()))
        plan_endpoint = None
        if plan_success:
            values = last_arm_state(
                planned.get_interpolated_plan(), planned.interpolated_last_tstep.reshape(-1)[0]
            )
            if values is not None:
                position, quaternion = tool_pose(values)
                plan_endpoint = {"position": position, "quaternion": quaternion}

        # Trajectory optimization.
        optimized = trajopt.solve_cspace(goal_state, start_state)
        traj_success = bool(optimized is not None and bool(optimized.success.any()))
        traj_endpoint = None
        if traj_success:
            values = last_arm_state(
                optimized.get_interpolated_plan(),
                optimized.interpolated_last_tstep.reshape(-1)[0],
            )
            if values is not None:
                position, quaternion = tool_pose(values)
                traj_endpoint = {"position": position, "quaternion": quaternion}

        rows.append(
            {
                "id": problem["id"],
                "fk_goal": {"position": fk_goal[0], "quaternion": fk_goal[1]},
                "ik": {
                    "success": ik_success,
                    "position_error": ik_position_error,
                    "rotation_error": ik_rotation_error,
                },
                "planning": {"success": plan_success, "endpoint_position": plan_endpoint},
                "trajopt": {"success": traj_success, "endpoint_position": traj_endpoint},
            }
        )

    document = {
        "implementation": "python",
        "config": {
            "ik_seeds": 16,
            "max_attempts": 1,
            "return_seeds": 1,
            "tool_frame": args.tool_frame,
            "use_cuda_graph": True,
            "device": args.device,
            "robot": args.robot,
        },
        "notes": [
            "ik.position_error is the Euclidean metre distance between FK(q_solution) and the goal tool position.",
            "ik.rotation_error is 2*acos(|dot(q_solution, q_goal)|) in radians.",
            "planning/trajopt endpoint_position is the FK tool pose of the last configuration of the interpolated plan (row interpolated_last_tstep-1); null when the solve failed.",
            "plans carry 9 model joints (7 arm + 2 fingers); the arm columns are selected by name.",
        ],
        "problems": rows,
    }
    args.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    print(
        f"parity_python_dump: wrote {args.out} ({len(rows)} problems, "
        f"ik {sum(1 for r in rows if r['ik']['success'])}, "
        f"planning {sum(1 for r in rows if r['planning']['success'])}, "
        f"trajopt {sum(1 for r in rows if r['trajopt']['success'])})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
