# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration flow: batch planning through curobo_py.batch_motion_planner."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
os.environ.setdefault("CUROBO_CONTENT_ROOT", str(REPO_ROOT / "curobo" / "content"))

from curobo_py.batch_motion_planner import BatchMotionPlanner, MotionPlannerCfg
from curobo_py.types import GoalToolPose, JointState


def _state(planner: BatchMotionPlanner, positions: np.ndarray) -> JointState:
    return JointState.from_position(
        np.ascontiguousarray(positions, dtype=np.float32),
        joint_names=planner.joint_names,
    )


def _goal_batch(planner: BatchMotionPlanner, rows: np.ndarray) -> GoalToolPose:
    state = _state(planner, rows)
    tool = planner.compute_kinematics(state).tool_poses
    batch = int(rows.shape[0])
    links = len(planner.tool_frames)
    return GoalToolPose(
        tool_frames=list(planner.tool_frames),
        position=np.ascontiguousarray(
            np.asarray(tool.position, dtype=np.float32).reshape(batch, 1, links, 1, 3),
            dtype=np.float32,
        ),
        quaternion=np.ascontiguousarray(
            np.asarray(tool.quaternion, dtype=np.float32).reshape(
                batch, 1, links, 1, 4
            ),
            dtype=np.float32,
        ),
    )


def _goal_with_row_pose(
    goal: GoalToolPose,
    row: int,
    position: list[float],
    quaternion: list[float],
) -> GoalToolPose:
    goal_position = np.array(goal.position, dtype=np.float32, copy=True)
    goal_quaternion = np.array(goal.quaternion, dtype=np.float32, copy=True)
    goal_position[row, 0, :, 0, :] = np.array(position, dtype=np.float32)
    goal_quaternion[row, 0, :, 0, :] = np.array(quaternion, dtype=np.float32)
    return GoalToolPose(
        tool_frames=list(goal.tool_frames),
        position=goal_position,
        quaternion=goal_quaternion,
    )


def main() -> None:
    """Plan two problems in one batch and inspect per-problem success."""
    planner = BatchMotionPlanner(MotionPlannerCfg.create(robot="franka.yml", max_batch_size=2))
    try:
        assert planner.batch_size == 2
        assert planner.action_dim == 7
        base = np.asarray(planner.default_joint_state.position, dtype=np.float32).reshape(
            1, -1
        )
        starts = np.ascontiguousarray(np.repeat(base, 2, axis=0), dtype=np.float32)
        target = starts[0].copy()
        target[1] += np.float32(0.2)
        goal_rows = np.stack([target, target])
        goal = _goal_batch(planner, goal_rows)
        goal = _goal_with_row_pose(goal, 1, [5.0, 5.0, 5.0], [1.0, 0.0, 0.0, 0.0])

        result = planner.plan_pose(
            goal, _state(planner, starts), max_attempts=2, enable_graph_attempt=1
        )
        assert result is not None
        assert result.batch_size == 2
        assert tuple(result.success.shape) == (2, 1)
        assert result.success[:, 0].tolist() == [True, False]
        assert result.feasible[:, 0].tolist() == [True, False]
        steps = [int(value) for value in result.interpolated_last_tstep.reshape(-1)]
        assert steps[0] > 0 and steps[1] == 0
        assert steps[0] <= planner.native_horizon
        tolerance = float(planner.config.trajopt_solver_config.position_tolerance)
        assert 0.0 <= float(result.position_error[0, 0]) <= tolerance + 1e-5
        assert np.isnan(float(result.position_error[1, 0]))
        assert result.js_solution.position.shape[0] == 2
        assert result.js_solution.position.shape[-2] == steps[0]
        assert bool(np.isfinite(result.js_solution.position[0]).all())
        assert result.debug_info["status"][1] == "Unreachable"
        try:
            result.get_interpolated_plan()
        except ValueError:
            pass
        else:
            raise AssertionError("batch result must not expose a single plan")
    finally:
        planner.destroy()
    print("PASS migration flow: batch")


if __name__ == "__main__":
    main()
