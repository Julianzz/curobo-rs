# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration flow: reactive control through curobo_py.model_predictive_control."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
os.environ.setdefault("CUROBO_CONTENT_ROOT", str(REPO_ROOT / "curobo" / "content"))

from curobo_py.model_predictive_control import (
    ModelPredictiveControl,
    ModelPredictiveControlCfg,
)
from curobo_py.types import GoalToolPose, JointState, Pose

START_POSITION = np.array([0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8], dtype=np.float32)
GOAL_POSITION = np.array([0.15, -1.2, 0.1, -2.4, 0.1, 1.45, 0.85], dtype=np.float32)


def _state(solver: ModelPredictiveControl, position: np.ndarray) -> JointState:
    return JointState.from_position(
        np.ascontiguousarray(position, dtype=np.float32),
        joint_names=solver.joint_names,
    )


def _goal_tool_pose(
    solver: ModelPredictiveControl, position: np.ndarray
) -> GoalToolPose:
    state = solver.compute_kinematics(_state(solver, position))
    tool = state.tool_poses
    pose = Pose(
        position=np.asarray(tool.position, dtype=np.float32).reshape(-1, 3),
        quaternion=np.asarray(tool.quaternion, dtype=np.float32).reshape(-1, 4),
    )
    return GoalToolPose.from_poses({solver.tool_frames[0]: pose})


def main() -> None:
    """Run a short MPC action loop against a tool-pose goal."""
    solver = ModelPredictiveControl(
        ModelPredictiveControlCfg.create(robot="franka.yml")
    )
    try:
        assert solver.joint_names == [f"panda_joint{index}" for index in range(1, 8)]
        assert solver.tool_frames == ["panda_hand"]
        assert solver.action_dim == 7
        assert solver.action_horizon == 16
        start = _state(solver, START_POSITION)
        goal = _goal_tool_pose(solver, GOAL_POSITION)
        solver.setup(start)
        solver.update_current_state(start)
        assert solver.update_goal_tool_poses(goal)
        assert solver.problem_batch_size == 1

        limits = np.asarray(solver.kinematics.get_joint_limits().position, dtype=np.float32)
        lower, upper = limits[0], limits[1]
        current = START_POSITION
        for _ in range(3):
            result = solver.optimize_next_action(_state(solver, current))
            assert bool(result.success.all())
            assert tuple(result.success.shape) == (1, 1)
            assert result.next_action is not None
            action = np.asarray(result.next_action.position, dtype=np.float32)
            assert action.shape == (1, 7)
            assert bool(np.isfinite(action).all())
            assert bool(np.all(action >= lower - 1e-5))
            assert bool(np.all(action <= upper + 1e-5))
            assert result.action_buffer is not None
            buffer = np.asarray(result.action_buffer, dtype=np.float32)
            assert buffer.shape == (1, 16, 7)
            assert bool(np.isfinite(buffer).all())
            assert result.action_sequence is not None
            assert result.action_sequence.position.shape == (1, 16, 7)
            assert abs(float(result.action_dt) - 0.02) <= 1e-6
            current = np.array(action, dtype=np.float32, copy=True).reshape(-1)
    finally:
        solver.destroy()
    print("PASS migration flow: mpc")


if __name__ == "__main__":
    main()
