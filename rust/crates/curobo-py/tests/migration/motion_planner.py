# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration flow: pose planning through curobo_py.motion_planner."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
os.environ.setdefault("CUROBO_CONTENT_ROOT", str(REPO_ROOT / "curobo" / "content"))

from curobo_py.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo_py.types import GoalToolPose, JointState


def _goal_from_joints(planner: MotionPlanner, position: np.ndarray) -> GoalToolPose:
    state = planner.compute_kinematics(
        JointState.from_position(
            np.ascontiguousarray(position, dtype=np.float32),
            joint_names=planner.joint_names,
        )
    )
    tool = state.tool_poses
    links = len(planner.tool_frames)
    return GoalToolPose(
        tool_frames=list(planner.tool_frames),
        position=np.ascontiguousarray(
            np.asarray(tool.position, dtype=np.float32).reshape(1, 1, links, 1, 3),
            dtype=np.float32,
        ),
        quaternion=np.ascontiguousarray(
            np.asarray(tool.quaternion, dtype=np.float32).reshape(1, 1, links, 1, 4),
            dtype=np.float32,
        ),
    )


def main() -> None:
    """Construct one planner, warm it, plan a pose goal, and reuse it."""
    planner = MotionPlanner(MotionPlannerCfg.create(robot="franka.yml"))
    try:
        assert planner.joint_names == [f"panda_joint{index}" for index in range(1, 8)]
        assert planner.tool_frames == ["panda_hand"]
        assert planner.action_dim == 7
        assert planner.warmup(enable_graph=False, num_warmup_iterations=2)

        start = planner.default_joint_state.clone().unsqueeze(0)
        goal_position = start.position.copy()
        goal_position[0, 1] += np.float32(0.25)
        goal = _goal_from_joints(planner, goal_position[0])
        result = planner.plan_pose(goal, start, max_attempts=2)
        assert result is not None
        assert tuple(result.success.shape) == (1, 1)
        assert bool(result.success.any())
        trajectory = result.get_interpolated_plan()
        assert trajectory is not None
        assert trajectory.joint_names is not None
        assert trajectory.position.shape[-2] > 0
        assert trajectory.position.shape[-1] == planner.action_dim
        dt = float(np.asarray(trajectory.dt).reshape(-1)[0])
        assert dt > 0.0
        assert bool(np.isfinite(trajectory.position).all())

        position_tolerance = float(
            planner.config.trajopt_solver_config.position_tolerance
        )
        assert float(result.position_error[0, 0]) <= position_tolerance + 1e-5
        final_state = JointState.from_position(
            np.ascontiguousarray(trajectory.position[0, 0, -1, :], dtype=np.float32),
            joint_names=planner.joint_names,
        )
        final_tool = planner.compute_kinematics(final_state).tool_poses
        final_position = np.asarray(final_tool.position, dtype=np.float32)[0, 0, 0]
        target_position = np.asarray(goal.position, dtype=np.float32)[0, 0, 0, 0]
        np.testing.assert_allclose(
            final_position, target_position, atol=position_tolerance + 1e-4
        )

        repeated = planner.plan_pose(goal, start, max_attempts=2)
        assert repeated is not None and bool(repeated.success.any())
        planner.reset_seed()
        assert planner.last_planning_attempts >= 0
    finally:
        planner.destroy()
    print("PASS migration flow: motion_planner")


if __name__ == "__main__":
    main()
