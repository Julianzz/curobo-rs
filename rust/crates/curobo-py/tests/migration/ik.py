# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration flow: inverse kinematics through curobo_py.inverse_kinematics."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
os.environ.setdefault("CUROBO_CONTENT_ROOT", str(REPO_ROOT / "curobo" / "content"))

from curobo_py.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from curobo_py.types import GoalToolPose, JointState


def _state(ik: InverseKinematics, position: np.ndarray) -> JointState:
    return JointState.from_position(
        np.ascontiguousarray(position, dtype=np.float32),
        joint_names=ik.joint_names,
    )


def _goal_from_joints(ik: InverseKinematics, position: np.ndarray) -> GoalToolPose:
    state = ik.compute_kinematics(_state(ik, position))
    tool = state.tool_poses
    links = len(ik.tool_frames)
    return GoalToolPose(
        tool_frames=list(ik.tool_frames),
        position=np.ascontiguousarray(
            np.asarray(tool.position, dtype=np.float32).reshape(1, 1, links, 1, 3),
            dtype=np.float32,
        ),
        quaternion=np.ascontiguousarray(
            np.asarray(tool.quaternion, dtype=np.float32).reshape(1, 1, links, 1, 4),
            dtype=np.float32,
        ),
    )


def _unreachable_goal(ik: InverseKinematics) -> GoalToolPose:
    links = len(ik.tool_frames)
    position = np.zeros((1, 1, links, 1, 3), dtype=np.float32)
    quaternion = np.zeros((1, 1, links, 1, 4), dtype=np.float32)
    quaternion[..., 0] = np.float32(1.0)
    position[..., 0, :] = np.array([5.0, 0.0, 0.0], dtype=np.float32)
    return GoalToolPose(
        tool_frames=list(ik.tool_frames), position=position, quaternion=quaternion
    )


def main() -> None:
    """Solve an FK-derived tool goal and report per-seed results."""
    cfg = InverseKinematicsCfg.create(robot="franka.yml", num_seeds=8)
    ik = InverseKinematics(cfg)
    try:
        assert ik.joint_names == [f"panda_joint{index}" for index in range(1, 8)]
        assert ik.tool_frames == ["panda_hand"]
        assert ik.action_dim == 7
        goal = _goal_from_joints(ik, ik.default_joint_position)
        result = ik.solve_pose(
            goal, current_state=ik.default_joint_state, return_seeds=3
        )
        success = np.asarray(result.success, dtype=bool)
        assert success.shape == (1, 3)
        assert bool(success.any())
        assert tuple(result.solution.shape) == (1, 3, 7)
        assert result.solution.dtype == np.float32
        assert result.position_error.dtype == np.float32
        assert result.rotation_error.dtype == np.float32
        successful_rows: List[int] = [int(row) for row in np.argwhere(success)[:, 1]]
        for row in successful_rows:
            assert float(result.position_error[0, row]) <= cfg.position_tolerance
            assert float(result.rotation_error[0, row]) <= cfg.orientation_tolerance
            assert bool(np.isfinite(result.solution[0, row]).all())
        assert result.js_solution.joint_names[:7] == ik.joint_names
        assert result.js_solution.position.shape[-1] == 9
        unique = ik.get_unique_solution(2)
        assert unique.ndim == 2 and unique.shape[1] == 7
        assert unique.shape[0] > 0
        assert ik.problem_batch_size == cfg.num_seeds

        unreachable = ik.solve_pose(
            _unreachable_goal(ik),
            current_state=ik.default_joint_state,
            return_seeds=1,
        )
        assert not bool(np.asarray(unreachable.success, dtype=bool).any())
    finally:
        ik.destroy()
    print("PASS migration flow: ik")


if __name__ == "__main__":
    main()
