# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration flow: motion retargeting through curobo_py.motion_retargeter."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
os.environ.setdefault("CUROBO_CONTENT_ROOT", str(REPO_ROOT / "curobo" / "content"))

from curobo_py.motion_retargeter import (
    GoalToolPose,
    MotionRetargeter,
    MotionRetargeterCfg,
    RetargetResult,
    SequenceGoalToolPose,
)
from curobo_py.types import ToolPoseCriteria


def _goal(z: float = 0.5) -> GoalToolPose:
    position = np.zeros((1, 1, 1, 1, 3), dtype=np.float32)
    position[..., 2] = np.float32(z)
    quaternion = np.zeros((1, 1, 1, 1, 4), dtype=np.float32)
    quaternion[..., 0] = np.float32(1.0)
    return GoalToolPose(["panda_hand"], position, quaternion)


def _sequence(frames: int = 4) -> SequenceGoalToolPose:
    position = np.zeros((frames, 1, 1, 1, 3), dtype=np.float32)
    for frame in range(frames):
        position[frame, ..., 2] = np.float32(0.5 + 0.1 * frame)
    quaternion = np.zeros((frames, 1, 1, 1, 4), dtype=np.float32)
    quaternion[..., 0] = np.float32(1.0)
    return SequenceGoalToolPose(["panda_hand"], position, quaternion)


def main() -> None:
    """Retarget single frames and a sequence with the axis-mapping mode."""
    criteria = {
        "panda_hand": ToolPoseCriteria.track_pose(
            xyz=[1.0, 1.0, 1.0], rpy=[0.5, 0.5, 0.5]
        )
    }
    cfg = MotionRetargeterCfg.create(
        robot="franka.yml", tool_pose_criteria=criteria
    )
    retargeter = MotionRetargeter(cfg)
    try:
        assert retargeter.action_dim == 7
        assert retargeter.tool_frames == ["panda_hand"]
        frame_result = retargeter.solve_frame(_goal())
        assert isinstance(frame_result, RetargetResult)
        assert frame_result.trajectory is None
        assert frame_result.joint_state.joint_names == retargeter.joint_names
        assert tuple(frame_result.joint_state.position.shape) == (1, 7)
        assert frame_result.joint_state.position.dtype == np.float32
        assert bool(np.isfinite(frame_result.joint_state.position).all())
        repeated = retargeter.solve_frame(_goal())
        np.testing.assert_array_equal(
            repeated.joint_state.position, frame_result.joint_state.position
        )

        sequence = _sequence()
        sequence_result = retargeter.solve_sequence(sequence)
        assert isinstance(sequence_result, RetargetResult)
        assert tuple(sequence_result.joint_state.position.shape) == (1, 4, 7)
        assert sequence_result.joint_state.joint_names == retargeter.joint_names
        assert bool(np.isfinite(sequence_result.joint_state.position).all())
        retargeter.reset()
        after_reset = retargeter.solve_frame(_goal())
        np.testing.assert_allclose(
            after_reset.joint_state.position,
            sequence_result.joint_state.position[:, 0, :],
            atol=1e-6,
        )
    finally:
        retargeter.reset()
    print("PASS migration flow: retargeter")


if __name__ == "__main__":
    main()
