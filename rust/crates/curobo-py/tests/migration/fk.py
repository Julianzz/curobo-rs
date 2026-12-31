# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration flow: forward kinematics through curobo_py.kinematics."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
os.environ.setdefault("CUROBO_CONTENT_ROOT", str(REPO_ROOT / "curobo" / "content"))

from curobo_py.kinematics import Kinematics, KinematicsCfg
from curobo_py.types import JointState


def main() -> None:
    """Compute FK poses, Jacobians, and robot spheres without torch."""
    cfg = KinematicsCfg.from_robot_yaml_file("franka.yml")
    kinematics = Kinematics(cfg, compute_jacobian=True, compute_spheres=True)
    assert kinematics.joint_names == [f"panda_joint{index}" for index in range(1, 8)]
    assert kinematics.tool_frames == ["panda_hand"]
    assert kinematics.dof == 7
    assert kinematics.total_spheres > 0

    state = kinematics.compute_kinematics(kinematics.default_joint_state)
    assert tuple(state.tool_poses.position.shape) == (1, 1, 1, 3)
    assert tuple(state.tool_poses.quaternion.shape) == (1, 1, 1, 4)
    assert tuple(state.tool_jacobians.shape) == (1, 1, 1, 6, 7)
    assert tuple(state.robot_spheres.shape) == (1, 1, kinematics.total_spheres, 4)
    assert state.tool_poses.position.dtype == np.float32
    assert state.tool_jacobians.dtype == np.float32
    assert bool(np.isfinite(state.tool_poses.position).all())
    assert bool(np.isfinite(state.tool_jacobians).all())
    norms = np.linalg.norm(state.tool_poses.quaternion, axis=-1)
    np.testing.assert_allclose(norms, np.ones_like(norms), atol=1e-6)

    offset = np.full(7, 0.05, dtype=np.float32)
    moved = kinematics.compute_kinematics(
        JointState.from_position(
            kinematics.default_joint_position + offset,
            joint_names=kinematics.joint_names,
        )
    )
    assert bool(np.isfinite(moved.tool_poses.position).all())
    assert not np.allclose(
        moved.tool_poses.position, state.tool_poses.position, atol=1e-6
    )
    print("PASS migration flow: fk")


if __name__ == "__main__":
    main()
