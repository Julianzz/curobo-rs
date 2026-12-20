# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration flow: trajectory optimization through curobo_py.trajectory_optimizer."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
os.environ.setdefault("CUROBO_CONTENT_ROOT", str(REPO_ROOT / "curobo" / "content"))

from curobo_py.trajectory_optimizer import (
    TrajectoryOptimizer,
    TrajectoryOptimizerCfg,
)
from curobo_py.types import JointState

START_POSITION = np.array([0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8], dtype=np.float32)
GOAL_POSITION = np.array([0.15, -1.2, 0.1, -2.4, 0.1, 1.45, 0.85], dtype=np.float32)


def _state(solver: TrajectoryOptimizer, position: np.ndarray) -> JointState:
    return JointState.from_position(
        np.ascontiguousarray(position, dtype=np.float32),
        joint_names=solver.joint_names,
    )


def main() -> None:
    """Optimize a collision-free joint-space segment and inspect interpolation."""
    cfg = TrajectoryOptimizerCfg.create(
        robot="franka.yml", scene_model="collision_table.yml"
    )
    solver = TrajectoryOptimizer(cfg)
    try:
        result = solver.solve_cspace(
            _state(solver, GOAL_POSITION), _state(solver, START_POSITION)
        )
        assert tuple(result.success.shape) == (1, 1)
        assert bool(result.success.any())
        assert tuple(result.solution.shape) == (1, 1, cfg.num_knots, 7)
        assert result.solution.dtype == np.float32
        assert result.trajectory_source == "trajopt"
        assert result.js_solution.joint_names == solver.joint_names

        positions = np.asarray(
            result.interpolated_trajectory.position, dtype=np.float32
        )
        assert positions.ndim == 4 and positions.shape[-1] == 7
        steps = int(result.interpolated_last_tstep[0, 0])
        assert steps > 0 and positions.shape[-2] == steps
        dt = float(np.asarray(result.interpolated_trajectory.dt).reshape(-1)[0])
        assert dt > 0.0 and dt <= cfg.interpolation_dt + 1e-6
        assert bool(np.isfinite(positions).all())
        motion = float(np.asarray(result.motion_time()).reshape(-1)[0])
        assert abs(motion - (steps - 1) * dt) <= 1e-4

        plan = result.get_interpolated_plan()
        assert tuple(plan.position.shape) == tuple(positions.shape)
        refined = solver.refine_timestep(result, 0.01)
        assert 0.0 < refined <= 0.01 + 1e-6
        assert solver.problem_batch_size == 1
    finally:
        solver.destroy()
    print("PASS migration flow: trajopt")


if __name__ == "__main__":
    main()
