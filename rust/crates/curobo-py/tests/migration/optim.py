# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration flow: gradient and sampling optimizers through curobo_py.optim."""

from __future__ import annotations

import sys

import numpy as np

from curobo_py.optim import (
    LBFGSOpt,
    LBFGSOptCfg,
    MPPI,
    MPPICfg,
    MultiStageOptimizer,
)
from curobo_py.rollout import RosenbrockCfg, RosenbrockRollout
from curobo_py.types import DeviceCfg

LINE_SEARCH_SCALE = [1.0e-4, 1.0e-3, 1.0e-2, 0.1, 0.3, 0.7, 1.0]


def _rollout() -> RosenbrockRollout:
    return RosenbrockRollout(RosenbrockCfg(device_cfg=DeviceCfg(), dimensions=2))


def main() -> None:
    """Optimize a numpy-only Rosenbrock rollout with LBFGS, MPPI, and composition."""
    lbfgs_rollout = _rollout()
    lbfgs = LBFGSOpt(
        LBFGSOptCfg(num_iters=200, line_search_scale=LINE_SEARCH_SCALE),
        [lbfgs_rollout, lbfgs_rollout],
    )
    lbfgs_action = lbfgs.optimize(np.array([[[-1.2, 1.0]]], dtype=np.float32))
    assert lbfgs_action.shape == (1, 1, 2)
    assert lbfgs_action.dtype == np.float32
    np.testing.assert_allclose(
        lbfgs_action[0, 0],
        np.array([1.0, 1.0], dtype=np.float32),
        atol=1e-3,
    )
    assert float(lbfgs_rollout.value(lbfgs_action[0, 0])) < 1e-3
    assert lbfgs.solver_names == ["lbfgs"]

    mppi_rollout = _rollout()
    mppi = MPPI(
        MPPICfg(
            num_iters=60,
            num_particles=64,
            seed=1,
            beta=0.05,
            init_cov=0.5,
            step_size_mean=0.9,
        ),
        [mppi_rollout],
    )
    mppi_action = mppi.optimize(np.zeros((1, 1, 2), dtype=np.float32))
    assert mppi_action.shape == (1, 1, 2)
    assert mppi_action.dtype == np.float32
    assert float(mppi_rollout.value(mppi_action[0, 0])) < 0.1
    assert mppi.solver_names == ["mppi"]

    stage_rollout = _rollout()
    coarse = MPPI(
        MPPICfg(num_iters=20, num_particles=32, seed=1, beta=0.05),
        [stage_rollout],
    )
    fine = LBFGSOpt(
        LBFGSOptCfg(num_iters=40, inner_iters=1, line_search_scale=LINE_SEARCH_SCALE),
        [stage_rollout, stage_rollout],
    )
    composed = MultiStageOptimizer([coarse, fine])
    composed_action = composed.optimize(np.zeros((1, 1, 2), dtype=np.float32))
    assert composed_action.shape == (1, 1, 2)
    assert composed.solver_names == ["mppi", "lbfgs"]
    assert float(stage_rollout.value(composed_action[0, 0])) < 1e-2

    assert "torch" not in sys.modules
    assert "scipy" not in sys.modules
    print("PASS migration flow: optim")


if __name__ == "__main__":
    main()
