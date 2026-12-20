# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration flow: numpy rollout protocol through curobo_py.rollout."""

from __future__ import annotations

import sys

import numpy as np

from curobo_py.optim import LBFGSOpt, LBFGSOptCfg
from curobo_py.rollout import RosenbrockCfg, RosenbrockRollout
from curobo_py.types import DeviceCfg, JointState


def _rollout(**overrides: object) -> RosenbrockRollout:
    values: dict[str, object] = {"device_cfg": DeviceCfg(), "dimensions": 2}
    values.update(overrides)
    return RosenbrockRollout(RosenbrockCfg(**values))


def _closed_form_value(x: np.ndarray) -> np.ndarray:
    array = np.asarray(x, dtype=np.float32)
    return (np.float32(1.0) - array[..., 0]) ** 2 + np.float32(100.0) * (
        array[..., 1] - array[..., 0] * array[..., 0]
    ) ** 2


def main() -> None:
    """Evaluate Rosenbrock values/gradients, rollout metrics, and LBFGS convergence."""
    rollout = _rollout()
    origin = np.array([0.0, 0.0], dtype=np.float32)
    optimum = np.array([1.0, 1.0], dtype=np.float32)
    point = np.array([-1.2, 1.0], dtype=np.float32)

    for candidate, expected_value in (
        (origin, 1.0),
        (optimum, 0.0),
        (point, 24.2),
    ):
        value = rollout.value(candidate)
        combined_value, combined_gradient = rollout.value_and_gradient(candidate)
        assert isinstance(value, float)
        assert abs(value - expected_value) <= 1e-3
        assert abs(combined_value - expected_value) <= 1e-3
        assert combined_gradient.dtype == np.float32
        assert combined_gradient.shape == (2,)
        assert combined_gradient.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(
        rollout.gradient(origin), np.array([-2.0, 0.0], dtype=np.float32), atol=1e-4
    )
    np.testing.assert_allclose(rollout.gradient(optimum), np.zeros(2, np.float32), atol=1e-4)
    np.testing.assert_allclose(
        rollout.gradient(point), np.array([-215.6, -88.0], dtype=np.float32), atol=1e-4
    )

    batch = np.array(
        [[-1.2, 1.0], [0.5, -0.25], [1.0, 1.0]], dtype=np.float32
    )
    values = rollout.value(batch)
    gradients = rollout.gradient(batch)
    assert values.dtype == np.float32 and values.shape == (3,)
    assert gradients.dtype == np.float32 and gradients.shape == (3, 2)
    np.testing.assert_allclose(values, _closed_form_value(batch), atol=1e-4)

    actions = np.array([[[-1.2, 1.0]], [[0.5, -0.25]]], dtype=np.float32)
    result = rollout.evaluate_action(actions)
    assert rollout.batch_size == 2
    assert np.array_equal(result.actions, actions)
    assert isinstance(result.state, JointState)
    assert result.state.position.shape == (2, 1, 2)
    costs = result.costs_and_constraints
    assert costs.costs.names == ["rosenbrock"]
    per_step = costs.get_sum_cost(sum_horizon=False)
    assert per_step.shape == (2, 1)
    np.testing.assert_allclose(
        per_step[:, 0], _closed_form_value(actions[:, 0, :]), rtol=1e-5, atol=1e-4
    )
    total = costs.get_sum_cost(sum_horizon=True)
    np.testing.assert_array_equal(
        costs.get_sum_cost_and_constraint(sum_horizon=True), total
    )

    state_metrics = rollout.compute_metrics_from_state(
        JointState.from_position(np.array(actions, dtype=np.float32, copy=True))
    )
    assert state_metrics.convergence.shape == (2, 1)
    action_metrics = rollout.compute_metrics_from_action(actions)
    assert action_metrics.actions.shape == (2, 1, 2)

    assert rollout.update_params(a=2.0)
    assert abs(rollout.value(origin) - 4.0) <= 1e-5
    assert rollout.update_params(a=1.0, b=100.0)
    assert abs(rollout.value(origin) - 1.0) <= 1e-5
    assert rollout.reset()
    assert abs(rollout.value(origin) - 1.0) <= 1e-5

    lbfgs_rollout = _rollout()
    lbfgs = LBFGSOpt(
        LBFGSOptCfg(
            num_iters=200,
            line_search_scale=[1.0e-4, 1.0e-3, 1.0e-2, 0.1, 0.3, 0.7, 1.0],
        ),
        [lbfgs_rollout, lbfgs_rollout],
    )
    action = lbfgs.optimize(np.array([[[-1.2, 1.0]]], dtype=np.float32))
    np.testing.assert_allclose(
        action[0, 0], np.array([1.0, 1.0], dtype=np.float32), atol=1e-3
    )
    assert float(lbfgs_rollout.value(action[0, 0])) < 1e-3

    assert "torch" not in sys.modules
    print("PASS migration flow: rollout")


if __name__ == "__main__":
    main()
