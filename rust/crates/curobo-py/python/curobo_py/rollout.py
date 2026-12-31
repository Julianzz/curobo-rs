# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rosenbrock rollout over ``curobo-optim`` with a numpy-first Rollout protocol.

``RosenbrockCfg`` mirrors the cuRobo configuration dataclass and
``RosenbrockRollout`` binds ``curobo_optim::RosenbrockRollout``: ``value``,
``gradient`` and ``value_and_gradient`` return float32 numpy values, and
``evaluate_action`` / ``get_initial_action`` / action bounds implement the
numpy Rollout protocol consumed by the optimizers. No torch, warp or CUDA is
required.

The deterministic initial action and samples use ``curobo-optim``'s hash
stream seeded by ``sampler_seed``; Python draws Halton samples, so sample
values differ while bounds and determinism match. The evaluation containers
returned by ``evaluate_action`` and ``compute_metrics_from_*`` are numpy
result holders for the fields optimizers read, not a claim of torch
``RolloutMetrics`` parity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from . import _native
from ._compat import as_numpy
from ._errors import value_error
from .types import DeviceCfg, JointState

__all__ = [
    "RosenbrockCfg",
    "RosenbrockRollout",
]

def _is_number(value: object) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _finite_float(value: object, name: str) -> float:
    if not _is_number(value):
        raise value_error(name, f"expected a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise value_error(name, f"expected a finite number, got {value!r}")
    return number


def _integer(
    value: object,
    name: str,
    *,
    minimum: int = 0,
    maximum: Optional[int] = None,
) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise value_error(name, f"expected an integer, got {value!r}")
    number = int(value)
    if number < minimum:
        raise value_error(name, f"must be at least {minimum}, got {value!r}")
    if maximum is not None and number > maximum:
        raise value_error(name, f"must be at most {maximum}, got {value!r}")
    return number


def _bool(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise value_error(name, f"expected a bool, got {value!r}")
    return bool(value)


class _NumpyCostCollection:
    """Minimal numpy cost collection matching the readers optimizers call."""

    def __init__(self) -> None:
        self.values: List[np.ndarray] = []
        self.names: List[str] = []
        self.weights: List[Any] = []
        self.sq_weights: List[Any] = []

    def add(
        self,
        value: np.ndarray,
        name: str,
        weight: Any = None,
        sq_weight: Any = None,
    ) -> None:
        self.values.append(np.ascontiguousarray(value, dtype=np.float32))
        self.names.append(name)
        if weight is not None:
            self.weights.append(weight)
        if sq_weight is not None:
            self.sq_weights.append(sq_weight)

    def get_sum(self, sum_horizon: bool = True) -> np.ndarray:
        if not self.values:
            return np.zeros(1, dtype=np.float32)
        result = np.sum(np.stack(self.values, axis=0), axis=0, dtype=np.float32)
        if sum_horizon:
            result = np.sum(result, axis=1, dtype=np.float32)
        return np.ascontiguousarray(result, dtype=np.float32)

    def is_empty(self) -> bool:
        return len(self.values) == 0

    def clone(self) -> "_NumpyCostCollection":
        copied = _NumpyCostCollection()
        copied.values = [value.copy() for value in self.values]
        copied.names = list(self.names)
        copied.weights = list(self.weights)
        copied.sq_weights = list(self.sq_weights)
        return copied


class _NumpyCostsAndConstraints:
    """Numpy holder exposing the ``CostsAndConstraints`` reader methods."""

    def __init__(self) -> None:
        self.costs = _NumpyCostCollection()
        self.constraints = _NumpyCostCollection()
        self.hybrid_costs_constraints = _NumpyCostCollection()

    @staticmethod
    def _sum_values(
        values: List[np.ndarray], sum_horizon: bool
    ) -> Optional[np.ndarray]:
        if not values:
            return None
        joined = np.concatenate(values, axis=-1)
        if sum_horizon:
            total = np.sum(joined, axis=(1, 2), dtype=np.float32)
        else:
            total = np.sum(joined, axis=2, dtype=np.float32)
        return np.ascontiguousarray(total, dtype=np.float32)

    def _collect(
        self,
        primary: _NumpyCostCollection,
        include_all_hybrid: bool,
        include_from_hybrid: List[str],
    ) -> List[np.ndarray]:
        values = list(primary.values)
        if include_all_hybrid:
            values.extend(self.hybrid_costs_constraints.values)
        elif include_from_hybrid:
            for name in include_from_hybrid:
                if name in self.hybrid_costs_constraints.names:
                    index = self.hybrid_costs_constraints.names.index(name)
                    values.append(self.hybrid_costs_constraints.values[index])
        return values

    def get_sum_cost(
        self,
        sum_horizon: bool = False,
        include_all_hybrid: bool = True,
        include_from_hybrid: List[str] = [],
    ) -> Optional[np.ndarray]:
        return self._sum_values(
            self._collect(self.costs, include_all_hybrid, include_from_hybrid),
            sum_horizon,
        )

    def get_sum_constraint(
        self,
        sum_horizon: bool = False,
        include_all_hybrid: bool = True,
        include_from_hybrid: List[str] = [],
    ) -> Optional[np.ndarray]:
        return self._sum_values(
            self._collect(self.constraints, include_all_hybrid, include_from_hybrid),
            sum_horizon,
        )

    def get_sum_cost_and_constraint(
        self,
        sum_horizon: bool = False,
        include_all_hybrid: bool = True,
    ) -> Optional[np.ndarray]:
        values = self._collect(self.costs, include_all_hybrid, [])
        values.extend(self.constraints.values)
        return self._sum_values(values, sum_horizon)

    def get_feasible(
        self,
        sum_horizon: bool = False,
        include_all_hybrid: bool = True,
        include_from_hybrid: List[str] = [],
    ) -> Union[bool, np.ndarray]:
        constraint = self.get_sum_constraint(
            sum_horizon, include_all_hybrid, include_from_hybrid
        )
        if constraint is None:
            return True
        return np.less_equal(constraint, np.float32(0.0))

    def clone(self) -> "_NumpyCostsAndConstraints":
        copied = _NumpyCostsAndConstraints()
        copied.costs = self.costs.clone()
        copied.constraints = self.constraints.clone()
        copied.hybrid_costs_constraints = self.hybrid_costs_constraints.clone()
        return copied


class _NumpyRolloutResult:
    """Numpy rollout evaluation fields read by optimizers and callers."""

    def __init__(
        self,
        actions: Optional[np.ndarray] = None,
        costs_and_constraints: Optional[_NumpyCostsAndConstraints] = None,
        state: Optional[Any] = None,
        debug: Optional[Any] = None,
    ) -> None:
        self.actions = actions
        self.costs_and_constraints = costs_and_constraints
        self.state = state
        self.debug = debug


class _NumpyRolloutMetrics(_NumpyRolloutResult):
    """Numpy rollout metrics fields read by optimizers and callers."""

    def __init__(
        self,
        actions: Optional[np.ndarray] = None,
        costs_and_constraints: Optional[_NumpyCostsAndConstraints] = None,
        state: Optional[Any] = None,
        feasible: Union[bool, np.ndarray] = True,
        convergence: Optional[np.ndarray] = None,
        debug: Optional[Any] = None,
    ) -> None:
        super().__init__(actions, costs_and_constraints, state, debug)
        self.feasible = feasible
        self.convergence = convergence


class _DeterministicSampler:
    """Stateless sampler backing ``act_sample_gen``."""

    def __init__(self, owner: "RosenbrockRollout") -> None:
        self._owner = owner

    def get_samples(self, num_samples: int, bounded: bool = False) -> np.ndarray:
        count = _integer(num_samples, "num_samples", minimum=0)
        bounded_flag = _bool(bounded, "bounded")
        samples = self._owner._native.sample_random(count, bounded_flag)
        return np.ascontiguousarray(samples, dtype=np.float32)

    def reset(self) -> None:
        return None


@dataclass
class RosenbrockCfg:
    """Configuration for the Rosenbrock rollout class."""

    device_cfg: DeviceCfg
    a: float = 1.0
    b: float = 100.0
    dimensions: int = 2
    time_horizon: int = 1
    time_action_horizon: int = 1
    sum_horizon: bool = False
    sampler_seed: int = 1312

    @classmethod
    def create(
        cls,
        config_dict: Dict,
        device_cfg: DeviceCfg = DeviceCfg(),
    ) -> "RosenbrockCfg":
        """Create RosenbrockCfg from a dictionary."""
        if not isinstance(config_dict, dict):
            raise value_error(
                "RosenbrockCfg.create",
                f"config_dict must be a dict, got {type(config_dict).__name__}",
            )
        return cls(
            device_cfg=device_cfg,
            a=config_dict.get("a", 1.0),
            b=config_dict.get("b", 100.0),
            dimensions=config_dict.get("dimensions", 2),
            time_horizon=config_dict.get("time_horizon", 1),
            time_action_horizon=config_dict.get("time_action_horizon", 1),
            sum_horizon=config_dict.get("sum_horizon", False),
            sampler_seed=config_dict.get("sampler_seed", 1312),
        )


class RosenbrockRollout:
    """Rollout that evaluates the Rosenbrock cost over ``curobo-optim``."""

    def __init__(
        self,
        config: Optional[RosenbrockCfg] = None,
        use_cuda_graph: bool = False,
    ) -> None:
        if config is None:
            config = RosenbrockCfg(device_cfg=DeviceCfg())
        if not isinstance(config, RosenbrockCfg):
            raise value_error(
                "RosenbrockRollout.config",
                f"expected a RosenbrockCfg, got {type(config).__name__}",
            )
        self._use_cuda_graph = _bool(use_cuda_graph, "use_cuda_graph")
        self.start_state = None
        self.rollout_instance_name = None
        self.device_cfg = config.device_cfg
        if not isinstance(self.device_cfg, DeviceCfg):
            raise value_error(
                "RosenbrockCfg.device_cfg",
                f"expected a DeviceCfg, got {type(self.device_cfg).__name__}",
            )
        self.a = _finite_float(config.a, "RosenbrockCfg.a")
        self.b = _finite_float(config.b, "RosenbrockCfg.b")
        self.dimensions = _integer(config.dimensions, "RosenbrockCfg.dimensions", minimum=2)
        self.time_horizon = _integer(
            config.time_horizon, "RosenbrockCfg.time_horizon", minimum=1
        )
        self.time_action_horizon = _integer(
            config.time_action_horizon,
            "RosenbrockCfg.time_action_horizon",
            minimum=1,
        )
        self.sum_horizon = _bool(config.sum_horizon, "RosenbrockCfg.sum_horizon")
        self.sampler_seed = _integer(
            config.sampler_seed,
            "RosenbrockCfg.sampler_seed",
            minimum=0,
            maximum=(1 << 64) - 1,
        )
        self._batch_size = 1
        self._native = self._build_native()
        self.act_sample_gen = _DeterministicSampler(self)

    def _build_native(self) -> Any:
        return _native.RosenbrockRollout(
            self.a,
            self.b,
            self.dimensions,
            self.time_horizon,
            self.time_action_horizon,
            self.sampler_seed,
        )

    @property
    def action_dim(self) -> int:
        """Number of dimensions in one action."""
        return self.dimensions

    @property
    def action_bound_lows(self) -> np.ndarray:
        """Lower action bound per dimension as a float32 numpy array."""
        return np.ascontiguousarray(
            np.asarray(self._native.action_bound_lows(), dtype=np.float32),
            dtype=np.float32,
        )

    @property
    def action_bound_highs(self) -> np.ndarray:
        """Upper action bound per dimension as a float32 numpy array."""
        return np.ascontiguousarray(
            np.asarray(self._native.action_bound_highs(), dtype=np.float32),
            dtype=np.float32,
        )

    @property
    def action_bounds(self) -> np.ndarray:
        """Stacked ``[low, high]`` action bounds with shape ``(2, action_dim)``."""
        return np.ascontiguousarray(
            np.stack([self.action_bound_lows, self.action_bound_highs]),
            dtype=np.float32,
        )

    @property
    def horizon(self) -> int:
        """Time horizon of the rollout."""
        return self.time_horizon

    @property
    def action_horizon(self) -> int:
        """Number of action steps in one action sequence."""
        return self.time_action_horizon

    @property
    def state_bounds(self) -> Dict[str, List[float]]:
        """State bounds of the Python rollout matching T1 ``[-2.048, 2.048]``."""
        return {"position": [-2.048, 2.048]}

    @property
    def batch_size(self) -> int:
        """Batch dimension tracked by the rollout."""
        return self._batch_size

    @batch_size.setter
    def batch_size(self, batch_size: int) -> None:
        self.update_batch_size(batch_size)

    @property
    def dt(self) -> float:
        """Integration timestep."""
        return 1.0

    def _vector_array(self, x: Any, name: str) -> np.ndarray:
        array = as_numpy(x, name=name)
        if array.ndim < 1:
            raise value_error(
                name,
                f"expected trailing dimension {self.dimensions}, got scalar",
            )
        if array.shape[-1] != self.dimensions:
            raise value_error(
                name,
                f"expected trailing dimension {self.dimensions}, got shape "
                f"{tuple(array.shape)}",
            )
        if any(dim == 0 for dim in array.shape):
            raise value_error(name, f"expected non-empty shape, got {tuple(array.shape)}")
        return array

    def value(self, x: Any) -> Union[float, np.ndarray]:
        """Evaluate the Rosenbrock cost for one action or a batch of actions."""
        array = self._vector_array(x, "RosenbrockRollout.value")
        if array.ndim == 1:
            return float(self._native.value(array))
        rows = array.reshape(-1, self.dimensions)
        values = np.empty(rows.shape[0], dtype=np.float32)
        for index in range(rows.shape[0]):
            values[index] = self._native.value(np.ascontiguousarray(rows[index]))
        return np.ascontiguousarray(values.reshape(array.shape[:-1]), dtype=np.float32)

    def gradient(self, x: Any) -> np.ndarray:
        """Evaluate the analytic gradient for one action or a batch of actions."""
        array = self._vector_array(x, "RosenbrockRollout.gradient")
        if array.ndim == 1:
            return np.ascontiguousarray(self._native.gradient(array), dtype=np.float32)
        rows = array.reshape(-1, self.dimensions)
        gradients = np.empty((rows.shape[0], self.dimensions), dtype=np.float32)
        for index in range(rows.shape[0]):
            gradients[index] = self._native.gradient(np.ascontiguousarray(rows[index]))
        return np.ascontiguousarray(gradients.reshape(array.shape), dtype=np.float32)

    def value_and_gradient(
        self, x: Any
    ) -> Tuple[Union[float, np.ndarray], np.ndarray]:
        """Evaluate cost and analytic gradient for one action or a batch of actions."""
        array = self._vector_array(x, "RosenbrockRollout.value_and_gradient")
        if array.ndim == 1:
            value, gradient = self._native.value_and_gradient(array)
            return float(value), np.ascontiguousarray(gradient, dtype=np.float32)
        rows = array.reshape(-1, self.dimensions)
        values = np.empty(rows.shape[0], dtype=np.float32)
        gradients = np.empty((rows.shape[0], self.dimensions), dtype=np.float32)
        for index in range(rows.shape[0]):
            value, gradient = self._native.value_and_gradient(
                np.ascontiguousarray(rows[index])
            )
            values[index] = value
            gradients[index] = gradient
        return (
            np.ascontiguousarray(values.reshape(array.shape[:-1]), dtype=np.float32),
            np.ascontiguousarray(gradients.reshape(array.shape), dtype=np.float32),
        )

    def _position_array(self, value: Any, name: str) -> np.ndarray:
        array = as_numpy(value, name=name)
        if array.ndim != 3:
            raise value_error(
                name,
                f"expected shape (batch, horizon, {self.dimensions}), got "
                f"{tuple(array.shape)}",
            )
        batch, horizon, dimensions = array.shape
        if batch < 1 or horizon < 1:
            raise value_error(
                name,
                f"batch and horizon must be positive, got shape {tuple(array.shape)}",
            )
        if dimensions != self.dimensions:
            raise value_error(
                name,
                f"expected trailing dimension {self.dimensions}, got shape "
                f"{tuple(array.shape)}",
            )
        return array

    def _step_costs(self, positions: np.ndarray) -> np.ndarray:
        batch, steps, _ = positions.shape
        if steps == self.action_horizon and self.time_horizon == self.action_horizon:
            flat = np.ascontiguousarray(positions.reshape(-1), dtype=np.float32)
            costs = self._native.evaluate(flat)
            return np.ascontiguousarray(costs, dtype=np.float32)
        rows = positions.reshape(-1, self.dimensions)
        values = np.empty(rows.shape[0], dtype=np.float32)
        for index in range(rows.shape[0]):
            values[index] = self._native.value(np.ascontiguousarray(rows[index]))
        return np.ascontiguousarray(values.reshape(batch, steps), dtype=np.float32)

    def _costs_from_steps(self, step_costs: np.ndarray) -> _NumpyCostsAndConstraints:
        costs = _NumpyCostsAndConstraints()
        costs.costs.add(
            np.ascontiguousarray(step_costs[..., None], dtype=np.float32),
            "rosenbrock",
        )
        return costs

    def evaluate_action(self, act_seq: Any, **kwargs: Any) -> _NumpyRolloutResult:
        """Evaluate an action sequence of shape ``(batch, action_horizon, action_dim)``."""
        actions = self._position_array(act_seq, "RosenbrockRollout.evaluate_action.act_seq")
        batch_size = int(actions.shape[0])
        if batch_size != self._batch_size:
            self.update_batch_size(batch_size)
        step_costs = self._step_costs(actions)
        state = JointState.from_position(actions.copy())
        return _NumpyRolloutResult(
            actions=actions.copy(),
            state=state,
            costs_and_constraints=self._costs_from_steps(step_costs),
        )

    def compute_metrics_from_state(self, state: Any, **kwargs: Any) -> _NumpyRolloutMetrics:
        """Evaluate costs and metrics for a state with ``(batch, horizon, action_dim)`` position."""
        position = getattr(state, "position", None)
        if position is None:
            raise value_error(
                "RosenbrockRollout.compute_metrics_from_state.state",
                "expected an object with a position attribute",
            )
        positions = self._position_array(
            position, "RosenbrockRollout.compute_metrics_from_state.state.position"
        )
        step_costs = self._step_costs(positions)
        costs = self._costs_from_steps(step_costs)
        return _NumpyRolloutMetrics(
            costs_and_constraints=costs,
            state=state,
            feasible=costs.get_feasible(),
            convergence=step_costs,
        )

    def compute_metrics_from_action(
        self, act_seq: Any, **kwargs: Any
    ) -> _NumpyRolloutMetrics:
        """Evaluate ``(batch, action_horizon, action_dim)`` actions into metrics."""
        actions = self._position_array(
            act_seq, "RosenbrockRollout.compute_metrics_from_action.act_seq"
        )
        self.update_batch_size(int(actions.shape[0]))
        state = JointState.from_position(actions.copy())
        metrics = self.compute_metrics_from_state(state, **kwargs)
        metrics.actions = actions.copy()
        return metrics

    def update_params(
        self,
        a: Optional[float] = None,
        b: Optional[float] = None,
        **kwargs: Any,
    ) -> bool:
        """Update the ``a`` and/or ``b`` Rosenbrock parameters."""
        new_a = self.a if a is None else _finite_float(a, "RosenbrockRollout.update_params.a")
        new_b = self.b if b is None else _finite_float(b, "RosenbrockRollout.update_params.b")
        native = _native.RosenbrockRollout(
            new_a,
            new_b,
            self.dimensions,
            self.time_horizon,
            self.time_action_horizon,
            self.sampler_seed,
        )
        self.a = new_a
        self.b = new_b
        self._native = native
        return True

    def update_batch_size(self, batch_size: int) -> None:
        """Set the batch dimension of the rollout."""
        self._batch_size = _integer(batch_size, "batch_size", minimum=1)

    def update_dt(self, dt: Any, **kwargs: Any) -> bool:
        """Accept a timestep update; the Rosenbrock rollout keeps ``dt == 1.0``."""
        return True

    def reset(self, reset_problem_ids: Any = None, **kwargs: Any) -> bool:
        """Reset rollout state; the analytic rollout is stateless."""
        return True

    def reset_shape(self) -> bool:
        """Reset cached shapes; the analytic rollout is stateless."""
        return True

    def reset_seed(self) -> None:
        """Reset the deterministic sampler."""
        self.act_sample_gen.reset()

    def reset_cuda_graph(self) -> bool:
        """Reset graph state; numpy stage-1 evaluation has no graph capture."""
        return self.reset_shape()

    def sample_random_actions(self, n: int = 0, bounded: bool = True) -> np.ndarray:
        """Draw ``n`` deterministic actions of shape ``(n, action_dim)``."""
        return self.act_sample_gen.get_samples(n, bounded=bounded)

    def get_initial_action(
        self,
        use_random: bool = True,
        use_zero: bool = False,
        **kwargs: Any,
    ) -> np.ndarray:
        """Return initial actions of shape ``(batch_size, action_horizon, action_dim)``."""
        use_random_flag = _bool(use_random, "RosenbrockRollout.get_initial_action.use_random")
        use_zero_flag = _bool(use_zero, "RosenbrockRollout.get_initial_action.use_zero")
        num_samples = self.batch_size if self.batch_size is not None else 1
        init_action: Optional[np.ndarray] = None
        if use_random_flag:
            raw = np.asarray(self._native.initial_action(num_samples), dtype=np.float32)
            init_action = raw.reshape(
                num_samples, self.action_horizon, self.action_dim
            )
        elif use_zero_flag:
            init_action = np.zeros(
                (num_samples, self.action_horizon, self.action_dim),
                dtype=np.float32,
            )
        if init_action is None:
            raise value_error(
                "RosenbrockRollout.get_initial_action",
                "get_init_action_seq is not implemented",
            )
        return np.ascontiguousarray(init_action, dtype=np.float32)

    def get_all_cost_components(self) -> Dict[str, Any]:
        """Return the cost-component map; the Rosenbrock rollout has no components."""
        return {}
