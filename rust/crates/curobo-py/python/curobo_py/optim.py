# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sampling and gradient optimizers backed by ``curobo-optim``.

``MPPICfg``/``MPPI``, ``EvolutionStrategiesCfg``/``EvolutionStrategies``,
``LBFGSOptCfg``/``LBFGSOpt`` and ``MultiStageOptimizer`` keep the cuRobo
public signatures, dataclass fields and defaults while running on the Rust
``curobo-optim`` core without torch, warp or CUDA.

Rollout seam (IS-10)
--------------------

Optimizers accept two supported rollout kinds:

* ``curobo_py.rollout.RosenbrockRollout`` (the Rosenbrock template), whose
  analytic value/gradient and action layout are bridged to the native
  ``curobo-optim`` Rosenbrock rollout; and
* any object implementing the **numpy Rollout protocol**:

  - ``action_dim``, ``action_horizon`` and ``horizon`` (optional, defaults to
    ``action_horizon``; particle optimizers require both horizons to match);
  - ``action_bound_lows`` and ``action_bound_highs`` as 1-D float arrays of
    length ``action_dim``;
  - ``evaluate_action(act_seq)`` taking a float32
    ``(batch, action_horizon, action_dim)`` array and returning either a
    ``(batch, horizon)`` cost array or a numpy result exposing
    ``costs_and_constraints.get_sum_cost_and_constraint(sum_horizon=False)``;
  - optionally ``value_and_gradient(x)`` for L-BFGS (the gradient falls back to
    finite differences over ``value``/``evaluate_action`` when absent);
  - optionally ``get_initial_action()`` (after ``update_batch_size(batch)``) or
    ``sample_random_actions(n=..., bounded=True)`` for the initial mean.

Any other object (including cuRobo's torch-based ``Rollout`` implementations)
is a custom Python Rollout object and is rejected with
``NotImplementedError`` instead of a silent fallback.

Config fields that the stage-1 Rust core cannot honor reject a non-default
value with ``NotImplementedError`` and are covered by probes in
``tests/api_contract_registry.json``; invalid values raise ``ValueError``.
``store_debug``, ``step_scale != 1.0``, custom ``sample_params``, ``alpha``,
``sample_per_problem=False``, ``random_mean=True``, ``store_rollouts=True``
and ``use_coo_sparse=False`` are examples of rejected config fields.
``solver_type``/``solver_name`` are metadata (``solver_name`` feeds
``solver_names`` and ``update_solver_params``), and ``sync_cuda_time`` plus the
L-BFGS CUDA-kernel switches are documented CPU-path no-ops.
"""

from __future__ import annotations

import copy
import enum
import math
import time
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import _native
from ._compat import as_numpy, is_torch_tensor
from ._errors import not_implemented_error, value_error
from .types import DeviceCfg

__all__ = [
    "EvolutionStrategies",
    "EvolutionStrategiesCfg",
    "LBFGSOpt",
    "LBFGSOptCfg",
    "MPPI",
    "MPPICfg",
    "MultiStageOptimizer",
    "ScipyOpt",
    "ScipyOptCfg",
    "TorchOpt",
    "TorchOptCfg",
]

_U64_MAX = (1 << 64) - 1


# ---------------------------------------------------------------------------
# Internal enums matching the cuRobo optim configuration values
# ---------------------------------------------------------------------------


class SampleMode(enum.Enum):
    """Output action selection mode of a particle optimizer."""

    MEAN = "MEAN"
    BEST = "BEST"
    SAMPLE = "SAMPLE"


class BaseActionType(enum.Enum):
    """Fill strategy for the time steps exposed by an MPC shift."""

    REPEAT = "REPEAT"
    NULL = "NULL"
    RANDOM = "RANDOM"


class SquashType(enum.Enum):
    """Action transform applied between the Gaussian and the rollout bounds."""

    CLAMP = 0
    CLAMP_RESCALE = 1
    TANH = 2
    IDENTITY = 3


class CovType(enum.Enum):
    """Covariance parameterization of the sampling distribution."""

    SIGMA_I = "SIGMA_I"
    DIAG_A = "DIAG_A"


class LineSearchType(enum.Enum):
    """Acceptance rule of the L-BFGS line search probe fan."""

    GREEDY = "greedy"
    ARMIJO = "armijo"
    WOLFE = "wolfe"
    STRONG_WOLFE = "strong_wolfe"
    APPROX_WOLFE = "approx_wolfe"
    APPROX_STRONG_WOLFE = "approx_strong_wolfe"


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _bool_field(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise value_error(name, f"expected a bool, got {type(value).__name__} ({value!r})")
    return value


def _int_field(
    value: Any,
    name: str,
    *,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise value_error(name, f"expected an integer, got {type(value).__name__} ({value!r})")
    number = int(value)
    if minimum is not None and number < minimum:
        raise value_error(name, f"must be at least {minimum}, got {value!r}")
    if maximum is not None and number > maximum:
        raise value_error(name, f"must be at most {maximum}, got {value!r}")
    return number


def _float_field(
    value: Any,
    name: str,
    *,
    minimum: Optional[float] = None,
    exclusive_minimum: bool = False,
    maximum: Optional[float] = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise value_error(name, f"expected a finite number, got {type(value).__name__} ({value!r})")
    number = float(value)
    if not math.isfinite(number):
        raise value_error(name, f"expected a finite number, got {value!r}")
    if minimum is not None:
        if exclusive_minimum and not number > minimum:
            raise value_error(name, f"must be greater than {minimum}, got {value!r}")
        if not exclusive_minimum and number < minimum:
            raise value_error(name, f"must be at least {minimum}, got {value!r}")
    if maximum is not None and number > maximum:
        raise value_error(name, f"must be at most {maximum}, got {value!r}")
    return number


def _non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise value_error(name, f"expected a non-empty string, got {value!r}")
    return value


def _unsupported(config_name: str, field_name: str, reason: str) -> None:
    raise not_implemented_error(
        f"{config_name}.{field_name}",
        f"{reason}; stage 1 maps only the Python default value of this field "
        "(see tests/api_contract_registry.json)",
    )


def _convert_sample_mode(value: Any, name: str) -> SampleMode:
    if isinstance(value, SampleMode):
        return value
    if isinstance(value, str):
        text = value.strip().upper()
        for member in SampleMode:
            if text == member.name:
                return member
    raise value_error(
        name,
        f"unknown sample mode {value!r}; expected one of {[m.name for m in SampleMode]}",
    )


def _convert_base_action(value: Any, name: str) -> BaseActionType:
    if isinstance(value, BaseActionType):
        return value
    if isinstance(value, str):
        text = value.strip().upper()
        for member in BaseActionType:
            if text == member.name:
                return member
    raise value_error(
        name,
        f"unknown base action {value!r}; expected one of {[m.name for m in BaseActionType]}",
    )


def _convert_squash_fn(value: Any, name: str) -> SquashType:
    if isinstance(value, SquashType):
        return value
    if isinstance(value, str):
        text = value.strip().upper()
        for member in SquashType:
            if text == member.name:
                return member
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        for member in SquashType:
            if int(value) == int(member.value):
                return member
    raise value_error(
        name,
        f"unknown squash function {value!r}; expected one of {[m.name for m in SquashType]}",
    )


def _convert_cov_type(value: Any, name: str) -> CovType:
    if isinstance(value, CovType):
        return value
    if isinstance(value, str):
        text = value.strip().upper()
        for member in CovType:
            if text == member.name:
                return member
    raise value_error(
        name,
        f"unknown covariance type {value!r}; expected one of {[m.name for m in CovType]}",
    )


def _convert_line_search_type(value: Any, name: str) -> LineSearchType:
    if isinstance(value, LineSearchType):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        for member in LineSearchType:
            if text == member.value or text == member.name.lower():
                return member
    raise value_error(
        name,
        f"unknown line search type {value!r}; expected one of {[m.value for m in LineSearchType]}",
    )


# ---------------------------------------------------------------------------
# Numpy Rollout protocol bridge (IS-10)
# ---------------------------------------------------------------------------


def _extract_step_costs(result: Any, batch: int, horizon: int) -> np.ndarray:
    """Return finite ``(batch, horizon)`` per-step costs from a rollout result."""
    if is_torch_tensor(result):
        raise not_implemented_error(
            "rollout.evaluate_action",
            "custom Python Rollout objects returning torch tensors are not supported; "
            "return numpy arrays or a numpy costs_and_constraints result",
        )
    if isinstance(result, np.ndarray):
        array = np.asarray(result, dtype=np.float32)
    else:
        summed: Any = None
        costs_and_constraints = getattr(result, "costs_and_constraints", None)
        if costs_and_constraints is not None:
            getter = getattr(costs_and_constraints, "get_sum_cost_and_constraint", None)
            if callable(getter):
                summed = getter(sum_horizon=False)
            elif callable(getattr(costs_and_constraints, "get_sum_cost", None)):
                summed = costs_and_constraints.get_sum_cost(sum_horizon=False)
        if summed is None:
            summed = getattr(result, "costs", None)
        if summed is None:
            raise value_error(
                "rollout.evaluate_action",
                "expected a numpy cost array or a result exposing "
                "costs_and_constraints.get_sum_cost_and_constraint(sum_horizon=False)",
            )
        if is_torch_tensor(summed):
            raise not_implemented_error(
                "rollout.evaluate_action",
                "custom Python Rollout objects returning torch tensors are not supported; "
                "return numpy cost arrays",
            )
        array = np.asarray(summed, dtype=np.float32)
    total = batch * horizon
    if array.ndim == 0:
        if total != 1:
            raise value_error(
                "rollout.evaluate_action",
                f"scalar cost only matches batch=horizon=1, got batch={batch} horizon={horizon}",
            )
        array = array.reshape(batch, horizon)
    elif array.ndim == 1:
        if array.size == total:
            array = array.reshape(batch, horizon)
        elif array.size == batch and horizon == 1:
            array = array.reshape(batch, 1)
        else:
            raise value_error(
                "rollout.evaluate_action",
                f"expected {total} costs, got shape {tuple(array.shape)}",
            )
    elif array.ndim == 2:
        if array.shape != (batch, horizon):
            raise value_error(
                "rollout.evaluate_action",
                f"expected cost shape {(batch, horizon)}, got {tuple(array.shape)}",
            )
    elif array.size == total:
        array = array.reshape(batch, horizon)
    else:
        raise value_error(
            "rollout.evaluate_action",
            f"expected {total} costs, got shape {tuple(array.shape)}",
        )
    if not bool(np.isfinite(array).all()):
        raise value_error("rollout.evaluate_action", "costs contain a non-finite value")
    return np.ascontiguousarray(array, dtype=np.float32)


def _split_value_and_gradient(
    outcome: Any, action_horizon: int, action_dim: int
) -> Tuple[float, np.ndarray]:
    if not isinstance(outcome, (tuple, list)) or len(outcome) != 2:
        raise value_error(
            "rollout.value_and_gradient",
            f"expected a (value, gradient) pair, got {type(outcome).__name__}",
        )
    raw_value, raw_gradient = outcome
    if is_torch_tensor(raw_value) or is_torch_tensor(raw_gradient):
        raise not_implemented_error(
            "rollout.value_and_gradient",
            "custom Python Rollout objects returning torch tensors are not supported; "
            "return numpy arrays",
        )
    value = np.asarray(raw_value, dtype=np.float32)
    gradient = np.asarray(raw_gradient, dtype=np.float32)
    if gradient.size != action_horizon * action_dim:
        raise value_error(
            "rollout.value_and_gradient",
            f"expected gradient of {action_horizon * action_dim} values, "
            f"got shape {tuple(gradient.shape)}",
        )
    gradient = gradient.reshape(action_horizon, action_dim)
    if value.ndim == 0:
        cost = float(value)
    elif value.size == action_horizon:
        cost = float(np.sum(value, dtype=np.float32))
    elif value.size == 1:
        cost = float(value.reshape(-1)[0])
    else:
        raise value_error(
            "rollout.value_and_gradient",
            f"unexpected value shape {tuple(value.shape)}",
        )
    if not math.isfinite(cost) or not bool(np.isfinite(gradient).all()):
        raise value_error("rollout.value_and_gradient", "contains a non-finite value")
    return cost, gradient


class _RolloutBridge:
    """Numpy-protocol view passed to the native optimizer handles."""

    def __init__(
        self,
        rollout: Any,
        action_dim: int,
        action_horizon: int,
        horizon: int,
        lows: np.ndarray,
        highs: np.ndarray,
    ) -> None:
        self.rollout = rollout
        self._dims = (int(action_dim), int(action_horizon), int(horizon))
        self._lows = lows
        self._highs = highs

    def _native_dims(self) -> Tuple[int, int, int]:
        return self._dims

    def _native_bounds(self) -> Tuple[List[float], List[float]]:
        return (self._lows.tolist(), self._highs.tolist())

    def _native_initial_action(self, batch: int) -> List[float]:
        action_dim, action_horizon, _ = self._dims
        plane = action_horizon * action_dim
        count = _int_field(batch, "rollout initial action batch", minimum=1)
        update = getattr(self.rollout, "update_batch_size", None)
        if callable(update):
            update(count)
        getter = getattr(self.rollout, "get_initial_action", None)
        if callable(getter):
            array = np.asarray(getter(), dtype=np.float32)
            if array.size == count * plane:
                return np.ascontiguousarray(array.reshape(-1), dtype=np.float32).tolist()
            if array.size == plane:
                tiled = np.tile(array.reshape(-1), count)
                return np.ascontiguousarray(tiled, dtype=np.float32).tolist()
            raise value_error(
                "rollout.get_initial_action",
                f"expected {count * plane} or {plane} values, got shape {tuple(array.shape)}",
            )
        sampler = getattr(self.rollout, "sample_random_actions", None)
        if callable(sampler):
            array = np.asarray(sampler(n=count * action_horizon, bounded=True), dtype=np.float32)
            if array.size == count * plane:
                return np.ascontiguousarray(array.reshape(-1), dtype=np.float32).tolist()
            raise value_error(
                "rollout.sample_random_actions",
                f"expected {count * plane} values, got shape {tuple(array.shape)}",
            )
        return np.zeros(count * plane, dtype=np.float32).tolist()

    def _native_evaluate(self, actions: np.ndarray) -> List[float]:
        action_dim, action_horizon, horizon = self._dims
        plane = action_horizon * action_dim
        array = np.asarray(actions, dtype=np.float32)
        if array.ndim != 1 or array.size == 0 or array.size % plane != 0:
            raise value_error(
                "rollout.evaluate_action",
                f"expected a flat multiple of {plane} values, got shape {tuple(array.shape)}",
            )
        batch = array.size // plane
        act_seq = np.ascontiguousarray(
            array.reshape(batch, action_horizon, action_dim), dtype=np.float32
        )
        costs = _extract_step_costs(self.rollout.evaluate_action(act_seq), batch, horizon)
        return np.ascontiguousarray(costs.reshape(-1), dtype=np.float32).tolist()

    def _rows_total_cost(self, rows: np.ndarray) -> float:
        action_dim, action_horizon, horizon = self._dims
        value_fn = getattr(self.rollout, "value", None)
        if callable(value_fn):
            total = 0.0
            for step in range(action_horizon):
                total += float(value_fn(np.ascontiguousarray(rows[step])))
            return total
        acts = np.ascontiguousarray(rows.reshape(1, action_horizon, action_dim), dtype=np.float32)
        costs = _extract_step_costs(self.rollout.evaluate_action(acts), 1, horizon)
        return float(np.sum(costs, dtype=np.float32))

    def _native_value_and_gradient(self, position: np.ndarray) -> Tuple[float, List[float]]:
        action_dim, action_horizon, _ = self._dims
        array = np.asarray(position, dtype=np.float32)
        if array.ndim != 1 or array.size != action_horizon * action_dim:
            raise value_error(
                "rollout.value_and_gradient",
                f"expected {action_horizon * action_dim} values, got shape {tuple(array.shape)}",
            )
        rows = np.ascontiguousarray(array.reshape(action_horizon, action_dim), dtype=np.float32)
        value_and_gradient = getattr(self.rollout, "value_and_gradient", None)
        if callable(value_and_gradient):
            try:
                outcome = value_and_gradient(rows)
            except TypeError:
                outcome = value_and_gradient(np.ascontiguousarray(array))
            cost, gradient = _split_value_and_gradient(outcome, action_horizon, action_dim)
            return cost, np.ascontiguousarray(gradient.reshape(-1), dtype=np.float32).tolist()
        value_fn = getattr(self.rollout, "value", None)
        gradient_fn = getattr(self.rollout, "gradient", None)
        if callable(value_fn) and callable(gradient_fn):
            total = 0.0
            gradients = np.zeros((action_horizon, action_dim), dtype=np.float32)
            for step in range(action_horizon):
                row = np.ascontiguousarray(rows[step])
                total += float(value_fn(row))
                gradient = np.asarray(gradient_fn(row), dtype=np.float32)
                if gradient.size != action_dim:
                    raise value_error(
                        "rollout.gradient",
                        f"expected {action_dim} values, got shape {tuple(gradient.shape)}",
                    )
                gradients[step] = gradient.reshape(action_dim)
            return total, np.ascontiguousarray(gradients.reshape(-1), dtype=np.float32).tolist()
        # Central finite differences over value() or evaluate_action().
        step_size = np.float32(1.0e-3)
        base_cost = self._rows_total_cost(rows)
        gradient = np.zeros((action_horizon, action_dim), dtype=np.float32)
        for step in range(action_horizon):
            for axis in range(action_dim):
                plus = rows.copy()
                plus[step, axis] += step_size
                minus = rows.copy()
                minus[step, axis] -= step_size
                gradient[step, axis] = (self._rows_total_cost(plus) - self._rows_total_cost(minus)) / (
                    2.0 * float(step_size)
                )
        return base_cost, np.ascontiguousarray(gradient.reshape(-1), dtype=np.float32).tolist()


@dataclass(frozen=True)
class _ResolvedRollout:
    """Validated rollout description used to construct native handles."""

    rollout: Any
    action_dim: int
    action_horizon: int
    horizon: int
    lows: np.ndarray
    highs: np.ndarray
    rosenbrock: Optional[Tuple[float, float, int, int, int, int]] = None
    bridge: Optional[_RolloutBridge] = None


def _is_rosenbrock_template(rollout: Any) -> bool:
    if type(rollout).__name__ != "RosenbrockRollout":
        return False
    return all(
        hasattr(rollout, attribute)
        for attribute in (
            "a",
            "b",
            "dimensions",
            "time_horizon",
            "time_action_horizon",
            "sampler_seed",
        )
    )


def _resolve_rollout(rollout: Any) -> _ResolvedRollout:
    """Validate one rollout object against the supported IS-10 seams."""
    if rollout is None:
        raise not_implemented_error(
            "optim rollout",
            "rollout is None; expected a numpy Rollout protocol object or RosenbrockRollout",
        )
    if _is_rosenbrock_template(rollout):
        try:
            a = _float_field(getattr(rollout, "a"), "RosenbrockRollout.a")
            b = _float_field(getattr(rollout, "b"), "RosenbrockRollout.b")
            dimensions = _int_field(
                getattr(rollout, "dimensions"), "RosenbrockRollout.dimensions", minimum=2
            )
            time_horizon = _int_field(
                getattr(rollout, "time_horizon"), "RosenbrockRollout.time_horizon", minimum=1
            )
            time_action_horizon = _int_field(
                getattr(rollout, "time_action_horizon"),
                "RosenbrockRollout.time_action_horizon",
                minimum=1,
            )
            sampler_seed = _int_field(
                getattr(rollout, "sampler_seed"),
                "RosenbrockRollout.sampler_seed",
                minimum=0,
                maximum=_U64_MAX,
            )
            raw_lows = rollout.action_bound_lows
            raw_highs = rollout.action_bound_highs
        except Exception as error:  # noqa: BLE001
            raise not_implemented_error(
                "optim rollout",
                f"RosenbrockRollout template is incomplete: {error}",
            ) from error
        lows = np.ascontiguousarray(np.asarray(raw_lows, dtype=np.float32))
        highs = np.ascontiguousarray(np.asarray(raw_highs, dtype=np.float32))
        if lows.shape != (dimensions,) or highs.shape != (dimensions,):
            raise value_error(
                "RosenbrockRollout bounds",
                f"expected bounds of shape ({dimensions},), got "
                f"{tuple(lows.shape)} and {tuple(highs.shape)}",
            )
        return _ResolvedRollout(
            rollout=rollout,
            action_dim=dimensions,
            action_horizon=time_action_horizon,
            horizon=time_horizon,
            lows=lows,
            highs=highs,
            rosenbrock=(a, b, dimensions, time_horizon, time_action_horizon, sampler_seed),
        )
    try:
        action_dim = _int_field(getattr(rollout, "action_dim"), "rollout.action_dim", minimum=1)
        action_horizon = _int_field(
            getattr(rollout, "action_horizon"), "rollout.action_horizon", minimum=1
        )
        horizon = _int_field(
            getattr(rollout, "horizon", action_horizon), "rollout.horizon", minimum=1
        )
        evaluate_action = getattr(rollout, "evaluate_action")
        raw_lows = rollout.action_bound_lows
        raw_highs = rollout.action_bound_highs
    except Exception as error:  # noqa: BLE001
        raise not_implemented_error(
            "optim rollout",
            f"custom Python Rollout object {type(rollout).__module__}."
            f"{type(rollout).__name__} does not implement the numpy Rollout protocol or the "
            f"RosenbrockRollout template: {error}",
        ) from error
    if not callable(evaluate_action):
        raise not_implemented_error(
            "optim rollout",
            f"custom Python Rollout object {type(rollout).__name__} has a non-callable "
            "evaluate_action; expected the numpy Rollout protocol or RosenbrockRollout",
        )
    if is_torch_tensor(raw_lows) or is_torch_tensor(raw_highs):
        raise not_implemented_error(
            "optim rollout",
            "custom Python Rollout objects backed by torch tensors are not supported; "
            "implement the numpy Rollout protocol with numpy action bounds",
        )
    lows = as_numpy(raw_lows, name="rollout.action_bound_lows")
    highs = as_numpy(raw_highs, name="rollout.action_bound_highs")
    if lows.shape != (action_dim,) or highs.shape != (action_dim,):
        raise value_error(
            "rollout action bounds",
            f"expected shape ({action_dim},), got {tuple(lows.shape)} and {tuple(highs.shape)}",
        )
    if np.any(lows > highs):
        raise value_error(
            "rollout action bounds",
            "lower action bounds must be less than or equal to upper bounds",
        )
    bridge = _RolloutBridge(rollout, action_dim, action_horizon, horizon, lows, highs)
    return _ResolvedRollout(
        rollout=rollout,
        action_dim=action_dim,
        action_horizon=action_horizon,
        horizon=horizon,
        lows=lows,
        highs=highs,
        bridge=bridge,
    )


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MPPICfg:
    """Flat configuration for the MPPI optimizer."""

    #: Number of sample-evaluate-update cycles.
    num_iters: int = 100
    #: Optimizer type tag (metadata).
    solver_type: str = "mppi"
    #: Optimizer name used by ``solver_names`` and ``update_solver_params``.
    solver_name: str = "mppi"
    #: Device and dtype configuration.
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    #: Debug trace capture; only False is mapped in stage 1.
    store_debug: bool = False
    #: Optional debug metadata.
    debug_info: Any = None
    #: Number of independent problems in one solve.
    num_problems: int = 1
    #: Particles per problem; None selects the stage-1 minimum of 1.
    num_particles: Optional[int] = None
    #: CUDA timing sync flag; accepted CPU-path no-op.
    sync_cuda_time: bool = True
    #: COO sparse kernel toggle; only True is mapped in stage 1.
    use_coo_sparse: bool = True
    #: Action-bound step scale; only 1.0 is mapped in stage 1.
    step_scale: float = 1.0
    #: Sample-evaluate-update cycles per outer round.
    inner_iters: int = 1
    #: Rollout instance count validated against ``len(rollout_list)``.
    _num_rollout_instances: int = 1
    #: Per-step cost discount.
    gamma: float = 1.0
    #: Output action selection mode.
    sample_mode: SampleMode = SampleMode.MEAN
    #: Seed of the deterministic sample stream.
    seed: int = 0
    #: Top-trajectory rollout storage; only False is mapped in stage 1.
    store_rollouts: bool = False
    #: Fraction of particles reserved for zero and negated-mean actions.
    null_act_frac: float = 0.0
    #: Optional initial distribution mean.
    init_mean: Optional[Any] = None
    #: Initial variance shared by every action dimension.
    init_cov: float = 0.5
    #: Action fill strategy used by ``shift``.
    base_action: BaseActionType = BaseActionType.REPEAT
    #: Blend factor of the distribution mean update.
    step_size_mean: float = 0.9
    #: Blend factor of the covariance update.
    step_size_cov: float = 0.1
    #: Action transform between the Gaussian and the rollout bounds.
    squash_fn: SquashType = SquashType.CLAMP
    #: Covariance parameterization.
    cov_type: CovType = CovType.DIAG_A
    #: Custom particle sampler configuration; None is the only mapped value.
    sample_params: Optional[Any] = None
    #: Update the covariance together with the mean.
    update_cov: bool = True
    #: Random-mean resampling; only False is mapped in stage 1.
    random_mean: bool = False
    #: Softmax temperature of the MPPI weighting.
    beta: float = 0.1
    #: Control-cost tradeoff; only 1.0 is mapped in stage 1.
    alpha: float = 1.0
    #: Covariance floor added after each update.
    kappa: float = 0.01
    #: Sample independently per problem; only True is mapped in stage 1.
    sample_per_problem: bool = True

    def __post_init__(self) -> None:
        cls = type(self).__name__
        self.num_iters = _int_field(self.num_iters, f"{cls}.num_iters", minimum=1)
        self.solver_type = _non_empty_str(self.solver_type, f"{cls}.solver_type")
        self.solver_name = _non_empty_str(self.solver_name, f"{cls}.solver_name")
        if not isinstance(self.device_cfg, DeviceCfg):
            raise value_error(
                f"{cls}.device_cfg",
                f"expected DeviceCfg, got {type(self.device_cfg).__name__}",
            )
        self.store_debug = _bool_field(self.store_debug, f"{cls}.store_debug")
        if self.store_debug:
            _unsupported(cls, "store_debug", "no debug trace recorder in the stage-1 particle core")
        self.num_problems = _int_field(self.num_problems, f"{cls}.num_problems", minimum=1)
        if self.num_particles is None:
            self.num_particles = 1
        else:
            self.num_particles = _int_field(
                self.num_particles, f"{cls}.num_particles", minimum=1
            )
        self.sync_cuda_time = _bool_field(self.sync_cuda_time, f"{cls}.sync_cuda_time")
        self.use_coo_sparse = _bool_field(self.use_coo_sparse, f"{cls}.use_coo_sparse")
        if not self.use_coo_sparse:
            _unsupported(cls, "use_coo_sparse", "no sparse COO kernel path in the Rust particle core")
        self.step_scale = _float_field(
            self.step_scale, f"{cls}.step_scale", minimum=0.0, exclusive_minimum=True
        )
        if self.step_scale != 1.0:
            _unsupported(
                cls,
                "step_scale",
                "the Rust particle bounds pin step_scale to 1.0",
            )
        self.inner_iters = _int_field(self.inner_iters, f"{cls}.inner_iters", minimum=1)
        self._num_rollout_instances = _int_field(
            self._num_rollout_instances, f"{cls}._num_rollout_instances", minimum=1
        )
        self.gamma = _float_field(
            self.gamma, f"{cls}.gamma", minimum=0.0, exclusive_minimum=True
        )
        self.sample_mode = _convert_sample_mode(self.sample_mode, f"{cls}.sample_mode")
        self.seed = _int_field(self.seed, f"{cls}.seed", minimum=0, maximum=_U64_MAX)
        self.store_rollouts = _bool_field(self.store_rollouts, f"{cls}.store_rollouts")
        if self.store_rollouts:
            _unsupported(
                cls,
                "store_rollouts",
                "top-trajectory rollout storage requires visual trajectory state",
            )
        self.null_act_frac = _float_field(
            self.null_act_frac, f"{cls}.null_act_frac", minimum=0.0, maximum=1.0
        )
        if self.init_mean is not None:
            self.init_mean = np.ascontiguousarray(
                as_numpy(self.init_mean, name=f"{cls}.init_mean"), dtype=np.float32
            )
        self.init_cov = _float_field(
            self.init_cov, f"{cls}.init_cov", minimum=0.0, exclusive_minimum=True
        )
        self.base_action = _convert_base_action(self.base_action, f"{cls}.base_action")
        self.step_size_mean = _float_field(
            self.step_size_mean, f"{cls}.step_size_mean", minimum=0.0, maximum=1.0
        )
        self.step_size_cov = _float_field(
            self.step_size_cov, f"{cls}.step_size_cov", minimum=0.0, maximum=1.0
        )
        self.squash_fn = _convert_squash_fn(self.squash_fn, f"{cls}.squash_fn")
        self.cov_type = _convert_cov_type(self.cov_type, f"{cls}.cov_type")
        if self.sample_params is not None:
            _unsupported(
                cls,
                "sample_params",
                "custom particle sampler settings (Halton, filter coefficients) are not mapped; "
                "the Rust sampler is a deterministic hash stream",
            )
        self.update_cov = _bool_field(self.update_cov, f"{cls}.update_cov")
        self.random_mean = _bool_field(self.random_mean, f"{cls}.random_mean")
        if self.random_mean:
            _unsupported(cls, "random_mean", "random-mean resampling is not mapped in the Rust particle core")
        self.beta = _float_field(
            self.beta, f"{cls}.beta", minimum=0.0, exclusive_minimum=True
        )
        self.alpha = _float_field(
            self.alpha, f"{cls}.alpha", minimum=0.0, exclusive_minimum=True
        )
        if self.alpha != 1.0:
            _unsupported(cls, "alpha", "the control-cost tradeoff alpha is not mapped in the Rust MPPI update")
        self.kappa = _float_field(self.kappa, f"{cls}.kappa", minimum=0.0)
        self.sample_per_problem = _bool_field(
            self.sample_per_problem, f"{cls}.sample_per_problem"
        )
        if not self.sample_per_problem:
            _unsupported(
                cls,
                "sample_per_problem",
                "shared-across-problem sampling is not mapped; the Rust sampler samples per problem",
            )

    @property
    def num_rollout_instances(self) -> int:
        """Number of rollout instances the optimizer construction expects."""
        return self._num_rollout_instances

    @property
    def outer_iters(self) -> int:
        """Number of outer optimization rounds."""
        return math.ceil(self.num_iters / self.inner_iters)

    @classmethod
    def create_data_dict(
        cls, data_dict: Dict[str, Any], device_cfg: DeviceCfg = DeviceCfg(), child_dict: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Build a config dict filtered to the dataclass fields."""
        if not isinstance(data_dict, dict):
            raise value_error(
                f"{cls.__name__}.create_data_dict",
                f"data_dict must be a dict, got {type(data_dict).__name__}",
            )
        if child_dict is None:
            child_dict = copy.deepcopy(data_dict)
        child_dict["device_cfg"] = device_cfg
        if "num_particles" not in child_dict:
            child_dict["num_particles"] = None
        field_names = {item.name for item in fields(cls)}
        for key in [key for key in child_dict if key not in field_names]:
            child_dict.pop(key)
        return child_dict

    def update_niters(self, niters: int) -> None:
        """Replace the total iteration budget."""
        self.num_iters = _int_field(
            niters, f"{type(self).__name__}.update_niters", minimum=1
        )


@dataclass
class EvolutionStrategiesCfg(MPPICfg):
    """Evolution Strategies configuration: MPPI fields plus ``learning_rate``."""

    #: Step size of the natural-gradient mean update.
    learning_rate: float = 0.1

    def __post_init__(self) -> None:
        super().__post_init__()
        self.learning_rate = _float_field(
            self.learning_rate,
            f"{type(self).__name__}.learning_rate",
            minimum=0.0,
        )


@dataclass
class LBFGSOptCfg:
    """Flat configuration for the L-BFGS optimizer."""

    #: Total iteration budget.
    num_iters: int = 100
    #: Optimizer type tag (metadata).
    solver_type: str = "lbfgs"
    #: Optimizer name used by ``solver_names`` and ``update_solver_params``.
    solver_name: str = "lbfgs"
    #: Device and dtype configuration.
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    #: Debug trace capture; only False is mapped in stage 1.
    store_debug: bool = False
    #: Optional debug metadata.
    debug_info: Any = None
    #: Number of independent problems in one solve.
    num_problems: int = 1
    #: Line-search probe count; None selects ``len(line_search_scale)``.
    num_particles: Optional[int] = None
    #: CUDA timing sync flag; accepted CPU-path no-op.
    sync_cuda_time: bool = True
    #: COO sparse kernel toggle; only True is mapped in stage 1.
    use_coo_sparse: bool = True
    #: Step limit scale; only 1.0 is mapped in stage 1.
    step_scale: float = 1.0
    #: Steps per outer round.
    inner_iters: int = 25
    #: Rollout instance count; L-BFGS requires 2 (main and initial rollouts).
    _num_rollout_instances: int = 2
    #: Legacy cost-convergence threshold; only the default is mapped in stage 1.
    cost_convergence: float = 1.0e-11
    #: Absolute cost-delta threshold; reset to 0 when ``fixed_iters`` is true.
    cost_delta_threshold: float = 0.0
    #: Relative cost threshold; reset to 0 when ``fixed_iters`` is true.
    cost_relative_threshold: float = 0.0
    #: Convergence ratio; only the default 0.8 is mapped in stage 1.
    converged_ratio: float = 0.8
    #: Fixed iteration count; only True is mapped in stage 1.
    fixed_iters: bool = True
    #: Iteration after which the best solution is tracked; only 0 is mapped.
    convergence_iteration: int = 0
    #: Optional minimum iteration floor; only None is mapped in stage 1.
    minimum_iters: Optional[int] = None
    #: Return the best tracked action.
    return_best_action: bool = True
    #: Line-search probe scales.
    line_search_scale: List[float] = field(
        default_factory=lambda: [0.1, 0.3, 0.7, 1.0]
    )
    #: Line-search acceptance rule.
    line_search_type: LineSearchType = LineSearchType.APPROX_WOLFE
    #: CUDA line-search kernel flag; accepted CPU-path no-op.
    use_cuda_kernel_line_search: bool = True
    #: Enable line-search backtracking rounds.
    line_search_backtracking: bool = False
    #: Terminal action fixing; unsupported in stage 1 and in Python's core.
    fix_terminal_action: bool = False
    #: Wolfe sufficient-decrease constant.
    line_search_wolfe_c_1: float = 1.0e-5
    #: Wolfe curvature constant.
    line_search_wolfe_c_2: float = 0.9
    #: Curvature-pair history length in [1, 128].
    history: int = 7
    #: Initial inverse-Hessian scale when the history is empty.
    epsilon: float = 0.01
    #: Stable two-loop mode; must be True.
    stable_mode: bool = True
    #: CUDA kernel shared-buffer flag; accepted CPU-path no-op.
    use_cuda_kernel_shared_buffers: bool = True
    #: Vector-free step selection for small histories and dimensions.
    use_compact_operator: bool = True
    #: Geometric initial inverse-Hessian scaling.
    use_geometric_scaling: bool = True
    #: Steepest-descent scale when the history is empty.
    initial_step_scale: float = 0.1

    def __post_init__(self) -> None:
        cls = type(self).__name__
        self.num_iters = _int_field(self.num_iters, f"{cls}.num_iters", minimum=1)
        self.solver_type = _non_empty_str(self.solver_type, f"{cls}.solver_type")
        self.solver_name = _non_empty_str(self.solver_name, f"{cls}.solver_name")
        if not isinstance(self.device_cfg, DeviceCfg):
            raise value_error(
                f"{cls}.device_cfg",
                f"expected DeviceCfg, got {type(self.device_cfg).__name__}",
            )
        self.store_debug = _bool_field(self.store_debug, f"{cls}.store_debug")
        if self.store_debug:
            _unsupported(cls, "store_debug", "no debug trace recorder in the stage-1 L-BFGS core")
        self.num_problems = _int_field(self.num_problems, f"{cls}.num_problems", minimum=1)
        self.sync_cuda_time = _bool_field(self.sync_cuda_time, f"{cls}.sync_cuda_time")
        self.use_coo_sparse = _bool_field(self.use_coo_sparse, f"{cls}.use_coo_sparse")
        if not self.use_coo_sparse:
            _unsupported(cls, "use_coo_sparse", "no sparse COO kernel path in the Rust L-BFGS core")
        self.step_scale = _float_field(
            self.step_scale, f"{cls}.step_scale", minimum=0.0, exclusive_minimum=True
        )
        if self.step_scale != 1.0:
            _unsupported(
                cls,
                "step_scale",
                "gradient step scaling is not mapped to the Rust L-BFGS minimizer",
            )
        self.inner_iters = _int_field(self.inner_iters, f"{cls}.inner_iters", minimum=1)
        self._num_rollout_instances = _int_field(
            self._num_rollout_instances, f"{cls}._num_rollout_instances", minimum=1
        )
        if self._num_rollout_instances != 2:
            raise value_error(
                f"{cls}._num_rollout_instances",
                "LBFGS: _num_rollout_instances must be 2",
            )
        self.cost_convergence = _float_field(
            self.cost_convergence, f"{cls}.cost_convergence", minimum=0.0
        )
        if self.cost_convergence != 1.0e-11:
            _unsupported(
                cls,
                "cost_convergence",
                "the Rust L-BFGS minimizer stops on gradient tolerance, not cost_convergence",
            )
        self.cost_delta_threshold = _float_field(
            self.cost_delta_threshold, f"{cls}.cost_delta_threshold", minimum=0.0
        )
        self.cost_relative_threshold = _float_field(
            self.cost_relative_threshold,
            f"{cls}.cost_relative_threshold",
            minimum=0.0,
        )
        if self.cost_relative_threshold >= 1.0:
            raise value_error(
                f"{cls}.cost_relative_threshold",
                "cost_relative_threshold must be less than 1.0",
            )
        self.converged_ratio = _float_field(
            self.converged_ratio, f"{cls}.converged_ratio", minimum=0.0, maximum=1.0
        )
        if self.converged_ratio != 0.8:
            _unsupported(
                cls,
                "converged_ratio",
                "ratio-based convergence early stopping is not mapped in the Rust L-BFGS core",
            )
        self.fixed_iters = _bool_field(self.fixed_iters, f"{cls}.fixed_iters")
        if not self.fixed_iters:
            _unsupported(
                cls,
                "fixed_iters",
                "non-fixed outer iteration early stopping is not mapped in the Rust L-BFGS core",
            )
        self.convergence_iteration = _int_field(
            self.convergence_iteration, f"{cls}.convergence_iteration", minimum=0
        )
        if self.convergence_iteration != 0:
            _unsupported(
                cls,
                "convergence_iteration",
                "convergence-iteration best tracking is not mapped in the Rust L-BFGS core",
            )
        if self.minimum_iters is not None:
            _int_field(self.minimum_iters, f"{cls}.minimum_iters", minimum=0)
            _unsupported(
                cls,
                "minimum_iters",
                "a minimum iteration floor is not mapped in the Rust L-BFGS core",
            )
        self.return_best_action = _bool_field(
            self.return_best_action, f"{cls}.return_best_action"
        )
        scales = as_numpy(self.line_search_scale, name=f"{cls}.line_search_scale")
        if scales.ndim != 1 or scales.size == 0:
            raise value_error(
                f"{cls}.line_search_scale",
                f"expected a non-empty 1-D probe fan, got shape {tuple(scales.shape)}",
            )
        if bool(np.any(scales <= 0.0)):
            raise value_error(
                f"{cls}.line_search_scale", "line_search_scale must contain only positive values"
            )
        if scales.size > 1 and bool(np.any(np.diff(scales) <= 0.0)):
            raise value_error(
                f"{cls}.line_search_scale", "line_search_scale must be strictly ascending"
            )
        self.line_search_scale = [float(value) for value in scales]
        self.line_search_type = _convert_line_search_type(
            self.line_search_type, f"{cls}.line_search_type"
        )
        self.use_cuda_kernel_line_search = _bool_field(
            self.use_cuda_kernel_line_search, f"{cls}.use_cuda_kernel_line_search"
        )
        self.line_search_backtracking = _bool_field(
            self.line_search_backtracking, f"{cls}.line_search_backtracking"
        )
        self.fix_terminal_action = _bool_field(
            self.fix_terminal_action, f"{cls}.fix_terminal_action"
        )
        if self.fix_terminal_action:
            _unsupported(
                cls,
                "fix_terminal_action",
                "fix_terminal_action is not supported (Python's core rejects it as well)",
            )
        self.line_search_wolfe_c_1 = _float_field(
            self.line_search_wolfe_c_1,
            f"{cls}.line_search_wolfe_c_1",
            minimum=0.0,
            exclusive_minimum=True,
            maximum=1.0,
        )
        self.line_search_wolfe_c_2 = _float_field(
            self.line_search_wolfe_c_2,
            f"{cls}.line_search_wolfe_c_2",
            minimum=0.0,
            exclusive_minimum=True,
            maximum=1.0,
        )
        if not self.line_search_wolfe_c_1 < self.line_search_wolfe_c_2:
            raise value_error(
                f"{cls}.line_search_wolfe_c_1",
                "line_search_wolfe_c_1 must be below line_search_wolfe_c_2",
            )
        self.history = _int_field(self.history, f"{cls}.history", minimum=1, maximum=128)
        self.epsilon = _float_field(
            self.epsilon, f"{cls}.epsilon", minimum=0.0, exclusive_minimum=True
        )
        self.stable_mode = _bool_field(self.stable_mode, f"{cls}.stable_mode")
        if not self.stable_mode:
            raise value_error(f"{cls}.stable_mode", "LBFGS: stable_mode must be true")
        self.use_cuda_kernel_shared_buffers = _bool_field(
            self.use_cuda_kernel_shared_buffers, f"{cls}.use_cuda_kernel_shared_buffers"
        )
        self.use_compact_operator = _bool_field(
            self.use_compact_operator, f"{cls}.use_compact_operator"
        )
        self.use_geometric_scaling = _bool_field(
            self.use_geometric_scaling, f"{cls}.use_geometric_scaling"
        )
        self.initial_step_scale = _float_field(
            self.initial_step_scale,
            f"{cls}.initial_step_scale",
            minimum=0.0,
            exclusive_minimum=True,
        )
        if self.num_particles is None:
            self.num_particles = len(self.line_search_scale)
        else:
            self.num_particles = _int_field(
                self.num_particles, f"{cls}.num_particles", minimum=1
            )
            if self.num_particles != len(self.line_search_scale):
                raise value_error(
                    f"{cls}.num_particles",
                    "num_particles must match the number of line-search scales "
                    f"({len(self.line_search_scale)}), got {self.num_particles}",
                )
        if self.fixed_iters:
            self.cost_delta_threshold = 0.0
            self.cost_relative_threshold = 0.0

    @property
    def num_rollout_instances(self) -> int:
        """Number of rollout instances the optimizer construction expects."""
        return self._num_rollout_instances

    @property
    def outer_iters(self) -> int:
        """Number of outer optimization rounds."""
        outer = math.ceil(self.num_iters / self.inner_iters)
        if outer <= 0:
            raise value_error(
                f"{type(self).__name__}.outer_iters",
                f"outer_iters {outer} <= 0; set num_iters to a multiple of inner_iters "
                f"{self.inner_iters}",
            )
        return outer

    @classmethod
    def create_data_dict(
        cls, data_dict: Dict[str, Any], device_cfg: DeviceCfg = DeviceCfg(), child_dict: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Build a config dict filtered to the dataclass fields."""
        if not isinstance(data_dict, dict):
            raise value_error(
                f"{cls.__name__}.create_data_dict",
                f"data_dict must be a dict, got {type(data_dict).__name__}",
            )
        if "use_cuda_kernel_step_direction" in data_dict:
            raise value_error(
                f"{cls.__name__}.create_data_dict",
                "use_cuda_kernel_step_direction was removed; L-BFGS always uses the fused "
                "direction operator",
            )
        if child_dict is None:
            child_dict = copy.deepcopy(data_dict)
        child_dict["device_cfg"] = device_cfg
        if "num_particles" not in child_dict:
            child_dict["num_particles"] = None
        field_names = {item.name for item in fields(cls)}
        for key in [key for key in child_dict if key not in field_names]:
            child_dict.pop(key)
        return child_dict

    def update_niters(self, niters: int) -> None:
        """Replace the total iteration budget and check the inner split."""
        self.num_iters = _int_field(
            niters, f"{type(self).__name__}.update_niters", minimum=1
        )
        if self.num_iters % self.inner_iters != 0:
            raise value_error(
                f"{type(self).__name__}.update_niters",
                f"num_iters {self.num_iters} is not a multiple of inner_iters "
                f"{self.inner_iters}",
            )
        if self.num_iters < self.inner_iters:
            raise value_error(
                f"{type(self).__name__}.update_niters",
                f"num_iters {self.num_iters} is less than inner_iters {self.inner_iters}",
            )


# ---------------------------------------------------------------------------
# Shared native helpers
# ---------------------------------------------------------------------------


def _rollout_instances(
    rollout_list: Any, config: Any, context: str
) -> List[Any]:
    if not isinstance(rollout_list, (list, tuple)):
        raise value_error(
            context, f"rollout_list must be a list of rollouts, got {type(rollout_list).__name__}"
        )
    rollouts = list(rollout_list)
    if len(rollouts) != config.num_rollout_instances:
        raise value_error(
            context,
            f"num_rollout_instances {config.num_rollout_instances} != len(rollout_list) "
            f"{len(rollouts)}",
        )
    return rollouts


def _particle_native_config(config: MPPICfg, algorithm: str) -> Dict[str, Any]:
    init_mean: Optional[np.ndarray] = None
    if config.init_mean is not None:
        init_mean = np.ascontiguousarray(
            np.asarray(config.init_mean, dtype=np.float32).reshape(-1), dtype=np.float32
        )
    return {
        "algorithm": algorithm,
        "num_problems": int(config.num_problems),
        "num_particles": int(config.num_particles),
        "num_iters": int(config.num_iters),
        "inner_iters": int(config.inner_iters),
        "seed": int(config.seed),
        "null_act_frac": float(config.null_act_frac),
        "init_mean": init_mean,
        "init_cov": float(config.init_cov),
        "gamma": float(config.gamma),
        "beta": float(config.beta),
        "kappa": float(config.kappa),
        "step_size_mean": float(config.step_size_mean),
        "step_size_cov": float(config.step_size_cov),
        "update_cov": bool(config.update_cov),
        "squash_fn": config.squash_fn.name,
        "cov_type": config.cov_type.name,
        "sample_mode": config.sample_mode.name,
        "learning_rate": float(getattr(config, "learning_rate", 0.1)),
    }


def _lbfgs_native_config(config: LBFGSOptCfg, opt_dim: int) -> Dict[str, Any]:
    outer = math.ceil(config.num_iters / config.inner_iters)
    max_iters = outer * config.inner_iters
    vector_free = (
        bool(config.use_compact_operator) and config.history <= 30 and opt_dim <= 256
    )
    return {
        "num_problems": int(config.num_problems),
        "history": int(config.history),
        "max_iters": int(max_iters),
        "epsilon": float(config.epsilon),
        "initial_step_scale": float(config.initial_step_scale),
        "relative_cost_tolerance": float(config.cost_relative_threshold),
        "use_geometric_scaling": bool(config.use_geometric_scaling),
        "step": "vector_free" if vector_free else "two_loop",
        "line_search_type": config.line_search_type.value,
        "line_search_scales": [float(value) for value in config.line_search_scale],
        "line_search_c_1": float(config.line_search_wolfe_c_1),
        "line_search_c_2": float(config.line_search_wolfe_c_2),
        "backtrack_rounds": 4 if bool(config.line_search_backtracking) else 0,
    }


def _scale_ctrl(
    values: np.ndarray,
    lows: np.ndarray,
    highs: np.ndarray,
    squash_fn: SquashType,
) -> np.ndarray:
    half_range = (highs - lows) / 2.0
    mid_range = (highs + lows) / 2.0
    if squash_fn is SquashType.CLAMP:
        return np.clip(values, lows, highs)
    clipped = values
    if squash_fn is SquashType.CLAMP_RESCALE:
        clipped = np.clip(values, -1.0, 1.0)
    elif squash_fn is SquashType.TANH:
        clipped = np.tanh(values)
    elif squash_fn is SquashType.IDENTITY:
        return values
    return mid_range + clipped * half_range


class _SampleLibrary:
    """Deterministic standard-normal sample source exposed as ``sample_lib``."""

    def __init__(self, len_horizon: int, dim: int, seed: int) -> None:
        self._len_horizon = int(len_horizon)
        self._dim = int(dim)
        self._seed = int(seed)

    def get_samples(
        self, sample_shape: Tuple[int, ...], base_seed: Optional[int] = None, **kwargs: Any
    ) -> np.ndarray:
        """Draw standard-normal samples of shape ``sample_shape + (horizon, dim)``."""
        shape = tuple(int(dim) for dim in sample_shape)
        if any(dim < 0 for dim in shape):
            raise value_error(
                "sample_lib.get_samples", f"sample_shape must be non-negative, got {shape}"
            )
        seed = self._seed if base_seed is None else int(base_seed)
        rng = np.random.default_rng(seed)
        return np.ascontiguousarray(
            rng.standard_normal(shape + (self._len_horizon, self._dim)), dtype=np.float32
        )

    def reset_seed(self) -> None:
        """Reset the sampler; the numpy generator is stateless per call."""
        return None


# ---------------------------------------------------------------------------
# Particle optimizers: MPPI and Evolution Strategies
# ---------------------------------------------------------------------------


class _ParticleOptimizerBase:
    """Shared facade for the sampling optimizers over ``curobo-optim``."""

    _ALGORITHM = "mppi"

    def __init__(
        self,
        config: MPPICfg,
        rollout_list: List[Any],
        use_cuda_graph: bool = False,
        *,
        config_type: type = MPPICfg,
        context: str = "MPPI",
    ) -> None:
        if not isinstance(config, config_type):
            raise value_error(
                context,
                f"config must be {config_type.__name__}, got {type(config).__name__}",
            )
        self._config = config
        self._device_cfg = config.device_cfg
        self._use_cuda_graph = _bool_field(use_cuda_graph, f"{context}.use_cuda_graph")
        self._enabled = True
        self._opt_dt = 0.0
        self._orig_num_iters = int(config.num_iters)
        self._rollout_list = _rollout_instances(rollout_list, config, context)
        self._resolved = [_resolve_rollout(rollout) for rollout in self._rollout_list]
        primary = self._resolved[0]
        if primary.horizon != primary.action_horizon:
            raise value_error(
                f"{context}.rollout_fn",
                f"particle optimizers require horizon ({primary.horizon}) to equal "
                f"action_horizon ({primary.action_horizon})",
            )
        self._action_dim = primary.action_dim
        self._action_horizon = primary.action_horizon
        self._horizon = primary.horizon
        self._lows = primary.lows
        self._highs = primary.highs
        self._native = self._build_native()
        self._last_action: Optional[np.ndarray] = None
        self._stage_cost_state = float("inf")
        self._stage_iterations_state = 0
        self._stage_converged_state = False

    # -- Internal construction --

    def _build_native(self) -> Any:
        primary = _resolve_rollout(self._rollout_list[0])
        native_config = _particle_native_config(self._config, self._ALGORITHM)
        return _native.ParticleOptimizer(
            native_config, primary.rosenbrock, primary.bridge
        )

    def _require_plane(self, value: Any, name: str) -> np.ndarray:
        array = as_numpy(value, name=name)
        expected = self._config.num_problems * self._action_horizon * self._action_dim
        if array.size != expected:
            raise value_error(
                name,
                f"expected {expected} values for shape "
                f"({self._config.num_problems}, {self._action_horizon}, {self._action_dim}), "
                f"got shape {tuple(array.shape)}",
            )
        return np.ascontiguousarray(array.reshape(-1), dtype=np.float32)

    def _shaped(self, values: Any) -> np.ndarray:
        layer_size = self._action_horizon * self._action_dim
        count = self._config.num_problems
        array = np.asarray(values, dtype=np.float32)
        if array.size == count * layer_size:
            return np.ascontiguousarray(
                array.reshape(count, self._action_horizon, self._action_dim),
                dtype=np.float32,
            )
        if array.size == layer_size:
            return np.ascontiguousarray(
                array.reshape(self._action_horizon, self._action_dim), dtype=np.float32
            )
        return np.ascontiguousarray(
            array.reshape(count, self._action_horizon, self._action_dim), dtype=np.float32
        )

    # -- Properties --

    @property
    def config(self) -> MPPICfg:
        """Configuration of this optimizer."""
        return self._config

    @property
    def device_cfg(self) -> DeviceCfg:
        """Device configuration used by this optimizer."""
        return self._device_cfg

    @property
    def opt_dt(self) -> float:
        """Wall-clock duration of the most recent solve in seconds."""
        return self._opt_dt

    @opt_dt.setter
    def opt_dt(self, value: Any) -> None:
        self._opt_dt = _float_field(value, "opt_dt", minimum=0.0)

    @property
    def use_cuda_graph(self) -> bool:
        """Whether CUDA graph capture was requested (CPU reference path)."""
        return self._use_cuda_graph

    @property
    def enabled(self) -> bool:
        """Whether this optimizer shares a stage name."""
        return self._enabled

    def enable(self) -> None:
        """Enable the optimizer for multi-stage execution."""
        self._enabled = True

    def disable(self) -> None:
        """Disable the optimizer for multi-stage execution."""
        self._enabled = False

    @property
    def action_horizon(self) -> int:
        """Number of action steps in one action sequence."""
        return int(self._native.action_horizon())

    @property
    def action_dim(self) -> int:
        """Action dimension of one step."""
        return int(self._native.action_dim())

    @property
    def opt_dim(self) -> int:
        """Flat optimization dimension of one action sequence."""
        return self.action_horizon * self.action_dim

    @property
    def outer_iters(self) -> int:
        """Number of outer optimization rounds."""
        return self._config.outer_iters

    @property
    def horizon(self) -> int:
        """Number of cost steps per action sequence."""
        return int(self._native.horizon())

    @property
    def action_bound_lows(self) -> np.ndarray:
        """Per-dimension lower action bounds."""
        return np.ascontiguousarray(self._lows, dtype=np.float32)

    @property
    def action_bound_highs(self) -> np.ndarray:
        """Per-dimension upper action bounds."""
        return np.ascontiguousarray(self._highs, dtype=np.float32)

    @property
    def action_step_max(self) -> np.ndarray:
        """Per-dimension maximum step derived from the action bounds."""
        return np.ascontiguousarray(np.abs(self._highs - self._lows), dtype=np.float32)

    @property
    def action_horizon_bounds_lows(self) -> np.ndarray:
        """Lower bounds tiled across the action horizon."""
        return np.ascontiguousarray(
            np.tile(self._lows, self._action_horizon), dtype=np.float32
        )

    @property
    def action_horizon_bounds_highs(self) -> np.ndarray:
        """Upper bounds tiled across the action horizon."""
        return np.ascontiguousarray(
            np.tile(self._highs, self._action_horizon), dtype=np.float32
        )

    @property
    def solve_time(self) -> float:
        """Wall-clock duration of the most recent solve in seconds."""
        return self._opt_dt

    @property
    def solver_names(self) -> List[str]:
        """Solver names of this optimizer."""
        return [self._config.solver_name]

    @property
    def rollout_fn(self) -> Any:
        """Primary rollout instance."""
        return self._rollout_list[0]

    @property
    def _rollout_list(self) -> List[Any]:
        return self._rollout_instances_store

    @_rollout_list.setter
    def _rollout_list(self, value: List[Any]) -> None:
        self._rollout_instances_store = list(value)

    @property
    def mean_action(self) -> np.ndarray:
        """Current distribution mean shaped ``(num_problems, horizon, dim)``."""
        return self._shaped(self._native.mean_action())

    @mean_action.setter
    def mean_action(self, value: Any) -> None:
        flat = self._require_plane(value, "MPPI.mean_action")
        self._native.update_seed(flat)

    @property
    def best_traj(self) -> np.ndarray:
        """Best-cost action of the last population."""
        return self._shaped(self._native.best_traj())

    @best_traj.setter
    def best_traj(self, value: Any) -> None:
        raise not_implemented_error(
            "MPPI.best_traj",
            "assigning best_traj is not mapped by the Rust particle core; "
            "the value is produced by optimize()",
        )

    def _cov_shape(self, values: Any) -> np.ndarray:
        array = np.asarray(values, dtype=np.float32).reshape(
            self._config.num_problems, self._action_dim
        )
        if self._config.cov_type is CovType.SIGMA_I:
            array = array[:, :1]
            return np.ascontiguousarray(array.reshape(self._config.num_problems, 1, 1))
        return np.ascontiguousarray(array.reshape(self._config.num_problems, 1, self._action_dim))

    @property
    def cov_action(self) -> np.ndarray:
        """Current variance of the sampling distribution."""
        return self._cov_shape(self._native.cov_action())

    @cov_action.setter
    def cov_action(self, value: Any) -> None:
        raise not_implemented_error(
            "MPPI.cov_action",
            "assigning cov_action is not mapped by the Rust particle core; "
            "the covariance evolves from init_cov during optimize()",
        )

    @property
    def scale_tril(self) -> np.ndarray:
        """Current standard deviation of the sampling distribution."""
        return self._cov_shape(self._native.scale_tril())

    @scale_tril.setter
    def scale_tril(self, value: Any) -> None:
        raise not_implemented_error(
            "MPPI.scale_tril",
            "assigning scale_tril is not mapped by the Rust particle core; "
            "the scale evolves from init_cov during optimize()",
        )

    @property
    def inv_cov_action(self) -> np.ndarray:
        """Inverse variance of the sampling distribution."""
        return self._cov_shape(self._native.inv_cov_action())

    @property
    def full_scale_tril(self) -> np.ndarray:
        """Scale expanded across the action horizon."""
        scale = self.scale_tril.reshape(self._config.num_problems, 1, 1, self.action_dim)
        return np.ascontiguousarray(
            np.broadcast_to(
                scale, (self._config.num_problems, 1, self.action_horizon, self.action_dim)
            ),
            dtype=np.float32,
        )

    @property
    def full_inv_cov(self) -> np.ndarray:
        """Inverse covariance as diagonal matrices ``(num_problems, dim, dim)``."""
        if self._config.cov_type is CovType.SIGMA_I:
            inv = self._native.inv_cov_action().reshape(
                self._config.num_problems, self.action_dim
            )[:, :1]
            eye = np.eye(self.action_dim, dtype=np.float32)
            return np.ascontiguousarray(
                inv.reshape(self._config.num_problems, 1, 1) * eye[None, :, :],
                dtype=np.float32,
            )
        inv = self.inv_cov_action.reshape(self._config.num_problems, self.action_dim)
        eye = np.eye(self.action_dim, dtype=np.float32)
        return np.ascontiguousarray(inv[:, None, :] * eye[None, :, :], dtype=np.float32)

    @property
    def sample_lib(self) -> _SampleLibrary:
        """Deterministic standard-normal sample source."""
        return _SampleLibrary(self._action_horizon, self._action_dim, self._config.seed)

    @property
    def particles_per_problem(self) -> int:
        """Total particles per problem, including null and negated samples."""
        return int(self._native.particles_per_problem())

    @property
    def sampled_particles_per_problem(self) -> int:
        """Particles drawn from the Gaussian per problem."""
        return int(self._native.sampled_particles_per_problem())

    @property
    def null_per_problem(self) -> int:
        """Zero-action particles per problem."""
        return int(self._native.null_particles_per_problem())

    @property
    def neg_per_problem(self) -> int:
        """Negated-mean particles per problem."""
        return int(self._native.negative_particles_per_problem())

    @property
    def total_num_particles(self) -> int:
        """Total number of evaluated action sequences."""
        return int(self._native.total_num_particles())

    @property
    def null_act_seqs(self) -> np.ndarray:
        """Zero action sequences reserved for null particles."""
        return np.zeros(
            (self.null_per_problem, self._action_horizon, self._action_dim),
            dtype=np.float32,
        )

    @property
    def problem_col(self) -> np.ndarray:
        """Problem index of each batch row."""
        return np.arange(self._config.num_problems, dtype=np.int64)

    @property
    def top_trajs(self) -> Any:
        """Stored top trajectories; None unless rollout storage is enabled."""
        return None

    @property
    def gamma_seq(self) -> np.ndarray:
        """Per-step discount factors shaped ``(1, horizon)``."""
        factors = [1.0] + [float(self._config.gamma)] * (self.horizon - 1)
        return np.ascontiguousarray(
            np.cumprod(np.asarray(factors, dtype=np.float32)).reshape(1, self.horizon),
            dtype=np.float32,
        )

    # -- Core --

    def optimize(self, seed_action: Any) -> np.ndarray:
        """Run the sampling loop from ``seed_action`` and return the selected action."""
        flat = self._require_plane(seed_action, "MPPI.optimize.seed_action")
        started = time.perf_counter()
        action, costs, best_costs, iterations = self._native.optimize(flat)
        self._opt_dt = time.perf_counter() - started
        array = np.ascontiguousarray(np.asarray(action, dtype=np.float32))
        self._last_action = array.reshape(
            self._config.num_problems, self._action_horizon, self._action_dim
        )
        self._stage_cost_state = float(np.sum(np.asarray(costs, dtype=np.float32)))
        self._stage_iterations_state = int(iterations)
        finite = bool(np.isfinite(np.asarray(costs, dtype=np.float32)).all()) and bool(
            np.isfinite(np.asarray(best_costs, dtype=np.float32)).all()
        )
        self._stage_converged_state = finite
        return self._last_action.copy()

    def reinitialize(
        self,
        action: Any,
        mask: Optional[Any] = None,
        clear_optimizer_state: bool = True,
        reset_num_iters: bool = False,
    ) -> None:
        """Reset the distribution and sampling state for a fresh solve."""
        self._require_plane(action, "MPPI.reinitialize.action")
        _bool_field(clear_optimizer_state, "MPPI.reinitialize.clear_optimizer_state")
        reset = _bool_field(reset_num_iters, "MPPI.reinitialize.reset_num_iters")
        if mask is not None:
            raise not_implemented_error(
                "MPPI.reinitialize.mask",
                "partial per-problem reinitialization is not mapped by the Rust particle core",
            )
        if reset:
            self._config.num_iters = self._orig_num_iters
        self._native.reset_distribution()
        self._last_action = None

    def shift(self, shift_steps: int = 0) -> bool:
        """Shift the mean forward by ``shift_steps`` for MPC warm starting."""
        steps = _int_field(shift_steps, "MPPI.shift.shift_steps", minimum=0)
        if steps == 0:
            return True
        mean = self.mean_action.copy()
        horizon = self._action_horizon
        amount = min(steps, horizon)
        shifted = np.roll(mean, -amount, axis=1)
        base_action = self._config.base_action
        if amount < horizon:
            if base_action is BaseActionType.REPEAT:
                shifted[:, -amount:, :] = mean[:, horizon - 1 : horizon, :]
            elif base_action is BaseActionType.NULL:
                shifted[:, -amount:, :] = 0.0
            else:
                rng = np.random.default_rng(self._config.seed + steps)
                lows = self.action_horizon_bounds_lows.reshape(horizon, self._action_dim)
                highs = self.action_horizon_bounds_highs.reshape(horizon, self._action_dim)
                shifted[:, -amount:, :] = rng.uniform(
                    lows[-amount:], highs[-amount:],
                    size=(mean.shape[0], amount, self._action_dim),
                )
        self._native.update_seed(
            np.ascontiguousarray(shifted.reshape(-1), dtype=np.float32)
        )
        return True

    def _shift(self, shift_steps: int = 0) -> bool:
        return self.shift(shift_steps)

    def update_num_problems(self, num_problems: int) -> None:
        """Resize the batch to ``num_problems`` independent problems."""
        count = _int_field(num_problems, "MPPI.update_num_problems.num_problems", minimum=1)
        self._config.num_problems = count
        self._native.update_num_problems(count)
        for rollout in self._rollout_list:
            update = getattr(rollout, "update_batch_size", None)
            if callable(update):
                update(count * int(self._config.num_particles))

    def update_rollout_params(self, goal: Any) -> None:
        """Forward ``goal`` parameters to every rollout instance."""
        for rollout in self._rollout_list:
            update = getattr(rollout, "update_params")
            update(goal, num_particles=self._config.num_particles)
        if any(entry.rosenbrock is not None for entry in self._resolved):
            self._native = self._build_native()
            self._resolved = [_resolve_rollout(rollout) for rollout in self._rollout_list]

    def update_goal_dt(self, goal: Any) -> None:
        """Forward the goal timestamp update to every rollout instance."""
        for rollout in self._rollout_list:
            update = getattr(rollout, "update_goal_dt")
            update(goal)

    def get_all_rollout_instances(self) -> List[Any]:
        """Return all rollout instances owned by this optimizer."""
        return list(self._rollout_list)

    def compute_metrics(self, action: Any) -> Any:
        """Evaluate full metrics for ``action`` through the primary rollout."""
        method = getattr(self.rollout_fn, "compute_metrics_from_action", None)
        if not callable(method):
            raise not_implemented_error(
                "MPPI.compute_metrics",
                "primary rollout does not provide compute_metrics_from_action",
            )
        return method(action)

    def reset_shape(self) -> None:
        """Reset cached rollout shapes."""
        for rollout in self._rollout_list:
            reset = getattr(rollout, "reset_shape", None)
            if callable(reset):
                reset()

    def reset_seed(self) -> bool:
        """Reset the deterministic sample buffer to its first element."""
        self._native.reset_seed()
        return True

    def reset_cuda_graph(self) -> None:
        """Reset CUDA graph state; stage 1 has no CUDA graph capture."""
        for rollout in self._rollout_list:
            reset = getattr(rollout, "reset_cuda_graph", None)
            if callable(reset):
                reset()

    def get_recorded_trace(self) -> Dict[str, Any]:
        """Recorded optimization trace; debug tracing is disabled in stage 1."""
        return {"debug": [], "debug_cost": []}

    def update_solver_params(self, solver_params: Any) -> bool:
        """Apply solver parameters for this optimizer's ``solver_name``."""
        if not isinstance(solver_params, dict) or not solver_params:
            raise value_error(
                "MPPI.update_solver_params",
                "solver_params must be a non-empty dict of solver-name dicts",
            )
        if self._config.solver_name not in solver_params:
            raise value_error(
                "MPPI.update_solver_params",
                f"Optimizer {self._config.solver_name} not found in {solver_params}",
            )
        updates = solver_params[self._config.solver_name]
        if not isinstance(updates, dict):
            raise value_error(
                "MPPI.update_solver_params",
                "solver_params must be a dictionary of dictionaries",
            )
        field_names = {item.name for item in fields(self._config)}
        for key, value in updates.items():
            if key not in field_names:
                raise value_error(
                    "MPPI.update_solver_params",
                    f"unknown config field {key!r}",
                )
            setattr(self._config, key, value)
        self._config.__post_init__()
        self._native = self._build_native()
        return True

    def update_niters(self, niters: int) -> None:
        """Replace the total iteration budget."""
        self._config.update_niters(niters)
        self._native = self._build_native()

    def debug_dump(self, file_path: str = "") -> None:
        """Dump debug state; stage 1 keeps no CUDA graph or debug trace."""
        if not isinstance(file_path, str):
            raise value_error(
                "MPPI.debug_dump", f"file_path must be a str, got {type(file_path).__name__}"
            )
        return None

    def update_seed(self, init_act: Any) -> None:
        """Seed the distribution mean and best trajectory with ``init_act``."""
        flat = self._require_plane(init_act, "MPPI.update_seed.init_act")
        self._native.update_seed(flat)

    def update_init_mean(self, init_mean: Any) -> None:
        """Replace the distribution mean and best trajectory."""
        flat = self._require_plane(init_mean, "MPPI.update_init_mean.init_mean")
        self._native.update_seed(flat)

    def get_rollouts(self) -> Any:
        """Return the stored top trajectories (None unless rollout storage is enabled)."""
        return self.top_trajs

    def reset_distribution(self, reset_problem_ids: Optional[Any] = None) -> None:
        """Reset mean and covariance to their initial values."""
        if reset_problem_ids is not None:
            raise not_implemented_error(
                "MPPI.reset_distribution.reset_problem_ids",
                "partial per-problem reset is not mapped by the Rust particle core",
            )
        self._native.reset_distribution()
        self._last_action = None

    def reset_mean(self, reset_problem_ids: Optional[Any] = None) -> None:
        """Reset the distribution mean to the configured initial mean."""
        if reset_problem_ids is not None:
            raise not_implemented_error(
                "MPPI.reset_mean.reset_problem_ids",
                "partial per-problem reset is not mapped by the Rust particle core",
            )
        self._native.reset_mean()

    def reset_covariance(self, reset_problem_ids: Optional[Any] = None) -> None:
        """Reset the distribution covariance to ``init_cov``."""
        if reset_problem_ids is not None:
            raise not_implemented_error(
                "MPPI.reset_covariance.reset_problem_ids",
                "partial per-problem reset is not mapped by the Rust particle core",
            )
        mean = self._shaped(self._native.mean_action())
        self._native = self._build_native()
        self._native.update_seed(
            np.ascontiguousarray(mean.reshape(-1), dtype=np.float32)
        )

    def initialize_samples(self) -> None:
        """Allocate and initialize the deterministic sample buffer."""
        self._native.reset_seed()

    def update_samples(self) -> None:
        """Regenerate the deterministic sample buffer."""
        self._native.reset_seed()

    def sample_actions(self, init_act: Any) -> np.ndarray:
        """Draw one population shaped ``(total_num_particles, horizon, dim)``."""
        values = np.asarray(self._native.sample_actions(), dtype=np.float32)
        return np.ascontiguousarray(
            values.reshape(
                self.total_num_particles, self._action_horizon, self._action_dim
            ),
            dtype=np.float32,
        )

    def generate_noise(self, shape: Any, base_seed: Optional[int] = None) -> np.ndarray:
        """Draw deterministic standard-normal noise of ``shape + (horizon, dim)``."""
        try:
            sample_shape = tuple(int(dim) for dim in shape)
        except TypeError as error:
            raise value_error(
                "MPPI.generate_noise.shape",
                f"shape must be an iterable of integers, got {shape!r}",
            ) from error
        if any(dim < 0 for dim in sample_shape):
            raise value_error(
                "MPPI.generate_noise.shape",
                f"shape must be non-negative, got {sample_shape}",
            )
        seed = self._config.seed if base_seed is None else _int_field(
            base_seed, "MPPI.generate_noise.base_seed", minimum=0, maximum=_U64_MAX
        )
        rng = np.random.default_rng(seed)
        return np.ascontiguousarray(
            rng.standard_normal(
                sample_shape + (self._action_horizon, self._action_dim)
            ),
            dtype=np.float32,
        )

    # -- Multi-stage private hooks --

    def _stage_name(self) -> str:
        return self._ALGORITHM

    def _stage_layout(self) -> Tuple[int, int]:
        return (self.action_horizon, self.action_dim)

    def _stage_budget(self) -> Tuple[int, int]:
        outer = math.ceil(self._config.num_iters / self._config.inner_iters)
        return (outer * self._config.inner_iters, self._config.inner_iters)

    def _stage_enabled(self) -> bool:
        return bool(self._enabled)

    def _stage_reinitialize(
        self, action: Any, clear_optimizer_state: bool, reset_num_iters: bool
    ) -> None:
        self.reinitialize(
            action,
            mask=None,
            clear_optimizer_state=clear_optimizer_state,
            reset_num_iters=reset_num_iters,
        )

    def _stage_optimize(self, seed: Any) -> np.ndarray:
        action = self.optimize(seed)
        return np.ascontiguousarray(action.reshape(-1), dtype=np.float32)

    def _stage_last_cost(self) -> float:
        return float(self._stage_cost_state)

    def _stage_last_iterations(self) -> int:
        return int(self._stage_iterations_state)

    def _stage_last_converged(self) -> bool:
        return bool(self._stage_converged_state)


class MPPI(_ParticleOptimizerBase):
    """Model Predictive Path Integral optimizer over ``curobo-optim::Mppi``."""

    _ALGORITHM = "mppi"

    def __init__(
        self,
        config: MPPICfg,
        rollout_list: List[Any],
        use_cuda_graph: bool = False,
    ) -> None:
        super().__init__(
            config,
            rollout_list,
            use_cuda_graph,
            config_type=MPPICfg,
            context="MPPI",
        )

    @property
    def entropy(self) -> np.ndarray:
        """Diagonal Gaussian entropy per problem computed from ``scale_tril``."""
        scale = self.scale_tril.reshape(self._config.num_problems, 1, self.action_dim)
        log_det = np.sum(
            np.log(np.maximum(scale[:, 0, :], np.float32(1.0e-30))), axis=-1
        ) * self._action_horizon
        constant = 0.5 * self.opt_dim * (1.0 + math.log(2.0 * math.pi))
        return np.ascontiguousarray(constant + log_det, dtype=np.float32)

    @property
    def squashed_mean(self) -> np.ndarray:
        """Current mean after applying ``squash_fn`` against the action bounds."""
        mean = self.mean_action
        lows = self.action_horizon_bounds_lows
        highs = self.action_horizon_bounds_highs
        flattened = mean.reshape(self._config.num_problems, -1)
        squashed = _scale_ctrl(flattened, lows, highs, self._config.squash_fn)
        return np.ascontiguousarray(
            squashed.reshape(self._config.num_problems, self._action_horizon, self._action_dim),
            dtype=np.float32,
        )


class EvolutionStrategies(_ParticleOptimizerBase):
    """Evolution Strategies optimizer over ``curobo-optim::EvolutionStrategies``."""

    _ALGORITHM = "evolution_strategies"

    def __init__(
        self,
        config: EvolutionStrategiesCfg,
        rollout_list: List[Any],
        use_cuda_graph: bool = False,
    ) -> None:
        super().__init__(
            config,
            rollout_list,
            use_cuda_graph,
            config_type=EvolutionStrategiesCfg,
            context="EvolutionStrategies",
        )


# ---------------------------------------------------------------------------
# L-BFGS optimizer
# ---------------------------------------------------------------------------


class LBFGSOpt:
    """Limited-memory BFGS optimizer over ``curobo-optim::Lbfgs``."""

    def __init__(
        self,
        config: LBFGSOptCfg,
        rollout_list: List[Any],
        use_cuda_graph: bool = False,
    ) -> None:
        if not isinstance(config, LBFGSOptCfg):
            raise value_error(
                "LBFGSOpt",
                f"config must be LBFGSOptCfg, got {type(config).__name__}",
            )
        self._config = config
        self._device_cfg = config.device_cfg
        self._use_cuda_graph = _bool_field(use_cuda_graph, "LBFGSOpt.use_cuda_graph")
        self._enabled = True
        self._opt_dt = 0.0
        self._orig_num_iters = int(config.num_iters)
        self._rollout_list = _rollout_instances(rollout_list, config, "LBFGSOpt")
        self._resolved = [_resolve_rollout(rollout) for rollout in self._rollout_list]
        primary = self._resolved[0]
        self._action_dim = primary.action_dim
        self._action_horizon = primary.action_horizon
        self._horizon = primary.horizon
        self._lows = primary.lows
        self._highs = primary.highs
        self._reinit_seed: Optional[np.ndarray] = None
        self._native = self._build_native()
        self._stage_cost_state = float("inf")
        self._stage_iterations_state = 0
        self._stage_converged_state = False

    def _build_native(self) -> Any:
        primary = _resolve_rollout(self._rollout_list[0])
        native_config = _lbfgs_native_config(self._config, self.opt_dim)
        return _native.LbfgsOptimizer(
            native_config, primary.rosenbrock, primary.bridge
        )

    def _require_plane(self, value: Any, name: str) -> np.ndarray:
        array = as_numpy(value, name=name)
        expected = self._config.num_problems * self._action_horizon * self._action_dim
        if array.size != expected:
            raise value_error(
                name,
                f"expected {expected} values for shape "
                f"({self._config.num_problems}, {self._action_horizon}, {self._action_dim}), "
                f"got shape {tuple(array.shape)}",
            )
        return np.ascontiguousarray(array.reshape(-1), dtype=np.float32)

    def _reshaped(self, values: Any) -> np.ndarray:
        return np.ascontiguousarray(
            np.asarray(values, dtype=np.float32).reshape(
                self._config.num_problems, self._action_horizon, self._action_dim
            ),
            dtype=np.float32,
        )

    @property
    def config(self) -> LBFGSOptCfg:
        """Configuration of this optimizer."""
        return self._config

    @property
    def device_cfg(self) -> DeviceCfg:
        """Device configuration used by this optimizer."""
        return self._device_cfg

    @property
    def opt_dt(self) -> float:
        """Wall-clock duration of the most recent solve in seconds."""
        return self._opt_dt

    @opt_dt.setter
    def opt_dt(self, value: Any) -> None:
        self._opt_dt = _float_field(value, "opt_dt", minimum=0.0)

    @property
    def use_cuda_graph(self) -> bool:
        """Whether CUDA graph capture was requested (CPU reference path)."""
        return self._use_cuda_graph

    @property
    def enabled(self) -> bool:
        """Whether this optimizer shares a stage name."""
        return self._enabled

    def enable(self) -> None:
        """Enable the optimizer for multi-stage execution."""
        self._enabled = True

    def disable(self) -> None:
        """Disable the optimizer for multi-stage execution."""
        self._enabled = False

    @property
    def action_horizon(self) -> int:
        """Number of action steps in one action sequence."""
        return int(self._action_horizon)

    @property
    def action_dim(self) -> int:
        """Action dimension of one step."""
        return int(self._action_dim)

    @property
    def opt_dim(self) -> int:
        """Flat optimization dimension of one action sequence."""
        return self.action_horizon * self.action_dim

    @property
    def outer_iters(self) -> int:
        """Number of outer optimization rounds."""
        return self._config.outer_iters

    @property
    def horizon(self) -> int:
        """Number of cost steps per action sequence."""
        return int(self._horizon)

    @property
    def action_bound_lows(self) -> np.ndarray:
        """Per-dimension lower action bounds."""
        return np.ascontiguousarray(self._lows, dtype=np.float32)

    @property
    def action_bound_highs(self) -> np.ndarray:
        """Per-dimension upper action bounds."""
        return np.ascontiguousarray(self._highs, dtype=np.float32)

    @property
    def action_step_max(self) -> np.ndarray:
        """Per-dimension maximum step derived from the action bounds."""
        return np.ascontiguousarray(np.abs(self._highs - self._lows), dtype=np.float32)

    @property
    def action_horizon_step_max(self) -> np.ndarray:
        """Maximum step tiled across the action horizon."""
        return np.ascontiguousarray(
            np.tile(self.action_step_max, self._action_horizon), dtype=np.float32
        )

    @property
    def action_horizon_bounds_lows(self) -> np.ndarray:
        """Lower bounds tiled across the action horizon."""
        return np.ascontiguousarray(
            np.tile(self._lows, self._action_horizon), dtype=np.float32
        )

    @property
    def action_horizon_bounds_highs(self) -> np.ndarray:
        """Upper bounds tiled across the action horizon."""
        return np.ascontiguousarray(
            np.tile(self._highs, self._action_horizon), dtype=np.float32
        )

    @property
    def solve_time(self) -> float:
        """Wall-clock duration of the most recent solve in seconds."""
        return self._opt_dt

    @property
    def solver_names(self) -> List[str]:
        """Solver names of this optimizer."""
        return [self._config.solver_name]

    @property
    def rollout_fn(self) -> Any:
        """Primary rollout instance."""
        return self._rollout_list[0]

    @property
    def _rollout_list(self) -> List[Any]:
        return self._rollout_instances_store

    @_rollout_list.setter
    def _rollout_list(self, value: List[Any]) -> None:
        self._rollout_instances_store = list(value)

    def _record_result(self, result: Any, started: Optional[float]) -> np.ndarray:
        action, costs, gradient_norms, iterations, converged = result
        if started is not None:
            self._opt_dt = time.perf_counter() - started
        array = self._reshaped(action)
        cost_array = np.asarray(costs, dtype=np.float32)
        self._stage_cost_state = float(np.sum(cost_array))
        self._stage_iterations_state = int(iterations)
        self._stage_converged_state = bool(converged) and bool(
            np.isfinite(cost_array).all()
        ) and bool(np.isfinite(np.asarray(gradient_norms, dtype=np.float32)).all())
        return array.copy()

    def optimize(self, seed_action: Any) -> np.ndarray:
        """Run L-BFGS from ``seed_action`` and return the optimized action."""
        if self._reinit_seed is not None:
            flat = self._reinit_seed
            self._reinit_seed = None
        else:
            flat = self._require_plane(seed_action, "LBFGSOpt.optimize.seed_action")
        started = time.perf_counter()
        result = self._native.optimize(flat)
        return self._record_result(result, started)

    def optimize_without_timing(self, seed_action: Any) -> np.ndarray:
        """Run L-BFGS without updating the recorded solve time."""
        flat = self._require_plane(seed_action, "LBFGSOpt.optimize_without_timing.seed_action")
        result = self._native.optimize(flat)
        return self._record_result(result, None)

    def continue_optimization(self) -> np.ndarray:
        """Continue the last solve from its final iterate."""
        if self._stage_iterations_state <= 0:
            raise value_error(
                "LBFGSOpt.continue_optimization",
                "run optimize before continuing optimization",
            )
        started = time.perf_counter()
        result = self._native.continue_optimization()
        return self._record_result(result, started)

    def reinitialize(
        self,
        action: Any,
        mask: Optional[Any] = None,
        clear_optimizer_state: bool = True,
        reset_num_iters: bool = False,
    ) -> None:
        """Re-seed the optimizer before a fresh solve."""
        flat = self._require_plane(action, "LBFGSOpt.reinitialize.action")
        clear = _bool_field(
            clear_optimizer_state, "LBFGSOpt.reinitialize.clear_optimizer_state"
        )
        reset = _bool_field(
            reset_num_iters, "LBFGSOpt.reinitialize.reset_num_iters"
        )
        if mask is not None:
            raise not_implemented_error(
                "LBFGSOpt.reinitialize.mask",
                "partial per-problem reinitialization is not mapped by the Rust L-BFGS core",
            )
        if reset:
            self._config.num_iters = self._orig_num_iters
        if clear:
            self._native.reset_state()
        self._reinit_seed = flat
        self._stage_iterations_state = 0
        self._stage_cost_state = float("inf")
        self._stage_converged_state = False

    def shift(self, shift_steps: int = 0) -> bool:
        """Reset the curvature history for MPC warm starting."""
        steps = _int_field(shift_steps, "LBFGSOpt.shift.shift_steps", minimum=0)
        if steps == 0:
            return True
        self._native.reset_state()
        self._reinit_seed = None
        return True

    def _shift(self, shift_steps: int = 0) -> bool:
        return self.shift(shift_steps)

    def update_num_problems(self, num_problems: int) -> None:
        """Resize the batch to ``num_problems`` independent problems."""
        count = _int_field(
            num_problems, "LBFGSOpt.update_num_problems.num_problems", minimum=1
        )
        self._config.num_problems = count
        self._native = self._build_native()
        self._reinit_seed = None

    def update_rollout_params(self, goal: Any) -> None:
        """Forward ``goal`` parameters to the rollout instances."""
        for index, rollout in enumerate(self._rollout_list):
            update = getattr(rollout, "update_params")
            num_particles = self._config.num_particles if index == 0 else 1
            update(goal, num_particles=num_particles)
        if any(entry.rosenbrock is not None for entry in self._resolved):
            self._native = self._build_native()
            self._resolved = [_resolve_rollout(rollout) for rollout in self._rollout_list]

    def update_goal_dt(self, goal: Any) -> None:
        """Forward the goal timestamp update to the rollout instances."""
        for rollout in self._rollout_list:
            update = getattr(rollout, "update_goal_dt")
            update(goal)

    def get_all_rollout_instances(self) -> List[Any]:
        """Return all rollout instances owned by this optimizer."""
        return list(self._rollout_list)

    def compute_metrics(self, action: Any) -> Any:
        """Evaluate full metrics for ``action`` through the primary rollout."""
        method = getattr(self.rollout_fn, "compute_metrics_from_action", None)
        if not callable(method):
            raise not_implemented_error(
                "LBFGSOpt.compute_metrics",
                "primary rollout does not provide compute_metrics_from_action",
            )
        return method(action)

    def reset_shape(self) -> None:
        """Reset cached rollout shapes and continuation state."""
        self._native.reset_state()
        self._reinit_seed = None
        for rollout in self._rollout_list:
            reset = getattr(rollout, "reset_shape", None)
            if callable(reset):
                reset()

    def reset_seed(self) -> bool:
        """Reset the optimizer seed state."""
        return True

    def reset_cuda_graph(self) -> None:
        """Reset CUDA graph state; stage 1 has no CUDA graph capture."""
        self._native.reset_state()
        for rollout in self._rollout_list:
            reset = getattr(rollout, "reset_cuda_graph", None)
            if callable(reset):
                reset()

    def get_recorded_trace(self) -> Dict[str, Any]:
        """Recorded optimization trace; debug tracing is disabled in stage 1."""
        return {"debug": [], "debug_cost": []}

    def update_solver_params(self, solver_params: Any) -> bool:
        """Apply solver parameters for this optimizer's ``solver_name``."""
        if not isinstance(solver_params, dict) or not solver_params:
            raise value_error(
                "LBFGSOpt.update_solver_params",
                "solver_params must be a non-empty dict of solver-name dicts",
            )
        if self._config.solver_name not in solver_params:
            raise value_error(
                "LBFGSOpt.update_solver_params",
                f"Optimizer {self._config.solver_name} not found in {solver_params}",
            )
        updates = solver_params[self._config.solver_name]
        if not isinstance(updates, dict):
            raise value_error(
                "LBFGSOpt.update_solver_params",
                "solver_params must be a dictionary of dictionaries",
            )
        field_names = {item.name for item in fields(self._config)}
        for key, value in updates.items():
            if key not in field_names:
                raise value_error(
                    "LBFGSOpt.update_solver_params", f"unknown config field {key!r}"
                )
            setattr(self._config, key, value)
        self._config.__post_init__()
        if self._config.inner_iters > self._config.num_iters:
            raise value_error(
                "LBFGSOpt.update_solver_params",
                f"inner_iters {self._config.inner_iters} > num_iters {self._config.num_iters}",
            )
        if self._config.num_iters % self._config.inner_iters != 0:
            raise value_error(
                "LBFGSOpt.update_solver_params",
                f"num_iters {self._config.num_iters} is not a multiple of "
                f"inner_iters {self._config.inner_iters}",
            )
        self._native = self._build_native()
        return True

    def update_niters(self, niters: int) -> None:
        """Replace the total iteration budget."""
        self._config.update_niters(niters)
        self._native = self._build_native()

    def debug_dump(self, file_path: str = "") -> None:
        """Dump debug state; stage 1 keeps no CUDA graph or debug trace."""
        if not isinstance(file_path, str):
            raise value_error(
                "LBFGSOpt.debug_dump",
                f"file_path must be a str, got {type(file_path).__name__}",
            )
        return None

    # -- Multi-stage private hooks --

    def _stage_name(self) -> str:
        return "lbfgs"

    def _stage_layout(self) -> Tuple[int, int]:
        return (self.action_horizon, self.action_dim)

    def _stage_budget(self) -> Tuple[int, int]:
        outer = math.ceil(self._config.num_iters / self._config.inner_iters)
        return (outer * self._config.inner_iters, self._config.inner_iters)

    def _stage_enabled(self) -> bool:
        return bool(self._enabled)

    def _stage_reinitialize(
        self, action: Any, clear_optimizer_state: bool, reset_num_iters: bool
    ) -> None:
        self.reinitialize(
            action,
            mask=None,
            clear_optimizer_state=clear_optimizer_state,
            reset_num_iters=reset_num_iters,
        )

    def _stage_optimize(self, seed: Any) -> np.ndarray:
        action = self.optimize(seed)
        return np.ascontiguousarray(action.reshape(-1), dtype=np.float32)

    def _stage_last_cost(self) -> float:
        return float(self._stage_cost_state)

    def _stage_last_iterations(self) -> int:
        return int(self._stage_iterations_state)

    def _stage_last_converged(self) -> bool:
        return bool(self._stage_converged_state)


# ---------------------------------------------------------------------------
# Multi-stage optimizer
# ---------------------------------------------------------------------------


class MultiStageOptimizer:
    """Chains optimizers in sequence over ``curobo-optim::MultiStageOptimizer``."""

    def __init__(
        self,
        optimizers: List[Any],
        rollout_list: Optional[List[Any]] = None,
    ) -> None:
        if not isinstance(optimizers, (list, tuple)) or not optimizers:
            raise value_error(
                "MultiStageOptimizer",
                "optimizers must be a non-empty list of optimizer instances",
            )
        self.optimizers = list(optimizers)
        for optimizer in self.optimizers:
            if not hasattr(optimizer, "_stage_name"):
                raise not_implemented_error(
                    "MultiStageOptimizer.optimizers",
                    f"custom Python optimizer stage {type(optimizer).__name__} is not a "
                    "curobo_py optimizer; stage 1 supports MPPI, EvolutionStrategies and LBFGSOpt",
                )
        if rollout_list is None:
            rollout_list = self.optimizers[-1]._rollout_list
        rollouts = list(rollout_list)
        if not rollouts:
            raise value_error(
                "MultiStageOptimizer.rollout_list",
                "rollout_list must contain at least one rollout",
            )
        self.rollout_fn = rollouts[0]
        self._rollout_list = rollouts
        self.config = self.optimizers[-1].config
        self.device_cfg = self.config.device_cfg
        self.opt_dt = 0.0
        self._enabled = True
        self._stage_reinitialize_args: Tuple[Optional[Any], bool, bool] = (
            None,
            True,
            False,
        )
        if any(
            int(getattr(optimizer.config, "num_problems", 1)) != 1
            for optimizer in self.optimizers
        ):
            raise not_implemented_error(
                "MultiStageOptimizer",
                "stage 1 composes stages for num_problems=1 per solve; "
                "multi-problem multi-stage composition is not mapped",
            )
        self._native = _native.MultiStageOptimizerHandle(self.optimizers)

    def _rebuild_native(self) -> None:
        self._native = _native.MultiStageOptimizerHandle(self.optimizers)
        self._native.set_reinitialize_options(
            bool(self._stage_reinitialize_args[1]),
            bool(self._stage_reinitialize_args[2]),
        )

    @property
    def enabled(self) -> bool:
        """Whether the multi-stage optimizer is enabled."""
        return self._enabled

    def enable(self) -> None:
        """Enable the multi-stage optimizer."""
        self._enabled = True

    def disable(self) -> None:
        """Disable the multi-stage optimizer."""
        self._enabled = False

    @property
    def action_horizon(self) -> int:
        """Action horizon of the final stage."""
        return int(self.optimizers[-1].action_horizon)

    @property
    def action_dim(self) -> int:
        """Action dimension of the final stage."""
        return int(self.optimizers[-1].action_dim)

    @property
    def opt_dim(self) -> int:
        """Flat optimization dimension of one action sequence."""
        return int(self.action_horizon * self.action_dim)

    @property
    def outer_iters(self) -> int:
        """Outer iteration count exposed by the multi-stage optimizer."""
        return 1

    @property
    def solver_names(self) -> List[str]:
        """Solver names of all stages in order."""
        return [optimizer.config.solver_name for optimizer in self.optimizers]

    @property
    def solve_time(self) -> float:
        """Wall-clock duration of the most recent solve in seconds."""
        return float(self.opt_dt)

    def _require_action(self, action: Any, name: str) -> np.ndarray:
        array = as_numpy(action, name=name)
        expected = int(self.config.num_problems) * self.opt_dim
        if array.size != expected:
            raise value_error(
                name,
                f"expected {expected} values for shape "
                f"({self.config.num_problems}, {self.action_horizon}, {self.action_dim}), "
                f"got shape {tuple(array.shape)}",
            )
        return np.ascontiguousarray(array.reshape(-1), dtype=np.float32)

    def _shaped(self, values: Any) -> np.ndarray:
        return np.ascontiguousarray(
            np.asarray(values, dtype=np.float32).reshape(
                int(self.config.num_problems), self.action_horizon, self.action_dim
            ),
            dtype=np.float32,
        )

    def optimize(self, seed_action: Any) -> np.ndarray:
        """Run every enabled stage in order and return the final action."""
        flat = self._require_action(seed_action, "MultiStageOptimizer.optimize.seed_action")
        started = time.perf_counter()
        action = self._native.optimize(flat)
        self.opt_dt = time.perf_counter() - started
        return self._shaped(action)

    def continue_optimization(self, action: Any) -> np.ndarray:
        """Continue only the final stage, preserving its optimizer state."""
        final = self.optimizers[-1]
        method = getattr(final, "continue_optimization", None)
        if callable(method):
            result = method()
        else:
            final.reinitialize(action, clear_optimizer_state=False)
            result = final.optimize(action)
        return self._shaped(result)

    def reinitialize(
        self,
        action: Any,
        mask: Optional[Any] = None,
        clear_optimizer_state: bool = True,
        reset_num_iters: bool = False,
    ) -> None:
        """Re-seed the first enabled stage and record options for later stages."""
        self._require_action(action, "MultiStageOptimizer.reinitialize.action")
        clear = _bool_field(
            clear_optimizer_state, "MultiStageOptimizer.reinitialize.clear_optimizer_state"
        )
        reset = _bool_field(
            reset_num_iters, "MultiStageOptimizer.reinitialize.reset_num_iters"
        )
        self._stage_reinitialize_args = (mask, clear, reset)
        self._native.set_reinitialize_options(clear, reset)
        for optimizer in self.optimizers:
            if not optimizer.enabled:
                continue
            optimizer.reinitialize(
                action,
                mask=mask,
                clear_optimizer_state=clear,
                reset_num_iters=reset,
            )
            break

    def shift(self, shift_steps: int = 0) -> bool:
        """Shift every stage forward by ``shift_steps``."""
        steps = _int_field(
            shift_steps, "MultiStageOptimizer.shift.shift_steps", minimum=0
        )
        result = True
        for optimizer in self.optimizers:
            shift = getattr(optimizer, "_shift", None)
            if callable(shift):
                result = bool(shift(steps)) and result
            else:
                result = bool(optimizer.shift(steps)) and result
        return result

    def update_num_problems(self, num_problems: int) -> None:
        """Resize every stage to ``num_problems`` independent problems."""
        count = _int_field(
            num_problems, "MultiStageOptimizer.update_num_problems.num_problems", minimum=1
        )
        for optimizer in self.optimizers:
            optimizer.update_num_problems(count)
        if count != 1:
            raise not_implemented_error(
                "MultiStageOptimizer.update_num_problems",
                "stage 1 composes stages for num_problems=1 per solve",
            )
        self._rebuild_native()

    def update_rollout_params(self, goal: Any) -> None:
        """Forward ``goal`` parameters to every enabled stage."""
        for optimizer in self.optimizers:
            if optimizer.enabled:
                optimizer.update_rollout_params(goal)

    def update_goal_dt(self, goal: Any) -> None:
        """Forward the goal timestamp update to every stage."""
        for optimizer in self.optimizers:
            optimizer.update_goal_dt(goal)

    def get_all_rollout_instances(self) -> List[Any]:
        """Return all rollout instances of every stage."""
        rollouts: List[Any] = []
        for optimizer in self.optimizers:
            rollouts.extend(optimizer.get_all_rollout_instances())
        return rollouts

    def compute_metrics(self, action: Any) -> Any:
        """Multi-stage compute_metrics is ambiguous and always raises, like cuRobo."""
        raise value_error(
            "MultiStageOptimizer.compute_metrics",
            "compute_metric in multi_stage_optimizer",
        )

    def reset_shape(self) -> None:
        """Reset cached rollout shapes for every stage."""
        for optimizer in self.optimizers:
            optimizer.reset_shape()
        reset = getattr(self.rollout_fn, "reset_shape", None)
        if callable(reset):
            reset()

    def reset_seed(self) -> None:
        """Reset sample and seed state for every stage."""
        for optimizer in self.optimizers:
            optimizer.reset_seed()
        reset = getattr(self.rollout_fn, "reset_seed", None)
        if callable(reset):
            reset()

    def reset_cuda_graph(self) -> None:
        """Reset CUDA graph state for every stage; stage 1 has no graph capture."""
        for optimizer in self.optimizers:
            reset = getattr(optimizer, "reset_cuda_graph", None)
            if callable(reset):
                reset()

    def get_recorded_trace(self) -> Dict[str, Any]:
        """Concatenate recorded traces from every stage."""
        trace: Dict[str, Any] = {"debug": [], "debug_cost": []}
        for optimizer in self.optimizers:
            stage_trace = optimizer.get_recorded_trace()
            trace["debug"].extend(stage_trace.get("debug", []))
            trace["debug_cost"].extend(stage_trace.get("debug_cost", []))
        return trace

    def update_solver_params(self, solver_params: Any) -> bool:
        """Apply per-stage solver parameters keyed by ``solver_names``."""
        if not isinstance(solver_params, dict) or not solver_params:
            raise value_error(
                "MultiStageOptimizer.update_solver_params",
                "solver_params must be a non-empty dictionary of dictionaries",
            )
        first = next(iter(solver_params.values()))
        if not isinstance(first, dict):
            raise value_error(
                "MultiStageOptimizer.update_solver_params",
                "solver_params must be a dictionary of dictionaries",
            )
        names = self.solver_names
        for key in solver_params:
            if key not in names:
                raise value_error(
                    "MultiStageOptimizer.update_solver_params",
                    f"Optimizer {key} not found in {names}",
                )
        for optimizer in self.optimizers:
            name = optimizer.config.solver_name
            if name in solver_params:
                optimizer.update_solver_params(solver_params)
        self._rebuild_native()
        return True

    def update_niters(self, niters: int) -> None:
        """Replace the total iteration budget of every stage."""
        for optimizer in self.optimizers:
            optimizer.update_niters(niters)
        self._rebuild_native()

    def debug_dump(self, file_path: str = "") -> None:
        """Dump debug state for every stage."""
        if not isinstance(file_path, str):
            raise value_error(
                "MultiStageOptimizer.debug_dump",
                f"file_path must be a str, got {type(file_path).__name__}",
            )
        for optimizer in self.optimizers:
            dump = getattr(optimizer, "debug_dump", None)
            if callable(dump):
                dump(file_path)


# ---------------------------------------------------------------------------
# SciPy and torch optimizer adapters
# ---------------------------------------------------------------------------

_SCIPY_SUPPORTED_METHODS: Tuple[str, ...] = (
    "Nelder-Mead",
    "Powell",
    "CG",
    "BFGS",
    "Newton-CG",
    "L-BFGS-B",
    "COBYLA",
    "SLSQP",
    "dogleg",
    "trust-ncg",
    "trust-exact",
    "trust-krylov",
)
_SCIPY_BLOCKED_METHODS: Dict[str, str] = {
    "TNC": "SciPy's TNC Fortran active-set truncated-Newton routine is not ported",
    "COBYQA": "quadratic interpolation models with a trust region are not ported",
    "trust-constr": "the constrained interior-point trust-region algorithm is not ported",
}
_TORCH_SUPPORTED_OPTIMIZERS: Tuple[str, ...] = (
    "Adam",
    "AdamW",
    "SGD",
    "RMSprop",
    "Adagrad",
    "Adamax",
    "Adadelta",
    "Rprop",
    "LBFGS",
)
_TORCH_BLOCKED_OPTIMIZERS: Dict[str, str] = {
    "NAdam": "the Nesterov-augmented moment schedule is not ported",
    "RAdam": "the rectified adaptive moment term is not ported",
    "ASGD": "the averaged stochastic gradient schedule is not ported",
    "Adafactor": "the factored second-moment estimate is not ported",
    "SparseAdam": "sparse parameter updates are out of scope for dense action tensors",
    "Muon": "the orthogonalized-momentum optimizer is not ported",
}
_SCIPY_MINIMIZE_KWARGS_KEYS: Tuple[str, ...] = (
    "maxiter",
    "ftol",
    "gtol",
    "xtol",
    "xatol",
    "fatol",
    "rhobeg",
    "rhoend",
    "tol",
)
_TORCH_OPTIM_KWARGS_FLOATS: Tuple[str, ...] = (
    "lr",
    "eps",
    "weight_decay",
    "momentum",
    "dampening",
    "alpha",
    "rho",
    "lr_decay",
    "initial_accumulator_value",
)
_TORCH_OPTIM_KWARGS_PAIRS: Tuple[str, ...] = ("betas", "etas", "step_sizes")
_TORCH_OPTIM_KWARGS_BOOLS: Tuple[str, ...] = (
    "nesterov",
    "amsgrad",
    "centered",
    "line_search",
)
_TORCH_OPTIM_KWARGS_KEYS: Tuple[str, ...] = (
    _TORCH_OPTIM_KWARGS_FLOATS
    + _TORCH_OPTIM_KWARGS_PAIRS
    + _TORCH_OPTIM_KWARGS_BOOLS
    + ("history_size", "max_eval")
)


def _validate_scipy_minimize_method(value: Any, name: str) -> str:
    """Accept supported SciPy methods and reject blocked or unknown names."""
    method = _non_empty_str(value, name)
    if method in _SCIPY_BLOCKED_METHODS:
        raise not_implemented_error(
            f"{name}={method!r}",
            f"SciPy minimize method {method!r} is blocked in curobo-optim "
            f"(RUST_BLOCKED_ALGORITHM): {_SCIPY_BLOCKED_METHODS[method]}; supported "
            f"methods: {', '.join(_SCIPY_SUPPORTED_METHODS)}. The method is never "
            "substituted.",
        )
    if method not in _SCIPY_SUPPORTED_METHODS:
        raise value_error(
            name,
            f"unknown SciPy minimize method {method!r}; supported methods: "
            f"{', '.join(_SCIPY_SUPPORTED_METHODS)}",
        )
    return method


def _validate_torch_optimizer_name(value: Any, name: str) -> str:
    """Accept supported torch.optim names and reject blocked or unknown names."""
    optimizer = _non_empty_str(value, name)
    if optimizer in _TORCH_BLOCKED_OPTIMIZERS:
        raise not_implemented_error(
            f"{name}={optimizer!r}",
            f"torch.optim.{optimizer} is blocked in curobo-optim "
            f"(RUST_BLOCKED_ALGORITHM): {_TORCH_BLOCKED_OPTIMIZERS[optimizer]}; "
            f"supported optimizers: {', '.join(_TORCH_SUPPORTED_OPTIMIZERS)}. The "
            "optimizer is never substituted.",
        )
    if optimizer not in _TORCH_SUPPORTED_OPTIMIZERS:
        raise value_error(
            name,
            f"unknown torch optimizer {optimizer!r}; supported optimizers: "
            f"{', '.join(_TORCH_SUPPORTED_OPTIMIZERS)}",
        )
    return optimizer


def _pair_field(value: Any, name: str) -> List[float]:
    """Validate a two-number sequence option."""
    if isinstance(value, (str, bytes, dict)):
        raise value_error(
            name, f"expected a 2-element sequence, got {type(value).__name__}"
        )
    try:
        items = list(value)
    except TypeError as error:
        raise value_error(
            name, f"expected a 2-element sequence, got {type(value).__name__}"
        ) from error
    if len(items) != 2:
        raise value_error(name, f"expected 2 values, got {len(items)}")
    return [
        _float_field(item, f"{name}[{index}]", minimum=0.0)
        for index, item in enumerate(items)
    ]


def _normalize_scipy_minimize_kwargs(value: Any, name: str) -> Dict[str, Any]:
    """Validate and normalize the supported scipy_minimize_kwargs options."""
    if not isinstance(value, dict):
        raise value_error(name, f"expected a dict, got {type(value).__name__}")
    normalized: Dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or key not in _SCIPY_MINIMIZE_KWARGS_KEYS:
            raise value_error(
                name,
                f"unknown option {key!r}; supported options: "
                f"{', '.join(_SCIPY_MINIMIZE_KWARGS_KEYS)}",
            )
        if key == "maxiter":
            normalized[key] = _int_field(item, f"{name}.{key}", minimum=1)
        else:
            normalized[key] = _float_field(item, f"{name}.{key}", minimum=0.0)
    return normalized


def _normalize_torch_optim_kwargs(value: Any, name: str) -> Dict[str, Any]:
    """Validate and normalize the supported torch_optim_kwargs options."""
    if not isinstance(value, dict):
        raise value_error(name, f"expected a dict, got {type(value).__name__}")
    normalized: Dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or key not in _TORCH_OPTIM_KWARGS_KEYS:
            raise value_error(
                name,
                f"unknown option {key!r}; supported options: "
                f"{', '.join(_TORCH_OPTIM_KWARGS_KEYS)}",
            )
        if key in _TORCH_OPTIM_KWARGS_FLOATS:
            normalized[key] = _float_field(item, f"{name}.{key}", minimum=0.0)
        elif key in _TORCH_OPTIM_KWARGS_PAIRS:
            normalized[key] = _pair_field(item, f"{name}.{key}")
        elif key in _TORCH_OPTIM_KWARGS_BOOLS:
            normalized[key] = _bool_field(item, f"{name}.{key}")
        elif key == "history_size":
            normalized[key] = _int_field(item, f"{name}.{key}", minimum=1)
        else:
            normalized[key] = (
                None
                if item is None
                else _int_field(item, f"{name}.{key}", minimum=0)
            )
    return normalized


def _validate_adapter_config_common(
    config: Any, cls_name: str, *, solver_type: str
) -> None:
    """Validate the shared config fields of the SciPy and torch adapters."""
    config.num_iters = _int_field(config.num_iters, f"{cls_name}.num_iters", minimum=1)
    config.solver_type = _non_empty_str(config.solver_type, f"{cls_name}.solver_type")
    if config.solver_type != solver_type:
        raise value_error(
            f"{cls_name}.solver_type",
            f"expected {solver_type!r} for {cls_name}, got {config.solver_type!r}",
        )
    config.solver_name = _non_empty_str(config.solver_name, f"{cls_name}.solver_name")
    if not isinstance(config.device_cfg, DeviceCfg):
        raise value_error(
            f"{cls_name}.device_cfg",
            f"expected DeviceCfg, got {type(config.device_cfg).__name__}",
        )
    config.store_debug = _bool_field(config.store_debug, f"{cls_name}.store_debug")
    if config.store_debug:
        _unsupported(
            cls_name,
            "store_debug",
            "no debug trace recorder in the stage-1 Rust optimizer adapter",
        )
    config.num_problems = _int_field(
        config.num_problems, f"{cls_name}.num_problems", minimum=1
    )
    if config.num_particles is None:
        config.num_particles = 1
    else:
        config.num_particles = _int_field(
            config.num_particles, f"{cls_name}.num_particles", minimum=1
        )
    config.sync_cuda_time = _bool_field(
        config.sync_cuda_time, f"{cls_name}.sync_cuda_time"
    )
    config.use_coo_sparse = _bool_field(
        config.use_coo_sparse, f"{cls_name}.use_coo_sparse"
    )
    if not config.use_coo_sparse:
        _unsupported(
            cls_name,
            "use_coo_sparse",
            "no sparse COO kernel path in the Rust optimizer adapter",
        )
    config.step_scale = _float_field(
        config.step_scale,
        f"{cls_name}.step_scale",
        minimum=0.0,
        exclusive_minimum=True,
    )
    config.inner_iters = _int_field(
        config.inner_iters, f"{cls_name}.inner_iters", minimum=1
    )
    config._num_rollout_instances = _int_field(
        config._num_rollout_instances,
        f"{cls_name}._num_rollout_instances",
        minimum=1,
    )


class _AdapterCfgMixin:
    """Shared derived properties and helpers of the SciPy and torch configs."""

    @property
    def num_rollout_instances(self) -> int:
        """Number of rollout instances the optimizer construction expects."""
        return int(self._num_rollout_instances)  # type: ignore[attr-defined]

    @property
    def outer_iters(self) -> int:
        """Number of outer optimization rounds."""
        return math.ceil(self.num_iters / self.inner_iters)  # type: ignore[attr-defined]

    @classmethod
    def create_data_dict(
        cls,
        data_dict: Dict[str, Any],
        device_cfg: DeviceCfg = DeviceCfg(),
        child_dict: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build a config dict filtered to the dataclass fields."""
        if not isinstance(data_dict, dict):
            raise value_error(
                f"{cls.__name__}.create_data_dict",
                f"data_dict must be a dict, got {type(data_dict).__name__}",
            )
        if child_dict is None:
            child_dict = copy.deepcopy(data_dict)
        child_dict["device_cfg"] = device_cfg
        if "num_particles" not in child_dict:
            child_dict["num_particles"] = None
        field_names = {item.name for item in fields(cls)}
        for key in [key for key in child_dict if key not in field_names]:
            child_dict.pop(key)
        return child_dict

    def update_niters(self, niters: int) -> None:
        """Replace the total iteration budget."""
        self.num_iters = _int_field(  # type: ignore[attr-defined]
            niters, f"{type(self).__name__}.update_niters", minimum=1
        )


@dataclass
class ScipyOptCfg(_AdapterCfgMixin):
    """Flat configuration for the SciPy optimizer adapter."""

    num_iters: int = 100
    solver_type: str = "scipy"
    solver_name: str = "scipy"
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    store_debug: bool = False
    debug_info: Any = None
    num_problems: int = 1
    num_particles: Optional[int] = None
    sync_cuda_time: bool = True
    use_coo_sparse: bool = True
    step_scale: float = 1.0
    inner_iters: int = 1
    _num_rollout_instances: int = 1
    scipy_minimize_method: str = "SLSQP"
    scipy_minimize_kwargs: dict = field(default_factory=dict)
    use_float64_on_cpu: bool = False

    def __post_init__(self) -> None:
        cls = type(self).__name__
        _validate_adapter_config_common(self, cls, solver_type="scipy")
        self.scipy_minimize_method = _validate_scipy_minimize_method(
            self.scipy_minimize_method, f"{cls}.scipy_minimize_method"
        )
        _normalize_scipy_minimize_kwargs(
            self.scipy_minimize_kwargs, f"{cls}.scipy_minimize_kwargs"
        )
        self.use_float64_on_cpu = _bool_field(
            self.use_float64_on_cpu, f"{cls}.use_float64_on_cpu"
        )
        if self.scipy_minimize_method == "SLSQP" and not self.use_float64_on_cpu:
            self.use_float64_on_cpu = True


@dataclass
class TorchOptCfg(_AdapterCfgMixin):
    """Flat configuration for the torch.optim adapter."""

    num_iters: int = 100
    solver_type: str = "torch"
    solver_name: str = "torch"
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    store_debug: bool = False
    debug_info: Any = None
    num_problems: int = 1
    num_particles: Optional[int] = None
    sync_cuda_time: bool = True
    use_coo_sparse: bool = True
    step_scale: float = 1.0
    inner_iters: int = 1
    _num_rollout_instances: int = 1
    torch_optim_name: str = "Adam"
    torch_optim_kwargs: dict = field(default_factory=dict)
    torch_optim_class: Optional[Any] = None

    def __post_init__(self) -> None:
        cls = type(self).__name__
        _validate_adapter_config_common(self, cls, solver_type="torch")
        self.torch_optim_name = _validate_torch_optimizer_name(
            self.torch_optim_name, f"{cls}.torch_optim_name"
        )
        _normalize_torch_optim_kwargs(
            self.torch_optim_kwargs, f"{cls}.torch_optim_kwargs"
        )
        if self.torch_optim_class is not None:
            raise not_implemented_error(
                f"{cls}.torch_optim_class",
                "custom Python torch optimizer classes are an unsupported extension "
                "seam (IS-10); set torch_optim_name to a supported torch.optim name "
                "instead (the class is never imported or substituted)",
            )


def _scipy_native_config(config: ScipyOptCfg) -> Dict[str, Any]:
    """Map a SciPyOptCfg onto the native ScipyOptConfig dictionary."""
    return {
        "num_iters": int(config.num_iters),
        "solver_type": config.solver_type,
        "solver_name": config.solver_name,
        "store_debug": bool(config.store_debug),
        "num_problems": int(config.num_problems),
        "num_particles": int(config.num_particles),
        "sync_cuda_time": bool(config.sync_cuda_time),
        "use_coo_sparse": bool(config.use_coo_sparse),
        "step_scale": float(config.step_scale),
        "inner_iters": int(config.inner_iters),
        "num_rollout_instances": int(config._num_rollout_instances),
        "scipy_minimize_method": config.scipy_minimize_method,
        "scipy_minimize_kwargs": _normalize_scipy_minimize_kwargs(
            config.scipy_minimize_kwargs, "ScipyOptCfg.scipy_minimize_kwargs"
        ),
        "use_float64_on_cpu": bool(config.use_float64_on_cpu),
    }


def _torch_native_config(config: TorchOptCfg) -> Dict[str, Any]:
    """Map a TorchOptCfg onto the native TorchOptConfig dictionary."""
    return {
        "num_iters": int(config.num_iters),
        "solver_type": config.solver_type,
        "solver_name": config.solver_name,
        "store_debug": bool(config.store_debug),
        "num_problems": int(config.num_problems),
        "num_particles": int(config.num_particles),
        "sync_cuda_time": bool(config.sync_cuda_time),
        "use_coo_sparse": bool(config.use_coo_sparse),
        "step_scale": float(config.step_scale),
        "inner_iters": int(config.inner_iters),
        "num_rollout_instances": int(config._num_rollout_instances),
        "torch_optim_name": config.torch_optim_name,
        "torch_optim_kwargs": _normalize_torch_optim_kwargs(
            config.torch_optim_kwargs, "TorchOptCfg.torch_optim_kwargs"
        ),
    }


def _resolve_adapter_rollout(rollout: Any) -> _ResolvedRollout:
    """Resolve a rollout and attach the numpy objective bridge if needed."""
    resolved = _resolve_rollout(rollout)
    if resolved.bridge is not None:
        return resolved
    bridge = _RolloutBridge(
        rollout,
        resolved.action_dim,
        resolved.action_horizon,
        resolved.horizon,
        resolved.lows,
        resolved.highs,
    )
    return _ResolvedRollout(
        rollout=resolved.rollout,
        action_dim=resolved.action_dim,
        action_horizon=resolved.action_horizon,
        horizon=resolved.horizon,
        lows=resolved.lows,
        highs=resolved.highs,
        rosenbrock=resolved.rosenbrock,
        bridge=bridge,
    )


class _AdapterOptimizerBase:
    """Shared facade for the SciPy and torch.optim adapters."""

    _NATIVE_CLASS = ""
    _CONFIG_CLASS: type = ScipyOptCfg
    _CONTEXT = "Optimizer"

    def __init__(
        self,
        config: Any,
        rollout_list: List[Any],
        use_cuda_graph: bool = False,
    ) -> None:
        if not isinstance(config, self._CONFIG_CLASS):
            raise value_error(
                self._CONTEXT,
                f"config must be {self._CONFIG_CLASS.__name__}, got "
                f"{type(config).__name__}",
            )
        self.config = config
        self.device_cfg = config.device_cfg
        self.opt_dt = 0.0
        self.use_cuda_graph = _bool_field(
            use_cuda_graph, f"{self._CONTEXT}.use_cuda_graph"
        )
        self._enabled = True
        self._orig_num_iters = int(config.num_iters)
        self._rollout_list = _rollout_instances(
            rollout_list, config, self._CONTEXT
        )
        self._resolved = [
            _resolve_adapter_rollout(rollout) for rollout in self._rollout_list
        ]
        primary = self._resolved[0]
        self._action_dim = primary.action_dim
        self._action_horizon = primary.action_horizon
        self._horizon = primary.horizon
        self._lows = primary.lows
        self._highs = primary.highs
        self.rollout_fn = self._rollout_list[0]
        self._native = self._build_native()
        self._init_buffers()

    def _native_config(self) -> Dict[str, Any]:
        raise NotImplementedError(
            f"{type(self).__name__} must provide a native configuration mapping"
        )

    def _build_native(self) -> Any:
        native_class = getattr(_native, self._NATIVE_CLASS)
        return native_class(self._native_config(), self._resolved[0].bridge)

    def _init_buffers(self) -> None:
        count = int(self.config.num_problems)
        particles = int(self.config.num_particles)
        self.l_vec = np.ones((count, particles, 1), dtype=np.float32)

    def _after_optimize(self, shaped: np.ndarray) -> None:
        return None

    def _reinitialize_native(
        self, clear_optimizer_state: bool, reset_num_iters: bool
    ) -> None:
        return None

    @property
    def enabled(self) -> bool:
        """Whether this optimizer shares a stage name."""
        return self._enabled

    def enable(self) -> None:
        """Enable the optimizer."""
        self._enabled = True

    def disable(self) -> None:
        """Disable the optimizer."""
        self._enabled = False

    @property
    def action_horizon(self) -> int:
        """Number of action steps in one action sequence."""
        return int(self._action_horizon)

    @property
    def action_dim(self) -> int:
        """Action dimension of one step."""
        return int(self._action_dim)

    @property
    def opt_dim(self) -> int:
        """Flat optimization dimension of one action sequence."""
        return self.action_horizon * self.action_dim

    @property
    def outer_iters(self) -> int:
        """Number of outer optimization rounds."""
        return self.config.outer_iters

    @property
    def horizon(self) -> int:
        """Number of cost steps per action sequence."""
        return int(self._horizon)

    @property
    def action_bound_lows(self) -> np.ndarray:
        """Per-dimension lower action bounds."""
        return np.ascontiguousarray(self._lows, dtype=np.float32)

    @property
    def action_bound_highs(self) -> np.ndarray:
        """Per-dimension upper action bounds."""
        return np.ascontiguousarray(self._highs, dtype=np.float32)

    @property
    def action_horizon_bounds_lows(self) -> np.ndarray:
        """Lower bounds tiled across the action horizon."""
        return np.ascontiguousarray(
            np.tile(self._lows, self._action_horizon), dtype=np.float32
        )

    @property
    def action_horizon_bounds_highs(self) -> np.ndarray:
        """Upper bounds tiled across the action horizon."""
        return np.ascontiguousarray(
            np.tile(self._highs, self._action_horizon), dtype=np.float32
        )

    @property
    def solve_time(self) -> float:
        """Wall-clock duration of the most recent solve in seconds."""
        return float(self.opt_dt)

    @property
    def solver_names(self) -> List[str]:
        """Solver names of this optimizer."""
        return [self.config.solver_name]

    def _require_plane(self, value: Any, name: str) -> np.ndarray:
        array = as_numpy(value, name=name)
        expected = (
            int(self.config.num_problems) * self._action_horizon * self._action_dim
        )
        if array.size != expected:
            raise value_error(
                name,
                f"expected {expected} values for shape "
                f"({self.config.num_problems}, {self._action_horizon}, "
                f"{self._action_dim}), got shape {tuple(array.shape)}",
            )
        return np.ascontiguousarray(array.reshape(-1), dtype=np.float32)

    def _reshaped(self, values: Any) -> np.ndarray:
        array = np.asarray(values, dtype=np.float32)
        count = int(self.config.num_problems)
        expected = count * self._action_horizon * self._action_dim
        if array.size != expected:
            raise value_error(
                f"{self._CONTEXT}.optimize",
                f"native optimizer returned {array.size} values, expected {expected}",
            )
        return np.ascontiguousarray(
            array.reshape(count, self._action_horizon, self._action_dim),
            dtype=np.float32,
        )

    def optimize(self, seed_action: Any) -> np.ndarray:
        """Optimize from ``seed_action`` and return the best action."""
        flat = self._require_plane(
            seed_action, f"{self._CONTEXT}.optimize.seed_action"
        )
        started = time.perf_counter()
        action = self._native.optimize(flat)
        self.opt_dt = time.perf_counter() - started
        shaped = self._reshaped(action)
        self._after_optimize(shaped)
        return shaped.copy()

    def reinitialize(
        self,
        action: Any,
        mask: Optional[Any] = None,
        clear_optimizer_state: bool = True,
        reset_num_iters: bool = False,
    ) -> None:
        """Reset optimizer state before a fresh solve."""
        self._require_plane(action, f"{self._CONTEXT}.reinitialize.action")
        clear = _bool_field(
            clear_optimizer_state,
            f"{self._CONTEXT}.reinitialize.clear_optimizer_state",
        )
        reset = _bool_field(
            reset_num_iters, f"{self._CONTEXT}.reinitialize.reset_num_iters"
        )
        if mask is not None:
            raise not_implemented_error(
                f"{self._CONTEXT}.reinitialize.mask",
                "partial per-problem reinitialization is not mapped by the Rust "
                "optimizer adapter",
            )
        if reset:
            self.config.num_iters = self._orig_num_iters
        self._reinitialize_native(clear, reset)

    def shift(self, shift_steps: int = 0) -> bool:
        """Shift the optimizer horizon; the adapters have no shifted state."""
        _int_field(
            shift_steps, f"{self._CONTEXT}.shift.shift_steps", minimum=0
        )
        return True

    def update_rollout_params(self, goal: Any) -> None:
        """Forward ``goal`` parameters to every rollout instance."""
        for rollout in self._rollout_list:
            update = getattr(rollout, "update_params")
            update(goal, num_particles=self.config.num_particles)

    def update_goal_dt(self, goal: Any) -> None:
        """Forward the goal timestamp update to every rollout instance."""
        for rollout in self._rollout_list:
            update = getattr(rollout, "update_goal_dt")
            update(goal)

    def get_all_rollout_instances(self) -> List[Any]:
        """Return all rollout instances owned by this optimizer."""
        return list(self._rollout_list)

    def compute_metrics(self, action: Any) -> Any:
        """Evaluate full metrics for ``action`` through the primary rollout."""
        method = getattr(self.rollout_fn, "compute_metrics_from_action", None)
        if not callable(method):
            raise not_implemented_error(
                f"{self._CONTEXT}.compute_metrics",
                "primary rollout does not provide compute_metrics_from_action",
            )
        return method(action)

    def reset_shape(self) -> None:
        """Reset cached rollout shapes."""
        for rollout in self._rollout_list:
            reset = getattr(rollout, "reset_shape", None)
            if callable(reset):
                reset()

    def reset_seed(self) -> bool:
        """Reset the optimizer seed state."""
        return True

    def reset_cuda_graph(self) -> None:
        """Reset CUDA graph state; stage 1 has no CUDA graph capture."""
        for rollout in self._rollout_list:
            reset = getattr(rollout, "reset_cuda_graph", None)
            if callable(reset):
                reset()

    def get_recorded_trace(self) -> Dict[str, Any]:
        """Recorded optimization trace; debug tracing is disabled in stage 1."""
        return {"debug": [], "debug_cost": []}

    def update_solver_params(self, solver_params: Any) -> bool:
        """Apply solver parameters for this optimizer's ``solver_name``."""
        if not isinstance(solver_params, dict) or not solver_params:
            raise value_error(
                f"{self._CONTEXT}.update_solver_params",
                "solver_params must be a non-empty dict of solver-name dicts",
            )
        if self.config.solver_name not in solver_params:
            raise value_error(
                f"{self._CONTEXT}.update_solver_params",
                f"Optimizer {self.config.solver_name} not found in {solver_params}",
            )
        updates = solver_params[self.config.solver_name]
        if not isinstance(updates, dict):
            raise value_error(
                f"{self._CONTEXT}.update_solver_params",
                "solver_params must be a dictionary of dictionaries",
            )
        field_names = {item.name for item in fields(self.config)}
        for key in updates:
            if key not in field_names:
                raise value_error(
                    f"{self._CONTEXT}.update_solver_params",
                    f"unknown config field {key!r}",
                )
        current = {
            item.name: getattr(self.config, item.name) for item in fields(self.config)
        }
        current.update(updates)
        candidate = type(self.config)(**current)
        for item in fields(self.config):
            setattr(self.config, item.name, getattr(candidate, item.name))
        self._native = self._build_native()
        self._init_buffers()
        return True

    def update_niters(self, niters: int) -> None:
        """Replace the total iteration budget."""
        self.config.update_niters(niters)
        self._native = self._build_native()
        self._init_buffers()

    def debug_dump(self, file_path: str = "") -> None:
        """Dump debug state; stage 1 keeps no CUDA graph or debug trace."""
        if not isinstance(file_path, str):
            raise value_error(
                f"{self._CONTEXT}.debug_dump",
                f"file_path must be a str, got {type(file_path).__name__}",
            )
        return None


class ScipyOpt(_AdapterOptimizerBase):
    """SciPy minimize adapter over ``curobo-optim::ScipyOpt``."""

    _NATIVE_CLASS = "ScipyOptimizer"
    _CONFIG_CLASS = ScipyOptCfg
    _CONTEXT = "ScipyOpt"

    def __init__(
        self,
        config: ScipyOptCfg,
        rollout_list: List[Any],
        use_cuda_graph: bool = False,
    ) -> None:
        super().__init__(config, rollout_list, use_cuda_graph)

    def _native_config(self) -> Dict[str, Any]:
        return _scipy_native_config(self.config)

    def update_num_problems(self, num_problems: int) -> None:
        """ScipyOpt solves a single optimization problem."""
        count = _int_field(
            num_problems, "ScipyOpt.update_num_problems.num_problems", minimum=1
        )
        if count > 1:
            raise value_error(
                "ScipyOpt.update_num_problems",
                "ScipyOpt only supports solving 1 optimization problem.",
            )
        self.config.num_problems = count
        self._native = self._build_native()
        self._init_buffers()
        for rollout in self._rollout_list:
            update = getattr(rollout, "update_batch_size", None)
            if callable(update):
                update(count * int(self.config.num_particles))


class TorchOpt(_AdapterOptimizerBase):
    """torch.optim adapter over ``curobo-optim::TorchOpt``."""

    _NATIVE_CLASS = "TorchOptimizer"
    _CONFIG_CLASS = TorchOptCfg
    _CONTEXT = "TorchOpt"

    def __init__(
        self,
        config: TorchOptCfg,
        rollout_list: List[Any],
        use_cuda_graph: bool = False,
    ) -> None:
        super().__init__(config, rollout_list, use_cuda_graph)

    def _native_config(self) -> Dict[str, Any]:
        return _torch_native_config(self.config)

    def _init_buffers(self) -> None:
        super()._init_buffers()
        count = int(self.config.num_problems)
        self.best_cost = np.ascontiguousarray(
            np.asarray(self._native.best_cost_values(), dtype=np.float32).reshape(
                count
            ),
            dtype=np.float32,
        )
        self.best_q = np.zeros((count, self.opt_dim), dtype=np.float32)

    def _after_optimize(self, shaped: np.ndarray) -> None:
        count = int(self.config.num_problems)
        self.best_cost = np.ascontiguousarray(
            np.asarray(self._native.best_cost_values(), dtype=np.float32).reshape(
                count
            ),
            dtype=np.float32,
        )
        self.best_q = np.ascontiguousarray(
            shaped.reshape(count, self.opt_dim), dtype=np.float32
        ).copy()

    def _reinitialize_native(
        self, clear_optimizer_state: bool, reset_num_iters: bool
    ) -> None:
        self._native.reinitialize()
        self._init_buffers()

    def update_num_problems(self, num_problems: int) -> None:
        """Resize the batch to ``num_problems`` independent problems."""
        count = _int_field(
            num_problems, "TorchOpt.update_num_problems.num_problems", minimum=1
        )
        self.config.num_problems = count
        self._native = self._build_native()
        self._init_buffers()
        for rollout in self._rollout_list:
            update = getattr(rollout, "update_batch_size", None)
            if callable(update):
                update(count * int(self.config.num_particles))

