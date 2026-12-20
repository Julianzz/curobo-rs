# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for fixed-path trajectory time optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from ._compat import as_numpy
from ._errors import value_error

__all__ = ["TrajectoryTimeOptCfg"]

_MAX_SPLINE_KNOTS = 1024
_MAX_TIMEOPT_INTERVALS = 4096
_FIXED_TIMING_CONTROLS = 32

#: Per-field mapping consumed by the T18 timeopt facade. Every Python field is
#: mapped to its Rust target (or to the accepted stage-1 Python/no-op behavior
#: recorded by the T2 gap matrix).
_TRAJECTORY_TIMEOPT_CFG_FIELD_MAP: dict[str, str] = {
    "robot": "TimeOptRequest.dynamics (T18 resolves the KinematicsCfg model)",
    "batch_size": "TimeOptConfig.num_lanes",
    "n_knots": "TimeOptConfig.n_knots",
    "timing_controls": "TimeOptOutput.timing (fixed 32-control layout)",
    "num_intervals": "TimeOptConfig.num_intervals",
    "max_iterations": "TimeOptConfig.max_iterations",
    "limit_scale": "TimeOptConfig.limit_scale",
    "jerk_limit_scale": "TimeOptConfig.jerk_limit_scale",
    "velocity_limits": "TimeOptLimits.velocity",
    "acceleration_limits": "TimeOptLimits.acceleration",
    "jerk_limits": "TimeOptLimits.jerk",
    "torque_lower": "TimeOptLimits.effort_lower",
    "torque_upper": "TimeOptLimits.effort_upper",
    "gravity": "Dynamics.gravity (T18)",
    "use_cuda_graph": "accepted no-op (no CUDA graph capture in stages 0-5)",
    "enable_inverse_dynamics": "Dynamics + TimeOptRequest.dynamics (T18)",
}


def _require_plain_int(
    value: Any,
    name: str,
    minimum: int,
    maximum: Optional[int] = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise value_error(
            f"TrajectoryTimeOptCfg.{name}",
            f"must be an integer >= {minimum}, got {value!r}",
        )
    if value < minimum:
        raise value_error(
            f"TrajectoryTimeOptCfg.{name}",
            f"must be an integer >= {minimum}, got {value!r}",
        )
    if maximum is not None and value > maximum:
        raise value_error(
            f"TrajectoryTimeOptCfg.{name}",
            f"must not exceed {maximum}, got {value!r}",
        )
    return value


def _require_unit_interval_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise value_error(
            f"TrajectoryTimeOptCfg.{name}",
            f"must be finite and in (0, 1], got {value!r}",
        )
    number = float(value)
    if not math.isfinite(number) or not 0.0 < number <= 1.0:
        raise value_error(
            f"TrajectoryTimeOptCfg.{name}",
            f"must be finite and in (0, 1], got {value!r}",
        )
    return number


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise value_error(
            f"TrajectoryTimeOptCfg.{name}",
            f"expected bool, got {type(value).__name__} ({value!r})",
        )
    return value


def _validate_limit_vector(value: Any, name: str) -> None:
    array = as_numpy(value, name=f"TrajectoryTimeOptCfg.{name}")
    if array.ndim != 1 or array.size == 0:
        raise value_error(
            f"TrajectoryTimeOptCfg.{name}",
            f"expected a non-empty 1-D limit vector, got shape {tuple(array.shape)}",
        )


def _validate_gravity(value: Any) -> None:
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise value_error(
            "TrajectoryTimeOptCfg.gravity",
            f"must be three finite values, got {value!r}",
        )
    items = tuple(value)
    if len(items) != 3:
        raise value_error(
            "TrajectoryTimeOptCfg.gravity",
            f"must be three finite values, got {value!r}",
        )
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise value_error(
                "TrajectoryTimeOptCfg.gravity",
                f"must be three finite values, got {value!r}",
            )
        if not math.isfinite(float(item)):
            raise value_error(
                "TrajectoryTimeOptCfg.gravity",
                f"must be three finite values, got {value!r}",
            )


@dataclass(frozen=True)
class TrajectoryTimeOptCfg:
    """Fixed robot, geometry, timing basis, limits, and iteration budget."""

    #: CUDA float32 model with rigid-body inertial parameters and payload.
    robot: Any
    #: Independent paths sharing one model and limit set.
    batch_size: int = 1
    #: Native cubic action controls in [2,1024], including the replaced final action.
    n_knots: int = 16
    #: Independent positive squared-speed spline coefficients; fixed at 32.
    timing_controls: int = 32
    #: Uniform duration/constraint intervals (512 nodes); path knots are also checked.
    num_intervals: int = 511
    #: Total predictor-corrector iterations, each with one Hessian factorization.
    max_iterations: int = 10
    #: Joint velocity, acceleration, and asymmetric torque planning scale.
    limit_scale: float = 0.95
    #: Jerk planning scale, also used by sampled acceptance with a small FP32 tolerance.
    jerk_limit_scale: float = 0.95
    #: Explicit symmetric velocity bounds [D], or the model's symmetric subset.
    velocity_limits: Optional[Any] = None
    #: Explicit symmetric acceleration bounds [D], or the model's symmetric subset.
    acceleration_limits: Optional[Any] = None
    #: Explicit symmetric jerk bounds [D], or the model's symmetric subset.
    jerk_limits: Optional[Any] = None
    #: Asymmetric lower effort bounds [D], otherwise from the robot.
    torque_lower: Optional[Any] = None
    #: Asymmetric upper effort bounds [D], otherwise from the robot.
    torque_upper: Optional[Any] = None
    #: World-frame gravity in m/s^2.
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81)
    #: Capture preparation, optimization, time construction, and grid-state evaluation.
    use_cuda_graph: bool = True
    #: Compute rigid-body torque and enforce effort bounds; False needs no inertials.
    enable_inverse_dynamics: bool = True

    def __post_init__(self) -> None:
        """Validate limits and layout values at call time."""
        if self.robot is None:
            raise value_error(
                "TrajectoryTimeOptCfg.robot", "robot must not be None"
            )
        _require_plain_int(self.batch_size, "batch_size", 1)
        _require_plain_int(self.n_knots, "n_knots", 2, _MAX_SPLINE_KNOTS)
        _require_plain_int(self.timing_controls, "timing_controls", 4)
        if self.timing_controls != _FIXED_TIMING_CONTROLS:
            raise value_error(
                "TrajectoryTimeOptCfg.timing_controls",
                f"timing_controls must be {_FIXED_TIMING_CONTROLS}, "
                f"got {self.timing_controls!r}",
            )
        _require_plain_int(
            self.num_intervals, "num_intervals", 1, _MAX_TIMEOPT_INTERVALS
        )
        _require_plain_int(self.max_iterations, "max_iterations", 1)
        _require_unit_interval_float(self.limit_scale, "limit_scale")
        _require_unit_interval_float(self.jerk_limit_scale, "jerk_limit_scale")
        for name in ("velocity_limits", "acceleration_limits", "jerk_limits"):
            value = getattr(self, name)
            if value is not None:
                _validate_limit_vector(value, name)
                array = as_numpy(value, name=f"TrajectoryTimeOptCfg.{name}")
                if not bool((array > 0.0).all()):
                    raise value_error(
                        f"TrajectoryTimeOptCfg.{name}",
                        "limits must be positive and finite",
                    )
        torque_arrays = []
        for name in ("torque_lower", "torque_upper"):
            value = getattr(self, name)
            if value is not None:
                _validate_limit_vector(value, name)
                torque_arrays.append(
                    (name, as_numpy(value, name=f"TrajectoryTimeOptCfg.{name}"))
                )
        if len(torque_arrays) == 2:
            lower_name, lower = torque_arrays[0]
            upper_name, upper = torque_arrays[1]
            if lower.shape != upper.shape:
                raise value_error(
                    "TrajectoryTimeOptCfg.torque_lower",
                    f"torque bounds must have matching shapes, got "
                    f"{tuple(lower.shape)} and {tuple(upper.shape)}",
                )
            if not bool((lower <= upper).all()):
                raise value_error(
                    "TrajectoryTimeOptCfg.torque_lower",
                    "Torque bounds must be finite and ordered",
                )
        _validate_gravity(self.gravity)
        _require_bool(self.use_cuda_graph, "use_cuda_graph")
        _require_bool(self.enable_inverse_dynamics, "enable_inverse_dynamics")
