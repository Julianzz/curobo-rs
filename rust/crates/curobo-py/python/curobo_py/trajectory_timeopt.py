# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-path trajectory time optimization configuration and host facade."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

from . import _native
from ._compat import as_numpy
from ._errors import value_error
from .content import get_assets_path
from .types import JointState

__all__ = ["TrajectoryTimeOpt", "TrajectoryTimeOptCfg", "TrajectoryTimeOptResult"]

_MAX_SPLINE_KNOTS = 1024
_MAX_TIMEOPT_INTERVALS = 4096
_FIXED_TIMING_CONTROLS = 32
_SPEED_SPANS = _FIXED_TIMING_CONTROLS - 3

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


def _validate_names(value: Any, context: str) -> List[str]:
    if not isinstance(value, (list, tuple)) or not value:
        raise value_error(context, f"expected a non-empty list of names, got {value!r}")
    names: List[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item:
            raise value_error(context, f"entries must be non-empty strings, got {item!r}")
        if item in seen:
            raise value_error(context, f"duplicate name {item!r}")
        seen.add(item)
        names.append(item)
    return names


def _resolve_urdf_path(robot: Any, urdf_path: str) -> str:
    candidate = Path(urdf_path).expanduser()
    if candidate.is_absolute():
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(f"URDF file does not exist: '{candidate}'")
    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.is_file():
        return str(cwd_candidate)
    generator = getattr(robot, "generator_config", None)
    external = (
        getattr(generator, "external_asset_path", None)
        if generator is not None
        else None
    )
    if external:
        root = Path(str(external)).expanduser()
    else:
        try:
            root = get_assets_path()
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"could not resolve URDF '{urdf_path}': {error}"
            ) from error
    resolved = Path(root) / candidate
    if resolved.is_file():
        return str(resolved)
    raise FileNotFoundError(
        f"URDF file not found: '{resolved}' (resolved from urdf_path "
        f"'{urdf_path}' and assets root '{root}')"
    )


def _robot_model(
    robot: Any,
) -> Tuple[List[str], str, List[str], List[str], List[Tuple[str, float]], Any]:
    if robot is None:
        raise value_error("TrajectoryTimeOptCfg.robot", "robot must not be None")
    kinematics = getattr(robot, "kinematics_config", None)
    if kinematics is None:
        raise value_error(
            "TrajectoryTimeOptCfg.robot",
            "expected a KinematicsCfg model with kinematics_config, got "
            f"{type(robot).__name__}",
        )
    get_limits = getattr(robot, "get_joint_limits", None)
    if not callable(get_limits):
        raise value_error(
            "TrajectoryTimeOptCfg.robot",
            "expected a KinematicsCfg model exposing get_joint_limits(), got "
            f"{type(robot).__name__}",
        )
    joint_names = _validate_names(
        getattr(kinematics, "joint_names", None), "robot.joint_names"
    )
    tool_frames = _validate_names(
        getattr(robot, "tool_frames", None), "robot.tool_frames"
    )
    base_link = getattr(kinematics, "base_link", None)
    if not isinstance(base_link, str) or not base_link:
        raise value_error(
            "robot.base_link", f"expected a non-empty base link name, got {base_link!r}"
        )
    lock_state = getattr(kinematics, "lock_jointstate", None) or {}
    if not isinstance(lock_state, dict):
        raise value_error(
            "robot.lock_jointstate",
            f"expected a mapping of locked joints, got {type(lock_state).__name__}",
        )
    lock_items: List[Tuple[str, float]] = []
    for name in sorted(lock_state):
        if not isinstance(name, str) or not name:
            raise value_error(
                "robot.lock_jointstate",
                f"locked joint names must be non-empty strings, got {name!r}",
            )
        value = lock_state[name]
        if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise value_error(
                "robot.lock_jointstate",
                f"locked value for '{name}' must be a finite number, got {value!r}",
            )
        number = float(value)
        if not math.isfinite(number):
            raise value_error(
                "robot.lock_jointstate",
                f"locked value for '{name}' must be finite, got {value!r}",
            )
        lock_items.append((name, number))
    non_fixed = getattr(kinematics, "non_fixed_joint_names", None) or []
    if not isinstance(non_fixed, (list, tuple)):
        raise value_error(
            "robot.non_fixed_joint_names",
            f"expected a list of joint names, got {type(non_fixed).__name__}",
        )
    cspace_names: List[str] = []
    for name in (
        list(joint_names)
        + [item for item in non_fixed if isinstance(item, str) and item]
        + [name for name, _ in lock_items]
    ):
        if name not in cspace_names:
            cspace_names.append(name)
    urdf_path = getattr(kinematics, "urdf_path", None)
    if not urdf_path:
        parser = getattr(robot, "kinematics_parser", None)
        urdf_path = getattr(parser, "urdf_path", None) if parser is not None else None
    if not isinstance(urdf_path, str) or not urdf_path:
        raise value_error(
            "robot.urdf_path",
            f"a URDF path is required for time optimization, got {urdf_path!r}",
        )
    resolved = _resolve_urdf_path(robot, urdf_path)
    limits = get_limits()
    return (
        joint_names,
        base_link,
        tool_frames,
        cspace_names,
        lock_items,
        resolved,
    )


def _limit_magnitude(limits: Any, name: str, dof: int) -> np.ndarray:
    raw = getattr(limits, name, None)
    if raw is None:
        raise value_error(
            f"TrajectoryTimeOptCfg.{name}_limits",
            f"robot joint_limits.{name} is missing",
        )
    table = as_numpy(raw, name=f"robot.joint_limits.{name}")
    if table.shape != (2, dof):
        raise value_error(
            f"TrajectoryTimeOptCfg.{name}_limits",
            f"robot joint_limits.{name} must have shape (2, {dof}), got {table.shape}",
        )
    magnitude = np.minimum(-table[0], table[1]).astype(np.float32)
    if not bool(np.isfinite(magnitude).all() and (magnitude > 0.0).all()):
        raise value_error(
            f"TrajectoryTimeOptCfg.{name}_limits",
            "limits must be positive and finite",
        )
    return np.ascontiguousarray(magnitude, dtype=np.float32)


def _limit_vector(value: Any, name: str, dof: int) -> np.ndarray:
    array = as_numpy(value, name=f"TrajectoryTimeOptCfg.{name}")
    if array.shape != (dof,):
        raise value_error(
            f"TrajectoryTimeOptCfg.{name}",
            f"expected shape ({dof},), got {tuple(array.shape)}",
        )
    if not bool((array > 0.0).all()):
        raise value_error(
            f"TrajectoryTimeOptCfg.{name}", "limits must be positive and finite"
        )
    return array


def _effort_bounds(
    cfg: TrajectoryTimeOptCfg, limits: Any, dof: int
) -> Tuple[np.ndarray, np.ndarray]:
    if not cfg.enable_inverse_dynamics:
        lower = np.full((dof,), -1.0, dtype=np.float32)
        upper = np.full((dof,), 1.0, dtype=np.float32)
        return lower, upper

    def source(name: str) -> np.ndarray:
        value = getattr(cfg, name)
        if value is not None:
            array = as_numpy(value, name=f"TrajectoryTimeOptCfg.{name}")
            if array.shape != (dof,):
                raise value_error(
                    f"TrajectoryTimeOptCfg.{name}",
                    f"expected shape ({dof},), got {tuple(array.shape)}",
                )
            return array
        effort = getattr(limits, "effort", None)
        if effort is None:
            raise value_error(
                f"TrajectoryTimeOptCfg.{name}", "Explicit effort limits are required"
            )
        table = as_numpy(effort, name="robot.joint_limits.effort")
        if table.shape != (2, dof):
            raise value_error(
                f"TrajectoryTimeOptCfg.{name}",
                f"robot joint_limits.effort must have shape (2, {dof}), got {table.shape}",
            )
        row = 0 if name == "torque_lower" else 1
        return np.ascontiguousarray(table[row], dtype=np.float32)

    lower = source("torque_lower")
    upper = source("torque_upper")
    if not bool((lower <= upper).all()):
        raise value_error(
            "TrajectoryTimeOptCfg.torque_lower",
            "Torque bounds must be finite and ordered",
        )
    return lower, upper


def _constraint_grid(
    n_knots: int, num_intervals: int, reference: bool
) -> np.ndarray:
    spans = n_knots + 2 + int(reference)
    uniform = np.linspace(0.0, 1.0, num_intervals + 1, dtype=np.float32)
    internal = np.arange(1, spans, dtype=np.float32) / np.float32(spans)
    breaks = np.arange(1, _SPEED_SPANS, dtype=np.float32) / np.float32(
        _SPEED_SPANS
    )
    return np.ascontiguousarray(
        np.concatenate([uniform, internal, internal, breaks]).astype(np.float32)
    )


def _clone_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.copy()
    clone = getattr(value, "clone", None)
    if callable(clone):
        return clone()
    detach = getattr(value, "detach", None)
    if callable(detach):
        return detach()
    return np.array(value, copy=True)


@dataclass
class TrajectoryTimeOptResult:
    """Optimized timing and sampled trajectory states of one request."""

    timing_controls: Any
    path_parameter: Any
    time: Any
    joint_state: JointState
    torque: Any
    success: Any
    status: Any
    optimization_ok: Any
    uniform_duration: Any
    stationary: Any

    @property
    def duration(self) -> Any:
        """Return the integrated final time [B] in seconds."""
        return self.time[:, -1]

    def clone(self) -> "TrajectoryTimeOptResult":
        """Copy every output so it survives subsequent requests."""
        joint_state = self.joint_state
        joint_clone = getattr(joint_state, "clone", None)
        return TrajectoryTimeOptResult(
            timing_controls=_clone_value(self.timing_controls),
            path_parameter=_clone_value(self.path_parameter),
            time=_clone_value(self.time),
            joint_state=joint_clone() if callable(joint_clone) else _clone_value(joint_state),
            torque=_clone_value(self.torque),
            success=_clone_value(self.success),
            status=_clone_value(self.status),
            optimization_ok=_clone_value(self.optimization_ok),
            uniform_duration=_clone_value(self.uniform_duration),
            stationary=_clone_value(self.stationary),
        )


class TrajectoryTimeOpt:
    """Retime fixed cubic paths under velocity, acceleration, jerk, and effort limits.

    The implementation runs on the host CPU reference path and owns one native
    solver layout and dynamics model. No CUDA graph is captured; `use_cuda_graph`
    is accepted as a configuration no-op in stage 1.
    """

    def __init__(self, config: TrajectoryTimeOptCfg) -> None:
        if not isinstance(config, TrajectoryTimeOptCfg):
            raise value_error(
                "TrajectoryTimeOpt.config",
                f"expected TrajectoryTimeOptCfg, got {type(config).__name__}",
            )
        self.config = config
        (
            joint_names,
            base_link,
            tool_frames,
            cspace_names,
            lock_items,
            urdf_path,
        ) = _robot_model(config.robot)
        limits = config.robot.get_joint_limits()
        self._joint_names = tuple(joint_names)
        self._dof = len(self._joint_names)
        self._batch_size = config.batch_size
        device_cfg = getattr(config.robot, "device_cfg", None)
        self.device = (
            getattr(device_cfg, "device", "cpu") if device_cfg is not None else "cpu"
        )
        self.constraint_grid = _constraint_grid(
            config.n_knots, config.num_intervals, False
        )
        velocity = (
            _limit_vector(config.velocity_limits, "velocity_limits", self._dof)
            if config.velocity_limits is not None
            else _limit_magnitude(limits, "velocity", self._dof)
        )
        acceleration = (
            _limit_vector(
                config.acceleration_limits, "acceleration_limits", self._dof
            )
            if config.acceleration_limits is not None
            else _limit_magnitude(limits, "acceleration", self._dof)
        )
        jerk = (
            _limit_vector(config.jerk_limits, "jerk_limits", self._dof)
            if config.jerk_limits is not None
            else _limit_magnitude(limits, "jerk", self._dof)
        )
        torque_lower, torque_upper = _effort_bounds(config, limits, self._dof)
        gravity = config.gravity
        self._native = _native.TrajectoryTimeOpt(
            urdf_path,
            base_link,
            list(tool_frames),
            list(cspace_names),
            list(lock_items),
            list(self._joint_names),
            int(config.batch_size),
            int(config.n_knots),
            int(config.num_intervals),
            int(config.max_iterations),
            float(config.limit_scale),
            float(config.jerk_limit_scale),
            velocity,
            acceleration,
            jerk,
            torque_lower,
            torque_upper,
            (float(gravity[0]), float(gravity[1]), float(gravity[2])),
            bool(config.enable_inverse_dynamics),
        )

    def _checked_array(self, value: Any, name: str, shape: Tuple[int, ...]) -> np.ndarray:
        array = as_numpy(value, name=name)
        if array.shape != shape:
            raise value_error(name, f"expected shape {shape}, got {array.shape}")
        return array

    def timeopt(
        self,
        controls: Any,
        start: Any,
        goal: Any,
        knot_dt: Optional[Any] = None,
    ) -> TrajectoryTimeOptResult:
        """Retime fixed-path controls `[B, K, D]` from `start` to `goal`."""
        batch = self._batch_size
        dof = self._dof
        control_array = self._checked_array(
            controls,
            "TrajectoryTimeOpt.timeopt.controls",
            (batch, self.config.n_knots, dof),
        )
        velocity: Optional[np.ndarray] = None
        acceleration: Optional[np.ndarray] = None
        jerk: Optional[np.ndarray] = None
        if isinstance(start, JointState):
            if knot_dt is None:
                raise value_error(
                    "TrajectoryTimeOpt.timeopt",
                    "A JointState start requires the original knot_dt [B]",
                )
            if start.joint_names is not None and tuple(start.joint_names) != self._joint_names:
                raise value_error(
                    "TrajectoryTimeOpt.timeopt.start.joint_names",
                    "start joint_names must match the robot joint order: expected "
                    f"{list(self._joint_names)}, got {list(start.joint_names)}",
                )
            start_position = self._checked_array(
                start.position,
                "TrajectoryTimeOpt.timeopt.start.position",
                (batch, dof),
            )
            arrays: List[np.ndarray] = []
            for name in ("velocity", "acceleration", "jerk"):
                value = getattr(start, name, None)
                if value is None:
                    arrays.append(np.zeros((batch, dof), dtype=np.float32))
                else:
                    arrays.append(
                        self._checked_array(
                            value,
                            f"TrajectoryTimeOpt.timeopt.start.{name}",
                            (batch, dof),
                        )
                    )
            velocity, acceleration, jerk = arrays
        else:
            start_position = self._checked_array(
                start, "TrajectoryTimeOpt.timeopt.start", (batch, dof)
            )
        goal_array = self._checked_array(
            goal, "TrajectoryTimeOpt.timeopt.goal", (batch, dof)
        )
        knot_array: Optional[np.ndarray] = None
        if knot_dt is not None:
            knot_array = self._checked_array(
                knot_dt, "TrajectoryTimeOpt.timeopt.knot_dt", (batch,)
            )
            if not bool((knot_array > 0.0).all()):
                raise value_error(
                    "TrajectoryTimeOpt.timeopt.knot_dt",
                    "reference intervals must be finite and positive",
                )
        self.constraint_grid = _constraint_grid(
            self.config.n_knots, self.config.num_intervals, knot_array is not None
        )
        data = self._native.timeopt(
            control_array,
            start_position,
            goal_array,
            velocity,
            acceleration,
            jerk,
            knot_array,
        )
        joint_state = JointState(
            position=data["position"],
            velocity=data["velocity"],
            acceleration=data["acceleration"],
            jerk=data["jerk"],
            joint_names=list(self._joint_names),
        )
        return TrajectoryTimeOptResult(
            timing_controls=data["timing_controls"],
            path_parameter=data["path_parameter"],
            time=data["time"],
            joint_state=joint_state,
            torque=data["torque"],
            success=data["success"],
            status=data["status"],
            optimization_ok=data["optimization_ok"],
            uniform_duration=data["uniform_duration"],
            stationary=data["stationary"],
        )

    def sample(self, times: Any) -> JointState:
        """Evaluate the last successful timeopt at requested seconds `[B, N]`."""
        array = as_numpy(times, name="TrajectoryTimeOpt.sample.times")
        if array.ndim != 2 or array.shape[0] != self._batch_size or array.shape[1] == 0:
            raise value_error(
                "TrajectoryTimeOpt.sample.times",
                f"expected shape ({self._batch_size}, N) with N > 0, got {array.shape}",
            )
        data = self._native.sample(array)
        return JointState(
            position=data["position"],
            velocity=data["velocity"],
            acceleration=data["acceleration"],
            jerk=data["jerk"],
            joint_names=list(self._joint_names),
        )

    def reset_cuda_graph(self) -> None:
        """No-op: the CPU reference path captures and resets no CUDA graph."""
        self._native.reset_cuda_graph()
