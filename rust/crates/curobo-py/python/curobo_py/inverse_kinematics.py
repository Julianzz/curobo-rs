# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inverse-kinematics solver facade and configuration for curobo_py.

The module provides ``InverseKinematics`` (defined as ``IKSolver``),
``InverseKinematicsCfg`` (defined as ``IKSolverCfg``) and
``InverseKinematicsResult`` (defined as ``IKSolverResult``). Solves run in the
reusable Rust ``curobo_solver::IkSolver`` through ``curobo_py._native`` and
return NumPy arrays by default without requiring torch.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Union

import numpy as np

from . import _native
from ._compat import as_numpy
from ._errors import not_implemented_error, runtime_error, value_error
from .config_io import load_yaml
from .content import get_scene_configs_path, get_task_configs_path
from .kinematics import (
    Kinematics,
    KinematicsCfg,
    RobotCfg,
    _bool,
    _finite_float,
    _integer,
    _loader_config_json,
    _string,
    resolve_robot_config,
)
from .types import (
    ControlSpace,
    DeviceCfg,
    GoalToolPose,
    JointState,
    SplineLayout,
    ToolPoseCriteria,
    ToolRelativeTransformCriteria,
    ToolVelocityLimitCriteria,
)

__all__ = ["InverseKinematics", "InverseKinematicsCfg", "InverseKinematicsResult"]


@dataclass
class TimeTrajCfg:
    """Time-step profile parameters of a transition model."""

    base_dt: float
    base_ratio: float
    max_dt: float

    def __post_init__(self) -> None:
        self.base_dt = _finite_float(self.base_dt, "dt_traj_params.base_dt", positive=True)
        self.base_ratio = _finite_float(
            self.base_ratio, "dt_traj_params.base_ratio", positive=True
        )
        self.max_dt = _finite_float(self.max_dt, "dt_traj_params.max_dt", positive=True)


@dataclass
class RobotCostManagerCfg:
    """Sentinel/default cost-manager configuration class for solver factories."""

    class_type: Optional[Any] = None
    raw: Optional[Dict[str, Any]] = None


@dataclass
class RobotStateTransitionCfg:
    """Transition-model configuration parsed from a task YAML dictionary."""

    robot_config: RobotCfg
    dt_traj_params: TimeTrajCfg
    device_cfg: DeviceCfg
    vel_scale: float = 1.0
    state_estimation_variance: float = 0.0
    batch_size: int = 1
    horizon: int = 5
    n_knots: int = 0
    control_space: ControlSpace = ControlSpace.ACCELERATION
    state_filter_cfg: Optional[Dict[str, Any]] = None
    teleport_mode: bool = False
    return_full_act_buffer: bool = False
    state_finite_difference_mode: str = "BACKWARD"
    filter_robot_command: bool = False
    interpolation_steps: int = 1
    compute_jacobian: bool = False
    compute_inverse_dynamics: bool = True
    raw: Optional[Dict[str, Any]] = field(default=None, repr=False)

    @property
    def spline_layout(self) -> SplineLayout:
        """Shared layout of the configured B-spline and its native samples."""
        return SplineLayout(self.n_knots, self.control_space, self.interpolation_steps)

    @property
    def native_horizon(self) -> int:
        """Number of states produced by the configured transition model."""
        return (
            self.spline_layout.native_horizon
            if self.control_space in ControlSpace.bspline_types()
            else self.horizon
        )

    @staticmethod
    def from_dict(
        data: Dict[str, Any],
        robot_config: RobotCfg,
        device_cfg: DeviceCfg,
    ) -> "RobotStateTransitionCfg":
        if not isinstance(data, dict):
            raise value_error(
                "RobotStateTransitionCfg", f"expected a mapping, got {type(data).__name__}"
            )
        values = copy.deepcopy(data)
        if not isinstance(robot_config, RobotCfg):
            raise value_error("RobotStateTransitionCfg", "robot_config must be a RobotCfg")
        if not isinstance(device_cfg, DeviceCfg):
            raise value_error("RobotStateTransitionCfg", "device_cfg must be a DeviceCfg")
        known = {
            "dt_traj_params",
            "vel_scale",
            "state_estimation_variance",
            "batch_size",
            "horizon",
            "n_knots",
            "control_space",
            "state_filter_cfg",
            "teleport_mode",
            "return_full_act_buffer",
            "state_finite_difference_mode",
            "filter_robot_command",
            "interpolation_steps",
            "compute_jacobian",
            "compute_inverse_dynamics",
            "robot_config",
            "device_cfg",
            "class_type",
        }
        unknown = sorted(set(values) - known)
        if unknown:
            raise TypeError(f"RobotStateTransitionCfg got unexpected fields: {unknown}")
        values.pop("robot_config", None)
        values.pop("device_cfg", None)
        values.pop("class_type", None)
        if "dt_traj_params" not in values:
            raise value_error("transition_model_cfg", "missing required 'dt_traj_params'")
        dt_values = values["dt_traj_params"]
        if not isinstance(dt_values, dict):
            raise value_error("dt_traj_params", "must be a mapping")
        if set(dt_values) != {"base_dt", "base_ratio", "max_dt"}:
            missing = {"base_dt", "base_ratio", "max_dt"} - set(dt_values)
            extra = set(dt_values) - {"base_dt", "base_ratio", "max_dt"}
            detail = f"missing={sorted(missing)} unexpected={sorted(extra)}"
            raise value_error("dt_traj_params", detail)
        dt_traj = TimeTrajCfg(**dt_values)
        control_space_value = values.get("control_space", ControlSpace.ACCELERATION)
        control_space = _normalize_control_space(control_space_value)
        n_knots = _integer(values.get("n_knots", 0), "n_knots", minimum=0)
        interpolation_steps = _integer(
            values.get("interpolation_steps", 1), "interpolation_steps", minimum=1
        )
        is_bspline = control_space in ControlSpace.bspline_types()
        if is_bspline:
            if not 1 <= interpolation_steps <= 32:
                raise value_error(
                    "interpolation_steps",
                    f"must be between 1 and 32, got {interpolation_steps}",
                )
            if n_knots <= 5:
                raise value_error("n_knots", f"must be greater than 5, got {n_knots}")
        horizon = _integer(values.get("horizon", 5), "horizon", minimum=1)
        teleport_mode = _bool(values.get("teleport_mode", False), "teleport_mode")
        if is_bspline and teleport_mode:
            raise value_error(
                "teleport_mode", "teleport mode is not supported for bspline control spaces"
            )
        state_filter_cfg = values.get("state_filter_cfg")
        if state_filter_cfg is not None and not isinstance(state_filter_cfg, dict):
            raise value_error("state_filter_cfg", "must be a mapping or None")
        vel_scale = _finite_float(values.get("vel_scale", 1.0), "vel_scale")
        variance = _finite_float(
            values.get("state_estimation_variance", 0.0),
            "state_estimation_variance",
            nonnegative=True,
        )
        batch_size = _integer(values.get("batch_size", 1), "batch_size", minimum=1)
        result = RobotStateTransitionCfg(
            robot_config=robot_config,
            dt_traj_params=dt_traj,
            device_cfg=device_cfg,
            vel_scale=vel_scale,
            state_estimation_variance=variance,
            batch_size=batch_size,
            horizon=horizon,
            n_knots=n_knots,
            control_space=control_space,
            state_filter_cfg=state_filter_cfg,
            teleport_mode=teleport_mode,
            return_full_act_buffer=_bool(
                values.get("return_full_act_buffer", False), "return_full_act_buffer"
            ),
            state_finite_difference_mode=_string(
                values.get("state_finite_difference_mode", "BACKWARD"),
                "state_finite_difference_mode",
            ),
            filter_robot_command=_bool(
                values.get("filter_robot_command", False), "filter_robot_command"
            ),
            interpolation_steps=interpolation_steps,
            compute_jacobian=_bool(values.get("compute_jacobian", False), "compute_jacobian"),
            compute_inverse_dynamics=_bool(
                values.get("compute_inverse_dynamics", True), "compute_inverse_dynamics"
            ),
            raw=copy.deepcopy(data),
        )
        if is_bspline:
            result.horizon = result.spline_layout.native_horizon
        return result


def _normalize_control_space(value: object) -> ControlSpace:
    if isinstance(value, ControlSpace):
        return value
    if isinstance(value, str):
        try:
            return ControlSpace[value]
        except KeyError as error:
            names = [member.name for member in ControlSpace]
            raise value_error(
                "control_space", f"unknown control space {value!r}; expected one of {names}"
            ) from error
    raise value_error(
        "control_space", f"expected a ControlSpace or its name, got {value!r}"
    )


@dataclass
class RobotRolloutCfg:
    """Resolved rollout configuration for an optimizer or metrics stage."""

    data: Dict[str, Any]
    transition_model_cfg: RobotStateTransitionCfg
    robot_config: RobotCfg
    device_cfg: DeviceCfg


@dataclass
class OptimizerConfig:
    """Parsed optimizer configuration shared by IK and trajectory solvers."""

    solver_type: str
    solver_name: str
    num_iters: int
    inner_iters: Optional[int]
    store_debug: bool
    raw: Dict[str, Any] = field(repr=False)

    def update_niters(self, niters: int) -> None:
        value = _integer(niters, f"{self.solver_name}.num_iters", minimum=1)
        if self.solver_type == "lbfgs" and self.inner_iters is not None:
            if value < self.inner_iters:
                raise value_error(
                    "num_iters",
                    f"num_iters {value} is less than inner_iters {self.inner_iters}",
                )
            if value % self.inner_iters != 0:
                raise value_error(
                    "num_iters",
                    f"num_iters {value} is not a multiple of inner_iters {self.inner_iters}",
                )
        self.num_iters = value
        self.raw["num_iters"] = value


@dataclass
class SceneCollisionCfg:
    """Scene-collision configuration carried by a solver core config."""

    device_cfg: DeviceCfg
    scene_model: Any = None
    cache: Optional[Dict[str, int]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.device_cfg, DeviceCfg):
            raise value_error("SceneCollisionCfg.device_cfg", "must be a DeviceCfg instance")


@dataclass
class SolverCoreCfg:
    """Shared solver infrastructure configuration."""

    metrics_rollout_config: RobotRolloutCfg
    optimizer_rollout_configs: List[RobotRolloutCfg]
    optimizer_configs: List[OptimizerConfig]
    scene_collision_cfg: Optional[SceneCollisionCfg] = None
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    use_cuda_graph: bool = True
    random_seed: int = 123
    store_debug: bool = False
    collision_cache: Optional[Dict[str, int]] = None
    transition_model_cfg: Optional[RobotStateTransitionCfg] = None

    def __post_init__(self) -> None:
        if not self.optimizer_configs:
            raise value_error("SolverCoreCfg", "optimizer_configs is empty")
        if not isinstance(self.device_cfg, DeviceCfg):
            raise value_error("SolverCoreCfg.device_cfg", "must be a DeviceCfg instance")
        if self.store_debug and self.use_cuda_graph:
            self.use_cuda_graph = False


def _validate_instance_type(
    value: object,
    default: Type[Any],
    param_name: str,
    symbol: str,
) -> None:
    if not isinstance(value, type):
        raise value_error(
            f"{symbol}.create({param_name})", f"expected a class, got {value!r}"
        )
    if value is not default:
        raise not_implemented_error(
            f"{symbol}.create({param_name})",
            f"[OUT_OF_SCOPE_INTERNALS] custom {param_name} classes cannot cross the "
            f"Rust boundary; only the default {default.__name__} is supported",
        )


def _validate_store_debug(value: object, symbol: str) -> bool:
    store_debug = _bool(value, f"{symbol}.create(store_debug)")
    if store_debug:
        raise not_implemented_error(
            f"{symbol}.create(store_debug)",
            "[OUT_OF_SCOPE_INTERNALS] debug state capture is not implemented in the "
            "stage-1 Rust runtime; default False accepted",
        )
    return False


def _resolve_named_config(
    spec: Union[str, Dict[str, Any]],
    root: Path,
    kind: str,
) -> Dict[str, Any]:
    if isinstance(spec, dict):
        return copy.deepcopy(spec)
    if isinstance(spec, str) and spec.strip():
        path = Path(spec).expanduser()
        if not path.is_absolute():
            path = root / path
        if not path.is_file():
            raise FileNotFoundError(f"{kind} configuration file not found: '{path}'")
        data = load_yaml(str(path))
        if not isinstance(data, dict):
            raise value_error(kind, f"configuration at '{path}' must be a mapping")
        return data
    raise value_error(kind, f"expected a path string or mapping, got {spec!r}")


def resolve_task_configs(
    optimizer_configs: object,
    metrics_rollout: object,
    transition_model: object,
    scene_model: object,
) -> tuple:
    """Resolve task and scene configuration specs to copied dictionaries."""
    if isinstance(optimizer_configs, (str, dict)) or not isinstance(
        optimizer_configs, (list, tuple)
    ):
        raise value_error(
            "optimizer_configs", f"expected a list of configs, got {optimizer_configs!r}"
        )
    if not optimizer_configs:
        raise value_error("optimizer_configs", "optimizer_configs is empty")
    task_root = get_task_configs_path()
    optimizer_dicts: List[Dict[str, Any]] = []
    for index, item in enumerate(optimizer_configs):
        data = _resolve_named_config(item, task_root, f"optimizer_configs[{index}]")
        if "optimizer" not in data or not isinstance(data["optimizer"], dict):
            raise value_error(
                f"optimizer_configs[{index}]", "missing 'optimizer' mapping"
            )
        if "rollout" not in data or not isinstance(data["rollout"], dict):
            raise value_error(f"optimizer_configs[{index}]", "missing 'rollout' mapping")
        optimizer_dicts.append(data)
    metrics_dict = _resolve_named_config(metrics_rollout, task_root, "metrics_rollout")
    if "rollout" not in metrics_dict or not isinstance(metrics_dict["rollout"], dict):
        raise value_error("metrics_rollout", "missing 'rollout' mapping")
    transition_dict = _resolve_named_config(
        transition_model, task_root, "transition_model"
    )
    if "transition_model_cfg" not in transition_dict or not isinstance(
        transition_dict["transition_model_cfg"], dict
    ):
        raise value_error("transition_model", "missing 'transition_model_cfg' mapping")
    scene_dict: Optional[Dict[str, Any]] = None
    if scene_model is not None:
        scene_dict = _resolve_named_config(
            scene_model, get_scene_configs_path(), "scene_model"
        )
    return optimizer_dicts, metrics_dict, transition_dict, scene_dict


def validate_collision_cache(collision_cache: object) -> Optional[Dict[str, int]]:
    if collision_cache is None:
        return None
    if not isinstance(collision_cache, dict):
        raise value_error(
            "collision_cache", f"expected a mapping of obstacle types to sizes, got {collision_cache!r}"
        )
    cache: Dict[str, int] = {}
    for key, value in collision_cache.items():
        if not isinstance(key, str) or not key:
            raise value_error("collision_cache", f"keys must be obstacle type names, got {key!r}")
        cache[key] = _integer(value, f"collision_cache[{key}]", minimum=0)
    return cache


def validate_override_num_iters(override: object) -> Dict[str, Optional[int]]:
    if not isinstance(override, dict):
        raise value_error(
            "override_optimizer_num_iters",
            f"expected a mapping, got {type(override).__name__}",
        )
    result: Dict[str, Optional[int]] = {}
    for key, value in override.items():
        if not isinstance(key, str) or not key:
            raise value_error(
                "override_optimizer_num_iters", f"keys must be optimizer names, got {key!r}"
            )
        if value is not None:
            value = _integer(value, f"override_optimizer_num_iters[{key}]", minimum=1)
        result[key] = value
    return result


def _apply_regularization_weights(
    optimizer_dicts: List[Dict[str, Any]],
    velocity_weight: Optional[float],
    acceleration_weight: Optional[float],
) -> None:
    if velocity_weight is None and acceleration_weight is None:
        return
    for opt_dict in optimizer_dicts:
        rollout = opt_dict.get("rollout")
        if not isinstance(rollout, dict):
            raise value_error("optimizer_configs", "missing rollout mapping")
        cost_cfg = rollout.setdefault("cost_cfg", {})
        if not isinstance(cost_cfg, dict):
            raise value_error("optimizer_configs", "rollout.cost_cfg must be a mapping")
        cspace_cfg = cost_cfg.setdefault("cspace_cfg", {})
        if not isinstance(cspace_cfg, dict):
            raise value_error(
                "optimizer_configs", "rollout.cost_cfg.cspace_cfg must be a mapping"
            )
        weights = cspace_cfg.get("squared_l2_regularization_weight", [0.0, 0.0])
        if not isinstance(weights, list) or len(weights) < 2:
            raise value_error(
                "optimizer_configs",
                "squared_l2_regularization_weight must be a list with velocity and "
                "acceleration entries",
            )
        updated = list(weights)
        if velocity_weight is not None:
            updated[0] = float(velocity_weight)
        if acceleration_weight is not None:
            updated[1] = float(acceleration_weight)
        cspace_cfg["squared_l2_regularization_weight"] = updated


def _edit_rollout_dicts(
    rollout: Dict[str, Any],
    *,
    activation_distance: Optional[float],
    self_collision_check: bool,
) -> None:
    def visit(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "scene_collision_cfg" and isinstance(value, dict):
                    if activation_distance is not None:
                        value["activation_distance"] = float(activation_distance)
                elif key == "self_collision_cfg" and isinstance(value, dict):
                    if not self_collision_check:
                        weight = value.get("weight")
                        if isinstance(weight, list):
                            value["weight"] = [0.0 for _ in weight]
                        else:
                            value["weight"] = 0.0
                else:
                    visit(value)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    visit(rollout)


def _build_optimizer_configs(
    optimizer_dicts: List[Dict[str, Any]],
    override_optimizer_num_iters: Dict[str, Optional[int]],
    store_debug: bool,
) -> List[OptimizerConfig]:
    configs: List[OptimizerConfig] = []
    for index, opt_dict in enumerate(optimizer_dicts):
        raw_optimizer = opt_dict["optimizer"]
        solver_type = _string(
            raw_optimizer.get("solver_type"), f"optimizer_configs[{index}].solver_type"
        )
        solver_name_value = raw_optimizer.get("solver_name", solver_type)
        solver_name = _string(
            solver_name_value, f"optimizer_configs[{index}].solver_name"
        )
        num_iters = _integer(
            raw_optimizer.get("num_iters", 1),
            f"optimizer_configs[{index}].num_iters",
            minimum=1,
        )
        inner_value = raw_optimizer.get("inner_iters")
        inner_iters = (
            None
            if inner_value is None
            else _integer(
                inner_value, f"optimizer_configs[{index}].inner_iters", minimum=1
            )
        )
        raw = copy.deepcopy(raw_optimizer)
        raw["store_debug"] = bool(store_debug)
        config = OptimizerConfig(
            solver_type=solver_type,
            solver_name=solver_name,
            num_iters=num_iters,
            inner_iters=inner_iters,
            store_debug=bool(store_debug),
            raw=raw,
        )
        configs.append(config)
    matched: set[str] = set()
    for opt_cfg in configs:
        if opt_cfg.solver_name in override_optimizer_num_iters:
            override = override_optimizer_num_iters[opt_cfg.solver_name]
            if override is not None:
                opt_cfg.update_niters(override)
                matched.add(opt_cfg.solver_name)
    unmatched = sorted(
        key
        for key, value in override_optimizer_num_iters.items()
        if value is not None and key not in matched
    )
    if unmatched:
        available = [cfg.solver_name for cfg in configs]
        raise value_error(
            "override_optimizer_num_iters",
            f"no configured optimizer matches keys {unmatched}; configured optimizer names "
            f"are {available}",
        )
    return configs


def build_solver_core_cfg(
    *,
    symbol: str,
    robot_config: RobotCfg,
    optimizer_dicts: List[Dict[str, Any]],
    metrics_rollout_dict: Dict[str, Any],
    transition_model_dict: Dict[str, Any],
    scene_model_dict: Optional[Dict[str, Any]],
    device_cfg: DeviceCfg,
    collision_cache: Optional[Dict[str, int]],
    self_collision_check: bool,
    optimizer_collision_activation_distance: float,
    use_cuda_graph: bool,
    random_seed: int,
    store_debug: bool,
    override_optimizer_num_iters: Dict[str, Optional[int]],
    transition_model_config_instance_type: object,
    cost_manager_config_instance_type: object,
) -> SolverCoreCfg:
    _validate_instance_type(
        transition_model_config_instance_type,
        RobotStateTransitionCfg,
        "transition_model_config_instance_type",
        symbol,
    )
    _validate_instance_type(
        cost_manager_config_instance_type,
        RobotCostManagerCfg,
        "cost_manager_config_instance_type",
        symbol,
    )
    transition_model_cfg = RobotStateTransitionCfg.from_dict(
        transition_model_dict["transition_model_cfg"], robot_config, device_cfg
    )
    optimizer_configs = _build_optimizer_configs(
        optimizer_dicts, override_optimizer_num_iters, store_debug
    )
    optimizer_rollouts: List[RobotRolloutCfg] = []
    for opt_dict in optimizer_dicts:
        rollout = copy.deepcopy(opt_dict["rollout"])
        rollout["transition_model_cfg"] = copy.deepcopy(
            transition_model_dict["transition_model_cfg"]
        )
        _edit_rollout_dicts(
            rollout,
            activation_distance=optimizer_collision_activation_distance,
            self_collision_check=self_collision_check,
        )
        optimizer_rollouts.append(
            RobotRolloutCfg(
                data=rollout,
                transition_model_cfg=transition_model_cfg,
                robot_config=robot_config,
                device_cfg=device_cfg,
            )
        )
    metrics_rollout = copy.deepcopy(metrics_rollout_dict["rollout"])
    metrics_rollout["transition_model_cfg"] = copy.deepcopy(
        transition_model_dict["transition_model_cfg"]
    )
    _edit_rollout_dicts(
        metrics_rollout,
        activation_distance=None,
        self_collision_check=self_collision_check,
    )
    metrics_cfg = RobotRolloutCfg(
        data=metrics_rollout,
        transition_model_cfg=transition_model_cfg,
        robot_config=robot_config,
        device_cfg=device_cfg,
    )
    scene_collision_cfg = None
    if scene_model_dict is not None:
        scene_collision_cfg = SceneCollisionCfg(
            device_cfg=device_cfg,
            scene_model=copy.deepcopy(scene_model_dict),
            cache=copy.deepcopy(collision_cache),
        )
    core_cfg = SolverCoreCfg(
        metrics_rollout_config=metrics_cfg,
        optimizer_rollout_configs=optimizer_rollouts,
        optimizer_configs=optimizer_configs,
        scene_collision_cfg=scene_collision_cfg,
        device_cfg=device_cfg,
        use_cuda_graph=use_cuda_graph,
        random_seed=random_seed,
        store_debug=store_debug,
        collision_cache=copy.deepcopy(collision_cache),
        transition_model_cfg=transition_model_cfg,
    )
    return core_cfg


def _normalize_rank_weight(
    value: Optional[float],
    tolerance: float,
    name: str,
    tolerance_name: str,
) -> float:
    if value is None:
        if tolerance <= 0.0:
            raise value_error(
                name, f"{tolerance_name} must be positive for normalized ranking weight"
            )
        computed = 1.0 / tolerance
        if not math.isfinite(computed):
            raise value_error(name, "normalized ranking weight is not finite")
        return computed
    return _finite_float(value, name, nonnegative=True)


@dataclass
class IKSolverCfg:
    """Configuration specific to the Inverse Kinematics solver."""

    core_cfg: SolverCoreCfg
    robot_config: RobotCfg
    max_batch_size: int = 1
    multi_env: bool = False
    max_goalset: int = 1
    num_seeds: int = 32
    position_tolerance: float = 0.005
    orientation_tolerance: float = 0.05
    optimizer_collision_activation_distance: float = 0.0025
    non_terminal_tool_pose_weight_factor: float = 0.0
    success_requires_convergence: bool = True
    override_iters_for_multi_link_ik: Optional[int] = None
    use_lm_seed: bool = True
    exit_early: bool = True
    exit_early_batch_success_threshold: float = 1.0
    optimization_dt: Optional[float] = None
    seed_position_weight: float = 1.0
    seed_orientation_weight: float = 1.0
    seed_velocity_weight: float = 0.0
    seed_acceleration_weight: float = 0.0
    seed_solver_num_seeds: int = 64
    self_collision_check: bool = True
    position_rank_weight: float = 200.0
    orientation_rank_weight: float = 20.0
    cspace_rank_weight: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.core_cfg, SolverCoreCfg):
            raise value_error("IKSolverCfg.core_cfg", "must be a SolverCoreCfg instance")
        if not isinstance(self.robot_config, RobotCfg):
            raise value_error("IKSolverCfg.robot_config", "must be a RobotCfg instance")
        self.max_batch_size = _integer(self.max_batch_size, "max_batch_size", minimum=1)
        self.multi_env = _bool(self.multi_env, "multi_env")
        self.max_goalset = _integer(self.max_goalset, "max_goalset", minimum=1)
        self.num_seeds = _integer(self.num_seeds, "num_seeds", minimum=1)
        self.position_tolerance = _finite_float(
            self.position_tolerance, "position_tolerance", positive=True
        )
        self.orientation_tolerance = _finite_float(
            self.orientation_tolerance, "orientation_tolerance", positive=True
        )
        self.optimizer_collision_activation_distance = _finite_float(
            self.optimizer_collision_activation_distance,
            "optimizer_collision_activation_distance",
            nonnegative=True,
        )
        self.non_terminal_tool_pose_weight_factor = _finite_float(
            self.non_terminal_tool_pose_weight_factor,
            "non_terminal_tool_pose_weight_factor",
            nonnegative=True,
        )
        self.success_requires_convergence = _bool(
            self.success_requires_convergence, "success_requires_convergence"
        )
        if self.override_iters_for_multi_link_ik is not None:
            self.override_iters_for_multi_link_ik = _integer(
                self.override_iters_for_multi_link_ik,
                "override_iters_for_multi_link_ik",
                minimum=1,
            )
        self.use_lm_seed = _bool(self.use_lm_seed, "use_lm_seed")
        self.exit_early = _bool(self.exit_early, "exit_early")
        self.exit_early_batch_success_threshold = _finite_float(
            self.exit_early_batch_success_threshold,
            "exit_early_batch_success_threshold",
            positive=True,
        )
        if self.exit_early_batch_success_threshold > 1.0:
            raise value_error(
                "exit_early_batch_success_threshold", "must be in (0, 1]"
            )
        if self.optimization_dt is not None:
            self.optimization_dt = _finite_float(
                self.optimization_dt, "optimization_dt", positive=True
            )
        self.seed_position_weight = _finite_float(
            self.seed_position_weight, "seed_position_weight", nonnegative=True
        )
        self.seed_orientation_weight = _finite_float(
            self.seed_orientation_weight, "seed_orientation_weight", nonnegative=True
        )
        self.seed_velocity_weight = _finite_float(
            self.seed_velocity_weight, "seed_velocity_weight", nonnegative=True
        )
        self.seed_acceleration_weight = _finite_float(
            self.seed_acceleration_weight, "seed_acceleration_weight", nonnegative=True
        )
        self.seed_solver_num_seeds = _integer(
            self.seed_solver_num_seeds, "seed_solver_num_seeds", minimum=1
        )
        self.self_collision_check = _bool(self.self_collision_check, "self_collision_check")
        self.position_rank_weight = _finite_float(
            self.position_rank_weight, "position_rank_weight", nonnegative=True
        )
        self.orientation_rank_weight = _finite_float(
            self.orientation_rank_weight, "orientation_rank_weight", nonnegative=True
        )
        self.cspace_rank_weight = _finite_float(
            self.cspace_rank_weight, "cspace_rank_weight", nonnegative=True
        )

    @property
    def device_cfg(self) -> DeviceCfg:
        return self.core_cfg.device_cfg

    @property
    def use_cuda_graph(self) -> bool:
        return self.core_cfg.use_cuda_graph

    @property
    def random_seed(self) -> int:
        return self.core_cfg.random_seed

    @property
    def store_debug(self) -> bool:
        return self.core_cfg.store_debug

    @property
    def scene_collision_cfg(self):
        return self.core_cfg.scene_collision_cfg

    @property
    def optimizer_configs(self):
        return self.core_cfg.optimizer_configs

    @property
    def optimizer_rollout_configs(self):
        return self.core_cfg.optimizer_rollout_configs

    @property
    def metrics_rollout_config(self):
        return self.core_cfg.metrics_rollout_config

    @staticmethod
    def create(
        robot: Union[str, Dict[str, Any], RobotCfg],
        optimizer_configs: List[Union[str, Dict[str, Any]]] = [
            "ik/particle_ik.yml",
            "ik/lbfgs_ik.yml",
        ],
        metrics_rollout: Union[str, Dict[str, Any]] = "metrics_base.yml",
        transition_model: Union[str, Dict[str, Any]] = "ik/transition_ik.yml",
        scene_model: Optional[Union[str, Dict[str, Any]]] = None,
        collision_cache: Optional[Dict[str, int]] = None,
        self_collision_check: bool = True,
        device_cfg: DeviceCfg = DeviceCfg(),
        num_seeds: int = 32,
        position_tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        use_cuda_graph: bool = True,
        random_seed: int = 123,
        optimizer_collision_activation_distance: float = 0.0025,
        store_debug: bool = False,
        override_optimizer_num_iters: Dict[str, Optional[int]] = {
            "particle": None,
            "lbfgs": None,
        },
        transition_model_config_instance_type: Type[
            RobotStateTransitionCfg
        ] = RobotStateTransitionCfg,
        cost_manager_config_instance_type: Type[
            RobotCostManagerCfg
        ] = RobotCostManagerCfg,
        override_iters_for_multi_link_ik: Optional[int] = None,
        optimization_dt: Optional[float] = None,
        load_collision_spheres: bool = True,
        velocity_regularization_weight: Optional[float] = None,
        acceleration_regularization_weight: Optional[float] = None,
        success_requires_convergence: bool = True,
        seed_position_weight: float = 1.0,
        seed_orientation_weight: float = 1.0,
        seed_velocity_weight: float = 0.0,
        seed_acceleration_weight: float = 0.0,
        seed_solver_num_seeds: int = 32,
        max_batch_size: int = 1,
        multi_env: bool = False,
        max_goalset: int = 1,
        position_rank_weight: Optional[float] = None,
        orientation_rank_weight: Optional[float] = None,
        cspace_rank_weight: float = 1.0,
    ) -> "IKSolverCfg":
        """Create an IKSolverCfg from YAML paths, mappings, or RobotCfg."""
        _validate_instance_type(
            transition_model_config_instance_type,
            RobotStateTransitionCfg,
            "transition_model_config_instance_type",
            "IKSolverCfg",
        )
        _validate_instance_type(
            cost_manager_config_instance_type,
            RobotCostManagerCfg,
            "cost_manager_config_instance_type",
            "IKSolverCfg",
        )
        store_debug = _validate_store_debug(store_debug, "IKSolverCfg")
        if not isinstance(device_cfg, DeviceCfg):
            raise value_error("IKSolverCfg.create(device_cfg)", "must be a DeviceCfg instance")
        num_seeds = _integer(num_seeds, "num_seeds", minimum=1)
        position_tolerance = _finite_float(
            position_tolerance, "position_tolerance", positive=True
        )
        orientation_tolerance = _finite_float(
            orientation_tolerance, "orientation_tolerance", positive=True
        )
        use_cuda_graph = _bool(use_cuda_graph, "use_cuda_graph")
        random_seed = _integer(random_seed, "random_seed", minimum=0)
        activation_distance = _finite_float(
            optimizer_collision_activation_distance,
            "optimizer_collision_activation_distance",
            nonnegative=True,
        )
        self_collision_check = _bool(self_collision_check, "self_collision_check")
        load_collision_spheres = _bool(load_collision_spheres, "load_collision_spheres")
        success_requires_convergence = _bool(
            success_requires_convergence, "success_requires_convergence"
        )
        seed_position_weight = _finite_float(
            seed_position_weight, "seed_position_weight", nonnegative=True
        )
        seed_orientation_weight = _finite_float(
            seed_orientation_weight, "seed_orientation_weight", nonnegative=True
        )
        seed_velocity_weight = _finite_float(
            seed_velocity_weight, "seed_velocity_weight", nonnegative=True
        )
        seed_acceleration_weight = _finite_float(
            seed_acceleration_weight, "seed_acceleration_weight", nonnegative=True
        )
        seed_solver_num_seeds = _integer(
            seed_solver_num_seeds, "seed_solver_num_seeds", minimum=1
        )
        max_batch_size = _integer(max_batch_size, "max_batch_size", minimum=1)
        multi_env = _bool(multi_env, "multi_env")
        max_goalset = _integer(max_goalset, "max_goalset", minimum=1)
        cspace_rank_weight = _finite_float(
            cspace_rank_weight, "cspace_rank_weight", nonnegative=True
        )
        position_rank_value = _normalize_rank_weight(
            position_rank_weight,
            position_tolerance,
            "position_rank_weight",
            "position_tolerance",
        )
        orientation_rank_value = _normalize_rank_weight(
            orientation_rank_weight,
            orientation_tolerance,
            "orientation_rank_weight",
            "orientation_tolerance",
        )
        if override_iters_for_multi_link_ik is not None:
            override_iters_for_multi_link_ik = _integer(
                override_iters_for_multi_link_ik,
                "override_iters_for_multi_link_ik",
                minimum=1,
            )
        if optimization_dt is not None:
            optimization_dt = _finite_float(optimization_dt, "optimization_dt", positive=True)
        if velocity_regularization_weight is not None:
            velocity_regularization_weight = _finite_float(
                velocity_regularization_weight,
                "velocity_regularization_weight",
                nonnegative=True,
            )
        if acceleration_regularization_weight is not None:
            acceleration_regularization_weight = _finite_float(
                acceleration_regularization_weight,
                "acceleration_regularization_weight",
                nonnegative=True,
            )
        overrides = validate_override_num_iters(override_optimizer_num_iters)
        collision_cache_value = validate_collision_cache(collision_cache)
        num_envs = max_batch_size if multi_env else 1
        robot_config = resolve_robot_config(
            robot,
            device_cfg,
            load_collision_spheres=load_collision_spheres,
            num_envs=num_envs,
        )
        optimizer_dicts, metrics_dict, transition_dict, scene_dict = resolve_task_configs(
            optimizer_configs, metrics_rollout, transition_model, scene_model
        )
        _apply_regularization_weights(
            optimizer_dicts,
            velocity_regularization_weight,
            acceleration_regularization_weight,
        )
        core_cfg = build_solver_core_cfg(
            symbol="IKSolverCfg",
            robot_config=robot_config,
            optimizer_dicts=optimizer_dicts,
            metrics_rollout_dict=metrics_dict,
            transition_model_dict=transition_dict,
            scene_model_dict=scene_dict,
            device_cfg=device_cfg,
            collision_cache=collision_cache_value,
            self_collision_check=self_collision_check,
            optimizer_collision_activation_distance=activation_distance,
            use_cuda_graph=use_cuda_graph,
            random_seed=random_seed,
            store_debug=store_debug,
            override_optimizer_num_iters=overrides,
            transition_model_config_instance_type=transition_model_config_instance_type,
            cost_manager_config_instance_type=cost_manager_config_instance_type,
        )
        return IKSolverCfg(
            core_cfg=core_cfg,
            robot_config=robot_config,
            max_batch_size=max_batch_size,
            multi_env=multi_env,
            max_goalset=max_goalset,
            num_seeds=num_seeds,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            optimizer_collision_activation_distance=activation_distance,
            success_requires_convergence=success_requires_convergence,
            override_iters_for_multi_link_ik=override_iters_for_multi_link_ik,
            optimization_dt=optimization_dt,
            seed_position_weight=seed_position_weight,
            seed_orientation_weight=seed_orientation_weight,
            seed_velocity_weight=seed_velocity_weight,
            seed_acceleration_weight=seed_acceleration_weight,
            seed_solver_num_seeds=seed_solver_num_seeds,
            self_collision_check=self_collision_check,
            position_rank_weight=position_rank_value,
            orientation_rank_weight=orientation_rank_value,
            cspace_rank_weight=cspace_rank_weight,
        )


InverseKinematicsCfg = IKSolverCfg


def _robot_config_json(config: IKSolverCfg) -> str:
    robot_config = config.robot_config
    if not isinstance(robot_config, RobotCfg) or not isinstance(
        robot_config.kinematics, KinematicsCfg
    ):
        raise value_error(
            "InverseKinematics.config",
            "robot_config must carry a KinematicsCfg",
        )
    loader = robot_config.kinematics.generator_config
    if loader is None:
        raise value_error(
            "InverseKinematics.config",
            "robot_config.kinematics.generator_config is required to build the native solver",
        )
    return _loader_config_json(loader)


def _initial_scene_config(config: IKSolverCfg) -> Any:
    scene_cfg = getattr(config.core_cfg, "scene_collision_cfg", None)
    if scene_cfg is None:
        return None
    scene_model = getattr(scene_cfg, "scene_model", None)
    if scene_model is None:
        return None
    if isinstance(scene_model, dict):
        from .scene import Scene

        return Scene.create(copy.deepcopy(scene_model))
    return scene_model


def _lbfgs_iterations(config: IKSolverCfg) -> int:
    for optimizer in config.optimizer_configs:
        solver_type = str(getattr(optimizer, "solver_type", "")).lower()
        solver_name = str(getattr(optimizer, "solver_name", "")).lower()
        if "lbfgs" in solver_type or "lbfgs" in solver_name:
            return max(1, int(optimizer.num_iters))
    return 30


def _matrix_payload(value: Any, name: str) -> List[float]:
    array = as_numpy(value, name=name)
    if array.shape != (3, 3):
        raise value_error(name, f"expected shape (3, 3), got {tuple(array.shape)}")
    return array.reshape(-1).tolist()


def _vector_payload(value: Any, name: str, length: int) -> List[float]:
    array = as_numpy(value, name=name)
    flat = array.reshape(-1)
    if flat.size != length:
        raise value_error(
            name, f"expected {length} values, got shape {tuple(array.shape)}"
        )
    return flat.tolist()


def _criteria_scalar(value: Any, name: str) -> float:
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise value_error(name, f"expected a finite scalar, got {value!r}") from error
    if raw.dtype.kind not in ("b", "i", "u", "f"):
        raise value_error(name, f"expected a numeric scalar, got dtype {raw.dtype}")
    flat = raw.reshape(-1)
    if flat.size != 1:
        raise value_error(
            name, f"expected a single value, got shape {tuple(raw.shape)}"
        )
    number = float(flat[0])
    if not math.isfinite(number):
        raise value_error(name, f"expected a finite value, got {value!r}")
    return number


def _tool_pose_criteria_payload(criteria: ToolPoseCriteria) -> List[float]:
    payload: List[float] = []
    for name in (
        "terminal_position_projector",
        "terminal_rotation_projector",
        "path_position_projector",
        "path_rotation_projector",
    ):
        payload.extend(
            _matrix_payload(getattr(criteria, name), f"ToolPoseCriteria.{name}")
        )
    for name in (
        "terminal_position_axis_scale",
        "terminal_rotation_axis_scale",
        "path_position_axis_scale",
        "path_rotation_axis_scale",
    ):
        payload.extend(
            _vector_payload(
                getattr(criteria, name), f"ToolPoseCriteria.{name}", 3
            )
        )
    for name in ("terminal_tolerance", "path_tolerance"):
        payload.extend(
            _vector_payload(getattr(criteria, name), f"ToolPoseCriteria.{name}", 2)
        )
    payload.append(
        _flag_value(
            criteria.enforce_terminal_tolerance,
            "ToolPoseCriteria.enforce_terminal_tolerance",
        )
    )
    payload.append(
        _flag_value(
            criteria.enforce_path_tolerance,
            "ToolPoseCriteria.enforce_path_tolerance",
        )
    )
    frame = _criteria_scalar(criteria.error_frame, "ToolPoseCriteria.error_frame")
    frame_value = int(round(frame))
    if frame_value not in (0, 1):
        raise value_error(
            "ToolPoseCriteria.error_frame",
            f"expected 0 (world) or 1 (goal), got {frame_value}",
        )
    payload.append(float(frame_value))
    return payload


def _flag_value(value: Any, name: str) -> float:
    return 1.0 if _criteria_scalar(value, name) > 0.5 else 0.0


def _relative_criteria_payload(criteria: ToolRelativeTransformCriteria) -> List[float]:
    payload: List[float] = []
    for name in ("position_projector", "rotation_projector"):
        payload.extend(
            _matrix_payload(
                getattr(criteria, name), f"ToolRelativeTransformCriteria.{name}"
            )
        )
    for name in ("position_axis_scale", "rotation_axis_scale"):
        payload.extend(
            _vector_payload(
                getattr(criteria, name), f"ToolRelativeTransformCriteria.{name}", 3
            )
        )
    payload.extend(
        _vector_payload(
            criteria.tolerance, "ToolRelativeTransformCriteria.tolerance", 2
        )
    )
    return payload


def _velocity_limit_payload(criteria: ToolVelocityLimitCriteria) -> List[float]:
    payload: List[float] = []
    for name in ("linear_projector", "angular_projector"):
        payload.extend(
            _matrix_payload(
                getattr(criteria, name), f"ToolVelocityLimitCriteria.{name}"
            )
        )
    for name in ("linear_axis_scale", "angular_axis_scale"):
        payload.extend(
            _vector_payload(
                getattr(criteria, name), f"ToolVelocityLimitCriteria.{name}", 3
            )
        )
    payload.append(
        _criteria_scalar(
            criteria.max_linear_speed, "ToolVelocityLimitCriteria.max_linear_speed"
        )
    )
    payload.append(
        _criteria_scalar(
            criteria.max_angular_speed,
            "ToolVelocityLimitCriteria.max_angular_speed",
        )
    )
    return payload


def _clone_result_field(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.copy()
    clone = getattr(value, "clone", None)
    if callable(clone):
        return clone()
    if isinstance(value, dict):
        return {key: _clone_result_field(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_result_field(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_result_field(item) for item in value)
    return copy.deepcopy(value)


@dataclass
class IKSolverResult:
    """Result of one inverse-kinematics solve."""

    success: Any
    solution: Optional[Any] = None
    js_solution: Optional[JointState] = None
    position_error: Optional[Any] = None
    rotation_error: Optional[Any] = None
    cspace_error: Optional[Any] = None
    goalset_index: Optional[Any] = None
    solve_time: float = 0.0
    total_time: float = 0.0
    debug_info: Dict[str, Any] = field(default_factory=dict)
    optimized_seeds: Optional[Any] = None
    metrics: Optional[Any] = None
    position_tolerance: float = 0.0
    orientation_tolerance: float = 0.0
    seed_rank: Optional[Any] = None
    seed_cost: Optional[Any] = None
    batch_size: int = 0
    num_seeds: int = 0
    total_cost_reshaped: Optional[Any] = None
    solution_state: Optional[Any] = None
    feasible: Optional[Any] = None

    def clone(self) -> "IKSolverResult":
        """Return an independent copy of this result."""
        values = {
            item.name: _clone_result_field(getattr(self, item.name))
            for item in dataclass_fields(self)
        }
        return IKSolverResult(**values)

    def copy_successful_solutions(self, other: "IKSolverResult") -> None:
        """Copy successful ``(batch, seed)`` entries from ``other`` into self."""
        if not isinstance(other, IKSolverResult):
            raise value_error(
                "IKSolverResult.copy_successful_solutions",
                f"expected an IKSolverResult, got {type(other).__name__}",
            )
        if self.success is None:
            raise value_error(
                "IKSolverResult.copy_successful_solutions", "success is not set"
            )
        if other.success is None:
            raise value_error(
                "IKSolverResult.copy_successful_solutions",
                "other.success is not set",
            )
        self_success = np.asarray(self.success)
        other_success = np.asarray(other.success).astype(bool)
        if self_success.shape != other_success.shape or self_success.ndim != 2:
            raise value_error(
                "IKSolverResult.copy_successful_solutions",
                f"success shapes must match as 2D, got {self_success.shape} and {other_success.shape}",
            )
        if self_success.dtype != np.bool_:
            self_success = self_success.astype(bool)
            self.success = self_success
        rows, columns = np.nonzero(other_success)
        self_success[rows, columns] = True
        for name in (
            "position_error",
            "rotation_error",
            "goalset_index",
            "seed_cost",
            "feasible",
            "solution",
            "optimized_seeds",
            "seed_rank",
            "total_cost_reshaped",
        ):
            destination = getattr(self, name)
            source = getattr(other, name)
            if destination is None or source is None:
                continue
            destination_array = np.asarray(destination)
            source_array = np.asarray(source)
            if destination_array.shape != source_array.shape:
                raise value_error(
                    "IKSolverResult.copy_successful_solutions",
                    f"{name}.shape: {destination_array.shape} != {source_array.shape}",
                )
            if destination_array.ndim < 2:
                raise value_error(
                    "IKSolverResult.copy_successful_solutions",
                    f"{name} must have at least two axes, got shape {destination_array.shape}",
                )
            destination_array[rows, columns] = source_array[rows, columns]
        if self.js_solution is not None and other.js_solution is not None:
            if not isinstance(self.js_solution, JointState) or not isinstance(
                other.js_solution, JointState
            ):
                raise value_error(
                    "IKSolverResult.copy_successful_solutions",
                    "js_solution must be a JointState on both results",
                )
            for name in ("position", "velocity", "acceleration", "jerk"):
                destination = getattr(self.js_solution, name, None)
                source = getattr(other.js_solution, name, None)
                if destination is None or source is None:
                    continue
                destination_array = np.asarray(destination)
                source_array = np.asarray(source)
                if destination_array.shape != source_array.shape:
                    raise value_error(
                        "IKSolverResult.copy_successful_solutions",
                        f"js_solution.{name}.shape mismatch",
                    )
                if destination_array.ndim >= 2:
                    destination_array[rows, columns] = source_array[rows, columns]
        return None

    def copy_at_batch_indices(self, other: "IKSolverResult", mask: Any) -> None:
        """Overwrite batch slices selected by ``mask`` from ``other``."""
        if not isinstance(other, IKSolverResult):
            raise value_error(
                "IKSolverResult.copy_at_batch_indices",
                f"expected an IKSolverResult, got {type(other).__name__}",
            )
        mask_array = np.asarray(mask)
        if mask_array.dtype != np.bool_:
            if mask_array.dtype.kind in ("i", "u") and bool(
                np.all((mask_array == 0) | (mask_array == 1))
            ):
                mask_array = mask_array.astype(bool)
            else:
                raise value_error(
                    "IKSolverResult.copy_at_batch_indices.mask",
                    f"mask must be boolean, got dtype {mask_array.dtype}",
                )
        if mask_array.ndim != 1:
            raise value_error(
                "IKSolverResult.copy_at_batch_indices.mask",
                f"mask must be 1D, got shape {mask_array.shape}",
            )
        for name in (
            "success",
            "solution",
            "position_error",
            "rotation_error",
            "cspace_error",
            "goalset_index",
            "feasible",
            "optimized_seeds",
            "total_cost_reshaped",
            "seed_rank",
            "seed_cost",
        ):
            destination = getattr(self, name)
            source = getattr(other, name)
            if destination is None or source is None:
                continue
            destination_array = np.asarray(destination)
            source_array = np.asarray(source)
            if (
                destination_array.shape != source_array.shape
                or destination_array.ndim == 0
                or destination_array.shape[0] != mask_array.size
            ):
                continue
            destination_array[mask_array] = source_array[mask_array]
        if self.js_solution is not None and other.js_solution is not None:
            if isinstance(self.js_solution, JointState) and isinstance(
                other.js_solution, JointState
            ):
                for name in ("position", "velocity", "acceleration", "jerk", "dt"):
                    destination = getattr(self.js_solution, name, None)
                    source = getattr(other.js_solution, name, None)
                    if destination is None or source is None:
                        continue
                    destination_array = np.asarray(destination)
                    source_array = np.asarray(source)
                    if (
                        destination_array.shape == source_array.shape
                        and destination_array.ndim >= 1
                        and destination_array.shape[0] == mask_array.size
                    ):
                        destination_array[mask_array] = source_array[mask_array]
        return None


InverseKinematicsResult = IKSolverResult


class _SolverCoreFacade:
    """Attribute view over the native solver for the Python ``core`` attribute."""

    def __init__(self, solver: "IKSolver") -> None:
        self._solver = solver

    def __getattr__(self, name: str) -> Any:
        return getattr(self._solver, name)


class _SeedIkSolverFacade:
    """Native-backed view for the Python ``seed_ik_solver`` attribute."""

    def __init__(self, solver: "IKSolver") -> None:
        self._solver = solver

    @property
    def use_cuda_graph(self) -> bool:
        return bool(self._solver.config.use_cuda_graph)

    def reset_seed(self) -> None:
        self._solver.reset_seed()

    def update_tool_pose_criteria(self, tool_pose_criteria: Dict[str, ToolPoseCriteria]) -> None:
        self._solver.update_tool_pose_criteria(tool_pose_criteria)

    def destroy(self) -> None:
        return None


class IKSolver:
    """Inverse-kinematics solver backed by the Rust solver core."""

    def __init__(
        self,
        config: IKSolverCfg,
        scene_collision_checker: Optional[Any] = None,
    ) -> None:
        if not isinstance(config, IKSolverCfg):
            raise value_error(
                "InverseKinematics.config",
                f"expected an IKSolverCfg, got {type(config).__name__}",
            )
        if scene_collision_checker is not None:
            raise not_implemented_error(
                "InverseKinematics.scene_collision_checker",
                "[OUT_OF_SCOPE_INTERNALS] external SceneCollision objects are not "
                "supported in stage 1; configure scene_model or call update_world",
            )
        self._destroyed = True
        self.config = config
        self._kinematics: Optional[Kinematics] = None
        self.core = _SolverCoreFacade(self)
        self.seed_ik_solver = (
            _SeedIkSolverFacade(self) if bool(config.use_lm_seed) else None
        )
        tool_count = len(config.robot_config.kinematics.tool_frames)
        lm_iterations = 16 if tool_count <= 1 else (20 if tool_count == 2 else 30)
        lbfgs_iterations = _lbfgs_iterations(config)
        if (
            config.override_iters_for_multi_link_ik is not None
            and tool_count > 1
        ):
            lbfgs_iterations = max(
                lbfgs_iterations, int(config.override_iters_for_multi_link_ik)
            )
        self._native = _native.NativeIkSolver(
            _robot_config_json(config),
            int(config.max_batch_size),
            int(config.max_goalset),
            int(config.num_seeds),
            float(config.position_tolerance),
            float(config.orientation_tolerance),
            float(config.optimizer_collision_activation_distance),
            float(config.seed_position_weight),
            float(config.seed_orientation_weight),
            bool(config.self_collision_check),
            bool(config.success_requires_convergence),
            bool(config.exit_early),
            float(config.exit_early_batch_success_threshold),
            float(config.position_rank_weight),
            float(config.orientation_rank_weight),
            float(config.cspace_rank_weight),
            int(config.random_seed),
            lm_iterations,
            lbfgs_iterations,
            5000.0,
            5000.0,
        )
        self._destroyed = False
        initial_scene = _initial_scene_config(config)
        if initial_scene is not None:
            self.update_world(initial_scene)

    def _ensure_alive(self) -> None:
        if self._destroyed:
            raise runtime_error(
                "InverseKinematics",
                "native handle has been destroyed",
            )

    def _get_kinematics(self) -> Kinematics:
        if self._kinematics is None:
            self._kinematics = Kinematics(self.config.robot_config.kinematics)
        return self._kinematics

    def _build_result(self, raw: Dict[str, Any], elapsed: float) -> IKSolverResult:
        success = np.ascontiguousarray(raw["success"], dtype=bool)
        solution = np.ascontiguousarray(raw["solution"], dtype=np.float32)
        full_solution = np.ascontiguousarray(raw["full_solution"], dtype=np.float32)
        full_names = list(raw["full_joint_names"])
        js_solution = JointState.from_position(full_solution, joint_names=full_names)
        batch_size = int(raw["batch_size"])
        num_seeds = int(raw["num_seeds"])
        seed_index = np.ascontiguousarray(raw["seed_index"], dtype=np.int64)
        batch_offsets = (np.arange(batch_size, dtype=np.int64) * num_seeds)[:, None]
        debug_info: Dict[str, Any] = {
            "seed_idx": seed_index + batch_offsets,
            "seed_index": seed_index.copy(),
        }
        return IKSolverResult(
            success=success,
            solution=solution,
            js_solution=js_solution,
            position_error=np.ascontiguousarray(raw["position_error"], dtype=np.float32),
            rotation_error=np.ascontiguousarray(raw["rotation_error"], dtype=np.float32),
            cspace_error=None,
            goalset_index=np.ascontiguousarray(raw["goalset_index"], dtype=np.int64),
            solve_time=float(elapsed),
            total_time=float(elapsed),
            debug_info=debug_info,
            optimized_seeds=np.ascontiguousarray(raw["optimized_seeds"], dtype=np.float32),
            metrics=None,
            position_tolerance=float(self.config.position_tolerance),
            orientation_tolerance=float(self.config.orientation_tolerance),
            seed_rank=None,
            seed_cost=np.ascontiguousarray(raw["seed_cost"], dtype=np.float32),
            batch_size=batch_size,
            num_seeds=num_seeds,
            total_cost_reshaped=None,
            solution_state=None,
            feasible=np.ascontiguousarray(raw["feasible"], dtype=bool),
        )

    @property
    def kinematics(self) -> Kinematics:
        self._ensure_alive()
        return self._get_kinematics()

    @property
    def action_dim(self) -> int:
        self._ensure_alive()
        return int(self._native.dof)

    @property
    def action_horizon(self) -> int:
        self._ensure_alive()
        transition = getattr(self.config.core_cfg, "transition_model_cfg", None)
        if transition is None:
            return 1
        return int(transition.native_horizon)

    @property
    def joint_names(self) -> List[str]:
        self._ensure_alive()
        return list(self._native.joint_names)

    @property
    def tool_frames(self) -> List[str]:
        self._ensure_alive()
        return list(self._native.tool_frames)

    @property
    def default_joint_position(self) -> np.ndarray:
        self._ensure_alive()
        return np.ascontiguousarray(
            self._get_kinematics().default_joint_position, dtype=np.float32
        )

    @property
    def default_joint_state(self) -> JointState:
        self._ensure_alive()
        return JointState.from_position(
            self.default_joint_position, joint_names=self.joint_names
        )

    @property
    def device_cfg(self) -> DeviceCfg:
        self._ensure_alive()
        return self.config.device_cfg

    @property
    def problem_batch_size(self) -> int:
        self._ensure_alive()
        return int(self._native.problem_batch_size)

    def _unsupported_property(self, name: str) -> Any:
        self._ensure_alive()
        raise not_implemented_error(
            f"InverseKinematics.{name}",
            "[OUT_OF_SCOPE_INTERNALS] Python SolverCore and rollout objects are "
            "not exposed by the stage-1 Rust IK solver",
        )

    @property
    def optimizer(self) -> Any:
        return self._unsupported_property("optimizer")

    @property
    def metrics_rollout(self) -> Any:
        return self._unsupported_property("metrics_rollout")

    @property
    def auxiliary_rollout(self) -> Any:
        return self._unsupported_property("auxiliary_rollout")

    @property
    def transition_model(self) -> Any:
        return self._unsupported_property("transition_model")

    @property
    def scene_collision_checker(self) -> Any:
        return self._unsupported_property("scene_collision_checker")

    @property
    def goal_registry_manager(self) -> Any:
        return self._unsupported_property("goal_registry_manager")

    @property
    def solve_state(self) -> Any:
        return self._unsupported_property("solve_state")

    @property
    def seed_manager(self) -> Any:
        return self._unsupported_property("seed_manager")

    def compute_kinematics(self, state: JointState) -> Any:
        self._ensure_alive()
        return self._get_kinematics().compute_kinematics(state)

    def get_active_js(self, full_js: JointState) -> JointState:
        self._ensure_alive()
        return self._get_kinematics().get_active_js(full_js)

    def get_full_js(self, active_js: JointState) -> JointState:
        self._ensure_alive()
        return self._get_kinematics().get_full_js(active_js)

    def get_all_rollout_instances(self, **kwargs: Any) -> Any:
        self._ensure_alive()
        raise not_implemented_error(
            "InverseKinematics.get_all_rollout_instances",
            "[OUT_OF_SCOPE_INTERNALS] Python RobotRollout instances are not exposed "
            "by the stage-1 Rust IK solver",
        )

    def sample_configs(
        self, num_samples: int, rejection_ratio: int = 10
    ) -> np.ndarray:
        self._ensure_alive()
        if isinstance(num_samples, bool) or not isinstance(
            num_samples, (int, np.integer)
        ):
            raise value_error(
                "InverseKinematics.sample_configs.num_samples",
                f"expected an integer, got {num_samples!r}",
            )
        num_samples = int(num_samples)
        rejection_ratio = _integer(
            rejection_ratio,
            "InverseKinematics.sample_configs.rejection_ratio",
            minimum=1,
        )
        if num_samples <= 0:
            return np.zeros((1, int(self._native.dof)), dtype=np.float32)
        return np.ascontiguousarray(
            self._native.sample_configs(num_samples, rejection_ratio),
            dtype=np.float32,
        )

    def update_link_inertial(
        self,
        link_name: str,
        mass: Optional[float] = None,
        com: Optional[Any] = None,
        inertia: Optional[Any] = None,
    ) -> None:
        self._ensure_alive()
        if not isinstance(link_name, str) or not link_name.strip():
            raise value_error(
                "InverseKinematics.update_link_inertial.link_name",
                f"expected a non-empty string, got {link_name!r}",
            )
        mass_value = None
        if mass is not None:
            mass_value = _finite_float(
                mass, "InverseKinematics.update_link_inertial.mass"
            )
        com_value = None
        if com is not None:
            com_value = _vector_payload(
                com, "InverseKinematics.update_link_inertial.com", 3
            )
        inertia_value = None
        if inertia is not None:
            inertia_value = _vector_payload(
                inertia, "InverseKinematics.update_link_inertial.inertia", 6
            )
        self._native.update_link_inertial(link_name, mass_value, com_value, inertia_value)
        return None

    def update_links_inertial(
        self, link_properties: Dict[str, Dict[str, Any]]
    ) -> None:
        self._ensure_alive()
        if not isinstance(link_properties, dict):
            raise value_error(
                "InverseKinematics.update_links_inertial.link_properties",
                f"expected a mapping, got {type(link_properties).__name__}",
            )
        if not link_properties:
            raise value_error(
                "InverseKinematics.update_links_inertial.link_properties",
                "link_properties cannot be empty",
            )
        payload = []
        for link_name, properties in link_properties.items():
            if not isinstance(link_name, str) or not link_name.strip():
                raise value_error(
                    "InverseKinematics.update_links_inertial.link_properties",
                    f"link names must be non-empty strings, got {link_name!r}",
                )
            if not isinstance(properties, dict):
                raise value_error(
                    "InverseKinematics.update_links_inertial.link_properties",
                    f"properties for link '{link_name}' must be a mapping, got "
                    f"{type(properties).__name__}",
                )
            if not properties:
                raise value_error(
                    "InverseKinematics.update_links_inertial.link_properties",
                    f"No properties specified for link '{link_name}'",
                )
            unknown = sorted(set(properties) - {"mass", "com", "inertia"})
            if unknown:
                raise value_error(
                    "InverseKinematics.update_links_inertial.link_properties",
                    f"unknown inertial properties {unknown} for link '{link_name}'",
                )
            mass_val = properties.get("mass")
            mass_value = (
                None
                if mass_val is None
                else _finite_float(
                    mass_val,
                    f"InverseKinematics.update_links_inertial['{link_name}'].mass",
                )
            )
            com_val = properties.get("com")
            com_value = (
                None
                if com_val is None
                else _vector_payload(
                    com_val,
                    f"InverseKinematics.update_links_inertial['{link_name}'].com",
                    3,
                )
            )
            inertia_val = properties.get("inertia")
            inertia_value = (
                None
                if inertia_val is None
                else _vector_payload(
                    inertia_val,
                    f"InverseKinematics.update_links_inertial['{link_name}'].inertia",
                    6,
                )
            )
            if mass_value is None and com_value is None and inertia_value is None:
                raise value_error(
                    "InverseKinematics.update_links_inertial.link_properties",
                    f"No properties specified for link '{link_name}'",
                )
            payload.append((link_name, mass_value, com_value, inertia_value))
        self._native.update_links_inertial(payload)
        return None

    def debug_dump(self, file_path: str) -> None:
        self._ensure_alive()
        raise not_implemented_error(
            "InverseKinematics.debug_dump",
            "[CUDA_ONLY] CUDA graph debug dump is not available on the stage-1 CPU "
            "backend",
        )

    def prepare_action_seeds(
        self,
        batch_size: int,
        num_seeds: int,
        seed_config: Optional[Any] = None,
        current_state: Optional[JointState] = None,
        seed_traj: Optional[Any] = None,
    ) -> np.ndarray:
        self._ensure_alive()
        batch_size = _integer(
            batch_size,
            "InverseKinematics.prepare_action_seeds.batch_size",
            minimum=1,
        )
        num_seeds = _integer(
            num_seeds,
            "InverseKinematics.prepare_action_seeds.num_seeds",
            minimum=1,
        )
        seed_array = None
        if seed_config is not None:
            seed_array = as_numpy(
                seed_config,
                name="InverseKinematics.prepare_action_seeds.seed_config",
            )
            if seed_array.ndim != 3:
                raise value_error(
                    "InverseKinematics.prepare_action_seeds.seed_config",
                    f"expected a 3D seed tensor, got shape {seed_array.shape}",
                )
        return np.ascontiguousarray(
            self._native.prepare_action_seeds(batch_size, num_seeds, seed_array),
            dtype=np.float32,
        )

    def prepare_trajectory_seeds(
        self,
        batch_size: int,
        num_seeds: int,
        current_state: JointState,
        seed_config: Optional[Any] = None,
        seed_traj: Optional[Any] = None,
    ) -> Any:
        self._ensure_alive()
        raise not_implemented_error(
            "InverseKinematics.prepare_trajectory_seeds",
            "[RUST_BLOCKED_ALGORITHM] trajectory seed generation is not implemented "
            "in the stage-1 Rust IK solver; use prepare_action_seeds",
        )

    def _validate_tool_frames(self, tool_frames: Optional[Any]) -> Optional[List[str]]:
        if tool_frames is None:
            return None
        if not isinstance(tool_frames, (list, tuple)):
            raise value_error(
                "InverseKinematics.tool_frames",
                f"expected a list of tool frames or None, got {type(tool_frames).__name__}",
            )
        frames: List[str] = []
        for frame in tool_frames:
            if not isinstance(frame, str) or not frame:
                raise value_error(
                    "InverseKinematics.tool_frames",
                    f"tool frame names must be non-empty strings, got {frame!r}",
                )
            frames.append(frame)
        return frames

    def enable_tool_pose_tracking(self, tool_frames: Optional[Any] = None) -> None:
        self._ensure_alive()
        self._native.enable_tool_pose_tracking(
            self._validate_tool_frames(tool_frames)
        )
        return None

    def disable_tool_pose_tracking(self, tool_frames: Optional[Any] = None) -> None:
        self._ensure_alive()
        self._native.disable_tool_pose_tracking(
            self._validate_tool_frames(tool_frames)
        )
        return None

    def enable_joint_position_tracking(self) -> None:
        self._ensure_alive()
        self._native.enable_joint_position_tracking()
        return None

    def disable_joint_position_tracking(self) -> None:
        self._ensure_alive()
        self._native.disable_joint_position_tracking()
        return None

    def reset_shape(self) -> None:
        self._ensure_alive()
        self._native.reset_shape()
        return None

    def reset_cuda_graph(self) -> None:
        self._ensure_alive()
        self._native.reset_cuda_graph()
        return None

    def update_tool_pose_criteria(
        self, tool_pose_criteria: Dict[str, ToolPoseCriteria]
    ) -> None:
        self._ensure_alive()
        if not isinstance(tool_pose_criteria, dict):
            raise value_error(
                "InverseKinematics.update_tool_pose_criteria",
                f"expected a mapping of frame to ToolPoseCriteria, got "
                f"{type(tool_pose_criteria).__name__}",
            )
        frames: List[str] = []
        payloads: List[List[float]] = []
        for frame, criteria in tool_pose_criteria.items():
            if not isinstance(frame, str) or not frame:
                raise value_error(
                    "InverseKinematics.update_tool_pose_criteria",
                    f"tool frame names must be non-empty strings, got {frame!r}",
                )
            if not isinstance(criteria, ToolPoseCriteria):
                raise value_error(
                    "InverseKinematics.update_tool_pose_criteria",
                    f"criteria for '{frame}' must be a ToolPoseCriteria, got "
                    f"{type(criteria).__name__}",
                )
            frames.append(frame)
            payloads.append(_tool_pose_criteria_payload(criteria))
        self._native.update_tool_pose_criteria(frames, payloads)
        return None

    def update_tool_relative_transform_criteria(
        self, criteria: Dict[str, ToolRelativeTransformCriteria]
    ) -> None:
        self._ensure_alive()
        if not isinstance(criteria, dict):
            raise value_error(
                "InverseKinematics.update_tool_relative_transform_criteria",
                f"expected a mapping of frame to ToolRelativeTransformCriteria, got "
                f"{type(criteria).__name__}",
            )
        frames: List[str] = []
        payloads: List[List[float]] = []
        for frame, item in criteria.items():
            if not isinstance(frame, str) or not frame:
                raise value_error(
                    "InverseKinematics.update_tool_relative_transform_criteria",
                    f"tool frame names must be non-empty strings, got {frame!r}",
                )
            if not isinstance(item, ToolRelativeTransformCriteria):
                raise value_error(
                    "InverseKinematics.update_tool_relative_transform_criteria",
                    f"criteria for '{frame}' must be a ToolRelativeTransformCriteria, "
                    f"got {type(item).__name__}",
                )
            frames.append(frame)
            payloads.append(_relative_criteria_payload(item))
        self._native.update_tool_relative_transform_criteria(frames, payloads)
        return None

    def update_tool_velocity_limit_criteria(
        self, criteria: Dict[str, ToolVelocityLimitCriteria]
    ) -> None:
        self._ensure_alive()
        if not isinstance(criteria, dict):
            raise value_error(
                "InverseKinematics.update_tool_velocity_limit_criteria",
                f"expected a mapping of frame to ToolVelocityLimitCriteria, got "
                f"{type(criteria).__name__}",
            )
        frames: List[str] = []
        payloads: List[List[float]] = []
        for frame, item in criteria.items():
            if not isinstance(frame, str) or not frame:
                raise value_error(
                    "InverseKinematics.update_tool_velocity_limit_criteria",
                    f"tool frame names must be non-empty strings, got {frame!r}",
                )
            if not isinstance(item, ToolVelocityLimitCriteria):
                raise value_error(
                    "InverseKinematics.update_tool_velocity_limit_criteria",
                    f"criteria for '{frame}' must be a ToolVelocityLimitCriteria, got "
                    f"{type(item).__name__}",
                )
            frames.append(frame)
            payloads.append(_velocity_limit_payload(item))
        self._native.update_tool_velocity_limit_criteria(frames, payloads)
        return None

    def reset_seed(self) -> None:
        self._ensure_alive()
        self._native.reset_seed()
        return None

    def destroy(self) -> None:
        if not self._destroyed:
            self._native.destroy()
            self._destroyed = True
        return None

    def get_unique_solution(self, roundoff_decimals: int = 2) -> np.ndarray:
        self._ensure_alive()
        if isinstance(roundoff_decimals, bool) or not isinstance(
            roundoff_decimals, (int, np.integer)
        ):
            raise value_error(
                "InverseKinematics.get_unique_solution.roundoff_decimals",
                f"expected an integer, got {roundoff_decimals!r}",
            )
        return np.ascontiguousarray(
            self._native.get_unique_solution(int(roundoff_decimals)),
            dtype=np.float32,
        )

    def _goal_inputs(
        self, goal_tool_poses: GoalToolPose, context: str
    ) -> Dict[str, Any]:
        if not isinstance(goal_tool_poses, GoalToolPose):
            raise value_error(
                f"InverseKinematics.{context}.goal_tool_poses",
                f"expected a GoalToolPose, got {type(goal_tool_poses).__name__}",
            )
        return {
            "frames": list(goal_tool_poses.tool_frames),
            "position": as_numpy(
                goal_tool_poses.position,
                name=f"InverseKinematics.{context}.goal_tool_poses.position",
            ),
            "quaternion": as_numpy(
                goal_tool_poses.quaternion,
                name=f"InverseKinematics.{context}.goal_tool_poses.quaternion",
            ),
        }

    def _state_inputs(
        self, current_state: Optional[JointState], context: str
    ) -> tuple:
        if current_state is None:
            return None, None
        if not isinstance(current_state, JointState):
            raise value_error(
                f"InverseKinematics.{context}.current_state",
                f"expected a JointState or None, got {type(current_state).__name__}",
            )
        position = as_numpy(
            current_state.position,
            name=f"InverseKinematics.{context}.current_state.position",
        )
        names = (
            None
            if current_state.joint_names is None
            else list(current_state.joint_names)
        )
        return position, names

    def _seed_inputs(self, seed_config: Optional[Any], context: str) -> Optional[np.ndarray]:
        if seed_config is None:
            return None
        seed_array = as_numpy(
            seed_config, name=f"InverseKinematics.{context}.seed_config"
        )
        if seed_array.ndim != 3:
            raise value_error(
                f"InverseKinematics.{context}.seed_config",
                f"expected a 3D seed tensor, got shape {seed_array.shape}",
            )
        return seed_array

    def solve_pose(
        self,
        goal_tool_poses: GoalToolPose,
        current_state: Optional[JointState] = None,
        seed_config: Optional[Any] = None,
        return_seeds: int = 1,
        run_optimizer: bool = True,
        tool_relative_transform_target: Optional[Any] = None,
    ) -> IKSolverResult:
        self._ensure_alive()
        if tool_relative_transform_target is not None:
            raise not_implemented_error(
                "InverseKinematics.solve_pose.tool_relative_transform_target",
                "[RUST_BLOCKED_ALGORITHM] relative tool-transform targets are not "
                "implemented in the stage-1 Rust IK solver",
            )
        goal = self._goal_inputs(goal_tool_poses, "solve_pose")
        current_position, current_names = self._state_inputs(
            current_state, "solve_pose"
        )
        seed_array = self._seed_inputs(seed_config, "solve_pose")
        return_seeds = _integer(
            return_seeds,
            "InverseKinematics.solve_pose.return_seeds",
            minimum=1,
        )
        run_optimizer = _bool(
            run_optimizer, "InverseKinematics.solve_pose.run_optimizer"
        )
        start = time.perf_counter()
        raw = self._native.solve_pose(
            goal["frames"],
            goal["position"],
            goal["quaternion"],
            current_position,
            current_names,
            seed_array,
            return_seeds,
            run_optimizer,
        )
        elapsed = time.perf_counter() - start
        return self._build_result(raw, elapsed)

    def solve_goalset(
        self,
        goal_tool_poses: GoalToolPose,
        current_state: Optional[JointState] = None,
        seed_config: Optional[Any] = None,
        return_seeds: int = 1,
        run_optimizer: bool = True,
    ) -> IKSolverResult:
        self._ensure_alive()
        goal = self._goal_inputs(goal_tool_poses, "solve_goalset")
        current_position, current_names = self._state_inputs(
            current_state, "solve_goalset"
        )
        seed_array = self._seed_inputs(seed_config, "solve_goalset")
        return_seeds = _integer(
            return_seeds,
            "InverseKinematics.solve_goalset.return_seeds",
            minimum=1,
        )
        run_optimizer = _bool(
            run_optimizer, "InverseKinematics.solve_goalset.run_optimizer"
        )
        start = time.perf_counter()
        raw = self._native.solve_goalset(
            goal["frames"],
            goal["position"],
            goal["quaternion"],
            current_position,
            current_names,
            seed_array,
            return_seeds,
            run_optimizer,
        )
        elapsed = time.perf_counter() - start
        return self._build_result(raw, elapsed)

    def update_world(self, scene_cfg: Any) -> None:
        self._ensure_alive()
        if scene_cfg is None:
            raise value_error(
                "InverseKinematics.update_world.scene_cfg",
                "scene_cfg must be a Scene/SceneCfg, got None",
            )
        self._native.update_world(scene_cfg)
        return None


InverseKinematics = IKSolver

IK_CREATE_PARAM_MAP: Dict[str, Dict[str, Any]] = {
    "robot": {"rust_target": "curobo_model::KinematicsModel::from_robot_file", "status": "BOUND_TESTED"},
    "optimizer_configs": {"rust_target": "curobo_solver::IkSolverCfg.lbfgs_iterations", "status": "RUST_MISSING"},
    "metrics_rollout": {"rust_target": "curobo_model::TaskCfg.rollout", "status": "BOUND_TESTED"},
    "transition_model": {"rust_target": "curobo_model::TaskCfg.transition_model_cfg", "status": "BOUND_TESTED"},
    "scene_model": {"rust_target": "curobo_collision::Scene::from_config", "status": "RUST_MISSING"},
    "collision_cache": {"rust_target": "curobo_collision::SceneCapacity", "status": "BOUND_TESTED"},
    "self_collision_check": {"rust_target": "curobo_solver::IkSolverCfg.self_collision_check", "status": "BOUND_TESTED"},
    "device_cfg": {"rust_target": "curobo_types::DeviceCfg", "status": "BOUND_TESTED"},
    "num_seeds": {"rust_target": "curobo_solver::IkSolverCfg.num_seeds", "status": "BOUND_TESTED"},
    "position_tolerance": {"rust_target": "curobo_solver::IkSolverCfg.position_tolerance", "status": "BOUND_TESTED"},
    "orientation_tolerance": {"rust_target": "curobo_solver::IkSolverCfg.orientation_tolerance", "status": "BOUND_TESTED"},
    "use_cuda_graph": {"rust_target": "curobo_solver::IkSolverCfg.use_cuda_graph", "status": "RUST_MISSING"},
    "random_seed": {"rust_target": "curobo_solver::IkSolverCfg.random_seed", "status": "BOUND_TESTED"},
    "optimizer_collision_activation_distance": {"rust_target": "curobo_solver::IkSolverCfg.collision_activation_distance", "status": "BOUND_TESTED"},
    "store_debug": {
        "rust_target": None,
        "status": "EXPLICITLY_UNSUPPORTED",
        "category": "OUT_OF_SCOPE_INTERNALS",
        "probe": "probe.configs.store_debug",
    },
    "override_optimizer_num_iters": {"rust_target": "curobo_solver::IkSolverCfg.lbfgs_iterations", "status": "BOUND_TESTED"},
    "transition_model_config_instance_type": {
        "rust_target": None,
        "status": "EXPLICITLY_UNSUPPORTED",
        "category": "OUT_OF_SCOPE_INTERNALS",
        "probe": "probe.configs.custom_transition_model_class",
    },
    "cost_manager_config_instance_type": {
        "rust_target": None,
        "status": "EXPLICITLY_UNSUPPORTED",
        "category": "OUT_OF_SCOPE_INTERNALS",
        "probe": "probe.configs.custom_cost_manager_class",
    },
    "override_iters_for_multi_link_ik": {"rust_target": "curobo_solver::IkSolverCfg.override_iters_for_multi_link_ik", "status": "RUST_MISSING"},
    "optimization_dt": {"rust_target": "curobo_solver::IkSolverCfg.optimization_dt", "status": "RUST_MISSING"},
    "load_collision_spheres": {"rust_target": "curobo_model::KinematicsCfg.load_collision_spheres", "status": "RUST_MISSING"},
    "velocity_regularization_weight": {"rust_target": "curobo_model::TaskCfg.squared_l2_regularization_weight", "status": "BOUND_TESTED"},
    "acceleration_regularization_weight": {"rust_target": "curobo_model::TaskCfg.squared_l2_regularization_weight", "status": "BOUND_TESTED"},
    "success_requires_convergence": {"rust_target": "curobo_solver::IkSolverCfg.success_requires_convergence", "status": "BOUND_TESTED"},
    "seed_position_weight": {"rust_target": "curobo_solver::IkSolverCfg.seed_pose_weight", "status": "BOUND_TESTED"},
    "seed_orientation_weight": {"rust_target": "curobo_solver::IkSolverCfg.seed_pose_weight", "status": "BOUND_TESTED"},
    "seed_velocity_weight": {"rust_target": "curobo_solver::IkSolverCfg.seed_velocity_weight", "status": "RUST_MISSING"},
    "seed_acceleration_weight": {"rust_target": "curobo_solver::IkSolverCfg.seed_acceleration_weight", "status": "RUST_MISSING"},
    "seed_solver_num_seeds": {"rust_target": "curobo_solver::IkSolverCfg.seed_solver_num_seeds", "status": "RUST_MISSING"},
    "max_batch_size": {"rust_target": "curobo_solver::IkSolverCfg.max_batch_size", "status": "BOUND_TESTED"},
    "multi_env": {"rust_target": "curobo_solver::IkSolverCfg.multi_env", "status": "RUST_MISSING"},
    "max_goalset": {"rust_target": "curobo_solver::IkSolverCfg.max_goalset", "status": "BOUND_TESTED"},
    "position_rank_weight": {"rust_target": "curobo_solver::IkSolverCfg.position_rank_weight", "status": "BOUND_TESTED"},
    "orientation_rank_weight": {"rust_target": "curobo_solver::IkSolverCfg.orientation_rank_weight", "status": "BOUND_TESTED"},
    "cspace_rank_weight": {"rust_target": "curobo_solver::IkSolverCfg.cspace_rank_weight", "status": "BOUND_TESTED"},
}

IK_FIELD_MAP: Dict[str, Dict[str, Any]] = {
    "core_cfg": {"rust_target": "curobo_solver::IkSolverCfg", "status": "RUST_CAPABLE_UNBOUND"},
    "robot_config": {"rust_target": "curobo_model::RobotCfg", "status": "RUST_CAPABLE_UNBOUND"},
    "max_batch_size": {"rust_target": "curobo_solver::IkSolverCfg.max_batch_size", "status": "BOUND_TESTED"},
    "multi_env": {"rust_target": "curobo_solver::IkSolverCfg.multi_env", "status": "RUST_MISSING"},
    "max_goalset": {"rust_target": "curobo_solver::IkSolverCfg.max_goalset", "status": "BOUND_TESTED"},
    "num_seeds": {"rust_target": "curobo_solver::IkSolverCfg.num_seeds", "status": "BOUND_TESTED"},
    "position_tolerance": {"rust_target": "curobo_solver::IkSolverCfg.position_tolerance", "status": "BOUND_TESTED"},
    "orientation_tolerance": {"rust_target": "curobo_solver::IkSolverCfg.orientation_tolerance", "status": "BOUND_TESTED"},
    "optimizer_collision_activation_distance": {"rust_target": "curobo_solver::IkSolverCfg.collision_activation_distance", "status": "BOUND_TESTED"},
    "non_terminal_tool_pose_weight_factor": {"rust_target": "curobo_solver::IkSolverCfg.non_terminal_tool_pose_weight_factor", "status": "RUST_MISSING"},
    "success_requires_convergence": {"rust_target": "curobo_solver::IkSolverCfg.success_requires_convergence", "status": "BOUND_TESTED"},
    "override_iters_for_multi_link_ik": {"rust_target": "curobo_solver::IkSolverCfg.override_iters_for_multi_link_ik", "status": "RUST_MISSING"},
    "use_lm_seed": {"rust_target": "curobo_solver::IkSolverCfg.use_lm_seed", "status": "RUST_CAPABLE_UNBOUND"},
    "exit_early": {"rust_target": "curobo_solver::IkSolverCfg.exit_early", "status": "BOUND_TESTED"},
    "exit_early_batch_success_threshold": {"rust_target": "curobo_solver::IkSolverCfg.exit_early_batch_success_threshold", "status": "BOUND_TESTED"},
    "optimization_dt": {"rust_target": "curobo_solver::IkSolverCfg.optimization_dt", "status": "RUST_MISSING"},
    "seed_position_weight": {"rust_target": "curobo_solver::IkSolverCfg.seed_pose_weight", "status": "BOUND_TESTED"},
    "seed_orientation_weight": {"rust_target": "curobo_solver::IkSolverCfg.seed_pose_weight", "status": "BOUND_TESTED"},
    "seed_velocity_weight": {"rust_target": "curobo_solver::IkSolverCfg.seed_velocity_weight", "status": "RUST_MISSING"},
    "seed_acceleration_weight": {"rust_target": "curobo_solver::IkSolverCfg.seed_acceleration_weight", "status": "RUST_MISSING"},
    "seed_solver_num_seeds": {"rust_target": "curobo_solver::IkSolverCfg.seed_solver_num_seeds", "status": "RUST_MISSING"},
    "self_collision_check": {"rust_target": "curobo_solver::IkSolverCfg.self_collision_check", "status": "BOUND_TESTED"},
    "position_rank_weight": {"rust_target": "curobo_solver::IkSolverCfg.position_rank_weight", "status": "BOUND_TESTED"},
    "orientation_rank_weight": {"rust_target": "curobo_solver::IkSolverCfg.orientation_rank_weight", "status": "BOUND_TESTED"},
    "cspace_rank_weight": {"rust_target": "curobo_solver::IkSolverCfg.cspace_rank_weight", "status": "BOUND_TESTED"},
}

IK_MEMBER_MAP: Dict[str, Dict[str, Any]] = {
    "device_cfg": {"rust_target": "curobo_solver::IkSolverCfg", "status": "RUST_CAPABLE_UNBOUND"},
    "use_cuda_graph": {"rust_target": "curobo_solver::IkSolverCfg.use_cuda_graph", "status": "RUST_MISSING"},
    "random_seed": {"rust_target": "curobo_solver::IkSolverCfg.random_seed", "status": "BOUND_TESTED"},
    "store_debug": {
        "rust_target": None,
        "status": "EXPLICITLY_UNSUPPORTED",
        "category": "OUT_OF_SCOPE_INTERNALS",
        "probe": "probe.configs.store_debug",
    },
    "scene_collision_cfg": {"rust_target": "curobo_collision::Scene::from_config", "status": "RUST_MISSING"},
    "optimizer_configs": {"rust_target": "curobo_model::TaskCfg.optimizer", "status": "RUST_CAPABLE_UNBOUND"},
    "optimizer_rollout_configs": {"rust_target": "curobo_model::TaskCfg.rollout", "status": "RUST_CAPABLE_UNBOUND"},
    "metrics_rollout_config": {"rust_target": "curobo_model::TaskCfg.rollout", "status": "RUST_CAPABLE_UNBOUND"},
    "create": {"rust_target": "curobo_solver::IkSolverCfg", "status": "RUST_CAPABLE_UNBOUND"},
}
