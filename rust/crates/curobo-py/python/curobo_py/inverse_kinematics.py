# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inverse-kinematics solver configuration for curobo_py.

The module provides the public ``InverseKinematicsCfg`` alias (defined as
``IKSolverCfg``) and the internal solver-core configs it composes, without
constructing a solver or requiring torch.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Union

from ._errors import not_implemented_error, value_error
from .config_io import load_yaml
from .content import get_scene_configs_path, get_task_configs_path
from .kinematics import (
    RobotCfg,
    _bool,
    _finite_float,
    _integer,
    _string,
    resolve_robot_config,
)
from .types import ControlSpace, DeviceCfg, SplineLayout

__all__ = ["InverseKinematicsCfg"]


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
