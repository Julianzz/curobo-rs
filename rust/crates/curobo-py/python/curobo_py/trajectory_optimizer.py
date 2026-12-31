# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trajectory optimizer configuration for curobo_py.

The module provides the public ``TrajectoryOptimizerCfg`` alias (defined as
``TrajOptSolverCfg``) and a factory that resolves bundled task YAML files
without constructing a solver or requiring torch.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Type, Union

import numpy as np

from . import _native
from ._compat import as_numpy
from ._errors import not_implemented_error, runtime_error, value_error
from .inverse_kinematics import (
    RobotCostManagerCfg,
    RobotStateTransitionCfg,
    SolverCoreCfg,
    _clone_result_field,
    _initial_scene_config,
    _normalize_control_space,
    _relative_criteria_payload,
    _tool_pose_criteria_payload,
    _validate_instance_type,
    _validate_store_debug,
    _velocity_limit_payload,
    _vector_payload,
    build_solver_core_cfg,
    resolve_task_configs,
    validate_collision_cache,
    validate_override_num_iters,
)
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

__all__ = ["TrajectoryOptimizer", "TrajectoryOptimizerCfg", "TrajectoryOptimizerResult"]

_MIN_TRAJOPT_KNOTS = 12
_MAX_SPLINE_KNOTS = 1024


class TrajInterpolationType(Enum):
    """Interpolation method used to convert knots into a dense trajectory."""

    LINEAR = "linear"
    CUBIC = "cubic"
    QUARTIC = "quartic"
    QUINTIC = "quintic"
    LINEAR_CUDA = "linear_cuda"
    BSPLINE_KNOTS_CUDA = "bspline_knots_cuda"


def _validate_trajopt_knots(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise value_error(
            name,
            f"num_knots must be an integer in [{_MIN_TRAJOPT_KNOTS}, {_MAX_SPLINE_KNOTS}]",
        )
    if not _MIN_TRAJOPT_KNOTS <= value <= _MAX_SPLINE_KNOTS:
        raise value_error(
            name,
            f"num_knots must be an integer in [{_MIN_TRAJOPT_KNOTS}, {_MAX_SPLINE_KNOTS}]",
        )
    return value


@dataclass
class TrajOptSolverCfg:
    """Configuration specific to the Trajectory Optimization solver.

    ``scene_capacity`` is a Rust extension, not an upstream field: set it as an
    attribute before construction (``cfg.scene_capacity = {"sphere": 96}``) to
    widen the collision-world budget accepted by ``update_world``.
    """

    core_cfg: SolverCoreCfg
    robot_config: RobotCfg
    max_batch_size: int = 1
    multi_env: bool = False
    max_goalset: int = 1
    num_seeds: int = 4
    position_tolerance: float = 0.005
    orientation_tolerance: float = 0.05
    optimizer_collision_activation_distance: float = 0.0025
    non_terminal_tool_pose_weight_factor: float = 0.0
    self_collision_check: bool = True
    minimum_trajectory_dt: float = 0.002
    maximum_trajectory_dt: float = 0.2
    interpolation_dt: float = 0.025
    interpolation_type: TrajInterpolationType = TrajInterpolationType.BSPLINE_KNOTS_CUDA
    interpolation_buffer_size: int = 1024
    enable_timeopt: bool = True
    enable_inverse_dynamics: bool = True
    initial_max_iters: int = 100
    initial_check_interval: int = 50

    def __post_init__(self) -> None:
        if not isinstance(self.core_cfg, SolverCoreCfg):
            raise value_error("TrajOptSolverCfg.core_cfg", "must be a SolverCoreCfg instance")
        if not isinstance(self.robot_config, RobotCfg):
            raise value_error("TrajOptSolverCfg.robot_config", "must be a RobotCfg instance")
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
        self.self_collision_check = _bool(self.self_collision_check, "self_collision_check")
        self.minimum_trajectory_dt = _finite_float(
            self.minimum_trajectory_dt, "minimum_trajectory_dt", positive=True
        )
        self.maximum_trajectory_dt = _finite_float(
            self.maximum_trajectory_dt, "maximum_trajectory_dt", positive=True
        )
        if self.minimum_trajectory_dt > self.maximum_trajectory_dt:
            raise value_error(
                "minimum_trajectory_dt",
                "minimum_trajectory_dt must not exceed maximum_trajectory_dt",
            )
        self.interpolation_dt = _finite_float(
            self.interpolation_dt, "interpolation_dt", positive=True
        )
        if not isinstance(self.interpolation_type, TrajInterpolationType):
            raise value_error(
                "interpolation_type",
                f"expected a TrajInterpolationType, got {self.interpolation_type!r}",
            )
        self.interpolation_buffer_size = _integer(
            self.interpolation_buffer_size, "interpolation_buffer_size", minimum=1
        )
        self.enable_timeopt = _bool(self.enable_timeopt, "enable_timeopt")
        self.enable_inverse_dynamics = _bool(
            self.enable_inverse_dynamics, "enable_inverse_dynamics"
        )
        self.initial_max_iters = _integer(self.initial_max_iters, "initial_max_iters", minimum=1)
        self.initial_check_interval = _integer(
            self.initial_check_interval, "initial_check_interval", minimum=1
        )

    @property
    def spline_layout(self):
        """Configured control count, native horizon, and reference padding."""
        return self.metrics_rollout_config.transition_model_cfg.spline_layout

    @property
    def num_knots(self) -> int:
        """Number of optimized B-spline controls."""
        return self.spline_layout.num_knots

    @property
    def native_horizon(self) -> int:
        """Number of native rollout states before dense output interpolation."""
        return self.metrics_rollout_config.transition_model_cfg.native_horizon

    @property
    def minimum_interpolation_buffer_size(self) -> int:
        """Dense state capacity needed at the configured maximum native timestep."""
        transition = self.metrics_rollout_config.transition_model_cfg
        if transition.control_space not in ControlSpace.bspline_types():
            return self.native_horizon
        return self.spline_layout.dense_horizon(
            self.maximum_trajectory_dt, self.interpolation_dt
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
            "trajopt/lbfgs_bspline_trajopt.yml",
        ],
        metrics_rollout: Union[str, Dict[str, Any]] = "metrics_base.yml",
        transition_model: Union[str, Dict[str, Any]] = "trajopt/transition_bspline_trajopt.yml",
        scene_model: Optional[Union[str, Dict[str, Any]]] = None,
        collision_cache: Optional[Dict[str, int]] = None,
        self_collision_check: bool = True,
        device_cfg: DeviceCfg = DeviceCfg(),
        num_seeds: int = 4,
        position_tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        use_cuda_graph: bool = True,
        random_seed: int = 123,
        optimizer_collision_activation_distance: float = 0.0025,
        store_debug: bool = False,
        minimum_trajectory_dt: float = 0.002,
        maximum_trajectory_dt: float = 0.2,
        load_collision_spheres: bool = True,
        override_optimizer_num_iters: Dict[str, Optional[int]] = {
            "lbfgs": None,
        },
        transition_model_config_instance_type: Type[
            RobotStateTransitionCfg
        ] = RobotStateTransitionCfg,
        cost_manager_config_instance_type: Type[
            RobotCostManagerCfg
        ] = RobotCostManagerCfg,
        max_batch_size: int = 1,
        multi_env: bool = False,
        max_goalset: int = 1,
        interpolation_dt: float = 0.025,
        interpolation_buffer_size: Optional[int] = None,
        enable_timeopt: bool = True,
        initial_max_iters: Optional[int] = None,
        initial_check_interval: int = 50,
        num_knots: Optional[int] = None,
        enable_inverse_dynamics: bool = True,
    ) -> "TrajOptSolverCfg":
        """Create a TrajOptSolverCfg from YAML paths, mappings, or RobotCfg."""
        _validate_instance_type(
            transition_model_config_instance_type,
            RobotStateTransitionCfg,
            "transition_model_config_instance_type",
            "TrajOptSolverCfg",
        )
        _validate_instance_type(
            cost_manager_config_instance_type,
            RobotCostManagerCfg,
            "cost_manager_config_instance_type",
            "TrajOptSolverCfg",
        )
        store_debug = _validate_store_debug(store_debug, "TrajOptSolverCfg")
        if not isinstance(device_cfg, DeviceCfg):
            raise value_error(
                "TrajOptSolverCfg.create(device_cfg)", "must be a DeviceCfg instance"
            )
        self_collision_check = _bool(self_collision_check, "self_collision_check")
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
        minimum_trajectory_dt = _finite_float(
            minimum_trajectory_dt, "minimum_trajectory_dt", positive=True
        )
        maximum_trajectory_dt = _finite_float(
            maximum_trajectory_dt, "maximum_trajectory_dt", positive=True
        )
        if minimum_trajectory_dt > maximum_trajectory_dt:
            raise value_error(
                "minimum_trajectory_dt",
                "minimum_trajectory_dt must not exceed maximum_trajectory_dt",
            )
        load_collision_spheres = _bool(load_collision_spheres, "load_collision_spheres")
        overrides = validate_override_num_iters(override_optimizer_num_iters)
        max_batch_size = _integer(max_batch_size, "max_batch_size", minimum=1)
        multi_env = _bool(multi_env, "multi_env")
        max_goalset = _integer(max_goalset, "max_goalset", minimum=1)
        interpolation_dt = _finite_float(interpolation_dt, "interpolation_dt", positive=True)
        if interpolation_buffer_size is not None:
            interpolation_buffer_size = _integer(
                interpolation_buffer_size, "interpolation_buffer_size", minimum=1
            )
        enable_timeopt = _bool(enable_timeopt, "enable_timeopt")
        enable_inverse_dynamics = _bool(enable_inverse_dynamics, "enable_inverse_dynamics")
        if initial_max_iters is not None:
            initial_max_iters = _integer(initial_max_iters, "initial_max_iters", minimum=1)
        initial_check_interval = _integer(
            initial_check_interval, "initial_check_interval", minimum=1
        )
        if num_knots is not None:
            num_knots = _validate_trajopt_knots(num_knots, "num_knots")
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
        transition_cfg_dict = copy.deepcopy(transition_dict["transition_model_cfg"])
        raw_control_space = transition_cfg_dict.get("control_space", ControlSpace.ACCELERATION)
        control_space = _normalize_control_space(raw_control_space)
        if not enable_inverse_dynamics:
            transition_cfg_dict["compute_inverse_dynamics"] = False
        if num_knots is not None:
            if control_space not in ControlSpace.bspline_types():
                raise value_error(
                    "num_knots", "num_knots requires a B-spline transition model"
                )
            transition_cfg_dict["n_knots"] = num_knots
        if control_space in ControlSpace.bspline_types():
            if "n_knots" in transition_cfg_dict:
                _validate_trajopt_knots(
                    transition_cfg_dict["n_knots"], "transition_model.n_knots"
                )
        interpolation_type = (
            TrajInterpolationType.LINEAR_CUDA
            if control_space is ControlSpace.POSITION
            else TrajInterpolationType.BSPLINE_KNOTS_CUDA
        )
        transition_dict = {"transition_model_cfg": transition_cfg_dict}
        core_cfg = build_solver_core_cfg(
            symbol="TrajOptSolverCfg",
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
        if initial_max_iters is None:
            last_solver = core_cfg.optimizer_configs[-1].solver_name
            initial_max_iters = overrides.get(last_solver)
            if initial_max_iters is None:
                initial_max_iters = 100
            initial_max_iters = _integer(
                initial_max_iters, "initial_max_iters", minimum=1
            )
        if interpolation_buffer_size is None:
            transition = core_cfg.metrics_rollout_config.transition_model_cfg
            if transition.control_space in ControlSpace.bspline_types():
                minimum_capacity = transition.spline_layout.dense_horizon(
                    maximum_trajectory_dt, interpolation_dt
                )
            else:
                minimum_capacity = transition.native_horizon
            interpolation_buffer_size = max(1024, int(minimum_capacity))
        return TrajOptSolverCfg(
            core_cfg=core_cfg,
            robot_config=robot_config,
            max_batch_size=max_batch_size,
            multi_env=multi_env,
            max_goalset=max_goalset,
            num_seeds=num_seeds,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            optimizer_collision_activation_distance=activation_distance,
            self_collision_check=self_collision_check,
            minimum_trajectory_dt=minimum_trajectory_dt,
            maximum_trajectory_dt=maximum_trajectory_dt,
            interpolation_dt=interpolation_dt,
            interpolation_type=interpolation_type,
            interpolation_buffer_size=interpolation_buffer_size,
            enable_timeopt=enable_timeopt,
            enable_inverse_dynamics=enable_inverse_dynamics,
            initial_max_iters=initial_max_iters,
            initial_check_interval=initial_check_interval,
        )


TrajectoryOptimizerCfg = TrajOptSolverCfg


def _trajopt_robot_config_json(config: "TrajOptSolverCfg") -> str:
    robot_config = config.robot_config
    if not isinstance(robot_config, RobotCfg) or not isinstance(
        robot_config.kinematics, KinematicsCfg
    ):
        raise value_error(
            "TrajectoryOptimizer.config",
            "robot_config must carry a KinematicsCfg",
        )
    loader = robot_config.kinematics.generator_config
    if loader is None:
        raise value_error(
            "TrajectoryOptimizer.config",
            "robot_config.kinematics.generator_config is required to build the native solver",
        )
    return _loader_config_json(loader)


_SCENE_CAPACITY_FIELDS = (
    "cuboid",
    "mesh",
    "capsule",
    "cylinder",
    "sphere",
    "voxel_grid",
    "voxels_per_grid",
)


def _validated_scene_capacity(value: Any) -> Optional[Dict[str, int]]:
    """Validate the optional per-category scene capacity mapping."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise value_error(
            "scene_capacity",
            "must be a mapping of obstacle counts or None",
        )
    counts: Dict[str, int] = {}
    for name in _SCENE_CAPACITY_FIELDS:
        if name not in value:
            continue
        counts[name] = _integer(value[name], f"scene_capacity[{name}]", minimum=0)
    for name in value:
        if name not in _SCENE_CAPACITY_FIELDS:
            raise value_error(
                "scene_capacity",
                f"unknown capacity field {name!r}; expected one of {_SCENE_CAPACITY_FIELDS}",
            )
    return counts


def scene_capacity_counts(config: "TrajOptSolverCfg") -> tuple[int, ...]:
    """Per-category capacity counts, with -1 meaning the Rust default.

    This is a Rust extension, not part of the pinned T1 configuration surface:
    the upstream ``TrajOptSolverCfg`` has no ``scene_capacity`` field. Set it as
    an attribute on the config before construction:

    ``cfg.trajopt_solver_config.scene_capacity = {"sphere": 96}``

    or on a plain ``TrajOptSolverCfg`` for ``TrajectoryOptimizer``. Missing
    categories keep the Rust default (64 cuboids / 16 meshes / 64 spheres, ...).
    """
    counts = _validated_scene_capacity(getattr(config, "scene_capacity", None))
    if counts is None:
        return tuple(-1 for _ in _SCENE_CAPACITY_FIELDS)
    return tuple(int(counts.get(name, -1)) for name in _SCENE_CAPACITY_FIELDS)


def _trajopt_native_parameters(
    config: "TrajOptSolverCfg",
) -> tuple[int, float, float, int, int, int, float]:
    transition = config.metrics_rollout_config.transition_model_cfg
    if transition.control_space not in ControlSpace.bspline_types():
        raise not_implemented_error(
            "TrajectoryOptimizer",
            "[RUST_BLOCKED_ALGORITHM] the stage-1 Rust TrajOptSolver implements only "
            "the cubic B-spline control spaces",
        )
    num_knots = _integer(config.num_knots, "TrajectoryOptimizer.num_knots", minimum=5)
    knot_dt = _finite_float(
        transition.dt_traj_params.base_dt,
        "TrajectoryOptimizer.transition_model.dt_traj_params.base_dt",
        positive=True,
    )
    max_dt = _finite_float(
        config.interpolation_dt, "TrajectoryOptimizer.interpolation_dt", positive=True
    )
    initial_max_iters = _integer(
        config.initial_max_iters, "TrajectoryOptimizer.initial_max_iters", minimum=1
    )
    collision_margin = _finite_float(
        config.optimizer_collision_activation_distance,
        "TrajectoryOptimizer.optimizer_collision_activation_distance",
        nonnegative=True,
    )
    return int(num_knots - 1), knot_dt, max_dt, initial_max_iters, 25, 2, collision_margin


def _state_position_and_names(
    value: Any, solver_names: List[str], context: str
) -> tuple[np.ndarray, List[str]]:
    if value is None:
        raise value_error(context, "expected a JointState or joint array, got None")
    names: Optional[List[str]] = None
    if isinstance(value, JointState):
        if value.joint_names is not None:
            names = list(value.joint_names)
        position = as_numpy(value.position, name=f"{context}.position")
    else:
        position = as_numpy(value, name=context)
    array = np.asarray(position, dtype=np.float32)
    if not np.isfinite(array).all():
        raise value_error(context, "contains a non-finite value")
    if array.ndim == 1:
        array = array.reshape(1, array.shape[0])
    elif array.ndim == 3 and array.shape[1] == 1:
        array = array.reshape(array.shape[0], array.shape[2])
    elif array.ndim != 2:
        raise value_error(
            context, f"expected joint positions [batch, dof], got shape {array.shape}"
        )
    dof = len(solver_names)
    if array.shape[1] != dof:
        raise value_error(
            context, f"expected {dof} joints, got shape {tuple(array.shape)}"
        )
    if names is not None:
        if len(names) != dof or set(names) != set(solver_names):
            raise value_error(
                context,
                f"joint_names {names} do not match solver joint names {list(solver_names)}",
            )
        if names != list(solver_names):
            order = [names.index(name) for name in solver_names]
            array = array[:, order]
    return np.ascontiguousarray(array, dtype=np.float32), list(solver_names)


def _goal_arrays(
    goal_tool_poses: Any, tool_frames: List[str], context: str
) -> tuple[List[str], np.ndarray, np.ndarray]:
    if not isinstance(goal_tool_poses, GoalToolPose):
        raise value_error(
            context,
            f"expected a GoalToolPose, got {type(goal_tool_poses).__name__}",
        )
    frames = list(goal_tool_poses.tool_frames)
    position = np.asarray(
        as_numpy(goal_tool_poses.position, name=f"{context}.position"), dtype=np.float32
    )
    quaternion = np.asarray(
        as_numpy(goal_tool_poses.quaternion, name=f"{context}.quaternion"),
        dtype=np.float32,
    )
    if position.ndim != 5 or position.shape[-1] != 3:
        raise value_error(
            context,
            f"expected goal positions [batch, horizon, links, goalset, 3], got shape {position.shape}",
        )
    if (
        quaternion.ndim != 5
        or quaternion.shape[-1] != 4
        or quaternion.shape[:-1] != position.shape[:-1]
    ):
        raise value_error(
            context,
            f"expected goal quaternions matching {tuple(position.shape[:-1])} + (4,), "
            f"got shape {quaternion.shape}",
        )
    if not np.isfinite(position).all() or not np.isfinite(quaternion).all():
        raise value_error(context, "goal pose contains a non-finite value")
    if frames != list(tool_frames):
        if len(frames) == len(tool_frames) and set(frames) == set(tool_frames):
            order = [frames.index(name) for name in tool_frames]
            position = np.ascontiguousarray(position[:, :, order, :, :], dtype=np.float32)
            quaternion = np.ascontiguousarray(
                quaternion[:, :, order, :, :], dtype=np.float32
            )
            frames = list(tool_frames)
        else:
            raise value_error(
                context,
                f"tool_frames {frames} do not match robot tool frames {list(tool_frames)}",
            )
    return frames, np.ascontiguousarray(position, dtype=np.float32), np.ascontiguousarray(
        quaternion, dtype=np.float32
    )


def _seed_endpoints(
    seed_traj: Any, batch: int, dof: int, solver_names: List[str], context: str
) -> np.ndarray:
    if seed_traj is None:
        raise value_error(context, "seed_traj must be provided")
    names: Optional[List[str]] = None
    if isinstance(seed_traj, JointState):
        if seed_traj.joint_names is not None:
            names = list(seed_traj.joint_names)
        array = np.asarray(
            as_numpy(seed_traj.position, name=f"{context}.position"), dtype=np.float32
        )
    else:
        array = np.asarray(as_numpy(seed_traj, name=context), dtype=np.float32)
    if not np.isfinite(array).all():
        raise value_error(context, "contains a non-finite value")
    if array.ndim == 1:
        if batch != 1 or array.shape[0] != dof:
            raise value_error(
                context,
                f"expected a single [{dof}] configuration for batch 1, got shape {array.shape}",
            )
        endpoints = array.reshape(1, 1, dof)
    elif array.ndim == 2:
        if array.shape[-1] != dof:
            raise value_error(
                context, f"expected {dof} joints on the last axis, got shape {array.shape}"
            )
        if batch == 1:
            endpoints = array[-1].reshape(1, 1, dof)
        elif array.shape[0] == batch:
            endpoints = array[:, None, :]
        else:
            raise value_error(
                context,
                f"expected seed batch {batch} or a single trajectory, got shape {array.shape}",
            )
    elif array.ndim == 3:
        if array.shape[-1] != dof:
            raise value_error(
                context, f"expected {dof} joints on the last axis, got shape {array.shape}"
            )
        if array.shape[0] == batch:
            endpoints = array[:, -1:, :]
        else:
            raise value_error(
                context,
                f"expected seed batch {batch} with shape [batch, horizon, dof], got {array.shape}",
            )
    elif array.ndim == 4:
        if array.shape[0] != batch or array.shape[-1] != dof:
            raise value_error(
                context,
                f"expected seed trajectory [batch={batch}, seeds, horizon, {dof}], "
                f"got shape {array.shape}",
            )
        endpoints = array[:, :, -1, :]
    else:
        raise value_error(
            context, f"expected a 1D-4D seed trajectory, got shape {array.shape}"
        )
    if names is not None:
        if len(names) != dof or set(names) != set(solver_names):
            raise value_error(
                context,
                f"joint_names {names} do not match solver joint names {list(solver_names)}",
            )
        if names != list(solver_names):
            order = [names.index(name) for name in solver_names]
            endpoints = endpoints[..., order]
    return np.ascontiguousarray(endpoints, dtype=np.float32)


def _seed_mask(
    seed_valid_mask: Any, batch: int, num_seeds: int, context: str
) -> np.ndarray:
    if seed_valid_mask is None:
        return np.ones((batch, num_seeds), dtype=bool)
    array = np.asarray(seed_valid_mask)
    if array.dtype != np.bool_:
        if array.dtype.kind in ("i", "u") and bool(
            np.all((array == 0) | (array == 1))
        ):
            array = array.astype(bool)
        else:
            raise value_error(
                context, f"seed_valid_mask must be boolean, got dtype {array.dtype}"
            )
    if array.shape == (num_seeds,) and batch == 1:
        array = array.reshape(1, num_seeds)
    if array.shape != (batch, num_seeds):
        raise value_error(
            context,
            f"seed_valid_mask must have shape ({batch}, {num_seeds}), got {array.shape}",
        )
    return array


def _validate_tool_frames(value: Any, context: str) -> Optional[List[str]]:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise value_error(
            context,
            f"expected a list of tool frames or None, got {type(value).__name__}",
        )
    frames: List[str] = []
    for frame in value:
        if not isinstance(frame, str) or not frame:
            raise value_error(
                context, f"tool frame names must be non-empty strings, got {frame!r}"
            )
        frames.append(frame)
    return frames


def _validate_solve_tuning(
    finetune_attempts: Any,
    initial_iters: Any,
    time_optimal_iters: Any,
    finetune_iters: Any,
    finetune_dt_scale: Any,
    initial_dt_scale: Any,
    context: str,
) -> None:
    if isinstance(finetune_attempts, bool) or not isinstance(
        finetune_attempts, (int, np.integer)
    ):
        raise value_error(
            f"{context}.finetune_attempts", f"expected an integer, got {finetune_attempts!r}"
        )
    if int(finetune_attempts) < 0:
        raise value_error(
            f"{context}.finetune_attempts", "finetune_attempts must be nonnegative"
        )
    for value, name in (
        (initial_iters, "initial_iters"),
        (time_optimal_iters, "time_optimal_iters"),
        (finetune_iters, "finetune_iters"),
    ):
        if value is not None:
            _integer(value, f"{context}.{name}", minimum=1)
    _finite_float(
        finetune_dt_scale, f"{context}.finetune_dt_scale", positive=True
    )
    if initial_dt_scale is not None:
        _finite_float(
            initial_dt_scale, f"{context}.initial_dt_scale", positive=True
        )


@dataclass
class TrajOptSolverResult:
    """Result of one trajectory-optimization or seed evaluation call."""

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
    interpolated_trajectory: Optional[JointState] = None
    interpolated_last_tstep: Optional[Any] = None
    interpolated_metrics: Optional[Any] = None
    maximum_trajectory_dt: Optional[Any] = None
    minimum_trajectory_dt: Optional[Any] = None
    trajectory_source: Optional[str] = None
    timeopt_duration: Optional[Any] = None
    timeopt_time: float = 0.0
    path_position_error: Optional[Any] = None
    path_rotation_error: Optional[Any] = None
    waypoint_indices: Optional[Any] = None
    spline_trajectory: Optional[Any] = None

    def clone(self) -> "TrajOptSolverResult":
        """Return an independent copy of this result."""
        values = {
            item.name: _clone_result_field(getattr(self, item.name))
            for item in dataclass_fields(self)
        }
        return TrajOptSolverResult(**values)

    def copy_at_batch_indices(
        self, other: "TrajOptSolverResult", mask: Any
    ) -> None:
        """Overwrite batch slices selected by ``mask`` from ``other``."""
        if not isinstance(other, TrajOptSolverResult):
            raise value_error(
                "TrajOptSolverResult.copy_at_batch_indices",
                f"expected a TrajOptSolverResult, got {type(other).__name__}",
            )
        mask_array = np.asarray(mask)
        if mask_array.dtype != np.bool_:
            if mask_array.dtype.kind in ("i", "u") and bool(
                np.all((mask_array == 0) | (mask_array == 1))
            ):
                mask_array = mask_array.astype(bool)
            else:
                raise value_error(
                    "TrajOptSolverResult.copy_at_batch_indices.mask",
                    f"mask must be boolean, got dtype {mask_array.dtype}",
                )
        if mask_array.ndim != 1:
            raise value_error(
                "TrajOptSolverResult.copy_at_batch_indices.mask",
                f"mask must be 1D, got shape {mask_array.shape}",
            )
        if self.success is not None:
            success_shape = np.asarray(self.success).shape
            if len(success_shape) >= 1 and success_shape[0] != mask_array.size:
                raise value_error(
                    "TrajOptSolverResult.copy_at_batch_indices.mask",
                    f"mask size {mask_array.size} does not match batch size {success_shape[0]}",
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
            "timeopt_duration",
            "interpolated_last_tstep",
            "path_position_error",
            "path_rotation_error",
            "waypoint_indices",
        ):
            destination = getattr(self, name)
            source = getattr(other, name)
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
        for name in ("js_solution", "interpolated_trajectory"):
            destination_state = getattr(self, name)
            source_state = getattr(other, name)
            if not isinstance(destination_state, JointState) or not isinstance(
                source_state, JointState
            ):
                continue
            for attr in (
                "position",
                "velocity",
                "acceleration",
                "jerk",
                "dt",
                "knot",
                "knot_dt",
            ):
                destination = getattr(destination_state, attr, None)
                source = getattr(source_state, attr, None)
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

    def motion_time(self) -> Any:
        """Return executable duration from timeopt or the native time step."""
        if self.timeopt_duration is not None:
            return self.timeopt_duration
        if self.js_solution is None:
            raise value_error("TrajOptSolverResult.motion_time", "js_solution is not set")
        horizon = int(np.asarray(self.js_solution.position).shape[-2])
        if self.js_solution.dt is None:
            raise value_error("TrajOptSolverResult.motion_time", "js_solution.dt is not set")
        return (
            np.asarray(self.js_solution.dt, dtype=np.float32) * float(horizon - 1)
        )

    def get_interpolated_plan(self) -> Optional[JointState]:
        """Return the trimmed dense trajectory for a single-batch result."""
        if self.interpolated_last_tstep is None:
            return self.interpolated_trajectory
        if self.interpolated_trajectory is None:
            return None
        last = np.asarray(self.interpolated_last_tstep)
        if last.ndim >= 1 and last.shape[0] > 1:
            raise value_error(
                "TrajOptSolverResult.get_interpolated_plan",
                "only single result is supported",
            )
        end = int(last.reshape(-1)[0])
        position = np.asarray(self.interpolated_trajectory.position)
        if position.ndim < 2:
            raise value_error(
                "TrajOptSolverResult.get_interpolated_plan",
                "interpolated_trajectory has no horizon",
            )
        steps = position.shape[-2]
        if end <= 0:
            return None
        if end > steps:
            raise value_error(
                "TrajOptSolverResult.get_interpolated_plan",
                f"interpolated_last_tstep {end} exceeds trajectory steps {steps}",
            )
        kwargs: Dict[str, Any] = {
            "position": position[..., :end, :].copy(),
            "joint_names": self.interpolated_trajectory.joint_names,
            "device_cfg": self.interpolated_trajectory.device_cfg,
        }
        for name in ("velocity", "acceleration", "jerk"):
            value = getattr(self.interpolated_trajectory, name, None)
            if value is not None:
                kwargs[name] = np.asarray(value)[..., :end, :].copy()
        if self.interpolated_trajectory.dt is not None:
            kwargs["dt"] = np.asarray(self.interpolated_trajectory.dt).copy()
        if self.interpolated_trajectory.control_space is not None:
            kwargs["control_space"] = self.interpolated_trajectory.control_space
        return JointState(**kwargs)

    def process_metrics_and_rank_seeds(self) -> None:
        """Rank seeds by cost with unsuccessful seeds pushed behind successes."""
        if self.success is None:
            raise value_error(
                "TrajOptSolverResult.process_metrics_and_rank_seeds",
                "success is not set",
            )
        if self.seed_cost is None:
            raise value_error(
                "TrajOptSolverResult.process_metrics_and_rank_seeds",
                "seed_cost is not set",
            )
        success = np.asarray(self.success, dtype=bool)
        cost = np.asarray(self.seed_cost, dtype=np.float32)
        if success.ndim != 2 or success.shape != cost.shape:
            raise value_error(
                "TrajOptSolverResult.process_metrics_and_rank_seeds",
                f"success and seed_cost shapes must match as 2D, got {success.shape} and {cost.shape}",
            )
        ranking_cost = np.where(success, cost, cost + np.float32(1.0e16))
        safe = np.where(np.isfinite(ranking_cost), ranking_cost, np.float32(1.0e30))
        rank = np.argsort(safe, axis=1, kind="stable").astype(np.int64)
        self.success = success
        self.seed_cost = ranking_cost
        self.seed_rank = rank
        self.total_cost_reshaped = ranking_cost.copy()
        return None

    def get_topk_seeds(self, topk: int) -> "TrajOptSolverResult":
        """Return the top-k ranked seeds per problem."""
        if isinstance(topk, bool) or not isinstance(topk, (int, np.integer)):
            raise value_error(
                "TrajOptSolverResult.get_topk_seeds.topk",
                f"expected an integer, got {topk!r}",
            )
        topk = int(topk)
        if self.total_cost_reshaped is None:
            raise value_error(
                "TrajOptSolverResult.get_topk_seeds", "total_cost_reshaped is not set"
            )
        if self.success is None:
            raise value_error("TrajOptSolverResult.get_topk_seeds", "success is not set")
        if self.seed_rank is None:
            raise value_error("TrajOptSolverResult.get_topk_seeds", "seed_rank is not set")
        if topk < 1:
            raise value_error(
                "TrajOptSolverResult.get_topk_seeds.topk", "topk must be at least 1"
            )
        if topk > self.num_seeds:
            raise value_error(
                "TrajOptSolverResult.get_topk_seeds",
                f"topk is greater than num_seeds: {topk} > {self.num_seeds}",
            )
        if topk == self.num_seeds:
            return self
        success = np.asarray(self.success)
        rank = np.asarray(self.seed_rank)
        if success.ndim != 2 or rank.ndim != 2:
            raise value_error(
                "TrajOptSolverResult.get_topk_seeds",
                "success and seed_rank must be 2D",
            )
        batch = success.shape[0]
        if rank.shape[0] != batch or rank.shape[1] < topk:
            raise value_error(
                "TrajOptSolverResult.get_topk_seeds",
                f"seed_rank shape {rank.shape} cannot select topk {topk} for batch {batch}",
            )
        new_result = self.clone()
        topk_index = rank[:, :topk].astype(np.int64)
        for name in (
            "success",
            "position_error",
            "rotation_error",
            "cspace_error",
            "seed_cost",
            "seed_rank",
            "timeopt_duration",
            "interpolated_last_tstep",
            "goalset_index",
            "solution",
            "optimized_seeds",
            "total_cost_reshaped",
            "path_position_error",
            "path_rotation_error",
            "waypoint_indices",
        ):
            value = getattr(self, name)
            destination = getattr(new_result, name)
            if value is None or destination is None:
                continue
            source_array = np.asarray(value)
            destination_array = np.asarray(destination)
            if (
                source_array.ndim < 2
                or source_array.shape[0] != batch
                or source_array.shape[1] != self.num_seeds
            ):
                continue
            index_shape = (batch, topk, *([1] * (source_array.ndim - 2)))
            index = np.broadcast_to(
                topk_index.reshape(index_shape), (batch, topk, *source_array.shape[2:])
            )
            gathered = np.take_along_axis(destination_array, index, axis=1)
            setattr(new_result, name, gathered.astype(source_array.dtype, copy=False))
        for name in ("js_solution", "interpolated_trajectory"):
            value = getattr(self, name)
            destination = getattr(new_result, name)
            if not isinstance(value, JointState) or destination is None:
                continue
            kwargs: Dict[str, Any] = {
                "joint_names": value.joint_names,
                "device_cfg": value.device_cfg,
                "aux_data": copy.deepcopy(getattr(value, "aux_data", {})),
            }
            for attr in (
                "position",
                "velocity",
                "acceleration",
                "jerk",
                "dt",
                "knot",
                "knot_dt",
                "control_space",
            ):
                attribute = getattr(value, attr, None)
                if attribute is None:
                    continue
                attribute_array = np.asarray(attribute)
                if (
                    attribute_array.ndim >= 2
                    and attribute_array.shape[0] == batch
                    and attribute_array.shape[1] == self.num_seeds
                ):
                    index_shape = (batch, topk, *([1] * (attribute_array.ndim - 2)))
                    index = np.broadcast_to(
                        topk_index.reshape(index_shape),
                        (batch, topk, *attribute_array.shape[2:]),
                    )
                    kwargs[attr] = np.take_along_axis(
                        attribute_array, index, axis=1
                    ).copy()
                elif attribute_array.ndim == 1 and attribute_array.shape[0] == batch:
                    kwargs[attr] = attribute_array.copy()
            setattr(new_result, name, JointState(**kwargs))
        new_result.batch_size = batch
        new_result.num_seeds = topk
        new_result.metrics = None
        new_result.interpolated_metrics = None
        return new_result

    def get_trajectory(
        self, batch_index: Optional[int] = None, seed_index: Optional[int] = None
    ) -> Any:
        """Return one complete cubic spline; unavailable in the stage-1 binding."""
        raise not_implemented_error(
            "TrajOptSolverResult.get_trajectory",
            "[RUST_BLOCKED_ALGORITHM] Python SplineTrajectory handles are not exposed "
            "by the stage-1 Rust TrajOptSolver; use solution or interpolated_trajectory",
        )

    def copy_successful_solutions(self, other: "TrajOptSolverResult") -> None:
        """Copy successful ``(batch, seed)`` entries from ``other`` into self."""
        if not isinstance(other, TrajOptSolverResult):
            raise value_error(
                "TrajOptSolverResult.copy_successful_solutions",
                f"expected a TrajOptSolverResult, got {type(other).__name__}",
            )
        if self.success is None:
            raise value_error(
                "TrajOptSolverResult.copy_successful_solutions", "success is not set"
            )
        if other.success is None:
            raise value_error(
                "TrajOptSolverResult.copy_successful_solutions",
                "other.success is not set",
            )
        self_success = np.asarray(self.success)
        other_success = np.asarray(other.success).astype(bool)
        if self_success.shape != other_success.shape or self_success.ndim != 2:
            raise value_error(
                "TrajOptSolverResult.copy_successful_solutions",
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
            "cspace_error",
            "goalset_index",
            "seed_cost",
            "feasible",
            "solution",
            "optimized_seeds",
            "seed_rank",
            "total_cost_reshaped",
            "timeopt_duration",
            "interpolated_last_tstep",
            "path_position_error",
            "path_rotation_error",
        ):
            destination = getattr(self, name)
            source = getattr(other, name)
            if destination is None or source is None:
                continue
            destination_array = np.asarray(destination)
            source_array = np.asarray(source)
            if destination_array.shape != source_array.shape:
                raise value_error(
                    "TrajOptSolverResult.copy_successful_solutions",
                    f"{name}.shape: {destination_array.shape} != {source_array.shape}",
                )
            if destination_array.ndim < 2:
                raise value_error(
                    "TrajOptSolverResult.copy_successful_solutions",
                    f"{name} must have at least two axes, got shape {destination_array.shape}",
                )
            destination_array[rows, columns] = source_array[rows, columns]
        for name in ("js_solution", "interpolated_trajectory"):
            destination_state = getattr(self, name)
            source_state = getattr(other, name)
            if not isinstance(destination_state, JointState) or not isinstance(
                source_state, JointState
            ):
                continue
            for attr in (
                "position",
                "velocity",
                "acceleration",
                "jerk",
                "dt",
                "knot",
                "knot_dt",
            ):
                destination = getattr(destination_state, attr, None)
                source = getattr(source_state, attr, None)
                if destination is None or source is None:
                    continue
                destination_array = np.asarray(destination)
                source_array = np.asarray(source)
                if destination_array.shape != source_array.shape:
                    raise value_error(
                        "TrajOptSolverResult.copy_successful_solutions",
                        f"{name}.{attr}.shape mismatch",
                    )
                if destination_array.ndim >= 2:
                    destination_array[rows, columns] = source_array[rows, columns]
        return None


TrajectoryOptimizerResult = TrajOptSolverResult


class _TrajOptCoreFacade:
    """Attribute view over the native solver for the Python core attribute."""

    def __init__(self, solver: "TrajOptSolver") -> None:
        self._solver = solver

    def __getattr__(self, name: str) -> Any:
        return getattr(self._solver, name)


class TrajOptSolver:
    """Trajectory optimiser backed by the Rust trajectory-optimizer core."""

    def __init__(
        self,
        config: TrajOptSolverCfg,
        scene_collision_checker: Optional[Any] = None,
    ) -> None:
        if not isinstance(config, TrajOptSolverCfg):
            raise value_error(
                "TrajectoryOptimizer.config",
                f"expected a TrajOptSolverCfg, got {type(config).__name__}",
            )
        if scene_collision_checker is not None:
            raise not_implemented_error(
                "TrajectoryOptimizer.scene_collision_checker",
                "[OUT_OF_SCOPE_INTERNALS] external SceneCollision objects are not "
                "supported in stage 1; configure scene_model or call update_world",
            )
        self._destroyed = True
        self.config = config
        self._kinematics: Optional[Kinematics] = None
        self.core = _TrajOptCoreFacade(self)
        (
            trajectory_steps,
            knot_dt,
            max_dt,
            initial_max_iters,
            finetune_max_iters,
            outer_iterations,
            collision_margin,
        ) = _trajopt_native_parameters(config)
        self._knot_dt = float(knot_dt)
        self._native = _native.NativeTrajOptSolver(
            _trajopt_robot_config_json(config),
            int(trajectory_steps),
            float(knot_dt),
            float(max_dt),
            int(initial_max_iters),
            int(finetune_max_iters),
            int(outer_iterations),
            float(collision_margin),
            *scene_capacity_counts(config),
        )
        self._destroyed = False
        initial_scene = _initial_scene_config(config)
        if initial_scene is not None:
            self.update_world(initial_scene)

    def _ensure_alive(self) -> None:
        if self._destroyed:
            raise runtime_error(
                "TrajectoryOptimizer", "native handle has been destroyed"
            )

    def _get_kinematics(self) -> Kinematics:
        if self._kinematics is None:
            self._kinematics = Kinematics(self.config.robot_config.kinematics)
        return self._kinematics

    def _solver_joint_names(self) -> List[str]:
        return list(self._native.joint_names)

    def _solver_tool_frames(self) -> List[str]:
        return list(self._native.tool_frames)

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
        return int(self.config.spline_layout.num_knots)

    @property
    def horizon(self) -> int:
        self._ensure_alive()
        return int(self.config.native_horizon)

    @property
    def spline_layout(self) -> SplineLayout:
        self._ensure_alive()
        return self.config.spline_layout

    @property
    def native_horizon(self) -> int:
        self._ensure_alive()
        return int(self.config.native_horizon)

    @property
    def opt_dim(self) -> int:
        self._ensure_alive()
        return self.action_dim * self.action_horizon

    @property
    def joint_names(self) -> List[str]:
        self._ensure_alive()
        return self._solver_joint_names()

    @property
    def tool_frames(self) -> List[str]:
        self._ensure_alive()
        return self._solver_tool_frames()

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
            self.default_joint_position, joint_names=self._solver_joint_names()
        )

    @property
    def device_cfg(self) -> DeviceCfg:
        self._ensure_alive()
        return self.config.device_cfg

    @property
    def problem_batch_size(self) -> int:
        self._ensure_alive()
        return int(self._native.problem_batch_size)

    @property
    def interpolation_steps(self) -> int:
        self._ensure_alive()
        return int(
            self.config.metrics_rollout_config.transition_model_cfg.interpolation_steps
        )

    def _unsupported_property(self, name: str) -> Any:
        self._ensure_alive()
        raise not_implemented_error(
            f"TrajectoryOptimizer.{name}",
            "[OUT_OF_SCOPE_INTERNALS] Python SolverCore and rollout objects are "
            "not exposed by the stage-1 Rust TrajOpt solver",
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
    def additional_metrics_rollouts(self) -> Any:
        return self._unsupported_property("additional_metrics_rollouts")

    @property
    def optimizer_rollouts(self) -> Any:
        return self._unsupported_property("optimizer_rollouts")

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

    @property
    def result_processor(self) -> Any:
        return self._unsupported_property("result_processor")

    def get_all_rollout_instances(self, **kwargs: Any) -> Any:
        self._ensure_alive()
        raise not_implemented_error(
            "TrajectoryOptimizer.get_all_rollout_instances",
            "[OUT_OF_SCOPE_INTERNALS] Python RobotRollout instances are not exposed "
            "by the stage-1 Rust TrajOpt solver",
        )

    def compute_kinematics(self, state: JointState) -> Any:
        self._ensure_alive()
        return self._get_kinematics().compute_kinematics(state)

    def get_active_js(self, full_js: JointState) -> JointState:
        self._ensure_alive()
        return self._get_kinematics().get_active_js(full_js)

    def get_full_js(self, active_js: JointState) -> JointState:
        self._ensure_alive()
        return self._get_kinematics().get_full_js(active_js)

    def sample_configs(self, num_samples: int, rejection_ratio: int = 10) -> np.ndarray:
        self._ensure_alive()
        if isinstance(num_samples, bool) or not isinstance(
            num_samples, (int, np.integer)
        ):
            raise value_error(
                "TrajectoryOptimizer.sample_configs.num_samples",
                f"expected an integer, got {num_samples!r}",
            )
        num_samples = int(num_samples)
        rejection_ratio = _integer(
            rejection_ratio,
            "TrajectoryOptimizer.sample_configs.rejection_ratio",
            minimum=1,
        )
        if num_samples <= 0:
            return np.zeros((1, int(self._native.dof)), dtype=np.float32)
        return np.ascontiguousarray(
            self._native.sample_configs(num_samples, rejection_ratio),
            dtype=np.float32,
        )

    def update_world(self, scene_cfg: Any) -> None:
        """Replace the collision world.

        The scene must fit the solver's configured ``scene_capacity`` budget
        (the Rust extension attribute ``config.scene_capacity`` on the
        ``TrajOptSolverCfg``, or the Rust default of 64 cuboids / 16 meshes /
        64 spheres). A larger world raises ``ValueError`` and leaves the
        previous world active.
        """
        self._ensure_alive()
        if scene_cfg is None:
            raise value_error(
                "TrajectoryOptimizer.update_world.scene_cfg",
                "scene_cfg must be a Scene/SceneCfg, got None",
            )
        self._native.update_world(scene_cfg)
        return None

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
                "TrajectoryOptimizer.update_link_inertial.link_name",
                f"expected a non-empty string, got {link_name!r}",
            )
        mass_value = None
        if mass is not None:
            mass_value = _finite_float(
                mass, "TrajectoryOptimizer.update_link_inertial.mass"
            )
        com_value = None
        if com is not None:
            com_value = _vector_payload(
                com, "TrajectoryOptimizer.update_link_inertial.com", 3
            )
        inertia_value = None
        if inertia is not None:
            inertia_value = _vector_payload(
                inertia, "TrajectoryOptimizer.update_link_inertial.inertia", 6
            )
        self._native.update_link_inertial(link_name, mass_value, com_value, inertia_value)
        return None

    def update_links_inertial(
        self, link_properties: Dict[str, Dict[str, Any]]
    ) -> None:
        self._ensure_alive()
        if not isinstance(link_properties, dict):
            raise value_error(
                "TrajectoryOptimizer.update_links_inertial.link_properties",
                f"expected a mapping, got {type(link_properties).__name__}",
            )
        if not link_properties:
            raise value_error(
                "TrajectoryOptimizer.update_links_inertial.link_properties",
                "link_properties cannot be empty",
            )
        payload = []
        for link_name, properties in link_properties.items():
            if not isinstance(link_name, str) or not link_name.strip():
                raise value_error(
                    "TrajectoryOptimizer.update_links_inertial.link_properties",
                    f"link names must be non-empty strings, got {link_name!r}",
                )
            if not isinstance(properties, dict):
                raise value_error(
                    "TrajectoryOptimizer.update_links_inertial.link_properties",
                    f"properties for link '{link_name}' must be a mapping, got "
                    f"{type(properties).__name__}",
                )
            if not properties:
                raise value_error(
                    "TrajectoryOptimizer.update_links_inertial.link_properties",
                    f"No properties specified for link '{link_name}'",
                )
            unknown = sorted(set(properties) - {"mass", "com", "inertia"})
            if unknown:
                raise value_error(
                    "TrajectoryOptimizer.update_links_inertial.link_properties",
                    f"unknown inertial properties {unknown} for link '{link_name}'",
                )
            mass_val = properties.get("mass")
            mass_value = (
                None
                if mass_val is None
                else _finite_float(
                    mass_val,
                    f"TrajectoryOptimizer.update_links_inertial['{link_name}'].mass",
                )
            )
            com_val = properties.get("com")
            com_value = (
                None
                if com_val is None
                else _vector_payload(
                    com_val,
                    f"TrajectoryOptimizer.update_links_inertial['{link_name}'].com",
                    3,
                )
            )
            inertia_val = properties.get("inertia")
            inertia_value = (
                None
                if inertia_val is None
                else _vector_payload(
                    inertia_val,
                    f"TrajectoryOptimizer.update_links_inertial['{link_name}'].inertia",
                    6,
                )
            )
            if mass_value is None and com_value is None and inertia_value is None:
                raise value_error(
                    "TrajectoryOptimizer.update_links_inertial.link_properties",
                    f"No properties specified for link '{link_name}'",
                )
            payload.append((link_name, mass_value, com_value, inertia_value))
        self._native.update_links_inertial(payload)
        return None

    def prepare_action_seeds(
        self,
        batch_size: int,
        num_seeds: int,
        seed_config: Optional[Any] = None,
        current_state: Optional[JointState] = None,
        seed_traj: Optional[Any] = None,
    ) -> Any:
        self._ensure_alive()
        raise not_implemented_error(
            "TrajectoryOptimizer.prepare_action_seeds",
            "[RUST_BLOCKED_ALGORITHM] action-seed generation is not implemented in "
            "the stage-1 Rust TrajOpt solver",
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
            "TrajectoryOptimizer.prepare_trajectory_seeds",
            "[RUST_BLOCKED_ALGORITHM] trajectory seed generation is not implemented "
            "in the stage-1 Rust TrajOpt solver",
        )

    def debug_dump(self, file_path: str) -> None:
        self._ensure_alive()
        raise not_implemented_error(
            "TrajectoryOptimizer.debug_dump",
            "[CUDA_ONLY] CUDA graph debug dump is not available on the stage-1 CPU "
            "backend",
        )

    def enable_tool_pose_tracking(self, tool_frames: Optional[Any] = None) -> None:
        self._ensure_alive()
        self._native.enable_tool_pose_tracking(
            _validate_tool_frames(tool_frames, "TrajectoryOptimizer.tool_frames")
        )
        return None

    def disable_tool_pose_tracking(self, tool_frames: Optional[Any] = None) -> None:
        self._ensure_alive()
        self._native.disable_tool_pose_tracking(
            _validate_tool_frames(tool_frames, "TrajectoryOptimizer.tool_frames")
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

    def reset_seed(self) -> None:
        self._ensure_alive()
        self._native.reset_seed()
        return None

    def reset_cuda_graph(self) -> None:
        self._ensure_alive()
        self._native.reset_cuda_graph()
        return None

    def destroy(self) -> None:
        if not self._destroyed:
            self._native.destroy()
            self._destroyed = True
        return None

    def update_tool_pose_criteria(
        self, tool_pose_criteria: Dict[str, ToolPoseCriteria]
    ) -> None:
        self._ensure_alive()
        if not isinstance(tool_pose_criteria, dict):
            raise value_error(
                "TrajectoryOptimizer.update_tool_pose_criteria",
                f"expected a mapping of frame to ToolPoseCriteria, got "
                f"{type(tool_pose_criteria).__name__}",
            )
        frames: List[str] = []
        payloads: List[List[float]] = []
        for frame, criteria in tool_pose_criteria.items():
            if not isinstance(frame, str) or not frame:
                raise value_error(
                    "TrajectoryOptimizer.update_tool_pose_criteria",
                    f"tool frame names must be non-empty strings, got {frame!r}",
                )
            if not isinstance(criteria, ToolPoseCriteria):
                raise value_error(
                    "TrajectoryOptimizer.update_tool_pose_criteria",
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
                "TrajectoryOptimizer.update_tool_relative_transform_criteria",
                f"expected a mapping of frame to ToolRelativeTransformCriteria, got "
                f"{type(criteria).__name__}",
            )
        frames: List[str] = []
        payloads: List[List[float]] = []
        for frame, item in criteria.items():
            if not isinstance(frame, str) or not frame:
                raise value_error(
                    "TrajectoryOptimizer.update_tool_relative_transform_criteria",
                    f"tool frame names must be non-empty strings, got {frame!r}",
                )
            if not isinstance(item, ToolRelativeTransformCriteria):
                raise value_error(
                    "TrajectoryOptimizer.update_tool_relative_transform_criteria",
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
                "TrajectoryOptimizer.update_tool_velocity_limit_criteria",
                f"expected a mapping of frame to ToolVelocityLimitCriteria, got "
                f"{type(criteria).__name__}",
            )
        frames: List[str] = []
        payloads: List[List[float]] = []
        for frame, item in criteria.items():
            if not isinstance(frame, str) or not frame:
                raise value_error(
                    "TrajectoryOptimizer.update_tool_velocity_limit_criteria",
                    f"tool frame names must be non-empty strings, got {frame!r}",
                )
            if not isinstance(item, ToolVelocityLimitCriteria):
                raise value_error(
                    "TrajectoryOptimizer.update_tool_velocity_limit_criteria",
                    f"criteria for '{frame}' must be a ToolVelocityLimitCriteria, got "
                    f"{type(item).__name__}",
                )
            frames.append(frame)
            payloads.append(_velocity_limit_payload(item))
        self._native.update_tool_velocity_limit_criteria(frames, payloads)
        return None

    def _final_tool_pose(
        self, joint_position: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        state = JointState.from_position(
            np.ascontiguousarray(joint_position, dtype=np.float32),
            joint_names=self._solver_joint_names(),
        )
        kinematics_state = self._get_kinematics().compute_kinematics(state)
        poses = kinematics_state.tool_poses
        position = np.asarray(
            as_numpy(poses.position, name="TrajectoryOptimizer.tool_poses.position"),
            dtype=np.float32,
        )
        quaternion = np.asarray(
            as_numpy(poses.quaternion, name="TrajectoryOptimizer.tool_poses.quaternion"),
            dtype=np.float32,
        )
        return position[0, 0, :, :], quaternion[0, 0, :, :]

    @staticmethod
    def _rotation_errors(
        tool_quaternion: np.ndarray, goal_quaternion: np.ndarray
    ) -> np.ndarray:
        tool_norm = np.sqrt(np.sum(tool_quaternion * tool_quaternion, axis=-1))
        goal_norm = np.sqrt(np.sum(goal_quaternion * goal_quaternion, axis=-1))
        tool_unit = tool_quaternion / np.maximum(tool_norm[:, None], np.float32(1.0e-12))
        goal_unit = goal_quaternion / np.maximum(goal_norm[..., None], np.float32(1.0e-12))
        dot = np.abs(np.sum(tool_unit[:, None, :] * goal_unit, axis=-1))
        dot = np.clip(dot, np.float32(0.0), np.float32(1.0))
        return 2.0 * np.arccos(dot)

    def _pose_endpoint_errors(
        self,
        positions: np.ndarray,
        goal_position: np.ndarray,
        goal_quaternion: np.ndarray,
        batch: int,
        success: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        position_error = np.full((batch, 1), np.nan, dtype=np.float32)
        rotation_error = np.full((batch, 1), np.nan, dtype=np.float32)
        for index in range(batch):
            if not bool(success[index, 0]):
                continue
            tool_position, tool_quaternion = self._final_tool_pose(
                positions[index, 0, -1, :]
            )
            target_position = goal_position[index, 0]
            target_quaternion = goal_quaternion[index, 0]
            position_distance = np.linalg.norm(
                tool_position[:, None, :] - target_position, axis=-1
            )
            rotation_distance = self._rotation_errors(tool_quaternion, target_quaternion)
            position_error[index, 0] = float(np.max(np.min(position_distance, axis=1)))
            rotation_error[index, 0] = float(np.max(np.min(rotation_distance, axis=1)))
        return position_error, rotation_error

    def _cspace_endpoint_errors(
        self,
        positions: np.ndarray,
        goal_positions: np.ndarray,
        batch: int,
        success: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        position_error = np.full((batch, 1), np.nan, dtype=np.float32)
        rotation_error = np.full((batch, 1), np.nan, dtype=np.float32)
        cspace_error = np.full((batch, 1), np.nan, dtype=np.float32)
        for index in range(batch):
            if not bool(success[index, 0]):
                continue
            final_position = positions[index, 0, -1, :]
            goal_position = goal_positions[index]
            tool_position, tool_quaternion = self._final_tool_pose(final_position)
            goal_tool_position, goal_tool_quaternion = self._final_tool_pose(goal_position)
            position_distance = np.linalg.norm(
                tool_position - goal_tool_position, axis=-1
            )
            rotation_distance = self._rotation_errors(
                tool_quaternion, goal_tool_quaternion[:, None, :]
            )
            position_error[index, 0] = float(np.max(position_distance))
            rotation_error[index, 0] = float(np.max(rotation_distance[:, 0]))
            cspace_error[index, 0] = float(
                np.max(np.abs(final_position - goal_position))
            )
        return position_error, rotation_error, cspace_error

    def _build_solve_result(
        self,
        lanes: List[Dict[str, Any]],
        *,
        elapsed: float,
        method: str,
        trajectory_source: str,
        goal_pose: Optional[tuple[np.ndarray, np.ndarray]] = None,
        goal_state_positions: Optional[np.ndarray] = None,
    ) -> TrajOptSolverResult:
        batch = len(lanes)
        success_flat = np.array([bool(lane["success"]) for lane in lanes], dtype=bool)
        any_success = bool(success_flat.any())
        success = success_flat.reshape(batch, 1)
        solution: Optional[np.ndarray] = None
        js_solution: Optional[JointState] = None
        interpolated_trajectory: Optional[JointState] = None
        last_tstep: Optional[np.ndarray] = None
        position_error: Optional[np.ndarray] = None
        rotation_error: Optional[np.ndarray] = None
        cspace_error: Optional[np.ndarray] = None
        names = self._solver_joint_names()
        dof = int(self._native.dof)
        tool_count = len(self._solver_tool_frames())
        if any_success:
            first = int(np.argmax(success_flat))
            solution_shape = tuple(lanes[first]["solution_shape"])
            position_shape = tuple(lanes[first]["position_shape"])
            controls = int(solution_shape[1])
            samples = int(position_shape[1])
            if samples > int(self.config.interpolation_buffer_size):
                raise value_error(
                    "TrajectoryOptimizer",
                    f"interpolated trajectory requires {samples} waypoints, exceeding "
                    f"interpolation_buffer_size={self.config.interpolation_buffer_size}",
                )
            solution = np.zeros((batch, 1, controls, dof), dtype=np.float32)
            positions = np.zeros((batch, 1, samples, dof), dtype=np.float32)
            velocity = np.zeros((batch, 1, samples, dof), dtype=np.float32)
            acceleration = np.zeros((batch, 1, samples, dof), dtype=np.float32)
            jerk = np.zeros((batch, 1, samples, dof), dtype=np.float32)
            dt = np.zeros((batch, 1), dtype=np.float32)
            last_tstep = np.zeros((batch, 1), dtype=np.int64)
            for index, lane in enumerate(lanes):
                if not bool(lane["success"]):
                    continue
                if tuple(lane["solution_shape"]) != solution_shape or tuple(
                    lane["position_shape"]
                ) != position_shape:
                    raise value_error(
                        "TrajectoryOptimizer", "batch lanes returned inconsistent trajectory shapes"
                    )
                solution[index, 0] = np.asarray(
                    lane["solution"], dtype=np.float32
                ).reshape(controls, dof)
                positions[index, 0] = np.asarray(
                    lane["position"], dtype=np.float32
                ).reshape(samples, dof)
                velocity[index, 0] = np.asarray(
                    lane["velocity"], dtype=np.float32
                ).reshape(samples, dof)
                acceleration[index, 0] = np.asarray(
                    lane["acceleration"], dtype=np.float32
                ).reshape(samples, dof)
                jerk[index, 0] = np.asarray(lane["jerk"], dtype=np.float32).reshape(
                    samples, dof
                )
                dt[index, 0] = float(lane["dt"])
                last_tstep[index, 0] = samples
            knot_dt = np.full((batch, 1), self._knot_dt, dtype=np.float32)
            js_solution = JointState(
                position=positions.copy(),
                velocity=velocity.copy(),
                acceleration=acceleration.copy(),
                jerk=jerk.copy(),
                joint_names=names,
                dt=dt.copy(),
                knot=solution.copy(),
                knot_dt=knot_dt,
            )
            interpolated_trajectory = JointState(
                position=positions,
                velocity=velocity,
                acceleration=acceleration,
                jerk=jerk,
                joint_names=names,
                dt=dt,
            )
            if method == "pose" and goal_pose is not None:
                position_error, rotation_error = self._pose_endpoint_errors(
                    positions, goal_pose[0], goal_pose[1], batch, success
                )
            elif method == "cspace" and goal_state_positions is not None:
                position_error, rotation_error, cspace_error = self._cspace_endpoint_errors(
                    positions, goal_state_positions, batch, success
                )
        cost = np.array(
            [[float(lane["cost"])] for lane in lanes], dtype=np.float32
        ).reshape(batch, 1)
        debug_info: Dict[str, Any] = {
            "method": method,
            "iterations": [int(lane["iterations"]) for lane in lanes],
            "valid_steps": [int(lane["valid_steps"]) for lane in lanes],
            "total_steps": [int(lane["total_steps"]) for lane in lanes],
            "knot_dt": self._knot_dt,
        }
        reasons = [lane["reason"] for lane in lanes if lane.get("reason")]
        if reasons:
            debug_info["reason"] = reasons[0]
            debug_info["reasons"] = reasons
        return TrajOptSolverResult(
            success=success,
            solution=solution,
            js_solution=js_solution,
            position_error=position_error,
            rotation_error=rotation_error,
            cspace_error=cspace_error,
            goalset_index=(
                np.zeros((batch, 1, tool_count), dtype=np.int32)
                if any_success
                else None
            ),
            solve_time=float(elapsed),
            total_time=float(elapsed),
            debug_info=debug_info,
            optimized_seeds=None if solution is None else solution.copy(),
            metrics=None,
            position_tolerance=float(self.config.position_tolerance),
            orientation_tolerance=float(self.config.orientation_tolerance),
            seed_rank=np.zeros((batch, 1), dtype=np.int64),
            seed_cost=cost,
            batch_size=batch,
            num_seeds=1,
            total_cost_reshaped=cost.copy(),
            solution_state=None,
            feasible=success.copy(),
            interpolated_trajectory=interpolated_trajectory,
            interpolated_last_tstep=last_tstep,
            interpolated_metrics=None,
            maximum_trajectory_dt=float(self.config.maximum_trajectory_dt),
            minimum_trajectory_dt=float(self.config.minimum_trajectory_dt),
            trajectory_source=trajectory_source,
            timeopt_duration=None,
            timeopt_time=0.0,
            path_position_error=None,
            path_rotation_error=None,
            waypoint_indices=None,
            spline_trajectory=None,
        )

    def solve_cspace(
        self,
        goal_state: JointState,
        current_state: JointState,
        seed_traj: Optional[Any] = None,
        return_seeds: int = 1,
        num_seeds: Optional[int] = None,
        dt: Optional[Any] = None,
        finetune_attempts: int = 1,
        initial_iters: Optional[int] = None,
        time_optimal_iters: Optional[int] = 25,
        finetune_iters: Optional[int] = 25,
        finetune_dt_scale: float = 0.6,
        initial_dt_scale: Optional[float] = 1.25,
        tool_relative_transform_target: Optional[Any] = None,
    ) -> TrajOptSolverResult:
        """Optimize a collision-free joint-space path to ``goal_state``."""
        self._ensure_alive()
        names = self._solver_joint_names()
        goal_positions, _ = _state_position_and_names(
            goal_state, names, "TrajectoryOptimizer.solve_cspace.goal_state"
        )
        current_positions, _ = _state_position_and_names(
            current_state, names, "TrajectoryOptimizer.solve_cspace.current_state"
        )
        if goal_positions.shape[0] != current_positions.shape[0]:
            raise value_error(
                "TrajectoryOptimizer.solve_cspace",
                f"goal_state batch {goal_positions.shape[0]} does not match current_state "
                f"batch {current_positions.shape[0]}",
            )
        batch = int(current_positions.shape[0])
        if batch > int(self.config.max_batch_size):
            raise value_error(
                "TrajectoryOptimizer.solve_cspace",
                f"batch_size={batch} exceeds config.max_batch_size={self.config.max_batch_size}",
            )
        if seed_traj is not None:
            raise not_implemented_error(
                "TrajectoryOptimizer.solve_cspace.seed_traj",
                "[RUST_BLOCKED_ALGORITHM] seed_traj seeding is not implemented in the "
                "stage-1 Rust TrajOpt solver",
            )
        if dt is not None:
            raise not_implemented_error(
                "TrajectoryOptimizer.solve_cspace.dt",
                "[RUST_BLOCKED_ALGORITHM] manual dt overrides are not implemented in the "
                "stage-1 Rust TrajOpt solver",
            )
        if tool_relative_transform_target is not None:
            raise not_implemented_error(
                "TrajectoryOptimizer.solve_cspace.tool_relative_transform_target",
                "[RUST_BLOCKED_ALGORITHM] relative tool-transform targets are not "
                "implemented in the stage-1 Rust TrajOpt solver",
            )
        return_seeds = _integer(
            return_seeds, "TrajectoryOptimizer.solve_cspace.return_seeds", minimum=1
        )
        if return_seeds != 1:
            raise not_implemented_error(
                "TrajectoryOptimizer.solve_cspace.return_seeds",
                "[RUST_BLOCKED_ALGORITHM] multiple retained seeds are not supported by "
                "the stage-1 Rust TrajOpt solver",
            )
        if num_seeds is not None:
            _integer(num_seeds, "TrajectoryOptimizer.solve_cspace.num_seeds", minimum=1)
        _validate_solve_tuning(
            finetune_attempts,
            initial_iters,
            time_optimal_iters,
            finetune_iters,
            finetune_dt_scale,
            initial_dt_scale,
            "TrajectoryOptimizer.solve_cspace",
        )
        started = time.perf_counter()
        lanes: List[Dict[str, Any]] = []
        for index in range(batch):
            lanes.append(
                self._native.solve_cspace(
                    goal_position=np.ascontiguousarray(
                        goal_positions[index : index + 1], dtype=np.float32
                    ),
                    current_position=np.ascontiguousarray(
                        current_positions[index : index + 1], dtype=np.float32
                    ),
                    goal_names=names,
                    current_names=names,
                )
            )
        elapsed = time.perf_counter() - started
        return self._build_solve_result(
            lanes,
            elapsed=elapsed,
            method="cspace",
            trajectory_source="trajopt",
            goal_state_positions=goal_positions,
        )

    def solve_pose(
        self,
        goal_tool_poses: GoalToolPose,
        current_state: JointState,
        seed_config: Optional[Any] = None,
        seed_traj: Optional[Any] = None,
        return_seeds: int = 1,
        num_seeds: Optional[int] = None,
        dt: Optional[Any] = None,
        use_implicit_goal: bool = False,
        finetune_attempts: int = 1,
        goal_state: Optional[JointState] = None,
        initial_iters: Optional[int] = None,
        time_optimal_iters: Optional[int] = 25,
        finetune_iters: Optional[int] = 25,
        finetune_dt_scale: float = 0.6,
        initial_dt_scale: Optional[float] = 1.25,
        tool_relative_transform_target: Optional[Any] = None,
        *,
        track_intermediate: bool = False,
        track_orientation: bool = True,
        path_tolerance: Optional[Any] = None,
        final_tolerance: Optional[Any] = None,
    ) -> TrajOptSolverResult:
        """Optimize a collision-free path reaching ``goal_tool_poses``."""
        self._ensure_alive()
        names = self._solver_joint_names()
        tool_frames = self._solver_tool_frames()
        track_intermediate = _bool(
            track_intermediate, "TrajectoryOptimizer.solve_pose.track_intermediate"
        )
        _bool(track_orientation, "TrajectoryOptimizer.solve_pose.track_orientation")
        if track_intermediate:
            raise not_implemented_error(
                "TrajectoryOptimizer.solve_pose.track_intermediate",
                "[RUST_BLOCKED_ALGORITHM] waypoint tracking is not implemented in the "
                "stage-1 Rust TrajOpt solver",
            )
        use_implicit_goal = _bool(
            use_implicit_goal, "TrajectoryOptimizer.solve_pose.use_implicit_goal"
        )
        if tool_relative_transform_target is not None:
            raise not_implemented_error(
                "TrajectoryOptimizer.solve_pose.tool_relative_transform_target",
                "[RUST_BLOCKED_ALGORITHM] relative tool-transform targets are not "
                "implemented in the stage-1 Rust TrajOpt solver",
            )
        for value, name in (
            (seed_config, "seed_config"),
            (seed_traj, "seed_traj"),
            (dt, "dt"),
        ):
            if value is not None:
                raise not_implemented_error(
                    f"TrajectoryOptimizer.solve_pose.{name}",
                    f"[RUST_BLOCKED_ALGORITHM] {name} overrides are not implemented in "
                    "the stage-1 Rust TrajOpt solver",
                )
        return_seeds = _integer(
            return_seeds, "TrajectoryOptimizer.solve_pose.return_seeds", minimum=1
        )
        if return_seeds != 1:
            raise not_implemented_error(
                "TrajectoryOptimizer.solve_pose.return_seeds",
                "[RUST_BLOCKED_ALGORITHM] multiple retained seeds are not supported by "
                "the stage-1 Rust TrajOpt solver",
            )
        if num_seeds is not None:
            _integer(num_seeds, "TrajectoryOptimizer.solve_pose.num_seeds", minimum=1)
        _validate_solve_tuning(
            finetune_attempts,
            initial_iters,
            time_optimal_iters,
            finetune_iters,
            finetune_dt_scale,
            initial_dt_scale,
            "TrajectoryOptimizer.solve_pose",
        )
        frames, position, quaternion = _goal_arrays(
            goal_tool_poses,
            tool_frames,
            "TrajectoryOptimizer.solve_pose.goal_tool_poses",
        )
        if position.shape[1] != 1:
            position = np.ascontiguousarray(position[:, -1:, :, :, :], dtype=np.float32)
            quaternion = np.ascontiguousarray(
                quaternion[:, -1:, :, :, :], dtype=np.float32
            )
        num_goalset = int(position.shape[3])
        if num_goalset > int(self.config.max_goalset):
            raise value_error(
                "TrajectoryOptimizer.solve_pose",
                f"num_goalset={num_goalset} exceeds config.max_goalset={self.config.max_goalset}",
            )
        current_positions, _ = _state_position_and_names(
            current_state, names, "TrajectoryOptimizer.solve_pose.current_state"
        )
        goal_batch = int(position.shape[0])
        current_batch = int(current_positions.shape[0])
        if goal_batch == 1 and current_batch > 1:
            position = np.ascontiguousarray(
                np.repeat(position, current_batch, axis=0), dtype=np.float32
            )
            quaternion = np.ascontiguousarray(
                np.repeat(quaternion, current_batch, axis=0), dtype=np.float32
            )
            goal_batch = current_batch
        elif goal_batch != current_batch:
            raise value_error(
                "TrajectoryOptimizer.solve_pose",
                f"goal batch {goal_batch} does not match current_state batch {current_batch}",
            )
        batch = current_batch
        if batch > int(self.config.max_batch_size):
            raise value_error(
                "TrajectoryOptimizer.solve_pose",
                f"batch_size={batch} exceeds config.max_batch_size={self.config.max_batch_size}",
            )
        if goal_state is not None:
            if not use_implicit_goal:
                raise not_implemented_error(
                    "TrajectoryOptimizer.solve_pose.goal_state",
                    "[RUST_BLOCKED_ALGORITHM] explicit goal_state seeding without "
                    "use_implicit_goal is not implemented in the stage-1 Rust TrajOpt solver",
                )
            goal_positions, _ = _state_position_and_names(
                goal_state, names, "TrajectoryOptimizer.solve_pose.goal_state"
            )
            if goal_positions.shape[0] != batch:
                raise value_error(
                    "TrajectoryOptimizer.solve_pose",
                    f"goal_state batch {goal_positions.shape[0]} does not match batch {batch}",
                )
            started = time.perf_counter()
            lanes: List[Dict[str, Any]] = []
            for index in range(batch):
                lanes.append(
                    self._native.solve_cspace(
                        goal_position=np.ascontiguousarray(
                            goal_positions[index : index + 1], dtype=np.float32
                        ),
                        current_position=np.ascontiguousarray(
                            current_positions[index : index + 1], dtype=np.float32
                        ),
                        goal_names=names,
                        current_names=names,
                    )
                )
            elapsed = time.perf_counter() - started
            return self._build_solve_result(
                lanes,
                elapsed=elapsed,
                method="cspace",
                trajectory_source="trajopt",
                goal_state_positions=goal_positions,
            )
        if use_implicit_goal:
            raise not_implemented_error(
                "TrajectoryOptimizer.solve_pose.use_implicit_goal",
                "[RUST_BLOCKED_ALGORITHM] use_implicit_goal without an explicit goal_state "
                "is not implemented in the stage-1 Rust TrajOpt solver",
            )
        started = time.perf_counter()
        lanes = []
        for index in range(batch):
            lanes.append(
                self._native.solve_pose(
                    tool_frames=frames,
                    position=np.ascontiguousarray(
                        position[index : index + 1], dtype=np.float32
                    ),
                    quaternion=np.ascontiguousarray(
                        quaternion[index : index + 1], dtype=np.float32
                    ),
                    current_position=np.ascontiguousarray(
                        current_positions[index : index + 1], dtype=np.float32
                    ),
                    current_names=names,
                )
            )
        elapsed = time.perf_counter() - started
        return self._build_solve_result(
            lanes,
            elapsed=elapsed,
            method="pose",
            trajectory_source="trajopt",
            goal_pose=(position, quaternion),
        )

    def _evaluate_native(
        self,
        metrics: List[List[Dict[str, Any]]],
        endpoints: np.ndarray,
        *,
        elapsed: float,
        method: str,
        trajectory_source: str,
        mask: np.ndarray,
        return_seeds: int,
        goal_positions: Optional[np.ndarray] = None,
    ) -> TrajOptSolverResult:
        batch, num_seeds, dof = endpoints.shape
        success = np.zeros((batch, num_seeds), dtype=bool)
        feasible = np.zeros((batch, num_seeds), dtype=bool)
        position_error = np.zeros((batch, num_seeds), dtype=np.float32)
        rotation_error = np.zeros((batch, num_seeds), dtype=np.float32)
        cspace_error = (
            np.zeros((batch, num_seeds), dtype=np.float32)
            if method == "cspace"
            else None
        )
        costs = np.zeros((batch, num_seeds), dtype=np.float32)
        pose_costs = np.zeros((batch, num_seeds), dtype=np.float32)
        cspace_costs = np.zeros((batch, num_seeds), dtype=np.float32)
        collision_costs = np.zeros((batch, num_seeds), dtype=np.float32)
        durations = np.zeros((batch, num_seeds), dtype=np.float32)
        position_tolerance = float(self.config.position_tolerance)
        orientation_tolerance = float(self.config.orientation_tolerance)
        for batch_index in range(batch):
            for seed_index in range(num_seeds):
                raw = metrics[batch_index][seed_index]
                cost = float(raw["cost"])
                pose_cost = float(raw["pose_cost"])
                cspace_cost = float(raw["cspace_cost"])
                collision_cost = float(raw["collision_cost"])
                pos_err = float(raw["position_error"])
                rot_err = float(raw["rotation_error"])
                duration = float(raw["duration"])
                collision_free = (
                    math.isfinite(cost)
                    and math.isfinite(collision_cost)
                    and collision_cost <= 0.0
                    and math.isfinite(cspace_cost)
                    and cspace_cost <= 0.0
                )
                converged = (
                    math.isfinite(pos_err)
                    and math.isfinite(rot_err)
                    and pos_err <= position_tolerance
                    and rot_err <= orientation_tolerance
                )
                accepted = collision_free and converged and bool(mask[batch_index, seed_index])
                feasible[batch_index, seed_index] = collision_free and bool(
                    mask[batch_index, seed_index]
                )
                success[batch_index, seed_index] = accepted
                position_error[batch_index, seed_index] = pos_err
                rotation_error[batch_index, seed_index] = rot_err
                costs[batch_index, seed_index] = cost
                pose_costs[batch_index, seed_index] = pose_cost
                cspace_costs[batch_index, seed_index] = cspace_cost
                collision_costs[batch_index, seed_index] = collision_cost
                durations[batch_index, seed_index] = duration
                if cspace_error is not None and goal_positions is not None:
                    cspace_error[batch_index, seed_index] = float(
                        np.max(
                            np.abs(
                                np.asarray(endpoints[batch_index, seed_index])
                                - np.asarray(goal_positions[batch_index])
                            )
                        )
                    )
        selected_success = np.zeros((batch, return_seeds), dtype=bool)
        selected_feasible = np.zeros((batch, return_seeds), dtype=bool)
        selected_position = np.zeros((batch, return_seeds), dtype=np.float32)
        selected_rotation = np.zeros((batch, return_seeds), dtype=np.float32)
        selected_cspace = (
            np.zeros((batch, return_seeds), dtype=np.float32)
            if cspace_error is not None
            else None
        )
        selected_cost = np.zeros((batch, return_seeds), dtype=np.float32)
        selected_rank = np.zeros((batch, return_seeds), dtype=np.int64)
        selected_pose_cost = np.zeros((batch, return_seeds), dtype=np.float32)
        selected_cspace_cost = np.zeros((batch, return_seeds), dtype=np.float32)
        selected_collision_cost = np.zeros((batch, return_seeds), dtype=np.float32)
        selected_duration = np.zeros((batch, return_seeds), dtype=np.float32)
        for batch_index in range(batch):
            order = sorted(
                range(num_seeds),
                key=lambda seed_index: (
                    0 if success[batch_index, seed_index] else 1,
                    costs[batch_index, seed_index]
                    if math.isfinite(float(costs[batch_index, seed_index]))
                    else float("inf"),
                    seed_index,
                ),
            )[:return_seeds]
            for rank_index, seed_index in enumerate(order):
                selected_success[batch_index, rank_index] = success[batch_index, seed_index]
                selected_feasible[batch_index, rank_index] = feasible[
                    batch_index, seed_index
                ]
                selected_position[batch_index, rank_index] = position_error[
                    batch_index, seed_index
                ]
                selected_rotation[batch_index, rank_index] = rotation_error[
                    batch_index, seed_index
                ]
                if selected_cspace is not None:
                    selected_cspace[batch_index, rank_index] = cspace_error[
                        batch_index, seed_index
                    ]
                selected_cost[batch_index, rank_index] = costs[batch_index, seed_index]
                selected_rank[batch_index, rank_index] = seed_index
                selected_pose_cost[batch_index, rank_index] = pose_costs[
                    batch_index, seed_index
                ]
                selected_cspace_cost[batch_index, rank_index] = cspace_costs[
                    batch_index, seed_index
                ]
                selected_collision_cost[batch_index, rank_index] = collision_costs[
                    batch_index, seed_index
                ]
                selected_duration[batch_index, rank_index] = durations[
                    batch_index, seed_index
                ]
        return TrajOptSolverResult(
            success=selected_success,
            solution=None,
            js_solution=None,
            position_error=selected_position,
            rotation_error=selected_rotation,
            cspace_error=selected_cspace,
            goalset_index=None,
            solve_time=0.0,
            total_time=float(elapsed),
            debug_info={
                "trajectory_source": trajectory_source,
                "cost": selected_cost,
                "pose_cost": selected_pose_cost,
                "cspace_cost": selected_cspace_cost,
                "collision_cost": selected_collision_cost,
                "duration": selected_duration,
                "seed_cost": costs,
                "required_trajectory_dt": None,
            },
            optimized_seeds=endpoints.reshape(batch, num_seeds, 1, dof),
            metrics=None,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            seed_rank=selected_rank,
            seed_cost=selected_cost,
            batch_size=batch,
            num_seeds=num_seeds,
            total_cost_reshaped=selected_cost.copy(),
            solution_state=None,
            feasible=selected_feasible,
            interpolated_trajectory=None,
            interpolated_last_tstep=None,
            interpolated_metrics=None,
            maximum_trajectory_dt=float(self.config.maximum_trajectory_dt),
            minimum_trajectory_dt=float(self.config.minimum_trajectory_dt),
            trajectory_source=trajectory_source,
            timeopt_duration=None,
            timeopt_time=0.0,
            path_position_error=None,
            path_rotation_error=None,
            waypoint_indices=None,
            spline_trajectory=None,
        )

    def evaluate_pose_seed(
        self,
        goal_tool_poses: GoalToolPose,
        current_state: JointState,
        seed_traj: Any,
        use_implicit_goal: bool = True,
        return_seeds: int = 1,
        trajectory_source: str = "fitted_seed",
        seed_valid_mask: Optional[Any] = None,
        tool_relative_transform_target: Optional[Any] = None,
    ) -> TrajOptSolverResult:
        """Evaluate fixed pose-planning seeds without running optimization."""
        self._ensure_alive()
        if tool_relative_transform_target is not None:
            raise not_implemented_error(
                "TrajectoryOptimizer.evaluate_pose_seed.tool_relative_transform_target",
                "[RUST_BLOCKED_ALGORITHM] relative tool-transform targets are not "
                "implemented in the stage-1 Rust TrajOpt solver",
            )
        _bool(use_implicit_goal, "TrajectoryOptimizer.evaluate_pose_seed.use_implicit_goal")
        return_seeds = _integer(
            return_seeds, "TrajectoryOptimizer.evaluate_pose_seed.return_seeds", minimum=1
        )
        trajectory_source = _string(
            trajectory_source, "TrajectoryOptimizer.evaluate_pose_seed.trajectory_source"
        )
        if not trajectory_source.strip():
            raise value_error(
                "TrajectoryOptimizer.evaluate_pose_seed.trajectory_source",
                "trajectory_source must be non-empty",
            )
        names = self._solver_joint_names()
        tool_frames = self._solver_tool_frames()
        dof = int(self._native.dof)
        frames, position, quaternion = _goal_arrays(
            goal_tool_poses,
            tool_frames,
            "TrajectoryOptimizer.evaluate_pose_seed.goal_tool_poses",
        )
        if len(frames) != 1:
            raise not_implemented_error(
                "TrajectoryOptimizer.evaluate_pose_seed",
                "[RUST_BLOCKED_ALGORITHM] evaluate_pose_seed supports a single tool frame "
                "in the stage-1 Rust TrajOpt solver",
            )
        if position.shape[1] != 1:
            raise not_implemented_error(
                "TrajectoryOptimizer.evaluate_pose_seed",
                "[RUST_BLOCKED_ALGORITHM] evaluate_pose_seed supports horizon one in the "
                "stage-1 Rust TrajOpt solver",
            )
        if position.shape[3] != 1:
            raise not_implemented_error(
                "TrajectoryOptimizer.evaluate_pose_seed",
                "[RUST_BLOCKED_ALGORITHM] evaluate_pose_seed supports a single goal set in "
                "the stage-1 Rust TrajOpt solver",
            )
        current_positions, _ = _state_position_and_names(
            current_state, names, "TrajectoryOptimizer.evaluate_pose_seed.current_state"
        )
        batch = int(current_positions.shape[0])
        if batch > int(self.config.max_batch_size):
            raise value_error(
                "TrajectoryOptimizer.evaluate_pose_seed",
                f"batch_size={batch} exceeds config.max_batch_size={self.config.max_batch_size}",
            )
        if position.shape[0] == 1 and batch > 1:
            position = np.ascontiguousarray(np.repeat(position, batch, axis=0), dtype=np.float32)
            quaternion = np.ascontiguousarray(
                np.repeat(quaternion, batch, axis=0), dtype=np.float32
            )
        elif position.shape[0] != batch:
            raise value_error(
                "TrajectoryOptimizer.evaluate_pose_seed",
                f"goal batch {position.shape[0]} does not match current_state batch {batch}",
            )
        endpoints = _seed_endpoints(
            seed_traj, batch, dof, names, "TrajectoryOptimizer.evaluate_pose_seed.seed_traj"
        )
        num_seeds = int(endpoints.shape[1])
        if return_seeds > num_seeds:
            raise value_error(
                "TrajectoryOptimizer.evaluate_pose_seed",
                f"return_seeds {return_seeds} exceeds num_seeds {num_seeds}",
            )
        mask = _seed_mask(
            seed_valid_mask,
            batch,
            num_seeds,
            "TrajectoryOptimizer.evaluate_pose_seed.seed_valid_mask",
        )
        started = time.perf_counter()
        metrics: List[List[Dict[str, Any]]] = []
        for batch_index in range(batch):
            goal_position = np.ascontiguousarray(position[batch_index, 0, 0, 0, :], dtype=np.float32)
            goal_quaternion = np.ascontiguousarray(
                quaternion[batch_index, 0, 0, 0, :], dtype=np.float32
            )
            batch_metrics = []
            for seed_index in range(num_seeds):
                batch_metrics.append(
                    self._native.evaluate_pose_seed(
                        position=goal_position,
                        quaternion=goal_quaternion,
                        current_position=np.ascontiguousarray(
                            current_positions[batch_index : batch_index + 1], dtype=np.float32
                        ),
                        seed_position=np.ascontiguousarray(
                            endpoints[batch_index, seed_index].reshape(1, dof), dtype=np.float32
                        ),
                        current_names=names,
                        seed_names=names,
                    )
                )
            metrics.append(batch_metrics)
        elapsed = time.perf_counter() - started
        return self._evaluate_native(
            metrics,
            endpoints,
            elapsed=elapsed,
            method="pose",
            trajectory_source=trajectory_source,
            mask=mask,
            return_seeds=return_seeds,
        )

    def evaluate_cspace_seed(
        self,
        goal_state: JointState,
        current_state: JointState,
        seed_traj: Any,
        return_seeds: int = 1,
        trajectory_source: str = "fitted_seed",
        seed_valid_mask: Optional[Any] = None,
        tool_relative_transform_target: Optional[Any] = None,
    ) -> TrajOptSolverResult:
        """Evaluate fixed configuration-space seeds without running optimization."""
        self._ensure_alive()
        if tool_relative_transform_target is not None:
            raise not_implemented_error(
                "TrajectoryOptimizer.evaluate_cspace_seed.tool_relative_transform_target",
                "[RUST_BLOCKED_ALGORITHM] relative tool-transform targets are not "
                "implemented in the stage-1 Rust TrajOpt solver",
            )
        return_seeds = _integer(
            return_seeds,
            "TrajectoryOptimizer.evaluate_cspace_seed.return_seeds",
            minimum=1,
        )
        trajectory_source = _string(
            trajectory_source, "TrajectoryOptimizer.evaluate_cspace_seed.trajectory_source"
        )
        if not trajectory_source.strip():
            raise value_error(
                "TrajectoryOptimizer.evaluate_cspace_seed.trajectory_source",
                "trajectory_source must be non-empty",
            )
        names = self._solver_joint_names()
        dof = int(self._native.dof)
        goal_positions, _ = _state_position_and_names(
            goal_state, names, "TrajectoryOptimizer.evaluate_cspace_seed.goal_state"
        )
        current_positions, _ = _state_position_and_names(
            current_state, names, "TrajectoryOptimizer.evaluate_cspace_seed.current_state"
        )
        if goal_positions.shape[0] == 1 and current_positions.shape[0] > 1:
            goal_positions = np.ascontiguousarray(
                np.repeat(goal_positions, current_positions.shape[0], axis=0),
                dtype=np.float32,
            )
        elif goal_positions.shape[0] != current_positions.shape[0]:
            raise value_error(
                "TrajectoryOptimizer.evaluate_cspace_seed",
                f"goal_state batch {goal_positions.shape[0]} does not match current_state "
                f"batch {current_positions.shape[0]}",
            )
        batch = int(current_positions.shape[0])
        if batch > int(self.config.max_batch_size):
            raise value_error(
                "TrajectoryOptimizer.evaluate_cspace_seed",
                f"batch_size={batch} exceeds config.max_batch_size={self.config.max_batch_size}",
            )
        endpoints = _seed_endpoints(
            seed_traj,
            batch,
            dof,
            names,
            "TrajectoryOptimizer.evaluate_cspace_seed.seed_traj",
        )
        num_seeds = int(endpoints.shape[1])
        if return_seeds > num_seeds:
            raise value_error(
                "TrajectoryOptimizer.evaluate_cspace_seed",
                f"return_seeds {return_seeds} exceeds num_seeds {num_seeds}",
            )
        mask = _seed_mask(
            seed_valid_mask,
            batch,
            num_seeds,
            "TrajectoryOptimizer.evaluate_cspace_seed.seed_valid_mask",
        )
        started = time.perf_counter()
        metrics: List[List[Dict[str, Any]]] = []
        for batch_index in range(batch):
            batch_metrics = []
            for seed_index in range(num_seeds):
                batch_metrics.append(
                    self._native.evaluate_cspace_seed(
                        goal_position=np.ascontiguousarray(
                            goal_positions[batch_index : batch_index + 1], dtype=np.float32
                        ),
                        current_position=np.ascontiguousarray(
                            current_positions[batch_index : batch_index + 1], dtype=np.float32
                        ),
                        seed_position=np.ascontiguousarray(
                            endpoints[batch_index, seed_index].reshape(1, dof), dtype=np.float32
                        ),
                        goal_names=names,
                        current_names=names,
                        seed_names=names,
                    )
                )
            metrics.append(batch_metrics)
        elapsed = time.perf_counter() - started
        return self._evaluate_native(
            metrics,
            endpoints,
            elapsed=elapsed,
            method="cspace",
            trajectory_source=trajectory_source,
            mask=mask,
            return_seeds=return_seeds,
            goal_positions=goal_positions,
        )

    def _extract_controls(self, js_optimized: Any, context: str) -> tuple[np.ndarray, float]:
        dof = int(self._native.dof)
        if isinstance(js_optimized, TrajOptSolverResult):
            if js_optimized.solution is None:
                raise value_error(
                    context, "result has no spline controls; solve first or pass a successful result"
                )
            controls = np.asarray(js_optimized.solution, dtype=np.float32)
            if js_optimized.js_solution is not None and js_optimized.js_solution.knot_dt is not None:
                knot_values = np.asarray(
                    as_numpy(js_optimized.js_solution.knot_dt, name=f"{context}.knot_dt"),
                    dtype=np.float32,
                ).reshape(-1)
                if knot_values.size == 0:
                    raise value_error(context, "knot_dt is empty")
                knot_dt = float(knot_values[0])
            else:
                knot_dt = self._knot_dt
        elif isinstance(js_optimized, JointState):
            position = np.asarray(
                as_numpy(js_optimized.position, name=f"{context}.position"),
                dtype=np.float32,
            )
            if js_optimized.knot is not None:
                controls = np.asarray(
                    as_numpy(js_optimized.knot, name=f"{context}.knot"),
                    dtype=np.float32,
                )
            elif position.ndim >= 2 and position.shape[-1] == dof and position.shape[-2] >= 4:
                controls = position
            else:
                raise value_error(context, "Knots not set for bspline interpolation")
            if js_optimized.knot_dt is not None:
                knot_values = np.asarray(
                    as_numpy(js_optimized.knot_dt, name=f"{context}.knot_dt"),
                    dtype=np.float32,
                ).reshape(-1)
                if knot_values.size == 0:
                    raise value_error(context, "knot_dt is empty")
                knot_dt = float(knot_values[0])
            else:
                knot_dt = self._knot_dt
        else:
            raise value_error(
                context,
                f"expected a TrajOptSolverResult or JointState, got {type(js_optimized).__name__}",
            )
        if not np.isfinite(controls).all():
            raise value_error(context, "controls contain a non-finite value")
        if controls.ndim == 2:
            if controls.shape[1] != dof:
                raise value_error(
                    context, f"expected {dof} joints on the last axis, got {controls.shape}"
                )
            controls = controls.reshape(1, controls.shape[0], dof)
        elif controls.ndim == 3:
            if controls.shape[2] != dof:
                raise value_error(
                    context, f"expected {dof} joints on the last axis, got {controls.shape}"
                )
            if controls.shape[0] != 1:
                raise value_error(context, "only a single trajectory is supported")
        elif controls.ndim == 4:
            if (
                controls.shape[0] != 1
                or controls.shape[1] != 1
                or controls.shape[3] != dof
            ):
                raise value_error(context, "only a single [1, 1, controls, dof] trajectory is supported")
            controls = controls.reshape(1, controls.shape[2], dof)
        else:
            raise value_error(context, f"unsupported controls shape {controls.shape}")
        if controls.shape[1] < 5:
            raise value_error(
                context,
                f"expected at least 5 controls for a cubic spline, got {controls.shape[1]}",
            )
        if not math.isfinite(knot_dt) or knot_dt <= 0.0:
            raise value_error(context, "knot_dt must be finite and positive")
        return np.ascontiguousarray(controls, dtype=np.float32), float(knot_dt)

    def get_interpolated_trajectory(self, js_optimized: Any) -> tuple[JointState, np.ndarray, bool]:
        """Interpolate optimized controls into a dense joint-state trajectory."""
        self._ensure_alive()
        controls, knot_dt = self._extract_controls(
            js_optimized, "TrajectoryOptimizer.get_interpolated_trajectory"
        )
        max_dt = _finite_float(
            self.config.interpolation_dt,
            "TrajectoryOptimizer.get_interpolated_trajectory.interpolation_dt",
            positive=True,
        )
        raw = self._native.interpolate_controls(
            controls=controls, knot_dt=knot_dt, max_dt=float(max_dt)
        )
        position = np.ascontiguousarray(raw["position"], dtype=np.float32)
        velocity = np.ascontiguousarray(raw["velocity"], dtype=np.float32)
        acceleration = np.ascontiguousarray(raw["acceleration"], dtype=np.float32)
        jerk = np.ascontiguousarray(raw["jerk"], dtype=np.float32)
        state = JointState(
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            jerk=jerk,
            joint_names=list(raw["joint_names"]),
            dt=np.asarray([float(raw["dt"])], dtype=np.float32),
        )
        samples = int(position.shape[-2])
        return state, np.asarray([samples], dtype=np.int32), False

    def refine_timestep(self, result: Any, max_dt: Optional[float] = None) -> float:
        """Return the refined dense time step for a successful result or knot state."""
        self._ensure_alive()
        controls, knot_dt = self._extract_controls(
            result, "TrajectoryOptimizer.refine_timestep"
        )
        if max_dt is None:
            max_dt = self.config.interpolation_dt
        max_dt = _finite_float(
            max_dt, "TrajectoryOptimizer.refine_timestep.max_dt", positive=True
        )
        return float(
            self._native.refine_controls_timestep(
                controls=controls, knot_dt=knot_dt, max_dt=float(max_dt)
            )
        )

    def compute_trajectory_dt(
        self,
        trajectory: Any,
        epsilon: float = 0.001,
        scale_dt: bool = True,
    ) -> np.ndarray:
        """Compute the uniform time step required by velocity, acceleration, and jerk limits."""
        self._ensure_alive()
        if isinstance(trajectory, TrajOptSolverResult):
            joint_state = trajectory.interpolated_trajectory or trajectory.js_solution
            if joint_state is None:
                raise value_error(
                    "TrajectoryOptimizer.compute_trajectory_dt",
                    "result has no trajectory",
                )
        elif isinstance(trajectory, JointState):
            joint_state = trajectory
        else:
            raise value_error(
                "TrajectoryOptimizer.compute_trajectory_dt",
                f"expected a JointState or TrajOptSolverResult, got {type(trajectory).__name__}",
            )
        for name in ("velocity", "acceleration", "jerk"):
            if getattr(joint_state, name, None) is None:
                raise value_error(
                    "TrajectoryOptimizer.compute_trajectory_dt",
                    "compute_trajectory_dt requires velocity, acceleration, and jerk.",
                )
        epsilon = _finite_float(
            epsilon, "TrajectoryOptimizer.compute_trajectory_dt.epsilon", nonnegative=True
        )
        scale_dt = _bool(scale_dt, "TrajectoryOptimizer.compute_trajectory_dt.scale_dt")
        position = np.asarray(joint_state.position, dtype=np.float32)
        if position.ndim < 2:
            raise value_error(
                "TrajectoryOptimizer.compute_trajectory_dt",
                "trajectory requires a horizon dimension",
            )
        velocity = np.asarray(joint_state.velocity, dtype=np.float32)
        acceleration = np.asarray(joint_state.acceleration, dtype=np.float32)
        jerk = np.asarray(joint_state.jerk, dtype=np.float32)
        if (
            velocity.shape != position.shape
            or acceleration.shape != position.shape
            or jerk.shape != position.shape
        ):
            raise value_error(
                "TrajectoryOptimizer.compute_trajectory_dt",
                "velocity, acceleration, and jerk must match position shape",
            )
        if not (
            np.isfinite(velocity).all()
            and np.isfinite(acceleration).all()
            and np.isfinite(jerk).all()
        ):
            raise value_error(
                "TrajectoryOptimizer.compute_trajectory_dt",
                "trajectory derivatives contain a non-finite value",
            )
        limits = self._get_kinematics().get_joint_limits()
        velocity_limits = np.maximum(
            np.abs(np.asarray(limits.velocity[0], dtype=np.float32)),
            np.abs(np.asarray(limits.velocity[1], dtype=np.float32)),
        )
        acceleration_limits = np.maximum(
            np.abs(np.asarray(limits.acceleration[0], dtype=np.float32)),
            np.abs(np.asarray(limits.acceleration[1], dtype=np.float32)),
        )
        jerk_limits = np.maximum(
            np.abs(np.asarray(limits.jerk[0], dtype=np.float32)),
            np.abs(np.asarray(limits.jerk[1], dtype=np.float32)),
        )
        for name, values in (
            ("velocity", velocity_limits),
            ("acceleration", acceleration_limits),
            ("jerk", jerk_limits),
        ):
            if not np.isfinite(values).all() or np.any(values <= 0.0):
                raise value_error(
                    "TrajectoryOptimizer.compute_trajectory_dt",
                    f"{name} joint limits must be finite and positive",
                )
        max_velocity = np.max(np.abs(velocity), axis=-2)
        max_acceleration = np.max(np.abs(acceleration), axis=-2)
        max_jerk = np.max(np.abs(jerk), axis=-2)
        last_size = int(max_velocity.shape[-1])
        broadcast_shape = (1,) * (max_velocity.ndim - 1) + (last_size,)
        velocity_ratio = max_velocity / velocity_limits.reshape(broadcast_shape)
        acceleration_ratio = max_acceleration / acceleration_limits.reshape(
            broadcast_shape
        )
        jerk_ratio = max_jerk / jerk_limits.reshape(broadcast_shape)
        dt_score_velocity = np.max(velocity_ratio, axis=-1)
        dt_score_acceleration = np.sqrt(np.max(acceleration_ratio, axis=-1))
        dt_score_jerk = np.cbrt(np.max(jerk_ratio, axis=-1))
        dt_score = np.maximum(
            np.maximum(dt_score_velocity, dt_score_acceleration), dt_score_jerk
        )
        required_dt = dt_score * (1.0 + float(epsilon))
        if scale_dt and joint_state.dt is not None:
            dt_value = np.asarray(
                as_numpy(joint_state.dt, name="TrajectoryOptimizer.compute_trajectory_dt.dt"),
                dtype=np.float32,
            )
            if dt_value.ndim < required_dt.ndim:
                if dt_value.shape and dt_value.shape[0] == required_dt.shape[0]:
                    dt_value = dt_value.reshape(
                        dt_value.shape + (1,) * (required_dt.ndim - dt_value.ndim)
                    )
            required_dt = required_dt * dt_value
        required_dt = np.clip(
            required_dt,
            float(self.config.minimum_trajectory_dt),
            float(self.config.maximum_trajectory_dt),
        )
        return np.ascontiguousarray(required_dt, dtype=np.float32)


TrajectoryOptimizer = TrajOptSolver

TRAJOPT_CREATE_PARAM_MAP: Dict[str, Dict[str, Any]] = {
    "robot": {"rust_target": "curobo_model::KinematicsModel::from_robot_file", "status": "BOUND_TESTED"},
    "optimizer_configs": {"rust_target": "curobo_solver::TrajOptConfig.optimizer_configs", "status": "RUST_MISSING"},
    "metrics_rollout": {"rust_target": "curobo_model::TaskCfg.rollout", "status": "BOUND_TESTED"},
    "transition_model": {"rust_target": "curobo_model::TaskCfg.transition_model_cfg", "status": "BOUND_TESTED"},
    "scene_model": {"rust_target": "curobo_collision::Scene::from_config", "status": "RUST_MISSING"},
    "collision_cache": {"rust_target": "curobo_collision::SceneCapacity", "status": "BOUND_TESTED"},
    "self_collision_check": {"rust_target": "curobo_solver::TrajOptConfig.self_collision_check", "status": "RUST_MISSING"},
    "device_cfg": {"rust_target": "curobo_types::DeviceCfg", "status": "BOUND_TESTED"},
    "num_seeds": {"rust_target": "curobo_solver::TrajOptConfig.num_seeds", "status": "RUST_MISSING"},
    "position_tolerance": {"rust_target": "curobo_solver::TrajOptConfig.position_tolerance", "status": "RUST_MISSING"},
    "orientation_tolerance": {"rust_target": "curobo_solver::TrajOptConfig.orientation_tolerance", "status": "RUST_MISSING"},
    "use_cuda_graph": {"rust_target": "curobo_solver::TrajOptConfig.use_cuda_graph", "status": "RUST_MISSING"},
    "random_seed": {"rust_target": "curobo_solver::TrajOptConfig.random_seed", "status": "RUST_MISSING"},
    "optimizer_collision_activation_distance": {"rust_target": "curobo_solver::TrajOptConfig.optimizer_collision_activation_distance", "status": "RUST_MISSING"},
    "store_debug": {
        "rust_target": None,
        "status": "EXPLICITLY_UNSUPPORTED",
        "category": "OUT_OF_SCOPE_INTERNALS",
        "probe": "probe.configs.store_debug",
    },
    "minimum_trajectory_dt": {"rust_target": "curobo_solver::TrajOptConfig.minimum_trajectory_dt", "status": "RUST_MISSING"},
    "maximum_trajectory_dt": {"rust_target": "curobo_solver::TrajOptConfig.maximum_trajectory_dt", "status": "RUST_MISSING"},
    "load_collision_spheres": {"rust_target": "curobo_model::KinematicsCfg.load_collision_spheres", "status": "RUST_MISSING"},
    "override_optimizer_num_iters": {"rust_target": "curobo_solver::TrajOptConfig.initial_max_iters", "status": "BOUND_TESTED"},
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
    "max_batch_size": {"rust_target": "curobo_solver::TrajOptConfig.max_batch_size", "status": "RUST_MISSING"},
    "multi_env": {"rust_target": "curobo_solver::TrajOptConfig.multi_env", "status": "RUST_MISSING"},
    "max_goalset": {"rust_target": "curobo_solver::TrajOptConfig.max_goalset", "status": "RUST_MISSING"},
    "interpolation_dt": {"rust_target": "curobo_solver::TrajOptConfig.max_dt", "status": "BOUND_TESTED"},
    "interpolation_buffer_size": {"rust_target": "curobo_solver::TrajOptConfig.interpolation_buffer_size", "status": "RUST_MISSING"},
    "enable_timeopt": {"rust_target": "curobo_solver::TrajOptConfig.enable_timeopt", "status": "RUST_MISSING"},
    "initial_max_iters": {"rust_target": "curobo_solver::TrajOptConfig.initial_max_iters", "status": "BOUND_TESTED"},
    "initial_check_interval": {"rust_target": "curobo_solver::TrajOptConfig.initial_check_interval", "status": "RUST_MISSING"},
    "num_knots": {"rust_target": "curobo_model::TransitionModelCfg.n_knots", "status": "BOUND_TESTED"},
    "enable_inverse_dynamics": {"rust_target": "curobo_solver::TrajOptConfig.enable_inverse_dynamics", "status": "RUST_MISSING"},
}

TRAJOPT_FIELD_MAP: Dict[str, Dict[str, Any]] = {
    "core_cfg": {"rust_target": "curobo_solver::TrajOptConfig", "status": "RUST_CAPABLE_UNBOUND"},
    "robot_config": {"rust_target": "curobo_model::RobotCfg", "status": "RUST_CAPABLE_UNBOUND"},
    "max_batch_size": {"rust_target": "curobo_solver::TrajOptConfig.max_batch_size", "status": "RUST_MISSING"},
    "multi_env": {"rust_target": "curobo_solver::TrajOptConfig.multi_env", "status": "RUST_MISSING"},
    "max_goalset": {"rust_target": "curobo_solver::TrajOptConfig.max_goalset", "status": "RUST_MISSING"},
    "num_seeds": {"rust_target": "curobo_solver::TrajOptConfig.num_seeds", "status": "RUST_MISSING"},
    "position_tolerance": {"rust_target": "curobo_solver::TrajOptConfig.position_tolerance", "status": "RUST_MISSING"},
    "orientation_tolerance": {"rust_target": "curobo_solver::TrajOptConfig.orientation_tolerance", "status": "RUST_MISSING"},
    "optimizer_collision_activation_distance": {"rust_target": "curobo_solver::TrajOptConfig.optimizer_collision_activation_distance", "status": "RUST_MISSING"},
    "non_terminal_tool_pose_weight_factor": {"rust_target": "curobo_solver::TrajOptConfig.non_terminal_tool_pose_weight_factor", "status": "RUST_MISSING"},
    "self_collision_check": {"rust_target": "curobo_solver::TrajOptConfig.self_collision_check", "status": "RUST_MISSING"},
    "minimum_trajectory_dt": {"rust_target": "curobo_solver::TrajOptConfig.minimum_trajectory_dt", "status": "RUST_MISSING"},
    "maximum_trajectory_dt": {"rust_target": "curobo_solver::TrajOptConfig.maximum_trajectory_dt", "status": "RUST_MISSING"},
    "interpolation_dt": {"rust_target": "curobo_solver::TrajOptConfig.max_dt", "status": "BOUND_TESTED"},
    "interpolation_type": {"rust_target": "curobo_solver::TrajOptConfig", "status": "RUST_MISSING"},
    "interpolation_buffer_size": {"rust_target": "curobo_solver::TrajOptConfig.interpolation_buffer_size", "status": "RUST_MISSING"},
    "enable_timeopt": {"rust_target": "curobo_solver::TrajOptConfig.enable_timeopt", "status": "RUST_MISSING"},
    "enable_inverse_dynamics": {"rust_target": "curobo_solver::TrajOptConfig.enable_inverse_dynamics", "status": "RUST_MISSING"},
    "initial_max_iters": {"rust_target": "curobo_solver::TrajOptConfig.initial_max_iters", "status": "BOUND_TESTED"},
    "initial_check_interval": {"rust_target": "curobo_solver::TrajOptConfig.initial_check_interval", "status": "RUST_MISSING"},
}

TRAJOPT_MEMBER_MAP: Dict[str, Dict[str, Any]] = {
    "spline_layout": {"rust_target": "curobo_model::TransitionModelCfg.spline_layout", "status": "RUST_CAPABLE_UNBOUND"},
    "num_knots": {"rust_target": "curobo_model::TransitionModelCfg.n_knots", "status": "RUST_CAPABLE_UNBOUND"},
    "native_horizon": {"rust_target": "curobo_model::TransitionModelCfg.native_horizon", "status": "RUST_CAPABLE_UNBOUND"},
    "minimum_interpolation_buffer_size": {"rust_target": "curobo_solver::TrajOptConfig", "status": "RUST_CAPABLE_UNBOUND"},
    "device_cfg": {"rust_target": "curobo_types::DeviceCfg", "status": "RUST_CAPABLE_UNBOUND"},
    "use_cuda_graph": {"rust_target": "curobo_solver::TrajOptConfig.use_cuda_graph", "status": "RUST_MISSING"},
    "random_seed": {"rust_target": "curobo_solver::TrajOptConfig.random_seed", "status": "RUST_MISSING"},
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
    "create": {"rust_target": "curobo_solver::TrajOptConfig", "status": "RUST_CAPABLE_UNBOUND"},
}
