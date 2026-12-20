# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trajectory optimizer configuration for curobo_py.

The module provides the public ``TrajectoryOptimizerCfg`` alias (defined as
``TrajOptSolverCfg``) and a factory that resolves bundled task YAML files
without constructing a solver or requiring torch.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Type, Union

from ._errors import value_error
from .inverse_kinematics import (
    RobotCostManagerCfg,
    RobotStateTransitionCfg,
    SolverCoreCfg,
    _normalize_control_space,
    _validate_instance_type,
    _validate_store_debug,
    build_solver_core_cfg,
    resolve_task_configs,
    validate_collision_cache,
    validate_override_num_iters,
)
from .kinematics import RobotCfg, _bool, _finite_float, _integer, resolve_robot_config
from .types import ControlSpace, DeviceCfg

__all__ = ["TrajectoryOptimizerCfg"]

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
    """Configuration specific to the Trajectory Optimization solver."""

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
