# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model predictive control configuration for curobo_py.

The public ``ModelPredictiveControlCfg`` alias is ``MPCSolverCfg``. Its factory
composes the shared T9 solver-core configuration without constructing an MPC
controller or requiring torch.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type, Union

import numpy as np

from . import _native
from ._compat import as_numpy
from ._errors import not_implemented_error, runtime_error, value_error
from ._planning_configs import BiRRTConfig, RRTGraphPlannerCfg, create_rrt_graph_planner_config
from .inverse_kinematics import (
    RobotCostManagerCfg,
    RobotStateTransitionCfg,
    SolverCoreCfg,
    _validate_instance_type,
    _validate_store_debug,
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
from .trajectory_optimizer import _validate_trajopt_knots
from .types import (
    DeviceCfg,
    GoalToolPose,
    JointState,
    RobotState,
    ToolPoseCriteria,
    ToolRelativeTransformCriteria,
    ToolRelativeTransformTarget,
    ToolVelocityLimitCriteria,
)

__all__ = [
    "ModelPredictiveControl",
    "ModelPredictiveControlCfg",
    "ModelPredictiveControlResult",
]

_DEFAULT_RESOURCES_CONFIG = "graph_planner/resources.yml"
_DEFAULT_GRAPH_ROLLOUT = "metrics_base.yml"
_DEFAULT_GRAPH_TRANSITION_MODEL = "graph_planner/transition_graph_planner.yml"
_ADVANCED_DATACLASS_FIELDS = frozenset(
    {"num_seeds", "non_terminal_tool_pose_weight_factor"}
)
_DECELERATION_PROFILES = ("exponential",)


def _validate_kwargs(kwargs: Dict[str, Any]) -> None:
    unknown = sorted(set(kwargs) - _ADVANCED_DATACLASS_FIELDS)
    if unknown:
        raise TypeError(
            f"MPCSolverCfg.create() got unexpected keyword arguments: {unknown}"
        )


def _validate_interpolation_steps(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise value_error(
            "MPCSolverCfg.interpolation_steps",
            f"Interpolation steps must be 4 for MPC, got {value!r}",
        )
    if value != 4:
        raise value_error(
            "MPCSolverCfg.interpolation_steps",
            "Interpolation steps must be 4 for MPC. Other values lead to "
            "incorrect behavior. To change the command rate, instead set "
            "optimization_dt to a different value.",
        )
    return value


def _validate_regularization_weights(value: object) -> List[float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise value_error(
            "MPCSolverCfg.squared_l2_regularization_weight",
            f"expected a list of finite non-negative numbers, got {value!r}",
        )
    if not value:
        raise value_error(
            "MPCSolverCfg.squared_l2_regularization_weight",
            "must contain at least one weight",
        )
    return [
        _finite_float(item, f"squared_l2_regularization_weight[{index}]", nonnegative=True)
        for index, item in enumerate(value)
    ]


def _apply_squared_l2_regularization(
    optimizer_dicts: List[Dict[str, Any]], weights: List[float]
) -> None:
    for index, opt_dict in enumerate(optimizer_dicts):
        rollout = opt_dict.get("rollout")
        if not isinstance(rollout, dict):
            raise value_error(
                f"optimizer_configs[{index}]", "missing 'rollout' mapping"
            )
        cost_cfg = rollout.setdefault("cost_cfg", {})
        if not isinstance(cost_cfg, dict):
            raise value_error(
                f"optimizer_configs[{index}]", "rollout.cost_cfg must be a mapping"
            )
        cspace_cfg = cost_cfg.setdefault("cspace_cfg", {})
        if not isinstance(cspace_cfg, dict):
            raise value_error(
                f"optimizer_configs[{index}]",
                "rollout.cost_cfg.cspace_cfg must be a mapping",
            )
        cspace_cfg["squared_l2_regularization_weight"] = list(weights)


@dataclass
class MPCSolverCfg:
    """Configuration specific to the MPC solver."""

    core_cfg: SolverCoreCfg
    robot_config: RobotCfg
    max_batch_size: int = 1
    multi_env: bool = False
    max_goalset: int = 1
    num_seeds: int = 1
    position_tolerance: float = 0.005
    orientation_tolerance: float = 0.05
    optimizer_collision_activation_distance: float = 0.01
    non_terminal_tool_pose_weight_factor: float = 0.0
    self_collision_check: bool = True
    interpolation_steps: int = 4
    optimization_dt: float = 0.02
    warm_start_optimization_num_iters: int = 200
    cold_start_optimization_num_iters: int = 300
    use_deceleration_on_failure: bool = True
    deceleration_time: Optional[float] = None
    deceleration_profile: str = "exponential"
    max_deceleration_time: float = 2.0
    rrt_graph_planner_config: Optional[RRTGraphPlannerCfg] = None

    def __post_init__(self) -> None:
        if not isinstance(self.core_cfg, SolverCoreCfg):
            raise value_error("MPCSolverCfg.core_cfg", "must be a SolverCoreCfg instance")
        if not isinstance(self.robot_config, RobotCfg):
            raise value_error("MPCSolverCfg.robot_config", "must be a RobotCfg instance")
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
        self.interpolation_steps = _validate_interpolation_steps(self.interpolation_steps)
        self.optimization_dt = _finite_float(
            self.optimization_dt, "optimization_dt", positive=True
        )
        self.warm_start_optimization_num_iters = _integer(
            self.warm_start_optimization_num_iters,
            "warm_start_optimization_num_iters",
            minimum=1,
        )
        self.cold_start_optimization_num_iters = _integer(
            self.cold_start_optimization_num_iters,
            "cold_start_optimization_num_iters",
            minimum=1,
        )
        self.use_deceleration_on_failure = _bool(
            self.use_deceleration_on_failure, "use_deceleration_on_failure"
        )
        if self.deceleration_time is not None:
            self.deceleration_time = _finite_float(
                self.deceleration_time, "deceleration_time", positive=True
            )
        profile = _string(self.deceleration_profile, "deceleration_profile")
        if profile not in _DECELERATION_PROFILES:
            raise value_error(
                "MPCSolverCfg.deceleration_profile",
                f"must be one of {list(_DECELERATION_PROFILES)}, got {profile!r}",
            )
        self.deceleration_profile = profile
        self.max_deceleration_time = _finite_float(
            self.max_deceleration_time, "max_deceleration_time", positive=True
        )
        if self.rrt_graph_planner_config is not None and not isinstance(
            self.rrt_graph_planner_config, RRTGraphPlannerCfg
        ):
            raise value_error(
                "MPCSolverCfg.rrt_graph_planner_config",
                "must be an RRTGraphPlannerCfg or None",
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
        optimizer_configs: List[Union[str, Dict[str, Any]]] = ["mpc/lbfgs_mpc.yml"],
        metrics_rollout: Union[str, Dict[str, Any]] = "metrics_base.yml",
        transition_model: Union[str, Dict[str, Any]] = "mpc/transition_bspline_mpc.yml",
        scene_model: Optional[Union[str, Dict[str, Any]]] = None,
        collision_cache: Optional[Dict[str, int]] = None,
        self_collision_check: bool = True,
        device_cfg: DeviceCfg = DeviceCfg(),
        position_tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        use_cuda_graph: bool = True,
        random_seed: int = 123,
        optimizer_collision_activation_distance: float = 0.01,
        store_debug: bool = False,
        override_optimizer_num_iters: Dict[str, Optional[int]] = {"lbfgs": None},
        transition_model_config_instance_type: Type[
            RobotStateTransitionCfg
        ] = RobotStateTransitionCfg,
        cost_manager_config_instance_type: Type[RobotCostManagerCfg] = RobotCostManagerCfg,
        optimization_dt: float = 0.02,
        interpolation_steps: int = 4,
        use_deceleration_on_failure: bool = True,
        deceleration_time: Optional[float] = None,
        deceleration_profile: str = "exponential",
        max_deceleration_time: float = 2.0,
        load_collision_spheres: bool = True,
        num_control_points: Optional[int] = None,
        squared_l2_regularization_weight: Optional[List[float]] = None,
        warm_start_optimization_num_iters: int = 200,
        cold_start_optimization_num_iters: int = 300,
        max_batch_size: int = 1,
        multi_env: bool = False,
        max_goalset: int = 1,
        use_graph_seed: bool = False,
        graph_planner_resources_config: Union[str, Dict[str, Any]] = (
            _DEFAULT_RESOURCES_CONFIG
        ),
        graph_planner_rollout: Union[str, Dict[str, Any]] = _DEFAULT_GRAPH_ROLLOUT,
        graph_planner_transition_model: Union[str, Dict[str, Any]] = (
            _DEFAULT_GRAPH_TRANSITION_MODEL
        ),
        rrt_planner_config: Optional[Union[BiRRTConfig, Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> "MPCSolverCfg":
        """Create an MPCSolverCfg without constructing an MPC controller."""
        interpolation_steps = _validate_interpolation_steps(interpolation_steps)
        use_graph_seed = _bool(use_graph_seed, "use_graph_seed")
        _validate_kwargs(kwargs)
        if use_graph_seed and kwargs.get("num_seeds", 1) != 1:
            raise value_error(
                "MPCSolverCfg.create(use_graph_seed)",
                "MPC graph seeding supports exactly one trajectory seed",
            )

        if not isinstance(device_cfg, DeviceCfg):
            raise value_error(
                "MPCSolverCfg.create(device_cfg)", "must be a DeviceCfg instance"
            )
        store_debug = _validate_store_debug(store_debug, "MPCSolverCfg")
        _validate_instance_type(
            transition_model_config_instance_type,
            RobotStateTransitionCfg,
            "transition_model_config_instance_type",
            "MPCSolverCfg",
        )
        _validate_instance_type(
            cost_manager_config_instance_type,
            RobotCostManagerCfg,
            "cost_manager_config_instance_type",
            "MPCSolverCfg",
        )
        self_collision_check = _bool(self_collision_check, "self_collision_check")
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
        optimization_dt = _finite_float(
            optimization_dt, "optimization_dt", positive=True
        )
        use_deceleration_on_failure = _bool(
            use_deceleration_on_failure, "use_deceleration_on_failure"
        )
        if deceleration_time is not None:
            deceleration_time = _finite_float(
                deceleration_time, "deceleration_time", positive=True
            )
        deceleration_profile = _string(deceleration_profile, "deceleration_profile")
        if deceleration_profile not in _DECELERATION_PROFILES:
            raise value_error(
                "deceleration_profile",
                f"must be one of {list(_DECELERATION_PROFILES)}, got {deceleration_profile!r}",
            )
        max_deceleration_time = _finite_float(
            max_deceleration_time, "max_deceleration_time", positive=True
        )
        load_collision_spheres = _bool(load_collision_spheres, "load_collision_spheres")
        if num_control_points is not None:
            num_control_points = _validate_trajopt_knots(
                num_control_points, "num_control_points"
            )
        regularization_weights = (
            None
            if squared_l2_regularization_weight is None
            else _validate_regularization_weights(squared_l2_regularization_weight)
        )
        warm_start_optimization_num_iters = _integer(
            warm_start_optimization_num_iters,
            "warm_start_optimization_num_iters",
            minimum=1,
        )
        cold_start_optimization_num_iters = _integer(
            cold_start_optimization_num_iters,
            "cold_start_optimization_num_iters",
            minimum=1,
        )
        max_batch_size = _integer(max_batch_size, "max_batch_size", minimum=1)
        multi_env = _bool(multi_env, "multi_env")
        max_goalset = _integer(max_goalset, "max_goalset", minimum=1)
        overrides = validate_override_num_iters(override_optimizer_num_iters)
        collision_cache_value = validate_collision_cache(collision_cache)

        if not use_graph_seed:
            if rrt_planner_config is not None:
                raise value_error(
                    "MPCSolverCfg.create(rrt_planner_config)",
                    "rrt_planner_config is only used when use_graph_seed=True",
                )
            for name, value, default in (
                (
                    "graph_planner_resources_config",
                    graph_planner_resources_config,
                    _DEFAULT_RESOURCES_CONFIG,
                ),
                ("graph_planner_rollout", graph_planner_rollout, _DEFAULT_GRAPH_ROLLOUT),
                (
                    "graph_planner_transition_model",
                    graph_planner_transition_model,
                    _DEFAULT_GRAPH_TRANSITION_MODEL,
                ),
            ):
                if value != default:
                    raise value_error(
                        f"MPCSolverCfg.create({name})",
                        f"{name} is only used when use_graph_seed=True",
                    )
        elif rrt_planner_config is not None and not isinstance(
            rrt_planner_config, (dict, BiRRTConfig)
        ):
            raise TypeError("rrt_planner_config must be a dict, BiRRTConfig, or None")

        num_seeds = _integer(kwargs.get("num_seeds", 1), "num_seeds", minimum=1)
        non_terminal_tool_pose_weight_factor = _finite_float(
            kwargs.get("non_terminal_tool_pose_weight_factor", 0.0),
            "non_terminal_tool_pose_weight_factor",
            nonnegative=True,
        )

        robot_config = resolve_robot_config(
            robot,
            device_cfg,
            load_collision_spheres=load_collision_spheres,
            num_envs=1,
        )
        optimizer_dicts, metrics_dict, transition_dict, scene_dict = resolve_task_configs(
            optimizer_configs, metrics_rollout, transition_model, scene_model
        )
        transition_cfg_dict = copy.deepcopy(transition_dict["transition_model_cfg"])
        dt_params = transition_cfg_dict.get("dt_traj_params")
        if not isinstance(dt_params, dict):
            raise value_error(
                "transition_model", "missing 'transition_model_cfg.dt_traj_params' mapping"
            )
        dt_params["base_dt"] = optimization_dt
        dt_params["max_dt"] = optimization_dt
        dt_params["base_ratio"] = 1.0
        transition_cfg_dict["interpolation_steps"] = interpolation_steps
        if num_control_points is not None:
            transition_cfg_dict["n_knots"] = num_control_points
        transition_dict = {"transition_model_cfg": transition_cfg_dict}
        if regularization_weights is not None:
            _apply_squared_l2_regularization(optimizer_dicts, regularization_weights)

        core_cfg = build_solver_core_cfg(
            symbol="MPCSolverCfg",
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

        rrt_graph_planner_config = None
        if use_graph_seed:
            rrt_graph_planner_config = create_rrt_graph_planner_config(
                robot_config=robot_config,
                planner=rrt_planner_config,
                resources_config=graph_planner_resources_config,
                rollout=graph_planner_rollout,
                transition_model=graph_planner_transition_model,
                device_cfg=device_cfg,
                use_cuda_graph_for_rollout=use_cuda_graph,
                self_collision_check=self_collision_check,
                enable_inverse_dynamics=True,
            )

        return MPCSolverCfg(
            core_cfg=core_cfg,
            robot_config=robot_config,
            max_batch_size=max_batch_size,
            multi_env=multi_env,
            max_goalset=max_goalset,
            num_seeds=num_seeds,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            optimizer_collision_activation_distance=activation_distance,
            non_terminal_tool_pose_weight_factor=non_terminal_tool_pose_weight_factor,
            self_collision_check=self_collision_check,
            interpolation_steps=interpolation_steps,
            optimization_dt=optimization_dt,
            warm_start_optimization_num_iters=warm_start_optimization_num_iters,
            cold_start_optimization_num_iters=cold_start_optimization_num_iters,
            use_deceleration_on_failure=use_deceleration_on_failure,
            deceleration_time=deceleration_time,
            deceleration_profile=deceleration_profile,
            max_deceleration_time=max_deceleration_time,
            rrt_graph_planner_config=rrt_graph_planner_config,
        )


ModelPredictiveControlCfg = MPCSolverCfg

_UNSUPPORTED_STORE_DEBUG = {
    "rust_target": None,
    "status": "EXPLICITLY_UNSUPPORTED",
    "category": "OUT_OF_SCOPE_INTERNALS",
    "probe": "probe.configs.store_debug",
}
_UNSUPPORTED_CUSTOM_TRANSITION = {
    "rust_target": None,
    "status": "EXPLICITLY_UNSUPPORTED",
    "category": "OUT_OF_SCOPE_INTERNALS",
    "probe": "probe.configs.custom_transition_model_class",
}
_UNSUPPORTED_CUSTOM_COST = {
    "rust_target": None,
    "status": "EXPLICITLY_UNSUPPORTED",
    "category": "OUT_OF_SCOPE_INTERNALS",
    "probe": "probe.configs.custom_cost_manager_class",
}

MPC_FIELD_MAP: Dict[str, Dict[str, Any]] = {
    "core_cfg": {
        "rust_target": "curobo_solver::MpcConfig",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "robot_config": {
        "rust_target": "curobo_model::RobotCfg",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "max_batch_size": {
        "rust_target": "curobo_solver::MpcConfig.max_batch_size",
        "status": "RUST_MISSING",
    },
    "multi_env": {
        "rust_target": "curobo_solver::MpcConfig.multi_env",
        "status": "RUST_MISSING",
    },
    "max_goalset": {
        "rust_target": "curobo_solver::MpcConfig.max_goalset",
        "status": "RUST_MISSING",
    },
    "num_seeds": {
        "rust_target": "curobo_solver::MpcConfig.num_seeds",
        "status": "RUST_MISSING",
    },
    "position_tolerance": {
        "rust_target": "curobo_solver::MpcConfig.position_tolerance",
        "status": "RUST_MISSING",
    },
    "orientation_tolerance": {
        "rust_target": "curobo_solver::MpcConfig.orientation_tolerance",
        "status": "RUST_MISSING",
    },
    "optimizer_collision_activation_distance": {
        "rust_target": "curobo_solver::MpcConfig.optimizer_collision_activation_distance",
        "status": "RUST_MISSING",
    },
    "non_terminal_tool_pose_weight_factor": {
        "rust_target": "curobo_solver::MpcConfig.non_terminal_tool_pose_weight_factor",
        "status": "RUST_MISSING",
    },
    "self_collision_check": {
        "rust_target": "curobo_solver::MpcConfig.self_collision_check",
        "status": "RUST_MISSING",
    },
    "interpolation_steps": {
        "rust_target": "curobo_solver::MpcConfig.interpolation_steps",
        "status": "RUST_MISSING",
    },
    "optimization_dt": {
        "rust_target": "curobo_solver::MpcConfig.dt",
        "status": "BOUND_TESTED",
    },
    "warm_start_optimization_num_iters": {
        "rust_target": "curobo_solver::MpcConfig.warm_start_optimization_num_iters",
        "status": "RUST_MISSING",
    },
    "cold_start_optimization_num_iters": {
        "rust_target": "curobo_solver::MpcConfig.cold_start_optimization_num_iters",
        "status": "RUST_MISSING",
    },
    "use_deceleration_on_failure": {
        "rust_target": "curobo_solver::MpcConfig.use_deceleration_on_failure",
        "status": "RUST_MISSING",
    },
    "deceleration_time": {
        "rust_target": "curobo_solver::MpcConfig.deceleration_time",
        "status": "RUST_MISSING",
    },
    "deceleration_profile": {
        "rust_target": "curobo_solver::MpcConfig.deceleration_profile",
        "status": "RUST_MISSING",
    },
    "max_deceleration_time": {
        "rust_target": "curobo_solver::MpcConfig.max_deceleration_time",
        "status": "RUST_MISSING",
    },
    "rrt_graph_planner_config": {
        "rust_target": "curobo_graph::GraphPlannerConfig",
        "status": "RUST_MISSING",
    },
}

MPC_CREATE_PARAM_MAP: Dict[str, Dict[str, Any]] = {
    "robot": {
        "rust_target": "curobo_model::KinematicsModel::from_robot_file",
        "status": "BOUND_TESTED",
    },
    "optimizer_configs": {
        "rust_target": "curobo_solver::MpcConfig.optimizer_configs",
        "status": "RUST_MISSING",
    },
    "metrics_rollout": {
        "rust_target": "curobo_model::TaskCfg.rollout",
        "status": "BOUND_TESTED",
    },
    "transition_model": {
        "rust_target": "curobo_model::TaskCfg.transition_model_cfg",
        "status": "BOUND_TESTED",
    },
    "scene_model": {
        "rust_target": "curobo_collision::Scene::from_config",
        "status": "RUST_MISSING",
    },
    "collision_cache": {
        "rust_target": "curobo_collision::SceneCapacity",
        "status": "BOUND_TESTED",
    },
    "self_collision_check": {
        "rust_target": "curobo_solver::MpcConfig.self_collision_check",
        "status": "RUST_MISSING",
    },
    "device_cfg": {
        "rust_target": "curobo_types::DeviceCfg",
        "status": "BOUND_TESTED",
    },
    "position_tolerance": {
        "rust_target": "curobo_solver::MpcConfig.position_tolerance",
        "status": "RUST_MISSING",
    },
    "orientation_tolerance": {
        "rust_target": "curobo_solver::MpcConfig.orientation_tolerance",
        "status": "RUST_MISSING",
    },
    "use_cuda_graph": {
        "rust_target": "curobo_solver::MpcConfig.use_cuda_graph",
        "status": "RUST_MISSING",
    },
    "random_seed": {
        "rust_target": "curobo_solver::MpcConfig.random_seed",
        "status": "RUST_MISSING",
    },
    "optimizer_collision_activation_distance": {
        "rust_target": "curobo_solver::MpcConfig.optimizer_collision_activation_distance",
        "status": "RUST_MISSING",
    },
    "store_debug": _UNSUPPORTED_STORE_DEBUG,
    "override_optimizer_num_iters": {
        "rust_target": "curobo_solver::MpcConfig.iterations",
        "status": "BOUND_TESTED",
    },
    "transition_model_config_instance_type": _UNSUPPORTED_CUSTOM_TRANSITION,
    "cost_manager_config_instance_type": _UNSUPPORTED_CUSTOM_COST,
    "optimization_dt": {
        "rust_target": "curobo_solver::MpcConfig.dt",
        "status": "BOUND_TESTED",
    },
    "interpolation_steps": {
        "rust_target": "curobo_solver::MpcConfig.interpolation_steps",
        "status": "RUST_MISSING",
    },
    "use_deceleration_on_failure": {
        "rust_target": "curobo_solver::MpcConfig.use_deceleration_on_failure",
        "status": "RUST_MISSING",
    },
    "deceleration_time": {
        "rust_target": "curobo_solver::MpcConfig.deceleration_time",
        "status": "RUST_MISSING",
    },
    "deceleration_profile": {
        "rust_target": "curobo_solver::MpcConfig.deceleration_profile",
        "status": "RUST_MISSING",
    },
    "max_deceleration_time": {
        "rust_target": "curobo_solver::MpcConfig.max_deceleration_time",
        "status": "RUST_MISSING",
    },
    "load_collision_spheres": {
        "rust_target": "curobo_model::KinematicsCfg.load_collision_spheres",
        "status": "RUST_MISSING",
    },
    "num_control_points": {
        "rust_target": "curobo_model::TransitionModelCfg.n_knots",
        "status": "BOUND_TESTED",
    },
    "squared_l2_regularization_weight": {
        "rust_target": "curobo_model::CSpaceCostCfg.squared_l2_regularization_weight",
        "status": "BOUND_TESTED",
    },
    "warm_start_optimization_num_iters": {
        "rust_target": "curobo_solver::MpcConfig.warm_start_optimization_num_iters",
        "status": "RUST_MISSING",
    },
    "cold_start_optimization_num_iters": {
        "rust_target": "curobo_solver::MpcConfig.cold_start_optimization_num_iters",
        "status": "RUST_MISSING",
    },
    "max_batch_size": {
        "rust_target": "curobo_solver::MpcConfig.max_batch_size",
        "status": "RUST_MISSING",
    },
    "multi_env": {
        "rust_target": "curobo_solver::MpcConfig.multi_env",
        "status": "RUST_MISSING",
    },
    "max_goalset": {
        "rust_target": "curobo_solver::MpcConfig.max_goalset",
        "status": "RUST_MISSING",
    },
    "use_graph_seed": {
        "rust_target": "curobo_solver::MpcConfig.use_graph_seed",
        "status": "RUST_MISSING",
    },
    "graph_planner_resources_config": {
        "rust_target": "curobo_model::TaskCfg.graph_planner_resources",
        "status": "BOUND_TESTED",
    },
    "graph_planner_rollout": {
        "rust_target": "curobo_model::TaskCfg.rollout",
        "status": "BOUND_TESTED",
    },
    "graph_planner_transition_model": {
        "rust_target": "curobo_model::TaskCfg.transition_model_cfg",
        "status": "BOUND_TESTED",
    },
    "rrt_planner_config": {
        "rust_target": "curobo_graph::GraphPlannerConfig",
        "status": "BOUND_TESTED",
    },
    "kwargs": {
        "rust_target": "curobo_solver::MpcConfig.num_seeds",
        "status": "RUST_MISSING",
    },
}

MPC_MEMBER_MAP: Dict[str, Dict[str, Any]] = {
    "device_cfg": {
        "rust_target": "curobo_types::DeviceCfg",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "use_cuda_graph": {
        "rust_target": "curobo_solver::MpcConfig.use_cuda_graph",
        "status": "RUST_MISSING",
    },
    "random_seed": {
        "rust_target": "curobo_solver::MpcConfig.random_seed",
        "status": "RUST_MISSING",
    },
    "store_debug": _UNSUPPORTED_STORE_DEBUG,
    "scene_collision_cfg": {
        "rust_target": "curobo_collision::Scene::from_config",
        "status": "RUST_MISSING",
    },
    "optimizer_configs": {
        "rust_target": "curobo_model::TaskCfg.optimizer",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "optimizer_rollout_configs": {
        "rust_target": "curobo_model::TaskCfg.rollout",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "metrics_rollout_config": {
        "rust_target": "curobo_model::TaskCfg.rollout",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "create": {
        "rust_target": "curobo_solver::MpcConfig",
        "status": "RUST_CAPABLE_UNBOUND",
    },
}


def _mpc_robot_config_json(config: MPCSolverCfg) -> str:
    """Serialize the configured robot model for the native MPC constructor."""
    robot_config = config.robot_config
    if not isinstance(robot_config, RobotCfg) or not isinstance(
        robot_config.kinematics, KinematicsCfg
    ):
        raise value_error(
            "ModelPredictiveControl.config",
            "robot_config must carry a KinematicsCfg",
        )
    loader = robot_config.kinematics.generator_config
    if loader is None:
        raise value_error(
            "ModelPredictiveControl.config",
            "robot_config.kinematics.generator_config is required to build the native controller",
        )
    return _loader_config_json(loader)


def _scalar_constraint_weight(
    constraint_cfg: Dict[str, Any], key: str, default: float, context: str
) -> float:
    """Read a scalar collision constraint weight from the resolved rollout data."""
    entry = constraint_cfg.get(key)
    if entry is None:
        return default
    if not isinstance(entry, dict):
        raise value_error(context, f"{key} must be a mapping, got {type(entry).__name__}")
    weight = entry.get("weight", default)
    if isinstance(weight, (list, tuple)):
        if len(weight) != 1:
            raise not_implemented_error(
                context,
                "[RUST_BLOCKED_ALGORITHM] per-term collision weight lists cannot map to the "
                "scalar MpcConfig weight",
            )
        weight = weight[0]
    return _finite_float(weight, f"{context}.{key}.weight", nonnegative=True)


def _mpc_collision_weights(config: MPCSolverCfg) -> tuple[float, float]:
    """Extract scene and self-collision weights from the MPC optimizer rollout."""
    rollouts = config.optimizer_rollout_configs
    if not rollouts:
        raise value_error("ModelPredictiveControl.config", "optimizer rollouts are empty")
    data = getattr(rollouts[0], "data", None)
    if not isinstance(data, dict):
        raise value_error("ModelPredictiveControl.config", "optimizer rollout data is missing")
    constraint = data.get("constraint_cfg", {})
    if not isinstance(constraint, dict):
        raise value_error(
            "ModelPredictiveControl.config", "constraint_cfg must be a mapping"
        )
    context = "ModelPredictiveControl.config"
    scene_weight = _scalar_constraint_weight(constraint, "scene_collision_cfg", 10000.0, context)
    self_weight = _scalar_constraint_weight(constraint, "self_collision_cfg", 100000.0, context)
    return float(scene_weight), float(self_weight)


def _state_joint_names_match(
    names: Optional[List[str]], solver_names: List[str], context: str
) -> Optional[List[int]]:
    """Validate joint names and return an optional reorder permutation."""
    if names is None:
        return None
    name_list = list(names)
    if len(name_list) != len(solver_names) or set(name_list) != set(solver_names):
        raise value_error(
            context,
            f"joint_names {name_list} do not match solver joint names {list(solver_names)}",
        )
    if name_list == list(solver_names):
        return None
    return [name_list.index(name) for name in solver_names]


def _extract_state_position(
    value: Any, solver_names: List[str], context: str
) -> np.ndarray:
    """Validate a JointState/array into one contiguous [1, dof] float32 row."""
    if isinstance(value, JointState):
        names = value.joint_names
        array = as_numpy(value.position, name=f"{context}.position")
    else:
        names = None
        array = as_numpy(value, name=context)
    if array.ndim == 1:
        array = array.reshape(1, array.shape[0])
    if array.ndim != 2:
        raise value_error(
            context, f"expected state positions [batch, dof], got shape {array.shape}"
        )
    dof = len(solver_names)
    if array.shape[1] != dof:
        raise value_error(context, f"expected {dof} joints, got shape {tuple(array.shape)}")
    if array.shape[0] != 1:
        raise value_error(
            context,
            f"expected a single batch row for the fixed-target controller, got {array.shape[0]}",
        )
    order = _state_joint_names_match(names, solver_names, context)
    if order is not None:
        array = array[:, order]
    return np.ascontiguousarray(array, dtype=np.float32)


def _extract_state_and_velocity(
    value: Any, solver_names: List[str], context: str
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Validate a state and optional velocity into contiguous [1, dof] rows."""
    if isinstance(value, JointState):
        names = value.joint_names
        position = as_numpy(value.position, name=f"{context}.position")
        velocity = (
            None
            if value.velocity is None
            else as_numpy(value.velocity, name=f"{context}.velocity")
        )
    else:
        names = None
        position = as_numpy(value, name=context)
        velocity = None
    if position.ndim == 1:
        position = position.reshape(1, position.shape[0])
    if position.ndim != 2:
        raise value_error(
            context, f"expected state positions [batch, dof], got shape {position.shape}"
        )
    dof = len(solver_names)
    if position.shape[1] != dof:
        raise value_error(context, f"expected {dof} joints, got shape {tuple(position.shape)}")
    if position.shape[0] != 1:
        raise value_error(
            context,
            f"expected a single batch row for the fixed-target controller, got {position.shape[0]}",
        )
    original_shape = position.shape
    if velocity is not None:
        if velocity.ndim == 1:
            velocity = velocity.reshape(1, velocity.shape[0])
        if velocity.shape != original_shape:
            raise value_error(
                context,
                f"velocity shape {velocity.shape} does not match position shape {original_shape}",
            )
    order = _state_joint_names_match(names, solver_names, context)
    if order is not None:
        position = position[:, order]
        if velocity is not None:
            velocity = velocity[:, order]
    return (
        np.ascontiguousarray(position, dtype=np.float32),
        None if velocity is None else np.ascontiguousarray(velocity, dtype=np.float32),
    )


def _extract_goal_arrays(
    goal_tool_poses: Any, solver_names: List[str], context: str
) -> tuple[List[str], np.ndarray, np.ndarray]:
    """Validate a GoalToolPose and align its link order with the solver."""
    if not isinstance(goal_tool_poses, GoalToolPose):
        raise value_error(
            context,
            f"expected a GoalToolPose, got {type(goal_tool_poses).__name__}",
        )
    frames = list(goal_tool_poses.tool_frames)
    position = as_numpy(goal_tool_poses.position, name=f"{context}.position")
    quaternion = as_numpy(goal_tool_poses.quaternion, name=f"{context}.quaternion")
    if position.ndim != 5 or position.shape[-1] != 3:
        raise value_error(
            context,
            f"expected goal positions [batch, horizon, links, goalset, 3], got shape {position.shape}",
        )
    if quaternion.ndim != 5 or quaternion.shape[-1] != 4:
        raise value_error(
            context,
            f"expected goal quaternions [batch, horizon, links, goalset, 4], got shape {quaternion.shape}",
        )
    if position.shape[:4] != quaternion.shape[:4]:
        raise value_error(context, "goal position and quaternion leading shapes differ")
    if position.shape[0] != 1 or position.shape[1] != 1:
        raise value_error(
            context,
            "the fixed-target MPC controller requires batch=1 and horizon=1 in GoalToolPose",
        )
    if position.shape[3] != 1:
        raise not_implemented_error(
            context,
            "[RUST_BLOCKED_ALGORITHM] multi-goalset MPC tracking is not implemented by the "
            "fixed-target Rust MpcController",
        )
    if frames != list(solver_names):
        if len(frames) == len(solver_names) and set(frames) == set(solver_names):
            order = [frames.index(name) for name in solver_names]
            position = np.ascontiguousarray(position[:, :, order, :, :], dtype=np.float32)
            quaternion = np.ascontiguousarray(
                quaternion[:, :, order, :, :], dtype=np.float32
            )
            frames = list(solver_names)
        else:
            raise value_error(
                context,
                f"tool_frames {frames} do not match controller tool frames {list(solver_names)}",
            )
    return frames, np.ascontiguousarray(position, dtype=np.float32), np.ascontiguousarray(
        quaternion, dtype=np.float32
    )


def _extract_seed_rows(
    seed_trajectory: Any, solver_names: List[str], context: str
) -> np.ndarray:
    """Validate a seed trajectory into contiguous 2D [rows, dof] float32."""
    if isinstance(seed_trajectory, JointState):
        names = seed_trajectory.joint_names
        array = as_numpy(seed_trajectory.position, name=f"{context}.position")
    else:
        names = None
        array = as_numpy(seed_trajectory, name=context)
    if array.ndim == 1:
        array = array.reshape(1, array.shape[0])
    elif array.ndim == 3:
        if array.shape[0] != 1:
            raise value_error(context, "seed trajectory batch must be 1")
        array = array.reshape(array.shape[1], array.shape[2])
    if array.ndim != 2:
        raise value_error(
            context,
            f"expected seed trajectory [1, horizon, dof] or [rows, dof], got shape {array.shape}",
        )
    dof = len(solver_names)
    if array.shape[1] != dof:
        raise value_error(context, f"expected {dof} joints, got shape {tuple(array.shape)}")
    order = _state_joint_names_match(names, solver_names, context)
    if order is not None:
        array = array[:, order]
    return np.ascontiguousarray(array, dtype=np.float32)


def _extract_bool_mask(value: Any, context: str) -> List[bool]:
    """Validate a single-batch boolean mask."""
    if isinstance(value, (list, tuple)):
        raw = np.asarray(value)
    else:
        try:
            raw = as_numpy(value, name=context)
        except ValueError:
            raw = np.asarray(value)
    if raw.ndim != 1 or raw.shape[0] != 1:
        raise value_error(context, f"failed_mask must have shape (1,), got {raw.shape}")
    if raw.dtype == np.bool_:
        return [bool(raw[0])]
    if raw.dtype.kind in ("i", "u", "f"):
        numeric = raw.astype(np.float32)
        if not bool(np.isfinite(numeric).all()) or any(
            abs(float(item)) not in (0.0, 1.0) for item in numeric
        ):
            raise value_error(context, "failed_mask entries must be boolean 0/1 values")
        return [bool(numeric[0])]
    raise value_error(context, f"failed_mask dtype must be boolean, got {raw.dtype}")


def _extract_robot_ids(value: Any, context: str) -> List[int]:
    """Validate integer robot ids for the single-batch controller."""
    try:
        raw = as_numpy(value, name=context)
    except ValueError:
        raw = np.asarray(value)
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u", "f"):
        raise value_error(context, f"robot_ids must be integer values, got dtype {raw.dtype}")
    if raw.ndim != 1:
        raise value_error(context, f"robot_ids must be 1D, got shape {raw.shape}")
    numeric = raw.astype(np.float32)
    if not bool(np.isfinite(numeric).all()):
        raise value_error(context, "robot_ids must be finite")
    if any(float(item) != math.floor(float(item)) for item in numeric):
        raise value_error(context, "robot_ids must be integer values")
    ids = [int(item) for item in numeric.tolist()]
    if any(index < 0 for index in ids):
        raise value_error(context, "robot_ids must be non-negative")
    if any(index != 0 for index in ids):
        raise value_error(
            context, "robot_ids contains an index outside the single-batch controller"
        )
    return ids


def _parse_dt(dt: Any, context: str) -> float:
    """Validate a scalar or 1-element dt input."""
    if isinstance(dt, bool):
        raise value_error(context, f"dt must be a finite positive number, got {dt!r}")
    if isinstance(dt, (int, float, np.integer, np.floating)):
        value = float(dt)
    else:
        array = as_numpy(dt, name=context)
        if array.shape == ():
            value = float(array)
        elif array.shape == (1,):
            value = float(array[0])
        else:
            raise value_error(
                context, f"dt must be a scalar or 1D tensor with one entry, got shape {array.shape}"
            )
    if not math.isfinite(value) or value <= 0.0:
        raise value_error(context, f"dt must be finite and positive, got {value!r}")
    return value


def _clone_mpc_value(value: Any) -> Any:
    """Deep-copy one result field while preserving its public type."""
    if value is None:
        return None
    clone = getattr(value, "clone", None)
    if callable(clone):
        return clone()
    if isinstance(value, RobotState):
        return value.detach()
    if isinstance(value, dict):
        return copy.deepcopy(value)
    if isinstance(value, np.ndarray):
        return value.copy()
    return copy.deepcopy(value)


@dataclass
class MPCSolverResult:
    """Result of one MPC optimization step or full sequence evaluation."""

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
    solution_state: Optional[RobotState] = None
    feasible: Optional[Any] = None
    next_action: Optional[JointState] = None
    action_sequence: Optional[JointState] = None
    full_action_sequence: Optional[JointState] = None
    robot_state_sequence: Optional[RobotState] = None
    action_buffer: Optional[Any] = None
    action_dt: Optional[float] = None

    def clone(self) -> "MPCSolverResult":
        """Return an independent copy of this result."""
        values = {
            item.name: _clone_mpc_value(getattr(self, item.name))
            for item in self.__dataclass_fields__.values()
        }
        return MPCSolverResult(**values)

    def copy_successful_solutions(self, other: "MPCSolverResult") -> None:
        """Copy fields of successful entries from another result into this one."""
        if not isinstance(other, MPCSolverResult):
            raise value_error(
                "MPCSolverResult.copy_successful_solutions",
                f"expected an MPCSolverResult, got {type(other).__name__}",
            )
        if self.success is None or other.success is None:
            raise value_error(
                "MPCSolverResult.copy_successful_solutions", "success is not set"
            )
        success = np.asarray(other.success, dtype=bool)
        if np.asarray(self.success).shape != success.shape:
            raise value_error(
                "MPCSolverResult.copy_successful_solutions",
                "success shapes do not match",
            )
        if not bool(success.any()):
            return
        batch_idx, seed_idx = success.nonzero()
        self_array = np.asarray(self.success)
        if self_array.dtype == np.bool_:
            self_array[batch_idx, seed_idx] = True
        for name in ("position_error", "rotation_error", "goalset_index", "seed_rank", "seed_cost"):
            destination = getattr(self, name)
            source = getattr(other, name)
            if destination is None or source is None:
                continue
            destination_array = np.asarray(destination)
            source_array = np.asarray(source)
            if destination_array.shape != source_array.shape:
                raise value_error(
                    f"MPCSolverResult.copy_successful_solutions.{name}",
                    f"shape mismatch {destination_array.shape} != {source_array.shape}",
                )
            destination_array[batch_idx, seed_idx] = source_array[batch_idx, seed_idx]
        return None

    def copy_at_batch_indices(self, other: "MPCSolverResult", mask: Any) -> None:
        """Overwrite batch slices selected by ``mask`` from another result."""
        if not isinstance(other, MPCSolverResult):
            raise value_error(
                "MPCSolverResult.copy_at_batch_indices",
                f"expected an MPCSolverResult, got {type(other).__name__}",
            )
        mask_array = np.asarray(mask)
        if mask_array.dtype != np.bool_:
            if mask_array.dtype.kind in ("i", "u") and bool(
                np.all((mask_array == 0) | (mask_array == 1))
            ):
                mask_array = mask_array.astype(bool)
            else:
                raise value_error(
                    "MPCSolverResult.copy_at_batch_indices.mask",
                    f"mask must be boolean, got dtype {mask_array.dtype}",
                )
        if mask_array.ndim != 1:
            raise value_error(
                "MPCSolverResult.copy_at_batch_indices.mask",
                f"mask must be 1D, got shape {mask_array.shape}",
            )
        for name in (
            "success",
            "solution",
            "position_error",
            "rotation_error",
            "cspace_error",
            "goalset_index",
            "optimized_seeds",
            "seed_rank",
            "seed_cost",
            "total_cost_reshaped",
            "feasible",
            "action_buffer",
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
        for name in (
            "js_solution",
            "next_action",
            "action_sequence",
            "full_action_sequence",
        ):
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


ModelPredictiveControlResult = MPCSolverResult


class _MPCCoreFacade:
    """Attribute view over the native controller for the Python core attribute."""

    def __init__(self, solver: "MPCSolver") -> None:
        self._solver = solver

    def __getattr__(self, name: str) -> Any:
        return getattr(self._solver, name)


class _UnsupportedFacade:
    """Facade for Python solver internals not exposed by the Rust controller."""

    def __init__(self, label: str) -> None:
        self._label = label

    def __getattr__(self, name: str) -> Any:
        raise not_implemented_error(
            f"ModelPredictiveControl.{self._label}",
            f"[OUT_OF_SCOPE_INTERNALS] Python solver internal '{self._label}.{name}' is not "
            "exposed by the fixed-target Rust MpcController",
        )


class MPCSolver:
    """Model-predictive controller backed by the Rust fixed-target controller."""

    def __init__(
        self,
        config: MPCSolverCfg,
        scene_collision_checker: Optional[Any] = None,
    ) -> None:
        if not isinstance(config, MPCSolverCfg):
            raise value_error(
                "ModelPredictiveControl.config",
                f"expected an MPCSolverCfg, got {type(config).__name__}",
            )
        if scene_collision_checker is not None:
            raise not_implemented_error(
                "ModelPredictiveControl.scene_collision_checker",
                "[OUT_OF_SCOPE_INTERNALS] external SceneCollision objects are not "
                "supported in stage 1",
            )
        if config.max_batch_size != 1 or config.multi_env:
            raise not_implemented_error(
                "ModelPredictiveControl.config",
                "[RUST_BLOCKED_ALGORITHM] the fixed-target Rust MpcController supports "
                "max_batch_size=1 and multi_env=False",
            )
        if config.max_goalset != 1 or config.num_seeds != 1:
            raise not_implemented_error(
                "ModelPredictiveControl.config",
                "[RUST_BLOCKED_ALGORITHM] the fixed-target Rust MpcController supports "
                "max_goalset=1 and num_seeds=1",
            )
        if config.core_cfg.scene_collision_cfg is not None:
            raise not_implemented_error(
                "ModelPredictiveControl.config",
                "[RUST_BLOCKED_ALGORITHM] scene collision worlds are not wired into the "
                "fixed-target Rust MpcController; create the config with scene_model=None",
            )
        self._destroyed = True
        self.config = config
        self.core = _MPCCoreFacade(self)
        self.trajectory_execution_manager = _UnsupportedFacade(
            "trajectory_execution_manager"
        )
        self.ik_solver = _UnsupportedFacade("ik_solver")
        has_graph_seed = config.rrt_graph_planner_config is not None
        self.graph_planner = _UnsupportedFacade("graph_planner") if has_graph_seed else None
        self.graph_seed_fitter = (
            _UnsupportedFacade("graph_seed_fitter") if has_graph_seed else None
        )
        self.last_graph_seed_time = 0.0
        self.last_graph_seed_ik_time = 0.0
        self.last_graph_seed_graph_time = 0.0
        self.last_graph_seed_fit_time = 0.0
        self.last_graph_seed_success = False
        transition = config.metrics_rollout_config.transition_model_cfg
        horizon = int(transition.n_knots)
        if horizon <= 0:
            raise value_error(
                "ModelPredictiveControl.config",
                f"transition n_knots must be positive, got {horizon}",
            )
        scene_weight, self_weight = _mpc_collision_weights(config)
        iterations = max(1, int(config.cold_start_optimization_num_iters))
        self._native = _native.NativeMpcController(
            _mpc_robot_config_json(config),
            horizon,
            iterations,
            float(config.optimization_dt),
            scene_weight,
            self_weight,
        )
        self._kinematics: Optional[Kinematics] = None
        self._setup_complete = False
        self._warm_start_available = False
        self._tool_frames: List[str] = list(self._native.tool_frames)
        self._goal_tool_poses: Optional[GoalToolPose] = None
        self._relative_target: Optional[ToolRelativeTransformTarget] = None
        self._last_solve: Optional[Dict[str, Any]] = None
        self._destroyed = False

    def _ensure_alive(self) -> None:
        if self._destroyed:
            raise runtime_error("ModelPredictiveControl", "native handle has been destroyed")

    def _require_setup(self, context: str) -> None:
        self._ensure_alive()
        if not self._setup_complete:
            raise value_error(context, "MPC problem not setup, call setup first")

    def _unsupported(
        self, name: str, category: str = "OUT_OF_SCOPE_INTERNALS", detail: Optional[str] = None
    ) -> Any:
        self._ensure_alive()
        message = detail or (
            "Python solver internals are not exposed by the fixed-target Rust MpcController"
        )
        raise not_implemented_error(f"ModelPredictiveControl.{name}", f"[{category}] {message}")

    def _get_kinematics(self) -> Kinematics:
        self._ensure_alive()
        if self._kinematics is None:
            self._kinematics = Kinematics(self.config.robot_config.kinematics)
        return self._kinematics

    @property
    def kinematics(self) -> Kinematics:
        """Forward-kinematics facade for the configured robot model."""
        return self._get_kinematics()

    @property
    def action_dim(self) -> int:
        """Number of commanded joints in model order."""
        self._ensure_alive()
        return int(self._native.dof)

    @property
    def action_horizon(self) -> int:
        """Number of action knots in the configured horizon."""
        self._ensure_alive()
        return int(self.config.metrics_rollout_config.transition_model_cfg.n_knots)

    @property
    def horizon(self) -> int:
        """Transition-model horizon from the MPC metrics rollout config."""
        self._ensure_alive()
        return int(self.config.metrics_rollout_config.transition_model_cfg.horizon)

    @property
    def interpolation_steps(self) -> int:
        """Interpolation steps configured for the MPC transition model."""
        self._ensure_alive()
        return int(self.config.interpolation_steps)

    @property
    def joint_names(self) -> List[str]:
        """Joint names in solver order."""
        self._ensure_alive()
        return list(self._native.joint_names)

    @property
    def tool_frames(self) -> List[str]:
        """Tool frames in solver order."""
        self._ensure_alive()
        return list(self._native.tool_frames)

    @property
    def default_joint_position(self) -> np.ndarray:
        """Default joint position as a contiguous float32 array."""
        return np.ascontiguousarray(
            self._get_kinematics().default_joint_position, dtype=np.float32
        )

    @property
    def default_joint_state(self) -> JointState:
        """Default joint state with solver joint names."""
        return JointState.from_position(
            self.default_joint_position, joint_names=self.joint_names
        )

    @property
    def device_cfg(self) -> DeviceCfg:
        """Configured device metadata."""
        self._ensure_alive()
        return self.config.device_cfg

    @property
    def problem_batch_size(self) -> int:
        """Problem batch size; 1 after setup for the stage-1 controller."""
        self._ensure_alive()
        return 1 if self._setup_complete else 0

    @property
    def optimizer(self) -> Any:
        """Python optimizer object, unavailable in the stage-1 binding."""
        return self._unsupported("optimizer")

    @property
    def metrics_rollout(self) -> Any:
        """Python metrics rollout object, unavailable in the stage-1 binding."""
        return self._unsupported("metrics_rollout")

    @property
    def auxiliary_rollout(self) -> Any:
        """Python auxiliary rollout object, unavailable in the stage-1 binding."""
        return self._unsupported("auxiliary_rollout")

    @property
    def additional_metrics_rollouts(self) -> Any:
        """Python additional metrics rollouts, unavailable in the stage-1 binding."""
        return self._unsupported("additional_metrics_rollouts")

    @property
    def transition_model(self) -> Any:
        """Python transition-model object, unavailable in the stage-1 binding."""
        return self._unsupported("transition_model")

    @property
    def scene_collision_checker(self) -> Any:
        """Python scene collision checker, unavailable in the stage-1 binding."""
        return self._unsupported("scene_collision_checker")

    @property
    def goal_registry_manager(self) -> Any:
        """Python goal-registry manager, unavailable in the stage-1 binding."""
        return self._unsupported("goal_registry_manager")

    @property
    def solve_state(self) -> Any:
        """Python solve state, unavailable in the stage-1 binding."""
        return self._unsupported("solve_state")

    @property
    def seed_manager(self) -> Any:
        """Python seed manager, unavailable in the stage-1 binding."""
        return self._unsupported("seed_manager")

    def compute_kinematics(self, state: JointState) -> Any:
        """Run forward kinematics and return tool poses and collision spheres."""
        self._ensure_alive()
        return self._get_kinematics().compute_kinematics(state)

    def get_active_js(self, full_js: JointState) -> JointState:
        """Select active joints from a full joint state."""
        self._ensure_alive()
        return self._get_kinematics().get_active_js(full_js)

    def get_full_js(self, active_js: JointState) -> JointState:
        """Expand an active joint state to all model joints."""
        self._ensure_alive()
        return self._get_kinematics().get_full_js(active_js)

    def get_all_rollout_instances(self, **kwargs: Any) -> Any:
        """Return rollout instances, unavailable in the stage-1 binding."""
        return self._unsupported("get_all_rollout_instances")

    def sample_configs(self, num_samples: int, rejection_ratio: int = 10) -> Any:
        """Sample collision-free configurations; unavailable in the fixed-target binding."""
        return self._unsupported(
            "sample_configs",
            "RUST_BLOCKED_ALGORITHM",
            "configuration sampling is not implemented by the fixed-target Rust MpcController",
        )

    def update_link_inertial(
        self,
        link_name: str,
        mass: Optional[float] = None,
        com: Optional[Any] = None,
        inertia: Optional[Any] = None,
    ) -> None:
        """Update link inertia; unavailable in the fixed-target binding."""
        return self._unsupported(
            "update_link_inertial",
            "RUST_BLOCKED_ALGORITHM",
            "link inertial updates are not implemented by the fixed-target Rust MpcController",
        )

    def update_links_inertial(self, link_properties: Dict[str, Dict[str, Any]]) -> None:
        """Update link inertias; unavailable in the fixed-target binding."""
        return self._unsupported(
            "update_links_inertial",
            "RUST_BLOCKED_ALGORITHM",
            "link inertial updates are not implemented by the fixed-target Rust MpcController",
        )

    def debug_dump(self, file_path: str) -> None:
        """Dump CUDA graph debug information; unavailable on the CPU backend."""
        return self._unsupported(
            "debug_dump",
            "CUDA_ONLY",
            "CUDA graph debug dump requires CUDA graph capture, unavailable on CPU",
        )

    def prepare_action_seeds(
        self,
        batch_size: int,
        num_seeds: int,
        seed_config: Optional[Any] = None,
        current_state: Optional[Any] = None,
        seed_traj: Optional[Any] = None,
    ) -> Any:
        """Prepare action seeds; unavailable in the fixed-target binding."""
        return self._unsupported(
            "prepare_action_seeds",
            "RUST_BLOCKED_ALGORITHM",
            "action-seed preparation is not implemented by the fixed-target Rust MpcController",
        )

    def prepare_trajectory_seeds(
        self,
        batch_size: int,
        num_seeds: int,
        current_state: Any,
        seed_config: Optional[Any] = None,
        seed_traj: Optional[Any] = None,
    ) -> Any:
        """Prepare trajectory seeds; unavailable in the fixed-target binding."""
        return self._unsupported(
            "prepare_trajectory_seeds",
            "RUST_BLOCKED_ALGORITHM",
            "trajectory-seed preparation is not implemented by the fixed-target Rust MpcController",
        )

    def enable_tool_pose_tracking(self, tool_frames: Optional[Any] = None) -> None:
        """Enable tool-pose tracking; unavailable as a toggle in the fixed-target binding."""
        return self._unsupported("enable_tool_pose_tracking")

    def disable_tool_pose_tracking(self, tool_frames: Optional[Any] = None) -> None:
        """Disable tool-pose tracking; unavailable as a toggle in the fixed-target binding."""
        return self._unsupported("disable_tool_pose_tracking")

    def enable_joint_position_tracking(self) -> None:
        """Enable joint-position tracking; unavailable as a toggle in the fixed-target binding."""
        return self._unsupported("enable_joint_position_tracking")

    def disable_joint_position_tracking(self) -> None:
        """Disable joint-position tracking; unavailable as a toggle in the fixed-target binding."""
        return self._unsupported("disable_joint_position_tracking")

    def reset_shape(self) -> None:
        """Retain the fixed-shape buffers; the stage-1 controller has no shape cache."""
        self._ensure_alive()
        return None

    def reset_seed(self) -> None:
        """Reset the deterministic seed; the fixed-target controller uses no sampler RNG."""
        self._ensure_alive()
        return None

    def reset_cuda_graph(self) -> None:
        """No-op on the CPU backend; no CUDA graphs are captured."""
        self._ensure_alive()
        return None

    def update_tool_pose_criteria(
        self, tool_pose_criteria: Dict[str, ToolPoseCriteria]
    ) -> None:
        """Update tool-pose criteria; unavailable in the fixed-target binding."""
        return self._unsupported(
            "update_tool_pose_criteria",
            "RUST_BLOCKED_ALGORITHM",
            "the fixed-target Rust MpcController objective does not evaluate tool-pose criteria",
        )

    def update_tool_relative_transform_criteria(
        self, criteria: Dict[str, ToolRelativeTransformCriteria]
    ) -> None:
        """Update relative-transform criteria; unavailable in the fixed-target binding."""
        return self._unsupported(
            "update_tool_relative_transform_criteria",
            "RUST_BLOCKED_ALGORITHM",
            "the fixed-target Rust MpcController objective does not evaluate relative-transform criteria",
        )

    def update_tool_velocity_limit_criteria(
        self, criteria: Dict[str, ToolVelocityLimitCriteria]
    ) -> None:
        """Update tool velocity-limit criteria; unavailable in the fixed-target binding."""
        return self._unsupported(
            "update_tool_velocity_limit_criteria",
            "RUST_BLOCKED_ALGORITHM",
            "the fixed-target Rust MpcController objective does not evaluate velocity-limit criteria",
        )

    def setup(
        self,
        current_state: JointState,
        tool_frames: Optional[List[str]] = None,
        dt: Optional[Any] = None,
        tool_relative_transform_target: Optional[ToolRelativeTransformTarget] = None,
    ) -> None:
        """Initialize tracking from the measured state."""
        self._ensure_alive()
        solver_names = self.joint_names
        if tool_frames is not None:
            if not isinstance(tool_frames, list) or not tool_frames:
                raise value_error(
                    "ModelPredictiveControl.setup.tool_frames",
                    "tool_frames must be a non-empty list of strings",
                )
            if not all(isinstance(name, str) and name for name in tool_frames):
                raise value_error(
                    "ModelPredictiveControl.setup.tool_frames",
                    "tool_frames must be a list of non-empty strings",
                )
            if any(name not in self.tool_frames for name in tool_frames):
                raise value_error(
                    "ModelPredictiveControl.setup.tool_frames",
                    f"tool_frames must be a subset of {self.tool_frames}",
                )
            if set(tool_frames) != set(self.tool_frames):
                raise not_implemented_error(
                    "ModelPredictiveControl.setup.tool_frames",
                    "[RUST_BLOCKED_ALGORITHM] the fixed-target Rust MpcController tracks all "
                    "configured tool frames",
                )
            self._tool_frames = list(tool_frames)
        else:
            self._tool_frames = list(self.tool_frames)
        dt_value = None if dt is None else _parse_dt(dt, "ModelPredictiveControl.setup.dt")
        position = _extract_state_position(
            current_state, solver_names, "ModelPredictiveControl.setup.current_state"
        )
        if tool_relative_transform_target is not None:
            if not isinstance(tool_relative_transform_target, ToolRelativeTransformTarget):
                raise value_error(
                    "ModelPredictiveControl.setup.tool_relative_transform_target",
                    "expected a ToolRelativeTransformTarget or None, got "
                    f"{type(tool_relative_transform_target).__name__}",
                )
        self._native.update_current_state(position)
        if dt_value is not None:
            self._native.update_dt(dt_value)
        self._native.set_default_goal_from_current_state(position)
        self._native.reset_robot(position)
        if tool_relative_transform_target is not None:
            self._apply_relative_target(tool_relative_transform_target)
        self._goal_tool_poses = None
        self._setup_complete = True
        self._warm_start_available = False
        self._last_solve = None
        return None

    def update_goal_tool_poses(
        self,
        goal_tool_poses: GoalToolPose,
        robot_ids: Optional[Any] = None,
        run_ik: bool = True,
        use_ik_goal: bool = True,
        use_best_effort_ik: bool = False,
    ) -> bool:
        """Update the Cartesian goal and derive its fixed IK joint target."""
        self._require_setup("ModelPredictiveControl.update_goal_tool_poses")
        if robot_ids is not None:
            ids = _extract_robot_ids(
                robot_ids, "ModelPredictiveControl.update_goal_tool_poses.robot_ids"
            )
            if not ids:
                raise value_error(
                    "ModelPredictiveControl.update_goal_tool_poses.robot_ids",
                    "robot_ids cannot be empty",
                )
            if self._goal_tool_poses is None:
                raise value_error(
                    "ModelPredictiveControl.update_goal_tool_poses.robot_ids",
                    "goal_tool_poses not set, call update_goal_tool_poses without robot_ids first",
                )
        run_ik = _bool(run_ik, "ModelPredictiveControl.update_goal_tool_poses.run_ik")
        use_ik_goal = _bool(
            use_ik_goal, "ModelPredictiveControl.update_goal_tool_poses.use_ik_goal"
        )
        _bool(use_best_effort_ik, "ModelPredictiveControl.update_goal_tool_poses.use_best_effort_ik")
        if not run_ik:
            raise not_implemented_error(
                "ModelPredictiveControl.update_goal_tool_poses.run_ik",
                "[RUST_BLOCKED_ALGORITHM] Cartesian-only goal updates require IK to derive "
                "the fixed joint target in the Rust MpcController",
            )
        if not use_ik_goal:
            raise not_implemented_error(
                "ModelPredictiveControl.update_goal_tool_poses.use_ik_goal",
                "[RUST_BLOCKED_ALGORITHM] the fixed-target Rust MpcController always tracks "
                "the IK joint goal; use_ik_goal=False is unavailable",
            )
        frames, position, quaternion = _extract_goal_arrays(
            goal_tool_poses,
            self.tool_frames,
            "ModelPredictiveControl.update_goal_tool_poses",
        )
        updated = bool(self._native.update_goal_tool_poses(frames, position, quaternion))
        if updated:
            self._goal_tool_poses = goal_tool_poses
        return updated

    def update_goal_state(
        self, goal_state: JointState, robot_ids: Optional[Any] = None
    ) -> None:
        """Update the fixed joint-space goal."""
        self._require_setup("ModelPredictiveControl.update_goal_state")
        if robot_ids is not None:
            raise value_error(
                "ModelPredictiveControl.update_goal_state",
                "robot_ids not supported for update_goal_state",
            )
        position = _extract_state_position(
            goal_state, self.joint_names, "ModelPredictiveControl.update_goal_state"
        )
        self._native.update_goal_joint_state(position)
        return None

    def update_tool_relative_transform_target(
        self, target: ToolRelativeTransformTarget
    ) -> None:
        """Store a validated moving-frame transform target; fixed-target MPC does not evaluate it."""
        self._require_setup("ModelPredictiveControl.update_tool_relative_transform_target")
        self._apply_relative_target(target)
        return None

    def _apply_relative_target(self, target: ToolRelativeTransformTarget) -> None:
        if not isinstance(target, ToolRelativeTransformTarget):
            raise value_error(
                "ModelPredictiveControl.update_tool_relative_transform_target",
                f"expected a ToolRelativeTransformTarget, got {type(target).__name__}",
            )
        reference = _string(
            target.reference_tool_frame,
            "ModelPredictiveControl.update_tool_relative_transform_target.reference_tool_frame",
        )
        if not isinstance(target.tool_frames, list) or not target.tool_frames:
            raise value_error(
                "ModelPredictiveControl.update_tool_relative_transform_target.tool_frames",
                "tool_frames must be a non-empty list",
            )
        frames = [
            _string(
                frame,
                "ModelPredictiveControl.update_tool_relative_transform_target.tool_frames",
            )
            for frame in target.tool_frames
        ]
        position = as_numpy(
            target.position,
            name="ModelPredictiveControl.update_tool_relative_transform_target.position",
        )
        quaternion = as_numpy(
            target.quaternion,
            name="ModelPredictiveControl.update_tool_relative_transform_target.quaternion",
        )
        self._native.update_tool_relative_transform_target(
            reference,
            frames,
            np.ascontiguousarray(position, dtype=np.float32),
            np.ascontiguousarray(quaternion, dtype=np.float32),
        )
        self._relative_target = target

    def update_current_state(self, current_state: JointState) -> None:
        """Update the measured current joint state."""
        self._ensure_alive()
        position = _extract_state_position(
            current_state, self.joint_names, "ModelPredictiveControl.update_current_state"
        )
        self._native.update_current_state(position)
        return None

    def update_seed_trajectory(self, seed_trajectory: Any) -> None:
        """Replace the warm-start seed trajectory."""
        self._require_setup("ModelPredictiveControl.update_seed_trajectory")
        rows = _extract_seed_rows(
            seed_trajectory,
            self.joint_names,
            "ModelPredictiveControl.update_seed_trajectory",
        )
        native_horizon = int(self._native.horizon)
        if rows.shape[0] == self.action_horizon:
            current = self._native.current_state()
            if current is None:
                raise value_error(
                    "ModelPredictiveControl.update_seed_trajectory",
                    "current state is unavailable for prepending to the seed trajectory",
                )
            current_row = np.asarray(current, dtype=np.float32).reshape(1, -1)
            rows = np.ascontiguousarray(np.concatenate([current_row, rows], axis=0), dtype=np.float32)
        elif rows.shape[0] not in (1, native_horizon + 1):
            raise value_error(
                "ModelPredictiveControl.update_seed_trajectory",
                f"seed trajectory must have 1 or {native_horizon + 1} rows, got {rows.shape[0]}",
            )
        self._native.update_seed_trajectory(rows)
        return None

    def update_seed_trajectory_from_goal_state(self, goal_joint_state: JointState) -> None:
        """Replace the warm-start seed with the goal state repeated over the horizon."""
        self._require_setup("ModelPredictiveControl.update_seed_trajectory_from_goal_state")
        position = _extract_state_position(
            goal_joint_state,
            self.joint_names,
            "ModelPredictiveControl.update_seed_trajectory_from_goal_state",
        )
        self._native.update_seed_trajectory_from_goal_state(position)
        return None

    def warmup_graph_seed(self, num_warmup_iterations: int = 2) -> None:
        """Warm up graph seeding; unsupported on CPU without claiming effects."""
        self._ensure_alive()
        if self.config.rrt_graph_planner_config is None:
            raise value_error(
                "ModelPredictiveControl.warmup_graph_seed",
                "Graph seeding is disabled; create MPC with use_graph_seed=True",
            )
        self._require_setup("ModelPredictiveControl.warmup_graph_seed")
        iterations = _integer(
            num_warmup_iterations,
            "ModelPredictiveControl.warmup_graph_seed.num_warmup_iterations",
            minimum=1,
        )
        try:
            self._native.warmup_graph_seed(iterations)
        except NotImplementedError:
            self.last_graph_seed_time = 0.0
            self.last_graph_seed_ik_time = 0.0
            self.last_graph_seed_graph_time = 0.0
            self.last_graph_seed_fit_time = 0.0
            self.last_graph_seed_success = False
            raise
        return None

    def update_goal_tool_poses_with_graph_seed(
        self,
        goal_tool_poses: GoalToolPose,
        current_state: Optional[JointState] = None,
        use_joint_goal: bool = True,
    ) -> bool:
        """Update a Cartesian goal with a graph seed; unsupported on CPU without claiming effects."""
        self._ensure_alive()
        if self.config.rrt_graph_planner_config is None:
            raise value_error(
                "ModelPredictiveControl.update_goal_tool_poses_with_graph_seed",
                "Graph seeding is disabled; create MPC with use_graph_seed=True",
            )
        self._require_setup("ModelPredictiveControl.update_goal_tool_poses_with_graph_seed")
        frames, position, quaternion = _extract_goal_arrays(
            goal_tool_poses,
            self.tool_frames,
            "ModelPredictiveControl.update_goal_tool_poses_with_graph_seed",
        )
        current_position = None
        if current_state is not None:
            current_position = _extract_state_position(
                current_state,
                self.joint_names,
                "ModelPredictiveControl.update_goal_tool_poses_with_graph_seed.current_state",
            )
        use_joint_goal = _bool(
            use_joint_goal,
            "ModelPredictiveControl.update_goal_tool_poses_with_graph_seed.use_joint_goal",
        )
        try:
            updated = bool(
                self._native.update_goal_tool_poses_with_graph_seed(
                    frames, position, quaternion, current_position, use_joint_goal
                )
            )
        except NotImplementedError:
            self.last_graph_seed_time = 0.0
            self.last_graph_seed_ik_time = 0.0
            self.last_graph_seed_graph_time = 0.0
            self.last_graph_seed_fit_time = 0.0
            self.last_graph_seed_success = False
            raise
        return updated

    def optimize_next_action(self, current_state: JointState) -> MPCSolverResult:
        """Return the next single-step command from the MPC action buffer."""
        self._require_setup("ModelPredictiveControl.optimize_next_action")
        position = _extract_state_position(
            current_state, self.joint_names, "ModelPredictiveControl.optimize_next_action"
        )
        start = time.perf_counter()
        if not self._warm_start_available:
            snapshot = dict(self._native.cold_start_solve(position))
            self._warm_start_available = True
        else:
            snapshot = dict(self._native.warm_start_solve(position))
        elapsed = time.perf_counter() - start
        self._last_solve = dict(snapshot)
        return self._build_result(snapshot, mode="next_action", elapsed=elapsed)

    def optimize_action_sequence(self, current_state: JointState) -> MPCSolverResult:
        """Re-optimize and return the full action sequence for the horizon."""
        self._require_setup("ModelPredictiveControl.optimize_action_sequence")
        position = _extract_state_position(
            current_state,
            self.joint_names,
            "ModelPredictiveControl.optimize_action_sequence",
        )
        start = time.perf_counter()
        if not self._warm_start_available:
            snapshot = dict(self._native.cold_start_solve(position))
            self._warm_start_available = True
        else:
            snapshot = dict(self._native.warm_start_solve(position))
        elapsed = time.perf_counter() - start
        self._last_solve = dict(snapshot)
        return self._build_result(snapshot, mode="action_sequence", elapsed=elapsed)

    def cold_start_solve(self, current_state: JointState) -> None:
        """Run a cold-start optimization from the given state."""
        self._ensure_alive()
        position = _extract_state_position(
            current_state, self.joint_names, "ModelPredictiveControl.cold_start_solve"
        )
        snapshot = dict(self._native.cold_start_solve(position))
        self._last_solve = snapshot
        return None

    def warm_start_solve(self, current_state: JointState) -> None:
        """Run a warm-start optimization from the given state."""
        self._ensure_alive()
        position = _extract_state_position(
            current_state, self.joint_names, "ModelPredictiveControl.warm_start_solve"
        )
        snapshot = dict(self._native.warm_start_solve(position))
        self._last_solve = snapshot
        return None

    def prepare_safe_deceleration_trajectory(
        self,
        current_state: JointState,
        failed_mask: Any,
        deceleration_time: Optional[float] = None,
        deceleration_profile: Optional[str] = None,
    ) -> np.ndarray:
        """Return a finite bounded safe deceleration trajectory for failed robots."""
        self._require_setup("ModelPredictiveControl.prepare_safe_deceleration_trajectory")
        position, velocity = _extract_state_and_velocity(
            current_state,
            self.joint_names,
            "ModelPredictiveControl.prepare_safe_deceleration_trajectory.current_state",
        )
        mask = _extract_bool_mask(
            failed_mask,
            "ModelPredictiveControl.prepare_safe_deceleration_trajectory.failed_mask",
        )
        time_value = None
        if deceleration_time is not None:
            time_value = _finite_float(
                deceleration_time,
                "ModelPredictiveControl.prepare_safe_deceleration_trajectory.deceleration_time",
                positive=True,
            )
        profile_value = None
        if deceleration_profile is not None:
            profile_value = _string(
                deceleration_profile,
                "ModelPredictiveControl.prepare_safe_deceleration_trajectory.deceleration_profile",
            )
            if profile_value not in _DECELERATION_PROFILES:
                raise value_error(
                    "ModelPredictiveControl.prepare_safe_deceleration_trajectory.deceleration_profile",
                    f"must be one of {list(_DECELERATION_PROFILES)}, got {profile_value!r}",
                )
        if not self.config.use_deceleration_on_failure:
            velocity = None
        if time_value is None and self.config.deceleration_time is not None:
            time_value = float(self.config.deceleration_time)
        if profile_value is None:
            profile_value = str(self.config.deceleration_profile)
        result = self._native.prepare_safe_deceleration_trajectory(
            position,
            velocity,
            mask,
            time_value,
            profile_value,
            float(self.config.max_deceleration_time),
        )
        array = np.ascontiguousarray(result, dtype=np.float32)
        if not bool(np.isfinite(array).all()):
            raise value_error(
                "ModelPredictiveControl.prepare_safe_deceleration_trajectory",
                "native deceleration trajectory contains a non-finite value",
            )
        return array

    def set_default_goal_from_current_state(
        self, current_state: JointState, robot_ids: Optional[Any] = None
    ) -> None:
        """Set the Cartesian goal to the current state's tool poses."""
        self._require_setup("ModelPredictiveControl.set_default_goal_from_current_state")
        if robot_ids is not None:
            ids = _extract_robot_ids(
                robot_ids,
                "ModelPredictiveControl.set_default_goal_from_current_state.robot_ids",
            )
            if not ids or self._goal_tool_poses is None:
                raise value_error(
                    "ModelPredictiveControl.set_default_goal_from_current_state.robot_ids",
                    "goal_tool_poses must be initialized before per-robot updates",
                )
        position = _extract_state_position(
            current_state,
            self.joint_names,
            "ModelPredictiveControl.set_default_goal_from_current_state",
        )
        self._native.set_default_goal_from_current_state(position)
        return None

    def reset_robot(self, current_state: JointState) -> None:
        """Reset the measured state and action buffer for a new control episode."""
        self._require_setup("ModelPredictiveControl.reset_robot")
        position = _extract_state_position(
            current_state, self.joint_names, "ModelPredictiveControl.reset_robot"
        )
        self._native.reset_robot(position)
        self._warm_start_available = False
        return None

    def reset_robot_id(self, current_state: JointState, robot_ids: Any) -> None:
        """Reset the selected single-batch robot slot state and action buffer."""
        self._require_setup("ModelPredictiveControl.reset_robot_id")
        position = _extract_state_position(
            current_state, self.joint_names, "ModelPredictiveControl.reset_robot_id"
        )
        ids = _extract_robot_ids(
            robot_ids, "ModelPredictiveControl.reset_robot_id.robot_ids"
        )
        if not ids:
            raise value_error(
                "ModelPredictiveControl.reset_robot_id.robot_ids",
                "robot_ids cannot be empty",
            )
        self._native.reset_robot_id(position, ids)
        if 0 in ids:
            self._warm_start_available = False
        return None

    def destroy(self) -> None:
        """Destroy the native handle; later calls raise RuntimeError."""
        if not self._destroyed:
            self._native.destroy()
            self._destroyed = True
        return None

    def _build_result(
        self, snapshot: Dict[str, Any], *, mode: str, elapsed: float
    ) -> MPCSolverResult:
        success = bool(snapshot.get("success", False))
        success_array = np.array([[success]], dtype=bool)
        debug_info = {
            "status": snapshot.get("status"),
            "failure": snapshot.get("failure"),
            "cost": snapshot.get("cost"),
            "iterations": snapshot.get("iterations"),
            "reuse_counters": dict(snapshot.get("reuse_counters") or {}),
        }
        result = MPCSolverResult(
            success=success_array,
            solve_time=float(elapsed),
            total_time=float(elapsed),
            debug_info=debug_info,
            position_tolerance=float(self.config.position_tolerance),
            orientation_tolerance=float(self.config.orientation_tolerance),
            batch_size=1,
            num_seeds=1,
            solution_state=None,
            feasible=success_array.copy(),
            action_dt=float(self.config.optimization_dt),
        )
        if not success:
            return result
        plan = snapshot.get("plan")
        plan_shape = snapshot.get("plan_shape")
        if plan is None or plan_shape is None:
            return result
        rows = int(plan_shape[0])
        cols = int(plan_shape[1])
        array = np.ascontiguousarray(
            np.asarray(plan, dtype=np.float32).reshape(rows, cols), dtype=np.float32
        )
        names = self.joint_names
        future = array[1:] if rows > 1 else array
        future_rows = int(future.shape[0])
        next_row = future[0:1] if future_rows > 0 else array[-1:].copy()
        full_plan_state = JointState.from_position(
            np.ascontiguousarray(array.reshape(1, rows, cols), dtype=np.float32),
            joint_names=names,
        )
        future_state = JointState.from_position(
            np.ascontiguousarray(future.reshape(1, future_rows, cols), dtype=np.float32),
            joint_names=names,
        )
        next_state = JointState.from_position(
            np.ascontiguousarray(next_row, dtype=np.float32), joint_names=names
        )
        robot_state = RobotState(joint_state=full_plan_state)
        result.js_solution = full_plan_state
        result.solution_state = robot_state
        result.robot_state_sequence = robot_state
        result.action_buffer = np.ascontiguousarray(
            future.reshape(1, future_rows, cols), dtype=np.float32
        )
        result.full_action_sequence = full_plan_state
        result.action_sequence = future_state
        if mode == "next_action":
            result.next_action = next_state
        return result


ModelPredictiveControl = MPCSolver
