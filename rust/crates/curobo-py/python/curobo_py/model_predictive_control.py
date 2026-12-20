# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model predictive control configuration for curobo_py.

The public ``ModelPredictiveControlCfg`` alias is ``MPCSolverCfg``. Its factory
composes the shared T9 solver-core configuration without constructing an MPC
controller or requiring torch.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Type, Union

from ._errors import value_error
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
    RobotCfg,
    _bool,
    _finite_float,
    _integer,
    _string,
    resolve_robot_config,
)
from .trajectory_optimizer import _validate_trajopt_knots
from .types import DeviceCfg

__all__ = ["ModelPredictiveControlCfg"]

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
