# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Motion planner configuration for curobo_py.

The module provides ``MotionPlannerCfg`` and its factory, composing the T9
inverse-kinematics and trajectory-optimizer configurations without constructing
a solver or requiring torch.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type, Union

from ._configs import SceneCollisionCfg
from ._errors import value_error
from ._planning_configs import (
    BiRRTConfig,
    GraphPlannerResourcesCfg,
    PRMGraphPlannerCfg,
    RRTGraphPlannerCfg,
    create_prm_graph_planner_config,
    create_rrt_graph_planner_config,
)
from .content import get_scene_configs_path, get_task_configs_path
from .inverse_kinematics import (
    IKSolverCfg,
    RobotCostManagerCfg,
    RobotStateTransitionCfg,
    _resolve_named_config,
    _validate_instance_type,
    _validate_store_debug,
    validate_collision_cache,
)
from .kinematics import (
    RobotCfg,
    _bool,
    _finite_float,
    _integer,
    resolve_robot_config,
)
from .trajectory_optimizer import TrajOptSolverCfg
from .types import DeviceCfg

__all__ = ["MotionPlannerCfg"]

_GRAPH_PLANNER_ALGORITHMS = ("prm", "rrt")
_DEFAULT_GRAPH_PLANNER_CONFIG = "graph_planner/exact_graph_planner.yml"


def _resolve_graph_planner_algorithm(value: object) -> str:
    if not isinstance(value, str) or value not in _GRAPH_PLANNER_ALGORITHMS:
        raise value_error(
            "MotionPlannerCfg.graph_planner_algorithm",
            f"graph_planner_algorithm must be one of {list(_GRAPH_PLANNER_ALGORITHMS)}, "
            f"got {value!r}",
        )
    return value


def _resolve_rrt_planner_config(
    value: Optional[Union[BiRRTConfig, Dict[str, Any]]],
) -> Optional[BiRRTConfig]:
    if value is None:
        return None
    if isinstance(value, BiRRTConfig):
        return value
    if isinstance(value, dict):
        return BiRRTConfig(**copy.deepcopy(value))
    raise TypeError("rrt_planner_config must be a dict, BiRRTConfig, or None")


def _resolve_scene_model(
    scene_model: Optional[Union[str, Dict[str, Any], List[Any]]],
    *,
    multi_env: bool,
    max_batch_size: int,
) -> Any:
    if scene_model is None:
        return None
    if isinstance(scene_model, list):
        if not scene_model:
            raise value_error(
                "MotionPlannerCfg.create(scene_model)",
                "scene_model list must not be empty",
            )
        if multi_env and len(scene_model) != max_batch_size:
            raise value_error(
                "MotionPlannerCfg.create(scene_model)",
                "multi_env scene list length must equal max_batch_size: "
                f"{len(scene_model)} != {max_batch_size}",
            )
        resolved: List[Dict[str, Any]] = []
        for index, item in enumerate(scene_model):
            if isinstance(item, list):
                raise value_error(
                    f"scene_model[{index}]", "nested scene lists are not supported"
                )
            resolved.append(
                _resolve_named_config(item, get_scene_configs_path(), f"scene_model[{index}]")
            )
        return resolved
    data = _resolve_named_config(scene_model, get_scene_configs_path(), "scene_model")
    if isinstance(data, list):
        if multi_env and len(data) != max_batch_size:
            raise value_error(
                "MotionPlannerCfg.create(scene_model)",
                "multi_env scene list length must equal max_batch_size: "
                f"{len(data)} != {max_batch_size}",
            )
        return data
    return data


@dataclass
class MotionPlannerCfg:
    """Configuration for the motion planner."""

    ik_solver_config: IKSolverCfg
    trajopt_solver_config: TrajOptSolverCfg
    prm_graph_planner_config: Optional[PRMGraphPlannerCfg] = None
    scene_collision_cfg: Optional[SceneCollisionCfg] = None
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    graph_planner_algorithm: str = "prm"
    rrt_graph_planner_config: Optional[RRTGraphPlannerCfg] = None
    fit_graph_seed_to_bspline: bool = True
    always_run_trajopt: bool = True
    run_trajopt_on_graph_seed: bool = True
    enable_trajopt: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.ik_solver_config, IKSolverCfg):
            raise value_error(
                "MotionPlannerCfg.ik_solver_config", "must be an IKSolverCfg instance"
            )
        if not isinstance(self.trajopt_solver_config, TrajOptSolverCfg):
            raise value_error(
                "MotionPlannerCfg.trajopt_solver_config",
                "must be a TrajOptSolverCfg instance",
            )
        if not isinstance(self.device_cfg, DeviceCfg):
            raise value_error(
                "MotionPlannerCfg.device_cfg", "must be a DeviceCfg instance"
            )
        if self.scene_collision_cfg is not None and not isinstance(
            self.scene_collision_cfg, SceneCollisionCfg
        ):
            raise value_error(
                "MotionPlannerCfg.scene_collision_cfg",
                "must be a SceneCollisionCfg or None",
            )
        self.graph_planner_algorithm = _resolve_graph_planner_algorithm(
            self.graph_planner_algorithm
        )
        self.fit_graph_seed_to_bspline = _bool(
            self.fit_graph_seed_to_bspline, "MotionPlannerCfg.fit_graph_seed_to_bspline"
        )
        self.always_run_trajopt = _bool(
            self.always_run_trajopt, "MotionPlannerCfg.always_run_trajopt"
        )
        self.run_trajopt_on_graph_seed = _bool(
            self.run_trajopt_on_graph_seed,
            "MotionPlannerCfg.run_trajopt_on_graph_seed",
        )
        self.enable_trajopt = _bool(self.enable_trajopt, "MotionPlannerCfg.enable_trajopt")
        if self.prm_graph_planner_config is not None and not isinstance(
            self.prm_graph_planner_config, PRMGraphPlannerCfg
        ):
            raise value_error(
                "MotionPlannerCfg.prm_graph_planner_config",
                "must be a PRMGraphPlannerCfg or None",
            )
        if self.rrt_graph_planner_config is not None and not isinstance(
            self.rrt_graph_planner_config, RRTGraphPlannerCfg
        ):
            raise value_error(
                "MotionPlannerCfg.rrt_graph_planner_config",
                "must be an RRTGraphPlannerCfg or None",
            )
        if self.prm_graph_planner_config is not None and self.rrt_graph_planner_config is not None:
            raise value_error(
                "MotionPlannerCfg",
                "only one graph-planner configuration may be populated",
            )
        if (
            self.graph_planner_algorithm == "prm"
            and self.rrt_graph_planner_config is not None
        ):
            raise value_error(
                "MotionPlannerCfg",
                "graph_planner_algorithm='prm' cannot use an RRT configuration",
            )
        if (
            self.graph_planner_algorithm == "rrt"
            and self.prm_graph_planner_config is not None
        ):
            raise value_error(
                "MotionPlannerCfg",
                "graph_planner_algorithm='rrt' cannot use a PRM configuration",
            )

    @property
    def spline_layout(self):
        return self.trajopt_solver_config.spline_layout

    @property
    def num_knots(self) -> int:
        return self.spline_layout.num_knots

    @property
    def native_horizon(self) -> int:
        return self.trajopt_solver_config.native_horizon

    @staticmethod
    def create(
        robot: Union[str, Dict[str, Any], RobotCfg],
        ik_optimizer_configs: List[Union[str, Dict[str, Any]]] = ["ik/lbfgs_ik.yml"],
        ik_transition_model: Union[str, Dict[str, Any]] = "ik/transition_ik.yml",
        metrics_rollout: Union[str, Dict[str, Any]] = "metrics_base.yml",
        trajopt_optimizer_configs: List[Union[str, Dict[str, Any]]] = [
            "trajopt/lbfgs_bspline_trajopt.yml"
        ],
        trajopt_transition_model: Union[str, Dict[str, Any]] = (
            "trajopt/transition_bspline_trajopt.yml"
        ),
        graph_planner_config: Union[str, Dict[str, Any]] = _DEFAULT_GRAPH_PLANNER_CONFIG,
        graph_planner_resources_config: Union[str, Dict[str, Any]] = (
            "graph_planner/resources.yml"
        ),
        graph_planner_rollout: Union[str, Dict[str, Any]] = "metrics_base.yml",
        graph_planner_transition_model: Union[str, Dict[str, Any]] = (
            "graph_planner/transition_graph_planner.yml"
        ),
        scene_model: Optional[Union[str, Dict[str, Any]]] = None,
        collision_cache: Optional[Dict[str, int]] = None,
        self_collision_check: bool = True,
        device_cfg: DeviceCfg = DeviceCfg(),
        num_ik_seeds: Optional[int] = None,
        num_trajopt_seeds: Optional[int] = None,
        position_tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        use_cuda_graph: bool = True,
        random_seed: int = 123,
        optimizer_collision_activation_distance: float = 0.0025,
        store_debug: bool = False,
        transition_model_config_instance_type: Type[
            RobotStateTransitionCfg
        ] = RobotStateTransitionCfg,
        cost_manager_config_instance_type: Type[RobotCostManagerCfg] = RobotCostManagerCfg,
        max_batch_size: int = 1,
        multi_env: bool = False,
        max_goalset: int = 1,
        interpolation_dt: float = 0.025,
        interpolation_buffer_size: Optional[int] = None,
        ik_position_rank_weight: Optional[float] = None,
        ik_orientation_rank_weight: Optional[float] = None,
        ik_cspace_rank_weight: float = 5.0,
        graph_planner_algorithm: str = "prm",
        rrt_planner_config: Optional[Union[BiRRTConfig, Dict[str, Any]]] = None,
        fit_graph_seed_to_bspline: bool = True,
        always_run_trajopt: bool = True,
        run_trajopt_on_graph_seed: bool = True,
        enable_trajopt: bool = True,
        ik_metrics_rollout: Optional[Union[str, Dict[str, Any]]] = None,
        trajopt_metrics_rollout: Optional[Union[str, Dict[str, Any]]] = None,
        enable_timeopt: bool = True,
        num_knots: Optional[int] = None,
        enable_inverse_dynamics: bool = True,
    ) -> "MotionPlannerCfg":
        """Create a MotionPlannerCfg without constructing a solver or planner."""
        if not isinstance(device_cfg, DeviceCfg):
            raise value_error(
                "MotionPlannerCfg.create(device_cfg)", "must be a DeviceCfg instance"
            )
        store_debug = _validate_store_debug(store_debug, "MotionPlannerCfg")
        _validate_instance_type(
            transition_model_config_instance_type,
            RobotStateTransitionCfg,
            "transition_model_config_instance_type",
            "MotionPlannerCfg",
        )
        _validate_instance_type(
            cost_manager_config_instance_type,
            RobotCostManagerCfg,
            "cost_manager_config_instance_type",
            "MotionPlannerCfg",
        )

        max_batch_size = _integer(max_batch_size, "max_batch_size", minimum=1)
        multi_env = _bool(multi_env, "multi_env")
        max_goalset = _integer(max_goalset, "max_goalset", minimum=1)
        self_collision_check = _bool(self_collision_check, "self_collision_check")
        use_cuda_graph = _bool(use_cuda_graph, "use_cuda_graph")
        random_seed = _integer(random_seed, "random_seed", minimum=0)
        position_tolerance = _finite_float(
            position_tolerance, "position_tolerance", positive=True
        )
        orientation_tolerance = _finite_float(
            orientation_tolerance, "orientation_tolerance", positive=True
        )
        activation_distance = _finite_float(
            optimizer_collision_activation_distance,
            "optimizer_collision_activation_distance",
            nonnegative=True,
        )
        interpolation_dt = _finite_float(
            interpolation_dt, "interpolation_dt", positive=True
        )
        if interpolation_buffer_size is not None:
            interpolation_buffer_size = _integer(
                interpolation_buffer_size, "interpolation_buffer_size", minimum=1
            )
        if ik_position_rank_weight is not None:
            ik_position_rank_weight = _finite_float(
                ik_position_rank_weight, "ik_position_rank_weight", nonnegative=True
            )
        if ik_orientation_rank_weight is not None:
            ik_orientation_rank_weight = _finite_float(
                ik_orientation_rank_weight, "ik_orientation_rank_weight", nonnegative=True
            )
        ik_cspace_rank_weight = _finite_float(
            ik_cspace_rank_weight, "ik_cspace_rank_weight", nonnegative=True
        )
        fit_graph_seed_to_bspline = _bool(
            fit_graph_seed_to_bspline, "fit_graph_seed_to_bspline"
        )
        always_run_trajopt = _bool(always_run_trajopt, "always_run_trajopt")
        run_trajopt_on_graph_seed = _bool(
            run_trajopt_on_graph_seed, "run_trajopt_on_graph_seed"
        )
        enable_trajopt = _bool(enable_trajopt, "enable_trajopt")
        enable_timeopt = _bool(enable_timeopt, "enable_timeopt")
        enable_inverse_dynamics = _bool(
            enable_inverse_dynamics, "enable_inverse_dynamics"
        )

        if num_ik_seeds is None:
            num_ik_seeds = 16 if max_batch_size > 1 else 32
        else:
            num_ik_seeds = _integer(num_ik_seeds, "num_ik_seeds", minimum=1)
        if num_trajopt_seeds is None:
            num_trajopt_seeds = 2 if max_batch_size > 1 else 4
        else:
            num_trajopt_seeds = _integer(
                num_trajopt_seeds, "num_trajopt_seeds", minimum=1
            )

        algorithm = _resolve_graph_planner_algorithm(graph_planner_algorithm)
        rrt_planner_obj = _resolve_rrt_planner_config(rrt_planner_config)
        if algorithm == "prm" and rrt_planner_obj is not None:
            raise value_error(
                "MotionPlannerCfg.create(rrt_planner_config)",
                "rrt_planner_config is only used with graph_planner_algorithm='rrt'",
            )
        if algorithm == "rrt" and graph_planner_config != _DEFAULT_GRAPH_PLANNER_CONFIG:
            raise value_error(
                "MotionPlannerCfg.create(graph_planner_config)",
                "graph_planner_config is only used with graph_planner_algorithm='prm'",
            )

        collision_cache_value = validate_collision_cache(collision_cache)
        num_envs = max_batch_size if multi_env else 1
        robot_config = resolve_robot_config(
            robot,
            device_cfg,
            load_collision_spheres=True,
            num_envs=num_envs,
        )
        if multi_env:
            generator = getattr(robot_config.kinematics, "generator_config", None)
            robot_num_envs = (
                generator.num_envs if generator is not None else num_envs
            )
            if robot_num_envs < max_batch_size:
                raise value_error(
                    "MotionPlannerCfg.create(multi_env)",
                    "multi_env robot sphere capacity must cover max_batch_size: "
                    f"{robot_num_envs} < {max_batch_size}",
                )

        if enable_inverse_dynamics:
            ik_transition_input: Union[str, Dict[str, Any]] = ik_transition_model
        else:
            ik_transition_data = _resolve_named_config(
                ik_transition_model, get_task_configs_path(), "ik_transition_model"
            )
            if "transition_model_cfg" not in ik_transition_data or not isinstance(
                ik_transition_data["transition_model_cfg"], dict
            ):
                raise value_error(
                    "ik_transition_model", "missing 'transition_model_cfg' mapping"
                )
            ik_transition_data = copy.deepcopy(ik_transition_data)
            ik_transition_data["transition_model_cfg"]["compute_inverse_dynamics"] = False
            ik_transition_input = ik_transition_data

        resolved_ik_metrics = (
            metrics_rollout if ik_metrics_rollout is None else ik_metrics_rollout
        )
        resolved_trajopt_metrics = (
            metrics_rollout
            if trajopt_metrics_rollout is None
            else trajopt_metrics_rollout
        )

        ik_solver_config = IKSolverCfg.create(
            robot=robot_config,
            optimizer_configs=ik_optimizer_configs,
            metrics_rollout=resolved_ik_metrics,
            transition_model=ik_transition_input,
            device_cfg=device_cfg,
            num_seeds=num_ik_seeds,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            use_cuda_graph=use_cuda_graph,
            random_seed=random_seed,
            optimizer_collision_activation_distance=activation_distance,
            store_debug=store_debug,
            self_collision_check=self_collision_check,
            transition_model_config_instance_type=transition_model_config_instance_type,
            cost_manager_config_instance_type=cost_manager_config_instance_type,
            max_batch_size=max_batch_size,
            multi_env=multi_env,
            max_goalset=max_goalset,
            position_rank_weight=ik_position_rank_weight,
            orientation_rank_weight=ik_orientation_rank_weight,
            cspace_rank_weight=ik_cspace_rank_weight,
        )
        trajopt_solver_config = TrajOptSolverCfg.create(
            robot=robot_config,
            optimizer_configs=trajopt_optimizer_configs,
            metrics_rollout=resolved_trajopt_metrics,
            transition_model=trajopt_transition_model,
            device_cfg=device_cfg,
            num_seeds=num_trajopt_seeds,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            use_cuda_graph=use_cuda_graph,
            random_seed=random_seed,
            optimizer_collision_activation_distance=activation_distance,
            store_debug=store_debug,
            self_collision_check=self_collision_check,
            transition_model_config_instance_type=transition_model_config_instance_type,
            cost_manager_config_instance_type=cost_manager_config_instance_type,
            max_batch_size=max_batch_size,
            multi_env=multi_env,
            max_goalset=max_goalset,
            interpolation_dt=interpolation_dt,
            interpolation_buffer_size=interpolation_buffer_size,
            enable_timeopt=enable_timeopt,
            num_knots=num_knots,
            enable_inverse_dynamics=enable_inverse_dynamics,
        )

        resolved_scene = _resolve_scene_model(
            scene_model, multi_env=multi_env, max_batch_size=max_batch_size
        )
        scene_collision_cfg = None
        if resolved_scene is not None:
            scene_collision_cfg = SceneCollisionCfg(
                device_cfg=device_cfg,
                scene_model=resolved_scene,
                num_envs=num_envs,
                cache=collision_cache_value,
            )
        elif collision_cache_value is not None or multi_env:
            scene_collision_cfg = SceneCollisionCfg(
                device_cfg=device_cfg,
                scene_model=None,
                num_envs=num_envs,
                cache=collision_cache_value,
            )

        prm_graph_planner_config = None
        rrt_graph_planner_config = None
        if algorithm == "prm":
            prm_graph_planner_config = create_prm_graph_planner_config(
                robot_config=robot_config,
                graph_planner_config=graph_planner_config,
                resources_config=graph_planner_resources_config,
                rollout=graph_planner_rollout,
                transition_model=graph_planner_transition_model,
                device_cfg=device_cfg,
                use_cuda_graph_for_rollout=use_cuda_graph,
                self_collision_check=self_collision_check,
                enable_inverse_dynamics=enable_inverse_dynamics,
            )
        else:
            rrt_graph_planner_config = create_rrt_graph_planner_config(
                robot_config=robot_config,
                planner=rrt_planner_obj,
                resources_config=graph_planner_resources_config,
                rollout=graph_planner_rollout,
                transition_model=graph_planner_transition_model,
                device_cfg=device_cfg,
                use_cuda_graph_for_rollout=use_cuda_graph,
                self_collision_check=self_collision_check,
                enable_inverse_dynamics=enable_inverse_dynamics,
            )

        return MotionPlannerCfg(
            ik_solver_config=ik_solver_config,
            trajopt_solver_config=trajopt_solver_config,
            prm_graph_planner_config=prm_graph_planner_config,
            scene_collision_cfg=scene_collision_cfg,
            device_cfg=device_cfg,
            graph_planner_algorithm=algorithm,
            rrt_graph_planner_config=rrt_graph_planner_config,
            fit_graph_seed_to_bspline=fit_graph_seed_to_bspline,
            always_run_trajopt=always_run_trajopt,
            run_trajopt_on_graph_seed=run_trajopt_on_graph_seed,
            enable_trajopt=enable_trajopt,
        )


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

MOTION_PLANNER_FIELD_MAP: Dict[str, Dict[str, Any]] = {
    "ik_solver_config": {
        "rust_target": "curobo_motion::MotionPlannerConfig.trajopt (IKSolverCfg)",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "trajopt_solver_config": {
        "rust_target": "curobo_motion::MotionPlannerConfig.trajopt",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "prm_graph_planner_config": {
        "rust_target": "curobo_graph::GraphPlannerConfig",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "scene_collision_cfg": {
        "rust_target": "curobo_collision::Scene::from_config",
        "status": "RUST_MISSING",
    },
    "device_cfg": {
        "rust_target": "curobo_types::DeviceCfg",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "graph_planner_algorithm": {
        "rust_target": "curobo_motion::MotionPlannerConfig.graph_planner_algorithm",
        "status": "RUST_MISSING",
    },
    "rrt_graph_planner_config": {
        "rust_target": "curobo_graph::GraphPlannerConfig",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "fit_graph_seed_to_bspline": {
        "rust_target": "curobo_motion::MotionPlannerConfig.fit_graph_seed_to_bspline",
        "status": "RUST_MISSING",
    },
    "always_run_trajopt": {
        "rust_target": "curobo_motion::MotionPlannerConfig.always_run_trajopt",
        "status": "RUST_MISSING",
    },
    "run_trajopt_on_graph_seed": {
        "rust_target": "curobo_motion::MotionPlannerConfig.run_trajopt_on_graph_seed",
        "status": "RUST_MISSING",
    },
    "enable_trajopt": {
        "rust_target": "curobo_motion::MotionPlannerConfig.enable_trajopt",
        "status": "RUST_MISSING",
    },
}

MOTION_PLANNER_CREATE_PARAM_MAP: Dict[str, Dict[str, Any]] = {
    "robot": {
        "rust_target": "curobo_model::KinematicsModel::from_robot_file",
        "status": "BOUND_TESTED",
    },
    "ik_optimizer_configs": {
        "rust_target": "curobo_solver::IkSolverCfg.optimizer_configs",
        "status": "RUST_MISSING",
    },
    "ik_transition_model": {
        "rust_target": "curobo_model::TaskCfg.transition_model_cfg",
        "status": "BOUND_TESTED",
    },
    "metrics_rollout": {
        "rust_target": "curobo_model::TaskCfg.rollout",
        "status": "BOUND_TESTED",
    },
    "trajopt_optimizer_configs": {
        "rust_target": "curobo_solver::TrajOptConfig.optimizer_configs",
        "status": "RUST_MISSING",
    },
    "trajopt_transition_model": {
        "rust_target": "curobo_model::TaskCfg.transition_model_cfg",
        "status": "BOUND_TESTED",
    },
    "graph_planner_config": {
        "rust_target": "curobo_model::TaskCfg.graph_planner",
        "status": "BOUND_TESTED",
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
    "scene_model": {
        "rust_target": "curobo_collision::Scene::from_config",
        "status": "RUST_MISSING",
    },
    "collision_cache": {
        "rust_target": "curobo_collision::SceneCapacity",
        "status": "BOUND_TESTED",
    },
    "self_collision_check": {
        "rust_target": "curobo_solver::IkSolverCfg.self_collision_check",
        "status": "BOUND_TESTED",
    },
    "device_cfg": {
        "rust_target": "curobo_types::DeviceCfg",
        "status": "BOUND_TESTED",
    },
    "num_ik_seeds": {
        "rust_target": "curobo_solver::IkSolverCfg.num_seeds",
        "status": "BOUND_TESTED",
    },
    "num_trajopt_seeds": {
        "rust_target": "curobo_solver::TrajOptConfig.num_seeds",
        "status": "RUST_MISSING",
    },
    "position_tolerance": {
        "rust_target": "curobo_solver::IkSolverCfg.position_tolerance",
        "status": "BOUND_TESTED",
    },
    "orientation_tolerance": {
        "rust_target": "curobo_solver::IkSolverCfg.orientation_tolerance",
        "status": "BOUND_TESTED",
    },
    "use_cuda_graph": {
        "rust_target": "curobo_motion::MotionPlannerConfig.use_cuda_graph",
        "status": "RUST_MISSING",
    },
    "random_seed": {
        "rust_target": "curobo_solver::IkSolverCfg.random_seed",
        "status": "BOUND_TESTED",
    },
    "optimizer_collision_activation_distance": {
        "rust_target": "curobo_solver::IkSolverCfg.collision_activation_distance",
        "status": "BOUND_TESTED",
    },
    "store_debug": _UNSUPPORTED_STORE_DEBUG,
    "transition_model_config_instance_type": _UNSUPPORTED_CUSTOM_TRANSITION,
    "cost_manager_config_instance_type": _UNSUPPORTED_CUSTOM_COST,
    "max_batch_size": {
        "rust_target": "curobo_solver::IkSolverCfg.max_batch_size",
        "status": "BOUND_TESTED",
    },
    "multi_env": {
        "rust_target": "curobo_motion::MotionPlannerConfig.multi_env",
        "status": "RUST_MISSING",
    },
    "max_goalset": {
        "rust_target": "curobo_solver::IkSolverCfg.max_goalset",
        "status": "BOUND_TESTED",
    },
    "interpolation_dt": {
        "rust_target": "curobo_solver::TrajOptConfig.max_dt",
        "status": "BOUND_TESTED",
    },
    "interpolation_buffer_size": {
        "rust_target": "curobo_solver::TrajOptConfig.interpolation_buffer_size",
        "status": "RUST_MISSING",
    },
    "ik_position_rank_weight": {
        "rust_target": "curobo_solver::IkSolverCfg.position_rank_weight",
        "status": "BOUND_TESTED",
    },
    "ik_orientation_rank_weight": {
        "rust_target": "curobo_solver::IkSolverCfg.orientation_rank_weight",
        "status": "BOUND_TESTED",
    },
    "ik_cspace_rank_weight": {
        "rust_target": "curobo_solver::IkSolverCfg.cspace_rank_weight",
        "status": "BOUND_TESTED",
    },
    "graph_planner_algorithm": {
        "rust_target": "curobo_motion::MotionPlannerConfig.graph_planner_algorithm",
        "status": "RUST_MISSING",
    },
    "rrt_planner_config": {
        "rust_target": "curobo_graph::GraphPlannerConfig",
        "status": "BOUND_TESTED",
    },
    "fit_graph_seed_to_bspline": {
        "rust_target": "curobo_motion::MotionPlannerConfig.fit_graph_seed_to_bspline",
        "status": "RUST_MISSING",
    },
    "always_run_trajopt": {
        "rust_target": "curobo_motion::MotionPlannerConfig.always_run_trajopt",
        "status": "RUST_MISSING",
    },
    "run_trajopt_on_graph_seed": {
        "rust_target": "curobo_motion::MotionPlannerConfig.run_trajopt_on_graph_seed",
        "status": "RUST_MISSING",
    },
    "enable_trajopt": {
        "rust_target": "curobo_motion::MotionPlannerConfig.enable_trajopt",
        "status": "RUST_MISSING",
    },
    "ik_metrics_rollout": {
        "rust_target": "curobo_model::TaskCfg.rollout",
        "status": "BOUND_TESTED",
    },
    "trajopt_metrics_rollout": {
        "rust_target": "curobo_model::TaskCfg.rollout",
        "status": "BOUND_TESTED",
    },
    "enable_timeopt": {
        "rust_target": "curobo_solver::TrajOptConfig.enable_timeopt",
        "status": "RUST_MISSING",
    },
    "num_knots": {
        "rust_target": "curobo_model::TransitionModelCfg.n_knots",
        "status": "BOUND_TESTED",
    },
    "enable_inverse_dynamics": {
        "rust_target": "curobo_solver::TrajOptConfig.enable_inverse_dynamics",
        "status": "RUST_MISSING",
    },
}

MOTION_PLANNER_MEMBER_MAP: Dict[str, Dict[str, Any]] = {
    "spline_layout": {
        "rust_target": "curobo_model::TransitionModelCfg.spline_layout",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "num_knots": {
        "rust_target": "curobo_model::TransitionModelCfg.n_knots",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "native_horizon": {
        "rust_target": "curobo_model::TransitionModelCfg.native_horizon",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "create": {
        "rust_target": "curobo_motion::MotionPlannerConfig",
        "status": "RUST_CAPABLE_UNBOUND",
    },
}
