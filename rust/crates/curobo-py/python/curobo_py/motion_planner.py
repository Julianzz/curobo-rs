# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Motion planner configuration, facade, and result types for curobo_py.

The module provides ``MotionPlannerCfg`` and its factory, the reusable
``MotionPlanner`` facade over the Rust composed planner, and
``GraspPlanResult``. It never constructs a solver during ``create`` and does
not require torch.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple, Type, Union

import numpy as np

from . import _native
from ._compat import as_numpy
from ._configs import SceneCollisionCfg
from ._errors import not_implemented_error, runtime_error, value_error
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
    _relative_criteria_payload,
    _resolve_named_config,
    _tool_pose_criteria_payload,
    _validate_instance_type,
    _validate_store_debug,
    _vector_payload,
    _velocity_limit_payload,
    validate_collision_cache,
)
from .kinematics import (
    Kinematics,
    RobotCfg,
    _bool,
    _finite_float,
    _integer,
    resolve_robot_config,
)
from .trajectory_optimizer import (
    TrajOptSolverCfg,
    TrajOptSolverResult,
    _goal_arrays,
    _state_position_and_names,
    _trajopt_native_parameters,
    _trajopt_robot_config_json,
    scene_capacity_counts,
)
from .types import (
    DeviceCfg,
    GoalToolPose,
    JointState,
    Pose,
    ToolPoseCriteria,
    ToolRelativeTransformCriteria,
    ToolVelocityLimitCriteria,
)

__all__ = ["MotionPlanner", "MotionPlannerCfg", "GraspPlanResult"]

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


@dataclass(frozen=True)
class GraphCallTelemetry:
    """Sanitized scalar telemetry emitted by one graph-planner invocation."""

    solve_time: float
    success: bool
    wall_time: Optional[float] = None
    growth_steps: Optional[int] = None
    budget_exhausted: Optional[bool] = None
    used_failure_extension: Optional[bool] = None
    component_times: Optional[Mapping[str, float]] = None
    shortcut_stats: Optional[Mapping[str, int]] = None
    projection_stats: Optional[Mapping[str, Union[bool, int, float]]] = None

    def __post_init__(self) -> None:
        """Freeze nested telemetry mappings as defensive copies."""
        for name in ("component_times", "shortcut_stats", "projection_stats"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, MappingProxyType(dict(value)))

    @classmethod
    def from_native(cls, record: Dict[str, Any]) -> "GraphCallTelemetry":
        """Build one immutable record from a native telemetry mapping."""
        return cls(
            solve_time=float(record.get("solve_time", 0.0)),
            success=bool(record.get("success", False)),
            wall_time=(
                None if record.get("wall_time") is None else float(record["wall_time"])
            ),
            growth_steps=(
                None
                if record.get("growth_steps") is None
                else int(record["growth_steps"])
            ),
            budget_exhausted=(
                None
                if record.get("budget_exhausted") is None
                else bool(record["budget_exhausted"])
            ),
            used_failure_extension=(
                None
                if record.get("used_failure_extension") is None
                else bool(record["used_failure_extension"])
            ),
            component_times=record.get("component_times"),
            shortcut_stats=record.get("shortcut_stats"),
            projection_stats=record.get("projection_stats"),
        )


@dataclass
class GraspPlanResult:
    """Result of a grasp planning operation."""

    success: Optional[Any] = None
    approach_success: Optional[Any] = None
    grasp_success: Optional[Any] = None
    lift_success: Optional[Any] = None
    approach_trajectory: Optional[Any] = None
    approach_trajectory_dt: Optional[Any] = None
    approach_interpolated_trajectory: Optional[Any] = None
    grasp_trajectory: Optional[Any] = None
    grasp_trajectory_dt: Optional[Any] = None
    grasp_interpolated_trajectory: Optional[Any] = None
    lift_trajectory: Optional[Any] = None
    lift_trajectory_dt: Optional[Any] = None
    lift_interpolated_trajectory: Optional[Any] = None
    approach_interpolated_last_tstep: Optional[Any] = None
    grasp_interpolated_last_tstep: Optional[Any] = None
    lift_interpolated_last_tstep: Optional[Any] = None
    status: Optional[str] = None
    planning_time: float = 0.0
    goalset_index: Optional[Any] = None
    goalset_result: Optional[Any] = None
    approach_spline: Optional[Any] = None
    grasp_spline: Optional[Any] = None
    lift_spline: Optional[Any] = None
    _approach_attempted: bool = False
    _grasp_attempted: bool = False
    _lift_attempted: bool = False

    def _phase_trajectory(self, phase: str) -> Optional[Any]:
        # The stage-1 Rust planner returns dense trajectories, not spline
        # handles; spline slots stay None unless populated by a caller.
        return getattr(self, phase + "_spline")

    def get_approach_trajectory(self) -> Optional[Any]:
        """Return the retained approach spline, or None when not available."""
        return self._phase_trajectory("approach")

    def get_grasp_trajectory(self) -> Optional[Any]:
        """Return the retained grasp spline, or None when not available."""
        return self._phase_trajectory("grasp")

    def get_lift_trajectory(self) -> Optional[Any]:
        """Return the retained lift spline, or None when not available."""
        return self._phase_trajectory("lift")

    def _phase_interpolated_plan(self, phase: str) -> Optional[JointState]:
        trajectory = getattr(self, phase + "_interpolated_trajectory")
        if trajectory is None:
            return None
        last_tstep = getattr(self, phase + "_interpolated_last_tstep")
        if last_tstep is None:
            return trajectory
        last = np.asarray(last_tstep)
        if last.ndim >= 1 and last.shape[0] > 1:
            raise value_error(
                f"GraspPlanResult.get_{phase}_interpolated_plan",
                "only single result is supported",
            )
        end = int(last.reshape(-1)[0]) if last.size else 0
        position = np.asarray(trajectory.position)
        if position.ndim < 2:
            raise value_error(
                f"GraspPlanResult.get_{phase}_interpolated_plan",
                "interpolated_trajectory has no horizon",
            )
        steps = position.shape[-2]
        if end <= 0:
            return None
        if end > steps:
            raise value_error(
                f"GraspPlanResult.get_{phase}_interpolated_plan",
                f"interpolated_last_tstep {end} exceeds trajectory steps {steps}",
            )
        kwargs: Dict[str, Any] = {
            "position": position[..., :end, :].copy(),
            "joint_names": trajectory.joint_names,
            "device_cfg": trajectory.device_cfg,
        }
        for name in ("velocity", "acceleration", "jerk"):
            value = getattr(trajectory, name, None)
            if value is not None:
                kwargs[name] = np.asarray(value)[..., :end, :].copy()
        if trajectory.dt is not None:
            kwargs["dt"] = np.asarray(trajectory.dt).copy()
        return JointState(**kwargs)

    def get_approach_interpolated_plan(self) -> Optional[JointState]:
        """Return the trimmed dense approach plan, or None when unavailable."""
        return self._phase_interpolated_plan("approach")

    def get_grasp_interpolated_plan(self) -> Optional[JointState]:
        """Return the trimmed dense grasp plan, or None when unavailable."""
        return self._phase_interpolated_plan("grasp")

    def get_lift_interpolated_plan(self) -> Optional[JointState]:
        """Return the trimmed dense lift plan, or None when unavailable."""
        return self._phase_interpolated_plan("lift")


def _initial_planner_scene(config: MotionPlannerCfg) -> Any:
    scene_cfg = config.scene_collision_cfg
    if scene_cfg is None:
        return None
    scene_model = scene_cfg.scene_model
    if scene_model is None:
        return None
    if isinstance(scene_model, list):
        raise not_implemented_error(
            "MotionPlanner.scene_model",
            "[RUST_BLOCKED_ALGORITHM] scene lists are not supported by the single "
            "MotionPlanner; use BatchMotionPlanner for multi-environment scenes",
        )
    if isinstance(scene_model, dict):
        from .scene import Scene

        return Scene.create(copy.deepcopy(scene_model))
    return scene_model


def _planner_graph_parameters(config: MotionPlannerCfg) -> Dict[str, Any]:
    algorithm = _resolve_graph_planner_algorithm(config.graph_planner_algorithm)
    if algorithm == "rrt":
        rrt = config.rrt_graph_planner_config
        if rrt is None:
            raise value_error(
                "MotionPlanner.collect_graph_parameters",
                "graph_planner_algorithm='rrt' requires rrt_graph_planner_config",
            )
        planner_cfg = rrt.planner_config
        resources = rrt.resources_config
        return {
            "samples_per_iteration": int(planner_cfg.samples_per_iteration),
            "max_iterations": int(planner_cfg.max_iterations),
            "max_nodes_per_tree": int(planner_cfg.max_nodes_per_tree),
            "cspace_resolution": float(planner_cfg.cspace_resolution),
            "fixed_steer_steps": int(planner_cfg.fixed_steer_steps),
            "sampler_seed": int(resources.sampler_seed),
        }
    prm = config.prm_graph_planner_config
    if prm is None:
        raise value_error(
            "MotionPlanner.collect_graph_parameters",
            "graph_planner_algorithm='prm' requires prm_graph_planner_config",
        )
    resources = prm.resources_config
    return {
        "samples_per_iteration": int(prm.new_nodes_per_iteration),
        "max_iterations": int(prm.max_path_finding_iterations),
        "max_nodes_per_tree": int(prm.max_nodes),
        "cspace_resolution": 0.1,
        "fixed_steer_steps": 4,
        "sampler_seed": int(resources.sampler_seed),
    }


def _validate_pose_tolerance_value(value: Any, context: str) -> Tuple[float, float]:
    if isinstance(value, (str, bytes)):
        raise value_error(context, "tolerance must contain position meters and orientation radians")
    try:
        values = list(value)
    except TypeError as error:
        raise value_error(
            context, "tolerance must contain position meters and orientation radians"
        ) from error
    if len(values) != 2:
        raise value_error(context, "tolerance must contain position meters and orientation radians")
    try:
        position = float(values[0])
        orientation = float(values[1])
    except (TypeError, ValueError) as error:
        raise value_error(context, f"tolerance values must be numeric, got {value!r}") from error
    if not math.isfinite(position) or position <= 0.0:
        raise value_error(context, "position tolerance must be finite and positive")
    if not math.isfinite(orientation) or not 0.0 < orientation <= math.pi:
        raise value_error(context, "orientation tolerance must be finite and in (0, pi]")
    return position, orientation


def _grasp_axis_vector(axis: str, context: str) -> List[float]:
    if axis == "x":
        return [1.0, 0.0, 0.0]
    if axis == "y":
        return [0.0, 1.0, 0.0]
    if axis == "z":
        return [0.0, 0.0, 1.0]
    raise value_error(context, f"Invalid axis: {axis}, must be 'x', 'y', or 'z'")


class _SceneCollisionView:
    """Read-only view of the planner's scene collision state."""

    def __init__(self, planner: "MotionPlanner", scene_model: Any = None) -> None:
        self._planner = planner
        self._scene_model = scene_model

    @property
    def scene_model(self) -> Any:
        return self._scene_model

    def clear_cache(self) -> None:
        self._planner.clear_scene_cache()
        self._scene_model = None

    def load_collision_model(self, scene_cfg: Any) -> None:
        self._planner.update_world(scene_cfg)
        self._scene_model = scene_cfg

    def update_obstacle_pose(self, name: str, pose: Any) -> None:
        raise not_implemented_error(
            "MotionPlanner.scene_collision_checker.update_obstacle_pose",
            "[RUST_BLOCKED_ALGORITHM] per-obstacle pose updates are not supported in "
            "stage 1; call update_world with an updated SceneCfg",
        )


class _PlannerSolverView:
    """Read-only view of the single solver owned by a MotionPlanner."""

    def __init__(self, planner: "MotionPlanner") -> None:
        self._planner = planner

    @property
    def joint_names(self) -> List[str]:
        return self._planner.joint_names

    @property
    def tool_frames(self) -> List[str]:
        return self._planner.tool_frames

    @property
    def action_dim(self) -> int:
        return self._planner.action_dim

    @property
    def kinematics(self) -> Kinematics:
        return self._planner.kinematics

    @property
    def default_joint_state(self) -> JointState:
        return self._planner.default_joint_state

    def reset_seed(self) -> None:
        self._planner.reset_seed()

    def reset_shape(self) -> None:
        return None

    def reset_cuda_graph(self) -> None:
        return None

    def destroy(self) -> None:
        self._planner.destroy()


class _PlannerGraphView:
    """View of the bounded graph planner built into a MotionPlanner."""

    def __init__(self, planner: "MotionPlanner") -> None:
        self._planner = planner

    @property
    def algorithm(self) -> str:
        return self._planner.config.graph_planner_algorithm

    def reset_buffer(self) -> None:
        self._planner.reset_seed()

    def reset_seed(self) -> None:
        self._planner.reset_seed()


class _AttachmentManagerView:
    """Accessor over the planner model's ``AttachmentManager``."""

    def __init__(self, planner: "MotionPlanner") -> None:
        self._planner = planner

    def _native_call(self, name: str, *args: Any) -> Any:
        self._planner._ensure_alive()
        return getattr(self._planner._native, name)(*args)

    def link_capacity(self, link: str) -> int:
        return int(self._native_call("attachment_link_capacity", link))

    def link_spheres(self, link: str) -> np.ndarray:
        return np.ascontiguousarray(
            self._native_call("attachment_link_spheres", link), dtype=np.float32
        )

    def nominal_spheres(self, link: str) -> np.ndarray:
        return np.ascontiguousarray(
            self._native_call("attachment_nominal_spheres", link), dtype=np.float32
        )

    def is_attached(self, link: str) -> bool:
        return bool(self._native_call("attachment_is_attached", link))

    @property
    def attached_link(self) -> Optional[str]:
        return self._native_call("attachment_attached_link")

    def link_inertial(self, link: str) -> Tuple[float, np.ndarray, np.ndarray]:
        mass, com, inertia = self._native_call("attachment_link_inertial", link)
        return (
            float(mass),
            np.ascontiguousarray(com, dtype=np.float32),
            np.ascontiguousarray(inertia, dtype=np.float32),
        )

    def attach(
        self,
        link_name: str,
        spheres: Any,
        object_in_link: Optional[Any] = None,
    ) -> int:
        array = np.ascontiguousarray(as_numpy(spheres, name="spheres"), dtype=np.float32)
        transform = None if object_in_link is None else list(object_in_link)
        return int(self._native_call("attachment_attach", link_name, array, transform))

    def detach(self, link_name: Optional[str] = None) -> Optional[str]:
        return self._native_call("attachment_detach", link_name)

    def attach_payload_inertial(
        self,
        link_name: str,
        mass: float,
        com: Any,
        inertia: Any,
        object_in_link: Optional[Any] = None,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        com_values = _vector_payload(com, "AttachmentManager.attach_payload_inertial.com", 3)
        inertia_values = _vector_payload(
            inertia, "AttachmentManager.attach_payload_inertial.inertia", 6
        )
        transform = None if object_in_link is None else list(object_in_link)
        result_mass, result_com, result_inertia = self._native_call(
            "attachment_attach_payload_inertial",
            link_name,
            _finite_float(mass, "AttachmentManager.attach_payload_inertial.mass", nonnegative=True),
            com_values,
            inertia_values,
            transform,
        )
        return (
            float(result_mass),
            np.ascontiguousarray(result_com, dtype=np.float32),
            np.ascontiguousarray(result_inertia, dtype=np.float32),
        )

    def attach_from_scene(self, *args: Any, **kwargs: Any) -> None:
        raise not_implemented_error(
            "AttachmentManager.attach_from_scene",
            "[RUST_BLOCKED_ALGORITHM] scene-backed sphere fitting is not wired to the "
            "single native scene in stage 1; fit spheres and call attach(...) instead",
        )


class MotionPlanner:
    """Single-problem motion planner over the Rust composed planner."""

    def __init__(self, config: MotionPlannerCfg) -> None:
        if not isinstance(config, MotionPlannerCfg):
            raise value_error(
                "MotionPlanner.config",
                f"expected a MotionPlannerCfg, got {type(config).__name__}",
            )
        _resolve_graph_planner_algorithm(config.graph_planner_algorithm)
        if config.ik_solver_config.multi_env or config.trajopt_solver_config.multi_env:
            raise not_implemented_error(
                "MotionPlanner.multi_env",
                "[RUST_BLOCKED_ALGORITHM] multi_env planners are not supported by the "
                "single MotionPlanner; use BatchMotionPlanner",
            )
        self._destroyed = True
        self.config = config
        self.device_cfg = config.device_cfg
        self._kinematics: Optional[Kinematics] = None
        scene = _initial_planner_scene(config)
        self.scene_collision_checker = _SceneCollisionView(self, scene)
        self.ik_solver = _PlannerSolverView(self)
        self.trajopt_solver = _PlannerSolverView(self)
        self.graph_planner = _PlannerGraphView(self)
        self.graph_seed_fitter = None
        robot_json = _trajopt_robot_config_json(config.trajopt_solver_config)
        (
            trajectory_steps,
            knot_dt,
            max_dt,
            initial_max_iters,
            finetune_max_iters,
            outer_iterations,
            collision_margin,
        ) = _trajopt_native_parameters(config.trajopt_solver_config)
        graph = _planner_graph_parameters(config)
        layout = config.trajopt_solver_config.spline_layout
        self._native = _native.NativeMotionPlanner(
            robot_json,
            int(trajectory_steps),
            float(knot_dt),
            float(max_dt),
            int(initial_max_iters),
            int(finetune_max_iters),
            int(outer_iterations),
            float(collision_margin),
            2,
            1,
            int(graph["samples_per_iteration"]),
            int(graph["max_iterations"]),
            int(graph["max_nodes_per_tree"]),
            float(graph["cspace_resolution"]),
            int(graph["fixed_steer_steps"]),
            int(graph["sampler_seed"]),
            8,
            int(config.trajopt_solver_config.num_seeds),
            int(layout.native_horizon),
            int(layout.padding),
            *scene_capacity_counts(config.trajopt_solver_config),
        )
        self._destroyed = False
        self._attachment_manager = _AttachmentManagerView(self)
        if scene is not None:
            self.update_world(scene)

    def _ensure_alive(self) -> None:
        if self._destroyed:
            raise runtime_error("MotionPlanner", "native handle has been destroyed")

    def _get_kinematics(self) -> Kinematics:
        if self._kinematics is None:
            self._kinematics = Kinematics(
                self.config.trajopt_solver_config.robot_config.kinematics
            )
        return self._kinematics

    def _telemetry_snapshot(self) -> Dict[str, Any]:
        self._ensure_alive()
        return dict(self._native.telemetry())

    @property
    def last_graph_time(self) -> float:
        """Wall time accumulated by graph-planner calls in the last plan request."""
        return float(self._telemetry_snapshot()["last_graph_time"])

    @property
    def last_graph_calls(self) -> int:
        """Number of graph-planner invocations made by the last plan request."""
        return int(self._telemetry_snapshot()["last_graph_calls"])

    @property
    def last_graph_success(self) -> bool:
        """Whether any graph-planner invocation in the last plan request found a path."""
        return bool(self._telemetry_snapshot()["last_graph_success"])

    @property
    def last_graph_call_telemetry(self) -> List[GraphCallTelemetry]:
        """Return one immutable telemetry record per graph-planner invocation."""
        records = self._telemetry_snapshot()["last_graph_call_telemetry"]
        return [GraphCallTelemetry.from_native(record) for record in records]

    @property
    def last_planning_attempts(self) -> int:
        """Number of outer planning attempts executed by the last plan request."""
        return int(self._telemetry_snapshot()["last_planning_attempts"])

    @property
    def native_horizon(self) -> int:
        """Number of native trajectory states for this planner's fixed spline."""
        self._ensure_alive()
        return int(self.config.native_horizon)

    @property
    def attachment_manager(self) -> _AttachmentManagerView:
        """Attachment manager for attaching/detaching obstacles to robot links."""
        self._ensure_alive()
        return self._attachment_manager

    @property
    def joint_names(self) -> List[str]:
        self._ensure_alive()
        return list(self._native.joint_names)

    @property
    def action_dim(self) -> int:
        self._ensure_alive()
        return int(self._native.dof)

    @property
    def tool_frames(self) -> List[str]:
        self._ensure_alive()
        return list(self._native.tool_frames)

    @property
    def default_joint_state(self) -> JointState:
        self._ensure_alive()
        return JointState.from_position(
            np.ascontiguousarray(
                self._get_kinematics().default_joint_position, dtype=np.float32
            ),
            joint_names=self.joint_names,
        )

    @property
    def kinematics(self) -> Kinematics:
        self._ensure_alive()
        return self._get_kinematics()

    def compute_kinematics(self, state: JointState) -> Any:
        self._ensure_alive()
        return self._get_kinematics().compute_kinematics(state)

    def warmup(
        self,
        enable_graph: bool = True,
        warmup_joint_index: int = 0,
        warmup_joint_delta: float = 0.2,
        num_warmup_iterations: int = 10,
        tool_relative_transform_target: Optional[Any] = None,
    ) -> bool:
        self._ensure_alive()
        enable_graph = _bool(enable_graph, "MotionPlanner.warmup.enable_graph")
        if tool_relative_transform_target is not None:
            raise not_implemented_error(
                "MotionPlanner.warmup.tool_relative_transform_target",
                "[RUST_BLOCKED_ALGORITHM] relative tool-transform targets are not "
                "implemented in the stage-1 Rust motion planner",
            )
        joint_index = _integer(
            warmup_joint_index, "MotionPlanner.warmup.warmup_joint_index", minimum=0
        )
        delta = _finite_float(
            warmup_joint_delta, "MotionPlanner.warmup.warmup_joint_delta"
        )
        iterations = _integer(
            num_warmup_iterations,
            "MotionPlanner.warmup.num_warmup_iterations",
            minimum=1,
        )
        if joint_index >= self.action_dim:
            raise value_error(
                "MotionPlanner.warmup.warmup_joint_index",
                f"joint index {joint_index} is outside [0, {self.action_dim})",
            )
        current_state = self.default_joint_state.clone().unsqueeze(0)
        start_positions, names = _state_position_and_names(
            current_state,
            self.joint_names,
            "MotionPlanner.warmup.current_state",
        )
        goal_positions = start_positions.copy()
        goal_positions[0, joint_index] += delta
        goal_state = JointState.from_position(goal_positions, joint_names=names)
        tool_poses = self.compute_kinematics(goal_state).tool_poses
        if tool_poses is None:
            raise value_error("MotionPlanner.warmup", "kinematics returned no tool poses")
        goal = tool_poses.as_goal()
        frames, position, quaternion = _goal_arrays(
            goal, self.tool_frames, "MotionPlanner.warmup.goal"
        )
        self._native.warmup(
            start_positions,
            names,
            frames,
            np.ascontiguousarray(position, dtype=np.float32),
            np.ascontiguousarray(quaternion, dtype=np.float32),
            iterations,
            enable_graph,
        )
        return True

    def prepare_pose_waypoints(
        self, waypoints: GoalToolPose, current_state: JointState
    ) -> GoalToolPose:
        self._ensure_alive()
        frames, position, quaternion = _goal_arrays(
            waypoints, self.tool_frames, "MotionPlanner.prepare_pose_waypoints.waypoints"
        )
        current_positions, _ = _state_position_and_names(
            current_state,
            self.joint_names,
            "MotionPlanner.prepare_pose_waypoints.current_state",
        )
        if position.shape[0] != 1 or current_positions.shape[0] != 1:
            raise value_error(
                "MotionPlanner.prepare_pose_waypoints",
                "single-problem waypoint preparation requires batch size 1",
            )
        raw = self._native.prepare_pose_waypoints(
            frames,
            np.ascontiguousarray(position, dtype=np.float32),
            np.ascontiguousarray(quaternion, dtype=np.float32),
            np.ascontiguousarray(current_positions, dtype=np.float32),
            self.joint_names,
        )
        return GoalToolPose(
            tool_frames=list(raw["tool_frames"]),
            position=np.ascontiguousarray(raw["position"], dtype=np.float32).reshape(
                tuple(raw["position_shape"])
            ),
            quaternion=np.ascontiguousarray(raw["quaternion"], dtype=np.float32).reshape(
                tuple(raw["quaternion_shape"])
            ),
        )

    def plan_pose_waypoints(
        self,
        waypoints: GoalToolPose,
        current_state: JointState,
        *,
        path_tolerance: Tuple[float, float],
        final_tolerance: Tuple[float, float],
        max_attempts: int = 20,
        finetune_attempts: int = 1,
        track_orientation: bool = True,
        outer_iterations: int = 4,
    ) -> Optional[TrajOptSolverResult]:
        self._ensure_alive()
        path = _validate_pose_tolerance_value(
            path_tolerance, "MotionPlanner.plan_pose_waypoints.path_tolerance"
        )
        final = _validate_pose_tolerance_value(
            final_tolerance, "MotionPlanner.plan_pose_waypoints.final_tolerance"
        )
        max_attempts = _integer(
            max_attempts, "MotionPlanner.plan_pose_waypoints.max_attempts", minimum=1
        )
        _validate_planning_tuning(finetune_attempts, outer_iterations, "MotionPlanner.plan_pose_waypoints")
        track_orientation = _bool(
            track_orientation, "MotionPlanner.plan_pose_waypoints.track_orientation"
        )
        frames, position, quaternion = _goal_arrays(
            waypoints, self.tool_frames, "MotionPlanner.plan_pose_waypoints.waypoints"
        )
        if position.shape[0] != 1:
            raise value_error(
                "MotionPlanner.plan_pose_waypoints",
                "single-problem waypoint planning requires batch size 1",
            )
        if position.shape[3] != 1:
            raise value_error(
                "MotionPlanner.plan_pose_waypoints", "waypoints require goalset size one"
            )
        horizon = int(position.shape[1])
        if not 1 <= horizon <= 256:
            raise value_error(
                "MotionPlanner.plan_pose_waypoints",
                "waypoints require 1 to 256 ordered targets",
            )
        intervals = int(self.native_horizon) - 2 * int(
            self.config.trajopt_solver_config.spline_layout.padding
        ) - 1
        if horizon > intervals:
            raise value_error(
                "MotionPlanner.plan_pose_waypoints",
                f"{horizon} waypoints exceed the {intervals} reference intervals of this "
                "spline; increase num_knots",
            )
        current_positions, _ = _state_position_and_names(
            current_state, self.joint_names, "MotionPlanner.plan_pose_waypoints.current_state"
        )
        if current_positions.shape[0] != 1:
            raise value_error(
                "MotionPlanner.plan_pose_waypoints",
                "single-problem waypoint planning requires batch size 1",
            )
        raw = self._native.plan_pose_waypoints(
            frames,
            np.ascontiguousarray(position, dtype=np.float32),
            np.ascontiguousarray(quaternion, dtype=np.float32),
            np.ascontiguousarray(current_positions, dtype=np.float32),
            self.joint_names,
            max_attempts,
            path,
            final,
            track_orientation,
        )
        if raw["status"] == "Unreachable":
            return None
        indices = np.asarray(
            self.config.trajopt_solver_config.spline_layout.waypoint_indices(horizon),
            dtype=np.int64,
        )
        return self._build_result(
            raw,
            method="pose",
            trajectory_source="waypoints",
            goal_pose=(
                np.ascontiguousarray(position[:, -1:, :, :, :], dtype=np.float32),
                np.ascontiguousarray(quaternion[:, -1:, :, :, :], dtype=np.float32),
            ),
            waypoint_indices=indices,
        )

    def plan_pose(
        self,
        goal_tool_poses: GoalToolPose,
        current_state: JointState,
        use_implicit_goal: bool = True,
        max_attempts: int = 20,
        enable_graph_attempt: int = 1,
        tool_relative_transform_target: Optional[Any] = None,
        finetune_attempts: int = 1,
        outer_iterations: int = 2,
    ) -> Optional[TrajOptSolverResult]:
        self._ensure_alive()
        _bool(use_implicit_goal, "MotionPlanner.plan_pose.use_implicit_goal")
        if tool_relative_transform_target is not None:
            raise not_implemented_error(
                "MotionPlanner.plan_pose.tool_relative_transform_target",
                "[RUST_BLOCKED_ALGORITHM] relative tool-transform targets are not "
                "implemented in the stage-1 Rust motion planner",
            )
        max_attempts = _integer(
            max_attempts, "MotionPlanner.plan_pose.max_attempts", minimum=1
        )
        enable_graph_attempt = _integer(
            enable_graph_attempt, "MotionPlanner.plan_pose.enable_graph_attempt", minimum=0
        )
        _validate_planning_tuning(finetune_attempts, outer_iterations, "MotionPlanner.plan_pose")
        frames, position, quaternion = _goal_arrays(
            goal_tool_poses, self.tool_frames, "MotionPlanner.plan_pose.goal_tool_poses"
        )
        if position.shape[0] != 1:
            raise value_error(
                "MotionPlanner.plan_pose",
                "single-problem pose planning requires batch size 1",
            )
        if position.shape[1] != 1:
            position = np.ascontiguousarray(position[:, -1:, :, :, :], dtype=np.float32)
            quaternion = np.ascontiguousarray(quaternion[:, -1:, :, :, :], dtype=np.float32)
        current_positions, _ = _state_position_and_names(
            current_state, self.joint_names, "MotionPlanner.plan_pose.current_state"
        )
        if current_positions.shape[0] != 1:
            raise value_error(
                "MotionPlanner.plan_pose",
                "single-problem pose planning requires batch size 1",
            )
        raw = self._native.plan_pose(
            frames,
            np.ascontiguousarray(position, dtype=np.float32),
            np.ascontiguousarray(quaternion, dtype=np.float32),
            np.ascontiguousarray(current_positions, dtype=np.float32),
            self.joint_names,
            max_attempts,
            enable_graph_attempt,
        )
        if raw["status"] == "Unreachable":
            return None
        return self._build_result(
            raw,
            method="pose",
            trajectory_source="trajopt",
            goal_pose=(position, quaternion),
        )

    def plan_cspace(
        self,
        goal_state: JointState,
        current_state: JointState,
        max_attempts: int = 20,
        enable_graph_attempt: int = 1,
        finetune_attempts: int = 1,
    ) -> Optional[TrajOptSolverResult]:
        self._ensure_alive()
        max_attempts = _integer(
            max_attempts, "MotionPlanner.plan_cspace.max_attempts", minimum=1
        )
        enable_graph_attempt = _integer(
            enable_graph_attempt, "MotionPlanner.plan_cspace.enable_graph_attempt", minimum=0
        )
        if isinstance(finetune_attempts, bool) or not isinstance(
            finetune_attempts, (int, np.integer)
        ):
            raise value_error(
                "MotionPlanner.plan_cspace.finetune_attempts",
                f"expected an integer, got {finetune_attempts!r}",
            )
        if int(finetune_attempts) < 0:
            raise value_error(
                "MotionPlanner.plan_cspace.finetune_attempts",
                "finetune_attempts must be nonnegative",
            )
        goal_positions, _ = _state_position_and_names(
            goal_state, self.joint_names, "MotionPlanner.plan_cspace.goal_state"
        )
        current_positions, _ = _state_position_and_names(
            current_state, self.joint_names, "MotionPlanner.plan_cspace.current_state"
        )
        if goal_positions.shape[0] != 1 or current_positions.shape[0] != 1:
            raise value_error(
                "MotionPlanner.plan_cspace",
                "single-problem joint-space planning requires batch size 1",
            )
        raw = self._native.plan_cspace(
            np.ascontiguousarray(goal_positions, dtype=np.float32),
            np.ascontiguousarray(current_positions, dtype=np.float32),
            self.joint_names,
            self.joint_names,
            max_attempts,
            enable_graph_attempt,
        )
        return self._build_result(
            raw,
            method="cspace",
            trajectory_source="trajopt",
            goal_state_positions=goal_positions,
        )

    def plan_grasp(
        self,
        grasp_poses: GoalToolPose,
        current_state: JointState,
        grasp_approach_axis: str = "z",
        grasp_approach_offset: float = -0.15,
        grasp_approach_in_tool_frame: bool = True,
        grasp_lift_axis: str = "z",
        grasp_lift_offset: float = -0.15,
        grasp_lift_in_tool_frame: bool = True,
        plan_approach_to_grasp: bool = True,
        plan_grasp_to_lift: bool = True,
        disable_collision_links: Optional[List[str]] = None,
        use_trajopt_for_goalset_selection: bool = False,
        use_double_pass_trajopt_for_constrained_phases: bool = False,
        *,
        grasp_path_tolerance: Tuple[float, float] = (0.02, math.radians(10.0)),
        lift_path_tolerance: Tuple[float, float] = (0.02, math.radians(10.0)),
    ) -> GraspPlanResult:
        self._ensure_alive()
        started = time.perf_counter()
        approach_axis = _grasp_axis_vector(
            grasp_approach_axis, "MotionPlanner.plan_grasp.grasp_approach_axis"
        )
        lift_axis = _grasp_axis_vector(
            grasp_lift_axis, "MotionPlanner.plan_grasp.grasp_lift_axis"
        )
        approach_offset_value = _finite_float(
            grasp_approach_offset, "MotionPlanner.plan_grasp.grasp_approach_offset"
        )
        lift_offset_value = _finite_float(
            grasp_lift_offset, "MotionPlanner.plan_grasp.grasp_lift_offset"
        )
        grasp_approach_in_tool_frame = _bool(
            grasp_approach_in_tool_frame,
            "MotionPlanner.plan_grasp.grasp_approach_in_tool_frame",
        )
        grasp_lift_in_tool_frame = _bool(
            grasp_lift_in_tool_frame,
            "MotionPlanner.plan_grasp.grasp_lift_in_tool_frame",
        )
        plan_approach_to_grasp = _bool(
            plan_approach_to_grasp,
            "MotionPlanner.plan_grasp.plan_approach_to_grasp",
        )
        plan_grasp_to_lift = _bool(
            plan_grasp_to_lift, "MotionPlanner.plan_grasp.plan_grasp_to_lift"
        )
        use_trajopt_for_goalset_selection = _bool(
            use_trajopt_for_goalset_selection,
            "MotionPlanner.plan_grasp.use_trajopt_for_goalset_selection",
        )
        use_double_pass = _bool(
            use_double_pass_trajopt_for_constrained_phases,
            "MotionPlanner.plan_grasp.use_double_pass_trajopt_for_constrained_phases",
        )
        grasp_tolerance = _validate_pose_tolerance_value(
            grasp_path_tolerance, "MotionPlanner.plan_grasp.grasp_path_tolerance"
        )
        lift_tolerance = _validate_pose_tolerance_value(
            lift_path_tolerance, "MotionPlanner.plan_grasp.lift_path_tolerance"
        )
        frames, position, quaternion = _goal_arrays(
            grasp_poses, self.tool_frames, "MotionPlanner.plan_grasp.grasp_poses"
        )
        if position.shape[0] != 1:
            raise value_error(
                "MotionPlanner.plan_grasp",
                "single-problem grasp planning requires batch size 1",
            )
        horizon = int(position.shape[1])
        if horizon != 1:
            raise value_error(
                "MotionPlanner.plan_grasp",
                f"grasp_poses require horizon 1, got {horizon}",
            )
        goalset_size = int(position.shape[3])
        if goalset_size > int(self.config.trajopt_solver_config.max_goalset):
            raise value_error(
                "MotionPlanner.plan_grasp",
                f"num_goalset={goalset_size} exceeds "
                f"config.max_goalset={self.config.trajopt_solver_config.max_goalset}",
            )
        current_positions, _ = _state_position_and_names(
            current_state, self.joint_names, "MotionPlanner.plan_grasp.current_state"
        )
        if current_positions.shape[0] != 1:
            raise value_error(
                "MotionPlanner.plan_grasp",
                "single-problem grasp planning requires batch size 1",
            )
        if disable_collision_links is None:
            kinematics_config = getattr(
                self.config.trajopt_solver_config.robot_config.kinematics,
                "kinematics_config",
                None,
            )
            default_links = getattr(
                kinematics_config, "grasp_contact_link_names", None
            )
            disabled_links = [] if default_links is None else list(default_links)
        else:
            if not isinstance(disable_collision_links, (list, tuple)):
                raise value_error(
                    "MotionPlanner.plan_grasp.disable_collision_links",
                    f"expected a list of link names, got {type(disable_collision_links).__name__}",
                )
            disabled_links = list(disable_collision_links)
            for link in disabled_links:
                if not isinstance(link, str) or not link:
                    raise value_error(
                        "MotionPlanner.plan_grasp.disable_collision_links",
                        f"link names must be non-empty strings, got {link!r}",
                    )
        result = GraspPlanResult()
        result.success = np.zeros((1, 1), dtype=bool)
        result.approach_success = np.zeros((1, 1), dtype=bool)
        result.grasp_success = np.zeros((1, 1), dtype=bool)
        result.lift_success = np.zeros((1, 1), dtype=bool)

        def finish() -> GraspPlanResult:
            result.planning_time = time.perf_counter() - started
            return result

        try:
            if disabled_links:
                self.disable_link_collision(disabled_links)
            selected = self._select_grasp_goalset(
                frames, position, quaternion, current_positions
            )
            goalset_result = self._goalset_result(selected)
            result.goalset_result = goalset_result
            if not bool(selected["success"]):
                result.status = "No grasp in goal set was reachable."
                return finish()
            goal_index = int(selected["goalset_index"])
            result.goalset_index = np.asarray([goal_index], dtype=np.int64)
            grasp_poses_dict: Dict[str, Pose] = {}
            for link_index, frame in enumerate(frames):
                pose_position = position[0, 0, link_index, goal_index, :]
                pose_quaternion = quaternion[0, 0, link_index, goal_index, :]
                grasp_poses_dict[frame] = Pose(
                    position=np.ascontiguousarray(pose_position, dtype=np.float32),
                    quaternion=np.ascontiguousarray(pose_quaternion, dtype=np.float32),
                )
            approach_offset_pose = Pose.from_list(
                [approach_offset_value * value for value in approach_axis]
                + [1.0, 0.0, 0.0, 0.0]
            )
            approach_poses: Dict[str, Pose] = {}
            for frame, goal_pose in grasp_poses_dict.items():
                if grasp_approach_in_tool_frame:
                    approach_poses[frame] = goal_pose.multiply(approach_offset_pose)
                else:
                    approach_poses[frame] = approach_offset_pose.multiply(goal_pose)
            approach_tool_pose = GoalToolPose.from_poses(
                approach_poses,
                ordered_tool_frames=frames,
                num_goalset=1,
            )
            result._approach_attempted = True
            approach_result = self.plan_pose(
                approach_tool_pose,
                JointState.from_position(
                    np.ascontiguousarray(current_positions, dtype=np.float32),
                    joint_names=self.joint_names,
                ),
            )
            if approach_result is None or not bool(approach_result.success.any()):
                result.status = "Planning to approach pose failed."
                return finish()
            result.approach_success = approach_result.success.copy()
            result.approach_trajectory = (
                approach_result.js_solution.clone()
                if approach_result.js_solution is not None
                else None
            )
            result.approach_trajectory_dt = (
                result.approach_trajectory.dt
                if result.approach_trajectory is not None
                else None
            )
            result.approach_interpolated_trajectory = (
                approach_result.interpolated_trajectory.clone()
                if approach_result.interpolated_trajectory is not None
                else None
            )
            result.approach_interpolated_last_tstep = (
                None
                if approach_result.interpolated_last_tstep is None
                else np.asarray(approach_result.interpolated_last_tstep).copy()
            )
            result.status = "Planning to approach pose succeeded."
            if not plan_approach_to_grasp:
                result.success[:] = True
                return finish()
            approach_end = _trajectory_end_state(
                approach_result,
                self.joint_names,
                "MotionPlanner.plan_grasp.approach_result",
            )
            grasp_tool_pose = GoalToolPose.from_poses(
                grasp_poses_dict,
                ordered_tool_frames=frames,
                num_goalset=1,
            )
            final_tolerance = (
                float(self.config.trajopt_solver_config.position_tolerance),
                float(self.config.trajopt_solver_config.orientation_tolerance),
            )
            result._grasp_attempted = True
            grasp_result = self.plan_pose_waypoints(
                grasp_tool_pose,
                approach_end,
                path_tolerance=grasp_tolerance,
                final_tolerance=final_tolerance,
                max_attempts=20,
                finetune_attempts=1 if use_double_pass else 0,
                track_orientation=True,
                outer_iterations=1,
            )
            if grasp_result is None or not bool(grasp_result.success.any()):
                result.status = "Planning to grasp pose failed."
                return finish()
            result.grasp_trajectory = (
                grasp_result.js_solution.clone()
                if grasp_result.js_solution is not None
                else None
            )
            result.grasp_trajectory_dt = (
                result.grasp_trajectory.dt
                if result.grasp_trajectory is not None
                else None
            )
            result.grasp_interpolated_trajectory = (
                grasp_result.interpolated_trajectory.clone()
                if grasp_result.interpolated_trajectory is not None
                else None
            )
            result.grasp_interpolated_last_tstep = (
                None
                if grasp_result.interpolated_last_tstep is None
                else np.asarray(grasp_result.interpolated_last_tstep).copy()
            )
            result.success = grasp_result.success.copy()
            result.grasp_success = grasp_result.success.copy()
            result.status = "Planning to grasp pose succeeded."
            if not plan_grasp_to_lift:
                return finish()
            grasp_end = _trajectory_end_state(
                grasp_result,
                self.joint_names,
                "MotionPlanner.plan_grasp.grasp_result",
            )
            lift_offset_pose = Pose.from_list(
                [lift_offset_value * value for value in lift_axis]
                + [1.0, 0.0, 0.0, 0.0]
            )
            lift_poses: Dict[str, Pose] = {}
            for frame, goal_pose in grasp_poses_dict.items():
                if grasp_lift_in_tool_frame:
                    lift_poses[frame] = goal_pose.multiply(lift_offset_pose)
                else:
                    lift_poses[frame] = lift_offset_pose.multiply(goal_pose)
            lift_tool_pose = GoalToolPose.from_poses(
                lift_poses, ordered_tool_frames=frames, num_goalset=1
            )
            result._lift_attempted = True
            lift_result = self.plan_pose_waypoints(
                lift_tool_pose,
                grasp_end,
                path_tolerance=lift_tolerance,
                final_tolerance=final_tolerance,
                max_attempts=20,
                finetune_attempts=1 if use_double_pass else 0,
                track_orientation=True,
                outer_iterations=1,
            )
            if lift_result is None or not bool(lift_result.success.any()):
                result.status = "Planning to lift pose failed."
                result.success[:] = False
                return finish()
            result.lift_trajectory = (
                lift_result.js_solution.clone()
                if lift_result.js_solution is not None
                else None
            )
            result.lift_trajectory_dt = (
                result.lift_trajectory.dt
                if result.lift_trajectory is not None
                else None
            )
            result.lift_interpolated_trajectory = (
                lift_result.interpolated_trajectory.clone()
                if lift_result.interpolated_trajectory is not None
                else None
            )
            result.lift_interpolated_last_tstep = (
                None
                if lift_result.interpolated_last_tstep is None
                else np.asarray(lift_result.interpolated_last_tstep).copy()
            )
            result.success = lift_result.success.copy()
            result.lift_success = lift_result.success.copy()
            result.status = "Planning to lift pose succeeded."
            return finish()
        finally:
            if disabled_links:
                self.enable_link_collision(disabled_links)

    def _select_grasp_goalset(
        self,
        frames: List[str],
        position: np.ndarray,
        quaternion: np.ndarray,
        current_positions: np.ndarray,
    ) -> Dict[str, Any]:
        goalset_size = int(position.shape[3])
        last: Optional[Dict[str, Any]] = None
        for index in range(goalset_size):
            slice_position = np.ascontiguousarray(
                position[:, :, :, index : index + 1, :], dtype=np.float32
            )
            slice_quaternion = np.ascontiguousarray(
                quaternion[:, :, :, index : index + 1, :], dtype=np.float32
            )
            raw = self._native.select_grasp_goalset(
                frames,
                slice_position,
                slice_quaternion,
                np.ascontiguousarray(current_positions, dtype=np.float32),
                self.joint_names,
            )
            last = {
                "success": bool(raw["success"]),
                "goalset_index": index,
                "solution": np.ascontiguousarray(raw["solution"], dtype=np.float32),
                "joint_names": list(raw["joint_names"]),
            }
            if last["success"]:
                return last
        if last is None:
            return {
                "success": False,
                "goalset_index": 0,
                "solution": np.zeros((self.action_dim,), dtype=np.float32),
                "joint_names": self.joint_names,
            }
        return last

    def _goalset_result(self, selected: Dict[str, Any]) -> TrajOptSolverResult:
        success = np.array([[bool(selected["success"])]], dtype=bool)
        solution = np.ascontiguousarray(selected["solution"], dtype=np.float32)
        js_solution = None
        solution_tensor = None
        if bool(selected["success"]):
            js_solution = JointState.from_position(
                solution, joint_names=list(selected["joint_names"])
            )
            solution_tensor = solution.reshape(1, 1, 1, solution.shape[0])
        return TrajOptSolverResult(
            success=success,
            solution=solution_tensor,
            js_solution=js_solution,
            goalset_index=np.asarray([int(selected["goalset_index"])], dtype=np.int64),
            batch_size=1,
            num_seeds=1,
            position_tolerance=float(
                self.config.trajopt_solver_config.position_tolerance
            ),
            orientation_tolerance=float(
                self.config.trajopt_solver_config.orientation_tolerance
            ),
            feasible=success.copy(),
        )

    def _build_result(
        self,
        raw: Dict[str, Any],
        *,
        method: str,
        trajectory_source: str,
        goal_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        goal_state_positions: Optional[np.ndarray] = None,
        waypoint_indices: Optional[np.ndarray] = None,
    ) -> TrajOptSolverResult:
        success_flag = bool(raw["success"])
        shape = tuple(int(value) for value in raw["positions_shape"])
        positions = np.ascontiguousarray(raw["positions"], dtype=np.float32).reshape(shape)
        names = list(raw["joint_names"])
        steps = int(shape[1]) if len(shape) == 3 else 0
        dof = int(shape[2]) if len(shape) == 3 else len(names)
        success = np.array([[success_flag]], dtype=bool)
        cost = np.array([[float(raw["cost"])]], dtype=np.float32)
        debug_info: Dict[str, Any] = {
            "method": method,
            "status": raw["status"],
            "attempts": list(raw["attempts"]),
            "valid_steps": [steps],
            "total_steps": [steps],
        }
        solution: Optional[np.ndarray] = None
        js_solution: Optional[JointState] = None
        interpolated: Optional[JointState] = None
        last_tstep: Optional[np.ndarray] = None
        position_error: Optional[np.ndarray] = None
        rotation_error: Optional[np.ndarray] = None
        cspace_error: Optional[np.ndarray] = None
        if success_flag and steps > 0:
            pos4 = positions.reshape(1, 1, steps, dof)
            dt = np.full((1, 1), float(raw["dt"]), dtype=np.float32)
            solution = pos4.copy()
            js_solution = JointState(
                position=pos4.copy(),
                joint_names=names,
                dt=dt.copy(),
                device_cfg=self.config.device_cfg,
            )
            interpolated = JointState(
                position=pos4.copy(),
                joint_names=names,
                dt=dt.copy(),
                device_cfg=self.config.device_cfg,
            )
            last_tstep = np.full((1, 1), steps, dtype=np.int64)
            if goal_pose is not None:
                position_error, rotation_error = self._pose_endpoint_errors(
                    pos4, goal_pose[0], goal_pose[1], 1, success
                )
            elif goal_state_positions is not None:
                (
                    position_error,
                    rotation_error,
                    cspace_error,
                ) = self._cspace_endpoint_errors(
                    pos4,
                    np.asarray(goal_state_positions, dtype=np.float32),
                    1,
                    success,
                )
        return TrajOptSolverResult(
            success=success,
            solution=solution,
            js_solution=js_solution,
            position_error=position_error,
            rotation_error=rotation_error,
            cspace_error=cspace_error,
            goalset_index=None,
            solve_time=0.0,
            total_time=0.0,
            debug_info=debug_info,
            optimized_seeds=None if solution is None else solution.copy(),
            metrics=None,
            position_tolerance=float(
                self.config.trajopt_solver_config.position_tolerance
            ),
            orientation_tolerance=float(
                self.config.trajopt_solver_config.orientation_tolerance
            ),
            seed_rank=np.zeros((1, 1), dtype=np.int64),
            seed_cost=cost.copy(),
            batch_size=1,
            num_seeds=1,
            total_cost_reshaped=cost.copy(),
            solution_state=None,
            feasible=success.copy(),
            interpolated_trajectory=interpolated,
            interpolated_last_tstep=last_tstep,
            interpolated_metrics=None,
            maximum_trajectory_dt=float(
                self.config.trajopt_solver_config.maximum_trajectory_dt
            ),
            minimum_trajectory_dt=float(
                self.config.trajopt_solver_config.minimum_trajectory_dt
            ),
            trajectory_source=trajectory_source,
            timeopt_duration=None,
            timeopt_time=0.0,
            path_position_error=None,
            path_rotation_error=None,
            waypoint_indices=waypoint_indices,
            spline_trajectory=None,
        )

    def _final_tool_pose(
        self, joint_position: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        state = JointState.from_position(
            np.ascontiguousarray(joint_position, dtype=np.float32),
            joint_names=self.joint_names,
        )
        kinematics_state = self._get_kinematics().compute_kinematics(state)
        poses = kinematics_state.tool_poses
        position = np.asarray(
            as_numpy(poses.position, name="MotionPlanner.tool_poses.position"),
            dtype=np.float32,
        )
        quaternion = np.asarray(
            as_numpy(poses.quaternion, name="MotionPlanner.tool_poses.quaternion"),
            dtype=np.float32,
        )
        return position[0, 0, :, :], quaternion[0, 0, :, :]

    @staticmethod
    def _rotation_errors(
        tool_quaternion: np.ndarray, goal_quaternion: np.ndarray
    ) -> np.ndarray:
        tool_norm = np.sqrt(np.sum(tool_quaternion * tool_quaternion, axis=-1))
        goal_norm = np.sqrt(np.sum(goal_quaternion * goal_quaternion, axis=-1))
        tool_unit = tool_quaternion / np.maximum(
            tool_norm[..., None], np.float32(1.0e-12)
        )
        goal_unit = goal_quaternion / np.maximum(
            goal_norm[..., None], np.float32(1.0e-12)
        )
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
    ) -> Tuple[np.ndarray, np.ndarray]:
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
            rotation_distance = self._rotation_errors(
                tool_quaternion, target_quaternion
            )
            position_error[index, 0] = float(np.max(np.min(position_distance, axis=1)))
            rotation_error[index, 0] = float(np.max(np.min(rotation_distance, axis=1)))
        return position_error, rotation_error

    def _cspace_endpoint_errors(
        self,
        positions: np.ndarray,
        goal_positions: np.ndarray,
        batch: int,
        success: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        position_error = np.full((batch, 1), np.nan, dtype=np.float32)
        rotation_error = np.full((batch, 1), np.nan, dtype=np.float32)
        cspace_error = np.full((batch, 1), np.nan, dtype=np.float32)
        for index in range(batch):
            if not bool(success[index, 0]):
                continue
            final_position = positions[index, 0, -1, :]
            goal_position = goal_positions[index]
            tool_position, tool_quaternion = self._final_tool_pose(final_position)
            goal_tool_position, goal_tool_quaternion = self._final_tool_pose(
                goal_position
            )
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

    def enable_link_collision(self, enable_collision_links: List[str]) -> None:
        self._ensure_alive()
        links = _link_name_list(
            enable_collision_links, "MotionPlanner.enable_link_collision"
        )
        for link in links:
            self._native.enable_link_collision(link, True)
        return None

    def disable_link_collision(self, disable_collision_links: List[str]) -> None:
        self._ensure_alive()
        links = _link_name_list(
            disable_collision_links, "MotionPlanner.disable_link_collision"
        )
        for link in links:
            self._native.enable_link_collision(link, False)
        return None

    def update_world(self, scene_cfg: Any) -> None:
        """Replace the collision world.

        The scene must fit the planner's configured ``scene_capacity`` budget
        (the Rust extension attribute ``trajopt_solver_config.scene_capacity``,
        or the Rust default of 64 cuboids / 16 meshes / 64 spheres). A larger
        world raises ``ValueError`` and leaves the previous world active.
        """
        self._ensure_alive()
        if scene_cfg is None:
            raise value_error(
                "MotionPlanner.update_world.scene_cfg",
                "scene_cfg must be a Scene/SceneCfg, got None",
            )
        self._native.update_world(scene_cfg)
        self.scene_collision_checker._scene_model = scene_cfg
        return None

    def clear_scene_cache(self) -> None:
        self._ensure_alive()
        self._native.clear_scene_cache()
        self.scene_collision_checker._scene_model = None
        return None

    def reset_seed(self) -> None:
        self._ensure_alive()
        self._native.reset_seed()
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
                "MotionPlanner.update_link_inertial.link_name",
                f"expected a non-empty string, got {link_name!r}",
            )
        mass_value = None
        if mass is not None:
            mass_value = _finite_float(
                mass, "MotionPlanner.update_link_inertial.mass"
            )
        com_value = None
        if com is not None:
            com_value = _vector_payload(
                com, "MotionPlanner.update_link_inertial.com", 3
            )
        inertia_value = None
        if inertia is not None:
            inertia_value = _vector_payload(
                inertia, "MotionPlanner.update_link_inertial.inertia", 6
            )
        self._native.update_link_inertial(
            link_name, mass_value, com_value, inertia_value
        )
        return None

    def update_links_inertial(
        self, link_properties: Dict[str, Dict[str, Any]]
    ) -> None:
        self._ensure_alive()
        if not isinstance(link_properties, dict):
            raise value_error(
                "MotionPlanner.update_links_inertial.link_properties",
                f"expected a mapping, got {type(link_properties).__name__}",
            )
        if not link_properties:
            raise value_error(
                "MotionPlanner.update_links_inertial.link_properties",
                "link_properties cannot be empty",
            )
        payload = []
        for link_name, properties in link_properties.items():
            if not isinstance(link_name, str) or not link_name.strip():
                raise value_error(
                    "MotionPlanner.update_links_inertial.link_properties",
                    f"link names must be non-empty strings, got {link_name!r}",
                )
            if not isinstance(properties, dict):
                raise value_error(
                    "MotionPlanner.update_links_inertial.link_properties",
                    f"properties for link '{link_name}' must be a mapping, got "
                    f"{type(properties).__name__}",
                )
            if not properties:
                raise value_error(
                    "MotionPlanner.update_links_inertial.link_properties",
                    f"No properties specified for link '{link_name}'",
                )
            unknown = sorted(set(properties) - {"mass", "com", "inertia"})
            if unknown:
                raise value_error(
                    "MotionPlanner.update_links_inertial.link_properties",
                    f"unknown inertial properties {unknown} for link '{link_name}'",
                )
            mass_val = properties.get("mass")
            mass_value = (
                None
                if mass_val is None
                else _finite_float(
                    mass_val,
                    f"MotionPlanner.update_links_inertial['{link_name}'].mass",
                )
            )
            com_val = properties.get("com")
            com_value = (
                None
                if com_val is None
                else _vector_payload(
                    com_val,
                    f"MotionPlanner.update_links_inertial['{link_name}'].com",
                    3,
                )
            )
            inertia_val = properties.get("inertia")
            inertia_value = (
                None
                if inertia_val is None
                else _vector_payload(
                    inertia_val,
                    f"MotionPlanner.update_links_inertial['{link_name}'].inertia",
                    6,
                )
            )
            if mass_value is None and com_value is None and inertia_value is None:
                raise value_error(
                    "MotionPlanner.update_links_inertial.link_properties",
                    f"No properties specified for link '{link_name}'",
                )
            payload.append((link_name, mass_value, com_value, inertia_value))
        self._native.update_links_inertial(payload)
        return None

    def update_tool_pose_criteria(
        self, tool_pose_criteria: Dict[str, ToolPoseCriteria]
    ) -> None:
        self._ensure_alive()
        if not isinstance(tool_pose_criteria, dict):
            raise value_error(
                "MotionPlanner.update_tool_pose_criteria",
                f"expected a mapping of frame to ToolPoseCriteria, got "
                f"{type(tool_pose_criteria).__name__}",
            )
        frames: List[str] = []
        payloads: List[List[float]] = []
        for frame, criteria in tool_pose_criteria.items():
            if not isinstance(frame, str) or not frame:
                raise value_error(
                    "MotionPlanner.update_tool_pose_criteria",
                    f"tool frame names must be non-empty strings, got {frame!r}",
                )
            if not isinstance(criteria, ToolPoseCriteria):
                raise value_error(
                    "MotionPlanner.update_tool_pose_criteria",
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
                "MotionPlanner.update_tool_relative_transform_criteria",
                f"expected a mapping of frame to ToolRelativeTransformCriteria, got "
                f"{type(criteria).__name__}",
            )
        frames: List[str] = []
        payloads: List[List[float]] = []
        for frame, item in criteria.items():
            if not isinstance(frame, str) or not frame:
                raise value_error(
                    "MotionPlanner.update_tool_relative_transform_criteria",
                    f"tool frame names must be non-empty strings, got {frame!r}",
                )
            if not isinstance(item, ToolRelativeTransformCriteria):
                raise value_error(
                    "MotionPlanner.update_tool_relative_transform_criteria",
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
                "MotionPlanner.update_tool_velocity_limit_criteria",
                f"expected a mapping of frame to ToolVelocityLimitCriteria, got "
                f"{type(criteria).__name__}",
            )
        frames: List[str] = []
        payloads: List[List[float]] = []
        for frame, item in criteria.items():
            if not isinstance(frame, str) or not frame:
                raise value_error(
                    "MotionPlanner.update_tool_velocity_limit_criteria",
                    f"tool frame names must be non-empty strings, got {frame!r}",
                )
            if not isinstance(item, ToolVelocityLimitCriteria):
                raise value_error(
                    "MotionPlanner.update_tool_velocity_limit_criteria",
                    f"criteria for '{frame}' must be a ToolVelocityLimitCriteria, got "
                    f"{type(item).__name__}",
                )
            frames.append(frame)
            payloads.append(_velocity_limit_payload(item))
        self._native.update_tool_velocity_limit_criteria(frames, payloads)
        return None

    def destroy(self) -> None:
        if not self._destroyed:
            self._native.destroy()
            self._destroyed = True
        return None

    def __enter__(self) -> "MotionPlanner":
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.destroy()
        return False


def _link_name_list(value: Any, context: str) -> List[str]:
    if not isinstance(value, (list, tuple)):
        raise value_error(
            context, f"expected a list of link names, got {type(value).__name__}"
        )
    links = list(value)
    for link in links:
        if not isinstance(link, str) or not link:
            raise value_error(
                context, f"link names must be non-empty strings, got {link!r}"
            )
    return links


def _validate_planning_tuning(
    finetune_attempts: Any, outer_iterations: Any, context: str
) -> None:
    if isinstance(finetune_attempts, bool) or not isinstance(
        finetune_attempts, (int, np.integer)
    ):
        raise value_error(
            f"{context}.finetune_attempts",
            f"expected an integer, got {finetune_attempts!r}",
        )
    if int(finetune_attempts) < 0:
        raise value_error(
            f"{context}.finetune_attempts",
            "finetune_attempts must be nonnegative",
        )
    _integer(outer_iterations, f"{context}.outer_iterations", minimum=1)


def _trajectory_end_state(
    result: TrajOptSolverResult, joint_names: List[str], context: str
) -> JointState:
    trajectory = result.js_solution or result.interpolated_trajectory
    if trajectory is None:
        raise value_error(context, "planning result has no trajectory")
    position = np.asarray(trajectory.position, dtype=np.float32)
    if position.ndim < 2 or position.shape[-2] < 1:
        raise value_error(context, "trajectory has no horizon")
    end = position.reshape(-1, position.shape[-1])[-1]
    return JointState.from_position(
        np.ascontiguousarray(end, dtype=np.float32), joint_names=joint_names
    )
