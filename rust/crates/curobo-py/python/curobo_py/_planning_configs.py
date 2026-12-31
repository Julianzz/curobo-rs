# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Internal graph-planner configuration types for planning config factories.

The public ``MotionPlannerCfg.create`` and ``ModelPredictiveControlCfg.create``
factories keep their nested graph-planner configuration in these types. The
classes mirror the Python source dataclasses without constructing a planner or
requiring torch.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Union

from ._configs import SceneCollisionCfg
from ._errors import not_implemented_error, value_error
from .content import get_task_configs_path
from .inverse_kinematics import (
    RobotRolloutCfg,
    RobotStateTransitionCfg,
    _edit_rollout_dicts,
    _resolve_named_config,
)
from .kinematics import RobotCfg, _bool, _finite_float, _integer, _string
from .types import DeviceCfg

__all__ = [
    "BiRRTConfig",
    "GraphPlannerResourcesCfg",
    "PRMGraphPlannerCfg",
    "RRTGraphPlannerCfg",
]

_RESOURCE_PARAMETER_NAMES = frozenset(
    {
        "feasibility_buffer_size",
        "steer_buffer_size",
        "cspace_similarity_threshold",
        "sample_rejection_ratio",
        "sampler_seed",
    }
)

_ELLIPSOID_PROJECTION_METHODS = ("svd", "householder", "approximate")


@dataclass
class BiRRTConfig:
    """Configuration for the bounded bidirectional RRT planner."""

    samples_per_iteration: int = 24
    max_iterations: int = 12
    failure_extension_iterations: int = 20
    max_nodes_per_tree: int = 1024
    max_batched_lanes: int = 128
    max_extension_distance: Optional[float] = None
    cspace_resolution: float = 0.02
    fixed_steer_steps: int = 64
    frontier_sample_scale: float = 0.7
    profile_cuda_events: bool = False
    profile_cuda_event_phase: str = "step_total"
    measure_shortcut_time: bool = False
    shortcut_path: bool = True
    shortcut_path_capacity: int = 16
    shortcut_state_capacity: Optional[int] = None
    sample_projection: Optional[Any] = None

    def __post_init__(self) -> None:
        profile_cuda_events = _bool(
            self.profile_cuda_events, "BiRRTConfig.profile_cuda_events"
        )
        if profile_cuda_events:
            raise not_implemented_error(
                "BiRRTConfig.profile_cuda_events",
                "[CUDA_ONLY] rrt_planner_config.profile_cuda_events=True needs CUDA "
                "event profiling, which is not available in phases 0-5; default False "
                "is accepted",
            )
        phase = _string(
            self.profile_cuda_event_phase, "BiRRTConfig.profile_cuda_event_phase"
        )
        if phase != "step_total":
            raise not_implemented_error(
                "BiRRTConfig.profile_cuda_event_phase",
                "[CUDA_ONLY] rrt_planner_config.profile_cuda_event_phase is only used "
                "with profile_cuda_events=True, which is unavailable in phases 0-5; "
                "default 'step_total' is accepted",
            )
        measure_shortcut = _bool(
            self.measure_shortcut_time, "BiRRTConfig.measure_shortcut_time"
        )
        if measure_shortcut:
            raise not_implemented_error(
                "BiRRTConfig.measure_shortcut_time",
                "[CUDA_ONLY] rrt_planner_config.measure_shortcut_time=True times "
                "shortcut search with CUDA events and is unavailable in phases 0-5; "
                "default False is accepted",
            )
        if self.sample_projection is not None:
            raise not_implemented_error(
                "BiRRTConfig.sample_projection",
                "[RUST_BLOCKED_ALGORITHM] rrt_planner_config.sample_projection "
                "invalid-proposal projection is not implemented in curobo-graph; "
                "default None is accepted",
            )

        self.cspace_resolution = _finite_float(
            self.cspace_resolution, "BiRRTConfig.cspace_resolution", positive=True
        )
        self.fixed_steer_steps = _integer(
            self.fixed_steer_steps, "BiRRTConfig.fixed_steer_steps", minimum=3
        )
        derived_extension = (self.fixed_steer_steps - 2) * self.cspace_resolution
        if self.max_extension_distance is None:
            self.max_extension_distance = derived_extension
        else:
            self.max_extension_distance = _finite_float(
                self.max_extension_distance,
                "BiRRTConfig.max_extension_distance",
                positive=True,
            )
            if self.max_extension_distance > derived_extension:
                raise value_error(
                    "BiRRTConfig.max_extension_distance",
                    "max_extension_distance exceeds the safe fixed steering-buffer "
                    f"coverage ({derived_extension})",
                )

        self.samples_per_iteration = _integer(
            self.samples_per_iteration, "BiRRTConfig.samples_per_iteration", minimum=1
        )
        self.max_iterations = _integer(
            self.max_iterations, "BiRRTConfig.max_iterations", minimum=1
        )
        self.failure_extension_iterations = _integer(
            self.failure_extension_iterations,
            "BiRRTConfig.failure_extension_iterations",
            minimum=0,
        )
        self.max_batched_lanes = _integer(
            self.max_batched_lanes, "BiRRTConfig.max_batched_lanes", minimum=1
        )
        if self.max_batched_lanes & (self.max_batched_lanes - 1):
            raise value_error(
                "BiRRTConfig.max_batched_lanes",
                f"max_batched_lanes must be a positive power of two, got "
                f"{self.max_batched_lanes}",
            )
        required_nodes = 2 + self.samples_per_iteration * (
            self.max_iterations + self.failure_extension_iterations
        )
        self.max_nodes_per_tree = _integer(
            self.max_nodes_per_tree,
            "BiRRTConfig.max_nodes_per_tree",
            minimum=required_nodes,
        )
        self.frontier_sample_scale = _finite_float(
            self.frontier_sample_scale, "BiRRTConfig.frontier_sample_scale", positive=True
        )
        self.shortcut_path = _bool(self.shortcut_path, "BiRRTConfig.shortcut_path")
        self.shortcut_path_capacity = _integer(
            self.shortcut_path_capacity, "BiRRTConfig.shortcut_path_capacity", minimum=3
        )
        if self.shortcut_state_capacity is not None:
            self.shortcut_state_capacity = _integer(
                self.shortcut_state_capacity,
                "BiRRTConfig.shortcut_state_capacity",
                minimum=2,
            )


@dataclass
class GraphPlannerResourcesCfg:
    """Configuration for robot, collision, sampling, and steering resources."""

    feasibility_buffer_size: int
    steer_buffer_size: int
    cspace_similarity_threshold: float
    sample_rejection_ratio: int
    rollout_config: RobotRolloutCfg
    sampler_seed: int
    use_cuda_graph_for_rollout: bool
    scene_collision_cfg: Optional[SceneCollisionCfg] = None
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)

    def __post_init__(self) -> None:
        self.feasibility_buffer_size = _integer(
            self.feasibility_buffer_size,
            "GraphPlannerResourcesCfg.feasibility_buffer_size",
            minimum=0,
        )
        self.steer_buffer_size = _integer(
            self.steer_buffer_size, "GraphPlannerResourcesCfg.steer_buffer_size", minimum=0
        )
        self.cspace_similarity_threshold = _finite_float(
            self.cspace_similarity_threshold,
            "GraphPlannerResourcesCfg.cspace_similarity_threshold",
            nonnegative=True,
        )
        self.sample_rejection_ratio = _integer(
            self.sample_rejection_ratio,
            "GraphPlannerResourcesCfg.sample_rejection_ratio",
            minimum=0,
        )
        if not isinstance(self.rollout_config, RobotRolloutCfg):
            raise value_error(
                "GraphPlannerResourcesCfg.rollout_config",
                f"expected RobotRolloutCfg, got {type(self.rollout_config).__name__}",
            )
        self.sampler_seed = _integer(
            self.sampler_seed, "GraphPlannerResourcesCfg.sampler_seed", minimum=0
        )
        self.use_cuda_graph_for_rollout = _bool(
            self.use_cuda_graph_for_rollout,
            "GraphPlannerResourcesCfg.use_cuda_graph_for_rollout",
        )
        if self.scene_collision_cfg is not None and not isinstance(
            self.scene_collision_cfg, SceneCollisionCfg
        ):
            raise value_error(
                "GraphPlannerResourcesCfg.scene_collision_cfg",
                "must be a SceneCollisionCfg or None",
            )
        if not isinstance(self.device_cfg, DeviceCfg):
            raise value_error(
                "GraphPlannerResourcesCfg.device_cfg", "must be a DeviceCfg instance"
            )


@dataclass
class PRMGraphPlannerCfg:
    """Complete configuration for constructing the PRM graph planner."""

    resources_config: GraphPlannerResourcesCfg
    max_nodes: int
    exploration_radius: float
    new_nodes_per_iteration: int
    max_path_finding_iterations: int
    min_finetune_iterations: int
    use_default_position_heuristic: bool
    neighbors_per_node: int
    sampler_buffer_size: int
    connect_terminal_nodes_with_nearest: bool
    exploration_radius_growth_factor: float
    neighbors_per_node_growth_factor: float
    new_nodes_per_iteration_growth_factor: float
    ellipsoid_projection_method: str = "householder"
    graph_path_finder_seed: int = 42

    def __post_init__(self) -> None:
        if not isinstance(self.resources_config, GraphPlannerResourcesCfg):
            raise value_error(
                "PRMGraphPlannerCfg.resources_config",
                "must be a GraphPlannerResourcesCfg instance",
            )
        self.max_nodes = _integer(
            self.max_nodes, "PRMGraphPlannerCfg.max_nodes", minimum=1
        )
        self.exploration_radius = _finite_float(
            self.exploration_radius, "PRMGraphPlannerCfg.exploration_radius", positive=True
        )
        self.new_nodes_per_iteration = _integer(
            self.new_nodes_per_iteration,
            "PRMGraphPlannerCfg.new_nodes_per_iteration",
            minimum=1,
        )
        self.max_path_finding_iterations = _integer(
            self.max_path_finding_iterations,
            "PRMGraphPlannerCfg.max_path_finding_iterations",
            minimum=1,
        )
        self.min_finetune_iterations = _integer(
            self.min_finetune_iterations,
            "PRMGraphPlannerCfg.min_finetune_iterations",
            minimum=0,
        )
        self.use_default_position_heuristic = _bool(
            self.use_default_position_heuristic,
            "PRMGraphPlannerCfg.use_default_position_heuristic",
        )
        self.neighbors_per_node = _integer(
            self.neighbors_per_node, "PRMGraphPlannerCfg.neighbors_per_node", minimum=1
        )
        self.sampler_buffer_size = _integer(
            self.sampler_buffer_size,
            "PRMGraphPlannerCfg.sampler_buffer_size",
            minimum=1,
        )
        self.connect_terminal_nodes_with_nearest = _bool(
            self.connect_terminal_nodes_with_nearest,
            "PRMGraphPlannerCfg.connect_terminal_nodes_with_nearest",
        )
        self.exploration_radius_growth_factor = _finite_float(
            self.exploration_radius_growth_factor,
            "PRMGraphPlannerCfg.exploration_radius_growth_factor",
            positive=True,
        )
        self.neighbors_per_node_growth_factor = _finite_float(
            self.neighbors_per_node_growth_factor,
            "PRMGraphPlannerCfg.neighbors_per_node_growth_factor",
            positive=True,
        )
        self.new_nodes_per_iteration_growth_factor = _finite_float(
            self.new_nodes_per_iteration_growth_factor,
            "PRMGraphPlannerCfg.new_nodes_per_iteration_growth_factor",
            positive=True,
        )
        method = _string(
            self.ellipsoid_projection_method,
            "PRMGraphPlannerCfg.ellipsoid_projection_method",
        )
        if method not in _ELLIPSOID_PROJECTION_METHODS:
            raise value_error(
                "PRMGraphPlannerCfg.ellipsoid_projection_method",
                f"must be one of {list(_ELLIPSOID_PROJECTION_METHODS)}, got {method!r}",
            )
        self.ellipsoid_projection_method = method
        self.graph_path_finder_seed = _integer(
            self.graph_path_finder_seed,
            "PRMGraphPlannerCfg.graph_path_finder_seed",
            minimum=0,
        )

    @property
    def feasibility_buffer_size(self) -> int:
        return self.resources_config.feasibility_buffer_size

    @property
    def steer_buffer_size(self) -> int:
        return self.resources_config.steer_buffer_size

    @property
    def cspace_similarity_threshold(self) -> float:
        return self.resources_config.cspace_similarity_threshold

    @property
    def sample_rejection_ratio(self) -> int:
        return self.resources_config.sample_rejection_ratio

    @property
    def rollout_config(self) -> RobotRolloutCfg:
        return self.resources_config.rollout_config

    @property
    def sampler_seed(self) -> int:
        return self.resources_config.sampler_seed

    @property
    def use_cuda_graph_for_rollout(self) -> bool:
        return self.resources_config.use_cuda_graph_for_rollout

    @use_cuda_graph_for_rollout.setter
    def use_cuda_graph_for_rollout(self, value: bool) -> None:
        self.resources_config.use_cuda_graph_for_rollout = value

    @property
    def scene_collision_cfg(self) -> Optional[SceneCollisionCfg]:
        return self.resources_config.scene_collision_cfg

    @property
    def device_cfg(self) -> DeviceCfg:
        return self.resources_config.device_cfg


@dataclass
class RRTGraphPlannerCfg:
    """Compose shared runtime resources with bidirectional-RRT tuning."""

    resources_config: GraphPlannerResourcesCfg
    planner_config: BiRRTConfig

    def __post_init__(self) -> None:
        if not isinstance(self.resources_config, GraphPlannerResourcesCfg):
            raise value_error(
                "RRTGraphPlannerCfg.resources_config",
                "must be a GraphPlannerResourcesCfg instance",
            )
        if not isinstance(self.planner_config, BiRRTConfig):
            raise value_error(
                "RRTGraphPlannerCfg.planner_config",
                "must be a BiRRTConfig instance",
            )


def _resolve_transition_model_cfg(
    spec: Union[str, Dict[str, Any]], name: str
) -> Dict[str, Any]:
    data = _resolve_named_config(spec, get_task_configs_path(), name)
    if "transition_model_cfg" not in data or not isinstance(
        data["transition_model_cfg"], dict
    ):
        raise value_error(name, "missing 'transition_model_cfg' mapping")
    return copy.deepcopy(data["transition_model_cfg"])


def _build_graph_resources(
    *,
    robot_config: RobotCfg,
    resources_config: Union[str, Dict[str, Any]],
    rollout: Union[str, Dict[str, Any]],
    transition_model: Union[str, Dict[str, Any]],
    device_cfg: DeviceCfg,
    use_cuda_graph_for_rollout: bool,
    self_collision_check: bool,
    enable_inverse_dynamics: bool,
    geometric_rollout: bool,
    parameter_overrides: Optional[Dict[str, Any]] = None,
) -> GraphPlannerResourcesCfg:
    resources_data = _resolve_named_config(
        resources_config, get_task_configs_path(), "graph_planner_resources_config"
    )
    resource_params = copy.deepcopy(
        resources_data.get("graph_planner_resources", resources_data)
    )
    if not isinstance(resource_params, dict):
        raise value_error(
            "graph_planner_resources_config",
            f"expected a mapping, got {type(resource_params).__name__}",
        )
    if parameter_overrides:
        resource_params.update(parameter_overrides)
    unknown = sorted(set(resource_params) - _RESOURCE_PARAMETER_NAMES)
    if unknown:
        raise TypeError(f"GraphPlannerResourcesCfg got unexpected fields: {unknown}")
    missing = sorted(_RESOURCE_PARAMETER_NAMES - set(resource_params))
    if missing:
        raise value_error(
            "graph_planner_resources_config", f"missing resource fields {missing}"
        )

    transition_cfg_dict = _resolve_transition_model_cfg(
        transition_model, "graph_planner_transition_model"
    )
    if not enable_inverse_dynamics or geometric_rollout:
        transition_cfg_dict["compute_inverse_dynamics"] = False
    transition_cfg = RobotStateTransitionCfg.from_dict(
        transition_cfg_dict, robot_config, device_cfg
    )

    rollout_wrapper = _resolve_named_config(
        rollout, get_task_configs_path(), "graph_planner_rollout"
    )
    if "rollout" not in rollout_wrapper or not isinstance(
        rollout_wrapper["rollout"], dict
    ):
        raise value_error("graph_planner_rollout", "missing 'rollout' mapping")
    rollout_data = copy.deepcopy(rollout_wrapper["rollout"])
    rollout_data["transition_model_cfg"] = copy.deepcopy(transition_cfg_dict)
    _edit_rollout_dicts(
        rollout_data,
        activation_distance=None,
        self_collision_check=self_collision_check,
    )
    if geometric_rollout:
        constraint_cfg = rollout_data.get("constraint_cfg")
        if isinstance(constraint_cfg, dict):
            for key in ("scene_collision_cfg", "self_collision_cfg"):
                sub_cfg = constraint_cfg.get(key)
                if isinstance(sub_cfg, dict):
                    sub_cfg["convert_to_binary"] = False
    rollout_cfg = RobotRolloutCfg(
        data=rollout_data,
        transition_model_cfg=transition_cfg,
        robot_config=robot_config,
        device_cfg=device_cfg,
    )
    return GraphPlannerResourcesCfg(
        feasibility_buffer_size=resource_params["feasibility_buffer_size"],
        steer_buffer_size=resource_params["steer_buffer_size"],
        cspace_similarity_threshold=resource_params["cspace_similarity_threshold"],
        sample_rejection_ratio=resource_params["sample_rejection_ratio"],
        rollout_config=rollout_cfg,
        sampler_seed=resource_params["sampler_seed"],
        use_cuda_graph_for_rollout=use_cuda_graph_for_rollout,
        scene_collision_cfg=None,
        device_cfg=device_cfg,
    )


def create_prm_graph_planner_config(
    *,
    robot_config: RobotCfg,
    graph_planner_config: Union[str, Dict[str, Any]],
    resources_config: Union[str, Dict[str, Any]],
    rollout: Union[str, Dict[str, Any]],
    transition_model: Union[str, Dict[str, Any]],
    device_cfg: DeviceCfg,
    use_cuda_graph_for_rollout: bool,
    self_collision_check: bool,
    enable_inverse_dynamics: bool = True,
) -> PRMGraphPlannerCfg:
    """Build a PRM graph-planner configuration without constructing a planner."""
    graph_data = _resolve_named_config(
        graph_planner_config, get_task_configs_path(), "graph_planner_config"
    )
    if "graph_planner" not in graph_data or not isinstance(
        graph_data["graph_planner"], dict
    ):
        raise value_error("graph_planner_config", "missing 'graph_planner' mapping")
    graph_params = copy.deepcopy(graph_data["graph_planner"])
    resource_overrides = {
        name: graph_params.pop(name)
        for name in tuple(graph_params)
        if name in _RESOURCE_PARAMETER_NAMES
    }
    resources = _build_graph_resources(
        robot_config=robot_config,
        resources_config=resources_config,
        rollout=rollout,
        transition_model=transition_model,
        device_cfg=device_cfg,
        use_cuda_graph_for_rollout=use_cuda_graph_for_rollout,
        self_collision_check=self_collision_check,
        enable_inverse_dynamics=enable_inverse_dynamics,
        geometric_rollout=False,
        parameter_overrides=resource_overrides or None,
    )
    return PRMGraphPlannerCfg(
        resources_config=resources,
        graph_path_finder_seed=42,
        **graph_params,
    )


def create_rrt_graph_planner_config(
    *,
    robot_config: RobotCfg,
    planner: Optional[Union[BiRRTConfig, Dict[str, Any]]],
    resources_config: Union[str, Dict[str, Any]],
    rollout: Union[str, Dict[str, Any]],
    transition_model: Union[str, Dict[str, Any]],
    device_cfg: DeviceCfg,
    use_cuda_graph_for_rollout: bool,
    self_collision_check: bool,
    enable_inverse_dynamics: bool = True,
) -> RRTGraphPlannerCfg:
    """Build an RRT graph-planner configuration without constructing a planner."""
    if isinstance(planner, dict):
        planner_config = BiRRTConfig(**copy.deepcopy(planner))
    elif planner is None:
        planner_config = BiRRTConfig()
    elif isinstance(planner, BiRRTConfig):
        planner_config = planner
    else:
        raise TypeError("planner must be a dict, BiRRTConfig, or None")
    resources = _build_graph_resources(
        robot_config=robot_config,
        resources_config=resources_config,
        rollout=rollout,
        transition_model=transition_model,
        device_cfg=device_cfg,
        use_cuda_graph_for_rollout=use_cuda_graph_for_rollout,
        self_collision_check=self_collision_check,
        enable_inverse_dynamics=enable_inverse_dynamics,
        geometric_rollout=True,
        parameter_overrides=None,
    )
    return RRTGraphPlannerCfg(
        resources_config=resources,
        planner_config=planner_config,
    )
