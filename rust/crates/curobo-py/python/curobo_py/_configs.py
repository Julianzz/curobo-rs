# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Internal factory-default configuration types for curobo_py.

T10 and later solver factories import these types from the internal module:

    from curobo_py._configs import RobotCostManagerCfg, SceneCollisionCfg

They are create-parameter types only. They are intentionally not exported from
``curobo_py.__all__`` and no public ``curobo_py.cost`` module exists.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from ._errors import value_error
from .types import DeviceCfg

__all__ = ["RobotCostManagerCfg", "SceneCollisionCfg"]

_SCENE_COLLISION_CFG_FIELD_MAP: dict[str, str] = {
    "device_cfg": "DeviceCfg CPU/Metal policy (T6); no Rust SceneCollisionCfg field (T20)",
    "scene_model": "curobo-collision Scene / SceneData (T19/T20)",
    "num_envs": "curobo-collision SceneData.num_envs (scene.rs)",
    "max_distance": "curobo-collision CollisionChecker max_distance (T20)",
    "cache": "curobo-collision SceneData cache capacities (T19)",
}

_ROBOT_COST_MANAGER_CFG_FIELD_MAP: dict[str, str] = {
    "class_type": "curobo-cost CostManager type token (T10/T23/T25/T26)",
    "self_collision_cfg": "curobo-cost RobotCostManagerCfg.self_collision_cfg",
    "scene_collision_cfg": "curobo-cost RobotCostManagerCfg.scene_collision_cfg",
    "cspace_cfg": "curobo-cost RobotCostManagerCfg.cspace_cfg",
    "start_cspace_dist_cfg": "curobo-cost RobotCostManagerCfg.start_cspace_dist_cfg",
    "target_cspace_dist_cfg": "curobo-cost RobotCostManagerCfg.target_cspace_dist_cfg",
    "tool_pose_cfg": "curobo-cost RobotCostManagerCfg.tool_pose_cfg",
    "tool_relative_transform_cfg": (
        "curobo-cost RobotCostManagerCfg.tool_relative_transform_cfg"
    ),
    "tool_velocity_limit_cfg": (
        "curobo-cost RobotCostManagerCfg.tool_velocity_limit_cfg"
    ),
}

_SCENE_CACHE_KEYS = (
    "cuboid",
    "primitive",
    "obb",
    "capsule",
    "cylinder",
    "mesh",
    "sphere",
    "voxel",
)


@dataclass
class SceneCollisionCfg:
    """Configuration for scene collision storage and queries."""

    #: Device and dtype configuration.
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    #: Scene configuration or list of scene configurations.
    scene_model: Optional[Any] = None
    #: Number of parallel environments.
    num_envs: int = 1
    #: Maximum distance for mesh collision queries.
    max_distance: float = 0.1
    #: Cache sizes for cuboid, primitive, obb, capsule, cylinder, mesh, sphere, and voxel storage.
    cache: Optional[Dict[str, int]] = None

    def __post_init__(self) -> None:
        """Validate scene collision configuration values at call time."""
        if not isinstance(self.device_cfg, DeviceCfg):
            raise value_error(
                "SceneCollisionCfg.device_cfg",
                f"expected DeviceCfg, got {type(self.device_cfg).__name__}",
            )
        if isinstance(self.scene_model, list):
            self.num_envs = len(self.scene_model)
        if (
            isinstance(self.num_envs, bool)
            or not isinstance(self.num_envs, int)
            or self.num_envs < 1
        ):
            raise value_error(
                "SceneCollisionCfg.num_envs",
                f"num_envs must be a positive integer, got {self.num_envs!r}",
            )
        if (
            isinstance(self.max_distance, bool)
            or not isinstance(self.max_distance, (int, float))
            or not math.isfinite(float(self.max_distance))
            or float(self.max_distance) < 0.0
        ):
            raise value_error(
                "SceneCollisionCfg.max_distance",
                f"max_distance must be finite and non-negative, got {self.max_distance!r}",
            )
        if self.cache is not None:
            if not isinstance(self.cache, dict):
                raise value_error(
                    "SceneCollisionCfg.cache",
                    f"cache must be a dict or None, got {type(self.cache).__name__}",
                )
            for key, value in self.cache.items():
                if key not in _SCENE_CACHE_KEYS:
                    raise value_error(
                        "SceneCollisionCfg.cache",
                        f"unknown cache key {key!r}; expected one of {_SCENE_CACHE_KEYS}",
                    )
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                ):
                    raise value_error(
                        f"SceneCollisionCfg.cache.{key}",
                        f"cache capacity must be a non-negative integer, got {value!r}",
                    )


@dataclass
class RobotCostManagerCfg:
    """Configuration selecting the optional robot cost-manager terms."""

    #: Concrete RobotCostManager class; set by the owning solver factory.
    class_type: type = None
    #: Self-collision cost configuration.
    self_collision_cfg: Optional[Any] = None
    #: Scene collision cost configuration.
    scene_collision_cfg: Optional[Any] = None
    #: Joint-space bound cost configuration.
    cspace_cfg: Optional[Any] = None
    #: C-space distance cost relative to the start configuration.
    start_cspace_dist_cfg: Optional[Any] = None
    #: C-space distance cost relative to the target configuration.
    target_cspace_dist_cfg: Optional[Any] = None
    #: Tool pose tracking cost configuration.
    tool_pose_cfg: Optional[Any] = None
    #: Tool relative-transform cost configuration.
    tool_relative_transform_cfg: Optional[Any] = None
    #: Projected tool speed-limit cost configuration.
    tool_velocity_limit_cfg: Optional[Any] = None

    def __post_init__(self) -> None:
        """Validate cost-manager configuration values at call time."""
        if self.class_type is not None and not isinstance(self.class_type, type):
            raise value_error(
                "RobotCostManagerCfg.class_type",
                f"class_type must be a class or None, got {self.class_type!r}",
            )
        for name in _ROBOT_COST_MANAGER_CFG_FIELD_MAP:
            if name == "class_type":
                continue
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, dict) and not hasattr(value, "__dict__"):
                raise value_error(
                    f"RobotCostManagerCfg.{name}",
                    f"expected a cost config object, mapping, or None, got "
                    f"{type(value).__name__}",
                )
