# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Motion retargeter configuration for curobo_py."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from ._errors import not_implemented_error, value_error
from .kinematics import (
    RobotCfg,
    _bool,
    _finite_float,
    _integer,
    _string,
    resolve_robot_config,
)
from .types import DeviceCfg, ToolPoseCriteria

__all__ = ["MotionRetargeterCfg"]

_MIN_KNOTS = 12
_MAX_KNOTS = 1024


def _optimizer_config_list(value: object, name: str) -> List[Union[str, Dict[str, Any]]]:
    if not isinstance(value, (list, tuple)) or not value:
        raise value_error(
            name,
            f"expected a non-empty list of config paths or mappings, got {value!r}",
        )
    result: List[Union[str, Dict[str, Any]]] = []
    for index, item in enumerate(value):
        if isinstance(item, str) and item.strip():
            result.append(item)
        elif isinstance(item, dict):
            result.append(copy.deepcopy(item))
        else:
            raise value_error(
                name,
                f"entry {index} must be a non-empty string or mapping, got {item!r}",
            )
    return result


def _validate_robot_value(robot: object) -> None:
    if isinstance(robot, str):
        _string(robot, "MotionRetargeterCfg.robot")
        return
    if isinstance(robot, (dict, RobotCfg)):
        return
    raise value_error(
        "MotionRetargeterCfg.robot",
        f"expected a robot name/path string, mapping, or RobotCfg, got {robot!r}",
    )


def _validate_criteria(
    criteria: object, device_cfg: DeviceCfg
) -> Dict[str, ToolPoseCriteria]:
    if not isinstance(criteria, dict):
        raise value_error(
            "MotionRetargeterCfg.tool_pose_criteria",
            f"expected a mapping of link name to ToolPoseCriteria, got "
            f"{type(criteria).__name__}",
        )
    normalized: Dict[str, ToolPoseCriteria] = {}
    for tool_frame, item in criteria.items():
        if not isinstance(tool_frame, str) or not tool_frame.strip():
            raise value_error(
                "MotionRetargeterCfg.tool_pose_criteria",
                f"keys must be non-empty link names, got {tool_frame!r}",
            )
        if not isinstance(item, ToolPoseCriteria):
            raise value_error(
                "MotionRetargeterCfg.tool_pose_criteria",
                f"tool_pose_criteria[{tool_frame!r}] must be a ToolPoseCriteria, "
                f"got {type(item)}",
            )
        normalized[tool_frame] = item.to(device_cfg)
    return normalized


@dataclass
class MotionRetargeterCfg:
    """Configuration for MotionRetargeter."""

    robot: Union[str, Dict[str, Any]]
    tool_pose_criteria: Dict[str, ToolPoseCriteria]
    num_envs: int = 1
    use_mpc: bool = False
    self_collision_check: bool = True
    scene_model: Optional[Union[str, Dict[str, Any]]] = None
    optimization_dt: float = 0.05
    num_seeds_global: int = 64
    position_tolerance: float = 0.005
    orientation_tolerance: float = 0.05
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    load_collision_spheres: bool = True
    ik_optimizer_configs: List[Union[str, Dict[str, Any]]] = field(
        default_factory=lambda: ["ik/lbfgs_retarget_ik.yml"]
    )
    mpc_optimizer_configs: List[Union[str, Dict[str, Any]]] = field(
        default_factory=lambda: ["mpc/lbfgs_retarget_mpc.yml"]
    )
    num_seeds_local: int = 1
    num_control_points: Optional[int] = None
    steps_per_target: int = 8
    velocity_regularization_weight: Optional[float] = None
    acceleration_regularization_weight: Optional[float] = None
    collision_activation_distance: float = 0.01
    global_ik_num_iters: Optional[int] = None
    local_ik_num_iters: Optional[int] = None
    mpc_warm_start_num_iters: int = 100
    mpc_cold_start_num_iters: int = 300

    def __post_init__(self) -> None:
        if not isinstance(self.device_cfg, DeviceCfg):
            raise value_error(
                "MotionRetargeterCfg.device_cfg", "must be a DeviceCfg instance"
            )
        _validate_robot_value(self.robot)
        self.tool_pose_criteria = _validate_criteria(
            self.tool_pose_criteria, self.device_cfg
        )
        self.num_envs = _integer(self.num_envs, "num_envs", minimum=1)
        self.use_mpc = _bool(self.use_mpc, "MotionRetargeterCfg.use_mpc")
        self.self_collision_check = _bool(
            self.self_collision_check, "self_collision_check"
        )
        if self.scene_model is not None:
            if isinstance(self.scene_model, str):
                _string(self.scene_model, "MotionRetargeterCfg.scene_model")
            elif not isinstance(self.scene_model, dict):
                raise value_error(
                    "MotionRetargeterCfg.scene_model",
                    f"expected a scene path string, mapping, or None, got "
                    f"{type(self.scene_model).__name__}",
                )
        self.optimization_dt = _finite_float(
            self.optimization_dt, "optimization_dt", positive=True
        )
        self.num_seeds_global = _integer(
            self.num_seeds_global, "num_seeds_global", minimum=1
        )
        self.position_tolerance = _finite_float(
            self.position_tolerance, "position_tolerance", positive=True
        )
        self.orientation_tolerance = _finite_float(
            self.orientation_tolerance, "orientation_tolerance", positive=True
        )
        self.load_collision_spheres = _bool(
            self.load_collision_spheres, "load_collision_spheres"
        )
        self.ik_optimizer_configs = _optimizer_config_list(
            self.ik_optimizer_configs, "MotionRetargeterCfg.ik_optimizer_configs"
        )
        self.mpc_optimizer_configs = _optimizer_config_list(
            self.mpc_optimizer_configs, "MotionRetargeterCfg.mpc_optimizer_configs"
        )
        self.num_seeds_local = _integer(
            self.num_seeds_local, "num_seeds_local", minimum=1
        )
        if self.num_control_points is not None:
            self.num_control_points = _integer(
                self.num_control_points, "num_control_points", minimum=_MIN_KNOTS
            )
            if self.num_control_points > _MAX_KNOTS:
                raise value_error(
                    "MotionRetargeterCfg.num_control_points",
                    f"num_control_points must be in [{_MIN_KNOTS}, {_MAX_KNOTS}], "
                    f"got {self.num_control_points}",
                )
        self.steps_per_target = _integer(
            self.steps_per_target, "steps_per_target", minimum=1
        )
        if self.velocity_regularization_weight is not None:
            self.velocity_regularization_weight = _finite_float(
                self.velocity_regularization_weight,
                "velocity_regularization_weight",
                nonnegative=True,
            )
        if self.acceleration_regularization_weight is not None:
            self.acceleration_regularization_weight = _finite_float(
                self.acceleration_regularization_weight,
                "acceleration_regularization_weight",
                nonnegative=True,
            )
        self.collision_activation_distance = _finite_float(
            self.collision_activation_distance,
            "collision_activation_distance",
            nonnegative=True,
        )
        if self.global_ik_num_iters is not None:
            self.global_ik_num_iters = _integer(
                self.global_ik_num_iters, "global_ik_num_iters", minimum=1
            )
        if self.local_ik_num_iters is not None:
            self.local_ik_num_iters = _integer(
                self.local_ik_num_iters, "local_ik_num_iters", minimum=1
            )
        self.mpc_warm_start_num_iters = _integer(
            self.mpc_warm_start_num_iters, "mpc_warm_start_num_iters", minimum=1
        )
        self.mpc_cold_start_num_iters = _integer(
            self.mpc_cold_start_num_iters, "mpc_cold_start_num_iters", minimum=1
        )

        if self.use_mpc:
            raise not_implemented_error(
                "MotionRetargeterCfg.use_mpc",
                "[RUST_BLOCKED_ALGORITHM] MPC retargeting mode is not implemented "
                "in curobo-retarget (axis mapping only); use_mpc=False is accepted",
            )

        if not self.self_collision_check and self.scene_model is None:
            self.load_collision_spheres = False
        if self.self_collision_check and not self.load_collision_spheres:
            raise value_error(
                "MotionRetargeterCfg.load_collision_spheres",
                "load_collision_spheres must be True when self_collision_check is True",
            )
        if self.scene_model is not None and not self.load_collision_spheres:
            raise value_error(
                "MotionRetargeterCfg.load_collision_spheres",
                "load_collision_spheres must be True when scene_model is not None",
            )

    @property
    def tool_frames(self) -> List[str]:
        return list(self.tool_pose_criteria.keys())

    @staticmethod
    def create(
        robot: Union[str, Dict[str, Any]],
        tool_pose_criteria: Dict[str, ToolPoseCriteria],
        num_envs: int = 1,
        use_mpc: bool = False,
        self_collision_check: bool = True,
        scene_model: Optional[Union[str, Dict[str, Any]]] = None,
        optimization_dt: float = 0.05,
        num_seeds_global: int = 64,
        load_collision_spheres: bool = True,
        ik_optimizer_configs: Optional[List[Union[str, Dict[str, Any]]]] = None,
        mpc_optimizer_configs: Optional[List[Union[str, Dict[str, Any]]]] = None,
        num_seeds_local: int = 1,
        num_control_points: Optional[int] = 12,
        steps_per_target: int = 4,
        position_tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        device_cfg: DeviceCfg = DeviceCfg(),
        velocity_regularization_weight: Optional[float] = None,
        acceleration_regularization_weight: Optional[float] = None,
        collision_activation_distance: float = 0.01,
        global_ik_num_iters: Optional[int] = None,
        local_ik_num_iters: Optional[int] = None,
        mpc_warm_start_num_iters: int = 100,
        mpc_cold_start_num_iters: int = 300,
    ) -> "MotionRetargeterCfg":
        """Create a MotionRetargeterCfg from simple arguments."""
        cfg = MotionRetargeterCfg(
            robot=robot,
            tool_pose_criteria=tool_pose_criteria,
            num_envs=num_envs,
            use_mpc=use_mpc,
            self_collision_check=self_collision_check,
            scene_model=scene_model,
            optimization_dt=optimization_dt,
            num_seeds_global=num_seeds_global,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            device_cfg=device_cfg,
            load_collision_spheres=load_collision_spheres,
            ik_optimizer_configs=(
                ["ik/lbfgs_retarget_ik.yml"]
                if ik_optimizer_configs is None
                else ik_optimizer_configs
            ),
            mpc_optimizer_configs=(
                ["mpc/lbfgs_retarget_mpc.yml"]
                if mpc_optimizer_configs is None
                else mpc_optimizer_configs
            ),
            num_seeds_local=num_seeds_local,
            num_control_points=num_control_points,
            steps_per_target=steps_per_target,
            velocity_regularization_weight=velocity_regularization_weight,
            acceleration_regularization_weight=acceleration_regularization_weight,
            collision_activation_distance=collision_activation_distance,
            global_ik_num_iters=global_ik_num_iters,
            local_ik_num_iters=local_ik_num_iters,
            mpc_warm_start_num_iters=mpc_warm_start_num_iters,
            mpc_cold_start_num_iters=mpc_cold_start_num_iters,
        )
        resolve_robot_config(
            cfg.robot,
            cfg.device_cfg,
            load_collision_spheres=cfg.load_collision_spheres,
            num_envs=cfg.num_envs,
        )
        return cfg


_UNSUPPORTED_MPC_MODE = {
    "rust_target": None,
    "status": "EXPLICITLY_UNSUPPORTED",
    "category": "RUST_BLOCKED_ALGORITHM",
    "probe": "probe.retarget.mpc_mode",
}

RETARGETER_FIELD_MAP: Dict[str, Dict[str, Any]] = {
    "robot": {
        "rust_target": "curobo_model::KinematicsModel::from_robot_file",
        "status": "BOUND_TESTED",
    },
    "tool_pose_criteria": {
        "rust_target": "curobo_cost::ToolPoseCriteria",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "num_envs": {
        "rust_target": "curobo_retarget::RetargetConfig.num_envs",
        "status": "BOUND_TESTED",
    },
    "use_mpc": _UNSUPPORTED_MPC_MODE,
    "self_collision_check": {
        "rust_target": "curobo_retarget::RetargetConfig.self_collision_check",
        "status": "RUST_MISSING",
    },
    "scene_model": {
        "rust_target": "curobo_retarget::RetargetConfig.scene_model",
        "status": "RUST_MISSING",
    },
    "optimization_dt": {
        "rust_target": "curobo_retarget::RetargetConfig.optimization_dt",
        "status": "RUST_MISSING",
    },
    "num_seeds_global": {
        "rust_target": "curobo_retarget::RetargetConfig.num_seeds_global",
        "status": "RUST_MISSING",
    },
    "position_tolerance": {
        "rust_target": "curobo_retarget::RetargetConfig.position_tolerance",
        "status": "BOUND_TESTED",
    },
    "orientation_tolerance": {
        "rust_target": "curobo_retarget::RetargetConfig.orientation_tolerance",
        "status": "BOUND_TESTED",
    },
    "device_cfg": {
        "rust_target": "curobo_types::DeviceCfg",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "load_collision_spheres": {
        "rust_target": "curobo_model::KinematicsCfg.load_collision_spheres",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "ik_optimizer_configs": {
        "rust_target": "curobo_retarget::RetargetConfig.ik_optimizer_configs",
        "status": "RUST_MISSING",
    },
    "mpc_optimizer_configs": {
        "rust_target": "curobo_retarget::RetargetConfig.mpc_optimizer_configs",
        "status": "RUST_MISSING",
    },
    "num_seeds_local": {
        "rust_target": "curobo_retarget::RetargetConfig.num_seeds_local",
        "status": "RUST_MISSING",
    },
    "num_control_points": {
        "rust_target": "curobo_retarget::RetargetConfig.num_control_points",
        "status": "RUST_MISSING",
    },
    "steps_per_target": {
        "rust_target": "curobo_retarget::RetargetConfig.steps_per_target",
        "status": "RUST_MISSING",
    },
    "velocity_regularization_weight": {
        "rust_target": "curobo_retarget::RetargetConfig.velocity_regularization_weight",
        "status": "RUST_MISSING",
    },
    "acceleration_regularization_weight": {
        "rust_target": (
            "curobo_retarget::RetargetConfig.acceleration_regularization_weight"
        ),
        "status": "RUST_MISSING",
    },
    "collision_activation_distance": {
        "rust_target": "curobo_retarget::RetargetConfig.collision_activation_distance",
        "status": "RUST_MISSING",
    },
    "global_ik_num_iters": {
        "rust_target": "curobo_retarget::RetargetConfig.global_ik_num_iters",
        "status": "RUST_MISSING",
    },
    "local_ik_num_iters": {
        "rust_target": "curobo_retarget::RetargetConfig.local_ik_num_iters",
        "status": "RUST_MISSING",
    },
    "mpc_warm_start_num_iters": {
        "rust_target": "curobo_retarget::RetargetConfig.mpc_warm_start_num_iters",
        "status": "RUST_MISSING",
    },
    "mpc_cold_start_num_iters": {
        "rust_target": "curobo_retarget::RetargetConfig.mpc_cold_start_num_iters",
        "status": "RUST_MISSING",
    },
}

RETARGETER_CREATE_PARAM_MAP: Dict[str, Dict[str, Any]] = {
    "robot": {
        "rust_target": "curobo_model::KinematicsModel::from_robot_file",
        "status": "BOUND_TESTED",
    },
    "tool_pose_criteria": {
        "rust_target": "curobo_cost::ToolPoseCriteria",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "num_envs": {
        "rust_target": "curobo_retarget::RetargetConfig.num_envs",
        "status": "BOUND_TESTED",
    },
    "use_mpc": _UNSUPPORTED_MPC_MODE,
    "self_collision_check": {
        "rust_target": "curobo_retarget::RetargetConfig.self_collision_check",
        "status": "RUST_MISSING",
    },
    "scene_model": {
        "rust_target": "curobo_retarget::RetargetConfig.scene_model",
        "status": "RUST_MISSING",
    },
    "optimization_dt": {
        "rust_target": "curobo_retarget::RetargetConfig.optimization_dt",
        "status": "RUST_MISSING",
    },
    "num_seeds_global": {
        "rust_target": "curobo_retarget::RetargetConfig.num_seeds_global",
        "status": "RUST_MISSING",
    },
    "load_collision_spheres": {
        "rust_target": "curobo_model::KinematicsCfg.load_collision_spheres",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "ik_optimizer_configs": {
        "rust_target": "curobo_retarget::RetargetConfig.ik_optimizer_configs",
        "status": "RUST_MISSING",
    },
    "mpc_optimizer_configs": {
        "rust_target": "curobo_retarget::RetargetConfig.mpc_optimizer_configs",
        "status": "RUST_MISSING",
    },
    "num_seeds_local": {
        "rust_target": "curobo_retarget::RetargetConfig.num_seeds_local",
        "status": "RUST_MISSING",
    },
    "num_control_points": {
        "rust_target": "curobo_retarget::RetargetConfig.num_control_points",
        "status": "RUST_MISSING",
    },
    "steps_per_target": {
        "rust_target": "curobo_retarget::RetargetConfig.steps_per_target",
        "status": "RUST_MISSING",
    },
    "position_tolerance": {
        "rust_target": "curobo_retarget::RetargetConfig.position_tolerance",
        "status": "BOUND_TESTED",
    },
    "orientation_tolerance": {
        "rust_target": "curobo_retarget::RetargetConfig.orientation_tolerance",
        "status": "BOUND_TESTED",
    },
    "device_cfg": {
        "rust_target": "curobo_types::DeviceCfg",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "velocity_regularization_weight": {
        "rust_target": "curobo_retarget::RetargetConfig.velocity_regularization_weight",
        "status": "RUST_MISSING",
    },
    "acceleration_regularization_weight": {
        "rust_target": (
            "curobo_retarget::RetargetConfig.acceleration_regularization_weight"
        ),
        "status": "RUST_MISSING",
    },
    "collision_activation_distance": {
        "rust_target": "curobo_retarget::RetargetConfig.collision_activation_distance",
        "status": "RUST_MISSING",
    },
    "global_ik_num_iters": {
        "rust_target": "curobo_retarget::RetargetConfig.global_ik_num_iters",
        "status": "RUST_MISSING",
    },
    "local_ik_num_iters": {
        "rust_target": "curobo_retarget::RetargetConfig.local_ik_num_iters",
        "status": "RUST_MISSING",
    },
    "mpc_warm_start_num_iters": {
        "rust_target": "curobo_retarget::RetargetConfig.mpc_warm_start_num_iters",
        "status": "RUST_MISSING",
    },
    "mpc_cold_start_num_iters": {
        "rust_target": "curobo_retarget::RetargetConfig.mpc_cold_start_num_iters",
        "status": "RUST_MISSING",
    },
}

RETARGETER_MEMBER_MAP: Dict[str, Dict[str, Any]] = {
    "tool_frames": {
        "rust_target": "curobo_retarget::RetargetConfig.tool_frames",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "create": {
        "rust_target": "curobo_retarget::RetargetConfig",
        "status": "RUST_CAPABLE_UNBOUND",
    },
}
