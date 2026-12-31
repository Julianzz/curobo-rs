# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Motion retargeter configuration and axis-mapping binding for curobo_py.

``curobo-retarget`` implements single-axis rotation mapping, not Python's
global/local IK or MPC retargeting (T2/T26 divergence). ``MotionRetargeter``
binds that axis-mapping path and labels the divergence; ``use_mpc=True`` and
scene models raise ``NotImplementedError`` with ``[RUST_BLOCKED_ALGORITHM]``,
and the Python config has no mapping specification, so the bound retargeter
runs with no configured mappings and returns the default joint state.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np

from . import _native
from ._compat import as_numpy
from ._errors import not_implemented_error, value_error
from .kinematics import (
    Kinematics,
    RobotCfg,
    _bool,
    _finite_float,
    _integer,
    _string,
    resolve_robot_config,
)
from .types import DeviceCfg, GoalToolPose, JointState, ToolPoseCriteria

__all__ = [
    "GoalToolPose",
    "MotionRetargeter",
    "MotionRetargeterCfg",
    "RetargetResult",
    "SequenceGoalToolPose",
]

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


def _sequence_frames(frames: object, context: str) -> List[str]:
    if not isinstance(frames, (list, tuple)):
        raise value_error(context, f"expected a list of frame names, got {frames!r}")
    names: List[str] = []
    seen: set[str] = set()
    for index, name in enumerate(frames):
        if not isinstance(name, str) or not name:
            raise value_error(
                context,
                f"frame name at index {index} must be a non-empty string, got {name!r}",
            )
        if name in seen:
            raise value_error(context, f"duplicate frame name '{name}'")
        seen.add(name)
        names.append(name)
    return names


@dataclass
class SequenceGoalToolPose:
    """Time-first sequence of goal tool poses ``[F,E,L,G,3/4]``."""

    tool_frames: List[str]
    position: Any
    quaternion: Any

    def __post_init__(self) -> None:
        frames = _sequence_frames(
            self.tool_frames, "SequenceGoalToolPose.tool_frames"
        )
        position = as_numpy(self.position, name="SequenceGoalToolPose.position")
        quaternion = as_numpy(self.quaternion, name="SequenceGoalToolPose.quaternion")
        if position.ndim != 5:
            raise value_error(
                "SequenceGoalToolPose.position",
                "position must be 5D [num_frames, num_envs, num_links, num_goalset, 3], "
                f"got shape {position.shape}",
            )
        if quaternion.ndim != 5:
            raise value_error(
                "SequenceGoalToolPose.quaternion",
                "quaternion must be 5D [num_frames, num_envs, num_links, num_goalset, 4], "
                f"got shape {quaternion.shape}",
            )
        if position.shape[-1] != 3:
            raise value_error(
                "SequenceGoalToolPose.position",
                f"position trailing dimension must be 3, got {position.shape}",
            )
        if quaternion.shape[-1] != 4:
            raise value_error(
                "SequenceGoalToolPose.quaternion",
                f"quaternion trailing dimension must be 4, got {quaternion.shape}",
            )
        if position.shape[2] != len(frames):
            raise value_error(
                "SequenceGoalToolPose.tool_frames",
                f"num_links dim ({position.shape[2]}) != len(tool_frames) ({len(frames)})",
            )
        if position.shape[:4] != quaternion.shape[:4]:
            raise value_error(
                "SequenceGoalToolPose.shape",
                f"position leading shape {position.shape[:4]} != quaternion leading "
                f"shape {quaternion.shape[:4]}",
            )
        object.__setattr__(self, "tool_frames", frames)
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "quaternion", quaternion)

    @property
    def num_frames(self) -> int:
        return int(self.position.shape[0])

    @property
    def num_envs(self) -> int:
        return int(self.position.shape[1])

    @property
    def num_links(self) -> int:
        return int(self.position.shape[2])

    @property
    def num_goalset(self) -> int:
        return int(self.position.shape[3])

    def get_frame(self, t: int) -> GoalToolPose:
        """Return frame ``t`` as a ``GoalToolPose`` with horizon 1."""
        if isinstance(t, bool) or not isinstance(t, (int, np.integer)):
            raise value_error(
                "SequenceGoalToolPose.get_frame",
                f"frame index must be an integer, got {t!r}",
            )
        index = int(t)
        if index < 0 or index >= self.num_frames:
            raise value_error(
                "SequenceGoalToolPose.get_frame",
                f"frame {index} outside sequence of {self.num_frames} frames",
            )
        position = np.expand_dims(np.asarray(self.position)[index], axis=0)
        quaternion = np.expand_dims(np.asarray(self.quaternion)[index], axis=0)
        return GoalToolPose(
            tool_frames=list(self.tool_frames),
            position=np.ascontiguousarray(position, dtype=np.float32),
            quaternion=np.ascontiguousarray(quaternion, dtype=np.float32),
        )

    def clone(self) -> "SequenceGoalToolPose":
        return SequenceGoalToolPose(
            tool_frames=list(self.tool_frames),
            position=np.ascontiguousarray(self.position, dtype=np.float32).copy(),
            quaternion=np.ascontiguousarray(self.quaternion, dtype=np.float32).copy(),
        )

    @property
    def device(self) -> Any:
        if isinstance(self.position, np.ndarray):
            return "cpu"
        return getattr(self.position, "device", "cpu")


@dataclass
class RetargetResult:
    """Result returned by ``MotionRetargeter.solve_frame`` / ``solve_sequence``."""

    joint_state: JointState
    trajectory: Optional[JointState] = None


def _align_retarget_frames(
    frames: List[str],
    expected: List[str],
    position: np.ndarray,
    quaternion: np.ndarray,
    context: str,
) -> tuple[List[str], np.ndarray, np.ndarray]:
    if frames == expected:
        return list(expected), position, quaternion
    if len(frames) == len(expected) and set(frames) == set(expected):
        order = [frames.index(name) for name in expected]
        return (
            list(expected),
            np.ascontiguousarray(position[:, :, order, :, :], dtype=np.float32),
            np.ascontiguousarray(quaternion[:, :, order, :, :], dtype=np.float32),
        )
    raise value_error(
        context,
        f"tool_frames {frames} do not match motion retargeter tool frames {expected}",
    )


class MotionRetargeter:
    """Axis-mapping retargeter over ``curobo-retarget``.

    The Rust backend maps single-axis link rotations to configured joints; it
    is not Python's warm-started global/local IK or MPC retargeter. The Python
    ``MotionRetargeterCfg`` carries no mapping specification, so this binding
    runs with no configured mappings and returns the default joint state for
    every env/frame without claiming pose tracking or collision checking.
    """

    def __init__(self, config: MotionRetargeterCfg) -> None:
        if not isinstance(config, MotionRetargeterCfg):
            raise value_error(
                "MotionRetargeter.config",
                f"expected a MotionRetargeterCfg, got {type(config).__name__}",
            )
        if config.use_mpc:
            raise not_implemented_error(
                "MotionRetargeter.use_mpc",
                "[RUST_BLOCKED_ALGORITHM] MPC retargeting mode is not implemented in "
                "curobo-retarget (axis mapping only); use_mpc=False is accepted",
            )
        if config.scene_model is not None:
            raise not_implemented_error(
                "MotionRetargeter.scene_model",
                "[RUST_BLOCKED_ALGORITHM] scene collision worlds are not wired into the "
                "axis-mapping curobo-retarget backend; create the config with "
                "scene_model=None",
            )
        self._config = config
        robot_config = resolve_robot_config(
            config.robot,
            config.device_cfg,
            load_collision_spheres=config.load_collision_spheres,
            num_envs=config.num_envs,
        )
        self._robot_config = robot_config
        kinematics_config = robot_config.kinematics.kinematics_config
        cspace = kinematics_config.cspace
        joint_names = list(kinematics_config.joint_names)
        default_positions = (
            np.zeros((len(joint_names),), dtype=np.float32)
            if cspace is None or cspace.default_joint_position is None
            else np.ascontiguousarray(cspace.default_joint_position, dtype=np.float32)
        )
        self._native = _native.NativeMotionRetargeter(
            int(config.num_envs),
            joint_names,
            default_positions,
            float(config.position_tolerance),
            float(config.orientation_tolerance),
        )
        self._kinematics: Optional[Kinematics] = None
        self._tool_frames = list(config.tool_frames)
        self._prev_solution: Optional[np.ndarray] = None

    def _check_tool_frames(
        self,
        frames: List[str],
        position: Any,
        quaternion: Any,
        context: str,
    ) -> tuple[List[str], np.ndarray, np.ndarray]:
        position_array = as_numpy(position, name=f"{context}.position")
        quaternion_array = as_numpy(quaternion, name=f"{context}.quaternion")
        return _align_retarget_frames(
            list(frames),
            self._tool_frames,
            position_array,
            quaternion_array,
            context,
        )

    @property
    def joint_names(self) -> List[str]:
        """Joint names in configured joint order."""
        return list(self._native.joint_names())

    @property
    def action_dim(self) -> int:
        """Number of commanded joints."""
        return len(self.joint_names)

    @property
    def tool_frames(self) -> List[str]:
        """Configured tracked tool frame names."""
        return list(self._tool_frames)

    @property
    def kinematics(self) -> Kinematics:
        """Forward-kinematics facade for the configured robot model."""
        if self._kinematics is None:
            self._kinematics = Kinematics(self._robot_config.kinematics)
        return self._kinematics

    @property
    def default_joint_state(self) -> JointState:
        """Default joint state from the bound ``RetargetConfig`` defaults."""
        return JointState.from_position(
            np.ascontiguousarray(self._native.default_positions(), dtype=np.float32),
            joint_names=self.joint_names,
        )

    @property
    def num_dof(self) -> int:
        """Deprecated alias for ``action_dim``."""
        return self.action_dim

    @property
    def config(self) -> MotionRetargeterCfg:
        """Configuration passed to the constructor."""
        return self._config

    def reset(self) -> None:
        """Clear the recorded previous output and the native retargeter state."""
        self._native.reset()
        self._prev_solution = None

    def solve_frame(self, goal_tool_poses: GoalToolPose) -> RetargetResult:
        """Solve one frame with the axis-mapping path and return ``[B, D]`` joints."""
        if not isinstance(goal_tool_poses, GoalToolPose):
            raise value_error(
                "MotionRetargeter.solve_frame",
                f"expected a GoalToolPose, got {type(goal_tool_poses).__name__}",
            )
        frames, position, quaternion = self._check_tool_frames(
            list(goal_tool_poses.tool_frames),
            goal_tool_poses.position,
            goal_tool_poses.quaternion,
            "MotionRetargeter.solve_frame",
        )
        raw = self._native.solve_frame(frames, position, quaternion)
        joint_position = np.ascontiguousarray(raw, dtype=np.float32)
        joint_state = JointState.from_position(
            joint_position, joint_names=self.joint_names
        )
        self._prev_solution = joint_position.copy()
        return RetargetResult(joint_state=joint_state)

    def solve_sequence(self, tool_poses: SequenceGoalToolPose) -> RetargetResult:
        """Solve a time-first sequence to ``[num_envs, num_frames, num_dof]`` joints."""
        if not isinstance(tool_poses, SequenceGoalToolPose):
            raise value_error(
                "MotionRetargeter.solve_sequence",
                f"expected a SequenceGoalToolPose, got {type(tool_poses).__name__}",
            )
        self.reset()
        frames, position, quaternion = self._check_tool_frames(
            list(tool_poses.tool_frames),
            tool_poses.position,
            tool_poses.quaternion,
            "MotionRetargeter.solve_sequence",
        )
        raw = self._native.solve_sequence(frames, position, quaternion)
        joint_position = np.ascontiguousarray(raw, dtype=np.float32)
        joint_state = JointState.from_position(
            joint_position, joint_names=self.joint_names
        )
        if joint_position.ndim == 3 and joint_position.shape[1] > 0:
            self._prev_solution = joint_position[:, -1, :].copy()
        return RetargetResult(joint_state=joint_state)
