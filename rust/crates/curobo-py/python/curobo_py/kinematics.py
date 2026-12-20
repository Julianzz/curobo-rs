# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kinematics configuration for curobo_py.

``KinematicsCfg`` mirrors the public cuRobo configuration dataclass and its
factories without constructing a solver or a torch tensor.  Robot YAML files
and the referenced URDF are loaded through the Rust YAML reader and a small
stdlib URDF parser; URDF assets are resolved only when joint limits or a
derived c-space are requested.
"""

from __future__ import annotations

import copy
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from ._errors import not_implemented_error, value_error
from .config_io import is_file_xrdf, load_yaml
from .content import get_assets_path, get_robot_configs_path, get_robot_path
from .types import ContentPath, DeviceCfg

__all__ = ["KinematicsCfg"]


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _finite_float(
    value: object,
    name: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    if not _is_number(value):
        raise value_error(name, f"expected a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise value_error(name, f"expected a finite number, got {value!r}")
    if positive and number <= 0.0:
        raise value_error(name, f"must be positive, got {value!r}")
    if nonnegative and number < 0.0:
        raise value_error(name, f"must be non-negative, got {value!r}")
    return number


def _integer(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise value_error(name, f"expected an integer, got {value!r}")
    number = int(value)
    if number < minimum:
        raise value_error(name, f"must be at least {minimum}, got {value!r}")
    return number


def _bool(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise value_error(name, f"expected a bool, got {value!r}")
    return bool(value)


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise value_error(name, f"expected a non-empty string, got {value!r}")
    return value


def _string_list(value: object, name: str, *, allow_empty: bool = True) -> List[str]:
    if not isinstance(value, (list, tuple)):
        raise value_error(name, f"expected a list of strings, got {value!r}")
    names: List[str] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise value_error(name, f"entry {index} must be a non-empty string, got {item!r}")
        if item in seen:
            raise value_error(name, f"duplicate entry {item!r}")
        seen.add(item)
        names.append(item)
    if not allow_empty and not names:
        raise value_error(name, "must contain at least one entry")
    return names


def _float32_array(value: object, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise value_error(name, f"could not convert to a numeric array: {error}") from error
    if array.dtype.kind not in ("f",):
        raise value_error(name, f"expected a numeric array, got dtype {array.dtype}")
    if not bool(np.isfinite(array).all()):
        raise value_error(name, "contains a non-finite value")
    return np.ascontiguousarray(array, dtype=np.float32)


def _per_joint(
    value: object,
    joint_names: List[str],
    name: str,
    *,
    allow_none: bool = False,
) -> Optional[np.ndarray]:
    count = len(joint_names)
    if value is None:
        if allow_none:
            return None
        raise value_error(name, "must be provided")
    if _is_number(value):
        number = _finite_float(value, name)
        return np.full((count,), number, dtype=np.float32)
    if isinstance(value, (list, tuple, np.ndarray)):
        flat = list(value) if not isinstance(value, np.ndarray) else list(value.reshape(-1))
        if len(flat) == 1 and count != 1:
            number = _finite_float(flat[0], name)
            return np.full((count,), number, dtype=np.float32)
        if len(flat) != count:
            raise value_error(
                name,
                f"expected {count} values for {len(joint_names)} joints, got {len(flat)}",
            )
        array = np.asarray(
            [_finite_float(item, f"{name}[{index}]") for index, item in enumerate(flat)],
            dtype=np.float32,
        )
        return np.ascontiguousarray(array, dtype=np.float32)
    raise value_error(name, f"expected a number or list of numbers, got {value!r}")


@dataclass
class CSpaceParams:
    """Configuration-space parameters parsed from a robot configuration."""

    joint_names: List[str]
    default_joint_position: Optional[np.ndarray] = None
    cspace_distance_weight: Optional[np.ndarray] = None
    null_space_weight: Optional[np.ndarray] = None
    null_space_maximum_distance: Optional[np.ndarray] = None
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    max_acceleration: np.ndarray = None  # type: ignore[assignment]
    max_jerk: np.ndarray = None  # type: ignore[assignment]
    velocity_scale: np.ndarray = None  # type: ignore[assignment]
    acceleration_scale: np.ndarray = None  # type: ignore[assignment]
    jerk_scale: np.ndarray = None  # type: ignore[assignment]
    position_limit_clip: np.ndarray = None  # type: ignore[assignment]

    @classmethod
    def from_dict(cls, data: Dict[str, Any], device_cfg: DeviceCfg) -> "CSpaceParams":
        if not isinstance(data, dict):
            raise value_error("CSpaceParams", f"expected a dictionary, got {type(data).__name__}")
        values = copy.deepcopy(data)
        if "joint_names" not in values:
            raise value_error("CSpaceParams", "missing required field 'joint_names'")
        joint_names = _string_list(values.pop("joint_names"), "cspace.joint_names", allow_empty=False)
        provided_device = values.pop("device_cfg", None)
        if provided_device is not None and not isinstance(provided_device, DeviceCfg):
            raise value_error("cspace.device_cfg", "must be a DeviceCfg instance")
        device = provided_device if provided_device is not None else device_cfg
        known = {
            "default_joint_position",
            "cspace_distance_weight",
            "null_space_weight",
            "null_space_maximum_distance",
            "max_acceleration",
            "max_jerk",
            "velocity_scale",
            "acceleration_scale",
            "jerk_scale",
            "position_limit_clip",
        }
        unknown = sorted(set(values) - known)
        if unknown:
            raise TypeError(f"CSpaceParams got unexpected fields: {unknown}")
        params = cls(joint_names=joint_names, device_cfg=device)
        params.default_joint_position = _per_joint(
            values.get("default_joint_position"),
            joint_names,
            "cspace.default_joint_position",
            allow_none=True,
        )
        params.cspace_distance_weight = _per_joint(
            values.get("cspace_distance_weight"),
            joint_names,
            "cspace.cspace_distance_weight",
            allow_none=True,
        )
        params.null_space_weight = _per_joint(
            values.get("null_space_weight"),
            joint_names,
            "cspace.null_space_weight",
            allow_none=True,
        )
        params.null_space_maximum_distance = _per_joint(
            values.get("null_space_maximum_distance"),
            joint_names,
            "cspace.null_space_maximum_distance",
            allow_none=True,
        )
        if (
            params.null_space_maximum_distance is None
            and params.null_space_weight is not None
        ):
            params.null_space_maximum_distance = np.full(
                (len(joint_names),), 0.1, dtype=np.float32
            )
        params.max_acceleration = _per_joint(
            values.get("max_acceleration", 10.0),
            joint_names,
            "cspace.max_acceleration",
        )
        params.max_jerk = _per_joint(
            values.get("max_jerk", 500.0),
            joint_names,
            "cspace.max_jerk",
        )
        params.velocity_scale = _per_joint(
            values.get("velocity_scale", 1.0),
            joint_names,
            "cspace.velocity_scale",
        )
        params.acceleration_scale = _per_joint(
            values.get("acceleration_scale", 1.0),
            joint_names,
            "cspace.acceleration_scale",
        )
        params.jerk_scale = _per_joint(
            values.get("jerk_scale", 1.0),
            joint_names,
            "cspace.jerk_scale",
        )
        params.position_limit_clip = _per_joint(
            values.get("position_limit_clip", 0.0),
            joint_names,
            "cspace.position_limit_clip",
            allow_none=False,
        )
        if params.position_limit_clip is not None and np.any(params.position_limit_clip < 0.0):
            raise value_error("cspace.position_limit_clip", "must be non-negative")
        return params

    def clone(self) -> "CSpaceParams":
        return copy.deepcopy(self)

    def inplace_reindex(self, joint_names: List[str]) -> None:
        indices: List[int] = []
        for name in joint_names:
            if name not in self.joint_names:
                raise value_error(
                    "CSpaceParams.inplace_reindex",
                    f"joint '{name}' not in cspace joint names",
                )
            indices.append(self.joint_names.index(name))
        for attr in (
            "default_joint_position",
            "cspace_distance_weight",
            "null_space_weight",
            "null_space_maximum_distance",
            "max_acceleration",
            "max_jerk",
            "velocity_scale",
            "acceleration_scale",
            "jerk_scale",
            "position_limit_clip",
        ):
            value = getattr(self, attr)
            if value is not None:
                setattr(self, attr, np.ascontiguousarray(value[indices], dtype=np.float32))
        self.joint_names = [self.joint_names[index] for index in indices]


@dataclass
class JointLimits:
    """Joint limits for the active joints, in active joint order."""

    joint_names: List[str]
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    jerk: np.ndarray
    effort: Optional[np.ndarray] = None
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)

    def __post_init__(self) -> None:
        names = _string_list(self.joint_names, "JointLimits.joint_names", allow_empty=False)
        self.joint_names = names
        dof = len(names)
        for name in ("position", "velocity", "acceleration", "jerk"):
            array = _float32_array(getattr(self, name), f"JointLimits.{name}")
            if array.shape != (2, dof):
                raise value_error(
                    f"JointLimits.{name}",
                    f"expected shape (2, {dof}), got {array.shape}",
                )
            setattr(self, name, array)
        if self.effort is not None:
            effort = _float32_array(self.effort, "JointLimits.effort")
            if effort.shape != (2, dof):
                raise value_error(
                    "JointLimits.effort", f"expected shape (2, {dof}), got {effort.shape}"
                )
            self.effort = effort
        for name in ("position", "velocity", "acceleration", "jerk"):
            array = getattr(self, name)
            if np.any(array[0, :] >= array[1, :]):
                raise value_error(
                    f"JointLimits.{name}", "lower limits must be less than upper limits"
                )
        if self.effort is not None and np.any(self.effort[0, :] > self.effort[1, :]):
            raise value_error("JointLimits.effort", "lower limits must not exceed upper limits")
        if not isinstance(self.device_cfg, DeviceCfg):
            raise value_error("JointLimits.device_cfg", "must be a DeviceCfg instance")

    @property
    def position_lower_limits(self) -> np.ndarray:
        return self.position[0, :]

    @property
    def position_upper_limits(self) -> np.ndarray:
        return self.position[1, :]


@dataclass
class SelfCollisionKinematicsCfg:
    """Raw self-collision configuration carried by a kinematics config."""

    num_spheres: int = 0
    sphere_padding: Optional[np.ndarray] = None
    collision_pairs: Optional[np.ndarray] = None
    self_collision_buffer: Optional[Any] = None
    self_collision_ignore: Optional[Dict[str, List[str]]] = None


@dataclass
class RobotParser:
    """Parsed robot description reference used by the kinematics config."""

    urdf_path: Optional[str] = None
    mesh_root: str = ""
    extra_links: Optional[Dict[str, Any]] = None
    load_meshes: bool = False


@dataclass
class KinematicsParams:
    """Robot kinematics parameters exposed to :class:`KinematicsCfg`."""

    tool_frames: List[str]
    joint_limits: Optional[JointLimits] = None
    non_fixed_joint_names: List[str] = field(default_factory=list)
    num_dof: int = 0
    joint_names: List[str] = field(default_factory=list)
    cspace: Optional[CSpaceParams] = None
    base_link: str = "base_link"
    urdf_path: Optional[str] = None
    mesh_link_names: List[str] = field(default_factory=list)
    lock_jointstate: Optional[Dict[str, float]] = None
    mimic_joints: Optional[dict] = None
    link_name_to_idx_map: Optional[Dict[str, int]] = None
    total_spheres: int = 0
    generator_config: Optional["KinematicsLoaderCfg"] = None
    _limits_error: Optional[str] = field(default=None, repr=False)

    def make_contiguous(self) -> "KinematicsParams":
        if self.cspace is not None:
            for attr in (
                "default_joint_position",
                "cspace_distance_weight",
                "null_space_weight",
                "null_space_maximum_distance",
                "max_acceleration",
                "max_jerk",
                "velocity_scale",
                "acceleration_scale",
                "jerk_scale",
                "position_limit_clip",
            ):
                value = getattr(self.cspace, attr, None)
                if value is not None:
                    setattr(self.cspace, attr, np.ascontiguousarray(value, dtype=np.float32))
        return self


@dataclass
class KinematicsLoaderCfg:
    """Robot representation generator configuration parsed from YAML or a dict."""

    base_link: str
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    tool_frames: Optional[List[str]] = None
    collision_link_names: Optional[List[str]] = None
    collision_spheres: Union[None, str, Dict[str, Any]] = None
    collision_sphere_buffer: Union[float, Dict[str, float]] = 0.0
    self_collision_buffer: Optional[Dict[str, float]] = None
    self_collision_ignore: Optional[Dict[str, List[str]]] = None
    debug: Optional[Dict[str, Any]] = None
    asset_root_path: str = ""
    mesh_link_names: Optional[List[str]] = None
    grasp_contact_link_names: Optional[List[str]] = None
    load_tool_frames_with_mesh: bool = False
    urdf_path: Optional[str] = None
    lock_joints: Optional[Dict[str, float]] = None
    extra_links: Optional[Dict[str, Any]] = None
    add_object_link: bool = False
    use_external_assets: bool = False
    external_asset_path: Optional[str] = None
    external_robot_configs_path: Optional[str] = None
    extra_collision_spheres: Optional[Dict[str, int]] = None
    load_collision_spheres: bool = True
    num_envs: int = 1
    cspace: Union[None, CSpaceParams, Dict[str, Any]] = None
    load_meshes: bool = False
    use_global_cumul: bool = True
    format_version: float = 2.0

    def __post_init__(self) -> None:
        self.base_link = _string(self.base_link, "base_link")
        if not isinstance(self.device_cfg, DeviceCfg):
            raise value_error("KinematicsLoaderCfg.device_cfg", "must be a DeviceCfg instance")
        self.num_envs = _integer(self.num_envs, "num_envs", minimum=1)
        self.load_meshes = _bool(self.load_meshes, "load_meshes")
        self.use_global_cumul = _bool(self.use_global_cumul, "use_global_cumul")
        self.load_tool_frames_with_mesh = _bool(
            self.load_tool_frames_with_mesh, "load_tool_frames_with_mesh"
        )
        self.load_collision_spheres = _bool(
            self.load_collision_spheres, "load_collision_spheres"
        )
        self.add_object_link = _bool(self.add_object_link, "add_object_link")
        self.use_external_assets = _bool(self.use_external_assets, "use_external_assets")
        self.format_version = _finite_float(self.format_version, "format_version")
        if self.asset_root_path is None:
            self.asset_root_path = ""
        if not isinstance(self.asset_root_path, str):
            raise value_error("asset_root_path", "must be a string")
        if self.urdf_path is not None:
            if not isinstance(self.urdf_path, str) or not self.urdf_path:
                raise value_error("urdf_path", f"must be a non-empty string, got {self.urdf_path!r}")
        if self.collision_sphere_buffer is None:
            self.collision_sphere_buffer = 0.0
        if _is_number(self.collision_sphere_buffer):
            self.collision_sphere_buffer = _finite_float(
                self.collision_sphere_buffer, "collision_sphere_buffer"
            )
        elif isinstance(self.collision_sphere_buffer, dict):
            for name, value in self.collision_sphere_buffer.items():
                if not isinstance(name, str) or not name:
                    raise value_error("collision_sphere_buffer", "keys must be link names")
                _finite_float(value, f"collision_sphere_buffer[{name}]")
        else:
            raise value_error(
                "collision_sphere_buffer", "must be a number or per-link mapping"
            )
        if self.self_collision_buffer is not None:
            if not isinstance(self.self_collision_buffer, dict):
                raise value_error("self_collision_buffer", "must be a mapping or None")
            for name, value in self.self_collision_buffer.items():
                if not isinstance(name, str) or not name:
                    raise value_error("self_collision_buffer", "keys must be link names")
                _finite_float(value, f"self_collision_buffer[{name}]")
        if self.self_collision_ignore is not None:
            if not isinstance(self.self_collision_ignore, dict):
                raise value_error("self_collision_ignore", "must be a mapping or None")
            for name, links in self.self_collision_ignore.items():
                if not isinstance(name, str) or not name:
                    raise value_error("self_collision_ignore", "keys must be link names")
                _string_list(links, f"self_collision_ignore[{name}]")
        if self.mesh_link_names is None:
            self.mesh_link_names = []
        else:
            self.mesh_link_names = _string_list(self.mesh_link_names, "mesh_link_names")
        if self.grasp_contact_link_names is not None:
            self.grasp_contact_link_names = _string_list(
                self.grasp_contact_link_names, "grasp_contact_link_names"
            )
        if self.extra_collision_spheres is not None:
            if not isinstance(self.extra_collision_spheres, dict):
                raise value_error("extra_collision_spheres", "must be a mapping or None")
            for name, count in self.extra_collision_spheres.items():
                if not isinstance(name, str) or not name:
                    raise value_error("extra_collision_spheres", "keys must be link names")
                _integer(count, f"extra_collision_spheres[{name}]", minimum=0)
        if self.extra_links is not None:
            if not isinstance(self.extra_links, dict):
                raise value_error("extra_links", "must be a mapping or None")
            for name, link in self.extra_links.items():
                if not isinstance(name, str) or not name:
                    raise value_error("extra_links", "keys must be link names")
                if not isinstance(link, dict):
                    raise value_error(
                        f"extra_links[{name}]", f"expected a mapping, got {type(link).__name__}"
                    )
        if self.load_tool_frames_with_mesh:
            if self.mesh_link_names is None:
                raise value_error("mesh_link_names", "must be specified with load_tool_frames_with_mesh")
            if self.tool_frames is None:
                self.tool_frames = list(self.mesh_link_names)
            else:
                frames = _string_list(self.tool_frames, "tool_frames")
                for name in self.mesh_link_names:
                    if name not in frames:
                        frames.append(name)
                self.tool_frames = frames
        if self.tool_frames is None:
            raise value_error("KinematicsLoaderCfg", "tool_frames must be specified")
        self.tool_frames = _string_list(self.tool_frames, "tool_frames", allow_empty=False)

        if self.lock_joints is not None:
            if not isinstance(self.lock_joints, dict):
                raise value_error("lock_joints", "must be a mapping or None")
            locked: Dict[str, float] = {}
            for name, value in self.lock_joints.items():
                if not isinstance(name, str) or not name:
                    raise value_error("lock_joints", "keys must be joint names")
                locked[name] = _finite_float(value, f"lock_joints[{name}]")
            self.lock_joints = locked

        if self.collision_link_names is None:
            self.collision_link_names = []
        else:
            self.collision_link_names = _string_list(
                self.collision_link_names, "collision_link_names"
            )
        if self.collision_spheres is not None:
            if isinstance(self.collision_spheres, str):
                client = Path(self.collision_spheres).expanduser()
                if not client.is_absolute():
                    client = get_robot_configs_path() / client
                data = load_yaml(str(client))
                if not isinstance(data, dict) or "collision_spheres" not in data:
                    raise value_error(
                        "collision_spheres",
                        f"file '{client}' does not contain a collision_spheres mapping",
                    )
                self.collision_spheres = copy.deepcopy(data["collision_spheres"])
            if not isinstance(self.collision_spheres, dict):
                raise value_error("collision_spheres", "must be a mapping, path or None")
        if self.collision_spheres is None and self.collision_link_names:
            raise value_error(
                "collision_link_names",
                "collision link names are provided without robot collision spheres",
            )
        if not self.load_collision_spheres:
            self.collision_spheres = None
            self.collision_link_names = []
            self.extra_collision_spheres = None

        if self.cspace is not None and not isinstance(self.cspace, CSpaceParams):
            self.cspace = CSpaceParams.from_dict(self.cspace, self.device_cfg)
        elif isinstance(self.cspace, CSpaceParams):
            if not isinstance(self.cspace.device_cfg, DeviceCfg):
                raise value_error("cspace.device_cfg", "must be a DeviceCfg instance")


def _resolve_urdf_path(config: KinematicsLoaderCfg) -> Path:
    urdf_path = config.urdf_path
    if not urdf_path:
        raise value_error("urdf_path", "URDF path is required to resolve joint limits")
    candidate = Path(urdf_path).expanduser()
    if candidate.is_absolute():
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"URDF file does not exist: '{candidate}'")
    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.is_file():
        return cwd_candidate
    if config.external_asset_path:
        root = Path(config.external_asset_path).expanduser()
    else:
        try:
            root = get_assets_path()
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"could not resolve URDF '{urdf_path}': {error}"
            ) from error
    resolved = root / candidate
    if resolved.is_file():
        return resolved
    raise FileNotFoundError(
        f"URDF file not found: '{resolved}' (resolved from urdf_path '{urdf_path}' and "
        f"assets root '{root}')"
    )


def _parse_urdf_joints(urdf_path: Path) -> Dict[str, Dict[str, Any]]:
    try:
        tree = ET.parse(str(urdf_path))
    except (ET.ParseError, OSError) as error:
        raise value_error("URDF", f"could not parse '{urdf_path}': {error}") from error
    root = tree.getroot()
    joints: Dict[str, Dict[str, Any]] = {}
    for joint in root.findall("joint"):
        name = joint.get("name")
        joint_type = joint.get("type")
        if not name or not joint_type:
            continue
        limit = joint.find("limit")

        def attr(key: str, default: Optional[float] = None) -> Optional[float]:
            if limit is None:
                return default
            raw = limit.get(key)
            if raw is None:
                return default
            try:
                return float(raw)
            except ValueError as error:
                raise value_error(
                    "URDF", f"joint '{name}' has invalid '{key}' limit {raw!r}"
                ) from error

        if joint_type == "continuous":
            lower = -3.14 * 2.0
            upper = 3.14 * 2.0
            velocity = attr("velocity", 100.0)
            effort = attr("effort", 100.0)
        elif joint_type in ("revolute", "prismatic"):
            if limit is None:
                raise value_error(
                    "URDF",
                    f"Joint {name} of type {joint_type} has no <limit> element, "
                    "which is required for revolute and prismatic joints.",
                )
            lower = attr("lower")
            upper = attr("upper")
            if lower is None or upper is None:
                raise value_error(
                    "URDF", f"joint '{name}' is missing lower/upper limits in <limit>"
                )
            velocity = attr("velocity", 100.0)
            effort = attr("effort", 100.0)
        elif joint_type == "fixed":
            lower = upper = 0.0
            velocity = 0.0
            effort = 0.0
        else:
            continue
        joints[name] = {
            "type": joint_type,
            "lower": float(lower),
            "upper": float(upper),
            "velocity": float(velocity if velocity is not None else 100.0),
            "effort": float(effort if effort is not None else 100.0),
        }
    return joints


def _movable_joint_names(urdf_path: Path) -> List[str]:
    return [
        name
        for name, entry in _parse_urdf_joints(urdf_path).items()
        if entry["type"] != "fixed"
    ]


def _build_joint_limits(
    kinematics: KinematicsParams, config: KinematicsLoaderCfg
) -> JointLimits:
    cspace = kinematics.cspace
    if cspace is None:
        raise value_error("KinematicsCfg", "cspace is required to build joint limits")
    urdf_path = _resolve_urdf_path(config)
    joints = _parse_urdf_joints(urdf_path)
    names = list(kinematics.joint_names)
    lower: List[float] = []
    upper: List[float] = []
    velocity: List[float] = []
    effort: List[float] = []
    for name in names:
        entry = joints.get(name)
        if entry is None:
            raise value_error("URDF", f"Joint '{name}' not found in URDF '{urdf_path}'")
        if entry["type"] == "fixed":
            raise value_error("URDF", f"Joint '{name}' is fixed in URDF '{urdf_path}'")
        clip = float(cspace.position_limit_clip[len(lower)])
        lower.append(entry["lower"] + clip)
        upper.append(entry["upper"] - clip)
        velocity.append(entry["velocity"])
        effort.append(entry["effort"])
    position = np.asarray([lower, upper], dtype=np.float32)
    velocity_arr = np.asarray(
        [
            [-value * float(scale) for value, scale in zip(velocity, cspace.velocity_scale)],
            [value * float(scale) for value, scale in zip(velocity, cspace.velocity_scale)],
        ],
        dtype=np.float32,
    )
    acceleration_arr = np.asarray(
        [
            [
                -float(value) * float(scale)
                for value, scale in zip(cspace.max_acceleration, cspace.acceleration_scale)
            ],
            [
                float(value) * float(scale)
                for value, scale in zip(cspace.max_acceleration, cspace.acceleration_scale)
            ],
        ],
        dtype=np.float32,
    )
    jerk_arr = np.asarray(
        [
            [
                -float(value) * float(scale)
                for value, scale in zip(cspace.max_jerk, cspace.jerk_scale)
            ],
            [
                float(value) * float(scale)
                for value, scale in zip(cspace.max_jerk, cspace.jerk_scale)
            ],
        ],
        dtype=np.float32,
    )
    effort_arr = np.asarray(
        [[-value for value in effort], [value for value in effort]], dtype=np.float32
    )
    return JointLimits(
        joint_names=names,
        position=position,
        velocity=velocity_arr,
        acceleration=acceleration_arr,
        jerk=jerk_arr,
        effort=effort_arr,
        device_cfg=config.device_cfg,
    )


@dataclass
class DynamicsCfg:
    """Minimal dynamics configuration reference carried by ``RobotCfg``."""

    kinematics_config: Optional[KinematicsParams] = None
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)


@dataclass
class RobotCfg:
    """Resolved robot configuration combining kinematics and optional dynamics."""

    kinematics: "KinematicsCfg"
    dynamics: Optional[DynamicsCfg] = None
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    name: Optional[str] = None
    config_path: Optional[str] = None
    raw_data: Optional[Dict[str, Any]] = field(default=None, repr=False)

    @staticmethod
    def create(
        data: Union[Dict[str, Any], "RobotCfg"],
        device_cfg: DeviceCfg = DeviceCfg(),
        load_collision_spheres: bool = True,
        num_envs: int = 1,
    ) -> "RobotCfg":
        if isinstance(data, RobotCfg):
            return data
        if not isinstance(data, dict):
            raise value_error(
                "RobotCfg.create",
                f"expected a robot configuration dict or RobotCfg, got {type(data).__name__}",
            )
        if not isinstance(device_cfg, DeviceCfg):
            raise value_error("RobotCfg.create", "device_cfg must be a DeviceCfg instance")
        _bool(load_collision_spheres, "load_collision_spheres")
        _integer(num_envs, "num_envs", minimum=1)
        data_dict = copy.deepcopy(data)
        if "robot_cfg" in data_dict:
            nested = data_dict["robot_cfg"]
            if not isinstance(nested, dict):
                raise value_error("RobotCfg.create", "'robot_cfg' must be a mapping")
            data_dict = copy.deepcopy(nested)
        if "kinematics" not in data_dict or not isinstance(data_dict["kinematics"], dict):
            raise value_error("RobotCfg.create", "missing 'kinematics' mapping in robot configuration")
        kinematics_dict = copy.deepcopy(data_dict["kinematics"])
        kinematics_dict["device_cfg"] = device_cfg
        kinematics_dict["load_collision_spheres"] = bool(load_collision_spheres)
        kinematics_dict["num_envs"] = int(num_envs)
        loader_cfg = KinematicsLoaderCfg(**kinematics_dict)
        kinematics = KinematicsCfg.from_config(loader_cfg)
        load_dynamics = data_dict.pop("load_dynamics", False)
        _bool(load_dynamics, "load_dynamics")
        dynamics = (
            DynamicsCfg(
                kinematics_config=kinematics.kinematics_config,
                device_cfg=device_cfg,
            )
            if load_dynamics
            else None
        )
        data_dict.pop("kinematics", None)
        extra = sorted(set(data_dict) - {"dynamics", "device_cfg"})
        if extra:
            raise TypeError(f"RobotCfg got unexpected fields: {extra}")
        return RobotCfg(
            kinematics=kinematics,
            dynamics=dynamics,
            device_cfg=device_cfg,
            raw_data=copy.deepcopy(data),
        )

    @staticmethod
    def from_basic(
        urdf_path: str,
        base_link: str,
        tool_frames: List[str],
        device_cfg: DeviceCfg = DeviceCfg(),
        load_dynamics: bool = False,
    ) -> "RobotCfg":
        kinematics = KinematicsCfg.from_basic_urdf(
            urdf_path=urdf_path,
            base_link=base_link,
            tool_frames=tool_frames,
            device_cfg=device_cfg,
        )
        dynamics = (
            DynamicsCfg(
                kinematics_config=kinematics.kinematics_config,
                device_cfg=device_cfg,
            )
            if load_dynamics
            else None
        )
        return RobotCfg(kinematics=kinematics, dynamics=dynamics, device_cfg=device_cfg)

    @property
    def cspace(self) -> Optional[CSpaceParams]:
        return self.kinematics.cspace


def _load_robot_yaml_from_content_path(content_path: ContentPath) -> Dict[str, Any]:
    if isinstance(content_path, str) or not isinstance(content_path, ContentPath):
        raise value_error(
            "KinematicsCfg.from_content_path",
            "content_path should be of type ContentPath",
        )
    config_path = content_path.get_robot_configuration_path()
    if config_path is None:
        raise value_error("ContentPath", "No Robot configuration file found")
    if is_file_xrdf(str(config_path)):
        raise not_implemented_error(
            "KinematicsCfg.from_content_path",
            "XRDF robot configurations require conversion that is not available in stage 1; "
            "pass a YAML robot configuration instead",
        )
    data = load_yaml(str(config_path))
    if not isinstance(data, dict):
        raise value_error(
            "KinematicsCfg.from_content_path",
            f"robot configuration at '{config_path}' must be a mapping, got {type(data).__name__}",
        )
    data = copy.deepcopy(data)
    if data.get("format") == "xrdf":
        raise not_implemented_error(
            "KinematicsCfg.from_content_path",
            "XRDF robot configurations require conversion that is not available in stage 1; "
            "pass a YAML robot configuration instead",
        )
    root = data.get("robot_cfg", data)
    if not isinstance(root, dict):
        raise value_error("robot configuration", "'robot_cfg' must be a mapping")
    kinematics = copy.deepcopy(root.get("kinematics", root))
    if not isinstance(kinematics, dict):
        raise value_error("robot configuration", "'robot_cfg.kinematics' must be a mapping")
    if content_path.robot_urdf_absolute_path is not None:
        kinematics["urdf_path"] = content_path.robot_urdf_absolute_path
    if content_path.robot_asset_absolute_path is not None:
        kinematics["asset_root_path"] = content_path.robot_asset_absolute_path
    if isinstance(kinematics.get("collision_spheres"), str):
        kinematics["collision_spheres"] = os.path.join(
            content_path.robot_config_root_path, kinematics["collision_spheres"]
        )
    return {"robot_cfg": {"kinematics": kinematics}}


def _kinematics_cfg_from_loaded_data(
    data: Dict[str, Any],
    *,
    tool_frames: Optional[List[str]],
    device_cfg: DeviceCfg,
    urdf_path: Optional[str],
    kwargs: Dict[str, Any],
) -> "KinematicsCfg":
    config_file = copy.deepcopy(data)
    if config_file.get("format") == "xrdf":
        raise not_implemented_error(
            "KinematicsCfg.from_robot_yaml_file",
            "XRDF robot configurations require conversion that is not available in stage 1; "
            "pass a YAML robot configuration instead",
        )
    if "robot_cfg" in config_file:
        if not isinstance(config_file["robot_cfg"], dict):
            raise value_error("robot configuration", "'robot_cfg' must be a mapping")
        config_file = copy.deepcopy(config_file["robot_cfg"])
    if "kinematics" in config_file:
        if not isinstance(config_file["kinematics"], dict):
            raise value_error("robot configuration", "'kinematics' must be a mapping")
        config_file = copy.deepcopy(config_file["kinematics"])
    if urdf_path is not None:
        config_file["urdf_path"] = _string(urdf_path, "urdf_path")
    if tool_frames is not None:
        if not isinstance(tool_frames, list):
            raise value_error(
                "tool_frames", f"tool_frames must be a list, but is {type(tool_frames).__name__}"
            )
        config_file["tool_frames"] = list(tool_frames)
    if kwargs:
        if not isinstance(kwargs, dict):
            raise value_error("KinematicsCfg", "keyword overrides must be a mapping")
        config_file.update(kwargs)
    if "device_cfg" in config_file:
        config_file.pop("device_cfg", None)
    loader_cfg = KinematicsLoaderCfg(**config_file, device_cfg=device_cfg)
    return KinematicsCfg.from_config(loader_cfg)


@dataclass
class KinematicsCfg:
    """Configuration for robot kinematics on the CPU reference path."""

    device_cfg: DeviceCfg
    tool_frames: List[str]
    kinematics_config: KinematicsParams
    self_collision_config: Optional[SelfCollisionKinematicsCfg] = None
    kinematics_parser: Optional[RobotParser] = None
    generator_config: Optional[KinematicsLoaderCfg] = None

    def __post_init__(self) -> None:
        if not isinstance(self.device_cfg, DeviceCfg):
            raise value_error("KinematicsCfg.device_cfg", "must be a DeviceCfg instance")
        self.tool_frames = _string_list(
            self.tool_frames, "KinematicsCfg.tool_frames", allow_empty=False
        )
        if self.kinematics_config is None or not callable(
            getattr(self.kinematics_config, "make_contiguous", None)
        ):
            raise value_error(
                "KinematicsCfg.kinematics_config",
                f"expected a kinematics parameters object, got {self.kinematics_config!r}",
            )
        self.kinematics_config.make_contiguous()

    def get_joint_limits(self) -> JointLimits:
        """Get limits of actuated joints of the robot."""
        limits = getattr(self.kinematics_config, "joint_limits", None)
        if limits is not None:
            return limits
        config = self.generator_config
        if config is None:
            raise value_error(
                "KinematicsCfg.get_joint_limits",
                "joint limits are unavailable without a generator_config",
            )
        if not isinstance(self.kinematics_config, KinematicsParams):
            raise value_error(
                "KinematicsCfg.get_joint_limits",
                "joint limits require KinematicsParams",
            )
        try:
            limits = _build_joint_limits(self.kinematics_config, config)
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"could not load joint limits for robot: {error}"
            ) from error
        self.kinematics_config.joint_limits = limits
        return limits

    @staticmethod
    def from_basic_urdf(
        urdf_path: str,
        base_link: str,
        tool_frames: List[str],
        device_cfg: DeviceCfg = DeviceCfg(),
    ) -> "KinematicsCfg":
        """Load a robot model configuration from only a URDF description."""
        if not isinstance(device_cfg, DeviceCfg):
            raise value_error("KinematicsCfg.from_basic_urdf", "device_cfg must be a DeviceCfg")
        config = KinematicsLoaderCfg(
            base_link=base_link,
            tool_frames=tool_frames,
            device_cfg=device_cfg,
            urdf_path=urdf_path,
        )
        return KinematicsCfg.from_config(config)

    @staticmethod
    def from_content_path(
        content_path: ContentPath,
        tool_frames: Optional[List[str]] = None,
        device_cfg: DeviceCfg = DeviceCfg(),
        **kwargs: Any,
    ) -> "KinematicsCfg":
        """Load a robot from a ContentPath containing robot description files."""
        if not isinstance(device_cfg, DeviceCfg):
            raise value_error("KinematicsCfg.from_content_path", "device_cfg must be a DeviceCfg")
        data = _load_robot_yaml_from_content_path(content_path)
        return _kinematics_cfg_from_loaded_data(
            data,
            tool_frames=tool_frames,
            device_cfg=device_cfg,
            urdf_path=None,
            kwargs=kwargs,
        )

    @staticmethod
    def from_robot_yaml_file(
        file_path: Union[str, Dict],
        tool_frames: Optional[List[str]] = None,
        device_cfg: DeviceCfg = DeviceCfg(),
        urdf_path: Optional[str] = None,
        **kwargs: Any,
    ) -> "KinematicsCfg":
        """Load a robot from a cuRobo YAML configuration, path, or dictionary."""
        if not isinstance(device_cfg, DeviceCfg):
            raise value_error("KinematicsCfg.from_robot_yaml_file", "device_cfg must be a DeviceCfg")
        if isinstance(file_path, dict):
            data = copy.deepcopy(file_path)
        elif isinstance(file_path, str) and file_path.strip():
            if is_file_xrdf(file_path):
                raise not_implemented_error(
                    "KinematicsCfg.from_robot_yaml_file",
                    "XRDF robot configurations require conversion that is not available in "
                    "stage 1; pass a YAML robot configuration instead",
                )
            path = Path(file_path).expanduser()
            if path.is_absolute():
                if not path.is_file():
                    raise FileNotFoundError(f"Robot configuration file not found: '{path}'")
            else:
                path = get_robot_path(file_path)
            data = load_yaml(str(path))
            if not isinstance(data, dict):
                raise value_error(
                    "KinematicsCfg.from_robot_yaml_file",
                    f"robot configuration at '{path}' must be a mapping, got {type(data).__name__}",
                )
        else:
            raise value_error(
                "KinematicsCfg.from_robot_yaml_file",
                f"file_path must be a path string or dict, got {file_path!r}",
            )
        return _kinematics_cfg_from_loaded_data(
            data,
            tool_frames=tool_frames,
            device_cfg=device_cfg,
            urdf_path=urdf_path,
            kwargs=kwargs,
        )

    @staticmethod
    def from_config_file(
        file_path: Union[str, Dict],
        tool_frames: Optional[List[str]] = None,
        device_cfg: DeviceCfg = DeviceCfg(),
        urdf_path: Optional[str] = None,
    ) -> "KinematicsCfg":
        """Load a robot from a cuRobo YAML configuration without keyword overrides."""
        if not isinstance(device_cfg, DeviceCfg):
            raise value_error("KinematicsCfg.from_config_file", "device_cfg must be a DeviceCfg")
        if isinstance(file_path, dict):
            data = copy.deepcopy(file_path)
        elif isinstance(file_path, str) and file_path.strip():
            if is_file_xrdf(file_path):
                raise not_implemented_error(
                    "KinematicsCfg.from_config_file",
                    "XRDF robot configurations require conversion that is not available in "
                    "stage 1; pass a YAML robot configuration instead",
                )
            path = Path(file_path).expanduser()
            if path.is_absolute():
                if not path.is_file():
                    raise FileNotFoundError(f"Robot configuration file not found: '{path}'")
            else:
                path = get_robot_path(file_path)
            data = load_yaml(str(path))
            if not isinstance(data, dict):
                raise value_error(
                    "KinematicsCfg.from_config_file",
                    f"robot configuration at '{path}' must be a mapping, got {type(data).__name__}",
                )
        else:
            raise value_error(
                "KinematicsCfg.from_config_file",
                f"file_path must be a path string or dict, got {file_path!r}",
            )
        return _kinematics_cfg_from_loaded_data(
            data,
            tool_frames=tool_frames,
            device_cfg=device_cfg,
            urdf_path=urdf_path,
            kwargs={},
        )

    @staticmethod
    def from_data_dict(
        data_dict: Dict[str, Any],
        tool_frames: Optional[List[str]] = None,
        device_cfg: DeviceCfg = DeviceCfg(),
    ) -> "KinematicsCfg":
        """Load a robot from a dictionary of robot configuration fields."""
        if not isinstance(data_dict, dict):
            raise value_error(
                "KinematicsCfg.from_data_dict",
                f"data_dict must be a mapping, got {type(data_dict).__name__}",
            )
        if not isinstance(device_cfg, DeviceCfg):
            raise value_error("KinematicsCfg.from_data_dict", "device_cfg must be a DeviceCfg")
        data = copy.deepcopy(data_dict)
        if "robot_cfg" in data:
            if not isinstance(data["robot_cfg"], dict):
                raise value_error("KinematicsCfg.from_data_dict", "'robot_cfg' must be a mapping")
            data = copy.deepcopy(data["robot_cfg"])
        if "kinematics" in data:
            if not isinstance(data["kinematics"], dict):
                raise value_error("KinematicsCfg.from_data_dict", "'kinematics' must be a mapping")
            data = copy.deepcopy(data["kinematics"])
        if "device_cfg" not in data:
            data["device_cfg"] = device_cfg
        else:
            if not isinstance(data["device_cfg"], DeviceCfg):
                raise value_error(
                    "KinematicsCfg.from_data_dict", "device_cfg must be a DeviceCfg instance"
                )
        if tool_frames is not None:
            if not isinstance(tool_frames, list):
                raise value_error(
                    "tool_frames",
                    f"tool_frames must be a list, but is {type(tool_frames).__name__}",
                )
            data["tool_frames"] = list(tool_frames)
        return KinematicsCfg.from_config(KinematicsLoaderCfg(**data))

    @staticmethod
    def from_config(config: KinematicsLoaderCfg) -> "KinematicsCfg":
        """Create a robot kinematics configuration from a loader configuration."""
        if not isinstance(config, KinematicsLoaderCfg):
            raise value_error(
                "KinematicsCfg.from_config",
                f"config must be a KinematicsLoaderCfg, got {type(config).__name__}",
            )
        tool_frames = list(config.tool_frames or [])
        if not tool_frames:
            raise value_error("KinematicsCfg.from_config", "tool_frames must be specified")
        lock_joints = dict(config.lock_joints or {})
        cspace = config.cspace
        if cspace is None:
            urdf_path = _resolve_urdf_path(config)
            movable = _movable_joint_names(urdf_path)
            if not movable:
                raise value_error(
                    "KinematicsCfg.from_config",
                    f"no movable joints found in URDF '{urdf_path}' and no cspace provided",
                )
            cspace = CSpaceParams.from_dict(
                {
                    "joint_names": movable,
                    "default_joint_position": [0.0] * len(movable),
                },
                config.device_cfg,
            )
        else:
            cspace = cspace.clone()
        active_names = [name for name in cspace.joint_names if name not in lock_joints]
        if not active_names:
            raise value_error(
                "KinematicsCfg.from_config",
                "all cspace joints are locked; at least one active joint is required",
            )
        cspace.inplace_reindex(active_names)
        non_fixed_names = list(active_names) + list(lock_joints.keys())
        kinematics = KinematicsParams(
            tool_frames=tool_frames,
            non_fixed_joint_names=non_fixed_names,
            num_dof=len(active_names),
            joint_names=active_names,
            cspace=cspace,
            base_link=config.base_link,
            urdf_path=config.urdf_path,
            mesh_link_names=list(config.mesh_link_names or []),
            lock_jointstate=lock_joints or None,
            generator_config=config,
        )
        try:
            kinematics.joint_limits = _build_joint_limits(kinematics, config)
        except FileNotFoundError as error:
            kinematics._limits_error = str(error)
        self_collision = SelfCollisionKinematicsCfg(
            self_collision_buffer=copy.deepcopy(config.self_collision_buffer),
            self_collision_ignore=copy.deepcopy(config.self_collision_ignore),
        )
        parser = RobotParser(
            urdf_path=config.urdf_path,
            mesh_root=config.asset_root_path,
            extra_links=copy.deepcopy(config.extra_links),
            load_meshes=config.load_meshes,
        )
        return KinematicsCfg(
            device_cfg=config.device_cfg,
            tool_frames=tool_frames,
            kinematics_config=kinematics,
            self_collision_config=self_collision,
            kinematics_parser=parser,
            generator_config=config,
        )

    @property
    def cspace(self) -> CSpaceParams:
        """Get cspace parameters of the robot."""
        return self.kinematics_config.cspace

    @property
    def dof(self) -> int:
        """Get the number of actuated joints (degrees of freedom) of the robot."""
        return int(self.kinematics_config.num_dof)

    @property
    def assets_root_path(self) -> Optional[str]:
        """Assets root used for the robot description, when resolved."""
        config = self.generator_config
        if config is None:
            return None
        if config.asset_root_path:
            return config.asset_root_path
        return None


# Mapping assertions between the Python facade fields/factories and Rust.
KINEMATICS_CFG_FIELD_MAP: Dict[str, Dict[str, Any]] = {
    "device_cfg": {
        "rust_target": "curobo_types::DeviceCfg",
        "status": "BOUND_TESTED",
    },
    "tool_frames": {
        "rust_target": "curobo_model::KinematicsModel::tool_frames",
        "status": "BOUND_TESTED",
    },
    "kinematics_config": {
        "rust_target": "curobo_model::RobotCfg.kinematics",
        "status": "RUST_MISSING",
    },
    "self_collision_config": {
        "rust_target": "curobo_model::KinematicsModel::self_collision_pairs",
        "status": "RUST_CAPABLE_UNBOUND",
    },
    "kinematics_parser": {
        "rust_target": "curobo_model::UrdfModel::from_file",
        "status": "RUST_MISSING",
    },
    "generator_config": {
        "rust_target": "curobo_model::KinematicsModel::from_robot_file",
        "status": "RUST_MISSING",
    },
}

KINEMATICS_CFG_FACTORY_MAP: Dict[str, Dict[str, Any]] = {
    "from_basic_urdf": {
        "rust_target": "curobo_model::KinematicsModel::from_config",
        "status": "BOUND_TESTED",
    },
    "from_content_path": {
        "rust_target": "curobo_model::RobotCfg::from_file",
        "status": "BOUND_TESTED",
    },
    "from_robot_yaml_file": {
        "rust_target": "curobo_model::KinematicsModel::from_robot_file",
        "status": "BOUND_TESTED",
    },
    "from_config_file": {
        "rust_target": "curobo_model::KinematicsModel::from_robot_file",
        "status": "BOUND_TESTED",
    },
    "from_data_dict": {
        "rust_target": "curobo_model::RobotCfg::from_file",
        "status": "BOUND_TESTED",
    },
    "from_config": {
        "rust_target": "curobo_model::KinematicsCfg",
        "status": "BOUND_TESTED",
    },
}

KINEMATICS_CFG_MEMBER_MAP: Dict[str, Dict[str, Any]] = {
    "get_joint_limits": {
        "rust_target": "curobo_model::KinematicsModel::joint_limits",
        "status": "BOUND_TESTED",
    },
    "cspace": {
        "rust_target": "curobo_model::CSpaceCfg",
        "status": "BOUND_TESTED",
    },
    "dof": {
        "rust_target": "curobo_model::KinematicsModel::dof",
        "status": "BOUND_TESTED",
    },
}


def resolve_robot_config(
    robot: Union[str, Dict[str, Any], RobotCfg],
    device_cfg: DeviceCfg,
    *,
    load_collision_spheres: bool = True,
    num_envs: int = 1,
) -> RobotCfg:
    """Resolve a robot name, dict, or RobotCfg into a RobotCfg without solvers."""
    if isinstance(robot, RobotCfg):
        return robot
    if isinstance(robot, dict):
        config = RobotCfg.create(
            robot,
            device_cfg=device_cfg,
            load_collision_spheres=load_collision_spheres,
            num_envs=num_envs,
        )
        return config
    if isinstance(robot, str) and robot.strip():
        if is_file_xrdf(robot):
            raise not_implemented_error(
                "robot configuration",
                "XRDF robot configurations are not supported in stage 1; use a YAML file",
            )
        path = Path(robot).expanduser()
        if path.is_absolute():
            if not path.is_file():
                raise FileNotFoundError(f"Robot configuration file not found: '{path}'")
            resolved = path
        else:
            resolved = get_robot_path(robot)
        data = load_yaml(str(resolved))
        if not isinstance(data, dict):
            raise value_error(
                "robot configuration",
                f"'{resolved}' must contain a mapping, got {type(data).__name__}",
            )
        config = RobotCfg.create(
            data,
            device_cfg=device_cfg,
            load_collision_spheres=load_collision_spheres,
            num_envs=num_envs,
        )
        config.name = robot
        config.config_path = str(resolved)
        return config
    raise value_error(
        "robot",
        f"expected a robot name or path string, mapping, or RobotCfg, got {type(robot).__name__}",
    )
