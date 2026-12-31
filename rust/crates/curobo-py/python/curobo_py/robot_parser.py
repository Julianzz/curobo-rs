# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parse a robot URDF description into a link/joint tree.

``UrdfRobotParser`` wraps the pure-Rust ``curobo-model`` URDF parser. It exposes
link names, joint/link parameters, inertial data, parent transforms, and
visual/collision geometry references (meshes, boxes, spheres, cylinders) without
importing ``yourdfpy``, ``lxml``, ``trimesh``, or ``torch``. ``load_meshes`` and
``build_scene_graph`` are accepted for signature compatibility; mesh files are
returned as path references and are not loaded.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from . import _native
from ._errors import value_error
from .scene import Cuboid, Cylinder, Mesh, Obstacle, Sphere
from .types import Pose

__all__ = ["UrdfRobotParser"]


class _JointType(Enum):
    FIXED = -1
    X_PRISM = 0
    Y_PRISM = 1
    Z_PRISM = 2
    X_ROT = 3
    Y_ROT = 4
    Z_ROT = 5
    X_PRISM_NEG = 6
    Y_PRISM_NEG = 7
    Z_PRISM_NEG = 8
    X_ROT_NEG = 9
    Y_ROT_NEG = 10
    Z_ROT_NEG = 11


@dataclass
class _LinkParams:
    link_name: str
    joint_name: str
    joint_type: _JointType
    fixed_transform: np.ndarray
    parent_link_name: Optional[str] = None
    child_link_name: Optional[str] = None
    joint_limits: Optional[List[float]] = None
    joint_axis: Optional[np.ndarray] = None
    joint_id: Optional[int] = None
    joint_velocity_limits: List[float] = field(
        default_factory=lambda: [-2.0, 2.0]
    )
    joint_offset: List[float] = field(default_factory=lambda: [1.0, 0.0])
    mimic_joint_name: Optional[str] = None
    joint_effort_limit: List[float] = field(default_factory=lambda: [10000.0])
    link_mass: float = 0.01
    link_com: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float32)
    )
    link_inertia: np.ndarray = field(
        default_factory=lambda: np.array(
            [1.0e-4, 1.0e-4, 1.0e-4, 0.0, 0.0, 0.0], dtype=np.float32
        )
    )

    def __post_init__(self) -> None:
        if self.fixed_transform.shape != (3, 4):
            raise value_error(
                "LinkParams",
                f"fixed_transform shape does not match: "
                f"{self.fixed_transform.shape} != (3, 4)",
            )

    def get_link_com_and_mass(self) -> np.ndarray:
        """Return the link center of mass and mass concatenated."""
        if self.link_com.shape != (3,):
            raise value_error(
                "LinkParams",
                f"link_com shape does not match: {self.link_com.shape} != (3,)",
            )
        return np.concatenate(
            [self.link_com, np.array([self.link_mass], dtype=np.float32)]
        )


def _require_string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise value_error(context, f"expected a non-empty string, got {value!r}")
    return value


def _fixed_joint_type(joint_type: Any) -> bool:
    name = getattr(joint_type, "name", None)
    if isinstance(name, str):
        return name.upper() == "FIXED"
    if isinstance(joint_type, str):
        return joint_type.upper() == "FIXED"
    return False


def _resolve_path_string(value: Any, context: str) -> str:
    try:
        path = os.fspath(value)
    except TypeError as exc:
        raise value_error(
            context, f"expected a path string, got {type(value).__name__}"
        ) from exc
    if not isinstance(path, str):
        raise value_error(
            context, f"expected a string path, got {type(path).__name__}"
        )
    return path


class UrdfRobotParser:
    """Parse a URDF file and provide access to its kinematic tree."""

    def __init__(
        self,
        urdf_path: Any,
        load_meshes: bool = False,
        mesh_root: str = "",
        extra_links: Optional[Dict[str, Any]] = None,
        build_scene_graph: bool = False,
    ) -> None:
        path = _resolve_path_string(urdf_path, "UrdfRobotParser")
        self._mesh_root = _resolve_path_string(mesh_root, "UrdfRobotParser.mesh_root")
        self.load_meshes = load_meshes
        self.build_scene_graph = build_scene_graph
        self._parser = _native.UrdfRobotParser(path)
        self.extra_links = extra_links
        self._parent_map: Dict[str, Dict[str, Any]] = {}
        self.build_link_parent()
        if extra_links is not None:
            if not isinstance(extra_links, dict):
                raise value_error(
                    "UrdfRobotParser",
                    f"extra_links must be a dict, got {type(extra_links).__name__}",
                )
            for name, link_params in extra_links.items():
                if not hasattr(link_params, "parent_link_name"):
                    raise value_error(
                        "UrdfRobotParser",
                        f"extra link '{name}' has no parent_link_name attribute",
                    )
                self._parent_map[name] = {"parent": link_params.parent_link_name}
                child = getattr(link_params, "child_link_name", None)
                if child is not None:
                    if child not in self._parent_map:
                        raise value_error(
                            "UrdfRobotParser",
                            f"extra link '{name}' references unknown child link '{child}'",
                        )
                    self._parent_map[child]["parent"] = name

    def _file_name_handler(self, fname: str) -> str:
        return os.path.join(self._mesh_root, fname.replace("package://", ""))

    @property
    def root_link(self) -> str:
        """Return the root link name of the parsed URDF tree."""
        return self._parser.root_link

    def build_link_parent(self) -> None:
        """Rebuild the child-to-parent map from the parsed joints."""
        self._parent_map = {}
        for jid, (joint_name, parent, child) in enumerate(
            self._parser.joint_topology()
        ):
            self._parent_map[child] = {
                "parent": parent,
                "jid": jid,
                "joint_name": joint_name,
            }

    def get_link_names(self) -> List[str]:
        """Return link names in the kinematic tree parent map order."""
        return list(self._parent_map.keys())

    def get_link_names_from_urdf(self) -> List[str]:
        """Return every link name in URDF document order."""
        return list(self._parser.get_link_names_from_urdf())

    def get_joint_names_from_urdf(self) -> List[str]:
        """Return every joint name in URDF document order."""
        return list(self._parser.get_joint_names_from_urdf())

    def get_chain(self, base_link: str, ee_link: str) -> List[str]:
        """Return link names from ``base_link`` to ``ee_link``."""
        _require_string(base_link, "UrdfRobotParser.get_chain.base_link")
        _require_string(ee_link, "UrdfRobotParser.get_chain.ee_link")
        chain_links = [ee_link]
        link = ee_link
        while link != base_link:
            parent_data = self._parent_map.get(link)
            if parent_data is None:
                raise value_error(
                    "UrdfRobotParser.get_chain",
                    f"Link {link} not found in parent map {self._parent_map}",
                )
            parent = parent_data.get("parent")
            if parent is None:
                raise value_error(
                    "UrdfRobotParser.get_chain",
                    f"Link {base_link} is not an ancestor of {ee_link}",
                )
            link = parent
            chain_links.append(link)
        chain_links.reverse()
        return chain_links

    def get_actuated_joint_names(self) -> List[str]:
        """Return names of non-fixed, non-mimic joints including extra links."""
        names = list(self._parser.get_actuated_joint_names())
        if self.extra_links is not None:
            for link_params in self.extra_links.values():
                if (
                    not _fixed_joint_type(getattr(link_params, "joint_type", None))
                    and getattr(link_params, "mimic_joint_name", None) is None
                ):
                    joint_name = getattr(link_params, "joint_name", None)
                    if joint_name not in names:
                        names.append(joint_name)
        return names

    def get_mimic_joint_map(self) -> Dict[str, str]:
        """Return mimic joint names mapped to their active joint names."""
        mapping = {
            joint_name: driver
            for joint_name, driver in self._parser.get_mimic_joint_map()
        }
        if self.extra_links is not None:
            for link_params in self.extra_links.values():
                mimic_name = getattr(link_params, "mimic_joint_name", None)
                if mimic_name is not None:
                    mapping[mimic_name] = getattr(link_params, "joint_name", None)
        return mapping

    def get_link_parameters(
        self, link_name: str, base: bool = False
    ) -> Union[_LinkParams, Any]:
        """Return joint and inertial parameters for one link."""
        name = _require_string(link_name, "UrdfRobotParser.get_link_parameters")
        if self.extra_links is not None and name in self.extra_links:
            return self.extra_links[name]
        values = self._parser.link_parameters(name, bool(base))
        joint_axis = values["joint_axis"]
        joint_limits = values["joint_limits"]
        return _LinkParams(
            link_name=name,
            joint_name=values["joint_name"],
            joint_type=_JointType[values["joint_type"]],
            fixed_transform=np.asarray(
                values["fixed_transform"], dtype=np.float32
            ).reshape(3, 4),
            parent_link_name=values["parent_link_name"],
            joint_limits=(
                None if joint_limits is None else [float(v) for v in joint_limits]
            ),
            joint_axis=(
                None
                if joint_axis is None
                else np.asarray(joint_axis, dtype=np.float32)
            ),
            joint_id=values["joint_id"],
            joint_velocity_limits=[
                float(v) for v in values["joint_velocity_limits"]
            ],
            joint_offset=[float(v) for v in values["joint_offset"]],
            mimic_joint_name=values["mimic_joint_name"],
            joint_effort_limit=[float(v) for v in values["joint_effort_limit"]],
            link_mass=float(values["link_mass"]),
            link_com=np.asarray(values["link_com"], dtype=np.float32),
            link_inertia=np.asarray(values["link_inertia"], dtype=np.float32),
        )

    def get_link_inertial(
        self, link_name: str
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Return mass, center of mass, and inertia of one link."""
        name = _require_string(link_name, "UrdfRobotParser.get_link_inertial")
        mass, com, inertia = self._parser.link_inertial(name)
        return (
            float(mass),
            np.asarray(com, dtype=np.float32),
            np.asarray(inertia, dtype=np.float32),
        )

    def has_link_mass(self, link_name: str) -> bool:
        """Whether the URDF declares a positive mass for one link."""
        name = _require_string(link_name, "UrdfRobotParser.has_link_mass")
        return bool(self._parser.has_link_mass(name))

    def get_parent_transform(
        self, link_name: str, joint_positions: Dict[str, float]
    ) -> Optional[Tuple[str, np.ndarray]]:
        """Return the parent link and 4x4 link pose at joint positions."""
        name = _require_string(link_name, "UrdfRobotParser.get_parent_transform")
        if not isinstance(joint_positions, dict):
            raise value_error(
                "UrdfRobotParser.get_parent_transform",
                f"joint_positions must be a dict, got {type(joint_positions).__name__}",
            )
        pairs: List[Tuple[str, float]] = []
        for joint_name, value in joint_positions.items():
            if not isinstance(joint_name, str):
                raise value_error(
                    "UrdfRobotParser.get_parent_transform",
                    f"joint name must be a string, got {joint_name!r}",
                )
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise value_error(
                    "UrdfRobotParser.get_parent_transform",
                    f"joint position for '{joint_name}' must be a scalar number, "
                    f"got {value!r}",
                )
            number = float(value)
            if not math.isfinite(number):
                raise value_error(
                    "UrdfRobotParser.get_parent_transform",
                    "joint_positions contains a non-finite value",
                )
            pairs.append((joint_name, number))
        result = self._parser.get_parent_transform(name, pairs)
        if result is None:
            return None
        parent, matrix = result
        return parent, np.asarray(matrix, dtype=np.float32).reshape(4, 4)

    def add_absolute_path_to_link_meshes(self, mesh_dir: str = "") -> None:
        """Prefix every visual/collision mesh filename with ``mesh_dir``."""
        directory = _resolve_path_string(
            mesh_dir, "UrdfRobotParser.add_absolute_path_to_link_meshes"
        )
        self._parser.add_absolute_path_to_link_meshes(directory)

    def get_urdf_string(self) -> str:
        """Return the parsed URDF serialized back as an XML string."""
        return self._parser.get_urdf_string()

    def _geometry_to_obstacle(self, item: Dict[str, Any]) -> Obstacle:
        origin = np.asarray(item["origin"], dtype=np.float32).reshape(4, 4)
        pose = [float(value) for value in Pose.from_matrix(origin).tolist()]
        name = item["name"]
        kind = item["type"]
        if kind == "mesh":
            scale = item["scale"]
            return Mesh(
                name=name,
                pose=pose,
                file_path=self._file_name_handler(item["filename"]),
                scale=None if scale is None else [float(v) for v in scale],
            )
        if kind == "box":
            return Cuboid(
                name=name, pose=pose, dims=[float(v) for v in item["size"]]
            )
        if kind == "sphere":
            return Sphere(name=name, pose=pose, radius=float(item["radius"]))
        if kind == "cylinder":
            return Cylinder(
                name=name,
                pose=pose,
                radius=float(item["radius"]),
                height=float(item["length"]),
            )
        raise value_error(
            "UrdfRobotParser.get_link_geometry",
            f"unsupported geometry type {kind!r}",
        )

    def get_link_geometry(
        self, link_name: str, use_collision_mesh: bool = False
    ) -> List[Obstacle]:
        """Return visual or collision geometry of one link."""
        name = _require_string(link_name, "UrdfRobotParser.get_link_geometry")
        items = self._parser.link_geometry(name, bool(use_collision_mesh))
        return [self._geometry_to_obstacle(item) for item in items]

    def get_link_mesh(
        self, link_name: str, use_collision_mesh: bool = False
    ) -> Union[Mesh, None]:
        """Return the first mesh reference of one link, or None."""
        name = _require_string(link_name, "UrdfRobotParser.get_link_mesh")
        for item in self._parser.link_geometry(name, bool(use_collision_mesh)):
            if item["type"] != "mesh":
                continue
            origin = np.asarray(item["origin"], dtype=np.float32).reshape(4, 4)
            pose = [float(value) for value in Pose.from_matrix(origin).tolist()]
            scale = item["scale"]
            return Mesh(
                name=name,
                pose=pose,
                scale=None if scale is None else [float(v) for v in scale],
                file_path=self._file_name_handler(item["filename"]),
            )
        return None
