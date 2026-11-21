#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate a CPU-only, schema-conforming fixture of a cuRobo robot artifact.

The fixture mirrors the manifest schemas written by
``cpp_runtime/robot/tools/export_robot_aot.py`` (kinematics 1, IK 20, rollout 1,
TrajOpt 25, RRT 9, motion 10), ``cpp_runtime/robot/tools/export_mpc_weights.py``
(MPC 2), and ``cpp_runtime/mapper/tools/export_mapper_aot.py`` (mapper 2) for one
robot:

- ``robot_kinematics_manifest.json``
- ``robot_ik_manifest.json``
- ``robot_rollout_manifest.json``
- ``robot_trajopt_manifest.json``
- ``robot_rrt_manifest.json``
- ``robot_motion_manifest.json``
- ``robot_mpc_manifest.json``
- ``mapper_aot_manifest.json``

Every tensor is a raw C-order binary described by ``{file, dtype, shape, bytes}``.
Tensor values are derived on the CPU from the cuRobo robot YAML, the robot URDF,
and the task YAML configurations; no CUDA, torch, or cuRobo import is used. Kernel
entries are marked ``fixture`` and carry no cubins: this is a schema and
topology fixture for loaders and round-trip tests, never a deployment artifact.
The Python-oracle numeric parity of IK/TrajOpt/planner/RRT/mapper outputs remains
blocked without a CUDA host (plan gate G3).

Usage::

    python rust/tools/make_fixture_artifact.py --robot franka \
        --out rust/fixtures/artifacts/franka
    python rust/tools/make_fixture_artifact.py --robot franka \
        --out rust/fixtures/artifacts/franka --check
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
    import yaml
except ImportError as exc:  # pragma: no cover - environment boundary
    print(
        "make_fixture_artifact.py requires numpy and PyYAML; "
        f"import failed: {exc}",
        file=sys.stderr,
    )
    raise SystemExit(2) from exc

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

SUPPORTED_ROBOTS = ("franka",)

DTYPES: Dict[str, Any] = {
    "float32": np.dtype("<f4"),
    "int8": np.dtype("i1"),
    "int16": np.dtype("<i2"),
    "int32": np.dtype("<i4"),
    "uint32": np.dtype("<u4"),
}

DTYPE_EXTENSIONS: Dict[str, str] = {
    "float32": ".f32",
    "int8": ".i8",
    "int16": ".i16",
    "int32": ".i32",
    "uint32": ".u32",
}

#: Manifest file name and required schema version, in write order.
MANIFEST_SCHEMA: Dict[str, Tuple[str, int]] = {
    "kinematics": ("robot_kinematics_manifest.json", 1),
    "ik": ("robot_ik_manifest.json", 20),
    "rollout": ("robot_rollout_manifest.json", 1),
    "trajopt": ("robot_trajopt_manifest.json", 25),
    "rrt": ("robot_rrt_manifest.json", 9),
    "motion": ("robot_motion_manifest.json", 10),
    "mpc": ("robot_mpc_manifest.json", 2),
    "mapper": ("mapper_aot_manifest.json", 2),
}

FIXTURE_INDEX = "artifact_fixture.json"
FIXTURE_INDEX_VERSION = 1

#: Source files that define the schema and the generated values.
ROBOT_SOURCES = {
    "franka": {
        "robot_config": "curobo/content/configs/robot/franka.yml",
        "task_configs": (
            "curobo/content/configs/task/ik/lbfgs_ik.yml",
            "curobo/content/configs/task/trajopt/lbfgs_bspline_trajopt.yml",
            "curobo/content/configs/task/trajopt/transition_bspline_trajopt.yml",
            "curobo/content/configs/task/metrics_base.yml",
            "curobo/content/configs/task/graph_planner/resources.yml",
            "curobo/content/configs/task/mpc/lbfgs_mpc.yml",
        ),
        "mapper_config": "cpp_runtime/mapper/configs/small_mapper.json",
        "mc_table_source": (
            "curobo/_src/perception/mapper/marching_cubes/kernel/wp_mc_common.py"
        ),
    }
}

#: Exporter defaults (``export_robot_aot.py`` / ``export_robot.py``).
DEFAULT_MAX_IK_SEEDS = 64
DEFAULT_IK_SEED_SAMPLES = 2000
DEFAULT_MAX_IK_GOALSET = 64
DEFAULT_NUM_KNOTS = 16
DEFAULT_MAX_TRAJOPT_SEEDS = 8
DEFAULT_INTERPOLATION_DT = 0.025
DEFAULT_MINIMUM_TRAJECTORY_DT = 0.002
DEFAULT_MAXIMUM_TRAJECTORY_DT = 0.2
DEFAULT_RRT_SAMPLES_PER_ITERATION = 24
DEFAULT_RRT_MAX_ITERATIONS = 32
DEFAULT_RRT_MAX_NODES_PER_TREE = 1024
DEFAULT_SCENE_CAPACITIES = {
    "cuboid": 64,
    "capsule": 64,
    "cylinder": 32,
    "mesh": 16,
    "voxel": 0,
}
MAX_RRT_PLANS = 128
RRT_SAMPLE_BUFFER_SIZE = 2000
SEED_IK_JOINT_LIMIT_MARGIN = 0.001
HALTON_SEED = 451
SPLINE_DEGREE = 3
SPLINE_INTERPOLATION_STEPS = 4

#: JointType values from ``curobo/_src/robot/types/joint_types.py``.
JT_FIXED = -1
JT_X_PRISM = 0
JT_Y_PRISM = 1
JT_Z_PRISM = 2
JT_X_ROT = 3
JT_Y_ROT = 4
JT_Z_ROT = 5
JT_NEG_OFFSET = 6

CSV_EPSILON = 1e-6



def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def repo_path(relative: str) -> Path:
    return REPOSITORY_ROOT / relative


def load_yaml(relative: str) -> Dict[str, Any]:
    with repo_path(relative).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def package_version(name: str) -> str:
    try:
        module = __import__(name)
    except ImportError:  # pragma: no cover - environment boundary
        return "unavailable"
    return str(getattr(module, "__version__", "unknown"))


def _rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    """URDF fixed-axis XYZ roll-pitch-yaw rotation."""
    roll, pitch, yaw = (float(value) for value in rpy)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _axis_angle(axis: Sequence[float], angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0:
        return np.eye(3)
    x, y, z = axis / norm
    c, s = math.cos(angle), math.sin(angle)
    return np.array(
        [
            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
        ],
        dtype=np.float64,
    )


def _affine_to_3x4(matrix: np.ndarray) -> np.ndarray:
    return np.asarray(matrix, dtype=np.float64)[:3, :4]


def _matmul_3x4(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :4] = left
    result = result @ np.vstack([right, np.array([[0.0, 0.0, 0.0, 1.0]])])
    return _affine_to_3x4(result)


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def _halton(index: int, base: int) -> float:
    result = 0.0
    fraction = 1.0 / base
    value = index
    while value > 0:
        result += fraction * (value % base)
        value //= base
        fraction /= base
    return result


_HALTON_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)



@dataclasses.dataclass
class LinkBody:
    name: str
    parent_index: int
    joint_name: str
    joint_type: int
    joint_kind: str
    joint_axis: np.ndarray
    fixed_transform: np.ndarray
    joint_value: float
    mass: float
    com: np.ndarray
    inertia: np.ndarray


@dataclasses.dataclass
class RobotModel:
    """CPU-derived kinematics tensors for one robot."""

    base_link: str
    link_names: List[str]
    joint_names: List[str]
    locked_joint_names: List[str]
    tool_frames: List[str]
    fixed_transforms: np.ndarray
    link_map: np.ndarray
    joint_map: np.ndarray
    joint_map_type: np.ndarray
    joint_offset_map: np.ndarray
    tool_frame_map: np.ndarray
    joint_links_data: np.ndarray
    joint_links_offsets: np.ndarray
    tool_joint_links_data: np.ndarray
    tool_joint_links_offsets: np.ndarray
    joint_link_influence_words: np.ndarray
    link_masses_com: np.ndarray
    link_inertias: np.ndarray
    link_spheres: np.ndarray
    sphere_collision_mask: np.ndarray
    link_sphere_map: np.ndarray
    self_collision_padding: np.ndarray
    self_collision_pairs: np.ndarray
    position_bounds: np.ndarray
    velocity_bounds: np.ndarray
    acceleration_bounds: np.ndarray
    jerk_bounds: np.ndarray
    effort_bounds: np.ndarray
    default_joint_position: np.ndarray
    cspace_distance_weight: np.ndarray
    max_acceleration: float
    max_jerk: float
    grasp_contact_link_names: List[str]

    @property
    def num_dof(self) -> int:
        return len(self.joint_names)

    @property
    def num_links(self) -> int:
        return len(self.link_names)

    @property
    def num_tool_frames(self) -> int:
        return len(self.tool_frames)

    @property
    def num_spheres(self) -> int:
        return int(self.link_spheres.shape[1])


def _load_urdf(urdf_path: Path) -> Any:
    try:
        import yourdfpy
    except ImportError as exc:  # pragma: no cover - environment boundary
        print(
            "make_fixture_artifact.py requires yourdfpy for URDF parsing; "
            f"import failed: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(2) from exc
    return yourdfpy.URDF.load(str(urdf_path), load_meshes=False, build_scene_graph=True)


def _joint_type(urdf: Any, joint: Any) -> Tuple[int, str]:
    """Map a URDF joint to cuRobo's JointType and its scalar motion kind."""
    kind = joint.type
    if kind in ("fixed", "floating"):
        return JT_FIXED, "fixed"
    axis = np.asarray(joint.axis if joint.axis is not None else [0.0, 0.0, 1.0], dtype=np.float64)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm <= 0.0:
        return JT_FIXED, "fixed"
    axis = axis / axis_norm
    dominant = int(np.argmax(np.abs(axis)))
    negative = bool(axis[dominant] < 0.0)
    base = {0: 0, 1: 1, 2: 2}[dominant]
    if kind == "prismatic":
        value = JT_X_PRISM + base
        motion = "prismatic"
    elif kind in ("revolute", "continuous"):
        value = JT_X_ROT + base
        motion = "revolute"
    else:
        raise ValueError(f"unsupported URDF joint type {kind!r} for {joint.name}")
    if negative:
        value += JT_NEG_OFFSET
    return value, motion


def _chain(urdf: Any, base_link: str, tip_link: str) -> List[str]:
    """Links from ``base_link`` to ``tip_link`` inclusive."""
    parent_joint = {joint.child: joint for joint in urdf.robot.joints}
    chain = [tip_link]
    current = tip_link
    while current != base_link:
        joint = parent_joint.get(current)
        if joint is None:
            raise ValueError(f"{tip_link!r} is not connected to base link {base_link!r}")
        current = joint.parent
        chain.append(current)
    return list(reversed(chain))


def build_model(robot: str, joint_limit_expansion: float = 0.0) -> RobotModel:
    """Build the CPU model tensors from the robot YAML and URDF."""
    if robot not in ROBOT_SOURCES:
        raise ValueError(f"unsupported robot {robot!r}; expected one of {SUPPORTED_ROBOTS}")
    sources = ROBOT_SOURCES[robot]
    robot_config = load_yaml(sources["robot_config"])["robot_cfg"]["kinematics"]
    urdf_rel = robot_config["urdf_path"]
    # The authoring YAML resolves asset paths against ``asset_root_path``.
    urdf_path = repo_path(f"curobo/content/assets/{urdf_rel}")
    if not urdf_path.is_file():
        raise ValueError(f"robot URDF not found: {urdf_path}")
    urdf = _load_urdf(urdf_path)

    base_link = robot_config["base_link"]
    tool_frames = list(robot_config["tool_frames"])
    collision_link_names = list(robot_config.get("collision_link_names", []))
    extra_links = dict(robot_config.get("extra_links", {}))
    lock_joints = dict(robot_config.get("lock_joints") or {})
    sphere_buffer = float(robot_config.get("collision_sphere_buffer", 0.0))
    self_collision_buffer = dict(robot_config.get("self_collision_buffer") or {})
    self_collision_ignore = dict(robot_config.get("self_collision_ignore") or {})
    sphere_defs = dict(robot_config.get("collision_spheres") or {})
    extra_spheres = dict(robot_config.get("extra_collision_spheres") or {})
    for name, count in extra_spheres.items():
        # cuRobo reserves disabled slots for runtime attached geometry.
        sphere_defs[name] = [
            {"center": [0.0, 0.0, 0.0], "radius": -100.0} for _ in range(int(count))
        ]

    if not collision_link_names:
        raise ValueError("robot config has no collision_link_names")
    if any(name not in sphere_defs for name in collision_link_names):
        raise ValueError("every collision link needs collision spheres")

    # Link ordering mirrored from KinematicsLoader._build_chain: the base-to-tool
    # chain first, then the missing part of every other collision-link chain, then
    # author-declared extra links.
    order = _chain(urdf, base_link, tool_frames[0])
    for name in collision_link_names:
        if name in order or name in extra_links:
            continue
        for link in _chain(urdf, base_link, name):
            if link not in order:
                order.append(link)
    for name in extra_links:
        if name not in order:
            order.append(name)
    if len(order) != len(set(order)):
        raise ValueError("duplicate link in the resolved tree")

    link_index = {name: index for index, name in enumerate(order)}
    parent_joint = {joint.child: joint for joint in urdf.robot.joints}

    bodies: List[LinkBody] = []
    active_joint_names: List[str] = []
    locked: Dict[str, float] = {}
    for index, name in enumerate(order):
        if index == 0:
            transform = np.zeros((3, 4), dtype=np.float64)
            transform[:, :3] = np.eye(3)
            bodies.append(
                LinkBody(
                    name=name,
                    parent_index=0,
                    joint_name="base",
                    joint_type=JT_FIXED,
                    joint_kind="fixed",
                    joint_axis=np.zeros(3),
                    fixed_transform=transform,
                    joint_value=0.0,
                    mass=0.0,
                    com=np.zeros(3),
                    inertia=np.zeros(6),
                )
            )
            continue
        if name in extra_links:
            extra = extra_links[name]
            parent = extra["parent_link_name"]
            if parent not in link_index:
                raise ValueError(f"extra link {name!r} parent {parent!r} is not in the tree")
            pose = np.asarray(extra["fixed_transform"], dtype=np.float64)
            transform = np.zeros((3, 4), dtype=np.float64)
            transform[:, :3] = _rpy_to_matrix(pose[3:6])
            transform[:, 3] = pose[:3]
            bodies.append(
                LinkBody(
                    name=name,
                    parent_index=link_index[parent],
                    joint_name=extra.get("joint_name", name + "_joint"),
                    joint_type=JT_FIXED,
                    joint_kind="fixed",
                    joint_axis=np.zeros(3),
                    fixed_transform=transform,
                    joint_value=0.0,
                    mass=0.0,
                    com=np.zeros(3),
                    inertia=np.zeros(6),
                )
            )
            continue

        joint = parent_joint.get(name)
        if joint is None:
            raise ValueError(f"URDF link {name!r} has no parent joint")
        parent_index = link_index.get(joint.parent)
        if parent_index is None:
            raise ValueError(
                f"parent {joint.parent!r} of joint {joint.name!r} is not in the link tree"
            )
        joint_type, motion = _joint_type(urdf, joint)
        transform = _affine_to_3x4(np.asarray(joint.origin, dtype=np.float64))
        locked_value = lock_joints.get(joint.name)
        is_active = joint_type != JT_FIXED and locked_value is None
        if locked_value is not None:
            axis = np.asarray(joint.axis, dtype=np.float64)
            axis = axis / max(float(np.linalg.norm(axis)), 1.0)
            if motion == "prismatic":
                delta = np.hstack(
                    [np.eye(3), (axis * float(locked_value))[:, None]]
                )
            elif motion == "revolute":
                delta = np.zeros((3, 4), dtype=np.float64)
                delta[:, :3] = _axis_angle(axis, float(locked_value))
            else:
                delta = np.eye(3, 4, dtype=np.float64)
            transform = _matmul_3x4(transform, delta)
            locked[joint.name] = float(locked_value)
        elif is_active and joint.name not in active_joint_names:
            active_joint_names.append(joint.name)

        link = urdf.link_map[name]
        inertial = getattr(link, "inertial", None)
        if inertial is None:
            mass, com, inertia = 0.0, np.zeros(3), np.zeros(6)
        else:
            mass = float(inertial.mass)
            com = np.asarray(inertial.origin, dtype=np.float64)[:3, 3].copy()
            matrix = np.asarray(inertial.inertia, dtype=np.float64)
            inertia = np.array(
                [
                    matrix[0, 0],
                    matrix[1, 1],
                    matrix[2, 2],
                    matrix[0, 1],
                    matrix[0, 2],
                    matrix[1, 2],
                ]
            )
        bodies.append(
            LinkBody(
                name=name,
                parent_index=parent_index,
                joint_name=joint.name,
                joint_type=joint_type if locked_value is None else JT_FIXED,
                joint_kind=motion if locked_value is None else "fixed",
                joint_axis=np.asarray(joint.axis, dtype=np.float64)
                if joint.axis is not None
                else np.zeros(3),
                fixed_transform=transform,
                joint_value=float(locked_value) if locked_value is not None else 0.0,
                mass=mass,
                com=com,
                inertia=inertia,
            )
        )

    if not active_joint_names:
        raise ValueError("robot has no active joints")

    # Author-declared joint lists must agree with the parsed tree.
    cspace_config = dict(robot_config.get("cspace") or {})
    yaml_joint_names = list(cspace_config.get("joint_names", []))
    matched = [name for name in yaml_joint_names if name in active_joint_names]
    if matched != active_joint_names:
        raise ValueError(
            "YAML joint_names and the URDF active joints disagree: "
            f"{matched!r} vs {active_joint_names!r}"
        )
    locked_joint_names = [name for name in yaml_joint_names if name in locked]
    if len(locked_joint_names) != len(locked):
        raise ValueError("lock_joints contains a joint that is not in joint_names")

    num_links = len(order)
    num_dof = len(active_joint_names)

    joint_limits = np.zeros((2, num_dof), dtype=np.float64)
    velocity = np.zeros((2, num_dof), dtype=np.float64)
    effort = np.zeros((2, num_dof), dtype=np.float64)
    for dof_index, joint_name in enumerate(active_joint_names):
        joint = urdf.joint_map[joint_name]
        limit = joint.limit
        if limit is None or limit.lower is None or limit.upper is None:
            raise ValueError(f"active joint {joint_name!r} has no position limits")
        joint_limits[0, dof_index] = float(limit.lower) - joint_limit_expansion
        joint_limits[1, dof_index] = float(limit.upper) + joint_limit_expansion
        joint_velocity = float(limit.velocity) if limit.velocity is not None else 2.0
        velocity[0, dof_index] = -joint_velocity
        velocity[1, dof_index] = joint_velocity
        joint_effort = float(limit.effort) if limit.effort is not None else 10000.0
        effort[0, dof_index] = -joint_effort
        effort[1, dof_index] = joint_effort

    max_acceleration = float(cspace_config.get("max_acceleration", 10.0))
    max_jerk = float(cspace_config.get("max_jerk", 500.0))
    acceleration = np.tile(
        np.array([[-max_acceleration], [max_acceleration]], dtype=np.float64), (1, num_dof)
    )
    jerk = np.tile(np.array([[-max_jerk], [max_jerk]], dtype=np.float64), (1, num_dof))

    default_position = np.asarray(
        cspace_config.get("default_joint_position", [0.0] * num_dof), dtype=np.float64
    )
    if default_position.size != len(yaml_joint_names):
        raise ValueError("default_joint_position does not cover every YAML joint")
    default_position = default_position[:num_dof]
    cspace_weight = np.asarray(
        cspace_config.get("cspace_distance_weight", [1.0] * num_dof),
        dtype=np.float64,
    )[:num_dof]

    fixed_transforms = np.stack([body.fixed_transform for body in bodies]).astype(np.float64)
    link_map = np.asarray([body.parent_index for body in bodies], dtype=np.int64)
    joint_map = np.full(num_links, -1, dtype=np.int64)
    joint_map_type = np.full(num_links, JT_FIXED, dtype=np.int64)
    joint_offset_map = np.zeros((num_links, 2), dtype=np.float64)
    joint_offset_map[:, 0] = 1.0
    for index, body in enumerate(bodies):
        if index == 0:
            continue
        if body.joint_type != JT_FIXED:
            joint_map[index] = active_joint_names.index(body.joint_name)
            joint_map_type[index] = body.joint_type
    tool_frame_map = np.asarray(
        [link_index[name] for name in tool_frames], dtype=np.int64
    )

    joint_links_data: List[int] = []
    joint_links_offsets: List[int] = [0]
    for joint_index in range(num_dof):
        connected = [index for index in range(num_links) if joint_map[index] == joint_index]
        joint_links_data.extend(connected)
        joint_links_offsets.append(len(joint_links_data))

    parents = [int(value) for value in link_map]
    descendants = _descendant_links(parents)
    word_count = (num_links + 31) // 32
    influence_words = np.zeros((num_links, word_count), dtype=np.int64)
    for source in range(num_links):
        row = np.zeros(word_count, dtype=np.int64)
        for destination in descendants[source]:
            row[destination // 32] |= 1 << (int(destination) % 32)
        influence_words[source] = row

    joint_link_mask = np.zeros((num_dof, num_links), dtype=bool)
    for joint_index in range(num_dof):
        for link_index_value in range(num_links):
            if joint_map[link_index_value] == joint_index:
                joint_link_mask[joint_index, link_index_value] = True
    tool_link_mask = np.stack(
        [np.isin(np.arange(num_links), _ancestor_links(parents, int(index))) for index in tool_frame_map]
    )
    tool_joint_mask = tool_link_mask[:, None, :] & joint_link_mask[None, :, :]
    tool_joint_data: List[int] = []
    tool_joint_offsets: List[int] = [0]
    for tool_index in range(tool_frame_map.size):
        for joint_index in range(num_dof):
            for link_index_value in range(num_links):
                if tool_joint_mask[tool_index, joint_index, link_index_value]:
                    tool_joint_data.append(link_index_value)
            tool_joint_offsets.append(len(tool_joint_data))

    link_masses_com = np.concatenate(
        [
            np.stack([body.com for body in bodies]),
            np.asarray([body.mass for body in bodies], dtype=np.float64)[:, None],
        ],
        axis=1,
    )
    link_inertias = np.concatenate(
        [
            np.stack([body.inertia for body in bodies]),
            np.zeros((num_links, 2), dtype=np.float64),
        ],
        axis=1,
    )

    sphere_rows: List[List[float]] = []
    sphere_links: List[int] = []
    for link_name in collision_link_names:
        link_index_value = link_index[link_name]
        for sphere in sphere_defs[link_name]:
            center = np.asarray(sphere["center"], dtype=np.float64)
            radius = float(sphere["radius"]) + sphere_buffer
            sphere_rows.append([center[0], center[1], center[2], radius])
            sphere_links.append(link_index_value)
    link_spheres = np.asarray(sphere_rows, dtype=np.float64)[None, :, :]
    num_spheres = int(link_spheres.shape[1])
    sphere_collision_mask = np.ones((1, num_spheres), dtype=np.int64)
    link_sphere_map = np.asarray(sphere_links, dtype=np.int64)

    self_collision_padding = np.zeros(num_spheres, dtype=np.float64)
    distance = np.full((num_spheres, num_spheres), -np.inf, dtype=np.float64)
    link_padding = dict(self_collision_buffer)
    for target in collision_link_names:
        if target not in link_padding:
            link_padding[target] = 0.0
    for left_name in collision_link_names:
        ignores = list(self_collision_ignore.get(left_name, []))
        left_link = link_index[left_name]
        left_spheres = np.nonzero(link_sphere_map == left_link)[0]
        left_radius = link_spheres[0, left_spheres, 3]
        left_pad = float(link_padding[left_name])
        self_collision_padding[left_spheres] = left_pad
        for right_name in collision_link_names:
            if right_name == left_name or right_name in ignores:
                continue
            right_link = link_index[right_name]
            right_spheres = np.nonzero(link_sphere_map == right_link)[0]
            right_radius = link_spheres[0, right_spheres, 3]
            right_pad = float(link_padding.get(right_name, 0.0))
            distance[np.ix_(left_spheres, right_spheres)] = (
                left_radius[:, None] + right_radius[None, :] + left_pad + right_pad
            )
    distance = np.minimum(distance, distance.T)
    rows, cols = np.triu_indices(num_spheres, k=1)
    keep = distance[rows, cols] != -np.inf
    self_collision_pairs = np.stack((rows[keep], cols[keep]), axis=-1).astype(np.int64)

    return RobotModel(
        base_link=base_link,
        link_names=order,
        joint_names=active_joint_names,
        locked_joint_names=locked_joint_names,
        tool_frames=tool_frames,
        fixed_transforms=fixed_transforms,
        link_map=link_map,
        joint_map=joint_map,
        joint_map_type=joint_map_type,
        joint_offset_map=joint_offset_map.reshape(-1),
        tool_frame_map=tool_frame_map,
        joint_links_data=np.asarray(joint_links_data, dtype=np.int64),
        joint_links_offsets=np.asarray(joint_links_offsets, dtype=np.int64),
        tool_joint_links_data=np.asarray(tool_joint_data, dtype=np.int64),
        tool_joint_links_offsets=np.asarray(tool_joint_offsets, dtype=np.int64),
        joint_link_influence_words=influence_words.astype(np.int64),
        link_masses_com=link_masses_com,
        link_inertias=link_inertias,
        link_spheres=link_spheres,
        sphere_collision_mask=sphere_collision_mask,
        link_sphere_map=link_sphere_map,
        self_collision_padding=self_collision_padding,
        self_collision_pairs=self_collision_pairs,
        position_bounds=joint_limits,
        velocity_bounds=velocity,
        acceleration_bounds=acceleration,
        jerk_bounds=jerk,
        effort_bounds=effort,
        default_joint_position=default_position,
        cspace_distance_weight=cspace_weight,
        max_acceleration=max_acceleration,
        max_jerk=max_jerk,
        grasp_contact_link_names=list(robot_config.get("grasp_contact_link_names", [])),
    )


def _descendant_links(parents: Sequence[int]) -> List[List[int]]:
    """Descendant link indices (including self) for every link."""
    children: List[List[int]] = [[] for _ in parents]
    for index, parent in enumerate(parents):
        if 0 <= parent < len(parents) and parent != index:
            children[int(parent)].append(index)
    descendants: List[List[int]] = []
    for index in range(len(parents)):
        stack = [index]
        collected: List[int] = []
        while stack:
            current = stack.pop()
            collected.append(current)
            stack.extend(children[current])
        descendants.append(sorted(collected))
    return descendants


def _ancestor_links(parents: Sequence[int], link_index: int) -> List[int]:
    """Link indices whose motion moves ``link_index``, including the link itself."""
    chain: List[int] = []
    current = link_index
    while True:
        chain.append(current)
        parent = int(parents[current])
        if parent < 0 or parent == current:
            break
        current = parent
    return sorted(chain)



@dataclasses.dataclass
class RneaModel:
    fixed_transforms: np.ndarray
    link_masses_com: np.ndarray
    link_inertias: np.ndarray
    joint_map_type: np.ndarray
    joint_map: np.ndarray
    link_map: np.ndarray
    chain_map: np.ndarray
    joint_offset_map: np.ndarray
    level_starts: np.ndarray
    level_links: np.ndarray
    num_links: int
    num_levels: int
    num_original_links: int
    threads_per_batch: int
    external_force_owners: np.ndarray
    external_force_transforms: np.ndarray
    all_movable: bool
    direct_joints: bool


def _spatial_inertia(mass_com: np.ndarray, inertia: np.ndarray) -> np.ndarray:
    center = mass_com[:3]
    mass = mass_com[3]
    center_cross = _skew(center)
    center_inertia = np.array(
        [
            [inertia[0], inertia[3], inertia[4]],
            [inertia[3], inertia[1], inertia[5]],
            [inertia[4], inertia[5], inertia[2]],
        ],
        dtype=np.float64,
    )
    result = np.zeros((6, 6), dtype=np.float64)
    result[:3, :3] = center_inertia + mass * center_cross.T @ center_cross
    result[:3, 3:] = mass * center_cross
    result[3:, :3] = mass * center_cross.T
    result[3:, 3:] = mass * np.eye(3)
    return result


def _pack_spatial_inertia(spatial: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mass = float(np.trace(spatial[3:, 3:]) / 3.0)
    if abs(mass) > 1e-12:
        center_cross = spatial[:3, 3:] / mass
        center_cross = 0.5 * (center_cross - center_cross.T)
        center = np.array(
            [center_cross[2, 1], center_cross[0, 2], center_cross[1, 0]], dtype=np.float64
        )
    else:
        center = np.zeros(3)
        center_cross = _skew(center)
    center_inertia = spatial[:3, :3] - mass * center_cross.T @ center_cross
    center_inertia = 0.5 * (center_inertia + center_inertia.T)
    packed = np.array(
        [
            center_inertia[0, 0],
            center_inertia[1, 1],
            center_inertia[2, 2],
            center_inertia[0, 1],
            center_inertia[0, 2],
            center_inertia[1, 2],
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )
    return np.concatenate([center, [mass]]), packed


def _chain_schedule(parents: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Maximal dependency-chain level schedule (mirrors _build_chain_schedule)."""
    num_links = len(parents)
    children: List[List[int]] = [[] for _ in range(num_links)]
    for index, parent in enumerate(parents):
        if 0 <= parent < num_links and parent != index:
            children[int(parent)].append(index)
    segment_roots = [
        index
        for index, parent in enumerate(parents)
        if parent < 0 or parent == index or len(children[int(parent)]) != 1
    ]
    chain_map = np.full(num_links, -1, dtype=np.int64)
    link_to_segment = np.full(num_links, -1, dtype=np.int64)
    segments: List[Tuple[int, int]] = []
    for segment_index, root in enumerate(segment_roots):
        current = root
        while True:
            link_to_segment[current] = segment_index
            if len(children[current]) != 1:
                break
            child = children[current][0]
            chain_map[current] = child
            current = child
        segments.append((root, current))
    segment_depths: List[int] = []
    for root, _ in segments:
        parent = parents[root]
        if parent < 0 or parent == root:
            segment_depths.append(0)
        else:
            segment_depths.append(segment_depths[int(link_to_segment[parent])] + 1)
    num_levels = max(segment_depths) + 1
    levels = [
        [index for index, depth in enumerate(segment_depths) if depth == level]
        for level in range(num_levels)
    ]
    level_starts = [0]
    segment_ends: List[int] = []
    for level in levels:
        level_starts.append(level_starts[-1] + len(level))
        for segment_index in level:
            segment_ends.extend(segments[segment_index])
    return (
        chain_map.astype(np.int64),
        np.asarray(level_starts, dtype=np.int64),
        np.asarray(segment_ends, dtype=np.int64),
        num_levels,
        max(len(level) for level in levels),
    )


def _threads_per_batch(max_level_width: int, num_links: int, num_levels: int) -> int:
    if max_level_width >= 2 and num_links * 2 >= num_levels * 3:
        threads = 16
        while threads < max_level_width:
            threads *= 2
        return min(threads, 32)
    return 1


def build_rnea_model(model: RobotModel) -> RneaModel:
    """Collapse fixed bodies into movable ancestors for the RNEA model."""
    fixed = model.fixed_transforms.astype(np.float64)
    mass_com = model.link_masses_com.astype(np.float64)
    inertias = model.link_inertias.astype(np.float64)
    parents = [int(value) for value in model.link_map]
    joint_types = [int(value) for value in model.joint_map_type]
    num_original = len(parents)

    retained = [index for index, kind in enumerate(joint_types) if kind != JT_FIXED]
    if not retained:
        raise ValueError("inverse dynamics requires at least one movable link")
    roots = {index for index, parent in enumerate(parents) if parent < 0 or parent == index}
    retained_set = set(retained)
    old_to_new = {old: new for new, old in enumerate(retained)}

    def retained_ancestor(link_index: int) -> Optional[int]:
        current = link_index
        while current not in retained_set:
            parent = parents[current]
            if parent < 0 or parent == current:
                return None
            current = parent
        return current

    def compose_from_ancestor(ancestor: Optional[int], descendant: int) -> np.ndarray:
        path: List[int] = []
        current = descendant
        while current != ancestor:
            path.append(current)
            parent = parents[current]
            if parent < 0 or parent == current:
                break
            current = parent
        result = np.eye(4)
        for link_index in reversed(path):
            matrix = np.eye(4)
            matrix[:3, :4] = fixed[link_index]
            result = result @ matrix
        return result

    aggregate = [np.zeros((6, 6)) for _ in retained]
    external_owners = np.full(num_original, -1, dtype=np.int64)
    identity = np.concatenate([np.eye(3).reshape(9), np.zeros(3)])
    external_transforms = np.tile(identity, (num_original, 1))
    for link_index in range(num_original):
        owner = retained_ancestor(link_index)
        if owner is None:
            continue
        transform = compose_from_ancestor(owner, link_index)
        rotation = transform[:3, :3]
        translation = transform[:3, 3]
        motion = np.zeros((6, 6))
        rotation_transpose = rotation.T
        motion[:3, :3] = rotation_transpose
        motion[3:, :3] = -rotation_transpose @ _skew(translation)
        motion[3:, 3:] = rotation_transpose
        spatial = _spatial_inertia(mass_com[link_index], inertias[link_index])
        aggregate[old_to_new[owner]] += motion.T @ spatial @ motion
        external_owners[link_index] = old_to_new[owner]
        external_transforms[link_index] = np.concatenate(
            [transform[:3, :3].reshape(9), transform[:3, 3]]
        )

    reduced_fixed: List[np.ndarray] = []
    reduced_parents: List[int] = []
    for old_index in retained:
        if old_index in roots:
            reduced_parents.append(old_to_new[old_index])
            reduced_fixed.append(fixed[old_index])
            continue
        old_parent = retained_ancestor(parents[old_index])
        reduced_parents.append(
            old_to_new[old_parent] if old_parent is not None else old_to_new[old_index]
        )
        reduced_fixed.append(compose_from_ancestor(old_parent, old_index)[:3, :4])

    reduced_mass_com: List[np.ndarray] = []
    reduced_inertias: List[np.ndarray] = []
    for spatial in aggregate:
        packed_mass_com, packed_inertia = _pack_spatial_inertia(spatial)
        reduced_mass_com.append(packed_mass_com)
        reduced_inertias.append(packed_inertia)

    chain_map, level_starts, level_links, num_levels, max_level_width = _chain_schedule(
        reduced_parents
    )
    threads = _threads_per_batch(max_level_width, len(retained), num_levels)
    retained_indices = np.asarray(retained, dtype=np.int64)
    reduced_joint_map = model.joint_map[retained_indices]
    reduced_offsets = (
        model.joint_offset_map.reshape(-1, 2)[retained_indices].reshape(-1)
    )
    expected = np.arange(len(retained))
    direct_joints = bool(
        np.array_equal(reduced_joint_map, expected)
        and np.all(reduced_offsets.reshape(-1, 2)[:, 0] == 1.0)
        and np.all(reduced_offsets.reshape(-1, 2)[:, 1] == 0.0)
    )
    return RneaModel(
        fixed_transforms=np.stack(reduced_fixed),
        link_masses_com=np.stack(reduced_mass_com),
        link_inertias=np.stack(reduced_inertias),
        joint_map_type=model.joint_map_type[retained_indices],
        joint_map=reduced_joint_map,
        link_map=np.asarray(reduced_parents, dtype=np.int64),
        chain_map=chain_map,
        joint_offset_map=reduced_offsets,
        level_starts=level_starts,
        level_links=level_links,
        num_links=len(retained),
        num_levels=num_levels,
        num_original_links=num_original,
        threads_per_batch=threads,
        external_force_owners=external_owners,
        external_force_transforms=external_transforms,
        all_movable=bool(np.all(reduced_joint_map >= 0)),
        direct_joints=direct_joints,
    )



@dataclasses.dataclass
class SplineData:
    num_knots: int
    degree: int
    interpolation_steps: int
    native_horizon: int
    padding: int
    reference_intervals: int
    basis_position: np.ndarray
    basis_velocity: np.ndarray
    basis_acceleration: np.ndarray
    basis_jerk: np.ndarray
    fit_matrix: np.ndarray
    path_normal: np.ndarray
    arc_progress: np.ndarray
    start_position_coefficient: np.ndarray
    start_velocity_coefficient: np.ndarray
    start_acceleration_coefficient: np.ndarray
    start_jerk_coefficient: np.ndarray
    goal_position_coefficient: np.ndarray
    path_normal_trace: float
    path_diagonal_scale: float

    def layout(self) -> Dict[str, Any]:
        return {
            "num_knots": self.num_knots,
            "degree": self.degree,
            "native_horizon": self.native_horizon,
            "interpolation_steps": self.interpolation_steps,
            "padding": self.padding,
            "reference_intervals": self.reference_intervals,
        }


def _bspline_basis(num_knots: int, degree: int, steps: int) -> Tuple[np.ndarray, np.ndarray]:
    """Clamped cubic B-spline design matrix over the padded control layout.

    The exporter's ``SplineLayout`` has ``num_knots + degree + 1`` control spans
    with ``steps`` native samples per span. Four stationary boundary supports are
    reserved at each end, leaving ``num_knots - 1`` free action controls; the final
    action is consumed by the implicit goal.
    """
    spans, knots, x = _clamped_knots(num_knots, degree, steps)
    control_count = len(knots) - degree - 1
    design = np.zeros((x.size, control_count), dtype=np.float64)
    for index in range(control_count):
        coefficients = np.zeros(control_count)
        coefficients[index] = 1.0
        design[:, index] = _evaluate_bspline(knots, coefficients, degree, x)
    return design, x


def _clamped_knots(
    num_knots: int, degree: int, steps: int
) -> Tuple[int, np.ndarray, np.ndarray]:
    """Uniform clamped knot vector and the native sample grid for the spline layout."""
    spans = num_knots + degree + 1
    knots = np.concatenate(
        [
            np.arange(-degree, 0, dtype=np.float64),
            np.arange(0, spans + 1, dtype=np.float64),
            np.arange(spans + 1, spans + 1 + degree, dtype=np.float64),
        ]
    )
    x = np.arange(0.0, spans * steps + 0.5, 1.0 / steps, dtype=np.float64)[
        : spans * steps + 1
    ]
    return spans, knots, x


def _evaluate_bspline(
    knots: np.ndarray, coefficients: np.ndarray, degree: int, x: np.ndarray
) -> np.ndarray:
    """Evaluate one B-spline basis by de Boor's recursion (no third-party dependency)."""
    last = len(coefficients) - 1
    values = np.zeros_like(x)
    for state_index, value in enumerate(x):
        span = int(np.searchsorted(knots, value, side="right") - 1)
        span = min(max(span, degree), last)
        work = np.array(
            [coefficients[j + span - degree] for j in range(degree + 1)],
            dtype=np.float64,
        )
        for level in range(1, degree + 1):
            for index in range(degree, level - 1, -1):
                left = knots[index + span - degree]
                right = knots[index + span + 1 - level]
                denominator = right - left
                alpha = 0.0 if denominator <= 0.0 else (value - left) / denominator
                work[index] = (1.0 - alpha) * work[index - 1] + alpha * work[index]
        values[state_index] = work[degree]
    return values


def _bspline_derivative_basis(
    num_knots: int, degree: int, steps: int, order: int
) -> np.ndarray:
    """Derivative design matrix with per-sample dt := 1/interpolation_steps."""
    design, x = _bspline_basis(num_knots, degree, steps)
    if order == 0:
        return design
    _, knots, _ = _clamped_knots(num_knots, degree, steps)
    control_count = design.shape[1]
    derivative = np.zeros_like(design)
    for index in range(control_count):
        coefficients = np.zeros(control_count)
        coefficients[index] = 1.0
        derivative[:, index] = _evaluate_bspline_derivative(knots, coefficients, degree, x, order)
    scale = float(steps) ** order
    return derivative * scale


def _evaluate_bspline_derivative(
    knots: np.ndarray, coefficients: np.ndarray, degree: int, x: np.ndarray, order: int
) -> np.ndarray:
    """d^order/du^order of a B-spline via finite differences of the de Boor sum."""
    # The basis is evaluated on a uniform grid with a fixed step; a high-order
    # central difference over the same knot domain keeps this analytic enough for
    # a schema fixture without adding a spline dependency.
    step = 1.0 / 4096.0
    if order == 1:
        return (
            _evaluate_bspline(knots, coefficients, degree, x + step)
            - _evaluate_bspline(knots, coefficients, degree, x - step)
        ) / (2.0 * step)
    if order == 2:
        return (
            _evaluate_bspline(knots, coefficients, degree, x + step)
            - 2.0 * _evaluate_bspline(knots, coefficients, degree, x)
            + _evaluate_bspline(knots, coefficients, degree, x - step)
        ) / (step * step)
    return (
        _evaluate_bspline(knots, coefficients, degree, x + 2 * step)
        - 2.0 * _evaluate_bspline(knots, coefficients, degree, x + step)
        + 2.0 * _evaluate_bspline(knots, coefficients, degree, x - step)
        - _evaluate_bspline(knots, coefficients, degree, x - 2 * step)
    ) / (2.0 * step * step * step)


def build_spline(num_knots: int) -> SplineData:
    """Build the fitter design matrices exported in the motion manifest."""
    degree = SPLINE_DEGREE
    steps = SPLINE_INTERPOLATION_STEPS
    spans = num_knots + degree + 1
    native_horizon = spans * steps + 1
    padding = steps
    reference_intervals = native_horizon - 2 * padding - 1
    free_knots = num_knots - 1

    design, _ = _bspline_basis(num_knots, degree, steps)
    free = design[:, padding : padding + free_knots]
    basis_position = free
    basis_velocity = _bspline_derivative_basis(num_knots, degree, steps, 1)[
        :, padding : padding + free_knots
    ]
    basis_acceleration = _bspline_derivative_basis(num_knots, degree, steps, 2)[
        :, padding : padding + free_knots
    ]
    basis_jerk = _bspline_derivative_basis(num_knots, degree, steps, 3)[
        :, padding : padding + free_knots
    ]
    path_normal = basis_position.T @ basis_position
    path_normal = 0.5 * (path_normal + path_normal.T)
    regularization = 1.0e-6
    diagonal_scale = float(np.diagonal(path_normal).mean())
    normal = path_normal + regularization * diagonal_scale * np.eye(free_knots)
    fit_matrix = np.linalg.inv(normal) @ basis_position.T

    def boundary_coefficient(basis: np.ndarray, column: int) -> np.ndarray:
        rhs = basis.T @ design[:, column]
        return -(np.linalg.inv(normal) @ rhs)

    start_position = boundary_coefficient(basis_position, padding - 1)
    start_velocity = boundary_coefficient(basis_velocity, padding - 1)
    start_acceleration = boundary_coefficient(basis_acceleration, padding - 1)
    start_jerk = boundary_coefficient(basis_jerk, padding - 1)
    goal_position = boundary_coefficient(basis_position, padding + free_knots)

    arc_progress = np.empty(native_horizon, dtype=np.float64)
    arc_progress[:padding] = 0.0
    arc_progress[padding : native_horizon - padding] = np.linspace(
        0.0, 1.0, native_horizon - 2 * padding
    )
    arc_progress[native_horizon - padding :] = 1.0

    return SplineData(
        num_knots=num_knots,
        degree=degree,
        interpolation_steps=steps,
        native_horizon=native_horizon,
        padding=padding,
        reference_intervals=reference_intervals,
        basis_position=basis_position,
        basis_velocity=basis_velocity,
        basis_acceleration=basis_acceleration,
        basis_jerk=basis_jerk,
        fit_matrix=fit_matrix,
        path_normal=path_normal,
        arc_progress=arc_progress,
        start_position_coefficient=start_position,
        start_velocity_coefficient=start_velocity,
        start_acceleration_coefficient=start_acceleration,
        start_jerk_coefficient=start_jerk,
        goal_position_coefficient=goal_position,
        path_normal_trace=float(np.trace(path_normal)),
        path_diagonal_scale=diagonal_scale,
    )



class ArtifactWriter:
    """Write tensors and manifests while recording their checksums."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.tensors: List[Dict[str, Any]] = []
        self.manifests: Dict[str, Dict[str, Any]] = {}
        self.files: Dict[str, str] = {}

    def tensor(self, manifest: str, name: str, filename: str, dtype: str, value: Any) -> Dict[str, Any]:
        array = np.ascontiguousarray(np.asarray(value, dtype=DTYPES[dtype]))
        expected_extension = DTYPE_EXTENSIONS[dtype]
        if not filename.endswith(expected_extension):
            raise ValueError(f"{name}: {filename} does not match dtype {dtype}")
        payload = array.tobytes(order="C")
        path = self.out_dir / filename
        path.write_bytes(payload)
        entry = {
            "file": filename,
            "dtype": dtype,
            "shape": list(array.shape),
            "bytes": len(payload),
        }
        self.tensors.append(
            {
                "manifest": manifest,
                "name": name,
                "file": filename,
                "dtype": dtype,
                "shape": list(array.shape),
                "bytes": len(payload),
                "sha256": sha256_bytes(payload),
            }
        )
        self.files[filename] = sha256_bytes(payload)
        return entry

    def manifest(self, name: str, document: Dict[str, Any]) -> None:
        filename, expected_version = MANIFEST_SCHEMA[name]
        if document.get("schema_version") != expected_version:
            raise ValueError(
                f"{name}: manifest schema_version {document.get('schema_version')} "
                f"!= {expected_version}"
            )
        payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8")
        (self.out_dir / filename).write_bytes(payload)
        self.manifests[name] = {
            "file": filename,
            "schema_version": expected_version,
            "sha256": sha256_bytes(payload),
        }
        self.files[filename] = sha256_bytes(payload)


def _fixture_kernel(symbol: str, block_dim: int = 128, **extra: Any) -> Dict[str, Any]:
    """A kernel slot with no cubin: this artifact never loads device code."""
    entry: Dict[str, Any] = {
        "fixture": True,
        "kind": "fixture",
        "symbol": symbol,
        "source": "fixture_no_cubin",
        "shared_memory": 0,
        "block_dim": block_dim,
    }
    entry.update(extra)
    return entry



def _kinematics_kernel(model: RobotModel) -> Dict[str, Any]:
    symbol = (
        "curobo::kinematics::kinematics_forward_spheres_jacobian_kernel"
        f"<{model.num_links}, 32, false, false, {model.num_dof}, 0, "
        f"{model.num_tool_frames}, 1>"
    )
    return _fixture_kernel(symbol)


def _target_device() -> Dict[str, Any]:
    return {
        "kind": "fixture",
        "name": "cpu",
        "arch": "fixture",
        "sm_count": 0,
        "cuda_available": False,
    }


def write_kinematics(writer: ArtifactWriter, model: RobotModel, sources: Dict[str, Any]) -> Dict[str, Any]:
    tensors = {
        "fixed_transforms": writer.tensor(
            "kinematics", "fixed_transforms", "fixed_transforms.f32", "float32", model.fixed_transforms
        ),
        "joint_map_type": writer.tensor(
            "kinematics", "joint_map_type", "joint_map_type.i8", "int8", model.joint_map_type
        ),
        "joint_map": writer.tensor(
            "kinematics", "joint_map", "joint_map.i16", "int16", model.joint_map
        ),
        "link_map": writer.tensor(
            "kinematics", "link_map", "link_map.i16", "int16", model.link_map
        ),
        "tool_frame_map": writer.tensor(
            "kinematics", "tool_frame_map", "tool_frame_map.i16", "int16", model.tool_frame_map
        ),
        "joint_offset_map": writer.tensor(
            "kinematics", "joint_offset_map", "joint_offset_map.f32", "float32", model.joint_offset_map
        ),
        "tool_joint_links_data": writer.tensor(
            "kinematics",
            "tool_joint_links_data",
            "tool_joint_links_data.i16",
            "int16",
            model.tool_joint_links_data,
        ),
        "tool_joint_links_offsets": writer.tensor(
            "kinematics",
            "tool_joint_links_offsets",
            "tool_joint_links_offsets.i16",
            "int16",
            model.tool_joint_links_offsets,
        ),
        "joint_link_influence_words": writer.tensor(
            "kinematics",
            "joint_link_influence_words",
            "joint_link_influence_words.i32",
            "int32",
            model.joint_link_influence_words,
        ),
        "joint_links_data": writer.tensor(
            "kinematics", "joint_links_data", "joint_links_data.i16", "int16", model.joint_links_data
        ),
        "joint_links_offsets": writer.tensor(
            "kinematics",
            "joint_links_offsets",
            "joint_links_offsets.i16",
            "int16",
            model.joint_links_offsets,
        ),
        "link_masses_com": writer.tensor(
            "kinematics", "link_masses_com", "link_masses_com.f32", "float32", model.link_masses_com
        ),
    }
    document = {
        "schema_version": MANIFEST_SCHEMA["kinematics"][1],
        "arch": "fixture",
        "curobo_source_dir": str(REPOSITORY_ROOT),
        "source": sources["source"],
        "target_device": _target_device(),
        "base_link": model.base_link,
        "num_links": model.num_links,
        "num_dof": model.num_dof,
        "num_tool_frames": model.num_tool_frames,
        "joint_position_limit_expansion_radians": sources["joint_limit_expansion"],
        "link_names": model.link_names,
        "joint_names": model.joint_names,
        "tool_frames": model.tool_frames,
        "tensors": tensors,
        "kernel": _kinematics_kernel(model),
    }
    writer.manifest("kinematics", document)
    return document


def _ik_kernels(model: RobotModel, scene_capacities: Dict[str, int], num_line_search: int) -> Dict[str, Any]:
    kernels: Dict[str, Any] = {
        name: _fixture_kernel(
            f"curobo::ik::{name}_kernel",
            32 if name == "prepare_initial_state" else 128,
        )
        for name in (
            "initialize",
            "error",
            "update",
            "update_error",
            "rank",
            "finalize",
            "combine_lbfgs_rollout",
        )
    }
    kernels["lbfgs"] = _fixture_kernel("curobo::optimization::kernel_lbfgs_step_vector_free")
    line_symbol = f"curobo::optimization::line_search::kernel_line_search<float, {num_line_search}, 2, true, "
    kernels["line_search"] = _fixture_kernel(line_symbol + "false>")
    kernels["line_search_backtracking"] = _fixture_kernel(line_symbol + "true>")
    kernels["levenberg_marquardt"] = _fixture_kernel(
        "curobo::optimization::levenberg_marquardt_step_kernel", 32
    )
    kernels["cspace"] = _fixture_kernel("curobo::cost::forward_cspace_position_kernel")
    for name, capacity in scene_capacities.items():
        if capacity <= 0:
            continue
        kernels[f"collision_{name}"] = _fixture_kernel(
            f"curobo::geometry::collision::tiled_collision_kernel<{capacity}>",
            max_obstacles=capacity,
        )
    kernels["kinematics"] = _fixture_kernel(
        "curobo::kinematics::kinematics_forward_spheres_jacobian_kernel"
        f"<{model.num_links}, 32, true, false, {model.num_dof}, {model.num_spheres}, "
        f"{model.num_tool_frames}, 1>"
    )
    kernels["kinematics_backward"] = _fixture_kernel(
        "curobo::kinematics::kinematics_backward_spheres_kernel"
        f"<{model.num_links}, {model.num_dof}, 32, true>"
    )
    kernels["self_collision"] = _fixture_kernel(
        "curobo::geometry::self_collision::self_collision_exact_distance_kernel"
        f"<0, false, true, {model.num_spheres}, {model.self_collision_pairs.shape[0]}, 256>",
        num_pairs=int(model.self_collision_pairs.shape[0]),
    )
    return kernels


def write_ik(
    writer: ArtifactWriter,
    model: RobotModel,
    ik_config: Dict[str, Any],
    metrics_config: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    rollout = ik_config["rollout"]
    optimizer = ik_config["optimizer"]
    cspace = rollout["cost_cfg"]["cspace_cfg"]
    tool_pose = rollout["cost_cfg"]["tool_pose_cfg"]
    scene = rollout["constraint_cfg"]["scene_collision_cfg"]
    self_collision = rollout["constraint_cfg"]["self_collision_cfg"]
    start_cspace = metrics_config["rollout"]["convergence_cfg"]["start_cspace_dist_cfg"]
    scene_capacities = dict(DEFAULT_SCENE_CAPACITIES)

    margin = (model.position_bounds[1] - model.position_bounds[0]) * SEED_IK_JOINT_LIMIT_MARGIN
    lower = model.position_bounds[0] + margin
    upper = model.position_bounds[1] - margin
    default = model.default_joint_position
    unit_seeds = np.asarray(
        [
            [_halton(index, _HALTON_PRIMES[dim]) for dim in range(model.num_dof)]
            for index in range(1, args.ik_seed_samples + 1)
        ],
        dtype=np.float64,
    )
    seeds = lower[None, :] + unit_seeds * (upper - lower)[None, :]

    cspace_weight = np.asarray(cspace["weight"], dtype=np.float64)
    cspace_activation = np.asarray(cspace["activation_distance"], dtype=np.float64)
    target_dof_weight = cspace.get("cspace_target_dof_weight")
    if target_dof_weight is None:
        target_dof_weight = np.ones(model.num_dof, dtype=np.float64)
    target_dof_weight = np.asarray(target_dof_weight, dtype=np.float64)
    optimization_step_max = float(optimizer.get("step_scale", 1.0)) * np.abs(
        model.position_bounds[1] - model.position_bounds[0]
    )
    line_search = np.asarray(optimizer["line_search_scale"], dtype=np.float64)

    tensors = {
        "joint_position_lower": writer.tensor(
            "ik", "joint_position_lower", "joint_position_lower.f32", "float32", lower
        ),
        "joint_position_upper": writer.tensor(
            "ik", "joint_position_upper", "joint_position_upper.f32", "float32", upper
        ),
        "default_joint_position": writer.tensor(
            "ik", "default_joint_position", "default_joint_position.f32", "float32", default
        ),
        "seed_positions": writer.tensor(
            "ik", "seed_positions", "ik_seed_positions.f32", "float32", seeds
        ),
        "link_spheres": writer.tensor(
            "ik", "link_spheres", "link_spheres.f32", "float32", model.link_spheres
        ),
        "sphere_collision_mask": writer.tensor(
            "ik",
            "sphere_collision_mask",
            "sphere_collision_mask.u32",
            "uint32",
            model.sphere_collision_mask,
        ),
        "link_sphere_map": writer.tensor(
            "ik", "link_sphere_map", "link_sphere_map.i16", "int16", model.link_sphere_map
        ),
        "ik_position_bounds": writer.tensor(
            "ik", "ik_position_bounds", "ik_position_bounds.f32", "float32", model.position_bounds
        ),
        "ik_velocity_bounds": writer.tensor(
            "ik", "ik_velocity_bounds", "ik_velocity_bounds.f32", "float32", model.velocity_bounds
        ),
        "ik_cspace_weight": writer.tensor(
            "ik", "ik_cspace_weight", "ik_cspace_weight.f32", "float32", cspace_weight
        ),
        "ik_cspace_activation_distance": writer.tensor(
            "ik",
            "ik_cspace_activation_distance",
            "ik_cspace_activation_distance.f32",
            "float32",
            cspace_activation,
        ),
        "ik_cspace_target_weight": writer.tensor(
            "ik",
            "ik_cspace_target_weight",
            "ik_cspace_target_weight.f32",
            "float32",
            [cspace.get("cspace_target_weight", 0.0)],
        ),
        "ik_cspace_target_dof_weight": writer.tensor(
            "ik",
            "ik_cspace_target_dof_weight",
            "ik_cspace_target_dof_weight.f32",
            "float32",
            target_dof_weight,
        ),
        "ik_cspace_regularization_weight": writer.tensor(
            "ik",
            "ik_cspace_regularization_weight",
            "ik_cspace_regularization_weight.f32",
            "float32",
            cspace.get("squared_l2_regularization_weight", [0.0, 0.0]),
        ),
        "ik_start_cspace_weight": writer.tensor(
            "ik",
            "ik_start_cspace_weight",
            "ik_start_cspace_weight.f32",
            "float32",
            [start_cspace["weight"]],
        ),
        "ik_start_cspace_dof_weight": writer.tensor(
            "ik",
            "ik_start_cspace_dof_weight",
            "ik_start_cspace_dof_weight.f32",
            "float32",
            model.cspace_distance_weight,
        ),
        "ik_world_collision_weight": writer.tensor(
            "ik",
            "ik_world_collision_weight",
            "ik_world_collision_weight.f32",
            "float32",
            [scene["weight"]],
        ),
        "ik_self_collision_weight": writer.tensor(
            "ik",
            "ik_self_collision_weight",
            "ik_self_collision_weight.f32",
            "float32",
            [self_collision["weight"]],
        ),
        "ik_optimizer_collision_activation_distance": writer.tensor(
            "ik",
            "ik_optimizer_collision_activation_distance",
            "ik_optimizer_collision_activation_distance.f32",
            "float32",
            [scene["activation_distance"]],
        ),
        "ik_line_search_scale": writer.tensor(
            "ik", "ik_line_search_scale", "ik_line_search_scale.f32", "float32", line_search
        ),
        "ik_optimization_step_max": writer.tensor(
            "ik",
            "ik_optimization_step_max",
            "ik_optimization_step_max.f32",
            "float32",
            optimization_step_max,
        ),
        "self_collision_padding": writer.tensor(
            "ik",
            "self_collision_padding",
            "self_collision_padding.f32",
            "float32",
            model.self_collision_padding,
        ),
        "self_collision_pairs": writer.tensor(
            "ik",
            "self_collision_pairs",
            "self_collision_pairs.i16",
            "int16",
            model.self_collision_pairs,
        ),
    }
    num_line_search = int(line_search.size)
    num_residuals = 6 * model.num_tool_frames + model.num_dof
    document = {
        "schema_version": MANIFEST_SCHEMA["ik"][1],
        "arch": "fixture",
        "num_links": model.num_links,
        "num_dof": model.num_dof,
        "num_tool_frames": model.num_tool_frames,
        "num_spheres": model.num_spheres,
        "num_residuals": num_residuals,
        "max_seeds": args.max_ik_seeds,
        "num_seed_samples": args.ik_seed_samples,
        "max_goalset": args.max_ik_goalset,
        "num_self_collision_pairs": int(model.self_collision_pairs.shape[0]),
        "history": int(optimizer.get("history", 7)),
        "num_line_search": num_line_search,
        "optimizer": {
            "num_iterations": int(optimizer.get("num_iters", 100)),
            "epsilon": float(optimizer.get("epsilon", 0.01)),
            "initial_step_scale": float(optimizer.get("initial_step_scale", 0.1)),
            "armijo_threshold": float(optimizer.get("line_search_wolfe_c_1", 1e-5)),
            "curvature_threshold": float(optimizer.get("line_search_wolfe_c_2", 0.9)),
            "convergence_iteration": int(optimizer.get("convergence_iteration", 0)),
            "cost_delta_threshold": float(optimizer.get("cost_delta_threshold", 0.0)),
            "cost_relative_threshold": float(optimizer.get("cost_relative_threshold", 0.0)),
            "position_weight": float(tool_pose["weight"][0]),
            "orientation_weight": float(tool_pose["weight"][1]),
        },
        "scene_capacities": scene_capacities,
        "tensors": tensors,
        "kernels": _ik_kernels(model, scene_capacities, num_line_search),
    }
    writer.manifest("ik", document)
    return document


def write_rollout(
    writer: ArtifactWriter,
    model: RobotModel,
    rnea: RneaModel,
    profile_max_states: Dict[str, int],
) -> Dict[str, Any]:
    tensors = {
        "fixed_transforms": writer.tensor(
            "rollout", "fixed_transforms", "rnea_fixed_transforms.f32", "float32", rnea.fixed_transforms
        ),
        "link_masses_com": writer.tensor(
            "rollout", "link_masses_com", "rnea_link_masses_com.f32", "float32", rnea.link_masses_com
        ),
        "link_inertias": writer.tensor(
            "rollout", "link_inertias", "rnea_link_inertias.f32", "float32", rnea.link_inertias
        ),
        "original_link_masses_com": writer.tensor(
            "rollout",
            "original_link_masses_com",
            "rnea_original_link_masses_com.f32",
            "float32",
            model.link_masses_com,
        ),
        "original_link_inertias": writer.tensor(
            "rollout",
            "original_link_inertias",
            "rnea_original_link_inertias.f32",
            "float32",
            model.link_inertias,
        ),
        "external_force_owners": writer.tensor(
            "rollout",
            "external_force_owners",
            "rnea_external_force_owners.i16",
            "int16",
            rnea.external_force_owners,
        ),
        "external_force_transforms": writer.tensor(
            "rollout",
            "external_force_transforms",
            "rnea_external_force_transforms.f32",
            "float32",
            rnea.external_force_transforms,
        ),
        "effort_bounds": writer.tensor(
            "rollout", "effort_bounds", "rnea_effort_bounds.f32", "float32", model.effort_bounds
        ),
        "joint_map_type": writer.tensor(
            "rollout", "joint_map_type", "rnea_joint_map_type.i8", "int8", rnea.joint_map_type
        ),
        "joint_map": writer.tensor(
            "rollout", "joint_map", "rnea_joint_map.i16", "int16", rnea.joint_map
        ),
        "link_map": writer.tensor(
            "rollout", "link_map", "rnea_link_map.i16", "int16", rnea.link_map
        ),
        "chain_map": writer.tensor(
            "rollout", "chain_map", "rnea_chain_map.i16", "int16", rnea.chain_map
        ),
        "joint_offset_map": writer.tensor(
            "rollout",
            "joint_offset_map",
            "rnea_joint_offset_map.f32",
            "float32",
            rnea.joint_offset_map,
        ),
        "gravity": writer.tensor(
            "rollout",
            "gravity",
            "rnea_gravity.f32",
            "float32",
            [0.0, 0.0, 0.0, 0.0, 0.0, 9.81],
        ),
        "level_starts": writer.tensor(
            "rollout", "level_starts", "rnea_level_starts.i16", "int16", rnea.level_starts
        ),
        "level_links": writer.tensor(
            "rollout", "level_links", "rnea_level_links.i16", "int16", rnea.level_links
        ),
    }
    profiles: Dict[str, Dict[str, Any]] = {}
    for profile_name in profile_max_states:
        profiles[profile_name] = {
            "threads_per_batch": rnea.threads_per_batch,
            "cache_floats_per_link": 32 if rnea.threads_per_batch > 1 else 20,
            "kernels": {
                "forward": _fixture_kernel(
                    "curobo::dynamics::rnea_forward_kernel"
                    f"<{rnea.num_links}, {model.num_dof}, {rnea.threads_per_batch}, false, "
                    f"{str(rnea.all_movable).lower()}, {str(rnea.direct_joints).lower()}, false>",
                    32,
                ),
                "backward": _fixture_kernel(
                    "curobo::dynamics::rnea_backward_kernel"
                    f"<{rnea.num_links}, {model.num_dof}, {rnea.threads_per_batch}, false, "
                    f"{str(rnea.all_movable).lower()}, {str(rnea.direct_joints).lower()}, false>",
                    32,
                ),
            },
        }
    forward_profiles = {
        "count": 1,
        "profile_0": {
            "max_states": max(profile_max_states.values()),
            "threads_per_batch": rnea.threads_per_batch,
            "kernel": _fixture_kernel(
                "curobo::dynamics::rnea_forward_kernel"
                f"<{rnea.num_links}, {model.num_dof}, {rnea.threads_per_batch}, false, "
                f"{str(rnea.all_movable).lower()}, {str(rnea.direct_joints).lower()}, false>",
                32,
            ),
        },
    }
    document = {
        "schema_version": MANIFEST_SCHEMA["rollout"][1],
        "arch": "fixture",
        "num_dof": model.num_dof,
        "num_links": rnea.num_links,
        "num_original_links": rnea.num_original_links,
        "num_levels": rnea.num_levels,
        "level_link_indices": int(rnea.level_links.size),
        "forward_profiles": forward_profiles,
        "tensors": tensors,
        "profiles": profiles,
    }
    writer.manifest("rollout", document)
    return document


def _trajopt_kernels(model: RobotModel, rnea: RneaModel, spline: SplineData, scene: Dict[str, int], num_line_search: int) -> Dict[str, Any]:
    kernels: Dict[str, Any] = {
        "kinematics": _fixture_kernel(
            "curobo::kinematics::kinematics_forward_spheres_kernel"
            f"<{model.num_links}, 32, true, false, {model.num_dof}, {model.num_spheres}, "
            f"{model.num_tool_frames}, 1>"
        ),
        "kinematics_backward": _fixture_kernel(
            "curobo::kinematics::kinematics_backward_spheres_kernel"
            f"<{model.num_links}, {model.num_dof}, 32, true>"
        ),
        "bspline_forward": _fixture_kernel(
            "curobo::trajectory::bspline::interpolate_bspline_kernel"
            "<float, 3, (curobo::trajectory::bspline::BasisBackend)2>"
        ),
        "time_scaled_dt": _fixture_kernel(
            "curobo::trajectory::bspline::bspline_time_scaled_dt_kernel"
            "<float, 3, (curobo::trajectory::bspline::BasisBackend)2>"
        ),
        "bspline_single_dt": _fixture_kernel(
            "curobo::trajectory::bspline::interpolate_bspline_single_dt_kernel"
            "<float, 3, (curobo::trajectory::bspline::BasisBackend)2>",
            256,
        ),
        "bspline_backward": _fixture_kernel("curobo_robot_runtime::trajectory_gradient_kernel<3, false>"),
        "bspline_backward_effort": _fixture_kernel(
            "curobo_robot_runtime::trajectory_gradient_kernel<3, true>"
        ),
        "reduce_rollout_cost": _fixture_kernel(
            "curobo_robot_runtime::reduce_costs<256>", 256, cost_terms=["cspace", "world_collision", "self_collision", "pose"]
        ),
        "reduce_rollout_cost_no_pose": _fixture_kernel(
            "curobo_robot_runtime::reduce_costs<256>", 256, cost_terms=["cspace", "world_collision", "self_collision"]
        ),
        "lbfgs": _fixture_kernel("curobo::optimization::kernel_lbfgs_step_circular"),
        "line_search": _fixture_kernel(
            f"curobo::optimization::line_search::kernel_line_search<float, {num_line_search}, 2, true, false>"
        ),
        "line_search_backtracking": _fixture_kernel(
            f"curobo::optimization::line_search::kernel_line_search<float, {num_line_search}, 2, true, true>"
        ),
        "cspace": _fixture_kernel("curobo::cost::forward_cspace_state_kernel"),
        "pose": _fixture_kernel("curobo::cost::goalset_pose_distance_kernel"),
    }
    for name in (
        "initialize_actions",
        "prepare_pose_criteria",
        "expand_trajectory_dt",
        "reduce_required_dt",
        "calculate_interpolation_horizon",
        "validate_interpolated",
        "accumulate",
        "finalize",
    ):
        kernels[name] = _fixture_kernel(
            f"curobo::trajopt::{name}_kernel", 32 if name == "prepare_initial_state" else 128
        )
    for name, capacity in scene.items():
        if capacity <= 0:
            continue
        kernels[f"collision_{name}"] = _fixture_kernel(
            f"curobo::geometry::collision::tiled_swept_collision_kernel<{capacity}>",
            max_obstacles=capacity,
        )
        kernels[f"metrics_collision_{name}"] = _fixture_kernel(
            f"curobo::geometry::collision::tiled_collision_kernel<{capacity}>",
            max_obstacles=capacity,
        )
        kernels[f"validation_collision_{name}"] = _fixture_kernel(
            f"curobo::geometry::collision::tiled_collision_kernel<{capacity}>",
            max_obstacles=capacity,
        )
    kernels["self_collision"] = _fixture_kernel(
        "curobo::geometry::self_collision::self_collision_exact_distance_kernel"
        f"<0, false, true, {model.num_spheres}, {model.self_collision_pairs.shape[0]}, 256>",
        num_pairs=int(model.self_collision_pairs.shape[0]),
    )
    return kernels


def write_trajopt(
    writer: ArtifactWriter,
    model: RobotModel,
    rnea: RneaModel,
    spline: SplineData,
    trajopt_config: Dict[str, Any],
    metrics_config: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    rollout = trajopt_config["rollout"]
    optimizer = trajopt_config["optimizer"]
    cspace = rollout["cost_cfg"]["cspace_cfg"]
    tool_pose = rollout["cost_cfg"]["tool_pose_cfg"]
    scene = rollout["constraint_cfg"]["scene_collision_cfg"]
    self_collision = rollout["constraint_cfg"]["self_collision_cfg"]
    metrics = metrics_config["rollout"]
    optimizer_steps = SPLINE_INTERPOLATION_STEPS
    metrics_steps = 1
    target_dof = cspace.get("cspace_target_dof_weight")
    if target_dof is None or len(target_dof) == 0:
        target_dof = np.ones(model.num_dof, dtype=np.float64)
    step_max = float(optimizer.get("step_scale", 1.0)) * np.abs(
        model.position_bounds[1] - model.position_bounds[0]
    )
    step_max = np.tile(step_max, spline.num_knots)
    dense_steps = (
        math.ceil(DEFAULT_MAXIMUM_TRAJECTORY_DT * spline.interpolation_steps / DEFAULT_INTERPOLATION_DT)
        + 1
    )
    minimum_buffer = (spline.num_knots + spline.degree + 1) * dense_steps + 1
    interpolation_buffer = max(1024, minimum_buffer)
    line_search = np.asarray(optimizer["line_search_scale"], dtype=np.float64)

    tensors = {
        "position_bounds": writer.tensor(
            "trajopt", "position_bounds", "trajopt_position_bounds.f32", "float32", model.position_bounds
        ),
        "velocity_bounds": writer.tensor(
            "trajopt", "velocity_bounds", "trajopt_velocity_bounds.f32", "float32", model.velocity_bounds
        ),
        "acceleration_bounds": writer.tensor(
            "trajopt",
            "acceleration_bounds",
            "trajopt_acceleration_bounds.f32",
            "float32",
            model.acceleration_bounds,
        ),
        "jerk_bounds": writer.tensor(
            "trajopt", "jerk_bounds", "trajopt_jerk_bounds.f32", "float32", model.jerk_bounds
        ),
        "state_bound_weight": writer.tensor(
            "trajopt", "state_bound_weight", "trajopt_state_bound_weight.f32", "float32", cspace["weight"]
        ),
        "state_activation_distance": writer.tensor(
            "trajopt",
            "state_activation_distance",
            "trajopt_state_activation_distance.f32",
            "float32",
            cspace["activation_distance"],
        ),
        "state_regularization_weight": writer.tensor(
            "trajopt",
            "state_regularization_weight",
            "trajopt_state_regularization_weight.f32",
            "float32",
            cspace["squared_l2_regularization_weight"],
        ),
        "cspace_target_weight": writer.tensor(
            "trajopt",
            "cspace_target_weight",
            "trajopt_cspace_target_weight.f32",
            "float32",
            [cspace.get("cspace_target_weight", 0.0)],
        ),
        "cspace_non_terminal_weight": writer.tensor(
            "trajopt",
            "cspace_non_terminal_weight",
            "trajopt_cspace_non_terminal_weight.f32",
            "float32",
            [cspace.get("cspace_non_terminal_weight_factor", 0.0)],
        ),
        "cspace_target_dof_weight": writer.tensor(
            "trajopt",
            "cspace_target_dof_weight",
            "trajopt_cspace_target_dof_weight.f32",
            "float32",
            target_dof,
        ),
        "tool_pose_weight": writer.tensor(
            "trajopt", "tool_pose_weight", "trajopt_tool_pose_weight.f32", "float32", tool_pose["weight"]
        ),
        "world_collision_weight": writer.tensor(
            "trajopt",
            "world_collision_weight",
            "trajopt_world_collision_weight.f32",
            "float32",
            [scene["weight"]],
        ),
        "self_collision_weight": writer.tensor(
            "trajopt",
            "self_collision_weight",
            "trajopt_self_collision_weight.f32",
            "float32",
            [float(self_collision["weight"]) / optimizer_steps],
        ),
        "metrics_world_collision_weight": writer.tensor(
            "trajopt",
            "metrics_world_collision_weight",
            "trajopt_metrics_world_collision_weight.f32",
            "float32",
            [metrics["constraint_cfg"]["scene_collision_cfg"]["weight"]],
        ),
        "metrics_self_collision_weight": writer.tensor(
            "trajopt",
            "metrics_self_collision_weight",
            "trajopt_metrics_self_collision_weight.f32",
            "float32",
            [float(metrics["constraint_cfg"]["self_collision_cfg"]["weight"]) / metrics_steps],
        ),
        "validation_self_collision_weight": writer.tensor(
            "trajopt",
            "validation_self_collision_weight",
            "trajopt_validation_self_collision_weight.f32",
            "float32",
            [
                float(metrics["constraint_cfg"]["self_collision_cfg"]["weight"])
                / float(metrics_steps**5)
            ],
        ),
        "line_search_scale": writer.tensor(
            "trajopt", "line_search_scale", "trajopt_line_search_scale.f32", "float32", line_search
        ),
        "optimization_step_max": writer.tensor(
            "trajopt",
            "optimization_step_max",
            "trajopt_optimization_step_max.f32",
            "float32",
            step_max,
        ),
        "link_spheres": writer.tensor(
            "trajopt", "link_spheres", "link_spheres.f32", "float32", model.link_spheres
        ),
        "sphere_collision_mask": writer.tensor(
            "trajopt",
            "sphere_collision_mask",
            "sphere_collision_mask.u32",
            "uint32",
            model.sphere_collision_mask,
        ),
        "link_sphere_map": writer.tensor(
            "trajopt", "link_sphere_map", "link_sphere_map.i16", "int16", model.link_sphere_map
        ),
        "self_collision_padding": writer.tensor(
            "trajopt",
            "self_collision_padding",
            "self_collision_padding.f32",
            "float32",
            model.self_collision_padding,
        ),
        "self_collision_pairs": writer.tensor(
            "trajopt",
            "self_collision_pairs",
            "self_collision_pairs.i16",
            "int16",
            model.self_collision_pairs,
        ),
    }
    document = {
        "schema_version": MANIFEST_SCHEMA["trajopt"][1],
        "arch": "fixture",
        "num_dof": model.num_dof,
        "num_links": model.num_links,
        "num_tool_frames": model.num_tool_frames,
        "num_spheres": model.num_spheres,
        "num_self_collision_pairs": int(model.self_collision_pairs.shape[0]),
        "num_knots": spline.num_knots,
        "trajectory_steps": spline.native_horizon,
        "spline_degree": spline.degree,
        "spline_layout": spline.layout(),
        "max_seeds": args.max_trajopt_seeds,
        "history": int(optimizer.get("history", 7)),
        "num_line_search": int(line_search.size),
        "base_dt": float(trajopt_config["transition_dt"]),
        "minimum_dt": DEFAULT_MINIMUM_TRAJECTORY_DT,
        "maximum_dt": DEFAULT_MAXIMUM_TRAJECTORY_DT,
        "interpolation_dt": DEFAULT_INTERPOLATION_DT,
        "interpolation_buffer_size": interpolation_buffer,
        "minimum_interpolation_buffer_size": minimum_buffer,
        "optimizer": {
            "epsilon": float(optimizer.get("epsilon", 0.01)),
            "initial_step_scale": float(optimizer.get("initial_step_scale", 0.1)),
            "armijo_threshold": float(optimizer.get("line_search_wolfe_c_1", 1e-5)),
            "curvature_threshold": float(optimizer.get("line_search_wolfe_c_2", 0.9)),
            "convergence_iteration": int(optimizer.get("convergence_iteration", 0)),
            "cost_delta_threshold": float(optimizer.get("cost_delta_threshold", 0.0)),
            "cost_relative_threshold": float(optimizer.get("cost_relative_threshold", 0.0)),
        },
        "scene_capacities": dict(DEFAULT_SCENE_CAPACITIES),
        "tensors": tensors,
        "kernels": _trajopt_kernels(
            model, rnea, spline, dict(DEFAULT_SCENE_CAPACITIES), int(line_search.size)
        ),
    }
    writer.manifest("trajopt", document)
    return document


def _shortcut_tables(path_capacity: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pairs = [
        (source, source + gap)
        for gap in range(path_capacity - 1, 1, -1)
        for source in range(path_capacity - gap)
    ]
    lookup = np.full(path_capacity * path_capacity, -1, dtype=np.int64)
    for edge, (source, destination) in enumerate(pairs):
        lookup[source * path_capacity + destination] = edge
    sources = np.asarray([source for source, _ in pairs], dtype=np.int64)
    destinations = np.asarray([destination for _, destination in pairs], dtype=np.int64)
    return sources, destinations, lookup


def write_rrt(
    writer: ArtifactWriter,
    model: RobotModel,
    rrt_resources: Dict[str, Any],
    planner: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    joint_range = model.position_bounds[1] - model.position_bounds[0]
    cspace_resolution = float(planner["cspace_resolution"])
    steer_buffer_size = int(rrt_resources["steer_buffer_size"])
    direct_steps = int(math.ceil(float(np.max(np.abs(joint_range))) / cspace_resolution)) + 1
    if direct_steps > steer_buffer_size:
        raise ValueError("graph-planner steer buffer is too small for a complete direct edge")
    direct_steps = max(2, direct_steps)
    shortcut_capacity = int(planner["shortcut_path_capacity"])
    shortcut_state_capacity = (
        int(rrt_resources["feasibility_buffer_size"])
        if planner.get("shortcut_state_capacity") is None
        else int(planner["shortcut_state_capacity"])
    )
    max_path_nodes = 2 * (args.rrt_max_iterations + 2)
    sources, destinations, lookup = _shortcut_tables(shortcut_capacity)
    samples = np.asarray(
        [
            [_halton(index, _HALTON_PRIMES[dim]) for dim in range(model.num_dof)]
            for index in range(1, RRT_SAMPLE_BUFFER_SIZE + 1)
        ],
        dtype=np.float64,
    )

    tensors = {
        "position_lower": writer.tensor(
            "rrt", "position_lower", "rrt_position_lower.f32", "float32", model.position_bounds[0]
        ),
        "position_upper": writer.tensor(
            "rrt", "position_upper", "rrt_position_upper.f32", "float32", model.position_bounds[1]
        ),
        "distance_weight": writer.tensor(
            "rrt",
            "distance_weight",
            "rrt_distance_weight.f32",
            "float32",
            np.ones(model.num_dof, dtype=np.float64),
        ),
        "samples": writer.tensor(
            "rrt", "samples", "rrt_samples.f32", "float32", samples
        ),
        "shortcut_pair_sources": writer.tensor(
            "rrt",
            "shortcut_pair_sources",
            "rrt_shortcut_pair_sources.i32",
            "int32",
            sources,
        ),
        "shortcut_pair_destinations": writer.tensor(
            "rrt",
            "shortcut_pair_destinations",
            "rrt_shortcut_pair_destinations.i32",
            "int32",
            destinations,
        ),
        "shortcut_edge_lookup": writer.tensor(
            "rrt", "shortcut_edge_lookup", "rrt_shortcut_edge_lookup.i32", "int32", lookup
        ),
        "link_spheres": writer.tensor(
            "rrt", "link_spheres", "link_spheres.f32", "float32", model.link_spheres
        ),
        "sphere_collision_mask": writer.tensor(
            "rrt",
            "sphere_collision_mask",
            "sphere_collision_mask.u32",
            "uint32",
            model.sphere_collision_mask,
        ),
        "link_sphere_map": writer.tensor(
            "rrt", "link_sphere_map", "link_sphere_map.i16", "int16", model.link_sphere_map
        ),
        "self_collision_padding": writer.tensor(
            "rrt",
            "self_collision_padding",
            "self_collision_padding.f32",
            "float32",
            model.self_collision_padding,
        ),
        "self_collision_pairs": writer.tensor(
            "rrt",
            "self_collision_pairs",
            "self_collision_pairs.i16",
            "int16",
            model.self_collision_pairs,
        ),
    }
    kernels: Dict[str, Any] = {}
    for name in (
        "nearest_target",
        "packed_append",
        "reconstruct_path",
        "prepare_samples",
        "frontier_samples",
        "steer_edges",
        "evaluate_edges",
        "prepare_direct_edges",
        "interpolate_direct_edges",
        "reduce_direct_edges",
        "classify_states",
        "select_connection",
        "shortcut_setup",
        "shortcut_fill_edges",
        "shortcut_reduce_edges",
        "shortcut_select_path",
    ):
        kernels[name] = _fixture_kernel(f"curobo::rrt::{name}_cuda_kernel_forward")
    kernels["kinematics"] = _fixture_kernel(
        "curobo::kinematics::kinematics_forward_spheres_kernel"
        f"<{model.num_links}, 32, true, false, {model.num_dof}, {model.num_spheres}, "
        f"{model.num_tool_frames}, 1>"
    )
    for name, capacity in DEFAULT_SCENE_CAPACITIES.items():
        if capacity <= 0:
            continue
        kernels[f"collision_{name}"] = _fixture_kernel(
            f"curobo::geometry::collision::tiled_collision_kernel<{capacity}>",
            max_obstacles=capacity,
        )
    kernels["self_collision"] = _fixture_kernel(
        "curobo::geometry::self_collision::self_collision_exact_distance_kernel"
        f"<0, false, true, {model.num_spheres}, {model.self_collision_pairs.shape[0]}, 256>",
        num_pairs=int(model.self_collision_pairs.shape[0]),
    )

    document = {
        "schema_version": MANIFEST_SCHEMA["rrt"][1],
        "arch": "fixture",
        "num_dof": model.num_dof,
        "num_links": model.num_links,
        "num_tool_frames": model.num_tool_frames,
        "num_spheres": model.num_spheres,
        "num_self_collision_pairs": int(model.self_collision_pairs.shape[0]),
        "samples_per_iteration": args.rrt_samples_per_iteration,
        "max_iterations": args.rrt_max_iterations,
        "max_nodes_per_tree": args.rrt_max_nodes_per_tree,
        "fixed_steer_steps": int(planner["fixed_steer_steps"]),
        "direct_steer_steps": direct_steps,
        "max_path_nodes": max_path_nodes,
        "sample_buffer_size": RRT_SAMPLE_BUFFER_SIZE,
        "max_batched_lanes": MAX_RRT_PLANS,
        "shortcut_path_capacity": shortcut_capacity,
        "shortcut_state_capacity": shortcut_state_capacity,
        "shortcut_edge_capacity": (shortcut_capacity - 1) * (shortcut_capacity - 2) // 2,
        "cspace_resolution": cspace_resolution,
        "max_extension_distance": planner.get("max_extension_distance"),
        "similarity_threshold": float(rrt_resources["cspace_similarity_threshold"]),
        "sampler_seed": int(rrt_resources["sampler_seed"]),
        "scene_capacities": dict(DEFAULT_SCENE_CAPACITIES),
        "tensors": tensors,
        "kernels": kernels,
    }
    writer.manifest("rrt", document)
    return document


def write_motion(
    writer: ArtifactWriter,
    model: RobotModel,
    spline: SplineData,
    motion_metadata: Dict[str, Any],
    max_path_nodes: int,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    max_velocity = model.velocity_bounds[1]
    max_acceleration = model.acceleration_bounds[1]
    max_jerk = model.jerk_bounds[1]
    tensors = {
        "arc_progress": writer.tensor(
            "motion", "arc_progress", "motion_arc_progress.f32", "float32", spline.arc_progress
        ),
        "fit_matrix": writer.tensor(
            "motion", "fit_matrix", "motion_fit_matrix.f32", "float32", spline.fit_matrix
        ),
        "start_coefficient": writer.tensor(
            "motion",
            "start_coefficient",
            "motion_start_coefficient.f32",
            "float32",
            spline.start_position_coefficient,
        ),
        "start_velocity_coefficient": writer.tensor(
            "motion",
            "start_velocity_coefficient",
            "motion_start_velocity_coefficient.f32",
            "float32",
            spline.start_velocity_coefficient,
        ),
        "start_acceleration_coefficient": writer.tensor(
            "motion",
            "start_acceleration_coefficient",
            "motion_start_acceleration_coefficient.f32",
            "float32",
            spline.start_acceleration_coefficient,
        ),
        "start_jerk_coefficient": writer.tensor(
            "motion",
            "start_jerk_coefficient",
            "motion_start_jerk_coefficient.f32",
            "float32",
            spline.start_jerk_coefficient,
        ),
        "goal_coefficient": writer.tensor(
            "motion",
            "goal_coefficient",
            "motion_goal_coefficient.f32",
            "float32",
            spline.goal_position_coefficient,
        ),
        "basis_position": writer.tensor(
            "motion", "basis_position", "motion_basis_position.f32", "float32", spline.basis_position
        ),
        "basis_velocity": writer.tensor(
            "motion", "basis_velocity", "motion_basis_velocity.f32", "float32", spline.basis_velocity
        ),
        "basis_acceleration": writer.tensor(
            "motion",
            "basis_acceleration",
            "motion_basis_acceleration.f32",
            "float32",
            spline.basis_acceleration,
        ),
        "basis_jerk": writer.tensor(
            "motion", "basis_jerk", "motion_basis_jerk.f32", "float32", spline.basis_jerk
        ),
        "path_normal": writer.tensor(
            "motion", "path_normal", "motion_path_normal.f32", "float32", spline.path_normal
        ),
        "max_velocity": writer.tensor(
            "motion", "max_velocity", "motion_max_velocity.f32", "float32", max_velocity
        ),
        "max_acceleration": writer.tensor(
            "motion", "max_acceleration", "motion_max_acceleration.f32", "float32", max_acceleration
        ),
        "max_jerk": writer.tensor(
            "motion", "max_jerk", "motion_max_jerk.f32", "float32", max_jerk
        ),
    }
    document = {
        "schema_version": MANIFEST_SCHEMA["motion"][1],
        "arch": "fixture",
        "num_dof": model.num_dof,
        "num_knots": spline.num_knots,
        "trajectory_steps": spline.native_horizon,
        "spline_layout": spline.layout(),
        "interpolation_steps": spline.interpolation_steps,
        "max_rrt_path_nodes": max_path_nodes,
        "max_trajopt_seeds": args.max_trajopt_seeds,
        "grasp_contact_link_names": model.grasp_contact_link_names,
        "fit": "bspline_time_optimal_irls",
        **motion_metadata,
        "tensors": tensors,
        "kernels": {
            "resample_path": _fixture_kernel("curobo::motion::resample_path_cuda_kernel_forward"),
            "prepare_seed_paths": _fixture_kernel(
                "curobo::motion::prepare_seed_paths_cuda_kernel_forward"
            ),
        },
    }
    writer.manifest("motion", document)
    return document


def write_mpc(writer: ArtifactWriter, mpc_config: Dict[str, Any]) -> Dict[str, Any]:
    rollout = mpc_config["rollout"]
    cost = rollout["cost_cfg"]["cspace_cfg"]
    collision = rollout["constraint_cfg"]
    world = collision["scene_collision_cfg"]
    if not world["use_sweep"] or not world["use_sweep_kernel"]:
        raise ValueError("native MPC requires swept collision checking")
    if cost["retime_weights"] or not cost["retime_regularization_weights"]:
        raise ValueError("native MPC requires unscaled bounds and dt-normalized regularization")
    values = (
        list(cost["weight"])
        + list(cost["activation_distance"])
        + list(cost["squared_l2_regularization_weight"])
        + [
            cost["cspace_target_weight"],
            cost["cspace_non_terminal_weight_factor"],
            world["weight"],
            collision["self_collision_cfg"]["weight"],
        ]
    )
    if len(values) != 19 or any(not math.isfinite(float(value)) or float(value) < 0 for value in values):
        raise ValueError("invalid MPC cost weights")
    payload = np.asarray(values, dtype=np.float64).astype(np.float32)
    writer.tensor("mpc", "mpc_cost_weights", "mpc_cost_weights.f32", "float32", payload)
    relative_source = ROBOT_SOURCES["franka"]["task_configs"][-1]
    document = {
        "schema_version": MANIFEST_SCHEMA["mpc"][1],
        "source": relative_source,
        "source_yaml": repo_path(relative_source).read_text(encoding="utf-8"),
        "weights": [float(value) for value in payload],
        "swept_collision": True,
        "retime_weights": False,
        "retime_regularization_weights": True,
        "layout": {
            "state_bound_weight": [0, 5],
            "state_activation_distance": [5, 5],
            "state_regularization_weight": [10, 5],
            "cspace_target_weight": [15, 1],
            "cspace_non_terminal_weight": [16, 1],
            "world_collision_weight": [17, 1],
            "self_collision_weight": [18, 1],
        },
        "tensors": {
            "mpc_cost_weights": {
                "file": "mpc_cost_weights.f32",
                "dtype": "float32",
                "shape": [19],
                "bytes": 76,
            }
        },
    }
    writer.manifest("mpc", document)
    return document


def _mc_tables(source_relative: str) -> Dict[str, Any]:
    """Read the marching-cubes lookup tables without importing torch/warp."""
    source = repo_path(source_relative).read_text(encoding="utf-8")
    tree = ast.parse(source)
    tri_table: Optional[List[Any]] = None
    num_table: Optional[List[int]] = None
    for node in tree.body:
        targets = []
        value_node = None
        if isinstance(node, ast.Assign):
            targets = [target.id for target in node.targets if isinstance(target, ast.Name)]
            value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            targets = [node.target.id]
            value_node = node.value
        if value_node is None:
            continue
        if "TRIANGLE_TABLE" in targets and isinstance(value_node, ast.Call):
            tri_table = _literal_list(value_node.args[0])
        elif "NUM_TRIANGLES_TABLE" in targets:
            num_table = _literal_list(value_node)
    if tri_table is None or num_table is None:
        raise ValueError("marching cubes tables were not found in the mapper sources")
    matrix = np.asarray(tri_table, dtype=np.int64)
    if matrix.ndim != 2:
        raise ValueError("TRIANGLE_TABLE must be a 2D literal")
    return {
        "num_triangles": num_table,
        "triangle_table": [int(value) for value in matrix.reshape(-1)],
        "triangle_table_shape": list(matrix.shape),
    }


def _literal_list(node: ast.AST) -> List[Any]:
    if isinstance(node, ast.List):
        return [ast.literal_eval(element) for element in node.elts]
    if isinstance(node, ast.Call):
        for argument in node.args:
            if isinstance(argument, ast.List):
                return [ast.literal_eval(element) for element in argument.elts]
    raise ValueError("expected a list literal")


def write_mapper(
    writer: ArtifactWriter, mapper_config_relative: str, mc_source_relative: str
) -> Dict[str, Any]:
    raw = json.loads(repo_path(mapper_config_relative).read_text(encoding="utf-8"))
    config = dict(raw)
    config.pop("SPDX-FileCopyrightText", None)
    config.pop("SPDX-License-Identifier", None)
    grid_shape = [int(value) for value in config["grid_shape"]]
    esdf_shape = [int(value) for value in config["esdf_grid_shape"]]
    num_samples = 1
    config.update(
        {
            "grid_shape": grid_shape,
            "esdf_grid_shape": esdf_shape,
            "origin": [float(value) for value in config.get("origin", [0.0, 0.0, 0.0])],
            "num_samples": num_samples,
            "adjacent_skip_steps": float(config.get("adjacent_skip_steps", 1.0)),
            "num_block_key_candidates": int(config["num_cameras"])
            * int(config["image_height"])
            * int(config["image_width"])
            * num_samples,
            "feature_dim": int(config.get("feature_dim", 8)),
            "feature_block_grid_size": int(config.get("feature_block_grid_size", 8)),
            "feature_grid_voxels": int(config.get("feature_block_grid_size", 8)) ** 3,
            "instance_grid_size": int(config.get("instance_grid_size", 8)),
            "instance_grid_voxels": int(config.get("instance_grid_size", 8)) ** 3,
            "feature_grid_height": int(config.get("feature_grid_height", 8)),
            "feature_grid_width": int(config.get("feature_grid_width", 10)),
            "feature_channels_per_thread": int(config.get("feature_channels_per_thread", 1)),
            "max_feature_tile_channels": int(config.get("max_feature_tile_channels", 32)),
            "feature_integration_kernel": "integrate_features_from_support_grouped_kernel",
            "color_grid_size": int(config.get("color_grid_size", 1)),
            "color_grid_voxels": int(config.get("color_grid_size", 1)) ** 3,
            "texture_num_cameras": int(config.get("texture_num_cameras", config["num_cameras"])),
            "texture_camera_image_height": int(
                config.get("texture_camera_image_height", config["image_height"])
            ),
            "texture_camera_image_width": int(
                config.get("texture_camera_image_width", config["image_width"])
            ),
            "enable_static": False,
            "seeding_method": "gather",
            "edt_solver": "pba",
            "decay_factor": float(config.get("decay_factor", 1.0)),
            "frustum_decay_factor": float(config.get("frustum_decay_factor", 1.0)),
            "pose_refiner_n_samples_per_ray": int(config.get("pose_refiner_n_samples_per_ray", 1)),
        }
    )
    base_kernel_names = (
        "mark_blocks_in_frustum_kernel",
        "apply_decay_and_sum_kernel",
        "recycle_empty_blocks_kernel",
        "compute_block_keys_only_kernel",
        "allocate_visible_blocks_from_keys_kernel",
        "build_support_pixels_from_keys_kernel",
        "clear_new_blocks_kernel",
        "clear_new_block_grid_rgb_kernel",
        "clear_new_block_features_kernel",
        "clear_new_block_instances_kernel",
        "clear_instance_slot_kernel",
        "mark_instance_removal_blocks_kernel",
        "remove_instance_geometry_kernel",
        "integrate_voxels_kernel",
        "integrate_block_grid_rgb_kernel",
        "integrate_instance_grid_kernel",
        "rescale_block_accumulators_kernel",
        "rescale_block_grid_rgb_kernel",
        "count_occupied_voxels_kernel",
        "extract_occupied_voxels_kernel",
        "set_point_query_kernel",
        "set_point_target_class_kernel",
        "count_point_edges_kernel",
        "sample_point_edges_kernel",
        "compact_surface_points_kernel",
        "seed_esdf_sites_gather_kernel",
        "compute_esdf_from_min_tsdf_kernel",
        "raycast_block_sparse_kernel",
        "raycast_block_sparse_color_kernel",
        "append_active_blocks_kernel",
        "count_surface_cubes_from_blocks_kernel",
        "append_surface_cubes_from_blocks_kernel",
        "count_total_triangles_kernel",
        "generate_mesh_kernel",
        "project_mesh_uvs_kernel",
    )
    kernels = {
        name: _fixture_kernel(f"curobo_mapper::{name}_cuda_kernel_forward")
        for name in base_kernel_names
    }
    kernels["ray_sdf_alignment_block_sparse_tiled_kernel"] = _fixture_kernel(
        "curobo_mapper::ray_sdf_alignment_block_sparse_tiled_kernel_cuda_kernel_forward",
        n_samples_per_ray=1,
    )
    for name in (
        "pose_refiner_count_valid_depth_kernel",
        "pose_refiner_initialize_state_kernel",
        "pose_refiner_solve_candidate_kernel",
        "pose_refiner_accept_candidate_kernel",
        "pose_refiner_copy_best_pose_kernel",
    ):
        kernels[name] = _fixture_kernel(f"curobo::optimization::pose_refiner::{name}")
    pba = {
        name: _fixture_kernel(f"curobo::parallel_banding::{name}")
        for name in ("kernel_flood_z", "kernel_maurer_axis", "kernel_color_axis")
    }
    document = {
        "schema_version": MANIFEST_SCHEMA["mapper"][1],
        "arch": "fixture",
        "warp_version": "fixture",
        "curobo_source_dir": str(REPOSITORY_ROOT),
        "config": config,
        "kernels": kernels,
        "pba": pba,
        "mc_tables": _mc_tables(mc_source_relative),
    }
    writer.manifest("mapper", document)
    return document



def _provenance(sources: Dict[str, Any]) -> Dict[str, Any]:
    def entry(relative: str) -> Dict[str, Any]:
        path = repo_path(relative)
        if not path.is_file():
            raise ValueError(f"source file not found: {relative}")
        return {"path": relative, "sha256": sha256_file(path)}

    return {
        "kind": "fixture",
        "generator": {
            "path": "rust/tools/make_fixture_artifact.py",
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "repository_git_sha": git_sha(),
        "sources": {
            "robot_config": entry(sources["robot_config"]),
            "urdf": entry(sources["urdf"]),
            "task_configs": [entry(path) for path in sources["task_configs"]],
            "mapper_config": entry(sources["mapper_config"]),
            "marching_cubes_tables": entry(sources["mc_table_source"]),
        },
        "schema_reference": [
            "cpp_runtime/robot/tools/export_robot_aot.py",
            "cpp_runtime/robot/tools/export_mpc_weights.py",
            "cpp_runtime/mapper/tools/export_mapper_aot.py",
        ],
        "environment": {
            "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "numpy": package_version("numpy"),
            "pyyaml": package_version("yaml"),
            "yourdfpy": package_version("yourdfpy"),
            "cuda": "not_used",
        },
        "num_dof": None,
        "numeric_policy": (
            "Tier 1: every tensor is derived on the CPU from the robot YAML, the URDF, "
            "and the task YAMLs. Tier 2 Python-oracle parity for IK/TrajOpt/planner/RRT/"
            "mapper values is blocked without a CUDA host (plan gate G3); "
            "derivative B-spline bases use a CPU evaluation of the documented spline layout."
        ),
        "kernel_policy": (
            "All kernel entries are fixture markers: no cubin, fatbin, or ptx is written, "
            "and the artifact must never be loaded as a deployment artifact."
        ),
    }


def _motion_metadata(spline: SplineData) -> Dict[str, Any]:
    return {
        "irls_iterations": 2,
        "regularization": 1.0e-6,
        "timing_regularization": 10.0,
        "trust_region_regularization": 5.0e-2,
        "irls_epsilon": 1.0e-6,
        "dt_epsilon": 1.0e-3,
        "trajectory_dt": 1.0,
        "path_normal_trace": spline.path_normal_trace,
        "path_diagonal_scale": spline.path_diagonal_scale,
    }


def generate(robot: str, out_dir: Path, args: argparse.Namespace) -> Dict[str, Any]:
    if out_dir.exists():
        # Only fixture-owned files are ever written; remove stale files so a
        # regenerated artifact never keeps bytes the index does not describe.
        for path in out_dir.iterdir():
            if path.is_file():
                path.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = dict(ROBOT_SOURCES[robot])
    robot_config = load_yaml(sources["robot_config"])["robot_cfg"]["kinematics"]
    sources["urdf"] = f"curobo/content/assets/{robot_config['urdf_path']}"

    model = build_model(robot, args.joint_limit_expansion)
    rnea = build_rnea_model(model)
    spline = build_spline(args.num_knots)

    ik_config = load_yaml(ROBOT_SOURCES[robot]["task_configs"][0])
    trajopt_config = load_yaml(ROBOT_SOURCES[robot]["task_configs"][1])
    trajopt_config["transition_dt"] = load_yaml(
        ROBOT_SOURCES[robot]["task_configs"][2]
    )["transition_model_cfg"]["dt_traj_params"]["base_dt"]
    metrics_config = load_yaml(ROBOT_SOURCES[robot]["task_configs"][3])
    rrt_resources = load_yaml(ROBOT_SOURCES[robot]["task_configs"][4])["graph_planner_resources"]
    rrt_planner = {
        "cspace_resolution": 0.02,
        "fixed_steer_steps": 64,
        "shortcut_path_capacity": 16,
        "shortcut_state_capacity": None,
        # BiRRTConfig derives the safe extension from the steering coverage.
        "max_extension_distance": (64 - 2) * 0.02,
    }
    mpc_config = load_yaml(ROBOT_SOURCES[robot]["task_configs"][5])

    writer = ArtifactWriter(out_dir)
    kinematics = write_kinematics(
        writer,
        model,
        {
            "source": {
                "kind": "robot_config",
                "robot_config": sources["robot_config"],
                "urdf": sources["urdf"],
            },
            "joint_limit_expansion": args.joint_limit_expansion,
        },
    )
    ik = write_ik(writer, model, ik_config, metrics_config, args)
    rrt_states = max(
        MAX_RRT_PLANS
        * args.rrt_samples_per_iteration
        * int(rrt_planner["fixed_steer_steps"]),
        2
        * MAX_RRT_PLANS
        * (int(math.ceil(float(np.max(np.abs(model.position_bounds[1] - model.position_bounds[0]))) / rrt_planner["cspace_resolution"])) + 1),
        int(rrt_resources["feasibility_buffer_size"]),
    )
    profile_max_states = {
        "ik": args.max_ik_seeds * len(np.asarray(ik_config["optimizer"]["line_search_scale"])),
        "rrt": rrt_states,
        "trajopt": args.max_trajopt_seeds
        * len(np.asarray(trajopt_config["optimizer"]["line_search_scale"]))
        * spline.native_horizon,
    }
    rollout = write_rollout(writer, model, rnea, profile_max_states)
    trajopt = write_trajopt(writer, model, rnea, spline, trajopt_config, metrics_config, args)
    rrt = write_rrt(writer, model, rrt_resources, rrt_planner, args)
    motion = write_motion(writer, model, spline, _motion_metadata(spline), int(rrt["max_path_nodes"]), args)
    mpc = write_mpc(writer, mpc_config)
    mapper = write_mapper(writer, sources["mapper_config"], sources["mc_table_source"])

    provenance = _provenance(sources)
    provenance["num_dof"] = model.num_dof
    index = {
        "kind": "fixture",
        "fixture_version": FIXTURE_INDEX_VERSION,
        "robot": robot,
        "generator": "rust/tools/make_fixture_artifact.py",
        "provenance": provenance,
        "schema_versions": {name: version for name, (_, version) in MANIFEST_SCHEMA.items()},
        "manifests": writer.manifests,
        "tensors": writer.tensors,
        "files": writer.files,
        "kernels": {"policy": "fixture", "cubin_count": 0},
        "notes": [
            "Schema/test fixture only: manifests mirror the C++ export schemas, "
            "but kernel entries carry no device code.",
            "Regenerate with: python rust/tools/make_fixture_artifact.py "
            f"--robot {robot} --out rust/fixtures/artifacts/{robot}",
        ],
    }
    payload = (json.dumps(index, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / FIXTURE_INDEX).write_bytes(payload)
    return index



class CheckError(Exception):
    """A fixture validation failure."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckError(message)


REQUIRED_MANIFEST_KEYS: Dict[str, Tuple[str, ...]] = {
    "kinematics": (
        "schema_version",
        "arch",
        "curobo_source_dir",
        "source",
        "target_device",
        "base_link",
        "num_links",
        "num_dof",
        "num_tool_frames",
        "joint_position_limit_expansion_radians",
        "link_names",
        "joint_names",
        "tool_frames",
        "tensors",
    ),
    "ik": (
        "schema_version",
        "arch",
        "num_links",
        "num_dof",
        "num_tool_frames",
        "num_spheres",
        "num_residuals",
        "max_seeds",
        "num_seed_samples",
        "max_goalset",
        "num_self_collision_pairs",
        "history",
        "num_line_search",
        "optimizer",
        "scene_capacities",
        "tensors",
        "kernels",
    ),
    "rollout": (
        "schema_version",
        "arch",
        "num_dof",
        "num_links",
        "num_original_links",
        "num_levels",
        "level_link_indices",
        "forward_profiles",
        "tensors",
        "profiles",
    ),
    "trajopt": (
        "schema_version",
        "arch",
        "num_dof",
        "num_links",
        "num_tool_frames",
        "num_spheres",
        "num_self_collision_pairs",
        "num_knots",
        "trajectory_steps",
        "spline_degree",
        "spline_layout",
        "max_seeds",
        "history",
        "num_line_search",
        "base_dt",
        "minimum_dt",
        "maximum_dt",
        "interpolation_dt",
        "interpolation_buffer_size",
        "minimum_interpolation_buffer_size",
        "optimizer",
        "scene_capacities",
        "tensors",
        "kernels",
    ),
    "rrt": (
        "schema_version",
        "arch",
        "num_dof",
        "num_links",
        "num_tool_frames",
        "num_spheres",
        "num_self_collision_pairs",
        "samples_per_iteration",
        "max_iterations",
        "max_nodes_per_tree",
        "fixed_steer_steps",
        "direct_steer_steps",
        "max_path_nodes",
        "sample_buffer_size",
        "max_batched_lanes",
        "shortcut_path_capacity",
        "shortcut_state_capacity",
        "shortcut_edge_capacity",
        "cspace_resolution",
        "max_extension_distance",
        "similarity_threshold",
        "sampler_seed",
        "scene_capacities",
        "tensors",
        "kernels",
    ),
    "motion": (
        "schema_version",
        "arch",
        "num_dof",
        "num_knots",
        "trajectory_steps",
        "spline_layout",
        "interpolation_steps",
        "max_rrt_path_nodes",
        "max_trajopt_seeds",
        "grasp_contact_link_names",
        "fit",
        "irls_iterations",
        "trajectory_dt",
        "path_normal_trace",
        "path_diagonal_scale",
        "tensors",
        "kernels",
    ),
    "mpc": (
        "schema_version",
        "source",
        "source_yaml",
        "weights",
        "swept_collision",
        "retime_weights",
        "retime_regularization_weights",
        "layout",
        "tensors",
    ),
    "mapper": (
        "schema_version",
        "arch",
        "warp_version",
        "curobo_source_dir",
        "config",
        "kernels",
        "pba",
        "mc_tables",
    ),
}


def _check_tensor_entries(
    manifest_name: str,
    tensors: Dict[str, Any],
    out_dir: Path,
    indexed: Dict[str, Dict[str, Any]],
) -> Dict[str, List[int]]:
    shapes: Dict[str, List[int]] = {}
    for name, entry in tensors.items():
        _require(isinstance(entry, dict), f"{manifest_name}.tensors[{name}] is not an object")
        for key in ("file", "dtype", "shape", "bytes"):
            _require(key in entry, f"{manifest_name}.tensors[{name}] is missing {key!r}")
        filename = entry["file"]
        dtype = entry["dtype"]
        _require(dtype in DTYPES, f"{manifest_name}.tensors[{name}] has unknown dtype {dtype!r}")
        _require(
            isinstance(entry["shape"], list) and all(isinstance(v, int) and v >= 0 for v in entry["shape"]),
            f"{manifest_name}.tensors[{name}] shape must be a list of non-negative ints",
        )
        path = out_dir / filename
        _require(path.is_file(), f"{manifest_name}.tensors[{name}] file {filename!r} is missing")
        actual = path.stat().st_size
        _require(
            actual == entry["bytes"],
            f"{manifest_name}.tensors[{name}] bytes {entry['bytes']} != file size {actual}",
        )
        itemsize = DTYPES[dtype].itemsize
        expected = int(np.prod(entry["shape"], dtype=np.int64)) * itemsize
        _require(
            expected == entry["bytes"],
            f"{manifest_name}.tensors[{name}] shape {entry['shape']} with {dtype} needs "
            f"{expected} bytes, manifest says {entry['bytes']}",
        )
        _require(
            filename in indexed,
            f"{manifest_name}.tensors[{name}] file {filename!r} has no index checksum",
        )
        digest = sha256_file(path)
        _require(
            digest == indexed[filename]["sha256"],
            f"{manifest_name}.tensors[{name}] checksum mismatch for {filename}: "
            f"index {indexed[filename]['sha256']} != file {digest}",
        )
        _require(
            indexed[filename]["bytes"] == entry["bytes"],
            f"{manifest_name}.tensors[{name}] index bytes disagree with the manifest",
        )
        shapes[name] = entry["shape"]
    return shapes


def _walk_kernels(node: Any, path: str, found: List[Tuple[str, Dict[str, Any]]]) -> None:
    if isinstance(node, dict):
        if node.get("fixture") is True and "symbol" in node:
            found.append((path, node))
            return
        for key, value in node.items():
            _walk_kernels(value, f"{path}.{key}" if path else key, found)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _walk_kernels(value, f"{path}[{index}]", found)


def check(robot: str, out_dir: Path) -> Dict[str, Any]:
    index_path = out_dir / FIXTURE_INDEX
    _require(index_path.is_file(), f"missing {FIXTURE_INDEX} in {out_dir}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    _require(index.get("kind") == "fixture", f"{FIXTURE_INDEX} kind must be 'fixture'")
    _require(
        index.get("fixture_version") == FIXTURE_INDEX_VERSION,
        f"{FIXTURE_INDEX} version {index.get('fixture_version')} != {FIXTURE_INDEX_VERSION}",
    )
    provenance = index.get("provenance") or {}
    _require(bool(provenance.get("sources")), "provenance.sources is missing")
    _require(
        provenance.get("environment", {}).get("cuda") == "not_used",
        "provenance must record that CUDA was not used",
    )
    _require(
        index.get("kernels", {}).get("policy") == "fixture",
        "index must record the fixture kernel policy",
    )

    indexed: Dict[str, Dict[str, Any]] = {}
    for entry in index.get("tensors", []):
        for key in ("file", "dtype", "shape", "bytes", "sha256"):
            _require(key in entry, f"index tensor entry is missing {key!r}: {entry}")
        indexed[entry["file"]] = entry
    for name, record in index.get("manifests", {}).items():
        _require(name in MANIFEST_SCHEMA, f"index lists unknown manifest {name!r}")
        indexed[record["file"]] = {
            "sha256": record["sha256"],
            "bytes": (out_dir / record["file"]).stat().st_size
            if (out_dir / record["file"]).is_file()
            else -1,
        }

    # Stale state: nothing may be present that the index does not describe.
    present = {path.name for path in out_dir.iterdir() if path.is_file()}
    known = set(indexed) | {FIXTURE_INDEX}
    extra = sorted(present - known)
    _require(not extra, f"artifact contains files the index does not describe: {extra}")
    forbidden = sorted(
        name for name in present if Path(name).suffix in (".cubin", ".fatbin", ".ptx", ".so")
    )
    _require(not forbidden, f"artifact contains device code: {forbidden}")

    documents: Dict[str, Dict[str, Any]] = {}
    shapes_by_manifest: Dict[str, Dict[str, List[int]]] = {}
    for name, (filename, version) in MANIFEST_SCHEMA.items():
        path = out_dir / filename
        _require(path.is_file(), f"missing manifest {filename}")
        document = json.loads(path.read_text(encoding="utf-8"))
        _require(
            document.get("schema_version") == version,
            f"{filename}: schema_version {document.get('schema_version')} != {version}",
        )
        for key in REQUIRED_MANIFEST_KEYS[name]:
            _require(key in document, f"{filename}: missing required field {key!r}")
        record = index.get("manifests", {}).get(name)
        _require(record is not None, f"index is missing manifest {name!r}")
        _require(record["file"] == filename, f"index manifest {name!r} file mismatch")
        digest = sha256_file(path)
        _require(
            digest == record["sha256"],
            f"{filename}: checksum mismatch (index {record['sha256']} != file {digest})",
        )
        _require(
            record["schema_version"] == version,
            f"index records schema {record['schema_version']} for {name}, expected {version}",
        )
        documents[name] = document
        shapes_by_manifest[name] = (
            _check_tensor_entries(name, document["tensors"], out_dir, indexed)
            if "tensors" in document
            else {}
        )

    # Kernel entries: fixture markers only, never device code.
    kernel_entries: List[Tuple[str, Dict[str, Any]]] = []
    for name, document in documents.items():
        if name in ("kinematics",):
            _walk_kernels(document.get("kernel"), f"{name}.kernel", kernel_entries)
        if name in ("ik", "trajopt", "rrt", "motion", "mapper"):
            _walk_kernels(document.get("kernels"), f"{name}.kernels", kernel_entries)
        if name == "mapper":
            _walk_kernels(document.get("pba"), "mapper.pba", kernel_entries)
        if name == "rollout":
            _walk_kernels(document.get("profiles"), "rollout.profiles", kernel_entries)
            _walk_kernels(
                document.get("forward_profiles"), "rollout.forward_profiles", kernel_entries
            )
    _require(kernel_entries, "no fixture kernel entries were found")
    for path, entry in kernel_entries:
        _require(
            "cubin" not in entry and "fatbin" not in entry and "ptx" not in entry,
            f"{path} carries device code; fixtures must have no cubins",
        )
        _require(
            entry.get("source") == "fixture_no_cubin",
            f"{path} must use the fixture_no_cubin source",
        )

    # Cross-manifest dimension consistency.
    kinematics = documents["kinematics"]
    num_dof = kinematics["num_dof"]
    _require(
        num_dof == (index.get("provenance") or {}).get("num_dof"),
        "provenance.num_dof disagrees with the kinematics manifest",
    )
    _require(
        len(kinematics["link_names"]) == kinematics["num_links"],
        "kinematics link_names length != num_links",
    )
    _require(
        len(kinematics["joint_names"]) == num_dof,
        "kinematics joint_names length != num_dof",
    )
    _require(
        len(kinematics["tool_frames"]) == kinematics["num_tool_frames"],
        "kinematics tool_frames length != num_tool_frames",
    )
    for name in ("ik", "trajopt", "rrt", "motion", "rollout"):
        _require(
            documents[name]["num_dof"] == num_dof,
            f"{name} num_dof {documents[name]['num_dof']} != kinematics num_dof {num_dof}",
        )
    for name in ("ik", "trajopt", "rrt"):
        _require(
            documents[name]["num_links"] == kinematics["num_links"],
            f"{name} num_links disagrees with kinematics",
        )
        _require(
            documents[name]["num_spheres"] == shapes_by_manifest[name]["link_spheres"][1],
            f"{name} num_spheres disagrees with its link_spheres tensor",
        )
    _require(
        shapes_by_manifest["ik"]["link_spheres"] == shapes_by_manifest["trajopt"]["link_spheres"],
        "IK and TrajOpt link_spheres shapes disagree",
    )
    _require(
        shapes_by_manifest["ik"]["self_collision_pairs"][0]
        == documents["ik"]["num_self_collision_pairs"]
        == documents["trajopt"]["num_self_collision_pairs"]
        == documents["rrt"]["num_self_collision_pairs"],
        "self-collision pair counts disagree across manifests",
    )
    _require(
        shapes_by_manifest["ik"]["link_sphere_map"][0]
        == documents["ik"]["num_spheres"],
        "link_sphere_map length != num_spheres",
    )
    _require(
        documents["ik"]["num_residuals"] == 6 * documents["ik"]["num_tool_frames"] + num_dof,
        "IK num_residuals != 6 * num_tool_frames + num_dof",
    )

    # Spline layout, shared by TrajOpt and motion.
    trajopt = documents["trajopt"]
    motion = documents["motion"]
    _require(
        trajopt["spline_layout"] == motion["spline_layout"],
        "TrajOpt and motion manifests disagree on spline_layout",
    )
    layout = trajopt["spline_layout"]
    expected_horizon = (layout["num_knots"] + layout["degree"] + 1) * layout["interpolation_steps"] + 1
    _require(
        layout["native_horizon"] == expected_horizon,
        f"spline native_horizon {layout['native_horizon']} != {expected_horizon}",
    )
    _require(
        layout["padding"] == layout["interpolation_steps"],
        "spline padding must equal interpolation_steps",
    )
    _require(
        layout["reference_intervals"]
        == layout["native_horizon"] - 2 * layout["padding"] - 1,
        "spline reference_intervals is inconsistent with native_horizon and padding",
    )
    _require(trajopt["trajectory_steps"] == layout["native_horizon"], "TrajOpt steps != native_horizon")
    _require(motion["num_knots"] == layout["num_knots"], "motion num_knots != spline num_knots")
    _require(motion["trajectory_steps"] == trajopt["trajectory_steps"], "motion steps != TrajOpt steps")
    _require(
        trajopt["minimum_interpolation_buffer_size"] <= trajopt["interpolation_buffer_size"],
        "interpolation buffer is below its minimum",
    )

    # Free-control count and basis self-consistency.
    free_knots = layout["num_knots"] - 1
    horizon = layout["native_horizon"]
    basis_shape = shapes_by_manifest["motion"]["basis_position"]
    _require(
        basis_shape == [horizon, free_knots],
        f"motion basis_position shape {basis_shape} != [{horizon}, {free_knots}]",
    )
    basis = np.fromfile(out_dir / motion["tensors"]["basis_position"]["file"], dtype="<f4").reshape(
        basis_shape
    )
    path_normal = np.fromfile(
        out_dir / motion["tensors"]["path_normal"]["file"], dtype="<f4"
    ).reshape(shapes_by_manifest["motion"]["path_normal"])
    recomputed = basis.T.astype(np.float64) @ basis.astype(np.float64)
    _require(
        np.max(np.abs(recomputed - path_normal.astype(np.float64))) <= 1e-4,
        "motion path_normal is inconsistent with basis_position",
    )
    fit = np.fromfile(out_dir / motion["tensors"]["fit_matrix"]["file"], dtype="<f4").reshape(
        shapes_by_manifest["motion"]["fit_matrix"]
    )
    _require(
        list(fit.shape) == [free_knots, horizon],
        f"motion fit_matrix shape {list(fit.shape)} != [{free_knots}, {horizon}]",
    )
    row_sums = basis.astype(np.float64).sum(axis=1)
    _require(
        float(np.max(row_sums)) <= 1.0 + 1e-4 and float(np.min(row_sums)) >= 0.0,
        "basis_position rows must be a convex partition of the spline support",
    )
    arc = np.fromfile(out_dir / motion["tensors"]["arc_progress"]["file"], dtype="<f4")
    padding = layout["padding"]
    _require(
        np.all(arc[:padding] == 0.0) and np.all(arc[horizon - padding :] == 1.0),
        "arc_progress endpoint padding is not stationary",
    )
    _require(
        np.all(np.diff(arc[padding - 1 : horizon - padding + 1]) >= 0.0),
        "arc_progress must increase monotonically over the executable interval",
    )

    # RRT / rollout geometry.
    rrt = documents["rrt"]
    _require(
        shapes_by_manifest["rrt"]["samples"]
        == [rrt["sample_buffer_size"], num_dof],
        "rrt samples shape disagrees with sample_buffer_size",
    )
    _require(
        shapes_by_manifest["rrt"]["shortcut_edge_lookup"]
        == [rrt["shortcut_path_capacity"] ** 2],
        "rrt shortcut lookup size != path_capacity**2",
    )
    _require(
        shapes_by_manifest["rrt"]["shortcut_pair_sources"][0] == rrt["shortcut_edge_capacity"],
        "rrt shortcut edge capacity disagrees with the pair table",
    )
    rollout = documents["rollout"]
    _require(
        rollout["level_link_indices"] == shapes_by_manifest["rollout"]["level_links"][0],
        "rollout level_link_indices disagrees with level_links",
    )
    _require(
        shapes_by_manifest["rollout"]["fixed_transforms"][0] == rollout["num_links"],
        "rollout fixed_transforms rows != reduced num_links",
    )
    _require(
        shapes_by_manifest["rollout"]["original_link_masses_com"][0]
        == rollout["num_original_links"],
        "rollout original_link_masses_com rows != num_original_links",
    )
    _require(
        shapes_by_manifest["rollout"]["link_map"][0] == rollout["num_links"],
        "rollout link_map length != num_links",
    )

    # MPC weights and layout.
    mpc = documents["mpc"]
    _require(len(mpc["weights"]) == 19, "MPC manifest must carry 19 weights")
    spans = {key: tuple(value) for key, value in mpc["layout"].items()}
    covered = [0] * 19
    for start, count in spans.values():
        for index_value in range(start, start + count):
            _require(index_value < 19, "MPC layout exceeds the weight table")
            covered[index_value] += 1
    _require(all(count == 1 for count in covered), "MPC layout does not cover every weight once")
    stored = np.fromfile(out_dir / "mpc_cost_weights.f32", dtype="<f4")
    _require(stored.size == 19, "mpc_cost_weights.f32 must hold 19 float32 values")
    _require(
        np.allclose(stored, np.asarray(mpc["weights"], dtype=np.float32)),
        "mpc_cost_weights.f32 disagrees with the manifest weights",
    )

    # Mapper tables.
    mapper = documents["mapper"]
    table = mapper["mc_tables"]["triangle_table"]
    shape = mapper["mc_tables"]["triangle_table_shape"]
    _require(
        len(table) == shape[0] * shape[1] == 256 * 16,
        "marching cubes triangle table is not [256, 16]",
    )

    return {
        "kind": "fixture",
        "robot": robot,
        "manifests": {name: version for name, (_, version) in MANIFEST_SCHEMA.items()},
        "tensor_count": len(indexed),
        "kernel_entries": len(kernel_entries),
        "cubins": 0,
        "out_dir": str(out_dir),
    }



def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot", default="franka", choices=SUPPORTED_ROBOTS)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="artifact directory (default: rust/fixtures/artifacts/<robot>)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate an existing fixture instead of writing one",
    )
    parser.add_argument("--joint-limit-expansion", type=float, default=0.0)
    parser.add_argument("--num-knots", type=int, default=DEFAULT_NUM_KNOTS)
    parser.add_argument("--max-ik-seeds", type=int, default=DEFAULT_MAX_IK_SEEDS)
    parser.add_argument("--ik-seed-samples", type=int, default=DEFAULT_IK_SEED_SAMPLES)
    parser.add_argument("--max-ik-goalset", type=int, default=DEFAULT_MAX_IK_GOALSET)
    parser.add_argument("--max-trajopt-seeds", type=int, default=DEFAULT_MAX_TRAJOPT_SEEDS)
    parser.add_argument(
        "--rrt-samples-per-iteration", type=int, default=DEFAULT_RRT_SAMPLES_PER_ITERATION
    )
    parser.add_argument("--rrt-max-iterations", type=int, default=DEFAULT_RRT_MAX_ITERATIONS)
    parser.add_argument(
        "--rrt-max-nodes-per-tree", type=int, default=DEFAULT_RRT_MAX_NODES_PER_TREE
    )
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = repo_path(f"rust/fixtures/artifacts/{args.robot}")
    if not math.isfinite(args.joint_limit_expansion) or args.joint_limit_expansion < 0.0:
        parser.error("--joint-limit-expansion must be finite and non-negative")
    if not 12 <= args.num_knots <= 1024:
        parser.error("--num-knots must be in [12, 1024]")
    if args.max_ik_seeds <= 0 or args.ik_seed_samples < args.max_ik_seeds:
        parser.error("--ik-seed-samples must be at least --max-ik-seeds")
    if args.max_trajopt_seeds <= 0:
        parser.error("--max-trajopt-seeds must be positive")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.check:
        try:
            report = check(args.robot, args.out)
        except CheckError as error:
            print(f"fixture check failed: {error}", file=sys.stderr)
            return 1
        except (json.JSONDecodeError, OSError) as error:
            print(f"fixture check failed: {error}", file=sys.stderr)
            return 1
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    try:
        index = generate(args.robot, args.out, args)
    except (ValueError, OSError) as error:
        print(f"fixture generation failed: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "kind": index["kind"],
                "robot": index["robot"],
                "out_dir": str(args.out),
                "manifests": index["schema_versions"],
                "tensors": len(index["tensors"]),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
