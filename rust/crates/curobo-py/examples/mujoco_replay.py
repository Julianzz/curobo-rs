# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///

"""Replay a curobo_py motion plan in MuJoCo and check tool-pose agreement."""

import argparse
import math
import struct
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import curobo_py
import mujoco
import mujoco.viewer
import numpy as np

TABLE_POSE = (0.35, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0)
TABLE_DIMS = (0.60, 0.60, 0.10)
BOX_POSE = (0.35, 0.00165, 0.03, 1.0, 0.0, 0.0, 0.0)
BOX_DIMS = (0.044, 0.044, 0.06)
STAGE_XYZ = {
    "approach": (0.35, 0.00165, 0.23),
    "grasp": (0.35, 0.00165, 0.14),
    "lift": (0.35, 0.00165, 0.23),
}
GRASP_ORIENTATION = (0.0, 0.0, 1.0, 0.0)
PIPER_HOME = (0.0, 0.9, -1.2, 0.0, 0.6, 0.0)
PATH_RADIUS = 0.003
PATH_COLORS = {
    "approach": "1 0.7 0 1",
    "grasp": "1 0.1 0.1 1",
    "lift": "0.1 0.8 0.2 1",
    "transfer": "0.2 0.5 1 1",
    "place": "1 0.2 1 1",
    "release": "0.8 0.8 0.8 1",
    "retreat": "0.1 0.8 0.8 1",
}


@dataclass(frozen=True)
class BoxSpec:
    """Describe one free box body in the generated MuJoCo scene."""

    name: str
    pose: tuple[float, ...]
    dims: tuple[float, ...]
    color: str = "0.85 0.55 0.2 1"
    density: float = 100.0


DEFAULT_BOX = BoxSpec("box", BOX_POSE, BOX_DIMS)
GRIPPER_JOINTS = ("joint7", "joint8")
GRIPPER_OPEN = 0.055
GRIPPER_CLOSED = 0.02
GRIPPER_KP = 100.0
GRIPPER_KV = 4.0
GRIPPER_FORCE = 5.0
GRASP_HOLD_STEPS = 5
GRASP_CLOSE_STEP = 0.002
GRASP_SQUEEZE = 0.004
MAX_JOINT_STEP = 0.02
LIFT_JOINT_STEP = 0.02
PAD_SIZE = (0.012, 0.028, 0.003)
SIM_SUBSTEPS = 80
SETTLE_STEPS = 300
# Pads are plates in each finger frame: local y runs along the jaw and local z
# is the jaw thickness. Three parallel capsules per finger form a contact band.
# Center z=0.001 puts the pad back about 0.3 mm from the finger STL inner face.
FINGER_PAD_LOCAL = {
    "link7": [(0.0, -0.025, 0.001)],
    "link8": [(0.0, 0.025, 0.001)],
}


def quaternion_multiply(left: Sequence[float], right: Sequence[float]) -> tuple[float, ...]:
    """Multiply two wxyz quaternions."""
    aw, ax, ay, az = left
    bw, bx, by, bz = right
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def axis_quat(axis: Sequence[float], angle: float) -> tuple[float, ...]:
    """Build a wxyz quaternion from an axis and angle."""
    x, y, z = axis
    norm = math.sqrt(x * x + y * y + z * z)
    if norm <= 0.0:
        raise ValueError("joint axis has zero length")
    scale = math.sin(angle * 0.5) / norm
    return (math.cos(angle * 0.5), x * scale, y * scale, z * scale)


def rpy_quat(roll: float, pitch: float, yaw: float) -> tuple[float, ...]:
    """Convert a URDF roll-pitch-yaw triple to a wxyz quaternion."""
    z = axis_quat((0.0, 0.0, 1.0), yaw)
    y = axis_quat((0.0, 1.0, 0.0), pitch)
    x = axis_quat((1.0, 0.0, 0.0), roll)
    return quaternion_multiply(quaternion_multiply(z, y), x)


def rotate_vector(quat: Sequence[float], vector: Sequence[float]) -> tuple[float, ...]:
    """Rotate a vector by a wxyz quaternion."""
    w, x, y, z = quat
    vx, vy, vz = vector
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + y * tz - z * ty,
        vy + w * ty + z * tx - x * tz,
        vz + w * tz + x * ty - y * tx,
    )


def format_values(values: Sequence[float]) -> str:
    """Format a numeric sequence for MJCF attributes."""
    return " ".join(f"{value:.12g}" for value in values)


def parse_origin(element: ET.Element) -> tuple[list[float], list[float]]:
    """Read xyz and rpy attributes from a URDF origin element."""
    if element is None:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    xyz = [float(value) for value in element.get("xyz", "0 0 0").split()]
    rpy = [float(value) for value in element.get("rpy", "0 0 0").split()]
    return xyz, rpy


def parse_urdf_joints(urdf_path: Path) -> list[dict[str, object]]:
    """Parse URDF joints into ordered joint descriptors."""
    root = ET.parse(urdf_path).getroot()
    joints = []
    for joint in root.findall("joint"):
        name = joint.get("name")
        joint_type = joint.get("type")
        parent = joint.find("parent")
        child = joint.find("child")
        axis = joint.find("axis")
        if not name or not joint_type or parent is None or child is None:
            raise ValueError("URDF joint is missing name, type, parent, or child")
        xyz, rpy = parse_origin(joint.find("origin"))
        axis_xyz = (
            [float(value) for value in axis.get("xyz", "0 0 1").split()]
            if axis is not None
            else [0.0, 0.0, 1.0]
        )
        limit = joint.find("limit")
        lower = (
            float(limit.get("lower", "-3.141592653589793"))
            if limit is not None
            else -3.141592653589793
        )
        upper = (
            float(limit.get("upper", "3.141592653589793"))
            if limit is not None
            else 3.141592653589793
        )
        joints.append(
            {
                "name": name,
                "type": joint_type,
                "parent": parent.get("link"),
                "child": child.get("link"),
                "xyz": xyz,
                "rpy": rpy,
                "axis": axis_xyz,
                "lower": lower,
                "upper": upper,
            }
        )
    return joints


def find_fixed_transform(
    joints: Sequence[dict[str, object]], start_link: str, end_link: str
) -> tuple[list[float], list[float]]:
    """Compose fixed joint origins from start_link to end_link."""
    by_parent: dict[str, dict[str, object]] = {}
    for joint in joints:
        if joint["type"] == "fixed" and joint["parent"] not in by_parent:
            by_parent[str(joint["parent"])] = joint
    position = [0.0, 0.0, 0.0]
    orientation = (1.0, 0.0, 0.0, 0.0)
    link = start_link
    while link != end_link:
        joint = by_parent.get(link)
        if joint is None:
            raise ValueError(f"no fixed joint path from {start_link} to {end_link}")
        local_position, local_rpy = joint["xyz"], joint["rpy"]
        local_orientation = rpy_quat(*local_rpy)
        rotated = rotate_vector(orientation, local_position)
        position = [position[i] + rotated[i] for i in range(3)]
        orientation = quaternion_multiply(orientation, local_orientation)
        link = str(joint["child"])
    return position, list(orientation)


def parse_link_visuals(urdf_path: Path) -> dict[str, tuple[Path, list[float], list[float]]]:
    """Map URDF links to a readable mesh and the origin of that mesh."""
    root = ET.parse(urdf_path).getroot()
    visuals: dict[str, tuple[Path, list[float], list[float]]] = {}
    for link in root.findall("link"):
        name = link.get("name")
        visual = link.find("visual")
        collision = link.find("collision")
        if not name or visual is None:
            continue
        geometry = visual.find("geometry")
        mesh = geometry.find("mesh") if geometry is not None else None
        if mesh is None or not mesh.get("filename"):
            continue
        visual_xyz, visual_rpy = parse_origin(visual.find("origin"))
        collision_xyz, collision_rpy = (
            parse_origin(collision.find("origin"))
            if collision is not None
            else (visual_xyz, visual_rpy)
        )
        collision_path = None
        if collision is not None:
            collision_mesh = collision.find("geometry/mesh")
            if collision_mesh is not None and collision_mesh.get("filename"):
                collision_path = urdf_path.parent / collision_mesh.get("filename")
        visual_path = urdf_path.parent / mesh.get("filename")
        fallback = visual_path.parent.parent / "collision" / f"{visual_path.stem}.obj"
        mesh_path = None
        xyz, rpy = visual_xyz, visual_rpy
        if visual_path.suffix.lower() in {".obj", ".stl"} and visual_path.is_file():
            mesh_path = visual_path.resolve()
        elif (
            collision_path is not None
            and collision_path.suffix.lower() in {".obj", ".stl"}
            and collision_path.is_file()
        ):
            mesh_path = collision_path.resolve()
            xyz, rpy = collision_xyz, collision_rpy
        elif fallback.is_file():
            mesh_path = fallback.resolve()
            xyz, rpy = collision_xyz, collision_rpy
        if mesh_path is None:
            raise ValueError(f"no OBJ/STL mesh for {name}: {visual_path}")
        visuals[name] = (mesh_path, xyz, rpy)
    return visuals


def build_mjcf(
    urdf_path: Path,
    joint_names: Sequence[str],
    tool_link: str,
    path_points: Sequence[tuple[str, Sequence[float]]] = (),
    target_point: Sequence[float] | None = None,
    start_point: Sequence[float] | None = None,
    boxes: Sequence[BoxSpec] | None = None,
    gripper_force: float = GRIPPER_FORCE,
    pad_size: Sequence[float] = PAD_SIZE,
    pad_shape: str = "box",
    pad_radius: float = 0.006,
    pad_half_length: float = 0.02,
    pad_center_offset: float = 0.0,
    finger_pad_local: dict[str, Sequence[Sequence[float]]] | None = None,
    pad_friction: str = "10 0.05 0.005",
    pad_solref: str = "0.002 1",
    pad_solimp: str = "0.99 0.999 0.001",
    box_friction: str = "10 0.05 0.005",
    table_friction: str = "0.5 0.05 0.005",
    arm_actuators: bool = False,
    arm_kp: float = 500.0,
    arm_kv: float = 50.0,
    arm_force: float = 500.0,
    gripper_kp: float = GRIPPER_KP,
    weld_boxes: Sequence[str] = (),
    collision_meshes: bool = False,
    collision_mesh_links: Sequence[str] | None = None,
) -> str:
    """Build a kinematic MJCF with meshes, boxes, a tool-path trace, and markers."""
    box_specs = tuple(boxes) if boxes is not None else (DEFAULT_BOX,)
    joints = parse_urdf_joints(urdf_path)
    visuals = parse_link_visuals(urdf_path)
    active = [joint for joint in joints if joint["name"] in joint_names]
    active_by_name = {str(joint["name"]): joint for joint in active}
    ordered = [active_by_name[name] for name in joint_names]
    by_parent = {str(joint["parent"]): joint for joint in ordered}
    start_link = str(ordered[0]["parent"])
    end_link = str(ordered[-1]["child"])
    tool_xyz, tool_quat = find_fixed_transform(joints, end_link, tool_link)
    gripper_joints = [
        joint
        for joint in joints
        if joint["type"] == "prismatic"
        and joint["parent"] == end_link
        and str(joint["child"]) in visuals
    ]

    link_names = [start_link] + [str(joint["child"]) for joint in ordered]
    mesh_files: list[Path] = []
    for name in link_names + [tool_link] + [str(joint["child"]) for joint in gripper_joints]:
        path = visuals[name][0] if name in visuals else None
        if path is not None and path not in mesh_files:
            mesh_files.append(path)
    mesh_names = [path.stem for path in mesh_files]
    if len(mesh_names) != len(set(mesh_names)):
        raise ValueError("duplicate mesh names in generated MJCF")

    lines = [
        '<mujoco model="curobo_replay">',
        '  <compiler angle="radian"/>',
        '  <option timestep="0.001" integrator="implicitfast" noslip_iterations="20"/>',
        "  <asset>",
    ]
    for name, path in zip(mesh_names, mesh_files):
        lines.append(f'    <mesh name="{name}" file="{path}"/>')
    lines.extend(
        [
            "  </asset>",
            "  <worldbody>",
            '    <geom name="table" type="box" pos="0.35 0 -0.05" '
            'size="0.3 0.3 0.05" rgba="0.65 0.65 0.65 1" '
            f'friction="{table_friction}" solref="0.002 1" '
            'solimp="0.99 0.999 0.001" contype="1" conaffinity="1"/>',
        ]
    )
    for box in box_specs:
        half_size = [value * 0.5 for value in box.dims]
        lines.extend(
            [
                f'    <body name="{box.name}_body" '
                f'pos="{format_values(box.pose[:3])}" '
                f'quat="{format_values(box.pose[3:])}">',
                f'      <freejoint name="{box.name}_free"/>',
                f'      <geom name="{box.name}" type="box" pos="0 0 0" '
                f'size="{format_values(half_size)}" rgba="{box.color}" '
                f'density="{box.density}" friction="{box_friction}" '
                'solref="0.002 1" solimp="0.99 0.999 0.001" '
                'contype="1" conaffinity="1"/>',
                "    </body>",
            ]
        )
    for index, ((_, start), (stage, end)) in enumerate(zip(path_points[:-1], path_points[1:])):
        if math.dist(start, end) < 1e-6:
            continue
        lines.append(
            f'    <geom name="grasp_path_{index}" type="capsule" '
            f'fromto="{format_values([*start, *end])}" '
            f'size="{PATH_RADIUS}" rgba="{PATH_COLORS.get(stage, "1 1 1 1")}" '
            'contype="0" conaffinity="0"/>'
        )
    grasp_points = [point for stage, point in path_points if stage == "grasp"]
    if target_point is not None and grasp_points:
        lines.append(
            f'    <geom name="grasp_connector" type="capsule" '
            f'fromto="{format_values([*grasp_points[-1], *target_point])}" '
            'size="0.002" rgba="1 0.1 0.8 0.45" contype="0" conaffinity="0"/>'
        )
    if target_point is not None:
        lines.append(
            f'    <geom name="grasp_target" type="sphere" '
            f'pos="{format_values(target_point)}" size="0.014" '
            'rgba="1 0.1 0.8 0.8" contype="0" conaffinity="0"/>'
        )
    if start_point is not None:
        lines.append(
            f'    <geom name="trajectory_start" type="sphere" '
            f'pos="{format_values(start_point)}" size="0.011" '
            'rgba="0 0.85 1 0.85" contype="0" conaffinity="0"/>'
        )

    indent = "    "
    body_name = start_link
    lines.append(f'{indent}<body name="{body_name}" pos="0 0 0">')
    if body_name in visuals:
        path, xyz, rpy = visuals[body_name]
        lines.append(
            f'{indent}  <geom name="{body_name}_visual" type="mesh" '
            f'mesh="{path.stem}" pos="{format_values(xyz)}" '
            f'quat="{format_values(rpy_quat(*rpy))}" density="1000" '
            'contype="0" conaffinity="0"/>'
        )
        if collision_meshes and (
            collision_mesh_links is None or body_name in collision_mesh_links
        ):
            lines.append(
                f'{indent}  <geom name="{body_name}_collision" type="mesh" '
                f'mesh="{path.stem}" pos="{format_values(xyz)}" '
                f'quat="{format_values(rpy_quat(*rpy))}" density="0" '
                'friction="1.0 0.05 0.005" condim="3" solref="0.004 1" '
                'solimp="0.9 0.95 0.001" contype="1" conaffinity="1"/>'
            )
    indent += "  "
    while body_name in by_parent:
        joint = by_parent[body_name]
        child = str(joint["child"])
        quat = rpy_quat(*joint["rpy"])
        lines.append(
            f'{indent}<body name="{child}" pos="{format_values(joint["xyz"])}" '
            f'quat="{format_values(quat)}">'
        )
        lines.append(
            f'{indent}  <joint name="{joint["name"]}" type="hinge" '
            f'axis="{format_values(joint["axis"])}" '
            f'range="{joint["lower"]:.12g} {joint["upper"]:.12g}" limited="true"/>'
        )
        if child in visuals:
            path, xyz, rpy = visuals[child]
            lines.append(
                f'{indent}  <geom name="{child}_visual" type="mesh" '
                f'mesh="{path.stem}" pos="{format_values(xyz)}" '
                f'quat="{format_values(rpy_quat(*rpy))}" density="1000" '
                'contype="0" conaffinity="0"/>'
            )
            if collision_meshes and (
                collision_mesh_links is None or child in collision_mesh_links
            ):
                lines.append(
                    f'{indent}  <geom name="{child}_collision" type="mesh" '
                    f'mesh="{path.stem}" pos="{format_values(xyz)}" '
                    f'quat="{format_values(rpy_quat(*rpy))}" density="0" '
                    'friction="1.0 0.05 0.005" condim="3" solref="0.004 1" '
                    'solimp="0.9 0.95 0.001" contype="1" conaffinity="1"/>'
                )
        if child == end_link:
            lines.append(
                f'{indent}  <site name="{tool_link}" pos="{format_values(tool_xyz)}" '
                f'quat="{format_values(tool_quat)}" size="0.001"/>'
            )
            if tool_link in visuals and tool_link != child:
                path, xyz, rpy = visuals[tool_link]
                lines.append(
                    f'{indent}  <geom name="{tool_link}_visual" type="mesh" '
                    f'mesh="{path.stem}" pos="{format_values(tool_xyz)}" '
                    f'quat="{format_values(tool_quat)}" density="1000" '
                    'contype="0" conaffinity="0"/>'
                )
                if collision_meshes and (
                    collision_mesh_links is None or tool_link in collision_mesh_links
                ):
                    lines.append(
                        f'{indent}  <geom name="{tool_link}_collision" type="mesh" '
                        f'mesh="{path.stem}" pos="{format_values(tool_xyz)}" '
                        f'quat="{format_values(tool_quat)}" density="0" '
                        'friction="1.0 0.05 0.005" condim="3" solref="0.004 1" '
                        'solimp="0.9 0.95 0.001" contype="1" conaffinity="1"/>'
                    )
            for gripper in gripper_joints:
                finger = str(gripper["child"])
                path, xyz, rpy = visuals[finger]
                lines.append(
                    f'{indent}  <body name="{finger}" '
                    f'pos="{format_values(gripper["xyz"])}" '
                    f'quat="{format_values(rpy_quat(*gripper["rpy"]))}">'
                )
                lines.append(
                    f'{indent}    <joint name="{gripper["name"]}" type="slide" '
                    f'axis="{format_values(gripper["axis"])}" '
                    f'range="{gripper["lower"]:.12g} '
                    f'{max(float(gripper["upper"]), GRIPPER_OPEN):.12g}" '
                    'limited="true"/>'
                )
                visual_quat = rpy_quat(*rpy)
                lines.append(
                    f'{indent}    <geom name="{finger}_visual" type="mesh" '
                    f'mesh="{path.stem}" pos="{format_values(xyz)}" '
                    f'quat="{format_values(visual_quat)}" density="1000" '
                    'contype="0" conaffinity="0"/>'
                )
                if collision_meshes and (
                    collision_mesh_links is None or finger in collision_mesh_links
                ):
                    lines.append(
                        f'{indent}    <geom name="{finger}_collision" type="mesh" '
                        f'mesh="{path.stem}" pos="{format_values(xyz)}" '
                        f'quat="{format_values(visual_quat)}" density="0" '
                        'friction="1.0 0.05 0.005" condim="3" solref="0.004 1" '
                        'solimp="0.9 0.95 0.001" contype="1" conaffinity="1"/>'
                    )
                pad_local = (
                    finger_pad_local[finger]
                    if finger_pad_local is not None
                    else FINGER_PAD_LOCAL[finger]
                )
                for pad_index, local in enumerate(pad_local):
                    if pad_shape == "capsule":
                        x, y, z = local
                        center_z = z + pad_radius + pad_center_offset
                        start = [x, y - pad_half_length, center_z]
                        end = [x, y + pad_half_length, center_z]
                        lines.append(
                            f'{indent}    <geom name="{finger}_pad_{pad_index}" '
                            'type="capsule" '
                            f'fromto="{format_values([*start, *end])}" '
                            f'size="{pad_radius}" '
                            'rgba="0.12 0.12 0.12 1" density="0" '
                            f'friction="{pad_friction}" condim="3" '
                            f'solref="{pad_solref}" solimp="{pad_solimp}" '
                            'contype="1" conaffinity="1"/>'
                        )
                    else:
                        lines.append(
                            f'{indent}    <geom name="{finger}_pad_{pad_index}" '
                            'type="box" '
                            f'pos="{format_values(local)}" '
                            f'size="{format_values(pad_size)}" '
                            'rgba="0.12 0.12 0.12 1" density="0" '
                            f'friction="{pad_friction}" condim="3" '
                            f'solref="{pad_solref}" solimp="{pad_solimp}" '
                            'contype="1" conaffinity="1"/>'
                        )
                lines.append(f"{indent}  </body>")
        indent += "  "
        body_name = child
    while indent != "    ":
        lines.append(f"{indent}</body>")
        indent = indent[:-2]
    lines.extend(
        [
            "  </worldbody>",
        ]
    )
    if collision_meshes:
        lines.append("  <contact>")
        for joint in ordered:
            lines.append(f'    <exclude body1="{joint["parent"]}" body2="{joint["child"]}"/>')
        for gripper in gripper_joints:
            lines.append(f'    <exclude body1="{end_link}" body2="{gripper["child"]}"/>')
        if "link7" in visuals and "link8" in visuals:
            lines.append('    <exclude body1="link7" body2="link8"/>')
        lines.append("  </contact>")
    lines.extend(
        [
            "  <actuator>",
            f'    <position name="joint7_ctrl" joint="joint7" kp="{gripper_kp}" '
            f'kv="{GRIPPER_KV}" forcerange="-{gripper_force} {gripper_force}" '
            f'ctrlrange="0 {GRIPPER_OPEN}" ctrllimited="true"/>',
            f'    <position name="joint8_ctrl" joint="joint8" kp="{gripper_kp}" '
            f'kv="{GRIPPER_KV}" forcerange="-{gripper_force} {gripper_force}" '
            f'ctrlrange="0 {GRIPPER_OPEN}" ctrllimited="true"/>',
            "  </actuator>",
        ]
    )
    if arm_actuators:
        lines.pop()
        for joint in ordered:
            name = str(joint["name"])
            lines.append(
                f'    <position name="{name}_ctrl" joint="{name}" '
                f'kp="{arm_kp}" kv="{arm_kv}" '
                f'forcerange="-{arm_force} {arm_force}" '
                f'ctrlrange="{joint["lower"]:.12g} {joint["upper"]:.12g}" '
                'ctrllimited="true"/>'
            )
        lines.append("  </actuator>")
    if weld_boxes:
        lines.append("  <equality>")
        for box_name in weld_boxes:
            lines.append(
                f'    <weld name="grasp_weld_{box_name}" body1="{tool_link}" '
                f'body2="{box_name}_body" active="false" '
                'solref="0.0001 1" solimp="0.999 0.999 0.001"/>'
            )
        lines.append("  </equality>")
    lines.append("</mujoco>")
    return "\n".join(lines)


def site_quaternion(site: mujoco.MjData.site) -> list[float]:
    """Convert a MuJoCo site orientation matrix to a wxyz quaternion."""
    quat = np.zeros((4, 1), dtype=np.float64)
    matrix = np.asarray(site.xmat, dtype=np.float64).reshape(9, 1)
    mujoco.mju_mat2Quat(quat, matrix)
    return quat.reshape(4).tolist()


def load_start(joint_state_path: Path, joint_count: int) -> list[float]:
    """Load little-endian f32 joint positions from the fixture artifact."""
    payload = joint_state_path.read_bytes()
    if len(payload) != joint_count * 4:
        raise ValueError(f"joint state expected {joint_count * 4} bytes, got {len(payload)}")
    return list(struct.unpack(f"<{joint_count}f", payload))


def grasp_contact(model: mujoco.MjModel, data: mujoco.MjData, box_name: str = "box") -> bool:
    """Return True when both finger pads contact the named box."""
    left = False
    right = False
    for contact in data.contact[: data.ncon]:
        first = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)) or ""
        second = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)) or ""
        names = first + " " + second
        left = left or ("link7_pad" in names and box_name in names)
        right = right or ("link8_pad" in names and box_name in names)
    return left and right


def step_prescribed(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm_joints: Sequence[object],
    gripper_actuators: Sequence[int],
    arm_values: Sequence[float],
    gripper_value: float,
    next_arm_values: Sequence[float],
    substeps: int,
) -> None:
    """Advance the simulation while the arm tracks planned waypoints."""
    step_time = model.opt.timestep * substeps
    for substep in range(substeps):
        alpha = (substep + 1) / substeps
        for joint, value, next_value in zip(arm_joints, arm_values, next_arm_values):
            joint.qpos = value + (next_value - value) * alpha
            joint.qvel[0] = (next_value - value) / step_time
        for actuator_id in gripper_actuators:
            data.ctrl[actuator_id] = gripper_value
        mujoco.mj_step(model, data)


def interpolate_joints(
    start: Sequence[float], end: Sequence[float], step_limit: float
) -> list[list[float]]:
    """Split one joint-space jump into rows no larger than the step limit."""
    gap = max(abs(a - b) for a, b in zip(start, end))
    subdivisions = max(1, math.ceil(gap / step_limit))
    return [
        [a + (b - a) * (step / subdivisions) for a, b in zip(start, end)]
        for step in range(1, subdivisions + 1)
    ]


def densify_segment(
    from_joints: Sequence[float],
    to_joints: Sequence[float],
    positions: Sequence[float],
    joint_count: int,
    step_limit: float,
) -> list[list[float]]:
    """Densify a joint-major planner result and append the exact goal row."""
    if len(positions) % joint_count != 0:
        raise ValueError("planner positions are not joint-major")
    rows: list[list[float]] = []
    previous = list(from_joints)
    for index in range(len(positions) // joint_count):
        row = list(positions[index * joint_count : (index + 1) * joint_count])
        rows.extend(interpolate_joints(previous, row, step_limit))
        previous = row
    rows.extend(interpolate_joints(previous, to_joints, step_limit))
    return rows


def replay(args: argparse.Namespace) -> int:
    """Plan with curobo_py and replay the plan in MuJoCo."""
    repo = Path(__file__).resolve().parents[4]
    piper_assets = repo.parent / "RoboTwin" / "assets" / "embodiments" / "piper"
    robot_yaml = args.robot_yaml or Path(__file__).resolve().parent / "piper_fingers.yml"
    assets_root = args.assets_root or piper_assets
    urdf_path = args.urdf or piper_assets / "urdf" / "piper_description.urdf"

    robot = curobo_py.Robot(str(robot_yaml), str(assets_root))
    joint_names = robot.joint_names
    tool_frame = args.tool_frame or robot.tool_frames[0]
    start = (
        load_start(args.joint_state, len(joint_names))
        if args.joint_state is not None
        else list(PIPER_HOME)
    )
    if len(start) != len(joint_names):
        raise ValueError(f"start has {len(start)} joints, robot has {len(joint_names)}")
    orientation = GRASP_ORIENTATION

    scene = curobo_py.Scene()
    scene.add_cuboid("table", TABLE_POSE, TABLE_DIMS)
    scene.add_cuboid("box", BOX_POSE, BOX_DIMS)
    scene_free = curobo_py.Scene()
    scene_free.add_cuboid("table", TABLE_POSE, TABLE_DIMS)
    robot.update_scene(scene)

    joint_waypoints = [("home", start)]
    seed = start
    for name, xyz in STAGE_XYZ.items():
        target = [*xyz, *orientation]
        solution = robot.solve_ik(tool_frame, target, seed=seed)
        if not solution.success:
            raise RuntimeError(
                f"IK failed at {name}: position={solution.position_error:.6g} "
                f"rotation={solution.rotation_error:.6g}"
            )
        if solution.joint_names != joint_names:
            raise RuntimeError(f"IK joint names differ from robot at {name}")
        if max(abs(value) for value in solution.positions) > 1e6:
            raise RuntimeError(f"IK returned a non-finite-like solution at {name}")
        seed = solution.positions
        joint_waypoints.append((name, seed))

    planner = curobo_py.Planner(robot, scene)
    stage_rows: list[tuple[str, list[float]]] = [("home", start)]
    stage_steps: list[str] = []
    for (from_name, from_joints), (to_name, to_joints) in zip(
        joint_waypoints[:-1], joint_waypoints[1:]
    ):
        if to_name == "grasp":
            planner.update_scene(scene_free)
        plan = planner.plan_cspace(from_joints, to_joints)
        if not plan.success:
            raise RuntimeError(f"cspace planning failed {from_name} -> {to_name}: {plan.status}")
        if plan.joint_names != joint_names:
            raise RuntimeError(f"planner joint names differ from robot {from_name} -> {to_name}")
        if len(plan.positions) % len(joint_names) != 0:
            raise RuntimeError(f"planner positions are not joint-major {from_name} -> {to_name}")
        steps = len(plan.positions) // len(joint_names)
        stage_steps.append(f"{from_name}->{to_name}:{steps}")
        step_limit = LIFT_JOINT_STEP if to_name == "lift" else MAX_JOINT_STEP
        for row in densify_segment(
            from_joints, to_joints, plan.positions, len(joint_names), step_limit
        ):
            stage_rows.append((to_name, row))

    lift_index = next(index for index, (stage, _) in enumerate(stage_rows) if stage == "lift")
    grasp_row = stage_rows[lift_index - 1][1]
    hold_rows = [("hold", grasp_row) for _ in range(GRASP_HOLD_STEPS)]
    stage_rows[lift_index:lift_index] = hold_rows

    rows = [row for _, row in stage_rows]
    tool_poses = [robot.forward(row)[tool_frame] for row in rows]
    path_points = [(stage, pose[:3]) for (stage, _), pose in zip(stage_rows, tool_poses)]
    target_point = (
        BOX_POSE[0],
        BOX_POSE[1],
        BOX_POSE[2] + BOX_DIMS[2] / 2.0,
    )
    start_point = tool_poses[0][:3]
    xml = build_mjcf(
        urdf_path,
        joint_names,
        tool_frame,
        path_points,
        target_point,
        start_point,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco_joints = []
    for name in joint_names:
        try:
            mujoco_joints.append(data.joint(name))
        except Exception as error:
            raise RuntimeError(f"MuJoCo model is missing joint {name}") from error
    site = data.site(tool_frame)
    gripper_mj = []
    for name in GRIPPER_JOINTS:
        try:
            gripper_mj.append(data.joint(name))
        except Exception as error:
            raise RuntimeError(f"MuJoCo model is missing gripper joint {name}") from error
    box_joint = data.joint("box_free")
    box_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "box_free")
    box_dof = model.jnt_dofadr[box_joint_id]
    model.dof_damping[box_dof : box_dof + 6] = 0.1
    box_home = [BOX_POSE[0], BOX_POSE[1], BOX_POSE[2], 1.0, 0.0, 0.0, 0.0]
    actuator_ids = []
    for name in ("joint7_ctrl", "joint8_ctrl"):
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if actuator_id < 0:
            raise RuntimeError(f"MuJoCo model is missing actuator {name}")
        actuator_ids.append(actuator_id)

    def reset_sim() -> None:
        """Reset the arm, gripper, and box to the start state and settle."""
        for joint, value in zip(mujoco_joints, start):
            joint.qpos = float(value)
            joint.qvel[0] = 0.0
        for joint in gripper_mj:
            joint.qpos = GRIPPER_OPEN
            joint.qvel[0] = 0.0
        box_joint.qpos[:7] = box_home
        box_joint.qvel[:6] = 0.0
        for actuator_id in actuator_ids:
            data.ctrl[actuator_id] = GRIPPER_OPEN
        mujoco.mj_forward(model, data)
        for _ in range(SETTLE_STEPS):
            for joint, value in zip(mujoco_joints, start):
                joint.qpos = float(value)
            for actuator_id in actuator_ids:
                data.ctrl[actuator_id] = GRIPPER_OPEN
            mujoco.mj_step(model, data)

    max_position_error = 0.0
    min_quaternion_dot = 1.0
    for index, row in enumerate(rows):
        for joint, value in zip(mujoco_joints, row):
            joint.qpos = float(value)
        mujoco.mj_forward(model, data)
        expected = tool_poses[index]
        position_error = math.dist(site.xpos.tolist(), expected[:3])
        actual_quat = site_quaternion(site)
        quaternion_dot = abs(sum(a * b for a, b in zip(actual_quat, expected[3:])))
        max_position_error = max(max_position_error, position_error)
        min_quaternion_dot = min(min_quaternion_dot, quaternion_dot)

    row_stages = [stage for stage, _ in stage_rows]
    first_lift_index = row_stages.index("lift")
    reset_sim()
    grip_target = GRIPPER_OPEN
    contact_latched = False
    first_contact_step = None
    max_box_z_before_contact = 0.0
    for index, row in enumerate(rows):
        next_index = min(index + 1, len(rows) - 1)
        step_prescribed(
            model,
            data,
            mujoco_joints,
            actuator_ids,
            row,
            grip_target,
            rows[next_index],
            SIM_SUBSTEPS,
        )
        contact = grasp_contact(model, data)
        contact_latched = contact_latched or contact
        box_z = float(box_joint.qpos[2])
        if first_contact_step is None:
            max_box_z_before_contact = max(max_box_z_before_contact, box_z)
            if contact:
                first_contact_step = index
        if row_stages[index] in ("grasp", "hold") and index < first_lift_index:
            if contact_latched:
                finger_qpos = 0.5 * (float(gripper_mj[0].qpos[0]) + float(gripper_mj[1].qpos[0]))
                grip_target = max(GRIPPER_CLOSED, finger_qpos - GRASP_SQUEEZE)
            else:
                grip_target = max(GRIPPER_CLOSED, grip_target - GRASP_CLOSE_STEP)

    final_expected = robot.forward(rows[-1])[tool_frame]
    stage_errors = []
    for name, xyz in STAGE_XYZ.items():
        joints = dict(joint_waypoints)[name]
        pose = robot.forward(joints)[tool_frame]
        stage_errors.append(f"{name}={math.dist(pose[:3], xyz):.6g}m")
    box_lifted = float(box_joint.qpos[2]) > BOX_POSE[2] + 0.04
    contact_before_lift = first_contact_step is not None and first_contact_step < first_lift_index
    box_stayed_down = max_box_z_before_contact <= BOX_POSE[2] + 0.005
    passed = (
        max_position_error <= args.position_tolerance
        and min_quaternion_dot >= args.quaternion_tolerance
        and box_lifted
        and contact_before_lift
        and box_stayed_down
    )
    print(f"curobo_py: {len(joint_names)} joints, tool={tool_frame}")
    print(f"gripper: {len(gripper_mj)} joints, open={GRIPPER_OPEN}, closed={GRIPPER_CLOSED}")
    print(f"stages: {' '.join(stage_steps)}")
    print(f"path_segments={max(len(path_points) - 1, 0)}")
    print(f"waypoints={len(rows)}")
    print(f"start_point={[round(value, 6) for value in start_point]}")
    print(f"grasp_target={[round(value, 6) for value in target_point]}")
    print(f"grasp_wrist={[round(value, 6) for value in STAGE_XYZ['grasp']]}")
    print(f"lift_height_m={STAGE_XYZ['lift'][2] - STAGE_XYZ['grasp'][2]:.6g}")
    print(f"box_final={[round(float(value), 6) for value in box_joint.qpos[:3]]}")
    print(f"box_lifted={box_lifted}")
    print(f"contact_step={first_contact_step}")
    print(f"first_lift_step={first_lift_index}")
    print(f"box_z_before_contact={max_box_z_before_contact:.6g}")
    print(f"stage_ik_error: {' '.join(stage_errors)}")
    print(f"mujoco: joints={len(mujoco_joints)}, timestep={model.opt.timestep}")
    print(f"max_position_error_m={max_position_error:.9g}")
    print(f"min_abs_quaternion_dot={min_quaternion_dot:.9g}")
    print(f"final_tool_xyz={[round(value, 9) for value in site.xpos.tolist()]}")
    print(f"expected_tool_xyz={[round(value, 9) for value in final_expected[:3]]}")
    print("PASS" if passed else "FAIL")
    if not passed:
        return 1
    if not args.viewer:
        return 0

    reset_sim()
    grip_target = GRIPPER_OPEN
    contact_latched = False
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.35, 0.00165, 0.12]
        viewer.cam.distance = 0.9
        viewer.cam.azimuth = 45
        viewer.cam.elevation = -15
        print("viewer opened; close the MuJoCo window to exit")
        index = 0
        while viewer.is_running():
            row = rows[index]
            next_index = (index + 1) % len(rows)
            step_prescribed(
                model,
                data,
                mujoco_joints,
                actuator_ids,
                row,
                grip_target,
                rows[next_index],
                SIM_SUBSTEPS,
            )
            contact = grasp_contact(model, data)
            contact_latched = contact_latched or contact
            if row_stages[index] in ("grasp", "hold") and index < first_lift_index:
                if contact_latched:
                    finger_qpos = 0.5 * (
                        float(gripper_mj[0].qpos[0]) + float(gripper_mj[1].qpos[0])
                    )
                    grip_target = max(GRIPPER_CLOSED, finger_qpos - GRASP_SQUEEZE)
                else:
                    grip_target = max(GRIPPER_CLOSED, grip_target - GRASP_CLOSE_STEP)
            viewer.sync()
            index = next_index
            if index == 0:
                reset_sim()
                grip_target = GRIPPER_OPEN
                contact_latched = False
            time.sleep(args.viewer_delay)
    return 0


def main() -> int:
    """Parse command line arguments and run the replay example."""
    parser = argparse.ArgumentParser(description="Replay a curobo_py plan in MuJoCo")
    parser.add_argument("--robot-yaml", type=Path)
    parser.add_argument("--assets-root", type=Path)
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--joint-state", type=Path)
    parser.add_argument("--tool-frame")
    parser.add_argument("--position-tolerance", type=float, default=1e-4)
    parser.add_argument("--quaternion-tolerance", type=float, default=0.9999)
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="open the MuJoCo view and replay the trajectory until the window closes",
    )
    parser.add_argument("--viewer-delay", type=float, default=0.02)
    return replay(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
