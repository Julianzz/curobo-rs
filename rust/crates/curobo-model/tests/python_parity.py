# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Emit the canonical configuration dump from PyYAML and yourdfpy.

The Rust test `config_all` compares this dump with the one built by the
`curobo-model` parsers. Run from the repository root:

    python rust/crates/curobo-model/tests/python_parity.py \
        rust/crates/curobo-model/tests/expected/config_dump.json
"""

from __future__ import annotations

import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np
import yaml
import yourdfpy
from yaml import SafeLoader as Loader

Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        """^(?:
    [-+]?(?:[0-9][0-9_]*)\\.[0-9_]*(?:[eE][-+]?[0-9]+)?
    |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
    |\\.[0-9_]+(?:[eE][-+][0-9]+)?
    |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\\.[0-9_]*
    |[-+]?\\.(?:inf|Inf|INF)
    |\\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)

ASSETS = Path("curobo/content/assets")
ROBOT_CONFIGS = Path("curobo/content/configs/robot")
TASK_CONFIGS = Path("curobo/content/configs/task")

ROBOTS = [
    ("franka", "franka.yml"),
    ("ur10e", "ur10e.yml"),
    ("dual_ur10e", "dual_ur10e.yml"),
    ("unitree_g1", "unitree_g1.yml"),
    ("unitree_g1_29dof", "unitree_g1_29dof.yml"),
    ("simple_mimic_robot", "simple_mimic_robot.yml"),
]

KINEMATICS_KEYS = [
    "format_version",
    "grasp_contact_link_names",
    "asset_root_path",
    "base_link",
    "collision_link_names",
    "collision_sphere_buffer",
    "collision_spheres",
    "cspace",
    "tool_frames",
    "extra_collision_spheres",
    "extra_links",
    "lock_joints",
    "mesh_link_names",
    "self_collision_buffer",
    "self_collision_ignore",
    "urdf_path",
    "use_global_cumul",
    "add_object_link",
    "external_asset_path",
    "external_robot_configs_path",
    "load_meshes",
    "use_external_assets",
    "load_tool_frames_with_mesh",
]

CSPACE_KEYS = [
    "joint_names",
    "default_joint_position",
    "null_space_weight",
    "cspace_distance_weight",
    "null_space_maximum_distance",
    "max_acceleration",
    "max_jerk",
    "velocity_scale",
    "acceleration_scale",
    "jerk_scale",
    "position_limit_clip",
]

EXTRA_LINK_KEYS = [
    "link_name",
    "joint_name",
    "joint_type",
    "parent_link_name",
    "child_link_name",
    "fixed_transform",
    "joint_limits",
    "joint_velocity_limits",
    "mimic_joint_name",
]


def f32_text(value: float) -> str:
    return format(float(np.float32(value)), ".12f")


def f32_text4(value: float) -> str:
    text = format(float(np.float32(value)), ".4f")
    return "0.0000" if text == "-0.0000" else text


def normalize(value, precision=12):
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        text = format(float(np.float32(value)), f".{precision}f")
        return ("0." + "0" * precision) if text.startswith("-") and float(text) == 0.0 else text
    if isinstance(value, dict):
        return {key: normalize(item, precision) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize(item, precision) for item in value]
    raise TypeError(f"unsupported value {value!r}")


def load_yaml(path: Path):
    with path.open() as handle:
        return yaml.load(handle, Loader=Loader)


def load_urdf(relative: str):
    return yourdfpy.URDF.load(
        str(ASSETS / relative), load_meshes=False, build_scene_graph=True
    )


def joint_limits(joint):
    kind = joint.type
    if kind == "fixed":
        return None
    if kind != "continuous":
        limit = joint.limit
        return {
            "lower": float(limit.lower),
            "upper": float(limit.upper),
            "velocity": float(limit.velocity) if limit.velocity is not None else 100.0,
            "effort": float(limit.effort) if limit.effort is not None else 100.0,
        }
    limit = joint.limit
    return {
        "lower": -3.14 * 2,
        "upper": 3.14 * 2,
        "velocity": 100.0 if limit is None or limit.velocity is None else float(limit.velocity),
        "effort": 100.0 if limit is None or limit.effort is None else float(limit.effort),
    }


def curobo_joint_type(joint):
    if joint.type == "fixed":
        return "FIXED", None
    axis = [0.0, 0.0, 0.0]
    for index in range(3):
        axis[index] = float(joint.axis[index]) if joint.axis is not None else (1.0 if index == 0 else 0.0)
    positive = [abs(component) for component in axis]
    negative = any(component == -1.0 for component in axis)
    if positive == [1.0, 0.0, 0.0]:
        base = "X_ROT" if joint.type in ("revolute", "continuous") else "X_PRISM"
    elif positive == [0.0, 1.0, 0.0]:
        base = "Y_ROT" if joint.type in ("revolute", "continuous") else "Y_PRISM"
    elif positive == [0.0, 0.0, 1.0]:
        base = "Z_ROT" if joint.type in ("revolute", "continuous") else "Z_PRISM"
    else:
        raise ValueError(f"unsupported axis for {joint.name}: {axis}")
    if negative:
        base += "_NEG"
    return base, positive


def urdf_dump(urdf):
    joints = []
    for name, joint in urdf.joint_map.items():
        kind, axis = curobo_joint_type(joint)
        origin = joint.origin if joint.origin is not None else np.eye(4)
        joints.append(
            {
                "name": name,
                "type": joint.type,
                "curobo_type": kind,
                "parent": joint.parent,
                "child": joint.child,
                "origin": normalize(origin.tolist(), 4),
                "axis": normalize(axis, 4) if axis is not None else None,
                "limits": normalize(joint_limits(joint), 4),
                "mimic": None
                if joint.mimic is None
                else {
                    "joint": joint.mimic.joint,
                    "multiplier": f32_text4(joint.mimic.multiplier),
                    "offset": f32_text4(joint.mimic.offset),
                },
            }
        )
    actuated = [
        name
        for name, joint in urdf.joint_map.items()
        if joint.type != "fixed" and joint.mimic is None
    ]
    mimic = {
        name: joint.mimic.joint
        for name, joint in urdf.joint_map.items()
        if joint.mimic is not None
    }
    return {
        "root_link": urdf.base_link,
        "link_names": list(urdf.link_map.keys()),
        "joints": joints,
        "actuated_joint_names": actuated,
        "mimic_joint_map": mimic,
    }


def fnum(value):
    return None if value is None else f32_text(value)


def flist(values):
    return None if values is None else [f32_text(value) for value in values]


def fmap(entries):
    if entries is None:
        return None
    return {key: f32_text(value) for key, value in entries.items()}


def fscalar_or_vec(value):
    if value is None:
        return None
    if isinstance(value, list):
        return flist(value)
    return f32_text(value)


def spheres_dump(spheres):
    if spheres is None:
        return None
    return {
        link: [
            {"center": flist(sphere["center"]), "radius": f32_text(sphere["radius"])}
            for sphere in link_spheres
        ]
        for link, link_spheres in spheres.items()
    }


def extra_link_dump(entries):
    result = {}
    for key, value in entries.items():
        value = value or {}
        result[key] = {
            "link_name": value.get("link_name", key),
            "joint_name": value.get("joint_name"),
            "joint_type": value.get("joint_type"),
            "parent_link_name": value.get("parent_link_name"),
            "child_link_name": value.get("child_link_name"),
            "fixed_transform": flist(value.get("fixed_transform")),
            "joint_limits": flist(value.get("joint_limits")),
            "joint_velocity_limits": flist(value.get("joint_velocity_limits")),
            "mimic_joint_name": value.get("mimic_joint_name"),
        }
    return result


def kinematics_dump(cfg):
    cspace = cfg.get("cspace") or {}
    cspace_dump = {key: None for key in CSPACE_KEYS}
    cspace_dump["joint_names"] = cspace.get("joint_names")
    for key in CSPACE_KEYS:
        if key == "joint_names":
            continue
        value = cspace.get(key)
        cspace_dump[key] = (
            flist(value)
            if isinstance(value, list)
            else (
                f32_text(value)
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else value
            )
        )
    return {
        "format_version": fnum(cfg.get("format_version")),
        "grasp_contact_link_names": cfg.get("grasp_contact_link_names"),
        "asset_root_path": cfg.get("asset_root_path"),
        "base_link": cfg.get("base_link"),
        "collision_link_names": cfg.get("collision_link_names") or [],
        "collision_sphere_buffer": (
            fmap(cfg.get("collision_sphere_buffer"))
            if isinstance(cfg.get("collision_sphere_buffer"), dict)
            else fnum(cfg.get("collision_sphere_buffer"))
        ),
        "collision_spheres": spheres_dump(cfg.get("collision_spheres")),
        "cspace": cspace_dump,
        "tool_frames": cfg.get("tool_frames"),
        "extra_collision_spheres": normalize(cfg.get("extra_collision_spheres")),
        "extra_links": extra_link_dump(cfg.get("extra_links") or {}),
        "lock_joints": fmap(cfg.get("lock_joints")),
        "mesh_link_names": cfg.get("mesh_link_names") or [],
        "self_collision_buffer": fmap(cfg.get("self_collision_buffer")),
        "self_collision_ignore": normalize(cfg.get("self_collision_ignore")),
        "urdf_path": cfg.get("urdf_path"),
        "use_global_cumul": cfg.get("use_global_cumul"),
        "add_object_link": cfg.get("add_object_link"),
        "external_asset_path": cfg.get("external_asset_path"),
        "external_robot_configs_path": cfg.get("external_robot_configs_path"),
        "load_meshes": cfg.get("load_meshes"),
        "use_external_assets": cfg.get("use_external_assets"),
        "load_tool_frames_with_mesh": cfg.get("load_tool_frames_with_mesh"),
    }


def robot_cfg(path: Path):
    data = load_yaml(path)
    return data.get("robot_cfg", data)["kinematics"]


def xrdf_to_cfg(path: Path, urdf_relative: str):
    data = load_yaml(path)
    urdf = load_urdf(urdf_relative)
    joint_names = [
        name
        for name, joint in urdf.joint_map.items()
        if joint.type != "fixed" and joint.mimic is None
    ]
    base_link = urdf.base_link
    output = {}
    if "collision" in data:
        geometry_name = data["collision"]["geometry"]
        spheres = data["geometry"][geometry_name]["spheres"]
        output["collision_spheres"] = spheres
        buffer_distance = data["collision"].get("buffer_distance", 0.0)
        output["collision_sphere_buffer"] = buffer_distance
        output["collision_link_names"] = list(spheres.keys())
        self_collision = data["self_collision"]
        if self_collision["geometry"] != geometry_name:
            raise ValueError("self_collision geometry does not match collision geometry")
        output["self_collision_ignore"] = self_collision["ignore"]
        output["self_collision_buffer"] = self_collision.get("buffer_distance", {})
    tool_frames = data["tool_frames"]
    output["tool_frames"] = list(tool_frames)
    active_joints = list(data["cspace"]["joint_names"])
    positions = data["default_joint_positions"]
    active_config = [positions.get(joint, 0.0) for joint in active_joints]
    locked = {}
    for joint in joint_names:
        if joint not in active_joints:
            locked[joint] = positions.get(joint, 0.0)
    acceleration_limits = list(data["cspace"]["acceleration_limits"])
    jerk_limits = list(data["cspace"]["jerk_limits"])
    max_acceleration = max(acceleration_limits)
    max_jerk = max(jerk_limits)
    all_joint_names = active_joints + list(locked.keys())
    output["lock_joints"] = locked
    output["cspace"] = {
        "joint_names": all_joint_names,
        "default_joint_position": active_config + list(locked.values()),
        "null_space_weight": [1.0 for _ in all_joint_names],
        "cspace_distance_weight": [1.0 for _ in all_joint_names],
        "max_acceleration": acceleration_limits
        + [max_acceleration for _ in range(len(all_joint_names) - len(active_joints))],
        "max_jerk": jerk_limits
        + [max_jerk for _ in range(len(all_joint_names) - len(active_joints))],
    }
    extra_links = {}
    for modifier in data.get("modifiers", []):
        kind, value = next(iter(modifier.items()))
        if kind == "set_base_frame":
            base_link = value
        elif kind == "add_frame":
            extra_links[value["frame_name"]] = {
                "parent_link_name": value["parent_frame_name"],
                "link_name": value["frame_name"],
                "joint_name": value["joint_name"],
                "joint_type": value["joint_type"],
                "fixed_transform": value["fixed_transform"]["position"]
                + [value["fixed_transform"]["orientation"]["w"]]
                + value["fixed_transform"]["orientation"]["xyz"],
            }
    output["extra_links"] = extra_links
    output["base_link"] = base_link
    output["urdf_path"] = urdf_relative
    return output


def task_dump(path: Path):
    data = load_yaml(path)
    optimizer = data.get("optimizer")
    if isinstance(optimizer, dict):
        optimizer.pop("debug_info", None)
    checker = data.get("scene_collision_checker_cfg")
    if isinstance(checker, dict):
        checker.pop("cache", None)
    return normalize(data)


def main() -> int:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    robots = {}
    for key, filename in ROBOTS:
        cfg = robot_cfg(ROBOT_CONFIGS / filename)
        robots[key] = {
            "cfg": kinematics_dump(cfg),
            "urdf": urdf_dump(load_urdf(cfg["urdf_path"])),
        }
    xrdf_cfg = xrdf_to_cfg(ROBOT_CONFIGS / "ur10e.xrdf", "robot/ur_description/ur10e.urdf")
    robots["ur10e_xrdf"] = {
        "cfg": kinematics_dump(xrdf_cfg),
        "urdf": urdf_dump(load_urdf("robot/ur_description/ur10e.urdf")),
    }
    tasks = {}
    for path in sorted(TASK_CONFIGS.rglob("*.yml")):
        tasks[str(path.relative_to(TASK_CONFIGS))] = task_dump(path)
    dump = {"robots": robots, "tasks": tasks}
    text = json.dumps(dump, indent=1, sort_keys=True)
    if output is None:
        print(text)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n")
        print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
