# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Emit the canonical kinematics-model dump from PyYAML, yourdfpy and numpy.

The Rust test `model_golden` compares this dump with the model built by
`curobo-model`. Run from the repository root:

    python rust/crates/curobo-model/tests/python_model.py \
        rust/crates/curobo-model/tests/expected/model_dump.json

The dump reimplements `curobo/_src/robot/loader/kinematics_loader.py` on top of
`curobo/_src/robot/parser/parser_urdf.py`. It imports neither cuRobo nor torch:
the loader's only GPU step is the forward kinematics used to fold a locked joint
into a fixed transform, and `parent_T_child` for a single joint is exactly the
URDF origin composed with the joint motion at the locked value.
"""

from __future__ import annotations

import json
import re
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

#: Robots the model builder must reproduce (simple_mimic_robot exercises a locked
#: active joint with a mimic follower and no collision model).
ROBOTS = [
    ("franka", "franka.yml"),
    ("ur10e", "ur10e.yml"),
    ("unitree_g1_29dof", "unitree_g1_29dof.yml"),
    ("simple_mimic_robot", "simple_mimic_robot.yml"),
]

#: cuRobo `JointType` enum values, from `_src/robot/types/joint_types.py`.
FIXED = -1
X_PRISM, Y_PRISM, Z_PRISM = 0, 1, 2
X_ROT, Y_ROT, Z_ROT = 3, 4, 5
X_PRISM_NEG, Y_PRISM_NEG, Z_PRISM_NEG = 6, 7, 8
X_ROT_NEG, Y_ROT_NEG, Z_ROT_NEG = 9, 10, 11
AXIS_TYPES = {
    ("prism", 0): X_PRISM,
    ("prism", 1): Y_PRISM,
    ("prism", 2): Z_PRISM,
    ("rot", 0): X_ROT,
    ("rot", 1): Y_ROT,
    ("rot", 2): Z_ROT,
}


class LinkParams:
    """Mirror of `curobo._src.robot.types.link_params.LinkParams`."""

    def __init__(
        self,
        link_name,
        joint_name,
        joint_type,
        fixed_transform,
        parent_link_name=None,
        child_link_name=None,
        joint_limits=None,
        joint_axis=None,
        joint_velocity_limits=(-2.0, 2.0),
        joint_offset=(1.0, 0.0),
        mimic_joint_name=None,
        joint_effort_limit=(10000.0,),
        link_mass=0.01,
        link_com=(0.0, 0.0, 0.0),
        link_inertia=(1e-4, 1e-4, 1e-4, 0.0, 0.0, 0.0),
    ):
        self.link_name = link_name
        self.joint_name = joint_name
        self.joint_type = joint_type
        self.fixed_transform = np.asarray(fixed_transform, dtype=np.float64).reshape(3, 4)
        self.parent_link_name = parent_link_name
        self.child_link_name = child_link_name
        self.joint_limits = None if joint_limits is None else list(joint_limits)
        self.joint_axis = joint_axis
        self.joint_velocity_limits = list(joint_velocity_limits)
        self.joint_offset = list(joint_offset)
        self.mimic_joint_name = mimic_joint_name
        self.joint_effort_limit = list(joint_effort_limit)
        self.link_mass = link_mass
        self.link_com = np.asarray(link_com, dtype=np.float64)
        self.link_inertia = np.asarray(link_inertia, dtype=np.float64)


def pose_from_list(values):
    """`Pose.from_list([x, y, z, qw, qx, qy, qz])` as a 4x4 matrix."""
    values = [float(v) for v in values]
    xyz = np.asarray(values[:3], dtype=np.float64)
    w, x, y, z = values[3:7]
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = xyz
    return matrix


def joint_motion(axis, value, kind):
    """URDF joint motion at `value` about/along `axis`."""
    axis = np.asarray(axis, dtype=np.float64)
    motion = np.eye(4)
    if value == 0.0:
        return motion
    if kind == "prismatic":
        motion[:3, 3] = axis * value
        return motion
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    motion[:3, :3] = np.eye(3) + np.sin(value) * skew + (1.0 - np.cos(value)) * (skew @ skew)
    return motion


class ModelBuilder:
    """`KinematicsLoader` restricted to model construction (no tensors, no CUDA)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.urdf_path = ASSETS / cfg["urdf_path"]
        mesh_root = str(ASSETS / cfg.get("asset_root_path") or "")
        self.robot = yourdfpy.URDF.load(
            str(self.urdf_path),
            load_meshes=False,
            build_scene_graph=False,
            filename_handler=lambda name: (mesh_root + "/" + name.replace("package://", "")),
        )
        self.extra_links = {}
        for key, link in (cfg.get("extra_links") or {}).items():
            link_name = link.get("link_name", key)
            fixed_transform = pose_from_list(link["fixed_transform"])[:3, :4]
            self.extra_links[link_name] = LinkParams(
                link_name=link_name,
                joint_name=link["joint_name"],
                joint_type=self._curobo_type(link["joint_type"]),
                fixed_transform=fixed_transform,
                parent_link_name=link["parent_link_name"],
                child_link_name=link.get("child_link_name"),
                joint_limits=link.get("joint_limits"),
                joint_velocity_limits=link.get("joint_velocity_limits", (-2.0, 2.0)),
                mimic_joint_name=link.get("mimic_joint_name"),
            )
        self.parent_map = {}
        for jid, joint_name in enumerate(self.robot.joint_map):
            joint = self.robot.joint_map[joint_name]
            self.parent_map[joint.child] = {
                "parent": joint.parent,
                "jid": jid,
                "joint_name": joint_name,
            }
        for link_name, params in self.extra_links.items():
            self.parent_map[link_name] = {"parent": params.parent_link_name}
            if params.child_link_name is not None:
                self.parent_map[params.child_link_name]["parent"] = link_name

        self.base_link = cfg["base_link"]
        self.tool_frames = list(cfg["tool_frames"])
        self.collision_link_names = list(cfg.get("collision_link_names") or [])
        self.collision_spheres = None if cfg.get("collision_spheres") is None else dict(
            cfg["collision_spheres"]
        )
        if self.collision_spheres is not None:
            for key, count in (cfg.get("extra_collision_spheres") or {}).items():
                self.collision_spheres[key] = [
                    {"center": [0.0, 0.0, 0.0], "radius": -100.0} for _ in range(count)
                ]
        self.collision_sphere_buffer = cfg.get("collision_sphere_buffer", 0.0) or 0.0
        self.self_collision_buffer = dict(cfg.get("self_collision_buffer") or {})
        self.self_collision_ignore = cfg.get("self_collision_ignore") or {}
        self.lock_joints = cfg.get("lock_joints")

        self.bodies = []
        self.joint_names = []
        self.num_dof = 1
        self.controlled_links = []
        self.active_joints = []
        self.name_to_idx = {}
        self.mimic_joint_data = {}
        self.lock_jointstate = None
        self.link_spheres = []
        self.link_sphere_idx_map = []
        self.total_spheres = 0
        self.self_collision_pairs = []

        chain_link_names = self.build_chain()
        if self.lock_joints is None:
            self.build_kinematics_tensors(self.tool_frames, chain_link_names)
        else:
            self.build_kinematics_with_lock_joints(self.tool_frames, chain_link_names)
        self.non_fixed_joint_names = list(self.joint_names) + (
            [] if self.lock_jointstate is None else self.lock_jointstate[0]
        )
        if self.collision_spheres is not None and len(self.collision_link_names) > 0:
            self.build_collision_model()

    @staticmethod
    def _curobo_type(name):
        return {
            "FIXED": FIXED,
            "X_PRISM": X_PRISM,
            "Y_PRISM": Y_PRISM,
            "Z_PRISM": Z_PRISM,
            "X_ROT": X_ROT,
            "Y_ROT": Y_ROT,
            "Z_ROT": Z_ROT,
            "X_PRISM_NEG": X_PRISM_NEG,
            "Y_PRISM_NEG": Y_PRISM_NEG,
            "Z_PRISM_NEG": Z_PRISM_NEG,
            "X_ROT_NEG": X_ROT_NEG,
            "Y_ROT_NEG": Y_ROT_NEG,
            "Z_ROT_NEG": Z_ROT_NEG,
        }[name]

    # -- parser ---------------------------------------------------------------

    def get_chain(self, base_link, ee_link):
        chain = [ee_link]
        link = ee_link
        while link != base_link:
            if link not in self.parent_map:
                raise RuntimeError(f"Link {link} not found in parent map")
            link = self.parent_map[link]["parent"]
            chain.append(link)
        chain.reverse()
        return chain

    def get_link_inertial(self, link_name):
        mass = 0.01
        com = np.array([0.0, 0.0, 0.0])
        inertia = np.array([1e-2, 1e-2, 1e-2, 0.0, 0.0, 0.0]) * mass
        link_data = self.robot.link_map[link_name]
        if link_data.inertial is not None:
            mass_value = link_data.inertial.mass
            mass = mass_value if mass_value > 0.0 else 0.01
            origin = link_data.inertial.origin
            if origin is None:
                origin = np.eye(4)
            com = np.array(origin[:3, 3], copy=True)
            rotation = origin[:3, :3]
            matrix = rotation @ link_data.inertial.inertia @ rotation.T
            inertia = np.array(
                [matrix[0, 0], matrix[1, 1], matrix[2, 2], matrix[0, 1], matrix[0, 2], matrix[1, 2]]
            )
            if np.all(inertia == 0.0):
                inertia = np.array([1e-4, 1e-4, 1e-4, 0.0, 0.0, 0.0]) * mass
        return mass, com, inertia

    def has_link_mass(self, link_name):
        link_data = self.robot.link_map.get(link_name)
        return (
            link_data is not None
            and link_data.inertial is not None
            and link_data.inertial.mass is not None
            and link_data.inertial.mass > 0.0
        )

    @staticmethod
    def _joint_limits(joint):
        joint_type = joint.type
        if joint_type != "continuous":
            if joint.limit is None:
                raise RuntimeError(f"Joint {joint.name} has no <limit> element")
            limits = {
                "effort": joint.limit.effort,
                "lower": joint.limit.lower,
                "upper": joint.limit.upper,
                "velocity": joint.limit.velocity,
            }
        else:
            joint_type = "revolute"
            limit = joint.limit
            limits = {
                "effort": None if limit is None else limit.effort,
                "lower": -3.14 * 2,
                "upper": 3.14 * 2,
                "velocity": None if limit is None else limit.velocity,
            }
        if joint_type != "fixed":
            if limits["velocity"] is None:
                limits["velocity"] = 100.0
            if limits["effort"] is None:
                limits["effort"] = 100.0
        return limits, joint_type

    def get_parent_transform(self, link_name, joint_positions):
        parent_data = self.parent_map.get(link_name)
        if parent_data is None or "joint_name" not in parent_data:
            return None
        joint = self.robot.joint_map[parent_data["joint_name"]]
        origin = joint.origin if joint.origin is not None else np.eye(4)
        pose = np.array(origin, dtype=np.float64)
        value = joint_positions.get(joint.name, 0.0)
        if joint.mimic is not None:
            value = joint.mimic.multiplier * joint_positions.get(joint.mimic.joint, 0.0) + (
                joint.mimic.offset
            )
        if value != 0.0 and joint.axis is not None:
            pose = pose @ joint_motion(joint.axis, value, joint.type)
        return parent_data["parent"], pose

    def get_link_parameters(self, link_name, base=False):
        if link_name in self.extra_links:
            return self.extra_links[link_name]
        mass, com, inertia = self.get_link_inertial(link_name)
        if base:
            return LinkParams(
                link_name=link_name,
                joint_name="base_joint",
                joint_type=FIXED,
                fixed_transform=np.eye(4)[:3, :4],
                parent_link_name=None,
                link_mass=mass,
                link_com=com,
                link_inertia=inertia,
            )
        parent_data = self.parent_map[link_name]
        joint = self.robot.joint_map[parent_data["joint_name"]]
        joint_transform = joint.origin if joint.origin is not None else np.eye(4)
        joint_name = parent_data["joint_name"]
        joint_type = joint.type
        jobject_type = FIXED
        joint_limits = None
        joint_velocity_limits = (-2.0, 2.0)
        joint_offset = (1.0, 0.0)
        joint_effort_limit = (10000.0,)
        mimic_joint_name = None
        joint_axis = None
        if joint_type != "fixed":
            limits, joint_type = self._joint_limits(joint)
            if joint.mimic is not None:
                joint_offset = (joint.mimic.multiplier, joint.mimic.offset)
                mimic_joint_name = joint_name
                joint_name = joint.mimic.joint
                active_limits, _ = self._joint_limits(self.robot.joint_map[joint_name])
                limits = active_limits
            joint_axis = joint.axis
            joint_limits = [limits["lower"], limits["upper"]]
            joint_velocity_limits = [-1.0 * limits["velocity"], limits["velocity"]]
            joint_effort_limit = [limits["effort"]]
            kind = "prism" if joint_type == "prismatic" else "rot"
            jobject_type = AXIS_TYPES[(kind, int(np.argmax(np.abs(joint_axis))))]
            if joint_axis[0] == -1 or joint_axis[1] == -1 or joint_axis[2] == -1:
                joint_offset = [-1.0 * joint_offset[0], -1.0 * joint_offset[1]]
        return LinkParams(
            link_name=link_name,
            joint_name=joint_name,
            joint_type=jobject_type,
            fixed_transform=np.asarray(joint_transform)[:3, :4],
            parent_link_name=parent_data["parent"],
            joint_limits=joint_limits,
            joint_axis=None if joint_axis is None else list(joint_axis),
            joint_velocity_limits=joint_velocity_limits,
            joint_offset=joint_offset,
            mimic_joint_name=mimic_joint_name,
            joint_effort_limit=joint_effort_limit,
            link_mass=mass,
            link_com=com,
            link_inertia=inertia,
        )

    # -- builder --------------------------------------------------------------

    def add_body_to_tree(self, link_name, base=False, link_params=None):
        body_idx = len(self.bodies)
        body = link_params if link_params is not None else self.get_link_parameters(
            link_name, base=base
        )
        self.bodies.append(body)
        if body.joint_type != FIXED:
            self.controlled_links.append(body_idx)
            if body.joint_name not in self.joint_names:
                self.joint_names.append(body.joint_name)
                self.num_dof += 1
        self.name_to_idx[body.link_name] = body_idx

    def build_chain(self):
        other_links = list(self.tool_frames)
        for name in self.collision_link_names:
            if name not in self.tool_frames:
                other_links.append(name)
        for link in self.extra_links.values():
            if link.parent_link_name not in self.tool_frames and (
                link.parent_link_name not in other_links
            ):
                other_links.append(link.parent_link_name)

        self.num_dof = 0
        chain_link_names = self.get_chain(self.base_link, self.tool_frames[0])
        self.add_body_to_tree(chain_link_names[0], base=True)
        for link_name in chain_link_names[1:]:
            self.add_body_to_tree(link_name)
        for name in other_links:
            if name in self.name_to_idx:
                continue
            if name not in self.extra_links:
                for link_name in self.get_chain(self.base_link, name):
                    if link_name in chain_link_names:
                        continue
                    chain_link_names.append(link_name)
                    self.add_body_to_tree(link_name)
        for name in self.extra_links:
            if name not in chain_link_names:
                self.add_body_to_tree(name)
                chain_link_names.append(name)
        joint_positions = {}
        if self.lock_joints is not None:
            joint_positions.update(self.lock_joints)
        self.retain_inertial_mimic_branches(chain_link_names, joint_positions)
        self.lump_links_outside_tree(joint_positions)
        self.chain_link_names = chain_link_names
        return chain_link_names

    def retain_inertial_mimic_branches(self, chain_link_names, joint_positions):
        modeled_joints = set(self.joint_names)
        for link_name in list(self.parent_map):
            if link_name in self.name_to_idx or not self.has_link_mass(link_name):
                continue
            path = []
            name = link_name
            while name not in self.name_to_idx and name in self.parent_map:
                body = self.get_link_parameters(name)
                path.append(body)
                name = body.parent_link_name
            if name not in self.name_to_idx:
                continue
            moving = [
                index
                for index, body in enumerate(path)
                if body.joint_type != FIXED and body.joint_name in modeled_joints
            ]
            if not moving:
                continue
            raise RuntimeError(
                f"{link_name}: unmodeled mimic branch is not reproduced by this oracle"
            )

    def lump_links_outside_tree(self, joint_positions):
        def matrix(values):
            return np.array(
                [
                    [values[0], values[3], values[4]],
                    [values[3], values[1], values[5]],
                    [values[4], values[5], values[2]],
                ]
            )

        lumped = {}
        for link_name in list(self.parent_map):
            if link_name in self.name_to_idx or not self.has_link_mass(link_name):
                continue
            transform = np.eye(4)
            name = link_name
            while name not in self.name_to_idx:
                parent = self.get_parent_transform(name, joint_positions)
                if parent is None:
                    break
                name, parent_t_link = parent
                transform = parent_t_link @ transform
            if name not in self.name_to_idx:
                continue
            mass, com, inertia = self.get_link_inertial(link_name)
            rotation = transform[:3, :3]
            lumped.setdefault(self.name_to_idx[name], []).append(
                (mass, transform[:3, 3] + rotation @ com, rotation @ matrix(inertia) @ rotation.T)
            )
        for index, parts in lumped.items():
            body = self.bodies[index]
            com = np.asarray(body.link_com, dtype=np.float64)
            parts = [(body.link_mass, com, matrix(body.link_inertia))] + parts
            mass = sum(m for m, _, _ in parts)
            com = sum(m * c for m, c, _ in parts) / mass
            inertia_matrix = np.zeros((3, 3))
            for m, c, inertia in parts:
                d = c - com
                inertia_matrix += inertia + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
            body.link_mass = float(mass)
            body.link_com = com
            body.link_inertia = inertia_matrix[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]

    def build_kinematics_tensors(self, tool_frames, chain_link_names):
        self.active_joints = []
        self.mimic_joint_data = {}
        link_map = [0] * len(self.bodies)
        tool_frame_map = []
        joint_map = [-1 if i not in self.controlled_links else i for i in range(len(self.bodies))]
        joint_map_type = list(joint_map)
        all_joint_names = []
        ordered_link_names = []
        joint_offset_map = [[1.0, 0.0]]
        if self.bodies[0].link_name in tool_frames:
            tool_frame_map.append(chain_link_names.index(self.bodies[0].link_name))
            ordered_link_names.append(self.bodies[0].link_name)
        for i in range(1, len(self.bodies)):
            body = self.bodies[i]
            link_map[i] = self.name_to_idx[body.parent_link_name]
            joint_offset_map.append(list(body.joint_offset))
            joint_map_type[i] = body.joint_type
            if body.link_name in tool_frames:
                tool_frame_map.append(chain_link_names.index(body.link_name))
                ordered_link_names.append(body.link_name)
            if body.joint_name not in all_joint_names:
                all_joint_names.append(body.joint_name)
            if i in self.controlled_links:
                joint_map[i] = self.joint_names.index(body.joint_name)
                if body.mimic_joint_name is not None:
                    self.mimic_joint_data.setdefault(body.joint_name, []).append(
                        {
                            "joint_offset": list(body.joint_offset),
                            "joint_name": body.mimic_joint_name,
                        }
                    )
                else:
                    self.active_joints.append(i)
        self.tool_frames = ordered_link_names
        self.link_map = link_map
        self.joint_map = joint_map
        self.joint_map_type = joint_map_type
        self.joint_offset_map = joint_offset_map
        self.tool_frame_map_ordered = tool_frame_map
        self.link_chain_data = []
        self.link_chain_offsets = [0]
        for link_name in chain_link_names:
            indices = [
                self.name_to_idx[name] for name in self.get_chain(self.base_link, link_name)
            ]
            self.link_chain_data.extend(indices)
            self.link_chain_offsets.append(len(self.link_chain_data))
        self.precompute_joint_mappings()

    def precompute_joint_mappings(self):
        data = []
        offsets = [0]
        for joint_idx in range(len(self.joint_names)):
            connected = [
                link_idx
                for link_idx in range(len(self.bodies))
                if self.joint_map[link_idx] == joint_idx
            ]
            data.extend(connected)
            offsets.append(len(data))
        self.joint_links_data = data
        self.joint_links_offsets = offsets

    def get_joint_links(self, joint_names):
        data = {}
        for name in joint_names:
            for index, body in enumerate(self.bodies):
                if body.joint_type == FIXED:
                    continue
                if body.joint_name == name:
                    data.setdefault(name, {})
                    if body.mimic_joint_name is None:
                        data[name]["parent"] = body.parent_link_name
                        data[name]["child"] = body.link_name
                        data[name]["link_index"] = index
                    else:
                        data[name].setdefault("mimic", []).append(
                            {
                                "parent": body.parent_link_name,
                                "child": body.link_name,
                                "link_index": index,
                                "joint_offset": list(body.joint_offset),
                            }
                        )
        return data

    def build_kinematics_with_lock_joints(self, tool_frames, chain_link_names):
        configured = list(self.lock_joints.keys())
        joint_data = self.get_joint_links(configured)
        lock_joint_names = [
            name
            for name in configured
            if "parent" in joint_data.get(name, {}) or "mimic" in joint_data.get(name, {})
        ]
        if not lock_joint_names:
            self.build_kinematics_tensors(tool_frames, chain_link_names)
            return
        lock_links = []
        for name in lock_joint_names:
            if "parent" in joint_data[name]:
                lock_links += [joint_data[name]["parent"], joint_data[name]["child"]]
        for name in lock_joint_names:
            if "mimic" in joint_data[name]:
                for item in joint_data[name]["mimic"]:
                    lock_links += [item["parent"], item["child"]]
        lock_links = list(dict.fromkeys(lock_links))
        new_tool_frames = list(dict.fromkeys(list(tool_frames) + lock_links))
        self.build_kinematics_tensors(new_tool_frames, chain_link_names)

        # parent_T_child at the locked joint values, from the URDF joint origin and motion.
        positions = dict(self.lock_joints)
        poses = {name: self.link_pose(name, positions) for name in lock_links}
        for name in lock_joint_names:
            if "parent" in joint_data[name]:
                self.fix_locked_body(
                    joint_data[name]["link_index"],
                    poses[joint_data[name]["parent"]],
                    poses[joint_data[name]["child"]],
                )
            if "mimic" in joint_data[name]:
                for item in joint_data[name]["mimic"]:
                    self.fix_locked_body(
                        item["link_index"], poses[item["parent"]], poses[item["child"]]
                    )
            joint_idx = self.joint_names.index(name)
            self.joint_map = [j - 1 if j > joint_idx else j for j in self.joint_map]
            self.joint_map = [-1 if j < -1 else j for j in self.joint_map]
            self.joint_names.remove(name)
            self.num_dof -= 1
        self.precompute_joint_mappings()
        self.tool_frame_map_ordered = [chain_link_names.index(name) for name in tool_frames]
        self.tool_frames = list(tool_frames)
        self.lock_jointstate = (lock_joint_names, [self.lock_joints[name] for name in lock_joint_names])

    def link_pose(self, link_name, positions):
        pose = np.eye(4)
        name = link_name
        while name != self.base_link:
            parent_transform = self.get_parent_transform(name, positions)
            if parent_transform is None:
                break
            name, relative = parent_transform
            pose = relative @ pose
        return pose

    def fix_locked_body(self, body_index, parent_pose, child_pose):
        parent_t_child = np.linalg.inv(parent_pose) @ child_pose
        self.bodies[body_index].fixed_transform = parent_t_child[:3, :4]
        if body_index in self.controlled_links:
            self.controlled_links.remove(body_index)
        if body_index in self.active_joints:
            self.active_joints.remove(body_index)
        self.joint_map_type[body_index] = FIXED
        self.joint_map[body_index] = -1

    # -- collision model ------------------------------------------------------

    def build_collision_model(self):
        buffer = dict(self.self_collision_buffer)
        for link_name in self.collision_link_names:
            offset_radius = (
                float(self.collision_sphere_buffer)
                if isinstance(self.collision_sphere_buffer, (int, float))
                else float(self.collision_sphere_buffer.get(link_name, 0.0))
            )
            if link_name in buffer:
                buffer[link_name] -= offset_radius
            else:
                buffer[link_name] = -offset_radius
            for sphere in self.collision_spheres[link_name]:
                self.link_spheres.append(
                    [
                        float(sphere["center"][0]),
                        float(sphere["center"][1]),
                        float(sphere["center"][2]),
                        float(sphere["radius"]) + offset_radius,
                    ]
                )
                self.link_sphere_idx_map.append(self.name_to_idx[link_name])
                self.total_spheres += 1
        spheres = np.asarray(self.link_spheres, dtype=np.float64).reshape(-1, 4)
        link_index = np.asarray(self.link_sphere_idx_map, dtype=np.int64)
        distance = np.full((len(spheres), len(spheres)), -np.inf)
        for link_name in self.collision_link_names:
            ignore = list(self.self_collision_ignore.get(link_name, []))
            link1 = link_index == self.name_to_idx[link_name]
            radius1 = spheres[link1, 3]
            padding1 = float(buffer.get(link_name, 0.0))
            buffer.setdefault(link_name, 0.0)
            for other in self.collision_link_names:
                if other == link_name or other in ignore:
                    continue
                buffer.setdefault(other, 0.0)
                link2 = link_index == self.name_to_idx[other]
                radius2 = spheres[link2, 3]
                span = radius1[:, None] + radius2[None, :] + padding1 + float(buffer[other])
                idx1 = np.nonzero(link1)[0]
                idx2 = np.nonzero(link2)[0]
                distance[np.ix_(idx1, idx2)] = span
        distance = np.minimum(distance, distance.T)
        rows, cols = np.triu_indices(len(spheres), 1)
        keep = distance[rows, cols] != -np.inf
        self.self_collision_pairs = [
            [int(row), int(col)] for row, col in zip(rows[keep], cols[keep])
        ]

    # -- dump -----------------------------------------------------------------

    def joint_limits_table(self):
        table = {}
        for index in self.active_joints:
            body = self.bodies[index]
            table[body.joint_name] = [
                body.joint_limits[0],
                body.joint_limits[1],
                body.joint_velocity_limits[0],
                body.joint_velocity_limits[1],
                body.joint_effort_limit[0],
            ]
        ordered = {name: table[name] for name in self.joint_names if name in table}
        return ordered

    def dump(self):
        counts = {}
        for link_name in self.collision_link_names:
            counts[link_name] = len(self.collision_spheres[link_name])
        return {
            "links": [body.link_name for body in self.bodies],
            "link_map": list(self.link_map),
            "joint_map": list(self.joint_map),
            "joint_map_type": list(self.joint_map_type),
            "joint_offset_map": [list(offset) for offset in self.joint_offset_map],
            "fixed_transforms": [
                [[float(v) for v in row] for row in body.fixed_transform]
                for body in self.bodies
            ],
            "joint_names": list(self.joint_names),
            "num_dof": self.num_dof,
            "non_fixed_joint_names": list(self.non_fixed_joint_names),
            "locked_joints": [] if self.lock_jointstate is None else self.lock_jointstate[0],
            "locked_values": [] if self.lock_jointstate is None else self.lock_jointstate[1],
            "tool_frames": list(self.tool_frames),
            "tool_frame_map": list(self.tool_frame_map_ordered),
            "mimic_joints": {
                name: [
                    {"joint_name": item["joint_name"], "joint_offset": item["joint_offset"]}
                    for item in items
                ]
                for name, items in self.mimic_joint_data.items()
            },
            "joint_limits": self.joint_limits_table(),
            "link_chain_data": [int(value) for value in self.link_chain_data],
            "link_chain_offsets": [int(value) for value in self.link_chain_offsets],
            "joint_links_data": [int(value) for value in self.joint_links_data],
            "joint_links_offsets": [int(value) for value in self.joint_links_offsets],
            "sphere_counts": counts,
            "total_spheres": len(self.link_spheres),
            "link_spheres": [[float(v) for v in sphere] for sphere in self.link_spheres],
            "link_sphere_idx_map": [int(value) for value in self.link_sphere_idx_map],
            "link_masses_com": [
                [
                    float(body.link_com[0]),
                    float(body.link_com[1]),
                    float(body.link_com[2]),
                    float(body.link_mass),
                ]
                for body in self.bodies
            ],
            "link_inertias": [
                [float(value) for value in body.link_inertia] for body in self.bodies
            ],
            "self_collision_pairs": self.self_collision_pairs,
        }


def main(argv):
    out_path = Path(argv[1]) if len(argv) > 1 else Path("/tmp/model_dump.json")
    dump = {}
    for name, file_name in ROBOTS:
        data = yaml.load((ROBOT_CONFIGS / file_name).read_text(), Loader=Loader)
        if "robot_cfg" in data:
            data = data["robot_cfg"]
        cfg = data.get("kinematics", data)
        dump[name] = ModelBuilder(cfg).dump()
    out_path.write_text(json.dumps(dump, indent=1) + "\n")
    print(f"wrote {out_path}")
    for name, robot in dump.items():
        print(
            f"  {name}: links {len(robot['links'])} dof {robot['num_dof']} "
            f"spheres {robot['total_spheres']} pairs {len(robot['self_collision_pairs'])} "
            f"tools {robot['tool_frames']} locked {robot['locked_joints']}"
        )


if __name__ == "__main__":
    main(sys.argv)
