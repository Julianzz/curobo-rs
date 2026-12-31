# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1-surface tests for curobo_py.robot_parser."""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np

from curobo_py.robot_parser import UrdfRobotParser
from curobo_py.scene import Cuboid, Cylinder, Mesh, Sphere

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[3]
CONTENT_ROOT = REPO_ROOT / "curobo" / "content"
ASSETS_ROOT = CONTENT_ROOT / "assets"
FRANKA_DESCRIPTION = ASSETS_ROOT / "robot" / "franka_description"
FRANKA_URDF = FRANKA_DESCRIPTION / "franka_panda.urdf"
MIMIC_URDF = ASSETS_ROOT / "robot" / "simple" / "simple_mimic_robot.urdf"
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))

FRANKA_LINKS = [
    "base_link",
    "panda_link0",
    "panda_link1",
    "panda_link2",
    "panda_link3",
    "panda_link4",
    "panda_link5",
    "panda_link6",
    "panda_link7",
    "panda_link8",
    "panda_hand",
    "panda_leftfinger",
    "panda_rightfinger",
    "ee_link",
    "right_gripper",
]
FRANKA_JOINTS = [
    "panda_fixed",
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
    "panda_joint8",
    "panda_hand_joint",
    "panda_finger_joint1",
    "panda_finger_joint2",
    "ee_fixed_joint",
    "right_gripper",
]


def _literal_matches(value: Any, python_type: str) -> bool:
    if python_type == "NoneType":
        return value is None
    if python_type == "bool":
        return isinstance(value, bool)
    if python_type == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if python_type == "float":
        return isinstance(value, float)
    if python_type == "str":
        return isinstance(value, str)
    if python_type == "list":
        return isinstance(value, list)
    if python_type == "tuple":
        return isinstance(value, tuple)
    if python_type == "dict":
        return isinstance(value, dict)
    return True


def _write_urdf(directory: str, name: str, text: str) -> Path:
    path = Path(directory) / name
    path.write_text(text, encoding="utf-8")
    return path


class _ContentTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._previous_content_root = os.environ.get("CUROBO_CONTENT_ROOT")
        os.environ["CUROBO_CONTENT_ROOT"] = str(CONTENT_ROOT)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._previous_content_root is None:
            os.environ.pop("CUROBO_CONTENT_ROOT", None)
        else:
            os.environ["CUROBO_CONTENT_ROOT"] = cls._previous_content_root


class TestT1Surface(unittest.TestCase):
    def test_module_and_class_surface_matches_t1(self) -> None:
        module = sys.modules["curobo_py.robot_parser"]
        surface_module = SURFACE["modules"]["curobo.robot_parser"]
        self.assertEqual(list(module.__all__), surface_module["all"])
        record = SURFACE["symbols"]["curobo.robot_parser.UrdfRobotParser"]
        cls = module.UrdfRobotParser
        self.assertTrue(inspect.isclass(cls))
        self.assertFalse(dataclasses.is_dataclass(cls))
        self.assertFalse(record.get("is_enum"))

        signature = inspect.signature(cls)
        expected_params = record["constructor"]["parameters"]
        actual_params = list(signature.parameters.values())
        self.assertEqual(
            [param.name for param in actual_params],
            [param["name"] for param in expected_params],
            "UrdfRobotParser.__init__",
        )
        for expected, actual in zip(expected_params, actual_params):
            self.assertEqual(actual.kind.name, expected["kind"], expected["name"])
            if not expected["has_default"]:
                self.assertIs(actual.default, inspect.Parameter.empty, expected["name"])
                continue
            default_desc = expected["default"]
            if default_desc.get("kind") == "literal":
                self.assertTrue(
                    _literal_matches(actual.default, default_desc["python_type"]),
                    expected["name"],
                )
                self.assertEqual(actual.default, default_desc["value"], expected["name"])

        members = record["members"]
        self.assertEqual(len(members), 17)
        for member_name, member in members.items():
            kind = member["kind"]
            if kind == "attribute":
                declared = set()
                for value in cls.__dict__.values():
                    if inspect.isfunction(value):
                        declared.update(value.__code__.co_names)
                self.assertIn(member_name, declared, f"UrdfRobotParser.{member_name}")
                continue
            raw = inspect.getattr_static(cls, member_name)
            if kind == "property":
                self.assertIsInstance(raw, property, member_name)
                self.assertEqual(
                    raw.fset is not None, bool(member.get("has_setter")), member_name
                )
                getter_params = list(inspect.signature(raw.fget).parameters.values())[1:]
                self.assertEqual(
                    [param.name for param in getter_params],
                    [param["name"] for param in member["parameters"]],
                    member_name,
                )
                continue
            self.assertIn(kind, ("method", "classmethod"), member_name)
            self.assertEqual(
                kind == "classmethod", isinstance(raw, classmethod), member_name
            )
            function = raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else raw
            method_params = list(inspect.signature(function).parameters.values())
            implicit = member.get("implicit_parameter")
            if implicit:
                self.assertEqual(method_params[0].name, implicit, member_name)
                method_params = method_params[1:]
            expected_members = member["parameters"]
            self.assertEqual(
                [param.name for param in method_params],
                [param["name"] for param in expected_members],
                member_name,
            )
            for expected, actual in zip(expected_members, method_params):
                self.assertEqual(actual.kind.name, expected["kind"], member_name)
                if not expected["has_default"]:
                    self.assertIs(
                        actual.default,
                        inspect.Parameter.empty,
                        f"{member_name}.{expected['name']}",
                    )
                    continue
                default_desc = expected["default"]
                if default_desc.get("kind") == "literal":
                    self.assertTrue(
                        _literal_matches(actual.default, default_desc["python_type"]),
                        f"{member_name}.{expected['name']}",
                    )
                    self.assertEqual(
                        actual.default,
                        default_desc["value"],
                        f"{member_name}.{expected['name']}",
                    )


class TestFrankaParsing(_ContentTestCase):
    def setUp(self) -> None:
        self.parser = UrdfRobotParser(
            urdf_path=str(FRANKA_URDF), mesh_root=str(FRANKA_DESCRIPTION)
        )

    def test_link_joint_names_and_root(self) -> None:
        self.assertEqual(self.parser.root_link, "base_link")
        self.assertEqual(self.parser.get_link_names_from_urdf(), FRANKA_LINKS)
        self.assertEqual(self.parser.get_joint_names_from_urdf(), FRANKA_JOINTS)
        self.assertEqual(self.parser.get_link_names(), FRANKA_LINKS[1:])
        self.assertEqual(
            self.parser.get_actuated_joint_names(),
            [f"panda_joint{index}" for index in range(1, 8)]
            + ["panda_finger_joint1", "panda_finger_joint2"],
        )
        self.assertEqual(self.parser.get_mimic_joint_map(), {})

    def test_rebuild_parent_map_and_chains(self) -> None:
        self.parser.build_link_parent()
        self.assertEqual(self.parser.get_link_names(), FRANKA_LINKS[1:])
        self.assertEqual(
            self.parser.get_chain("base_link", "panda_hand"),
            FRANKA_LINKS[:11],
        )
        self.assertEqual(
            self.parser.get_chain("panda_link0", "panda_link2"),
            ["panda_link0", "panda_link1", "panda_link2"],
        )
        self.assertEqual(self.parser.get_chain("panda_hand", "panda_hand"), ["panda_hand"])
        with self.assertRaises(ValueError):
            self.parser.get_chain("panda_hand", "base_link")
        with self.assertRaises(ValueError):
            self.parser.get_chain("base_link", "missing_link")

    def test_link_parameters_revolute_base_fixed_and_negative_axis(self) -> None:
        base = self.parser.get_link_parameters("panda_link0", base=True)
        self.assertEqual(base.link_name, "panda_link0")
        self.assertIsNone(base.parent_link_name)
        self.assertEqual(base.joint_name, "base_joint")
        self.assertEqual(base.joint_type.name, "FIXED")
        self.assertEqual(base.joint_id, 0)
        np.testing.assert_allclose(
            base.fixed_transform,
            np.array(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                dtype=np.float32,
            ),
            atol=1e-6,
        )
        self.assertIsNone(base.joint_limits)
        self.assertIsNone(base.joint_axis)
        self.assertEqual(base.joint_offset, [1.0, 0.0])
        self.assertEqual(base.joint_velocity_limits, [-2.0, 2.0])
        self.assertEqual(base.joint_effort_limit, [10000.0])
        self.assertIsNone(base.mimic_joint_name)
        self.assertAlmostEqual(base.link_mass, 2.3966, places=4)

        joint = self.parser.get_link_parameters("panda_link1")
        self.assertEqual(joint.parent_link_name, "panda_link0")
        self.assertEqual(joint.joint_id, 1)
        self.assertEqual(joint.joint_name, "panda_joint1")
        self.assertEqual(joint.joint_type.name, "Z_ROT")
        self.assertEqual(joint.fixed_transform.shape, (3, 4))
        np.testing.assert_allclose(
            joint.fixed_transform[:, 3], [0.0, 0.0, 0.333], atol=1e-6
        )
        self.assertEqual(joint.joint_limits, [float(np.float32(-2.8973)), float(np.float32(2.8973))])
        np.testing.assert_allclose(joint.joint_velocity_limits, [-2.175, 2.175], atol=1e-6)
        self.assertEqual(joint.joint_effort_limit, [87.0])
        np.testing.assert_allclose(joint.joint_axis, [0.0, 0.0, 1.0], atol=1e-6)
        self.assertEqual(joint.joint_offset, [1.0, 0.0])

        negative_axis = self.parser.get_link_parameters("panda_rightfinger")
        self.assertEqual(negative_axis.joint_type.name, "Y_PRISM")
        np.testing.assert_allclose(negative_axis.joint_axis, [0.0, 1.0, 0.0], atol=1e-6)
        self.assertEqual(negative_axis.joint_offset[0], -1.0)
        self.assertEqual(negative_axis.joint_offset[1], 0.0)
        np.testing.assert_allclose(negative_axis.joint_limits, [0.0, 0.04], atol=1e-6)
        np.testing.assert_allclose(negative_axis.joint_velocity_limits, [-0.2, 0.2], atol=1e-6)
        self.assertEqual(negative_axis.joint_effort_limit, [20.0])

        fixed = self.parser.get_link_parameters("panda_hand")
        self.assertEqual(fixed.parent_link_name, "panda_link8")
        self.assertEqual(fixed.joint_name, "panda_hand_joint")
        self.assertEqual(fixed.joint_type.name, "FIXED")
        self.assertIsNone(fixed.joint_axis)
        self.assertIsNone(fixed.joint_limits)
        self.assertEqual(fixed.joint_velocity_limits, [-2.0, 2.0])
        self.assertEqual(fixed.joint_effort_limit, [10000.0])

        with self.assertRaises(ValueError):
            self.parser.get_link_parameters("missing_link")

    def test_inertial_and_mass_accessors(self) -> None:
        mass, com, inertia = self.parser.get_link_inertial("panda_link0")
        self.assertAlmostEqual(mass, 2.3966, places=4)
        np.testing.assert_allclose(com, [-0.0172, 0.0004, 0.0745], atol=1e-6)
        np.testing.assert_allclose(
            inertia, [0.0, 0.0115, 0.0085, 0.0, 0.002, 0.0], atol=1e-6
        )
        self.assertTrue(self.parser.has_link_mass("panda_link0"))
        self.assertFalse(self.parser.has_link_mass("base_link"))
        self.assertFalse(self.parser.has_link_mass("missing_link"))

        placeholder_mass, placeholder_com, placeholder_inertia = (
            self.parser.get_link_inertial("base_link")
        )
        self.assertAlmostEqual(placeholder_mass, 0.01, places=6)
        np.testing.assert_allclose(placeholder_com, [0.0, 0.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(
            placeholder_inertia,
            [1.0e-4, 1.0e-4, 1.0e-4, 0.0, 0.0, 0.0],
            atol=1e-7,
        )
        with self.assertRaises(ValueError):
            self.parser.get_link_inertial("missing_link")

    def test_mesh_lookup_and_asset_resolution(self) -> None:
        visual = self.parser.get_link_mesh("panda_link0")
        self.assertIsInstance(visual, Mesh)
        self.assertEqual(visual.name, "panda_link0")
        expected_visual = str(FRANKA_DESCRIPTION / "meshes" / "visual" / "link0.dae")
        self.assertEqual(visual.file_path, expected_visual)
        self.assertTrue(Path(visual.file_path).is_file())
        np.testing.assert_allclose(visual.pose, [0, 0, 0, 1, 0, 0, 0], atol=1e-6)
        self.assertIsNone(visual.scale)

        collision = self.parser.get_link_mesh("panda_link0", use_collision_mesh=True)
        expected_collision = str(FRANKA_DESCRIPTION / "meshes" / "collision" / "link0.obj")
        self.assertEqual(collision.file_path, expected_collision)
        self.assertTrue(Path(collision.file_path).is_file())
        self.assertIsNone(self.parser.get_link_mesh("panda_link8"))
        with self.assertRaises(ValueError):
            self.parser.get_link_mesh("missing_link")

    def test_link_geometry_franka_mesh(self) -> None:
        visual = self.parser.get_link_geometry("panda_link0")
        self.assertEqual(len(visual), 1)
        self.assertIsInstance(visual[0], Mesh)
        self.assertEqual(
            visual[0].file_path,
            str(FRANKA_DESCRIPTION / "meshes" / "visual" / "link0.dae"),
        )
        collision = self.parser.get_link_geometry("panda_link0", use_collision_mesh=True)
        self.assertEqual(len(collision), 1)
        self.assertIsInstance(collision[0], Mesh)
        self.assertTrue(collision[0].file_path.endswith("meshes/collision/link0.obj"))
        self.assertEqual(self.parser.get_link_geometry("ee_link"), [])
        with self.assertRaises(ValueError):
            self.parser.get_link_geometry("missing_link")

    def test_parent_transforms_and_urdf_string(self) -> None:
        self.assertIsNone(self.parser.get_parent_transform("base_link", {}))
        self.assertIsNone(self.parser.get_parent_transform("missing_link", {}))
        parent, identity_pose = self.parser.get_parent_transform("panda_link1", {})
        self.assertEqual(parent, "panda_link0")
        self.assertEqual(identity_pose.shape, (4, 4))
        np.testing.assert_allclose(
            identity_pose[:, 3], [0.0, 0.0, 0.333, 1.0], atol=1e-6
        )
        parent, posed = self.parser.get_parent_transform(
            "panda_link1", {"panda_joint1": math.pi / 2.0}
        )
        self.assertEqual(parent, "panda_link0")
        expected_origin = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.333], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        expected_motion = np.array(
            [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        np.testing.assert_allclose(
            posed, expected_origin @ expected_motion, atol=1e-5
        )
        with self.assertRaises(ValueError):
            self.parser.get_parent_transform(
                "panda_link1", {"panda_joint1": float("nan")}
            )
        with self.assertRaises(ValueError):
            self.parser.get_parent_transform("panda_link1", {"panda_joint1": [1.0]})
        with self.assertRaises(ValueError):
            self.parser.get_parent_transform("panda_link1", [("panda_joint1", 0.0)])

        text = self.parser.get_urdf_string()
        self.assertIn("<robot", text)
        self.assertIn("panda_hand", text)
        self.assertIn("panda_joint7", text)
        with tempfile.TemporaryDirectory() as directory:
            path = _write_urdf(directory, "roundtrip.urdf", text)
            reloaded = UrdfRobotParser(
                urdf_path=str(path), mesh_root=str(FRANKA_DESCRIPTION)
            )
            self.assertEqual(reloaded.get_link_names_from_urdf(), FRANKA_LINKS)
            self.assertEqual(reloaded.get_joint_names_from_urdf(), FRANKA_JOINTS)
            self.assertEqual(
                reloaded.get_link_mesh("panda_link0").file_path,
                str(FRANKA_DESCRIPTION / "meshes" / "visual" / "link0.dae"),
            )
            reloaded_joint = reloaded.get_link_parameters("panda_rightfinger")
            self.assertEqual(reloaded_joint.joint_type.name, "Y_PRISM")
            self.assertEqual(reloaded_joint.joint_offset[0], -1.0)

    def test_add_absolute_path_to_link_meshes(self) -> None:
        prefix = "/abs/mesh/root"
        self.parser.add_absolute_path_to_link_meshes(prefix)
        mesh = self.parser.get_link_mesh("panda_link0")
        self.assertEqual(
            mesh.file_path, os.path.join(prefix, "meshes/visual/link0.dae")
        )
        collision = self.parser.get_link_geometry("panda_link0", True)[0]
        self.assertEqual(
            collision.file_path,
            os.path.join(prefix, "meshes/collision/link0.obj"),
        )
        self.assertIn(prefix, self.parser.get_urdf_string())
        self.assertEqual(
            self.parser._file_name_handler("package://pkg/meshes/link.stl"),
            os.path.join(str(FRANKA_DESCRIPTION), "pkg/meshes/link.stl"),
        )

    def test_extra_links(self) -> None:
        extra = SimpleNamespace(
            link_name="extra_link",
            joint_name="extra_joint",
            joint_type="X_ROT",
            parent_link_name="panda_hand",
            child_link_name="panda_link8",
            mimic_joint_name=None,
        )
        mimic_extra = SimpleNamespace(
            link_name="mimic_extra_link",
            joint_name="mimic_extra_joint",
            joint_type="X_ROT",
            parent_link_name="panda_hand",
            child_link_name=None,
            mimic_joint_name="mimic_extra_driver",
        )
        fixed_extra = SimpleNamespace(
            link_name="fixed_extra_link",
            joint_name="fixed_extra_joint",
            joint_type="FIXED",
            parent_link_name="panda_hand",
            child_link_name=None,
            mimic_joint_name=None,
        )
        parser = UrdfRobotParser(
            urdf_path=str(FRANKA_URDF),
            mesh_root=str(FRANKA_DESCRIPTION),
            extra_links={
                "extra_link": extra,
                "mimic_extra_link": mimic_extra,
                "fixed_extra_link": fixed_extra,
            },
        )
        self.assertIn("extra_link", parser.get_link_names())
        self.assertIs(parser.get_link_parameters("extra_link"), extra)
        self.assertIn("extra_joint", parser.get_actuated_joint_names())
        self.assertNotIn("fixed_extra_joint", parser.get_actuated_joint_names())
        self.assertNotIn("mimic_extra_joint", parser.get_actuated_joint_names())
        self.assertEqual(
            parser.get_mimic_joint_map()["mimic_extra_driver"],
            "mimic_extra_joint",
        )
        self.assertEqual(
            parser.get_chain("extra_link", "panda_link8"),
            ["extra_link", "panda_link8"],
        )


class TestSyntheticUrdf(_ContentTestCase):
    def test_continuous_limits_and_negative_axis_mimic(self) -> None:
        text = """<?xml version="1.0"?>
<robot name="synthetic">
  <link name="base"/>
  <link name="active"/>
  <link name="mimic"/>
  <joint name="continuous_joint" type="continuous">
    <parent link="base"/><child link="active"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="mimic_joint" type="revolute">
    <parent link="active"/><child link="mimic"/>
    <origin xyz="0.05 0 0" rpy="0 0 0"/><axis xyz="0 0 -1"/>
    <limit effort="12" lower="-3" upper="3" velocity="4"/>
    <mimic joint="continuous_joint" multiplier="0.5" offset="0.25"/>
  </joint>
</robot>
"""
        with tempfile.TemporaryDirectory() as directory:
            path = _write_urdf(directory, "continuous.urdf", text)
            parser = UrdfRobotParser(urdf_path=str(path))
            continuous = parser.get_link_parameters("active")
            self.assertEqual(continuous.joint_type.name, "Z_ROT")
            np.testing.assert_allclose(
                continuous.joint_limits, [-2.0 * math.pi, 2.0 * math.pi], atol=1e-5
            )
            self.assertEqual(continuous.joint_velocity_limits, [-100.0, 100.0])
            self.assertEqual(continuous.joint_effort_limit, [100.0])
            mimic = parser.get_link_parameters("mimic")
            self.assertEqual(mimic.joint_type.name, "Z_ROT")
            self.assertEqual(mimic.joint_name, "continuous_joint")
            self.assertEqual(mimic.mimic_joint_name, "mimic_joint")
            np.testing.assert_allclose(mimic.joint_offset, [-0.5, -0.25], atol=1e-6)
            np.testing.assert_allclose(
                mimic.joint_limits, [-2.0 * math.pi, 2.0 * math.pi], atol=1e-5
            )
            self.assertEqual(mimic.joint_velocity_limits, [-100.0, 100.0])
            self.assertEqual(mimic.joint_effort_limit, [100.0])
            self.assertEqual(
                parser.get_actuated_joint_names(), ["continuous_joint"]
            )
            self.assertEqual(
                parser.get_mimic_joint_map(), {"mimic_joint": "continuous_joint"}
            )

    def test_geometry_primitives_pose_and_scale(self) -> None:
        text = """<?xml version="1.0"?>
<robot name="shapes">
  <link name="base"/>
  <link name="body">
    <visual name="body_box">
      <origin xyz="0.1 0.2 0.3" rpy="0 0 1.5707963"/>
      <geometry><box size="0.2 0.4 0.6"/></geometry>
    </visual>
    <visual name="body_sphere">
      <origin xyz="0 0 0.5" rpy="0 0 0"/>
      <geometry><sphere radius="0.125"/></geometry>
    </visual>
    <visual name="body_cylinder">
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><cylinder radius="0.05" length="0.3"/></geometry>
    </visual>
    <collision>
      <origin xyz="0 0 0.1" rpy="0 0 0"/>
      <geometry><mesh filename="package://pkg/meshes/body.stl" scale="1 2 3"/></geometry>
    </collision>
  </link>
  <joint name="fixed" type="fixed">
    <parent link="base"/><child link="body"/>
  </joint>
</robot>
"""
        with tempfile.TemporaryDirectory() as directory:
            path = _write_urdf(directory, "shapes.urdf", text)
            parser = UrdfRobotParser(
                urdf_path=str(path), mesh_root=str(ASSETS_ROOT)
            )
            visuals = parser.get_link_geometry("body")
            self.assertEqual(len(visuals), 3)
            self.assertIsInstance(visuals[0], Cuboid)
            self.assertEqual(visuals[0].name, "body_box")
            np.testing.assert_allclose(visuals[0].dims, [0.2, 0.4, 0.6], atol=1e-6)
            np.testing.assert_allclose(
                visuals[0].pose[:3], [0.1, 0.2, 0.3], atol=1e-6
            )
            half_angle = np.float32(1.5707963) * np.float32(0.5)
            np.testing.assert_allclose(
                visuals[0].pose[3:],
                [
                    np.cos(half_angle),
                    0.0,
                    0.0,
                    np.sin(half_angle),
                ],
                atol=1e-5,
            )
            self.assertIsInstance(visuals[1], Sphere)
            self.assertAlmostEqual(visuals[1].radius, 0.125, places=6)
            np.testing.assert_allclose(visuals[1].pose[:3], [0.0, 0.0, 0.5], atol=1e-6)
            self.assertIsInstance(visuals[2], Cylinder)
            self.assertAlmostEqual(visuals[2].radius, 0.05, places=6)
            self.assertAlmostEqual(visuals[2].height, 0.3, places=6)

            collisions = parser.get_link_geometry("body", use_collision_mesh=True)
            self.assertEqual(len(collisions), 1)
            self.assertIsInstance(collisions[0], Mesh)
            self.assertIsNone(collisions[0].name)
            self.assertEqual(
                collisions[0].file_path,
                str(ASSETS_ROOT / "pkg" / "meshes" / "body.stl"),
            )
            self.assertEqual(collisions[0].scale, [1.0, 2.0, 3.0])
            np.testing.assert_allclose(
                collisions[0].pose[:3], [0.0, 0.0, 0.1], atol=1e-6
            )
            # The link only has a collision mesh, so visual get_link_mesh is None.
            self.assertIsNone(parser.get_link_mesh("body"))
            mesh = parser.get_link_mesh("body", use_collision_mesh=True)
            self.assertIsInstance(mesh, Mesh)
            self.assertEqual(mesh.name, "body")
            self.assertEqual(mesh.scale, [1.0, 2.0, 3.0])

            exported = parser.get_urdf_string()
            roundtrip = _write_urdf(directory, "shapes_roundtrip.urdf", exported)
            reloaded = UrdfRobotParser(
                urdf_path=str(roundtrip), mesh_root=str(ASSETS_ROOT)
            )
            reloaded_visuals = reloaded.get_link_geometry("body")
            self.assertEqual(len(reloaded_visuals), 3)
            np.testing.assert_allclose(
                reloaded_visuals[0].dims, [0.2, 0.4, 0.6], atol=1e-6
            )
            self.assertIsInstance(reloaded_visuals[1], Sphere)
            self.assertIsInstance(reloaded_visuals[2], Cylinder)

    def test_parent_transform_prismatic_mimic_and_negative_axis(self) -> None:
        text = """<?xml version="1.0"?>
<robot name="transforms">
  <link name="base"/>
  <link name="slide"/>
  <link name="flip"/>
  <joint name="prism" type="prismatic">
    <parent link="base"/><child link="slide"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit effort="10" lower="-1" upper="1" velocity="1"/>
  </joint>
  <joint name="flip_joint" type="revolute">
    <parent link="slide"/><child link="flip"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 0 -1"/>
    <limit effort="10" lower="-3" upper="3" velocity="1"/>
    <mimic joint="prism" multiplier="2" offset="0.5"/>
  </joint>
</robot>
"""
        with tempfile.TemporaryDirectory() as directory:
            path = _write_urdf(directory, "transforms.urdf", text)
            parser = UrdfRobotParser(urdf_path=str(path))
            parent, slide = parser.get_parent_transform(
                "slide", {"prism": 0.25}
            )
            self.assertEqual(parent, "base")
            np.testing.assert_allclose(
                slide[:3, 3], [0.0, 0.25, 0.0], atol=1e-6
            )
            parent, flipped = parser.get_parent_transform(
                "flip", {"prism": 0.25}
            )
            self.assertEqual(parent, "slide")
            value = 2.0 * 0.25 + 0.5
            expected = np.array(
                [
                    [math.cos(value), math.sin(value), 0, 0],
                    [-math.sin(value), math.cos(value), 0, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                ],
                dtype=np.float32,
            )
            np.testing.assert_allclose(
                flipped[:3, :3], expected[:3, :3], atol=1e-5
            )

    def test_simple_mimic_boxes(self) -> None:
        parser = UrdfRobotParser(urdf_path=str(MIMIC_URDF))
        self.assertEqual(
            parser.get_link_names_from_urdf(),
            ["base_link", "chain_1_link_1", "chain_1_link_2", "ee_link"],
        )
        self.assertEqual(
            parser.get_actuated_joint_names(),
            ["chain_1_active_joint_1", "active_joint_2"],
        )
        self.assertEqual(
            parser.get_mimic_joint_map(),
            {"chain_1_mimic_joint_2": "chain_1_active_joint_1"},
        )
        base_visual = parser.get_link_geometry("base_link")
        self.assertEqual(len(base_visual), 1)
        self.assertIsInstance(base_visual[0], Cuboid)
        np.testing.assert_allclose(base_visual[0].dims, [0.1, 0.1, 0.1], atol=1e-6)
        base_collision = parser.get_link_geometry("base_link", True)
        np.testing.assert_allclose(base_collision[0].dims, [0.01, 0.01, 0.01], atol=1e-6)
        link_visual = parser.get_link_geometry("chain_1_link_1")[0]
        np.testing.assert_allclose(link_visual.pose[:3], [0.0, 0.0, 0.35], atol=1e-6)
        np.testing.assert_allclose(link_visual.dims, [0.1, 0.1, 0.5], atol=1e-6)
        self.assertIsNone(parser.get_link_mesh("base_link"))
        mimic = parser.get_link_parameters("chain_1_link_2")
        self.assertEqual(mimic.joint_name, "chain_1_active_joint_1")
        self.assertEqual(mimic.mimic_joint_name, "chain_1_mimic_joint_2")
        self.assertEqual(mimic.joint_type.name, "X_ROT")
        np.testing.assert_allclose(mimic.joint_offset, [-1.5, 0.5], atol=1e-6)
        np.testing.assert_allclose(mimic.joint_limits, [-6.0, 6.0], atol=1e-6)
        np.testing.assert_allclose(mimic.joint_velocity_limits, [-2.0, 2.0], atol=1e-6)
        self.assertEqual(mimic.joint_effort_limit, [1000.0])

    def test_malformed_and_missing_urdf_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            malformed = _write_urdf(
                directory, "malformed.urdf", "<robot name='broken'><link"
            )
            with self.assertRaises(ValueError) as caught:
                UrdfRobotParser(urdf_path=str(malformed))
            self.assertIn("malformed.urdf", str(caught.exception))
            self.assertIn("XML", str(caught.exception))

            wrong_root = _write_urdf(directory, "wrong_root.urdf", "<not_robot/>")
            with self.assertRaises(ValueError) as caught:
                UrdfRobotParser(urdf_path=str(wrong_root))
            self.assertIn("root element", str(caught.exception))

            missing_limit = _write_urdf(
                directory,
                "missing_limit.urdf",
                '<robot name="x"><link name="a"/><link name="b"/>'
                '<joint name="j" type="revolute"><parent link="a"/>'
                '<child link="b"/><axis xyz="0 0 1"/></joint></robot>',
            )
            with self.assertRaises(ValueError):
                UrdfRobotParser(urdf_path=str(missing_limit))

            missing = Path(directory) / "missing.urdf"
            with self.assertRaises(FileNotFoundError) as caught:
                UrdfRobotParser(urdf_path=str(missing))
            self.assertIn("missing.urdf", str(caught.exception))

        with self.assertRaises(ValueError):
            UrdfRobotParser(urdf_path="")
        with self.assertRaises(ValueError):
            UrdfRobotParser(urdf_path=FRANKA_URDF, mesh_root=123)

    def test_repeated_calls_are_stable_and_mutation_is_visible(self) -> None:
        parser = UrdfRobotParser(
            urdf_path=str(FRANKA_URDF), mesh_root=str(FRANKA_DESCRIPTION)
        )
        first = parser.get_link_mesh("panda_link0").file_path
        second = parser.get_link_mesh("panda_link0").file_path
        self.assertEqual(first, second)
        params = parser.get_link_parameters("panda_link2")
        self.assertEqual(params.joint_name, "panda_joint2")
        self.assertEqual(params.joint_name, "panda_joint2")
        parser.add_absolute_path_to_link_meshes("/prefix")
        mutated = parser.get_link_mesh("panda_link0").file_path
        self.assertTrue(mutated.startswith("/prefix/"))
        fresh = UrdfRobotParser(
            urdf_path=str(FRANKA_URDF), mesh_root=str(FRANKA_DESCRIPTION)
        )
        self.assertEqual(fresh.get_link_mesh("panda_link0").file_path, first)

    def test_import_does_not_load_optional_parser_dependencies(self) -> None:
        code = (
            "import importlib.abc, sys\n"
            "class Block(importlib.abc.MetaPathFinder):\n"
            "    blocked = {'yourdfpy', 'lxml', 'torch', 'trimesh', 'warp'}\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname.split('.')[0] in self.blocked:\n"
            "            raise ImportError('blocked ' + fullname)\n"
            "        return None\n"
            "sys.meta_path.insert(0, Block())\n"
            "from curobo_py.robot_parser import UrdfRobotParser\n"
            "parser = UrdfRobotParser(urdf_path=sys.argv[1], mesh_root=sys.argv[2])\n"
            "assert parser.get_link_mesh('panda_link0').file_path.endswith('link0.dae')\n"
            "print('ok')\n"
        )
        env = dict(os.environ)
        env["CUROBO_CONTENT_ROOT"] = str(CONTENT_ROOT)
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                code,
                str(FRANKA_URDF),
                str(FRANKA_DESCRIPTION),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)


if __name__ == "__main__":
    unittest.main()
