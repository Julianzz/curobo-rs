# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the legacy top-level curobo_py API and package version."""

import importlib
import importlib.metadata
import inspect
import math
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import curobo_py

REPO_ROOT = Path(__file__).resolve().parents[4]
ROBOT_YAML = REPO_ROOT / "curobo/content/configs/robot/franka.yml"
ASSETS_ROOT = REPO_ROOT / "curobo/content/assets"
DEFAULTS_FILE = REPO_ROOT / "rust/fixtures/artifacts/franka/default_joint_position.f32"

LEGACY_NAMES = (
    "Robot",
    "Planner",
    "Scene",
    "Mapper",
    "IkSolution",
    "PlannerSolution",
    "version",
)

# D4 public submodules that Python may attach to the package on import.
KNOWN_SUBMODULES = frozenset(
    {
        "kinematics",
        "inverse_kinematics",
        "trajectory_optimizer",
        "trajectory_timeopt",
        "motion_planner",
        "batch_motion_planner",
        "model_predictive_control",
        "motion_retargeter",
        "scene",
        "types",
        "collision_checking",
        "servo",
        "sphere_fit",
        "perception",
        "robot_builder",
        "robot_parser",
        "viewer",
        "config_io",
        "logging",
        "profiling",
        "runtime",
        "optim",
        "rollout",
        "content",
    }
)

# Captured from the pre-change legacy _native module before T13 edits.
EXPECTED_CALL_SIGNATURES = {
    "Robot": "(robot_yaml, assets_root)",
    "Planner": "(robot, scene=None)",
    "Scene": "()",
    "Mapper": "(grid_shape)",
    "IkSolution": "()",
    "PlannerSolution": "()",
    "version": "()",
}

EXPECTED_MEMBER_SIGNATURES = {
    "Robot": {
        "forward": "(self, /, positions)",
        "joint_names": None,
        "solve_ik": "(self, /, frame, pose, seed=None)",
        "tool_frames": None,
        "update_scene": "(self, /, scene)",
    },
    "Planner": {
        "plan_cspace": "(self, /, start, goal)",
        "update_scene": "(self, /, scene)",
    },
    "Scene": {
        "__len__": "(self, /)",
        "add_cuboid": "(self, /, name, pose, dimensions)",
        "add_sphere": "(self, /, name, pose, radius)",
    },
    "Mapper": {
        "checkpoint": "(self, /)",
        "compute_esdf": "(self, /)",
        "integrated_frames": None,
        "reset": "(self, /)",
        "restore": "(self, /, bytes)",
    },
    "IkSolution": {
        "joint_names": None,
        "position_error": None,
        "positions": None,
        "rotation_error": None,
        "success": None,
    },
    "PlannerSolution": {
        "joint_names": None,
        "positions": None,
        "status": None,
        "success": None,
    },
}


def _member_names(cls: type) -> set[str]:
    names = {name for name in dir(cls) if not name.startswith("_")}
    if "__len__" in dir(cls):
        names.add("__len__")
    return names


class LegacyCompatibilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert ROBOT_YAML.is_file() and ASSETS_ROOT.is_dir() and DEFAULTS_FILE.is_file()
        payload = DEFAULTS_FILE.read_bytes()
        assert len(payload) % 4 == 0
        cls.joints = list(struct.unpack(f"<{len(payload) // 4}f", payload))
        cls.robot = curobo_py.Robot(str(ROBOT_YAML), str(ASSETS_ROOT))

    def test_top_level_exports_match_legacy_allowlist(self) -> None:
        self.assertEqual(set(curobo_py.__all__), set(LEGACY_NAMES) | {"__version__"})
        public = {name for name in vars(curobo_py) if not name.startswith("_")}
        # Importing a known D4 submodule binds the submodule object on the package;
        # tolerate only those attributes and reject every other public name.
        imported_submodules = {
            name
            for name in public & KNOWN_SUBMODULES
            if inspect.ismodule(vars(curobo_py)[name])
        }
        unexpected = public - imported_submodules - set(LEGACY_NAMES)
        self.assertFalse(
            unexpected,
            f"unexpected public curobo_py attributes: {sorted(unexpected)}",
        )
        self.assertEqual(public - imported_submodules, set(LEGACY_NAMES))

    def test_legacy_symbols_are_native_objects(self) -> None:
        native = importlib.import_module("curobo_py._native")
        self.assertEqual(curobo_py.__name__, "curobo_py")
        self.assertEqual(curobo_py.__package__, "curobo_py")
        self.assertEqual(native.__name__, "curobo_py._native")
        for name in LEGACY_NAMES:
            symbol = getattr(curobo_py, name)
            self.assertIs(symbol, getattr(native, name), name)
            self.assertEqual(symbol.__module__, "curobo_py._native", name)

    def test_legacy_scene_is_not_replaced_by_a_module_scene(self) -> None:
        native = importlib.import_module("curobo_py._native")
        self.assertIs(curobo_py.Scene, native.Scene)
        self.assertEqual(curobo_py.Scene.__module__, "curobo_py._native")

    def test_signatures_match_pre_change_snapshot(self) -> None:
        for name, expected in EXPECTED_CALL_SIGNATURES.items():
            symbol = getattr(curobo_py, name)
            self.assertEqual(str(inspect.signature(symbol)), expected, name)

        for class_name, expected_members in EXPECTED_MEMBER_SIGNATURES.items():
            cls = getattr(curobo_py, class_name)
            self.assertEqual(_member_names(cls), set(expected_members), class_name)
            for member_name, expected_signature in expected_members.items():
                member = getattr(cls, member_name)
                if expected_signature is None:
                    self.assertFalse(callable(member), f"{class_name}.{member_name}")
                    self.assertEqual(
                        type(inspect.getattr_static(cls, member_name)).__name__,
                        "getset_descriptor",
                        f"{class_name}.{member_name}",
                    )
                else:
                    self.assertTrue(callable(member), f"{class_name}.{member_name}")
                    self.assertEqual(
                        str(inspect.signature(member)),
                        expected_signature,
                        f"{class_name}.{member_name}",
                    )

    def test_version_attribute_matches_installed_wheel(self) -> None:
        distribution_version = importlib.metadata.version("curobo-py")
        self.assertEqual(distribution_version, "0.1.0")
        self.assertEqual(curobo_py.__version__, distribution_version)
        self.assertEqual(curobo_py.__version__, "0.1.0")
        self.assertEqual(curobo_py.version(), distribution_version)
        self.assertIsInstance(curobo_py.__version__, str)

    def test_version_attribute_tracks_installed_metadata(self) -> None:
        importlib.reload(curobo_py)
        self.assertEqual(curobo_py.__version__, importlib.metadata.version("curobo-py"))
        try:
            with mock.patch.object(importlib.metadata, "version", return_value="9.8.7"):
                importlib.reload(curobo_py)
                self.assertEqual(curobo_py.__version__, "9.8.7")
        finally:
            importlib.reload(curobo_py)
        self.assertEqual(curobo_py.__version__, importlib.metadata.version("curobo-py"))

    def test_import_and_legacy_classes_do_not_require_torch(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, curobo_py; "
                    "assert 'torch' not in sys.modules, 'torch imported'; "
                    "print(curobo_py.version())"
                ),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "0.1.0")

    def test_forward_returns_plain_float_lists(self) -> None:
        self.assertIsInstance(self.robot.joint_names, list)
        self.assertIsInstance(self.robot.tool_frames, list)
        self.assertTrue(all(type(name) is str for name in self.robot.joint_names))
        self.assertTrue(all(type(name) is str for name in self.robot.tool_frames))

        poses = self.robot.forward(self.joints)
        self.assertIs(type(poses), dict)
        self.assertEqual(set(poses), set(self.robot.tool_frames))
        for frame, values in poses.items():
            self.assertIs(type(values), list, frame)
            self.assertEqual(len(values), 7, frame)
            self.assertTrue(all(type(value) is float for value in values), frame)
            self.assertTrue(all(math.isfinite(value) for value in values), frame)

    def test_solve_ik_returns_legacy_list_fields(self) -> None:
        frame = self.robot.tool_frames[0]
        target = self.robot.forward(self.joints)[frame]
        solution = self.robot.solve_ik(frame, target, seed=self.joints)
        self.assertIs(type(solution), curobo_py.IkSolution)
        self.assertIs(type(solution.success), bool)
        self.assertIs(type(solution.positions), list)
        self.assertIs(type(solution.joint_names), list)
        self.assertTrue(all(type(value) is float for value in solution.positions))
        self.assertTrue(all(type(name) is str for name in solution.joint_names))
        self.assertEqual(solution.joint_names, self.robot.joint_names)
        self.assertIs(type(solution.position_error), float)
        self.assertIs(type(solution.rotation_error), float)

    def test_scene_and_planner_keep_legacy_list_outputs(self) -> None:
        scene = curobo_py.Scene()
        self.assertIs(type(len(scene)), int)
        self.assertEqual(len(scene), 0)
        self.assertIsNone(
            scene.add_cuboid("table", [0.0, 0.0, -0.2, 1.0, 0.0, 0.0, 0.0], [2.0, 2.0, 0.1])
        )
        self.assertIsNone(
            scene.add_sphere("ball", [2.0, 2.0, 2.0, 1.0, 0.0, 0.0, 0.0], 0.05)
        )
        self.assertIs(type(len(scene)), int)
        self.assertEqual(len(scene), 2)

        robot = curobo_py.Robot(str(ROBOT_YAML), str(ASSETS_ROOT))
        planner = curobo_py.Planner(robot, scene)
        goal = list(self.joints)
        goal[0] += 0.05
        solution = planner.plan_cspace(self.joints, goal)
        self.assertIs(type(solution), curobo_py.PlannerSolution)
        self.assertIs(type(solution.success), bool)
        self.assertIs(type(solution.status), str)
        self.assertIs(type(solution.positions), list)
        self.assertIs(type(solution.joint_names), list)
        self.assertTrue(all(type(value) is float for value in solution.positions))
        self.assertTrue(all(type(name) is str for name in solution.joint_names))
        self.assertEqual(solution.joint_names, robot.joint_names)

    def test_mapper_keeps_legacy_outputs(self) -> None:
        mapper = curobo_py.Mapper([8, 8, 8])
        self.assertIs(type(mapper.integrated_frames), int)
        self.assertEqual(mapper.integrated_frames, 0)
        checkpoint = mapper.checkpoint()
        self.assertIs(type(checkpoint), bytes)
        self.assertIsNone(mapper.restore(checkpoint))
        self.assertEqual(mapper.integrated_frames, 0)
        esdf = mapper.compute_esdf()
        self.assertIs(type(esdf), list)
        self.assertGreater(len(esdf), 0)
        self.assertTrue(all(type(value) is float for value in esdf))
        self.assertIsNone(mapper.reset())

    def test_forward_rejects_non_numeric_string_with_type_error(self) -> None:
        with self.assertRaises(TypeError) as context:
            self.robot.forward(["bad"] * len(self.joints))
        self.assertTrue(str(context.exception))

    def test_forward_rejects_mismatched_joint_count_with_value_error(self) -> None:
        with self.assertRaises(ValueError) as context:
            self.robot.forward([*self.joints, 0.0])
        self.assertIn("invalid joint state", str(context.exception))


if __name__ == "__main__":
    unittest.main()
