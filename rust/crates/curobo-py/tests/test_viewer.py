# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior, T1-surface, and registry tests for curobo_py.viewer."""

from __future__ import annotations

import importlib.util
import inspect
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from curobo_py import _native
from curobo_py import viewer as viewer_module
from curobo_py.viewer import UsdWriter, ViserVisualizer, ViewerPose, ViewerScene

TESTS_DIR = Path(__file__).resolve().parent
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))
REGISTRY = json.loads(
    (TESTS_DIR / "api_contract_registry.json").read_text(encoding="utf-8")
)

IDENTITY_POSE = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
OPTIONAL_MODULES = ("pxr", "usd_core", "viser", "torch")

EXPECTED_USD_CORE_ONLY_METHODS = (
    "create_stage",
    "add_subroot",
    "load_stage_from_file",
    "load_stage",
    "get_pose",
    "get_obstacles_from_stage",
    "add_world_to_stage",
    "get_prim_from_obstacle",
    "add_cuboid_to_stage",
    "add_cylinder_to_stage",
    "add_sphere_to_stage",
    "add_mesh_to_stage",
    "get_obstacle_from_prim",
    "write_stage_to_file",
    "create_animation",
    "create_obstacle_animation",
    "create_linkpose_robot_animation",
    "add_material",
    "save",
    "write_trajectory_animation",
    "load_robot",
    "write_trajectory_animation_with_robot_usd",
    "create_grid_usd",
    "load_robot_usd",
    "get_robot_prims",
    "update_robot_joint_state",
)


def _mesh_file(directory: Path, name: str = "link.obj") -> Path:
    path = directory / name
    path.write_text("mesh", encoding="utf-8")
    return path


def _build_link_box_scene(directory: Path) -> ViewerScene:
    link_path = _mesh_file(directory, "link_0.obj")
    builder = ViewerScene.builder("franka")
    builder.link("link_0", link_path, [0.125, -0.25, 0.5, 1.0, 0.0, 0.0, 0.0])
    builder.cuboid("box", [0.2, 0.3, 0.4], [0.5, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0])
    return builder.build()


def _build_full_scene(directory: Path) -> ViewerScene:
    link_path = _mesh_file(directory, "link_a.obj")
    fixture_path = _mesh_file(directory, "fixture.obj")
    builder = ViewerScene.builder("franka")
    builder.link("link_a", link_path, [0.125, -0.25, 0.5, 2.0, 0.0, 0.0, 0.0])
    builder.sphere("sphere_a", 0.05, IDENTITY_POSE)
    builder.sphere("sphere_b", 0.075, [0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0])
    builder.trajectory_frame("plan", 0.0, IDENTITY_POSE)
    builder.trajectory_frame("plan", 0.125, [0.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0])
    builder.cuboid("table", [1.0, 2.0, 0.25], IDENTITY_POSE)
    builder.scene_sphere("ball", 0.2, [0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0])
    builder.scene_mesh("fixture", fixture_path, IDENTITY_POSE)
    return builder.build()


def _assert_pose_close(test: unittest.TestCase, actual: list, expected: list) -> None:
    test.assertEqual(len(actual), len(expected))
    for got, want in zip(actual, expected):
        test.assertAlmostEqual(got, want, places=5)


def _assert_vec_close(test: unittest.TestCase, actual: list, expected: list) -> None:
    test.assertEqual(len(actual), len(expected))
    for got, want in zip(actual, expected):
        test.assertAlmostEqual(got, want, places=5)


class TestT1Surface(unittest.TestCase):
    def test_module_surface_matches_t1(self) -> None:
        module_key = "curobo.viewer"
        surface_module = SURFACE["modules"][module_key]
        self.assertEqual(list(viewer_module.__all__), surface_module["all"])
        for name in surface_module["all"]:
            record = SURFACE["symbols"][f"{module_key}.{name}"]
            obj = getattr(viewer_module, name)
            self.assertEqual(record["kind"], "factory_function", name)
            self.assertTrue(callable(obj), name)
            self.assertFalse(inspect.isclass(obj), name)
            actual_params = list(inspect.signature(obj).parameters.values())
            expected_params = record["parameters"]
            self.assertEqual(
                [param.name for param in actual_params],
                [param["name"] for param in expected_params],
                name,
            )
            for actual, expected in zip(actual_params, expected_params):
                self.assertEqual(actual.kind.name, expected["kind"], name)

    def test_import_does_not_load_optional_dependencies(self) -> None:
        for name in OPTIONAL_MODULES:
            self.assertNotIn(name, sys.modules)

    def test_fresh_subprocess_import_stays_lazy(self) -> None:
        script = (
            "import sys\n"
            "import curobo_py.viewer as viewer\n"
            "assert viewer.__all__ == ['ViserVisualizer', 'UsdWriter']\n"
            "for name in ('pxr', 'usd_core', 'viser', 'torch'):\n"
            "    assert name not in sys.modules, name\n"
            "print('VIEWER_LAZY_IMPORT_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("VIEWER_LAZY_IMPORT_OK", proc.stdout)

    def test_registry_marks_viser_as_optional_dep(self) -> None:
        entries = [
            entry
            for entry in REGISTRY["unsupported"]
            if entry.get("module") == "curobo_py.viewer"
        ]
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry["symbol"], "ViserVisualizer")
        self.assertEqual(entry["category"], "OPTIONAL_DEP_BEHAVIOR")
        self.assertEqual(entry["probe"], "call_symbol")
        self.assertEqual(entry["expected_error"], "ImportError")


class TestUsdWriterBehavior(unittest.TestCase):
    def test_to_usda_round_trip_for_robot_link_and_box(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = _build_link_box_scene(root)
            writer = UsdWriter()
            self.assertTrue(writer.use_float)
            usda = writer.to_usda(scene)

            self.assertIsInstance(usda, str)
            self.assertGreater(len(usda), 0)
            self.assertTrue(usda.startswith("#usda 1.0"))
            self.assertIn('custom string curobo:kind = "robot_link"', usda)
            self.assertIn('custom string curobo:kind = "scene_cuboid"', usda)
            self.assertIn('def Cube "box"', usda)

            parsed = _native.parse_usda(usda)
            self.assertEqual(parsed.robot_name, "franka")
            self.assertEqual(len(parsed.links), 1)
            self.assertEqual(parsed.links[0]["name"], "link_0")
            self.assertEqual(
                parsed.links[0]["mesh_path"], str(root / "link_0.obj")
            )
            _assert_pose_close(
                self,
                parsed.links[0]["pose"],
                [0.125, -0.25, 0.5, 1.0, 0.0, 0.0, 0.0],
            )
            self.assertEqual(len(parsed.scene_objects), 1)
            box = parsed.scene_objects[0]
            self.assertEqual(box["kind"], "cuboid")
            self.assertEqual(box["name"], "box")
            _assert_vec_close(self, box["dims"], [0.2, 0.3, 0.4])
            _assert_pose_close(
                self, box["pose"], [0.5, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0]
            )

    def test_full_scene_round_trip_preserves_all_elements(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = _build_full_scene(root)
            usda = UsdWriter().to_usda(scene)
            parsed = _native.parse_usda(usda)

            self.assertEqual(parsed.robot_name, "franka")
            self.assertEqual([link["name"] for link in parsed.links], ["link_a"])
            self.assertEqual(
                [sphere["name"] for sphere in parsed.spheres],
                ["sphere_a", "sphere_b"],
            )
            self.assertAlmostEqual(parsed.spheres[1]["radius"], 0.075, places=6)
            self.assertEqual(len(parsed.trajectories), 2)
            self.assertEqual(parsed.trajectories[1]["trajectory"], "plan")
            self.assertAlmostEqual(parsed.trajectories[1]["time_s"], 0.125, places=6)
            self.assertEqual(
                [item["kind"] for item in parsed.scene_objects],
                ["cuboid", "sphere", "mesh"],
            )
            _assert_vec_close(self, parsed.scene_objects[0]["dims"], [1.0, 2.0, 0.25])
            self.assertAlmostEqual(parsed.scene_objects[1]["radius"], 0.2, places=6)
            self.assertEqual(
                parsed.scene_objects[2]["mesh_path"], str(root / "fixture.obj")
            )

    def test_write_file_writes_parseable_temp_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = _build_link_box_scene(root)
            writer = UsdWriter()
            output = root / "scene.usda"

            writer.write_file(scene, output)
            self.assertTrue(output.is_file())
            text = output.read_text(encoding="utf-8")
            self.assertGreater(len(text), 0)
            self.assertEqual(text, writer.to_usda(scene))
            parsed = _native.parse_usda(text)
            self.assertEqual(parsed.robot_name, "franka")
            self.assertEqual(len(parsed.links), 1)
            self.assertEqual(len(parsed.scene_objects), 1)

            str_output = root / "scene_str.usda"
            writer.write_file(scene, str(str_output))
            self.assertEqual(str_output.read_text(encoding="utf-8"), text)

    def test_empty_scene_round_trip(self) -> None:
        scene = ViewerScene.builder("empty_robot").build()
        usda = UsdWriter().to_usda(scene)
        self.assertTrue(usda.startswith("#usda 1.0"))
        parsed = _native.parse_usda(usda)
        self.assertEqual(parsed.robot_name, "empty_robot")
        self.assertEqual(parsed.links, [])
        self.assertEqual(parsed.spheres, [])
        self.assertEqual(parsed.trajectories, [])
        self.assertEqual(parsed.scene_objects, [])

    def test_new_and_use_float_option(self) -> None:
        writer = UsdWriter(use_float=False)
        self.assertFalse(writer.use_float)
        self.assertTrue(writer.new().use_float)
        clone = writer.new(use_float=False)
        self.assertFalse(clone.use_float)
        with tempfile.TemporaryDirectory() as directory:
            scene = _build_link_box_scene(Path(directory))
            self.assertEqual(clone.to_usda(scene), writer.to_usda(scene))
        with self.assertRaises(ValueError):
            UsdWriter(use_float="yes")

    def test_rejects_non_scene_arguments(self) -> None:
        writer = UsdWriter()
        with self.assertRaises(ValueError):
            writer.to_usda("not a scene")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "scene.usda"
            with self.assertRaises(ValueError):
                writer.write_file("not a scene", output)
            scene = ViewerScene.builder("robot").build()
            with self.assertRaises(ValueError):
                writer.write_file(scene, 123)

    def test_usd_core_only_methods_raise_not_implemented(self) -> None:
        self.assertEqual(
            viewer_module._USD_CORE_ONLY_METHODS,
            EXPECTED_USD_CORE_ONLY_METHODS,
        )
        writer = UsdWriter()
        for method_name in EXPECTED_USD_CORE_ONLY_METHODS:
            method = getattr(writer, method_name)
            self.assertTrue(callable(method), method_name)
            with self.subTest(method=method_name):
                with self.assertRaises(NotImplementedError) as raised:
                    method()
                message = str(raised.exception)
                self.assertIn(method_name, message)
                self.assertIn("usd-core", message)
                with self.assertRaises(NotImplementedError):
                    method("path.usd", flatten=True)
        self.assertNotIn("pxr", sys.modules)
        self.assertNotIn("usd_core", sys.modules)

    def test_serialization_never_imports_optional_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = _build_full_scene(root)
            writer = UsdWriter()
            writer.to_usda(scene)
            writer.write_file(scene, root / "scene.usda")
        for name in OPTIONAL_MODULES:
            self.assertNotIn(name, sys.modules)


class TestSceneBuilderValidation(unittest.TestCase):
    def test_empty_robot_name_raises_value_error(self) -> None:
        with self.assertRaises(ValueError) as raised:
            ViewerScene.builder("")
        self.assertIn("robot name", str(raised.exception))

    def test_invalid_names_raise_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            link_path = _mesh_file(Path(directory))
            builder = ViewerScene.builder("robot")
            with self.assertRaises(ValueError):
                builder.link("bad name", link_path, IDENTITY_POSE)
            with self.assertRaises(ValueError):
                builder.build()
            duplicate_builder = ViewerScene.builder("robot")
            duplicate_builder.link("good_link", link_path, IDENTITY_POSE)
            with self.assertRaises(ValueError):
                duplicate_builder.link("good_link", link_path, IDENTITY_POSE)
            with self.assertRaises(ValueError):
                duplicate_builder.build()

    def test_missing_mesh_path_raises_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.obj"
            with self.assertRaises(FileNotFoundError):
                ViewerScene.builder("robot").link("missing_link", missing, IDENTITY_POSE)
            builder = ViewerScene.builder("robot")
            with self.assertRaises(FileNotFoundError):
                builder.scene_mesh("missing_mesh", missing, IDENTITY_POSE)

    def test_invalid_pose_and_geometry_raise_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            link_path = _mesh_file(Path(directory))
            builder = ViewerScene.builder("robot")
            with self.assertRaises(ValueError):
                builder.link("link_0", link_path, [0.0, 0.0, 0.0])
            with self.assertRaises(ValueError):
                builder.sphere("sphere_0", 0.05, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            with self.assertRaises(ValueError):
                builder.trajectory_frame("plan", -1.0, IDENTITY_POSE)
            with self.assertRaises(ValueError):
                builder.cuboid("box", [0.2, 0.3], IDENTITY_POSE)
            with self.assertRaises(ValueError):
                builder.cuboid("box", [-0.2, 0.3, 0.4], IDENTITY_POSE)
            with self.assertRaises(ValueError):
                ViewerPose([0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
            with self.assertRaises(ValueError):
                ViewerPose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
            pose = ViewerPose([0.0, 0.0, 0.25], [1.0, 0.0, 0.0, 0.0])
            self.assertEqual(pose.as_list(), [0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0])
            fresh = ViewerScene.builder("robot")
            fresh.cuboid("box", [0.2, 0.3, 0.4], pose)
            parsed = _native.parse_usda(UsdWriter().to_usda(fresh.build()))
            _assert_vec_close(self, parsed.scene_objects[0]["dims"], [0.2, 0.3, 0.4])

    def test_invalid_output_directory_raises_os_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = ViewerScene.builder("robot").build()
            with self.assertRaises(OSError):
                UsdWriter().write_file(scene, root / "absent" / "scene.usda")

    def test_malformed_usda_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            _native.parse_usda('#usda 1.0\ndef Xform "World" {\n')


class TestViserVisualizer(unittest.TestCase):
    def test_missing_viser_raises_import_error_naming_viser(self) -> None:
        with mock.patch.dict(sys.modules, {"viser": None}):
            with self.assertRaises(ImportError) as raised:
                ViserVisualizer()
        message = str(raised.exception)
        self.assertIn("viser", message.lower())
        self.assertIn("pip install viser", message)

    def test_environment_without_viser_raises_import_error(self) -> None:
        if importlib.util.find_spec("viser") is not None:
            self.skipTest("viser is installed in this environment")
        with self.assertRaises(ImportError) as raised:
            ViserVisualizer()
        self.assertIn("viser", str(raised.exception).lower())
        self.assertNotIn("torch", sys.modules)

    def test_viser_available_does_not_raise_import_error(self) -> None:
        fake_viser = types.ModuleType("viser")
        with mock.patch.dict(sys.modules, {"viser": fake_viser}):
            with self.assertRaises(NotImplementedError) as raised:
                ViserVisualizer()
        message = str(raised.exception)
        self.assertIn("not implemented", message)
        self.assertIn("UsdWriter", message)
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main(verbosity=2)
