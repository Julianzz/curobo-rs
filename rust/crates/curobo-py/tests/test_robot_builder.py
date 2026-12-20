# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1-surface tests for curobo_py.robot_builder."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from curobo_py.robot_builder import RobotBuilder, RobotDebugger
from curobo_py.sphere_fit import SphereFitMetrics, SphereFitType

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[3]
CONTENT_ROOT = REPO_ROOT / "curobo" / "content"
ASSETS_ROOT = CONTENT_ROOT / "assets"
FRANKA_YML = CONTENT_ROOT / "configs" / "robot" / "franka.yml"
FRANKA_DESCRIPTION = ASSETS_ROOT / "robot" / "franka_description"
FRANKA_URDF = FRANKA_DESCRIPTION / "franka_panda.urdf"
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))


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
        module = sys.modules["curobo_py.robot_builder"]
        surface_module = SURFACE["modules"]["curobo.robot_builder"]
        self.assertEqual(list(module.__all__), surface_module["all"])
        expected_member_counts = {"RobotBuilder": 19, "RobotDebugger": 11}
        for symbol_name in surface_module["all"]:
            record = SURFACE["symbols"][f"curobo.robot_builder.{symbol_name}"]
            cls = getattr(module, symbol_name)
            self.assertTrue(inspect.isclass(cls), symbol_name)
            self.assertFalse(dataclasses.is_dataclass(cls), symbol_name)
            self.assertFalse(record.get("is_enum"), symbol_name)

            signature = inspect.signature(cls)
            expected_params = record["constructor"]["parameters"]
            actual_params = list(signature.parameters.values())
            self.assertEqual(
                [param.name for param in actual_params],
                [param["name"] for param in expected_params],
                f"{symbol_name}.__init__",
            )
            for expected, actual in zip(expected_params, actual_params):
                self.assertEqual(actual.kind.name, expected["kind"], expected["name"])
                if not expected["has_default"]:
                    self.assertIs(
                        actual.default, inspect.Parameter.empty, expected["name"]
                    )
                    continue
                default_desc = expected["default"]
                if default_desc.get("kind") == "literal":
                    self.assertTrue(
                        _literal_matches(actual.default, default_desc["python_type"]),
                        expected["name"],
                    )
                    self.assertEqual(actual.default, default_desc["value"], expected["name"])

            members = record["members"]
            self.assertEqual(len(members), expected_member_counts[symbol_name])
            for member_name, member in members.items():
                kind = member["kind"]
                if kind == "attribute":
                    declared = set()
                    for value in cls.__dict__.values():
                        if inspect.isfunction(value):
                            declared.update(value.__code__.co_names)
                    self.assertIn(member_name, declared, f"{symbol_name}.{member_name}")
                    continue
                raw = inspect.getattr_static(cls, member_name)
                if kind == "property":
                    self.assertIsInstance(raw, property, member_name)
                    self.assertEqual(
                        raw.fset is not None, bool(member.get("has_setter")), member_name
                    )
                    getter_params = list(
                        inspect.signature(raw.fget).parameters.values()
                    )[1:]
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


class TestRobotBuilder(_ContentTestCase):
    def test_from_config_reads_franka_and_round_trips_yaml_and_model(self) -> None:
        builder = RobotBuilder.from_config(str(FRANKA_YML))
        self.assertEqual(builder.urdf_path, "robot/franka_description/franka_panda.urdf")
        self.assertEqual(builder.asset_path, "robot/franka_description")
        self.assertEqual(builder.tool_frames, ["panda_hand"])
        self.assertEqual(builder.device_cfg.device, "cpu")
        self.assertGreater(builder.num_spheres, 0)
        self.assertIn("panda_link0", builder.collision_link_names)
        self.assertIn("panda_hand", builder.collision_spheres)
        self.assertIsNotNone(builder.collision_matrix)
        self.assertIn("panda_hand", builder.collision_matrix)
        self.assertEqual(builder.link_metrics, {})

        config = builder.build()
        self.assertEqual(config.base_link, "panda_link0")
        self.assertEqual(config.tool_frames, ["panda_hand"])
        config_dict = config.to_dict()
        self.assertEqual(config_dict["base_link"], "panda_link0")
        self.assertEqual(
            set(config_dict["collision_spheres"]), set(builder.collision_link_names)
        )
        self.assertEqual(
            config_dict["collision_spheres"]["panda_hand"],
            builder.collision_spheres["panda_hand"],
        )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "franka_roundtrip.yml"
            builder.save(config, str(output))
            self.assertTrue(output.is_file())
            text = output.read_text(encoding="utf-8")
            self.assertIn('"base_link": "panda_link0"', text)
            self.assertIn("kinematics", text)

            reloaded = RobotBuilder.from_config(str(output))
            self.assertEqual(reloaded.urdf_path, builder.urdf_path)
            self.assertEqual(reloaded.asset_path, builder.asset_path)
            self.assertEqual(reloaded.tool_frames, builder.tool_frames)
            self.assertEqual(reloaded.collision_spheres, builder.collision_spheres)
            self.assertEqual(reloaded.collision_matrix, builder.collision_matrix)
            self.assertEqual(reloaded.num_spheres, builder.num_spheres)

            rebuilt = reloaded.build()
            second = Path(directory) / "franka_roundtrip_second.yml"
            reloaded.save(rebuilt, str(second))
            first_hash = hashlib.sha256(output.read_bytes()).hexdigest()
            second_hash = hashlib.sha256(second.read_bytes()).hexdigest()
            self.assertEqual(first_hash, second_hash)

            debugger = RobotDebugger(str(output))
            self.assertEqual(debugger.robot_config.base_link, "panda_link0")
            self.assertEqual(debugger.robot_model.tool_frames, ["panda_hand"])
            self.assertEqual(
                debugger.robot_model.locked_joint_names,
                ["panda_finger_joint1", "panda_finger_joint2"],
            )

            xrdf = Path(directory) / "franka.xrdf"
            builder.save_xrdf(config, str(xrdf), "collision_model")
            xrdf_text = xrdf.read_text(encoding="utf-8")
            self.assertIn('"format": "xrdf"', xrdf_text)
            self.assertIn("collision_model", xrdf_text)
            xrdf_debugger = RobotDebugger.from_xrdf(
                str(xrdf),
                urdf_path=str(FRANKA_URDF),
                asset_path=str(FRANKA_DESCRIPTION),
            )
            self.assertEqual(xrdf_debugger.config_path, str(xrdf))
            self.assertEqual(xrdf_debugger.robot_config.base_link, "panda_link0")
            self.assertEqual(xrdf_debugger.robot_model.tool_frames, ["panda_hand"])
            self.assertEqual(
                xrdf_debugger.robot_model.joint_names, debugger.robot_model.joint_names
            )
            result = xrdf_debugger.check_default_joint_configuration_collision()
            self.assertIn("has_collision", result)

    def test_fit_refit_matrix_edits_and_model_reload(self) -> None:
        builder = RobotBuilder(
            str(FRANKA_URDF), str(FRANKA_DESCRIPTION), tool_frames=["panda_hand"]
        )
        self.assertEqual(builder.urdf_path, "robot/franka_description/franka_panda.urdf")
        self.assertEqual(builder.asset_path, "robot/franka_description")
        self.assertIsNone(builder.collision_spheres)
        self.assertIsNone(builder.collision_matrix)
        self.assertEqual(builder.num_spheres, 0)
        self.assertEqual(builder.link_metrics, {})

        fitted = builder.fit_collision_spheres(
            fit_type=SphereFitType.VOXEL,
            sphere_density=0.05,
            use_collision_mesh=True,
            compute_metrics=True,
        )
        self.assertEqual(set(fitted), set(builder.collision_spheres))
        self.assertIn("panda_link0", fitted)
        self.assertIn("panda_hand", fitted)
        self.assertIn("panda_leftfinger", fitted)
        self.assertEqual(
            builder.num_spheres, sum(len(spheres) for spheres in fitted.values())
        )
        for spheres in fitted.values():
            self.assertGreaterEqual(len(spheres), 1)
            for sphere in spheres:
                self.assertEqual(len(sphere["center"]), 3)
                self.assertGreater(sphere["radius"], 0.0)
        self.assertEqual(set(builder.link_metrics), set(fitted))
        metrics = builder.link_metrics["panda_hand"]
        self.assertIsInstance(metrics, SphereFitMetrics)
        self.assertEqual(metrics.num_spheres, len(fitted["panda_hand"]))
        self.assertGreaterEqual(metrics.coverage, 0.0)
        self.assertLessEqual(metrics.coverage, 1.0)

        before = builder.num_spheres
        hand_before = len(fitted["panda_hand"])
        refit = builder.refit_link_spheres(
            "panda_hand",
            num_spheres=2,
            use_collision_mesh=True,
            iterations=2,
            compute_metrics=True,
        )
        self.assertEqual(len(refit), 2)
        self.assertEqual(builder.collision_spheres["panda_hand"], refit)
        self.assertEqual(builder.num_spheres, before - hand_before + 2)
        self.assertEqual(builder.link_metrics["panda_hand"].num_spheres, 2)
        refit_voxel = builder.refit_link_spheres(
            "panda_hand",
            num_spheres=1,
            fit_type=SphereFitType.VOXEL,
            use_collision_mesh=True,
        )
        self.assertEqual(len(refit_voxel), 1)

        builder.add_collision_ignore("panda_link0", ["panda_link7"])
        self.assertIn("panda_link7", builder.collision_matrix["panda_link0"])
        builder.remove_collision_ignore("panda_link0", ["panda_link7"])
        self.assertNotIn("panda_link7", builder.collision_matrix["panda_link0"])

        matrix = builder.compute_collision_matrix(
            prune_collisions=True,
            num_samples=8,
            batch_size=4,
            seed=7,
            custom_ignore={"panda_link0": ["panda_link3"]},
        )
        self.assertIsInstance(matrix, dict)
        self.assertIn("panda_link3", matrix["panda_link0"])
        self.assertIn("panda_link1", matrix["panda_link0"])

        config = builder.build()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "fitted.yml"
            builder.save(config, str(output))
            reloaded = RobotBuilder.from_config(str(output))
            self.assertEqual(reloaded.collision_spheres, builder.collision_spheres)
            self.assertEqual(reloaded.collision_matrix, builder.collision_matrix)
            debugger = RobotDebugger(str(output))
            self.assertEqual(debugger.robot_model.joint_names[0], "panda_joint1")
            self.assertEqual(
                len(debugger.robot_model.joint_names), 9
            )

    def test_malformed_inputs_fail_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing_urdf = Path(directory) / "absent.urdf"
            with self.assertRaises(FileNotFoundError) as context:
                RobotBuilder(str(missing_urdf))
            self.assertIn("absent.urdf", str(context.exception))

            no_urdf = Path(directory) / "no_urdf.yml"
            no_urdf.write_text(
                "kinematics:\n  base_link: base\n  tool_frames: [tip]\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as context:
                RobotBuilder.from_config(str(no_urdf))
            self.assertIn("urdf_path", str(context.exception))

            bad_config = Path(directory) / "bad.yml"
            bad_config.write_text(
                "kinematics:\n  base_link: base\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError) as context:
                RobotBuilder.from_config(str(bad_config))
            self.assertIn("tool_frames", str(context.exception))

            with self.assertRaises(FileNotFoundError):
                RobotBuilder.from_config(str(Path(directory) / "missing.yml"))

            with mock.patch.dict(
                os.environ, {"CUROBO_CONTENT_ROOT": str(Path(directory) / "empty")}
            ):
                with self.assertRaises(FileNotFoundError) as context:
                    RobotBuilder.from_config("franka.yml")
                self.assertIn("CUROBO_CONTENT_ROOT", str(context.exception))

        builder = RobotBuilder(str(FRANKA_URDF), str(FRANKA_DESCRIPTION))
        with self.assertRaises(ValueError) as context:
            builder.compute_collision_matrix(num_samples=2, batch_size=2)
        self.assertIn("fit_collision_spheres", str(context.exception))

        with self.assertRaises(ValueError) as context:
            builder.fit_collision_spheres(use_collision_mesh=False, iterations=1)
        self.assertIn(".dae", str(context.exception))
        self.assertIn("use_collision_mesh", str(context.exception))

        with self.assertRaises(ValueError) as context:
            builder.fit_collision_spheres(
                use_collision_mesh=True,
                iterations=1,
                clip_links={"panda_hand": ("w", 0.0)},
            )
        self.assertIn("Invalid clip axis", str(context.exception))

        with self.assertRaises(NotImplementedError) as context:
            builder.fit_collision_spheres(
                fit_type=SphereFitType.SURFACE,
                use_collision_mesh=True,
            )
        self.assertIn("SURFACE", str(context.exception))

        builder.fit_collision_spheres(
            fit_type=SphereFitType.VOXEL,
            sphere_density=0.05,
            use_collision_mesh=True,
        )
        with self.assertRaises(ValueError) as context:
            builder.refit_link_spheres("not_a_link", use_collision_mesh=True)
        self.assertIn("not_a_link", str(context.exception))
        with self.assertRaises(ValueError) as context:
            builder.add_collision_ignore("panda_link0", ["not_a_link"])
        self.assertIn("not_a_link", str(context.exception))
        with self.assertRaises(ValueError) as context:
            builder.add_collision_ignore("panda_link0", ["panda_link0"])
        self.assertIn("itself", str(context.exception))
        with self.assertRaises(ValueError) as context:
            builder.remove_collision_ignore("not_a_link", ["panda_link1"])
        self.assertIn("not_a_link", str(context.exception))
        with self.assertRaises(ValueError) as context:
            builder.compute_collision_matrix(
                num_samples=2, batch_size=2, custom_ignore={"panda_link0": ["bad"]}
            )
        self.assertIn("bad", str(context.exception))

        with self.assertRaises((TypeError, ValueError)):
            builder.save(object(), "/tmp/never-written.yml")
        with self.assertRaises((TypeError, ValueError)):
            builder.save_xrdf(object(), "/tmp/never-written.xrdf")

    def test_api_surface_visualize_requires_viser(self) -> None:
        builder = RobotBuilder(str(FRANKA_URDF), str(FRANKA_DESCRIPTION))
        if _has_viser():
            self.skipTest("viser is installed in this environment")
        with self.assertRaises(ImportError) as context:
            builder.visualize()
        self.assertIn("viser", str(context.exception))
        debugger = RobotDebugger(str(FRANKA_YML))
        with self.assertRaises(ImportError) as context:
            debugger.visualize_collision_at_config([0.0] * 7)
        self.assertIn("viser", str(context.exception))


def _has_viser() -> bool:
    try:
        import viser  # noqa: F401
    except ImportError:
        return False
    return True


class TestRobotDebugger(_ContentTestCase):
    def test_collision_checks_stats_and_sampling(self) -> None:
        debugger = RobotDebugger(str(FRANKA_YML))
        self.assertEqual(debugger.config_path, str(FRANKA_YML))
        self.assertEqual(debugger.device_cfg.device, "cpu")
        self.assertEqual(debugger.robot_config.base_link, "panda_link0")
        self.assertEqual(debugger.robot_model.base_link, "panda_link0")
        self.assertEqual(
            debugger.robot_model.joint_names,
            [
                "panda_joint1",
                "panda_joint2",
                "panda_joint3",
                "panda_joint4",
                "panda_joint5",
                "panda_joint6",
                "panda_joint7",
            ],
        )
        self.assertEqual(
            debugger.robot_model.locked_joint_names,
            ["panda_finger_joint1", "panda_finger_joint2"],
        )
        self.assertEqual(debugger.robot_model.dof, 7)
        self.assertGreater(debugger.robot_model.num_spheres, 0)

        default_result = debugger.check_default_joint_configuration_collision()
        self.assertEqual(
            set(default_result),
            {
                "has_collision",
                "num_colliding_pairs",
                "colliding_pairs",
                "max_penetration",
                "distances",
            },
        )
        self.assertIsInstance(default_result["has_collision"], bool)
        self.assertIsInstance(default_result["num_colliding_pairs"], int)
        self.assertIsInstance(default_result["colliding_pairs"], list)
        self.assertIsInstance(default_result["max_penetration"], float)
        self.assertIsInstance(default_result["distances"], dict)
        self.assertEqual(
            default_result["has_collision"],
            default_result["num_colliding_pairs"] > 0,
        )
        if default_result["has_collision"]:
            self.assertEqual(
                len(default_result["colliding_pairs"]),
                len(default_result["distances"]),
            )

        default_position = [0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8]
        explicit = debugger.check_collision_at_config(default_position)
        self.assertEqual(explicit, default_result)
        numpy_result = debugger.check_collision_at_config(
            np.array(default_position, dtype=np.float32)
        )
        self.assertEqual(numpy_result, default_result)

        with self.assertRaises(ValueError) as context:
            debugger.check_collision_at_config([0.0] * 3)
        self.assertIn("7 elements", str(context.exception))
        with self.assertRaises(ValueError) as context:
            debugger.check_collision_at_config([0.0] * 6 + [float("nan")])
        self.assertIn("non-finite", str(context.exception))

        sample = debugger.sample_collision_checks(
            num_samples=8, batch_size=4, seed=1
        )
        self.assertEqual(sample["total_samples"], 8)
        self.assertEqual(sample["collision_count"], 0)
        self.assertEqual(sample["collision_rate"], 0.0)
        self.assertEqual(sample["frequent_collisions"], [])

        sampled_big = debugger.sample_collision_checks(
            num_samples=32, batch_size=8, seed=5
        )
        self.assertEqual(sampled_big["total_samples"], 32)
        self.assertGreaterEqual(sampled_big["collision_count"], 0)
        self.assertLessEqual(sampled_big["collision_count"], 32)
        self.assertAlmostEqual(
            sampled_big["collision_rate"],
            sampled_big["collision_count"] / 32 * 100.0,
            places=4,
        )
        counts = [count for _, count in sampled_big["frequent_collisions"]]
        self.assertEqual(counts, sorted(counts, reverse=True))
        for pair, count in sampled_big["frequent_collisions"]:
            self.assertEqual(len(pair), 2)
            self.assertIsInstance(pair[0], str)
            self.assertIsInstance(pair[1], str)
            self.assertGreaterEqual(count, 1)

        never = debugger.find_never_colliding_pairs(
            num_samples=4, batch_size=2, seed=1
        )
        self.assertIsInstance(never, list)
        self.assertGreater(len(never), 0)
        for pair in never:
            self.assertEqual(len(pair), 2)
            self.assertIsInstance(pair[0], str)
            self.assertIsInstance(pair[1], str)

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            result = debugger.print_collision_matrix_stats()
        self.assertIsNone(result)
        output = buffer.getvalue()
        self.assertIn("Collision Matrix Statistics:", output)
        self.assertIn("Total spheres:", output)
        self.assertIn("Total possible pairs:", output)
        self.assertIn("Checked pairs:", output)
        self.assertIn("Ignored pairs:", output)
        self.assertIn("Checking:", output)
        self.assertIn("Collision links:", output)

    def test_debugger_failures(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                RobotDebugger(str(Path(directory) / "missing.yml"))
            with self.assertRaises(FileNotFoundError):
                RobotDebugger.from_xrdf(
                    str(Path(directory) / "missing.xrdf"),
                    urdf_path=str(FRANKA_URDF),
                )
            with self.assertRaises(ValueError) as context:
                RobotDebugger.from_xrdf(str(Path(directory) / "robot.xrdf"))
            self.assertIn("urdf_path", str(context.exception))
        debugger = RobotDebugger(str(FRANKA_YML))
        with self.assertRaises(ValueError):
            debugger.sample_collision_checks(num_samples=0)
        with self.assertRaises(ValueError):
            debugger.find_never_colliding_pairs(batch_size=0)
        with self.assertRaises(ValueError):
            RobotDebugger(str(FRANKA_YML), device_cfg=object())


class TestOptionalDependencies(unittest.TestCase):
    def test_robot_builder_imports_no_optional_dependencies(self) -> None:
        code = "\n".join(
            [
                "import sys",
                f"from curobo_py.robot_builder import RobotBuilder, RobotDebugger",
                f"builder = RobotBuilder.from_config({str(FRANKA_YML)!r})",
                "config = builder.build()",
                f"debugger = RobotDebugger({str(FRANKA_YML)!r})",
                "debugger.check_default_joint_configuration_collision()",
                "blocked = [",
                "    name",
                "    for name in ('trimesh', 'tqdm', 'torch', 'scipy', 'yaml')",
                "    if name in sys.modules",
                "]",
                "assert not blocked, blocked",
                "print('ok')",
            ]
        )
        env = os.environ.copy()
        env["CUROBO_CONTENT_ROOT"] = str(CONTENT_ROOT)
        completed = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("ok", completed.stdout)


if __name__ == "__main__":
    unittest.main()
