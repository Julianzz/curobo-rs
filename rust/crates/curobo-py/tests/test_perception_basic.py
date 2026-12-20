# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1-surface tests for curobo_py.perception T27 bindings."""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from curobo_py import perception
from curobo_py.config_io import load_yaml
from curobo_py.content import get_robot_path
from curobo_py.perception import (
    FilterDepth,
    FilterDepthConfig,
    RobotMesh,
    RobotSegmenter,
    SemanticFilter,
)
from curobo_py.types import CameraObservation, DeviceCfg, JointState, Pose

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[3]
CONTENT_ROOT = REPO_ROOT / "curobo" / "content"
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))
T27_SYMBOLS = ("FilterDepth", "RobotMesh", "RobotSegmenter", "SemanticFilter")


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
    if python_type == "tuple":
        return isinstance(value, tuple)
    if python_type == "list":
        return isinstance(value, list)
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
    def test_module_exports_t27_symbols_and_hides_config(self) -> None:
        for name in T27_SYMBOLS:
            self.assertIn(name, perception.__all__)
            self.assertTrue(inspect.isclass(getattr(perception, name)), name)
        self.assertNotIn("FilterDepthConfig", perception.__all__)
        self.assertIs(perception.FilterDepthConfig, FilterDepthConfig)

    def test_class_members_match_t1(self) -> None:
        for symbol in T27_SYMBOLS:
            record = SURFACE["symbols"][f"curobo.perception.{symbol}"]
            cls = getattr(perception, symbol)
            self.assertTrue(inspect.isclass(cls), symbol)
            self.assertEqual(dataclasses.is_dataclass(cls), bool(record["dataclass"]), symbol)
            constructor = record["constructor"]
            actual_params = list(inspect.signature(cls).parameters.values())
            expected_params = constructor["parameters"]
            self.assertEqual(
                [param.name for param in actual_params],
                [param["name"] for param in expected_params],
                symbol,
            )
            for actual, expected in zip(actual_params, expected_params):
                self.assertEqual(
                    actual.default is inspect.Parameter.empty,
                    not expected["has_default"],
                    f"{symbol}.{expected['name']}",
                )
                default = expected.get("default")
                if isinstance(default, dict) and default.get("kind") == "literal":
                    self.assertTrue(
                        _literal_matches(actual.default, default["python_type"])
                        and actual.default == default["value"],
                        f"{symbol}.{expected['name']} default {actual.default!r} != {default['value']!r}",
                    )
            for member_name, member in record["members"].items():
                kind = member["kind"]
                if member.get("is_dataclass_field"):
                    self.assertIn(
                        member_name,
                        {field.name for field in dataclasses.fields(cls)},
                        f"{symbol}.{member_name}",
                    )
                    continue
                if kind == "property":
                    self.assertIsInstance(
                        inspect.getattr_static(cls, member_name),
                        property,
                        f"{symbol}.{member_name}",
                    )
                elif kind == "staticmethod":
                    self.assertIsInstance(
                        inspect.getattr_static(cls, member_name),
                        staticmethod,
                        f"{symbol}.{member_name}",
                    )
                elif kind in ("method", "classmethod"):
                    self.assertTrue(callable(getattr(cls, member_name)), f"{symbol}.{member_name}")
                    actual = list(
                        inspect.signature(getattr(cls, member_name)).parameters
                    )
                    if member.get("implicit_parameter") == "self":
                        self.assertEqual(actual[0], "self", f"{symbol}.{member_name}")
                        actual = actual[1:]
                    self.assertEqual(
                        actual,
                        [param["name"] for param in member.get("parameters", [])],
                        f"{symbol}.{member_name}",
                    )
                else:
                    self.assertTrue(
                        hasattr(cls, member_name)
                        or f"self.{member_name}" in inspect.getsource(cls.__init__),
                        f"{symbol}.{member_name}: expected attribute (kind={kind})",
                    )

    def test_semantic_filter_dataclass_fields_match_t1(self) -> None:
        record = SURFACE["symbols"]["curobo.perception.SemanticFilter"]
        self.assertTrue(record["dataclass"]["frozen"])
        fields = list(dataclasses.fields(SemanticFilter))
        self.assertEqual(
            [field.name for field in fields],
            [field["name"] for field in record["dataclass"]["fields"]],
        )
        for field, expected in zip(fields, record["dataclass"]["fields"]):
            if expected["has_default"]:
                default = expected["default"]
                self.assertEqual(field.default, default["value"], field.name)
                self.assertTrue(
                    _literal_matches(field.default, default["python_type"]), field.name
                )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            SemanticFilter(np.array([1.0, 0.0], dtype=np.float32), min_similarity=0.5).mode = "exclude"  # type: ignore[misc]


class TestFilterDepth(unittest.TestCase):
    def test_constructor_defaults_and_device_policy(self) -> None:
        signature = inspect.signature(FilterDepth)
        self.assertEqual(signature.parameters["bilateral_sigma_spatial"].default, 10.0)
        self.assertEqual(signature.parameters["bilateral_sigma_depth"].default, 0.1)
        self.assertEqual(signature.parameters["device"].default, "cuda")
        config_defaults = FilterDepthConfig()
        self.assertEqual(config_defaults.bilateral_sigma_spatial, 2.0)
        self.assertEqual(config_defaults.bilateral_sigma_depth, 0.05)
        with self.assertRaises(RuntimeError) as context:
            FilterDepth((4, 4))
        self.assertIn("cuda", str(context.exception).lower())
        metal = FilterDepth((4, 4), device="metal")
        self.assertEqual(metal.device, "metal")
        cpu = FilterDepth((4, 4), device="cpu")
        self.assertEqual(cpu.device, "cpu")
        self.assertEqual(cpu.image_shape, (4, 4))
        self.assertEqual(cpu.num_batch, 1)
        self.assertEqual(cpu.config.bilateral_sigma_spatial, 10.0)
        self.assertEqual(cpu.config.bilateral_sigma_depth, 0.1)

    def test_synthetic_depth_invalid_sample_rule(self) -> None:
        depth = np.zeros((1, 8, 8), dtype=np.float32)
        depth[0, :, :] = np.float32(0.0)
        depth[0, 2:6, 2:6] = np.float32(1.25)
        depth[0, 0, 0] = np.float32(0.05)  # below minimum
        depth[0, 0, 1] = np.float32(20.0)  # above maximum
        depth[0, 0, 2] = np.float32(-1.0)  # negative
        depth_filter = FilterDepth(
            (8, 8),
            depth_minimum_distance=0.2,
            depth_maximum_distance=10.0,
            flying_pixel_threshold=None,
            bilateral_kernel_size=None,
            device="cpu",
        )
        filtered, valid = depth_filter(depth)
        self.assertEqual(filtered.shape, (1, 8, 8))
        self.assertEqual(valid.shape, (1, 8, 8))
        self.assertEqual(filtered.dtype, np.float32)
        self.assertEqual(valid.dtype, np.bool_)
        # Invalid samples (zero, out of range) are rejected and zeroed.
        for row, col in ((0, 0), (0, 1), (0, 2), (0, 7), (7, 7)):
            self.assertFalse(bool(valid[0, row, col]), (row, col))
            self.assertEqual(float(filtered[0, row, col]), 0.0, (row, col))
        # The constant valid plateau survives exactly.
        self.assertTrue(bool(valid[0, 3, 3]))
        self.assertTrue(bool(valid[0, 2:6, 2:6].all()))
        np.testing.assert_allclose(filtered[0, 2:6, 2:6], np.float32(1.25))
        self.assertTrue(bool(valid[0, 2:6, 2:6].all()))

    def test_output_buffers_and_fresh_shape_fallback(self) -> None:
        depth_filter = FilterDepth((4, 4), device="cpu")
        depth = np.ones((1, 4, 4), dtype=np.float32)
        depth[0, 0, 0] = np.float32(0.0)
        depth_out = np.zeros((1, 4, 4), dtype=np.float32)
        mask_out = np.zeros((1, 4, 4), dtype=bool)
        filtered, valid = depth_filter(depth, depth_out=depth_out, valid_mask_out=mask_out)
        self.assertIs(filtered, depth_out)
        self.assertIs(valid, mask_out)
        self.assertEqual(float(depth_out[0, 0, 0]), 0.0)
        self.assertFalse(bool(mask_out[0, 0, 0]))
        self.assertEqual(float(depth_out[0, 2, 2]), 1.0)
        # A batch/shape different from the preallocated shape uses fresh buffers.
        batch = np.ones((2, 3, 3), dtype=np.float32)
        batch[1, 2, 2] = np.float32(0.0)
        filtered_batch, mask_batch = depth_filter(batch)
        self.assertEqual(filtered_batch.shape, (2, 3, 3))
        self.assertTrue(bool(mask_batch[0].all()))
        self.assertFalse(bool(mask_batch[1, 2, 2]))
        self.assertEqual(float(filtered_batch[1, 2, 2]), 0.0)

    def test_invalid_inputs_raise_value_error(self) -> None:
        depth_filter = FilterDepth((4, 4), device="cpu")
        with self.assertRaises(ValueError):
            depth_filter(np.ones((4, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            depth_filter(np.ones((2, 4, 4), dtype=np.float32), depth_out=np.zeros((1, 4, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            depth_filter(np.ones((1, 4, 4), dtype=np.float32), valid_mask_out=np.zeros((1, 4, 5), dtype=bool))
        bad = np.ones((1, 4, 4), dtype=np.float32)
        bad[0, 1, 1] = np.float32(np.nan)
        with self.assertRaises(ValueError):
            depth_filter(bad)
        inf = np.ones((1, 4, 4), dtype=np.float32)
        inf[0, 2, 2] = np.float32(np.inf)
        with self.assertRaises(ValueError):
            depth_filter(inf)
        with self.assertRaises(ValueError):
            FilterDepth((0, 4), device="cpu")
        with self.assertRaises(ValueError):
            FilterDepth((4, 4), depth_minimum_distance=2.0, depth_maximum_distance=1.0, device="cpu")

    def test_update_config_and_from_config(self) -> None:
        depth_filter = FilterDepth(
            (4, 4),
            depth_minimum_distance=0.1,
            depth_maximum_distance=10.0,
            flying_pixel_threshold=0.5,
            bilateral_kernel_size=None,
            device="cpu",
        )
        depth = np.full((1, 4, 4), np.float32(1.0), dtype=np.float32)
        self.assertTrue(bool(depth_filter(depth)[1].all()))
        depth_filter.update_config(depth_minimum_distance=2.0)
        self.assertEqual(float(depth_filter.config.depth_minimum_distance), 2.0)
        mask = depth_filter(depth)[1]
        self.assertFalse(bool(mask.any()))
        depth_filter.update_config(depth_minimum_distance=0.1, flying_pixel_threshold=0)
        self.assertIsNone(depth_filter.config.flying_pixel_threshold)
        self.assertTrue(bool(depth_filter(depth)[1].all()))
        depth_filter.update_config(bilateral_sigma_depth=0.25)
        self.assertEqual(float(depth_filter.config.bilateral_sigma_depth), 0.25)
        with self.assertRaises(ValueError):
            depth_filter.update_config(depth_minimum_distance=20.0)
        self.assertEqual(float(depth_filter.config.depth_minimum_distance), 0.1)

        config = FilterDepthConfig(
            depth_minimum_distance=0.2,
            depth_maximum_distance=5.0,
            flying_pixel_threshold=None,
            bilateral_kernel_size=3,
            bilateral_sigma_spatial=4.0,
            bilateral_sigma_depth=0.2,
        )
        built = FilterDepth.from_config(config, (4, 4), device="cpu", num_batch=2)
        self.assertEqual(built.config, config)
        self.assertEqual(built.num_batch, 2)
        self.assertEqual(built.image_shape, (4, 4))
        with self.assertRaises(ValueError):
            FilterDepth.from_config({"depth_minimum_distance": 0.1}, (4, 4), device="cpu")  # type: ignore[arg-type]


class TestSemanticFilter(unittest.TestCase):
    def test_selection_modes(self) -> None:
        features = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.8, 0.6, 0.0],
            ],
            dtype=np.float32,
        )
        similarity = SemanticFilter(np.array([1.0, 0.0, 0.0], dtype=np.float32), min_similarity=0.9)
        selected = perception._semantic_select(similarity, features)
        self.assertEqual(selected.dtype, np.bool_)
        self.assertEqual(selected.tolist(), [True, False, False])
        excluded = SemanticFilter(
            np.array([0.0, 1.0, 0.0], dtype=np.float32), mode="exclude", min_similarity=0.9
        )
        self.assertEqual(perception._semantic_select(excluded, features).tolist(), [True, False, True])
        argmax = SemanticFilter(np.array([0.0, 0.0, 1.0], dtype=np.float32), require_argmax=True)
        probe = np.array([[0.1, 0.2, 0.3], [0.5, 0.2, 0.1]], dtype=np.float32)
        self.assertEqual(perception._semantic_select(argmax, probe).tolist(), [True, False])
        empty = perception._semantic_select(similarity, np.zeros((0, 3), dtype=np.float32))
        self.assertEqual(empty.shape, (0,))

    def test_validation(self) -> None:
        target = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self.assertEqual(int(SemanticFilter(np.array([3.0, 4.0], dtype=np.float32), min_similarity=0.5).target.shape[0]), 2)
        with self.assertRaises(ValueError):
            SemanticFilter(np.ones((1, 3), dtype=np.float32), min_similarity=0.5)
        with self.assertRaises(ValueError):
            SemanticFilter(np.zeros((0,), dtype=np.float32), min_similarity=0.5)
        with self.assertRaises(ValueError):
            SemanticFilter(np.array([np.nan, 0.0], dtype=np.float32), min_similarity=0.5)
        with self.assertRaises(ValueError):
            SemanticFilter(target, mode="both", min_similarity=0.5)
        with self.assertRaises(TypeError):
            SemanticFilter(target, min_similarity=0.5, require_argmax=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SemanticFilter(target)
        with self.assertRaises(ValueError):
            SemanticFilter(target, min_similarity=1.5)
        with self.assertRaises(ValueError):
            SemanticFilter(np.zeros((3,), dtype=np.float32), min_similarity=0.5)
        semantic = SemanticFilter(target, min_similarity=0.5)
        with self.assertRaises(ValueError):
            perception._semantic_select(semantic, np.ones((4, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            perception._semantic_select(semantic, np.array([[1.0, 0.0, np.nan]], dtype=np.float32))
        with self.assertRaises(ValueError):
            perception._semantic_select(object(), np.ones((1, 3), dtype=np.float32))  # type: ignore[arg-type]


class TestRobotSegmenter(_ContentTestCase):
    def _segmented_observation(self) -> tuple[RobotSegmenter, JointState, CameraObservation, int, int]:
        segmenter = RobotSegmenter.from_robot_file("franka.yml")
        kinematics = segmenter.kinematics
        joint_state = JointState.from_position(
            np.zeros(len(kinematics.joint_names), dtype=np.float32),
            joint_names=kinematics.joint_names,
        )
        spheres = kinematics.compute_kinematics(joint_state).robot_spheres[0, 0]
        valid = spheres[spheres[:, 3] >= 0.0]
        center = valid[np.argmin(np.abs(valid[:, 2] - np.float32(0.5)))]
        pose = Pose.from_list(
            [
                1.0,
                0.0,
                0.5,
                float(np.cos(np.float32(-np.pi / 4.0))),
                0.0,
                float(np.sin(np.float32(-np.pi / 4.0))),
                0.0,
            ]
        )
        camera_point = pose.inverse().transform_points(center[:3].reshape(1, 3))[0]
        height = width = 16
        fx = fy = np.float32(16.0)
        cx = cy = np.float32(8.0)
        intrinsics = np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32
        )
        column = int(round(float(fx * camera_point[0] / camera_point[2] + cx)))
        row = int(round(float(fy * camera_point[1] / camera_point[2] + cy)))
        depth = np.zeros((1, height, width), dtype=np.float32)
        depth[0, row, column] = np.float32(camera_point[2])
        depth[0, 0, 0] = np.float32(3.0)  # far background pixel
        observation = CameraObservation(
            depth_image=depth,
            intrinsics=intrinsics,
            pose=pose,
            depth_to_meter=1.0,
        )
        return segmenter, joint_state, observation, row, column

    def test_from_robot_file_attributes_and_fk_mask(self) -> None:
        segmenter, joint_state, observation, row, column = self._segmented_observation()
        self.assertEqual(segmenter.base_link, "panda_link0")
        self.assertEqual(segmenter.kinematics.base_link, "panda_link0")
        self.assertEqual(len(segmenter.kinematics.joint_names), 7)
        self.assertEqual(segmenter.distance_threshold, 0.05)
        self.assertIsInstance(segmenter.device_cfg, DeviceCfg)
        self.assertFalse(segmenter.ready)
        mask, filtered = segmenter.get_robot_mask(observation, joint_state)
        self.assertEqual(mask.shape, (1, 16, 16))
        self.assertEqual(mask.dtype, np.bool_)
        self.assertEqual(filtered.shape, (1, 16, 16))
        self.assertEqual(filtered.dtype, np.float32)
        self.assertTrue(bool(mask[0, row, column]))
        self.assertEqual(float(filtered[0, row, column]), 0.0)
        self.assertFalse(bool(mask[0, 0, 0]))
        self.assertEqual(float(filtered[0, 0, 0]), 3.0)
        self.assertEqual(int(mask.sum()), 1)
        self.assertTrue(segmenter.ready)
        # Active-joint entry point returns the same mask.
        active_mask, active_filtered = segmenter.get_robot_mask_from_active_js(
            observation, joint_state
        )
        np.testing.assert_array_equal(mask, active_mask)
        np.testing.assert_array_equal(filtered, active_filtered)

    def test_pointcloud_and_camera_projection(self) -> None:
        segmenter, _, observation, row, column = self._segmented_observation()
        points = segmenter.get_pointcloud_from_depth(observation)
        self.assertTrue(segmenter.ready)
        self.assertEqual(points.shape, (1, 16 * 16, 3))
        self.assertEqual(points.dtype, np.float32)
        np.testing.assert_allclose(
            points[0, row * 16 + column], np.array([0.0, 0.0, 1.0], dtype=np.float32), atol=1e-4
        )
        self.assertIsNone(segmenter.update_camera_projection(observation))
        self.assertTrue(segmenter.ready)

    def test_batch_of_frames(self) -> None:
        segmenter, joint_state, observation, row, column = self._segmented_observation()
        depth = np.concatenate(
            [observation.depth_image, observation.depth_image * np.float32(1.0)], axis=0
        )
        batch_observation = CameraObservation(
            depth_image=depth,
            intrinsics=observation.intrinsics,
            pose=observation.pose,
            depth_to_meter=observation.depth_to_meter,
        )
        mask, filtered = segmenter.get_robot_mask(batch_observation, joint_state)
        self.assertEqual(mask.shape, (2, 16, 16))
        self.assertTrue(bool(mask[0, row, column]) and bool(mask[1, row, column]))
        self.assertEqual(float(filtered[0, row, column]), 0.0)
        self.assertEqual(float(filtered[1, row, column]), 0.0)

    def test_dict_robot_file_and_sphere_buffer(self) -> None:
        robot_dict = load_yaml(str(get_robot_path("franka.yml")))
        base = RobotSegmenter.from_robot_file(robot_dict)
        buffered = RobotSegmenter.from_robot_file("franka.yml", collision_sphere_buffer=0.01)
        self.assertEqual(base.base_link, buffered.base_link)
        self.assertEqual(base.kinematics.joint_names, buffered.kinematics.joint_names)
        joint_state = JointState.from_position(
            np.zeros(7, dtype=np.float32), joint_names=base.kinematics.joint_names
        )
        base_spheres = base.kinematics.compute_kinematics(joint_state).robot_spheres[0, 0]
        buffered_spheres = buffered.kinematics.compute_kinematics(joint_state).robot_spheres[0, 0]
        radius_delta = buffered_spheres[:, 3] - base_spheres[:, 3]
        np.testing.assert_allclose(radius_delta, np.float32(0.01), atol=1e-5)
        direct = RobotSegmenter(base.kinematics, distance_threshold=0.02)
        self.assertEqual(direct.distance_threshold, 0.02)
        self.assertIs(direct.kinematics, base.kinematics)

    def test_invalid_inputs_raise(self) -> None:
        segmenter, joint_state, observation, _, _ = self._segmented_observation()
        with self.assertRaises(ValueError):
            segmenter.get_robot_mask(
                CameraObservation(
                    depth_image=observation.depth_image[0],
                    intrinsics=observation.intrinsics,
                    pose=observation.pose,
                    depth_to_meter=1.0,
                ),
                joint_state,
            )
        bad = np.array(observation.depth_image, dtype=np.float32, copy=True)
        bad[0, 1, 1] = np.float32(np.nan)
        with self.assertRaises(ValueError):
            segmenter.get_robot_mask(
                CameraObservation(
                    depth_image=bad,
                    intrinsics=observation.intrinsics,
                    pose=observation.pose,
                    depth_to_meter=1.0,
                ),
                joint_state,
            )
        with self.assertRaises(ValueError):
            segmenter.get_robot_mask(
                observation, JointState.from_position(np.zeros(3, dtype=np.float32))
            )
        with self.assertRaises(ValueError):
            segmenter.get_robot_mask(
                observation,
                JointState.from_position(np.full(7, np.nan, dtype=np.float32)),
            )
        zero_intrinsics = np.array(
            [[0.0, 0.0, 4.0], [0.0, 4.0, 4.0], [0.0, 0.0, 1.0]], dtype=np.float32
        )
        with self.assertRaises(ValueError):
            segmenter.get_robot_mask(
                CameraObservation(
                    depth_image=observation.depth_image,
                    intrinsics=zero_intrinsics,
                    pose=observation.pose,
                    depth_to_meter=1.0,
                ),
                joint_state,
            )
        with self.assertRaises(ValueError):
            RobotSegmenter.from_robot_file(123)  # type: ignore[arg-type]
        with self.assertRaises(FileNotFoundError):
            RobotSegmenter.from_robot_file("no_such_robot.yml")
        with self.assertRaises(ValueError):
            RobotSegmenter(segmenter.kinematics, distance_threshold=-1.0)
        with self.assertRaises(ValueError):
            RobotSegmenter(object())  # type: ignore[arg-type]


class TestRobotMesh(_ContentTestCase):
    def test_rigid_mesh_from_numpy_and_sampling(self) -> None:
        vertices = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int32)
        mesh = RobotMesh(vertices, faces, device="cpu")
        self.assertFalse(mesh.is_articulated)
        self.assertEqual(mesh.n_vertices, 4)
        self.assertEqual(mesh.n_faces, 4)
        self.assertEqual(mesh.get_dof(), 0)
        self.assertIsNone(mesh.current_joint_angles)
        self.assertEqual(mesh.vertices.shape, (4, 3))
        self.assertEqual(mesh.faces.shape, (4, 3))
        np.testing.assert_array_equal(mesh.vertices, vertices)
        np.testing.assert_array_equal(mesh.faces, faces)
        self.assertIsInstance(mesh.mesh_id, int)
        self.assertEqual(mesh.mesh.id, mesh.mesh_id)
        self.assertEqual(mesh.mesh.points.shape, (4, 3))
        self.assertEqual(mesh.mesh.indices.shape, (12,))
        points, normals = mesh.sample_surface_points(12)
        self.assertEqual(points.shape, (12, 3))
        self.assertEqual(normals.shape, (12, 3))
        self.assertEqual(points.dtype, np.float32)
        self.assertTrue(np.isfinite(points).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-5)
        # Every sample lies on one of the tetrahedron faces: barycentric sum z<=1.
        self.assertTrue(bool(np.all(points.sum(axis=1) <= 1.0 + 1e-5)))
        cached_points, cached_normals = mesh.sample_surface_points(12)
        np.testing.assert_array_equal(points, cached_points)
        np.testing.assert_array_equal(normals, cached_normals)
        resampled, _ = mesh.sample_surface_points(12, resample=True)
        self.assertFalse(np.array_equal(points, resampled))
        # update is a no-op for rigid meshes, matching the Python source.
        self.assertIsNone(mesh.update(None))
        self.assertIsNone(mesh.update(np.zeros(2, dtype=np.float32)))
        other = RobotMesh(vertices, faces, device="cpu")
        self.assertNotEqual(mesh.mesh_id, other.mesh_id)

    def test_from_trimesh_duck_typing(self) -> None:
        class _DuckMesh:
            vertices = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            faces = [[0, 1, 2]]

        mesh = RobotMesh.from_trimesh(_DuckMesh(), device="cpu")
        self.assertEqual(mesh.n_vertices, 3)
        self.assertEqual(mesh.n_faces, 1)
        self.assertFalse(mesh.is_articulated)
        with self.assertRaises(ValueError):
            RobotMesh.from_trimesh(object(), device="cpu")  # type: ignore[arg-type]

    def test_from_kinematics_and_update(self) -> None:
        segmenter = RobotSegmenter.from_robot_file("franka.yml")
        kinematics = segmenter.kinematics
        mesh = RobotMesh.from_kinematics(kinematics, device="cpu")
        self.assertTrue(mesh.is_articulated)
        self.assertEqual(mesh.get_dof(), 7)
        self.assertEqual(mesh.current_joint_angles.shape, (7,))
        np.testing.assert_allclose(mesh.current_joint_angles, np.zeros(7, dtype=np.float32))
        self.assertGreater(mesh.n_vertices, 0)
        self.assertGreater(mesh.n_faces, 0)
        self.assertEqual(mesh.vertices.shape, (mesh.n_vertices, 3))
        self.assertEqual(mesh.faces.shape, (mesh.n_faces, 3))
        initial_vertices = mesh.vertices.copy()
        points, normals = mesh.sample_surface_points(32)
        self.assertEqual(points.shape, (32, 3))
        self.assertTrue(np.isfinite(points).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-5)
        angles = np.zeros(7, dtype=np.float32)
        angles[1] = np.float32(0.5)
        self.assertIsNone(mesh.update(angles))
        np.testing.assert_allclose(mesh.current_joint_angles, angles)
        self.assertFalse(np.allclose(initial_vertices, mesh.vertices))
        updated_points, _ = mesh.sample_surface_points(32)
        self.assertEqual(updated_points.shape, (32, 3))
        self.assertTrue(np.isfinite(updated_points).all())
        # Explicit initial joint angles are applied at construction.
        posed = RobotMesh.from_kinematics(
            kinematics, device="cpu", initial_joint_angles=angles
        )
        np.testing.assert_allclose(posed.current_joint_angles, angles)
        self.assertFalse(np.allclose(posed.vertices, initial_vertices))

    def test_invalid_mesh_inputs_raise(self) -> None:
        good_vertices = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
        )
        good_faces = np.array([[0, 1, 2]], dtype=np.int32)
        with self.assertRaises(RuntimeError):
            RobotMesh(good_vertices, good_faces)
        with self.assertRaises(RuntimeError):
            RobotMesh.from_trimesh(
                type("_M", (), {"vertices": good_vertices, "faces": good_faces})()
            )
        with self.assertRaises(ValueError):
            RobotMesh(good_vertices.reshape(-1), good_faces, device="cpu")
        with self.assertRaises(ValueError):
            RobotMesh(good_vertices, good_faces.reshape(-1), device="cpu")
        bad_vertices = np.array(good_vertices, copy=True)
        bad_vertices[0, 0] = np.float32(np.nan)
        with self.assertRaises(ValueError):
            RobotMesh(bad_vertices, good_faces, device="cpu")
        with self.assertRaises(ValueError):
            RobotMesh(good_vertices, np.array([[0, 1, 5]], dtype=np.int32), device="cpu")
        with self.assertRaises(ValueError):
            RobotMesh(good_vertices, np.array([[0, 1, -1]], dtype=np.int32), device="cpu")
        with self.assertRaises(ValueError):
            RobotMesh(good_vertices, np.array([[0, 1, 2]], dtype=np.float32), device="cpu")
        with self.assertRaises(ValueError):
            RobotMesh.from_kinematics(object(), device="cpu")  # type: ignore[arg-type]
        segmenter = RobotSegmenter.from_robot_file("franka.yml")
        mesh = RobotMesh.from_kinematics(segmenter.kinematics, device="cpu")
        with self.assertRaises(ValueError):
            mesh.update(np.zeros(3, dtype=np.float32))
        with self.assertRaises(ValueError):
            mesh.update(np.full(7, np.nan, dtype=np.float32))
        with self.assertRaises(ValueError):
            mesh.sample_surface_points(-1)

    def test_get_trimesh_requires_optional_dependency(self) -> None:
        vertices = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
        )
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        mesh = RobotMesh(vertices, faces, device="cpu")
        try:
            import trimesh  # noqa: F401
        except ImportError:
            with self.assertRaises(ImportError) as context:
                mesh.get_trimesh()
            self.assertIn("trimesh", str(context.exception).lower())
        else:
            result = mesh.get_trimesh()
            self.assertEqual(int(np.asarray(result.vertices).shape[0]), 3)


class TestImportBoundary(unittest.TestCase):
    def test_optional_dependencies_not_imported(self) -> None:
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("trimesh", sys.modules)
        self.assertNotIn("warp", sys.modules)
        script = (
            "import sys\n"
            "import curobo_py.perception\n"
            "bad = sorted(n for n in sys.modules if n.split('.')[0] in ('torch','trimesh','warp'))\n"
            "assert not bad, bad\n"
            "print('PERCEPTION_IMPORT_BOUNDARY_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PERCEPTION_IMPORT_BOUNDARY_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
