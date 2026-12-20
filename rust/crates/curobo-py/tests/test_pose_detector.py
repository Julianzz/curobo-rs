# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1-surface tests for curobo_py.perception T29 pose detector bindings."""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from curobo_py import perception
from curobo_py.perception import (
    DetectorCfg,
    PoseDetector,
    SDFDetectorCfg,
    SDFPoseDetector,
)
from curobo_py.types import CameraObservation, DeviceCfg, Pose

TESTS_DIR = Path(__file__).resolve().parent
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))
REGISTRY = json.loads(
    (TESTS_DIR / "api_contract_registry.json").read_text(encoding="utf-8")
)
T29_SYMBOLS = ("DetectorCfg", "PoseDetector", "SDFDetectorCfg", "SDFPoseDetector")
ALLOWED_CATEGORIES = {
    "CUDA_ONLY",
    "OPTIONAL_DEP_BEHAVIOR",
    "RUST_BLOCKED_ALGORITHM",
    "OUT_OF_SCOPE_INTERNALS",
}

BOX_VERTICES = np.array(
    [
        [-0.1, -0.06, -0.04],
        [0.1, -0.06, -0.04],
        [0.1, 0.06, -0.04],
        [-0.1, 0.06, -0.04],
        [-0.1, -0.06, 0.04],
        [0.1, -0.06, 0.04],
        [0.1, 0.06, 0.04],
        [-0.1, 0.06, 0.04],
    ],
    dtype=np.float32,
)
BOX_FACES = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ],
    dtype=np.int32,
)


def make_mesh() -> perception.RobotMesh:
    return perception.RobotMesh(BOX_VERTICES, BOX_FACES, device="cpu")


def make_cfg(**overrides: Any) -> DetectorCfg:
    values: dict[str, Any] = {
        "n_mesh_points_coarse": 64,
        "n_observed_points_coarse": 64,
        "n_rotation_samples": 4,
        "n_iterations_coarse": 8,
        "distance_threshold_coarse": 0.5,
        "n_mesh_points_fine": 200,
        "n_observed_points_fine": 200,
        "n_iterations_fine": 20,
        "distance_threshold_fine": 0.05,
        "use_svd": False,
        "use_huber_loss": True,
        "huber_delta": 0.02,
        "save_iterations": False,
        "device_cfg": DeviceCfg(),
    }
    values.update(overrides)
    return DetectorCfg(**values)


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


def _parameter_default_matches(actual: Any, expected: dict[str, Any]) -> bool:
    if not expected.get("has_default"):
        return actual.default is inspect.Parameter.empty
    if actual.default is inspect.Parameter.empty:
        return False
    default = expected.get("default")
    if isinstance(default, dict) and default.get("kind") == "literal":
        expected_value = default["value"]
        if default["python_type"] == "tuple" and isinstance(expected_value, list):
            expected_value = tuple(expected_value)
        return _literal_matches(actual.default, default["python_type"]) and (
            actual.default == expected_value
        )
    return True


def _translation_error(actual: Pose, expected: Pose) -> float:
    actual_position = np.asarray(actual.position, dtype=np.float32).reshape(3)
    expected_position = np.asarray(expected.position, dtype=np.float32).reshape(3)
    return float(np.linalg.norm(actual_position - expected_position))


def _rotation_error(actual: Pose, expected: Pose) -> float:
    actual_quaternion = np.asarray(actual.quaternion, dtype=np.float32).reshape(4)
    expected_quaternion = np.asarray(expected.quaternion, dtype=np.float32).reshape(4)
    dot = abs(float(np.dot(actual_quaternion, expected_quaternion)))
    return 2.0 * math.acos(min(max(dot, -1.0), 1.0))


def _camera_observation_from_points(points: np.ndarray) -> CameraObservation:
    norms = np.linalg.norm(points, axis=1).astype(np.float32)
    rays = (points / norms[:, None]).astype(np.float32)
    return CameraObservation(
        depth_image=norms.reshape(1, 1, -1),
        projection_rays=rays.reshape(1, -1, 3),
        image_segmentation=np.ones((1, 1, points.shape[0]), dtype=np.float32),
        depth_to_meter=1.0,
    )


class TestT1Surface(unittest.TestCase):
    def _assert_t1_class(self, symbol: str, instance: Any = None) -> dict[str, Any]:
        record = SURFACE["symbols"][f"curobo.perception.{symbol}"]
        cls = getattr(perception, symbol)
        self.assertEqual(record["kind"], "class", symbol)
        self.assertTrue(inspect.isclass(cls), symbol)
        self.assertEqual(
            dataclasses.is_dataclass(cls), bool(record["dataclass"]), symbol
        )
        actual_params = list(inspect.signature(cls).parameters.values())
        expected_params = list(record["constructor"]["parameters"])
        self.assertEqual(
            [param.name for param in actual_params],
            [param["name"] for param in expected_params],
            symbol,
        )
        for actual, expected in zip(actual_params, expected_params):
            self.assertEqual(actual.kind.name, expected["kind"], f"{symbol}.{expected['name']}")
            self.assertTrue(
                _parameter_default_matches(actual, expected),
                f"{symbol}.{expected['name']} default {actual.default!r}",
            )
        field_names = (
            {field.name for field in dataclasses.fields(cls)}
            if dataclasses.is_dataclass(cls)
            else set()
        )
        for member_name, member in record["members"].items():
            kind = member["kind"]
            if kind == "method":
                function = getattr(cls, member_name)
                self.assertTrue(callable(function), f"{symbol}.{member_name}")
                actual = list(inspect.signature(function).parameters.values())
                if member.get("implicit_parameter") == "self":
                    self.assertEqual(actual[0].name, "self", f"{symbol}.{member_name}")
                    actual = actual[1:]
                expected = list(member.get("parameters", []))
                self.assertEqual(
                    [param.name for param in actual],
                    [param["name"] for param in expected],
                    f"{symbol}.{member_name}",
                )
                for actual_param, expected_param in zip(actual, expected):
                    self.assertTrue(
                        _parameter_default_matches(actual_param, expected_param),
                        f"{symbol}.{member_name}.{expected_param['name']}",
                    )
            elif kind == "property":
                raw = inspect.getattr_static(cls, member_name)
                self.assertIsInstance(raw, property, f"{symbol}.{member_name}")
                self.assertEqual(
                    raw.fset is not None,
                    bool(member.get("has_setter")),
                    f"{symbol}.{member_name}",
                )
            elif kind == "attribute":
                if member_name in field_names or member.get("is_dataclass_field"):
                    self.assertIn(member_name, field_names, f"{symbol}.{member_name}")
                elif instance is not None:
                    self.assertTrue(hasattr(instance, member_name), f"{symbol}.{member_name}")
                else:
                    self.assertIn(
                        f"self.{member_name}",
                        inspect.getsource(cls.__init__),
                        f"{symbol}.{member_name}",
                    )
            else:
                self.fail(f"unhandled T1 member kind {kind} for {symbol}.{member_name}")
        return record

    def test_module_exports_all_t1_symbols(self) -> None:
        expected = list(SURFACE["modules"]["curobo.perception"]["all"])
        self.assertEqual(len(expected), 14)
        self.assertEqual(len(perception.__all__), len(set(perception.__all__)))
        self.assertEqual(set(perception.__all__), set(expected))
        for name in T29_SYMBOLS:
            self.assertIn(name, perception.__all__)
            self.assertTrue(inspect.isclass(getattr(perception, name)), name)

    def test_class_shapes_match_t1(self) -> None:
        cfg = make_cfg()
        mesh = make_mesh()
        self._assert_t1_class("DetectorCfg", cfg)
        self._assert_t1_class("PoseDetector", PoseDetector(mesh, cfg))
        self._assert_t1_class("SDFDetectorCfg")
        self._assert_t1_class("SDFPoseDetector")

    def test_detector_cfg_matches_t1_dataclass(self) -> None:
        record = SURFACE["symbols"]["curobo.perception.DetectorCfg"]
        self.assertTrue(record["dataclass"]["decorated"])
        self.assertFalse(record["dataclass"]["frozen"])
        fields = list(dataclasses.fields(DetectorCfg))
        expected = list(record["dataclass"]["fields"])
        self.assertEqual(len(fields), 14)
        self.assertEqual([field.name for field in fields], [field["name"] for field in expected])
        for field, spec in zip(fields, expected):
            self.assertFalse(bool(field.kw_only), field.name)
            self.assertTrue(bool(field.init), field.name)
            if spec["default"]["kind"] == "factory":
                self.assertEqual(spec["default"]["name"], "DeviceCfg")
                self.assertIs(field.default_factory, DeviceCfg)
                continue
            self.assertEqual(field.default, spec["default"]["value"], field.name)
            self.assertTrue(
                _literal_matches(field.default, spec["default"]["python_type"]), field.name
            )
        mapping = perception._DETECTOR_CFG_FIELD_MAP
        self.assertEqual(set(mapping), {field.name for field in fields})
        for name, target in mapping.items():
            self.assertIsInstance(target, str, name)
            self.assertTrue(target.strip(), name)

    def test_sdf_detector_cfg_matches_t1_dataclass(self) -> None:
        record = SURFACE["symbols"]["curobo.perception.SDFDetectorCfg"]
        fields = list(dataclasses.fields(SDFDetectorCfg))
        expected = list(record["dataclass"]["fields"])
        self.assertEqual(len(fields), 16)
        self.assertEqual([field.name for field in fields], [field["name"] for field in expected])
        for field, spec in zip(fields, expected):
            if spec["default"]["kind"] == "factory":
                self.assertIs(field.default_factory, DeviceCfg)
                continue
            self.assertEqual(field.default, spec["default"]["value"], field.name)
            self.assertTrue(
                _literal_matches(field.default, spec["default"]["python_type"]), field.name
            )
        raw = inspect.getattr_static(SDFDetectorCfg, "max_distance")
        self.assertIsInstance(raw, property)
        self.assertIsNone(raw.fset)

    def test_t29_member_coverage_is_bound_or_registered(self) -> None:
        entries = [
            entry
            for entry in REGISTRY["unsupported"]
            if entry.get("module") == "curobo_py.perception"
            and entry.get("symbol") in T29_SYMBOLS
        ]
        targets: set[tuple[str, str, str | None]] = set()
        for entry in entries:
            self.assertIn(entry["category"], ALLOWED_CATEGORIES)
            self.assertTrue(entry["reason"].strip())
            self.assertTrue(entry["plan_ref"].strip())
            if "field" in entry:
                targets.add((entry["symbol"], "field", entry["field"]))
            elif "member" in entry:
                targets.add((entry["symbol"], "member", entry["member"]))
            else:
                targets.add((entry["symbol"], "symbol", None))
        self.assertEqual(
            targets,
            {
                ("DetectorCfg", "field", "save_iterations"),
                ("SDFDetectorCfg", "symbol", None),
                ("SDFPoseDetector", "symbol", None),
            },
        )
        unsupported_symbols = {symbol for symbol, kind, _ in targets if kind == "symbol"}
        unsupported_members = {
            (symbol, name) for symbol, kind, name in targets if kind in ("field", "member")
        }
        bound = 0
        unsupported = 0
        expected_members = {"DetectorCfg": 14, "PoseDetector": 5, "SDFDetectorCfg": 17, "SDFPoseDetector": 5}
        for symbol in T29_SYMBOLS:
            record = SURFACE["symbols"][f"curobo.perception.{symbol}"]
            cls = getattr(perception, symbol)
            members = record["members"]
            field_names = (
                {field.name for field in dataclasses.fields(cls)}
                if dataclasses.is_dataclass(cls)
                else set()
            )
            self.assertEqual(len(members), expected_members[symbol], symbol)
            for member_name in members:
                if symbol in unsupported_symbols or (symbol, member_name) in unsupported_members:
                    unsupported += 1
                    continue
                if member_name in field_names:
                    bound += 1
                    continue
                self.assertTrue(
                    hasattr(cls, member_name)
                    or f"self.{member_name}" in inspect.getsource(cls.__init__),
                    f"{symbol}.{member_name} is neither bound nor registered unsupported",
                )
                bound += 1
        self.assertEqual(bound, 18)
        self.assertEqual(unsupported, 23)


class TestDetectorCfgValidation(unittest.TestCase):
    def test_defaults_and_overrides(self) -> None:
        cfg = DetectorCfg()
        self.assertEqual(cfg.n_mesh_points_coarse, 500)
        self.assertEqual(cfg.n_observed_points_coarse, 2000)
        self.assertEqual(cfg.n_rotation_samples, 64)
        self.assertEqual(cfg.n_iterations_coarse, 50)
        self.assertEqual(cfg.distance_threshold_coarse, 0.5)
        self.assertEqual(cfg.n_mesh_points_fine, 2000)
        self.assertEqual(cfg.n_observed_points_fine, 10000)
        self.assertEqual(cfg.n_iterations_fine, 50)
        self.assertEqual(cfg.distance_threshold_fine, 0.01)
        self.assertFalse(cfg.use_svd)
        self.assertTrue(cfg.use_huber_loss)
        self.assertEqual(cfg.huber_delta, 0.02)
        self.assertFalse(cfg.save_iterations)
        self.assertIsInstance(cfg.device_cfg, DeviceCfg)
        self.assertEqual(cfg.device_cfg.device, "cpu")
        custom = DetectorCfg(
            n_mesh_points_coarse=11,
            n_observed_points_coarse=12,
            n_rotation_samples=13,
            n_iterations_coarse=14,
            distance_threshold_coarse=0.25,
            n_mesh_points_fine=15,
            n_observed_points_fine=16,
            n_iterations_fine=17,
            distance_threshold_fine=0.02,
            use_svd=True,
            use_huber_loss=False,
            huber_delta=0.03,
            save_iterations=False,
            device_cfg=DeviceCfg(device="metal"),
        )
        self.assertEqual(custom.n_mesh_points_coarse, 11)
        self.assertEqual(custom.n_observed_points_coarse, 12)
        self.assertEqual(custom.n_rotation_samples, 13)
        self.assertEqual(custom.n_iterations_coarse, 14)
        self.assertEqual(custom.distance_threshold_coarse, 0.25)
        self.assertEqual(custom.n_mesh_points_fine, 15)
        self.assertEqual(custom.n_observed_points_fine, 16)
        self.assertEqual(custom.n_iterations_fine, 17)
        self.assertEqual(custom.distance_threshold_fine, 0.02)
        self.assertTrue(custom.use_svd)
        self.assertFalse(custom.use_huber_loss)
        self.assertEqual(custom.huber_delta, 0.03)
        self.assertFalse(custom.save_iterations)
        self.assertEqual(custom.device_cfg.device, "metal")

    def test_validation_errors(self) -> None:
        int_fields = (
            "n_mesh_points_coarse",
            "n_observed_points_coarse",
            "n_rotation_samples",
            "n_iterations_coarse",
            "n_mesh_points_fine",
            "n_observed_points_fine",
            "n_iterations_fine",
        )
        for name in int_fields:
            for value in (0, -1, True, 1.5, "4", None):
                with self.subTest(field=name, value=value):
                    with self.assertRaises(ValueError):
                        DetectorCfg(**{name: value})
        for name in ("distance_threshold_coarse", "distance_threshold_fine", "huber_delta"):
            for value in (0.0, -0.5, float("nan"), float("inf"), True, "0.1"):
                with self.subTest(field=name, value=value):
                    with self.assertRaises(ValueError):
                        DetectorCfg(**{name: value})
        for name in ("use_svd", "use_huber_loss", "save_iterations"):
            for value in (1, 0, "true", None):
                with self.subTest(field=name, value=value):
                    with self.assertRaises(ValueError):
                        DetectorCfg(**{name: value})
        for value in ("cpu", None, object()):
            with self.subTest(device_cfg=value):
                with self.assertRaises(ValueError):
                    DetectorCfg(device_cfg=value)
        with self.assertRaises(TypeError):
            DetectorCfg(unknown_field=1)  # type: ignore[call-arg]

    def test_save_iterations_is_registered_unsupported(self) -> None:
        entries = [
            entry
            for entry in REGISTRY["unsupported"]
            if entry.get("module") == "curobo_py.perception"
            and entry.get("symbol") == "DetectorCfg"
            and entry.get("field") == "save_iterations"
        ]
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertIn(entry["category"], ALLOWED_CATEGORIES)
        self.assertEqual(entry["probe"], "config_field_construct")
        self.assertEqual(entry["expected_error"], "NotImplementedError")
        self.assertTrue(entry["value"])
        self.assertIn("history", entry["reason"].lower())
        with self.assertRaises(NotImplementedError) as context:
            DetectorCfg(**{**entry.get("probe_kwargs", {}), "save_iterations": entry["value"]})
        self.assertIn("save_iterations", str(context.exception))

    def test_native_config_mapping_and_huber_toggle(self) -> None:
        cfg = make_cfg(
            n_iterations_coarse=3,
            n_iterations_fine=7,
            distance_threshold_coarse=0.4,
            distance_threshold_fine=0.03,
            huber_delta=0.05,
            use_huber_loss=True,
            use_svd=True,
        )
        detector = PoseDetector(make_mesh(), cfg)
        fine = detector._native_fine.config()
        coarse = detector._native_coarse.config()
        self.assertEqual(fine["max_iterations"], 7)
        self.assertEqual(coarse["max_iterations"], 3)
        self.assertAlmostEqual(fine["max_correspondence_distance"], 0.03, places=6)
        self.assertAlmostEqual(coarse["max_correspondence_distance"], 0.4, places=6)
        self.assertAlmostEqual(fine["huber_delta"], 0.05, places=6)
        self.assertAlmostEqual(coarse["huber_delta"], 0.05, places=6)
        self.assertAlmostEqual(fine["position_tolerance"], 0.01, places=6)
        self.assertAlmostEqual(fine["rotation_tolerance"], 0.05, places=6)
        self.assertAlmostEqual(fine["mesh_huber_delta"], 0.1, places=6)
        self.assertAlmostEqual(fine["minimum_valid_ratio"], 0.1, places=6)
        no_huber = PoseDetector(make_mesh(), make_cfg(use_huber_loss=False))
        self.assertGreater(
            no_huber._native_fine.config()["huber_delta"],
            perception._DETECTOR_NO_HUBER_DELTA / 2.0,
        )


class TestPoseDetectorBehavior(unittest.TestCase):
    def _truth_and_observed(
        self, mesh: perception.RobotMesh, count: int = 400
    ) -> tuple[Pose, np.ndarray]:
        model_points, _ = mesh.sample_surface_points(count, resample=True)
        half = 0.04
        truth = Pose.from_list(
            [0.02, -0.015, 0.03, math.cos(half), 0.0, 0.0, math.sin(half)]
        )
        return truth, truth.transform_points(model_points)

    def test_attributes_are_stored(self) -> None:
        mesh = make_mesh()
        cfg = make_cfg()
        detector = PoseDetector(mesh, cfg)
        self.assertIs(detector.geometry, mesh)
        self.assertIs(detector.config, cfg)
        self.assertIs(detector.device_cfg, cfg.device_cfg)
        self.assertIsInstance(detector.device_cfg, DeviceCfg)

    def test_refine_known_synthetic_pose(self) -> None:
        mesh = make_mesh()
        cfg = make_cfg()
        detector = PoseDetector(mesh, cfg)
        truth, observed = self._truth_and_observed(mesh)
        initial = Pose.from_list(
            [0.025, -0.01, 0.035, math.cos(0.01), 0.0, 0.0, math.sin(0.01)]
        )
        result = detector.detect_from_points(observed, None, initial_pose=initial)
        self.assertIsInstance(result.pose, Pose)
        self.assertIsNone(result.config)
        self.assertGreater(result.n_iterations, 0)
        self.assertTrue(math.isfinite(result.alignment_error))
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertLessEqual(result.confidence, 1.0)
        self.assertEqual(result.best_hypothesis, 0)
        self.assertIsNone(result.coarse_iterations)
        self.assertIsNone(result.fine_iterations)
        self.assertGreaterEqual(result.compute_time, 0.0)
        self.assertLess(_translation_error(result.pose, truth), 0.01)
        self.assertLess(_rotation_error(result.pose, truth), 0.05)

    def test_refine_known_pose_with_huber_disabled_and_svd_flag(self) -> None:
        mesh = make_mesh()
        cfg = make_cfg(use_huber_loss=False, use_svd=True)
        detector = PoseDetector(mesh, cfg)
        truth, observed = self._truth_and_observed(mesh)
        initial = Pose.from_list(
            [0.021, -0.015, 0.031, math.cos(0.005), 0.0, 0.0, math.sin(0.005)]
        )
        result = detector.detect_from_points(observed, None, initial_pose=initial)
        self.assertLess(_translation_error(result.pose, truth), 0.01)
        self.assertLess(_rotation_error(result.pose, truth), 0.05)

    def test_global_search_from_identity_translation(self) -> None:
        mesh = make_mesh()
        cfg = make_cfg()
        detector = PoseDetector(mesh, cfg)
        model_points, _ = mesh.sample_surface_points(200, resample=True)
        truth = Pose.from_list([0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0])
        observed = truth.transform_points(model_points)
        result = detector.detect_from_points(observed, None)
        self.assertLess(_translation_error(result.pose, truth), 0.01)
        self.assertLess(_rotation_error(result.pose, truth), 0.05)
        self.assertTrue(math.isfinite(result.alignment_error))
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertIn(result.best_hypothesis, range(cfg.n_rotation_samples))

    def test_detect_from_camera_observation(self) -> None:
        mesh = make_mesh()
        cfg = make_cfg()
        detector = PoseDetector(mesh, cfg)
        model_points, _ = mesh.sample_surface_points(200, resample=True)
        truth = Pose.from_list([0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0])
        observation = _camera_observation_from_points(truth.transform_points(model_points))
        result = detector.detect(observation, None)
        self.assertLess(_translation_error(result.pose, truth), 0.01)
        self.assertLess(_rotation_error(result.pose, truth), 0.05)
        self.assertTrue(math.isfinite(result.alignment_error))

    def test_sampling_counts_and_rotation_hypotheses_are_used(self) -> None:
        class _RecordingGeometry:
            def __init__(self, mesh: perception.RobotMesh) -> None:
                self.mesh = mesh
                self.sample_counts: list[int] = []

            def get_dof(self) -> int:
                return self.mesh.get_dof()

            def sample_surface_points(self, n_points: int) -> tuple[np.ndarray, np.ndarray]:
                self.sample_counts.append(int(n_points))
                return self.mesh.sample_surface_points(n_points)

        mesh = make_mesh()
        cfg = make_cfg(n_rotation_samples=3, n_mesh_points_coarse=64, n_mesh_points_fine=120)
        geometry = _RecordingGeometry(mesh)
        detector = PoseDetector(geometry, cfg)
        model_points, _ = mesh.sample_surface_points(120, resample=True)
        truth = Pose.from_list([0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0])
        observed = truth.transform_points(model_points)
        targets: list[int] = []
        original = perception._detector_resample_points

        def _spy(points: np.ndarray, target_count: int, seed: int = 0) -> np.ndarray:
            targets.append(int(target_count))
            return original(points, target_count, seed)

        with patch.object(perception, "_detector_resample_points", side_effect=_spy):
            detector.detect_from_points(observed, None)
        self.assertEqual(targets, [int(cfg.n_observed_points_coarse), int(cfg.n_observed_points_fine)])
        self.assertEqual(geometry.sample_counts, [max(cfg.n_mesh_points_coarse, cfg.n_mesh_points_fine)])
        coarse_points, coarse_normals = perception._detector_subsample(model_points, model_points + 1000.0, 64)
        self.assertEqual(coarse_points.shape, (64, 3))
        self.assertEqual(coarse_normals.shape, (64, 3))
        np.testing.assert_allclose(coarse_normals - coarse_points, 1000.0)
        quaternions = perception._detector_sample_quaternions(3)
        self.assertEqual(quaternions.shape, (3, 4))
        np.testing.assert_allclose(quaternions[0], np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        np.testing.assert_allclose(
            np.linalg.norm(quaternions, axis=1), np.ones(3, dtype=np.float32), atol=1e-5
        )
        identical = perception._detector_sample_quaternions(3)
        np.testing.assert_array_equal(quaternions, identical)
        resampled_down = perception._detector_resample_points(model_points, 64)
        self.assertEqual(resampled_down.shape, (64, 3))
        resampled_up = perception._detector_resample_points(model_points, 300)
        self.assertEqual(resampled_up.shape, (300, 3))
        same = perception._detector_resample_points(model_points, model_points.shape[0])
        np.testing.assert_array_equal(same, model_points)

    def test_nonfinite_rows_are_filtered_and_invalid_inputs_raise(self) -> None:
        mesh = make_mesh()
        cfg = make_cfg()
        detector = PoseDetector(mesh, cfg)
        truth, observed = self._truth_and_observed(mesh)
        noisy = np.array(observed, dtype=np.float32, copy=True)
        noisy[:20] = np.float32(np.nan)
        initial = Pose.from_list(
            [0.021, -0.015, 0.031, math.cos(0.005), 0.0, 0.0, math.sin(0.005)]
        )
        result = detector.detect_from_points(noisy, None, initial_pose=initial)
        self.assertLess(_translation_error(result.pose, truth), 0.01)
        with self.assertRaises(ValueError):
            detector.detect_from_points(np.full((20, 3), np.float32(np.nan)), None)
        with self.assertRaises(ValueError):
            detector.detect_from_points(np.zeros((9, 3), dtype=np.float32), None)
        for bad_points in (
            np.zeros((12,), dtype=np.float32),
            np.zeros((12, 2), dtype=np.float32),
            np.zeros((12, 4), dtype=np.float32),
            np.zeros((2, 6, 3), dtype=np.float32),
            ["x"] * 12,
            object(),
        ):
            with self.subTest(bad_points=type(bad_points).__name__):
                with self.assertRaises(ValueError):
                    detector.detect_from_points(bad_points, None)
        with self.assertRaises(ValueError):
            detector.detect_from_points(observed, None, initial_pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        batched = Pose(
            position=np.zeros((2, 3), dtype=np.float32),
            quaternion=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        )
        with self.assertRaises(ValueError):
            detector.detect_from_points(observed, None, initial_pose=batched)
        zero_quaternion = Pose(
            position=np.zeros((1, 3), dtype=np.float32),
            quaternion=np.zeros((1, 4), dtype=np.float32),
        )
        with self.assertRaises(ValueError):
            detector.detect_from_points(observed, None, initial_pose=zero_quaternion)
        with self.assertRaises(ValueError):
            PoseDetector(object(), cfg)
        with self.assertRaises(ValueError):
            PoseDetector(mesh, object())
        with self.assertRaises(ValueError):
            detector.detect(object(), None)
        with self.assertRaises(ValueError):
            detector.detect(CameraObservation(depth_image=None), None)
        mismatched_mask = _camera_observation_from_points(observed)
        mismatched_mask.image_segmentation = np.ones((1, 1, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            detector.detect(mismatched_mask, None)

    def test_geometry_failures_raise_value_error(self) -> None:
        class _BadSampleGeometry:
            def get_dof(self) -> int:
                return 0

            def sample_surface_points(self, n_points: int) -> Any:
                return None

        class _FewPointGeometry:
            def get_dof(self) -> int:
                return 0

            def sample_surface_points(self, n_points: int) -> tuple[np.ndarray, np.ndarray]:
                points = np.zeros((2, 3), dtype=np.float32)
                return points, np.ones((2, 3), dtype=np.float32)

        class _NonFiniteGeometry:
            def get_dof(self) -> int:
                return 0

            def sample_surface_points(self, n_points: int) -> tuple[np.ndarray, np.ndarray]:
                points = np.zeros((12, 3), dtype=np.float32)
                points[0, 0] = np.float32(np.nan)
                return points, np.ones((12, 3), dtype=np.float32)

        class _ArticulatedWithoutUpdate:
            def get_dof(self) -> int:
                return 1

            def sample_surface_points(self, n_points: int) -> tuple[np.ndarray, np.ndarray]:
                points = np.tile(np.array([0.1, 0.0, 0.0], dtype=np.float32), (40, 1))
                points[:2, 1] = np.float32(0.05)
                points[:2, 2] = np.float32(0.05)
                return points, np.ones((40, 3), dtype=np.float32)

        observed = np.tile(np.array([0.1, 0.0, 0.0], dtype=np.float32), (40, 1))
        observed[:2, 1] = np.float32(0.05)
        observed[:2, 2] = np.float32(0.05)
        for geometry in (
            _BadSampleGeometry(),
            _FewPointGeometry(),
            _NonFiniteGeometry(),
            _ArticulatedWithoutUpdate(),
        ):
            with self.subTest(geometry=type(geometry).__name__):
                detector = PoseDetector(geometry, make_cfg(n_observed_points_fine=40))
                with self.assertRaises(ValueError):
                    detector.detect_from_points(observed, None, initial_pose=Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))

    def test_repeat_detection_is_deterministic(self) -> None:
        mesh = make_mesh()
        cfg = make_cfg()
        detector = PoseDetector(mesh, cfg)
        truth, observed = self._truth_and_observed(mesh)
        initial = Pose.from_list(
            [0.025, -0.01, 0.035, math.cos(0.01), 0.0, 0.0, math.sin(0.01)]
        )
        first = detector.detect_from_points(observed, None, initial_pose=initial)
        second = detector.detect_from_points(observed, None, initial_pose=initial)
        np.testing.assert_array_equal(
            np.asarray(first.pose.position, dtype=np.float32),
            np.asarray(second.pose.position, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            np.asarray(first.pose.quaternion, dtype=np.float32),
            np.asarray(second.pose.quaternion, dtype=np.float32),
        )
        self.assertEqual(first.alignment_error, second.alignment_error)
        model_points, _ = mesh.sample_surface_points(200, resample=True)
        translation = Pose.from_list([0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0])
        global_observed = translation.transform_points(model_points)
        global_first = detector.detect_from_points(global_observed, None)
        global_second = detector.detect_from_points(global_observed, None)
        self.assertLess(_translation_error(global_first.pose, translation), 0.01)
        self.assertLess(_translation_error(global_second.pose, translation), 0.01)
        np.testing.assert_array_equal(
            np.asarray(global_first.pose.position, dtype=np.float32),
            np.asarray(global_second.pose.position, dtype=np.float32),
        )


class TestSDFPoseDetectorUnsupported(unittest.TestCase):
    def test_construction_raises_not_implemented_with_reason(self) -> None:
        mesh = make_mesh()
        with self.assertRaises(NotImplementedError) as context:
            SDFPoseDetector(mesh)
        text = str(context.exception)
        self.assertIn("SDF", text)
        self.assertIn("not implemented", text.lower())
        self.assertIn("raycast", text.lower())
        with self.assertRaises(NotImplementedError) as cfg_context:
            SDFDetectorCfg()
        self.assertIn("SDF", str(cfg_context.exception))
        with self.assertRaises(NotImplementedError):
            SDFDetectorCfg(max_iterations=1)

    def test_methods_raise_not_implemented_without_constructor(self) -> None:
        detector = object.__new__(SDFPoseDetector)
        with self.assertRaises(NotImplementedError) as detect_context:
            detector.detect(CameraObservation(), None)
        self.assertIn("SDF", str(detect_context.exception))
        with self.assertRaises(NotImplementedError) as points_context:
            detector.detect_from_points(np.zeros((20, 3), dtype=np.float32))
        self.assertIn("SDF", str(points_context.exception))

    def test_registry_entries_declare_blocked_algorithm_probes(self) -> None:
        entries = {
            entry["symbol"]: entry
            for entry in REGISTRY["unsupported"]
            if entry.get("module") == "curobo_py.perception"
            and entry.get("symbol") in ("SDFDetectorCfg", "SDFPoseDetector")
        }
        self.assertEqual(set(entries), {"SDFDetectorCfg", "SDFPoseDetector"})
        for symbol, entry in entries.items():
            self.assertEqual(entry["category"], "RUST_BLOCKED_ALGORITHM")
            self.assertEqual(entry["probe"], "call_symbol")
            self.assertEqual(entry["expected_error"], "NotImplementedError")
            self.assertNotIn("member", entry)
            self.assertNotIn("field", entry)
            self.assertIn("SDF", entry["reason"])
            self.assertIn("not", entry["reason"].lower())
            with self.subTest(symbol=symbol):
                with self.assertRaises(NotImplementedError):
                    getattr(perception, symbol)(*entry.get("probe_args", []))


if __name__ == "__main__":
    unittest.main(verbosity=2)
