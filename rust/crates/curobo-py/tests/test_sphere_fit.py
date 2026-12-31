# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1-surface tests for curobo_py.sphere_fit."""

from __future__ import annotations

import dataclasses
import enum
import inspect
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Tuple

import numpy as np

from curobo_py.sphere_fit import (
    SphereFitMetrics,
    SphereFitResult,
    SphereFitType,
    estimate_sphere_count,
    fit_spheres_to_mesh,
)
from curobo_py.types import DeviceCfg

TESTS_DIR = Path(__file__).resolve().parent
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))


def _box_mesh(
    side: float = 0.1,
    *,
    drop_face: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    half = side / 2.0
    vertices = np.array(
        [
            [-half, -half, -half],
            [half, -half, -half],
            [half, half, -half],
            [-half, half, -half],
            [-half, -half, half],
            [half, -half, half],
            [half, half, half],
            [-half, half, half],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 6, 2],
            [3, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 6, 5],
            [1, 2, 6],
        ],
        dtype=np.int32,
    )
    if drop_face:
        faces = faces[:-1]
    return vertices, faces


def _mesh_object(side: float = 0.1) -> SimpleNamespace:
    vertices, faces = _box_mesh(side)
    return SimpleNamespace(vertices=vertices, faces=faces)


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


def _check_callable_signature(
    test: unittest.TestCase,
    callable_obj: Any,
    expected_parameters: List[dict],
    description: str,
) -> None:
    actual = list(inspect.signature(callable_obj).parameters.values())
    test.assertEqual([p.name for p in actual], [p["name"] for p in expected_parameters], description)
    for expected, param in zip(expected_parameters, actual):
        test.assertEqual(param.kind.name, expected["kind"], f"{description}.{expected['name']}")
        if not expected["has_default"]:
            test.assertIs(param.default, inspect.Parameter.empty, f"{description}.{expected['name']}")
            continue
        default = expected["default"]
        if default["kind"] == "literal":
            test.assertTrue(
                _literal_matches(param.default, default["python_type"]),
                f"{description}.{expected['name']}",
            )
            test.assertEqual(param.default, default["value"], f"{description}.{expected['name']}")
        elif default["kind"] == "opaque":
            test.assertIsNot(param.default, inspect.Parameter.empty, f"{description}.{expected['name']}")


class TestT1Surface(unittest.TestCase):
    def test_module_and_symbols_match_t1(self) -> None:
        import curobo_py.sphere_fit as module

        module_name = "curobo.sphere_fit"
        expected_module = SURFACE["modules"][module_name]
        self.assertEqual(list(module.__all__), expected_module["all"])
        for public_name in expected_module["all"]:
            record = SURFACE["symbols"][f"{module_name}.{public_name}"]
            obj = getattr(module, public_name)
            if record["kind"] == "function":
                self.assertTrue(callable(obj) and not inspect.isclass(obj), public_name)
                _check_callable_signature(
                    self,
                    obj,
                    record["parameters"],
                    f"{module_name}.{public_name}",
                )
                continue
            self.assertEqual(record["kind"], "class", public_name)
            self.assertTrue(inspect.isclass(obj), public_name)
            self.assertEqual(dataclasses.is_dataclass(obj), bool(record["is_dataclass"]), public_name)
            self.assertEqual(issubclass(obj, enum.Enum), bool(record["is_enum"]), public_name)
            if record["is_dataclass"]:
                _check_callable_signature(
                    self,
                    obj,
                    record["constructor"]["parameters"],
                    f"{module_name}.{public_name}.__init__",
                )
                actual_fields = list(dataclasses.fields(obj))
                expected_fields = record["dataclass"]["fields"]
                self.assertEqual(
                    [f.name for f in actual_fields],
                    [f["name"] for f in expected_fields],
                    public_name,
                )
                for expected, field in zip(expected_fields, actual_fields):
                    self.assertEqual(bool(field.kw_only), bool(expected["kw_only"]))
                    self.assertEqual(bool(field.init), bool(expected["init"]))
                    self.assertEqual(
                        field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING,
                        not expected["has_default"],
                        f"{public_name}.{field.name}",
                    )
                    default = expected.get("default")
                    if default is None:
                        continue
                    if default["kind"] == "literal":
                        self.assertTrue(
                            _literal_matches(field.default, default["python_type"]),
                            f"{public_name}.{field.name}",
                        )
                        self.assertEqual(field.default, default["value"], f"{public_name}.{field.name}")
                    elif default["kind"] == "factory":
                        self.assertIsNot(field.default_factory, dataclasses.MISSING)
                        self.assertEqual(
                            field.default_factory.__name__,
                            default["name"],
                            f"{public_name}.{field.name}",
                        )
            if record["is_enum"]:
                self.assertEqual(record["constructor"]["source"], "not_defined", public_name)
                for member_name, member in record["members"].items():
                    value = getattr(obj, member_name)
                    self.assertIsInstance(value, enum.Enum, f"{public_name}.{member_name}")
                    expected_value = member["default"]["value"]
                    self.assertEqual(value.value, expected_value, f"{public_name}.{member_name}")

    def test_every_metrics_member_is_bound(self) -> None:
        record = SURFACE["symbols"]["curobo.sphere_fit.SphereFitMetrics"]
        self.assertEqual(len(record["members"]), 9)
        defaults = SphereFitMetrics()
        self.assertEqual(
            [field.name for field in dataclasses.fields(SphereFitMetrics)],
            list(record["members"]),
        )
        for name, member in record["members"].items():
            default_value = member["default"]["value"]
            self.assertEqual(getattr(defaults, name), default_value, name)
            sample = 7 if member["default"]["python_type"] == "int" else 0.25
            metrics = SphereFitMetrics(**{name: sample})
            self.assertEqual(getattr(metrics, name), sample, name)

    def test_every_result_member_is_bound(self) -> None:
        record = SURFACE["symbols"]["curobo.sphere_fit.SphereFitResult"]
        self.assertEqual(len(record["members"]), 8)
        centers = np.zeros((2, 3), dtype=np.float32)
        radii = np.ones((2,), dtype=np.float32)
        default = SphereFitResult(centers=centers, radii=radii)
        self.assertEqual(default.num_spheres, 0)
        self.assertIsNone(default.metrics)
        self.assertIsNone(default.fit_time_s)
        self.assertIsNone(default.used_mesh)
        self.assertEqual(default.history, [])
        self.assertEqual(default.debug_info, {})
        other = SphereFitResult(centers=centers, radii=radii)
        self.assertIsNot(default.history, other.history)
        self.assertIsNot(default.debug_info, other.debug_info)

        metrics = SphereFitMetrics(num_spheres=2, coverage=0.5)
        marker = SimpleNamespace(name="mesh")
        samples = {
            "centers": centers,
            "radii": radii,
            "num_spheres": 2,
            "metrics": metrics,
            "fit_time_s": 0.125,
            "used_mesh": marker,
            "history": [(centers, radii)],
            "debug_info": {"fit_type": "voxel"},
        }
        self.assertEqual(set(samples), set(record["members"]))
        for name, sample in samples.items():
            if name == "centers":
                result = SphereFitResult(centers=sample, radii=radii)
            elif name == "radii":
                result = SphereFitResult(centers=centers, radii=sample)
            else:
                result = SphereFitResult(centers=centers, radii=radii, **{name: sample})
            self.assertIs(getattr(result, name), sample, name)

    def test_function_defaults_match_t1(self) -> None:
        signature = inspect.signature(fit_spheres_to_mesh)
        self.assertIs(signature.parameters["fit_type"].default, SphereFitType.MORPHIT)
        self.assertIsInstance(signature.parameters["device_cfg"].default, DeviceCfg)
        count_signature = inspect.signature(estimate_sphere_count)
        self.assertEqual(count_signature.parameters["sphere_density"].default, 1.0)


class TestSphereFitBehavior(unittest.TestCase):
    def test_estimate_sphere_count_box_and_density(self) -> None:
        mesh = _box_mesh(0.1)
        count = estimate_sphere_count(mesh)
        self.assertGreater(count, 0)
        self.assertEqual(count, 66)
        self.assertEqual(estimate_sphere_count(_mesh_object(0.1)), count)
        self.assertEqual(estimate_sphere_count({"vertices": mesh[0], "faces": mesh[1]}), count)
        denser = estimate_sphere_count(mesh, sphere_density=2.0)
        sparser = estimate_sphere_count(mesh, sphere_density=0.5)
        self.assertGreater(denser, count)
        self.assertLess(sparser, count)
        self.assertGreaterEqual(sparser, 3)

    def test_voxel_fit_numpy_and_duck_typed(self) -> None:
        mesh = _box_mesh(0.1)
        duck = _mesh_object(0.1)
        result = fit_spheres_to_mesh(
            mesh,
            num_spheres=8,
            fit_type=SphereFitType.VOXEL,
            compute_metrics=True,
        )
        duck_result = fit_spheres_to_mesh(
            duck,
            num_spheres=8,
            fit_type=SphereFitType.VOXEL,
            compute_metrics=True,
        )
        self.assertEqual(result.num_spheres, 8)
        self.assertEqual(result.centers.shape, (8, 3))
        self.assertEqual(result.centers.dtype, np.float32)
        self.assertEqual(result.radii.shape, (8,))
        self.assertEqual(result.radii.dtype, np.float32)
        self.assertTrue(result.centers.flags["C_CONTIGUOUS"])
        self.assertTrue(result.radii.flags["C_CONTIGUOUS"])
        self.assertTrue(bool(np.isfinite(result.centers).all()))
        self.assertTrue(bool(np.isfinite(result.radii).all()))
        self.assertTrue(bool((result.radii > 0.0).all()))
        np.testing.assert_array_equal(result.centers, duck_result.centers)
        np.testing.assert_array_equal(result.radii, duck_result.radii)
        self.assertEqual(result.metrics, duck_result.metrics)
        self.assertIs(result.used_mesh, mesh)
        self.assertIs(duck_result.used_mesh, duck)
        self.assertEqual(result.history, [])
        self.assertIsNotNone(result.fit_time_s)
        self.assertGreaterEqual(result.fit_time_s, 0.0)

        metrics = result.metrics
        self.assertIsInstance(metrics, SphereFitMetrics)
        self.assertEqual(metrics.num_spheres, 8)
        self.assertGreater(metrics.coverage, 0.25)
        self.assertLessEqual(metrics.coverage, 1.0)
        self.assertGreaterEqual(metrics.protrusion, 0.0)
        self.assertLessEqual(metrics.protrusion, 1.0)
        self.assertLess(metrics.protrusion, 0.05)
        self.assertGreaterEqual(metrics.protrusion_dist_mean, 0.0)
        self.assertGreaterEqual(metrics.protrusion_dist_p95, 0.0)
        self.assertGreaterEqual(metrics.surface_gap_mean, 0.0)
        self.assertGreaterEqual(metrics.surface_gap_p95, 0.0)
        self.assertGreaterEqual(metrics.max_uncovered_gap, 0.0)
        self.assertGreater(metrics.volume_ratio, 0.0)

        self.assertEqual(result.debug_info["fit_type"], "voxel")
        self.assertFalse(result.debug_info["auto_n_spheres"])
        self.assertEqual(result.debug_info["requested_n_spheres"], 8)
        self.assertEqual(result.debug_info["resolved_n_spheres"], 8)
        self.assertFalse(result.debug_info["used_convex_hull"])
        self.assertFalse(result.debug_info["fallback_used"])
        self.assertEqual(result.debug_info["warnings"], [])

    def test_morphit_strategy_and_options_are_honored(self) -> None:
        mesh = _box_mesh(0.1)
        voxel = fit_spheres_to_mesh(
            mesh,
            num_spheres=8,
            fit_type=SphereFitType.VOXEL,
            compute_metrics=True,
        )
        morphit = fit_spheres_to_mesh(
            mesh,
            num_spheres=8,
            fit_type=SphereFitType.MORPHIT,
            iterations=20,
            compute_metrics=True,
        )
        self.assertGreaterEqual(morphit.num_spheres, 1)
        self.assertLessEqual(morphit.num_spheres, 8)
        self.assertEqual(morphit.centers.shape, (morphit.num_spheres, 3))
        self.assertEqual(morphit.radii.shape, (morphit.num_spheres,))
        self.assertTrue(bool(np.isfinite(morphit.centers).all()))
        self.assertTrue(bool(np.isfinite(morphit.radii).all()))
        self.assertIsNotNone(morphit.metrics)
        self.assertEqual(morphit.metrics.num_spheres, morphit.num_spheres)
        self.assertGreater(morphit.metrics.coverage, 0.0)
        self.assertEqual(morphit.debug_info["fit_type"], "morphit")
        self.assertEqual(morphit.debug_info["requested_n_spheres"], 8)
        self.assertEqual(morphit.debug_info["resolved_n_spheres"], 8)
        self.assertFalse(morphit.debug_info["auto_n_spheres"])
        self.assertEqual(morphit.history, [])
        if morphit.num_spheres != voxel.num_spheres:
            self.assertNotEqual(morphit.centers.shape, voxel.centers.shape)
        else:
            self.assertFalse(
                np.allclose(morphit.centers, voxel.centers)
                and np.allclose(morphit.radii, voxel.radii)
            )

        seed = fit_spheres_to_mesh(
            mesh,
            num_spheres=8,
            fit_type=SphereFitType.MORPHIT,
            iterations=0,
            compute_metrics=False,
        )
        self.assertIsNone(seed.metrics)
        self.assertFalse(
            np.allclose(seed.centers, morphit.centers)
            and np.allclose(seed.radii, morphit.radii)
        )

        heavy_coverage = fit_spheres_to_mesh(
            mesh,
            num_spheres=8,
            fit_type=SphereFitType.MORPHIT,
            iterations=10,
            coverage_weight=100000.0,
            compute_metrics=False,
        )
        default_coverage = fit_spheres_to_mesh(
            mesh,
            num_spheres=8,
            fit_type=SphereFitType.MORPHIT,
            iterations=10,
            compute_metrics=False,
        )
        self.assertFalse(
            np.allclose(heavy_coverage.radii, default_coverage.radii)
            and np.allclose(heavy_coverage.centers, default_coverage.centers)
        )

        heavy_protrusion = fit_spheres_to_mesh(
            mesh,
            num_spheres=8,
            fit_type=SphereFitType.MORPHIT,
            iterations=10,
            protrusion_weight=10000.0,
            compute_metrics=False,
        )
        self.assertFalse(
            np.allclose(heavy_protrusion.radii, default_coverage.radii)
            and np.allclose(heavy_protrusion.centers, default_coverage.centers)
        )

    def test_surface_strategy_rejected_not_silent(self) -> None:
        self.assertEqual(SphereFitType.SURFACE.value, "surface")
        self.assertEqual(SphereFitType.VOXEL.value, "voxel")
        self.assertEqual(SphereFitType.MORPHIT.value, "morphit")
        mesh = _box_mesh(0.1)
        with self.assertRaises(NotImplementedError) as caught:
            fit_spheres_to_mesh(mesh, num_spheres=8, fit_type=SphereFitType.SURFACE)
        message = str(caught.exception)
        self.assertIn("SURFACE", message)
        self.assertIn("Rust", message)
        with self.assertRaises(ValueError):
            fit_spheres_to_mesh(mesh, num_spheres=8, fit_type="voxel")  # type: ignore[arg-type]

    def test_clip_plane_clamps_and_filters(self) -> None:
        mesh = _box_mesh(0.1)
        clipped = fit_spheres_to_mesh(
            mesh,
            num_spheres=8,
            fit_type=SphereFitType.VOXEL,
            compute_metrics=True,
            clip_plane=((0.0, 0.0, 1.0), 0.0),
        )
        self.assertEqual(clipped.num_spheres, 4)
        self.assertEqual(clipped.centers.shape, (4, 3))
        self.assertTrue(bool((clipped.centers[:, 2] > 0.02).all()))
        self.assertTrue(bool((clipped.radii <= clipped.centers[:, 2] - 0.02 + 1.0e-6).all()))
        self.assertIsNotNone(clipped.metrics)
        self.assertEqual(clipped.metrics.num_spheres, 4)

        empty = fit_spheres_to_mesh(
            mesh,
            num_spheres=8,
            fit_type=SphereFitType.VOXEL,
            compute_metrics=True,
            clip_plane=((0.0, 0.0, 1.0), 0.05),
        )
        self.assertEqual(empty.num_spheres, 0)
        self.assertEqual(empty.centers.shape, (0, 3))
        self.assertEqual(empty.radii.shape, (0,))
        self.assertIsNotNone(empty.metrics)
        self.assertEqual(empty.metrics.num_spheres, 0)
        self.assertEqual(empty.metrics.coverage, 0.0)
        self.assertTrue(math.isinf(empty.metrics.surface_gap_mean))

    def test_auto_count_and_optional_metrics(self) -> None:
        mesh = _box_mesh(0.1)
        auto = fit_spheres_to_mesh(mesh, fit_type=SphereFitType.VOXEL)
        self.assertIsNone(auto.metrics)
        self.assertTrue(auto.debug_info["auto_n_spheres"])
        self.assertIsNone(auto.debug_info["requested_n_spheres"])
        self.assertEqual(auto.debug_info["resolved_n_spheres"], estimate_sphere_count(mesh))
        self.assertEqual(auto.num_spheres, estimate_sphere_count(mesh))
        sparse = fit_spheres_to_mesh(
            mesh,
            fit_type=SphereFitType.VOXEL,
            sphere_density=0.5,
        )
        self.assertEqual(sparse.debug_info["resolved_n_spheres"], estimate_sphere_count(mesh, 0.5))
        self.assertEqual(sparse.num_spheres, estimate_sphere_count(mesh, 0.5))

    def test_device_cfg_and_backend(self) -> None:
        mesh = _box_mesh(0.1)
        result = fit_spheres_to_mesh(
            mesh,
            num_spheres=4,
            fit_type=SphereFitType.VOXEL,
            device_cfg=DeviceCfg(),
        )
        self.assertIsInstance(result.centers, np.ndarray)
        self.assertIsInstance(result.radii, np.ndarray)
        numpy_result = fit_spheres_to_mesh(
            mesh,
            num_spheres=4,
            fit_type=SphereFitType.VOXEL,
            device_cfg=DeviceCfg(tensor_backend="numpy"),
        )
        np.testing.assert_array_equal(result.centers, numpy_result.centers)
        with self.assertRaises(ValueError):
            fit_spheres_to_mesh(
                mesh,
                num_spheres=4,
                fit_type=SphereFitType.VOXEL,
                device_cfg="cpu",  # type: ignore[arg-type]
            )
        with self.assertRaises(RuntimeError):
            DeviceCfg(device="cuda")

    def test_malformed_inputs_raise_clear_value_errors(self) -> None:
        vertices, faces = _box_mesh(0.1)
        bad_cases = [
            (
                "empty mesh",
                lambda: fit_spheres_to_mesh(
                    (np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)),
                    fit_type=SphereFitType.VOXEL,
                ),
            ),
            (
                "no faces",
                lambda: fit_spheres_to_mesh(
                    (vertices, np.zeros((0, 3), dtype=np.int32)),
                    fit_type=SphereFitType.VOXEL,
                ),
            ),
            (
                "wrong vertex shape",
                lambda: fit_spheres_to_mesh(
                    (vertices[:, :2], faces),
                    fit_type=SphereFitType.VOXEL,
                ),
            ),
            (
                "wrong face shape",
                lambda: fit_spheres_to_mesh(
                    (vertices, np.array([[0, 1, 2, 3]], dtype=np.int32)),
                    fit_type=SphereFitType.VOXEL,
                ),
            ),
            (
                "float faces",
                lambda: fit_spheres_to_mesh(
                    (vertices, faces.astype(np.float32)),
                    fit_type=SphereFitType.VOXEL,
                ),
            ),
            (
                "negative face index",
                lambda: fit_spheres_to_mesh(
                    (vertices, np.array([[-1, 1, 2]], dtype=np.int32)),
                    fit_type=SphereFitType.VOXEL,
                ),
            ),
            (
                "out of range face index",
                lambda: fit_spheres_to_mesh(
                    (vertices, np.array([[0, 1, 99]], dtype=np.int32)),
                    fit_type=SphereFitType.VOXEL,
                ),
            ),
            (
                "non-finite vertices",
                lambda: fit_spheres_to_mesh(
                    (np.where(np.arange(24).reshape(8, 3) == 0, np.nan, vertices).astype(np.float32), faces),
                    fit_type=SphereFitType.VOXEL,
                ),
            ),
            (
                "degenerate collapsed mesh",
                lambda: fit_spheres_to_mesh(
                    (np.zeros((8, 3), dtype=np.float32), faces),
                    fit_type=SphereFitType.VOXEL,
                ),
            ),
            (
                "degenerate planar mesh",
                lambda: fit_spheres_to_mesh(
                    (
                        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
                        np.array([[0, 1, 2]], dtype=np.int32),
                    ),
                    fit_type=SphereFitType.VOXEL,
                ),
            ),
            (
                "mesh wrong type",
                lambda: fit_spheres_to_mesh(None, fit_type=SphereFitType.VOXEL),
            ),
            (
                "num_spheres zero",
                lambda: fit_spheres_to_mesh(
                    (vertices, faces), num_spheres=0, fit_type=SphereFitType.VOXEL
                ),
            ),
            (
                "num_spheres negative",
                lambda: fit_spheres_to_mesh(
                    (vertices, faces), num_spheres=-1, fit_type=SphereFitType.VOXEL
                ),
            ),
            (
                "num_spheres float",
                lambda: fit_spheres_to_mesh(
                    (vertices, faces), num_spheres=1.5, fit_type=SphereFitType.VOXEL  # type: ignore[arg-type]
                ),
            ),
            (
                "sphere_density zero",
                lambda: fit_spheres_to_mesh(
                    (vertices, faces), num_spheres=4, fit_type=SphereFitType.VOXEL, sphere_density=0.0
                ),
            ),
            (
                "sphere_density nan",
                lambda: fit_spheres_to_mesh(
                    (vertices, faces), num_spheres=4, fit_type=SphereFitType.VOXEL, sphere_density=math.nan
                ),
            ),
            (
                "iterations negative",
                lambda: fit_spheres_to_mesh(
                    (vertices, faces), num_spheres=4, fit_type=SphereFitType.MORPHIT, iterations=-1
                ),
            ),
            (
                "coverage_weight negative",
                lambda: fit_spheres_to_mesh(
                    (vertices, faces),
                    num_spheres=4,
                    fit_type=SphereFitType.MORPHIT,
                    coverage_weight=-1.0,
                ),
            ),
            (
                "protrusion_weight negative",
                lambda: fit_spheres_to_mesh(
                    (vertices, faces),
                    num_spheres=4,
                    fit_type=SphereFitType.MORPHIT,
                    protrusion_weight=-1.0,
                ),
            ),
            (
                "compute_metrics wrong type",
                lambda: fit_spheres_to_mesh(
                    (vertices, faces),
                    num_spheres=4,
                    fit_type=SphereFitType.VOXEL,
                    compute_metrics="yes",  # type: ignore[arg-type]
                ),
            ),
            (
                "fit_type wrong type",
                lambda: fit_spheres_to_mesh(
                    (vertices, faces), num_spheres=4, fit_type=None  # type: ignore[arg-type]
                ),
            ),
            (
                "clip_plane wrong length",
                lambda: fit_spheres_to_mesh(
                    (vertices, faces),
                    num_spheres=4,
                    fit_type=SphereFitType.VOXEL,
                    clip_plane=((0.0, 0.0), 0.0),
                ),
            ),
            (
                "clip_plane zero normal",
                lambda: fit_spheres_to_mesh(
                    (vertices, faces),
                    num_spheres=4,
                    fit_type=SphereFitType.VOXEL,
                    clip_plane=((0.0, 0.0, 0.0), 0.0),
                ),
            ),
            (
                "clip_plane non-finite",
                lambda: fit_spheres_to_mesh(
                    (vertices, faces),
                    num_spheres=4,
                    fit_type=SphereFitType.VOXEL,
                    clip_plane=((0.0, 0.0, 1.0), math.inf),
                ),
            ),
            (
                "estimate empty mesh",
                lambda: estimate_sphere_count(
                    (np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32))
                ),
            ),
            (
                "estimate bad density",
                lambda: estimate_sphere_count((vertices, faces), sphere_density=-1.0),
            ),
        ]
        for label, call in bad_cases:
            with self.subTest(label=label):
                with self.assertRaises(ValueError) as caught:
                    call()
                self.assertIn("curobo_py:", str(caught.exception), label)

    def test_deterministic_repeated_fits_without_stale_state(self) -> None:
        mesh_a = _box_mesh(0.1)
        mesh_b = _box_mesh(0.2)
        first_a = fit_spheres_to_mesh(
            mesh_a,
            num_spheres=8,
            fit_type=SphereFitType.VOXEL,
            compute_metrics=True,
        )
        first_b = fit_spheres_to_mesh(
            mesh_b,
            num_spheres=8,
            fit_type=SphereFitType.VOXEL,
            compute_metrics=True,
        )
        morphit = fit_spheres_to_mesh(
            mesh_a,
            num_spheres=8,
            fit_type=SphereFitType.MORPHIT,
            iterations=5,
            compute_metrics=True,
        )
        second_a = fit_spheres_to_mesh(
            mesh_a,
            num_spheres=8,
            fit_type=SphereFitType.VOXEL,
            compute_metrics=True,
        )
        np.testing.assert_array_equal(first_a.centers, second_a.centers)
        np.testing.assert_array_equal(first_a.radii, second_a.radii)
        self.assertEqual(first_a.metrics, second_a.metrics)
        self.assertFalse(np.allclose(first_a.radii, first_b.radii))
        self.assertIsNotNone(morphit.metrics)
        first_a.centers.fill(999.0)
        third_a = fit_spheres_to_mesh(
            mesh_a,
            num_spheres=8,
            fit_type=SphereFitType.VOXEL,
            compute_metrics=True,
        )
        np.testing.assert_array_equal(third_a.centers, second_a.centers)
        self.assertTrue(bool(np.isfinite(third_a.centers).all()))

    def test_open_mesh_reports_warning(self) -> None:
        mesh = _box_mesh(0.1, drop_face=True)
        result = fit_spheres_to_mesh(
            mesh,
            num_spheres=8,
            fit_type=SphereFitType.MORPHIT,
            iterations=2,
            compute_metrics=False,
        )
        self.assertIn("not_watertight", result.debug_info["warnings"])

    def test_import_does_not_load_torch_or_trimesh(self) -> None:
        self.assertNotIn("trimesh", sys.modules)
        self.assertNotIn("torch", sys.modules)
        script = (
            "import sys; "
            "from curobo_py.sphere_fit import fit_spheres_to_mesh, SphereFitType; "
            "import numpy as np; "
            "v = np.array([[0,0,0],[0.1,0,0],[0.1,0.1,0],[0,0.1,0],"
            "[0,0,0.1],[0.1,0,0.1],[0.1,0.1,0.1],[0,0.1,0.1]], dtype=np.float32); "
            "f = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],"
            "[3,6,2],[3,7,6],[0,4,7],[0,7,3],[1,6,5],[1,2,6]], dtype=np.int32); "
            "fit_spheres_to_mesh((v, f), num_spheres=4, fit_type=SphereFitType.VOXEL); "
            "assert 'trimesh' not in sys.modules; "
            "assert 'torch' not in sys.modules; "
            "print('NO_OPTIONAL_IMPORTS_OK')"
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("NO_OPTIONAL_IMPORTS_OK", completed.stdout)


if __name__ == "__main__":
    unittest.main()
