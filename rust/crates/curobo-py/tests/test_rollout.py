# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior, T1-surface and golden tests for curobo_py.rollout."""

from __future__ import annotations

import dataclasses
import inspect
import json
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from curobo_py import _native
from curobo_py.rollout import RosenbrockCfg, RosenbrockRollout
from curobo_py.types import DeviceCfg, JointState

TESTS_DIR = Path(__file__).resolve().parent
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))
GOLDEN_DIR = TESTS_DIR.parents[2] / "fixtures" / "golden"
GOLDEN_FIXTURE = GOLDEN_DIR / "analytical" / "lbfgs_rosenbrock.safetensors"
MANIFEST = json.loads((GOLDEN_DIR / "manifest.json").read_text(encoding="utf-8"))
GOLDEN_ENTRY = next(
    fixture for fixture in MANIFEST["fixtures"] if fixture["name"] == "lbfgs_rosenbrock"
)
GOLDEN_ATOL = np.float32(GOLDEN_ENTRY["tolerance"]["atol"])
GOLDEN_RTOL = np.float32(GOLDEN_ENTRY["tolerance"]["rtol"])


def _cfg(**overrides: Any) -> RosenbrockCfg:
    values: Dict[str, Any] = {"device_cfg": DeviceCfg()}
    values.update(overrides)
    return RosenbrockCfg(**values)


def _rollout(**overrides: Any) -> RosenbrockRollout:
    return RosenbrockRollout(_cfg(**overrides))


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


def _check_parameters(
    case: unittest.TestCase,
    actual_params: List[inspect.Parameter],
    expected_params: List[Dict[str, Any]],
    label: str,
) -> None:
    case.assertEqual(
        [param.name for param in actual_params],
        [param["name"] for param in expected_params],
        label,
    )
    for expected, actual in zip(expected_params, actual_params):
        case.assertEqual(actual.kind.name, expected["kind"], f"{label}.{expected['name']}")
        if not expected["has_default"]:
            case.assertIs(actual.default, inspect.Parameter.empty, expected["name"])
            continue
        default_desc = expected["default"]
        if default_desc["kind"] == "literal":
            case.assertTrue(
                _literal_matches(actual.default, default_desc["python_type"]),
                f"{label}.{expected['name']}: {actual.default!r}",
            )
            case.assertEqual(
                actual.default, default_desc["value"], f"{label}.{expected['name']}"
            )


def _static_member_params(raw: Any) -> List[inspect.Parameter]:
    if isinstance(raw, (staticmethod, classmethod)):
        function = raw.__func__
    else:
        function = raw
    params = list(inspect.signature(function).parameters.values())
    return params[1:]


def _closed_form_value(x: Any, a: float = 1.0, b: float = 100.0) -> np.float32:
    array = np.asarray(x, dtype=np.float32)
    a32 = np.float32(a)
    b32 = np.float32(b)
    total = np.float32(0.0)
    for index in range(array.shape[-1] - 1):
        term1 = a32 - array[..., index]
        term2 = array[..., index + 1] - array[..., index] * array[..., index]
        total = total + term1 * term1 + b32 * term2 * term2
    return np.float32(total)


def _closed_form_gradient(
    x: Any, a: float = 1.0, b: float = 100.0
) -> np.ndarray:
    array = np.asarray(x, dtype=np.float32)
    gradient = np.zeros_like(array, dtype=np.float32)
    a32 = np.float32(a)
    b32 = np.float32(b)
    for index in range(array.shape[-1] - 1):
        xi = array[..., index]
        term1 = a32 - xi
        term2 = array[..., index + 1] - xi * xi
        gradient[..., index] += (
            np.float32(-2.0) * term1 - np.float32(4.0) * b32 * xi * term2
        )
        gradient[..., index + 1] += np.float32(2.0) * b32 * term2
    return gradient


def _golden_tensor(name: str) -> np.ndarray:
    with GOLDEN_FIXTURE.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_size))
        entry = header[name]
        start, end = entry["data_offsets"]
        handle.seek(8 + header_size + start)
        payload = handle.read(end - start)
    if entry["dtype"] != "F32":
        raise AssertionError(f"{name}: unexpected golden dtype {entry['dtype']}")
    array = np.frombuffer(payload, dtype=np.float32).copy()
    return array.reshape(entry["shape"])


def _lbfgs_two_loop(gradient: np.ndarray, history: List[Any]) -> np.ndarray:
    q = gradient.copy()
    alphas: List[np.float32] = []
    for step, change, rho in reversed(history):
        alpha = rho * np.dot(step, q)
        q = q - alpha * change
        alphas.append(alpha)
    r = q
    for (step, change, rho), alpha in zip(history, reversed(alphas)):
        beta = rho * np.dot(change, r)
        r = r + step * (alpha - beta)
    return -r


def _lbfgs_minimize(
    rollout: RosenbrockRollout,
    x0: np.ndarray,
    *,
    memory: int = 5,
    max_iterations: int = 150,
) -> np.ndarray:
    x = np.array(x0, dtype=np.float32, copy=True)
    value, gradient = rollout.value_and_gradient(x)
    value = np.float32(value)
    history: List[Any] = []
    c1 = np.float32(1e-4)
    tolerance = np.float32(1e-8)
    for _ in range(max_iterations):
        if np.max(np.abs(gradient)) <= tolerance:
            break
        direction = _lbfgs_two_loop(gradient, history)
        slope = np.float32(np.dot(gradient, direction))
        if slope >= np.float32(0.0):
            direction = -gradient
            slope = np.float32(np.dot(gradient, direction))
        alpha = np.float32(1.0)
        accepted = False
        for _ in range(40):
            candidate = x + alpha * direction
            candidate_value = np.float32(rollout.value(candidate))
            if candidate_value <= value + c1 * alpha * slope:
                accepted = True
                break
            alpha = alpha * np.float32(0.5)
        if not accepted:
            break
        step = alpha * direction
        x_new = x + step
        new_value, new_gradient = rollout.value_and_gradient(x_new)
        new_value = np.float32(new_value)
        change = new_gradient - gradient
        curvature = np.float32(np.dot(change, step))
        if np.dot(step, change) > np.float32(1e-14):
            history.append((step, change, np.float32(1.0) / curvature))
            if len(history) > memory:
                history.pop(0)
        x, value, gradient = x_new, new_value, new_gradient
    return x


class TestT1Surface(unittest.TestCase):
    def test_module_all_matches_t1(self) -> None:
        import curobo_py.rollout as rollout_module

        expected = SURFACE["modules"]["curobo.rollout"]["all"]
        self.assertEqual(list(rollout_module.__all__), expected)

    def test_rosenbrock_cfg_dataclass_matches_t1(self) -> None:
        record = SURFACE["symbols"]["curobo.rollout.RosenbrockCfg"]
        self.assertTrue(dataclasses.is_dataclass(RosenbrockCfg))
        self.assertEqual(
            [field.name for field in dataclasses.fields(RosenbrockCfg)],
            [field["name"] for field in record["dataclass"]["fields"]],
        )
        signature = inspect.signature(RosenbrockCfg)
        _check_parameters(
            self,
            list(signature.parameters.values()),
            record["constructor"]["parameters"],
            "RosenbrockCfg",
        )
        for expected in record["dataclass"]["fields"]:
            field = next(
                item
                for item in dataclasses.fields(RosenbrockCfg)
                if item.name == expected["name"]
            )
            if expected["required"]:
                self.assertIs(field.default, dataclasses.MISSING)
                continue
            default_desc = expected["default"]
            self.assertTrue(
                _literal_matches(field.default, default_desc["python_type"]),
                expected["name"],
            )
            self.assertEqual(field.default, default_desc["value"], expected["name"])
        create_record = record["members"]["create"]
        self.assertEqual(inspect.getattr_static(RosenbrockCfg, "create").__class__, classmethod)
        _check_parameters(
            self,
            _static_member_params(inspect.getattr_static(RosenbrockCfg, "create")),
            create_record["parameters"],
            "RosenbrockCfg.create",
        )
        default_cfg = RosenbrockCfg.create({})
        self.assertEqual(default_cfg.a, 1.0)
        self.assertEqual(default_cfg.b, 100.0)
        self.assertEqual(default_cfg.dimensions, 2)
        self.assertEqual(default_cfg.time_horizon, 1)
        self.assertEqual(default_cfg.time_action_horizon, 1)
        self.assertFalse(default_cfg.sum_horizon)
        self.assertEqual(default_cfg.sampler_seed, 1312)
        self.assertIsInstance(default_cfg.device_cfg, DeviceCfg)
        custom_cfg = RosenbrockCfg.create(
            {
                "a": 2.0,
                "b": 10.0,
                "dimensions": 3,
                "time_horizon": 2,
                "time_action_horizon": 2,
                "sum_horizon": True,
                "sampler_seed": 7,
            },
            device_cfg=default_cfg.device_cfg,
        )
        self.assertEqual(
            (custom_cfg.a, custom_cfg.b, custom_cfg.dimensions),
            (2.0, 10.0, 3),
        )
        self.assertEqual(
            (custom_cfg.time_horizon, custom_cfg.time_action_horizon),
            (2, 2),
        )
        self.assertTrue(custom_cfg.sum_horizon)
        self.assertEqual(custom_cfg.sampler_seed, 7)

    def test_rosenbrock_rollout_member_surface_matches_t1(self) -> None:
        record = SURFACE["symbols"]["curobo.rollout.RosenbrockRollout"]
        self.assertFalse(dataclasses.is_dataclass(RosenbrockRollout))
        signature = inspect.signature(RosenbrockRollout)
        _check_parameters(
            self,
            list(signature.parameters.values()),
            record["constructor"]["parameters"],
            "RosenbrockRollout",
        )
        members = record["members"]
        self.assertEqual(len(members), record["member_count"])
        instance = _rollout()
        for name, member in members.items():
            expected_kind = member["kind"]
            try:
                raw = inspect.getattr_static(RosenbrockRollout, name)
                has_static = True
            except AttributeError:
                raw = None
                has_static = False
            if expected_kind == "attribute" and member.get("scope") == "instance":
                self.assertFalse(has_static, name)
                self.assertIn(name, RosenbrockRollout.__init__.__code__.co_names, name)
                self.assertTrue(hasattr(instance, name), name)
                continue
            self.assertTrue(has_static, name)
            if expected_kind == "property":
                self.assertIsInstance(raw, property, name)
                self.assertEqual(raw.fset is not None, bool(member["has_setter"]), name)
                _check_parameters(
                    self,
                    list(inspect.signature(raw.fget).parameters.values())[1:],
                    member["parameters"],
                    name,
                )
                if member["has_setter"]:
                    _check_parameters(
                        self,
                        list(inspect.signature(raw.fset).parameters.values())[1:],
                        member["setter_parameters"],
                        f"{name}.setter",
                    )
            elif expected_kind in ("method", "staticmethod", "classmethod"):
                if expected_kind == "classmethod":
                    self.assertIsInstance(raw, classmethod, name)
                elif expected_kind == "staticmethod":
                    self.assertIsInstance(raw, staticmethod, name)
                else:
                    self.assertTrue(inspect.isfunction(raw), name)
                _check_parameters(
                    self,
                    _static_member_params(raw),
                    member["parameters"],
                    name,
                )
            else:
                self.fail(f"{name}: unsupported expected member kind {expected_kind}")


class TestValueAndGradient(unittest.TestCase):
    def test_known_points_match_closed_form(self) -> None:
        rollout = _rollout()
        for point, expected_value, expected_gradient in (
            ([0.0, 0.0], np.float32(1.0), np.array([-2.0, 0.0], dtype=np.float32)),
            ([1.0, 1.0], np.float32(0.0), np.array([0.0, 0.0], dtype=np.float32)),
            (
                [-1.2, 1.0],
                np.float32(24.2),
                np.array([-215.6, -88.0], dtype=np.float32),
            ),
        ):
            value = rollout.value(np.array(point, dtype=np.float32))
            gradient = rollout.gradient(np.array(point, dtype=np.float32))
            combined_value, combined_gradient = rollout.value_and_gradient(
                np.array(point, dtype=np.float32)
            )
            self.assertIsInstance(value, float)
            self.assertAlmostEqual(value, float(expected_value), places=4)
            self.assertIsInstance(gradient, np.ndarray)
            self.assertEqual(gradient.dtype, np.dtype("float32"))
            self.assertEqual(gradient.shape, (2,))
            self.assertTrue(gradient.flags.c_contiguous)
            np.testing.assert_allclose(gradient, expected_gradient, atol=1e-4)
            self.assertAlmostEqual(combined_value, float(expected_value), places=4)
            np.testing.assert_allclose(combined_gradient, expected_gradient, atol=1e-4)

    def test_general_dimensions_match_closed_form(self) -> None:
        cases = (
            (3, 2.0, 10.0),
            (4, 1.0, 100.0),
            (2, 0.5, 3.0),
        )
        for dimensions, a, b in cases:
            rollout = _rollout(a=a, b=b, dimensions=dimensions)
            x = np.linspace(-1.0, 0.5, dimensions, dtype=np.float32)
            value = rollout.value(x)
            gradient = rollout.gradient(x)
            expected_value = _closed_form_value(x, a, b)
            expected_gradient = _closed_form_gradient(x, a, b)
            self.assertAlmostEqual(value, float(expected_value), places=3)
            np.testing.assert_allclose(
                gradient,
                expected_gradient,
                rtol=1e-5,
                atol=1e-4,
            )
            combined_value, combined_gradient = rollout.value_and_gradient(x)
            self.assertAlmostEqual(combined_value, value, places=6)
            np.testing.assert_allclose(combined_gradient, gradient, atol=0.0)

    def test_batch_value_and_gradient_shapes(self) -> None:
        rollout = _rollout()
        batch = np.array(
            [[-1.2, 1.0], [0.5, -0.25], [1.0, 1.0]], dtype=np.float32
        )
        values = rollout.value(batch)
        gradients = rollout.gradient(batch)
        combined_values, combined_gradients = rollout.value_and_gradient(batch)
        self.assertIsInstance(values, np.ndarray)
        self.assertEqual(values.dtype, np.dtype("float32"))
        self.assertEqual(values.shape, (3,))
        self.assertEqual(gradients.dtype, np.dtype("float32"))
        self.assertEqual(gradients.shape, (3, 2))
        self.assertTrue(gradients.flags.c_contiguous)
        self.assertEqual(combined_values.shape, (3,))
        self.assertEqual(combined_gradients.shape, (3, 2))
        for row in range(batch.shape[0]):
            expected_value = _closed_form_value(batch[row])
            expected_gradient = _closed_form_gradient(batch[row])
            self.assertAlmostEqual(float(values[row]), float(expected_value), places=4)
            np.testing.assert_allclose(
                gradients[row], expected_gradient, rtol=1e-5, atol=1e-4
            )
            self.assertAlmostEqual(
                float(combined_values[row]), float(values[row]), places=6
            )
            np.testing.assert_allclose(combined_gradients[row], gradients[row], atol=0.0)

    def test_malformed_inputs_raise_value_error(self) -> None:
        rollout = _rollout()
        for bad in (
            [1.0],
            [1.0, 2.0, 3.0],
            [[1.0, 2.0, 3.0]],
            [["a", "b"]],
            np.array([1.0 + 1.0j, 2.0], dtype=np.complex64),
            [np.nan, 1.0],
            [np.inf, 1.0],
            [-np.inf, 1.0],
            np.zeros((0, 2), dtype=np.float32),
        ):
            for method in (rollout.value, rollout.gradient, rollout.value_and_gradient):
                with self.subTest(method=method.__name__, bad=bad):
                    with self.assertRaises(ValueError):
                        method(bad)

    def test_invalid_config_and_updates_raise_value_error(self) -> None:
        for overrides in (
            {"dimensions": 1},
            {"dimensions": 0},
            {"time_horizon": 0},
            {"time_action_horizon": 0},
            {"a": float("nan")},
            {"b": float("inf")},
            {"sampler_seed": -1},
            {"device_cfg": "cpu"},
            {"sum_horizon": 1},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    _rollout(**overrides)
        with self.assertRaises(ValueError):
            RosenbrockRollout("not-a-cfg")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RosenbrockRollout(_cfg(), use_cuda_graph="yes")  # type: ignore[arg-type]
        rollout = _rollout()
        original_value = rollout.value(np.array([0.0, 0.0], dtype=np.float32))
        with self.assertRaises(ValueError):
            rollout.update_params(a=float("nan"))
        with self.assertRaises(ValueError):
            rollout.update_params(b=float("inf"))
        self.assertEqual(
            rollout.a, 1.0
        )
        self.assertAlmostEqual(
            rollout.value(np.array([0.0, 0.0], dtype=np.float32)),
            original_value,
            places=6,
        )


class TestNumpyRolloutProtocol(unittest.TestCase):
    def test_properties_match_t1_shapes(self) -> None:
        rollout = _rollout(dimensions=3, time_horizon=1, time_action_horizon=1)
        self.assertEqual(rollout.action_dim, 3)
        self.assertEqual(rollout.horizon, 1)
        self.assertEqual(rollout.action_horizon, 1)
        self.assertEqual(rollout.dt, 1.0)
        self.assertEqual(rollout.batch_size, 1)
        self.assertEqual(rollout.state_bounds, {"position": [-2.048, 2.048]})
        native_bounds = _native.RosenbrockRollout(1.0, 100.0, 3, 1, 1, 1312).state_bounds()
        np.testing.assert_allclose(native_bounds, [-2.048, 2.048], atol=1e-6)
        lows = rollout.action_bound_lows
        highs = rollout.action_bound_highs
        self.assertEqual(lows.dtype, np.dtype("float32"))
        self.assertEqual(highs.dtype, np.dtype("float32"))
        self.assertEqual(lows.shape, (3,))
        self.assertEqual(highs.shape, (3,))
        self.assertTrue(np.all(lows == np.float32(-1.5)))
        self.assertTrue(np.all(highs == np.float32(2.0)))
        bounds = rollout.action_bounds
        self.assertEqual(bounds.shape, (2, 3))
        self.assertEqual(bounds.dtype, np.dtype("float32"))
        np.testing.assert_array_equal(bounds[0], lows)
        np.testing.assert_array_equal(bounds[1], highs)
        rollout.batch_size = 4
        self.assertEqual(rollout.batch_size, 4)
        with self.assertRaises(ValueError):
            rollout.batch_size = 0  # type: ignore[assignment]
        with self.assertRaises(ValueError):
            rollout.update_batch_size(0)
        with self.assertRaises(ValueError):
            rollout.update_batch_size("2")  # type: ignore[arg-type]

    def test_default_construction_uses_default_config(self) -> None:
        rollout = RosenbrockRollout()
        self.assertEqual(rollout.dimensions, 2)
        self.assertEqual(rollout.a, 1.0)
        self.assertEqual(rollout.b, 100.0)
        self.assertAlmostEqual(rollout.value([0.0, 0.0]), 1.0, places=6)
        with_graph_flag = RosenbrockRollout(_cfg(), use_cuda_graph=True)
        self.assertAlmostEqual(with_graph_flag.value([0.0, 0.0]), 1.0, places=6)

    def test_config_attributes_are_exposed_and_evaluated(self) -> None:
        cfg = _cfg(
            a=2.0,
            b=50.0,
            dimensions=3,
            time_horizon=2,
            time_action_horizon=1,
            sum_horizon=True,
            sampler_seed=99,
        )
        rollout = RosenbrockRollout(cfg)
        self.assertEqual(rollout.a, 2.0)
        self.assertEqual(rollout.b, 50.0)
        self.assertEqual(rollout.dimensions, 3)
        self.assertEqual(rollout.time_horizon, 2)
        self.assertEqual(rollout.time_action_horizon, 1)
        self.assertTrue(rollout.sum_horizon)
        self.assertEqual(rollout.sampler_seed, 99)
        self.assertIs(rollout.device_cfg, cfg.device_cfg)
        self.assertIsNone(rollout.start_state)
        self.assertIsNone(rollout.rollout_instance_name)
        self.assertIsNotNone(rollout.act_sample_gen)
        actions = np.array([[[0.5, -0.25, 0.125]]], dtype=np.float32)
        result = rollout.evaluate_action(actions)
        expected = _closed_form_value(actions[0, 0], a=2.0, b=50.0)
        total = result.costs_and_constraints.get_sum_cost(sum_horizon=True)
        self.assertEqual(total.shape, (1,))
        np.testing.assert_allclose(total[0], expected, rtol=1e-5, atol=1e-4)

    def test_deterministic_sampling_and_initial_action(self) -> None:
        rollout = _rollout(dimensions=2, sampler_seed=13)
        samples = rollout.sample_random_actions(4)
        self.assertEqual(samples.dtype, np.dtype("float32"))
        self.assertEqual(samples.shape, (4, 2))
        self.assertTrue(np.all(samples >= np.float32(-1.5)))
        self.assertTrue(np.all(samples < np.float32(2.0)))
        repeated = rollout.sample_random_actions(4)
        np.testing.assert_array_equal(samples, repeated)
        self.assertEqual(rollout.sample_random_actions(0).shape, (0, 2))
        unbounded = rollout.sample_random_actions(4, bounded=False)
        self.assertEqual(unbounded.shape, (4, 2))
        self.assertTrue(np.all(unbounded >= np.float32(0.0)))
        self.assertTrue(np.all(unbounded < np.float32(1.0)))
        np.testing.assert_allclose(
            samples,
            np.float32(-1.5) + unbounded * np.float32(3.5),
            rtol=1e-6,
            atol=1e-6,
        )
        sampler_samples = rollout.act_sample_gen.get_samples(4)
        np.testing.assert_array_equal(sampler_samples, unbounded)
        self.assertIsNone(rollout.reset_seed())
        self.assertIsNone(rollout.act_sample_gen.reset())
        np.testing.assert_array_equal(rollout.sample_random_actions(4), samples)

        rollout.batch_size = 3
        initial = rollout.get_initial_action()
        self.assertEqual(initial.dtype, np.dtype("float32"))
        self.assertEqual(initial.shape, (3, 1, 2))
        self.assertTrue(np.all(initial >= np.float32(-1.5)))
        self.assertTrue(np.all(initial < np.float32(2.0)))
        np.testing.assert_array_equal(initial, rollout.get_initial_action())
        np.testing.assert_array_equal(initial.reshape(3, 2), samples[:3])
        zeros = rollout.get_initial_action(use_random=False, use_zero=True)
        self.assertEqual(zeros.shape, (3, 1, 2))
        self.assertTrue(np.all(zeros == np.float32(0.0)))
        with self.assertRaises(ValueError):
            rollout.get_initial_action(use_random=False, use_zero=False)
        with self.assertRaises(ValueError):
            rollout.sample_random_actions(-1)

    def test_action_horizon_layout_matches_t1(self) -> None:
        rollout = _rollout(dimensions=2, time_horizon=2, time_action_horizon=2)
        rollout.batch_size = 2
        initial = rollout.get_initial_action()
        self.assertEqual(initial.shape, (2, 2, 2))
        samples = rollout.sample_random_actions(4)
        self.assertEqual(samples.shape, (4, 2))
        np.testing.assert_array_equal(initial.reshape(4, 2), samples)

    def test_evaluate_action_and_metrics_match_closed_form(self) -> None:
        rollout = _rollout()
        actions = np.array(
            [[[-1.2, 1.0]], [[0.5, -0.25]]], dtype=np.float32
        )
        result = rollout.evaluate_action(actions)
        self.assertEqual(rollout.batch_size, 2)
        self.assertEqual(result.actions.dtype, np.dtype("float32"))
        np.testing.assert_array_equal(result.actions, actions)
        self.assertIsInstance(result.state, JointState)
        self.assertEqual(result.state.position.shape, (2, 1, 2))
        np.testing.assert_array_equal(result.state.position, actions)
        costs = result.costs_and_constraints
        self.assertEqual(costs.costs.names, ["rosenbrock"])
        self.assertEqual(costs.costs.values[0].shape, (2, 1, 1))
        expected_steps = np.stack(
            [
                np.array([_closed_form_value(row[0])], dtype=np.float32)
                for row in actions
            ],
            axis=0,
        )
        per_step = costs.get_sum_cost(sum_horizon=False)
        self.assertEqual(per_step.shape, (2, 1))
        np.testing.assert_allclose(per_step, expected_steps, rtol=1e-5, atol=1e-4)
        total = costs.get_sum_cost(sum_horizon=True)
        self.assertEqual(total.shape, (2,))
        np.testing.assert_allclose(total, expected_steps[:, 0], rtol=1e-5, atol=1e-4)
        combined = costs.get_sum_cost_and_constraint(sum_horizon=True)
        self.assertEqual(combined.shape, (2,))
        np.testing.assert_array_equal(combined, total)
        self.assertTrue(costs.get_feasible())
        repeated = rollout.evaluate_action(actions)
        np.testing.assert_array_equal(
            repeated.costs_and_constraints.get_sum_cost(sum_horizon=True), total
        )

        state = JointState.from_position(actions.copy())
        metrics = rollout.compute_metrics_from_state(state)
        self.assertIs(metrics.state, state)
        self.assertTrue(metrics.feasible)
        self.assertEqual(metrics.convergence.shape, (2, 1))
        np.testing.assert_allclose(
            metrics.convergence, expected_steps, rtol=1e-5, atol=1e-4
        )
        np.testing.assert_allclose(
            metrics.costs_and_constraints.get_sum_cost(sum_horizon=True),
            total,
            rtol=1e-5,
            atol=1e-4,
        )
        action_metrics = rollout.compute_metrics_from_action(actions)
        self.assertEqual(action_metrics.actions.shape, (2, 1, 2))
        np.testing.assert_array_equal(action_metrics.actions, actions)
        self.assertEqual(action_metrics.costs_and_constraints.costs.names, ["rosenbrock"])

    def test_evaluate_action_rejects_malformed_inputs(self) -> None:
        rollout = _rollout()
        for bad in (
            np.zeros((2, 2), dtype=np.float32),
            np.zeros((2, 1, 3), dtype=np.float32),
            np.zeros((0, 1, 2), dtype=np.float32),
            np.zeros((2, 0, 2), dtype=np.float32),
            np.full((2, 1, 2), np.nan, dtype=np.float32),
            np.array([[["a", "b"]]]),
            np.zeros((2, 1, 2), dtype=np.complex64),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    rollout.evaluate_action(bad)
        with self.assertRaises(ValueError):
            rollout.compute_metrics_from_state(object())
        with self.assertRaises(ValueError):
            rollout.compute_metrics_from_action(np.zeros((2, 1, 3), dtype=np.float32))

    def test_lifecycle_updates_and_parameters(self) -> None:
        rollout = _rollout()
        self.assertIsNone(rollout.start_state)
        self.assertIsNone(rollout.rollout_instance_name)
        self.assertEqual(rollout.get_all_cost_components(), {})
        self.assertTrue(rollout.update_dt(0.5))
        self.assertEqual(rollout.dt, 1.0)
        self.assertTrue(rollout.reset())
        self.assertTrue(rollout.reset_shape())
        self.assertTrue(rollout.reset_cuda_graph())
        self.assertIsNone(rollout.reset_seed())
        point = np.array([0.0, 0.0], dtype=np.float32)
        self.assertAlmostEqual(rollout.value(point), 1.0, places=6)
        self.assertTrue(rollout.update_params(a=2.0))
        self.assertEqual(rollout.a, 2.0)
        self.assertAlmostEqual(rollout.value(point), 4.0, places=6)
        self.assertTrue(rollout.update_params(b=10.0))
        self.assertEqual(rollout.b, 10.0)
        self.assertTrue(rollout.update_params())
        self.assertEqual(rollout.a, 2.0)
        self.assertEqual(rollout.b, 10.0)
        self.assertTrue(rollout.update_params(a=1.0, b=100.0))
        self.assertAlmostEqual(rollout.value(point), 1.0, places=6)
        self.assertTrue(rollout.reset())
        self.assertAlmostEqual(rollout.value(point), 1.0, places=6)


class TestGoldenConvergence(unittest.TestCase):
    def _assert_matches_golden(self, dimensions: int) -> None:
        rollout = _rollout(dimensions=dimensions)
        x0 = _golden_tensor(f"rosenbrock_{dimensions}d_x0")
        expected = _golden_tensor(f"rosenbrock_{dimensions}d_final_x")
        actual = _lbfgs_minimize(rollout, x0)
        self.assertEqual(actual.dtype, np.dtype("float32"))
        self.assertEqual(actual.shape, expected.shape)
        error = np.max(np.abs(actual - expected))
        allowed = GOLDEN_ATOL + GOLDEN_RTOL * np.abs(expected)
        self.assertTrue(
            np.all(np.abs(actual - expected) <= allowed),
            f"{dimensions}d error={error} actual={actual} expected={expected}",
        )
        self.assertLessEqual(float(error), float(GOLDEN_ATOL))

    def test_lbfgs_matches_golden_lbfgs_rosenbrock_2d(self) -> None:
        self._assert_matches_golden(2)

    def test_lbfgs_matches_golden_lbfgs_rosenbrock_4d(self) -> None:
        self._assert_matches_golden(4)


class TestNoTorchAndUnusedScaffold(unittest.TestCase):
    def test_import_and_use_without_torch(self) -> None:
        code = (
            "import importlib.abc, sys\n"
            "class Block(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname == 'torch' or fullname.startswith('torch.'):\n"
            "            raise ImportError('torch blocked')\n"
            "        return None\n"
            "sys.meta_path.insert(0, Block())\n"
            "import curobo_py.rollout as rollout_module\n"
            "from curobo_py.types import DeviceCfg\n"
            "cfg = rollout_module.RosenbrockCfg(DeviceCfg(), a=1.0, b=100.0)\n"
            "rollout = rollout_module.RosenbrockRollout(cfg)\n"
            "value, gradient = rollout.value_and_gradient([0.0, 0.0])\n"
            "assert abs(value - 1.0) < 1e-5\n"
            "assert gradient.shape == (2,)\n"
            "assert not any(name == 'torch' or name.startswith('torch.')"
            " for name in sys.modules)\n"
            "print('ROLLOUT_NO_TORCH_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"stdout={proc.stdout} stderr={proc.stderr}",
        )
        self.assertIn("ROLLOUT_NO_TORCH_OK", proc.stdout)

    def test_curobo_rollout_scaffold_remains_unused(self) -> None:
        rust_root = TESTS_DIR.parents[2]
        scaffold = (rust_root / "crates" / "curobo-rollout" / "src" / "lib.rs").read_text(
            encoding="utf-8"
        )
        self.assertIn("Scaffold only", scaffold)
        cargo = (rust_root / "crates" / "curobo-py" / "Cargo.toml").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("curobo-rollout", cargo)


if __name__ == "__main__":
    unittest.main()
