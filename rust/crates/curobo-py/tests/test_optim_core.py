#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Behavior and T1-surface tests for the curobo_py.optim core optimizers."""

from __future__ import annotations

import dataclasses
import inspect
import json
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from curobo_py.optim import (
    EvolutionStrategies,
    EvolutionStrategiesCfg,
    LBFGSOpt,
    LBFGSOptCfg,
    MPPI,
    MPPICfg,
    MultiStageOptimizer,
)
from curobo_py.types import DeviceCfg

TESTS_DIR = Path(__file__).resolve().parent
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))
REGISTRY = json.loads(
    (TESTS_DIR / "api_contract_registry.json").read_text(encoding="utf-8")
)
TARGET_SYMBOLS = (
    "MPPICfg",
    "MPPI",
    "EvolutionStrategiesCfg",
    "EvolutionStrategies",
    "LBFGSOptCfg",
    "LBFGSOpt",
    "MultiStageOptimizer",
)
TARGET = np.array([0.5, -0.75], dtype=np.float32)


class _NumpyCostCollection:
    def __init__(self, costs: np.ndarray) -> None:
        self._costs = np.ascontiguousarray(costs, dtype=np.float32)

    def get_sum_cost_and_constraint(
        self, sum_horizon: bool = False, include_all_hybrid: bool = True
    ) -> np.ndarray:
        if sum_horizon:
            return np.ascontiguousarray(np.sum(self._costs, axis=1), dtype=np.float32)
        return self._costs


class _NumpyRolloutResult:
    def __init__(self, actions: np.ndarray, costs: np.ndarray) -> None:
        self.actions = actions
        self.costs_and_constraints = _NumpyCostCollection(costs)


class _QuadraticRollout:
    """Local numpy Rollout protocol minimizing sum_i (x_i - target_i)^2."""

    def __init__(
        self,
        *,
        action_dim: int = 2,
        action_horizon: int = 1,
        return_array: bool = False,
        with_gradient: bool = True,
        initial_value: float = 0.0,
        target: Tuple[float, ...] = (0.5, -0.75),
    ) -> None:
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.horizon = int(action_horizon)
        self.target = np.asarray(target, dtype=np.float32)
        self.action_bound_lows = np.full(self.action_dim, -2.5, dtype=np.float32)
        self.action_bound_highs = np.full(self.action_dim, 2.5, dtype=np.float32)
        self.batch_size = 1
        self.return_array = bool(return_array)
        self.with_gradient = bool(with_gradient)
        self.initial_value = np.float32(initial_value)
        self.evaluated_points: List[np.ndarray] = []
        self.gradient_points: List[np.ndarray] = []
        self.updated_params: List[Tuple[Any, Dict[str, Any]]] = []
        self.updated_goal_dt: List[Any] = []
        self.reset_shape_calls = 0
        self.reset_cuda_graph_calls = 0

    def update_batch_size(self, batch_size: int) -> None:
        self.batch_size = int(batch_size)

    def get_initial_action(
        self, use_random: bool = True, use_zero: bool = False, **kwargs: Any
    ) -> np.ndarray:
        return np.full(
            (self.batch_size, self.action_horizon, self.action_dim),
            self.initial_value,
            dtype=np.float32,
        )

    def value(self, x: Any) -> Any:
        rows = np.asarray(x, dtype=np.float32)
        cost = np.sum((rows - self.target) ** 2, axis=-1, dtype=np.float32)
        if rows.ndim == 1:
            return float(cost)
        return np.ascontiguousarray(cost, dtype=np.float32)

    def gradient(self, x: Any) -> np.ndarray:
        rows = np.asarray(x, dtype=np.float32)
        return np.ascontiguousarray(
            np.float32(2.0) * (rows - self.target), dtype=np.float32
        )

    def value_and_gradient(self, x: Any) -> Tuple[Any, np.ndarray]:
        rows = np.asarray(x, dtype=np.float32)
        self.gradient_points.append(rows.copy())
        return self.value(rows), self.gradient(rows)

    def evaluate_action(self, act_seq: Any, **kwargs: Any) -> Any:
        acts = np.asarray(act_seq, dtype=np.float32)
        self.evaluated_points.append(acts.copy())
        costs = np.sum((acts - self.target) ** 2, axis=-1, dtype=np.float32)
        if self.return_array:
            return np.ascontiguousarray(costs, dtype=np.float32)
        return _NumpyRolloutResult(acts.copy(), costs)

    def compute_metrics_from_action(self, act_seq: Any, **kwargs: Any) -> Dict[str, Any]:
        acts = np.asarray(act_seq, dtype=np.float32)
        return {
            "actions": acts.copy(),
            "costs": np.sum((acts - self.target) ** 2, axis=-1, dtype=np.float32),
        }

    def update_params(self, goal: Any, **kwargs: Any) -> bool:
        self.updated_params.append((goal, dict(kwargs)))
        return True

    def update_goal_dt(self, goal: Any) -> None:
        self.updated_goal_dt.append(goal)

    def reset_shape(self) -> bool:
        self.reset_shape_calls += 1
        return True

    def reset_cuda_graph(self) -> bool:
        self.reset_cuda_graph_calls += 1
        return True


class _ValueOnlyRollout(_QuadraticRollout):
    """Quadratic rollout without value_and_gradient to exercise finite differences."""

    value_and_gradient = None
    gradient = None

    def __init__(self) -> None:
        super().__init__()
        self.with_gradient = False


def _cost(action: np.ndarray) -> float:
    delta = np.asarray(action, dtype=np.float32) - TARGET
    return float(np.sum(delta * delta, dtype=np.float32))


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


def _decode_literal(desc: Dict[str, Any]) -> Any:
    python_type = desc.get("python_type")
    value = desc.get("value")
    if python_type == "NoneType":
        return None
    if python_type == "bool":
        return bool(value)
    if python_type == "int":
        return int(value)
    if python_type == "float":
        return float(value)
    if python_type == "str":
        return str(value)
    if python_type == "tuple":
        return tuple(value)
    if python_type == "list":
        return list(value)
    if python_type == "dict":
        return dict(value)
    return value


def _check_parameters(
    case: unittest.TestCase,
    actual: List[inspect.Parameter],
    expected: List[Dict[str, Any]],
    label: str,
) -> None:
    case.assertEqual(
        [param.name for param in actual],
        [param["name"] for param in expected],
        f"{label}: parameter names",
    )
    for spec, param in zip(expected, actual):
        name = spec["name"]
        case.assertEqual(param.kind.name, spec["kind"], f"{label}.{name}: kind")
        if not spec["has_default"]:
            case.assertIs(param.default, inspect.Parameter.empty, f"{label}.{name}")
            continue
        desc = spec["default"]
        if desc["kind"] == "literal":
            expected_value = _decode_literal(desc)
            case.assertTrue(
                _literal_matches(param.default, desc["python_type"]),
                f"{label}.{name}: type of {param.default!r}",
            )
            case.assertEqual(param.default, expected_value, f"{label}.{name}: value")
        else:
            case.assertIsNot(
                param.default, inspect.Parameter.empty, f"{label}.{name}: default"
            )


def _check_dataclass_fields(
    case: unittest.TestCase, cls: Any, record: Dict[str, Any]
) -> None:
    expected_fields = record["dataclass"]["fields"]
    actual_fields = list(dataclasses.fields(cls))
    case.assertEqual(
        [field.name for field in actual_fields],
        [spec["name"] for spec in expected_fields],
        f"{cls.__name__}: field order",
    )
    for field, spec in zip(actual_fields, expected_fields):
        desc = spec["default"]
        name = spec["name"]
        if desc["kind"] == "literal":
            case.assertIsNot(
                field.default, dataclasses.MISSING, f"{cls.__name__}.{name}"
            )
            value = _decode_literal(desc)
            case.assertEqual(field.default, value, f"{cls.__name__}.{name}")
            case.assertEqual(
                type(field.default), type(value), f"{cls.__name__}.{name} type"
            )
        elif desc["kind"] == "factory":
            case.assertIs(field.default, dataclasses.MISSING, f"{cls.__name__}.{name}")
            case.assertTrue(callable(field.default_factory), f"{cls.__name__}.{name}")
        else:
            case.assertTrue(
                field.default is not dataclasses.MISSING
                or field.default_factory is not dataclasses.MISSING,
                f"{cls.__name__}.{name}: opaque default present",
            )


def _check_class_surface(
    case: unittest.TestCase,
    cls: Any,
    record: Dict[str, Any],
    instance: Any,
) -> None:
    constructor = record["constructor"]
    actual_params = list(inspect.signature(cls).parameters.values())
    _check_parameters(
        case, actual_params, constructor["parameters"], f"{cls.__name__}.__init__"
    )
    if record.get("is_dataclass"):
        _check_dataclass_fields(case, cls, record)
    for member_name, member in record["members"].items():
        label = f"{cls.__name__}.{member_name}"
        kind = member["kind"]
        if member.get("is_dataclass_field"):
            case.assertIn(
                member_name,
                [field.name for field in dataclasses.fields(cls)],
                label,
            )
            continue
        try:
            raw = inspect.getattr_static(cls, member_name)
        except AttributeError:
            if kind == "attribute" and member.get("scope") == "instance":
                case.assertTrue(hasattr(instance, member_name), f"{label} missing")
                continue
            case.fail(f"{label} missing from class")
        if kind == "property":
            case.assertIsInstance(raw, property, label)
            case.assertEqual(raw.fset is not None, bool(member.get("has_setter")), label)
            getter = list(inspect.signature(raw.fget).parameters.values())[1:]
            case.assertEqual(getter, [], f"{label} getter parameters")
            if member.get("has_setter"):
                setter = list(inspect.signature(raw.fset).parameters.values())[1:]
                _check_parameters(
                    case,
                    setter,
                    member.get("setter_parameters") or [],
                    f"{label}.setter",
                )
            continue
        if kind in ("method", "classmethod", "staticmethod"):
            expected_callable = {
                "method": inspect.isfunction,
                "classmethod": lambda value: isinstance(value, classmethod),
                "staticmethod": lambda value: isinstance(value, staticmethod),
            }[kind]
            case.assertTrue(expected_callable(raw), f"{label}: kind {kind}")
            function = raw.__func__ if isinstance(raw, (classmethod, staticmethod)) else raw
            params = list(inspect.signature(function).parameters.values())
            implicit = member.get("implicit_parameter")
            if implicit:
                case.assertTrue(params and params[0].name == implicit, f"{label}.{implicit}")
                params = params[1:]
            _check_parameters(case, params, member.get("parameters", []), label)
            continue
        if kind == "attribute":
            if member.get("scope") == "instance":
                case.assertTrue(hasattr(instance, member_name), f"{label} missing")
            continue
        case.fail(f"{label}: unexpected member kind {kind}")


class TestT1Surface(unittest.TestCase):
    def test_module_exports_target_symbols(self) -> None:
        import curobo_py.optim as optim_module

        expected_all = SURFACE["modules"]["curobo.optim"]["all"]
        for name in TARGET_SYMBOLS:
            self.assertIn(name, expected_all)
            self.assertIn(name, optim_module.__all__)
            self.assertTrue(hasattr(optim_module, name))
        self.assertEqual(
            [name for name in expected_all if name in optim_module.__all__],
            sorted(TARGET_SYMBOLS),
        )
        self.assertEqual(list(optim_module.__all__), sorted(TARGET_SYMBOLS))

    def test_config_field_counts_match_t1(self) -> None:
        self.assertEqual(
            len(dataclasses.fields(MPPICfg)),
            SURFACE["symbols"]["curobo.optim.MPPICfg"]["dataclass"]["field_count"],
        )
        self.assertEqual(len(dataclasses.fields(MPPICfg)), 32)
        self.assertEqual(
            len(dataclasses.fields(EvolutionStrategiesCfg)),
            SURFACE["symbols"]["curobo.optim.EvolutionStrategiesCfg"]["dataclass"][
                "field_count"
            ],
        )
        self.assertEqual(len(dataclasses.fields(EvolutionStrategiesCfg)), 33)
        self.assertEqual(
            len(dataclasses.fields(LBFGSOptCfg)),
            SURFACE["symbols"]["curobo.optim.LBFGSOptCfg"]["dataclass"]["field_count"],
        )
        self.assertEqual(len(dataclasses.fields(LBFGSOptCfg)), 35)

    def test_config_classes_match_t1(self) -> None:
        for cls in (MPPICfg, EvolutionStrategiesCfg, LBFGSOptCfg):
            record = SURFACE["symbols"][f"curobo.optim.{cls.__name__}"]
            instance = cls()
            _check_class_surface(self, cls, record, instance)

    def test_optimizer_classes_match_t1(self) -> None:
        for cls in (MPPI, EvolutionStrategies, LBFGSOpt, MultiStageOptimizer):
            record = SURFACE["symbols"][f"curobo.optim.{cls.__name__}"]
            rollout = _QuadraticRollout()
            if cls is MPPI:
                instance = cls(MPPICfg(num_iters=2, num_particles=4), [rollout])
            elif cls is EvolutionStrategies:
                instance = cls(
                    EvolutionStrategiesCfg(num_iters=2, num_particles=4), [rollout]
                )
            elif cls is LBFGSOpt:
                instance = cls(LBFGSOptCfg(num_iters=2), [rollout, rollout])
            else:
                mppi = MPPI(MPPICfg(num_iters=2, num_particles=4), [rollout])
                lbfgs = LBFGSOpt(LBFGSOptCfg(num_iters=2), [rollout, rollout])
                instance = cls([mppi, lbfgs])
            _check_class_surface(self, cls, record, instance)

    def test_registry_contains_optim_unsupported_entries(self) -> None:
        entries = [
            entry
            for entry in REGISTRY["unsupported"]
            if entry.get("module") == "curobo_py.optim"
        ]
        ids = [entry["id"] for entry in entries]
        self.assertEqual(len(ids), len(set(ids)))
        fields = {
            (entry["symbol"], entry["field"])
            for entry in entries
            if "field" in entry
        }
        self.assertIn(("MPPICfg", "store_debug"), fields)
        self.assertIn(("EvolutionStrategiesCfg", "sample_params"), fields)
        self.assertIn(("LBFGSOptCfg", "step_scale"), fields)
        self.assertTrue(
            any(
                entry.get("probe") == "optim_custom_rollout_unsupported"
                and entry.get("symbol") == "MPPI"
                for entry in entries
            )
        )


class TestOptimizerBehavior(unittest.TestCase):
    def test_lbfgs_quadratic_minimizes(self) -> None:
        rollout = _QuadraticRollout()
        optimizer = LBFGSOpt(LBFGSOptCfg(num_iters=50), [rollout, rollout])
        seed = np.zeros((1, 1, 2), dtype=np.float32)
        action = optimizer.optimize(seed)
        self.assertEqual(action.shape, (1, 1, 2))
        self.assertEqual(action.dtype, np.float32)
        self.assertLess(_cost(action[0, 0]), 1.0e-6)
        np.testing.assert_allclose(action[0, 0], TARGET, atol=1.0e-3)
        self.assertGreater(optimizer.solve_time, 0.0)
        self.assertEqual(optimizer.opt_dt, optimizer.solve_time)
        self.assertEqual(optimizer.solver_names, ["lbfgs"])
        self.assertEqual(optimizer.get_recorded_trace(), {"debug": [], "debug_cost": []})

    def test_mppi_quadratic_minimizes(self) -> None:
        rollout = _QuadraticRollout()
        cfg = MPPICfg(
            num_iters=60,
            num_particles=64,
            seed=3,
            beta=0.1,
            init_cov=0.5,
            step_size_mean=0.9,
            step_size_cov=0.1,
        )
        optimizer = MPPI(cfg, [rollout])
        seed = np.zeros((1, 1, 2), dtype=np.float32)
        action = optimizer.optimize(seed)
        self.assertEqual(action.shape, (1, 1, 2))
        self.assertLess(_cost(action[0, 0]), 1.0e-2)
        self.assertLess(float(np.linalg.norm(action[0, 0] - TARGET)), 0.2)
        self.assertGreater(optimizer.solve_time, 0.0)
        self.assertEqual(optimizer.solver_names, ["mppi"])
        self.assertEqual(optimizer.rollout_fn, rollout)

    def test_evolution_strategies_quadratic_minimizes(self) -> None:
        rollout = _QuadraticRollout()
        cfg = EvolutionStrategiesCfg(
            num_iters=60, num_particles=64, seed=5, learning_rate=0.5
        )
        optimizer = EvolutionStrategies(cfg, [rollout])
        seed = np.zeros((1, 1, 2), dtype=np.float32)
        action = optimizer.optimize(seed)
        self.assertEqual(action.shape, (1, 1, 2))
        self.assertLess(_cost(action[0, 0]), 1.0e-3)
        self.assertLess(float(np.linalg.norm(action[0, 0] - TARGET)), 0.1)

    def test_multi_stage_composes_two_stages(self) -> None:
        rollout = _QuadraticRollout()
        mppi = MPPI(MPPICfg(num_iters=20, num_particles=32, seed=1, beta=0.05), [rollout])
        lbfgs = LBFGSOpt(LBFGSOptCfg(num_iters=20, inner_iters=1), [rollout, rollout])
        optimizer = MultiStageOptimizer([mppi, lbfgs])
        self.assertIs(optimizer.optimizers[0], mppi)
        self.assertIs(optimizer.config, lbfgs.config)
        self.assertIs(optimizer.device_cfg, lbfgs.config.device_cfg)
        self.assertEqual(optimizer.solver_names, ["mppi", "lbfgs"])
        self.assertEqual(optimizer.action_horizon, 1)
        self.assertEqual(optimizer.action_dim, 2)
        self.assertEqual(optimizer.opt_dim, 2)
        self.assertEqual(optimizer.outer_iters, 1)
        seed = np.zeros((1, 1, 2), dtype=np.float32)
        action = optimizer.optimize(seed)
        self.assertEqual(action.shape, (1, 1, 2))
        self.assertLess(_cost(action[0, 0]), 1.0e-6)
        self.assertGreater(optimizer.solve_time, 0.0)
        self.assertEqual(optimizer.get_recorded_trace(), {"debug": [], "debug_cost": []})
        self.assertEqual(len(optimizer.get_all_rollout_instances()), 3)

        optimizer.reinitialize(seed)
        self.assertEqual(optimizer.optimize(seed).shape, (1, 1, 2))
        self.assertTrue(optimizer.shift(0))
        lbfgs.disable()
        self.assertGreater(_cost(optimizer.optimize(seed)[0, 0]), 1.0e-5)
        lbfgs.enable()
        with self.assertRaises(ValueError):
            optimizer.compute_metrics(seed)
        with self.assertRaises(ValueError):
            optimizer.update_solver_params({"unknown": {"num_iters": 1}})
        self.assertTrue(optimizer.update_solver_params({"lbfgs": {"num_iters": 10}}))
        self.assertTrue(optimizer.update_solver_params({"mppi": {"num_iters": 4}}))
        optimizer.update_niters(6)
        self.assertLess(_cost(optimizer.optimize(seed)[0, 0]), 1.0e-2)
        optimizer.reset_shape()
        optimizer.reset_seed()
        optimizer.reset_cuda_graph()
        optimizer.debug_dump("")
        optimizer.update_num_problems(1)
        optimizer.disable()
        self.assertFalse(optimizer.enabled)
        optimizer.enable()
        self.assertTrue(optimizer.enabled)

    def test_multi_stage_rejects_custom_stage(self) -> None:
        with self.assertRaises(NotImplementedError):
            MultiStageOptimizer([object(), object()])  # type: ignore[list-item]
        rollout = _QuadraticRollout()
        mppi = MPPI(MPPICfg(num_iters=2, num_particles=4, num_problems=2), [rollout])
        with self.assertRaises(NotImplementedError):
            MultiStageOptimizer([mppi, mppi])

    def test_mppi_multi_problem_and_horizon(self) -> None:
        rollout = _QuadraticRollout(action_horizon=2)
        cfg = MPPICfg(
            num_iters=40,
            num_particles=48,
            num_problems=2,
            seed=7,
            beta=0.05,
            init_cov=0.4,
        )
        optimizer = MPPI(cfg, [rollout])
        self.assertEqual(optimizer.opt_dim, 4)
        self.assertEqual(optimizer.horizon, 2)
        self.assertEqual(optimizer.gamma_seq.shape, (1, 2))
        np.testing.assert_allclose(
            optimizer.action_horizon_bounds_lows.reshape(2, 2),
            np.full((2, 2), -2.5, dtype=np.float32),
        )
        seed = np.zeros((2, 2, 2), dtype=np.float32)
        action = optimizer.optimize(seed)
        self.assertEqual(action.shape, (2, 2, 2))
        for problem in range(2):
            for step in range(2):
                self.assertLess(_cost(action[problem, step]), 5.0e-2)
        self.assertEqual(optimizer.get_all_rollout_instances(), [rollout])
        metrics = optimizer.compute_metrics(seed)
        self.assertEqual(metrics["actions"].shape, (2, 2, 2))
        self.assertEqual(metrics["costs"].shape, (2, 2))

    def test_lbfgs_multi_problem_and_fallbacks(self) -> None:
        rollout = _QuadraticRollout(action_horizon=2)
        cfg = LBFGSOptCfg(num_iters=40, num_problems=2)
        optimizer = LBFGSOpt(cfg, [rollout, rollout])
        self.assertEqual(optimizer.opt_dim, 4)
        self.assertEqual(optimizer.action_horizon_step_max.shape, (4,))
        seed = np.zeros((2, 2, 2), dtype=np.float32)
        action = optimizer.optimize(seed)
        self.assertEqual(action.shape, (2, 2, 2))
        for problem in range(2):
            for step in range(2):
                self.assertLess(_cost(action[problem, step]), 1.0e-5)

        value_only = _ValueOnlyRollout()
        fallback = LBFGSOpt(LBFGSOptCfg(num_iters=40), [value_only, value_only])
        result = fallback.optimize(np.zeros((1, 1, 2), dtype=np.float32))
        self.assertLess(_cost(result[0, 0]), 1.0e-3)

        raw = _QuadraticRollout(return_array=True)
        mppi = MPPI(MPPICfg(num_iters=30, num_particles=32, seed=2, beta=0.05), [raw])
        raw_action = mppi.optimize(np.zeros((1, 1, 2), dtype=np.float32))
        self.assertLess(_cost(raw_action[0, 0]), 5.0e-2)

    def test_reset_and_distribution_helpers(self) -> None:
        rollout = _QuadraticRollout(action_horizon=3)
        cfg = MPPICfg(
            num_iters=10,
            num_particles=16,
            seed=11,
            init_cov=0.25,
            step_size_mean=0.5,
            base_action="REPEAT",
        )
        optimizer = MPPI(cfg, [rollout])
        seed = np.zeros((1, 3, 2), dtype=np.float32)
        optimizer.optimize(seed)
        self.assertFalse(
            np.allclose(optimizer.cov_action, np.full((1, 1, 2), 0.25, dtype=np.float32))
        )
        self.assertEqual(optimizer.best_traj.shape, (1, 3, 2))
        self.assertEqual(optimizer.scale_tril.shape, (1, 1, 2))
        self.assertEqual(optimizer.inv_cov_action.shape, (1, 1, 2))
        self.assertEqual(optimizer.full_scale_tril.shape, (1, 1, 3, 2))
        self.assertEqual(optimizer.full_inv_cov.shape, (1, 2, 2))
        self.assertGreaterEqual(float(optimizer.entropy[0]), 0.0)
        self.assertEqual(optimizer.squashed_mean.shape, (1, 3, 2))
        self.assertTrue(
            np.all(optimizer.squashed_mean >= optimizer.action_bound_lows)
            and np.all(optimizer.squashed_mean <= optimizer.action_bound_highs)
        )
        self.assertEqual(optimizer.sample_actions(None).shape, (16, 3, 2))
        first_population = optimizer.sample_actions(None)
        np.testing.assert_array_equal(first_population, optimizer.sample_actions(None))
        self.assertTrue(optimizer.reset_seed())
        np.testing.assert_array_equal(first_population, optimizer.sample_actions(None))
        self.assertEqual(optimizer.sample_lib.get_samples((2,)).shape, (2, 3, 2))
        noise = optimizer.generate_noise((2,), base_seed=21)
        self.assertEqual(noise.shape, (2, 3, 2))
        np.testing.assert_array_equal(noise, optimizer.generate_noise((2,), base_seed=21))
        self.assertIsNone(optimizer.top_trajs)
        self.assertIsNone(optimizer.get_rollouts())
        np.testing.assert_array_equal(
            optimizer.problem_col, np.array([0], dtype=np.int64)
        )
        optimizer.initialize_samples()
        optimizer.update_samples()

        explicit_mean = np.arange(6, dtype=np.float32).reshape(1, 3, 2) * np.float32(0.1)
        optimizer.mean_action = explicit_mean
        np.testing.assert_allclose(optimizer.mean_action, explicit_mean)
        optimizer.update_seed(explicit_mean)
        np.testing.assert_allclose(optimizer.mean_action, explicit_mean)
        optimizer.update_init_mean(np.zeros((1, 3, 2), dtype=np.float32))
        np.testing.assert_allclose(
            optimizer.mean_action, np.zeros((1, 3, 2), dtype=np.float32)
        )

        seq = np.array([[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]], dtype=np.float32)
        optimizer.mean_action = seq
        self.assertTrue(optimizer.shift(1))
        expected = np.array([[[2.0, 2.0], [3.0, 3.0], [3.0, 3.0]]], dtype=np.float32)
        np.testing.assert_allclose(optimizer.mean_action, expected)
        self.assertTrue(optimizer.shift(0))
        null_shift = MPPI(
            MPPICfg(num_iters=2, num_particles=4, base_action="NULL"),
            [rollout],
        )
        null_shift.mean_action = seq
        self.assertTrue(null_shift.shift(1))
        np.testing.assert_allclose(
            null_shift.mean_action,
            np.array([[[2.0, 2.0], [3.0, 3.0], [0.0, 0.0]]], dtype=np.float32),
        )

        optimizer.mean_action = seq
        optimizer.reset_mean()
        np.testing.assert_allclose(
            optimizer.mean_action, np.zeros((1, 3, 2), dtype=np.float32)
        )
        optimizer.optimize(seed)
        mean_before = optimizer.mean_action.copy()
        optimizer.reset_covariance()
        np.testing.assert_allclose(
            optimizer.cov_action, np.full((1, 1, 2), 0.25, dtype=np.float32)
        )
        np.testing.assert_allclose(optimizer.mean_action, mean_before)
        optimizer.reset_distribution()
        np.testing.assert_allclose(
            optimizer.mean_action, np.zeros((1, 3, 2), dtype=np.float32)
        )
        np.testing.assert_allclose(
            optimizer.cov_action, np.full((1, 1, 2), 0.25, dtype=np.float32)
        )

        optimizer.reinitialize(seed)
        first_run = optimizer.optimize(seed).copy()
        optimizer.reset_distribution()
        second_run = optimizer.optimize(seed).copy()
        np.testing.assert_array_equal(first_run, second_run)
        optimizer.update_num_problems(2)
        self.assertEqual(optimizer.mean_action.shape, (2, 3, 2))
        self.assertEqual(optimizer.total_num_particles, 32)
        np.testing.assert_array_equal(
            optimizer.problem_col, np.array([0, 1], dtype=np.int64)
        )
        two = optimizer.optimize(np.zeros((2, 3, 2), dtype=np.float32))
        self.assertEqual(two.shape, (2, 3, 2))
        self.assertEqual(rollout.batch_size, 32)

        for name in ("best_traj", "cov_action", "scale_tril"):
            with self.assertRaises(NotImplementedError):
                setattr(optimizer, name, np.zeros((1, 1, 2), dtype=np.float32))
        with self.assertRaises(NotImplementedError):
            optimizer.reset_distribution(reset_problem_ids=np.array([0]))
        with self.assertRaises(NotImplementedError):
            optimizer.reset_mean(reset_problem_ids=np.array([0]))
        with self.assertRaises(NotImplementedError):
            optimizer.reset_covariance(reset_problem_ids=np.array([0]))
        with self.assertRaises(NotImplementedError):
            optimizer.reinitialize(
                np.zeros((2, 3, 2), dtype=np.float32), mask=np.array([True, False])
            )

    def test_rollout_hooks_and_solver_params(self) -> None:
        rollout = _QuadraticRollout()
        optimizer = MPPI(MPPICfg(num_iters=4, num_particles=8), [rollout])
        optimizer.update_rollout_params({"goal": 1})
        self.assertEqual(rollout.updated_params[-1][0], {"goal": 1})
        optimizer.update_goal_dt(0.05)
        self.assertEqual(rollout.updated_goal_dt[-1], 0.05)
        optimizer.reset_shape()
        self.assertEqual(rollout.reset_shape_calls, 1)
        optimizer.reset_cuda_graph()
        self.assertEqual(rollout.reset_cuda_graph_calls, 1)
        self.assertIs(optimizer.rollout_fn, rollout)
        self.assertTrue(optimizer.update_solver_params({"mppi": {"num_iters": 6}}))
        self.assertEqual(optimizer.outer_iters, 6)
        with self.assertRaises(ValueError):
            optimizer.update_solver_params({"other": {"num_iters": 1}})
        with self.assertRaises(ValueError):
            optimizer.update_solver_params({"mppi": {"unknown_field": 1}})
        with self.assertRaises(ValueError):
            optimizer.update_solver_params({"mppi": {"num_iters": 0}})
        optimizer.update_niters(8)
        self.assertEqual(optimizer.config.num_iters, 8)
        with self.assertRaises(ValueError):
            MPPICfg().update_niters(0)

    def test_lbfgs_lifecycle_and_hooks(self) -> None:
        rollout = _QuadraticRollout()
        config = LBFGSOptCfg(num_iters=10, inner_iters=2)
        optimizer = LBFGSOpt(config, [rollout, rollout])
        seed = np.zeros((1, 1, 2), dtype=np.float32)
        first = optimizer.optimize(seed)
        self.assertEqual(rollout.gradient_points[0][0].tolist(), [0.0, 0.0])
        self.assertTrue(optimizer.optimize_without_timing(seed).shape == (1, 1, 2))
        reinit_seed = np.array([[[1.0, 1.0]]], dtype=np.float32)
        optimizer.reinitialize(reinit_seed)
        rollout.gradient_points.clear()
        optimizer.optimize(seed)
        np.testing.assert_allclose(rollout.gradient_points[0][0], [1.0, 1.0])
        optimizer.shift(1)
        self.assertTrue(optimizer.shift(0))
        optimizer.update_num_problems(2)
        self.assertEqual(
            optimizer.optimize(np.zeros((2, 1, 2), dtype=np.float32)).shape, (2, 1, 2)
        )
        optimizer.update_num_problems(1)
        optimizer.update_rollout_params({"goal": 2})
        self.assertEqual(rollout.updated_params[0][0], {"goal": 2})
        optimizer.update_goal_dt(0.1)
        self.assertEqual(rollout.updated_goal_dt[0], 0.1)
        optimizer.reset_shape()
        optimizer.reset_seed()
        optimizer.reset_cuda_graph()
        optimizer.debug_dump("")
        self.assertEqual(optimizer.get_recorded_trace(), {"debug": [], "debug_cost": []})
        self.assertEqual(len(optimizer.get_all_rollout_instances()), 2)
        self.assertEqual(optimizer.compute_metrics(np.zeros((1, 1, 2), dtype=np.float32))["actions"].shape, (1, 1, 2))
        self.assertTrue(optimizer.update_solver_params({"lbfgs": {"num_iters": 4}}))
        with self.assertRaises(ValueError):
            optimizer.update_solver_params({"lbfgs": {"num_iters": 3}})
        with self.assertRaises(ValueError):
            optimizer.update_solver_params({"unknown": {"num_iters": 1}})
        optimizer.update_niters(6)
        with self.assertRaises(ValueError):
            optimizer.update_niters(5)
        optimizer.reinitialize(seed)
        optimizer._native.reset_state()
        with self.assertRaises(ValueError):
            optimizer.continue_optimization()

        slow = LBFGSOpt(LBFGSOptCfg(num_iters=12), [_QuadraticRollout(), _QuadraticRollout()])
        first_action = slow.optimize(np.zeros((1, 1, 2), dtype=np.float32))
        continued = slow.continue_optimization()
        self.assertEqual(continued.shape, first_action.shape)
        self.assertLessEqual(_cost(continued[0, 0]), _cost(first_action[0, 0]))
        self.assertLess(_cost(continued[0, 0]), 1.0e-3)

    def test_sample_modes_squash_and_covariance_types(self) -> None:
        rollout = _QuadraticRollout()
        seed = np.zeros((1, 1, 2), dtype=np.float32)
        for sample_mode in ("BEST", "SAMPLE"):
            optimizer = MPPI(
                MPPICfg(num_iters=8, num_particles=16, sample_mode=sample_mode), [rollout]
            )
            self.assertEqual(optimizer.optimize(seed).shape, (1, 1, 2))
        squashed = MPPI(
            MPPICfg(num_iters=4, num_particles=8, squash_fn="TANH", init_cov=0.3), [rollout]
        )
        action = squashed.optimize(seed)
        self.assertTrue(np.all(action >= -2.5) and np.all(action <= 2.5))
        sigma = MPPI(
            MPPICfg(num_iters=8, num_particles=16, cov_type="SIGMA_I"), [rollout]
        )
        self.assertEqual(sigma.cov_action.shape, (1, 1, 1))
        self.assertEqual(sigma.full_inv_cov.shape, (1, 2, 2))
        self.assertEqual(sigma.optimize(seed).shape, (1, 1, 2))
        null = MPPI(
            MPPICfg(num_iters=4, num_particles=10, null_act_frac=0.5), [rollout]
        )
        self.assertEqual(null.null_per_problem, 2)
        self.assertEqual(null.neg_per_problem, 3)
        self.assertEqual(null.sampled_particles_per_problem, 5)
        self.assertEqual(null.null_act_seqs.shape, (2, 1, 2))
        self.assertEqual(null.total_num_particles, 10)

    def test_malformed_rollout_output_raises_value_error(self) -> None:
        class _BadShapeRollout(_QuadraticRollout):
            def evaluate_action(self, act_seq, **kwargs):
                return np.zeros((1, 3), dtype=np.float32)

        class _NonFiniteRollout(_QuadraticRollout):
            def evaluate_action(self, act_seq, **kwargs):
                return np.full((len(act_seq), 1), np.nan, dtype=np.float32)

            def value_and_gradient(self, x):
                rows = np.asarray(x, dtype=np.float32)
                return float("nan"), np.zeros_like(rows)

        seed = np.zeros((1, 1, 2), dtype=np.float32)
        with self.assertRaises(ValueError):
            MPPI(MPPICfg(num_iters=1, num_particles=4), [_BadShapeRollout()]).optimize(seed)
        with self.assertRaises(ValueError):
            MPPI(MPPICfg(num_iters=1, num_particles=4), [_NonFiniteRollout()]).optimize(
                seed
            )
        with self.assertRaises(ValueError):
            LBFGSOpt(
                LBFGSOptCfg(num_iters=2), [_NonFiniteRollout(), _NonFiniteRollout()]
            ).optimize(seed)
        with self.assertRaises(ValueError):
            EvolutionStrategies(
                EvolutionStrategiesCfg(num_iters=1, num_particles=4), [_BadShapeRollout()]
            ).optimize(seed)

    def test_custom_rollout_raises_not_implemented(self) -> None:
        class _CustomRollout:
            action_dim = 2
            action_horizon = 1
            horizon = 1

            def evaluate_action(self, act_seq, **kwargs):
                return None

            @property
            def action_bound_lows(self):
                raise RuntimeError("custom Python Rollout requires torch")

            @property
            def action_bound_highs(self):
                raise RuntimeError("custom Python Rollout requires torch")

        with self.assertRaises(NotImplementedError) as context:
            MPPI(MPPICfg(num_iters=1, num_particles=2), [_CustomRollout()])
        self.assertIn("custom Python Rollout", str(context.exception))
        with self.assertRaises(NotImplementedError):
            EvolutionStrategies(
                EvolutionStrategiesCfg(num_iters=1, num_particles=2), [object()]
            )
        with self.assertRaises(NotImplementedError):
            LBFGSOpt(LBFGSOptCfg(num_iters=1), [_CustomRollout(), _CustomRollout()])

    def test_bad_config_values_raise_value_error(self) -> None:
        bad_mppi = [
            {"num_iters": 0},
            {"num_iters": True},
            {"inner_iters": 0},
            {"num_problems": 0},
            {"num_particles": 0},
            {"gamma": 0.0},
            {"beta": -1.0},
            {"init_cov": -0.5},
            {"kappa": -0.1},
            {"null_act_frac": 1.5},
            {"step_size_mean": 1.5},
            {"step_size_cov": -0.1},
            {"sample_mode": "UNKNOWN"},
            {"squash_fn": "UNKNOWN"},
            {"cov_type": "UNKNOWN"},
            {"base_action": "UNKNOWN"},
            {"seed": -1},
            {"_num_rollout_instances": 0},
            {"device_cfg": "cpu"},
            {"init_mean": float("nan")},
        ]
        for kwargs in bad_mppi:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    MPPICfg(**kwargs)
        with self.assertRaises(ValueError):
            EvolutionStrategiesCfg(learning_rate=-0.1)
        bad_lbfgs = [
            {"num_iters": 0},
            {"inner_iters": 0},
            {"num_problems": 0},
            {"history": 0},
            {"history": 129},
            {"epsilon": 0.0},
            {"initial_step_scale": 0.0},
            {"cost_relative_threshold": 1.0},
            {"line_search_scale": []},
            {"line_search_scale": [0.0, 0.5]},
            {"line_search_scale": [0.5, 0.5]},
            {"line_search_wolfe_c_1": 0.95, "line_search_wolfe_c_2": 0.9},
            {"line_search_type": "unknown"},
            {"stable_mode": False},
            {"_num_rollout_instances": 1},
            {"num_particles": 2},
        ]
        for kwargs in bad_lbfgs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    LBFGSOptCfg(**kwargs)
        with self.assertRaises(ValueError):
            LBFGSOptCfg.create_data_dict("not-a-dict")
        with self.assertRaises(ValueError):
            LBFGSOptCfg.create_data_dict({"use_cuda_kernel_step_direction": True})
        with self.assertRaises(TypeError):
            MPPICfg(unknown_field=1)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            LBFGSOptCfg(unknown_field=1)  # type: ignore[call-arg]

    def test_unsupported_fields_raise_not_implemented(self) -> None:
        unsupported_mppi = [
            MPPICfg,
            EvolutionStrategiesCfg,
        ]
        for cls in unsupported_mppi:
            for kwargs in (
                {"store_debug": True},
                {"use_coo_sparse": False},
                {"step_scale": 0.5},
                {"store_rollouts": True},
                {"sample_params": {"fixed_samples": True}},
                {"random_mean": True},
                {"alpha": 0.5},
                {"sample_per_problem": False},
            ):
                with self.subTest(cls=cls.__name__, kwargs=kwargs):
                    with self.assertRaises(NotImplementedError):
                        cls(**kwargs)
        for kwargs in (
            {"store_debug": True},
            {"use_coo_sparse": False},
            {"step_scale": 0.5},
            {"cost_convergence": 0.0},
            {"converged_ratio": 0.5},
            {"fixed_iters": False},
            {"convergence_iteration": 1},
            {"minimum_iters": 5},
            {"fix_terminal_action": True},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(NotImplementedError):
                    LBFGSOptCfg(**kwargs)

    def test_config_helpers_and_rollout_list_validation(self) -> None:
        data = {
            "num_iters": 12,
            "num_particles": 16,
            "device": "ignored",
            "unknown": 7,
        }
        child = MPPICfg.create_data_dict(data, DeviceCfg())
        self.assertEqual(child["num_iters"], 12)
        self.assertEqual(child["num_particles"], 16)
        self.assertNotIn("unknown", child)
        self.assertNotIn("device", child)
        self.assertIsInstance(child["device_cfg"], DeviceCfg)
        self.assertEqual(data["unknown"], 7)
        self.assertEqual(data["device"], "ignored")
        self.assertNotIn("device_cfg", data)
        cfg = MPPICfg(**child)
        self.assertEqual(cfg.outer_iters, 12)
        self.assertEqual(cfg.num_rollout_instances, 1)
        cfg.update_niters(5)
        self.assertEqual(cfg.num_iters, 5)
        lbfgs_child = LBFGSOptCfg.create_data_dict(
            {"num_iters": 16, "inner_iters": 8, "bogus": 1}
        )
        self.assertEqual(lbfgs_child["num_iters"], 16)
        self.assertNotIn("bogus", lbfgs_child)
        self.assertIsNone(lbfgs_child["num_particles"])
        lbfgs_cfg = LBFGSOptCfg(**lbfgs_child)
        self.assertEqual(lbfgs_cfg.num_particles, 4)
        self.assertEqual(lbfgs_cfg.outer_iters, 2)
        lbfgs_cfg.update_niters(24)
        self.assertEqual(lbfgs_cfg.num_iters, 24)
        self.assertEqual(lbfgs_cfg.num_rollout_instances, 2)
        with self.assertRaises(ValueError):
            lbfgs_cfg.update_niters(5)
        rollout = _QuadraticRollout()
        with self.assertRaises(ValueError):
            MPPI(MPPICfg(num_iters=1, num_particles=2), [rollout, rollout])
        with self.assertRaises(ValueError):
            LBFGSOpt(LBFGSOptCfg(num_iters=1), [rollout])
        with self.assertRaises(ValueError):
            MPPI(MPPICfg(num_iters=1, num_particles=2), [])
        with self.assertRaises(ValueError):
            MPPI("config", [rollout])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            MPPI(MPPICfg(num_iters=1, num_particles=2), [rollout]).optimize(
                np.zeros((1, 2, 2), dtype=np.float32)
            )

    def test_no_torch_or_scipy_imported(self) -> None:
        code = (
            "import sys\n"
            "import numpy as np\n"
            "from curobo_py.optim import MPPICfg, MPPI, LBFGSOptCfg, LBFGSOpt\n"
            "class R:\n"
            "    action_dim = 1\n"
            "    action_horizon = 1\n"
            "    horizon = 1\n"
            "    action_bound_lows = np.array([-2.0], dtype=np.float32)\n"
            "    action_bound_highs = np.array([2.0], dtype=np.float32)\n"
            "    batch_size = 1\n"
            "    def update_batch_size(self, b): self.batch_size = b\n"
            "    def get_initial_action(self): return np.zeros((self.batch_size,1,1), dtype=np.float32)\n"
            "    def evaluate_action(self, acts, **kw): return np.sum((np.asarray(acts, dtype=np.float32) - np.float32(0.5)) ** 2, axis=-1)\n"
            "    def value_and_gradient(self, x):\n"
            "        a = np.asarray(x, dtype=np.float32)\n"
            "        return np.sum((a - np.float32(0.5)) ** 2), 2.0 * (a - np.float32(0.5))\n"
            "r = R()\n"
            "seed = np.zeros((1,1,1), dtype=np.float32)\n"
            "MPPI(MPPICfg(num_iters=4, num_particles=8), [r]).optimize(seed)\n"
            "LBFGSOpt(LBFGSOptCfg(num_iters=4), [r, r]).optimize(seed)\n"
            "bad = sorted(n for n in sys.modules if n == 'torch' or n.startswith('torch.') or n == 'scipy' or n.startswith('scipy.'))\n"
            "assert not bad, bad\n"
            "print('OPTIM_NO_TORCH_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("OPTIM_NO_TORCH_OK", proc.stdout)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("scipy", sys.modules)

    def test_rosenbrock_template_when_available(self) -> None:
        try:
            from curobo_py.rollout import RosenbrockCfg, RosenbrockRollout
        except ImportError:
            return
        rollout_cfg = RosenbrockCfg(device_cfg=DeviceCfg(), dimensions=2)
        lbfgs_rollout = RosenbrockRollout(rollout_cfg)
        optimizer = LBFGSOpt(
            LBFGSOptCfg(
                num_iters=200,
                line_search_scale=[1.0e-4, 1.0e-3, 1.0e-2, 0.1, 0.3, 0.7, 1.0],
            ),
            [lbfgs_rollout, lbfgs_rollout],
        )
        action = optimizer.optimize(np.array([[[-1.2, 1.0]]], dtype=np.float32))
        np.testing.assert_allclose(action[0, 0], [1.0, 1.0], atol=1.0e-3)
        self.assertLess(float(lbfgs_rollout.value(action[0, 0])), 1.0e-3)
        mppi_rollout = RosenbrockRollout(rollout_cfg)
        mppi = MPPI(
            MPPICfg(
                num_iters=60,
                num_particles=64,
                seed=1,
                beta=0.05,
                init_cov=0.5,
                step_size_mean=0.9,
            ),
            [mppi_rollout],
        )
        result = mppi.optimize(np.zeros((1, 1, 2), dtype=np.float32))
        self.assertEqual(result.shape, (1, 1, 2))
        self.assertLess(float(mppi_rollout.value(result[0, 0])), 0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
