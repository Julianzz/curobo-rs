#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Behavior and T1-surface tests for the curobo_py.optim SciPy/torch adapters."""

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

from curobo_py.optim import ScipyOpt, ScipyOptCfg, TorchOpt, TorchOptCfg
from curobo_py.types import DeviceCfg

TESTS_DIR = Path(__file__).resolve().parent
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))
REGISTRY = json.loads(
    (TESTS_DIR / "api_contract_registry.json").read_text(encoding="utf-8")
)
TARGET_SYMBOLS = ("ScipyOpt", "ScipyOptCfg", "TorchOpt", "TorchOptCfg")
TARGET = np.array([0.5, -0.75], dtype=np.float32)
INITIAL_COST = float(np.sum(TARGET * TARGET, dtype=np.float32))
SCIPY_SUPPORTED = (
    "Nelder-Mead",
    "Powell",
    "CG",
    "BFGS",
    "Newton-CG",
    "L-BFGS-B",
    "COBYLA",
    "SLSQP",
    "dogleg",
    "trust-ncg",
    "trust-exact",
    "trust-krylov",
)
SCIPY_BLOCKED = ("TNC", "COBYQA", "trust-constr")
TORCH_SUPPORTED = (
    "Adam",
    "AdamW",
    "SGD",
    "RMSprop",
    "Adagrad",
    "Adamax",
    "Adadelta",
    "Rprop",
    "LBFGS",
)
TORCH_BLOCKED = ("NAdam", "RAdam", "ASGD", "Adafactor", "SparseAdam", "Muon")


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
        with_gradient: bool = True,
        return_array: bool = False,
    ) -> None:
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.horizon = int(action_horizon)
        self.target = TARGET[: self.action_dim]
        self.action_bound_lows = np.full(self.action_dim, -2.5, dtype=np.float32)
        self.action_bound_highs = np.full(self.action_dim, 2.5, dtype=np.float32)
        self.batch_size = 1
        self.with_gradient = bool(with_gradient)
        self.return_array = bool(return_array)
        self.updated_params: List[Tuple[Any, Dict[str, Any]]] = []
        self.updated_goal_dt: List[Any] = []
        self.reset_shape_calls = 0
        self.reset_cuda_graph_calls = 0

    def update_batch_size(self, batch_size: int) -> None:
        self.batch_size = int(batch_size)

    def get_initial_action(self, **kwargs: Any) -> np.ndarray:
        return np.zeros(
            (self.batch_size, self.action_horizon, self.action_dim), dtype=np.float32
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
        return self.value(rows), self.gradient(rows)

    def evaluate_action(self, act_seq: Any, **kwargs: Any) -> Any:
        acts = np.asarray(act_seq, dtype=np.float32)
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


def _cost(action: np.ndarray) -> float:
    delta = np.asarray(action, dtype=np.float32) - TARGET
    return float(np.sum(delta * delta, dtype=np.float32))


def _optimizer_registry() -> List[Dict[str, Any]]:
    return [
        entry
        for entry in REGISTRY["unsupported"]
        if entry.get("module") == "curobo_py.optim"
    ]


class TestT1SurfaceAndRegistry(unittest.TestCase):
    def test_module_exports_all_t1_symbols(self) -> None:
        import curobo_py.optim as optim_module

        expected_all = SURFACE["modules"]["curobo.optim"]["all"]
        self.assertEqual(list(optim_module.__all__), sorted(expected_all))
        for name in expected_all:
            self.assertTrue(hasattr(optim_module, name), name)
        for name in TARGET_SYMBOLS:
            self.assertIn(name, optim_module.__all__)

    def test_config_dataclasses_match_t1(self) -> None:
        for cls in (ScipyOptCfg, TorchOptCfg):
            record = SURFACE["symbols"][f"curobo.optim.{cls.__name__}"]
            self.assertEqual(len(dataclasses.fields(cls)), 16)
            _check_class_surface(self, cls, record, cls())

    def test_adapter_classes_match_t1(self) -> None:
        scipy = ScipyOpt(
            ScipyOptCfg(num_iters=2, scipy_minimize_method="BFGS"),
            [_QuadraticRollout()],
        )
        _check_class_surface(
            self, ScipyOpt, SURFACE["symbols"]["curobo.optim.ScipyOpt"], scipy
        )
        torch_opt = TorchOpt(TorchOptCfg(num_iters=2), [_QuadraticRollout()])
        _check_class_surface(
            self, TorchOpt, SURFACE["symbols"]["curobo.optim.TorchOpt"], torch_opt
        )

    def test_registry_contains_t34_unsupported_entries(self) -> None:
        entries = _optimizer_registry()
        by_id = {entry["id"]: entry for entry in entries}
        expected_ids = {
            "optim-scipyoptcfg-store-debug-unsupported",
            "optim-scipyoptcfg-use-coo-sparse-unsupported",
            "optim-torchoptcfg-store-debug-unsupported",
            "optim-torchoptcfg-use-coo-sparse-unsupported",
            "optim-torchoptcfg-torch-optim-class-unsupported",
        }
        self.assertTrue(expected_ids.issubset(by_id))
        self.assertEqual(
            by_id["optim-scipyoptcfg-store-debug-unsupported"]["category"],
            "OUT_OF_SCOPE_INTERNALS",
        )
        self.assertEqual(
            by_id["optim-torchoptcfg-use-coo-sparse-unsupported"]["category"],
            "CUDA_ONLY",
        )
        self.assertEqual(
            by_id["optim-torchoptcfg-torch-optim-class-unsupported"]["category"],
            "OUT_OF_SCOPE_INTERNALS",
        )
        self.assertEqual(
            by_id["optim-torchoptcfg-torch-optim-class-unsupported"]["probe"],
            "config_field_construct",
        )
        self.assertIn("optim-custom-python-rollout-unsupported", by_id)
        self.assertIn("optim-mppicfg-store-debug-unsupported", by_id)
        self.assertEqual(
            len(entries), len({entry["id"] for entry in entries})
        )


class TestAdapterConfigs(unittest.TestCase):
    def test_scipy_config_defaults_and_fields(self) -> None:
        cfg = ScipyOptCfg()
        self.assertEqual(cfg.num_iters, 100)
        self.assertEqual(cfg.solver_type, "scipy")
        self.assertEqual(cfg.solver_name, "scipy")
        self.assertIsInstance(cfg.device_cfg, DeviceCfg)
        self.assertIsNone(cfg.debug_info)
        self.assertEqual(cfg.num_problems, 1)
        self.assertEqual(cfg.num_particles, 1)
        self.assertEqual(cfg.scipy_minimize_method, "SLSQP")
        self.assertEqual(cfg.scipy_minimize_kwargs, {})
        self.assertTrue(cfg.use_float64_on_cpu)
        self.assertEqual(cfg.num_rollout_instances, 1)
        self.assertEqual(cfg.outer_iters, 100)
        explicit = ScipyOptCfg(
            scipy_minimize_method="BFGS",
            num_iters=7,
            inner_iters=2,
            num_particles=4,
            step_scale=0.5,
            debug_info={"tag": 1},
        )
        self.assertFalse(explicit.use_float64_on_cpu)
        self.assertEqual(explicit.outer_iters, 4)
        self.assertEqual(explicit.num_particles, 4)
        self.assertEqual(explicit.debug_info, {"tag": 1})
        self.assertEqual(explicit.scipy_minimize_kwargs, {})

    def test_torch_config_defaults_and_fields(self) -> None:
        cfg = TorchOptCfg()
        self.assertEqual(cfg.num_iters, 100)
        self.assertEqual(cfg.solver_type, "torch")
        self.assertEqual(cfg.solver_name, "torch")
        self.assertIsInstance(cfg.device_cfg, DeviceCfg)
        self.assertIsNone(cfg.debug_info)
        self.assertEqual(cfg.num_problems, 1)
        self.assertEqual(cfg.num_particles, 1)
        self.assertEqual(cfg.torch_optim_name, "Adam")
        self.assertEqual(cfg.torch_optim_kwargs, {})
        self.assertIsNone(cfg.torch_optim_class)
        self.assertEqual(cfg.num_rollout_instances, 1)
        self.assertEqual(cfg.outer_iters, 100)
        explicit = TorchOptCfg(
            torch_optim_name="SGD",
            num_iters=6,
            inner_iters=3,
            num_particles=2,
            torch_optim_kwargs={"lr": 0.1},
        )
        self.assertEqual(explicit.outer_iters, 2)
        self.assertEqual(explicit.torch_optim_kwargs, {"lr": 0.1})

    def test_config_helpers_and_update_niters(self) -> None:
        for cls in (ScipyOptCfg, TorchOptCfg):
            with self.subTest(cls=cls.__name__):
                data = {
                    "num_iters": 12,
                    "num_particles": 4,
                    "device": "ignored",
                    "unknown": 7,
                }
                child = cls.create_data_dict(data, DeviceCfg())
                self.assertEqual(child["num_iters"], 12)
                self.assertEqual(child["num_particles"], 4)
                self.assertNotIn("unknown", child)
                self.assertNotIn("device", child)
                self.assertIsInstance(child["device_cfg"], DeviceCfg)
                self.assertEqual(data["unknown"], 7)
                self.assertNotIn("device_cfg", data)
                cfg = cls(**child)
                self.assertEqual(cfg.num_particles, 4)
                self.assertEqual(cfg.num_rollout_instances, 1)
                cfg.update_niters(8)
                self.assertEqual(cfg.num_iters, 8)
                with self.assertRaises(ValueError):
                    cfg.update_niters(0)
                with self.assertRaises(ValueError):
                    cfg.update_niters(True)
                with self.assertRaises(ValueError):
                    cls.create_data_dict("not-a-dict")
                with self.assertRaises(TypeError):
                    cls(unknown_field=1)  # type: ignore[call-arg]

    def test_scipy_methods_supported_blocked_and_unknown(self) -> None:
        for method in SCIPY_SUPPORTED:
            with self.subTest(method=method):
                cfg = ScipyOptCfg(scipy_minimize_method=method)
                self.assertEqual(cfg.scipy_minimize_method, method)
        for method in SCIPY_BLOCKED:
            with self.subTest(method=method):
                with self.assertRaises(NotImplementedError) as context:
                    ScipyOptCfg(scipy_minimize_method=method)
                self.assertIn(method, str(context.exception))
                self.assertIn("never substituted", str(context.exception))
        for value in ("slsqp", "UNKNOWN", "", 3, None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ScipyOptCfg(scipy_minimize_method=value)

    def test_scipy_minimize_kwargs_validation(self) -> None:
        options = {
            "maxiter": 5,
            "ftol": 1.0e-6,
            "gtol": 1.0e-6,
            "xtol": 1.0e-6,
            "xatol": 1.0e-6,
            "fatol": 1.0e-6,
            "rhobeg": 0.1,
            "rhoend": 1.0e-4,
            "tol": 1.0e-5,
        }
        cfg = ScipyOptCfg(scipy_minimize_kwargs=options)
        self.assertEqual(cfg.scipy_minimize_kwargs, options)
        roller = _QuadraticRollout()
        optimizer = ScipyOpt(cfg, [roller])
        result = optimizer.optimize(np.zeros((1, 1, 2), dtype=np.float32))
        self.assertEqual(result.shape, (1, 1, 2))
        for kwargs in (
            {"unknown": 1},
            {"ftol": float("nan")},
            {"ftol": -1.0},
            {"maxiter": 0},
            {"maxiter": 1.5},
            {"ftol": True},
            [],
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ScipyOptCfg(scipy_minimize_kwargs=kwargs)

    def test_scipy_minimize_kwargs_reach_native_method(self) -> None:
        seed = np.zeros((1, 1, 2), dtype=np.float32)
        default = ScipyOpt(
            ScipyOptCfg(num_iters=100, scipy_minimize_method="CG"), [_QuadraticRollout()]
        ).optimize(seed)
        limited = ScipyOpt(
            ScipyOptCfg(
                num_iters=100,
                scipy_minimize_method="CG",
                scipy_minimize_kwargs={"maxiter": 1},
            ),
            [_QuadraticRollout()],
        ).optimize(seed)
        self.assertGreater(_cost(limited[0, 0]), _cost(default[0, 0]))

    def test_torch_optimizers_supported_blocked_and_unknown(self) -> None:
        for name in TORCH_SUPPORTED:
            with self.subTest(name=name):
                cfg = TorchOptCfg(torch_optim_name=name)
                self.assertEqual(cfg.torch_optim_name, name)
        for name in TORCH_BLOCKED:
            with self.subTest(name=name):
                with self.assertRaises(NotImplementedError) as context:
                    TorchOptCfg(torch_optim_name=name)
                self.assertIn(name, str(context.exception))
                self.assertIn("never substituted", str(context.exception))
        for value in ("adam", "UNKNOWN", "", 3, None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TorchOptCfg(torch_optim_name=value)

    def test_torch_optim_kwargs_validation_and_mapping(self) -> None:
        options = {
            "lr": 0.05,
            "betas": [0.9, 0.999],
            "eps": 1.0e-8,
            "weight_decay": 0.01,
            "momentum": 0.9,
            "dampening": 0.1,
            "nesterov": True,
            "amsgrad": True,
            "alpha": 0.99,
            "centered": True,
            "rho": 0.9,
            "lr_decay": 0.01,
            "initial_accumulator_value": 0.1,
            "etas": [0.5, 1.2],
            "step_sizes": [1.0e-6, 50.0],
            "history_size": 10,
            "max_eval": 20,
            "line_search": True,
        }
        cfg = TorchOptCfg(torch_optim_name="Adam", torch_optim_kwargs=options)
        self.assertEqual(cfg.torch_optim_kwargs, options)
        optimizer = TorchOpt(cfg, [_QuadraticRollout()])
        result = optimizer.optimize(np.zeros((1, 1, 2), dtype=np.float32))
        self.assertEqual(result.shape, (1, 1, 2))
        seed = np.zeros((1, 1, 2), dtype=np.float32)
        slow = TorchOpt(
            TorchOptCfg(
                num_iters=5,
                torch_optim_name="Adam",
                torch_optim_kwargs={"lr": 0.001},
            ),
            [_QuadraticRollout()],
        ).optimize(seed)
        fast = TorchOpt(
            TorchOptCfg(
                num_iters=5,
                torch_optim_name="Adam",
                torch_optim_kwargs={"lr": 0.1},
            ),
            [_QuadraticRollout()],
        ).optimize(seed)
        self.assertFalse(np.allclose(slow, fast))
        for kwargs in (
            {"unknown": 1},
            {"lr": float("nan")},
            {"lr": -0.1},
            {"betas": [0.9]},
            {"betas": "bad"},
            {"nesterov": 1},
            {"history_size": 0},
            {"max_eval": -1},
            [],
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    TorchOptCfg(torch_optim_kwargs=kwargs)
        with self.assertRaises(ValueError):
            TorchOptCfg(torch_optim_kwargs={"max_eval": True})

    def test_torch_optim_class_custom_raises_not_implemented(self) -> None:
        for value in ("custom_optimizer", object(), type("MyOptimizer", (), {})):
            with self.subTest(value=value):
                with self.assertRaises(NotImplementedError) as context:
                    TorchOptCfg(torch_optim_class=value)
                self.assertIn("IS-10", str(context.exception))
        self.assertIsNone(TorchOptCfg().torch_optim_class)

    def test_unsupported_fields_raise_not_implemented(self) -> None:
        for cls in (ScipyOptCfg, TorchOptCfg):
            for kwargs in ({"store_debug": True}, {"use_coo_sparse": False}):
                with self.subTest(cls=cls.__name__, kwargs=kwargs):
                    with self.assertRaises(NotImplementedError):
                        cls(**kwargs)

    def test_invalid_common_config_values_raise_value_error(self) -> None:
        bad = [
            {"num_iters": 0},
            {"num_iters": True},
            {"solver_type": "other"},
            {"solver_type": ""},
            {"solver_name": ""},
            {"device_cfg": "cpu"},
            {"num_problems": 0},
            {"num_particles": 0},
            {"step_scale": 0.0},
            {"step_scale": -1.0},
            {"step_scale": float("nan")},
            {"inner_iters": 0},
            {"_num_rollout_instances": 0},
        ]
        for cls in (ScipyOptCfg, TorchOptCfg):
            for kwargs in bad:
                with self.subTest(cls=cls.__name__, kwargs=kwargs):
                    with self.assertRaises(ValueError):
                        cls(**kwargs)


class TestScipyOptBehavior(unittest.TestCase):
    def test_supported_methods_optimize_quadratic(self) -> None:
        seed = np.zeros((1, 1, 2), dtype=np.float32)
        for method in SCIPY_SUPPORTED:
            with self.subTest(method=method):
                optimizer = ScipyOpt(
                    ScipyOptCfg(num_iters=150, scipy_minimize_method=method),
                    [_QuadraticRollout()],
                )
                action = optimizer.optimize(seed)
                self.assertEqual(action.shape, (1, 1, 2))
                self.assertEqual(action.dtype, np.float32)
                self.assertTrue(np.isfinite(action).all())
                self.assertLess(_cost(action[0, 0]), 1.0e-2)
                self.assertGreater(optimizer.solve_time, 0.0)
                self.assertEqual(optimizer.opt_dt, optimizer.solve_time)
        slsqp = ScipyOpt(
            ScipyOptCfg(num_iters=100, scipy_minimize_method="SLSQP"),
            [_QuadraticRollout()],
        )
        result = slsqp.optimize(seed)
        np.testing.assert_allclose(result[0, 0], TARGET, atol=1.0e-3)

    def test_properties_bounds_and_buffers(self) -> None:
        rollout = _QuadraticRollout(action_horizon=2)
        cfg = ScipyOptCfg(
            num_iters=10,
            inner_iters=2,
            scipy_minimize_method="BFGS",
            solver_name="scipy-custom",
            num_particles=3,
            step_scale=0.5,
        )
        optimizer = ScipyOpt(cfg, [rollout], use_cuda_graph=True)
        self.assertIs(optimizer.config, cfg)
        self.assertIs(optimizer.device_cfg, cfg.device_cfg)
        self.assertTrue(optimizer.use_cuda_graph)
        self.assertTrue(optimizer.enabled)
        self.assertEqual(optimizer.action_horizon, 2)
        self.assertEqual(optimizer.action_dim, 2)
        self.assertEqual(optimizer.opt_dim, 4)
        self.assertEqual(optimizer.outer_iters, 5)
        self.assertEqual(optimizer.horizon, 2)
        self.assertEqual(optimizer.solver_names, ["scipy-custom"])
        self.assertIs(optimizer.rollout_fn, rollout)
        np.testing.assert_array_equal(
            optimizer.action_bound_lows, np.full(2, -2.5, dtype=np.float32)
        )
        np.testing.assert_array_equal(
            optimizer.action_bound_highs, np.full(2, 2.5, dtype=np.float32)
        )
        np.testing.assert_array_equal(
            optimizer.action_horizon_bounds_lows,
            np.full(4, -2.5, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            optimizer.action_horizon_bounds_highs,
            np.full(4, 2.5, dtype=np.float32),
        )
        self.assertEqual(optimizer.l_vec.shape, (1, 3, 1))
        np.testing.assert_array_equal(
            optimizer.l_vec, np.ones((1, 3, 1), dtype=np.float32)
        )
        seed = np.zeros((1, 2, 2), dtype=np.float32)
        first = optimizer.optimize(seed)
        self.assertEqual(first.shape, (1, 2, 2))
        self.assertGreater(optimizer.solve_time, 0.0)
        optimizer.disable()
        self.assertFalse(optimizer.enabled)
        optimizer.enable()
        self.assertTrue(optimizer.enabled)

    def test_lifecycle_hooks_and_solver_params(self) -> None:
        rollout = _QuadraticRollout()
        cfg = ScipyOptCfg(num_iters=20, scipy_minimize_method="BFGS")
        optimizer = ScipyOpt(cfg, [rollout])
        seed = np.zeros((1, 1, 2), dtype=np.float32)
        optimizer.update_niters(10)
        self.assertEqual(cfg.num_iters, 10)
        self.assertEqual(optimizer.outer_iters, 10)
        optimizer.reinitialize(seed, clear_optimizer_state=True, reset_num_iters=True)
        self.assertEqual(cfg.num_iters, 20)
        with self.assertRaises(NotImplementedError):
            optimizer.reinitialize(seed, mask=np.array([True]))
        self.assertTrue(optimizer.shift())
        self.assertTrue(optimizer.shift(1))
        with self.assertRaises(ValueError):
            optimizer.shift(-1)
        optimizer.update_rollout_params({"goal": 1})
        self.assertEqual(rollout.updated_params[-1], ({"goal": 1}, {"num_particles": 1}))
        optimizer.update_goal_dt(0.05)
        self.assertEqual(rollout.updated_goal_dt[-1], 0.05)
        self.assertEqual(optimizer.get_all_rollout_instances(), [rollout])
        metrics = optimizer.compute_metrics(seed)
        self.assertEqual(metrics["actions"].shape, (1, 1, 2))
        optimizer.reset_shape()
        self.assertEqual(rollout.reset_shape_calls, 1)
        self.assertTrue(optimizer.reset_seed())
        optimizer.reset_cuda_graph()
        self.assertEqual(rollout.reset_cuda_graph_calls, 1)
        self.assertEqual(
            optimizer.get_recorded_trace(), {"debug": [], "debug_cost": []}
        )
        optimizer.debug_dump("")
        with self.assertRaises(ValueError):
            optimizer.debug_dump(3)
        optimizer.update_num_problems(1)
        self.assertEqual(rollout.batch_size, 1)
        with self.assertRaises(ValueError):
            optimizer.update_num_problems(2)
        self.assertEqual(cfg.num_problems, 1)
        with self.assertRaises(ValueError):
            optimizer.update_num_problems(0)
        self.assertTrue(
            optimizer.update_solver_params(
                {"scipy": {"num_iters": 6, "scipy_minimize_method": "CG"}}
            )
        )
        self.assertEqual(cfg.num_iters, 6)
        self.assertEqual(cfg.scipy_minimize_method, "CG")
        self.assertEqual(optimizer.outer_iters, 6)
        result = optimizer.optimize(seed)
        self.assertLess(_cost(result[0, 0]), 1.0e-2)
        for bad in (
            {},
            {"unknown": {"num_iters": 1}},
            {"scipy": {"unknown_field": 1}},
            {"scipy": "not-a-dict"},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    optimizer.update_solver_params(bad)
        with self.assertRaises(NotImplementedError):
            optimizer.update_solver_params({"scipy": {"scipy_minimize_method": "TNC"}})
        self.assertEqual(cfg.scipy_minimize_method, "CG")
        optimizer.debug_dump()
        optimizer.reset_shape()
        optimizer.reinitialize(seed, clear_optimizer_state=False, reset_num_iters=False)
        self.assertTrue(optimizer.shift(0))
        optimizer.update_niters(8)
        with self.assertRaises(ValueError):
            optimizer.update_niters(0)

    def test_custom_rollout_and_bad_inputs(self) -> None:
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
            ScipyOpt(ScipyOptCfg(num_iters=1), [_CustomRollout()])
        self.assertIn("custom Python Rollout", str(context.exception))
        rollout = _QuadraticRollout()
        with self.assertRaises(ValueError):
            ScipyOpt(ScipyOptCfg(num_iters=1), [rollout, rollout])
        with self.assertRaises(ValueError):
            ScipyOpt(ScipyOptCfg(num_iters=1), [])
        with self.assertRaises(ValueError):
            ScipyOpt("config", [rollout])  # type: ignore[arg-type]
        optimizer = ScipyOpt(ScipyOptCfg(num_iters=2), [rollout])
        with self.assertRaises(ValueError):
            optimizer.optimize(np.zeros((1, 2, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            optimizer.optimize(np.full((1, 1, 2), np.nan, dtype=np.float32))

        class _NanGradientRollout(_QuadraticRollout):
            def value_and_gradient(self, x):
                rows = np.asarray(x, dtype=np.float32)
                return self.value(rows), np.full_like(rows, np.nan)

        with self.assertRaises(ValueError):
            ScipyOpt(
                ScipyOptCfg(num_iters=5, scipy_minimize_method="BFGS"),
                [_NanGradientRollout()],
            ).optimize(np.zeros((1, 1, 2), dtype=np.float32))

        class _BadShapeRollout(_QuadraticRollout):
            def evaluate_action(self, act_seq, **kwargs):
                return np.zeros((1, 3), dtype=np.float32)

            def value_and_gradient(self, x):
                rows = np.asarray(x, dtype=np.float32)
                return self.value(rows), np.zeros((3,), dtype=np.float32)

        with self.assertRaises(ValueError):
            ScipyOpt(
                ScipyOptCfg(num_iters=5, scipy_minimize_method="BFGS"),
                [_BadShapeRollout()],
            ).optimize(np.zeros((1, 1, 2), dtype=np.float32))

    def test_repeated_optimize_and_reinitialize_reuse(self) -> None:
        seed = np.zeros((1, 1, 2), dtype=np.float32)
        scipy_opt = ScipyOpt(
            ScipyOptCfg(num_iters=20, scipy_minimize_method="BFGS"),
            [_QuadraticRollout()],
        )
        first = scipy_opt.optimize(seed)
        second = scipy_opt.optimize(seed)
        np.testing.assert_array_equal(first, second)
        torch_opt = TorchOpt(
            TorchOptCfg(
                num_iters=15,
                torch_optim_name="Adam",
                torch_optim_kwargs={"lr": 0.05},
            ),
            [_QuadraticRollout()],
        )
        fresh = TorchOpt(
            TorchOptCfg(
                num_iters=15,
                torch_optim_name="Adam",
                torch_optim_kwargs={"lr": 0.05},
            ),
            [_QuadraticRollout()],
        )
        torch_opt.optimize(seed)
        torch_opt.reinitialize(seed)
        reused = torch_opt.optimize(seed)
        expected = fresh.optimize(seed)
        np.testing.assert_allclose(reused, expected, atol=1.0e-6)

    def test_no_torch_or_scipy_imported(self) -> None:
        code = (
            "import sys\n"
            "import numpy as np\n"
            "from curobo_py.optim import ScipyOpt, ScipyOptCfg, TorchOpt, TorchOptCfg\n"
            "class R:\n"
            "    action_dim = 1\n"
            "    action_horizon = 1\n"
            "    horizon = 1\n"
            "    action_bound_lows = np.array([-2.0], dtype=np.float32)\n"
            "    action_bound_highs = np.array([2.0], dtype=np.float32)\n"
            "    batch_size = 1\n"
            "    def update_batch_size(self, b): self.batch_size = b\n"
            "    def value(self, x): return float(np.sum((np.asarray(x, dtype=np.float32) - np.float32(0.5)) ** 2))\n"
            "    def gradient(self, x): return np.float32(2.0) * (np.asarray(x, dtype=np.float32) - np.float32(0.5))\n"
            "    def value_and_gradient(self, x):\n"
            "        a = np.asarray(x, dtype=np.float32)\n"
            "        return self.value(a), self.gradient(a)\n"
            "    def evaluate_action(self, acts, **kw):\n"
            "        a = np.asarray(acts, dtype=np.float32)\n"
            "        class C:\n"
            "            def get_sum_cost_and_constraint(self, sum_horizon=False, include_all_hybrid=True):\n"
            "                return np.sum((a - np.float32(0.5)) ** 2, axis=-1, dtype=np.float32)\n"
            "        class Res: pass\n"
            "        r = Res(); r.costs_and_constraints = C(); return r\n"
            "    def update_params(self, goal, **kw): return True\n"
            "    def update_goal_dt(self, g): pass\n"
            "    def reset_shape(self): pass\n"
            "    def reset_cuda_graph(self): pass\n"
            "    def compute_metrics_from_action(self, a): return {}\n"
            "seed = np.zeros((1, 1, 1), dtype=np.float32)\n"
            "ScipyOpt(ScipyOptCfg(num_iters=8, scipy_minimize_method='BFGS'), [R()]).optimize(seed)\n"
            "TorchOpt(TorchOptCfg(num_iters=8, torch_optim_kwargs={'lr': 0.05}), [R()]).optimize(seed)\n"
            "bad = sorted(n for n in sys.modules if n == 'torch' or n.startswith('torch.') or n == 'scipy' or n.startswith('scipy.'))\n"
            "assert not bad, bad\n"
            "print('OPTIM_ADAPTERS_NO_TORCH_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("OPTIM_ADAPTERS_NO_TORCH_OK", proc.stdout)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("scipy", sys.modules)


class TestTorchOptBehavior(unittest.TestCase):
    def test_supported_optimizers_optimize_quadratic(self) -> None:
        seed = np.zeros((1, 1, 2), dtype=np.float32)
        for name in TORCH_SUPPORTED:
            with self.subTest(name=name):
                optimizer = TorchOpt(
                    TorchOptCfg(num_iters=100, torch_optim_name=name),
                    [_QuadraticRollout()],
                )
                action = optimizer.optimize(seed)
                self.assertEqual(action.shape, (1, 1, 2))
                self.assertEqual(action.dtype, np.float32)
                self.assertTrue(np.isfinite(action).all())
                self.assertLess(_cost(action[0, 0]), INITIAL_COST)
                self.assertGreater(optimizer.solve_time, 0.0)
                self.assertEqual(optimizer.opt_dt, optimizer.solve_time)
                self.assertEqual(optimizer.best_cost.shape, (1,))
                self.assertTrue(np.isfinite(optimizer.best_cost).all())
                self.assertEqual(optimizer.best_q.shape, (1, 2))
                np.testing.assert_allclose(
                    optimizer.best_q[0], action[0, 0], atol=1.0e-7
                )
                self.assertAlmostEqual(
                    float(optimizer.best_cost[0]),
                    _cost(action[0, 0]),
                    delta=1.0e-5,
                )
        adam = TorchOpt(
            TorchOptCfg(
                num_iters=300,
                torch_optim_name="Adam",
                torch_optim_kwargs={"lr": 0.05},
            ),
            [_QuadraticRollout()],
        )
        result = adam.optimize(seed)
        np.testing.assert_allclose(result[0, 0], TARGET, atol=1.0e-3)

    def test_properties_multiproblem_and_buffers(self) -> None:
        rollout = _QuadraticRollout()
        cfg = TorchOptCfg(
            num_iters=20,
            inner_iters=5,
            torch_optim_name="Adam",
            num_problems=2,
            num_particles=2,
            solver_name="torch-custom",
            step_scale=0.5,
        )
        optimizer = TorchOpt(cfg, [rollout], use_cuda_graph=True)
        self.assertIs(optimizer.config, cfg)
        self.assertIs(optimizer.device_cfg, cfg.device_cfg)
        self.assertTrue(optimizer.use_cuda_graph)
        self.assertTrue(optimizer.enabled)
        self.assertEqual(optimizer.action_horizon, 1)
        self.assertEqual(optimizer.action_dim, 2)
        self.assertEqual(optimizer.opt_dim, 2)
        self.assertEqual(optimizer.outer_iters, 4)
        self.assertEqual(optimizer.horizon, 1)
        self.assertEqual(optimizer.solver_names, ["torch-custom"])
        self.assertIs(optimizer.rollout_fn, rollout)
        np.testing.assert_array_equal(
            optimizer.action_bound_lows, np.full(2, -2.5, dtype=np.float32)
        )
        np.testing.assert_array_equal(
            optimizer.action_bound_highs, np.full(2, 2.5, dtype=np.float32)
        )
        self.assertEqual(optimizer.l_vec.shape, (2, 2, 1))
        np.testing.assert_array_equal(
            optimizer.l_vec, np.ones((2, 2, 1), dtype=np.float32)
        )
        self.assertEqual(optimizer.best_cost.shape, (2,))
        self.assertEqual(optimizer.best_q.shape, (2, 2))
        seed = np.zeros((2, 1, 2), dtype=np.float32)
        first = optimizer.optimize(seed)
        self.assertEqual(first.shape, (2, 1, 2))
        np.testing.assert_allclose(first[0, 0], first[1, 0], atol=1.0e-6)
        self.assertTrue(np.isfinite(optimizer.best_cost).all())
        self.assertEqual(optimizer.best_cost.shape, (2,))
        self.assertEqual(optimizer.best_q.shape, (2, 2))
        self.assertGreater(optimizer.solve_time, 0.0)
        optimizer.update_num_problems(3)
        self.assertEqual(cfg.num_problems, 3)
        self.assertEqual(optimizer.l_vec.shape, (3, 2, 1))
        self.assertEqual(optimizer.best_cost.shape, (3,))
        self.assertEqual(optimizer.best_q.shape, (3, 2))
        self.assertEqual(rollout.batch_size, 6)
        three = optimizer.optimize(np.zeros((3, 1, 2), dtype=np.float32))
        self.assertEqual(three.shape, (3, 1, 2))
        optimizer.update_num_problems(1)
        self.assertEqual(rollout.batch_size, 2)
        optimizer.disable()
        self.assertFalse(optimizer.enabled)
        optimizer.enable()
        self.assertTrue(optimizer.enabled)

    def test_lifecycle_hooks_and_reinitialize(self) -> None:
        rollout = _QuadraticRollout()
        cfg = TorchOptCfg(
            num_iters=10,
            torch_optim_name="Adam",
            torch_optim_kwargs={"lr": 0.05},
        )
        optimizer = TorchOpt(cfg, [rollout])
        seed = np.zeros((1, 1, 2), dtype=np.float32)
        first = optimizer.optimize(seed)
        self.assertLess(_cost(first[0, 0]), INITIAL_COST)
        self.assertLess(float(optimizer.best_cost[0]), INITIAL_COST)
        optimizer.reinitialize(
            seed, clear_optimizer_state=True, reset_num_iters=False
        )
        self.assertTrue(np.all(optimizer.best_q == 0.0))
        self.assertGreater(float(optimizer.best_cost[0]), INITIAL_COST)
        np.testing.assert_array_equal(
            optimizer.l_vec, np.ones((1, 1, 1), dtype=np.float32)
        )
        second = optimizer.optimize(seed)
        self.assertLess(_cost(second[0, 0]), INITIAL_COST)
        with self.assertRaises(NotImplementedError):
            optimizer.reinitialize(seed, mask=np.array([True]))
        optimizer.update_niters(5)
        self.assertEqual(cfg.num_iters, 5)
        optimizer.reinitialize(seed, reset_num_iters=True)
        self.assertEqual(cfg.num_iters, 10)
        self.assertTrue(optimizer.shift())
        self.assertTrue(optimizer.shift(2))
        with self.assertRaises(ValueError):
            optimizer.shift(-1)
        optimizer.update_rollout_params({"goal": 2})
        self.assertEqual(rollout.updated_params[-1], ({"goal": 2}, {"num_particles": 1}))
        optimizer.update_goal_dt(0.1)
        self.assertEqual(rollout.updated_goal_dt[-1], 0.1)
        self.assertEqual(optimizer.get_all_rollout_instances(), [rollout])
        self.assertEqual(
            optimizer.compute_metrics(seed)["actions"].shape, (1, 1, 2)
        )
        optimizer.reset_shape()
        self.assertEqual(rollout.reset_shape_calls, 1)
        self.assertTrue(optimizer.reset_seed())
        optimizer.reset_cuda_graph()
        self.assertEqual(rollout.reset_cuda_graph_calls, 1)
        self.assertEqual(
            optimizer.get_recorded_trace(), {"debug": [], "debug_cost": []}
        )
        optimizer.debug_dump("")
        with self.assertRaises(ValueError):
            optimizer.debug_dump(3)
        optimizer.debug_dump()
        self.assertTrue(
            optimizer.update_solver_params(
                {"torch": {"num_iters": 12, "torch_optim_kwargs": {"lr": 0.02}}}
            )
        )
        self.assertEqual(cfg.num_iters, 12)
        self.assertEqual(cfg.torch_optim_kwargs, {"lr": 0.02})
        self.assertEqual(optimizer.outer_iters, 12)
        result = optimizer.optimize(seed)
        self.assertLess(_cost(result[0, 0]), INITIAL_COST)
        for bad in (
            {},
            {"unknown": {"num_iters": 1}},
            {"torch": {"unknown_field": 1}},
            {"torch": "not-a-dict"},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    optimizer.update_solver_params(bad)
        with self.assertRaises(NotImplementedError):
            optimizer.update_solver_params({"torch": {"torch_optim_name": "NAdam"}})
        self.assertEqual(cfg.torch_optim_name, "Adam")
        with self.assertRaises(NotImplementedError):
            optimizer.update_solver_params(
                {"torch": {"torch_optim_class": object()}}
            )
        self.assertIsNone(cfg.torch_optim_class)
        with self.assertRaises(ValueError):
            optimizer.update_niters(0)

    def test_custom_rollout_and_bad_inputs(self) -> None:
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
            TorchOpt(TorchOptCfg(num_iters=1), [_CustomRollout()])
        self.assertIn("custom Python Rollout", str(context.exception))
        rollout = _QuadraticRollout()
        with self.assertRaises(ValueError):
            TorchOpt(TorchOptCfg(num_iters=1), [rollout, rollout])
        with self.assertRaises(ValueError):
            TorchOpt(TorchOptCfg(num_iters=1), [])
        with self.assertRaises(ValueError):
            TorchOpt("config", [rollout])  # type: ignore[arg-type]
        optimizer = TorchOpt(TorchOptCfg(num_iters=2), [rollout])
        with self.assertRaises(ValueError):
            optimizer.optimize(np.zeros((1, 2, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            optimizer.optimize(np.full((1, 1, 2), np.nan, dtype=np.float32))

        class _NanGradientRollout(_QuadraticRollout):
            def value_and_gradient(self, x):
                rows = np.asarray(x, dtype=np.float32)
                return self.value(rows), np.full_like(rows, np.nan)

        with self.assertRaises(ValueError):
            TorchOpt(
                TorchOptCfg(num_iters=5, torch_optim_name="Adam"),
                [_NanGradientRollout()],
            ).optimize(np.zeros((1, 1, 2), dtype=np.float32))

        class _BadShapeRollout(_QuadraticRollout):
            def evaluate_action(self, act_seq, **kwargs):
                return np.zeros((1, 3), dtype=np.float32)

            def value_and_gradient(self, x):
                rows = np.asarray(x, dtype=np.float32)
                return self.value(rows), np.zeros((3,), dtype=np.float32)

        with self.assertRaises(ValueError):
            TorchOpt(
                TorchOptCfg(num_iters=5, torch_optim_name="Adam"),
                [_BadShapeRollout()],
            ).optimize(np.zeros((1, 1, 2), dtype=np.float32))


if __name__ == "__main__":
    unittest.main(verbosity=2)
