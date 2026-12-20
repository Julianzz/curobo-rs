#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""API contract harness for curobo_py against the T1 AST-inventoried curobo surface.

The harness never imports ``curobo`` or ``torch``.  It reads the expected public
surface from ``api_surface.json`` (T1), imports every ``curobo_py.<module>`` (and
``curobo_py.content``), and compares:

* module ``__all__`` public names and symbol kinds;
* callable signatures (parameter names, kinds, order, defaults including ``**kwargs``);
* class members (methods/staticmethods/classmethods/properties/attributes) and
  property setter presence/signatures;
* ``dataclasses.is_dataclass`` plus dataclass field order, ``kw_only``, ``init`` and
  defaults (literal defaults exact, factory defaults require ``default_factory``,
  opaque defaults require a default of matching shape, never evaluated);
* per-module pass/fail plus bound vs unsupported-by-category coverage;
* the explicit approved override table (each rule carries a ``plan_ref``);
* the EXPLICITLY_UNSUPPORTED registry in ``api_contract_registry.json``;
* a torch-blocking import probe in a clean subprocess;
* the D7 top-level legacy export allowlist.

Approved overrides live in :data:`APPROVED_OVERRIDES`.  Unsupported registry
entries are accepted only when the target exists with T1-matching shape, carries an
allowed category plus a named probe, and the probe raises the declared error.
Stale, malformed, or unapproved entries fail the contract.

``--self-test`` builds a temporary fake ``curobo_py`` package from T1 (with the
approved overrides applied), runs the contract in a subprocess and asserts that the
fake passes and that intentional mutations/malformed registry entries fail while
naming the module, symbol, and expected-vs-actual detail.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import enum
import importlib
import importlib.abc
import importlib.metadata
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Optional

TESTS_DIR = Path(__file__).resolve().parent
DEFAULT_SURFACE = TESTS_DIR / "api_surface.json"
DEFAULT_REGISTRY = TESTS_DIR / "api_contract_registry.json"
WHEEL_DISTRIBUTION_NAME = "curobo-py"
FAKE_WHEEL_VERSION = "7.7.7"
SELF_TEST_TEMP_PREFIX = "curobo_api_contract_selftest_"

_MISSING = object()
_HAS_DEFAULT_FACTORY = getattr(dataclasses, "_HAS_DEFAULT_FACTORY", object())
_EMPTY = inspect.Parameter.empty

ALLOWED_LEGACY_EXPORTS = frozenset(
    {
        "Robot",
        "Planner",
        "Scene",
        "Mapper",
        "IkSolution",
        "PlannerSolution",
        "version",
        "__version__",
    }
)
LEGACY_CLASS_EXPORTS = frozenset(
    {"Robot", "Planner", "Scene", "Mapper", "IkSolution", "PlannerSolution"}
)

CATEGORY_ORDER = (
    "CUDA_ONLY",
    "OPTIONAL_DEP_BEHAVIOR",
    "RUST_BLOCKED_ALGORITHM",
    "OUT_OF_SCOPE_INTERNALS",
)
ALLOWED_CATEGORIES: dict[str, dict[str, Any]] = {
    "CUDA_ONLY": {
        "description": "Behavior that requires the CUDA backend/hardware.",
        "allowed_errors": frozenset({"RuntimeError", "ValueError", "NotImplementedError"}),
    },
    "OPTIONAL_DEP_BEHAVIOR": {
        "description": "Behavior that requires a missing optional Python dependency.",
        "allowed_errors": frozenset({"ImportError"}),
    },
    "RUST_BLOCKED_ALGORITHM": {
        "description": "Algorithm/optimizer explicitly blocked in the Rust core.",
        "allowed_errors": frozenset({"NotImplementedError"}),
    },
    "OUT_OF_SCOPE_INTERNALS": {
        "description": "Private _src internals outside the D4 public surface.",
        "allowed_errors": frozenset({"ImportError", "NotImplementedError"}),
    },
}
EXCEPTION_TYPES: dict[str, type[BaseException]] = {
    "ImportError": ImportError,
    "NotImplementedError": NotImplementedError,
    "RuntimeError": RuntimeError,
    "ValueError": ValueError,
}

APPROVED_OVERRIDES: list[dict[str, Any]] = [
    {
        "id": "devicecfg-device-cpu",
        "kind": "literal_default",
        "module_short": "types",
        "symbol": "DeviceCfg",
        "defaults": {"device": "opaque:torch.device('cuda', 0)"},
        "approved_literals": {"device": {"value": "cpu", "python_type": "str"}},
        "plan_ref": "D2; T3(c); IS-2; T6",
    },
    {
        "id": "devicecfg-dtype-float32",
        "kind": "literal_default",
        "module_short": "types",
        "symbol": "DeviceCfg",
        "defaults": {
            "dtype": "opaque:torch.float32",
            "collision_geometry_dtype": "opaque:torch.float32",
            "collision_gradient_dtype": "opaque:torch.float32",
            "collision_distance_dtype": "opaque:torch.float32",
        },
        "approved_literals": {
            "dtype": {"value": "float32", "python_type": "str"},
            "collision_geometry_dtype": {"value": "float32", "python_type": "str"},
            "collision_gradient_dtype": {"value": "float32", "python_type": "str"},
            "collision_distance_dtype": {"value": "float32", "python_type": "str"},
        },
        "plan_ref": "D2; T3(c); IS-2; T6",
    },
    {
        "id": "devicecfg-added-tensor-backend",
        "kind": "added_field",
        "module_short": "types",
        "symbol": "DeviceCfg",
        "name": "tensor_backend",
        "default": {"value": "numpy", "python_type": "str"},
        "kw_only": False,
        "init": True,
        "plan_ref": "D2; T3(c); IS-2; T6",
    },
    {
        "id": "devicecfg-cpu-preserves-fields",
        "kind": "behavior_probe",
        "probe": "override_devicecfg_cpu_preserves_fields",
        "module_short": "types",
        "symbol": "DeviceCfg",
        "plan_ref": "D2; T3(c); IS-2; T6",
    },
    {
        "id": "contentpath-call-time-defaults",
        "kind": "call_time_default",
        "module_short": "types",
        "symbol": "ContentPath",
        "helpers": {
            "robot_config_root_path": "get_robot_configs_path",
            "robot_xrdf_root_path": "get_robot_configs_path",
            "robot_urdf_root_path": "get_assets_path",
            "robot_asset_root_path": "get_assets_path",
            "scene_config_root_path": "get_scene_configs_path",
            "world_asset_root_path": "get_assets_path",
        },
        "defaults": {
            "robot_config_root_path": "opaque:get_robot_configs_path()",
            "robot_xrdf_root_path": "opaque:get_robot_configs_path()",
            "robot_urdf_root_path": "opaque:get_assets_path()",
            "robot_asset_root_path": "opaque:get_assets_path()",
            "scene_config_root_path": "opaque:get_scene_configs_path()",
            "world_asset_root_path": "opaque:get_assets_path()",
        },
        "plan_ref": "D5; T3(c); T8; T12",
    },
    {
        "id": "contentpath-call-time-default-behavior",
        "kind": "behavior_probe",
        "probe": "override_contentpath_call_time_defaults",
        "module_short": "types",
        "symbol": "ContentPath",
        "plan_ref": "D5; T3(c); T8; T12",
    },
    {
        "id": "mappercfg-device-cpu",
        "kind": "literal_default",
        "module_short": "perception",
        "symbol": "MapperCfg",
        "defaults": {"device": "literal:'cuda:0'"},
        "approved_literals": {"device": {"value": "cpu", "python_type": "str"}},
        "plan_ref": "D2; D5; T3(c); T11",
    },
    {
        "id": "filterdepth-device-cuda-no-silent-fallback",
        "kind": "behavior_probe",
        "probe": "override_filterdepth_no_silent_fallback",
        "module_short": "perception",
        "symbol": "FilterDepth",
        "plan_ref": "D2; IS-7; T3(c); T27",
    },
    {
        "id": "filterdepth-vs-filterdepthconfig-defaults",
        "kind": "documented_difference",
        "probe": "override_filterdepth_constructor_defaults",
        "module_short": "perception",
        "symbol": "FilterDepth",
        "note": (
            "FilterDepth.__init__ keeps cuRobo's public defaults "
            "bilateral_sigma_spatial=10.0 and bilateral_sigma_depth=0.1 (T1 surface), "
            "while the non-public internal FilterDepthConfig dataclass defaults to 2.0 "
            "and 0.05; FilterDepthConfig is not in curobo_py.perception.__all__ and the "
            "contract enforces the T1 public constructor defaults."
        ),
        "plan_ref": "D2; T3(c); T11; T27",
    },
    {
        "id": "version-wheel-version",
        "kind": "behavior_probe",
        "probe": "override_version_wheel_version",
        "module_short": None,
        "symbol": "__version__",
        "plan_ref": "D7; T3(c); T13",
    },
]


class OverrideProbeError(Exception):
    pass


class ProbeSetupError(Exception):
    pass


@dataclasses.dataclass
class ProbeContext:
    entry: dict[str, Any]
    module_name: str
    module_obj: Any
    symbol_obj: Any
    symbol_name: str
    member_name: Optional[str]
    field_name: Optional[str]




def decode_literal_dict(desc: dict[str, Any]) -> tuple[Any, str]:
    python_type = desc.get("python_type", "NoneType")
    value = desc.get("value")
    if python_type == "NoneType":
        return None, python_type
    if python_type == "bool":
        return bool(value), python_type
    if python_type == "int":
        return int(value), python_type
    if python_type == "float":
        return float(value), python_type
    if python_type == "str":
        return str(value), python_type
    if python_type == "tuple":
        if isinstance(value, (list, tuple)):
            return tuple(value), python_type
        return (value,), python_type
    if python_type == "list":
        return list(value) if isinstance(value, (list, tuple)) else [value], python_type
    if python_type == "dict":
        return dict(value) if isinstance(value, dict) else {}, python_type
    return value, python_type


def literal_expr(desc: dict[str, Any]) -> str:
    value, _ = decode_literal_dict(desc)
    return repr(value)


def literal_type_matches(value: Any, python_type: str) -> bool:
    if python_type == "NoneType":
        return value is None
    expected_type = {
        "bool": bool,
        "int": int,
        "float": float,
        "str": str,
        "tuple": tuple,
        "list": list,
        "dict": dict,
    }.get(python_type)
    if expected_type is None:
        return True
    return type(value) is expected_type


def _describe_default_value(value: Any) -> str:
    if value is _HAS_DEFAULT_FACTORY:
        return "<dataclass default_factory sentinel>"
    if value is _MISSING:
        return "<missing>"
    return f"{value!r} ({type(value).__name__})"


def _override_literal_map() -> dict[tuple[str, str, str], dict[str, Any]]:
    result: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rule in APPROVED_OVERRIDES:
        if rule["kind"] == "literal_default":
            for name, literal in rule["approved_literals"].items():
                result[(rule["module_short"], rule["symbol"], name)] = literal
    return result


def _override_added_fields() -> dict[tuple[str, str], list[dict[str, Any]]]:
    result: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rule in APPROVED_OVERRIDES:
        if rule["kind"] == "added_field":
            result.setdefault((rule["module_short"], rule["symbol"]), []).append(rule)
    return result


def _override_call_time_map() -> dict[tuple[str, str], dict[str, str]]:
    result: dict[tuple[str, str], dict[str, str]] = {}
    for rule in APPROVED_OVERRIDES:
        if rule["kind"] == "call_time_default":
            result[(rule["module_short"], rule["symbol"])] = dict(rule["helpers"])
    return result


def compare_default(
    expected_desc: Optional[dict[str, Any]],
    *,
    actual_has_default: bool,
    actual_default: Any,
    actual_factory: Any,
    is_dataclass_field: bool,
    override_literal: Optional[dict[str, Any]],
    override_call_time: bool,
    owner_is_dataclass: bool,
    public_class_names: set[str],
) -> tuple[bool, str]:
    if expected_desc is None:
        if actual_has_default:
            factory_text = (
                "" if actual_factory is _MISSING else f" default_factory={actual_factory!r}"
            )
            return (
                False,
                "expected no default (required parameter); "
                f"actual has default={_describe_default_value(actual_default)}{factory_text}",
            )
        return True, ""

    expected_summary = expected_desc.get("descriptor", str(expected_desc))
    if not actual_has_default:
        return False, f"expected default {expected_summary}; actual parameter has no default (required)"

    actual_is_factory_actual = (
        actual_factory is not _MISSING and actual_factory is not None
    ) or actual_default is _HAS_DEFAULT_FACTORY

    if override_literal is not None:
        expected_value, expected_type = decode_literal_dict(override_literal)
        if actual_is_factory_actual:
            return (
                False,
                f"expected approved literal default {expected_value!r} ({expected_type}); "
                f"actual default_factory={actual_factory!r}",
            )
        if not literal_type_matches(actual_default, expected_type) or actual_default != expected_value:
            return (
                False,
                f"expected approved literal default {expected_value!r} ({expected_type}); "
                f"actual {actual_default!r} ({type(actual_default).__name__})",
            )
        return True, ""

    if override_call_time:
        if is_dataclass_field:
            if actual_factory is not _MISSING:
                if not callable(actual_factory):
                    return (
                        False,
                        "expected call-time default (default_factory callable or None sentinel); "
                        f"actual default_factory={actual_factory!r}",
                    )
                return True, ""
            if actual_default is None:
                return True, ""
            return (
                False,
                "expected call-time default (default_factory callable or None sentinel); "
                f"actual field default={actual_default!r} ({type(actual_default).__name__})",
            )
        if actual_default is _HAS_DEFAULT_FACTORY or actual_default is None or callable(actual_default):
            return True, ""
        return (
            False,
            "expected call-time default (dataclass default_factory sentinel or None); "
            f"actual signature default={actual_default!r} ({type(actual_default).__name__})",
        )

    kind = expected_desc.get("kind")
    if kind == "literal":
        if actual_is_factory_actual:
            return (
                False,
                f"expected literal default {expected_summary}; "
                f"actual default_factory={actual_factory!r}",
            )
        expected_value, expected_type = decode_literal_dict(expected_desc)
        if not literal_type_matches(actual_default, expected_type) or actual_default != expected_value:
            return (
                False,
                f"expected literal default {expected_value!r} ({expected_type}); "
                f"actual {actual_default!r} ({type(actual_default).__name__})",
            )
        return True, ""

    if kind == "factory":
        expected_name = expected_desc.get("name")
        if is_dataclass_field:
            if actual_factory is _MISSING or actual_factory is None or not callable(actual_factory):
                return (
                    False,
                    f"expected default_factory:{expected_name}; "
                    f"actual field default={_describe_default_value(actual_default)} "
                    f"default_factory={actual_factory!r}",
                )
            if expected_name in ("dict", "list"):
                if actual_factory is not (dict if expected_name == "dict" else list):
                    return (
                        False,
                        f"expected default_factory:{expected_name}; "
                        f"actual default_factory={actual_factory!r}",
                    )
            elif expected_name != "<lambda>" and expected_name in public_class_names:
                actual_name = getattr(actual_factory, "__name__", None)
                if actual_name != expected_name:
                    return (
                        False,
                        f"expected default_factory:{expected_name}; "
                        f"actual default_factory={actual_factory!r} (__name__={actual_name!r})",
                    )
            return True, ""
        if actual_default is _HAS_DEFAULT_FACTORY:
            return True, ""
        if not callable(actual_default):
            return (
                False,
                f"expected default_factory:{expected_name}; "
                f"actual signature default={_describe_default_value(actual_default)}",
            )
        return True, ""

    return True, ""




def _probe_args(entry: dict[str, Any], key: str = "probe_args") -> list[Any]:
    value = entry.get(key, [])
    if not isinstance(value, list):
        raise ProbeSetupError(f"{key} must be a list; actual {value!r}")
    return list(value)


def _probe_kwargs(entry: dict[str, Any], key: str = "probe_kwargs") -> dict[str, Any]:
    value = entry.get(key, {})
    if not isinstance(value, dict):
        raise ProbeSetupError(f"{key} must be an object; actual {value!r}")
    return dict(value)


def _probe_call_symbol(ctx: ProbeContext) -> None:
    if not callable(ctx.symbol_obj):
        raise ProbeSetupError(
            f"expected callable symbol for call_symbol probe; actual {type(ctx.symbol_obj).__name__}"
        )
    ctx.symbol_obj(*_probe_args(ctx.entry), **_probe_kwargs(ctx.entry))


def _probe_instance_method_call(ctx: ProbeContext) -> None:
    if ctx.member_name is None:
        raise ProbeSetupError("instance_method_call requires a 'member' target")
    if not inspect.isclass(ctx.symbol_obj):
        raise ProbeSetupError(
            f"expected class symbol for instance_method_call; actual {type(ctx.symbol_obj).__name__}"
        )
    instance = ctx.symbol_obj(*_probe_args(ctx.entry), **_probe_kwargs(ctx.entry))
    method = getattr(instance, ctx.member_name, None)
    if not callable(method):
        raise ProbeSetupError(
            f"expected callable member '{ctx.member_name}'; actual {method!r}"
        )
    method(*_probe_args(ctx.entry, "member_args"), **_probe_kwargs(ctx.entry, "member_kwargs"))


def _probe_class_method_call(ctx: ProbeContext) -> None:
    if ctx.member_name is None:
        raise ProbeSetupError("class_method_call requires a 'member' target")
    method = getattr(ctx.symbol_obj, ctx.member_name, None)
    if not callable(method):
        raise ProbeSetupError(
            f"expected callable member '{ctx.member_name}'; actual {method!r}"
        )
    method(*_probe_args(ctx.entry, "member_args"), **_probe_kwargs(ctx.entry, "member_kwargs"))


def _probe_config_field_construct(ctx: ProbeContext) -> None:
    if ctx.field_name is None:
        raise ProbeSetupError("config_field_construct requires a 'field' target")
    if "value" not in ctx.entry:
        raise ProbeSetupError(
            "config_field_construct requires a 'value' for the (config class, field) probe"
        )
    if not inspect.isclass(ctx.symbol_obj):
        raise ProbeSetupError(
            f"expected config class for config_field_construct; actual {type(ctx.symbol_obj).__name__}"
        )
    kwargs = _probe_kwargs(ctx.entry)
    kwargs[ctx.field_name] = ctx.entry["value"]
    ctx.symbol_obj(**kwargs)


def _probe_spline_trajectory_interpolate_cuda_only(ctx: ProbeContext) -> None:
    if not inspect.isclass(ctx.symbol_obj):
        raise ProbeSetupError(
            "expected class symbol for spline_trajectory_interpolate_cuda_only probe; "
            f"actual {type(ctx.symbol_obj).__name__}"
        )
    uniform_timing = getattr(ctx.module_obj, "UniformTiming", None)
    if not inspect.isclass(uniform_timing):
        raise ProbeSetupError(
            "expected spline_trajectory_interpolate_cuda_only probe to find UniformTiming; "
            f"actual {uniform_timing!r}"
        )
    timing = uniform_timing([0.1])
    trajectory = ctx.symbol_obj(
        control_points=[[[0.0], [0.0], [0.0], [0.0]]],
        joint_names=["joint_a"],
        timing=timing,
    )
    trajectory.interpolate(0.01)


def _probe_sphere_fit_surface_unsupported(ctx: ProbeContext) -> None:
    if not inspect.isclass(ctx.symbol_obj):
        raise ProbeSetupError(
            "expected enum class symbol for sphere_fit_surface_unsupported probe; "
            f"actual {type(ctx.symbol_obj).__name__}"
        )
    if ctx.member_name is None:
        raise ProbeSetupError(
            "sphere_fit_surface_unsupported requires a 'member' target"
        )
    fit_spheres_to_mesh = getattr(ctx.module_obj, "fit_spheres_to_mesh", None)
    if not callable(fit_spheres_to_mesh):
        raise ProbeSetupError(
            "expected curobo_py.sphere_fit.fit_spheres_to_mesh callable; "
            f"actual {fit_spheres_to_mesh!r}"
        )
    vertices = [
        [-0.05, -0.05, -0.05],
        [0.05, -0.05, -0.05],
        [0.05, 0.05, -0.05],
        [-0.05, 0.05, -0.05],
        [-0.05, -0.05, 0.05],
        [0.05, -0.05, 0.05],
        [0.05, 0.05, 0.05],
        [-0.05, 0.05, 0.05],
    ]
    faces = [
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
    ]
    fit_type = getattr(ctx.symbol_obj, ctx.member_name)
    fit_spheres_to_mesh((vertices, faces), num_spheres=4, fit_type=fit_type)


def _probe_config_create_unsupported(ctx: ProbeContext) -> None:
    if not inspect.isclass(ctx.symbol_obj):
        raise ProbeSetupError(
            "expected config class symbol for config_create_unsupported probe; "
            f"actual {type(ctx.symbol_obj).__name__}"
        )
    create = getattr(ctx.symbol_obj, "create", None)
    if not callable(create):
        raise ProbeSetupError(
            f"expected callable create on {ctx.symbol_name}; actual {create!r}"
        )
    kwargs = _probe_kwargs(ctx.entry)
    if ctx.member_name is not None and ctx.member_name != "create":
        if "value" not in ctx.entry:
            raise ProbeSetupError(
                "config_create_unsupported requires a 'value' for a non-create member "
                f"target; actual missing"
            )
        kwargs[ctx.member_name] = ctx.entry["value"]
    create(*_probe_args(ctx.entry), **kwargs)


def _probe_optim_custom_rollout_unsupported(ctx: ProbeContext) -> None:
    if not inspect.isclass(ctx.symbol_obj) or ctx.symbol_name != "MPPI":
        raise ProbeSetupError(
            "expected MPPI class symbol for optim_custom_rollout_unsupported probe; "
            f"actual {type(ctx.symbol_obj).__name__}"
        )
    cfg_cls = getattr(ctx.module_obj, "MPPICfg", None)
    if not callable(cfg_cls):
        raise ProbeSetupError(
            "optim_custom_rollout_unsupported probe requires curobo_py.optim.MPPICfg"
        )

    class _CustomRollout:
        action_dim = 2
        action_horizon = 1
        horizon = 1

        def evaluate_action(self, act_seq, **kwargs):
            raise AssertionError("unsupported rollout must be rejected before evaluation")

        @property
        def action_bound_lows(self):
            raise RuntimeError("custom Python Rollout bounds require torch")

        @property
        def action_bound_highs(self):
            raise RuntimeError("custom Python Rollout bounds require torch")

    ctx.symbol_obj(cfg_cls(num_iters=1, num_particles=2), [_CustomRollout()])


def _probe_kinematics_mesh_unsupported(ctx: ProbeContext) -> None:
    if not inspect.isclass(ctx.symbol_obj) or ctx.symbol_name != "Kinematics":
        raise ProbeSetupError(
            "expected Kinematics class symbol for kinematics_mesh_unsupported probe; "
            f"actual {ctx.symbol_name!r} ({type(ctx.symbol_obj).__name__})"
        )
    if ctx.member_name is None:
        raise ProbeSetupError("kinematics_mesh_unsupported requires a 'member' target")
    cfg_cls = getattr(ctx.module_obj, "KinematicsCfg", None)
    if not callable(cfg_cls):
        raise ProbeSetupError(
            "kinematics_mesh_unsupported probe requires curobo_py.kinematics.KinematicsCfg"
        )
    content = Path(__file__).resolve().parents[4] / "curobo" / "content"
    cfg = cfg_cls.from_robot_yaml_file(
        str(content / "configs" / "robot" / "franka.yml"),
        urdf_path=str(
            content
            / "assets"
            / "robot"
            / "franka_description"
            / "franka_panda.urdf"
        ),
    )
    instance = ctx.symbol_obj(cfg)
    method = getattr(instance, ctx.member_name, None)
    if not callable(method):
        raise ProbeSetupError(
            f"expected callable member '{ctx.member_name}'; actual {method!r}"
        )
    method(
        *_probe_args(ctx.entry, "member_args"),
        **_probe_kwargs(ctx.entry, "member_kwargs"),
    )


def _probe_ik_solver_member_unsupported(ctx: ProbeContext) -> None:
    if not inspect.isclass(ctx.symbol_obj) or ctx.symbol_name != "InverseKinematics":
        raise ProbeSetupError(
            "expected InverseKinematics class symbol for ik_solver_member_unsupported probe; "
            f"actual {ctx.symbol_name!r} ({type(ctx.symbol_obj).__name__})"
        )
    if ctx.member_name is None:
        raise ProbeSetupError("ik_solver_member_unsupported requires a 'member' target")
    kinematics_cls = getattr(ctx.module_obj, "KinematicsCfg", None)
    robot_cls = getattr(ctx.module_obj, "RobotCfg", None)
    cfg_cls = getattr(ctx.module_obj, "InverseKinematicsCfg", None)
    if not (
        inspect.isclass(kinematics_cls)
        and inspect.isclass(robot_cls)
        and inspect.isclass(cfg_cls)
    ):
        raise ProbeSetupError(
            "ik_solver_member_unsupported requires KinematicsCfg, RobotCfg and "
            "InverseKinematicsCfg on the module"
        )
    content = Path(__file__).resolve().parents[4] / "curobo" / "content"
    kinematics = kinematics_cls.from_robot_yaml_file(
        str(content / "configs" / "robot" / "franka.yml"),
        urdf_path=str(
            content
            / "assets"
            / "robot"
            / "franka_description"
            / "franka_panda.urdf"
        ),
    )
    robot = robot_cls(kinematics=kinematics, device_cfg=kinematics.device_cfg)
    cfg = cfg_cls.create(robot=robot)
    instance = ctx.symbol_obj(cfg)
    try:
        member = getattr(instance, ctx.member_name)
        if callable(member):
            member(
                *_probe_args(ctx.entry, "member_args"),
                **_probe_kwargs(ctx.entry, "member_kwargs"),
            )
    finally:
        instance.destroy()


def _probe_trajopt_solver_member_unsupported(ctx: ProbeContext) -> None:
    if not inspect.isclass(ctx.symbol_obj) or ctx.symbol_name != "TrajectoryOptimizer":
        raise ProbeSetupError(
            "expected TrajectoryOptimizer class symbol for "
            "trajopt_solver_member_unsupported probe; "
            f"actual {ctx.symbol_name!r} ({type(ctx.symbol_obj).__name__})"
        )
    if ctx.member_name is None:
        raise ProbeSetupError(
            "trajopt_solver_member_unsupported requires a 'member' target"
        )
    kinematics_cls = getattr(ctx.module_obj, "KinematicsCfg", None)
    robot_cls = getattr(ctx.module_obj, "RobotCfg", None)
    cfg_cls = getattr(ctx.module_obj, "TrajectoryOptimizerCfg", None)
    if not (
        inspect.isclass(kinematics_cls)
        and inspect.isclass(robot_cls)
        and inspect.isclass(cfg_cls)
    ):
        raise ProbeSetupError(
            "trajopt_solver_member_unsupported requires KinematicsCfg, RobotCfg and "
            "TrajectoryOptimizerCfg on the module"
        )
    content = Path(__file__).resolve().parents[4] / "curobo" / "content"
    kinematics = kinematics_cls.from_robot_yaml_file(
        str(content / "configs" / "robot" / "franka.yml"),
        urdf_path=str(
            content
            / "assets"
            / "robot"
            / "franka_description"
            / "franka_panda.urdf"
        ),
    )
    robot = robot_cls(kinematics=kinematics, device_cfg=kinematics.device_cfg)
    cfg = cfg_cls.create(robot=robot)
    instance = ctx.symbol_obj(cfg)
    try:
        member = getattr(instance, ctx.member_name)
        if callable(member):
            member(
                *_probe_args(ctx.entry, "member_args"),
                **_probe_kwargs(ctx.entry, "member_kwargs"),
            )
    finally:
        instance.destroy()


def _probe_trajopt_result_member_unsupported(ctx: ProbeContext) -> None:
    if (
        not inspect.isclass(ctx.symbol_obj)
        or ctx.symbol_name != "TrajectoryOptimizerResult"
    ):
        raise ProbeSetupError(
            "expected TrajectoryOptimizerResult class symbol for "
            "trajopt_result_member_unsupported probe; "
            f"actual {ctx.symbol_name!r} ({type(ctx.symbol_obj).__name__})"
        )
    if ctx.member_name is None:
        raise ProbeSetupError(
            "trajopt_result_member_unsupported requires a 'member' target"
        )
    instance = ctx.symbol_obj(success=None)
    member = getattr(instance, ctx.member_name)
    if callable(member):
        member(
            *_probe_args(ctx.entry, "member_args"),
            **_probe_kwargs(ctx.entry, "member_kwargs"),
        )


def _mpc_config_and_robot(module_obj: Any) -> tuple[Any, Any, Any]:
    kinematics_cls = getattr(module_obj, "KinematicsCfg", None)
    robot_cls = getattr(module_obj, "RobotCfg", None)
    cfg_cls = getattr(module_obj, "ModelPredictiveControlCfg", None)
    if not (
        inspect.isclass(kinematics_cls)
        and inspect.isclass(robot_cls)
        and inspect.isclass(cfg_cls)
    ):
        raise ProbeSetupError(
            "mpc probes require KinematicsCfg, RobotCfg and ModelPredictiveControlCfg on the module"
        )
    content = Path(__file__).resolve().parents[4] / "curobo" / "content"
    kinematics = kinematics_cls.from_robot_yaml_file(
        str(content / "configs" / "robot" / "franka.yml"),
        urdf_path=str(
            content
            / "assets"
            / "robot"
            / "franka_description"
            / "franka_panda.urdf"
        ),
    )
    robot = robot_cls(kinematics=kinematics, device_cfg=kinematics.device_cfg)
    return kinematics, robot, cfg_cls


def _probe_mpc_solver_member_unsupported(ctx: ProbeContext) -> None:
    if not inspect.isclass(ctx.symbol_obj) or ctx.symbol_name != "ModelPredictiveControl":
        raise ProbeSetupError(
            "expected ModelPredictiveControl class symbol for mpc_solver_member_unsupported probe; "
            f"actual {ctx.symbol_name!r} ({type(ctx.symbol_obj).__name__})"
        )
    if ctx.member_name is None:
        raise ProbeSetupError("mpc_solver_member_unsupported requires a 'member' target")
    _, robot, cfg_cls = _mpc_config_and_robot(ctx.module_obj)
    cfg = cfg_cls.create(robot=robot)
    instance = ctx.symbol_obj(cfg)
    try:
        member = getattr(instance, ctx.member_name)
        if callable(member):
            member(
                *_probe_args(ctx.entry, "member_args"),
                **_probe_kwargs(ctx.entry, "member_kwargs"),
            )
    finally:
        instance.destroy()


def _probe_mpc_graph_seed_unsupported(ctx: ProbeContext) -> None:
    if not inspect.isclass(ctx.symbol_obj) or ctx.symbol_name != "ModelPredictiveControl":
        raise ProbeSetupError(
            "expected ModelPredictiveControl class symbol for mpc_graph_seed_unsupported probe; "
            f"actual {ctx.symbol_name!r} ({type(ctx.symbol_obj).__name__})"
        )
    if ctx.member_name is None:
        raise ProbeSetupError("mpc_graph_seed_unsupported requires a 'member' target")
    import numpy as np

    _, robot, cfg_cls = _mpc_config_and_robot(ctx.module_obj)
    cfg = cfg_cls.create(robot=robot, use_graph_seed=True)
    instance = ctx.symbol_obj(cfg)
    try:
        state_cls = getattr(ctx.module_obj, "JointState", None)
        if not inspect.isclass(state_cls):
            raise ProbeSetupError(
                "mpc_graph_seed_unsupported probe requires curobo_py.model_predictive_control.JointState"
            )
        state = state_cls.from_position(
            instance.default_joint_position, joint_names=instance.joint_names
        )
        instance.setup(state)
        member = getattr(instance, ctx.member_name)
        if ctx.member_name == "update_goal_tool_poses_with_graph_seed":
            types_mod = importlib.import_module("curobo_py.types")
            kinematics_state = instance.compute_kinematics(state)
            tool_poses = kinematics_state.tool_poses
            position = np.asarray(tool_poses.position, dtype=np.float32)
            quaternion = np.asarray(tool_poses.quaternion, dtype=np.float32)
            goal = types_mod.GoalToolPose(
                tool_frames=list(instance.tool_frames),
                position=np.ascontiguousarray(position[:, :, :, None, :], dtype=np.float32),
                quaternion=np.ascontiguousarray(
                    quaternion[:, :, :, None, :], dtype=np.float32
                ),
            )
            member(goal)
        else:
            member(
                *_probe_args(ctx.entry, "member_args"),
                **_probe_kwargs(ctx.entry, "member_kwargs"),
            )
    finally:
        instance.destroy()


PROBE_DEFINITIONS: dict[str, Callable[[ProbeContext], None]] = {
    "call_symbol": _probe_call_symbol,
    "instance_method_call": _probe_instance_method_call,
    "class_method_call": _probe_class_method_call,
    "config_field_construct": _probe_config_field_construct,
    "spline_trajectory_interpolate_cuda_only": _probe_spline_trajectory_interpolate_cuda_only,
    "sphere_fit_surface_unsupported": _probe_sphere_fit_surface_unsupported,
    "config_create_unsupported": _probe_config_create_unsupported,
    "optim_custom_rollout_unsupported": _probe_optim_custom_rollout_unsupported,
    "kinematics_mesh_unsupported": _probe_kinematics_mesh_unsupported,
    "ik_solver_member_unsupported": _probe_ik_solver_member_unsupported,
    "trajopt_solver_member_unsupported": _probe_trajopt_solver_member_unsupported,
    "trajopt_result_member_unsupported": _probe_trajopt_result_member_unsupported,
    "mpc_solver_member_unsupported": _probe_mpc_solver_member_unsupported,
    "mpc_graph_seed_unsupported": _probe_mpc_graph_seed_unsupported,
}




def _probe_devicecfg_cpu_preserves_fields(runner: "ContractRunner") -> None:
    cls = runner.require_symbol("curobo_py.types", "DeviceCfg")
    if not inspect.isclass(cls):
        raise OverrideProbeError(
            f"expected DeviceCfg class; actual {type(cls).__name__}"
        )
    if not dataclasses.is_dataclass(cls):
        raise OverrideProbeError(
            f"expected DeviceCfg dataclass; actual is_dataclass={dataclasses.is_dataclass(cls)}"
        )
    field_names = [f.name for f in dataclasses.fields(cls)]
    try:
        cfg = cls()
    except Exception as exc:  # noqa: BLE001
        raise OverrideProbeError(
            f"expected DeviceCfg() default construction to succeed; "
            f"actual raised {type(exc).__name__}: {exc}"
        ) from exc
    cpu_method = getattr(cfg, "cpu", None)
    if not callable(cpu_method):
        raise OverrideProbeError(
            f"expected DeviceCfg.cpu() callable; actual {cpu_method!r}"
        )
    try:
        cpu_cfg = cpu_method()
    except Exception as exc:  # noqa: BLE001
        raise OverrideProbeError(
            f"expected DeviceCfg().cpu() to succeed; actual raised "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(cpu_cfg, cls):
        raise OverrideProbeError(
            f"expected DeviceCfg.cpu() to return DeviceCfg; actual {type(cpu_cfg).__name__}"
        )
    cpu_device = getattr(cpu_cfg, "device", _MISSING)
    if cpu_device != "cpu":
        raise OverrideProbeError(
            f"expected DeviceCfg().cpu().device == 'cpu'; actual {cpu_device!r}"
        )
    for name in field_names:
        if name == "device":
            continue
        expected = getattr(cfg, name, _MISSING)
        actual = getattr(cpu_cfg, name, _MISSING)
        if expected is _MISSING or actual is _MISSING or actual != expected:
            raise OverrideProbeError(
                f"expected DeviceCfg.cpu() to preserve field '{name}'; "
                f"actual expected {expected!r} got {actual!r}"
            )


def _probe_contentpath_call_time_defaults(runner: "ContractRunner") -> None:
    cls = runner.require_symbol("curobo_py.types", "ContentPath")
    if not inspect.isclass(cls):
        raise OverrideProbeError(
            f"expected ContentPath class; actual {type(cls).__name__}"
        )
    if not dataclasses.is_dataclass(cls):
        raise OverrideProbeError(
            f"expected ContentPath dataclass; actual is_dataclass={dataclasses.is_dataclass(cls)}"
        )
    helpers = _override_call_time_map()[("types", "ContentPath")]
    try:
        fields = {f.name: f for f in dataclasses.fields(cls)}
        signature = inspect.signature(cls)
    except (TypeError, ValueError) as exc:
        raise OverrideProbeError(
            f"expected ContentPath dataclass introspection; actual raised "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    for name in helpers:
        field = fields.get(name)
        if field is None:
            raise OverrideProbeError(
                f"expected ContentPath dataclass field '{name}'; actual missing"
            )
        has_factory = field.default_factory is not dataclasses.MISSING
        concrete_default = (
            field.default is not dataclasses.MISSING and field.default is not None
        )
        if not has_factory and concrete_default:
            raise OverrideProbeError(
                f"expected call-time resolution for ContentPath field '{name}' "
                f"(default_factory callable or None sentinel); actual import-time "
                f"default={field.default!r}"
            )
        if has_factory and not callable(field.default_factory):
            raise OverrideProbeError(
                f"expected callable default_factory for ContentPath field '{name}'; "
                f"actual default_factory={field.default_factory!r}"
            )
        param = signature.parameters.get(name)
        if param is None:
            raise OverrideProbeError(
                f"expected ContentPath constructor parameter '{name}'; actual missing"
            )
        if param.default is not _HAS_DEFAULT_FACTORY and param.default is not None:
            raise OverrideProbeError(
                f"expected call-time default for ContentPath parameter '{name}' "
                f"(dataclass factory sentinel or None); actual signature "
                f"default={param.default!r}"
            )


def _probe_filterdepth_no_silent_fallback(runner: "ContractRunner") -> None:
    cls = runner.require_symbol("curobo_py.perception", "FilterDepth")
    if not inspect.isclass(cls):
        raise OverrideProbeError(
            f"expected FilterDepth class; actual {type(cls).__name__}"
        )
    try:
        signature = inspect.signature(cls)
    except (TypeError, ValueError) as exc:
        raise OverrideProbeError(
            f"expected FilterDepth constructor signature; actual raised "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    device_param = signature.parameters.get("device")
    if device_param is None or device_param.default != "cuda":
        raise OverrideProbeError(
            "expected FilterDepth constructor parameter 'device' default 'cuda'; "
            f"actual {None if device_param is None else device_param.default!r}"
        )
    try:
        instance = cls((4, 4))
    except Exception as exc:  # noqa: BLE001
        message = str(exc).lower()
        if isinstance(exc, (RuntimeError, ValueError, NotImplementedError)) and (
            "cuda" in message or "device" in message
        ):
            return
        raise OverrideProbeError(
            "expected FilterDepth default device='cuda' to raise a loud "
            "RuntimeError/ValueError/NotImplementedError mentioning cuda/device "
            "(no silent fallback); actual raised "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    device = getattr(instance, "device", None)
    device_text = str(getattr(device, "type", device)).lower()
    if "cuda" not in device_text:
        raise OverrideProbeError(
            "expected FilterDepth device='cuda' to raise or construct a cuda "
            "device, never silently fall back; actual constructed device="
            f"{device!r} (silent CPU fallback)"
        )


def _probe_filterdepth_constructor_defaults(runner: "ContractRunner") -> None:
    mod = runner.require_module("curobo_py.perception")
    cls = runner.require_symbol("curobo_py.perception", "FilterDepth")
    if not inspect.isclass(cls):
        raise OverrideProbeError(
            f"expected FilterDepth class; actual {type(cls).__name__}"
        )
    try:
        signature = inspect.signature(cls)
    except (TypeError, ValueError) as exc:
        raise OverrideProbeError(
            f"expected FilterDepth constructor signature; actual raised "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    for name, expected in (
        ("bilateral_sigma_spatial", 10.0),
        ("bilateral_sigma_depth", 0.1),
    ):
        param = signature.parameters.get(name)
        actual = None if param is None else param.default
        if param is None or type(actual) is not float or actual != expected:
            raise OverrideProbeError(
                f"expected FilterDepth constructor default {name}={expected!r} "
                f"(T1 public surface; distinct from non-public FilterDepthConfig); "
                f"actual {actual!r}"
            )
    all_names = list(getattr(mod, "__all__", []))
    if "FilterDepthConfig" in all_names:
        raise OverrideProbeError(
            "expected FilterDepthConfig to remain a non-public internal class "
            "(not in curobo_py.perception.__all__); actual present in __all__"
        )


def _probe_version_wheel_version(runner: "ContractRunner") -> None:
    actual = runner.require_symbol("curobo_py", "__version__")
    try:
        expected = importlib.metadata.version(WHEEL_DISTRIBUTION_NAME)
    except Exception as exc:  # noqa: BLE001
        raise OverrideProbeError(
            f"expected wheel version from distribution metadata '{WHEEL_DISTRIBUTION_NAME}'; "
            f"actual metadata lookup failed: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(actual, str):
        raise OverrideProbeError(
            f"expected curobo_py.__version__ string equal to wheel version '{expected}'; "
            f"actual {type(actual).__name__}={actual!r}"
        )
    if actual != expected:
        raise OverrideProbeError(
            f"expected curobo_py.__version__ = wheel version '{expected}' from "
            f"distribution metadata '{WHEEL_DISTRIBUTION_NAME}' (not cuRobo's dynamic "
            f"version string); actual {actual!r}"
        )


OVERRIDE_PROBES: dict[str, Callable[["ContractRunner"], None]] = {
    "override_devicecfg_cpu_preserves_fields": _probe_devicecfg_cpu_preserves_fields,
    "override_contentpath_call_time_defaults": _probe_contentpath_call_time_defaults,
    "override_filterdepth_no_silent_fallback": _probe_filterdepth_no_silent_fallback,
    "override_filterdepth_constructor_defaults": _probe_filterdepth_constructor_defaults,
    "override_version_wheel_version": _probe_version_wheel_version,
}




class _TorchImportBlocker(importlib.abc.MetaPathFinder):

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname == "torch" or fullname.startswith("torch."):
            raise ImportError(
                f"torch import blocked by API contract torch probe: {fullname}"
            )
        return None


_TORCH_BLOCKER_INSTALLED = False


def _install_torch_blocker() -> None:
    global _TORCH_BLOCKER_INSTALLED
    if _TORCH_BLOCKER_INSTALLED:
        return
    sys.meta_path.insert(0, _TorchImportBlocker())
    _TORCH_BLOCKER_INSTALLED = True


_TORCH_PROBE_TEMPLATE = """\
import importlib
import importlib.abc
import os
import sys

extra = os.environ.get("CUROBO_API_CONTRACT_FAKE_ROOT")
if extra:
    sys.path.insert(0, extra)


class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ImportError(
                "torch import blocked by API contract torch probe: " + fullname
            )
        return None


sys.meta_path.insert(0, _Block())
modules = __MODULES__
import curobo_py
for name in modules:
    importlib.import_module(name)
loaded = sorted(n for n in sys.modules if n == "torch" or n.startswith("torch."))
if loaded:
    raise AssertionError("torch was imported at import time: " + repr(loaded))
print("TORCH_BLOCK_PROBE_OK modules=%d" % (1 + len(modules)))
"""




def build_surface_units(surface: dict[str, Any]) -> "OrderedDict[str, dict[str, Any]]":
    modules = surface.get("modules")
    symbols = surface.get("symbols")
    if not isinstance(modules, dict) or not isinstance(symbols, dict):
        raise ValueError("surface JSON must contain 'modules' and 'symbols' objects")
    units: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
    for mod_key, meta in modules.items():
        short = mod_key.split(".", 1)[1]
        actual_name = f"curobo_py.{short}"
        records: dict[str, dict[str, Any]] = {}
        for qname in meta.get("symbols", []):
            public_name = qname.rsplit(".", 1)[-1]
            record = symbols.get(qname)
            if isinstance(record, dict):
                records[public_name] = record
        units[actual_name] = {
            "expected_module": mod_key,
            "short": short,
            "all": list(meta.get("all", [])),
            "symbols": records,
            "content": False,
        }
    content = surface.get("content")
    if isinstance(content, dict):
        content_records: dict[str, dict[str, Any]] = {}
        for qname, record in content.get("symbols", {}).items():
            if isinstance(record, dict):
                content_records[qname.rsplit(".", 1)[-1]] = record
        units["curobo_py.content"] = {
            "expected_module": content.get("module", "curobo.content"),
            "short": "content",
            "all": list(content.get("all", [])),
            "symbols": content_records,
            "content": True,
        }
    return units


def _expected_member_count(unit: dict[str, Any]) -> int:
    total = 0
    for record in unit["symbols"].values():
        if record.get("kind") == "class":
            total += len(record.get("members", {}))
    return total


def _surface_symbol_qualified_name(expected_module: str, public_name: str) -> str:
    return f"{expected_module}.{public_name}"


@dataclasses.dataclass
class ModuleResult:
    actual_module: str
    expected_module: str
    short: str
    expected_all: list[str]
    expected_symbol_count: int
    expected_member_count: int
    content: bool = False
    imported: bool = False
    failures: list[str] = dataclasses.field(default_factory=list)
    notes: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class RegistryEntry:
    index: int
    raw: dict[str, Any]
    entry_id: str
    target_desc: str
    actual_module: Optional[str]
    expected_module: Optional[str]
    symbol: Optional[str]
    member: Optional[str]
    field: Optional[str]
    category: Optional[str]
    probe: Optional[str]
    expected_error: Optional[str]
    valid: bool = True
    accepted: bool = False
    accepted_detail: str = ""
    target_key: Optional[tuple[Any, ...]] = None




class ContractRunner:
    def __init__(
        self,
        surface: dict[str, Any],
        registry: dict[str, Any],
        *,
        surface_path: Path,
        registry_path: Path,
        fake_root: Optional[Path],
    ) -> None:
        self.surface = surface
        self.registry = registry
        self.surface_path = surface_path
        self.registry_path = registry_path
        self.fake_root = fake_root

        self.units = build_surface_units(surface)
        self.module_results: "OrderedDict[str, ModuleResult]" = OrderedDict()
        for actual_name, unit in self.units.items():
            self.module_results[actual_name] = ModuleResult(
                actual_module=actual_name,
                expected_module=unit["expected_module"],
                short=unit["short"],
                expected_all=list(unit["all"]),
                expected_symbol_count=len(unit["all"]),
                expected_member_count=_expected_member_count(unit),
                content=unit["content"],
            )

        self.global_failures: list[str] = []
        self.override_probe_status: dict[str, str] = {}
        self.shape_ok: dict[tuple[Any, ...], bool] = {}
        self.imported_modules: dict[str, Any] = {}
        self.import_errors: dict[str, str] = {}

        self.public_class_names: set[str] = set()
        for record in surface.get("symbols", {}).values():
            if isinstance(record, dict) and record.get("kind") == "class":
                name = record.get("public_name")
                if isinstance(name, str):
                    self.public_class_names.add(name)

        self.literal_overrides = _override_literal_map()
        self.added_fields = _override_added_fields()
        self.call_time_defaults = _override_call_time_map()

        self.registry_entries: list[RegistryEntry] = []
        self.torch_probe_ok = False
        self.torch_probe_detail = ""
        self.legacy_ok = True
        self.legacy_detail = ""


    def _result_for_module_name(
        self, actual_module: Optional[str]
    ) -> Optional[ModuleResult]:
        if actual_module is None:
            return None
        return self.module_results.get(actual_module)

    def _record_module_failure(self, actual_module: str, message: str) -> None:
        result = self._result_for_module_name(actual_module)
        if result is not None:
            result.failures.append(message)
        else:
            self.global_failures.append(message)

    def _fail_symbol(
        self, actual_module: str, symbol: str, message: str, *, member: Optional[str] = None
    ) -> None:
        self._record_module_failure(actual_module, message)
        self.shape_ok[("symbol", actual_module, symbol)] = False
        if member is not None:
            self._fail_member(actual_module, symbol, member, message=None)

    def _fail_member(
        self, actual_module: str, symbol: str, member: str, message: Optional[str] = None
    ) -> None:
        if message is not None:
            self._record_module_failure(actual_module, message)
        self.shape_ok[("member", actual_module, symbol, member)] = False
        self.shape_ok[("symbol", actual_module, symbol)] = False

    def _fail_field(
        self, actual_module: str, symbol: str, field: str, message: Optional[str] = None
    ) -> None:
        if message is not None:
            self._record_module_failure(actual_module, message)
        self.shape_ok[("field", actual_module, symbol, field)] = False
        self.shape_ok[("symbol", actual_module, symbol)] = False


    def require_module(self, actual_module: str) -> Any:
        mod = self.imported_modules.get(actual_module)
        if mod is None:
            error = self.import_errors.get(actual_module, "module was not imported")
            raise OverrideProbeError(
                f"expected {actual_module} imported; actual import failed: {error}"
            )
        return mod

    def require_symbol(self, actual_module: str, symbol: str) -> Any:
        mod = self.require_module(actual_module)
        if not hasattr(mod, symbol):
            raise OverrideProbeError(
                f"expected {actual_module}.{symbol} present; actual missing"
            )
        return getattr(mod, symbol)


    def _validate_surface(self) -> None:
        if not isinstance(self.surface, dict):
            self.global_failures.append(
                f"surface: expected JSON object; actual {type(self.surface).__name__}"
            )
            return
        surface = self.surface
        if surface.get("schema_version") != 1:
            self.global_failures.append(
                f"surface: schema_version expected 1; actual {surface.get('schema_version')!r}"
            )
        total_symbols = len(surface.get("symbols", {}))
        declared = surface.get("total_all_symbols")
        if declared != total_symbols:
            self.global_failures.append(
                f"surface: total_all_symbols expected {total_symbols} entries in 'symbols'; "
                f"actual declared {declared!r}"
            )
        if len(self.units) != len(surface.get("modules", {})) + (
            1 if "content" in surface else 0
        ):
            self.global_failures.append(
                "surface: module index expected one entry per modules/content record; "
                f"actual units={len(self.units)}"
            )

    def _validate_overrides(self) -> None:
        seen_ids: set[str] = set()
        for position, rule in enumerate(APPROVED_OVERRIDES):
            if not isinstance(rule, dict):
                self.global_failures.append(
                    f"override table: entry #{position} expected object; actual {type(rule).__name__}"
                )
                continue
            rule_id = rule.get("id")
            plan_ref = rule.get("plan_ref")
            if not isinstance(rule_id, str) or not rule_id:
                self.global_failures.append(
                    f"override table: entry #{position} missing required 'id'; expected non-empty string; actual {rule_id!r}"
                )
            elif rule_id in seen_ids:
                self.global_failures.append(
                    f"override table: duplicate id '{rule_id}'; expected unique ids; actual duplicate"
                )
            else:
                seen_ids.add(rule_id)
            if not isinstance(plan_ref, str) or not plan_ref.strip():
                self.global_failures.append(
                    f"override table: entry '{rule_id}' missing required 'plan_ref'; "
                    f"expected non-empty plan reference; actual {plan_ref!r}"
                )
            kind = rule.get("kind")
            module_short = rule.get("module_short")
            symbol = rule.get("symbol")
            if module_short is not None:
                expected_module = f"curobo.{module_short}"
                unit = self.units.get(f"curobo_py.{module_short}")
                if unit is None:
                    self.global_failures.append(
                        f"override table: entry '{rule_id}' target module expected a public surface module; "
                        f"actual unknown module '{expected_module}'"
                    )
                    continue
                record = unit["symbols"].get(str(symbol))
                if record is None:
                    self.global_failures.append(
                        f"override table: entry '{rule_id}' target expected {expected_module}.{symbol} present in T1; "
                        f"actual missing (stale override entry)"
                    )
                    continue
            elif kind not in ("behavior_probe",):
                self.global_failures.append(
                    f"override table: entry '{rule_id}' expected a target module/symbol or behavior_probe; "
                    f"actual kind={kind!r}"
                )
                continue
            else:
                record = None

            if kind == "literal_default":
                unit = self.units[f"curobo_py.{module_short}"]
                record = unit["symbols"][str(symbol)]
                if record.get("kind") != "class":
                    self.global_failures.append(
                        f"override table: entry '{rule_id}' expected class target; "
                        f"actual kind={record.get('kind')}"
                    )
                    continue
                ctor_params = {
                    p["name"]: p for p in record.get("constructor", {}).get("parameters", [])
                }
                dataclass_fields = {}
                if record.get("is_dataclass") and record.get("dataclass"):
                    dataclass_fields = {
                        f["name"]: f for f in record["dataclass"].get("fields", [])
                    }
                for name, expected_desc in rule.get("defaults", {}).items():
                    param = ctor_params.get(name)
                    field = dataclass_fields.get(name)
                    if param is None or field is None:
                        self.global_failures.append(
                            f"override table: entry '{rule_id}' target {module_short}.{symbol}.{name} "
                            f"expected constructor parameter and dataclass field; "
                            f"actual param_present={param is not None} field_present={field is not None}"
                        )
                        continue
                    for where, descriptor in (
                        ("constructor parameter", (param.get("default") or {}).get("descriptor")),
                        ("dataclass field", (field.get("default") or {}).get("descriptor")),
                    ):
                        if descriptor != expected_desc:
                            self.global_failures.append(
                                f"override table: entry '{rule_id}' target {module_short}.{symbol}.{name} "
                                f"{where} expected surface descriptor {expected_desc!r}; "
                                f"actual {descriptor!r}"
                            )
                    if name not in rule.get("approved_literals", {}):
                        self.global_failures.append(
                            f"override table: entry '{rule_id}' expected approved_literals for '{name}'; actual missing"
                        )
            elif kind == "call_time_default":
                unit = self.units[f"curobo_py.{module_short}"]
                record = unit["symbols"][str(symbol)]
                ctor_params = {
                    p["name"]: p for p in record.get("constructor", {}).get("parameters", [])
                }
                dataclass_fields = {
                    f["name"]: f
                    for f in (record.get("dataclass") or {}).get("fields", [])
                }
                helpers = rule.get("helpers", {})
                defaults = rule.get("defaults", {})
                for name, helper in helpers.items():
                    if name not in defaults:
                        self.global_failures.append(
                            f"override table: entry '{rule_id}' helper target '{name}' expected in defaults; actual missing"
                        )
                        continue
                    expected_desc = defaults[name]
                    param = ctor_params.get(name)
                    field = dataclass_fields.get(name)
                    if param is None or field is None:
                        self.global_failures.append(
                            f"override table: entry '{rule_id}' target {module_short}.{symbol}.{name} "
                            f"expected constructor parameter and dataclass field; "
                            f"actual param_present={param is not None} field_present={field is not None}"
                        )
                        continue
                    for where, descriptor in (
                        ("constructor parameter", (param.get("default") or {}).get("descriptor")),
                        ("dataclass field", (field.get("default") or {}).get("descriptor")),
                    ):
                        if descriptor != expected_desc:
                            self.global_failures.append(
                                f"override table: entry '{rule_id}' target {module_short}.{symbol}.{name} "
                                f"{where} expected surface descriptor {expected_desc!r}; "
                                f"actual {descriptor!r}"
                            )
            elif kind == "added_field":
                unit = self.units[f"curobo_py.{module_short}"]
                record = unit["symbols"][str(symbol)]
                if not record.get("is_dataclass"):
                    self.global_failures.append(
                        f"override table: entry '{rule_id}' expected dataclass target; "
                        f"actual is_dataclass={record.get('is_dataclass')}"
                    )
                name = rule.get("name")
                existing = {
                    p["name"] for p in record.get("constructor", {}).get("parameters", [])
                } | {
                    f["name"] for f in (record.get("dataclass") or {}).get("fields", [])
                }
                if name in existing:
                    self.global_failures.append(
                        f"override table: entry '{rule_id}' added field '{name}' expected absent from T1; "
                        f"actual present"
                    )
                if "default" not in rule:
                    self.global_failures.append(
                        f"override table: entry '{rule_id}' expected default; actual missing"
                    )
            elif kind in ("behavior_probe", "documented_difference"):
                probe_name = rule.get("probe")
                if probe_name not in OVERRIDE_PROBES:
                    self.global_failures.append(
                        f"override table: entry '{rule_id}' expected named probe in {sorted(OVERRIDE_PROBES)}; "
                        f"actual {probe_name!r}"
                    )
                if kind == "documented_difference" and not rule.get("note"):
                    self.global_failures.append(
                        f"override table: entry '{rule_id}' expected non-empty documented note; actual missing"
                    )
            else:
                self.global_failures.append(
                    f"override table: entry '{rule_id}' expected known kind; actual {kind!r}"
                )


    def _registry_failure(self, message: str, actual_module: Optional[str] = None) -> None:
        result = self._result_for_module_name(actual_module)
        if result is not None:
            result.failures.append(message)
        else:
            self.global_failures.append(message)

    def _validate_registry(self) -> None:
        if not isinstance(self.registry, dict):
            self.global_failures.append(
                f"registry: expected JSON object; actual {type(self.registry).__name__}"
            )
            return
        if self.registry.get("schema_version") != 1:
            self.global_failures.append(
                f"registry: schema_version expected 1; actual {self.registry.get('schema_version')!r}"
            )
        declared_categories = self.registry.get("allowed_categories")
        if declared_categories is not None:
            if not isinstance(declared_categories, list) or set(declared_categories) != set(
                CATEGORY_ORDER
            ):
                self.global_failures.append(
                    "registry: allowed_categories expected "
                    f"{list(CATEGORY_ORDER)}; actual {declared_categories!r}"
                )
        raw_entries = self.registry.get("unsupported", [])
        if not isinstance(raw_entries, list):
            self.global_failures.append(
                f"registry: 'unsupported' expected list; actual {type(raw_entries).__name__}"
            )
            return

        seen_ids: set[str] = set()
        seen_targets: dict[tuple[Any, ...], str] = {}

        for index, raw in enumerate(raw_entries):
            if not isinstance(raw, dict):
                self.global_failures.append(
                    f"registry: entry #{index} expected object; actual {type(raw).__name__}"
                )
                continue
            entry_id = raw.get("id") if isinstance(raw.get("id"), str) and raw.get("id") else f"#{index}"
            module_name = raw.get("module")
            symbol = raw.get("symbol")
            member = raw.get("member")
            field = raw.get("field")
            category = raw.get("category")
            probe = raw.get("probe")
            expected_error = raw.get("expected_error")

            target_desc = f"{module_name}.{symbol}"
            if member is not None:
                target_desc = f"{target_desc}.{member}"
            elif field is not None:
                target_desc = f"{target_desc}.{field} (config field)"
            prefix = f"registry: entry '{entry_id}' target '{target_desc}'"

            actual_module: Optional[str] = None
            expected_module: Optional[str] = None
            if isinstance(module_name, str):
                candidate = self.units.get(module_name)
                if candidate is not None:
                    actual_module = module_name
                    expected_module = candidate["expected_module"]
            entry = RegistryEntry(
                index=index,
                raw=raw,
                entry_id=entry_id,
                target_desc=target_desc,
                actual_module=actual_module,
                expected_module=expected_module,
                symbol=symbol if isinstance(symbol, str) else None,
                member=member if isinstance(member, str) else None,
                field=field if isinstance(field, str) else None,
                category=category if isinstance(category, str) else None,
                probe=probe if isinstance(probe, str) else None,
                expected_error=expected_error if isinstance(expected_error, str) else None,
            )
            failures: list[str] = []

            def fail(detail: str) -> None:
                failures.append(f"{prefix}: {detail}")

            if entry_id != f"#{index}" and entry_id in seen_ids:
                fail(
                    f"duplicate entry id; expected unique ids; actual duplicate '{entry_id}'"
                )
            seen_ids.add(entry_id)

            required_strings = ("id", "module", "symbol", "category", "probe", "expected_error", "reason", "plan_ref")
            for key in required_strings:
                value = raw.get(key)
                if key in ("module", "symbol", "category", "probe", "expected_error"):
                    if key not in raw:
                        if key == "category":
                            fail(
                                "missing required field 'category'; expected one of "
                                f"{list(CATEGORY_ORDER)}; actual missing"
                            )
                        elif key == "probe":
                            fail(
                                "missing required field 'probe'; expected a named probe id in "
                                f"{sorted(PROBE_DEFINITIONS)}; actual missing"
                            )
                        else:
                            fail(
                                f"missing required field '{key}'; expected non-empty string; actual missing"
                            )
                        continue
                if not isinstance(value, str) or not value.strip():
                    fail(
                        f"missing or invalid required field '{key}'; expected non-empty string; actual {value!r}"
                    )
                    continue
                if key == "category" and value not in ALLOWED_CATEGORIES:
                    fail(
                        f"invalid category {value!r}; expected one of {list(CATEGORY_ORDER)}; actual {value!r}"
                    )
                if key == "probe" and value not in PROBE_DEFINITIONS:
                    fail(
                        f"unknown probe id {value!r}; expected one of {sorted(PROBE_DEFINITIONS)}; actual {value!r}"
                    )

            if entry.actual_module is None:
                fail(
                    "unknown module; expected one of "
                    f"{sorted(self.units)}; actual {module_name!r}"
                )
            if entry.member is not None and entry.field is not None:
                fail(
                    "target specifies both 'member' and 'field'; expected exactly one or neither; "
                    f"actual member={entry.member!r} field={entry.field!r}"
                )

            if entry.actual_module is not None and entry.symbol is not None:
                unit = self.units[entry.actual_module]
                record = unit["symbols"].get(entry.symbol)
                if entry.symbol not in unit["all"] or record is None:
                    fail(
                        "stale registry entry: target symbol not found in expected API surface (T1); "
                        f"expected symbol '{entry.symbol}' in {expected_module} __all__; actual missing"
                    )
                else:
                    if entry.member is not None:
                        members = record.get("members", {}) if record.get("kind") == "class" else {}
                        if entry.member not in members:
                            fail(
                                "stale registry entry: target member not found in expected API surface (T1); "
                                f"expected member '{entry.member}' on {expected_module}.{entry.symbol}; "
                                "actual missing"
                            )
                    if entry.field is not None:
                        is_dataclass = bool(record.get("is_dataclass"))
                        expected_fields = {}
                        if is_dataclass:
                            dc = record.get("dataclass") or {}
                            for f in dc.get("fields", []):
                                expected_fields[f["name"]] = f
                            for f in dc.get("init_vars", []):
                                expected_fields[f["name"]] = f
                        if not is_dataclass:
                            fail(
                                "field entry must be keyed by (config class, field); "
                                f"expected dataclass config class at {expected_module}.{entry.symbol}; "
                                f"actual is_dataclass={is_dataclass}"
                            )
                        elif entry.field not in expected_fields:
                            fail(
                                "stale registry entry: config field not found in expected dataclass fields (T1); "
                                f"expected field '{entry.field}' on {expected_module}.{entry.symbol}; "
                                "actual missing"
                            )
                    key = (
                        entry.actual_module,
                        entry.symbol,
                        "member:" + entry.member if entry.member is not None else (
                            "field:" + entry.field if entry.field is not None else "symbol"
                        ),
                    )
                    if key in seen_targets:
                        fail(
                            "duplicate unsupported entry target key; expected unique "
                            f"(module, symbol, member/field); actual duplicate entries "
                            f"'{seen_targets[key]}' and '{entry_id}'"
                        )
                    else:
                        seen_targets[key] = entry_id
                    if entry.member is not None:
                        entry.target_key = ("member", entry.actual_module, entry.symbol, entry.member)
                    elif entry.field is not None:
                        entry.target_key = ("field", entry.actual_module, entry.symbol, entry.field)
                    else:
                        entry.target_key = ("symbol", entry.actual_module, entry.symbol)

            if entry.expected_error is not None and entry.expected_error in EXCEPTION_TYPES:
                if entry.field is not None:
                    if entry.expected_error != "NotImplementedError":
                        fail(
                            "unsupported config field entries must declare expected_error "
                            f"'NotImplementedError' (D10); actual {entry.expected_error!r} (expected NotImplementedError)"
                        )
                elif entry.category in ALLOWED_CATEGORIES:
                    allowed = ALLOWED_CATEGORIES[entry.category]["allowed_errors"]
                    if entry.expected_error not in allowed:
                        fail(
                            f"expected_error {entry.expected_error!r} is not allowed for category "
                            f"{entry.category}; expected one of {sorted(allowed)}; "
                            f"actual {entry.expected_error!r}"
                        )
            elif entry.expected_error is not None:
                fail(
                    f"unknown expected_error {entry.expected_error!r}; expected one of "
                    f"{sorted(EXCEPTION_TYPES)}; actual {entry.expected_error!r}"
                )

            if entry.probe == "config_field_construct":
                if entry.field is None:
                    fail(
                        "probe 'config_field_construct' requires a 'field' target keyed by "
                        "(config class, field); actual field missing"
                    )
                if "value" not in raw:
                    fail(
                        "missing required field 'value' for probe 'config_field_construct' "
                        "(config class, field); expected a construction value; actual missing"
                    )
            if "probe_args" in raw and not isinstance(raw.get("probe_args"), list):
                fail(f"invalid probe_args; expected list; actual {raw.get('probe_args')!r}")
            for kwargs_key in ("probe_kwargs", "member_kwargs"):
                if kwargs_key in raw and not isinstance(raw.get(kwargs_key), dict):
                    fail(f"invalid {kwargs_key}; expected object; actual {raw.get(kwargs_key)!r}")

            if failures:
                entry.valid = False
                for message in failures:
                    self._registry_failure(message, entry.actual_module)
            self.registry_entries.append(entry)


    def _import_modules(self) -> None:
        if self.fake_root is not None:
            sys.path.insert(0, str(self.fake_root))
        _install_torch_blocker()
        try:
            importlib.import_module("curobo_py")
            self.imported_modules["curobo_py"] = sys.modules["curobo_py"]
        except Exception as exc:  # noqa: BLE001
            self.import_errors["curobo_py"] = f"{type(exc).__name__}: {exc}"
        for actual_name in self.units:
            try:
                self.imported_modules[actual_name] = importlib.import_module(actual_name)
            except Exception as exc:  # noqa: BLE001
                self.import_errors[actual_name] = f"{type(exc).__name__}: {exc}"

    def _module_result(self, actual_name: str) -> ModuleResult:
        return self.module_results[actual_name]

    def _check_all_modules(self) -> None:
        for actual_name, unit in self.units.items():
            result = self.module_results[actual_name]
            if actual_name not in self.imported_modules:
                error = self.import_errors.get(actual_name, "module was not imported")
                result.failures.append(
                    f"{actual_name}: import failed; expected importable public module "
                    f"matching {unit['expected_module']}; actual {error}"
                )
                self.shape_ok[("module", actual_name)] = False
                continue
            result.imported = True
            try:
                self._check_module(actual_name, unit, self.imported_modules[actual_name])
            except Exception as exc:  # noqa: BLE001
                result.failures.append(
                    f"{actual_name}: contract check raised unexpectedly: "
                    f"{type(exc).__name__}: {exc}"
                )

    def _check_module(
        self, actual_name: str, unit: dict[str, Any], module_obj: Any
    ) -> None:
        result = self.module_results[actual_name]
        expected_all = list(unit["all"])
        expected_names = set(expected_all)
        actual_all = getattr(module_obj, "__all__", _MISSING)
        if actual_all is _MISSING:
            result.failures.append(
                f"{actual_name}: __all__ missing; expected public names {expected_all}; actual missing"
            )
            actual_list: list[Any] = []
        else:
            if not isinstance(actual_all, (list, tuple)) or any(
                not isinstance(item, str) for item in actual_all
            ):
                result.failures.append(
                    f"{actual_name}: __all__ expected list of strings; "
                    f"actual {actual_all!r}"
                )
                actual_list = []
            else:
                actual_list = list(actual_all)
                if len(actual_list) != len(set(actual_list)):
                    duplicates = sorted(
                        {n for n in actual_list if actual_list.count(n) > 1}
                    )
                    result.failures.append(
                        f"{actual_name}: __all__ duplicates public names {duplicates}; "
                        f"expected unique names {expected_all}; actual {actual_list}"
                    )
                actual_set = set(actual_list)
                missing = sorted(expected_names - actual_set)
                extra = sorted(actual_set - expected_names)
                if missing:
                    result.failures.append(
                        f"{actual_name}: __all__ missing public names {missing}; "
                        f"expected public names {expected_all}; actual {actual_list}"
                    )
                if extra:
                    result.failures.append(
                        f"{actual_name}: __all__ unexpected public names {extra}; "
                        f"expected public names {expected_all}; actual {actual_list}"
                    )
        for public_name in expected_all:
            record = unit["symbols"].get(public_name)
            if record is None:
                result.failures.append(
                    f"{actual_name}.{public_name}: expected symbol record in T1 surface; "
                    "actual missing record (surface/unit mismatch)"
                )
                continue
            symbol_key = ("symbol", actual_name, public_name)
            self.shape_ok[symbol_key] = True
            if not hasattr(module_obj, public_name):
                self._fail_symbol(
                    actual_name,
                    public_name,
                    f"{actual_name}.{public_name}: symbol expected present in {actual_name} "
                    f"__all__ and attribute; actual missing",
                )
                continue
            obj = getattr(module_obj, public_name)
            try:
                self._check_symbol(actual_name, public_name, obj, record, result)
            except Exception as exc:  # noqa: BLE001
                self._fail_symbol(
                    actual_name,
                    public_name,
                    f"{actual_name}.{public_name}: contract check raised unexpectedly: "
                    f"{type(exc).__name__}: {exc}",
                )

    def _check_symbol(
        self,
        actual_name: str,
        symbol: str,
        obj: Any,
        record: dict[str, Any],
        result: ModuleResult,
    ) -> None:
        expected_kind = record.get("kind")
        if expected_kind == "class":
            if not inspect.isclass(obj):
                self._fail_symbol(
                    actual_name,
                    symbol,
                    f"{actual_name}.{symbol}: symbol kind expected class; "
                    f"actual {type(obj).__name__}",
                )
                return
            self._check_class(actual_name, symbol, obj, record, result)
            return
        if expected_kind in ("function", "factory_function"):
            if not callable(obj) or inspect.isclass(obj):
                self._fail_symbol(
                    actual_name,
                    symbol,
                    f"{actual_name}.{symbol}: symbol kind expected {expected_kind}; "
                    f"actual {type(obj).__name__} callable={callable(obj)}",
                )
                return
            try:
                actual_params = list(inspect.signature(obj).parameters.values())
            except (TypeError, ValueError) as exc:
                self._fail_symbol(
                    actual_name,
                    symbol,
                    f"{actual_name}.{symbol}: callable signature expected inspectable; "
                    f"actual {type(exc).__name__}: {exc}",
                )
                return
            self._compare_parameters(
                expected_params=record.get("parameters", []),
                actual_params=actual_params,
                description=f"{actual_name}.{symbol}",
                actual_module=actual_name,
                symbol=symbol,
                owner_is_dataclass=False,
                result=result,
                fail_symbol_level=True,
            )
            return
        if expected_kind == "constant":
            if inspect.isclass(obj) or inspect.isroutine(obj):
                self._fail_symbol(
                    actual_name,
                    symbol,
                    f"{actual_name}.{symbol}: symbol kind expected constant; "
                    f"actual {type(obj).__name__}",
                )
                return
            value_desc = record.get("value")
            if isinstance(value_desc, dict) and value_desc.get("kind") == "literal":
                expected_value, expected_type = decode_literal_dict(value_desc)
                if not literal_type_matches(obj, expected_type) or obj != expected_value:
                    self._fail_symbol(
                        actual_name,
                        symbol,
                        f"{actual_name}.{symbol}: constant value expected "
                        f"{expected_value!r} ({expected_type}); actual {obj!r} "
                        f"({type(obj).__name__})",
                    )
            return
        self._fail_symbol(
            actual_name,
            symbol,
            f"{actual_name}.{symbol}: unsupported expected kind {expected_kind!r} in T1 surface",
        )


    def _added_field_specs(self, module_short: str, symbol: str) -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = []
        for rule in self.added_fields.get((module_short, symbol), []):
            default = rule.get("default", {})
            desc = {
                "kind": "literal",
                "value": default.get("value"),
                "python_type": default.get("python_type"),
                "source": repr(default.get("value")),
                "descriptor": "literal:" + repr(default.get("value")),
            }
            specs.append(
                {
                    "name": rule["name"],
                    "kw_only": bool(rule.get("kw_only", False)),
                    "init": bool(rule.get("init", True)),
                    "required": False,
                    "has_default": True,
                    "default": desc,
                }
            )
        return specs

    def _check_class(
        self,
        actual_name: str,
        symbol: str,
        obj: Any,
        record: dict[str, Any],
        result: ModuleResult,
    ) -> None:
        module_short = actual_name.split(".", 1)[1]
        is_expected_dataclass = bool(record.get("is_dataclass"))
        is_expected_enum = bool(record.get("is_enum"))
        if is_expected_enum and not issubclass(obj, enum.Enum):
            self._fail_symbol(
                actual_name,
                symbol,
                f"{actual_name}.{symbol}: enum class expected subclass of enum.Enum; "
                f"actual bases {[b.__name__ for b in obj.__mro__[1:]]}",
            )
        constructor = record.get("constructor") or {}
        if constructor.get("source") != "not_defined":
            try:
                actual_params = list(inspect.signature(obj).parameters.values())
            except (TypeError, ValueError) as exc:
                self._fail_symbol(
                    actual_name,
                    symbol,
                    f"{actual_name}.{symbol}: constructor signature expected inspectable; "
                    f"actual {type(exc).__name__}: {exc}",
                )
            else:
                expected_params = list(constructor.get("parameters", []))
                for spec in self._added_field_specs(module_short, symbol):
                    expected_params.append(
                        {
                            "name": spec["name"],
                            "kind": "POSITIONAL_OR_KEYWORD",
                            "order": len(expected_params),
                            "required": spec["required"],
                            "has_default": spec["has_default"],
                            "default": spec["default"],
                        }
                    )
                self._compare_parameters(
                    expected_params=expected_params,
                    actual_params=actual_params,
                    description=f"{actual_name}.{symbol}.__init__",
                    actual_module=actual_name,
                    symbol=symbol,
                    owner_is_dataclass=is_expected_dataclass,
                    result=result,
                    fail_symbol_level=True,
                )

        if is_expected_dataclass:
            self._check_dataclass(actual_name, symbol, obj, record, result)
        elif dataclasses.is_dataclass(obj):
            self._fail_symbol(
                actual_name,
                symbol,
                f"{actual_name}.{symbol}: dataclass expectation expected is_dataclass=False; "
                "actual dataclasses.is_dataclass=True",
            )

        members = record.get("members", {}) or {}
        for member_name, member in members.items():
            self.shape_ok[("member", actual_name, symbol, member_name)] = True
            if member.get("is_dataclass_field"):
                self.shape_ok.setdefault(("field", actual_name, symbol, member_name), True)
            self._check_member(
                actual_name,
                module_short,
                symbol,
                member_name,
                member,
                obj,
                result,
                is_expected_dataclass,
            )

    def _check_dataclass(
        self,
        actual_name: str,
        symbol: str,
        obj: Any,
        record: dict[str, Any],
        result: ModuleResult,
    ) -> None:
        module_short = actual_name.split(".", 1)[1]
        if not dataclasses.is_dataclass(obj):
            self._fail_symbol(
                actual_name,
                symbol,
                f"{actual_name}.{symbol}: dataclass expected dataclasses.is_dataclass=True; "
                f"actual False",
            )
            return
        dc_record = record.get("dataclass") or {}
        params = getattr(obj, "__dataclass_params__", None)
        if params is not None:
            expected_frozen = dc_record.get("frozen")
            actual_frozen = getattr(params, "frozen", _MISSING)
            if actual_frozen is not _MISSING and bool(actual_frozen) != bool(expected_frozen):
                self._fail_symbol(
                    actual_name,
                    symbol,
                    f"{actual_name}.{symbol}: dataclass frozen expected {expected_frozen!r}; "
                    f"actual {actual_frozen!r}",
                )
            expected_kw_only = dc_record.get("kw_only")
            actual_kw_only = getattr(params, "kw_only", _MISSING)
            if actual_kw_only is not _MISSING and actual_kw_only is not None:
                if bool(actual_kw_only) != bool(expected_kw_only):
                    self._fail_symbol(
                        actual_name,
                        symbol,
                        f"{actual_name}.{symbol}: dataclass kw_only expected {expected_kw_only!r}; "
                        f"actual {actual_kw_only!r}",
                    )
        try:
            actual_fields = list(dataclasses.fields(obj))
        except TypeError as exc:
            self._fail_symbol(
                actual_name,
                symbol,
                f"{actual_name}.{symbol}: dataclasses.fields failed: {type(exc).__name__}: {exc}",
            )
            return
        actual_map = {f.name: f for f in actual_fields}
        expected_fields = list(dc_record.get("fields", []))
        for spec in self._added_field_specs(module_short, symbol):
            expected_fields.append(spec)
        expected_names = [f["name"] for f in expected_fields]
        actual_names = [f.name for f in actual_fields]
        expected_set = set(expected_names)
        actual_set = set(actual_names)

        for field in expected_fields:
            name = field["name"]
            self.shape_ok.setdefault(("field", actual_name, symbol, name), True)
            if name not in actual_map:
                self._fail_field(
                    actual_name,
                    symbol,
                    name,
                    f"{actual_name}.{symbol}: dataclass field '{name}' expected present "
                    f"(order {len(expected_names)} list); actual missing "
                    f"(actual fields: {actual_names})",
                )
        for name in actual_names:
            if name not in expected_set:
                self._fail_symbol(
                    actual_name,
                    symbol,
                    f"{actual_name}.{symbol}: unexpected dataclass field '{name}'; "
                    f"expected fields {expected_names}; actual includes '{name}'",
                )
        expected_common = [n for n in expected_names if n in actual_set]
        actual_common = [n for n in actual_names if n in expected_set]
        if expected_common != actual_common and not (expected_set - actual_set):
            self._fail_symbol(
                actual_name,
                symbol,
                f"{actual_name}.{symbol}: dataclass field order expected {expected_names}; "
                f"actual {actual_names}",
            )

        for expected_field in expected_fields:
            name = expected_field["name"]
            actual_field = actual_map.get(name)
            if actual_field is None:
                continue
            key_prefix = f"{actual_name}.{symbol}.{name}"
            actual_kw_only = getattr(actual_field, "kw_only", False)
            expected_kw_only = bool(expected_field.get("kw_only", False))
            if bool(actual_kw_only) != expected_kw_only:
                self._fail_field(
                    actual_name,
                    symbol,
                    name,
                    f"{key_prefix}: dataclass field kw_only expected {expected_kw_only}; "
                    f"actual {bool(actual_kw_only)}",
                )
            actual_init = getattr(actual_field, "init", True)
            expected_init = bool(expected_field.get("init", True))
            if bool(actual_init) != expected_init:
                self._fail_field(
                    actual_name,
                    symbol,
                    name,
                    f"{key_prefix}: dataclass field init expected {expected_init}; "
                    f"actual {bool(actual_init)}",
                )
            actual_has_default = (
                actual_field.default is not dataclasses.MISSING
                or actual_field.default_factory is not dataclasses.MISSING
            )
            expected_required = bool(expected_field.get("required", False))
            actual_required = not actual_has_default
            if actual_required != expected_required:
                self._fail_field(
                    actual_name,
                    symbol,
                    name,
                    f"{key_prefix}: dataclass field required expected {expected_required}; "
                    f"actual {actual_required} (has_default={actual_has_default})",
                )
            override_literal = self.literal_overrides.get((module_short, symbol, name))
            override_call_time = name in self.call_time_defaults.get(
                (module_short, symbol), {}
            )
            ok, detail = compare_default(
                expected_field.get("default"),
                actual_has_default=actual_has_default,
                actual_default=(
                    _MISSING
                    if actual_field.default is dataclasses.MISSING
                    else actual_field.default
                ),
                actual_factory=(
                    _MISSING
                    if actual_field.default_factory is dataclasses.MISSING
                    else actual_field.default_factory
                ),
                is_dataclass_field=True,
                override_literal=override_literal,
                override_call_time=override_call_time,
                owner_is_dataclass=True,
                public_class_names=self.public_class_names,
            )
            if not ok:
                self._fail_field(
                    actual_name,
                    symbol,
                    name,
                    f"{key_prefix}: dataclass field default mismatch; {detail}",
                )

    def _check_member(
        self,
        actual_name: str,
        module_short: str,
        symbol: str,
        member_name: str,
        member: dict[str, Any],
        cls: Any,
        result: ModuleResult,
        is_expected_dataclass: bool,
    ) -> None:
        expected_kind = member.get("kind")
        prefix = f"{actual_name}.{symbol}"
        try:
            static_raw = inspect.getattr_static(cls, member_name)
            has_static = True
        except AttributeError:
            static_raw = _MISSING
            has_static = False

        if member.get("is_dataclass_field"):
            if not is_expected_dataclass:
                return
            field_present = False
            if dataclasses.is_dataclass(cls):
                field_present = member_name in {f.name for f in dataclasses.fields(cls)}
            if not field_present:
                self._fail_member(
                    actual_name,
                    symbol,
                    member_name,
                    f"{prefix}: member '{member_name}' expected attribute (dataclass "
                    f"field); actual missing",
                )
                return
            if has_static:
                raw_kind = self._classify_static_member(static_raw)
                if raw_kind != "attribute":
                    self._fail_member(
                        actual_name,
                        symbol,
                        member_name,
                        f"{prefix}: member '{member_name}' kind expected attribute "
                        f"(dataclass field); actual {raw_kind}",
                    )
                    return
            if self.shape_ok.get(("field", actual_name, symbol, member_name), True) is False:
                self._fail_member(actual_name, symbol, member_name)
            return

        if not has_static:
            if expected_kind == "attribute" and member.get("scope") == "instance":
                if self._instance_attr_declared(cls, member_name):
                    return
                self._fail_member(
                    actual_name,
                    symbol,
                    member_name,
                    f"{prefix}: member '{member_name}' expected present (kind=attribute, "
                    "scope=instance); actual missing",
                )
                return
            self._fail_member(
                actual_name,
                symbol,
                member_name,
                f"{prefix}: member '{member_name}' expected present "
                f"(kind={expected_kind}); actual missing",
            )
            return

        actual_kind = self._classify_static_member(static_raw)
        if actual_kind != expected_kind:
            self._fail_member(
                actual_name,
                symbol,
                member_name,
                f"{prefix}: member '{member_name}' kind expected {expected_kind}; "
                f"actual {actual_kind}",
            )
            return

        if expected_kind in ("method", "staticmethod", "classmethod"):
            self._check_callable_member(
                actual_name,
                symbol,
                member_name,
                member,
                static_raw,
                cls,
                prefix,
            )
            return
        if expected_kind == "property":
            self._check_property_member(
                actual_name, symbol, member_name, member, static_raw, prefix
            )
            return
        if expected_kind == "attribute":
            if member.get("enum_member"):
                if not isinstance(static_raw, enum.Enum):
                    self._fail_member(
                        actual_name,
                        symbol,
                        member_name,
                        f"{prefix}: enum member '{member_name}' expected enum.Enum member; "
                        f"actual {type(static_raw).__name__}",
                    )
                    return
                default = member.get("default")
                if isinstance(default, dict) and default.get("kind") == "literal":
                    expected_value, expected_type = decode_literal_dict(default)
                    actual_value = static_raw.value
                    if not literal_type_matches(actual_value, expected_type) or actual_value != expected_value:
                        self._fail_member(
                            actual_name,
                            symbol,
                            member_name,
                            f"{prefix}: enum member '{member_name}' value expected "
                            f"{expected_value!r} ({expected_type}); actual {actual_value!r} "
                            f"({type(actual_value).__name__})",
                        )
                return
            default = member.get("default")
            if (
                member.get("has_default")
                and isinstance(default, dict)
                and default.get("kind") == "literal"
            ):
                expected_value, expected_type = decode_literal_dict(default)
                if not literal_type_matches(static_raw, expected_type) or static_raw != expected_value:
                    self._fail_member(
                        actual_name,
                        symbol,
                        member_name,
                        f"{prefix}: attribute '{member_name}' default expected "
                        f"{expected_value!r} ({expected_type}); actual {static_raw!r} "
                        f"({type(static_raw).__name__})",
                    )
            return

    def _classify_static_member(self, raw: Any) -> str:
        if isinstance(raw, property):
            return "property"
        if isinstance(raw, staticmethod):
            return "staticmethod"
        if isinstance(raw, classmethod):
            return "classmethod"
        if inspect.isfunction(raw) or inspect.isroutine(raw):
            return "method"
        return "attribute"

    def _instance_attr_declared(self, cls: Any, name: str) -> bool:
        for base in cls.__mro__:
            for value in getattr(base, "__dict__", {}).values():
                functions: list[Any] = []
                if inspect.isfunction(value):
                    functions = [value]
                elif isinstance(value, (staticmethod, classmethod)):
                    functions = [value.__func__]
                elif isinstance(value, property):
                    functions = [
                        fn for fn in (value.fget, value.fset, value.fdel) if fn is not None
                    ]
                for function in functions:
                    code = getattr(function, "__code__", None)
                    if code is not None and name in code.co_names:
                        return True
        return False

    def _function_signature_for_member(
        self, raw: Any, expected_implicit: Optional[str]
    ) -> tuple[list[inspect.Parameter], bool, str]:
        if isinstance(raw, (staticmethod, classmethod)):
            function = raw.__func__
            drop = isinstance(raw, classmethod) and expected_implicit is not None
        elif inspect.isfunction(raw):
            function = raw
            drop = expected_implicit is not None
        else:
            return [], False, f"expected Python function descriptor; actual {raw!r}"
        try:
            params = list(inspect.signature(function).parameters.values())
        except (TypeError, ValueError) as exc:
            return [], False, f"signature not inspectable: {type(exc).__name__}: {exc}"
        if drop:
            if not params:
                return (
                    [],
                    False,
                    f"expected implicit '{expected_implicit}' parameter; actual signature has none",
                )
            params = params[1:]
        return params, drop, ""

    def _check_callable_member(
        self,
        actual_name: str,
        symbol: str,
        member_name: str,
        member: dict[str, Any],
        raw: Any,
        cls: Any,
        prefix: str,
    ) -> None:
        expected_implicit = member.get("implicit_parameter")
        params, _, error = self._function_signature_for_member(raw, expected_implicit)
        if error:
            self._fail_member(
                actual_name,
                symbol,
                member_name,
                f"{prefix}.{member_name}: callable member signature expected; actual {error}",
            )
            return
        self._compare_parameters(
            expected_params=member.get("parameters", []),
            actual_params=params,
            description=f"{prefix}.{member_name}",
            actual_module=actual_name,
            symbol=symbol,
            owner_is_dataclass=False,
            result=self._module_result(actual_name),
            fail_symbol_level=False,
            member_name=member_name,
        )

    def _check_property_member(
        self,
        actual_name: str,
        symbol: str,
        member_name: str,
        member: dict[str, Any],
        raw: Any,
        prefix: str,
    ) -> None:
        expected_implicit = member.get("implicit_parameter", "self")
        if raw.fget is None:
            self._fail_member(
                actual_name,
                symbol,
                member_name,
                f"{prefix}.{member_name}: property getter expected callable; actual missing",
            )
        else:
            try:
                getter_params = list(inspect.signature(raw.fget).parameters.values())
            except (TypeError, ValueError) as exc:
                self._fail_member(
                    actual_name,
                    symbol,
                    member_name,
                    f"{prefix}.{member_name}: property getter signature not inspectable: "
                    f"{type(exc).__name__}: {exc}",
                )
            else:
                if expected_implicit is not None:
                    if getter_params:
                        getter_params = getter_params[1:]
                    else:
                        self._fail_member(
                            actual_name,
                            symbol,
                            member_name,
                            f"{prefix}.{member_name}: property getter expected implicit "
                            "'self' parameter; actual signature has none",
                        )
                self._compare_parameters(
                    expected_params=member.get("parameters", []),
                    actual_params=getter_params,
                    description=f"{prefix}.{member_name}",
                    actual_module=actual_name,
                    symbol=symbol,
                    owner_is_dataclass=False,
                    result=self._module_result(actual_name),
                    fail_symbol_level=False,
                    member_name=member_name,
                )
        expected_setter = bool(member.get("has_setter"))
        actual_setter = raw.fset is not None
        if expected_setter != actual_setter:
            self._fail_member(
                actual_name,
                symbol,
                member_name,
                f"{prefix}.{member_name}: property setter presence expected "
                f"{expected_setter}; actual {actual_setter}",
            )
        elif expected_setter:
            assert raw.fset is not None
            try:
                setter_params = list(inspect.signature(raw.fset).parameters.values())
            except (TypeError, ValueError) as exc:
                self._fail_member(
                    actual_name,
                    symbol,
                    member_name,
                    f"{prefix}.{member_name}: property setter signature not inspectable: "
                    f"{type(exc).__name__}: {exc}",
                )
            else:
                if setter_params:
                    setter_params = setter_params[1:]
                else:
                    self._fail_member(
                        actual_name,
                        symbol,
                        member_name,
                        f"{prefix}.{member_name}: property setter expected implicit "
                        "'self' parameter; actual signature has none",
                    )
                self._compare_parameters(
                    expected_params=member.get("setter_parameters", []) or [],
                    actual_params=setter_params,
                    description=f"{prefix}.{member_name}.setter",
                    actual_module=actual_name,
                    symbol=symbol,
                    owner_is_dataclass=False,
                    result=self._module_result(actual_name),
                    fail_symbol_level=False,
                    member_name=member_name,
                )
        expected_deleter = bool(member.get("has_deleter"))
        actual_deleter = raw.fdel is not None
        if expected_deleter != actual_deleter:
            self._fail_member(
                actual_name,
                symbol,
                member_name,
                f"{prefix}.{member_name}: property deleter presence expected "
                f"{expected_deleter}; actual {actual_deleter}",
            )


    def _parameter_summary(self, param: Any) -> str:
        if isinstance(param, inspect.Parameter):
            name = param.name
            kind = param.kind.name
            has_default = param.default is not _EMPTY
            default_text = (
                _describe_default_value(param.default) if has_default else "<required>"
            )
            return f"name={name!r} kind={kind} default={default_text} implicit_self_included"
        return (
            f"name={param.get('name')!r} kind={param.get('kind')} "
            f"order={param.get('order')} required={param.get('required')} "
            f"default={(param.get('default') or {}).get('descriptor', '<required>')}"
        )

    def _compare_parameters(
        self,
        *,
        expected_params: list[dict[str, Any]],
        actual_params: list[inspect.Parameter],
        description: str,
        actual_module: str,
        symbol: str,
        owner_is_dataclass: bool,
        result: ModuleResult,
        fail_symbol_level: bool,
        member_name: Optional[str] = None,
    ) -> bool:
        ok = True

        def record(message: str) -> None:
            nonlocal ok
            ok = False
            result.failures.append(message)
            if fail_symbol_level:
                self.shape_ok[("symbol", actual_module, symbol)] = False
            if member_name is not None:
                self.shape_ok[("member", actual_module, symbol, member_name)] = False
                self.shape_ok[("symbol", actual_module, symbol)] = False

        expected_names = [p.get("name") for p in expected_params]
        actual_names = [p.name for p in actual_params]
        if len(expected_params) != len(actual_params):
            missing = [name for name in expected_names if name not in actual_names]
            unexpected = [name for name in actual_names if name not in expected_names]
            record(
                f"{description}: parameter list mismatch; expected {expected_names} "
                f"(len={len(expected_params)}) actual {actual_names} "
                f"(len={len(actual_params)}); missing={missing} unexpected={unexpected}"
            )

        module_short = actual_module.split(".", 1)[1] if "." in actual_module else actual_module
        max_len = max(len(expected_params), len(actual_params))
        for index in range(max_len):
            if index >= len(expected_params):
                actual_param = actual_params[index]
                record(
                    f"{description}: unexpected parameter #{index}; expected none at this "
                    f"position (expected names {expected_names}); actual "
                    f"{self._parameter_summary(actual_param)}"
                )
                continue
            expected_param = expected_params[index]
            if index >= len(actual_params):
                record(
                    f"{description}: missing parameter #{index}; expected "
                    f"{self._parameter_summary(expected_param)}; actual missing (actual "
                    f"names {actual_names})"
                )
                continue
            actual_param = actual_params[index]
            expected_name = expected_param.get("name")
            if actual_param.name != expected_name:
                record(
                    f"{description}: parameter #{index} name expected '{expected_name}' "
                    f"actual '{actual_param.name}' (expected {self._parameter_summary(expected_param)}; "
                    f"actual {self._parameter_summary(actual_param)})"
                )
            expected_kind = expected_param.get("kind")
            actual_kind = actual_param.kind.name
            if actual_kind != expected_kind:
                record(
                    f"{description}: parameter '{expected_name}' kind expected {expected_kind}; "
                    f"actual {actual_kind}"
                )
            if actual_param.name == expected_name:
                override_literal = self.literal_overrides.get(
                    (module_short, symbol, str(expected_name))
                )
                override_call_time = str(expected_name) in self.call_time_defaults.get(
                    (module_short, symbol), {}
                )
                actual_has_default = actual_param.default is not _EMPTY
                ok_default, detail = compare_default(
                    expected_param.get("default"),
                    actual_has_default=actual_has_default,
                    actual_default=actual_param.default,
                    actual_factory=_MISSING,
                    is_dataclass_field=False,
                    override_literal=override_literal,
                    override_call_time=override_call_time,
                    owner_is_dataclass=owner_is_dataclass,
                    public_class_names=self.public_class_names,
                )
                if not ok_default:
                    record(
                        f"{description}: parameter '{expected_name}' default mismatch; {detail}"
                    )
        return ok


    def _run_override_probes(self) -> None:
        for rule in APPROVED_OVERRIDES:
            kind = rule.get("kind")
            if kind not in ("behavior_probe", "documented_difference"):
                continue
            rule_id = rule.get("id")
            probe_name = rule.get("probe")
            plan_ref = rule.get("plan_ref")
            probe = OVERRIDE_PROBES.get(str(probe_name))
            status = "PASS"
            if probe is None:
                status = "FAIL"
                self.global_failures.append(
                    f"override '{rule_id}' (plan_ref={plan_ref}) probe '{probe_name}' failed: "
                    f"expected named override probe in {sorted(OVERRIDE_PROBES)}; "
                    f"actual unknown probe"
                )
            else:
                try:
                    probe(self)
                except Exception as exc:  # noqa: BLE001
                    status = "FAIL"
                    self.global_failures.append(
                        f"override '{rule_id}' (plan_ref={plan_ref}) probe '{probe_name}' "
                        f"failed: {exc}"
                    )
                else:
                    if kind == "documented_difference":
                        actual_module = f"curobo_py.{rule.get('module_short')}"
                        result = self.module_results.get(actual_module)
                        if result is not None and rule.get("note"):
                            result.notes.append(f"documented difference: {rule['note']}")
            self.override_probe_status[str(rule_id)] = status


    def _check_legacy_exports(self) -> None:
        pkg = self.imported_modules.get("curobo_py")
        if pkg is None:
            self.legacy_ok = False
            self.legacy_detail = (
                "curobo_py import failed; actual "
                + self.import_errors.get("curobo_py", "not imported")
            )
            self.global_failures.append(
                "top-level legacy exports: FAIL; expected allowlist "
                f"{sorted(ALLOWED_LEGACY_EXPORTS)}; actual {self.legacy_detail}"
            )
            return
        expected = set(ALLOWED_LEGACY_EXPORTS)
        actual_exported: set[str] = set()
        for name in dir(pkg):
            if name == "__version__":
                actual_exported.add(name)
                continue
            if name.startswith("_"):
                continue
            value = getattr(pkg, name)
            if isinstance(value, types.ModuleType) and getattr(value, "__name__", "").startswith(
                "curobo_py."
            ):
                continue
            actual_exported.add(name)
        missing = sorted(expected - actual_exported)
        extra = sorted(actual_exported - expected)
        if missing or extra:
            self.legacy_ok = False
            message = (
                "curobo_py: legacy top-level exports mismatch; expected allowlist "
                f"{sorted(expected)}; actual extra {extra} missing {missing}"
            )
            self.global_failures.append(message)
        pkg_all = getattr(pkg, "__all__", _MISSING)
        if pkg_all is not _MISSING:
            if not isinstance(pkg_all, (list, tuple)) or any(
                not isinstance(item, str) for item in pkg_all
            ):
                self.legacy_ok = False
                self.global_failures.append(
                    "curobo_py.__all__: legacy export allowlist expected list of strings; "
                    f"actual {pkg_all!r}"
                )
            else:
                all_set = set(pkg_all)
                all_missing = sorted(expected - all_set)
                all_extra = sorted(all_set - expected)
                if all_missing or all_extra:
                    self.legacy_ok = False
                    self.global_failures.append(
                        "curobo_py.__all__: legacy export allowlist expected "
                        f"{sorted(expected)}; actual extra {all_extra} missing {all_missing}"
                    )
        for name in sorted(LEGACY_CLASS_EXPORTS & actual_exported):
            value = getattr(pkg, name)
            if not inspect.isclass(value):
                self.legacy_ok = False
                self.global_failures.append(
                    f"curobo_py.{name}: legacy top-level export expected class; "
                    f"actual {type(value).__name__}"
                )
        if "version" in actual_exported:
            version_obj = getattr(pkg, "version")
            if not callable(version_obj) or inspect.isclass(version_obj):
                self.legacy_ok = False
                self.global_failures.append(
                    "curobo_py.version: legacy top-level export expected callable function; "
                    f"actual {type(version_obj).__name__}"
                )
            else:
                try:
                    sig = inspect.signature(version_obj)
                    required = [
                        p.name
                        for p in sig.parameters.values()
                        if p.default is _EMPTY
                        and p.kind
                        in (
                            inspect.Parameter.POSITIONAL_ONLY,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                            inspect.Parameter.KEYWORD_ONLY,
                        )
                    ]
                    if required:
                        self.legacy_ok = False
                        self.global_failures.append(
                            f"curobo_py.version: legacy version() signature expected no "
                            f"required parameters; actual required {required}"
                        )
                except (TypeError, ValueError):
                    pass


    def _run_torch_probe(self) -> None:
        module_names = ["curobo_py"] + [u for u in self.units]
        code = _TORCH_PROBE_TEMPLATE.replace("__MODULES__", repr(module_names))
        env = os.environ.copy()
        if self.fake_root is not None:
            env["CUROBO_API_CONTRACT_FAKE_ROOT"] = str(self.fake_root)
        else:
            env.pop("CUROBO_API_CONTRACT_FAKE_ROOT", None)
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                env=env,
                timeout=300,
            )
        except Exception as exc:  # noqa: BLE001
            self.torch_probe_ok = False
            self.torch_probe_detail = f"probe execution failed: {type(exc).__name__}: {exc}"
        else:
            combined = (proc.stdout + proc.stderr).strip()
            self.torch_probe_ok = (
                proc.returncode == 0 and "TORCH_BLOCK_PROBE_OK" in proc.stdout
            )
            flattened = " | ".join(
                line.strip() for line in combined.splitlines() if line.strip()
            )
            self.torch_probe_detail = (
                flattened if len(flattened) <= 1600 else "..." + flattened[-1600:]
            )
        if not self.torch_probe_ok:
            self.global_failures.append(
                "torch-blocking import probe: FAIL; expected all public modules import "
                f"without torch and 'torch' absent from sys.modules; actual {self.torch_probe_detail}"
            )


    def _target_shape_ok(self, entry: RegistryEntry) -> tuple[bool, str]:
        if entry.target_key is None:
            return False, "target key could not be resolved"
        kind = entry.target_key[0]
        if kind == "symbol":
            ok = self.shape_ok.get(entry.target_key, False)
            return bool(ok), (
                "symbol shape matched T1"
                if ok
                else "symbol shape did not match T1 or was not checked"
            )
        if kind == "member":
            key = entry.target_key
            symbol_key = ("symbol", key[1], key[2])
            member_ok = self.shape_ok.get(("member", key[1], key[2], key[3]), False)
            symbol_ok = self.shape_ok.get(symbol_key, False)
            ok = bool(member_ok) and bool(symbol_ok)
            return ok, (
                "member shape matched T1"
                if ok
                else "member shape did not match T1 or was not checked"
            )
        if kind == "field":
            key = entry.target_key
            field_ok = self.shape_ok.get(("field", key[1], key[2], key[3]), False)
            member_ok = self.shape_ok.get(("member", key[1], key[2], key[3]), True)
            symbol_ok = self.shape_ok.get(("symbol", key[1], key[2]), False)
            ok = bool(field_ok) and bool(member_ok) and bool(symbol_ok)
            return ok, (
                "config field shape matched T1"
                if ok
                else "config field shape did not match T1 or was not checked"
            )
        return False, f"unknown target key kind {kind!r}"

    def _evaluate_registry_entries(self) -> None:
        for entry in self.registry_entries:
            if not entry.valid:
                continue
            prefix = f"registry: entry '{entry.entry_id}' target '{entry.target_desc}'"
            if entry.actual_module is None or entry.symbol is None or entry.probe is None:
                entry.valid = False
                message = f"{prefix}: entry is incomplete; expected valid module/symbol/probe; actual missing"
                self._registry_failure(message, entry.actual_module)
                continue
            module_obj = self.imported_modules.get(entry.actual_module)
            if module_obj is None:
                entry.valid = False
                self._registry_failure(
                    f"{prefix}: probe '{entry.probe}' not run: target module missing in "
                    f"curobo_py; expected present; actual import failed "
                    f"({self.import_errors.get(entry.actual_module, 'not imported')})",
                    entry.actual_module,
                )
                continue
            if not hasattr(module_obj, entry.symbol):
                entry.valid = False
                self._registry_failure(
                    f"{prefix}: probe '{entry.probe}' not run: target symbol missing in "
                    "curobo_py; expected present; actual missing",
                    entry.actual_module,
                )
                continue
            symbol_obj = getattr(module_obj, entry.symbol)
            if entry.member is not None:
                if not hasattr(symbol_obj, entry.member):
                    entry.valid = False
                    self._registry_failure(
                        f"{prefix}: probe '{entry.probe}' not run: target member missing "
                        "in curobo_py; expected present; actual missing",
                        entry.actual_module,
                    )
                    continue
            shape_ok, shape_detail = self._target_shape_ok(entry)
            if not shape_ok:
                entry.valid = False
                self._registry_failure(
                    f"{prefix}: unsupported entry rejected because target shape does not "
                    f"match T1; expected matching shape; actual {shape_detail}",
                    entry.actual_module,
                )
                continue
            probe = PROBE_DEFINITIONS.get(entry.probe)
            if probe is None:
                entry.valid = False
                self._registry_failure(
                    f"{prefix}: unknown probe id {entry.probe!r}; expected one of "
                    f"{sorted(PROBE_DEFINITIONS)}; actual {entry.probe!r}",
                    entry.actual_module,
                )
                continue
            expected_error = entry.expected_error
            if expected_error not in EXCEPTION_TYPES:
                entry.valid = False
                self._registry_failure(
                    f"{prefix}: unknown expected_error {expected_error!r}; expected one of "
                    f"{sorted(EXCEPTION_TYPES)}; actual {expected_error!r}",
                    entry.actual_module,
                )
                continue
            expected_exc_cls = EXCEPTION_TYPES[expected_error]
            context = ProbeContext(
                entry=entry.raw,
                module_name=entry.actual_module,
                module_obj=module_obj,
                symbol_obj=symbol_obj,
                symbol_name=entry.symbol,
                member_name=entry.member,
                field_name=entry.field,
            )
            try:
                probe(context)
            except ProbeSetupError as exc:
                entry.valid = False
                self._registry_failure(
                    f"{prefix}: probe '{entry.probe}' setup error; expected valid probe "
                    f"input; actual {exc}",
                    entry.actual_module,
                )
            except Exception as exc:  # noqa: BLE001
                if isinstance(exc, expected_exc_cls):
                    entry.valid = True
                    entry.accepted = True
                    entry.accepted_detail = (
                        f"target={entry.target_desc} category={entry.category} "
                        f"probe={entry.probe} error={expected_error} "
                        f"plan_ref={entry.raw.get('plan_ref')}"
                    )
                else:
                    entry.valid = False
                    self._registry_failure(
                        f"{prefix}: probe '{entry.probe}' expected {expected_error}; "
                        f"actual {type(exc).__name__}: {exc}",
                        entry.actual_module,
                    )
            else:
                entry.valid = False
                self._registry_failure(
                    f"{prefix}: probe '{entry.probe}' expected {expected_error}; "
                    "actual returned without raising (declared unsupported target did not "
                    "reject)",
                    entry.actual_module,
                )


    def _compute_coverage(self) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        per_module: dict[str, dict[str, Any]] = {}
        totals = {
            "symbols_expected": 0,
            "symbols_bound": 0,
            "symbols_unsupported": 0,
            "members_expected": 0,
            "members_bound": 0,
            "members_unsupported": 0,
            "modules_passed": 0,
            "modules_total": 0,
            "content_passed": 0,
            "content_total": 0,
            "content_helpers_expected": 0,
            "content_helpers_bound": 0,
            "content_helpers_unsupported": 0,
            "unsupported_category_counts": {cat: 0 for cat in CATEGORY_ORDER},
            "accepted_entries": [],
        }
        for actual_name, unit in self.units.items():
            result = self.module_results[actual_name]
            expected_symbols = len(unit["all"])
            symbol_unsupported_entries = [
                e
                for e in self.registry_entries
                if e.accepted
                and e.actual_module == actual_name
                and e.member is None
                and e.field is None
            ]
            member_unsupported_entries = [
                e
                for e in self.registry_entries
                if e.accepted
                and e.actual_module == actual_name
                and (e.member is not None or e.field is not None)
            ]
            unsupported_symbol_names = {e.symbol for e in symbol_unsupported_entries}
            explicit_member_keys = {
                (e.symbol, e.member if e.member is not None else e.field)
                for e in member_unsupported_entries
            }
            expected_members = 0
            bound_members = 0
            unsupported_members = 0
            for public_name, record in unit["symbols"].items():
                if record.get("kind") != "class":
                    continue
                members = list((record.get("members") or {}).keys())
                expected_members += len(members)
                if public_name in unsupported_symbol_names:
                    unsupported_members += len(members)
                else:
                    for member_name in members:
                        if (public_name, member_name) in explicit_member_keys:
                            unsupported_members += 1
                        elif self.shape_ok.get(
                            ("member", actual_name, public_name, member_name), False
                        ):
                            bound_members += 1
            bound_symbols = sum(
                1
                for public_name in unit["all"]
                if public_name not in unsupported_symbol_names
                and self.shape_ok.get(("symbol", actual_name, public_name), False)
            )
            category_counts: dict[str, int] = {}
            for e in symbol_unsupported_entries + member_unsupported_entries:
                category = e.category or "UNKNOWN"
                category_counts[category] = category_counts.get(category, 0) + 1
                totals["unsupported_category_counts"][category] = (
                    totals["unsupported_category_counts"].get(category, 0) + 1
                )
                totals["accepted_entries"].append(e)
            passed = result.imported and not result.failures
            per_module[actual_name] = {
                "result": result,
                "expected_symbols": expected_symbols,
                "bound_symbols": bound_symbols,
                "unsupported_symbols": len(unsupported_symbol_names),
                "expected_members": expected_members,
                "bound_members": bound_members,
                "unsupported_members": unsupported_members,
                "symbol_unsupported_entries": symbol_unsupported_entries,
                "member_unsupported_entries": member_unsupported_entries,
                "category_counts": category_counts,
                "passed": passed,
            }
            if result.content:
                totals["content_helpers_expected"] += expected_symbols
                totals["content_helpers_bound"] += bound_symbols
                totals["content_helpers_unsupported"] += len(unsupported_symbol_names)
            else:
                totals["symbols_expected"] += expected_symbols
                totals["symbols_bound"] += bound_symbols
                totals["symbols_unsupported"] += len(unsupported_symbol_names)
                totals["members_expected"] += expected_members
                totals["members_bound"] += bound_members
                totals["members_unsupported"] += unsupported_members
            totals["modules_total"] += 1
            if result.content:
                totals["content_total"] += 1
                if passed:
                    totals["content_passed"] += 1
            elif passed:
                totals["modules_passed"] += 1
        totals["modules_total"] -= totals["content_total"]
        return per_module, totals

    def _render_report(self) -> tuple[str, int]:
        lines: list[str] = []
        lines.append("api_contract: curobo_py API contract harness (T1 surface comparison)")
        lines.append(
            "surface: "
            f"{self.surface_path} modules={len(self.surface.get('modules', {}))} "
            f"symbols={self.surface.get('total_all_symbols')} "
            f"members={self.surface.get('total_member_count')} "
            f"content_helpers={self.surface.get('content', {}).get('symbol_count')}"
        )
        entry_count = len(self.registry.get("unsupported", [])) if isinstance(self.registry, dict) else 0
        accepted_count = sum(1 for e in self.registry_entries if e.accepted)
        lines.append(
            f"registry: {self.registry_path} entries={entry_count} accepted={accepted_count}"
        )
        mode = f"fake-root({self.fake_root})" if self.fake_root is not None else "live"
        lines.append(f"mode: {mode}")

        override_ids = [str(r.get("id")) for r in APPROVED_OVERRIDES]
        lines.append(
            f"override_table: entries={len(APPROVED_OVERRIDES)} ids={override_ids}"
        )
        for rule in APPROVED_OVERRIDES:
            rule_id = rule.get("id")
            kind = rule.get("kind")
            plan_ref = rule.get("plan_ref")
            if kind in ("behavior_probe", "documented_difference"):
                status = self.override_probe_status.get(str(rule_id), "FAIL")
                lines.append(
                    f"OVERRIDE {status} id={rule_id} kind={kind} probe={rule.get('probe')} "
                    f"plan_ref={plan_ref}"
                )
            else:
                lines.append(
                    f"OVERRIDE APPLIED id={rule_id} kind={kind} plan_ref={plan_ref}"
                )

        lines.append(
            "torch-blocking import probe: "
            + (
                "PASS (TORCH_BLOCK_PROBE_OK)"
                if self.torch_probe_ok
                else f"FAIL ({self.torch_probe_detail})"
            )
        )
        lines.append(
            "top-level legacy exports: "
            + (
                f"PASS allowlist={sorted(ALLOWED_LEGACY_EXPORTS)}"
                if self.legacy_ok
                else "FAIL"
            )
        )

        per_module, totals = self._compute_coverage()
        for actual_name, info in per_module.items():
            result: ModuleResult = info["result"]
            status = "PASS" if info["passed"] else "FAIL"
            if result.content:
                lines.append(
                    f"{status} {actual_name} helpers={info['expected_symbols']} "
                    f"bound={info['bound_symbols']} unsupported={info['unsupported_symbols']} "
                    f"failures={len(result.failures)}"
                )
            else:
                categories_text = (
                    ",".join(
                        f"{cat}={count}"
                        for cat, count in sorted(info["category_counts"].items())
                    )
                    if info["category_counts"]
                    else "none"
                )
                lines.append(
                    f"{status} {actual_name} "
                    f"symbols={info['bound_symbols'] + info['unsupported_symbols']}/{info['expected_symbols']} "
                    f"bound_symbols={info['bound_symbols']} unsupported_symbols={info['unsupported_symbols']} "
                    f"members={info['bound_members'] + info['unsupported_members']}/{info['expected_members']} "
                    f"bound_members={info['bound_members']} "
                    f"unsupported_members={info['unsupported_members']} "
                    f"unsupported_by_category={categories_text} failures={len(result.failures)}"
                )
            for failure in result.failures:
                lines.append(f"    FAIL {failure}")
            for note in result.notes:
                lines.append(f"    NOTE {note}")

        for entry in totals["accepted_entries"]:
            lines.append(
                "UNSUPPORTED_ACCEPTED "
                f"target={entry.target_desc} member={entry.member} field={entry.field} "
                f"category={entry.category} probe={entry.probe} "
                f"expected_error={entry.expected_error} plan_ref={entry.raw.get('plan_ref')}"
            )

        if self.global_failures:
            lines.append(f"GLOBAL FAILURES: {len(self.global_failures)}")
            for failure in self.global_failures:
                lines.append(f"    FAIL {failure}")
        else:
            lines.append("GLOBAL FAILURES: 0")

        category_totals_text = (
            ",".join(
                f"{cat}={count}"
                for cat, count in sorted(totals["unsupported_category_counts"].items())
                if count
            )
            or "none"
        )
        total_failures = (
            sum(len(info["result"].failures) for info in per_module.values())
            + len(self.global_failures)
        )
        lines.append(
            "COVERAGE_TOTAL "
            f"modules_passed={totals['modules_passed']}/{totals['modules_total']} "
            f"content_passed={totals['content_passed']}/{totals['content_total']} "
            f"symbols_expected={totals['symbols_expected']} "
            f"symbols_bound={totals['symbols_bound']} "
            f"symbols_unsupported={totals['symbols_unsupported']} "
            f"content_helpers_expected={totals['content_helpers_expected']} "
            f"content_helpers_bound={totals['content_helpers_bound']} "
            f"content_helpers_unsupported={totals['content_helpers_unsupported']} "
            f"members_expected={totals['members_expected']} "
            f"members_bound={totals['members_bound']} "
            f"members_unsupported={totals['members_unsupported']} "
            f"unsupported_by_category={category_totals_text} "
            f"failures={total_failures}"
        )
        exit_code = 0 if total_failures == 0 else 1
        lines.append(f"RESULT: {'PASS' if exit_code == 0 else 'FAIL'} exit={exit_code}")
        return "\n".join(lines), exit_code

    def run(self) -> tuple[str, int]:
        self._validate_surface()
        self._validate_overrides()
        self._validate_registry()
        self._import_modules()
        self._check_all_modules()
        self._run_override_probes()
        self._check_legacy_exports()
        self._run_torch_probe()
        self._evaluate_registry_entries()
        return self._render_report()




CONTENT_HELPER_BODIES: dict[str, str] = {
    "get_content_root": 'return "/fake/content"',
    "get_assets_path": 'return "/fake/assets"',
    "get_configs_path": 'return "/fake/content/configs"',
    "get_robot_configs_path": 'return "/fake/content/configs/robot"',
    "get_task_configs_path": 'return "/fake/content/configs/task"',
    "get_scene_configs_path": 'return "/fake/content/configs/scene"',
    "list_available_robots": 'return ["franka"]',
}


def _render_parameter_tokens(params: list[dict[str, Any]], default_expr_fn: Callable[[dict[str, Any]], str]) -> list[str]:
    tokens: list[str] = []
    saw_var_positional = False
    keyword_marker_added = False
    posonly_total = sum(1 for p in params if p.get("kind") == "POSITIONAL_ONLY")
    posonly_seen = 0
    for param in params:
        kind = param.get("kind")
        if kind == "KEYWORD_ONLY" and not saw_var_positional and not keyword_marker_added:
            tokens.append("*")
            keyword_marker_added = True
        if kind == "VAR_POSITIONAL":
            saw_var_positional = True
            tokens.append("*" + str(param.get("name")))
        elif kind == "VAR_KEYWORD":
            tokens.append("**" + str(param.get("name")))
        else:
            text = str(param.get("name"))
            if param.get("has_default"):
                text += "=" + default_expr_fn(param)
            tokens.append(text)
        if kind == "POSITIONAL_ONLY":
            posonly_seen += 1
            if posonly_seen == posonly_total:
                tokens.append("/")
    return tokens


def _render_full_params(
    implicit: Optional[str],
    params: list[dict[str, Any]],
    default_expr_fn: Callable[[dict[str, Any]], str],
) -> str:
    tokens = _render_parameter_tokens(params, default_expr_fn)
    if implicit:
        tokens = [implicit] + tokens
    return ", ".join(tokens)


class FakePackageBuilder:

    def __init__(
        self, surface: dict[str, Any], mutations: Optional[dict[str, Any]] = None
    ) -> None:
        self.surface = surface
        self.mutations = mutations or {}
        self.literal_overrides = {
            key: decode_literal_dict(literal)[0]
            for key, literal in _override_literal_map().items()
        }
        self.added_fields = _override_added_fields()
        self.call_time_helpers = _override_call_time_map()
        self.value_overrides: dict[tuple[str, str, str], Any] = {}
        default_value = self.mutations.get("default_value")
        if isinstance(default_value, dict):
            key = (
                str(default_value.get("module")),
                str(default_value.get("symbol")),
                str(default_value.get("field")),
            )
            self.value_overrides[key] = default_value.get("value")
        self.public_class_modules = self._public_class_modules()
        self.raise_on_symbol = self.mutations.get("raise_on_symbol")
        self.raise_on_member = self.mutations.get("raise_on_member")
        self.raise_on_field = self.mutations.get("raise_on_field")

    def _public_class_modules(self) -> dict[str, str]:
        modules: dict[str, str] = {}
        ambiguous: set[str] = set()
        for record in self.surface.get("symbols", {}).values():
            if not isinstance(record, dict) or record.get("kind") != "class":
                continue
            name = record.get("public_name")
            module = record.get("module")
            if not isinstance(name, str) or not isinstance(module, str):
                continue
            short = module.split(".", 1)[1]
            if name in modules and modules[name] != short:
                ambiguous.add(name)
            else:
                modules[name] = short
        return {name: mod for name, mod in modules.items() if name not in ambiguous}

    def build(self, root: Path) -> None:
        root = Path(root)
        pkg = root / "curobo_py"
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "content").mkdir(parents=True, exist_ok=True)
        (pkg / "content" / "__init__.py").write_text(
            self._render_content_module(), encoding="utf-8"
        )
        for mod_key, meta in self.surface.get("modules", {}).items():
            short = mod_key.split(".", 1)[1]
            (pkg / f"{short}.py").write_text(
                self._render_module(short, mod_key, meta), encoding="utf-8"
            )
        (pkg / "__init__.py").write_text(self._render_top_level(), encoding="utf-8")
        dist_info = root / f"curobo_py-{FAKE_WHEEL_VERSION}.dist-info"
        dist_info.mkdir(parents=True, exist_ok=True)
        (dist_info / "METADATA").write_text(
            "Metadata-Version: 2.1\n"
            f"Name: {WHEEL_DISTRIBUTION_NAME}\n"
            f"Version: {FAKE_WHEEL_VERSION}\n",
            encoding="utf-8",
        )


    def _render_content_module(self) -> str:
        content = self.surface.get("content", {})
        all_names = list(content.get("all", []))
        lines = [
            "# generated fake curobo_py.content module",
            "import itertools as _itertools",
            "import pathlib as _pathlib",
            f"__all__ = {all_names!r}",
            "",
        ]
        for qname, record in content.get("symbols", {}).items():
            name = qname.rsplit(".", 1)[-1]
            params = record.get("parameters", [])
            tokens = _render_parameter_tokens(
                params, lambda p: literal_expr(p["default"]) if p.get("default", {}).get("kind") == "literal" else "None"
            )
            body = CONTENT_HELPER_BODIES.get(name)
            if body is None and name == "get_robot_path" and params:
                body = f'return "/fake/content/configs/robot/" + str({params[0]["name"]})'
            if body is None:
                body = "return None"
            lines.append(f"def {name}({', '.join(tokens)}):")
            lines.append(f"    {body}")
            lines.append("")
        return "\n".join(lines) + "\n"

    def _render_top_level(self) -> str:
        version = self.mutations.get("version_value", FAKE_WHEEL_VERSION)
        lines = [
            "# generated fake curobo_py top-level module",
            f"__all__ = {sorted(ALLOWED_LEGACY_EXPORTS)!r}",
            f"__version__ = {version!r}",
            "",
        ]
        for name in sorted(LEGACY_CLASS_EXPORTS):
            lines.append(f"class {name}:")
            lines.append("    pass")
            lines.append("")
        lines.append("def version():")
        lines.append(f"    return {version!r}")
        lines.append("")
        if self.mutations.get("extra_legacy_export"):
            lines.append("extra_legacy_export = object()")
        return "\n".join(lines) + "\n"


    def _factory_expr(self, module_short: str, factory_name: str) -> str:
        if factory_name in ("dict", "list"):
            return factory_name
        if factory_name == "<lambda>":
            return "lambda: None"
        if factory_name in self.public_class_modules:
            target_module = self.public_class_modules[factory_name]
            if target_module == module_short:
                return factory_name
            return f"_imported_{factory_name}"
        return "lambda: None"

    def _literal_expr_for_value(self, value: Any) -> str:
        return repr(value)

    def _default_expr_for_param(
        self, module_short: str, symbol: str, param: dict[str, Any]
    ) -> str:
        key = (module_short, symbol, str(param.get("name")))
        if key in self.value_overrides:
            return "None"  # explicit default_value mutation is only for dataclass fields in tests
        desc = param.get("default")
        if isinstance(desc, dict) and desc.get("kind") == "literal":
            return literal_expr(desc)
        return "None"

    def _render_module(
        self, short: str, mod_key: str, meta: dict[str, Any]
    ) -> str:
        all_names = list(meta.get("all", []))
        records = self.surface.get("symbols", {})
        lines: list[str] = []
        if self.mutations.get("torch_import_module") == short:
            lines.append("import torch")
        lines.extend(
            [
                "# generated fake curobo_py module",
                "import enum as _enum",
                "import typing as _typing",
                "from dataclasses import dataclass as _dataclass, field as _field, InitVar as _InitVar, replace as _replace",
            ]
        )
        factory_imports: dict[str, str] = {}
        has_contentpath = False
        for name in all_names:
            qname = f"{mod_key}.{name}"
            record = records.get(qname)
            if not isinstance(record, dict):
                continue
            if name == "ContentPath" and record.get("kind") == "class":
                has_contentpath = True
            if record.get("kind") == "class" and record.get("is_dataclass"):
                for f in (record.get("dataclass") or {}).get("fields", []):
                    desc = f.get("default")
                    if isinstance(desc, dict) and desc.get("kind") == "factory":
                        fname = desc.get("name")
                        if fname in self.public_class_modules:
                            tmod = self.public_class_modules[fname]
                            if tmod != short:
                                factory_imports[fname] = tmod
        for fname, tmod in sorted(factory_imports.items()):
            lines.append(f"from .{tmod} import {fname} as _imported_{fname}")
        if has_contentpath and short == "types":
            lines.append("from . import content as _fake_content")
        lines.append("")
        lines.append(f"__all__ = {all_names!r}")
        lines.append("")
        for name in all_names:
            qname = f"{mod_key}.{name}"
            record = records.get(qname)
            if not isinstance(record, dict):
                continue
            kind = record.get("kind")
            if kind == "class":
                lines.extend(self._render_class(short, name, record))
            elif kind in ("function", "factory_function"):
                lines.extend(self._render_function(short, name, record))
            elif kind == "constant":
                lines.extend(self._render_constant(name, record))
            lines.append("")
        return "\n".join(lines) + "\n"

    def _render_constant(self, name: str, record: dict[str, Any]) -> list[str]:
        desc = record.get("value")
        if isinstance(desc, dict) and desc.get("kind") == "literal":
            expr = literal_expr(desc)
        else:
            expr = "None"
        return [f"{name} = {expr}"]

    def _function_body_for_symbol(
        self, short: str, symbol: str, default_body: str
    ) -> str:
        hook = self.raise_on_symbol
        if (
            isinstance(hook, dict)
            and hook.get("module") == short
            and hook.get("symbol") == symbol
        ):
            error = str(hook.get("error", "NotImplementedError"))
            message = str(hook.get("message", f"{symbol} unsupported"))
            return f"raise {error}({message!r})"
        return default_body

    def _render_function(
        self, short: str, name: str, record: dict[str, Any]
    ) -> list[str]:
        params = record.get("parameters", [])
        tokens = _render_parameter_tokens(
            params,
            lambda p, _short=short, _name=name: self._default_expr_for_param(
                _short, _name, p
            ),
        )
        body = self._function_body_for_symbol(short, name, "return None")
        return [f"def {name}({', '.join(tokens)}):", f"    {body}"]

    def _render_class(
        self, short: str, name: str, record: dict[str, Any]
    ) -> list[str]:
        if record.get("is_enum"):
            return self._render_enum(name, record)
        if record.get("is_dataclass"):
            return self._render_dataclass(short, name, record)
        return self._render_explicit_class(short, name, record)

    def _render_enum(self, name: str, record: dict[str, Any]) -> list[str]:
        bases = record.get("bases") or []
        base_name = "_enum.Enum"
        for base in bases:
            base_text = str(base.get("name", "")) if isinstance(base, dict) else str(base)
            if "IntEnum" in base_text:
                base_name = "_enum.IntEnum"
                break
        lines = [f"class {name}({base_name}):"]
        members = record.get("members", {}) or {}
        emitted = False
        for member_name, member in members.items():
            if not member.get("enum_member"):
                continue
            desc = member.get("default")
            expr = literal_expr(desc) if isinstance(desc, dict) and desc.get("kind") == "literal" else "None"
            lines.append(f"    {member_name} = {expr}")
            emitted = True
        if not emitted:
            lines.append("    pass")
        return lines

    def _dataclass_field_expr(
        self,
        short: str,
        symbol: str,
        field_record: dict[str, Any],
        *,
        is_initvar: bool,
    ) -> Optional[str]:
        name = str(field_record.get("name"))
        has_default = bool(field_record.get("has_default"))
        desc = field_record.get("default")
        kw_only = bool(field_record.get("kw_only", False))
        init = bool(field_record.get("init", True))
        key = (short, symbol, name)

        def wrap_plain(expr: str) -> str:
            if kw_only or not init:
                args = [f"default={expr}"]
                if kw_only:
                    args.append("kw_only=True")
                if not init:
                    args.append("init=False")
                return "_field(" + ", ".join(args) + ")"
            return expr

        if not has_default:
            if kw_only or not init:
                args = []
                if kw_only:
                    args.append("kw_only=True")
                if not init:
                    args.append("init=False")
                return "_field(" + ", ".join(args) + ")"
            return None
        if key in self.value_overrides:
            return wrap_plain(self._literal_expr_for_value(self.value_overrides[key]))
        if not is_initvar and key in self.literal_overrides:
            return wrap_plain(self._literal_expr_for_value(self.literal_overrides[key]))
        if isinstance(desc, dict) and desc.get("kind") == "literal":
            return wrap_plain(literal_expr(desc))
        if isinstance(desc, dict) and desc.get("kind") == "factory":
            factory_expr = self._factory_expr(short, str(desc.get("name")))
            args = [f"default_factory={factory_expr}"]
            if kw_only:
                args.append("kw_only=True")
            if not init:
                args.append("init=False")
            return "_field(" + ", ".join(args) + ")"
        helpers = self.call_time_helpers.get((short, symbol), {})
        if not is_initvar and name in helpers:
            if self.mutations.get("contentpath_import_time_default"):
                return wrap_plain(repr(f"/import/time/{name}"))
            args = [f"default_factory=_fake_content.{helpers[name]}"]
            if kw_only:
                args.append("kw_only=True")
            if not init:
                args.append("init=False")
            return "_field(" + ", ".join(args) + ")"
        return wrap_plain("None")

    def _render_dataclass(
        self, short: str, name: str, record: dict[str, Any]
    ) -> list[str]:
        dc = record.get("dataclass") or {}
        constructor = record.get("constructor") or {}
        explicit_init = constructor.get("source") != "dataclass"
        decorator_args: list[str] = []
        if explicit_init:
            decorator_args.append("init=False")
        if dc.get("frozen"):
            decorator_args.append("frozen=True")
        if dc.get("kw_only"):
            decorator_args.append("kw_only=True")
        decorator = (
            f"@_dataclass({', '.join(decorator_args)})" if decorator_args else "@_dataclass"
        )
        lines = [decorator, f"class {name}:"]
        fields: list[tuple[int, bool, dict[str, Any]]] = []
        for field in dc.get("fields", []):
            fields.append(
                (
                    int(field.get("combined_order", field.get("order", 0))),
                    False,
                    field,
                )
            )
        for field in dc.get("init_vars", []):
            initvar = dict(field)
            initvar["is_init_var"] = True
            fields.append(
                (
                    int(field.get("combined_order", field.get("order", 0))),
                    True,
                    initvar,
                )
            )
        max_order = max((order for order, _, _ in fields), default=-1)
        for index, rule in enumerate(self.added_fields.get((short, name), [])):
            default = rule.get("default", {})
            desc = {
                "kind": "literal",
                "value": default.get("value"),
                "python_type": default.get("python_type"),
                "source": repr(default.get("value")),
                "descriptor": "literal:" + repr(default.get("value")),
            }
            fields.append(
                (
                    max_order + 1 + index,
                    False,
                    {
                        "name": rule["name"],
                        "kw_only": bool(rule.get("kw_only", False)),
                        "init": bool(rule.get("init", True)),
                        "required": False,
                        "has_default": True,
                        "default": desc,
                        "is_init_var": False,
                        "combined_order": max_order + 1 + index,
                    },
                )
            )
        fields.sort(key=lambda item: item[0])
        body_lines: list[str] = []
        for _order, is_initvar, field in fields:
            field_name = field["name"]
            annotation = "_InitVar[_typing.Any]" if is_initvar else "_typing.Any"
            expr = self._dataclass_field_expr(
                short, name, field, is_initvar=is_initvar
            )
            if expr is None:
                body_lines.append(f"    {field_name}: {annotation}")
            else:
                body_lines.append(f"    {field_name}: {annotation} = {expr}")
        if not fields:
            body_lines.append("    pass")
        if explicit_init:
            params = list(constructor.get("parameters", []))
            implicit = constructor.get("implicit_parameter") or "self"
            tokens = _render_parameter_tokens(
                params,
                lambda p, _short=short, _name=name: self._default_expr_for_param(
                    _short, _name, p
                ),
            )
            body_lines.append("")
            body_lines.append(
                "    def __init__("
                + ", ".join([implicit] + tokens)
                + "):"
            )
            instance_attrs = [
                mn
                for mn, m in (record.get("members") or {}).items()
                if m.get("kind") == "attribute" and m.get("scope") == "instance"
            ]
            if instance_attrs:
                for attr in instance_attrs:
                    body_lines.append(f"        self.{attr} = None")
            else:
                body_lines.append("        pass")
        hook = self.raise_on_field
        if (
            isinstance(hook, dict)
            and hook.get("module") == short
            and hook.get("symbol") == name
        ):
            error = str(hook.get("error", "NotImplementedError"))
            message = str(hook.get("message", f"field {hook.get('field')} unsupported"))
            body_lines.append("")
            body_lines.append("    def __post_init__(self, *args):")
            body_lines.append(f"        raise {error}({message!r})")
        member_lines = self._render_member_block(short, name, record, skip_fields=True)
        if member_lines:
            body_lines.append("")
            body_lines.extend(member_lines)
        lines.extend(body_lines)
        return lines

    def _render_explicit_class(
        self, short: str, name: str, record: dict[str, Any]
    ) -> list[str]:
        lines = [f"class {name}:"]
        constructor = record.get("constructor") or {}
        params = list(constructor.get("parameters", []))
        implicit = constructor.get("implicit_parameter")
        if implicit is None and params:
            implicit = "self"
        tokens = _render_parameter_tokens(
            params,
            lambda p, _short=short, _name=name: self._default_expr_for_param(
                _short, _name, p
            ),
        )
        decl = ", ".join(([implicit] if implicit else []) + tokens)
        body_lines: list[str] = []
        instance_attrs = [
            mn
            for mn, m in (record.get("members") or {}).items()
            if m.get("kind") == "attribute" and m.get("scope") == "instance"
        ]
        if name == "FilterDepth" and short == "perception":
            body_lines.append("    def __init__(" + decl + "):")
            for attr in instance_attrs:
                if attr in ("device", "image_shape", "num_batch", "config"):
                    continue
                body_lines.append(f"        self.{attr} = None")
            body_lines.append("        self.device = str(device)")
            body_lines.append("        self.image_shape = image_shape")
            body_lines.append("        self.num_batch = max(int(num_batch), 1)")
            body_lines.append("        self.config = None")
            if self.mutations.get("filterdepth_silent_fallback"):
                body_lines.append('        self.device = "cpu"')
            else:
                body_lines.append("        if self.device.lower().startswith('cuda'):")
                body_lines.append(
                    "            raise RuntimeError(\"CUDA device 'cuda' requested but CUDA is not available; refusing silent CPU fallback\")"
                )
        else:
            body_lines.append("    def __init__(" + decl + "):")
            if instance_attrs:
                for attr in instance_attrs:
                    body_lines.append(f"        self.{attr} = None")
            else:
                body_lines.append("        pass")
        for mn, m in (record.get("members") or {}).items():
            if m.get("kind") == "attribute" and m.get("scope") == "class" and not m.get("enum_member"):
                desc = m.get("default")
                expr = literal_expr(desc) if isinstance(desc, dict) and desc.get("kind") == "literal" else "None"
                body_lines.append(f"    {mn} = {expr}")
        member_lines = self._render_member_block(short, name, record, skip_fields=False)
        if member_lines:
            body_lines.append("")
            body_lines.extend(member_lines)
        if not body_lines:
            body_lines.append("    pass")
        lines.extend(body_lines)
        return lines

    def _render_member_block(
        self,
        short: str,
        symbol: str,
        record: dict[str, Any],
        *,
        skip_fields: bool,
    ) -> list[str]:
        lines: list[str] = []
        for member_name, member in (record.get("members") or {}).items():
            kind = member.get("kind")
            if kind == "attribute":
                continue
            if skip_fields and member.get("is_dataclass_field"):
                continue
            hook = self.raise_on_member
            raise_body: Optional[str] = None
            if (
                isinstance(hook, dict)
                and hook.get("module") == short
                and hook.get("symbol") == symbol
                and hook.get("member") == member_name
            ):
                error = str(hook.get("error", "NotImplementedError"))
                message = str(hook.get("message", f"{member_name} unsupported"))
                raise_body = f"raise {error}({message!r})"
            default_expr = lambda p, _short=short, _sym=symbol: self._default_expr_for_param(
                _short, _sym, p
            )
            if kind == "method":
                if (
                    short == "types"
                    and symbol == "DeviceCfg"
                    and member_name == "cpu"
                    and not raise_body
                ):
                    body = (
                        "return None"
                        if self.mutations.get("devicecfg_cpu_returns_none")
                        else 'return _replace(self, device="cpu")'
                    )
                else:
                    body = raise_body or "return None"
                params = _render_parameter_tokens(
                    member.get("parameters", []), default_expr
                )
                implicit = member.get("implicit_parameter") or "self"
                decl = ", ".join([implicit] + params)
                lines.append(f"    def {member_name}({decl}):")
                lines.append(f"        {body}")
            elif kind == "staticmethod":
                params = _render_parameter_tokens(
                    member.get("parameters", []), default_expr
                )
                lines.append("    @staticmethod")
                lines.append(f"    def {member_name}({', '.join(params)}):")
                lines.append(f"        {raise_body or 'return None'}")
            elif kind == "classmethod":
                params = _render_parameter_tokens(
                    member.get("parameters", []), default_expr
                )
                implicit = member.get("implicit_parameter") or "cls"
                decl = ", ".join([implicit] + params)
                lines.append("    @classmethod")
                lines.append(f"    def {member_name}({decl}):")
                lines.append(f"        {raise_body or 'return None'}")
            elif kind == "property":
                lines.append("    @property")
                lines.append(f"    def {member_name}(self):")
                lines.append(f"        {raise_body or 'return None'}")
                if member.get("has_setter"):
                    setter_params = _render_parameter_tokens(
                        member.get("setter_parameters", []) or [], default_expr
                    )
                    lines.append(f"    @{member_name}.setter")
                    lines.append(
                        f"    def {member_name}(self, {', '.join(setter_params)}):"
                        if setter_params
                        else f"    def {member_name}(self):"
                    )
                    lines.append("        return None")
                if member.get("has_deleter"):
                    lines.append(f"    @{member_name}.deleter")
                    lines.append(f"    def {member_name}(self):")
                    lines.append("        return None")
            lines.append("")
        if lines and lines[-1] == "":
            lines.pop()
        return lines


def _mut_remove_symbol(surface: dict[str, Any], short: str, symbol: str) -> None:
    mod_key = f"curobo.{short}"
    qname = f"{mod_key}.{symbol}"
    meta = surface["modules"][mod_key]
    meta["all"] = [n for n in meta["all"] if n != symbol]
    meta["symbols"] = [q for q in meta["symbols"] if q != qname]
    meta["symbol_count"] = len(meta["all"])
    surface["symbols"].pop(qname, None)


def _mut_rename_param(
    surface: dict[str, Any], qname: str, from_name: str, to_name: str
) -> None:
    record = surface["symbols"][qname]
    if record.get("kind") == "class":
        params = record["constructor"]["parameters"]
    else:
        params = record["parameters"]
    for param in params:
        if param["name"] == from_name:
            param["name"] = to_name
            return
    raise KeyError(f"{qname}: parameter {from_name!r} not found")


def _mut_change_default(
    surface: dict[str, Any],
    qname: str,
    param_name: str,
    new_value: Any,
    new_type: str,
) -> None:
    record = surface["symbols"][qname]
    if record.get("kind") == "class":
        params = record["constructor"]["parameters"]
    else:
        params = record["parameters"]
    for param in params:
        if param["name"] == param_name:
            param["default"] = {
                "kind": "literal",
                "value": new_value,
                "python_type": new_type,
                "source": repr(new_value),
                "descriptor": "literal:" + repr(new_value),
            }
            return
    raise KeyError(f"{qname}: parameter {param_name!r} not found")


def _mut_remove_dataclass_field(
    surface: dict[str, Any], qname: str, field_name: str
) -> None:
    record = surface["symbols"][qname]
    dc = record["dataclass"]
    before = len(dc["fields"])
    dc["fields"] = [f for f in dc["fields"] if f["name"] != field_name]
    if len(dc["fields"]) == before:
        raise KeyError(f"{qname}: dataclass field {field_name!r} not found")
    dc["field_count"] = len(dc["fields"])


def _mut_remove_member(surface: dict[str, Any], qname: str, member: str) -> None:
    record = surface["symbols"][qname]
    if member not in record["members"]:
        raise KeyError(f"{qname}: member {member!r} not found")
    del record["members"][member]


def _mut_property_to_method(surface: dict[str, Any], qname: str, member: str) -> None:
    record = surface["symbols"][qname]
    entry = record["members"][member]
    entry["kind"] = "method"
    entry["decorators"] = []



_SELFTEST_TMP_ROOT: Optional[Path] = None


class ApiContractSelfTests(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        global _SELFTEST_TMP_ROOT
        _SELFTEST_TMP_ROOT = Path(tempfile.mkdtemp(prefix=SELF_TEST_TEMP_PREFIX))
        print(f"api_contract self-test temp root: {_SELFTEST_TMP_ROOT}", flush=True)
        cls.surface = json.loads(DEFAULT_SURFACE.read_text(encoding="utf-8"))
        cls.registry = {
            "schema_version": 1,
            "description": (
                "Isolated empty registry fixture for fake-package self-test cases; "
                "live module registry entries target real stubs, not generated fakes."
            ),
            "allowed_categories": list(CATEGORY_ORDER),
            "unsupported": [],
        }

    def _build_case(
        self,
        name: str,
        *,
        surface_mutator: Optional[Callable[[dict[str, Any]], None]] = None,
        registry_mutator: Optional[Callable[[dict[str, Any]], None]] = None,
        generator_mutations: Optional[dict[str, Any]] = None,
    ) -> tuple[Path, Path]:
        assert _SELFTEST_TMP_ROOT is not None
        case_dir = _SELFTEST_TMP_ROOT / name
        site_root = case_dir / "site"
        site_root.mkdir(parents=True, exist_ok=True)
        surface = copy.deepcopy(self.surface)
        if surface_mutator is not None:
            surface_mutator(surface)
        registry = copy.deepcopy(self.registry)
        if registry_mutator is not None:
            registry_mutator(registry)
        registry_path = case_dir / "api_contract_registry.json"
        registry_path.write_text(
            json.dumps(registry, indent=2) + "\n", encoding="utf-8"
        )
        FakePackageBuilder(surface, generator_mutations or {}).build(site_root)
        return site_root, registry_path

    def _run_contract(self, fake_root: Path, registry_path: Path) -> subprocess.CompletedProcess[str]:
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--surface",
            str(DEFAULT_SURFACE),
            "--registry",
            str(registry_path),
            "--fake-root",
            str(fake_root),
        ]
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=300,
        )

    def _combined(self, proc: subprocess.CompletedProcess[str]) -> str:
        return (proc.stdout or "") + "\n" + (proc.stderr or "")

    def _print_fail_lines(self, label: str, proc: subprocess.CompletedProcess[str]) -> None:
        combined = self._combined(proc)
        print(f"[scenario {label}] exit={proc.returncode}", flush=True)
        selected = [
            line
            for line in combined.splitlines()
            if ("FAIL" in line or "RESULT:" in line or "GLOBAL FAILURES" in line)
        ]
        if not selected:
            selected = combined.splitlines()[-20:]
        for line in selected[:60]:
            print("  " + line, flush=True)

    def _assert_fails(
        self,
        proc: subprocess.CompletedProcess[str],
        label: str,
        required_substrings: list[str],
    ) -> None:
        self._print_fail_lines(label, proc)
        self.assertNotEqual(
            proc.returncode,
            0,
            msg=f"[{label}] expected non-zero exit; stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )
        combined = self._combined(proc)
        self.assertIn("RESULT: FAIL", combined, msg=f"[{label}] expected RESULT: FAIL")
        for substring in required_substrings:
            self.assertIn(
                substring,
                combined,
                msg=f"[{label}] expected failure output to contain {substring!r}",
            )


    def test_happy_fake_matching_t1_passes_with_coverage(self) -> None:
        fake_root, registry_path = self._build_case("happy")
        proc = self._run_contract(fake_root, registry_path)
        print("[scenario happy] full contract output:", flush=True)
        print(proc.stdout, flush=True)
        if proc.stderr:
            print("[scenario happy stderr]", proc.stderr, flush=True)
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"happy fake expected exit 0; stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )
        self.assertIn("RESULT: PASS exit=0", proc.stdout)
        for short in self.surface["modules"]:
            actual_short = short.split(".", 1)[1]
            self.assertIn(f"PASS curobo_py.{actual_short} ", proc.stdout)
        self.assertIn("PASS curobo_py.content ", proc.stdout)
        self.assertIn("COVERAGE_TOTAL modules_passed=23/23 content_passed=1/1", proc.stdout)
        self.assertIn("symbols_expected=125 symbols_bound=125 symbols_unsupported=0", proc.stdout)
        self.assertIn("mem", proc.stdout)
        self.assertIn("failures=0", proc.stdout)
        self.assertNotIn("SKIP", proc.stdout.upper())
        self.assertIn("torch-blocking import probe: PASS", proc.stdout)
        self.assertIn("top-level legacy exports: PASS", proc.stdout)

    def test_missing_symbol_fails(self) -> None:
        fake_root, registry_path = self._build_case(
            "missing_symbol",
            surface_mutator=lambda s: _mut_remove_symbol(s, "logging", "setup_logger"),
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "missing_symbol",
            ["curobo_py.logging", "setup_logger", "expected", "actual", "missing"],
        )

    def test_renamed_param_fails(self) -> None:
        def mutate(s: dict[str, Any]) -> None:
            _mut_rename_param(s, "curobo.logging.setup_logger", "level", "verbosity")

        fake_root, registry_path = self._build_case(
            "renamed_param", surface_mutator=mutate
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "renamed_param",
            ["curobo_py.logging", "setup_logger", "level", "verbosity"],
        )

    def test_changed_default_fails(self) -> None:
        def mutate(s: dict[str, Any]) -> None:
            _mut_change_default(s, "curobo.logging.setup_logger", "level", "debug", "str")

        fake_root, registry_path = self._build_case(
            "changed_default", surface_mutator=mutate
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "changed_default",
            ["curobo_py.logging", "setup_logger", "warning", "debug"],
        )

    def test_removed_dataclass_field_fails(self) -> None:
        def mutate(s: dict[str, Any]) -> None:
            _mut_remove_dataclass_field(
                s, "curobo.perception.MapperCfg", "truncation_distance"
            )

        fake_root, registry_path = self._build_case(
            "removed_dataclass_field", surface_mutator=mutate
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "removed_dataclass_field",
            [
                "curobo_py.perception",
                "MapperCfg",
                "truncation_distance",
                "dataclass field",
                "missing",
            ],
        )

    def test_removed_method_fails(self) -> None:
        def mutate(s: dict[str, Any]) -> None:
            _mut_remove_member(s, "curobo.types.Pose", "inverse")

        fake_root, registry_path = self._build_case(
            "removed_method", surface_mutator=mutate
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "removed_method",
            ["curobo_py.types", "Pose", "inverse", "member", "missing"],
        )

    def test_property_to_method_drift_fails(self) -> None:
        def mutate(s: dict[str, Any]) -> None:
            _mut_property_to_method(
                s, "curobo.batch_motion_planner.BatchMotionPlanner", "native_horizon"
            )

        fake_root, registry_path = self._build_case(
            "property_to_method", surface_mutator=mutate
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "property_to_method",
            [
                "curobo_py.batch_motion_planner",
                "BatchMotionPlanner",
                "native_horizon",
                "property",
                "method",
            ],
        )


    def _valid_viser_unsupported_entry(self) -> dict[str, Any]:
        return {
            "id": "viser-missing-selftest",
            "module": "curobo_py.viewer",
            "symbol": "ViserVisualizer",
            "category": "OPTIONAL_DEP_BEHAVIOR",
            "probe": "call_symbol",
            "expected_error": "ImportError",
            "reason": "selftest: viser optional dependency missing",
            "plan_ref": "T3(d); D4",
        }

    def test_stale_registry_member_entry_fails(self) -> None:
        def mutate_registry(reg: dict[str, Any]) -> None:
            entry = self._valid_viser_unsupported_entry()
            entry.update(
                {
                    "id": "stale-member-selftest",
                    "module": "curobo_py.types",
                    "symbol": "Pose",
                    "member": "nonexistent_member",
                    "category": "RUST_BLOCKED_ALGORITHM",
                    "probe": "class_method_call",
                    "expected_error": "NotImplementedError",
                }
            )
            reg["unsupported"].append(entry)

        fake_root, registry_path = self._build_case(
            "stale_registry_member", registry_mutator=mutate_registry
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "stale_registry_member",
            [
                "stale registry entry",
                "curobo_py.types",
                "Pose",
                "nonexistent_member",
                "expected",
                "actual",
            ],
        )

    def test_stale_registry_field_entry_fails(self) -> None:
        def mutate_registry(reg: dict[str, Any]) -> None:
            reg["unsupported"].append(
                {
                    "id": "stale-field-selftest",
                    "module": "curobo_py.perception",
                    "symbol": "MapperCfg",
                    "field": "nonexistent_field",
                    "category": "RUST_BLOCKED_ALGORITHM",
                    "probe": "config_field_construct",
                    "expected_error": "NotImplementedError",
                    "value": 1,
                    "reason": "selftest stale field",
                    "plan_ref": "T3(d)",
                }
            )

        fake_root, registry_path = self._build_case(
            "stale_registry_field", registry_mutator=mutate_registry
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "stale_registry_field",
            [
                "stale registry entry",
                "curobo_py.perception",
                "MapperCfg",
                "nonexistent_field",
                "expected",
                "actual",
            ],
        )

    def test_unsupported_entry_missing_category_fails(self) -> None:
        def mutate_registry(reg: dict[str, Any]) -> None:
            entry = self._valid_viser_unsupported_entry()
            entry.pop("category")
            reg["unsupported"].append(entry)

        fake_root, registry_path = self._build_case(
            "unsupported_missing_category",
            registry_mutator=mutate_registry,
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "unsupported_missing_category",
            [
                "ViserVisualizer",
                "category",
                "missing",
                "expected",
                "actual",
            ],
        )

    def test_unsupported_entry_missing_probe_fails(self) -> None:
        def mutate_registry(reg: dict[str, Any]) -> None:
            entry = self._valid_viser_unsupported_entry()
            entry.pop("probe")
            reg["unsupported"].append(entry)

        fake_root, registry_path = self._build_case(
            "unsupported_missing_probe",
            registry_mutator=mutate_registry,
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "unsupported_missing_probe",
            ["ViserVisualizer", "probe", "missing", "expected", "actual"],
        )

    def test_unsupported_entry_unknown_category_fails(self) -> None:
        def mutate_registry(reg: dict[str, Any]) -> None:
            entry = self._valid_viser_unsupported_entry()
            entry["category"] = "LOW_PRIORITY"
            reg["unsupported"].append(entry)

        fake_root, registry_path = self._build_case(
            "unsupported_unknown_category",
            registry_mutator=mutate_registry,
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "unsupported_unknown_category",
            ["ViserVisualizer", "LOW_PRIORITY", "invalid category"],
        )

    def test_unsupported_entry_unknown_probe_fails(self) -> None:
        def mutate_registry(reg: dict[str, Any]) -> None:
            entry = self._valid_viser_unsupported_entry()
            entry["probe"] = "no_such_probe"
            reg["unsupported"].append(entry)

        fake_root, registry_path = self._build_case(
            "unsupported_unknown_probe",
            registry_mutator=mutate_registry,
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "unsupported_unknown_probe",
            ["ViserVisualizer", "no_such_probe", "unknown probe"],
        )

    def test_unsupported_entry_bad_probe_error_type_fails(self) -> None:
        def mutate_registry(reg: dict[str, Any]) -> None:
            reg["unsupported"].append(self._valid_viser_unsupported_entry())

        fake_root, registry_path = self._build_case(
            "unsupported_bad_error_type",
            registry_mutator=mutate_registry,
            generator_mutations={
                "raise_on_symbol": {
                    "module": "viewer",
                    "symbol": "ViserVisualizer",
                    "error": "RuntimeError",
                    "message": "boom",
                }
            },
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "unsupported_bad_error_type",
            ["ViserVisualizer", "ImportError", "RuntimeError", "boom"],
        )

    def test_unsupported_entry_probe_no_raise_fails(self) -> None:
        def mutate_registry(reg: dict[str, Any]) -> None:
            reg["unsupported"].append(self._valid_viser_unsupported_entry())

        fake_root, registry_path = self._build_case(
            "unsupported_probe_no_raise",
            registry_mutator=mutate_registry,
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "unsupported_probe_no_raise",
            ["ViserVisualizer", "ImportError", "returned without raising"],
        )


    def test_valid_unsupported_symbol_entry_accepted_and_counted(self) -> None:
        def mutate_registry(reg: dict[str, Any]) -> None:
            reg["unsupported"].append(self._valid_viser_unsupported_entry())

        fake_root, registry_path = self._build_case(
            "valid_unsupported_symbol",
            registry_mutator=mutate_registry,
            generator_mutations={
                "raise_on_symbol": {
                    "module": "viewer",
                    "symbol": "ViserVisualizer",
                    "error": "ImportError",
                    "message": "viser is not installed",
                }
            },
        )
        proc = self._run_contract(fake_root, registry_path)
        combined = self._combined(proc)
        print("[scenario valid_unsupported_symbol] contract lines:", flush=True)
        for line in combined.splitlines():
            if any(
                token in line
                for token in (
                    "PASS curobo_py.viewer",
                    "UNSUPPORTED_ACCEPTED",
                    "COVERAGE_TOTAL",
                    "RESULT:",
                    "FAIL",
                )
            ):
                print("  " + line, flush=True)
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"valid unsupported symbol should pass; stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )
        self.assertIn("PASS curobo_py.viewer ", proc.stdout)
        self.assertIn("bound_symbols=1 unsupported_symbols=1", proc.stdout)
        self.assertIn(
            "UNSUPPORTED_ACCEPTED target=curobo_py.viewer.ViserVisualizer",
            proc.stdout,
        )
        self.assertIn("category=OPTIONAL_DEP_BEHAVIOR", proc.stdout)
        self.assertIn("symbols_unsupported=1", proc.stdout)
        self.assertIn("OPTIONAL_DEP_BEHAVIOR=1", proc.stdout)

    def test_valid_config_field_entry_accepted_and_counted(self) -> None:
        def mutate_registry(reg: dict[str, Any]) -> None:
            reg["unsupported"].append(
                {
                    "id": "mapper-voxel-size-selftest",
                    "module": "curobo_py.perception",
                    "symbol": "MapperCfg",
                    "field": "voxel_size",
                    "category": "RUST_BLOCKED_ALGORITHM",
                    "probe": "config_field_construct",
                    "expected_error": "NotImplementedError",
                    "value": 0.01,
                    "probe_kwargs": {"extent_meters_xyz": [1.0, 1.0, 1.0]},
                    "reason": "selftest: field keyed by (config class, field)",
                    "plan_ref": "T3(d)",
                }
            )

        fake_root, registry_path = self._build_case(
            "valid_config_field",
            registry_mutator=mutate_registry,
            generator_mutations={
                "raise_on_field": {
                    "module": "perception",
                    "symbol": "MapperCfg",
                    "field": "voxel_size",
                    "error": "NotImplementedError",
                    "message": "voxel_size is blocked",
                }
            },
        )
        proc = self._run_contract(fake_root, registry_path)
        combined = self._combined(proc)
        print("[scenario valid_config_field] contract lines:", flush=True)
        for line in combined.splitlines():
            if any(
                token in line
                for token in (
                    "PASS curobo_py.perception",
                    "UNSUPPORTED_ACCEPTED",
                    "COVERAGE_TOTAL",
                    "RESULT:",
                    "FAIL",
                )
            ):
                print("  " + line, flush=True)
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"valid config field entry should pass; stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )
        self.assertIn("PASS curobo_py.perception ", proc.stdout)
        self.assertIn(
            "UNSUPPORTED_ACCEPTED target=curobo_py.perception.MapperCfg.voxel_size",
            proc.stdout,
        )
        self.assertIn("field=voxel_size", proc.stdout)
        self.assertIn("category=RUST_BLOCKED_ALGORITHM", proc.stdout)
        self.assertIn("members_unsupported=1", proc.stdout)


    def test_torch_import_probe_blocks_torch(self) -> None:
        fake_root, registry_path = self._build_case(
            "torch_import",
            generator_mutations={"torch_import_module": "types"},
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "torch_import",
            [
                "torch-blocking import probe: FAIL",
                "curobo_py.types",
                "torch",
            ],
        )

    def test_extra_legacy_export_fails(self) -> None:
        fake_root, registry_path = self._build_case(
            "extra_legacy_export",
            generator_mutations={"extra_legacy_export": True},
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "extra_legacy_export",
            [
                "legacy top-level exports mismatch",
                "extra_legacy_export",
                "expected",
                "actual",
            ],
        )

    def test_devicecfg_device_override_enforced(self) -> None:
        fake_root, registry_path = self._build_case(
            "devicecfg_device_override",
            generator_mutations={
                "default_value": {
                    "module": "types",
                    "symbol": "DeviceCfg",
                    "field": "device",
                    "value": "cuda:0",
                }
            },
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "devicecfg_device_override",
            ["curobo_py.types", "DeviceCfg", "device", "cpu", "cuda:0"],
        )

    def test_devicecfg_cpu_probe_fails_when_not_preserving_fields(self) -> None:
        fake_root, registry_path = self._build_case(
            "devicecfg_cpu_probe",
            generator_mutations={"devicecfg_cpu_returns_none": True},
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "devicecfg_cpu_probe",
            [
                "override 'devicecfg-cpu-preserves-fields'",
                "expected DeviceCfg.cpu() to return DeviceCfg",
                "actual NoneType",
            ],
        )

    def test_filterdepth_silent_fallback_fails(self) -> None:
        fake_root, registry_path = self._build_case(
            "filterdepth_silent_fallback",
            generator_mutations={"filterdepth_silent_fallback": True},
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "filterdepth_silent_fallback",
            ["FilterDepth", "fallback", "cpu"],
        )

    def test_contentpath_import_time_defaults_fail(self) -> None:
        fake_root, registry_path = self._build_case(
            "contentpath_import_time_defaults",
            generator_mutations={"contentpath_import_time_default": True},
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "contentpath_import_time_defaults",
            ["ContentPath", "call-time", "import/time"],
        )

    def test_version_mismatch_fails(self) -> None:
        fake_root, registry_path = self._build_case(
            "version_mismatch",
            generator_mutations={"version_value": "0.0.0"},
        )
        proc = self._run_contract(fake_root, registry_path)
        self._assert_fails(
            proc,
            "version_mismatch",
            ["wheel version", "0.0.0", "__version__"],
        )


def run_self_tests() -> int:
    global _SELFTEST_TMP_ROOT
    _SELFTEST_TMP_ROOT = None
    exit_code = 1
    try:
        suite = unittest.TestLoader().loadTestsFromTestCase(ApiContractSelfTests)
        result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
        skipped = len(getattr(result, "skipped", []))
        print(
            "SELFTEST_RESULT "
            f"tests={result.testsRun} failures={len(result.failures)} "
            f"errors={len(result.errors)} skipped={skipped}",
            flush=True,
        )
        exit_code = 0 if result.wasSuccessful() and skipped == 0 else 1
    finally:
        temp_root = _SELFTEST_TMP_ROOT
        if temp_root is not None:
            shutil.rmtree(temp_root, ignore_errors=True)
            removed = not temp_root.exists()
            print(
                f"CLEANUP selftest_temp_root={temp_root} removed={removed}",
                flush=True,
            )
        else:
            print("CLEANUP selftest_temp_root=None removed=True", flush=True)
    return exit_code




def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare curobo_py against the T1 AST API surface, enforce approved "
            "overrides and the EXPLICITLY_UNSUPPORTED registry, probe torch-free "
            "imports and the legacy export allowlist."
        )
    )
    parser.add_argument(
        "--surface",
        type=Path,
        default=DEFAULT_SURFACE,
        help=f"Path to T1 api_surface.json (default: {DEFAULT_SURFACE})",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY,
        help=f"Path to api_contract_registry.json (default: {DEFAULT_REGISTRY})",
    )
    parser.add_argument(
        "--fake-root",
        type=Path,
        default=None,
        help="Directory prepended to sys.path for a temporary fake curobo_py package",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run mutation self-tests against generated temporary fake packages",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        return run_self_tests()
    try:
        surface = json.loads(Path(args.surface).read_text(encoding="utf-8"))
        registry = json.loads(Path(args.registry).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(
            f"api_contract: error: failed to read surface/registry: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    runner = ContractRunner(
        surface,
        registry,
        surface_path=Path(args.surface).resolve(),
        registry_path=Path(args.registry).resolve(),
        fake_root=Path(args.fake_root).resolve() if args.fake_root is not None else None,
    )
    report, exit_code = runner.run()
    print(report)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
