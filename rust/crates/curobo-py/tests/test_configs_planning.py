# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Behavior and T1-surface tests for T10 planning configuration types."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import importlib
import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable, Dict

import api_contract
from curobo_py import _planning_configs
from curobo_py import config_io, content
from curobo_py import model_predictive_control as mpc_module
from curobo_py import motion_planner as planner_module
from curobo_py import motion_retargeter as retargeter_module
from curobo_py._configs import SceneCollisionCfg
from curobo_py._planning_configs import (
    BiRRTConfig,
    GraphPlannerResourcesCfg,
    PRMGraphPlannerCfg,
    RRTGraphPlannerCfg,
)
from curobo_py.inverse_kinematics import (
    IKSolverCfg,
    RobotCostManagerCfg,
    RobotStateTransitionCfg,
    SolverCoreCfg,
)
from curobo_py.kinematics import KinematicsCfg, RobotCfg
from curobo_py.model_predictive_control import (
    ModelPredictiveControlCfg,
    MPCSolverCfg,
)
from curobo_py.motion_planner import MotionPlannerCfg
from curobo_py.motion_retargeter import MotionRetargeterCfg
from curobo_py.trajectory_optimizer import TrajOptSolverCfg
from curobo_py.types import ControlSpace, DeviceCfg, ToolPoseCriteria

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[3]
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))
REGISTRY = json.loads(
    (TESTS_DIR / "api_contract_registry.json").read_text(encoding="utf-8")
)
ALLOWED_STATUSES = {
    "BOUND_TESTED",
    "RUST_CAPABLE_UNBOUND",
    "RUST_MISSING",
    "DIVERGENT",
    "OPTIONAL_DEP",
    "EXPLICITLY_UNSUPPORTED",
}


@contextlib.contextmanager
def _assets_env():
    root = REPO_ROOT / "curobo" / "content"
    saved = os.environ.get("CUROBO_CONTENT_ROOT")
    os.environ["CUROBO_CONTENT_ROOT"] = str(root)
    try:
        yield root
    finally:
        if saved is None:
            os.environ.pop("CUROBO_CONTENT_ROOT", None)
        else:
            os.environ["CUROBO_CONTENT_ROOT"] = saved


def _franka_dict() -> Dict[str, Any]:
    return config_io.load_yaml(str(content.get_robot_path("franka.yml")))


def _load_task(relative: str) -> Dict[str, Any]:
    return config_io.load_yaml(str(content.get_task_configs_path() / relative))


def _load_scene(relative: str) -> Dict[str, Any]:
    return config_io.load_yaml(str(content.get_scene_configs_path() / relative))


def _task_with(
    relative: str, mutate: Callable[[Dict[str, Any]], None]
) -> Dict[str, Any]:
    data = copy.deepcopy(_load_task(relative))
    mutate(data)
    return data


def _criteria() -> Dict[str, ToolPoseCriteria]:
    return {"panda_hand": ToolPoseCriteria.track_pose(xyz=[1.0, 1.0, 1.0])}


def _assert_close(test: unittest.TestCase, actual: float, expected: float) -> None:
    test.assertAlmostEqual(float(actual), float(expected), places=5)


def _check_mpc_kwargs(fixture: Dict[str, Any]) -> bool:
    cfg = fixture["cfg"]
    kwargs_cfg = fixture["kwargs_cfg"]
    if abs(cfg.non_terminal_tool_pose_weight_factor - 0.5) >= 1e-5:
        return False
    if kwargs_cfg.num_seeds != 3:
        return False
    if abs(kwargs_cfg.non_terminal_tool_pose_weight_factor - 0.25) >= 1e-5:
        return False
    for key in (
        "unknown_kwarg",
        "core_cfg",
        "robot_config",
        "rrt_graph_planner_config",
    ):
        try:
            MPCSolverCfg.create(robot="franka.yml", **{key: 1})
        except TypeError:
            pass
        else:
            return False
    try:
        MPCSolverCfg.create(robot="franka.yml", use_graph_seed=True, num_seeds=2)
    except ValueError:
        return True
    return False


def _check_mpc_interpolation_steps() -> bool:
    cfg = MPCSolverCfg.create(robot="franka.yml")
    if cfg.interpolation_steps != 4:
        return False
    try:
        MPCSolverCfg.create(robot="franka.yml", interpolation_steps=3)
    except ValueError:
        return True
    return False


def _check_mpc_deceleration_profile() -> bool:
    cfg = MPCSolverCfg.create(robot="franka.yml")
    if cfg.deceleration_profile != "exponential":
        return False
    try:
        MPCSolverCfg.create(robot="franka.yml", deceleration_profile="cosine")
    except ValueError:
        return True
    return False


def _check_retargeter_load_collision_spheres() -> bool:
    retained = MotionRetargeterCfg.create(
        robot="franka.yml",
        tool_pose_criteria=_criteria(),
        self_collision_check=False,
        scene_model="collision_table.yml",
        load_collision_spheres=True,
    )
    if retained.load_collision_spheres is not True:
        return False
    auto = MotionRetargeterCfg.create(
        robot="franka.yml",
        tool_pose_criteria=_criteria(),
        self_collision_check=False,
        load_collision_spheres=True,
    )
    if auto.load_collision_spheres is not False:
        return False
    for kwargs in (
        {"self_collision_check": True, "load_collision_spheres": False},
        {
            "self_collision_check": False,
            "scene_model": "collision_table.yml",
            "load_collision_spheres": False,
        },
    ):
        try:
            MotionRetargeterCfg.create(
                robot="franka.yml", tool_pose_criteria=_criteria(), **kwargs
            )
        except ValueError:
            pass
        else:
            return False
    return True


def _literal_type_matches(value: Any, python_type: str) -> bool:
    if python_type == "NoneType":
        return value is None
    if python_type == "bool":
        return type(value) is bool
    if python_type == "int":
        return type(value) is int
    if python_type == "float":
        return type(value) is float
    if python_type == "str":
        return type(value) is str
    if python_type == "list":
        return type(value) is list
    if python_type == "tuple":
        return type(value) is tuple
    if python_type == "dict":
        return type(value) is dict
    return True


def _decode_literal(desc: Dict[str, Any]) -> Any:
    python_type = desc.get("python_type")
    value = desc.get("value")
    if python_type == "tuple" and isinstance(value, list):
        return tuple(value)
    if python_type == "list" and isinstance(value, tuple):
        return list(value)
    return value


class T1SurfaceTests(unittest.TestCase):
    def _surface_cases(self):
        return [
            (
                planner_module,
                "curobo.motion_planner",
                "MotionPlannerCfg",
                MotionPlannerCfg,
                11,
                43,
            ),
            (
                mpc_module,
                "curobo.model_predictive_control",
                "ModelPredictiveControlCfg",
                ModelPredictiveControlCfg,
                20,
                37,
            ),
            (
                retargeter_module,
                "curobo.motion_retargeter",
                "MotionRetargeterCfg",
                MotionRetargeterCfg,
                24,
                24,
            ),
        ]

    def _assert_field_default(self, field: dataclasses.Field, expected: Dict[str, Any], name: str) -> None:
        has_default = (
            field.default is not dataclasses.MISSING
            or field.default_factory is not dataclasses.MISSING
        )
        self.assertEqual(not has_default, bool(expected["required"]), name)
        if expected["required"]:
            return
        desc = expected["default"]
        kind = desc["kind"]
        if kind == "literal":
            value = _decode_literal(desc)
            self.assertTrue(
                _literal_type_matches(field.default, desc["python_type"]),
                f"{name}: expected {desc['python_type']}, got {type(field.default).__name__}",
            )
            self.assertEqual(field.default, value, name)
        elif kind == "factory":
            self.assertIsNot(field.default_factory, dataclasses.MISSING, name)
            self.assertTrue(callable(field.default_factory), name)
            expected_name = desc.get("name")
            if expected_name and expected_name != "<lambda>":
                self.assertEqual(
                    getattr(field.default_factory, "__name__", None),
                    expected_name,
                    name,
                )
        else:
            self.assertTrue(has_default, name)

    def _assert_create_signature(self, cls: type, record: Dict[str, Any], label: str) -> None:
        expected_params = record["members"]["create"]["parameters"]
        actual_params = list(inspect.signature(cls.create).parameters.values())
        self.assertEqual(len(actual_params), len(expected_params), label)
        for actual, expected in zip(actual_params, expected_params):
            name = expected["name"]
            self.assertEqual(actual.name, name, label)
            self.assertEqual(actual.kind.name, expected["kind"], f"{label}.{name}")
            if not expected["has_default"]:
                self.assertIs(actual.default, inspect.Parameter.empty, f"{label}.{name}")
                continue
            desc = expected["default"]
            if desc["kind"] == "literal":
                expected_value = _decode_literal(desc)
                self.assertTrue(
                    _literal_type_matches(actual.default, desc["python_type"]),
                    f"{label}.{name}: expected {desc['python_type']}, "
                    f"got {type(actual.default).__name__}",
                )
                self.assertEqual(actual.default, expected_value, f"{label}.{name}")
            else:
                self.assertIsNot(actual.default, inspect.Parameter.empty, f"{label}.{name}")

    def test_config_classes_match_t1_surface(self) -> None:
        for module, expected_module, public_name, cls, field_count, param_count in self._surface_cases():
            with self.subTest(symbol=public_name):
                self.assertIn(public_name, module.__all__)
                record = SURFACE["symbols"][f"{expected_module}.{public_name}"]
                self.assertEqual(cls.__name__, record["class_name"])
                self.assertTrue(dataclasses.is_dataclass(cls))
                fields = list(dataclasses.fields(cls))
                expected_fields = record["dataclass"]["fields"]
                self.assertEqual(len(fields), field_count)
                self.assertEqual(len(fields), record["dataclass"]["field_count"])
                self.assertEqual([f.name for f in fields], [f["name"] for f in expected_fields])
                for field, expected in zip(fields, expected_fields):
                    self.assertEqual(bool(field.kw_only), bool(expected.get("kw_only", False)), field.name)
                    self.assertEqual(bool(field.init), bool(expected.get("init", True)), field.name)
                    self._assert_field_default(field, expected, field.name)
                self.assertEqual(len(record["members"]["create"]["parameters"]), param_count)
                self._assert_create_signature(cls, record, f"{expected_module}.{public_name}")
                for name, member in record["members"].items():
                    if member.get("is_dataclass_field"):
                        self.assertIn(name, {f.name for f in fields})
                        continue
                    raw = inspect.getattr_static(cls, name)
                    if member["kind"] == "staticmethod":
                        self.assertIsInstance(raw, staticmethod)
                        params = list(inspect.signature(raw.__func__).parameters.values())
                        self.assertEqual(
                            [p.name for p in params],
                            [p["name"] for p in member["parameters"]],
                            name,
                        )
                    elif member["kind"] == "property":
                        self.assertIsInstance(raw, property)
                        params = list(inspect.signature(raw.fget).parameters.values())
                        self.assertEqual([p.name for p in params], ["self"], name)
                    elif member["kind"] == "method":
                        self.assertTrue(inspect.isfunction(raw), name)
                        params = list(inspect.signature(raw).parameters.values())[1:]
                        self.assertEqual(
                            [p.name for p in params],
                            [p["name"] for p in member["parameters"]],
                            name,
                        )
        self.assertIs(ModelPredictiveControlCfg, MPCSolverCfg)
        self.assertEqual(MPCSolverCfg.__name__, "MPCSolverCfg")
        self.assertEqual(
            list(mpc_module.__all__),
            [
                "ModelPredictiveControl",
                "ModelPredictiveControlCfg",
                "ModelPredictiveControlResult",
            ],
        )

    def test_create_parameter_kinds_match_t1(self) -> None:
        record = SURFACE["symbols"][
            "curobo.model_predictive_control.ModelPredictiveControlCfg"
        ]
        params = list(inspect.signature(MPCSolverCfg.create).parameters.values())
        self.assertEqual(len(params), 37)
        self.assertEqual(params[-1].name, "kwargs")
        self.assertEqual(params[-1].kind, inspect.Parameter.VAR_KEYWORD)
        self.assertEqual(
            sum(1 for p in params if p.kind is inspect.Parameter.VAR_KEYWORD),
            record["members"]["create"]["parameters"][-1]["name"] == "kwargs",
        )

    def test_mapping_tables_cover_t1(self) -> None:
        allowed_categories = set(REGISTRY["allowed_categories"])
        cases = [
            (
                "curobo.motion_planner.MotionPlannerCfg",
                planner_module.MOTION_PLANNER_FIELD_MAP,
                planner_module.MOTION_PLANNER_CREATE_PARAM_MAP,
                planner_module.MOTION_PLANNER_MEMBER_MAP,
            ),
            (
                "curobo.model_predictive_control.ModelPredictiveControlCfg",
                mpc_module.MPC_FIELD_MAP,
                mpc_module.MPC_CREATE_PARAM_MAP,
                mpc_module.MPC_MEMBER_MAP,
            ),
            (
                "curobo.motion_retargeter.MotionRetargeterCfg",
                retargeter_module.RETARGETER_FIELD_MAP,
                retargeter_module.RETARGETER_CREATE_PARAM_MAP,
                retargeter_module.RETARGETER_MEMBER_MAP,
            ),
        ]
        for qualified, field_map, param_map, member_map in cases:
            with self.subTest(symbol=qualified):
                record = SURFACE["symbols"][qualified]
                fields = [f["name"] for f in record["dataclass"]["fields"]]
                self.assertEqual(list(field_map), fields)
                self.assertEqual(
                    list(param_map),
                    [p["name"] for p in record["members"]["create"]["parameters"]],
                )
                self.assertEqual(
                    list(member_map),
                    [name for name in record["members"] if name not in fields],
                )
                for mapping in (field_map, param_map, member_map):
                    for name, entry in mapping.items():
                        self.assertIn(entry["status"], ALLOWED_STATUSES, msg=name)
                        if entry["status"] == "EXPLICITLY_UNSUPPORTED":
                            self.assertIn(entry["category"], allowed_categories, msg=name)
                            self.assertTrue(entry["probe"].startswith("probe."), msg=name)
                            self.assertIsNone(entry["rust_target"], msg=name)
                        else:
                            self.assertEqual(entry["status"] in ALLOWED_STATUSES, True, name)
                            self.assertTrue(
                                isinstance(entry["rust_target"], str)
                                and entry["rust_target"].strip(),
                                msg=name,
                            )
        self.assertEqual(
            {
                name
                for name, entry in planner_module.MOTION_PLANNER_CREATE_PARAM_MAP.items()
                if entry["status"] == "EXPLICITLY_UNSUPPORTED"
            },
            {
                "store_debug",
                "transition_model_config_instance_type",
                "cost_manager_config_instance_type",
            },
        )
        self.assertEqual(
            {
                name
                for name, entry in mpc_module.MPC_CREATE_PARAM_MAP.items()
                if entry["status"] == "EXPLICITLY_UNSUPPORTED"
            },
            {
                "store_debug",
                "transition_model_config_instance_type",
                "cost_manager_config_instance_type",
            },
        )
        self.assertEqual(
            {
                name
                for name, entry in retargeter_module.RETARGETER_CREATE_PARAM_MAP.items()
                if entry["status"] == "EXPLICITLY_UNSUPPORTED"
            },
            {"use_mpc"},
        )

    def test_registry_covers_unsupported_config_members(self) -> None:
        entries = {
            (entry["module"], entry["symbol"], entry.get("member"), entry.get("field")): entry
            for entry in REGISTRY["unsupported"]
        }
        mpc_entry = entries[
            (
                "curobo_py.model_predictive_control",
                "ModelPredictiveControlCfg",
                "store_debug",
                None,
            )
        ]
        self.assertEqual(mpc_entry["category"], "OUT_OF_SCOPE_INTERNALS")
        self.assertEqual(mpc_entry["probe"], "config_create_unsupported")
        self.assertEqual(mpc_entry["expected_error"], "NotImplementedError")
        self.assertIs(mpc_entry["value"], True)
        self.assertEqual(mpc_entry["probe_kwargs"], {"robot": "franka.yml"})
        with self.assertRaises(NotImplementedError) as caught:
            MPCSolverCfg.create(robot="franka.yml", store_debug=True)
        self.assertIn("[OUT_OF_SCOPE_INTERNALS]", str(caught.exception))

        retarget_entry = entries[
            (
                "curobo_py.motion_retargeter",
                "MotionRetargeterCfg",
                None,
                "use_mpc",
            )
        ]
        self.assertEqual(retarget_entry["category"], "RUST_BLOCKED_ALGORITHM")
        self.assertEqual(retarget_entry["probe"], "config_field_construct")
        self.assertEqual(retarget_entry["expected_error"], "NotImplementedError")
        self.assertIs(retarget_entry["value"], True)
        self.assertEqual(
            retarget_entry["probe_kwargs"],
            {"robot": "franka.yml", "tool_pose_criteria": {}},
        )
        with self.assertRaises(NotImplementedError) as caught:
            MotionRetargeterCfg(
                robot="franka.yml", tool_pose_criteria={}, use_mpc=True
            )
        self.assertIn("[RUST_BLOCKED_ALGORITHM]", str(caught.exception))

    def test_api_contract_harness_symbol_checks_pass(self) -> None:
        runner = api_contract.ContractRunner(
            SURFACE,
            REGISTRY,
            surface_path=TESTS_DIR / "api_surface.json",
            registry_path=TESTS_DIR / "api_contract_registry.json",
            fake_root=None,
        )
        for module, expected_module, public_name in (
            (planner_module, "curobo.motion_planner", "MotionPlannerCfg"),
            (
                mpc_module,
                "curobo.model_predictive_control",
                "ModelPredictiveControlCfg",
            ),
            (retargeter_module, "curobo.motion_retargeter", "MotionRetargeterCfg"),
        ):
            with self.subTest(symbol=public_name):
                actual_name = f"curobo_py.{expected_module.split('.', 1)[1]}"
                unit = runner.units[actual_name]
                result = api_contract.ModuleResult(
                    actual_module=actual_name,
                    expected_module=expected_module,
                    short=actual_name.split(".", 1)[1],
                    expected_all=list(unit["all"]),
                    expected_symbol_count=len(unit["all"]),
                    expected_member_count=api_contract._expected_member_count(unit),
                    content=False,
                )
                runner.shape_ok[("symbol", actual_name, public_name)] = True
                module_obj = importlib.import_module(actual_name)
                record = SURFACE["symbols"][f"{expected_module}.{public_name}"]
                runner._check_symbol(
                    actual_name,
                    public_name,
                    getattr(module_obj, public_name),
                    record,
                    result,
                )
                self.assertEqual(result.failures, [], msg="\n".join(result.failures))


class MotionPlannerCfgTests(unittest.TestCase):
    def test_create_defaults_without_solver_construction(self) -> None:
        cfg = MotionPlannerCfg.create(robot="franka.yml")
        self.assertIsInstance(cfg, MotionPlannerCfg)
        self.assertIsInstance(cfg.ik_solver_config, IKSolverCfg)
        self.assertIsInstance(cfg.trajopt_solver_config, TrajOptSolverCfg)
        self.assertIsInstance(cfg.prm_graph_planner_config, PRMGraphPlannerCfg)
        self.assertIsNone(cfg.rrt_graph_planner_config)
        self.assertIsNone(cfg.scene_collision_cfg)
        self.assertEqual(cfg.device_cfg, DeviceCfg())
        self.assertEqual(cfg.graph_planner_algorithm, "prm")
        self.assertTrue(cfg.fit_graph_seed_to_bspline)
        self.assertTrue(cfg.always_run_trajopt)
        self.assertTrue(cfg.run_trajopt_on_graph_seed)
        self.assertTrue(cfg.enable_trajopt)
        self.assertFalse(hasattr(cfg, "plan_pose"))
        self.assertFalse(hasattr(cfg, "solve_pose"))

        ik = cfg.ik_solver_config
        self.assertEqual(ik.robot_config.kinematics.dof, 7)
        self.assertEqual(ik.robot_config.kinematics.tool_frames, ["panda_hand"])
        self.assertEqual(ik.max_batch_size, 1)
        self.assertFalse(ik.multi_env)
        self.assertEqual(ik.max_goalset, 1)
        self.assertEqual(ik.num_seeds, 32)
        _assert_close(self, ik.position_tolerance, 0.005)
        _assert_close(self, ik.orientation_tolerance, 0.05)
        _assert_close(self, ik.optimizer_collision_activation_distance, 0.0025)
        self.assertTrue(ik.self_collision_check)
        self.assertTrue(ik.use_cuda_graph)
        self.assertEqual(ik.random_seed, 123)
        self.assertFalse(ik.store_debug)
        self.assertEqual(
            [(opt.solver_name, opt.num_iters) for opt in ik.optimizer_configs],
            [("lbfgs", 80)],
        )
        _assert_close(self, ik.position_rank_weight, 200.0)
        _assert_close(self, ik.orientation_rank_weight, 20.0)
        _assert_close(self, ik.cspace_rank_weight, 5.0)
        self.assertTrue(
            ik.metrics_rollout_config.transition_model_cfg.compute_inverse_dynamics
        )

        traj = cfg.trajopt_solver_config
        self.assertIs(traj.robot_config, ik.robot_config)
        self.assertEqual(traj.num_seeds, 4)
        _assert_close(self, traj.position_tolerance, 0.005)
        _assert_close(self, traj.orientation_tolerance, 0.05)
        _assert_close(self, traj.optimizer_collision_activation_distance, 0.0025)
        self.assertTrue(traj.self_collision_check)
        self.assertTrue(traj.use_cuda_graph)
        self.assertEqual(traj.random_seed, 123)
        _assert_close(self, traj.interpolation_dt, 0.025)
        self.assertEqual(traj.interpolation_buffer_size, 1024)
        self.assertTrue(traj.enable_timeopt)
        self.assertTrue(traj.enable_inverse_dynamics)
        self.assertEqual(traj.num_knots, 16)
        self.assertEqual(traj.spline_layout.control_space, ControlSpace.BSPLINE_3)
        self.assertEqual(cfg.num_knots, 16)
        self.assertEqual(cfg.spline_layout, traj.spline_layout)
        self.assertEqual(cfg.native_horizon, traj.native_horizon)
        self.assertEqual(traj.native_horizon, 81)
        self.assertEqual(
            [(opt.solver_name, opt.num_iters) for opt in traj.optimizer_configs],
            [("lbfgs", 50)],
        )

        prm = cfg.prm_graph_planner_config
        self.assertEqual(prm.max_nodes, 20000)
        _assert_close(self, prm.exploration_radius, 1.05)
        self.assertEqual(prm.new_nodes_per_iteration, 20)
        self.assertEqual(prm.max_path_finding_iterations, 10)
        self.assertEqual(prm.min_finetune_iterations, 2)
        self.assertTrue(prm.use_default_position_heuristic)
        self.assertEqual(prm.neighbors_per_node, 10)
        self.assertEqual(prm.sampler_buffer_size, 2000)
        self.assertFalse(prm.connect_terminal_nodes_with_nearest)
        _assert_close(self, prm.exploration_radius_growth_factor, 1.05)
        _assert_close(self, prm.neighbors_per_node_growth_factor, 1.05)
        _assert_close(self, prm.new_nodes_per_iteration_growth_factor, 1.05)
        self.assertEqual(prm.ellipsoid_projection_method, "householder")
        self.assertEqual(prm.graph_path_finder_seed, 42)
        resources = prm.resources_config
        self.assertIsInstance(resources, GraphPlannerResourcesCfg)
        self.assertEqual(resources.feasibility_buffer_size, 2000)
        self.assertEqual(resources.steer_buffer_size, 5000)
        _assert_close(self, resources.cspace_similarity_threshold, 0.005)
        self.assertEqual(resources.sample_rejection_ratio, 10)
        self.assertEqual(resources.sampler_seed, 0)
        self.assertTrue(resources.use_cuda_graph_for_rollout)
        self.assertIsNone(resources.scene_collision_cfg)
        self.assertEqual(resources.device_cfg, DeviceCfg())
        self.assertEqual(prm.feasibility_buffer_size, 2000)
        self.assertEqual(prm.steer_buffer_size, 5000)
        _assert_close(self, prm.cspace_similarity_threshold, 0.005)
        self.assertEqual(prm.sample_rejection_ratio, 10)
        self.assertEqual(prm.sampler_seed, 0)
        self.assertTrue(prm.use_cuda_graph_for_rollout)
        self.assertIs(prm.rollout_config, resources.rollout_config)
        self.assertIs(prm.scene_collision_cfg, None)
        self.assertEqual(prm.device_cfg, DeviceCfg())
        rollout = resources.rollout_config
        self.assertEqual(
            rollout.transition_model_cfg.control_space, ControlSpace.POSITION
        )
        self.assertTrue(rollout.transition_model_cfg.compute_inverse_dynamics)
        self.assertIn("constraint_cfg", rollout.data)

    def test_create_maps_all_prm_parameters(self) -> None:
        robot_data = _franka_dict()
        ik_optimizer = _task_with(
            "ik/lbfgs_ik.yml",
            lambda d: d["optimizer"].__setitem__("num_iters", 96),
        )
        ik_transition = _task_with(
            "ik/transition_ik.yml",
            lambda d: d["transition_model_cfg"].__setitem__("vel_scale", 0.7),
        )
        metrics = _task_with(
            "metrics_base.yml",
            lambda d: d["rollout"]["convergence_cfg"]["tool_pose_cfg"].__setitem__(
                "weight", [2.0, 3.0]
            ),
        )
        trajopt_optimizer = _task_with(
            "trajopt/lbfgs_bspline_trajopt.yml",
            lambda d: d["optimizer"].__setitem__("num_iters", 75),
        )
        trajopt_transition = _task_with(
            "trajopt/transition_bspline_trajopt.yml",
            lambda d: d["transition_model_cfg"].__setitem__("vel_scale", 0.6),
        )
        graph_planner = _task_with(
            "graph_planner/exact_graph_planner.yml",
            lambda d: d["graph_planner"].__setitem__("max_nodes", 12345),
        )
        graph_resources = _task_with(
            "graph_planner/resources.yml",
            lambda d: d["graph_planner_resources"].__setitem__("sampler_seed", 77),
        )
        graph_rollout = _task_with(
            "metrics_base.yml",
            lambda d: d["rollout"]["convergence_cfg"][
                "start_cspace_dist_cfg"
            ].__setitem__("weight", 0.5),
        )
        graph_transition = _task_with(
            "graph_planner/transition_graph_planner.yml",
            lambda d: d["transition_model_cfg"].__setitem__("vel_scale", 0.5),
        )
        scene = _load_scene("collision_table.yml")
        ik_metrics = _task_with(
            "metrics_base.yml",
            lambda d: d["rollout"]["convergence_cfg"]["tool_pose_cfg"].__setitem__(
                "weight", [4.0, 5.0]
            ),
        )
        trajopt_metrics = _task_with(
            "metrics_base.yml",
            lambda d: d["rollout"]["convergence_cfg"]["tool_pose_cfg"].__setitem__(
                "weight", [6.0, 7.0]
            ),
        )

        cfg = MotionPlannerCfg.create(
            robot=robot_data,
            ik_optimizer_configs=[ik_optimizer],
            ik_transition_model=ik_transition,
            metrics_rollout=metrics,
            trajopt_optimizer_configs=[trajopt_optimizer],
            trajopt_transition_model=trajopt_transition,
            graph_planner_config=graph_planner,
            graph_planner_resources_config=graph_resources,
            graph_planner_rollout=graph_rollout,
            graph_planner_transition_model=graph_transition,
            scene_model=scene,
            collision_cache={"cuboid": 3, "mesh": 1},
            self_collision_check=False,
            device_cfg=DeviceCfg(device="metal"),
            num_ik_seeds=7,
            num_trajopt_seeds=3,
            position_tolerance=0.01,
            orientation_tolerance=0.1,
            use_cuda_graph=False,
            random_seed=9,
            optimizer_collision_activation_distance=0.02,
            store_debug=False,
            transition_model_config_instance_type=RobotStateTransitionCfg,
            cost_manager_config_instance_type=RobotCostManagerCfg,
            max_batch_size=4,
            multi_env=True,
            max_goalset=3,
            interpolation_dt=0.05,
            interpolation_buffer_size=2048,
            ik_position_rank_weight=5.0,
            ik_orientation_rank_weight=0.5,
            ik_cspace_rank_weight=0.25,
            graph_planner_algorithm="prm",
            rrt_planner_config=None,
            fit_graph_seed_to_bspline=False,
            always_run_trajopt=False,
            run_trajopt_on_graph_seed=False,
            enable_trajopt=False,
            ik_metrics_rollout=ik_metrics,
            trajopt_metrics_rollout=trajopt_metrics,
            enable_timeopt=False,
            num_knots=20,
            enable_inverse_dynamics=False,
        )
        self.assertEqual(cfg.device_cfg.device, "metal")
        self.assertEqual(cfg.graph_planner_algorithm, "prm")
        self.assertFalse(cfg.fit_graph_seed_to_bspline)
        self.assertFalse(cfg.always_run_trajopt)
        self.assertFalse(cfg.run_trajopt_on_graph_seed)
        self.assertFalse(cfg.enable_trajopt)
        self.assertEqual(cfg.num_knots, 20)
        self.assertEqual(cfg.spline_layout.num_knots, 20)
        self.assertEqual(cfg.native_horizon, cfg.trajopt_solver_config.native_horizon)

        ik = cfg.ik_solver_config
        traj = cfg.trajopt_solver_config
        self.assertIs(traj.robot_config, ik.robot_config)
        self.assertEqual(ik.robot_config.kinematics.dof, 7)
        self.assertEqual(ik.robot_config.kinematics.generator_config.num_envs, 4)
        self.assertEqual(ik.optimizer_configs[0].num_iters, 96)
        self.assertEqual(traj.optimizer_configs[0].num_iters, 75)
        _assert_close(
            self,
            ik.metrics_rollout_config.transition_model_cfg.vel_scale,
            0.7,
        )
        _assert_close(
            self,
            traj.metrics_rollout_config.transition_model_cfg.vel_scale,
            0.6,
        )
        self.assertEqual(
            ik.metrics_rollout_config.data["convergence_cfg"]["tool_pose_cfg"]["weight"],
            [4.0, 5.0],
        )
        self.assertEqual(
            traj.metrics_rollout_config.data["convergence_cfg"]["tool_pose_cfg"][
                "weight"
            ],
            [6.0, 7.0],
        )
        metrics_only = MotionPlannerCfg.create(
            robot="franka.yml", metrics_rollout=metrics
        )
        self.assertEqual(
            metrics_only.ik_solver_config.metrics_rollout_config.data[
                "convergence_cfg"
            ]["tool_pose_cfg"]["weight"],
            [2.0, 3.0],
        )
        self.assertEqual(
            metrics_only.trajopt_solver_config.metrics_rollout_config.data[
                "convergence_cfg"
            ]["tool_pose_cfg"]["weight"],
            [2.0, 3.0],
        )
        self.assertEqual(ik.max_batch_size, 4)
        self.assertTrue(ik.multi_env)
        self.assertEqual(ik.max_goalset, 3)
        self.assertEqual(ik.num_seeds, 7)
        _assert_close(self, ik.position_tolerance, 0.01)
        _assert_close(self, ik.orientation_tolerance, 0.1)
        self.assertFalse(ik.use_cuda_graph)
        self.assertEqual(ik.random_seed, 9)
        _assert_close(self, ik.optimizer_collision_activation_distance, 0.02)
        self.assertFalse(ik.self_collision_check)
        _assert_close(self, ik.position_rank_weight, 5.0)
        _assert_close(self, ik.orientation_rank_weight, 0.5)
        _assert_close(self, ik.cspace_rank_weight, 0.25)
        self.assertEqual(ik.device_cfg.device, "metal")
        self.assertFalse(
            ik.metrics_rollout_config.transition_model_cfg.compute_inverse_dynamics
        )
        for rollout in ik.optimizer_rollout_configs:
            self.assertFalse(rollout.transition_model_cfg.compute_inverse_dynamics)
            self.assertEqual(
                rollout.data["constraint_cfg"]["scene_collision_cfg"][
                    "activation_distance"
                ],
                0.02,
            )
            self.assertEqual(
                rollout.data["constraint_cfg"]["self_collision_cfg"]["weight"], 0.0
            )
        self.assertEqual(
            ik.metrics_rollout_config.data["constraint_cfg"]["self_collision_cfg"][
                "weight"
            ],
            0.0,
        )
        self.assertEqual(traj.max_batch_size, 4)
        self.assertTrue(traj.multi_env)
        self.assertEqual(traj.max_goalset, 3)
        self.assertEqual(traj.num_seeds, 3)
        _assert_close(self, traj.position_tolerance, 0.01)
        _assert_close(self, traj.orientation_tolerance, 0.1)
        self.assertFalse(traj.use_cuda_graph)
        self.assertEqual(traj.random_seed, 9)
        _assert_close(self, traj.optimizer_collision_activation_distance, 0.02)
        self.assertFalse(traj.self_collision_check)
        _assert_close(self, traj.interpolation_dt, 0.05)
        self.assertEqual(traj.interpolation_buffer_size, 2048)
        self.assertFalse(traj.enable_timeopt)
        self.assertFalse(traj.enable_inverse_dynamics)
        self.assertEqual(traj.num_knots, 20)
        self.assertEqual(traj.device_cfg.device, "metal")
        self.assertFalse(
            traj.metrics_rollout_config.transition_model_cfg.compute_inverse_dynamics
        )
        for rollout in traj.optimizer_rollout_configs:
            self.assertFalse(rollout.transition_model_cfg.compute_inverse_dynamics)
            self.assertEqual(
                rollout.data["constraint_cfg"]["scene_collision_cfg"][
                    "activation_distance"
                ],
                0.02,
            )
            self.assertEqual(
                rollout.data["constraint_cfg"]["self_collision_cfg"]["weight"], 0.0
            )

        self.assertIsInstance(cfg.scene_collision_cfg, SceneCollisionCfg)
        self.assertEqual(cfg.scene_collision_cfg.scene_model, scene)
        self.assertEqual(cfg.scene_collision_cfg.cache, {"cuboid": 3, "mesh": 1})
        self.assertEqual(cfg.scene_collision_cfg.num_envs, 4)
        self.assertEqual(cfg.scene_collision_cfg.device_cfg.device, "metal")

        prm = cfg.prm_graph_planner_config
        self.assertEqual(prm.max_nodes, 12345)
        self.assertEqual(prm.resources_config.sampler_seed, 77)
        self.assertEqual(
            prm.resources_config.rollout_config.data["convergence_cfg"][
                "start_cspace_dist_cfg"
            ]["weight"],
            0.5,
        )
        _assert_close(
            self,
            prm.resources_config.rollout_config.transition_model_cfg.vel_scale,
            0.5,
        )
        self.assertFalse(prm.use_cuda_graph_for_rollout)
        self.assertFalse(prm.resources_config.use_cuda_graph_for_rollout)
        self.assertFalse(
            prm.resources_config.rollout_config.transition_model_cfg.compute_inverse_dynamics
        )
        self.assertEqual(
            prm.resources_config.rollout_config.data["constraint_cfg"][
                "self_collision_cfg"
            ]["weight"],
            0.0,
        )
        self.assertEqual(prm.device_cfg.device, "metal")
        prm.use_cuda_graph_for_rollout = True
        self.assertTrue(prm.resources_config.use_cuda_graph_for_rollout)
        self.assertTrue(prm.use_cuda_graph_for_rollout)

    def test_create_rrt_mode_and_rrt_planner_config(self) -> None:
        rrt_planner = {
            "max_iterations": 5,
            "failure_extension_iterations": 2,
            "samples_per_iteration": 4,
            "max_nodes_per_tree": 32,
            "shortcut_path_capacity": 8,
        }
        resources = _task_with(
            "graph_planner/resources.yml",
            lambda d: d["graph_planner_resources"].__setitem__("steer_buffer_size", 444),
        )
        graph_rollout = _task_with(
            "metrics_base.yml",
            lambda d: d["rollout"]["convergence_cfg"][
                "start_cspace_dist_cfg"
            ].__setitem__("weight", 0.25),
        )
        graph_transition = _task_with(
            "graph_planner/transition_graph_planner.yml",
            lambda d: d["transition_model_cfg"].__setitem__("vel_scale", 0.4),
        )
        cfg = MotionPlannerCfg.create(
            robot="franka.yml",
            graph_planner_algorithm="rrt",
            rrt_planner_config=rrt_planner,
            graph_planner_resources_config=resources,
            graph_planner_rollout=graph_rollout,
            graph_planner_transition_model=graph_transition,
            use_cuda_graph=False,
        )
        self.assertEqual(cfg.graph_planner_algorithm, "rrt")
        self.assertIsNone(cfg.prm_graph_planner_config)
        self.assertIsInstance(cfg.rrt_graph_planner_config, RRTGraphPlannerCfg)
        rrt_cfg = cfg.rrt_graph_planner_config
        self.assertEqual(rrt_cfg.planner_config.max_iterations, 5)
        self.assertEqual(rrt_cfg.planner_config.failure_extension_iterations, 2)
        self.assertEqual(rrt_cfg.planner_config.samples_per_iteration, 4)
        self.assertEqual(rrt_cfg.planner_config.max_nodes_per_tree, 32)
        self.assertEqual(rrt_cfg.planner_config.shortcut_path_capacity, 8)
        self.assertIsInstance(rrt_cfg.resources_config, GraphPlannerResourcesCfg)
        self.assertEqual(rrt_cfg.resources_config.steer_buffer_size, 444)
        self.assertFalse(rrt_cfg.resources_config.use_cuda_graph_for_rollout)
        rollout = rrt_cfg.resources_config.rollout_config
        self.assertEqual(
            rollout.data["convergence_cfg"]["start_cspace_dist_cfg"]["weight"], 0.25
        )
        _assert_close(self, rollout.transition_model_cfg.vel_scale, 0.4)
        self.assertFalse(rollout.transition_model_cfg.compute_inverse_dynamics)
        constraint = rollout.data["constraint_cfg"]
        self.assertFalse(constraint["scene_collision_cfg"]["convert_to_binary"])
        self.assertFalse(constraint["self_collision_cfg"]["convert_to_binary"])

        override_graph = _task_with(
            "graph_planner/exact_graph_planner.yml",
            lambda d: d["graph_planner"].update(
                {"sampler_seed": 1234, "feasibility_buffer_size": 777}
            ),
        )
        cfg_overrides = MotionPlannerCfg.create(
            robot="franka.yml", graph_planner_config=override_graph
        )
        self.assertEqual(
            cfg_overrides.prm_graph_planner_config.resources_config.sampler_seed, 1234
        )
        self.assertEqual(
            cfg_overrides.prm_graph_planner_config.resources_config.feasibility_buffer_size,
            777,
        )

        default_rrt = MotionPlannerCfg.create(
            robot="franka.yml", graph_planner_algorithm="rrt"
        )
        self.assertEqual(default_rrt.rrt_graph_planner_config.planner_config, BiRRTConfig())
        _assert_close(
            self,
            default_rrt.rrt_graph_planner_config.planner_config.max_extension_distance,
            1.24,
        )
        explicit = BiRRTConfig(
            samples_per_iteration=4,
            failure_extension_iterations=2,
            max_iterations=4,
            max_nodes_per_tree=64,
        )
        cfg_explicit = MotionPlannerCfg.create(
            robot="franka.yml",
            graph_planner_algorithm="rrt",
            rrt_planner_config=explicit,
        )
        self.assertIs(
            cfg_explicit.rrt_graph_planner_config.planner_config, explicit
        )

        with self.assertRaises(ValueError):
            MotionPlannerCfg.create(robot="franka.yml", graph_planner_algorithm="bogus")
        with self.assertRaises(ValueError):
            MotionPlannerCfg.create(
                robot="franka.yml",
                graph_planner_algorithm="prm",
                rrt_planner_config=rrt_planner,
            )
        with self.assertRaises(ValueError):
            MotionPlannerCfg.create(
                robot="franka.yml",
                graph_planner_algorithm="rrt",
                graph_planner_config=_task_with(
                    "graph_planner/exact_graph_planner.yml",
                    lambda d: d["graph_planner"].__setitem__("max_nodes", 100),
                ),
            )
        with self.assertRaises(TypeError):
            MotionPlannerCfg.create(
                robot="franka.yml",
                graph_planner_algorithm="rrt",
                rrt_planner_config={"unknown_field": 1},
            )
        with self.assertRaises((TypeError, ValueError)):
            MotionPlannerCfg.create(
                robot="franka.yml",
                graph_planner_algorithm="rrt",
                rrt_planner_config="invalid",
            )
        with self.assertRaises(ValueError):
            MotionPlannerCfg.create(
                robot="franka.yml",
                graph_planner_algorithm="rrt",
                rrt_planner_config={"max_iterations": 0},
            )
        with self.assertRaises(NotImplementedError) as caught:
            MotionPlannerCfg.create(
                robot="franka.yml",
                graph_planner_algorithm="rrt",
                rrt_planner_config={"profile_cuda_events": True},
            )
        self.assertIn("[CUDA_ONLY]", str(caught.exception))
        with self.assertRaises(NotImplementedError) as caught:
            MotionPlannerCfg.create(
                robot="franka.yml",
                graph_planner_algorithm="rrt",
                rrt_planner_config={"sample_projection": {"enabled": True}},
            )
        self.assertIn("[RUST_BLOCKED_ALGORITHM]", str(caught.exception))

    def test_create_seed_and_scene_variants(self) -> None:
        cfg_batch = MotionPlannerCfg.create(robot="franka.yml", max_batch_size=2)
        self.assertEqual(cfg_batch.ik_solver_config.num_seeds, 16)
        self.assertEqual(cfg_batch.trajopt_solver_config.num_seeds, 2)
        cfg_single = MotionPlannerCfg.create(robot="franka.yml")
        self.assertEqual(cfg_single.ik_solver_config.num_seeds, 32)
        self.assertEqual(cfg_single.trajopt_solver_config.num_seeds, 4)
        cfg_explicit = MotionPlannerCfg.create(
            robot="franka.yml",
            max_batch_size=4,
            num_ik_seeds=9,
            num_trajopt_seeds=5,
        )
        self.assertEqual(cfg_explicit.ik_solver_config.num_seeds, 9)
        self.assertEqual(cfg_explicit.trajopt_solver_config.num_seeds, 5)

        cfg_cache = MotionPlannerCfg.create(
            robot="franka.yml", collision_cache={"cuboid": 2}
        )
        self.assertIsNotNone(cfg_cache.scene_collision_cfg)
        self.assertIsNone(cfg_cache.scene_collision_cfg.scene_model)
        self.assertEqual(cfg_cache.scene_collision_cfg.cache, {"cuboid": 2})
        self.assertEqual(cfg_cache.scene_collision_cfg.num_envs, 1)
        cfg_multi = MotionPlannerCfg.create(
            robot="franka.yml", multi_env=True, max_batch_size=2
        )
        self.assertIsNotNone(cfg_multi.scene_collision_cfg)
        self.assertEqual(cfg_multi.scene_collision_cfg.num_envs, 2)
        self.assertIsNone(cfg_multi.scene_collision_cfg.cache)

        scene = _load_scene("collision_table.yml")
        cfg_scene = MotionPlannerCfg.create(
            robot="franka.yml", scene_model="collision_table.yml"
        )
        self.assertEqual(cfg_scene.scene_collision_cfg.scene_model, scene)
        cfg_list = MotionPlannerCfg.create(
            robot="franka.yml",
            scene_model=[scene, scene],
            multi_env=True,
            max_batch_size=2,
        )
        self.assertEqual(len(cfg_list.scene_collision_cfg.scene_model), 2)
        self.assertEqual(cfg_list.scene_collision_cfg.num_envs, 2)
        with self.assertRaises(ValueError):
            MotionPlannerCfg.create(
                robot="franka.yml",
                scene_model=[scene],
                multi_env=True,
                max_batch_size=2,
            )
        with self.assertRaises(ValueError):
            MotionPlannerCfg.create(robot="franka.yml", scene_model=[])

        rank = MotionPlannerCfg.create(
            robot="franka.yml",
            position_tolerance=0.01,
            orientation_tolerance=0.1,
        )
        _assert_close(self, rank.ik_solver_config.position_rank_weight, 100.0)
        _assert_close(self, rank.ik_solver_config.orientation_rank_weight, 10.0)

    def test_create_accepts_t5_collision_cache_keys(self) -> None:
        cache = {
            "cuboid": 1,
            "mesh": 1,
            "capsule": 1,
            "cylinder": 1,
            "sphere": 1,
            "voxel": 1,
        }
        cfg = MotionPlannerCfg.create(robot="franka.yml", collision_cache=cache)
        self.assertIsInstance(cfg.scene_collision_cfg, SceneCollisionCfg)
        self.assertEqual(cfg.scene_collision_cfg.cache, cache)
        sphere_cfg = MotionPlannerCfg.create(
            robot="franka.yml", collision_cache={"sphere": 4}
        )
        self.assertIsInstance(sphere_cfg.scene_collision_cfg, SceneCollisionCfg)
        self.assertEqual(sphere_cfg.scene_collision_cfg.cache, {"sphere": 4})
        with self.assertRaises(ValueError):
            MotionPlannerCfg.create(
                robot="franka.yml", collision_cache={"unknown": 1}
            )

    def test_create_accepts_robot_variants(self) -> None:
        data = _franka_dict()
        robot_cfg = RobotCfg.create(copy.deepcopy(data))
        absolute = str(content.get_robot_path("franka.yml"))
        for robot in ("franka.yml", absolute, data, robot_cfg):
            with self.subTest(robot_type=type(robot).__name__):
                cfg = MotionPlannerCfg.create(robot=robot)
                self.assertEqual(cfg.ik_solver_config.robot_config.kinematics.dof, 7)
                self.assertEqual(
                    cfg.trajopt_solver_config.robot_config.kinematics.dof, 7
                )

    def test_create_rejects_invalid_and_unsupported_inputs(self) -> None:
        invalid_values = [
            {"position_tolerance": 0.0},
            {"position_tolerance": -0.1},
            {"position_tolerance": float("nan")},
            {"orientation_tolerance": 0.0},
            {"orientation_tolerance": float("inf")},
            {"num_ik_seeds": 0},
            {"num_ik_seeds": True},
            {"num_trajopt_seeds": 0},
            {"max_batch_size": 0},
            {"max_goalset": 0},
            {"self_collision_check": 1},
            {"use_cuda_graph": "false"},
            {"random_seed": -1},
            {"optimizer_collision_activation_distance": -0.1},
            {"interpolation_dt": 0.0},
            {"interpolation_dt": float("nan")},
            {"interpolation_buffer_size": 0},
            {"ik_position_rank_weight": -1.0},
            {"ik_orientation_rank_weight": float("nan")},
            {"ik_cspace_rank_weight": -0.1},
            {"fit_graph_seed_to_bspline": 1},
            {"always_run_trajopt": "yes"},
            {"run_trajopt_on_graph_seed": 0},
            {"enable_trajopt": 1},
            {"enable_timeopt": 0},
            {"enable_inverse_dynamics": 1},
            {"num_knots": 11},
            {"num_knots": 1025},
            {"num_knots": True},
            {"device_cfg": {}},
            {"collision_cache": {"cuboid": -1}},
            {"collision_cache": "cuboid"},
            {"collision_cache": {"unknown": 1}},
            {"scene_model": 5},
            {"optimizer_configs": []},
            {"ik_optimizer_configs": []},
            {"ik_optimizer_configs": "ik/lbfgs_ik.yml"},
            {"trajopt_optimizer_configs": "trajopt/lbfgs_bspline_trajopt.yml"},
            {"metrics_rollout": {"no_rollout": {}}},
            {"ik_transition_model": {"no_transition": {}}},
            {"trajopt_transition_model": {"no_transition": {}}},
            {"graph_planner_config": {"no_graph_planner": {}}},
            {"graph_planner_resources_config": {"unknown_resource": 1}},
            {"graph_planner_rollout": {"no_rollout": {}}},
            {"graph_planner_transition_model": {"no_transition": {}}},
        ]
        for kwargs in invalid_values:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((TypeError, ValueError, FileNotFoundError)):
                    MotionPlannerCfg.create(robot="franka.yml", **kwargs)
        with self.assertRaises(NotImplementedError):
            MotionPlannerCfg.create(robot="franka.yml", store_debug=True)

        class CustomTransition(RobotStateTransitionCfg):
            pass

        class CustomCost(RobotCostManagerCfg):
            pass

        for kwargs in (
            {"transition_model_config_instance_type": CustomTransition},
            {"transition_model_config_instance_type": object},
            {"cost_manager_config_instance_type": CustomCost},
            {"cost_manager_config_instance_type": object},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(NotImplementedError) as caught:
                    MotionPlannerCfg.create(robot="franka.yml", **kwargs)
                self.assertIn("[OUT_OF_SCOPE_INTERNALS]", str(caught.exception))
        with self.assertRaises(ValueError):
            MotionPlannerCfg.create(
                robot="franka.yml", transition_model_config_instance_type=5
            )
        with self.assertRaises(TypeError):
            MotionPlannerCfg.create(robot="franka.yml", unknown_parameter=1)
        with self.assertRaises(TypeError):
            MotionPlannerCfg.create()
        with self.assertRaises(FileNotFoundError):
            MotionPlannerCfg.create(robot="unknown_robot.yml")
        with self.assertRaises(ValueError):
            MotionPlannerCfg.create(robot={"bad": 1})
        with self.assertRaises(ValueError):
            MotionPlannerCfg.create(robot=123)
        with self.assertRaises(FileNotFoundError):
            MotionPlannerCfg.create(
                robot="franka.yml", scene_model="missing_scene.yml"
            )

    def test_create_resolves_robot_through_t12(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "copied_franka.yml"
            target.write_bytes(content.get_robot_path("franka.yml").read_bytes())
            from unittest import mock

            from curobo_py import kinematics as kinematics_module

            with mock.patch.object(
                kinematics_module, "get_robot_path", return_value=target
            ) as resolver:
                cfg = MotionPlannerCfg.create(robot="copied_franka.yml")
                resolver.assert_called_once_with("copied_franka.yml")
                self.assertEqual(
                    cfg.ik_solver_config.robot_config.kinematics.tool_frames,
                    ["panda_hand"],
                )

    def test_direct_dataclass_validation(self) -> None:
        cfg = MotionPlannerCfg.create(robot="franka.yml")
        rrt = cfg.rrt_graph_planner_config
        self.assertIsNone(rrt)
        rrt_cfg = MotionPlannerCfg.create(
            robot="franka.yml", graph_planner_algorithm="rrt"
        ).rrt_graph_planner_config
        invalid_replaces = [
            {"device_cfg": {}},
            {"scene_collision_cfg": {}},
            {"ik_solver_config": object()},
            {"trajopt_solver_config": object()},
            {"graph_planner_algorithm": "bogus"},
            {"fit_graph_seed_to_bspline": 1},
            {"always_run_trajopt": "yes"},
            {"run_trajopt_on_graph_seed": 0},
            {"enable_trajopt": 1},
            {"rrt_graph_planner_config": rrt_cfg},
            {"graph_planner_algorithm": "rrt", "prm_graph_planner_config": cfg.prm_graph_planner_config},
            {"graph_planner_algorithm": "prm", "rrt_graph_planner_config": rrt_cfg},
            {"prm_graph_planner_config": object()},
        ]
        for kwargs in invalid_replaces:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    dataclasses.replace(cfg, **kwargs)
        rrt_cfg2 = dataclasses.replace(
            cfg,
            graph_planner_algorithm="rrt",
            prm_graph_planner_config=None,
            rrt_graph_planner_config=rrt_cfg,
        )
        self.assertEqual(rrt_cfg2.graph_planner_algorithm, "rrt")


class MPCSolverCfgTests(unittest.TestCase):
    def test_create_defaults_without_solver_construction(self) -> None:
        cfg = ModelPredictiveControlCfg.create(robot="franka.yml")
        self.assertIsInstance(cfg, MPCSolverCfg)
        self.assertIsInstance(cfg.core_cfg, SolverCoreCfg)
        self.assertIsInstance(cfg.robot_config, RobotCfg)
        self.assertEqual(cfg.robot_config.kinematics.dof, 7)
        self.assertEqual(cfg.max_batch_size, 1)
        self.assertFalse(cfg.multi_env)
        self.assertEqual(cfg.max_goalset, 1)
        self.assertEqual(cfg.num_seeds, 1)
        _assert_close(self, cfg.position_tolerance, 0.005)
        _assert_close(self, cfg.orientation_tolerance, 0.05)
        _assert_close(self, cfg.optimizer_collision_activation_distance, 0.01)
        _assert_close(self, cfg.non_terminal_tool_pose_weight_factor, 0.0)
        self.assertTrue(cfg.self_collision_check)
        self.assertEqual(cfg.interpolation_steps, 4)
        _assert_close(self, cfg.optimization_dt, 0.02)
        self.assertEqual(cfg.warm_start_optimization_num_iters, 200)
        self.assertEqual(cfg.cold_start_optimization_num_iters, 300)
        self.assertTrue(cfg.use_deceleration_on_failure)
        self.assertIsNone(cfg.deceleration_time)
        self.assertEqual(cfg.deceleration_profile, "exponential")
        _assert_close(self, cfg.max_deceleration_time, 2.0)
        self.assertIsNone(cfg.rrt_graph_planner_config)
        self.assertEqual(cfg.device_cfg, DeviceCfg())
        self.assertTrue(cfg.use_cuda_graph)
        self.assertEqual(cfg.random_seed, 123)
        self.assertFalse(cfg.store_debug)
        self.assertIsNone(cfg.scene_collision_cfg)
        self.assertEqual(
            [(opt.solver_name, opt.num_iters) for opt in cfg.optimizer_configs],
            [("lbfgs", 50)],
        )
        self.assertEqual(len(cfg.optimizer_rollout_configs), 1)
        for rollout in cfg.optimizer_rollout_configs:
            self.assertIs(
                rollout.transition_model_cfg, cfg.core_cfg.transition_model_cfg
            )
            self.assertIs(rollout.robot_config, cfg.robot_config)
        transition = cfg.metrics_rollout_config.transition_model_cfg
        self.assertEqual(transition.control_space, ControlSpace.BSPLINE_3)
        self.assertEqual(transition.n_knots, 16)
        self.assertEqual(transition.interpolation_steps, 4)
        _assert_close(self, transition.dt_traj_params.base_dt, 0.02)
        _assert_close(self, transition.dt_traj_params.max_dt, 0.02)
        _assert_close(self, transition.dt_traj_params.base_ratio, 1.0)
        self.assertEqual(transition.spline_layout.num_knots, 16)
        self.assertFalse(hasattr(cfg, "optimize_next_action"))

    def test_create_maps_all_parameters(self) -> None:
        optimizer = _task_with(
            "mpc/lbfgs_mpc.yml",
            lambda d: d["optimizer"].__setitem__("num_iters", 75),
        )
        metrics = _task_with(
            "metrics_base.yml",
            lambda d: d["rollout"]["convergence_cfg"]["tool_pose_cfg"].__setitem__(
                "weight", [2.0, 3.0]
            ),
        )
        transition = _task_with(
            "mpc/transition_bspline_mpc.yml",
            lambda d: d["transition_model_cfg"].__setitem__("vel_scale", 0.5),
        )
        graph_resources = _task_with(
            "graph_planner/resources.yml",
            lambda d: d["graph_planner_resources"].__setitem__("sampler_seed", 77),
        )
        graph_rollout = _task_with(
            "metrics_base.yml",
            lambda d: d["rollout"]["convergence_cfg"][
                "start_cspace_dist_cfg"
            ].__setitem__("weight", 0.25),
        )
        graph_transition = _task_with(
            "graph_planner/transition_graph_planner.yml",
            lambda d: d["transition_model_cfg"].__setitem__("vel_scale", 0.4),
        )
        rrt_planner = {
            "max_iterations": 5,
            "failure_extension_iterations": 2,
            "samples_per_iteration": 4,
            "max_nodes_per_tree": 32,
        }
        cfg = MPCSolverCfg.create(
            robot="franka.yml",
            optimizer_configs=[optimizer],
            metrics_rollout=metrics,
            transition_model=transition,
            scene_model="collision_table.yml",
            collision_cache={"cuboid": 3, "mesh": 1},
            self_collision_check=False,
            device_cfg=DeviceCfg(device="wgpu"),
            position_tolerance=0.01,
            orientation_tolerance=0.1,
            use_cuda_graph=False,
            random_seed=9,
            optimizer_collision_activation_distance=0.02,
            store_debug=False,
            override_optimizer_num_iters={"lbfgs": 100},
            transition_model_config_instance_type=RobotStateTransitionCfg,
            cost_manager_config_instance_type=RobotCostManagerCfg,
            optimization_dt=0.05,
            interpolation_steps=4,
            use_deceleration_on_failure=False,
            deceleration_time=0.5,
            deceleration_profile="exponential",
            max_deceleration_time=3.5,
            load_collision_spheres=False,
            num_control_points=20,
            squared_l2_regularization_weight=[1.0, 2.0, 3.0, 4.0, 5.0],
            warm_start_optimization_num_iters=111,
            cold_start_optimization_num_iters=222,
            max_batch_size=4,
            multi_env=True,
            max_goalset=3,
            use_graph_seed=True,
            graph_planner_resources_config=graph_resources,
            graph_planner_rollout=graph_rollout,
            graph_planner_transition_model=graph_transition,
            rrt_planner_config=rrt_planner,
            non_terminal_tool_pose_weight_factor=0.5,
        )
        self.assertEqual(cfg.device_cfg.device, "wgpu")
        self.assertFalse(cfg.use_cuda_graph)
        self.assertEqual(cfg.random_seed, 9)
        self.assertFalse(cfg.store_debug)
        self.assertEqual(cfg.max_batch_size, 4)
        self.assertTrue(cfg.multi_env)
        self.assertEqual(cfg.max_goalset, 3)
        self.assertEqual(cfg.num_seeds, 1)
        _assert_close(self, cfg.position_tolerance, 0.01)
        _assert_close(self, cfg.orientation_tolerance, 0.1)
        _assert_close(self, cfg.optimizer_collision_activation_distance, 0.02)
        _assert_close(self, cfg.non_terminal_tool_pose_weight_factor, 0.5)
        self.assertFalse(cfg.self_collision_check)
        self.assertEqual(cfg.interpolation_steps, 4)
        _assert_close(self, cfg.optimization_dt, 0.05)
        self.assertEqual(cfg.warm_start_optimization_num_iters, 111)
        self.assertEqual(cfg.cold_start_optimization_num_iters, 222)
        self.assertFalse(cfg.use_deceleration_on_failure)
        _assert_close(self, cfg.deceleration_time, 0.5)
        self.assertEqual(cfg.deceleration_profile, "exponential")
        _assert_close(self, cfg.max_deceleration_time, 3.5)
        self.assertEqual(cfg.optimizer_configs[0].num_iters, 100)
        optimizer_only = MPCSolverCfg.create(
            robot="franka.yml", optimizer_configs=[optimizer]
        )
        self.assertEqual(optimizer_only.optimizer_configs[0].num_iters, 75)
        self.assertEqual(optimizer_only.optimizer_configs[0].solver_name, "lbfgs")
        self.assertEqual(
            cfg.metrics_rollout_config.data["convergence_cfg"]["tool_pose_cfg"][
                "weight"
            ],
            [2.0, 3.0],
        )
        transition_cfg = cfg.metrics_rollout_config.transition_model_cfg
        _assert_close(self, transition_cfg.vel_scale, 0.5)
        _assert_close(self, transition_cfg.dt_traj_params.base_dt, 0.05)
        _assert_close(self, transition_cfg.dt_traj_params.max_dt, 0.05)
        _assert_close(self, transition_cfg.dt_traj_params.base_ratio, 1.0)
        self.assertEqual(transition_cfg.n_knots, 20)
        self.assertEqual(transition_cfg.interpolation_steps, 4)
        self.assertEqual(transition_cfg.spline_layout.num_knots, 20)
        self.assertEqual(
            cfg.optimizer_rollout_configs[0].data["cost_cfg"]["cspace_cfg"][
                "squared_l2_regularization_weight"
            ],
            [1.0, 2.0, 3.0, 4.0, 5.0],
        )
        for rollout in cfg.optimizer_rollout_configs:
            self.assertEqual(
                rollout.data["constraint_cfg"]["scene_collision_cfg"][
                    "activation_distance"
                ],
                0.02,
            )
            self.assertEqual(
                rollout.data["constraint_cfg"]["self_collision_cfg"]["weight"], 0.0
            )
        self.assertEqual(
            cfg.metrics_rollout_config.data["constraint_cfg"]["self_collision_cfg"][
                "weight"
            ],
            0.0,
        )
        self.assertIsNotNone(cfg.scene_collision_cfg)
        self.assertIn("cuboid", cfg.scene_collision_cfg.scene_model)
        self.assertEqual(cfg.scene_collision_cfg.cache, {"cuboid": 3, "mesh": 1})
        generator = cfg.robot_config.kinematics.generator_config
        self.assertFalse(generator.load_collision_spheres)
        self.assertIsNone(generator.collision_spheres)
        self.assertEqual(generator.collision_link_names, [])
        rrt_cfg = cfg.rrt_graph_planner_config
        self.assertIsInstance(rrt_cfg, RRTGraphPlannerCfg)
        self.assertEqual(rrt_cfg.planner_config.max_iterations, 5)
        self.assertEqual(rrt_cfg.planner_config.max_nodes_per_tree, 32)
        self.assertEqual(rrt_cfg.resources_config.sampler_seed, 77)
        self.assertEqual(
            rrt_cfg.resources_config.rollout_config.data["convergence_cfg"][
                "start_cspace_dist_cfg"
            ]["weight"],
            0.25,
        )
        _assert_close(
            self,
            rrt_cfg.resources_config.rollout_config.transition_model_cfg.vel_scale,
            0.4,
        )
        self.assertFalse(
            rrt_cfg.resources_config.rollout_config.transition_model_cfg.compute_inverse_dynamics
        )
        constraint = rrt_cfg.resources_config.rollout_config.data["constraint_cfg"]
        self.assertFalse(constraint["scene_collision_cfg"]["convert_to_binary"])
        self.assertFalse(constraint["self_collision_cfg"]["convert_to_binary"])
        self.assertFalse(rrt_cfg.resources_config.use_cuda_graph_for_rollout)
        self.assertEqual(rrt_cfg.resources_config.device_cfg.device, "wgpu")

    def test_kwargs_mapping_and_rejection(self) -> None:
        cfg = MPCSolverCfg.create(
            robot="franka.yml",
            num_seeds=3,
            non_terminal_tool_pose_weight_factor=0.25,
        )
        self.assertEqual(cfg.num_seeds, 3)
        _assert_close(self, cfg.non_terminal_tool_pose_weight_factor, 0.25)
        for kwargs in (
            {"unknown_kwarg": 1},
            {"core_cfg": None},
            {"robot_config": None},
            {"rrt_graph_planner_config": None},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(TypeError):
                    MPCSolverCfg.create(robot="franka.yml", **kwargs)
        with self.assertRaises(ValueError):
            MPCSolverCfg.create(robot="franka.yml", num_seeds=0)
        with self.assertRaises(ValueError):
            MPCSolverCfg.create(robot="franka.yml", num_seeds=True)
        with self.assertRaises(ValueError):
            MPCSolverCfg.create(
                robot="franka.yml", non_terminal_tool_pose_weight_factor=-1.0
            )
        with self.assertRaises(ValueError):
            MPCSolverCfg.create(
                robot="franka.yml",
                non_terminal_tool_pose_weight_factor=float("nan"),
            )
        with self.assertRaises(ValueError):
            MPCSolverCfg.create(
                robot="franka.yml", use_graph_seed=True, num_seeds=2
            )
        cfg_graph = MPCSolverCfg.create(
            robot="franka.yml", use_graph_seed=True, num_seeds=1
        )
        self.assertIsNotNone(cfg_graph.rrt_graph_planner_config)
        self.assertIsInstance(cfg_graph.rrt_graph_planner_config, RRTGraphPlannerCfg)

    def test_graph_seed_conditional_params(self) -> None:
        rrt_planner = {
            "max_iterations": 5,
            "failure_extension_iterations": 2,
            "samples_per_iteration": 4,
            "max_nodes_per_tree": 32,
        }
        for kwargs in (
            {"rrt_planner_config": rrt_planner},
            {"graph_planner_resources_config": {"sampler_seed": 1}},
            {"graph_planner_rollout": _load_task("metrics_base.yml")},
            {
                "graph_planner_transition_model": _load_task(
                    "graph_planner/transition_graph_planner.yml"
                )
            },
        ):
            with self.subTest(kwargs=list(kwargs)):
                with self.assertRaises(ValueError):
                    MPCSolverCfg.create(robot="franka.yml", **kwargs)
        cfg = MPCSolverCfg.create(
            robot="franka.yml",
            use_graph_seed=True,
            rrt_planner_config=rrt_planner,
        )
        self.assertEqual(
            cfg.rrt_graph_planner_config.planner_config.max_iterations, 5
        )
        with self.assertRaises(TypeError):
            MPCSolverCfg.create(
                robot="franka.yml",
                use_graph_seed=True,
                rrt_planner_config={"unknown": 1},
            )
        with self.assertRaises((TypeError, ValueError)):
            MPCSolverCfg.create(
                robot="franka.yml", use_graph_seed=True, rrt_planner_config="bad"
            )
        with self.assertRaises(ValueError):
            MPCSolverCfg.create(robot="franka.yml", use_graph_seed="no")

    def test_create_rejects_invalid_and_unsupported_inputs(self) -> None:
        invalid_values = [
            {"interpolation_steps": 3},
            {"interpolation_steps": 4.0},
            {"interpolation_steps": True},
            {"position_tolerance": 0.0},
            {"position_tolerance": float("nan")},
            {"orientation_tolerance": 0.0},
            {"orientation_tolerance": float("inf")},
            {"optimizer_collision_activation_distance": -0.1},
            {"use_cuda_graph": 0},
            {"random_seed": -1},
            {"max_batch_size": 0},
            {"multi_env": 1},
            {"max_goalset": 0},
            {"self_collision_check": "yes"},
            {"optimization_dt": 0.0},
            {"deceleration_time": 0.0},
            {"deceleration_time": float("nan")},
            {"deceleration_profile": "cosine"},
            {"max_deceleration_time": 0.0},
            {"load_collision_spheres": 0},
            {"num_control_points": 11},
            {"num_control_points": 1025},
            {"num_control_points": True},
            {"squared_l2_regularization_weight": "heavy"},
            {"squared_l2_regularization_weight": []},
            {"squared_l2_regularization_weight": [-1.0]},
            {"squared_l2_regularization_weight": [float("nan")]},
            {"warm_start_optimization_num_iters": 0},
            {"cold_start_optimization_num_iters": 0},
            {"override_optimizer_num_iters": {"lbfgs": 90}},
            {"override_optimizer_num_iters": {"lbfgs": 0}},
            {"override_optimizer_num_iters": {"unknown": 5}},
            {"override_optimizer_num_iters": []},
            {"device_cfg": {}},
            {"collision_cache": {"cuboid": -1}},
            {"collision_cache": "cuboid"},
            {"scene_model": 5},
            {"optimizer_configs": []},
            {"optimizer_configs": "mpc/lbfgs_mpc.yml"},
            {"metrics_rollout": {"no_rollout": {}}},
            {"transition_model": {"no_transition": {}}},
            {"transition_model": {"transition_model_cfg": {"control_space": "BSPLINE_3"}}},
        ]
        for kwargs in invalid_values:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((TypeError, ValueError, FileNotFoundError)):
                    MPCSolverCfg.create(robot="franka.yml", **kwargs)
        with self.assertRaises(NotImplementedError):
            MPCSolverCfg.create(robot="franka.yml", store_debug=True)

        class CustomTransition(RobotStateTransitionCfg):
            pass

        class CustomCost(RobotCostManagerCfg):
            pass

        for kwargs in (
            {"transition_model_config_instance_type": CustomTransition},
            {"transition_model_config_instance_type": object},
            {"cost_manager_config_instance_type": CustomCost},
            {"cost_manager_config_instance_type": object},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(NotImplementedError) as caught:
                    MPCSolverCfg.create(robot="franka.yml", **kwargs)
                self.assertIn("[OUT_OF_SCOPE_INTERNALS]", str(caught.exception))
        with self.assertRaises(ValueError):
            MPCSolverCfg.create(
                robot="franka.yml", cost_manager_config_instance_type=5
            )
        with self.assertRaises(TypeError):
            MPCSolverCfg.create(robot="franka.yml", unknown_parameter=1)
        with self.assertRaises(TypeError):
            MPCSolverCfg.create()
        with self.assertRaises(FileNotFoundError):
            MPCSolverCfg.create(robot="unknown_robot.yml")
        with self.assertRaises(ValueError):
            MPCSolverCfg.create(robot={"bad": 1})
        with self.assertRaises(FileNotFoundError):
            MPCSolverCfg.create(
                robot="franka.yml", scene_model="missing_scene.yml"
            )

    def test_create_resolves_robot_through_t12(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "copied_franka.yml"
            target.write_bytes(content.get_robot_path("franka.yml").read_bytes())
            from unittest import mock

            from curobo_py import kinematics as kinematics_module

            with mock.patch.object(
                kinematics_module, "get_robot_path", return_value=target
            ) as resolver:
                cfg = MPCSolverCfg.create(robot="copied_franka.yml")
                resolver.assert_called_once_with("copied_franka.yml")
                self.assertEqual(cfg.robot_config.kinematics.tool_frames, ["panda_hand"])

    def test_direct_dataclass_validation(self) -> None:
        cfg = MPCSolverCfg.create(robot="franka.yml")
        invalid_replaces = [
            {"core_cfg": object()},
            {"robot_config": object()},
            {"max_batch_size": 0},
            {"multi_env": 1},
            {"max_goalset": 0},
            {"num_seeds": 0},
            {"position_tolerance": 0.0},
            {"orientation_tolerance": 0.0},
            {"optimizer_collision_activation_distance": -1.0},
            {"non_terminal_tool_pose_weight_factor": -1.0},
            {"self_collision_check": 1},
            {"interpolation_steps": 3},
            {"optimization_dt": 0.0},
            {"warm_start_optimization_num_iters": 0},
            {"cold_start_optimization_num_iters": 0},
            {"use_deceleration_on_failure": 1},
            {"deceleration_time": 0.0},
            {"deceleration_profile": "bogus"},
            {"max_deceleration_time": 0.0},
            {"rrt_graph_planner_config": object()},
        ]
        for kwargs in invalid_replaces:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    dataclasses.replace(cfg, **kwargs)


class ExtraLinksJointLimitsTests(unittest.TestCase):
    def test_g1_retarget_extra_links_limits_with_assets(self) -> None:
        with _assets_env():
            robot = KinematicsCfg.from_robot_yaml_file(
                "unitree_g1_29dof_retarget.yml"
            )
            limits = robot.get_joint_limits()
            self.assertEqual(limits.joint_names, list(robot.cspace.joint_names))
            self.assertEqual(len(limits.joint_names), 35)
            expected = {
                "base_j_x": ((-10.0, 10.0), (-1.0, 1.0)),
                "base_j_y": ((-10.0, 10.0), (-1.0, 1.0)),
                "base_j_z": ((-10.0, 10.0), (-1.0, 1.0)),
                "base_j_xtheta": ((-16.0, 16.0), (-0.5, 0.5)),
                "base_j_ytheta": ((-16.0, 16.0), (-0.5, 0.5)),
                "base_j_ztheta": ((-16.0, 16.0), (-0.5, 0.5)),
            }
            for name, (position, velocity) in expected.items():
                index = limits.joint_names.index(name)
                _assert_close(self, limits.position[0, index], position[0])
                _assert_close(self, limits.position[1, index], position[1])
                _assert_close(self, limits.velocity[0, index], velocity[0])
                _assert_close(self, limits.velocity[1, index], velocity[1])
                _assert_close(self, limits.effort[0, index], -10000.0)
                _assert_close(self, limits.effort[1, index], 10000.0)
            self.assertEqual(
                robot.cspace.default_joint_position[:6].tolist(),
                [0.0] * 6,
            )
            cfg = MotionRetargeterCfg.create(
                robot="unitree_g1_29dof_retarget.yml",
                tool_pose_criteria=_criteria(),
            )
            self.assertEqual(cfg.robot, "unitree_g1_29dof_retarget.yml")
            self.assertIsInstance(cfg, MotionRetargeterCfg)
            self.assertEqual(robot.tool_frames[0], "pelvis")

    def test_g1_retarget_defaults_without_assets(self) -> None:
        saved = os.environ.pop("CUROBO_CONTENT_ROOT", None)
        try:
            cfg = MotionRetargeterCfg.create(
                robot="unitree_g1_29dof_retarget.yml",
                tool_pose_criteria=_criteria(),
            )
            self.assertEqual(cfg.robot, "unitree_g1_29dof_retarget.yml")
            robot = KinematicsCfg.from_robot_yaml_file(
                "unitree_g1_29dof_retarget.yml"
            )
            self.assertIsNone(robot.kinematics_config.joint_limits)
            with self.assertRaises(FileNotFoundError):
                robot.get_joint_limits()
        finally:
            if saved is not None:
                os.environ["CUROBO_CONTENT_ROOT"] = saved

    def test_unknown_urdf_joint_still_raises_with_assets(self) -> None:
        data = _franka_dict()
        names = data["robot_cfg"]["kinematics"]["cspace"]["joint_names"]
        names[names.index("panda_joint7")] = "panda_joint_unknown"
        with _assets_env():
            with self.assertRaises(ValueError) as caught:
                KinematicsCfg.from_robot_yaml_file(data)
        self.assertIn("panda_joint_unknown", str(caught.exception))


class MotionRetargeterCfgTests(unittest.TestCase):
    def test_create_defaults(self) -> None:
        criteria = _criteria()
        cfg = MotionRetargeterCfg.create(
            robot="unitree_g1_29dof_retarget.yml", tool_pose_criteria=criteria
        )
        self.assertEqual(cfg.robot, "unitree_g1_29dof_retarget.yml")
        cfg = MotionRetargeterCfg.create(
            robot="franka.yml", tool_pose_criteria=criteria
        )
        self.assertIsInstance(cfg, MotionRetargeterCfg)
        self.assertEqual(cfg.robot, "franka.yml")
        self.assertEqual(cfg.tool_frames, ["panda_hand"])
        self.assertEqual(cfg.num_envs, 1)
        self.assertFalse(cfg.use_mpc)
        self.assertTrue(cfg.self_collision_check)
        self.assertIsNone(cfg.scene_model)
        _assert_close(self, cfg.optimization_dt, 0.05)
        self.assertEqual(cfg.num_seeds_global, 64)
        _assert_close(self, cfg.position_tolerance, 0.005)
        _assert_close(self, cfg.orientation_tolerance, 0.05)
        self.assertEqual(cfg.device_cfg, DeviceCfg())
        self.assertTrue(cfg.load_collision_spheres)
        self.assertEqual(cfg.ik_optimizer_configs, ["ik/lbfgs_retarget_ik.yml"])
        self.assertEqual(cfg.mpc_optimizer_configs, ["mpc/lbfgs_retarget_mpc.yml"])
        self.assertEqual(cfg.num_seeds_local, 1)
        self.assertEqual(cfg.num_control_points, 12)
        self.assertEqual(cfg.steps_per_target, 4)
        self.assertIsNone(cfg.velocity_regularization_weight)
        self.assertIsNone(cfg.acceleration_regularization_weight)
        _assert_close(self, cfg.collision_activation_distance, 0.01)
        self.assertIsNone(cfg.global_ik_num_iters)
        self.assertIsNone(cfg.local_ik_num_iters)
        self.assertEqual(cfg.mpc_warm_start_num_iters, 100)
        self.assertEqual(cfg.mpc_cold_start_num_iters, 300)
        self.assertIs(cfg.tool_pose_criteria["panda_hand"], criteria["panda_hand"])

    def test_dataclass_defaults_and_load_rules(self) -> None:
        cfg = MotionRetargeterCfg(robot="franka.yml", tool_pose_criteria=_criteria())
        self.assertIsNone(cfg.num_control_points)
        self.assertEqual(cfg.steps_per_target, 8)
        self.assertEqual(cfg.ik_optimizer_configs, ["ik/lbfgs_retarget_ik.yml"])
        self.assertEqual(cfg.mpc_optimizer_configs, ["mpc/lbfgs_retarget_mpc.yml"])

        auto = MotionRetargeterCfg(
            robot="franka.yml",
            tool_pose_criteria=_criteria(),
            self_collision_check=False,
        )
        self.assertFalse(auto.load_collision_spheres)
        auto_scene = MotionRetargeterCfg(
            robot="franka.yml",
            tool_pose_criteria=_criteria(),
            self_collision_check=False,
            scene_model="some_scene.yml",
        )
        self.assertTrue(auto_scene.load_collision_spheres)
        with self.assertRaises(ValueError):
            MotionRetargeterCfg(
                robot="franka.yml",
                tool_pose_criteria=_criteria(),
                self_collision_check=True,
                load_collision_spheres=False,
            )
        with self.assertRaises(ValueError):
            MotionRetargeterCfg(
                robot="franka.yml",
                tool_pose_criteria=_criteria(),
                self_collision_check=False,
                scene_model="some_scene.yml",
                load_collision_spheres=False,
            )
        with self.assertRaises(ValueError):
            MotionRetargeterCfg(
                robot="franka.yml", tool_pose_criteria=_criteria(), device_cfg={}
            )
        with self.assertRaises(ValueError):
            MotionRetargeterCfg(robot=123, tool_pose_criteria=_criteria())
        with self.assertRaises(ValueError):
            MotionRetargeterCfg(
                robot="franka.yml", tool_pose_criteria=[_criteria()]
            )
        with self.assertRaises(ValueError):
            MotionRetargeterCfg(
                robot="franka.yml", tool_pose_criteria={"panda_hand": "bad"}
            )
        with self.assertRaises(ValueError):
            MotionRetargeterCfg(
                robot="franka.yml", tool_pose_criteria={"": _criteria()["panda_hand"]}
            )
        with self.assertRaises(NotImplementedError) as caught:
            MotionRetargeterCfg(
                robot="franka.yml",
                tool_pose_criteria=_criteria(),
                use_mpc=True,
            )
        self.assertIn("[RUST_BLOCKED_ALGORITHM]", str(caught.exception))
        with self.assertRaises(TypeError):
            MotionRetargeterCfg(
                robot="franka.yml", tool_pose_criteria=_criteria(), bogus=1
            )

    def test_create_maps_all_parameters(self) -> None:
        robot_data = _franka_dict()
        source = ToolPoseCriteria.track_pose(xyz=[1.0, 1.0, 1.0])
        device_cfg = DeviceCfg(device="metal")
        cfg = MotionRetargeterCfg.create(
            robot=robot_data,
            tool_pose_criteria={"panda_hand": source},
            num_envs=4,
            use_mpc=False,
            self_collision_check=True,
            scene_model="collision_table.yml",
            optimization_dt=0.1,
            num_seeds_global=32,
            load_collision_spheres=True,
            ik_optimizer_configs=["ik/custom.yml"],
            mpc_optimizer_configs=["mpc/custom.yml"],
            num_seeds_local=2,
            num_control_points=16,
            steps_per_target=8,
            position_tolerance=0.01,
            orientation_tolerance=0.1,
            device_cfg=device_cfg,
            velocity_regularization_weight=0.5,
            acceleration_regularization_weight=0.25,
            collision_activation_distance=0.02,
            global_ik_num_iters=50,
            local_ik_num_iters=40,
            mpc_warm_start_num_iters=150,
            mpc_cold_start_num_iters=250,
        )
        self.assertEqual(cfg.robot, robot_data)
        self.assertEqual(cfg.tool_frames, ["panda_hand"])
        self.assertEqual(cfg.num_envs, 4)
        self.assertFalse(cfg.use_mpc)
        self.assertTrue(cfg.self_collision_check)
        self.assertEqual(cfg.scene_model, "collision_table.yml")
        _assert_close(self, cfg.optimization_dt, 0.1)
        self.assertEqual(cfg.num_seeds_global, 32)
        self.assertTrue(cfg.load_collision_spheres)
        self.assertEqual(cfg.ik_optimizer_configs, ["ik/custom.yml"])
        self.assertEqual(cfg.mpc_optimizer_configs, ["mpc/custom.yml"])
        self.assertEqual(cfg.num_seeds_local, 2)
        self.assertEqual(cfg.num_control_points, 16)
        self.assertEqual(cfg.steps_per_target, 8)
        _assert_close(self, cfg.position_tolerance, 0.01)
        _assert_close(self, cfg.orientation_tolerance, 0.1)
        self.assertEqual(cfg.device_cfg.device, "metal")
        _assert_close(self, cfg.velocity_regularization_weight, 0.5)
        _assert_close(self, cfg.acceleration_regularization_weight, 0.25)
        _assert_close(self, cfg.collision_activation_distance, 0.02)
        self.assertEqual(cfg.global_ik_num_iters, 50)
        self.assertEqual(cfg.local_ik_num_iters, 40)
        self.assertEqual(cfg.mpc_warm_start_num_iters, 150)
        self.assertEqual(cfg.mpc_cold_start_num_iters, 250)
        self.assertIsNot(cfg.tool_pose_criteria["panda_hand"], source)
        self.assertEqual(
            cfg.tool_pose_criteria["panda_hand"].device_cfg.device, "metal"
        )

        no_self = MotionRetargeterCfg.create(
            robot="franka.yml",
            tool_pose_criteria=_criteria(),
            self_collision_check=False,
            scene_model="collision_table.yml",
            load_collision_spheres=True,
        )
        self.assertFalse(no_self.self_collision_check)
        self.assertTrue(no_self.load_collision_spheres)
        auto = MotionRetargeterCfg.create(
            robot="franka.yml",
            tool_pose_criteria=_criteria(),
            self_collision_check=False,
        )
        self.assertFalse(auto.load_collision_spheres)

    def test_create_rejects_invalid_and_unsupported_inputs(self) -> None:
        invalid_values = [
            {"num_envs": 0},
            {"num_envs": True},
            {"self_collision_check": 1},
            {"scene_model": 5},
            {"optimization_dt": 0.0},
            {"optimization_dt": float("nan")},
            {"num_seeds_global": 0},
            {"num_seeds_global": True},
            {"position_tolerance": 0.0},
            {"position_tolerance": float("nan")},
            {"orientation_tolerance": 0.0},
            {"orientation_tolerance": float("inf")},
            {"device_cfg": {}},
            {"load_collision_spheres": 1},
            {"ik_optimizer_configs": "ik/lbfgs_retarget_ik.yml"},
            {"ik_optimizer_configs": []},
            {"ik_optimizer_configs": [""]},
            {"ik_optimizer_configs": [123]},
            {"mpc_optimizer_configs": "mpc/lbfgs_retarget_mpc.yml"},
            {"mpc_optimizer_configs": []},
            {"num_seeds_local": 0},
            {"num_control_points": 11},
            {"num_control_points": 1025},
            {"num_control_points": True},
            {"steps_per_target": 0},
            {"velocity_regularization_weight": -1.0},
            {"velocity_regularization_weight": float("nan")},
            {"acceleration_regularization_weight": -1.0},
            {"collision_activation_distance": -0.1},
            {"collision_activation_distance": float("nan")},
            {"global_ik_num_iters": 0},
            {"global_ik_num_iters": True},
            {"local_ik_num_iters": 0},
            {"mpc_warm_start_num_iters": 0},
            {"mpc_cold_start_num_iters": 0},
            {"self_collision_check": True, "load_collision_spheres": False},
            {
                "self_collision_check": False,
                "scene_model": "collision_table.yml",
                "load_collision_spheres": False,
            },
        ]
        for kwargs in invalid_values:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((TypeError, ValueError)):
                    MotionRetargeterCfg.create(
                        robot="franka.yml", tool_pose_criteria=_criteria(), **kwargs
                    )
        with self.assertRaises(NotImplementedError) as caught:
            MotionRetargeterCfg.create(
                robot="franka.yml", tool_pose_criteria=_criteria(), use_mpc=True
            )
        self.assertIn("[RUST_BLOCKED_ALGORITHM]", str(caught.exception))
        with self.assertRaises(ValueError):
            MotionRetargeterCfg.create(
                robot="franka.yml", tool_pose_criteria="bad"
            )
        with self.assertRaises(RuntimeError):
            MotionRetargeterCfg.create(
                robot="franka.yml",
                tool_pose_criteria=_criteria(),
                device_cfg=DeviceCfg(device="cuda:0"),
            )
        with self.assertRaises(ValueError):
            MotionRetargeterCfg.create(
                robot="franka.yml",
                tool_pose_criteria=_criteria(),
                device_cfg=DeviceCfg(tensor_backend="bogus"),
            )
        with self.assertRaises(TypeError):
            MotionRetargeterCfg.create(
                robot="franka.yml", tool_pose_criteria=_criteria(), unknown_parameter=1
            )
        with self.assertRaises(TypeError):
            MotionRetargeterCfg.create(robot="franka.yml")
        with self.assertRaises(FileNotFoundError):
            MotionRetargeterCfg.create(
                robot="unknown_robot.yml", tool_pose_criteria=_criteria()
            )
        with self.assertRaises(ValueError):
            MotionRetargeterCfg.create(robot=123, tool_pose_criteria=_criteria())
        with self.assertRaises(ValueError):
            MotionRetargeterCfg.create(robot={"bad": 1}, tool_pose_criteria=_criteria())

    def test_create_resolves_robot_through_t12(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "copied_franka.yml"
            target.write_bytes(content.get_robot_path("franka.yml").read_bytes())
            from unittest import mock

            from curobo_py import kinematics as kinematics_module

            with mock.patch.object(
                kinematics_module, "get_robot_path", return_value=target
            ) as resolver:
                cfg = MotionRetargeterCfg.create(
                    robot="copied_franka.yml", tool_pose_criteria=_criteria()
                )
                resolver.assert_called_once_with("copied_franka.yml")
                self.assertEqual(cfg.robot, "copied_franka.yml")


class PlanningGraphConfigTests(unittest.TestCase):
    def test_birrt_config_validation_and_unsupported_fields(self) -> None:
        cfg = BiRRTConfig()
        self.assertEqual(cfg.samples_per_iteration, 24)
        self.assertEqual(cfg.max_iterations, 12)
        self.assertEqual(cfg.failure_extension_iterations, 20)
        self.assertEqual(cfg.max_nodes_per_tree, 1024)
        self.assertEqual(cfg.max_batched_lanes, 128)
        _assert_close(self, cfg.max_extension_distance, 1.24)
        _assert_close(self, cfg.cspace_resolution, 0.02)
        self.assertEqual(cfg.fixed_steer_steps, 64)
        _assert_close(self, cfg.frontier_sample_scale, 0.7)
        self.assertFalse(cfg.profile_cuda_events)
        self.assertEqual(cfg.profile_cuda_event_phase, "step_total")
        self.assertFalse(cfg.measure_shortcut_time)
        self.assertTrue(cfg.shortcut_path)
        self.assertEqual(cfg.shortcut_path_capacity, 16)
        self.assertIsNone(cfg.shortcut_state_capacity)
        self.assertIsNone(cfg.sample_projection)
        self.assertEqual(
            BiRRTConfig(max_batched_lanes=4).max_batched_lanes, 4
        )
        self.assertEqual(
            BiRRTConfig(shortcut_state_capacity=4).shortcut_state_capacity, 4
        )
        invalid = [
            {"cspace_resolution": 0.0},
            {"cspace_resolution": float("nan")},
            {"fixed_steer_steps": 2},
            {"fixed_steer_steps": True},
            {"max_extension_distance": 0.0},
            {"max_extension_distance": 2.0},
            {"samples_per_iteration": 0},
            {"samples_per_iteration": True},
            {"max_iterations": 0},
            {"failure_extension_iterations": -1},
            {"max_batched_lanes": 3},
            {"max_batched_lanes": 0},
            {"max_nodes_per_tree": 769},
            {"max_nodes_per_tree": True},
            {"frontier_sample_scale": 0.0},
            {"shortcut_path": 1},
            {"shortcut_path_capacity": 2},
            {"shortcut_state_capacity": 1},
            {"profile_cuda_events": 1},
            {"profile_cuda_event_phase": ""},
            {"measure_shortcut_time": 1},
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((TypeError, ValueError, NotImplementedError)):
                    BiRRTConfig(**kwargs)
        with self.assertRaises(NotImplementedError) as caught:
            BiRRTConfig(profile_cuda_events=True)
        self.assertIn("[CUDA_ONLY]", str(caught.exception))
        with self.assertRaises(NotImplementedError) as caught:
            BiRRTConfig(profile_cuda_event_phase="off")
        self.assertIn("[CUDA_ONLY]", str(caught.exception))
        with self.assertRaises(NotImplementedError) as caught:
            BiRRTConfig(measure_shortcut_time=True)
        self.assertIn("[CUDA_ONLY]", str(caught.exception))
        with self.assertRaises(NotImplementedError) as caught:
            BiRRTConfig(sample_projection={"enabled": True})
        self.assertIn("[RUST_BLOCKED_ALGORITHM]", str(caught.exception))
        with self.assertRaises(TypeError):
            BiRRTConfig(unknown_field=1)


class PerFieldCoverageTests(unittest.TestCase):
    def _unsupported_probes(self):
        return {
            ("motion_planner", "store_debug"): (
                "probe.configs.store_debug",
                "OUT_OF_SCOPE_INTERNALS",
                lambda: MotionPlannerCfg.create(robot="franka.yml", store_debug=True),
            ),
            ("motion_planner", "transition_model_config_instance_type"): (
                "probe.configs.custom_transition_model_class",
                "OUT_OF_SCOPE_INTERNALS",
                lambda: MotionPlannerCfg.create(
                    robot="franka.yml",
                    transition_model_config_instance_type=object,
                ),
            ),
            ("motion_planner", "cost_manager_config_instance_type"): (
                "probe.configs.custom_cost_manager_class",
                "OUT_OF_SCOPE_INTERNALS",
                lambda: MotionPlannerCfg.create(
                    robot="franka.yml",
                    cost_manager_config_instance_type=object,
                ),
            ),
            ("mpc", "store_debug"): (
                "probe.configs.store_debug",
                "OUT_OF_SCOPE_INTERNALS",
                lambda: MPCSolverCfg.create(robot="franka.yml", store_debug=True),
            ),
            ("mpc", "transition_model_config_instance_type"): (
                "probe.configs.custom_transition_model_class",
                "OUT_OF_SCOPE_INTERNALS",
                lambda: MPCSolverCfg.create(
                    robot="franka.yml",
                    transition_model_config_instance_type=object,
                ),
            ),
            ("mpc", "cost_manager_config_instance_type"): (
                "probe.configs.custom_cost_manager_class",
                "OUT_OF_SCOPE_INTERNALS",
                lambda: MPCSolverCfg.create(
                    robot="franka.yml",
                    cost_manager_config_instance_type=object,
                ),
            ),
            ("retargeter", "use_mpc"): (
                "probe.retarget.mpc_mode",
                "RUST_BLOCKED_ALGORITHM",
                lambda: MotionRetargeterCfg.create(
                    robot="franka.yml",
                    tool_pose_criteria=_criteria(),
                    use_mpc=True,
                ),
            ),
        }

    def _planner_fixture(self):
        ik_optimizer = _task_with(
            "ik/lbfgs_ik.yml",
            lambda d: d["optimizer"].__setitem__("num_iters", 96),
        )
        ik_transition = _task_with(
            "ik/transition_ik.yml",
            lambda d: d["transition_model_cfg"].__setitem__("vel_scale", 0.7),
        )
        metrics = _task_with(
            "metrics_base.yml",
            lambda d: d["rollout"]["convergence_cfg"]["tool_pose_cfg"].__setitem__(
                "weight", [2.0, 3.0]
            ),
        )
        trajopt_optimizer = _task_with(
            "trajopt/lbfgs_bspline_trajopt.yml",
            lambda d: d["optimizer"].__setitem__("num_iters", 75),
        )
        trajopt_transition = _task_with(
            "trajopt/transition_bspline_trajopt.yml",
            lambda d: d["transition_model_cfg"].__setitem__("vel_scale", 0.6),
        )
        graph_planner = _task_with(
            "graph_planner/exact_graph_planner.yml",
            lambda d: d["graph_planner"].__setitem__("max_nodes", 12345),
        )
        graph_resources = _task_with(
            "graph_planner/resources.yml",
            lambda d: d["graph_planner_resources"].__setitem__("sampler_seed", 77),
        )
        graph_rollout = _task_with(
            "metrics_base.yml",
            lambda d: d["rollout"]["convergence_cfg"][
                "start_cspace_dist_cfg"
            ].__setitem__("weight", 0.5),
        )
        graph_transition = _task_with(
            "graph_planner/transition_graph_planner.yml",
            lambda d: d["transition_model_cfg"].__setitem__("vel_scale", 0.5),
        )
        ik_metrics = _task_with(
            "metrics_base.yml",
            lambda d: d["rollout"]["convergence_cfg"]["tool_pose_cfg"].__setitem__(
                "weight", [4.0, 5.0]
            ),
        )
        trajopt_metrics = _task_with(
            "metrics_base.yml",
            lambda d: d["rollout"]["convergence_cfg"]["tool_pose_cfg"].__setitem__(
                "weight", [6.0, 7.0]
            ),
        )
        scene = _load_scene("collision_table.yml")
        prm = MotionPlannerCfg.create(
            robot="franka.yml",
            ik_optimizer_configs=[ik_optimizer],
            ik_transition_model=ik_transition,
            metrics_rollout=metrics,
            trajopt_optimizer_configs=[trajopt_optimizer],
            trajopt_transition_model=trajopt_transition,
            graph_planner_config=graph_planner,
            graph_planner_resources_config=graph_resources,
            graph_planner_rollout=graph_rollout,
            graph_planner_transition_model=graph_transition,
            scene_model=scene,
            collision_cache={"cuboid": 3, "mesh": 1},
            self_collision_check=False,
            device_cfg=DeviceCfg(device="metal"),
            num_ik_seeds=7,
            num_trajopt_seeds=3,
            position_tolerance=0.01,
            orientation_tolerance=0.1,
            use_cuda_graph=False,
            random_seed=9,
            optimizer_collision_activation_distance=0.02,
            store_debug=False,
            transition_model_config_instance_type=RobotStateTransitionCfg,
            cost_manager_config_instance_type=RobotCostManagerCfg,
            max_batch_size=4,
            multi_env=True,
            max_goalset=3,
            interpolation_dt=0.05,
            interpolation_buffer_size=2048,
            ik_position_rank_weight=5.0,
            ik_orientation_rank_weight=0.5,
            ik_cspace_rank_weight=0.25,
            graph_planner_algorithm="prm",
            rrt_planner_config=None,
            fit_graph_seed_to_bspline=False,
            always_run_trajopt=False,
            run_trajopt_on_graph_seed=False,
            enable_trajopt=False,
            ik_metrics_rollout=ik_metrics,
            trajopt_metrics_rollout=trajopt_metrics,
            enable_timeopt=False,
            num_knots=20,
            enable_inverse_dynamics=False,
        )
        rrt = MotionPlannerCfg.create(
            robot="franka.yml",
            graph_planner_algorithm="rrt",
            rrt_planner_config={
                "max_iterations": 5,
                "failure_extension_iterations": 2,
                "samples_per_iteration": 4,
                "max_nodes_per_tree": 32,
            },
        )
        metrics_only = MotionPlannerCfg.create(
            robot="franka.yml",
            metrics_rollout=metrics,
        )
        return {
            "prm": prm,
            "rrt": rrt,
            "scene": scene,
            "metrics_only": metrics_only,
        }

    def _mpc_fixture(self):
        optimizer = _task_with(
            "mpc/lbfgs_mpc.yml",
            lambda d: d["optimizer"].__setitem__("num_iters", 75),
        )
        metrics = _task_with(
            "metrics_base.yml",
            lambda d: d["rollout"]["convergence_cfg"]["tool_pose_cfg"].__setitem__(
                "weight", [2.0, 3.0]
            ),
        )
        transition = _task_with(
            "mpc/transition_bspline_mpc.yml",
            lambda d: d["transition_model_cfg"].__setitem__("vel_scale", 0.5),
        )
        graph_resources = _task_with(
            "graph_planner/resources.yml",
            lambda d: d["graph_planner_resources"].__setitem__("sampler_seed", 77),
        )
        graph_rollout = _task_with(
            "metrics_base.yml",
            lambda d: d["rollout"]["convergence_cfg"][
                "start_cspace_dist_cfg"
            ].__setitem__("weight", 0.25),
        )
        graph_transition = _task_with(
            "graph_planner/transition_graph_planner.yml",
            lambda d: d["transition_model_cfg"].__setitem__("vel_scale", 0.4),
        )
        cfg = MPCSolverCfg.create(
            robot="franka.yml",
            optimizer_configs=[optimizer],
            metrics_rollout=metrics,
            transition_model=transition,
            scene_model="collision_table.yml",
            collision_cache={"cuboid": 3, "mesh": 1},
            self_collision_check=False,
            device_cfg=DeviceCfg(device="wgpu"),
            position_tolerance=0.01,
            orientation_tolerance=0.1,
            use_cuda_graph=False,
            random_seed=9,
            optimizer_collision_activation_distance=0.02,
            store_debug=False,
            override_optimizer_num_iters={"lbfgs": 100},
            transition_model_config_instance_type=RobotStateTransitionCfg,
            cost_manager_config_instance_type=RobotCostManagerCfg,
            optimization_dt=0.05,
            interpolation_steps=4,
            use_deceleration_on_failure=False,
            deceleration_time=0.5,
            deceleration_profile="exponential",
            max_deceleration_time=3.5,
            load_collision_spheres=False,
            num_control_points=20,
            squared_l2_regularization_weight=[1.0, 2.0, 3.0, 4.0, 5.0],
            warm_start_optimization_num_iters=111,
            cold_start_optimization_num_iters=222,
            max_batch_size=4,
            multi_env=True,
            max_goalset=3,
            use_graph_seed=True,
            graph_planner_resources_config=graph_resources,
            graph_planner_rollout=graph_rollout,
            graph_planner_transition_model=graph_transition,
            rrt_planner_config={
                "max_iterations": 5,
                "failure_extension_iterations": 2,
                "samples_per_iteration": 4,
                "max_nodes_per_tree": 32,
            },
            non_terminal_tool_pose_weight_factor=0.5,
        )
        kwargs_cfg = MPCSolverCfg.create(
            robot="franka.yml",
            num_seeds=3,
            non_terminal_tool_pose_weight_factor=0.25,
        )
        optimizer_only = MPCSolverCfg.create(
            robot="franka.yml",
            optimizer_configs=[optimizer],
        )
        return {
            "cfg": cfg,
            "kwargs_cfg": kwargs_cfg,
            "optimizer_only": optimizer_only,
        }

    def test_every_create_parameter_is_mapped_or_unsupported(self) -> None:
        probes = self._unsupported_probes()
        planner_fixture = self._planner_fixture()
        mpc_fixture = self._mpc_fixture()
        retargeter_main = MotionRetargeterCfg.create(
            robot="franka.yml",
            tool_pose_criteria=_criteria(),
            scene_model="collision_table.yml",
        )
        retargeter_no_self = MotionRetargeterCfg.create(
            robot="franka.yml",
            tool_pose_criteria=_criteria(),
            self_collision_check=False,
        )

        planner_checks: Dict[str, Callable[[], Any]] = {
            "robot": lambda: planner_fixture["prm"].ik_solver_config.robot_config.kinematics.dof == 7,
            "ik_optimizer_configs": lambda: planner_fixture["prm"].ik_solver_config.optimizer_configs[0].num_iters == 96,
            "ik_transition_model": lambda: abs(planner_fixture["prm"].ik_solver_config.metrics_rollout_config.transition_model_cfg.vel_scale - 0.7) < 1e-5,
            "metrics_rollout": lambda: (
                planner_fixture["metrics_only"].ik_solver_config.metrics_rollout_config.data["convergence_cfg"]["tool_pose_cfg"]["weight"] == [2.0, 3.0]
                and planner_fixture["metrics_only"].trajopt_solver_config.metrics_rollout_config.data["convergence_cfg"]["tool_pose_cfg"]["weight"] == [2.0, 3.0]
            ),
            "trajopt_optimizer_configs": lambda: planner_fixture["prm"].trajopt_solver_config.optimizer_configs[0].num_iters == 75,
            "trajopt_transition_model": lambda: abs(planner_fixture["prm"].trajopt_solver_config.metrics_rollout_config.transition_model_cfg.vel_scale - 0.6) < 1e-5,
            "graph_planner_config": lambda: planner_fixture["prm"].prm_graph_planner_config.max_nodes == 12345,
            "graph_planner_resources_config": lambda: planner_fixture["prm"].prm_graph_planner_config.sampler_seed == 77,
            "graph_planner_rollout": lambda: planner_fixture["prm"].prm_graph_planner_config.rollout_config.data["convergence_cfg"]["start_cspace_dist_cfg"]["weight"] == 0.5,
            "graph_planner_transition_model": lambda: abs(planner_fixture["prm"].prm_graph_planner_config.rollout_config.transition_model_cfg.vel_scale - 0.5) < 1e-5,
            "scene_model": lambda: planner_fixture["prm"].scene_collision_cfg.scene_model == planner_fixture["scene"],
            "collision_cache": lambda: planner_fixture["prm"].scene_collision_cfg.cache == {"cuboid": 3, "mesh": 1},
            "self_collision_check": lambda: not planner_fixture["prm"].ik_solver_config.self_collision_check and planner_fixture["prm"].ik_solver_config.optimizer_rollout_configs[0].data["constraint_cfg"]["self_collision_cfg"]["weight"] == 0.0,
            "device_cfg": lambda: planner_fixture["prm"].device_cfg.device == "metal" and planner_fixture["prm"].ik_solver_config.device_cfg.device == "metal",
            "num_ik_seeds": lambda: planner_fixture["prm"].ik_solver_config.num_seeds == 7,
            "num_trajopt_seeds": lambda: planner_fixture["prm"].trajopt_solver_config.num_seeds == 3,
            "position_tolerance": lambda: abs(planner_fixture["prm"].ik_solver_config.position_tolerance - 0.01) < 1e-5 and abs(planner_fixture["prm"].trajopt_solver_config.position_tolerance - 0.01) < 1e-5,
            "orientation_tolerance": lambda: abs(planner_fixture["prm"].ik_solver_config.orientation_tolerance - 0.1) < 1e-5 and abs(planner_fixture["prm"].trajopt_solver_config.orientation_tolerance - 0.1) < 1e-5,
            "use_cuda_graph": lambda: not planner_fixture["prm"].ik_solver_config.use_cuda_graph and not planner_fixture["prm"].prm_graph_planner_config.use_cuda_graph_for_rollout,
            "random_seed": lambda: planner_fixture["prm"].ik_solver_config.random_seed == 9 and planner_fixture["prm"].trajopt_solver_config.random_seed == 9,
            "optimizer_collision_activation_distance": lambda: abs(planner_fixture["prm"].ik_solver_config.optimizer_collision_activation_distance - 0.02) < 1e-5,
            "max_batch_size": lambda: planner_fixture["prm"].ik_solver_config.max_batch_size == 4 and planner_fixture["prm"].trajopt_solver_config.max_batch_size == 4,
            "multi_env": lambda: planner_fixture["prm"].ik_solver_config.multi_env and planner_fixture["prm"].trajopt_solver_config.multi_env,
            "max_goalset": lambda: planner_fixture["prm"].ik_solver_config.max_goalset == 3 and planner_fixture["prm"].trajopt_solver_config.max_goalset == 3,
            "interpolation_dt": lambda: abs(planner_fixture["prm"].trajopt_solver_config.interpolation_dt - 0.05) < 1e-5,
            "interpolation_buffer_size": lambda: planner_fixture["prm"].trajopt_solver_config.interpolation_buffer_size == 2048,
            "ik_position_rank_weight": lambda: abs(planner_fixture["prm"].ik_solver_config.position_rank_weight - 5.0) < 1e-5,
            "ik_orientation_rank_weight": lambda: abs(planner_fixture["prm"].ik_solver_config.orientation_rank_weight - 0.5) < 1e-5,
            "ik_cspace_rank_weight": lambda: abs(planner_fixture["prm"].ik_solver_config.cspace_rank_weight - 0.25) < 1e-5,
            "graph_planner_algorithm": lambda: planner_fixture["prm"].graph_planner_algorithm == "prm" and planner_fixture["rrt"].graph_planner_algorithm == "rrt",
            "rrt_planner_config": lambda: planner_fixture["rrt"].rrt_graph_planner_config.planner_config.max_iterations == 5,
            "fit_graph_seed_to_bspline": lambda: not planner_fixture["prm"].fit_graph_seed_to_bspline,
            "always_run_trajopt": lambda: not planner_fixture["prm"].always_run_trajopt,
            "run_trajopt_on_graph_seed": lambda: not planner_fixture["prm"].run_trajopt_on_graph_seed,
            "enable_trajopt": lambda: not planner_fixture["prm"].enable_trajopt,
            "ik_metrics_rollout": lambda: planner_fixture["prm"].ik_solver_config.metrics_rollout_config.data["convergence_cfg"]["tool_pose_cfg"]["weight"] == [4.0, 5.0],
            "trajopt_metrics_rollout": lambda: planner_fixture["prm"].trajopt_solver_config.metrics_rollout_config.data["convergence_cfg"]["tool_pose_cfg"]["weight"] == [6.0, 7.0],
            "enable_timeopt": lambda: not planner_fixture["prm"].trajopt_solver_config.enable_timeopt,
            "num_knots": lambda: planner_fixture["prm"].num_knots == 20,
            "enable_inverse_dynamics": lambda: not planner_fixture["prm"].ik_solver_config.metrics_rollout_config.transition_model_cfg.compute_inverse_dynamics and not planner_fixture["prm"].trajopt_solver_config.metrics_rollout_config.transition_model_cfg.compute_inverse_dynamics and not planner_fixture["prm"].prm_graph_planner_config.rollout_config.transition_model_cfg.compute_inverse_dynamics,
        }
        mpc_checks: Dict[str, Callable[[], Any]] = {
            "robot": lambda: mpc_fixture["cfg"].robot_config.kinematics.dof == 7,
            "optimizer_configs": lambda: (
                mpc_fixture["optimizer_only"].optimizer_configs[0].num_iters == 75
                and mpc_fixture["optimizer_only"].optimizer_configs[0].solver_name == "lbfgs"
            ),
            "metrics_rollout": lambda: mpc_fixture["cfg"].metrics_rollout_config.data["convergence_cfg"]["tool_pose_cfg"]["weight"] == [2.0, 3.0],
            "transition_model": lambda: abs(mpc_fixture["cfg"].metrics_rollout_config.transition_model_cfg.vel_scale - 0.5) < 1e-5,
            "scene_model": lambda: "cuboid" in mpc_fixture["cfg"].scene_collision_cfg.scene_model,
            "collision_cache": lambda: mpc_fixture["cfg"].scene_collision_cfg.cache == {"cuboid": 3, "mesh": 1},
            "self_collision_check": lambda: not mpc_fixture["cfg"].self_collision_check and mpc_fixture["cfg"].optimizer_rollout_configs[0].data["constraint_cfg"]["self_collision_cfg"]["weight"] == 0.0,
            "device_cfg": lambda: mpc_fixture["cfg"].device_cfg.device == "wgpu",
            "position_tolerance": lambda: abs(mpc_fixture["cfg"].position_tolerance - 0.01) < 1e-5,
            "orientation_tolerance": lambda: abs(mpc_fixture["cfg"].orientation_tolerance - 0.1) < 1e-5,
            "use_cuda_graph": lambda: not mpc_fixture["cfg"].use_cuda_graph,
            "random_seed": lambda: mpc_fixture["cfg"].random_seed == 9,
            "optimizer_collision_activation_distance": lambda: abs(mpc_fixture["cfg"].optimizer_collision_activation_distance - 0.02) < 1e-5,
            "override_optimizer_num_iters": lambda: mpc_fixture["cfg"].optimizer_configs[0].num_iters == 100,
            "optimization_dt": lambda: abs(mpc_fixture["cfg"].optimization_dt - 0.05) < 1e-5 and abs(mpc_fixture["cfg"].metrics_rollout_config.transition_model_cfg.dt_traj_params.base_dt - 0.05) < 1e-5,
            "interpolation_steps": lambda: _check_mpc_interpolation_steps(),
            "use_deceleration_on_failure": lambda: not mpc_fixture["cfg"].use_deceleration_on_failure,
            "deceleration_time": lambda: abs(mpc_fixture["cfg"].deceleration_time - 0.5) < 1e-5,
            "deceleration_profile": lambda: _check_mpc_deceleration_profile(),
            "max_deceleration_time": lambda: abs(mpc_fixture["cfg"].max_deceleration_time - 3.5) < 1e-5,
            "load_collision_spheres": lambda: not mpc_fixture["cfg"].robot_config.kinematics.generator_config.load_collision_spheres,
            "num_control_points": lambda: mpc_fixture["cfg"].metrics_rollout_config.transition_model_cfg.n_knots == 20,
            "squared_l2_regularization_weight": lambda: mpc_fixture["cfg"].optimizer_rollout_configs[0].data["cost_cfg"]["cspace_cfg"]["squared_l2_regularization_weight"] == [1.0, 2.0, 3.0, 4.0, 5.0],
            "warm_start_optimization_num_iters": lambda: mpc_fixture["cfg"].warm_start_optimization_num_iters == 111,
            "cold_start_optimization_num_iters": lambda: mpc_fixture["cfg"].cold_start_optimization_num_iters == 222,
            "max_batch_size": lambda: mpc_fixture["cfg"].max_batch_size == 4,
            "multi_env": lambda: mpc_fixture["cfg"].multi_env,
            "max_goalset": lambda: mpc_fixture["cfg"].max_goalset == 3,
            "use_graph_seed": lambda: mpc_fixture["cfg"].rrt_graph_planner_config is not None,
            "graph_planner_resources_config": lambda: mpc_fixture["cfg"].rrt_graph_planner_config.resources_config.sampler_seed == 77,
            "graph_planner_rollout": lambda: mpc_fixture["cfg"].rrt_graph_planner_config.resources_config.rollout_config.data["convergence_cfg"]["start_cspace_dist_cfg"]["weight"] == 0.25,
            "graph_planner_transition_model": lambda: abs(mpc_fixture["cfg"].rrt_graph_planner_config.resources_config.rollout_config.transition_model_cfg.vel_scale - 0.4) < 1e-5,
            "rrt_planner_config": lambda: mpc_fixture["cfg"].rrt_graph_planner_config.planner_config.max_iterations == 5,
            "kwargs": lambda: _check_mpc_kwargs(mpc_fixture),
        }
        retargeter_checks: Dict[str, Callable[[], Any]] = {
            "robot": lambda: retargeter_main.robot == "franka.yml",
            "tool_pose_criteria": lambda: retargeter_main.tool_frames == ["panda_hand"],
            "num_envs": lambda: MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), num_envs=4).num_envs == 4,
            "self_collision_check": lambda: retargeter_no_self.self_collision_check is False,
            "scene_model": lambda: retargeter_main.scene_model == "collision_table.yml",
            "optimization_dt": lambda: abs(MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), optimization_dt=0.1).optimization_dt - 0.1) < 1e-5,
            "num_seeds_global": lambda: MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), num_seeds_global=32).num_seeds_global == 32,
            "load_collision_spheres": lambda: _check_retargeter_load_collision_spheres(),
            "ik_optimizer_configs": lambda: MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), ik_optimizer_configs=["ik/custom.yml"]).ik_optimizer_configs == ["ik/custom.yml"],
            "mpc_optimizer_configs": lambda: MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), mpc_optimizer_configs=["mpc/custom.yml"]).mpc_optimizer_configs == ["mpc/custom.yml"],
            "num_seeds_local": lambda: MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), num_seeds_local=2).num_seeds_local == 2,
            "num_control_points": lambda: MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), num_control_points=16).num_control_points == 16,
            "steps_per_target": lambda: MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), steps_per_target=8).steps_per_target == 8,
            "position_tolerance": lambda: abs(MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), position_tolerance=0.01).position_tolerance - 0.01) < 1e-5,
            "orientation_tolerance": lambda: abs(MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), orientation_tolerance=0.1).orientation_tolerance - 0.1) < 1e-5,
            "device_cfg": lambda: MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), device_cfg=DeviceCfg(device="metal")).device_cfg.device == "metal",
            "velocity_regularization_weight": lambda: abs(MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), velocity_regularization_weight=0.5).velocity_regularization_weight - 0.5) < 1e-5,
            "acceleration_regularization_weight": lambda: abs(MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), acceleration_regularization_weight=0.25).acceleration_regularization_weight - 0.25) < 1e-5,
            "collision_activation_distance": lambda: abs(MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), collision_activation_distance=0.02).collision_activation_distance - 0.02) < 1e-5,
            "global_ik_num_iters": lambda: MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), global_ik_num_iters=50).global_ik_num_iters == 50,
            "local_ik_num_iters": lambda: MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), local_ik_num_iters=40).local_ik_num_iters == 40,
            "mpc_warm_start_num_iters": lambda: MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), mpc_warm_start_num_iters=150).mpc_warm_start_num_iters == 150,
            "mpc_cold_start_num_iters": lambda: MotionRetargeterCfg.create(robot="franka.yml", tool_pose_criteria=_criteria(), mpc_cold_start_num_iters=250).mpc_cold_start_num_iters == 250,
        }

        cases = [
            (
                "motion_planner",
                planner_module.MOTION_PLANNER_CREATE_PARAM_MAP,
                planner_checks,
            ),
            ("mpc", mpc_module.MPC_CREATE_PARAM_MAP, mpc_checks),
            (
                "retargeter",
                retargeter_module.RETARGETER_CREATE_PARAM_MAP,
                retargeter_checks,
            ),
        ]
        for name, param_map, checks in cases:
            with self.subTest(config=name):
                unsupported = {
                    param for param, entry in param_map.items()
                    if entry["status"] == "EXPLICITLY_UNSUPPORTED"
                }
                expected_unsupported = {
                    param for (config_name, param) in probes if config_name == name
                }
                self.assertEqual(unsupported, expected_unsupported)
                self.assertEqual(set(checks), set(param_map) - unsupported)
                for param, entry in param_map.items():
                    if param in unsupported:
                        probe_id, category, probe = probes[(name, param)]
                        self.assertEqual(entry["probe"], probe_id)
                        self.assertEqual(entry["category"], category)
                        with self.subTest(config=name, param=param):
                            with self.assertRaises(NotImplementedError) as caught:
                                probe()
                            self.assertIn(f"[{category}]", str(caught.exception))
                    else:
                        with self.subTest(config=name, param=param):
                            self.assertTrue(
                                checks[param](),
                                f"{name}.{param} was not reflected in the created config",
                            )

    def test_import_and_create_do_not_import_torch_or_yaml(self) -> None:
        script = """
import sys, os
os.environ.pop('CUROBO_CONTENT_ROOT', None)
from curobo_py import motion_planner, model_predictive_control, motion_retargeter
from curobo_py.types import ToolPoseCriteria
planner = motion_planner.MotionPlannerCfg.create(robot='franka.yml')
mpc = model_predictive_control.ModelPredictiveControlCfg.create(robot='franka.yml')
retargeter = motion_retargeter.MotionRetargeterCfg.create(
    robot='franka.yml',
    tool_pose_criteria={'panda_hand': ToolPoseCriteria.track_pose()},
)
assert planner.ik_solver_config.robot_config.kinematics.dof == 7
assert mpc.robot_config.kinematics.dof == 7
assert retargeter.tool_frames == ['panda_hand']
assert 'torch' not in sys.modules, 'torch imported'
assert 'yaml' not in sys.modules, 'yaml imported'
print('PLANNING_CONFIGS_NO_SOLVER_OK')
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("PLANNING_CONFIGS_NO_SOLVER_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
