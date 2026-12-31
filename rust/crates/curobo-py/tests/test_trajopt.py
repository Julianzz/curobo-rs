# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1-surface tests for curobo_py.trajectory_optimizer."""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from curobo_py import trajectory_optimizer as trajopt_module
from curobo_py.kinematics import Kinematics
from curobo_py.scene import Cuboid, Scene
from curobo_py.trajectory_optimizer import (
    TrajOptSolver,
    TrajOptSolverCfg,
    TrajOptSolverResult,
    TrajectoryOptimizer,
    TrajectoryOptimizerCfg,
    TrajectoryOptimizerResult,
)
from curobo_py.types import (
    GoalToolPose,
    JointState,
    ToolPoseCriteria,
    ToolRelativeTransformCriteria,
    ToolVelocityLimitCriteria,
)

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[3]
CONTENT_ROOT = REPO_ROOT / "curobo" / "content"
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))

START_POSITION = np.array(
    [0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8], dtype=np.float32
)
GOAL_POSITION = np.array(
    [0.15, -1.2, 0.1, -2.4, 0.1, 1.45, 0.85], dtype=np.float32
)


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


def _assert_parameter_list(
    test: unittest.TestCase,
    label: str,
    function: Any,
    expected: list[dict[str, Any]],
    implicit: Optional[str],
) -> None:
    actual = list(inspect.signature(function).parameters.values())
    if implicit:
        test.assertEqual(actual[0].name, implicit, label)
        actual = actual[1:]
    test.assertEqual(
        [param.name for param in actual], [item["name"] for item in expected], label
    )
    for expected_param, actual_param in zip(expected, actual):
        name = f"{label}.{expected_param['name']}"
        test.assertEqual(actual_param.kind.name, expected_param["kind"], name)
        if not expected_param["has_default"]:
            test.assertIs(actual_param.default, inspect.Parameter.empty, name)
            continue
        default_desc = expected_param["default"]
        if default_desc and default_desc.get("kind") == "literal":
            test.assertTrue(
                _literal_matches(actual_param.default, default_desc["python_type"]),
                name,
            )
            test.assertEqual(actual_param.default, default_desc["value"], name)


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


def _cfg(**kwargs: Any) -> TrajOptSolverCfg:
    kwargs.setdefault("robot", "franka.yml")
    kwargs.setdefault("scene_model", "collision_table.yml")
    return TrajectoryOptimizerCfg.create(**kwargs)


def _state(solver: TrajectoryOptimizer, position: np.ndarray) -> JointState:
    return JointState.from_position(
        np.array(position, dtype=np.float32, copy=True),
        joint_names=solver.joint_names,
    )


def _goal_from_joints(
    solver: TrajectoryOptimizer, joint_position: np.ndarray
) -> GoalToolPose:
    state = solver.compute_kinematics(_state(solver, joint_position))
    tool_poses = state.tool_poses
    position = np.asarray(tool_poses.position, dtype=np.float32)
    quaternion = np.asarray(tool_poses.quaternion, dtype=np.float32)
    links = len(solver.tool_frames)
    return GoalToolPose(
        tool_frames=list(solver.tool_frames),
        position=np.ascontiguousarray(
            position.reshape(1, 1, links, 1, 3), dtype=np.float32
        ),
        quaternion=np.ascontiguousarray(
            quaternion.reshape(1, 1, links, 1, 4), dtype=np.float32
        ),
    )


def _seed_trajectory(goal_position: np.ndarray, num_seeds: int = 1) -> np.ndarray:
    horizon = 4
    seeds = np.repeat(
        np.asarray(goal_position, dtype=np.float32).reshape(1, 1, 1, 7),
        num_seeds,
        axis=1,
    )
    return np.ascontiguousarray(
        np.repeat(seeds, horizon, axis=2), dtype=np.float32
    )


class T1SurfaceTests(unittest.TestCase):
    def test_module_aliases_and_names_match_t1(self) -> None:
        module = SURFACE["modules"]["curobo.trajectory_optimizer"]
        self.assertEqual(list(trajopt_module.__all__), module["all"])
        records = {
            name: SURFACE["symbols"][f"curobo.trajectory_optimizer.{name}"]
            for name in module["all"]
        }
        self.assertIs(TrajectoryOptimizer, TrajOptSolver)
        self.assertEqual(
            TrajOptSolver.__name__, records["TrajectoryOptimizer"]["class_name"]
        )
        self.assertIs(TrajectoryOptimizerCfg, TrajOptSolverCfg)
        self.assertEqual(
            TrajOptSolverCfg.__name__, records["TrajectoryOptimizerCfg"]["class_name"]
        )
        self.assertIs(TrajectoryOptimizerResult, TrajOptSolverResult)
        self.assertEqual(
            TrajOptSolverResult.__name__,
            records["TrajectoryOptimizerResult"]["class_name"],
        )
        self.assertTrue(dataclasses.is_dataclass(TrajOptSolverCfg))
        self.assertTrue(dataclasses.is_dataclass(TrajOptSolverResult))
        for public_name, cls in (
            ("TrajectoryOptimizer", TrajOptSolver),
            ("TrajectoryOptimizerCfg", TrajOptSolverCfg),
            ("TrajectoryOptimizerResult", TrajOptSolverResult),
        ):
            record = records[public_name]
            self.assertEqual(cls.__name__, record["class_name"])
            self.assertEqual(
                dataclasses.is_dataclass(cls), bool(record["is_dataclass"])
            )
            constructor = record.get("constructor") or {}
            if constructor.get("source") != "not_defined":
                implicit = constructor.get("implicit_parameter")
                if dataclasses.is_dataclass(cls) and implicit is None:
                    implicit = "self"
                _assert_parameter_list(
                    self,
                    f"{public_name}.__init__",
                    cls.__init__,
                    constructor["parameters"],
                    implicit,
                )
            dataclass_fields = (
                {item.name for item in dataclasses.fields(cls)}
                if dataclasses.is_dataclass(cls)
                else set()
            )
            init_names: set[str] = set()
            for value in cls.__dict__.values():
                if inspect.isfunction(value):
                    init_names.update(value.__code__.co_names)
            for member_name, member in record["members"].items():
                kind = member["kind"]
                if kind == "attribute":
                    self.assertTrue(
                        member_name in dataclass_fields or member_name in init_names,
                        f"{public_name}.{member_name}",
                    )
                    continue
                raw = inspect.getattr_static(cls, member_name)
                if kind == "property":
                    self.assertIsInstance(raw, property, member_name)
                    _assert_parameter_list(
                        self,
                        f"{public_name}.{member_name}",
                        raw.fget,
                        member["parameters"],
                        member.get("implicit_parameter"),
                    )
                    continue
                self.assertIn(kind, ("method", "staticmethod"))
                self.assertEqual(
                    kind == "staticmethod", isinstance(raw, staticmethod), member_name
                )
                function = raw.__func__ if isinstance(raw, staticmethod) else raw
                _assert_parameter_list(
                    self,
                    f"{public_name}.{member_name}",
                    function,
                    member["parameters"],
                    member.get("implicit_parameter"),
                )

    def test_result_dataclass_fields_match_t1(self) -> None:
        record = SURFACE["symbols"][
            "curobo.trajectory_optimizer.TrajectoryOptimizerResult"
        ]
        expected_fields = record["dataclass"]["fields"]
        actual_fields = list(dataclasses.fields(TrajOptSolverResult))
        self.assertEqual(
            [field.name for field in actual_fields],
            [field["name"] for field in expected_fields],
        )
        for actual, expected in zip(actual_fields, expected_fields):
            self.assertEqual(actual.kw_only, bool(expected.get("kw_only", False)))
            self.assertEqual(actual.init, bool(expected.get("init", True)))
            default = expected.get("default")
            if default is None:
                continue
            if default.get("kind") == "literal":
                self.assertEqual(actual.default, default.get("value"), actual.name)
                self.assertIs(actual.default_factory, dataclasses.MISSING, actual.name)
            elif default.get("kind") == "factory":
                self.assertIs(actual.default_factory, dict, actual.name)


class TrajOptBehaviorTests(_ContentTestCase):
    def test_metadata_properties_and_kinematics_delegation(self) -> None:
        cfg = _cfg(num_seeds=4)
        solver = TrajectoryOptimizer(cfg)
        try:
            self.assertIs(solver.config, cfg)
            self.assertIsInstance(solver.core, object)
            self.assertEqual(
                solver.joint_names, [f"panda_joint{index}" for index in range(1, 8)]
            )
            self.assertEqual(solver.tool_frames, ["panda_hand"])
            self.assertEqual(solver.action_dim, 7)
            self.assertEqual(solver.action_horizon, cfg.num_knots)
            self.assertEqual(solver.horizon, cfg.native_horizon)
            self.assertEqual(solver.spline_layout, cfg.spline_layout)
            self.assertEqual(solver.native_horizon, cfg.native_horizon)
            self.assertEqual(solver.opt_dim, 7 * cfg.num_knots)
            self.assertIs(solver.device_cfg, cfg.device_cfg)
            self.assertEqual(solver.interpolation_steps, 4)
            self.assertEqual(solver.problem_batch_size, 0)
            self.assertIsInstance(solver.kinematics, Kinematics)
            self.assertEqual(solver.kinematics.joint_names, solver.joint_names)
            default_position = solver.default_joint_position
            self.assertEqual(default_position.shape, (7,))
            self.assertEqual(default_position.dtype, np.float32)
            self.assertTrue(bool(np.isfinite(default_position).all()))
            default_state = solver.default_joint_state
            self.assertIsInstance(default_state, JointState)
            self.assertEqual(default_state.joint_names, solver.joint_names)
            np.testing.assert_allclose(default_state.position, default_position)
            state = solver.compute_kinematics(default_state)
            self.assertEqual(tuple(state.tool_poses.position.shape), (1, 1, 1, 3))
            active = solver.get_active_js(default_state)
            self.assertEqual(active.joint_names, solver.joint_names)
            full = solver.get_full_js(default_state)
            self.assertEqual(
                full.joint_names,
                solver.joint_names + ["panda_finger_joint1", "panda_finger_joint2"],
            )
            self.assertEqual(tuple(full.position.shape), (9,))
            solver.core.reset_seed()
            solver.core.reset_cuda_graph()
        finally:
            solver.destroy()

        bad = TrajectoryOptimizerCfg.create(robot="franka.yml")
        with self.assertRaises(ValueError):
            TrajectoryOptimizer(object())
        with self.assertRaises(NotImplementedError):
            TrajectoryOptimizer(bad, scene_collision_checker=object())

    def test_solve_cspace_interpolates_and_reports_continuity(self) -> None:
        cfg = _cfg()
        solver = TrajectoryOptimizer(cfg)
        try:
            start = _state(solver, START_POSITION)
            goal = _state(solver, GOAL_POSITION)
            result = solver.solve_cspace(goal, start)
            self.assertIsInstance(result, TrajectoryOptimizerResult)
            self.assertEqual(tuple(result.success.shape), (1, 1))
            self.assertEqual(result.success.dtype, np.bool_)
            self.assertTrue(bool(result.success.any()))
            self.assertEqual(tuple(result.solution.shape), (1, 1, cfg.num_knots, 7))
            self.assertEqual(result.solution.dtype, np.float32)
            self.assertIsInstance(result.js_solution, JointState)
            self.assertIsInstance(result.interpolated_trajectory, JointState)
            self.assertEqual(
                tuple(result.interpolated_trajectory.position.shape), (1, 1, 79, 7)
            )
            self.assertEqual(
                tuple(result.interpolated_trajectory.position.shape),
                tuple(result.js_solution.position.shape),
            )
            self.assertEqual(tuple(result.interpolated_last_tstep.shape), (1, 1))
            self.assertEqual(int(result.interpolated_last_tstep[0, 0]), 79)
            self.assertEqual(result.batch_size, 1)
            self.assertEqual(result.num_seeds, 1)
            self.assertIsNone(result.interpolated_metrics)
            self.assertIsNone(result.timeopt_duration)
            self.assertEqual(result.trajectory_source, "trajopt")
            self.assertAlmostEqual(
                float(result.maximum_trajectory_dt), cfg.maximum_trajectory_dt
            )
            self.assertAlmostEqual(
                float(result.minimum_trajectory_dt), cfg.minimum_trajectory_dt
            )
            self.assertGreaterEqual(result.solve_time, 0.0)
            self.assertGreaterEqual(result.total_time, 0.0)
            self.assertEqual(solver.problem_batch_size, 1)
            for field in (
                "solution",
                "js_solution",
                "interpolated_trajectory",
                "interpolated_last_tstep",
                "interpolated_metrics",
                "maximum_trajectory_dt",
                "minimum_trajectory_dt",
                "trajectory_source",
                "timeopt_duration",
            ):
                self.assertTrue(hasattr(result, field), field)
            positions = result.interpolated_trajectory.position
            self.assertTrue(bool(np.isfinite(positions).all()))
            dt = np.asarray(result.interpolated_trajectory.dt, dtype=np.float32)
            self.assertEqual(tuple(dt.shape), (1, 1))
            step = float(dt[0, 0])
            self.assertGreater(step, 0.0)
            self.assertLessEqual(step, cfg.interpolation_dt + 1.0e-6)
            times = np.arange(positions.shape[-2], dtype=np.float32) * step
            gaps = np.diff(times)
            self.assertTrue(bool(np.all(gaps > 0.0)))
            self.assertTrue(bool(np.all(gaps <= cfg.interpolation_dt + 1.0e-6)))
            self.assertTrue(bool(np.isfinite(result.position_error).all()))
            self.assertTrue(bool(np.isfinite(result.rotation_error).all()))
            plan = result.get_interpolated_plan()
            self.assertIsInstance(plan, JointState)
            self.assertEqual(tuple(plan.position.shape), (1, 1, 79, 7))
            interpolated, last_tstep, reallocated = solver.get_interpolated_trajectory(
                result.js_solution
            )
            self.assertIsInstance(interpolated, JointState)
            self.assertEqual(tuple(interpolated.position.shape), (1, 79, 7))
            self.assertEqual(int(last_tstep[0]), 79)
            self.assertFalse(reallocated)
            interpolated_from_result, _, _ = solver.get_interpolated_trajectory(
                result
            )
            np.testing.assert_allclose(
                interpolated_from_result.position[0],
                positions[0, 0],
                atol=1.0e-5,
            )
            motion = result.motion_time()
            self.assertEqual(tuple(np.asarray(motion).shape), (1, 1))
            self.assertAlmostEqual(
                float(np.asarray(motion).reshape(-1)[0]),
                float(positions.shape[-2] - 1) * step,
                places=5,
            )
            self.assertGreater(solver.refine_timestep(result, 0.01), 0.0)
            self.assertLessEqual(solver.refine_timestep(result, 0.01), 0.01 + 1.0e-6)
            required_dt = solver.compute_trajectory_dt(
                result.interpolated_trajectory
            )
            self.assertTrue(bool(np.isfinite(required_dt).all()))
            self.assertTrue(
                bool(
                    (
                        (required_dt >= cfg.minimum_trajectory_dt - 1.0e-6)
                        & (required_dt <= cfg.maximum_trajectory_dt + 1.0e-6)
                    ).all()
                )
            )
        finally:
            solver.destroy()

    def test_solve_pose_with_goal_pose(self) -> None:
        cfg = _cfg()
        solver = TrajectoryOptimizer(cfg)
        try:
            start = _state(solver, START_POSITION)
            goal_state = _state(solver, GOAL_POSITION)
            goal = _goal_from_joints(solver, GOAL_POSITION)
            result = solver.solve_pose(goal, start)
            self.assertIsInstance(result, TrajectoryOptimizerResult)
            self.assertEqual(tuple(result.success.shape), (1, 1))
            self.assertTrue(bool(result.success.any()))
            self.assertIsInstance(result.interpolated_trajectory, JointState)
            positions = result.interpolated_trajectory.position
            self.assertEqual(tuple(positions.shape), (1, 1, 79, 7))
            self.assertTrue(bool(np.isfinite(positions).all()))
            step = float(
                np.asarray(result.interpolated_trajectory.dt).reshape(-1)[0]
            )
            self.assertGreater(step, 0.0)
            self.assertLessEqual(step, cfg.interpolation_dt + 1.0e-6)
            self.assertTrue(bool(np.isfinite(result.position_error).all()))
            self.assertTrue(bool(np.isfinite(result.rotation_error).all()))
            self.assertEqual(result.trajectory_source, "trajopt")
            self.assertIsInstance(goal_state, JointState)
        finally:
            solver.destroy()

    def test_evaluate_seed_methods(self) -> None:
        cfg = _cfg(num_seeds=4)
        solver = TrajectoryOptimizer(cfg)
        try:
            start = _state(solver, START_POSITION)
            goal_state = _state(solver, GOAL_POSITION)
            goal = _goal_from_joints(solver, GOAL_POSITION)
            seed = _seed_trajectory(GOAL_POSITION)
            pose_result = solver.evaluate_pose_seed(
                goal, start, seed, trajectory_source="fitted_seed"
            )
            self.assertIsInstance(pose_result, TrajectoryOptimizerResult)
            self.assertEqual(tuple(pose_result.success.shape), (1, 1))
            self.assertEqual(tuple(pose_result.position_error.shape), (1, 1))
            self.assertTrue(bool(np.isfinite(pose_result.position_error).all()))
            self.assertTrue(bool(np.isfinite(pose_result.rotation_error).all()))
            self.assertTrue(bool(np.isfinite(pose_result.seed_cost).all()))
            self.assertEqual(pose_result.trajectory_source, "fitted_seed")
            self.assertEqual(pose_result.batch_size, 1)
            self.assertEqual(pose_result.num_seeds, 1)
            self.assertIsNone(pose_result.cspace_error)
            cspace_result = solver.evaluate_cspace_seed(
                goal_state, start, seed, trajectory_source="fitted_seed"
            )
            self.assertIsInstance(cspace_result, TrajectoryOptimizerResult)
            self.assertEqual(tuple(cspace_result.success.shape), (1, 1))
            self.assertTrue(bool(np.isfinite(cspace_result.position_error).all()))
            self.assertTrue(bool(np.isfinite(cspace_result.rotation_error).all()))
            self.assertTrue(bool(np.isfinite(cspace_result.cspace_error).all()))
            self.assertTrue(bool(np.isfinite(cspace_result.seed_cost).all()))
            self.assertEqual(cspace_result.trajectory_source, "fitted_seed")
            multi = _seed_trajectory(GOAL_POSITION, num_seeds=2)
            ranked = solver.evaluate_cspace_seed(
                goal_state,
                start,
                multi,
                return_seeds=1,
                seed_valid_mask=np.array([[True, False]]),
            )
            self.assertEqual(tuple(ranked.success.shape), (1, 1))
            self.assertEqual(ranked.num_seeds, 2)
            all_ranked = solver.evaluate_pose_seed(
                goal, start, multi, return_seeds=2
            )
            self.assertEqual(tuple(all_ranked.success.shape), (1, 2))
            self.assertTrue(bool(np.isfinite(all_ranked.seed_cost).all()))
            with self.assertRaises(ValueError):
                solver.evaluate_pose_seed(goal, start, seed, return_seeds=2)
            with self.assertRaises(ValueError):
                solver.evaluate_cspace_seed(
                    goal_state,
                    start,
                    seed,
                    seed_valid_mask=np.array([[False, True]]),
                )
            with self.assertRaises(NotImplementedError):
                solver.evaluate_pose_seed(
                    goal, start, seed, tool_relative_transform_target=object()
                )
            with self.assertRaises(ValueError):
                solver.evaluate_cspace_seed(
                    goal_state, start, seed, trajectory_source=""
                )
        finally:
            solver.destroy()

    def test_tracking_criteria_and_inertial_updates(self) -> None:
        cfg = _cfg(num_seeds=4)
        solver = TrajectoryOptimizer(cfg)
        try:
            start = _state(solver, START_POSITION)
            goal = _goal_from_joints(solver, GOAL_POSITION)
            seed = _seed_trajectory(GOAL_POSITION)
            solver.update_tool_pose_criteria(
                {"panda_hand": ToolPoseCriteria.disabled()}
            )
            disabled = solver.evaluate_pose_seed(goal, start, seed)
            np.testing.assert_allclose(disabled.position_error, 0.0, atol=1.0e-7)
            solver.update_tool_pose_criteria(
                {"panda_hand": ToolPoseCriteria.track_pose()}
            )
            enabled = solver.evaluate_pose_seed(goal, start, seed)
            self.assertGreater(float(enabled.position_error[0, 0]), 1.0e-4)

            solver.disable_tool_pose_tracking()
            np.testing.assert_allclose(
                solver.evaluate_pose_seed(goal, start, seed).position_error,
                0.0,
                atol=1.0e-7,
            )
            solver.enable_tool_pose_tracking()
            solver.disable_tool_pose_tracking(["panda_hand"])
            solver.enable_tool_pose_tracking(["panda_hand"])

            solver.update_tool_relative_transform_criteria(
                {"panda_hand": ToolRelativeTransformCriteria.rigid()}
            )
            self.assertTrue(bool(solver._native.relative_criteria_enabled("panda_hand")))
            solver.update_tool_relative_transform_criteria(
                {"panda_hand": ToolRelativeTransformCriteria.disabled()}
            )
            self.assertFalse(bool(solver._native.relative_criteria_enabled("panda_hand")))

            solver.update_tool_velocity_limit_criteria(
                {"panda_hand": ToolVelocityLimitCriteria.limit(1.5, 2.5)}
            )
            speeds = solver._native.velocity_limit_max_speeds("panda_hand")
            self.assertIsNotNone(speeds)
            self.assertAlmostEqual(speeds[0], 1.5, places=5)
            self.assertAlmostEqual(speeds[1], 2.5, places=5)
            solver.update_tool_velocity_limit_criteria(
                {"panda_hand": ToolVelocityLimitCriteria.disabled()}
            )
            self.assertEqual(
                solver._native.velocity_limit_max_speeds("panda_hand"), (0.0, 0.0)
            )

            solver.disable_joint_position_tracking()
            self.assertFalse(bool(solver._native.joint_position_tracking))
            solver.enable_joint_position_tracking()
            self.assertTrue(bool(solver._native.joint_position_tracking))

            for updater in (
                lambda: solver.enable_tool_pose_tracking(["missing"]),
                lambda: solver.disable_tool_pose_tracking(["missing"]),
                lambda: solver.enable_tool_pose_tracking("panda_hand"),
                lambda: solver.update_tool_pose_criteria(
                    {"missing": ToolPoseCriteria.track_pose()}
                ),
                lambda: solver.update_tool_pose_criteria({"panda_hand": object()}),
                lambda: solver.update_tool_relative_transform_criteria(
                    {"missing": ToolRelativeTransformCriteria.rigid()}
                ),
                lambda: solver.update_tool_relative_transform_criteria(
                    {"panda_hand": object()}
                ),
                lambda: solver.update_tool_velocity_limit_criteria(
                    {"missing": ToolVelocityLimitCriteria.disabled()}
                ),
                lambda: solver.update_tool_velocity_limit_criteria(
                    {"panda_hand": object()}
                ),
            ):
                with self.subTest(updater=updater):
                    with self.assertRaises(ValueError):
                        updater()

            before = solver._native.link_inertial("panda_link1")
            self.assertIsNotNone(before)
            solver.update_link_inertial(
                "panda_link1",
                mass=2.5,
                com=[0.1, 0.2, 0.3],
                inertia=[1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
            )
            updated = solver._native.link_inertial("panda_link1")
            self.assertAlmostEqual(updated[0], 2.5, places=5)
            np.testing.assert_allclose(
                updated[1], np.array([0.1, 0.2, 0.3], dtype=np.float32), atol=1.0e-6
            )
            np.testing.assert_allclose(
                updated[2],
                np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0], dtype=np.float32),
                atol=1.0e-6,
            )
            solver.update_links_inertial(
                {
                    "panda_link1": {"mass": 4.0},
                    "panda_link2": {"com": [0.0, 0.0, 0.1]},
                }
            )
            self.assertAlmostEqual(
                solver._native.link_inertial("panda_link1")[0], 4.0, places=5
            )
            for updater in (
                lambda: solver.update_link_inertial("missing", mass=1.0),
                lambda: solver.update_link_inertial("panda_link1", mass=-1.0),
                lambda: solver.update_link_inertial("panda_link1", com=[0.0, 0.0]),
                lambda: solver.update_link_inertial("panda_link1"),
                lambda: solver.update_link_inertial("", mass=1.0),
                lambda: solver.update_links_inertial({}),
                lambda: solver.update_links_inertial([]),
                lambda: solver.update_links_inertial({"panda_link1": {}}),
                lambda: solver.update_links_inertial(
                    {"panda_link1": {"unknown": 1.0}}
                ),
            ):
                with self.subTest(updater=updater):
                    with self.assertRaises(ValueError):
                        updater()
        finally:
            solver.destroy()

    def test_sample_configs_prepare_and_unsupported_members(self) -> None:
        cfg = _cfg(num_seeds=4)
        solver = TrajectoryOptimizer(cfg)
        try:
            solver.reset_seed()
            samples = solver.sample_configs(5, rejection_ratio=5)
            self.assertEqual(samples.dtype, np.float32)
            self.assertEqual(samples.shape[-1], 7)
            self.assertGreaterEqual(samples.shape[0], 1)
            self.assertLessEqual(samples.shape[0], 5)
            self.assertTrue(bool(np.isfinite(samples).all()))
            with self.assertRaises(ValueError):
                solver.sample_configs(2, rejection_ratio=0)
            with self.assertRaises(ValueError):
                solver.sample_configs("many")
            zero = solver.sample_configs(0)
            self.assertEqual(tuple(zero.shape), (1, 7))
            self.assertTrue(bool(np.all(zero == 0.0)))
            for attribute in (
                "optimizer",
                "metrics_rollout",
                "auxiliary_rollout",
                "additional_metrics_rollouts",
                "optimizer_rollouts",
                "transition_model",
                "scene_collision_checker",
                "goal_registry_manager",
                "solve_state",
                "seed_manager",
                "result_processor",
            ):
                with self.subTest(attribute=attribute):
                    with self.assertRaises(NotImplementedError):
                        getattr(solver, attribute)
            with self.assertRaises(NotImplementedError):
                solver.get_all_rollout_instances()
            with self.assertRaises(NotImplementedError):
                solver.prepare_action_seeds(1, 2)
            with self.assertRaises(NotImplementedError):
                solver.prepare_trajectory_seeds(1, 2, solver.default_joint_state)
            with self.assertRaises(NotImplementedError):
                solver.debug_dump("/tmp/curobo_py_trajopt_probe_debug")
            result = solver.solve_cspace(
                _state(solver, GOAL_POSITION), _state(solver, START_POSITION)
            )
            with self.assertRaises(NotImplementedError):
                result.get_trajectory()
        finally:
            solver.destroy()

    def test_update_world_and_goal_in_collision_returns_failure(self) -> None:
        cfg = _cfg()
        solver = TrajectoryOptimizer(cfg)
        try:
            start = _state(solver, START_POSITION)
            goal = _state(solver, GOAL_POSITION)
            blocked_scene = Scene(
                cuboid=[
                    Cuboid(
                        name="block",
                        dims=[4.0, 4.0, 4.0],
                        pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                    )
                ]
            )
            solver.update_world(blocked_scene)
            failed = solver.solve_cspace(goal, start)
            self.assertEqual(tuple(failed.success.shape), (1, 1))
            self.assertFalse(bool(failed.success.any()))
            self.assertIsNone(failed.solution)
            self.assertIsNone(failed.interpolated_trajectory)
            self.assertIsNone(failed.js_solution)
            self.assertIsNone(failed.get_interpolated_plan())
            self.assertIn("reason", failed.debug_info)
            with self.assertRaises(NotImplementedError):
                failed.get_trajectory()
            solver.update_world(Scene())
            recovered = solver.solve_cspace(goal, start)
            self.assertTrue(bool(recovered.success.any()))
            with self.assertRaises(ValueError):
                solver.update_world(None)
            with self.assertRaises(NotImplementedError):
                solver.solve_cspace(goal, start, seed_traj=np.zeros((1, 1, 4, 7)))
            with self.assertRaises(NotImplementedError):
                solver.solve_cspace(goal, start, dt=0.05)
            with self.assertRaises(NotImplementedError):
                solver.solve_cspace(goal, start, return_seeds=2)
            with self.assertRaises(NotImplementedError):
                solver.solve_cspace(
                    goal, start, tool_relative_transform_target=object()
                )
        finally:
            solver.destroy()

    def test_input_validation_nan_target_and_destroyed_handle(self) -> None:
        cfg = _cfg(num_seeds=4)
        solver = TrajectoryOptimizer(cfg)
        try:
            start = _state(solver, START_POSITION)
            goal_state = _state(solver, GOAL_POSITION)
            goal = _goal_from_joints(solver, GOAL_POSITION)
            bad_position = goal.position.copy()
            bad_position[0, 0, 0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                GoalToolPose(
                    tool_frames=list(goal.tool_frames),
                    position=bad_position,
                    quaternion=goal.quaternion,
                )
            mutated = GoalToolPose(
                tool_frames=list(goal.tool_frames),
                position=goal.position.copy(),
                quaternion=goal.quaternion,
            )
            mutated.position[0, 0, 0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                solver.solve_pose(mutated, start)
            unknown_goal = GoalToolPose(
                tool_frames=["no_such_frame"],
                position=goal.position.copy(),
                quaternion=goal.quaternion,
            )
            with self.assertRaises(ValueError):
                solver.solve_pose(unknown_goal, start)
            with self.assertRaises(ValueError):
                solver.solve_pose("not a goal", start)
            with self.assertRaises(ValueError):
                solver.solve_pose(goal, "not a state")
            bad_state = _state(solver, START_POSITION)
            bad_state.position[0] = np.nan
            with self.assertRaises(ValueError):
                solver.solve_cspace(goal_state, bad_state)
            with self.assertRaises(ValueError):
                solver.solve_cspace(
                    JointState.from_position(np.zeros((1, 6), dtype=np.float32)),
                    start,
                )
            with self.assertRaises(NotImplementedError):
                solver.solve_pose(goal, start, seed_config=object())
            with self.assertRaises(NotImplementedError):
                solver.solve_pose(goal, start, return_seeds=2)
            with self.assertRaises(NotImplementedError):
                solver.solve_pose(goal, start, track_intermediate=True)
            with self.assertRaises(NotImplementedError):
                solver.solve_pose(
                    goal, start, tool_relative_transform_target=object()
                )
            with self.assertRaises(NotImplementedError):
                solver.solve_pose(goal, start, use_implicit_goal=True)
            with self.assertRaises(NotImplementedError):
                solver.solve_pose(
                    goal, start, goal_state=goal_state, use_implicit_goal=False
                )
            explicit = solver.solve_pose(
                goal, start, goal_state=goal_state, use_implicit_goal=True
            )
            self.assertTrue(bool(explicit.success.any()))
            with self.assertRaises(ValueError):
                solver.solve_cspace(
                    goal_state,
                    start,
                    finetune_attempts=-1,
                )
            with self.assertRaises((ValueError, NotImplementedError)):
                solver.update_world(object())
            solver.reset_shape()
            self.assertEqual(solver.problem_batch_size, 0)
            solver.reset_seed()
            solver.reset_cuda_graph()
            recovered = solver.solve_cspace(goal_state, start)
            self.assertTrue(bool(recovered.success.any()))
        finally:
            solver.destroy()
        solver.destroy()
        with self.assertRaises(RuntimeError):
            _ = solver.joint_names
        with self.assertRaises(RuntimeError):
            solver.solve_cspace(goal_state, start)
        with self.assertRaises(RuntimeError):
            solver.sample_configs(2)

    def test_result_helpers(self) -> None:
        cfg = _cfg(num_seeds=4)
        solver = TrajectoryOptimizer(cfg)
        try:
            result = solver.solve_cspace(
                _state(solver, GOAL_POSITION), _state(solver, START_POSITION)
            )
            cloned = result.clone()
            self.assertIsInstance(cloned, TrajOptSolverResult)
            self.assertIsNot(cloned.solution, result.solution)
            np.testing.assert_allclose(cloned.solution, result.solution)
            np.testing.assert_array_equal(cloned.success, result.success)
            original = result.solution.copy()
            cloned.solution[0, 0, 0, 0] += 1.0
            np.testing.assert_allclose(result.solution, original)
            self.assertIs(result.get_topk_seeds(1), result)
            with self.assertRaises(ValueError):
                result.get_topk_seeds(2)
            with self.assertRaises(ValueError):
                result.get_topk_seeds(0)
        finally:
            solver.destroy()

        def make_result(
            success: List[List[bool]],
            costs: List[List[float]],
            solution_offset: float = 0.0,
        ) -> TrajOptSolverResult:
            success_array = np.asarray(success, dtype=bool)
            cost_array = np.asarray(costs, dtype=np.float32)
            batch, seeds = success_array.shape
            solution = np.full((batch, seeds, 3, 2), solution_offset, dtype=np.float32)
            positions = np.full((batch, seeds, 4, 2), solution_offset, dtype=np.float32)
            return TrajOptSolverResult(
                success=success_array,
                solution=solution,
                js_solution=JointState(
                    position=positions.copy(),
                    joint_names=["j1", "j2"],
                    dt=np.full((batch, seeds), 0.1, dtype=np.float32),
                ),
                position_error=cost_array.copy(),
                rotation_error=cost_array.copy(),
                seed_cost=cost_array.copy(),
                seed_rank=np.tile(np.arange(seeds, dtype=np.int64), (batch, 1)),
                total_cost_reshaped=cost_array.copy(),
                feasible=success_array.copy(),
                batch_size=batch,
                num_seeds=seeds,
                interpolated_trajectory=JointState(
                    position=positions.copy(),
                    joint_names=["j1", "j2"],
                    dt=np.full((batch, seeds), 0.1, dtype=np.float32),
                ),
                interpolated_last_tstep=np.full(
                    (batch, seeds), 4, dtype=np.int64
                ),
                timeopt_duration=None,
            )

        destination = make_result([[False, False]], [[0.0, 0.0]])
        source = make_result([[False, True]], [[9.0, 4.0]], solution_offset=2.0)
        destination.copy_successful_solutions(source)
        np.testing.assert_array_equal(destination.success, [[False, True]])
        np.testing.assert_allclose(destination.position_error, [[0.0, 4.0]])
        np.testing.assert_allclose(destination.seed_cost, [[0.0, 4.0]])
        np.testing.assert_allclose(
            destination.solution[0, 1], source.solution[0, 1]
        )
        with self.assertRaises(ValueError):
            destination.copy_successful_solutions(
                make_result([[False, False], [False, False]], [[0.0, 0.0], [0.0, 0.0]])
            )
        with self.assertRaises(ValueError):
            destination.copy_successful_solutions("other")

        destination_batch = make_result(
            [[False, False], [False, False]], [[0.0, 0.0], [0.0, 0.0]]
        )
        source_batch = make_result(
            [[True, False], [False, True]], [[1.0, 2.0], [3.0, 4.0]]
        )
        source_batch.solution[1, 1, :, :] = 7.0
        destination_batch.copy_at_batch_indices(
            source_batch, np.array([False, True])
        )
        np.testing.assert_array_equal(
            destination_batch.success, [[False, False], [False, True]]
        )
        np.testing.assert_allclose(
            destination_batch.position_error, [[0.0, 0.0], [3.0, 4.0]]
        )
        np.testing.assert_allclose(destination_batch.solution[1, 1], 7.0)
        with self.assertRaises(ValueError):
            destination_batch.copy_at_batch_indices(source_batch, "mask")

        rankable = make_result([[False, True]], [[1.0, 5.0]])
        rankable.process_metrics_and_rank_seeds()
        self.assertEqual(int(rankable.seed_rank[0, 0]), 1)
        top = rankable.get_topk_seeds(1)
        self.assertEqual(top.num_seeds, 1)
        self.assertEqual(tuple(top.success.shape), (1, 1))
        self.assertTrue(bool(top.success[0, 0]))
        np.testing.assert_allclose(top.solution[0, 0], rankable.solution[0, 1])
        self.assertIs(rankable.get_topk_seeds(2), rankable)
        motion = make_result([[True, False]], [[0.0, 1.0]]).motion_time()
        self.assertEqual(tuple(np.asarray(motion).shape), (1, 2))
        np.testing.assert_allclose(motion, np.full((1, 2), 0.3, dtype=np.float32))
        two = make_result([[True, False]], [[0.0, 1.0]])
        two.interpolated_last_tstep = np.array([[4, 0]], dtype=np.int64)
        trimmed = two.get_interpolated_plan()
        self.assertIsInstance(trimmed, JointState)
        self.assertEqual(tuple(trimmed.position.shape), (1, 2, 4, 2))
        two.interpolated_last_tstep = np.array([4, 0], dtype=np.int64)
        with self.assertRaises(ValueError):
            two.get_interpolated_plan()
        failed = make_result([[False]], [[1.0]])
        failed.interpolated_last_tstep = np.array([[0]], dtype=np.int64)
        self.assertIsNone(failed.get_interpolated_plan())


if __name__ == "__main__":
    unittest.main()
