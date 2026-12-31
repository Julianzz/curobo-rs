# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior, failure, and T1-surface tests for curobo_py.model_predictive_control."""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from curobo_py import model_predictive_control as mpc_module
from curobo_py.kinematics import Kinematics
from curobo_py.model_predictive_control import (
    ModelPredictiveControl,
    ModelPredictiveControlCfg,
    ModelPredictiveControlResult,
    MPCSolver,
    MPCSolverCfg,
    MPCSolverResult,
)
from curobo_py.types import (
    DeviceCfg,
    GoalToolPose,
    JointState,
    Pose,
    ToolRelativeTransformTarget,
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


def _state(position: np.ndarray, names: List[str]) -> JointState:
    return JointState.from_position(
        np.ascontiguousarray(position, dtype=np.float32), joint_names=names
    )


def _goal_tool_pose(
    solver: ModelPredictiveControl, joint_position: np.ndarray
) -> GoalToolPose:
    state = solver.compute_kinematics(
        _state(joint_position, solver.joint_names)
    )
    tool_poses = state.tool_poses
    position = np.asarray(tool_poses.position, dtype=np.float32)
    quaternion = np.asarray(tool_poses.quaternion, dtype=np.float32)
    frame = solver.tool_frames[0]
    pose = Pose(
        position=position.reshape(-1, 3),
        quaternion=quaternion.reshape(-1, 4),
    )
    return GoalToolPose.from_poses({frame: pose})


def _joint_limits(
    solver: ModelPredictiveControl,
) -> tuple[np.ndarray, np.ndarray]:
    limits = solver.kinematics.get_joint_limits()
    position = np.asarray(limits.position, dtype=np.float32)
    return position[0], position[1]


class T1SurfaceTests(_ContentTestCase):
    def test_module_all_and_aliases_match_t1(self) -> None:
        module = SURFACE["modules"]["curobo.model_predictive_control"]
        records = {
            name: SURFACE["symbols"][f"curobo.model_predictive_control.{name}"]
            for name in module["all"]
        }
        self.assertEqual(list(mpc_module.__all__), module["all"])
        self.assertIs(ModelPredictiveControl, MPCSolver)
        self.assertEqual(MPCSolver.__name__, records["ModelPredictiveControl"]["class_name"])
        self.assertIs(ModelPredictiveControlCfg, MPCSolverCfg)
        self.assertEqual(
            MPCSolverCfg.__name__, records["ModelPredictiveControlCfg"]["class_name"]
        )
        self.assertIs(ModelPredictiveControlResult, MPCSolverResult)
        self.assertEqual(
            MPCSolverResult.__name__,
            records["ModelPredictiveControlResult"]["class_name"],
        )

    def test_solver_members_match_t1_signatures(self) -> None:
        record = SURFACE["symbols"][
            "curobo.model_predictive_control.ModelPredictiveControl"
        ]
        cls = ModelPredictiveControl
        constructor = record["constructor"]
        _assert_parameter_list(
            self,
            "ModelPredictiveControl.__init__",
            cls.__init__,
            constructor["parameters"],
            constructor.get("implicit_parameter"),
        )
        declared_attributes = set()
        for value in cls.__dict__.values():
            if inspect.isfunction(value):
                declared_attributes.update(value.__code__.co_names)
        for member_name, member in record["members"].items():
            kind = member["kind"]
            if kind == "attribute":
                self.assertTrue(
                    member_name in declared_attributes,
                    f"instance attribute {member_name} is not assigned",
                )
                continue
            raw = inspect.getattr_static(cls, member_name)
            if kind == "property":
                self.assertIsInstance(raw, property, member_name)
                _assert_parameter_list(
                    self,
                    f"ModelPredictiveControl.{member_name}",
                    raw.fget,
                    member["parameters"],
                    member.get("implicit_parameter"),
                )
                continue
            self.assertEqual(kind, "method", member_name)
            self.assertTrue(inspect.isfunction(raw), member_name)
            _assert_parameter_list(
                self,
                f"ModelPredictiveControl.{member_name}",
                raw,
                member["parameters"],
                member.get("implicit_parameter"),
            )

    def test_result_dataclass_fields_and_methods_match_t1(self) -> None:
        record = SURFACE["symbols"][
            "curobo.model_predictive_control.ModelPredictiveControlResult"
        ]
        expected_fields = record["dataclass"]["fields"]
        actual_fields = list(dataclasses.fields(MPCSolverResult))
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
        for member_name, member in record["members"].items():
            if member["kind"] != "method":
                continue
            raw = inspect.getattr_static(MPCSolverResult, member_name)
            self.assertTrue(inspect.isfunction(raw), member_name)
            _assert_parameter_list(
                self,
                f"ModelPredictiveControlResult.{member_name}",
                raw,
                member["parameters"],
                member.get("implicit_parameter"),
            )


class MPCBehaviorTests(_ContentTestCase):
    def setUp(self) -> None:
        self.cfg = MPCSolverCfg.create(robot="franka.yml")
        self.solver = ModelPredictiveControl(self.cfg)
        self.start = _state(START_POSITION, self.solver.joint_names)

    def tearDown(self) -> None:
        self.solver.destroy()

    def _setup_with_goal(self) -> GoalToolPose:
        self.solver.setup(self.start)
        self.solver.update_current_state(self.start)
        goal = _goal_tool_pose(self.solver, GOAL_POSITION)
        self.assertTrue(self.solver.update_goal_tool_poses(goal))
        return goal

    def test_metadata_properties_and_kinematics(self) -> None:
        solver = self.solver
        self.assertIs(solver.config, self.cfg)
        self.assertIsInstance(solver.kinematics, Kinematics)
        self.assertEqual(
            solver.joint_names, [f"panda_joint{index}" for index in range(1, 8)]
        )
        self.assertEqual(solver.tool_frames, ["panda_hand"])
        self.assertEqual(solver.kinematics.joint_names, solver.joint_names)
        self.assertEqual(solver.action_dim, 7)
        self.assertEqual(solver.action_horizon, 16)
        self.assertEqual(solver.horizon, 81)
        self.assertEqual(solver.interpolation_steps, 4)
        self.assertEqual(solver.device_cfg, self.cfg.device_cfg)
        self.assertEqual(solver.problem_batch_size, 0)
        default_position = solver.default_joint_position
        self.assertEqual(default_position.shape, (7,))
        self.assertEqual(default_position.dtype, np.float32)
        self.assertTrue(bool(np.isfinite(default_position).all()))
        default_state = solver.default_joint_state
        self.assertIsInstance(default_state, JointState)
        self.assertEqual(default_state.joint_names, solver.joint_names)
        state = solver.compute_kinematics(default_state)
        self.assertEqual(tuple(state.tool_poses.position.shape), (1, 1, 1, 3))
        active = solver.get_active_js(default_state)
        self.assertEqual(active.joint_names, solver.joint_names)
        full = solver.get_full_js(active)
        self.assertEqual(full.joint_names[: len(solver.joint_names)], solver.joint_names)
        self.assertGreaterEqual(len(full.joint_names), len(solver.joint_names))
        self.assertIsNotNone(solver.core.kinematics)

    def test_setup_goal_and_three_step_loop(self) -> None:
        solver = self.solver
        goal = self._setup_with_goal()
        self.assertEqual(solver.problem_batch_size, 1)
        lower, upper = _joint_limits(solver)
        current = START_POSITION
        for step in range(3):
            result = solver.optimize_next_action(_state(current, solver.joint_names))
            self.assertIsInstance(result, ModelPredictiveControlResult)
            self.assertTrue(bool(result.success.all()), f"step {step}")
            self.assertEqual(result.success.shape, (1, 1))
            self.assertIsNotNone(result.next_action)
            action = np.asarray(result.next_action.position, dtype=np.float32)
            self.assertEqual(action.shape, (1, 7))
            self.assertTrue(bool(np.isfinite(action).all()))
            self.assertTrue(bool(np.all(action >= lower - 1.0e-5)))
            self.assertTrue(bool(np.all(action <= upper + 1.0e-5)))
            self.assertIsNotNone(result.action_buffer)
            buffer = np.asarray(result.action_buffer, dtype=np.float32)
            self.assertEqual(buffer.shape, (1, 16, 7))
            self.assertTrue(bool(np.isfinite(buffer).all()))
            self.assertTrue(bool(np.all(buffer >= lower - 1.0e-5)))
            self.assertTrue(bool(np.all(buffer <= upper + 1.0e-5)))
            self.assertIsNotNone(result.action_sequence)
            self.assertEqual(result.action_sequence.position.shape, (1, 16, 7))
            self.assertIsNotNone(result.full_action_sequence)
            self.assertIsNotNone(result.robot_state_sequence)
            self.assertAlmostEqual(float(result.action_dt), 0.02, places=6)
            current = action.reshape(-1).copy()
        counters = solver._native.stats()["reuse_counters"]
        self.assertEqual(counters["cold_solves"], 1)
        self.assertEqual(counters["warm_solves"], 2)
        self.assertEqual(counters["shifts"], 2)
        self.assertEqual(counters["hot_path_allocations"], 0)
        self.assertEqual(
            solver.update_goal_tool_poses(goal, use_best_effort_ik=True), True
        )

    def test_goal_sequence_cold_warm_and_seed_updates(self) -> None:
        solver = self.solver
        goal = self._setup_with_goal()
        sequence = solver.optimize_action_sequence(self.start)
        self.assertTrue(bool(sequence.success.all()))
        self.assertIsNotNone(sequence.action_sequence)
        self.assertEqual(sequence.action_sequence.position.shape, (1, 16, 7))
        seed = np.asarray(sequence.action_sequence.position, dtype=np.float32).copy()
        before = solver._native.stats()["reuse_counters"]
        solver.update_seed_trajectory(seed)
        after_seed = solver._native.stats()["reuse_counters"]
        self.assertEqual(after_seed["buffer_allocations"], before["buffer_allocations"])
        warm = solver.optimize_action_sequence(self.start)
        self.assertTrue(bool(warm.success.all()))
        self.assertEqual(solver._native.stats()["reuse_counters"]["warm_solves"], 1)
        solver.update_seed_trajectory_from_goal_state(
            _state(GOAL_POSITION, solver.joint_names)
        )
        seeded = solver.optimize_next_action(self.start)
        self.assertTrue(bool(seeded.success.all()))
        solver.cold_start_solve(self.start)
        solver.warm_start_solve(self.start)
        self.assertEqual(solver._native.stats()["status"], "solved")
        self.solver.update_goal_state(_state(GOAL_POSITION, solver.joint_names))
        update_goal = solver.optimize_next_action(self.start)
        self.assertTrue(bool(update_goal.success.all()))

    def test_default_goal_and_reset_semantics(self) -> None:
        solver = self.solver
        solver.setup(self.start)
        solver.set_default_goal_from_current_state(self.start)
        default_result = solver.optimize_next_action(self.start)
        self.assertTrue(bool(default_result.success.all()))
        next_position = np.asarray(default_result.next_action.position, dtype=np.float32)
        np.testing.assert_allclose(next_position.reshape(-1), START_POSITION, atol=2.0e-2)
        moved = GOAL_POSITION.copy()
        solver.update_current_state(_state(moved, solver.joint_names))
        solver.reset_robot(self.start)
        current = np.asarray(solver._native.current_state(), dtype=np.float32).reshape(-1)
        np.testing.assert_allclose(current, START_POSITION, atol=1.0e-6)
        cold_before = solver._native.stats()["reuse_counters"]["cold_solves"]
        after_reset = solver.optimize_next_action(self.start)
        self.assertTrue(bool(after_reset.success.all()))
        self.assertEqual(
            solver._native.stats()["reuse_counters"]["cold_solves"], cold_before + 1
        )
        solver.reset_robot_id(self.start, np.array([0], dtype=np.int32))
        with self.assertRaises(ValueError):
            solver.reset_robot_id(self.start, np.array([1], dtype=np.int32))
        with self.assertRaises(ValueError):
            solver.reset_robot_id(self.start, np.array([], dtype=np.int32))

    def test_prepare_safe_deceleration_trajectory(self) -> None:
        solver = self.solver
        solver.setup(self.start)
        lower, upper = _joint_limits(solver)
        zero_velocity = np.zeros((1, 7), dtype=np.float32)
        hold_state = JointState(
            position=START_POSITION.reshape(1, 7).astype(np.float32),
            velocity=zero_velocity,
            joint_names=solver.joint_names,
        )
        hold = solver.prepare_safe_deceleration_trajectory(
            hold_state, np.array([True])
        )
        self.assertEqual(hold.shape, (1, 16, 7))
        self.assertEqual(hold.dtype, np.float32)
        self.assertTrue(bool(np.isfinite(hold).all()))
        np.testing.assert_allclose(
            hold[0], np.tile(START_POSITION, (16, 1)), atol=1.0e-6
        )
        velocity = np.zeros((1, 7), dtype=np.float32)
        velocity[0, 0] = 0.5
        moving_state = JointState(
            position=START_POSITION.reshape(1, 7).astype(np.float32),
            velocity=velocity,
            joint_names=solver.joint_names,
        )
        decel = solver.prepare_safe_deceleration_trajectory(
            moving_state, np.array([True]), deceleration_time=0.25
        )
        self.assertEqual(decel.shape, (1, 16, 7))
        self.assertTrue(bool(np.isfinite(decel).all()))
        self.assertTrue(bool(np.all(decel >= lower - 1.0e-5)))
        self.assertTrue(bool(np.all(decel <= upper + 1.0e-5)))
        self.assertGreater(float(np.abs(decel[0, 0, 0] - START_POSITION[0])), 0.0)
        mask_false = solver.prepare_safe_deceleration_trajectory(
            moving_state, np.array([False])
        )
        np.testing.assert_allclose(
            mask_false[0], np.tile(START_POSITION, (16, 1)), atol=1.0e-6
        )
        with self.assertRaises(ValueError):
            solver.prepare_safe_deceleration_trajectory(
                moving_state, np.array([True]), deceleration_profile="cosine"
            )
        with self.assertRaises(ValueError):
            solver.prepare_safe_deceleration_trajectory(
                moving_state, np.array([True]), deceleration_time=-1.0
            )
        with self.assertRaises(ValueError):
            solver.prepare_safe_deceleration_trajectory(
                moving_state, np.array([True, False])
            )

    def test_relative_target_and_goal_update_validation(self) -> None:
        solver = self.solver
        goal = self._setup_with_goal()
        target = ToolRelativeTransformTarget(
            reference_tool_frame="panda_hand",
            tool_frames=["panda_hand"],
            position=np.zeros((1, 1, 3), dtype=np.float32),
            quaternion=np.array([[[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32),
        )
        self.assertEqual(solver.update_tool_relative_transform_target(target), None)
        unknown = ToolRelativeTransformTarget(
            reference_tool_frame="ghost",
            tool_frames=["ghost"],
            position=np.zeros((1, 1, 3), dtype=np.float32),
            quaternion=np.array([[[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32),
        )
        with self.assertRaises(ValueError):
            solver.update_tool_relative_transform_target(unknown)
        solver.setup(self.start, tool_relative_transform_target=target)
        with self.assertRaises(NotImplementedError):
            solver.update_goal_tool_poses(goal, run_ik=False)
        with self.assertRaises(NotImplementedError):
            solver.update_goal_tool_poses(goal, use_ik_goal=False)
        with self.assertRaises(ValueError):
            solver.update_goal_state(
                _state(GOAL_POSITION, solver.joint_names),
                robot_ids=np.array([0], dtype=np.int32),
            )
        unreachable = GoalToolPose.from_poses(
            {
                "panda_hand": Pose(
                    position=np.array([[100.0, 0.0, 0.0]], dtype=np.float32),
                    quaternion=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                )
            }
        )
        self.assertFalse(solver.update_goal_tool_poses(unreachable))
        with self.assertRaises(ValueError):
            solver.setup(self.start, tool_frames=[])
        with self.assertRaises(ValueError):
            solver.setup(self.start, tool_frames=["not_a_frame"])

    def test_configuration_weights_and_unsupported_configs(self) -> None:
        solver = self.solver
        self.assertAlmostEqual(float(solver._native.scene_collision_weight), 10000.0)
        self.assertAlmostEqual(float(solver._native.self_collision_weight), 100000.0)
        cfg_no_self = MPCSolverCfg.create(robot="franka.yml", self_collision_check=False)
        solver_no_self = ModelPredictiveControl(cfg_no_self)
        try:
            self.assertAlmostEqual(
                float(solver_no_self._native.self_collision_weight), 0.0
            )
        finally:
            solver_no_self.destroy()
        for kwargs in (
            {"max_batch_size": 2},
            {"max_goalset": 2},
            {"use_graph_seed": True, "num_seeds": 2},
            {"scene_model": "collision_table.yml"},
        ):
            cfg = (
                MPCSolverCfg.create(robot="franka.yml", **kwargs)
                if not ("use_graph_seed" in kwargs and kwargs.get("num_seeds") == 2)
                else None
            )
            if cfg is None:
                with self.assertRaises(ValueError):
                    MPCSolverCfg.create(robot="franka.yml", **kwargs)
                continue
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(NotImplementedError):
                    ModelPredictiveControl(cfg)
        with self.assertRaises(ValueError):
            ModelPredictiveControl(object())

    def test_failures_and_destroy(self) -> None:
        solver = ModelPredictiveControl(self.cfg)
        try:
            with self.assertRaises(ValueError):
                solver.optimize_next_action(self.start)
            with self.assertRaises(ValueError):
                solver.update_goal_state(_state(GOAL_POSITION, solver.joint_names))
            solver.setup(
                self.start,
                tool_frames=["panda_hand"],
                dt=np.array([0.05], dtype=np.float32),
            )
            valid_dt_result = solver.optimize_next_action(self.start)
            self.assertTrue(bool(valid_dt_result.success.all()))
            with self.assertRaises(ValueError):
                solver.setup(self.start, dt=np.array([0.0], dtype=np.float32))
            with self.assertRaises(ValueError):
                solver.setup(self.start, dt=np.array([np.nan], dtype=np.float32))
            with self.assertRaises(ValueError):
                solver.setup(self.start, dt=np.array([0.1, 0.2], dtype=np.float32))
            bad = START_POSITION.copy()
            bad[0] = 9.0
            with self.assertRaises(ValueError):
                solver.update_current_state(_state(bad, solver.joint_names))
            with self.assertRaises(ValueError):
                solver.update_goal_state(_state(bad, solver.joint_names))
            with self.assertRaises(ValueError):
                solver.update_current_state(_state(START_POSITION[:6], solver.joint_names[:6]))
            with self.assertRaises(ValueError):
                solver.update_seed_trajectory(
                    np.zeros((2, 7), dtype=np.float32)
                )
            solver.update_current_state(self.start)
            goal = _goal_tool_pose(solver, GOAL_POSITION)
            self.assertTrue(solver.update_goal_tool_poses(goal))
            solver.destroy()
            with self.assertRaises(RuntimeError):
                solver.optimize_next_action(self.start)
            with self.assertRaises(RuntimeError):
                solver.update_goal_tool_poses(goal)
            with self.assertRaises(RuntimeError):
                _ = solver.action_dim
            self.assertEqual(solver.destroy(), None)
        finally:
            if not solver._destroyed:
                solver.destroy()

    def test_graph_seed_methods_never_claim_cpu_success(self) -> None:
        solver = self.solver
        solver.setup(self.start)
        goal = _goal_tool_pose(solver, GOAL_POSITION)
        with self.assertRaises(ValueError):
            solver.warmup_graph_seed()
        with self.assertRaises(ValueError):
            solver.update_goal_tool_poses_with_graph_seed(goal)
        cfg = MPCSolverCfg.create(robot="franka.yml", use_graph_seed=True)
        graph_solver = ModelPredictiveControl(cfg)
        try:
            self.assertIsNotNone(graph_solver.graph_planner)
            self.assertIsNotNone(graph_solver.graph_seed_fitter)
            graph_solver.setup(self.start)
            with self.assertRaises(NotImplementedError) as warmup:
                graph_solver.warmup_graph_seed()
            self.assertIn("[RUST_BLOCKED_ALGORITHM]", str(warmup.exception))
            self.assertEqual(graph_solver.last_graph_seed_success, False)
            self.assertEqual(graph_solver.last_graph_seed_time, 0.0)
            with self.assertRaises(ValueError):
                graph_solver.warmup_graph_seed(0)
            graph_goal = _goal_tool_pose(graph_solver, GOAL_POSITION)
            with self.assertRaises(NotImplementedError) as seeded:
                graph_solver.update_goal_tool_poses_with_graph_seed(graph_goal)
            self.assertIn("[RUST_BLOCKED_ALGORITHM]", str(seeded.exception))
            self.assertEqual(graph_solver.last_graph_seed_success, False)
            self.assertEqual(graph_solver.last_graph_seed_time, 0.0)
        finally:
            graph_solver.destroy()

    def test_unsupported_members_and_noop_resets(self) -> None:
        solver = self.solver
        solver.setup(self.start)
        for property_name in (
            "optimizer",
            "metrics_rollout",
            "auxiliary_rollout",
            "additional_metrics_rollouts",
            "transition_model",
            "scene_collision_checker",
            "goal_registry_manager",
            "solve_state",
            "seed_manager",
        ):
            with self.subTest(property=property_name):
                with self.assertRaises(NotImplementedError) as caught:
                    getattr(solver, property_name)
                self.assertIn("[OUT_OF_SCOPE_INTERNALS]", str(caught.exception))
        for name, call in (
            ("sample_configs", lambda: solver.sample_configs(2)),
            ("update_link_inertial", lambda: solver.update_link_inertial("panda_link0")),
            ("update_links_inertial", lambda: solver.update_links_inertial({})),
            ("prepare_action_seeds", lambda: solver.prepare_action_seeds(1, 2)),
            (
                "prepare_trajectory_seeds",
                lambda: solver.prepare_trajectory_seeds(1, 2, self.start),
            ),
            (
                "update_tool_pose_criteria",
                lambda: solver.update_tool_pose_criteria({}),
            ),
            (
                "update_tool_relative_transform_criteria",
                lambda: solver.update_tool_relative_transform_criteria({}),
            ),
            (
                "update_tool_velocity_limit_criteria",
                lambda: solver.update_tool_velocity_limit_criteria({}),
            ),
            ("enable_tool_pose_tracking", solver.enable_tool_pose_tracking),
            ("disable_tool_pose_tracking", solver.disable_tool_pose_tracking),
            ("enable_joint_position_tracking", solver.enable_joint_position_tracking),
            ("disable_joint_position_tracking", solver.disable_joint_position_tracking),
        ):
            with self.subTest(member=name):
                with self.assertRaises(NotImplementedError) as caught:
                    call()
                message = str(caught.exception)
                self.assertTrue(
                    any(
                        category in message
                        for category in (
                            "[RUST_BLOCKED_ALGORITHM]",
                            "[OUT_OF_SCOPE_INTERNALS]",
                        )
                    ),
                    message,
                )
        with self.assertRaises(NotImplementedError) as debug:
            solver.debug_dump("/tmp/curobo_py_mpc_probe_debug")
        self.assertIn("[CUDA_ONLY]", str(debug.exception))
        self.assertEqual(solver.reset_shape(), None)
        self.assertEqual(solver.reset_seed(), None)
        self.assertEqual(solver.reset_cuda_graph(), None)
        with self.assertRaises(NotImplementedError):
            solver.get_all_rollout_instances()

    def test_result_clone_and_copy_methods(self) -> None:
        self._setup_with_goal()
        result = self.solver.optimize_action_sequence(self.start)
        cloned = result.clone()
        self.assertTrue(bool(cloned.success.all()))
        self.assertEqual(
            cloned.action_sequence.position.shape, result.action_sequence.position.shape
        )
        np.testing.assert_allclose(
            cloned.action_sequence.position, result.action_sequence.position
        )
        self.assertFalse(
            np.shares_memory(
                cloned.action_sequence.position, result.action_sequence.position
            )
        )
        destination = MPCSolverResult(
            success=np.array([[False]], dtype=bool),
            position_error=np.array([[1.0]], dtype=np.float32),
            seed_cost=np.array([[1.0]], dtype=np.float32),
            action_buffer=np.zeros((1, 2, 7), dtype=np.float32),
        )
        source = MPCSolverResult(
            success=np.array([[True]], dtype=bool),
            position_error=np.array([[0.25]], dtype=np.float32),
            seed_cost=np.array([[0.5]], dtype=np.float32),
            action_buffer=np.ones((1, 2, 7), dtype=np.float32),
        )
        destination.copy_successful_solutions(source)
        self.assertTrue(bool(destination.success[0, 0]))
        self.assertAlmostEqual(float(destination.position_error[0, 0]), 0.25)
        destination.copy_at_batch_indices(source, np.array([True]))
        self.assertTrue(bool(np.all(destination.action_buffer == 1.0)))


if __name__ == "__main__":
    unittest.main()
