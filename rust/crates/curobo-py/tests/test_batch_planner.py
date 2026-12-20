# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1-surface tests for curobo_py.batch_motion_planner."""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
import os
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from curobo_py import batch_motion_planner as batch_module
from curobo_py import motion_planner as planner_module
from curobo_py.batch_motion_planner import BatchMotionPlanner, MotionPlannerCfg
from curobo_py.motion_planner import GraspPlanResult, MotionPlanner
from curobo_py.scene import Cuboid, Scene
from curobo_py.types import (
    GoalToolPose,
    JointState,
    Pose,
    ToolPoseCriteria,
    ToolRelativeTransformCriteria,
    ToolVelocityLimitCriteria,
)

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[3]
CONTENT_ROOT = REPO_ROOT / "curobo" / "content"
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))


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
    expected: List[Dict[str, Any]],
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


def _cfg(**kwargs: Any) -> MotionPlannerCfg:
    kwargs.setdefault("robot", "franka.yml")
    kwargs.setdefault("max_batch_size", 2)
    return MotionPlannerCfg.create(**kwargs)


def _default_rows(planner: BatchMotionPlanner, batch: int) -> np.ndarray:
    base = np.asarray(
        planner.default_joint_state.position, dtype=np.float32
    ).reshape(1, -1)
    return np.ascontiguousarray(np.repeat(base, batch, axis=0), dtype=np.float32)


def _state(planner: BatchMotionPlanner, positions: np.ndarray) -> JointState:
    array = np.asarray(positions, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    return JointState.from_position(
        np.ascontiguousarray(array),
        joint_names=planner.joint_names,
    )


def _goal_batch_from_joint_rows(
    planner: BatchMotionPlanner, rows: np.ndarray
) -> GoalToolPose:
    array = np.asarray(rows, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    state = _state(planner, array)
    tool = planner.compute_kinematics(state).tool_poses
    batch = int(array.shape[0])
    links = len(planner.tool_frames)
    return GoalToolPose(
        tool_frames=list(planner.tool_frames),
        position=np.ascontiguousarray(
            np.asarray(tool.position, dtype=np.float32).reshape(
                batch, 1, links, 1, 3
            ),
            dtype=np.float32,
        ),
        quaternion=np.ascontiguousarray(
            np.asarray(tool.quaternion, dtype=np.float32).reshape(
                batch, 1, links, 1, 4
            ),
            dtype=np.float32,
        ),
    )


def _goal_with_row_pose(
    goal: GoalToolPose,
    row: int,
    position: List[float],
    quaternion: List[float],
) -> GoalToolPose:
    goal_position = np.array(goal.position, dtype=np.float32, copy=True)
    goal_quaternion = np.array(goal.quaternion, dtype=np.float32, copy=True)
    goal_position[row, 0, :, 0, :] = np.asarray(position, dtype=np.float32)
    goal_quaternion[row, 0, :, 0, :] = np.asarray(quaternion, dtype=np.float32)
    return GoalToolPose(
        tool_frames=list(goal.tool_frames),
        position=goal_position,
        quaternion=goal_quaternion,
    )


def _waypoint_goal(planner: BatchMotionPlanner, targets: np.ndarray) -> GoalToolPose:
    array = np.asarray(targets, dtype=np.float32)
    batch, horizon, dof = array.shape
    state = _state(planner, array.reshape(batch * horizon, dof))
    tool = planner.compute_kinematics(state).tool_poses
    links = len(planner.tool_frames)
    return GoalToolPose(
        tool_frames=list(planner.tool_frames),
        position=np.ascontiguousarray(
            np.asarray(tool.position, dtype=np.float32).reshape(
                batch, horizon, links, 1, 3
            ),
            dtype=np.float32,
        ),
        quaternion=np.ascontiguousarray(
            np.asarray(tool.quaternion, dtype=np.float32).reshape(
                batch, horizon, links, 1, 4
            ),
            dtype=np.float32,
        ),
    )


def _blocking_scene(
    planner: BatchMotionPlanner, joint_position: np.ndarray, size: float = 0.5
) -> Scene:
    tool = planner.compute_kinematics(
        _state(planner, np.asarray(joint_position, dtype=np.float32))
    ).tool_poses
    target = np.asarray(tool.position, dtype=np.float32).reshape(-1, 3)[0]
    return Scene(
        cuboid=[
            Cuboid(
                name="block",
                dims=[size, size, size],
                pose=[
                    float(target[0]),
                    float(target[1]),
                    float(target[2]),
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ],
            )
        ]
    )


class T1SurfaceTests(_ContentTestCase):
    def test_module_aliases_and_names_match_t1(self) -> None:
        module = SURFACE["modules"]["curobo.batch_motion_planner"]
        self.assertEqual(list(batch_module.__all__), module["all"])
        records = {
            name: SURFACE["symbols"][f"curobo.batch_motion_planner.{name}"]
            for name in module["all"]
        }
        self.assertEqual(
            BatchMotionPlanner.__name__, records["BatchMotionPlanner"]["class_name"]
        )
        self.assertEqual(
            MotionPlannerCfg.__name__, records["MotionPlannerCfg"]["class_name"]
        )
        self.assertIs(MotionPlannerCfg, planner_module.MotionPlannerCfg)
        self.assertFalse(dataclasses.is_dataclass(BatchMotionPlanner))
        self.assertTrue(dataclasses.is_dataclass(MotionPlannerCfg))
        ctor = records["BatchMotionPlanner"]["constructor"]
        _assert_parameter_list(
            self,
            "BatchMotionPlanner.__init__",
            BatchMotionPlanner.__init__,
            ctor["parameters"],
            "self",
        )

    def test_members_matching_t1_exist_and_are_callable(self) -> None:
        planner = BatchMotionPlanner(_cfg())
        try:
            record = SURFACE["symbols"]["curobo.batch_motion_planner.BatchMotionPlanner"]
            self.assertEqual(len(record["members"]), 35)
            for name, member in record["members"].items():
                label = f"BatchMotionPlanner.{name}"
                if member["kind"] == "property":
                    self.assertIsInstance(
                        inspect.getattr_static(BatchMotionPlanner, name), property, label
                    )
                elif member["kind"] == "method":
                    _assert_parameter_list(
                        self,
                        label,
                        getattr(BatchMotionPlanner, name),
                        member["parameters"],
                        member["implicit_parameter"],
                    )
                else:
                    self.assertTrue(hasattr(planner, name), label)

            cfg_record = SURFACE["symbols"][
                "curobo.batch_motion_planner.MotionPlannerCfg"
            ]
            cfg_ctor = cfg_record["constructor"]
            _assert_parameter_list(
                self,
                "MotionPlannerCfg.__init__",
                MotionPlannerCfg.__init__,
                cfg_ctor["parameters"],
                "self",
            )
            cfg = _cfg()
            for name, member in cfg_record["members"].items():
                label = f"MotionPlannerCfg.{name}"
                if member["kind"] == "property":
                    self.assertIsInstance(
                        inspect.getattr_static(MotionPlannerCfg, name), property, label
                    )
                elif member["kind"] == "staticmethod":
                    _assert_parameter_list(
                        self,
                        label,
                        MotionPlannerCfg.create,
                        member["parameters"],
                        None,
                    )
                elif member["kind"] == "method":
                    _assert_parameter_list(
                        self,
                        label,
                        getattr(MotionPlannerCfg, name),
                        member["parameters"],
                        member["implicit_parameter"],
                    )
                else:
                    self.assertTrue(hasattr(cfg, name), label)
        finally:
            planner.destroy()


class BatchMotionPlannerTests(_ContentTestCase):
    def test_acceptance_two_problems_mask_and_single_planner_equivalence(self) -> None:
        batch_planner = BatchMotionPlanner(_cfg(max_batch_size=2))
        single_planner = MotionPlanner(_cfg(max_batch_size=2))
        try:
            self.assertEqual(batch_planner.batch_size, 2)
            self.assertEqual(batch_planner.action_dim, 7)
            self.assertEqual(batch_planner.tool_frames, ["panda_hand"])
            self.assertEqual(batch_planner.native_horizon, 81)
            self.assertIs(batch_planner.ik_solver.kinematics, batch_planner.kinematics)
            self.assertIs(batch_planner.trajopt_solver.kinematics, batch_planner.kinematics)
            self.assertEqual(batch_planner.graph_planner.algorithm, "prm")
            self.assertIsNone(batch_planner.graph_seed_fitter)

            starts = _default_rows(batch_planner, 2)
            feasible_target = starts[0].copy()
            feasible_target[1] += 0.2
            goal = _goal_batch_from_joint_rows(
                batch_planner, np.stack([feasible_target, feasible_target])
            )
            goal = _goal_with_row_pose(
                goal,
                1,
                [5.0, 5.0, 5.0],
                [1.0, 0.0, 0.0, 0.0],
            )
            start_state = _state(batch_planner, starts)

            result = batch_planner.plan_pose(
                goal, start_state, max_attempts=2, enable_graph_attempt=1
            )
            self.assertIsNotNone(result)
            assert result is not None
            self.assertEqual(result.batch_size, 2)
            self.assertEqual(tuple(result.success.shape), (2, 1))
            self.assertEqual(result.success[:, 0].tolist(), [True, False])
            self.assertEqual(result.feasible[:, 0].tolist(), [True, False])
            steps = result.interpolated_last_tstep.reshape(-1).tolist()
            self.assertGreater(int(steps[0]), 0)
            self.assertEqual(int(steps[1]), 0)
            self.assertLessEqual(int(steps[0]), batch_planner.native_horizon)
            self.assertGreaterEqual(float(result.position_error[0, 0]), 0.0)
            self.assertLessEqual(
                float(result.position_error[0, 0]),
                float(batch_planner.config.trajopt_solver_config.position_tolerance)
                + 1.0e-5,
            )
            self.assertLessEqual(
                float(result.rotation_error[0, 0]),
                float(batch_planner.config.trajopt_solver_config.orientation_tolerance)
                + 1.0e-5,
            )
            self.assertTrue(math.isnan(float(result.position_error[1, 0])))

            positions = np.asarray(result.js_solution.position, dtype=np.float32)
            self.assertEqual(positions.shape[0], 2)
            self.assertEqual(positions.shape[-2], int(steps[0]))
            self.assertTrue(bool(np.isfinite(positions[0]).all()))
            np.testing.assert_allclose(positions[1], 0.0)

            # Slicing the successful row must match a single MotionPlanner solve.
            single_start = _state(single_planner, starts[0])
            single_goal = GoalToolPose(
                tool_frames=list(goal.tool_frames),
                position=np.ascontiguousarray(goal.position[0:1], dtype=np.float32),
                quaternion=np.ascontiguousarray(goal.quaternion[0:1], dtype=np.float32),
            )
            single_result = single_planner.plan_pose(
                single_goal, single_start, max_attempts=2, enable_graph_attempt=1
            )
            self.assertIsNotNone(single_result)
            assert single_result is not None
            self.assertTrue(bool(single_result.success.any()))
            single_steps = int(
                np.asarray(single_result.interpolated_last_tstep).reshape(-1)[0]
            )
            self.assertEqual(int(steps[0]), single_steps)
            np.testing.assert_allclose(
                positions[0, 0, :single_steps, :],
                np.asarray(single_result.js_solution.position, dtype=np.float32)[
                    0, 0, :single_steps, :
                ],
                atol=1.0e-5,
                rtol=0.0,
            )
            dt = float(np.asarray(result.js_solution.dt).reshape(-1)[0])
            self.assertGreater(dt, 0.0)
            with self.assertRaises(ValueError):
                result.get_interpolated_plan()

            # The default graph-from-first-attempt policy also succeeds on row 0.
            default_result = batch_planner.plan_pose(goal, start_state, max_attempts=2)
            self.assertIsNotNone(default_result)
            assert default_result is not None
            self.assertEqual(default_result.success[:, 0].tolist(), [True, False])
            self.assertGreater(
                int(default_result.interpolated_last_tstep.reshape(-1)[0]), 0
            )
            self.assertEqual(
                int(default_result.interpolated_last_tstep.reshape(-1)[1]), 0
            )
            self.assertEqual(result.debug_info["status"][1], "Unreachable")
        finally:
            batch_planner.destroy()
            single_planner.destroy()

    def test_plan_cspace_batch_masks_and_isolation(self) -> None:
        planner = BatchMotionPlanner(_cfg(max_batch_size=2))
        try:
            starts = _default_rows(planner, 2)
            goals = starts.copy()
            goals[0, 2] += 0.2
            goals[1, 1] -= 0.2
            result = planner.plan_cspace(
                _state(planner, goals),
                _state(planner, starts),
                max_attempts=2,
                enable_graph_attempt=1,
            )
            self.assertIsNotNone(result)
            assert result is not None
            self.assertEqual(result.success[:, 0].tolist(), [True, True])
            self.assertTrue(bool(np.isfinite(result.cspace_error).all()))
            for row in range(2):
                steps = int(result.interpolated_last_tstep[row, 0])
                self.assertGreater(steps, 0)
                final_position = np.asarray(
                    result.js_solution.position, dtype=np.float32
                )[row, 0, steps - 1, :]
                self.assertLessEqual(float(result.cspace_error[row, 0]), 0.05)
                np.testing.assert_allclose(
                    final_position, goals[row], atol=0.02
                )
                self.assertGreater(
                    float(np.asarray(result.js_solution.dt).reshape(-1)[row]), 0.0
                )

            # An obstacle in slot 1 must fail only slot 1.
            blocked_goal = starts[0].copy()
            blocked_goal[1] += 0.25
            blocked_goals = starts.copy()
            blocked_goals[0] = blocked_goal
            blocked_goals[1] = blocked_goal
            planner.update_world(_blocking_scene(planner, blocked_goal), env_idx=1)
            blocked = planner.plan_cspace(
                _state(planner, blocked_goals),
                _state(planner, starts),
                max_attempts=2,
                enable_graph_attempt=1,
            )
            self.assertIsNotNone(blocked)
            assert blocked is not None
            self.assertEqual(blocked.success[:, 0].tolist(), [True, False])
            self.assertEqual(blocked.interpolated_last_tstep[0, 0] > 0, True)
            self.assertEqual(int(blocked.interpolated_last_tstep[1, 0]), 0)
            planner.update_world(Scene(), env_idx=1)
            retry = planner.plan_cspace(
                _state(planner, blocked_goals),
                _state(planner, starts),
                max_attempts=2,
                enable_graph_attempt=1,
            )
            self.assertIsNotNone(retry)
            assert retry is not None
            self.assertEqual(retry.success[:, 0].tolist(), [True, True])
        finally:
            planner.destroy()

    def test_capacity_overflow_and_empty_batch_raise_value_error(self) -> None:
        planner = BatchMotionPlanner(_cfg(max_batch_size=2))
        try:
            starts = _default_rows(planner, 3)
            goals = starts.copy()
            goals[:, 1] += 0.1
            goal_pose = _goal_batch_from_joint_rows(planner, goals)
            with self.assertRaises(ValueError):
                planner.plan_pose(goal_pose, _state(planner, starts), max_attempts=1)
            with self.assertRaises(ValueError):
                planner.plan_cspace(_state(planner, goals), _state(planner, starts))
            waypoints = _waypoint_goal(
                planner, np.repeat(goals[:, None, :], 2, axis=1)
            )
            with self.assertRaises(ValueError):
                planner.prepare_pose_waypoints(waypoints, _state(planner, starts))
            with self.assertRaises(ValueError):
                planner.plan_pose_waypoints(
                    waypoints,
                    _state(planner, starts),
                    path_tolerance=(0.02, 0.2),
                    final_tolerance=(0.02, 0.2),
                )
            with self.assertRaises(ValueError):
                planner.plan_grasp(
                    _goal_batch_from_joint_rows(planner, goals),
                    _state(planner, starts),
                )
            with self.assertRaises(ValueError):
                _state(planner, np.zeros((0, 7), dtype=np.float32))
            # A rejected request must not consume or corrupt the slots.
            valid = planner.plan_pose(
                _goal_batch_from_joint_rows(planner, goals[:2]),
                _state(planner, starts[:2]),
                max_attempts=2,
                enable_graph_attempt=1,
            )
            self.assertIsNotNone(valid)
            assert valid is not None
            self.assertTrue(bool(valid.success.any()))
        finally:
            planner.destroy()

    def test_warmup_and_destroy_semantics(self) -> None:
        planner = BatchMotionPlanner(_cfg(max_batch_size=2))
        try:
            native_before = planner._native
            self.assertTrue(
                planner.warmup(enable_graph=False, num_warmup_iterations=2)
            )
            for env_idx in range(2):
                telemetry = planner._native.telemetry(env_idx)
                self.assertEqual(int(telemetry["constructed_solvers"]), 1)
                self.assertGreaterEqual(int(telemetry["calls"]), 2)
            self.assertTrue(planner.warmup(enable_graph=True, num_warmup_iterations=1))
            self.assertIs(planner._native, native_before)
            with self.assertRaises(ValueError):
                planner.warmup(num_warmup_iterations=0)
            with self.assertRaises(ValueError):
                planner.warmup(enable_graph=1)
            with self.assertRaises(ValueError):
                planner._native.telemetry(5)
            starts = _default_rows(planner, 2)
            goals = starts.copy()
            goals[:, 1] += 0.15
            result = planner.plan_pose(
                _goal_batch_from_joint_rows(planner, goals),
                _state(planner, starts),
                max_attempts=2,
                enable_graph_attempt=1,
            )
            self.assertIsNotNone(result)
            assert result is not None
            self.assertEqual(result.success[:, 0].tolist(), [True, True])
            self.assertIs(planner._native, native_before)
            for env_idx in range(2):
                self.assertEqual(
                    int(planner._native.telemetry(env_idx)["constructed_solvers"]), 1
                )
        finally:
            planner.destroy()

        with self.assertRaises(RuntimeError):
            planner.reset_seed()
        with self.assertRaises(RuntimeError):
            planner.plan_cspace(
                _state(planner, _default_rows(planner, 2)),
                _state(planner, _default_rows(planner, 2)),
            )
        with self.assertRaises(RuntimeError):
            planner.warmup()
        with self.assertRaises(RuntimeError):
            planner.joint_names
        with self.assertRaises(RuntimeError):
            planner.batch_size
        with self.assertRaises(RuntimeError):
            planner.update_world(Scene())
        planner.destroy()

        with BatchMotionPlanner(_cfg(max_batch_size=2)) as scoped:
            scoped.reset_seed()
            self.assertEqual(scoped.batch_size, 2)
        with self.assertRaises(RuntimeError):
            scoped.reset_seed()
        with self.assertRaises(RuntimeError):
            scoped.plan_pose(
                _goal_batch_from_joint_rows(scoped, _default_rows(scoped, 2)),
                _state(scoped, _default_rows(scoped, 2)),
            )
        scoped.destroy()

    def test_destroyed_slots_are_never_reused(self) -> None:
        first = BatchMotionPlanner(_cfg(max_batch_size=2))
        starts = _default_rows(first, 2)
        goals = starts.copy()
        goals[:, 1] += 0.15
        goal_pose = _goal_batch_from_joint_rows(first, goals)
        self.assertEqual(
            first.plan_pose(goal_pose, _state(first, starts), max_attempts=2)
            .success[:, 0]
            .tolist(),
            [True, True],
        )
        first.destroy()
        with self.assertRaises(RuntimeError):
            first.plan_pose(goal_pose, _state(first, starts), max_attempts=2)
        second = BatchMotionPlanner(_cfg(max_batch_size=2))
        try:
            self.assertIsNot(second._native, first._native)
            result = second.plan_pose(
                _goal_batch_from_joint_rows(second, goals),
                _state(second, starts),
                max_attempts=2,
            )
            self.assertEqual(result.success[:, 0].tolist(), [True, True])
            self.assertEqual(
                int(second._native.telemetry(0)["constructed_solvers"]), 1
            )
        finally:
            second.destroy()

    def test_waypoints_prepare_then_plan_batch(self) -> None:
        planner = BatchMotionPlanner(_cfg(max_batch_size=2))
        try:
            starts = _default_rows(planner, 2)
            targets = np.zeros((2, 2, 7), dtype=np.float32)
            for row in range(2):
                first = starts[row].copy()
                first[2] += 0.15
                second = starts[row].copy()
                second[1] += 0.2 + 0.05 * row
                second[3] += 0.1
                targets[row, 0] = first
                targets[row, 1] = second
            waypoints = _waypoint_goal(planner, targets)
            prepared = planner.prepare_pose_waypoints(
                waypoints, _state(planner, starts)
            )
            self.assertEqual(prepared.tool_frames, planner.tool_frames)
            links = len(planner.tool_frames)
            self.assertEqual(
                tuple(prepared.position.shape),
                (2, planner.native_horizon, links, 1, 3),
            )
            self.assertEqual(
                tuple(prepared.quaternion.shape),
                (2, planner.native_horizon, links, 1, 4),
            )
            padding = planner.config.trajopt_solver_config.spline_layout.padding
            for row in range(2):
                start_tool = planner.compute_kinematics(
                    _state(planner, starts[row])
                ).tool_poses
                start_position = np.asarray(
                    start_tool.position, dtype=np.float32
                )[0, 0, :]
                np.testing.assert_allclose(
                    prepared.position[row, :padding, :, 0, :],
                    np.broadcast_to(start_position[None, :, :], (padding, links, 3)),
                    atol=1.0e-6,
                )
                last = waypoints.position[row, -1, :, 0, :]
                np.testing.assert_allclose(
                    prepared.position[row, -padding:, :, 0, :],
                    np.broadcast_to(last[None, :, :], (padding, links, 3)),
                    atol=1.0e-6,
                )

            result = planner.plan_pose_waypoints(
                waypoints,
                _state(planner, starts),
                path_tolerance=(0.02, math.radians(10.0)),
                final_tolerance=(0.005, 0.05),
                max_attempts=2,
                finetune_attempts=1,
                track_orientation=True,
                outer_iterations=4,
            )
            self.assertIsNotNone(result)
            assert result is not None
            self.assertEqual(result.success[:, 0].tolist(), [True, True])
            self.assertEqual(result.trajectory_source, "waypoints")
            self.assertEqual(tuple(result.waypoint_indices.shape), (2, 2))
            self.assertEqual(result.waypoint_indices[0].tolist(), [40, 76])
            for row in range(2):
                steps = int(result.interpolated_last_tstep[row, 0])
                self.assertGreater(steps, 0)
                self.assertTrue(
                    bool(
                        np.isfinite(
                            np.asarray(result.js_solution.position)[row]
                        ).all()
                    )
                )
                self.assertLessEqual(
                    float(result.position_error[row, 0]), 0.005 + 1.0e-4
                )
                self.assertLessEqual(
                    float(result.rotation_error[row, 0]), 0.05 + 1.0e-4
                )

            with self.assertRaises(ValueError):
                planner.plan_pose_waypoints(
                    waypoints,
                    _state(planner, starts),
                    path_tolerance=(0.0, 0.1),
                    final_tolerance=(0.005, 0.05),
                )
            with self.assertRaises(ValueError):
                planner.plan_pose_waypoints(
                    waypoints,
                    _state(planner, starts),
                    path_tolerance=(0.02, 0.1),
                    final_tolerance=(0.005, math.pi + 0.1),
                )
            with self.assertRaises(ValueError):
                planner.plan_pose_waypoints(
                    waypoints,
                    _state(planner, starts),
                    path_tolerance=(0.02, 0.1),
                    final_tolerance=(0.005, 0.05),
                    max_attempts=0,
                )
            two_goalset = GoalToolPose(
                tool_frames=list(waypoints.tool_frames),
                position=np.ascontiguousarray(
                    np.concatenate(
                        [waypoints.position, waypoints.position], axis=3
                    ),
                    dtype=np.float32,
                ),
                quaternion=np.ascontiguousarray(
                    np.concatenate(
                        [waypoints.quaternion, waypoints.quaternion], axis=3
                    ),
                    dtype=np.float32,
                ),
            )
            with self.assertRaises(ValueError):
                planner.prepare_pose_waypoints(two_goalset, _state(planner, starts))

            tight = planner.plan_pose_waypoints(
                waypoints,
                _state(planner, starts),
                path_tolerance=(0.02, 0.1),
                final_tolerance=(1.0e-9, 0.05),
                max_attempts=1,
            )
            self.assertTrue(
                tight is None or not bool(np.asarray(tight.success).any())
            )

            too_many_targets = np.repeat(targets[:, :1, :], 73, axis=1)
            too_many = _waypoint_goal(planner, too_many_targets)
            with self.assertRaises(ValueError):
                planner.prepare_pose_waypoints(too_many, _state(planner, starts))
        finally:
            planner.destroy()

    def test_plan_grasp_batch_and_options(self) -> None:
        planner = BatchMotionPlanner(_cfg(max_batch_size=2))
        try:
            starts = _default_rows(planner, 2)
            targets = starts.copy()
            targets[0, 0] += 0.02
            targets[0, 1] += 0.15
            targets[1, 1] += 0.15
            targets[1, 2] += 0.02
            goal = _goal_batch_from_joint_rows(planner, targets)
            result = planner.plan_grasp(goal, _state(planner, starts))
            self.assertIsInstance(result, GraspPlanResult)
            self.assertEqual(tuple(result.success.shape), (2,))
            self.assertTrue(bool(result.success.all()))
            self.assertTrue(bool(result.approach_success.all()))
            self.assertTrue(bool(result.grasp_success.all()))
            self.assertTrue(bool(result.lift_success.all()))
            self.assertEqual(tuple(result.goalset_index.shape), (2,))
            self.assertIsNotNone(result.goalset_result)
            self.assertEqual(result.goalset_result.success[:, 0].tolist(), [True, True])
            self.assertGreaterEqual(result.planning_time, 0.0)
            self.assertIn("succeeded", result.status or "")
            self.assertTrue(result._approach_attempted)
            self.assertTrue(result._grasp_attempted)
            self.assertTrue(result._lift_attempted)
            self.assertIsNotNone(result.approach_trajectory)
            self.assertIsNotNone(result.grasp_trajectory)
            self.assertIsNotNone(result.lift_trajectory)
            with self.assertRaises(ValueError):
                result.get_approach_interpolated_plan()
            self.assertIsNone(result.get_approach_trajectory())

            without_grasp = planner.plan_grasp(
                goal,
                _state(planner, starts),
                plan_approach_to_grasp=False,
                disable_collision_links=["panda_leftfinger"],
            )
            self.assertTrue(bool(without_grasp.approach_success.all()))
            self.assertFalse(without_grasp._grasp_attempted)
            self.assertIsNone(without_grasp.get_grasp_interpolated_plan())

            without_lift = planner.plan_grasp(
                goal,
                _state(planner, starts),
                plan_grasp_to_lift=False,
            )
            self.assertTrue(bool(without_lift.grasp_success.all()))
            self.assertFalse(without_lift._lift_attempted)
            self.assertIsNone(without_lift.get_lift_interpolated_plan())

            mixed_goal = _goal_with_row_pose(
                goal,
                1,
                [5.0, 5.0, 5.0],
                [1.0, 0.0, 0.0, 0.0],
            )
            mixed = planner.plan_grasp(mixed_goal, _state(planner, starts))
            self.assertEqual(mixed.success.tolist(), [True, False])
            self.assertEqual(mixed.approach_success.tolist(), [True, False])
            self.assertEqual(mixed.grasp_success.tolist(), [True, False])

            with self.assertRaises(ValueError):
                planner.plan_grasp(goal, _state(planner, starts), grasp_approach_axis="w")
            with self.assertRaises(ValueError):
                planner.plan_grasp(
                    goal,
                    _state(planner, starts),
                    grasp_path_tolerance=(0.02, 0.0),
                )
            with self.assertRaises(ValueError):
                planner.plan_grasp(
                    goal,
                    _state(planner, starts),
                    disable_collision_links="panda_hand",
                )
        finally:
            planner.destroy()

    def test_plan_grasp_trajopt_goalset_selection(self) -> None:
        planner = BatchMotionPlanner(_cfg(max_batch_size=2))
        try:
            starts = _default_rows(planner, 2)
            targets = starts.copy()
            targets[0, 1] += 0.12
            targets[1, 2] += 0.12
            goal = _goal_batch_from_joint_rows(planner, targets)
            result = planner.plan_grasp(
                goal,
                _state(planner, starts),
                use_trajopt_for_goalset_selection=True,
                plan_grasp_to_lift=False,
            )
            self.assertIsInstance(result, GraspPlanResult)
            self.assertEqual(tuple(result.success.shape), (2,))
            self.assertIsNotNone(result.goalset_result)
            self.assertEqual(
                np.asarray(result.goalset_result.goalset_index).reshape(-1).tolist(),
                [0, 0],
            )
        finally:
            planner.destroy()

    def test_update_world_per_environment_and_scene_view(self) -> None:
        planner = BatchMotionPlanner(_cfg(max_batch_size=2))
        try:
            starts = _default_rows(planner, 2)
            goals = starts.copy()
            goals[:, 1] += 0.25
            goal_pose = _goal_batch_from_joint_rows(planner, goals)
            planner.update_world(_blocking_scene(planner, goals[0]), env_idx=0)
            blocked = planner.plan_pose(
                goal_pose,
                _state(planner, starts),
                max_attempts=2,
                enable_graph_attempt=1,
            )
            self.assertIsNotNone(blocked)
            assert blocked is not None
            self.assertEqual(blocked.success[:, 0].tolist(), [False, True])
            self.assertEqual(int(blocked.interpolated_last_tstep[0, 0]), 0)
            self.assertGreater(int(blocked.interpolated_last_tstep[1, 0]), 0)
            planner.update_world(Scene(), env_idx=0)
            retry = planner.plan_pose(
                goal_pose,
                _state(planner, starts),
                max_attempts=2,
                enable_graph_attempt=1,
            )
            self.assertIsNotNone(retry)
            assert retry is not None
            self.assertEqual(retry.success[:, 0].tolist(), [True, True])

            with self.assertRaises(ValueError):
                planner.update_world(None)
            with self.assertRaises(ValueError):
                planner.update_world(Scene(), env_idx=2)
            with self.assertRaises(ValueError):
                planner.update_world(Scene(), env_idx=-1)
            planner.scene_collision_checker.load_collision_model(Scene(), env_idx=1)
            self.assertIsNotNone(planner.scene_collision_checker.scene_model)
            planner.scene_collision_checker.clear_cache()
            self.assertIsNone(planner.scene_collision_checker.scene_model)
            with self.assertRaises(NotImplementedError):
                planner.scene_collision_checker.update_obstacle_pose(
                    "table", Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
                )
        finally:
            planner.destroy()

    def test_initial_scene_model_is_applied_to_every_slot(self) -> None:
        planner = BatchMotionPlanner(_cfg(max_batch_size=2, scene_model="collision_table.yml"))
        try:
            self.assertIsNotNone(planner.scene_collision_checker.scene_model)
            starts = _default_rows(planner, 2)
            goals = starts.copy()
            goals[:, 1] += 0.2
            result = planner.plan_pose(
                _goal_batch_from_joint_rows(planner, goals),
                _state(planner, starts),
                max_attempts=2,
                enable_graph_attempt=1,
            )
            self.assertIsNotNone(result)
            assert result is not None
            self.assertEqual(result.success[:, 0].tolist(), [True, True])
            planner.clear_scene_cache()
            self.assertIsNone(planner.scene_collision_checker.scene_model)
        finally:
            planner.destroy()

    def test_link_collision_inertials_criteria_and_attachment(self) -> None:
        planner = BatchMotionPlanner(_cfg(max_batch_size=2))
        try:
            planner.disable_link_collision(["panda_hand"])
            self.assertFalse(bool(planner._native.link_collision_enabled("panda_hand", 0)))
            self.assertFalse(bool(planner._native.link_collision_enabled("panda_hand", 1)))
            planner.enable_link_collision(["panda_hand"])
            self.assertTrue(bool(planner._native.link_collision_enabled("panda_hand", 0)))
            self.assertTrue(bool(planner._native.link_collision_enabled("panda_hand", 1)))
            with self.assertRaises(ValueError):
                planner.disable_link_collision(["not_a_link"])
            with self.assertRaises(ValueError):
                planner.enable_link_collision("panda_hand")

            planner.update_link_inertial("panda_hand", mass=1.0)
            planner.update_link_inertial(
                "panda_hand", com=[0.0, 0.0, 0.1], inertia=[0.1] * 6
            )
            planner.update_links_inertial(
                {
                    "panda_hand": {"mass": 1.0},
                    "panda_leftfinger": {
                        "mass": 0.2,
                        "com": [0.0, 0.0, 0.02],
                        "inertia": [0.001] * 6,
                    },
                }
            )
            with self.assertRaises(ValueError):
                planner.update_link_inertial("not_a_link", mass=1.0)
            with self.assertRaises(ValueError):
                planner.update_links_inertial({})
            with self.assertRaises(ValueError):
                planner.update_links_inertial({"panda_hand": {}})
            with self.assertRaises(ValueError):
                planner.update_links_inertial({"panda_hand": {"bogus": 1.0}})
            with self.assertRaises(ValueError):
                planner.update_link_inertial("panda_hand", com=[0.0, 0.0])

            planner.update_tool_pose_criteria({"panda_hand": ToolPoseCriteria()})
            planner.update_tool_relative_transform_criteria(
                {"panda_hand": ToolRelativeTransformCriteria()}
            )
            planner.update_tool_velocity_limit_criteria(
                {"panda_hand": ToolVelocityLimitCriteria()}
            )
            with self.assertRaises(ValueError):
                planner.update_tool_pose_criteria({"not_a_frame": ToolPoseCriteria()})
            with self.assertRaises(ValueError):
                planner.update_tool_pose_criteria("panda_hand")
            with self.assertRaises(ValueError):
                planner.update_tool_pose_criteria({"panda_hand": object()})
            with self.assertRaises(ValueError):
                planner.update_tool_relative_transform_criteria(
                    {"not_a_frame": ToolRelativeTransformCriteria()}
                )
            with self.assertRaises(ValueError):
                planner.update_tool_velocity_limit_criteria(
                    {"not_a_frame": ToolVelocityLimitCriteria()}
                )

            manager = planner.attachment_manager
            self.assertIs(manager, planner.attachment_manager)
            self.assertEqual(manager.link_capacity("attached_object"), 4)
            self.assertEqual(manager.nominal_spheres("attached_object").shape, (4, 4))
            self.assertEqual(manager.link_spheres("attached_object").shape, (4, 4))
            self.assertFalse(manager.is_attached("attached_object"))
            self.assertIsNone(manager.attached_link)
            spheres = np.array(
                [[0.0, 0.0, 0.05, 0.02], [0.01, 0.0, 0.05, 0.02]],
                dtype=np.float32,
            )
            self.assertEqual(manager.attach("attached_object", spheres), 2)
            self.assertTrue(manager.is_attached("attached_object"))
            self.assertEqual(manager.attached_link, "attached_object")
            attached = manager.link_spheres("attached_object")
            np.testing.assert_allclose(attached[:2], spheres, atol=1.0e-6)
            payload_mass, payload_com, payload_inertia = (
                manager.attach_payload_inertial(
                    "attached_object",
                    0.2,
                    [0.0, 0.0, 0.02],
                    [0.001] * 6,
                )
            )
            self.assertGreater(payload_mass, 0.0)
            self.assertEqual(payload_com.shape, (3,))
            self.assertEqual(payload_inertia.shape, (6,))
            self.assertEqual(manager.detach(), "attached_object")
            self.assertFalse(manager.is_attached("attached_object"))
            with self.assertRaises(ValueError):
                manager.link_capacity("not_a_link")
            with self.assertRaises(ValueError):
                manager.attach("attached_object", np.zeros((2, 3), dtype=np.float32))
            with self.assertRaises(NotImplementedError):
                manager.attach_from_scene()
        finally:
            planner.destroy()

    def test_argument_and_failure_validation(self) -> None:
        planner = BatchMotionPlanner(_cfg(max_batch_size=2))
        try:
            starts = _default_rows(planner, 2)
            goals = starts.copy()
            goals[:, 1] += 0.2
            goal = _goal_batch_from_joint_rows(planner, goals)
            start_state = _state(planner, starts)
            with self.assertRaises(ValueError):
                planner.plan_pose(goal, start_state, max_attempts=0)
            with self.assertRaises(ValueError):
                planner.plan_pose(goal, start_state, enable_graph_attempt=-1)
            with self.assertRaises(ValueError):
                planner.plan_pose(goal, start_state, success_ratio=1.5)
            with self.assertRaises(ValueError):
                planner.plan_pose(goal, start_state, finetune_attempts=-1)
            with self.assertRaises(ValueError):
                planner.plan_pose(goal, start_state, time_optimal_iters=0)
            with self.assertRaises(ValueError):
                planner.plan_pose(goal, start_state, finetune_iters=0)
            with self.assertRaises(ValueError):
                planner.plan_pose(goal, start_state, finetune_dt_scale=0.0)
            with self.assertRaises(NotImplementedError):
                planner.plan_pose(
                    goal, start_state, tool_relative_transform_target=object()
                )
            with self.assertRaises(ValueError):
                planner.plan_pose(goal, _state(planner, starts[:1]), max_attempts=1)
            with self.assertRaises(ValueError):
                planner.plan_pose(object(), start_state)
            with self.assertRaises(ValueError):
                planner.plan_cspace(_state(planner, goals), start_state, max_attempts=0)
            with self.assertRaises(ValueError):
                planner.plan_cspace(
                    _state(planner, goals), start_state, enable_graph_attempt=-1
                )
            with self.assertRaises(ValueError):
                planner.plan_cspace(
                    _state(planner, goals), start_state, finetune_attempts=-1
                )

            bad_frames = GoalToolPose(
                tool_frames=["not_a_frame"],
                position=np.zeros((2, 1, 1, 1, 3), dtype=np.float32),
                quaternion=np.zeros((2, 1, 1, 1, 4), dtype=np.float32),
            )
            with self.assertRaises(ValueError):
                planner.plan_pose(bad_frames, start_state)

            nan_goal = GoalToolPose(
                tool_frames=list(goal.tool_frames),
                position=goal.position.copy(),
                quaternion=goal.quaternion.copy(),
            )
            nan_goal.position[0, 0, 0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                planner.plan_pose(nan_goal, start_state)

            wrong_names = JointState.from_position(
                np.ascontiguousarray(starts),
                joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"],
            )
            with self.assertRaises(ValueError):
                planner.plan_pose(goal, wrong_names)

            nan_state = JointState.from_position(
                np.ascontiguousarray(starts),
                joint_names=planner.joint_names,
            )
            nan_state.position[0, 0] = np.nan
            with self.assertRaises(ValueError):
                planner.plan_cspace(_state(planner, goals), nan_state)

            with self.assertRaises(ValueError):
                _cfg(graph_planner_algorithm="bogus")
            invalid_cfg = _cfg()
            invalid_cfg.graph_planner_algorithm = "bogus"
            with self.assertRaises(ValueError):
                BatchMotionPlanner(invalid_cfg)
            with self.assertRaises(ValueError):
                BatchMotionPlanner(object())
        finally:
            planner.destroy()

    def test_slot_isolation_failed_problem_never_pollutes_success(self) -> None:
        planner = BatchMotionPlanner(_cfg(max_batch_size=2))
        try:
            starts = _default_rows(planner, 2)
            good_goal = starts[0].copy()
            good_goal[1] += 0.2
            goal = _goal_batch_from_joint_rows(
                planner, np.stack([good_goal, good_goal])
            )
            unreachable = _goal_with_row_pose(
                goal, 0, [5.0, 5.0, 5.0], [1.0, 0.0, 0.0, 0.0]
            )
            first = planner.plan_pose(
                unreachable,
                _state(planner, starts),
                max_attempts=2,
                enable_graph_attempt=1,
            )
            self.assertIsNotNone(first)
            assert first is not None
            self.assertEqual(first.success[:, 0].tolist(), [False, True])
            first_good = np.asarray(
                first.js_solution.position, dtype=np.float32
            )[1, 0, : int(first.interpolated_last_tstep[1, 0]), :].copy()

            # Re-running and swapping the failed row's slot keeps row 1 identical.
            second = planner.plan_pose(
                goal, _state(planner, starts), max_attempts=2, enable_graph_attempt=1
            )
            self.assertIsNotNone(second)
            assert second is not None
            self.assertEqual(second.success[:, 0].tolist(), [True, True])
            good_steps = int(second.interpolated_last_tstep[0, 0])
            np.testing.assert_allclose(
                np.asarray(second.js_solution.position, dtype=np.float32)[
                    0, 0, :good_steps, :
                ],
                np.asarray(second.js_solution.position, dtype=np.float32)[
                    1, 0, :good_steps, :
                ],
                atol=1.0e-5,
                rtol=0.0,
            )
            np.testing.assert_allclose(
                first_good[: min(good_steps, first_good.shape[0])],
                np.asarray(second.js_solution.position, dtype=np.float32)[
                    0, 0, : min(good_steps, first_good.shape[0]), :
                ],
                atol=1.0e-5,
                rtol=0.0,
            )
        finally:
            planner.destroy()



if __name__ == "__main__":
    unittest.main()
