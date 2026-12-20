# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1-surface tests for curobo_py.motion_planner."""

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

from curobo_py import motion_planner as planner_module
from curobo_py.motion_planner import (
    GraspPlanResult,
    GraphCallTelemetry,
    MotionPlanner,
    MotionPlannerCfg,
)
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
PIPER_CONFIG = TESTS_DIR.parent / "examples" / "piper.yml"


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
    return MotionPlannerCfg.create(**kwargs)


def _state(planner: MotionPlanner, position: np.ndarray) -> JointState:
    return JointState.from_position(
        np.array(position, dtype=np.float32, copy=True),
        joint_names=planner.joint_names,
    )


def _goal_from_joints(planner: MotionPlanner, position: np.ndarray) -> GoalToolPose:
    state = planner.compute_kinematics(_state(planner, position))
    tool_poses = state.tool_poses
    links = len(planner.tool_frames)
    return GoalToolPose(
        tool_frames=list(planner.tool_frames),
        position=np.ascontiguousarray(
            np.asarray(tool_poses.position, dtype=np.float32).reshape(
                1, 1, links, 1, 3
            ),
            dtype=np.float32,
        ),
        quaternion=np.ascontiguousarray(
            np.asarray(tool_poses.quaternion, dtype=np.float32).reshape(
                1, 1, links, 1, 4
            ),
            dtype=np.float32,
        ),
    )


def _goal_from_pose(planner: MotionPlanner, position: List[float]) -> GoalToolPose:
    pose = Pose.from_list(list(position) + [1.0, 0.0, 0.0, 0.0])
    return GoalToolPose.from_poses(
        {planner.tool_frames[0]: pose},
        ordered_tool_frames=list(planner.tool_frames),
        num_goalset=1,
    )


def _quaternion_rotate_x(quaternion: np.ndarray, angle: float) -> np.ndarray:
    half = 0.5 * angle
    rotation = np.array([math.cos(half), math.sin(half), 0.0, 0.0], dtype=np.float32)
    w0, x0, y0, z0 = quaternion
    w1, x1, y1, z1 = rotation
    product = np.array(
        [
            w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
            w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
            w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
            w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
        ],
        dtype=np.float32,
    )
    return product / np.linalg.norm(product)


class T1SurfaceTests(_ContentTestCase):
    def test_module_aliases_and_names_match_t1(self) -> None:
        module = SURFACE["modules"]["curobo.motion_planner"]
        self.assertEqual(list(planner_module.__all__), module["all"])
        records = {
            name: SURFACE["symbols"][f"curobo.motion_planner.{name}"]
            for name in module["all"]
        }
        self.assertEqual(MotionPlanner.__name__, records["MotionPlanner"]["class_name"])
        self.assertEqual(
            MotionPlannerCfg.__name__, records["MotionPlannerCfg"]["class_name"]
        )
        self.assertEqual(
            GraspPlanResult.__name__, records["GraspPlanResult"]["class_name"]
        )
        self.assertTrue(dataclasses.is_dataclass(MotionPlannerCfg))
        self.assertTrue(dataclasses.is_dataclass(GraspPlanResult))
        self.assertFalse(dataclasses.is_dataclass(MotionPlanner))

        expected_fields = [
            field["name"]
            for field in records["GraspPlanResult"]["dataclass"]["fields"]
        ]
        self.assertEqual(
            [field.name for field in dataclasses.fields(GraspPlanResult)],
            expected_fields,
        )

    def test_members_matching_t1_exist_and_are_callable(self) -> None:
        planner = MotionPlanner(_cfg())
        try:
            expected = SURFACE["symbols"][
                "curobo.motion_planner.MotionPlanner"
            ]
            constructor = expected["constructor"]
            _assert_parameter_list(
                self,
                "MotionPlanner.__init__",
                MotionPlanner.__init__,
                constructor["parameters"],
                "self",
            )
            for name, member in expected["members"].items():
                label = f"MotionPlanner.{name}"
                if member["kind"] == "property":
                    self.assertIsInstance(
                        inspect.getattr_static(MotionPlanner, name), property, label
                    )
                elif member["kind"] == "method":
                    _assert_parameter_list(
                        self,
                        label,
                        getattr(MotionPlanner, name),
                        member["parameters"],
                        member["implicit_parameter"],
                    )
                else:
                    self.assertTrue(hasattr(planner, name), label)

            grasp_record = SURFACE["symbols"][
                "curobo.motion_planner.GraspPlanResult"
            ]
            for name, member in grasp_record["members"].items():
                if member["kind"] == "method":
                    _assert_parameter_list(
                        self,
                        f"GraspPlanResult.{name}",
                        getattr(GraspPlanResult, name),
                        member["parameters"],
                        member["implicit_parameter"],
                    )
                else:
                    self.assertTrue(hasattr(GraspPlanResult(), name), name)
            cfg_record = SURFACE["symbols"][
                "curobo.motion_planner.MotionPlannerCfg"
            ]
            constructor = cfg_record["constructor"]
            _assert_parameter_list(
                self,
                "MotionPlannerCfg.__init__",
                MotionPlannerCfg.__init__,
                constructor["parameters"],
                "self",
            )
        finally:
            planner.destroy()


class MotionPlannerPlannerTests(_ContentTestCase):
    def test_acceptance_warmup_plan_pose_and_reuse(self) -> None:
        planner = MotionPlanner(_cfg())
        try:
            self.assertIsInstance(planner.config, MotionPlannerCfg)
            self.assertEqual(planner.device_cfg.device, "cpu")
            self.assertEqual(
                planner.joint_names,
                [
                    "panda_joint1",
                    "panda_joint2",
                    "panda_joint3",
                    "panda_joint4",
                    "panda_joint5",
                    "panda_joint6",
                    "panda_joint7",
                ],
            )
            self.assertEqual(planner.action_dim, 7)
            self.assertEqual(planner.tool_frames, ["panda_hand"])
            self.assertEqual(planner.native_horizon, 81)
            self.assertIsInstance(planner.kinematics, type(planner.kinematics))
            self.assertIs(planner.ik_solver.kinematics, planner.kinematics)
            self.assertIs(planner.trajopt_solver.kinematics, planner.kinematics)
            self.assertEqual(planner.graph_planner.algorithm, "prm")
            self.assertIsNone(planner.graph_seed_fitter)
            default_state = planner.default_joint_state
            self.assertEqual(tuple(default_state.position.shape), (7,))
            self.assertEqual(default_state.joint_names, planner.joint_names)

            self.assertTrue(planner.warmup(enable_graph=False, num_warmup_iterations=2))
            start = planner.default_joint_state.clone().unsqueeze(0)
            goal_position = start.position.copy()
            goal_position[0, 1] += 0.25
            goal = _goal_from_joints(planner, goal_position[0])
            approaches_before = planner.graph_planner.algorithm
            native_before = planner._native
            result = planner.plan_pose(goal, start, max_attempts=2)
            self.assertIsNotNone(result)
            assert result is not None
            self.assertEqual(tuple(result.success.shape), (1, 1))
            self.assertTrue(bool(result.success.any()))
            self.assertGreaterEqual(float(result.position_error[0, 0]), 0.0)
            self.assertLessEqual(
                float(result.position_error[0, 0]),
                float(planner.config.trajopt_solver_config.position_tolerance)
                + 1.0e-5,
            )
            self.assertLessEqual(
                float(result.rotation_error[0, 0]),
                float(planner.config.trajopt_solver_config.orientation_tolerance)
                + 1.0e-5,
            )
            trajectory = result.get_interpolated_plan()
            self.assertIsNotNone(trajectory)
            assert trajectory is not None
            self.assertEqual(trajectory.position.ndim, 4)
            steps = int(trajectory.position.shape[-2])
            self.assertGreater(steps, 0)
            self.assertLessEqual(steps, planner.native_horizon)
            self.assertEqual(int(trajectory.position.shape[-1]), planner.action_dim)
            dt = float(np.asarray(trajectory.dt).reshape(-1)[0])
            self.assertGreater(dt, 0.0)
            self.assertTrue(bool(np.isfinite(trajectory.position).all()))
            final_state = JointState.from_position(
                trajectory.position[0, 0, -1, :], joint_names=planner.joint_names
            )
            final_tool = planner.compute_kinematics(final_state).tool_poses
            goal_position_array = goal.position[0, 0, 0, 0]
            final_position_array = np.asarray(final_tool.position, dtype=np.float32)[
                0, 0, 0
            ]
            np.testing.assert_allclose(
                final_position_array,
                goal_position_array,
                atol=float(planner.config.trajopt_solver_config.position_tolerance)
                + 1.0e-4,
            )

            # Repeated requests must reuse the same native planner and IK.
            second = planner.plan_pose(goal, start, max_attempts=2)
            self.assertIsNotNone(second)
            self.assertIs(planner._native, native_before)
            self.assertIs(planner.ik_solver.kinematics, planner.kinematics)
            telemetry = planner._native.telemetry()
            self.assertEqual(int(telemetry["constructed_solvers"]), 1)
            self.assertGreaterEqual(int(telemetry["calls"]), 2)
            self.assertEqual(planner.graph_planner.algorithm, approaches_before)
        finally:
            planner.destroy()

    def test_plan_cspace_and_reset_seed(self) -> None:
        planner = MotionPlanner(_cfg())
        try:
            start = planner.default_joint_state.clone().unsqueeze(0)
            goal_position = start.position[0].copy()
            goal_position[2] += 0.2
            goal_state = _state(planner, goal_position)
            result = planner.plan_cspace(goal_state, start, max_attempts=2)
            self.assertIsNotNone(result)
            assert result is not None
            self.assertTrue(bool(result.success.any()))
            self.assertLessEqual(float(result.cspace_error[0, 0]), 0.05)
            trajectory = result.get_interpolated_plan()
            self.assertIsNotNone(trajectory)
            assert trajectory is not None
            self.assertGreater(int(trajectory.position.shape[-2]), 0)
            final_position = trajectory.position[0, 0, -1, :]
            np.testing.assert_allclose(
                final_position,
                goal_position,
                atol=float(planner.config.trajopt_solver_config.position_tolerance),
            )
            planner.reset_seed()
            self.assertGreaterEqual(planner.last_planning_attempts, 0)
        finally:
            planner.destroy()

    def test_plan_pose_waypoints_tolerances_and_prepare(self) -> None:
        planner = MotionPlanner(_cfg())
        try:
            start = planner.default_joint_state.clone().unsqueeze(0)
            first_position = start.position[0].copy()
            first_position[2] += 0.15
            second_position = start.position[0].copy()
            second_position[1] += 0.2
            second_position[3] += 0.1
            first_goal = _goal_from_joints(planner, first_position)
            second_goal = _goal_from_joints(planner, second_position)
            waypoints = GoalToolPose(
                tool_frames=list(planner.tool_frames),
                position=np.ascontiguousarray(
                    np.concatenate(
                        [first_goal.position, second_goal.position], axis=1
                    ),
                    dtype=np.float32,
                ),
                quaternion=np.ascontiguousarray(
                    np.concatenate(
                        [first_goal.quaternion, second_goal.quaternion], axis=1
                    ),
                    dtype=np.float32,
                ),
            )
            prepared = planner.prepare_pose_waypoints(waypoints, start)
            self.assertEqual(prepared.tool_frames, planner.tool_frames)
            self.assertEqual(
                tuple(prepared.position.shape),
                (1, planner.native_horizon, 1, 1, 3),
            )
            self.assertEqual(
                tuple(prepared.quaternion.shape),
                (1, planner.native_horizon, 1, 1, 4),
            )
            padding = planner.config.trajopt_solver_config.spline_layout.padding
            start_tool = planner.compute_kinematics(start).tool_poses
            start_position = np.asarray(start_tool.position, dtype=np.float32)[0, 0, :]
            np.testing.assert_allclose(
                prepared.position[0, :padding, :, 0, :],
                np.broadcast_to(start_position[None, :, :], (padding, 1, 3)),
                atol=1.0e-6,
            )
            np.testing.assert_allclose(
                prepared.position[0, -padding:, :, 0, :],
                np.broadcast_to(
                    second_goal.position[0, 0, :, 0, :][None, :, :],
                    (padding, 1, 3),
                ),
                atol=1.0e-6,
            )

            result = planner.plan_pose_waypoints(
                waypoints,
                start,
                path_tolerance=(0.02, math.radians(10.0)),
                final_tolerance=(0.005, 0.05),
                max_attempts=2,
                finetune_attempts=1,
                track_orientation=True,
                outer_iterations=4,
            )
            self.assertIsNotNone(result)
            assert result is not None
            self.assertTrue(bool(result.success.any()))
            self.assertEqual(result.trajectory_source, "waypoints")
            self.assertIsNotNone(result.waypoint_indices)
            self.assertEqual(
                len(result.waypoint_indices),
                2,
            )
            trajectory = result.get_interpolated_plan()
            self.assertIsNotNone(trajectory)
            assert trajectory is not None
            self.assertGreater(int(trajectory.position.shape[-2]), 0)
            self.assertLessEqual(float(result.position_error[0, 0]), 0.005 + 1.0e-4)
            self.assertLessEqual(float(result.rotation_error[0, 0]), 0.05 + 1.0e-4)

            with self.assertRaises(ValueError):
                planner.plan_pose_waypoints(
                    waypoints,
                    start,
                    path_tolerance=(0.0, 0.1),
                    final_tolerance=(0.005, 0.05),
                )
            with self.assertRaises(ValueError):
                planner.plan_pose_waypoints(
                    waypoints,
                    start,
                    path_tolerance=(0.02, 0.1),
                    final_tolerance=(0.005, math.pi + 0.1),
                )
            tight = planner.plan_pose_waypoints(
                waypoints,
                start,
                path_tolerance=(0.02, 0.1),
                final_tolerance=(1.0e-9, 0.05),
                max_attempts=1,
            )
            self.assertTrue(tight is None or not bool(tight.success.any()))
        finally:
            planner.destroy()

    def test_plan_pose_waypoints_track_orientation_false(self) -> None:
        planner = MotionPlanner(_cfg())
        try:
            start = planner.default_joint_state.clone().unsqueeze(0)
            goal_position = start.position[0].copy()
            goal_position[1] += 0.15
            goal = _goal_from_joints(planner, goal_position)
            rotated = GoalToolPose(
                tool_frames=list(goal.tool_frames),
                position=goal.position.copy(),
                quaternion=goal.quaternion.copy(),
            )
            rotated.quaternion[0, 0, 0, 0, :] = _quaternion_rotate_x(
                rotated.quaternion[0, 0, 0, 0, :], math.pi
            )
            result = planner.plan_pose_waypoints(
                rotated,
                start,
                path_tolerance=(0.02, math.radians(10.0)),
                final_tolerance=(0.02, math.radians(10.0)),
                max_attempts=2,
                track_orientation=False,
            )
            self.assertIsNotNone(result)
            assert result is not None
            self.assertTrue(bool(result.success.any()))
            self.assertLessEqual(float(result.position_error[0, 0]), 0.02 + 1.0e-4)
        finally:
            planner.destroy()

    def test_plan_grasp_franka(self) -> None:
        planner = MotionPlanner(_cfg())
        try:
            start = planner.default_joint_state.clone().unsqueeze(0)
            goal_position = start.position[0].copy()
            goal_position[0] += 0.02
            goal_position[1] += 0.15
            goal = _goal_from_joints(planner, goal_position)
            result = planner.plan_grasp(goal, start)
            self.assertIsInstance(result, GraspPlanResult)
            self.assertTrue(bool(result.success.any()))
            self.assertTrue(bool(result.approach_success.any()))
            self.assertTrue(bool(result.grasp_success.any()))
            self.assertTrue(bool(result.lift_success.any()))
            self.assertEqual(int(result.goalset_index.reshape(-1)[0]), 0)
            self.assertIsNotNone(result.goalset_result)
            self.assertTrue(bool(result.goalset_result.success.any()))
            self.assertGreaterEqual(result.planning_time, 0.0)
            self.assertIn("succeeded", result.status or "")
            for getter in (
                result.get_approach_interpolated_plan,
                result.get_grasp_interpolated_plan,
                result.get_lift_interpolated_plan,
            ):
                plan = getter()
                self.assertIsInstance(plan, JointState)
                self.assertGreater(int(plan.position.shape[-2]), 0)
            self.assertIsNone(result.get_approach_trajectory())
            self.assertIsNone(result.get_grasp_trajectory())
            self.assertIsNone(result.get_lift_trajectory())

            without_grasp = planner.plan_grasp(
                goal,
                start,
                plan_approach_to_grasp=False,
                disable_collision_links=["panda_leftfinger"],
            )
            self.assertTrue(bool(without_grasp.approach_success.any()))
            self.assertFalse(without_grasp._grasp_attempted)
            self.assertIsNone(without_grasp.get_grasp_interpolated_plan())
        finally:
            planner.destroy()

    def test_plan_grasp_piper_if_available(self) -> None:
        if not PIPER_CONFIG.exists():
            self.skipTest("piper.yml example is not available")
        try:
            config = MotionPlannerCfg.create(robot=str(PIPER_CONFIG))
            planner = MotionPlanner(config)
        except FileNotFoundError as error:
            self.skipTest(f"piper URDF assets are unavailable: {error}")
        try:
            start = planner.default_joint_state.clone().unsqueeze(0)
            goal_position = start.position[0].copy()
            goal_position[1 % len(goal_position)] += 0.2
            goal = _goal_from_joints(planner, goal_position)
            result = planner.plan_grasp(goal, start)
            self.assertIsInstance(result, GraspPlanResult)
            self.assertTrue(bool(result.success.any()))
        finally:
            planner.destroy()

    def test_qa_failures_and_lifecycle(self) -> None:
        planner = MotionPlanner(_cfg())
        try:
            start = planner.default_joint_state.clone().unsqueeze(0)
            unreachable = _goal_from_pose(
                planner,
                [5.0, 5.0, 5.0],
            )
            result = planner.plan_pose(unreachable, start, max_attempts=2)
            self.assertIsNone(result)

            goal_position = start.position[0].copy()
            goal_position[1] += 0.25
            goal = _goal_from_joints(planner, goal_position)
            target = goal.position[0, 0, 0, 0]
            scene = Scene(
                cuboid=[
                    Cuboid(
                        name="block",
                        dims=[0.5, 0.5, 0.5],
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
            planner.update_world(scene)
            colliding = planner.plan_pose(goal, start, max_attempts=2)
            self.assertTrue(
                colliding is None or not bool(colliding.success.any())
            )
            with self.assertRaises(ValueError):
                planner.update_world(None)
            planner.clear_scene_cache()
            self.assertIsNone(planner.scene_collision_checker.scene_model)
        finally:
            planner.destroy()

        with self.assertRaises(ValueError):
            MotionPlannerCfg.create(robot="franka.yml", graph_planner_algorithm="bogus")
        invalid_cfg = _cfg()
        invalid_cfg.graph_planner_algorithm = "bogus"
        with self.assertRaises(ValueError):
            MotionPlanner(invalid_cfg)

        with MotionPlanner(_cfg()) as scoped:
            scoped.reset_seed()
        with self.assertRaises(RuntimeError):
            scoped.reset_seed()
        with self.assertRaises(RuntimeError):
            scoped.plan_cspace(
                scoped.default_joint_state.clone().unsqueeze(0),
                scoped.default_joint_state.clone().unsqueeze(0),
            )
        scoped.destroy()

    def test_telemetry_and_graph_attempt(self) -> None:
        planner = MotionPlanner(_cfg())
        try:
            start = planner.default_joint_state.clone().unsqueeze(0)
            goal_position = start.position[0].copy()
            goal_position[1] += 0.2
            goal = _goal_from_joints(planner, goal_position)
            result = planner.plan_pose(
                goal, start, max_attempts=1, enable_graph_attempt=0
            )
            self.assertIsNotNone(result)
            self.assertGreaterEqual(planner.last_graph_calls, 1)
            self.assertGreaterEqual(planner.last_graph_time, 0.0)
            self.assertEqual(planner.last_planning_attempts, 1)
            records = planner.last_graph_call_telemetry
            self.assertEqual(len(records), planner.last_graph_calls)
            for record in records:
                self.assertIsInstance(record, GraphCallTelemetry)
                self.assertGreaterEqual(record.solve_time, 0.0)
                self.assertIsInstance(record.success, bool)
                self.assertIsInstance(record.budget_exhausted, (bool, type(None)))
            self.assertEqual(
                planner.last_graph_success, any(record.success for record in records)
            )
            self.assertTrue(planner.warmup(enable_graph=True, num_warmup_iterations=1))
            self.assertEqual(planner.last_graph_calls, 0)
            self.assertFalse(planner.last_graph_success)
            self.assertEqual(planner.last_graph_call_telemetry, [])
        finally:
            planner.destroy()

    def test_update_world_and_scene_config(self) -> None:
        planner = MotionPlanner(_cfg(scene_model="collision_table.yml"))
        try:
            self.assertIsNotNone(planner.scene_collision_checker.scene_model)
            start = planner.default_joint_state.clone().unsqueeze(0)
            goal_position = start.position[0].copy()
            goal_position[1] += 0.2
            goal = _goal_from_joints(planner, goal_position)
            self.assertTrue(bool(planner.plan_pose(goal, start, max_attempts=2).success.any()))
            planner.update_world(Scene())
            self.assertTrue(bool(planner.plan_pose(goal, start, max_attempts=2).success.any()))
            planner.scene_collision_checker.clear_cache()
            self.assertIsNone(planner.scene_collision_checker.scene_model)
            with self.assertRaises(NotImplementedError):
                planner.scene_collision_checker.update_obstacle_pose(
                    "table", Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
                )
        finally:
            planner.destroy()

    def test_link_collision_and_inertials(self) -> None:
        planner = MotionPlanner(_cfg())
        try:
            planner.disable_link_collision(["panda_hand"])
            planner.enable_link_collision(["panda_hand"])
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
        finally:
            planner.destroy()

    def test_criteria_updates(self) -> None:
        planner = MotionPlanner(_cfg())
        try:
            planner.update_tool_pose_criteria({"panda_hand": ToolPoseCriteria()})
            planner.update_tool_relative_transform_criteria(
                {"panda_hand": ToolRelativeTransformCriteria()}
            )
            planner.update_tool_velocity_limit_criteria(
                {"panda_hand": ToolVelocityLimitCriteria()}
            )
            start = planner.default_joint_state.clone().unsqueeze(0)
            goal_position = start.position[0].copy()
            goal_position[1] += 0.2
            goal = _goal_from_joints(planner, goal_position)
            self.assertTrue(bool(planner.plan_pose(goal, start, max_attempts=2).success.any()))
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
        finally:
            planner.destroy()

    def test_attachment_manager(self) -> None:
        planner = MotionPlanner(_cfg())
        try:
            manager = planner.attachment_manager
            self.assertIs(manager, planner.attachment_manager)
            self.assertEqual(manager.link_capacity("attached_object"), 4)
            nominal = manager.nominal_spheres("attached_object")
            self.assertEqual(nominal.shape, (4, 4))
            self.assertEqual(manager.link_spheres("attached_object").shape, (4, 4))
            self.assertFalse(manager.is_attached("attached_object"))
            self.assertIsNone(manager.attached_link)

            spheres = np.array(
                [[0.0, 0.0, 0.05, 0.02], [0.01, 0.0, 0.05, 0.02]], dtype=np.float32
            )
            count = manager.attach("attached_object", spheres)
            self.assertEqual(count, 2)
            self.assertTrue(manager.is_attached("attached_object"))
            self.assertEqual(manager.attached_link, "attached_object")
            attached = manager.link_spheres("attached_object")
            self.assertEqual(attached.shape, (4, 4))
            np.testing.assert_allclose(attached[:2], spheres, atol=1.0e-6)
            self.assertLess(attached[2, 3], 0.0)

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
            detached = manager.detach()
            self.assertEqual(detached, "attached_object")
            self.assertFalse(manager.is_attached("attached_object"))
            nominal_mass, nominal_com, nominal_inertia = manager.link_inertial(
                "attached_object"
            )
            self.assertGreater(nominal_mass, 0.0)
            self.assertEqual(nominal_com.shape, (3,))
            self.assertEqual(nominal_inertia.shape, (6,))

            with self.assertRaises(ValueError):
                manager.link_capacity("not_a_link")
            with self.assertRaises(ValueError):
                manager.attach("attached_object", np.zeros((2, 3), dtype=np.float32))
            with self.assertRaises(NotImplementedError):
                manager.attach_from_scene()
        finally:
            planner.destroy()

    def test_warmup_options_and_argument_validation(self) -> None:
        planner = MotionPlanner(_cfg())
        try:
            with self.assertRaises(NotImplementedError):
                planner.warmup(tool_relative_transform_target=object())
            with self.assertRaises(ValueError):
                planner.warmup(warmup_joint_index=99)
            with self.assertRaises(ValueError):
                planner.warmup(num_warmup_iterations=0)
            start = planner.default_joint_state.clone().unsqueeze(0)
            goal_position = start.position[0].copy()
            goal_position[1] += 0.2
            goal = _goal_from_joints(planner, goal_position)
            with self.assertRaises(NotImplementedError):
                planner.plan_pose(
                    goal, start, tool_relative_transform_target=object()
                )
            with self.assertRaises(ValueError):
                planner.plan_pose(goal, start, max_attempts=0)
            with self.assertRaises(ValueError):
                planner.plan_pose(goal, start, enable_graph_attempt=-1)
            with self.assertRaises(ValueError):
                planner.plan_pose(goal, start, finetune_attempts=-1)
            with self.assertRaises(ValueError):
                planner.plan_cspace(start, start, max_attempts=0)
            with self.assertRaises(ValueError):
                planner.plan_grasp(goal, start, grasp_approach_axis="w")
            with self.assertRaises(ValueError):
                planner.plan_grasp(
                    goal,
                    start,
                    grasp_path_tolerance=(0.02, 0.0),
                )
        finally:
            planner.destroy()


class GraspPlanResultTests(unittest.TestCase):
    def test_defaults_and_interpolated_plan_trimming(self) -> None:
        result = GraspPlanResult()
        self.assertIsNone(result.success)
        self.assertEqual(result.planning_time, 0.0)
        self.assertFalse(result._approach_attempted)
        self.assertFalse(result._grasp_attempted)
        self.assertFalse(result._lift_attempted)
        self.assertIsNone(result.get_approach_interpolated_plan())
        self.assertIsNone(result.get_grasp_interpolated_plan())
        self.assertIsNone(result.get_lift_interpolated_plan())
        self.assertIsNone(result.get_approach_trajectory())

        positions = np.zeros((1, 1, 5, 7), dtype=np.float32)
        positions[0, 0, :, 0] = np.arange(5, dtype=np.float32)
        trajectory = JointState.from_position(
            positions[0, 0, :, :], joint_names=[f"j{i}" for i in range(7)]
        )
        result.approach_interpolated_trajectory = JointState(
            position=positions,
            joint_names=[f"j{i}" for i in range(7)],
            dt=np.full((1, 1), 0.1, dtype=np.float32),
        )
        result.approach_interpolated_last_tstep = np.array([[3]], dtype=np.int64)
        trimmed = result.get_approach_interpolated_plan()
        self.assertIsInstance(trimmed, JointState)
        assert trimmed is not None
        self.assertEqual(tuple(trimmed.position.shape), (1, 1, 3, 7))
        self.assertIsInstance(trajectory, JointState)
        result.grasp_interpolated_trajectory = JointState(
            position=positions,
            joint_names=[f"j{i}" for i in range(7)],
            dt=np.full((1, 1), 0.1, dtype=np.float32),
        )
        result.grasp_interpolated_last_tstep = np.array([3, 2], dtype=np.int64)
        with self.assertRaises(ValueError):
            result.get_grasp_interpolated_plan()
        result.grasp_interpolated_last_tstep = np.array([[0]], dtype=np.int64)
        self.assertIsNone(result.get_grasp_interpolated_plan())
        result.grasp_interpolated_last_tstep = np.array([[9]], dtype=np.int64)
        with self.assertRaises(ValueError):
            result.get_grasp_interpolated_plan()
        result.lift_interpolated_trajectory = JointState(
            position=positions,
            joint_names=[f"j{i}" for i in range(7)],
            dt=np.full((1, 1), 0.1, dtype=np.float32),
        )
        self.assertEqual(
            tuple(result.get_lift_interpolated_plan().position.shape),
            (1, 1, 5, 7),
        )

if __name__ == "__main__":
    unittest.main()
