# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1-surface tests for curobo_py.inverse_kinematics."""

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

from curobo_py import inverse_kinematics as ik_module
from curobo_py.inverse_kinematics import (
    IKSolver,
    IKSolverCfg,
    IKSolverResult,
    InverseKinematics,
    InverseKinematicsCfg,
    InverseKinematicsResult,
)
from curobo_py.kinematics import Kinematics, KinematicsCfg, RobotCfg
from curobo_py.scene import Cuboid, Scene, Sphere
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


def _robot_cfg(tool_frames: List[str]) -> RobotCfg:
    kinematics = KinematicsCfg.from_robot_yaml_file(
        "franka.yml", tool_frames=list(tool_frames)
    )
    return RobotCfg(kinematics=kinematics, device_cfg=kinematics.device_cfg)


def _cfg(robot: Any = "franka.yml", **kwargs: Any) -> IKSolverCfg:
    return IKSolverCfg.create(robot=robot, **kwargs)


def _pose_for_position(ik: InverseKinematics, joint_position: np.ndarray) -> JointState:
    return JointState.from_position(
        np.asarray(joint_position, dtype=np.float32), joint_names=ik.joint_names
    )


def _goal_from_joints(
    ik: InverseKinematics,
    joint_position: np.ndarray,
    extra_goals: Optional[Dict[int, np.ndarray]] = None,
    num_goalset: int = 1,
) -> GoalToolPose:
    state = ik.compute_kinematics(_pose_for_position(ik, joint_position))
    pose = state.tool_poses
    position4 = np.asarray(pose.position, dtype=np.float32)
    quaternion4 = np.asarray(pose.quaternion, dtype=np.float32)
    links = len(ik.tool_frames)
    position = np.zeros((1, 1, links, num_goalset, 3), dtype=np.float32)
    quaternion = np.zeros((1, 1, links, num_goalset, 4), dtype=np.float32)
    quaternion[..., 0] = 1.0
    position[0, 0, :, 0, :] = position4[0, 0, :, :]
    quaternion[0, 0, :, 0, :] = quaternion4[0, 0, :, :]
    for goal_index, target in (extra_goals or {}).items():
        position[0, 0, :, goal_index, :] = np.asarray(target, dtype=np.float32)
        quaternion[0, 0, :, goal_index, :] = [1.0, 0.0, 0.0, 0.0]
    return GoalToolPose(
        tool_frames=list(ik.tool_frames), position=position, quaternion=quaternion
    )


def _goalset_with_unreachable_first(
    ik: InverseKinematics, joint_position: np.ndarray
) -> GoalToolPose:
    state = ik.compute_kinematics(_pose_for_position(ik, joint_position))
    pose = state.tool_poses
    position4 = np.asarray(pose.position, dtype=np.float32)
    quaternion4 = np.asarray(pose.quaternion, dtype=np.float32)
    links = len(ik.tool_frames)
    position = np.zeros((1, 1, links, 2, 3), dtype=np.float32)
    quaternion = np.zeros((1, 1, links, 2, 4), dtype=np.float32)
    quaternion[..., 0] = 1.0
    position[..., 0, :] = [5.0, 0.0, 0.0]
    position[0, 0, :, 1, :] = position4[0, 0, :, :]
    quaternion[0, 0, :, 1, :] = quaternion4[0, 0, :, :]
    return GoalToolPose(
        tool_frames=list(ik.tool_frames), position=position, quaternion=quaternion
    )


def _unreachable_goal(ik: InverseKinematics) -> GoalToolPose:
    links = len(ik.tool_frames)
    position = np.zeros((1, 1, links, 1, 3), dtype=np.float32)
    quaternion = np.zeros((1, 1, links, 1, 4), dtype=np.float32)
    quaternion[..., 0] = 1.0
    position[..., 0, :] = [5.0, 0.0, 0.0]
    return GoalToolPose(
        tool_frames=list(ik.tool_frames), position=position, quaternion=quaternion
    )


def _quaternion_angle(first: np.ndarray, second: np.ndarray) -> float:
    dot = abs(float(np.dot(first, second)))
    return 2.0 * math.acos(min(1.0, dot))


class T1SurfaceTests(unittest.TestCase):
    def test_module_aliases_and_names_match_t1(self) -> None:
        module = SURFACE["modules"]["curobo.inverse_kinematics"]
        self.assertEqual(list(ik_module.__all__), module["all"])
        records = {
            name: SURFACE["symbols"][f"curobo.inverse_kinematics.{name}"]
            for name in module["all"]
        }
        self.assertIs(InverseKinematics, IKSolver)
        self.assertEqual(IKSolver.__name__, records["InverseKinematics"]["class_name"])
        self.assertIs(InverseKinematicsCfg, IKSolverCfg)
        self.assertEqual(
            IKSolverCfg.__name__, records["InverseKinematicsCfg"]["class_name"]
        )
        self.assertIs(InverseKinematicsResult, IKSolverResult)
        self.assertEqual(
            IKSolverResult.__name__, records["InverseKinematicsResult"]["class_name"]
        )
        self.assertTrue(dataclasses.is_dataclass(IKSolverCfg))
        self.assertTrue(dataclasses.is_dataclass(IKSolverResult))
        for public_name, cls in (
            ("InverseKinematics", IKSolver),
            ("InverseKinematicsCfg", IKSolverCfg),
            ("InverseKinematicsResult", IKSolverResult),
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
        record = SURFACE["symbols"]["curobo.inverse_kinematics.InverseKinematicsResult"]
        expected_fields = record["dataclass"]["fields"]
        actual_fields = list(dataclasses.fields(IKSolverResult))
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


class IKBehaviorTests(_ContentTestCase):
    def test_metadata_properties_and_kinematics_delegation(self) -> None:
        cfg = _cfg(num_seeds=8)
        ik = InverseKinematics(cfg)
        try:
            self.assertIs(ik.config, cfg)
            self.assertIsInstance(ik.core, object)
            self.assertIsNotNone(ik.seed_ik_solver)
            active_names = [f"panda_joint{index}" for index in range(1, 8)]
            self.assertEqual(ik.joint_names, active_names)
            self.assertEqual(ik.tool_frames, ["panda_hand"])
            self.assertEqual(ik.action_dim, 7)
            self.assertEqual(ik.action_horizon, 1)
            self.assertIs(ik.device_cfg, cfg.device_cfg)
            self.assertEqual(ik.problem_batch_size, 0)
            self.assertIsInstance(ik.kinematics, Kinematics)
            self.assertEqual(ik.kinematics.joint_names, active_names)
            self.assertIs(ik.core.kinematics, ik.kinematics)
            self.assertEqual(ik.core.action_dim, 7)
            self.assertTrue(ik.seed_ik_solver.use_cuda_graph)

            default_position = ik.default_joint_position
            self.assertEqual(default_position.shape, (7,))
            self.assertEqual(default_position.dtype, np.float32)
            self.assertTrue(bool(np.isfinite(default_position).all()))
            default_state = ik.default_joint_state
            self.assertIsInstance(default_state, JointState)
            self.assertEqual(default_state.joint_names, active_names)
            np.testing.assert_allclose(default_state.position, default_position)

            state = ik.compute_kinematics(default_state)
            self.assertEqual(tuple(state.tool_poses.position.shape), (1, 1, 1, 3))
            self.assertEqual(tuple(state.tool_poses.quaternion.shape), (1, 1, 1, 4))
            active = ik.get_active_js(default_state)
            self.assertEqual(active.joint_names, active_names)
            full = ik.get_full_js(default_state)
            self.assertEqual(
                full.joint_names,
                active_names + ["panda_finger_joint1", "panda_finger_joint2"],
            )
            self.assertEqual(tuple(full.position.shape), (9,))
            np.testing.assert_allclose(
                full.position[7:], np.full((2,), 0.04, dtype=np.float32), atol=1e-6
            )
            ik.reset_seed()
            ik.core.reset_seed()
            ik.seed_ik_solver.reset_seed()
            ik.core.reset_cuda_graph()
            ik.core.destroy()
        finally:
            ik.destroy()

        cfg_no_seed = dataclasses.replace(_cfg(num_seeds=4), use_lm_seed=False)
        ik_no_seed = InverseKinematics(cfg_no_seed)
        try:
            self.assertIsNone(ik_no_seed.seed_ik_solver)
        finally:
            ik_no_seed.destroy()

    def test_solve_pose_fk_target_shapes_and_tolerances(self) -> None:
        cfg = _cfg(num_seeds=8)
        ik = InverseKinematics(cfg)
        try:
            default_position = ik.default_joint_position
            goal = _goal_from_joints(ik, default_position)
            result = ik.solve_pose(
                goal, current_state=ik.default_joint_state, return_seeds=3
            )
            self.assertIsInstance(result, IKSolverResult)
            self.assertEqual(tuple(result.success.shape), (1, 3))
            self.assertEqual(result.success.dtype, np.bool_)
            self.assertTrue(bool(result.success.any()))
            self.assertEqual(tuple(result.solution.shape), (1, 3, 7))
            self.assertEqual(result.solution.dtype, np.float32)
            self.assertEqual(tuple(result.position_error.shape), (1, 3))
            self.assertEqual(result.position_error.dtype, np.float32)
            self.assertEqual(tuple(result.rotation_error.shape), (1, 3))
            self.assertEqual(tuple(result.goalset_index.shape), (1, 3, 1))
            self.assertEqual(tuple(result.optimized_seeds.shape), (1, cfg.num_seeds, 7))
            self.assertEqual(tuple(result.seed_cost.shape), (1, cfg.num_seeds))
            self.assertEqual(tuple(result.feasible.shape), (1, 3))
            self.assertEqual(result.feasible.dtype, np.bool_)
            self.assertEqual(result.batch_size, 1)
            self.assertEqual(result.num_seeds, cfg.num_seeds)
            self.assertAlmostEqual(result.position_tolerance, cfg.position_tolerance)
            self.assertAlmostEqual(
                result.orientation_tolerance, cfg.orientation_tolerance
            )
            self.assertIsNone(result.metrics)
            self.assertIsNone(result.cspace_error)
            self.assertIsNone(result.seed_rank)
            self.assertIsNone(result.total_cost_reshaped)
            self.assertIsNone(result.solution_state)
            self.assertGreaterEqual(result.solve_time, 0.0)
            self.assertGreaterEqual(result.total_time, 0.0)
            self.assertIsInstance(result.debug_info, dict)
            self.assertEqual(tuple(result.debug_info["seed_idx"].shape), (1, 3))
            self.assertIsInstance(result.js_solution, JointState)
            self.assertEqual(
                result.js_solution.joint_names,
                ik.joint_names + ["panda_finger_joint1", "panda_finger_joint2"],
            )
            self.assertEqual(tuple(result.js_solution.position.shape), (1, 3, 9))
            np.testing.assert_allclose(
                result.js_solution.position[..., :7], result.solution, atol=1e-6
            )
            np.testing.assert_allclose(
                result.js_solution.position[..., 7:],
                np.full((1, 3, 2), 0.04, dtype=np.float32),
                atol=1e-6,
            )
            self.assertEqual(ik.problem_batch_size, cfg.num_seeds)

            successful = np.argwhere(result.success)[:, 1]
            self.assertGreater(int(successful.size), 0)
            for seed_index in successful:
                row = int(seed_index)
                self.assertLessEqual(
                    float(result.position_error[0, row]), cfg.position_tolerance
                )
                self.assertLessEqual(
                    float(result.rotation_error[0, row]), cfg.orientation_tolerance
                )
                solution_state = ik.compute_kinematics(
                    _pose_for_position(ik, result.solution[0, row])
                )
                actual_pose = solution_state.tool_poses
                np.testing.assert_allclose(
                    actual_pose.position[0, 0, 0],
                    goal.position[0, 0, 0, 0],
                    atol=cfg.position_tolerance,
                )
                self.assertLessEqual(
                    _quaternion_angle(
                        actual_pose.quaternion[0, 0, 0],
                        goal.quaternion[0, 0, 0, 0],
                    ),
                    cfg.orientation_tolerance,
                )
            unique = ik.get_unique_solution(2)
            self.assertEqual(unique.ndim, 2)
            self.assertEqual(unique.shape[1], 7)
            self.assertLessEqual(unique.shape[0], 3)
            self.assertGreater(unique.shape[0], 0)
            with self.assertRaises(ValueError):
                ik.get_unique_solution(7)
            with self.assertRaises(ValueError):
                ik.get_unique_solution(-1)
            with self.assertRaises(ValueError):
                ik.get_unique_solution("2")
        finally:
            ik.destroy()

    def test_solve_goalset_with_multiple_goals_and_links(self) -> None:
        cfg = _cfg(num_seeds=8, max_goalset=2)
        ik = InverseKinematics(cfg)
        try:
            default_position = ik.default_joint_position
            goal = _goalset_with_unreachable_first(ik, default_position)
            result = ik.solve_goalset(
                goal, current_state=ik.default_joint_state, return_seeds=2
            )
            self.assertEqual(tuple(result.success.shape), (1, 2))
            self.assertTrue(bool(result.success.any()))
            self.assertEqual(tuple(result.goalset_index.shape), (1, 2, 1))
            for seed_index in np.argwhere(result.success)[:, 1]:
                self.assertEqual(int(result.goalset_index[0, int(seed_index), 0]), 1)
        finally:
            ik.destroy()

        robot = _robot_cfg(["panda_hand", "panda_link7"])
        multi_cfg = _cfg(robot=robot, num_seeds=4, max_goalset=2)
        multi = InverseKinematics(multi_cfg)
        try:
            self.assertEqual(multi.tool_frames, ["panda_hand", "panda_link7"])
            default_position = multi.default_joint_position
            goal = _goalset_with_unreachable_first(multi, default_position)
            result = multi.solve_goalset(
                goal, current_state=multi.default_joint_state, return_seeds=1
            )
            self.assertEqual(tuple(result.success.shape), (1, 1))
            self.assertTrue(bool(result.success.any()))
            self.assertEqual(tuple(result.goalset_index.shape), (1, 1, 2))
            self.assertEqual(tuple(result.js_solution.position.shape), (1, 1, 9))
            np.testing.assert_array_equal(result.goalset_index[0, 0], [1, 1])

            too_many = _cfg(
                robot=_robot_cfg(["panda_hand"]), num_seeds=4, max_goalset=1
            )
            single = InverseKinematics(too_many)
            try:
                with self.assertRaises(ValueError):
                    single.solve_goalset(
                        _goalset_with_unreachable_first(
                            single, single.default_joint_position
                        ),
                        return_seeds=1,
                    )
            finally:
                single.destroy()
        finally:
            multi.destroy()

    def test_unreachable_target_returns_failed_result_not_error(self) -> None:
        cfg = _cfg(num_seeds=4)
        ik = InverseKinematics(cfg)
        try:
            result = ik.solve_pose(
                _unreachable_goal(ik),
                current_state=ik.default_joint_state,
                return_seeds=2,
            )
            self.assertIsInstance(result, IKSolverResult)
            self.assertEqual(tuple(result.success.shape), (1, 2))
            self.assertFalse(bool(result.success.any()))
            self.assertEqual(tuple(result.solution.shape), (1, 2, 7))
            self.assertTrue(bool(np.isfinite(result.solution).all()))
            self.assertEqual(tuple(result.feasible.shape), (1, 2))
            self.assertGreater(float(result.position_error[0, 0]), 1.0)
        finally:
            ik.destroy()

    def test_update_world_replaces_scene(self) -> None:
        cfg = _cfg(num_seeds=4)
        ik = InverseKinematics(cfg)
        try:
            goal = _goal_from_joints(ik, ik.default_joint_position)
            initial = ik.solve_pose(
                goal, current_state=ik.default_joint_state, return_seeds=1
            )
            self.assertTrue(bool(initial.success.any()))
            ik.update_world(
                Scene(
                    cuboid=[
                        Cuboid(
                            name="huge",
                            dims=[10.0, 10.0, 10.0],
                            pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                        )
                    ]
                )
            )
            blocked = ik.solve_pose(
                goal, current_state=ik.default_joint_state, return_seeds=1
            )
            self.assertFalse(bool(blocked.success.any()))
            ik.update_world(Scene(sphere=[Sphere(name="ball", pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], radius=10.0)]))
            blocked_sphere = ik.solve_pose(
                goal, current_state=ik.default_joint_state, return_seeds=1
            )
            self.assertFalse(bool(blocked_sphere.success.any()))
            ik.update_world(Scene())
            restored = ik.solve_pose(
                goal, current_state=ik.default_joint_state, return_seeds=1
            )
            self.assertTrue(bool(restored.success.any()))
            with self.assertRaises(ValueError):
                ik.update_world(None)
            with self.assertRaises(ValueError):
                ik.update_world(object())
        finally:
            ik.destroy()

        configured = InverseKinematics(
            _cfg(num_seeds=4, scene_model="collision_table.yml")
        )
        try:
            goal = _goal_from_joints(configured, configured.default_joint_position)
            result = configured.solve_pose(
                goal, current_state=configured.default_joint_state, return_seeds=1
            )
            self.assertTrue(bool(result.success.any()))
        finally:
            configured.destroy()

    def test_tracking_toggles_and_criteria_updates(self) -> None:
        cfg = _cfg(num_seeds=8)
        ik = InverseKinematics(cfg)
        try:
            unreachable = _unreachable_goal(ik)
            failed = ik.solve_pose(unreachable, return_seeds=1)
            self.assertFalse(bool(failed.success.any()))

            ik.disable_tool_pose_tracking()
            disabled = ik.solve_pose(unreachable, return_seeds=1)
            self.assertTrue(bool(disabled.success.all()))
            np.testing.assert_allclose(disabled.position_error, 0.0, atol=1e-7)
            np.testing.assert_allclose(disabled.rotation_error, 0.0, atol=1e-7)
            ik.enable_tool_pose_tracking()
            restored = ik.solve_pose(unreachable, return_seeds=1)
            self.assertFalse(bool(restored.success.any()))

            ik.disable_tool_pose_tracking(["panda_hand"])
            self.assertTrue(bool(ik.solve_pose(unreachable, return_seeds=1).success.all()))
            ik.enable_tool_pose_tracking(["panda_hand"])

            ik.update_tool_pose_criteria({"panda_hand": ToolPoseCriteria.disabled()})
            self.assertTrue(bool(ik.solve_pose(unreachable, return_seeds=1).success.all()))
            ik.update_tool_pose_criteria({"panda_hand": ToolPoseCriteria.track_pose()})
            self.assertFalse(
                bool(ik.solve_pose(unreachable, return_seeds=1).success.any())
            )

            ik.update_tool_relative_transform_criteria(
                {"panda_hand": ToolRelativeTransformCriteria.rigid()}
            )
            self.assertTrue(bool(ik._native.relative_criteria_enabled("panda_hand")))
            ik.update_tool_relative_transform_criteria(
                {"panda_hand": ToolRelativeTransformCriteria.disabled()}
            )
            self.assertFalse(bool(ik._native.relative_criteria_enabled("panda_hand")))

            ik.update_tool_velocity_limit_criteria(
                {"panda_hand": ToolVelocityLimitCriteria.limit(1.5, 2.5)}
            )
            speeds = ik._native.velocity_limit_max_speeds("panda_hand")
            self.assertIsNotNone(speeds)
            self.assertAlmostEqual(speeds[0], 1.5, places=5)
            self.assertAlmostEqual(speeds[1], 2.5, places=5)
            ik.update_tool_velocity_limit_criteria(
                {"panda_hand": ToolVelocityLimitCriteria.disabled()}
            )
            speeds = ik._native.velocity_limit_max_speeds("panda_hand")
            self.assertEqual(speeds, (0.0, 0.0))

            ik.disable_joint_position_tracking()
            self.assertFalse(bool(ik._native.joint_position_tracking))
            goal = _goal_from_joints(ik, ik.default_joint_position)
            self.assertTrue(
                bool(
                    ik.solve_pose(
                        goal, current_state=ik.default_joint_state, return_seeds=1
                    ).success.any()
                )
            )
            ik.enable_joint_position_tracking()
            self.assertTrue(bool(ik._native.joint_position_tracking))

            for updater in (
                lambda: ik.enable_tool_pose_tracking(["missing"]),
                lambda: ik.disable_tool_pose_tracking(["missing"]),
                lambda: ik.enable_tool_pose_tracking("panda_hand"),
                lambda: ik.update_tool_pose_criteria({"missing": ToolPoseCriteria.track_pose()}),
                lambda: ik.update_tool_pose_criteria({"panda_hand": object()}),
                lambda: ik.update_tool_relative_transform_criteria(
                    {"missing": ToolRelativeTransformCriteria.rigid()}
                ),
                lambda: ik.update_tool_relative_transform_criteria({"panda_hand": object()}),
                lambda: ik.update_tool_velocity_limit_criteria(
                    {"missing": ToolVelocityLimitCriteria.disabled()}
                ),
                lambda: ik.update_tool_velocity_limit_criteria({"panda_hand": object()}),
            ):
                with self.subTest(updater=updater):
                    with self.assertRaises(ValueError):
                        updater()
        finally:
            ik.destroy()

    def test_link_inertial_updates(self) -> None:
        cfg = _cfg(num_seeds=4)
        ik = InverseKinematics(cfg)
        try:
            before = ik._native.link_inertial("panda_link1")
            self.assertIsNotNone(before)
            ik.update_link_inertial(
                "panda_link1",
                mass=2.5,
                com=[0.1, 0.2, 0.3],
                inertia=[1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
            )
            updated = ik._native.link_inertial("panda_link1")
            self.assertAlmostEqual(updated[0], 2.5, places=5)
            np.testing.assert_allclose(
                updated[1], np.array([0.1, 0.2, 0.3], dtype=np.float32), atol=1e-6
            )
            np.testing.assert_allclose(
                updated[2],
                np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0], dtype=np.float32),
                atol=1e-6,
            )
            ik.update_link_inertial("panda_link1", mass=3.5)
            partial = ik._native.link_inertial("panda_link1")
            self.assertAlmostEqual(partial[0], 3.5, places=5)
            np.testing.assert_allclose(partial[2], updated[2], atol=1e-6)

            ik.update_links_inertial(
                {
                    "panda_link1": {"mass": 4.0},
                    "panda_link2": {"com": [0.0, 0.0, 0.1]},
                }
            )
            self.assertAlmostEqual(ik._native.link_inertial("panda_link1")[0], 4.0, places=5)
            np.testing.assert_allclose(
                ik._native.link_inertial("panda_link2")[1],
                np.array([0.0, 0.0, 0.1], dtype=np.float32),
                atol=1e-6,
            )
            with self.assertRaises(ValueError):
                ik.update_links_inertial(
                    {"panda_link1": {"mass": 9.0}, "missing": {"mass": 1.0}}
                )
            self.assertAlmostEqual(ik._native.link_inertial("panda_link1")[0], 4.0, places=5)

            for updater in (
                lambda: ik.update_link_inertial("missing", mass=1.0),
                lambda: ik.update_link_inertial("panda_link1", mass=-1.0),
                lambda: ik.update_link_inertial("panda_link1", com=[0.0, 0.0]),
                lambda: ik.update_link_inertial("panda_link1", inertia=[1.0]),
                lambda: ik.update_link_inertial("panda_link1"),
                lambda: ik.update_link_inertial("", mass=1.0),
                lambda: ik.update_links_inertial({}),
                lambda: ik.update_links_inertial([]),
                lambda: ik.update_links_inertial({"panda_link1": {}}),
                lambda: ik.update_links_inertial({"panda_link1": {"unknown": 1.0}}),
                lambda: ik.update_links_inertial({"panda_link1": {"mass": -2.0}}),
            ):
                with self.subTest(updater=updater):
                    with self.assertRaises(ValueError):
                        updater()

            goal = _goal_from_joints(ik, ik.default_joint_position)
            result = ik.solve_pose(
                goal, current_state=ik.default_joint_state, return_seeds=1
            )
            self.assertTrue(bool(result.success.any()))
        finally:
            ik.destroy()

    def test_sample_configs_and_prepare_action_seeds(self) -> None:
        cfg = _cfg(num_seeds=4)
        ik = InverseKinematics(cfg)
        try:
            ik.reset_seed()
            samples = ik.sample_configs(5, rejection_ratio=5)
            self.assertEqual(samples.ndim, 2)
            self.assertEqual(samples.shape[1], 7)
            self.assertLessEqual(samples.shape[0], 5)
            self.assertGreater(samples.shape[0], 0)
            self.assertEqual(samples.dtype, np.float32)
            self.assertTrue(bool(np.isfinite(samples).all()))
            limits = ik.kinematics.get_joint_limits().position
            self.assertTrue(bool((samples >= limits[0] - 1e-5).all()))
            self.assertTrue(bool((samples <= limits[1] + 1e-5).all()))
            ik.reset_seed()
            replay = ik.sample_configs(5, rejection_ratio=5)
            np.testing.assert_allclose(samples, replay)
            zero_samples = ik.sample_configs(0)
            self.assertEqual(tuple(zero_samples.shape), (1, 7))
            np.testing.assert_allclose(zero_samples, 0.0)
            self.assertEqual(tuple(ik.sample_configs(-3).shape), (1, 7))
            with self.assertRaises(ValueError):
                ik.sample_configs("5")
            with self.assertRaises(ValueError):
                ik.sample_configs(5, rejection_ratio=0)

            seeds = ik.prepare_action_seeds(2, 3)
            self.assertEqual(tuple(seeds.shape), (6, 1, 7))
            self.assertEqual(seeds.dtype, np.float32)
            self.assertTrue(bool(np.isfinite(seeds).all()))
            provided = np.array(
                [[[0.1] * 7, [0.2] * 7]], dtype=np.float32
            )
            mixed = ik.prepare_action_seeds(1, 3, seed_config=provided)
            self.assertEqual(tuple(mixed.shape), (3, 1, 7))
            np.testing.assert_allclose(mixed[0, 0], provided[0, 0])
            np.testing.assert_allclose(mixed[1, 0], provided[0, 1])
            with self.assertRaises(ValueError):
                ik.prepare_action_seeds(0, 3)
            with self.assertRaises(ValueError):
                ik.prepare_action_seeds(1, 0)
            with self.assertRaises(ValueError):
                ik.prepare_action_seeds(1, 2, seed_config=np.zeros((1, 7), dtype=np.float32))
            with self.assertRaises(ValueError):
                ik.prepare_action_seeds(
                    1, 2, seed_config=np.full((1, 1, 7), np.nan, dtype=np.float32)
                )

            ik.update_world(
                Scene(
                    cuboid=[
                        Cuboid(
                            name="huge",
                            dims=[10.0, 10.0, 10.0],
                            pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                        )
                    ]
                )
            )
            empty = ik.sample_configs(4, rejection_ratio=2)
            self.assertEqual(tuple(empty.shape), (0, 7))
        finally:
            ik.destroy()

    def test_reset_seed_shape_cuda_graph_and_destroy(self) -> None:
        cfg = _cfg(num_seeds=8)
        ik = InverseKinematics(cfg)
        goal = _goal_from_joints(ik, ik.default_joint_position)
        ik.reset_seed()
        first = ik.solve_pose(
            goal, current_state=ik.default_joint_state, return_seeds=2
        )
        ik.reset_seed()
        second = ik.solve_pose(
            goal, current_state=ik.default_joint_state, return_seeds=2
        )
        np.testing.assert_allclose(first.solution, second.solution, atol=1e-6)
        np.testing.assert_array_equal(first.success, second.success)
        np.testing.assert_allclose(first.seed_cost, second.seed_cost, atol=1e-5)

        ik.reset_seed()
        seeds = ik.prepare_action_seeds(1, 2)
        ik.reset_seed()
        np.testing.assert_allclose(seeds, ik.prepare_action_seeds(1, 2))
        ik.reset_shape()
        with self.assertRaises(ValueError):
            ik.get_unique_solution(2)
        result = ik.solve_pose(goal, return_seeds=1)
        self.assertTrue(bool(result.success.any()))
        self.assertIsNone(ik.reset_cuda_graph())
        self.assertTrue(bool(ik.solve_pose(goal, return_seeds=1).success.any()))
        self.assertEqual(tuple(ik.solve_pose(goal, return_seeds=1, run_optimizer=False).success.shape), (1, 1))
        with self.assertRaises(ValueError):
            ik.solve_pose(goal, run_optimizer=1)
        with self.assertRaises(ValueError):
            ik.solve_pose(goal, return_seeds=0)

        ik.destroy()
        ik.destroy()
        self.assertIs(ik.config, cfg)
        for call in (
            lambda: ik.solve_pose(goal),
            lambda: ik.solve_goalset(goal),
            lambda: ik.get_unique_solution(2),
            lambda: ik.sample_configs(2),
            lambda: ik.update_world(Scene()),
            lambda: ik.update_link_inertial("panda_link1", mass=1.0),
            lambda: ik.update_links_inertial({"panda_link1": {"mass": 1.0}}),
            lambda: ik.update_tool_pose_criteria({"panda_hand": ToolPoseCriteria.disabled()}),
            lambda: ik.update_tool_relative_transform_criteria(
                {"panda_hand": ToolRelativeTransformCriteria.rigid()}
            ),
            lambda: ik.update_tool_velocity_limit_criteria(
                {"panda_hand": ToolVelocityLimitCriteria.disabled()}
            ),
            lambda: ik.enable_tool_pose_tracking(),
            lambda: ik.disable_tool_pose_tracking(),
            lambda: ik.enable_joint_position_tracking(),
            lambda: ik.disable_joint_position_tracking(),
            lambda: ik.reset_shape(),
            lambda: ik.reset_cuda_graph(),
            lambda: ik.reset_seed(),
            lambda: ik.prepare_action_seeds(1, 2),
            lambda: ik.compute_kinematics(ik.default_joint_state),
            lambda: ik.get_active_js(ik.default_joint_state),
            lambda: ik.get_full_js(ik.default_joint_state),
            lambda: ik._native.solve_pose(
                ["panda_hand"],
                np.zeros((1, 1, 1, 1, 3), dtype=np.float32),
                np.tile(
                    np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    (1, 1, 1, 1, 1),
                ),
            ),
        ):
            with self.subTest(call=call):
                with self.assertRaises(RuntimeError):
                    call()
        for attribute in (
            "kinematics",
            "joint_names",
            "tool_frames",
            "default_joint_position",
            "default_joint_state",
            "action_dim",
            "device_cfg",
            "problem_batch_size",
            "optimizer",
            "solve_state",
        ):
            with self.subTest(attribute=attribute):
                with self.assertRaises(RuntimeError):
                    getattr(ik, attribute)
        with self.assertRaises(RuntimeError):
            ik._native.link_inertial("panda_link1")
        with self.assertRaises(RuntimeError):
            ik._native.reset_seed()

    def test_input_validation_and_unsupported_members(self) -> None:
        cfg = _cfg(num_seeds=4)
        ik = InverseKinematics(cfg)
        try:
            goal = _goal_from_joints(ik, ik.default_joint_position)
            bad_position = goal.position.copy()
            bad_position[0, 0, 0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                GoalToolPose(
                    tool_frames=list(goal.tool_frames),
                    position=bad_position,
                    quaternion=goal.quaternion,
                )
            mutated_goal = GoalToolPose(
                tool_frames=list(goal.tool_frames),
                position=goal.position.copy(),
                quaternion=goal.quaternion,
            )
            mutated_goal.position[0, 0, 0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                ik.solve_pose(mutated_goal)
            unknown_goal = GoalToolPose(
                tool_frames=["no_such_frame"],
                position=np.zeros((1, 1, 1, 1, 3), dtype=np.float32),
                quaternion=np.tile(
                    np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    (1, 1, 1, 1, 1),
                ),
            )
            with self.assertRaises(ValueError):
                ik.solve_pose(unknown_goal)
            with self.assertRaises(ValueError):
                ik.solve_pose("not a goal")
            with self.assertRaises(ValueError):
                ik.solve_pose(goal, current_state="not a state")
            bad_state = JointState.from_position(
                np.zeros((1, 7), dtype=np.float32), joint_names=ik.joint_names
            )
            bad_state.position[0, 0] = np.nan
            with self.assertRaises(ValueError):
                ik.solve_pose(goal, current_state=bad_state)
            wrong_state = JointState.from_position(
                np.zeros((1, 6), dtype=np.float32)
            )
            with self.assertRaises(ValueError):
                ik.solve_pose(goal, current_state=wrong_state)
            with self.assertRaises(ValueError):
                ik.solve_pose(goal, seed_config=np.zeros((1, 2), dtype=np.float32))
            with self.assertRaises(ValueError):
                ik.solve_pose(goal, seed_config=np.full((1, 1, 7), np.nan, dtype=np.float32))
            with self.assertRaises(NotImplementedError):
                ik.solve_pose(goal, tool_relative_transform_target=object())

            with self.assertRaises(ValueError):
                InverseKinematics(object())
            with self.assertRaises(NotImplementedError):
                InverseKinematics(cfg, scene_collision_checker=object())

            for attribute in (
                "optimizer",
                "metrics_rollout",
                "auxiliary_rollout",
                "transition_model",
                "scene_collision_checker",
                "goal_registry_manager",
                "solve_state",
                "seed_manager",
            ):
                with self.subTest(attribute=attribute):
                    with self.assertRaises(NotImplementedError):
                        getattr(ik, attribute)
            with self.assertRaises(NotImplementedError):
                ik.get_all_rollout_instances()
            with self.assertRaises(NotImplementedError):
                ik.get_all_rollout_instances(include_optimizer_rollouts=False)
            with self.assertRaises(NotImplementedError):
                ik.debug_dump("/tmp/ik_debug")
            with self.assertRaises(NotImplementedError):
                ik.prepare_trajectory_seeds(1, 2, ik.default_joint_state)
        finally:
            ik.destroy()

    def test_result_clone_and_copy_helpers(self) -> None:
        cfg = _cfg(num_seeds=4)
        ik = InverseKinematics(cfg)
        try:
            result = ik.solve_pose(
                _goal_from_joints(ik, ik.default_joint_position),
                current_state=ik.default_joint_state,
                return_seeds=2,
            )
            cloned = result.clone()
            self.assertIsInstance(cloned, IKSolverResult)
            self.assertIsNot(cloned.solution, result.solution)
            np.testing.assert_allclose(cloned.solution, result.solution)
            np.testing.assert_array_equal(cloned.success, result.success)
            self.assertIsNot(cloned.js_solution, result.js_solution)
            np.testing.assert_allclose(
                cloned.js_solution.position, result.js_solution.position
            )
            original_solution = result.solution.copy()
            cloned.solution[0, 0, 0] += 1.0
            np.testing.assert_allclose(result.solution, original_solution)
            original_full = result.js_solution.position.copy()
            cloned.js_solution.position[0, 0, 0] += 1.0
            np.testing.assert_allclose(result.js_solution.position, original_full)
        finally:
            ik.destroy()

        def make_result(
            success: List[List[bool]], errors: List[List[float]]
        ) -> IKSolverResult:
            success_array = np.asarray(success, dtype=bool)
            errors_array = np.asarray(errors, dtype=np.float32)
            batch, seeds = success_array.shape
            solution = np.zeros((batch, seeds, 2), dtype=np.float32)
            goalset = np.zeros((batch, seeds, 1), dtype=np.int64)
            return IKSolverResult(
                success=success_array,
                solution=solution,
                js_solution=JointState.from_position(
                    np.zeros((batch, seeds, 2), dtype=np.float32),
                    joint_names=["j1", "j2"],
                ),
                position_error=errors_array.copy(),
                rotation_error=errors_array.copy(),
                goalset_index=goalset,
                optimized_seeds=np.zeros((batch, seeds, 2), dtype=np.float32),
                seed_cost=errors_array.copy(),
                feasible=np.zeros((batch, seeds), dtype=bool),
                batch_size=batch,
                num_seeds=seeds,
            )

        destination = make_result([[False, False]], [[0.0, 0.0]])
        source = make_result([[False, True]], [[9.0, 4.0]])
        source.goalset_index[0, 1, 0] = 3
        source.feasible[0, 1] = True
        destination.copy_successful_solutions(source)
        np.testing.assert_array_equal(destination.success, [[False, True]])
        np.testing.assert_allclose(destination.position_error, [[0.0, 4.0]])
        np.testing.assert_allclose(destination.rotation_error, [[0.0, 4.0]])
        np.testing.assert_allclose(destination.seed_cost, [[0.0, 4.0]])
        self.assertEqual(int(destination.goalset_index[0, 1, 0]), 3)
        self.assertTrue(bool(destination.feasible[0, 1]))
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
        source_batch.solution[1, 1, :] = [7.0, 8.0]
        destination_batch.copy_at_batch_indices(source_batch, np.array([False, True]))
        np.testing.assert_array_equal(
            destination_batch.success, [[False, False], [False, True]]
        )
        np.testing.assert_allclose(
            destination_batch.position_error, [[0.0, 0.0], [3.0, 4.0]]
        )
        np.testing.assert_allclose(
            destination_batch.solution[1, 1], np.array([7.0, 8.0], dtype=np.float32)
        )
        with self.assertRaises(ValueError):
            destination_batch.copy_at_batch_indices(
                source_batch, np.array([[True, False], [False, True]])
            )
        with self.assertRaises(ValueError):
            destination_batch.copy_at_batch_indices(source_batch, "mask")

    def test_config_unsupported_field_probe_and_defaults(self) -> None:
        cfg = _cfg(num_seeds=4)
        self.assertEqual(cfg.core_cfg.random_seed, 123)
        self.assertFalse(cfg.store_debug)
        self.assertAlmostEqual(cfg.position_tolerance, 0.005)
        self.assertAlmostEqual(cfg.orientation_tolerance, 0.05)
        with self.assertRaises(NotImplementedError):
            _cfg(store_debug=True)
        with self.assertRaises(NotImplementedError):
            _cfg(robot="franka.yml", transition_model_config_instance_type=object)
        with self.assertRaises(NotImplementedError):
            _cfg(robot="franka.yml", cost_manager_config_instance_type=object)


if __name__ == "__main__":
    unittest.main()
