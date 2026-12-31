# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior, failure, and T1-surface tests for curobo_py.motion_retargeter."""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from curobo_py import motion_retargeter as retargeter_module
from curobo_py import types as types_module
from curobo_py.kinematics import Kinematics
from curobo_py.motion_retargeter import (
    GoalToolPose,
    MotionRetargeter,
    MotionRetargeterCfg,
    RetargetResult,
    SequenceGoalToolPose,
)
from curobo_py.types import JointState, Pose, ToolPoseCriteria

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[3]
CONTENT_ROOT = REPO_ROOT / "curobo" / "content"
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))

FRANKA_JOINTS = [f"panda_joint{index}" for index in range(1, 8)]
FRANKA_DEFAULTS = np.array(
    [0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8], dtype=np.float32
)


def _criteria(names: tuple[str, ...] = ("panda_hand",)) -> Dict[str, ToolPoseCriteria]:
    return {
        name: ToolPoseCriteria.track_pose(xyz=[1.0, 1.0, 1.0], rpy=[0.5, 0.5, 0.5])
        for name in names
    }


def _goal_pose(
    tool_frames: tuple[str, ...] = ("panda_hand",),
    batch: int = 1,
    horizon: int = 1,
    goalset: int = 1,
    z: float = 0.5,
) -> GoalToolPose:
    position = np.zeros(
        (batch, horizon, len(tool_frames), goalset, 3), dtype=np.float32
    )
    position[..., 2] = z
    quaternion = np.zeros(
        (batch, horizon, len(tool_frames), goalset, 4), dtype=np.float32
    )
    quaternion[..., 0] = 1.0
    return GoalToolPose(list(tool_frames), position, quaternion)


def _sequence_pose(
    tool_frames: tuple[str, ...] = ("panda_hand",),
    frames: int = 3,
    batch: int = 1,
    goalset: int = 1,
) -> SequenceGoalToolPose:
    position = np.zeros(
        (frames, batch, len(tool_frames), goalset, 3), dtype=np.float32
    )
    for frame in range(frames):
        position[frame, ..., 2] = 0.5 + 0.1 * frame
    quaternion = np.zeros(
        (frames, batch, len(tool_frames), goalset, 4), dtype=np.float32
    )
    quaternion[..., 0] = 1.0
    return SequenceGoalToolPose(list(tool_frames), position, quaternion)


def _literal_matches(value: Any, python_type: str) -> bool:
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


class T1SurfaceTests(_ContentTestCase):
    def test_module_all_and_exports_match_t1(self) -> None:
        module = SURFACE["modules"]["curobo.motion_retargeter"]
        self.assertEqual(list(retargeter_module.__all__), module["all"])
        self.assertIs(GoalToolPose, types_module.GoalToolPose)
        self.assertEqual(GoalToolPose.__name__, "GoalToolPose")
        for public_name in module["all"]:
            self.assertTrue(hasattr(retargeter_module, public_name), public_name)
            record = SURFACE["symbols"][f"curobo.motion_retargeter.{public_name}"]
            actual = getattr(retargeter_module, public_name)
            self.assertEqual(actual.__name__, record["class_name"], public_name)

    def test_symbols_match_t1_fields_constructors_and_members(self) -> None:
        for public_name in SURFACE["modules"]["curobo.motion_retargeter"]["all"]:
            with self.subTest(symbol=public_name):
                record = SURFACE["symbols"][
                    f"curobo.motion_retargeter.{public_name}"
                ]
                cls = getattr(retargeter_module, public_name)
                self.assertEqual(dataclasses.is_dataclass(cls), record["is_dataclass"])
                if record["is_dataclass"]:
                    fields = list(dataclasses.fields(cls))
                    expected_fields = record["dataclass"]["fields"]
                    self.assertEqual(
                        [field.name for field in fields],
                        [field["name"] for field in expected_fields],
                    )
                    for field, expected in zip(fields, expected_fields):
                        self.assertEqual(
                            bool(field.kw_only),
                            bool(expected.get("kw_only", False)),
                            field.name,
                        )
                        self.assertEqual(
                            bool(field.init), bool(expected.get("init", True)), field.name
                        )
                        default = expected.get("default")
                        if default and default.get("kind") == "literal":
                            self.assertEqual(
                                field.default, default["value"], field.name
                            )
                constructor = record.get("constructor")
                if constructor and constructor.get("source") == "explicit":
                    _assert_parameter_list(
                        self,
                        f"{public_name}.__init__",
                        cls.__init__,
                        constructor["parameters"],
                        constructor.get("implicit_parameter"),
                    )
                field_names = (
                    {field.name for field in dataclasses.fields(cls)}
                    if record["is_dataclass"]
                    else set()
                )
                for member_name, member in record["members"].items():
                    kind = member["kind"]
                    label = f"{public_name}.{member_name}"
                    if kind == "attribute":
                        self.assertIn(member_name, field_names, label)
                        continue
                    raw = inspect.getattr_static(cls, member_name)
                    if kind == "property":
                        self.assertIsInstance(raw, property, label)
                        _assert_parameter_list(
                            self,
                            label,
                            raw.fget,
                            member["parameters"],
                            member.get("implicit_parameter"),
                        )
                    elif kind == "classmethod":
                        self.assertIsInstance(raw, classmethod, label)
                        _assert_parameter_list(
                            self,
                            label,
                            raw.__func__,
                            member["parameters"],
                            member.get("implicit_parameter"),
                        )
                    elif kind == "staticmethod":
                        self.assertIsInstance(raw, staticmethod, label)
                        _assert_parameter_list(
                            self,
                            label,
                            raw.__func__,
                            member["parameters"],
                            member.get("implicit_parameter"),
                        )
                    else:
                        self.assertTrue(inspect.isfunction(raw), label)
                        _assert_parameter_list(
                            self,
                            label,
                            raw,
                            member["parameters"],
                            member.get("implicit_parameter"),
                        )


class MotionRetargeterBehaviorTests(_ContentTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.cfg = MotionRetargeterCfg.create(
            robot="franka.yml", tool_pose_criteria=_criteria()
        )
        cls.retargeter = MotionRetargeter(cls.cfg)

    def tearDown(self) -> None:
        self.retargeter.reset()

    def test_metadata_properties_and_native_config(self) -> None:
        retargeter = self.retargeter
        self.assertIs(retargeter.config, self.cfg)
        self.assertEqual(retargeter.joint_names, FRANKA_JOINTS)
        self.assertEqual(retargeter.action_dim, 7)
        self.assertEqual(retargeter.num_dof, 7)
        self.assertEqual(retargeter.tool_frames, ["panda_hand"])
        self.assertIsInstance(retargeter.kinematics, Kinematics)
        self.assertEqual(retargeter.kinematics.joint_names, retargeter.joint_names)
        default_state = retargeter.default_joint_state
        self.assertIsInstance(default_state, JointState)
        self.assertEqual(default_state.joint_names, retargeter.joint_names)
        self.assertEqual(tuple(default_state.position.shape), (7,))
        np.testing.assert_allclose(default_state.position, FRANKA_DEFAULTS)
        self.assertTrue(bool(np.isfinite(default_state.position).all()))

        native_config = retargeter._native.config()
        self.assertEqual(native_config["mode"], "axis_mapping")
        self.assertEqual(retargeter._native.mode(), "axis_mapping")
        self.assertEqual(native_config["num_envs"], 1)
        self.assertEqual(native_config["mapping_count"], 0)
        self.assertEqual(native_config["joint_names"], FRANKA_JOINTS)
        np.testing.assert_allclose(
            native_config["default_positions"], FRANKA_DEFAULTS
        )
        self.assertAlmostEqual(float(native_config["position_tolerance"]), 0.005)
        self.assertAlmostEqual(float(native_config["orientation_tolerance"]), 0.05)

    def test_solve_frame_simple_target_and_reuse(self) -> None:
        retargeter = self.retargeter
        native_before = retargeter._native
        goal = _goal_pose()
        result = retargeter.solve_frame(goal)
        self.assertIsInstance(result, RetargetResult)
        self.assertIsNone(result.trajectory)
        self.assertIsInstance(result.joint_state, JointState)
        self.assertEqual(result.joint_state.joint_names, retargeter.joint_names)
        self.assertEqual(tuple(result.joint_state.position.shape), (1, 7))
        self.assertEqual(result.joint_state.position.dtype, np.float32)
        self.assertTrue(bool(np.isfinite(result.joint_state.position).all()))
        np.testing.assert_allclose(
            result.joint_state.position[0], FRANKA_DEFAULTS
        )
        self.assertIs(retargeter._native, native_before)
        repeated = retargeter.solve_frame(goal)
        np.testing.assert_allclose(
            repeated.joint_state.position, result.joint_state.position
        )
        self.assertIs(retargeter._native, native_before)
        self.assertIsNotNone(retargeter._prev_solution)

    def test_solve_frame_multiple_envs(self) -> None:
        cfg = MotionRetargeterCfg.create(
            robot="franka.yml", tool_pose_criteria=_criteria(), num_envs=2
        )
        retargeter = MotionRetargeter(cfg)
        result = retargeter.solve_frame(_goal_pose(batch=2))
        self.assertEqual(tuple(result.joint_state.position.shape), (2, 7))
        self.assertTrue(bool(np.isfinite(result.joint_state.position).all()))
        for env in range(2):
            np.testing.assert_allclose(
                result.joint_state.position[env], FRANKA_DEFAULTS
            )
        self.assertEqual(retargeter._native.config()["num_envs"], 2)

    def test_tool_frame_order_alignment(self) -> None:
        criteria = _criteria(("left_tool", "right_tool"))
        cfg = MotionRetargeterCfg(
            robot="franka.yml", tool_pose_criteria=criteria, num_envs=2
        )
        retargeter = MotionRetargeter(cfg)
        self.assertEqual(retargeter.tool_frames, ["left_tool", "right_tool"])
        goal = _goal_pose(tool_frames=("right_tool", "left_tool"), batch=2)
        result = retargeter.solve_frame(goal)
        self.assertEqual(tuple(result.joint_state.position.shape), (2, 7))
        self.assertTrue(bool(np.isfinite(result.joint_state.position).all()))

    def test_solve_sequence_and_reset(self) -> None:
        retargeter = self.retargeter
        sequence = _sequence_pose(frames=4)
        result = retargeter.solve_sequence(sequence)
        self.assertIsInstance(result, RetargetResult)
        self.assertIsNone(result.trajectory)
        self.assertIsInstance(result.joint_state, JointState)
        self.assertEqual(result.joint_state.joint_names, retargeter.joint_names)
        self.assertEqual(tuple(result.joint_state.position.shape), (1, 4, 7))
        self.assertEqual(result.joint_state.position.dtype, np.float32)
        self.assertTrue(bool(np.isfinite(result.joint_state.position).all()))
        for frame in range(4):
            np.testing.assert_allclose(
                result.joint_state.position[0, frame], FRANKA_DEFAULTS
            )
        self.assertIsNotNone(retargeter._prev_solution)
        retargeter.reset()
        self.assertIsNone(retargeter._prev_solution)
        frame_result = retargeter.solve_frame(_goal_pose())
        np.testing.assert_allclose(
            frame_result.joint_state.position,
            result.joint_state.position[:, 0, :],
        )
        second = retargeter.solve_sequence(sequence)
        np.testing.assert_allclose(
            second.joint_state.position, result.joint_state.position
        )
        self.assertIsNotNone(retargeter._prev_solution)

    def test_solve_sequence_state_reset_between_calls(self) -> None:
        retargeter = self.retargeter
        first = retargeter.solve_sequence(_sequence_pose(frames=2))
        retargeter.solve_frame(_goal_pose(z=0.9))
        second = retargeter.solve_sequence(_sequence_pose(frames=2))
        np.testing.assert_allclose(
            first.joint_state.position, second.joint_state.position
        )

    def test_frame_names_and_input_validation_failures(self) -> None:
        retargeter = self.retargeter
        with self.assertRaises(ValueError):
            retargeter.solve_frame(
                _goal_pose(tool_frames=("panda_other",))
            )
        with self.assertRaises(ValueError):
            retargeter.solve_sequence(
                _sequence_pose(tool_frames=("panda_other",))
            )
        with self.assertRaises(ValueError):
            retargeter.solve_frame(_goal_pose(batch=2))
        with self.assertRaises(ValueError):
            retargeter.solve_sequence(_sequence_pose(batch=2))
        with self.assertRaises(ValueError):
            retargeter.solve_frame(_goal_pose(horizon=2))
        with self.assertRaises(ValueError):
            retargeter.solve_frame("not a goal")
        with self.assertRaises(ValueError):
            retargeter.solve_sequence("not a sequence")
        with self.assertRaises(ValueError):
            GoalToolPose(
                ["panda_hand"],
                np.full((1, 1, 1, 1, 3), np.nan, dtype=np.float32),
                np.zeros((1, 1, 1, 1, 4), dtype=np.float32),
            )
        with self.assertRaises(ValueError):
            SequenceGoalToolPose(
                ["panda_hand"],
                np.full((1, 1, 1, 1, 3), np.inf, dtype=np.float32),
                np.zeros((1, 1, 1, 1, 4), dtype=np.float32),
            )

    def test_unsupported_modes_raise_not_implemented(self) -> None:
        with self.assertRaises(NotImplementedError) as caught:
            MotionRetargeterCfg.create(
                robot="franka.yml",
                tool_pose_criteria=_criteria(),
                use_mpc=True,
            )
        message = str(caught.exception)
        self.assertIn("[RUST_BLOCKED_ALGORITHM]", message)
        self.assertIn("MPC", message)

        mutated = MotionRetargeterCfg(
            robot="franka.yml", tool_pose_criteria=_criteria()
        )
        mutated.use_mpc = True
        try:
            with self.assertRaises(NotImplementedError) as caught:
                MotionRetargeter(mutated)
        finally:
            mutated.use_mpc = False
        message = str(caught.exception)
        self.assertIn("[RUST_BLOCKED_ALGORITHM]", message)
        self.assertIn("MPC", message)

        scene_cfg = MotionRetargeterCfg(
            robot="franka.yml",
            tool_pose_criteria=_criteria(),
            scene_model="collision_table.yml",
        )
        with self.assertRaises(NotImplementedError) as caught:
            MotionRetargeter(scene_cfg)
        message = str(caught.exception)
        self.assertIn("[RUST_BLOCKED_ALGORITHM]", message)
        self.assertIn("scene", message)

        with self.assertRaises(ValueError):
            MotionRetargeter(object())  # type: ignore[arg-type]

    def test_goal_tool_pose_members(self) -> None:
        pose = Pose(
            position=np.array([[0.5, 0.0, 0.5]], dtype=np.float32),
            quaternion=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        )
        goal = GoalToolPose.from_poses({"panda_hand": pose})
        self.assertEqual(goal.tool_frames, ["panda_hand"])
        self.assertEqual(goal.batch_size, 1)
        self.assertEqual(goal.horizon, 1)
        self.assertEqual(goal.num_links, 1)
        self.assertEqual(goal.num_goalset, 1)
        self.assertEqual(tuple(goal.shape), (1, 1, 1, 1, 3))
        self.assertEqual(goal.ndim, 5)
        self.assertEqual(goal.device, "cpu")
        self.assertEqual(len(goal), 1)
        link_pose = goal.get_link_pose("panda_hand")
        self.assertIsInstance(link_pose, Pose)
        np.testing.assert_allclose(
            np.asarray(link_pose.position).reshape(-1, 3),
            [[0.5, 0.0, 0.5]],
        )
        poses = goal.to_dict()
        self.assertEqual(list(poses), ["panda_hand"])
        copied = GoalToolPose(
            ["panda_hand"],
            np.zeros((1, 1, 1, 1, 3), dtype=np.float32),
            np.ones((1, 1, 1, 1, 4), dtype=np.float32),
        )
        copied.copy_(goal)
        np.testing.assert_allclose(copied.position, goal.position)
        np.testing.assert_allclose(copied.quaternion, goal.quaternion)
        self.assertEqual(copied.tool_frames, goal.tool_frames)
        with self.assertRaises(NotImplementedError):
            goal.requires_grad_(True)
        cloned = goal.clone()
        np.testing.assert_allclose(cloned.position, goal.position)
        np.testing.assert_allclose(cloned.quaternion, goal.quaternion)
        cloned.position[...] = 9.0
        self.assertNotEqual(float(goal.position[0, 0, 0, 0, 0]), 9.0)
        detached = goal.detach()
        np.testing.assert_allclose(detached.position, goal.position)
        indexed = goal[0]
        self.assertIsInstance(indexed, GoalToolPose)
        self.assertEqual(tuple(indexed.position.shape), (1, 1, 1, 1, 3))
        named = goal["panda_hand"]
        self.assertIsInstance(named, Pose)
        sliced = goal[0:1]
        self.assertIsInstance(sliced, GoalToolPose)

        two_links = GoalToolPose(
            ["left", "right"],
            np.zeros((1, 1, 2, 1, 3), dtype=np.float32),
            np.tile(
                np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                (1, 1, 2, 1, 1),
            ),
        )
        two_links.position[0, 0, 1, 0, 0] = 0.7
        reordered = two_links.reorder_links(["right", "left"])
        self.assertEqual(reordered.tool_frames, ["right", "left"])
        self.assertAlmostEqual(
            float(reordered.position[0, 0, 0, 0, 0]), 0.7
        )

    def test_sequence_goal_tool_pose_members_and_validation(self) -> None:
        sequence = _sequence_pose(frames=3)
        self.assertEqual(sequence.tool_frames, ["panda_hand"])
        self.assertEqual(sequence.num_frames, 3)
        self.assertEqual(sequence.num_envs, 1)
        self.assertEqual(sequence.num_links, 1)
        self.assertEqual(sequence.num_goalset, 1)
        self.assertEqual(sequence.device, "cpu")
        frame = sequence.get_frame(1)
        self.assertIsInstance(frame, GoalToolPose)
        self.assertEqual(tuple(frame.position.shape), (1, 1, 1, 1, 3))
        self.assertAlmostEqual(
            float(frame.position[0, 0, 0, 0, 2]), 0.6
        )
        cloned = sequence.clone()
        cloned.position[0, 0, 0, 0, 2] = 9.0
        self.assertNotEqual(float(sequence.position[0, 0, 0, 0, 2]), 9.0)
        cloned.tool_frames.append("other")
        self.assertEqual(sequence.tool_frames, ["panda_hand"])
        for bad_index in (-1, 3, True, 1.0):
            with self.subTest(bad_index=bad_index):
                with self.assertRaises(ValueError):
                    sequence.get_frame(bad_index)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SequenceGoalToolPose(
                ["panda_hand"],
                np.zeros((3, 1, 1, 3), dtype=np.float32),
                np.zeros((3, 1, 1, 1, 4), dtype=np.float32),
            )
        with self.assertRaises(ValueError):
            SequenceGoalToolPose(
                ["panda_hand"],
                np.zeros((3, 1, 1, 1, 3), dtype=np.float32),
                np.zeros((3, 1, 1, 1, 3), dtype=np.float32),
            )
        with self.assertRaises(ValueError):
            SequenceGoalToolPose(
                ["panda_hand", "other"],
                np.zeros((3, 1, 1, 1, 3), dtype=np.float32),
                np.zeros((3, 1, 1, 1, 4), dtype=np.float32),
            )
        with self.assertRaises(ValueError):
            SequenceGoalToolPose(
                ["panda_hand"],
                np.zeros((3, 2, 1, 1, 3), dtype=np.float32),
                np.zeros((3, 1, 1, 1, 4), dtype=np.float32),
            )
        with self.assertRaises(ValueError):
            SequenceGoalToolPose(
                ["panda_hand", "panda_hand"],
                np.zeros((3, 1, 2, 1, 3), dtype=np.float32),
                np.zeros((3, 1, 2, 1, 4), dtype=np.float32),
            )
        with self.assertRaises(ValueError):
            SequenceGoalToolPose(
                [""],
                np.zeros((3, 1, 1, 1, 3), dtype=np.float32),
                np.zeros((3, 1, 1, 1, 4), dtype=np.float32),
            )

    def test_retarget_result_dataclass(self) -> None:
        state = self.retargeter.default_joint_state
        result = RetargetResult(joint_state=state)
        self.assertIs(result.joint_state, state)
        self.assertIsNone(result.trajectory)
        explicit = RetargetResult(joint_state=state, trajectory=state)
        self.assertIs(explicit.trajectory, state)
        self.assertEqual(
            [field.name for field in dataclasses.fields(RetargetResult)],
            ["joint_state", "trajectory"],
        )


if __name__ == "__main__":
    unittest.main()
