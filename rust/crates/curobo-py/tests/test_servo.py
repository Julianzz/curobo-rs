# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1-surface tests for curobo_py.servo.JointTargetServo."""

from __future__ import annotations

import dataclasses
import inspect
import json
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import numpy as np

from curobo_py import _native
from curobo_py.servo import JointTargetServo
from curobo_py.types import JointState

TESTS_DIR = Path(__file__).resolve().parent
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))
NAMES = ["joint_a", "joint_b", "joint_c"]
POSITION = np.array(
    [[-1.0, -0.5, -2.0], [1.0, 0.5, 2.0]], dtype=np.float32
)
VELOCITY = np.array(
    [[-1.0, -0.8, -0.5], [1.0, 0.8, 0.5]], dtype=np.float32
)
ACCELERATION = np.array(
    [[-2.0, -1.5, -1.0], [2.0, 1.5, 1.0]], dtype=np.float32
)
JERK = np.array(
    [[-1000.0, -1000.0, -1000.0], [1000.0, 1000.0, 1000.0]], dtype=np.float32
)


def _limits(
    names: List[str] = NAMES,
    position: np.ndarray = POSITION,
    velocity: np.ndarray = VELOCITY,
    acceleration: np.ndarray = ACCELERATION,
    jerk: np.ndarray = JERK,
) -> SimpleNamespace:
    return SimpleNamespace(
        joint_names=list(names),
        position=position,
        velocity=velocity,
        acceleration=acceleration,
        jerk=jerk,
    )


def _state(position: Any, velocity: Any = "zeros", names: List[str] = NAMES) -> JointState:
    position_array = np.array(position, dtype=np.float32, copy=True)
    if isinstance(velocity, str) and velocity == "zeros":
        velocity_array = np.zeros_like(position_array)
    elif velocity is None:
        velocity_array = None
    else:
        velocity_array = np.array(velocity, dtype=np.float32, copy=True)
    return JointState(
        position=position_array,
        velocity=velocity_array,
        joint_names=list(names),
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


class TestT1Surface(unittest.TestCase):
    def test_module_and_class_surface_match_t1(self) -> None:
        module_name = "curobo.servo"
        surface_module = SURFACE["modules"][module_name]
        self.assertEqual(list(sys.modules["curobo_py.servo"].__all__), surface_module["all"])
        record = SURFACE["symbols"][f"{module_name}.JointTargetServo"]
        self.assertEqual(record["kind"], "class")
        self.assertFalse(dataclasses.is_dataclass(JointTargetServo))
        self.assertFalse(record.get("is_enum"))

        signature = inspect.signature(JointTargetServo)
        expected_params = record["constructor"]["parameters"]
        actual_params = list(signature.parameters.values())
        self.assertEqual(
            [param.name for param in actual_params],
            [param["name"] for param in expected_params],
        )
        for expected, actual in zip(expected_params, actual_params):
            self.assertEqual(actual.kind.name, expected["kind"], expected["name"])
            if not expected["has_default"]:
                self.assertIs(actual.default, inspect.Parameter.empty, expected["name"])
                continue
            default_desc = expected["default"]
            self.assertEqual(default_desc["kind"], "literal", expected["name"])
            self.assertTrue(
                _literal_matches(actual.default, default_desc["python_type"]),
                expected["name"],
            )
            self.assertEqual(actual.default, default_desc["value"], expected["name"])

        sample = JointTargetServo(_limits())
        members = record["members"]
        self.assertEqual(len(members), 21)
        for member_name, member in members.items():
            kind = member["kind"]
            if kind == "attribute":
                self.assertTrue(
                    hasattr(sample, member_name),
                    f"instance attribute {member_name} missing",
                )
                with self.assertRaises(AttributeError):
                    inspect.getattr_static(JointTargetServo, member_name)
                continue
            raw = inspect.getattr_static(JointTargetServo, member_name)
            if kind == "property":
                self.assertIsInstance(raw, property, member_name)
                self.assertEqual(raw.fset is not None, bool(member.get("has_setter")))
                getter_params = list(inspect.signature(raw.fget).parameters.values())[1:]
                self.assertEqual(
                    [param.name for param in getter_params],
                    [param["name"] for param in member["parameters"]],
                    member_name,
                )
                continue
            self.assertEqual(kind, "method", member_name)
            self.assertTrue(inspect.isfunction(raw), member_name)
            method_params = list(inspect.signature(raw).parameters.values())
            implicit = member.get("implicit_parameter")
            if implicit:
                self.assertEqual(method_params[0].name, implicit, member_name)
                method_params = method_params[1:]
            expected_members = member["parameters"]
            self.assertEqual(
                [param.name for param in method_params],
                [param["name"] for param in expected_members],
                member_name,
            )
            self.assertEqual(
                [param.kind.name for param in method_params],
                [param["kind"] for param in expected_members],
                member_name,
            )
            self.assertTrue(
                all(param.default is inspect.Parameter.empty for param in method_params),
                member_name,
            )
        self.assertIsNotNone(sample)

    def test_module_defines_public_class(self) -> None:
        import curobo_py.servo as servo_module

        self.assertEqual(servo_module.__all__, ["JointTargetServo"])
        self.assertIs(servo_module.JointTargetServo, JointTargetServo)


class TestJointTargetServo(unittest.TestCase):
    def test_limits_and_defaults_are_exposed(self) -> None:
        servo = JointTargetServo(_limits())
        self.assertEqual(tuple(servo.joint_names), tuple(NAMES))
        self.assertEqual(servo.dof, 3)
        self.assertEqual(servo.servo_dt_s, 0.02)
        self.assertEqual(servo.kp, 8.0)
        self.assertEqual(servo.kd, 0.1)
        np.testing.assert_array_equal(servo.q_min, POSITION[0])
        np.testing.assert_array_equal(servo.q_max, POSITION[1])
        np.testing.assert_array_equal(servo.qd_max, np.array([1.0, 0.8, 0.5], dtype=np.float32))
        np.testing.assert_array_equal(servo.qdd_max, np.array([2.0, 1.5, 1.0], dtype=np.float32))
        np.testing.assert_array_equal(servo.jerk_max, np.array([1000.0, 1000.0, 1000.0], dtype=np.float32))
        self.assertIsNone(servo.q_cmd)
        self.assertIsNone(servo.qd_cmd)
        self.assertIsNone(servo.qdd_cmd)
        self.assertIsNone(servo.jerk_cmd)
        self.assertIsNone(servo.q_target)
        self.assertIsNone(servo.qd_target)

        asymmetric = _limits(
            names=["j0", "j1"],
            position=np.array([[-2.0, -0.3], [1.0, 0.9]], dtype=np.float32),
            velocity=np.array([[-1.0, 0.2], [0.5, 0.8]], dtype=np.float32),
            acceleration=np.array([[-3.0, 0.4], [1.5, 9.0]], dtype=np.float32),
            jerk=np.array([[-7.0, 0.1], [2.0, 3.0]], dtype=np.float32),
        )
        other = JointTargetServo(asymmetric, servo_dt_s=0.05, kp=4.0, kd=0.2)
        self.assertEqual(other.servo_dt_s, 0.05)
        self.assertEqual(other.kp, 4.0)
        self.assertEqual(other.kd, 0.2)
        np.testing.assert_array_equal(other.qd_max, np.array([0.5, 0.2], dtype=np.float32))
        np.testing.assert_array_equal(other.qdd_max, np.array([1.5, 0.4], dtype=np.float32))
        np.testing.assert_array_equal(other.jerk_max, np.array([2.0, 0.1], dtype=np.float32))

    def test_uninitialized_reads_raise_value_error(self) -> None:
        servo = JointTargetServo(_limits())
        with self.assertRaises(ValueError):
            _ = servo.batch_size
        with self.assertRaises(ValueError):
            servo.command_state()

    def test_reset_set_target_step_ramps_monotonically_within_limits(self) -> None:
        servo = JointTargetServo(_limits(), servo_dt_s=0.02, kp=2.0, kd=0.0)
        start_position = np.array([[0.0, 0.0, 0.2]], dtype=np.float32)
        servo.reset(_state(start_position))
        self.assertEqual(servo.batch_size, 1)
        command = servo.command_state()
        np.testing.assert_array_equal(command.position, start_position)
        np.testing.assert_array_equal(command.velocity, np.zeros((1, 3), np.float32))
        np.testing.assert_array_equal(command.acceleration, np.zeros((1, 3), np.float32))
        np.testing.assert_array_equal(command.jerk, np.zeros((1, 3), np.float32))
        self.assertEqual(command.joint_names, NAMES)

        target_position = np.array([[0.5, -0.25, -0.4]], dtype=np.float32)
        servo.set_target(_state(target_position, velocity=None))
        np.testing.assert_array_equal(servo.q_target, target_position)
        np.testing.assert_array_equal(servo.qd_target, np.zeros((1, 3), np.float32))

        measured_position = start_position.copy()
        measured_velocity = np.zeros_like(start_position)
        previous = start_position.copy()
        for _ in range(200):
            command = servo.step(_state(measured_position, measured_velocity))
            position = command.position
            velocity = command.velocity
            acceleration = command.acceleration
            jerk = command.jerk
            for array in (position, velocity, acceleration, jerk):
                self.assertEqual(array.shape, (1, 3))
                self.assertEqual(array.dtype, np.float32)
                self.assertTrue(np.isfinite(array).all())
            self.assertTrue(np.all(position >= servo.q_min - np.float32(1e-5)))
            self.assertTrue(np.all(position <= servo.q_max + np.float32(1e-5)))
            self.assertTrue(
                np.all(np.abs(velocity) <= servo.qd_max + np.float32(1e-5))
            )
            self.assertTrue(
                np.all(np.abs(acceleration) <= servo.qdd_max + np.float32(1e-4))
            )
            self.assertTrue(
                np.all(np.abs(jerk) <= servo.jerk_max + np.float32(1e-3))
            )
            self.assertTrue(
                np.all(
                    np.abs(target_position - position)
                    <= np.abs(target_position - previous) + np.float32(1e-4)
                )
            )
            self.assertEqual(servo.last_events, [])
            np.testing.assert_array_equal(servo.q_cmd, position)
            np.testing.assert_array_equal(servo.qd_cmd, velocity)
            np.testing.assert_array_equal(servo.qdd_cmd, acceleration)
            np.testing.assert_array_equal(servo.jerk_cmd, jerk)
            measured_position = position.copy()
            measured_velocity = velocity.copy()
            previous = position.copy()
        self.assertTrue(
            np.all(np.abs(target_position - previous) <= np.float32(0.01)),
            f"command did not approach target: {previous}",
        )
        command = servo.command_state()
        np.testing.assert_array_equal(command.position, previous)

    def test_command_state_returns_copies(self) -> None:
        servo = JointTargetServo(_limits())
        start = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        servo.reset(_state(start))
        first = servo.command_state()
        first.position[0, 0] = np.float32(9.0)
        second = servo.command_state()
        np.testing.assert_array_equal(second.position, start)

    def test_batch_size_and_independent_rows(self) -> None:
        servo = JointTargetServo(_limits(), servo_dt_s=0.02, kp=2.0, kd=0.0)
        start = np.array([[0.0, 0.0, 0.0], [0.1, -0.1, 0.2]], dtype=np.float32)
        target = np.array([[0.3, 0.2, -0.2], [-0.2, 0.3, 0.1]], dtype=np.float32)
        servo.reset(_state(start))
        self.assertEqual(servo.batch_size, 2)
        servo.set_target(_state(target, velocity=None))
        measured_position = start.copy()
        measured_velocity = np.zeros_like(start)
        command = servo.step(_state(measured_position, measured_velocity))
        self.assertEqual(command.position.shape, (2, 3))
        self.assertGreater(command.position[0, 0], start[0, 0])
        self.assertLess(command.position[1, 0], start[1, 0])
        for _ in range(200):
            measured_position = command.position.copy()
            measured_velocity = command.velocity.copy()
            command = servo.step(_state(measured_position, measured_velocity))
            self.assertTrue(
                np.all(np.abs(command.velocity) <= servo.qd_max + np.float32(1e-5))
            )
            self.assertTrue(
                np.all(
                    np.abs(command.acceleration) <= servo.qdd_max + np.float32(1e-4)
                )
            )
            self.assertTrue(
                np.all(np.abs(command.jerk) <= servo.jerk_max + np.float32(1e-3))
            )
        self.assertTrue(np.all(np.abs(target - command.position) <= np.float32(0.01)))
        self.assertEqual(servo.command_state().position.shape, (2, 3))

    def test_reset_clears_previous_target_and_state(self) -> None:
        servo = JointTargetServo(_limits(), servo_dt_s=0.05, kp=8.0, kd=0.1)
        start = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        servo.reset(_state(start, velocity=None))
        servo.set_target(_state(np.array([[0.5, 0.5, 0.5]], dtype=np.float32), velocity=None))
        first = servo.step(_state(start))
        self.assertGreater(first.position[0, 0], 0.0)

        reset_position = np.array([[0.2, -0.1, 0.05]], dtype=np.float32)
        reset_velocity = np.array([[0.01, 0.02, -0.03]], dtype=np.float32)
        servo.reset(_state(reset_position, velocity=None))
        command = servo.command_state()
        np.testing.assert_array_equal(command.position, reset_position)
        np.testing.assert_array_equal(command.velocity, np.zeros((1, 3), np.float32))
        np.testing.assert_array_equal(servo.q_target, reset_position)
        np.testing.assert_array_equal(servo.qd_target, np.zeros((1, 3), np.float32))
        held = servo.step(_state(reset_position))
        np.testing.assert_allclose(held.position, reset_position, atol=1e-6, rtol=0)
        self.assertEqual(servo.last_events, [])

        servo.reset(_state(reset_position, reset_velocity))
        command = servo.command_state()
        np.testing.assert_array_equal(command.velocity, reset_velocity)
        np.testing.assert_array_equal(servo.qd_target, reset_velocity)

        batch_servo = JointTargetServo(_limits())
        two_rows = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=np.float32)
        batch_servo.reset(_state(two_rows, velocity=None))
        self.assertEqual(batch_servo.batch_size, 2)
        batch_servo.reset(_state(np.array([[0.1, 0.0, 0.0]], dtype=np.float32), None))
        self.assertEqual(batch_servo.batch_size, 1)
        np.testing.assert_array_equal(
            batch_servo.command_state().position,
            np.array([[0.1, 0.0, 0.0]], dtype=np.float32),
        )

    def test_target_velocity_is_applied(self) -> None:
        servo = JointTargetServo(_limits(), servo_dt_s=0.02, kp=8.0, kd=0.1)
        home = np.zeros((1, 3), dtype=np.float32)
        measured = _state(home)
        servo.reset(_state(home, velocity=None))
        servo.set_target(_state(home, velocity=np.array([[0.2, 0.0, 0.0]], np.float32)))
        command = servo.step(measured)
        self.assertGreater(command.velocity[0, 0], 0.0)
        self.assertGreater(command.position[0, 0], 0.0)

        position_only = JointTargetServo(_limits(), servo_dt_s=0.02, kp=8.0, kd=0.1)
        position_only.reset(_state(home, velocity=None))
        position_only.set_target(_state(home, velocity=None))
        held = position_only.step(measured)
        np.testing.assert_allclose(held.position, home, atol=1e-7, rtol=0)
        np.testing.assert_allclose(held.velocity, home, atol=1e-7, rtol=0)

    def test_acceleration_and_jerk_limits_are_enforced(self) -> None:
        limits = _limits(
            names=["joint"],
            position=np.array([[-10.0], [10.0]], dtype=np.float32),
            velocity=np.array([[-10.0], [10.0]], dtype=np.float32),
            acceleration=np.array([[-2.0], [2.0]], dtype=np.float32),
            jerk=np.array([[-100.0], [100.0]], dtype=np.float32),
        )
        servo = JointTargetServo(limits, servo_dt_s=0.02, kp=8.0, kd=0.0)
        home = np.zeros((1, 1), dtype=np.float32)
        servo.reset(
            JointState(position=home, velocity=home.copy(), joint_names=["joint"])
        )
        servo.set_target(
            JointState(
                position=np.array([[0.5]], dtype=np.float32),
                velocity=None,
                joint_names=["joint"],
            )
        )
        measured = JointState(
            position=home, velocity=home.copy(), joint_names=["joint"]
        )
        command = servo.step(measured)
        np.testing.assert_allclose(command.acceleration, [[2.0]], atol=1e-5, rtol=0)
        np.testing.assert_allclose(command.jerk, [[100.0]], atol=1e-3, rtol=0)
        np.testing.assert_allclose(command.velocity, [[0.04]], atol=1e-6, rtol=0)
        measured_position = command.position.copy()
        measured_velocity = command.velocity.copy()
        for _ in range(20):
            command = servo.step(
                JointState(
                    position=measured_position,
                    velocity=measured_velocity,
                    joint_names=["joint"],
                )
            )
            self.assertTrue(
                np.all(np.abs(command.velocity) <= servo.qd_max + np.float32(1e-5))
            )
            self.assertTrue(
                np.all(
                    np.abs(command.acceleration) <= servo.qdd_max + np.float32(1e-4)
                )
            )
            self.assertTrue(
                np.all(np.abs(command.jerk) <= servo.jerk_max + np.float32(1e-3))
            )
            measured_position = command.position.copy()
            measured_velocity = command.velocity.copy()

    def test_position_clamp_events_are_reported(self) -> None:
        single_names = ["joint"]
        single_position = np.array([[-1.0], [1.0]], dtype=np.float32)
        big = np.array([[-1000.0], [1000.0]], dtype=np.float32)
        limits = _limits(
            names=single_names,
            position=single_position,
            velocity=big,
            acceleration=big,
            jerk=big,
        )
        servo = JointTargetServo(limits, servo_dt_s=1.0, kp=1.0, kd=0.0)
        home = np.zeros((1, 1), dtype=np.float32)
        servo.reset(JointState(position=home, velocity=home.copy(), joint_names=single_names))
        servo.set_target(
            JointState(
                position=np.array([[5.0]], dtype=np.float32),
                velocity=None,
                joint_names=single_names,
            )
        )
        measured = JointState(position=home, velocity=home.copy(), joint_names=single_names)
        command = servo.step(measured)
        np.testing.assert_allclose(command.position, [[1.0]], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(command.velocity, np.zeros((1, 1), np.float32))
        self.assertEqual(len(servo.last_events), 1)
        event = servo.last_events[0]
        self.assertEqual(event.kind, "position_clamped")
        self.assertEqual(event.batch, 0)
        self.assertEqual(event.joint, 0)
        self.assertAlmostEqual(event.requested, 5.0, places=5)
        self.assertAlmostEqual(event.applied, 1.0, places=5)

        initial = JointTargetServo(limits, servo_dt_s=1.0, kp=1.0, kd=0.0)
        initial.set_target(
            JointState(
                position=np.array([[0.0]], dtype=np.float32),
                velocity=None,
                joint_names=single_names,
            )
        )
        clamped = initial.step(
            JointState(
                position=np.array([[3.0]], dtype=np.float32),
                velocity=np.zeros((1, 1), dtype=np.float32),
                joint_names=single_names,
            )
        )
        self.assertEqual(initial.batch_size, 1)
        self.assertGreaterEqual(len(initial.last_events), 1)
        event = initial.last_events[0]
        self.assertAlmostEqual(event.requested, 3.0, places=5)
        self.assertAlmostEqual(event.applied, 1.0, places=5)
        np.testing.assert_allclose(clamped.position, [[-1.0]], atol=1e-5, rtol=0)

        batched = JointTargetServo(limits, servo_dt_s=1.0, kp=1.0, kd=0.0)
        two_home = np.zeros((2, 1), dtype=np.float32)
        batched.reset(
            JointState(
                position=two_home,
                velocity=two_home.copy(),
                joint_names=single_names,
            )
        )
        batched.set_target(
            JointState(
                position=np.array([[5.0], [-5.0]], dtype=np.float32),
                velocity=None,
                joint_names=single_names,
            )
        )
        batched_command = batched.step(
            JointState(
                position=two_home,
                velocity=two_home.copy(),
                joint_names=single_names,
            )
        )
        np.testing.assert_allclose(
            batched_command.position, [[1.0], [-1.0]], atol=1e-6, rtol=0
        )
        self.assertEqual(len(batched.last_events), 2)
        self.assertEqual([event.batch for event in batched.last_events], [0, 1])
        self.assertAlmostEqual(batched.last_events[0].requested, 5.0, places=5)
        self.assertAlmostEqual(batched.last_events[1].requested, -5.0, places=5)

    def test_native_bindings_map_types_with_numpy(self) -> None:
        native = _native.JointTargetServo(
            NAMES, POSITION, VELOCITY, ACCELERATION, JERK
        )
        self.assertEqual(native.dof, 3)
        self.assertEqual(native.joint_names, NAMES)
        self.assertAlmostEqual(native.servo_dt_s, 0.02, places=5)
        self.assertAlmostEqual(native.kp, 8.0, places=5)
        self.assertAlmostEqual(native.kd, 0.1, places=5)
        with self.assertRaises(ValueError):
            native.batch_size()

        start = np.zeros((2, 3), dtype=np.float32)
        target = np.array([[0.2, 0.1, -0.1], [-0.2, 0.3, 0.0]], dtype=np.float32)
        measured_velocity = np.zeros((2, 3), dtype=np.float32)
        native.reset(NAMES, start, measured_velocity)
        self.assertEqual(native.batch_size(), 2)
        native.set_target(NAMES, target, None)
        step = native.step(NAMES, start, measured_velocity)
        self.assertIsInstance(step, _native.ServoStep)
        self.assertIsInstance(step.command, _native.ServoCommand)
        self.assertEqual(step.events, [])
        for name in ("position", "velocity", "acceleration", "jerk"):
            array = getattr(step.command, name)
            self.assertIsInstance(array, np.ndarray)
            self.assertEqual(array.shape, (2, 3))
            self.assertEqual(array.dtype, np.float32)
        self.assertEqual(step.command.joint_names, NAMES)
        self.assertEqual(
            step.command.position.shape, native.command_state().position.shape
        )

        clamp_names = ["joint"]
        clamp_limits = (
            clamp_names,
            np.array([[-1.0], [1.0]], dtype=np.float32),
            np.array([[-1000.0], [1000.0]], dtype=np.float32),
            np.array([[-1000.0], [1000.0]], dtype=np.float32),
            np.array([[-1000.0], [1000.0]], dtype=np.float32),
        )
        clamp = _native.JointTargetServo(*clamp_limits, 1.0, 1.0, 0.0)
        home = np.zeros((1, 1), dtype=np.float32)
        clamp.reset(clamp_names, home, home)
        clamp.set_target(
            clamp_names, np.array([[5.0]], dtype=np.float32), None
        )
        clamp_step = clamp.step(clamp_names, home, home)
        self.assertEqual(len(clamp_step.events), 1)
        event = clamp_step.events[0]
        self.assertIsInstance(event, _native.ServoEvent)
        self.assertEqual(event.kind, "position_clamped")
        self.assertEqual((event.batch, event.joint), (0, 0))
        self.assertAlmostEqual(event.requested, 5.0, places=5)
        self.assertAlmostEqual(event.applied, 1.0, places=5)

    def test_input_validation_failures_raise_value_error(self) -> None:
        def assert_value_error(call: Any) -> None:
            with self.assertRaises(ValueError):
                call()

        assert_value_error(
            lambda: JointTargetServo(
                _limits(position=np.array([[1.0], [-1.0]], dtype=np.float32))
            )
        )
        assert_value_error(
            lambda: JointTargetServo(
                _limits(
                    names=["j"],
                    position=np.array([[-1.0], [1.0]], dtype=np.float32),
                    velocity=np.array([[0.0], [1.0]], dtype=np.float32),
                    acceleration=np.array([[-1.0], [1.0]], dtype=np.float32),
                    jerk=np.array([[-1.0], [1.0]], dtype=np.float32),
                )
            )
        )
        assert_value_error(
            lambda: JointTargetServo(
                _limits(
                    names=["j"],
                    position=np.array([[-1.0], [1.0]], dtype=np.float32),
                    velocity=np.array([[-1.0], [1.0]], dtype=np.float32),
                    acceleration=np.array([[0.0], [1.0]], dtype=np.float32),
                    jerk=np.array([[-1.0], [1.0]], dtype=np.float32),
                )
            )
        )
        assert_value_error(
            lambda: JointTargetServo(
                _limits(
                    names=["j"],
                    position=np.array([[-1.0], [1.0]], dtype=np.float32),
                    velocity=np.array([[-1.0], [1.0]], dtype=np.float32),
                    acceleration=np.array([[-1.0], [1.0]], dtype=np.float32),
                    jerk=np.array([[-1.0], [0.0]], dtype=np.float32),
                )
            )
        )
        bad_finite = POSITION.copy()
        bad_finite[0, 0] = np.nan
        assert_value_error(lambda: JointTargetServo(_limits(position=bad_finite)))
        bad_inf = VELOCITY.copy()
        bad_inf[1, 0] = np.inf
        assert_value_error(lambda: JointTargetServo(_limits(velocity=bad_inf)))
        assert_value_error(
            lambda: JointTargetServo(
                _limits(
                    velocity=np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
                )
            )
        )
        assert_value_error(
            lambda: JointTargetServo(
                _limits(position=np.ones((2, 2), dtype=np.float32))
            )
        )
        assert_value_error(
            lambda: JointTargetServo(
                _limits(position=np.array([["a", "b"], ["c", "d"]], dtype=object))
            )
        )
        assert_value_error(lambda: JointTargetServo(_limits(names=[])))
        assert_value_error(lambda: JointTargetServo(_limits(names=["a", "a", "b"])))
        assert_value_error(lambda: JointTargetServo(_limits(names=["a", "", "b"])))
        for dt in (0.0, -0.01, float("nan"), float("inf")):
            assert_value_error(lambda dt=dt: JointTargetServo(_limits(), servo_dt_s=dt))
        for gains in ((float("nan"), 0.1), (8.0, float("inf"))):
            assert_value_error(
                lambda gains=gains: JointTargetServo(
                    _limits(), kp=gains[0], kd=gains[1]
                )
            )

        servo = JointTargetServo(_limits(), servo_dt_s=0.02)
        start = np.zeros((1, 3), dtype=np.float32)
        with self.assertRaises(TypeError):
            servo.reset(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            servo.set_target(object())  # type: ignore[arg-type]

        wrong_names = _state(start, names=["joint_a", "joint_b", "joint_c"])
        wrong_names.joint_names = ["joint_a", "joint_b", "other"]
        assert_value_error(lambda: servo.reset(wrong_names))
        no_names = _state(start)
        no_names.joint_names = None
        assert_value_error(lambda: servo.reset(no_names))

        flat_state = JointState(
            position=np.zeros(3, dtype=np.float32),
            velocity=np.zeros(3, dtype=np.float32),
            joint_names=NAMES,
        )
        assert_value_error(lambda: servo.reset(flat_state))
        wrong_dof = _state(np.zeros((1, 2), dtype=np.float32), names=["joint_a", "joint_b"])
        assert_value_error(lambda: servo.reset(wrong_dof))
        mutated_dof = _state(start)
        mutated_dof.position = np.zeros((1, 2), dtype=np.float32)
        assert_value_error(lambda: servo.set_target(mutated_dof))
        empty_batch = _state(start)
        empty_batch.position = np.zeros((0, 3), dtype=np.float32)
        assert_value_error(lambda: servo.reset(empty_batch))

        assert_value_error(lambda: servo.step(_state(start)))
        servo.reset(_state(start, velocity=None))
        nonfinite_target = _state(start, velocity=None)
        nonfinite_target.position[0, 1] = np.inf
        assert_value_error(lambda: servo.set_target(nonfinite_target))
        nonfinite_measured = _state(start)
        nonfinite_measured.position[0, 2] = np.nan
        assert_value_error(lambda: servo.step(nonfinite_measured))
        missing_velocity = JointState(
            position=start.copy(), velocity=None, joint_names=NAMES
        )
        assert_value_error(lambda: servo.step(missing_velocity))
        mismatched_velocity = _state(start)
        mismatched_velocity.velocity = np.zeros((1, 2), dtype=np.float32)
        assert_value_error(lambda: servo.step(mismatched_velocity))
        assert_value_error(lambda: servo.set_target(empty_batch))

        batch_servo = JointTargetServo(_limits())
        two_rows = np.zeros((2, 3), dtype=np.float32)
        batch_servo.reset(_state(two_rows, velocity=None))
        assert_value_error(lambda: batch_servo.set_target(_state(start, velocity=None)))
        assert_value_error(lambda: batch_servo.step(_state(start)))

    def test_import_without_torch(self) -> None:
        script = (
            "import sys\n"
            "import numpy as np\n"
            "import curobo_py._native\n"
            "from curobo_py.servo import JointTargetServo\n"
            "from curobo_py.types import JointState\n"
            "limits = dict(\n"
            "    joint_names=['j'],\n"
            "    position=np.array([[-1.0], [1.0]], dtype=np.float32),\n"
            "    velocity=np.array([[-1.0], [1.0]], dtype=np.float32),\n"
            "    acceleration=np.array([[-1.0], [1.0]], dtype=np.float32),\n"
            "    jerk=np.array([[-1.0], [1.0]], dtype=np.float32),\n"
            ")\n"
            "servo = JointTargetServo(limits)\n"
            "home = np.zeros((1, 1), dtype=np.float32)\n"
            "state = JointState(position=home, velocity=home.copy(), joint_names=['j'])\n"
            "servo.reset(state)\n"
            "servo.step(state)\n"
            "assert 'torch' not in sys.modules, 'torch was imported'\n"
            "print('NO_TORCH_SERVO_OK')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("NO_TORCH_SERVO_OK", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
