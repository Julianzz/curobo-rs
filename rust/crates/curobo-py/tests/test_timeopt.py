# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1 member coverage tests for TrajectoryTimeOpt."""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from curobo_py import trajectory_timeopt
from curobo_py.kinematics import KinematicsCfg
from curobo_py.trajectory_timeopt import (
    TrajectoryTimeOpt,
    TrajectoryTimeOptCfg,
    TrajectoryTimeOptResult,
)
from curobo_py.types import JointState

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[3]
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))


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


def _smooth_path(start: np.ndarray, goal: np.ndarray, knots: int) -> np.ndarray:
    u = np.linspace(0.0, 1.0, knots, dtype=np.float32)
    smooth = (u * u * (np.float32(3.0) - np.float32(2.0) * u)).astype(np.float32)
    controls = start[:, None, :] + (goal - start)[:, None, :] * smooth[None, :, None]
    return np.ascontiguousarray(controls, dtype=np.float32)


def _magnitude(table: np.ndarray, scale: float) -> np.ndarray:
    return (
        np.minimum(-table[0], table[1]).astype(np.float32) * np.float32(scale)
    ).astype(np.float32)


class TestSurfaceAndMembers(unittest.TestCase):
    def test_module_exports_match_t1(self) -> None:
        record = SURFACE["modules"]["curobo.trajectory_timeopt"]
        self.assertEqual(set(trajectory_timeopt.__all__), set(record["all"]))
        for public_name in record["all"]:
            self.assertTrue(hasattr(trajectory_timeopt, public_name), public_name)
            symbol = getattr(trajectory_timeopt, public_name)
            self.assertEqual(symbol.__name__, public_name)
            self.assertIn(
                f"curobo.trajectory_timeopt.{public_name}", SURFACE["symbols"]
            )

    def test_timeopt_constructor_and_methods_match_t1(self) -> None:
        record = SURFACE["symbols"]["curobo.trajectory_timeopt.TrajectoryTimeOpt"]
        result = SURFACE["symbols"][
            "curobo.trajectory_timeopt.TrajectoryTimeOptResult"
        ]
        params = list(inspect.signature(TrajectoryTimeOpt).parameters)
        self.assertEqual(
            params,
            [item["name"] for item in record["constructor"]["parameters"]],
        )
        for name in ("timeopt", "sample", "reset_cuda_graph"):
            expected = record["members"][name]
            actual = list(inspect.signature(getattr(TrajectoryTimeOpt, name)).parameters)[1:]
            self.assertEqual(actual, [item["name"] for item in expected["parameters"]], name)
        self.assertEqual(
            [field.name for field in dataclasses.fields(TrajectoryTimeOptResult)],
            [field["name"] for field in result["dataclass"]["fields"]],
        )
        self.assertFalse(result["dataclass"]["frozen"])
        self.assertIsInstance(TrajectoryTimeOptResult.duration, property)
        self.assertIsNone(TrajectoryTimeOptResult.duration.fset)
        self.assertIsInstance(TrajectoryTimeOptResult.clone, type(lambda: None))
        self.assertEqual(
            list(inspect.signature(TrajectoryTimeOptResult.clone).parameters), ["self"]
        )

    def test_result_duration_and_clone_semantics(self) -> None:
        position = np.zeros((1, 4, 2), dtype=np.float32)
        joint_state = JointState(
            position=position,
            velocity=position.copy(),
            acceleration=position.copy(),
            jerk=position.copy(),
            joint_names=["a", "b"],
        )
        time = np.array([[0.0, 0.2, 0.7, 1.5]], dtype=np.float32)
        result = TrajectoryTimeOptResult(
            timing_controls=np.ones((1, 32), dtype=np.float32),
            path_parameter=np.linspace(0.0, 1.0, 4, dtype=np.float32),
            time=time,
            joint_state=joint_state,
            torque=None,
            success=np.array([True]),
            status=np.array([0], dtype=np.int32),
            optimization_ok=np.array([True]),
            uniform_duration=np.array([1.8], dtype=np.float32),
            stationary=np.array([False]),
        )
        np.testing.assert_allclose(result.duration, np.array([1.5], dtype=np.float32))
        cloned = result.clone()
        self.assertIsInstance(cloned, TrajectoryTimeOptResult)
        self.assertIsNone(cloned.torque)
        self.assertFalse(np.shares_memory(cloned.timing_controls, result.timing_controls))
        self.assertFalse(np.shares_memory(cloned.time, result.time))
        self.assertFalse(
            np.shares_memory(cloned.joint_state.position, result.joint_state.position)
        )
        result.timing_controls[0, 0] = 9.0
        result.time[0, -1] = 9.0
        result.joint_state.position[0, 0, 0] = 9.0
        self.assertEqual(float(cloned.timing_controls[0, 0]), 1.0)
        self.assertEqual(float(cloned.duration[0]), 1.5)
        self.assertEqual(float(cloned.joint_state.position[0, 0, 0]), 0.0)


class TrajectoryTimeOptCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._env = _assets_env()
        cls._env.__enter__()
        cls.robot = KinematicsCfg.from_robot_yaml_file("franka.yml")
        cls.limits = cls.robot.get_joint_limits()
        cls.dof = cls.robot.dof
        cls.joint_names = list(cls.robot.kinematics_config.joint_names)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._env.__exit__(None, None, None)

    def _cfg(self, **overrides: Any) -> TrajectoryTimeOptCfg:
        values: Dict[str, Any] = {
            "robot": self.robot,
            "batch_size": 1,
            "n_knots": 8,
            "num_intervals": 24,
            "max_iterations": 32,
            "limit_scale": 0.95,
            "jerk_limit_scale": 0.95,
            "use_cuda_graph": False,
        }
        values.update(overrides)
        return TrajectoryTimeOptCfg(**values)

    def _rest_to_goal(self, goal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        start = np.zeros((1, self.dof), dtype=np.float32)
        return start, goal

    def _check_finite_result(self, result: TrajectoryTimeOptResult) -> None:
        self.assertIsInstance(result, TrajectoryTimeOptResult)
        self.assertEqual(result.timing_controls.shape, (1, 32))
        self.assertEqual(result.timing_controls.dtype, np.float32)
        self.assertTrue(np.isfinite(result.timing_controls).all())
        self.assertEqual(result.path_parameter.shape, (25,))
        self.assertEqual(result.time.shape, (1, 25))
        self.assertTrue(np.isfinite(result.time).all())
        self.assertEqual(result.joint_state.position.shape, (1, 25, self.dof))
        for name in ("position", "velocity", "acceleration", "jerk"):
            array = getattr(result.joint_state, name)
            self.assertEqual(array.dtype, np.float32, name)
            self.assertTrue(np.isfinite(array).all(), name)
        self.assertEqual(result.joint_state.joint_names, self.joint_names)
        self.assertEqual(result.success.shape, (1,))
        self.assertEqual(result.status.shape, (1,))
        self.assertEqual(result.optimization_ok.shape, (1,))
        self.assertEqual(result.uniform_duration.shape, (1,))
        self.assertEqual(result.stationary.shape, (1,))

    def test_rest_to_rest_timeopt_honors_limits_and_samples(self) -> None:
        cfg = self._cfg()
        opt = TrajectoryTimeOpt(cfg)
        self.assertIs(opt.config, cfg)
        self.assertIn(opt.device, ("cpu", "metal", "wgpu"))
        self.assertIsInstance(opt.constraint_grid, np.ndarray)
        self.assertGreater(opt.constraint_grid.size, 25)
        goal = np.zeros((1, self.dof), dtype=np.float32)
        goal[0, 0] = 0.4
        start, goal = self._rest_to_goal(goal)
        controls = _smooth_path(start, goal, cfg.n_knots)
        self.assertIsNone(opt.reset_cuda_graph())
        result = opt.timeopt(controls, start, goal)
        self._check_finite_result(result)
        self.assertTrue(bool(result.success[0]))
        self.assertEqual(int(result.status[0]), 0)
        self.assertTrue(bool(result.optimization_ok[0]))
        self.assertFalse(bool(result.stationary[0]))
        self.assertGreater(float(result.duration[0]), 0.0)
        self.assertTrue(np.isfinite(result.uniform_duration).all())
        self.assertGreater(float(result.uniform_duration[0]), 0.0)
        self.assertGreaterEqual(
            float(result.uniform_duration[0]), float(result.duration[0])
        )
        expected_grid = np.linspace(0.0, 1.0, 25, dtype=np.float32)
        np.testing.assert_allclose(result.path_parameter, expected_grid, atol=1e-6)
        np.testing.assert_allclose(result.time[:, 0], np.zeros(1, dtype=np.float32))
        np.testing.assert_allclose(
            result.duration,
            result.time[:, -1],
            atol=0.0,
        )
        self.assertTrue((np.diff(result.time, axis=1) >= 0.0).all())

        velocity_limit = _magnitude(self.limits.velocity, cfg.limit_scale)
        acceleration_limit = _magnitude(self.limits.acceleration, cfg.limit_scale)
        jerk_limit = _magnitude(self.limits.jerk, cfg.jerk_limit_scale)
        tolerance = np.float32(1.001)
        self.assertTrue(
            (np.abs(result.joint_state.velocity).max(axis=(0, 1)) <= velocity_limit * tolerance).all()
        )
        self.assertTrue(
            (
                np.abs(result.joint_state.acceleration).max(axis=(0, 1))
                <= acceleration_limit * tolerance
            ).all()
        )
        self.assertTrue(
            (np.abs(result.joint_state.jerk).max(axis=(0, 1)) <= jerk_limit * tolerance).all()
        )
        self.assertIsNotNone(result.torque)
        assert result.torque is not None
        self.assertEqual(result.torque.shape, (1, 25, self.dof))
        self.assertTrue(np.isfinite(result.torque).all())
        effort_lower = self.limits.effort[0].astype(np.float32) * np.float32(cfg.limit_scale)
        effort_upper = self.limits.effort[1].astype(np.float32) * np.float32(cfg.limit_scale)
        self.assertTrue((result.torque >= effort_lower - np.float32(1e-3)).all())
        self.assertTrue((result.torque <= effort_upper + np.float32(1e-3)).all())
        self.assertGreater(float(np.abs(result.joint_state.velocity).max()), 0.0)

        duration = float(result.duration[0])
        times = np.array(
            [[0.0, duration * 0.25, duration * 0.5, duration, duration * 1.25]],
            dtype=np.float32,
        )
        samples = opt.sample(times)
        self.assertIsInstance(samples, JointState)
        self.assertEqual(samples.position.shape, (1, 5, self.dof))
        self.assertEqual(samples.position.dtype, np.float32)
        self.assertEqual(samples.joint_names, self.joint_names)
        for name in ("position", "velocity", "acceleration", "jerk"):
            self.assertTrue(np.isfinite(getattr(samples, name)).all(), name)
        self.assertLess(abs(float(samples.position[0, 0, 0]) - float(start[0, 0])), 1e-4)
        self.assertLess(abs(float(samples.position[0, 3, 0]) - float(goal[0, 0])), 1e-3)
        np.testing.assert_allclose(samples.position[0, 4, 0], goal[0, 0], atol=1e-3)
        self.assertLess(abs(float(samples.velocity[0, 0, 0])), 1e-3)
        self.assertLess(abs(float(samples.velocity[0, 3, 0])), 1e-3)
        self.assertLess(
            float(samples.position[0, 0, 0]),
            float(samples.position[0, 2, 0]),
        )
        self.assertLess(
            float(samples.position[0, 2, 0]),
            float(samples.position[0, 3, 0]),
        )

        cloned = result.clone()
        goal_two = np.zeros((1, self.dof), dtype=np.float32)
        goal_two[0, 1] = 0.25
        second = opt.timeopt(
            _smooth_path(start, goal_two, cfg.n_knots), start, goal_two
        )
        self._check_finite_result(second)
        self.assertTrue(bool(second.success[0]))
        self.assertGreater(float(second.duration[0]), 0.0)
        np.testing.assert_array_equal(cloned.time, result.time)
        np.testing.assert_array_equal(cloned.timing_controls, result.timing_controls)
        second_samples = opt.sample(
            np.array([[0.0, float(second.duration[0])]], dtype=np.float32)
        )
        np.testing.assert_allclose(second_samples.position[0, -1, 1], 0.25, atol=1e-3)
        self.assertLess(abs(float(second_samples.position[0, -1, 0])), 1e-3)
        self.assertIsNone(opt.reset_cuda_graph())

        fresh = TrajectoryTimeOpt(cfg)
        with self.assertRaises(ValueError):
            fresh.sample(np.zeros((1, 2), dtype=np.float32))

    def test_batch_explicit_limits_and_sample_shapes(self) -> None:
        cfg = self._cfg(
            batch_size=2,
            velocity_limits=np.full(self.dof, 0.8, dtype=np.float32),
            acceleration_limits=np.full(self.dof, 4.0, dtype=np.float32),
            jerk_limits=np.full(self.dof, 200.0, dtype=np.float32),
            torque_lower=np.full(self.dof, -80.0, dtype=np.float32),
            torque_upper=np.full(self.dof, 80.0, dtype=np.float32),
        )
        opt = TrajectoryTimeOpt(cfg)
        start = np.zeros((2, self.dof), dtype=np.float32)
        goal = np.zeros((2, self.dof), dtype=np.float32)
        goal[0, 0] = 0.2
        goal[1, 0] = -0.25
        result = opt.timeopt(_smooth_path(start, goal, cfg.n_knots), start, goal)
        self.assertEqual(result.timing_controls.shape, (2, 32))
        self.assertEqual(result.time.shape, (2, 25))
        self.assertEqual(result.joint_state.position.shape, (2, 25, self.dof))
        self.assertTrue(bool(result.success.all()))
        self.assertTrue(bool((result.status == 0).all()))
        self.assertTrue(bool(result.optimization_ok.all()))
        self.assertTrue(np.isfinite(result.torque).all())
        self.assertTrue(
            (
                np.abs(result.joint_state.velocity).max(axis=(0, 1))
                <= np.float32(0.8 * 0.95) * np.float32(1.001)
            ).all()
        )
        self.assertTrue(
            (
                np.abs(result.joint_state.acceleration).max(axis=(0, 1))
                <= np.float32(4.0 * 0.95) * np.float32(1.001)
            ).all()
        )
        self.assertTrue(
            (
                np.abs(result.joint_state.jerk).max(axis=(0, 1))
                <= np.float32(200.0 * 0.95) * np.float32(1.001)
            ).all()
        )
        self.assertTrue(
            (np.abs(result.torque).max(axis=(0, 1)) <= np.float32(80.0 * 0.95) * np.float32(1.001)).all()
        )
        times = np.stack(
            [
                np.linspace(0.0, float(result.duration[i]), 3, dtype=np.float32)
                for i in range(2)
            ]
        )
        samples = opt.sample(times)
        self.assertEqual(samples.position.shape, (2, 3, self.dof))
        np.testing.assert_allclose(samples.position[:, 0, 0], np.zeros(2), atol=1e-4)
        np.testing.assert_allclose(samples.position[:, -1, 0], goal[:, 0], atol=1e-3)

    def test_stationary_reference_and_inverse_dynamics_switches(self) -> None:
        cfg = self._cfg()
        opt = TrajectoryTimeOpt(cfg)
        start = np.zeros((1, self.dof), dtype=np.float32)
        start[0, 0] = 0.2
        stationary_controls = np.repeat(start[:, None, :], cfg.n_knots, axis=1)
        result = opt.timeopt(stationary_controls, start, start)
        self.assertTrue(bool(result.success[0]))
        self.assertTrue(bool(result.stationary[0]))
        np.testing.assert_allclose(result.duration, np.zeros(1, dtype=np.float32))
        np.testing.assert_allclose(
            result.uniform_duration, np.zeros(1, dtype=np.float32)
        )
        stationary_samples = opt.sample(np.array([[0.0, 0.5]], dtype=np.float32))
        np.testing.assert_allclose(stationary_samples.position[0, :, 0], 0.2)

        goal = np.zeros((1, self.dof), dtype=np.float32)
        goal[0, 0] = 0.3
        controls = _smooth_path(start, goal, cfg.n_knots)
        knot_dt = np.array([0.1], dtype=np.float32)
        state = JointState(
            position=start,
            velocity=np.full((1, self.dof), 0.1, dtype=np.float32),
            acceleration=np.zeros((1, self.dof), dtype=np.float32),
            jerk=np.zeros((1, self.dof), dtype=np.float32),
            joint_names=self.joint_names,
        )
        reference = opt.timeopt(controls, state, goal, knot_dt=knot_dt)
        self._check_finite_result(reference)
        self.assertTrue(bool(reference.success[0]))
        self.assertFalse(bool(reference.stationary[0]))
        self.assertGreater(float(reference.duration[0]), 0.0)
        self.assertEqual(
            len(opt.constraint_grid),
            cfg.num_intervals + 1 + 2 * (cfg.n_knots + 3 - 1) + 28,
        )

        disabled = TrajectoryTimeOpt(self._cfg(enable_inverse_dynamics=False))
        no_torque = disabled.timeopt(controls, start, goal)
        self.assertTrue(bool(no_torque.success[0]))
        self.assertIsNone(no_torque.torque)

        default_gravity = TrajectoryTimeOpt(self._cfg())
        zero_gravity = TrajectoryTimeOpt(self._cfg(gravity=(0.0, 0.0, 0.0)))
        gravity_result = default_gravity.timeopt(controls, start, goal)
        zero_result = zero_gravity.timeopt(controls, start, goal)
        self.assertTrue(bool(gravity_result.success[0]))
        self.assertTrue(bool(zero_result.success[0]))
        self.assertGreater(
            float(np.max(np.abs(gravity_result.torque - zero_result.torque))), 0.1
        )

    def test_infeasible_effort_returns_failure_without_fabricated_success(self) -> None:
        cfg = self._cfg(
            torque_lower=np.full(self.dof, -0.001, dtype=np.float32),
            torque_upper=np.full(self.dof, 0.001, dtype=np.float32),
        )
        opt = TrajectoryTimeOpt(cfg)
        goal = np.zeros((1, self.dof), dtype=np.float32)
        goal[0, 0] = 0.3
        start, goal = self._rest_to_goal(goal)
        result = opt.timeopt(_smooth_path(start, goal, cfg.n_knots), start, goal)
        self.assertFalse(bool(result.success[0]))
        self.assertNotEqual(int(result.status[0]), 0)
        self.assertFalse(bool(result.optimization_ok[0]))
        np.testing.assert_allclose(result.duration, np.zeros(1, dtype=np.float32))
        np.testing.assert_allclose(
            result.uniform_duration, np.zeros(1, dtype=np.float32)
        )
        self.assertTrue(np.isfinite(result.timing_controls).all())
        with self.assertRaises(ValueError):
            opt.sample(np.zeros((1, 2), dtype=np.float32))

    def test_malformed_inputs_and_limits_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            TrajectoryTimeOptCfg(
                robot=self.robot,
                velocity_limits=np.zeros(self.dof, dtype=np.float32),
            )
        cfg_bad = self._cfg(
            velocity_limits=np.full(self.dof - 1, 1.0, dtype=np.float32)
        )
        with self.assertRaises(ValueError):
            TrajectoryTimeOpt(cfg_bad)
        with self.assertRaises(ValueError):
            TrajectoryTimeOpt(self._cfg(robot=object()))
        with self.assertRaises(ValueError):
            TrajectoryTimeOpt(self._cfg(robot=None))

        cfg = self._cfg()
        opt = TrajectoryTimeOpt(cfg)
        start = np.zeros((1, self.dof), dtype=np.float32)
        goal = np.zeros((1, self.dof), dtype=np.float32)
        goal[0, 0] = 0.2
        controls = _smooth_path(start, goal, cfg.n_knots)
        with self.assertRaises(ValueError):
            opt.timeopt(controls[:, :-1, :], start, goal)
        with self.assertRaises(ValueError):
            opt.timeopt(controls, start[:, :-1], goal)
        with self.assertRaises(ValueError):
            opt.timeopt(controls, start, np.full((1, self.dof), np.nan, dtype=np.float32))
        non_finite = controls.copy()
        non_finite[0, 1, 0] = np.inf
        with self.assertRaises(ValueError):
            opt.timeopt(non_finite, start, goal)
        with self.assertRaises(ValueError):
            opt.timeopt(controls, start, goal, knot_dt=np.array([0.0], dtype=np.float32))
        with self.assertRaises(ValueError):
            opt.sample(np.zeros((2, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            opt.sample(np.zeros((1, 0), dtype=np.float32))
        with self.assertRaises(ValueError):
            opt.sample(np.full((1, 2), np.nan, dtype=np.float32))

        state = JointState(
            position=start,
            velocity=np.zeros((1, self.dof), dtype=np.float32),
            acceleration=np.zeros((1, self.dof), dtype=np.float32),
            jerk=np.zeros((1, self.dof), dtype=np.float32),
            joint_names=self.joint_names,
        )
        with self.assertRaises(ValueError):
            opt.timeopt(controls, state, goal)
        wrong_names = JointState(
            position=start,
            velocity=np.zeros((1, self.dof), dtype=np.float32),
            acceleration=np.zeros((1, self.dof), dtype=np.float32),
            jerk=np.zeros((1, self.dof), dtype=np.float32),
            joint_names=[f"bogus{index}" for index in range(self.dof)],
        )
        with self.assertRaises(ValueError):
            opt.timeopt(
                controls,
                wrong_names,
                goal,
                knot_dt=np.array([0.1], dtype=np.float32),
            )

    def test_t1_members_are_bound(self) -> None:
        record = SURFACE["symbols"]["curobo.trajectory_timeopt.TrajectoryTimeOpt"]
        opt = TrajectoryTimeOpt(self._cfg())
        for member, spec in record["members"].items():
            self.assertTrue(hasattr(opt, member), member)
            if spec["kind"] == "method":
                self.assertTrue(callable(getattr(opt, member)), member)
        result_record = SURFACE["symbols"][
            "curobo.trajectory_timeopt.TrajectoryTimeOptResult"
        ]
        for member, spec in result_record["members"].items():
            if spec.get("is_dataclass_field"):
                continue
            self.assertTrue(hasattr(TrajectoryTimeOptResult, member), member)
        cfg_record = SURFACE["symbols"][
            "curobo.trajectory_timeopt.TrajectoryTimeOptCfg"
        ]
        for field in cfg_record["dataclass"]["fields"]:
            self.assertIn(field["name"], {f.name for f in dataclasses.fields(TrajectoryTimeOptCfg)})

    def test_no_torch_import_at_module_load(self) -> None:
        script = (
            "import sys\n"
            "import curobo_py.trajectory_timeopt\n"
            "bad = sorted(n for n in sys.modules if n == 'torch' or n.startswith('torch.'))\n"
            "assert not bad, bad\n"
            "print('TIMEOPT_IMPORT_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("TIMEOPT_IMPORT_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
