# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior and T1 coverage tests for curobo_py.collision_checking."""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from curobo_py import collision_checking
from curobo_py.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg
from curobo_py.scene import Cuboid, Scene, SceneData
from curobo_py.types import DeviceCfg, JointState, KinematicsState, Pose

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[3]
SURFACE = json.loads((TESTS_DIR / "api_surface.json").read_text(encoding="utf-8"))
REGISTRY = json.loads(
    (TESTS_DIR / "api_contract_registry.json").read_text(encoding="utf-8")
)

CHECKER_METHODS = {
    "setup_batch_tensors",
    "get_kinematics",
    "update_world",
    "clear_scene_cache",
    "get_collision_distance",
    "get_collision_constraint",
    "get_self_collision_distance",
    "get_self_collision",
    "get_collision_vector",
    "get_scene_self_collision_distance_from_joints",
    "get_scene_self_collision_distance_from_joint_trajectory",
    "get_bound",
    "sample",
    "validate",
    "sample_trajectory",
    "validate_trajectory",
    "pose_distance",
    "get_point_robot_distance",
    "get_active_js",
    "tool_frames",
    "load_from_config",
}


def _default_q(checker: RobotCollisionChecker) -> np.ndarray:
    q = np.zeros((1, 1, checker._dof), dtype=np.float32)
    q[0, 0] = checker.kinematics.default_joint_position
    return q


def _hand_obstacle_scene(
    checker: RobotCollisionChecker, q: np.ndarray
) -> Scene:
    state = checker.get_kinematics(q)
    position = state.tool_poses.position.reshape(-1, 3)[0]
    box = Cuboid(
        name="probe_box",
        pose=[
            float(position[0]),
            float(position[1]),
            float(position[2]),
            1.0,
            0.0,
            0.0,
            0.0,
        ],
        dims=[0.3, 0.3, 0.3],
    )
    return Scene(cuboid=[box])


class CollisionCheckingSurfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_root = os.environ.get("CUROBO_CONTENT_ROOT")
        os.environ["CUROBO_CONTENT_ROOT"] = str(REPO_ROOT / "curobo" / "content")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._saved_root is None:
            os.environ.pop("CUROBO_CONTENT_ROOT", None)
        else:
            os.environ["CUROBO_CONTENT_ROOT"] = cls._saved_root

    def test_public_names_aliases_and_classes_match_t1(self) -> None:
        record = SURFACE["modules"]["curobo.collision_checking"]
        self.assertEqual(set(collision_checking.__all__), set(record["all"]))
        self.assertEqual(set(collision_checking.__all__), {
            "RobotCollisionChecker",
            "RobotCollisionCheckerCfg",
        })
        self.assertIs(
            RobotCollisionChecker,
            collision_checking.RobotSceneCollision,
        )
        self.assertIs(
            RobotCollisionCheckerCfg,
            collision_checking.RobotSceneCollisionCfg,
        )
        self.assertEqual(RobotCollisionChecker.__name__, "RobotSceneCollision")
        self.assertEqual(RobotCollisionCheckerCfg.__name__, "RobotSceneCollisionCfg")

    def test_dataclass_fields_and_members_match_t1(self) -> None:
        for public_name in ("RobotCollisionChecker", "RobotCollisionCheckerCfg"):
            cls = getattr(collision_checking, public_name)
            record = SURFACE["symbols"][f"curobo.collision_checking.{public_name}"]
            self.assertTrue(dataclasses.is_dataclass(cls), public_name)
            expected_fields = [f["name"] for f in record["dataclass"]["fields"]]
            actual_fields = [f.name for f in dataclasses.fields(cls)]
            self.assertEqual(actual_fields, expected_fields, public_name)
            for member_name, member in record["members"].items():
                if member.get("is_dataclass_field"):
                    self.assertIn(member_name, actual_fields, f"{public_name}.{member_name}")
                else:
                    self.assertTrue(
                        hasattr(cls, member_name),
                        f"{public_name}.{member_name}",
                    )
            if public_name == "RobotCollisionCheckerCfg":
                self.assertEqual(
                    list(inspect.signature(cls).parameters), expected_fields
                )
            else:
                self.assertEqual(
                    list(inspect.signature(cls).parameters), ["config"]
                )
        expected_methods = {
            name
            for name, member in SURFACE["symbols"][
                "curobo.collision_checking.RobotCollisionChecker"
            ]["members"].items()
            if not member.get("is_dataclass_field")
        }
        self.assertEqual(expected_methods, CHECKER_METHODS)
        load_record = SURFACE["symbols"][
            "curobo.collision_checking.RobotCollisionCheckerCfg"
        ]["members"]["load_from_config"]
        params = list(inspect.signature(RobotCollisionCheckerCfg.load_from_config).parameters)
        self.assertEqual(params, [p["name"] for p in load_record["parameters"]])
        inherited = list(inspect.signature(RobotCollisionChecker.load_from_config).parameters)
        self.assertEqual(inherited, params)

    def test_no_unsupported_registry_entries_for_bound_module(self) -> None:
        entries = [
            entry
            for entry in REGISTRY["unsupported"]
            if entry.get("module") == "curobo_py.collision_checking"
        ]
        self.assertEqual(entries, [])

    def test_config_defaults_and_load_from_config(self) -> None:
        config = RobotCollisionCheckerCfg.load_from_config(
            robot_config="franka.yml",
            scene_model="collision_table.yml",
        )
        self.assertIsNotNone(config.kinematics)
        self.assertIsNotNone(config.sampler)
        self.assertIsNotNone(config.cspace_cost)
        self.assertIsNotNone(config.self_collision_cost)
        self.assertIsNotNone(config.collision_cost)
        self.assertIsNotNone(config.collision_constraint)
        self.assertIsNotNone(config.scene_model)
        self.assertEqual(config.rejection_ratio, 10)
        self.assertEqual(config.device_cfg, DeviceCfg())
        self.assertAlmostEqual(config.contact_distance, 0.1, places=6)
        self.assertEqual(tuple(config.bound_scale.shape), (1, 7))
        self.assertTrue(np.isfinite(config.bound_scale).all())

        custom = RobotCollisionCheckerCfg.load_from_config(
            robot_config="franka.yml",
            scene_model="collision_table.yml",
            num_envs=1,
            n_meshes=4,
            n_cuboids=6,
            collision_activation_distance=0.05,
            self_collision_activation_distance=0.01,
            max_collision_distance=0.5,
            pose_weight=[1, 2, 3, 4],
        )
        self.assertAlmostEqual(custom.contact_distance, 0.025, places=6)
        checker = RobotCollisionChecker(RobotCollisionChecker.load_from_config(
            robot_config="franka.yml", scene_model="collision_table.yml"
        ))
        self.assertIsInstance(checker, RobotCollisionChecker)

    def test_invalid_config_values_raise_value_error(self) -> None:
        invalid = [
            {"device_cfg": "cpu"},
            {"num_envs": 0},
            {"n_meshes": True},
            {"n_meshes": -1},
            {"collision_activation_distance": float("nan")},
            {"collision_activation_distance": -0.1},
            {"self_collision_activation_distance": float("inf")},
            {"max_collision_distance": -1.0},
            {"pose_weight": [1, 2, 3]},
            {"pose_weight": [1, 2, 3, float("nan")]},
            {"robot_config": 3.0},
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    RobotCollisionCheckerCfg.load_from_config(**kwargs)
        with self.assertRaises(FileNotFoundError):
            RobotCollisionCheckerCfg.load_from_config(
                robot_config="franka.yml", scene_model="missing_scene.yml"
            )
        with self.assertRaises(ValueError):
            RobotCollisionCheckerCfg.load_from_config(
                robot_config="franka.yml", scene_model=[]
            )


class CollisionCheckingBehaviorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_root = os.environ.get("CUROBO_CONTENT_ROOT")
        os.environ["CUROBO_CONTENT_ROOT"] = str(REPO_ROOT / "curobo" / "content")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._saved_root is None:
            os.environ.pop("CUROBO_CONTENT_ROOT", None)
        else:
            os.environ["CUROBO_CONTENT_ROOT"] = cls._saved_root

    def _checker_with_scene(self, scene_model: Any = "collision_table.yml") -> RobotCollisionChecker:
        config = RobotCollisionCheckerCfg.load_from_config(
            robot_config="franka.yml", scene_model=scene_model
        )
        return RobotCollisionChecker(config)

    def test_distances_finite_in_table_scene(self) -> None:
        checker = self._checker_with_scene()
        q = _default_q(checker)
        world, self_distance = checker.get_scene_self_collision_distance_from_joints(q)
        self.assertEqual(world.shape, (1, 1, checker.kinematics.total_spheres))
        self.assertEqual(self_distance.shape, (1, 1, 1))
        self.assertTrue(np.isfinite(world).all())
        self.assertTrue(np.isfinite(self_distance).all())

        trajectory = np.repeat(q, 3, axis=1)
        world_traj, self_traj = (
            checker.get_scene_self_collision_distance_from_joint_trajectory(trajectory)
        )
        self.assertEqual(world_traj.shape, (1, 3, checker.kinematics.total_spheres))
        self.assertEqual(self_traj.shape, (1, 3, 1))
        self.assertTrue(np.isfinite(world_traj).all())
        self.assertTrue(np.isfinite(self_traj).all())

        state = checker.get_kinematics(q)
        self.assertIsInstance(state, KinematicsState)
        self.assertIsNotNone(state.tool_poses)
        self.assertEqual(
            state.robot_spheres.shape,
            (1, 1, checker.kinematics.total_spheres, 4),
        )
        self.assertTrue(np.isfinite(state.robot_spheres).all())
        spheres = np.ascontiguousarray(state.robot_spheres, dtype=np.float32)

        d_world = checker.get_collision_distance(state)
        d_world_array = checker.get_collision_distance(spheres)
        d_constraint = checker.get_collision_constraint(state)
        self.assertEqual(d_world.shape, (1, 1, checker.kinematics.total_spheres))
        self.assertTrue(np.array_equal(d_world, d_world_array))
        self.assertEqual(d_constraint.shape, d_world.shape)
        self.assertTrue(np.isfinite(d_world).all())
        self.assertTrue(np.isfinite(d_constraint).all())

        d_self_distance = checker.get_self_collision_distance(spheres)
        d_self = checker.get_self_collision(spheres)
        self.assertEqual(d_self_distance.shape, (1, 1, 1))
        self.assertTrue(np.array_equal(d_self_distance, d_self))
        self.assertTrue(np.isfinite(d_self).all())

        distance, gradient = checker.get_collision_vector(state)
        self.assertEqual(distance.shape, d_world.shape)
        self.assertEqual(gradient.shape, spheres.shape)
        self.assertTrue(np.isfinite(distance).all())
        self.assertTrue(np.isfinite(gradient).all())

        mask = checker.validate(q)
        self.assertEqual(mask.shape, (1, 1))
        self.assertEqual(mask.dtype, np.bool_)
        checker.setup_batch_tensors(1, 1)
        checker.clear_scene_cache()
        checker.setup_batch_tensors(1, 1)

    def test_collision_free_and_colliding_distances_differ(self) -> None:
        checker = self._checker_with_scene()
        q = _default_q(checker)
        free_world, free_self = checker.get_scene_self_collision_distance_from_joints(q)
        self.assertTrue(bool(checker.validate(q).all()))

        colliding_scene = _hand_obstacle_scene(checker, q)
        checker.update_world(colliding_scene)
        colliding_world, colliding_self = (
            checker.get_scene_self_collision_distance_from_joints(q)
        )
        self.assertFalse(bool(checker.validate(q).all()))
        self.assertTrue(np.isfinite(colliding_world).all())
        self.assertTrue(np.isfinite(colliding_self).all())
        self.assertGreater(
            float(np.max(colliding_world)),
            float(np.max(free_world)),
        )
        variance = np.linalg.norm(free_world - colliding_world)
        self.assertGreater(float(variance), 1.0e-4)
        constraint = checker.get_collision_constraint(checker.get_kinematics(q))
        self.assertGreater(float(np.max(constraint)), 0.0)

    def test_sample_and_validate_consistent(self) -> None:
        checker = self._checker_with_scene()
        samples = checker.sample(4, mask_valid=True)
        self.assertEqual(samples.shape, (4, checker._dof))
        self.assertEqual(samples.dtype, np.float32)
        self.assertTrue(np.isfinite(samples).all())
        self.assertTrue(bool(checker.validate(samples[:, None, :]).all()))

        raw = checker.sample(3, mask_valid=False)
        self.assertEqual(raw.shape, (3, checker._dof))
        limits = checker.kinematics.get_joint_limits()
        lower = np.asarray(limits.position[0], dtype=np.float32)
        upper = np.asarray(limits.position[1], dtype=np.float32)
        self.assertTrue(np.all(raw >= lower))
        self.assertTrue(np.all(raw <= upper))

        trajectories = checker.sample_trajectory(2, 3, mask_valid=True)
        self.assertEqual(trajectories.shape, (2, 3, checker._dof))
        self.assertTrue(bool(checker.validate_trajectory(trajectories).all()))
        self.assertTrue(
            np.array_equal(
                checker.validate_trajectory(trajectories),
                checker.validate(trajectories),
            )
        )

    def test_trajectory_validation_detects_colliding_waypoint(self) -> None:
        checker = self._checker_with_scene()
        q_colliding = _default_q(checker)
        checker.update_world(_hand_obstacle_scene(checker, q_colliding))
        free = checker.sample(2, mask_valid=True)
        self.assertEqual(free.shape, (2, checker._dof))
        trajectory = np.stack([free[0], q_colliding[0, 0], free[1]], axis=0)[
            None, :, :
        ].astype(np.float32)
        mask = checker.validate_trajectory(trajectory)
        self.assertEqual(mask.shape, (1, 3))
        self.assertEqual(mask.tolist(), [[True, False, True]])

    def test_update_world_replaces_scene_and_owns_snapshot(self) -> None:
        checker = self._checker_with_scene()
        q = _default_q(checker)
        self.assertTrue(bool(checker.validate(q).all()))

        scene = _hand_obstacle_scene(checker, q)
        checker.update_world(scene)
        self.assertFalse(bool(checker.validate(q).all()))

        scene.remove_obstacle("probe_box")
        self.assertFalse(bool(checker.validate(q).all()))

        checker.update_world(Scene())
        self.assertTrue(bool(checker.validate(q).all()))
        world, self_distance = checker.get_scene_self_collision_distance_from_joints(q)
        self.assertEqual(float(np.max(world)), 0.0)
        self.assertTrue(np.isfinite(self_distance).all())

    def test_update_world_honors_enable_and_layer_flags(self) -> None:
        checker = self._checker_with_scene()
        q = _default_q(checker)
        scene = _hand_obstacle_scene(checker, q)
        data = SceneData.from_scene_cfg(scene, DeviceCfg(), cuboid_cache=2)
        checker.update_world(data)
        self.assertFalse(bool(checker.validate(q).all()))

        data.enable_obstacle("probe_box", False)
        checker.update_world(data)
        self.assertTrue(bool(checker.validate(q).all()))

        data.enable_obstacle("probe_box", True)
        data.set_obstacle_layers("probe_box", 2)
        checker.update_world(data)
        self.assertTrue(bool(checker.validate(q).all()))

        data.set_obstacle_layers("probe_box", 1)
        checker.update_world(data)
        self.assertFalse(bool(checker.validate(q).all()))

    def test_bound_pose_point_and_active_state(self) -> None:
        checker = self._checker_with_scene()
        q = _default_q(checker)
        bound = checker.get_bound(q)
        self.assertEqual(bound.shape, (1, 1, checker._dof))
        self.assertEqual(float(np.max(bound)), 0.0)

        limits = checker.kinematics.get_joint_limits()
        upper = np.asarray(limits.position[1], dtype=np.float32)
        outside = (upper + np.float32(0.5)).reshape(1, 1, checker._dof)
        bound_out = checker.get_bound(outside, np.zeros_like(outside))
        self.assertGreater(float(np.max(bound_out)), 0.0)
        self.assertTrue(np.isfinite(bound_out).all())

        pose_a = Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        pose_b = Pose.from_list([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        distance = checker.pose_distance(pose_a, pose_b)
        self.assertTrue(np.isfinite(distance).all())
        self.assertGreater(float(np.max(distance)), 0.0)
        self.assertEqual(distance.shape, (1, 1))
        resized = checker.pose_distance(pose_a, pose_b, resize=True)
        self.assertEqual(resized.shape, (1,))

        points = np.zeros((5, 3), dtype=np.float32)
        point_distance = checker.get_point_robot_distance(points, q)
        self.assertEqual(point_distance.shape, (5,))
        self.assertTrue(np.isfinite(point_distance).all())
        batch_points = np.ones((2, 5, 3), dtype=np.float32)
        self.assertEqual(
            checker.get_point_robot_distance(batch_points, q).shape, (2, 5)
        )
        state = checker.get_kinematics(q)
        sphere_center = np.ascontiguousarray(
            state.robot_spheres[0, 0, :1, :3], dtype=np.float32
        )
        inside = checker.get_point_robot_distance(sphere_center, q)
        self.assertGreater(float(inside[0]), 0.0)

        names = list(checker._joint_names)
        positions = np.arange(len(names), dtype=np.float32)
        full = JointState.from_position(positions, joint_names=list(reversed(names)))
        active = checker.get_active_js(full)
        self.assertEqual(active.joint_names, names)
        self.assertTrue(
            np.array_equal(active.position, positions[::-1])
        )
        self.assertEqual(
            checker.tool_frames, list(checker.kinematics.tool_frames)
        )
        self.assertEqual(checker.tool_frames, state.tool_frames)

    def test_failure_modes_raise_value_error(self) -> None:
        checker = self._checker_with_scene()
        q = _default_q(checker)
        nan_q = q.copy()
        nan_q[0, 0, 0] = np.float32(np.nan)
        inf_q = q.copy()
        inf_q[0, 0, 0] = np.float32(np.inf)
        wrong_rank = np.zeros((1, checker._dof), dtype=np.float32)
        wrong_dof = np.zeros((1, 1, checker._dof - 1), dtype=np.float32)

        for bad in (nan_q, inf_q, wrong_rank, wrong_dof):
            with self.subTest(shape=bad.shape):
                with self.assertRaises(ValueError):
                    checker.validate(bad)
                with self.assertRaises(ValueError):
                    checker.get_scene_self_collision_distance_from_joints(bad)
                with self.assertRaises(ValueError):
                    checker.get_bound(bad)
                with self.assertRaises(ValueError):
                    checker.get_kinematics(bad)
        with self.assertRaises(ValueError):
            checker.get_bound(q, wrong_rank)
        nonfinite_tau = q.copy()
        nonfinite_tau[0, 0, 0] = np.float32(np.nan)
        with self.assertRaises(ValueError):
            checker.get_bound(q, nonfinite_tau)

        state = checker.get_kinematics(q)
        spheres = np.ascontiguousarray(state.robot_spheres, dtype=np.float32)
        bad_spheres = spheres.copy()
        bad_spheres[0, 0, 0, 0] = np.float32(np.nan)
        with self.assertRaises(ValueError):
            checker.get_collision_distance(bad_spheres)
        with self.assertRaises(ValueError):
            checker.get_collision_distance(np.zeros((1, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            checker.get_self_collision_distance(np.zeros((1, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            checker.get_collision_distance(spheres, [0, 1])
        with self.assertRaises(ValueError):
            checker.get_collision_distance(spheres, [-1])
        self.assertEqual(checker.sample(0, mask_valid=False).shape, (0, checker._dof))
        with self.assertRaises(ValueError):
            checker.sample(-1, mask_valid=False)
        with self.assertRaises(ValueError):
            checker.sample(1, mask_valid=1)
        with self.assertRaises(ValueError):
            checker.sample_trajectory(0, 2)
        with self.assertRaises(ValueError):
            checker.sample_trajectory(1, 0)
        with self.assertRaises(ValueError):
            checker.setup_batch_tensors(0, 1)
        with self.assertRaises(ValueError):
            checker.pose_distance("not-a-pose", q)
        with self.assertRaises(ValueError):
            checker.get_point_robot_distance(np.zeros((2, 2), dtype=np.float32), q)
        with self.assertRaises(ValueError):
            checker.get_active_js("not-a-joint-state")
        with self.assertRaises(ValueError):
            checker.update_world(123)

    def test_scene_data_destroyed_raises_runtime_error(self) -> None:
        checker = self._checker_with_scene()
        q = _default_q(checker)
        scene = _hand_obstacle_scene(checker, q)
        data = SceneData.from_scene_cfg(scene, DeviceCfg(), cuboid_cache=2)
        checker.update_world(data)
        self.assertFalse(bool(checker.validate(q).all()))
        data._native_env(0).destroy()
        with self.assertRaises(RuntimeError):
            checker.update_world(data)

    def test_destroyed_checker_raises_runtime_error(self) -> None:
        checker = self._checker_with_scene()
        q = _default_q(checker)
        checker._native.destroy()
        checker._native.destroy()
        with self.assertRaises(RuntimeError):
            checker.validate(q)
        with self.assertRaises(RuntimeError):
            checker.sample(1, mask_valid=False)


if __name__ == "__main__":
    unittest.main()
