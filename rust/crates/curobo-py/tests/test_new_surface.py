# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the E2-2/E2-3/E2-5 surfaces added to ``curobo_py._native``.

The upstream T1 inventory has no Python facade symbol for these bindings, so
``api_contract.py`` (which compares against ``api_surface.json``) cannot
register them. This focused unittest is the contract for the new names:

* ``NativeMotionPlanner.check_samples_feasibility`` and
  ``check_samples_feasibility_with_env``;
* ``NativeScene.voxel_bounds``, ``update_voxel_cells``, ``find_by_name`` and
  ``validate_obstacle_pose``;
* ``ClusterSphereFitConfig``, ``ClusterMeshFitConfig``, ``ClusterFitResult``,
  ``ClusterMeshFitResult``, ``ClusterSphereFitter`` and ``cluster_fit_mesh``;
* the error-category split (``ValueError`` for config/values, ``RuntimeError``
  for solver/state, ``TypeError`` for a wrong Python type) with the unchanged
  ``curobo_py: <context>: <error>`` context text.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from curobo_py import _native
from curobo_py.motion_planner import MotionPlanner, MotionPlannerCfg

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[3]
CONTENT_ROOT = REPO_ROOT / "curobo" / "content"

IDENTITY_POSE = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

# Four cell centers around the origin, one per octant sign.
CELL_CENTERS = [
    [0.0, 0.0, 0.0],
    [0.1, 0.0, 0.0],
    [0.0, 0.1, 0.0],
    [0.0, 0.0, 0.1],
]

# A closed unit-ish tetrahedron: every face, no cavity.
TETRA_VERTICES = [
    [0.0, 0.0, 0.0],
    [0.1, 0.0, 0.0],
    [0.0, 0.1, 0.0],
    [0.0, 0.0, 0.1],
]
TETRA_FACES = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]


class _ContentTestCase(unittest.TestCase):
    """Point the facade at the repository content root."""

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


class ClusterSphereFitSurfaceTest(unittest.TestCase):
    def test_fitter_config_result_and_reuse(self) -> None:
        config = _native.ClusterSphereFitConfig(64, 4, 4)
        self.assertEqual(config.max_points, 64)
        self.assertEqual(config.max_spheres, 4)
        self.assertEqual(config.iterations, 4)
        fitter = _native.ClusterSphereFitter(config)
        capacity = fitter.workspace_capacity()
        self.assertEqual(len(capacity), 4)
        self.assertEqual(fitter.config.max_spheres, 4)

        result = fitter.fit(CELL_CENTERS, 0.1, padding=0.01)
        self.assertIsInstance(result, _native.ClusterFitResult)
        self.assertEqual(len(result.spheres), 4)
        self.assertEqual(result.active_count, 4)
        self.assertEqual(len(result.group_cell_counts), 4)
        self.assertEqual(len(result.cell_groups), len(CELL_CENTERS))
        self.assertEqual(sum(result.group_cell_counts), len(CELL_CENTERS))
        for sphere in result.spheres:
            self.assertEqual(len(sphere), 4)
            self.assertGreater(sphere[3], 0.0)
        self.assertTrue(result.cells_are_contained(CELL_CENTERS, 0.1))

        # Steady-state reuse must not grow the preallocated workspace.
        self.assertEqual(fitter.workspace_capacity(), capacity)
        second = fitter.fit(CELL_CENTERS, 0.1, num_spheres=2, padding=0.01)
        self.assertLessEqual(second.active_count, 2)
        self.assertEqual(sum(second.group_cell_counts), len(CELL_CENTERS))

    def test_result_is_read_only(self) -> None:
        fitter = _native.ClusterSphereFitter(_native.ClusterSphereFitConfig(16, 2, 0))
        result = fitter.fit(CELL_CENTERS, 0.1)
        self.assertEqual(result.active_count, 2)
        with self.assertRaises(AttributeError):
            result.spheres = []
        with self.assertRaises(AttributeError):
            result.active_count = 0

    def test_config_and_fit_value_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_points must be between"):
            _native.ClusterSphereFitConfig(0, 4, 4)
        with self.assertRaisesRegex(ValueError, "max_spheres must be between"):
            _native.ClusterSphereFitConfig(16, 0, 4)
        with self.assertRaisesRegex(ValueError, "iterations must be between"):
            _native.ClusterSphereFitConfig(16, 4, 2**31)
        with self.assertRaisesRegex(ValueError, "num_spheres must be between"):
            _native.ClusterMeshFitConfig(0)

        fitter = _native.ClusterSphereFitter(_native.ClusterSphereFitConfig(2, 2, 2))
        with self.assertRaisesRegex(ValueError, "exceed the 2-cell max_points capacity"):
            fitter.fit(CELL_CENTERS, 0.1)
        with self.assertRaisesRegex(ValueError, "num_spheres must be between"):
            fitter.fit(CELL_CENTERS, 0.1, num_spheres=3)
        roomy = _native.ClusterSphereFitter(_native.ClusterSphereFitConfig(16, 4, 2))
        with self.assertRaisesRegex(ValueError, "voxel_size must be positive"):
            roomy.fit(CELL_CENTERS, 0.0)
        with self.assertRaisesRegex(ValueError, "padding must be non-negative"):
            roomy.fit(CELL_CENTERS, 0.1, padding=-1.0)
        with self.assertRaisesRegex(ValueError, "voxel_rotation is not orthonormal"):
            roomy.fit(CELL_CENTERS, 0.1, voxel_rotation=[[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    def test_wrong_python_type_is_type_error(self) -> None:
        fitter = _native.ClusterSphereFitter(_native.ClusterSphereFitConfig(16, 2, 2))
        with self.assertRaisesRegex(TypeError, "expected a 2D numeric sequence"):
            fitter.fit("not cells", 0.1)
        with self.assertRaisesRegex(TypeError, "expected a 2D integer sequence"):
            _native.cluster_fit_mesh(TETRA_VERTICES, "not faces", _native.ClusterMeshFitConfig(2))

    def test_cluster_fit_mesh_result_fields(self) -> None:
        config = _native.ClusterMeshFitConfig(3, iterations=4)
        self.assertEqual(config.num_spheres, 3)
        self.assertEqual(config.iterations, 4)
        self.assertIsNone(config.voxel_size)
        result = _native.cluster_fit_mesh(TETRA_VERTICES, TETRA_FACES, config)
        self.assertIsInstance(result, _native.ClusterMeshFitResult)
        self.assertEqual(len(result.grid), 3)
        self.assertGreater(result.voxel_size, 0.0)
        self.assertTrue(result.cells)
        self.assertIsInstance(result.fit, _native.ClusterFitResult)
        self.assertGreater(result.fit.active_count, 0)
        self.assertTrue(result.fit.cells_are_contained(result.cells, result.voxel_size))

        explicit = _native.ClusterMeshFitConfig(2, iterations=0, voxel_size=0.05)
        refined = _native.cluster_fit_mesh(TETRA_VERTICES, TETRA_FACES, explicit)
        self.assertAlmostEqual(refined.voxel_size, 0.05, places=6)

    def test_cluster_fit_mesh_value_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "must have 3 values"):
            _native.cluster_fit_mesh([[0.0, 0.0]], TETRA_FACES, _native.ClusterMeshFitConfig(2))
        with self.assertRaisesRegex(ValueError, "must have 3 indices"):
            _native.cluster_fit_mesh(
                TETRA_VERTICES, [[0, 1]], _native.ClusterMeshFitConfig(2)
            )
        with self.assertRaisesRegex(ValueError, "voxel_size must be positive and finite"):
            _native.cluster_fit_mesh(
                TETRA_VERTICES,
                TETRA_FACES,
                _native.ClusterMeshFitConfig(2, voxel_size=-0.1),
            )


class NativeSceneThinNamesTest(unittest.TestCase):
    def _voxel_scene(self) -> _native.NativeScene:
        scene = _native.NativeScene(voxel=1, voxels_per_grid=8)
        scene.add_voxel_grid("grid", IDENTITY_POSE, [2, 2, 2], 0.1, [0.5] * 8)
        return scene

    def test_voxel_bounds_and_update_voxel_cells(self) -> None:
        scene = self._voxel_scene()
        bounds = scene.voxel_bounds("grid")
        self.assertEqual(bounds["name"], "grid")
        self.assertEqual(len(bounds["pose"]), 7)
        self.assertEqual(list(bounds["dimensions"]), [0.2, 0.2, 0.2])

        written = scene.update_voxel_cells("grid", [[0, 0, 0], [1, 1, 1]], [1.0, 2.0])
        self.assertEqual(written, 2)
        # The write lands at the flat index the distance sampler reads.
        center = [-0.05, -0.05, -0.05]
        self.assertLessEqual(scene.signed_distance("grid", center), 1.0 + 1e-4)

        with self.assertRaisesRegex(ValueError, "is outside the grid"):
            scene.update_voxel_cells("grid", [[9, 0, 0]], [1.0])
        with self.assertRaisesRegex(ValueError, "must have 3 index values"):
            scene.update_voxel_cells("grid", [[0, 0]], [1.0])
        with self.assertRaisesRegex(ValueError, "expects|feature count"):
            scene.update_voxel_cells("grid", [[0, 0, 0]], [1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "written more than once"):
            scene.update_voxel_cells("grid", [[0, 0, 0], [0, 0, 0]], [1.0, 2.0])

    def test_find_by_name_per_category(self) -> None:
        scene = self._voxel_scene()
        token = scene.find_by_name("voxel", "grid")
        self.assertIsNotNone(token)
        self.assertEqual(scene.obstacle_name(int(token)), "grid")
        self.assertEqual(scene.find_by_name("voxel_grid", "grid"), token)
        self.assertIsNone(scene.find_by_name("mesh", "grid"))
        self.assertIsNone(scene.find_by_name("voxel", "missing"))
        with self.assertRaisesRegex(ValueError, "unknown obstacle kind"):
            scene.find_by_name("not-a-kind", "grid")

    def test_validate_obstacle_pose(self) -> None:
        _native.NativeScene.validate_obstacle_pose("ok", [1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "at or below 1e-6"):
            _native.NativeScene.validate_obstacle_pose("zero", [0.0] * 7)
        with self.assertRaisesRegex(ValueError, "is not finite"):
            _native.NativeScene.validate_obstacle_pose(
                "nan", [float("nan"), 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            )
        with self.assertRaisesRegex(ValueError, "expected 7 pose values"):
            _native.NativeScene.validate_obstacle_pose("short", [0.0, 0.0, 0.0])
        with self.assertRaisesRegex(TypeError, "expected a numeric sequence"):
            _native.NativeScene.validate_obstacle_pose("text", "pose")


class ErrorCategoryTest(unittest.TestCase):
    def test_state_failures_are_runtime_error(self) -> None:
        scene = _native.NativeScene(sphere=1)
        token = scene.add_sphere("ball", IDENTITY_POSE, 0.1)
        scene.remove("ball")
        with self.assertRaisesRegex(RuntimeError, "curobo_py: query obstacle name: stale"):
            scene.obstacle_name(token)
        with self.assertRaisesRegex(RuntimeError, "stale obstacle handle"):
            scene.signed_distance_token(token, [1.0, 0.0, 0.0])
        scene.destroy()
        with self.assertRaisesRegex(RuntimeError, "has been destroyed"):
            scene.names()

    def test_config_failures_stay_value_error(self) -> None:
        scene = _native.NativeScene(sphere=1)
        with self.assertRaisesRegex(ValueError, "already exists"):
            scene.add_sphere("ball", IDENTITY_POSE, 0.1)
            scene.add_sphere("ball", IDENTITY_POSE, 0.1)
        with self.assertRaisesRegex(ValueError, "not found in the scene"):
            scene.update_pose("missing", IDENTITY_POSE)
        with self.assertRaisesRegex(ValueError, "not found in the scene"):
            scene.set_enabled("missing", False)
        with self.assertRaisesRegex(ValueError, "quaternion norm"):
            scene.add_sphere("bad", [0.0] * 7, 0.1)


class MotionPlannerFeasibilityTest(_ContentTestCase):
    def test_check_samples_feasibility(self) -> None:
        planner = MotionPlanner(MotionPlannerCfg.create(robot="franka.yml"))
        try:
            native = planner._native
            dof = len(planner.joint_names)
            default = [float(value) for value in planner.default_joint_state.position]
            samples = [default, [10.0] * dof]
            mask = native.check_samples_feasibility(samples)
            self.assertEqual(len(mask), 2)
            self.assertIsInstance(mask[0], bool)
            self.assertTrue(mask[0])
            self.assertFalse(mask[1])
            self.assertEqual(native.check_samples_feasibility([]), [])

            with_env = native.check_samples_feasibility_with_env(samples, [0, 0])
            self.assertEqual(with_env, mask)
            with self.assertRaises(RuntimeError):
                native.check_samples_feasibility_with_env(samples, [0, 1])
            with self.assertRaises(RuntimeError):
                native.check_samples_feasibility_with_env(samples, [0])

            with self.assertRaisesRegex(ValueError, "one column per joint"):
                native.check_samples_feasibility([default[: dof - 1]])
            with self.assertRaisesRegex(ValueError, "must be finite"):
                native.check_samples_feasibility([[float("nan")] * dof])
            with self.assertRaisesRegex(ValueError, "sample 1 has"):
                native.check_samples_feasibility([default, default[: dof - 1]])
            with self.assertRaisesRegex(TypeError, "expected a 2D numeric sequence"):
                native.check_samples_feasibility("not samples")
            native.destroy()
            with self.assertRaisesRegex(RuntimeError, "has been destroyed"):
                native.check_samples_feasibility([default])
        finally:
            planner.destroy()


if __name__ == "__main__":
    unittest.main()
