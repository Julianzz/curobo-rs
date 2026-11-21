#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export the CPU analytical golden fixtures for the cuRobo Rust port.

The Python cuRobo runtime requires CUDA for most kinematic, optimizer, and
mapper paths, so this exporter writes a *committed analytical* fixture set that
any development machine can verify:

* SE3/quaternion algebra (cuRobo conventions: ``wxyz`` quaternions, metres,
  radians, positive-``w`` normalization, Hamilton product, phi_3 metric).
* URDF-derived Franka FK and geometric Jacobian. The URDF parser (``yourdfpy``)
  is the independent FK reference; the Jacobian is analytic and cross-checked
  against central differences of that FK.
* Analytic sphere/cuboid/capsule/cylinder signed distances in the cuRobo local
  frame conventions (obstacle pose ``[x y z qw qx qy qz]``).
* The clamped cubic B-spline basis used by ``CubicTimingBasis``.
* A deterministic L-BFGS reference on Rosenbrock and a quadratic.
* Synthetic depth/TSDF/ESDF/ICP fixtures for the mapping stack.

The Tier-2 Python-oracle suites (real IK, TrajOpt, planner, RRT, mapper parity)
need a CUDA host and the Python cuRobo runtime. They are recorded ``blocked`` in
the manifest and no fixture is ever written for them. ``--oracle`` probes the
environment and exits 2 with evidence; it never fabricates a fixture.

Every tensor is float32 (indices are int64, masks uint8), generated in float64
and stored little-endian C-order through ``safetensors``. Regeneration is
byte-deterministic for the pinned environment recorded in the manifest.

Tolerances are per fixture. CPU and CUDA backends must match the fixture
tolerance exactly (1x); portable backends (wgpu/Metal/Vulkan) get the 2x
multiplier recorded under ``backend_multipliers``.

Usage::

    python rust/tools/export_golden.py --check
    python rust/tools/export_golden.py --robot franka --out rust/fixtures/golden/franka
    python rust/tools/export_golden.py            # full analytical export
    python rust/tools/export_golden.py --oracle    # CUDA-only oracle path; exit 2 here
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import yaml
from safetensors import safe_open
from safetensors.numpy import save_file
from scipy.interpolate import BSpline
from scipy.optimize import minimize

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO_ROOT / "rust" / "fixtures" / "golden"
GENERATOR_PATH = pathlib.Path(__file__).resolve()
GENERATOR_REPO_PATH = GENERATOR_PATH.relative_to(REPO_ROOT).as_posix()

SCHEMA_VERSION = 1
GENERATOR_VERSION = "1.0.0"
DEFAULT_SEED = 20261121
DEFAULT_DTYPE = "F32"

BACKEND_MULTIPLIERS = {"cpu": 1.0, "cuda": 1.0, "portable": 2.0}
COMPARISON_RULE = (
    "abs(actual - expected) <= multiplier * (atol + rtol * abs(expected)); "
    "any NaN/Inf in actual is a mismatch"
)

JACOBIAN_ROW_ORDER = [
    "linear_x",
    "linear_y",
    "linear_z",
    "angular_x",
    "angular_y",
    "angular_z",
]

ROBOTS: dict[str, dict[str, Any]] = {
    "franka": {
        "config": "curobo/content/configs/robot/franka.yml",
        "urdf": "curobo/content/assets/robot/franka_description/franka_panda.urdf",
        "base_link": "panda_link0",
        "tool_frame": "panda_hand",
        "active_joints": [
            "panda_joint1",
            "panda_joint2",
            "panda_joint3",
            "panda_joint4",
            "panda_joint5",
            "panda_joint6",
            "panda_joint7",
        ],
        "locked_joints": {
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        },
        "link_chain": [
            "panda_link0",
            "panda_link1",
            "panda_link2",
            "panda_link3",
            "panda_link4",
            "panda_link5",
            "panda_link6",
            "panda_link7",
            "panda_link8",
            "panda_hand",
        ],
    },
}

ANALYTICAL_SUITES: dict[str, dict[str, Any]] = {
    "se3_quaternion": {
        "covers": [
            "quaternion normalization (wxyz, positive w)",
            "Hamilton product",
            "quaternion <-> matrix, axis-angle <-> quaternion",
            "phi_3 and axis-angle distance",
            "SE3 compose/inverse",
        ],
    },
    "fk_jacobian_franka": {
        "covers": [
            "URDF chain FK of Franka at five configurations",
            "geometric Jacobian of panda_hand in panda_link0",
            "central-difference Jacobian self-check",
        ],
    },
    "primitive_sdf": {
        "covers": [
            "point to sphere/cuboid/capsule/cylinder signed distance",
            "sphere-sphere clearance and closest points",
            "query-sphere clearance (sdf - query radius)",
            "central-difference gradients",
        ],
    },
    "bspline_basis": {
        "covers": [
            "clamped cubic basis and derivatives 0..3 (CubicTimingBasis layout)",
            "partition of unity and derivative annihilation",
            "curve position/derivative from control points",
        ],
    },
    "lbfgs_rosenbrock": {
        "covers": [
            "deterministic L-BFGS two-loop recursion with Armijo backtracking",
            "quadratic convergence trace",
            "2-D and 4-D Rosenbrock traces and optima",
        ],
    },
    "synthetic_mapper": {
        "covers": [
            "pinhole depth of an analytic plane+sphere scene",
            "analytic TSDF grid with visibility weights",
            "analytic ESDF grid with gradients",
            "seeded point-to-point and point-to-plane ICP",
        ],
    },
}

BLOCKED_SUITES: dict[str, dict[str, Any]] = {
    "ik": {
        "would_export": [
            "IK success poses and joint states",
            "IK failure poses and error metrics",
        ],
        "python_api": "curobo.inverse_kinematics.InverseKinematics.solve_pose",
    },
    "trajopt": {
        "would_export": ["TrajOpt trajectories, costs, and timing"],
        "python_api": "curobo.motion_planner.MotionPlanner.plan_pose",
    },
    "motion_planning": {
        "would_export": ["pose and cspace motion-plan outcomes", "trajectory timing"],
        "python_api": "curobo.motion_planner.MotionPlanner.plan_cspace / plan_pose",
    },
    "rrt": {
        "would_export": ["graph-planner nodes, edges, and seeded paths"],
        "python_api": "curobo.motion_planner.MotionPlanner (graph planner)",
    },
    "mapper": {
        "would_export": ["depth integration traces", "TSDF/ESDF volumes and extracted meshes"],
        "python_api": "curobo.perception mapping APIs",
    },
}
BLOCKED_REASON = (
    "Tier-2 Python-oracle parity requires a CUDA host with the Python cuRobo "
    "runtime (CUDA float32 tensors, CUDA graph paths) and a matching hardware "
    "runner, re-exported through the dedicated parity todo. No oracle fixture "
    "is written until then: the suite is blocked, never approximated."
)
BLOCKED_REQUIRES = ["cuda_host", "curobo_python_runtime"]


@dataclasses.dataclass
class FixtureSpec:
    """One safetensors fixture plus manifest metadata."""

    name: str
    suite: str
    relative_path: str
    description: str
    method: str
    tensors: dict[str, np.ndarray]
    atol: float
    rtol: float
    checks: list[dict[str, float | str]]
    meta: dict[str, Any]
    robot_specific: bool = False


def _f32(value: Any) -> np.ndarray:
    """Return a finite, contiguous float32 array."""
    array = np.ascontiguousarray(np.asarray(value, dtype=np.float32))
    if not np.all(np.isfinite(array)):
        raise ValueError("fixture tensor contains NaN or Inf")
    return array


def _i64(value: Any) -> np.ndarray:
    """Return a contiguous int64 array."""
    return np.ascontiguousarray(np.asarray(value, dtype=np.int64))


def _u8(value: Any) -> np.ndarray:
    """Return a contiguous uint8 array."""
    return np.ascontiguousarray(np.asarray(value, dtype=np.uint8))


def _quat_normalize_wxyz(quaternion: np.ndarray) -> np.ndarray:
    """Normalize a ``wxyz`` quaternion and force a non-negative ``w``.

    Mirrors ``curobo._src.geom.quaternion.normalize_quaternion``: a zero norm is
    treated as 1, and the ``w`` sign (with ``sign(0) -> 1``) canonicalizes the
    quaternion.
    """
    quaternion = np.asarray(quaternion, dtype=np.float64)
    norm = np.sqrt(np.sum(quaternion * quaternion, axis=-1, keepdims=True))
    norm = np.where(norm > 1e-7, norm, np.ones_like(norm))
    normalized = quaternion / norm
    w_sign = np.sign(normalized[..., 0:1])
    w_sign = np.where(w_sign == 0.0, 1.0, w_sign)
    return normalized * w_sign


def _quat_multiply_wxyz(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Hamilton product, matching ``curobo._src.geom.quaternion.quat_multiply``."""
    aw, ax, ay, az = (left[..., i] for i in range(4))
    bw, bx, by, bz = (right[..., i] for i in range(4))
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + bw * ax + ay * bz - by * az,
            aw * by + bw * ay + az * bx - bz * ax,
            aw * bz + bw * az + ax * by - bx * ay,
        ),
        axis=-1,
    )


def _quat_to_matrix_wxyz(quaternion: np.ndarray) -> np.ndarray:
    """Quaternion ``wxyz`` -> rotation matrix, entries fully expanded."""
    r, i, j, k = (np.asarray(quaternion, dtype=np.float64)[..., n] for n in range(4))
    two_s = 2.0 / np.sum(quaternion * quaternion, axis=-1)
    return np.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        axis=-1,
    ).reshape(np.shape(quaternion)[:-1] + (3, 3))


def _matrix_to_quat_wxyz(matrix: np.ndarray) -> np.ndarray:
    """Rotation matrix -> ``wxyz`` quaternion with canonical positive ``w``."""
    matrix = np.asarray(matrix, dtype=np.float64)
    m = matrix.reshape(-1, 3, 3)
    quaternions = np.empty((m.shape[0], 4), dtype=np.float64)
    for index in range(m.shape[0]):
        m00, m01, m02 = m[index, 0]
        m10, m11, m12 = m[index, 1]
        m20, m21, m22 = m[index, 2]
        trace = m00 + m11 + m22
        if trace > 0.0:
            scale = 2.0 * math.sqrt(trace + 1.0)
            quaternions[index] = [
                0.25 * scale,
                (m21 - m12) / scale,
                (m02 - m20) / scale,
                (m10 - m01) / scale,
            ]
        elif m00 > m11 and m00 > m22:
            scale = 2.0 * math.sqrt(1.0 + m00 - m11 - m22)
            quaternions[index] = [
                (m21 - m12) / scale,
                0.25 * scale,
                (m01 + m10) / scale,
                (m02 + m20) / scale,
            ]
        elif m11 > m22:
            scale = 2.0 * math.sqrt(1.0 + m11 - m00 - m22)
            quaternions[index] = [
                (m02 - m20) / scale,
                (m01 + m10) / scale,
                0.25 * scale,
                (m12 + m21) / scale,
            ]
        else:
            scale = 2.0 * math.sqrt(1.0 + m22 - m00 - m11)
            quaternions[index] = [
                (m10 - m01) / scale,
                (m02 + m20) / scale,
                (m12 + m21) / scale,
                0.25 * scale,
            ]
    quaternions = _quat_normalize_wxyz(quaternions)
    output = np.empty(matrix.shape[:-2] + (4,), dtype=np.float64)
    output[...] = quaternions.reshape(matrix.shape[:-2] + (4,))
    return output


def _rotvec_to_quat_wxyz(rotvec: np.ndarray) -> np.ndarray:
    """Axis-angle vector (radians) -> ``wxyz`` rotation quaternion."""
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    safe = np.where(angle > 1e-12, angle, np.ones_like(angle))
    axis = rotvec / safe
    quaternion = np.concatenate(
        (np.cos(angle / 2.0), axis * np.sin(angle / 2.0)), axis=-1
    )
    quaternion = np.where(angle <= 1e-12, np.array([1.0, 0.0, 0.0, 0.0]), quaternion)
    return _quat_normalize_wxyz(quaternion)


def _quat_to_rotvec_wxyz(quaternion: np.ndarray) -> np.ndarray:
    """``wxyz`` quaternion -> axis-angle vector with principal angle in [0, pi]."""
    quaternion = _quat_normalize_wxyz(quaternion)
    vector = quaternion[..., 1:]
    vec_norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(vec_norm, quaternion[..., 0:1])
    axis = np.where(vec_norm > 1e-12, vector / np.where(vec_norm > 1e-12, vec_norm, 1.0), 0.0)
    return axis * angle


def _pose_to_matrix(position: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    """Pose ``[x y z qw qx qy qz]`` -> homogeneous 4x4 matrix."""
    position = np.asarray(position, dtype=np.float64)
    quaternion = np.asarray(quaternion, dtype=np.float64)
    matrix = np.zeros(position.shape[:-1] + (4, 4), dtype=np.float64)
    matrix[..., 3, 3] = 1.0
    matrix[..., :3, 3] = position
    matrix[..., :3, :3] = _quat_to_matrix_wxyz(quaternion)
    return matrix


def _matrix_to_pose(matrix: np.ndarray) -> np.ndarray:
    """Homogeneous 4x4 matrix -> pose ``[x y z qw qx qy qz]``."""
    matrix = np.asarray(matrix, dtype=np.float64)
    return np.concatenate(
        (matrix[..., :3, 3], _matrix_to_quat_wxyz(matrix[..., :3, :3])), axis=-1
    )


def _phi3_distance(goal: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Huynh phi_3 rotation metric, normalized to ``[0, 1]``."""
    goal = _quat_normalize_wxyz(goal)
    current = _quat_normalize_wxyz(current)
    dot = np.clip(np.abs(np.sum(goal * current, axis=-1)), 0.0, 1.0)
    return np.arccos(dot) / (math.pi * 0.5)


def _axis_angle_distance(goal: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Rotation angle of ``goal * current^-1`` in radians."""
    current_conjugate = _quat_normalize_wxyz(current).copy()
    current_conjugate[..., 1:] *= -1.0
    relative = _quat_multiply_wxyz(_quat_normalize_wxyz(goal), current_conjugate)
    return 2.0 * np.arctan2(
        np.linalg.norm(relative[..., 1:], axis=-1), np.abs(relative[..., 0])
    )


def _transform_points(pose: np.ndarray, points_world: np.ndarray) -> np.ndarray:
    """World points -> obstacle local frame for pose ``[x y z qw qx qy qz]``."""
    rotation = _quat_to_matrix_wxyz(np.asarray(pose, dtype=np.float64)[..., 3:])
    translation = np.asarray(pose, dtype=np.float64)[..., :3]
    delta = np.asarray(points_world, dtype=np.float64) - translation
    return np.einsum("...ij,...j->...i", rotation.swapaxes(-1, -2), delta)


def _sphere_sdf(points: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    """Signed distance from a point to a sphere surface (negative inside)."""
    return np.linalg.norm(np.asarray(points) - np.asarray(center), axis=-1) - radius


def _cuboid_sdf(points_local: np.ndarray, dims: np.ndarray) -> np.ndarray:
    """Box SDF matching ``CuboidDataWarp.compute_local_sdf``."""
    half = np.asarray(dims, dtype=np.float64) * 0.5
    q = np.abs(np.asarray(points_local, dtype=np.float64)) - half
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(np.max(q, axis=-1), 0.0)
    return outside + inside


def _capsule_sdf(
    points_local: np.ndarray, base: np.ndarray, tip: np.ndarray, radius: float
) -> np.ndarray:
    """Capsule SDF matching ``CapsuleDataWarp.compute_local_sdf``."""
    points_local = np.asarray(points_local, dtype=np.float64)
    base = np.asarray(base, dtype=np.float64)
    tip = np.asarray(tip, dtype=np.float64)
    axis = tip - base
    length = float(np.linalg.norm(axis))
    unit = axis / length if length > 1e-6 else np.zeros(3, dtype=np.float64)
    t = np.clip((points_local - base) @ unit, 0.0, length) if length > 1e-6 else 0.0
    closest = base + np.outer(t, unit) if length > 1e-6 else base
    return np.linalg.norm(points_local - closest, axis=-1) - radius


def _cylinder_sdf(
    points_local: np.ndarray, radius: float, height: float
) -> np.ndarray:
    """Finite local-Z cylinder SDF matching ``CylinderDataWarp.compute_local_sdf``."""
    points_local = np.asarray(points_local, dtype=np.float64)
    radial_delta = np.linalg.norm(points_local[..., :2], axis=-1) - radius
    axial_delta = np.abs(points_local[..., 2]) - 0.5 * height
    outside = np.sqrt(
        np.maximum(radial_delta, 0.0) ** 2 + np.maximum(axial_delta, 0.0) ** 2
    )
    return outside + np.minimum(np.maximum(radial_delta, axial_delta), 0.0)


def _central_difference_gradient(
    function: Any, points: np.ndarray, step: float = 1e-6
) -> np.ndarray:
    """Central-difference gradient of a scalar field over ``points [K, 3]``."""
    points = np.asarray(points, dtype=np.float64)
    gradient = np.zeros_like(points)
    for axis in range(3):
        delta = np.zeros(3, dtype=np.float64)
        delta[axis] = step
        gradient[:, axis] = (
            function(points + delta) - function(points - delta)
        ) / (2.0 * step)
    return gradient


def _max_abs(*values: Any) -> float:
    """Maximum absolute value across scalar/array inputs."""
    return max(float(np.max(np.abs(np.asarray(value, dtype=np.float64)))) for value in values)


def build_se3_quaternion(seed: int) -> FixtureSpec:
    """SE3 and quaternion algebra fixture in cuRobo conventions."""
    rng = np.random.default_rng(seed)
    rotvecs = np.array(
        [
            [0.35, -0.42, 0.55],
            [1.10, 0.20, -0.30],
            [0.0, 0.0, 0.9],
            [-2.40, 0.05, 0.10],
            [0.05, 1.25, -0.15],
            [0.9, 0.9, 0.9],
            [-0.02, 0.0, 0.02],
            [2.8, -0.3, 0.4],
        ],
        dtype=np.float64,
    )
    quat_a = _rotvec_to_quat_wxyz(rotvecs)
    raw_b = rng.normal(size=(8, 4))
    raw_b[:, 0] = np.abs(raw_b[:, 0]) + 0.2
    quat_b = _quat_normalize_wxyz(raw_b)
    positions_a = rng.uniform(-0.4, 0.4, size=(8, 3))
    positions_b = rng.uniform(-0.2, 0.2, size=(8, 3))
    nonunit = np.array(
        [[2.0, 1.0, 1.0, 1.0], [-1.0, 0.5, 0.2, 0.1], [0.1, -0.2, 0.3, -0.9], [3.0, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )

    product = _quat_multiply_wxyz(quat_a, quat_b)
    matrix = _pose_to_matrix(positions_a, quat_a)
    quat_from_matrix = _matrix_to_quat_wxyz(matrix[..., :3, :3])
    rotvec_back = _quat_to_rotvec_wxyz(quat_a)
    phi3 = _phi3_distance(quat_a, quat_b)
    axis_angle = _axis_angle_distance(quat_a, quat_b)

    pose_a = np.concatenate((positions_a, quat_a), axis=-1)
    pose_b = np.concatenate((positions_b, quat_b), axis=-1)
    matrix_a = _pose_to_matrix(positions_a, quat_a)
    matrix_b = _pose_to_matrix(positions_b, quat_b)
    inverse_a = np.linalg.inv(matrix_a)
    compose = matrix_a @ matrix_b

    orthonormal_error = _max_abs(
        np.einsum("...ji,...jk->...ik", matrix[..., :3, :3], matrix[..., :3, :3])
        - np.eye(3)
    )
    determinant_error = _max_abs(np.linalg.det(matrix[..., :3, :3]) - 1.0)
    roundtrip_error = _max_abs(
        np.abs(np.sum(quat_from_matrix * quat_a, axis=-1)) - 1.0
    )
    rotvec_roundtrip_error = _max_abs(rotvec_back - rotvecs)
    inverse_error = _max_abs((matrix_a @ inverse_a) - np.eye(4))
    compose_error = _max_abs(_pose_to_matrix(_matrix_to_pose(compose)[..., :3], _matrix_to_pose(compose)[..., 3:]) - compose)
    phi3_axis_relation_error = _max_abs(phi3 - axis_angle / math.pi)

    for name, error, limit in (
        ("rotation_orthonormal", orthonormal_error, 1e-12),
        ("rotation_determinant", determinant_error, 1e-12),
        ("quaternion_matrix_roundtrip", roundtrip_error, 1e-12),
        ("rotvec_roundtrip", rotvec_roundtrip_error, 1e-12),
        ("pose_inverse", inverse_error, 1e-12),
        ("pose_matrix_roundtrip", compose_error, 1e-12),
        ("phi3_matches_axis_angle", phi3_axis_relation_error, 1e-12),
    ):
        if error > limit:
            raise AssertionError(f"se3_quaternion check '{name}' failed: {error} > {limit}")

    checks = [
        {"name": "rotation_orthonormal", "max_abs_error": orthonormal_error},
        {"name": "rotation_determinant", "max_abs_error": determinant_error},
        {"name": "quaternion_matrix_roundtrip", "max_abs_error": roundtrip_error},
        {"name": "rotvec_roundtrip", "max_abs_error": rotvec_roundtrip_error},
        {"name": "pose_inverse", "max_abs_error": inverse_error},
        {"name": "pose_matrix_roundtrip", "max_abs_error": compose_error},
        {"name": "phi3_matches_axis_angle", "max_abs_error": phi3_axis_relation_error},
    ]

    return FixtureSpec(
        name="se3_quaternion",
        suite="se3_quaternion",
        relative_path="analytical/se3_quaternion.safetensors",
        description=(
            "SE3 and quaternion reference values in cuRobo conventions: wxyz "
            "quaternions with positive-w normalization, Hamilton product, "
            "quaternion/matrix and axis-angle conversions, phi_3 metric, pose "
            "compose/inverse."
        ),
        method="closed-form numpy float64 reference; no cuRobo runtime and no CUDA",
        tensors={
            "quat_a": _f32(quat_a),
            "quat_b": _f32(quat_b),
            "quat_nonunit": _f32(nonunit),
            "position_a": _f32(positions_a),
            "position_b": _f32(positions_b),
            "rotvec": _f32(rotvecs),
            "pose_a": _f32(pose_a),
            "pose_b": _f32(pose_b),
            "normalized": _f32(_quat_normalize_wxyz(nonunit)),
            "product": _f32(product),
            "matrix": _f32(matrix),
            "matrix_rot": _f32(matrix[..., :3, :3]),
            "quat_from_matrix": _f32(quat_from_matrix),
            "quat_rotvec": _f32(rotvec_back),
            "rotvec_quat": _f32(_rotvec_to_quat_wxyz(rotvecs)),
            "phi3_distance": _f32(phi3),
            "axis_angle_distance": _f32(axis_angle),
            "pose_inverse_a": _f32(_matrix_to_pose(inverse_a)),
            "pose_compose": _f32(_matrix_to_pose(compose)),
        },
        atol=2e-6,
        rtol=1e-6,
        checks=checks,
        meta={
            "quaternion_layout": "wxyz",
            "quaternion_sign_convention": "w >= 0 after normalization",
            "product_normalized": False,
            "phi3_definition": "acos(|dot(q1,q2)|) / (pi/2), i.e. relative axis-angle / pi",
            "storage": "float32",
        },
    )


def _urdf_active_config(
    urdf: Any, values: dict[str, float]
) -> np.ndarray:
    """Map joint values to the parser's actuated-joint order."""
    return np.array(
        [values.get(joint.name, 0.0) for joint in urdf.actuated_joints],
        dtype=np.float64,
    )


def _urdf_link_transforms(
    urdf: Any, base_link: str, link_names: list[str], config: np.ndarray
) -> dict[str, np.ndarray]:
    """FK transforms mapping link coordinates into ``base_link`` coordinates."""
    urdf.update_cfg(config)
    return {
        link: np.asarray(urdf.get_transform(link, base_link), dtype=np.float64)
        for link in link_names
    }


def _franka_configs(robot: dict[str, Any], urdf: Any, seed: int) -> np.ndarray:
    """Five deterministic configurations inside the URDF joint limits."""
    limits = {
        joint.name: (float(joint.limit.lower), float(joint.limit.upper))
        for joint in urdf.robot.joints
        if joint.name in robot["active_joints"]
    }
    lower = np.array([limits[name][0] for name in robot["active_joints"]], dtype=np.float64)
    upper = np.array([limits[name][1] for name in robot["active_joints"]], dtype=np.float64)
    span = upper - lower
    rng = np.random.default_rng(np.random.SeedSequence([seed, 41]))
    default = np.array([0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8], dtype=np.float64)
    zero = np.zeros(7, dtype=np.float64)
    random_a = lower + span * rng.uniform(0.15, 0.85, size=7)
    random_b = lower + span * rng.uniform(0.10, 0.90, size=7)
    reach = np.array([0.35, -0.85, 0.45, -2.05, 0.30, 1.95, 0.55], dtype=np.float64)
    return np.stack((default, zero, random_a, random_b, reach), axis=0)


def build_fk_jacobian(robot_name: str, seed: int) -> FixtureSpec:
    """URDF-derived Franka FK and geometric Jacobian fixture."""
    import yourdfpy

    robot = ROBOTS[robot_name]
    urdf_path = REPO_ROOT / robot["urdf"]
    if not urdf_path.exists():
        raise FileNotFoundError(f"URDF not found: {urdf_path}")
    urdf = yourdfpy.URDF.load(
        str(urdf_path),
        load_meshes=False,
        build_scene_graph=True,
        build_collision_scene_graph=False,
    )
    configs = _franka_configs(robot, urdf, seed)
    locked = dict(robot["locked_joints"])
    base_link = robot["base_link"]
    tool_frame = robot["tool_frame"]
    link_names = list(robot["link_chain"])

    joint_by_name = {joint.name: joint for joint in urdf.robot.joints}
    limits = {
        name: (float(joint_by_name[name].limit.lower), float(joint_by_name[name].limit.upper))
        for name in robot["active_joints"]
    }
    lower = np.array([limits[name][0] for name in robot["active_joints"]], dtype=np.float64)
    upper = np.array([limits[name][1] for name in robot["active_joints"]], dtype=np.float64)

    def joint_values(q: np.ndarray) -> dict[str, float]:
        values = dict(locked)
        values.update({name: float(value) for name, value in zip(robot["active_joints"], q)})
        return values

    def fk_matrices(q: np.ndarray) -> dict[str, np.ndarray]:
        config = _urdf_active_config(urdf, joint_values(q))
        return _urdf_link_transforms(urdf, base_link, link_names, config)

    def hand_matrix(q: np.ndarray) -> np.ndarray:
        return fk_matrices(q)[tool_frame]

    def analytic_jacobian(q: np.ndarray, hand: np.ndarray) -> np.ndarray:
        transforms = fk_matrices(q)
        jacobian = np.zeros((6, len(robot["active_joints"])), dtype=np.float64)
        hand_position = hand[:3, 3]
        for column, name in enumerate(robot["active_joints"]):
            joint = joint_by_name[name]
            child_transform = transforms[joint.child]
            axis = np.asarray(joint.axis, dtype=np.float64)
            axis_base = child_transform[:3, :3] @ axis
            axis_base = axis_base / np.linalg.norm(axis_base)
            joint_origin = child_transform[:3, 3]
            jacobian[:3, column] = np.cross(axis_base, hand_position - joint_origin)
            jacobian[3:, column] = axis_base
        return jacobian

    def finite_difference_jacobian(q: np.ndarray, step: float = 1e-6) -> np.ndarray:
        jacobian = np.zeros((6, len(q)), dtype=np.float64)
        for column in range(len(q)):
            plus = q.copy()
            minus = q.copy()
            plus[column] += step
            minus[column] -= step
            hand_plus = hand_matrix(plus)
            hand_minus = hand_matrix(minus)
            jacobian[:3, column] = (
                hand_plus[:3, 3] - hand_minus[:3, 3]
            ) / (2.0 * step)
            relative = hand_plus[:3, :3] @ hand_minus[:3, :3].T
            jacobian[3:, column] = _quat_to_rotvec_wxyz(_matrix_to_quat_wxyz(relative)) / (
                2.0 * step
            )
        return jacobian

    link_poses = np.zeros((len(configs), len(link_names), 7), dtype=np.float64)
    jacobians = np.zeros((len(configs), 6, len(robot["active_joints"])), dtype=np.float64)
    jacobians_fd = np.zeros_like(jacobians)
    jacobian_error = 0.0
    for row, q in enumerate(configs):
        transforms = fk_matrices(q)
        for index, link in enumerate(link_names):
            link_poses[row, index] = _matrix_to_pose(transforms[link])
        hand = transforms[tool_frame]
        jacobians[row] = analytic_jacobian(q, hand)
        jacobians_fd[row] = finite_difference_jacobian(q)
        jacobian_error = max(jacobian_error, _max_abs(jacobians[row] - jacobians_fd[row]))

    identity_error = _max_abs(fk_matrices(configs[0])[base_link] - np.eye(4))
    tool_error = _max_abs(link_poses[:, -1] - link_poses[:, link_names.index(tool_frame)])
    for name, error, limit in (
        ("base_link_identity", identity_error, 1e-12),
        ("tool_pose_is_hand_link", tool_error, 0.0),
        ("analytic_jacobian_matches_finite_difference", jacobian_error, 5e-8),
    ):
        if error > limit:
            raise AssertionError(f"fk_jacobian check '{name}' failed: {error} > {limit}")

    with (REPO_ROOT / robot["config"]).open() as handle:
        robot_config = yaml.safe_load(handle)
    default_joint_positions = np.asarray(
        robot_config["robot_cfg"]["kinematics"]["cspace"]["default_joint_position"],
        dtype=np.float64,
    )

    checks: list[dict[str, float | str]] = [
        {"name": "base_link_identity", "max_abs_error": identity_error},
        {"name": "tool_pose_is_hand_link", "max_abs_error": tool_error},
        {
            "name": "analytic_jacobian_matches_finite_difference",
            "max_abs_error": jacobian_error,
        },
    ]

    return FixtureSpec(
        name=f"fk_jacobian_{robot_name}",
        suite=f"fk_jacobian_{robot_name}",
        relative_path=f"{robot_name}/fk_jacobian.safetensors",
        description=(
            f"URDF-derived FK of {robot_name} at five configurations, expressed in "
            f"{base_link}, plus the geometric Jacobian (rows linear xyz then "
            f"angular xyz) of {tool_frame} in {base_link}. The Jacobian is "
            "cross-checked against central differences of the same URDF FK."
        ),
        method=(
            "yourdfpy URDF forward kinematics (float64); analytic joint-axis "
            "geometric Jacobian validated against a 1e-6 central difference of "
            "the URDF FK; no cuRobo runtime and no CUDA"
        ),
        tensors={
            "q": _f32(configs),
            "link_poses": _f32(link_poses),
            "tool_pose": _f32(link_poses[:, link_names.index(tool_frame)]),
            "jacobian": _f32(jacobians),
            "jacobian_fd": _f32(jacobians_fd),
            "joint_lower": _f32(lower),
            "joint_upper": _f32(upper),
            "default_joint_positions": _f32(default_joint_positions),
        },
        atol=1e-5,
        rtol=1e-5,
        checks=checks,
        meta={
            "robot": robot_name,
            "base_link": base_link,
            "tool_frame": tool_frame,
            "joint_names": list(robot["active_joints"]),
            "joint_types": ["revolute"] * len(robot["active_joints"]),
            "locked_joints": locked,
            "link_names": link_names,
            "link_pose_layout": "x y z qw qx qy qz",
            "jacobian_row_order": JACOBIAN_ROW_ORDER,
            "jacobian_fd_step": 1e-6,
            "configs": ["default", "zero", "random_a", "random_b", "reach"],
            "config_seed": seed,
        },
        robot_specific=True,
    )


def build_primitive_sdf(seed: int) -> FixtureSpec:
    """Analytic sphere/cuboid/capsule/cylinder signed-distance fixture."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))

    sphere_centers = np.array(
        [[0.1, 0.2, 0.3], [0.0, 0.0, 0.0], [-0.2, 0.1, 0.05], [0.5, 0.1, -0.2]],
        dtype=np.float64,
    )
    sphere_radii = np.array([0.15, 0.2, 0.1, 0.05], dtype=np.float64)
    sphere_points = np.stack(
        (
            sphere_centers[3] + [0.26, 0.0, 0.0],
            sphere_centers[0] + [0.03, -0.02, 0.01],
            sphere_centers[1] + [0.2, 0.0, 0.0],
            sphere_centers[2] + rng.normal(size=3) * 0.05,
            sphere_centers[3] + rng.normal(size=3) * 0.03,
            sphere_centers[0] + rng.normal(size=3) * 0.08,
        ),
        axis=0,
    )

    cuboid_dims = np.array(
        [[0.4, 0.3, 0.2], [0.2, 0.6, 0.1], [0.5, 0.25, 0.3], [0.1, 0.1, 0.1]],
        dtype=np.float64,
    )
    cuboid_poses = np.array(
        [
            [0.1, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.1, 0.1, 0.9238795, 0.0, 0.0, 0.3826834],
            [-0.1, 0.05, 0.0, 0.8660254, 0.0, 0.5, 0.0],
            [0.2, -0.1, 0.15, 0.9689124, 0.0, 0.1736482, 0.1736482],
        ],
        dtype=np.float64,
    )
    cuboid_rotations = [
        _quat_to_matrix_wxyz(_quat_normalize_wxyz(cuboid_poses[index, 3:]))
        for index in range(4)
    ]
    cuboid_locals = []
    for index in range(4):
        half = cuboid_dims[index] * 0.5
        cuboid_locals.append(
            np.array(
                [
                    [0.011, 0.004, -0.003],
                    [half[0] + 0.05, 0.0, 0.0],
                    [0.0, -(half[1] + 0.04), 0.0],
                    [0.0, 0.0, half[2] + 0.03],
                    [-half[0] + 0.02, half[1] - 0.06, 0.0],
                    [half[0] + 0.03, half[1] + 0.03, half[2] + 0.03],
                    [0.0, 0.0, half[2] - 0.01],
                    [-half[0] + 0.01, 0.0, half[2] + 0.02],
                ],
                dtype=np.float64,
            )
        )
    cuboid_points = []
    cuboid_expected_local = []
    for offset_index in range(8):
        for index in range(4):
            local = cuboid_locals[index][offset_index]
            cuboid_points.append(
                local @ cuboid_rotations[index].T + cuboid_poses[index, :3]
            )
            cuboid_expected_local.append(local)
    cuboid_points = np.stack(cuboid_points, axis=0)

    capsule_poses = np.array(
        [
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.05, 0.0, 0.1, 0.9848078, 0.0, 0.0, 0.1736482],
            [-0.1, 0.05, 0.0, 0.8660254, 0.4, 0.0, 0.3],
            [0.15, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    capsule_base = np.array(
        [[-0.3, 0.0, 0.0], [0.0, 0.0, -0.25], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
        dtype=np.float64,
    )
    capsule_tip = np.array(
        [[0.3, 0.0, 0.0], [0.0, 0.0, 0.25], [0.4, 0.4, 0.2], [0.1, 0.0, 0.0]],
        dtype=np.float64,
    )
    capsule_radii = np.array([0.2, 0.12, 0.15, 0.2], dtype=np.float64)
    capsule_rotations = [
        _quat_to_matrix_wxyz(_quat_normalize_wxyz(capsule_poses[index, 3:]))
        for index in range(4)
    ]
    capsule_locals = []
    for index in range(4):
        axis = capsule_tip[index] - capsule_base[index]
        length = np.linalg.norm(axis)
        axis_unit = axis / length if length > 1e-6 else np.array([0.0, 0.0, 1.0])
        side = np.cross(axis_unit, np.array([0.0, 1.0, 0.0]))
        if np.linalg.norm(side) < 1e-6:
            side = np.cross(axis_unit, np.array([1.0, 0.0, 0.0]))
        side = side / np.linalg.norm(side)
        capsule_locals.append(
            np.stack(
                (
                    capsule_base[index] + side * (capsule_radii[index] + 0.05),
                    capsule_tip[index] + axis_unit * (capsule_radii[index] + 0.04),
                    capsule_base[index] - axis_unit * (capsule_radii[index] + 0.03),
                    capsule_base[index] + axis_unit * (0.5 * length) + side * 0.015,
                    capsule_base[index] + axis_unit * (0.5 * length) + side * 0.02,
                    capsule_base[index] + side * (capsule_radii[index] - 0.02),
                ),
                axis=0,
            )
        )
    capsule_points = []
    capsule_expected_local = []
    for offset_index in range(6):
        for index in range(4):
            local = capsule_locals[index][offset_index]
            capsule_points.append(
                local @ capsule_rotations[index].T + capsule_poses[index, :3]
            )
            capsule_expected_local.append(local)
    capsule_points = np.stack(capsule_points, axis=0)

    cylinder_poses = np.array(
        [
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.1, -0.05, 0.1, 0.9659258, 0.2588190, 0.0, 0.0],
            [-0.1, 0.1, -0.05, 0.9063078, 0.0, 0.4226183, 0.0],
            [0.2, 0.0, 0.15, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    cylinder_radii = np.array([0.2, 0.12, 0.18, 0.1], dtype=np.float64)
    cylinder_heights = np.array([1.0, 0.5, 0.7, 0.3], dtype=np.float64)
    cylinder_rotations = [
        _quat_to_matrix_wxyz(_quat_normalize_wxyz(cylinder_poses[index, 3:]))
        for index in range(4)
    ]
    cylinder_locals = []
    for index in range(4):
        radius = cylinder_radii[index]
        half_height = 0.5 * cylinder_heights[index]
        cylinder_locals.append(
            np.array(
                [
                    [radius + 0.05, 0.0, 0.0],
                    [0.0, 0.0, half_height + 0.04],
                    [0.0, 0.0, -(half_height + 0.03)],
                    [0.015, 0.0, 0.0],
                    [radius - 0.02, 0.0, 0.0],
                    [radius + 0.03, 0.0, half_height + 0.03],
                ],
                dtype=np.float64,
            )
        )
    cylinder_points = []
    cylinder_expected_local = []
    for offset_index in range(6):
        for index in range(4):
            local = cylinder_locals[index][offset_index]
            cylinder_points.append(
                local @ cylinder_rotations[index].T + cylinder_poses[index, :3]
            )
            cylinder_expected_local.append(local)
    cylinder_points = np.stack(cylinder_points, axis=0)

    sphere_sphere_centers = np.array(
        [
            [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]],
            [[0.1, 0.2, 0.0], [0.1, 0.2, 0.6]],
            [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]],
            [[0.2, 0.0, 0.1], [0.2, 0.0, 0.1]],
            [[0.0, 0.0, 0.0], [0.0, 0.5, 0.0]],
        ],
        dtype=np.float64,
    )
    sphere_sphere_radii = np.array(
        [[0.2, 0.25], [0.15, 0.1], [0.25, 0.2], [0.1, 0.05], [0.3, 0.3]],
        dtype=np.float64,
    )
    separations = np.empty(5, dtype=np.float64)
    closest_a = np.empty((5, 3), dtype=np.float64)
    closest_b = np.empty((5, 3), dtype=np.float64)
    for index in range(5):
        center_a, center_b = sphere_sphere_centers[index]
        delta = center_b - center_a
        distance = np.linalg.norm(delta)
        direction = delta / distance if distance > 1e-9 else np.array([1.0, 0.0, 0.0])
        separations[index] = distance - sphere_sphere_radii[index].sum()
        closest_a[index] = center_a + direction * sphere_sphere_radii[index, 0]
        closest_b[index] = center_b - direction * sphere_sphere_radii[index, 1]

    def point_sphere_sdf(points: np.ndarray) -> np.ndarray:
        return np.array(
            [
                _sphere_sdf(points[index], sphere_centers[index % 4], sphere_radii[index % 4])
                for index in range(points.shape[0])
            ]
        )

    sphere_gradient = _central_difference_gradient(point_sphere_sdf, sphere_points)

    def point_cuboid_sdf(points: np.ndarray) -> np.ndarray:
        return np.array(
            [
                _cuboid_sdf(
                    _transform_points(cuboid_poses[index % 4], points[index : index + 1]),
                    cuboid_dims[index % 4],
                )[0]
                for index in range(points.shape[0])
            ]
        )

    cuboid_gradient = _central_difference_gradient(point_cuboid_sdf, cuboid_points)

    def point_capsule_sdf(points: np.ndarray) -> np.ndarray:
        return np.array(
            [
                _capsule_sdf(
                    _transform_points(capsule_poses[index % 4], points[index : index + 1]),
                    capsule_base[index % 4],
                    capsule_tip[index % 4],
                    capsule_radii[index % 4],
                )[0]
                for index in range(points.shape[0])
            ]
        )

    capsule_gradient = _central_difference_gradient(point_capsule_sdf, capsule_points)

    def point_cylinder_sdf(points: np.ndarray) -> np.ndarray:
        return np.array(
            [
                _cylinder_sdf(
                    _transform_points(cylinder_poses[index % 4], points[index : index + 1]),
                    cylinder_radii[index % 4],
                    cylinder_heights[index % 4],
                )[0]
                for index in range(points.shape[0])
            ]
        )

    cylinder_gradient = _central_difference_gradient(point_cylinder_sdf, cylinder_points)

    query_radii = np.resize(
        np.array([0.10, 0.05, 0.08], dtype=np.float64), capsule_points.shape[0]
    )
    capsule_clearance = point_capsule_sdf(capsule_points) - query_radii

    sdf_sphere = point_sphere_sdf(sphere_points)
    sdf_cuboid = point_cuboid_sdf(cuboid_points)
    sdf_capsule = point_capsule_sdf(capsule_points)
    sdf_cylinder = point_cylinder_sdf(cylinder_points)

    gradient_norm_error = _max_abs(
        np.linalg.norm(sphere_gradient, axis=-1) - 1.0,
        np.linalg.norm(cuboid_gradient, axis=-1) - 1.0,
        np.linalg.norm(capsule_gradient, axis=-1) - 1.0,
        np.linalg.norm(cylinder_gradient, axis=-1) - 1.0,
    )
    closest_surface_error = _max_abs(
        _sphere_sdf(closest_a, sphere_sphere_centers[:, 0], sphere_sphere_radii[:, 0]),
        _sphere_sdf(closest_b, sphere_sphere_centers[:, 1], sphere_sphere_radii[:, 1]),
    )
    primitive_three = np.flatnonzero(np.arange(capsule_points.shape[0]) % 4 == 3)
    zero_length_points_local = _transform_points(capsule_poses[3], capsule_points[primitive_three])
    sphere_equivalence_error = _max_abs(
        _capsule_sdf(
            zero_length_points_local, capsule_base[3], capsule_tip[3], capsule_radii[3]
        )
        - _sphere_sdf(zero_length_points_local, capsule_base[3], capsule_radii[3])
    )
    local_roundtrip_error = _max_abs(
        np.stack(
            [
                _transform_points(cuboid_poses[index % 4], cuboid_points[index : index + 1])[0]
                for index in range(cuboid_points.shape[0])
            ]
        )
        - np.stack(cuboid_expected_local),
        np.stack(
            [
                _transform_points(capsule_poses[index % 4], capsule_points[index : index + 1])[0]
                for index in range(capsule_points.shape[0])
            ]
        )
        - np.stack(capsule_expected_local),
        np.stack(
            [
                _transform_points(cylinder_poses[index % 4], cylinder_points[index : index + 1])[0]
                for index in range(cylinder_points.shape[0])
            ]
        )
        - np.stack(cylinder_expected_local),
    )
    if gradient_norm_error > 1e-5:
        raise AssertionError(
            f"primitive_sdf gradient norm self-check failed: {gradient_norm_error} > 1e-5"
        )
    if local_roundtrip_error > 1e-12:
        raise AssertionError(
            "primitive_sdf world-to-local roundtrip failed: "
            f"{local_roundtrip_error} > 1e-12 (pose layout must be x y z qw qx qy qz)"
        )
    if closest_surface_error > 1e-12:
        raise AssertionError(
            "primitive_sdf sphere-sphere closest points are off surface: "
            f"{closest_surface_error}"
        )
    if sphere_equivalence_error > 1e-12:
        raise AssertionError(
            "primitive_sdf zero-length capsule self-check failed: "
            f"{sphere_equivalence_error}"
        )

    checks: list[dict[str, float | str]] = [
        {"name": "gradient_norm_is_unit", "max_abs_error": gradient_norm_error},
        {"name": "sphere_sphere_closest_points_on_surface", "max_abs_error": closest_surface_error},
        {"name": "zero_length_capsule_is_sphere", "max_abs_error": sphere_equivalence_error},
        {"name": "local_frame_roundtrip", "max_abs_error": local_roundtrip_error},
    ]

    return FixtureSpec(
        name="primitive_sdf",
        suite="primitive_sdf",
        relative_path="analytical/primitive_sdf.safetensors",
        description=(
            "Analytic signed distances and central-difference gradients for "
            "point-vs-sphere/cuboid/capsule/cylinder, sphere-sphere clearance "
            "with closest points, and query-sphere clearance (sdf - radius). "
            "Obstacle frames follow cuRobo pose [x y z qw qx qy qz]."
        ),
        method=(
            "closed-form local-frame SDFs matching the cuRobo capsule, cylinder, "
            "and cuboid formulas; gradients by 1e-6 central differences in float64"
        ),
        tensors={
            "sphere_centers": _f32(sphere_centers),
            "sphere_radii": _f32(sphere_radii),
            "sphere_points": _f32(sphere_points),
            "sphere_sdf": _f32(sdf_sphere),
            "sphere_gradient": _f32(sphere_gradient),
            "cuboid_dims": _f32(cuboid_dims),
            "cuboid_poses": _f32(cuboid_poses),
            "cuboid_points": _f32(cuboid_points),
            "cuboid_sdf": _f32(sdf_cuboid),
            "cuboid_gradient": _f32(cuboid_gradient),
            "capsule_poses": _f32(capsule_poses),
            "capsule_base": _f32(capsule_base),
            "capsule_tip": _f32(capsule_tip),
            "capsule_radii": _f32(capsule_radii),
            "capsule_points": _f32(capsule_points),
            "capsule_sdf": _f32(sdf_capsule),
            "capsule_gradient": _f32(capsule_gradient),
            "cylinder_poses": _f32(cylinder_poses),
            "cylinder_radii": _f32(cylinder_radii),
            "cylinder_heights": _f32(cylinder_heights),
            "cylinder_points": _f32(cylinder_points),
            "cylinder_sdf": _f32(sdf_cylinder),
            "cylinder_gradient": _f32(cylinder_gradient),
            "sphere_sphere_centers": _f32(sphere_sphere_centers),
            "sphere_sphere_radii": _f32(sphere_sphere_radii),
            "sphere_sphere_separation": _f32(separations),
            "sphere_sphere_closest_a": _f32(closest_a),
            "sphere_sphere_closest_b": _f32(closest_b),
            "query_radius": _f32(query_radii),
            "capsule_query_clearance": _f32(capsule_clearance),
        },
        atol=2e-6,
        rtol=1e-6,
        checks=checks,
        meta={
            "sdf_sign": "negative inside, positive outside",
            "pose_layout": "x y z qw qx qy qz",
            "cuboid_dims": "full extents [x y z]",
            "cylinder_frame": "finite cylinder centered at the local origin, axis = local +Z, height full",
            "capsule_frame": "segment base..tip in the local frame",
            "point_indexing": "query i uses primitive i % primitive_count",
            "gradient_method": "central difference, step 1e-6, float64",
            "sphere_sphere_separation": "|c1-c2| - r1 - r2",
        },
    )


def build_bspline_basis(seed: int) -> FixtureSpec:
    """Clamped cubic B-spline basis fixture for ``CubicTimingBasis``."""
    count = 16
    degree = 3
    breaks = np.linspace(0.0, 1.0, count - 2)
    knots = np.r_[np.zeros(degree), breaks, np.ones(degree)]
    # Fixtures store float32: evaluate with the stored knot values so a consumer that
    # reads the `knots` tensor reproduces `basis` instead of diverging from the
    # float64 knots (the third derivative scales as 1/h^3 with knot rounding).
    knots = np.asarray(knots, dtype=np.float32).astype(np.float64)
    spline = BSpline(knots, np.eye(count), degree)
    samples = np.linspace(0.0, 1.0, 65)
    basis = np.stack([spline(samples, nu=order) for order in range(4)], axis=0)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 13]))
    control_points = rng.uniform(-0.4, 0.4, size=(count, 3))
    curve = basis[0] @ control_points
    curve_derivative = basis[1] @ control_points

    step = 1e-6
    finite_difference_derivative = (
        spline(samples + step) @ control_points - spline(samples - step) @ control_points
    ) / (2.0 * step)
    partition_error = _max_abs(np.sum(basis[0], axis=-1) - 1.0)
    derivative_sum_error = _max_abs(
        np.sum(basis[1], axis=-1),
        np.sum(basis[2], axis=-1),
        np.sum(basis[3], axis=-1),
    )
    curve_derivative_error = _max_abs(curve_derivative - finite_difference_derivative)
    for name, error, limit in (
        ("partition_of_unity", partition_error, 1e-9),
        ("derivative_sum_zero", derivative_sum_error, 1e-9),
        ("curve_derivative_matches_finite_difference", curve_derivative_error, 1e-8),
    ):
        if error > limit:
            raise AssertionError(f"bspline_basis check '{name}' failed: {error} > {limit}")

    checks: list[dict[str, float | str]] = [
        {"name": "partition_of_unity", "max_abs_error": partition_error},
        {"name": "derivative_sum_zero", "max_abs_error": derivative_sum_error},
        {
            "name": "curve_derivative_matches_finite_difference",
            "max_abs_error": curve_derivative_error,
        },
    ]

    return FixtureSpec(
        name="bspline_basis",
        suite="bspline_basis",
        relative_path="analytical/bspline_basis.safetensors",
        description=(
            "Clamped cubic B-spline basis with the CubicTimingBasis knot layout, "
            "derivatives 0..3 at 65 parameters, plus a curve and its derivative "
            "from 16 control points."
        ),
        method=(
            "scipy.interpolate.BSpline with an identity coefficient matrix "
            "(float64), matching curobo CubicTimingBasis; derivatives checked "
            "against a 1e-6 central difference"
        ),
        tensors={
            "knots": _f32(knots),
            "sample_parameters": _f32(samples),
            "basis": _f32(basis),
            "basis_derivative_1": _f32(basis[1]),
            "basis_derivative_2": _f32(basis[2]),
            "basis_derivative_3": _f32(basis[3]),
            "control_points": _f32(control_points),
            "curve": _f32(curve),
            "curve_derivative": _f32(curve_derivative),
        },
        atol=2e-6,
        rtol=1e-6,
        checks=checks,
        meta={
            "degree": degree,
            "coefficient_count": count,
            "knots": [round(float(value), 12) for value in knots],
            "sample_count": int(samples.size),
            "basis_shape": "[4, sample_count, coefficient_count]",
            "basis_order": "derivative order 0..3",
            "domain": [0.0, 1.0],
            "knots_precision": (
                "float32 values stored in the knots tensor; the basis was evaluated "
                "with exactly these values so consumers reproduce it"
            ),
            "layout_reference": "curobo/_src/trajectory/timeopt/timeopt_basis.py:CubicTimingBasis",
        },
    )


def _rosenbrock(x: np.ndarray) -> float:
    """Generalized Rosenbrock function (minimum 0 at all ones)."""
    x = np.asarray(x, dtype=np.float64)
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def _rosenbrock_gradient(x: np.ndarray) -> np.ndarray:
    """Analytic gradient of :func:`_rosenbrock`."""
    x = np.asarray(x, dtype=np.float64)
    gradient = np.zeros_like(x)
    gradient[:-1] += -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2.0 * (1.0 - x[:-1])
    gradient[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
    return gradient


def _quadratic(
    x: np.ndarray, matrix: np.ndarray, vector: np.ndarray
) -> float:
    """Quadratic ``0.5 x^T A x - b^T x`` with known minimizer."""
    return float(0.5 * x @ matrix @ x - vector @ x)


def _quadratic_gradient(
    x: np.ndarray, matrix: np.ndarray, vector: np.ndarray
) -> np.ndarray:
    """Gradient of :func:`_quadratic`."""
    return matrix @ x - vector


def _lbfgs_two_loop(
    gradient: np.ndarray, history: list[tuple[np.ndarray, np.ndarray, float]]
) -> np.ndarray:
    """Two-loop recursion with an identity initial Hessian."""
    q = gradient.copy()
    alphas: list[float] = []
    for step, change, rho in reversed(history):
        alpha = rho * float(step @ q)
        q = q - alpha * change
        alphas.append(alpha)
    r = q
    for (step, change, rho), alpha in zip(history, reversed(alphas)):
        beta = rho * float(change @ r)
        r = r + step * (alpha - beta)
    return -r


def _lbfgs_trace(
    function: Any,
    gradient_function: Any,
    x0: np.ndarray,
    memory: int = 5,
    max_iterations: int = 100,
    gradient_tolerance: float = 1e-8,
    armijo_c1: float = 1e-4,
    shrink: float = 0.5,
    max_trials: int = 40,
) -> dict[str, np.ndarray]:
    """Deterministic L-BFGS trace used as the standalone optimizer reference."""
    x = np.asarray(x0, dtype=np.float64).copy()
    gradient = gradient_function(x)
    history: list[tuple[np.ndarray, np.ndarray, float]] = []
    x_trace = [x.copy()]
    f_trace = [function(x)]
    g_trace = [gradient.copy()]
    alpha_trace: list[float] = []
    direction_trace: list[np.ndarray] = []
    iterations = 0
    for iteration in range(max_iterations):
        if np.max(np.abs(gradient)) <= gradient_tolerance:
            break
        direction = _lbfgs_two_loop(gradient, history)
        slope = float(gradient @ direction)
        if slope >= 0.0:
            direction = -gradient
            slope = float(gradient @ direction)
        alpha = 1.0
        accepted = False
        for _ in range(max_trials):
            candidate = x + alpha * direction
            if function(candidate) <= function(x) + armijo_c1 * alpha * slope:
                accepted = True
                break
            alpha *= shrink
        if not accepted:
            break
        step = alpha * direction
        x_new = x + step
        gradient_new = gradient_function(x_new)
        change = gradient_new - gradient
        if float(step @ change) > 1e-14:
            history.append((step, change, 1.0 / float(change @ step)))
            if len(history) > memory:
                history.pop(0)
        x = x_new
        gradient = gradient_new
        x_trace.append(x.copy())
        f_trace.append(function(x))
        g_trace.append(gradient.copy())
        alpha_trace.append(alpha)
        direction_trace.append(direction.copy())
        iterations += 1
    return {
        "x_trace": np.stack(x_trace, axis=0),
        "f_trace": np.asarray(f_trace, dtype=np.float64),
        "g_trace": np.stack(g_trace, axis=0),
        "alpha_trace": np.asarray(alpha_trace, dtype=np.float64),
        "direction_trace": np.stack(direction_trace, axis=0) if direction_trace else np.zeros((0, x.size)),
        "iterations": np.asarray([iterations], dtype=np.int64),
        "final_x": x.copy(),
    }


def build_lbfgs_rosenbrock(seed: int) -> FixtureSpec:
    """Deterministic L-BFGS reference on Rosenbrock and a quadratic."""
    del seed
    settings = {
        "algorithm": "L-BFGS two-loop recursion",
        "memory": 5,
        "max_iterations": 150,
        "gradient_tolerance_inf_norm": 1e-8,
        "line_search": {
            "type": "armijo_backtracking",
            "c1": 1e-4,
            "initial_step": 1.0,
            "shrink_factor": 0.5,
            "max_trials": 40,
        },
        "initial_hessian": "identity (gamma = 1, no curvature scaling)",
    }

    quadratic_matrix = np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float64)
    quadratic_vector = np.array([1.0, 2.0], dtype=np.float64)
    quadratic_x0 = np.array([0.0, 0.0], dtype=np.float64)
    quadratic_trace = _lbfgs_trace(
        lambda x: _quadratic(x, quadratic_matrix, quadratic_vector),
        lambda x: _quadratic_gradient(x, quadratic_matrix, quadratic_vector),
        quadratic_x0,
        max_iterations=20,
        gradient_tolerance=1e-10,
    )
    quadratic_reference = np.linalg.solve(quadratic_matrix, quadratic_vector)

    rosenbrock_2d = _lbfgs_trace(
        _rosenbrock,
        _rosenbrock_gradient,
        np.array([-1.2, 1.0], dtype=np.float64),
        max_iterations=settings["max_iterations"],
    )
    rosenbrock_2d_scipy = minimize(
        _rosenbrock,
        np.array([-1.2, 1.0], dtype=np.float64),
        jac=_rosenbrock_gradient,
        method="L-BFGS-B",
        options={"gtol": 1e-10, "ftol": 1e-16, "maxiter": 2000},
    )
    rosenbrock_4d = _lbfgs_trace(
        _rosenbrock,
        _rosenbrock_gradient,
        np.array([-1.2, 1.0, 1.0, 1.0], dtype=np.float64),
        max_iterations=settings["max_iterations"],
    )
    rosenbrock_4d_scipy = minimize(
        _rosenbrock,
        np.array([-1.2, 1.0, 1.0, 1.0], dtype=np.float64),
        jac=_rosenbrock_gradient,
        method="L-BFGS-B",
        options={"gtol": 1e-10, "ftol": 1e-16, "maxiter": 3000},
    )

    quadratic_error = _max_abs(quadratic_trace["final_x"] - quadratic_reference)
    rosenbrock_2d_error = _max_abs(rosenbrock_2d["final_x"] - rosenbrock_2d_scipy.x)
    rosenbrock_4d_error = _max_abs(rosenbrock_4d["final_x"] - rosenbrock_4d_scipy.x)
    rosenbrock_2d_gradient_error = _max_abs(_rosenbrock_gradient(rosenbrock_2d["final_x"]))
    if quadratic_error > 1e-8:
        raise AssertionError(f"lbfgs quadratic check failed: {quadratic_error} > 1e-8")
    if rosenbrock_2d_error > 1e-5:
        raise AssertionError(f"lbfgs 2-D Rosenbrock check failed: {rosenbrock_2d_error}")
    if rosenbrock_4d_error > 1e-3:
        raise AssertionError(f"lbfgs 4-D Rosenbrock check failed: {rosenbrock_4d_error}")
    if rosenbrock_2d_gradient_error > 1e-5:
        raise AssertionError(
            f"lbfgs 2-D Rosenbrock gradient check failed: {rosenbrock_2d_gradient_error}"
        )

    checks: list[dict[str, float | str]] = [
        {"name": "quadratic_matches_exact_solution", "max_abs_error": quadratic_error},
        {"name": "rosenbrock_2d_matches_scipy", "max_abs_error": rosenbrock_2d_error},
        {"name": "rosenbrock_4d_matches_scipy", "max_abs_error": rosenbrock_4d_error},
        {
            "name": "rosenbrock_2d_final_gradient",
            "max_abs_error": rosenbrock_2d_gradient_error,
        },
    ]

    return FixtureSpec(
        name="lbfgs_rosenbrock",
        suite="lbfgs_rosenbrock",
        relative_path="analytical/lbfgs_rosenbrock.safetensors",
        description=(
            "Deterministic L-BFGS traces: a quadratic with an exact minimizer, "
            "2-D Rosenbrock from (-1.2, 1.0), and 4-D Rosenbrock from "
            "(-1.2, 1, 1, 1). The scipy L-BFGS-B optima are an independent "
            "convergence check, not the fixture definition."
        ),
        method=(
            "in-repo two-loop L-BFGS reference in float64 with Armijo "
            "backtracking; optimum cross-checked with scipy.optimize.minimize"
        ),
        tensors={
            "quadratic_matrix": _f32(quadratic_matrix),
            "quadratic_vector": _f32(quadratic_vector),
            "quadratic_x0": _f32(quadratic_x0),
            "quadratic_x_trace": _f32(quadratic_trace["x_trace"]),
            "quadratic_f_trace": _f32(quadratic_trace["f_trace"]),
            "quadratic_g_trace": _f32(quadratic_trace["g_trace"]),
            "quadratic_iterations": _i64(quadratic_trace["iterations"]),
            "quadratic_final_x": _f32(quadratic_trace["final_x"]),
            "quadratic_exact_x": _f32(quadratic_reference),
            "rosenbrock_2d_x0": _f32([-1.2, 1.0]),
            "rosenbrock_2d_x_trace": _f32(rosenbrock_2d["x_trace"]),
            "rosenbrock_2d_f_trace": _f32(rosenbrock_2d["f_trace"]),
            "rosenbrock_2d_g_trace": _f32(rosenbrock_2d["g_trace"]),
            "rosenbrock_2d_alpha_trace": _f32(rosenbrock_2d["alpha_trace"]),
            "rosenbrock_2d_iterations": _i64(rosenbrock_2d["iterations"]),
            "rosenbrock_2d_final_x": _f32(rosenbrock_2d["final_x"]),
            "rosenbrock_2d_scipy_x": _f32(rosenbrock_2d_scipy.x),
            "rosenbrock_4d_x0": _f32([-1.2, 1.0, 1.0, 1.0]),
            "rosenbrock_4d_x_trace": _f32(rosenbrock_4d["x_trace"]),
            "rosenbrock_4d_f_trace": _f32(rosenbrock_4d["f_trace"]),
            "rosenbrock_4d_g_trace": _f32(rosenbrock_4d["g_trace"]),
            "rosenbrock_4d_alpha_trace": _f32(rosenbrock_4d["alpha_trace"]),
            "rosenbrock_4d_iterations": _i64(rosenbrock_4d["iterations"]),
            "rosenbrock_4d_final_x": _f32(rosenbrock_4d["final_x"]),
            "rosenbrock_4d_scipy_x": _f32(rosenbrock_4d_scipy.x),
        },
        atol=1e-4,
        rtol=1e-6,
        checks=checks,
        meta={
            "settings": settings,
            "trace_layout": "row 0 is the initial point; alpha/direction rows are updates",
            "trace_tolerance_note": (
                "Trace equality assumes the same line-search policy; the final "
                "optima agree with scipy at <=1e-5 (2-D) and <=1e-3 (4-D)."
            ),
            "rosenbrock_definition": "sum(100*(x[i+1]-x[i]^2)^2 + (1-x[i])^2)",
        },
    )


def _normalized(vector: np.ndarray) -> np.ndarray:
    """Return a unit vector; a zero vector stays zero."""
    norm = float(np.linalg.norm(vector))
    return np.asarray(vector, dtype=np.float64) / norm if norm > 0.0 else np.zeros(3)


def _look_at_rotation(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Camera-to-world rotation with +Z forward and +Y down."""
    z_axis = _normalized(target - eye)
    x_axis = _normalized(np.cross(z_axis, np.array([0.0, 0.0, 1.0])))
    y_axis = np.cross(z_axis, x_axis)
    return np.stack((x_axis, y_axis, z_axis), axis=1)


def _ray_sphere_hit(
    origin: np.ndarray, direction: np.ndarray, center: np.ndarray, radius: float
) -> float | None:
    """Smallest positive ray parameter hitting a sphere."""
    offset = origin - center
    b = float(direction @ offset)
    c = float(offset @ offset) - radius * radius
    discriminant = b * b - c
    if discriminant < 0.0:
        return None
    root = math.sqrt(discriminant)
    for parameter in (-b - root, -b + root):
        if parameter > 1e-6:
            return parameter
    return None


def _scene_sdf(points: np.ndarray, sphere_center: np.ndarray, sphere_radius: float) -> np.ndarray:
    """Exact SDF of the ground plane plus one sphere (union)."""
    points = np.asarray(points, dtype=np.float64)
    plane = points[..., 2]
    sphere = np.linalg.norm(points - sphere_center, axis=-1) - sphere_radius
    return np.minimum(plane, sphere)


def _scene_sdf_gradient(
    points: np.ndarray, sphere_center: np.ndarray, sphere_radius: float
) -> np.ndarray:
    """Unit normal of :func:`_scene_sdf` (plane z=0 or sphere, nearest wins)."""
    points = np.asarray(points, dtype=np.float64)
    plane_distance = points[..., 2]
    delta = points - sphere_center
    sphere_distance = np.linalg.norm(delta, axis=-1)
    plane_gradient = np.zeros_like(points)
    plane_gradient[..., 2] = 1.0
    sphere_gradient = delta / np.where(sphere_distance > 1e-12, sphere_distance, 1.0)[..., None]
    use_plane = plane_distance <= sphere_distance - sphere_radius
    return np.where(use_plane[..., None], plane_gradient, sphere_gradient)


def build_synthetic_mapper(seed: int) -> list[FixtureSpec]:
    """Synthetic depth, TSDF/ESDF, and ICP fixtures for the mapping stack."""
    width, height = 64, 48
    fx, fy = 60.0, 60.0
    cx, cy = 31.5, 23.5
    eye = np.array([0.0, -0.55, 0.55], dtype=np.float64)
    target = np.array([0.0, 0.05, 0.10], dtype=np.float64)
    rotation = _look_at_rotation(eye, target)
    if _max_abs(np.linalg.det(rotation) - 1.0) > 1e-12:
        raise AssertionError("camera rotation is not right-handed")
    sphere_center = np.array([0.12, 0.05, 0.19], dtype=np.float64)
    sphere_radius = 0.09
    depth_min, depth_max = 0.05, 1.5

    depth = np.zeros((height, width), dtype=np.float64)
    world_points = np.zeros((height * width, 3), dtype=np.float64)
    valid = np.zeros((height * width,), dtype=np.uint8)
    for row in range(height):
        for column in range(width):
            ray_camera = _normalized(
                np.array([(column - cx) / fx, (row - cy) / fy, 1.0], dtype=np.float64)
            )
            ray_world = rotation @ ray_camera
            best: float | None = None
            if ray_world[2] < -1e-12:
                parameter = -eye[2] / ray_world[2]
                if parameter > depth_min:
                    best = parameter
            sphere_parameter = _ray_sphere_hit(eye, ray_world, sphere_center, sphere_radius)
            if sphere_parameter is not None and (best is None or sphere_parameter < best):
                best = sphere_parameter
            if best is None:
                continue
            z_depth = best * ray_camera[2]
            if not (depth_min <= z_depth <= depth_max):
                continue
            depth[row, column] = z_depth
            point = eye + best * ray_world
            world_points[row * width + column] = point
            valid[row * width + column] = 1

    reprojected = (
        np.stack(
            (
                (np.arange(width)[None, :] - cx) / fx * depth,
                (np.arange(height)[:, None] - cy) / fy * depth,
                depth,
            ),
            axis=-1,
        ).reshape(-1, 3)
    )
    world_from_depth = reprojected @ rotation.T + eye
    surface_error = _max_abs(
        _scene_sdf(world_from_depth[valid == 1], sphere_center, sphere_radius)
    )
    if surface_error > 1e-9:
        raise AssertionError(
            f"synthetic depth reprojection is not on the surface: {surface_error}"
        )

    intrinsics = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    camera_pose = np.concatenate((eye, _matrix_to_quat_wxyz(rotation)))

    tsdf_shape = (32, 32, 16)
    tsdf_voxel_size = 0.02
    tsdf_origin = np.array([-0.32, -0.32, 0.0], dtype=np.float64)
    truncation = 0.05
    tsdf_indices = np.stack(
        np.meshgrid(
            np.arange(tsdf_shape[0]),
            np.arange(tsdf_shape[1]),
            np.arange(tsdf_shape[2]),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    tsdf_centers = tsdf_origin + (tsdf_indices + 0.5) * tsdf_voxel_size
    tsdf_sdf = _scene_sdf(tsdf_centers, sphere_center, sphere_radius)
    tsdf = np.clip(tsdf_sdf / truncation, -1.0, 1.0)
    camera_points = (tsdf_centers - eye) @ rotation
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * camera_points[:, 0] / camera_points[:, 2] + cx
        v = fy * camera_points[:, 1] / camera_points[:, 2] + cy
    visible = (
        (camera_points[:, 2] > depth_min)
        & (camera_points[:, 2] <= depth_max)
        & (u >= 0.0)
        & (u < width)
        & (v >= 0.0)
        & (v < height)
    )
    weights = visible.astype(np.float64)
    tsdf_error = _max_abs(tsdf - np.clip(tsdf_sdf / truncation, -1.0, 1.0))

    esdf_shape = (16, 16, 12)
    esdf_voxel_size = 0.04
    esdf_origin = np.array([-0.32, -0.32, 0.0], dtype=np.float64)
    esdf_indices = np.stack(
        np.meshgrid(
            np.arange(esdf_shape[0]),
            np.arange(esdf_shape[1]),
            np.arange(esdf_shape[2]),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    esdf_centers = esdf_origin + (esdf_indices + 0.5) * esdf_voxel_size
    esdf = _scene_sdf(esdf_centers, sphere_center, sphere_radius)
    esdf_gradient = _scene_sdf_gradient(esdf_centers, sphere_center, sphere_radius)
    esdf_fd = _central_difference_gradient(
        lambda points: _scene_sdf(points, sphere_center, sphere_radius), esdf_centers, 1e-6
    )
    esdf_gradient_error = _max_abs(esdf_gradient - esdf_fd)

    source_points, source_normals = _box_surface_points(
        np.array([0.30, 0.20, 0.10], dtype=np.float64),
        np.array([0.05, 0.0, 0.06], dtype=np.float64),
    )
    truth_rotation = _quat_to_matrix_wxyz(_rotvec_to_quat_wxyz(np.array([0.15, -0.08, 0.35])))
    truth_translation = np.array([0.02, -0.015, 0.03], dtype=np.float64)
    target_points = source_points @ truth_rotation.T + truth_translation
    indices = np.arange(source_points.shape[0], dtype=np.float64)
    noise = 0.0015 * np.stack(
        (
            np.sin(7.0 * indices),
            np.sin(5.0 * indices + 0.7),
            np.sin(3.0 * indices + 1.3),
        ),
        axis=1,
    )
    noisy_target_points = target_points + noise
    target_normals = source_normals @ truth_rotation.T
    p2p_rotation, p2p_translation, p2p_rmse = _point_to_point_icp(
        source_points, noisy_target_points
    )
    p2pl_rotation, p2pl_translation, p2pl_rmse_trace, p2pl_rotvec_trace, p2pl_translation_trace = (
        _point_to_plane_icp(
            source_points, source_normals, noisy_target_points, target_normals, iterations=10
        )
    )
    p2p_rotation_error = _max_abs(p2p_rotation - truth_rotation)
    p2p_translation_error = _max_abs(p2p_translation - truth_translation)
    p2pl_rotation_error = _max_abs(p2pl_rotation - truth_rotation)
    p2pl_translation_error = _max_abs(p2pl_translation - truth_translation)
    if p2p_rotation_error > 3e-3 or p2p_translation_error > 2e-4:
        raise AssertionError(
            f"synthetic point-to-point ICP did not recover the truth: rotation "
            f"{p2p_rotation_error}, translation {p2p_translation_error}"
        )
    if p2pl_rotation_error > 1e-2 or p2pl_translation_error > 5e-4:
        raise AssertionError(
            f"synthetic point-to-plane ICP did not recover the truth: rotation "
            f"{p2pl_rotation_error}, translation {p2pl_translation_error}"
        )
    if tsdf_error > 1e-12:
        raise AssertionError(f"TSDF truncation self-check failed: {tsdf_error}")
    if esdf_gradient_error > 1e-6:
        raise AssertionError(f"ESDF gradient self-check failed: {esdf_gradient_error}")

    depth_fixture = FixtureSpec(
        name="synthetic_depth",
        suite="synthetic_mapper",
        relative_path="analytical/synthetic_depth.safetensors",
        description=(
            "Pinhole z-depth of an analytic scene (ground plane z=0 plus a "
            "sphere) from a camera at [0, -0.55, 0.55], plus the valid mask, "
            "back-projected world points, intrinsics, and camera pose."
        ),
        method=(
            "closed-form ray casting against a plane and a sphere in float64; "
            "back-projection is checked to lie on the analytic surface"
        ),
        tensors={
            "depth": _f32(depth),
            "valid_mask": _u8(valid),
            "world_points": _f32(world_points),
            "intrinsics": _f32(intrinsics),
            "camera_pose": _f32(camera_pose),
        },
        atol=2e-6,
        rtol=1e-6,
        checks=[
            {"name": "depth_reprojects_onto_surface", "max_abs_error": surface_error},
        ],
        meta={
            "width": width,
            "height": height,
            "depth_semantics": "metres along the camera +Z axis",
            "depth_min": depth_min,
            "depth_max": depth_max,
            "intrinsics_layout": "3x3 pinhole K",
            "camera_pose_layout": "x y z qw qx qy qz (camera to world)",
            "scene": {
                "plane_z": 0.0,
                "sphere_center": [float(value) for value in sphere_center],
                "sphere_radius": float(sphere_radius),
            },
        },
    )

    tsdf_fixture = FixtureSpec(
        name="synthetic_tsdf",
        suite="synthetic_mapper",
        relative_path="analytical/synthetic_tsdf.safetensors",
        description=(
            "Analytic scene SDF sampled on a 32x32x16 voxel grid, its truncated "
            "TSDF (truncation 0.05 m), and a single-frame camera visibility "
            "weight mask. This is a sampled analytic volume, not a captured "
            "integration trace."
        ),
        method=(
            "exact plane/sphere SDF at voxel centres in float64; TSDF = "
            "clip(sdf / truncation, -1, 1); weight = 1 for in-frustum voxels"
        ),
        tensors={
            "sdf": _f32(tsdf_sdf),
            "tsdf": _f32(tsdf),
            "weight": _f32(weights),
            "voxel_origin": _f32(tsdf_origin),
            "voxel_size": _f32([tsdf_voxel_size]),
        },
        atol=2e-6,
        rtol=1e-6,
        checks=[
            {"name": "tsdf_truncation", "max_abs_error": tsdf_error},
            {"name": "visibility_weight_count", "value": float(weights.sum())},
        ],
        meta={
            "grid_shape": list(tsdf_shape),
            "index_order": "x slowest, z fastest (row-major [nx, ny, nz])",
            "voxel_centres": "origin + (index + 0.5) * voxel_size",
            "truncation_distance": truncation,
            "weight_semantics": "1 = voxel projects into the depth image and lies in the depth range; no occlusion test",
            "sdf_sign": "negative inside, positive outside",
        },
    )

    esdf_fixture = FixtureSpec(
        name="synthetic_esdf",
        suite="synthetic_mapper",
        relative_path="analytical/synthetic_esdf.safetensors",
        description=(
            "Exact scene signed distance sampled on a 16x16x12 voxel grid with "
            "voxel size 0.04 m, plus the analytic unit normal at each voxel."
        ),
        method=(
            "exact plane/sphere SDF and nearest-primitive unit normal in "
            "float64; normals cross-checked against central differences"
        ),
        tensors={
            "esdf": _f32(esdf),
            "gradient": _f32(esdf_gradient),
            "voxel_origin": _f32(esdf_origin),
            "voxel_size": _f32([esdf_voxel_size]),
        },
        atol=2e-6,
        rtol=1e-6,
        checks=[
            {"name": "gradient_matches_central_difference", "max_abs_error": esdf_gradient_error},
        ],
        meta={
            "grid_shape": list(esdf_shape),
            "index_order": "x slowest, z fastest (row-major [nx, ny, nz])",
            "sdf_sign": "negative inside, positive outside",
            "gradient_semantics": "unit vector pointing away from the surface",
        },
    )

    icp_fixture = FixtureSpec(
        name="synthetic_icp",
        suite="synthetic_mapper",
        relative_path="analytical/synthetic_icp.safetensors",
        description=(
            "Seeded rigid ICP on 54 box-surface points with known "
            "correspondences, a known transform, and 1.5 mm synthetic noise: "
            "one closed-form point-to-point solve and a 10-iteration "
            "point-to-plane Gauss-Newton trace."
        ),
        method=(
            "SVD point-to-point alignment in float64; point-to-plane "
            "linearization solved with numpy.linalg.solve per iteration; "
            "recovery of the known transform is asserted"
        ),
        tensors={
            "source_points": _f32(source_points),
            "source_normals": _f32(source_normals),
            "target_points": _f32(noisy_target_points),
            "target_normals": _f32(target_normals),
            "truth_rotation": _f32(truth_rotation),
            "truth_translation": _f32(truth_translation),
            "match_indices": _i64(np.arange(source_points.shape[0])),
            "p2p_rotation": _f32(p2p_rotation),
            "p2p_translation": _f32(p2p_translation),
            "p2p_rmse": _f32([p2p_rmse]),
            "p2pl_rotation": _f32(p2pl_rotation),
            "p2pl_translation": _f32(p2pl_translation),
            "p2pl_rotvec_trace": _f32(p2pl_rotvec_trace),
            "p2pl_translation_trace": _f32(p2pl_translation_trace),
            "p2pl_rmse_trace": _f32(p2pl_rmse_trace),
        },
        atol=1e-4,
        rtol=1e-3,
        checks=[
            {"name": "p2p_matches_truth_rotation", "max_abs_error": p2p_rotation_error},
            {"name": "p2p_matches_truth_translation", "max_abs_error": p2p_translation_error},
            {"name": "p2pl_matches_truth_rotation", "max_abs_error": p2pl_rotation_error},
            {"name": "p2pl_matches_truth_translation", "max_abs_error": p2pl_translation_error},
            {"name": "p2p_rmse", "value": p2p_rmse},
            {"name": "p2pl_final_rmse", "value": float(p2pl_rmse_trace[-1])},
        ],
        meta={
            "correspondence": "known index (seeded)",
            "noise_amplitude_m": 0.0015,
            "point_count": int(source_points.shape[0]),
            "p2p_iterations": 1,
            "p2pl_iterations": 10,
            "transform_layout": "3x3 rotation, 3 translation",
            "rotvec_trace_layout": "absolute rotation vector per iteration; row 0 is zero",
        },
    )
    del seed
    return [depth_fixture, tsdf_fixture, esdf_fixture, icp_fixture]


def _box_surface_points(dims: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample points and outward normals on the six faces of a box."""
    half = dims * 0.5
    points: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    for axis in range(3):
        for sign in (1.0, -1.0):
            normal = np.zeros(3, dtype=np.float64)
            normal[axis] = sign
            other = [index for index in range(3) if index != axis]
            offsets = np.linspace(-0.8, 0.8, 3)
            for first in offsets:
                for second in offsets:
                    local = np.zeros(3, dtype=np.float64)
                    local[axis] = sign * half[axis]
                    local[other[0]] = first * half[other[0]]
                    local[other[1]] = second * half[other[1]]
                    points.append(local + center)
                    normals.append(normal)
    return np.stack(points, axis=0), np.stack(normals, axis=0)


def _point_to_point_icp(
    source: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Closed-form SVD point-to-point alignment with known correspondences."""
    source_centroid = source.mean(axis=0)
    target_centroid = target.mean(axis=0)
    source_delta = source - source_centroid
    target_delta = target - target_centroid
    covariance = source_delta.T @ target_delta
    u_matrix, _, vt_matrix = np.linalg.svd(covariance)
    rotation = vt_matrix.T @ u_matrix.T
    if np.linalg.det(rotation) < 0.0:
        vt_matrix[-1, :] *= -1.0
        rotation = vt_matrix.T @ u_matrix.T
    translation = target_centroid - rotation @ source_centroid
    residual = source @ rotation.T + translation - target
    rmse = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
    return rotation, translation, rmse


def _point_to_plane_icp(
    source: np.ndarray,
    source_normals: np.ndarray,
    target: np.ndarray,
    target_normals: np.ndarray,
    iterations: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Linearized point-to-plane Gauss-Newton with known correspondences."""
    rotation = np.eye(3, dtype=np.float64)
    translation = np.zeros(3, dtype=np.float64)
    rmse_trace = [
        float(
            np.sqrt(
                np.mean(
                    np.sum((source @ rotation.T + translation - target) ** 2, axis=1)
                )
            )
        )
    ]
    rotvec_trace = [np.zeros(3, dtype=np.float64)]
    translation_trace = [translation.copy()]
    for _ in range(iterations):
        transformed = source @ rotation.T + translation
        normals = source_normals @ rotation.T
        residual = np.sum(normals * (transformed - target), axis=1)
        rows = np.concatenate(
            (
                np.cross(transformed, normals),
                normals,
            ),
            axis=1,
        )
        normal_matrix = rows.T @ rows
        right_hand_side = -(rows.T @ residual)
        solution = np.linalg.solve(normal_matrix, right_hand_side)
        update_rotation = _quat_to_matrix_wxyz(_rotvec_to_quat_wxyz(solution[:3]))
        rotation = update_rotation @ rotation
        translation = translation + solution[3:]
        rotvec_trace.append(
            _quat_to_rotvec_wxyz(_matrix_to_quat_wxyz(rotation))
        )
        translation_trace.append(translation.copy())
        residual = source @ rotation.T + translation - target
        rmse_trace.append(
            float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
        )
    return (
        rotation,
        translation,
        np.asarray(rmse_trace, dtype=np.float64),
        np.stack(rotvec_trace, axis=0),
        np.stack(translation_trace, axis=0),
    )


def _sha256_file(path: pathlib.Path) -> str:
    """SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_output(*arguments: str) -> str:
    """Run git in the repository root and return stripped stdout."""
    result = subprocess.run(
        ["git", *arguments],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(arguments)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def _source_revision() -> dict[str, Any]:
    """Record the pinned cuRobo source revision and tracked-tree state."""
    try:
        sha = _git_output("rev-parse", "HEAD")
        tracked_dirty = bool(_git_output("status", "--porcelain", "--untracked-files=no"))
    except RuntimeError as error:
        raise RuntimeError(f"cannot determine cuRobo source revision: {error}") from error
    return {"git_sha": sha, "tracked_dirty": tracked_dirty}


def _package_version() -> str:
    """Return the setuptools_scm version of the pinned cuRobo source."""
    import importlib.util

    if importlib.util.find_spec("setuptools_scm") is not None:
        import setuptools_scm

        return str(
            setuptools_scm.get_version(
                root=str(REPO_ROOT),
                version_scheme="no-guess-dev",
                local_scheme="dirty-tag",
            )
        )
    return _git_output("describe", "--tags", "--always", "--long", "--dirty")


def _python_environment() -> dict[str, Any]:
    """Record the pinned Python generation environment."""
    import scipy
    import yourdfpy

    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "yourdfpy": yourdfpy.__version__,
        "safetensors": _safetensors_version(),
    }


def _safetensors_version() -> str:
    """Return the installed safetensors version."""
    from importlib.metadata import version

    return version("safetensors")


def _cuda_probe() -> dict[str, Any]:
    """Probe CUDA and the Python cuRobo runtime without importing torch eagerly."""
    probe: dict[str, Any] = {
        "cuda_available": False,
        "torch_importable": False,
        "curobo_importable": False,
        "nvidia_smi": shutil.which("nvidia-smi") is not None,
        "detail": [],
    }
    try:
        import torch  # noqa: PLC0415

        probe["torch_importable"] = True
        probe["cuda_available"] = bool(torch.cuda.is_available())
        probe["detail"].append(f"torch {torch.__version__}, cuda {torch.version.cuda}")
    except Exception as error:
        probe["detail"].append(f"torch import failed: {type(error).__name__}: {error}")
    try:
        import curobo

        probe["curobo_importable"] = True
        probe["detail"].append(f"curobo import ok: {getattr(curobo, '__file__', '')}")
    except Exception as error:
        probe["detail"].append(f"curobo import failed: {type(error).__name__}: {error}")
    return probe


def _source_entries(robot_name: str) -> list[dict[str, Any]]:
    """Checksummed source files pinned by the manifest."""
    robot = ROBOTS[robot_name]
    entries = []
    for relative in (robot["config"], robot["urdf"]):
        path = REPO_ROOT / relative
        entries.append(
            {
                "path": relative,
                "sha256": _sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    return entries


def _write_fixture(
    spec: FixtureSpec, root: pathlib.Path, relative_path: str | None = None
) -> dict[str, Any]:
    """Write one safetensors file and return its manifest entry."""
    path_relative = relative_path or spec.relative_path
    path = root / path_relative
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = {name: np.ascontiguousarray(spec.tensors[name]) for name in sorted(spec.tensors)}
    save_file(ordered, str(path))
    tensors = []
    dtype_names = {"float32": "F32", "int64": "I64", "uint8": "U8"}
    for name in sorted(ordered):
        array = ordered[name]
        dtype = dtype_names.get(str(array.dtype))
        if dtype is None:
            raise ValueError(f"fixture '{spec.name}' tensor '{name}' has unsupported dtype {array.dtype}")
        tensors.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": [int(size) for size in array.shape],
                "bytes": int(array.nbytes),
            }
        )
    entry = {
        "name": spec.name,
        "suite": spec.suite,
        "path": path_relative,
        "robot_specific": spec.robot_specific,
        "description": spec.description,
        "method": spec.method,
        "sha256": _sha256_file(path),
        "bytes": path.stat().st_size,
        "tensors": tensors,
        "tolerance": {"atol": spec.atol, "rtol": spec.rtol},
        "checks": spec.checks,
        "meta": spec.meta,
    }
    return entry


def _fixture_digest(entries: list[dict[str, Any]]) -> str:
    """Digest over the fixture name/path/checksum triplets."""
    canonical = [
        [entry["name"], entry["path"], entry["sha256"]]
        for entry in sorted(entries, key=lambda item: item["name"])
    ]
    return hashlib.sha256(
        json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def _suite_entries(fixture_names: dict[str, list[str]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Build the suite status table and the blocked-suite name list."""
    suites: list[dict[str, Any]] = []
    for name, details in sorted(ANALYTICAL_SUITES.items()):
        fixtures = fixture_names.get(name, [])
        if not fixtures:
            raise AssertionError(f"analytical suite '{name}' has no fixtures")
        suites.append(
            {
                "name": name,
                "kind": "analytical",
                "status": "ready",
                "fixtures": sorted(fixtures),
                "covers": details["covers"],
            }
        )
    blocked: list[str] = []
    for name, details in sorted(BLOCKED_SUITES.items()):
        if fixture_names.get(name):
            raise AssertionError(
                f"blocked suite '{name}' must not have fixtures, found {fixture_names[name]}"
            )
        blocked.append(name)
        suites.append(
            {
                "name": name,
                "kind": "python_oracle",
                "status": "blocked",
                "fixtures": [],
                "reason": BLOCKED_REASON,
                "requires": BLOCKED_REQUIRES,
                "python_api": details["python_api"],
                "would_export": details["would_export"],
            }
        )
    return suites, blocked


def _build_manifest(
    entries: list[dict[str, Any]],
    robot_name: str,
    seed: int,
    environment: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the manifest from written fixture entries."""
    fixture_names: dict[str, list[str]] = {}
    for entry in entries:
        fixture_names.setdefault(entry["suite"], []).append(entry["name"])
    suites, blocked = _suite_entries(fixture_names)
    revision = _source_revision()
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "analytical-golden",
        "generator": {
            "path": GENERATOR_REPO_PATH,
            "version": GENERATOR_VERSION,
            "sha256": _sha256_file(GENERATOR_PATH),
        },
        "curobo_source": {
            "git_sha": revision["git_sha"],
            "tracked_dirty": revision["tracked_dirty"],
            "package_version": _package_version(),
        },
        "sources": _source_entries(robot_name),
        "python_environment": _python_environment(),
        "environment": {
            "cuda_available": environment["cuda_available"],
            "torch_importable": environment["torch_importable"],
            "curobo_importable": environment["curobo_importable"],
            "blocked_gate": "G3",
        },
        "robot": robot_name,
        "seed": seed,
        "default_dtype": DEFAULT_DTYPE,
        "backend_multipliers": dict(BACKEND_MULTIPLIERS),
        "comparison_rule": COMPARISON_RULE,
        "fixture_digest": _fixture_digest(entries),
        "suites": suites,
        "blocked_suites": blocked,
        "fixtures": sorted(entries, key=lambda item: item["name"]),
    }


def _write_manifest(root: pathlib.Path, manifest: dict[str, Any]) -> None:
    """Write the manifest with a stable key order and trailing newline."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )


def _load_manifest(root: pathlib.Path) -> dict[str, Any]:
    """Read the manifest and fail with a clear message when absent."""
    path = root / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _generate(root: pathlib.Path, robot_name: str, seed: int) -> list[dict[str, Any]]:
    """Build every analytical fixture and write the manifest."""
    environment = _cuda_probe()
    specs: list[FixtureSpec] = [
        build_se3_quaternion(seed),
        build_fk_jacobian(robot_name, seed),
        build_primitive_sdf(seed),
        build_bspline_basis(seed),
        build_lbfgs_rosenbrock(seed),
        *build_synthetic_mapper(seed),
    ]
    entries = [_write_fixture(spec, root) for spec in specs]
    manifest = _build_manifest(entries, robot_name, seed, environment)
    _write_manifest(root, manifest)
    for entry in entries:
        print(
            f"wrote {entry['path']}: {len(entry['tensors'])} tensors, "
            f"{entry['bytes']} bytes, sha256 {entry['sha256'][:16]}"
        )
    print(f"manifest: {root / 'manifest.json'}")
    print(f"blocked suites: {', '.join(manifest['blocked_suites'])}")
    return entries


def _generate_robot(
    root: pathlib.Path, robot_name: str, out_dir: pathlib.Path, seed: int
) -> list[dict[str, Any]]:
    """Regenerate the robot-specific fixtures and update the manifest in place."""
    manifest = _load_manifest(root)
    if manifest.get("robot") != robot_name:
        raise SystemExit(
            f"manifest robot is '{manifest.get('robot')}', expected '{robot_name}'"
        )
    seed = int(manifest.get("seed", seed))
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = build_fk_jacobian(robot_name, seed)
    relative = out_dir.relative_to(root).as_posix() + "/" + pathlib.Path(
        spec.relative_path
    ).name
    entry = _write_fixture(spec, root, relative_path=relative)
    entries = [
        existing
        for existing in manifest["fixtures"]
        if existing["name"] != entry["name"]
    ] + [entry]
    entries = sorted(entries, key=lambda item: item["name"])
    fixture_names: dict[str, list[str]] = {}
    for item in entries:
        fixture_names.setdefault(item["suite"], []).append(item["name"])
    suites, blocked = _suite_entries(fixture_names)
    manifest["suites"] = suites
    manifest["blocked_suites"] = blocked
    manifest["fixtures"] = entries
    manifest["fixture_digest"] = _fixture_digest(entries)
    revision = _source_revision()
    manifest["generator"] = {
        "path": GENERATOR_REPO_PATH,
        "version": GENERATOR_VERSION,
        "sha256": _sha256_file(GENERATOR_PATH),
    }
    manifest["curobo_source"] = {
        "git_sha": revision["git_sha"],
        "tracked_dirty": revision["tracked_dirty"],
        "package_version": _package_version(),
    }
    manifest["sources"] = _source_entries(robot_name)
    manifest["python_environment"] = _python_environment()
    _write_manifest(root, manifest)
    print(
        f"regenerated {entry['path']}: {len(entry['tensors'])} tensors, "
        f"{entry['bytes']} bytes, sha256 {entry['sha256'][:16]}"
    )
    return entries


class CheckError(Exception):
    """Raised when the committed fixture set fails validation."""


def _require(condition: bool, message: str) -> None:
    """Raise :class:`CheckError` when a manifest invariant fails."""
    if not condition:
        raise CheckError(message)


def _check_manifest_structure(manifest: dict[str, Any]) -> None:
    """Validate required manifest fields and suite/blocked invariants."""
    required = [
        "schema_version",
        "kind",
        "generator",
        "curobo_source",
        "sources",
        "python_environment",
        "environment",
        "robot",
        "seed",
        "default_dtype",
        "backend_multipliers",
        "comparison_rule",
        "fixture_digest",
        "suites",
        "blocked_suites",
        "fixtures",
    ]
    for field in required:
        _require(field in manifest, f"manifest field '{field}' is missing")
    _require(
        manifest["schema_version"] == SCHEMA_VERSION,
        f"schema_version {manifest['schema_version']} != {SCHEMA_VERSION}",
    )
    _require(manifest["kind"] == "analytical-golden", "manifest kind is not analytical-golden")
    _require(
        manifest["generator"].get("version") == GENERATOR_VERSION,
        "generator version mismatch: "
        f"manifest {manifest['generator'].get('version')} != {GENERATOR_VERSION}; re-export",
    )
    _require(
        manifest["generator"].get("sha256") == _sha256_file(GENERATOR_PATH),
        "generator checksum mismatch: fixtures were produced by a different "
        f"export_golden.py (manifest {manifest['generator'].get('sha256')}, "
        f"actual {_sha256_file(GENERATOR_PATH)})",
    )
    _require(
        re.fullmatch(r"[0-9a-f]{40}", manifest["curobo_source"].get("git_sha", "")) is not None,
        "curobo_source.git_sha is not a 40-hex git SHA",
    )
    _require(
        isinstance(manifest["curobo_source"].get("package_version"), str)
        and manifest["curobo_source"]["package_version"] != "",
        "curobo_source.package_version is missing",
    )
    _require(
        isinstance(manifest["seed"], int),
        "manifest seed must be an integer",
    )
    _require(
        manifest["robot"] in ROBOTS,
        f"manifest robot '{manifest['robot']}' has no registered configuration",
    )
    _require(
        manifest["default_dtype"] == DEFAULT_DTYPE,
        f"default_dtype {manifest['default_dtype']} != {DEFAULT_DTYPE}",
    )
    _require(
        manifest["backend_multipliers"] == BACKEND_MULTIPLIERS,
        "backend_multipliers must be exactly "
        f"{BACKEND_MULTIPLIERS}, got {manifest['backend_multipliers']}",
    )
    _require(
        isinstance(manifest["comparison_rule"], str) and manifest["comparison_rule"],
        "comparison_rule is missing",
    )
    _require(bool(manifest["fixtures"]), "manifest has no fixtures")
    _require(bool(manifest["suites"]), "manifest has no suites")
    _require(bool(manifest["blocked_suites"]), "manifest has no blocked suites")

    names: set[str] = set()
    paths: set[str] = set()
    for entry in manifest["fixtures"]:
        for field in ("name", "suite", "path", "sha256", "bytes", "tensors", "tolerance"):
            _require(field in entry, f"fixture entry {entry.get('name', '?')} lacks '{field}'")
        _require(entry["name"] not in names, f"duplicate fixture name '{entry['name']}'")
        _require(entry["path"] not in paths, f"duplicate fixture path '{entry['path']}'")
        names.add(entry["name"])
        paths.add(entry["path"])
        _require(
            re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is not None,
            f"fixture '{entry['name']}' has an invalid sha256",
        )
        _require(
            isinstance(entry["bytes"], int) and entry["bytes"] > 0,
            f"fixture '{entry['name']}' has an invalid byte count",
        )
        _require(
            isinstance(entry["tolerance"].get("atol"), (int, float))
            and isinstance(entry["tolerance"].get("rtol"), (int, float)),
            f"fixture '{entry['name']}' tolerance is malformed",
        )
        _require(bool(entry["tensors"]), f"fixture '{entry['name']}' declares no tensors")

    suite_names = {suite["name"] for suite in manifest["suites"]}
    _require(
        len(suite_names) == len(manifest["suites"]),
        "duplicate suite name in manifest",
    )
    ready_suite_names: set[str] = set()
    blocked_suite_names: set[str] = set()
    for suite in manifest["suites"]:
        _require(
            suite.get("status") in ("ready", "blocked"),
            f"suite '{suite.get('name')}' has invalid status '{suite.get('status')}'",
        )
        if suite["status"] == "ready":
            _require(
                suite["kind"] == "analytical",
                f"ready suite '{suite['name']}' must be analytical",
            )
            _require(
                bool(suite["fixtures"]),
                f"ready suite '{suite['name']}' has no fixtures",
            )
            ready_suite_names.add(suite["name"])
        else:
            _require(
                suite["kind"] == "python_oracle",
                f"blocked suite '{suite['name']}' must be python_oracle",
            )
            _require(
                not suite.get("fixtures"),
                f"blocked suite '{suite['name']}' must not reference fixtures",
            )
            _require(
                isinstance(suite.get("reason"), str) and suite["reason"],
                f"blocked suite '{suite['name']}' has no reason",
            )
            _require(
                suite.get("requires") == BLOCKED_REQUIRES,
                f"blocked suite '{suite['name']}' requires {BLOCKED_REQUIRES}",
            )
            blocked_suite_names.add(suite["name"])

    _require(
        set(manifest["blocked_suites"]) == blocked_suite_names,
        "blocked_suites disagree with blocked suite entries: "
        f"{manifest['blocked_suites']} vs {sorted(blocked_suite_names)}",
    )
    _require(
        blocked_suite_names == set(BLOCKED_SUITES),
        "manifest must name the blocked suites "
        f"{sorted(BLOCKED_SUITES)}, got {sorted(blocked_suite_names)}",
    )
    for entry in manifest["fixtures"]:
        _require(
            entry["suite"] in ready_suite_names,
            f"fixture '{entry['name']}' belongs to suite '{entry['suite']}' which is "
            "not an analytical ready suite; oracle fixtures must never be fabricated",
        )
        _require(
            entry["suite"] in suite_names,
            f"fixture '{entry['name']}' references unknown suite '{entry['suite']}'",
        )

    for source in manifest["sources"]:
        for field in ("path", "sha256", "bytes"):
            _require(field in source, f"source entry lacks '{field}'")
        path = REPO_ROOT / source["path"]
        _require(path.exists(), f"pinned source '{source['path']}' is missing")
        _require(
            _sha256_file(path) == source["sha256"],
            f"pinned source '{source['path']}' changed: manifest {source['sha256']}, "
            f"actual {_sha256_file(path)}",
        )

    _require(
        _fixture_digest(manifest["fixtures"]) == manifest["fixture_digest"],
        "fixture_digest mismatch: the manifest fixture list was edited",
    )


def _check_fixture_files(root: pathlib.Path, manifest: dict[str, Any]) -> None:
    """Validate every fixture file's checksum, dtype, shape, and finiteness."""
    total_tensors = 0
    for entry in manifest["fixtures"]:
        path = root / entry["path"]
        _require(path.exists(), f"fixture '{entry['name']}' file is missing: {path}")
        actual_sha = _sha256_file(path)
        _require(
            actual_sha == entry["sha256"],
            f"fixture '{entry['name']}' checksum mismatch: manifest {entry['sha256']}, "
            f"actual {actual_sha}",
        )
        _require(
            path.stat().st_size == entry["bytes"],
            f"fixture '{entry['name']}' size mismatch: manifest {entry['bytes']}, "
            f"actual {path.stat().st_size}",
        )
        declared = {tensor["name"]: tensor for tensor in entry["tensors"]}
        _require(
            len(declared) == len(entry["tensors"]),
            f"fixture '{entry['name']}' has duplicate tensor declarations",
        )
        with safe_open(str(path), framework="numpy") as handle:
            present = set(handle.keys())
            _require(
                present == set(declared),
                f"fixture '{entry['name']}' tensor set mismatch: declared "
                f"{sorted(declared)}, present {sorted(present)}",
            )
            for name, tensor in declared.items():
                dtype = handle.get_slice(name).get_dtype()
                shape = tuple(handle.get_slice(name).get_shape())
                _require(
                    dtype == tensor["dtype"],
                    f"fixture '{entry['name']}' tensor '{name}' dtype mismatch: "
                    f"manifest {tensor['dtype']}, actual {dtype}",
                )
                _require(
                    shape == tuple(tensor["shape"]),
                    f"fixture '{entry['name']}' tensor '{name}' shape mismatch: "
                    f"manifest {tensor['shape']}, actual {list(shape)}",
                )
                value = handle.get_tensor(name)
                itemsize = value.dtype.itemsize
                expected_bytes = int(np.prod(shape, dtype=np.int64)) * itemsize
                _require(
                    tensor["bytes"] == expected_bytes,
                    f"fixture '{entry['name']}' tensor '{name}' byte size mismatch: "
                    f"manifest {tensor['bytes']}, expected {expected_bytes}",
                )
                if value.dtype.kind == "f":
                    _require(
                        bool(np.all(np.isfinite(value))),
                        f"fixture '{entry['name']}' tensor '{name}' contains NaN or Inf",
                    )
                total_tensors += 1
        print(
            f"ok {entry['name']}: {len(declared)} tensors, {entry['bytes']} bytes, "
            f"sha256 {entry['sha256'][:16]}"
        )
    print(
        f"checked {len(manifest['fixtures'])} fixtures and {total_tensors} tensors; "
        f"blocked suites: {', '.join(manifest['blocked_suites'])}"
    )


def _check_revision_report(manifest: dict[str, Any]) -> None:
    """Report the pinned revision against the current worktree (informational)."""
    try:
        current = _git_output("rev-parse", "HEAD")
        tracked_dirty = bool(_git_output("status", "--porcelain", "--untracked-files=no"))
    except RuntimeError as error:
        print(f"revision: unavailable ({error})")
        return
    pinned = manifest["curobo_source"]["git_sha"]
    state = "match" if pinned == current else "changed-since-export"
    print(
        f"revision: manifest={pinned} current={current} ({state}); "
        f"tracked_dirty_at_export={manifest['curobo_source']['tracked_dirty']} "
        f"tracked_dirty_now={tracked_dirty}"
    )


def check(root: pathlib.Path) -> int:
    """Validate the committed fixture set; returns a process exit code."""
    try:
        manifest = _load_manifest(root)
        _check_manifest_structure(manifest)
        _check_fixture_files(root, manifest)
        _check_revision_report(manifest)
    except (CheckError, FileNotFoundError, json.JSONDecodeError) as error:
        print(f"CHECK FAILED: {error}", file=sys.stderr)
        return 1
    print("CHECK OK")
    return 0


def _oracle_report() -> int:
    """Report the blocked Python-oracle path without fabricating fixtures."""
    probe = _cuda_probe()
    print("python-oracle export: BLOCKED")
    print(
        "reason: the Python cuRobo Tier-2 oracle requires a CUDA host and the "
        "Python cuRobo runtime; no oracle fixture is written."
    )
    print(
        "probe: cuda_available={cuda_available} torch_importable={torch_importable} "
        "curobo_importable={curobo_importable} nvidia_smi={nvidia_smi}".format(**probe)
    )
    for detail in probe["detail"]:
        print(f"probe detail: {detail}")
    print(f"blocked suites: {', '.join(sorted(BLOCKED_SUITES))}")
    for name, details in sorted(BLOCKED_SUITES.items()):
        print(f"blocked {name}: {details['python_api']}")
    print("exit 2: oracle path only; the analytical fixtures stay committed and valid.")
    return 2


def _resolve_root(value: str | None) -> pathlib.Path:
    """Resolve the fixture root argument against the repository root."""
    selected = pathlib.Path(value) if value else DEFAULT_ROOT
    return selected if selected.is_absolute() else (REPO_ROOT / selected)


def _resolve_out(root: pathlib.Path, value: str | None, robot_name: str) -> pathlib.Path:
    """Resolve the robot output directory and require it to stay inside the root."""
    selected = pathlib.Path(value) if value else (root / robot_name)
    selected = selected if selected.is_absolute() else (REPO_ROOT / selected)
    try:
        selected.relative_to(root)
    except ValueError as error:
        raise SystemExit(
            f"--out {selected} must be inside the fixture root {root} so manifest "
            "paths stay relative"
        ) from error
    return selected


def main(argv: list[str] | None = None) -> int:
    """Entry point for the golden exporter and checker."""
    parser = argparse.ArgumentParser(
        description=(
            "Export or verify the CPU analytical golden fixtures for the cuRobo "
            "Rust port. The Python-oracle path is CUDA-only and exits 2 without "
            "a CUDA host; it never fabricates a fixture."
        )
    )
    parser.add_argument("--check", action="store_true", help="validate checksums, shapes, dtypes, and manifest fields")
    parser.add_argument("--oracle", action="store_true", help="probe/export the CUDA-only Python-oracle suites (exit 2 when blocked)")
    parser.add_argument("--robot", choices=sorted(ROBOTS), help="regenerate the fixtures for one robot")
    parser.add_argument("--out", help="output directory for --robot (must be inside the fixture root)")
    parser.add_argument("--root", help=f"fixture root (default: {DEFAULT_ROOT.relative_to(REPO_ROOT)})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="fixture generation seed")

    arguments = parser.parse_args(argv)
    root = _resolve_root(arguments.root)

    if arguments.check:
        status = check(root)
        if arguments.oracle:
            return _oracle_report() if status == 0 else status
        return status
    if arguments.oracle:
        return _oracle_report()
    if arguments.robot:
        out_dir = _resolve_out(root, arguments.out, arguments.robot)
        _generate_robot(root, arguments.robot, out_dir, arguments.seed)
        return check(root)
    _generate(root, arguments.robot or "franka", arguments.seed)
    return check(root)


if __name__ == "__main__":
    raise SystemExit(main())
