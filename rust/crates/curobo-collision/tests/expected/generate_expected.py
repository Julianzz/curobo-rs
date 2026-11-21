#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the collision-scene golden expectations.

`scene_defaults.json` is a dump of the capacity defaults the port must match:
the collision cache recorded in `AGENTS.md` (which the plan's Capacity defaults
table cites) and the `SceneData.create_cache` / `VoxelGrid` / `SceneConfig`
defaults read from their Python and C++ sources with `ast` and regular
expressions, so no Python or CUDA runtime is needed.

`voxel_sdf.json` is an independent NumPy evaluation of the cuRobo ESDF sampling
convention (`sample_voxel_sdf_with_grad`) on analytic grids. It shares no code
with the Rust implementation; the Rust crate is compared against it because the
committed `primitive_sdf` fixture has no voxel-grid case.
"""

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
PYTHON_GEOM = REPO / "curobo/_src/geom"
VOXEL_MAX_DISTANCE = 100.0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataclass_defaults(path: Path, class_name: str) -> dict[str, object]:
    """Return the literal field defaults of one dataclass."""
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            defaults = {}
            for statement in node.body:
                if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
                    if statement.value is None:
                        continue
                    try:
                        defaults[statement.target.id] = ast.literal_eval(statement.value)
                    except ValueError:
                        continue
            return defaults
    raise SystemExit(f"{class_name} not found in {path}")


def function_defaults(path: Path, class_name: str, function_name: str) -> dict[str, object]:
    """Return the literal keyword defaults of one method."""
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or node.name != class_name:
            continue
        for statement in node.body:
            if isinstance(statement, ast.FunctionDef) and statement.name == function_name:
                positional = statement.args.args
                defaults = statement.args.defaults
                named = list(zip([arg.arg for arg in positional[len(positional) - len(defaults):]], defaults))
                named += [(arg.arg, default) for arg, default in zip(statement.args.kwonlyargs, statement.args.kw_defaults) if default is not None]
                result = {}
                for name, default in named:
                    try:
                        result[name] = ast.literal_eval(default)
                    except ValueError:
                        result[name] = "<non-literal>"
                return result
    raise SystemExit(f"{class_name}.{function_name} not found in {path}")


def agents_collision_cache() -> dict[str, int]:
    text = (REPO / "AGENTS.md").read_text()
    match = re.search(r'collision_cache=\{"cuboid": (\d+), "mesh": (\d+)\}', text)
    if match is None:
        raise SystemExit("AGENTS.md has no collision_cache example")
    return {"cuboid": int(match.group(1)), "mesh": int(match.group(2))}


def max_esdf_distance() -> float:
    text = (REPO / "cpp_runtime/robot/include/curobo_robot_runtime/scene.h").read_text()
    match = re.search(r"max_esdf_distance\{([0-9.]+)F\}", text)
    if match is None:
        raise SystemExit("SceneConfig has no max_esdf_distance default")
    return float(match.group(1))


def quat_to_matrix_wxyz(quaternion: np.ndarray) -> np.ndarray:
    r, i, j, k = (np.asarray(quaternion, dtype=np.float64)[n] for n in range(4))
    two_s = 2.0 / np.sum(np.asarray(quaternion, dtype=np.float64) ** 2)
    return np.array(
        [
            [1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r)],
            [two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r)],
            [two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j)],
        ]
    )


def sample_esdf(esdf: np.ndarray, dims: tuple[int, int, int], voxel_size: float, local: np.ndarray, max_distance: float) -> float:
    """Independent NumPy evaluation of the cuRobo ESDF sampling convention."""
    nx, ny, nz = dims
    if min(dims) < 2:
        offset = np.array(dims, dtype=np.float64) * voxel_size * 0.5
        index = np.trunc((np.asarray(local, dtype=np.float64) + offset) / voxel_size).astype(np.int64)
        if np.any(index < 0) or np.any(index >= np.array(dims)):
            return max_distance
        return float(esdf[index[0] * ny * nz + index[1] * nz + index[2]])

    inv_voxel = 1.0 / voxel_size
    continuous = np.asarray(local, dtype=np.float64) * inv_voxel + np.array(dims) * 0.5 - 0.5
    base = np.floor(continuous).astype(np.int64)
    fraction = continuous - base
    fx, fy, fz = fraction
    fx1, fy1, fz1 = 1.0 - fx, 1.0 - fy, 1.0 - fz
    stride_x = ny * nz
    stride_y = nz
    corners = [
        (0, 0, 0, 0, fx1 * fy1 * fz1),
        (0, 0, 1, 1, fx1 * fy1 * fz),
        (0, 1, 0, stride_y, fx1 * fy * fz1),
        (0, 1, 1, stride_y + 1, fx1 * fy * fz),
        (1, 0, 0, stride_x, fx * fy1 * fz1),
        (1, 0, 1, stride_x + 1, fx * fy1 * fz),
        (1, 1, 0, stride_x + stride_y, fx * fy * fz1),
        (1, 1, 1, stride_x + stride_y + 1, fx * fy * fz),
    ]
    valid = base[0] + np.array([0, 0, 0, 0, 1, 1, 1, 1]) >= 0
    valid &= base[0] + np.array([0, 0, 0, 0, 1, 1, 1, 1]) < nx
    valid &= base[1] + np.array([0, 0, 1, 1, 0, 0, 1, 1]) >= 0
    valid &= base[1] + np.array([0, 0, 1, 1, 0, 0, 1, 1]) < ny
    valid &= base[2] + np.array([0, 1, 0, 1, 0, 1, 0, 1]) >= 0
    valid &= base[2] + np.array([0, 1, 0, 1, 0, 1, 0, 1]) < nz
    if np.all(valid):
        return float(sum(esdf[base[0] * stride_x + base[1] * stride_y + base[2] + corner[3]] * corner[4] for corner in corners))
    weighted_sum = 0.0
    weight_sum = 0.0
    for corner, is_valid in zip(corners, valid):
        if not is_valid:
            continue
        weight = corner[4]
        weighted_sum += esdf[base[0] * stride_x + base[1] * stride_y + base[2] + corner[3]] * weight
        weight_sum += weight
    if weight_sum <= 0.0:
        return max_distance
    return weighted_sum / weight_sum


def voxel_cases() -> list[dict[str, object]]:
    """Analytic ESDF grids and world-frame queries with expected samples."""
    trilinear_dims = (8, 6, 5)
    trilinear_voxel_size = 0.05
    centers = np.stack(
        np.meshgrid(
            (np.arange(trilinear_dims[0]) - (trilinear_dims[0] - 1) / 2) * trilinear_voxel_size,
            (np.arange(trilinear_dims[1]) - (trilinear_dims[1] - 1) / 2) * trilinear_voxel_size,
            (np.arange(trilinear_dims[2]) - (trilinear_dims[2] - 1) / 2) * trilinear_voxel_size,
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    sphere_center = np.array([0.03, -0.04, 0.02])
    trilinear_esdf = np.linalg.norm(centers - sphere_center, axis=1) - 0.17

    trilinear_pose = np.array([0.1, -0.2, 0.05, 0.9, 0.1, -0.2, 0.3], dtype=np.float64)
    trilinear_pose[3:] /= np.linalg.norm(trilinear_pose[3:])
    rotation = quat_to_matrix_wxyz(trilinear_pose[3:])
    local_queries = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.025, -0.05, 0.0],
            [-0.125, 0.1, 0.05],
            [0.175, 0.075, 0.0],
            [-0.19, 0.12, 0.09],
            [0.2, 0.15, 0.1],
            [-0.2, -0.15, -0.1],
            [0.0, 0.0, 0.125],
            [0.05, 0.05, 0.05],
            [0.4, 0.0, 0.0],
            [-0.5, 0.5, 0.5],
            [0.075, 0.025, 0.025],
        ],
        dtype=np.float64,
    )
    trilinear_world = local_queries @ rotation.T + trilinear_pose[:3]

    nearest_dims = (1, 3, 4)
    nearest_voxel_size = 0.02
    nearest_esdf = np.linspace(-0.5, 0.5, int(np.prod(nearest_dims)))
    nearest_pose = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    nearest_local = np.array(
        [
            [0.0, 0.0, 0.0],
            [-0.005, 0.015, 0.03],
            [0.005, -0.015, -0.03],
            [0.0, 0.04, 0.0],
            [0.02, 0.0, 0.0],
            [-0.02, -0.02, -0.04],
        ],
        dtype=np.float64,
    )
    nearest_world = nearest_local + nearest_pose[:3]

    cases = []
    for name, dims, voxel_size, pose, esdf, world in (
        ("trilinear_rotated_grid", trilinear_dims, trilinear_voxel_size, trilinear_pose, trilinear_esdf, trilinear_world),
        ("nearest_small_grid", nearest_dims, nearest_voxel_size, nearest_pose, nearest_esdf, nearest_world),
    ):
        world = np.asarray(world, dtype=np.float32).astype(np.float64)
        rotation = quat_to_matrix_wxyz(pose[3:])
        local = (world - pose[:3]) @ rotation
        expected = np.array(
            [sample_esdf(np.asarray(esdf, dtype=np.float32).astype(np.float64), dims, voxel_size, point, VOXEL_MAX_DISTANCE) for point in local]
        )
        cases.append(
            {
                "name": name,
                "dimensions": list(dims),
                "voxel_size": float(voxel_size),
                "pose": [float(value) for value in pose],
                "esdf": [float(value) for value in np.asarray(esdf, dtype=np.float32)],
                "queries": [[float(value) for value in point] for point in world],
                "expected": [float(value) for value in expected],
                "max_distance": VOXEL_MAX_DISTANCE,
            }
        )
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent), help="directory for the JSON dumps")
    arguments = parser.parse_args()
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)

    types_path = PYTHON_GEOM / "types.py"
    scene_path = PYTHON_GEOM / "data/data_scene.py"
    voxel_grid_defaults = dataclass_defaults(types_path, "VoxelGrid")
    cache_defaults = function_defaults(scene_path, "SceneData", "create_cache")
    collision_cache = agents_collision_cache()

    capacity = {
        "cuboid": collision_cache["cuboid"],
        "capsule": 0 if cache_defaults["capsule_cache"] is None else int(cache_defaults["capsule_cache"]),
        "cylinder": 0 if cache_defaults["cylinder_cache"] is None else int(cache_defaults["cylinder_cache"]),
        "sphere": 0,
        "voxel_grid": 0 if cache_defaults["voxel_cache"] is None else int(cache_defaults["voxel_cache"]),
        "voxels_per_grid": 0,
    }
    defaults = {
        "sources": {
            "AGENTS.md": sha256(REPO / "AGENTS.md"),
            "curobo/_src/geom/data/data_scene.py": sha256(scene_path),
            "curobo/_src/geom/types.py": sha256(types_path),
            "cpp_runtime/robot/include/curobo_robot_runtime/scene.h": sha256(
                REPO / "cpp_runtime/robot/include/curobo_robot_runtime/scene.h"
            ),
        },
        "collision_cache": collision_cache,
        "scene_data_create_cache_defaults": {
            key: cache_defaults[key]
            for key in ("cuboid_cache", "mesh_cache", "voxel_cache", "capsule_cache", "cylinder_cache")
        },
        "voxel_grid_voxel_size": float(voxel_grid_defaults["voxel_size"]),
        "max_esdf_distance": max_esdf_distance(),
        "scene_capacity": capacity,
        "scene_capacity_rule": (
            "cuboid comes from the AGENTS.md collision cache the plan table cites; every other "
            "category keeps the Python create_cache default (None -> 0 storage); mesh capacity "
            "belongs to the T14 mesh BVH; voxels_per_grid has no Python default and is requested "
            "explicitly."
        ),
    }
    (out / "scene_defaults.json").write_text(json.dumps(defaults, indent=2, sort_keys=True) + "\n")

    voxel = {"generator": "tests/expected/generate_expected.py", "cases": voxel_cases()}
    (out / "voxel_sdf.json").write_text(json.dumps(voxel, indent=2) + "\n")
    print(f"wrote {out / 'scene_defaults.json'} and {out / 'voxel_sdf.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
