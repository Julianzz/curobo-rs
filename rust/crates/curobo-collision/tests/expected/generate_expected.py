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

`mesh_queries.json` holds the mesh golden: closest points, distances, and signed
distances from `trimesh`'s independent proximity query, and ray hits from a
NumPy Moeller-Trumbore loop over every triangle. The signed distance is negated
to cuRobo's convention (negative inside); `trimesh` reports the opposite sign.
For the closed unit cube the dump also checks the mesh result against the
analytic box SDF before writing.
"""

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Callable

import numpy as np
import trimesh

REPO = Path(__file__).resolve().parents[5]
PYTHON_GEOM = REPO / "curobo/_src/geom"
TESTS = Path(__file__).resolve().parents[1]
MESH_FIXTURES = TESTS / "fixtures"
FRANKA_MESH_SOURCE = REPO / "curobo/content/assets/robot/franka_description/meshes/collision/link1.obj"
VOXEL_MAX_DISTANCE = 100.0
MESH_SEED = 20261121
FRANKA_QUERY_COUNT = 10_000
CUBE_QUERY_COUNT = 3_000
RAY_COUNT = 300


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


def f32(value: float) -> float:
    """Nine significant digits, finer than f32 and shorter than the exact f64 value."""
    return float(f"{float(value):.9g}")


def f32_list(values: np.ndarray) -> list[float]:
    return [f32(value) for value in np.asarray(values, dtype=np.float64)]


def f32_rows(values: np.ndarray) -> list[list[float]]:
    return [[f32(component) for component in row] for row in np.asarray(values, dtype=np.float64)]


def read_obj_triangles(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read `v` and triangular `f` lines in file order, without any mesh library."""
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append([float(component) for component in parts[1:4]])
        elif parts[0] == "f":
            indices = [int(token.split("/")[0]) - 1 for token in parts[1:]]
            if len(indices) != 3:
                raise SystemExit(f"{path} has a non-triangle face; this dump reads triangles only")
            faces.append(indices)
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def mesh_proximity(vertices: np.ndarray, faces: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """trimesh's independent proximity query, converted to cuRobo's sign convention."""
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    query = trimesh.proximity.ProximityQuery(mesh)
    closest, distance, _triangle = query.on_surface(points)
    signed = -query.signed_distance(points)
    return np.asarray(closest), np.asarray(distance), np.asarray(signed)


def triangle_distances(vertices: np.ndarray, faces: np.ndarray, point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact distance and closest point for every triangle, by Voronoi region."""
    a = vertices[faces[:, 0]]
    b = vertices[faces[:, 1]]
    c = vertices[faces[:, 2]]
    ab = b - a
    ac = c - a
    ap = point - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = point - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = point - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    denominator = va + vb + vc
    inverse = np.where(denominator != 0.0, 1.0 / np.where(denominator != 0.0, denominator, 1.0), 0.0)
    closest = a + ab * (vb * inverse)[:, None] + ac * (vc * inverse)[:, None]

    ab_denominator = d1 - d3
    ab_edge = a + ab * np.where(ab_denominator != 0.0, d1 / np.where(ab_denominator != 0.0, ab_denominator, 1.0), 0.0)[:, None]
    ac_denominator = d2 - d6
    ac_edge = a + ac * np.where(ac_denominator != 0.0, d2 / np.where(ac_denominator != 0.0, ac_denominator, 1.0), 0.0)[:, None]
    bc_denominator = (d4 - d3) + (d5 - d6)
    bc_fraction = np.where(bc_denominator != 0.0, (d4 - d3) / np.where(bc_denominator != 0.0, bc_denominator, 1.0), 0.0)
    bc_edge = b + (c - b) * bc_fraction[:, None]

    closest = np.where(((va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0))[:, None], bc_edge, closest)
    closest = np.where(((vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0))[:, None], ac_edge, closest)
    closest = np.where(((d6 >= 0.0) & (d5 <= d6))[:, None], c, closest)
    closest = np.where(((vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0))[:, None], ab_edge, closest)
    closest = np.where(((d3 >= 0.0) & (d4 <= d3))[:, None], b, closest)
    closest = np.where(((d1 <= 0.0) & (d2 <= 0.0))[:, None], a, closest)
    return np.linalg.norm(closest - point, axis=1), closest


def closest_golden(
    vertices: np.ndarray,
    faces: np.ndarray,
    make_points: Callable[[int], np.ndarray],
    wanted: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact closest points, cross-checked against trimesh, without near-ties.

    A query whose two nearest triangles are within 0.1 mm would make the closest
    point ambiguous, and trimesh tends to snap to its own candidate there, so
    those queries are dropped and more are sampled.
    """
    points: list[np.ndarray] = []
    closest_points: list[np.ndarray] = []
    distances: list[float] = []
    signed_distances: list[float] = []
    for _ in range(50):
        if len(points) >= wanted:
            break
        batch = make_points(wanted)
        trimesh_closest, trimesh_distance, trimesh_signed = mesh_proximity(vertices, faces, batch)
        for index, point in enumerate(batch):
            distance, exact = triangle_distances(vertices, faces, point)
            order = np.argsort(distance)
            if len(order) > 1 and distance[order[1]] - distance[order[0]] < 1.0e-4:
                continue
            best = distance[order[0]]
            if abs(best - float(trimesh_distance[index])) > 1.0e-7:
                raise SystemExit(f"trimesh distance {trimesh_distance[index]} disagrees with exact {best}")
            if np.linalg.norm(exact[order[0]] - trimesh_closest[index]) > 1.0e-6:
                raise SystemExit("trimesh closest point disagrees with exact geometry")
            if abs(abs(float(trimesh_signed[index])) - best) > 1.0e-7:
                raise SystemExit("trimesh signed distance magnitude disagrees with exact distance")
            points.append(point)
            closest_points.append(exact[order[0]])
            distances.append(float(best))
            signed_distances.append(float(np.sign(float(trimesh_signed[index]))) * best)
            if len(points) >= wanted:
                break
    if len(points) < wanted:
        raise SystemExit(f"only {len(points)} unambiguous queries found, needed {wanted}")
    return (
        np.stack(points),
        np.stack(closest_points),
        np.asarray(distances),
        np.asarray(signed_distances),
    )


def uniform_points(bounds_min: np.ndarray, bounds_max: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    return bounds_min + rng.random((count, 3)) * (bounds_max - bounds_min)


def near_surface_points(vertices: np.ndarray, faces: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """Surface samples pushed 0.5--20 mm along a random direction."""
    corners = vertices[faces]
    face_index = rng.integers(0, len(faces), size=count)
    barycentric = rng.random((count, 2))
    outside = barycentric.sum(axis=1) > 1.0
    barycentric[outside] = 1.0 - barycentric[outside]
    a = corners[face_index, 0]
    b = corners[face_index, 1]
    c = corners[face_index, 2]
    surface = a + (b - a) * barycentric[:, :1] + (c - a) * barycentric[:, 1:]
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    offset = rng.uniform(0.0005, 0.02, size=(count, 1))
    return surface + direction * offset


def analytic_box_distance(points: np.ndarray, half: float = 0.5) -> np.ndarray:
    """Exact signed distance to the closed cube, used to validate the oracle."""
    separated = np.abs(points) - half
    outside = np.linalg.norm(np.maximum(separated, 0.0), axis=1)
    inside = np.minimum(separated.max(axis=1), 0.0)
    return outside + inside


def mesh_ray_hits(vertices: np.ndarray, faces: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> list[tuple[float, int, tuple[float, float, float]]]:
    """NumPy Moeller-Trumbore over every triangle, sorted by ray parameter."""
    a = vertices[faces[:, 0]]
    b = vertices[faces[:, 1]]
    c = vertices[faces[:, 2]]
    edge1 = b - a
    edge2 = c - a
    pvec = np.cross(direction, edge2)
    determinant = np.einsum("ij,ij->i", edge1, pvec)
    hits = []
    for index in np.nonzero(determinant != 0.0)[0]:
        inverse = 1.0 / determinant[index]
        tvec = origin - a[index]
        u = float(tvec @ pvec[index]) * inverse
        if u < 0.0 or u > 1.0:
            continue
        qvec = np.cross(tvec, edge1[index])
        v = float(qvec @ direction) * inverse
        if v < 0.0 or u + v > 1.0:
            continue
        t = float(edge2[index] @ qvec) * inverse
        if t < 0.0:
            continue
        hits.append((t, int(index), (1.0 - u - v, u, v)))
    hits.sort()
    return hits


def mesh_ray_cases(
    vertices: np.ndarray,
    faces: np.ndarray,
    count: int,
    rng: np.random.Generator,
    center: np.ndarray,
    spread: float,
    miss_fraction: float,
) -> dict[str, object]:
    """Rays that hit the surface unambiguously, plus a few recorded misses."""
    required_misses = max(8, count // 20)
    origins: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    distances: list[float | None] = []
    points: list[np.ndarray | None] = []
    triangles: list[int] = []
    accepted = 0
    misses = 0
    for _ in range(count * 200):
        if accepted >= count and misses >= required_misses:
            break
        origin = center + rng.uniform(-spread, spread, size=3)
        target = center + rng.uniform(-spread, spread, size=3)
        direction = target - origin
        length = float(np.linalg.norm(direction))
        if length < 1.0e-6:
            continue
        direction = direction / length
        if rng.random() < miss_fraction:
            direction = -direction
        hits = mesh_ray_hits(vertices, faces, origin, direction)
        if hits:
            best_t, best_face, barycentric = hits[0]
            if accepted >= count or best_t < 1.0e-3 or min(barycentric) < 5.0e-3:
                continue
            if len(hits) > 1 and hits[1][0] - best_t < 1.0e-3:
                continue
            accepted += 1
            origins.append(origin)
            directions.append(direction)
            distances.append(best_t)
            points.append(origin + direction * best_t)
            triangles.append(best_face)
        else:
            if misses >= required_misses:
                continue
            misses += 1
            origins.append(origin)
            directions.append(direction)
            distances.append(None)
            points.append(None)
            triangles.append(-1)
    if accepted < count:
        raise SystemExit(f"only {accepted} unambiguous rays found, needed {count}")
    return {
        "origins": f32_rows(np.stack(origins)),
        "directions": f32_rows(np.stack(directions)),
        "distance": [None if value is None else f32(value) for value in distances],
        "points": [None if value is None else [f32(component) for component in value] for value in points],
        "triangles": triangles,
    }


def mesh_cases() -> dict[str, object]:
    """Mesh closest-point, signed-distance, and ray goldens for the crate fixtures."""
    fixture = MESH_FIXTURES / "franka_link1.obj"
    if sha256(fixture) != sha256(FRANKA_MESH_SOURCE):
        raise SystemExit(f"{fixture} is not the repository Franka link1 mesh")
    rng = np.random.default_rng(MESH_SEED)

    franka_vertices, franka_faces = read_obj_triangles(fixture)
    franka_min = franka_vertices.min(axis=0)
    franka_max = franka_vertices.max(axis=0)

    def franka_points(count: int) -> np.ndarray:
        surface_count = count * 3 // 10
        return np.concatenate(
            [
                uniform_points(franka_min - 0.06, franka_max + 0.06, count - surface_count, rng),
                near_surface_points(franka_vertices, franka_faces, surface_count, rng),
            ],
            axis=0,
        )

    franka_queries, franka_closest, franka_distance, _ = closest_golden(
        franka_vertices, franka_faces, franka_points, FRANKA_QUERY_COUNT
    )

    cube_vertices, cube_faces = read_obj_triangles(MESH_FIXTURES / "unit_cube.obj")

    def cube_points(count: int) -> np.ndarray:
        return uniform_points(np.full(3, -0.95), np.full(3, 0.95), count, rng)

    cube_queries, cube_closest, cube_distance, cube_signed = closest_golden(
        cube_vertices, cube_faces, cube_points, CUBE_QUERY_COUNT
    )
    analytic = analytic_box_distance(cube_queries)
    analytic_error = float(np.max(np.abs(cube_signed - analytic)))
    if analytic_error > 1.0e-6:
        raise SystemExit(f"cube sign disagrees with the analytic box SDF by {analytic_error}")
    distance_error = float(np.max(np.abs(cube_distance - np.abs(analytic))))
    if distance_error > 1.0e-6:
        raise SystemExit(f"cube distance disagrees with the analytic box SDF by {distance_error}")

    cube_rays = mesh_ray_cases(cube_vertices, cube_faces, RAY_COUNT, rng, np.zeros(3), 1.6, 0.12)
    franka_rays = mesh_ray_cases(
        franka_vertices,
        franka_faces,
        RAY_COUNT,
        rng,
        (franka_min + franka_max) / 2.0,
        0.35,
        0.12,
    )

    return {
        "generator": "tests/expected/generate_expected.py",
        "oracle": (
            "closest points and distances are an independent NumPy Voronoi-region evaluation, "
            "cross-checked against trimesh's proximity query; queries whose two nearest triangles "
            "are within 0.1 mm are dropped because their closest point is ambiguous"
        ),
        "signed_distance_convention": (
            "negative inside and positive outside (cuRobo/Warp); the sign comes from trimesh's "
            "containment test, which reports outside negative, and is validated against the "
            "analytic unit-cube SDF"
        ),
        "open_surface_note": (
            "franka_link1 is not watertight, so it carries unsigned distances only; "
            "unit_cube is closed and carries signed distances"
        ),
        "franka_link1": {
            "file": "franka_link1.obj",
            "source": "curobo/content/assets/robot/franka_description/meshes/collision/link1.obj",
            "source_sha256": sha256(FRANKA_MESH_SOURCE),
            "vertex_count": int(len(franka_vertices)),
            "triangle_count": int(len(franka_faces)),
            "bounds": [f32_list(franka_min), f32_list(franka_max)],
            "queries": f32_rows(franka_queries),
            "closest": f32_rows(franka_closest),
            "distance": f32_list(franka_distance),
        },
        "unit_cube": {
            "file": "unit_cube.obj",
            "vertex_count": int(len(cube_vertices)),
            "triangle_count": int(len(cube_faces)),
            "queries": f32_rows(cube_queries),
            "closest": f32_rows(cube_closest),
            "distance": f32_list(cube_distance),
            "signed_distance": f32_list(cube_signed),
            "analytic_max_error": f32(analytic_error),
        },
        "rays": {"unit_cube": cube_rays, "franka_link1": franka_rays},
    }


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

    mesh = mesh_cases()
    (out / "mesh_queries.json").write_text(json.dumps(mesh, separators=(",", ":")) + "\n")
    print(
        "wrote",
        out / "scene_defaults.json",
        out / "voxel_sdf.json",
        out / "mesh_queries.json",
        f"({mesh['franka_link1']['triangle_count']} franka triangles,",
        f"{len(mesh['franka_link1']['queries'])} franka queries,",
        f"{len(mesh['unit_cube']['queries'])} cube queries, cube analytic max error",
        f"{mesh['unit_cube']['analytic_max_error']})",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
