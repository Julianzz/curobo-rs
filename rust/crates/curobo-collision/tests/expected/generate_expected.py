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

`swept_collision.json` is an independent NumPy evaluation of
`wp_sweep_collision_kernel.py` and `wp_speed_metric.py` with both broadphase
rejections disabled, so the Rust swept query is compared with the unfiltered
reference and any sweep the bounds reject would show up as a lost cost. The
generator also evaluates both bound predicates and refuses to write a case in
which a contributing sweep would have been rejected.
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


# =============================================================================
# Swept collision and speed metric
# =============================================================================

SWEEP_STEPS = 3
SWEEP_DIRECTION_EPS = 0.001
SWEEP_JUMP_SENTINEL = 1000.0
MIN_METRIC_SPEED = 1.0e-3
MIN_METRIC_DT = 1.0e-6
BOUND_EPS = 1.0e-6
MARCH_MARGIN = 1.0e-3
MARCH_MARGINS: list[float] = []


def obstacle_transform(obstacle: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
    pose = np.asarray(obstacle["pose"], dtype=np.float64)
    return quat_to_matrix_wxyz(pose[3:]), pose[:3]


def obstacle_local(obstacle: dict[str, object], world: np.ndarray) -> np.ndarray:
    rotation, translation = obstacle_transform(obstacle)
    return rotation.T @ (np.asarray(world, dtype=np.float64) - translation)


def obstacle_local_bounds(obstacle: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
    """Local `(center, half_extents)` of the box the swept bounds reject against."""
    if obstacle["kind"] == "sphere":
        return np.zeros(3), np.full(3, float(obstacle["radius"]))
    return np.zeros(3), np.asarray(obstacle["dims"], dtype=np.float64) * 0.5


def obstacle_sdf_grad(obstacle: dict[str, object], local: np.ndarray) -> tuple[float, np.ndarray]:
    """Local signed distance and d(-sdf)/d(point), the gradient the kernels use."""
    local = np.asarray(local, dtype=np.float64)
    if obstacle["kind"] == "sphere":
        norm = float(np.linalg.norm(local))
        sdf = norm - float(obstacle["radius"])
        gradient = -local / norm if norm > 1.0e-6 else np.zeros(3)
        return sdf, gradient
    half = np.asarray(obstacle["dims"], dtype=np.float64) * 0.5
    q = np.abs(local) - half
    clamped = np.maximum(q, 0.0)
    outside = float(np.linalg.norm(clamped))
    sdf = outside + min(float(np.max(q)), 0.0)
    if outside > 1.0e-6:
        return sdf, -np.sign(local) * clamped / outside
    gradient = np.zeros(3)
    axis = int(np.argmax(q))
    gradient[axis] = 1.0 if local[axis] < 0.0 else -1.0
    return sdf, gradient


def activate(penetration: float, eta: float) -> tuple[float, float]:
    if penetration <= 0.0:
        return 0.0, 0.0
    if penetration > eta:
        return penetration - 0.5 * eta, 1.0
    return 0.5 * penetration * penetration / eta, penetration / eta


def sweep_jump(penetration: float, radius_adjusted: float) -> float:
    if penetration > 0.0:
        return penetration
    clearance = -penetration
    if clearance >= SWEEP_JUMP_SENTINEL:
        return radius_adjusted
    return max(clearance, radius_adjusted)


def activated_local(
    obstacle: dict[str, object], local: np.ndarray, radius_adjusted: float, eta: float
) -> tuple[np.ndarray, float]:
    sdf, gradient = obstacle_sdf_grad(obstacle, local)
    penetration = -sdf + radius_adjusted
    cost, scale = activate(penetration, eta)
    return np.array([cost, *(scale * gradient)]), penetration


def sweep_segment(
    obstacle: dict[str, object],
    current: np.ndarray,
    neighbor: np.ndarray,
    radius_adjusted: float,
    eta: float,
    current_penetration: float,
    current_contribution: np.ndarray,
) -> np.ndarray:
    segment = neighbor - current
    half_distance = float(np.linalg.norm(segment)) * 0.5
    if half_distance <= 0.0:
        return np.zeros(4)
    contribution = current_contribution.copy()
    jump = sweep_jump(current_penetration, radius_adjusted)
    direction = segment * (0.5 / max(half_distance, SWEEP_DIRECTION_EPS))
    for _ in range(SWEEP_STEPS - 1):
        MARCH_MARGINS.append(abs(jump - half_distance))
        if jump >= half_distance:
            break
        local = current + direction * jump
        sample, penetration = activated_local(obstacle, local, radius_adjusted, eta)
        contribution = contribution + sample
        jump += sweep_jump(penetration, radius_adjusted)
    return contribution


def swept_contribution(
    obstacle: dict[str, object],
    current: np.ndarray,
    previous: np.ndarray,
    following: np.ndarray,
    has_previous: bool,
    has_following: bool,
    radius_adjusted: float,
    eta: float,
) -> np.ndarray:
    """Unfiltered local-frame sweep contribution of one obstacle, as the kernel forms it."""
    current_contribution, current_penetration = activated_local(
        obstacle, current, radius_adjusted, eta
    )
    contribution = current_contribution.copy()
    if has_previous and SWEEP_STEPS > 0:
        contribution = contribution + sweep_segment(
            obstacle,
            current,
            previous,
            radius_adjusted,
            eta,
            current_penetration,
            current_contribution,
        )
    if has_following and SWEEP_STEPS > 0:
        contribution = contribution + sweep_segment(
            obstacle,
            current,
            following,
            radius_adjusted,
            eta,
            current_penetration,
            current_contribution,
        )
    if contribution[0] <= 0.0:
        return np.zeros(4)
    rotation, _ = obstacle_transform(obstacle)
    return np.array([contribution[0], *(rotation @ contribution[1:])])


def speed_metric(
    contribution: np.ndarray,
    previous: np.ndarray,
    current: np.ndarray,
    following: np.ndarray,
    dt: float,
) -> np.ndarray:
    if contribution[0] <= 0.0:
        return contribution
    dt = max(dt, MIN_METRIC_DT)
    velocity = 0.5 / dt * (following - previous)
    speed = float(np.linalg.norm(velocity))
    if speed < MIN_METRIC_SPEED:
        return contribution
    acceleration = 1.0 / (dt * dt) * (previous + following - 2.0 * current)
    direction = velocity / speed
    curvature = acceleration / (speed * speed)
    gradient = contribution[1:]
    orthogonal_gradient = gradient - float(direction @ gradient) * direction
    orthogonal_curvature = curvature - float(direction @ curvature) * direction
    scaled = speed * (orthogonal_gradient - contribution[0] * orthogonal_curvature)
    return np.array([speed * contribution[0], *scaled])


def swept_box_outside(
    obstacle: dict[str, object],
    current: np.ndarray,
    previous: np.ndarray,
    following: np.ndarray,
    radius_adjusted: float,
) -> bool:
    """The local swept-box rejection of `data_obstacle_bounds.py`."""
    center, half = obstacle_local_bounds(obstacle)
    lower = np.minimum(current, np.minimum(0.5 * (current + previous), 0.5 * (current + following))) - center
    upper = np.maximum(current, np.maximum(0.5 * (current + previous), 0.5 * (current + following))) - center
    scale = max(1.0, float(np.max(np.abs(center))), float(np.max(np.abs(half))))
    padding = radius_adjusted + BOUND_EPS * scale
    return bool(np.any(lower > half + padding) or np.any(upper < -half - padding))


def world_aabb_outside(
    obstacle: dict[str, object], current_world: np.ndarray, reach: float
) -> bool:
    """The obstacle world-AABB rejection of `compute_swept_sphere_clearance_lower_bound`."""
    center, half = obstacle_local_bounds(obstacle)
    rotation, translation = obstacle_transform(obstacle)
    world_center = rotation @ center + translation
    world_extent = np.abs(rotation) @ half
    return bool(
        float(np.max(np.abs(np.asarray(current_world, dtype=np.float64) - world_center) - world_extent - reach))
        > 0.0
    )


def swept_case(
    name: str,
    obstacles: list[dict[str, object]],
    trajectories: list[np.ndarray],
    radii: list[float],
    dt: float,
    activation_distance: float,
    enable_speed_metric: bool,
    sum_distance: bool,
    weight: float = 1.0,
) -> dict[str, object]:
    """Evaluate unfiltered swept costs for one case and check the bounds stay sound."""
    batch = len(trajectories)
    horizon = int(trajectories[0].shape[0])
    count = len(radii)
    distance = np.zeros((batch, horizon, count))
    gradient = np.zeros((batch, horizon, count, 4))
    without_metric = np.zeros((batch, horizon, count))
    colliding_pairs = 0
    rejected_pairs = 0
    rejected_colliding_pairs = 0
    for b, trajectory in enumerate(trajectories):
        trajectory = np.asarray(trajectory, dtype=np.float64)
        assert trajectory.shape == (horizon, 3), f"{name} batch {b} has the wrong path shape"
        for h in range(horizon):
            current = trajectory[h]
            previous = trajectory[h - 1] if h > 0 else current
            following = trajectory[h + 1] if h + 1 < horizon else current
            has_previous = h > 0
            has_following = h + 1 < horizon
            reach = 0.0
            if has_previous:
                reach = max(reach, 0.5 * float(np.max(np.abs(previous - current))))
            if has_following:
                reach = max(reach, 0.5 * float(np.max(np.abs(following - current))))
            for sphere, radius in enumerate(radii):
                radius_adjusted = radius + activation_distance
                total = np.zeros(4)
                for obstacle in obstacles:
                    local_current = obstacle_local(obstacle, current)
                    local_previous = obstacle_local(obstacle, previous) if has_previous else local_current
                    local_following = obstacle_local(obstacle, following) if has_following else local_current
                    contribution = swept_contribution(
                        obstacle,
                        local_current,
                        local_previous,
                        local_following,
                        has_previous,
                        has_following,
                        radius_adjusted,
                        activation_distance,
                    )
                    rejected = swept_box_outside(
                        obstacle, local_current, local_previous, local_following, radius_adjusted
                    ) or world_aabb_outside(obstacle, current, radius_adjusted + reach)
                    if rejected:
                        rejected_pairs += 1
                        if contribution[0] > 0.0:
                            rejected_colliding_pairs += 1
                    total = total + contribution
                weighted = weight * total
                without_metric[b, h, sphere] = weighted[0]
                if enable_speed_metric and has_previous and has_following:
                    weighted = speed_metric(weighted, previous, current, following, dt)
                distance[b, h, sphere] = weighted[0]
                gradient[b, h, sphere] = [weighted[1], weighted[2], weighted[3], 0.0]
                if weighted[0] > 0.0:
                    colliding_pairs += 1
    if rejected_colliding_pairs != 0:
        raise SystemExit(
            f"{name}: {rejected_colliding_pairs} contributing sweeps were rejected by the bounds"
        )
    if colliding_pairs == 0:
        raise SystemExit(f"{name}: the case has no collision and proves nothing")
    reduced = distance.sum(axis=-1) if sum_distance else distance
    return {
        "name": name,
        "obstacles": [
            {
                "kind": obstacle["kind"],
                **({"dims": f32_list(obstacle["dims"])} if obstacle["kind"] == "cuboid" else {}),
                **({"radius": f32(obstacle["radius"])} if obstacle["kind"] == "sphere" else {}),
                "pose": f32_list(obstacle["pose"]),
            }
            for obstacle in obstacles
        ],
        "spheres": [
            [
                [f32_list(trajectory[h]) + [f32(radius)] for radius in radii]
                for h in range(horizon)
            ]
            for trajectory in trajectories
        ],
        "dt": f32(dt),
        "weight": f32(weight),
        "activation_distance": f32(activation_distance),
        "enable_speed_metric": enable_speed_metric,
        "sum_distance": sum_distance,
        "distance": f32_list(reduced.reshape(-1)),
        "distance_without_metric": f32_list(without_metric.reshape(-1)),
        "distance_shape": (
            [batch * horizon] if sum_distance else [batch * horizon, count]
        ),
        "gradient": f32_rows(gradient.reshape(-1, 4)),
        "colliding_pairs": colliding_pairs,
        "bound_rejected_pairs": rejected_pairs,
        "bound_rejected_colliding_pairs": rejected_colliding_pairs,
    }


def swept_cases() -> dict[str, object]:
    """Swept-collision and speed-metric goldens from an unfiltered NumPy evaluation."""
    yaw = np.array([0.9659258262890683, 0.0, 0.0, 0.25881904510252074])
    rotated = {"kind": "cuboid", "pose": [0.0, 0.0, 0.0, *yaw], "dims": [0.6, 0.4, 0.4]}
    straight_x = np.array([[-1.0, 0.0, 0.0], [-0.6, 0.0, 0.0], [-0.2, 0.0, 0.0], [0.2, 0.0, 0.0], [0.6, 0.0, 0.0], [1.0, 0.0, 0.0]])
    clear_offset = straight_x + np.array([0.0, 0.0, 0.6])

    ball = {"kind": "sphere", "pose": [0.2, -0.1, 0.0, 1.0, 0.0, 0.0, 0.0], "radius": 0.25}
    ball_path = np.array([[-1.2, 0.1, 0.0], [-0.6, 0.1, 0.0], [0.0, 0.1, 0.0], [0.6, 0.1, 0.0], [1.2, 0.1, 0.0]])

    unit_box = {"kind": "cuboid", "pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], "dims": [1.0, 1.0, 1.0]}
    fast_step = np.array([[-0.3, 0.0, 0.0], [1.2, 0.0, 0.0], [2.7, 0.0, 0.0]])

    turn = np.linspace(-0.6, 0.6, 6)
    arc_a = np.stack([0.7 * np.sin(turn), 0.35 * (1.0 - np.cos(turn)), np.zeros_like(turn)], axis=1)
    arc_b = arc_a + np.array([0.0, 0.25, 0.0])
    arc_c = arc_a + np.array([0.0, 0.0, 0.12])

    cases = [
        swept_case(
            "cuboid_crossing",
            [rotated],
            [straight_x, clear_offset],
            [0.05],
            dt=0.1,
            activation_distance=0.02,
            enable_speed_metric=False,
            sum_distance=False,
            weight=1.5,
        ),
        swept_case(
            "sphere_crossing",
            [ball],
            [ball_path],
            [0.08, 0.03],
            dt=0.05,
            activation_distance=0.0,
            enable_speed_metric=False,
            sum_distance=False,
        ),
        swept_case(
            "high_speed_step",
            [unit_box],
            [fast_step],
            [0.05],
            dt=0.1,
            activation_distance=0.01,
            enable_speed_metric=False,
            sum_distance=False,
        ),
        swept_case(
            "speed_metric_arc",
            [rotated, ball],
            [arc_a, arc_c],
            [0.05, 0.04, 0.06],
            dt=0.1,
            activation_distance=0.01,
            enable_speed_metric=True,
            sum_distance=False,
        ),
        swept_case(
            "summed_speed_metric",
            [rotated, ball],
            [arc_a, arc_b],
            [0.05, 0.04],
            dt=0.1,
            activation_distance=0.015,
            enable_speed_metric=True,
            sum_distance=True,
            weight=1.0,
        ),
    ]
    margin = min(MARCH_MARGINS)
    if margin < MARCH_MARGIN:
        raise SystemExit(
            f"a sweep sample sits {margin} m from its half-step, so f32 rounding could flip the "
            "marching branch; move the fixture geometry"
        )
    return {
        "generator": "tests/expected/generate_expected.py",
        "oracle": (
            "independent NumPy evaluation of wp_sweep_collision_kernel.py with both broadphase "
            "rejections disabled, so the Rust query is compared with the unfiltered reference"
        ),
        "sweep_steps": SWEEP_STEPS,
        "marching_margin": f32(margin),
        "no_false_negative_rule": (
            "a (state, sphere, obstacle) whose unfiltered contribution is positive must not be "
            "rejected by either swept bound"
        ),
        "cases": cases,
    }


SPHERE_FIT_METRICS = {"interior_samples": 2048, "surface_samples": 2048, "sphere_surface_samples": 128}
SPHERE_FIT_NUM_SPHERES = 32
GOLDEN_ANGLE = np.float32(2.3999632)
SURFACE_SEQUENCE_A = np.float32(0.7548776)
SURFACE_SEQUENCE_B = np.float32(0.5698403)


def oriented_signed_distance(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """Signed distance with the Warp `mesh_query_point` closest-face-normal sign."""
    points = np.asarray(points, dtype=np.float64)
    closest, distance, face = trimesh.proximity.closest_point(mesh, points)
    normals = mesh.face_normals[face]
    facing = np.einsum("ij,ij->i", points - closest, normals)
    return distance * np.where(facing >= 0.0, 1.0, -1.0)


def voxel_fit(mesh: trimesh.Trimesh, num_spheres: int, minimum_radius: np.float32 = np.float32(0.0)):
    """Independent NumPy implementation of the documented voxel fit, in float32 grid math."""
    lower = mesh.bounds[0].astype(np.float32)
    upper = mesh.bounds[1].astype(np.float32)
    extents = (upper - lower).astype(np.float32)
    volume = np.float32(extents[0] * extents[1] * extents[2])
    pitch = np.cbrt(np.float32(volume / np.float32(num_spheres)))
    counts = [max(1, int(np.ceil(np.float32(extents[axis] / pitch - np.float32(1e-6))))) for axis in range(3)]
    cell = [np.float32(extents[axis] / np.float32(counts[axis])) for axis in range(3)]
    grid = np.stack(
        np.meshgrid(
            lower[0] + (np.arange(counts[0], dtype=np.float32) + np.float32(0.5)) * cell[0],
            lower[1] + (np.arange(counts[1], dtype=np.float32) + np.float32(0.5)) * cell[1],
            lower[2] + (np.arange(counts[2], dtype=np.float32) + np.float32(0.5)) * cell[2],
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    signed = oriented_signed_distance(mesh, grid)
    radius = (-signed).astype(np.float32)
    keep = (signed < 0.0) & (radius > minimum_radius)
    centers = grid[keep]
    radii = radius[keep]
    candidate_count = int(centers.shape[0])
    order = np.lexsort((centers[:, 2], centers[:, 1], centers[:, 0], -radii))
    centers = centers[order][:num_spheres]
    radii = radii[order][:num_spheres]
    return {
        "voxel_pitch": np.float32(pitch),
        "candidate_count": candidate_count,
        "spheres": [[float(value) for value in center] + [float(radius)] for center, radius in zip(centers, radii)],
    }


def halton(index: int, base: int) -> np.float32:
    result = np.float32(0.0)
    scale = np.float32(1.0) / np.float32(base)
    while index > 0:
        result = np.float32(result + np.float32(index % base) * scale)
        index //= base
        scale = np.float32(scale / np.float32(base))
    return result


def nearest_rank(values: np.ndarray, percent: int) -> float:
    if values.size == 0:
        return 0.0
    ordered = np.sort(values)
    rank = max(1, -(-percent * ordered.size // 100))
    return float(ordered[rank - 1])


def halton_interior_samples(mesh: trimesh.Trimesh, count: int) -> np.ndarray:
    """Interior points of the documented Halton set, in float32 sampling math."""
    lower = mesh.bounds[0].astype(np.float32)
    upper = mesh.bounds[1].astype(np.float32)
    extents = (upper - lower).astype(np.float32)
    budget = count * 8
    candidates = np.array(
        [
            [
                np.float32(lower[0] + halton(index, 2) * extents[0]),
                np.float32(lower[1] + halton(index, 3) * extents[1]),
                np.float32(lower[2] + halton(index, 5) * extents[2]),
            ]
            for index in range(1, budget + 1)
        ],
        dtype=np.float32,
    )
    inside = oriented_signed_distance(mesh, candidates) < 0.0
    return candidates[inside][:count]


def fibonacci_unit_directions(count: int) -> np.ndarray:
    """The documented deterministic unit-sphere directions, in float32."""
    sample_z = np.float32(1.0) - np.float32(2.0) * (
        np.arange(count, dtype=np.float32) + np.float32(0.5)
    ) / np.float32(count)
    ring = np.sqrt(np.maximum(np.float32(1.0) - sample_z * sample_z, np.float32(0.0)))
    angle = GOLDEN_ANGLE * np.arange(count, dtype=np.float32)
    return np.stack([ring * np.cos(angle), ring * np.sin(angle), sample_z], axis=1)


def sphere_fit_metrics(mesh: trimesh.Trimesh, centers: np.ndarray, radii: np.ndarray, cfg: dict[str, int]) -> dict[str, float]:
    """Independent NumPy evaluation of the documented deterministic sample sets."""
    lower = mesh.bounds[0].astype(np.float32)
    upper = mesh.bounds[1].astype(np.float32)
    extents = (upper - lower).astype(np.float32)

    interior = halton_interior_samples(mesh, cfg["interior_samples"])
    distances = np.linalg.norm(interior[:, None, :].astype(np.float64) - centers[None, :, :].astype(np.float64), axis=2)
    covered = (distances < radii[None, :].astype(np.float64)).any(axis=1)
    coverage = float(covered.mean()) if covered.size else 0.0

    directions = cfg["sphere_surface_samples"]
    samples = int(centers.shape[0]) * directions
    unit = fibonacci_unit_directions(directions)
    surface_points = np.concatenate(
        [centers[index] + radii[index] * unit for index in range(centers.shape[0])],
        axis=0,
    )
    signed = oriented_signed_distance(mesh, surface_points)
    protruding = np.abs(signed[signed > 0.0])
    protrusion = float(protruding.size / samples) if samples else 0.0
    protrusion_mean = float(protruding.mean()) if protruding.size else 0.0
    protrusion_p95 = nearest_rank(protruding, 95)

    triangle_corners = [mesh.triangles[index] for index in range(len(mesh.triangles))]
    areas = np.array([0.5 * np.linalg.norm(np.cross(corners[1] - corners[0], corners[2] - corners[0])) for corners in triangle_corners], dtype=np.float32)
    cumulative = np.cumsum(areas).astype(np.float32)
    total = np.float32(cumulative[-1])
    gaps = []
    for sample in range(cfg["surface_samples"]):
        target = np.float32(np.float32(sample + 0.5) / np.float32(cfg["surface_samples"]) * total)
        index = int(np.minimum(np.searchsorted(cumulative, target, side="left"), len(cumulative) - 1))
        corners = triangle_corners[index]
        r1 = np.float32(np.float32(0.5) + np.float32(sample) * SURFACE_SEQUENCE_A)
        r1 = np.float32(r1 - np.floor(r1))
        r2 = np.float32(np.float32(0.5) + np.float32(sample) * SURFACE_SEQUENCE_B)
        r2 = np.float32(r2 - np.floor(r2))
        root = np.sqrt(r1)
        point = corners[0] + (corners[1] - corners[0]) * (np.float32(1.0) - root) + (corners[2] - corners[0]) * (r2 * root)
        nearest = np.min(np.linalg.norm(centers.astype(np.float64) - point, axis=1) - radii.astype(np.float64))
        gaps.append(max(0.0, float(nearest)))
    gaps = np.array(gaps)
    gap_mean = float(gaps.mean()) if gaps.size else 0.0
    gap_p95 = nearest_rank(gaps, 95)
    max_gap = float(gaps.max()) if gaps.size else 0.0

    sphere_volume = np.float32(0.0)
    for radius in radii:
        sphere_volume = np.float32(sphere_volume + np.float32(radius * radius * radius))
    sphere_volume = np.float32(sphere_volume * np.float32(4.0 / 3.0 * np.pi))
    if mesh.is_watertight and mesh.volume > 0.0:
        mesh_volume = float(mesh.volume)
    else:
        mesh_volume = float(np.float32(extents[0] * extents[1] * extents[2]))
    return {
        "num_spheres": int(centers.shape[0]),
        "coverage": coverage,
        "protrusion": protrusion,
        "protrusion_dist_mean": protrusion_mean,
        "protrusion_dist_p95": protrusion_p95,
        "surface_gap_mean": gap_mean,
        "surface_gap_p95": gap_p95,
        "max_uncovered_gap": max_gap,
        "volume_ratio": float(sphere_volume) / max(mesh_volume, 1e-12),
    }


def sphere_fit_cases() -> dict[str, object]:
    """Franka finger voxel fit and metrics, plus the analytic unit-cube fit."""
    finger_path = MESH_FIXTURES / "franka_finger.obj"
    finger = trimesh.load(finger_path, force="mesh", process=False)
    finger_fit = voxel_fit(finger, SPHERE_FIT_NUM_SPHERES)
    centers = np.array([sphere[:3] for sphere in finger_fit["spheres"]], dtype=np.float32)
    radii = np.array([sphere[3] for sphere in finger_fit["spheres"]], dtype=np.float32)
    finger_metrics = sphere_fit_metrics(finger, centers, radii, SPHERE_FIT_METRICS)

    cube = trimesh.load(MESH_FIXTURES / "unit_cube.obj", force="mesh", process=False)
    cube_fit = voxel_fit(cube, 8)
    expected_cube = []
    for x in (-0.25, 0.25):
        for y in (-0.25, 0.25):
            for z in (-0.25, 0.25):
                expected_cube.append([x, y, z, 0.25])
    expected_cube.sort(key=lambda sphere: (-sphere[3], sphere[0], sphere[1], sphere[2]))
    return {
        "generator": "tests/expected/generate_expected.py",
        "oracle": (
            "independent NumPy implementation of the documented voxel fit and metric sample sets; "
            "closest points and face normals come from trimesh, not from Rust"
        ),
        "metric_cfg": SPHERE_FIT_METRICS,
        "franka_finger": {
            "fixture": "tests/fixtures/franka_finger.obj",
            "sha256": sha256(finger_path),
            "triangle_count": int(len(finger.faces)),
            "vertex_count": int(len(finger.vertices)),
            "num_spheres": SPHERE_FIT_NUM_SPHERES,
            "minimum_radius": 0.0,
            "voxel_pitch": float(finger_fit["voxel_pitch"]),
            "candidate_count": finger_fit["candidate_count"],
            "spheres": finger_fit["spheres"],
            "metrics": finger_metrics,
        },
        "unit_cube_analytic": {
            "fixture": "tests/fixtures/unit_cube.obj",
            "num_spheres": 8,
            "voxel_pitch": 0.5,
            "candidate_count": 8,
            "spheres": [[value if index < 3 else float(np.float32(0.25)) for index, value in enumerate(sphere)] for sphere in expected_cube],
            "rule": "a 1 m cube: pitch cbrt(1/8) = 0.5, two cells per axis, every center inscribed with radius 0.25",
        },
    }


MORPHIT_WEIGHTS = {
    "coverage": 1000.0,
    "protrusion": 10.0,
    "tangency": 1.0,
    "overlap": 0.1,
    "protrusion_samples": 128,
}
MORPHIT_METRICS = {"interior_samples": 512, "surface_samples": 256, "sphere_surface_samples": 64}
MORPHIT_CUBE_CONFIG = {
    "num_spheres": 8,
    "iterations": 40,
    "center_lr": 0.005,
    "radius_lr": 0.001,
    "grad_clip_norm": 1.0,
    "loss_weights": MORPHIT_WEIGHTS,
    "density_control_interval": 10,
    "radius_threshold_ratio": 0.01,
    "coverage_threshold_ratio": 0.05,
    "max_spheres": 12,
    "interior_samples": 128,
    "metrics": MORPHIT_METRICS,
}
MORPHIT_FINGER_CONFIG = {
    **MORPHIT_CUBE_CONFIG,
    "num_spheres": 6,
    "iterations": 6,
    "density_control_interval": 0,
}
MULTI_ENV_CFG = {"weight": 1.0, "activation_distance": 0.05, "sum_distance": False, "overwrite_output": True}


def oriented_signed_distance_with_gradient(mesh: trimesh.Trimesh, points: np.ndarray):
    """Signed distance with the Warp sign and the gradient of that value."""
    points = np.asarray(points, dtype=np.float64)
    closest, distance, face = trimesh.proximity.closest_point(mesh, points)
    normals = mesh.face_normals[face]
    facing = np.einsum("ij,ij->i", points - closest, normals)
    sign = np.where(facing >= 0.0, 1.0, -1.0)
    safe = np.where(distance > 1e-8, distance, 1.0)
    gradient = (points - closest) * (sign / safe)[:, None]
    gradient[distance <= 1e-8] = 0.0
    return distance * sign, gradient


def morphit_extent(mesh: trimesh.Trimesh) -> float:
    extents = (mesh.bounds[1] - mesh.bounds[0]).astype(np.float32)
    return float(np.sqrt(extents[0] * extents[0] + extents[1] * extents[1] + extents[2] * extents[2]))


def morphit_objective(mesh, centers, radii, interior_samples, protrusion_samples, weights):
    """Independent NumPy evaluation of the four MorphIt losses and their gradient."""
    centers = np.asarray(centers, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    count = centers.shape[0]
    extent = morphit_extent(mesh)
    temperature = extent * 0.01
    scale = extent * extent
    center_gradient = np.zeros((count, 3))
    radius_gradient = np.zeros(count)

    interior = halton_interior_samples(mesh, interior_samples).astype(np.float64)
    samples = interior.shape[0]
    gaps = np.zeros((samples, count))
    soft_min = np.zeros(samples)
    for sample in range(samples):
        gaps[sample] = np.linalg.norm(interior[sample] - centers, axis=1) - radii
        top = np.max(-gaps[sample] / temperature)
        soft_min[sample] = -temperature * (top + np.log(np.sum(np.exp(-gaps[sample] / temperature - top))))
    coverage = float(np.mean(np.maximum(soft_min, 0.0) ** 2) / scale)
    for sample in range(samples):
        if soft_min[sample] <= 0.0:
            continue
        top = np.max(-gaps[sample] / temperature)
        log_sum = top + np.log(np.sum(np.exp(-gaps[sample] / temperature - top)))
        d_loss = weights["coverage"] * 2.0 * soft_min[sample] / (samples * scale)
        probability = np.exp(-gaps[sample] / temperature - log_sum)
        offset = interior[sample] - centers
        distance = np.linalg.norm(offset, axis=1)
        unit = np.zeros_like(offset)
        moving = distance > 0.0
        unit[moving] = offset[moving] / distance[moving, None]
        center_gradient -= unit * (d_loss * probability)[:, None]
        radius_gradient -= d_loss * probability

    directions = fibonacci_unit_directions(protrusion_samples).astype(np.float64)
    per_sphere = np.zeros(count)
    worst_sdf = np.zeros(count)
    worst_gradient = np.zeros((count, 3))
    worst_direction = np.zeros((count, 3))
    for sphere in range(count):
        for direction in directions:
            point = centers[sphere] + direction * radii[sphere]
            signed, gradient = oriented_signed_distance_with_gradient(mesh, point[None, :])
            penalty = max(float(signed[0]), 0.0) ** 2
            if penalty > per_sphere[sphere]:
                per_sphere[sphere] = penalty
                worst_sdf[sphere] = signed[0]
                worst_gradient[sphere] = gradient[0]
                worst_direction[sphere] = direction
    top = np.max(per_sphere / temperature)
    log_sum = top + np.log(np.sum(np.exp(per_sphere / temperature - top)))
    protrusion = float(temperature * log_sum / scale)
    for sphere in range(count):
        if per_sphere[sphere] <= 0.0:
            continue
        probability = np.exp(per_sphere[sphere] / temperature - log_sum)
        factor = weights["protrusion"] * probability / scale * 2.0 * max(worst_sdf[sphere], 0.0)
        center_gradient[sphere] += worst_gradient[sphere] * factor
        radius_gradient[sphere] += worst_gradient[sphere].dot(worst_direction[sphere]) * factor

    tangency = 0.0
    for sphere in range(count):
        signed, gradient = oriented_signed_distance_with_gradient(mesh, centers[sphere][None, :])
        gap = abs(float(signed[0])) - radii[sphere]
        if gap <= 0.0:
            continue
        tangency += gap * gap
        factor = weights["tangency"] * 2.0 * gap / (count * scale)
        sign = 1.0 if signed[0] >= 0.0 else -1.0
        center_gradient[sphere] += gradient[0] * (factor * sign)
        radius_gradient[sphere] -= factor
    tangency = tangency / (count * scale)

    overlap = 0.0
    overlap_scale = (count * count) * extent
    for first in range(count):
        for second in range(count):
            if first == second:
                continue
            offset = centers[second] - centers[first]
            distance = np.linalg.norm(offset)
            intersection = radii[first] + radii[second] - distance
            if intersection <= 0.0:
                continue
            overlap += intersection
            factor = weights["overlap"] / overlap_scale
            if distance > 0.0:
                unit = offset * (factor / distance)
                center_gradient[first] += unit
                center_gradient[second] -= unit
            radius_gradient[first] += factor
            radius_gradient[second] += factor
    overlap = overlap / overlap_scale

    return (
        {"coverage": coverage, "protrusion": protrusion, "tangency": tangency, "overlap": overlap},
        center_gradient,
        radius_gradient,
    )


def morphit_weighted_total(loss: dict[str, float], weights: dict[str, float]) -> float:
    return sum(weights[key] * loss[key] for key in ("coverage", "protrusion", "tangency", "overlap"))


def morphit_adam_step(centers, radii, center_gradient, radius_gradient, moments, step, cfg) -> None:
    correction1 = 1.0 - 0.9**step
    correction2_sqrt = np.sqrt(1.0 - 0.999**step)
    norm = np.sqrt(np.sum(center_gradient * center_gradient))
    center_scale = cfg["grad_clip_norm"] / (norm + 1e-6) if norm > cfg["grad_clip_norm"] else 1.0
    norm = np.sqrt(np.sum(radius_gradient * radius_gradient))
    radius_scale = cfg["grad_clip_norm"] / (norm + 1e-6) if norm > cfg["grad_clip_norm"] else 1.0
    moment, variance = moments["center"]
    moment[:] = 0.9 * moment + 0.1 * center_gradient * center_scale
    variance[:] = 0.999 * variance + 0.001 * (center_gradient * center_scale) ** 2
    centers -= cfg["center_lr"] / correction1 * moment / (np.sqrt(variance) / correction2_sqrt + 1e-8)
    moment, variance = moments["radius"]
    moment[:] = 0.9 * moment + 0.1 * radius_gradient * radius_scale
    variance[:] = 0.999 * variance + 0.001 * (radius_gradient * radius_scale) ** 2
    radii -= cfg["radius_lr"] / correction1 * moment / (np.sqrt(variance) / correction2_sqrt + 1e-8)


def morphit_train(mesh: trimesh.Trimesh, cfg: dict[str, object]):
    """Independent NumPy MorphIt training loop on the documented sample sets."""
    seed = voxel_fit(mesh, cfg["num_spheres"])
    centers = np.array([sphere[:3] for sphere in seed["spheres"]], dtype=np.float64)
    radii = np.array([sphere[3] for sphere in seed["spheres"]], dtype=np.float64)
    moments = {
        "center": (np.zeros_like(centers), np.zeros_like(centers)),
        "radius": (np.zeros_like(radii), np.zeros_like(radii)),
    }
    weights = cfg["loss_weights"]
    extent = morphit_extent(mesh)
    losses = []
    last_density_control = 0
    adam_step = 0
    for iteration in range(cfg["iterations"]):
        loss, center_gradient, radius_gradient = morphit_objective(
            mesh, centers, radii, cfg["interior_samples"], weights["protrusion_samples"], weights
        )
        losses.append({key: float(value) for key, value in loss.items()})
        adam_step += 1
        morphit_adam_step(centers, radii, center_gradient, radius_gradient, moments, adam_step, cfg)
        radii = np.maximum(radii, 1e-6)
        if (
            cfg["density_control_interval"] > 0
            and iteration > 0
            and iteration - last_density_control >= cfg["density_control_interval"]
        ):
            keep = radii >= cfg["radius_threshold_ratio"] * extent
            if not keep.any():
                keep[np.argmax(radii)] = True
            removed = int((~keep).sum())
            if removed:
                centers = centers[keep]
                radii = radii[keep]
                moments = {
                    "center": (np.zeros_like(centers), np.zeros_like(centers)),
                    "radius": (np.zeros_like(radii), np.zeros_like(radii)),
                }
            max_spheres = cfg["max_spheres"] or min(cfg["num_spheres"] * 2, 50)
            space = max_spheres - centers.shape[0]
            added = 0
            if space > 0:
                interior = halton_interior_samples(mesh, cfg["interior_samples"]).astype(np.float64)
                if interior.shape[0]:
                    gaps = (
                        np.linalg.norm(interior[:, None, :] - centers[None, :, :], axis=2)
                        - radii[None, :]
                    )
                    min_coverage = gaps.min(axis=1)
                    poor = min_coverage > cfg["coverage_threshold_ratio"] * extent
                    if poor.any():
                        scores = min_coverage[poor]
                        points = interior[poor]
                        chosen = []
                        repel = radii.min() * 0.5
                        for index in np.argsort(-scores, kind="stable"):
                            if len(chosen) >= space:
                                break
                            point = points[index]
                            if np.min(np.linalg.norm(centers - point, axis=1)) < repel:
                                continue
                            if chosen and np.min(np.linalg.norm(np.array(chosen) - point, axis=1)) < repel:
                                continue
                            chosen.append(point)
                        if chosen:
                            new_centers = np.array(chosen)
                            signed, _ = oriented_signed_distance_with_gradient(mesh, new_centers)
                            centers = np.vstack([centers, new_centers])
                            radii = np.concatenate([radii, np.maximum(np.abs(signed), 1e-4)])
                            added = len(chosen)
            if removed or added:
                moments = {
                    "center": (np.zeros_like(centers), np.zeros_like(centers)),
                    "radius": (np.zeros_like(radii), np.zeros_like(radii)),
                }
                adam_step = 0
            last_density_control = iteration
    keep = radii >= cfg["radius_threshold_ratio"] * extent
    if not keep.any():
        keep = np.zeros_like(keep)
        keep[np.argmax(radii)] = True
    return centers[keep], radii[keep], losses


def morphit_gradient_self_check(mesh, centers, radii, interior_samples, protrusion_samples, weights, step=1e-6):
    """Compare the analytic objective gradient with a central difference."""
    _, analytic_centers, analytic_radii = morphit_objective(
        mesh, centers, radii, interior_samples, protrusion_samples, weights
    )
    numeric_centers = np.zeros_like(analytic_centers)
    for sphere in range(centers.shape[0]):
        for axis in range(3):
            delta = np.zeros_like(centers)
            delta[sphere, axis] = step
            plus = morphit_objective(mesh, centers + delta, radii, interior_samples, protrusion_samples, weights)[0]
            minus = morphit_objective(mesh, centers - delta, radii, interior_samples, protrusion_samples, weights)[0]
            numeric_centers[sphere, axis] = (
                morphit_weighted_total(plus, weights) - morphit_weighted_total(minus, weights)
            ) / (2 * step)
    numeric_radii = np.zeros_like(analytic_radii)
    for sphere in range(radii.shape[0]):
        delta = np.zeros_like(radii)
        delta[sphere] = step
        plus = morphit_objective(mesh, centers, radii + delta, interior_samples, protrusion_samples, weights)[0]
        minus = morphit_objective(mesh, centers, radii - delta, interior_samples, protrusion_samples, weights)[0]
        numeric_radii[sphere] = (
            morphit_weighted_total(plus, weights) - morphit_weighted_total(minus, weights)
        ) / (2 * step)
    return {
        "center_max_relative_error": float(
            np.max(np.abs(analytic_centers - numeric_centers) / np.maximum(1.0, np.abs(numeric_centers)))
        ),
        "radius_max_relative_error": float(
            np.max(np.abs(analytic_radii - numeric_radii) / np.maximum(1.0, np.abs(numeric_radii)))
        ),
    }


def estimate_sphere_count(mesh: trimesh.Trimesh, sphere_density: float) -> int:
    """Independent NumPy evaluation of the sphere-count heuristic."""
    extents = mesh.bounds[1] - mesh.bounds[0]
    volume_cm3 = float(np.prod(extents * 100))
    count = int(sphere_density * (1.0 / 15.0) * volume_cm3)
    cap = max(int(100 * sphere_density), 3)
    return max(min(cap, count), 3)


def perturbed_spheres(mesh: trimesh.Trimesh, count: int):
    seed = voxel_fit(mesh, count)
    centers = np.array([sphere[:3] for sphere in seed["spheres"]], dtype=np.float32)
    radii = np.array([sphere[3] for sphere in seed["spheres"]], dtype=np.float32)
    offsets = np.array(
        [
            [0.003, -0.004, 0.005],
            [-0.002, 0.004, -0.003],
            [0.004, 0.003, -0.002],
            [-0.003, -0.002, 0.004],
            [0.002, -0.003, 0.003],
            [-0.004, 0.002, 0.004],
        ],
        dtype=np.float32,
    )
    centers = centers + offsets[: centers.shape[0]]
    radii = radii * np.float32(1.03) + np.linspace(-0.002, 0.002, radii.size, dtype=np.float32)
    return centers, radii


def morphit_cases() -> dict[str, object]:
    """MorphIt objective, fit, and non-watertight cases on the committed meshes."""
    cube_path = MESH_FIXTURES / "unit_cube.obj"
    finger_path = MESH_FIXTURES / "franka_finger.obj"
    cube = trimesh.load(cube_path, force="mesh", process=False)
    finger = trimesh.load(finger_path, force="mesh", process=False)

    objective_cases = []
    self_check = {}
    for name, mesh, count in (("unit_cube", cube, 3), ("franka_finger", finger, 4)):
        centers, radii = perturbed_spheres(mesh, count)
        losses, center_gradient, radius_gradient = morphit_objective(
            mesh, centers, radii, 32, 8, MORPHIT_WEIGHTS
        )
        self_check[name] = morphit_gradient_self_check(mesh, centers.astype(np.float64), radii.astype(np.float64), 32, 8, MORPHIT_WEIGHTS)
        objective_cases.append(
            {
                "name": name,
                "fixture": cube_path.name if name == "unit_cube" else finger_path.name,
                "interior_samples": 32,
                "protrusion_samples": 8,
                "centers": [[float(value) for value in center] for center in centers],
                "radii": [float(value) for value in radii],
                "losses": {key: float(value) for key, value in losses.items()},
                "center_gradient": [[float(value) for value in row] for row in center_gradient],
                "radius_gradient": [float(value) for value in radius_gradient],
            }
        )

    fit_cases = []
    for name, mesh, fixture, cfg in (
        ("unit_cube", cube, cube_path, MORPHIT_CUBE_CONFIG),
        ("franka_finger", finger, finger_path, MORPHIT_FINGER_CONFIG),
    ):
        centers, radii, losses = morphit_train(mesh, cfg)
        metrics = sphere_fit_metrics(
            mesh,
            centers.astype(np.float32),
            radii.astype(np.float32),
            cfg["metrics"],
        )
        fit_cases.append(
            {
                "name": name,
                "fixture": fixture.name,
                "config": cfg,
                "watertight": bool(mesh.is_watertight),
                "spheres": [
                    [float(value) for value in center] + [float(radius)]
                    for center, radius in zip(centers, radii)
                ],
                "losses": losses,
                "metrics": metrics,
            }
        )

    return {
        "generator": "tests/expected/generate_expected.py",
        "oracle": (
            "independent NumPy implementation of the four MorphIt losses, their analytic "
            "gradient (checked here against a central difference), the Adam loop, the "
            "deterministic sample sets, and the metric evaluations; closest points and face "
            "normals come from trimesh, not from Rust"
        ),
        "gradient_self_check": self_check,
        "estimate_sphere_count": {
            "unit_cube": estimate_sphere_count(cube, 1.0),
            "franka_finger": estimate_sphere_count(finger, 1.0),
            "franka_finger_density_2": estimate_sphere_count(finger, 2.0),
        },
        "objective_cases": objective_cases,
        "fit_cases": fit_cases,
    }


def rotation_wxyz(values: list[float]) -> np.ndarray:
    w, x, y, z = (np.float64(value) for value in values)
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def box_sdf(local: np.ndarray, dims: np.ndarray) -> float:
    q = np.abs(local) - dims * 0.5
    outside = np.maximum(q, 0.0)
    return float(np.linalg.norm(outside) + min(float(np.max(q)), 0.0))


def box_negative_gradient(local: np.ndarray, dims: np.ndarray) -> np.ndarray:
    """Gradient of `-sdf` for a box, matching the Rust `primitive.rs` branch."""
    q = np.abs(local) - dims * 0.5
    outside = np.maximum(q, 0.0)
    distance = float(np.linalg.norm(outside))
    if distance > 1e-8:
        return -outside / distance * np.where(local < 0.0, -1.0, 1.0)
    axis = int(np.argmax(q))
    gradient = np.zeros(3)
    gradient[axis] = 1.0 if local[axis] < 0.0 else -1.0
    return gradient


def activate_collision(penetration: float, eta: float):
    if penetration <= 0.0:
        return 0.0, 0.0
    if penetration > eta:
        return penetration - 0.5 * eta, 1.0
    return 0.5 * penetration * penetration / eta, penetration / eta


def env_rows(cuboids, spheres, cfg):
    """Per-sphere distance and gradient of one environment, mirroring the collision loop."""
    count = spheres.shape[0]
    distance = [0.0] * count
    gradient = [[0.0] * 4 for _ in range(count)]
    for sphere_index in range(spheres.shape[0]):
        center = spheres[sphere_index, :3]
        radius = spheres[sphere_index, 3]
        radius_adjusted = float(radius) + cfg["activation_distance"]
        total = np.zeros(4)
        for dims, translation, rotation in cuboids:
            local = rotation.T @ (np.asarray(center, dtype=np.float64) - translation)
            penetration = -box_sdf(local, dims) + radius_adjusted
            cost, scale = activate_collision(penetration, cfg["activation_distance"])
            if cost <= 0.0:
                continue
            world = rotation @ box_negative_gradient(local, dims) * scale
            total += np.array([cost, world[0], world[1], world[2]])
        distance[sphere_index] = float(total[0]) * cfg["weight"]
        gradient[sphere_index][0] = float(total[1]) * cfg["weight"]
        gradient[sphere_index][1] = float(total[2]) * cfg["weight"]
        gradient[sphere_index][2] = float(total[3]) * cfg["weight"]
        gradient[sphere_index][3] = 0.0
    return {"distance": distance, "gradient": gradient}


def multi_env_cases() -> dict[str, object]:
    """Two environments with independent cuboids, evaluated analytically in NumPy."""
    spheres = np.array(
        [
            [0.0, 0.0, 0.0, 0.05],
            [0.22, 0.13, 0.02, 0.08],
            [0.45, 0.0, 0.0, 0.10],
            [0.10, -0.25, 0.12, 0.04],
            [0.60, 0.30, -0.10, 0.06],
        ],
        dtype=np.float64,
    )
    env0 = np.array([0.5, 0.4, 0.3], dtype=np.float64)
    env1 = np.array([0.3, 0.5, 0.2], dtype=np.float64)
    env1_translation = np.array([0.2, -0.1, 0.05], dtype=np.float64)
    env1_rotation = rotation_wxyz([0.9659258, 0.0, 0.0, 0.258819])  # 30 degrees about z
    env0_moved_translation = np.array([0.05, 0.2, 0.0], dtype=np.float64)
    identity = np.eye(3)
    zero = np.zeros(3)

    def rows(dims, translation, rotation):
        return env_rows([(dims, translation, rotation)], spheres, MULTI_ENV_CFG)

    return {
        "generator": "tests/expected/generate_expected.py",
        "oracle": (
            "independent NumPy box SDF, activation band, and per-sphere accumulation of the "
            "collision query; each environment is evaluated with its own cuboid only"
        ),
        "cfg": MULTI_ENV_CFG,
        "spheres": [[float(value) for value in sphere] for sphere in spheres],
        "env0": {
            "dims": [float(value) for value in env0],
            "pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "rows": rows(env0, zero, identity),
        },
        "env1": {
            "dims": [float(value) for value in env1],
            "pose": [float(value) for value in env1_translation]
            + [0.9659258, 0.0, 0.0, 0.258819],
            "rows": rows(env1, env1_translation, env1_rotation),
        },
        "moved_env0_pose": [float(value) for value in env0_moved_translation]
        + [1.0, 0.0, 0.0, 0.0],
        "moved_env0_rows": rows(env0, env0_moved_translation, identity),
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

    swept = swept_cases()
    (out / "swept_collision.json").write_text(json.dumps(swept, separators=(",", ":")) + "\n")
    sphere_fit = sphere_fit_cases()
    (out / "sphere_fit.json").write_text(json.dumps(sphere_fit, separators=(",", ":")) + "\n")
    multi_env = multi_env_cases()
    (out / "multi_env.json").write_text(json.dumps(multi_env, indent=2) + "\n")
    morphit = morphit_cases()
    (out / "morphit.json").write_text(json.dumps(morphit, indent=2) + "\n")
    print(
        "wrote",
        out / "multi_env.json",
        out / "morphit.json",
        f"({len(multi_env['spheres'])} multi-env spheres,",
        f"{len(morphit['objective_cases'])} morphit objective cases,",
        f"{len(morphit['fit_cases'][0]['spheres'])} cube fit spheres,",
        f"{len(morphit['fit_cases'][1]['spheres'])} finger fit spheres)",
    )
    print(
        "wrote",
        out / "scene_defaults.json",
        out / "voxel_sdf.json",
        out / "mesh_queries.json",
        out / "swept_collision.json",
        out / "sphere_fit.json",
        f"({mesh['franka_link1']['triangle_count']} franka triangles,",
        f"{len(mesh['franka_link1']['queries'])} franka queries,",
        f"{len(mesh['unit_cube']['queries'])} cube queries, cube analytic max error",
        f"{mesh['unit_cube']['analytic_max_error']},",
        f"{len(swept['cases'])} swept cases,",
        f"{sum(case['colliding_pairs'] for case in swept['cases'])} swept cost pairs,",
        f"finger fit {len(sphere_fit['franka_finger']['spheres'])} spheres,",
        f"coverage {sphere_fit['franka_finger']['metrics']['coverage']:.4f},",
        f"protrusion {sphere_fit['franka_finger']['metrics']['protrusion']:.4f})",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
