# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sphere fitting utilities for approximating mesh geometry.

Meshes are accepted as ``(vertices, faces)`` numpy arrays, a mapping with
``vertices``/``faces`` keys, or any duck-typed object exposing ``.vertices``
and ``.faces`` (for example a ``trimesh.Trimesh``); neither ``trimesh`` nor
``torch`` is imported by this module. The ``VOXEL`` and ``MORPHIT`` strategies
route to the Rust ``curobo-collision`` fitters. ``SURFACE`` has no Rust fitter
and raises ``NotImplementedError`` instead of falling back silently. The Rust
MorphIt optimizer does not record per-iteration center/radius snapshots, so
``SphereFitResult.history`` is empty.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import _native
from ._compat import as_numpy, to_backend
from ._errors import not_implemented_error, value_error
from .types import DeviceCfg

__all__ = [
    "SphereFitMetrics",
    "SphereFitResult",
    "SphereFitType",
    "estimate_sphere_count",
    "fit_spheres_to_mesh",
]


class SphereFitType(Enum):
    """Supported sphere fit types."""

    SURFACE = "surface"
    VOXEL = "voxel"
    MORPHIT = "morphit"


@dataclass
class SphereFitMetrics:
    """Quality metrics for a sphere fit to a single mesh/link."""

    num_spheres: int = 0
    coverage: float = 0.0
    protrusion: float = 0.0
    protrusion_dist_mean: float = 0.0
    protrusion_dist_p95: float = 0.0
    surface_gap_mean: float = 0.0
    surface_gap_p95: float = 0.0
    max_uncovered_gap: float = 0.0
    volume_ratio: float = 0.0


@dataclass
class SphereFitResult:
    """Result of a sphere fitting operation."""

    centers: Any
    radii: Any
    num_spheres: int = 0
    metrics: Optional[SphereFitMetrics] = None
    fit_time_s: Optional[float] = None
    used_mesh: Optional[Any] = None
    history: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    debug_info: Optional[Dict[str, Any]] = field(default_factory=dict)


def _mesh_arrays(mesh: Any) -> Tuple[np.ndarray, np.ndarray]:
    if hasattr(mesh, "vertices") and hasattr(mesh, "faces"):
        vertices = mesh.vertices
        faces = mesh.faces
    elif isinstance(mesh, dict) and "vertices" in mesh and "faces" in mesh:
        vertices = mesh["vertices"]
        faces = mesh["faces"]
    elif isinstance(mesh, (tuple, list)) and len(mesh) == 2:
        vertices, faces = mesh
    else:
        raise value_error(
            "mesh",
            "expected an object with .vertices/.faces, a {'vertices', 'faces'} mapping, "
            "or a (vertices, faces) pair",
        )

    vertex_array = as_numpy(vertices, name="mesh.vertices")
    if vertex_array.ndim != 2 or vertex_array.shape[1] != 3:
        raise value_error(
            "mesh.vertices",
            f"must have shape (N, 3), got {tuple(vertex_array.shape)}",
        )
    if vertex_array.shape[0] < 3:
        raise value_error(
            "mesh.vertices",
            f"must contain at least 3 vertices, got {vertex_array.shape[0]}",
        )

    try:
        face_array = np.asarray(faces)
    except (TypeError, ValueError, OverflowError) as exc:
        raise value_error("mesh.faces", f"could not convert faces to an array: {exc}") from exc
    if face_array.dtype.kind not in ("i", "u"):
        raise value_error(
            "mesh.faces",
            f"expected an integer array, got dtype {face_array.dtype}",
        )
    if face_array.ndim != 2 or face_array.shape[1] != 3:
        raise value_error(
            "mesh.faces",
            f"must have shape (M, 3), got {tuple(face_array.shape)}",
        )
    if face_array.shape[0] < 1:
        raise value_error("mesh.faces", "must contain at least one triangle")
    minimum_index = int(face_array.min())
    maximum_index = int(face_array.max())
    if minimum_index < 0:
        raise value_error(
            "mesh.faces",
            f"triangle indices must be non-negative, got {minimum_index}",
        )
    if maximum_index >= vertex_array.shape[0]:
        raise value_error(
            "mesh.faces",
            f"triangle index {maximum_index} is out of range for "
            f"{vertex_array.shape[0]} vertices",
        )
    return vertex_array, np.ascontiguousarray(face_array, dtype=np.uint32)


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise value_error(name, f"must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise value_error(name, f"must be finite, got {value!r}")
    return number


def _positive_float(value: Any, name: str) -> float:
    number = _finite_float(value, name)
    if number <= 0.0:
        raise value_error(name, f"must be positive, got {value!r}")
    return number


def _non_negative_float(value: Any, name: str) -> float:
    number = _finite_float(value, name)
    if number < 0.0:
        raise value_error(name, f"must be non-negative, got {value!r}")
    return number


def _optional_non_negative_float(value: Any, name: str) -> Optional[float]:
    if value is None:
        return None
    return _non_negative_float(value, name)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise value_error(name, f"must be an integer, got {value!r}")
    number = int(value)
    if number <= 0:
        raise value_error(name, f"must be positive, got {value!r}")
    return number


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise value_error(name, f"must be an integer, got {value!r}")
    number = int(value)
    if number < 0:
        raise value_error(name, f"must be non-negative, got {value!r}")
    return number


def _optional_positive_int(value: Any, name: str) -> Optional[int]:
    if value is None:
        return None
    return _positive_int(value, name)


def _clip_plane_values(clip_plane: Any) -> Optional[List[float]]:
    if clip_plane is None:
        return None
    if not isinstance(clip_plane, (tuple, list)) or len(clip_plane) != 2:
        raise value_error("clip_plane", "expected ((nx, ny, nz), offset)")
    normal, offset = clip_plane
    if not isinstance(normal, (tuple, list, np.ndarray)) or len(normal) != 3:
        raise value_error("clip_plane", "normal must be a sequence of 3 numbers")
    try:
        nx, ny, nz = (float(value) for value in normal)
        offset_value = float(offset)
    except (TypeError, ValueError) as exc:
        raise value_error("clip_plane", f"normal and offset must be numeric: {exc}") from exc
    if not all(math.isfinite(value) for value in (nx, ny, nz, offset_value)):
        raise value_error("clip_plane", "normal and offset must be finite")
    if math.sqrt(nx * nx + ny * ny + nz * nz) <= 0.0:
        raise value_error("clip_plane", "normal must have non-zero length")
    return [nx, ny, nz, offset_value]


def estimate_sphere_count(mesh: Any, sphere_density: float = 1.0) -> int:
    """Estimate the number of spheres needed to approximate a mesh."""
    density = _positive_float(sphere_density, "sphere_density")
    vertices, faces = _mesh_arrays(mesh)
    return int(_native.estimate_sphere_count(vertices, faces, density))


def fit_spheres_to_mesh(
    mesh: Any,
    num_spheres: Optional[int] = None,
    sphere_density: float = 1.0,
    surface_radius: float = 0.005,
    fit_type: SphereFitType = SphereFitType.MORPHIT,
    iterations: int = 200,
    compute_metrics: bool = False,
    coverage_weight: Optional[float] = None,
    protrusion_weight: Optional[float] = None,
    clip_plane: Optional[tuple] = None,
    device_cfg: DeviceCfg = DeviceCfg(),
) -> SphereFitResult:
    """Approximate a triangle mesh with spheres using a Rust fit strategy.

    ``VOXEL`` and ``MORPHIT`` map to the Rust ``curobo-collision`` fitters;
    ``SURFACE`` raises ``NotImplementedError`` because no Rust surface fitter
    exists. ``iterations``, ``coverage_weight`` and ``protrusion_weight`` apply
    to ``MORPHIT``. ``clip_plane`` is applied as the hard clamp used by the
    Python dispatcher for every strategy; the Rust MorphIt optimizer does not
    carry a differentiable half-plane loss.
    """
    if not isinstance(fit_type, SphereFitType):
        raise value_error("fit_type", f"expected a SphereFitType member, got {fit_type!r}")
    if fit_type is SphereFitType.SURFACE:
        raise not_implemented_error(
            "fit_spheres_to_mesh",
            "SphereFitType.SURFACE has no Rust surface-fit strategy; use VOXEL or MORPHIT",
        )
    requested_num_spheres = _optional_positive_int(num_spheres, "num_spheres")
    density = _positive_float(sphere_density, "sphere_density")
    _non_negative_float(surface_radius, "surface_radius")
    iteration_count = _non_negative_int(iterations, "iterations")
    if not isinstance(compute_metrics, (bool, np.bool_)):
        raise value_error("compute_metrics", f"expected a bool, got {compute_metrics!r}")
    coverage = _optional_non_negative_float(coverage_weight, "coverage_weight")
    protrusion = _optional_non_negative_float(protrusion_weight, "protrusion_weight")
    clip = _clip_plane_values(clip_plane)
    if not isinstance(device_cfg, DeviceCfg):
        raise value_error(
            "device_cfg",
            f"expected a DeviceCfg instance, got {type(device_cfg).__name__}",
        )

    vertices, faces = _mesh_arrays(mesh)
    started = time.perf_counter()
    payload = _native.fit_spheres_to_mesh(
        vertices,
        faces,
        requested_num_spheres,
        density,
        fit_type.value,
        iteration_count,
        bool(compute_metrics),
        coverage,
        protrusion,
        clip,
    )
    fit_time_s = time.perf_counter() - started

    centers = to_backend(
        payload["centers"],
        backend=device_cfg.tensor_backend,
        device=device_cfg.device,
        dtype=device_cfg.dtype,
        name="SphereFitResult.centers",
    )
    radii = to_backend(
        payload["radii"],
        backend=device_cfg.tensor_backend,
        device=device_cfg.device,
        dtype=device_cfg.dtype,
        name="SphereFitResult.radii",
    )
    metrics_payload = payload["metrics"]
    metrics = None
    if metrics_payload is not None:
        metrics = SphereFitMetrics(
            num_spheres=int(metrics_payload["num_spheres"]),
            coverage=float(metrics_payload["coverage"]),
            protrusion=float(metrics_payload["protrusion"]),
            protrusion_dist_mean=float(metrics_payload["protrusion_dist_mean"]),
            protrusion_dist_p95=float(metrics_payload["protrusion_dist_p95"]),
            surface_gap_mean=float(metrics_payload["surface_gap_mean"]),
            surface_gap_p95=float(metrics_payload["surface_gap_p95"]),
            max_uncovered_gap=float(metrics_payload["max_uncovered_gap"]),
            volume_ratio=float(metrics_payload["volume_ratio"]),
        )
    debug_info = dict(payload["debug_info"])
    debug_info["warnings"] = list(payload["warnings"])
    return SphereFitResult(
        centers=centers,
        radii=radii,
        num_spheres=int(payload["num_spheres"]),
        metrics=metrics,
        fit_time_s=fit_time_s,
        used_mesh=mesh,
        history=[],
        debug_info=debug_info,
    )
