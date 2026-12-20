# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration flow: sphere fitting through curobo_py.sphere_fit."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from curobo_py.sphere_fit import (
    SphereFitMetrics,
    SphereFitType,
    estimate_sphere_count,
    fit_spheres_to_mesh,
)


def _box_mesh(side: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    half = side / 2.0
    vertices = np.array(
        [
            [-half, -half, -half],
            [half, -half, -half],
            [half, half, -half],
            [-half, half, -half],
            [-half, -half, half],
            [half, -half, half],
            [half, half, half],
            [-half, half, half],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 6, 2],
            [3, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 6, 5],
            [1, 2, 6],
        ],
        dtype=np.int32,
    )
    return vertices, faces


def main() -> None:
    """Fit collision spheres to a synthetic box mesh."""
    mesh = _box_mesh(0.1)
    count = estimate_sphere_count(mesh)
    assert count > 0
    assert estimate_sphere_count(mesh, sphere_density=2.0) > count

    result = fit_spheres_to_mesh(
        mesh,
        num_spheres=8,
        fit_type=SphereFitType.VOXEL,
        compute_metrics=True,
    )
    assert result.num_spheres == 8
    assert result.centers.shape == (8, 3)
    assert result.radii.shape == (8,)
    assert result.centers.dtype == np.float32
    assert result.radii.dtype == np.float32
    assert bool(np.isfinite(result.centers).all())
    assert bool(np.isfinite(result.radii).all())
    assert bool((result.radii > 0.0).all())
    metrics = result.metrics
    assert isinstance(metrics, SphereFitMetrics)
    assert metrics.num_spheres == 8
    assert 0.25 < metrics.coverage <= 1.0
    assert 0.0 <= metrics.protrusion < 0.05
    assert result.debug_info["fit_type"] == "voxel"
    assert result.debug_info["warnings"] == []

    morphit = fit_spheres_to_mesh(
        mesh,
        num_spheres=8,
        fit_type=SphereFitType.MORPHIT,
        iterations=10,
        compute_metrics=True,
    )
    assert 1 <= morphit.num_spheres <= 8
    assert morphit.centers.shape == (morphit.num_spheres, 3)
    assert morphit.radii.shape == (morphit.num_spheres,)
    assert morphit.metrics is not None
    assert morphit.metrics.coverage > 0.0
    assert morphit.debug_info["fit_type"] == "morphit"

    try:
        fit_spheres_to_mesh(mesh, num_spheres=8, fit_type=SphereFitType.SURFACE)
    except NotImplementedError as error:
        assert "SURFACE" in str(error)
    else:
        raise AssertionError("SURFACE fit must remain explicitly unsupported")
    print("PASS migration flow: sphere_fit")


if __name__ == "__main__":
    main()
