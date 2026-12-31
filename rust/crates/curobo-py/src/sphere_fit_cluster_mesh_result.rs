// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read-only Python view of [`curobo_collision::ClusterMeshFitResult`].
//!
//! The view exposes the mesh-frame fit, the cube pitch the automatic rule chose,
//! the bounding-box grid, and the occupied cell centers that were the exact
//! input of `fit`, so a caller can audit coverage without a second voxelization.

use curobo_collision::ClusterMeshFitResult as CoreResult;
use pyo3::prelude::*;

use crate::sphere_fit_cluster_result::ClusterFitResult;

/// Result of one `cluster_fit_mesh` call.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct ClusterMeshFitResult {
    pub(crate) inner: CoreResult,
}

#[pymethods]
impl ClusterMeshFitResult {
    /// The sphere fit over the occupied cells.
    #[getter]
    fn fit(&self) -> ClusterFitResult {
        ClusterFitResult::from_core(self.inner.fit.clone())
    }

    /// Cube pitch used for the cell grid, in meters.
    #[getter]
    fn voxel_size(&self) -> f32 {
        self.inner.voxel_size
    }

    /// Bounding-box cell counts `[x, y, z]` of the grid.
    #[getter]
    fn grid(&self) -> Vec<usize> {
        self.inner.grid.to_vec()
    }

    /// Centers of the occupied cells, in the mesh frame and in grid order.
    #[getter]
    fn cells(&self) -> Vec<Vec<f32>> {
        self.inner.cells.iter().map(|cell| cell.to_vec()).collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "ClusterMeshFitResult(voxel_size={}, grid={:?}, cells={}, active_count={})",
            self.inner.voxel_size,
            self.inner.grid,
            self.inner.cells.len(),
            self.inner.fit.active_count
        )
    }
}
