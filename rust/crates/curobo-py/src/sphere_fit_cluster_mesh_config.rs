// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python handle for [`curobo_collision::ClusterMeshFitConfig`].
//!
//! One request of [`cluster_fit_mesh`](crate::sphere_fit_cluster_fitter::cluster_fit_mesh):
//! the requested sphere count, the Lloyd iteration count, and either an explicit
//! cube pitch or the upstream automatic pitch (`None`). `iterations` defaults to
//! the Rust `8`; the automatic pitch is the `None` default.

use curobo_collision::ClusterMeshFitConfig as CoreConfig;
use pyo3::prelude::*;

use crate::error::cluster_fit_error;

/// Requested sphere count, iterations, and cube pitch of a mesh fit.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct ClusterMeshFitConfig {
    pub(crate) inner: CoreConfig,
}

#[pymethods]
impl ClusterMeshFitConfig {
    #[new]
    #[pyo3(signature = (num_spheres, iterations=8, voxel_size=None))]
    fn new(num_spheres: usize, iterations: usize, voxel_size: Option<f32>) -> PyResult<Self> {
        let default = CoreConfig::new(num_spheres)
            .map_err(|error| cluster_fit_error("ClusterMeshFitConfig", error))?;
        let inner = CoreConfig {
            iterations,
            voxel_size,
            ..default
        };
        Ok(Self { inner })
    }

    /// Requested output sphere count.
    #[getter]
    fn num_spheres(&self) -> usize {
        self.inner.num_spheres
    }

    /// Lloyd centroid updates per call; `0` keeps the farthest-point seeds.
    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }

    /// Explicit cube pitch in meters, or `None` for the automatic pitch.
    #[getter]
    fn voxel_size(&self) -> Option<f32> {
        self.inner.voxel_size
    }

    fn __repr__(&self) -> String {
        format!(
            "ClusterMeshFitConfig(num_spheres={}, iterations={}, voxel_size={:?})",
            self.inner.num_spheres, self.inner.iterations, self.inner.voxel_size
        )
    }
}
