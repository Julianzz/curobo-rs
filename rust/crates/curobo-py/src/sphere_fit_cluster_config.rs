// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python handle for [`curobo_collision::ClusterSphereFitConfig`].
//!
//! The configuration is immutable and validated at construction: its three
//! capacities bound the reusable workspace of a
//! [`ClusterSphereFitter`](crate::sphere_fit_cluster_fitter::ClusterSphereFitter).
//! `iterations` defaults to the mesh-fit default of `8`; `0` keeps the
//! farthest-point seeds as group centers.

use curobo_collision::ClusterSphereFitConfig as CoreConfig;
use pyo3::prelude::*;

use crate::error::cluster_fit_error;

/// Capacities of a reusable cluster sphere fitter.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct ClusterSphereFitConfig {
    pub(crate) inner: CoreConfig,
}

impl ClusterSphereFitConfig {
    pub(crate) fn from_core(inner: CoreConfig) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl ClusterSphereFitConfig {
    #[new]
    #[pyo3(signature = (max_points, max_spheres, iterations=8))]
    fn new(max_points: usize, max_spheres: usize, iterations: usize) -> PyResult<Self> {
        let inner = CoreConfig::new(max_points, max_spheres, iterations)
            .map_err(|error| cluster_fit_error("ClusterSphereFitConfig", error))?;
        Ok(Self { inner })
    }

    /// Maximum number of cell centers one `fit` call may supply.
    #[getter]
    fn max_points(&self) -> usize {
        self.inner.max_points
    }

    /// Maximum number of output sphere slots.
    #[getter]
    fn max_spheres(&self) -> usize {
        self.inner.max_spheres
    }

    /// Lloyd centroid updates per call; `0` keeps the farthest-point seeds.
    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }

    fn __repr__(&self) -> String {
        format!(
            "ClusterSphereFitConfig(max_points={}, max_spheres={}, iterations={})",
            self.inner.max_points, self.inner.max_spheres, self.inner.iterations
        )
    }
}
