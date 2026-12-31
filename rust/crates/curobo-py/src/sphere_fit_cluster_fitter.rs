// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python handle for [`curobo_collision::ClusterSphereFitter`] and its mesh front door.
//!
//! Construct one fitter per capacity class with a
//! [`ClusterSphereFitConfig`](crate::sphere_fit_cluster_config::ClusterSphereFitConfig),
//! warm it with a representative call, and reuse it: a fit that stays within its
//! capacities never grows a workspace vector, so `workspace_capacity()` is
//! stable across calls. Cells and results are plain Python lists, so no NumPy is
//! required at this boundary.
//!
//! Deviations from the Python cluster fitter are reported, not hidden: a
//! non-finite or invalid input raises a typed `ValueError`/`RuntimeError`
//! instead of returning a result whose slots are all disabled, and a
//! `ClusterFitResult` owns its data rather than aliasing fitter workspace.

use curobo_collision::{
    ClusterSphereFitter as CoreFitter, TriangleMesh, cluster_fit_mesh as core_cluster_fit_mesh,
};
use curobo_core::Vec3;
use pyo3::prelude::*;

use crate::error::{cluster_fit_error, value_error};
use crate::marshal::{extract_f32_rows, extract_u32_rows, require_columns};
use crate::sphere_fit_cluster_config::ClusterSphereFitConfig;
use crate::sphere_fit_cluster_mesh_config::ClusterMeshFitConfig;
use crate::sphere_fit_cluster_mesh_result::ClusterMeshFitResult;
use crate::sphere_fit_cluster_result::ClusterFitResult;

fn rotation_from_python(
    value: Option<&Bound<'_, PyAny>>,
    context: &str,
) -> PyResult<Option<[[f32; 3]; 3]>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let rows = extract_f32_rows(value, context)?;
    if rows.len() != 3 {
        return Err(value_error(
            context,
            format!("expected 3 rotation rows, got {}", rows.len()),
        ));
    }
    let mut rotation = [[0.0f32; 3]; 3];
    for (index, row) in rows.iter().enumerate() {
        if row.len() != 3 {
            return Err(value_error(
                context,
                format!("rotation row {index} must have 3 values, got {}", row.len()),
            ));
        }
        rotation[index] = [row[0], row[1], row[2]];
    }
    Ok(Some(rotation))
}

fn points_from_python(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<[f32; 3]>> {
    let rows = extract_f32_rows(value, context)?;
    let rows = require_columns(context, &rows, 3)?;
    Ok(rows
        .into_iter()
        .map(|row| [row[0], row[1], row[2]])
        .collect())
}

fn mesh_from_python(
    vertices: &Bound<'_, PyAny>,
    faces: &Bound<'_, PyAny>,
    context: &str,
) -> PyResult<TriangleMesh> {
    let vertex_rows = extract_f32_rows(vertices, &format!("{context}.vertices"))?;
    let vertex_rows = require_columns(&format!("{context}.vertices"), &vertex_rows, 3)?;
    let mut points = Vec::with_capacity(vertex_rows.len());
    for row in vertex_rows {
        points.push(
            Vec3::from_array([row[0], row[1], row[2]])
                .map_err(|error| value_error(&format!("{context}.vertices"), error))?,
        );
    }
    let face_rows = extract_u32_rows(faces, &format!("{context}.faces"))?;
    let mut triangles = Vec::with_capacity(face_rows.len());
    for (index, row) in face_rows.iter().enumerate() {
        if row.len() != 3 {
            return Err(value_error(
                &format!("{context}.faces"),
                format!("face {index} must have 3 indices, got {}", row.len()),
            ));
        }
        triangles.push([row[0], row[1], row[2]]);
    }
    TriangleMesh::from_triangles(points, triangles)
        .map_err(|error| value_error(&format!("{context}.mesh"), error))
}

/// Reusable cluster sphere fitter with preallocated cell and group workspace.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct ClusterSphereFitter {
    inner: CoreFitter,
}

#[pymethods]
impl ClusterSphereFitter {
    #[new]
    fn new(config: PyRef<'_, ClusterSphereFitConfig>) -> PyResult<Self> {
        let inner = CoreFitter::new(config.inner)
            .map_err(|error| cluster_fit_error("ClusterSphereFitter", error))?;
        Ok(Self { inner })
    }

    /// Configured capacity.
    #[getter]
    fn config(&self) -> ClusterSphereFitConfig {
        ClusterSphereFitConfig::from_core(self.inner.config())
    }

    /// Capacities of the reusable workspace, in `[points, nearest, groups,
    /// cell_groups]` order; unchanged by a fit within capacity.
    fn workspace_capacity(&self) -> Vec<usize> {
        self.inner.workspace_capacity().to_vec()
    }

    /// Enclose `points` with up to `num_spheres` variable-radius spheres.
    ///
    /// `points` are cell centers of cubes of side `voxel_size`, all sharing the
    /// rotation `voxel_rotation` whose columns are the cube axes; `None` means
    /// identity. `padding` is added to every enabled radius. `num_spheres`
    /// defaults to the configured `max_spheres`.
    #[pyo3(signature = (points, voxel_size, num_spheres=None, voxel_rotation=None, padding=0.0))]
    fn fit(
        &mut self,
        points: &Bound<'_, PyAny>,
        voxel_size: f32,
        num_spheres: Option<usize>,
        voxel_rotation: Option<&Bound<'_, PyAny>>,
        padding: f32,
    ) -> PyResult<ClusterFitResult> {
        let points = points_from_python(points, "ClusterSphereFitter.fit.points")?;
        let rotation =
            rotation_from_python(voxel_rotation, "ClusterSphereFitter.fit.voxel_rotation")?;
        let result = self
            .inner
            .fit(&points, voxel_size, num_spheres, rotation, padding)
            .map_err(|error| cluster_fit_error("ClusterSphereFitter.fit", error))?;
        Ok(ClusterFitResult::from_core(result))
    }

    fn __repr__(&self) -> String {
        let [points, nearest, groups, cell_groups] = self.inner.workspace_capacity();
        format!(
            "ClusterSphereFitter(workspace_capacity=[{points}, {nearest}, {groups}, {cell_groups}])"
        )
    }
}

/// Fit cluster spheres to a mesh through its occupied voxel cells.
///
/// `vertices` is `(N, 3)` and `faces` is `(M, 3)`, both as plain sequences or
/// arrays. The mesh surface is voxelized at `config.voxel_size`, or at the
/// upstream automatic pitch when that is `None`, and the enclosed volume is
/// filled; centers and radii are in the mesh frame with no mesh pose applied.
#[pyfunction]
pub(crate) fn cluster_fit_mesh(
    vertices: &Bound<'_, PyAny>,
    faces: &Bound<'_, PyAny>,
    config: PyRef<'_, ClusterMeshFitConfig>,
) -> PyResult<ClusterMeshFitResult> {
    let mesh = mesh_from_python(vertices, faces, "cluster_fit_mesh")?;
    let inner = core_cluster_fit_mesh(&mesh, config.inner)
        .map_err(|error| cluster_fit_error("cluster_fit_mesh", error))?;
    Ok(ClusterMeshFitResult { inner })
}
