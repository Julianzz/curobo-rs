// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for sphere fitting over `curobo-collision`.
//!
//! Vertices and faces arrive as float32 `(N, 3)` and uint32 `(M, 3)` numpy
//! arrays. The module builds a [`TriangleMesh`] once and dispatches on the
//! requested strategy: `voxel` routes to
//! [`fit_spheres_to_mesh`](curobo_collision::fit_spheres_to_mesh), `morphit`
//! routes to [`morphit_sphere_fit`](curobo_collision::morphit_sphere_fit), and
//! `surface` is rejected because `curobo-collision` has no surface fitter.
//! No strategy silently falls back to another one.
//!
//! Quality metrics are computed with
//! [`compute_sphere_fit_metrics`](curobo_collision::compute_sphere_fit_metrics)
//! when requested. A clip plane is applied as the same hard clamp the Python
//! dispatcher uses; the Rust MorphIt optimizer does not carry a half-plane
//! loss term.

use curobo_collision::{
    MorphItConfig, MorphItLossWeights, MorphItWarning, SphereFitConfig, SphereFitMetricCfg,
    TriangleMesh, compute_sphere_fit_metrics, estimate_sphere_count as core_estimate_sphere_count,
    fit_spheres_to_mesh as core_fit_spheres_to_mesh, morphit_sphere_fit,
};
use curobo_types::Vec3;
use numpy::{PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyNotImplementedError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::error::value_error;

/// Buffer distance kept between a sphere and the clip plane, matching the
/// Python `_apply_clip_plane` default.
const CLIP_BUFFER: f32 = 0.02;

fn build_mesh(
    vertices: PyReadonlyArray2<'_, f32>,
    faces: PyReadonlyArray2<'_, u32>,
) -> PyResult<TriangleMesh> {
    let vertex_array = vertices.as_array();
    if vertex_array.shape()[1] != 3 {
        return Err(value_error(
            "mesh.vertices",
            format!(
                "must have shape (N, 3), got ({}, {})",
                vertex_array.shape()[0],
                vertex_array.shape()[1]
            ),
        ));
    }
    let face_array = faces.as_array();
    if face_array.shape()[1] != 3 {
        return Err(value_error(
            "mesh.faces",
            format!(
                "must have shape (M, 3), got ({}, {})",
                face_array.shape()[0],
                face_array.shape()[1]
            ),
        ));
    }

    let mut points = Vec::with_capacity(vertex_array.shape()[0]);
    for row in vertex_array.rows() {
        points.push(
            Vec3::from_array([row[0], row[1], row[2]])
                .map_err(|error| value_error("mesh.vertices", error))?,
        );
    }
    let mut triangles = Vec::with_capacity(face_array.shape()[0]);
    for row in face_array.rows() {
        triangles.push([row[0], row[1], row[2]]);
    }
    TriangleMesh::from_triangles(points, triangles).map_err(|error| value_error("mesh", error))
}

fn validate_density(sphere_density: f32) -> PyResult<()> {
    if !sphere_density.is_finite() || sphere_density <= 0.0 {
        return Err(value_error(
            "sphere_density",
            format!("must be finite and positive, got {sphere_density}"),
        ));
    }
    Ok(())
}

fn validate_weight(name: &str, value: Option<f32>) -> PyResult<()> {
    if let Some(weight) = value
        && (!weight.is_finite() || weight < 0.0)
    {
        return Err(value_error(
            name,
            format!("must be finite and non-negative, got {weight}"),
        ));
    }
    Ok(())
}

fn validate_clip_plane(clip_plane: Option<[f32; 4]>) -> PyResult<Option<([f32; 3], f32)>> {
    let Some([nx, ny, nz, offset]) = clip_plane else {
        return Ok(None);
    };
    if ![nx, ny, nz, offset].iter().all(|value| value.is_finite()) {
        return Err(value_error(
            "clip_plane",
            "normal and offset must be finite",
        ));
    }
    let norm = (nx * nx + ny * ny + nz * nz).sqrt();
    if norm <= 0.0 || !norm.is_finite() {
        return Err(value_error(
            "clip_plane",
            "normal must have non-zero length",
        ));
    }
    Ok(Some(([nx / norm, ny / norm, nz / norm], offset)))
}

/// Apply the Python `_apply_clip_plane` hard clamp to fitted spheres.
fn apply_clip_plane(
    spheres: &mut Vec<curobo_model::CollisionSphere>,
    normal: [f32; 3],
    offset: f32,
) {
    spheres.retain(|sphere| {
        let signed = sphere.center[0] * normal[0]
            + sphere.center[1] * normal[1]
            + sphere.center[2] * normal[2]
            - offset;
        signed > CLIP_BUFFER
    });
    for sphere in spheres.iter_mut() {
        let signed = sphere.center[0] * normal[0]
            + sphere.center[1] * normal[1]
            + sphere.center[2] * normal[2]
            - offset;
        let max_radius = (signed - CLIP_BUFFER).max(1.0e-4);
        sphere.radius = sphere.radius.min(max_radius);
    }
}

/// Estimate the number of spheres for a mesh from its bounding-box volume.
///
/// `vertices` has shape `(N, 3)` float32 and `faces` shape `(M, 3)` uint32.
#[pyfunction]
pub(crate) fn estimate_sphere_count(
    vertices: PyReadonlyArray2<'_, f32>,
    faces: PyReadonlyArray2<'_, u32>,
    sphere_density: f32,
) -> PyResult<usize> {
    validate_density(sphere_density)?;
    let mesh = build_mesh(vertices, faces)?;
    Ok(core_estimate_sphere_count(&mesh, sphere_density))
}

/// Fit spheres to a triangle mesh and return arrays, metrics and debug metadata.
///
/// Returns a dict with `centers` `(N, 3)` float32, `radii` `(N,)` float32,
/// `num_spheres`, `metrics` (dict or None), `warnings` and `debug_info`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_spheres_to_mesh<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'_, f32>,
    faces: PyReadonlyArray2<'_, u32>,
    num_spheres: Option<usize>,
    sphere_density: f32,
    fit_type: &str,
    iterations: usize,
    compute_metrics: bool,
    coverage_weight: Option<f32>,
    protrusion_weight: Option<f32>,
    clip_plane: Option<[f32; 4]>,
) -> PyResult<Bound<'py, PyDict>> {
    validate_density(sphere_density)?;
    validate_weight("coverage_weight", coverage_weight)?;
    validate_weight("protrusion_weight", protrusion_weight)?;
    let clip = validate_clip_plane(clip_plane)?;
    if fit_type == "surface" {
        return Err(PyNotImplementedError::new_err(
            "curobo_py: fit_spheres_to_mesh: SphereFitType.SURFACE has no Rust \
             surface-fit strategy; use VOXEL or MORPHIT",
        ));
    }
    if fit_type != "voxel" && fit_type != "morphit" {
        return Err(value_error(
            "fit_type",
            format!("unknown sphere fit strategy {fit_type:?}"),
        ));
    }

    let mesh = build_mesh(vertices, faces)?;
    let requested_n_spheres = num_spheres;
    let resolved_n_spheres = match requested_n_spheres {
        Some(count) if count > 0 => count,
        Some(_) => return Err(value_error("num_spheres", "must be positive")),
        None => core_estimate_sphere_count(&mesh, sphere_density),
    };

    let mut warnings: Vec<String> = Vec::new();
    let mut spheres = match fit_type {
        "voxel" => {
            let result = core_fit_spheres_to_mesh(
                &mesh,
                SphereFitConfig {
                    num_spheres: resolved_n_spheres,
                    minimum_radius: 0.0,
                },
            )
            .map_err(|error| value_error("sphere fit", error))?;
            result.spheres
        }
        "morphit" => {
            let defaults = MorphItLossWeights::default();
            let config = MorphItConfig {
                num_spheres: resolved_n_spheres,
                iterations,
                loss_weights: MorphItLossWeights {
                    coverage: coverage_weight.unwrap_or(defaults.coverage),
                    protrusion: protrusion_weight.unwrap_or(defaults.protrusion),
                    ..defaults
                },
                max_spheres: if requested_n_spheres.is_some() {
                    resolved_n_spheres
                } else {
                    0
                },
                ..MorphItConfig::default()
            };
            let result = morphit_sphere_fit(&mesh, &config)
                .map_err(|error| value_error("sphere fit", error))?;
            warnings.extend(result.warnings.iter().map(|warning| match warning {
                MorphItWarning::NotWatertight => "not_watertight".to_owned(),
            }));
            result.spheres
        }
        _ => unreachable!("fit_type was validated above"),
    };

    if let Some((normal, offset)) = clip {
        apply_clip_plane(&mut spheres, normal, offset);
    }

    let metrics = if compute_metrics {
        Some(
            compute_sphere_fit_metrics(&mesh, &spheres, SphereFitMetricCfg::default())
                .map_err(|error| value_error("sphere fit metrics", error))?,
        )
    } else {
        None
    };

    let result = PyDict::new(py);
    if spheres.is_empty() {
        result.set_item("centers", PyArray2::<f32>::zeros(py, [0, 3], false))?;
    } else {
        let rows: Vec<Vec<f32>> = spheres
            .iter()
            .map(|sphere| sphere.center.to_vec())
            .collect();
        result.set_item("centers", PyArray2::from_vec2(py, &rows)?)?;
    }
    let radii: Vec<f32> = spheres.iter().map(|sphere| sphere.radius).collect();
    result.set_item("radii", PyArray1::from_vec(py, radii))?;
    result.set_item("num_spheres", spheres.len())?;
    match metrics {
        Some(metrics) => {
            let metrics_dict = PyDict::new(py);
            metrics_dict.set_item("num_spheres", metrics.num_spheres)?;
            metrics_dict.set_item("coverage", metrics.coverage)?;
            metrics_dict.set_item("protrusion", metrics.protrusion)?;
            metrics_dict.set_item("protrusion_dist_mean", metrics.protrusion_dist_mean)?;
            metrics_dict.set_item("protrusion_dist_p95", metrics.protrusion_dist_p95)?;
            metrics_dict.set_item("surface_gap_mean", metrics.surface_gap_mean)?;
            metrics_dict.set_item("surface_gap_p95", metrics.surface_gap_p95)?;
            metrics_dict.set_item("max_uncovered_gap", metrics.max_uncovered_gap)?;
            metrics_dict.set_item("volume_ratio", metrics.volume_ratio)?;
            result.set_item("metrics", metrics_dict)?;
        }
        None => result.set_item("metrics", py.None())?,
    }
    result.set_item("warnings", PyList::new(py, &warnings)?)?;

    let debug_info = PyDict::new(py);
    debug_info.set_item("fit_type", fit_type)?;
    debug_info.set_item("used_convex_hull", false)?;
    debug_info.set_item("auto_n_spheres", requested_n_spheres.is_none())?;
    match requested_n_spheres {
        Some(count) => debug_info.set_item("requested_n_spheres", count)?,
        None => debug_info.set_item("requested_n_spheres", py.None())?,
    }
    debug_info.set_item("resolved_n_spheres", resolved_n_spheres)?;
    debug_info.set_item("fallback_used", false)?;
    result.set_item("debug_info", debug_info)?;
    Ok(result)
}
