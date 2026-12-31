// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for robot authoring and collision-configuration debugging.
//!
//! [`RobotBuilder`] wraps [`curobo_model::RobotBuilder`] and adds the mesh-side
//! authoring steps over `curobo-collision`: fitting spheres to each URDF link's
//! Wavefront OBJ meshes, refitting one link, and pruning the self-collision
//! matrix over sampled configurations with forward kinematics from
//! `curobo-kinematics`. Configuration save/load is cuRobo robot YAML and XRDF,
//! written by `curobo-model` without PyYAML, trimesh, tqdm, or torch.
//!
//! [`RobotDebugger`] wraps [`curobo_model::RobotDebugger`] with forward
//! kinematics and the model-level self-collision pair metric, so collision
//! checks, sampled statistics, never-colliding pair analysis, and matrix
//! statistics run on the CPU reference path. Interactive Viser visualization
//! lives in the Python facade and raises `ImportError` when viser is absent.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use curobo_collision::{
    MorphItConfig, MorphItLossWeights, SphereFitConfig, SphereFitMetricCfg, TriangleMesh,
    compute_sphere_fit_metrics, estimate_sphere_count, fit_spheres_to_mesh, morphit_sphere_fit,
};
use curobo_core::ConfigValue;
use curobo_kinematics::Kinematics;
use curobo_model::{
    CollisionCheck, CollisionSphere, ConfigError, KinematicsCfg, KinematicsModel, Link, ModelError,
    RobotBuilder as ModelRobotBuilder, RobotDebugger as ModelRobotDebugger,
    check_collision_spheres, default_joint_position, kinematics_config_value, write_robot_xrdf,
    write_robot_yaml,
};
use curobo_types::{JointState, Tensor, Vec3};
use pyo3::exceptions::{PyFileNotFoundError, PyNotImplementedError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList, PyString, PyTuple};

use crate::error::{require_finite, value_error};

/// Buffer distance kept between a fitted sphere and a clip plane, matching the
/// Python `_apply_clip_plane` default.
const CLIP_BUFFER: f32 = 0.02;

fn model_error(context: &str, error: ModelError) -> PyErr {
    match error {
        ModelError::Config(ConfigError::Io { path, message }) => PyFileNotFoundError::new_err(
            format!("curobo_py: {context}: failed to read {path}: {message}"),
        ),
        other => value_error(context, other),
    }
}

fn config_value_to_py<'py>(py: Python<'py>, value: &ConfigValue) -> PyResult<Bound<'py, PyAny>> {
    match value {
        ConfigValue::Null => Ok(py.None().into_bound(py)),
        ConfigValue::Bool(flag) => Ok(PyBool::new(py, *flag).to_owned().into_any()),
        ConfigValue::Integer(integer) => Ok(PyInt::new(py, *integer).into_any()),
        ConfigValue::Float(number) => match (*number).into_pyobject(py) {
            Ok(value) => Ok(value.into_any()),
            Err(never) => match never {},
        },
        ConfigValue::String(text) => Ok(PyString::new(py, text).into_any()),
        ConfigValue::List(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(config_value_to_py(py, item)?)?;
            }
            Ok(list.into_any())
        }
        ConfigValue::Map(entries) => {
            let dictionary = PyDict::new(py);
            for (key, item) in entries {
                dictionary.set_item(key.as_str(), config_value_to_py(py, item)?)?;
            }
            Ok(dictionary.into_any())
        }
    }
}

fn spheres_to_py<'py>(
    py: Python<'py>,
    spheres: &[CollisionSphere],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for sphere in spheres {
        let item = PyDict::new(py);
        item.set_item("center", sphere.center.to_vec())?;
        item.set_item("radius", sphere.radius)?;
        list.append(item)?;
    }
    Ok(list)
}

fn link_spheres_to_py<'py>(
    py: Python<'py>,
    items: &[(String, Vec<CollisionSphere>)],
) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    for (link, spheres) in items {
        dictionary.set_item(link.as_str(), spheres_to_py(py, spheres)?)?;
    }
    Ok(dictionary)
}

fn collision_matrix_to_py<'py>(
    py: Python<'py>,
    matrix: &[(String, Vec<String>)],
) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    for (link, ignore_links) in matrix {
        dictionary.set_item(link.as_str(), ignore_links.clone())?;
    }
    Ok(dictionary)
}

fn float_map_to_py<'py>(py: Python<'py>, values: &[(String, f32)]) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    for (key, value) in values {
        dictionary.set_item(key.as_str(), *value)?;
    }
    Ok(dictionary)
}

fn collision_check_to_py<'py>(
    py: Python<'py>,
    check: &CollisionCheck,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("has_collision", check.has_collision)?;
    result.set_item("num_colliding_pairs", check.num_colliding_pairs)?;
    let pairs = PyList::empty(py);
    for (first, second) in &check.colliding_pairs {
        pairs.append(PyTuple::new(py, [first.as_str(), second.as_str()])?)?;
    }
    result.set_item("colliding_pairs", pairs)?;
    result.set_item("max_penetration", check.max_penetration)?;
    let distances = PyDict::new(py);
    for (pair, value) in &check.distances {
        let key = PyTuple::new(py, [pair.0.as_str(), pair.1.as_str()])?;
        distances.set_item(key, *value)?;
    }
    result.set_item("distances", distances)?;
    Ok(result)
}

fn link_fit_metrics(metrics: &curobo_collision::SphereFitMetrics) -> curobo_model::LinkFitMetrics {
    curobo_model::LinkFitMetrics {
        num_spheres: metrics.num_spheres,
        coverage: metrics.coverage,
        protrusion: metrics.protrusion,
        protrusion_dist_mean: metrics.protrusion_dist_mean,
        protrusion_dist_p95: metrics.protrusion_dist_p95,
        surface_gap_mean: metrics.surface_gap_mean,
        surface_gap_p95: metrics.surface_gap_p95,
        max_uncovered_gap: metrics.max_uncovered_gap,
        volume_ratio: metrics.volume_ratio,
    }
}

fn validate_clip_plane(values: &[f32], context: &str) -> PyResult<([f32; 3], f32)> {
    if values.len() != 4 {
        return Err(value_error(
            context,
            format!(
                "clip plane must be [nx, ny, nz, offset], got {} values",
                values.len()
            ),
        ));
    }
    let [nx, ny, nz, offset] = [values[0], values[1], values[2], values[3]];
    if ![nx, ny, nz, offset].iter().all(|value| value.is_finite()) {
        return Err(value_error(context, "normal and offset must be finite"));
    }
    let norm = (nx * nx + ny * ny + nz * nz).sqrt();
    if norm <= 0.0 || !norm.is_finite() {
        return Err(value_error(context, "normal must have non-zero length"));
    }
    Ok(([nx / norm, ny / norm, nz / norm], offset))
}

fn apply_clip_plane(spheres: &mut Vec<CollisionSphere>, normal: [f32; 3], offset: f32) {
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

struct FitOptions {
    num_spheres: Option<usize>,
    sphere_density: f32,
    fit_type: String,
    iterations: usize,
    coverage_weight: Option<f32>,
    protrusion_weight: Option<f32>,
}

fn validate_fit_options(options: &FitOptions, context: &str) -> PyResult<()> {
    if !options.sphere_density.is_finite() || options.sphere_density <= 0.0 {
        return Err(value_error(
            context,
            format!(
                "sphere_density must be finite and positive, got {}",
                options.sphere_density
            ),
        ));
    }
    for (name, weight) in [
        ("coverage_weight", options.coverage_weight),
        ("protrusion_weight", options.protrusion_weight),
    ] {
        if let Some(weight) = weight
            && (!weight.is_finite() || weight < 0.0)
        {
            return Err(value_error(
                context,
                format!("{name} must be finite and non-negative, got {weight}"),
            ));
        }
    }
    if let Some(count) = options.num_spheres
        && count == 0
    {
        return Err(value_error("num_spheres", "must be positive"));
    }
    match options.fit_type.as_str() {
        "morphit" | "voxel" => Ok(()),
        "surface" => Err(PyNotImplementedError::new_err(format!(
            "curobo_py: {context}: SphereFitType.SURFACE has no Rust surface-fit \
             strategy; use VOXEL or MORPHIT"
        ))),
        other => Err(value_error(
            "fit_type",
            format!("unknown sphere fit strategy {other:?}"),
        )),
    }
}

fn fit_spheres_on_mesh(
    mesh: &TriangleMesh,
    options: &FitOptions,
    clip: Option<([f32; 3], f32)>,
) -> PyResult<Vec<CollisionSphere>> {
    let resolved = match options.num_spheres {
        Some(count) => count,
        None => estimate_sphere_count(mesh, options.sphere_density),
    };
    let mut spheres = match options.fit_type.as_str() {
        "voxel" => {
            fit_spheres_to_mesh(
                mesh,
                SphereFitConfig {
                    num_spheres: resolved,
                    minimum_radius: 0.0,
                },
            )
            .map_err(|error| value_error("sphere fit", error))?
            .spheres
        }
        "morphit" => {
            let defaults = MorphItLossWeights::default();
            let config = MorphItConfig {
                num_spheres: resolved,
                iterations: options.iterations,
                loss_weights: MorphItLossWeights {
                    coverage: options.coverage_weight.unwrap_or(defaults.coverage),
                    protrusion: options.protrusion_weight.unwrap_or(defaults.protrusion),
                    ..defaults
                },
                max_spheres: if options.num_spheres.is_some() {
                    resolved
                } else {
                    0
                },
                ..MorphItConfig::default()
            };
            morphit_sphere_fit(mesh, &config)
                .map_err(|error| value_error("sphere fit", error))?
                .spheres
        }
        _ => unreachable!("fit type was validated above"),
    };
    if let Some((normal, offset)) = clip {
        apply_clip_plane(&mut spheres, normal, offset);
    }
    Ok(spheres)
}

fn load_link_mesh(
    builder: &ModelRobotBuilder,
    link: &Link,
    use_collision_mesh: bool,
) -> PyResult<Option<TriangleMesh>> {
    let mesh_refs = if use_collision_mesh {
        &link.collision_meshes
    } else {
        &link.visual_meshes
    };
    if mesh_refs.is_empty() {
        return Ok(None);
    }
    let mut vertices: Vec<Vec3> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    for mesh_ref in mesh_refs {
        let path = builder.resolve_mesh(&mesh_ref.filename);
        if !path.is_file() {
            return Err(value_error(
                "fit_collision_spheres",
                format!(
                    "link {} references mesh {}, which is not a file at {}",
                    link.name,
                    mesh_ref.filename,
                    path.display()
                ),
            ));
        }
        let extension = path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.to_ascii_lowercase())
            .unwrap_or_default();
        if extension != "obj" {
            return Err(value_error(
                "fit_collision_spheres",
                format!(
                    "link {} mesh {} has unsupported format '.{extension}'; curobo_py sphere \
                     fitting reads Wavefront .obj meshes (pass use_collision_mesh=True for a \
                     robot whose collision meshes are OBJ)",
                    link.name, mesh_ref.filename
                ),
            ));
        }
        let mesh = TriangleMesh::from_obj_file(&path).map_err(|error| {
            value_error(
                "fit_collision_spheres",
                format!("link {} mesh {}: {}", link.name, mesh_ref.filename, error),
            )
        })?;
        let origin = mesh_ref.origin;
        let scale = mesh_ref.scale.unwrap_or([1.0, 1.0, 1.0]);
        let matrix = origin.matrix;
        for triangle in 0..mesh.triangle_count() {
            let Some(corners) = mesh.triangle(triangle) else {
                continue;
            };
            let base = vertices.len() as u32;
            for corner in corners {
                let point = corner.to_array();
                let scaled = [
                    point[0] * scale[0],
                    point[1] * scale[1],
                    point[2] * scale[2],
                ];
                let transformed = [
                    matrix[0][0] * scaled[0]
                        + matrix[0][1] * scaled[1]
                        + matrix[0][2] * scaled[2]
                        + origin.xyz[0],
                    matrix[1][0] * scaled[0]
                        + matrix[1][1] * scaled[1]
                        + matrix[1][2] * scaled[2]
                        + origin.xyz[1],
                    matrix[2][0] * scaled[0]
                        + matrix[2][1] * scaled[1]
                        + matrix[2][2] * scaled[2]
                        + origin.xyz[2],
                ];
                let vertex = Vec3::from_array(transformed)
                    .map_err(|error| value_error("fit_collision_spheres", error))?;
                vertices.push(vertex);
            }
            triangles.push([base, base + 1, base + 2]);
        }
    }
    if triangles.is_empty() {
        return Ok(None);
    }
    TriangleMesh::from_triangles(vertices, triangles)
        .map(Some)
        .map_err(|error| value_error("fit_collision_spheres", error))
}

fn forward_spheres_batch(
    kinematics: &Kinematics,
    positions: &[f32],
    count: usize,
) -> PyResult<Vec<Vec<[f32; 4]>>> {
    let dof = kinematics.dof();
    let tensor = Tensor::new(&[count, dof], positions.to_vec())
        .map_err(|error| value_error("forward kinematics", error))?;
    let names = if dof == 0 {
        None
    } else {
        Some(kinematics.joint_names().to_vec())
    };
    let state = JointState::from_position(tensor, names)
        .map_err(|error| value_error("forward kinematics", error))?;
    let result = kinematics
        .forward(&state)
        .map_err(|error| value_error("forward kinematics", error))?;
    let data = result.robot_spheres().data();
    let spheres = kinematics.num_spheres();
    let mut out = Vec::with_capacity(count);
    for sample in 0..count {
        let mut row = Vec::with_capacity(spheres);
        for index in 0..spheres {
            let base = (sample * spheres + index) * 4;
            row.push([data[base], data[base + 1], data[base + 2], data[base + 3]]);
        }
        out.push(row);
    }
    Ok(out)
}

fn first_primes(count: usize) -> Vec<u32> {
    let mut primes = Vec::with_capacity(count);
    let mut candidate = 2u32;
    while primes.len() < count {
        if primes.iter().all(|prime| !candidate.is_multiple_of(*prime)) {
            primes.push(candidate);
        }
        candidate += 1;
    }
    primes
}

fn radical_inverse(mut index: u32, base: u32) -> f32 {
    let mut result = 0.0f32;
    let mut scale = 1.0f32 / base as f32;
    while index > 0 {
        result += (index % base) as f32 * scale;
        index /= base;
        scale /= base as f32;
    }
    result
}

fn sample_configurations(
    model: &KinematicsModel,
    count: usize,
    margin: f32,
    seed: u64,
) -> Vec<f32> {
    let dof = model.dof();
    let limits = model.joint_limits();
    let primes = first_primes(dof);
    let seed_value = seed as u32;
    let mut out = Vec::with_capacity(count * dof);
    for sample in 0..count {
        for joint in 0..dof {
            let limit = limits[joint];
            let low = limit.lower - margin;
            let high = limit.upper + margin;
            let value = if low.is_finite() && high.is_finite() && high > low {
                let offset = seed_value
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add((joint as u32).wrapping_mul(40_503))
                    .wrapping_add(1);
                let index = (sample as u32).wrapping_add(offset);
                let unit = radical_inverse(index, primes[joint]);
                low + unit * (high - low)
            } else {
                0.0
            };
            out.push(value);
        }
    }
    out
}

fn unique_link_pairs(model: &KinematicsModel) -> Vec<(String, String)> {
    let mut pairs: Vec<(String, String)> = Vec::new();
    for pair in model.self_collision_pairs() {
        let first = model.spheres()[pair[0] as usize].link;
        let second = model.spheres()[pair[1] as usize].link;
        let names = (
            model.links()[first].name.clone(),
            model.links()[second].name.clone(),
        );
        if !pairs.contains(&names) {
            pairs.push(names);
        }
    }
    pairs.sort();
    pairs
}

/// A built `robot_cfg.kinematics` configuration returned by `RobotBuilder.build`.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct KinematicsLoaderConfig {
    cfg: KinematicsCfg,
}

impl KinematicsLoaderConfig {
    fn field<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        let value = kinematics_config_value(&self.cfg, true);
        let ConfigValue::Map(entries) = value else {
            return Ok(None);
        };
        match entries.iter().find(|(name, _)| name == key) {
            Some((_, value)) => Ok(Some(config_value_to_py(py, value)?)),
            None => Ok(None),
        }
    }
}

#[pymethods]
impl KinematicsLoaderConfig {
    /// Kinematics mapping as a plain Python dict, matching the saved YAML fields.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        match kinematics_config_value(&self.cfg, true) {
            ConfigValue::Map(entries) => {
                let dictionary = PyDict::new(py);
                for (key, value) in entries {
                    dictionary.set_item(key.as_str(), config_value_to_py(py, &value)?)?;
                }
                Ok(dictionary)
            }
            _ => unreachable!("a kinematics config value is a mapping"),
        }
    }

    #[getter]
    fn base_link(&self) -> &str {
        &self.cfg.base_link
    }

    #[getter]
    fn tool_frames(&self) -> Vec<String> {
        self.cfg.tool_frames.clone()
    }

    #[getter]
    fn urdf_path(&self) -> Option<String> {
        self.cfg.urdf_path.clone()
    }

    #[getter]
    fn asset_root_path(&self) -> Option<String> {
        self.cfg.asset_root_path.clone()
    }

    #[getter]
    fn collision_link_names(&self) -> Vec<String> {
        self.cfg.collision_link_names.clone()
    }

    #[getter]
    fn mesh_link_names(&self) -> Vec<String> {
        self.cfg.mesh_link_names.clone()
    }

    #[getter]
    fn format_version(&self) -> Option<f32> {
        self.cfg.format_version
    }

    #[getter]
    fn collision_spheres<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match &self.cfg.collision_spheres {
            Some(items) => Ok(Some(link_spheres_to_py(py, items)?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn self_collision_ignore<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match &self.cfg.self_collision_ignore {
            Some(matrix) => Ok(Some(collision_matrix_to_py(py, matrix)?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn self_collision_buffer<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        float_map_to_py(py, self.cfg.self_collision_buffer.as_deref().unwrap_or(&[]))
    }

    #[getter]
    fn lock_joints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        float_map_to_py(py, self.cfg.lock_joints.as_deref().unwrap_or(&[]))
    }

    #[getter]
    fn cspace<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.field(py, "cspace")
    }
}

/// Native robot builder over `curobo-model::RobotBuilder`.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct RobotBuilder {
    builder: ModelRobotBuilder,
}

#[pymethods]
impl RobotBuilder {
    #[new]
    #[pyo3(signature = (urdf_file, mesh_root, urdf_path, asset_path, tool_frames=None))]
    fn new(
        urdf_file: String,
        mesh_root: String,
        urdf_path: String,
        asset_path: String,
        tool_frames: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let mut builder = ModelRobotBuilder::from_file(&urdf_file, &mesh_root)
            .map_err(|error| model_error("RobotBuilder", error))?;
        builder.set_path_labels(urdf_path, asset_path);
        if let Some(frames) = tool_frames {
            builder.set_tool_frames(frames);
        }
        Ok(Self { builder })
    }

    #[staticmethod]
    fn from_config(config_path: String, assets_root: String) -> PyResult<Self> {
        let (_, builder) = ModelRobotBuilder::from_config(&config_path, &assets_root)
            .map_err(|error| model_error("RobotBuilder.from_config", error))?;
        Ok(Self { builder })
    }

    #[getter]
    fn urdf_path(&self) -> String {
        self.builder.urdf_path().to_owned()
    }

    #[getter]
    fn asset_path(&self) -> String {
        self.builder.asset_path().to_owned()
    }

    #[getter]
    fn tool_frames(&self) -> Vec<String> {
        self.builder.tool_frames().to_vec()
    }

    #[getter]
    fn collision_link_names(&self) -> Vec<String> {
        self.builder.collision_link_names()
    }

    #[getter]
    fn collision_spheres<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.builder.collision_spheres() {
            Some(items) => Ok(Some(link_spheres_to_py(py, items)?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn collision_matrix<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.builder.collision_matrix() {
            Some(matrix) => Ok(Some(collision_matrix_to_py(py, matrix)?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn num_spheres(&self) -> usize {
        self.builder.num_spheres()
    }

    #[getter]
    fn link_metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = PyDict::new(py);
        for (link, metrics) in self.builder.link_metrics() {
            let item = PyDict::new(py);
            item.set_item("num_spheres", metrics.num_spheres)?;
            item.set_item("coverage", metrics.coverage)?;
            item.set_item("protrusion", metrics.protrusion)?;
            item.set_item("protrusion_dist_mean", metrics.protrusion_dist_mean)?;
            item.set_item("protrusion_dist_p95", metrics.protrusion_dist_p95)?;
            item.set_item("surface_gap_mean", metrics.surface_gap_mean)?;
            item.set_item("surface_gap_p95", metrics.surface_gap_p95)?;
            item.set_item("max_uncovered_gap", metrics.max_uncovered_gap)?;
            item.set_item("volume_ratio", metrics.volume_ratio)?;
            result.set_item(link.as_str(), item)?;
        }
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (sphere_density=1.0, surface_radius=0.002, fit_type="morphit".to_owned(), use_collision_mesh=false, iterations=200, coverage_weight=None, protrusion_weight=None, compute_metrics=false, clip_links=None))]
    fn fit_collision_spheres<'py>(
        &mut self,
        py: Python<'py>,
        sphere_density: f32,
        surface_radius: f32,
        fit_type: String,
        use_collision_mesh: bool,
        iterations: usize,
        coverage_weight: Option<f32>,
        protrusion_weight: Option<f32>,
        compute_metrics: bool,
        clip_links: Option<Vec<(String, Vec<f32>)>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if !surface_radius.is_finite() || surface_radius < 0.0 {
            return Err(value_error(
                "fit_collision_spheres",
                format!("surface_radius must be finite and non-negative, got {surface_radius}"),
            ));
        }
        let options = FitOptions {
            num_spheres: None,
            sphere_density,
            fit_type,
            iterations,
            coverage_weight,
            protrusion_weight,
        };
        validate_fit_options(&options, "fit_collision_spheres")?;
        let mut clips: BTreeMap<String, ([f32; 3], f32)> = BTreeMap::new();
        if let Some(clip_links) = clip_links {
            for (link, values) in clip_links {
                clips.insert(link, validate_clip_plane(&values, "fit_collision_spheres")?);
            }
        }
        let links = self.builder.urdf().links.clone();
        let mut fitted: Vec<(String, Vec<CollisionSphere>)> = Vec::new();
        let mut metrics: Vec<(String, curobo_model::LinkFitMetrics)> = Vec::new();
        for link in &links {
            let Some(mesh) = load_link_mesh(&self.builder, link, use_collision_mesh)? else {
                continue;
            };
            let clip = clips.get(&link.name).copied();
            let spheres = fit_spheres_on_mesh(&mesh, &options, clip)?;
            if compute_metrics {
                let computed =
                    compute_sphere_fit_metrics(&mesh, &spheres, SphereFitMetricCfg::default())
                        .map_err(|error| value_error("sphere fit metrics", error))?;
                metrics.push((link.name.clone(), link_fit_metrics(&computed)));
            }
            fitted.push((link.name.clone(), spheres));
        }
        for (link, link_metrics) in metrics {
            self.builder.record_link_metrics(&link, link_metrics);
        }
        for (link, spheres) in &fitted {
            self.builder
                .set_link_spheres(link, spheres.clone())
                .map_err(|error| model_error("fit_collision_spheres", error))?;
        }
        link_spheres_to_py(py, &fitted)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (link_name, num_spheres=None, sphere_density=1.0, surface_radius=0.002, fit_type="morphit".to_owned(), use_collision_mesh=false, iterations=200, coverage_weight=None, protrusion_weight=None, compute_metrics=false, clip_plane=None))]
    fn refit_link_spheres<'py>(
        &mut self,
        py: Python<'py>,
        link_name: String,
        num_spheres: Option<usize>,
        sphere_density: f32,
        surface_radius: f32,
        fit_type: String,
        use_collision_mesh: bool,
        iterations: usize,
        coverage_weight: Option<f32>,
        protrusion_weight: Option<f32>,
        compute_metrics: bool,
        clip_plane: Option<Vec<f32>>,
    ) -> PyResult<Bound<'py, PyList>> {
        if !surface_radius.is_finite() || surface_radius < 0.0 {
            return Err(value_error(
                "refit_link_spheres",
                format!("surface_radius must be finite and non-negative, got {surface_radius}"),
            ));
        }
        let options = FitOptions {
            num_spheres,
            sphere_density,
            fit_type,
            iterations,
            coverage_weight,
            protrusion_weight,
        };
        validate_fit_options(&options, "refit_link_spheres")?;
        let clip = match &clip_plane {
            Some(values) => Some(validate_clip_plane(values, "clip_plane")?),
            None => None,
        };
        let no_geometry = || {
            value_error(
                "refit_link_spheres",
                format!("Link '{link_name}' has no mesh geometry"),
            )
        };
        let Some(link) = self.builder.urdf().link(&link_name).cloned() else {
            return Err(no_geometry());
        };
        let Some(mesh) = load_link_mesh(&self.builder, &link, use_collision_mesh)? else {
            return Err(no_geometry());
        };
        let spheres = fit_spheres_on_mesh(&mesh, &options, clip)?;
        if compute_metrics {
            let computed =
                compute_sphere_fit_metrics(&mesh, &spheres, SphereFitMetricCfg::default())
                    .map_err(|error| value_error("sphere fit metrics", error))?;
            self.builder
                .record_link_metrics(&link_name, link_fit_metrics(&computed));
        }
        self.builder
            .set_link_spheres(&link_name, spheres.clone())
            .map_err(|error| model_error("refit_link_spheres", error))?;
        spheres_to_py(py, &spheres)
    }

    #[pyo3(signature = (prune_collisions=true, num_samples=1000, batch_size=10000, seed=345, custom_ignore=None))]
    fn compute_collision_matrix<'py>(
        &mut self,
        py: Python<'py>,
        prune_collisions: bool,
        num_samples: usize,
        batch_size: usize,
        seed: u64,
        custom_ignore: Option<Vec<(String, Vec<String>)>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if num_samples == 0 {
            return Err(value_error(
                "compute_collision_matrix",
                "num_samples must be positive",
            ));
        }
        if batch_size == 0 {
            return Err(value_error(
                "compute_collision_matrix",
                "batch_size must be positive",
            ));
        }
        if self.builder.collision_spheres().is_none() {
            return Err(value_error(
                "compute_collision_matrix",
                "Must call fit_collision_spheres() before compute_collision_matrix()",
            ));
        }
        self.builder.reset_collision_matrix();
        if let Some(custom_ignore) = custom_ignore {
            for (link_name, ignore_links) in custom_ignore {
                self.builder
                    .add_collision_ignore(&link_name, &ignore_links)
                    .map_err(|error| model_error("compute_collision_matrix", error))?;
            }
        }
        let mut cfg = self
            .builder
            .build_config()
            .map_err(|error| model_error("compute_collision_matrix", error))?;
        let mut model = KinematicsModel::from_config(&cfg, self.builder.urdf())
            .map_err(|error| model_error("compute_collision_matrix", error))?;
        let mut kinematics = Kinematics::new(model.clone());
        let mut added = 0usize;
        if !model.spheres().is_empty() && !model.self_collision_pairs().is_empty() {
            let defaults = default_joint_position(&cfg, &model);
            let spheres = forward_spheres_batch(&kinematics, &defaults, 1)?;
            let check = check_collision_spheres(&model, &spheres[0])
                .map_err(|error| model_error("compute_collision_matrix", error))?;
            for (first, second) in check.colliding_pairs {
                added += self
                    .builder
                    .add_collision_ignore(&first, &[second])
                    .map_err(|error| model_error("compute_collision_matrix", error))?;
            }
        }
        if added > 0 {
            cfg = self
                .builder
                .build_config()
                .map_err(|error| model_error("compute_collision_matrix", error))?;
            model = KinematicsModel::from_config(&cfg, self.builder.urdf())
                .map_err(|error| model_error("compute_collision_matrix", error))?;
            kinematics = Kinematics::new(model.clone());
        }
        if prune_collisions
            && model.dof() > 0
            && !model.spheres().is_empty()
            && !model.self_collision_pairs().is_empty()
        {
            let enabled = unique_link_pairs(&model);
            if !enabled.is_empty() {
                let mut colliding: HashSet<(String, String)> = HashSet::new();
                let positions = sample_configurations(&model, num_samples, 0.1, seed);
                let mut offset = 0usize;
                while offset < num_samples {
                    let count = batch_size.min(num_samples - offset);
                    let chunk = &positions[offset * model.dof()..(offset + count) * model.dof()];
                    let batch = forward_spheres_batch(&kinematics, chunk, count)?;
                    for spheres in &batch {
                        let check = check_collision_spheres(&model, spheres)
                            .map_err(|error| model_error("compute_collision_matrix", error))?;
                        for pair in check.colliding_pairs {
                            colliding.insert(pair);
                        }
                    }
                    offset += count;
                }
                for (first, second) in enabled {
                    if !colliding.contains(&(first.clone(), second.clone())) {
                        self.builder
                            .add_collision_ignore(&first, &[second])
                            .map_err(|error| model_error("compute_collision_matrix", error))?;
                    }
                }
            }
        }
        let matrix = self
            .builder
            .collision_matrix()
            .expect("compute_collision_matrix initializes the ignore matrix");
        collision_matrix_to_py(py, matrix)
    }

    fn add_collision_ignore(
        &mut self,
        link_name: String,
        ignore_links: Vec<String>,
    ) -> PyResult<()> {
        self.builder
            .add_collision_ignore(&link_name, &ignore_links)
            .map_err(|error| model_error("add_collision_ignore", error))?;
        Ok(())
    }

    fn remove_collision_ignore(
        &mut self,
        link_name: String,
        ignore_links: Vec<String>,
    ) -> PyResult<()> {
        self.builder
            .remove_collision_ignore(&link_name, &ignore_links)
            .map_err(|error| model_error("remove_collision_ignore", error))?;
        Ok(())
    }

    fn build(&mut self) -> PyResult<KinematicsLoaderConfig> {
        let cfg = self
            .builder
            .build_config()
            .map_err(|error| model_error("RobotBuilder.build", error))?;
        let _model = KinematicsModel::from_config(&cfg, self.builder.urdf())
            .map_err(|error| model_error("RobotBuilder.build", error))?;
        Ok(KinematicsLoaderConfig { cfg })
    }

    fn save_config(
        &self,
        config: PyRef<'_, KinematicsLoaderConfig>,
        output_path: String,
        include_cspace: bool,
    ) -> PyResult<()> {
        write_robot_yaml(&config.cfg, &output_path, include_cspace)
            .map_err(|error| model_error("RobotBuilder.save", error))
    }

    fn save_xrdf_config(
        &self,
        config: PyRef<'_, KinematicsLoaderConfig>,
        output_path: String,
        geometry_name: String,
    ) -> PyResult<()> {
        write_robot_xrdf(&config.cfg, &output_path, &geometry_name)
            .map_err(|error| model_error("RobotBuilder.save_xrdf", error))
    }
}

/// Framework facts of a debugged robot model.
#[pyclass(module = "curobo_py._native", frozen)]
#[derive(Clone)]
pub(crate) struct RobotModelView {
    model: KinematicsModel,
}

#[pymethods]
impl RobotModelView {
    #[getter]
    fn base_link(&self) -> String {
        self.model.base_link().to_owned()
    }

    #[getter]
    fn joint_names(&self) -> Vec<String> {
        self.model.joint_names().to_vec()
    }

    #[getter]
    fn locked_joint_names(&self) -> Vec<String> {
        self.model
            .locked_joints()
            .iter()
            .map(|joint| joint.name.clone())
            .collect()
    }

    #[getter]
    fn tool_frames(&self) -> Vec<String> {
        self.model.tool_frames().to_vec()
    }

    #[getter]
    fn dof(&self) -> usize {
        self.model.dof()
    }

    #[getter]
    fn num_links(&self) -> usize {
        self.model.links().len()
    }

    #[getter]
    fn num_spheres(&self) -> usize {
        self.model.spheres().len()
    }
}

/// Native robot collision-configuration debugger over
/// `curobo-model::RobotDebugger`.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct RobotDebugger {
    debugger: ModelRobotDebugger,
    kinematics: Kinematics,
}

impl RobotDebugger {
    fn from_model_debugger(debugger: ModelRobotDebugger) -> Self {
        let kinematics = Kinematics::new(debugger.model().clone());
        Self {
            debugger,
            kinematics,
        }
    }

    fn check_at<'py>(&self, py: Python<'py>, positions: &[f32]) -> PyResult<Bound<'py, PyDict>> {
        let dof = self.kinematics.dof();
        if positions.len() != dof {
            return Err(value_error(
                "check_collision_at_config",
                format!(
                    "joint_position must have {dof} elements, got {}",
                    positions.len()
                ),
            ));
        }
        require_finite("joint_position", positions)?;
        let check = if self.kinematics.num_spheres() == 0 {
            CollisionCheck {
                has_collision: false,
                num_colliding_pairs: 0,
                colliding_pairs: Vec::new(),
                max_penetration: 0.0,
                distances: Vec::new(),
            }
        } else {
            let spheres = forward_spheres_batch(&self.kinematics, positions, 1)?;
            check_collision_spheres(self.kinematics.model(), &spheres[0])
                .map_err(|error| model_error("check_collision_at_config", error))?
        };
        collision_check_to_py(py, &check)
    }
}

#[pymethods]
impl RobotDebugger {
    #[new]
    fn new(config_path: String, assets_root: String) -> PyResult<Self> {
        let debugger = ModelRobotDebugger::from_robot_file(&config_path, &assets_root)
            .map_err(|error| model_error("RobotDebugger", error))?;
        Ok(Self::from_model_debugger(debugger))
    }

    #[staticmethod]
    fn from_xrdf(xrdf_path: String, urdf_path: String, assets_root: String) -> PyResult<Self> {
        let debugger =
            ModelRobotDebugger::from_xrdf(&xrdf_path, Some(Path::new(&urdf_path)), &assets_root)
                .map_err(|error| model_error("RobotDebugger.from_xrdf", error))?;
        Ok(Self::from_model_debugger(debugger))
    }

    fn robot_config(&self) -> PyResult<KinematicsLoaderConfig> {
        let cfg =
            self.debugger.config().cloned().ok_or_else(|| {
                value_error("RobotDebugger.robot_config", "no robot config loaded")
            })?;
        Ok(KinematicsLoaderConfig { cfg })
    }

    fn robot_model(&self) -> RobotModelView {
        RobotModelView {
            model: self.kinematics.model().clone(),
        }
    }

    #[getter]
    fn config_path(&self) -> Option<String> {
        self.debugger.config_path().map(str::to_owned)
    }

    fn check_default_joint_configuration_collision<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let positions = self.debugger.default_joint_position();
        self.check_at(py, &positions)
    }

    fn check_collision_at_config<'py>(
        &self,
        py: Python<'py>,
        joint_position: Vec<f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.check_at(py, &joint_position)
    }

    fn sample_collision_checks<'py>(
        &self,
        py: Python<'py>,
        num_samples: usize,
        batch_size: usize,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        if num_samples == 0 {
            return Err(value_error(
                "sample_collision_checks",
                "num_samples must be positive",
            ));
        }
        if batch_size == 0 {
            return Err(value_error(
                "sample_collision_checks",
                "batch_size must be positive",
            ));
        }
        let mut collision_count = 0usize;
        let mut frequencies: BTreeMap<(String, String), usize> = BTreeMap::new();
        let model = self.kinematics.model();
        if model.dof() > 0
            && !model.spheres().is_empty()
            && !model.self_collision_pairs().is_empty()
        {
            let positions = sample_configurations(model, num_samples, 0.0, seed);
            let mut offset = 0usize;
            while offset < num_samples {
                let count = batch_size.min(num_samples - offset);
                let chunk = &positions[offset * model.dof()..(offset + count) * model.dof()];
                let batch = forward_spheres_batch(&self.kinematics, chunk, count)?;
                for spheres in &batch {
                    let check = check_collision_spheres(model, spheres)
                        .map_err(|error| model_error("sample_collision_checks", error))?;
                    if check.has_collision {
                        collision_count += 1;
                        for pair in check.colliding_pairs {
                            *frequencies.entry(pair).or_insert(0) += 1;
                        }
                    }
                }
                offset += count;
            }
        }
        let mut frequent: Vec<((String, String), usize)> = frequencies.into_iter().collect();
        frequent.sort_by(|(left_pair, left_count), (right_pair, right_count)| {
            right_count
                .cmp(left_count)
                .then_with(|| left_pair.cmp(right_pair))
        });
        let result = PyDict::new(py);
        result.set_item("total_samples", num_samples)?;
        result.set_item("collision_count", collision_count)?;
        result.set_item(
            "collision_rate",
            collision_count as f32 / num_samples as f32 * 100.0,
        )?;
        let frequent_list = PyList::empty(py);
        for (pair, count) in frequent {
            let pair_tuple = PyTuple::new(py, [pair.0.as_str(), pair.1.as_str()])?;
            let entry = PyTuple::new(
                py,
                [
                    pair_tuple.into_any(),
                    PyInt::new(py, count as i64).into_any(),
                ],
            )?;
            frequent_list.append(entry)?;
        }
        result.set_item("frequent_collisions", frequent_list)?;
        Ok(result)
    }

    fn find_never_colliding_pairs(
        &self,
        num_samples: usize,
        batch_size: usize,
        seed: u64,
    ) -> PyResult<Vec<(String, String)>> {
        if num_samples == 0 {
            return Err(value_error(
                "find_never_colliding_pairs",
                "num_samples must be positive",
            ));
        }
        if batch_size == 0 {
            return Err(value_error(
                "find_never_colliding_pairs",
                "batch_size must be positive",
            ));
        }
        let model = self.kinematics.model();
        if model.dof() == 0 || model.spheres().is_empty() || model.self_collision_pairs().is_empty()
        {
            return Ok(Vec::new());
        }
        let enabled = unique_link_pairs(model);
        let mut colliding: HashSet<(String, String)> = HashSet::new();
        let positions = sample_configurations(model, num_samples, 0.1, seed);
        let mut offset = 0usize;
        while offset < num_samples {
            let count = batch_size.min(num_samples - offset);
            let chunk = &positions[offset * model.dof()..(offset + count) * model.dof()];
            let batch = forward_spheres_batch(&self.kinematics, chunk, count)?;
            for spheres in &batch {
                let check = check_collision_spheres(model, spheres)
                    .map_err(|error| model_error("find_never_colliding_pairs", error))?;
                for pair in check.colliding_pairs {
                    colliding.insert(pair);
                }
            }
            offset += count;
        }
        Ok(enabled
            .into_iter()
            .filter(|pair| !colliding.contains(pair))
            .collect())
    }

    fn collision_matrix_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let stats = self.debugger.collision_matrix_stats();
        let result = PyDict::new(py);
        result.set_item("num_spheres", stats.num_spheres)?;
        result.set_item("total_possible_pairs", stats.total_possible_pairs)?;
        result.set_item("checked_pairs", stats.checked_pairs)?;
        result.set_item("ignored_pairs", stats.ignored_pairs)?;
        result.set_item("collision_links", stats.collision_links)?;
        Ok(result)
    }
}
