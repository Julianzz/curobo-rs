// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the robot-scene collision checker facade.
//!
//! [`NativeRobotCollisionChecker`] wraps
//! [`curobo_collision::RobotCollisionChecker`] behind [`NativeHandle`] and
//! receives contiguous float32 NumPy arrays from the Python
//! `curobo_py.collision_checking` facade. Scene specifications are copied into
//! an owned `curobo_collision::MultiEnvScene`, so later Python mutations or
//! destruction of a `Scene`/`SceneData` never reach a live checker.

use std::path::Path;

use curobo_collision::{
    Capsule, Cuboid, Cylinder, MeshObstacle, MultiEnvScene, RobotCheckerError,
    RobotCollisionChecker, RobotCollisionCheckerCfg, SceneCapacity, Sphere, TriangleMesh,
    VoxelGrid,
};
use curobo_kinematics::Kinematics;
use curobo_model::{ConfigError, KinematicsModel, ModelError, RobotCfg, UrdfModel};
use curobo_types::Tensor;
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{PyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn};
use pyo3::exceptions::PyFileNotFoundError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::error::{pose_to_se3, require_finite, value_error};
use crate::handle::{NativeHandle, destroy_on_del};

type PyArrayObject = Py<PyAny>;

fn model_error(context: &str, error: ModelError) -> PyErr {
    match error {
        ModelError::Config(ConfigError::Io { path, message }) => PyFileNotFoundError::new_err(
            format!("curobo_py: {context}: failed to read {path}: {message}"),
        ),
        other => value_error(context, other),
    }
}

fn build_model(config_json: &str) -> Result<KinematicsModel, ModelError> {
    let cfg = RobotCfg::parse(config_json, "<curobo_py.collision_checking>")?;
    let urdf_path = cfg
        .kinematics
        .urdf_path
        .as_deref()
        .ok_or(ModelError::MissingUrdfPath)?;
    let urdf = UrdfModel::from_file(Path::new(urdf_path))?;
    KinematicsModel::from_config(&cfg.kinematics, &urdf)
}

fn f32_array_dyn(py: Python<'_>, shape: &[usize], values: Vec<f32>) -> PyResult<PyArrayObject> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(|error| value_error("RobotCollisionChecker output", error))?;
    Ok(PyArray::from_owned_array(py, array).into_any().unbind())
}

fn bool_array_dyn(py: Python<'_>, shape: &[usize], values: Vec<bool>) -> PyResult<PyArrayObject> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(|error| value_error("RobotCollisionChecker output", error))?;
    Ok(PyArray::from_owned_array(py, array).into_any().unbind())
}

fn tensor_to_array(py: Python<'_>, tensor: &Tensor) -> PyResult<PyArrayObject> {
    f32_array_dyn(py, tensor.shape(), tensor.data().to_vec())
}

fn tensor_from_view(array: &PyReadonlyArrayDyn<'_, f32>, context: &str) -> PyResult<Tensor> {
    let view = array.as_array();
    let shape = view.shape().to_vec();
    let values: Vec<f32> = view.iter().copied().collect();
    Tensor::new(&shape, values).map_err(|error| value_error(context, error))
}

fn type_name(value: &Bound<'_, PyAny>) -> String {
    value.get_type().name().map_or_else(
        |_| "unknown".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

fn extract_f32_values(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<f32>> {
    if let Ok(array) = value.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(array.as_array().iter().copied().collect());
    }
    if let Ok(values) = value.extract::<Vec<f32>>() {
        return Ok(values);
    }
    let tolist = value.getattr("tolist").map_err(|_| {
        value_error(
            context,
            format!("expected a sequence of floats, got {}", type_name(value)),
        )
    })?;
    let list = tolist
        .call0()
        .map_err(|error| value_error(context, format!("expected a numeric sequence: {error}")))?;
    list.extract::<Vec<f32>>()
        .map_err(|error| value_error(context, format!("expected a numeric sequence: {error}")))
}

fn extract_i64_values(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<i64>> {
    if let Ok(values) = value.extract::<Vec<i64>>() {
        return Ok(values);
    }
    let tolist = value.getattr("tolist").map_err(|_| {
        value_error(
            context,
            format!("expected a sequence of integers, got {}", type_name(value)),
        )
    })?;
    let list = tolist
        .call0()
        .map_err(|error| value_error(context, format!("expected an integer sequence: {error}")))?;
    list.extract::<Vec<i64>>()
        .map_err(|error| value_error(context, format!("expected an integer sequence: {error}")))
}

fn extract_f32_rows(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<Vec<f32>>> {
    if let Ok(array) = value.extract::<PyReadonlyArray2<'_, f32>>() {
        return Ok(array
            .as_array()
            .rows()
            .into_iter()
            .map(|row| row.iter().copied().collect())
            .collect());
    }
    if let Ok(rows) = value.extract::<Vec<Vec<f32>>>() {
        return Ok(rows);
    }
    let tolist = value.getattr("tolist").map_err(|_| {
        value_error(
            context,
            format!(
                "expected a two-dimensional float array, got {}",
                type_name(value)
            ),
        )
    })?;
    let list = tolist
        .call0()
        .map_err(|error| value_error(context, format!("expected a numeric array: {error}")))?;
    list.extract::<Vec<Vec<f32>>>()
        .map_err(|error| value_error(context, format!("expected a numeric array: {error}")))
}

fn extract_u32_rows(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<Vec<u32>>> {
    if let Ok(array) = value.extract::<PyReadonlyArray2<'_, u32>>() {
        return Ok(array
            .as_array()
            .rows()
            .into_iter()
            .map(|row| row.iter().copied().collect())
            .collect());
    }
    if let Ok(rows) = value.extract::<Vec<Vec<u32>>>() {
        return Ok(rows);
    }
    let tolist = value.getattr("tolist").map_err(|_| {
        value_error(
            context,
            format!(
                "expected a two-dimensional integer array, got {}",
                type_name(value)
            ),
        )
    })?;
    let list = tolist
        .call0()
        .map_err(|error| value_error(context, format!("expected an integer array: {error}")))?;
    list.extract::<Vec<Vec<u32>>>()
        .map_err(|error| value_error(context, format!("expected an integer array: {error}")))
}

fn extract_vec3(value: &Bound<'_, PyAny>, context: &str) -> PyResult<[f32; 3]> {
    let values = extract_f32_values(value, context)?;
    if values.len() != 3 {
        return Err(value_error(
            context,
            format!("expected 3 values, got {}", values.len()),
        ));
    }
    Ok([values[0], values[1], values[2]])
}

fn extract_pose(value: &Bound<'_, PyAny>, context: &str) -> PyResult<curobo_core::Se3> {
    let values = extract_f32_values(value, context)?;
    if values.len() != 7 {
        return Err(value_error(
            context,
            format!(
                "expected [x, y, z, qw, qx, qy, qz] with 7 values, got {}",
                values.len()
            ),
        ));
    }
    pose_to_se3(
        context,
        [
            values[0], values[1], values[2], values[3], values[4], values[5], values[6],
        ],
    )
}

fn extract_vertices(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<curobo_core::Vec3>> {
    let rows = extract_f32_rows(value, context)?;
    let mut vertices = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        if row.len() != 3 {
            return Err(value_error(
                context,
                format!("vertex {index} must have 3 coordinates, got {}", row.len()),
            ));
        }
        vertices.push(
            curobo_core::Vec3::from_array([row[0], row[1], row[2]])
                .map_err(|error| value_error(context, format!("vertex {index}: {error}")))?,
        );
    }
    Ok(vertices)
}

fn extract_triangles(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<[u32; 3]>> {
    let rows = extract_u32_rows(value, context)?;
    let mut triangles = Vec::with_capacity(rows.len());
    for row in rows {
        if row.len() != 3 {
            return Err(value_error(
                context,
                format!("triangles must have 3 indices, got {}", row.len()),
            ));
        }
        triangles.push([row[0], row[1], row[2]]);
    }
    Ok(triangles)
}

fn mesh_error(context: &str, error: curobo_collision::MeshError) -> PyErr {
    match error {
        curobo_collision::MeshError::Io { .. } => {
            PyFileNotFoundError::new_err(format!("curobo_py: {context}: {error}"))
        }
        _ => value_error(context, error),
    }
}

fn dict_item<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?.ok_or_else(|| {
        value_error(
            "scene spec",
            format!("missing required scene spec key '{key}'"),
        )
    })
}

enum ParsedObstacle {
    Cuboid(Cuboid),
    Capsule(Capsule),
    Cylinder(Cylinder),
    Sphere(Sphere),
    Mesh(MeshObstacle),
    Voxel(VoxelGrid),
}

struct ParsedSpec {
    obstacle: ParsedObstacle,
    enabled: bool,
    layers: u32,
}

fn parse_spec(spec: &Bound<'_, PyAny>) -> PyResult<ParsedSpec> {
    let dict = spec
        .cast::<PyDict>()
        .map_err(|_| value_error("scene spec", "expected a mapping for each obstacle"))?;
    let kind = dict_item(dict, "kind")?.extract::<String>()?;
    let name = dict_item(dict, "name")?.extract::<String>()?;
    if name.is_empty() {
        return Err(value_error("scene spec", "obstacle name must be non-empty"));
    }
    let pose = extract_pose(&dict_item(dict, "pose")?, "scene obstacle pose")?;
    let enabled = match dict.get_item("enabled")? {
        Some(value) => value.extract::<bool>()?,
        None => true,
    };
    let layers = match dict.get_item("layers")? {
        Some(value) => value.extract::<u32>()?,
        None => 1,
    };
    let obstacle = match kind.as_str() {
        "cuboid" => {
            let dims = extract_vec3(&dict_item(dict, "dims")?, "cuboid dims")?;
            require_finite("cuboid dims", &dims)?;
            ParsedObstacle::Cuboid(
                Cuboid::new(name, pose, dims).map_err(|error| value_error("cuboid", error))?,
            )
        }
        "sphere" => {
            let radius = dict_item(dict, "radius")?.extract::<f32>()?;
            require_finite("sphere radius", &[radius])?;
            ParsedObstacle::Sphere(
                Sphere::new(name, pose, radius).map_err(|error| value_error("sphere", error))?,
            )
        }
        "capsule" => {
            let radius = dict_item(dict, "radius")?.extract::<f32>()?;
            let base = extract_vec3(&dict_item(dict, "base")?, "capsule base")?;
            let tip = extract_vec3(&dict_item(dict, "tip")?, "capsule tip")?;
            require_finite(
                "capsule values",
                &[radius, base[0], base[1], base[2], tip[0], tip[1], tip[2]],
            )?;
            ParsedObstacle::Capsule(
                Capsule::new(name, pose, base, tip, radius)
                    .map_err(|error| value_error("capsule", error))?,
            )
        }
        "cylinder" => {
            let radius = dict_item(dict, "radius")?.extract::<f32>()?;
            let height = dict_item(dict, "height")?.extract::<f32>()?;
            require_finite("cylinder values", &[radius, height])?;
            ParsedObstacle::Cylinder(
                Cylinder::new(name, pose, radius, height)
                    .map_err(|error| value_error("cylinder", error))?,
            )
        }
        "mesh" => {
            let mesh = if let Some(path) = dict.get_item("file_path")? {
                let path = path.extract::<String>()?;
                TriangleMesh::from_obj_file(&path)
                    .map_err(|error| mesh_error("mesh file", error))?
            } else {
                let vertices = extract_vertices(&dict_item(dict, "vertices")?, "mesh vertices")?;
                let faces = extract_triangles(&dict_item(dict, "faces")?, "mesh faces")?;
                TriangleMesh::from_triangles(vertices, faces)
                    .map_err(|error| value_error("mesh", error))?
            };
            ParsedObstacle::Mesh(MeshObstacle::new(name, pose, mesh))
        }
        "voxel" => {
            let counts = extract_i64_values(&dict_item(dict, "dims")?, "voxel dims")?;
            if counts.len() != 3 || counts.iter().any(|value| *value <= 0) {
                return Err(value_error(
                    "voxel dims",
                    format!("expected 3 positive counts, got {counts:?}"),
                ));
            }
            let dims = [
                usize::try_from(counts[0])
                    .map_err(|_| value_error("voxel dims", "count overflows usize"))?,
                usize::try_from(counts[1])
                    .map_err(|_| value_error("voxel dims", "count overflows usize"))?,
                usize::try_from(counts[2])
                    .map_err(|_| value_error("voxel dims", "count overflows usize"))?,
            ];
            let voxel_size = dict_item(dict, "voxel_size")?.extract::<f32>()?;
            require_finite("voxel size", &[voxel_size])?;
            let feature = extract_f32_values(&dict_item(dict, "feature")?, "voxel feature")?;
            ParsedObstacle::Voxel(
                VoxelGrid::with_voxel_size(name, pose, dims, voxel_size, feature)
                    .map_err(|error| value_error("voxel grid", error))?,
            )
        }
        other => {
            return Err(value_error(
                "scene spec",
                format!("unknown obstacle kind '{other}'"),
            ));
        }
    };
    Ok(ParsedSpec {
        obstacle,
        enabled,
        layers,
    })
}

fn parse_worlds(worlds: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<ParsedSpec>>> {
    let list = worlds
        .cast::<PyList>()
        .map_err(|_| value_error("scene worlds", "expected a list of environment worlds"))?;
    let mut parsed = Vec::with_capacity(list.len());
    for (env, world) in list.iter().enumerate() {
        let specs = world.cast::<PyList>().map_err(|_| {
            value_error(
                "scene worlds",
                format!("environment {env} must be a list of obstacle mappings"),
            )
        })?;
        let mut world_specs = Vec::with_capacity(specs.len());
        for spec in specs.iter() {
            world_specs.push(parse_spec(&spec)?);
        }
        parsed.push(world_specs);
    }
    Ok(parsed)
}

fn build_world(
    worlds: Vec<Vec<ParsedSpec>>,
    capacity: SceneCapacity,
) -> Result<MultiEnvScene, RobotCheckerError> {
    let num_envs = worlds.len();
    let mut scenes = MultiEnvScene::new(capacity, num_envs)?;
    for (env, specs) in worlds.into_iter().enumerate() {
        for spec in specs {
            let handle = match spec.obstacle {
                ParsedObstacle::Cuboid(obstacle) => scenes.add_cuboid(env, obstacle)?,
                ParsedObstacle::Capsule(obstacle) => scenes.add_capsule(env, obstacle)?,
                ParsedObstacle::Cylinder(obstacle) => scenes.add_cylinder(env, obstacle)?,
                ParsedObstacle::Sphere(obstacle) => scenes.add_sphere(env, obstacle)?,
                ParsedObstacle::Mesh(obstacle) => scenes.add_mesh(env, obstacle)?,
                ParsedObstacle::Voxel(obstacle) => scenes.add_voxel_grid(env, obstacle)?,
            };
            if !spec.enabled || (spec.layers & 1) == 0 {
                scenes.set_obstacle_enabled(env, handle, false)?;
            }
        }
    }
    Ok(scenes)
}

#[pyclass(module = "curobo_py._native")]
pub(crate) struct NativeRobotCollisionChecker {
    handle: NativeHandle<RobotCollisionChecker>,
}

impl Drop for NativeRobotCollisionChecker {
    fn drop(&mut self) {
        destroy_on_del(&self.handle);
    }
}

#[pymethods]
impl NativeRobotCollisionChecker {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        config_json: String,
        activation_distance: f32,
        self_collision: bool,
        scene_collision: bool,
        scene_constraint: bool,
        rejection_ratio: usize,
        pose_weight: Option<Vec<f32>>,
    ) -> PyResult<Self> {
        let model = build_model(&config_json)
            .map_err(|error| model_error("RobotCollisionChecker", error))?;
        let kinematics = Kinematics::new(model);
        let weights = match pose_weight {
            None => [1.0f32; 4],
            Some(values) => {
                if values.len() != 4 {
                    return Err(value_error(
                        "pose_weight",
                        format!("expected 4 values, got {}", values.len()),
                    ));
                }
                [values[0], values[1], values[2], values[3]]
            }
        };
        let cfg = RobotCollisionCheckerCfg {
            collision_activation_distance: activation_distance,
            self_collision_weight: 1.0,
            scene_collision_weight: 1.0,
            rejection_ratio,
            pose_weight: weights,
        };
        let checker = RobotCollisionChecker::new(
            kinematics,
            None,
            cfg,
            self_collision,
            scene_collision,
            scene_constraint,
        )
        .map_err(|error| value_error("RobotCollisionChecker", error))?;
        Ok(Self {
            handle: NativeHandle::new(checker),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn update_world(
        &self,
        py: Python<'_>,
        worlds: &Bound<'_, PyAny>,
        cuboid: usize,
        mesh: usize,
        capsule: usize,
        cylinder: usize,
        sphere: usize,
        voxel: usize,
        voxels_per_grid: usize,
    ) -> PyResult<()> {
        let parsed = parse_worlds(worlds)?;
        let capacity = SceneCapacity {
            cuboid,
            mesh,
            capsule,
            cylinder,
            sphere,
            voxel_grid: voxel,
            voxels_per_grid,
        };
        let outcome = self.handle.with(
            py,
            "RobotCollisionChecker.update_world",
            move |checker| -> Result<(), RobotCheckerError> {
                let scenes = build_world(parsed, capacity)?;
                checker.update_world(scenes);
                Ok(())
            },
        )?;
        outcome.map_err(|error| value_error("RobotCollisionChecker.update_world", error))
    }

    fn compute_kinematics<'py>(
        &self,
        py: Python<'py>,
        q: PyReadonlyArrayDyn<'py, f32>,
    ) -> PyResult<PyArrayObject> {
        let q = tensor_from_view(&q, "RobotCollisionChecker.compute_kinematics.q")?;
        let spheres = self
            .handle
            .with(
                py,
                "RobotCollisionChecker.compute_kinematics",
                move |checker| -> Result<Tensor, RobotCheckerError> {
                    let state = checker.forward_joints(&q)?;
                    Ok(state.robot_spheres().clone())
                },
            )?
            .map_err(|error| value_error("RobotCollisionChecker.compute_kinematics", error))?;
        tensor_to_array(py, &spheres)
    }

    fn get_scene_self_collision_distance_from_joints<'py>(
        &self,
        py: Python<'py>,
        q: PyReadonlyArrayDyn<'py, f32>,
        env_query_idx: Option<Vec<u32>>,
    ) -> PyResult<(PyArrayObject, PyArrayObject)> {
        let q = tensor_from_view(
            &q,
            "RobotCollisionChecker.get_scene_self_collision_distance_from_joints.q",
        )?;
        let outcome = self
            .handle
            .with(
                py,
                "RobotCollisionChecker.get_scene_self_collision_distance_from_joints",
                move |checker| -> Result<(Tensor, Tensor), RobotCheckerError> {
                    if let Some(env) = env_query_idx {
                        let [_, _, _] =
                            q.shape().try_into().map_err(|_| RobotCheckerError::Value {
                                what: "q",
                                detail: "must have shape [batch, horizon, dof]".to_owned(),
                            })?;
                        let state = checker.forward_joints(&q)?;
                        let spheres = state.robot_spheres().clone();
                        let world = checker.get_collision_distance(&spheres, Some(&env))?;
                        let self_distance = checker.get_self_collision_distance(&spheres)?;
                        return Ok((world, self_distance));
                    }
                    checker.get_scene_self_collision_distance_from_joints(&q)
                },
            )?
            .map_err(|error| {
                value_error(
                    "RobotCollisionChecker.get_scene_self_collision_distance_from_joints",
                    error,
                )
            })?;
        let (world, self_distance) = outcome;
        Ok((
            tensor_to_array(py, &world)?,
            tensor_to_array(py, &self_distance)?,
        ))
    }

    fn get_scene_self_collision_distance_from_joint_trajectory<'py>(
        &self,
        py: Python<'py>,
        q: PyReadonlyArrayDyn<'py, f32>,
        env_query_idx: Option<Vec<u32>>,
    ) -> PyResult<(PyArrayObject, PyArrayObject)> {
        self.get_scene_self_collision_distance_from_joints(py, q, env_query_idx)
    }

    fn get_collision_distance<'py>(
        &self,
        py: Python<'py>,
        x_sph: PyReadonlyArrayDyn<'py, f32>,
        env_query_idx: Option<Vec<u32>>,
    ) -> PyResult<PyArrayObject> {
        let spheres =
            tensor_from_view(&x_sph, "RobotCollisionChecker.get_collision_distance.x_sph")?;
        let distance = self
            .handle
            .with(
                py,
                "RobotCollisionChecker.get_collision_distance",
                move |checker| -> Result<Tensor, RobotCheckerError> {
                    checker.get_collision_distance(&spheres, env_query_idx.as_deref())
                },
            )?
            .map_err(|error| value_error("RobotCollisionChecker.get_collision_distance", error))?;
        tensor_to_array(py, &distance)
    }

    fn get_collision_constraint<'py>(
        &self,
        py: Python<'py>,
        x_sph: PyReadonlyArrayDyn<'py, f32>,
        env_query_idx: Option<Vec<u32>>,
    ) -> PyResult<PyArrayObject> {
        let spheres = tensor_from_view(
            &x_sph,
            "RobotCollisionChecker.get_collision_constraint.x_sph",
        )?;
        let distance = self
            .handle
            .with(
                py,
                "RobotCollisionChecker.get_collision_constraint",
                move |checker| -> Result<Tensor, RobotCheckerError> {
                    checker.get_collision_constraint(&spheres, env_query_idx.as_deref())
                },
            )?
            .map_err(|error| {
                value_error("RobotCollisionChecker.get_collision_constraint", error)
            })?;
        tensor_to_array(py, &distance)
    }

    fn get_self_collision_distance<'py>(
        &self,
        py: Python<'py>,
        x_sph: PyReadonlyArrayDyn<'py, f32>,
    ) -> PyResult<PyArrayObject> {
        let spheres = tensor_from_view(
            &x_sph,
            "RobotCollisionChecker.get_self_collision_distance.x_sph",
        )?;
        let distance = self
            .handle
            .with(
                py,
                "RobotCollisionChecker.get_self_collision_distance",
                move |checker| -> Result<Tensor, RobotCheckerError> {
                    checker.get_self_collision_distance(&spheres)
                },
            )?
            .map_err(|error| {
                value_error("RobotCollisionChecker.get_self_collision_distance", error)
            })?;
        tensor_to_array(py, &distance)
    }

    fn get_self_collision<'py>(
        &self,
        py: Python<'py>,
        x_sph: PyReadonlyArrayDyn<'py, f32>,
    ) -> PyResult<PyArrayObject> {
        self.get_self_collision_distance(py, x_sph)
    }

    fn get_collision_vector<'py>(
        &self,
        py: Python<'py>,
        x_sph: PyReadonlyArrayDyn<'py, f32>,
        env_query_idx: Option<Vec<u32>>,
    ) -> PyResult<(PyArrayObject, PyArrayObject)> {
        let spheres = tensor_from_view(&x_sph, "RobotCollisionChecker.get_collision_vector.x_sph")?;
        let outcome = self
            .handle
            .with(
                py,
                "RobotCollisionChecker.get_collision_vector",
                move |checker| -> Result<(Tensor, Tensor), RobotCheckerError> {
                    checker.get_collision_vector(&spheres, env_query_idx.as_deref())
                },
            )?
            .map_err(|error| value_error("RobotCollisionChecker.get_collision_vector", error))?;
        let (distance, gradient) = outcome;
        Ok((
            tensor_to_array(py, &distance)?,
            tensor_to_array(py, &gradient)?,
        ))
    }

    fn get_bound<'py>(
        &self,
        py: Python<'py>,
        q: PyReadonlyArrayDyn<'py, f32>,
        q_tau: Option<PyReadonlyArrayDyn<'py, f32>>,
    ) -> PyResult<PyArrayObject> {
        let q = tensor_from_view(&q, "RobotCollisionChecker.get_bound.q")?;
        let q_tau = match q_tau {
            Some(value) => Some(tensor_from_view(
                &value,
                "RobotCollisionChecker.get_bound.q_tau",
            )?),
            None => None,
        };
        let bound = self
            .handle
            .with(
                py,
                "RobotCollisionChecker.get_bound",
                move |checker| -> Result<Tensor, RobotCheckerError> {
                    checker.get_bound(&q, q_tau.as_ref())
                },
            )?
            .map_err(|error| value_error("RobotCollisionChecker.get_bound", error))?;
        tensor_to_array(py, &bound)
    }

    fn validate<'py>(
        &self,
        py: Python<'py>,
        q: PyReadonlyArrayDyn<'py, f32>,
        env_query_idx: Option<Vec<u32>>,
    ) -> PyResult<PyArrayObject> {
        let q = tensor_from_view(&q, "RobotCollisionChecker.validate.q")?;
        let dims = q.shape().to_vec();
        let (mask, dims) = self
            .handle
            .with(
                py,
                "RobotCollisionChecker.validate",
                move |checker| -> Result<(Vec<bool>, Vec<usize>), RobotCheckerError> {
                    let mask = checker.validate(&q, env_query_idx.as_deref())?;
                    Ok((mask, dims))
                },
            )?
            .map_err(|error| value_error("RobotCollisionChecker.validate", error))?;
        bool_array_dyn(py, &[dims[0], dims[1]], mask)
    }

    fn validate_trajectory<'py>(
        &self,
        py: Python<'py>,
        q: PyReadonlyArrayDyn<'py, f32>,
        env_query_idx: Option<Vec<u32>>,
    ) -> PyResult<PyArrayObject> {
        self.validate(py, q, env_query_idx)
    }

    fn sample<'py>(
        &self,
        py: Python<'py>,
        n: usize,
        mask_valid: bool,
        env_query_idx: Option<Vec<u32>>,
    ) -> PyResult<PyArrayObject> {
        let (values, count, dof) = self
            .handle
            .with(
                py,
                "RobotCollisionChecker.sample",
                move |checker| -> Result<(Vec<f32>, usize, usize), RobotCheckerError> {
                    let dof = checker.dof();
                    let values = checker.sample(n, mask_valid, env_query_idx.as_deref())?;
                    let count = values.len() / dof;
                    Ok((values, count, dof))
                },
            )?
            .map_err(|error| value_error("RobotCollisionChecker.sample", error))?;
        f32_array_dyn(py, &[count, dof], values)
    }

    fn sample_trajectory<'py>(
        &self,
        py: Python<'py>,
        batch: usize,
        horizon: usize,
        mask_valid: bool,
        env_query_idx: Option<Vec<u32>>,
    ) -> PyResult<PyArrayObject> {
        let (values, dof) = self
            .handle
            .with(
                py,
                "RobotCollisionChecker.sample_trajectory",
                move |checker| -> Result<(Vec<f32>, usize), RobotCheckerError> {
                    let dof = checker.dof();
                    let values = checker.sample_trajectory(
                        batch,
                        horizon,
                        mask_valid,
                        env_query_idx.as_deref(),
                    )?;
                    Ok((values, dof))
                },
            )?
            .map_err(|error| value_error("RobotCollisionChecker.sample_trajectory", error))?;
        f32_array_dyn(py, &[batch, horizon, dof], values)
    }

    fn setup_batch_tensors(
        &self,
        py: Python<'_>,
        batch_size: usize,
        horizon: usize,
    ) -> PyResult<()> {
        let outcome = self.handle.with(
            py,
            "RobotCollisionChecker.setup_batch_tensors",
            move |checker| checker.setup_batch_tensors(batch_size, horizon),
        )?;
        outcome.map_err(|error| value_error("RobotCollisionChecker.setup_batch_tensors", error))
    }

    fn clear_scene_cache(&self, py: Python<'_>) -> PyResult<()> {
        let outcome = self.handle.with(
            py,
            "RobotCollisionChecker.clear_scene_cache",
            |checker| -> Result<(), RobotCheckerError> {
                checker.clear_scene_cache();
                Ok(())
            },
        )?;
        outcome.map_err(|error| value_error("RobotCollisionChecker.clear_scene_cache", error))
    }

    fn destroy(&self, py: Python<'_>) {
        let _ = self.handle.destroy_detached(py);
    }
}
