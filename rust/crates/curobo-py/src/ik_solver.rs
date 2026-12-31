// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the reusable inverse-kinematics solver.
//!
//! [`NativeIkSolver`] wraps [`curobo_solver::IkSolver`] behind the reusable
//! native handle so solves release the GIL and return contiguous float32 NumPy
//! arrays. The facade passes robot geometry as a parsed robot configuration
//! JSON string and solver fields as explicit scalars, mirroring the mapping in
//! `curobo_py.inverse_kinematics.IK_CREATE_PARAM_MAP`.

use std::path::Path;

use curobo_collision::{
    Capsule, Cuboid, Cylinder, MeshObstacle, Scene, SceneCapacity, Sphere, TriangleMesh,
};
use curobo_core::{Se3, Vec3};
use curobo_cost::{
    PoseErrorFrame, ToolPoseCriteria, ToolRelativeTransformCriteria, ToolVelocityLimitCriteria,
};
use curobo_kinematics::Kinematics;
use curobo_model::{ConfigError, KinematicsModel, ModelError, RobotCfg, UrdfModel};
use curobo_solver::{IkError, IkResult, IkSolver, IkSolverCfg, SeedInput};
use curobo_types::{GoalToolPose, JointState, Tensor};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{PyArray, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyFileNotFoundError, PyNotImplementedError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error::{pose_to_se3, require_finite, value_error};
use crate::handle::{NativeHandle, destroy_on_del};

type PyArrayObject = Py<PyAny>;
type LinkInertialPayload = (String, Option<f32>, Option<Vec<f32>>, Option<Vec<f32>>);
type LinkInertialView = (f32, Vec<f32>, Vec<f32>);

fn model_error(context: &str, error: ModelError) -> PyErr {
    match error {
        ModelError::Config(ConfigError::Io { path, message }) => PyFileNotFoundError::new_err(
            format!("curobo_py: {context}: failed to read {path}: {message}"),
        ),
        other => value_error(context, other),
    }
}

fn build_model(config_json: &str) -> Result<KinematicsModel, ModelError> {
    let cfg = RobotCfg::parse(config_json, "<curobo_py.inverse_kinematics>")?;
    let urdf_path = cfg
        .kinematics
        .urdf_path
        .as_deref()
        .ok_or(ModelError::MissingUrdfPath)?;
    let urdf = UrdfModel::from_file(Path::new(urdf_path))?;
    KinematicsModel::from_config(&cfg.kinematics, &urdf)
}

fn ik_error(context: &str, error: IkError) -> PyErr {
    value_error(context, error)
}

fn f32_array_dyn(py: Python<'_>, shape: &[usize], values: Vec<f32>) -> PyResult<PyArrayObject> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(|error| value_error("inverse_kinematics output", error))?;
    Ok(PyArray::from_owned_array(py, array).into_any().unbind())
}

fn bool_array_dyn(py: Python<'_>, shape: &[usize], values: Vec<bool>) -> PyResult<PyArrayObject> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(|error| value_error("inverse_kinematics output", error))?;
    Ok(PyArray::from_owned_array(py, array).into_any().unbind())
}

fn i32_array_dyn(py: Python<'_>, shape: &[usize], values: Vec<i32>) -> PyResult<PyArrayObject> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(|error| value_error("inverse_kinematics output", error))?;
    Ok(PyArray::from_owned_array(py, array).into_any().unbind())
}

fn i64_array_dyn(py: Python<'_>, shape: &[usize], values: Vec<i64>) -> PyResult<PyArrayObject> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(|error| value_error("inverse_kinematics output", error))?;
    Ok(PyArray::from_owned_array(py, array).into_any().unbind())
}

fn goal_from_arrays(
    tool_frames: Vec<String>,
    position: PyReadonlyArrayDyn<'_, f32>,
    quaternion: PyReadonlyArrayDyn<'_, f32>,
) -> PyResult<GoalToolPose> {
    let position_view = position.as_array();
    let quaternion_view = quaternion.as_array();
    let position_shape = position_view.shape().to_vec();
    let quaternion_shape = quaternion_view.shape().to_vec();
    let position_values: Vec<f32> = position_view.iter().copied().collect();
    let quaternion_values: Vec<f32> = quaternion_view.iter().copied().collect();
    require_finite("goal_tool_poses.position", &position_values)?;
    require_finite("goal_tool_poses.quaternion", &quaternion_values)?;
    let position_tensor = Tensor::new(&position_shape, position_values)
        .map_err(|error| value_error("goal_tool_poses.position", error))?;
    let quaternion_tensor = Tensor::new(&quaternion_shape, quaternion_values)
        .map_err(|error| value_error("goal_tool_poses.quaternion", error))?;
    GoalToolPose::new(tool_frames, position_tensor, quaternion_tensor)
        .map_err(|error| value_error("goal_tool_poses", error))
}

fn current_state_from_parts(
    position: Option<PyReadonlyArrayDyn<'_, f32>>,
    joint_names: Option<Vec<String>>,
) -> PyResult<Option<JointState>> {
    let Some(position) = position else {
        return Ok(None);
    };
    let view = position.as_array();
    let shape = view.shape().to_vec();
    let values: Vec<f32> = view.iter().copied().collect();
    require_finite("current_state.position", &values)?;
    let tensor = Tensor::new(&shape, values)
        .map_err(|error| value_error("current_state.position", error))?;
    let state = JointState::from_position(tensor, joint_names)
        .map_err(|error| value_error("current_state", error))?;
    Ok(Some(state))
}

fn seed_input_from_array(array: PyReadonlyArrayDyn<'_, f32>) -> PyResult<SeedInput> {
    let view = array.as_array();
    let shape = view.shape().to_vec();
    if shape.len() != 3 {
        return Err(value_error(
            "seed_config",
            format!(
                "expected a 3D [batch, seeds, dof] or [seeds, batch, dof] tensor, got shape {shape:?}"
            ),
        ));
    }
    let values: Vec<f32> = view.iter().copied().collect();
    require_finite("seed_config", &values)?;
    SeedInput::batch_major(values, shape[0], shape[1], shape[2])
        .map_err(|error| value_error("seed_config", error))
}

struct SolveOutput {
    success: Vec<bool>,
    feasible: Vec<bool>,
    solution: Vec<f32>,
    full_solution: Vec<f32>,
    full_shape: Vec<usize>,
    full_joint_names: Vec<String>,
    position_error: Vec<f32>,
    rotation_error: Vec<f32>,
    collision_cost: Vec<f32>,
    goalset_index: Vec<i32>,
    seed_index: Vec<i64>,
    optimized_seeds: Vec<f32>,
    seed_cost: Vec<f32>,
    batch_size: usize,
    return_seeds: usize,
    num_seeds: usize,
    num_links: usize,
    dof: usize,
    lbfgs_candidates: usize,
}

fn solve_output(solver: &IkSolver, result: IkResult) -> Result<SolveOutput, IkError> {
    let full = solver.full_joint_solution(&result)?;
    let full_shape = full.position().shape().to_vec();
    let full_joint_names = full
        .joint_names()
        .map(|names| names.to_vec())
        .unwrap_or_default();
    Ok(SolveOutput {
        success: result.success().to_vec(),
        feasible: result.feasible().to_vec(),
        solution: result.solution().data().to_vec(),
        full_solution: full.position().data().to_vec(),
        full_shape,
        full_joint_names,
        position_error: result.position_error().data().to_vec(),
        rotation_error: result.rotation_error().data().to_vec(),
        collision_cost: result.collision_cost().data().to_vec(),
        goalset_index: result.goalset_index().to_vec(),
        seed_index: result
            .seed_index()
            .iter()
            .map(|value| *value as i64)
            .collect(),
        optimized_seeds: result.optimized_seeds().data().to_vec(),
        seed_cost: result.seed_cost().data().to_vec(),
        batch_size: result.batch_size(),
        return_seeds: result.return_seeds(),
        num_seeds: result.num_seeds(),
        num_links: result.num_links(),
        dof: result.dof(),
        lbfgs_candidates: result.lbfgs_candidates(),
    })
}

fn solve_output_to_dict<'py>(py: Python<'py>, output: SolveOutput) -> PyResult<Bound<'py, PyDict>> {
    let iters = [output.batch_size, output.return_seeds];
    let scores = [output.batch_size, output.return_seeds];
    let links = [output.batch_size, output.return_seeds, output.num_links];
    let seeds = [output.batch_size, output.num_seeds, output.dof];
    let costs = [output.batch_size, output.num_seeds];
    let dictionary = PyDict::new(py);
    dictionary.set_item("success", bool_array_dyn(py, &iters, output.success)?)?;
    dictionary.set_item("feasible", bool_array_dyn(py, &iters, output.feasible)?)?;
    dictionary.set_item(
        "solution",
        f32_array_dyn(
            py,
            &[output.batch_size, output.return_seeds, output.dof],
            output.solution,
        )?,
    )?;
    dictionary.set_item(
        "full_solution",
        f32_array_dyn(py, &output.full_shape, output.full_solution)?,
    )?;
    dictionary.set_item("full_joint_names", output.full_joint_names)?;
    dictionary.set_item(
        "position_error",
        f32_array_dyn(py, &scores, output.position_error)?,
    )?;
    dictionary.set_item(
        "rotation_error",
        f32_array_dyn(py, &iters, output.rotation_error)?,
    )?;
    dictionary.set_item(
        "collision_cost",
        f32_array_dyn(py, &iters, output.collision_cost)?,
    )?;
    dictionary.set_item(
        "goalset_index",
        i32_array_dyn(py, &links, output.goalset_index)?,
    )?;
    dictionary.set_item("seed_index", i64_array_dyn(py, &iters, output.seed_index)?)?;
    dictionary.set_item(
        "optimized_seeds",
        f32_array_dyn(py, &seeds, output.optimized_seeds)?,
    )?;
    dictionary.set_item("seed_cost", f32_array_dyn(py, &costs, output.seed_cost)?)?;
    dictionary.set_item("batch_size", output.batch_size)?;
    dictionary.set_item("return_seeds", output.return_seeds)?;
    dictionary.set_item("num_seeds", output.num_seeds)?;
    dictionary.set_item("num_links", output.num_links)?;
    dictionary.set_item("dof", output.dof)?;
    dictionary.set_item("lbfgs_candidates", output.lbfgs_candidates)?;
    Ok(dictionary)
}

fn type_name(value: &Bound<'_, PyAny>) -> String {
    value.get_type().name().map_or_else(
        |_| "unknown".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

fn extract_f32_vec(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<f32>> {
    if let Ok(values) = value.extract::<Vec<f32>>() {
        return Ok(values);
    }
    if let Ok(array) = value.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        return Ok(array.as_array().iter().copied().collect());
    }
    if let Ok(list) = value.call_method0("tolist")
        && let Ok(values) = list.extract::<Vec<f32>>()
    {
        return Ok(values);
    }
    Err(value_error(
        context,
        format!("expected a numeric sequence, got {}", type_name(value)),
    ))
}

fn extract_f32_rows(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<Vec<f32>>> {
    if let Ok(rows) = value.extract::<Vec<Vec<f32>>>() {
        return Ok(rows);
    }
    let list = value.call_method0("tolist").map_err(|_| {
        value_error(
            context,
            format!("expected a 2D numeric sequence, got {}", type_name(value)),
        )
    })?;
    list.extract::<Vec<Vec<f32>>>()
        .map_err(|error| value_error(context, error))
}

fn extract_u32_rows(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<Vec<u32>>> {
    if let Ok(rows) = value.extract::<Vec<Vec<u32>>>() {
        return Ok(rows);
    }
    let list = value.call_method0("tolist").map_err(|_| {
        value_error(
            context,
            format!("expected a 2D integer sequence, got {}", type_name(value)),
        )
    })?;
    let rows = list
        .extract::<Vec<Vec<i64>>>()
        .map_err(|error| value_error(context, error))?;
    let mut converted = Vec::with_capacity(rows.len());
    for (index, row) in rows.into_iter().enumerate() {
        let mut values = Vec::with_capacity(row.len());
        for value in row {
            if !(0..=i64::from(u32::MAX)).contains(&value) {
                return Err(value_error(
                    context,
                    format!("face {index} has an out-of-range index {value}"),
                ));
            }
            values.push(value as u32);
        }
        converted.push(values);
    }
    Ok(converted)
}

fn extract_pose(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Se3> {
    let values = extract_f32_vec(value, context)?;
    if values.len() != 7 {
        return Err(value_error(
            context,
            format!(
                "expected 7 pose values [x, y, z, qw, qx, qy, qz], got {}",
                values.len()
            ),
        ));
    }
    let pose: [f32; 7] = values
        .try_into()
        .map_err(|_| value_error(context, "expected 7 pose values"))?;
    pose_to_se3(context, pose)
}

fn extract_vec3(value: &Bound<'_, PyAny>, context: &str) -> PyResult<[f32; 3]> {
    let values = extract_f32_vec(value, context)?;
    if values.len() != 3 {
        return Err(value_error(
            context,
            format!("expected 3 values, got {}", values.len()),
        ));
    }
    Ok([values[0], values[1], values[2]])
}

fn scene_from_python(value: &Bound<'_, PyAny>) -> PyResult<Scene> {
    let objects = value.getattr("objects").map_err(|_| {
        value_error(
            "update_world",
            format!(
                "expected a Scene/SceneCfg with an 'objects' sequence, got {}",
                type_name(value)
            ),
        )
    })?;
    let mut cuboids: Vec<Cuboid> = Vec::new();
    let mut spheres: Vec<Sphere> = Vec::new();
    let mut capsules: Vec<Capsule> = Vec::new();
    let mut cylinders: Vec<Cylinder> = Vec::new();
    let mut meshes: Vec<MeshObstacle> = Vec::new();
    for item in objects.try_iter()? {
        let obstacle = item?;
        let kind = obstacle
            .get_type()
            .name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "unknown".to_owned());
        let name: String = obstacle
            .getattr("name")
            .and_then(|value| value.extract())
            .map_err(|_| value_error("update_world", "obstacle requires a string name"))?;
        if name.trim().is_empty() {
            return Err(value_error(
                "update_world",
                "obstacle name must be non-empty",
            ));
        }
        let pose_any = obstacle.getattr("pose").map_err(|_| {
            value_error("update_world", format!("obstacle `{name}` requires a pose"))
        })?;
        if pose_any.is_none() {
            return Err(value_error(
                "update_world",
                format!("obstacle `{name}` requires a pose"),
            ));
        }
        let pose = extract_pose(&pose_any, "obstacle pose")?;
        match kind.as_str() {
            "Cuboid" => {
                let dims_any = obstacle.getattr("dims").map_err(|_| {
                    value_error("update_world", format!("cuboid `{name}` requires dims"))
                })?;
                let dims = extract_vec3(&dims_any, "cuboid dims")?;
                cuboids.push(
                    Cuboid::new(name, pose, dims)
                        .map_err(|error| value_error("update_world", error))?,
                );
            }
            "Sphere" => {
                let radius: f32 = obstacle
                    .getattr("radius")
                    .and_then(|value| value.extract())
                    .map_err(|_| {
                        value_error("update_world", format!("sphere `{name}` requires radius"))
                    })?;
                spheres.push(
                    Sphere::new(name, pose, radius)
                        .map_err(|error| value_error("update_world", error))?,
                );
            }
            "Capsule" => {
                let radius: f32 = obstacle
                    .getattr("radius")
                    .and_then(|value| value.extract())
                    .map_err(|_| {
                        value_error("update_world", format!("capsule `{name}` requires radius"))
                    })?;
                let base_any = obstacle.getattr("base").map_err(|_| {
                    value_error("update_world", format!("capsule `{name}` requires base"))
                })?;
                let tip_any = obstacle.getattr("tip").map_err(|_| {
                    value_error("update_world", format!("capsule `{name}` requires tip"))
                })?;
                let base = extract_vec3(&base_any, "capsule base")?;
                let tip = extract_vec3(&tip_any, "capsule tip")?;
                capsules.push(
                    Capsule::new(name, pose, base, tip, radius)
                        .map_err(|error| value_error("update_world", error))?,
                );
            }
            "Cylinder" => {
                let radius: f32 = obstacle
                    .getattr("radius")
                    .and_then(|value| value.extract())
                    .map_err(|_| {
                        value_error("update_world", format!("cylinder `{name}` requires radius"))
                    })?;
                let height: f32 = obstacle
                    .getattr("height")
                    .and_then(|value| value.extract())
                    .map_err(|_| {
                        value_error("update_world", format!("cylinder `{name}` requires height"))
                    })?;
                cylinders.push(
                    Cylinder::new(name, pose, radius, height)
                        .map_err(|error| value_error("update_world", error))?,
                );
            }
            "Mesh" => {
                let vertices_any = obstacle.getattr("vertices").ok();
                let faces_any = obstacle.getattr("faces").ok();
                let has_mesh_arrays = vertices_any.as_ref().is_some_and(|value| !value.is_none())
                    && faces_any.as_ref().is_some_and(|value| !value.is_none());
                let mesh = if has_mesh_arrays {
                    let rows = extract_f32_rows(
                        vertices_any.as_ref().expect("checked present"),
                        "mesh vertices",
                    )?;
                    let mut vertices = Vec::with_capacity(rows.len());
                    for row in rows {
                        if row.len() != 3 {
                            return Err(value_error(
                                "update_world",
                                "mesh vertices must have shape [N, 3]",
                            ));
                        }
                        vertices.push(Vec3::from_array([row[0], row[1], row[2]]).map_err(
                            |_| value_error("update_world", "mesh vertex is not finite"),
                        )?);
                    }
                    let face_rows = extract_u32_rows(
                        faces_any.as_ref().expect("checked present"),
                        "mesh faces",
                    )?;
                    let mut triangles = Vec::with_capacity(face_rows.len());
                    for row in face_rows {
                        if row.len() != 3 {
                            return Err(value_error(
                                "update_world",
                                "mesh faces must have shape [M, 3]",
                            ));
                        }
                        triangles.push([row[0], row[1], row[2]]);
                    }
                    TriangleMesh::from_triangles(vertices, triangles)
                        .map_err(|error| value_error("update_world mesh", error))?
                } else {
                    let path = obstacle
                        .getattr("file_path")
                        .ok()
                        .filter(|value| !value.is_none())
                        .and_then(|value| value.extract::<String>().ok())
                        .ok_or_else(|| {
                            value_error(
                                "update_world",
                                format!("mesh `{name}` requires vertices/faces or file_path"),
                            )
                        })?;
                    TriangleMesh::from_obj_file(&path)
                        .map_err(|error| value_error("update_world mesh", error))?
                };
                meshes.push(MeshObstacle::new(name, pose, mesh));
            }
            "VoxelGrid" => {
                return Err(PyNotImplementedError::new_err(format!(
                    "curobo_py: update_world: [RUST_BLOCKED_ALGORITHM] VoxelGrid obstacles are not \
                     supported by the stage-1 IK collision scene (obstacle `{name}`)"
                )));
            }
            other => {
                return Err(value_error(
                    "update_world",
                    format!("unsupported obstacle type `{other}`"),
                ));
            }
        }
    }
    let capacity = SceneCapacity {
        cuboid: cuboids.len(),
        mesh: meshes.len(),
        capsule: capsules.len(),
        cylinder: cylinders.len(),
        sphere: spheres.len(),
        voxel_grid: 0,
        voxels_per_grid: 0,
    };
    let mut scene = Scene::new(capacity);
    for cuboid in cuboids {
        scene
            .add_cuboid(cuboid)
            .map_err(|error| value_error("update_world", error))?;
    }
    for sphere in spheres {
        scene
            .add_sphere(sphere)
            .map_err(|error| value_error("update_world", error))?;
    }
    for capsule in capsules {
        scene
            .add_capsule(capsule)
            .map_err(|error| value_error("update_world", error))?;
    }
    for cylinder in cylinders {
        scene
            .add_cylinder(cylinder)
            .map_err(|error| value_error("update_world", error))?;
    }
    for mesh in meshes {
        scene
            .add_mesh(mesh)
            .map_err(|error| value_error("update_world", error))?;
    }
    Ok(scene)
}

fn matrix3_from_flat(row: &[f32], offset: usize, context: &str) -> PyResult<[[f32; 3]; 3]> {
    let values = row
        .get(offset..offset + 9)
        .ok_or_else(|| value_error(context, "criterion payload is truncated"))?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(value_error(
            context,
            "criterion contains a non-finite value",
        ));
    }
    Ok([
        [values[0], values[1], values[2]],
        [values[3], values[4], values[5]],
        [values[6], values[7], values[8]],
    ])
}

fn vec3_from_flat(row: &[f32], offset: usize, context: &str) -> PyResult<[f32; 3]> {
    let values = row
        .get(offset..offset + 3)
        .ok_or_else(|| value_error(context, "criterion payload is truncated"))?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(value_error(
            context,
            "criterion contains a non-finite value",
        ));
    }
    Ok([values[0], values[1], values[2]])
}

fn vec2_from_flat(row: &[f32], offset: usize, context: &str) -> PyResult<[f32; 2]> {
    let values = row
        .get(offset..offset + 2)
        .ok_or_else(|| value_error(context, "criterion payload is truncated"))?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(value_error(
            context,
            "criterion contains a non-finite value",
        ));
    }
    Ok([values[0], values[1]])
}

const TOOL_POSE_CRITERIA_PAYLOAD: usize = 55;

fn parse_tool_pose_criteria(row: &[f32], context: &str) -> PyResult<ToolPoseCriteria> {
    if row.len() != TOOL_POSE_CRITERIA_PAYLOAD {
        return Err(value_error(
            context,
            format!(
                "expected {TOOL_POSE_CRITERIA_PAYLOAD} values per criterion, got {}",
                row.len()
            ),
        ));
    }
    if row.iter().any(|value| !value.is_finite()) {
        return Err(value_error(
            context,
            "criterion contains a non-finite value",
        ));
    }
    let error_frame = if row[54] > 0.5 {
        PoseErrorFrame::Goal
    } else {
        PoseErrorFrame::World
    };
    let criteria = ToolPoseCriteria {
        terminal_position_projector: matrix3_from_flat(row, 0, context)?,
        terminal_rotation_projector: matrix3_from_flat(row, 9, context)?,
        path_position_projector: matrix3_from_flat(row, 18, context)?,
        path_rotation_projector: matrix3_from_flat(row, 27, context)?,
        terminal_position_axis_scale: vec3_from_flat(row, 36, context)?,
        terminal_rotation_axis_scale: vec3_from_flat(row, 39, context)?,
        path_position_axis_scale: vec3_from_flat(row, 42, context)?,
        path_rotation_axis_scale: vec3_from_flat(row, 45, context)?,
        terminal_tolerance: vec2_from_flat(row, 48, context)?,
        path_tolerance: vec2_from_flat(row, 50, context)?,
        enforce_terminal_tolerance: row[52] > 0.5,
        enforce_path_tolerance: row[53] > 0.5,
        error_frame,
    };
    criteria
        .validate()
        .map_err(|error| value_error(context, error))?;
    Ok(criteria)
}

const RELATIVE_CRITERIA_PAYLOAD: usize = 26;

fn parse_relative_criteria(row: &[f32], context: &str) -> PyResult<ToolRelativeTransformCriteria> {
    if row.len() != RELATIVE_CRITERIA_PAYLOAD {
        return Err(value_error(
            context,
            format!(
                "expected {RELATIVE_CRITERIA_PAYLOAD} values per criterion, got {}",
                row.len()
            ),
        ));
    }
    if row.iter().any(|value| !value.is_finite()) {
        return Err(value_error(
            context,
            "criterion contains a non-finite value",
        ));
    }
    let criteria = ToolRelativeTransformCriteria {
        position_projector: matrix3_from_flat(row, 0, context)?,
        rotation_projector: matrix3_from_flat(row, 9, context)?,
        position_axis_scale: vec3_from_flat(row, 18, context)?,
        rotation_axis_scale: vec3_from_flat(row, 21, context)?,
        tolerance: vec2_from_flat(row, 24, context)?,
    };
    criteria
        .validate()
        .map_err(|error| value_error(context, error))?;
    Ok(criteria)
}

const VELOCITY_LIMIT_PAYLOAD: usize = 26;

fn parse_velocity_limit_criteria(
    row: &[f32],
    context: &str,
) -> PyResult<ToolVelocityLimitCriteria> {
    if row.len() != VELOCITY_LIMIT_PAYLOAD {
        return Err(value_error(
            context,
            format!(
                "expected {VELOCITY_LIMIT_PAYLOAD} values per criterion, got {}",
                row.len()
            ),
        ));
    }
    if row.iter().any(|value| !value.is_finite()) {
        return Err(value_error(
            context,
            "criterion contains a non-finite value",
        ));
    }
    let criteria = ToolVelocityLimitCriteria {
        linear_projector: matrix3_from_flat(row, 0, context)?,
        angular_projector: matrix3_from_flat(row, 9, context)?,
        linear_axis_scale: vec3_from_flat(row, 18, context)?,
        angular_axis_scale: vec3_from_flat(row, 21, context)?,
        max_linear_speed: row[24],
        max_angular_speed: row[25],
    };
    criteria
        .validate()
        .map_err(|error| value_error(context, error))?;
    Ok(criteria)
}

fn option_vec_to_array(
    values: Option<Vec<f32>>,
    length: usize,
    context: &str,
) -> PyResult<Option<[f32; 3]>> {
    let Some(values) = values else {
        return Ok(None);
    };
    if values.len() != length {
        return Err(value_error(
            context,
            format!("expected {length} values, got {}", values.len()),
        ));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(value_error(context, "value contains a non-finite entry"));
    }
    let mut array = [0.0f32; 3];
    array[..length].copy_from_slice(&values);
    Ok(Some(array))
}

fn option_inertia_to_array(
    values: Option<Vec<f32>>,
    length: usize,
    context: &str,
) -> PyResult<Option<[f32; 6]>> {
    let Some(values) = values else {
        return Ok(None);
    };
    if values.len() != length {
        return Err(value_error(
            context,
            format!("expected {length} values, got {}", values.len()),
        ));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(value_error(context, "value contains a non-finite entry"));
    }
    let mut array = [0.0f32; 6];
    array[..length].copy_from_slice(&values);
    Ok(Some(array))
}

/// Native reusable inverse-kinematics solver.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct NativeIkSolver {
    handle: NativeHandle<IkSolver>,
}

impl Drop for NativeIkSolver {
    fn drop(&mut self) {
        destroy_on_del(&self.handle);
    }
}

impl NativeIkSolver {
    #[allow(clippy::too_many_arguments)]
    fn solve_impl<'py>(
        &self,
        py: Python<'py>,
        goalset: bool,
        tool_frames: Vec<String>,
        position: PyReadonlyArrayDyn<'py, f32>,
        quaternion: PyReadonlyArrayDyn<'py, f32>,
        current_position: Option<PyReadonlyArrayDyn<'py, f32>>,
        current_joint_names: Option<Vec<String>>,
        seed_config: Option<PyReadonlyArrayDyn<'py, f32>>,
        return_seeds: usize,
        run_optimizer: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        if return_seeds == 0 {
            return Err(value_error("return_seeds", "must be at least 1"));
        }
        let goal = goal_from_arrays(tool_frames, position, quaternion)?;
        let current = current_state_from_parts(current_position, current_joint_names)?;
        let seed = match seed_config {
            Some(array) => Some(seed_input_from_array(array)?),
            None => None,
        };
        let context = if goalset {
            "inverse_kinematics solve_goalset"
        } else {
            "inverse_kinematics solve_pose"
        };
        let output =
            self.handle
                .with(py, context, move |solver| -> Result<SolveOutput, IkError> {
                    let result = if goalset {
                        solver.solve_goalset_with_optimizer(
                            &goal,
                            current.as_ref(),
                            seed.as_ref(),
                            return_seeds,
                            run_optimizer,
                        )?
                    } else {
                        solver.solve_pose_with_optimizer(
                            &goal,
                            current.as_ref(),
                            seed.as_ref(),
                            return_seeds,
                            run_optimizer,
                        )?
                    };
                    solve_output(solver, result)
                })?;
        let output = output.map_err(|error| ik_error("solve_pose", error))?;
        solve_output_to_dict(py, output)
    }
}

#[pymethods]
impl NativeIkSolver {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        config_json: String,
        max_batch_size: usize,
        max_goalset: usize,
        num_seeds: usize,
        position_tolerance: f32,
        orientation_tolerance: f32,
        collision_activation_distance: f32,
        seed_position_weight: f32,
        seed_orientation_weight: f32,
        self_collision_check: bool,
        success_requires_convergence: bool,
        exit_early: bool,
        exit_early_batch_success_threshold: f32,
        position_rank_weight: f32,
        orientation_rank_weight: f32,
        cspace_rank_weight: f32,
        random_seed: u64,
        lm_iterations: usize,
        lbfgs_iterations: usize,
        scene_collision_weight: f32,
        self_collision_weight: f32,
    ) -> PyResult<Self> {
        let model =
            build_model(&config_json).map_err(|error| model_error("InverseKinematics", error))?;
        let cfg = IkSolverCfg {
            max_batch_size,
            max_goalset,
            num_seeds,
            position_tolerance,
            orientation_tolerance,
            pose_weight: [10_000.0, 500.0],
            seed_pose_weight: [seed_position_weight, seed_orientation_weight],
            joint_limit_weight: 1.0,
            joint_limit_margin: 0.001,
            position_rank_weight,
            orientation_rank_weight,
            cspace_rank_weight,
            scene_collision_weight,
            self_collision_weight,
            collision_activation_distance,
            self_collision_check,
            exit_early,
            exit_early_batch_success_threshold,
            success_requires_convergence,
            lm_iterations,
            lbfgs_iterations,
            random_seed,
        };
        let solver = IkSolver::new(Kinematics::new(model), cfg)
            .map_err(|error| ik_error("InverseKinematics", error))?;
        Ok(Self {
            handle: NativeHandle::new(solver),
        })
    }

    #[getter]
    fn joint_names(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.handle
            .with(py, "inverse_kinematics joint_names", |solver| {
                solver.joint_names().to_vec()
            })
    }

    #[getter]
    fn tool_frames(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.handle
            .with(py, "inverse_kinematics tool_frames", |solver| {
                solver.tool_frames().to_vec()
            })
    }

    #[getter]
    fn dof(&self, py: Python<'_>) -> PyResult<usize> {
        self.handle.with(py, "inverse_kinematics dof", |solver| {
            solver.kinematics().dof()
        })
    }

    #[getter]
    fn problem_batch_size(&self, py: Python<'_>) -> PyResult<usize> {
        self.handle
            .with(py, "inverse_kinematics problem_batch_size", |solver| {
                solver.problem_batch_size()
            })
    }

    #[getter]
    fn joint_position_tracking(&self, py: Python<'_>) -> PyResult<bool> {
        self.handle
            .with(py, "inverse_kinematics joint_position_tracking", |solver| {
                solver.joint_position_tracking()
            })
    }

    #[pyo3(signature = (tool_frames, position, quaternion, current_position=None, current_joint_names=None, seed_config=None, return_seeds=1, run_optimizer=true))]
    #[allow(clippy::too_many_arguments)]
    fn solve_pose<'py>(
        &self,
        py: Python<'py>,
        tool_frames: Vec<String>,
        position: PyReadonlyArrayDyn<'py, f32>,
        quaternion: PyReadonlyArrayDyn<'py, f32>,
        current_position: Option<PyReadonlyArrayDyn<'py, f32>>,
        current_joint_names: Option<Vec<String>>,
        seed_config: Option<PyReadonlyArrayDyn<'py, f32>>,
        return_seeds: usize,
        run_optimizer: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.solve_impl(
            py,
            false,
            tool_frames,
            position,
            quaternion,
            current_position,
            current_joint_names,
            seed_config,
            return_seeds,
            run_optimizer,
        )
    }

    #[pyo3(signature = (tool_frames, position, quaternion, current_position=None, current_joint_names=None, seed_config=None, return_seeds=1, run_optimizer=true))]
    #[allow(clippy::too_many_arguments)]
    fn solve_goalset<'py>(
        &self,
        py: Python<'py>,
        tool_frames: Vec<String>,
        position: PyReadonlyArrayDyn<'py, f32>,
        quaternion: PyReadonlyArrayDyn<'py, f32>,
        current_position: Option<PyReadonlyArrayDyn<'py, f32>>,
        current_joint_names: Option<Vec<String>>,
        seed_config: Option<PyReadonlyArrayDyn<'py, f32>>,
        return_seeds: usize,
        run_optimizer: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.solve_impl(
            py,
            true,
            tool_frames,
            position,
            quaternion,
            current_position,
            current_joint_names,
            seed_config,
            return_seeds,
            run_optimizer,
        )
    }

    fn get_unique_solution(
        &self,
        py: Python<'_>,
        roundoff_decimals: i32,
    ) -> PyResult<PyArrayObject> {
        let outcome = self.handle.with(
            py,
            "inverse_kinematics get_unique_solution",
            move |solver| solver.get_unique_solution(roundoff_decimals),
        )?;
        let tensor = outcome.map_err(|error| ik_error("get_unique_solution", error))?;
        f32_array_dyn(py, tensor.shape(), tensor.data().to_vec())
    }

    #[pyo3(signature = (num_samples, rejection_ratio=10))]
    fn sample_configs(
        &self,
        py: Python<'_>,
        num_samples: usize,
        rejection_ratio: usize,
    ) -> PyResult<PyArrayObject> {
        let outcome = self
            .handle
            .with(py, "inverse_kinematics sample_configs", move |solver| {
                solver.sample_configs(num_samples, rejection_ratio)
            })?;
        let tensor = outcome.map_err(|error| ik_error("sample_configs", error))?;
        f32_array_dyn(py, tensor.shape(), tensor.data().to_vec())
    }

    fn update_world(&self, py: Python<'_>, scene: &Bound<'_, PyAny>) -> PyResult<()> {
        let scene = scene_from_python(scene)?;
        self.handle
            .with(py, "inverse_kinematics update_world", move |solver| {
                solver.update_world(scene);
            })
    }

    #[pyo3(signature = (link_name, mass=None, com=None, inertia=None))]
    fn update_link_inertial(
        &self,
        py: Python<'_>,
        link_name: String,
        mass: Option<f32>,
        com: Option<Vec<f32>>,
        inertia: Option<Vec<f32>>,
    ) -> PyResult<()> {
        let com = option_vec_to_array(com, 3, "update_link_inertial.com")?;
        let inertia = option_inertia_to_array(inertia, 6, "update_link_inertial.inertia")?;
        let outcome = self.handle.with(
            py,
            "inverse_kinematics update_link_inertial",
            move |solver| solver.update_link_inertial(&link_name, mass, com, inertia),
        )?;
        outcome.map_err(|error| ik_error("update_link_inertial", error))
    }

    fn update_links_inertial(
        &self,
        py: Python<'_>,
        updates: Vec<LinkInertialPayload>,
    ) -> PyResult<()> {
        let mut parsed = Vec::with_capacity(updates.len());
        for (link, mass, com, inertia) in updates {
            let com = option_vec_to_array(com, 3, "update_links_inertial.com")?;
            let inertia = option_inertia_to_array(inertia, 6, "update_links_inertial.inertia")?;
            parsed.push((link, mass, com, inertia));
        }
        let outcome = self.handle.with(
            py,
            "inverse_kinematics update_links_inertial",
            move |solver| solver.update_links_inertial(&parsed),
        )?;
        outcome.map_err(|error| ik_error("update_links_inertial", error))
    }

    fn link_inertial(
        &self,
        py: Python<'_>,
        link_name: String,
    ) -> PyResult<Option<LinkInertialView>> {
        self.handle
            .with(py, "inverse_kinematics link_inertial", move |solver| {
                solver.link_inertial(&link_name).map(|inertial| {
                    (
                        inertial.mass,
                        inertial.center_of_mass.to_array().to_vec(),
                        inertial.inertia.to_vec(),
                    )
                })
            })
    }

    fn update_tool_pose_criteria(
        &self,
        py: Python<'_>,
        frames: Vec<String>,
        payloads: Vec<Vec<f32>>,
    ) -> PyResult<()> {
        if frames.len() != payloads.len() {
            return Err(value_error(
                "update_tool_pose_criteria",
                "frame and criterion counts do not match",
            ));
        }
        let mut parsed = Vec::with_capacity(frames.len());
        for (frame, payload) in frames.into_iter().zip(payloads) {
            let criteria = parse_tool_pose_criteria(&payload, "update_tool_pose_criteria")?;
            parsed.push((frame, criteria));
        }
        let outcome = self.handle.with(
            py,
            "inverse_kinematics update_tool_pose_criteria",
            move |solver| solver.update_tool_pose_criteria(&parsed),
        )?;
        outcome.map_err(|error| ik_error("update_tool_pose_criteria", error))
    }

    fn update_tool_relative_transform_criteria(
        &self,
        py: Python<'_>,
        frames: Vec<String>,
        payloads: Vec<Vec<f32>>,
    ) -> PyResult<()> {
        if frames.len() != payloads.len() {
            return Err(value_error(
                "update_tool_relative_transform_criteria",
                "frame and criterion counts do not match",
            ));
        }
        let mut parsed = Vec::with_capacity(frames.len());
        for (frame, payload) in frames.into_iter().zip(payloads) {
            let criteria =
                parse_relative_criteria(&payload, "update_tool_relative_transform_criteria")?;
            parsed.push((frame, criteria));
        }
        let outcome = self.handle.with(
            py,
            "inverse_kinematics update_tool_relative_transform_criteria",
            move |solver| solver.update_tool_relative_transform_criteria(&parsed),
        )?;
        outcome.map_err(|error| ik_error("update_tool_relative_transform_criteria", error))
    }

    fn update_tool_velocity_limit_criteria(
        &self,
        py: Python<'_>,
        frames: Vec<String>,
        payloads: Vec<Vec<f32>>,
    ) -> PyResult<()> {
        if frames.len() != payloads.len() {
            return Err(value_error(
                "update_tool_velocity_limit_criteria",
                "frame and criterion counts do not match",
            ));
        }
        let mut parsed = Vec::with_capacity(frames.len());
        for (frame, payload) in frames.into_iter().zip(payloads) {
            let criteria =
                parse_velocity_limit_criteria(&payload, "update_tool_velocity_limit_criteria")?;
            parsed.push((frame, criteria));
        }
        let outcome = self.handle.with(
            py,
            "inverse_kinematics update_tool_velocity_limit_criteria",
            move |solver| solver.update_tool_velocity_limit_criteria(&parsed),
        )?;
        outcome.map_err(|error| ik_error("update_tool_velocity_limit_criteria", error))
    }

    fn relative_criteria_enabled(&self, py: Python<'_>, frame: String) -> PyResult<Option<bool>> {
        self.handle.with(
            py,
            "inverse_kinematics relative_criteria_enabled",
            move |solver| {
                solver
                    .relative_criteria(&frame)
                    .map(|criteria| criteria.enabled())
            },
        )
    }

    fn velocity_limit_max_speeds(
        &self,
        py: Python<'_>,
        frame: String,
    ) -> PyResult<Option<(f32, f32)>> {
        self.handle.with(
            py,
            "inverse_kinematics velocity_limit_max_speeds",
            move |solver| {
                solver
                    .velocity_limit_criteria(&frame)
                    .map(|criteria| (criteria.max_linear_speed, criteria.max_angular_speed))
            },
        )
    }

    #[pyo3(signature = (tool_frames=None))]
    fn enable_tool_pose_tracking(
        &self,
        py: Python<'_>,
        tool_frames: Option<Vec<String>>,
    ) -> PyResult<()> {
        let outcome = self.handle.with(
            py,
            "inverse_kinematics enable_tool_pose_tracking",
            move |solver| solver.set_tool_pose_tracking(tool_frames.as_deref(), true),
        )?;
        outcome.map_err(|error| ik_error("enable_tool_pose_tracking", error))
    }

    #[pyo3(signature = (tool_frames=None))]
    fn disable_tool_pose_tracking(
        &self,
        py: Python<'_>,
        tool_frames: Option<Vec<String>>,
    ) -> PyResult<()> {
        let outcome = self.handle.with(
            py,
            "inverse_kinematics disable_tool_pose_tracking",
            move |solver| solver.set_tool_pose_tracking(tool_frames.as_deref(), false),
        )?;
        outcome.map_err(|error| ik_error("disable_tool_pose_tracking", error))
    }

    fn enable_joint_position_tracking(&self, py: Python<'_>) -> PyResult<()> {
        self.handle.with(
            py,
            "inverse_kinematics enable_joint_position_tracking",
            |solver| solver.enable_joint_position_tracking(),
        )
    }

    fn disable_joint_position_tracking(&self, py: Python<'_>) -> PyResult<()> {
        self.handle.with(
            py,
            "inverse_kinematics disable_joint_position_tracking",
            |solver| solver.disable_joint_position_tracking(),
        )
    }

    fn reset_shape(&self, py: Python<'_>) -> PyResult<()> {
        self.handle
            .with(py, "inverse_kinematics reset_shape", |solver| {
                solver.reset_shape();
            })
    }

    fn reset_cuda_graph(&self, py: Python<'_>) -> PyResult<()> {
        self.handle
            .with(py, "inverse_kinematics reset_cuda_graph", |solver| {
                solver.reset_cuda_graph();
            })
    }

    fn reset_seed(&self, py: Python<'_>) -> PyResult<()> {
        self.handle
            .with(py, "inverse_kinematics reset_seed", |solver| {
                solver.reset_seed();
            })
    }

    fn destroy(&self, py: Python<'_>) {
        let _ = self.handle.destroy_detached(py);
    }

    #[pyo3(signature = (batch_size, num_seeds, seed_config=None))]
    fn prepare_action_seeds(
        &self,
        py: Python<'_>,
        batch_size: usize,
        num_seeds: usize,
        seed_config: Option<PyReadonlyArrayDyn<'_, f32>>,
    ) -> PyResult<PyArrayObject> {
        if batch_size == 0 || num_seeds == 0 {
            return Err(value_error(
                "prepare_action_seeds",
                "batch_size and num_seeds must be at least 1",
            ));
        }
        let seed = match seed_config {
            Some(array) => Some(seed_input_from_array(array)?),
            None => None,
        };
        let outcome = self.handle.with(
            py,
            "inverse_kinematics prepare_action_seeds",
            move |solver| solver.prepare_action_seeds(batch_size, num_seeds, seed.as_ref()),
        )?;
        let tensor = outcome.map_err(|error| ik_error("prepare_action_seeds", error))?;
        f32_array_dyn(py, tensor.shape(), tensor.data().to_vec())
    }
}

#[allow(dead_code)]
fn assert_native_ik_solver_send() {
    fn assert_send<T: Send>() {}
    assert_send::<NativeIkSolver>();
}
