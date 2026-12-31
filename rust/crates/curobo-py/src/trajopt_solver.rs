// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the reusable trajectory optimizer.
//!
//! [`NativeTrajOptSolver`] wraps [`curobo_solver::TrajOptSolver`] behind the
//! reusable native handle so solves release the GIL and return contiguous
//! float32 NumPy arrays. Robot geometry arrives as a parsed robot configuration
//! JSON string and solver fields as explicit scalars, mirroring the mapping in
//! `curobo_py.trajectory_optimizer` without importing torch or running CUDA
//! kernels.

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
use curobo_solver::{TrajOptConfig, TrajOptError, TrajOptResult, TrajOptSolver};
use curobo_types::{GoalToolPose, JointState, Pose, Tensor};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{PyArray, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyFileNotFoundError, PyNotImplementedError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error::{pose_to_se3, require_finite, trajopt_error, value_error};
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
    let cfg = RobotCfg::parse(config_json, "<curobo_py.trajectory_optimizer>")?;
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
        .map_err(|error| value_error("trajectory_optimizer output", error))?;
    Ok(PyArray::from_owned_array(py, array).into_any().unbind())
}

fn tensor_array(py: Python<'_>, tensor: &Tensor) -> PyResult<PyArrayObject> {
    f32_array_dyn(py, tensor.shape(), tensor.data().to_vec())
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
                     supported by the stage-1 TrajOpt collision scene (obstacle `{name}`)"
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

fn joint_state_from_parts(
    position: PyReadonlyArrayDyn<'_, f32>,
    names: Option<Vec<String>>,
    context: &str,
) -> PyResult<JointState> {
    let view = position.as_array();
    let shape = view.shape().to_vec();
    let values: Vec<f32> = view.iter().copied().collect();
    if values.is_empty() {
        return Err(value_error(context, "joint state is empty"));
    }
    require_finite(context, &values)?;
    let tensor = Tensor::new(&shape, values).map_err(|error| value_error(context, error))?;
    JointState::from_position(tensor, names).map_err(|error| value_error(context, error))
}

fn pose_from_arrays(
    position: PyReadonlyArrayDyn<'_, f32>,
    quaternion: PyReadonlyArrayDyn<'_, f32>,
    context: &str,
) -> PyResult<Pose> {
    let position_values: Vec<f32> = position.as_array().iter().copied().collect();
    let quaternion_values: Vec<f32> = quaternion.as_array().iter().copied().collect();
    if position_values.len() != 3 {
        return Err(value_error(
            context,
            format!("expected 3 position values, got {}", position_values.len()),
        ));
    }
    if quaternion_values.len() != 4 {
        return Err(value_error(
            context,
            format!(
                "expected 4 quaternion values, got {}",
                quaternion_values.len()
            ),
        ));
    }
    require_finite(context, &position_values)?;
    require_finite(context, &quaternion_values)?;
    let position_tensor =
        Tensor::new(&[1, 3], position_values).map_err(|error| value_error(context, error))?;
    let quaternion_tensor =
        Tensor::new(&[1, 4], quaternion_values).map_err(|error| value_error(context, error))?;
    Pose::new(position_tensor, quaternion_tensor).map_err(|error| value_error(context, error))
}

struct SolveOutput {
    success: bool,
    cost: f32,
    duration: f32,
    iterations: usize,
    knot_dt: f32,
    controls: Option<Tensor>,
    dense: Option<JointState>,
    valid_steps: usize,
    total_steps: usize,
    reason: Option<String>,
    joint_names: Vec<String>,
    problem_batch_size: usize,
}

fn output_from_result(
    solver: &TrajOptSolver,
    result: TrajOptResult,
) -> Result<SolveOutput, TrajOptError> {
    let success = result.is_success();
    let controls = result.control_points().cloned();
    let dense = if success {
        Some(solver.get_interpolated_trajectory(&result, solver.cfg().max_dt)?)
    } else {
        None
    };
    Ok(SolveOutput {
        success,
        cost: result.cost(),
        duration: result.duration(),
        iterations: result.iterations(),
        knot_dt: result.knot_dt(),
        controls,
        dense,
        valid_steps: result.valid_steps(),
        total_steps: result.total_steps(),
        reason: result.reason().map(ToOwned::to_owned),
        joint_names: result.joint_names().to_vec(),
        problem_batch_size: solver.problem_batch_size(),
    })
}

fn set_dense_field(
    dictionary: &Bound<'_, PyDict>,
    py: Python<'_>,
    name: &str,
    dense: Option<&JointState>,
) -> PyResult<()> {
    let tensor = dense.and_then(|state| match name {
        "position" => Some(state.position()),
        "velocity" => state.velocity(),
        "acceleration" => state.acceleration(),
        "jerk" => state.jerk(),
        _ => None,
    });
    match tensor {
        Some(tensor) => {
            dictionary.set_item(format!("{name}_shape"), tensor.shape().to_vec())?;
            dictionary.set_item(name, tensor_array(py, tensor)?)?;
        }
        None => {
            dictionary.set_item(format!("{name}_shape"), py.None().into_bound(py))?;
            dictionary.set_item(name, py.None().into_bound(py))?;
        }
    }
    Ok(())
}

fn output_to_dict<'py>(py: Python<'py>, output: SolveOutput) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    dictionary.set_item("success", output.success)?;
    dictionary.set_item("cost", output.cost)?;
    dictionary.set_item("duration", output.duration)?;
    dictionary.set_item("iterations", output.iterations)?;
    dictionary.set_item("knot_dt", output.knot_dt)?;
    dictionary.set_item("valid_steps", output.valid_steps)?;
    dictionary.set_item("total_steps", output.total_steps)?;
    dictionary.set_item("reason", output.reason)?;
    dictionary.set_item("joint_names", output.joint_names)?;
    dictionary.set_item("problem_batch_size", output.problem_batch_size)?;
    match &output.controls {
        Some(controls) => {
            dictionary.set_item("solution_shape", controls.shape().to_vec())?;
            dictionary.set_item("solution", tensor_array(py, controls)?)?;
        }
        None => {
            dictionary.set_item("solution_shape", py.None().into_bound(py))?;
            dictionary.set_item("solution", py.None().into_bound(py))?;
        }
    }
    for name in ["position", "velocity", "acceleration", "jerk"] {
        set_dense_field(&dictionary, py, name, output.dense.as_ref())?;
    }
    let dt = output
        .dense
        .as_ref()
        .and_then(|state| state.dt())
        .and_then(|tensor| tensor.data().first().copied())
        .unwrap_or(0.0);
    dictionary.set_item("dt", dt)?;
    Ok(dictionary)
}

struct SeedOutput {
    cost: f32,
    pose_cost: f32,
    cspace_cost: f32,
    collision_cost: f32,
    position_error: f32,
    rotation_error: f32,
    duration: f32,
}

fn seed_output_to_dict<'py>(py: Python<'py>, output: SeedOutput) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    dictionary.set_item("cost", output.cost)?;
    dictionary.set_item("pose_cost", output.pose_cost)?;
    dictionary.set_item("cspace_cost", output.cspace_cost)?;
    dictionary.set_item("collision_cost", output.collision_cost)?;
    dictionary.set_item("position_error", output.position_error)?;
    dictionary.set_item("rotation_error", output.rotation_error)?;
    dictionary.set_item("duration", output.duration)?;
    Ok(dictionary)
}

fn dense_to_dict<'py>(py: Python<'py>, dense: &JointState) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    for name in ["position", "velocity", "acceleration", "jerk"] {
        set_dense_field(&dictionary, py, name, Some(dense))?;
    }
    let dt = dense
        .dt()
        .and_then(|tensor| tensor.data().first().copied())
        .unwrap_or(0.0);
    dictionary.set_item("dt", dt)?;
    dictionary.set_item(
        "joint_names",
        dense
            .joint_names()
            .map(<[String]>::to_vec)
            .unwrap_or_default(),
    )?;
    Ok(dictionary)
}

/// Native reusable trajectory optimizer.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct NativeTrajOptSolver {
    handle: NativeHandle<TrajOptSolver>,
}

impl Drop for NativeTrajOptSolver {
    fn drop(&mut self) {
        destroy_on_del(&self.handle);
    }
}

#[pymethods]
impl NativeTrajOptSolver {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        config_json: String,
        trajectory_steps: usize,
        knot_dt: f32,
        max_dt: f32,
        initial_max_iters: usize,
        finetune_max_iters: usize,
        outer_iterations: usize,
        collision_margin: f32,
        scene_cuboid: i64,
        scene_mesh: i64,
        scene_capsule: i64,
        scene_cylinder: i64,
        scene_sphere: i64,
        scene_voxel_grid: i64,
        scene_voxels_per_grid: i64,
    ) -> PyResult<Self> {
        let model =
            build_model(&config_json).map_err(|error| model_error("TrajectoryOptimizer", error))?;
        let scene_capacity = crate::scene::scene_capacity_from_counts(
            [
                scene_cuboid,
                scene_mesh,
                scene_capsule,
                scene_cylinder,
                scene_sphere,
                scene_voxel_grid,
                scene_voxels_per_grid,
            ],
            curobo_solver::DEFAULT_SCENE_CAPACITY,
        )
        .map_err(|error| value_error("scene_capacity", error))?;
        let cfg = TrajOptConfig {
            initial_max_iters,
            finetune_max_iters,
            outer_iterations,
            trajectory_steps,
            knot_dt,
            max_dt,
            collision_margin,
            scene_capacity,
            ..TrajOptConfig::default()
        };
        let solver = TrajOptSolver::new(Kinematics::new(model), cfg)
            .map_err(|error| trajopt_error("TrajectoryOptimizer", error))?;
        Ok(Self {
            handle: NativeHandle::new(solver),
        })
    }

    #[getter]
    fn joint_names(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.handle
            .with(py, "trajectory_optimizer joint_names", |solver| {
                solver.joint_names().to_vec()
            })
    }

    #[getter]
    fn tool_frames(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.handle
            .with(py, "trajectory_optimizer tool_frames", |solver| {
                solver.kinematics().tool_frames().to_vec()
            })
    }

    #[getter]
    fn dof(&self, py: Python<'_>) -> PyResult<usize> {
        self.handle.with(py, "trajectory_optimizer dof", |solver| {
            solver.kinematics().dof()
        })
    }

    #[getter]
    fn problem_batch_size(&self, py: Python<'_>) -> PyResult<usize> {
        self.handle
            .with(py, "trajectory_optimizer problem_batch_size", |solver| {
                solver.problem_batch_size()
            })
    }

    #[getter]
    fn joint_position_tracking(&self, py: Python<'_>) -> PyResult<bool> {
        self.handle.with(
            py,
            "trajectory_optimizer joint_position_tracking",
            |solver| solver.joint_position_tracking(),
        )
    }

    #[pyo3(signature = (goal_position, current_position, goal_names=None, current_names=None))]
    fn solve_cspace<'py>(
        &self,
        py: Python<'py>,
        goal_position: PyReadonlyArrayDyn<'py, f32>,
        current_position: PyReadonlyArrayDyn<'py, f32>,
        goal_names: Option<Vec<String>>,
        current_names: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let goal = joint_state_from_parts(
            goal_position,
            goal_names,
            "trajectory_optimizer solve_cspace.goal_state",
        )?;
        let current = joint_state_from_parts(
            current_position,
            current_names,
            "trajectory_optimizer solve_cspace.current_state",
        )?;
        let outcome = self.handle.with(
            py,
            "trajectory_optimizer solve_cspace",
            move |solver| -> Result<SolveOutput, TrajOptError> {
                let result = solver.solve_cspace(&current, &goal)?;
                output_from_result(solver, result)
            },
        )?;
        let output =
            outcome.map_err(|error| trajopt_error("trajectory_optimizer solve_cspace", error))?;
        output_to_dict(py, output)
    }

    #[pyo3(signature = (tool_frames, position, quaternion, current_position, current_names=None))]
    fn solve_pose<'py>(
        &self,
        py: Python<'py>,
        tool_frames: Vec<String>,
        position: PyReadonlyArrayDyn<'py, f32>,
        quaternion: PyReadonlyArrayDyn<'py, f32>,
        current_position: PyReadonlyArrayDyn<'py, f32>,
        current_names: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let goal = goal_from_arrays(tool_frames, position, quaternion)?;
        let current = joint_state_from_parts(
            current_position,
            current_names,
            "trajectory_optimizer solve_pose.current_state",
        )?;
        let outcome = self.handle.with(
            py,
            "trajectory_optimizer solve_pose",
            move |solver| -> Result<SolveOutput, TrajOptError> {
                let result = solver.solve_pose(&current, &goal)?;
                output_from_result(solver, result)
            },
        )?;
        let output =
            outcome.map_err(|error| trajopt_error("trajectory_optimizer solve_pose", error))?;
        output_to_dict(py, output)
    }

    #[pyo3(signature = (position, quaternion, current_position, seed_position, current_names=None, seed_names=None))]
    #[allow(clippy::too_many_arguments)]
    fn evaluate_pose_seed<'py>(
        &self,
        py: Python<'py>,
        position: PyReadonlyArrayDyn<'py, f32>,
        quaternion: PyReadonlyArrayDyn<'py, f32>,
        current_position: PyReadonlyArrayDyn<'py, f32>,
        seed_position: PyReadonlyArrayDyn<'py, f32>,
        current_names: Option<Vec<String>>,
        seed_names: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let goal_pose = pose_from_arrays(
            position,
            quaternion,
            "trajectory_optimizer evaluate_pose_seed.goal",
        )?;
        let current = joint_state_from_parts(
            current_position,
            current_names,
            "trajectory_optimizer evaluate_pose_seed.current_state",
        )?;
        let seed = joint_state_from_parts(
            seed_position,
            seed_names,
            "trajectory_optimizer evaluate_pose_seed.seed_traj",
        )?;
        let outcome = self.handle.with(
            py,
            "trajectory_optimizer evaluate_pose_seed",
            move |solver| -> Result<SeedOutput, TrajOptError> {
                let evaluation = solver.evaluate_pose_seed(&current, &goal_pose, &seed)?;
                Ok(SeedOutput {
                    cost: evaluation.cost,
                    pose_cost: evaluation.pose_cost,
                    cspace_cost: evaluation.cspace_cost,
                    collision_cost: evaluation.collision_cost,
                    position_error: evaluation.position_error,
                    rotation_error: evaluation.rotation_error,
                    duration: evaluation.duration,
                })
            },
        )?;
        let output = outcome
            .map_err(|error| trajopt_error("trajectory_optimizer evaluate_pose_seed", error))?;
        seed_output_to_dict(py, output)
    }

    #[pyo3(signature = (goal_position, current_position, seed_position, goal_names=None, current_names=None, seed_names=None))]
    #[allow(clippy::too_many_arguments)]
    fn evaluate_cspace_seed<'py>(
        &self,
        py: Python<'py>,
        goal_position: PyReadonlyArrayDyn<'py, f32>,
        current_position: PyReadonlyArrayDyn<'py, f32>,
        seed_position: PyReadonlyArrayDyn<'py, f32>,
        goal_names: Option<Vec<String>>,
        current_names: Option<Vec<String>>,
        seed_names: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let goal = joint_state_from_parts(
            goal_position,
            goal_names,
            "trajectory_optimizer evaluate_cspace_seed.goal_state",
        )?;
        let current = joint_state_from_parts(
            current_position,
            current_names,
            "trajectory_optimizer evaluate_cspace_seed.current_state",
        )?;
        let seed = joint_state_from_parts(
            seed_position,
            seed_names,
            "trajectory_optimizer evaluate_cspace_seed.seed_traj",
        )?;
        let outcome = self.handle.with(
            py,
            "trajectory_optimizer evaluate_cspace_seed",
            move |solver| -> Result<SeedOutput, TrajOptError> {
                let evaluation = solver.evaluate_cspace_seed(&current, &goal, &seed)?;
                Ok(SeedOutput {
                    cost: evaluation.cost,
                    pose_cost: evaluation.pose_cost,
                    cspace_cost: evaluation.cspace_cost,
                    collision_cost: evaluation.collision_cost,
                    position_error: evaluation.position_error,
                    rotation_error: evaluation.rotation_error,
                    duration: evaluation.duration,
                })
            },
        )?;
        let output = outcome
            .map_err(|error| trajopt_error("trajectory_optimizer evaluate_cspace_seed", error))?;
        seed_output_to_dict(py, output)
    }

    fn update_world(&self, py: Python<'_>, scene: &Bound<'_, PyAny>) -> PyResult<()> {
        let scene = scene_from_python(scene)?;
        let outcome = self
            .handle
            .with(py, "trajectory_optimizer update_world", move |solver| {
                solver.update_world(scene)
            })?;
        outcome.map_err(|error| trajopt_error("trajectory_optimizer update_world", error))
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
            "trajectory_optimizer update_link_inertial",
            move |solver| solver.update_link_inertial(&link_name, mass, com, inertia),
        )?;
        outcome.map_err(|error| trajopt_error("trajectory_optimizer update_link_inertial", error))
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
            "trajectory_optimizer update_links_inertial",
            move |solver| solver.update_links_inertial(&parsed),
        )?;
        outcome.map_err(|error| trajopt_error("trajectory_optimizer update_links_inertial", error))
    }

    fn link_inertial(
        &self,
        py: Python<'_>,
        link_name: String,
    ) -> PyResult<Option<LinkInertialView>> {
        self.handle
            .with(py, "trajectory_optimizer link_inertial", move |solver| {
                solver.ik().link_inertial(&link_name).map(|inertial| {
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
            "trajectory_optimizer update_tool_pose_criteria",
            move |solver| solver.update_tool_pose_criteria(&parsed),
        )?;
        outcome
            .map_err(|error| trajopt_error("trajectory_optimizer update_tool_pose_criteria", error))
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
            "trajectory_optimizer update_tool_relative_transform_criteria",
            move |solver| solver.update_tool_relative_transform_criteria(&parsed),
        )?;
        outcome.map_err(|error| {
            trajopt_error(
                "trajectory_optimizer update_tool_relative_transform_criteria",
                error,
            )
        })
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
            "trajectory_optimizer update_tool_velocity_limit_criteria",
            move |solver| solver.update_tool_velocity_limit_criteria(&parsed),
        )?;
        outcome.map_err(|error| {
            trajopt_error(
                "trajectory_optimizer update_tool_velocity_limit_criteria",
                error,
            )
        })
    }

    fn relative_criteria_enabled(&self, py: Python<'_>, frame: String) -> PyResult<Option<bool>> {
        self.handle.with(
            py,
            "trajectory_optimizer relative_criteria_enabled",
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
            "trajectory_optimizer velocity_limit_max_speeds",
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
            "trajectory_optimizer enable_tool_pose_tracking",
            move |solver| solver.set_tool_pose_tracking(tool_frames.as_deref(), true),
        )?;
        outcome
            .map_err(|error| trajopt_error("trajectory_optimizer enable_tool_pose_tracking", error))
    }

    #[pyo3(signature = (tool_frames=None))]
    fn disable_tool_pose_tracking(
        &self,
        py: Python<'_>,
        tool_frames: Option<Vec<String>>,
    ) -> PyResult<()> {
        let outcome = self.handle.with(
            py,
            "trajectory_optimizer disable_tool_pose_tracking",
            move |solver| solver.set_tool_pose_tracking(tool_frames.as_deref(), false),
        )?;
        outcome.map_err(|error| {
            trajopt_error("trajectory_optimizer disable_tool_pose_tracking", error)
        })
    }

    fn enable_joint_position_tracking(&self, py: Python<'_>) -> PyResult<()> {
        self.handle.with(
            py,
            "trajectory_optimizer enable_joint_position_tracking",
            |solver| solver.enable_joint_position_tracking(),
        )
    }

    fn disable_joint_position_tracking(&self, py: Python<'_>) -> PyResult<()> {
        self.handle.with(
            py,
            "trajectory_optimizer disable_joint_position_tracking",
            |solver| solver.disable_joint_position_tracking(),
        )
    }

    fn reset_shape(&self, py: Python<'_>) -> PyResult<()> {
        self.handle
            .with(py, "trajectory_optimizer reset_shape", |solver| {
                solver.reset_shape();
            })
    }

    fn reset_cuda_graph(&self, py: Python<'_>) -> PyResult<()> {
        self.handle
            .with(py, "trajectory_optimizer reset_cuda_graph", |solver| {
                solver.reset_cuda_graph();
            })
    }

    fn reset_seed(&self, py: Python<'_>) -> PyResult<()> {
        self.handle
            .with(py, "trajectory_optimizer reset_seed", |solver| {
                solver.reset_seed();
            })
    }

    fn destroy(&self, py: Python<'_>) {
        let _ = self.handle.destroy_detached(py);
    }

    #[pyo3(signature = (num_samples, rejection_ratio=10))]
    fn sample_configs(
        &self,
        py: Python<'_>,
        num_samples: usize,
        rejection_ratio: usize,
    ) -> PyResult<PyArrayObject> {
        let outcome =
            self.handle
                .with(py, "trajectory_optimizer sample_configs", move |solver| {
                    solver.sample_configs(num_samples, rejection_ratio)
                })?;
        let tensor =
            outcome.map_err(|error| trajopt_error("trajectory_optimizer sample_configs", error))?;
        tensor_array(py, &tensor)
    }

    fn interpolate_controls<'py>(
        &self,
        py: Python<'py>,
        controls: PyReadonlyArrayDyn<'py, f32>,
        knot_dt: f32,
        max_dt: f32,
    ) -> PyResult<Bound<'py, PyDict>> {
        let view = controls.as_array();
        let shape = view.shape().to_vec();
        let values: Vec<f32> = view.iter().copied().collect();
        require_finite("trajectory_optimizer interpolate_controls", &values)?;
        let controls = Tensor::new(&shape, values)
            .map_err(|error| value_error("trajectory_optimizer interpolate_controls", error))?;
        let outcome = self.handle.with(
            py,
            "trajectory_optimizer interpolate_controls",
            move |solver| solver.interpolate_controls(&controls, knot_dt, max_dt),
        )?;
        let dense = outcome
            .map_err(|error| trajopt_error("trajectory_optimizer interpolate_controls", error))?;
        dense_to_dict(py, &dense)
    }

    fn refine_controls_timestep(
        &self,
        py: Python<'_>,
        controls: PyReadonlyArrayDyn<'_, f32>,
        knot_dt: f32,
        max_dt: f32,
    ) -> PyResult<f32> {
        let view = controls.as_array();
        let shape = view.shape().to_vec();
        let values: Vec<f32> = view.iter().copied().collect();
        require_finite("trajectory_optimizer refine_controls_timestep", &values)?;
        let controls = Tensor::new(&shape, values)
            .map_err(|error| value_error("trajectory_optimizer refine_controls_timestep", error))?;
        let outcome = self.handle.with(
            py,
            "trajectory_optimizer refine_controls_timestep",
            move |solver| solver.refine_controls_timestep(&controls, knot_dt, max_dt),
        )?;
        outcome
            .map_err(|error| trajopt_error("trajectory_optimizer refine_controls_timestep", error))
    }
}

#[allow(dead_code)]
fn assert_native_trajopt_solver_send() {
    fn assert_send<T: Send>() {}
    assert_send::<NativeTrajOptSolver>();
}
