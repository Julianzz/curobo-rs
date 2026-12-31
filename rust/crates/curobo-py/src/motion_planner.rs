// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the reusable composed motion planner.
//!
//! [`NativeMotionPlanner`] wraps [`curobo_motion::MotionPlanner`] behind the
//! reusable native handle so planning releases the GIL, reuses the single
//! owned IK/TrajOpt solver, and exposes dense float32 NumPy results. The
//! Python `curobo_py.motion_planner.MotionPlanner` facade validates config and
//! request shapes before calling these primitives.

use std::path::Path;

use curobo_collision::{
    AttachmentError, AttachmentManager, Capsule, Cuboid, Cylinder, LinkInertial, MeshObstacle,
    Scene, SceneCapacity, Sphere, TriangleMesh,
};
use curobo_core::{Se3, Vec3};
use curobo_cost::{
    PoseErrorFrame, ToolPoseCriteria, ToolRelativeTransformCriteria, ToolVelocityLimitCriteria,
};
use curobo_kinematics::Kinematics;
use curobo_model::{
    CollisionSphere, ConfigError, KinematicsModel, ModelError, RobotCfg, UrdfModel,
};
use curobo_motion::{
    GraphCallTelemetry, MotionPlanner, MotionPlannerConfig, MotionPlannerResult,
    WaypointPlanOptions,
};
use curobo_solver::{LinkInertialUpdate, TrajOptConfig};
use curobo_types::{GoalToolPose, JointState, Tensor};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{PyArray, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyFileNotFoundError, PyNotImplementedError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error::{planner_error, pose_to_se3, require_finite, value_error};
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
    let cfg = RobotCfg::parse(config_json, "<curobo_py.motion_planner>")?;
    let urdf_path = cfg
        .kinematics
        .urdf_path
        .as_deref()
        .ok_or(ModelError::MissingUrdfPath)?;
    let urdf = UrdfModel::from_file(Path::new(urdf_path))?;
    KinematicsModel::from_config(&cfg.kinematics, &urdf)
}

fn attachment_error(context: &str, error: AttachmentError) -> PyErr {
    value_error(context, error)
}

fn f32_array_dyn(py: Python<'_>, shape: &[usize], values: Vec<f32>) -> PyResult<PyArrayObject> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(|error| value_error("motion_planner output", error))?;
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
                     supported by the stage-1 motion-planner collision scene (obstacle `{name}`)"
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

struct PlannerOutput {
    success: bool,
    status: String,
    positions_shape: Vec<usize>,
    positions: Vec<f32>,
    joint_names: Vec<String>,
    cost: f32,
    duration: f32,
    dt: f32,
    attempts: Vec<String>,
}

impl PlannerOutput {
    fn from_result(result: &MotionPlannerResult) -> Self {
        let success = result.success().iter().any(|flag| *flag);
        let positions = result.positions();
        Self {
            success,
            status: format!("{:?}", result.status()),
            positions_shape: positions.shape().to_vec(),
            positions: positions.data().to_vec(),
            joint_names: result.joint_names().to_vec(),
            cost: result.cost(),
            duration: result.duration(),
            dt: result.dt(),
            attempts: result
                .attempts()
                .iter()
                .map(|kind| match kind {
                    curobo_motion::AttemptKind::Direct => "direct".to_owned(),
                    curobo_motion::AttemptKind::Graph => "graph".to_owned(),
                })
                .collect(),
        }
    }
}

fn output_to_dict<'py>(py: Python<'py>, output: PlannerOutput) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    dictionary.set_item("success", output.success)?;
    dictionary.set_item("status", output.status)?;
    dictionary.set_item("positions_shape", output.positions_shape.clone())?;
    dictionary.set_item(
        "positions",
        f32_array_dyn(py, &output.positions_shape, output.positions)?,
    )?;
    dictionary.set_item("joint_names", output.joint_names)?;
    dictionary.set_item("cost", output.cost)?;
    dictionary.set_item("duration", output.duration)?;
    dictionary.set_item("dt", output.dt)?;
    dictionary.set_item("attempts", output.attempts)?;
    Ok(dictionary)
}

struct TelemetrySnapshot {
    calls: usize,
    attempts: usize,
    direct_attempts: usize,
    graph_attempts: usize,
    graph_paths: usize,
    successes: usize,
    failures: usize,
    constructed_solvers: usize,
    reused_calls: usize,
    last_planning_attempts: usize,
    last_graph_time: f32,
    last_graph_calls: usize,
    last_graph_success: bool,
    last_graph_call_telemetry: Vec<GraphCallTelemetry>,
}

impl TelemetrySnapshot {
    fn from_planner(planner: &MotionPlanner) -> Self {
        let telemetry = planner.telemetry();
        Self {
            calls: telemetry.calls,
            attempts: telemetry.attempts,
            direct_attempts: telemetry.direct_attempts,
            graph_attempts: telemetry.graph_attempts,
            graph_paths: telemetry.graph_paths,
            successes: telemetry.successes,
            failures: telemetry.failures,
            constructed_solvers: telemetry.constructed_solvers,
            reused_calls: telemetry.reused_calls,
            last_planning_attempts: telemetry.last_planning_attempts,
            last_graph_time: telemetry.last_graph_time,
            last_graph_calls: telemetry.last_graph_calls,
            last_graph_success: telemetry.last_graph_success,
            last_graph_call_telemetry: telemetry.last_graph_call_telemetry.clone(),
        }
    }
}

fn telemetry_to_dict<'py>(
    py: Python<'py>,
    snapshot: TelemetrySnapshot,
) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    dictionary.set_item("calls", snapshot.calls)?;
    dictionary.set_item("attempts", snapshot.attempts)?;
    dictionary.set_item("direct_attempts", snapshot.direct_attempts)?;
    dictionary.set_item("graph_attempts", snapshot.graph_attempts)?;
    dictionary.set_item("graph_paths", snapshot.graph_paths)?;
    dictionary.set_item("successes", snapshot.successes)?;
    dictionary.set_item("failures", snapshot.failures)?;
    dictionary.set_item("constructed_solvers", snapshot.constructed_solvers)?;
    dictionary.set_item("reused_calls", snapshot.reused_calls)?;
    dictionary.set_item("last_planning_attempts", snapshot.last_planning_attempts)?;
    dictionary.set_item("last_graph_time", snapshot.last_graph_time)?;
    dictionary.set_item("last_graph_calls", snapshot.last_graph_calls)?;
    dictionary.set_item("last_graph_success", snapshot.last_graph_success)?;
    let records = pyo3::types::PyList::empty(py);
    for record in snapshot.last_graph_call_telemetry {
        let item = PyDict::new(py);
        item.set_item("solve_time", record.solve_time)?;
        item.set_item("success", record.success)?;
        item.set_item("wall_time", record.wall_time)?;
        item.set_item("growth_steps", record.growth_steps)?;
        item.set_item("budget_exhausted", record.budget_exhausted)?;
        item.set_item("used_failure_extension", record.used_failure_extension)?;
        records.append(item)?;
    }
    dictionary.set_item("last_graph_call_telemetry", records)?;
    Ok(dictionary)
}

fn spheres_array(py: Python<'_>, spheres: &[CollisionSphere]) -> PyResult<PyArrayObject> {
    let mut values = Vec::with_capacity(spheres.len() * 4);
    for sphere in spheres {
        values.extend_from_slice(&[
            sphere.center[0],
            sphere.center[1],
            sphere.center[2],
            sphere.radius,
        ]);
    }
    f32_array_dyn(py, &[spheres.len(), 4], values)
}

/// Native reusable composed motion planner.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct NativeMotionPlanner {
    handle: NativeHandle<MotionPlanner>,
}

impl NativeMotionPlanner {
    fn attachment_spheres(
        &self,
        py: Python<'_>,
        context: &str,
        link: String,
        nominal: bool,
    ) -> PyResult<PyArrayObject> {
        let outcome = self.handle.with(py, context, move |planner| {
            let manager = planner.attachment_manager();
            if nominal {
                manager
                    .nominal_spheres(&link)
                    .map(<[CollisionSphere]>::to_vec)
            } else {
                manager.link_spheres(&link).map(<[CollisionSphere]>::to_vec)
            }
        })?;
        let spheres = outcome.map_err(|error| attachment_error(context, error))?;
        spheres_array(py, &spheres)
    }
}

/// Shared `(N, dof)` marshalling for the per-sample feasibility mask.
///
/// The tensor is built inside the GIL-free handle call so the shape is checked
/// against the planner's own joint count, including an empty batch (which keeps
/// the `dof` column count and returns an empty mask).
fn samples_feasibility(
    native: &NativeMotionPlanner,
    py: Python<'_>,
    samples: &Bound<'_, PyAny>,
    env_query_idx: Option<Vec<usize>>,
    context: &str,
) -> PyResult<Vec<bool>> {
    let rows = crate::marshal::extract_f32_rows(samples, context)?;
    let columns = rows.first().map_or(0, Vec::len);
    for (index, row) in rows.iter().enumerate() {
        if row.len() != columns {
            return Err(value_error(
                context,
                format!(
                    "sample {index} has {} values, expected {columns}",
                    row.len()
                ),
            ));
        }
    }
    let outcome = native.handle.with(py, context, move |planner| {
        let dof = planner.joint_names().len();
        let width = if rows.is_empty() { dof } else { columns };
        let count = rows.len();
        let values: Vec<f32> = rows.into_iter().flatten().collect();
        let tensor = Tensor::new(&[count, width], values)?;
        planner.check_samples_feasibility_with_env(&tensor, env_query_idx.as_deref())
    })?;
    outcome.map_err(|error| planner_error(context, error))
}

impl Drop for NativeMotionPlanner {
    fn drop(&mut self) {
        destroy_on_del(&self.handle);
    }
}

#[pymethods]
impl NativeMotionPlanner {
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
        max_attempts: usize,
        graph_attempt_after: usize,
        graph_samples_per_iteration: usize,
        graph_max_iterations: usize,
        graph_max_nodes_per_tree: usize,
        graph_cspace_resolution: f32,
        graph_fixed_steer_steps: usize,
        graph_sampler_seed: u64,
        edge_validation_steps: usize,
        return_seeds: usize,
        native_horizon: usize,
        waypoint_padding: usize,
        scene_cuboid: i64,
        scene_mesh: i64,
        scene_capsule: i64,
        scene_cylinder: i64,
        scene_sphere: i64,
        scene_voxel_grid: i64,
        scene_voxels_per_grid: i64,
    ) -> PyResult<Self> {
        require_finite(
            "MotionPlanner.knot_dt",
            &[knot_dt, max_dt, collision_margin, graph_cspace_resolution],
        )?;
        let model =
            build_model(&config_json).map_err(|error| model_error("MotionPlanner", error))?;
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
        let cfg = MotionPlannerConfig {
            trajopt: TrajOptConfig {
                initial_max_iters,
                finetune_max_iters,
                outer_iterations,
                trajectory_steps,
                knot_dt,
                max_dt,
                collision_margin,
                scene_capacity,
                ..TrajOptConfig::default()
            },
            max_attempts,
            graph_attempt_after,
            graph_samples_per_iteration,
            graph_max_iterations,
            graph_max_nodes_per_tree,
            graph_cspace_resolution,
            graph_fixed_steer_steps,
            graph_sampler_seed,
            edge_validation_steps,
            return_seeds,
            native_horizon,
            waypoint_padding,
            ..MotionPlannerConfig::default()
        };
        let planner = MotionPlanner::new(Kinematics::new(model), cfg)
            .map_err(|error| planner_error("MotionPlanner", error))?;
        Ok(Self {
            handle: NativeHandle::new(planner),
        })
    }

    #[getter]
    fn joint_names(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.handle
            .with(py, "motion_planner joint_names", |planner| {
                planner.joint_names().to_vec()
            })
    }

    #[getter]
    fn tool_frames(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.handle
            .with(py, "motion_planner tool_frames", |planner| {
                planner.kinematics().tool_frames().to_vec()
            })
    }

    #[getter]
    fn dof(&self, py: Python<'_>) -> PyResult<usize> {
        self.handle.with(py, "motion_planner dof", |planner| {
            planner.joint_names().len()
        })
    }

    fn telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let snapshot = self
            .handle
            .with(py, "motion_planner telemetry", |planner| {
                TelemetrySnapshot::from_planner(planner)
            })?;
        telemetry_to_dict(py, snapshot)
    }

    #[allow(clippy::too_many_arguments)]
    fn warmup(
        &self,
        py: Python<'_>,
        start_position: PyReadonlyArrayDyn<'_, f32>,
        start_names: Option<Vec<String>>,
        tool_frames: Vec<String>,
        position: PyReadonlyArrayDyn<'_, f32>,
        quaternion: PyReadonlyArrayDyn<'_, f32>,
        iterations: usize,
        enable_graph: bool,
    ) -> PyResult<()> {
        let start = joint_state_from_parts(
            start_position,
            start_names,
            "motion_planner warmup.start_state",
        )?;
        let goal = goal_from_arrays(tool_frames, position, quaternion)?;
        let outcome = self
            .handle
            .with(py, "motion_planner warmup", move |planner| {
                planner.warmup(&start, &goal, iterations, enable_graph)
            })?;
        outcome.map_err(|error| planner_error("motion_planner warmup", error))
    }

    fn prepare_pose_waypoints<'py>(
        &self,
        py: Python<'py>,
        tool_frames: Vec<String>,
        position: PyReadonlyArrayDyn<'py, f32>,
        quaternion: PyReadonlyArrayDyn<'py, f32>,
        current_position: PyReadonlyArrayDyn<'py, f32>,
        current_names: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let goal = goal_from_arrays(tool_frames, position, quaternion)?;
        let start = joint_state_from_parts(
            current_position,
            current_names,
            "motion_planner prepare_pose_waypoints.current_state",
        )?;
        let outcome = self.handle.with(
            py,
            "motion_planner prepare_pose_waypoints",
            move |planner| planner.prepare_pose_waypoints(&goal, &start),
        )?;
        let prepared = outcome
            .map_err(|error| planner_error("motion_planner prepare_pose_waypoints", error))?;
        let dictionary = PyDict::new(py);
        dictionary.set_item("tool_frames", prepared.tool_frames().to_vec())?;
        dictionary.set_item("position_shape", prepared.position().shape().to_vec())?;
        dictionary.set_item("position", tensor_array(py, prepared.position())?)?;
        dictionary.set_item("quaternion_shape", prepared.quaternion().shape().to_vec())?;
        dictionary.set_item("quaternion", tensor_array(py, prepared.quaternion())?)?;
        Ok(dictionary)
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_pose<'py>(
        &self,
        py: Python<'py>,
        tool_frames: Vec<String>,
        position: PyReadonlyArrayDyn<'py, f32>,
        quaternion: PyReadonlyArrayDyn<'py, f32>,
        current_position: PyReadonlyArrayDyn<'py, f32>,
        current_names: Option<Vec<String>>,
        max_attempts: usize,
        enable_graph_attempt: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let goal = goal_from_arrays(tool_frames, position, quaternion)?;
        let start = joint_state_from_parts(
            current_position,
            current_names,
            "motion_planner plan_pose.current_state",
        )?;
        let outcome = self
            .handle
            .with(py, "motion_planner plan_pose", move |planner| {
                planner.plan_pose_with_graph_attempt(
                    &goal,
                    &start,
                    max_attempts,
                    enable_graph_attempt,
                )
            })?;
        let result = outcome.map_err(|error| planner_error("motion_planner plan_pose", error))?;
        output_to_dict(py, PlannerOutput::from_result(&result))
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_pose_waypoints<'py>(
        &self,
        py: Python<'py>,
        tool_frames: Vec<String>,
        position: PyReadonlyArrayDyn<'py, f32>,
        quaternion: PyReadonlyArrayDyn<'py, f32>,
        current_position: PyReadonlyArrayDyn<'py, f32>,
        current_names: Option<Vec<String>>,
        max_attempts: usize,
        path_tolerance: (f32, f32),
        final_tolerance: (f32, f32),
        track_orientation: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let full = goal_from_arrays(tool_frames, position, quaternion)?;
        if full.batch_size() != 1 {
            return Err(value_error(
                "motion_planner plan_pose_waypoints",
                "expected batch size 1",
            ));
        }
        let frames = full.tool_frames().to_vec();
        let links = full.num_links();
        let horizon = full.horizon();
        let position_data = full.position().data();
        let quaternion_data = full.quaternion().data();
        let per_position = links * 3;
        let per_quaternion = links * 4;
        let mut goals = Vec::with_capacity(horizon);
        for index in 0..horizon {
            let step_position = Tensor::new(
                &[1, 1, links, 1, 3],
                position_data[index * per_position..(index + 1) * per_position].to_vec(),
            )
            .map_err(|error| value_error("motion_planner plan_pose_waypoints", error))?;
            let step_quaternion = Tensor::new(
                &[1, 1, links, 1, 4],
                quaternion_data[index * per_quaternion..(index + 1) * per_quaternion].to_vec(),
            )
            .map_err(|error| value_error("motion_planner plan_pose_waypoints", error))?;
            goals.push(
                GoalToolPose::new(frames.clone(), step_position, step_quaternion)
                    .map_err(|error| value_error("motion_planner plan_pose_waypoints", error))?,
            );
        }
        let start = joint_state_from_parts(
            current_position,
            current_names,
            "motion_planner plan_pose_waypoints.current_state",
        )?;
        let options = WaypointPlanOptions {
            path_tolerance: [path_tolerance.0, path_tolerance.1],
            final_tolerance: [final_tolerance.0, final_tolerance.1],
            track_orientation,
        };
        let outcome =
            self.handle
                .with(py, "motion_planner plan_pose_waypoints", move |planner| {
                    planner.plan_pose_waypoints_with_options(&goals, &start, max_attempts, options)
                })?;
        let result =
            outcome.map_err(|error| planner_error("motion_planner plan_pose_waypoints", error))?;
        output_to_dict(py, PlannerOutput::from_result(&result))
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_cspace<'py>(
        &self,
        py: Python<'py>,
        goal_position: PyReadonlyArrayDyn<'py, f32>,
        current_position: PyReadonlyArrayDyn<'py, f32>,
        goal_names: Option<Vec<String>>,
        current_names: Option<Vec<String>>,
        max_attempts: usize,
        enable_graph_attempt: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let goal = joint_state_from_parts(
            goal_position,
            goal_names,
            "motion_planner plan_cspace.goal_state",
        )?;
        let start = joint_state_from_parts(
            current_position,
            current_names,
            "motion_planner plan_cspace.current_state",
        )?;
        let outcome = self
            .handle
            .with(py, "motion_planner plan_cspace", move |planner| {
                planner.plan_cspace_with_graph_attempt(
                    &start,
                    &goal,
                    max_attempts,
                    enable_graph_attempt,
                )
            })?;
        let result = outcome.map_err(|error| planner_error("motion_planner plan_cspace", error))?;
        output_to_dict(py, PlannerOutput::from_result(&result))
    }

    /// Per-sample start feasibility against the planner's owned world.
    ///
    /// `samples` is a `(N, dof)` sequence of joint configurations — a list of
    /// lists, or anything with `tolist()` — and the result is one `bool` per
    /// sample. The mask is goal-independent: every row is tested with the same
    /// acceptance a planned start receives, so it depends only on the measured
    /// state, the world, and the joint limits. An empty batch returns an empty
    /// list.
    fn check_samples_feasibility(
        &self,
        py: Python<'_>,
        samples: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<bool>> {
        samples_feasibility(
            self,
            py,
            samples,
            None,
            "motion_planner check_samples_feasibility",
        )
    }

    /// [`NativeMotionPlanner::check_samples_feasibility`] with per-sample
    /// environment indices.
    ///
    /// The composed planner owns one world, so only index `0` is accepted; any
    /// other index or a length that does not match `samples` is rejected.
    fn check_samples_feasibility_with_env(
        &self,
        py: Python<'_>,
        samples: &Bound<'_, PyAny>,
        env_query_idx: Vec<usize>,
    ) -> PyResult<Vec<bool>> {
        samples_feasibility(
            self,
            py,
            samples,
            Some(env_query_idx),
            "motion_planner check_samples_feasibility_with_env",
        )
    }

    fn select_grasp_goalset<'py>(
        &self,
        py: Python<'py>,
        tool_frames: Vec<String>,
        position: PyReadonlyArrayDyn<'py, f32>,
        quaternion: PyReadonlyArrayDyn<'py, f32>,
        current_position: PyReadonlyArrayDyn<'py, f32>,
        current_names: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let goal = goal_from_arrays(tool_frames, position, quaternion)?;
        let start = joint_state_from_parts(
            current_position,
            current_names,
            "motion_planner select_grasp_goalset.current_state",
        )?;
        let outcome =
            self.handle
                .with(py, "motion_planner select_grasp_goalset", move |planner| {
                    planner
                        .select_grasp_goalset(&goal, &start)
                        .map(|selection| (selection, planner.joint_names().to_vec()))
                })?;
        let (selection, names) =
            outcome.map_err(|error| planner_error("motion_planner select_grasp_goalset", error))?;
        let dictionary = PyDict::new(py);
        dictionary.set_item("success", selection.success)?;
        dictionary.set_item("goalset_index", selection.goalset_index)?;
        dictionary.set_item("joint_names", names)?;
        dictionary.set_item(
            "solution",
            f32_array_dyn(py, &[selection.solution.len()], selection.solution)?,
        )?;
        Ok(dictionary)
    }

    fn update_world(&self, py: Python<'_>, scene: &Bound<'_, PyAny>) -> PyResult<()> {
        let scene = scene_from_python(scene)?;
        let outcome = self
            .handle
            .with(py, "motion_planner update_world", move |planner| {
                planner.update_world(scene)
            })?;
        outcome.map_err(|error| planner_error("motion_planner update_world", error))
    }

    fn clear_scene_cache(&self, py: Python<'_>) -> PyResult<()> {
        self.handle
            .with(py, "motion_planner clear_scene_cache", |planner| {
                planner.clear_scene_cache();
            })
    }

    fn reset_seed(&self, py: Python<'_>) -> PyResult<()> {
        self.handle
            .with(py, "motion_planner reset_seed", |planner| {
                planner.reset_seed();
            })
    }

    fn enable_link_collision(&self, py: Python<'_>, link: String, enabled: bool) -> PyResult<()> {
        let outcome =
            self.handle
                .with(py, "motion_planner enable_link_collision", move |planner| {
                    planner.enable_link_collision(&link, enabled)
                })?;
        outcome.map_err(|error| planner_error("motion_planner enable_link_collision", error))
    }

    fn link_collision_enabled(&self, py: Python<'_>, link: String) -> PyResult<bool> {
        self.handle.with(
            py,
            "motion_planner link_collision_enabled",
            move |planner| planner.link_collision_enabled(&link),
        )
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
        let com = option_vec_to_array(com, 3, "motion_planner update_link_inertial.com")?;
        let inertia =
            option_inertia_to_array(inertia, 6, "motion_planner update_link_inertial.inertia")?;
        let outcome =
            self.handle
                .with(py, "motion_planner update_link_inertial", move |planner| {
                    planner.update_link_inertial_parts(&link_name, mass, com, inertia)
                })?;
        outcome.map_err(|error| planner_error("motion_planner update_link_inertial", error))
    }

    fn update_links_inertial(
        &self,
        py: Python<'_>,
        updates: Vec<LinkInertialPayload>,
    ) -> PyResult<()> {
        let mut parsed: Vec<LinkInertialUpdate> = Vec::with_capacity(updates.len());
        for (link, mass, com, inertia) in updates {
            let com = option_vec_to_array(com, 3, "motion_planner update_links_inertial.com")?;
            let inertia = option_inertia_to_array(
                inertia,
                6,
                "motion_planner update_links_inertial.inertia",
            )?;
            parsed.push((link, mass, com, inertia));
        }
        let outcome =
            self.handle
                .with(py, "motion_planner update_links_inertial", move |planner| {
                    planner.update_links_inertial_parts(&parsed)
                })?;
        outcome.map_err(|error| planner_error("motion_planner update_links_inertial", error))
    }

    fn update_tool_pose_criteria(
        &self,
        py: Python<'_>,
        frames: Vec<String>,
        payloads: Vec<Vec<f32>>,
    ) -> PyResult<()> {
        if frames.len() != payloads.len() {
            return Err(value_error(
                "motion_planner update_tool_pose_criteria",
                "frame and criterion counts do not match",
            ));
        }
        let mut parsed = Vec::with_capacity(frames.len());
        for (frame, payload) in frames.into_iter().zip(payloads) {
            let criteria =
                parse_tool_pose_criteria(&payload, "motion_planner update_tool_pose_criteria")?;
            parsed.push((frame, criteria));
        }
        let outcome = self.handle.with(
            py,
            "motion_planner update_tool_pose_criteria",
            move |planner| planner.update_tool_pose_criteria(&parsed),
        )?;
        outcome.map_err(|error| planner_error("motion_planner update_tool_pose_criteria", error))
    }

    fn update_tool_relative_transform_criteria(
        &self,
        py: Python<'_>,
        frames: Vec<String>,
        payloads: Vec<Vec<f32>>,
    ) -> PyResult<()> {
        if frames.len() != payloads.len() {
            return Err(value_error(
                "motion_planner update_tool_relative_transform_criteria",
                "frame and criterion counts do not match",
            ));
        }
        let mut parsed = Vec::with_capacity(frames.len());
        for (frame, payload) in frames.into_iter().zip(payloads) {
            let criteria = parse_relative_criteria(
                &payload,
                "motion_planner update_tool_relative_transform_criteria",
            )?;
            parsed.push((frame, criteria));
        }
        let outcome = self.handle.with(
            py,
            "motion_planner update_tool_relative_transform_criteria",
            move |planner| planner.update_tool_relative_transform_criteria(&parsed),
        )?;
        outcome.map_err(|error| {
            planner_error(
                "motion_planner update_tool_relative_transform_criteria",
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
                "motion_planner update_tool_velocity_limit_criteria",
                "frame and criterion counts do not match",
            ));
        }
        let mut parsed = Vec::with_capacity(frames.len());
        for (frame, payload) in frames.into_iter().zip(payloads) {
            let criteria = parse_velocity_limit_criteria(
                &payload,
                "motion_planner update_tool_velocity_limit_criteria",
            )?;
            parsed.push((frame, criteria));
        }
        let outcome = self.handle.with(
            py,
            "motion_planner update_tool_velocity_limit_criteria",
            move |planner| planner.update_tool_velocity_limit_criteria(&parsed),
        )?;
        outcome.map_err(|error| {
            planner_error("motion_planner update_tool_velocity_limit_criteria", error)
        })
    }

    fn attachment_link_capacity(&self, py: Python<'_>, link: String) -> PyResult<usize> {
        let outcome = self.handle.with(
            py,
            "motion_planner attachment_link_capacity",
            move |planner| planner.attachment_manager().link_capacity(&link),
        )?;
        outcome.map_err(|error| attachment_error("motion_planner attachment_link_capacity", error))
    }

    fn attachment_link_spheres(&self, py: Python<'_>, link: String) -> PyResult<PyArrayObject> {
        self.attachment_spheres(py, "motion_planner attachment_link_spheres", link, false)
    }

    fn attachment_nominal_spheres(&self, py: Python<'_>, link: String) -> PyResult<PyArrayObject> {
        self.attachment_spheres(py, "motion_planner attachment_nominal_spheres", link, true)
    }

    fn attachment_is_attached(&self, py: Python<'_>, link: String) -> PyResult<bool> {
        let outcome = self.handle.with(
            py,
            "motion_planner attachment_is_attached",
            move |planner| planner.attachment_manager().is_attached(&link),
        )?;
        outcome.map_err(|error| attachment_error("motion_planner attachment_is_attached", error))
    }

    fn attachment_attached_link(&self, py: Python<'_>) -> PyResult<Option<String>> {
        self.handle
            .with(py, "motion_planner attachment_attached_link", |planner| {
                planner
                    .attachment_manager()
                    .attached_link()
                    .map(ToOwned::to_owned)
            })
    }

    fn attachment_link_inertial(&self, py: Python<'_>, link: String) -> PyResult<LinkInertialView> {
        let outcome = self.handle.with(
            py,
            "motion_planner attachment_link_inertial",
            move |planner| planner.attachment_manager().link_inertial(&link),
        )?;
        let inertial = outcome
            .map_err(|error| attachment_error("motion_planner attachment_link_inertial", error))?;
        Ok((
            inertial.mass,
            inertial.center_of_mass.to_array().to_vec(),
            inertial.inertia.to_vec(),
        ))
    }

    #[pyo3(signature = (link, spheres, object_in_link=None))]
    fn attachment_attach(
        &self,
        py: Python<'_>,
        link: String,
        spheres: PyReadonlyArrayDyn<'_, f32>,
        object_in_link: Option<[f32; 7]>,
    ) -> PyResult<usize> {
        let view = spheres.as_array();
        let shape = view.shape().to_vec();
        if shape.len() != 2 || shape[1] != 4 {
            return Err(value_error(
                "motion_planner attachment_attach",
                "spheres must have shape [N, 4]",
            ));
        }
        let values: Vec<f32> = view.iter().copied().collect();
        let mut parsed = Vec::with_capacity(shape[0]);
        for row in values.chunks_exact(4) {
            parsed.push(CollisionSphere {
                center: [row[0], row[1], row[2]],
                radius: row[3],
            });
        }
        let transform = match object_in_link {
            Some(pose) => pose_to_se3("object_in_link", pose)?,
            None => Se3::IDENTITY,
        };
        let outcome = self
            .handle
            .with(py, "motion_planner attachment_attach", move |planner| {
                planner
                    .attachment_manager_mut()
                    .attach(&link, &parsed, transform)
            })?;
        outcome.map_err(|error| attachment_error("motion_planner attachment_attach", error))
    }

    #[pyo3(signature = (link=None))]
    fn attachment_detach(&self, py: Python<'_>, link: Option<String>) -> PyResult<Option<String>> {
        let outcome = self
            .handle
            .with(py, "motion_planner attachment_detach", move |planner| {
                let mut scene = Scene::new(SceneCapacity::default());
                planner
                    .attachment_manager_mut()
                    .detach(&mut scene, link.as_deref())
                    .map(|outcome| outcome.link)
            })?;
        outcome.map_err(|error| attachment_error("motion_planner attachment_detach", error))
    }

    #[pyo3(signature = (link, mass, com, inertia, object_in_link=None))]
    fn attachment_attach_payload_inertial(
        &self,
        py: Python<'_>,
        link: String,
        mass: f32,
        com: Vec<f32>,
        inertia: Vec<f32>,
        object_in_link: Option<[f32; 7]>,
    ) -> PyResult<LinkInertialView> {
        require_finite("motion_planner attachment_attach_payload_inertial", &[mass])?;
        if com.len() != 3 {
            return Err(value_error(
                "motion_planner attachment_attach_payload_inertial",
                format!("expected 3 com values, got {}", com.len()),
            ));
        }
        require_finite(
            "motion_planner attachment_attach_payload_inertial.com",
            &com,
        )?;
        if inertia.len() != 6 {
            return Err(value_error(
                "motion_planner attachment_attach_payload_inertial",
                format!("expected 6 inertia values, got {}", inertia.len()),
            ));
        }
        require_finite(
            "motion_planner attachment_attach_payload_inertial.inertia",
            &inertia,
        )?;
        let center_of_mass = Vec3::from_array([com[0], com[1], com[2]])
            .map_err(|error| value_error("payload com", error))?;
        let inertia_array: [f32; 6] = inertia
            .try_into()
            .map_err(|_| value_error("payload inertia", "expected 6 values"))?;
        let payload = LinkInertial {
            mass,
            center_of_mass,
            inertia: inertia_array,
        };
        let transform = match object_in_link {
            Some(pose) => pose_to_se3("object_in_link", pose)?,
            None => Se3::IDENTITY,
        };
        let outcome = self.handle.with(
            py,
            "motion_planner attachment_attach_payload_inertial",
            move |planner| {
                planner
                    .attachment_manager_mut()
                    .attach_payload_inertial(&link, payload, transform)
            },
        )?;
        let inertial = outcome.map_err(|error| {
            attachment_error("motion_planner attachment_attach_payload_inertial", error)
        })?;
        Ok((
            inertial.mass,
            inertial.center_of_mass.to_array().to_vec(),
            inertial.inertia.to_vec(),
        ))
    }

    fn destroy(&self, py: Python<'_>) {
        let _ = self.handle.destroy_detached(py);
    }
}

#[allow(dead_code)]
fn assert_native_motion_planner_send() {
    fn assert_send<T: Send>() {}
    assert_send::<NativeMotionPlanner>();
    assert_send::<MotionPlanner>();
    let _ = std::mem::size_of::<AttachmentManager>();
    let _ = std::mem::size_of::<LinkInertial>();
}
