// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the host-owned fixed-path time optimizer.
//!
//! [`TrajectoryTimeOpt`] wraps
//! [`curobo_trajectory::TrajectoryTimeOpt`] behind
//! [`NativeHandle`] and builds its [`Dynamics`] model from a URDF plus the
//! active/locked joint configuration passed by the Python `KinematicsCfg`
//! facade. Requests and results cross the boundary as contiguous float32 NumPy
//! arrays; no torch, CUDA graph, or GPU kernel is used.

use curobo_kinematics::Dynamics;
use curobo_model::{CSpaceCfg, KinematicsCfg as ModelKinematicsCfg, KinematicsModel, UrdfModel};
use curobo_trajectory::{
    BoundaryState as CoreBoundaryState, TimeOptConfig, TimeOptLimits, TimeOptResult,
    TimeOptSamples, TrajectoryError, TrajectoryTimeOpt as CoreTrajectoryTimeOpt,
};
use curobo_types::Tensor;
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error::value_error;
use crate::handle::NativeHandle;

fn trajectory_error(context: &str, error: TrajectoryError) -> PyErr {
    value_error(context, error)
}

fn copy_1d(array: &PyReadonlyArray1<'_, f32>) -> Vec<f32> {
    array.as_array().iter().copied().collect()
}

fn copy_2d(array: &PyReadonlyArray2<'_, f32>) -> (Vec<f32>, usize, usize) {
    let view = array.as_array();
    let shape = view.shape();
    (view.iter().copied().collect(), shape[0], shape[1])
}

fn copy_3d(array: &PyReadonlyArray3<'_, f32>) -> (Vec<f32>, usize, usize, usize) {
    let view = array.as_array();
    let shape = view.shape();
    (view.iter().copied().collect(), shape[0], shape[1], shape[2])
}

fn array2<'py>(
    py: Python<'py>,
    values: Vec<f32>,
    rows: usize,
    columns: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    PyArray1::from_vec(py, values).reshape([rows, columns])
}

fn array3<'py>(
    py: Python<'py>,
    values: Vec<f32>,
    first: usize,
    second: usize,
    third: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    PyArray1::from_vec(py, values).reshape([first, second, third])
}

fn result_dict<'py>(py: Python<'py>, result: &TimeOptResult) -> PyResult<Bound<'py, PyDict>> {
    let batch = result.success().len();
    let nodes = result.time().shape()[1];
    let dof = result.position().shape()[2];
    let dictionary = PyDict::new(py);
    dictionary.set_item(
        "timing_controls",
        array2(
            py,
            result.timing_controls().data().to_vec(),
            batch,
            result.timing_controls().shape()[1],
        )?,
    )?;
    dictionary.set_item(
        "path_parameter",
        PyArray1::from_vec(py, result.path_parameter().data().to_vec()),
    )?;
    dictionary.set_item(
        "time",
        array2(py, result.time().data().to_vec(), batch, nodes)?,
    )?;
    dictionary.set_item(
        "position",
        array3(py, result.position().data().to_vec(), batch, nodes, dof)?,
    )?;
    dictionary.set_item(
        "velocity",
        array3(py, result.velocity().data().to_vec(), batch, nodes, dof)?,
    )?;
    dictionary.set_item(
        "acceleration",
        array3(py, result.acceleration().data().to_vec(), batch, nodes, dof)?,
    )?;
    dictionary.set_item(
        "jerk",
        array3(py, result.jerk().data().to_vec(), batch, nodes, dof)?,
    )?;
    let torque = match result.torque() {
        Some(torque) => array3(py, torque.data().to_vec(), batch, nodes, dof)?.into_any(),
        None => py.None().into_bound(py),
    };
    dictionary.set_item("torque", torque)?;
    dictionary.set_item("success", PyArray1::from_vec(py, result.success().to_vec()))?;
    dictionary.set_item("status", PyArray1::from_vec(py, result.status().to_vec()))?;
    dictionary.set_item(
        "optimization_ok",
        PyArray1::from_vec(py, result.optimization_ok().to_vec()),
    )?;
    dictionary.set_item(
        "uniform_duration",
        PyArray1::from_vec(py, result.uniform_duration().to_vec()),
    )?;
    dictionary.set_item(
        "stationary",
        PyArray1::from_vec(py, result.stationary().to_vec()),
    )?;
    Ok(dictionary)
}

fn samples_dict<'py>(py: Python<'py>, samples: &TimeOptSamples) -> PyResult<Bound<'py, PyDict>> {
    let shape = samples.position().shape();
    let dictionary = PyDict::new(py);
    for (name, tensor) in [
        ("position", samples.position()),
        ("velocity", samples.velocity()),
        ("acceleration", samples.acceleration()),
        ("jerk", samples.jerk()),
    ] {
        dictionary.set_item(
            name,
            array3(py, tensor.data().to_vec(), shape[0], shape[1], shape[2])?,
        )?;
    }
    Ok(dictionary)
}

fn build_dynamics(
    urdf_path: &str,
    base_link: String,
    tool_frames: Vec<String>,
    cspace_joint_names: Vec<String>,
    lock_joints: Vec<(String, f32)>,
    expected_joint_names: &[String],
    gravity: [f32; 3],
) -> PyResult<Dynamics> {
    let urdf = UrdfModel::from_file(urdf_path)
        .map_err(|error| value_error("TrajectoryTimeOpt.robot", error))?;
    let lock_joints = if lock_joints.is_empty() {
        None
    } else {
        Some(lock_joints)
    };
    let configuration = ModelKinematicsCfg {
        format_version: None,
        grasp_contact_link_names: None,
        asset_root_path: None,
        base_link,
        collision_link_names: Vec::new(),
        collision_sphere_buffer: None,
        collision_spheres: None,
        cspace: Some(CSpaceCfg {
            joint_names: cspace_joint_names,
            default_joint_position: None,
            null_space_weight: None,
            cspace_distance_weight: None,
            null_space_maximum_distance: None,
            max_acceleration: None,
            max_jerk: None,
            velocity_scale: None,
            acceleration_scale: None,
            jerk_scale: None,
            position_limit_clip: None,
        }),
        tool_frames,
        extra_collision_spheres: None,
        extra_links: Vec::new(),
        lock_joints,
        mesh_link_names: Vec::new(),
        self_collision_buffer: None,
        self_collision_ignore: None,
        urdf_path: Some(urdf_path.to_owned()),
        use_global_cumul: None,
        add_object_link: None,
        debug: None,
        external_asset_path: None,
        external_robot_configs_path: None,
        load_meshes: Some(false),
        use_external_assets: None,
        load_tool_frames_with_mesh: None,
    };
    let model = KinematicsModel::from_config(&configuration, &urdf)
        .map_err(|error| value_error("TrajectoryTimeOpt.robot", error))?;
    if model.joint_names() != expected_joint_names {
        return Err(value_error(
            "TrajectoryTimeOpt.robot",
            format!(
                "URDF active joint order {:?} does not match the robot joint names {:?}",
                model.joint_names(),
                expected_joint_names
            ),
        ));
    }
    let dynamics =
        Dynamics::new(model).map_err(|error| value_error("TrajectoryTimeOpt.robot", error))?;
    dynamics
        .with_gravity(gravity)
        .map_err(|error| value_error("TrajectoryTimeOpt.robot", error))
}

/// Fixed-path time optimizer bound to the host CPU reference path.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct TrajectoryTimeOpt {
    handle: NativeHandle<CoreTrajectoryTimeOpt>,
    batch_size: usize,
    n_knots: usize,
    dof: usize,
}

impl Drop for TrajectoryTimeOpt {
    fn drop(&mut self) {
        let _ = self.handle.destroy();
    }
}

#[pymethods]
impl TrajectoryTimeOpt {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        urdf_path: String,
        base_link: String,
        tool_frames: Vec<String>,
        cspace_joint_names: Vec<String>,
        lock_joints: Vec<(String, f32)>,
        expected_joint_names: Vec<String>,
        batch_size: usize,
        n_knots: usize,
        num_intervals: usize,
        max_iterations: usize,
        limit_scale: f32,
        jerk_limit_scale: f32,
        velocity_limits: PyReadonlyArray1<'_, f32>,
        acceleration_limits: PyReadonlyArray1<'_, f32>,
        jerk_limits: PyReadonlyArray1<'_, f32>,
        torque_lower: PyReadonlyArray1<'_, f32>,
        torque_upper: PyReadonlyArray1<'_, f32>,
        gravity: (f32, f32, f32),
        enable_inverse_dynamics: bool,
    ) -> PyResult<Self> {
        let dof = expected_joint_names.len();
        if dof == 0 {
            return Err(value_error(
                "TrajectoryTimeOpt.robot",
                "expected at least one active joint",
            ));
        }
        let dynamics = build_dynamics(
            &urdf_path,
            base_link,
            tool_frames,
            cspace_joint_names,
            lock_joints,
            &expected_joint_names,
            [gravity.0, gravity.1, gravity.2],
        )?;
        let velocity = copy_1d(&velocity_limits);
        let acceleration = copy_1d(&acceleration_limits);
        let jerk = copy_1d(&jerk_limits);
        let lower = copy_1d(&torque_lower);
        let upper = copy_1d(&torque_upper);
        for (name, values) in [
            ("velocity", &velocity),
            ("acceleration", &acceleration),
            ("jerk", &jerk),
            ("torque_lower", &lower),
            ("torque_upper", &upper),
        ] {
            if values.len() != dof {
                return Err(value_error(
                    "TrajectoryTimeOpt.limits",
                    format!(
                        "{name} must have {dof} values for {} active joints, got {}",
                        expected_joint_names.len(),
                        values.len()
                    ),
                ));
            }
        }
        let limits = TimeOptLimits::new(&velocity, &acceleration, &jerk, &lower, &upper)
            .map_err(|error| value_error("TrajectoryTimeOpt.limits", error))?;
        let mut config = TimeOptConfig::new(n_knots, batch_size, dof)
            .map_err(|error| value_error("TrajectoryTimeOpt.config", error))?;
        config.num_intervals = num_intervals;
        config.max_iterations = max_iterations;
        config.limit_scale = limit_scale;
        config.jerk_limit_scale = jerk_limit_scale;
        let facade = CoreTrajectoryTimeOpt::new(config, limits, dynamics, enable_inverse_dynamics)
            .map_err(|error| value_error("TrajectoryTimeOpt", error))?;
        Ok(Self {
            handle: NativeHandle::new(facade),
            batch_size,
            n_knots,
            dof,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn timeopt<'py>(
        &self,
        py: Python<'py>,
        controls: PyReadonlyArray3<'_, f32>,
        start: PyReadonlyArray2<'_, f32>,
        goal: PyReadonlyArray2<'_, f32>,
        start_velocity: Option<PyReadonlyArray2<'_, f32>>,
        start_acceleration: Option<PyReadonlyArray2<'_, f32>>,
        start_jerk: Option<PyReadonlyArray2<'_, f32>>,
        knot_dt: Option<PyReadonlyArray1<'_, f32>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (control_values, control_batch, control_knots, control_dof) = copy_3d(&controls);
        if (control_batch, control_knots, control_dof) != (self.batch_size, self.n_knots, self.dof)
        {
            return Err(value_error(
                "TrajectoryTimeOpt.timeopt",
                format!(
                    "controls must have shape ({}, {}, {}), got ({}, {}, {})",
                    self.batch_size,
                    self.n_knots,
                    self.dof,
                    control_batch,
                    control_knots,
                    control_dof
                ),
            ));
        }
        let (start_values, start_rows, start_cols) = copy_2d(&start);
        let (goal_values, goal_rows, goal_cols) = copy_2d(&goal);
        for (name, rows, cols) in [
            ("start", start_rows, start_cols),
            ("goal", goal_rows, goal_cols),
        ] {
            if (rows, cols) != (self.batch_size, self.dof) {
                return Err(value_error(
                    "TrajectoryTimeOpt.timeopt",
                    format!(
                        "{name} must have shape ({}, {}), got ({rows}, {cols})",
                        self.batch_size, self.dof
                    ),
                ));
            }
        }
        let derivative =
            |name: &str, array: Option<PyReadonlyArray2<'_, f32>>| -> PyResult<Option<Vec<f32>>> {
                match array {
                    None => Ok(None),
                    Some(field) => {
                        let (values, rows, cols) = copy_2d(&field);
                        if (rows, cols) != (self.batch_size, self.dof) {
                            return Err(value_error(
                                "TrajectoryTimeOpt.timeopt",
                                format!(
                                    "{name} must have shape ({}, {}), got ({rows}, {cols})",
                                    self.batch_size, self.dof
                                ),
                            ));
                        }
                        Ok(Some(values))
                    }
                }
            };
        let velocity = derivative("start_velocity", start_velocity)?;
        let acceleration = derivative("start_acceleration", start_acceleration)?;
        let jerk = derivative("start_jerk", start_jerk)?;
        let boundary = if velocity.is_some() || acceleration.is_some() || jerk.is_some() {
            let zeros = vec![0.0f32; self.batch_size * self.dof];
            let velocity = velocity.as_deref().unwrap_or(&zeros);
            let acceleration = acceleration.as_deref().unwrap_or(&zeros);
            let jerk = jerk.as_deref().unwrap_or(&zeros);
            Some(
                (0..self.batch_size * self.dof)
                    .map(|index| CoreBoundaryState {
                        position: start_values[index],
                        velocity: velocity[index],
                        acceleration: acceleration[index],
                        jerk: jerk[index],
                    })
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };
        let knot_dt = match knot_dt {
            None => None,
            Some(array) => {
                let values = copy_1d(&array);
                if values.len() != self.batch_size {
                    return Err(value_error(
                        "TrajectoryTimeOpt.timeopt",
                        format!(
                            "knot_dt must have shape ({},), got ({},)",
                            self.batch_size,
                            values.len()
                        ),
                    ));
                }
                Some(values)
            }
        };
        let controls = Tensor::new(&[self.batch_size, self.n_knots, self.dof], control_values)
            .map_err(|error| value_error("TrajectoryTimeOpt.timeopt.controls", error))?;
        let outcome = self
            .handle
            .with(py, "TrajectoryTimeOpt.timeopt", move |facade| {
                facade.timeopt(
                    &controls,
                    &start_values,
                    &goal_values,
                    boundary.as_deref(),
                    knot_dt.as_deref(),
                )
            });
        let result = outcome.map_err(|error| value_error("TrajectoryTimeOpt.timeopt", error))?;
        let result =
            result.map_err(|error| trajectory_error("TrajectoryTimeOpt.timeopt", error))?;
        result_dict(py, &result)
    }

    fn sample<'py>(
        &self,
        py: Python<'py>,
        times: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (values, rows, columns) = copy_2d(&times);
        if rows != self.batch_size || columns == 0 {
            return Err(value_error(
                "TrajectoryTimeOpt.sample",
                format!(
                    "times must have shape ({}, N) with N > 0, got ({rows}, {columns})",
                    self.batch_size
                ),
            ));
        }
        let times = Tensor::new(&[rows, columns], values)
            .map_err(|error| value_error("TrajectoryTimeOpt.sample.times", error))?;
        let outcome = self
            .handle
            .with(py, "TrajectoryTimeOpt.sample", move |facade| {
                facade.sample(&times)
            });
        let samples = outcome.map_err(|error| value_error("TrajectoryTimeOpt.sample", error))?;
        let samples =
            samples.map_err(|error| trajectory_error("TrajectoryTimeOpt.sample", error))?;
        samples_dict(py, &samples)
    }

    fn reset_cuda_graph(&self) {
        // Stage 1 captures no CUDA graph on the CPU reference path; reset is a no-op.
    }
}
