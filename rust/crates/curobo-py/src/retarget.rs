// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for `curobo-retarget`.
//!
//! [`NativeMotionRetargeter`] wraps [`curobo_retarget::MotionRetargeter`]'s
//! single-axis rotation mapping: source-link rotations are mapped to joint
//! values and unmapped joints hold the default positions. This is *not*
//! Python's global/local IK or MPC retargeting (T2/T26 divergence); the
//! Python facade labels the axis-mapping mode and rejects `use_mpc=True`.

use curobo_retarget::{MotionRetargeter, RetargetConfig, RetargetError, SequenceGoalToolPose};
use curobo_types::{GoalToolPose, JointState, Tensor};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{PyArray, PyArray1, PyReadonlyArray1, PyReadonlyArrayDyn};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error::{require_finite, value_error};

type PyArrayObject = Py<PyAny>;

fn retarget_error(context: &str, error: RetargetError) -> PyErr {
    value_error(context, error)
}

fn f32_array_dyn(py: Python<'_>, shape: &[usize], values: Vec<f32>) -> PyResult<PyArrayObject> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(|error| value_error("MotionRetargeter output", error))?;
    Ok(PyArray::from_owned_array(py, array).into_any().unbind())
}

fn tensor_from_array(value: PyReadonlyArrayDyn<'_, f32>, context: &str) -> PyResult<Tensor> {
    let view = value.as_array();
    let shape = view.shape().to_vec();
    let values: Vec<f32> = view.iter().copied().collect();
    require_finite(context, &values)?;
    Tensor::new(&shape, values).map_err(|error| value_error(context, error))
}

fn goal_from_arrays(
    tool_frames: Vec<String>,
    position: PyReadonlyArrayDyn<'_, f32>,
    quaternion: PyReadonlyArrayDyn<'_, f32>,
) -> PyResult<GoalToolPose> {
    let position = tensor_from_array(position, "MotionRetargeter.goal_tool_poses.position")?;
    let quaternion = tensor_from_array(quaternion, "MotionRetargeter.goal_tool_poses.quaternion")?;
    GoalToolPose::new(tool_frames, position, quaternion)
        .map_err(|error| value_error("MotionRetargeter.goal_tool_poses", error))
}

fn sequence_from_arrays(
    tool_frames: Vec<String>,
    position: PyReadonlyArrayDyn<'_, f32>,
    quaternion: PyReadonlyArrayDyn<'_, f32>,
) -> PyResult<SequenceGoalToolPose> {
    let position = tensor_from_array(position, "MotionRetargeter.tool_poses.position")?;
    let quaternion = tensor_from_array(quaternion, "MotionRetargeter.tool_poses.quaternion")?;
    SequenceGoalToolPose::new(tool_frames, position, quaternion)
        .map_err(|error| retarget_error("MotionRetargeter.tool_poses", error))
}

fn position_array(py: Python<'_>, state: &JointState) -> PyResult<PyArrayObject> {
    let tensor = state.position();
    f32_array_dyn(py, tensor.shape(), tensor.data().to_vec())
}

/// Single-axis rotation retargeter over `curobo-retarget`.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct NativeMotionRetargeter {
    inner: MotionRetargeter,
}

#[pymethods]
impl NativeMotionRetargeter {
    #[new]
    fn new(
        num_envs: usize,
        joint_names: Vec<String>,
        default_positions: PyReadonlyArray1<'_, f32>,
        position_tolerance: f32,
        orientation_tolerance: f32,
    ) -> PyResult<Self> {
        let values: Vec<f32> = default_positions.as_array().iter().copied().collect();
        let config = RetargetConfig {
            num_envs,
            joint_names,
            default_positions: values,
            mappings: Vec::new(),
            position_tolerance,
            orientation_tolerance,
        };
        let inner = MotionRetargeter::new(config)
            .map_err(|error| retarget_error("MotionRetargeter.config", error))?;
        Ok(Self { inner })
    }

    /// Algorithm mode exposed for labelling the T2/T26 divergence.
    fn mode(&self) -> &'static str {
        "axis_mapping"
    }

    /// Snapshot of the bound `RetargetConfig` fields.
    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let config = self.inner.config();
        let dictionary = PyDict::new(py);
        dictionary.set_item("mode", self.mode())?;
        dictionary.set_item("num_envs", config.num_envs)?;
        dictionary.set_item("joint_names", config.joint_names.clone())?;
        dictionary.set_item(
            "default_positions",
            PyArray1::from_vec(py, config.default_positions.clone()),
        )?;
        dictionary.set_item("position_tolerance", config.position_tolerance)?;
        dictionary.set_item("orientation_tolerance", config.orientation_tolerance)?;
        dictionary.set_item("mapping_count", config.mappings.len())?;
        Ok(dictionary)
    }

    fn joint_names(&self) -> Vec<String> {
        self.inner.joint_names().to_vec()
    }

    fn default_positions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_vec(py, self.inner.config().default_positions.clone())
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn solve_frame<'py>(
        &self,
        py: Python<'py>,
        tool_frames: Vec<String>,
        position: PyReadonlyArrayDyn<'py, f32>,
        quaternion: PyReadonlyArrayDyn<'py, f32>,
    ) -> PyResult<PyArrayObject> {
        let goal = goal_from_arrays(tool_frames, position, quaternion)?;
        let result = self
            .inner
            .solve_frame(&goal)
            .map_err(|error| retarget_error("MotionRetargeter.solve_frame", error))?;
        position_array(py, &result.joint_state)
    }

    fn solve_sequence<'py>(
        &self,
        py: Python<'py>,
        tool_frames: Vec<String>,
        position: PyReadonlyArrayDyn<'py, f32>,
        quaternion: PyReadonlyArrayDyn<'py, f32>,
    ) -> PyResult<PyArrayObject> {
        let sequence = sequence_from_arrays(tool_frames, position, quaternion)?;
        let result = self
            .inner
            .solve_sequence(&sequence)
            .map_err(|error| retarget_error("MotionRetargeter.solve_sequence", error))?;
        position_array(py, &result.joint_state)
    }
}
