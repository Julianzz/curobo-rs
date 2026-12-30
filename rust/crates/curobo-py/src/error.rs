// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt::Display;

use curobo_core::{Quat, Se3, Vec3};
use pyo3::{PyErr, PyResult, exceptions::PyValueError};

pub(crate) fn value_error(context: &str, error: impl Display) -> PyErr {
    PyValueError::new_err(format!("curobo_py: {context}: {error}"))
}

pub(crate) fn require_finite(name: &str, values: &[f32]) -> PyResult<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "curobo_py: {name} contains a non-finite value"
        )));
    }
    Ok(())
}

pub(crate) fn pose_to_se3(name: &str, pose: [f32; 7]) -> PyResult<Se3> {
    require_finite(name, &pose)?;
    // Parity with Python `validate_obstacle_pose`: a raw seven-value pose whose
    // quaternion norm is at or below 1e-6 is a caller error. `Se3` construction
    // renormalizes above 1e-7, so only this raw front door can reject the
    // 1e-7..=1e-6 band that upstream rejects.
    curobo_collision::Scene::validate_obstacle_pose(name, pose)
        .map_err(|error| value_error("pose quaternion", error))?;
    let translation = Vec3::from_array([pose[0], pose[1], pose[2]])
        .map_err(|error| value_error("pose translation", error))?;
    let rotation = Quat::from_array([pose[3], pose[4], pose[5], pose[6]])
        .map_err(|error| value_error("pose wxyz quaternion", error))?;
    Se3::from_position_quaternion(translation, rotation)
        .map_err(|error| value_error("pose frame", error))
}
