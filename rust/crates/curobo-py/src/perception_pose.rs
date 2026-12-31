// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for pose detection over `curobo-perception`.
//!
//! [`PerceptionPoseDetector`] wraps one reusable
//! [`curobo_perception::PoseDetector`] and exposes seeded point-cloud
//! refinement. Seeds and returned poses use the `curobo_perception`
//! convention: the pose maps observed/sensor points into the model frame. The
//! Python `PoseDetector` facade inverts it to the Python detection-result
//! convention (model frame into the observed frame).
//!
//! SDF pose detection is not implemented here; `curobo_perception` only
//! carries raycast TSDF camera-pose refinement, which is not an SDF object
//! detector. The Python facade registers `SDFPoseDetector` and
//! `SDFDetectorCfg` as explicitly unsupported instead of wrapping raycast
//! refinement as SDF pose detection.

use curobo_calibration::{ConvergenceStatus, IcpMode, Pose as CalibrationPose};
use curobo_perception::{PerceptionError, PoseDetector, PoseDetectorConfig};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error::value_error;

type RefineOutput<'py> = (Bound<'py, PyArray1<f32>>, bool, String, usize, f32);

fn array2_rows(array: &PyReadonlyArray2<'_, f32>, context: &str) -> PyResult<Vec<[f32; 3]>> {
    let view = array.as_array();
    let shape = view.shape();
    if shape[1] != 3 {
        return Err(value_error(
            context,
            format!("expected shape (N, 3), got ({}, {})", shape[0], shape[1]),
        ));
    }
    let mut rows = Vec::with_capacity(shape[0]);
    for row in view.rows() {
        let point = [row[0], row[1], row[2]];
        if point.iter().any(|value| !value.is_finite()) {
            return Err(value_error(
                context,
                "array must contain only finite values",
            ));
        }
        rows.push(point);
    }
    Ok(rows)
}

fn vector(array: &PyReadonlyArray1<'_, f32>, expected: usize, context: &str) -> PyResult<Vec<f32>> {
    let view = array.as_array();
    if view.len() != expected {
        return Err(value_error(
            context,
            format!("expected {expected} values, got {}", view.len()),
        ));
    }
    let values: Vec<f32> = view.iter().copied().collect();
    if values.iter().any(|value| !value.is_finite()) {
        return Err(value_error(
            context,
            "array must contain only finite values",
        ));
    }
    Ok(values)
}

fn status_name(status: ConvergenceStatus) -> &'static str {
    match status {
        ConvergenceStatus::Converged => "converged",
        ConvergenceStatus::MaxIterations => "max_iterations",
        ConvergenceStatus::Stalled => "stalled",
        ConvergenceStatus::NotConverged => "not_converged",
    }
}

fn pose_vector(pose: &CalibrationPose) -> Vec<f32> {
    [
        pose.translation[0],
        pose.translation[1],
        pose.translation[2],
        pose.quaternion[0],
        pose.quaternion[1],
        pose.quaternion[2],
        pose.quaternion[3],
    ]
    .to_vec()
}

/// Seeded point-cloud pose detector over `curobo-perception`.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct PerceptionPoseDetector {
    detector: PoseDetector,
}

#[pymethods]
impl PerceptionPoseDetector {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_iterations: usize,
        position_tolerance: f32,
        rotation_tolerance: f32,
        huber_delta: f32,
        mesh_huber_delta: f32,
        max_correspondence_distance: f32,
        minimum_valid_ratio: f32,
    ) -> PyResult<Self> {
        let config = PoseDetectorConfig {
            max_iterations,
            position_tolerance,
            rotation_tolerance,
            huber_delta,
            mesh_huber_delta,
            max_correspondence_distance,
            minimum_valid_ratio,
        };
        let detector =
            PoseDetector::new(config).map_err(|error| value_error("PoseDetector", error))?;
        Ok(Self { detector })
    }

    /// Return the refinement policy this detector was built with.
    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let config = self.detector.config();
        let values = PyDict::new(py);
        values.set_item("max_iterations", config.max_iterations)?;
        values.set_item("position_tolerance", config.position_tolerance)?;
        values.set_item("rotation_tolerance", config.rotation_tolerance)?;
        values.set_item("huber_delta", config.huber_delta)?;
        values.set_item("mesh_huber_delta", config.mesh_huber_delta)?;
        values.set_item(
            "max_correspondence_distance",
            config.max_correspondence_distance,
        )?;
        values.set_item("minimum_valid_ratio", config.minimum_valid_ratio)?;
        Ok(values)
    }

    /// Refine a seed that maps observed points into the model frame.
    ///
    /// Returns `(pose [7] as xyz+wxyz, success, status, iterations,
    /// alignment_error)`. A degenerate correspondence set returns the seed pose
    /// with `success=False`, status `"degenerate"`, zero iterations, and
    /// infinite error instead of raising.
    fn refine_point_cloud<'py>(
        &self,
        py: Python<'py>,
        model_points: PyReadonlyArray2<'_, f32>,
        model_normals: Option<PyReadonlyArray2<'_, f32>>,
        observed_points: PyReadonlyArray2<'_, f32>,
        seed_position: PyReadonlyArray1<'_, f32>,
        seed_quaternion: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<RefineOutput<'py>> {
        let model = array2_rows(&model_points, "PoseDetector.model_points")?;
        let normals = match model_normals.as_ref() {
            Some(normals) => Some(array2_rows(normals, "PoseDetector.model_normals")?),
            None => None,
        };
        if let Some(normals) = normals.as_ref()
            && normals.len() != model.len()
        {
            return Err(value_error(
                "PoseDetector.model_normals",
                format!(
                    "normal count {} does not match model point count {}",
                    normals.len(),
                    model.len()
                ),
            ));
        }
        let observed = array2_rows(&observed_points, "PoseDetector.observed_points")?;
        let position = vector(&seed_position, 3, "PoseDetector.seed_position")?;
        let quaternion = vector(&seed_quaternion, 4, "PoseDetector.seed_quaternion")?;
        let seed = CalibrationPose::new(
            [position[0], position[1], position[2]],
            [quaternion[0], quaternion[1], quaternion[2], quaternion[3]],
        )
        .map_err(|error| value_error("PoseDetector.seed", error))?;
        match self.detector.refine_point_cloud(
            &model,
            normals.as_deref(),
            &observed,
            seed,
            IcpMode::Seeded,
        ) {
            Ok(detection) => Ok((
                PyArray1::from_vec(py, pose_vector(&detection.pose)),
                detection.success,
                status_name(detection.status).to_owned(),
                detection.iterations,
                detection.alignment_error,
            )),
            Err(PerceptionError::Degenerate) => Ok((
                PyArray1::from_vec(py, pose_vector(&seed)),
                false,
                "degenerate".to_owned(),
                0,
                f32::INFINITY,
            )),
            Err(error) => Err(value_error("PoseDetector", error)),
        }
    }
}
