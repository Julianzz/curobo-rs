// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pose detection over the shared `curobo-calibration` refinement.
//!
//! Rust counterpart of `curobo/_src/perception/pose_estimation/pose_detector.py`
//! (`DetectorCfg`, `PoseDetector`), `detection_result.py` (`DetectionResult`),
//! and the `optim_pose_lm.py` alignment entry points. The ICP and mesh-distance
//! Levenberg-Marquardt solve is owned by `curobo-calibration` (T60); this module
//! only adapts object geometry and observed points to it and reports its
//! convergence contract unchanged.
//!
//! The refined pose maps sensor-frame observations into the model frame, which
//! is the Python `DetectionResult.pose` camera-to-object convention.
//!
//! The adapter copies its slices into the owned [`IcpInput`] the shared
//! refinement takes; that allocation happens per detection call, not per frame.

use curobo_calibration::{
    CalibrationError, IcpInput, IcpMode, MeshRefinementInput, Pose, RefinementConfig,
    RefinementResult, TriangleMesh, refine_icp, refine_mesh_distance,
};

use crate::error::{PerceptionError, Result};
use crate::geometry_object::RigidObject;

pub use curobo_calibration::ConvergenceStatus;

/// Convergence and robustness policy for one [`PoseDetector`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoseDetectorConfig {
    /// LM iteration budget; zero yields a typed non-converged result.
    pub max_iterations: usize,
    /// Translation step threshold in metres.
    pub position_tolerance: f32,
    /// Rotation step threshold in radians.
    pub rotation_tolerance: f32,
    /// Huber threshold for point residuals in metres.
    pub huber_delta: f32,
    /// Huber threshold for mesh-distance residuals in metres.
    pub mesh_huber_delta: f32,
    /// Correspondence rejection radius for seeded ICP and mesh refinement.
    pub max_correspondence_distance: f32,
    /// Minimum fraction of measurements that must stay valid.
    pub minimum_valid_ratio: f32,
}

impl Default for PoseDetectorConfig {
    fn default() -> Self {
        Self {
            max_iterations: 50,
            position_tolerance: 0.01,
            rotation_tolerance: 0.05,
            huber_delta: 0.02,
            mesh_huber_delta: 0.1,
            max_correspondence_distance: 0.2,
            minimum_valid_ratio: 0.1,
        }
    }
}

impl PoseDetectorConfig {
    /// The shared refinement policy these settings select.
    #[must_use]
    pub fn refinement_config(&self) -> RefinementConfig {
        RefinementConfig {
            max_iterations: self.max_iterations,
            position_tolerance: self.position_tolerance,
            rotation_tolerance: self.rotation_tolerance,
            huber_delta: self.huber_delta,
            mesh_huber_delta: self.mesh_huber_delta,
            max_correspondence_distance: self.max_correspondence_distance,
            minimum_valid_ratio: self.minimum_valid_ratio,
            ..RefinementConfig::default()
        }
    }

    fn validate(&self) -> Result<()> {
        let values = [
            self.position_tolerance,
            self.rotation_tolerance,
            self.huber_delta,
            self.mesh_huber_delta,
            self.max_correspondence_distance,
            self.minimum_valid_ratio,
        ];
        if values
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
            || self.minimum_valid_ratio > 1.0
        {
            return Err(PerceptionError::InvalidConfig);
        }
        Ok(())
    }
}

/// Outcome of one pose detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoseDetection {
    /// Sensor-to-model pose; maps observed points onto the model mesh.
    pub pose: Pose,
    /// True only when `status` is [`ConvergenceStatus::Converged`].
    pub success: bool,
    /// Typed termination reason; never hidden.
    pub status: ConvergenceStatus,
    /// Accepted outer LM iterations.
    pub iterations: usize,
    /// RMS alignment residual of the accepted solution in metres.
    pub alignment_error: f32,
}

/// Stateless pose detector; geometry and observations are caller-owned.
#[derive(Debug, Clone, Copy)]
pub struct PoseDetector {
    config: PoseDetectorConfig,
}

impl PoseDetector {
    /// Builds a detector, rejecting an unusable policy.
    ///
    /// # Errors
    ///
    /// Returns [`PerceptionError::InvalidConfig`] for a zero, negative,
    /// non-finite, or out-of-range setting.
    pub fn new(config: PoseDetectorConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the policy this detector was built with.
    #[must_use]
    pub fn config(&self) -> &PoseDetectorConfig {
        &self.config
    }

    /// Refines `seed` so `model_points` (model frame) align with `observed`
    /// (sensor frame).
    ///
    /// `model_normals` are required by [`IcpMode::PointToPlane`] and indexed like
    /// `model_points`.
    ///
    /// # Errors
    ///
    /// Returns [`PerceptionError::Degenerate`] for fewer than three observed or
    /// model points, or when the shared refinement rejects the measurement set;
    /// [`PerceptionError::InvalidShape`] for non-finite or mismatched arrays;
    /// [`PerceptionError::InvalidConfig`] for an invalid policy.
    pub fn refine_point_cloud(
        &self,
        model_points: &[[f32; 3]],
        model_normals: Option<&[[f32; 3]]>,
        observed: &[[f32; 3]],
        seed: Pose,
        mode: IcpMode,
    ) -> Result<PoseDetection> {
        check_observed(observed)?;
        if model_points.len() < 3 {
            return Err(PerceptionError::Degenerate);
        }
        if model_normals.is_some_and(|normals| normals.len() != model_points.len()) {
            return Err(PerceptionError::InvalidShape);
        }
        let input = IcpInput {
            source: observed.to_vec(),
            target: model_points.to_vec(),
            target_normals: model_normals.map(|normals| normals.to_vec()),
            max_correspondence_distance: self.config.max_correspondence_distance,
        };
        refine_icp(seed, &input, mode, &self.config.refinement_config())
            .map(detection_from)
            .map_err(map_calibration_error)
    }

    /// Refines `seed` so `observed` (sensor frame) aligns with `mesh` (model
    /// frame) using the shared mesh-distance refinement.
    ///
    /// # Errors
    ///
    /// Returns [`PerceptionError::Degenerate`] for fewer than three observed
    /// points or a measurement set the shared refinement rejects,
    /// [`PerceptionError::EmptyMesh`] for a triangle-less mesh,
    /// [`PerceptionError::InvalidShape`] for non-finite arrays, and
    /// [`PerceptionError::InvalidConfig`] for an invalid policy.
    pub fn refine_mesh(
        &self,
        mesh: &TriangleMesh,
        observed: &[[f32; 3]],
        seed: Pose,
        mode: IcpMode,
    ) -> Result<PoseDetection> {
        check_observed(observed)?;
        let input = MeshRefinementInput {
            points: observed,
            mesh,
            max_distance: self.config.max_correspondence_distance,
        };
        refine_mesh_distance(seed, &input, mode, &self.config.refinement_config())
            .map(detection_from)
            .map_err(map_calibration_error)
    }

    /// Refines a rigid object's pose against a sensor-frame observation.
    ///
    /// # Errors
    ///
    /// Same contract as [`Self::refine_mesh`].
    pub fn refine_rigid_object(
        &self,
        object: &RigidObject,
        observed: &[[f32; 3]],
        seed: Pose,
        mode: IcpMode,
    ) -> Result<PoseDetection> {
        self.refine_mesh(object.mesh(), observed, seed, mode)
    }
}

fn check_observed(observed: &[[f32; 3]]) -> Result<()> {
    if observed.len() < 3 {
        return Err(PerceptionError::Degenerate);
    }
    if observed.iter().flatten().any(|value| !value.is_finite()) {
        return Err(PerceptionError::InvalidShape);
    }
    Ok(())
}

fn detection_from(result: RefinementResult) -> PoseDetection {
    PoseDetection {
        pose: result.pose,
        success: result.success,
        status: result.status,
        iterations: result.iterations,
        alignment_error: result.final_error,
    }
}

fn map_calibration_error(error: CalibrationError) -> PerceptionError {
    match error {
        CalibrationError::Degenerate => PerceptionError::Degenerate,
        CalibrationError::EmptyMesh => PerceptionError::EmptyMesh,
        CalibrationError::NonFiniteInput => PerceptionError::InvalidShape,
        CalibrationError::InvalidConfig => PerceptionError::InvalidConfig,
        CalibrationError::InvalidIndex => PerceptionError::InvalidShape,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_mesh() -> TriangleMesh {
        let half = [0.1, 0.06, 0.04];
        let [x, y, z] = half;
        let vertices = vec![
            [-x, -y, -z],
            [x, -y, -z],
            [x, y, -z],
            [-x, y, -z],
            [-x, -y, z],
            [x, -y, z],
            [x, y, z],
            [-x, y, z],
        ];
        let triangles = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        TriangleMesh::new(vertices, triangles).unwrap()
    }

    #[test]
    fn detector_pose_defaults_mirror_the_python_detector() {
        let config = PoseDetectorConfig::default();
        assert_eq!(config.max_iterations, 50);
        assert_eq!(config.huber_delta, 0.02);
        assert_eq!(config.position_tolerance, 0.01);
        assert_eq!(config.rotation_tolerance, 0.05);
        let shared = config.refinement_config();
        assert_eq!(shared.max_iterations, 50);
        assert_eq!(shared.huber_delta, 0.02);
        assert_eq!(shared.mesh_huber_delta, 0.1);
    }

    #[test]
    fn detector_pose_rejects_an_invalid_policy() {
        let config = PoseDetectorConfig {
            rotation_tolerance: 0.0,
            ..PoseDetectorConfig::default()
        };
        assert_eq!(
            PoseDetector::new(config).unwrap_err(),
            PerceptionError::InvalidConfig
        );
        let config = PoseDetectorConfig {
            minimum_valid_ratio: 1.5,
            ..PoseDetectorConfig::default()
        };
        assert_eq!(
            PoseDetector::new(config).unwrap_err(),
            PerceptionError::InvalidConfig
        );
    }

    #[test]
    fn detector_pose_maps_two_observed_points_to_degenerate() {
        let detector = PoseDetector::new(PoseDetectorConfig::default()).unwrap();
        let mesh = box_mesh();
        let observed = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]];
        assert_eq!(
            detector
                .refine_mesh(&mesh, &observed, Pose::IDENTITY, IcpMode::Seeded)
                .unwrap_err(),
            PerceptionError::Degenerate
        );
    }

    #[test]
    fn detector_pose_maps_a_triangle_less_mesh_to_empty_mesh() {
        let detector = PoseDetector::new(PoseDetectorConfig::default()).unwrap();
        let empty = TriangleMesh::new(vec![[0.0; 3]], vec![]).unwrap();
        let observed = [[0.0; 3], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];
        assert_eq!(
            detector
                .refine_mesh(&empty, &observed, Pose::IDENTITY, IcpMode::Seeded)
                .unwrap_err(),
            PerceptionError::EmptyMesh
        );
    }

    #[test]
    fn detector_pose_validates_normal_count_and_finiteness() {
        let detector = PoseDetector::new(PoseDetectorConfig::default()).unwrap();
        let model = box_mesh().vertices().to_vec();
        let observed = [[0.0; 3], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];
        let short_normals = [[0.0, 0.0, 1.0]; 3];
        assert_eq!(
            detector
                .refine_point_cloud(
                    &model,
                    Some(&short_normals),
                    &observed,
                    Pose::IDENTITY,
                    IcpMode::PointToPlane,
                )
                .unwrap_err(),
            PerceptionError::InvalidShape
        );
        let non_finite = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [f32::NAN, 0.1, 0.0]];
        assert_eq!(
            detector
                .refine_point_cloud(
                    &model,
                    None,
                    &non_finite,
                    Pose::IDENTITY,
                    IcpMode::PointToPoint,
                )
                .unwrap_err(),
            PerceptionError::InvalidShape
        );
    }
}
