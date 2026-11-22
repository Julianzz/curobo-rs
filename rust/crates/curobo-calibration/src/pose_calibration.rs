// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public pose-calibration wrapper over the shared T60 refinement engine.
//!
//! This module only forwards to [`refine_icp`] and [`refine_mesh_distance`];
//! it owns no second optimizer. Python-oracle parity stays G3-blocked.

use crate::error::CalibrationError;
use crate::pose::Pose;
use crate::refinement::{
    IcpInput, IcpMode, MeshRefinementInput, RefinementConfig, RefinementResult, refine_icp,
    refine_mesh_distance,
};

/// Sensor-to-base pose calibration built once and reused across estimates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoseCalibrator {
    config: RefinementConfig,
}

impl Default for PoseCalibrator {
    fn default() -> Self {
        Self::new(RefinementConfig::default())
    }
}

impl PoseCalibrator {
    /// Bind a refinement policy; validation occurs in the shared entry points.
    pub fn new(config: RefinementConfig) -> Self {
        Self { config }
    }

    /// Refinement policy forwarded to T60 on every call.
    pub fn config(&self) -> &RefinementConfig {
        &self.config
    }

    /// Refine a pose from point-cloud ICP with Huber-weighted residuals.
    pub fn calibrate_icp(
        &self,
        seed: Pose,
        input: &IcpInput,
        mode: IcpMode,
    ) -> Result<RefinementResult, CalibrationError> {
        refine_icp(seed, input, mode, &self.config)
    }

    /// Refine a pose from point-to-mesh distances with Huber-weighted residuals.
    pub fn calibrate_mesh(
        &self,
        seed: Pose,
        input: &MeshRefinementInput<'_>,
        mode: IcpMode,
    ) -> Result<RefinementResult, CalibrationError> {
        refine_mesh_distance(seed, input, mode, &self.config)
    }
}

#[cfg(test)]
mod calibration_golden {
    use super::*;
    use crate::mesh::TriangleMesh;
    use crate::refinement::ConvergenceStatus;

    // fine_distance: cpp_runtime/robot/include/curobo_robot_runtime/pose_calibration.h:23.
    const POSITION_TOLERANCE: f32 = 0.01;
    // orientation_tolerance: curobo/_src/motion/motion_retargeter_cfg.py:67.
    const ROTATION_TOLERANCE: f32 = 0.05;

    fn true_pose() -> Pose {
        let half_angle = 0.04_f32;
        Pose::new(
            [0.02, -0.01, 0.015],
            [half_angle.cos(), 0.0, 0.0, half_angle.sin()],
        )
        .expect("true pose")
    }

    fn seed_pose() -> Pose {
        Pose::new([0.05, 0.02, -0.01], [1.0, 0.0, 0.0, 0.0]).expect("seed pose")
    }

    fn cube_vertices() -> Vec<[f32; 3]> {
        let s = 0.1_f32;
        vec![
            [-s, -s, -s],
            [s, -s, -s],
            [s, s, -s],
            [-s, s, -s],
            [-s, -s, s],
            [s, -s, s],
            [s, s, s],
            [-s, s, s],
        ]
    }

    fn cube_triangles() -> Vec<[usize; 3]> {
        vec![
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
        ]
    }

    fn cube_mesh() -> TriangleMesh {
        TriangleMesh::new(cube_vertices(), cube_triangles()).expect("cube mesh")
    }

    fn synthetic_cloud() -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let vertices = cube_vertices();
        let mut target = Vec::new();
        for triangle in cube_triangles() {
            let a = vertices[triangle[0]];
            let b = vertices[triangle[1]];
            let c = vertices[triangle[2]];
            for (u, v) in [(0.2_f32, 0.3_f32), (0.45, 0.2), (0.25, 0.5)] {
                target.push([
                    a[0] + (b[0] - a[0]) * u + (c[0] - a[0]) * v,
                    a[1] + (b[1] - a[1]) * u + (c[1] - a[1]) * v,
                    a[2] + (b[2] - a[2]) * u + (c[2] - a[2]) * v,
                ]);
            }
        }
        let source = target
            .iter()
            .map(|point| true_pose().inverse_transform_point(*point))
            .collect();
        (source, target)
    }

    fn assert_pose_close(result: &RefinementResult, expected: Pose) {
        assert!(result.success, "refinement failed: {:?}", result.status);
        let delta = [
            result.pose.translation[0] - expected.translation[0],
            result.pose.translation[1] - expected.translation[1],
            result.pose.translation[2] - expected.translation[2],
        ];
        let translation_error =
            (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        assert!(
            translation_error <= POSITION_TOLERANCE,
            "translation error {translation_error} exceeds {POSITION_TOLERANCE}"
        );
        let q = expected.quaternion;
        let r = result.pose.quaternion;
        let dot = q[0] * r[0] + q[1] * r[1] + q[2] * r[2] + q[3] * r[3];
        let angle = 2.0 * dot.abs().clamp(-1.0, 1.0).acos();
        assert!(
            angle <= ROTATION_TOLERANCE,
            "rotation error {angle} exceeds {ROTATION_TOLERANCE}"
        );
    }

    #[test]
    fn calibration_golden_icp_wrapper_recovers_pose() {
        let (source, target) = synthetic_cloud();
        let input = IcpInput {
            source,
            target,
            target_normals: None,
            max_correspondence_distance: 0.2,
        };
        let calibrator = PoseCalibrator::default();
        for mode in [IcpMode::PointToPoint, IcpMode::Global, IcpMode::Seeded] {
            let result = calibrator
                .calibrate_icp(seed_pose(), &input, mode)
                .expect("ICP calibration");
            assert_pose_close(&result, true_pose());
        }
        assert_eq!(calibrator.config().huber_delta, 0.02);
    }

    #[test]
    fn calibration_golden_mesh_wrapper_recovers_pose() {
        let (source, _) = synthetic_cloud();
        let mesh = cube_mesh();
        let input = MeshRefinementInput {
            points: &source,
            mesh: &mesh,
            max_distance: 0.2,
        };
        let result = PoseCalibrator::default()
            .calibrate_mesh(seed_pose(), &input, IcpMode::Seeded)
            .expect("mesh calibration");
        assert_pose_close(&result, true_pose());
    }

    #[test]
    fn calibration_golden_fewer_than_three_points_is_degenerate() {
        let input = IcpInput {
            source: vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
            target: vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
            target_normals: None,
            max_correspondence_distance: 0.2,
        };
        let error = PoseCalibrator::default()
            .calibrate_icp(Pose::IDENTITY, &input, IcpMode::PointToPoint)
            .expect_err("two points must be rejected");
        assert_eq!(error, CalibrationError::Degenerate);
    }

    #[test]
    fn calibration_golden_empty_mesh_is_typed_error() {
        let mesh = TriangleMesh::new(Vec::new(), Vec::new()).expect("empty mesh value");
        let points = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];
        let input = MeshRefinementInput {
            points: &points,
            mesh: &mesh,
            max_distance: 0.2,
        };
        let error = PoseCalibrator::default()
            .calibrate_mesh(Pose::IDENTITY, &input, IcpMode::Global)
            .expect_err("empty mesh must be rejected");
        assert_eq!(error, CalibrationError::EmptyMesh);
    }

    #[test]
    fn calibration_golden_zero_budget_reports_not_converged() {
        let config = RefinementConfig {
            max_iterations: 0,
            huber_delta: 0.01,
            mesh_huber_delta: 0.02,
            ..RefinementConfig::default()
        };
        let calibrator = PoseCalibrator::new(config);
        let (source, target) = synthetic_cloud();
        let input = IcpInput {
            source,
            target,
            target_normals: None,
            max_correspondence_distance: 0.2,
        };
        let result = calibrator
            .calibrate_icp(seed_pose(), &input, IcpMode::PointToPoint)
            .expect("zero-budget result");
        assert_eq!(result.status, ConvergenceStatus::NotConverged);
        assert!(!result.success);
        assert_eq!(result.pose, seed_pose());
        assert_eq!(calibrator.config().huber_delta, 0.01);
        assert_eq!(calibrator.config().mesh_huber_delta, 0.02);
    }
}
