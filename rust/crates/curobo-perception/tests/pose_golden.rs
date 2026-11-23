// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-1 goldens for rigid/articulated object geometry and pose detection.
//!
//! Oracle status: the Python pose-estimation suite (`pose_detector.py`,
//! `sdf_pose_detector.py`, `wp_mesh_sdf_alignment.py`, `optim_pose_lm.py`) needs
//! torch, warp, and a CUDA host, so Python-oracle parity is G3-blocked and is
//! never claimed here. These fixtures compare the shared refinement result
//! against a known synthetic sensor-to-object transform and assert the typed
//! degeneracy and convergence contracts.

use curobo_calibration::{ConvergenceStatus, IcpMode, Pose, TriangleMesh};
use curobo_perception::{
    ArticulatedLink, ArticulatedObject, ObjectJoint, PerceptionError, PoseDetector,
    PoseDetectorConfig, RigidObject,
};

mod pose_golden {
    use super::*;

    /// 1e-2 m, the shared refinement default `position_tolerance`.
    const POSITION_TOLERANCE: f32 = 1.0e-2;
    /// 5e-2 rad, the shared refinement default `rotation_tolerance`.
    const ROTATION_TOLERANCE: f32 = 5.0e-2;

    fn box_vertices(half: [f32; 3]) -> Vec<[f32; 3]> {
        let [x, y, z] = half;
        vec![
            [-x, -y, -z],
            [x, -y, -z],
            [x, y, -z],
            [-x, y, -z],
            [-x, -y, z],
            [x, -y, z],
            [x, y, z],
            [-x, y, z],
        ]
    }

    fn box_mesh(half: [f32; 3]) -> TriangleMesh {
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
        TriangleMesh::new(box_vertices(half), triangles).unwrap()
    }

    fn true_pose() -> Pose {
        let half_angle = 0.04_f32;
        Pose::new(
            [0.03, -0.02, 0.04],
            [half_angle.cos(), 0.0, 0.0, half_angle.sin()],
        )
        .unwrap()
    }

    fn distant_seed() -> Pose {
        let half_angle = 0.15_f32;
        Pose::new(
            [0.15, 0.1, -0.1],
            [half_angle.cos(), 0.0, half_angle.sin(), 0.0],
        )
        .unwrap()
    }

    fn translation_error(a: &Pose, b: &Pose) -> f32 {
        let delta = [
            a.translation[0] - b.translation[0],
            a.translation[1] - b.translation[1],
            a.translation[2] - b.translation[2],
        ];
        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt()
    }

    fn rotation_error(a: &Pose, b: &Pose) -> f32 {
        let dot: f32 = a
            .quaternion
            .iter()
            .zip(b.quaternion.iter())
            .map(|(first, second)| first * second)
            .sum();
        2.0 * dot.abs().min(1.0).acos()
    }

    fn observed_corners(model: &[[f32; 3]], truth: &Pose) -> Vec<[f32; 3]> {
        model
            .iter()
            .map(|point| truth.inverse_transform_point(*point))
            .collect()
    }

    fn observed_surface(
        object: &RigidObject,
        truth: &Pose,
        count: usize,
        seed: u64,
    ) -> Vec<[f32; 3]> {
        object
            .sample_surface_points(count, seed)
            .into_iter()
            .map(|point| truth.inverse_transform_point(point))
            .collect()
    }

    #[test]
    fn point_cloud_pose_error_within_tolerance() {
        let model = box_vertices([0.1, 0.06, 0.04]);
        let truth = true_pose();
        let observed = observed_corners(&model, &truth);
        let detector = PoseDetector::new(PoseDetectorConfig::default()).unwrap();
        let detection = detector
            .refine_point_cloud(
                &model,
                None,
                &observed,
                Pose::IDENTITY,
                IcpMode::PointToPoint,
            )
            .unwrap();
        assert_eq!(detection.status, ConvergenceStatus::Converged);
        assert!(translation_error(&detection.pose, &truth) < POSITION_TOLERANCE);
        assert!(rotation_error(&detection.pose, &truth) < ROTATION_TOLERANCE);
        assert!(detection.alignment_error < POSITION_TOLERANCE);
    }

    #[test]
    fn mesh_pose_error_within_tolerance() {
        let object = RigidObject::new("box", box_mesh([0.1, 0.06, 0.04]), Pose::IDENTITY);
        let truth = true_pose();
        let observed = observed_surface(&object, &truth, 200, 11);
        let detector = PoseDetector::new(PoseDetectorConfig::default()).unwrap();
        let detection = detector
            .refine_rigid_object(&object, &observed, Pose::IDENTITY, IcpMode::Seeded)
            .unwrap();
        assert!(
            detection.success,
            "refinement did not converge: {:?}",
            detection.status
        );
        assert!(translation_error(&detection.pose, &truth) < POSITION_TOLERANCE);
        assert!(rotation_error(&detection.pose, &truth) < ROTATION_TOLERANCE);
        assert!(detection.alignment_error < POSITION_TOLERANCE);
    }

    #[test]
    fn fewer_than_three_points_is_degenerate() {
        let model = box_vertices([0.1, 0.06, 0.04]);
        let object = RigidObject::new("box", box_mesh([0.1, 0.06, 0.04]), Pose::IDENTITY);
        let observed = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]];
        let detector = PoseDetector::new(PoseDetectorConfig::default()).unwrap();
        assert_eq!(
            detector
                .refine_point_cloud(
                    &model,
                    None,
                    &observed,
                    Pose::IDENTITY,
                    IcpMode::PointToPoint
                )
                .unwrap_err(),
            PerceptionError::Degenerate
        );
        assert_eq!(
            detector
                .refine_rigid_object(&object, &observed, Pose::IDENTITY, IcpMode::Seeded)
                .unwrap_err(),
            PerceptionError::Degenerate
        );
    }

    #[test]
    fn zero_budget_returns_typed_not_converged() {
        let config = PoseDetectorConfig {
            max_iterations: 0,
            ..PoseDetectorConfig::default()
        };
        let detector = PoseDetector::new(config).unwrap();
        let model = box_vertices([0.1, 0.06, 0.04]);
        let observed = observed_corners(&model, &true_pose());
        let detection = detector
            .refine_point_cloud(
                &model,
                None,
                &observed,
                Pose::IDENTITY,
                IcpMode::PointToPoint,
            )
            .unwrap();
        assert!(!detection.success);
        assert_eq!(detection.status, ConvergenceStatus::NotConverged);
        assert_eq!(detection.iterations, 0);
        assert_eq!(detection.pose, Pose::IDENTITY);

        let object = RigidObject::new("box", box_mesh([0.1, 0.06, 0.04]), Pose::IDENTITY);
        let observed = observed_surface(&object, &true_pose(), 200, 11);
        let detection = detector
            .refine_rigid_object(&object, &observed, Pose::IDENTITY, IcpMode::Seeded)
            .unwrap();
        assert!(!detection.success);
        assert_eq!(detection.status, ConvergenceStatus::NotConverged);
        assert_eq!(detection.iterations, 0);
    }

    #[test]
    fn tight_budget_reports_non_convergence_instead_of_success() {
        let config = PoseDetectorConfig {
            max_iterations: 1,
            ..PoseDetectorConfig::default()
        };
        let detector = PoseDetector::new(config).unwrap();
        let model = box_vertices([0.1, 0.06, 0.04]);
        let observed = observed_corners(&model, &distant_seed());
        let detection = detector
            .refine_point_cloud(
                &model,
                None,
                &observed,
                Pose::IDENTITY,
                IcpMode::PointToPoint,
            )
            .unwrap();
        assert!(!detection.success);
        assert!(matches!(
            detection.status,
            ConvergenceStatus::MaxIterations | ConvergenceStatus::Stalled
        ));
    }

    fn arm_chain() -> (ArticulatedObject, TriangleMesh, TriangleMesh) {
        let base_mesh = box_mesh([0.1, 0.1, 0.1]);
        let arm_mesh = box_mesh([0.1, 0.02, 0.02]);
        let limit = std::f32::consts::FRAC_PI_2;
        let joint = ObjectJoint::new(
            "shoulder",
            [0.0, 0.0, 1.0],
            Pose::new([0.1, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]).unwrap(),
            [-limit, limit],
        )
        .unwrap();
        let object = ArticulatedObject::new(
            "arm",
            Pose::IDENTITY,
            vec![
                ArticulatedLink::new("base", base_mesh.clone()),
                ArticulatedLink::new("forearm", arm_mesh.clone()),
            ],
            vec![joint],
        )
        .unwrap();
        (object, base_mesh, arm_mesh)
    }

    fn assert_samples_on_links(
        object: &ArticulatedObject,
        base_mesh: &TriangleMesh,
        arm_mesh: &TriangleMesh,
    ) {
        let samples = object.sample_surface_points(64, 5);
        assert_eq!(samples.len(), 64);
        for (index, sample) in samples.iter().enumerate() {
            let (link, mesh) = if index < 32 {
                (0, base_mesh)
            } else {
                (1, arm_mesh)
            };
            let local = object
                .link_pose(link)
                .unwrap()
                .inverse_transform_point(*sample);
            let (distance, _) = mesh.distance_and_gradient(local).unwrap();
            assert!(
                distance < 1.0e-5,
                "sample {index} is {distance} m off link {link}"
            );
        }
    }

    #[test]
    fn articulated_zero_angle_applies_joint_origins() {
        let (object, base_mesh, arm_mesh) = arm_chain();
        assert_eq!(object.joint_angles(), &[0.0]);
        let poses = object.link_poses();
        assert_eq!(poses[0], Pose::IDENTITY);
        assert!((poses[1].translation[0] - 0.1).abs() < 1.0e-6);
        assert!(poses[1].translation[1].abs() < 1.0e-6);
        assert!(poses[1].translation[2].abs() < 1.0e-6);
        assert!(rotation_error(&poses[1], &Pose::IDENTITY) < 1.0e-6);
        assert_samples_on_links(&object, &base_mesh, &arm_mesh);
    }

    #[test]
    fn articulated_geometry_follows_joint_values() {
        let (mut object, base_mesh, arm_mesh) = arm_chain();
        let limit = std::f32::consts::FRAC_PI_2;
        object.set_joint_angles(&[limit]).unwrap();
        let forearm = object.link_pose(1).unwrap();
        assert!((forearm.translation[0] - 0.1).abs() < 1.0e-6);
        let tip = forearm.transform_point([1.0, 0.0, 0.0]);
        assert!((tip[0] - 0.1).abs() < 1.0e-5);
        assert!((tip[1] - 1.0).abs() < 1.0e-5);
        assert_samples_on_links(&object, &base_mesh, &arm_mesh);
        assert_eq!(object.dof(), 1);
        assert_eq!(object.joint_names().collect::<Vec<_>>(), vec!["shoulder"]);
        assert!(object.set_joint_angles(&[2.0 * limit]).is_err());
    }
}
