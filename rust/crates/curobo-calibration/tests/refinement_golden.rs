// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Golden refinement fixtures against a deterministic synthetic cube.

use curobo_calibration::{
    CalibrationError, ConvergenceStatus, Correspondence, IcpInput, IcpMode, MeshRefinementInput,
    Pose, RefinementConfig, RefinementResult, TriangleMesh, refine_correspondences, refine_icp,
    refine_mesh_distance,
};

mod refinement_golden {
    use super::*;

    /// 1e-2 m from `cpp_runtime/source/robot/robot.h:23`.
    const POSITION_TOLERANCE: f32 = 0.01;
    /// 5e-2 rad from `curobo/util/retarget/motion_retargeter_cfg.py:67`.
    const ROTATION_TOLERANCE: f32 = 0.05;

    type Cloud = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 3]>);

    fn true_pose() -> Pose {
        let half_angle = 0.04_f32;
        Pose::new(
            [0.02, -0.01, 0.015],
            [half_angle.cos(), 0.0, 0.0, half_angle.sin()],
        )
        .unwrap()
    }

    fn seed_pose() -> Pose {
        Pose::new([0.05, 0.02, -0.01], [1.0, 0.0, 0.0, 0.0]).unwrap()
    }

    fn cube_vertices() -> Vec<[f32; 3]> {
        let s = 0.1_f32;
        [
            [-s, -s, -s],
            [s, -s, -s],
            [s, s, -s],
            [-s, s, -s],
            [-s, -s, s],
            [s, -s, s],
            [s, s, s],
            [-s, s, s],
        ]
        .to_vec()
    }

    fn cube_triangles() -> Vec<[usize; 3]> {
        [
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
        .to_vec()
    }

    fn normalize(v: [f32; 3]) -> [f32; 3] {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    }

    fn cube_mesh() -> TriangleMesh {
        TriangleMesh::new(cube_vertices(), cube_triangles()).unwrap()
    }

    fn synthetic_cloud() -> Cloud {
        let vertices = cube_vertices();
        let mut target = Vec::new();
        let mut normals = Vec::new();
        for tri in cube_triangles() {
            let a = vertices[tri[0]];
            let b = vertices[tri[1]];
            let c = vertices[tri[2]];
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let normal = normalize([
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ]);
            for (u, v) in [(0.2_f32, 0.3_f32), (0.45, 0.2), (0.25, 0.5)] {
                target.push([
                    a[0] + ab[0] * u + ac[0] * v,
                    a[1] + ab[1] * u + ac[1] * v,
                    a[2] + ab[2] * u + ac[2] * v,
                ]);
                normals.push(normal);
            }
        }
        let pose = true_pose();
        let source = target
            .iter()
            .map(|p| pose.inverse_transform_point(*p))
            .collect();
        (source, target, normals)
    }

    fn assert_pose_close(result: &RefinementResult, expected: Pose) {
        assert!(result.success, "refinement failed: {:?}", result.status);
        let d = [
            result.pose.translation[0] - expected.translation[0],
            result.pose.translation[1] - expected.translation[1],
            result.pose.translation[2] - expected.translation[2],
        ];
        let translation_error = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        assert!(
            translation_error <= POSITION_TOLERANCE,
            "translation error {translation_error} exceeds {POSITION_TOLERANCE}"
        );
        let qe = expected.quaternion;
        let qr = result.pose.quaternion;
        let w = qe[0] * qr[0] + qe[1] * qr[1] + qe[2] * qr[2] + qe[3] * qr[3];
        let angle = 2.0 * w.abs().clamp(-1.0, 1.0).acos();
        assert!(
            angle <= ROTATION_TOLERANCE,
            "rotation error {angle} exceeds {ROTATION_TOLERANCE}"
        );
    }

    #[test]
    fn refinement_golden_point_to_plane_recovers_pose() {
        let (source, target, normals) = synthetic_cloud();
        let input = IcpInput {
            source,
            target,
            target_normals: Some(normals),
            max_correspondence_distance: 0.2,
        };
        let result = refine_icp(
            seed_pose(),
            &input,
            IcpMode::PointToPlane,
            &RefinementConfig::default(),
        )
        .unwrap();
        assert_pose_close(&result, true_pose());
        assert!(result.iterations > 0);
    }

    #[test]
    fn refinement_golden_point_to_point_recovers_pose() {
        let (source, target, _) = synthetic_cloud();
        let input = IcpInput {
            source,
            target,
            target_normals: None,
            max_correspondence_distance: 0.2,
        };
        let result = refine_icp(
            seed_pose(),
            &input,
            IcpMode::PointToPoint,
            &RefinementConfig::default(),
        )
        .unwrap();
        assert_pose_close(&result, true_pose());
    }

    #[test]
    fn refinement_golden_global_and_seeded_recover_pose() {
        let (source, target, _) = synthetic_cloud();
        for mode in [IcpMode::Global, IcpMode::Seeded] {
            let input = IcpInput {
                source: source.clone(),
                target: target.clone(),
                target_normals: None,
                max_correspondence_distance: 0.2,
            };
            let result =
                refine_icp(seed_pose(), &input, mode, &RefinementConfig::default()).unwrap();
            assert_pose_close(&result, true_pose());
        }
    }

    #[test]
    fn refinement_golden_mesh_distance_recovers_pose() {
        let (source, _, _) = synthetic_cloud();
        let mesh = cube_mesh();
        let input = MeshRefinementInput {
            points: &source,
            mesh: &mesh,
            max_distance: 0.2,
        };
        let result = refine_mesh_distance(
            seed_pose(),
            &input,
            IcpMode::Seeded,
            &RefinementConfig::default(),
        )
        .unwrap();
        assert_pose_close(&result, true_pose());
    }

    #[test]
    fn refinement_golden_two_points_are_degenerate() {
        let input = IcpInput {
            source: vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
            target: vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
            target_normals: None,
            max_correspondence_distance: 0.2,
        };
        let error = refine_icp(
            seed_pose(),
            &input,
            IcpMode::PointToPoint,
            &RefinementConfig::default(),
        )
        .unwrap_err();
        assert_eq!(error, CalibrationError::Degenerate);
    }

    #[test]
    fn refinement_golden_coplanar_input_is_degenerate() {
        let target = vec![
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [0.1, 0.1, 0.0],
        ];
        let pose = true_pose();
        let source = target
            .iter()
            .map(|p| pose.inverse_transform_point(*p))
            .collect();
        let input = IcpInput {
            source,
            target,
            target_normals: None,
            max_correspondence_distance: 0.2,
        };
        let error = refine_icp(
            seed_pose(),
            &input,
            IcpMode::PointToPoint,
            &RefinementConfig::default(),
        )
        .unwrap_err();
        assert_eq!(error, CalibrationError::Degenerate);
    }

    #[test]
    fn refinement_golden_zero_iterations_returns_typed_non_converged() {
        let (source, target, _) = synthetic_cloud();
        let input = IcpInput {
            source,
            target,
            target_normals: None,
            max_correspondence_distance: 0.2,
        };
        let config = RefinementConfig {
            max_iterations: 0,
            ..RefinementConfig::default()
        };
        let result = refine_icp(seed_pose(), &input, IcpMode::PointToPoint, &config).unwrap();
        assert_eq!(result.status, ConvergenceStatus::NotConverged);
        assert!(!result.success);
        assert_eq!(result.iterations, 0);
        assert_eq!(result.pose, seed_pose());
    }

    #[test]
    fn refinement_golden_huber_rejects_gross_outlier() {
        let (mut source, target, normals) = synthetic_cloud();
        source.push([source[0][0] + 1.0, source[0][1], source[0][2]]);
        let mut target_with_outlier = target.clone();
        target_with_outlier.push(target[0]);
        let mut normals_with_outlier = normals.clone();
        normals_with_outlier.push(normals[0]);
        let input = IcpInput {
            source,
            target: target_with_outlier,
            target_normals: Some(normals_with_outlier),
            max_correspondence_distance: 0.2,
        };
        let config = RefinementConfig {
            huber_delta: 0.001,
            max_iterations: 80,
            ..RefinementConfig::default()
        };
        let result = refine_icp(seed_pose(), &input, IcpMode::PointToPoint, &config).unwrap();
        assert_pose_close(&result, true_pose());
    }

    #[test]
    fn refinement_golden_correspondence_api_matches_icp() {
        let (source, target, normals) = synthetic_cloud();
        let correspondences: Vec<Correspondence> = source
            .iter()
            .zip(target.iter().zip(normals.iter()))
            .map(|(source, (target, normal))| Correspondence {
                source: *source,
                target: *target,
                normal: Some(*normal),
            })
            .collect();
        let result = refine_correspondences(
            seed_pose(),
            &correspondences,
            true,
            &RefinementConfig::default(),
        )
        .unwrap();
        assert_pose_close(&result, true_pose());
    }
}
