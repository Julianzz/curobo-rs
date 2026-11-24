// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contract tests for the viewer data builder and USDA writer.

use std::{
    fs,
    path::{Path, PathBuf},
};

use curobo_types::Pose;
use curobo_viewer::{SceneObject, UsdWriter, ViewerError, ViewerPose, ViewerScene, parse_usda};
use tempfile::tempdir;

fn mesh_file(directory: &Path, name: &str) -> PathBuf {
    let path = directory.join(name);
    fs::write(&path, b"mesh").unwrap();
    path
}

fn assert_close(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() <= 1e-6,
        "expected {expected}, got {actual}"
    );
}

fn assert_pose(actual: &ViewerPose, expected: &ViewerPose) {
    for (got, want) in actual.position.iter().zip(expected.position) {
        assert_close(*got, want);
    }
    for (got, want) in actual.quaternion.iter().zip(expected.quaternion) {
        assert_close(*got, want);
    }
}

fn assert_vec3(actual: [f32; 3], expected: [f32; 3]) {
    for (got, want) in actual.into_iter().zip(expected) {
        assert_close(got, want);
    }
}

mod viewer_golden {
    use super::*;

    #[test]
    fn usda_round_trip_preserves_scene_data() {
        let directory = tempdir().unwrap();
        let link_a_path = mesh_file(directory.path(), "link_a.obj");
        let link_b_path = mesh_file(directory.path(), "link_b.obj");
        let mesh_path = mesh_file(directory.path(), "fixture.obj");
        let pose_a = ViewerPose::new([0.125, -0.25, 0.5], [2.0, 0.0, 0.0, 0.0]).unwrap();
        let pose_b = ViewerPose::new([-0.5, 0.75, 1.0], [1.0, 2.0, 3.0, 4.0]).unwrap();

        let scene = ViewerScene::builder("franka")
            .unwrap()
            .link("link_a", &link_a_path, pose_a.clone())
            .unwrap()
            .link("link_b", &link_b_path, pose_b.clone())
            .unwrap()
            .sphere("sphere_a", 0.05, pose_a.clone())
            .unwrap()
            .sphere("sphere_b", 0.075, pose_b.clone())
            .unwrap()
            .sphere("sphere_c", 0.1, ViewerPose::identity())
            .unwrap()
            .trajectory_frame("plan", 0.0, pose_a.clone())
            .unwrap()
            .trajectory_frame("plan", 0.125, pose_b.clone())
            .unwrap()
            .trajectory_frame("other", 0.25, ViewerPose::identity())
            .unwrap()
            .trajectory_frame("other", 0.5, pose_a.clone())
            .unwrap()
            .cuboid("table", [1.0, 2.0, 0.25], pose_b.clone())
            .unwrap()
            .scene_sphere("ball", 0.2, pose_a.clone())
            .unwrap()
            .scene_mesh("fixture", &mesh_path, pose_b.clone())
            .unwrap()
            .build();

        let output = directory.path().join("scene.usda");
        UsdWriter::new().write_file(&scene, &output).unwrap();
        let text = fs::read_to_string(&output).unwrap();
        assert!(text.starts_with("#usda 1.0"));
        let parsed = parse_usda(&text).unwrap();

        assert_eq!(parsed.robot_name(), "franka");
        assert_eq!(parsed.links().len(), 2);
        assert_eq!(parsed.spheres().len(), 3);
        assert_eq!(parsed.trajectories().len(), 4);
        assert_eq!(parsed.scene_objects().len(), 3);

        assert_eq!(parsed.links()[0].name, "link_a");
        assert_eq!(parsed.links()[0].mesh_path, link_a_path);
        assert_pose(&parsed.links()[0].pose, &pose_a);
        assert_eq!(parsed.links()[1].mesh_path, link_b_path);
        assert_pose(&parsed.links()[1].pose, &pose_b);

        assert_eq!(parsed.spheres()[1].name, "sphere_b");
        assert_close(parsed.spheres()[1].radius, 0.075);
        assert_pose(&parsed.spheres()[1].pose, &pose_b);

        assert_eq!(parsed.trajectories()[0].trajectory, "plan");
        assert_close(parsed.trajectories()[0].time_s, 0.0);
        assert_pose(&parsed.trajectories()[0].pose, &pose_a);
        assert_eq!(parsed.trajectories()[3].trajectory, "other");
        assert_close(parsed.trajectories()[3].time_s, 0.5);
        assert_pose(&parsed.trajectories()[3].pose, &pose_a);

        match &parsed.scene_objects()[0] {
            SceneObject::Cuboid { name, dims, pose } => {
                assert_eq!(name, "table");
                assert_vec3(*dims, [1.0, 2.0, 0.25]);
                assert_pose(pose, &pose_b);
            }
            other => panic!("expected cuboid, got {other:?}"),
        }
        match &parsed.scene_objects()[1] {
            SceneObject::Sphere { name, radius, pose } => {
                assert_eq!(name, "ball");
                assert_close(*radius, 0.2);
                assert_pose(pose, &pose_a);
            }
            other => panic!("expected sphere, got {other:?}"),
        }
        match &parsed.scene_objects()[2] {
            SceneObject::Mesh {
                name,
                mesh_path: path,
                pose,
            } => {
                assert_eq!(name, "fixture");
                assert_eq!(*path, mesh_path);
                assert_pose(pose, &pose_b);
            }
            other => panic!("expected mesh, got {other:?}"),
        }
    }

    #[test]
    fn empty_scene_round_trip_is_valid() {
        let directory = tempdir().unwrap();
        let scene = ViewerScene::builder("empty_robot").unwrap().build();
        let output = directory.path().join("empty.usda");
        UsdWriter::new().write_file(&scene, &output).unwrap();
        let parsed = parse_usda(&fs::read_to_string(&output).unwrap()).unwrap();

        assert_eq!(parsed.robot_name(), "empty_robot");
        assert!(parsed.links().is_empty());
        assert!(parsed.spheres().is_empty());
        assert!(parsed.trajectories().is_empty());
        assert!(parsed.scene_objects().is_empty());
    }

    #[test]
    fn missing_mesh_path_is_typed_error() {
        let directory = tempdir().unwrap();
        let missing = directory.path().join("missing.obj");
        let link_error = ViewerScene::builder("robot")
            .unwrap()
            .link("missing_link", &missing, ViewerPose::identity())
            .unwrap_err();
        assert!(matches!(
            link_error,
            ViewerError::MissingMesh { ref link, ref path }
                if link == "missing_link" && path.ends_with("missing.obj")
        ));

        let mesh_error = ViewerScene::builder("robot")
            .unwrap()
            .scene_mesh("missing_mesh", &missing, ViewerPose::identity())
            .unwrap_err();
        assert!(matches!(mesh_error, ViewerError::MissingMesh { .. }));
    }

    #[test]
    fn empty_robot_name_is_typed_error() {
        let error = ViewerScene::builder("").err().unwrap();
        assert!(matches!(error, ViewerError::EmptyRobotName));
    }

    #[test]
    fn invalid_output_directory_is_typed_io_error() {
        let directory = tempdir().unwrap();
        let scene = ViewerScene::builder("robot").unwrap().build();
        let output = directory.path().join("absent").join("scene.usda");
        let error = UsdWriter::new().write_file(&scene, &output).unwrap_err();
        assert!(matches!(error, ViewerError::Io { .. }));
    }

    #[test]
    fn malformed_usda_is_typed_parse_error() {
        let error = parse_usda("#usda 1.0\ndef Xform \"World\" {\n").unwrap_err();
        assert!(matches!(error, ViewerError::Parse { .. }));
    }

    #[test]
    fn curobo_pose_converts_to_viewer_pose() {
        let pose = Pose::from_xyz_wxyz([0.5, 0.0, 0.5], [0.0, 1.0, 0.0, 0.0]).unwrap();
        let viewer = ViewerPose::from_pose(&pose).unwrap();
        assert_close(viewer.position[0], 0.5);
        assert_close(viewer.position[2], 0.5);
        assert_close(viewer.quaternion[1], 1.0);
        assert!(viewer.to_pose().is_ok());
    }
}
