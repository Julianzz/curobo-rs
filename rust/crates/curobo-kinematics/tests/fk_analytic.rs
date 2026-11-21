// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Closed-form and finite-difference checks of the CPU kinematics pass.
//!
//! The two-link planar arm has a hand-derived pose and geometric Jacobian, so it
//! fixes the joint-motion convention (rotation to the right of the fixed
//! transform, `z` axis, linear rows before angular rows) without any fixture.
//! The finite-difference check then holds the analytic Jacobian against the same
//! pass's forward kinematics for robots the golden fixture does not cover,
//! including the G1 prismatic base joints and the mimic link whose multiplier is
//! not one.

use std::path::{Path, PathBuf};

use curobo_core::{Mat3, Quat};
use curobo_kinematics::Kinematics;
use curobo_model::{KinematicsCfg, KinematicsModel, UrdfModel};
use curobo_types::{JointState, Tensor};

/// Step of the central difference; large enough that the `f32` pose noise stays
/// below the comparison tolerance.
const STEP: f32 = 1e-3;
/// Tolerance of a central difference against the analytic Jacobian.
const FD_TOLERANCE: f32 = 5e-3;

const TWO_LINK_URDF: &str = r#"<?xml version="1.0"?>
<robot name="two_link">
  <link name="base"/>
  <link name="link1"/>
  <link name="link2"/>
  <link name="tool"/>
  <joint name="j1" type="revolute">
    <parent link="base"/>
    <child link="link1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.1415927" upper="3.1415927" effort="10" velocity="1"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="1 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.1415927" upper="3.1415927" effort="10" velocity="1"/>
  </joint>
  <joint name="tool_fixed" type="fixed">
    <parent link="link2"/>
    <child link="tool"/>
    <origin xyz="0.5 0 0" rpy="0 0 0"/>
  </joint>
</robot>
"#;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn robots_dir() -> PathBuf {
    root().join("curobo/content/configs/robot")
}

fn assets_dir() -> PathBuf {
    root().join("curobo/content/assets")
}

fn joint_state(kinematics: &Kinematics, values: &[f32]) -> JointState {
    let position = Tensor::new(&[1, 1, values.len()], values.to_vec()).unwrap();
    JointState::from_position(position, Some(kinematics.joint_names().to_vec())).unwrap()
}

fn two_link_kinematics() -> Kinematics {
    let cfg = KinematicsCfg {
        format_version: None,
        grasp_contact_link_names: None,
        asset_root_path: None,
        base_link: "base".to_owned(),
        collision_link_names: Vec::new(),
        collision_sphere_buffer: None,
        collision_spheres: None,
        cspace: None,
        tool_frames: vec!["tool".to_owned()],
        extra_collision_spheres: None,
        extra_links: Vec::new(),
        lock_joints: None,
        mesh_link_names: Vec::new(),
        self_collision_buffer: None,
        self_collision_ignore: None,
        urdf_path: None,
        use_global_cumul: None,
        add_object_link: None,
        debug: None,
        external_asset_path: None,
        external_robot_configs_path: None,
        load_meshes: None,
        use_external_assets: None,
        load_tool_frames_with_mesh: None,
    };
    let urdf = UrdfModel::parse(TWO_LINK_URDF, "two_link.urdf").expect("the two-link URDF parses");
    Kinematics::new(KinematicsModel::from_config(&cfg, &urdf).expect("the two-link model builds"))
}

#[test]
fn fk_analytic_two_link_closed_form() {
    const L1: f32 = 1.0;
    const L2: f32 = 0.5;
    let kinematics = two_link_kinematics();
    assert_eq!(kinematics.joint_names(), ["j1".to_owned(), "j2".to_owned()]);
    assert_eq!(kinematics.tool_frames(), ["tool".to_owned()]);
    assert_eq!(kinematics.num_spheres(), 0);

    for (q1, q2) in [(0.0f32, 0.0f32), (0.3, -0.7), (-1.2, 0.4), (2.5, 2.9)] {
        let state = kinematics
            .forward(&joint_state(&kinematics, &[q1, q2]))
            .unwrap();
        assert_eq!(state.tool_jacobians().shape(), [1, 1, 1, 6, 2]);
        assert_eq!(state.robot_spheres().shape(), [1, 1, 0, 4]);

        let x = L1 * q1.cos() + L2 * (q1 + q2).cos();
        let y = L1 * q1.sin() + L2 * (q1 + q2).sin();
        for axis in 0..3 {
            let expected = [x, y, 0.0][axis];
            let actual = state.tool_poses().position().get(&[0, 0, 0, axis]).unwrap();
            assert!(
                (actual - expected).abs() <= 1e-5,
                "position {axis} at ({q1}, {q2}): {actual} vs {expected}"
            );
        }

        let elbow = [L1 * q1.cos(), L1 * q1.sin()];
        let columns = [[-y, x, 0.0], [-(y - elbow[1]), x - elbow[0], 0.0]];
        for (joint, column) in columns.iter().enumerate() {
            for (axis, expected) in column.iter().enumerate() {
                let actual = state.tool_jacobians().get(&[0, 0, 0, axis, joint]).unwrap();
                assert!(
                    (actual - expected).abs() <= 1e-5,
                    "linear jacobian joint {joint} axis {axis} at ({q1}, {q2}): \
                     {actual} vs {expected}"
                );
                let angular = state
                    .tool_jacobians()
                    .get(&[0, 0, 0, axis + 3, joint])
                    .unwrap();
                let expected = if axis == 2 { 1.0 } else { 0.0 };
                assert!(
                    (angular - expected).abs() <= 1e-5,
                    "angular jacobian joint {joint} axis {axis} at ({q1}, {q2}): \
                     {angular} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn fk_analytic_jacobian_matches_finite_difference() {
    for (robot, file) in [
        ("franka", "franka.yml"),
        ("unitree_g1_29dof", "unitree_g1_29dof.yml"),
        ("simple_mimic_robot", "simple_mimic_robot.yml"),
    ] {
        let model = KinematicsModel::from_robot_file(robots_dir().join(file), assets_dir())
            .unwrap_or_else(|error| panic!("{robot} model builds: {error}"));
        let kinematics = Kinematics::new(model);
        let dof = kinematics.dof();
        let tools = kinematics.tool_frames().len();
        for phase in 0..2 {
            let configuration: Vec<f32> = (0..dof)
                .map(|joint| 0.3 * ((joint as f32) * 1.7 + 0.4 * phase as f32).sin())
                .collect();
            let state = kinematics
                .forward(&joint_state(&kinematics, &configuration))
                .unwrap();
            assert_eq!(state.tool_jacobians().shape(), [1, 1, tools, 6, dof]);

            for joint in 0..dof {
                let mut plus = configuration.clone();
                plus[joint] += STEP;
                let mut minus = configuration.clone();
                minus[joint] -= STEP;
                let plus_state = kinematics
                    .forward(&joint_state(&kinematics, &plus))
                    .unwrap();
                let minus_state = kinematics
                    .forward(&joint_state(&kinematics, &minus))
                    .unwrap();
                for tool in 0..tools {
                    for axis in 0..3 {
                        let difference = plus_state
                            .tool_poses()
                            .position()
                            .get(&[0, 0, tool, axis])
                            .unwrap()
                            - minus_state
                                .tool_poses()
                                .position()
                                .get(&[0, 0, tool, axis])
                                .unwrap();
                        let finite_difference = difference / (2.0 * STEP);
                        let analytic = state
                            .tool_jacobians()
                            .get(&[0, 0, tool, axis, joint])
                            .unwrap();
                        assert!(
                            (analytic - finite_difference).abs() <= FD_TOLERANCE,
                            "{robot} phase {phase} linear tool {tool} axis {axis} joint {joint}: \
                             analytic {analytic} vs finite difference {finite_difference}"
                        );
                    }
                    let relative = rotation(quaternion(&plus_state, tool))
                        * rotation(quaternion(&minus_state, tool)).transpose();
                    let finite_difference = rotvec(relative).map(|value| value / (2.0 * STEP));
                    for (axis, expected) in finite_difference.iter().enumerate() {
                        let analytic = state
                            .tool_jacobians()
                            .get(&[0, 0, tool, axis + 3, joint])
                            .unwrap();
                        assert!(
                            (analytic - expected).abs() <= FD_TOLERANCE,
                            "{robot} phase {phase} angular tool {tool} axis {axis} joint {joint}: \
                             analytic {analytic} vs finite difference {expected}"
                        );
                    }
                }
            }
        }
    }
}

/// Tool-frame quaternion of a single-sample state.
fn quaternion(state: &curobo_kinematics::KinematicsState, tool: usize) -> [f32; 4] {
    let mut values = [0.0f32; 4];
    for (axis, value) in values.iter_mut().enumerate() {
        *value = state
            .tool_poses()
            .quaternion()
            .get(&[0, 0, tool, axis])
            .unwrap();
    }
    values
}

fn rotation(quaternion: [f32; 4]) -> Mat3 {
    Quat::from_array(quaternion)
        .expect("the kinematic quaternion is finite")
        .to_mat3()
        .expect("the kinematic quaternion is a rotation")
}

/// Axis-angle vector of a rotation, with the small-angle case as zero.
fn rotvec(rotation: Mat3) -> [f32; 3] {
    let quaternion = rotation.to_quat().expect("a composed rotation is proper");
    let vector = [quaternion.x(), quaternion.y(), quaternion.z()];
    let norm = (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
    if norm < 1.0e-9 {
        return [0.0; 3];
    }
    let angle = 2.0 * norm.atan2(quaternion.w());
    [
        vector[0] * angle / norm,
        vector[1] * angle / norm,
        vector[2] * angle / norm,
    ]
}
