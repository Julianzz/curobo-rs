// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two-link planar model the solver unit goldens evaluate.

use curobo_kinematics::Kinematics;
use curobo_model::{CollisionSphere, KinematicsCfg, KinematicsModel, SphereBuffer, UrdfModel};
use curobo_types::{GoalToolPose, JointState, Pose, Tensor};

pub(crate) const TWO_LINK_URDF: &str = r#"<?xml version="1.0"?>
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

pub(crate) fn two_link_kinematics(with_spheres: bool) -> Kinematics {
    let collision_link_names = if with_spheres {
        vec!["link1".to_owned(), "link2".to_owned(), "tool".to_owned()]
    } else {
        Vec::new()
    };
    let collision_spheres = with_spheres.then(|| {
        vec![
            (
                "link1".to_owned(),
                vec![CollisionSphere {
                    center: [0.5, 0.0, 0.0],
                    radius: 0.1,
                }],
            ),
            (
                "link2".to_owned(),
                vec![CollisionSphere {
                    center: [0.25, 0.0, 0.0],
                    radius: 0.1,
                }],
            ),
            (
                "tool".to_owned(),
                vec![CollisionSphere {
                    center: [0.0, 0.0, 0.0],
                    radius: 0.08,
                }],
            ),
        ]
    });
    let cfg = KinematicsCfg {
        format_version: None,
        grasp_contact_link_names: None,
        asset_root_path: None,
        base_link: "base".to_owned(),
        collision_link_names,
        collision_sphere_buffer: Some(SphereBuffer::Scalar(0.0)),
        collision_spheres,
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

pub(crate) fn tool_pose(kinematics: &Kinematics, position: &[f32]) -> Pose {
    let state = JointState::from_position(
        Tensor::new(&[1, 1, position.len()], position.to_vec()).expect("the joint layout is valid"),
        None,
    )
    .expect("the joint state is valid");
    let state = kinematics
        .forward(&state)
        .expect("forward kinematics evaluates the model");
    let pose = state.tool_poses();
    Pose::new(
        Tensor::new(&[1, 3], pose.position().data().to_vec())
            .expect("the position layout is valid"),
        Tensor::new(&[1, 4], pose.quaternion().data().to_vec())
            .expect("the quaternion layout is valid"),
    )
    .expect("the tool pose is valid")
}

pub(crate) fn goal(kinematics: &Kinematics, positions: &[&[f32]]) -> GoalToolPose {
    let poses: Vec<(String, Pose)> = positions
        .iter()
        .map(|position| ("tool".to_owned(), tool_pose(kinematics, position)))
        .collect();
    GoalToolPose::from_poses(&poses, 1).expect("the goal builds")
}
