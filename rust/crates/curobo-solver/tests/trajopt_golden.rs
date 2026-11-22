// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic trajectory-optimization goldens.
//!
//! These tests pin the analytical contract of [`TrajOptSolver`] with the
//! two-link planar model and the shipped Franka model: successful joint-space
//! and Cartesian plans report a finite cost and a positive duration, an
//! infeasible collision margin yields a no-solution result, failed or padded
//! results can only be consumed through a typed error, and pose/c-space seed
//! evaluation is dual when both describe the same endpoint.
//!
//! Python-oracle parity is a G3-blocked gate: this workspace has no CUDA host,
//! so no reference trajectory can be produced here. These are self-consistent
//! checks and make no parity claim.

use std::path::PathBuf;

use curobo_collision::{Cuboid, Scene};
use curobo_core::{Mat3, Se3, Vec3};
use curobo_kinematics::Kinematics;
use curobo_model::{CollisionSphere, KinematicsCfg, KinematicsModel, SphereBuffer, UrdfModel};
use curobo_solver::{TrajOptConfig, TrajOptError, TrajOptResult, TrajOptSolver};
use curobo_types::{GoalToolPose, JointState, Pose, Tensor};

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

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn two_link_kinematics(with_spheres: bool) -> Kinematics {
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

fn joint_state(values: &[f32]) -> JointState {
    JointState::from_position(
        Tensor::new(&[1, values.len()], values.to_vec()).expect("the state layout is valid"),
        None,
    )
    .expect("the joint state is valid")
}

fn tool_pose(kinematics: &Kinematics, values: &[f32]) -> Pose {
    let state = kinematics
        .forward(&joint_state(values))
        .expect("forward kinematics evaluates the model");
    let tool = state.tool_poses();
    Pose::new(
        Tensor::new(&[1, 3], tool.position().data().to_vec())
            .expect("the position layout is valid"),
        Tensor::new(&[1, 4], tool.quaternion().data().to_vec())
            .expect("the quaternion layout is valid"),
    )
    .expect("the tool pose is valid")
}

#[test]
fn trajopt_golden_two_link_cspace_success() {
    let mut solver = TrajOptSolver::new(two_link_kinematics(false), TrajOptConfig::default())
        .expect("the solver builds");
    let start = joint_state(&[0.1, 0.2]);
    let goal = joint_state(&[0.6, -0.4]);
    let result = solver
        .solve_cspace(&start, &goal)
        .expect("the c-space solve runs");
    assert!(result.is_success());
    assert!(result.cost().is_finite());
    assert!(result.cost() >= 0.0);
    assert!(result.duration() > 0.0);
    assert!(result.iterations() > 0);
    assert_eq!(result.valid_steps(), result.total_steps());
    assert_eq!(result.joint_names(), ["j1".to_owned(), "j2".to_owned()]);
    let trajectory = result
        .interpolated_trajectory()
        .expect("a successful result is consumable");
    assert_eq!(
        trajectory.position().shape(),
        result.positions().unwrap().shape()
    );
    let dt = solver
        .compute_trajectory_dt(&result)
        .expect("the dense plan has a time step");
    assert!(dt > 0.0);
    assert!(dt <= solver.cfg().knot_dt);
}

#[test]
fn trajopt_golden_two_link_pose_entry_point() {
    let mut solver = TrajOptSolver::new(two_link_kinematics(false), TrajOptConfig::default())
        .expect("the solver builds");
    let start_values = [0.2f32, 0.3];
    let goal_values = [0.5f32, -0.2];
    let goal_pose = tool_pose(solver.kinematics(), &goal_values);
    let goal = GoalToolPose::from_poses(&[("tool".to_owned(), goal_pose)], 1)
        .expect("the Cartesian goal builds");
    let result = solver
        .solve_pose(&joint_state(&start_values), &goal)
        .expect("the pose solve runs");
    assert!(result.is_success(), "{:?}", result.reason());
    assert!(result.cost().is_finite());
    assert!(result.duration() > 0.0);
}

#[test]
fn trajopt_golden_franka_seed_success_reports_cost_duration() {
    let root = repo_root();
    let model = KinematicsModel::from_robot_file(
        root.join("curobo/content/configs/robot/franka.yml"),
        root.join("curobo/content/assets"),
    )
    .expect("the Franka model loads");
    let mut solver = TrajOptSolver::new(Kinematics::new(model), TrajOptConfig::default())
        .expect("the Franka solver builds");
    assert_eq!(solver.joint_names()[0], "panda_joint1");
    let start = joint_state(&[0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8]);
    let goal = joint_state(&[0.15, -1.2, 0.1, -2.4, 0.1, 1.45, 0.85]);
    let result = solver
        .solve_cspace(&start, &goal)
        .expect("the Franka c-space solve runs");
    assert!(result.is_success(), "{:?}", result.reason());
    assert!(result.cost().is_finite());
    assert!(result.duration() > 0.0);
    assert_eq!(result.valid_steps(), result.total_steps());
}

#[test]
fn trajopt_golden_infeasible_margin_has_no_solution() {
    let mut solver = TrajOptSolver::new(two_link_kinematics(true), TrajOptConfig::default())
        .expect("the solver builds");
    let box_pose = Se3::new(
        Mat3::IDENTITY,
        Vec3::new(0.42, 0.28, 0.0).expect("the box translation is finite"),
    )
    .expect("the box pose is valid");
    let mut scene = Scene::default();
    scene
        .add_cuboid(Cuboid::new("box", box_pose, [0.2, 0.2, 0.2]).expect("the cuboid is valid"))
        .expect("the cuboid fits the scene");
    solver.update_world(scene);
    let colliding = joint_state(&[0.6, -1.2]);
    let result = solver
        .solve_cspace(&colliding, &colliding)
        .expect("an infeasible plan is a result, not an error");
    assert!(!result.is_success());
    assert!(result.reason().unwrap().contains("collision margin"));
    assert!(matches!(
        result.interpolated_trajectory(),
        Err(TrajOptError::UnsuccessfulResult { .. })
    ));
}

#[test]
fn trajopt_golden_failed_and_padded_consumption_is_typed() {
    let solver = TrajOptSolver::new(two_link_kinematics(false), TrajOptConfig::default())
        .expect("the solver builds");
    let failed = TrajOptResult::no_solution("infeasible");
    assert!(matches!(
        failed.interpolated_trajectory(),
        Err(TrajOptError::UnsuccessfulResult { cost, .. }) if cost.is_infinite()
    ));
    let padded = TrajOptResult::padded(3, 5);
    assert!(matches!(
        padded.interpolated_trajectory(),
        Err(TrajOptError::PaddedResult {
            valid_steps: 3,
            total_steps: 5,
        })
    ));
    assert!(matches!(
        solver.compute_trajectory_dt(&padded),
        Err(TrajOptError::PaddedResult { .. })
    ));
}

#[test]
fn trajopt_golden_pose_cspace_seed_duality() {
    let mut solver = TrajOptSolver::new(two_link_kinematics(false), TrajOptConfig::default())
        .expect("the solver builds");
    let start = joint_state(&[0.1, 0.2]);
    let goal = joint_state(&[0.5, -0.4]);
    let seed = joint_state(&[0.3, -0.1]);
    let goal_pose = tool_pose(solver.kinematics(), &[0.5, -0.4]);
    let pose_seed = solver
        .evaluate_pose_seed(&start, &goal_pose, &seed)
        .expect("the pose seed is evaluated");
    let cspace_seed = solver
        .evaluate_cspace_seed(&start, &goal, &seed)
        .expect("the c-space seed is evaluated");
    assert!((pose_seed.cost - cspace_seed.cost).abs() <= 1.0e-5);
    assert!((pose_seed.pose_cost - cspace_seed.pose_cost).abs() <= 1.0e-5);
    assert_eq!(pose_seed.cspace_cost, cspace_seed.cspace_cost);
    assert!(pose_seed.duration > 0.0);
}
