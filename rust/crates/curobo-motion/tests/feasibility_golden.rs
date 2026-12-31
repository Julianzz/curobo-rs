// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Self-consistency goldens for the planner's sample-feasibility surface.
//!
//! Python-oracle parity and CUDA parity remain G3-blocked; this file only pins
//! the contract that the returned mask uses the same exact validator the
//! planner's own graph search uses, so a sample marked feasible receives the
//! same acceptance as a planned start.

use curobo_graph::GraphError;
use curobo_kinematics::Kinematics;
use curobo_model::{KinematicsCfg, KinematicsModel, SphereBuffer, UrdfModel};
use curobo_motion::{MotionPlanner, MotionPlannerConfig, MotionPlannerError, MotionPlannerStatus};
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

fn two_link_kinematics() -> Kinematics {
    let cfg = KinematicsCfg {
        format_version: None,
        grasp_contact_link_names: None,
        asset_root_path: None,
        base_link: "base".to_owned(),
        collision_link_names: Vec::new(),
        collision_sphere_buffer: Some(SphereBuffer::Scalar(0.0)),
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

fn joint_state(values: &[f32]) -> JointState {
    let tensor =
        Tensor::new(&[1, values.len()], values.to_vec()).expect("the state layout is valid");
    JointState::from_position(tensor, Some(vec!["j1".to_owned(), "j2".to_owned()]))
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

fn goal_from(kinematics: &Kinematics, values: &[f32]) -> GoalToolPose {
    GoalToolPose::from_poses(&[("tool".to_owned(), tool_pose(kinematics, values))], 1)
        .expect("the tool goal builds")
}

fn graph_only_config() -> MotionPlannerConfig {
    MotionPlannerConfig {
        max_attempts: 1,
        graph_attempt_after: 0,
        ..MotionPlannerConfig::default()
    }
}

#[test]
fn feasibility_mask_matches_graph_start_acceptance() {
    // Why: the mask is only trustworthy if it is the planner's own acceptance.
    // A graph-only request with goal == start succeeds exactly when the start
    // passes the exact validator, so compare each row against that plan.
    let mut planner =
        MotionPlanner::new(two_link_kinematics(), graph_only_config()).expect("the planner builds");
    let samples = Tensor::new(&[3, 2], vec![0.1, 0.2, 3.5, 0.0, 0.5, -0.3])
        .expect("the sample layout is valid");
    let mask = planner
        .check_samples_feasibility(&samples)
        .expect("valid feasibility request");
    assert_eq!(
        mask,
        vec![true, false, true],
        "the middle sample is outside the joint limits"
    );

    for (index, row) in [&[0.1f32, 0.2][..], &[3.5, 0.0][..], &[0.5, -0.3][..]]
        .iter()
        .enumerate()
    {
        let state = joint_state(row);
        let result = planner
            .plan_cspace(&state, &state, 1)
            .expect("a one-step graph-only plan returns a result");
        assert_eq!(
            mask[index],
            result.status() == MotionPlannerStatus::Success,
            "sample {index} must match the acceptance the planner gives its start"
        );
    }
}

#[test]
fn feasibility_rejects_rank_and_shape_errors() {
    let planner = MotionPlanner::new(two_link_kinematics(), MotionPlannerConfig::default())
        .expect("the planner builds");
    let rank_one = Tensor::new(&[2], vec![0.0, 0.0]).expect("the layout is valid");
    assert_eq!(
        planner.check_samples_feasibility(&rank_one).err(),
        Some(MotionPlannerError::InvalidInput(
            "samples must be a rank-2 tensor"
        ))
    );
    let rank_three = Tensor::new(&[1, 1, 2], vec![0.0, 0.0]).expect("the layout is valid");
    assert_eq!(
        planner.check_samples_feasibility(&rank_three).err(),
        Some(MotionPlannerError::InvalidInput(
            "samples must be a rank-2 tensor"
        ))
    );
    let wrong_columns = Tensor::new(&[1, 1], vec![0.0]).expect("the layout is valid");
    assert_eq!(
        planner.check_samples_feasibility(&wrong_columns).err(),
        Some(MotionPlannerError::InvalidInput(
            "samples must have one column per joint"
        ))
    );
    let mut non_finite = Tensor::new(&[1, 2], vec![0.0, 0.0]).expect("the layout is valid");
    non_finite.data_mut()[1] = f32::NAN;
    assert_eq!(
        planner.check_samples_feasibility(&non_finite).err(),
        Some(MotionPlannerError::InvalidInput("samples must be finite"))
    );
}

#[test]
fn feasibility_empty_batch_is_empty_and_env_indices_are_checked() {
    let planner = MotionPlanner::new(two_link_kinematics(), MotionPlannerConfig::default())
        .expect("the planner builds");
    let empty = Tensor::new(&[0, 2], Vec::new()).expect("the empty layout is valid");
    let mask = planner
        .check_samples_feasibility(&empty)
        .expect("an empty batch is valid");
    assert!(mask.is_empty());

    let one = Tensor::new(&[1, 2], vec![0.1, 0.2]).expect("the layout is valid");
    let mask = planner
        .check_samples_feasibility_with_env(&one, Some(&[0]))
        .expect("the composed planner exposes environment 0");
    assert_eq!(mask, vec![true]);
    assert_eq!(
        planner
            .check_samples_feasibility_with_env(&one, Some(&[1]))
            .err(),
        Some(MotionPlannerError::Graph(GraphError::EnvIndexOutOfRange {
            requested: 1,
            limit: 1,
        }))
    );
    assert_eq!(
        planner
            .check_samples_feasibility_with_env(&one, Some(&[]))
            .err(),
        Some(MotionPlannerError::Graph(GraphError::InvalidDimension {
            what: "env_query_idx",
            expected: 1,
            found: 0,
        }))
    );

    let mut destroyed = MotionPlanner::new(two_link_kinematics(), MotionPlannerConfig::default())
        .expect("the planner builds");
    destroyed.destroy();
    assert_eq!(
        destroyed.check_samples_feasibility(&one).err(),
        Some(MotionPlannerError::Destroyed)
    );
}

#[test]
fn feasibility_mask_is_goal_independent() {
    // Why: the Rust port deliberately has no `goal_query_idx`. Its feasibility
    // contract is a single-goal one: the mask reports state acceptance against
    // the world and joint limits, never against a plan goal. If planning to
    // different goals could change the mask, an index would be needed and this
    // contract would be wrong.
    let kinematics = two_link_kinematics();
    let mut planner = MotionPlanner::new(kinematics.clone(), MotionPlannerConfig::default())
        .expect("the planner builds");
    let samples =
        Tensor::new(&[2, 2], vec![0.1, 0.2, 3.5, 0.0]).expect("the sample layout is valid");
    let before = planner
        .check_samples_feasibility(&samples)
        .expect("valid feasibility request");
    assert_eq!(before, vec![true, false]);

    let start = joint_state(&[0.2, 0.1]);
    for target in [[0.4, -0.5], [-1.0, 0.9]] {
        let goal = goal_from(&kinematics, &target);
        let _ = planner
            .plan_pose(&goal, &start, 2)
            .expect("the pose plan runs");
        assert_eq!(
            planner
                .check_samples_feasibility(&samples)
                .expect("valid feasibility request"),
            before,
            "a plan goal {target:?} must not change state feasibility"
        );
        planner
            .plan_cspace(&start, &joint_state(&target), 1)
            .expect("a joint-space plan returns a result");
        assert_eq!(
            planner
                .check_samples_feasibility(&samples)
                .expect("valid feasibility request"),
            before,
            "a c-space goal {target:?} must not change state feasibility"
        );
    }
}
