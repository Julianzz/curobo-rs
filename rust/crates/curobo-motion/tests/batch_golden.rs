// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic self-consistency goldens for the fixed-capacity batch planner.
//!
//! Each problem is checked independently: per-problem success, NaN isolation,
//! per-environment world updates, and capacity rejection. Python-oracle and
//! CUDA parity remain G3-blocked; nothing here claims parity with either.

use curobo_collision::{Cuboid, Scene};
use curobo_core::{Mat3, Se3, Vec3};
use curobo_kinematics::Kinematics;
use curobo_model::{CollisionSphere, KinematicsCfg, KinematicsModel, SphereBuffer, UrdfModel};
use curobo_motion::{
    BATCH_CAPACITY_LIMIT, BatchMotionPlanner, BatchProblem, MotionPlannerConfig, PlannerError,
};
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
    let urdf = UrdfModel::parse(TWO_LINK_URDF, "two_link.urdf").expect("the URDF parses");
    Kinematics::new(KinematicsModel::from_config(&cfg, &urdf).expect("the model builds"))
}

fn joint_state(values: &[f32]) -> JointState {
    let tensor =
        Tensor::new(&[1, values.len()], values.to_vec()).expect("the state layout is valid");
    JointState::from_position(tensor, Some(vec!["j1".to_owned(), "j2".to_owned()]))
        .expect("the joint state is valid")
}

fn goal_from(kinematics: &Kinematics, values: &[f32]) -> GoalToolPose {
    let state = kinematics
        .forward(&joint_state(values))
        .expect("forward kinematics evaluates the model");
    let tool = state.tool_poses();
    let pose = Pose::new(
        Tensor::new(&[1, 3], tool.position().data().to_vec())
            .expect("the position layout is valid"),
        Tensor::new(&[1, 4], tool.quaternion().data().to_vec())
            .expect("the quaternion layout is valid"),
    )
    .expect("the tool pose is valid");
    GoalToolPose::from_poses(&[("tool".to_owned(), pose)], 1).expect("the tool goal builds")
}

fn end_configuration(result: &curobo_motion::MotionPlannerResult) -> Vec<f32> {
    let positions = result.positions();
    let shape = positions.shape();
    let steps = shape[1];
    let dof = shape[2];
    positions.data()[(steps - 1) * dof..steps * dof].to_vec()
}

enum ExpectedTarget {
    Joint([f32; 2]),
    Pose {
        position: Vec<f32>,
        quaternion: Vec<f32>,
    },
}

fn assert_near(actual: &[f32], expected: &[f32], tolerance: f32, context: &str) {
    for axis in 0..expected.len() {
        assert!(
            (actual[axis] - expected[axis]).abs() <= tolerance,
            "{context} axis {axis}: {} vs {}",
            actual[axis],
            expected[axis]
        );
    }
}

#[test]
fn batch_golden_thirty_two_mixed_problems() {
    let kinematics = two_link_kinematics(false);
    let mut batch = BatchMotionPlanner::new(kinematics.clone(), MotionPlannerConfig::default(), 8)
        .expect("the batch planner builds");
    assert_eq!(batch.capacity(), 8);

    let mut problems = Vec::with_capacity(32);
    let mut targets = Vec::with_capacity(32);
    for index in 0..32 {
        let q1 = -1.2 + 0.08 * index as f32;
        let q2 = -0.5 * q1;
        let start = joint_state(&[q1, q2]);
        let target = [q1 + 0.25, q2 - 0.15];
        if index % 2 == 0 {
            let goal = goal_from(&kinematics, &target);
            targets.push(ExpectedTarget::Pose {
                position: goal.position().data().to_vec(),
                quaternion: goal.quaternion().data().to_vec(),
            });
            problems.push(BatchProblem::Pose { start, goal });
        } else {
            targets.push(ExpectedTarget::Joint(target));
            problems.push(BatchProblem::Joint {
                start,
                goal: joint_state(&target),
            });
        }
    }

    for (batch_idx, chunk) in problems.chunks(8).enumerate() {
        let result = batch.plan(chunk, 2).expect("each batch of eight solves");
        assert_eq!(result.success().len(), chunk.len());
        assert!(
            result.all_succeeded(),
            "per-problem success flags: {:?}",
            result.success()
        );
        for (local_idx, (outcome, target)) in result
            .outcomes()
            .iter()
            .zip(targets.iter().skip(batch_idx * 8))
            .enumerate()
        {
            let plan = outcome.plan().expect("a successful outcome has a plan");
            assert_eq!(plan.success(), &[true]);
            let end = end_configuration(plan);
            let context = format!("mixed batch problem {}", batch_idx * 8 + local_idx);
            match target {
                ExpectedTarget::Joint(expected) => {
                    assert_near(&end, expected, 0.05, &context);
                }
                ExpectedTarget::Pose {
                    position,
                    quaternion,
                } => {
                    let state = kinematics
                        .forward(&joint_state(&end))
                        .expect("forward kinematics evaluates the terminal state");
                    let tool = state.tool_poses();
                    assert_near(tool.position().data(), position, 0.05, &context);
                    let dot = tool
                        .quaternion()
                        .data()
                        .iter()
                        .zip(quaternion.iter())
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        .abs();
                    assert!(dot > 0.995, "{context}: quaternion dot {dot}");
                }
            }
        }
    }
    for env_idx in 0..batch.capacity() {
        assert_eq!(
            batch
                .telemetry(env_idx)
                .expect("a valid slot")
                .constructed_solvers,
            1,
            "slot {env_idx} must reuse its one solver"
        );
    }
}

#[test]
fn batch_golden_capacity_limit_is_typed() {
    // One slot past the documented construction limit is rejected before any
    // planner is built, so the request never allocates near the cap.
    let over_limit = BATCH_CAPACITY_LIMIT + 1;
    let error = BatchMotionPlanner::new(
        two_link_kinematics(false),
        MotionPlannerConfig::default(),
        over_limit,
    )
    .err();
    assert_eq!(
        error,
        Some(PlannerError::CapacityTooLarge {
            value: over_limit,
            maximum: BATCH_CAPACITY_LIMIT,
        })
    );
}

#[test]
fn batch_golden_capacity_overflow_is_typed() {
    let mut batch = BatchMotionPlanner::new(
        two_link_kinematics(false),
        MotionPlannerConfig::default(),
        2,
    )
    .expect("the batch planner builds");
    let problem = |values: [f32; 2]| BatchProblem::Joint {
        start: joint_state(&values),
        goal: joint_state(&[values[0] + 0.2, values[1] - 0.1]),
    };
    let problems = [
        problem([0.0, 0.0]),
        problem([0.1, 0.1]),
        problem([0.2, 0.2]),
    ];
    assert_eq!(batch.plan(&problems, 1).err(), Some(PlannerError::Capacity));
    assert_eq!(batch.telemetry(0).expect("a valid slot").calls, 0);
    assert_eq!(batch.telemetry(1).expect("a valid slot").calls, 0);
}

#[test]
fn batch_golden_nan_problem_is_isolated() {
    let mut batch = BatchMotionPlanner::new(
        two_link_kinematics(false),
        MotionPlannerConfig::default(),
        3,
    )
    .expect("the batch planner builds");
    let nan_tensor =
        Tensor::new(&[1, 2], vec![f32::NAN, 0.0]).expect("the NaN state layout is valid");
    let nan_start =
        JointState::from_position(nan_tensor, Some(vec!["j1".to_owned(), "j2".to_owned()]))
            .expect("the NaN state is built");
    let problems = [
        BatchProblem::Joint {
            start: joint_state(&[0.0, 0.0]),
            goal: joint_state(&[0.25, -0.15]),
        },
        BatchProblem::Joint {
            start: nan_start,
            goal: joint_state(&[0.25, -0.15]),
        },
        BatchProblem::Joint {
            start: joint_state(&[0.3, 0.1]),
            goal: joint_state(&[0.55, 0.25]),
        },
    ];
    let result = batch.plan(&problems, 2).expect("the batch still solves");
    assert_eq!(result.success(), &[true, false, true]);
    assert_eq!(
        result.outcomes()[1].error(),
        Some(&PlannerError::InvalidInput("non-finite problem"))
    );
    assert_near(
        &end_configuration(result.outcomes()[0].plan().expect("first plan")),
        &[0.25, -0.15],
        0.05,
        "problem before NaN",
    );
    assert_near(
        &end_configuration(result.outcomes()[2].plan().expect("third plan")),
        &[0.55, 0.25],
        0.05,
        "problem after NaN",
    );
    assert_eq!(batch.telemetry(1).expect("a valid slot").calls, 0);
    let retry = batch
        .plan(&problems[..1], 2)
        .expect("the empty-slot retry runs");
    assert!(retry.all_succeeded());
}

#[test]
fn batch_golden_update_world_is_per_environment() {
    let [x, y] = [
        1.5_f32.cos() + 0.5 * 1.5_f32.cos(),
        1.5_f32.sin() + 0.5 * 1.5_f32.sin(),
    ];
    let pose = Se3::new(
        Mat3::IDENTITY,
        Vec3::new(x, y, 0.0).expect("the translation is finite"),
    )
    .expect("the obstacle pose is valid");
    let mut scene = Scene::default();
    scene
        .add_cuboid(Cuboid::new("blocker", pose, [0.5, 0.5, 0.5]).expect("the cuboid is valid"))
        .expect("the cuboid fits");
    let cfg = MotionPlannerConfig {
        max_attempts: 3,
        stop_on_success: false,
        ..MotionPlannerConfig::default()
    };
    let mut batch = BatchMotionPlanner::new(two_link_kinematics(true), cfg, 2)
        .expect("the batch planner builds");
    batch
        .update_world(scene, 0)
        .expect("only environment zero is blocked");
    assert_eq!(
        batch.update_world(Scene::default(), 2),
        Err(PlannerError::InvalidInput("environment index"))
    );
    let problem = BatchProblem::Joint {
        start: joint_state(&[0.0, 0.0]),
        goal: joint_state(&[1.5, 0.0]),
    };
    let result = batch
        .plan(&[problem.clone(), problem.clone()], 3)
        .expect("both slots solve");
    assert_eq!(result.success(), &[false, true]);
    batch
        .update_world(Scene::default(), 0)
        .expect("environment zero is cleared");
    let retry = batch
        .plan(&[problem.clone(), problem], 3)
        .expect("both slots retry");
    assert_eq!(retry.success(), &[true, true]);
    for env_idx in 0..2 {
        assert_eq!(
            batch
                .telemetry(env_idx)
                .expect("a valid slot")
                .constructed_solvers,
            1
        );
    }
}

#[test]
fn batch_golden_update_world_after_destroy_is_typed() {
    let mut batch =
        BatchMotionPlanner::new(two_link_kinematics(true), MotionPlannerConfig::default(), 2)
            .expect("the batch planner builds");
    batch
        .update_world(Scene::default(), 0)
        .expect("a live batch accepts a world update");
    batch.destroy();

    assert_eq!(
        batch.update_world(Scene::default(), 0),
        Err(PlannerError::Destroyed),
        "a destroyed batch must reject a valid world update"
    );
}

#[test]
fn batch_golden_reset_seed_after_destroy_is_typed() {
    let mut batch = BatchMotionPlanner::new(
        two_link_kinematics(false),
        MotionPlannerConfig::default(),
        2,
    )
    .expect("the batch planner builds");
    batch
        .reset_seed(0)
        .expect("a live batch accepts a seed reset");
    batch.destroy();

    assert_eq!(
        batch.reset_seed(0),
        Err(PlannerError::Destroyed),
        "a destroyed batch must reject a valid seed reset"
    );
}
