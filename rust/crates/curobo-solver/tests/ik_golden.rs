// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inverse-kinematics self-consistency goldens.
//!
//! The two-link planar arm has a closed-form pose, so its round trip pins the
//! solver contract without a fixture: sample a configuration, compute FK, solve
//! back, and compare the returned configuration's closed-form pose. The Franka
//! round trip does the same on the real model, and the collision cases pin the
//! seed-stage acceptance and [`IkSolver::update_world`] semantics.
//!
//! The 100-pose Python-oracle Franka IK suite is `blocked` under plan gate G3:
//! this workspace has no CUDA host, so the reference result cannot be produced
//! here. These goldens are self-consistent checks only; they are not parity
//! claims.

use std::path::{Path, PathBuf};

use curobo_collision::{Cuboid, Scene};
use curobo_core::{Mat3, Se3, Vec3};
use curobo_kinematics::Kinematics;
use curobo_model::{CollisionSphere, KinematicsCfg, KinematicsModel, SphereBuffer, UrdfModel};
use curobo_solver::{IkError, IkSolver, IkSolverCfg, SeedInput};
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

const LINK_LENGTHS: [f32; 2] = [1.0, 0.5];

fn two_link_kinematics(with_spheres: bool) -> Kinematics {
    two_link_kinematics_with_tool_frames(with_spheres, vec!["tool".to_owned()])
}

fn two_link_kinematics_with_tool_frames(
    with_spheres: bool,
    tool_frames: Vec<String>,
) -> Kinematics {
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
        tool_frames,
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

fn two_link_cfg() -> IkSolverCfg {
    IkSolverCfg {
        max_batch_size: 8,
        max_goalset: 8,
        num_seeds: 32,
        self_collision_check: false,
        lbfgs_iterations: 20,
        ..IkSolverCfg::default()
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn joint_state(kinematics: &Kinematics, position: &[f32], with_names: bool) -> JointState {
    let dof = kinematics.dof();
    let tensor = Tensor::new(&[position.len() / dof, dof], position.to_vec())
        .expect("the joint layout is valid");
    let names = with_names.then(|| kinematics.joint_names().to_vec());
    JointState::from_position(tensor, names).expect("the joint state is valid")
}

fn forward_poses(kinematics: &Kinematics, positions: &[&[f32]]) -> Pose {
    let dof = kinematics.dof();
    let mut flat = Vec::with_capacity(positions.len() * dof);
    for position in positions {
        assert_eq!(position.len(), dof, "a sample must have {dof} joints");
        flat.extend_from_slice(position);
    }
    let state = kinematics
        .forward(&joint_state(kinematics, &flat, false))
        .expect("forward kinematics evaluates");
    let tools = state.tool_poses();
    Pose::new(
        Tensor::new(&[positions.len(), 3], tools.position().data().to_vec())
            .expect("the position layout is valid"),
        Tensor::new(&[positions.len(), 4], tools.quaternion().data().to_vec())
            .expect("the quaternion layout is valid"),
    )
    .expect("the tool poses form a valid pose batch")
}

fn goal_from(kinematics: &Kinematics, position: &[f32]) -> GoalToolPose {
    let pose = forward_poses(kinematics, &[position]);
    GoalToolPose::from_poses(&[(kinematics.tool_frames()[0].clone(), pose)], 1)
        .expect("the goal builds")
}

fn analytic_two_link([q1, q2]: [f32; 2]) -> [f32; 2] {
    [
        LINK_LENGTHS[0] * q1.cos() + LINK_LENGTHS[1] * (q1 + q2).cos(),
        LINK_LENGTHS[0] * q1.sin() + LINK_LENGTHS[1] * (q1 + q2).sin(),
    ]
}

fn returned_position(result: &curobo_solver::IkResult, batch: usize, seed: usize) -> Vec<f32> {
    let dof = result.dof();
    result.solution().data()[(batch * result.return_seeds() + seed) * dof
        ..(batch * result.return_seeds() + seed + 1) * dof]
        .to_vec()
}

#[test]
fn ik_golden_two_link_fk_round_trip() {
    let kinematics = two_link_kinematics(false);
    let mut solver = IkSolver::new(kinematics.clone(), two_link_cfg()).expect("the solver builds");
    for sample in [[0.3f32, -0.7], [-1.2, 0.4], [2.5, 2.9]] {
        let goal = goal_from(&kinematics, &sample);
        let current = joint_state(&kinematics, &[0.0, 0.0], true);
        let result = solver
            .solve_pose(&goal, Some(&current), None, 1)
            .expect("the solve runs");
        let goalset = solver
            .solve_goalset(&goal, Some(&current), None, 1)
            .expect("the goalset solve runs");
        assert_eq!(goalset.success(), result.success());
        assert!(result.success()[0], "sample {sample:?} must solve");
        assert!(
            result.position_error().data()[0] <= 0.005,
            "sample {sample:?} position error {}",
            result.position_error().data()[0]
        );
        assert!(
            result.rotation_error().data()[0] <= 0.05,
            "sample {sample:?} rotation error {}",
            result.rotation_error().data()[0]
        );
        let solution = returned_position(&result, 0, 0);
        let solved = analytic_two_link([solution[0], solution[1]]);
        let expected = analytic_two_link(sample);
        for axis in 0..2 {
            assert!(
                (solved[axis] - expected[axis]).abs() <= 1.0e-4,
                "sample {sample:?} axis {axis}: {} vs {}",
                solved[axis],
                expected[axis]
            );
        }
    }
}

#[test]
fn ik_golden_two_link_analytic_poses() {
    let kinematics = two_link_kinematics(false);
    let mut solver = IkSolver::new(kinematics.clone(), two_link_cfg()).expect("the solver builds");
    let samples = [[0.3f32, -0.7], [-1.2, 0.4]];
    let positions: Vec<[f32; 3]> = samples
        .iter()
        .map(|sample| {
            let [x, y] = analytic_two_link(*sample);
            [x, y, 0.0]
        })
        .collect();
    let flat: Vec<f32> = positions.iter().flat_map(|row| *row).collect();
    let quaternions: Vec<f32> = samples
        .iter()
        .flat_map(|sample| {
            let half = 0.5 * (sample[0] + sample[1]);
            [half.cos(), 0.0, 0.0, half.sin()]
        })
        .collect();
    let pose = Pose::new(
        Tensor::new(&[samples.len(), 3], flat).expect("the position layout is valid"),
        Tensor::new(&[samples.len(), 4], quaternions).expect("the quaternion layout is valid"),
    )
    .expect("the analytic poses are valid");
    let goal = GoalToolPose::from_poses(&[("tool".to_owned(), pose)], 1).expect("the goal builds");
    let result = solver
        .solve_pose(&goal, None, None, 1)
        .expect("the solve runs");
    for (batch, sample) in samples.iter().enumerate() {
        assert!(result.success()[batch], "sample {sample:?} must solve");
        let solution = returned_position(&result, batch, 0);
        let [x, y] = analytic_two_link([solution[0], solution[1]]);
        let expected = positions[batch];
        assert!(
            (x - expected[0]).abs() <= 1.0e-4,
            "x {x} vs {}",
            expected[0]
        );
        assert!(
            (y - expected[1]).abs() <= 1.0e-4,
            "y {y} vs {}",
            expected[1]
        );
    }
}

#[test]
fn ik_golden_batch_goalset_shapes() {
    let kinematics = two_link_kinematics(false);
    let cfg = IkSolverCfg {
        num_seeds: 16,
        ..two_link_cfg()
    };
    let mut solver = IkSolver::new(kinematics.clone(), cfg).expect("the solver builds");
    let unreachable = [3.0f32, 3.0];
    let reachable_a = analytic_two_link([0.4, -0.8]);
    let reachable_b = analytic_two_link([-0.9, 0.3]);
    let rows = [
        [unreachable[0], unreachable[1], 0.0],
        [reachable_a[0], reachable_a[1], 0.0],
        [reachable_b[0], reachable_b[1], 0.0],
        [unreachable[0], unreachable[1], 0.0],
    ];
    let half_angles = [0.0f32, 0.5 * (0.4 - 0.8), 0.5 * (-0.9 + 0.3), 0.0];
    let quaternions: Vec<f32> = half_angles
        .iter()
        .flat_map(|half| [half.cos(), 0.0, 0.0, half.sin()])
        .collect();
    let pose = Pose::new(
        Tensor::new(
            &[rows.len(), 3],
            rows.iter().flat_map(|row| *row).collect::<Vec<f32>>(),
        )
        .expect("the position layout is valid"),
        Tensor::new(&[rows.len(), 4], quaternions).expect("the quaternion layout is valid"),
    )
    .expect("the goal rows are valid");
    let goal =
        GoalToolPose::from_poses(&[("tool".to_owned(), pose)], 2).expect("the goal sets build");
    assert_eq!(goal.shape(), [2, 1, 1, 2]);
    let result = solver
        .solve_pose(&goal, None, None, 2)
        .expect("the solve runs");
    assert_eq!(result.solution().shape(), [2, 2, 2]);
    assert_eq!(result.position_error().shape(), [2, 2]);
    assert_eq!(result.rotation_error().shape(), [2, 2]);
    assert_eq!(result.collision_cost().shape(), [2, 2]);
    assert_eq!(result.optimized_seeds().shape(), [2, 16, 2]);
    assert_eq!(result.seed_cost().shape(), [2, 16]);
    assert_eq!(result.success().len(), 4);
    assert_eq!(result.feasible().len(), 4);
    assert_eq!(result.goalset_index().len(), 4);
    assert_eq!(result.seed_index().len(), 4);
    assert!(
        result.success()[0],
        "problem 0 must reach its second goal set"
    );
    assert!(
        result.success()[2],
        "problem 1 must reach its first goal set"
    );
    assert_eq!(result.goalset_index_at(0, 0, 0), 1);
    assert_eq!(result.goalset_index_at(1, 0, 0), 0);
    for batch in 0..2 {
        let first = result.seed_index()[batch * 2];
        let second = result.seed_index()[batch * 2 + 1];
        let first_cost = result.seed_cost().data()[batch * 16 + first];
        let second_cost = result.seed_cost().data()[batch * 16 + second];
        assert!(
            first_cost <= second_cost,
            "batch {batch} rows are ranked by seed cost: {first_cost} vs {second_cost}"
        );
    }
}

#[test]
fn ik_golden_exit_early_batch_threshold() {
    let kinematics = two_link_kinematics(false);
    let reachable = analytic_two_link([0.2, 0.6]);
    let half: f32 = 0.5 * (0.2 + 0.6);
    let positions = [[reachable[0], reachable[1], 0.0], [3.0, 0.0, 0.0]];
    let quaternions: [f32; 8] = [half.cos(), 0.0, 0.0, half.sin(), 1.0, 0.0, 0.0, 0.0];
    let pose = Pose::new(
        Tensor::new(
            &[2, 3],
            positions.iter().flat_map(|row| *row).collect::<Vec<f32>>(),
        )
        .expect("the position layout is valid"),
        Tensor::new(&[2, 4], quaternions.to_vec()).expect("the quaternion layout is valid"),
    )
    .expect("the poses are valid");
    let goal = GoalToolPose::from_poses(&[("tool".to_owned(), pose)], 1).expect("the goal builds");
    let partial = IkSolverCfg {
        max_batch_size: 2,
        num_seeds: 8,
        exit_early_batch_success_threshold: 0.5,
        ..two_link_cfg()
    };
    let mut solver = IkSolver::new(kinematics.clone(), partial).expect("the solver builds");
    let early = solver
        .solve_pose(&goal, None, None, 1)
        .expect("the solve runs");
    assert_eq!(early.success(), [true, false]);
    assert_eq!(
        early.lbfgs_candidates(),
        0,
        "half the batch is enough for the configured threshold"
    );
    let strict = IkSolverCfg {
        max_batch_size: 2,
        num_seeds: 8,
        ..two_link_cfg()
    };
    let mut solver = IkSolver::new(kinematics, strict).expect("the solver builds");
    let late = solver
        .solve_pose(&goal, None, None, 1)
        .expect("the solve runs");
    assert_eq!(late.lbfgs_candidates(), 16);
    assert!(!late.success()[1]);
}

#[test]
fn ik_golden_return_seeds_grows_the_seed_count() {
    let kinematics = two_link_kinematics(false);
    let cfg = IkSolverCfg {
        num_seeds: 2,
        exit_early: false,
        ..two_link_cfg()
    };
    let mut solver = IkSolver::new(kinematics.clone(), cfg).expect("the solver builds");
    let goal = goal_from(&kinematics, &[0.15, -0.5]);
    let result = solver
        .solve_pose(&goal, None, None, 4)
        .expect("the solve runs");
    assert_eq!(result.num_seeds(), 4);
    assert_eq!(result.return_seeds(), 4);
    assert_eq!(result.solution().shape(), [1, 4, 2]);
    assert_eq!(result.optimized_seeds().shape(), [1, 4, 2]);
    assert_eq!(result.seed_cost().shape(), [1, 4]);
    assert_eq!(result.success().len(), 4);
    assert!(result.success()[0]);
    assert!(result.seed_index().iter().all(|seed| *seed < 4));
    // Both stages must use the grown seed count. With the old implementation
    // they recomputed `cfg.num_seeds` (2) and optimized only half the rows.
    assert_eq!(
        result.lbfgs_candidates(),
        4,
        "every requested seed must reach the collision-aware stage"
    );
}

#[test]
fn ik_golden_action_entry_point_matches_solve_pose_exit_policy() {
    let kinematics = two_link_kinematics(false);
    let mut solver = IkSolver::new(kinematics.clone(), two_link_cfg()).expect("the solver builds");
    let goal = goal_from(&kinematics, &[0.15, -0.5]);
    let result = solver
        .solve_pose(&goal, None, None, 1)
        .expect("the solve runs");
    assert!(result.success()[0], "the seed stage solves this pose");
    assert_eq!(
        result.lbfgs_candidates(),
        0,
        "the seed-stage solution exits before L-BFGS"
    );
    let expected = result.solution().data()[..kinematics.dof()].to_vec();

    let mut action = vec![0.0f32; kinematics.dof()];
    let solved = solver
        .solve_pose_values(&goal, None, &mut action)
        .expect("the action solve runs");
    assert!(solved, "the action entry point solves the same pose");
    for (index, (actual, expected)) in action.iter().zip(&expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-5,
            "joint {index}: action {actual} differs from solve_pose {expected}"
        );
    }
}

#[test]
fn ik_golden_unreachable_returns_no_solution() {
    let kinematics = two_link_kinematics(false);
    let cfg = IkSolverCfg {
        num_seeds: 8,
        ..two_link_cfg()
    };
    let mut solver = IkSolver::new(kinematics.clone(), cfg).expect("the solver builds");
    let pose = Pose::new(
        Tensor::new(&[1, 3], vec![3.0, 0.0, 0.0]).expect("the position layout is valid"),
        Tensor::new(&[1, 4], vec![1.0, 0.0, 0.0, 0.0]).expect("the quaternion layout is valid"),
    )
    .expect("the unreachable pose is valid");
    let goal = GoalToolPose::from_poses(&[("tool".to_owned(), pose)], 1).expect("the goal builds");
    let result = solver
        .solve_pose(&goal, None, None, 1)
        .expect("an unreachable target is a result, not an error");
    assert!(
        !result.any_success(),
        "an unreachable target must not succeed"
    );
    assert!(!result.success()[0]);
    assert!(result.position_error().data()[0] > 0.005);
    assert!(result.solution().is_finite(), "solutions stay finite");
    assert_eq!(result.solution().shape(), [1, 1, 2]);
}

#[test]
fn ik_golden_unknown_tool_frame_is_typed() {
    let kinematics = two_link_kinematics(false);
    let mut solver = IkSolver::new(kinematics, two_link_cfg()).expect("the solver builds");
    let pose = Pose::from_list([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).expect("the pose is valid");
    let goal =
        GoalToolPose::from_poses(&[("missing_tool".to_owned(), pose)], 1).expect("the goal builds");
    match solver.solve_pose(&goal, None, None, 1) {
        Err(IkError::UnknownToolFrame { name }) => assert_eq!(name, "missing_tool"),
        other => panic!("expected a typed unknown tool frame, got {:?}", other.err()),
    }
}

#[test]
fn ik_golden_multi_frame_goal_order_is_caller_independent() {
    // Python `GoalToolPose.reorder_links` requires the model's frames to be a
    // subset of the goal's frames and then selects them in model order, so the
    // caller's frame order is not significant while a missing model frame is an
    // error. Upstream #790 changed the MPC-side membership check from a list
    // comparison to a set test; this pins the matching rule on the Rust side so
    // a future refactor of `reordered_goals` cannot silently flip it.
    let kinematics =
        two_link_kinematics_with_tool_frames(false, vec!["tool".to_owned(), "link2".to_owned()]);
    assert_eq!(kinematics.tool_frames().len(), 2);
    let mut solver = IkSolver::new(kinematics.clone(), two_link_cfg()).expect("the solver builds");
    let target_state = joint_state(&kinematics, &[0.4, -0.35], false);
    let target_kinematics = kinematics
        .forward(&target_state)
        .expect("forward kinematics evaluates");
    let targets = target_kinematics.tool_poses();
    let tool_pose = targets
        .get_link_pose("tool")
        .expect("tool is a configured frame");
    let link2_pose = targets
        .get_link_pose("link2")
        .expect("link2 is a configured frame");
    // The goal names both frames in the reverse of the model order.
    let goal = GoalToolPose::from_poses(
        &[
            ("link2".to_owned(), link2_pose.clone()),
            ("tool".to_owned(), tool_pose.clone()),
        ],
        1,
    )
    .expect("the goal builds");
    let current = joint_state(&kinematics, &[0.0, 0.0], false);
    let result = solver
        .solve_pose(&goal, Some(&current), None, 1)
        .expect("a goal naming every configured frame is accepted whatever its order");
    assert!(
        result.any_success(),
        "a reachable two-frame goal must solve after model-order reordering"
    );
    let solved = kinematics
        .forward(&result.solution_joint_state())
        .expect("forward kinematics evaluates the solution")
        .tool_poses()
        .get_link_pose("link2")
        .expect("link2 is a configured frame");
    for axis in 0..3 {
        assert!(
            (solved.position().data()[axis] - link2_pose.position().data()[axis]).abs() <= 5.0e-3,
            "solved link2 position axis {axis} reproduces the named goal"
        );
    }
    // A goal that omits a configured frame is rejected by the reorder contract.
    let partial = GoalToolPose::from_poses(&[("link2".to_owned(), link2_pose)], 1)
        .expect("the one-frame goal builds");
    match solver.solve_pose(&partial, Some(&current), None, 1) {
        Err(IkError::UnknownToolFrame { name }) => assert_eq!(name, "tool"),
        other => panic!(
            "expected the missing configured frame to be typed, got {:?}",
            other.err()
        ),
    }
}

#[test]
fn ik_golden_capacity_limits_are_typed() {
    let kinematics = two_link_kinematics(false);
    let cfg = IkSolverCfg {
        max_batch_size: 1,
        max_goalset: 1,
        ..two_link_cfg()
    };
    let mut solver = IkSolver::new(kinematics.clone(), cfg).expect("the solver builds");
    let pose = Pose::new(
        Tensor::new(&[2, 3], vec![1.0, 0.0, 0.0, 1.1, 0.0, 0.0]).expect("the positions are valid"),
        Tensor::new(&[2, 4], [1.0f32, 0.0, 0.0, 0.0].repeat(2)).expect("the quaternions are valid"),
    )
    .expect("the poses are valid");
    let goal = GoalToolPose::from_poses(&[("tool".to_owned(), pose)], 1).expect("the goal builds");
    assert!(matches!(
        solver.solve_pose(&goal, None, None, 1),
        Err(IkError::BatchTooLarge { batch: 2, max: 1 })
    ));
    let goals = GoalToolPose::from_poses(
        &[(
            "tool".to_owned(),
            Pose::new(
                Tensor::new(&[2, 3], vec![1.0, 0.0, 0.0, 1.1, 0.0, 0.0])
                    .expect("the positions are valid"),
                Tensor::new(&[2, 4], [1.0f32, 0.0, 0.0, 0.0].repeat(2))
                    .expect("the quaternions are valid"),
            )
            .expect("the poses are valid"),
        )],
        2,
    )
    .expect("the goal sets build");
    assert!(matches!(
        solver.solve_pose(&goals, None, None, 1),
        Err(IkError::GoalsetTooLarge { goalset: 2, max: 1 })
    ));
}

#[test]
fn ik_golden_seed_window_replays_after_reset() {
    let kinematics = two_link_kinematics(false);
    let mut solver = IkSolver::new(kinematics.clone(), two_link_cfg()).expect("the solver builds");
    let goal = goal_from(&kinematics, &[0.5, -1.0]);
    let first = solver
        .solve_pose(&goal, None, None, 2)
        .expect("the solve runs");
    let second = solver
        .solve_pose(&goal, None, None, 2)
        .expect("the solve runs");
    assert_eq!(
        second.seed_window().attempt,
        first.seed_window().attempt + 1
    );
    assert_eq!(first.seed_window().attempt, 0);
    assert_eq!(first.seed_window().width, 32);
    assert_ne!(second.seed_window().start, first.seed_window().start);
    solver.reset_seed();
    let replay = solver
        .solve_pose(&goal, None, None, 2)
        .expect("the solve runs");
    assert_eq!(replay.seed_window(), first.seed_window());
    assert_eq!(replay.success(), first.success());
    assert!(
        replay.solution().all_close(first.solution(), 1.0e-6),
        "a reset seed window must replay the same solutions"
    );
}

#[test]
fn ik_golden_collision_world_controls_acceptance() {
    let kinematics = two_link_kinematics(true);
    let cfg = IkSolverCfg {
        num_seeds: 1,
        lbfgs_iterations: 5,
        ..two_link_cfg()
    };
    let mut solver = IkSolver::new(kinematics.clone(), cfg).expect("the solver builds");
    let colliding = [0.6f32, -1.2];
    let goal = goal_from(&kinematics, &colliding);
    let seed = SeedInput::batch_major(colliding.to_vec(), 1, 1, 2).expect("the seed is valid");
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
    let blocked = solver
        .solve_pose(&goal, None, Some(&seed), 1)
        .expect("the solve runs");
    assert!(!blocked.success()[0], "a colliding seed must not succeed");
    assert!(
        blocked.lbfgs_candidates() > 0,
        "the seed stage must not accept a colliding seed"
    );
    assert!(
        blocked.collision_cost().data()[0] > 0.0 || blocked.position_error().data()[0] > 0.005,
        "a rejected row must be in collision or off the target"
    );

    solver.update_world(Scene::default());
    solver.reset_seed();
    let free = solver
        .solve_pose(&goal, None, Some(&seed), 1)
        .expect("the solve runs");
    assert!(
        free.success()[0],
        "the same seed must succeed without the box"
    );
    assert_eq!(free.collision_cost().data()[0], 0.0);
    assert_eq!(
        free.lbfgs_candidates(),
        0,
        "exit_early must skip the collision stage when the seed succeeds"
    );
}

#[test]
fn ik_golden_unique_solution_merges_rounded_rows() {
    let kinematics = two_link_kinematics(false);
    let mut solver = IkSolver::new(kinematics.clone(), two_link_cfg()).expect("the solver builds");
    let goal = goal_from(&kinematics, &[0.2, 0.9]);
    let result = solver
        .solve_pose(&goal, None, None, 4)
        .expect("the solve runs");
    let successful = result.success().iter().filter(|success| **success).count();
    let unique = result
        .unique_solutions(2)
        .expect("the unique solutions build");
    assert_eq!(unique.shape()[1], 2);
    assert!(unique.shape()[0] <= successful);
    assert!(unique.data().iter().all(|value| value.is_finite()));
    let mut keys: Vec<Vec<i64>> = Vec::new();
    for row in 0..unique.shape()[0] {
        let key: Vec<i64> = unique.data()[row * 2..(row + 1) * 2]
            .iter()
            .map(|value| (value * 100.0).round_ties_even() as i64)
            .collect();
        assert!(!keys.contains(&key), "unique rows must have distinct keys");
        keys.push(key);
    }
    let solver_unique = solver
        .get_unique_solution(2)
        .expect("the stored result supports unique solutions");
    assert_eq!(solver_unique.data(), unique.data());
    assert!(matches!(
        solver.get_unique_solution(9),
        Err(IkError::InvalidInput { .. })
    ));
    let fresh = IkSolver::new(kinematics, two_link_cfg()).expect("the solver builds");
    assert!(matches!(
        fresh.get_unique_solution(2),
        Err(IkError::InvalidInput { .. })
    ));
}

#[test]
fn ik_golden_franka_fk_round_trip() {
    let root = repo_root();
    let cfg = IkSolverCfg {
        max_batch_size: 4,
        num_seeds: 12,
        lbfgs_iterations: 25,
        ..IkSolverCfg::default()
    };
    let mut solver = IkSolver::from_robot_file(
        root.join("curobo/content/configs/robot/franka.yml"),
        root.join("curobo/content/assets"),
        cfg,
    )
    .expect("the Franka solver builds");
    assert_eq!(solver.kinematics().dof(), 7);
    assert_eq!(solver.tool_frames(), ["panda_hand".to_owned()]);
    let default = [0.0f32, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8];
    let samples = [
        [0.3f32, -1.1, 0.2, -2.2, 0.1, 1.4, 0.9],
        [-0.4, -1.4, -0.3, -2.6, -0.2, 1.6, 0.7],
    ];
    let mut all: Vec<&[f32]> = vec![&default];
    all.extend(samples.iter().map(|sample| sample.as_slice()));
    let poses = forward_poses(solver.kinematics(), &all);
    let goals = GoalToolPose::from_poses(&[("panda_hand".to_owned(), poses)], 1)
        .expect("the Franka goals build");
    let current = joint_state(solver.kinematics(), &default, true);
    let result = solver
        .solve_pose(&goals, Some(&current), None, 1)
        .expect("the Franka solve runs");
    let goal_rows = goals
        .get_link_pose("panda_hand")
        .expect("the goal keeps the panda_hand link");
    for batch in 0..all.len() {
        assert!(result.success()[batch], "Franka sample {batch} must solve");
        assert!(result.position_error().data()[batch] <= 0.005);
        assert!(result.rotation_error().data()[batch] <= 0.05);
        let solution = returned_position(&result, batch, 0);
        let reached = forward_poses(solver.kinematics(), &[&solution]);
        for axis in 0..3 {
            let expected = goal_rows.position().data()[batch * 3 + axis];
            let actual = reached.position().data()[axis];
            assert!(
                (actual - expected).abs() <= 1.0e-3,
                "Franka sample {batch} axis {axis}: {actual} vs {expected}"
            );
        }
    }
    let full = solver
        .full_joint_solution(&result)
        .expect("the locked joints append");
    assert_eq!(full.dof(), 9);
    assert_eq!(
        full.joint_names().expect("the full state keeps names"),
        solver.kinematics().model().non_fixed_joint_names()
    );
}
