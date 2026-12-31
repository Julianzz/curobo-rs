// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic MPC goldens for the fixed-target controller.
//!
//! The rollout constants below were computed with an independent float32
//! reference implementation of the documented quadratic objective, not with
//! the Rust controller. They pin shift/tail ordering, candidate ranking,
//! acceptance, typed failures, and zero per-step allocation. Python-oracle MPC
//! parity and CUDA parity remain G3-blocked: no CUDA host is available here.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use curobo_kinematics::Kinematics;
use curobo_model::{KinematicsCfg, KinematicsModel, SphereBuffer, UrdfModel};
use curobo_solver::{
    MpcConfig, MpcController, MpcError, MpcFailure, MpcGoalSource, MpcRelativeTransformTarget,
    MpcStatus,
};
use curobo_types::{GoalToolPose, JointState, Pose, Tensor};

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: UB category 13 (library contract). Every method below delegates allocation
// to `System`, which upholds `GlobalAlloc`'s alignment, lifetime and thread-safety
// contract; the extra counters are thread-local and cannot race with other threads.
unsafe impl GlobalAlloc for CountingAllocator {
    // SAFETY: UB category 13. `GlobalAlloc` callers guarantee a valid, nonzero `Layout`;
    // `System::alloc` returns an aligned block or null and this call never dereferences
    // the pointer. `record` only mutates thread-local counters.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        // SAFETY: UB category 13. `layout` is the nonzero layout guaranteed by the
        // `GlobalAlloc::alloc` caller; forwarding it to `System` preserves alignment
        // and allocation ownership, and the result is returned without dereference.
        unsafe { System.alloc(layout) }
    }

    // SAFETY: UB category 12. The `GlobalAlloc` caller guarantees `ptr` came from this
    // allocator with the same `layout`; `System::dealloc` frees exactly that live block
    // and the pointer is never used again by the counting wrapper.
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: UB category 12. `ptr` and `layout` are the original pair from a live
        // allocation made by this allocator, as required by `GlobalAlloc::dealloc`;
        // `System::dealloc` frees that block exactly once.
        unsafe { System.dealloc(ptr, layout) };
    }

    // SAFETY: UB categories 3 and 12. The `GlobalAlloc` caller guarantees `ptr` came
    // from this allocator and `layout` describes that live block with nonzero `new_size`;
    // `System::realloc` preserves the overlap and frees the old block. `record` is thread-local.
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        // SAFETY: UB categories 3 and 12. `ptr` and `layout` describe a live block from
        // this allocator and `new_size` is nonzero, as required by `GlobalAlloc::realloc`;
        // `System::realloc` owns the move/copy and frees the old block.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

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

const TWO_TOOL_URDF: &str = r#"<?xml version="1.0"?>
<robot name="two_link">
  <link name="base"/>
  <link name="link1"/>
  <link name="link2"/>
  <link name="tool"/>
  <link name="tool2"/>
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
  <joint name="tool2_fixed" type="fixed">
    <parent link="link2"/>
    <child link="tool2"/>
    <origin xyz="0.3 0.2 0" rpy="0 0 0.5"/>
  </joint>
</robot>
"#;

fn two_tool_kinematics() -> Kinematics {
    let cfg = KinematicsCfg {
        format_version: None,
        grasp_contact_link_names: None,
        asset_root_path: None,
        base_link: "base".to_owned(),
        collision_link_names: Vec::new(),
        collision_sphere_buffer: Some(SphereBuffer::Scalar(0.0)),
        collision_spheres: None,
        cspace: None,
        tool_frames: vec!["tool".to_owned(), "tool2".to_owned()],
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
    let urdf = UrdfModel::parse(TWO_TOOL_URDF, "two_tool.urdf").expect("the URDF parses");
    Kinematics::new(KinematicsModel::from_config(&cfg, &urdf).expect("the model builds"))
}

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
    let urdf = UrdfModel::parse(TWO_LINK_URDF, "two_link.urdf").expect("the URDF parses");
    Kinematics::new(KinematicsModel::from_config(&cfg, &urdf).expect("the model builds"))
}

fn joint_state(values: &[f32]) -> JointState {
    JointState::from_position(
        Tensor::new(&[1, values.len()], values.to_vec()).expect("the layout is valid"),
        None,
    )
    .expect("the state is valid")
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

fn tool_poses(kinematics: &Kinematics, values: &[f32]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let state = kinematics
        .forward(&joint_state(values))
        .expect("forward kinematics evaluates the model");
    let tool = state.tool_poses();
    let links = kinematics.tool_frames().len();
    let positions = tool.position().data();
    let quaternions = tool.quaternion().data();
    (
        (0..links)
            .map(|link| positions[link * 3..link * 3 + 3].to_vec())
            .collect(),
        (0..links)
            .map(|link| quaternions[link * 4..link * 4 + 4].to_vec())
            .collect(),
    )
}

fn controller(cfg: MpcConfig) -> MpcController {
    MpcController::setup(two_link_kinematics(), cfg).expect("the controller builds")
}

fn golden_config() -> MpcConfig {
    MpcConfig {
        horizon: 2,
        iterations: 8,
        dt: 0.1,
        candidate_dts: vec![0.05, 0.1, 0.2],
        goal_weight: 1.0,
        velocity_weight: 0.02,
        acceleration_weight: 0.001,
        cost_limit: f32::INFINITY,
        scene_collision_weight: 10_000.0,
        self_collision_weight: 100_000.0,
    }
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance,
            "joint {index}: got {a}, expected {e}"
        );
    }
}

#[test]
fn mpc_golden_shift_acceptance_ranking() {
    let mut mpc = controller(golden_config());
    mpc.update_current_state(&joint_state(&[0.0, 0.0])).unwrap();
    mpc.update_goal_joint_state(&joint_state(&[0.4, -0.2]))
        .unwrap();
    assert_eq!(mpc.goal_source(), MpcGoalSource::Joint);
    assert!(mpc.is_initialized());

    let status = mpc.optimize_action_sequence().unwrap();
    assert!(status.is_success());
    assert_eq!(mpc.candidate_ranking(), &[2, 1, 0]);
    assert_eq!(mpc.accepted_candidate(), Some(2));
    let costs = mpc.candidate_costs();
    assert!(costs[2] < costs[1] && costs[1] < costs[0]);
    assert!(costs.iter().all(|cost| cost.is_finite() && *cost >= 0.0));
    assert_eq!(mpc.candidate_dts(), &[0.05, 0.1, 0.2]);

    let before = mpc.action_sequence().unwrap().to_vec();
    let tail = mpc.tail().unwrap().to_vec();
    mpc.shift().unwrap();
    let after = mpc.action_sequence().unwrap();
    for row in 0..2 {
        assert_eq!(
            &after[row * 2..row * 2 + 2],
            &before[(row + 1) * 2..(row + 1) * 2 + 2]
        );
    }
    assert_eq!(&after[4..6], tail.as_slice());
    assert_eq!(mpc.reuse_counters().shifts, 1);

    assert_eq!(mpc.accept_candidate(0).unwrap(), 0);
    assert_eq!(mpc.accepted_candidate(), Some(0));
    assert_eq!(mpc.accept_best_candidate().unwrap(), 2);
    assert!(matches!(
        mpc.accept_candidate(3),
        Err(MpcError::InvalidInput(_))
    ));

    mpc.update_dt(0.2).unwrap();
    assert_eq!(mpc.candidate_dts(), &[0.1, 0.2, 0.4]);
    assert_eq!(mpc.dt(), 0.2);
    assert!(matches!(mpc.update_dt(0.0), Err(MpcError::InvalidInput(_))));
}

#[test]
fn mpc_golden_rollout() {
    let mut mpc = controller(golden_config());
    mpc.update_current_state(&joint_state(&[0.0, 0.0])).unwrap();
    mpc.update_goal_joint_state(&joint_state(&[0.4, -0.2]))
        .unwrap();

    let actions: [[f32; 2]; 3] = [
        [0.14052847, -0.070264235],
        [0.249_550_8, -0.124_775_4],
        [0.318_491_8, -0.159_245_9],
    ];
    let costs: [f32; 3] = [0.15347095, 0.051_497_69, 0.015491091];
    for (step, (expected_action, expected_cost)) in actions.iter().zip(costs).enumerate() {
        let status = mpc.step().unwrap();
        match status {
            MpcStatus::Solved { cost, .. } => assert!((cost - expected_cost).abs() <= 2.0e-5),
            other => panic!("step {} returned {other:?}", step + 1),
        }
        assert_close(mpc.applied_action().unwrap(), expected_action, 2.0e-5);
        let next = *expected_action;
        mpc.update_current_state(&joint_state(&next)).unwrap();
    }

    let statuses = mpc.reuse_counters();
    assert_eq!(statuses.shifts, 3);
    assert_eq!(statuses.accepted_candidates, 3);
    assert_eq!(statuses.hot_path_allocations, 0);
}

#[test]
fn mpc_golden_typed_failures() {
    let mut mpc = controller(golden_config());
    assert_eq!(mpc.step(), Err(MpcError::Uninitialized));
    assert!(mpc.next_action().is_none());

    assert!(matches!(
        mpc.update_goal_joint_state(&joint_state(&[4.0, 0.0])),
        Err(MpcError::GoalLimitViolation { index: 0, .. })
    ));
    assert!(matches!(
        mpc.update_current_state(&joint_state(&[0.0, -9.0])),
        Err(MpcError::StateLimitViolation { index: 1, .. })
    ));

    let mut failing = controller(MpcConfig {
        cost_limit: 1.0e-6,
        ..golden_config()
    });
    failing
        .update_current_state(&joint_state(&[0.0, 0.0]))
        .unwrap();
    failing
        .update_goal_joint_state(&joint_state(&[0.4, -0.2]))
        .unwrap();
    let status = failing.step().unwrap();
    match status {
        MpcStatus::Failed {
            failure: MpcFailure::Infeasible,
            cost,
            ..
        } => assert!(cost > 1.0e-6),
        other => panic!("expected typed infeasible failure, got {other:?}"),
    }
    assert!(failing.next_action().is_none());

    assert!(matches!(
        MpcController::setup(
            two_link_kinematics(),
            MpcConfig {
                cost_limit: f32::NAN,
                ..golden_config()
            },
        ),
        Err(MpcError::InvalidConfig(_))
    ));

    let rebuilt = MpcController::setup(
        two_link_kinematics(),
        MpcConfig {
            horizon: 0,
            ..golden_config()
        },
    );
    assert!(rebuilt.is_err());
}

#[test]
fn mpc_golden_cartesian_goal_and_reset() {
    let mut mpc = controller(golden_config());
    mpc.update_current_state(&joint_state(&[0.0, 0.0])).unwrap();
    let target = tool_pose(&two_link_kinematics(), &[0.4, -0.2]);
    let goal = GoalToolPose::from_poses(&[("tool".to_owned(), target.clone())], 1)
        .expect("the Cartesian goal builds");
    mpc.update_goal_tool_poses(&goal).unwrap();
    assert_eq!(mpc.goal_source(), MpcGoalSource::Cartesian);
    let converted = mpc.goal().unwrap().to_vec();
    assert_close(
        tool_pose(&two_link_kinematics(), &converted)
            .position()
            .data(),
        target.position().data(),
        5.0e-2,
    );

    mpc.update_current_state(&joint_state(&[0.1, 0.0])).unwrap();
    assert_close(
        tool_pose(&two_link_kinematics(), mpc.goal().unwrap())
            .position()
            .data(),
        target.position().data(),
        5.0e-2,
    );
    assert!(mpc.step().unwrap().is_success());

    mpc.reset_cartesian();
    assert_eq!(mpc.goal_source(), MpcGoalSource::None);
    assert_eq!(mpc.step(), Err(MpcError::Uninitialized));
}

#[test]
fn mpc_golden_zero_allocations_after_warmup() {
    let mut mpc = controller(golden_config());
    mpc.update_current_state(&joint_state(&[0.0, 0.0])).unwrap();
    mpc.update_goal_joint_state(&joint_state(&[0.4, -0.2]))
        .unwrap();

    for _ in 0..20 {
        assert!(mpc.step().unwrap().is_success());
    }
    let before = mpc.reuse_counters();
    ALLOCATIONS.with(|count| count.set(0));
    for _ in 0..1000 {
        assert!(mpc.step().unwrap().is_success());
    }
    let counted = ALLOCATIONS.with(|count| count.get());
    let after = mpc.reuse_counters();
    assert_eq!(counted, 0, "1000 hot steps allocated {counted} times");
    assert_eq!(after.hot_path_allocations, 0);
    assert_eq!(after.buffer_allocations, before.buffer_allocations);
    assert_eq!(after.shifts - before.shifts, 1000);
}

#[test]
fn mpc_collision_weights_validate_and_surface() {
    let mut cfg = golden_config();
    cfg.scene_collision_weight = 123.0;
    cfg.self_collision_weight = 456.0;
    let mpc = controller(cfg);
    assert_eq!(mpc.scene_collision_weight(), 123.0);
    assert_eq!(mpc.self_collision_weight(), 456.0);

    for invalid in [
        MpcConfig {
            scene_collision_weight: -1.0,
            ..golden_config()
        },
        MpcConfig {
            scene_collision_weight: f32::NAN,
            ..golden_config()
        },
        MpcConfig {
            self_collision_weight: -1.0,
            ..golden_config()
        },
        MpcConfig {
            self_collision_weight: f32::INFINITY,
            ..golden_config()
        },
    ] {
        assert!(matches!(
            MpcController::setup(two_link_kinematics(), invalid),
            Err(MpcError::InvalidConfig(_))
        ));
    }
}

#[test]
fn mpc_relative_target_validates_and_clears_on_reset() {
    let mut mpc = controller(golden_config());
    let target = MpcRelativeTransformTarget::new(
        "tool".to_owned(),
        vec!["tool".to_owned()],
        Tensor::new(&[1, 1, 3], vec![0.0; 3]).unwrap(),
        Tensor::new(&[1, 1, 4], vec![1.0, 0.0, 0.0, 0.0]).unwrap(),
    )
    .unwrap();
    mpc.update_tool_relative_transform_target(&target).unwrap();
    assert_eq!(mpc.tool_relative_transform_target(), Some(&target));

    let unknown = MpcRelativeTransformTarget::new(
        "ghost".to_owned(),
        vec!["ghost".to_owned()],
        Tensor::new(&[1, 1, 3], vec![0.0; 3]).unwrap(),
        Tensor::new(&[1, 1, 4], vec![1.0, 0.0, 0.0, 0.0]).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        mpc.update_tool_relative_transform_target(&unknown),
        Err(MpcError::InvalidInput(_))
    ));
    assert!(matches!(
        MpcRelativeTransformTarget::new(
            "tool".to_owned(),
            vec!["tool".to_owned()],
            Tensor::new(&[1, 1, 3], vec![0.0; 3]).unwrap(),
            Tensor::new(&[1, 1, 4], vec![0.0; 4]).unwrap(),
        ),
        Err(MpcError::InvalidInput(_))
    ));
    mpc.reset();
    assert!(mpc.tool_relative_transform_target().is_none());
}

#[test]
fn mpc_seed_goal_reset_and_default_goal() {
    let mut mpc = controller(golden_config());
    assert_eq!(
        mpc.update_seed_trajectory_from_goal_state(&joint_state(&[0.4, -0.2])),
        Err(MpcError::Uninitialized)
    );
    mpc.update_current_state(&joint_state(&[0.0, 0.0])).unwrap();
    mpc.update_goal_joint_state(&joint_state(&[0.4, -0.2]))
        .unwrap();
    mpc.update_seed_trajectory_from_goal_state(&joint_state(&[0.4, -0.2]))
        .unwrap();
    assert!(mpc.optimize_action_sequence().unwrap().is_success());

    mpc.reset_robot(&joint_state(&[0.1, 0.2])).unwrap();
    assert_eq!(mpc.current_state().unwrap(), &[0.1, 0.2]);
    assert_eq!(mpc.status(), MpcStatus::Uninitialized);
    assert!(matches!(
        mpc.reset_robot_id(&joint_state(&[0.1, 0.2]), &[1]),
        Err(MpcError::InvalidInput(_))
    ));
    mpc.reset_robot_id(&joint_state(&[0.1, 0.2]), &[0]).unwrap();
    assert!(mpc.optimize_action_sequence().unwrap().is_success());

    let mut fresh = controller(golden_config());
    assert_eq!(
        fresh.set_default_goal_from_current_state(&joint_state(&[0.0, 0.0])),
        Err(MpcError::Uninitialized)
    );
    fresh
        .update_current_state(&joint_state(&[0.0, 0.0]))
        .unwrap();
    fresh
        .set_default_goal_from_current_state(&joint_state(&[0.0, 0.0]))
        .unwrap();
    assert_eq!(fresh.goal_source(), MpcGoalSource::Cartesian);
    assert!(fresh.step().unwrap().is_success());
}

#[test]
fn mpc_safe_deceleration_is_finite_bounded_and_validated() {
    let cfg = golden_config();
    let horizon = cfg.horizon;
    let mpc = controller(cfg);
    let position = Tensor::new(&[1, 2], vec![0.0, 0.0]).unwrap();
    let velocity = Tensor::new(&[1, 2], vec![0.5, -0.2]).unwrap();
    let moving = JointState::new(position.clone(), Some(velocity), None, None, None, None).unwrap();
    let trajectory = mpc
        .prepare_safe_deceleration_trajectory(
            &moving,
            &[true],
            Some(0.25),
            Some("exponential"),
            2.0,
        )
        .unwrap();
    assert_eq!(trajectory.shape(), &[1, horizon, 2]);
    assert!(trajectory.data().iter().all(|value| value.is_finite()));
    let kinematics = two_link_kinematics();
    let limits = kinematics.model().joint_limits();
    for row in trajectory.data().chunks_exact(2).take(horizon) {
        for (value, limit) in row.iter().zip(limits.iter()) {
            assert!(*value >= limit.lower && *value <= limit.upper);
        }
    }
    let hold = JointState::from_position(position, None).unwrap();
    let held = mpc
        .prepare_safe_deceleration_trajectory(&hold, &[true], None, None, 2.0)
        .unwrap();
    assert!(held.data().chunks_exact(2).all(|row| row == [0.0, 0.0]));
    assert!(matches!(
        mpc.prepare_safe_deceleration_trajectory(&moving, &[true], Some(0.2), Some("linear"), 2.0,),
        Err(MpcError::InvalidInput(_))
    ));
    assert!(matches!(
        mpc.prepare_safe_deceleration_trajectory(&moving, &[true, false], None, None, 2.0),
        Err(MpcError::InvalidInput(_))
    ));
    assert!(matches!(
        mpc.prepare_safe_deceleration_trajectory(&moving, &[true], Some(-0.1), None, 2.0),
        Err(MpcError::InvalidInput(_))
    ));
}

#[test]
fn mpc_graph_seed_methods_report_unsupported_without_success() {
    let mut mpc = controller(golden_config());
    assert!(matches!(
        mpc.warmup_graph_seed(2),
        Err(MpcError::GraphSeedUnsupported(_))
    ));
    assert_eq!(mpc.graph_seed_warmup_requests(), 1);
    assert!(matches!(
        mpc.warmup_graph_seed(0),
        Err(MpcError::InvalidInput(_))
    ));
    mpc.update_current_state(&joint_state(&[0.0, 0.0])).unwrap();
    let target = tool_pose(&two_link_kinematics(), &[0.4, -0.2]);
    let goal = GoalToolPose::from_poses(&[("tool".to_owned(), target)], 1).unwrap();
    assert!(matches!(
        mpc.update_goal_tool_poses_with_graph_seed(&goal, Some(&joint_state(&[0.0, 0.0])), true),
        Err(MpcError::GraphSeedUnsupported(_))
    ));
    assert_eq!(mpc.graph_seed_update_requests(), 1);
    assert!(mpc.next_action().is_none());
}

#[test]
fn mpc_golden_multi_tool_frame_goal_is_honoured() {
    // The MPC Cartesian goal goes through the trajectory optimizer's IK
    // endpoint, which validates the goal's tool frames against the model and
    // runs the pose cost over every link. A two-frame goal on a two-frame
    // model must therefore reach both frames; a goal that omits one frame is
    // rejected instead of silently using the first one.
    let kinematics = two_tool_kinematics();
    let mut mpc =
        MpcController::setup(kinematics.clone(), golden_config()).expect("the controller builds");
    mpc.update_current_state(&joint_state(&[0.0, 0.0]))
        .expect("the current state is accepted");
    let source = [0.5f32, -0.3];
    let (source_positions, source_quaternions) = tool_poses(&kinematics, &source);
    let mut entries = Vec::new();
    for frame in 0..2 {
        let pose = Pose::new(
            Tensor::new(&[1, 3], source_positions[frame].clone()).expect("valid"),
            Tensor::new(&[1, 4], source_quaternions[frame].clone()).expect("valid"),
        )
        .expect("valid");
        entries.push((kinematics.tool_frames()[frame].clone(), pose));
    }
    let goal = GoalToolPose::from_poses(&entries, 1).expect("the two-frame goal builds");
    mpc.update_goal_tool_poses(&goal)
        .expect("a two-frame goal is accepted");
    assert_eq!(mpc.goal_source(), MpcGoalSource::Cartesian);
    let converted = mpc.goal().expect("a joint goal was derived").to_vec();
    let (solved_positions, solved_quaternions) = tool_poses(&kinematics, &converted);
    for frame in 0..2 {
        for axis in 0..3 {
            assert!(
                (solved_positions[frame][axis] - source_positions[frame][axis]).abs() <= 5.0e-2,
                "frame {frame} axis {axis}: solved {:?} vs goal {:?}",
                solved_positions[frame],
                source_positions[frame]
            );
        }
        for component in 0..4 {
            assert!(
                (solved_quaternions[frame][component] - source_quaternions[frame][component]).abs()
                    <= 0.1,
                "frame {frame} quaternion component {component}: solved {:?} vs goal {:?}",
                solved_quaternions[frame],
                source_quaternions[frame]
            );
        }
    }

    // A subset goal (one frame of a two-frame model) is a typed rejection.
    let subset = GoalToolPose::from_poses(&entries[..1], 1).expect("the subset goal builds");
    assert!(matches!(
        mpc.update_goal_tool_poses(&subset),
        Err(MpcError::CartesianGoal(_))
    ));
}
