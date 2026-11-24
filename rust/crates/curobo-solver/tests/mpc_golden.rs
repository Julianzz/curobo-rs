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
use curobo_solver::{MpcConfig, MpcController, MpcError, MpcFailure, MpcGoalSource, MpcStatus};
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
