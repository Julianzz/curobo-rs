// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A warmed planner must serve repeated pose requests without heap allocation.
//!
//! This covers the default configuration, `num_seeds == 1`: a multi-seed solve
//! (T5) allocates its per-seed summary vector by design.
//!
//! Python-oracle parity and CUDA parity remain G3-blocked; this is a
//! self-consistency allocation contract for the shipped CPU planner.

use curobo_kinematics::Kinematics;
use curobo_model::{CollisionSphere, KinematicsCfg, KinematicsModel, SphereBuffer, UrdfModel};
use curobo_motion::{MotionPlanner, MotionPlannerConfig};
use curobo_types::{GoalToolPose, JointState, Pose, Tensor};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    // SAFETY: every method delegates to `System`, which upholds GlobalAlloc's
    // alignment, ownership, and thread-safety contract; counters are thread-local.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        // SAFETY: the caller guarantees a valid nonzero layout, forwarded unchanged.
        unsafe { System.alloc(layout) }
    }

    // SAFETY: `System` zero-fills the caller's valid layout exactly once.
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        // SAFETY: the caller guarantees a valid nonzero layout, forwarded unchanged.
        unsafe { System.alloc_zeroed(layout) }
    }

    // SAFETY: pointer and layout come from a live allocation made by this allocator.
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the original pair is freed exactly once by `System`.
        unsafe { System.dealloc(ptr, layout) };
    }

    // SAFETY: pointer and layout come from a live allocation made by this allocator.
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        // SAFETY: the caller guarantees a live block and nonzero size; `System`
        // preserves the overlap and frees the old block.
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
        collision_link_names: vec!["link1".to_owned(), "link2".to_owned(), "tool".to_owned()],
        collision_sphere_buffer: Some(SphereBuffer::Scalar(0.0)),
        collision_spheres: Some(vec![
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
        ]),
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
        .expect("the state")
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
    GoalToolPose::from_poses(&[("tool".to_owned(), pose)], 1).expect("the goal builds")
}

#[test]
fn warmed_plan_pose_allocates_nothing_for_one_thousand_calls() {
    // Default `num_seeds == 1`; see the module note for the multi-seed exception.
    let mut planner = MotionPlanner::new(two_link_kinematics(), MotionPlannerConfig::default())
        .expect("the planner builds");
    let kinematics = Kinematics::new(
        KinematicsModel::from_config(
            &KinematicsCfg {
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
            },
            &UrdfModel::parse(TWO_LINK_URDF, "two_link.urdf").expect("the URDF parses"),
        )
        .expect("the model builds"),
    );
    let start = joint_state(&[0.0, 0.0]);
    let goal = goal_from(&kinematics, &[0.2, -0.3]);
    planner
        .warmup(&start, &goal, 1, true)
        .expect("the warmup runs");

    ALLOCATIONS.with(|count| count.set(0));
    for call in 0..1_000 {
        let result = planner
            .plan_pose(&goal, &start, 1)
            .expect("the pose plan runs");
        assert!(result.any_success(), "warmed call {call} must succeed");
    }
    let count = ALLOCATIONS.with(Cell::get);
    assert_eq!(
        count, 0,
        "1000 warmed plan_pose calls allocated {count} times"
    );
}
