// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contract tests for the public value types, exercised the way a solver crate
//! consumes them.

use curobo_types::{
    DType, GoalToolPose, JointState, NameError, Pose, ShapeError, SplineTrajectory, Tensor,
    ToolPose, TrajectoryTiming, TypeError, UniformTiming,
};

fn names(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

fn franka_state() -> JointState {
    let positions: Vec<f32> = (0..7).map(|index| index as f32 * 0.1).collect();
    JointState::new(
        Tensor::new(&[1, 7], positions).unwrap(),
        Some(Tensor::new(&[1, 7], vec![0.5; 7]).unwrap()),
        None,
        None,
        Some(Tensor::new(&[1], vec![0.02]).unwrap()),
        Some(names(&[
            "panda_joint1",
            "panda_joint2",
            "panda_joint3",
            "panda_joint4",
            "panda_joint5",
            "panda_joint6",
            "panda_joint7",
        ])),
    )
    .unwrap()
}

#[test]
fn reorder_between_python_and_planner_order_preserves_values() {
    let python_order = franka_state().joint_names().unwrap().to_vec();
    let state = franka_state();
    let planner_order = names(&["panda_joint4", "panda_joint1", "panda_joint7"]);
    let reordered = state.reorder(&planner_order).unwrap();

    assert_eq!(reordered.joint_names().unwrap(), planner_order.as_slice());
    let expected: Vec<f32> = planner_order
        .iter()
        .map(|name| {
            let index = python_order
                .iter()
                .position(|candidate| candidate == name)
                .unwrap();
            state.position().data()[index]
        })
        .collect();
    assert_eq!(reordered.position().data(), expected.as_slice());
    assert_eq!(reordered.velocity().unwrap().data(), [0.5; 3]);
    assert_eq!(reordered.dt().unwrap().data(), [0.02]);
    assert_eq!(state.position().data(), [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
}

#[test]
fn reorder_with_a_missing_joint_name_is_a_name_error() {
    let result = franka_state().reorder(&names(&["panda_joint1", "panda_ghost"]));
    match result {
        Err(TypeError::Name(NameError::UnknownJoint { name })) => {
            assert_eq!(name, "panda_ghost");
        }
        other => panic!("expected NameError::UnknownJoint, got {other:?}"),
    }
}

#[test]
fn spline_timing_length_mismatch_is_a_shape_error() {
    let timing = TrajectoryTiming::Uniform(
        UniformTiming::new(Tensor::new(&[1], vec![0.1]).unwrap()).unwrap(),
    );
    let result = SplineTrajectory::new(
        Tensor::zeros(&[2, 4, 1]).unwrap(),
        names(&["joint0"]),
        timing,
    );
    match result {
        Err(TypeError::Shape(ShapeError::Mismatch {
            what: "uniform.knot_dt",
            expected,
            got,
        })) => {
            assert_eq!(expected, vec![2]);
            assert_eq!(got, vec![1]);
        }
        other => panic!("expected ShapeError::Mismatch, got {other:?}"),
    }
}

#[test]
fn tool_pose_to_goal_pose_keeps_the_link_axis() {
    let tool = ToolPose::new(
        names(&["panda_hand", "panda_leftfinger"]),
        Tensor::zeros(&[1, 1, 2, 3]).unwrap(),
        Tensor::new(&[1, 1, 2, 4], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).unwrap(),
    )
    .unwrap();
    let goal: GoalToolPose = tool.as_goal().unwrap();
    assert_eq!(goal.shape(), [1, 1, 2, 1]);
    assert_eq!(goal.tool_frames(), tool.tool_frames());
    let single = goal.broadcast_batch(4).unwrap();
    assert_eq!(single.shape(), [4, 1, 2, 1]);
}

#[test]
fn pose_batches_validate_and_broadcast_from_outside_the_crate() {
    let pose = Pose::from_list([0.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]).unwrap();
    let broadcast = pose.broadcast_to(&[3]).unwrap();
    assert_eq!(broadcast.position().shape(), [3, 3]);
    assert!(matches!(
        Pose::new(
            Tensor::zeros(&[3, 4]).unwrap(),
            Tensor::new(&[3, 4], vec![1.0; 12]).unwrap(),
        ),
        Err(TypeError::Shape(ShapeError::LastDimension {
            what: "pose.position",
            expected: 3,
            got: 4,
        }))
    ));
}

#[test]
fn mismatched_tool_names_are_typed_from_outside_the_crate() {
    let result = ToolPose::new(
        names(&["panda_hand"]),
        Tensor::zeros(&[1, 1, 2, 3]).unwrap(),
        Tensor::new(&[1, 1, 2, 4], vec![1.0; 8]).unwrap(),
    );
    assert!(matches!(
        result,
        Err(TypeError::Name(NameError::ToolFrameCount {
            frames: 1,
            links: 2
        }))
    ));
}

#[test]
fn clone_is_deep_and_dtypes_stay_float32() {
    let mut state = franka_state();
    let cloned = state.clone();
    state.position_mut().data_mut()[0] = 9.0;
    assert_eq!(cloned.position().data()[0], 0.0);
    assert_eq!(DType::F32.size_bytes(), 4);
}
