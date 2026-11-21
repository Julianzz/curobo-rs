// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Golden values and analytic gradients for every `curobo-cost` term.
//!
//! The expectations are independent scalar evaluations of the documented cost
//! formulas (the same definitions the Python kernels implement) and, for the
//! smooth non-quadratic pose metrics, a central-difference self-consistency
//! check. Every comparison uses an absolute tolerance of `1e-5`; fixtures whose
//! values come from a real Franka forward-kinematics pass are marked in the
//! test names, and the Python-oracle cost suite is `blocked` by G3 because this
//! workspace has no CUDA host.

use std::path::{Path, PathBuf};

use curobo_collision::{
    Cuboid, Scene, SceneCapacity, SceneCollision, SceneCollisionCfg, SelfCollision,
    SelfCollisionCfg, SelfCollisionTable, SweptCollision, SweptCollisionCfg,
};
use curobo_cost::{
    BaseCostCfg, Bounds, CSpaceCostCfg, CSpaceCostType, CSpaceDistCost, CSpaceDistCostCfg,
    CostError, CostRegistration, CostType, JointLimits, PoseErrorFrame, PositionCSpaceCost,
    PositionCSpaceInputs, SceneCollisionCost, SceneCollisionCostCfg, SelfCollisionCost,
    SelfCollisionCostCfg, StateCSpaceCost, StateCSpaceInputs, SupportPolygonCost,
    SupportPolygonCostCfg, ToolPoseCost, ToolPoseCostCfg, ToolPoseCriteria,
    ToolRelativeTransformCost, ToolRelativeTransformCostCfg, ToolRelativeTransformCriteria,
    ToolVelocityLimitCost, ToolVelocityLimitCostCfg, ToolVelocityLimitCriteria,
};
use curobo_kinematics::Kinematics;
use curobo_model::KinematicsModel;
use curobo_optim::{
    Lbfgs, LbfgsConfig, LineSearchConfig, LineSearchStrategy, Objective, OptimError,
};
use curobo_types::{GoalToolPose, JointState, Se3, Tensor, ToolPose};
use yaml_rust2::{Yaml, YamlLoader};

/// Absolute tolerance of every analytic comparison.
const ATOL: f32 = 1e-5;
/// Step of the central-difference self-consistency checks.
const FD_STEP: f32 = 1e-2;
/// Step of the quaternion finite differences, whose metric is not quadratic.
const QUAT_FD_STEP: f32 = 2e-3;

fn tensor(shape: &[usize], data: Vec<f32>) -> Tensor {
    Tensor::new(shape, data).expect("the fixture tensor has the declared shape")
}

fn assert_close(what: &str, actual: &[f32], expected: &[f32], atol: f32) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        let error = (actual - expected).abs();
        assert!(
            error <= atol,
            "{what}[{index}]: {actual} vs {expected}, |error| {error} > {atol}"
        );
    }
}

fn central_difference(
    mut evaluate: impl FnMut(&[f32]) -> f32,
    values: &[f32],
    index: usize,
    step: f32,
) -> f32 {
    let mut plus = values.to_vec();
    let mut minus = values.to_vec();
    plus[index] += step;
    minus[index] -= step;
    0.5 * (evaluate(&plus) - evaluate(&minus)) / step
}

fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let (aw, av) = (a[0], [a[1], a[2], a[3]]);
    let (bw, bv) = (b[0], [b[1], b[2], b[3]]);
    [
        aw * bw - av[0] * bv[0] - av[1] * bv[1] - av[2] * bv[2],
        aw * bv[0] + bw * av[0] + av[1] * bv[2] - av[2] * bv[1],
        aw * bv[1] + bw * av[1] + av[2] * bv[0] - av[0] * bv[2],
        aw * bv[2] + bw * av[2] + av[0] * bv[1] - av[1] * bv[0],
    ]
}

fn one_dof_limits() -> JointLimits {
    JointLimits::new(
        Bounds::new("position", vec![-1.0], vec![1.0]).unwrap(),
        Bounds::new("velocity", vec![-2.0], vec![2.0]).unwrap(),
        Bounds::new("acceleration", vec![-15.0], vec![15.0]).unwrap(),
        Bounds::new("jerk", vec![-500.0], vec![500.0]).unwrap(),
        Bounds::new("effort", vec![-10.0], vec![10.0]).unwrap(),
    )
    .unwrap()
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn franka_model() -> KinematicsModel {
    KinematicsModel::from_robot_file(
        root().join("curobo/content/configs/robot/franka.yml"),
        root().join("curobo/content/assets"),
    )
    .expect("the committed Franka config and URDF load")
}

fn franka_kinematics(model: &KinematicsModel) -> Kinematics {
    Kinematics::new(model.clone())
}

fn franka_state() -> JointState {
    JointState::from_position(
        tensor(&[7], vec![0.1, -0.3, 0.2, -1.9, 0.1, 1.5, 0.7]),
        None,
    )
    .unwrap()
}

fn yaml_f32(node: &Yaml, what: &str) -> f32 {
    match node {
        Yaml::Real(text) => text.parse::<f32>().expect("the YAML real parses as f32"),
        Yaml::Integer(value) => *value as f32,
        other => panic!("{what}: expected a number, found {other:?}"),
    }
}

fn yaml_vec(node: &Yaml, what: &str) -> Vec<f32> {
    node.as_vec()
        .unwrap_or_else(|| panic!("{what}: expected a sequence"))
        .iter()
        .map(|value| yaml_f32(value, what))
        .collect()
}

fn load_yaml(path: impl AsRef<Path>) -> Yaml {
    let text = std::fs::read_to_string(path).expect("the YAML config is readable");
    YamlLoader::load_from_str(&text)
        .expect("the YAML config parses")
        .into_iter()
        .next()
        .expect("the YAML config has one document")
}

fn franka_limits(model: &KinematicsModel) -> JointLimits {
    let franka = load_yaml(root().join("curobo/content/configs/robot/franka.yml"));
    let kinematics = &franka["robot_cfg"]["kinematics"];
    let cspace = &kinematics["cspace"];
    let max_acceleration = yaml_f32(&cspace["max_acceleration"], "max_acceleration");
    let max_jerk = yaml_f32(&cspace["max_jerk"], "max_jerk");
    let dof = model.dof();
    let mut position_lower = Vec::with_capacity(dof);
    let mut position_upper = Vec::with_capacity(dof);
    let mut velocity_lower = Vec::with_capacity(dof);
    let mut velocity_upper = Vec::with_capacity(dof);
    let mut effort = Vec::with_capacity(dof);
    for limit in model.joint_limits() {
        position_lower.push(limit.lower);
        position_upper.push(limit.upper);
        velocity_lower.push(limit.velocity_lower);
        velocity_upper.push(limit.velocity_upper);
        effort.push(limit.effort);
    }
    JointLimits::new(
        Bounds::new("position", position_lower, position_upper).unwrap(),
        Bounds::new("velocity", velocity_lower, velocity_upper).unwrap(),
        Bounds::symmetric("acceleration", &vec![max_acceleration; dof]).unwrap(),
        Bounds::symmetric("jerk", &vec![max_jerk; dof]).unwrap(),
        Bounds::symmetric("effort", &effort).unwrap(),
    )
    .unwrap()
}

fn single_link_pose(position: &[f32], quaternion: &[f32], horizon: usize) -> ToolPose {
    ToolPose::new(
        vec!["tool".to_owned()],
        tensor(&[1, horizon, 1, 3], position.to_vec()),
        tensor(&[1, horizon, 1, 4], quaternion.to_vec()),
    )
    .unwrap()
}

fn goal_pose(frame: &str, positions: &[f32], quaternions: &[f32], goalset: usize) -> GoalToolPose {
    GoalToolPose::new(
        vec![frame.to_owned()],
        tensor(&[1, 1, 1, goalset, 3], positions.to_vec()),
        tensor(&[1, 1, 1, goalset, 4], quaternions.to_vec()),
    )
    .unwrap()
}

#[test]
fn cost_golden_cspace_position_bounds() {
    let cfg = CSpaceCostCfg::new(
        CSpaceCostType::Position,
        &[2.0, 0.0],
        &[0.1, 0.1],
        one_dof_limits(),
    )
    .unwrap()
    .with_compute_effort(false);
    let cost = PositionCSpaceCost::new(cfg).unwrap();
    let position = tensor(&[1, 3, 1], vec![-0.95, 0.0, 1.2]);
    let output = cost.forward(&PositionCSpaceInputs::new(&position)).unwrap();
    assert_close(
        "position bound cost",
        output.value.data(),
        &[0.0225, 0.0, 0.16],
        ATOL,
    );
    assert_close(
        "position bound gradient",
        output.gradient.position.as_ref().unwrap().data(),
        &[-0.3, 0.0, 0.8],
        ATOL,
    );
}

#[test]
fn cost_golden_cspace_position_target_and_smoothness() {
    let cfg = CSpaceCostCfg::new(
        CSpaceCostType::Position,
        &[0.0, 0.0],
        &[0.1, 0.1],
        one_dof_limits(),
    )
    .unwrap()
    .with_squared_l2_regularization_weight(&[4.0, 5.0])
    .unwrap()
    .with_cspace_target_weight(2.0)
    .with_compute_effort(false);
    let cost = PositionCSpaceCost::new(cfg).unwrap();
    let position = tensor(&[1, 2, 1], vec![0.05, 0.1]);
    let target = tensor(&[1, 1], vec![0.0]);
    let current_position = tensor(&[1, 1], vec![0.0]);
    let current_velocity = tensor(&[1, 1], vec![0.2]);
    let dt = [0.5f32];
    let output = cost
        .forward(
            &PositionCSpaceInputs::new(&position)
                .with_target(&target, &[0])
                .with_current(&current_position, &current_velocity, &[0], &dt),
        )
        .unwrap();
    assert_close(
        "position target/smoothness cost",
        output.value.data(),
        &[0.04, 0.06],
        ATOL,
    );
    assert_close(
        "position target/smoothness gradient",
        output.gradient.position.as_ref().unwrap().data(),
        &[-0.4, 1.2],
        ATOL,
    );
}

#[test]
fn cost_golden_cspace_position_velocity_tightened_bounds() {
    let limits = JointLimits::new(
        Bounds::new("position", vec![-1.0], vec![1.0]).unwrap(),
        Bounds::new("velocity", vec![-0.1], vec![0.1]).unwrap(),
        Bounds::new("acceleration", vec![-15.0], vec![15.0]).unwrap(),
        Bounds::new("jerk", vec![-500.0], vec![500.0]).unwrap(),
        Bounds::new("effort", vec![-10.0], vec![10.0]).unwrap(),
    )
    .unwrap();
    let cfg = CSpaceCostCfg::new(CSpaceCostType::Position, &[2.0, 0.0], &[0.1, 0.1], limits)
        .unwrap()
        .with_compute_effort(false);
    let cost = PositionCSpaceCost::new(cfg).unwrap();
    let position = tensor(&[1, 1, 1], vec![0.5]);
    let current_position = tensor(&[1, 1], vec![0.0]);
    let current_velocity = tensor(&[1, 1], vec![0.0]);
    let output = cost
        .forward(&PositionCSpaceInputs::new(&position).with_current(
            &current_position,
            &current_velocity,
            &[0],
            &[0.5],
        ))
        .unwrap();
    assert_close(
        "velocity tightened cost",
        output.value.data(),
        &[0.2025],
        ATOL,
    );
    assert_close(
        "velocity tightened gradient",
        output.gradient.position.as_ref().unwrap().data(),
        &[0.9],
        ATOL,
    );
}

#[test]
fn cost_golden_cspace_state_retimed() {
    let limits = one_dof_limits();
    let cfg = CSpaceCostCfg::new(
        CSpaceCostType::State,
        &[10.0, 20.0, 30.0, 40.0, 50.0],
        &[0.1, 0.1, 0.1, 0.1, 0.1],
        limits,
    )
    .unwrap()
    .with_squared_l2_regularization_weight(&[1.0, 2.0, 3.0, 4.0, 5.0])
    .unwrap()
    .with_retime(true, true);
    let cost = StateCSpaceCost::new(cfg).unwrap();
    let position = tensor(&[1, 2, 1], vec![0.9, 0.0]);
    let velocity = tensor(&[1, 2, 1], vec![3.0, 3.0]);
    let acceleration = tensor(&[1, 2, 1], vec![0.0, 0.0]);
    let jerk = tensor(&[1, 2, 1], vec![0.0, 0.0]);
    let torque = tensor(&[1, 2, 1], vec![0.0, 2.0]);
    let output = cost
        .forward(
            &StateCSpaceInputs::new(&position, &velocity, &acceleration, &jerk, &[0.5])
                .with_joint_torque(&torque),
        )
        .unwrap();
    assert_close("state cost", output.value.data(), &[12.1, 42.55], ATOL);
    assert_close(
        "state position gradient",
        output.gradient.position.as_ref().unwrap().data(),
        &[1.0, 0.0],
        ATOL,
    );
    assert_close(
        "state velocity gradient",
        output.gradient.velocity.as_ref().unwrap().data(),
        &[15.5, 30.5],
        ATOL,
    );
    assert_close(
        "state acceleration gradient",
        output.gradient.acceleration.as_ref().unwrap().data(),
        &[0.0, 0.0],
        ATOL,
    );
    assert_close(
        "state jerk gradient",
        output.gradient.jerk.as_ref().unwrap().data(),
        &[0.0, 0.0],
        ATOL,
    );
    assert_close(
        "state torque gradient",
        output.gradient.torque.as_ref().unwrap().data(),
        &[0.0, 30.5],
        ATOL,
    );
}

#[test]
fn cost_golden_cspace_dist_terminal_weights() {
    let cfg = CSpaceDistCostCfg::new(&[2.0], 2)
        .unwrap()
        .with_terminal_dof_weight(&[1.0, 2.0])
        .unwrap()
        .with_non_terminal_dof_weight(&[0.0, 0.5])
        .unwrap();
    let cost = CSpaceDistCost::new(cfg).unwrap();
    let current = tensor(&[1, 3, 2], vec![0.1, 0.2, 0.1, 0.2, 0.1, 0.2]);
    let goal = tensor(&[1, 2], vec![0.0, 0.0]);
    let output = cost.forward(&current, &goal, &[0]).unwrap();
    assert_close(
        "cspace distance cost",
        output.value.data(),
        &[0.04, 0.04, 0.18],
        ATOL,
    );
    assert_close(
        "cspace distance gradient",
        output.gradient.position.as_ref().unwrap().data(),
        &[0.0, 0.4, 0.0, 0.4, 0.4, 1.6],
        ATOL,
    );
}

#[test]
fn cost_golden_tool_pose_position_and_rotation() {
    let cfg = ToolPoseCostCfg::rigid(&[2.0, 3.0], vec!["tool".to_owned()]).unwrap();
    let cost = ToolPoseCost::new(cfg).unwrap();
    let goal = goal_pose("tool", &[0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0], 1);
    let identity = single_link_pose(&[0.1, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0], 1);
    let output = cost.forward(&identity, &goal, &[0], None).unwrap();
    assert_close(
        "tool pose position cost",
        output.output.value.data(),
        &[0.01],
        ATOL,
    );
    assert_close(
        "tool pose position gradient",
        output
            .output
            .gradient
            .tool_position
            .as_ref()
            .unwrap()
            .data(),
        &[0.2, 0.0, 0.0],
        ATOL,
    );

    let angle = 0.2f32;
    let half = angle * 0.5;
    let quaternion = [half.cos(), 0.0, 0.0, half.sin()];
    let rotated = single_link_pose(&[0.0, 0.0, 0.0], &quaternion, 1);
    let output = cost.forward(&rotated, &goal, &[0], None).unwrap();
    let residual = 2.0 * (angle * 0.5).sin();
    assert_close(
        "tool pose rotation cost",
        output.output.value.data(),
        &[3.0 * residual * residual],
        ATOL,
    );
    let quaternion_gradient = output
        .output
        .gradient
        .tool_quaternion
        .as_ref()
        .unwrap()
        .data()
        .to_vec();
    let expected_quaternion = {
        let vector = [quaternion[1], quaternion[2], quaternion[3]];
        let scalar = quaternion[0];
        let linearization = [
            [scalar, vector[2], -vector[1]],
            [-vector[2], scalar, vector[0]],
            [vector[1], -vector[0], scalar],
        ];
        let error_gradient = [0.0, 0.0, 2.0 * 3.0 * residual];
        let angular = [
            linearization[0][0] * error_gradient[0]
                + linearization[1][0] * error_gradient[1]
                + linearization[2][0] * error_gradient[2],
            linearization[0][1] * error_gradient[0]
                + linearization[1][1] * error_gradient[1]
                + linearization[2][1] * error_gradient[2],
            linearization[0][2] * error_gradient[0]
                + linearization[1][2] * error_gradient[1]
                + linearization[2][2] * error_gradient[2],
        ];
        let product = quat_mul([0.0, angular[0], angular[1], angular[2]], quaternion);
        [
            2.0 * product[0],
            2.0 * product[1],
            2.0 * product[2],
            2.0 * product[3],
        ]
    };
    assert_close(
        "tool pose quaternion gradient",
        &quaternion_gradient,
        &expected_quaternion,
        ATOL,
    );
}

#[test]
fn cost_golden_tool_pose_goalset_selection() {
    let cfg = ToolPoseCostCfg::rigid(&[1.0, 1.0], vec!["tool".to_owned()]).unwrap();
    let cost = ToolPoseCost::new(cfg).unwrap();
    let goal = goal_pose(
        "tool",
        &[0.0, 0.0, 0.0, 0.28, 0.0, 0.0],
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        2,
    );
    let current = single_link_pose(&[0.3, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0], 1);
    let output = cost.forward(&current, &goal, &[0], None).unwrap();
    assert_eq!(output.goalset_index, vec![1]);
    assert_close("goalset cost", output.output.value.data(), &[0.0002], ATOL);
    assert_close(
        "goalset gradient",
        output
            .output
            .gradient
            .tool_position
            .as_ref()
            .unwrap()
            .data(),
        &[0.02, 0.0, 0.0],
        ATOL,
    );
    assert_close(
        "goalset position distance",
        output.position_distance.data(),
        &[0.02],
        ATOL,
    );
}

#[test]
fn cost_golden_tool_pose_terminal_and_path_criteria() {
    let criteria = ToolPoseCriteria {
        path_position_projector: [[0.0; 3]; 3],
        path_rotation_projector: [[0.0; 3]; 3],
        ..ToolPoseCriteria::default()
    };
    let cfg = ToolPoseCostCfg::new(&[1.0, 1.0], vec!["tool".to_owned()], vec![criteria]).unwrap();
    let cost = ToolPoseCost::new(cfg).unwrap();
    let goal = goal_pose("tool", &[0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0], 1);
    let current = single_link_pose(
        &[0.3, 0.0, 0.0, 0.3, 0.0, 0.0],
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        2,
    );
    let output = cost.forward(&current, &goal, &[0], None).unwrap();
    assert_close(
        "terminal/path cost",
        output.output.value.data(),
        &[0.0, 0.045],
        ATOL,
    );
    let output = cost
        .forward(&current, &goal, &[0], Some(&[1usize]))
        .unwrap();
    assert_close(
        "valid_steps cost",
        output.output.value.data(),
        &[0.045, 0.0],
        ATOL,
    );
    let output = cost
        .forward(&current, &goal, &[0], Some(&[2usize]))
        .unwrap();
    assert_close(
        "full horizon cost",
        output.output.value.data(),
        &[0.0, 0.045],
        ATOL,
    );
}

/// `ToolPoseCriteria::default` tracks only the terminal step, as it does in Python.
#[test]
fn cost_golden_tool_pose_default_criteria_track_terminal_step() {
    let criteria = ToolPoseCriteria::default();
    assert_eq!(
        criteria.terminal_position_projector,
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    );
    assert_eq!(criteria.path_position_projector, [[0.0; 3]; 3]);
    assert_eq!(criteria.path_rotation_projector, [[0.0; 3]; 3]);

    let cfg = ToolPoseCostCfg::rigid(&[1.0, 1.0], vec!["tool".to_owned()]).unwrap();
    let cost = ToolPoseCost::new(cfg).unwrap();
    let goal = goal_pose("tool", &[0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0], 1);
    let current = single_link_pose(
        &[0.3, 0.0, 0.0, 0.3, 0.0, 0.0],
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        2,
    );
    let output = cost.forward(&current, &goal, &[0], None).unwrap();
    assert_close(
        "default criteria cost",
        output.output.value.data(),
        &[0.0, 0.045],
        ATOL,
    );
    assert_close(
        "default criteria position distance",
        output.position_distance.data(),
        &[0.0, 0.3],
        ATOL,
    );
    assert_close(
        "default criteria position gradient",
        output
            .output
            .gradient
            .tool_position
            .as_ref()
            .unwrap()
            .data(),
        &[0.0, 0.0, 0.0, 0.3, 0.0, 0.0],
        ATOL,
    );
    assert_close(
        "default criteria quaternion gradient",
        output
            .output
            .gradient
            .tool_quaternion
            .as_ref()
            .unwrap()
            .data(),
        &[0.0; 8],
        ATOL,
    );
}

#[test]
fn cost_golden_tool_pose_goal_frame() {
    let criteria = ToolPoseCriteria {
        terminal_rotation_projector: [[0.0; 3]; 3],
        path_rotation_projector: [[0.0; 3]; 3],
        ..ToolPoseCriteria::default()
    }
    .with_error_frame(PoseErrorFrame::Goal);
    let cfg = ToolPoseCostCfg::new(&[1.0, 0.0], vec!["tool".to_owned()], vec![criteria]).unwrap();
    let cost = ToolPoseCost::new(cfg).unwrap();
    let half = std::f32::consts::FRAC_PI_4;
    let goal = goal_pose(
        "tool",
        &[1.0, 0.0, 0.0],
        &[half.cos(), 0.0, 0.0, half.sin()],
        1,
    );
    let current = single_link_pose(&[1.0, 0.1, 0.0], &[1.0, 0.0, 0.0, 0.0], 1);
    let output = cost.forward(&current, &goal, &[0], None).unwrap();
    assert_close(
        "goal-frame cost",
        output.output.value.data(),
        &[0.005],
        ATOL,
    );
    assert_close(
        "goal-frame gradient",
        output
            .output
            .gradient
            .tool_position
            .as_ref()
            .unwrap()
            .data(),
        &[0.0, 0.1, 0.0],
        2e-5,
    );
}

#[test]
fn cost_golden_tool_velocity_limit() {
    let criteria = ToolVelocityLimitCriteria::limit(2.0, 2.0);
    let cfg = ToolVelocityLimitCostCfg::new(&[4.0, 5.0], vec!["tool".to_owned()], vec![criteria])
        .unwrap();
    let cost = ToolVelocityLimitCost::new(cfg).unwrap();
    let velocity = tensor(&[1, 1, 2], vec![3.0, 0.0]);
    let jacobian = tensor(
        &[1, 1, 1, 6, 2],
        vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    );
    let output = cost.forward(&velocity, &jacobian).unwrap();
    assert_close(
        "tool velocity cost",
        output.output.value.data(),
        &[4.5],
        ATOL,
    );
    assert_close(
        "tool velocity joint gradient",
        output.output.gradient.velocity.as_ref().unwrap().data(),
        &[9.0, 0.0],
        ATOL,
    );
    assert_close(
        "tool velocity twist gradient",
        output.twist_gradient.data(),
        &[4.0, 0.0, 0.0, 0.0, 0.0, 5.0],
        ATOL,
    );

    let slow = tensor(&[1, 1, 2], vec![1.0, 0.0]);
    let output = cost.forward(&slow, &jacobian).unwrap();
    assert_close(
        "tool velocity below limit",
        output.output.value.data(),
        &[0.0],
        ATOL,
    );
}

#[test]
fn cost_golden_tool_relative_transform_translation() {
    let criteria = vec![
        ToolRelativeTransformCriteria::disabled(),
        ToolRelativeTransformCriteria::rigid(),
    ];
    let cfg = ToolRelativeTransformCostCfg::new(
        &[2.0, 3.0],
        vec!["reference".to_owned(), "related".to_owned()],
        "reference",
        criteria,
    )
    .unwrap();
    let cost = ToolRelativeTransformCost::new(cfg).unwrap();
    let current = ToolPose::new(
        vec!["reference".to_owned(), "related".to_owned()],
        tensor(&[1, 1, 2, 3], vec![0.0, 0.0, 0.0, 0.3, 0.1, 0.0]),
        tensor(&[1, 1, 2, 4], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
    )
    .unwrap();
    let target_position = tensor(&[1, 2, 3], vec![0.0, 0.0, 0.0, 0.2, 0.0, 0.0]);
    let target_quaternion = tensor(&[1, 2, 4], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    let output = cost
        .forward(&current, &target_position, &target_quaternion, &[0])
        .unwrap();
    assert_close("relative cost", output.output.value.data(), &[0.02], ATOL);
    assert_close(
        "relative position gradient",
        output
            .output
            .gradient
            .tool_position
            .as_ref()
            .unwrap()
            .data(),
        &[-0.2, -0.2, 0.0, 0.2, 0.2, 0.0],
        ATOL,
    );
    assert_close(
        "relative quaternion gradient",
        output
            .output
            .gradient
            .tool_quaternion
            .as_ref()
            .unwrap()
            .data(),
        &[0.0, 0.0, 0.0, -0.08, 0.0, 0.0, 0.0, 0.0],
        ATOL,
    );

    let evaluate = |positions: &[f32]| {
        let posed = ToolPose::new(
            vec!["reference".to_owned(), "related".to_owned()],
            tensor(&[1, 1, 2, 3], positions.to_vec()),
            tensor(&[1, 1, 2, 4], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        )
        .unwrap();
        cost.forward(&posed, &target_position, &target_quaternion, &[0])
            .unwrap()
            .output
            .value
            .data()[0]
    };
    let base = [0.0, 0.0, 0.0, 0.3, 0.1, 0.0];
    let gradient = output
        .output
        .gradient
        .tool_position
        .as_ref()
        .unwrap()
        .data();
    for (index, expected) in gradient.iter().enumerate().take(6) {
        let fd = central_difference(evaluate, &base, index, FD_STEP);
        assert_close(
            &format!("relative position FD[{index}]"),
            &[fd],
            &[*expected],
            ATOL,
        );
    }
}

#[test]
fn cost_golden_franka_scene_collision_matches_query() {
    let model = franka_model();
    let kinematics = franka_kinematics(&model);
    let state = kinematics.forward(&franka_state()).unwrap();
    let spheres = state.robot_spheres().clone();
    let first = &spheres.data()[0..3];
    let mut scene = Scene::new(SceneCapacity::default());
    scene
        .add_cuboid(
            Cuboid::new(
                "block",
                se3_translation(first[0], first[1], first[2]),
                [0.2, 0.2, 0.2],
            )
            .unwrap(),
        )
        .unwrap();

    let cfg = SceneCollisionCostCfg::new(&[5.0], 0.0025)
        .unwrap()
        .with_sum_distance(true);
    let mut cost = SceneCollisionCost::new(cfg).unwrap();
    let output = cost.forward(&scene, &spheres, None).unwrap();
    assert!(output.value.data()[0] > 0.0, "the block must be penetrated");

    let mut query = SceneCollision::new(SceneCollisionCfg {
        weight: 5.0,
        activation_distance: 0.0025,
        sum_distance: true,
        overwrite_output: true,
    })
    .unwrap();
    query.forward(&scene, &spheres).unwrap();
    assert_close(
        "scene collision value",
        output.value.data(),
        query.distance().data(),
        ATOL,
    );
    assert_close(
        "scene collision gradient",
        output.gradient.spheres.as_ref().unwrap().data(),
        query.gradient().data(),
        ATOL,
    );

    let mut binary_cfg = SceneCollisionCostCfg::new(&[5.0], 0.0025).unwrap();
    binary_cfg.base.convert_to_binary = true;
    let binary = SceneCollisionCost::new(binary_cfg)
        .unwrap()
        .forward(&scene, &spheres, None)
        .unwrap();
    let raw = output.value.data()[0];
    let expected = if raw > 0.0 { raw.min(1.0) + 1.0 } else { raw };
    assert_close("binary scene cost", binary.value.data(), &[expected], ATOL);
}

#[test]
fn cost_golden_franka_swept_scene_collision_matches_query() {
    let model = franka_model();
    let kinematics = franka_kinematics(&model);
    let mut positions = Vec::new();
    for offset in [0.0f32, 0.001, 0.002] {
        positions.extend_from_slice(&[0.1 + offset, -0.3, 0.2, -1.9, 0.1, 1.5, 0.7]);
    }
    let state = kinematics
        .forward(&JointState::from_position(tensor(&[1, 3, 7], positions), None).unwrap())
        .unwrap();
    let spheres = state.robot_spheres().clone();
    let mut scene = Scene::new(SceneCapacity::default());
    scene
        .add_cuboid(Cuboid::new("table", se3_translation(0.4, -0.3, 0.2), [0.4, 0.4, 0.4]).unwrap())
        .unwrap();

    let mut cost = SceneCollisionCost::new(
        SceneCollisionCostCfg::new(&[3.0], 0.01)
            .unwrap()
            .with_sweep(true, false),
    )
    .unwrap();
    let output = cost.forward(&scene, &spheres, Some(0.05)).unwrap();
    let mut query = SweptCollision::new(SweptCollisionCfg {
        weight: 3.0,
        activation_distance: 0.01,
        sum_distance: true,
        overwrite_output: true,
        enable_speed_metric: false,
    })
    .unwrap();
    query.forward(&scene, &spheres, 0.05).unwrap();
    assert_close(
        "swept collision value",
        output.value.data(),
        query.distance().data(),
        ATOL,
    );
    assert_close(
        "swept collision gradient",
        output.gradient.spheres.as_ref().unwrap().data(),
        query.gradient().data(),
        ATOL,
    );
    assert!(matches!(
        cost.forward(&scene, &spheres, None),
        Err(CostError::Invalid { .. })
    ));
}

#[test]
fn cost_golden_franka_self_collision_weight_division() {
    let model = franka_model();
    let table = SelfCollisionTable::from_model(&model);
    let pair = table
        .pairs()
        .iter()
        .find(|pair| pair.is_enabled())
        .expect("the Franka model has an enabled self-collision pair");
    let count = model.spheres().len();
    let mut data = vec![0.0f32; count * 4];
    for sphere in 0..count {
        data[sphere * 4] = 100.0 + sphere as f32;
        data[sphere * 4 + 1] = 0.0;
        data[sphere * 4 + 2] = 0.0;
        data[sphere * 4 + 3] = 0.01;
    }
    for (index, offset) in [(pair.first, 0.0f32), (pair.second, 0.02)] {
        data[index * 4] = offset;
        data[index * 4 + 1] = 0.0;
        data[index * 4 + 2] = 0.0;
        data[index * 4 + 3] = 0.1;
    }
    let spheres = tensor(&[1, 1, count, 4], data);

    let cfg = SelfCollisionCostCfg::new(&[1000.0], 4).unwrap();
    let mut cost = SelfCollisionCost::new(&model, cfg).unwrap();
    assert_close(
        "self collision effective weight",
        &[cost.effective_weight()],
        &[250.0],
        ATOL,
    );
    let output = cost.forward(&spheres).unwrap();
    assert!(
        output.value.data()[0] > 0.0,
        "the crafted pair must overlap"
    );

    let mut query = SelfCollision::new(
        &model,
        SelfCollisionCfg {
            weight: 250.0,
            reduction: curobo_collision::SelfCollisionReduction::Max,
        },
    )
    .unwrap();
    query.forward(&spheres).unwrap();
    assert_close(
        "self collision value",
        output.value.data(),
        query.distance().data(),
        ATOL,
    );
    assert_close(
        "self collision gradient",
        output.gradient.spheres.as_ref().unwrap().data(),
        query.gradient().data(),
        ATOL,
    );

    let padding_first = model.spheres()[pair.first].self_collision_padding;
    let padding_second = model.spheres()[pair.second].self_collision_padding;
    let radius = 0.1 + padding_first + 0.1 + padding_second;
    let metric = radius * radius - 0.02 * 0.02;
    assert_close(
        "self collision analytic value",
        output.value.data(),
        &[0.5 * 250.0 * metric],
        1e-4,
    );
}

#[test]
fn cost_golden_support_polygon_square() {
    let foot = 0.2f32;
    let padding = 0.05f32;
    let padded = foot + padding * 0.5f32.sqrt();
    let spheres = tensor(
        &[1, 1, 4, 4],
        vec![
            foot, foot, 0.0, 0.01, -foot, foot, 0.0, 0.01, -foot, -foot, 0.0, 0.01, foot, -foot,
            0.0, 0.01,
        ],
    );
    let com = tensor(&[1, 2, 3], vec![0.0, 0.0, 0.5, 0.5, 0.0, 0.5]);

    let mut cfg_inside = SupportPolygonCostCfg::new(&[1.0], vec![0, 1, 2, 3]).unwrap();
    cfg_inside = cfg_inside.with_inside_cost_weight(2.0).unwrap();
    let mut inside = SupportPolygonCost::new(cfg_inside).unwrap();
    let output = inside.forward(&com, &spheres).unwrap();
    let gradient = output.gradient.center_of_mass.as_ref().unwrap().data();
    assert_close("inside cost", &[output.value.data()[0]], &[0.0], ATOL);
    assert_close("inside gradient", &gradient[0..2], &[0.0, 0.0], ATOL);

    // The hard-minimum edge distance is `0.5 - padded`; the softened value is larger
    // by roughly 2.3e-5, so this ATOL comparison also pins the 0.01 temperature.
    let (outside_expected, outside_gradient_expected) = independent_softmin([0.5, 0.0], padded);
    assert_close(
        "outside cost",
        &[output.value.data()[1]],
        &[outside_expected],
        ATOL,
    );
    // The exact soft-min gradient starts from the weighted mean of the per-edge unit
    // gradients and subtracts the temperature term (see `independent_softmin`); the
    // hard-minimum gradient `[1.0, 0.0]` differs from it by about 5.2e-4.
    assert_close(
        "outside gradient",
        &gradient[2..4],
        &outside_gradient_expected,
        ATOL,
    );

    let evaluate = |values: &[f32]| {
        let com = tensor(&[1, 1, 3], vec![values[0], values[1], 0.5]);
        inside.forward(&com, &spheres).unwrap().value.data()[0]
    };
    // Central difference of the softened value: an independent check that the analytic
    // gradient differentiates the branch the `0.01` temperature produces.
    let fd = central_difference(evaluate, &[0.5, 0.0], 0, FD_STEP);
    assert_close("outside FD", &[fd], &[gradient[2]], ATOL);

    let mut centering = SupportPolygonCost::new(
        SupportPolygonCostCfg::new(&[1.0], vec![0, 1, 2, 3])
            .unwrap()
            .with_inside_cost_weight(2.0)
            .unwrap(),
    )
    .unwrap();
    let offset = tensor(&[1, 1, 3], vec![0.2, 0.0, 0.5]);
    let output = centering.forward(&offset, &spheres).unwrap();
    let (inside_softmin, inside_gradient) = independent_softmin([0.2, 0.0], padded);
    let expected = 2.0 * (0.1 - inside_softmin).max(0.0);
    assert_close("centering cost", output.value.data(), &[expected], ATOL);
    // The inside branch negates the soft-min gradient and scales it by the 2.0 weight.
    assert_close(
        "centering gradient",
        output.gradient.center_of_mass.as_ref().unwrap().data(),
        &[-2.0 * inside_gradient[0], -2.0 * inside_gradient[1]],
        ATOL,
    );
}

#[test]
fn cost_golden_registration_matches_python_config() {
    let model = franka_model();
    let limits = franka_limits(&model);
    let trajopt =
        load_yaml(root().join("curobo/content/configs/task/trajopt/lbfgs_bspline_trajopt.yml"));
    let transition = load_yaml(
        root().join("curobo/content/configs/task/trajopt/transition_bspline_trajopt.yml"),
    );
    let interpolation_steps = match &transition["transition_model_cfg"]["interpolation_steps"] {
        Yaml::Integer(value) => *value as usize,
        other => panic!("interpolation_steps: expected an integer, found {other:?}"),
    };
    assert_eq!(interpolation_steps, 4);

    let cost_cfg = &trajopt["rollout"]["cost_cfg"];
    let constraint_cfg = &trajopt["rollout"]["constraint_cfg"];
    let cspace = &cost_cfg["cspace_cfg"];
    let cost_type = cspace["cost_type"]
        .as_str()
        .expect("cspace cost_type is a string");
    let cspace_cfg = CSpaceCostCfg::new(
        CSpaceCostType::parse(cost_type).unwrap(),
        &yaml_vec(&cspace["weight"], "cspace weight"),
        &yaml_vec(&cspace["activation_distance"], "cspace activation"),
        limits,
    )
    .unwrap()
    .with_squared_l2_regularization_weight(&yaml_vec(
        &cspace["squared_l2_regularization_weight"],
        "cspace smoothness",
    ))
    .unwrap()
    .with_cspace_target_weight(yaml_f32(&cspace["cspace_target_weight"], "cspace target"))
    .with_cspace_non_terminal_weight_factor(yaml_f32(
        &cspace["cspace_non_terminal_weight_factor"],
        "cspace non-terminal factor",
    ))
    .with_retime(
        cspace["retime_weights"].as_bool().unwrap_or(false),
        cspace["retime_regularization_weights"]
            .as_bool()
            .unwrap_or(false),
    );
    let cspace_cost = StateCSpaceCost::new(cspace_cfg).unwrap();

    let tool_pose_cfg = ToolPoseCostCfg::rigid(
        &yaml_vec(&cost_cfg["tool_pose_cfg"]["weight"], "tool pose weight"),
        model.tool_frames().to_vec(),
    )
    .unwrap();
    let tool_pose = ToolPoseCost::new(tool_pose_cfg).unwrap();

    let scene_cfg = &constraint_cfg["scene_collision_cfg"];
    let scene_cost = SceneCollisionCost::new(
        SceneCollisionCostCfg::new(
            &[yaml_f32(&scene_cfg["weight"], "scene weight")],
            yaml_f32(&scene_cfg["activation_distance"], "scene activation"),
        )
        .unwrap()
        .with_sweep(
            scene_cfg["use_sweep"].as_bool().unwrap_or(false),
            scene_cfg["use_speed_metric"].as_bool().unwrap_or(false),
        ),
    )
    .unwrap();

    let self_cfg = &constraint_cfg["self_collision_cfg"];
    let self_cost = SelfCollisionCost::new(
        &model,
        SelfCollisionCostCfg::new(
            &[yaml_f32(&self_cfg["weight"], "self weight")],
            interpolation_steps,
        )
        .unwrap(),
    )
    .unwrap();

    let mut registration = CostRegistration::new();
    registration.add_state_cspace(&cspace_cost);
    registration.add_tool_pose(&tool_pose);
    registration.add_scene_collision(&scene_cost);
    registration.add_self_collision(&self_cost);
    registration.validate().unwrap();

    let cspace_weights = yaml_vec(&cspace["weight"], "cspace weight");
    let entry = registration.get("cspace").unwrap();
    assert_close(
        "registered cspace weight",
        &entry.configured_weight,
        &cspace_weights,
        ATOL,
    );
    assert_close(
        "registered cspace effective weight",
        &entry.effective_weight,
        &cspace_weights,
        ATOL,
    );
    assert_close(
        "registered cspace activation",
        &entry.activation_distance,
        &yaml_vec(&cspace["activation_distance"], "cspace activation"),
        ATOL,
    );
    assert!(entry.weight_divisor.is_none());

    let tool_weights = yaml_vec(&cost_cfg["tool_pose_cfg"]["weight"], "tool pose weight");
    let entry = registration.get("tool_pose").unwrap();
    assert_close(
        "registered tool pose weight",
        &entry.configured_weight,
        &tool_weights,
        ATOL,
    );
    assert_close(
        "registered tool pose effective weight",
        &entry.effective_weight,
        &tool_weights,
        ATOL,
    );

    let scene_weights = vec![yaml_f32(&scene_cfg["weight"], "scene weight")];
    let entry = registration.get("scene_collision").unwrap();
    assert_close(
        "registered scene weight",
        &entry.configured_weight,
        &scene_weights,
        ATOL,
    );
    assert_close(
        "registered scene effective weight",
        &entry.effective_weight,
        &scene_weights,
        ATOL,
    );
    assert_close(
        "registered scene activation",
        &entry.activation_distance,
        &[yaml_f32(
            &scene_cfg["activation_distance"],
            "scene activation",
        )],
        ATOL,
    );

    let self_weights = vec![yaml_f32(&self_cfg["weight"], "self weight")];
    let entry = registration.get("self_collision").unwrap();
    assert_close(
        "registered self weight",
        &entry.configured_weight,
        &self_weights,
        ATOL,
    );
    assert_close(
        "registered self effective weight",
        &entry.effective_weight,
        &[self_weights[0] / 4.0],
        ATOL,
    );
    assert_close(
        "registered self divisor",
        &[entry.weight_divisor.unwrap()],
        &[4.0],
        ATOL,
    );

    let differing: Vec<&str> = registration
        .entries
        .iter()
        .filter(|entry| entry.weight_divisor.is_some())
        .map(|entry| entry.name)
        .collect();
    assert_eq!(differing, vec!["self_collision"]);

    let dump = registration.dump_json().unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&dump).unwrap();
    assert_eq!(parsed["entries"].as_array().unwrap().len(), 4);
    println!("registration dump:\n{dump}");
}

#[test]
fn cost_golden_typed_weight_and_type_errors() {
    assert!(matches!(
        BaseCostCfg::new("cspace", &[-1.0]),
        Err(CostError::InvalidWeight { .. })
    ));
    assert!(matches!(
        CSpaceCostCfg::new(
            CSpaceCostType::Position,
            &[1.0, -2.0],
            &[0.1, 0.1],
            one_dof_limits()
        ),
        Err(CostError::InvalidWeight { .. })
    ));
    assert!(matches!(
        CostType::parse("magic_cost"),
        Err(CostError::UnknownCostType { name }) if name == "magic_cost"
    ));
    assert!(matches!(
        CSpaceCostType::parse("BOUNDS"),
        Err(CostError::UnknownCostType { name }) if name == "BOUNDS"
    ));
    assert!(matches!(
        SceneCollisionCostCfg::new(&[1.0], -0.01),
        Err(CostError::NegativeParameter { .. })
    ));
    assert!(matches!(
        SelfCollisionCostCfg::new(&[1.0], 0),
        Err(CostError::Invalid { .. })
    ));

    let mut hand_built = ToolPoseCostCfg::rigid(&[1.0, 1.0], vec!["tool".to_owned()]).unwrap();
    hand_built.base.weight = vec![-1.0, 1.0];
    assert!(matches!(
        ToolPoseCost::new(hand_built),
        Err(CostError::InvalidWeight { cost, .. }) if cost == "tool_pose"
    ));
    let mut empty_weight = SceneCollisionCostCfg::new(&[1.0], 0.0).unwrap();
    empty_weight.base.weight.clear();
    assert!(matches!(
        SceneCollisionCost::new(empty_weight),
        Err(CostError::WeightLength { cost, .. }) if cost == "scene_collision"
    ));
}

#[test]
fn cost_golden_missing_tool_frame_is_typed() {
    let cfg = ToolPoseCostCfg::rigid(&[1.0, 1.0], vec!["tool_a".to_owned()]).unwrap();
    let cost = ToolPoseCost::new(cfg).unwrap();
    let goal = goal_pose("tool_b", &[0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0], 1);
    let current = single_link_pose(&[0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0], 1);
    assert!(matches!(
        cost.forward(&current, &goal, &[0], None),
        Err(CostError::MissingToolFrame { frame }) if frame == "tool_a"
    ));
    let misnamed = ToolPose::new(
        vec!["tool_b".to_owned()],
        tensor(&[1, 1, 1, 3], vec![0.0; 3]),
        tensor(&[1, 1, 1, 4], vec![1.0, 0.0, 0.0, 0.0]),
    )
    .unwrap();
    let goal = goal_pose("tool_a", &[0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0], 1);
    assert!(matches!(
        cost.forward(&misnamed, &goal, &[0], None),
        Err(CostError::MissingToolFrame { frame }) if frame == "tool_a"
    ));
    let extra = ToolPose::new(
        vec!["tool_a".to_owned(), "tool_b".to_owned()],
        tensor(&[1, 1, 2, 3], vec![0.0; 6]),
        tensor(&[1, 1, 2, 4], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
    )
    .unwrap();
    assert!(matches!(
        cost.forward(&extra, &goal, &[0], None),
        Err(CostError::MissingToolFrame { frame }) if frame == "tool_b"
    ));
}

#[test]
fn cost_golden_franka_state_tool_pose_gradient() {
    let model = franka_model();
    let kinematics = franka_kinematics(&model);
    let state = kinematics.forward(&franka_state()).unwrap();
    let frames = model.tool_frames().to_vec();
    let cost =
        ToolPoseCost::new(ToolPoseCostCfg::rigid(&[1.0, 1.0], frames.clone()).unwrap()).unwrap();
    let position = state.tool_poses().position().data().to_vec();
    let quaternion = state.tool_poses().quaternion().data().to_vec();
    let goal_position = [position[0] + 0.03, position[1] - 0.02, position[2] + 0.01];
    let goal_quaternion = {
        let half = 0.05f32 * 0.5;
        let delta = [half.cos(), half.sin(), 0.0, 0.0];
        let q = [quaternion[0], quaternion[1], quaternion[2], quaternion[3]];
        quat_mul(delta, q)
    };
    let goal = GoalToolPose::new(
        frames.clone(),
        tensor(&[1, 1, 1, 1, 3], goal_position.to_vec()),
        tensor(&[1, 1, 1, 1, 4], goal_quaternion.to_vec()),
    )
    .unwrap();
    let output = cost.forward(state.tool_poses(), &goal, &[0], None).unwrap();
    let value = output.output.value.data()[0];
    assert!(value > 0.0);
    let position_distance = output.position_distance.data()[0];
    let expected_distance = (0.03f32 * 0.03 + 0.02 * 0.02 + 0.01 * 0.01).sqrt();
    assert_close(
        "franka position distance",
        &[position_distance],
        &[expected_distance],
        ATOL,
    );
    let current_quaternion = [quaternion[0], quaternion[1], quaternion[2], quaternion[3]];
    assert_close(
        "franka position cost",
        &[value - rotation_cost(&current_quaternion, &goal_quaternion)],
        &[0.5 * 0.03f32.mul_add(0.03, 0.02 * 0.02 + 0.01 * 0.01)],
        ATOL,
    );

    let gradient = output
        .output
        .gradient
        .tool_position
        .as_ref()
        .unwrap()
        .data();
    let evaluate = |values: &[f32]| {
        let posed = ToolPose::new(
            frames.clone(),
            tensor(&[1, 1, 1, 3], values.to_vec()),
            tensor(&[1, 1, 1, 4], quaternion.clone()),
        )
        .unwrap();
        cost.forward(&posed, &goal, &[0], None)
            .unwrap()
            .output
            .value
            .data()[0]
    };
    for (index, expected) in gradient.iter().enumerate().take(3) {
        let fd = central_difference(evaluate, &position, index, FD_STEP);
        assert_close(
            &format!("franka tool position FD[{index}]"),
            &[fd],
            &[*expected],
            1e-5,
        );
    }

    let quaternion_gradient = output
        .output
        .gradient
        .tool_quaternion
        .as_ref()
        .unwrap()
        .data();
    let evaluate_quaternion = |values: &[f32]| {
        let posed = ToolPose::new(
            frames.clone(),
            tensor(&[1, 1, 1, 3], position.clone()),
            tensor(&[1, 1, 1, 4], values.to_vec()),
        )
        .unwrap();
        cost.forward(&posed, &goal, &[0], None)
            .unwrap()
            .output
            .value
            .data()[0]
    };
    for (index, expected) in quaternion_gradient.iter().enumerate().take(4) {
        let fd = central_difference(evaluate_quaternion, &quaternion, index, QUAT_FD_STEP);
        assert_close(
            &format!("franka tool quaternion FD[{index}]"),
            &[fd],
            &[*expected],
            ATOL,
        );
    }
}

fn rotation_cost(current: &[f32; 4], target: &[f32; 4]) -> f32 {
    let inverse = [target[0], -target[1], -target[2], -target[3]];
    let error = quat_mul(*current, inverse);
    let norm =
        (error[0] * error[0] + error[1] * error[1] + error[2] * error[2] + error[3] * error[3])
            .sqrt();
    let vector = [error[1] / norm, error[2] / norm, error[3] / norm];
    4.0 * (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2])
}

struct ToolPoseObjective {
    kinematics: Kinematics,
    cost: ToolPoseCost,
    goal: GoalToolPose,
}

impl Objective for ToolPoseObjective {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        let joint_state = JointState::from_position(
            Tensor::new(&[position.len()], position.to_vec()).map_err(|_| {
                OptimError::Numerical {
                    what: "objective shape",
                }
            })?,
            None,
        )
        .map_err(|_| OptimError::Numerical {
            what: "objective state",
        })?;
        let state = self
            .kinematics
            .forward(&joint_state)
            .map_err(|_| OptimError::Numerical {
                what: "objective kinematics",
            })?;
        let output = self
            .cost
            .forward(state.tool_poses(), &self.goal, &[0], None)
            .map_err(|_| OptimError::Numerical {
                what: "objective cost",
            })?;
        let value = output.output.value.data()[0];
        let position_gradient = output.output.gradient.tool_position.as_ref().unwrap();
        let quaternion_gradient = output.output.gradient.tool_quaternion.as_ref().unwrap();
        let quaternion = state.tool_poses().quaternion().data();
        let inverse = [
            quaternion[0],
            -quaternion[1],
            -quaternion[2],
            -quaternion[3],
        ];
        let product = quat_mul(
            [
                quaternion_gradient.data()[0],
                quaternion_gradient.data()[1],
                quaternion_gradient.data()[2],
                quaternion_gradient.data()[3],
            ],
            inverse,
        );
        let angular = [0.5 * product[1], 0.5 * product[2], 0.5 * product[3]];
        let jacobian = state.tool_jacobians().data();
        let dof = position.len();
        for joint in 0..dof {
            let mut total = 0.0f32;
            for row in 0..3 {
                total += jacobian[row * dof + joint] * position_gradient.data()[row];
                total += jacobian[(3 + row) * dof + joint] * angular[row];
            }
            gradient[joint] = total;
        }
        Ok(value)
    }
}

#[test]
fn cost_golden_lbfgs_reduces_franka_tool_pose() {
    let model = franka_model();
    let kinematics = franka_kinematics(&model);
    let frames = model.tool_frames().to_vec();
    let goal_state = JointState::from_position(
        tensor(&[7], vec![0.2, -0.5, 0.3, -1.7, 0.2, 1.4, 0.6]),
        None,
    )
    .unwrap();
    let goal_fk = kinematics.forward(&goal_state).unwrap();
    let goal = GoalToolPose::new(
        frames.clone(),
        tensor(
            &[1, 1, 1, 1, 3],
            goal_fk.tool_poses().position().data().to_vec(),
        ),
        tensor(
            &[1, 1, 1, 1, 4],
            goal_fk.tool_poses().quaternion().data().to_vec(),
        ),
    )
    .unwrap();
    let cost = ToolPoseCost::new(ToolPoseCostCfg::rigid(&[10.0, 10.0], frames).unwrap()).unwrap();
    let mut objective = ToolPoseObjective {
        kinematics,
        cost,
        goal,
    };
    let mut position = vec![0.2, -0.5, 0.3, -1.7, 0.2, 1.4, 0.6];
    for value in position.iter_mut().take(4) {
        *value += 0.25;
    }
    let mut gradient = vec![0.0f32; position.len()];
    let initial = objective
        .value_and_gradient(&position, &mut gradient)
        .unwrap();
    let probe = Lbfgs::new(LbfgsConfig::default(), position.len()).unwrap();
    let direction = probe.direction(&position, &gradient).unwrap();
    let slope: f32 = gradient
        .iter()
        .zip(direction.iter())
        .map(|(gradient, direction)| gradient * direction)
        .sum();
    assert!(
        slope < 0.0,
        "the tool-pose gradient must be a descent direction"
    );
    let mut optimizer = Lbfgs::new(
        LbfgsConfig {
            max_iters: 40,
            gradient_tolerance: 1e-4,
            ..LbfgsConfig::default()
        },
        position.len(),
    )
    .unwrap();
    let mut line_search = LineSearchStrategy::new(LineSearchConfig {
        backtrack_rounds: 3,
        ..LineSearchConfig::default()
    })
    .unwrap();
    let result = optimizer
        .minimize(&mut objective, &mut position, &mut line_search)
        .unwrap();
    assert!(
        result.cost < 0.5 * initial,
        "expected the cost to fall below half of {initial}, got {}",
        result.cost
    );
    assert!(result.iterations > 0);
}

fn se3_translation(x: f32, y: f32, z: f32) -> Se3 {
    Se3::from_matrix([
        [1.0, 0.0, 0.0, x],
        [0.0, 1.0, 0.0, y],
        [0.0, 0.0, 1.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    .unwrap()
}

/// Exact value and gradient of the `0.01` soft-min distance to the padded square.
///
/// The reported distance is the weighted mean `f = sum w_i d_i / sum w_i` with
/// `w_i = exp(-(d_i - min d) / T)`, so its exact derivative is
/// `sum w_i g_i / sum w_i - (1/T) sum w_i (d_i - f) (g_i - mean_g) / sum w_i`,
/// where `g_i` is the unit vector from edge `i`'s closest point. The hard minimum
/// has value `min d` and derivative `g_min` instead; the temperature terms below
/// are what separates the two.
fn independent_softmin(point: [f32; 2], padded: f32) -> (f32, [f32; 2]) {
    let hull = [
        [-padded, -padded],
        [padded, -padded],
        [padded, padded],
        [-padded, padded],
    ];
    let mut distances = Vec::new();
    let mut gradients = Vec::new();
    for index in 0..4 {
        let start = hull[index];
        let end = hull[(index + 1) % 4];
        let segment = [end[0] - start[0], end[1] - start[1]];
        let length_squared = (segment[0] * segment[0] + segment[1] * segment[1]).max(1e-8);
        let relative = [point[0] - start[0], point[1] - start[1]];
        let projection = relative[0] * segment[0] + relative[1] * segment[1];
        let t = (projection / length_squared).clamp(0.0, 1.0);
        let closest = [start[0] + t * segment[0], start[1] + t * segment[1]];
        let delta = [point[0] - closest[0], point[1] - closest[1]];
        let distance = (delta[0] * delta[0] + delta[1] * delta[1]).sqrt();
        distances.push(distance);
        gradients.push(if distance > 1e-12 {
            [delta[0] / distance, delta[1] / distance]
        } else {
            [0.0, 0.0]
        });
    }
    let minimum = distances.iter().copied().fold(f32::INFINITY, f32::min);
    let weights: Vec<f32> = distances
        .iter()
        .map(|distance| (-(distance - minimum) / 0.01).exp())
        .collect();
    let total: f32 = weights.iter().sum();
    let value = distances
        .iter()
        .zip(weights.iter())
        .map(|(distance, weight)| distance * weight / total)
        .sum();
    let mean_gradient = [
        (0..4)
            .map(|index| gradients[index][0] * weights[index] / total)
            .sum(),
        (0..4)
            .map(|index| gradients[index][1] * weights[index] / total)
            .sum(),
    ];
    let mut gradient = mean_gradient;
    for index in 0..4 {
        let spread = distances[index] - value;
        let centered = [
            gradients[index][0] - mean_gradient[0],
            gradients[index][1] - mean_gradient[1],
        ];
        gradient[0] -= weights[index] / total * spread * centered[0] / 0.01;
        gradient[1] -= weights[index] / total * spread * centered[1] / 0.01;
    }
    (value, gradient)
}
