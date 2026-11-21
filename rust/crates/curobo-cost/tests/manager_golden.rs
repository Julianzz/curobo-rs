// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Golden checks of cost aggregation, rollout metrics, and batch handling.
//!
//! Every expected value is an independent scalar evaluation of the Python
//! cost-manager formulas: the c-space target attraction is
//! `target_weight * dof_weight[d] * (position - target)^2`, the terminal tool-pose
//! distance cost is `0.5 * weight * |delta|^2`, a squared c-space distance to a
//! goal row repeats that form with the `cspace_dist` weight, and a constraint is
//! feasible when its summed value is at most zero. The Python-oracle suite is
//! `blocked` by G3 because this workspace has no CUDA host.

use curobo_cost::{
    BaseCostCfg, Bounds, CSpaceCostCfg, CSpaceCostType, CSpaceDistCostCfg, ConvergenceCollection,
    CostAggregate, CostCollection, CostComponent, CostError, CostGoals, CostGradient, CostInputs,
    CostManager, CostOutput, CostsAndConstraints, Feasibility, JointLimits, RobotCostManagerCfg,
    RolloutMetrics, SelfCollisionCostCfg, ToolPoseComponent, ToolPoseCost, ToolPoseCostCfg,
    ToolPoseCriteria, ToolVelocityLimitCostCfg, ToolVelocityLimitCriteria,
};
use curobo_types::{GoalToolPose, Tensor, ToolPose};

/// Absolute tolerance of every analytic comparison.
const ATOL: f32 = 1e-5;
/// Number of batch rows of the fixtures.
const BATCH: usize = 4;
/// Horizon of the fixtures.
const HORIZON: usize = 5;
/// Joints of the fixtures.
const DOF: usize = 3;
/// Weight of the c-space target attraction.
const TARGET_WEIGHT: f32 = 1.25;
/// Per-joint weight of the c-space target attraction.
const TARGET_DOF_WEIGHT: [f32; DOF] = [1.0, 2.0, 0.5];
/// Weight of the c-space distance to the start configuration.
const START_DIST_WEIGHT: f32 = 0.5;
/// Weight of the c-space distance to the target configuration.
const TARGET_DIST_WEIGHT: f32 = 0.25;
/// Weight of the terminal tool-pose position residual.
const TOOL_POSE_WEIGHT: f32 = 2.0;
/// Terminal tool-pose residual along x, in meters.
const TOOL_POSE_DELTA: f32 = 0.3;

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

fn position_data() -> Vec<f32> {
    let mut data = Vec::with_capacity(BATCH * HORIZON * DOF);
    for b in 0..BATCH {
        for h in 0..HORIZON {
            for d in 0..DOF {
                data.push(b as f32 * 0.1 - h as f32 * 0.05 + d as f32 * 0.07);
            }
        }
    }
    data
}

fn goal_rows() -> Vec<f32> {
    vec![0.2, -0.1, 0.05, -0.2, 0.15, 0.0]
}

fn current_rows() -> Vec<f32> {
    vec![0.0, 0.0, 0.0, 0.1, -0.05, 0.02]
}

fn goal_indices() -> [usize; BATCH] {
    [0, 1, 1, 0]
}

fn current_indices() -> [usize; BATCH] {
    [0, 1, 1, 0]
}

fn joint_limits() -> JointLimits {
    JointLimits::new(
        Bounds::new("position", vec![-1.0; DOF], vec![1.0; DOF]).unwrap(),
        Bounds::new("velocity", vec![-2.0; DOF], vec![2.0; DOF]).unwrap(),
        Bounds::new("acceleration", vec![-4.0; DOF], vec![4.0; DOF]).unwrap(),
        Bounds::new("jerk", vec![-8.0; DOF], vec![8.0; DOF]).unwrap(),
        Bounds::new("effort", vec![-10.0; DOF], vec![10.0; DOF]).unwrap(),
    )
    .unwrap()
}

fn position_cspace_cfg() -> CSpaceCostCfg {
    CSpaceCostCfg::new(
        CSpaceCostType::Position,
        &[0.0, 0.0],
        &[0.0, 0.0],
        joint_limits(),
    )
    .unwrap()
    .with_cspace_target_weight(TARGET_WEIGHT)
    .with_cspace_target_dof_weight(&TARGET_DOF_WEIGHT)
    .unwrap()
}

fn tool_pose_cfg(weight: f32) -> ToolPoseCostCfg {
    ToolPoseCostCfg::new(
        &[weight, 0.0],
        vec!["tool".to_owned()],
        vec![ToolPoseCriteria::default()],
    )
    .unwrap()
}

fn aggregate_manager() -> CostManager {
    let mut cfg = RobotCostManagerCfg::new();
    cfg.cspace_cfg = Some(position_cspace_cfg());
    cfg.tool_pose_cfg = Some(tool_pose_cfg(TOOL_POSE_WEIGHT));
    cfg.start_cspace_dist_cfg = Some(CSpaceDistCostCfg::new(&[START_DIST_WEIGHT], DOF).unwrap());
    cfg.target_cspace_dist_cfg = Some(CSpaceDistCostCfg::new(&[TARGET_DIST_WEIGHT], DOF).unwrap());
    cfg.build(None, false).unwrap()
}

struct Fixture {
    position: Tensor,
    tool_pose: ToolPose,
    link_goal_poses: GoalToolPose,
    link_idxs: [usize; BATCH],
    goal: Tensor,
    current: Tensor,
    current_velocity: Tensor,
    state_dt: [f32; 2],
    goal_idxs: [usize; BATCH],
    current_idxs: [usize; BATCH],
}

impl Fixture {
    fn new() -> Self {
        let mut position = Vec::with_capacity(BATCH * HORIZON * 3);
        let mut goals = Vec::with_capacity(BATCH * 3);
        for b in 0..BATCH {
            for _h in 0..HORIZON {
                let base = [0.4 + 0.01 * b as f32, 0.2, 0.1];
                position.extend_from_slice(&base);
            }
            goals.extend_from_slice(&[0.4 + 0.01 * b as f32 - TOOL_POSE_DELTA, 0.2, 0.1]);
        }
        let quaternion = [1.0, 0.0, 0.0, 0.0];
        let frames = vec!["tool".to_owned()];
        Self {
            position: tensor(&[BATCH, HORIZON, DOF], position_data()),
            tool_pose: ToolPose::new(
                frames.clone(),
                tensor(&[BATCH, HORIZON, 1, 3], position),
                tensor(&[BATCH, HORIZON, 1, 4], quaternion.repeat(BATCH * HORIZON)),
            )
            .unwrap(),
            link_goal_poses: GoalToolPose::new(
                frames,
                tensor(&[BATCH, 1, 1, 1, 3], goals),
                tensor(&[BATCH, 1, 1, 1, 4], quaternion.repeat(BATCH)),
            )
            .unwrap(),
            link_idxs: [0, 1, 2, 3],
            goal: tensor(&[2, DOF], goal_rows()),
            current: tensor(&[2, DOF], current_rows()),
            current_velocity: tensor(&[2, DOF], vec![0.0; 2 * DOF]),
            state_dt: [0.0, 0.0],
            goal_idxs: goal_indices(),
            current_idxs: current_indices(),
        }
    }

    fn goals(&self) -> CostGoals<'_> {
        CostGoals::new()
            .with_current(
                &self.current,
                &self.current_velocity,
                &self.current_idxs,
                &self.state_dt,
            )
            .with_goal(&self.goal, &self.goal_idxs)
            .with_link_goal_poses(&self.link_goal_poses, &self.link_idxs)
    }

    fn inputs(&self) -> CostInputs<'_> {
        CostInputs::new(&self.position).with_tool_pose(&self.tool_pose)
    }
}

fn analytic_cspace(position: &[f32], goal: &[f32], idxs: &[usize]) -> Vec<f32> {
    let mut value = vec![0.0f32; BATCH * HORIZON];
    for b in 0..BATCH {
        for h in 0..HORIZON {
            let mut cost = 0.0f32;
            for d in 0..DOF {
                let index = (b * HORIZON + h) * DOF + d;
                let error = position[index] - goal[idxs[b] * DOF + d];
                cost += TARGET_WEIGHT * TARGET_DOF_WEIGHT[d] * error * error;
            }
            value[b * HORIZON + h] = cost;
        }
    }
    value
}

fn analytic_tool_pose() -> Vec<f32> {
    let mut value = vec![0.0f32; BATCH * HORIZON];
    for b in 0..BATCH {
        value[(b + 1) * HORIZON - 1] = 0.5 * TOOL_POSE_WEIGHT * TOOL_POSE_DELTA * TOOL_POSE_DELTA;
    }
    value
}

fn analytic_totals() -> Vec<f32> {
    let position = position_data();
    let goals = goal_rows();
    let idxs = goal_indices();
    let cspace = analytic_cspace(&position, &goals, &idxs);
    let tool = analytic_tool_pose();
    cspace
        .iter()
        .zip(tool.iter())
        .map(|(left, right)| left + right)
        .collect()
}

fn analytic_distances(position: &[f32], rows: &[f32], idxs: &[usize], weight: f32) -> Vec<f32> {
    let mut value = vec![0.0f32; BATCH * HORIZON];
    for b in 0..BATCH {
        for h in 0..HORIZON {
            let mut cost = 0.0f32;
            for d in 0..DOF {
                let index = (b * HORIZON + h) * DOF + d;
                let error = position[index] - rows[idxs[b] * DOF + d];
                cost += weight * error * error;
            }
            value[b * HORIZON + h] = cost;
        }
    }
    value
}

#[test]
fn manager_golden_aggregate_matches_analytic_reference() {
    let fixture = Fixture::new();
    let goals = fixture.goals();
    let mut manager = aggregate_manager();
    let collection = manager.compute_costs(&fixture.inputs(), &goals).unwrap();

    assert_eq!(
        collection.names().collect::<Vec<_>>(),
        vec!["cspace", "tool_pose"]
    );
    let aggregate = collection.total(false).unwrap().unwrap();
    assert_close(
        "aggregate cost",
        aggregate.value.data(),
        &analytic_totals(),
        ATOL,
    );

    let position_gradient = aggregate
        .gradient
        .position
        .as_ref()
        .expect("the c-space term contributes a position gradient");
    let goals_data = goal_rows();
    let idxs = goal_indices();
    let mut expected_gradient = vec![0.0f32; BATCH * HORIZON * DOF];
    for b in 0..BATCH {
        for h in 0..HORIZON {
            for d in 0..DOF {
                let index = (b * HORIZON + h) * DOF + d;
                let error = fixture.position.data()[index] - goals_data[idxs[b] * DOF + d];
                expected_gradient[index] = 2.0 * TARGET_WEIGHT * TARGET_DOF_WEIGHT[d] * error;
            }
        }
    }
    assert_close(
        "aggregate position gradient",
        position_gradient.data(),
        &expected_gradient,
        ATOL,
    );

    let tool_gradient = aggregate
        .gradient
        .tool_position
        .as_ref()
        .expect("the tool-pose term contributes a tool-position gradient");
    let mut expected_tool = vec![0.0f32; BATCH * HORIZON * 3];
    for b in 0..BATCH {
        expected_tool[(b * HORIZON + HORIZON - 1) * 3] = TOOL_POSE_WEIGHT * TOOL_POSE_DELTA;
    }
    assert_close(
        "aggregate tool-position gradient",
        tool_gradient.data(),
        &expected_tool,
        ATOL,
    );

    let summed = collection.total(true).unwrap().unwrap();
    let analytic = analytic_totals();
    let mut expected_summed = vec![0.0f32; BATCH];
    for b in 0..BATCH {
        for h in 0..HORIZON {
            expected_summed[b] += analytic[b * HORIZON + h];
        }
    }
    assert_close(
        "aggregate summed cost",
        summed.value.data(),
        &expected_summed,
        ATOL,
    );
}

#[test]
fn manager_golden_single_batch_rows_match_the_batched_aggregate() {
    let fixture = Fixture::new();
    let mut batched_manager = aggregate_manager();
    let batched = batched_manager
        .compute_costs(&fixture.inputs(), &fixture.goals())
        .unwrap()
        .total(false)
        .unwrap()
        .unwrap();

    for b in 0..BATCH {
        let row_position = tensor(
            &[1, HORIZON, DOF],
            fixture.position.data()[b * HORIZON * DOF..(b + 1) * HORIZON * DOF].to_vec(),
        );
        let row_tool = ToolPose::new(
            vec!["tool".to_owned()],
            tensor(
                &[1, HORIZON, 1, 3],
                fixture.tool_pose.position().data()[b * HORIZON * 3..(b + 1) * HORIZON * 3]
                    .to_vec(),
            ),
            tensor(
                &[1, HORIZON, 1, 4],
                fixture.tool_pose.quaternion().data()[b * HORIZON * 4..(b + 1) * HORIZON * 4]
                    .to_vec(),
            ),
        )
        .unwrap();
        let row_goal_pose = GoalToolPose::new(
            vec!["tool".to_owned()],
            tensor(
                &[1, 1, 1, 1, 3],
                fixture.link_goal_poses.position().data()[b * 3..(b + 1) * 3].to_vec(),
            ),
            tensor(
                &[1, 1, 1, 1, 4],
                fixture.link_goal_poses.quaternion().data()[b * 4..(b + 1) * 4].to_vec(),
            ),
        )
        .unwrap();
        let current_idx = [current_indices()[b]];
        let goal_idx = [goal_indices()[b]];
        let link_idx = [0usize];
        let row_goals = CostGoals::new()
            .with_current(
                &fixture.current,
                &fixture.current_velocity,
                &current_idx,
                &fixture.state_dt,
            )
            .with_goal(&fixture.goal, &goal_idx)
            .with_link_goal_poses(&row_goal_pose, &link_idx);
        let mut single_manager = aggregate_manager();
        let single = single_manager
            .compute_costs(
                &CostInputs::new(&row_position).with_tool_pose(&row_tool),
                &row_goals,
            )
            .unwrap()
            .total(false)
            .unwrap()
            .unwrap();
        assert_eq!(
            single.value.data(),
            &batched.value.data()[b * HORIZON..(b + 1) * HORIZON],
            "batch row {b} cost must not depend on the other rows"
        );
        let batched_position = batched.gradient.position.as_ref().unwrap();
        let single_position = single.gradient.position.as_ref().unwrap();
        assert_eq!(
            single_position.data(),
            &batched_position.data()[b * HORIZON * DOF..(b + 1) * HORIZON * DOF],
            "batch row {b} position gradient must not depend on the other rows"
        );
        let batched_tool = batched.gradient.tool_position.as_ref().unwrap();
        let single_tool = single.gradient.tool_position.as_ref().unwrap();
        assert_eq!(
            single_tool.data(),
            &batched_tool.data()[b * HORIZON * 3..(b + 1) * HORIZON * 3],
            "batch row {b} tool gradient must not depend on the other rows"
        );
    }
}

struct NanProbe {
    name: &'static str,
    value: Option<f32>,
    gradient: Option<f32>,
    enabled: bool,
}

impl CostComponent for NanProbe {
    fn name(&self) -> &str {
        self.name
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    fn evaluate(
        &mut self,
        state: &CostInputs<'_>,
        _goals: &CostGoals<'_>,
    ) -> Result<Option<CostOutput>, CostError> {
        let shape = state.position.shape();
        let (batch, horizon) = (shape[0], shape[1]);
        let mut value = vec![1.0f32; batch * horizon];
        if let Some(injected) = self.value {
            value[0] = injected;
        }
        let gradient = self
            .gradient
            .map(|injected| {
                let mut data = vec![0.0f32; batch * horizon * shape[2]];
                data[0] = injected;
                CostGradient {
                    position: Some(tensor(shape, data)),
                    ..CostGradient::default()
                }
            })
            .unwrap_or_default();
        Ok(Some(CostOutput::new(
            tensor(&[batch, horizon], value),
            gradient,
        )))
    }
}

#[test]
fn manager_golden_non_finite_cost_returns_typed_error_naming_the_cost() {
    let position = tensor(&[BATCH, HORIZON, DOF], position_data());
    let inputs = CostInputs::new(&position);
    let goals = CostGoals::new();

    let mut manager = CostManager::new(false);
    manager
        .register(Box::new(NanProbe {
            name: "nan_probe",
            value: Some(f32::NAN),
            gradient: None,
            enabled: true,
        }))
        .unwrap();
    let error = manager.compute_costs(&inputs, &goals).unwrap_err();
    match &error {
        CostError::NonFiniteEntry { name } => assert_eq!(name, "nan_probe"),
        other => panic!("expected a non-finite entry error, got {other:?}"),
    }
    assert!(error.to_string().contains("nan_probe"));

    let mut manager = CostManager::new(false);
    manager
        .register(Box::new(NanProbe {
            name: "gradient_probe",
            value: None,
            gradient: Some(f32::INFINITY),
            enabled: true,
        }))
        .unwrap();
    let error = manager.compute_costs(&inputs, &goals).unwrap_err();
    match &error {
        CostError::NonFiniteEntry { name } => assert_eq!(name, "gradient_probe"),
        other => panic!("expected a non-finite entry error, got {other:?}"),
    }

    let error = CostCollection::new()
        .add(
            "manual",
            CostOutput::new(tensor(&[1, 1], vec![f32::NAN]), CostGradient::default()),
        )
        .unwrap_err();
    match &error {
        CostError::NonFiniteEntry { name } => assert_eq!(name, "manual"),
        other => panic!("expected a non-finite entry error, got {other:?}"),
    }

    let mut manager = CostManager::new(false);
    manager
        .register(Box::new(NanProbe {
            name: "finite_probe",
            value: None,
            gradient: None,
            enabled: true,
        }))
        .unwrap();
    let aggregate = manager
        .compute_costs(&inputs, &goals)
        .unwrap()
        .total(false)
        .unwrap()
        .unwrap();
    assert!(aggregate.value.is_finite());
    assert!(aggregate.gradient.is_finite());
}

#[test]
fn manager_golden_constraint_feasibility_and_rollout_metrics() {
    let fixture = Fixture::new();
    let mut manager = aggregate_manager();
    let collection = manager
        .compute_costs(&fixture.inputs(), &fixture.goals())
        .unwrap();
    let analytic = analytic_totals();

    let mut constraints = CostsAndConstraints::new();
    constraints.constraints = collection.clone();
    let mask = constraints.feasible(false).unwrap().unwrap();
    for b in 0..BATCH {
        for h in 0..HORIZON {
            assert_eq!(
                mask.get(&[b, h]).unwrap(),
                analytic[b * HORIZON + h] <= 0.0,
                "constraint feasibility at ({b}, {h})"
            );
        }
    }
    let summed = constraints.feasible(true).unwrap().unwrap();
    for b in 0..BATCH {
        let total = (0..HORIZON)
            .map(|h| analytic[b * HORIZON + h])
            .fold(0.0f32, |left, right| left + right);
        assert_eq!(summed.get(&[b]).unwrap(), total <= 0.0);
    }

    let mut costs_only = CostsAndConstraints::new();
    costs_only.costs = collection.clone();
    let metrics = RolloutMetrics::new(costs_only.clone(), ConvergenceCollection::new()).unwrap();
    assert!(metrics.feasible.is_none(), "no constraint means feasible");
    assert!(metrics.is_feasible());

    let path = Feasibility::new(
        vec![BATCH, HORIZON],
        (0..BATCH * HORIZON)
            .map(|index| index % HORIZON != HORIZON - 1)
            .collect(),
    )
    .unwrap();
    let mut convergence = ConvergenceCollection::new();
    convergence
        .add(
            "tool_pose_path_valid",
            tensor(
                &[BATCH, HORIZON],
                path.values()
                    .iter()
                    .map(|value| if *value { 1.0 } else { 0.0 })
                    .collect(),
            ),
        )
        .unwrap();
    let metrics = RolloutMetrics::new(costs_only, convergence.clone()).unwrap();
    assert!(!metrics.is_feasible());

    let metrics = RolloutMetrics::new(constraints, convergence).unwrap();
    let feasible = metrics.feasible.as_ref().unwrap();
    for b in 0..BATCH {
        for h in 0..HORIZON {
            let expected = analytic[b * HORIZON + h] <= 0.0 && h + 1 != HORIZON;
            assert_eq!(
                feasible.get(&[b, h]).unwrap(),
                expected,
                "conjoined feasibility at ({b}, {h})"
            );
        }
    }

    let mut mixed = CostCollection::new();
    let mixed_value = (0..BATCH * HORIZON)
        .map(|index| if index % HORIZON < 2 { 0.0 } else { 1.0 })
        .collect::<Vec<f32>>();
    mixed
        .add(
            "limit",
            CostOutput::new(
                tensor(&[BATCH, HORIZON], mixed_value),
                CostGradient::default(),
            ),
        )
        .unwrap();
    let mut mixed_constraints = CostsAndConstraints::new();
    mixed_constraints.constraints = mixed;
    let mut mixed_convergence = ConvergenceCollection::new();
    mixed_convergence
        .add(
            "tool_pose_path_valid",
            tensor(
                &[BATCH, HORIZON],
                (0..BATCH * HORIZON)
                    .map(|index| if index % HORIZON == 1 { 0.0 } else { 1.0 })
                    .collect(),
            ),
        )
        .unwrap();
    let metrics = RolloutMetrics::new(mixed_constraints, mixed_convergence).unwrap();
    let feasible = metrics.feasible.as_ref().unwrap();
    for b in 0..BATCH {
        assert!(
            feasible.get(&[b, 0]).unwrap(),
            "({b}, 0) satisfies both masks"
        );
        assert!(
            !feasible.get(&[b, 1]).unwrap(),
            "({b}, 1) satisfies the constraint but not the path mask"
        );
        assert!(
            !feasible.get(&[b, 2]).unwrap(),
            "({b}, 2) violates the constraint"
        );
    }
}

#[test]
fn manager_golden_convergence_fields_match_analytic_reference() {
    let fixture = Fixture::new();
    let mut manager = aggregate_manager();
    let convergence = manager
        .compute_convergence(&fixture.inputs(), &fixture.goals())
        .unwrap();
    assert_eq!(
        convergence.names().collect::<Vec<_>>(),
        vec![
            "tool_pose_position_tolerance",
            "tool_pose_orientation_tolerance",
            "tool_pose_goalset_index",
            "tool_pose_path_valid",
            "tool_pose_path_error",
            "start_cspace_dist_tolerance",
            "target_cspace_dist_tolerance",
        ]
    );

    let start = convergence.get("start_cspace_dist_tolerance").unwrap();
    assert_close(
        "start cspace tolerance",
        start.data(),
        &analytic_distances(
            fixture.position.data(),
            &current_rows(),
            &current_indices(),
            START_DIST_WEIGHT,
        ),
        ATOL,
    );
    let target = convergence.get("target_cspace_dist_tolerance").unwrap();
    assert_close(
        "target cspace tolerance",
        target.data(),
        &analytic_distances(
            fixture.position.data(),
            &goal_rows(),
            &goal_indices(),
            TARGET_DIST_WEIGHT,
        ),
        ATOL,
    );

    let tool = convergence.get("tool_pose_position_tolerance").unwrap();
    assert_eq!(tool.shape(), &[BATCH, HORIZON, 1]);
    for b in 0..BATCH {
        for h in 0..HORIZON {
            let expected = if h + 1 == HORIZON {
                TOOL_POSE_DELTA
            } else {
                0.0
            };
            let actual = tool.data()[b * HORIZON + h];
            assert!((actual - expected).abs() <= ATOL, "({b}, {h}): {actual}");
        }
    }
    let rotation = convergence.get("tool_pose_orientation_tolerance").unwrap();
    assert!(rotation.data().iter().all(|value| *value == 0.0));
    let goalset = convergence.get("tool_pose_goalset_index").unwrap();
    assert!(goalset.data().iter().all(|value| *value == 0.0));
    let path = convergence.get("tool_pose_path_valid").unwrap();
    assert!(
        path.data().iter().all(|value| *value == 1.0),
        "no tolerance is enforced by default, so every state is valid"
    );
}

#[test]
fn manager_golden_enforced_tolerances_gate_path_validity() {
    let criteria = ToolPoseCriteria::default()
        .with_tolerance([0.1, 0.0], [0.05, 0.0])
        .with_tolerance_enforcement(true, true);
    let cfg = ToolPoseCostCfg::new(&[1.0, 0.0], vec!["tool".to_owned()], vec![criteria]).unwrap();
    let mut manager = CostManager::new(false);
    manager
        .register(Box::new(ToolPoseComponent::new(
            ToolPoseCost::new(cfg).unwrap(),
        )))
        .unwrap();
    let fixture = Fixture::new();
    let goals = CostGoals::new().with_link_goal_poses(&fixture.link_goal_poses, &fixture.link_idxs);
    let convergence = manager
        .compute_convergence(&fixture.inputs(), &goals)
        .unwrap();
    let path = convergence.get("tool_pose_path_valid").unwrap();
    for b in 0..BATCH {
        for h in 0..HORIZON {
            let expected = if h + 1 == HORIZON { 0.0 } else { 1.0 };
            assert_eq!(path.data()[b * HORIZON + h], expected, "({b}, {h})");
        }
    }
    let error = convergence.get("tool_pose_path_error").unwrap();
    assert_eq!(error.shape(), &[BATCH, HORIZON, 1]);
    for b in 0..BATCH {
        assert!(
            (error.data()[(b + 1) * HORIZON - 1] - TOOL_POSE_DELTA).abs() <= ATOL,
            "terminal path error of batch {b}"
        );
        assert_eq!(error.data()[b * HORIZON], 0.0);
    }
}

#[test]
fn manager_golden_multi_link_goalset_index_and_feasibility_keep_the_link_axis() {
    // `cost_manager_robot.py:427-437` adds the forward goalset index unchanged, so
    // the convergence field carries `[batch, horizon, links]`; folding two link
    // values into the `[batch, horizon]` cost shape is the defect this pins.
    const LINKS: usize = 2;
    const GOALSET: usize = 2;
    const MULTI_HORIZON: usize = 2;
    let projector = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let left = ToolPoseCriteria::track_position(projector, [1.0; 3]);
    let right = ToolPoseCriteria::track_position(projector, [1.0; 3])
        .with_tolerance([0.15, 0.0], [0.05, 0.0])
        .with_tolerance_enforcement(true, true);
    let frames = vec!["tool_left".to_owned(), "tool_right".to_owned()];
    let cfg = ToolPoseCostCfg::new(&[1.0, 0.0], frames.clone(), vec![left, right]).unwrap();
    let mut manager = CostManager::new(false);
    manager
        .register(Box::new(ToolPoseComponent::new(
            ToolPoseCost::new(cfg).unwrap(),
        )))
        .unwrap();

    // Current poses `[1, 2, 2, 3]`: at the path step the right link sits 0.02 m
    // from its nearer goal set, at the terminal step 0.3 m from it.
    let mut current = Vec::with_capacity(MULTI_HORIZON * LINKS * 3);
    current.extend_from_slice(&[0.06, 0.0, 0.0]);
    current.extend_from_slice(&[0.32, 0.0, 0.0]);
    current.extend_from_slice(&[0.0, 0.0, 0.0]);
    current.extend_from_slice(&[0.0, 0.0, 0.0]);
    let tool_pose = ToolPose::new(
        frames.clone(),
        tensor(&[1, MULTI_HORIZON, LINKS, 3], current),
        tensor(
            &[1, MULTI_HORIZON, LINKS, 4],
            [1.0, 0.0, 0.0, 0.0].repeat(MULTI_HORIZON * LINKS),
        ),
    )
    .unwrap();

    // Goals `[1, 1, 2, 2, 3]`: the right link's nearer candidate is goal set 1.
    let mut goal_positions = Vec::with_capacity(LINKS * GOALSET * 3);
    goal_positions.extend_from_slice(&[0.1, 0.0, 0.0]);
    goal_positions.extend_from_slice(&[0.5, 0.0, 0.0]);
    goal_positions.extend_from_slice(&[0.4, 0.0, 0.0]);
    goal_positions.extend_from_slice(&[0.3, 0.0, 0.0]);
    let link_goal_poses = GoalToolPose::new(
        frames,
        tensor(&[1, 1, LINKS, GOALSET, 3], goal_positions),
        tensor(
            &[1, 1, LINKS, GOALSET, 4],
            [1.0, 0.0, 0.0, 0.0].repeat(LINKS * GOALSET),
        ),
    )
    .unwrap();
    let position = tensor(&[1, MULTI_HORIZON, DOF], vec![0.0; MULTI_HORIZON * DOF]);
    let link_idxs = [0usize];
    let goals = CostGoals::new().with_link_goal_poses(&link_goal_poses, &link_idxs);
    let inputs = CostInputs::new(&position).with_tool_pose(&tool_pose);

    let costs = manager.compute_costs(&inputs, &goals).unwrap();
    let tool_pose_cost = costs.get("tool_pose").unwrap();
    assert_eq!(tool_pose_cost.value.shape(), &[1, MULTI_HORIZON]);
    assert_close(
        "multi-link tool-pose cost",
        tool_pose_cost.value.data(),
        &[0.0008, 0.05],
        ATOL,
    );

    let convergence = manager.compute_convergence(&inputs, &goals).unwrap();
    let goalset = convergence.get("tool_pose_goalset_index").unwrap();
    assert_eq!(goalset.shape(), &[1, MULTI_HORIZON, LINKS]);
    assert_close(
        "multi-link goalset index",
        goalset.data(),
        &[0.0, 1.0, 0.0, 1.0],
        0.0,
    );
    let distance = convergence.get("tool_pose_position_tolerance").unwrap();
    assert_eq!(distance.shape(), &[1, MULTI_HORIZON, LINKS]);
    assert_close(
        "multi-link position tolerance",
        distance.data(),
        &[0.04, 0.0, 0.1, 0.3],
        ATOL,
    );
    let path = convergence.get("tool_pose_path_valid").unwrap();
    assert_eq!(path.shape(), &[1, MULTI_HORIZON]);
    assert_close("multi-link path validity", path.data(), &[1.0, 0.0], 0.0);
    let error = convergence.get("tool_pose_path_error").unwrap();
    assert_eq!(error.shape(), &[1, MULTI_HORIZON, LINKS]);
    assert_close(
        "multi-link path error",
        error.data(),
        &[0.0, 0.0, 0.0, 0.3],
        ATOL,
    );
}

#[test]
fn manager_golden_config_builds_and_registers_every_configured_term() {
    let mut cfg = RobotCostManagerCfg::new();
    cfg.cspace_cfg = Some(position_cspace_cfg());
    cfg.tool_pose_cfg = Some(tool_pose_cfg(TOOL_POSE_WEIGHT));
    cfg.start_cspace_dist_cfg = Some(CSpaceDistCostCfg::new(&[START_DIST_WEIGHT], DOF).unwrap());
    cfg.target_cspace_dist_cfg = Some(CSpaceDistCostCfg::new(&[TARGET_DIST_WEIGHT], DOF).unwrap());
    assert_eq!(
        cfg.cost_names(),
        vec![
            "cspace",
            "tool_pose",
            "start_cspace_dist",
            "target_cspace_dist"
        ]
    );
    assert!(!cfg.requires_tool_jacobians());
    cfg.validate().unwrap();
    let manager = cfg.build(None, false).unwrap();
    assert_eq!(manager.get_cost_component_names(), cfg.cost_names());
    let registration = manager.registration();
    registration.validate().unwrap();
    assert_eq!(registration.entries.len(), 4);
    assert_eq!(
        registration
            .get("start_cspace_dist")
            .unwrap()
            .effective_weight,
        vec![START_DIST_WEIGHT]
    );
    assert_eq!(
        registration
            .get("target_cspace_dist")
            .unwrap()
            .effective_weight,
        vec![TARGET_DIST_WEIGHT]
    );

    cfg.tool_velocity_limit_cfg = Some(
        ToolVelocityLimitCostCfg::new(
            &[1.0, 1.0],
            vec!["tool".to_owned()],
            vec![ToolVelocityLimitCriteria::limit(1.0, 1.0)],
        )
        .unwrap(),
    );
    assert!(cfg.requires_tool_jacobians());
    cfg.validate().unwrap();

    let mut self_collision = RobotCostManagerCfg::new();
    self_collision.self_collision_cfg = Some(SelfCollisionCostCfg::new(&[1.0], 4).unwrap());
    let error = self_collision.build(None, false).unwrap_err();
    assert!(
        matches!(&error, CostError::Invalid { what, .. } if *what == "self_collision"),
        "expected a self-collision input error, got {error:?}"
    );

    let mut bad = SelfCollisionCostCfg::new(&[1.0], 4).unwrap();
    bad.base.weight[0] = f32::NAN;
    let bad = RobotCostManagerCfg {
        self_collision_cfg: Some(bad),
        ..RobotCostManagerCfg::default()
    };
    assert!(matches!(
        bad.validate(),
        Err(CostError::InvalidWeight {
            cost: "self_collision",
            ..
        })
    ));
}

#[test]
fn manager_golden_registry_rejects_duplicates_and_unknown_names() {
    let mut manager = CostManager::new(false);
    manager
        .register(Box::new(NanProbe {
            name: "probe",
            value: None,
            gradient: None,
            enabled: true,
        }))
        .unwrap();
    let error = manager
        .register(Box::new(NanProbe {
            name: "probe",
            value: None,
            gradient: None,
            enabled: true,
        }))
        .unwrap_err();
    assert!(matches!(&error, CostError::DuplicateCost { name } if name == "probe"));
    let error = manager.enable_cost_component("missing").unwrap_err();
    assert!(matches!(&error, CostError::UnknownCost { name } if name == "missing"));
    manager.disable_cost_component("probe").unwrap();
    assert!(manager.get_enabled_costs().is_empty());
    let position = tensor(&[1, 1, 1], vec![0.0]);
    let collection = manager
        .compute_costs(&CostInputs::new(&position), &CostGoals::new())
        .unwrap();
    assert!(collection.is_empty());
    assert_eq!(manager.batch_size(), Some(1));
    assert_eq!(manager.horizon(), Some(1));
    assert!(matches!(
        manager.setup_batch(0, 1),
        Err(CostError::Invalid { .. })
    ));
}

#[test]
fn manager_golden_aggregate_helpers_expose_empty_and_gradient_shapes() {
    let empty: Option<CostAggregate> = CostCollection::new().total(false).unwrap();
    assert!(empty.is_none());
    assert!(
        CostsAndConstraints::new()
            .total_cost(false)
            .unwrap()
            .is_none()
    );
    assert!(
        CostsAndConstraints::new()
            .feasible(false)
            .unwrap()
            .is_none()
    );
    let mut mixed = CostCollection::new();
    mixed
        .add(
            "value",
            CostOutput::new(tensor(&[2, 3], vec![1.0; 6]), CostGradient::default()),
        )
        .unwrap();
    let shape_error = mixed
        .add(
            "other",
            CostOutput::new(tensor(&[2, 4], vec![1.0; 8]), CostGradient::default()),
        )
        .unwrap_err();
    assert!(matches!(shape_error, CostError::Shape { .. }));

    let mut collection = CostCollection::new();
    collection
        .add(
            "first",
            CostOutput::new(
                tensor(&[2, 3], vec![1.0; 6]),
                CostGradient {
                    position: Some(tensor(&[2, 3, 1], vec![1.0; 6])),
                    ..CostGradient::default()
                },
            ),
        )
        .unwrap();
    collection
        .add(
            "second",
            CostOutput::new(
                tensor(&[2, 3], vec![1.0; 6]),
                CostGradient {
                    position: Some(tensor(&[2, 3, 2], vec![1.0; 12])),
                    ..CostGradient::default()
                },
            ),
        )
        .unwrap();
    assert!(matches!(
        collection.total(false),
        Err(CostError::Shape { .. })
    ));
}

#[test]
fn manager_golden_base_cost_cfg_weight_is_validated() {
    assert!(BaseCostCfg::new("probe", &[1.0, 0.0]).is_ok());
    assert!(matches!(
        BaseCostCfg::new("probe", &[f32::NAN]),
        Err(CostError::InvalidWeight { .. })
    ));
}
