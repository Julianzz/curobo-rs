// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pose-only least-squares residual used by the seed stage.

use curobo_cost::ToolPoseCost;
use curobo_kinematics::{Kinematics, KinematicsState};
use curobo_optim::{LeastSquaresObjective, OptimError};
use curobo_types::{GoalToolPose, JointState, Tensor};

use crate::geometry::rotation_residual;

const POSE_RESIDUALS: usize = 6;

#[derive(Clone, Copy)]
pub(crate) struct PoseContext<'a> {
    pub(crate) kinematics: &'a Kinematics,
    pub(crate) cost: &'a ToolPoseCost,
    pub(crate) goals: &'a GoalToolPose,
    pub(crate) lower: &'a [f32],
    pub(crate) upper: &'a [f32],
    pub(crate) joint_limit_weight: f32,
}

impl PoseContext<'_> {
    pub(crate) fn forward(&self, position: &[f32]) -> Result<KinematicsState, OptimError> {
        let dof = self.kinematics.dof();
        if position.len() != dof {
            return Err(OptimError::Shape {
                what: "ik joint position",
                expected: dof,
                found: position.len(),
            });
        }
        let tensor =
            Tensor::new(&[1, 1, dof], position.to_vec()).map_err(|_| OptimError::Numerical {
                what: "ik joint position layout was rejected",
            })?;
        let state = JointState::from_position(tensor, Some(self.kinematics.joint_names().to_vec()))
            .map_err(|_| OptimError::Numerical {
                what: "ik joint state was rejected",
            })?;
        self.kinematics
            .forward(&state)
            .map_err(|_| OptimError::Numerical {
                what: "ik forward kinematics rejected a bounded joint position",
            })
    }

    pub(crate) fn pose_cost(
        &self,
        state: &KinematicsState,
        problem: usize,
    ) -> Result<Vec<f32>, OptimError> {
        let goalset = self.goals.num_goalset();
        let links = self.kinematics.tool_frames().len();
        let output = self
            .cost
            .forward(state.tool_poses(), self.goals, &[problem], None)
            .map_err(|_| OptimError::Numerical {
                what: "ik pose cost rejected a forward-kinematics state",
            })?;
        let mut flat = Vec::with_capacity(links * 3);
        for link in 0..links {
            let goal = output.goalset_index[link] as usize;
            let cell = (problem * links + link) * goalset + goal;
            flat.extend_from_slice(&self.goals.position().data()[cell * 3..cell * 3 + 3]);
            flat.extend_from_slice(&self.goals.quaternion().data()[cell * 4..cell * 4 + 4]);
        }
        Ok(flat)
    }
}

/// Least-squares pose and joint-limit residual of one problem.
pub(crate) struct PoseResidual<'a> {
    context: PoseContext<'a>,
    problem: usize,
}

impl<'a> PoseResidual<'a> {
    pub(crate) fn new(context: PoseContext<'a>, problem: usize) -> Self {
        Self { context, problem }
    }
}

impl LeastSquaresObjective for PoseResidual<'_> {
    fn residual_count(&self, dim: usize) -> usize {
        POSE_RESIDUALS * self.context.kinematics.tool_frames().len() + dim
    }

    fn residual_and_jacobian(
        &mut self,
        position: &[f32],
        residual: &mut [f32],
        jacobian: &mut [f32],
    ) -> Result<f32, OptimError> {
        let dim = position.len();
        let links = self.context.kinematics.tool_frames().len();
        let count = self.residual_count(dim);
        if residual.len() != count || jacobian.len() != count * dim {
            return Err(OptimError::Shape {
                what: "ik pose residual buffer",
                expected: count * dim,
                found: jacobian.len(),
            });
        }

        let state = self.context.forward(position)?;
        let targets = self.context.pose_cost(&state, self.problem)?;
        let weights = &self.context.cost.cfg().base.weight;
        let position_scale = weights[0].sqrt();
        let rotation_scale = (2.0 * weights[1]).sqrt();

        let current_position = state.tool_poses().position().data();
        let current_quaternion = state.tool_poses().quaternion().data();
        let tool_jacobian = state.tool_jacobians().data();

        jacobian.fill(0.0);
        for link in 0..links {
            let target = &targets[link * 7..link * 7 + 7];
            let row = POSE_RESIDUALS * link;
            let quaternion = &current_quaternion[link * 4..link * 4 + 4];
            let rotation = rotation_residual(
                [quaternion[0], quaternion[1], quaternion[2], quaternion[3]],
                [target[3], target[4], target[5], target[6]],
            )
            .map_err(|_| OptimError::Numerical {
                what: "ik rotation residual has no rotation",
            })?;
            let position_index = link * 3;
            let delta = [
                current_position[position_index] - target[0],
                current_position[position_index + 1] - target[1],
                current_position[position_index + 2] - target[2],
            ];
            for axis in 0..3 {
                residual[row + axis] = position_scale * delta[axis];
                residual[row + 3 + axis] = rotation_scale * rotation.residual[axis];
            }
            let jacobian_base = link * POSE_RESIDUALS * dim;
            for joint in 0..dim {
                for axis in 0..3 {
                    jacobian[(row + axis) * dim + joint] =
                        position_scale * tool_jacobian[jacobian_base + axis * dim + joint];
                    let angular = [
                        tool_jacobian[jacobian_base + 3 * dim + joint],
                        tool_jacobian[jacobian_base + 4 * dim + joint],
                        tool_jacobian[jacobian_base + 5 * dim + joint],
                    ];
                    let angular_row = rotation.linearization[axis];
                    let value = angular_row[0] * angular[0]
                        + angular_row[1] * angular[1]
                        + angular_row[2] * angular[2];
                    jacobian[(row + 3 + axis) * dim + joint] = rotation_scale * value;
                }
            }
        }

        let base = POSE_RESIDUALS * links;
        for joint in 0..dim {
            let weight = self.context.joint_limit_weight;
            let upper = (position[joint] - self.context.upper[joint]).max(0.0);
            let lower = (self.context.lower[joint] - position[joint]).max(0.0);
            residual[base + joint] = weight * (lower + upper);
            let sign = if upper > 0.0 {
                1.0
            } else if lower > 0.0 {
                -1.0
            } else {
                0.0
            };
            jacobian[(base + joint) * dim + joint] = weight * sign;
        }

        let mut cost = 0.0f32;
        for value in residual.iter() {
            cost += 0.5 * value * value;
        }
        if !cost.is_finite() || residual.iter().any(|value| !value.is_finite()) {
            return Err(OptimError::NonFinite {
                field: "ik pose residual",
                value: cost,
            });
        }
        Ok(cost)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{goal, two_link_kinematics};
    use curobo_cost::{ToolPoseCost, ToolPoseCostCfg, ToolPoseCriteria};

    fn seed_cost(kinematics: &Kinematics) -> ToolPoseCost {
        ToolPoseCost::new(
            ToolPoseCostCfg::new(
                &[1.0, 1.0],
                kinematics.tool_frames().to_vec(),
                vec![ToolPoseCriteria::default()],
            )
            .expect("the seed cost configuration is valid"),
        )
        .expect("the seed cost builds")
    }

    #[test]
    fn ik_golden_seed_residual_jacobian_matches_finite_difference() {
        let kinematics = two_link_kinematics(false);
        let goals = goal(&kinematics, &[&[0.4, -0.9]]);
        let cost = seed_cost(&kinematics);
        let lower = [-3.0f32, -3.0];
        let upper = [3.0f32, 3.0];
        let context = PoseContext {
            kinematics: &kinematics,
            cost: &cost,
            goals: &goals,
            lower: &lower,
            upper: &upper,
            joint_limit_weight: 0.25,
        };
        let mut objective = PoseResidual::new(context, 0);
        let position = [0.2f32, -0.5];
        let dim = position.len();
        let count = objective.residual_count(dim);
        let mut residual = vec![0.0f32; count];
        let mut jacobian = vec![0.0f32; count * dim];
        let value = objective
            .residual_and_jacobian(&position, &mut residual, &mut jacobian)
            .expect("the residual evaluates");
        let collected: f32 = residual.iter().map(|entry| 0.5 * entry * entry).sum();
        assert!(
            (value - collected).abs() <= 1.0e-6,
            "cost {value} vs half squared residual {collected}"
        );
        let state = kinematics
            .forward(
                &JointState::from_position(
                    Tensor::new(&[1, 1, dim], position.to_vec()).expect("the layout is valid"),
                    None,
                )
                .expect("the state is valid"),
            )
            .expect("forward kinematics evaluates");
        let pose_value = cost
            .forward(state.tool_poses(), &goals, &[0], None)
            .expect("the pose cost evaluates")
            .output
            .value
            .data()[0];
        assert!(
            (value - pose_value).abs() <= 1.0e-5,
            "residual cost {value} vs curobo-cost pose value {pose_value}"
        );

        let step = 1.0e-3f32;
        let mut plus_residual = vec![0.0f32; count];
        let mut minus_residual = vec![0.0f32; count];
        let mut scratch = vec![0.0f32; count * dim];
        for joint in 0..dim {
            let mut plus = position;
            plus[joint] += step;
            let mut minus = position;
            minus[joint] -= step;
            objective
                .residual_and_jacobian(&plus, &mut plus_residual, &mut scratch)
                .expect("the plus residual evaluates");
            objective
                .residual_and_jacobian(&minus, &mut minus_residual, &mut scratch)
                .expect("the minus residual evaluates");
            for row in 0..count {
                let finite_difference = (plus_residual[row] - minus_residual[row]) / (2.0 * step);
                let analytic = jacobian[row * dim + joint];
                assert!(
                    (analytic - finite_difference).abs() <= 2.0e-3,
                    "residual row {row} joint {joint}: analytic {analytic} vs {finite_difference}"
                );
            }
        }
    }
}
