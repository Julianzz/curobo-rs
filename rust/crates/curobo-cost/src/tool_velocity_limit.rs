// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Projected world-frame tool speed limits.
//!
//! Mirrors `cost_tool_velocity_limit.py`, `criteria_tool_velocity_limit.py`, and
//! `wp_tool_velocity_limit.py`: each tool twist `J(q) qdot` is projected,
//! scaled, and compared against a maximum speed, with a squared hinge beyond it.

use curobo_types::Tensor;

use crate::base::{BaseCostCfg, CostGradient, CostOutput, CostTerm};
use crate::error::CostError;
use crate::pose_metric::{Matrix3, mat_t_vec, mat_vec, norm_squared, scale3};
use crate::tensor_util::{check_shape, from_vec, require_finite};

/// Projected linear and angular speed limits of one tool frame.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolVelocityLimitCriteria {
    /// World-frame linear projector.
    pub linear_projector: Matrix3,
    /// World-frame angular projector.
    pub angular_projector: Matrix3,
    /// Per-axis scale applied after the linear projection.
    pub linear_axis_scale: [f32; 3],
    /// Per-axis scale applied after the angular projection.
    pub angular_axis_scale: [f32; 3],
    /// Maximum projected linear speed in meters per second.
    pub max_linear_speed: f32,
    /// Maximum projected angular speed in radians per second.
    pub max_angular_speed: f32,
}

impl Default for ToolVelocityLimitCriteria {
    fn default() -> Self {
        Self::disabled()
    }
}

impl ToolVelocityLimitCriteria {
    /// Criteria with both projectors disabled.
    pub fn disabled() -> Self {
        Self {
            linear_projector: [[0.0; 3]; 3],
            angular_projector: [[0.0; 3]; 3],
            linear_axis_scale: [1.0; 3],
            angular_axis_scale: [1.0; 3],
            max_linear_speed: 0.0,
            max_angular_speed: 0.0,
        }
    }

    /// Criteria that limit the full linear and angular twist.
    pub fn limit(max_linear_speed: f32, max_angular_speed: f32) -> Self {
        Self {
            linear_projector: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            angular_projector: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            linear_axis_scale: [1.0; 3],
            angular_axis_scale: [1.0; 3],
            max_linear_speed,
            max_angular_speed,
        }
    }

    /// Validate the projectors, scales, and limits.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::NonFinite`] for a non-finite entry and
    /// [`CostError::NegativeParameter`] for a negative speed limit.
    pub fn validate(&self) -> Result<(), CostError> {
        for projector in [&self.linear_projector, &self.angular_projector] {
            if projector.iter().flatten().any(|value| !value.is_finite()) {
                return Err(CostError::NonFinite {
                    what: "tool velocity limit projector",
                });
            }
        }
        for scale in [&self.linear_axis_scale, &self.angular_axis_scale] {
            if scale.iter().any(|value| !value.is_finite()) {
                return Err(CostError::NonFinite {
                    what: "tool velocity limit axis scale",
                });
            }
        }
        for limit in [self.max_linear_speed, self.max_angular_speed] {
            if !limit.is_finite() || limit < 0.0 {
                return Err(CostError::NegativeParameter {
                    what: "tool velocity limit",
                    value: limit,
                });
            }
        }
        Ok(())
    }
}

/// Configuration of a projected tool speed-limit cost.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolVelocityLimitCostCfg {
    /// Weight vector `[linear, angular]` and output flags.
    pub base: BaseCostCfg,
    /// Tool frames in link order.
    pub tool_frames: Vec<String>,
    /// Criteria in the same order as `tool_frames`.
    pub criteria: Vec<ToolVelocityLimitCriteria>,
}

impl ToolVelocityLimitCostCfg {
    /// Build the configuration.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::WeightLength`] for a weight other than two entries,
    /// [`CostError::Invalid`] for an empty frame list, [`CostError::Shape`] for
    /// a mismatched criteria count, and the criteria validation failures.
    pub fn new(
        weight: &[f32],
        tool_frames: Vec<String>,
        criteria: Vec<ToolVelocityLimitCriteria>,
    ) -> Result<Self, CostError> {
        if weight.len() != 2 {
            return Err(CostError::WeightLength {
                cost: "tool_velocity_limit",
                expected: 2,
                found: weight.len(),
            });
        }
        if tool_frames.is_empty() {
            return Err(CostError::Invalid {
                what: "tool_velocity_limit tool_frames",
                detail: "at least one tool frame is required".to_owned(),
            });
        }
        if criteria.len() != tool_frames.len() {
            return Err(CostError::Shape {
                what: "tool_velocity_limit criteria",
                expected: vec![tool_frames.len()],
                found: vec![criteria.len()],
            });
        }
        for criteria in &criteria {
            criteria.validate()?;
        }
        Ok(Self {
            base: BaseCostCfg::new("tool_velocity_limit", weight)?,
            tool_frames,
            criteria,
        })
    }
}

/// Evaluation result of the tool speed-limit cost.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolVelocityLimitOutput {
    /// Cost and derivatives.
    pub output: CostOutput,
    /// Projected twist cotangent `[batch, horizon, links, 6]`, linear rows first.
    pub twist_gradient: Tensor,
    /// Per-link linear violation `[batch, horizon, links]`.
    pub linear_violation: Tensor,
    /// Per-link angular violation `[batch, horizon, links]`.
    pub angular_violation: Tensor,
}

/// Projected world-frame tool speed-limit cost.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolVelocityLimitCost {
    cfg: ToolVelocityLimitCostCfg,
}

impl ToolVelocityLimitCost {
    /// Build the cost.
    ///
    /// # Errors
    ///
    /// Returns the [`ToolVelocityLimitCostCfg::new`] failures.
    pub fn new(cfg: ToolVelocityLimitCostCfg) -> Result<Self, CostError> {
        cfg.base.validate("tool_velocity_limit", 2)?;
        if cfg.criteria.len() != cfg.tool_frames.len() {
            return Err(CostError::Shape {
                what: "tool_velocity_limit criteria",
                expected: vec![cfg.tool_frames.len()],
                found: vec![cfg.criteria.len()],
            });
        }
        for criteria in &cfg.criteria {
            criteria.validate()?;
        }
        Ok(Self { cfg })
    }

    /// Configuration this cost evaluates.
    pub fn cfg(&self) -> &ToolVelocityLimitCostCfg {
        &self.cfg
    }

    /// Evaluate the speed limits.
    ///
    /// `tool_jacobians` is `[batch, horizon, links, 6, dof]` with world-frame
    /// linear rows before angular rows, matching the kinematics contract.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Shape`] for a malformed input and
    /// [`CostError::NonFinite`] for a non-finite input.
    pub fn forward(
        &self,
        joint_velocity: &Tensor,
        tool_jacobians: &Tensor,
    ) -> Result<ToolVelocityLimitOutput, CostError> {
        let links = self.cfg.tool_frames.len();
        let shape = joint_velocity.shape();
        if shape.len() != 3 {
            return Err(CostError::Shape {
                what: "tool_velocity_limit joint_velocity",
                expected: vec![1, 1, 1],
                found: shape.to_vec(),
            });
        }
        let (batch, horizon, dof) = (shape[0], shape[1], shape[2]);
        require_finite("tool_velocity_limit joint_velocity", joint_velocity)?;
        check_shape(
            "tool_velocity_limit tool_jacobians",
            tool_jacobians,
            &[batch, horizon, links, 6, dof],
        )?;
        require_finite("tool_velocity_limit tool_jacobians", tool_jacobians)?;

        let velocity = joint_velocity.data();
        let jacobians = tool_jacobians.data();
        let linear_weight = self.cfg.base.weight[0];
        let angular_weight = self.cfg.base.weight[1];

        let mut value = vec![0.0f32; batch * horizon];
        let mut velocity_gradient = vec![0.0f32; batch * horizon * dof];
        let mut twist_gradient = vec![0.0f32; batch * horizon * links * 6];
        let mut linear_violation = vec![0.0f32; batch * horizon * links];
        let mut angular_violation = vec![0.0f32; batch * horizon * links];

        for state in 0..batch * horizon {
            let velocity_base = state * dof;
            let mut gradient = vec![0.0f32; dof];
            for link in 0..links {
                let jacobian_base = (state * links + link) * 6 * dof;
                let mut linear = [0.0f32; 3];
                let mut angular = [0.0f32; 3];
                for joint in 0..dof {
                    let qdot = velocity[velocity_base + joint];
                    for row in 0..3 {
                        linear[row] += jacobians[jacobian_base + row * dof + joint] * qdot;
                    }
                    for row in 0..3 {
                        angular[row] += jacobians[jacobian_base + (3 + row) * dof + joint] * qdot;
                    }
                }
                let criteria = &self.cfg.criteria[link];
                let linear_metric = speed_metric(
                    linear,
                    criteria.linear_projector,
                    criteria.linear_axis_scale,
                    criteria.max_linear_speed,
                    linear_weight,
                );
                let angular_metric = speed_metric(
                    angular,
                    criteria.angular_projector,
                    criteria.angular_axis_scale,
                    criteria.max_angular_speed,
                    angular_weight,
                );
                value[state] += linear_metric.cost + angular_metric.cost;
                linear_violation[state * links + link] = linear_metric.violation;
                angular_violation[state * links + link] = angular_metric.violation;
                let twist_base = (state * links + link) * 6;
                for row in 0..3 {
                    twist_gradient[twist_base + row] = linear_metric.gradient[row];
                    twist_gradient[twist_base + 3 + row] = angular_metric.gradient[row];
                }
                for joint in 0..dof {
                    let mut total = 0.0f32;
                    for row in 0..6 {
                        total += jacobians[jacobian_base + row * dof + joint]
                            * twist_gradient[twist_base + row];
                    }
                    gradient[joint] += total;
                }
            }
            velocity_gradient[velocity_base..velocity_base + dof].copy_from_slice(&gradient);
        }

        Ok(ToolVelocityLimitOutput {
            output: CostOutput::new(
                from_vec(&[batch, horizon], value)?,
                CostGradient {
                    velocity: Some(from_vec(&[batch, horizon, dof], velocity_gradient)?),
                    ..CostGradient::default()
                },
            ),
            twist_gradient: from_vec(&[batch, horizon, links, 6], twist_gradient)?,
            linear_violation: from_vec(&[batch, horizon, links], linear_violation)?,
            angular_violation: from_vec(&[batch, horizon, links], angular_violation)?,
        })
    }

    /// Evaluate the speed limits from a forward-kinematics state.
    ///
    /// # Errors
    ///
    /// Returns the [`ToolVelocityLimitCost::forward`] failures.
    pub fn forward_state(
        &self,
        velocity: &Tensor,
        state: &curobo_kinematics::KinematicsState,
    ) -> Result<ToolVelocityLimitOutput, CostError> {
        self.forward(velocity, state.tool_jacobians())
    }
}

impl CostTerm for ToolVelocityLimitCost {
    fn name(&self) -> &'static str {
        "tool_velocity_limit"
    }

    fn weight(&self) -> &[f32] {
        &self.cfg.base.weight
    }
}

struct SpeedMetric {
    cost: f32,
    violation: f32,
    gradient: [f32; 3],
}

fn speed_metric(
    velocity: [f32; 3],
    projector: Matrix3,
    axis_scale: [f32; 3],
    maximum: f32,
    weight: f32,
) -> SpeedMetric {
    let projected = mat_vec(projector, velocity);
    let scaled = scale3(axis_scale, projected);
    let speed = norm_squared(scaled).sqrt();
    let violation = speed - maximum;
    if violation <= 0.0 {
        return SpeedMetric {
            cost: 0.0,
            violation: 0.0,
            gradient: [0.0; 3],
        };
    }
    let scaled_gradient = scale3(axis_scale, scale3(axis_scale, projected));
    let surrogate = mat_t_vec(projector, scaled_gradient);
    let scale = weight * violation / speed;
    SpeedMetric {
        cost: 0.5 * weight * violation * violation,
        violation,
        gradient: [
            scale * surrogate[0],
            scale * surrogate[1],
            scale * surrogate[2],
        ],
    }
}
