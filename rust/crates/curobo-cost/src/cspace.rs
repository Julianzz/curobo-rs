// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Joint-space costs: position bounds, state bounds, and goal distance.
//!
//! Each term mirrors one Warp kernel of `curobo/_src/cost/`:
//! `wp_cspace_position.py`, `wp_cspace_state.py`, and `wp_torch_cspace_dist.py`.
//! Values are reported per state (`[batch, horizon]`) by summing the kernel's
//! per-joint output, and every derivative is reported per joint.

use curobo_types::Tensor;

use crate::base::{BaseCostCfg, CostGradient, CostOutput, CostTerm, validate_nonnegative};
use crate::bound_cost::{accumulate_bound, accumulate_energy, accumulate_squared, shrink};
use crate::error::CostError;
use crate::joint_limits::JointLimits;
use crate::tensor_util::{check_indices, check_shape, from_vec, require_finite};

/// Which joint-space terms a [`CSpaceCostCfg`] evaluates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CSpaceCostType {
    /// Position and effort bounds plus the target attraction.
    Position,
    /// Position, velocity, acceleration, jerk, and effort terms plus the target,
    /// smoothness, effort, and energy regularizations.
    State,
}

impl CSpaceCostType {
    /// Parse the Python enum name (`POSITION` or `STATE`).
    ///
    /// # Errors
    ///
    /// Returns [`CostError::UnknownCostType`] for any other name.
    pub fn parse(name: &str) -> Result<Self, CostError> {
        match name {
            "POSITION" => Ok(Self::Position),
            "STATE" => Ok(Self::State),
            other => Err(CostError::UnknownCostType {
                name: other.to_owned(),
            }),
        }
    }

    /// Canonical spelling used by the Python configuration.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Position => "POSITION",
            Self::State => "STATE",
        }
    }

    /// Number of weight and activation entries the type needs.
    pub fn components(self) -> usize {
        match self {
            Self::Position => 2,
            Self::State => 5,
        }
    }
}

/// Configuration of a c-space bound cost.
#[derive(Clone, Debug, PartialEq)]
pub struct CSpaceCostCfg {
    /// Weight vector and output flags.
    pub base: BaseCostCfg,
    /// Which terms to evaluate.
    pub cost_type: CSpaceCostType,
    /// Joint limits every bound is derived from.
    pub joint_limits: JointLimits,
    /// Activation distance per component, as a fraction of the bound range.
    pub activation_distance: Vec<f32>,
    /// Smoothness weights: `[velocity, acceleration]` for position, five entries
    /// `[velocity, acceleration, jerk, torque, energy]` for state.
    pub squared_l2_regularization_weight: Vec<f32>,
    /// Weight of the target-attraction term.
    pub cspace_target_weight: f32,
    /// Multiplier on the target weight for non-terminal states.
    pub cspace_non_terminal_weight_factor: f32,
    /// Per-joint weight of the target-attraction term.
    pub cspace_target_dof_weight: Vec<f32>,
    /// Scale the bound weights by `dt` powers before evaluating them.
    pub retime_weights: bool,
    /// Scale the smoothness weights by `dt` powers before evaluating them.
    pub retime_regularization_weights: bool,
    /// Evaluate effort bounds and the effort/energy regularizations.
    pub compute_effort: bool,
}

impl CSpaceCostCfg {
    /// Build a configuration with the Python defaults for the optional fields.
    ///
    /// The defaults are the ones `CSpaceCostCfg.__post_init__` installs: zero
    /// smoothness and target weights, unit per-joint target weights, no retiming,
    /// and effort terms enabled.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::WeightLength`], [`CostError::ParameterLength`], or
    /// [`CostError::InvalidWeight`] when the vectors do not match the cost type.
    pub fn new(
        cost_type: CSpaceCostType,
        weight: &[f32],
        activation_distance: &[f32],
        joint_limits: JointLimits,
    ) -> Result<Self, CostError> {
        let components = cost_type.components();
        if weight.len() != components {
            return Err(CostError::WeightLength {
                cost: "cspace",
                expected: components,
                found: weight.len(),
            });
        }
        if activation_distance.len() != components {
            return Err(CostError::ParameterLength {
                cost: "cspace",
                what: "activation_distance",
                expected: components,
                found: activation_distance.len(),
            });
        }
        let dof = joint_limits.dof();
        let cfg = Self {
            base: BaseCostCfg::new("cspace", weight)?,
            cost_type,
            joint_limits,
            activation_distance: activation_distance.to_vec(),
            squared_l2_regularization_weight: vec![0.0; components],
            cspace_target_weight: 0.0,
            cspace_non_terminal_weight_factor: 1.0,
            cspace_target_dof_weight: vec![1.0; dof],
            retime_weights: false,
            retime_regularization_weights: false,
            compute_effort: true,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Set the smoothness weights.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::ParameterLength`] for the wrong entry count.
    pub fn with_squared_l2_regularization_weight(
        mut self,
        weight: &[f32],
    ) -> Result<Self, CostError> {
        self.squared_l2_regularization_weight = weight.to_vec();
        self.validate()?;
        Ok(self)
    }

    /// Set the target-attraction weight.
    pub fn with_cspace_target_weight(mut self, weight: f32) -> Self {
        self.cspace_target_weight = weight;
        self
    }

    /// Set the non-terminal multiplier on the target-attraction weight.
    pub fn with_cspace_non_terminal_weight_factor(mut self, factor: f32) -> Self {
        self.cspace_non_terminal_weight_factor = factor;
        self
    }

    /// Set the per-joint target-attraction weights.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::ParameterLength`] for the wrong entry count.
    pub fn with_cspace_target_dof_weight(mut self, weight: &[f32]) -> Result<Self, CostError> {
        self.cspace_target_dof_weight = weight.to_vec();
        self.validate()?;
        Ok(self)
    }

    /// Set both retiming flags.
    pub fn with_retime(mut self, weights: bool, regularization_weights: bool) -> Self {
        self.retime_weights = weights;
        self.retime_regularization_weights = regularization_weights;
        self
    }

    /// Disable or enable effort bounds and regularizations.
    pub fn with_compute_effort(mut self, value: bool) -> Self {
        self.compute_effort = value;
        self
    }

    /// Validate every vector against the cost type and joint count.
    ///
    /// # Errors
    ///
    /// Returns the shape, length, and nonnegative-parameter failures of the
    /// fields it checks.
    pub fn validate(&self) -> Result<(), CostError> {
        let components = self.cost_type.components();
        validate_nonnegative("cspace weight", &self.base.weight)?;
        if self.base.weight.len() != components {
            return Err(CostError::WeightLength {
                cost: "cspace",
                expected: components,
                found: self.base.weight.len(),
            });
        }
        if self.activation_distance.len() != components {
            return Err(CostError::ParameterLength {
                cost: "cspace",
                what: "activation_distance",
                expected: components,
                found: self.activation_distance.len(),
            });
        }
        validate_nonnegative("cspace activation_distance", &self.activation_distance)?;
        if self.squared_l2_regularization_weight.len() != components {
            return Err(CostError::ParameterLength {
                cost: "cspace",
                what: "squared_l2_regularization_weight",
                expected: components,
                found: self.squared_l2_regularization_weight.len(),
            });
        }
        validate_nonnegative(
            "cspace squared_l2_regularization_weight",
            &self.squared_l2_regularization_weight,
        )?;
        self.validate_target()?;
        let dof = self.joint_limits.dof();
        if self.cspace_target_dof_weight.len() != dof {
            return Err(CostError::ParameterLength {
                cost: "cspace",
                what: "cspace_target_dof_weight",
                expected: dof,
                found: self.cspace_target_dof_weight.len(),
            });
        }
        validate_nonnegative(
            "cspace cspace_target_dof_weight",
            &self.cspace_target_dof_weight,
        )
    }

    fn validate_target(&self) -> Result<(), CostError> {
        if !self.cspace_target_weight.is_finite() || self.cspace_target_weight < 0.0 {
            return Err(CostError::NegativeParameter {
                what: "cspace target weight",
                value: self.cspace_target_weight,
            });
        }
        if !self.cspace_non_terminal_weight_factor.is_finite()
            || self.cspace_non_terminal_weight_factor < 0.0
        {
            return Err(CostError::NegativeParameter {
                what: "cspace non-terminal weight factor",
                value: self.cspace_non_terminal_weight_factor,
            });
        }
        Ok(())
    }
}

/// Inputs of [`PositionCSpaceCost::forward`].
pub struct PositionCSpaceInputs<'a> {
    /// Joint position, `[batch, horizon, dof]`.
    pub position: &'a Tensor,
    /// Joint torque, `[batch, horizon, dof]`; zero when absent.
    pub joint_torque: Option<&'a Tensor>,
    /// Target joint rows, `[rows, dof]`; a zero row when absent.
    pub target_position: Option<&'a Tensor>,
    /// Target row per batch entry; zero when absent.
    pub idxs_target: Option<&'a [usize]>,
    /// Previous joint position rows, `[rows, dof]`; zero when absent.
    pub current_position: Option<&'a Tensor>,
    /// Previous joint velocity rows, `[rows, dof]`; zero when absent.
    pub current_velocity: Option<&'a Tensor>,
    /// Current-state row per batch entry; zero when absent.
    pub idxs_current: Option<&'a [usize]>,
    /// Time step per current-state row; zero when absent.
    pub state_dt: Option<&'a [f32]>,
}

impl<'a> PositionCSpaceInputs<'a> {
    /// Build inputs for one position tensor.
    pub fn new(position: &'a Tensor) -> Self {
        Self {
            position,
            joint_torque: None,
            target_position: None,
            idxs_target: None,
            current_position: None,
            current_velocity: None,
            idxs_current: None,
            state_dt: None,
        }
    }

    /// Attach the joint torque.
    pub fn with_joint_torque(mut self, torque: &'a Tensor) -> Self {
        self.joint_torque = Some(torque);
        self
    }

    /// Attach the target rows and their per-batch selection.
    pub fn with_target(mut self, target: &'a Tensor, idxs: &'a [usize]) -> Self {
        self.target_position = Some(target);
        self.idxs_target = Some(idxs);
        self
    }

    /// Attach the previous state rows, their velocities, and the time steps.
    pub fn with_current(
        mut self,
        position: &'a Tensor,
        velocity: &'a Tensor,
        idxs: &'a [usize],
        state_dt: &'a [f32],
    ) -> Self {
        self.current_position = Some(position);
        self.current_velocity = Some(velocity);
        self.idxs_current = Some(idxs);
        self.state_dt = Some(state_dt);
        self
    }
}

/// Reusable default arguments of one position c-space evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct PositionCSpaceWorkspace {
    zero_torque: Tensor,
    zero_target: Tensor,
    zero_current: Tensor,
    zero_indices: Vec<usize>,
    zero_dt: Vec<f32>,
}

impl PositionCSpaceWorkspace {
    /// Allocate the default inputs for `[batch, horizon, dof]` positions.
    pub fn new(batch: usize, horizon: usize, dof: usize) -> Result<Self, CostError> {
        Ok(Self {
            zero_torque: Tensor::zeros(&[batch, horizon, dof])?,
            zero_target: Tensor::zeros(&[1, dof])?,
            zero_current: Tensor::zeros(&[1, dof])?,
            zero_indices: vec![0; batch],
            zero_dt: vec![0.0; 1],
        })
    }

    /// Resize the reusable defaults, keeping their allocated capacity.
    pub fn resize(&mut self, batch: usize, horizon: usize, dof: usize) -> Result<(), CostError> {
        self.zero_torque.resize(&[batch, horizon, dof], 0.0)?;
        self.zero_target.resize(&[1, dof], 0.0)?;
        self.zero_current.resize(&[1, dof], 0.0)?;
        if self.zero_indices.len() != batch {
            self.zero_indices.resize(batch, 0);
        }
        Ok(())
    }
}

/// Position and effort bound cost with target attraction.
#[derive(Clone, Debug, PartialEq)]
pub struct PositionCSpaceCost {
    cfg: CSpaceCostCfg,
}

impl PositionCSpaceCost {
    /// Build the cost.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Invalid`] when `cfg.cost_type` is not
    /// [`CSpaceCostType::Position`].
    pub fn new(cfg: CSpaceCostCfg) -> Result<Self, CostError> {
        if cfg.cost_type != CSpaceCostType::Position {
            return Err(CostError::Invalid {
                what: "position c-space cost",
                detail: format!("requires POSITION, got {}", cfg.cost_type.as_str()),
            });
        }
        cfg.validate()?;
        Ok(Self { cfg })
    }

    /// Configuration this cost evaluates.
    pub fn cfg(&self) -> &CSpaceCostCfg {
        &self.cfg
    }

    /// Evaluate the cost and its derivatives.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Shape`] for a malformed input, [`CostError::NonFinite`]
    /// for a non-finite input, and [`CostError::Invalid`] for an out-of-range
    /// index.
    pub fn forward(&self, inputs: &PositionCSpaceInputs<'_>) -> Result<CostOutput, CostError> {
        let shape = inputs.position.shape();
        let workspace = PositionCSpaceWorkspace::new(
            shape.first().copied().unwrap_or(1),
            shape.get(1).copied().unwrap_or(1),
            shape.last().copied().unwrap_or(1),
        )?;
        let mut output = CostOutput::zeros_position(&[shape[0], shape[1], shape[2]])?;
        self.forward_into(&mut output, inputs, &workspace)?;
        Ok(output)
    }

    /// Evaluate into a preallocated output using reusable default arguments.
    pub fn forward_into(
        &self,
        output: &mut CostOutput,
        inputs: &PositionCSpaceInputs<'_>,
        workspace: &PositionCSpaceWorkspace,
    ) -> Result<(), CostError> {
        let cfg = &self.cfg;
        let shape = inputs.position.shape();
        if shape.len() != 3 {
            return Err(CostError::Shape {
                what: "cspace position",
                expected: vec![1, 1, cfg.joint_limits.dof()],
                found: shape.to_vec(),
            });
        }
        let [batch, horizon, dof] = [shape[0], shape[1], shape[2]];
        if dof != cfg.joint_limits.dof() {
            return Err(CostError::Shape {
                what: "cspace position",
                expected: vec![batch, horizon, cfg.joint_limits.dof()],
                found: shape.to_vec(),
            });
        }
        check_shape("cspace position", inputs.position, &[batch, horizon, dof])?;
        require_finite("cspace position", inputs.position)?;

        let torque = inputs.joint_torque.unwrap_or(&workspace.zero_torque);
        check_shape("cspace joint_torque", torque, shape)?;
        require_finite("cspace joint_torque", torque)?;

        let target = inputs.target_position.unwrap_or(&workspace.zero_target);
        if target.shape().len() != 2 || target.shape()[1] != dof {
            return Err(CostError::Shape {
                what: "cspace target_position",
                expected: vec![1, dof],
                found: target.shape().to_vec(),
            });
        }
        require_finite("cspace target_position", target)?;
        let target_rows = target.shape()[0];
        let idxs_target = inputs.idxs_target.unwrap_or(&workspace.zero_indices);
        check_indices("cspace idxs_target", idxs_target, batch, target_rows)?;

        let current = inputs.current_position.unwrap_or(&workspace.zero_current);
        let current_velocity = inputs.current_velocity.unwrap_or(&workspace.zero_current);
        check_shape(
            "cspace current_position",
            current,
            &[current.shape()[0], dof],
        )?;
        check_shape(
            "cspace current_velocity",
            current_velocity,
            &[current.shape()[0], dof],
        )?;
        require_finite("cspace current_position", current)?;
        require_finite("cspace current_velocity", current_velocity)?;
        let current_rows = current.shape()[0];
        let idxs_current = inputs.idxs_current.unwrap_or(&workspace.zero_indices);
        check_indices("cspace idxs_current", idxs_current, batch, current_rows)?;
        let state_dt = inputs.state_dt.unwrap_or(&workspace.zero_dt);
        if state_dt.len() < current_rows {
            return Err(CostError::Shape {
                what: "cspace state_dt",
                expected: vec![current_rows],
                found: vec![state_dt.len()],
            });
        }
        if state_dt.iter().any(|value| !value.is_finite()) {
            return Err(CostError::NonFinite {
                what: "cspace state_dt",
            });
        }
        if output.value.shape() != [batch, horizon]
            || output
                .gradient
                .position
                .as_ref()
                .is_none_or(|value| value.shape() != shape)
            || output
                .gradient
                .torque
                .as_ref()
                .is_none_or(|value| value.shape() != shape)
        {
            return Err(CostError::Shape {
                what: "cspace output",
                expected: shape.to_vec(),
                found: output.value.shape().to_vec(),
            });
        }
        let value = output.value.data_mut();
        let grad_position = output
            .gradient
            .position
            .as_mut()
            .expect("the output shape check installed a position gradient")
            .data_mut();
        let grad_torque = output
            .gradient
            .torque
            .as_mut()
            .expect("the output shape check installed a torque gradient")
            .data_mut();
        value.fill(0.0);
        grad_position.fill(0.0);
        grad_torque.fill(0.0);

        let position = inputs.position.data();
        let torque_data = torque.data();
        let target_data = target.data();
        let current_data = current.data();
        let velocity_data = current_velocity.data();
        let limits = &cfg.joint_limits;
        let weight = &cfg.base.weight;
        let activation = &cfg.activation_distance;
        let smoothness = &cfg.squared_l2_regularization_weight;

        for b in 0..batch {
            let current_row = idxs_current[b];
            let dt = state_dt[current_row];
            for h in 0..horizon {
                for d in 0..dof {
                    let index = (b * horizon + h) * dof + d;
                    let mut cost = 0.0f32;
                    let mut gradient = 0.0f32;
                    let mut gradient_torque = 0.0f32;

                    let (mut lower, mut upper) = shrink(
                        limits.position.lower()[d],
                        limits.position.upper()[d],
                        activation[0],
                    );
                    let current_position = current_data[current_row * dof + d];
                    if dt > 0.0 {
                        lower = lower.max(current_position + limits.velocity.lower()[d] * dt);
                        upper = upper.min(current_position + limits.velocity.upper()[d] * dt);
                    }
                    accumulate_bound(
                        position[index],
                        lower,
                        upper,
                        weight[0],
                        &mut cost,
                        &mut gradient,
                    );

                    if cfg.compute_effort && weight[1] > 0.0 {
                        let (tau_lower, tau_upper) = shrink(
                            limits.effort.lower()[d],
                            limits.effort.upper()[d],
                            activation[1],
                        );
                        accumulate_bound(
                            torque_data[index],
                            tau_lower,
                            tau_upper,
                            weight[1],
                            &mut cost,
                            &mut gradient_torque,
                        );
                    }

                    if cfg.cspace_target_weight > 0.0 {
                        let target_weight =
                            cfg.cspace_target_weight * cfg.cspace_target_dof_weight[d];
                        if target_weight > 0.0 {
                            let target_value = target_data[idxs_target[b] * dof + d];
                            let error = position[index] - target_value;
                            cost += target_weight * error * error;
                            gradient += 2.0 * target_weight * error;
                        }
                    }

                    if dt > 0.0 {
                        let mut velocity_weight = smoothness[0];
                        let mut acceleration_weight = smoothness[1];
                        if velocity_weight > 0.0 || acceleration_weight > 0.0 {
                            let dt_squared = dt * dt;
                            velocity_weight *= dt;
                            acceleration_weight *= dt_squared;
                            let implied_velocity = (position[index] - current_position) / dt;
                            if velocity_weight > 0.0 {
                                cost += 0.5 * velocity_weight * implied_velocity * implied_velocity;
                                gradient += velocity_weight * implied_velocity / dt;
                            }
                            if acceleration_weight > 0.0 {
                                let current_velocity = velocity_data[current_row * dof + d];
                                let implied_acceleration =
                                    (implied_velocity - current_velocity) / dt;
                                cost += 0.5
                                    * acceleration_weight
                                    * implied_acceleration
                                    * implied_acceleration;
                                gradient += acceleration_weight * implied_acceleration / dt_squared;
                            }
                        }
                    }

                    value[b * horizon + h] += cost;
                    grad_position[index] = gradient;
                    grad_torque[index] = gradient_torque;
                }
            }
        }

        Ok(())
    }
}

impl CostTerm for PositionCSpaceCost {
    fn name(&self) -> &'static str {
        "cspace"
    }

    fn weight(&self) -> &[f32] {
        &self.cfg.base.weight
    }

    fn activation_distance(&self) -> &[f32] {
        &self.cfg.activation_distance
    }
}

/// Inputs of [`StateCSpaceCost::forward`].
pub struct StateCSpaceInputs<'a> {
    /// Joint position, `[batch, horizon, dof]`.
    pub position: &'a Tensor,
    /// Joint velocity, `[batch, horizon, dof]`.
    pub velocity: &'a Tensor,
    /// Joint acceleration, `[batch, horizon, dof]`.
    pub acceleration: &'a Tensor,
    /// Joint jerk, `[batch, horizon, dof]`.
    pub jerk: &'a Tensor,
    /// Joint torque, `[batch, horizon, dof]`; zero when absent.
    pub joint_torque: Option<&'a Tensor>,
    /// Time step per batch row, `[batch]`.
    pub state_dt: &'a [f32],
    /// Target joint rows, `[rows, dof]`; a zero row when absent.
    pub target_position: Option<&'a Tensor>,
    /// Target row per batch entry; zero when absent.
    pub idxs_target: Option<&'a [usize]>,
}

impl<'a> StateCSpaceInputs<'a> {
    /// Build inputs from the four joint-space derivative tensors and the time step.
    pub fn new(
        position: &'a Tensor,
        velocity: &'a Tensor,
        acceleration: &'a Tensor,
        jerk: &'a Tensor,
        state_dt: &'a [f32],
    ) -> Self {
        Self {
            position,
            velocity,
            acceleration,
            jerk,
            joint_torque: None,
            state_dt,
            target_position: None,
            idxs_target: None,
        }
    }

    /// Attach the joint torque.
    pub fn with_joint_torque(mut self, torque: &'a Tensor) -> Self {
        self.joint_torque = Some(torque);
        self
    }

    /// Attach the target rows and their per-batch selection.
    pub fn with_target(mut self, target: &'a Tensor, idxs: &'a [usize]) -> Self {
        self.target_position = Some(target);
        self.idxs_target = Some(idxs);
        self
    }
}

/// Position, velocity, acceleration, jerk, and effort bound cost.
#[derive(Clone, Debug, PartialEq)]
pub struct StateCSpaceCost {
    cfg: CSpaceCostCfg,
}

impl StateCSpaceCost {
    /// Build the cost.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Invalid`] when `cfg.cost_type` is not
    /// [`CSpaceCostType::State`].
    pub fn new(cfg: CSpaceCostCfg) -> Result<Self, CostError> {
        if cfg.cost_type != CSpaceCostType::State {
            return Err(CostError::Invalid {
                what: "state c-space cost",
                detail: format!("requires STATE, got {}", cfg.cost_type.as_str()),
            });
        }
        cfg.validate()?;
        Ok(Self { cfg })
    }

    /// Configuration this cost evaluates.
    pub fn cfg(&self) -> &CSpaceCostCfg {
        &self.cfg
    }

    /// Evaluate the cost and its derivatives.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Shape`], [`CostError::NonFinite`], or
    /// [`CostError::Invalid`] for a malformed, non-finite, or out-of-range input.
    pub fn forward(&self, inputs: &StateCSpaceInputs<'_>) -> Result<CostOutput, CostError> {
        let shape = inputs.position.shape();
        let (batch, horizon) = (shape[0], shape[1]);
        let dof = self.cfg.joint_limits.dof();
        let workspace = StateCSpaceWorkspace::new(batch, horizon, dof)?;
        let mut output = CostOutput::new(
            Tensor::zeros(&[batch, horizon])?,
            CostGradient {
                position: Some(Tensor::zeros(&[batch, horizon, dof])?),
                velocity: Some(Tensor::zeros(&[batch, horizon, dof])?),
                acceleration: Some(Tensor::zeros(&[batch, horizon, dof])?),
                jerk: Some(Tensor::zeros(&[batch, horizon, dof])?),
                torque: Some(Tensor::zeros(&[batch, horizon, dof])?),
                ..CostGradient::default()
            },
        );
        self.forward_into(&mut output, inputs, &workspace)?;
        Ok(output)
    }

    /// Evaluate into a preallocated output with reusable default arguments.
    ///
    /// The output must hold a `[batch, horizon]` value and five
    /// `[batch, horizon, dof]` gradients (position, velocity, acceleration,
    /// jerk, torque). Nothing is allocated when the shapes match.
    ///
    /// # Errors
    ///
    /// Returns the [`StateCSpaceCost::forward`] input failures plus
    /// [`CostError::Shape`] for an output or workspace that does not describe
    /// this grid.
    pub fn forward_into(
        &self,
        output: &mut CostOutput,
        inputs: &StateCSpaceInputs<'_>,
        workspace: &StateCSpaceWorkspace,
    ) -> Result<(), CostError> {
        let cfg = &self.cfg;
        let shape = inputs.position.shape();
        let dof = cfg.joint_limits.dof();
        if shape.len() != 3 || shape[2] != dof {
            return Err(CostError::Shape {
                what: "cspace position",
                expected: vec![1, 1, dof],
                found: shape.to_vec(),
            });
        }
        let (batch, horizon) = (shape[0], shape[1]);
        for (what, tensor) in [
            ("cspace position", inputs.position),
            ("cspace velocity", inputs.velocity),
            ("cspace acceleration", inputs.acceleration),
            ("cspace jerk", inputs.jerk),
        ] {
            check_shape(what, tensor, shape)?;
            require_finite(what, tensor)?;
        }
        let zero_torque = &workspace.zero_torque;
        let torque = inputs.joint_torque.unwrap_or(zero_torque);
        check_shape("cspace joint_torque", torque, shape)?;
        require_finite("cspace joint_torque", torque)?;

        if inputs.state_dt.len() != batch {
            return Err(CostError::Shape {
                what: "cspace state_dt",
                expected: vec![batch],
                found: vec![inputs.state_dt.len()],
            });
        }
        if inputs.state_dt.iter().any(|value| !value.is_finite()) {
            return Err(CostError::NonFinite {
                what: "cspace state_dt",
            });
        }

        let zero_target = &workspace.zero_target;
        let target = inputs.target_position.unwrap_or(zero_target);
        if target.shape().len() != 2 || target.shape()[1] != dof {
            return Err(CostError::Shape {
                what: "cspace target_position",
                expected: vec![1, dof],
                found: target.shape().to_vec(),
            });
        }
        require_finite("cspace target_position", target)?;
        let zero_indices = &workspace.zero_indices;
        let idxs_target = inputs.idxs_target.unwrap_or(zero_indices);
        check_indices("cspace idxs_target", idxs_target, batch, target.shape()[0])?;

        let gradient_shape = [batch, horizon, dof];
        if output.value.shape() != [batch, horizon]
            || [
                &output.gradient.position,
                &output.gradient.velocity,
                &output.gradient.acceleration,
                &output.gradient.jerk,
                &output.gradient.torque,
            ]
            .into_iter()
            .any(|gradient| {
                gradient
                    .as_ref()
                    .is_none_or(|value| value.shape() != gradient_shape)
            })
        {
            return Err(CostError::Shape {
                what: "cspace output",
                expected: gradient_shape.to_vec(),
                found: output.value.shape().to_vec(),
            });
        }
        let value = output.value.data_mut();
        value.fill(0.0);
        let gradient_position = output
            .gradient
            .position
            .as_mut()
            .expect("the output shape check installed a position gradient")
            .data_mut();
        let gradient_velocity = output
            .gradient
            .velocity
            .as_mut()
            .expect("the output shape check installed a velocity gradient")
            .data_mut();
        let gradient_acceleration = output
            .gradient
            .acceleration
            .as_mut()
            .expect("the output shape check installed an acceleration gradient")
            .data_mut();
        let gradient_jerk = output
            .gradient
            .jerk
            .as_mut()
            .expect("the output shape check installed a jerk gradient")
            .data_mut();
        let gradient_torque = output
            .gradient
            .torque
            .as_mut()
            .expect("the output shape check installed a torque gradient")
            .data_mut();
        gradient_position.fill(0.0);
        gradient_velocity.fill(0.0);
        gradient_acceleration.fill(0.0);
        gradient_jerk.fill(0.0);
        gradient_torque.fill(0.0);

        let limits = &cfg.joint_limits;
        let activation = &cfg.activation_distance;

        for b in 0..batch {
            let dt = inputs.state_dt[b];
            let mut bounds = [
                cfg.base.weight[0],
                cfg.base.weight[1],
                cfg.base.weight[2],
                cfg.base.weight[3],
                cfg.base.weight[4],
            ];
            let mut smoothness = [
                cfg.squared_l2_regularization_weight[0],
                cfg.squared_l2_regularization_weight[1],
                cfg.squared_l2_regularization_weight[2],
                cfg.squared_l2_regularization_weight[3],
                cfg.squared_l2_regularization_weight[4],
            ];
            let dt_squared = dt * dt;
            let dt_cubed = dt_squared * dt;
            if cfg.retime_weights {
                bounds[1] *= dt;
                bounds[2] *= dt_squared;
                bounds[3] *= dt_cubed;
            }
            if cfg.retime_regularization_weights {
                smoothness[0] *= dt;
                smoothness[1] *= dt_squared;
                smoothness[2] *= dt_cubed;
                smoothness[4] *= dt;
            }

            for h in 0..horizon {
                let mut target_weight = cfg.cspace_target_weight;
                if target_weight > 0.0 && h < horizon - 1 {
                    target_weight *= cfg.cspace_non_terminal_weight_factor;
                }
                for d in 0..dof {
                    let index = (b * horizon + h) * dof + d;
                    let mut cost = 0.0f32;
                    let mut gp = 0.0f32;
                    let mut gv = 0.0f32;
                    let mut ga = 0.0f32;
                    let mut gj = 0.0f32;
                    let mut gtau = 0.0f32;

                    let (lower, upper) = shrink(
                        limits.position.lower()[d],
                        limits.position.upper()[d],
                        activation[0],
                    );
                    accumulate_bound(
                        inputs.position.data()[index],
                        lower,
                        upper,
                        bounds[0],
                        &mut cost,
                        &mut gp,
                    );
                    let (lower, upper) = shrink(
                        limits.velocity.lower()[d],
                        limits.velocity.upper()[d],
                        activation[1],
                    );
                    accumulate_bound(
                        inputs.velocity.data()[index],
                        lower,
                        upper,
                        bounds[1],
                        &mut cost,
                        &mut gv,
                    );
                    let (lower, upper) = shrink(
                        limits.acceleration.lower()[d],
                        limits.acceleration.upper()[d],
                        activation[2],
                    );
                    accumulate_bound(
                        inputs.acceleration.data()[index],
                        lower,
                        upper,
                        bounds[2],
                        &mut cost,
                        &mut ga,
                    );
                    let (lower, upper) = shrink(
                        limits.jerk.lower()[d],
                        limits.jerk.upper()[d],
                        activation[3],
                    );
                    accumulate_bound(
                        inputs.jerk.data()[index],
                        lower,
                        upper,
                        bounds[3],
                        &mut cost,
                        &mut gj,
                    );

                    if cfg.compute_effort && bounds[4] > 0.0 {
                        let (lower, upper) = shrink(
                            limits.effort.lower()[d],
                            limits.effort.upper()[d],
                            activation[4],
                        );
                        accumulate_bound(
                            torque.data()[index],
                            lower,
                            upper,
                            bounds[4],
                            &mut cost,
                            &mut gtau,
                        );
                    }

                    if target_weight > 0.0 {
                        let weight = target_weight * cfg.cspace_target_dof_weight[d];
                        if weight > 0.0 {
                            let error = inputs.position.data()[index]
                                - target.data()[idxs_target[b] * dof + d];
                            cost += weight * error * error;
                            gp += 2.0 * weight * error;
                        }
                    }

                    if smoothness[0] > 0.0 {
                        accumulate_squared(
                            inputs.velocity.data()[index],
                            smoothness[0],
                            &mut cost,
                            &mut gv,
                        );
                    }
                    if smoothness[1] > 0.0 {
                        accumulate_squared(
                            inputs.acceleration.data()[index],
                            smoothness[1],
                            &mut cost,
                            &mut ga,
                        );
                    }
                    if smoothness[2] > 0.0 {
                        accumulate_squared(
                            inputs.jerk.data()[index],
                            smoothness[2],
                            &mut cost,
                            &mut gj,
                        );
                    }
                    if cfg.compute_effort && smoothness[3] > 0.0 {
                        accumulate_squared(
                            torque.data()[index],
                            smoothness[3],
                            &mut cost,
                            &mut gtau,
                        );
                    }
                    if cfg.compute_effort && smoothness[4] > 0.0 {
                        accumulate_energy(
                            torque.data()[index],
                            inputs.velocity.data()[index],
                            dt,
                            smoothness[4],
                            &mut cost,
                            &mut gtau,
                            &mut gv,
                        );
                    }

                    value[b * horizon + h] += cost;
                    gradient_position[index] = gp;
                    gradient_velocity[index] = gv;
                    gradient_acceleration[index] = ga;
                    gradient_jerk[index] = gj;
                    gradient_torque[index] = gtau;
                }
            }
        }

        Ok(())
    }
}

/// Reusable default arguments of one state c-space evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct StateCSpaceWorkspace {
    zero_torque: Tensor,
    zero_target: Tensor,
    zero_indices: Vec<usize>,
}

impl StateCSpaceWorkspace {
    /// Allocate the default inputs for `[batch, horizon, dof]` states.
    ///
    /// # Errors
    ///
    /// Returns the tensor allocation failures.
    pub fn new(batch: usize, horizon: usize, dof: usize) -> Result<Self, CostError> {
        Ok(Self {
            zero_torque: Tensor::zeros(&[batch, horizon, dof])?,
            zero_target: Tensor::zeros(&[1, dof])?,
            zero_indices: vec![0; batch],
        })
    }

    /// Resize the reusable defaults, keeping their allocated capacity.
    ///
    /// # Errors
    ///
    /// Returns the tensor resize failures.
    pub fn resize(&mut self, batch: usize, horizon: usize, dof: usize) -> Result<(), CostError> {
        self.zero_torque.resize(&[batch, horizon, dof], 0.0)?;
        self.zero_target.resize(&[1, dof], 0.0)?;
        if self.zero_indices.len() != batch {
            self.zero_indices.resize(batch, 0);
        }
        Ok(())
    }
}

impl CostTerm for StateCSpaceCost {
    fn name(&self) -> &'static str {
        "cspace"
    }

    fn weight(&self) -> &[f32] {
        &self.cfg.base.weight
    }

    fn activation_distance(&self) -> &[f32] {
        &self.cfg.activation_distance
    }
}

/// Configuration of the squared-distance-to-goal cost.
#[derive(Clone, Debug, PartialEq)]
pub struct CSpaceDistCostCfg {
    /// Weight vector and output flags; one weight entry.
    pub base: BaseCostCfg,
    /// Number of joints.
    pub dof: usize,
    /// Per-joint weight of the terminal state.
    pub terminal_dof_weight: Vec<f32>,
    /// Per-joint weight of every non-terminal state.
    pub non_terminal_dof_weight: Vec<f32>,
}

impl CSpaceDistCostCfg {
    /// Build the configuration with unit per-joint weights.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::WeightLength`] unless the weight has one entry.
    pub fn new(weight: &[f32], dof: usize) -> Result<Self, CostError> {
        if weight.len() != 1 {
            return Err(CostError::WeightLength {
                cost: "cspace_dist",
                expected: 1,
                found: weight.len(),
            });
        }
        Ok(Self {
            base: BaseCostCfg::new("cspace_dist", weight)?,
            dof,
            terminal_dof_weight: vec![1.0; dof],
            non_terminal_dof_weight: vec![1.0; dof],
        })
    }

    /// Set the terminal per-joint weights.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::ParameterLength`] or [`CostError::NegativeParameter`].
    pub fn with_terminal_dof_weight(mut self, weight: &[f32]) -> Result<Self, CostError> {
        self.terminal_dof_weight = weight.to_vec();
        self.validate()?;
        Ok(self)
    }

    /// Set the non-terminal per-joint weights.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::ParameterLength`] or [`CostError::NegativeParameter`].
    pub fn with_non_terminal_dof_weight(mut self, weight: &[f32]) -> Result<Self, CostError> {
        self.non_terminal_dof_weight = weight.to_vec();
        self.validate()?;
        Ok(self)
    }

    /// Validate the weight vectors.
    ///
    /// # Errors
    ///
    /// Returns the length and nonnegative-parameter failures of the fields.
    pub fn validate(&self) -> Result<(), CostError> {
        for (what, weight) in [
            ("terminal_dof_weight", &self.terminal_dof_weight),
            ("non_terminal_dof_weight", &self.non_terminal_dof_weight),
        ] {
            if weight.len() != self.dof {
                return Err(CostError::ParameterLength {
                    cost: "cspace_dist",
                    what,
                    expected: self.dof,
                    found: weight.len(),
                });
            }
            validate_nonnegative("cspace_dist dof weight", weight)?;
        }
        Ok(())
    }
}

/// Squared weighted distance between the joint state and a goal row.
#[derive(Clone, Debug, PartialEq)]
pub struct CSpaceDistCost {
    cfg: CSpaceDistCostCfg,
}

impl CSpaceDistCost {
    /// Build the cost.
    ///
    /// # Errors
    ///
    /// Returns the [`CSpaceDistCostCfg::validate`] failures.
    pub fn new(cfg: CSpaceDistCostCfg) -> Result<Self, CostError> {
        cfg.base.validate("cspace_dist", 1)?;
        cfg.validate()?;
        Ok(Self { cfg })
    }

    /// Configuration this cost evaluates.
    pub fn cfg(&self) -> &CSpaceDistCostCfg {
        &self.cfg
    }

    /// Evaluate the cost and its position derivative.
    ///
    /// The terminal step uses `terminal_dof_weight`; every earlier step uses
    /// `non_terminal_dof_weight`, matching `forward_l2_warp`.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Shape`], [`CostError::NonFinite`], or
    /// [`CostError::Invalid`] for a malformed, non-finite, or out-of-range input.
    pub fn forward(
        &self,
        current_position: &Tensor,
        goal_position: &Tensor,
        idxs_goal: &[usize],
    ) -> Result<CostOutput, CostError> {
        let dof = self.cfg.dof;
        let shape = current_position.shape();
        if shape.len() != 3 || shape[2] != dof {
            return Err(CostError::Shape {
                what: "cspace_dist current_position",
                expected: vec![1, 1, dof],
                found: shape.to_vec(),
            });
        }
        if goal_position.shape().len() != 2 || goal_position.shape()[1] != dof {
            return Err(CostError::Shape {
                what: "cspace_dist goal_position",
                expected: vec![1, dof],
                found: goal_position.shape().to_vec(),
            });
        }
        require_finite("cspace_dist current_position", current_position)?;
        require_finite("cspace_dist goal_position", goal_position)?;
        let (batch, horizon) = (shape[0], shape[1]);
        check_indices(
            "cspace_dist idxs_goal",
            idxs_goal,
            batch,
            goal_position.shape()[0],
        )?;

        let weight = self.cfg.base.weight[0];
        let current = current_position.data();
        let goal = goal_position.data();
        let mut value = vec![0.0f32; batch * horizon];
        let mut gradient = vec![0.0f32; batch * horizon * dof];
        for b in 0..batch {
            for h in 0..horizon {
                let dof_weight = if h < horizon - 1 {
                    &self.cfg.non_terminal_dof_weight
                } else {
                    &self.cfg.terminal_dof_weight
                };
                for d in 0..dof {
                    let index = (b * horizon + h) * dof + d;
                    let w = weight * dof_weight[d];
                    if w == 0.0 {
                        continue;
                    }
                    let error = current[index] - goal[idxs_goal[b] * dof + d];
                    value[b * horizon + h] += w * error * error;
                    gradient[index] = 2.0 * w * error;
                }
            }
        }

        Ok(CostOutput::new(
            from_vec(&[batch, horizon], value)?,
            CostGradient {
                position: Some(from_vec(shape, gradient)?),
                ..CostGradient::default()
            },
        ))
    }

    /// Convert a squared cost into the reported distance.
    ///
    /// Mirrors `jit_squared_cost_to_l2`: entries whose weight is zero report
    /// zero instead of a NaN.
    pub fn distance(value: &Tensor, weight: f32) -> Tensor {
        let mut data = value.data().to_vec();
        for entry in data.iter_mut() {
            if weight == 0.0 || *entry <= 0.0 {
                *entry = 0.0;
            } else {
                *entry = (*entry / weight).sqrt();
            }
        }
        Tensor::new(value.shape(), data).expect("the distance keeps the cost shape")
    }
}

impl CostTerm for CSpaceDistCost {
    fn name(&self) -> &'static str {
        "cspace_dist"
    }

    fn weight(&self) -> &[f32] {
        &self.cfg.base.weight
    }
}
