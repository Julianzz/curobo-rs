// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Absolute multi-link tool-pose cost with terminal/path criteria and goal sets.
//!
//! Mirrors `cost_tool_pose.py`, `tool_pose_criteria.py`, and `wp_tool_pose.py`:
//! each link is measured against the nearest of its goal-set poses in a
//! quadratic position/rotation metric, and the last valid step uses the
//! terminal criteria while earlier steps use the path criteria.

use curobo_types::{GoalToolPose, Tensor, ToolPose};

use crate::base::{BaseCostCfg, CostGradient, CostOutput, CostTerm};
use crate::error::CostError;
use crate::pose_metric::{
    Matrix3, quadratic_metric, quadratic_position_metric, quadratic_rotation_metric, quat_mul,
    quat_to_matrix, quaternion_cotangent,
};
use crate::tensor_util::require_finite;

/// Coordinate frame in which pose residuals and their projectors are expressed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PoseErrorFrame {
    /// World-aligned residual `current - goal`.
    #[default]
    World,
    /// Residual expressed in the goal frame.
    Goal,
}

/// Per-link pose criteria: projectors, axis scales, tolerances, and error frame.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolPoseCriteria {
    /// Projector of the terminal position residual.
    pub terminal_position_projector: Matrix3,
    /// Projector of the terminal rotation residual.
    pub terminal_rotation_projector: Matrix3,
    /// Projector of the path position residual.
    pub path_position_projector: Matrix3,
    /// Projector of the path rotation residual.
    pub path_rotation_projector: Matrix3,
    /// Per-axis scale of the terminal position residual.
    pub terminal_position_axis_scale: [f32; 3],
    /// Per-axis scale of the terminal rotation residual.
    pub terminal_rotation_axis_scale: [f32; 3],
    /// Per-axis scale of the path position residual.
    pub path_position_axis_scale: [f32; 3],
    /// Per-axis scale of the path rotation residual.
    pub path_rotation_axis_scale: [f32; 3],
    /// Terminal `[position, rotation]` deadband in meters and radians.
    pub terminal_tolerance: [f32; 2],
    /// Path `[position, rotation]` deadband in meters and radians.
    pub path_tolerance: [f32; 2],
    /// Require the terminal sample to satisfy `terminal_tolerance`.
    pub enforce_terminal_tolerance: bool,
    /// Require every intermediate sample to satisfy `path_tolerance`.
    pub enforce_path_tolerance: bool,
    /// Frame of the residual and its projectors.
    pub error_frame: PoseErrorFrame,
}

impl Default for ToolPoseCriteria {
    fn default() -> Self {
        Self {
            terminal_position_projector: identity(),
            terminal_rotation_projector: identity(),
            // `tool_pose_criteria.py` defaults the path projectors to zero, so only the
            // terminal step tracks the pose unless a path projector is set explicitly.
            path_position_projector: zeros3(),
            path_rotation_projector: zeros3(),
            terminal_position_axis_scale: [1.0; 3],
            terminal_rotation_axis_scale: [1.0; 3],
            path_position_axis_scale: [1.0; 3],
            path_rotation_axis_scale: [1.0; 3],
            terminal_tolerance: [0.0; 2],
            path_tolerance: [0.0; 2],
            enforce_terminal_tolerance: false,
            enforce_path_tolerance: false,
            error_frame: PoseErrorFrame::World,
        }
    }
}

impl ToolPoseCriteria {
    /// Criteria that disable both residual components.
    pub fn disabled() -> Self {
        Self {
            terminal_position_projector: zeros3(),
            terminal_rotation_projector: zeros3(),
            path_position_projector: zeros3(),
            path_rotation_projector: zeros3(),
            ..Self::default()
        }
    }

    /// Criteria that track only the position with `projector` and `axis_scale`.
    pub fn track_position(projector: Matrix3, axis_scale: [f32; 3]) -> Self {
        Self {
            terminal_position_projector: projector,
            terminal_rotation_projector: zeros3(),
            path_position_projector: projector,
            path_rotation_projector: zeros3(),
            terminal_position_axis_scale: axis_scale,
            path_position_axis_scale: axis_scale,
            ..Self::default()
        }
    }

    /// Criteria that track only the orientation with `projector` and `axis_scale`.
    pub fn track_orientation(projector: Matrix3, axis_scale: [f32; 3]) -> Self {
        Self {
            terminal_position_projector: zeros3(),
            terminal_rotation_projector: projector,
            path_position_projector: zeros3(),
            path_rotation_projector: projector,
            terminal_rotation_axis_scale: axis_scale,
            path_rotation_axis_scale: axis_scale,
            ..Self::default()
        }
    }

    /// Set the residual frame.
    pub fn with_error_frame(mut self, frame: PoseErrorFrame) -> Self {
        self.error_frame = frame;
        self
    }

    /// Set the terminal and path deadbands.
    pub fn with_tolerance(mut self, terminal: [f32; 2], path: [f32; 2]) -> Self {
        self.terminal_tolerance = terminal;
        self.path_tolerance = path;
        self
    }

    /// Choose which deadbands the path-validity field enforces.
    pub fn with_tolerance_enforcement(mut self, terminal: bool, path: bool) -> Self {
        self.enforce_terminal_tolerance = terminal;
        self.enforce_path_tolerance = path;
        self
    }

    /// Validate the projectors, scales, and deadbands.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::NonFinite`] for a non-finite entry and
    /// [`CostError::Invalid`] for a negative deadband.
    pub fn validate(&self) -> Result<(), CostError> {
        for projector in [
            &self.terminal_position_projector,
            &self.terminal_rotation_projector,
            &self.path_position_projector,
            &self.path_rotation_projector,
        ] {
            if projector.iter().flatten().any(|value| !value.is_finite()) {
                return Err(CostError::NonFinite {
                    what: "tool pose projector",
                });
            }
        }
        for scale in [
            &self.terminal_position_axis_scale,
            &self.terminal_rotation_axis_scale,
            &self.path_position_axis_scale,
            &self.path_rotation_axis_scale,
        ] {
            if scale.iter().any(|value| !value.is_finite()) {
                return Err(CostError::NonFinite {
                    what: "tool pose axis scale",
                });
            }
        }
        for tolerance in [&self.terminal_tolerance, &self.path_tolerance] {
            if tolerance
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
            {
                return Err(CostError::Invalid {
                    what: "tool pose tolerance",
                    detail: "tolerances must be finite and nonnegative".to_owned(),
                });
            }
        }
        Ok(())
    }

    fn position_metric(&self, terminal: bool) -> Matrix3 {
        if terminal {
            quadratic_metric(
                self.terminal_position_projector,
                self.terminal_position_axis_scale,
            )
        } else {
            quadratic_metric(self.path_position_projector, self.path_position_axis_scale)
        }
    }

    fn rotation_metric(&self, terminal: bool) -> Matrix3 {
        if terminal {
            quadratic_metric(
                self.terminal_rotation_projector,
                self.terminal_rotation_axis_scale,
            )
        } else {
            quadratic_metric(self.path_rotation_projector, self.path_rotation_axis_scale)
        }
    }

    fn tolerance(&self, terminal: bool) -> [f32; 2] {
        if terminal {
            self.terminal_tolerance
        } else {
            self.path_tolerance
        }
    }

    fn enforces(&self, terminal: bool) -> bool {
        if terminal {
            self.enforce_terminal_tolerance
        } else {
            self.enforce_path_tolerance
        }
    }
}

/// Configuration of an absolute tool-pose cost.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolPoseCostCfg {
    /// Weight vector `[position, rotation]` and output flags.
    pub base: BaseCostCfg,
    /// Tool frames in link order.
    pub tool_frames: Vec<String>,
    /// Criteria in the same order as `tool_frames`.
    pub criteria: Vec<ToolPoseCriteria>,
}

impl ToolPoseCostCfg {
    /// Build the configuration.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::WeightLength`] for a weight other than two entries,
    /// [`CostError::Invalid`] for an empty or repeated frame list,
    /// [`CostError::Shape`] for a criteria count that does not match, and the
    /// [`ToolPoseCriteria::validate`] failures.
    pub fn new(
        weight: &[f32],
        tool_frames: Vec<String>,
        criteria: Vec<ToolPoseCriteria>,
    ) -> Result<Self, CostError> {
        if weight.len() != 2 {
            return Err(CostError::WeightLength {
                cost: "tool_pose",
                expected: 2,
                found: weight.len(),
            });
        }
        if tool_frames.is_empty() {
            return Err(CostError::Invalid {
                what: "tool_pose tool_frames",
                detail: "at least one tool frame is required".to_owned(),
            });
        }
        for (index, frame) in tool_frames.iter().enumerate() {
            if tool_frames[..index].contains(frame) {
                return Err(CostError::Invalid {
                    what: "tool_pose tool_frames",
                    detail: format!("frame `{frame}` appears twice"),
                });
            }
        }
        if criteria.len() != tool_frames.len() {
            return Err(CostError::Shape {
                what: "tool_pose criteria",
                expected: vec![tool_frames.len()],
                found: vec![criteria.len()],
            });
        }
        for criteria in &criteria {
            criteria.validate()?;
        }
        Ok(Self {
            base: BaseCostCfg::new("tool_pose", weight)?,
            tool_frames,
            criteria,
        })
    }

    /// Build a configuration with the default criteria.
    ///
    /// The default criteria track the terminal pose with identity metrics and disable
    /// the path projector, matching the `ToolPoseCriteria` defaults in Python.
    ///
    /// # Errors
    ///
    /// Returns the [`ToolPoseCostCfg::new`] failures.
    pub fn rigid(weight: &[f32], tool_frames: Vec<String>) -> Result<Self, CostError> {
        let criteria = vec![ToolPoseCriteria::default(); tool_frames.len()];
        Self::new(weight, tool_frames, criteria)
    }

    /// Replace the criteria of one frame.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::MissingToolFrame`] for a frame outside the
    /// configuration and the [`ToolPoseCriteria::validate`] failures.
    pub fn with_criteria(
        mut self,
        frame: &str,
        criteria: ToolPoseCriteria,
    ) -> Result<Self, CostError> {
        let index = self
            .tool_frames
            .iter()
            .position(|candidate| candidate == frame)
            .ok_or_else(|| CostError::MissingToolFrame {
                frame: frame.to_owned(),
            })?;
        criteria.validate()?;
        self.criteria[index] = criteria;
        Ok(self)
    }
}

/// Per-link diagnostics of one tool-pose evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolPoseOutput {
    /// Cost and derivatives.
    pub output: CostOutput,
    /// Per-link position distance after the deadband, `[batch, horizon, links]`.
    pub position_distance: Tensor,
    /// Per-link rotation distance after the deadband, `[batch, horizon, links]`.
    pub rotation_distance: Tensor,
    /// Selected goal-set index per link and state, flat `[batch * horizon * links]`.
    pub goalset_index: Vec<u32>,
}

impl ToolPoseOutput {
    /// Allocate a zero-filled tool-pose output for a fixed grid.
    pub fn zeros(batch: usize, horizon: usize, links: usize) -> Result<Self, CostError> {
        Ok(Self {
            output: CostOutput::new(
                Tensor::zeros(&[batch, horizon])?,
                CostGradient {
                    tool_position: Some(Tensor::zeros(&[batch, horizon, links, 3])?),
                    tool_quaternion: Some(Tensor::zeros(&[batch, horizon, links, 4])?),
                    ..CostGradient::default()
                },
            ),
            position_distance: Tensor::zeros(&[batch, horizon, links])?,
            rotation_distance: Tensor::zeros(&[batch, horizon, links])?,
            goalset_index: vec![0; batch * horizon * links],
        })
    }
}

struct ToolPoseParams {
    links: usize,
    batch: usize,
    horizon: usize,
    goal_horizon: usize,
    goalset: usize,
}

/// Absolute multi-link tool-pose cost.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolPoseCost {
    cfg: ToolPoseCostCfg,
}

impl ToolPoseCost {
    /// Build the cost.
    ///
    /// # Errors
    ///
    /// Returns the [`ToolPoseCostCfg::new`] failures.
    pub fn new(cfg: ToolPoseCostCfg) -> Result<Self, CostError> {
        cfg.base.validate("tool_pose", 2)?;
        if cfg.criteria.len() != cfg.tool_frames.len() {
            return Err(CostError::Shape {
                what: "tool_pose criteria",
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
    pub fn cfg(&self) -> &ToolPoseCostCfg {
        &self.cfg
    }

    fn resolve_valid_steps(
        &self,
        batch: usize,
        horizon: usize,
        valid_steps: Option<&[usize]>,
    ) -> Result<Vec<usize>, CostError> {
        match valid_steps {
            None => Ok(vec![horizon; batch]),
            Some(steps) => {
                if steps.len() != batch {
                    return Err(CostError::Shape {
                        what: "tool_pose valid_steps",
                        expected: vec![batch],
                        found: vec![steps.len()],
                    });
                }
                Ok(steps.to_vec())
            }
        }
    }

    /// Evaluate the cost against a goal set.
    ///
    /// `valid_steps[b]` is the number of meaningful horizon steps of batch row
    /// `b`; absent, every step is meaningful. `idxs_goal[b]` selects the goal
    /// batch row used by row `b`.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::MissingToolFrame`] when the poses and the
    /// configuration disagree on frame names, and the shape, finiteness, and
    /// index failures of the inputs.
    pub fn forward(
        &self,
        current: &ToolPose,
        goal: &GoalToolPose,
        idxs_goal: &[usize],
        valid_steps: Option<&[usize]>,
    ) -> Result<ToolPoseOutput, CostError> {
        let params = self.validate(current, goal, idxs_goal)?;
        let steps = self.resolve_valid_steps(params.batch, params.horizon, valid_steps)?;
        let mut output = ToolPoseOutput::zeros(params.batch, params.horizon, params.links)?;
        self.evaluate_into(&mut output, &params, current, goal, idxs_goal, &steps)?;
        Ok(output)
    }

    /// Evaluate into a preallocated output with caller-owned valid steps.
    ///
    /// `steps` must have one entry per batch row; no heap allocation happens
    /// when the output has the expected shapes.
    pub fn forward_into(
        &self,
        output: &mut ToolPoseOutput,
        current: &ToolPose,
        goal: &GoalToolPose,
        idxs_goal: &[usize],
        steps: &[usize],
    ) -> Result<(), CostError> {
        let params = self.validate(current, goal, idxs_goal)?;
        if steps.len() != params.batch {
            return Err(CostError::Shape {
                what: "tool_pose valid_steps",
                expected: vec![params.batch],
                found: vec![steps.len()],
            });
        }
        self.evaluate_into(output, &params, current, goal, idxs_goal, steps)
    }

    fn validate(
        &self,
        current: &ToolPose,
        goal: &GoalToolPose,
        idxs_goal: &[usize],
    ) -> Result<ToolPoseParams, CostError> {
        self.check_frames(current.tool_frames())?;
        self.check_frames(goal.tool_frames())?;
        let links = self.cfg.tool_frames.len();
        let shape = current.position().shape();
        if shape.len() != 4 || shape[2] != links || shape[3] != 3 {
            return Err(CostError::Shape {
                what: "tool_pose position",
                expected: vec![shape[0], shape[1], links, 3],
                found: shape.to_vec(),
            });
        }
        let (batch, horizon) = (shape[0], shape[1]);
        require_finite("tool_pose position", current.position())?;
        require_finite("tool_pose quaternion", current.quaternion())?;
        require_finite("tool_pose goal position", goal.position())?;
        require_finite("tool_pose goal quaternion", goal.quaternion())?;

        let goal_shape = goal.position().shape();
        if goal_shape.len() != 5 || goal_shape[2] != links || goal_shape[4] != 3 {
            return Err(CostError::Shape {
                what: "tool_pose goal position",
                expected: vec![goal_shape[0], goal_shape[1], links, goal_shape[3], 3],
                found: goal_shape.to_vec(),
            });
        }
        let (goal_batch, goal_horizon, goalset) = (goal_shape[0], goal_shape[1], goal_shape[3]);
        if goal_horizon != 1 && goal_horizon != horizon {
            return Err(CostError::Invalid {
                what: "tool_pose goal horizon",
                detail: format!("must be 1 or {horizon}, found {goal_horizon}"),
            });
        }
        if idxs_goal.len() != batch {
            return Err(CostError::Shape {
                what: "tool_pose idxs_goal",
                expected: vec![batch],
                found: vec![idxs_goal.len()],
            });
        }
        if let Some(index) = idxs_goal.iter().find(|index| **index >= goal_batch) {
            return Err(CostError::Invalid {
                what: "tool_pose idxs_goal",
                detail: format!("index {index} is outside {goal_batch} goal rows"),
            });
        }
        Ok(ToolPoseParams {
            links,
            batch,
            horizon,
            goal_horizon,
            goalset,
        })
    }

    fn evaluate_into(
        &self,
        output: &mut ToolPoseOutput,
        params: &ToolPoseParams,
        current: &ToolPose,
        goal: &GoalToolPose,
        idxs_goal: &[usize],
        steps: &[usize],
    ) -> Result<(), CostError> {
        let ToolPoseParams {
            links,
            batch,
            horizon,
            goal_horizon,
            goalset,
            ..
        } = *params;
        if output.output.value.shape() != [batch, horizon]
            || output.position_distance.shape() != [batch, horizon, links]
            || output.rotation_distance.shape() != [batch, horizon, links]
            || output.goalset_index.len() != batch * horizon * links
        {
            return Err(CostError::Shape {
                what: "tool_pose output",
                expected: vec![batch, horizon, links],
                found: output.position_distance.shape().to_vec(),
            });
        }
        let value = output.output.value.data_mut();
        let gradient_position = output
            .output
            .gradient
            .tool_position
            .as_mut()
            .ok_or_else(|| CostError::Invalid {
                what: "tool_pose output gradient",
                detail: "missing tool position gradient".to_owned(),
            })?
            .data_mut();
        let gradient_quaternion = output
            .output
            .gradient
            .tool_quaternion
            .as_mut()
            .ok_or_else(|| CostError::Invalid {
                what: "tool_pose output gradient",
                detail: "missing tool quaternion gradient".to_owned(),
            })?
            .data_mut();
        let position_distance = output.position_distance.data_mut();
        let rotation_distance = output.rotation_distance.data_mut();
        let goalset_index = &mut output.goalset_index;
        value.fill(0.0);
        gradient_position.fill(0.0);
        gradient_quaternion.fill(0.0);
        position_distance.fill(0.0);
        rotation_distance.fill(0.0);
        goalset_index.fill(0);

        let position_weight = self.cfg.base.weight[0];
        let rotation_weight = self.cfg.base.weight[1];
        let current_position = current.position().data();
        let current_quaternion = current.quaternion().data();
        let goal_position = goal.position().data();
        let goal_quaternion = goal.quaternion().data();

        for b in 0..batch {
            for h in 0..horizon {
                let terminal = h + 1 >= steps[b];
                for link in 0..links {
                    if h >= steps[b] {
                        continue;
                    }
                    let state_index = (b * horizon + h) * links + link;
                    let current_pos = [
                        current_position[state_index * 3],
                        current_position[state_index * 3 + 1],
                        current_position[state_index * 3 + 2],
                    ];
                    let current_quat = [
                        current_quaternion[state_index * 4],
                        current_quaternion[state_index * 4 + 1],
                        current_quaternion[state_index * 4 + 2],
                        current_quaternion[state_index * 4 + 3],
                    ];
                    let criteria = &self.cfg.criteria[link];
                    let position_metric = criteria.position_metric(terminal);
                    let rotation_metric = criteria.rotation_metric(terminal);
                    let tolerance = criteria.tolerance(terminal);
                    let metric_trace = |metric: Matrix3| metric[0][0] + metric[1][1] + metric[2][2];
                    if metric_trace(position_metric) + metric_trace(rotation_metric) <= 0.0 {
                        continue;
                    }

                    let mut best_cost = -1.0f32;
                    let mut best_index = 0u32;
                    let mut best_position_cost = 0.0f32;
                    let mut best_rotation_cost = 0.0f32;
                    let mut best_position_distance = 0.0f32;
                    let mut best_rotation_distance = 0.0f32;
                    let mut best_position_gradient = [0.0f32; 3];
                    let mut best_rotation_gradient = [0.0f32; 3];
                    let mut best_goal_quat = [1.0f32, 0.0, 0.0, 0.0];

                    for goalset_index_value in 0..goalset {
                        let target_step = if goal_horizon > 1 { h } else { 0 };
                        let goal_index =
                            ((idxs_goal[b] * goal_horizon + target_step) * links + link) * goalset
                                + goalset_index_value;
                        let goal_pos = [
                            goal_position[goal_index * 3],
                            goal_position[goal_index * 3 + 1],
                            goal_position[goal_index * 3 + 2],
                        ];
                        let goal_quat = [
                            goal_quaternion[goal_index * 4],
                            goal_quaternion[goal_index * 4 + 1],
                            goal_quaternion[goal_index * 4 + 2],
                            goal_quaternion[goal_index * 4 + 3],
                        ];
                        let (
                            metric_current_position,
                            metric_current_quat,
                            metric_goal_position,
                            metric_goal_quat,
                        ) = if criteria.error_frame == PoseErrorFrame::Goal {
                            let inverse =
                                [goal_quat[0], -goal_quat[1], -goal_quat[2], -goal_quat[3]];
                            (
                                rotate(
                                    inverse,
                                    [
                                        current_pos[0] - goal_pos[0],
                                        current_pos[1] - goal_pos[1],
                                        current_pos[2] - goal_pos[2],
                                    ],
                                ),
                                quat_mul(inverse, current_quat),
                                [0.0; 3],
                                [1.0, 0.0, 0.0, 0.0],
                            )
                        } else {
                            (current_pos, current_quat, goal_pos, goal_quat)
                        };
                        let position = quadratic_position_metric(
                            metric_current_position,
                            metric_goal_position,
                            position_metric,
                            tolerance[0],
                            position_weight,
                        );
                        let rotation = quadratic_rotation_metric(
                            metric_current_quat,
                            metric_goal_quat,
                            rotation_metric,
                            tolerance[1],
                            rotation_weight,
                        )?;
                        let total = position.cost + rotation.cost;
                        if best_cost < 0.0 || total < best_cost {
                            best_cost = total;
                            best_index = goalset_index_value as u32;
                            best_position_cost = position.cost;
                            best_rotation_cost = rotation.cost;
                            best_position_distance = position.distance;
                            best_rotation_distance = rotation.distance;
                            best_position_gradient = position.gradient;
                            best_rotation_gradient = rotation.gradient;
                            best_goal_quat = goal_quat;
                        }
                    }
                    if best_cost < 0.0 {
                        continue;
                    }

                    let (position_gradient, rotation_gradient) =
                        if criteria.error_frame == PoseErrorFrame::Goal {
                            let rotation = quat_to_matrix(best_goal_quat);
                            (
                                rotate_matrix(rotation, best_position_gradient),
                                rotate_matrix(rotation, best_rotation_gradient),
                            )
                        } else {
                            (best_position_gradient, best_rotation_gradient)
                        };

                    value[b * horizon + h] += best_position_cost + best_rotation_cost;
                    let base = state_index * 3;
                    gradient_position[base..base + 3].copy_from_slice(&position_gradient);
                    let quaternion_base = state_index * 4;
                    let cotangent = quaternion_cotangent(rotation_gradient, current_quat);
                    gradient_quaternion[quaternion_base..quaternion_base + 4]
                        .copy_from_slice(&cotangent);
                    position_distance[state_index] = best_position_distance;
                    rotation_distance[state_index] = best_rotation_distance;
                    goalset_index[state_index] = best_index;
                }
            }
        }
        Ok(())
    }

    /// Feasibility of the terminal and path tolerances, `[batch, horizon]` as `0`/`1`.
    ///
    /// Mirrors `ToolPoseCost.get_path_feasibility`: a state is infeasible when a
    /// link whose tolerance is enforced has a residual outside that tolerance. States
    /// past a batch row's valid steps stay feasible.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Shape`] when the output or `valid_steps` do not match the
    /// configured links and batch.
    pub fn path_feasibility(
        &self,
        output: &ToolPoseOutput,
        valid_steps: Option<&[usize]>,
    ) -> Result<Tensor, CostError> {
        let shape = output.position_distance.shape();
        if shape.len() != 3 || shape[2] != self.cfg.tool_frames.len() {
            return Err(CostError::Shape {
                what: "tool_pose path feasibility",
                expected: vec![shape[0], shape[1], self.cfg.tool_frames.len()],
                found: shape.to_vec(),
            });
        }
        let (batch, horizon, links) = (shape[0], shape[1], shape[2]);
        let steps = self.resolve_valid_steps(batch, horizon, valid_steps)?;
        let position = output.position_distance.data();
        let rotation = output.rotation_distance.data();
        let mut feasible = vec![1.0f32; batch * horizon];
        for (b, valid) in steps.iter().enumerate() {
            for h in 0..(*valid).min(horizon) {
                let terminal = h + 1 >= *valid;
                let violated = (0..links).any(|link| {
                    let criteria = &self.cfg.criteria[link];
                    if !criteria.enforces(terminal) {
                        return false;
                    }
                    let tolerance = criteria.tolerance(terminal);
                    let index = (b * horizon + h) * links + link;
                    let position = position[index];
                    let rotation = rotation[index];
                    !position.is_finite()
                        || !rotation.is_finite()
                        || position > tolerance[0]
                        || rotation > tolerance[1]
                });
                if violated {
                    feasible[b * horizon + h] = 0.0;
                }
            }
        }
        Ok(Tensor::new(&[batch, horizon], feasible)?)
    }

    /// Per-link residual sum of the enforced tolerances, `[batch, horizon, links]`.
    ///
    /// Mirrors `ToolPoseCost._out_path_error`: a link without an enforced tolerance,
    /// or a state past a batch row's valid steps, contributes zero; a non-finite
    /// residual contributes an infinity.
    ///
    /// # Errors
    ///
    /// Returns the [`ToolPoseCost::path_feasibility`] shape and step failures.
    pub fn path_error(
        &self,
        output: &ToolPoseOutput,
        valid_steps: Option<&[usize]>,
    ) -> Result<Tensor, CostError> {
        let shape = output.position_distance.shape();
        if shape.len() != 3 || shape[2] != self.cfg.tool_frames.len() {
            return Err(CostError::Shape {
                what: "tool_pose path error",
                expected: vec![shape[0], shape[1], self.cfg.tool_frames.len()],
                found: shape.to_vec(),
            });
        }
        let (batch, horizon, links) = (shape[0], shape[1], shape[2]);
        let steps = self.resolve_valid_steps(batch, horizon, valid_steps)?;
        let position = output.position_distance.data();
        let rotation = output.rotation_distance.data();
        let mut error = vec![0.0f32; batch * horizon * links];
        for (b, valid) in steps.iter().enumerate() {
            for h in 0..(*valid).min(horizon) {
                let terminal = h + 1 >= *valid;
                for link in 0..links {
                    if !self.cfg.criteria[link].enforces(terminal) {
                        continue;
                    }
                    let index = (b * horizon + h) * links + link;
                    let position = position[index];
                    let rotation = rotation[index];
                    error[index] = if position.is_finite() && rotation.is_finite() {
                        position + rotation
                    } else {
                        f32::INFINITY
                    };
                }
            }
        }
        Ok(Tensor::new(&[batch, horizon, links], error)?)
    }

    /// Evaluate the cost from a forward-kinematics state.
    ///
    /// # Errors
    ///
    /// Returns the [`ToolPoseCost::forward`] failures.
    pub fn forward_state(
        &self,
        state: &curobo_kinematics::KinematicsState,
        goal: &GoalToolPose,
        idxs_goal: &[usize],
        valid_steps: Option<&[usize]>,
    ) -> Result<ToolPoseOutput, CostError> {
        self.forward(state.tool_poses(), goal, idxs_goal, valid_steps)
    }

    fn check_frames(&self, frames: &[String]) -> Result<(), CostError> {
        for frame in &self.cfg.tool_frames {
            if !frames.iter().any(|candidate| candidate == frame) {
                return Err(CostError::MissingToolFrame {
                    frame: frame.clone(),
                });
            }
        }
        for frame in frames {
            if !self
                .cfg
                .tool_frames
                .iter()
                .any(|candidate| candidate == frame)
            {
                return Err(CostError::MissingToolFrame {
                    frame: frame.clone(),
                });
            }
        }
        Ok(())
    }
}

impl CostTerm for ToolPoseCost {
    fn name(&self) -> &'static str {
        "tool_pose"
    }

    fn weight(&self) -> &[f32] {
        &self.cfg.base.weight
    }
}

/// A three-by-three identity matrix.
pub(crate) fn identity() -> Matrix3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

/// A three-by-three zero matrix.
pub(crate) fn zeros3() -> Matrix3 {
    [[0.0; 3]; 3]
}

/// Rotate a vector by a `wxyz` quaternion.
fn rotate(quat: [f32; 4], vector: [f32; 3]) -> [f32; 3] {
    rotate_matrix(quat_to_matrix(quat), vector)
}

/// Rotate a vector by a rotation matrix.
pub(crate) fn rotate_matrix(matrix: Matrix3, vector: [f32; 3]) -> [f32; 3] {
    [
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1] + matrix[0][2] * vector[2],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1] + matrix[1][2] * vector[2],
        matrix[2][0] * vector[0] + matrix[2][1] * vector[1] + matrix[2][2] * vector[2],
    ]
}
