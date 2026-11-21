// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Uniform evaluation interface that binds each cost term to the cost manager.
//!
//! Mirrors the dispatch arm of `curobo/_src/rollout/cost_manager/cost_manager_robot.py`:
//! the manager supplies one [`CostInputs`] and one [`CostGoals`], and every
//! component reads only the fields its term needs. Components that can produce a
//! convergence field implement [`CostComponent::convergence`]; components whose
//! term is convergence-only leave [`CostComponent::evaluate`] at its default.

use curobo_collision::{MultiEnvScene, Scene};
use curobo_types::{GoalToolPose, Tensor, ToolPose};

use crate::base::CostOutput;
use crate::collision::{SceneCollisionCost, SelfCollisionCost};
use crate::cspace::{
    CSpaceDistCost, PositionCSpaceCost, PositionCSpaceInputs, StateCSpaceCost, StateCSpaceInputs,
};
use crate::error::CostError;
use crate::registration::{CostRegistration, CostRegistrationEntry};
use crate::tool_pose::ToolPoseCost;
use crate::tool_relative_transform::ToolRelativeTransformCost;
use crate::tool_velocity_limit::ToolVelocityLimitCost;

/// Robot state tensors one cost evaluation consumes.
pub struct CostInputs<'a> {
    /// Joint position, `[batch, horizon, dof]`.
    pub position: &'a Tensor,
    /// Joint velocity, `[batch, horizon, dof]`.
    pub velocity: Option<&'a Tensor>,
    /// Joint acceleration, `[batch, horizon, dof]`.
    pub acceleration: Option<&'a Tensor>,
    /// Joint jerk, `[batch, horizon, dof]`.
    pub jerk: Option<&'a Tensor>,
    /// Joint torque, `[batch, horizon, dof]`.
    pub joint_torque: Option<&'a Tensor>,
    /// Time step of each batch row, `[batch]`, used by the state c-space cost.
    pub state_dt: Option<&'a [f32]>,
    /// Forward-kinematics tool poses of the trajectory.
    pub tool_pose: Option<&'a ToolPose>,
    /// Tool Jacobians, `[batch, horizon, links, 6, dof]`.
    pub tool_jacobians: Option<&'a Tensor>,
    /// Robot spheres, `[batch, horizon, spheres, 4]` as `xyz + radius`.
    pub robot_spheres: Option<&'a Tensor>,
    /// Single-environment collision scene.
    pub scene: Option<&'a Scene>,
    /// Multi-environment collision scene, which takes precedence over `scene`.
    pub multi_env_scene: Option<&'a MultiEnvScene>,
    /// Environment row of every batch entry for the multi-environment scene.
    pub env_query_idx: Option<&'a [u32]>,
    /// Time between consecutive trajectory states, required by a swept query.
    pub dt: Option<f32>,
}

impl<'a> CostInputs<'a> {
    /// Build inputs for one joint-position trajectory.
    pub fn new(position: &'a Tensor) -> Self {
        Self {
            position,
            velocity: None,
            acceleration: None,
            jerk: None,
            joint_torque: None,
            state_dt: None,
            tool_pose: None,
            tool_jacobians: None,
            robot_spheres: None,
            scene: None,
            multi_env_scene: None,
            env_query_idx: None,
            dt: None,
        }
    }

    /// Attach the joint velocity.
    pub fn with_velocity(mut self, velocity: &'a Tensor) -> Self {
        self.velocity = Some(velocity);
        self
    }

    /// Attach the joint acceleration.
    pub fn with_acceleration(mut self, acceleration: &'a Tensor) -> Self {
        self.acceleration = Some(acceleration);
        self
    }

    /// Attach the joint jerk.
    pub fn with_jerk(mut self, jerk: &'a Tensor) -> Self {
        self.jerk = Some(jerk);
        self
    }

    /// Attach the joint torque.
    pub fn with_joint_torque(mut self, torque: &'a Tensor) -> Self {
        self.joint_torque = Some(torque);
        self
    }

    /// Attach the per-batch timestep.
    pub fn with_state_dt(mut self, state_dt: &'a [f32]) -> Self {
        self.state_dt = Some(state_dt);
        self
    }

    /// Attach the tool poses.
    pub fn with_tool_pose(mut self, tool_pose: &'a ToolPose) -> Self {
        self.tool_pose = Some(tool_pose);
        self
    }

    /// Attach the tool Jacobians.
    pub fn with_tool_jacobians(mut self, jacobians: &'a Tensor) -> Self {
        self.tool_jacobians = Some(jacobians);
        self
    }

    /// Attach the robot spheres.
    pub fn with_robot_spheres(mut self, spheres: &'a Tensor) -> Self {
        self.robot_spheres = Some(spheres);
        self
    }

    /// Attach the single-environment scene.
    pub fn with_scene(mut self, scene: &'a Scene) -> Self {
        self.scene = Some(scene);
        self
    }

    /// Attach the multi-environment scene and its per-batch environment rows.
    pub fn with_multi_env_scene(
        mut self,
        scene: &'a MultiEnvScene,
        env_query_idx: &'a [u32],
    ) -> Self {
        self.multi_env_scene = Some(scene);
        self.env_query_idx = Some(env_query_idx);
        self
    }

    /// Attach the trajectory timestep of a swept query.
    pub fn with_dt(mut self, dt: f32) -> Self {
        self.dt = Some(dt);
        self
    }
}

/// Goal tensors one cost evaluation consumes.
pub struct CostGoals<'a> {
    /// Goal joint rows used by the start-distance convergence field, `[rows, dof]`.
    pub current_position: Option<&'a Tensor>,
    /// Velocity of the goal joint rows.
    pub current_velocity: Option<&'a Tensor>,
    /// Goal joint row of every batch entry, shape `[batch]` after flattening.
    pub idxs_current: Option<&'a [usize]>,
    /// Time elapsed since the goal joint rows were observed, one entry per row.
    pub current_state_dt: Option<&'a [f32]>,
    /// Target joint rows, `[rows, dof]`.
    pub goal_position: Option<&'a Tensor>,
    /// Target row of every batch entry, shape `[batch]`.
    pub idxs_goal: Option<&'a [usize]>,
    /// Tool-pose goals, `[batch, goal_horizon, links, goalset, 3/4]`.
    pub link_goal_poses: Option<&'a GoalToolPose>,
    /// Goal row of every batch entry for the tool-pose goal.
    pub idxs_link_pose: Option<&'a [usize]>,
    /// Reference-relative target positions, `[rows, link, reference, 3]`.
    pub relative_target_position: Option<&'a Tensor>,
    /// Reference-relative target quaternions in `wxyz` order.
    pub relative_target_quaternion: Option<&'a Tensor>,
    /// Target group of every batch entry for the relative transform.
    pub idxs_relative_target: Option<&'a [usize]>,
    /// Valid step count of every batch entry; the horizon when absent.
    pub valid_steps: Option<&'a [usize]>,
}

impl<'a> CostGoals<'a> {
    /// Build empty goals.
    pub fn new() -> Self {
        Self {
            current_position: None,
            current_velocity: None,
            idxs_current: None,
            current_state_dt: None,
            goal_position: None,
            idxs_goal: None,
            link_goal_poses: None,
            idxs_link_pose: None,
            relative_target_position: None,
            relative_target_quaternion: None,
            idxs_relative_target: None,
            valid_steps: None,
        }
    }

    /// Attach the goal joint rows, their indices, and their time steps.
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
        self.current_state_dt = Some(state_dt);
        self
    }

    /// Attach the target joint rows and their per-batch indices.
    pub fn with_goal(mut self, position: &'a Tensor, idxs: &'a [usize]) -> Self {
        self.goal_position = Some(position);
        self.idxs_goal = Some(idxs);
        self
    }

    /// Attach the tool-pose goals and their per-batch indices.
    pub fn with_link_goal_poses(mut self, poses: &'a GoalToolPose, idxs: &'a [usize]) -> Self {
        self.link_goal_poses = Some(poses);
        self.idxs_link_pose = Some(idxs);
        self
    }

    /// Attach the reference-relative targets and their per-batch indices.
    pub fn with_relative_target(
        mut self,
        position: &'a Tensor,
        quaternion: &'a Tensor,
        idxs: &'a [usize],
    ) -> Self {
        self.relative_target_position = Some(position);
        self.relative_target_quaternion = Some(quaternion);
        self.idxs_relative_target = Some(idxs);
        self
    }

    /// Attach the valid step count of every batch entry.
    pub fn with_valid_steps(mut self, valid_steps: &'a [usize]) -> Self {
        self.valid_steps = Some(valid_steps);
        self
    }
}

impl Default for CostGoals<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// One cost term the manager can register and evaluate.
pub trait CostComponent {
    /// Manager key the term is registered under.
    fn name(&self) -> &str;

    /// Whether the term currently contributes to the aggregate.
    fn is_enabled(&self) -> bool;

    /// Enable or disable the term without unregistering it.
    fn set_enabled(&mut self, enabled: bool);

    /// Widest dense-time support of the term, in states.
    fn dense_temporal_support_span(&self) -> usize {
        0
    }

    /// Evaluate the term, or return `None` when its goal inputs are absent.
    ///
    /// # Errors
    ///
    /// Returns the term's typed failures for malformed or missing inputs.
    fn evaluate(
        &mut self,
        _state: &CostInputs<'_>,
        _goals: &CostGoals<'_>,
    ) -> Result<Option<CostOutput>, CostError> {
        Ok(None)
    }

    /// Evaluate the convergence fields the term reports.
    ///
    /// # Errors
    ///
    /// Returns the term's typed failures for malformed or missing inputs.
    fn convergence(
        &mut self,
        _state: &CostInputs<'_>,
        _goals: &CostGoals<'_>,
    ) -> Result<Vec<(String, Tensor)>, CostError> {
        Ok(Vec::new())
    }

    /// Registration entry for the dump, or `None` for a caller-defined component.
    fn registration(&self) -> Option<CostRegistrationEntry> {
        None
    }
}

/// Robot self-collision component.
pub struct SelfCollisionComponent {
    cost: SelfCollisionCost,
    enabled: bool,
}

impl SelfCollisionComponent {
    /// Wrap a built self-collision cost, enabled.
    pub fn new(cost: SelfCollisionCost) -> Self {
        Self {
            cost,
            enabled: true,
        }
    }

    /// Wrap a built self-collision cost with an explicit initial state.
    pub fn with_enabled(cost: SelfCollisionCost, enabled: bool) -> Self {
        Self { cost, enabled }
    }

    /// The wrapped term.
    pub fn cost(&self) -> &SelfCollisionCost {
        &self.cost
    }
}

impl CostComponent for SelfCollisionComponent {
    fn name(&self) -> &str {
        "self_collision"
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
        let spheres = state.robot_spheres.ok_or_else(|| CostError::Invalid {
            what: "self_collision",
            detail: "robot_spheres is required to evaluate self collision".to_owned(),
        })?;
        Ok(Some(self.cost.forward(spheres)?))
    }

    fn registration(&self) -> Option<CostRegistrationEntry> {
        let mut registration = CostRegistration::new();
        registration.add_self_collision(&self.cost);
        registration.entries.pop()
    }
}

/// Robot-vs-scene collision component.
pub struct SceneCollisionComponent {
    cost: SceneCollisionCost,
    enabled: bool,
}

impl SceneCollisionComponent {
    /// Wrap a built scene-collision cost, enabled.
    pub fn new(cost: SceneCollisionCost) -> Self {
        Self {
            cost,
            enabled: true,
        }
    }

    /// Wrap a built scene-collision cost with an explicit initial state.
    pub fn with_enabled(cost: SceneCollisionCost, enabled: bool) -> Self {
        Self { cost, enabled }
    }

    /// The wrapped term.
    pub fn cost(&self) -> &SceneCollisionCost {
        &self.cost
    }
}

impl CostComponent for SceneCollisionComponent {
    fn name(&self) -> &str {
        "scene_collision"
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
        let spheres = state.robot_spheres.ok_or_else(|| CostError::Invalid {
            what: "scene_collision",
            detail: "robot_spheres is required to evaluate scene collision".to_owned(),
        })?;
        if let Some(scene) = state.multi_env_scene {
            let idxs = state.env_query_idx.ok_or_else(|| CostError::Invalid {
                what: "scene_collision",
                detail: "env_query_idx is required for a multi-environment scene".to_owned(),
            })?;
            return Ok(Some(
                self.cost
                    .forward_multi_env(scene, spheres, idxs, state.dt)?,
            ));
        }
        let scene = state.scene.ok_or_else(|| CostError::Invalid {
            what: "scene_collision",
            detail: "a scene is required to evaluate scene collision".to_owned(),
        })?;
        Ok(Some(self.cost.forward(scene, spheres, state.dt)?))
    }

    fn registration(&self) -> Option<CostRegistrationEntry> {
        let mut registration = CostRegistration::new();
        registration.add_scene_collision(&self.cost);
        registration.entries.pop()
    }
}

/// Either c-space bound term, selected by `CSpaceCostCfg::cost_type`.
pub enum CSpaceTerm {
    /// Position and effort bounds plus target attraction.
    Position(PositionCSpaceCost),
    /// Position through jerk bounds, smoothness, effort, and energy terms.
    State(StateCSpaceCost),
}

/// Joint-space bound component.
pub struct CSpaceComponent {
    cost: CSpaceTerm,
    enabled: bool,
}

impl CSpaceComponent {
    /// Wrap a position bound cost.
    pub fn position(cost: PositionCSpaceCost) -> Self {
        Self {
            cost: CSpaceTerm::Position(cost),
            enabled: true,
        }
    }

    /// Wrap a state bound cost.
    pub fn state(cost: StateCSpaceCost) -> Self {
        Self {
            cost: CSpaceTerm::State(cost),
            enabled: true,
        }
    }

    /// The wrapped term.
    pub fn cost(&self) -> &CSpaceTerm {
        &self.cost
    }
}

impl CostComponent for CSpaceComponent {
    fn name(&self) -> &str {
        "cspace"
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
        goals: &CostGoals<'_>,
    ) -> Result<Option<CostOutput>, CostError> {
        match &self.cost {
            CSpaceTerm::Position(cost) => {
                let mut inputs = PositionCSpaceInputs::new(state.position);
                if let Some(torque) = state.joint_torque {
                    inputs = inputs.with_joint_torque(torque);
                }
                if let (Some(position), Some(idxs)) = (goals.goal_position, goals.idxs_goal) {
                    inputs = inputs.with_target(position, idxs);
                }
                if let (Some(position), Some(velocity), Some(idxs), Some(state_dt)) = (
                    goals.current_position,
                    goals.current_velocity,
                    goals.idxs_current,
                    goals.current_state_dt,
                ) {
                    inputs = inputs.with_current(position, velocity, idxs, state_dt);
                }
                Ok(Some(cost.forward(&inputs)?))
            }
            CSpaceTerm::State(cost) => {
                let velocity = require_input(state.velocity, "cspace", "velocity")?;
                let acceleration = require_input(state.acceleration, "cspace", "acceleration")?;
                let jerk = require_input(state.jerk, "cspace", "jerk")?;
                let state_dt = require_slice(state.state_dt, "cspace", "state_dt")?;
                let mut inputs =
                    StateCSpaceInputs::new(state.position, velocity, acceleration, jerk, state_dt);
                if let Some(torque) = state.joint_torque {
                    inputs = inputs.with_joint_torque(torque);
                }
                if let (Some(position), Some(idxs)) = (goals.goal_position, goals.idxs_goal) {
                    inputs = inputs.with_target(position, idxs);
                }
                Ok(Some(cost.forward(&inputs)?))
            }
        }
    }

    fn registration(&self) -> Option<CostRegistrationEntry> {
        let mut registration = CostRegistration::new();
        match &self.cost {
            CSpaceTerm::Position(cost) => registration.add_position_cspace(cost),
            CSpaceTerm::State(cost) => registration.add_state_cspace(cost),
        };
        registration.entries.pop()
    }
}

/// Absolute tool-pose component.
pub struct ToolPoseComponent {
    cost: ToolPoseCost,
    enabled: bool,
}

impl ToolPoseComponent {
    /// Wrap a built tool-pose cost, enabled.
    pub fn new(cost: ToolPoseCost) -> Self {
        Self {
            cost,
            enabled: true,
        }
    }

    /// The wrapped term.
    pub fn cost(&self) -> &ToolPoseCost {
        &self.cost
    }
}

impl CostComponent for ToolPoseComponent {
    fn name(&self) -> &str {
        "tool_pose"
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
        goals: &CostGoals<'_>,
    ) -> Result<Option<CostOutput>, CostError> {
        let Some(goal) = goals.link_goal_poses else {
            return Ok(None);
        };
        let current = require_input(state.tool_pose, "tool_pose", "tool_pose")?;
        let default_idxs = (0..current.batch_size()).collect::<Vec<_>>();
        let idxs = goals.idxs_link_pose.unwrap_or(&default_idxs);
        let output = self.cost.forward(current, goal, idxs, goals.valid_steps)?;
        Ok(Some(output.output))
    }

    fn convergence(
        &mut self,
        state: &CostInputs<'_>,
        goals: &CostGoals<'_>,
    ) -> Result<Vec<(String, Tensor)>, CostError> {
        let Some(goal) = goals.link_goal_poses else {
            return Ok(Vec::new());
        };
        let current = require_input(state.tool_pose, "tool_pose", "tool_pose")?;
        let default_idxs = (0..current.batch_size()).collect::<Vec<_>>();
        let idxs = goals.idxs_link_pose.unwrap_or(&default_idxs);
        let output = self.cost.forward(current, goal, idxs, goals.valid_steps)?;
        let path_valid = self.cost.path_feasibility(&output, goals.valid_steps)?;
        let path_error = self.cost.path_error(&output, goals.valid_steps)?;
        // `cost_manager_robot.py:427-437` adds the forward goalset index unchanged,
        // which is Python's `_out_goalset_idx` of shape `[batch, horizon, links]`
        // (`cost_tool_pose.py:108-112`); the `[batch, horizon]` cost value is not
        // its shape once a model has more than one tool frame.
        let goalset_index = output
            .goalset_index
            .iter()
            .map(|index| *index as f32)
            .collect::<Vec<f32>>();
        let goalset_index = Tensor::new(output.position_distance.shape(), goalset_index)?;
        Ok(vec![
            (
                "tool_pose_position_tolerance".to_owned(),
                output.position_distance,
            ),
            (
                "tool_pose_orientation_tolerance".to_owned(),
                output.rotation_distance,
            ),
            ("tool_pose_goalset_index".to_owned(), goalset_index),
            ("tool_pose_path_valid".to_owned(), path_valid),
            ("tool_pose_path_error".to_owned(), path_error),
        ])
    }

    fn registration(&self) -> Option<CostRegistrationEntry> {
        let mut registration = CostRegistration::new();
        registration.add_tool_pose(&self.cost);
        registration.entries.pop()
    }
}

/// Reference-relative tool-transform component.
pub struct ToolRelativeTransformComponent {
    cost: ToolRelativeTransformCost,
    enabled: bool,
}

impl ToolRelativeTransformComponent {
    /// Wrap a built relative-transform cost, enabled.
    pub fn new(cost: ToolRelativeTransformCost) -> Self {
        Self {
            cost,
            enabled: true,
        }
    }

    /// The wrapped term.
    pub fn cost(&self) -> &ToolRelativeTransformCost {
        &self.cost
    }
}

impl CostComponent for ToolRelativeTransformComponent {
    fn name(&self) -> &str {
        "tool_relative_transform"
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
        goals: &CostGoals<'_>,
    ) -> Result<Option<CostOutput>, CostError> {
        let (Some(position), Some(quaternion), Some(idxs)) = (
            goals.relative_target_position,
            goals.relative_target_quaternion,
            goals.idxs_relative_target,
        ) else {
            return Ok(None);
        };
        let current = require_input(state.tool_pose, "tool_relative_transform", "tool_pose")?;
        let output = self.cost.forward(current, position, quaternion, idxs)?;
        Ok(Some(output.output))
    }

    fn convergence(
        &mut self,
        state: &CostInputs<'_>,
        goals: &CostGoals<'_>,
    ) -> Result<Vec<(String, Tensor)>, CostError> {
        let (Some(position), Some(quaternion), Some(idxs)) = (
            goals.relative_target_position,
            goals.relative_target_quaternion,
            goals.idxs_relative_target,
        ) else {
            return Ok(Vec::new());
        };
        let current = require_input(state.tool_pose, "tool_relative_transform", "tool_pose")?;
        let output = self.cost.forward(current, position, quaternion, idxs)?;
        Ok(vec![
            (
                "tool_relative_transform_position_tolerance".to_owned(),
                output.position_distance,
            ),
            (
                "tool_relative_transform_orientation_tolerance".to_owned(),
                output.rotation_distance,
            ),
        ])
    }

    fn registration(&self) -> Option<CostRegistrationEntry> {
        let mut registration = CostRegistration::new();
        registration.add_tool_relative_transform(&self.cost);
        registration.entries.pop()
    }
}

/// Projected tool speed-limit component.
pub struct ToolVelocityLimitComponent {
    cost: ToolVelocityLimitCost,
    enabled: bool,
}

impl ToolVelocityLimitComponent {
    /// Wrap a built speed-limit cost, enabled.
    pub fn new(cost: ToolVelocityLimitCost) -> Self {
        Self {
            cost,
            enabled: true,
        }
    }

    /// The wrapped term.
    pub fn cost(&self) -> &ToolVelocityLimitCost {
        &self.cost
    }
}

impl CostComponent for ToolVelocityLimitComponent {
    fn name(&self) -> &str {
        "tool_velocity_limit"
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
        let velocity = require_input(state.velocity, "tool_velocity_limit", "joint velocity")?;
        let jacobians = require_input(
            state.tool_jacobians,
            "tool_velocity_limit",
            "tool Jacobians",
        )?;
        Ok(Some(self.cost.forward(velocity, jacobians)?.output))
    }

    fn registration(&self) -> Option<CostRegistrationEntry> {
        let mut registration = CostRegistration::new();
        registration.add_tool_velocity_limit(&self.cost);
        registration.entries.pop()
    }
}

/// Convergence-only distance to the start or the target configuration.
pub struct CSpaceDistComponent {
    name: &'static str,
    convergence_name: &'static str,
    target: bool,
    cost: CSpaceDistCost,
    enabled: bool,
}

impl CSpaceDistComponent {
    /// Wrap a cost that measures the distance from the start configuration.
    pub fn start(cost: CSpaceDistCost) -> Self {
        Self {
            name: "start_cspace_dist",
            convergence_name: "start_cspace_dist_tolerance",
            target: false,
            cost,
            enabled: true,
        }
    }

    /// Wrap a cost that measures the distance to the target configuration.
    pub fn target(cost: CSpaceDistCost) -> Self {
        Self {
            name: "target_cspace_dist",
            convergence_name: "target_cspace_dist_tolerance",
            target: true,
            cost,
            enabled: true,
        }
    }

    /// The wrapped term.
    pub fn cost(&self) -> &CSpaceDistCost {
        &self.cost
    }
}

impl CostComponent for CSpaceDistComponent {
    fn name(&self) -> &str {
        self.name
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    fn convergence(
        &mut self,
        state: &CostInputs<'_>,
        goals: &CostGoals<'_>,
    ) -> Result<Vec<(String, Tensor)>, CostError> {
        let (position, idxs) = if self.target {
            (goals.goal_position, goals.idxs_goal)
        } else {
            (goals.current_position, goals.idxs_current)
        };
        let (Some(position), Some(idxs)) = (position, idxs) else {
            return Ok(Vec::new());
        };
        let output = self.cost.forward(state.position, position, idxs)?;
        Ok(vec![(self.convergence_name.to_owned(), output.value)])
    }

    fn registration(&self) -> Option<CostRegistrationEntry> {
        let mut registration = CostRegistration::new();
        registration.add_cspace_dist(&self.cost, self.target);
        registration.entries.pop()
    }
}

fn require_input<'a, T>(
    value: Option<&'a T>,
    cost: &'static str,
    what: &'static str,
) -> Result<&'a T, CostError> {
    value.ok_or_else(|| CostError::Invalid {
        what: cost,
        detail: format!("{what} is required to evaluate this cost"),
    })
}

fn require_slice<'a, T>(
    value: Option<&'a [T]>,
    cost: &'static str,
    what: &'static str,
) -> Result<&'a [T], CostError> {
    value.ok_or_else(|| CostError::Invalid {
        what: cost,
        detail: format!("{what} is required to evaluate this cost"),
    })
}
